//===- AIRScalarBufferPacking.cpp - Pack scalar params into one buffer --===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "AIRScalarBufferPacking.h"
#include "AIR.h"
#include "AIRAddressSpaces.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/MathExtras.h"

using namespace llvm;

#define DEBUG_TYPE "air-scalar-buffer-packing"

static std::pair<unsigned, unsigned> scalarSizeAlign(Type *T) {
  if (T->isFloatTy())
    return {4, 4};
  if (T->isDoubleTy())
    return {8, 8};
  if (T->isHalfTy() || T->isBFloatTy())
    return {2, 2};
  if (auto *IT = dyn_cast<IntegerType>(T)) {
    unsigned Bits = IT->getBitWidth();
    if (Bits <= 8)
      return {1, 1};
    if (Bits <= 16)
      return {2, 2};
    if (Bits <= 32)
      return {4, 4};
    return {8, 8};
  }
  return {4, 4};
}

static Type *inferConstPtrLoadType(const Argument *Arg) {
  for (const User *U : Arg->users())
    if (auto *LI = dyn_cast<LoadInst>(U))
      return LI->getType();
  return nullptr;
}

/// Whether a constant-address-space parameter is a scalar passed by
/// reference (Triton's convention): unused, or only ever loaded directly, all
/// with one type. Any other use (a GEP, a pointer passed on, ...) makes it a
/// real constant buffer, which must stay a buffer argument.
static bool isByRefScalar(const Argument *Arg) {
  Type *Ty = nullptr;
  for (const User *U : Arg->users()) {
    auto *LI = dyn_cast<LoadInst>(U);
    if (!LI || LI->getPointerOperand() != Arg)
      return false;
    if (Ty && Ty != LI->getType())
      return false;
    Ty = LI->getType();
  }
  return true;
}

static bool isPointerTo(Type *T, unsigned AS) {
  return T->isPointerTy() && T->getPointerAddressSpace() == AS;
}

/// The types of the dead parameters of F's descriptor groups, by parameter.
///
/// ── Cross-component coupling (keep in sync with the Python driver) ──
/// Pattern-matches the flat descriptor layout produced by upstream
/// Triton's expand_signature. For a no-metadata descriptor this emits
/// [i64×(2N), i1, i1, i32×N, i64×N] where N = ndim, group_size = 4*N + 2.
static SmallDenseMap<unsigned, Type *, 16> descriptorTypes(Function &F) {
  LLVMContext &Ctx = F.getContext();
  SmallDenseMap<unsigned, Type *, 16> Types;
  for (unsigned I = 0; I < F.arg_size(); I++) {
    if (!isPointerTo(F.getArg(I)->getType(), metal::AS::Device))
      continue;
    // The constant pointers that follow a device pointer.
    unsigned GroupStart = I + 1;
    unsigned Count = 0;
    while (GroupStart + Count < F.arg_size() &&
           isPointerTo(F.getArg(GroupStart + Count)->getType(),
                       metal::AS::Constant))
      Count++;
    if (Count < 2 || (Count - 2) % 4 != 0)
      continue;
    unsigned Ndim = (Count - 2) / 4;
    auto PatternType = [&](unsigned Offset) -> Type * {
      if (Offset < 2 * Ndim)
        return Type::getInt64Ty(Ctx);
      if (Offset < 2 * Ndim + 2)
        return Type::getInt1Ty(Ctx);
      if (Offset < 3 * Ndim + 2)
        return Type::getInt32Ty(Ctx);
      return Type::getInt64Ty(Ctx);
    };
    // Every live parameter must be loaded with the size of the pattern's.
    bool Valid = all_of(seq(Count), [&](unsigned Off) {
      Type *LiveTy = inferConstPtrLoadType(F.getArg(GroupStart + Off));
      return !LiveTy || scalarSizeAlign(LiveTy).first ==
                            scalarSizeAlign(PatternType(Off)).first;
    });
    if (Valid)
      for (unsigned Off = 0; Off < Count; Off++)
        Types[GroupStart + Off] = PatternType(Off);
  }
  return Types;
}

static bool scalarBufferPacking(Module &M) {
  bool Changed = false;
  LLVMContext &Ctx = M.getContext();
  Type *I16 = Type::getInt16Ty(Ctx);
  Type *I32 = Type::getInt32Ty(Ctx);
  Type *I64 = Type::getInt64Ty(Ctx);

  SmallPtrSet<Function *, 4> CalledFns;
  for (Function &F : M)
    for (Instruction &I : instructions(F))
      if (auto *CI = dyn_cast<CallInst>(&I))
        if (auto *Callee = CI->getCalledFunction())
          CalledFns.insert(Callee);

  // The kernels: the uncalled functions, or those marked "air-kernel" where
  // any is; not a function whose address is taken (its signature is its
  // callers').
  bool Marked =
      any_of(M, [](Function &F) { return F.hasFnAttribute("air-kernel"); });
  SmallVector<Function *, 4> Funcs;
  for (Function &F : M)
    if (!F.isDeclaration() && !CalledFns.count(&F) && !F.hasAddressTaken() &&
        (!Marked || F.hasFnAttribute("air-kernel")))
      Funcs.push_back(&F);

  // A pre-baked !air.kernel describes the signature as it is.
  auto HasPrebakedArgMD = [&](Function &F) {
    auto *KMD = M.getNamedMetadata(air::KernelMD);
    return KMD && any_of(KMD->operands(), [&](const MDNode *Node) {
      if (Node->getNumOperands() < 1)
        return false;
      auto *FnMD = dyn_cast_if_present<ValueAsMetadata>(Node->getOperand(0));
      return FnMD && FnMD->getValue() == &F;
    });
  };

  for (Function *FPtr : Funcs) {
    Function &F = *FPtr;
    if (F.getMetadata("air.argbuf.member_as") || HasPrebakedArgMD(F))
      continue;

    struct ScalarParam {
      unsigned OrigIdx;
      Type *ScalarType;
      bool IsConstPtr;
      bool IsDead;
    };
    SmallVector<ScalarParam, 8> ScalarParams;

    // (The descriptor groups give the types of dead parameters.)
    SmallDenseMap<unsigned, Type *, 16> DescriptorTypeForParam =
        descriptorTypes(F);

    for (Argument &A : F.args()) {
      unsigned I = A.getArgNo();
      Type *T = A.getType();
      if (T->isPointerTy()) {
        if (T->getPointerAddressSpace() != metal::AS::Constant ||
            !isByRefScalar(&A))
          continue;
        Type *LoadTy = inferConstPtrLoadType(&A);
        if (LoadTy && LoadTy->isPointerTy())
          LoadTy = I64;
        if (LoadTy)
          ScalarParams.push_back({I, LoadTy, true, false});
        else
          ScalarParams.push_back(
              {I, DescriptorTypeForParam.lookup_or(I, I32), true, true});
      } else if (!T->isVectorTy() && !T->isAggregateType()) {
        ScalarParams.push_back({I, T, false, false});
      }
    }

    if (ScalarParams.empty())
      continue;

    // Compute byte offsets (matches Python _compute_scalar_layout).
    SmallVector<unsigned, 8> FieldOffsets;
    unsigned CurrentOffset = 0;
    for (auto &SP : ScalarParams) {
      auto [Size, Alignment] = scalarSizeAlign(SP.ScalarType);
      CurrentOffset = alignTo(CurrentOffset, Alignment);
      FieldOffsets.push_back(CurrentOffset);
      CurrentOffset += Size;
    }

    // Use float as the GEP/load element type for typed-pointer consistency
    // (AIR v1 bitcode rejects load type != pointee type).
    Type *BufElemTy = Type::getFloatTy(Ctx);
    unsigned BufElemSize = 4;

    SmallDenseSet<unsigned, 8> ScalarIdxSet;
    for (auto &SP : ScalarParams)
      ScalarIdxSet.insert(SP.OrigIdx);

    // The parameters kept, with their attributes, then the buffer.
    const AttributeList &OldAL = F.getAttributes();
    AttributeList NewAL =
        AttributeList::get(Ctx, OldAL.getFnAttrs(), OldAL.getRetAttrs(), {});
    SmallVector<Type *, 8> NewParamTypes;
    SmallVector<Argument *, 8> KeptArgs;
    for (Argument &A : F.args()) {
      if (ScalarIdxSet.count(A.getArgNo()))
        continue;
      AttributeSet AS = OldAL.getParamAttrs(A.getArgNo());
      if (AS.hasAttributes())
        NewAL = NewAL.addParamAttributes(Ctx, NewParamTypes.size(),
                                         AttrBuilder(Ctx, AS));
      NewParamTypes.push_back(A.getType());
      KeptArgs.push_back(&A);
    }
    NewParamTypes.push_back(PointerType::get(Ctx, metal::AS::Device));

    auto *NewFTy = FunctionType::get(F.getFunctionType()->getReturnType(),
                                     NewParamTypes, false);
    auto *NewF =
        Function::Create(NewFTy, F.getLinkage(), F.getAddressSpace(), "", &M);
    NewF->copyAttributesFrom(&F);
    NewF->copyMetadata(&F, 0);
    NewF->splice(NewF->begin(), &F);
    NewF->setAttributes(NewAL);

    for (auto [OldArg, NewArg] : zip(KeptArgs, NewF->args())) {
      NewArg.setName(OldArg->getName());
      OldArg->replaceAllUsesWith(&NewArg);
    }

    Argument *BufArg = NewF->getArg(KeptArgs.size());
    BufArg->setName("_scalar_buf");

    // The loads of the scalars, for the entry.
    SmallVector<Instruction *, 16> Preamble;
    auto Emit = [&](Instruction *I) {
      Preamble.push_back(I);
      return I;
    };
    // The 32-bit word at GepIdx, as the buffer's float.
    auto LoadWord = [&](unsigned GepIdx, const Twine &GepName,
                        const Twine &Name) {
      auto *Gep = Emit(GetElementPtrInst::CreateInBounds(
          BufElemTy, BufArg, ConstantInt::get(I64, GepIdx), GepName));
      return Emit(new LoadInst(BufElemTy, Gep, Name, false, Align(4)));
    };
    auto Cast = [&](Instruction::CastOps Op, Value *V, Type *Ty,
                    const Twine &Name) {
      return Emit(CastInst::Create(Op, V, Ty, Name));
    };

    for (auto [SP, FieldOffset] : zip(ScalarParams, FieldOffsets)) {
      Argument *OldArg = F.getArg(SP.OrigIdx);
      if (SP.IsDead) {
        OldArg->replaceAllUsesWith(UndefValue::get(OldArg->getType()));
        continue;
      }

      StringRef Name = OldArg->getName();
      if (SP.IsConstPtr && Name.size() > 4)
        Name.consume_back("_ptr");
      unsigned GepIdx = FieldOffset / BufElemSize;
      Type *Ty = SP.ScalarType;
      // The i64 of the 32-bit word Lo32 and the word after it.
      auto Load64 = [&](Value *Lo32, const Twine &ResultName) {
        Value *Lo = Cast(Instruction::ZExt, Lo32, I64, Name + "_lo64");
        Value *HiRaw = LoadWord(GepIdx + 1, Name + "_gep_hi", Name + "_hi_raw");
        Value *Hi32 = Cast(Instruction::BitCast, HiRaw, I32, Name + "_hi32");
        Value *Hi = Cast(Instruction::ZExt, Hi32, I64, Name + "_hi64");
        Value *Shifted = Emit(BinaryOperator::Create(
            Instruction::Shl, Hi, ConstantInt::get(I64, 32), Name + "_shift"));
        return Emit(BinaryOperator::Create(Instruction::Or, Shifted, Lo,
                                           ResultName));
      };

      Value *Loaded = LoadWord(GepIdx, Name + "_gep",
                               Ty == BufElemTy ? Name : Name + "_raw");
      if (Ty == BufElemTy) {
        // The word itself.
      } else if (Ty->getScalarSizeInBits() == 32) {
        Loaded = Cast(Instruction::BitCast, Loaded, Ty, Name);
      } else {
        Value *AsI32 = Cast(Instruction::BitCast, Loaded, I32, Name + "_i32");
        if (Ty->isIntegerTy()) {
          // (Not 32 bits wide: those are handled above.)
          Loaded = Ty->getIntegerBitWidth() > 32
                       ? Load64(AsI32, Name)
                       : Cast(Instruction::Trunc, AsI32, Ty, Name);
        } else if (Ty->isHalfTy() || Ty->isBFloatTy()) {
          Value *AsI16 = Cast(Instruction::Trunc, AsI32, I16, Name + "_i16");
          Loaded = Cast(Instruction::BitCast, AsI16, Ty, Name);
        } else if (Ty->isDoubleTy()) {
          Loaded = Cast(Instruction::BitCast, Load64(AsI32, Name + "_bits"), Ty,
                        Name);
        } else {
          Loaded = Cast(Instruction::BitCast, AsI32, Ty, Name);
        }
      }

      if (SP.IsConstPtr) {
        // A pointer is packed as its i64.
        if (Type *LoadTy = inferConstPtrLoadType(OldArg);
            LoadTy->isPointerTy()) {
          Loaded->setName(Name + "_i64");
          Loaded = Cast(Instruction::IntToPtr, Loaded, LoadTy, Name);
        }
        for (User *U : make_early_inc_range(OldArg->users()))
          if (auto *LI = dyn_cast<LoadInst>(U)) {
            LI->replaceAllUsesWith(Loaded);
            LI->eraseFromParent();
          }
        OldArg->replaceAllUsesWith(UndefValue::get(OldArg->getType()));
      } else {
        OldArg->replaceAllUsesWith(Loaded);
      }
    }

    // Insert preamble at entry in original order.
    BasicBlock &EntryBB = NewF->getEntryBlock();
    for (Instruction *I : reverse(Preamble))
      I->insertBefore(EntryBB, EntryBB.begin());

    // Update metadata references to point at the new function.
    for (NamedMDNode &NMD : M.named_metadata())
      for (MDNode *Node : NMD.operands())
        for (unsigned J = 0; J < Node->getNumOperands(); J++)
          if (auto *VMD =
                  dyn_cast_if_present<ValueAsMetadata>(Node->getOperand(J)))
            if (VMD->getValue() == &F)
              Node->replaceOperandWith(J, ValueAsMetadata::get(NewF));

    NewF->takeName(&F);
    F.eraseFromParent();
    Changed = true;
  }

  return Changed;
}

AIR_DEFINE_MODULE_PASS(AIRScalarBufferPacking, scalarBufferPacking, DEBUG_TYPE,
                       "AIR Scalar Buffer Packing")
