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
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Module.h"
#include "llvm/InitializePasses.h"

#include <climits>
#include <string>
#include <utility>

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

static Type *inferConstPtrLoadType(Function &F, unsigned ParamIdx) {
  Argument *Arg = F.getArg(ParamIdx);
  for (User *U : Arg->users())
    if (auto *LI = dyn_cast<LoadInst>(U))
      return LI->getType();
  return nullptr;
}

/// Whether a constant-address-space parameter is a scalar passed by
/// reference (Triton's convention): unused, or only ever loaded directly, all
/// with one type. Any other use (a GEP, a pointer passed on, ...) makes it a
/// real constant buffer, which must stay a buffer argument.
static bool isByRefScalar(Function &F, unsigned ParamIdx) {
  Argument *Arg = F.getArg(ParamIdx);
  Type *Ty = nullptr;
  for (User *U : Arg->users()) {
    auto *LI = dyn_cast<LoadInst>(U);
    if (!LI || LI->getPointerOperand() != Arg)
      return false;
    if (Ty && Ty != LI->getType())
      return false;
    Ty = LI->getType();
  }
  return true;
}

static bool scalarBufferPacking(Module &M) {
  bool Changed = false;
  LLVMContext &Ctx = M.getContext();
  Type *I1 = Type::getInt1Ty(Ctx), *I16 = Type::getInt16Ty(Ctx);
  Type *I32 = Type::getInt32Ty(Ctx), *I64 = Type::getInt64Ty(Ctx);

  SmallPtrSet<Function *, 4> CalledFns;
  for (Function &F : M)
    for (BasicBlock &BB : F)
      for (Instruction &I : BB)
        if (auto *CI = dyn_cast<CallInst>(&I))
          if (auto *Callee = CI->getCalledFunction())
            CalledFns.insert(Callee);

  // The kernels: the uncalled functions, or those marked "air-kernel" where
  // any is; not a function whose address is taken (its signature is its
  // callers').
  bool Marked = any_of(M, [](Function &F) { return F.hasFnAttribute("air-kernel"); });
  SmallVector<Function *, 4> Funcs;
  for (Function &F : M)
    if (!F.isDeclaration() && !CalledFns.count(&F) && !F.hasAddressTaken() &&
        (!Marked || F.hasFnAttribute("air-kernel")))
      Funcs.push_back(&F);

  NamedMDNode *KMD = M.getNamedMetadata("air.kernel");
  auto hasPrebakedArgMD = [&](Function &F) {
    return KMD && any_of(KMD->operands(), [&](const MDNode *Node) {
      if (Node->getNumOperands() < 1)
        return false;
      auto *FnMD = dyn_cast_if_present<ValueAsMetadata>(Node->getOperand(0));
      return FnMD && FnMD->getValue() == &F;
    });
  };

  for (Function *FPtr : Funcs) {
    Function &F = *FPtr;

    if (F.getMetadata("air.argbuf.member_as") || hasPrebakedArgMD(F))
      continue;

    struct ScalarParam {
      unsigned OrigIdx;
      Type *ScalarType;
      bool IsConstPtr;
      bool IsDead;
    };
    SmallVector<ScalarParam, 8> ScalarParams;

    // Identify descriptor groups for type inference of dead params.
    //
    // ── Cross-component coupling (keep in sync with the Python driver) ──
    // Pattern-matches the flat descriptor layout produced by upstream
    // Triton's expand_signature. For a no-metadata descriptor this emits
    // [i64×(2N), i1, i1, i32×N, i64×N] where N = ndim, group_size = 4*N + 2.
    SmallDenseMap<unsigned, Type *, 16> DescriptorTypeForParam;
    for (unsigned i = 0; i < F.arg_size(); i++) {
      Type *T = F.getArg(i)->getType();
      if (!T->isPointerTy() ||
          T->getPointerAddressSpace() != metal::AS::Device)
        continue;
      unsigned GroupStart = i + 1;
      unsigned j = GroupStart;
      while (j < F.arg_size()) {
        Type *Tj = F.getArg(j)->getType();
        if (!Tj->isPointerTy() ||
            Tj->getPointerAddressSpace() != metal::AS::Constant)
          break;
        j++;
      }
      unsigned Count = j - GroupStart;
      if (Count < 2 || (Count - 2) % 4 != 0)
        continue;
      unsigned Ndim = (Count - 2) / 4;
      auto GetPatternType = [&](unsigned Offset) -> Type * {
        if (Offset < 2 * Ndim)
          return I64;
        if (Offset < 2 * Ndim + 2)
          return I1;
        if (Offset < 3 * Ndim + 2)
          return I32;
        return I64;
      };
      bool Valid = true;
      for (unsigned Off = 0; Off < Count; Off++) {
        Type *LiveTy = inferConstPtrLoadType(F, GroupStart + Off);
        if (LiveTy && scalarSizeAlign(LiveTy).first !=
                          scalarSizeAlign(GetPatternType(Off)).first) {
          Valid = false;
          break;
        }
      }
      if (Valid)
        for (unsigned Off = 0; Off < Count; Off++)
          DescriptorTypeForParam[GroupStart + Off] = GetPatternType(Off);
    }

    for (unsigned i = 0; i < F.arg_size(); i++) {
      Type *T = F.getArg(i)->getType();
      if (T->isPointerTy()) {
        if (T->getPointerAddressSpace() == metal::AS::Constant &&
            isByRefScalar(F, i)) {
          Type *LoadTy = inferConstPtrLoadType(F, i);
          if (LoadTy && LoadTy->isPointerTy())
            LoadTy = I64;
          if (LoadTy) {
            ScalarParams.push_back({i, LoadTy, true, false});
          } else {
            Type *DeadTy = DescriptorTypeForParam.lookup(i);
            ScalarParams.push_back({i, DeadTy ? DeadTy : I32, true, true});
          }
        }
        continue;
      }
      if (T->isVectorTy() || T->isAggregateType())
        continue;
      ScalarParams.push_back({i, T, false, false});
    }

    if (ScalarParams.empty())
      continue;

    // Compute byte offsets (matches Python _compute_scalar_layout).
    SmallVector<unsigned, 8> FieldOffsets;
    unsigned CurrentOffset = 0;
    for (auto &SP : ScalarParams) {
      auto [Size, Align_] = scalarSizeAlign(SP.ScalarType);
      unsigned Padding = (Align_ - (CurrentOffset % Align_)) % Align_;
      CurrentOffset += Padding;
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

    SmallVector<Type *, 8> NewParamTypes;
    SmallVector<unsigned, 8> OldToNew(F.arg_size(), UINT_MAX);
    for (unsigned i = 0; i < F.arg_size(); i++) {
      if (ScalarIdxSet.count(i))
        continue;
      OldToNew[i] = NewParamTypes.size();
      NewParamTypes.push_back(F.getArg(i)->getType());
    }
    unsigned BufNewIdx = NewParamTypes.size();
    NewParamTypes.push_back(PointerType::get(Ctx, metal::AS::Device));

    SmallVector<std::string, 8> OldArgNames;
    for (unsigned i = 0; i < F.arg_size(); i++)
      OldArgNames.push_back(F.getArg(i)->getName().str());

    auto *NewFTy = FunctionType::get(F.getFunctionType()->getReturnType(),
                                     NewParamTypes, false);
    auto *NewF =
        Function::Create(NewFTy, F.getLinkage(), F.getAddressSpace(), "", &M);
    NewF->copyAttributesFrom(&F);
    NewF->copyMetadata(&F, 0);
    NewF->splice(NewF->begin(), &F);

    {
      const AttributeList &OldAL = F.getAttributes();
      AttributeList NewAL =
          AttributeList::get(Ctx, OldAL.getFnAttrs(), OldAL.getRetAttrs(), {});
      for (unsigned i = 0; i < F.arg_size(); i++) {
        if (ScalarIdxSet.count(i))
          continue;
        AttributeSet AS = OldAL.getParamAttrs(i);
        if (AS.hasAttributes())
          NewAL = NewAL.addParamAttributes(Ctx, OldToNew[i],
                                           AttrBuilder(Ctx, AS));
      }
      NewF->setAttributes(NewAL);
    }

    for (unsigned i = 0; i < F.arg_size(); i++) {
      if (ScalarIdxSet.count(i))
        continue;
      Argument *OldArg = F.getArg(i);
      Argument *NewArg = NewF->getArg(OldToNew[i]);
      NewArg->setName(OldArgNames[i]);
      OldArg->replaceAllUsesWith(NewArg);
    }

    Argument *BufArg = NewF->getArg(BufNewIdx);
    BufArg->setName("_scalar_buf");

    BasicBlock &EntryBB = NewF->getEntryBlock();
    // The preamble's instructions, created detached and inserted at the entry
    // below.
    SmallVector<Instruction *, 16> Preamble;
    auto Emit = [&](Instruction *I) {
      Preamble.push_back(I);
      return I;
    };
    auto EmitCast = [&](Instruction::CastOps Op, Value *V, Type *Ty,
                        const Twine &Name) {
      return Emit(CastInst::Create(Op, V, Ty, Name));
    };
    // A load of the buffer's word WordIdx (as a float, the buffer's type).
    auto EmitWord = [&](unsigned WordIdx, const Twine &GepName,
                        const Twine &LoadName) {
      auto *Gep = Emit(GetElementPtrInst::CreateInBounds(
          BufElemTy, BufArg, ConstantInt::get(I64, WordIdx), GepName));
      return Emit(new LoadInst(BufElemTy, Gep, LoadName, false, Align(4)));
    };
    // The i64 whose low word is LoI32 (the word WordIdx, loaded already) and
    // whose high word is the next one.
    auto EmitI64 = [&](Value *LoI32, unsigned WordIdx, StringRef Name,
                       const Twine &ResultName) {
      auto *Lo = EmitCast(Instruction::ZExt, LoI32, I64, Name + "_lo64");
      auto *HiRaw = EmitWord(WordIdx + 1, Name + "_gep_hi", Name + "_hi_raw");
      auto *HiI32 = EmitCast(Instruction::BitCast, HiRaw, I32, Name + "_hi32");
      auto *Hi = EmitCast(Instruction::ZExt, HiI32, I64, Name + "_hi64");
      auto *Shifted = Emit(BinaryOperator::Create(
          Instruction::Shl, Hi, ConstantInt::get(I64, 32), Name + "_shift"));
      return Emit(
          BinaryOperator::Create(Instruction::Or, Shifted, Lo, ResultName));
    };

    for (unsigned j = 0; j < ScalarParams.size(); j++) {
      auto &SP = ScalarParams[j];
      Argument *OldArg = F.getArg(SP.OrigIdx);

      if (SP.IsDead) {
        if (!OldArg->use_empty())
          OldArg->replaceAllUsesWith(UndefValue::get(OldArg->getType()));
        continue;
      }

      StringRef Name = OldArgNames[SP.OrigIdx];
      if (SP.IsConstPtr && Name.size() > 4)
        Name.consume_back("_ptr");
      unsigned WordIdx = FieldOffsets[j] / BufElemSize;
      Type *Ty = SP.ScalarType; // (never a pointer: see ScalarParams above)

      Value *Loaded;
      if (Ty == BufElemTy) {
        Loaded = EmitWord(WordIdx, Name + "_gep", Name);
      } else {
        Instruction *Raw = EmitWord(WordIdx, Name + "_gep", Name + "_raw");
        if (Ty->getScalarSizeInBits() == 32) {
          Loaded = EmitCast(Instruction::BitCast, Raw, Ty, Name);
        } else {
          auto *AsI32 =
              EmitCast(Instruction::BitCast, Raw, I32, Name + "_i32");
          if (Ty->isIntegerTy())
            // i64: two words (lo, hi); narrower than 32 bits: truncated.
            Loaded = Ty->getIntegerBitWidth() > 32
                         ? EmitI64(AsI32, WordIdx, Name, Name)
                         : EmitCast(Instruction::Trunc, AsI32, Ty, Name);
          else if (Ty->isHalfTy() || Ty->isBFloatTy())
            Loaded = EmitCast(
                Instruction::BitCast,
                EmitCast(Instruction::Trunc, AsI32, I16, Name + "_i16"), Ty,
                Name);
          else if (Ty->isDoubleTy())
            Loaded = EmitCast(Instruction::BitCast,
                              EmitI64(AsI32, WordIdx, Name, Name + "_bits"),
                              Ty, Name);
          else
            Loaded = EmitCast(Instruction::BitCast, AsI32, Ty, Name);
        }
      }

      if (SP.IsConstPtr) {
        SmallVector<LoadInst *, 4> OldLoads;
        for (User *U : OldArg->users())
          if (auto *LI = dyn_cast<LoadInst>(U))
            OldLoads.push_back(LI);
        for (LoadInst *LI : OldLoads) {
          LI->replaceAllUsesWith(Loaded);
          LI->eraseFromParent();
        }
        if (!OldArg->use_empty())
          OldArg->replaceAllUsesWith(UndefValue::get(OldArg->getType()));
      } else {
        OldArg->replaceAllUsesWith(Loaded);
      }
    }

    // Insert preamble at entry in original order.
    for (Instruction *I : llvm::reverse(Preamble))
      I->insertBefore(EntryBB, EntryBB.begin());

    // Update metadata references to point at the new function.
    for (NamedMDNode &NMD : M.named_metadata())
      for (unsigned i = 0; i < NMD.getNumOperands(); i++) {
        MDNode *Node = NMD.getOperand(i);
        for (unsigned j = 0; j < Node->getNumOperands(); j++)
          if (auto *VMD =
                  dyn_cast_if_present<ValueAsMetadata>(Node->getOperand(j)))
            if (VMD->getValue() == &F)
              Node->replaceOperandWith(j, ValueAsMetadata::get(NewF));
      }

    std::string FName = F.getName().str();
    F.eraseFromParent();
    NewF->setName(FName);
    Changed = true;
  }

  return Changed;
}

AIR_DEFINE_MODULE_PASS(AIRScalarBufferPacking, scalarBufferPacking,
                       "AIR Scalar Buffer Packing")
