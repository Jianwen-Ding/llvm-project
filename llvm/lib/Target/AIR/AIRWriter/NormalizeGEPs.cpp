//===- NormalizeGEPs.cpp - Normalize GEP source element types -------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The Metal v1 typed-pointer reader rejects a GEP whose source element type
// differs from the base pointer's typed pointee. These transforms reconcile the
// two across four GEP shapes. Shape ordering inside normalizeGEPs is
// load-bearing (see the inline note); shape 4 (array globals) runs separately
// after lowerConstantExprs.
//
//===----------------------------------------------------------------------===//

#include "NormalizeGEPs.h"
#include "AIRAddressSpaces.h"
#include "PointeeRules.h"
#include "PointerRepairUtil.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"

using namespace llvm;

namespace llvm {
namespace metal {

static void setElementType(GetElementPtrInst *GEP, Type *Ty) {
  GEP->setSourceElementType(Ty);
  GEP->setResultElementType(Ty);
}

void normalizeGEPs(Module &M, PointeeTypeMap &PTM) {
  auto &Ctx = M.getContext();
  Type *FloatTy = Type::getFloatTy(Ctx);
  const DataLayout &DL = M.getDataLayout();

  bool HasMMA = any_of(M, [](const Function &F) {
    return F.getName().starts_with("air.simdgroup_matrix_8x8_");
  });

  auto VectorGEPs = collectInsts<GetElementPtrInst>(M, [](auto *GEP) {
    return isa<FixedVectorType>(GEP->getSourceElementType()) &&
           GEP->getNumIndices() == 2;
  });
  for (auto *GEP : VectorGEPs) {
    auto *VT = cast<FixedVectorType>(GEP->getSourceElementType());
    IRBuilder<> B(GEP);
    Value *I0 = B.CreateSExtOrTrunc(GEP->getOperand(1), B.getInt64Ty());
    Value *I1 = B.CreateSExtOrTrunc(GEP->getOperand(2), B.getInt64Ty());
    Value *Lin =
        B.CreateAdd(B.CreateMul(I0, B.getInt64(VT->getNumElements())), I1);
    auto *NewGEP = cast<GetElementPtrInst>(
        B.CreateGEP(VT->getElementType(), GEP->getPointerOperand(), Lin));
    NewGEP->setIsInBounds(GEP->isInBounds());
    GEP->replaceAllUsesWith(NewGEP);
    GEP->eraseFromParent();
  }

  auto isMMAMismatch = [&](GetElementPtrInst *GEP) -> bool {
    if (!HasMMA)
      return false;
    Type *SrcTy = GEP->getSourceElementType();
    if (SrcTy == FloatTy || GEP->getNumIndices() != 1)
      return false;
    unsigned AS = GEP->getPointerAddressSpace();
    bool DeviceOrTG = AS == metal::AS::Device || AS == metal::AS::Threadgroup;
    if (auto *AT = dyn_cast<ArrayType>(SrcTy))
      return AT->getElementType()->isIntegerTy(8) && DeviceOrTG;
    if (!SrcTy->isIntegerTy() && !SrcTy->isHalfTy() && !SrcTy->isBFloatTy())
      return false;
    if (!DeviceOrTG)
      return false;

    Type *Pointee = PTM.get(GEP->getPointerOperand());
    return !(Pointee && Pointee->isIntegerTy() && Pointee == SrcTy);
  };

  auto isByteArray = [&](GetElementPtrInst *GEP) -> bool {
    if (GEP->getNumIndices() != 1)
      return false;
    Type *SrcTy = GEP->getSourceElementType();
    auto *AT = dyn_cast<ArrayType>(SrcTy);
    bool IsByteArray = AT && AT->getElementType()->isIntegerTy(8);

    if (!IsByteArray && !SrcTy->isIntegerTy(8))
      return false;

    if (isa<GlobalVariable>(GEP->getPointerOperand()))
      return false;
    Type *Pointee = effectivePointee(GEP->getPointerOperand(), PTM);
    return Pointee && Pointee != SrcTy;
  };

  for (auto &F : M) {
    if (F.isDeclaration())
      continue;

    for (auto *GEP : collectInsts<GetElementPtrInst>(F, isMMAMismatch)) {
      Type *SrcTy = GEP->getSourceElementType();
      bool SameSize = SrcTy->getPrimitiveSizeInBits() == 32 ||
                      (SrcTy->isArrayTy() && DL.getTypeAllocSize(SrcTy) == 4);
      if (SameSize)
        setElementType(GEP, FloatTy);
      else
        GEP->setOperand(
            0, retypePointerVia(GEP->getPointerOperand(), SrcTy, GEP, PTM));
    }

    bool Changed = true;
    while (Changed) {
      Changed = false;
      for (auto *GEP : collectInsts<GetElementPtrInst>(F, isByteArray)) {
        Changed = true;
        Type *SrcTy = GEP->getSourceElementType();
        Type *Pointee = effectivePointee(GEP->getPointerOperand(), PTM);
        uint64_t ESz = Pointee->isSized() && !Pointee->isAggregateType()
                           ? DL.getTypeAllocSize(Pointee)
                           : 0;
        if (auto *AT = dyn_cast<ArrayType>(SrcTy)) {
          if (ESz && ESz == AT->getNumElements()) {
            setElementType(GEP, Pointee);
            continue;
          }
        } else {
          auto *CI = dyn_cast<ConstantInt>(GEP->idx_begin()->get());
          if (CI && ESz && CI->getSExtValue() % (int64_t)ESz == 0) {
            setElementType(GEP, Pointee);
            GEP->setOperand(1,
                            ConstantInt::get(CI->getType(), CI->getSExtValue() /
                                                                (int64_t)ESz));
            continue;
          }
        }

        GEP->setOperand(
            0, retypePointerVia(GEP->getPointerOperand(), SrcTy, GEP, PTM));
      }
    }

    for (auto *GEP : collectInsts<GetElementPtrInst>(
             F, [](GetElementPtrInst *) { return true; }))
      reconcileGEPBaseType(GEP, PTM);
  }
}

void normalizeArrayGlobalGEPs(Module &M) {
  Type *I64Ty = Type::getInt64Ty(M.getContext());
  const DataLayout &DL = M.getDataLayout();
  auto ArrayGlobal = [](Value *Ptr) -> GlobalVariable * {
    auto *GV = dyn_cast_or_null<GlobalVariable>(Ptr);
    return GV && isa<ArrayType>(GV->getValueType()) ? GV : nullptr;
  };
  for (auto &F : M) {
    if (F.isDeclaration())
      continue;

    auto DirectAccess = collectInsts<Instruction>(F, [&](Instruction *I) {
      return ArrayGlobal(getLoadStorePointerOperand(I));
    });
    for (Instruction *I : DirectAccess) {
      unsigned PtrIdx = isa<LoadInst>(I) ? LoadInst::getPointerOperandIndex()
                                         : StoreInst::getPointerOperandIndex();
      auto *GV = cast<GlobalVariable>(I->getOperand(PtrIdx));
      auto *Base = GetElementPtrInst::CreateInBounds(
          GV->getValueType(), GV,
          {ConstantInt::get(I64Ty, 0), ConstantInt::get(I64Ty, 0)});
      Base->insertBefore(I->getIterator());
      I->setOperand(PtrIdx, Base);
    }

    auto ToFix = collectInsts<GetElementPtrInst>(F, [&](auto *GEP) {
      auto *GV = ArrayGlobal(GEP->getPointerOperand());
      return GEP->getNumIndices() == 1 && GV &&
             GEP->getSourceElementType() != GV->getValueType();
    });
    for (auto *GEP : ToFix) {
      auto *GV = cast<GlobalVariable>(GEP->getPointerOperand());
      auto *AT = cast<ArrayType>(GV->getValueType());
      Type *ElemTy = AT->getElementType();
      Type *SrcTy = GEP->getSourceElementType();
      Value *ElemIdx = GEP->idx_begin()->get();
      if (SrcTy != ElemTy) {
        uint64_t SrcSize = DL.getTypeAllocSize(SrcTy);
        uint64_t ElemSize = DL.getTypeAllocSize(ElemTy);
        auto *CI = dyn_cast<ConstantInt>(ElemIdx);
        if (!CI || ElemSize == 0)
          continue;
        uint64_t ByteOff = CI->getZExtValue() * SrcSize;
        if (ByteOff % ElemSize != 0)
          continue;
        ElemIdx = ConstantInt::get(I64Ty, ByteOff / ElemSize);
      }

      auto *NewGEP = GetElementPtrInst::Create(
          AT, GV, {ConstantInt::get(I64Ty, 0), ElemIdx}, "",
          GEP->getIterator());
      NewGEP->setIsInBounds(GEP->isInBounds());
      GEP->replaceAllUsesWith(NewGEP);
      GEP->eraseFromParent();
    }
  }
}

} // namespace metal
} // namespace llvm
