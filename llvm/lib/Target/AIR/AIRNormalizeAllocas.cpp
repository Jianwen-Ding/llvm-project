//===- AIRNormalizeAllocas.cpp - Pre-serialization IR cleanup ----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "AIRNormalizeAllocas.h"
#include "AIR.h"
#include "AIRAddressSpaces.h"
#include "AIRIRUtils.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/GlobalVariable.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"

using namespace llvm;

#define DEBUG_TYPE "air-normalize-allocas"

/// Walks users of V and returns true if any load (or store value) is float.
/// Recurses through GEP users.
static bool hasFloatUse(Value *V) {
  return any_of(V->users(), [](User *U) {
    if (auto *LI = dyn_cast<LoadInst>(U))
      return LI->getType()->isFloatTy();
    if (auto *SI = dyn_cast<StoreInst>(U))
      return SI->getValueOperand()->getType()->isFloatTy();
    return isa<GetElementPtrInst>(U) && hasFloatUse(U);
  });
}

/// Whether Ptr is a GEP whose source element type is not Ty.
static bool isGEPOfOtherType(const Value *Ptr, const Type *Ty) {
  auto *GEP = dyn_cast<GetElementPtrInst>(Ptr);
  return GEP && GEP->getSourceElementType() != Ty;
}

/// Whether Ptr is a GEP into a threadgroup global array of bfloat or half.
static bool isGEPIntoHalfArray(const Value *Ptr) {
  auto *GEP = dyn_cast<GetElementPtrInst>(Ptr);
  auto *GV = GEP ? dyn_cast<GlobalVariable>(GEP->getPointerOperand()) : nullptr;
  auto *AT = GV ? dyn_cast<ArrayType>(GV->getValueType()) : nullptr;
  return AT && (AT->getElementType()->isBFloatTy() ||
                AT->getElementType()->isHalfTy());
}

static bool normalizeAllocas(Module &M) {
  bool Changed = false;
  Type *I32 = Type::getInt32Ty(M.getContext());

  // Hoist allocas from non-entry blocks to the entry block.
  for (Function &F : M) {
    if (F.isDeclaration())
      continue;
    BasicBlock &Entry = F.getEntryBlock();
    Instruction *InsertPt = &*Entry.getFirstInsertionPt();
    for (BasicBlock &BB : drop_begin(F)) {
      for (Instruction &I : make_early_inc_range(BB)) {
        if (!isa<AllocaInst>(I))
          continue;
        I.moveBefore(InsertPt->getIterator());
        Changed = true;
      }
    }
  }

  for (Function &F : M) {
    for (Instruction &I : make_early_inc_range(instructions(F))) {
      // Normalize alloca i64 -> i32.
      if (auto *AI = dyn_cast<AllocaInst>(&I)) {
        auto *Size = dyn_cast<ConstantInt>(AI->getArraySize());
        if (Size && Size->getType()->isIntegerTy(64)) {
          AI->setOperand(0, ConstantInt::get(I32, Size->getZExtValue()));
          Changed = true;
        }
        continue;
      }

      // Insert ptr->ptr bitcast before store to device/threadgroup memory
      // when the pointer's typed pointee differs from the stored value type.
      // (An existing no-op bitcast already carries the typed-pointer change.)
      if (auto *SI = dyn_cast<StoreInst>(&I)) {
        Value *Ptr = SI->getPointerOperand();
        unsigned AS = SI->getPointerAddressSpace();
        Type *ValTy = SI->getValueOperand()->getType();
        if (!isa<BitCastInst>(Ptr) &&
            ((AS == metal::AS::Device && !ValTy->isFloatTy()) ||
             (AS == metal::AS::Threadgroup && isGEPOfOtherType(Ptr, ValTy)))) {
          metal::insertPointerBitCast(*SI, SI->getPointerOperandIndex());
          Changed = true;
        }
        continue;
      }

      // Insert ptr->ptr bitcast before load from TG memory when GEP source
      // type differs from the loaded value type.
      if (auto *LI = dyn_cast<LoadInst>(&I)) {
        if (LI->getPointerAddressSpace() == metal::AS::Threadgroup &&
            isGEPOfOtherType(LI->getPointerOperand(), LI->getType())) {
          metal::insertPointerBitCast(*LI, LI->getPointerOperandIndex());
          Changed = true;
        }
        continue;
      }

      // GEP source-type fixups.
      auto *GEP = dyn_cast<GetElementPtrInst>(&I);
      if (!GEP || GEP->getNumIndices() != 1)
        continue;
      unsigned AS = GEP->getPointerAddressSpace();
      Type *SrcTy = GEP->getSourceElementType();
      Value *Ptr = GEP->getPointerOperand();

      // Float GEP through bfloat/half TG global pointer: insert bitcast.
      if (AS == metal::AS::Threadgroup && SrcTy->isFloatTy() &&
          isGEPIntoHalfArray(Ptr)) {
        metal::insertPointerBitCast(*GEP, GEP->getPointerOperandIndex());
        Changed = true;
      }

      if ((AS != metal::AS::Device && AS != metal::AS::Threadgroup) ||
          (!SrcTy->isHalfTy() && !SrcTy->isBFloatTy()))
        continue;
      if (hasFloatUse(GEP)) {
        IRBuilder<> B(GEP);
        Value *Idx = GEP->getOperand(1);
        Value *NewIdx =
            B.CreateAShr(Idx, ConstantInt::get(Idx->getType(), 1), "idx_f");
        auto *NewGEP =
            B.CreateInBoundsGEP(B.getFloatTy(), Ptr, NewIdx, GEP->getName());
        GEP->replaceAllUsesWith(NewGEP);
        GEP->eraseFromParent();
        Changed = true;
      } else if (SrcTy->isBFloatTy() && !isa<BitCastInst>(Ptr)) {
        metal::insertPointerBitCast(*GEP, GEP->getPointerOperandIndex());
        Changed = true;
      }
    }
  }

  return Changed;
}

AIR_DEFINE_MODULE_PASS(AIRNormalizeAllocas, normalizeAllocas, DEBUG_TYPE,
                       "AIR Normalize Allocas")
