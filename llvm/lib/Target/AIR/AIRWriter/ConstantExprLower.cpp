//===- ConstantExprLower.cpp - Lower ConstantExprs to instructions --------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "ConstantExprLower.h"
#include "AIRAddressSpaces.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Instructions.h"

using namespace llvm;

namespace llvm {
namespace metal {

// A constant byte offset into a threadgroup array of floats (GEP, the
// instruction form of an i8 getelementptr expression used by I) at a whole
// number of floats: the float GEP of the array's first element (one F already
// has, or a new one at its entry) that replaces it before I. Null otherwise.
static Instruction *lowerTGFloatByteGEP(GetElementPtrInst *GEP, Instruction *I,
                                        Function &F) {
  if (!GEP->getSourceElementType()->isIntegerTy(8) ||
      GEP->getPointerAddressSpace() != metal::AS::Threadgroup ||
      GEP->getNumIndices() != 1)
    return nullptr;
  auto *GV = dyn_cast<GlobalVariable>(GEP->getPointerOperand());
  auto *AT = GV ? dyn_cast<ArrayType>(GV->getValueType()) : nullptr;
  auto *CI = dyn_cast<ConstantInt>(GEP->idx_begin()->get());
  if (!AT || !AT->getElementType()->isFloatTy() || !CI)
    return nullptr;
  Type *FloatTy = AT->getElementType();
  Type *I64Ty = Type::getInt64Ty(F.getContext());
  unsigned FloatSize = F.getDataLayout().getTypeAllocSize(FloatTy);
  uint64_t ByteOff = CI->getZExtValue();
  if (ByteOff % FloatSize != 0)
    return nullptr;

  Value *FloatBase = nullptr;
  for (auto *U : GV->users()) {
    auto *BaseGEP = dyn_cast<GetElementPtrInst>(U);
    // (GEP itself is a user without a parent)
    if (BaseGEP && BaseGEP->getParent() && BaseGEP->getFunction() == &F &&
        BaseGEP->getSourceElementType() == AT &&
        BaseGEP->getNumIndices() == 2) {
      FloatBase = BaseGEP;
      break;
    }
  }
  if (!FloatBase) {
    auto *NewBaseGEP = GetElementPtrInst::CreateInBounds(
        AT, GV, {ConstantInt::get(I64Ty, 0), ConstantInt::get(I64Ty, 0)});
    NewBaseGEP->insertBefore(F.getEntryBlock().getFirstInsertionPt());
    FloatBase = NewBaseGEP;
  }
  auto *FloatGEP = GetElementPtrInst::CreateInBounds(
      FloatTy, FloatBase, {ConstantInt::get(I64Ty, ByteOff / FloatSize)});
  FloatGEP->insertBefore(I->getIterator());
  return FloatGEP;
}

void lowerConstantExprs(Module &M) {
  for (auto &F : M) {
    if (F.isDeclaration())
      continue;
    SmallVector<std::pair<Instruction *, unsigned>, 32> Worklist;
    DenseMap<std::pair<BasicBlock *, ConstantExpr *>, Instruction *> PhiOperands;
    bool Changed = true;
    while (Changed) {
      Changed = false;
      Worklist.clear();
      for (auto &BB : F)
        for (auto &I : BB)
          for (unsigned J = 0; J < I.getNumOperands(); J++)
            if (isa<ConstantExpr>(I.getOperand(J)))
              Worklist.push_back({&I, J});
      for (auto &[I, OpIdx] : Worklist) {
        Changed = true;
        auto *CE = cast<ConstantExpr>(I->getOperand(OpIdx));
        Instruction *NewI = CE->getAsInstruction();

        if (auto *GEP = dyn_cast<GetElementPtrInst>(NewI))
          if (Instruction *FloatGEP = lowerTGFloatByteGEP(GEP, I, F)) {
            I->setOperand(OpIdx, FloatGEP);
            NewI->deleteValue();
            continue;
          }

        // (before a phi it would break the grouping of phis, and not dominate
        // the edge: it goes at the end of the incoming block, once per block,
        // since a phi must have one value for a block it lists twice)
        if (auto *PN = dyn_cast<PHINode>(I)) {
          BasicBlock *In = PN->getIncomingBlock(OpIdx);
          auto [It, New] = PhiOperands.try_emplace({In, CE}, NewI);
          if (New)
            NewI->insertBefore(In->getTerminator()->getIterator());
          else
            NewI->deleteValue();
          PN->setIncomingValue(OpIdx, It->second);
          continue;
        }
        NewI->insertBefore(I->getIterator());
        I->setOperand(OpIdx, NewI);
      }
    }
  }
}

} // namespace metal
} // namespace llvm
