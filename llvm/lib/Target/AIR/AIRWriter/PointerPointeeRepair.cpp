//===- PointerPointeeRepair.cpp - Pointer/pointee type agreement ----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The Metal v1 typed-pointer reader requires every pointer-consuming record
// (phi, select, load/store, call arg) to agree with the pointee the writer
// emits for the pointer. These transforms pin disagreeing edges through an
// identity bitcast (recorded in the PTM) or repoint them, one mismatch class
// per function.
//
//===----------------------------------------------------------------------===//

#include "PointerPointeeRepair.h"
#include "PointeeRules.h"
#include "PointerRepairUtil.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/Instructions.h"

#include "llvm/IR/IntrinsicInst.h"

using namespace llvm;

namespace llvm {
namespace metal {

// A null pointer written with the pointee Pointee: an inttoptr of zero before
// Before (a constant has its one written type).
static Value *typedNull(Type *PtrTy, Type *Pointee, Instruction *Before,
                        PointeeTypeMap &PTM) {
  auto *Zero = ConstantInt::get(Type::getInt64Ty(PtrTy->getContext()), 0);
  auto *I2P = new IntToPtrInst(Zero, PtrTy, "", Before->getIterator());
  PTM.set(I2P, Pointee);
  return I2P;
}

void fixPhiIncomingTypes(Module &M, PointeeTypeMap &PTM) {
  for (auto &F : M) {
    if (F.isDeclaration())
      continue;
    for (auto &BB : F)
      for (auto &I : BB) {
        auto *PN = dyn_cast<PHINode>(&I);
        if (!PN)
          break;
        if (!PN->getType()->isPointerTy())
          continue;

        Type *PhiPointee = requiredPhiPointee(PN, PTM);
        if (!PhiPointee)
          continue;
        for (unsigned J = 0; J < PN->getNumIncomingValues(); ++J) {
          Value *In = PN->getIncomingValue(J);
          Instruction *Before = PN->getIncomingBlock(J)->getTerminator();
          // (a global variable is a Constant too: it is retyped like any
          // other incoming pointer; other constants but null stay)
          if (isa<ConstantPointerNull>(In))
            PN->setIncomingValue(
                J, typedNull(In->getType(), PhiPointee, Before, PTM));
          else if ((!isa<Constant>(In) || isa<GlobalVariable>(In)) &&
                   writtenPointee(In, PTM) != PhiPointee)
            PN->setIncomingValue(
                J, retypePointerVia(In, PhiPointee, Before, PTM));
        }

        PTM.set(PN, PhiPointee);
      }
  }
}

void fixSelectPointerArms(Module &M, PointeeTypeMap &PTM) {
  auto pointeeOf = [&](Value *V) -> Type * {
    if (isa<ConstantPointerNull>(V))
      return nullptr;
    return effectivePointee(V, PTM);
  };
  auto Selects = collectInsts<SelectInst>(M, [&](SelectInst *S) {
    if (!S->getType()->isPointerTy())
      return false;
    Value *T = S->getTrueValue(), *F = S->getFalseValue();
    if (isa<ConstantPointerNull>(T) || isa<ConstantPointerNull>(F))
      return true;
    Type *Use = PointeeTypeMap::inferFromUsage(S);
    return pointeeOf(T) != pointeeOf(F) ||
           (Use && (pointeeOf(T) != Use || pointeeOf(F) != Use));
  });
  for (auto *S : Selects) {
    Value *T = S->getTrueValue(), *F = S->getFalseValue();
    Type *Pointee = PointeeTypeMap::inferFromUsage(S);
    if (!Pointee)
      Pointee = requiredSelectPointee(S, PTM);
    if (!Pointee)
      continue;
    if (pointeeOf(T) != Pointee || isa<ConstantPointerNull>(T))
      S->setOperand(1, retypePointerVia(T, Pointee, S, PTM));
    if (pointeeOf(F) != Pointee || isa<ConstantPointerNull>(F))
      S->setOperand(2, retypePointerVia(F, Pointee, S, PTM));
    PTM.set(S, Pointee);
  }
}

void fixAccessTypeMismatch(Module &M, PointeeTypeMap &PTM) {
  auto Fix = collectInsts<Instruction>(M, [&](Instruction *I) {
    Value *Ptr = getLoadStorePointerOperand(I);
    if (!Ptr || isa<BitCastInst>(Ptr))
      return false;
    Type *AccessTy = getLoadStoreType(I);
    if (AccessTy->isVectorTy() || isa<IntToPtrInst>(Ptr) ||
        isa<ConstantPointerNull>(Ptr))
      return true;
    Type *Pointee = effectivePointee(Ptr, PTM);
    return Pointee && Pointee != AccessTy;
  });
  for (Instruction *I : Fix) {
    unsigned PtrIdx = isa<LoadInst>(I) ? LoadInst::getPointerOperandIndex()
                                       : StoreInst::getPointerOperandIndex();
    I->setOperand(PtrIdx, retypePointerVia(I->getOperand(PtrIdx),
                                           getLoadStoreType(I), I, PTM));
  }
}

void fixMMAPointerSuffixMismatch(Module &M, PointeeTypeMap &PTM) {
  auto &Ctx = M.getContext();
  auto Calls = collectInsts<CallInst>(M, [](CallInst *CI) {
    return CI->getCalledFunction() &&
           CI->getCalledFunction()->getName().starts_with(
               "air.simdgroup_matrix_8x8_");
  });
  for (auto *CI : Calls) {
    StringRef Name = CI->getCalledFunction()->getName();
    Type *Elem = mmaElemFromName(Name, Ctx);
    if (!Elem)
      continue;
    for (unsigned J = 0; J < CI->arg_size(); J++) {
      Value *Op = CI->getArgOperand(J);
      if (!Op->getType()->isPointerTy())
        continue;
      if (Elem->isFloatTy() && !isa<Constant>(Op)) {

        Type *Pointee = effectivePointee(Op, PTM);
        if (!Pointee || Pointee == Elem)
          continue;
      }
      if (isa<BitCastInst>(Op) || isa<AllocaInst>(Op))
        continue;
      CI->setArgOperand(J, retypePointerVia(Op, Elem, CI, PTM));
    }
  }
}

void fixAtomicPointerArgs(Module &M, PointeeTypeMap &PTM) {
  auto &Ctx = M.getContext();
  auto Calls = collectInsts<CallInst>(M, [](CallInst *CI) {
    Function *Callee = CI->getCalledFunction();
    return Callee && Callee->getName().starts_with("air.atomic.") &&
           CI->arg_size() > 0 && CI->getArgOperand(0)->getType()->isPointerTy();
  });
  for (auto *CI : Calls) {
    Type *Want =
        atomicPointeeFromName(CI->getCalledFunction()->getName(), Ctx);
    Value *Ptr = CI->getArgOperand(0);
    unsigned AS = Ptr->getType()->getPointerAddressSpace();
    if (!Want || (AS != 1 && AS != 3) || isa<ConstantPointerNull>(Ptr))
      continue;
    Type *Have = writtenPointee(Ptr, PTM);
    if (!Have || Have == Want)
      continue;
    CI->setArgOperand(0, retypePointerVia(Ptr, Want, CI, PTM));
  }
}

void fixGlobalGEPBases(Module &M, PointeeTypeMap &PTM) {
  auto GEPs = collectInsts<GetElementPtrInst>(M, [](GetElementPtrInst *G) {
    auto *GV = dyn_cast<GlobalVariable>(G->getPointerOperand());
    return GV && GV->getValueType() != G->getSourceElementType();
  });
  for (auto *G : GEPs)
    G->setOperand(0, retypePointerVia(G->getPointerOperand(),
                                      G->getSourceElementType(), G, PTM));
}

void fixMemIntrinsicPointers(Module &M, PointeeTypeMap &PTM) {
  Type *I8 = Type::getInt8Ty(M.getContext());
  auto Calls = collectInsts<MemIntrinsic>(M, [](MemIntrinsic *) { return true; });
  for (auto *MI : Calls)
    for (unsigned J = 0, N = MI->arg_size(); J != N; ++J) {
      Value *A = MI->getArgOperand(J);
      if (!A->getType()->isPointerTy() || isa<ConstantPointerNull>(A))
        continue;
      if (writtenPointee(A, PTM) != I8)
        MI->setArgOperand(J, retypePointerVia(A, I8, MI, PTM));
    }
}

void fixComparePointerTypes(Module &M, PointeeTypeMap &PTM) {
  auto Cmps = collectInsts<ICmpInst>(M, [](ICmpInst *C) {
    return C->getOperand(0)->getType()->isPointerTy();
  });
  for (auto *C : Cmps) {
    Value *A = C->getOperand(0), *B = C->getOperand(1);
    bool NullA = isa<ConstantPointerNull>(A), NullB = isa<ConstantPointerNull>(B);
    if (NullA && NullB)
      continue;
    // (null takes the other's type, as a phi's does)
    if (NullA || NullB) {
      Value *Other = NullA ? B : A;
      if (Type *Pointee = writtenPointee(Other, PTM))
        C->setOperand(NullA ? 0 : 1,
                      typedNull(Other->getType(), Pointee, C, PTM));
      continue;
    }
    Type *PA = writtenPointee(A, PTM), *PB = writtenPointee(B, PTM);
    if (PA && PB && PA != PB)
      C->setOperand(1, retypePointerVia(B, PA, C, PTM));
  }
}

void removeRedundantBitcasts(Module &M, PointeeTypeMap &PTM) {
  auto ToRemove = collectInsts<BitCastInst>(M, [&](BitCastInst *BC) {
    Type *SrcPT = PTM.get(BC->getOperand(0));
    return BC->getSrcTy() == BC->getDestTy() && SrcPT && SrcPT == PTM.get(BC);
  });
  for (auto *BC : ToRemove) {
    PTM.remove(BC);
    BC->replaceAllUsesWith(BC->getOperand(0));
    BC->eraseFromParent();
  }
}

} // namespace metal
} // namespace llvm
