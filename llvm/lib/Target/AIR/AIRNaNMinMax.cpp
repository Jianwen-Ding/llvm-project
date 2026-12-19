//===- AIRNaNMinMax.cpp - NaN-propagating min/max lowering --------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "AIRNaNMinMax.h"
#include "AIR.h"
#include "AIRIRUtils.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/Module.h"
#include "llvm/InitializePasses.h"
#include "llvm/Transforms/Utils/LoopUtils.h"
#include <functional>
#include <numeric>

using namespace llvm;

#define DEBUG_TYPE "air-nan-min-max"

static const Intrinsic::ID MinMaxIDs[] = {Intrinsic::minimum,
                                          Intrinsic::maximum, Intrinsic::minnum,
                                          Intrinsic::maxnum};

// Builds what replaces a call (null to keep the call).
using CallRewrite = std::function<Value *(IRBuilder<> &, CallInst *)>;

// Rewrites the calls of each declaration of one of the intrinsics Ids for
// which Prepare returns a rewrite, and erases the declarations left unused.
static bool rewriteIntrinsicCalls(
    Module &M, ArrayRef<Intrinsic::ID> Ids,
    function_ref<CallRewrite(Function &, Intrinsic::ID)> Prepare) {
  bool Changed = false;
  for (Intrinsic::ID ID : Ids) {
    SmallVector<Function *, 4> Decls;
    for (Function &F : M)
      if (F.getIntrinsicID() == ID)
        Decls.push_back(&F);
    for (Function *F : Decls) {
      CallRewrite Rewrite = Prepare(*F, ID);
      if (!Rewrite)
        continue;
      for (CallInst *CI : metal::directCalls(*F)) {
        IRBuilder<> B(CI);
        Value *R = Rewrite(B, CI);
        if (!R)
          continue;
        CI->replaceAllUsesWith(R);
        CI->eraseFromParent();
        Changed = true;
      }
      if (F->use_empty())
        F->eraseFromParent();
    }
  }
  return Changed;
}

static bool splitWideVectorMinMax(Module &M) {
  return rewriteIntrinsicCalls(
      M, MinMaxIDs, [&](Function &F, Intrinsic::ID ID) -> CallRewrite {
        auto *VTy = dyn_cast<FixedVectorType>(F.getReturnType());
        if (!VTy || VTy->getNumElements() <= 4)
          return nullptr;
        unsigned N = VTy->getNumElements();
        unsigned Chunk = (N % 4 == 0) ? 4 : ((N % 2 == 0) ? 2 : 1);
        Function *Narrow = Intrinsic::getOrInsertDeclaration(
            &M, ID, {FixedVectorType::get(VTy->getElementType(), Chunk)});
        return [=](IRBuilder<> &B, CallInst *CI) {
          Value *Acc = PoisonValue::get(VTy);
          for (unsigned Base = 0; Base < N; Base += Chunk) {
            SmallVector<int, 4> Idx(Chunk);
            std::iota(Idx.begin(), Idx.end(), Base);
            Value *Ac = B.CreateShuffleVector(CI->getArgOperand(0), Idx);
            Value *Bc = B.CreateShuffleVector(CI->getArgOperand(1), Idx);
            Value *S = B.CreateCall(Narrow, {Ac, Bc});
            for (unsigned I = 0; I < Chunk; ++I)
              Acc = B.CreateInsertElement(Acc, B.CreateExtractElement(S, I),
                                          Base + I);
          }
          return Acc;
        };
      });
}

// The elements of Vec folded in order with the operation of the reduction
// ID, starting from Start (from the first element when null).
static Value *foldReduce(IRBuilder<> &B, Intrinsic::ID ID, Value *Vec,
                         Value *Start) {
  unsigned N = cast<FixedVectorType>(Vec->getType())->getNumElements();
  unsigned Opc = getArithmeticReductionInstruction(ID);
  bool IsMinMax = Opc == Instruction::ICmp || Opc == Instruction::FCmp;
  Intrinsic::ID MinMax =
      IsMinMax ? getMinMaxReductionIntrinsicOp(ID) : Intrinsic::not_intrinsic;
  Value *Acc = Start ? Start : B.CreateExtractElement(Vec, uint64_t(0));
  for (unsigned I = Start ? 0 : 1; I < N; ++I) {
    Value *E = B.CreateExtractElement(Vec, I);
    Acc = IsMinMax ? B.CreateBinaryIntrinsic(MinMax, Acc, E)
                   : B.CreateBinOp(Instruction::BinaryOps(Opc), Acc, E);
  }
  return Acc;
}

static bool expandVectorReductions(Module &M) {
  static const Intrinsic::ID Reduces[] = {
      Intrinsic::vector_reduce_fadd,     Intrinsic::vector_reduce_fmul,
      Intrinsic::vector_reduce_add,      Intrinsic::vector_reduce_mul,
      Intrinsic::vector_reduce_and,      Intrinsic::vector_reduce_or,
      Intrinsic::vector_reduce_xor,      Intrinsic::vector_reduce_fmax,
      Intrinsic::vector_reduce_fmin,     Intrinsic::vector_reduce_fmaximum,
      Intrinsic::vector_reduce_fminimum, Intrinsic::vector_reduce_umax,
      Intrinsic::vector_reduce_umin,     Intrinsic::vector_reduce_smax,
      Intrinsic::vector_reduce_smin};
  return rewriteIntrinsicCalls(
      M, Reduces, [](Function &, Intrinsic::ID ID) -> CallRewrite {
        return [ID](IRBuilder<> &B, CallInst *CI) {
          // The ordered reductions take a start value first.
          bool Ordered = ID == Intrinsic::vector_reduce_fadd ||
                         ID == Intrinsic::vector_reduce_fmul;
          return foldReduce(B, ID, CI->getArgOperand(Ordered ? 1 : 0),
                            Ordered ? CI->getArgOperand(0) : nullptr);
        };
      });
}

static bool promoteBF16MinMax(Module &M) {
  return rewriteIntrinsicCalls(
      M, MinMaxIDs, [&](Function &F, Intrinsic::ID ID) -> CallRewrite {
        if (!F.getReturnType()->isBFloatTy())
          return nullptr;
        Function *F32 = Intrinsic::getOrInsertDeclaration(
            &M, ID, {Type::getFloatTy(M.getContext())});
        return [F32](IRBuilder<> &B, CallInst *CI) {
          Value *A = B.CreateFPExt(CI->getArgOperand(0), B.getFloatTy());
          Value *Bv = B.CreateFPExt(CI->getArgOperand(1), B.getFloatTy());
          return B.CreateFPTrunc(B.CreateCall(F32, {A, Bv}), CI->getType());
        };
      });
}

static bool nanMinMax(Module &M, bool SignedZeros) {
  bool Changed = expandVectorReductions(M);
  Changed |= splitWideVectorMinMax(M);
  Changed |= promoteBF16MinMax(M);
  SmallVector<CallInst *, 16> Calls;
  for (Function &F : M) {
    Intrinsic::ID ID = F.getIntrinsicID();
    if (ID != Intrinsic::minimum && ID != Intrinsic::maximum)
      continue;
    append_range(Calls, metal::directCalls(F));
  }
  for (CallInst *CI : Calls) {
    IRBuilder<> B(CI->getNextNode());
    Value *A = CI->getArgOperand(0);
    Value *Bv = CI->getArgOperand(1);
    // On Metal, air.fmin/fmax do not order signed zeros: of two zeros,
    // minimum is -0 if either is (the OR of the encodings) and maximum +0 if
    // either is (their AND).
    Value *Ordered = CI;
    if (SignedZeros) {
      Type *ITy = CI->getType()->getWithNewType(
          B.getIntNTy(CI->getType()->getScalarSizeInBits()));
      Value *IA = B.CreateBitCast(A, ITy);
      Value *IB = B.CreateBitCast(Bv, ITy);
      Value *Or = B.CreateOr(IA, IB);
      Value *BothZero = B.CreateICmpEQ(
          B.CreateShl(Or, 1), Constant::getNullValue(ITy), "zero_check");
      Value *Zero = B.CreateBitCast(
          CI->getIntrinsicID() == Intrinsic::minimum ? Or : B.CreateAnd(IA, IB),
          CI->getType());
      Ordered = B.CreateSelect(BothZero, Zero, CI);
    }
    Value *IsNaN = B.CreateFCmpUNO(A, Bv, "nan_check");
    Value *NaN = ConstantFP::getNaN(CI->getType());
    Value *Sel = B.CreateSelect(IsNaN, NaN, Ordered, CI->getName() + ".nan");
    CI->replaceUsesWithIf(Sel, [&](Use &U) {
      return U.getUser() != Ordered && U.getUser() != Sel;
    });
    Changed = true;
  }
  return Changed;
}

PreservedAnalyses AIRNaNMinMaxPass::run(Module &M,
                                          ModuleAnalysisManager &AM) {
  return nanMinMax(M, /*SignedZeros=*/true) ? PreservedAnalyses::none()
                                             : PreservedAnalyses::all();
}

bool AIRNaNMinMaxLegacy::runOnModule(Module &M) {
  return nanMinMax(M, SignedZeros);
}

char AIRNaNMinMaxLegacy::ID = 0;

INITIALIZE_PASS(AIRNaNMinMaxLegacy, DEBUG_TYPE, "AIR NaN-safe min/max",
                false, false)

ModulePass *llvm::createAIRNaNMinMaxLegacyPass(bool SignedZeros) {
  return new AIRNaNMinMaxLegacy(SignedZeros);
}
