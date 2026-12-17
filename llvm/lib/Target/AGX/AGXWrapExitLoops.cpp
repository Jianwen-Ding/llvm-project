//===-- AGXWrapExitLoops.cpp - Unsigned wrap exits as sign tests ----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Loop strength reduction (clang's, before PTX) writes a lane-strided loop of
// a constant bound,
//
//   for (int c = lane; c < 64; c += 32) ...
//
// with an index offset by the bound that runs up to zero, its exit the
// unsigned wrap of the step (the PTX: or.b32 %r, %lane, -32 ... add.s32
// %n, %r, 32; setp.lt.u32 %p, %n, %r), which instcombine turns into
//
//   %i = phi i32 [ %lane.or.minus32, %ph ], [ %i.next, %latch ]
//   %i.next = add i32 %i, 32
//   %c = icmp ugt i32 %i, -33                  ; continue while i + 32 wraps
//
// Scalar evolution cannot count it (an increasing value compared "greater
// than"), so the loop unroller leaves a loop of at most two trips, and each
// trip waits for its own loads.
//
// Where i rises by a positive constant from a start whose signed range lies
// in [C + 1, -1] (C + 1 at least 2^31), i >u C holds exactly while i is
// negative: i stays at or above the start, and i + step does not wrap while
// i < 0. The test becomes i <s 0, which scalar evolution counts (here: at
// most two trips).
//
//===----------------------------------------------------------------------===//

#include "AGX.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Analysis/ScalarEvolutionExpressions.h"
#include "llvm/IR/Instructions.h"
#include "llvm/Support/CommandLine.h"

using namespace llvm;

#define DEBUG_TYPE "agx-wrap-exit-loops"

static cl::opt<bool> EnableWrapExitLoops(
    "agx-wrap-exit-loops", cl::init(true), cl::Hidden,
    cl::desc("A loop's exit on an increasing index's unsigned wrap as a "
             "sign test, which scalar evolution counts"));

/// Rewrites L's latch test if it is such a wrap test.
static bool rewriteExit(Loop *L, ScalarEvolution &SE) {
  BasicBlock *Latch = L->getLoopLatch();
  if (!Latch || L->getExitingBlock() != Latch)
    return false;
  auto *Br = dyn_cast<CondBrInst>(Latch->getTerminator());
  if (!Br)
    return false;
  auto *Cmp = dyn_cast<ICmpInst>(Br->getCondition());
  if (!Cmp || !Cmp->hasOneUse() || !Cmp->getOperand(0)->getType()->isIntegerTy())
    return false;
  bool ContinueOnTrue = Br->getSuccessor(0) == L->getHeader();
  ICmpInst::Predicate P = Cmp->getPredicate();
  if (!ContinueOnTrue)
    P = ICmpInst::getInversePredicate(P);
  Value *X = Cmp->getOperand(0), *Y = Cmp->getOperand(1);
  if (isa<ConstantInt>(X)) {
    std::swap(X, Y);
    P = ICmpInst::getSwappedPredicate(P);
  }
  auto *CI = dyn_cast<ConstantInt>(Y);
  if (!CI)
    return false;
  // continue while X >u C (X >=u C: X >u C - 1)
  APInt Lo = CI->getValue();
  if (P == ICmpInst::ICMP_UGT)
    ++Lo;
  else if (P != ICmpInst::ICMP_UGE)
    return false;
  // [Lo, UMAX] all negative
  if (Lo.isZero() || !Lo.isNegative())
    return false;
  auto *AR = dyn_cast<SCEVAddRecExpr>(SE.getSCEV(X));
  if (!AR || AR->getLoop() != L || !AR->isAffine())
    return false;
  auto *Step = dyn_cast<SCEVConstant>(AR->getStepRecurrence(SE));
  if (!Step || !Step->getAPInt().isStrictlyPositive())
    return false;
  ConstantRange Start = SE.getSignedRange(AR->getStart());
  if (Start.getSignedMin().slt(Lo) || !Start.getSignedMax().isNegative())
    return false;
  ICmpInst *New = new ICmpInst(
      Cmp->getIterator(),
      ContinueOnTrue ? ICmpInst::ICMP_SLT : ICmpInst::ICMP_SGE, X,
      ConstantInt::get(X->getType(), 0), Cmp->getName() + ".sign");
  Cmp->replaceAllUsesWith(New);
  Cmp->eraseFromParent();
  return true;
}

PreservedAnalyses AGXWrapExitLoopsPass::run(Function &F,
                                            FunctionAnalysisManager &AM) {
  if (!EnableWrapExitLoops)
    return PreservedAnalyses::all();
  auto &LI = AM.getResult<LoopAnalysis>(F);
  auto &SE = AM.getResult<ScalarEvolutionAnalysis>(F);
  bool Changed = false;
  for (Loop *L : LI.getLoopsInPreorder())
    if (rewriteExit(L, SE)) {
      SE.forgetLoop(L);
      Changed = true;
    }
  if (!Changed)
    return PreservedAnalyses::all();
  PreservedAnalyses PA;
  PA.preserveSet<CFGAnalyses>();
  PA.preserve<LoopAnalysis>();
  PA.preserve<ScalarEvolutionAnalysis>();
  return PA;
}
