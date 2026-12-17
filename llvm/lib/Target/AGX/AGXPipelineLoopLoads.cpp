//===-- AGXPipelineLoopLoads.cpp - Next trip's loads issued a trip early ---===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A grid-stride loop of double arithmetic, which is software on AGX (dozens
// of instructions an operation), is not unrolled (its copies are mostly code
// to fetch), so each trip waits for its own loads before its work:
//
//   for (i = start; i < n; i += stride)  s = fma(x[i], y[i], s);
//
// Here the device loads of such a one-block loop whose addresses follow from
// the loop's phis are issued a trip ahead: the preheader loads the first
// trip's values, and each trip loads the next trip's (the phis' next values
// where the loop continues, this trip's own where it exits: a load that the
// loop does anyway), which its work then hides.
//
//   v0 = load a(start)
//   loop: v = phi [v0, ph], [v', loop]
//         i' = i + stride;  c = i' < n
//         v' = load a(c ? i' : i)
//         s = fma(v, ..., s)
//         br c, loop, exit
//
// Nothing in the loop may write memory or synchronize, so a load issued a
// trip early reads what it would have read. The new loads carry
// !agx.load.ahead (MachineMemOperand flag AGX::MOAhead), which keeps them
// ahead of the trip's work in scheduling (AGXMemCluster): read only by the
// next trip, the bottom-up scheduler would put them at the trip's end.
// ddot 20.56 -> 17.68 us (L16-E364); loops of plain heavy work were slower
// with the extra live values (q8_matvec +33%), hence -agx-loads-trip-ahead-
// min-size off.
//
//===----------------------------------------------------------------------===//

#include "AGX.h"
#include "Utils/AGXBaseInfo.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Operator.h"
#include "llvm/InitializePasses.h"
#include "llvm/Pass.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Transforms/Utils/Local.h"

using namespace llvm;

#define DEBUG_TYPE "agx-pipeline-loop-loads"

static cl::opt<unsigned> PipelineLoopLoadsMax(
    "agx-loads-trip-ahead", cl::init(8), cl::Hidden,
    cl::desc("Most device loads of a one-block loop of double arithmetic "
             "issued a trip ahead (0: off)"));

static cl::opt<unsigned> PipelineLoopLoadsMinSize(
    "agx-loads-trip-ahead-min-size", cl::init(0), cl::Hidden,
    cl::desc("Also a loop of at least this many instructions without double "
             "arithmetic (0: only double arithmetic)"));

namespace {

class AGXPipelineLoopLoads : public FunctionPass {
public:
  static char ID;
  AGXPipelineLoopLoads() : FunctionPass(ID) {}
  StringRef getPassName() const override { return "AGX Pipeline Loop Loads"; }
  bool runOnFunction(Function &F) override;
  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.addRequired<LoopInfoWrapperPass>();
    AU.setPreservesCFG();
    AU.addPreserved<LoopInfoWrapperPass>();
    AU.addPreserved<DominatorTreeWrapperPass>();
  }
};

} // namespace

char AGXPipelineLoopLoads::ID = 0;

INITIALIZE_PASS_BEGIN(AGXPipelineLoopLoads, DEBUG_TYPE,
                      "AGX Pipeline Loop Loads", false, false)
INITIALIZE_PASS_DEPENDENCY(LoopInfoWrapperPass)
INITIALIZE_PASS_END(AGXPipelineLoopLoads, DEBUG_TYPE, "AGX Pipeline Loop Loads",
                    false, false)

FunctionPass *llvm::createAGXPipelineLoopLoadsPass() {
  return new AGXPipelineLoopLoads();
}

/// Collects into Slice the instructions of BB that V is computed from (V
/// included), in no order, and into Phis the phis of BB among them. False if
/// one of them is not pure arithmetic (a load, a call, anything that may
/// trap or have side effects).
static bool sliceOf(Value *V, BasicBlock *BB,
                    SmallPtrSetImpl<Instruction *> &Slice,
                    SmallSetVector<PHINode *, 4> &Phis) {
  SmallVector<Value *, 8> Work{V};
  while (!Work.empty()) {
    auto *I = dyn_cast<Instruction>(Work.pop_back_val());
    if (!I || I->getParent() != BB)
      continue;
    if (auto *P = dyn_cast<PHINode>(I)) {
      Phis.insert(P);
      continue;
    }
    if (!Slice.insert(I).second)
      continue;
    if (isa<LoadInst>(I) || isa<CallBase>(I) || I->mayHaveSideEffects() ||
        I->mayReadOrWriteMemory() || !isSafeToSpeculativelyExecute(I))
      return false;
    append_range(Work, I->operands());
  }
  return true;
}

/// Clones Slice's instructions that V needs before InsertPt, each phi
/// replaced as Map says; returns V's clone (V itself if outside the slice).
static Value *cloneSlice(Value *V, const SmallPtrSetImpl<Instruction *> &Slice,
                         DenseMap<Value *, Value *> &Map,
                         Instruction *InsertPt) {
  if (auto It = Map.find(V); It != Map.end())
    return It->second;
  auto *I = dyn_cast<Instruction>(V);
  if (!I || !Slice.contains(I))
    return V;
  Instruction *C = I->clone();
  for (Use &U : C->operands())
    U.set(cloneSlice(U.get(), Slice, Map, InsertPt));
  C->insertBefore(InsertPt->getIterator());
  C->setName(I->getName() + ".ahead");
  Map[V] = C;
  return C;
}

static bool pipelineLoop(Loop *L) {
  BasicBlock *BB = L->getHeader();
  BasicBlock *PH = L->getLoopPreheader();
  if (L->getNumBlocks() != 1 || !PH || L->getLoopLatch() != BB)
    return false;
  auto *Br = dyn_cast<CondBrInst>(BB->getTerminator());
  if (!Br)
    return false;
  bool ContinueOnTrue = Br->getSuccessor(0) == BB;
  if (Br->getSuccessor(ContinueOnTrue ? 1 : 0) == BB)
    return false;

  bool Heavy = false;
  SmallVector<LoadInst *, 8> Loads;
  for (Instruction &I : *BB) {
    if (auto *LdI = dyn_cast<LoadInst>(&I)) {
      if (!LdI->isSimple())
        return false;
      if (LdI->getPointerAddressSpace() == AGX::DEVICE_ADDRESS)
        Loads.push_back(LdI);
      continue;
    }
    // (a call that writes no memory, the arithmetic's intrinsics, whatever
    // their declarations say of unwinding)
    if (auto *CB = dyn_cast<CallBase>(&I)) {
      if (!CB->onlyReadsMemory() || CB->isConvergent())
        return false;
    } else if (I.mayWriteToMemory() || I.isFenceLike() ||
               I.mayHaveSideEffects())
      return false;
    if (isa<FPMathOperator>(I) && I.getType()->isDoubleTy())
      Heavy = true;
  }
  if (PipelineLoopLoadsMinSize && BB->size() >= PipelineLoopLoadsMinSize)
    Heavy = true;
  if (!Heavy || Loads.empty())
    return false;

  // The continue test and the address slices, pure arithmetic of the phis.
  SmallPtrSet<Instruction *, 16> Slice;
  SmallSetVector<PHINode *, 4> Phis;
  if (!sliceOf(Br->getCondition(), BB, Slice, Phis))
    return false;
  SmallVector<LoadInst *, 8> Ahead;
  for (LoadInst *LdI : Loads) {
    SmallPtrSet<Instruction *, 16> S;
    SmallSetVector<PHINode *, 4> P;
    // (a gather, or an address of no phi, stays)
    if (!sliceOf(LdI->getPointerOperand(), BB, S, P) || P.empty())
      continue;
    if (Ahead.size() == PipelineLoopLoadsMax)
      break;
    Ahead.push_back(LdI);
    Slice.insert(S.begin(), S.end());
    Phis.insert(P.begin(), P.end());
  }
  if (Ahead.empty())
    return false;
  // each phi's next value, pure arithmetic too (its phis' next values are
  // not needed: only the phi's own)
  for (unsigned K = 0; K < Phis.size(); ++K) {
    PHINode *P = Phis[K];
    if (P->getType()->isFloatingPointTy() || P->getType()->isVectorTy())
      return false;
    if (!sliceOf(P->getIncomingValueForBlock(BB), BB, Slice, Phis))
      return false;
  }

  // The slice moves ahead of the first load (in order: it is pure, and its
  // operands are phis, values from outside, or the slice itself).
  Instruction *InsertPt = Ahead.front();
  for (LoadInst *LdI : Ahead)
    if (LdI->comesBefore(InsertPt))
      InsertPt = LdI;
  SmallVector<Instruction *, 16> Move;
  for (Instruction &I : *BB)
    if (Slice.contains(&I) && InsertPt->comesBefore(&I))
      Move.push_back(&I);
  for (Instruction *I : Move)
    I->moveBefore(InsertPt->getIterator());

  IRBuilder<> B(InsertPt);
  Value *Cont = Br->getCondition();
  DenseMap<Value *, Value *> NextMap, FirstMap;
  for (PHINode *P : Phis) {
    Value *Next = P->getIncomingValueForBlock(BB);
    NextMap[P] = ContinueOnTrue ? B.CreateSelect(Cont, Next, P, P->getName() + ".ahead")
                                : B.CreateSelect(Cont, P, Next, P->getName() + ".ahead");
    FirstMap[P] = P->getIncomingValueForBlock(PH);
  }
  for (LoadInst *LdI : Ahead) {
    Value *Ptr = LdI->getPointerOperand();
    auto *First = cast<LoadInst>(LdI->clone());
    First->setOperand(0, cloneSlice(Ptr, Slice, FirstMap, PH->getTerminator()));
    First->insertBefore(PH->getTerminator()->getIterator());
    First->setName(LdI->getName() + ".first");
    auto *Next = cast<LoadInst>(LdI->clone());
    Next->setOperand(0, cloneSlice(Ptr, Slice, NextMap, InsertPt));
    Next->insertBefore(InsertPt->getIterator());
    Next->setName(LdI->getName() + ".next");
    Next->setMetadata("agx.load.ahead", MDNode::get(Next->getContext(), {}));
    PHINode *V = PHINode::Create(LdI->getType(), 2, LdI->getName() + ".ahead",
                                 BB->begin());
    V->addIncoming(First, PH);
    V->addIncoming(Next, BB);
    LdI->replaceAllUsesWith(V);
  }
  for (LoadInst *LdI : Ahead) {
    Value *Ptr = LdI->getPointerOperand();
    LdI->eraseFromParent();
    RecursivelyDeleteTriviallyDeadInstructions(Ptr);
  }
  return true;
}

bool AGXPipelineLoopLoads::runOnFunction(Function &F) {
  if (!PipelineLoopLoadsMax || F.getCallingConv() != CallingConv::AGX_KERNEL)
    return false;
  LoopInfo &LI = getAnalysis<LoopInfoWrapperPass>().getLoopInfo();
  bool Changed = false;
  for (Loop *L : LI.getLoopsInPreorder())
    if (L->isInnermost())
      Changed |= pipelineLoop(L);
  return Changed;
}
