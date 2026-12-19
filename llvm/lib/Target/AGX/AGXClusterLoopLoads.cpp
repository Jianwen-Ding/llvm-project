//===-- AGXClusterLoopLoads.cpp - A loop's device loads issued together ---===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// An unrolled loop of one block keeps each copy's load next to the copy's
// work in program order:
//
//   v0 = load a0;  best = v0 > best ? v0 : best   (a running maximum, say)
//   v1 = load a1;  best = v1 > best ? v1 : best
//   ...
//
// The machine scheduler's device-load clusters (AGXMemCluster) are weak
// edges, which its register pressure and latency heuristics outweigh where
// each copy's work depends on the previous copy's: every load then waits for
// its result alone, and the iterations' memory latencies add up. Here the
// device loads of such a block, with the address arithmetic that only they
// need, move to the earliest point that keeps their order with the block's
// stores, atomics, barriers and calls, so that they issue back to back and
// their latencies overlap. Gathers (a load whose address another load in the
// block gives) stay.
//
//===----------------------------------------------------------------------===//

#include "AGX.h"
#include "Utils/AGXBaseInfo.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/PostDominators.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/IntrinsicsAGX.h"
#include "llvm/InitializePasses.h"
#include "llvm/Pass.h"
#include "llvm/Support/CommandLine.h"

using namespace llvm;

#define DEBUG_TYPE "agx-cluster-loop-loads"

static cl::opt<unsigned> ClusterLoopLoadsMax(
    "agx-loop-loads-ahead", cl::init(16), cl::Hidden,
    cl::desc("Most device loads of a one-block loop moved to issue together, "
             "ahead of the loop's other work (0 or 1: off)"));

static cl::opt<bool> KeepSharedData(
    "agx-loop-loads-keep-shared-data", cl::init(true), cl::Hidden,
    cl::desc("Leave a load in place where its address arithmetic is also a "
             "data value of the loop's other work (an index a running argmax "
             "keeps): moving it ahead keeps that value live across the copies"));

static cl::opt<bool> InvariantPastBarriers(
    "agx-loop-loads-invariant-past-barriers", cl::init(true), cl::Hidden,
    cl::desc("Invariant device loads (!invariant.load: ld.global.nc) move "
             "past the block's stores, atomics and barriers too: nothing "
             "writes their memory while they are dereferenceable"));

static cl::opt<bool> HoistToHeader(
    "agx-loop-loads-to-header", cl::init(true), cl::Hidden,
    cl::desc("A loop of several blocks: device loads of blocks that run "
             "whenever its header does (control-equivalent: dominated by the "
             "header, post-dominating it) move into the header, with their "
             "addresses, where nothing in the loop writes memory or "
             "synchronizes (or the load is invariant)"));

namespace {

class AGXClusterLoopLoads : public FunctionPass {
public:
  static char ID;
  AGXClusterLoopLoads() : FunctionPass(ID) {}
  StringRef getPassName() const override { return "AGX Cluster Loop Loads"; }
  bool runOnFunction(Function &F) override;
  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.addRequired<LoopInfoWrapperPass>();
    AU.setPreservesCFG();
    AU.addPreserved<LoopInfoWrapperPass>();
    AU.addPreserved<DominatorTreeWrapperPass>();
  }
};

} // namespace

char AGXClusterLoopLoads::ID = 0;

INITIALIZE_PASS_BEGIN(AGXClusterLoopLoads, DEBUG_TYPE,
                      "AGX Cluster Loop Loads", false, false)
INITIALIZE_PASS_DEPENDENCY(LoopInfoWrapperPass)
INITIALIZE_PASS_END(AGXClusterLoopLoads, DEBUG_TYPE, "AGX Cluster Loop Loads",
                    false, false)

FunctionPass *llvm::createAGXClusterLoopLoadsPass() {
  return new AGXClusterLoopLoads();
}

bool AGX::isSimpleDeviceLoad(const Instruction &I) {
  auto *LI = dyn_cast<LoadInst>(&I);
  return LI && LI->isSimple() &&
         LI->getPointerAddressSpace() == AGX::DEVICE_ADDRESS;
}

static cl::opt<bool> MemFreeConvergentNotBarrier(
    "agx-loop-loads-past-shuffles", cl::init(true), cl::Hidden,
    cl::desc("Device loads move past convergent calls that access no memory "
             "(SIMD-group shuffles and reductions)"));

static cl::opt<bool> PastThreadgroupWrites(
    "agx-loop-loads-past-threadgroup-atomics", cl::init(true), cl::Hidden,
    cl::desc("Device loads move past relaxed threadgroup atomics (disjoint "
             "address spaces; not past threadgroup stores: a matrix "
             "product's tile copy, matrixMul tput +1.7%)"));

/// An instruction the loads must stay after (or before): anything that may
/// write memory or synchronize.
static bool isBarrier(const Instruction &I) {
  // (an atomic of threadgroup memory, which no device load reads, with no
  // ordering beyond its own address: a histogram's count)
  if (PastThreadgroupWrites) {
    if (auto *RMW = dyn_cast<AtomicRMWInst>(&I);
        RMW && RMW->getPointerAddressSpace() == AGX::THREADGROUP_ADDRESS &&
        RMW->getOrdering() == AtomicOrdering::Monotonic)
      return false;
  }
  if (isa<LoadInst>(I))
    return !cast<LoadInst>(I).isSimple();
  if (auto *CB = dyn_cast<CallBase>(&I)) {
    // (a convergent call that touches no memory, a SIMD-group shuffle or
    // reduction, orders nothing a load could see)
    if (MemFreeConvergentNotBarrier && CB->isConvergent() &&
        CB->doesNotAccessMemory() && !CB->mayHaveSideEffects())
      return false;
    return CB->mayWriteToMemory() || CB->isConvergent() ||
           CB->mayHaveSideEffects();
  }
  return I.mayWriteToMemory() || I.isFenceLike() || I.mayHaveSideEffects();
}

/// Moves load I and its address arithmetic Tree, in their order, before IP.
static void moveWithAddress(SmallVectorImpl<Instruction *> &Tree,
                            Instruction *I, Instruction *IP) {
  sort(Tree, [](Instruction *A, Instruction *B) { return A->comesBefore(B); });
  for (Instruction *X : Tree)
    X->moveBefore(IP->getIterator());
  I->moveBefore(IP->getIterator());
}

/// Moves the device loads of BB (a loop of one block) and the arithmetic
/// that only computes their addresses before IP-points as described above.
static bool clusterBlock(BasicBlock &BB) {
  unsigned NumLoads = count_if(BB, AGX::isSimpleDeviceLoad);
  if (NumLoads < 2)
    return false;
  // (nothing to do where only the loads' own addresses sit between them)
  {
    SmallPtrSet<Instruction *, 32> Addr;
    SmallVector<Instruction *, 32> Work;
    Instruction *First = nullptr, *Last = nullptr;
    for (Instruction &I : BB)
      if (AGX::isSimpleDeviceLoad(I)) {
        First = First ? First : &I;
        Last = &I;
        Work.push_back(&I);
      }
    while (!Work.empty()) {
      Instruction *X = Work.pop_back_val();
      for (Value *Op : X->operands())
        if (auto *OI = dyn_cast<Instruction>(Op);
            OI && OI->getParent() == &BB && !isa<PHINode>(OI) &&
            Addr.insert(OI).second)
          Work.push_back(OI);
    }
    bool Between = false;
    for (Instruction *I = First; I != Last && !Between; I = I->getNextNode())
      Between = !AGX::isSimpleDeviceLoad(*I) && !Addr.contains(I);
    if (!Between)
      return false;
  }
  bool Changed = false;
  Instruction *IP = &*BB.getFirstInsertionPt();
  // (invariant loads' insertion point, which barriers do not advance)
  Instruction *InvIP = IP;
  unsigned Moved = 0;
  SmallVector<Instruction *, 64> Order;
  for (Instruction &I : BB)
    Order.push_back(&I);
  for (Instruction *I : Order) {
    if (I->isTerminator())
      break;
    if (isBarrier(*I)) {
      // (loads after it may move up to it, not past it)
      if (I->getNextNode())
        IP = I->getNextNode();
      continue;
    }
    if (!AGX::isSimpleDeviceLoad(*I) || Moved >= ClusterLoopLoadsMax)
      continue;
    bool Inv = InvariantPastBarriers &&
               I->hasMetadata(LLVMContext::MD_invariant_load);
    Instruction *&P = Inv ? InvIP : IP;
    if (I == P) {
      P = I->getNextNode();
      if (!Inv && InvIP == I)
        InvIP = P;
      ++Moved;
      continue;
    }
    // the instructions of BB after IP that compute the address
    SmallVector<Instruction *, 8> Tree;
    SmallPtrSet<Instruction *, 8> Seen;
    SmallVector<Instruction *, 8> Work{I};
    bool Ok = true;
    while (!Work.empty() && Ok) {
      Instruction *X = Work.pop_back_val();
      for (Value *Op : X->operands()) {
        auto *OI = dyn_cast<Instruction>(Op);
        if (!OI || OI->getParent() != &BB || isa<PHINode>(OI) ||
            OI->comesBefore(P) || !Seen.insert(OI).second)
          continue;
        // (a gather, or an operand only a barrier's side may compute)
        if (OI->mayReadOrWriteMemory() || OI->mayHaveSideEffects() ||
            isa<CallBase>(OI) || Seen.size() > 16) {
          Ok = false;
          break;
        }
        Tree.push_back(OI);
        Work.push_back(OI);
      }
    }
    // (an address value the other work keeps as data: not a compare's
    // operand, nor a select's condition, nor another address)
    if (Ok && KeepSharedData)
      for (Instruction *X : Tree)
        for (User *U : X->users()) {
          auto *UI = dyn_cast<Instruction>(U);
          if (!UI || UI == I || Seen.contains(UI) || isa<CmpInst>(UI) ||
              isa<GetElementPtrInst>(UI) || AGX::isSimpleDeviceLoad(*UI))
            continue;
          if (auto *Sel = dyn_cast<SelectInst>(UI); Sel && Sel->getCondition() == X)
            continue;
          if (isa<SelectInst>(UI) || isa<PHINode>(UI) || isa<StoreInst>(UI)) {
            Ok = false;
            break;
          }
        }
    if (!Ok)
      continue;
    // (P itself computing the address: the insertion point is past it)
    while (Seen.contains(P))
      P = P->getNextNode();
    moveWithAddress(Tree, I, P);
    ++Moved;
    Changed = true;
  }
  return Changed;
}

/// Moves the device loads of L's blocks that are control-equivalent to its
/// header into the header, before its terminator, with the address
/// arithmetic of their own block that only they need (as clusterBlock moves
/// it); clusterBlock then issues them with the header's loads.
static bool hoistToHeader(Loop &L, DominatorTree &DT, PostDominatorTree &PDT) {
  BasicBlock *H = L.getHeader();
  // (not once control flow is structurized: the header then ends with an
  // llvm.agx.if whose lowering changes the active lanes before the branch,
  // and a load moved before the terminator would run under that mask)
  for (BasicBlock *BB : L.blocks())
    for (Instruction &I : *BB)
      if (auto *II = dyn_cast<IntrinsicInst>(&I))
        switch (II->getIntrinsicID()) {
        case Intrinsic::agx_if:
        case Intrinsic::agx_else:
        case Intrinsic::agx_end_cf:
        case Intrinsic::agx_loop_begin:
        case Intrinsic::agx_loop:
          return false;
        default:
          break;
        }
  // (memory writes and fences; not convergence alone, which a SIMD-group
  // reduction has, nor "may throw", which calls of intrinsics without
  // nounwind report: nothing throws on the GPU; and not isFenceLike, true
  // of every call: a barrier's call writes memory by its memory effects)
  bool Writes = false;
  for (BasicBlock *BB : L.blocks())
    for (Instruction &I : *BB)
      Writes |= I.mayWriteToMemory() || isa<FenceInst>(I) ||
                (isa<LoadInst>(I) && !cast<LoadInst>(I).isSimple());
  bool Changed = false;
  for (BasicBlock *BB : L.blocks()) {
    if (BB == H || !DT.dominates(H, BB) || !PDT.dominates(BB, H))
      continue;
    SmallVector<Instruction *, 16> Loads;
    for (Instruction &I : *BB)
      if (AGX::isSimpleDeviceLoad(I) &&
          (!Writes || (InvariantPastBarriers &&
                       I.hasMetadata(LLVMContext::MD_invariant_load))))
        Loads.push_back(&I);
    for (Instruction *I : Loads) {
      // its address arithmetic in BB, none of it a phi or a memory access;
      // anything else must already dominate the header's end
      SmallVector<Instruction *, 8> Tree;
      SmallPtrSet<Instruction *, 8> Seen;
      SmallVector<Instruction *, 8> Work{I};
      bool Ok = true;
      while (!Work.empty() && Ok) {
        Instruction *X = Work.pop_back_val();
        for (Value *Op : X->operands()) {
          auto *OI = dyn_cast<Instruction>(Op);
          if (!OI || !Seen.insert(OI).second)
            continue;
          if (OI->getParent() != BB) {
            if (!DT.dominates(OI, H->getTerminator()))
              Ok = false;
            continue;
          }
          if (isa<PHINode>(OI) || OI->mayReadOrWriteMemory() ||
              OI->mayHaveSideEffects() || isa<CallBase>(OI) || Seen.size() > 16) {
            Ok = false;
            break;
          }
          Tree.push_back(OI);
          Work.push_back(OI);
        }
      }
      if (!Ok)
        continue;
      moveWithAddress(Tree, I, H->getTerminator());
      Changed = true;
    }
  }
  return Changed;
}

bool AGXClusterLoopLoads::runOnFunction(Function &F) {
  if (ClusterLoopLoadsMax < 2 || skipFunction(F))
    return false;
  auto &LI = getAnalysis<LoopInfoWrapperPass>().getLoopInfo();
  bool Changed = false;
  if (HoistToHeader) {
    DominatorTree DT(F);
    PostDominatorTree PDT(F);
    for (Loop *L : LI.getLoopsInPreorder())
      if (L->isInnermost() && L->getNumBlocks() > 1)
        Changed |= hoistToHeader(*L, DT, PDT);
  }
  for (Loop *L : LI.getLoopsInPreorder())
    if (L->isInnermost())
      for (BasicBlock *BB : L->blocks())
        Changed |= clusterBlock(*BB);
  return Changed;
}
