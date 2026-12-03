//===-- AGXBatchGuardedLoads.cpp - Guarded loads issued before their work -===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A chain of guarded taps (a convolution's or a stencil's neighbours inside
// the image only):
//
//   B1:  br %g1, label %T1, label %M1
//   T1:  %a1 = load ...; %s1 = fma(%a1, %w1, %s0); br label %M1
//   M1:  %p1 = phi [ %s0, %B1 ], [ %s1, %T1 ]
//        br %g2, label %T2, label %M2
//   T2:  %a2 = load ...; %s2 = fma(%a2, %w2, %p1); br label %M2
//   M2:  %p2 = phi [ %p1, %M1 ], [ %s2, %T2 ]
//        ...
//
// waits for each tap's loads before the next tap's are issued: the work of
// a tap that uses them sits between the guarded blocks, and the memory
// latencies of the taps add up. The work is moved after the last tap, as
// selects on the guards, and the guarded blocks keep only their loads (and
// their addresses):
//
//   T1:  %a1 = load ...                           M1:  %a1' = phi [ %a1, %T1 ], [ 0, %B1 ]
//   T2:  %a2 = load ...                           M2:  %a2' = phi [ %a2, %T2 ], [ 0, %M1 ]
//   Mn:  %s1 = fma(%a1', %w1, %s0); %p1 = select %g1, %s1, %s0
//        %s2 = fma(%a2', %w2, %p1); %p2 = select %g2, %s2, %p1 ...
//
// so that every tap's loads issue back to back. The moved work is pure (no
// memory access, no side effect, nothing convergent); a guard or an address
// that depends on it ends the chain. A guarded block whose loads are not
// used past it is left alone.
//
//===----------------------------------------------------------------------===//

#include "AGX.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/InitializePasses.h"
#include "llvm/Pass.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Debug.h"

using namespace llvm;

#define DEBUG_TYPE "agx-batch-guarded-loads"

static cl::opt<bool> EnableBatchGuardedLoads(
    "agx-guarded-loads-ahead", cl::init(true), cl::Hidden,
    cl::desc("Chains of guarded blocks of loads and work: the work after the "
             "last guard, as selects, so that the loads issue together"));

static cl::opt<unsigned> BatchGuardedLoadsMaxWork(
    "agx-batch-guarded-loads-max-work", cl::init(16), cl::Hidden,
    cl::desc("Most instructions of work a guarded block may move"));

namespace {

class AGXBatchGuardedLoads : public FunctionPass {
public:
  static char ID;
  AGXBatchGuardedLoads() : FunctionPass(ID) {}
  StringRef getPassName() const override { return "AGX Batch Guarded Loads"; }
  bool runOnFunction(Function &F) override;
};

/// One guarded tap: B branches to T or M, T to M.
struct Tap {
  BasicBlock *B, *T, *M;
  bool TakenOnTrue; // B's condition true reaches T
};

} // namespace

char AGXBatchGuardedLoads::ID = 0;

INITIALIZE_PASS(AGXBatchGuardedLoads, DEBUG_TYPE, "AGX Batch Guarded Loads",
                false, false)

FunctionPass *llvm::createAGXBatchGuardedLoadsPass() {
  return new AGXBatchGuardedLoads();
}

/// Work that may move and run unguarded: no memory access, no side effect,
/// nothing that may trap or is convergent.
static bool isPureWork(const Instruction &I) {
  if (isa<PHINode>(I) || I.isTerminator() || I.mayReadOrWriteMemory() ||
      I.mayHaveSideEffects() || isa<AllocaInst>(I))
    return false;
  if (auto *CB = dyn_cast<CallBase>(&I)) {
    if (CB->isConvergent() || !isa<IntrinsicInst>(CB))
      return false;
  }
  // (a division that may trap stays: AGX expands divisions, but keep the
  // guard's meaning for them)
  switch (I.getOpcode()) {
  case Instruction::UDiv:
  case Instruction::SDiv:
  case Instruction::URem:
  case Instruction::SRem:
    return false;
  default:
    return true;
  }
}

/// B ends in a conditional branch to T and M, T has B as its only
/// predecessor and branches to M.
static std::optional<Tap> matchTap(BasicBlock *B) {
  auto *Br = dyn_cast<CondBrInst>(B->getTerminator());
  if (!Br)
    return std::nullopt;
  for (unsigned K = 0; K < 2; ++K) {
    BasicBlock *T = Br->getSuccessor(K), *M = Br->getSuccessor(1 - K);
    if (T == M || T == B || M == B || T->getSinglePredecessor() != B ||
        T->getSingleSuccessor() != M || M->hasNPredecessors(2) == false)
      continue;
    return Tap{B, T, M, K == 0};
  }
  return std::nullopt;
}

/// Whether V depends on anything in Moved, through the instructions of the
/// chain's blocks (In).
static bool dependsOn(Value *V, const SmallPtrSetImpl<Instruction *> &Moved,
                      const SmallPtrSetImpl<BasicBlock *> &In,
                      SmallPtrSetImpl<Instruction *> &Seen) {
  auto *I = dyn_cast<Instruction>(V);
  if (!I || !In.contains(I->getParent()) || !Seen.insert(I).second)
    return false;
  if (Moved.contains(I))
    return true;
  if (isa<PHINode>(I))
    return false;
  return any_of(I->operands(),
                [&](Value *Op) { return dependsOn(Op, Moved, In, Seen); });
}

static bool dependsOn(Value *V, const SmallPtrSetImpl<Instruction *> &Moved,
                      const SmallPtrSetImpl<BasicBlock *> &In) {
  SmallPtrSet<Instruction *, 32> Seen;
  return dependsOn(V, Moved, In, Seen);
}

/// The loads of T and the instructions of T their addresses need.
static void addressTree(BasicBlock *T, SmallPtrSetImpl<Instruction *> &Keep) {
  SmallVector<Instruction *, 16> Work;
  for (Instruction &I : *T)
    if (isa<LoadInst>(I)) {
      Keep.insert(&I);
      Work.push_back(&I);
    }
  while (!Work.empty()) {
    Instruction *X = Work.pop_back_val();
    for (Value *Op : X->operands())
      if (auto *OI = dyn_cast<Instruction>(Op);
          OI && OI->getParent() == T && Keep.insert(OI).second)
        Work.push_back(OI);
  }
}

/// Whether T is a tap's guarded block: simple loads, pure work, a branch.
static bool isTapBlock(BasicBlock *T, unsigned &Loads, unsigned &Work) {
  Loads = Work = 0;
  SmallPtrSet<Instruction *, 16> Keep;
  addressTree(T, Keep);
  for (Instruction &I : *T) {
    if (I.isTerminator())
      continue;
    if (auto *LI = dyn_cast<LoadInst>(&I)) {
      if (!LI->isSimple())
        return false;
      ++Loads;
      continue;
    }
    if (!isPureWork(I))
      return false;
    // (the addresses stay with the loads: work is what reads them)
    Work += !Keep.contains(&I);
  }
  return Loads && Work;
}

/// Whether M (between two taps) holds only phis, pure work and the next
/// tap's branch.
static bool isJoinBlock(BasicBlock *M) {
  for (Instruction &I : *M)
    if (!isa<PHINode>(I) && !I.isTerminator() && !isPureWork(I))
      return false;
  return true;
}

static bool batchChain(ArrayRef<Tap> Chain) {
  BasicBlock *F = Chain.back().M;
  // what moves, in order: each tap's work, its join's phis (as selects) and
  // the join's own work (the last join's stays where it is)
  SmallPtrSet<Instruction *, 32> Moved;
  IRBuilder<> B(&*F->getFirstInsertionPt());
  for (unsigned K = 0; K < Chain.size(); ++K) {
    const Tap &C = Chain[K];
    SmallPtrSet<Instruction *, 16> Keep;
    addressTree(C.T, Keep);
    // loads that the work reads: through a phi in the join (zero where the
    // guard skips them)
    DenseMap<Instruction *, PHINode *> LoadPhi;
    for (Instruction &I : *C.T)
      if (isa<LoadInst>(I) && any_of(I.users(), [&](User *U) {
            auto *UI = cast<Instruction>(U);
            return UI->getParent() != C.T || !Keep.contains(UI);
          })) {
        PHINode *P = PHINode::Create(I.getType(), 2, I.getName() + ".g");
        P->insertBefore(C.M->begin());
        P->addIncoming(&I, C.T);
        P->addIncoming(Constant::getNullValue(I.getType()), C.B);
        LoadPhi[&I] = P;
      }
    for (auto [L, P] : LoadPhi)
      L->replaceUsesWithIf(P, [&](Use &U) {
        auto *UI = cast<Instruction>(U.getUser());
        return UI != P && !(UI->getParent() == C.T && Keep.contains(UI));
      });
    // the tap's work, after what moved before
    SmallVector<Instruction *, 16> Work;
    for (Instruction &I : *C.T)
      if (!I.isTerminator() && !Keep.contains(&I))
        Work.push_back(&I);
    for (Instruction *I : Work) {
      I->moveBefore(B.GetInsertPoint());
      Moved.insert(I);
    }
    auto *Br = cast<CondBrInst>(C.B->getTerminator());
    Value *G = Br->getCondition();
    // the join's phis (other than the loads' new ones) as selects
    SmallVector<PHINode *, 8> Phis;
    for (PHINode &P : C.M->phis())
      if (!is_contained(make_second_range(LoadPhi), &P))
        Phis.push_back(&P);
    for (PHINode *P : Phis) {
      Value *VT = P->getIncomingValueForBlock(C.T);
      Value *VB = P->getIncomingValueForBlock(C.B);
      Value *S = C.TakenOnTrue ? B.CreateSelect(G, VT, VB, P->getName())
                               : B.CreateSelect(G, VB, VT, P->getName());
      P->replaceAllUsesWith(S);
      P->eraseFromParent();
      if (auto *SI = dyn_cast<Instruction>(S))
        Moved.insert(SI);
    }
    // the join's work that reads moved values (not the last join's: it is
    // F, after all this)
    if (K + 1 < Chain.size()) {
      SmallVector<Instruction *, 8> JoinWork;
      for (Instruction &I : *C.M)
        if (!isa<PHINode>(I) && !I.isTerminator() &&
            any_of(I.operands(), [&](Value *Op) {
              auto *OI = dyn_cast<Instruction>(Op);
              return OI && Moved.contains(OI);
            })) {
          JoinWork.push_back(&I);
          Moved.insert(&I);
        }
      for (Instruction *I : JoinWork)
        I->moveBefore(B.GetInsertPoint());
    }
  }
  return true;
}

bool AGXBatchGuardedLoads::runOnFunction(Function &F) {
  if (!EnableBatchGuardedLoads || skipFunction(F))
    return false;
  bool Changed = false;
  SmallPtrSet<BasicBlock *, 32> Used;
  SmallVector<BasicBlock *, 64> Blocks;
  for (BasicBlock &BB : F)
    Blocks.push_back(&BB);
  for (BasicBlock *Start : Blocks) {
    if (Used.contains(Start))
      continue;
    // a chain of taps from Start: each join the next tap's branch block
    SmallVector<Tap, 16> Chain;
    SmallPtrSet<Instruction *, 32> WouldMove;
    SmallPtrSet<BasicBlock *, 32> In;
    BasicBlock *B = Start;
    while (Chain.size() < 16) {
      std::optional<Tap> C = matchTap(B);
      unsigned Loads, Work;
      if (!C || Used.contains(C->T) || Used.contains(C->M) ||
          !isTapBlock(C->T, Loads, Work) || Work > BatchGuardedLoadsMaxWork)
        break;
      In.insert(B);
      // (the guard and the addresses must not need moved work: the earlier
      // taps' work, their joins' phis, which become selects after the chain)
      auto *Br = cast<CondBrInst>(B->getTerminator());
      if (dependsOn(Br->getCondition(), WouldMove, In))
        break;
      SmallPtrSet<Instruction *, 16> Keep;
      addressTree(C->T, Keep);
      if (any_of(Keep, [&](Instruction *I) {
            return any_of(I->operands(), [&](Value *Op) {
              return dependsOn(Op, WouldMove, In);
            });
          }))
        break;
      Chain.push_back(*C);
      In.insert(C->T);
      In.insert(C->M);
      for (Instruction &I : *C->T)
        if (!Keep.contains(&I) && !I.isTerminator())
          WouldMove.insert(&I);
      for (PHINode &P : C->M->phis())
        WouldMove.insert(&P);
      // (a join with other work, a store say, ends the chain: the moved work
      // goes before its own)
      if (!isJoinBlock(C->M))
        break;
      B = C->M;
    }
    if (Chain.size() < 2)
      continue;
    // the last join's own work stays (it is the chain's end); its
    // instructions are not moved: the next chain may start there
    for (const Tap &C : Chain) {
      Used.insert(C.B);
      Used.insert(C.T);
    }
    LLVM_DEBUG(dbgs() << "agx-batch-guarded-loads: " << F.getName() << " "
                      << Chain.size() << " taps from " << Start->getName()
                      << "\n");
    Changed |= batchChain(Chain);
  }
  return Changed;
}
