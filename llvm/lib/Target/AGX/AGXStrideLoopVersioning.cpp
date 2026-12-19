//===-- AGXStrideLoopVersioning.cpp - Loops of a runtime stride counted ---===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A PTX front end's block-stride and grid-stride loops step a 32-bit index by
// a runtime amount without a no-wrap flag (PTX's add has none):
//
//   %i = phi i32 [ %start, %ph ], [ %i.next, %latch ]
//   ...                                  ; a device load at %i, say
//   %i.next = add i32 %i, %s             ; s = blockDim.x, gridDim * blockDim
//   %c = icmp slt i32 %i.next, %n
//   br i1 %c, label %header, label %exit
//
// Scalar evolution cannot count such a loop's iterations (the add may wrap),
// so the loop unroller cannot unroll it with a remainder, and each iteration
// waits for its own load. Where s > 0 and neither the start nor n exceeds
// INT_MAX - s, no value of %i.next wraps: the loop runs as two copies,
//
//   if (s > 0 && smax(start, n) <= INT_MAX - s)    (unsigned: umax, UINT_MAX)
//     loop, %i.next = add nsw (nuw) i32 %i, %s     ; counted: unrollable
//   else
//     loop as it was
//
// and the counted copy is marked llvm.loop.agx.stride.counted, for which the
// target's unrolling preferences accept the division of its trip count.
// Where its block is pure work and loads at addresses from the index, the
// copy is instead unrolled here by the preferences' factor (at most
// -agx-stride-loop-masked-max) as masked copies, with no remainder loop:
//
//   loop:
//     body(i)
//     i1 = i + s; v1 = i1 < n; body(v1 ? i1 : i), its phis' values v1 ? new : old
//     ...
//     i += k s; continue while i < n
//
// (the guard then leaves room for 16 s past max(start, n)).
// Only innermost loops of one block that load device memory and that the
// target's unrolling preferences unroll with a remainder, with a stride that
// is not a constant, no double arithmetic and no convergent operation (each
// thread may take either copy).
//
// A stride loop with SIMD-group operations (shuffles, ballots: convergent) is
// instead unrolled by 2 behind a ballot (-agx-stride-loop-vote-unroll):
//
//   for (i = start; ; i += 2 s) {     // while no active lane's i + 2 s >= n
//     if (ballot(!(i + 2 s < n && ok)) != 0) break;
//     body(i); body(i + s);
//   }
//   loop as it was, from i
//
// Every lane in the unrolled loop has at least three iterations left, so the
// copies run with the lanes the iterations ran with, and the loop after it
// starts at an iteration each lane would run (the first, or one the ballot
// saw below n). ok: s > 0 and max(start, n) <= MAX - 2 s (no add wraps).
// In a loop of several blocks (strict mode's exact helpers: branches) that
// writes no memory, the work of a later copy that its first and last blocks
// can do from values already computed moves to the end of the first copy's
// first block (-agx-stride-loop-vote-unroll-hoist): without it the copies
// ran one after the other and were slower than the loop.
//
//===----------------------------------------------------------------------===//

#include "AGX.h"
#include "Utils/AGXBaseInfo.h"
#include "llvm/Analysis/AssumptionCache.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/OptimizationRemarkEmitter.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Analysis/TargetTransformInfo.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/IntrinsicsAGX.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/LCSSA.h"
#include "llvm/Transforms/Utils/LoopSimplify.h"
#include "llvm/Transforms/Utils/LoopUtils.h"
#include "llvm/Transforms/Utils/ValueMapper.h"

using namespace llvm;
using namespace llvm::PatternMatch;

#define DEBUG_TYPE "agx-stride-loop-versioning"

static cl::opt<bool> EnableStrideLoopVersioning(
    "agx-stride-loop-versioning", cl::init(true), cl::Hidden,
    cl::desc("Version innermost device-load loops stepping a 32-bit index by "
             "a runtime stride on the index not wrapping, the copy counted "
             "(its add nsw / nuw) so that the unroller can unroll it"));

static cl::opt<unsigned> StrideLoopMaxSize(
    "agx-stride-loop-max-size", cl::init(32), cl::Hidden,
    cl::desc("Largest loop (instructions) agx-stride-loop-versioning copies"));

/// Versions L on Unsafe: a copy of L (named with Tag) runs where it is true,
/// L itself where it is false. L is in simplify form, with one exiting block,
/// in LCSSA form.
void AGX::versionLoopOn(Loop *L, Value *Unsafe, StringRef Tag, LoopInfo &LI,
                        DominatorTree &DT) {
  BasicBlock *CheckBB = L->getLoopPreheader();
  BasicBlock *PH = SplitBlock(CheckBB, CheckBB->getTerminator(), &DT, &LI,
                              nullptr, L->getHeader()->getName() + Tag + ".ph");
  ValueToValueMapTy VMap;
  SmallVector<BasicBlock *, 8> Blocks;
  Loop *Orig = cloneLoopWithPreheader(PH, CheckBB, L, VMap, Tag + ".orig", &LI,
                                      &DT, Blocks);
  remapInstructionsInBlocks(Blocks, VMap);
  Instruction *Term = CheckBB->getTerminator();
  IRBuilder<>(Term).CreateCondBr(Unsafe, Orig->getLoopPreheader(),
                                 L->getLoopPreheader());
  Term->eraseFromParent();
  BasicBlock *Exit = L->getExitBlock();
  DT.changeImmediateDominator(Exit, CheckBB);
  // (LCSSA: the exit block's phis take the copy's values too)
  BasicBlock *Exiting = L->getExitingBlock();
  auto *OrigExiting = cast<BasicBlock>(VMap[Exiting]);
  for (PHINode &PN : Exit->phis()) {
    Value *V = PN.getIncomingValueForBlock(Exiting);
    Value *Mapped = VMap.lookup(V);
    PN.addIncoming(Mapped ? Mapped : V, OrigExiting);
  }
  formDedicatedExitBlocks(Orig, &DT, &LI, nullptr, true);
  formDedicatedExitBlocks(L, &DT, &LI, nullptr, true);
}

namespace {
/// A loop's latch test of its index: Inc = Phi + S compared with N.
struct StrideExit {
  BinaryOperator *Inc;
  Value *Start, *S, *N;
  bool Signed;
};
} // namespace

static std::optional<StrideExit> matchStrideExit(Loop *L) {
  BasicBlock *Latch = L->getLoopLatch();
  if (!Latch || L->getExitingBlock() != Latch || !L->getLoopPreheader())
    return std::nullopt;
  auto *Br = dyn_cast<CondBrInst>(Latch->getTerminator());
  if (!Br)
    return std::nullopt;
  auto *Cmp = dyn_cast<ICmpInst>(Br->getCondition());
  if (!Cmp || !Cmp->getOperand(0)->getType()->isIntegerTy(32))
    return std::nullopt;
  // continue while Inc < N
  ICmpInst::Predicate P = Cmp->getPredicate();
  Value *A = Cmp->getOperand(0), *Bv = Cmp->getOperand(1);
  bool Continue = Br->getSuccessor(0) == L->getHeader();
  if (!Continue)
    P = ICmpInst::getInversePredicate(P);
  if (P == ICmpInst::ICMP_SGT || P == ICmpInst::ICMP_UGT) {
    std::swap(A, Bv);
    P = ICmpInst::getSwappedPredicate(P);
  }
  if (P != ICmpInst::ICMP_SLT && P != ICmpInst::ICMP_ULT)
    return std::nullopt;
  bool Signed = P == ICmpInst::ICMP_SLT;
  auto *Inc = dyn_cast<BinaryOperator>(A);
  if (!Inc || Inc->getOpcode() != Instruction::Add || Inc->getParent() != Latch ||
      (Signed ? Inc->hasNoSignedWrap() : Inc->hasNoUnsignedWrap()))
    return std::nullopt;
  for (unsigned K = 0; K < 2; ++K) {
    auto *Phi = dyn_cast<PHINode>(Inc->getOperand(K));
    Value *S = Inc->getOperand(1 - K);
    if (!Phi || Phi->getParent() != L->getHeader() ||
        Phi->getNumIncomingValues() != 2 ||
        Phi->getIncomingValueForBlock(Latch) != Inc ||
        !L->isLoopInvariant(S) || !L->isLoopInvariant(Bv))
      continue;
    return StrideExit{Inc, Phi->getIncomingValueForBlock(L->getLoopPreheader()),
                      S, Bv, Signed};
  }
  return std::nullopt;
}

static cl::opt<unsigned> StrideLoopMaskedMax(
    "agx-stride-loop-masked-max", cl::init(8), cl::Hidden,
    cl::desc("Most masked copies of agx-stride-loop-masked"));

static cl::opt<bool> StrideLoopMasked(
    "agx-stride-loop-masked", cl::init(true), cl::Hidden,
    cl::desc("agx-stride-loop-versioning's copy unrolled by the preferences' "
             "factor with each copy after the first masked (its index "
             "clamped to the first's, its results selected away past the "
             "bound) instead of a remainder loop"));

/// Whether L's one block (header and latch, IV the index phi stepped by Inc)
/// can run as masked copies: besides its phis, Inc and the latch's compare
/// and branch, only pure instructions and simple loads whose addresses come
/// from the index (not another phi), and outside the loop only the phis'
/// latch values are used.
static bool maskable(Loop *L, const StrideExit &E) {
  BasicBlock *H = L->getHeader();
  auto *Br = cast<CondBrInst>(H->getTerminator());
  auto *Cmp = cast<Instruction>(Br->getCondition());
  auto *IV = cast<PHINode>(E.Inc->getOperand(0) == E.S ? E.Inc->getOperand(1)
                                                         : E.Inc->getOperand(0));
  if (!Cmp->hasOneUse() || Cmp->getParent() != H)
    return false;
  for (User *U : E.Inc->users())
    if (U != IV && U != Cmp)
      return false;
  SmallPtrSet<const Value *, 8> Next;
  for (PHINode &P : H->phis())
    if (&P != IV)
      Next.insert(P.getIncomingValueForBlock(H));
  for (Instruction &I : *H) {
    if (isa<PHINode>(I) || &I == E.Inc || &I == Cmp || &I == Br)
      continue;
    if (auto *LdI = dyn_cast<LoadInst>(&I)) {
      if (!LdI->isSimple())
        return false;
      // (the address from the index alone: a copy's clamped index then
      // reads where the first copy reads)
      SmallVector<const Value *, 8> Work{LdI->getPointerOperand()};
      SmallPtrSet<const Value *, 16> Seen;
      while (!Work.empty()) {
        const Value *V = Work.pop_back_val();
        auto *VI = dyn_cast<Instruction>(V);
        if (!VI || VI->getParent() != H || !Seen.insert(VI).second)
          continue;
        if (isa<PHINode>(VI) && VI != IV)
          return false;
        for (const Value *Op : VI->operands())
          Work.push_back(Op);
      }
    } else if (I.mayReadOrWriteMemory() || I.mayHaveSideEffects() ||
               (isa<CallBase>(I) && (!isa<IntrinsicInst>(I) ||
                                     cast<CallBase>(I).isConvergent()))) {
      return false;
    }
    for (User *U : I.users())
      if (cast<Instruction>(U)->getParent() != H && !Next.contains(&I))
        return false;
  }
  // (a phi's own value used past the loop is the previous copy's: not kept)
  for (PHINode &P : H->phis())
    for (User *U : P.users())
      if (cast<Instruction>(U)->getParent() != H)
        return false;
  return true;
}

/// L's block as Factor copies: copy k > 0 at index i + k s where that is
/// below n, else at i (the first copy's index, whose loads are in bounds), its
/// phis' new values selected only where it is below n; then i += Factor s.
static void maskedUnroll(Loop *L, const StrideExit &E, Value *Step,
                         unsigned Factor) {
  BasicBlock *H = L->getHeader();
  auto *Br = cast<CondBrInst>(H->getTerminator());
  auto *Cmp = cast<Instruction>(Br->getCondition());
  auto *IV = cast<PHINode>(E.Inc->getOperand(0) == Step ? E.Inc->getOperand(1)
                                                         : E.Inc->getOperand(0));
  SmallVector<Instruction *, 32> Body;
  for (Instruction &I : *H)
    if (!isa<PHINode>(I) && &I != E.Inc && &I != Cmp && &I != Br)
      Body.push_back(&I);
  SmallVector<PHINode *, 8> Phis;
  DenseMap<PHINode *, Value *> Cur;
  for (PHINode &P : H->phis())
    if (&P != IV) {
      Phis.push_back(&P);
      Cur[&P] = P.getIncomingValueForBlock(H);
    }
  // the latch values the exit block reads, to be replaced by the last ones
  DenseMap<Value *, PHINode *> NextOf;
  for (PHINode *P : Phis)
    NextOf[P->getIncomingValueForBlock(H)] = P;
  IRBuilder<> B(Br);
  Value *Prev = IV;
  for (unsigned K = 1; K < Factor; ++K) {
    Value *IK = E.Signed ? B.CreateNSWAdd(Prev, Step) : B.CreateNUWAdd(Prev, Step);
    Value *Valid =
        E.Signed ? B.CreateICmpSLT(IK, E.N) : B.CreateICmpULT(IK, E.N);
    Value *Idx = B.CreateSelect(Valid, IK, IV);
    ValueToValueMapTy VM;
    VM[IV] = Idx;
    for (PHINode *P : Phis)
      VM[P] = Cur[P];
    for (Instruction *I : Body) {
      Instruction *C = I->clone();
      C->insertBefore(Br->getIterator());
      VM[I] = C;
    }
    for (Instruction *I : Body)
      RemapInstruction(cast<Instruction>(VM[I]), VM,
                       RF_IgnoreMissingLocals | RF_NoModuleLevelChanges);
    B.SetInsertPoint(Br);
    for (PHINode *P : Phis) {
      Value *N = P->getIncomingValueForBlock(H);
      Value *NK = N;
      if (Value *M = VM.lookup(N))
        NK = M;
      if (N == P)
        NK = Cur[P];
      Cur[P] = B.CreateSelect(Valid, NK, Cur[P]);
    }
    Prev = IK;
  }
  // i += Factor s, tested at the end
  E.Inc->moveBefore(Br->getIterator());
  E.Inc->replaceUsesOfWith(IV, Prev);
  Cmp->moveBefore(Br->getIterator());
  for (PHINode *P : Phis) {
    Value *Old = P->getIncomingValueForBlock(H);
    P->setIncomingValueForBlock(H, Cur[P]);
    // (the exit block's LCSSA phis of the latch value)
    Old->replaceUsesWithIf(Cur[P], [&](Use &U) {
      auto *UI = cast<Instruction>(U.getUser());
      return UI->getParent() != H;
    });
  }
}

static cl::opt<bool> StrideLoopVoteUnrollHoist(
    "agx-stride-loop-vote-unroll-hoist", cl::init(true), cl::Hidden,
    cl::desc("In a loop of several blocks that writes no memory, the start "
             "of each later copy's first block (pure work, loads, SIMD-group "
             "operations with no memory effects, from values already there) "
             "moved to the end of the first copy's first block"));

static cl::opt<bool> StrideLoopVoteUnroll(
    "agx-stride-loop-vote-unroll", cl::init(true), cl::Hidden,
    cl::desc("Stride loops with SIMD-group operations unrolled by 2 while a "
             "ballot finds every active lane at least three iterations from "
             "its end (the copies run with the lanes of the iterations)"));

static cl::opt<unsigned> StrideLoopVoteUnrollCount(
    "agx-stride-loop-vote-unroll-count", cl::init(2), cl::Hidden,
    cl::desc("Copies of the body agx-stride-loop-vote-unroll runs together"));

static cl::opt<unsigned> StrideLoopVoteUnrollMaxBlocks(
    "agx-stride-loop-vote-unroll-max-blocks", cl::init(64), cl::Hidden,
    cl::desc("Most blocks of a loop agx-stride-loop-vote-unroll copies"));

static cl::opt<unsigned> StrideLoopVoteUnrollMaxSize(
    "agx-stride-loop-vote-unroll-max-size", cl::init(400), cl::Hidden,
    cl::desc("Largest loop (instructions) agx-stride-loop-vote-unroll copies"));

/// Whether L is a stride loop the ballot-guarded unrolling takes: innermost,
/// in simplify form with its latch the only exit, a convergent call in it, a
/// runtime stride, clonable (no token values), not too large.
static std::optional<StrideExit> voteUnrollable(Loop *L, DominatorTree &DT) {
  if (!L->isInnermost() || !L->isLoopSimplifyForm() ||
      findStringMetadataForLoop(L, "llvm.loop.agx.vote.unrolled") ||
      !L->isSafeToClone() || !L->getUniqueExitBlock() ||
      L->getNumBlocks() > StrideLoopVoteUnrollMaxBlocks)
    return std::nullopt;
  unsigned Size = 0;
  bool Convergent = false, Writes = false;
  for (BasicBlock *BB : L->blocks())
    for (Instruction &I : *BB) {
      ++Size;
      Writes |= I.mayWriteToMemory() || isa<FenceInst>(I) ||
                (isa<LoadInst>(I) && !cast<LoadInst>(I).isSimple());
      if (I.getType()->isTokenLikeTy())
        return std::nullopt;
      if (auto *CB = dyn_cast<CallBase>(&I); CB && CB->isConvergent())
        Convergent = true;
      if (isa<FPMathOperator>(I) && I.getType()->isDoubleTy())
        return std::nullopt;
    }
  // (several blocks: only where the later copies' work can move up, which
  // needs a loop that writes no memory; copies one after the other were
  // slower)
  if (!Convergent || Size > StrideLoopVoteUnrollMaxSize ||
      (L->getNumBlocks() > 1 && (Writes || !StrideLoopVoteUnrollHoist)))
    return std::nullopt;
  std::optional<StrideExit> E = matchStrideExit(L);
  if (!E || isa<Constant>(E->S))
    return std::nullopt;
  BasicBlock *PHB = L->getLoopPreheader();
  for (Value *V : {E->Start, E->S, E->N})
    if (auto *VI = dyn_cast<Instruction>(V);
        VI && !DT.dominates(VI, PHB->getTerminator()))
      return std::nullopt;
  return E;
}

/// L (voteUnrollable) as an unrolled loop of two copies of its body in front
/// of it, entered and continued while a ballot finds no active lane within
/// two strides of n.
static void voteUnroll(Loop *L, const StrideExit &E) {
  BasicBlock *PH = L->getLoopPreheader(), *H = L->getHeader();
  BasicBlock *Latch = L->getLoopLatch();
  Function &F = *H->getParent();
  LLVMContext &Ctx = F.getContext();
  auto *IV = cast<PHINode>(isa<PHINode>(E.Inc->getOperand(0)) &&
                                   cast<Instruction>(E.Inc->getOperand(0))
                                           ->getParent() == H
                               ? E.Inc->getOperand(0)
                               : E.Inc->getOperand(1));
  SmallVector<PHINode *, 8> Phis;
  for (PHINode &P : H->phis())
    Phis.push_back(&P);

  // no add of the unrolled loop wraps where ok
  IRBuilder<> B(PH->getTerminator());
  unsigned Count = std::max(2u, std::min(8u, (unsigned)StrideLoopVoteUnrollCount));
  Value *S2 = B.CreateMul(E.S, B.getInt32(Count));
  Value *Ok;
  if (E.Signed) {
    Value *Pos = B.CreateAnd(B.CreateICmpSGT(E.S, B.getInt32(0)),
                             B.CreateICmpSLE(E.S, B.getInt32(INT32_MAX / Count)));
    Value *Max = B.CreateBinaryIntrinsic(Intrinsic::smax, E.Start, E.N);
    Ok = B.CreateAnd(Pos, B.CreateICmpSLE(Max, B.CreateSub(B.getInt32(INT32_MAX), S2)));
  } else {
    Value *Pos = B.CreateAnd(B.CreateICmpNE(E.S, B.getInt32(0)),
                             B.CreateICmpULE(E.S, B.getInt32(UINT32_MAX / Count)));
    Value *Max = B.CreateBinaryIntrinsic(Intrinsic::umax, E.Start, E.N);
    Ok = B.CreateAnd(Pos, B.CreateICmpULE(Max, B.CreateSub(B.getInt32(UINT32_MAX), S2)));
  }

  // the unrolled loop's header and its exit to the loop
  BasicBlock *UH = BasicBlock::Create(Ctx, H->getName() + ".vu", &F, H);
  BasicBlock *UX = BasicBlock::Create(Ctx, H->getName() + ".vu.exit", &F, H);
  PH->getTerminator()->replaceSuccessorWith(H, UH);
  DenseMap<PHINode *, PHINode *> UPhi;
  for (PHINode *P : Phis) {
    PHINode *N = PHINode::Create(P->getType(), 2, P->getName() + ".vu", UH);
    N->addIncoming(P->getIncomingValueForBlock(PH), PH);
    UPhi[P] = N;
  }

  // two copies of the body: copy 0 at the unrolled index, copy 1 at copy 0's
  // next index, each header phi the previous copy's latch value
  SmallVector<BasicBlock *, 16> Blocks(L->blocks());
  DenseMap<PHINode *, Value *> In;
  for (PHINode *P : Phis)
    In[P] = UPhi[P];
  BasicBlock *FirstHeader = nullptr, *PrevLatch = nullptr;
  SmallVector<BasicBlock *, 4> CopyHeaders;
  SmallPtrSet<BasicBlock *, 32> CopyBlocks;
  SmallVector<Instruction *, 4> CopyIncs;
  for (unsigned K = 0; K < Count; ++K) {
    ValueToValueMapTy VM;
    SmallVector<BasicBlock *, 16> Clones;
    for (BasicBlock *BB : Blocks) {
      BasicBlock *C = CloneBasicBlock(BB, VM, ".vu" + Twine(K), &F);
      C->moveBefore(UX);
      VM[BB] = C;
      Clones.push_back(C);
    }
    remapInstructionsInBlocks(Clones, VM);
    auto *CH = cast<BasicBlock>(VM[H]);
    auto *CL = cast<BasicBlock>(VM[Latch]);
    // (each copy's first and last blocks run whenever the unrolled loop's
    // first block does: where its later work may move from, in order)
    if (K > 0)
      CopyHeaders.push_back(CH);
    if (CL != CH)
      CopyHeaders.push_back(CL);
    CopyBlocks.insert(Clones.begin(), Clones.end());
    // (the copy's next index computed in the unrolled loop's first copy's
    // header, where a later copy's work moved there can read it)
    if (auto *CI = dyn_cast<Instruction>(VM[E.Inc]); CI && Blocks.size() > 1)
      CopyIncs.push_back(CI);
    // the next copy's inputs: this copy's latch values (a header phi's
    // latch value that is a header phi: that phi's input)
    DenseMap<PHINode *, Value *> Next;
    for (PHINode *P : Phis) {
      Value *V = P->getIncomingValueForBlock(Latch);
      if (auto *VP = dyn_cast<PHINode>(V); VP && VP->getParent() == H)
        Next[P] = In[VP];
      else if (Value *M = VM.lookup(V))
        Next[P] = M;
      else
        Next[P] = V;
    }
    for (PHINode *P : Phis) {
      auto *CP = cast<PHINode>(VM[P]);
      CP->replaceAllUsesWith(In[P]);
      CP->eraseFromParent();
    }
    // (every lane continues: the latch's test is true for them)
    Instruction *T = CL->getTerminator();
    UncondBrInst::Create(K + 1 < Count ? UX : UH, T->getIterator());
    T->eraseFromParent();
    if (K == 0)
      FirstHeader = CH;
    else
      cast<UncondBrInst>(PrevLatch->getTerminator())->setSuccessor(CH);
    PrevLatch = CL;
    In = Next;
  }
  for (PHINode *P : Phis)
    UPhi[P]->addIncoming(In[P], PrevLatch);

  // (several blocks: a later copy's first block waits behind the first
  // copy's branches; what it can compute from the first block's values is
  // moved there. Every lane of the unrolled loop runs both blocks, so a
  // SIMD-group operation meets the same lanes and a load runs as before; no
  // block of the loop writes memory, so no load passes a store.)
  if (StrideLoopVoteUnrollHoist && Blocks.size() > 1)
    for (Instruction *CI : CopyIncs)
      // (i + s of the previous copy's index: an add of an index and the
      // invariant stride; in order, each index before the next)
      CI->moveBefore(FirstHeader->getTerminator()->getIterator());
  if (StrideLoopVoteUnrollHoist && Blocks.size() > 1 &&
      none_of(Blocks, [](BasicBlock *BB) {
        return any_of(*BB, [](Instruction &I) {
          return I.mayWriteToMemory() || isa<FenceInst>(I) ||
                 (isa<LoadInst>(I) && !cast<LoadInst>(I).isSimple());
        });
      })) {
    Instruction *At = FirstHeader->getTerminator();
    SmallPtrSet<Instruction *, 32> Moved;
    // the copies' indices first: each copy's next index is its index plus s
    for (BasicBlock *CH : CopyHeaders) {
      for (auto It = CH->begin(); It != CH->end();) {
        Instruction &I = *It++;
        if (I.isTerminator())
          break;
        bool Avail = all_of(I.operands(), [&](Value *Op) {
          auto *OI = dyn_cast<Instruction>(Op);
          return !OI || Moved.contains(OI) || OI->getParent() == FirstHeader ||
                 OI->getParent() == UH || !CopyBlocks.contains(OI->getParent());
        });
        if (!Avail)
          continue;
        auto *CB = dyn_cast<CallBase>(&I);
        bool Ok = false;
        if (auto *LdI = dyn_cast<LoadInst>(&I))
          Ok = LdI->isSimple();
        else if (CB)
          Ok = isa<IntrinsicInst>(CB) && CB->doesNotAccessMemory() &&
               !CB->mayHaveSideEffects();
        else
          Ok = !I.mayReadOrWriteMemory() && !I.mayHaveSideEffects() &&
               !isa<PHINode>(I) && !isa<AllocaInst>(I);
        if (!Ok)
          continue;
        I.moveBefore(At->getIterator());
        Moved.insert(&I);
      }
    }
  }

  // enter the copies while no active lane is within two strides of n
  B.SetInsertPoint(UH);
  PHINode *I = UPhi[IV];
  Value *I2 = B.CreateAdd(I, S2);
  Value *Room = E.Signed ? B.CreateICmpSLT(I2, E.N) : B.CreateICmpULT(I2, E.N);
  Value *NotAll = B.CreateNot(B.CreateAnd(Room, Ok));
  Value *Ballot = B.CreateIntrinsic(Intrinsic::agx_simd_ballot, {}, {NotAll});
  B.CreateCondBr(B.CreateICmpEQ(Ballot, B.getInt32(0)), FirstHeader, UX);

  // then the loop itself, from the unrolled loop's values
  UncondBrInst::Create(H, UX);
  for (PHINode *P : Phis) {
    int Idx = P->getBasicBlockIndex(PH);
    P->setIncomingBlock(Idx, UX);
    P->setIncomingValue(Idx, UPhi[P]);
  }
  addStringMetadataToLoop(L, "llvm.loop.agx.vote.unrolled");
  // (the unrolled loop marked too, on its back edge)
  MDNode *Id = MDNode::getDistinct(Ctx, {nullptr, MDNode::get(Ctx, {MDString::get(Ctx, "llvm.loop.agx.vote.unrolled")})});
  Id->replaceOperandWith(0, Id);
  PrevLatch->getTerminator()->setMetadata(LLVMContext::MD_loop, Id);
}

static cl::opt<bool> StrideLoopTripCounter(
    "agx-stride-loop-trip-counter", cl::init(true), cl::Hidden,
    cl::desc("Exit the counted copy on a unit-step counter against its trip "
             "count where scalar evolution cannot count the index (a loop "
             "with a volatile atomic: no proof that the index's nsw step is "
             "reached), so that the unroller can unroll it"));

/// The counted copy L (entered where the index cannot wrap: i + s <= MAX for
/// every index value) exits on c + 1 < T, c counting its iterations from 0
/// and T = (max(n, start + 1) - start - 1) /u s + 1 its trip count (one
/// where start >= n: it runs once), instead of on i + s < n. A unit step
/// against a loop-invariant bound scalar evolution counts without the
/// no-wrap facts it cannot take from the index.
static void addTripCounter(Loop *L, const StrideExit &E, Value *Step) {
  BasicBlock *H = L->getHeader(), *Latch = L->getLoopLatch(),
             *PH = L->getLoopPreheader();
  auto *Br = cast<CondBrInst>(Latch->getTerminator());
  auto *Cmp = cast<Instruction>(Br->getCondition());
  bool Continue = Br->getSuccessor(0) == H;
  IRBuilder<> B(PH->getTerminator());
  Value *Next = B.CreateAdd(E.Start, B.getInt32(1));
  Value *Hi = E.Signed ? B.CreateBinaryIntrinsic(Intrinsic::smax, E.N, Next)
                       : B.CreateBinaryIntrinsic(Intrinsic::umax, E.N, Next);
  Value *Span = B.CreateSub(B.CreateSub(Hi, E.Start), B.getInt32(1));
  Value *T = B.CreateAdd(B.CreateUDiv(Span, Step), B.getInt32(1), "trips");
  PHINode *C = PHINode::Create(B.getInt32Ty(), 2, "trip");
  C->insertBefore(H->begin());
  B.SetInsertPoint(Br);
  Value *CN = B.CreateAdd(C, B.getInt32(1), "trip.next", /*HasNUW=*/true);
  C->addIncoming(B.getInt32(0), PH);
  C->addIncoming(CN, Latch);
  Value *Cond = Continue ? B.CreateICmpULT(CN, T) : B.CreateICmpUGE(CN, T);
  Br->setCondition(Cond);
  if (Cmp->use_empty())
    Cmp->eraseFromParent();
}

static bool versionStrideLoops(Function &F, LoopInfo &LI, DominatorTree &DT,
                               ScalarEvolution &SE, AssumptionCache &AC,
                               const TargetTransformInfo &TTI,
                               bool &Restructured) {
  if (!EnableStrideLoopVersioning ||
      F.getCallingConv() != CallingConv::AGX_KERNEL)
    return false;
  SmallVector<Loop *, 8> Loops;
  for (Loop *L : LI.getLoopsInPreorder())
    if (L->isInnermost())
      Loops.push_back(L);
  bool Changed = false;
  for (Loop *L : Loops) {
    if (findStringMetadataForLoop(L, "llvm.loop.agx.stride.counted") ||
        findStringMetadataForLoop(L, "llvm.loop.agx.alias.fallback"))
      continue;
    unsigned Size = 0;
    bool DeviceLoad = false, Unfit = false;
    for (BasicBlock *BB : L->blocks())
      for (Instruction &I : *BB) {
        ++Size;
        if (auto *CB = dyn_cast<CallBase>(&I); CB && CB->isConvergent())
          Unfit = true;
        if (auto *LdI = dyn_cast<LoadInst>(&I))
          DeviceLoad |= LdI->getPointerAddressSpace() == AGX::DEVICE_ADDRESS;
        // (double arithmetic is software, dozens of instructions an
        // operation: unrolled copies of it are mostly code to fetch, ddot
        // +142%)
        if (isa<FPMathOperator>(I) && I.getType()->isDoubleTy())
          Unfit = true;
      }
    // (one block: a loop of light work; a branch around an atomic, a
    // compaction's, gained nothing)
    if (L->getNumBlocks() != 1)
      continue;
    if (Unfit || !DeviceLoad || Size > StrideLoopMaxSize)
      continue;
    // (only a loop the unroller would unroll with a remainder: copies of
    // others only cost their checks and code)
    unsigned Factor = 0;
    {
      TargetTransformInfo::UnrollingPreferences UP;
      UP.Runtime = UP.Partial = false;
      UP.DefaultUnrollRuntimeCount = UP.MaxCount = 0;
      OptimizationRemarkEmitter ORE(&F);
      TTI.getUnrollingPreferences(L, SE, UP, &ORE);
      if (!UP.Runtime)
        continue;
      Factor = std::min<unsigned>(
          16, UP.DefaultUnrollRuntimeCount ? UP.DefaultUnrollRuntimeCount
                                           : UP.MaxCount);
    }
    if (!isa<SCEVCouldNotCompute>(SE.getBackedgeTakenCount(L)))
      continue;
    if (!L->isLoopSimplifyForm()) {
      Changed |= simplifyLoop(L, &DT, &LI, &SE, &AC, nullptr, false);
      if (!L->isLoopSimplifyForm())
        continue;
    }
    std::optional<StrideExit> E = matchStrideExit(L);
    // (a constant stride is a SIMD-group's lanes over a row, 32 apart, of a
    // few iterations each: the trip count's division and the remainder lost,
    // spmv_csr_vector +9%)
    if (!E || isa<Constant>(E->S))
      continue;
    // (the start and n available in the preheader)
    BasicBlock *PHB = L->getLoopPreheader();
    for (Value *V : {E->Start, E->S, E->N})
      if (auto *VI = dyn_cast<Instruction>(V);
          VI && !DT.dominates(VI, PHB->getTerminator()))
        Unfit = true;
    if (Unfit)
      continue;
    if (!L->getUniqueExitBlock() || !L->getExitingBlock() || !L->getExitBlock())
      continue;
    Changed |= formLCSSARecursively(*L, DT, &LI, &SE);
    // (the factor is the preferences' for the counted copy, asked once it
    // is counted, at most 16: the guard leaves room for 16 copies)
    bool Masked = StrideLoopMasked && Factor >= 2 && maskable(L, *E);
    unsigned Copies = Masked ? 16 : 1;
    // every value of the index, start or a previous add's result below n,
    // is at most max(start, n), so i + s (i + Copies s for the masked
    // copies' indices) does not wrap where that is at most the type's
    // maximum minus s (Copies s; s > 0 and small enough for the product)
    IRBuilder<> B(L->getLoopPreheader()->getTerminator());
    Value *Ok;
    if (E->Signed) {
      Value *Pos = B.CreateICmpSGT(E->S, B.getInt32(0));
      if (Copies > 1)
        Pos = B.CreateAnd(Pos, B.CreateICmpSLE(E->S, B.getInt32(INT32_MAX / Copies)));
      Value *Max = B.CreateBinaryIntrinsic(Intrinsic::smax, E->Start, E->N);
      Value *Span = Copies > 1 ? B.CreateMul(E->S, B.getInt32(Copies)) : E->S;
      Value *Room = B.CreateSub(B.getInt32(INT32_MAX), Span);
      // (INT_MAX - s wraps for a negative s, which Pos excludes)
      Ok = B.CreateAnd(Pos, B.CreateICmpSLE(Max, Room));
    } else {
      Value *Pos = B.CreateICmpNE(E->S, B.getInt32(0));
      if (Copies > 1)
        Pos = B.CreateAnd(Pos, B.CreateICmpULE(E->S, B.getInt32(UINT32_MAX / Copies)));
      Value *Max = B.CreateBinaryIntrinsic(Intrinsic::umax, E->Start, E->N);
      Value *Span = Copies > 1 ? B.CreateMul(E->S, B.getInt32(Copies)) : E->S;
      Value *Room = B.CreateSub(B.getInt32(UINT32_MAX), Span);
      Ok = B.CreateAnd(Pos, B.CreateICmpULE(Max, Room));
    }
    Value *Unsafe = B.CreateNot(Ok);
    // (the stride as one scalar evolution knows positive, which it is in
    // the counted copy: the trip count divides by it)
    Value *Step = E->Signed
                      ? B.CreateBinaryIntrinsic(Intrinsic::smax, E->S, B.getInt32(1))
                      : B.CreateBinaryIntrinsic(Intrinsic::umax, E->S, B.getInt32(1));
    AGX::versionLoopOn(L, Unsafe, ".cnt", LI, DT);
    E->Inc->replaceUsesOfWith(E->S, Step);
    if (E->Signed)
      E->Inc->setHasNoSignedWrap(true);
    else
      E->Inc->setHasNoUnsignedWrap(true);
    addStringMetadataToLoop(L, "llvm.loop.agx.stride.counted");
    if (Masked) {
      SE.forgetLoop(L);
      TargetTransformInfo::UnrollingPreferences UP;
      UP.Runtime = UP.Partial = false;
      UP.DefaultUnrollRuntimeCount = UP.MaxCount = 0;
      OptimizationRemarkEmitter ORE(&F);
      TTI.getUnrollingPreferences(L, SE, UP, &ORE);
      unsigned Counted = std::min<unsigned>(
          std::min<unsigned>(16, StrideLoopMaskedMax),
          UP.DefaultUnrollRuntimeCount ? UP.DefaultUnrollRuntimeCount
                                           : UP.MaxCount);
      LLVM_DEBUG(dbgs() << "agx-stride-loop-versioning: " << Counted
                        << " masked copies\n");
      if (UP.Runtime && Counted >= 2) {
        maskedUnroll(L, *E, Step, Counted);
        addStringMetadataToLoop(L, "llvm.loop.unroll.disable");
      }
    }
    if (!Masked && StrideLoopTripCounter) {
      SE.forgetLoop(L);
      if (isa<SCEVCouldNotCompute>(SE.getBackedgeTakenCount(L)))
        addTripCounter(L, *E, Step);
    }
    LLVM_DEBUG(dbgs() << "agx-stride-loop-versioning: " << F.getName() << " "
                      << L->getHeader()->getName() << "\n");
    Changed = true;
  }
  // the stride loops with SIMD-group operations (each changes the CFG: the
  // dominator tree and loops computed again after it)
  if (StrideLoopVoteUnroll) {
    SmallVector<BasicBlock *, 4> Headers;
    for (Loop *L : LI.getLoopsInPreorder())
      if (L->isInnermost())
        Headers.push_back(L->getHeader());
    for (BasicBlock *HB : Headers) {
      Loop *L = LI.getLoopFor(HB);
      if (!L || L->getHeader() != HB)
        continue;
      if (!L->isLoopSimplifyForm())
        Changed |= simplifyLoop(L, &DT, &LI, &SE, &AC, nullptr, false);
      std::optional<StrideExit> E = voteUnrollable(L, DT);
      if (!E)
        continue;
      voteUnroll(L, *E);
      LLVM_DEBUG(dbgs() << "agx-stride-loop-versioning: " << F.getName() << " "
                        << HB->getName() << " unrolled behind a ballot\n");
      Changed = Restructured = true;
      DT.recalculate(F);
      LI.releaseMemory();
      LI.analyze(DT);
    }
  }
  if (Changed)
    SE.forgetAllLoops();
  return Changed;
}

PreservedAnalyses AGXStrideLoopVersioningPass::run(Function &F,
                                                   FunctionAnalysisManager &AM) {
  auto &LI = AM.getResult<LoopAnalysis>(F);
  auto &DT = AM.getResult<DominatorTreeAnalysis>(F);
  auto &SE = AM.getResult<ScalarEvolutionAnalysis>(F);
  auto &AC = AM.getResult<AssumptionAnalysis>(F);
  auto &TTI = AM.getResult<TargetIRAnalysis>(F);
  bool Restructured = false;
  if (!versionStrideLoops(F, LI, DT, SE, AC, TTI, Restructured))
    return PreservedAnalyses::all();
  if (Restructured)
    return PreservedAnalyses::none();
  PreservedAnalyses PA;
  PA.preserve<DominatorTreeAnalysis>();
  PA.preserve<LoopAnalysis>();
  return PA;
}
