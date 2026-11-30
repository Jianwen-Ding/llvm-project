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

/// Versions L on Unsafe: a copy of L runs where it is true, L itself where it
/// is false. L is in simplify form, with one exiting block, in LCSSA form.
static void versionOn(Loop *L, Value *Unsafe, LoopInfo &LI,
                      DominatorTree &DT) {
  BasicBlock *CheckBB = L->getLoopPreheader();
  BasicBlock *PH = SplitBlock(CheckBB, CheckBB->getTerminator(), &DT, &LI,
                              nullptr, L->getHeader()->getName() + ".cnt.ph");
  ValueToValueMapTy VMap;
  SmallVector<BasicBlock *, 8> Blocks;
  Loop *Orig = cloneLoopWithPreheader(PH, CheckBB, L, VMap, ".cnt.orig", &LI,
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

static bool versionStrideLoops(Function &F, LoopInfo &LI, DominatorTree &DT,
                               ScalarEvolution &SE, AssumptionCache &AC,
                               const TargetTransformInfo &TTI) {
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
    versionOn(L, Unsafe, LI, DT);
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
    LLVM_DEBUG(dbgs() << "agx-stride-loop-versioning: " << F.getName() << " "
                      << L->getHeader()->getName() << "\n");
    Changed = true;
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
  if (!versionStrideLoops(F, LI, DT, SE, AC, TTI))
    return PreservedAnalyses::all();
  PreservedAnalyses PA;
  PA.preserve<DominatorTreeAnalysis>();
  PA.preserve<LoopAnalysis>();
  return PA;
}
