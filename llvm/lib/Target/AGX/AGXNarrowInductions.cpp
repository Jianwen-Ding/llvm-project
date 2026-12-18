//===-- AGXNarrowInductions.cpp - 64-bit induction variables in 32 bits ---===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// PTX computes addresses in 64 bits, so its loops count byte offsets in 64-bit
// induction variables even where the offsets are small (an n-body tile of 256
// float4: 0 to 4096). AGX's ALU is 32 bits wide: a 64-bit induction variable
// takes a 64-bit add per iteration, a register pair, and an exit test of both
// halves. A 64-bit header phi incremented by a loop-invariant amount, whose
// value and increment scalar evolution proves within [0, 2^31), becomes a
// 32-bit phi; its 64-bit uses take the zero extension, which instruction
// selection folds into 64-bit address arithmetic and into compares with
// constants.
//
// A 64-bit counter that steps by one to a loop-invariant exit value no range
// bounds (an MLIR index loop to a dynamic bound, which loop strength reduction
// makes a count down to zero) is counted in 32 bits instead: its low half in
// the loop, which exits when that reaches the exit value's low half, and the
// remaining multiples of 2^32 in a new enclosing loop, which runs the loop
// again until none are left. The enclosing loop runs once for any count up to
// 2^32.
//
//===----------------------------------------------------------------------===//

#include "AGX.h"
#include "Utils/AGXBaseInfo.h"
#include "llvm/IR/IntrinsicsAGX.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/Analysis/AssumptionCache.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Analysis/ScalarEvolutionExpressions.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/CFG.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/InitializePasses.h"
#include "llvm/Pass.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Transforms/Utils/Local.h"
#include "llvm/Transforms/Utils/ScalarEvolutionExpander.h"

using namespace llvm;
using namespace llvm::PatternMatch;

#define DEBUG_TYPE "agx-narrow-inductions"

static cl::opt<bool> AGXUnknownRanges(
    "agx-upper-bound-unknown-ranges", cl::init(true), cl::Hidden,
    cl::desc("The upper bound of a value SCEV does not analyze is its "
             "unsigned range's"));

static cl::opt<bool> AGXNonNegativeCasts(
    "agx-non-negative-casts", cl::init(true), cl::Hidden,
    cl::desc("Signed extensions, divisions and arithmetic shifts of values "
             "SCEV proves non-negative as the unsigned ones"));

static cl::opt<bool> AGXNarrowInductionsOpt(
    "agx-narrow-ivs", cl::init(true), cl::Hidden,
    cl::desc("Count 64-bit induction variables that stay below 2^31 in 32 "
             "bits"));

static cl::opt<bool> AGXSplitWideCounters(
    "agx-split-wide-counters", cl::init(true), cl::Hidden,
    cl::desc("Count a 64-bit loop counter that steps by one to an exit value "
             "in 32 bits, the high half in an enclosing loop"));

namespace {

class AGXNarrowInductions : public FunctionPass {
public:
  static char ID;
  AGXNarrowInductions() : FunctionPass(ID) {}

  StringRef getPassName() const override { return "AGX Narrow Inductions"; }
  bool runOnFunction(Function &F) override;
  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.addRequired<DominatorTreeWrapperPass>();
    AU.addRequired<LoopInfoWrapperPass>();
    AU.addRequired<ScalarEvolutionWrapperPass>();
  }
};

} // namespace

char AGXNarrowInductions::ID = 0;

INITIALIZE_PASS_BEGIN(AGXNarrowInductions, DEBUG_TYPE, "AGX Narrow Inductions",
                      false, false)
INITIALIZE_PASS_DEPENDENCY(DominatorTreeWrapperPass)
INITIALIZE_PASS_DEPENDENCY(LoopInfoWrapperPass)
INITIALIZE_PASS_DEPENDENCY(ScalarEvolutionWrapperPass)
INITIALIZE_PASS_END(AGXNarrowInductions, DEBUG_TYPE, "AGX Narrow Inductions",
                    false, false)

FunctionPass *llvm::createAGXNarrowInductionsPass() {
  return new AGXNarrowInductions();
}

static cl::opt<bool> AGXNarrowBoundCompares(
    "agx-narrow-bound-compares", cl::init(true), cl::Hidden,
    cl::desc("A narrowed induction's compare with a 64-bit bound known to "
             "fit 32 bits in 32 bits"));

static cl::opt<bool> AGXSignedNarrowing(
    "agx-signed-narrowing", cl::init(true), cl::Hidden,
    cl::desc("Narrow 64-bit inductions whose signed range fits 32 bits, "
             "with sign-extended uses"));

static cl::opt<bool> AGXLatchBoundNarrowing(
    "agx-latch-bound-narrowing", cl::init(true), cl::Hidden,
    cl::desc("Narrow an induction the latch's unsigned exit test bounds"));

static bool fitsSigned32(ScalarEvolution &SE, Value *V) {
  return SE.getUnsignedRange(SE.getSCEV(V)).getUnsignedMax().ult(1u << 31);
}

static bool narrow(PHINode &Phi, Loop &L, ScalarEvolution &SE) {
  BasicBlock *Preheader = L.getLoopPreheader(), *Latch = L.getLoopLatch();
  if (!Preheader || !Latch || Phi.getNumIncomingValues() != 2)
    return false;
  Value *Start = Phi.getIncomingValueForBlock(Preheader);
  auto *Inc = dyn_cast<BinaryOperator>(Phi.getIncomingValueForBlock(Latch));
  Value *Step;
  if (!Inc || !match(Inc, m_c_Add(m_Specific(&Phi), m_Value(Step))) ||
      !L.isLoopInvariant(Step))
    return false;
  // [0, 2^31): zero-extended uses. Otherwise a signed range within 32 bits
  // (LSR's counters from a negative start, {-4, +, 4} to 508): sign-extended
  // uses, the narrow add without unsigned wrap flags.
  bool Unsigned = fitsSigned32(SE, &Phi) && fitsSigned32(SE, Inc) &&
                  fitsSigned32(SE, Step);
  // The latch's exit test bounds it more closely than scalar evolution's
  // range (its maximum trip count times the step's maximum: a grid-stride
  // loop's {0, +, umin(grid, 2^20)} below umin(n - i, 2^20) came out near
  // 2^32): where the loop continues only while inc <u b, phi is at most
  // max(start, b - 1), and inc (no unsigned wrap) at most that plus the step.
  if (!Unsigned && AGXLatchBoundNarrowing && Inc->hasNoUnsignedWrap()) {
    auto *Br = dyn_cast<CondBrInst>(Latch->getTerminator());
    auto *Cmp = Br ? dyn_cast<ICmpInst>(Br->getCondition()) : nullptr;
    if (Cmp && Cmp->getOperand(0) == Inc &&
        L.isLoopInvariant(Cmp->getOperand(1)) &&
        Br->getSuccessor(0) == L.getHeader() &&
        !L.contains(Br->getSuccessor(1)) &&
        (Cmp->getPredicate() == ICmpInst::ICMP_ULT ||
         (Cmp->getPredicate() == ICmpInst::ICMP_SLT && Cmp->hasSameSign()))) {
      auto UMax = [&](Value *V) {
        return SE.getUnsignedRange(SE.getSCEV(V)).getUnsignedMax();
      };
      APInt BoundMax = UMax(Cmp->getOperand(1)), StartMax = UMax(Start),
            StepMax = UMax(Step);
      APInt Lim(64, uint64_t(1) << 31);
      if (BoundMax.ult(Lim) && StartMax.ult(Lim) && StepMax.ult(Lim)) {
        APInt PhiMax = APIntOps::umax(StartMax, BoundMax.isZero()
                                                     ? BoundMax
                                                     : BoundMax - 1);
        Unsigned = (PhiMax + StepMax).ult(Lim);
      }
    }
  }
  auto SignedFits = [&](Value *V) {
    ConstantRange R = SE.getSignedRange(SE.getSCEV(V));
    return R.getSignedMin().sge(APInt::getSignedMinValue(32).sext(64)) &&
           R.getSignedMax().sle(APInt::getSignedMaxValue(32).sext(64));
  };
  if (!Unsigned &&
      (!AGXSignedNarrowing || !SignedFits(&Phi) || !SignedFits(Inc) ||
       !SignedFits(Step)))
    return false;

  SE.forgetLoop(&L);
  Type *I32 = Type::getInt32Ty(Phi.getContext());
  IRBuilder<> B(Preheader->getTerminator());
  Value *NarrowStart = B.CreateTrunc(Start, I32, Start->getName() + ".lo");
  Value *NarrowStep = B.CreateTrunc(Step, I32, Step->getName() + ".lo");
  PHINode *NarrowPhi =
      PHINode::Create(I32, 2, Phi.getName() + ".lo", Phi.getIterator());
  B.SetInsertPoint(Inc);
  Value *NarrowInc =
      B.CreateAdd(NarrowPhi, NarrowStep, Inc->getName() + ".lo",
                  /*HasNUW=*/Unsigned, /*HasNSW=*/true);
  NarrowPhi->addIncoming(NarrowStart, Preheader);
  NarrowPhi->addIncoming(NarrowInc, Latch);

  B.SetInsertPoint(Phi.getParent(), Phi.getParent()->getFirstInsertionPt());
  Value *WidePhi =
      Unsigned ? B.CreateZExt(NarrowPhi, Phi.getType(), Phi.getName())
               : B.CreateSExt(NarrowPhi, Phi.getType(), Phi.getName());
  B.SetInsertPoint(Inc);
  Value *WideInc =
      Unsigned ? B.CreateZExt(NarrowInc, Inc->getType(), Inc->getName())
               : B.CreateSExt(NarrowInc, Inc->getType(), Inc->getName());
  // The zero extension of the increment replaces it after it is computed.
  cast<Instruction>(WideInc)->moveAfter(cast<Instruction>(NarrowInc));
  Inc->replaceAllUsesWith(WideInc);
  Phi.replaceAllUsesWith(WidePhi);
  Inc->eraseFromParent();
  Phi.eraseFromParent();
  // A compare of the zero-extended value with a 64-bit value V whose high
  // word is known zero (a trip bound umin(n - i, 65536) computed before the
  // loop, which instruction selection sees only as a register) is of the
  // 32-bit values: both are in [0, 2^32), where the signed and unsigned
  // orders agree.
  if (Unsigned && AGXNarrowBoundCompares) {
    const DataLayout &DL = Preheader->getModule()->getDataLayout();
    for (auto [Wide, Narrow] : {std::pair<Value *, Value *>(WidePhi, NarrowPhi),
                                {WideInc, NarrowInc}})
      for (User *U : make_early_inc_range(Wide->users())) {
        auto *C = dyn_cast<ICmpInst>(U);
        if (!C || C->getOperand(0) != Wide || isa<Constant>(C->getOperand(1)) ||
            !L.isLoopInvariant(C->getOperand(1)) ||
            computeKnownBits(C->getOperand(1), DL).countMinLeadingZeros() < 32)
          continue;
        IRBuilder<> CB(Preheader->getTerminator());
        Value *V = CB.CreateTrunc(C->getOperand(1), I32,
                                  C->getOperand(1)->getName() + ".lo");
        C->setPredicate(C->getUnsignedPredicate());
        C->setOperand(0, Narrow);
        C->setOperand(1, V);
      }
  }
  // A compare of a sign-extended value with a constant C is of the 32-bit
  // value with C where C is in [0, 2^31) (a negative value is above C
  // unsigned either way) or the predicate is signed and C in 32 bits.
  if (!Unsigned)
    for (auto [Wide, Narrow] : {std::pair<Value *, Value *>(WidePhi, NarrowPhi),
                                {WideInc, NarrowInc}})
      for (User *U : make_early_inc_range(Wide->users())) {
        auto *C = dyn_cast<ICmpInst>(U);
        auto *K = C ? dyn_cast<ConstantInt>(C->getOperand(1)) : nullptr;
        if (!K || C->getOperand(0) != Wide)
          continue;
        const APInt &V = K->getValue();
        bool Fits = C->isSigned() ? V.isSignedIntN(32)
                                  : V.isNonNegative() && V.ult(1u << 31);
        if (!Fits)
          continue;
        C->setOperand(0, Narrow);
        C->setOperand(1, ConstantInt::get(I32, V.trunc(32)));
      }
  return true;
}

namespace {
/// A 64-bit header phi that steps by Step (1 or -1) and whose increment ends
/// the loop at the latch where it equals End.
struct WideCounter {
  PHINode *Phi;
  BinaryOperator *Inc;
  ICmpInst *Cmp;
  CondBrInst *Br;
  Value *Start, *End;
  int64_t Step;
  BasicBlock *Preheader, *Header, *Latch, *Exit;
  // Uses of the increment past the exit block's phis.
  SmallVector<Use *, 4> OutsideUses;
  // The loop steps at most 2^32 times (scalar evolution's bound on its
  // trip count): its low half alone counts them.
  bool Bounded = false;
};
} // namespace

static std::optional<WideCounter> matchWideCounter(PHINode &Phi, Loop &L,
                                                   ScalarEvolution &SE) {
  BasicBlock *Preheader = L.getLoopPreheader(), *Latch = L.getLoopLatch();
  BasicBlock *Header = L.getHeader();
  if (!Preheader || !Latch || Phi.getNumIncomingValues() != 2 ||
      pred_size(Header) != 2)
    return std::nullopt;
  auto *Inc = dyn_cast<BinaryOperator>(Phi.getIncomingValueForBlock(Latch));
  const APInt *C;
  if (!Inc || !match(Inc, m_Add(m_Specific(&Phi), m_APInt(C))) ||
      !(C->isOne() || C->isAllOnes()))
    return std::nullopt;
  auto *Br = dyn_cast<CondBrInst>(Latch->getTerminator());
  if (!Br)
    return std::nullopt;
  auto *Cmp = dyn_cast<ICmpInst>(Br->getCondition());
  if (!Cmp || !Cmp->isEquality() || !Cmp->hasOneUse() ||
      Cmp->getParent() != Latch)
    return std::nullopt;
  Value *End = Cmp->getOperand(0) == Inc   ? Cmp->getOperand(1)
               : Cmp->getOperand(1) == Inc ? Cmp->getOperand(0)
                                           : nullptr;
  if (!End || !L.isLoopInvariant(End))
    return std::nullopt;
  bool ExitOnEqual = Cmp->getPredicate() == ICmpInst::ICMP_EQ;
  BasicBlock *Exit = Br->getSuccessor(ExitOnEqual ? 0 : 1);
  if (Br->getSuccessor(ExitOnEqual ? 1 : 0) != Header || L.contains(Exit))
    return std::nullopt;

  // The counter's other uses: truncations to 32 bits or fewer in the loop,
  // and the exit block's phis of the value it leaves the latch with.
  // Outside the loop, the increment is End wherever it is read: the latch,
  // which defines it, leaves only to Exit.
  SmallVector<Use *, 4> OutsideUses;
  auto OtherUsesOk = [&](Instruction *I, Instruction *A, Instruction *B) {
    for (Use &U : I->uses()) {
      auto *UI = cast<Instruction>(U.getUser());
      if (UI == A || UI == B)
        continue;
      if (isa<TruncInst>(UI) && L.contains(UI) &&
          UI->getType()->getIntegerBitWidth() <= 32)
        continue;
      auto *P = dyn_cast<PHINode>(UI);
      if (P && P->getParent() == Exit && P->getIncomingBlock(U) == Latch)
        continue;
      BasicBlock *At = P ? P->getIncomingBlock(U) : UI->getParent();
      if (I != Inc || L.contains(At))
        return false;
      OutsideUses.push_back(&U);
    }
    return true;
  };
  if (!OtherUsesOk(&Phi, Inc, nullptr) || !OtherUsesOk(Inc, &Phi, Cmp))
    return std::nullopt;
  // The latch the only exit, taken after at most 2^32 steps: the counter
  // reaches End within them.
  auto *MaxBTC =
      dyn_cast<SCEVConstant>(SE.getConstantMaxBackedgeTakenCount(&L));
  bool Bounded = L.getExitingBlock() == Latch && MaxBTC &&
                 MaxBTC->getAPInt().getActiveBits() <= 32;
  return WideCounter{&Phi,
                     Inc,
                     Cmp,
                     Br,
                     Phi.getIncomingValueForBlock(Preheader),
                     End,
                     C->isOne() ? 1 : -1,
                     Preheader,
                     Header,
                     Latch,
                     Exit,
                     OutsideUses,
                     Bounded};
}

/// The loop runs until the counter has stepped D = (End - Start) * Step times
/// (2^64 for 0). Its low half reaches End's after 1 + (D - 1) mod 2^32 steps
/// and every 2^32 after that: the loop exits there, into an enclosing loop
/// that runs it again (D - 1) >> 32 times, the counter's low half carried on.
static void splitWideCounter(const WideCounter &W) {
  LLVMContext &Ctx = W.Phi->getContext();
  Function &F = *W.Header->getParent();
  Type *I32 = Type::getInt32Ty(Ctx), *I64 = W.Phi->getType();
  IRBuilder<> B(W.Preheader->getTerminator());
  Value *EndLo = B.CreateTrunc(W.End, I32, W.End->getName() + ".lo");

  // An i32 header phi that already counts the low half (loop strength
  // reduction's narrow copy of the counter) is the low half.
  PHINode *Lo = nullptr;
  Value *LoNext = nullptr;
  for (PHINode &P : W.Header->phis()) {
    const APInt *C;
    Value *Next = P.getIncomingValueForBlock(W.Latch);
    if (P.getType() == I32 &&
        match(P.getIncomingValueForBlock(W.Preheader),
              m_Trunc(m_Specific(W.Start))) &&
        match(Next, m_Add(m_Specific(&P), m_APInt(C))) &&
        C->getSExtValue() == W.Step) {
      Lo = &P;
      LoNext = Next;
      break;
    }
  }

  // Without an enclosing loop the preheader stands for its header and the
  // latch for its latch.
  BasicBlock *OH = W.Preheader, *OL = W.Latch;
  if (W.Bounded) {
    if (!Lo) {
      Lo = PHINode::Create(I32, 2, W.Phi->getName() + ".lo");
      Lo->insertInto(W.Header, W.Header->begin());
      B.SetInsertPoint(W.Inc);
      LoNext = B.CreateAdd(Lo, ConstantInt::getSigned(I32, W.Step),
                           W.Inc->getName() + ".lo");
      B.SetInsertPoint(W.Preheader->getTerminator());
      Lo->addIncoming(B.CreateTrunc(W.Start, I32, W.Start->getName() + ".lo"),
                      W.Preheader);
      Lo->addIncoming(LoNext, W.Latch);
    }
  } else {
    Value *D =
        W.Step == 1 ? B.CreateSub(W.End, W.Start) : B.CreateSub(W.Start, W.End);
    Value *Hi = B.CreateTrunc(
        B.CreateLShr(B.CreateAdd(D, ConstantInt::getAllOnesValue(I64)), 32),
        I32, W.Phi->getName() + ".hi");
    OH = BasicBlock::Create(Ctx, W.Header->getName() + ".outer", &F, W.Header);
    OL = BasicBlock::Create(Ctx, W.Latch->getName() + ".outer", &F,
                            W.Latch->getNextNode());
    W.Preheader->getTerminator()->replaceUsesOfWith(W.Header, OH);
    UncondBrInst::Create(W.Header, OH);
    // Every header phi enters from the enclosing loop's header, which takes the
    // value of the preheader, then the one the latch leaves with.
    SmallVector<PHINode *, 8> Phis;
    for (PHINode &P : W.Header->phis())
      if (&P != W.Phi)
        Phis.push_back(&P);
    for (PHINode *P : Phis) {
      PHINode *Q = PHINode::Create(P->getType(), 2, P->getName() + ".outer");
      Q->insertInto(OH, OH->getFirstNonPHIIt());
      Q->addIncoming(P->getIncomingValueForBlock(W.Preheader), W.Preheader);
      Q->addIncoming(P->getIncomingValueForBlock(W.Latch), OL);
      int K = P->getBasicBlockIndex(W.Preheader);
      P->setIncomingBlock(K, OH);
      P->setIncomingValue(K, Q);
    }

    PHINode *HiLeft = PHINode::Create(I32, 2, W.Phi->getName() + ".hi.left");
    HiLeft->insertInto(OH, OH->getFirstNonPHIIt());
    if (!Lo) {
      PHINode *LoOuter =
          PHINode::Create(I32, 2, W.Phi->getName() + ".lo.outer");
      LoOuter->insertInto(OH, OH->getFirstNonPHIIt());
      Lo = PHINode::Create(I32, 2, W.Phi->getName() + ".lo");
      Lo->insertInto(W.Header, W.Header->begin());
      B.SetInsertPoint(W.Inc);
      LoNext = B.CreateAdd(Lo, ConstantInt::getSigned(I32, W.Step),
                           W.Inc->getName() + ".lo");
      Lo->addIncoming(LoOuter, OH);
      Lo->addIncoming(LoNext, W.Latch);
      B.SetInsertPoint(W.Preheader->getTerminator());
      LoOuter->addIncoming(
          B.CreateTrunc(W.Start, I32, W.Start->getName() + ".lo"), W.Preheader);
      LoOuter->addIncoming(LoNext, OL);
    }

    IRBuilder<> BL(OL);
    Value *Done = BL.CreateICmpEQ(HiLeft, ConstantInt::get(I32, 0));
    Value *HiNext = BL.CreateAdd(HiLeft, ConstantInt::getAllOnesValue(I32));
    BL.CreateCondBr(Done, W.Exit, OH);
    HiLeft->addIncoming(Hi, W.Preheader);
    HiLeft->addIncoming(HiNext, OL);

    W.Br->replaceUsesOfWith(W.Exit, OL);
  }
  W.Cmp->replaceUsesOfWith(W.End, EndLo);
  W.Cmp->replaceUsesOfWith(W.Inc, LoNext);

  // The exit phis: from the enclosing loop's latch now, with the counter's
  // values when it leaves (End and the step before it).
  for (PHINode &P : W.Exit->phis()) {
    int K = P.getBasicBlockIndex(W.Latch);
    if (K < 0)
      continue;
    P.setIncomingBlock(K, OL);
    Value *V = P.getIncomingValue(K);
    if (V == W.Inc)
      P.setIncomingValue(K, W.End);
    else if (V == W.Phi) {
      B.SetInsertPoint(W.Preheader->getTerminator());
      P.setIncomingValue(
          K, B.CreateSub(W.End, ConstantInt::getSigned(I64, W.Step)));
    }
  }
  for (Use *U : W.OutsideUses)
    U->set(W.End);
  for (auto [Old, New] : {std::pair<Instruction *, Value *>(W.Phi, Lo),
                          std::pair<Instruction *, Value *>(W.Inc, LoNext)})
    for (User *U : make_early_inc_range(Old->users()))
      if (auto *T = dyn_cast<TruncInst>(U)) {
        if (T->getType() == I32) {
          T->replaceAllUsesWith(New);
        } else {
          B.SetInsertPoint(T);
          T->replaceAllUsesWith(B.CreateTrunc(New, T->getType()));
        }
        T->eraseFromParent();
      }
  W.Phi->replaceAllUsesWith(PoisonValue::get(I64));
  W.Inc->replaceAllUsesWith(PoisonValue::get(I64));
  W.Inc->eraseFromParent();
  W.Phi->eraseFromParent();
}

static cl::opt<bool> AGXSplitOffsetInductions(
    "agx-split-offset-inductions", cl::init(true), cl::Hidden,
    cl::desc("A 64-bit offset induction only added to invariant bases as "
             "one induction per base"));

/// After loop strength reduction, PTX's walk of several buffers by one 64-bit
/// byte offset o (o += s; each address base_k + o in integers) is still k
/// 64-bit additions and the increment every iteration, with o and every base
/// live. Where o has no other use and no two bases differ by a constant
/// (which one register and immediate offsets would serve), each address is
/// its own induction p_k = base_k + o, p_k += s (the same modulo 2^64): k
/// increments, one register less, and no addition before the accesses.
/// Only additions that run every iteration (conv3x3's are in the bounds
/// checks' blocks, which the SIMD-group may skip).
/// (Before loop strength reduction it redoes the shared offset, L15-E163.)
static bool splitOffsets(PHINode &O, Loop &L, ScalarEvolution &SE,
                         DominatorTree &DT) {
  using namespace PatternMatch;
  BasicBlock *Pre = L.getLoopPreheader(), *Latch = L.getLoopLatch();
  if (!Pre || !Latch || O.getNumIncomingValues() != 2)
    return false;
  Value *Init = O.getIncomingValueForBlock(Pre);
  auto *Inc = dyn_cast<BinaryOperator>(O.getIncomingValueForBlock(Latch));
  Value *S;
  if (!Init || !Inc || !match(Inc, m_c_Add(m_Specific(&O), m_Value(S))) ||
      !L.isLoopInvariant(S) || !Inc->hasOneUse())
    return false;
  // base + o in integers, or a byte GEP of a base pointer by o
  SmallVector<std::pair<Instruction *, Value *>, 4> Adds;
  for (User *U : O.users()) {
    if (U == Inc)
      continue;
    auto *A = dyn_cast<Instruction>(U);
    Value *Base = nullptr;
    if (auto *G = dyn_cast_or_null<GetElementPtrInst>(A)) {
      if (G->getNumIndices() == 1 && G->getOperand(1) == &O &&
          G->getSourceElementType()->isIntegerTy(8))
        Base = G->getPointerOperand();
    } else if (A) {
      match(A, m_c_Add(m_Specific(&O), m_Value(Base)));
    }
    // (a base computed in the loop from invariant values, such as PTX's
    // casts of a kernel argument, goes before it)
    bool Hoisted;
    if (!Base || !L.contains(A) || !DT.dominates(A->getParent(), Latch) ||
        !L.makeLoopInvariant(Base, Hoisted, Pre->getTerminator()))
      return false;
    Adds.push_back({A, Base});
  }
  if (Adds.empty())
    return false;
  for (unsigned I = 0; I < Adds.size(); ++I)
    for (unsigned J = I + 1; J < Adds.size(); ++J)
      if (isa<SCEVConstant>(SE.getMinusSCEV(SE.getSCEV(Adds[I].second),
                                             SE.getSCEV(Adds[J].second))))
        return false;
  for (auto [A, Base] : Adds) {
    IRBuilder<> P(Pre->getTerminator());
    bool Ptr = isa<GetElementPtrInst>(A);
    Value *Start = Ptr ? P.CreatePtrAdd(Base, Init) : P.CreateAdd(Base, Init);
    PHINode *Ph = PHINode::Create(A->getType(), 2, A->getName() + ".iv");
    Ph->insertBefore(O.getIterator());
    IRBuilder<> B(Inc);
    Value *Next = Ptr ? B.CreatePtrAdd(Ph, S, A->getName() + ".iv.next")
                      : B.CreateAdd(Ph, S, A->getName() + ".iv.next");
    Ph->addIncoming(Start, Pre);
    Ph->addIncoming(Next, Latch);
    SE.forgetValue(A);
    A->replaceAllUsesWith(Ph);
    A->eraseFromParent();
  }
  SE.forgetValue(&O);
  Inc->replaceAllUsesWith(PoisonValue::get(Inc->getType()));
  Inc->eraseFromParent();
  O.eraseFromParent();
  return true;
}

static cl::opt<bool> AGXElementIndices(
    "agx-element-indices", cl::init(true), cl::Hidden,
    cl::desc("A 32-bit byte offset induction of 32-bit-element accesses as "
             "an element index"));

/// Loop strength reduction counts a row walk in bytes ({0, +, 4}: LSR sees
/// no scaled index addressing, L14-E2), and narrowing makes that offset
/// 32-bit, zero-extended for each address: base + zext(o) is a 64-bit add
/// before every access. Where every access is of elements of one size u (2
/// or 4 bytes: 16- or 32-bit, scalars or vectors) and the offset's start,
/// step and the constants it is compared with are multiples of u, it is u j
/// for an element index j (o < 2^32, so u j does not wrap): j steps by
/// s / u, the accesses take base + zext(j) * u as their index, and the
/// compares are of j with k / u.
static bool elementIndex(PHINode &P, Loop &L) {
  using namespace PatternMatch;
  BasicBlock *Pre = L.getLoopPreheader(), *Latch = L.getLoopLatch();
  if (!Pre || !Latch || P.getNumIncomingValues() != 2 ||
      !P.getType()->isIntegerTy(32))
    return false;
  const APInt *C0, *St;
  auto *Inc = dyn_cast<BinaryOperator>(P.getIncomingValueForBlock(Latch));
  if (!match(P.getIncomingValueForBlock(Pre), m_APInt(C0)) || !Inc ||
      !match(Inc, m_Add(m_Specific(&P), m_APInt(St))) || St->isZero())
    return false;
  // the accesses' element size in bytes, the same for all
  unsigned Unit = 0;
  SmallVector<GetElementPtrInst *, 4> Geps;
  SmallVector<std::pair<ICmpInst *, bool>, 2> Cmps; // (compare, of Inc)
  SmallVector<ZExtInst *, 2> Exts;
  SmallVector<ConstantInt *, 2> Ks;
  auto Divisible = [&](Value *V) {
    auto *C = dyn_cast<ConstantInt>(V);
    if (C)
      Ks.push_back(C);
    return C != nullptr;
  };
  auto CheckUse = [&](User *U, bool OfInc, bool Extended) {
    if (auto *Z = dyn_cast<ZExtInst>(U)) {
      if (Extended || !Z->getType()->isIntegerTy(64))
        return false;
      Exts.push_back(Z);
      return true;
    }
    if (auto *C = dyn_cast<ICmpInst>(U)) {
      if (!Divisible(C->getOperand(1)) || C->getOperand(0) != U->getOperand(0) ||
          (!Extended && C->isSigned()))
        return false;
      Cmps.push_back({C, OfInc});
      return true;
    }
    auto *G = dyn_cast<GetElementPtrInst>(U);
    if (!Extended || OfInc || !G || G->getNumIndices() != 1 ||
        !G->getSourceElementType()->isIntegerTy(8) || !L.isLoopInvariant(G->getPointerOperand()))
      return false;
    for (User *A : G->users()) {
      Type *T = nullptr;
      if (auto *Ld = dyn_cast<LoadInst>(A))
        T = Ld->getType();
      else if (auto *St = dyn_cast<StoreInst>(A))
        T = St->getPointerOperand() == G ? St->getValueOperand()->getType()
                                         : nullptr;
      unsigned E = T ? T->getScalarSizeInBits() / 8 : 0;
      if (!T || (E != 2 && E != 4) || T->getScalarSizeInBits() % 8 ||
          (Unit && Unit != E))
        return false;
      Unit = E;
    }
    Geps.push_back(G);
    return true;
  };
  for (User *U : P.users())
    if (U != Inc && !CheckUse(U, false, false))
      return false;
  for (User *U : Inc->users())
    if (U != &P && !CheckUse(U, true, false))
      return false;
  for (unsigned I = 0; I < Exts.size(); ++I) {
    ZExtInst *Z = Exts[I];
    bool OfInc = Z->getOperand(0) == Inc;
    for (User *U : Z->users())
      if (!CheckUse(U, OfInc, true))
        return false;
  }
  if (Geps.empty() || !Unit || C0->urem(Unit) || St->urem(Unit) ||
      any_of(Ks, [&](ConstantInt *K) { return K->getValue().urem(Unit); }))
    return false;
  // the element index and its step
  IRBuilder<> B(&P);
  PHINode *J = B.CreatePHI(P.getType(), 2, P.getName() + ".elt");
  IRBuilder<> BI(Inc);
  Value *JN = BI.CreateAdd(J, ConstantInt::get(P.getType(), St->udiv(Unit)),
                           J->getName() + ".next", /*HasNUW=*/true);
  J->addIncoming(ConstantInt::get(P.getType(), C0->udiv(Unit)), Pre);
  J->addIncoming(JN, Latch);
  for (GetElementPtrInst *G : Geps) {
    IRBuilder<> BG(G);
    Value *Z = BG.CreateZExt(J, G->getOperand(1)->getType());
    Value *N = BG.CreateGEP(BG.getIntNTy(8 * Unit), G->getPointerOperand(), Z,
                            G->getName());
    G->replaceAllUsesWith(N);
    G->eraseFromParent();
  }
  for (auto [C, OfInc] : Cmps) {
    Value *V = OfInc ? JN : static_cast<Value *>(J);
    IRBuilder<> BC(C);
    if (!C->getOperand(0)->getType()->isIntegerTy(32))
      V = BC.CreateZExt(V, C->getOperand(0)->getType());
    auto *K = cast<ConstantInt>(C->getOperand(1));
    C->setOperand(0, V);
    C->setOperand(1, ConstantInt::get(K->getType(), K->getValue().udiv(Unit)));
  }
  for (ZExtInst *Z : Exts)
    if (Z->use_empty())
      Z->eraseFromParent();
  if (Inc->hasOneUse() && P.hasOneUse()) {
    // only each other
    Inc->replaceAllUsesWith(PoisonValue::get(Inc->getType()));
    Inc->eraseFromParent();
    P.eraseFromParent();
  }
  return true;
}

static cl::opt<bool> AGXPointersFromCounters(
    "agx-pointers-from-counters", cl::init(true), cl::Hidden,
    cl::desc("A pointer induction of 32-bit-element accesses stepping a "
             "power-of-two multiple of an integer counter's step as an index "
             "of that counter"));

/// LSR walks an array with a pointer induction p (p += s bytes, a 64-bit add
/// each iteration) next to a 32-bit counter j (j += t) that another access
/// already takes as its index. Where s = t * 4 * 2^k (k at most 2: the
/// index's shift field) for 32-bit elements, and scalar evolution keeps j in
/// [0, 2^31), p = p0 + (s / t) (j - j0): the accesses take the base
/// p0 - (s / t) j0 and zext(j) << (2 + k) as their index, and p and its add
/// go (one 64-bit add and a register pair less).
static cl::opt<bool> AGXSignedCounterIndices(
    "agx-signed-counter-indices", cl::init(true), cl::Hidden,
    cl::desc("pointerFromCounter also for a counter from below zero, as a "
             "signed index"));

static cl::opt<bool> AGXIntegerAddressCounters(
    "agx-integer-address-counters", cl::init(true), cl::Hidden,
    cl::desc("pointerFromCounter also for i64 addresses (inttoptr users)"));
static cl::opt<bool> AGXDoubleWordCounters(
    "agx-double-word-counters", cl::init(true), cl::Hidden,
    cl::desc("pointerFromCounter also for accesses of 64-bit elements (i64, "
             "double)"));
static cl::opt<bool> AGXRelativeCounters(
    "agx-relative-counters", cl::init(true), cl::Hidden,
    cl::desc("pointerFromCounter with the counter less its start, where the "
             "trip count bounds it"));
static cl::opt<unsigned> AGXCounterBaseOffsets(
    "agx-counter-base-offsets", cl::init(1), cl::Hidden,
    cl::desc("pointerFromCounter for an i64 address only where its accesses "
             "take at most this many constant offsets"));
static cl::opt<bool> AGXRelativeCounterPhis(
    "agx-relative-counter-phis", cl::init(true), cl::Hidden,
    cl::desc("A relative counter as a recurrence of its own"));
static cl::opt<bool> AGXRelativeCounters32(
    "agx-relative-counters-32", cl::init(true), cl::Hidden,
    cl::desc("A relative counter's index up to 2^32 (its unsigned range)"));
static cl::opt<bool> AGXRuntimeCounterStarts(
    "agx-runtime-counter-starts", cl::init(true), cl::Hidden,
    cl::desc("pointerFromCounter also for a counter whose start is not a "
             "constant"));

static bool pointerFromCounter(PHINode &P, Loop &L, ScalarEvolution &SE) {
  using namespace PatternMatch;
  BasicBlock *Pre = L.getLoopPreheader(), *Latch = L.getLoopLatch();
  if (!Pre || !Latch || P.getNumIncomingValues() != 2)
    return false;
  // A pointer stepped by a GEP of bytes, or (the PTX front end's addresses)
  // an i64 stepped by an add whose other users are inttoptrs.
  bool IsInt = P.getType()->isIntegerTy(64);
  if (!P.getType()->isPointerTy() && !(IsInt && AGXIntegerAddressCounters))
    return false;
  auto *Inc = dyn_cast<Instruction>(P.getIncomingValueForBlock(Latch));
  const APInt *Sp;
  if (!Inc || !Inc->hasOneUse())
    return false;
  if (IsInt) {
    if (!match(Inc, m_Add(m_Specific(&P), m_APInt(Sp))))
      return false;
  } else {
    auto *G = dyn_cast<GetElementPtrInst>(Inc);
    if (!G || G->getPointerOperand() != &P || G->getNumIndices() != 1 ||
        !G->getSourceElementType()->isIntegerTy(8) ||
        !match(G->getOperand(1), m_APInt(Sp)))
      return false;
  }
  if (Sp->isNegative() || Sp->isZero())
    return false;
  // the accesses: P itself (through an inttoptr for an i64), of 32-bit
  // elements, or 64-bit ones (two words each: the index register counts
  // the words, L15-E680)
  auto Access = [&](User *U, Value *Ptr) {
    Type *T = nullptr;
    if (auto *Ld = dyn_cast<LoadInst>(U))
      T = Ld->getType();
    else if (auto *St = dyn_cast<StoreInst>(U))
      T = St->getPointerOperand() == Ptr ? St->getValueOperand()->getType()
                                         : nullptr;
    return T &&
           (T->getScalarSizeInBits() == 32 ||
            (AGXDoubleWordCounters && T->getScalarSizeInBits() == 64)) &&
           L.contains(cast<Instruction>(U));
  };
  // For an i64: each pointer an access takes, inttoptr(P) or a constant
  // GEP of bytes from it, with its offset (folded into a base of its own).
  SmallVector<std::pair<Instruction *, int64_t>, 4> Ptrs;
  // the offsets the accesses take
  SmallSet<int64_t, 4> Offsets;
  for (User *U : P.users()) {
    if (U == Inc)
      continue;
    if (!IsInt) {
      if (!Access(U, &P))
        return false;
      continue;
    }
    auto *I2P = dyn_cast<IntToPtrInst>(U);
    // (device accesses: a threadgroup access takes no index register)
    if (!I2P || !L.contains(I2P) || I2P->use_empty() ||
        I2P->getType()->getPointerAddressSpace() != AGX::DEVICE_ADDRESS)
      return false;
    for (User *V : I2P->users()) {
      if (Access(V, I2P)) {
        Offsets.insert(0);
        continue;
      }
      auto *G = dyn_cast<GetElementPtrInst>(V);
      const APInt *C;
      if (!G || G->getPointerOperand() != I2P || G->getNumIndices() != 1 ||
          !G->getSourceElementType()->isIntegerTy(8) ||
          !match(G->getOperand(1), m_APInt(C)) || G->use_empty() ||
          !all_of(G->users(), [&](User *W) { return Access(W, G); }))
        return false;
      Ptrs.push_back({G, C->getSExtValue()});
      Offsets.insert(C->getSExtValue());
    }
    Ptrs.push_back({I2P, 0});
  }
  // Each constant offset takes a base register pair of its own (an access
  // with an index register has no immediate offset): one pointer with
  // accesses at four offsets (an unrolled loop) kept its pointer and its
  // immediate offsets, one 64-bit addition against four pairs.
  if (IsInt && Offsets.size() > AGXCounterBaseOffsets)
    return false;
  for (PHINode &J : L.getHeader()->phis()) {
    if (!J.getType()->isIntegerTy(32) || J.getNumIncomingValues() != 2)
      continue;
    const APInt *T;
    Value *J0 = J.getIncomingValueForBlock(Pre);
    auto *JInc = dyn_cast<BinaryOperator>(J.getIncomingValueForBlock(Latch));
    if (!JInc || !match(JInc, m_Add(m_Specific(&J), m_APInt(T))) ||
        T->isZero())
      continue;
    // The counter relative to its start, k |t| after k iterations, where the
    // trip count bounds it below 2^31: an index for any counter (one up from
    // a runtime start, one down), at one subtraction each iteration.
    uint64_t AbsT = T->abs().getZExtValue();
    auto *MaxBTC =
        dyn_cast<SCEVConstant>(SE.getConstantMaxBackedgeTakenCount(&L));
    // (j - j0 is zero-extended to the 32-bit unsigned index: exact while
    // the last iteration's, |t| times the maximum backedge-taken count, is
    // below 2^32; -agx-relative-counters-32 = 0: below 2^31 after one more.)
    bool Bounded =
        AGXRelativeCounters && MaxBTC &&
        MaxBTC->getAPInt().getActiveBits() <= 32 &&
        (AGXRelativeCounters32
             ? MaxBTC->getAPInt().getZExtValue() * AbsT < (uint64_t(1) << 32)
             : (MaxBTC->getAPInt().getZExtValue() + 1) * AbsT <
                   (uint64_t(1) << 31));
    bool Relative =
        Bounded && (T->isNegative() ||
                    (!isa<ConstantInt>(J0) && !SE.getUnsignedRange(SE.getSCEV(&J))
                                                   .getUnsignedMax()
                                                   .ult(1u << 31)));
    if ((T->isNegative() && !Relative) || Sp->getZExtValue() % AbsT)
      continue;
    // A start that is not a constant: computed before the loop (AGX:
    // -agx-runtime-counter-starts).
    if (!isa<ConstantInt>(J0) &&
        (!AGXRuntimeCounterStarts || !L.isLoopInvariant(J0)))
      continue;
    uint64_t M = Sp->getZExtValue() / AbsT;
    if (M != 4 && M != 8 && M != 16)
      continue;
    // j zero-extended where it is in [0, 2^31); else, a counter LSR starts
    // below zero (from -t), j sign-extended where its recurrence does not
    // wrap signed (j_k = j0 + t k exactly: the hardware's signed index).
    bool Signed = false;
    if (!Relative &&
        !SE.getUnsignedRange(SE.getSCEV(&J)).getUnsignedMax().ult(1u << 31)) {
      auto *AR = dyn_cast<SCEVAddRecExpr>(SE.getSCEV(&J));
      if (!AGXSignedCounterIndices || !AR || AR->getLoop() != &L ||
          !AR->hasNoSignedWrap())
        continue;
      Signed = true;
    }
    // p0 - M j0, then base + ext(j) * M before the first access (relative:
    // p0, then base + zext(+-(j - j0)) * M)
    IRBuilder<> PB(Pre->getTerminator());
    Type *I64 = PB.getInt64Ty();
    Value *Off;
    if (Relative)
      Off = ConstantInt::get(I64, 0);
    else if (auto *C = dyn_cast<ConstantInt>(J0))
      Off = ConstantInt::get(I64, -int64_t(M) * C->getSExtValue());
    else
      Off = PB.CreateNeg(PB.CreateShl(Signed ? PB.CreateSExt(J0, I64)
                                             : PB.CreateZExt(J0, I64),
                                      Log2_64(M)));
    Value *P0 = P.getIncomingValueForBlock(Pre);
    IRBuilder<> B(L.getHeader(), L.getHeader()->getFirstInsertionPt());
    Value *Z;
    if (Relative && AGXRelativeCounterPhis) {
      // its own recurrence, 0 then +|t| at the latch (not j - j0 before the
      // accesses, which an access then waits for)
      // (one per step: the loop's other pointers share it)
      PHINode *R = nullptr;
      for (PHINode &Q : L.getHeader()->phis())
        if (Q.getType() == J.getType() && Q.getNumIncomingValues() == 2 &&
            match(Q.getIncomingValueForBlock(Pre), m_Zero()) &&
            match(Q.getIncomingValueForBlock(Latch),
                  m_Add(m_Specific(&Q), m_SpecificInt(AbsT))))
          R = &Q;
      if (!R) {
        R = B.CreatePHI(J.getType(), 2, J.getName() + ".rel");
        R->addIncoming(ConstantInt::get(J.getType(), 0), Pre);
        // beside j's own add (which the exit test follows)
        IRBuilder<> LB(JInc->getNextNode());
        Value *RInc =
            LB.CreateAdd(R, ConstantInt::get(J.getType(), AbsT));
        R->addIncoming(RInc, Latch);
        // The exit test j + t == x as r + |t| == x - j0 (j0 - x for a
        // negative t), so that j and its add can go.
        for (User *U : make_early_inc_range(JInc->users())) {
          auto *Cmp = dyn_cast<ICmpInst>(U);
          if (!Cmp || !Cmp->isEquality() || !L.contains(Cmp))
            continue;
          unsigned XI = Cmp->getOperand(0) == JInc ? 1 : 0;
          Value *X = Cmp->getOperand(XI);
          if (X == JInc || !L.isLoopInvariant(X))
            continue;
          Value *NX = T->isNegative() ? PB.CreateSub(J0, X) : PB.CreateSub(X, J0);
          Cmp->setOperand(XI, NX);
          Cmp->setOperand(1 - XI, RInc);
        }
      }
      Z = B.CreateZExt(R, I64);
    } else if (Relative)
      Z = B.CreateZExt(T->isNegative() ? B.CreateSub(J0, &J) : B.CreateSub(&J, J0),
                       I64);
    else
      Z = Signed ? B.CreateSExt(&J, I64) : B.CreateZExt(&J, I64);
    if (IsInt) {
      // inttoptr(base + c + (ext(j) << log2 M)) for each offset c: the
      // access's base and index register.
      Value *Scaled = B.CreateShl(Z, Log2_64(M));
      DenseMap<std::pair<int64_t, unsigned>, Value *> ByOffset;
      for (auto [I, C] : Ptrs) {
        unsigned AS = cast<PointerType>(I->getType())->getAddressSpace();
        Value *&V = ByOffset[{C, AS}];
        if (!V) {
          Value *BaseC = PB.CreateAdd(PB.CreateAdd(P0, Off),
                                      ConstantInt::get(I64, C));
          V = B.CreateIntToPtr(B.CreateAdd(BaseC, Scaled, P.getName()),
                               I->getType());
        }
        I->replaceAllUsesWith(V);
      }
      for (auto [I, C] : Ptrs)
        if (isa<GetElementPtrInst>(I))
          I->eraseFromParent();
      for (auto [I, C] : Ptrs)
        if (isa<IntToPtrInst>(I))
          I->eraseFromParent();
      Inc->replaceAllUsesWith(PoisonValue::get(Inc->getType()));
      Inc->eraseFromParent();
      P.replaceAllUsesWith(PoisonValue::get(P.getType()));
      P.eraseFromParent();
      return true;
    }
    Value *Base = PB.CreatePtrAdd(P0, Off);
    Value *Addr = B.CreateGEP(B.getIntNTy(8 * M), Base, Z, P.getName());
    P.replaceUsesWithIf(Addr, [&](Use &U) { return U.getUser() != Inc; });
    Inc->replaceAllUsesWith(PoisonValue::get(Inc->getType()));
    Inc->eraseFromParent();
    P.eraseFromParent();
    return true;
  }
  return false;
}

static cl::opt<bool> AGXMergeDownCounters(
    "agx-merge-down-counters", cl::init(true), cl::Hidden,
    cl::desc("Exit on an index rather than on a counter down to zero that "
             "only the exit test uses"));

/// LSR counts a loop down to zero beside the index it steps (c = n, n - 1,
/// ..., exit when c' = c - 1 is 0; i = i0, i0 + s, ...), at an add each
/// iteration. Where c is used by the exit test only and s is odd, c' = 0 is
/// i' = i0 + s c0 exactly (mod 2^32: s is invertible, and c reaches zero at
/// the same iteration): the test on i', and c goes. An even s = 2^m odd
/// where the loop runs fewer than 2^(32 - m) times.
static cl::opt<bool> AGXDeadAfterNarrowing(
    "agx-dead-after-narrowing", cl::init(true), cl::Hidden,
    cl::desc("Delete what narrowing a loop's inductions left dead before the "
             "rewrites that count uses"));

static cl::opt<bool> AGXMergeDownCountersByStep(
    "agx-merge-down-counters-by-step", cl::init(true), cl::Hidden,
    cl::desc("Also a down-counter by a constant d > 1 from a constant d "
             "divides"));

static bool mergeDownCounter(PHINode &C, Loop &L, ScalarEvolution &SE) {
  using namespace PatternMatch;
  BasicBlock *Pre = L.getLoopPreheader(), *Latch = L.getLoopLatch();
  if (!Pre || !Latch || !C.getType()->isIntegerTy(32) ||
      C.getNumIncomingValues() != 2)
    return false;
  auto *Cn = dyn_cast<BinaryOperator>(C.getIncomingValueForBlock(Latch));
  // c' = c - d: d = 1, or (an unrolled loop's counter, L15-E439) a larger d
  // from a constant c0 that d divides, which reaches zero after c0 / d
  // iterations
  const APInt *Dec;
  if (!Cn || !match(Cn, m_Add(m_Specific(&C), m_APInt(Dec))) ||
      !Dec->isNegative() || Cn->getParent() != Latch || !C.hasOneUse())
    return false;
  APInt D = -*Dec;
  std::optional<APInt> Trips;
  if (!D.isOne()) {
    auto *C0 = dyn_cast<ConstantInt>(C.getIncomingValueForBlock(Pre));
    if (!AGXMergeDownCountersByStep || !C0 || C0->getValue().isNegative() ||
        C0->isZero() || !C0->getValue().urem(D).isZero())
      return false;
    Trips = C0->getValue().udiv(D);
  }
  // c' only in the phi and one exit test against zero by the latch's branch
  ICmpInst *Cmp = nullptr;
  for (User *U : Cn->users()) {
    if (U == &C)
      continue;
    auto *I = dyn_cast<ICmpInst>(U);
    if (Cmp || !I || !I->isEquality() || !match(I->getOperand(1), m_Zero()) ||
        I->getOperand(0) != Cn || !I->hasOneUse() ||
        I->user_back() != Latch->getTerminator())
      return false;
    Cmp = I;
  }
  if (!Cmp)
    return false;
  for (PHINode &I : L.getHeader()->phis()) {
    if (&I == &C || !I.getType()->isIntegerTy(32) ||
        I.getNumIncomingValues() != 2)
      continue;
    auto *In = dyn_cast<BinaryOperator>(I.getIncomingValueForBlock(Latch));
    const APInt *S;
    if (!In || !match(In, m_Add(m_Specific(&I), m_APInt(S))) || S->isZero() ||
        In->getParent() != Latch || !In->comesBefore(Latch->getTerminator()))
      continue;
    // s = 2^m odd: s c' = s n holds for c' = n mod 2^(32 - m) only, so with
    // fewer than 2^(32 - m) iterations (the trip count's constant bound).
    if (unsigned M = S->countr_zero()) {
      if (Trips) {
        if (!Trips->zext(64).ult(APInt(64, 1).shl(32 - M)))
          continue;
      } else {
        auto *Max =
            dyn_cast<SCEVConstant>(SE.getConstantMaxBackedgeTakenCount(&L));
        if (!Max || Max->getAPInt().getActiveBits() > 32 - M ||
            !(Max->getAPInt().zext(64) + 1).ult(APInt(64, 1).shl(32 - M)))
          continue;
      }
    }
    IRBuilder<> PB(Pre->getTerminator());
    Value *End = PB.CreateAdd(
        I.getIncomingValueForBlock(Pre),
        Trips ? ConstantInt::get(C.getType(), *Trips * *S)
              : PB.CreateMul(C.getIncomingValueForBlock(Pre),
                             ConstantInt::get(C.getType(), *S)));
    IRBuilder<> B(Latch->getTerminator());
    Value *NewCmp = B.CreateICmp(Cmp->getPredicate(), In, End);
    Cmp->replaceAllUsesWith(NewCmp);
    Cmp->eraseFromParent();
    Cn->replaceAllUsesWith(PoisonValue::get(Cn->getType()));
    Cn->eraseFromParent();
    C.eraseFromParent();
    return true;
  }
  return false;
}

/// (5: quant_dyn's four offsets each an index add as before, 30 -> 27
/// GPRs, tput 418.7 -> 412.2; nothing else changed, L15-E720)
static cl::opt<unsigned> LoopIndexBases(
    "agx-loop-index-bases", cl::init(5), cl::Hidden,
    cl::desc("Device accesses of a loop's block at B[zext(X + C)] for this "
             "many distinct constants C != 0 or more share B + zext(X), the "
             "C as immediate indices (0: never)"));

/// A bound (inclusive) on the unsigned value of S over its loop's
/// iterations: constants, the thread and threadgroup positions (the
/// threadgroup's shape or 1024, the known grid or 2^31), their sums,
/// products and zero extensions, and add recurrences up to the loop's
/// constant maximum trip count.
static std::optional<APInt> upperBoundStructural(const SCEV *S,
                                                 ScalarEvolution &SE,
                                                 const Function &F,
                                                 unsigned Depth);

/// The structural bound, or SCEV's unsigned range where that has none (a
/// sum with a negative term, 1024 - lane, in L15-E481's raised start).
static std::optional<APInt> upperBound(const SCEV *S, ScalarEvolution &SE,
                                       const Function &F, unsigned Depth = 0) {
  std::optional<APInt> R = upperBoundStructural(S, SE, F, Depth);
  if (R || !AGXUnknownRanges || Depth > 8)
    return R;
  APInt M = SE.getUnsignedRangeMax(S);
  if (M.getActiveBits() <= 63)
    return M.zext(128);
  return std::nullopt;
}

static std::optional<APInt> upperBoundStructural(const SCEV *S,
                                                 ScalarEvolution &SE,
                                                 const Function &F,
                                                 unsigned Depth) {
  if (Depth > 8)
    return std::nullopt;
  auto Fits = [](APInt V) -> std::optional<APInt> {
    return V.getActiveBits() <= 63 ? std::optional<APInt>(V) : std::nullopt;
  };
  if (auto *C = dyn_cast<SCEVConstant>(S))
    return C->getAPInt().isNegative() ? std::nullopt
                                      : Fits(C->getAPInt().zext(128));
  if (auto *Z = dyn_cast<SCEVZeroExtendExpr>(S))
    return upperBound(Z->getOperand(), SE, F, Depth + 1);
  // (a truncation is at most its operand and its width's maximum; an
  // unsigned minimum at most any of its operands)
  if (auto *T = dyn_cast<SCEVTruncateExpr>(S)) {
    APInt Max = APInt::getMaxValue(T->getType()->getScalarSizeInBits()).zext(128);
    std::optional<APInt> B = upperBound(T->getOperand(), SE, F, Depth + 1);
    return B && B->ult(Max) ? *B : Max;
  }
  if (auto *MM = dyn_cast<SCEVUMinExpr>(S)) {
    std::optional<APInt> R;
    for (const SCEV *Op : MM->operands())
      if (std::optional<APInt> B = upperBound(Op, SE, F, Depth + 1))
        if (!R || B->ult(*R))
          R = B;
    return R;
  }
  // (an unsigned maximum at most the largest of its operands', all bounded:
  // E481's start, umin(s', umax(n, s)))
  if (auto *MM = dyn_cast<SCEVUMaxExpr>(S)) {
    APInt R(128, 0);
    for (const SCEV *Op : MM->operands()) {
      std::optional<APInt> B = upperBound(Op, SE, F, Depth + 1);
      if (!B)
        return std::nullopt;
      if (B->ugt(R))
        R = *B;
    }
    return R;
  }
  if (auto *U = dyn_cast<SCEVUnknown>(S)) {
    auto *II = dyn_cast<IntrinsicInst>(U->getValue());
    if (!II) {
      // (another value: SCEV's range, a select of bounded values among
      // them: a loop count min(n, ...) or 0, L15-E481)
      APInt R = SE.getUnsignedRangeMax(S);
      if (AGXUnknownRanges && R.getActiveBits() <= 63)
        return R.zext(128);
      return std::nullopt;
    }
    Intrinsic::ID ID = II->getIntrinsicID();
    if (std::optional<uint64_t> E = AGX::knownUpperBound(F, ID))
      return APInt(128, *E - 1);
    // (a range the call carries: AGXSpecialRegisterRanges', from the
    // kernel's upper bounds, L15-E391)
    if (std::optional<ConstantRange> R = II->getRange();
        R && !R->isFullSet() && !R->isWrappedSet())
      return R->getUnsignedMax().zext(128);
    switch (ID) {
    case Intrinsic::agx_thread_position_in_threadgroup_x:
    case Intrinsic::agx_thread_position_in_threadgroup_y:
    case Intrinsic::agx_thread_position_in_threadgroup_z:
    case Intrinsic::agx_thread_index_in_threadgroup:
      return APInt(128, 1023);
    // (32 lanes; at most 1024 threads, 32 SIMD-groups, a threadgroup)
    case Intrinsic::agx_thread_index_in_simdgroup:
    case Intrinsic::agx_simdgroup_index_in_threadgroup:
      return APInt(128, 31);
    case Intrinsic::agx_threadgroup_position_in_grid_x:
    case Intrinsic::agx_threadgroup_position_in_grid_y:
    case Intrinsic::agx_threadgroup_position_in_grid_z:
      return APInt(128, 0x7ffffffe);
    default:
      return std::nullopt;
    }
  }
  if (auto *AR = dyn_cast<SCEVAddRecExpr>(S)) {
    auto *T = dyn_cast<SCEVConstant>(AR->getStepRecurrence(SE));
    auto *N = dyn_cast<SCEVConstant>(
        SE.getConstantMaxBackedgeTakenCount(AR->getLoop()));
    std::optional<APInt> B = upperBound(AR->getStart(), SE, F, Depth + 1);
    if (!AR->isAffine() || !T || T->getAPInt().isNegative() || !B)
      return std::nullopt;
    std::optional<APInt> R;
    if (N)
      R = Fits(*B + T->getAPInt().zext(128) * N->getAPInt().zext(128));
    // or by the exit: where the latch goes on only while the next value is
    // below X, every value is the start or below X (L15-E481's raised
    // start, which leaves SCEV's count unbounded)
    const Loop *L = AR->getLoop();
    if (BasicBlock *Latch = L->getLoopLatch())
      if (auto *Br = dyn_cast<CondBrInst>(Latch->getTerminator());
          Br && Br->getSuccessor(0) == L->getHeader())
        if (auto *C = dyn_cast<ICmpInst>(Br->getCondition());
            C && C->getPredicate() == ICmpInst::ICMP_ULT &&
            L->isLoopInvariant(C->getOperand(1)) &&
            SE.isSCEVable(C->getOperand(0)->getType()) &&
            SE.getSCEV(C->getOperand(0)) == AR->getPostIncExpr(SE))
          if (std::optional<APInt> XB =
                  upperBound(SE.getSCEV(C->getOperand(1)), SE, F, Depth + 1)) {
            APInt E = XB->isZero() ? *B : APIntOps::umax(*B, *XB - 1);
            if (!R || E.ult(*R))
              R = E;
          }
    return R;
  }
  bool Add = isa<SCEVAddExpr>(S), Mul = isa<SCEVMulExpr>(S);
  if (!Add && !Mul)
    return std::nullopt;
  APInt R(128, Add ? 0 : 1);
  for (const SCEV *Op : cast<SCEVNAryExpr>(S)->operands()) {
    std::optional<APInt> B = upperBound(Op, SE, F, Depth + 1);
    if (!B)
      return std::nullopt;
    R = Add ? R + *B : R * *B;
    if (R.getActiveBits() > 63)
      return std::nullopt;
  }
  return R;
}

std::optional<APInt> AGX::scevUpperBound(const SCEV *S, ScalarEvolution &SE,
                                         const Function &F) {
  return upperBound(S, SE, F);
}

/// A lower bound on S's value where upperBound bounds it (so no step of it
/// wraps): constants, positions (0), sums, products, zero extensions, and
/// the start of a non-decreasing recurrence.
static std::optional<APInt> lowerBound(const SCEV *S, ScalarEvolution &SE,
                                       unsigned Depth = 0) {
  if (Depth > 8)
    return std::nullopt;
  if (auto *C = dyn_cast<SCEVConstant>(S))
    return C->getAPInt().isNegative()
               ? std::nullopt
               : std::optional<APInt>(C->getAPInt().zext(128));
  if (auto *Z = dyn_cast<SCEVZeroExtendExpr>(S))
    return lowerBound(Z->getOperand(), SE, Depth + 1);
  if (isa<SCEVUnknown>(S))
    return APInt(128, 0);
  if (auto *AR = dyn_cast<SCEVAddRecExpr>(S))
    return lowerBound(AR->getStart(), SE, Depth + 1);
  bool Add = isa<SCEVAddExpr>(S), Mul = isa<SCEVMulExpr>(S);
  if (!Add && !Mul)
    return std::nullopt;
  APInt R(128, Add ? 0 : 1);
  for (const SCEV *Op : cast<SCEVNAryExpr>(S)->operands()) {
    std::optional<APInt> B = lowerBound(Op, SE, Depth + 1);
    if (!B)
      return std::nullopt;
    R = Add ? R + *B : R * *B;
  }
  return R;
}

static cl::opt<bool> AGXMergeCongruentCounters(
    "agx-merge-congruent-counters", cl::init(true), cl::Hidden,
    cl::desc("One of two 32-bit header phis with the same recurrence for both "
             "(a narrowed index beside its own 32-bit copy)"));

/// Two integer phis of a block whose incoming values from each predecessor
/// are the same value, or each the phi itself plus the same constant, hold
/// the same value on every path (the narrowed load index lsr.iv.lo, split
/// from a 64-bit counter, beside an index_cast's i32 copy of it in an MLIR
/// loop): the later one's uses take the first, and its increment is the
/// first's, moved before it where needed, with the flags both have
/// (L15-E431).
static bool mergeCongruentCounters(Function &F) {
  using namespace PatternMatch;
  bool Changed = false;
  for (BasicBlock &BB : F) {
    SmallVector<PHINode *, 4> Phis;
    for (PHINode &P : BB.phis())
      if (P.getType()->isIntegerTy())
        Phis.push_back(&P);
    for (unsigned I = 0; I < Phis.size(); ++I) {
      PHINode *P = Phis[I];
      if (!P)
        continue;
      for (unsigned J = I + 1; J < Phis.size(); ++J) {
        PHINode *Q = Phis[J];
        if (!Q || Q->getType() != P->getType())
          continue;
        // the pairs of increments, P + c and Q + c
        SmallVector<std::pair<BinaryOperator *, BinaryOperator *>, 2> Steps;
        bool Same = true;
        for (BasicBlock *Pred : predecessors(&BB)) {
          Value *A = P->getIncomingValueForBlock(Pred);
          Value *B = Q->getIncomingValueForBlock(Pred);
          if (A == B)
            continue;
          const APInt *CA, *CB;
          if (match(A, m_Add(m_Specific(P), m_APInt(CA))) &&
              match(B, m_Add(m_Specific(Q), m_APInt(CB))) && *CA == *CB &&
              cast<Instruction>(A)->getParent() ==
                  cast<Instruction>(B)->getParent()) {
            Steps.push_back(
                {cast<BinaryOperator>(A), cast<BinaryOperator>(B)});
            continue;
          }
          Same = false;
          break;
        }
        if (!Same || Steps.empty())
          continue;
        for (auto [PN, QN] : Steps) {
          if (QN->comesBefore(PN))
            PN->moveBefore(QN->getIterator());
          PN->andIRFlags(QN);
          QN->replaceAllUsesWith(PN);
          QN->eraseFromParent();
        }
        Q->replaceAllUsesWith(P);
        Q->eraseFromParent();
        Phis[J] = nullptr;
        Changed = true;
      }
    }
  }
  return Changed;
}

static cl::opt<bool> AGXNarrowOffsetCompares(
    "agx-narrow-offset-compares", cl::init(true), cl::Hidden,
    cl::desc("A 64-bit unsigned compare of zext(x) + c with a constant as "
             "the 32-bit compare of x with the constant minus c where x + c "
             "stays in [0, 2^32)"));

/// zext(x) + c <u k (or another unsigned or equality compare; x an i32, c
/// and k constants) with x + c in [0, 2^32) for every x of its range: the
/// 32-bit compare of x with k - c, where that is in [0, 2^32). Loop
/// strength reduction writes an unrolled loop's exit test i | 12 < 1020 as
/// zext(i') - 4 <u 1020 on the 32-bit counter i' = i + 16 once that is
/// narrowed, a 64-bit subtraction and compare (five instructions) where
/// i' <u 1024 is the branch's own (L15-E496).
static bool narrowOffsetCompares(Function &F, ScalarEvolution &SE) {
  if (!AGXNarrowOffsetCompares)
    return false;
  using namespace PatternMatch;
  bool Changed = false;
  for (Instruction &I : make_early_inc_range(instructions(F))) {
    auto *Cmp = dyn_cast<ICmpInst>(&I);
    Value *X;
    const APInt *C, *K;
    if (!Cmp || !(Cmp->isUnsigned() || Cmp->isEquality()) ||
        !Cmp->getOperand(0)->getType()->isIntegerTy(64) ||
        !match(Cmp->getOperand(0), m_Add(m_ZExt(m_Value(X)), m_APInt(C))) ||
        !match(Cmp->getOperand(1), m_APInt(K)) ||
        !X->getType()->isIntegerTy(32))
      continue;
    ConstantRange R = SE.getUnsignedRange(SE.getSCEV(X)).zeroExtend(128);
    APInt C128 = C->sext(128), K128 = K->zext(128);
    APInt Top = APInt(128, 1).shl(32);
    APInt Lo = R.getUnsignedMin() + C128, Hi = R.getUnsignedMax() + C128;
    APInt NK = K128 - C128;
    if (R.isFullSet() || Lo.isNegative() || !Hi.ult(Top) || NK.isNegative() ||
        !NK.ult(Top))
      continue;
    IRBuilder<> B(Cmp);
    Value *N = B.CreateICmp(Cmp->getPredicate(), X,
                            ConstantInt::get(X->getType(), NK.trunc(32)));
    N->takeName(Cmp);
    Value *Old = Cmp->getOperand(0);
    Cmp->replaceAllUsesWith(N);
    Cmp->eraseFromParent();
    RecursivelyDeleteTriviallyDeadInstructions(Old);
    SE.forgetValue(X);
    Changed = true;
  }
  return Changed;
}

static cl::opt<bool> AGXRebaseCompares(
    "agx-rebase-compares", cl::init(true), cl::Hidden,
    cl::desc("A compare of an induction value with an invariant on another "
             "header phi of the same step (its offset added to the "
             "invariant) where neither side can wrap"));

/// In a loop, a compare of A = {a0,+,s} (an induction value the loop only
/// computes for it, attention's causal mask j = lane + c <= row) with a
/// loop-invariant B is the compare of a 32-bit header phi I = {i0,+,s} of
/// the same step (the load's index base + lane + c) with B + D, D = i0 - a0
/// invariant: I = A + D at every iteration, and an unsigned order (or
/// equality) holds of A + D and B + D where neither passes 2^32 (bounds of
/// A, B and D). B + D is computed before the loop; A's add (and a counter
/// left only to the exit test: mergeUpCounter) goes (L15-E447).
static bool rebaseCompares(Loop &L, ScalarEvolution &SE, const Function &F) {
  BasicBlock *Pre = L.getLoopPreheader();
  if (!AGXRebaseCompares || !Pre || !L.isInnermost())
    return false;
  using namespace PatternMatch;
  auto Bound = [&](const SCEV *X) -> std::optional<APInt> {
    APInt R = SE.getUnsignedRangeMax(X).zext(128);
    std::optional<APInt> B = upperBound(X, SE, F);
    return B && B->ult(R) ? *B : R;
  };
  Type *I32 = Type::getInt32Ty(F.getContext());
  // a 32-bit value V stands for (an i32, the zero extension of one, a
  // constant below 2^32)
  auto Narrow = [&](Value *V) -> Value * {
    if (V->getType() == I32)
      return V;
    Value *X;
    if (match(V, m_ZExt(m_Value(X))) && X->getType() == I32)
      return X;
    if (auto *C = dyn_cast<ConstantInt>(V))
      if (C->getValue().isIntN(32))
        return ConstantInt::get(I32, C->getZExtValue());
    return nullptr;
  };
  SmallVector<ICmpInst *, 4> Cmps;
  for (BasicBlock *BB : L.blocks())
    for (Instruction &I : *BB)
      if (auto *C = dyn_cast<ICmpInst>(&I))
        if (C->isUnsigned() || C->isEquality())
          Cmps.push_back(C);
  bool Changed = false;
  APInt Top = APInt(128, 1).shl(32);
  for (ICmpInst *C : Cmps) {
    for (unsigned Side = 0; Side < 2; ++Side) {
      Value *A = Narrow(C->getOperand(Side)),
            *B = Narrow(C->getOperand(1 - Side));
      if (!A || !B || !L.isLoopInvariant(B))
        continue;
      auto *SA = dyn_cast<SCEVAddRecExpr>(SE.getSCEV(A));
      if (!SA || SA->getLoop() != &L || !SA->isAffine())
        continue;
      PHINode *Found = nullptr;
      const SCEV *D = nullptr;
      for (PHINode &P : L.getHeader()->phis()) {
        if (P.getType() != I32 || &P == A)
          continue;
        auto *SI = dyn_cast<SCEVAddRecExpr>(SE.getSCEV(&P));
        if (!SI || SI->getLoop() != &L || !SI->isAffine() ||
            SI->getStepRecurrence(SE) != SA->getStepRecurrence(SE))
          continue;
        const SCEV *Diff = SE.getMinusSCEV(SI->getStart(), SA->getStart());
        if (!SE.isLoopInvariant(Diff, &L) || isa<SCEVCouldNotCompute>(Diff) ||
            Diff->isZero())
          continue;
        std::optional<APInt> BA = Bound(SA), BB = Bound(SE.getSCEV(B)),
                             BD = Bound(Diff);
        if (!BA || !BB || !BD || !(*BA + *BD).ult(Top) ||
            !(*BB + *BD).ult(Top))
          continue;
        Found = &P;
        D = Diff;
        break;
      }
      if (!Found)
        continue;
      SCEVExpander Exp(SE, "agx.rebase");
      if (!Exp.isSafeToExpand(D))
        continue;
      Value *DV = Exp.expandCodeFor(D, I32, Pre->getTerminator());
      IRBuilder<> PB(Pre->getTerminator());
      Value *NB = PB.CreateAdd(B, DV, "agx.rebased");
      IRBuilder<> CB(C);
      Value *N = Side == 0 ? CB.CreateICmp(C->getPredicate(), Found, NB)
                           : CB.CreateICmp(C->getPredicate(), NB, Found);
      C->replaceAllUsesWith(N);
      Value *Old = C->getOperand(Side);
      C->eraseFromParent();
      RecursivelyDeleteTriviallyDeadInstructions(Old);
      SE.forgetLoop(&L);
      Changed = true;
      break;
    }
  }
  return Changed;
}

static cl::opt<bool> AGXMergeLaggingCounters(
    "agx-merge-lagging-counters", cl::init(true), cl::Hidden,
    cl::desc("A counter one step behind another of the same step: its "
             "increment as the other counter"));

/// Two header phis stepped by the same constant k, p = c, c + k, ... and
/// q = c - k, c, c + k, ...: q's increment q + k is p at every iteration
/// (find_first: loop strength reduction's count from -1 for the exit value
/// beside the narrowed index from 0). Where q has no other use, the uses of
/// its increment take p, and q and the increment go: an add an iteration and
/// a register fewer. p's increment keeps only the wrap flags both have (it
/// computes what q's did: p_n = p_{n-1} + k, q'_n = p_{n-1} + k), so p is
/// poison no more often than q' was (L15-E794).
static cl::opt<bool> AGXExitValueFromIncrement(
    "agx-exit-value-from-increment", cl::init(true), cl::Hidden,
    cl::desc("A counter's value after its loop as its increment less the "
             "step there"));

static bool mergeLaggingCounters(Loop &L, DominatorTree &DT) {
  using namespace PatternMatch;
  BasicBlock *Pre = L.getLoopPreheader(), *Latch = L.getLoopLatch();
  if (!Pre || !Latch)
    return false;
  struct Counter {
    PHINode *P;
    BinaryOperator *Inc;
    APInt Start, Step;
  };
  SmallVector<Counter, 4> Counters;
  for (PHINode &P : L.getHeader()->phis()) {
    if (!P.getType()->isIntegerTy() || P.getNumIncomingValues() != 2)
      continue;
    auto *C = dyn_cast<ConstantInt>(P.getIncomingValueForBlock(Pre));
    auto *Inc = dyn_cast<BinaryOperator>(P.getIncomingValueForBlock(Latch));
    const APInt *K;
    if (!C || !Inc || !L.contains(Inc) ||
        !match(Inc, m_Add(m_Specific(&P), m_APInt(K))))
      continue;
    Counters.push_back({&P, Inc, C->getValue(), *K});
  }
  for (Counter &Q : Counters)
    for (Counter &P : Counters) {
      if (&P == &Q || P.P->getType() != Q.P->getType() || P.Step != Q.Step ||
          Q.Start + Q.Step != P.Start || !Q.P->hasOneUse() ||
          Q.P->user_back() != Q.Inc)
        continue;
      if (!Q.Inc->hasNoUnsignedWrap())
        P.Inc->setHasNoUnsignedWrap(false);
      if (!Q.Inc->hasNoSignedWrap())
        P.Inc->setHasNoSignedWrap(false);
      Q.Inc->replaceAllUsesWith(P.P);
      RecursivelyDeleteDeadPHINode(Q.P);
      return true;
    }
  // A counter read after the loop is live past its increment, so the two
  // take two registers and the phi a copy every iteration (find_first's
  // exit value). Outside the loop it is the increment less the step, in
  // each block of such uses that the increment dominates: one add after
  // the loop (L15-E795).
  bool Changed = false;
  if (AGXExitValueFromIncrement)
    for (Counter &P : Counters) {
      DenseMap<BasicBlock *, Value *> Before;
      for (Use &U : make_early_inc_range(P.P->uses())) {
        auto *I = dyn_cast<Instruction>(U.getUser());
        if (!I || isa<PHINode>(I) || L.contains(I) ||
            !DT.dominates(P.Inc, I->getParent()))
          continue;
        Value *&V = Before[I->getParent()];
        if (!V)
          V = BinaryOperator::CreateAdd(
              P.Inc, ConstantInt::get(P.Inc->getType(), -P.Step),
              P.P->getName() + ".exit",
              I->getParent()->getFirstInsertionPt());
        U.set(V);
        Changed = true;
      }
    }
  return Changed;
}

static cl::opt<bool> AGXNarrowAfterCounters(
    "agx-narrow-bounded-after-counters", cl::init(true), cl::Hidden,
    cl::desc("agx-narrow-bounded-i64 again after the counters are narrowed"));

static cl::opt<bool> AGXMergeUpCounters(
    "agx-merge-up-counters", cl::init(true), cl::Hidden,
    cl::desc("Exit on an index rather than on a counter up from zero that "
             "only the exit test uses"));

static cl::opt<bool> AGXMergeUpCountersVariableStep(
    "agx-merge-up-counters-variable-step", cl::init(true), cl::Hidden,
    cl::desc("Also for a step invariant in the loop (not a constant): "
             "equality tests, and <u where the bounds fit"));

/// The up-counting form of mergeDownCounter: c = 0, s, 2s, ... with c' = c +
/// s used only by the latch's exit test c' <u n (or c' != n), beside an
/// index i = i0, i0 + s, ... stepped by the same s (an MLIR loop from the
/// lane in steps of 32 after narrowing: the counter against the trip, the
/// index for the address). Then i' = i0 + c' (mod 2^32) at every iteration,
/// so the test is i' != i0 + n, exactly; for <u, i0 + c' and i0 + n must not
/// wrap: c' stays below n + s, so upperBound(i0) + upperBound(n) + s < 2^32
/// suffices. Where i0 is unbounded (a threadgroup position) and s is a
/// power of two, c' <u n is c' != t for t, the first multiple of s at or
/// above max(n, 1), so i' != i0 + t. One add an iteration fewer, and a register (L15-E386).
/// A step s invariant in the loop but not constant (a grid stride) takes
/// upperBound(s) in place of s: equality tests always, <u where the bounds
/// fit (L15-E417).
static bool mergeUpCounter(PHINode &C, Loop &L, ScalarEvolution &SE,
                           const Function &F) {
  using namespace PatternMatch;
  BasicBlock *Pre = L.getLoopPreheader(), *Latch = L.getLoopLatch();
  if (!Pre || !Latch || !C.getType()->isIntegerTy(32) ||
      C.getNumIncomingValues() != 2 ||
      !match(C.getIncomingValueForBlock(Pre), m_Zero()))
    return false;
  auto *Cn = dyn_cast<BinaryOperator>(C.getIncomingValueForBlock(Latch));
  if (!Cn || Cn->getParent() != Latch || !C.hasOneUse())
    return false;
  // The step: a constant, or a value invariant in the loop (a grid stride,
  // with <u where the bounds fit; L15-E417).
  const APInt *S = nullptr;
  Value *SV = nullptr;
  if (match(Cn, m_Add(m_Specific(&C), m_APInt(S)))) {
    if (S->isZero() || S->isNegative())
      return false;
  } else if (!AGXMergeUpCountersVariableStep ||
             !match(Cn, m_c_Add(m_Specific(&C), m_Value(SV))) ||
             !L.isLoopInvariant(SV)) {
    return false;
  }
  ICmpInst *Cmp = nullptr;
  for (User *U : Cn->users()) {
    if (U == &C)
      continue;
    auto *I = dyn_cast<ICmpInst>(U);
    if (Cmp || !I || I->getOperand(0) != Cn || !I->hasOneUse() ||
        I->user_back() != Latch->getTerminator() ||
        (I->getPredicate() != ICmpInst::ICMP_ULT && !I->isEquality()))
      return false;
    Cmp = I;
  }
  if (!Cmp)
    return false;
  Value *N = Cmp->getOperand(1);
  if (!L.isLoopInvariant(N))
    return false;
  for (PHINode &I : L.getHeader()->phis()) {
    if (&I == &C || !I.getType()->isIntegerTy(32) ||
        I.getNumIncomingValues() != 2)
      continue;
    auto *In = dyn_cast<BinaryOperator>(I.getIncomingValueForBlock(Latch));
    const APInt *T;
    if (!In || In->getParent() != Latch ||
        !In->comesBefore(Latch->getTerminator()))
      continue;
    Value *TV = nullptr;
    if (S ? !match(In, m_Add(m_Specific(&I), m_APInt(T))) || *T != *S
          : !match(In, m_c_Add(m_Specific(&I), m_Value(TV))) ||
                !L.isLoopInvariant(TV) ||
                SE.getSCEV(TV) != SE.getSCEV(SV))
      continue;
    Value *I0 = I.getIncomingValueForBlock(Pre);
    ICmpInst::Predicate Pred = Cmp->getPredicate();
    bool RoundUp = false;
    if (!Cmp->isEquality()) {
      // (upperBound's or scalar evolution's range, the smaller)
      auto Bound = [&](Value *V) {
        const SCEV *X = SE.getSCEV(V);
        APInt R = SE.getUnsignedRangeMax(X).zext(128);
        std::optional<APInt> B = upperBound(X, SE, F);
        return B && B->ult(R) ? *B : R;
      };
      std::optional<APInt> BI = Bound(I0), BN = Bound(N);
      APInt BS = S ? S->zext(128) : Bound(SV);
      APInt Top = APInt(128, 1).shl(32);
      if (!BN || !(*BN + BS).ult(Top))
        continue;
      if (!BI || !(*BI + *BN + BS).ult(Top)) {
        // i0 + n may wrap: exit where c' first reaches n, at
        // t = s * ceil(max(n, 1) / s), i' != i0 + t (exact mod 2^32).
        if (!S || !S->isPowerOf2())
          continue;
        RoundUp = true;
        Pred = ICmpInst::ICMP_NE;
      }
    }
    IRBuilder<> PB(Pre->getTerminator());
    Value *Trip = N;
    if (RoundUp) {
      // (max(n, 1) is n where the loop is only entered for n != 0)
      const SCEV *SN = SE.getSCEV(N);
      if (!SE.isLoopEntryGuardedByCond(&L, ICmpInst::ICMP_NE, SN,
                                       SE.getZero(SN->getType())))
        Trip = PB.CreateBinaryIntrinsic(Intrinsic::umax, N,
                                        ConstantInt::get(N->getType(), 1));
      Trip = PB.CreateAnd(
          PB.CreateNUWAdd(Trip, ConstantInt::get(N->getType(), *S - 1)),
          ConstantInt::get(N->getType(), -*S));
    }
    Value *End = PB.CreateAdd(I0, Trip);
    IRBuilder<> B(Latch->getTerminator());
    Value *NewCmp = B.CreateICmp(Pred, In, End);
    Cmp->replaceAllUsesWith(NewCmp);
    Cmp->eraseFromParent();
    Cn->replaceAllUsesWith(PoisonValue::get(Cn->getType()));
    Cn->eraseFromParent();
    C.eraseFromParent();
    SE.forgetLoop(&L);
    return true;
  }
  return false;
}

/// In a loop, device accesses at B[zext(X + C_k)] (an unrolled column walk:
/// x[i + 512 k]) each take a 32-bit addition for their index and a register
/// for each C_k; B + zext(X), one 64-bit addition an iteration (its uniform
/// base's copy hoisted), with the C_k as immediate indices, where X + C_k
/// provably does not wrap (upperBound). Before the structurizer, which
/// leaves SCEV no trip count. L15-E230 found the straight-line version no
/// better: there the copy is paid where the additions were.
static cl::opt<unsigned> AGXHoistAddressOffsets(
    "agx-hoist-address-offsets", cl::init(8), cl::Hidden,
    cl::desc("In an innermost loop, an i64 address (b + x) + c with b "
             "invariant as (b + c) + x, for up to this many new bases"));

/// The PTX front end's integer address of a field, gep i8 (inttoptr (b + x)),
/// c, with b invariant in the loop and x not: as inttoptr ((b + c) + x), its
/// base hoisted, the access takes the base and x as its index register (a
/// 64-bit addition per access each iteration before: embedding's second
/// half of a float4). A new base is a register pair live through the loop:
/// at most AGXHoistAddressOffsets of them per loop.
static bool hoistAddressOffsets(Loop &L) {
  using namespace PatternMatch;
  BasicBlock *Pre = L.getLoopPreheader();
  if (!Pre || !AGXHoistAddressOffsets)
    return false;
  struct Use_ {
    GetElementPtrInst *G;
    Value *B, *X;
    int64_t C;
  };
  SmallVector<Use_, 8> Uses;
  for (BasicBlock *BB : L.blocks())
    for (Instruction &I : *BB) {
      auto *G = dyn_cast<GetElementPtrInst>(&I);
      const APInt *C;
      if (!G || G->getNumIndices() != 1 ||
          !G->getSourceElementType()->isIntegerTy(8) ||
          !match(G->getOperand(1), m_APInt(C)) || C->isZero() ||
          G->getAddressSpace() != AGX::DEVICE_ADDRESS)
        continue;
      auto *I2P = dyn_cast<IntToPtrInst>(G->getPointerOperand());
      if (!I2P)
        continue;
      auto *A = dyn_cast<BinaryOperator>(I2P->getOperand(0));
      if (!A || A->getOpcode() != Instruction::Add || !L.contains(A) ||
          !A->getType()->isIntegerTy(64))
        continue;
      Value *B = A->getOperand(0), *X = A->getOperand(1);
      if (!L.isLoopInvariant(B))
        std::swap(B, X);
      if (!L.isLoopInvariant(B) || L.isLoopInvariant(X) ||
          isa<Constant>(B))
        continue;
      // only accesses through it
      if (!all_of(G->users(), [&](User *U) {
            if (auto *Ld = dyn_cast<LoadInst>(U))
              return Ld->getPointerOperand() == G;
            if (auto *St = dyn_cast<StoreInst>(U))
              return St->getPointerOperand() == G;
            return false;
          }))
        continue;
      Uses.push_back({G, B, X, C->getSExtValue()});
    }
  SmallVector<std::pair<Value *, int64_t>, 4> Bases;
  for (Use_ &U : Uses)
    if (!is_contained(Bases, std::make_pair(U.B, U.C)))
      Bases.push_back({U.B, U.C});
  if (Uses.empty() || Bases.size() > AGXHoistAddressOffsets)
    return false;
  IRBuilder<> PB(Pre->getTerminator());
  DenseMap<std::pair<Value *, int64_t>, Value *> NewBase;
  for (auto [B, C] : Bases)
    NewBase[{B, C}] = PB.CreateAdd(B, ConstantInt::get(B->getType(), C));
  for (Use_ &U : Uses) {
    IRBuilder<> B(U.G);
    Value *A = B.CreateAdd(NewBase[{U.B, U.C}], U.X);
    U.G->replaceAllUsesWith(B.CreateIntToPtr(A, U.G->getType()));
    U.G->eraseFromParent();
  }
  return true;
}

/// A device access at p + ((x + ext(y)) << c) (or p[x + ext(y)]) in a loop,
/// with p and x invariant and y a 32-bit value that is not: the PTX front
/// end's (long)blockIdx.x * n + i. Two 64-bit additions an access (half-rate
/// wide adds) where (p + (x << c)) + (ext(y) << c), the base computed once in
/// the preheader, takes the access's 32-bit index register: argmax's eight
/// unrolled loads. Exact in modular arithmetic (no wrap flags needed); the
/// new GEPs carry no inbounds.
static cl::opt<unsigned> AGXSplitInvariantIndices(
    "agx-split-invariant-indices", cl::init(8), cl::Hidden,
    cl::desc("In an innermost loop, a device address p + ((x + ext(y)) << c) "
             "with p, x invariant as (p + (x << c)) + (ext(y) << c), for up "
             "to this many new bases"));

static bool splitInvariantIndices(Loop &L) {
  using namespace PatternMatch;
  BasicBlock *Pre = L.getLoopPreheader();
  if (!Pre || !AGXSplitInvariantIndices)
    return false;
  // invariant, or a cast of an invariant value made in the loop
  std::function<bool(Value *)> Inv = [&](Value *V) {
    if (L.isLoopInvariant(V))
      return true;
    auto *C = dyn_cast<CastInst>(V);
    return C && C->getParent() == L.getHeader() && Inv(C->getOperand(0));
  };
  struct Site {
    GetElementPtrInst *G;
    Value *P, *X, *Y;
    unsigned Shift; // (gep i8 with a shifted index; 0 for a typed GEP)
  };
  SmallVector<Site, 8> Sites;
  for (BasicBlock *BB : L.blocks())
    for (Instruction &I : *BB) {
      auto *G = dyn_cast<GetElementPtrInst>(&I);
      if (!G || G->getNumIndices() != 1 ||
          G->getAddressSpace() != AGX::DEVICE_ADDRESS ||
          !Inv(G->getPointerOperand()))
        continue;
      Value *Idx = G->getOperand(1), *A;
      uint64_t Sh = 0;
      const APInt *C;
      if (G->getSourceElementType()->isIntegerTy(8)) {
        if (match(Idx, m_Shl(m_Value(A), m_APInt(C))) && C->ult(4))
          Sh = C->getZExtValue();
        else if (match(Idx, m_Mul(m_Value(A), m_APInt(C))) && C->isPowerOf2() &&
                 C->logBase2() < 4)
          Sh = C->logBase2();
        else
          continue;
      } else {
        A = Idx;
      }
      Value *X, *Y;
      if (!A->getType()->isIntegerTy(64) ||
          !match(A, m_Add(m_Value(X), m_Value(Y))))
        continue;
      if (!Inv(X))
        std::swap(X, Y);
      if (!Inv(X) || Inv(Y) || isa<Constant>(X) ||
          !match(Y, m_ZExtOrSExt(m_Value())) ||
          !cast<CastInst>(Y)->getSrcTy()->isIntegerTy(32))
        continue;
      if (!all_of(G->users(), [&](User *U) {
            if (auto *Ld = dyn_cast<LoadInst>(U))
              return Ld->getPointerOperand() == G;
            if (auto *St = dyn_cast<StoreInst>(U))
              return St->getPointerOperand() == G;
            return false;
          }))
        continue;
      Sites.push_back({G, G->getPointerOperand(), X, Y, unsigned(Sh)});
    }
  if (Sites.empty())
    return false;
  using Key = std::tuple<Value *, Value *, unsigned, Type *>;
  MapVector<Key, Value *> Bases;
  for (Site &S : Sites)
    Bases.insert({{S.P, S.X, S.Shift, S.G->getSourceElementType()}, nullptr});
  if (Bases.size() > AGXSplitInvariantIndices)
    return false;
  IRBuilder<> PB(Pre->getTerminator());
  // the invariant value in the preheader (a cast made in the loop cloned)
  std::function<Value *(Value *)> Hoisted = [&](Value *V) -> Value * {
    if (L.isLoopInvariant(V))
      return V;
    auto *C = cast<CastInst>(V);
    return PB.CreateCast(C->getOpcode(), Hoisted(C->getOperand(0)),
                         C->getDestTy(), C->getName() + ".pre");
  };
  for (auto &[K, NB] : Bases) {
    auto [P, X, Sh, Ty] = K;
    Value *XO = Hoisted(X);
    if (Sh)
      XO = PB.CreateShl(XO, Sh);
    NB = PB.CreateGEP(Ty, Hoisted(P), XO, "split.base");
  }
  for (Site &S : Sites) {
    IRBuilder<> B(S.G);
    Value *YO = S.Shift ? B.CreateShl(S.Y, S.Shift) : S.Y;
    Value *NB =
        Bases[{S.P, S.X, S.Shift, S.G->getSourceElementType()}];
    Value *N = B.CreateGEP(S.G->getSourceElementType(), NB, YO);
    N->takeName(S.G);
    S.G->replaceAllUsesWith(N);
    S.G->eraseFromParent();
  }
  return true;
}

static bool shareLoopIndexBases(Function &F, LoopInfo &LI,
                                ScalarEvolution &SE) {
  if (!LoopIndexBases || LI.empty())
    return false;
  const DataLayout &DL = F.getDataLayout();
  struct Member {
    GetElementPtrInst *GEP;
    int64_t C;
  };
  using Key = std::tuple<BasicBlock *, Value *, Value *, Type *>;
  MapVector<Key, SmallVector<Member, 8>> Groups;
  for (Instruction &I : instructions(F)) {
    if (!LI.getLoopFor(I.getParent()))
      continue;
    Value *Ptr = getLoadStorePointerOperand(&I);
    if (!Ptr || Ptr->getType()->getPointerAddressSpace() != AGX::DEVICE_ADDRESS)
      continue;
    Type *Ty = getLoadStoreType(&I);
    auto *GEP = dyn_cast<GetElementPtrInst>(Ptr);
    if (!Ty->isSized() || !GEP || GEP->getNumIndices() != 1 ||
        GEP->getParent() != I.getParent())
      continue;
    auto *Z = dyn_cast<ZExtInst>(GEP->getOperand(1));
    if (!Z || !Z->getSrcTy()->isIntegerTy(32) || !Z->getDestTy()->isIntegerTy(64))
      continue;
    Value *N = Z->getOperand(0), *X = N;
    int64_t C = 0;
    const APInt *CA;
    using namespace PatternMatch;
    if (match(N, m_Add(m_Value(X), m_APInt(CA))) ||
        match(N, m_DisjointOr(m_Value(X), m_APInt(CA)))) {
      C = CA->getSExtValue();
      // X + C wraps for no X: below 2^32 above, and at least -C below (the
      // bounds hold as the upper one keeps X's own sums from wrapping).
      const SCEV *SX = SE.getSCEV(X);
      std::optional<APInt> B = upperBound(SX, SE, F);
      if (!B || (*B + std::max<int64_t>(C, 0)).ugt(APInt(128, 0xffffffffu)))
        continue;
      if (C < 0) {
        std::optional<APInt> Lo = lowerBound(SX, SE);
        if (!Lo || Lo->ult(APInt(128, uint64_t(-C))))
          continue;
      }
    }
    Type *Elt = GEP->getSourceElementType();
    uint64_t Size = DL.getTypeAllocSize(Elt);
    unsigned EltBits = Ty->isPointerTy() ? 64 : Ty->getScalarSizeInBits();
    if (!isPowerOf2_32(EltBits) || EltBits < 8)
      continue;
    int64_t Unit = std::min(EltBits, 32u) / 8, Bytes = C * int64_t(Size);
    if (Bytes % Unit || !isInt<16>(Bytes / Unit))
      continue;
    Groups[{GEP->getParent(), GEP->getPointerOperand(), X, Elt}].push_back(
        {GEP, C});
  }
  bool Changed = false;
  SmallVector<WeakTrackingVH, 16> Dead;
  for (auto &[K, Members] : Groups) {
    SmallSet<int64_t, 8> Cs;
    for (const Member &M : Members)
      if (M.C)
        Cs.insert(M.C);
    if (Cs.size() < LoopIndexBases)
      continue;
    auto [BB, Base, X, Elt] = K;
    Instruction *First = Members.front().GEP;
    for (const Member &M : Members)
      if (M.GEP->comesBefore(First))
        First = M.GEP;
    IRBuilder<> B(First);
    Value *P = B.CreateGEP(Elt, Base, B.CreateZExt(X, B.getInt64Ty()),
                           "loop.base");
    uint64_t Size = DL.getTypeAllocSize(Elt);
    for (const Member &M : Members) {
      Value *New = P;
      if (M.C) {
        IRBuilder<> MB(M.GEP);
        New = MB.CreateGEP(MB.getInt8Ty(), P, MB.getInt64(M.C * int64_t(Size)));
      }
      M.GEP->replaceAllUsesWith(New);
      Dead.push_back(M.GEP);
    }
    Changed = true;
  }
  RecursivelyDeleteTriviallyDeadInstructionsPermissive(Dead);
  return Changed;
}

bool AGXNarrowInductions::runOnFunction(Function &F) {
  if (!AGXNarrowInductionsOpt || skipFunction(F))
    return false;
  LoopInfo &LI = getAnalysis<LoopInfoWrapperPass>().getLoopInfo();
  ScalarEvolution &SE = getAnalysis<ScalarEvolutionWrapperPass>().getSE();
  DominatorTree &DT = getAnalysis<DominatorTreeWrapperPass>().getDomTree();
  bool Changed = false;
  // Signed operations of values SCEV proves non-negative (a loop counter
  // from a thread position, say) as unsigned ones: a sign extension as a
  // zero extension (whose 64-bit uses need no high word: a multiplication of
  // it is one instruction fewer, and no asr of the sign), a signed division
  // or arithmetic shift right as the unsigned / logical one.
  if (AGXNonNegativeCasts) {
    SmallVector<Instruction *, 8> Work;
    for (Instruction &I : instructions(F))
      if (isa<SExtInst>(I) ||
          ((I.getOpcode() == Instruction::AShr ||
            I.getOpcode() == Instruction::SDiv) &&
           I.getType()->isIntegerTy()))
        Work.push_back(&I);
    for (Instruction *I : Work) {
      Value *X = I->getOperand(0);
      if (!SE.isSCEVable(X->getType()) || !SE.isKnownNonNegative(SE.getSCEV(X)))
        continue;
      Instruction *R;
      if (isa<SExtInst>(I)) {
        R = new ZExtInst(X, I->getType(), "", I->getIterator());
        R->setNonNeg(true);
      } else if (I->getOpcode() == Instruction::AShr) {
        R = BinaryOperator::CreateLShr(X, I->getOperand(1), "", I->getIterator());
        R->setIsExact(I->isExact());
      } else {
        // x / d for x >= 0 is udiv only where d > 0 too
        Value *D = I->getOperand(1);
        if (!SE.isKnownPositive(SE.getSCEV(D)))
          continue;
        R = BinaryOperator::CreateUDiv(X, D, "", I->getIterator());
        R->setIsExact(I->isExact());
      }
      R->takeName(I);
      R->setDebugLoc(I->getDebugLoc());
      I->replaceAllUsesWith(R);
      SE.forgetValue(I);
      I->eraseFromParent();
      Changed = true;
    }
  }
  for (Loop *L : LI.getLoopsInPreorder()) {
    SmallVector<PHINode *, 4> Phis;
    for (PHINode &Phi : L->getHeader()->phis())
      if (Phi.getType()->isIntegerTy(64))
        Phis.push_back(&Phi);
    bool Narrowed = false;
    for (PHINode *Phi : Phis)
      Narrowed |= narrow(*Phi, *L, SE);
    // The extensions of a narrowed value that its old 64-bit uses left
    // (dead, but uses that the one-use tests below would count).
    if (Narrowed && AGXDeadAfterNarrowing) {
      SmallVector<WeakTrackingVH, 8> Dead;
      for (BasicBlock *BB : L->blocks())
        for (Instruction &I : *BB)
          if (isInstructionTriviallyDead(&I))
            Dead.push_back(&I);
      for (WeakTrackingVH &V : Dead)
        if (auto *I = dyn_cast_or_null<Instruction>(V)) {
          SE.forgetValue(I);
          RecursivelyDeleteTriviallyDeadInstructions(I);
        }
    }
    Changed |= Narrowed;
    if (AGXElementIndices && L->isInnermost()) {
      SmallVector<PHINode *, 4> Narrow;
      for (PHINode &Phi : L->getHeader()->phis())
        if (Phi.getType()->isIntegerTy(32))
          Narrow.push_back(&Phi);
      for (PHINode *Phi : Narrow)
        Changed |= elementIndex(*Phi, *L);
    }
    if (AGXPointersFromCounters && L->isInnermost()) {
      SmallVector<PHINode *, 4> Ptrs;
      for (PHINode &Phi : L->getHeader()->phis())
        if (Phi.getType()->isPointerTy() || Phi.getType()->isIntegerTy(64))
          Ptrs.push_back(&Phi);
      bool Rewritten = false;
      for (PHINode *Phi : Ptrs)
        Rewritten |= pointerFromCounter(*Phi, *L, SE);
      if (Rewritten) {
        // counters whose exit test moved to a relative one (j, j + t)
        SE.forgetLoop(L);
        SmallVector<WeakTrackingVH, 4> Counters;
        for (PHINode &Phi : L->getHeader()->phis())
          Counters.push_back(&Phi);
        for (WeakTrackingVH &V : Counters)
          if (auto *Phi = dyn_cast_or_null<PHINode>(V))
            RecursivelyDeleteDeadPHINode(Phi);
      }
      Changed |= Rewritten;
    }
    if (AGXMergeDownCounters && L->isInnermost()) {
      SmallVector<PHINode *, 4> Counters;
      for (PHINode &Phi : L->getHeader()->phis())
        if (Phi.getType()->isIntegerTy(32))
          Counters.push_back(&Phi);
      for (PHINode *Phi : Counters)
        if (mergeDownCounter(*Phi, *L, SE)) {
          Changed = true;
          break;
        }
    }
    if (AGXMergeUpCounters && L->isInnermost()) {
      SmallVector<PHINode *, 4> Counters;
      for (PHINode &Phi : L->getHeader()->phis())
        if (Phi.getType()->isIntegerTy(32))
          Counters.push_back(&Phi);
      for (PHINode *Phi : Counters)
        if (mergeUpCounter(*Phi, *L, SE, F)) {
          Changed = true;
          break;
        }
    }
    if (AGXMergeLaggingCounters)
      while (mergeLaggingCounters(*L, DT)) {
        SE.forgetLoop(L);
        Changed = true;
      }
    if (AGXSplitOffsetInductions && L->isInnermost()) {
      SmallVector<PHINode *, 4> Wide;
      for (PHINode &Phi : L->getHeader()->phis())
        if (Phi.getType()->isIntegerTy(64))
          Wide.push_back(&Phi);
      for (PHINode *Phi : Wide)
        Changed |= splitOffsets(*Phi, *L, SE, DT);
    }
  }
  Changed |= shareLoopIndexBases(F, LI, SE);
  for (Loop *L : LI.getLoopsInPreorder())
    if (L->isInnermost()) {
      Changed |= hoistAddressOffsets(*L);
      Changed |= splitInvariantIndices(*L);
    }
  // (a narrowed index's element index beside a 32-bit copy of the index)
  if (AGXMergeCongruentCounters)
    Changed |= mergeCongruentCounters(F);
  if (!AGXSplitWideCounters)
    return Changed;
  // Innermost loops only: each split adds blocks that the other loops'
  // LoopInfo does not see.
  SmallVector<WideCounter, 4> Counters;
  for (Loop *L : LI.getLoopsInPreorder()) {
    if (!L->isInnermost())
      continue;
    for (PHINode &Phi : L->getHeader()->phis())
      if (Phi.getType()->isIntegerTy(64))
        if (auto W = matchWideCounter(Phi, *L, SE)) {
          Counters.push_back(*W);
          break;
        }
  }
  for (const WideCounter &W : Counters)
    splitWideCounter(W);
  Changed |= !Counters.empty();
  // (a split counter's low word beside a 32-bit copy of the counter)
  if (AGXMergeCongruentCounters && !Counters.empty())
    Changed |= mergeCongruentCounters(F);
  // (64-bit trees of the narrowed counters' extensions, which the
  // CodeGenPrepare pass saw as 64-bit phis: a mask j <= i of j = lane + c)
  if (AGXNarrowAfterCounters)
    Changed |= AGX::narrowBoundedI64(F);
  // (on the final 32-bit compares, with analyses of the function as it now
  // is: the splits added blocks)
  if (AGXRebaseCompares || AGXNarrowOffsetCompares) {
    DominatorTree DT2(F);
    LoopInfo LI2(DT2);
    TargetLibraryInfoImpl TLII(F.getParent()->getTargetTriple());
    TargetLibraryInfo TLI(TLII, &F);
    AssumptionCache AC(F);
    ScalarEvolution SE2(F, TLI, AC, DT2, LI2);
    Changed |= narrowOffsetCompares(F, SE2);
    if (!AGXRebaseCompares)
      return Changed;
    for (Loop *L : LI2.getLoopsInPreorder()) {
      if (!rebaseCompares(*L, SE2, F) || !AGXMergeUpCounters)
        continue;
      Changed = true;
      // (what the rebased compare's operand left dead, whose uses the
      // counter's one-use test would count)
      SmallVector<WeakTrackingVH, 8> Dead;
      for (BasicBlock *BB : L->blocks())
        for (Instruction &I : *BB)
          if (isInstructionTriviallyDead(&I))
            Dead.push_back(&I);
      for (WeakTrackingVH &V : Dead)
        if (auto *I = dyn_cast_or_null<Instruction>(V)) {
          SE2.forgetValue(I);
          RecursivelyDeleteTriviallyDeadInstructions(I);
        }
      SmallVector<PHINode *, 4> Counters;
      for (PHINode &Phi : L->getHeader()->phis())
        if (Phi.getType()->isIntegerTy(32))
          Counters.push_back(&Phi);
      for (PHINode *Phi : Counters)
        if (mergeUpCounter(*Phi, *L, SE2, F))
          break;
    }
  }
  return Changed;
}
