//===-- AGXCodeGenPrepareNarrowing.cpp - AGX integer narrowing ------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Integer narrowing and index arithmetic for AGXCodeGenPrepare: 64-bit
// values and compares in 32 bits, truncated operations, masked indices,
// signed wide multiplies, extensions of multiplies, a loop's indices rebased
// and its argmax index kept relative to the counter, exact dyadic sums in
// integers and the no-wrap flags of bounded positions.
//
//===----------------------------------------------------------------------===//

#include "AGX.h"
#include "AGXCodeGenPrepare.h"
#include "Utils/AGXBaseInfo.h"
#include "llvm/ADT/GenericUniformityImpl.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Analysis/DomConditionCache.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Analysis/ScalarEvolutionExpressions.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DiagnosticInfo.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/IR/ValueHandle.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/Local.h"
#include "llvm/Transforms/Utils/ScalarEvolutionExpander.h"
#include "llvm/Transforms/Utils/ValueMapper.h"
#include <cmath>
#include <set>
#include <tuple>

using namespace llvm;
using namespace llvm::AGXCGP;

/// A loop of two blocks that exits from both (Mandelbrot's escape test in
/// the header, its iteration count in the latch):
///   H: ...; br e1, XH, T      T: (arithmetic); br e2, XT, H
/// is structurized as an if inside the loop, with flags for which exit was
/// taken, every iteration. Where T has no side effects and is small, it
/// runs in H, the loop has one exit on e1 | e2, and a block after it goes
/// to XH where e1 held, else to XT: T's work is wasted only on the last
/// iteration of the threads that leave by e1.
static cl::opt<bool> AGXSignedWideMuls(
    "agx-signed-wide-muls", cl::init(true), cl::Hidden,
    cl::desc("A 64-bit product of a sign-extended i32 and a zero-extended "
             "non-negative i32 as the product of two sign extensions"));

/// mul i64 (sext a), (zext b) with b not negative (zext nneg, or known): the
/// zext is b's sign extension, made next to the mul, so that the selector
/// sees two sign extensions (one imadd with .sx sources) and not an unsigned
/// product with a correction of the high word by a's sign (three
/// instructions), which it also does when the zext is in another block (an
/// i64 register).
bool AGXCGP::signedWideMuls(Function &F) {
  if (!AGXSignedWideMuls)
    return false;
  const DataLayout &DL = F.getDataLayout();
  bool Changed = false;
  for (Instruction &I : instructions(F)) {
    auto *Mul = dyn_cast<BinaryOperator>(&I);
    if (!Mul || Mul->getOpcode() != Instruction::Mul ||
        !Mul->getType()->isIntegerTy(64))
      continue;
    for (unsigned K = 0; K < 2; ++K) {
      auto *S = dyn_cast<SExtInst>(Mul->getOperand(K));
      auto *Z = dyn_cast<ZExtInst>(Mul->getOperand(1 - K));
      if (!S || !Z || !S->getSrcTy()->isIntegerTy(32) ||
          !Z->getSrcTy()->isIntegerTy(32))
        continue;
      Value *B = Z->getOperand(0);
      if (!Z->hasNonNeg() && !isKnownNonNegative(B, SimplifyQuery(DL)))
        continue;
      Mul->setOperand(1 - K,
                      new SExtInst(B, Mul->getType(), B->getName() + ".sx",
                                   Mul->getIterator()));
      if (Z->use_empty())
        Z->eraseFromParent();
      Changed = true;
      break;
    }
  }
  return Changed;
}

static cl::opt<bool> AGXSinkMulExtensions(
    "agx-sink-mul-extensions", cl::init(true), cl::Hidden,
    cl::desc("a 64-bit multiply's operand that is a 32-bit value extended "
             "(and shifted) in another block, extended again next to it"));

/// A 64-bit multiply whose operand is a sext / zext of a 32-bit value, or
/// such a value shifted left by a constant, computed in another block (a
/// loop-invariant stride LICM hoisted): the extension (and shift) are made
/// again next to the multiply, so that instruction selection, which sees
/// one block, makes it a 32 x 32 -> 64-bit multiply (and the shift part of
/// the address addition) instead of the four-multiply 64-bit product
/// (index_add's row offsets).
bool AGXCGP::sinkMulExtensions(Function &F) {
  if (!AGXSinkMulExtensions)
    return false;
  using namespace PatternMatch;
  bool Changed = false;
  for (Instruction &I : instructions(F)) {
    if (I.getOpcode() != Instruction::Mul || !I.getType()->isIntegerTy(64))
      continue;
    // The extension (and a shift of it) of a 32-bit value, and its kind.
    auto ExtOf = [](Value *V, const APInt *&C) -> Instruction * {
      using namespace PatternMatch;
      C = nullptr;
      Value *X;
      if (!match(V, m_Shl(m_Value(X), m_APInt(C))))
        X = V;
      auto *E = dyn_cast<CastInst>(X);
      if (!E || !isa<SExtInst, ZExtInst>(E) ||
          !E->getSrcTy()->isIntegerTy(32))
        return nullptr;
      return E;
    };
    // Only a multiply of two extensions of one kind is the 32 x 32 -> 64-bit
    // multiply the cloned extension lets the DAG see.
    const APInt *C0, *C1;
    Instruction *E0 = ExtOf(I.getOperand(0), C0);
    Instruction *E1 = ExtOf(I.getOperand(1), C1);
    if (!E0 || !E1 || E0->getOpcode() != E1->getOpcode())
      continue;
    for (Use &U : I.operands()) {
      auto *Op = dyn_cast<Instruction>(U.get());
      if (!Op || Op->getParent() == I.getParent())
        continue;
      const APInt *C;
      ExtOf(Op, C);
      IRBuilder<> B(&I);
      Instruction *Ext = C ? cast<Instruction>(Op->getOperand(0)) : Op;
      Instruction *NewExt = Ext->clone();
      B.Insert(NewExt);
      Value *New = NewExt;
      if (C) {
        Instruction *NewShl = Op->clone();
        NewShl->setOperand(0, NewExt);
        B.Insert(NewShl);
        New = NewShl;
      }
      U.set(New);
      Changed = true;
    }
  }
  return Changed;
}

static cl::opt<bool> AGXNarrowMaskedIndices(
    "agx-narrow-masked-indices", cl::init(true), cl::Hidden,
    cl::desc("(zext(x) << c) & m with m below 2^32 as zext((x << c) & m)"));

/// An index modulo a power of two that MLIR computes in 64 bits,
/// (zext(x) << c) & m with m below 2^32 (a broadcast operand's (i * 4) %
/// 4096), is zext((x << c) & m): the mask clears every bit the 32-bit
/// shift loses. The access then takes the base and the 32-bit index (no
/// 64-bit shift, and or add, nor the base's copy to registers).
bool AGXCGP::narrowMaskedIndices(Function &F) {
  if (!AGXNarrowMaskedIndices)
    return false;
  using namespace PatternMatch;
  bool Changed = false;
  for (Instruction &I : make_early_inc_range(instructions(F))) {
    Value *X;
    const APInt *C, *M;
    if (!I.getType()->isIntegerTy(64) ||
        !match(&I, m_And(m_Shl(m_ZExt(m_Value(X)), m_APInt(C)), m_APInt(M))) ||
        !X->getType()->isIntegerTy(32) || C->uge(32) || !M->isIntN(32))
      continue;
    IRBuilder<> B(&I);
    Value *N = B.CreateAnd(B.CreateShl(X, C->getZExtValue()),
                           M->trunc(32).getZExtValue());
    Value *Z = B.CreateZExt(N, I.getType());
    Z->takeName(&I);
    I.replaceAllUsesWith(Z);
    RecursivelyDeleteTriviallyDeadInstructions(&I);
    Changed = true;
  }
  return Changed;
}

static cl::opt<bool> AGXRelativeIndexSelects(
    "agx-relative-index-selects", cl::init(true), cl::Hidden,
    cl::desc("A loop's chain of selects of the counter plus constants "
             "(argmax's index) kept relative to the counter"));

/// A loop-carried value p chained through selects of the counter plus
/// constants (an unrolled argmax: p = c0 ? i : p, c1 ? i | 1 : p, ...):
/// every unrolled copy computes its i + k (an or or add each), the selects
/// read them. Kept as d = p - i instead, the selects take the constants k
/// (immediates), d steps by -s once an iteration (s the counter's step),
/// and p = d + i is formed where it is used after the loop (L15-E490).
/// Exact in wrapping integer arithmetic.
bool AGXCGP::relativeIndexSelects(Function &F) {
  if (!AGXRelativeIndexSelects)
    return false;
  DominatorTree DT(F);
  LoopInfo LI(DT);
  if (LI.empty())
    return false;
  OwnScalarEvolution OwnSE(F, DT, LI);
  ScalarEvolution &SE = OwnSE.SE;
  bool Changed = false;
  for (Loop *L : LI.getLoopsInPreorder()) {
    BasicBlock *H = L->getHeader(), *Latch = L->getLoopLatch(),
               *Pre = L->getLoopPreheader(), *Exit = L->getExitBlock();
    if (!L->isInnermost() || !Latch || !Pre || !Exit ||
        Exit->getSinglePredecessor() != Latch ||
        L->getExitingBlock() != Latch)
      continue;
    // the counter: an integer header phi, an affine recurrence with a
    // constant step
    SmallVector<PHINode *, 4> Phis;
    for (PHINode &P : H->phis())
      Phis.push_back(&P);
    for (PHINode *P : Phis) {
      Type *Ty = P->getType();
      if (!Ty->isIntegerTy())
        continue;
      // the chain from the latch value back to p
      SmallVector<SelectInst *, 8> Chain;
      Value *V = P->getIncomingValueForBlock(Latch);
      bool Ok = true;
      while (V != P) {
        auto *S = dyn_cast<SelectInst>(V);
        if (!S || !L->contains(S) || S->getParent() != H) {
          Ok = false;
          break;
        }
        Chain.push_back(S);
        Value *T = S->getTrueValue(), *Fv = S->getFalseValue();
        // the previous link: the operand that is p or a select of the chain
        auto IsLink = [&](Value *X) {
          return X == P || (isa<SelectInst>(X) &&
                            cast<SelectInst>(X)->getParent() == H &&
                            !isa<Constant>(X));
        };
        bool TL = IsLink(T), FL = IsLink(Fv);
        if (TL == FL) {
          Ok = false;
          break;
        }
        V = TL ? T : Fv;
      }
      if (!Ok || Chain.size() < 2)
        continue;
      std::reverse(Chain.begin(), Chain.end());
      // each link's other operand: the counter plus a constant
      PHINode *IV = nullptr;
      const SCEVConstant *Step = nullptr;
      SmallVector<APInt, 8> Ks;
      unsigned NonZero = 0;
      for (PHINode *C : Phis) {
        if (C == P || !C->getType()->isIntegerTy())
          continue;
        auto *AR = dyn_cast<SCEVAddRecExpr>(SE.getSCEV(C));
        if (!AR || AR->getLoop() != L || !AR->isAffine())
          continue;
        auto *St = dyn_cast<SCEVConstant>(AR->getStepRecurrence(SE));
        if (!St)
          continue;
        const SCEV *Base = SE.getTruncateOrZeroExtend(AR, Ty);
        SmallVector<APInt, 8> K;
        unsigned NZ = 0;
        for (SelectInst *S : Chain) {
          Value *A = (S->getTrueValue() == P ||
                      llvm::is_contained(Chain, S->getTrueValue()))
                         ? S->getFalseValue()
                         : S->getTrueValue();
          auto *D = dyn_cast<SCEVConstant>(
              SE.getMinusSCEV(SE.getSCEV(A), Base));
          if (!D) {
            K.clear();
            break;
          }
          K.push_back(D->getAPInt());
          NZ += !D->getAPInt().isZero();
        }
        if (K.size() != Chain.size())
          continue;
        // (a narrower type than the counter's: its step truncated)
        if (Ty->getIntegerBitWidth() > St->getType()->getIntegerBitWidth())
          continue;
        IV = C;
        Step = St;
        Ks = std::move(K);
        NonZero = NZ;
        break;
      }
      // (one subtraction an iteration for the ors / adds it saves)
      if (!IV || NonZero < 2)
        continue;
      // p only in the chain's first link; each link only in the next one,
      // the last in p and after the loop
      if (!P->hasOneUse() || *P->user_begin() != Chain.front())
        continue;
      for (unsigned I = 0; Ok && I + 1 < Chain.size(); ++I)
        Ok = Chain[I]->hasOneUse() && *Chain[I]->user_begin() == Chain[I + 1];
      // its uses after the loop where the exit block dominates them (for a
      // phi, the edge it takes the value on): p = d + i is formed there
      for (Use &U : Chain.back()->uses()) {
        auto *UI = cast<Instruction>(U.getUser());
        if (UI == P)
          continue;
        BasicBlock *At = UI->getParent();
        if (auto *PN = dyn_cast<PHINode>(UI))
          At = PN->getIncomingBlock(U);
        if (L->contains(UI) || !DT.dominates(Exit, At))
          Ok = false;
      }
      if (!Ok)
        continue;
      // d = p - i: its phi, the links of constants, -s at the latch
      auto Cast = [&](IRBuilder<> &B, Value *X) {
        return B.CreateZExtOrTrunc(X, Ty);
      };
      IRBuilder<> PB(Pre->getTerminator());
      Value *Init = PB.CreateSub(P->getIncomingValueForBlock(Pre),
                                 Cast(PB, IV->getIncomingValueForBlock(Pre)),
                                 "rel.init");
      PHINode *D = PHINode::Create(Ty, 2, "rel", H->getFirstNonPHIIt());
      Value *Prev = D;
      for (unsigned I = 0; I < Chain.size(); ++I) {
        SelectInst *S = Chain[I];
        Constant *K = ConstantInt::get(Ty, Ks[I]);
        bool LinkTrue = S->getTrueValue() == P ||
                        (I && S->getTrueValue() == Chain[I - 1]);
        IRBuilder<> B(S);
        Prev = B.CreateSelect(S->getCondition(), LinkTrue ? Prev : K,
                              LinkTrue ? K : Prev, S->getName() + ".rel");
      }
      IRBuilder<> LB(Latch->getTerminator());
      Value *Next = LB.CreateSub(
          Prev, ConstantInt::get(Ty, Step->getAPInt().zextOrTrunc(
                                         Ty->getIntegerBitWidth())),
          "rel.next");
      D->addIncoming(Init, Pre);
      D->addIncoming(Next, Latch);
      // after the loop: the last link's d plus the counter of that
      // iteration, i.e. d - s plus the next counter, the values the latch
      // computes anyway (with the counter itself, strength reduction kept
      // another counter for it)
      SelectInst *Last = Chain.back();
      IRBuilder<> EB(&*Exit->getFirstInsertionPt());
      // (in the counter's type, then truncated: a truncation of the counter
      // made strength reduction keep a narrower counter for it)
      Value *IVNext = IV->getIncomingValueForBlock(Latch);
      // (its value after the loop where SCEV knows it, loop-invariant: an
      // index of the counter there made strength reduction keep one more
      // counter, as it addresses by byte offsets)
      const SCEV *AtExit =
          SE.getSCEVAtScope(SE.getSCEV(IVNext), L->getParentLoop());
      SCEVExpander X(SE, "rel");
      if (SE.isLoopInvariant(AtExit, L) &&
          X.isSafeToExpandAt(AtExit, &*Exit->getFirstInsertionPt()))
        // (inserted before the builder's point, so before what it builds)
        IVNext = X.expandCodeFor(AtExit, IV->getType(),
                                 Exit->getFirstInsertionPt());
      Value *Out =
          IV->getType() == Ty
              ? EB.CreateAdd(Next, IVNext, "rel.out")
              : EB.CreateTrunc(
                    EB.CreateAdd(IVNext, EB.CreateZExt(Next, IV->getType())),
                    Ty, "rel.out");
      // (a phi of it in the exit block, whose one predecessor is the latch:
      // the value itself; a phi elsewhere takes it on an edge the exit
      // dominates)
      SmallVector<PHINode *, 2> ExitPhis;
      SmallVector<Use *, 4> Outs;
      for (Use &U : Last->uses()) {
        if (U.getUser() == P)
          continue;
        auto *EP = dyn_cast<PHINode>(U.getUser());
        if (EP && EP->getParent() == Exit)
          ExitPhis.push_back(EP);
        else
          Outs.push_back(&U);
      }
      for (Use *U : Outs)
        U->set(Out);
      for (PHINode *EP : ExitPhis) {
        EP->replaceAllUsesWith(Out);
        EP->eraseFromParent();
      }
      // p, its chain and the counter-plus-constant values left dead
      P->replaceAllUsesWith(PoisonValue::get(Ty));
      P->eraseFromParent();
      for (SelectInst *S : llvm::reverse(Chain)) {
        S->replaceAllUsesWith(PoisonValue::get(Ty));
        S->eraseFromParent();
      }
      Changed = true;
    }
  }
  return Changed;
}

static cl::opt<bool> AGXRebaseLoopIndices(
    "agx-rebase-loop-indices", cl::init(true), cl::Hidden,
    cl::desc("A loop's device access at B[zext(X + Y)], X invariant, as (B + "
             "zext(X))[zext(Y)] where another access's index is Y"));

/// In a loop, an access at B[zext(x + y)] (x invariant, x + y not wrapping)
/// beside one at C[y'] whose index is y as well (a convolution's x[i + k]
/// and w[k], k the counter): loop strength reduction keeps a counter for
/// each index, an add each an iteration. As (B + zext(x))[zext(y)], both
/// accesses take one index register (and the loop's counter is that one),
/// for an invariant base computed once (L15-E398).
bool AGXCGP::rebaseLoopIndices(Function &F) {
  if (!AGXRebaseLoopIndices)
    return false;
  DominatorTree DT(F);
  LoopInfo LI(DT);
  if (LI.empty())
    return false;
  OwnScalarEvolution OwnSE(F, DT, LI);
  ScalarEvolution &SE = OwnSE.SE;
  using namespace PatternMatch;
  bool Changed = false;
  for (Loop *L : LI.getLoopsInPreorder()) {
    BasicBlock *Pre = L->getLoopPreheader();
    if (!L->isInnermost() || !Pre)
      continue;
    // the accesses' 64-bit index SCEVs (each address once: two accesses at
    // one gep, rewritten for the first, leave none for the second)
    SmallVector<std::pair<GetElementPtrInst *, const SCEV *>, 8> Accesses;
    SmallPtrSet<GetElementPtrInst *, 8> Seen;
    for (BasicBlock *BB : L->blocks())
      for (Instruction &I : *BB) {
        Value *Ptr = getLoadStorePointerOperand(&I);
        auto *G = dyn_cast_or_null<GetElementPtrInst>(Ptr);
        if (!G || !Seen.insert(G).second ||
            G->getAddressSpace() != AGX::DEVICE_ADDRESS ||
            G->getNumIndices() != 1 || !L->isLoopInvariant(G->getPointerOperand()) ||
            !G->getOperand(1)->getType()->isIntegerTy(64))
          continue;
        Accesses.push_back({G, SE.getSCEV(G->getOperand(1))});
      }
    for (auto &Acc : Accesses) {
      GetElementPtrInst *G = Acc.first;
      Value *X, *Y;
      if (!match(G->getOperand(1), m_ZExt(m_Add(m_Value(X), m_Value(Y)))))
        continue;
      if (!L->isLoopInvariant(X))
        std::swap(X, Y);
      // (a constant x is E250's immediate index from one shared base)
      if (!L->isLoopInvariant(X) || L->isLoopInvariant(Y) ||
          !X->getType()->isIntegerTy(32) || isa<Constant>(X))
        continue;
      if (auto *XI = dyn_cast<Instruction>(X);
          XI && !DT.dominates(XI, Pre->getTerminator()))
        continue;
      if (!isa<Instruction>(G->getOperand(1)) ||
          !cast<Instruction>(G->getOperand(1))->hasOneUse())
        continue;
      // another access indexed by zext(y)
      const SCEV *SY = SE.getZeroExtendExpr(SE.getSCEV(Y),
                                            Type::getInt64Ty(F.getContext()));
      GetElementPtrInst *Self = G;
      if (none_of(Accesses,
                  [&](auto &A) { return A.first != Self && A.second == SY; }))
        continue;
      // x + y does not wrap
      std::optional<APInt> BX = AGX::scevUpperBound(SE.getSCEV(X), SE, F);
      std::optional<APInt> BY = AGX::scevUpperBound(SE.getSCEV(Y), SE, F);
      if (!BX || !BY || !(*BX + *BY).ult(APInt(128, 1).shl(32)))
        continue;
      IRBuilder<> PB(Pre->getTerminator());
      Value *Base = PB.CreateGEP(G->getSourceElementType(),
                                 G->getPointerOperand(),
                                 PB.CreateZExt(X, PB.getInt64Ty()), "rebased");
      IRBuilder<> B(G);
      auto *Idx = cast<Instruction>(G->getOperand(1));
      Value *NG = B.CreateGEP(G->getSourceElementType(), Base,
                              B.CreateZExt(Y, B.getInt64Ty()));
      G->replaceAllUsesWith(NG);
      G->eraseFromParent();
      RecursivelyDeleteTriviallyDeadInstructions(Idx);
      Changed = true;
    }
  }
  return Changed;
}

static cl::opt<bool> AGXExactDyadicI16(
    "agx-exact-dyadic-i16", cl::init(true), cl::Hidden,
    cl::desc("Build exact dyadic sums in 16 bits where they fit"));

static cl::opt<bool> AGXExactDyadicFloatRoots(
    "agx-exact-dyadic-float-roots", cl::init(true), cl::Hidden,
    cl::desc("Exact dyadic sums whose value stays a float: in integers, "
             "converted once"));

static cl::opt<bool> AGXExactDyadicSums(
    "agx-exact-dyadic-sums", cl::init(true), cl::Hidden,
    cl::desc("Float sums of converted small integers times dyadic constants "
             "that are exact, converted back to integers, in integers"));

namespace {
/// A float value that is exactly N 2^E, N an integer in [Lo, Hi] (a zero
/// has no exponent of its own: Zero).
struct Dyadic {
  int E = 0;
  int64_t Lo = 0, Hi = 0;
  bool Zero = false;
};

/// Float arithmetic on small integers (converted bytes, say) and dyadic
/// constants whose every result is exact: |N| < 2^24 at a common exponent
/// E >= -126 (no rounding, no denormal to flush), so the float operations
/// compute N 2^E exactly whatever the rounding (L15-E401).
struct DyadicSums {
  const DataLayout &DL;
  DenseMap<Value *, std::optional<Dyadic>> Memo;
  SmallPtrSet<Instruction *, 16> Tree;
  /// The integer type the N are built in (i16 where every scaled value
  /// fits: 16-bit halves of registers).
  IntegerType *Ty = nullptr;
  explicit DyadicSums(const DataLayout &DL) : DL(DL) {}

  static bool fits(int64_t Lo, int64_t Hi, int E) {
    return Lo > -(int64_t(1) << 24) && Hi < (int64_t(1) << 24) && E >= -126 &&
           E <= 100;
  }

  std::optional<Dyadic> get(Value *V, unsigned Depth = 0) {
    if (auto It = Memo.find(V); It != Memo.end())
      return It->second;
    std::optional<Dyadic> R = compute(V, Depth);
    Memo[V] = R;
    if (R)
      if (auto *I = dyn_cast<Instruction>(V))
        Tree.insert(I);
    return R;
  }

  std::optional<Dyadic> compute(Value *V, unsigned Depth) {
    using namespace PatternMatch;
    if (Depth > 32 || !V->getType()->isFloatTy())
      return std::nullopt;
    if (auto *C = dyn_cast<ConstantFP>(V)) {
      const APFloat &F = C->getValueAPF();
      if (!F.isFinite())
        return std::nullopt;
      if (F.isZero()) {
        Dyadic D;
        D.Zero = true;
        return D;
      }
      int Exp = ilogb(F);
      // m 2^(Exp - 23), m the 24-bit significand, then made odd
      APFloat M = scalbn(F, 23 - Exp, APFloat::rmNearestTiesToEven);
      bool Exact;
      APSInt I(64, /*isUnsigned=*/false);
      M.convertToInteger(I, APFloat::rmTowardZero, &Exact);
      if (!Exact)
        return std::nullopt;
      int64_t N = I.getExtValue();
      int E = Exp - 23;
      while (N % 2 == 0) {
        N /= 2;
        ++E;
      }
      if (!fits(N, N, E))
        return std::nullopt;
      return Dyadic{E, N, N, false};
    }
    auto *I = dyn_cast<Instruction>(V);
    if (!I)
      return std::nullopt;
    if (isa<UIToFPInst, SIToFPInst>(I)) {
      Value *X = I->getOperand(0);
      if (!X->getType()->isIntegerTy() ||
          X->getType()->getIntegerBitWidth() > 32)
        return std::nullopt;
      ConstantRange CR = computeConstantRangeIncludingKnownBits(
          X, isa<SIToFPInst>(I), SimplifyQuery(DL));
      int64_t Lo, Hi;
      if (isa<UIToFPInst>(I)) {
        Lo = 0;
        Hi = CR.getUnsignedMax().getZExtValue();
      } else {
        Lo = CR.getSignedMin().getSExtValue();
        Hi = CR.getSignedMax().getSExtValue();
      }
      if (!fits(Lo, Hi, 0))
        return std::nullopt;
      return Dyadic{0, Lo, Hi, false};
    }
    auto Mul = [&](const Dyadic &A, const Dyadic &B) -> std::optional<Dyadic> {
      if (A.Zero || B.Zero) {
        Dyadic D;
        D.Zero = true;
        return D;
      }
      int64_t P[] = {A.Lo * B.Lo, A.Lo * B.Hi, A.Hi * B.Lo, A.Hi * B.Hi};
      Dyadic D{A.E + B.E, *std::min_element(P, P + 4),
               *std::max_element(P, P + 4), false};
      if (!fits(D.Lo, D.Hi, D.E))
        return std::nullopt;
      return D;
    };
    auto Add = [&](const Dyadic &A, const Dyadic &B,
                   bool Sub) -> std::optional<Dyadic> {
      if (B.Zero)
        return A;
      Dyadic Bn = B;
      if (Sub)
        Bn = Dyadic{B.E, -B.Hi, -B.Lo, false};
      if (A.Zero)
        return Bn;
      int E = std::min(A.E, Bn.E);
      if (A.E - E > 24 || Bn.E - E > 24)
        return std::nullopt;
      int64_t SA = int64_t(1) << (A.E - E), SB = int64_t(1) << (Bn.E - E);
      // (each operand scaled to E fits the i32 it is built in)
      auto Small = [](int64_t V) { return V > -(int64_t(1) << 30) && V < (int64_t(1) << 30); };
      if (!Small(A.Lo * SA) || !Small(A.Hi * SA) || !Small(Bn.Lo * SB) ||
          !Small(Bn.Hi * SB))
        return std::nullopt;
      Dyadic D{E, A.Lo * SA + Bn.Lo * SB, A.Hi * SA + Bn.Hi * SB, false};
      if (!fits(D.Lo, D.Hi, D.E))
        return std::nullopt;
      return D;
    };
    Value *X, *Y, *Z;
    if (match(I, m_FMul(m_Value(X), m_Value(Y)))) {
      auto A = get(X, Depth + 1), B = get(Y, Depth + 1);
      return A && B ? Mul(*A, *B) : std::nullopt;
    }
    if (match(I, m_FAdd(m_Value(X), m_Value(Y))) ||
        match(I, m_FSub(m_Value(X), m_Value(Y)))) {
      auto A = get(X, Depth + 1), B = get(Y, Depth + 1);
      return A && B ? Add(*A, *B, I->getOpcode() == Instruction::FSub)
                    : std::nullopt;
    }
    if (match(I, m_Intrinsic<Intrinsic::fma>(m_Value(X), m_Value(Y), m_Value(Z))) ||
        match(I, m_Intrinsic<Intrinsic::fmuladd>(m_Value(X), m_Value(Y),
                                                 m_Value(Z)))) {
      auto A = get(X, Depth + 1), B = get(Y, Depth + 1), C = get(Z, Depth + 1);
      if (!A || !B || !C)
        return std::nullopt;
      auto P = Mul(*A, *B);
      return P ? Add(*P, *C, false) : std::nullopt;
    }
    return std::nullopt;
  }

  /// N of V at exponent E (E at most V's own), as an i32.
  Value *build(IRBuilder<> &B, Value *V, int E) {
    using namespace PatternMatch;
    Dyadic D = *Memo.lookup(V);
    if (D.Zero)
      return ConstantInt::get(Ty, 0);
    auto Scaled = [&](Value *N, int From) {
      return From == E ? N : B.CreateShl(N, From - E);
    };
    if (auto *C = dyn_cast<ConstantFP>(V))
      return Scaled(ConstantInt::get(Ty, D.Lo, /*IsSigned=*/true), D.E);
    auto *I = cast<Instruction>(V);
    if (isa<UIToFPInst, SIToFPInst>(I)) {
      Value *X = I->getOperand(0);
      Value *N = isa<UIToFPInst>(I) ? B.CreateZExtOrTrunc(X, Ty)
                                    : B.CreateSExtOrTrunc(X, Ty);
      return Scaled(N, 0);
    }
    Value *X, *Y, *Z;
    auto Prod = [&](Value *A, Value *Bv) -> std::pair<Value *, int> {
      Dyadic DA = *Memo.lookup(A), DB = *Memo.lookup(Bv);
      if (DA.Zero || DB.Zero)
        return {ConstantInt::get(Ty, 0), E};
      return {B.CreateMul(build(B, A, DA.E), build(B, Bv, DB.E)), DA.E + DB.E};
    };
    if (match(I, m_FMul(m_Value(X), m_Value(Y)))) {
      auto [N, PE] = Prod(X, Y);
      return Scaled(N, PE);
    }
    if (match(I, m_FAdd(m_Value(X), m_Value(Y))) ||
        match(I, m_FSub(m_Value(X), m_Value(Y)))) {
      Value *NX = build(B, X, E), *NY = build(B, Y, E);
      return I->getOpcode() == Instruction::FSub ? B.CreateSub(NX, NY)
                                                 : B.CreateAdd(NX, NY);
    }
    if (match(I, m_Intrinsic<Intrinsic::fma>(m_Value(X), m_Value(Y), m_Value(Z))) ||
        match(I, m_Intrinsic<Intrinsic::fmuladd>(m_Value(X), m_Value(Y),
                                                 m_Value(Z)))) {
      auto [N, PE] = Prod(X, Y);
      return B.CreateAdd(Scaled(N, PE), build(B, Z, E));
    }
    llvm_unreachable("not a dyadic value");
  }
};
} // namespace

/// The integer type of DS's trees under a root of exponent E whose result
/// needs Need: i16 where every value scaled to the root's exponent (its own
/// for a product's operands, which are not scaled) and the result fit 15
/// bits.
static void setDyadicType(DyadicSums &DS, int64_t Need, int E,
                          LLVMContext &Ctx) {
  for (auto &[Val, MD] : DS.Memo)
    if (MD && !MD->Zero) {
      int Shift = std::max(0, MD->E - E);
      int64_t M = std::max(std::abs(MD->Lo), std::abs(MD->Hi));
      Need = Shift > 16 ? INT64_MAX : std::max(Need, M << Shift);
    }
  // (the leaves among them: a wider integer whose range fits truncates
  // exactly)
  bool Narrow = AGXExactDyadicI16 && Need < (int64_t(1) << 15);
  DS.Ty = Narrow ? Type::getInt16Ty(Ctx) : Type::getInt32Ty(Ctx);
}

/// fptosi / fptoui (saturating or not) of an exact dyadic sum (DyadicSums):
/// the truncation of N 2^E, in integers, where nothing else uses the float
/// values (a 3 x 3 blur of bytes with weights 1/16, 1/8, 1/4, rounded by
/// + 0.5: (sum of w p + 8) >> 4).
bool AGXCGP::exactDyadicSums(Function &F) {
  if (!AGXExactDyadicSums)
    return false;
  SmallVector<Instruction *, 8> Convs;
  for (Instruction &I : instructions(F)) {
    auto *II = dyn_cast<IntrinsicInst>(&I);
    if (isa<FPToSIInst, FPToUIInst>(I) ||
        (II && (II->getIntrinsicID() == Intrinsic::fptosi_sat ||
                II->getIntrinsicID() == Intrinsic::fptoui_sat)))
      if (I.getOperand(0)->getType()->isFloatTy() &&
          I.getType()->isIntegerTy() && I.getType()->getIntegerBitWidth() <= 32)
        Convs.push_back(&I);
  }
  bool Changed = false;
  for (Instruction *Conv : Convs) {
    DyadicSums DS(F.getDataLayout());
    Value *V = Conv->getOperand(0);
    std::optional<Dyadic> D = DS.get(V);
    if (!D || D->Zero || !isa<Instruction>(V))
      continue;
    // (only these conversions use the tree's values: it is replaced)
    if (!all_of(DS.Tree, [&](Instruction *T) {
          return all_of(T->users(), [&](User *U) {
            auto *UI = cast<Instruction>(U);
            return UI == Conv || DS.Tree.contains(UI);
          });
        }))
      continue;
    // the truncation of N 2^E toward zero; a saturating one in range
    unsigned W = Conv->getType()->getIntegerBitWidth();
    bool Signed = isa<FPToSIInst>(Conv) ||
                  (isa<IntrinsicInst>(Conv) &&
                   cast<IntrinsicInst>(Conv)->getIntrinsicID() ==
                       Intrinsic::fptosi_sat);
    bool Sat = isa<IntrinsicInst>(Conv);
    if (D->E < 0 && D->Lo < 0)
      continue; // (mixed or negative: not a plain shift)
    if (D->E > 0 && (D->Hi >= (int64_t(1) << (31 - D->E))))
      continue;
    int64_t TLo = D->E >= 0 ? D->Lo << D->E : D->Lo >> -D->E;
    int64_t THi = D->E >= 0 ? D->Hi << D->E : D->Hi >> -D->E;
    if (Sat) {
      int64_t Min = Signed ? -(int64_t(1) << (W - 1)) : 0;
      int64_t Max = Signed ? (int64_t(1) << (W - 1)) - 1
                           : (int64_t(1) << W) - 1;
      if (TLo < Min || THi > Max)
        continue;
    }
    setDyadicType(DS, std::max(std::abs(TLo), std::abs(THi)), D->E,
                  F.getContext());
    IRBuilder<> B(Conv);
    Value *N = DS.build(B, V, D->E);
    Value *R = D->E >= 0 ? B.CreateShl(N, D->E) : B.CreateLShr(N, -D->E);
    R = TLo < 0 ? B.CreateSExtOrTrunc(R, Conv->getType())
                : B.CreateZExtOrTrunc(R, Conv->getType());
    Conv->replaceAllUsesWith(R);
    Conv->eraseFromParent();
    RecursivelyDeleteTriviallyDeadInstructions(V);
    Changed = true;
  }
  // An exact tree whose value stays a float (a box filter's sum of bytes,
  // then scaled by 1/9): N in integers, one conversion, times 2^E (exact:
  // |N| < 2^24, 2^-126 <= 2^E). Of non-negative values only (no fsub, every
  // node at least 0): the float tree's zeros are +0, as the conversion's;
  // with two converted leaves or more (L15-E407).
  if (!AGXExactDyadicFloatRoots)
    return Changed;
  SmallVector<Instruction *, 16> Cands;
  for (Instruction &I : instructions(F))
    if (I.getType()->isFloatTy() &&
        (I.getOpcode() == Instruction::FAdd ||
         I.getOpcode() == Instruction::FMul ||
         match(&I, PatternMatch::m_Intrinsic<Intrinsic::fma>()) ||
         match(&I, PatternMatch::m_Intrinsic<Intrinsic::fmuladd>())))
      Cands.push_back(&I);
  SmallVector<WeakTrackingVH, 16> Work(Cands.begin(), Cands.end());
  for (WeakTrackingVH &WV : Work) {
    auto *Root = dyn_cast_or_null<Instruction>(WV);
    if (!Root)
      continue;
    DyadicSums DS(F.getDataLayout());
    std::optional<Dyadic> D = DS.get(Root);
    if (!D || D->Zero || D->Lo < 0)
      continue;
    // a root: some user is not part of an exact tree
    bool IsRoot = any_of(Root->users(), [&](User *U) {
      DyadicSums UD(F.getDataLayout());
      return !UD.get(U);
    });
    if (!IsRoot)
      continue;
    unsigned Leaves = 0;
    bool NonNeg = true;
    for (Instruction *T : DS.Tree) {
      if (isa<UIToFPInst, SIToFPInst>(T))
        ++Leaves;
      if (T->getOpcode() == Instruction::FSub)
        NonNeg = false;
      std::optional<Dyadic> TD = DS.Memo.lookup(T);
      if (!TD || (!TD->Zero && TD->Lo < 0))
        NonNeg = false;
    }
    for (auto &[Val, MD] : DS.Memo)
      if (isa<ConstantFP>(Val) && MD && !MD->Zero && MD->Lo < 0)
        NonNeg = false;
    if (!NonNeg || Leaves < 2 ||
        !all_of(DS.Tree, [&](Instruction *T) {
          return T == Root || all_of(T->users(), [&](User *U) {
                   return DS.Tree.contains(cast<Instruction>(U));
                 });
        }))
      continue;
    setDyadicType(DS, D->Hi, D->E, F.getContext());
    IRBuilder<> B(Root->getNextNode());
    Value *N = DS.build(B, Root, D->E);
    Value *R = B.CreateUIToFP(N, Root->getType());
    if (D->E)
      R = B.CreateFMul(R, ConstantFP::get(Root->getType(),
                                          std::ldexp(1.0, D->E)));
    // (N and R are built from the leaves, not from the root)
    Root->replaceAllUsesWith(R);
    RecursivelyDeleteTriviallyDeadInstructions(Root);
    Changed = true;
  }
  return Changed;
}

static cl::opt<bool> AGXNarrowBoundedSubMinMax(
    "agx-narrow-bounded-sub-minmax", cl::init(true), cl::Hidden,
    cl::desc("Also subtractions that cannot borrow and umin / umax in "
             "agx-narrow-bounded-i64's trees"));

static cl::opt<bool> AGXNarrowBoundedI64(
    "agx-narrow-bounded-i64", cl::init(true), cl::Hidden,
    cl::desc("64-bit arithmetic of zero-extended 32-bit values that stays "
             "below 2^32 (positions' known bounds) computed in 32 bits"));

/// MLIR's index arithmetic of positions is 64-bit: zext(by) << 16 +
/// ((zext(sg) << 14) & m) | ... Where every node of such a tree (zext of
/// i32 leaves, constants; shl / add / or / and / mul / lshr) is below 2^32
/// (AGX::scevUpperBound: the positions' bounds, E391's upper_bounds among
/// them), it is the zero extension of the same tree in i32: no 64-bit
/// shifts, masks and adds (L15-E405). AGXNarrowInductions runs it again
/// once the counters are narrowed (L15-E426). (Not as range attributes on the
/// positions, which the DAG's address folds then use: E391.)
static cl::opt<bool> AGXNarrowBoundedScaledIndices(
    "agx-narrow-bounded-scaled-indices", cl::init(true), cl::Hidden,
    cl::desc("narrowBoundedI64 also for an address's zext(x) << s or * c"));

bool AGX::narrowBoundedI64(Function &F) {
  if (!AGXNarrowBoundedI64)
    return false;
  DominatorTree DT(F);
  LoopInfo LI(DT);
  OwnScalarEvolution OwnSE(F, DT, LI);
  ScalarEvolution &SE = OwnSE.SE;
  Type *I64 = Type::getInt64Ty(F.getContext());
  Type *I32 = Type::getInt32Ty(F.getContext());
  // an upper bound on each node: constants, zext leaves by scalar evolution
  // (the positions' bounds), and the operations' own (and: the smaller
  // operand's; or: the sum's)
  DenseMap<Value *, std::optional<APInt>> BoundOf;
  std::function<std::optional<APInt>(Value *, unsigned)> Bound =
      [&](Value *V, unsigned Depth) -> std::optional<APInt> {
    if (V->getType() != I64 || Depth > 12)
      return std::nullopt;
    if (auto It = BoundOf.find(V); It != BoundOf.end())
      return It->second;
    std::optional<APInt> R;
    APInt Top = APInt(128, 1).shl(32);
    if (auto *C = dyn_cast<ConstantInt>(V)) {
      if (C->getValue().isIntN(32))
        R = C->getValue().zext(128);
    } else if (auto *Z = dyn_cast<ZExtInst>(V)) {
      if (Z->getSrcTy()->isIntegerTy(32)) {
        std::optional<APInt> B =
            AGX::scevUpperBound(SE.getSCEV(Z->getOperand(0)), SE, F);
        R = B && B->ult(Top) ? *B : Top - 1;
      }
    } else if (auto *BO = dyn_cast<BinaryOperator>(V)) {
      std::optional<APInt> A = Bound(BO->getOperand(0), Depth + 1);
      std::optional<APInt> C = Bound(BO->getOperand(1), Depth + 1);
      auto *CI = dyn_cast<ConstantInt>(BO->getOperand(1));
      if (A && C) {
        switch (BO->getOpcode()) {
        case Instruction::Add:
        case Instruction::Or:
          R = *A + *C;
          break;
        case Instruction::And:
          R = A->ult(*C) ? *A : *C;
          break;
        case Instruction::Mul:
          R = *A * *C;
          break;
        case Instruction::Shl:
          if (CI && CI->getZExtValue() < 32)
            R = A->shl(CI->getZExtValue());
          break;
        case Instruction::LShr:
          if (CI && CI->getZExtValue() < 32)
            R = A->lshr(CI->getZExtValue());
          break;
        case Instruction::Sub:
          // (no borrow: a's least value at least b's bound; L15-E435)
          if (AGXNarrowBoundedSubMinMax &&
              SE.getUnsignedRangeMin(SE.getSCEV(BO->getOperand(0)))
                  .zext(128)
                  .uge(*C))
            R = *A;
          break;
        default:
          break;
        }
      }
      if (R && !R->ult(Top))
        R.reset();
    } else if (auto *II = dyn_cast<IntrinsicInst>(V);
               II && AGXNarrowBoundedSubMinMax &&
               (II->getIntrinsicID() == Intrinsic::umin ||
                II->getIntrinsicID() == Intrinsic::umax)) {
      std::optional<APInt> A = Bound(II->getArgOperand(0), Depth + 1);
      std::optional<APInt> C = Bound(II->getArgOperand(1), Depth + 1);
      if (A && C)
        R = (II->getIntrinsicID() == Intrinsic::umin) == A->ult(*C) ? *A : *C;
    }
    BoundOf[V] = R;
    return R;
  };
  auto Narrowable = [&](Value *V, unsigned) { return Bound(V, 0).has_value(); };
  DenseMap<Value *, Value *> Built;
  std::function<Value *(Value *, IRBuilder<> &)> Build = [&](Value *V,
                                                             IRBuilder<> &B) {
    if (Value *N = Built.lookup(V))
      return N;
    Value *N;
    if (auto *C = dyn_cast<ConstantInt>(V))
      N = ConstantInt::get(I32, C->getZExtValue());
    else if (auto *Z = dyn_cast<ZExtInst>(V))
      N = Z->getOperand(0);
    else if (auto *II = dyn_cast<IntrinsicInst>(V)) {
      IRBuilder<> IB(II);
      Value *A = Build(II->getArgOperand(0), IB),
            *C = Build(II->getArgOperand(1), IB);
      // (umin(a, c) of an a never above the constant c is a: a trip
      // umin(n - lane, n))
      auto *CC = dyn_cast<ConstantInt>(II->getArgOperand(1));
      std::optional<APInt> BA = Bound(II->getArgOperand(0), 0);
      if (II->getIntrinsicID() == Intrinsic::umin && CC && BA &&
          BA->ule(CC->getValue().zext(128)))
        N = A;
      else
        N = IB.CreateBinaryIntrinsic(II->getIntrinsicID(), A, C, nullptr,
                                     II->getName() + ".n32");
    } else {
      auto *BO = cast<BinaryOperator>(V);
      IRBuilder<> IB(BO);
      Value *A = Build(BO->getOperand(0), IB), *C = Build(BO->getOperand(1), IB);
      // (no wrap: every node is below 2^32)
      auto *NB = BinaryOperator::Create(BO->getOpcode(), A, C,
                                        BO->getName() + ".n32", BO->getIterator());
      if (isa<OverflowingBinaryOperator>(NB))
        NB->setHasNoUnsignedWrap(true);
      if (auto *PD = dyn_cast<PossiblyDisjointInst>(NB))
        PD->setIsDisjoint(cast<PossiblyDisjointInst>(BO)->isDisjoint());
      N = NB;
    }
    Built[V] = N;
    return N;
  };
  SmallVector<Instruction *, 16> Roots;
  for (Instruction &I : instructions(F)) {
    Instruction *BO = &I;
    if ((!isa<BinaryOperator>(BO) && !isa<IntrinsicInst>(BO)) ||
        BO->getType() != I64 || !Narrowable(BO, 0))
      continue;
    // a root: some user is not narrowable itself; not an address's index,
    // a GEP's or an integer address's (b + x, the PTX front end's): the DAG
    // folds zext(x) << s into the access's scaled index
    auto AddressUse = [](User *U) {
      if (isa<GetElementPtrInst, IntToPtrInst>(U))
        return true;
      auto *A = dyn_cast<BinaryOperator>(U);
      return A && (A->getOpcode() == Instruction::Add ||
                   A->getOpcode() == Instruction::Or ||
                   A->getOpcode() == Instruction::Sub);
    };
    // (but a scaled index, zext(x) << s or * c, s past the access's own
    // scale, is zext(x << s) << scale only narrowed: one 32-bit shift for
    // the 64-bit shift's two halves and add, L15-E866)
    auto ScaledPast = [&]() {
      auto *CI = dyn_cast<ConstantInt>(BO->getOperand(1));
      if (!AGXNarrowBoundedScaledIndices || !CI ||
          !isa<ZExtInst>(BO->getOperand(0)))
        return false;
      uint64_t Sh;
      if (BO->getOpcode() == Instruction::Shl)
        Sh = CI->getZExtValue();
      else if (BO->getOpcode() == Instruction::Mul &&
               CI->getValue().isPowerOf2())
        Sh = CI->getValue().logBase2();
      else
        return false;
      // every user a gep whose scale takes the shift past iadd's lsl 4
      return all_of(BO->users(), [&](User *U) {
        auto *G = dyn_cast<GetElementPtrInst>(U);
        if (!G || G->getNumIndices() != 1 || G->getOperand(1) != BO)
          return false;
        uint64_t Size =
            F.getDataLayout().getTypeAllocSize(G->getSourceElementType());
        return isPowerOf2_64(Size) && Sh + Log2_64(Size) > 4;
      });
    };
    bool ScaledIndex = ScaledPast();
    if (any_of(BO->users(), [&](User *U) { return !Narrowable(U, 0); }) &&
        (ScaledIndex || none_of(BO->users(), AddressUse)))
      Roots.push_back(BO);
  }
  bool Changed = false;
  for (Instruction *R : Roots) {
    IRBuilder<> B(R);
    Value *N = Build(R, B);
    IRBuilder<> ZB(R->getNextNode());
    Value *Z = ZB.CreateZExt(N, I64, R->getName() + ".z");
    if (auto *ZI = dyn_cast<ZExtInst>(Z))
      ZI->setNonNeg(false);
    R->replaceUsesWithIf(Z, [&](Use &U) {
      return !Narrowable(U.getUser(), 0) || U.getUser() == Z;
    });
    Changed = true;
  }
  return Changed;
}

static cl::opt<bool> AGXNarrowSignedCompares(
    "agx-narrow-signed-compares", cl::init(true), cl::Hidden,
    cl::desc("A 64-bit compare of values within 32 signed bits as the "
             "compare of their 32-bit truncations"));

/// An i64 compare of two values in [-2^31, 2^31) is the same compare of
/// their truncations to i32: on that range x -> x mod 2^32 keeps equality,
/// the signed order, and the unsigned one (both put [0, 2^31) first, then
/// the negatives in their order). A value is in range if it is a sext of an
/// i32, a constant in range, an and / or / xor of such values (bitwise
/// operations of sign extensions are sign extensions), or a value whose
/// signed range (known bits, the special registers' bounds, dominating
/// conditions) is. MLIR's 64-bit bounds checks of a padded stencil's indices,
/// x + d - 1 in [0, W) for x a bounded position, which InstCombine makes
/// (x' | y') <u W: 32-bit compares, and the DAG narrows the truncated
/// arithmetic (L15-E427).
bool AGXCGP::narrowSignedCompares(Function &F) {
  if (!AGXNarrowSignedCompares)
    return false;
  SmallVector<ICmpInst *, 8> Cmps;
  for (Instruction &I : instructions(F))
    if (auto *C = dyn_cast<ICmpInst>(&I))
      if (C->getOperand(0)->getType()->isIntegerTy(64) &&
          !(isa<Constant>(C->getOperand(0)) && isa<Constant>(C->getOperand(1))))
        Cmps.push_back(C);
  if (Cmps.empty())
    return false;
  AnalysisRanges Ranges(F, /*ForAnalysis=*/true);
  DominatorTree DT(F);
  DomConditionCache DC;
  for (BasicBlock &BB : F)
    if (auto *Br = dyn_cast<CondBrInst>(BB.getTerminator()))
      DC.registerBranch(Br);
  const DataLayout &DL = F.getDataLayout();
  ConstantRange S32(APInt::getSignedMinValue(32).sext(64),
                    APInt::getSignedMinValue(32).sext(64).abs());
  std::function<bool(Value *, Instruction *, unsigned)> Fits =
      [&](Value *V, Instruction *At, unsigned Depth) -> bool {
    if (auto *C = dyn_cast<ConstantInt>(V))
      return C->getValue().isSignedIntN(32);
    if (auto *E = dyn_cast<SExtInst>(V))
      return E->getSrcTy()->getScalarSizeInBits() <= 32;
    if (auto *B = dyn_cast<BinaryOperator>(V);
        B && Depth < 8 &&
        (B->getOpcode() == Instruction::And || B->getOpcode() == Instruction::Or ||
         B->getOpcode() == Instruction::Xor) &&
        Fits(B->getOperand(0), At, Depth + 1) &&
        Fits(B->getOperand(1), At, Depth + 1))
      return true;
    SimplifyQuery Q(DL, /*TLI=*/nullptr, &DT, /*AC=*/nullptr, At,
                    /*UseInstrInfo=*/true, /*CanUseUndef=*/true, &DC);
    // (ranges through additions, subtractions, multiplications and casts,
    // which known bits alone lose: x - 1 for x in [0, 1024))
    std::function<ConstantRange(Value *, unsigned)> Range =
        [&](Value *X, unsigned D) -> ConstantRange {
      unsigned W = X->getType()->getScalarSizeInBits();
      ConstantRange KB =
          computeConstantRangeIncludingKnownBits(X, /*ForSigned=*/true, Q);
      if (D > 8)
        return KB;
      ConstantRange R = ConstantRange::getFull(W);
      if (auto *Z = dyn_cast<ZExtInst>(X))
        R = Range(Z->getOperand(0), D + 1).zeroExtend(W);
      else if (auto *E = dyn_cast<SExtInst>(X))
        R = Range(E->getOperand(0), D + 1).signExtend(W);
      else if (auto *O = dyn_cast<BinaryOperator>(X)) {
        ConstantRange A = Range(O->getOperand(0), D + 1);
        ConstantRange C = Range(O->getOperand(1), D + 1);
        switch (O->getOpcode()) {
        case Instruction::Add:
          R = A.add(C);
          break;
        case Instruction::Sub:
          R = A.sub(C);
          break;
        case Instruction::Mul:
          R = A.multiply(C);
          break;
        case Instruction::Shl:
          R = A.shl(C);
          break;
        default:
          break;
        }
      }
      return R.intersectWith(KB, ConstantRange::Signed);
    };
    return S32.contains(Range(V, Depth));
  };
  bool Changed = false;
  for (ICmpInst *C : Cmps) {
    if (!Fits(C->getOperand(0), C, 0) || !Fits(C->getOperand(1), C, 0))
      continue;
    IRBuilder<> B(C);
    Type *I32 = B.getInt32Ty();
    Value *N = B.CreateICmp(C->getPredicate(),
                            B.CreateTrunc(C->getOperand(0), I32),
                            B.CreateTrunc(C->getOperand(1), I32), C->getName());
    C->replaceAllUsesWith(N);
    C->eraseFromParent();
    Changed = true;
  }
  return Changed;
}

static cl::opt<bool> AGXNarrowTruncatedOps(
    "agx-narrow-truncated-ops", cl::init(true), cl::Hidden,
    cl::desc("A 64-bit add, sub, mul, and, or, xor or shl whose every user "
             "truncates it to 32 bits as the 32-bit operation"));

/// Rebuilds a 64-bit operation whose users all truncate it to i32 (as
/// narrowSignedCompares leaves them, the compares in other blocks than the
/// operations: instruction selection sees no trunc of them) as the 32-bit
/// operation of its operands' low words, which are exact modulo 2^32. Its
/// operands' truncations may in turn make them such operations.
bool AGXCGP::narrowTruncatedOps(Function &F) {
  if (!AGXNarrowTruncatedOps)
    return false;
  using namespace PatternMatch;
  auto Narrowable = [](Instruction &I) {
    if (!I.getType()->isIntegerTy(64) || I.use_empty())
      return false;
    auto *B = dyn_cast<BinaryOperator>(&I);
    if (!B)
      return false;
    switch (B->getOpcode()) {
    case Instruction::Add:
    case Instruction::Sub:
    case Instruction::Mul:
    case Instruction::And:
    case Instruction::Or:
    case Instruction::Xor:
      break;
    case Instruction::Shl: {
      const APInt *C;
      if (!match(B->getOperand(1), m_APInt(C)) || C->uge(32))
        return false;
      break;
    }
    default:
      return false;
    }
    return llvm::all_of(I.users(), [](User *U) {
      return isa<TruncInst>(U) && U->getType()->isIntegerTy(32);
    });
  };
  bool Changed = false, Again = true;
  // (the trees that earlier narrowing left dead, and truncations of i32
  // extensions, would keep operations' other users)
  SmallVector<WeakTrackingVH, 16> Dead;
  for (Instruction &I : make_early_inc_range(instructions(F))) {
    Value *X;
    if (I.getType()->isIntegerTy(32) &&
        match(&I, m_Trunc(m_ZExtOrSExt(m_Value(X)))) &&
        X->getType()->isIntegerTy(32)) {
      Value *E = I.getOperand(0);
      I.replaceAllUsesWith(X);
      I.eraseFromParent();
      Dead.push_back(E);
      Changed = true;
    } else if (isInstructionTriviallyDead(&I)) {
      Dead.push_back(&I);
    }
  }
  for (WeakTrackingVH &V : Dead)
    if (auto *I = dyn_cast_or_null<Instruction>(V))
      Changed |= RecursivelyDeleteTriviallyDeadInstructions(I);
  while (Again) {
    Again = false;
    SmallVector<BinaryOperator *, 8> Ops;
    for (Instruction &I : instructions(F))
      if (Narrowable(I))
        Ops.push_back(cast<BinaryOperator>(&I));
    for (BinaryOperator *B : Ops) {
      IRBuilder<> IRB(B);
      Type *I32 = IRB.getInt32Ty();
      auto Low = [&](Value *V) -> Value * {
        Value *X;
        if ((match(V, m_ZExt(m_Value(X))) || match(V, m_SExt(m_Value(X)))) &&
            X->getType()->isIntegerTy(32))
          return X;
        return IRB.CreateTrunc(V, I32);
      };
      Value *N = IRB.CreateBinOp(B->getOpcode(), Low(B->getOperand(0)),
                                 Low(B->getOperand(1)), B->getName());
      for (User *U : make_early_inc_range(B->users())) {
        U->replaceAllUsesWith(N);
        cast<Instruction>(U)->eraseFromParent();
      }
      B->eraseFromParent();
      Changed = Again = true;
    }
  }
  return Changed;
}

static cl::opt<bool> AGXBoundedPositionFlags(
    "agx-bounded-position-flags", cl::init(true), cl::Hidden,
    cl::desc("nuw / nsw on a thread or threadgroup position's shl or mul by a "
             "constant that its upper_bound keeps from wrapping"));

static cl::opt<bool> AGXBoundedPositionFlagsLoops(
    "agx-bounded-position-flags-loops", cl::init(true), cl::Hidden,
    cl::desc("-agx-bounded-position-flags only for shifts a loop reads"));

/// A position p below b by the kernel's upper_bound (AGX::knownUpperBound):
/// p << c and p * c cannot wrap where (b - 1) << c stays below 2^31. The
/// flags (which the IR optimizer would have set from a range the AIR call
/// could not carry, E865) let the loop passes keep an index such as
/// (row << 10) + lane + 32 j in 32 bits: softmax_f16 73 -> 46 GPRs
/// (L15-E867). Run by AGXLowerAIR in llc, before any pass caches a scalar
/// evolution of the shifts.
bool AGX::boundedPositionFlags(Function &F) {
  if (!AGXBoundedPositionFlags)
    return false;
  bool Changed = false;
  std::unique_ptr<DominatorTree> DT;
  std::unique_ptr<LoopInfo> LI;
  // (only for a shift a loop reads, perhaps through adds and ors: in
  // straight-line code the flags let the DAG fold the offsets of a row's
  // loads into a 64-bit pointer's immediates, rmsnorm +7%, as E391)
  auto InLoop = [&](Instruction *X) {
    if (!LI) {
      DT = std::make_unique<DominatorTree>(F);
      LI = std::make_unique<LoopInfo>(*DT);
    }
    SmallVector<std::pair<Instruction *, unsigned>, 8> Work{{X, 0}};
    while (!Work.empty()) {
      auto [V, D] = Work.pop_back_val();
      for (User *U : V->users()) {
        auto *UI = dyn_cast<Instruction>(U);
        if (!UI)
          continue;
        if (LI->getLoopFor(UI->getParent()))
          return true;
        if (D < 3 && (UI->getOpcode() == Instruction::Add ||
                      UI->getOpcode() == Instruction::Or))
          Work.push_back({UI, D + 1});
      }
    }
    return false;
  };
  for (Instruction &I : instructions(F)) {
    auto *II = dyn_cast<IntrinsicInst>(&I);
    if (!II || !II->getType()->isIntegerTy(32))
      continue;
    std::optional<uint64_t> B = AGX::knownUpperBound(F, II->getIntrinsicID());
    if (!B || !*B)
      continue;
    for (User *U : II->users()) {
      auto *BO = dyn_cast<BinaryOperator>(U);
      if (!BO || BO->getOperand(0) != II)
        continue;
      auto *C = dyn_cast<ConstantInt>(BO->getOperand(1));
      if (!C)
        continue;
      APInt Max(64, *B - 1);
      bool Ok;
      if (BO->getOpcode() == Instruction::Shl)
        Ok = C->getZExtValue() < 31 &&
             Max.shl(C->getZExtValue()).ult(APInt(64, 1).shl(31)) &&
             Max.countl_zero() >= C->getZExtValue();
      else if (BO->getOpcode() == Instruction::Mul)
        Ok = C->getValue().isIntN(31) &&
             (Max * C->getValue().zextOrTrunc(64)).ult(APInt(64, 1).shl(31)) &&
             (Max.getActiveBits() + C->getValue().getActiveBits() <= 62);
      else
        continue;
      // (not one a zext reads: zext(p << c) with nuw becomes zext(p) << c,
      // a 64-bit shift where the address's scale is added to c: count_above
      // +5.5%)
      if (!Ok || (BO->hasNoUnsignedWrap() && BO->hasNoSignedWrap()) ||
          any_of(BO->users(), [](User *V) { return isa<ZExtInst>(V); }) ||
          (AGXBoundedPositionFlagsLoops && !InLoop(BO)))
        continue;
      BO->setHasNoUnsignedWrap(true);
      BO->setHasNoSignedWrap(true);
      Changed = true;
    }
  }
  return Changed;
}
