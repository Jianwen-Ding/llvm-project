//===-- AGXCodeGenPrepareDivision.cpp - AGX division expansion ------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Integer division and remainder for AGXCodeGenPrepare. The hardware has no
// divider: the divisions and remainders that instruction selection does not
// take (by powers of two and 32-bit constants) are expanded in 16, 32 or 64
// bits, and a kernel that divides by launch values is copied behind a test
// that they are powers of two, the copy dividing by shifts. Remainders by 2^k
// of a loop's induction, signed divisions of non-negative xors and floor
// modulos are rewritten.
//
//===----------------------------------------------------------------------===//

#include "AGX.h"
#include "AGXCodeGenPrepare.h"
#include "llvm/ADT/GenericUniformityImpl.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Analysis/InstructionSimplify.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Analysis/ScalarEvolutionExpressions.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/IntrinsicsAGX.h"
#include "llvm/IR/MDBuilder.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Transforms/Utils/BypassSlowDivision.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/IntegerDivision.h"
#include "llvm/Transforms/Utils/Local.h"
#include "llvm/Transforms/Utils/LoopUtils.h"
#include "llvm/Transforms/Utils/ScalarEvolutionExpander.h"
#include "llvm/Transforms/Utils/ValueMapper.h"
#include <cmath>
#include <map>
#include <set>
#include <tuple>

using namespace llvm;
using namespace llvm::AGXCGP;

/// Division by a power of two is a shift, and 32-bit division by another
/// constant is a multiply-high; both are left to instruction selection.
static cl::opt<bool> Div64ConstMulHi(
    "agx-div64-const-mulhi", cl::init(true), cl::Hidden,
    cl::desc("64-bit division by a constant as instruction selection's "
             "multiply-high (the 64-bit high product is four multiply-adds)"));

static bool isCheapDivision(const BinaryOperator &BO) {
  auto *C = dyn_cast<ConstantInt>(BO.getOperand(1));
  if (!C)
    return false;
  if (C->getValue().isPowerOf2())
    return true;
  return BO.getType()->isIntegerTy(32) ||
         (Div64ConstMulHi && BO.getType()->isIntegerTy(64));
}

static bool isSignedDivRem(const BinaryOperator &BO) {
  return BO.getOpcode() == Instruction::SDiv ||
         BO.getOpcode() == Instruction::SRem;
}

static bool isRemainder(const BinaryOperator &BO) {
  return BO.getOpcode() == Instruction::URem ||
         BO.getOpcode() == Instruction::SRem;
}

/// A front end's guard of a signed division's divisor D against 0 and -1,
/// D + 1 <u 2 ? 1 : D. D is set only on a match (m_Value binds its operand
/// even where the rest of the pattern then fails).
static bool matchZeroOrMinusOneGuard(Value *V, Value *&D) {
  using namespace PatternMatch;
  Value *G;
  if (!match(V, m_Select(m_SpecificICmp(ICmpInst::ICMP_ULT,
                                        m_Add(m_Value(G), m_One()),
                                        m_SpecificInt(2)),
                         m_One(), m_Deferred(G))))
    return false;
  D = G;
  return true;
}

/// Its guard against -1 alone, D == -1 ? 1 : D (D set only on a match).
static bool matchMinusOneGuard(Value *V, Value *&D) {
  using namespace PatternMatch;
  Value *G;
  if (!match(V, m_Select(m_SpecificICmp(ICmpInst::ICMP_EQ, m_Value(G),
                                        m_AllOnes()),
                         m_One(), m_Deferred(G))))
    return false;
  D = G;
  return true;
}

static cl::opt<bool> AGXDivSignFromXor(
    "agx-div-sign-from-xor",
    cl::desc("Signed 32-bit division's quotient sign as (x ^ d) <s 0"),
    cl::init(true), cl::Hidden);

static cl::opt<bool> ShareDivisors(
    "agx-share-divisors", cl::init(true), cl::Hidden,
    cl::desc("Compute the reciprocal of a 32-bit divisor once where the "
             "divisor is defined, shared by every division by it"));

namespace {
/// The divisor-only part of a 32-bit division: |y|, whether y < 0, and the
/// estimate z of 2^32 / |y|.
struct Divisor {
  Value *Y, *Neg, *Z;
  Value *H; // the divisor itself (signed: before its absolute value)
};

/// Divisors computed once each. A divisor that is a cheap pure expression
/// (a front end's umax(y, 1), a trunc of a 64-bit value) is rebuilt right after
/// the latest of its leaves, so that copies of it in different blocks (the
/// unrolled iterations of a loop, the fast paths of 64-bit divisions) share
/// one reciprocal.
class DivisorCache {
  Function &F;
  DominatorTree DT;
  /// A test at the entry that chooses between two copies of the function
  /// (pow2DivisorVersions), or null; Home, the copy's first block of the
  /// division at hand (else the entry), where launch values' divisors go:
  /// each copy computes only its own.
  BasicBlock *Test;
  BasicBlock *Home = nullptr;
  DenseMap<Value *, Value *> Hoisted;
  std::map<SmallVector<uintptr_t, 6>, Value *> Exprs;
  DenseMap<std::tuple<Value *, unsigned, BasicBlock *>, Divisor> Divisors;

  static bool isCheapPure(const Instruction &I) {
    if (isa<CastInst, BinaryOperator, ICmpInst, SelectInst>(I))
      return !isa<BinaryOperator>(I) || !I.isIntDivRem();
    if (auto *II = dyn_cast<IntrinsicInst>(&I))
      switch (II->getIntrinsicID()) {
      case Intrinsic::umax:
      case Intrinsic::umin:
      case Intrinsic::smax:
      case Intrinsic::smin:
      case Intrinsic::abs:
        return true;
      default:
        break;
      }
    return false;
  }

  /// Where a value defined by V can first be used.
  BasicBlock::iterator after(Value *V) {
    if (auto *I = dyn_cast_or_null<Instruction>(V);
        I && !(Home && I->getParent() == Test)) {
      if (isa<PHINode>(I))
        return I->getParent()->getFirstInsertionPt();
      return std::next(I->getIterator());
    }
    return (Home ? Home : &F.getEntryBlock())->getFirstInsertionPt();
  }

  /// The later of two definition points on one dominator chain.
  Value *later(Value *A, Value *B) {
    auto *IA = dyn_cast<Instruction>(A), *IB = dyn_cast<Instruction>(B);
    if (!IA)
      return B;
    if (!IB)
      return A;
    return DT.dominates(IA, IB) ? B : A;
  }

  /// V rebuilt after its leaves; Last is set to the latest leaf (or null).
  Value *hoist(Value *V, Value *&Last, unsigned Depth = 0) {
    auto *I = dyn_cast<Instruction>(V);
    if (!I) {
      Last = nullptr;
      return V;
    }
    if (Depth > 4 || !isCheapPure(*I)) {
      Last = I;
      return I;
    }
    if (Value *H = Hoisted.lookup(I)) {
      Last = H;
      return H;
    }
    SmallVector<Value *, 3> Ops;
    Value *Latest = nullptr;
    SmallVector<uintptr_t, 6> Key{I->getOpcode(),
                                  reinterpret_cast<uintptr_t>(I->getType()),
                                  reinterpret_cast<uintptr_t>(Home)};
    if (auto *Cmp = dyn_cast<CmpInst>(I))
      Key.push_back(Cmp->getPredicate());
    if (auto *II = dyn_cast<IntrinsicInst>(I))
      Key.push_back(II->getIntrinsicID());
    unsigned NOps = isa<CallInst>(I) ? cast<CallInst>(I)->arg_size()
                                     : I->getNumOperands();
    for (unsigned N = 0; N < NOps; ++N) {
      Value *L;
      Value *Op = hoist(I->getOperand(N), L, Depth + 1);
      Latest = L ? (Latest ? later(Latest, L) : L) : Latest;
      Ops.push_back(Op);
      Key.push_back(reinterpret_cast<uintptr_t>(Op));
    }
    if (I->getType()->isVectorTy()) {
      Last = I;
      return I;
    }
    Value *&E = Exprs[Key];
    if (!E) {
      Instruction *C = I->clone();
      C->setName(I->getName() + ".div");
      for (unsigned N = 0; N < NOps; ++N)
        C->setOperand(N, Ops[N]);
      C->dropPoisonGeneratingAnnotations();
      C->insertBefore(after(Latest));
      E = C;
    }
    Hoisted[I] = E;
    Last = E;
    return E;
  }

public:
  DivisorCache(Function &F, BasicBlock *Test) : F(F), DT(F), Test(Test) {}

  Divisor get(Value *Y, bool IsSigned, BinaryOperator &At) {
    Home = nullptr;
    if (Test)
      for (BasicBlock *S : successors(Test))
        if (DT.dominates(S, At.getParent()))
          Home = S;
    Value *Last = nullptr;
    Value *H = ShareDivisors ? hoist(Y, Last) : Y;
    auto [It, New] = Divisors.try_emplace(
        {H, unsigned(IsSigned), Home});
    if (!New)
      return It->second;
    IRBuilder<> B(ShareDivisors ? &*after(Last) : &At);
    Value *YAbs = H, *Neg = nullptr;
    if (IsSigned) {
      Neg = B.CreateICmpSLT(H, B.getInt32(0));
      YAbs = B.CreateSelect(Neg, B.CreateNeg(H), H);
    }
    Value *FY = B.CreateUIToFP(YAbs, B.getFloatTy());
    Value *Rcp = B.CreateUnaryIntrinsic(Intrinsic::agx_rcp, FY);
    Value *Scaled =
        B.CreateFMul(Rcp, ConstantFP::get(B.getFloatTy(), 4294966784.0));
    Value *Z = B.CreateFPToUI(Scaled, B.getInt32Ty());
    Value *P = B.CreateMul(
        B.CreateZExt(Z, B.getInt64Ty()),
        B.CreateZExt(B.CreateMul(B.CreateNeg(YAbs), Z), B.getInt64Ty()));
    Z = B.CreateAdd(Z, B.CreateTrunc(B.CreateLShr(P, 32), B.getInt32Ty()));
    Divisor D{YAbs, Neg, Z, H};
    if (ShareDivisors)
      It->second = D;
    else
      Divisors.erase(It);
    return D;
  }
};
} // namespace

/// A 32-bit division or remainder without a loop, as AMDGPU expands them
/// (AMDGPUCodeGenPrepare::expandDivRem32): an estimate of 2^32 / y from the
/// f32 reciprocal, one Newton-Raphson step in integers, then two corrections,
/// which is exact when the reciprocal is within 1 ulp. The hardware's rcp is
/// within 0.75 ulp for every mantissa (Apple-M2-Playground 2026-10-20-fdiv32).
/// Division by zero gives all ones (remainder: x), as on NVIDIA GPUs. The
/// divisor's part comes from Divisors, shared by divisions by the same value.
static Value *expandDivRem32(BinaryOperator &BO, DivisorCache &Divisors) {
  IRBuilder<> B(&BO);
  bool IsSigned = isSignedDivRem(BO), IsRem = isRemainder(BO);
  Type *I32 = B.getInt32Ty();
  Value *X = BO.getOperand(0);
  // umax(d, 1) (a PTX front end's guard of the division, which selects its
  // own result where d is zero): the expansion of d, whose zero divisor is
  // replaced below by the result of dividing by one, so no maximum.
  using namespace PatternMatch;
  Value *Y0 = BO.getOperand(1), *Guarded = nullptr, *G;
  if (!IsSigned && match(Y0, m_UMax(m_Value(G), m_One())))
    Y0 = Guarded = G;
  // A front end's guard of a signed division, d + 1 <u 2 ? 1 : d (d = 0 and
  // -1, whose results it selects itself): the expansion of d, as above
  // (d = -1 ? 1 : d where d is known nonzero)
  bool GuardsZero = !IsSigned;
  if (IsSigned && matchZeroOrMinusOneGuard(Y0, Guarded)) {
    Y0 = Guarded;
    GuardsZero = true;
  } else if (IsSigned && matchMinusOneGuard(Y0, Guarded)) {
    Y0 = Guarded;
  }
  Divisor D = Divisors.get(Y0, IsSigned, BO);
  Value *Y = D.Y, *Z = D.Z;
  Value *XNeg = nullptr, *Neg = nullptr;
  if (IsSigned) {
    XNeg = B.CreateICmpSLT(X, B.getInt32(0));
    // the quotient's sign: (x ^ d) <s 0, one xor and a compare the final
    // select takes, not x <s 0 xor d <s 0 (L15-E324)
    Neg = IsRem                ? XNeg
          : AGXDivSignFromXor ? B.CreateICmpSLT(B.CreateXor(X, D.H),
                                                 B.getInt32(0))
                               : B.CreateXor(XNeg, D.Neg);
    X = B.CreateSelect(XNeg, B.CreateNeg(X), X);
  }
  auto MulHi = [&](Value *A, Value *C) {
    Value *P = B.CreateMul(B.CreateZExt(A, B.getInt64Ty()), B.CreateZExt(C, B.getInt64Ty()));
    return B.CreateTrunc(B.CreateLShr(P, 32), I32);
  };
  Value *Q = MulHi(X, Z);
  Value *R = B.CreateSub(X, B.CreateMul(Q, Y));
  for (int I = 0; I < 2; ++I) {
    Value *C = B.CreateICmpUGE(R, Y);
    Q = B.CreateSelect(C, B.CreateAdd(Q, B.getInt32(1)), Q);
    R = B.CreateSelect(C, B.CreateSub(R, Y), R);
  }
  Value *Res = IsRem ? R : Q;
  if (IsSigned)
    Res = B.CreateSelect(Neg, B.CreateNeg(Res), Res);
  if (Guarded) {
    // where the uses (through at most two single-use selects of which it is
    // the false value) select another value for d = 0, as a front end's do, no
    // select
    // (signed: and for d = -1 too)
    Value *V = &BO;
    bool Zero = false, MinusOne = !IsSigned;
    for (int Depth = 0; Depth < 2 && V->hasOneUse(); ++Depth) {
      auto *Sel = dyn_cast<SelectInst>(V->user_back());
      if (!Sel || Sel->getFalseValue() != V)
        break;
      Zero |= match(
          Sel->getCondition(),
          m_SpecificICmp(ICmpInst::ICMP_EQ, m_Specific(Guarded), m_Zero()));
      MinusOne |= match(
          Sel->getCondition(),
          m_SpecificICmp(ICmpInst::ICMP_EQ, m_Specific(Guarded), m_AllOnes()));
      V = Sel;
    }
    if ((Zero || !GuardsZero) && MinusOne)
      return Res;
    // where the guard took 1 (d = 0, or signed d = -1): x / 1 = x, x % 1 = 0
    Value *One = !IsSigned    ? B.CreateICmpEQ(Y0, B.getInt32(0))
                 : GuardsZero ? B.CreateICmpULT(B.CreateAdd(Y0, B.getInt32(1)),
                                                B.getInt32(2))
                              : B.CreateICmpEQ(Y0, B.getInt32(-1));
    return B.CreateSelect(One, IsRem ? B.getInt32(0) : BO.getOperand(0), Res);
  }
  Value *Zero = B.CreateICmpEQ(Y0, B.getInt32(0));
  return B.CreateSelect(Zero, IsRem ? BO.getOperand(0) : B.getInt32(-1), Res);
}

namespace {
struct Guard16 {
  Value *D = nullptr;                          // the unguarded divisor
  SmallVector<std::pair<Instruction *, bool>, 4> Roots; // (value, remainder)
  SmallVector<Instruction *, 8> Dead;
};
} // namespace

/// A front end guards a signed division's divisor as d = -1 ? 1 : d, or as
/// d + 1 <u 2 ? 1 : d (d = 0 and -1), and selects its results itself there:
/// the quotient -x and all ones, the remainder 0 and x (the remainder taken
/// as x - q d' where DivRemPairs decomposed it). The expansion gives those
/// values when it divides by d itself (-x wrapping as the select's does,
/// x - q 0 = x, x - (-x)(-1) = 0), so where every use of the division is such
/// a select (or the decomposed remainder ending in them), it divides by d and
/// the selects go.
static std::optional<Guard16> matchGuard16(BinaryOperator &BO) {
  using namespace PatternMatch;
  bool IsRem = BO.getOpcode() == Instruction::SRem;
  Value *Y = BO.getOperand(1), *D;
  Value *GuardSel = Y;
  if (auto *Fr = dyn_cast<FreezeInst>(Y))
    GuardSel = Fr->getOperand(0);
  // (d + 1 <u 2: the guard takes d = 0 too, whose results the selects must
  // then give; with d = -1 alone, division by 0 is undefined)
  bool GuardsZero;
  if (matchZeroOrMinusOneGuard(GuardSel, D))
    GuardsZero = true;
  else if (matchMinusOneGuard(GuardSel, D))
    GuardsZero = false;
  else
    return std::nullopt;
  Value *X = BO.getOperand(0);
  auto IsX = [&](Value *V) {
    auto *Fr = dyn_cast<FreezeInst>(X);
    return V == X || (Fr && V == Fr->getOperand(0));
  };
  // 1: selects d = -1's value, 2: d = 0's (the expansion by d gives
  // quotient -x and all ones, remainder 0 and x), 0: neither
  auto Kind = [&](SelectInst *S, bool Rem) {
    Value *C = S->getCondition(), *T = S->getTrueValue(), *N;
    if (match(C, m_SpecificICmp(ICmpInst::ICMP_EQ, m_Specific(D),
                                m_AllOnes())))
      return (Rem ? match(T, m_Zero())
                  : match(T, m_Neg(m_Value(N))) && IsX(N))
                 ? 1
                 : 0;
    if (match(C, m_SpecificICmp(ICmpInst::ICMP_EQ, m_Specific(D), m_Zero())))
      return (Rem ? IsX(T) : match(T, m_AllOnes())) ? 2 : 0;
    return 0;
  };
  Guard16 G;
  G.D = D;
  // the chain of selects of such values from V, each the false value of the
  // next and used once but the last: its last is a root, the value of the
  // expansion's quotient or remainder if the chain covers what the guard
  // changed (quotient: d = -1; and d = 0 if the guard takes it)
  auto Chain = [&](Instruction *V, bool Rem) {
    bool MinusOne = false, Zero = false;
    Instruction *Start = V;
    while (V->hasOneUse()) {
      auto *S = dyn_cast<SelectInst>(V->user_back());
      int K = S && S->getFalseValue() == V ? Kind(S, Rem) : 0;
      if (!K)
        break;
      (K == 1 ? MinusOne : Zero) = true;
      if (V != Start)
        G.Dead.push_back(V);
      V = S;
    }
    if (V == Start || (!Rem && !MinusOne) || (GuardsZero && !Zero))
      return false;
    G.Roots.push_back({V, Rem});
    return true;
  };
  for (User *U : BO.users()) {
    auto *I = dyn_cast<Instruction>(U);
    if (!I)
      return std::nullopt;
    // x - q d' (DivRemPairs): mul(q, d') used once by sub(x, mul)
    Value *M;
    if (!IsRem && match(I, m_c_Mul(m_Specific(&BO), m_Specific(Y))) &&
        I->hasOneUse() &&
        match(I->user_back(), m_Sub(m_Value(M), m_Specific(I))) && IsX(M)) {
      G.Dead.push_back(I);
      G.Dead.push_back(cast<Instruction>(I->user_back()));
      if (!Chain(I->user_back(), true))
        return std::nullopt;
      continue;
    }
    // a chain from the division, through this select
    auto *S = dyn_cast<SelectInst>(I);
    if (!S || S->getFalseValue() != &BO || !Kind(S, IsRem))
      return std::nullopt;
    bool MinusOne = Kind(S, IsRem) == 1, Zero = !MinusOne;
    Instruction *V = S;
    while (V->hasOneUse()) {
      auto *S2 = dyn_cast<SelectInst>(V->user_back());
      int K = S2 && S2->getFalseValue() == V ? Kind(S2, IsRem) : 0;
      if (!K)
        break;
      (K == 1 ? MinusOne : Zero) = true;
      G.Dead.push_back(V);
      V = S2;
    }
    if ((!IsRem && !MinusOne) || (GuardsZero && !Zero))
      return std::nullopt;
    G.Roots.push_back({V, IsRem});
  }
  if (G.Roots.empty())
    return std::nullopt;
  return G;
}

/// Division and remainder of at most 16 bits (8- and 16-bit PTX div / rem):
/// the operands (magnitudes at most 2^16) are exact floats, and
/// q = trunc(x rcp(y) (1 + 2^-18)) is the quotient rounded toward zero, signs
/// included, with no correction: the factor makes up for rcp's error (within
/// 0.75 ulp, far below 2^-19) and the products' roundings, so the biased value
/// is never below |x / y| in magnitude, and it exceeds it by less than
/// |x / y| 2^-17, which is below 1 / |y| (|x| < 2^16): it never reaches the
/// next integer up from a quotient that is not one (at most 1 - 1 / |y| above
/// an integer). The remainder is x - q y. Division by zero gives all ones
/// (remainder: x), as the 32-bit expansion does; the signed overflow
/// -2^(n-1) / -1 wraps.
static Value *expandDivRem16(BinaryOperator &BO) {
  IRBuilder<> B(&BO);
  bool IsSigned = isSignedDivRem(BO), IsRem = isRemainder(BO);
  Type *Ty = BO.getType();
  Type *I32 = B.getInt32Ty(), *F32 = B.getFloatTy();
  std::optional<Guard16> G;
  if (IsSigned)
    G = matchGuard16(BO);
  Value *X0 = BO.getOperand(0);
  Value *Y0 = G ? G->D : BO.getOperand(1);
  if (G && isa<FreezeInst>(BO.getOperand(1)))
    Y0 = B.CreateFreeze(Y0);
  auto ToF = [&](Value *V) {
    return IsSigned ? B.CreateSIToFP(V, F32) : B.CreateUIToFP(V, F32);
  };
  // (converted from the narrow values: the 8- and 16-bit conversion modes
  // extend them themselves)
  Value *Rcp = B.CreateUnaryIntrinsic(Intrinsic::agx_rcp, ToF(Y0));
  Rcp = B.CreateFMul(Rcp, ConstantFP::get(F32, 1.0 + 0x1p-18));
  Value *P = B.CreateFMul(ToF(X0), Rcp);
  // (no select where d is not zero: known, or guarded as d + 1 <u 2 ? 1 : d)
  Value *YG = Y0, *DG;
  if (auto *Fr = dyn_cast<FreezeInst>(YG))
    YG = Fr->getOperand(0);
  bool NonZero = isKnownNonZero(Y0, SimplifyQuery(BO.getDataLayout())) ||
                 matchZeroOrMinusOneGuard(YG, DG);
  Value *Q = IsSigned ? B.CreateFPToSI(P, I32) : B.CreateFPToUI(P, I32);
  Value *Q16 = B.CreateTrunc(Q, Ty);
  Value *Quot = Q16;
  if (!NonZero)
    Quot = B.CreateSelect(B.CreateICmpEQ(Y0, ConstantInt::get(Ty, 0)),
                          ConstantInt::getAllOnesValue(Ty), Q16);
  // (the remainder in the narrow type, only its low bits being kept; by
  // zero, x - q 0 = x needs no select, but the conversion of an infinity or
  // NaN is poison, so frozen then)
  Value *QR = NonZero ? Q16 : nullptr;
  auto Rem = [&] {
    if (!QR)
      QR = B.CreateFreeze(Q16);
    return B.CreateSub(X0, B.CreateMul(QR, Y0));
  };
  Value *Res = IsRem ? Rem() : Quot;
  if (G) {
    Value *R = nullptr;
    for (auto [Root, RootRem] : G->Roots) {
      Value *V = RootRem == IsRem ? Res : (R ? R : (R = Rem()));
      Root->replaceAllUsesWith(V);
    }
    for (auto [Root, RootRem] : G->Roots)
      Root->eraseFromParent();
    for (Instruction *I : reverse(G->Dead))
      if (I != &BO && I->use_empty())
        I->eraseFromParent();
  }
  return Res;
}

static cl::opt<bool> AGXNarrowDivisions(
    "agx-narrow-divisions", cl::init(true), cl::Hidden,
    cl::desc("8- and 16-bit division and remainder from the float reciprocal "
             "with one integer correction (otherwise LLVM's bit loop)"));

static cl::opt<bool> AGXLaunchDivisors(
    "agx-launch-divisors", cl::init(false), cl::Hidden,
    cl::desc("Divide by a 32-bit kernel argument with a multiplier and "
             "shifts the launch computes (.agx.kernels extension 7)"));

/// At most this many divisors per kernel take their multipliers from the
/// launch (three uniforms each).
static constexpr unsigned MaxLaunchDivisors = 8;

/// The kernel argument and 32-bit word of it that divisor Y is, if any: an
/// i32 argument, or the low or high word of an i64 one or the low word of an
/// extended i32 one (as the 32-bit fast path of a 64-bit division takes
/// them).
static std::optional<std::pair<unsigned, unsigned>>
launchDivisorSource(Value *Y) {
  using namespace PatternMatch;
  auto Unfrozen = [](Value *V) {
    auto *Fr = dyn_cast<FreezeInst>(V);
    return Fr ? Fr->getOperand(0) : V;
  };
  Y = Unfrozen(Y);
  // umax(d, 1), a front end's guard of a PTX division's divisor: the launch
  // computes the values of max(d, 1) (word 2 and 3 stand for words 0 and 1
  // so guarded)
  Value *Guarded;
  if (match(Y, m_UMax(m_Value(Guarded), m_One()))) {
    auto Src = launchDivisorSource(Guarded);
    if (!Src || Src->second >= 2)
      return std::nullopt;
    return std::pair(Src->first, Src->second + 2);
  }
  if (auto *A = dyn_cast<Argument>(Y))
    return A->getType()->isIntegerTy(32)
               ? std::optional(std::pair(A->getArgNo(), 0u))
               : std::nullopt;
  auto *T = dyn_cast<TruncInst>(Y);
  if (!T || !T->getType()->isIntegerTy(32))
    return std::nullopt;
  Value *V = Unfrozen(T->getOperand(0));
  unsigned Word = 0;
  const APInt *Sh;
  if (match(V, m_LShr(m_Value(V), m_APInt(Sh)))) {
    if (*Sh != 32)
      return std::nullopt;
    V = Unfrozen(V);
    Word = 1;
  }
  if (auto *A = dyn_cast<Argument>(V); A && A->getType()->isIntegerTy(64))
    return std::pair(A->getArgNo(), Word);
  // the low word of an extended i32 argument (an index built from 32-bit
  // arguments) is the argument
  Value *Narrow;
  if (Word == 0 && match(V, m_ZExtOrSExt(m_Value(Narrow))))
    if (auto *A = dyn_cast<Argument>(Narrow); A && A->getType()->isIntegerTy(32))
      return std::pair(A->getArgNo(), 0u);
  return std::nullopt;
}

/// A 32-bit division or remainder by a kernel argument, with the multiplier
/// m and shifts s1, s2 of its divisor that the launch computes
/// (llvm.agx.launch.value): t = mulhi(x, m), q = (t + ((x - t) >> s1)) >> s2,
/// exact for every 32-bit x (Granlund and Montgomery, "Division by Invariant
/// Integers using Multiplication", PLDI 1994, section 4). A zero divisor has
/// m = s1 = s2 = 0: q = x, so the remainder is x; the quotient is all ones,
/// as in expandDivRem32.
static Value *expandLaunchDivRem32(BinaryOperator &BO, unsigned Arg,
                                   unsigned Word) {
  IRBuilder<> B(&BO);
  bool IsSigned = isSignedDivRem(BO), IsRem = isRemainder(BO);
  Type *I32 = B.getInt32Ty();
  Function *LV = Intrinsic::getOrInsertDeclaration(
      BO.getModule(), Intrinsic::agx_launch_value);
  // words 2 and 3: max(d, 1) of word 0 or 1 (kinds 6 to 8)
  bool Guarded = Word >= 2;
  auto Launch = [&](unsigned Kind) {
    return B.CreateCall(
        LV, {B.getInt32(Arg), B.getInt32(Word & 1),
             B.getInt32(Kind + (Guarded ? 6 : IsSigned ? 3 : 0))});
  };
  Value *X = BO.getOperand(0), *Y = BO.getOperand(1);
  Value *Neg = nullptr;
  if (IsSigned) {
    Value *XNeg = B.CreateICmpSLT(X, B.getInt32(0));
    Value *YNeg = B.CreateICmpSLT(Y, B.getInt32(0));
    Neg = IsRem ? XNeg : B.CreateXor(XNeg, YNeg);
    X = B.CreateSelect(XNeg, B.CreateNeg(X), X);
    Y = B.CreateSelect(YNeg, B.CreateNeg(Y), Y);
  }
  Value *P = B.CreateMul(B.CreateZExt(X, B.getInt64Ty()),
                         B.CreateZExt(Launch(0), B.getInt64Ty()));
  Value *T = B.CreateTrunc(B.CreateLShr(P, 32), I32);
  Value *Q = B.CreateLShr(
      B.CreateAdd(T, B.CreateLShr(B.CreateSub(X, T), Launch(1))), Launch(2));
  Value *Res = IsRem ? B.CreateSub(X, B.CreateMul(Q, Y)) : Q;
  if (IsSigned)
    Res = B.CreateSelect(Neg, B.CreateNeg(Res), Res);
  if (IsRem || Guarded)
    return Res;
  Value *Zero = B.CreateICmpEQ(BO.getOperand(1), B.getInt32(0));
  return B.CreateSelect(Zero, B.getInt32(-1), Res);
}

static cl::opt<bool> AGXDiv64FitsLikely(
    "agx-div64-fits-likely", cl::init(true), cl::Hidden,
    cl::desc("Mark the outermost test that a 64-bit division's operands fit "
             "in 32 bits as likely"));

static cl::opt<bool> AGXNewtonDiv64(
    "agx-newton-div64", cl::init(true), cl::Hidden,
    cl::desc("Expand 64-bit division and remainder with a reciprocal estimate "
             "and Newton-Raphson steps in integers instead of a bit loop"));

// Each expansion is ~200 bytes of code more than the loop, in every kernel
// that divides, whether or not its 64-bit case runs; a kernel that divides by
// many 64-bit values (PyTorch's strided copies: their 32-bit case is the one
// that runs) keeps the compact loop rather than grow past the instruction
// fetch's reach (AGX Performance Simulator: permute4d, 6 divisions, 13.9 ->
// 16.4 KB, +24% cycles per SIMD group with 24 groups per core).
static cl::opt<unsigned> AGXNewtonDiv64Max(
    "agx-newton-div64-max", cl::init(4), cl::Hidden,
    cl::desc("Most 64-bit division expansions per function with "
             "-agx-newton-div64 (the others take the bit loop)"));

/// A 64-bit division or remainder without the 64-iteration bit loop, as
/// AMDGPU expands them (AMDGPUTargetLowering::LowerUDIVREM64): an estimate
/// of 2^64 / y from the f32 reciprocal, two Newton-Raphson steps in
/// integers, the quotient as the high half of x times it, and corrections.
/// The estimate is kept below 2^64 / y (the f32 value of y and the hardware
/// reciprocal are within a few units of 2^-24, the estimate is scaled by
/// 1 - 2^-19), each step stays below it (x (2 - y x) <= 1 / y, truncated),
/// so the quotient is at most x / y, and at most two below it after the
/// steps: corrections that add one while the remainder is at least y give
/// the exact result.
/// Division by zero gives all ones (remainder: x), as the 32-bit expansion.
/// Returns the quotient and the remainder (both signed for a signed
/// operation), so that a division and remainder of the same operands share
/// one expansion.
static std::pair<Value *, Value *> expandDivRem64(BinaryOperator &BO) {
  IRBuilder<> B(&BO);
  bool IsSigned = isSignedDivRem(BO);
  Type *I32 = B.getInt32Ty(), *I64 = B.getInt64Ty(), *I128 = B.getInt128Ty();
  Type *F32 = B.getFloatTy();
  Value *X = BO.getOperand(0), *Y0 = BO.getOperand(1);
  Value *Y = Y0, *XNeg = nullptr, *YNeg = nullptr;
  if (IsSigned) {
    XNeg = B.CreateICmpSLT(X, B.getInt64(0));
    YNeg = B.CreateICmpSLT(Y, B.getInt64(0));
    X = B.CreateSelect(XNeg, B.CreateNeg(X), X);
    Y = B.CreateSelect(YNeg, B.CreateNeg(Y), Y);
  }
  Value *Zero = B.CreateICmpEQ(Y, B.getInt64(0));
  Y = B.CreateSelect(Zero, B.getInt64(1), Y);
  auto MulHi = [&](Value *A, Value *C) {
    Value *P = B.CreateMul(B.CreateZExt(A, I128), B.CreateZExt(C, I128));
    return B.CreateTrunc(B.CreateLShr(P, 64), I64);
  };
  Value *Z;
  unsigned Corrections = 2;
  if (auto *C = dyn_cast<ConstantInt>(Y); C && !C->isZero() && !C->isOne()) {
    // a constant divisor: floor(2^64 / y) exactly, so the quotient is at
    // most one below x / y (x / y - x z / 2^64 < x / 2^64 < 1, and the
    // truncation of the multiply-high)
    Z = B.getInt64(APInt::getMaxValue(64).udiv(C->getValue()).getZExtValue());
  } else {
    // y as an f32 (from its halves: an i64 conversion is not native), its
    // reciprocal scaled to 2^64 (1 - 2^-19), split into halves for the
    // conversion back (x - hi 2^32 is exact)
    Value *YLo = B.CreateUIToFP(B.CreateTrunc(Y, I32), F32);
    Value *YHi = B.CreateUIToFP(B.CreateTrunc(B.CreateLShr(Y, 32), I32), F32);
    Value *FY = B.CreateIntrinsic(Intrinsic::fma, {F32},
                                  {YHi, ConstantFP::get(F32, 4294967296.0), YLo});
    Value *Rcp = B.CreateUnaryIntrinsic(Intrinsic::agx_rcp, FY);
    Value *E = B.CreateFMul(Rcp, ConstantFP::get(F32, 0x1.ffffcp63));
    Value *EHi = B.CreateUnaryIntrinsic(
        Intrinsic::trunc, B.CreateFMul(E, ConstantFP::get(F32, 0x1p-32)));
    Value *ELo = B.CreateIntrinsic(Intrinsic::fma, {F32},
                                   {EHi, ConstantFP::get(F32, -4294967296.0), E});
    Z = B.CreateOr(
        B.CreateShl(B.CreateZExt(B.CreateFPToUI(EHi, I32), I64), 32),
        B.CreateZExt(B.CreateFPToUI(ELo, I32), I64));
    Value *NegY = B.CreateNeg(Y);
    for (int I = 0; I < 2; ++I)
      Z = B.CreateAdd(Z, MulHi(Z, B.CreateMul(NegY, Z)));
  }
  Value *Q = MulHi(X, Z);
  Value *R = B.CreateSub(X, B.CreateMul(Q, Y));
  // Corrections without a loop (a loop's trip count is what loop strength
  // reduction would rewrite back into a division): the quotient is at most
  // two below x / y (after the steps the estimate is within about two units
  // of 2^64 / y, so x z / 2^64 is within three of x / y; an exact model of
  // the f32 steps with the reciprocal two units off, over 15,000 random and
  // edge pairs, never needs a third). Each correction is code in every
  // kernel that divides, whether or not the 64-bit case runs.
  for (unsigned I = 0; I < Corrections; ++I) {
    Value *C = B.CreateICmpUGE(R, Y);
    Q = B.CreateSelect(C, B.CreateAdd(Q, B.getInt64(1)), Q);
    R = B.CreateSelect(C, B.CreateSub(R, Y), R);
  }
  if (IsSigned) {
    Q = B.CreateSelect(B.CreateXor(XNeg, YNeg), B.CreateNeg(Q), Q);
    R = B.CreateSelect(XNeg, B.CreateNeg(R), R);
  }
  return {B.CreateSelect(Zero, B.getInt64(-1), Q),
          B.CreateSelect(Zero, BO.getOperand(0), R)};
}

static cl::opt<bool> AGXPow2DivisorVersions(
    "agx-pow2-divisor-versions", cl::init(true), cl::Hidden,
    cl::desc("Copy a kernel that divides by its arguments for launches where "
             "every such divisor is a power of two, its divisions shifts"));

static cl::opt<unsigned> AGXPow2DivisorVersionsMaxSize(
    "agx-pow2-divisor-versions-max-size", cl::init(4000), cl::Hidden,
    cl::desc("The largest kernel (instructions) agx-pow2-divisor-versions "
             "copies"));

static cl::opt<unsigned> AGXPow2DivisorVersionsMaxRoots(
    "agx-pow2-divisor-versions-max-roots", cl::init(4), cl::Hidden,
    cl::desc("The most launch values agx-pow2-divisor-versions tests"));

static cl::opt<bool> AGXPow2CheapDivisions(
    "agx-pow2-cheap-divisions", cl::init(true), cl::Hidden,
    cl::desc("In agx-pow2-divisor-versions' copy, also make shifts of the "
             "32-bit divisions the launch's multipliers do"));

/// A launch value a divisor can be made of: an integer kernel argument, or a
/// simple load of one from a byref or dereferenceable constant-space
/// argument (the same for every thread of the launch).
static bool isLaunchRoot(Value *V) {
  if (auto *A = dyn_cast<Argument>(V))
    return A->getType()->isIntegerTy();
  // a word of an integer argument (ZLUDA packs two i32 parameters in one
  // i64): trunc A, trunc (A >> c)
  if (auto *T = dyn_cast<TruncInst>(V)) {
    Value *S = T->getOperand(0);
    if (auto *Sh = dyn_cast<BinaryOperator>(S);
        Sh && Sh->getOpcode() == Instruction::LShr &&
        isa<ConstantInt>(Sh->getOperand(1)))
      S = Sh->getOperand(0);
    return isa<Argument>(S) && S->getType()->isIntegerTy();
  }
  auto *L = dyn_cast<LoadInst>(V);
  if (!L || !L->isSimple() || !L->getType()->isIntegerTy())
    return false;
  auto *A = dyn_cast<Argument>(L->getPointerOperand());
  if (!A || A->getType()->getPointerAddressSpace() != 4)
    return false;
  uint64_t Size = L->getDataLayout().getTypeStoreSize(L->getType());
  return A->getPointeeInMemoryValueType() ||
         A->getDereferenceableBytes() >= Size;
}

/// Whether V is a power of two wherever its launch roots are positive powers
/// of two: a root, a positive power-of-two constant, an extension of such a
/// value, a select of two, or umax(v, 1) (the forms of a front end's guards
/// against a zero divisor). Roots are added to Roots.
static bool isPow2Derived(Value *V, SmallSetVector<Value *, 4> &Roots,
                          unsigned Depth = 0) {
  if (Depth > 6)
    return false;
  if (auto *C = dyn_cast<ConstantInt>(V))
    return C->getValue().isPowerOf2() && !C->isNegative();
  if (isLaunchRoot(V)) {
    Roots.insert(V);
    return true;
  }
  if (isa<SExtInst, ZExtInst>(V))
    return isPow2Derived(cast<Instruction>(V)->getOperand(0), Roots,
                         Depth + 1);
  if (auto *Sel = dyn_cast<SelectInst>(V))
    return isPow2Derived(Sel->getTrueValue(), Roots, Depth + 1) &&
           isPow2Derived(Sel->getFalseValue(), Roots, Depth + 1);
  if (auto *II = dyn_cast<IntrinsicInst>(V);
      II && II->getIntrinsicID() == Intrinsic::umax)
    if (auto *C = dyn_cast<ConstantInt>(II->getArgOperand(1)); C && C->isOne())
      return isPow2Derived(II->getArgOperand(0), Roots, Depth + 1);
  return false;
}

/// A kernel that divides by launch values (PyTorch-style index arithmetic:
/// i / W, i % W by runtime sizes) runs each division as a reciprocal and two
/// corrections, or, for 64 bits, far more. Where every such divisor is made
/// of launch values only (isPow2Derived), the kernel is copied behind one
/// test, at its entry, that every one of those values is a positive power of
/// two (a uniform branch: the values are the launch's). In the copy each
/// division and remainder by such a divisor d, with k = log2(d), is a shift:
/// udiv x >> k, urem x & (d - 1), sdiv (x + ((x >>s n-1) & (d - 1))) >>s k,
/// srem x - ((x + that bias) & -d); a 64-bit multiply by d (a remainder's
/// x - q * d) is q << k. Exact for every x (sdiv rounds toward zero; d > 0,
/// so no INT_MIN / -1).
bool AGXCGP::pow2DivisorVersions(Function &F, BasicBlock *&Pow2Test) {
  Pow2Test = nullptr;
  if (!AGXPow2DivisorVersions ||
      F.getCallingConv() != CallingConv::AGX_KERNEL)
    return false;
  SmallSetVector<Value *, 4> Roots;
  SmallVector<BinaryOperator *, 16> Divs, CheapDivs;
  SmallVector<std::pair<BinaryOperator *, unsigned>, 8> Muls;
  unsigned Size = 0;
  for (Instruction &I : instructions(F)) {
    ++Size;
    auto *CB = dyn_cast<CallBase>(&I);
    if ((CB && CB->cannotDuplicate()) || isa<IndirectBrInst, CallBrInst>(I) ||
        (isa<AllocaInst>(I) && (I.getParent() != &F.getEntryBlock() ||
                                !cast<AllocaInst>(I).isStaticAlloca())))
      return false;
    auto *BO = dyn_cast<BinaryOperator>(&I);
    if (!BO || !BO->getType()->isIntegerTy() || !BO->isIntDivRem() ||
        BO->getType()->getIntegerBitWidth() < 32)
      continue;
    // (not a 32-bit unsigned division the launch's multiplier makes
    // nearly as cheap: -agx-launch-divisors)
    if (AGXLaunchDivisors && BO->getType()->isIntegerTy(32) &&
        !isSignedDivRem(*BO) && launchDivisorSource(BO->getOperand(1))) {
      // (rewritten too in a copy that other divisions make: the 32-bit
      // fast path of a 64-bit division by the same launch value)
      if (AGXPow2CheapDivisions)
        CheapDivs.push_back(BO);
      continue;
    }
    SmallSetVector<Value *, 4> R;
    if (!isa<Constant>(BO->getOperand(1)) &&
        isPow2Derived(BO->getOperand(1), R) && !R.empty()) {
      Roots.insert_range(R);
      Divs.push_back(BO);
    }
  }
  if (Divs.empty() || Size > AGXPow2DivisorVersionsMaxSize ||
      Roots.size() > AGXPow2DivisorVersionsMaxRoots)
    return false;
  // A value made of the divisions' roots alone.
  auto MadeOfRoots = [&](Value *V) {
    SmallSetVector<Value *, 4> R;
    return isPow2Derived(V, R) && !R.empty() &&
           all_of(R, [&](Value *Root) { return Roots.contains(Root); });
  };
  for (BinaryOperator *BO : CheapDivs)
    if (MadeOfRoots(BO->getOperand(1)))
      Divs.push_back(BO);
  // 64-bit multiplies by such a divisor (the remainders' q * d).
  for (Instruction &I : instructions(F))
    if (auto *BO = dyn_cast<BinaryOperator>(&I);
        BO && BO->getOpcode() == Instruction::Mul &&
        BO->getType()->isIntegerTy(64))
      for (unsigned K = 0; K < 2; ++K)
        if (!isa<Constant>(BO->getOperand(K)) &&
            MadeOfRoots(BO->getOperand(K))) {
          Muls.push_back({BO, K});
          break;
        }

  // The new entry: the static allocas, the roots' loads, the test.
  BasicBlock *OldEntry = &F.getEntryBlock();
  BasicBlock *Entry =
      BasicBlock::Create(F.getContext(), "pow2.test", &F, OldEntry);
  IRBuilder<> B(Entry);
  for (Instruction &I : make_early_inc_range(*OldEntry))
    if (isa<AllocaInst>(I))
      I.moveBefore(Entry->end());
  SmallPtrSet<Value *, 4> RootValues;
  // every root positive and a power of two: the OR of the roots' d & (d - 1)
  // zero and their signed minimum positive (per width)
  MapVector<Type *, std::pair<Value *, Value *>> Tests;
  for (Value *R : Roots) {
    Value *V = R;
    if (auto *L = dyn_cast<LoadInst>(R)) {
      auto *NL = cast<LoadInst>(L->clone());
      B.Insert(NL, L->getName() + ".launch");
      L->replaceAllUsesWith(NL);
      L->eraseFromParent();
      V = NL;
    } else if (auto *T = dyn_cast<TruncInst>(R)) {
      // (its shift, if any, copied: the original may have other users)
      Value *S = T->getOperand(0);
      if (auto *Sh = dyn_cast<BinaryOperator>(S))
        S = B.CreateLShr(Sh->getOperand(0), Sh->getOperand(1));
      V = B.CreateTrunc(S, T->getType(), T->getName() + ".launch");
      T->replaceAllUsesWith(V);
      T->eraseFromParent();
    }
    RootValues.insert(V);
    Value *Bits = B.CreateAnd(V, B.CreateSub(V, ConstantInt::get(V->getType(), 1)));
    auto [It, New] = Tests.try_emplace(V->getType(), Bits, V);
    if (!New) {
      It->second.first = B.CreateOr(It->second.first, Bits);
      It->second.second =
          B.CreateBinaryIntrinsic(Intrinsic::smin, It->second.second, V);
    }
  }
  Value *All = nullptr;
  for (auto &[T, Test] : Tests) {
    Value *Zero = ConstantInt::get(T, 0);
    Value *One = B.CreateAnd(B.CreateICmpEQ(Test.first, Zero),
                             B.CreateICmpSGT(Test.second, Zero));
    All = All ? B.CreateAnd(All, One) : One;
  }
  // (the roots' loads are gone: the divisions and multiplies keep their
  // operands, whose chains now start at the entry's loads)

  // The copy.
  SmallVector<BasicBlock *, 32> Blocks;
  for (BasicBlock &BB : F)
    if (&BB != Entry)
      Blocks.push_back(&BB);
  ValueToValueMapTy VMap;
  SmallVector<BasicBlock *, 32> Copies;
  for (BasicBlock *BB : Blocks) {
    BasicBlock *C = CloneBasicBlock(BB, VMap, ".pow2", &F);
    VMap[BB] = C;
    Copies.push_back(C);
  }
  remapInstructionsInBlocks(Copies, VMap);
  B.CreateCondBr(All, cast<BasicBlock>(VMap[OldEntry]), OldEntry);
  Pow2Test = Entry;

  // log2 of a power-of-two-derived value in the copy, before At.
  DenseMap<Value *, Value *> Log2Of;
  std::function<Value *(Value *, IRBuilder<> &)> Log2 =
      [&](Value *V, IRBuilder<> &IB) -> Value * {
    if (auto *C = dyn_cast<ConstantInt>(V))
      return ConstantInt::get(V->getType(), C->getValue().logBase2());
    if (RootValues.contains(V)) {
      Value *&K = Log2Of[V];
      if (!K) {
        IRBuilder<> EB(&*cast<BasicBlock>(VMap[OldEntry])->getFirstInsertionPt());
        K = EB.CreateBinaryIntrinsic(Intrinsic::cttz, V,
                                     EB.getTrue());
      }
      return K;
    }
    Value *Mapped = VMap.lookup(V);
    if (auto *Ext = dyn_cast<CastInst>(V))
      return IB.CreateZExt(Log2(Ext->getOperand(0), IB), V->getType());
    if (auto *Sel = dyn_cast<SelectInst>(V))
      return IB.CreateSelect(cast<SelectInst>(Mapped)->getCondition(),
                             Log2(Sel->getTrueValue(), IB),
                             Log2(Sel->getFalseValue(), IB));
    // umax(v, 1)
    return Log2(cast<IntrinsicInst>(V)->getArgOperand(0), IB);
  };
  auto Rewrite = [&](BinaryOperator *Orig, unsigned DivisorOp) {
    auto *I = cast<BinaryOperator>(VMap[Orig]);
    IRBuilder<> IB(I);
    Value *X = I->getOperand(1 - DivisorOp);
    Value *D = I->getOperand(DivisorOp);
    Value *K = Log2(Orig->getOperand(DivisorOp), IB);
    Type *T = I->getType();
    unsigned N = T->getIntegerBitWidth();
    Value *Mask = IB.CreateSub(D, ConstantInt::get(T, 1));
    Value *R;
    switch (I->getOpcode()) {
    case Instruction::UDiv:
      R = IB.CreateLShr(X, K);
      break;
    case Instruction::URem:
      R = IB.CreateAnd(X, Mask);
      break;
    case Instruction::SDiv:
    case Instruction::SRem: {
      Value *Bias = IB.CreateAnd(
          IB.CreateAShr(X, ConstantInt::get(T, N - 1)), Mask);
      Value *Biased = IB.CreateAdd(X, Bias);
      R = I->getOpcode() == Instruction::SDiv
              ? IB.CreateAShr(Biased, K)
              : IB.CreateSub(X, IB.CreateAnd(Biased, IB.CreateNeg(D)));
      break;
    }
    default: // Mul
      R = IB.CreateShl(X, K);
      break;
    }
    AGX::replaceAndErase(I, R);
  };
  for (BinaryOperator *Div : Divs)
    Rewrite(Div, 1);
  for (auto [Mul, K] : Muls)
    Rewrite(Mul, K);

  // The copy's tests of the launch values that their range, [1, 2^(n-1)),
  // decides: a front end's guards of its divisions (d == 0, d == -1,
  // d + 1 <u 2), whose selects then fold.
  std::function<std::optional<ConstantRange>(Value *, unsigned)> RangeOf =
      [&](Value *V, unsigned Depth) -> std::optional<ConstantRange> {
    unsigned N = V->getType()->getScalarSizeInBits();
    if (auto *C = dyn_cast<ConstantInt>(V))
      return ConstantRange(C->getValue());
    if (RootValues.contains(V))
      return ConstantRange(APInt(N, 1), APInt::getSignedMinValue(N));
    auto *I = dyn_cast<Instruction>(V);
    if (!I || Depth > 4 || !V->getType()->isIntegerTy())
      return std::nullopt;
    switch (I->getOpcode()) {
    case Instruction::SExt:
    case Instruction::ZExt:
      if (auto R = RangeOf(I->getOperand(0), Depth + 1))
        return I->getOpcode() == Instruction::SExt ? R->signExtend(N)
                                                   : R->zeroExtend(N);
      return std::nullopt;
    case Instruction::Add:
    case Instruction::Sub:
      if (auto A = RangeOf(I->getOperand(0), Depth + 1))
        if (auto B = RangeOf(I->getOperand(1), Depth + 1))
          return I->getOpcode() == Instruction::Add ? A->add(*B)
                                                    : A->sub(*B);
      return std::nullopt;
    default:
      return std::nullopt;
    }
  };
  SmallVector<Instruction *, 32> Worklist;
  for (BasicBlock *C : Copies)
    for (Instruction &I : *C)
      if (auto *Cmp = dyn_cast<ICmpInst>(&I))
        if (auto A = RangeOf(Cmp->getOperand(0), 0))
          if (auto B = RangeOf(Cmp->getOperand(1), 0)) {
            if (A->isSingleElement() && B->isSingleElement())
              continue;
            Value *K = nullptr;
            if (A->icmp(Cmp->getPredicate(), *B))
              K = ConstantInt::getTrue(Cmp->getType());
            else if (A->icmp(Cmp->getInversePredicate(), *B))
              K = ConstantInt::getFalse(Cmp->getType());
            if (K) {
              for (User *U : Cmp->users())
                Worklist.push_back(cast<Instruction>(U));
              Cmp->replaceAllUsesWith(K);
            }
          }
  const DataLayout &DL = F.getDataLayout();
  while (!Worklist.empty()) {
    Instruction *I = Worklist.pop_back_val();
    if (!I->getParent() || isa<PHINode>(I))
      continue;
    if (Value *V = simplifyInstruction(I, DL)) {
      for (User *U : I->users())
        Worklist.push_back(cast<Instruction>(U));
      I->replaceAllUsesWith(V);
    }
  }
  for (BasicBlock *C : Copies)
    for (Instruction &I : make_early_inc_range(*C))
      if (isInstructionTriviallyDead(&I))
        I.eraseFromParent();
  return true;
}

bool AGXCGP::expandDivisions(Function &F, BasicBlock *Pow2Test) {
  // 64-bit divisions whose operands fit in 32 bits (checked at run time, or
  // known) take the 32-bit expansion. Division and remainder of the same
  // operands share one.
  bool Bypassed = false;
  SmallVector<BasicBlock *, 16> Blocks;
  for (BasicBlock &BB : F)
    Blocks.push_back(&BB);
  DenseMap<unsigned, unsigned> BypassWidth = {{64, 32}};
  for (BasicBlock *BB : Blocks)
    Bypassed |= bypassSlowDivision(BB, BypassWidth);

  SmallVector<BinaryOperator *, 8> Worklist;
  for (Instruction &I : instructions(F)) {
    auto *BO = dyn_cast<BinaryOperator>(&I);
    if (BO && BO->getType()->isIntegerTy() && BO->isIntDivRem() &&
        !isCheapDivision(*BO) && BO->getType()->getIntegerBitWidth() <= 64)
      Worklist.push_back(BO);
  }

  // The 32-bit expansions first: they keep the CFG (and the dominator tree
  // of the divisor cache) as it is; the loops of the wider ones do not.
  std::optional<DivisorCache> Divisors;
  SmallVector<BinaryOperator *, 8> Wide;
  // Divisors whose multipliers the launch computes, while the uniforms have
  // room for them (AGXPromoteKernelArgs fills at most 1024 bytes less 20).
  SmallVector<std::pair<unsigned, unsigned>, 4> LaunchDivisors;
  bool Kernel = AGXLaunchDivisors &&
                F.getCallingConv() == CallingConv::AGX_KERNEL;
  if (Kernel) {
    uint64_t Bytes = 20 + 8;
    for (const Argument &A : F.args())
      Bytes += alignTo(F.getDataLayout().getTypeStoreSize(A.getType()), 4);
    Kernel = Bytes + MaxLaunchDivisors * 2 * 12 <= 1024;
  }
  for (BinaryOperator *BO : Worklist) {
    if (BO->getType()->getIntegerBitWidth() <= 16 && AGXNarrowDivisions) {
      // by a constant: the 32-bit division of the extended operands, which
      // instruction selection makes a multiply-high
      if (auto *C = dyn_cast<ConstantInt>(BO->getOperand(1));
          C && !C->isZero()) {
        IRBuilder<> B(BO);
        bool Signed = isSignedDivRem(*BO);
        auto Ext = [&](Value *V) {
          return Signed ? B.CreateSExt(V, B.getInt32Ty())
                        : B.CreateZExt(V, B.getInt32Ty());
        };
        Value *R =
            B.CreateTrunc(B.CreateBinOp(BO->getOpcode(), Ext(BO->getOperand(0)),
                                        Ext(BO->getOperand(1))),
                          BO->getType());
        AGX::replaceAndErase(BO, R);
        continue;
      }
      Value *R = expandDivRem16(*BO);
      AGX::replaceAndErase(BO, R);
      continue;
    }
    if (!BO->getType()->isIntegerTy(32)) {
      Wide.push_back(BO);
      continue;
    }
    auto Src = Kernel ? launchDivisorSource(BO->getOperand(1)) : std::nullopt;
    // max(d, 1) has unsigned values only
    if (Src && Src->second >= 2 && isSignedDivRem(*BO))
      Src = std::nullopt;
    if (Src) {
      bool Known = is_contained(LaunchDivisors, *Src);
      if (Known || LaunchDivisors.size() < MaxLaunchDivisors) {
        if (!Known)
          LaunchDivisors.push_back(*Src);
        Value *R = expandLaunchDivRem32(*BO, Src->first, Src->second);
        AGX::replaceAndErase(BO, R);
        continue;
      }
    }
    if (!Divisors)
      Divisors.emplace(F, Pow2Test);
    Value *R = expandDivRem32(*BO, *Divisors);
    AGX::replaceAndErase(BO, R);
  }
  std::map<std::tuple<BasicBlock *, Value *, Value *, bool>,
           std::pair<Value *, Value *>>
      Expanded64;
  // the expansions a function would have (a division and a remainder of the
  // same operands in one block share one)
  std::set<std::tuple<BasicBlock *, Value *, Value *, bool>> Sites;
  for (BinaryOperator *BO : Wide)
    if (BO->getType()->isIntegerTy(64))
      Sites.insert({BO->getParent(), BO->getOperand(0), BO->getOperand(1),
                    isSignedDivRem(*BO)});
  bool Newton = AGXNewtonDiv64 && Sites.size() <= AGXNewtonDiv64Max;
  // The long case of a 64-bit division under a test that its operands fit
  // in 32 bits (a front end's (a | b) < 2^32, or the bypass's (a | b) &
  // ~0xffffffff == 0) is the rare one: the outermost such test on the
  // division's chain of single predecessors is marked likely to fit, so that
  // AGXColdRegions moves the long case out of line (a skip not taken). Where
  // the operands rarely fit, one more taken jump is little beside the long
  // division. (Not an inner test: under an outer one that failed, the inner
  // one's fast case is not the common one.)
  if (AGXDiv64FitsLikely)
    for (BinaryOperator *BO : Wide) {
      if (!BO->getType()->isIntegerTy(64))
        continue;
      using namespace PatternMatch;
      auto FitsTest = [](Value *C) {
        return match(C, m_SpecificICmp(ICmpInst::ICMP_ULT, m_Or(m_Value(), m_Value()),
                                       m_SpecificInt(uint64_t(1) << 32))) ||
               match(C, m_SpecificICmp(
                            ICmpInst::ICMP_EQ,
                            m_And(m_Value(), m_SpecificInt(0xffffffff00000000ULL)),
                            m_Zero()));
      };
      CondBrInst *Outer = nullptr;
      bool OuterFitsSide = false;
      BasicBlock *Cur = BO->getParent();
      for (unsigned Depth = 0; Depth < 4; ++Depth) {
        BasicBlock *Pred = Cur->getSinglePredecessor();
        if (!Pred)
          break;
        if (auto *Br = dyn_cast<CondBrInst>(Pred->getTerminator());
            Br && FitsTest(Br->getCondition()) &&
            Br->getSuccessor(0) != Br->getSuccessor(1)) {
          Outer = Br;
          OuterFitsSide = Br->getSuccessor(0) == Cur;
        }
        Cur = Pred;
      }
      // the division on the side where the operands do not fit
      if (Outer && !OuterFitsSide && !Outer->hasMetadata(LLVMContext::MD_prof))
        Outer->setMetadata(LLVMContext::MD_prof,
                           MDBuilder(BO->getContext()).createLikelyBranchWeights());
    }
  for (BinaryOperator *BO : Wide) {
    bool IsRem = isRemainder(*BO);
    bool Is64 = BO->getType()->getIntegerBitWidth() > 32;
    if (Newton && BO->getType()->isIntegerTy(64)) {
      // The 64-bit case of a bypassed division (operands that do not fit in
      // 32 bits) is the rare one: unlikely, so that block placement moves it
      // out of the fast path's way.
      if (BasicBlock *Pred = BO->getParent()->getSinglePredecessor())
        if (auto *Br = dyn_cast<CondBrInst>(Pred->getTerminator());
            Br && !Br->hasMetadata(LLVMContext::MD_prof)) {
          MDBuilder MDB(BO->getContext());
          Br->setMetadata(LLVMContext::MD_prof,
                          Br->getSuccessor(0) == BO->getParent()
                              ? MDB.createUnlikelyBranchWeights()
                              : MDB.createLikelyBranchWeights());
        }
      // a division or remainder of the same operands earlier in the block
      // (bypassSlowDivision puts them together) reuses its expansion
      auto Key = std::make_tuple(BO->getParent(), BO->getOperand(0),
                                 BO->getOperand(1), isSignedDivRem(*BO));
      auto It = Expanded64.find(Key);
      std::pair<Value *, Value *> QR =
          It != Expanded64.end() ? It->second : expandDivRem64(*BO);
      Expanded64[Key] = QR;
      Value *R = IsRem ? QR.second : QR.first;
      AGX::replaceAndErase(BO, R);
      continue;
    }
    if (IsRem)
      Is64 ? expandRemainderUpTo64Bits(BO) : expandRemainderUpTo32Bits(BO);
    else
      Is64 ? expandDivisionUpTo64Bits(BO) : expandDivisionUpTo32Bits(BO);
  }
  return Bypassed || !Worklist.empty();
}

static cl::opt<bool> AGXStrideRemainders(
    "agx-stride-remainders", cl::init(true), cl::Hidden,
    cl::desc("Remainders by 2^k of an induction stepped by a multiple of 2^k "
             "as the loop-invariant remainder of its start"));

/// A loop over a tile by the threadgroup (for (l = tid; l < n; l += 256):
/// column l % 16) takes the remainder by 2^k of an induction X = {S, +, t}
/// whose step 2^k divides. That remainder (X & (2^k - 1), X - (X & -2^k),
/// urem X, 2^k) is S's in every iteration, whatever the wrap-around (the
/// step only adds multiples of 2^k): it is computed once, before the loop.
/// (The quotient as an induction of its own, {S >> k, +, t >> k}, cost
/// sgemm_reg4x4 six registers and tput: L15-E249.)
bool AGXCGP::strideDivisions(Function &F) {
  using namespace PatternMatch;
  if (!AGXStrideRemainders)
    return false;
  DominatorTree DT(F);
  LoopInfo LI(DT);
  if (LI.empty())
    return false;
  OwnScalarEvolution OwnSE(F, DT, LI);
  ScalarEvolution &SE = OwnSE.SE;
  struct Rewrite {
    Instruction *I;
    unsigned K;
    const SCEVAddRecExpr *AR;
  };
  SmallVector<Rewrite, 8> Work;
  for (Instruction &I : instructions(F)) {
    if (!I.getType()->isIntegerTy() || !LI.getLoopFor(I.getParent()))
      continue;
    Value *X, *Y;
    const APInt *C;
    unsigned W = I.getType()->getIntegerBitWidth(), K;
    if (match(&I, m_And(m_Value(X), m_APInt(C))) && C->isMask())
      K = C->countr_one();
    else if (match(&I, m_URem(m_Value(X), m_APInt(C))) && C->isPowerOf2())
      K = C->logBase2();
    else if (match(&I, m_Sub(m_Value(X), m_And(m_Value(Y), m_APInt(C)))) &&
             C->isNegatedPowerOf2() && SE.isSCEVable(X->getType()) &&
             SE.getSCEV(X) == SE.getSCEV(Y))
      K = C->countr_zero();
    else
      continue;
    if (!K || K >= W || !SE.isSCEVable(X->getType()))
      continue;
    auto *AR = dyn_cast<SCEVAddRecExpr>(SE.getSCEV(X));
    if (!AR || !AR->isAffine() || !AR->getLoop()->contains(&I))
      continue;
    // (a loop entered from a branch gets the preheader loop-simplify gives)
    Loop *L = const_cast<Loop *>(AR->getLoop());
    if (!L->getLoopPreheader() &&
        !InsertPreheaderForLoop(L, &DT, &LI, nullptr, false))
      continue;
    auto *T = dyn_cast<SCEVConstant>(AR->getStepRecurrence(SE));
    if (!T || T->getAPInt().isZero() || T->getAPInt().countr_zero() < K)
      continue;
    Work.push_back({&I, K, AR});
  }
  if (Work.empty())
    return false;
  SCEVExpander Exp(SE, "agx.stride");
  bool Changed = false;
  for (const Rewrite &R : Work) {
    Instruction *Pre = R.AR->getLoop()->getLoopPreheader()->getTerminator();
    if (!Exp.isSafeToExpandAt(R.AR->getStart(), Pre))
      continue;
    Type *Ty = R.I->getType();
    Value *S = Exp.expandCodeFor(R.AR->getStart(), Ty, Pre);
    Value *New = IRBuilder<>(Pre).CreateAnd(
        S, APInt::getLowBitsSet(Ty->getIntegerBitWidth(), R.K));
    R.I->replaceAllUsesWith(New);
    New->takeName(R.I);
    Changed = true;
  }
  for (const Rewrite &R : Work)
    if (R.I->use_empty())
      RecursivelyDeleteTriviallyDeadInstructions(R.I);
  return Changed;
}

static cl::opt<bool> AGXNonNegXorDivisions(
    "agx-nonneg-xor-divisions", cl::init(true), cl::Hidden,
    cl::desc("sdiv of x ^ (x >>s (w - 1)) by a positive constant as the "
             "udiv of its low w - 1 bits"));

/// sdiv (x ^ (x >>s (w - 1))), c for c > 0 (a floor division's dividend,
/// ~x for negative x, as opt makes MLIR's affine floordiv): the dividend's
/// sign bit is 0, so it is udiv (v & (2^(w-1) - 1)), c, whose known zero top
/// bit lets the unsigned magic multiply go without the signed quotient's
/// rounding correction (one and against the correction's three) (L15-E292).
bool AGXCGP::nonNegXorDivisions(Function &F) {
  if (!AGXNonNegXorDivisions)
    return false;
  using namespace PatternMatch;
  bool Changed = false;
  for (Instruction &I : make_early_inc_range(instructions(F))) {
    Value *V, *X;
    const APInt *C, *Sh;
    if (!match(&I, m_SDiv(m_Value(V), m_APInt(C))) || !C->isStrictlyPositive() ||
        C->isPowerOf2() || !I.getType()->isIntegerTy(32))
      continue;
    unsigned W = I.getType()->getScalarSizeInBits();
    if (!match(V, m_c_Xor(m_AShr(m_Value(X), m_APInt(Sh)), m_Deferred(X))) ||
        *Sh != W - 1)
      continue;
    IRBuilder<> B(&I);
    Value *M = B.CreateAnd(V, APInt::getSignedMaxValue(W));
    Value *R = B.CreateUDiv(M, I.getOperand(1));
    AGX::replaceAndErase(&I, R);
    Changed = true;
  }
  return Changed;
}

static cl::opt<bool> AGXFloorModulos(
    "agx-floor-modulos", cl::init(true), cl::Hidden,
    cl::desc("the floor modulo of srem by a positive constant through the "
             "unsigned floor division"));

/// r < 0 ? r + c : r for r = srem x, c (c > 0 not a power of two; MLIR's
/// affine mod): x - c * floor(x / c), the floor quotient s ^ ((x ^ s) / c)
/// with the non-negative x ^ s divided unsigned (E292), x frozen: the
/// unsigned magic multiply instead of the signed one's correction, and no
/// select (L15-E294).
bool AGXCGP::floorModulos(Function &F) {
  if (!AGXFloorModulos)
    return false;
  using namespace PatternMatch;
  bool Changed = false;
  for (Instruction &I : make_early_inc_range(instructions(F))) {
    Value *R, *X;
    const APInt *C, *C2;
    if (!I.getType()->isIntegerTy(32) ||
        !match(&I, m_Select(m_SpecificICmp(ICmpInst::ICMP_SLT, m_Value(R),
                                           m_Zero()),
                            m_Add(m_Deferred(R), m_APInt(C2)),
                            m_Deferred(R))) ||
        !match(R, m_SRem(m_Value(X), m_APInt(C))) || *C != *C2 ||
        !C->isStrictlyPositive() || C->isPowerOf2())
      continue;
    IRBuilder<> B(&I);
    Value *Xf = B.CreateFreeze(X);
    Value *S = B.CreateAShr(Xf, 31);
    Value *Q = B.CreateUDiv(
        B.CreateAnd(B.CreateXor(Xf, S), APInt::getSignedMaxValue(32)),
        ConstantInt::get(I.getType(), *C));
    Value *M = B.CreateSub(
        Xf, B.CreateMul(B.CreateXor(Q, S), ConstantInt::get(I.getType(), *C)));
    AGX::replaceAndErase(&I, M);
    RecursivelyDeleteTriviallyDeadInstructions(R);
    Changed = true;
  }
  return Changed;
}
