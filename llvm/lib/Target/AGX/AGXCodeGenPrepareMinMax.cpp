//===-- AGXCodeGenPrepareMinMax.cpp - AGX min / max and NaN handling ------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Min / max and NaN handling for AGXCodeGenPrepare: NaN tests of values that
// are never NaN, min / max whose zero sign nothing reads, deferred min / max
// reductions, the exponentials of an online softmax, the clamps and selects of
// saturating conversions, and relu's zero select.
//
//===----------------------------------------------------------------------===//

#include "AGX.h"
#include "AGXCodeGenPrepare.h"
#include "llvm/ADT/GenericUniformityImpl.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DiagnosticInfo.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/IntrinsicsAGX.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/IR/ValueHandle.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/KnownFPClass.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/Local.h"
#include "llvm/Transforms/Utils/ValueMapper.h"
#include <cmath>
#include <set>
#include <tuple>

using namespace llvm;
using namespace llvm::AGXCGP;

static cl::opt<bool> AGXConvertedMinMaxNum(
    "agx-converted-minmax-num", cl::init(true), cl::Hidden,
    cl::desc("maximum / minimum whose only use is a float-to-integer "
             "conversion (or another such) as maxnum / minnum"));

/// fptosi / fptoui (maximum(a, b)) is fpto[su]i (maxnum(a, b)), and minimum
/// likewise, through a chain of single-use maximums and minimums: where no
/// operand is a NaN they are the same up to a zero's sign, which converts to
/// 0 either way, and where one is, the maximum's NaN made the conversion
/// poison. The NaN select of the maximum goes, and satConvertClamps sees the
/// maxnum / minnum clamps it takes (L15-E281). So does a select of a NaN
/// constant into the conversion.
bool AGXCGP::convertedMinMaxNum(Function &F) {
  if (!AGXConvertedMinMaxNum)
    return false;
  using namespace PatternMatch;
  SmallVector<Instruction *, 8> Work;
  for (Instruction &I : instructions(F))
    if (isa<FPToSIInst, FPToUIInst>(I))
      Work.push_back(&I);
  bool Changed = false;
  while (!Work.empty()) {
    Instruction *User = Work.pop_back_val();
    // A select of a NaN constant into the conversion (MLIR's maximumf: a
    // maxnum and a select of a NaN where an operand is one): the other arm,
    // the NaN's conversion being poison.
    if (isa<FPToSIInst, FPToUIInst>(User)) {
      const APFloat *K;
      Value *V;
      while (true) {
        Value *X = User->getOperand(0);
        if (match(X, m_Select(m_Value(), m_APFloat(K), m_Value(V))) &&
            K->isNaN())
          ;
        else if (match(X, m_Select(m_Value(), m_Value(V), m_APFloat(K))) &&
                 K->isNaN())
          ;
        else
          break;
        User->setOperand(0, V);
        RecursivelyDeleteTriviallyDeadInstructions(X);
        Changed = true;
      }
    }
    for (Use &U : User->operands()) {
      auto *II = dyn_cast<IntrinsicInst>(U.get());
      if (!II || !II->hasOneUse())
        continue;
      Intrinsic::ID ID = II->getIntrinsicID();
      if (ID != Intrinsic::maximum && ID != Intrinsic::minimum)
        continue;
      IRBuilder<> B(II);
      B.setFastMathFlags(II->getFastMathFlags());
      auto *R = cast<Instruction>(B.CreateBinaryIntrinsic(
          ID == Intrinsic::maximum ? Intrinsic::maxnum : Intrinsic::minnum,
          II->getArgOperand(0), II->getArgOperand(1)));
      AGX::replaceAndErase(II, R);
      Work.push_back(R);
      Changed = true;
    }
  }
  return Changed;
}

static cl::opt<bool> AGXSatConvertSelects(
    "agx-sat-convert-selects", cl::init(true), cl::Hidden,
    cl::desc("A conversion to an integer with its out-of-range and NaN "
             "results selected (a saturating conversion expanded for a "
             "target without one, as the AIR writer does) as the saturating "
             "conversion"));

/// The AIR writer expands fpto[su]i.sat for Metal (AIRLegalizeUnsupportedIR)
/// as select(x uno x, 0, select(x > hi, MAX, select(x <u lo, MIN,
/// fpto[su]i x))), lo and hi the type's limits rounded toward zero; -O3
/// makes the inner select fpto[su]i (select(x > lo, x, lo)). Either is the
/// saturating conversion (NaN 0, above hi MAX, below lo MIN), which AGX's
/// conversions are in hardware: one convert instead of three compare-selects.
bool AGXCGP::satConvertSelects(Function &F) {
  if (!AGXSatConvertSelects)
    return false;
  using namespace PatternMatch;
  SmallVector<SelectInst *, 8> Work;
  for (Instruction &I : instructions(F))
    if (auto *S = dyn_cast<SelectInst>(&I);
        S && S->getType()->isIntegerTy() && isa<FCmpInst>(S->getCondition()))
      Work.push_back(S);
  bool Changed = false;
  for (SelectInst *S : Work) {
    // NaN: select(x uno k, 0, r), k x or a non-NaN constant.
    Value *X, *K, *R1;
    CmpPredicate P;
    if (!match(S, m_Select(m_FCmp(P, m_Value(X), m_Value(K)), m_Zero(),
                           m_Value(R1))) ||
        P != FCmpInst::FCMP_UNO ||
        !(X->getType()->isFloatTy() || X->getType()->isHalfTy()))
      continue;
    const APFloat *KC;
    if (K != X && !(match(K, m_APFloat(KC)) && !KC->isNaN()))
      continue;
    // Above hi: select(x > hi, MAX, r0).
    const APFloat *Hi, *Lo;
    const APInt *MaxI, *MinI;
    Value *R0;
    if (!match(R1, m_Select(m_SpecificFCmp(FCmpInst::FCMP_OGT, m_Specific(X),
                                           m_APFloat(Hi)),
                            m_APInt(MaxI), m_Value(R0))))
      continue;
    // Below lo: select(x <u lo, MIN, conv x) or conv(select(x > lo, x, lo)).
    Value *Conv;
    if (match(R0, m_Select(m_SpecificFCmp(FCmpInst::FCMP_ULT, m_Specific(X),
                                          m_APFloat(Lo)),
                           m_APInt(MinI), m_Value(Conv)))) {
      if (!match(Conv, m_FPToSI(m_Specific(X))) &&
          !match(Conv, m_FPToUI(m_Specific(X))))
        continue;
    } else if (match(R0, m_FPToSI(m_Value())) || match(R0, m_FPToUI(m_Value()))) {
      Conv = R0;
      if (!match(cast<Instruction>(R0)->getOperand(0),
                 m_Select(m_SpecificFCmp(FCmpInst::FCMP_OGT, m_Specific(X),
                                         m_APFloat(Lo)),
                          m_Specific(X), m_APFloat(Lo))))
        continue;
      MinI = nullptr;
    } else {
      continue;
    }
    bool Signed = isa<FPToSIInst>(Conv);
    Type *IT = S->getType();
    unsigned W = IT->getScalarSizeInBits();
    APInt Min = Signed ? APInt::getSignedMinValue(W) : APInt::getMinValue(W);
    APInt Max = Signed ? APInt::getSignedMaxValue(W) : APInt::getMaxValue(W);
    const fltSemantics &Sem = X->getType()->getFltSemantics();
    APFloat MinF(Sem), MaxF(Sem);
    MinF.convertFromAPInt(Min, Signed, APFloat::rmTowardZero);
    MaxF.convertFromAPInt(Max, Signed, APFloat::rmTowardZero);
    if (*MaxI != Max || (MinI && *MinI != Min) ||
        Hi->compare(MaxF) != APFloat::cmpEqual ||
        Lo->compare(MinF) != APFloat::cmpEqual)
      continue;
    IRBuilder<> B(S);
    Value *Sat = B.CreateIntrinsic(
        Signed ? Intrinsic::fptosi_sat : Intrinsic::fptoui_sat,
        {IT, X->getType()}, {X});
    Sat->takeName(S);
    S->replaceAllUsesWith(Sat);
    RecursivelyDeleteTriviallyDeadInstructions(S);
    Changed = true;
  }
  return Changed;
}

static cl::opt<bool> AGXSatConvertClampSelects(
    "agx-sat-convert-clamp-selects", cl::init(true), cl::Hidden,
    cl::desc("a float clamped to an 8- or 16-bit integer's range by "
             "compare-selects and converted to i32 as the saturating "
             "conversion to the narrow type, extended"));

/// A narrowing conversion written out with selects (ZLUDA's cvt helpers,
/// cvt.rzi.s16.f32 say):
///   y = select(x ole LO, LO, x); z = select(x ult HI, y, HI);
///   c = fpto[su]i z to i32
/// (y just x where x is never below 0) with LO / HI an 8- or 16-bit type's
/// limits is [sz]ext (fpto[su]i.sat x):
/// in range the truncation, at or past a bound the bound, and NaN (poison
/// before) 0. Then:
/// - an x of select(is.fpclass(v, zero|subnormal), 0, v) is v (those
///   truncate to 0 anyway);
/// - a select(x uno 0, 0, r), r built from c by and / shl / lshr with
///   constants, is r (c is 0 for NaN now).
/// The narrow saturating conversion is one convert on AGX, and its sext /
/// and / shift chain folds with the byte packing around it.
bool AGXCGP::satConvertClampSelects(Function &F) {
  if (!AGXSatConvertClampSelects)
    return false;
  using namespace PatternMatch;
  SmallVector<CastInst *, 8> Work;
  for (Instruction &I : instructions(F))
    if (isa<FPToSIInst, FPToUIInst>(I) && I.getType()->isIntegerTy(32) &&
        I.getOperand(0)->getType()->isFloatTy())
      Work.push_back(cast<CastInst>(&I));
  bool Changed = false;
  for (CastInst *C : Work) {
    Value *X, *Y;
    const APFloat *Hi, *Hi2, *Lo, *Lo2;
    if (!match(C->getOperand(0),
               m_Select(m_SpecificFCmp(FCmpInst::FCMP_ULT, m_Value(X),
                                       m_APFloat(Hi)),
                        m_Value(Y), m_APFloat(Hi2))) ||
        Hi->compare(*Hi2) != APFloat::cmpEqual)
      continue;
    // (the lower bound gone where x is never below 0, as the IR passes
    // leave it for a sum of converted bytes)
    std::optional<double> L;
    if (match(Y, m_Select(m_SpecificFCmp(FCmpInst::FCMP_OLE, m_Specific(X),
                                         m_APFloat(Lo)),
                          m_APFloat(Lo2), m_Specific(X)))) {
      if (Lo->compare(*Lo2) != APFloat::cmpEqual)
        continue;
      L = Lo->convertToDouble();
    } else if (Y != X ||
               !computeKnownFPClass(X, fcAllFlags,
                                    SimplifyQuery(F.getDataLayout()))
                    .cannotBeOrderedLessThanZero()) {
      continue;
    }
    double H = Hi->convertToDouble();
    unsigned W;
    bool Signed;
    if (H == 127.0 && L.value_or(-128.0) == -128.0)
      W = 8, Signed = true;
    else if (H == 32767.0 && L.value_or(-32768.0) == -32768.0)
      W = 16, Signed = true;
    else if (H == 255.0 && L.value_or(0.0) == 0.0)
      W = 8, Signed = false;
    else if (H == 65535.0 && L.value_or(0.0) == 0.0)
      W = 16, Signed = false;
    else
      continue;
    // (an fptoui of the signed range's negative results is poison; an
    // fptosi of the unsigned range's is the same value)
    if (isa<FPToUIInst>(C) && Signed)
      continue;
    Value *V = X;
    if (auto *XS = dyn_cast<SelectInst>(X)) {
      Value *Src;
      const APFloat *Z;
      uint64_t Mask = fcZero | fcSubnormal;
      if (match(XS, m_Select(m_Intrinsic<Intrinsic::is_fpclass>(m_Value(Src),
                                                                m_Value()),
                             m_APFloat(Z), m_Deferred(Src))) &&
          Z->isZero()) {
        auto *Cls = cast<ConstantInt>(
            cast<IntrinsicInst>(XS->getCondition())->getArgOperand(1));
        if ((Cls->getZExtValue() & ~Mask) == 0)
          V = Src;
      }
    }
    IRBuilder<> B(C);
    Type *NT = B.getIntNTy(W);
    Value *Sat = B.CreateIntrinsic(
        Signed ? Intrinsic::fptosi_sat : Intrinsic::fptoui_sat,
        {NT, V->getType()}, {V});
    Value *R = Signed ? B.CreateSExt(Sat, C->getType())
                      : B.CreateZExt(Sat, C->getType());
    R->takeName(C);
    C->replaceAllUsesWith(R);
    Value *Clamp = C->getOperand(0);
    C->eraseFromParent();
    WeakTrackingVH XH(X);
    RecursivelyDeleteTriviallyDeadInstructions(Clamp);
    Changed = true;
    // select(x uno 0, 0, r): r is 0 for a NaN x now when r is made from
    // the conversion by and / shl / lshr with constants.
    SmallVector<SelectInst *, 4> Sels;
    if (XH)
      for (User *U : X->users())
        if (auto *Cmp = dyn_cast<FCmpInst>(U);
            Cmp && Cmp->getPredicate() == FCmpInst::FCMP_UNO &&
            match(Cmp->getOperand(1), m_AnyZeroFP()))
          for (User *CU : Cmp->users())
            if (auto *S = dyn_cast<SelectInst>(CU);
                S && S->getCondition() == Cmp &&
                match(S->getTrueValue(), m_Zero()))
              Sels.push_back(S);
    for (SelectInst *S : Sels) {
      Value *Cur = S->getFalseValue();
      for (Value *Op; Cur != R;) {
        if (!match(Cur, m_CombineOr(m_And(m_Value(Op), m_ConstantInt()),
                                    m_CombineOr(m_Shl(m_Value(Op), m_ConstantInt()),
                                                m_LShr(m_Value(Op), m_ConstantInt())))))
          break;
        Cur = Op;
      }
      if (Cur != R)
        continue;
      S->replaceAllUsesWith(S->getFalseValue());
      RecursivelyDeleteTriviallyDeadInstructions(S);
    }
    if (XH)
      RecursivelyDeleteTriviallyDeadInstructions(XH);
  }
  return Changed;
}

/// maxnum or maximumnum (X, K).
template <typename XTy, typename KTy>
static auto m_MaxNumLike(const XTy &X, const KTy &K) {
  return PatternMatch::m_CombineOr(
      PatternMatch::m_Intrinsic<Intrinsic::maxnum>(X, K),
      PatternMatch::m_Intrinsic<Intrinsic::maximumnum>(X, K));
}

/// minnum or minimumnum (X, K).
template <typename XTy, typename KTy>
static auto m_MinNumLike(const XTy &X, const KTy &K) {
  return PatternMatch::m_CombineOr(
      PatternMatch::m_Intrinsic<Intrinsic::minnum>(X, K),
      PatternMatch::m_Intrinsic<Intrinsic::minimumnum>(X, K));
}

static cl::opt<bool> AGXSatConvertClamps(
    "agx-sat-convert-clamps", cl::init(true), cl::Hidden,
    cl::desc("a float clamped above at an 8- or 16-bit integer's maximum and "
             "converted to it as the saturating conversion of the unclamped "
             "value"));

/// fptosi / fptoui (minnum(y, h)) to i8 / i16, h at least the type's
/// maximum and y never NaN, is fpto[su]i.sat(y): above the maximum the
/// conversion was poison (h above it) or the maximum (h equal), which the
/// saturation gives, and below it the truncation commutes with the bound.
/// The conversions saturate in hardware (B27): the bound goes (quant_i8's
/// clamp to [-127, 127] keeps only its lower half).
bool AGXCGP::satConvertClamps(Function &F) {
  if (!AGXSatConvertClamps)
    return false;
  using namespace PatternMatch;
  SmallVector<CastInst *, 8> Work;
  for (Instruction &I : instructions(F))
    if (isa<FPToSIInst, FPToUIInst>(I))
      Work.push_back(cast<CastInst>(&I));
  bool Changed = false;
  for (CastInst *C : Work) {
    Type *IT = C->getType();
    unsigned W = IT->getScalarSizeInBits();
    if (W != 8 && W != 16)
      continue;
    bool Signed = isa<FPToSIInst>(C);
    Value *Y;
    const APFloat *H;
    if (!match(C->getOperand(0), m_MinNumLike(m_Value(Y), m_APFloat(H))))
      continue;
    double Max = Signed ? double((1u << (W - 1)) - 1) : double((1u << W) - 1);
    if (H->isNaN() || H->convertToDouble() < Max)
      continue;
    // y never NaN: a maxnum / maximumnum with a non-NaN constant, or what
    // ValueTracking proves (sums of products of converted integers, say).
    const APFloat *L;
    if (!(match(Y, m_MaxNumLike(m_Value(), m_APFloat(L))) && !L->isNaN()) &&
        !isKnownNeverNaN(Y, SimplifyQuery(F.getDataLayout())))
      continue;
    IRBuilder<> B(C);
    Value *R = B.CreateIntrinsic(
        Signed ? Intrinsic::fptosi_sat : Intrinsic::fptoui_sat,
        {IT, Y->getType()}, {Y});
    C->replaceAllUsesWith(R);
    C->eraseFromParent();
    Changed = true;
  }
  // A saturating conversion's own bounds: fptoui.sat (maxnum(m, l)), l <= 0,
  // is fptoui.sat (m) for every m (a NaN m gives l, converted to 0, as the
  // conversion gives NaN); fptosi.sat (maxnum(m, l)), l at most the type's
  // minimum, and fpto[su]i.sat (minnum(m, h)), h at least its maximum, are
  // the conversion of m where m is never NaN (a maxnum / minnum with a
  // non-NaN constant).
  auto NeverNaN = [&](Value *V) {
    const APFloat *K;
    return (match(V, m_CombineOr(m_MaxNumLike(m_Value(), m_APFloat(K)),
                                 m_MinNumLike(m_Value(), m_APFloat(K)))) &&
            !K->isNaN()) ||
           isKnownNeverNaN(V, SimplifyQuery(F.getDataLayout()));
  };
  SmallVector<IntrinsicInst *, 8> Sats;
  for (Instruction &I : instructions(F))
    if (auto *II = dyn_cast<IntrinsicInst>(&I);
        II && (II->getIntrinsicID() == Intrinsic::fptosi_sat ||
               II->getIntrinsicID() == Intrinsic::fptoui_sat))
      Sats.push_back(II);
  for (IntrinsicInst *II : Sats) {
    bool Signed = II->getIntrinsicID() == Intrinsic::fptosi_sat;
    unsigned W = II->getType()->getScalarSizeInBits();
    if (W > 32)
      continue;
    double Max = Signed ? double((uint64_t(1) << (W - 1)) - 1)
                        : double((uint64_t(1) << W) - 1);
    double Min = Signed ? -double(uint64_t(1) << (W - 1)) : 0.0;
    for (unsigned Round = 0; Round < 2; ++Round) {
      Value *X = II->getArgOperand(0), *M;
      const APFloat *K;
      bool Drop = false;
      if (match(X, m_MaxNumLike(m_Value(M), m_APFloat(K))) && !K->isNaN() &&
          K->convertToDouble() <= Min)
        Drop = !Signed || NeverNaN(M);
      else if (match(X, m_MinNumLike(m_Value(M), m_APFloat(K))) &&
               !K->isNaN() && K->convertToDouble() >= Max)
        Drop = NeverNaN(M);
      if (!Drop)
        break;
      II->setArgOperand(0, M);
      Changed = true;
    }
  }
  return Changed;
}

static cl::opt<bool> AGXReluZeroSelects(
    "agx-relu-zero-selects", cl::init(true), cl::Hidden,
    cl::desc("maximum(x, +0)'s portable zero select dropped where maxnum(x, "
             "+0) is x > 0 ? x : +0"));

/// AIR has no maximum: the portable lowering of MLIR's arith.maximumf(x, 0)
/// (relu) is maxnum(x, +0), then select(x == 0, +0, ...) for -0 (maxnum may
/// give either zero) and the NaN select. maxnum(x, +0) as x > 0 ? x : +0
/// (one fcmpsel, as it is lowered anyway) is +0 wherever x == 0, and so is
/// a minnum of it with a constant above zero (relu6's min(..., 6)): the
/// zero select's arms then agree and it goes (L15-E399).
bool AGXCGP::reluZeroSelects(Function &F) {
  if (!AGXReluZeroSelects)
    return false;
  using namespace PatternMatch;
  SmallVector<SelectInst *, 8> Selects;
  for (Instruction &I : instructions(F))
    if (auto *Sel = dyn_cast<SelectInst>(&I);
        Sel && Sel->getType()->isFPOrFPVectorTy() &&
        match(Sel->getTrueValue(), m_PosZeroFP()))
      Selects.push_back(Sel);
  bool Changed = false;
  for (SelectInst *Sel : Selects) {
    Value *X;
    if (!match(Sel->getCondition(),
               m_SpecificFCmp(FCmpInst::FCMP_OEQ, m_Value(X), m_AnyZeroFP())))
      continue;
    // M = maxnum(x, +0), or minnum(M, c), c > 0
    Value *M = Sel->getFalseValue(), *Max = M;
    const APFloat *C;
    if (match(M, m_Intrinsic<Intrinsic::minnum>(m_Value(Max), m_APFloat(C))) ||
        match(M, m_Intrinsic<Intrinsic::minnum>(m_APFloat(C), m_Value(Max)))) {
      if (C->isNegative() || C->isZero() || C->isNaN())
        continue;
    }
    auto *MaxI = dyn_cast<IntrinsicInst>(Max);
    if (!MaxI || MaxI->getIntrinsicID() != Intrinsic::maxnum)
      continue;
    Value *A = MaxI->getArgOperand(0), *B = MaxI->getArgOperand(1);
    if (!match(B, m_PosZeroFP()))
      std::swap(A, B);
    if (A != X || !match(B, m_PosZeroFP()))
      continue;
    // the max as the select (once for all its users: any is allowed), of
    // x frozen (it is used twice; alive2: an undef x otherwise)
    IRBuilder<> IB(MaxI);
    Value *FA = IB.CreateFreeze(A);
    Value *Gt = IB.CreateFCmpOGT(FA, B);
    Value *NewMax = IB.CreateSelect(Gt, FA, B);
    AGX::replaceAndErase(MaxI, NewMax);
    Sel->replaceAllUsesWith(Sel->getFalseValue());
    Sel->eraseFromParent();
    Changed = true;
  }
  return Changed;
}

static cl::opt<bool> AGXNeverNaNTests(
    "agx-never-nan-tests", cl::init(true), cl::Hidden,
    cl::desc("Fold NaN tests of values no execution makes a NaN (a running "
             "maximumnum from a number, through its loop's phi)"));

namespace {
/// V is never a NaN, given that the phis in Assumed are not: a number
/// constant; maximumnum / minimumnum with an operand never a NaN (they give
/// a NaN only where both are); canonicalize, fneg, fabs or copysign of one;
/// a select on a NaN test of values never a NaN whose picked arm is; a
/// select or phi all of whose values are; or what value tracking knows. A
/// phi is assumed while its values are checked: every value a phi takes
/// was computed before, so if no value of the set's phis is a NaN where
/// those phis' are not, none ever is. Proven values are remembered until an
/// assumption fails (an unrolled running maximum is a chain of eight
/// maximumnums and selects, each select's test reading the value before).
struct NeverNaN {
  const SimplifyQuery &Q;
  SmallPtrSet<PHINode *, 8> Assumed;
  SmallPtrSet<Value *, 32> Proven;
  unsigned Budget = 256;
  explicit NeverNaN(const SimplifyQuery &Q) : Q(Q) {}

  bool operator()(Value *V) {
    if (Proven.contains(V))
      return true;
    if (!Budget || !V->getType()->isFPOrFPVectorTy())
      return false;
    --Budget;
    if (!check(V))
      return false;
    Proven.insert(V);
    return true;
  }

  bool check(Value *V) {
    using namespace PatternMatch;
    NeverNaN &N = *this;
    if (auto *C = dyn_cast<ConstantFP>(V))
      return !C->isNaN();
    if (auto *P = dyn_cast<PHINode>(V)) {
      if (Assumed.contains(P))
        return true;
      Assumed.insert(P);
      for (Value *In : P->incoming_values())
        if (!N(In)) {
          Assumed.erase(P);
          Proven.clear();
          return false;
        }
      return true;
    }
    if (auto *II = dyn_cast<IntrinsicInst>(V)) {
      switch (II->getIntrinsicID()) {
      case Intrinsic::maximumnum:
      case Intrinsic::minimumnum:
        return N(II->getArgOperand(0)) || N(II->getArgOperand(1));
      case Intrinsic::canonicalize:
      case Intrinsic::fabs:
      case Intrinsic::copysign:
        return N(II->getArgOperand(0));
      default:
        break;
      }
    }
    if (auto *U = dyn_cast<UnaryOperator>(V);
        U && U->getOpcode() == Instruction::FNeg)
      return N(U->getOperand(0));
    if (auto *Sel = dyn_cast<SelectInst>(V)) {
      Value *X, *Y;
      CmpPredicate Pred;
      // on a NaN test of values never a NaN: the arm it picks (as
      // select(uno x, NaN, x), the default NaN where x is one, and what
      // InstCombine makes of a maximumnum of it, select(uno x, y,
      // maximumnum(x, y)))
      if (match(Sel->getCondition(), m_FCmp(Pred, m_Value(X), m_Value(Y))) &&
          (Pred == FCmpInst::FCMP_UNO || Pred == FCmpInst::FCMP_ORD) &&
          N(X) && (Y == X || N(Y)))
        return N(Pred == FCmpInst::FCMP_UNO ? Sel->getFalseValue()
                                            : Sel->getTrueValue());
      return N(Sel->getTrueValue()) && N(Sel->getFalseValue());
    }
    return isKnownNeverNaN(V,
                           Q.getWithInstruction(dyn_cast<Instruction>(V)));
  }
};
} // namespace

/// fcmp uno / ord of values that are never a NaN (NeverNaN): false / true,
/// and the selects on them their arm. The PTX front end's max.f32 is
/// maximumnum then a select of the default NaN where it is one: in a loop's
/// running maximum from a number (softmax_online, attn_decode) it never is
/// (L15-E388).
bool AGXCGP::foldNeverNaNTests(Function &F) {
  if (!AGXNeverNaNTests)
    return false;
  SimplifyQuery Q(F.getDataLayout());
  SmallVector<FCmpInst *, 8> Tests;
  for (Instruction &I : instructions(F))
    if (auto *C = dyn_cast<FCmpInst>(&I);
        C && (C->getPredicate() == FCmpInst::FCMP_UNO ||
              C->getPredicate() == FCmpInst::FCMP_ORD))
      Tests.push_back(C);
  bool Changed = false;
  for (FCmpInst *C : Tests) {
    NeverNaN N(Q);
    if (!N(C->getOperand(0)) || !N(C->getOperand(1)))
      continue;
    Constant *K = ConstantInt::getBool(
        C->getType(), C->getPredicate() == FCmpInst::FCMP_ORD);
    for (User *U : make_early_inc_range(C->users()))
      if (auto *Sel = dyn_cast<SelectInst>(U);
          Sel && Sel->getCondition() == C) {
        Value *Arm = K->isOneValue() ? Sel->getTrueValue()
                                     : Sel->getFalseValue();
        Sel->replaceAllUsesWith(Arm);
        Sel->eraseFromParent();
      }
    C->replaceAllUsesWith(K);
    C->eraseFromParent();
    Changed = true;
  }
  return Changed;
}

static cl::opt<bool> AGXZeroSignFreeMinMax(
    "agx-zero-sign-free-minmax", cl::init(true), cl::Hidden,
    cl::desc("Mark a float min / max nsz where nothing its value reaches "
             "depends on the sign of a zero (lowered without its zero fix)"));

namespace {
static cl::opt<bool> AGXZeroSignFreeOrderedMax(
    "agx-zero-sign-free-ordered-max", cl::init(true), cl::Hidden,
    cl::desc("A value whose bits only make MLIR's maximumf subgroup "
             "reduction key keeps no zero sign if the decoded maximum does "
             "not"));

static cl::opt<bool> AGXZeroSignFreeSums(
    "agx-zero-sign-free-sums", cl::init(true), cl::Hidden,
    cl::desc("A sum whose other operand is never the zero that would tell "
             "the signs apart keeps no zero sign of the operand"));

/// Every use of a value (through the values it reaches) gives the same
/// result for +0 and -0 in its place, or a result differing at most in the
/// sign of a zero: a compare; an exponential (e^+-0 = 1); fabs; the
/// magnitude of a copysign; or, passing it on, a phi, a select's arm,
/// fneg, fadd, fsub, fmul, fma, canonicalize or a min / max (each, given
/// zeros of two signs in an operand, differs at most in its result's zero
/// sign). A phi or select is assumed while its own uses are checked (the
/// differences then circulate only among such values).
struct ZeroSignFree {
  SmallPtrSet<Instruction *, 16> Assumed;
  unsigned Budget = 256;
  /// The function's threadgroup accesses, built at the first threadgroup
  /// store (shared by the min / max of a function: setting nsz changes none).
  std::optional<ThreadgroupAccesses> &TG;
  explicit ZeroSignFree(std::optional<ThreadgroupAccesses> &TG) : TG(TG) {}

  /// A threadgroup store of the value: every load that may read it (one in
  /// a global the store may write) has a value free of zero signs.
  bool storedValue(StoreInst *S) {
    if (S->getPointerAddressSpace() != 3 || S->isVolatile() || !S->isSimple())
      return false;
    Function &F = *S->getFunction();
    if (!TG) {
      TG.emplace();
      TG->build(F);
    }
    if (!TG->Valid)
      return false;
    const DataLayout &DL = F.getDataLayout();
    GlobalVariable *G = TG->within(
        S->getPointerOperand(),
        DL.getTypeStoreSize(S->getValueOperand()->getType()), S);
    for (auto [L, LG] : TG->Loads)
      if (!G || !LG || G == LG)
        if (!value(L))
          return false;
    return true;
  }

  /// The bits of a float as an integer that only moves between lanes
  /// (shuffles) and becomes a float again: those floats' values.
  bool movedBits(Instruction *I, unsigned Depth = 0) {
    if (Depth > 4)
      return false;
    for (User *U : I->users()) {
      auto *UI = cast<Instruction>(U);
      if (auto *BC = dyn_cast<BitCastInst>(UI)) {
        if (!BC->getType()->isFloatingPointTy() || !value(BC))
          return false;
        continue;
      }
      auto *II = dyn_cast<IntrinsicInst>(UI);
      if (!II || !AGX::isLaneShuffle(II->getIntrinsicID()) || II->getArgOperand(0) != I ||
          II->getArgOperand(1) == I || !movedBits(II, Depth + 1))
        return false;
    }
    return true;
  }

  /// bits(m) only in MLIR's maximumf subgroup reduction key (the xor of
  /// its sign mask, the NaN select) into the SIMD-group's signed maximum,
  /// whose decoded value M (orderedSIMDMaxOf) is free of zero signs: m's
  /// zero sign only orders -0 below +0 there (L15-E477).
  bool orderedMaxKey(BitCastInst *BC) {
    if (!AGXZeroSignFreeOrderedMax)
      return false;
    Value *Src = BC->getOperand(0);
    // every user of the bits within the key's compare / select / xor, up
    // to the reduction
    SmallVector<Instruction *, 8> Work{BC};
    SmallPtrSet<Instruction *, 8> Seen{BC};
    IntrinsicInst *R = nullptr;
    while (!Work.empty()) {
      Instruction *V = Work.pop_back_val();
      for (User *U : V->users()) {
        auto *UI = cast<Instruction>(U);
        if (auto *II = dyn_cast<IntrinsicInst>(UI);
            II && II->getIntrinsicID() == Intrinsic::agx_simd_reduce) {
          if (R && R != II)
            return false;
          R = II;
          continue;
        }
        if (!(isa<ICmpInst, SelectInst>(UI) ||
              (UI->getOpcode() == Instruction::Xor)) ||
            Seen.size() > 8)
          return false;
        if (Seen.insert(UI).second)
          Work.push_back(UI);
      }
    }
    if (!R)
      return false;
    // the decoded maxima (bitcasts to float of the reduction's order
    // inverted back)
    bool Found = false;
    SmallPtrSet<Instruction *, 8> Near;
    std::function<void(Instruction *, unsigned)> Collect =
        [&](Instruction *V, unsigned D) {
          for (User *U : V->users())
            if (Near.insert(cast<Instruction>(U)).second && D < 3)
              Collect(cast<Instruction>(U), D + 1);
        };
    Collect(R, 1);
    for (Instruction *N : Near)
      if (auto *M = dyn_cast<BitCastInst>(N);
          M && orderedSIMDMaxOf(M) == Src) {
        if (!value(M))
          return false;
        Found = true;
      }
    return Found;
  }

  bool value(Instruction *I) {
    if (Assumed.contains(I))
      return true;
    if (!Budget)
      return false;
    --Budget;
    Assumed.insert(I);
    for (Use &U : I->uses())
      if (!use(U)) {
        Assumed.erase(I);
        return false;
      }
    return true;
  }

  bool use(Use &U) {
    auto *I = cast<Instruction>(U.getUser());
    if (isa<FCmpInst>(I))
      return true;
    if (isa<PHINode, ExtractElementInst>(I))
      return isa<PHINode>(I) || U.getOperandNo() == 0 ? value(I) : false;
    if (auto *S = dyn_cast<StoreInst>(I))
      return U.getOperandNo() == 0 && storedValue(S);
    if (auto *BC = dyn_cast<BitCastInst>(I))
      return BC->getType()->isIntegerTy() &&
             BC->getSrcTy()->isFloatingPointTy() &&
             BC->getType()->getScalarSizeInBits() ==
                 BC->getSrcTy()->getScalarSizeInBits() &&
             !BC->getType()->isVectorTy() &&
             (movedBits(BC) || orderedMaxKey(BC));
    if (auto *Sel = dyn_cast<SelectInst>(I))
      return U.getOperandNo() != 0 && value(Sel);
    // a + b, a's zero either sign: (+-0) + b is b's value then unless b is
    // -0, and b - (+-0) likewise; (+-0) - b unless b is +0. A log-sum-exp's
    // m + log(s), s >= 1 (L15-E475).
    if (AGXZeroSignFreeSums &&
        (I->getOpcode() == Instruction::FAdd ||
         I->getOpcode() == Instruction::FSub)) {
      Value *Other = I->getOperand(1 - U.getOperandNo());
      FPClassTest Never = I->getOpcode() == Instruction::FSub &&
                                  U.getOperandNo() == 0
                              ? fcPosZero
                              : fcNegZero;
      if (computeKnownFPClass(Other, I->getDataLayout(), Never)
              .isKnownNever(Never))
        return true;
    }
    switch (I->getOpcode()) {
    case Instruction::FNeg:
    case Instruction::FAdd:
    case Instruction::FSub:
    case Instruction::FMul:
      return value(I);
    default:
      break;
    }
    auto *II = dyn_cast<IntrinsicInst>(I);
    if (!II)
      return false;
    Intrinsic::ID ID = II->getIntrinsicID();
    // The value moved to another lane (a float shuffle).
    if (AGX::isLaneShuffle(ID))
      return U.getOperandNo() == 0 && value(II);
    if (AGX::isFloatMinMax(ID))
      return value(II);
    switch (ID) {
    case Intrinsic::exp:
    case Intrinsic::exp2:
    case Intrinsic::exp10:
    case Intrinsic::agx_exp2:
    case Intrinsic::fabs:
      return true;
    case Intrinsic::copysign:
      return U.getOperandNo() == 0;
    case Intrinsic::fma:
    case Intrinsic::fmuladd:
    case Intrinsic::canonicalize:
      return value(II);
    default:
      return false;
    }
  }
};
} // namespace

/// A float min / max whose value reaches nothing that depends on the sign
/// of a zero (ZeroSignFree) is nsz: lowered without the fix that orders -0
/// below +0 (an and / or of the operands' bits, its flush and a select on
/// their equality: three of four instructions). A running maximum that only
/// offsets an exponential, e^(x - m): attn_decode's (L15-E389).
bool AGXCGP::zeroSignFreeMinMax(Function &F) {
  if (!AGXZeroSignFreeMinMax)
    return false;
  // The special registers' ranges for the analysis only (threadgroup
  // offsets within their globals, rangedCompares'), taken off again.
  AnalysisRanges Ranges(F);
  std::optional<ThreadgroupAccesses> TG;
  bool Changed = false;
  for (Instruction &I : instructions(F)) {
    auto *II = dyn_cast<IntrinsicInst>(&I);
    if (!II || !II->getType()->isFloatingPointTy() ||
        II->hasNoSignedZeros() || !AGX::isFloatMinMax(II->getIntrinsicID()))
      continue;
    ZeroSignFree Z(TG);
    if (!Z.value(II))
      continue;
    II->setHasNoSignedZeros(true);
    Changed = true;
  }
  return Changed;
}

bool AGX::zeroSignFreeValue(Instruction &I) {
  if (!AGXZeroSignFreeMinMax)
    return false;
  std::optional<ThreadgroupAccesses> TG;
  ZeroSignFree Z(TG);
  return Z.value(&I);
}

static cl::opt<bool> AGXDeferredMinMax(
    "agx-deferred-minmax-reductions", cl::init(true), cl::Hidden,
    cl::desc("A loop's running llvm.maximum / minimum as an ordered compare-"
             "select, a NaN carried beside it and a flag for zeros of the "
             "result's sign, combined after the loop"));

/// A loop's running m = maximum(m, v) (minimum likewise, of float or float
/// vectors) used only by itself in the loop: maximum's NaN result and its
/// -0 below +0 are deferred to the loop's exits (L15-E444). In the loop
///   m' = v > m ? v : m      (a NaN v leaves m),
///   n' = v uno v ? v : n    (the last NaN seen, the initial value at first),
///   z' = smax(z, bits(v))   (smin for minimum),
/// three instructions for maximum's five (compare-select, the and of the
/// bits, its flush, the equal select and the NaN select); after the loop
///   r = n uno n ? n : (m == 0 && z >= 0 (z < 0) ? +0 (-0) : m),
/// which is maximum's value: a NaN if one was seen, else the largest, of
/// the zeros +0 if one was seen (a zero m means every value is at most a
/// zero or a denormal, which the compares flush: a clear sign among their
/// bits, z >= 0, is a +0 or positive denormal, and maximum gives +0 or
/// that denormal either way). MLIR's maximumf row maxima (torch-mlir's softmax).
static cl::opt<bool> AGXDeferredMinMaxNum(
    "agx-deferred-minmaxnum-reductions", cl::init(true), cl::Hidden,
    cl::desc("agx-deferred-minmax-reductions also for maximumnum / "
             "minimumnum from a number, its zero-sign-free uses in the loop "
             "taking the deferred value"));

static cl::opt<bool> AGXDeferredNaNSideUses(
    "agx-deferred-minmax-side-uses", cl::init(true), cl::Hidden,
    cl::desc("agx-deferred-minmax-nan-in-m's running maximum / minimum "
             "also with zero-sign-free uses in the loop"));

static cl::opt<bool> AGXDeferredHalf(
    "agx-deferred-minmax-half", cl::init(true), cl::Hidden,
    cl::desc("agx-deferred-minmax-reductions of extended halves in half"));

static cl::opt<bool> AGXDeferredLaneResults(
    "agx-deferred-minmax-lane-results", cl::init(true), cl::Hidden,
    cl::desc("agx-deferred-minmax-reductions' results of a vector's elements "
             "per element, and maximum / minimum of two results as one"));

static cl::opt<bool> AGXDeferredNaNInM(
    "agx-deferred-minmax-nan-in-m", cl::init(true), cl::Hidden,
    cl::desc("agx-deferred-minmax-reductions' running value as maximum / "
             "minimum without the order of zeros (one fcmpsel that keeps a "
             "NaN), no NaN carried beside it"));

bool AGXCGP::deferredMinMaxReductions(Function &F) {
  if (!AGXDeferredMinMax)
    return false;
  using namespace PatternMatch;
  DominatorTree DT(F);
  LoopInfo LI(DT);
  bool Changed = false;
  for (Loop *L : LI.getLoopsInPreorder()) {
    BasicBlock *H = L->getHeader(), *Pre = L->getLoopPreheader(),
               *Latch = L->getLoopLatch();
    if (!Pre || !Latch)
      continue;
    SmallVector<PHINode *, 4> Phis;
    for (PHINode &P : H->phis())
      if (P.getType()->getScalarType()->isFloatTy() &&
          P.getNumIncomingValues() == 2)
        Phis.push_back(&P);
    for (PHINode *P : Phis) {
      auto *U = dyn_cast<IntrinsicInst>(P->getIncomingValueForBlock(Latch));
      if (!U || !L->contains(U) || !DT.dominates(U->getParent(), Latch))
        continue;
      Intrinsic::ID ID = U->getIntrinsicID();
      // maximumnum / minimumnum from a number (never a NaN, so no NaN is
      // carried), whose running values may also have uses in the loop that
      // no zero's sign reaches (ZeroSignFree: an online softmax's rescale
      // e^(m - m')), which take the deferred value (L15-E446)
      bool Num = ID == Intrinsic::maximumnum || ID == Intrinsic::minimumnum;
      if (ID != Intrinsic::maximum && ID != Intrinsic::minimum &&
          !(Num && AGXDeferredMinMaxNum))
        continue;
      if (Num) {
        auto *C0 = dyn_cast<ConstantFP>(P->getIncomingValueForBlock(Pre));
        if (!C0 || C0->isNaN())
          continue;
      }
      bool Max = ID == Intrinsic::maximum || ID == Intrinsic::maximumnum;
      bool NaNInM = !Num && AGXDeferredNaNInM;
      // (the uses in the loop besides the chain, for Num: zero-sign free)
      std::optional<ThreadgroupAccesses> TGA;
      ZeroSignFree ZSF(TGA);
      SmallVector<std::pair<Use *, unsigned>, 4> Side;
      // the chain P -> m1 = op(P, v1) -> ... -> U = op(m_k-1, v_k), each
      // link's only user the next (an unrolled loop's running maximum)
      SmallVector<IntrinsicInst *, 4> Chain;
      SmallVector<Value *, 4> Vs;
      Value *X = P;
      bool Bad = false;
      while (true) {
        if (X == U)
          break;
        // the next link: X's one user of the chain's kind; for Num, X's
        // other users in the loop zero-sign free (link K's value, K = the
        // chain's length so far: 0 is the phi's)
        IntrinsicInst *C = nullptr;
        for (Use &Us : X->uses()) {
          auto *UI = cast<Instruction>(Us.getUser());
          auto *II = dyn_cast<IntrinsicInst>(UI);
          if (!C && II && II->getIntrinsicID() == ID && L->contains(II)) {
            C = II;
            continue;
          }
          // (also maximum's, whose deferred value carries its NaN: the
          // same value but for a zero's sign, or a denormal for the zero
          // a compare of it flushes to, L15-E463)
          if ((Num || (NaNInM && AGXDeferredNaNSideUses)) && L->contains(UI) &&
              UI != P && ZSF.use(Us)) {
            Side.push_back({&Us, unsigned(Chain.size())});
            continue;
          }
          Bad = true;
          break;
        }
        if (Bad)
          break;
        if (!C || C->getIntrinsicID() != U->getIntrinsicID() ||
            !L->contains(C) || Chain.size() > 16 ||
            C->hasNoSignedZeros()) {
          Bad = true;
          break;
        }
        Value *V = C->getArgOperand(0) == X ? C->getArgOperand(1)
                                            : C->getArgOperand(0);
        if (V == X || (C->getArgOperand(0) != X && C->getArgOperand(1) != X)) {
          Bad = true;
          break;
        }
        Chain.push_back(C);
        Vs.push_back(V);
        X = C;
      }
      if (Bad || Chain.empty() || Chain.back() != U)
        continue;
      // U's other users: the phi, and instructions outside the loop (phis,
      // the result then on the edges that bring U, or plain users)
      bool OK = true;
      for (Use &Us : U->uses()) {
        auto *I = cast<Instruction>(Us.getUser());
        if (I == P || !L->contains(I))
          continue;
        if ((Num || (NaNInM && AGXDeferredNaNSideUses)) && ZSF.use(Us))
          Side.push_back({&Us, unsigned(Chain.size())});
        else
          OK = false;
      }
      if (!OK)
        continue;
      Type *Ty = P->getType();
      Value *Init = P->getIncomingValueForBlock(Pre);
      // Values that are all extended halves, from a constant exact in half:
      // the running value in half, extended once after the loop (maximum of
      // extensions is the extension of the maximum; f16 compares flush no
      // denormal) (L15-E462).
      Type *FTy = Ty;
      bool Narrow = false;
      SmallVector<Instruction *, 4> OldExts;
      if (AGXDeferredHalf && Ty->isFloatTy() && Side.empty()) {
        std::optional<APFloat> HalfInit;
        if (auto *CI = dyn_cast<ConstantFP>(Init))
          HalfInit = exactHalf(CI->getValueAPF());
        Narrow = HalfInit && all_of(Vs, [](Value *V) {
                   auto *E = dyn_cast<FPExtInst>(V);
                   return E && E->getSrcTy()->isHalfTy();
                 });
        if (Narrow) {
          Ty = Type::getHalfTy(F.getContext());
          Init = ConstantFP::get(Ty, *HalfInit);
          for (Value *&V : Vs) {
            OldExts.push_back(cast<Instruction>(V));
            V = cast<FPExtInst>(V)->getOperand(0);
          }
        }
      }
      Type *ITy = Ty->getWithNewType(
          IntegerType::get(F.getContext(), Ty->getScalarSizeInBits()));
      IRBuilder<> PB(Pre->getTerminator());
      // z: the signed integer maximum (minimum) of the values' bits: where
      // the result is a zero, every value seen is at most a zero or
      // denormal, and z >= 0 (z < 0) says one of them had a clear (set) sign
      auto Bits = [&](IRBuilder<> &B, Value *X) {
        return B.CreateBitCast(X, ITy);
      };
      PHINode *M = PHINode::Create(Ty, 2, P->getName() + ".m", P->getIterator());
      PHINode *N = PHINode::Create(Ty, 2, P->getName() + ".nan", P->getIterator());
      PHINode *Z = PHINode::Create(ITy, 2, P->getName() + ".z", P->getIterator());
      Value *M2 = M, *N2 = N, *Z2 = Z;
      // the deferred value before each link and after the last
      SmallVector<Value *, 4> MK{M};
      for (unsigned K = 0; K < Chain.size(); ++K) {
        IRBuilder<> B(Chain[K]);
        Value *V = Vs[K];
        if (Num) {
          // m' = v >= m ? v : m (a NaN v leaves m; a +0 meeting -0 is
          // taken), z' = smax(z, bits(m')), never a NaN's bits
          Value *Cmp = Max ? B.CreateFCmpOGE(V, M2) : B.CreateFCmpOLE(V, M2);
          M2 = B.CreateSelect(Cmp, V, M2, P->getName() + ".m.next");
          Value *MB = Bits(B, M2);
          Z2 = B.CreateSelect(Max ? B.CreateICmpSGT(MB, Z2)
                                  : B.CreateICmpSLT(MB, Z2),
                              MB, Z2, P->getName() + ".z.next");
          MK.push_back(M2);
          continue;
        }
        if (NaNInM) {
          // m' = maximum(m, v) without the order of zeros: one fcmpsel
          // whose "n" condition makes a number lose to a NaN (the last NaN
          // seen, as maximum's chain gives), a v equal to m taken
          // (L15-E453)
          auto *MM = cast<Instruction>(B.CreateBinaryIntrinsic(
              ID, M2, V, nullptr, P->getName() + ".m.next"));
          MM->setHasNoSignedZeros(true);
          M2 = MM;
        } else {
          Value *Cmp = Max ? B.CreateFCmpOGT(V, M2) : B.CreateFCmpOLT(V, M2);
          M2 = B.CreateSelect(Cmp, V, M2, P->getName() + ".m.next");
          N2 = B.CreateSelect(B.CreateFCmpUNO(V, V), V, N2,
                              P->getName() + ".nan.next");
        }
        Value *VB = Bits(B, V);
        Z2 = B.CreateSelect(Max ? B.CreateICmpSGT(VB, Z2) : B.CreateICmpSLT(VB, Z2),
                            VB, Z2, P->getName() + ".z.next");
        MK.push_back(M2);
      }
      M->addIncoming(Init, Pre);
      M->addIncoming(M2, Latch);
      N->addIncoming(Init, Pre);
      N->addIncoming(N2, Latch);
      Z->addIncoming(Bits(PB, Init), Pre);
      Z->addIncoming(Z2, Latch);
      // the result at a point after U
      auto ResultW = [&](IRBuilder<> &RB, Value *MV, Value *NV,
                         Value *ZV) -> Value * {
        // (of the vector or, for an extraction, of its element)
        Type *RTy = MV->getType(), *RITy = ZV->getType();
        Value *Zero = ConstantFP::get(RTy, Max ? 0.0 : -0.0);
        Value *IsZero = RB.CreateFCmpOEQ(MV, ConstantFP::get(RTy, 0.0));
        Value *Seen = Max ? RB.CreateICmpSGE(ZV, Constant::getNullValue(RITy))
                          : RB.CreateICmpSLT(ZV, Constant::getNullValue(RITy));
        Value *R = RB.CreateSelect(RB.CreateAnd(IsZero, Seen), Zero, MV);
        if (Num || NaNInM) {
          // (a result combineDeferredMinMax may merge: its z belongs to m)
          if (NaNInM)
            if (auto *RI = dyn_cast<Instruction>(R))
              RI->setMetadata("agx.deferred.minmax",
                              MDNode::get(RI->getContext(), {}));
          return R;
        }
        return RB.CreateSelect(RB.CreateFCmpUNO(NV, NV), NV, R,
                               U->getName() + ".r");
      };
      auto Result = [&](IRBuilder<> &RB, Value *MV, Value *NV,
                        Value *ZV) -> Value * {
        Value *R = ResultW(RB, MV, NV, ZV);
        return Narrow ? RB.CreateFPExt(R, FTy) : R;
      };
      // the zero-sign-free uses in the loop: the deferred value (the same
      // but for a zero's sign)
      for (auto [Us, K] : Side)
        Us->set(MK[K]);
      SmallVector<Instruction *, 4> Users;
      for (User *Us : U->users())
        if (Us != P && !llvm::is_contained(Users, cast<Instruction>(Us)))
          Users.push_back(cast<Instruction>(Us));
      for (Instruction *I : Users) {
        if (auto *LP = dyn_cast<PHINode>(I)) {
          // a phi after the loop (LCSSA's, or one that also takes the value
          // of a path around the loop): the result on each edge bringing U,
          // in a block of its own (not in the loop's exiting block)
          SmallVector<BasicBlock *, 2> Ins;
          for (unsigned K = 0; K < LP->getNumIncomingValues(); ++K)
            if (LP->getIncomingValue(K) == U &&
                !llvm::is_contained(Ins, LP->getIncomingBlock(K)))
              Ins.push_back(LP->getIncomingBlock(K));
          for (BasicBlock *In : Ins) {
            // (a block of the edge's own whether or not it is critical:
            // SplitEdge splits a lone exit block after its phis instead,
            // and the phi's value from In was left to the erased chain:
            // a guarded loop's LCSSA phi, L15-E773)
            BasicBlock *E = SplitBlockPredecessors(LP->getParent(), {In},
                                                   ".deferred", &DT, &LI);
            IRBuilder<> RB(E->getTerminator());
            Value *R = Result(RB, M2, N2, Z2);
            for (unsigned K = 0; K < LP->getNumIncomingValues(); ++K)
              if (LP->getIncomingBlock(K) == E)
                LP->setIncomingValue(K, R);
          }
          continue;
        }
        IRBuilder<> RB(I);
        // an element of a vector's result: the result of the elements
        // (one lane's selects, which combineDeferredMinMax can merge)
        if (auto *EE = dyn_cast<ExtractElementInst>(I);
            EE && AGXDeferredLaneResults && EE->getVectorOperand() == U) {
          Value *Idx = EE->getIndexOperand();
          Value *R = Result(RB, RB.CreateExtractElement(M2, Idx),
                            NaNInM || Num ? nullptr
                                          : RB.CreateExtractElement(N2, Idx),
                            RB.CreateExtractElement(Z2, Idx));
          EE->replaceAllUsesWith(R);
          EE->eraseFromParent();
          continue;
        }
        Value *R = Result(RB, M2, N2, Z2);
        I->replaceUsesOfWith(U, R);
      }
      for (IntrinsicInst *C : reverse(Chain)) {
        C->replaceAllUsesWith(PoisonValue::get(FTy));
        C->eraseFromParent();
      }
      P->replaceAllUsesWith(PoisonValue::get(FTy));
      P->eraseFromParent();
      for (Instruction *E : OldExts)
        RecursivelyDeleteTriviallyDeadInstructions(E);
      if (Num || NaNInM) {
        N->replaceAllUsesWith(PoisonValue::get(Ty));
        N->eraseFromParent();
      }
      Changed = true;
    }
  }
  return Changed;
}

/// maximum(r1, r2) of two deferred maxima's results r = m == 0 && z >= 0 ?
/// +0 : m (agx-deferred-minmax-nan-in-m's, minimum mirrored) is the result of
/// maximum nsz(m1, m2) (a NaN if either is one, m2's if both: maximum's NaN
/// of r1 and r2) and smax(z1, z2): the larger m's result, and for two zero
/// m's +0 where either has a clear sign among its values' bits (maximum's
/// +0 of +0 and a zero). Else a zero or denormal m2 where maximum gives -0:
/// both denormal results (L15-E454). The lanes of a vector's running maximum
/// reduced after its loop (rowmax_vec4): one result instead of one per lane
/// and three maximums.
bool AGXCGP::combineDeferredMinMax(Function &F) {
  if (!AGXDeferredLaneResults)
    return false;
  using namespace PatternMatch;
  struct Parts {
    Value *M, *Z;
  };
  auto Match = [](Value *V, bool Max) -> std::optional<Parts> {
    Value *M, *Z, *M2;
    CmpPredicate P1, P2;
    const APFloat *Zero, *C;
    auto *S = dyn_cast<SelectInst>(V);
    if (!S || !S->hasOneUse() || !S->getType()->isFloatTy() ||
        !S->getMetadata("agx.deferred.minmax") ||
        !match(S, m_Select(m_And(m_FCmp(P1, m_Value(M), m_APFloat(C)),
                                 m_ICmp(P2, m_Value(Z), m_Zero())),
                           m_APFloat(Zero), m_Value(M2))) ||
        M != M2 || P1 != FCmpInst::FCMP_OEQ || !C->isZero() ||
        !Zero->isZero() || Zero->isNegative() == Max ||
        P2 != (Max ? ICmpInst::ICMP_SGE : ICmpInst::ICMP_SLT) ||
        !Z->getType()->isIntegerTy(32))
      return std::nullopt;
    return Parts{M, Z};
  };
  bool Changed = false;
  for (Instruction &I : make_early_inc_range(instructions(F))) {
    auto *II = dyn_cast<IntrinsicInst>(&I);
    if (!II || !II->getType()->isFloatTy())
      continue;
    Intrinsic::ID ID = II->getIntrinsicID();
    if (ID != Intrinsic::maximum && ID != Intrinsic::minimum)
      continue;
    bool Max = ID == Intrinsic::maximum;
    auto A = Match(II->getArgOperand(0), Max),
         B = Match(II->getArgOperand(1), Max);
    if (!A || !B)
      continue;
    IRBuilder<> RB(II);
    auto *MM = cast<Instruction>(RB.CreateBinaryIntrinsic(ID, A->M, B->M));
    MM->setHasNoSignedZeros(true);
    Value *Z = Max ? RB.CreateBinaryIntrinsic(Intrinsic::smax, A->Z, B->Z)
                   : RB.CreateBinaryIntrinsic(Intrinsic::smin, A->Z, B->Z);
    Value *IsZero = RB.CreateFCmpOEQ(MM, ConstantFP::get(MM->getType(), 0.0));
    Value *Seen = Max ? RB.CreateICmpSGE(Z, RB.getInt32(0))
                      : RB.CreateICmpSLT(Z, RB.getInt32(0));
    Value *R = RB.CreateSelect(RB.CreateAnd(IsZero, Seen),
                               ConstantFP::get(MM->getType(), Max ? 0.0 : -0.0),
                               MM, II->getName());
    cast<Instruction>(R)->setMetadata("agx.deferred.minmax",
                                      MDNode::get(F.getContext(), {}));
    Value *OA = II->getArgOperand(0), *OB = II->getArgOperand(1);
    II->replaceAllUsesWith(R);
    II->eraseFromParent();
    RecursivelyDeleteTriviallyDeadInstructions(OA);
    RecursivelyDeleteTriviallyDeadInstructions(OB);
    Changed = true;
  }
  return Changed;
}

static cl::opt<bool> AGXOtherBaseExps(
    "agx-other-base-exps", cl::init(true), cl::Hidden,
    cl::desc("exp2 and exp10 in the online softmax and below-maximum "
             "rewrites of exp"));

/// exp, or (L15-E484) exp2 / exp10: b^x is 1 at x = +-0 and a NaN at a NaN
/// as e^x is, and only its overflow clamp needs x above 0.
bool AGXCGP::isExpOfAnyBase(Intrinsic::ID ID) {
  return ID == Intrinsic::exp ||
         (AGXOtherBaseExps &&
          (ID == Intrinsic::exp2 || ID == Intrinsic::exp10));
}

static cl::opt<bool> AGXOnlineSoftmaxExp(
    "agx-online-softmax-exp", cl::init(true), cl::Hidden,
    cl::desc("exp(a - max(a, b)) and exp(b - max(a, b)) as one exponential "
             "and 1 + (x - x) for the other"));

static cl::opt<bool> AGXOnlineSoftmaxSharedNum(
    "agx-online-softmax-shared-one-num", cl::init(true), cl::Hidden,
    cl::desc("agx-online-softmax-shared-one also for maxnum / maximumnum of a "
             "running value from a number"));

static cl::opt<bool> AGXOnlineSoftmaxAbsArg(
    "agx-online-softmax-abs-arg", cl::init(true), cl::Hidden,
    cl::desc("agx-online-softmax-shared-one's exponent as -|b - a|, its clamp "
             "a compare of |b - a|"));

static cl::opt<unsigned> AGXOnlineSoftmaxAbsArgMaxChain(
    "agx-online-softmax-abs-arg-max-chain", cl::init(8), cl::Hidden,
    cl::desc("agx-online-softmax-abs-arg where a block's running maximum "
             "chain has at most this many pairs"));

static cl::opt<bool> AGXOnlineSoftmaxDiffCompare(
    "agx-online-softmax-diff-compare", cl::init(true), cl::Hidden,
    cl::desc("agx-online-softmax-abs-arg's selects on b - a > 0, not b > a"));

static cl::opt<bool> AGXOnlineSoftmaxShared(
    "agx-online-softmax-shared-one", cl::init(true), cl::Hidden,
    cl::desc("agx-online-softmax-exp's trivial side as u 0 + 1, one for "
             "both, for maximum and exp"));

/// e^(a - u) and e^(b - u), u = maximum(a, b) (or maximumnum or maxnum, which
/// return an operand too and drop one NaN; nsz or not; L15-E466 for maxnum):
/// an online softmax's rescale e^(m - m') and new term e^(v - m'). Where
/// b > a, u is b and b - u is b - b, +0 or (b infinite) a NaN, whose
/// exponential is 1 or a NaN, 1 + (b - u) exactly (the simulator's NaNs of
/// arithmetic are its default one either way); otherwise (b <= a, or a NaN)
/// a - u is that trivial one (u is a, a zero of a tie, or a NaN). So
///   x = b > a ? a - u : b - u, e = e^x,
///   e^(a - u) = b > a ? e : 1 + (a - u), e^(b - u) = b > a ? 1 + (b - u) : e:
/// one precise exponential (some twenty instructions) instead of two, x at
/// most 0 or a NaN (its clamps' upper bound needless: !agx.exp.below.max)
/// (L15-E464).
bool AGXCGP::onlineSoftmaxExps(Function &F) {
  if (!AGXOnlineSoftmaxExp)
    return false;
  using namespace PatternMatch;
  SmallVector<std::pair<IntrinsicInst *, IntrinsicInst *>, 4> Pairs;
  SmallPtrSet<IntrinsicInst *, 8> Taken;
  for (Instruction &I : instructions(F)) {
    auto *E1 = dyn_cast<IntrinsicInst>(&I);
    if (!E1 || !isExpOfAnyBase(E1->getIntrinsicID()) ||
        !E1->getType()->isFloatTy() || E1->hasApproxFunc() || Taken.count(E1))
      continue;
    Value *A, *U;
    if (!match(E1->getArgOperand(0), m_FSub(m_Value(A), m_Value(U))))
      continue;
    auto *UI = dyn_cast<IntrinsicInst>(U);
    if (!UI || (UI->getIntrinsicID() != Intrinsic::maximum &&
                UI->getIntrinsicID() != Intrinsic::maximumnum &&
                UI->getIntrinsicID() != Intrinsic::maxnum))
      continue;
    Value *B = UI->getArgOperand(0) == A ? UI->getArgOperand(1)
               : UI->getArgOperand(1) == A ? UI->getArgOperand(0)
                                            : nullptr;
    if (!B || B == A)
      continue;
    // the partner e^(b - u) in the same block
    IntrinsicInst *E2 = nullptr;
    for (User *Us : U->users()) {
      Value *X;
      if (!match(Us, m_FSub(m_Value(X), m_Specific(U))) || X != B)
        continue;
      for (User *Us2 : Us->users())
        if (auto *II = dyn_cast<IntrinsicInst>(Us2);
            II && II->getIntrinsicID() == E1->getIntrinsicID() &&
            II->getParent() == E1->getParent() && !II->hasApproxFunc() &&
            II != E1 && !Taken.count(II))
          E2 = II;
    }
    if (!E2)
      continue;
    Taken.insert(E1);
    Taken.insert(E2);
    Pairs.push_back({E1, E2});
  }
  // The pairs on each running maximum's chain in a block (the first link's
  // running value, followed back through the chain's maxima): -|b - a|'s
  // exponentials, which no longer wait for the link's maximum, ran ahead of
  // a 16-link chain and took 14 more registers (online_softmax, a lane's
  // elements one chain), not on 4- or 8-link ones (a vector's lanes, an
  // attention decode's keys).
  auto ChainRoot = [&](Value *V) {
    for (unsigned Depth = 0; Depth < 64; ++Depth) {
      auto *II = dyn_cast<IntrinsicInst>(V);
      if (!II || (II->getIntrinsicID() != Intrinsic::maximum &&
                  II->getIntrinsicID() != Intrinsic::maximumnum &&
                  II->getIntrinsicID() != Intrinsic::maxnum))
        return V;
      V = II->getArgOperand(0);
    }
    return V;
  };
  DenseMap<std::pair<BasicBlock *, Value *>, unsigned> ChainPairs;
  for (auto [E1, E2] : Pairs) {
    auto *FA = cast<Instruction>(E1->getArgOperand(0));
    ++ChainPairs[{E1->getParent(), ChainRoot(FA->getOperand(0))}];
  }
  for (auto [E1, E2] : Pairs) {
    IntrinsicInst *Late = E1->comesBefore(E2) ? E2 : E1;
    auto *FA = cast<Instruction>(E1->getArgOperand(0));
    auto *FB = cast<Instruction>(E2->getArgOperand(0));
    Value *A = FA->getOperand(0), *B = FB->getOperand(0);
    IRBuilder<> Bld(Late);
    Value *C = Bld.CreateFCmpOGT(B, A);
    Value *X = Bld.CreateSelect(C, FA, FB);
    auto *E = cast<Instruction>(
        Bld.CreateUnaryIntrinsic(E1->getIntrinsicID(), X, E1, "exp.one"));
    E->setMetadata("agx.exp.below.max", MDNode::get(F.getContext(), {}));
    Value *One = ConstantFP::get(E->getType(), 1.0);
    // With maximum (a NaN in, a NaN out) the trivial side's 1 + (x - u) is
    // u 0 + 1 on both sides: 1, or a NaN where u is infinite or a NaN, as
    // x - u is then (b > a: u = b; else u = a, a tie's other zero, or a
    // NaN): one fma for two additions. (Not for exp2: online_softmax_exp2
    // lost two resident groups. The argument as -|b - a|, also exact, lost
    // on every kernel: its exponentials overlap and take registers.)
    // L15-E513.
    auto *UI = cast<IntrinsicInst>(FA->getOperand(1));
    // maxnum / maximumnum too where a is never a NaN (then u is b where b >
    // a, else a): a running value from a number, whose maxnum keeps a
    // number (L15-E514).
    // (a number; a maxnum / maximumnum with a never-NaN operand; a phi of
    // such values, itself assumed one: an unrolled loop's chain)
    SmallPtrSet<PHINode *, 4> Assumed;
    std::function<bool(Value *, unsigned)> NeverNaN = [&](Value *V,
                                                          unsigned Depth) {
      if (auto *CF = dyn_cast<ConstantFP>(V))
        return !CF->isNaN();
      if (Depth > 32)
        return false;
      if (auto *II = dyn_cast<IntrinsicInst>(V);
          II && (II->getIntrinsicID() == Intrinsic::maxnum ||
                 II->getIntrinsicID() == Intrinsic::maximumnum))
        return NeverNaN(II->getArgOperand(0), Depth + 1) ||
               NeverNaN(II->getArgOperand(1), Depth + 1);
      if (auto *P = dyn_cast<PHINode>(V)) {
        if (!Assumed.insert(P).second)
          return true;
        bool R = all_of(P->incoming_values(), [&](Value *In) {
          return NeverNaN(In, Depth + 1);
        });
        Assumed.erase(P);
        return R;
      }
      return false;
    };
    bool Shared =
        UI->getIntrinsicID() == Intrinsic::maximum ||
        (AGXOnlineSoftmaxSharedNum &&
         (UI->getIntrinsicID() == Intrinsic::maxnum ||
          UI->getIntrinsicID() == Intrinsic::maximumnum) &&
         NeverNaN(A, 0));
    Value *Triv =
        AGXOnlineSoftmaxShared && Shared &&
                (E1->getIntrinsicID() == Intrinsic::exp ||
                 (E1->getIntrinsicID() == Intrinsic::exp2 &&
                  AGX::uniformConstantsEnabled()))
            ? Bld.CreateIntrinsic(Intrinsic::fma, {E->getType()},
                                  {UI, ConstantFP::get(E->getType(), 0.0),
                                   One})
            : nullptr;
    // The argument as -|b - a| (L15-E529): b > a gives a - b, else b - u
    // is b - a, or b - b where u = b (a tie, or a NaN a with maximum: a NaN
    // then either way), so the same value but for zero signs (e^-0 = e^+0)
    // and NaNs' (the simulator's arithmetic NaNs are its default one): where
    // u is a NaN only with a (maximum) or never (a never-NaN a, Shared), as
    // for the shared one. The expansion's clamp then compares |b - a| and
    // selects b - a itself, one instruction less than the select and
    // subtraction (E513 tried -|b - a| clamped as a value, which took one
    // more register for nothing).
    if (AGXOnlineSoftmaxAbsArg && Shared &&
        E1->getIntrinsicID() == Intrinsic::exp &&
        // (with the constants in uniforms, the exponentials running ahead
        // hold no coefficient registers: no limit, L15-E541)
        (AGX::uniformConstantsEnabled() ||
         ChainPairs.lookup({E1->getParent(), ChainRoot(A)}) <=
             AGXOnlineSoftmaxAbsArgMaxChain)) {
      IRBuilder<> EB(E);
      Value *D = EB.CreateFSub(B, A);
      Value *NX = EB.CreateFNeg(EB.CreateUnaryIntrinsic(Intrinsic::fabs, D));
      cast<CallInst>(E)->setArgOperand(0, NX);
      // The selects on b - a > 0 rather than b > a (L15-E681): one register
      // read each fewer (b and a, long computed, take the register file's
      // read ports; e and the trivial side are fresh). The same where they
      // differ, b > a with b - a flushed to 0 (or a compare's flush of its
      // denormal): e is then e^-0 = 1, and the trivial side is 1 (b finite),
      // so both select 1 and 1; b <= a never gives b - a > 0, and NaNs and
      // infinite ties fail both.
      if (AGXOnlineSoftmaxDiffCompare)
        C = Bld.CreateFCmpOGT(D, ConstantFP::get(D->getType(), 0.0));
    }
    Value *EA = Bld.CreateSelect(C, E, Triv ? Triv : Bld.CreateFAdd(One, FA));
    Value *EB = Bld.CreateSelect(C, Triv ? Triv : Bld.CreateFAdd(One, FB), E);
    E1->replaceAllUsesWith(EA);
    E2->replaceAllUsesWith(EB);
    E1->eraseFromParent();
    E2->eraseFromParent();
    RecursivelyDeleteTriviallyDeadInstructions(X);
  }
  return !Pairs.empty();
}
