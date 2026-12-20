//===-- AGXCodeGenPrepareFloat.cpp - AGX floating point -------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Floating point for AGXCodeGenPrepare: constrained floating point as the
// ordinary operations, the diagnosis of double precision, denormal flushes of
// half operations and of float min / max, half and bfloat rewrites, signed
// bytes to float on the ALU, float sums under a condition, and the math
// expansion (powi, frem, integers to bfloat, rounding, exp below a loop's
// maximum, reciprocals, tanh + 1).
//
//===----------------------------------------------------------------------===//

#include "AGX.h"
#include "AGXCodeGenPrepare.h"
#include "AGXSubtarget.h"
#include "llvm/ADT/GenericUniformityImpl.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Analysis/CFG.h"
#include "llvm/Analysis/ConstantFolding.h"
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
#include "llvm/IR/IntrinsicsAGX.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/Local.h"
#include "llvm/Transforms/Utils/ValueMapper.h"
#include <cmath>
#include <set>
#include <tuple>

using namespace llvm;
using namespace llvm::AGXCGP;

bool AGXCGP::lowerConstrainedFP(Function &F) {
  SmallVector<ConstrainedFPIntrinsic *, 8> Worklist;
  for (Instruction &I : instructions(F))
    if (auto *CI = dyn_cast<ConstrainedFPIntrinsic>(&I))
      Worklist.push_back(CI);

  for (ConstrainedFPIntrinsic *CI : Worklist) {
    IRBuilder<> B(CI);
    SmallVector<Value *, 4> Args(
        CI->args().begin(), CI->args().begin() + CI->getNonMetadataArgCount());
    Value *Res = nullptr;
    switch (CI->getIntrinsicID()) {
#define INSTRUCTION(NAME, NARGS, ROUND_MODE, INTRINSIC)                        \
  case Intrinsic::INTRINSIC:                                                   \
    if (Instruction::isBinaryOp(Instruction::NAME))                            \
      Res = B.CreateBinOp(Instruction::BinaryOps(Instruction::NAME), Args[0],  \
                          Args[1]);                                            \
    else                                                                       \
      Res = B.CreateCast(Instruction::CastOps(Instruction::NAME), Args[0],     \
                         CI->getType());                                       \
    break;
#define CMP_INSTRUCTION(NAME, NARGS, ROUND_MODE, INTRINSIC, DAGN)              \
  case Intrinsic::INTRINSIC:                                                   \
    Res = B.CreateFCmp(cast<ConstrainedFPCmpIntrinsic>(CI)->getPredicate(),    \
                       Args[0], Args[1]);                                      \
    break;
#define FUNCTION(NAME, NARGS, ROUND_MODE, INTRINSIC)                           \
  case Intrinsic::INTRINSIC: {                                                 \
    SmallVector<Type *, 4> ArgTys;                                             \
    for (Value * A : Args)                                                     \
      ArgTys.push_back(A->getType());                                          \
    SmallVector<Type *, 2> OverloadTys;                                        \
    FunctionType *FT = FunctionType::get(CI->getType(), ArgTys, false);        \
    if (Intrinsic::isSignatureValid(Intrinsic::NAME, FT, OverloadTys))         \
      Res = B.CreateCall(Intrinsic::getOrInsertDeclaration(                    \
                             F.getParent(), Intrinsic::NAME, OverloadTys),     \
                         Args);                                                \
    break;                                                                     \
  }
#include "llvm/IR/ConstrainedOps.def"
    default:
      break;
    }
    if (!Res)
      continue;
    AGX::replaceAndErase(CI, Res);
  }
  return !Worklist.empty();
}

/// Whether I computes a floating point value from its operands (and so
/// reads and produces denormals according to the denormal mode).
static bool isFPArithmetic(const Instruction &I) {
  switch (I.getOpcode()) {
  case Instruction::FAdd:
  case Instruction::FSub:
  case Instruction::FMul:
  case Instruction::FDiv:
  case Instruction::FRem:
    return true;
  default:
    break;
  }
  const auto *II = dyn_cast<IntrinsicInst>(&I);
  if (!II)
    return false;
  if (AGX::isFloatMinMax(II->getIntrinsicID()))
    return true;
  switch (II->getIntrinsicID()) {
  case Intrinsic::fma:
  case Intrinsic::fmuladd:
  case Intrinsic::sqrt:
  case Intrinsic::exp2:
  case Intrinsic::log2:
  case Intrinsic::sin:
  case Intrinsic::cos:
  case Intrinsic::agx_exp2:
  case Intrinsic::agx_log2:
  case Intrinsic::agx_sin:
  case Intrinsic::agx_cos:
  case Intrinsic::floor:
  case Intrinsic::ceil:
  case Intrinsic::trunc:
  case Intrinsic::rint:
  case Intrinsic::nearbyint:
  case Intrinsic::roundeven:
  case Intrinsic::canonicalize:
  case Intrinsic::agx_rcp:
  case Intrinsic::agx_rsqrt:
    return true;
  default:
    return false;
  }
}

static bool isHalf(const Type *Ty) { return Ty->getScalarType()->isHalfTy(); }

/// The hardware minimum and maximum return a denormal operand as it is, also
/// where float denormals are flushed: flush their results.
bool AGXCGP::flushFloatMinMax(Function &F) {
  if (F.getDenormalMode(APFloat::IEEEsingle()).Output == DenormalMode::IEEE)
    return false;
  SmallVector<IntrinsicInst *, 8> MinMax;
  for (Instruction &I : instructions(F)) {
    auto *II = dyn_cast<IntrinsicInst>(&I);
    if (II && II->getType()->isFloatTy() && !II->hasMetadata("agx.ieee") &&
        !II->hasMetadata("agx.exact") && AGX::isFloatMinMax(II->getIntrinsicID()))
      MinMax.push_back(II);
  }
  for (IntrinsicInst *II : MinMax) {
    IRBuilder<> B(II->getNextNode());
    SmallVector<Use *, 4> Uses;
    // The hardware's compares flush denormals, and a min / max gives what
    // flushing its operands would once its own result is flushed.
    for (Use &U : II->uses())
      if (!isa<FCmpInst>(U.getUser()) && !llvm::is_contained(MinMax, U.getUser()))
        Uses.push_back(&U);
    if (Uses.empty())
      continue;
    Value *R = B.CreateUnaryIntrinsic(Intrinsic::canonicalize, II);
    for (Use *U : Uses)
      U->set(R);
  }
  return !MinMax.empty();
}

bool AGXCGP::flushHalfDenormals(Function &F) {
  DenormalMode Mode = F.getDenormalMode(APFloat::IEEEhalf());
  bool FlushInputs = Mode.Input != DenormalMode::IEEE &&
                     Mode.Input != DenormalMode::Dynamic;
  bool FlushOutputs = Mode.Output != DenormalMode::IEEE &&
                      Mode.Output != DenormalMode::Dynamic;
  if (!FlushInputs && !FlushOutputs)
    return false;
  bool PositiveZero = Mode.Output == DenormalMode::PositiveZero;

  // flush(x) = |x| < 2^-14 ? +-0 : x. NaNs compare false and pass through.
  SmallPtrSet<Value *, 16> Flushed;
  auto Flush = [&](IRBuilder<> &B, Value *X, bool Positive) -> Value * {
    if (Flushed.contains(X))
      return X;
    if (auto *C = dyn_cast<ConstantFP>(X))
      if (!C->getValueAPF().isDenormal())
        return X;
    Type *Ty = X->getType();
    Value *Abs = B.CreateUnaryIntrinsic(Intrinsic::fabs, X);
    Value *Small = B.CreateFCmpOLT(
        Abs, ConstantFP::get(Ty, APFloat::getSmallestNormalized(
                                     APFloat::IEEEhalf())));
    Value *Zero = Positive ? ConstantFP::get(Ty, 0.0)
                           : B.CreateBinaryIntrinsic(Intrinsic::copysign,
                                                     ConstantFP::get(Ty, 0.0),
                                                     X);
    Value *R = B.CreateSelect(Small, Zero, X);
    Flushed.insert(R);
    return R;
  };

  SmallVector<Instruction *, 32> Worklist;
  for (Instruction &I : instructions(F)) {
    // Operations with their own denormal handling (from AGXLowerFPEnv), and
    // those a flush does not change (a front end's air.flush.harmless).
    if (I.hasMetadata("agx.ieee") || I.hasMetadata("agx.exact") ||
        I.hasMetadata("air.flush.harmless"))
      continue;
    bool Arith = isFPArithmetic(I) && isHalf(I.getType());
    bool Reads = Arith || (isa<FCmpInst>(I) &&
                           isHalf(I.getOperand(0)->getType())) ||
                 (isa<FPExtInst>(I) && isHalf(I.getOperand(0)->getType())) ||
                 (isa<FPToSIInst, FPToUIInst>(I) &&
                  isHalf(I.getOperand(0)->getType()));
    bool Writes = Arith || (isa<FPTruncInst>(I) && isHalf(I.getType()));
    if (Reads || Writes)
      Worklist.push_back(&I);
  }

  for (Instruction *I : Worklist) {
    IRBuilder<> B(I);
    bool Arith = isFPArithmetic(*I) && isHalf(I->getType());
    bool Reads = !isa<FPTruncInst>(I);
    if (FlushInputs && Reads) {
      unsigned NumOps = isa<CallBase>(I) ? cast<CallBase>(I)->arg_size()
                                         : I->getNumOperands();
      for (unsigned Op = 0; Op < NumOps; ++Op)
        if (I->getOperand(Op)->getType()->isFPOrFPVectorTy() &&
            isHalf(I->getOperand(Op)->getType()))
          I->setOperand(Op, Flush(B, I->getOperand(Op), false));
    }
    if (auto *II = dyn_cast<IntrinsicInst>(I);
        II && II->getIntrinsicID() == Intrinsic::canonicalize) {
      // The operand is flushed already; nothing else to canonicalize.
      Value *Op = II->getArgOperand(0);
      if (FlushOutputs && !Flushed.contains(Op))
        Op = Flush(B, Op, PositiveZero);
      II->replaceAllUsesWith(Op);
      II->eraseFromParent();
      continue;
    }
    if (FlushOutputs && (Arith || isa<FPTruncInst>(I))) {
      B.SetInsertPoint(I->getNextNode());
      SmallVector<User *, 4> OldUsers(I->users());
      Value *R = Flush(B, I, PositiveZero);
      I->replaceUsesWithIf(R, [&](Use &U) {
        return is_contained(OldUsers, U.getUser());
      });
    }
  }
  // The flushes are explicit now. Later combines would otherwise assume that
  // the hardware flushes and fold them away.
  AttrBuilder AB(F.getContext());
  AB.addDenormalFPEnvAttr(DenormalFPEnv(
      DenormalMode::getIEEE(), F.getDenormalMode(APFloat::IEEEsingle())));
  F.addFnAttrs(AB);
  return true;
}

bool AGXCGP::diagnoseDoubles(Function &F) {
  SmallVector<Instruction *, 8> Unsupported;
  for (Instruction &I : instructions(F)) {
    bool Double =
        (isFPArithmetic(I) ||
         isa<FCmpInst, FPToSIInst, FPToUIInst, FPTruncInst>(I)) &&
        I.getOperand(0)->getType()->getScalarType()->isDoubleTy();
    Double |= (isa<SIToFPInst, UIToFPInst, FPExtInst>(I) ||
               isFPArithmetic(I)) &&
              I.getType()->getScalarType()->isDoubleTy();
    if (Double)
      Unsupported.push_back(&I);
  }
  if (Unsupported.empty())
    return false;
  F.getContext().diagnose(DiagnosticInfoUnsupported(
      F, "double precision floating point arithmetic (AGX has no double "
         "precision hardware)",
      Unsupported.front()->getDebugLoc()));
  for (Instruction *I : Unsupported) {
    I->replaceAllUsesWith(PoisonValue::get(I->getType()));
    I->eraseFromParent();
  }
  return true;
}

static cl::opt<bool> BFloatSqrtProduct(
    "agx-bfloat-sqrt-product",
    cl::desc("bfloat sqrt as the float x rsqrt_special(x) rounded to bfloat"),
    cl::init(true), cl::Hidden);

/// A bfloat square root (computed in float, the float one correctly rounded
/// with its remainder correction and small-argument scaling, then rounded):
/// the float product x rsqrt_special(x) rounded to bfloat is the same for
/// every bfloat where float arithmetic flushes (simulator, all 65536:
/// L15-E335). rsqrt_special gives 1 for 0 and infinity, so zeros,
/// infinities and NaNs come out of the product.
bool AGXCGP::bfloatSqrts(Function &F, const AGXSubtarget &ST) {
  if (!BFloatSqrtProduct || ST.hasIEEEFP32())
    return false;
  SmallVector<IntrinsicInst *, 4> Sqrts;
  for (Instruction &I : instructions(F))
    if (auto *II = dyn_cast<IntrinsicInst>(&I))
      if (II->getIntrinsicID() == Intrinsic::sqrt &&
          II->getType()->isBFloatTy() && !II->hasApproxFunc())
        Sqrts.push_back(II);
  for (IntrinsicInst *II : Sqrts) {
    IRBuilder<> B(II);
    Value *X = B.CreateFPExt(II->getArgOperand(0), B.getFloatTy());
    Value *Y = B.CreateIntrinsic(Intrinsic::agx_rsqrt_special,
                                 {B.getFloatTy()}, {X});
    Value *R = B.CreateFPTrunc(B.CreateFMul(X, Y), II->getType());
    AGX::replaceAndErase(II, R);
  }
  return !Sqrts.empty();
}

/// The half equal to V, if there is one.
std::optional<APFloat> AGXCGP::exactHalf(APFloat V) {
  bool Lost;
  if (V.convert(APFloat::IEEEhalf(), APFloat::rmNearestTiesToEven, &Lost) !=
          APFloat::opOK ||
      Lost)
    return std::nullopt;
  return V;
}

static cl::opt<bool> AGXHalfFromFloat(
    "agx-half-from-float", cl::init(true), cl::Hidden,
    cl::desc("fptrunc to half of one float add, sub, mul or div of halves "
             "(and min / max, fneg, fabs and selects of such) in half"));

/// fptrunc(op(fpext a, fpext b)) to half is op on the halves: the float
/// result rounded to half is the half result for + - * / (float has 24 >=
/// 2 * 11 + 2 bits: a second rounding never differs, Figueroa), and no such
/// result is a float denormal (the least, 2^-24 * 2^-24, is far above). min
/// / max (every kind), fneg, fabs and selects of values so narrowed commute
/// with the rounding, which is monotonic and keeps signs and NaNs: MLIR's
/// mixed precision truncf(maximumf(addf(extf a, extf b), 0)) is a half add
/// and a half max (L15-E440). An operation of two operations' results is
/// not: its float operands are not halves.
bool AGXCGP::halfFromFloat(Function &F) {
  if (!AGXHalfFromFloat)
    return false;
  using namespace PatternMatch;
  Type *H = Type::getHalfTy(F.getContext());
  // a half equal to V (an exact one: an extension or a constant)
  auto Exact = [&](Value *V) -> Value * {
    Value *X;
    if (match(V, m_FPExt(m_Value(X))) && X->getType()->isHalfTy())
      return X;
    if (auto *C = dyn_cast<ConstantFP>(V))
      if (std::optional<APFloat> A = exactHalf(C->getValueAPF()))
        return ConstantFP::get(H, *A);
    return nullptr;
  };
  std::function<bool(Value *, unsigned)> Can = [&](Value *V,
                                                   unsigned D) -> bool {
    if (!V->getType()->isFloatTy() || D > 6)
      return false;
    if (Exact(V))
      return true;
    auto *I = dyn_cast<Instruction>(V);
    if (!I || !I->hasOneUse())
      return false;
    switch (I->getOpcode()) {
    case Instruction::FAdd:
    case Instruction::FSub:
    case Instruction::FMul:
    case Instruction::FDiv:
      return Exact(I->getOperand(0)) && Exact(I->getOperand(1));
    case Instruction::FNeg:
      return Can(I->getOperand(0), D + 1);
    case Instruction::Select:
      return Can(I->getOperand(1), D + 1) && Can(I->getOperand(2), D + 1);
    default:
      break;
    }
    if (auto *II = dyn_cast<IntrinsicInst>(I)) {
      if (II->getIntrinsicID() == Intrinsic::fabs)
        return Can(II->getArgOperand(0), D + 1);
      if (AGX::isFloatMinMax(II->getIntrinsicID()))
        return Can(II->getArgOperand(0), D + 1) &&
               Can(II->getArgOperand(1), D + 1);
    }
    return false;
  };
  std::function<Value *(Value *, IRBuilder<> &)> Build =
      [&](Value *V, IRBuilder<> &B) -> Value * {
    if (Value *X = Exact(V))
      return X;
    auto *I = cast<Instruction>(V);
    Value *R;
    if (auto *BO = dyn_cast<BinaryOperator>(I)) {
      R = B.CreateBinOp(BO->getOpcode(), Exact(BO->getOperand(0)),
                        Exact(BO->getOperand(1)));
    } else if (I->getOpcode() == Instruction::FNeg) {
      R = B.CreateFNeg(Build(I->getOperand(0), B));
    } else if (auto *S = dyn_cast<SelectInst>(I)) {
      R = B.CreateSelect(S->getCondition(), Build(S->getTrueValue(), B),
                         Build(S->getFalseValue(), B));
    } else {
      auto *II = cast<IntrinsicInst>(I);
      if (II->getIntrinsicID() == Intrinsic::fabs)
        R = B.CreateUnaryIntrinsic(Intrinsic::fabs,
                                   Build(II->getArgOperand(0), B));
      else
        R = B.CreateBinaryIntrinsic(II->getIntrinsicID(),
                                    Build(II->getArgOperand(0), B),
                                    Build(II->getArgOperand(1), B));
    }
    if (auto *RI = dyn_cast<Instruction>(R))
      if (isa<FPMathOperator>(RI) && isa<FPMathOperator>(I))
        RI->copyFastMathFlags(I);
    return R;
  };
  SmallVector<FPTruncInst *, 8> Roots;
  for (Instruction &I : instructions(F))
    if (auto *T = dyn_cast<FPTruncInst>(&I);
        T && T->getType()->isHalfTy() && T->getSrcTy()->isFloatTy() &&
        !isa<ConstantFP>(T->getOperand(0)) && Can(T->getOperand(0), 0) &&
        !isa<FPExtInst>(T->getOperand(0)))
      Roots.push_back(T);
  for (FPTruncInst *T : Roots) {
    IRBuilder<> B(T);
    Value *N = Build(T->getOperand(0), B);
    Value *Old = T->getOperand(0);
    T->replaceAllUsesWith(N);
    T->eraseFromParent();
    RecursivelyDeleteTriviallyDeadInstructions(Old);
  }
  return !Roots.empty();
}

static cl::opt<bool> AGXHalfInexactCompares(
    "agx-half-inexact-compares", cl::init(true), cl::Hidden,
    cl::desc("A compare of an extended half (or its negation) with a float "
             "constant inexact in half done on the half, with the half next "
             "to the constant"));

static cl::opt<bool> AGXHalfSelects(
    "agx-half-selects", cl::init(true), cl::Hidden,
    cl::desc("A select or compare of halves extended to float (or of float "
             "constants exact in half) done on the halves"));

/// select(c, ext a, ext b) is ext(select(c, a, b)) and fcmp(ext a, ext b) is
/// fcmp(a, b), a and b halves (or, on one side, a float constant exact in
/// half): the extension is exact, keeps NaNs and the order. The select's
/// extension then folds into the float operations reading it as a 16-bit
/// source, instead of being a conversion before the select (the clamps of
/// the exp expansion's argument, silu's e^-x of an extended half; L15-E449).
/// Selects only where every user reads a 16-bit source: float arithmetic,
/// fmas, half truncations, compares and selects turned to half here, and
/// negations of those.
bool AGXCGP::halfSelects(Function &F) {
  if (!AGXHalfSelects)
    return false;
  using namespace PatternMatch;
  const DataLayout &DL = F.getDataLayout();
  Type *H = Type::getHalfTy(F.getContext());
  auto Narrow = [&](Value *V) -> Value * {
    Value *X;
    if (match(V, m_FPExt(m_Value(X))) &&
        X->getType()->getScalarType()->isHalfTy())
      return X;
    if (auto *C = dyn_cast<Constant>(V);
        C && V->getType()->getScalarType()->isFloatTy()) {
      Type *HT = V->getType()->getWithNewType(H);
      Constant *T = ConstantFoldCastOperand(Instruction::FPTrunc, C, HT, DL);
      if (T && ConstantFoldCastOperand(Instruction::FPExt, T, V->getType(),
                                       DL) == C)
        return T;
    }
    return nullptr;
  };
  auto IsExt = [](Value *V) { return isa<FPExtInst>(V); };
  // both values narrow (one an extension) or selects becoming narrow
  SmallPtrSet<SelectInst *, 8> Cand;
  auto NarrowOrCand = [&](Value *V) {
    auto *S = dyn_cast<SelectInst>(V);
    return Narrow(V) || (S && Cand.contains(S));
  };
  // fcmp p (-x), c is fcmp p' x, -c (p' the swapped predicate); an
  // inequality with a float constant inexact in half is one with the half
  // below it (> and >=: no half is c) or above it (< and <=) (L15-E473:
  // exp's +inf bound 88.7228394 of an extended half's clamp).
  struct HalfCmp {
    CmpInst::Predicate P;
    Value *X;
    Constant *K;
  };
  auto InexactCmp = [&](FCmpInst *C) -> std::optional<HalfCmp> {
    if (!AGXHalfInexactCompares)
      return std::nullopt;
    CmpInst::Predicate P = C->getPredicate();
    Value *X = C->getOperand(0);
    auto *K = dyn_cast<ConstantFP>(C->getOperand(1));
    if (!K) {
      K = dyn_cast<ConstantFP>(C->getOperand(0));
      X = C->getOperand(1);
      P = CmpInst::getSwappedPredicate(P);
    }
    if (!K || !K->getType()->isFloatTy() || !K->getValueAPF().isFinite())
      return std::nullopt;
    APFloat V = K->getValueAPF();
    Value *Y;
    if (match(X, m_FNeg(m_Value(Y)))) {
      X = Y;
      V.changeSign();
      P = CmpInst::getSwappedPredicate(P);
    }
    bool Up;
    switch (P) {
    case CmpInst::FCMP_OGT: case CmpInst::FCMP_OGE:
    case CmpInst::FCMP_UGT: case CmpInst::FCMP_UGE:
      Up = false;
      break;
    case CmpInst::FCMP_OLT: case CmpInst::FCMP_OLE:
    case CmpInst::FCMP_ULT: case CmpInst::FCMP_ULE:
      Up = true;
      break;
    default:
      return std::nullopt;
    }
    APFloat HV = V;
    bool LosesInfo;
    HV.convert(APFloat::IEEEhalf(),
               Up ? APFloat::rmTowardPositive : APFloat::rmTowardNegative,
               &LosesInfo);
    if (!LosesInfo)
      return std::nullopt; // exact: Narrow's
    // x >= c, x > c: x > down(c); x <= c, x < c: x < up(c)
    switch (P) {
    case CmpInst::FCMP_OGE: P = CmpInst::FCMP_OGT; break;
    case CmpInst::FCMP_UGE: P = CmpInst::FCMP_UGT; break;
    case CmpInst::FCMP_OLE: P = CmpInst::FCMP_OLT; break;
    case CmpInst::FCMP_ULE: P = CmpInst::FCMP_ULT; break;
    default: break;
    }
    return HalfCmp{P, X, ConstantFP::get(H, HV)};
  };
  for (Instruction &I : instructions(F))
    if (auto *S = dyn_cast<SelectInst>(&I);
        S && S->getType()->getScalarType()->isFloatTy() &&
        NarrowOrCand(S->getTrueValue()) && NarrowOrCand(S->getFalseValue()) &&
        (IsExt(S->getTrueValue()) || IsExt(S->getFalseValue()) ||
         isa<SelectInst>(S->getTrueValue()) ||
         isa<SelectInst>(S->getFalseValue())))
      Cand.insert(S);
  // (users reading the value as a 16-bit source)
  std::function<bool(Use &, unsigned)> Reads16 = [&](Use &U,
                                                     unsigned D) -> bool {
    auto *I = cast<Instruction>(U.getUser());
    switch (I->getOpcode()) {
    case Instruction::FAdd:
    case Instruction::FSub:
    case Instruction::FMul:
      return true;
    case Instruction::FPTrunc:
      return I->getType()->getScalarType()->isHalfTy();
    case Instruction::FCmp:
      if (NarrowOrCand(I->getOperand(1 - U.getOperandNo())))
        return true;
      if (auto HC = InexactCmp(cast<FCmpInst>(I)))
        return HC->X == U.get() ||
               (match(U.get(), m_FNeg(m_Value())) &&
                cast<Instruction>(U.get())->getOperand(0) == HC->X);
      return false;
    case Instruction::FNeg:
      return D < 2 && all_of(I->uses(),
                             [&](Use &V) { return Reads16(V, D + 1); });
    case Instruction::Select: {
      auto *S = cast<SelectInst>(I);
      return U.getOperandNo() != 0 && Cand.contains(S);
    }
    default:
      break;
    }
    if (auto *II = dyn_cast<IntrinsicInst>(I))
      return II->getIntrinsicID() == Intrinsic::fma ||
             II->getIntrinsicID() == Intrinsic::fmuladd;
    return false;
  };
  // (users first: a candidate stays one only if its users all read 16 bits)
  SmallVector<SelectInst *, 8> Order;
  for (Instruction &I : instructions(F))
    if (auto *S = dyn_cast<SelectInst>(&I); S && Cand.contains(S))
      Order.push_back(S);
  for (bool Again = true; Again;) {
    Again = false;
    for (SelectInst *S : Order)
      if (Cand.contains(S) &&
          !all_of(S->uses(), [&](Use &U) { return Reads16(U, 0); })) {
        Cand.erase(S);
        Again = true;
      }
    for (SelectInst *S : Order)
      if (Cand.contains(S) && !(NarrowOrCand(S->getTrueValue()) &&
                                NarrowOrCand(S->getFalseValue()))) {
        Cand.erase(S);
        Again = true;
      }
  }
  bool Changed = false;
  DenseMap<SelectInst *, Value *> NewOf;
  auto Get = [&](Value *V) -> Value * {
    if (auto *S = dyn_cast<SelectInst>(V); S && NewOf.count(S))
      return NewOf[S];
    return Narrow(V);
  };
  // compares of narrow values (or of selects becoming narrow), then the
  // selects in order (operands before users)
  SmallVector<FCmpInst *, 8> Cmps;
  for (Instruction &I : instructions(F))
    if (auto *C = dyn_cast<FCmpInst>(&I);
        C && C->getOperand(0)->getType()->getScalarType()->isFloatTy() &&
        NarrowOrCand(C->getOperand(0)) && NarrowOrCand(C->getOperand(1)) &&
        !(isa<Constant>(C->getOperand(0)) && isa<Constant>(C->getOperand(1))))
      Cmps.push_back(C);
  SmallVector<std::pair<FCmpInst *, HalfCmp>, 4> InexactCmps;
  for (Instruction &I : instructions(F))
    if (auto *C = dyn_cast<FCmpInst>(&I);
        C && C->getOperand(0)->getType()->isFloatTy() &&
        !is_contained(Cmps, C))
      if (auto HC = InexactCmp(C); HC && NarrowOrCand(HC->X))
        InexactCmps.push_back({C, *HC});
  // (a candidate operand laid out after its user: none of it)
  SmallPtrSet<SelectInst *, 8> Seen;
  for (SelectInst *S : Order) {
    Seen.insert(S);
    for (Value *V : {S->getTrueValue(), S->getFalseValue()})
      if (auto *O = dyn_cast<SelectInst>(V);
          O && Cand.contains(O) && !Seen.contains(O))
        return false;
  }
  for (SelectInst *S : Order) {
    if (!Cand.contains(S))
      continue;
    IRBuilder<> B(S);
    Value *N = B.CreateSelect(S->getCondition(), Get(S->getTrueValue()),
                              Get(S->getFalseValue()), S->getName() + ".h");
    if (auto *NI = dyn_cast<Instruction>(N))
      NI->copyMetadata(*S);
    NewOf[S] = N;
    Changed = true;
  }
  for (FCmpInst *C : Cmps) {
    IRBuilder<> B(C);
    Value *N = B.CreateFCmp(C->getPredicate(), Get(C->getOperand(0)),
                            Get(C->getOperand(1)), C->getName() + ".h");
    if (auto *NI = dyn_cast<Instruction>(N))
      NI->copyFastMathFlags(C);
    C->replaceAllUsesWith(N);
    Changed = true;
  }
  for (auto &[C, HC] : InexactCmps) {
    IRBuilder<> B(C);
    Value *N = B.CreateFCmp(HC.P, Get(HC.X), HC.K, C->getName() + ".h");
    if (auto *NI = dyn_cast<Instruction>(N))
      NI->copyFastMathFlags(C);
    C->replaceAllUsesWith(N);
    Changed = true;
  }
  for (SelectInst *S : Order)
    if (Value *N = NewOf.lookup(S)) {
      IRBuilder<> B(S);
      S->replaceAllUsesWith(B.CreateFPExt(N, S->getType()));
    }
  for (FCmpInst *C : Cmps)
    C->eraseFromParent();
  for (auto &[C, HC] : InexactCmps)
    C->eraseFromParent();
  for (SelectInst *S : reverse(Order))
    if (NewOf.count(S))
      RecursivelyDeleteTriviallyDeadInstructions(S);
  // -ext(h) as ext(-h), a 16-bit source with its negation modifier (the
  // instruction selection's extended operands are an fpext at the top)
  SmallVector<UnaryOperator *, 8> Negs;
  for (Instruction &I : instructions(F))
    if (auto *N = dyn_cast<UnaryOperator>(&I);
        N && N->getOpcode() == Instruction::FNeg &&
        isa<FPExtInst>(N->getOperand(0)) &&
        cast<FPExtInst>(N->getOperand(0))
            ->getSrcTy()
            ->getScalarType()
            ->isHalfTy())
      Negs.push_back(N);
  for (UnaryOperator *N : Negs) {
    IRBuilder<> B(N);
    auto *E = cast<FPExtInst>(N->getOperand(0));
    Value *R = B.CreateFPExt(B.CreateFNeg(E->getOperand(0)), N->getType());
    N->replaceAllUsesWith(R);
    RecursivelyDeleteTriviallyDeadInstructions(N);
    Changed = true;
  }
  return Changed;
}

static cl::opt<bool> AGXByteFloatsALU(
    "agx-byte-floats-alu", cl::init(true), cl::Hidden,
    cl::desc("A signed byte's float as (b ^ 0x6480) read as a half less "
             "1152, on the ALU, instead of the shared unit's convert"));

/// sitofp(i8 b) to float or half: the 16-bit b ^ 0x6480, b's high byte zero,
/// is the half 1024 + (b ^ 128) = 1152 + s (s the signed byte, exact: one
/// unit apart in [1024, 2048)), and less 1152 it is s exactly. An xor and a
/// 16-bit subtraction on the ALU instead of convert s8_to_f, which issues on
/// the shared integer-multiply / bit-field / convert unit (one per two
/// schedulers): gemv_q8f's weights (L15-E533).
bool AGXCGP::byteFloatsALU(Function &F) {
  if (!AGXByteFloatsALU)
    return false;
  bool Changed = false;
  std::optional<DominatorTree> DT;
  std::optional<LoopInfo> LI;
  const DataLayout &DL = F.getDataLayout();
  for (Instruction &I : make_early_inc_range(instructions(F))) {
    auto *C = dyn_cast<CastInst>(&I);
    if (!C || !isa<SIToFPInst, UIToFPInst>(C) ||
        !(C->getType()->isFloatTy() || C->getType()->isHalfTy()) ||
        !C->getOperand(0)->getType()->isIntegerTy() ||
        C->getOperand(0)->getType()->getIntegerBitWidth() > 32)
      continue;
    // the operand as U + K, U below 1024 by its known bits (a nibble, a
    // byte's zero extension: q4 weights' (q & 15) - 8): the half
    // U | 0x6400 is 1024 + U, less 1024 - K it is U + K exactly (integers
    // to 2048 are halves) (L15-E534)
    Value *U = C->getOperand(0);
    int64_t K = 0;
    {
      using namespace PatternMatch;
      const APInt *KC;
      if (match(U, m_Add(m_Value(U), m_APInt(KC))) &&
          KC->getSignificantBits() <= 12)
        K = KC->getSExtValue();
      else
        U = C->getOperand(0);
    }
    // (U + K, its sum in U's type: neither wraps there; for sitofp U's sign
    // clear, for uitofp the sum not negative)
    KnownBits KB = computeKnownBits(U, DL);
    unsigned W = U->getType()->getIntegerBitWidth();
    int64_t MaxU = int64_t(KB.getMaxValue().getZExtValue());
    bool Small = MaxU < 1024 && K >= -1024 && K <= 1024;
    if (Small && isa<SIToFPInst>(C))
      Small = !KB.Zero.isZero() && KB.countMinLeadingZeros() >= 1 &&
              MaxU + K <= (int64_t(1) << (W - 1)) - 1 &&
              K >= -(int64_t(1) << (W - 1));
    else if (Small)
      Small = K >= 0 && MaxU + K <= int64_t((uint64_t(1) << W) - 1);
    bool SignedByte = isa<SIToFPInst>(C) &&
                      C->getOperand(0)->getType()->isIntegerTy(8);
    if (!SignedByte && !Small)
      continue;
    // (in a loop, whose two constants are hoisted: alone they are two
    // mov_imm, four instructions for the convert's one)
    if (!LI) {
      DT.emplace(F);
      LI.emplace(*DT);
    }
    if (!LI->getLoopFor(C->getParent()))
      continue;
    // (only where every user reads a half source, a float's extension
    // folded: float arithmetic; a store or other use would take a
    // conversion of its own, three ALU instructions for the convert's one)
    if (!all_of(C->users(), [](User *U) {
          if (auto *II = dyn_cast<IntrinsicInst>(U))
            return II->getIntrinsicID() == Intrinsic::fma ||
                   II->getIntrinsicID() == Intrinsic::fmuladd;
          unsigned Op = cast<Instruction>(U)->getOpcode();
          return Op == Instruction::FAdd || Op == Instruction::FSub ||
                 Op == Instruction::FMul;
        }))
      continue;
    IRBuilder<> B(C);
    Value *S;
    if (Small && !SignedByte) {
      Value *Z = B.CreateZExtOrTrunc(U, B.getInt16Ty());
      Value *H = B.CreateBitCast(B.CreateOr(Z, 0x6400), B.getHalfTy());
      S = B.CreateFSub(H, ConstantFP::get(B.getHalfTy(), 1024.0 - K));
    } else {
      Value *Z = B.CreateZExt(C->getOperand(0), B.getInt16Ty());
      Value *H = B.CreateBitCast(B.CreateXor(Z, 0x6480), B.getHalfTy());
      S = B.CreateFSub(H, ConstantFP::get(B.getHalfTy(), 1152.0));
    }
    Value *R = C->getType()->isHalfTy() ? S : B.CreateFPExt(S, C->getType());
    AGX::replaceAndErase(C, R);
    Changed = true;
  }
  return Changed;
}

static cl::opt<bool> AGXConditionalSums(
    "agx-conditional-sums", cl::init(true), cl::Hidden,
    cl::desc("A running value's select(c, p + v, p) as p + select(c, v, -0) "
             "(and p * select(c, v, 1) for p * v)"));

/// select(c, p + v, p) as p + select(c, v, -0), and select(c, p * v, p) as
/// p * select(c, v, 1) (either side), where p is a running value: a phi of
/// such selects, other float arithmetic and constants (numbers, not
/// denormal floats), or another such select. p + -0 and p 1 are then p
/// itself: arithmetic gives no denormal floats (they flush) and its NaN is
/// the default one, which p + -0 gives back; halves keep their denormals,
/// which p + -0 and p 1 keep too. The select of v and a constant reads v
/// (and the compare's operands), not p and p + v: a compare-select of two
/// registers, not three, the add after it (L15-E700).
bool AGXCGP::conditionalSums(Function &F) {
  if (!AGXConditionalSums)
    return false;
  struct Cand {
    SelectInst *S;
    BinaryOperator *Op;
    Value *P, *V;
    bool OpTrue;
  };
  SmallVector<Cand, 8> Cands;
  for (Instruction &I : instructions(F)) {
    auto *S = dyn_cast<SelectInst>(&I);
    if (!S || !(S->getType()->isFloatTy() || S->getType()->isHalfTy()))
      continue;
    for (bool OpTrue : {true, false}) {
      auto *Op = dyn_cast<BinaryOperator>(OpTrue ? S->getTrueValue()
                                                 : S->getFalseValue());
      Value *P = OpTrue ? S->getFalseValue() : S->getTrueValue();
      if (!Op || !Op->hasOneUse() ||
          (Op->getOpcode() != Instruction::FAdd &&
           Op->getOpcode() != Instruction::FMul) ||
          !isa<PHINode, SelectInst>(P))
        continue;
      Value *V = Op->getOperand(0) == P   ? Op->getOperand(1)
                 : Op->getOperand(1) == P ? Op->getOperand(0)
                                          : nullptr;
      if (!V || V == P)
        continue;
      Cands.push_back({S, Op, P, V, OpTrue});
      break;
    }
  }
  if (Cands.empty())
    return false;
  // The values p + -0 (p 1) gives back: the candidates still in the set
  // (which become arithmetic), arithmetic, constants, and phis of those.
  SmallPtrSet<Value *, 8> Set;
  for (Cand &C : Cands)
    Set.insert(C.S);
  std::function<bool(Value *, SmallPtrSetImpl<PHINode *> &)> Canon =
      [&](Value *X, SmallPtrSetImpl<PHINode *> &Seen) -> bool {
    if (auto *CF = dyn_cast<ConstantFP>(X))
      return !CF->isNaN() &&
             !(CF->getType()->isFloatTy() && CF->getValueAPF().isDenormal());
    if (Set.count(X))
      return true;
    if (auto *BO = dyn_cast<BinaryOperator>(X))
      return BO->getOpcode() == Instruction::FAdd ||
             BO->getOpcode() == Instruction::FSub ||
             BO->getOpcode() == Instruction::FMul ||
             BO->getOpcode() == Instruction::FDiv;
    if (auto *II = dyn_cast<IntrinsicInst>(X))
      return II->getIntrinsicID() == Intrinsic::fma ||
             II->getIntrinsicID() == Intrinsic::fmuladd;
    if (auto *Phi = dyn_cast<PHINode>(X)) {
      if (!Seen.insert(Phi).second)
        return true;
      return all_of(Phi->incoming_values(),
                    [&](Value *In) { return Canon(In, Seen); });
    }
    return false;
  };
  for (bool Removed = true; Removed;) {
    Removed = false;
    for (Cand &C : Cands) {
      if (!Set.count(C.S))
        continue;
      SmallPtrSet<PHINode *, 8> Seen;
      if (!Canon(C.P, Seen)) {
        Set.erase(C.S);
        Removed = true;
      }
    }
  }
  bool Changed = false;
  for (Cand &C : Cands) {
    if (!Set.count(C.S))
      continue;
    // (p and v again: an earlier candidate's select replaced in them)
    C.P = C.OpTrue ? C.S->getFalseValue() : C.S->getTrueValue();
    C.V = C.Op->getOperand(0) == C.P ? C.Op->getOperand(1)
                                     : C.Op->getOperand(0);
    Type *Ty = C.S->getType();
    bool Add = C.Op->getOpcode() == Instruction::FAdd;
    Constant *Id = Add ? (C.Op->hasNoSignedZeros()
                              ? ConstantFP::get(Ty, 0.0)
                              : ConstantFP::getNegativeZero(Ty))
                       : ConstantFP::get(Ty, 1.0);
    IRBuilder<> B(C.S);
    Value *NS = C.OpTrue ? B.CreateSelect(C.S->getCondition(), C.V, Id)
                         : B.CreateSelect(C.S->getCondition(), Id, C.V);
    auto *N = cast<Instruction>(
        B.CreateBinOp(C.Op->getOpcode(), C.P, NS));
    N->copyIRFlags(C.Op);
    N->takeName(C.S);
    C.S->replaceAllUsesWith(N);
    C.S->eraseFromParent();
    C.Op->eraseFromParent();
    Changed = true;
  }
  return Changed;
}

/// powi(x, n) with a variable n (float, half or bfloat, in float):
/// pow(|x|, n) (AGX has no powi library function, and SelectionDAG's
/// fallback, pow(x, n), is NaN for a negative x), with the sign of x for an
/// odd n. A constant n is left to SelectionDAG's multiplications.
static bool expandPowI(Function &F) {
  SmallVector<IntrinsicInst *, 4> Calls;
  for (Instruction &I : instructions(F))
    if (auto *II = dyn_cast<IntrinsicInst>(&I);
        II && II->getIntrinsicID() == Intrinsic::powi &&
        !isa<Constant>(II->getArgOperand(1)) &&
        (II->getType()->isFloatTy() || II->getType()->isHalfTy() ||
         II->getType()->isBFloatTy()))
      Calls.push_back(II);
  for (IntrinsicInst *II : Calls) {
    IRBuilder<> B(II);
    B.setFastMathFlags(II->getFastMathFlags());
    Type *F32 = B.getFloatTy();
    Value *X = B.CreateFPExt(II->getArgOperand(0), F32);
    Value *N = II->getArgOperand(1);
    Value *Mag = B.CreateBinaryIntrinsic(
        Intrinsic::pow, B.CreateUnaryIntrinsic(Intrinsic::fabs, X),
        B.CreateSIToFP(N, F32));
    Value *Odd = B.CreateTrunc(N, B.getInt1Ty());
    Value *R = B.CreateCopySign(
        Mag, B.CreateSelect(Odd, X, ConstantFP::get(F32, 1.0)));
    R = B.CreateFPTrunc(R, II->getType());
    AGX::replaceAndErase(II, R);
  }
  return !Calls.empty();
}

/// frem of float, half and bfloat (in float): fmod, exact (an fmod of
/// half or bfloat values is one, so the truncation back is exact). A step reduces a by a
/// divisor d with a / d < 2^24: q = trunc(a / d) is the integer part n or,
/// rounded up, n + 1 (the quotient is correctly rounded and n representable),
/// so the remainder is a - q d or a - (q - 1) d, whichever is in [0, d)
/// (exact, or flushed). While a exceeds b 2^23 by more than an exponent
/// step, a is first reduced by b 2^j, a multiple of b, with a / (b 2^j) <
/// 2^24 (each step takes 23 bits off the exponent). A denormal b (IEEE float)
/// is normalized by 2^24 for the loop, with a last step by b itself. The
/// result has the sign of a; fmod(x, +-inf) is x (also a denormal x), and
/// NaN for an infinite or NaN x, a NaN or zero y.
static bool expandFRem(Function &F, const AGXSubtarget &ST) {
  SmallVector<BinaryOperator *, 4> Rems;
  for (Instruction &I : instructions(F))
    if (I.getOpcode() == Instruction::FRem &&
        (I.getType()->isFloatTy() || I.getType()->isHalfTy() ||
         I.getType()->isBFloatTy()))
      Rems.push_back(cast<BinaryOperator>(&I));
  bool DenormalB =
      ST.hasIEEEFP32() &&
      F.getDenormalMode(APFloat::IEEEsingle()).Input == DenormalMode::IEEE;
  for (BinaryOperator *Rem : Rems) {
    LLVMContext &Ctx = F.getContext();
    BasicBlock *Before = Rem->getParent();
    BasicBlock *After = Before->splitBasicBlock(Rem, "frem.done");
    BasicBlock *Header = BasicBlock::Create(Ctx, "frem.loop", &F, After);
    BasicBlock *Body = BasicBlock::Create(Ctx, "frem.reduce", &F, After);
    Before->getTerminator()->eraseFromParent();

    IRBuilder<> B(Before);
    Type *F32 = B.getFloatTy(), *I32 = B.getInt32Ty();
    auto K = [&](float V) { return ConstantFP::get(F32, V); };
    auto Bits = [&](Value *V) { return B.CreateBitCast(V, I32); };
    auto Exponent = [&](Value *V) { return B.CreateLShr(Bits(V), 23); };
    // a mod d for a / d < 2^24 (a, d positive)
    auto Step = [&](Value *A, Value *D) {
      Value *Q = B.CreateUnaryIntrinsic(Intrinsic::trunc, B.CreateFDiv(A, D));
      auto Rem = [&](Value *Q) {
        return B.CreateIntrinsic(Intrinsic::fma, {F32},
                                 {B.CreateFNeg(Q), D, A});
      };
      // With q one too large, a - (q - 1) d is the remainder (below d);
      // with the right q it is at least d. (a - q d < 0 would not show an
      // overestimate whose remainder is flushed.)
      Value *Low = Rem(B.CreateFSub(Q, K(1.0f)));
      return B.CreateSelect(B.CreateFCmpOLT(Low, D), Low, Rem(Q));
    };

    Value *X = B.CreateFPExt(Rem->getOperand(0), F32);
    Value *Y = B.CreateFPExt(Rem->getOperand(1), F32);
    Value *AX = B.CreateUnaryIntrinsic(Intrinsic::fabs, X);
    Value *AY = B.CreateUnaryIntrinsic(Intrinsic::fabs, Y);
    Value *BN = AY;
    if (DenormalB)
      BN = B.CreateSelect(B.CreateFCmpOLT(AY, K(0x1p-126f)),
                          B.CreateFMul(AY, K(0x1p24f)), AY);
    // NaN, or x itself for an infinite y: no reduction.
    Value *NaN = B.CreateOr(B.CreateFCmpUGE(AX, K(INFINITY)),
                            B.CreateFCmpULE(BN, K(0.0f)));
    Value *YInf = B.CreateFCmpOEQ(AY, K(INFINITY));
    Value *Start = B.CreateSelect(B.CreateOr(NaN, YInf), K(0.0f), AX);
    Value *EB = Exponent(BN);
    B.CreateBr(Header);

    B.SetInsertPoint(Header);
    PHINode *A = B.CreatePHI(F32, 2);
    A->addIncoming(Start, Before);
    Value *J = B.CreateSub(B.CreateSub(Exponent(A), EB), B.getInt32(23));
    B.CreateCondBr(B.CreateICmpSGT(J, B.getInt32(0)), Body, After);

    B.SetInsertPoint(Body);
    Value *BK = B.CreateBitCast(B.CreateAdd(Bits(BN), B.CreateShl(J, 23)), F32);
    A->addIncoming(Step(A, BK), Body);
    B.CreateBr(Header);

    B.SetInsertPoint(Rem);
    Value *R = Step(A, BN);
    if (DenormalB)
      R = Step(R, AY);
    R = B.CreateCopySign(R, X);
    R = B.CreateSelect(YInf, X, R);
    R = B.CreateSelect(NaN, K(NAN), R);
    R = B.CreateFPTrunc(R, Rem->getType());
    AGX::replaceAndErase(Rem, R);
  }
  return !Rems.empty();
}

static cl::opt<bool> AGXIntToBFloatOnce(
    "agx-int-to-bf16-once", cl::init(true), cl::Hidden,
    cl::desc("Convert integers of more than 24 bits to bfloat with one "
             "rounding (rounded to odd at 24 bits first)"));

static cl::opt<bool> AGXIntToBFloatRTZ(
    "agx-int-to-bf16-rtz", cl::init(true), cl::Hidden,
    cl::desc("A 32-bit integer to bfloat rounded to odd through the float "
             "conversion toward zero"));

/// sitofp / uitofp of an integer of more than 24 bits to bfloat, rounded once:
/// instruction selection converts to float (rounded) and rounds that to
/// bfloat again, which is wrong where the first rounding lands on a bfloat
/// halfway point (21430271 came out 0x4ba4, not 0x4ba3). |x| is first rounded
/// to odd at 24 significant bits (the bits below cleared, the lowest kept one
/// set where any of them was): that converts to float exactly, and rounding
/// it to nearest bfloat is rounding x once (float keeps the 2 extra bits).
static bool convertIntsToBFloatOnce(Function &F) {
  if (!AGXIntToBFloatOnce)
    return false;
  SmallVector<CastInst *, 4> Casts;
  for (Instruction &I : instructions(F))
    if (auto *C = dyn_cast<CastInst>(&I);
        C && isa<SIToFPInst, UIToFPInst>(C) && C->getType()->isBFloatTy() &&
        C->getSrcTy()->getIntegerBitWidth() > 24)
      Casts.push_back(C);
  for (CastInst *C : Casts) {
    IRBuilder<> B(C);
    Value *X = C->getOperand(0);
    auto *Ty = cast<IntegerType>(X->getType());
    unsigned W = Ty->getBitWidth();
    bool Signed = isa<SIToFPInst>(C);
    auto K = [&](uint64_t V) { return ConstantInt::get(Ty, V); };
    // 32 bits: the float conversion toward zero, made odd where it was
    // inexact (the conversion back differs), is x rounded to odd at 24 bits,
    // signed or not (toward zero rounds the magnitude); then its bits
    // rounded to nearest bfloat (never a NaN) (L15-E316).
    if (W == 32 && AGXIntToBFloatRTZ) {
      Value *F = B.CreateIntrinsic(Signed ? Intrinsic::agx_sitofp_rtz
                                          : Intrinsic::agx_uitofp_rtz,
                                   {}, {X});
      Value *Back = Signed ? B.CreateFPToSI(F, Ty) : B.CreateFPToUI(F, Ty);
      Value *Bits = B.CreateBitCast(F, Ty);
      Value *Odd = B.CreateOr(Bits, B.CreateZExt(B.CreateICmpNE(Back, X), Ty));
      Value *Lsb = B.CreateAnd(B.CreateLShr(Odd, 16), K(1));
      Value *R16 = B.CreateTrunc(
          B.CreateLShr(B.CreateAdd(Odd, B.CreateAdd(Lsb, K(0x7fff))), 16),
          B.getInt16Ty());
      Value *R = B.CreateBitCast(R16, C->getType());
      AGX::replaceAndErase(C, R);
      continue;
    }
    Value *A = Signed ? B.CreateBinaryIntrinsic(Intrinsic::abs, X, B.getFalse())
                      : X;
    // bits below the 24 significant ones: max(W - ctlz(a) - 24, 0)
    Value *S = B.CreateSub(K(W - 24),
                           B.CreateBinaryIntrinsic(
                               Intrinsic::umin,
                               B.CreateBinaryIntrinsic(Intrinsic::ctlz, A,
                                                       B.getFalse()),
                               K(W - 24)));
    Value *Low = B.CreateSub(B.CreateShl(K(1), S), K(1));
    Value *Sticky = B.CreateZExt(B.CreateICmpNE(B.CreateAnd(A, Low), K(0)), Ty);
    Value *Odd = B.CreateOr(B.CreateAnd(A, B.CreateNot(Low)),
                            B.CreateShl(Sticky, S));
    Value *R = B.CreateFPTrunc(B.CreateUIToFP(Odd, B.getFloatTy()),
                               C->getType());
    if (Signed)
      R = B.CreateSelect(B.CreateICmpSLT(X, K(0)), B.CreateFNeg(R), R);
    AGX::replaceAndErase(C, R);
  }
  return !Casts.empty();
}

/// lround / llround / lrint / llrint (no libcalls on AGX; half could not be
/// selected): the integral value (round: halfway away from zero; rint: to
/// nearest even, the only rounding direction here) converted, frozen (an
/// out-of-range or NaN operand gives an unspecified value, not poison).
static bool expandRoundToInt(Function &F) {
  SmallVector<IntrinsicInst *, 4> Calls;
  for (Instruction &I : instructions(F))
    if (auto *II = dyn_cast<IntrinsicInst>(&I))
      switch (II->getIntrinsicID()) {
      case Intrinsic::lround:
      case Intrinsic::llround:
      case Intrinsic::lrint:
      case Intrinsic::llrint:
        Calls.push_back(II);
        break;
      default:
        break;
      }
  for (IntrinsicInst *II : Calls) {
    IRBuilder<> B(II);
    Intrinsic::ID ID = II->getIntrinsicID();
    bool Away = ID == Intrinsic::lround || ID == Intrinsic::llround;
    Value *X = II->getArgOperand(0);
    Value *R = B.CreateUnaryIntrinsic(Away ? Intrinsic::round : Intrinsic::rint, X);
    R = B.CreateFreeze(B.CreateFPToSI(R, II->getType()));
    AGX::replaceAndErase(II, R);
  }
  return !Calls.empty();
}

static cl::opt<bool> AGXExpBelowLoopMax(
    "agx-exp-below-loop-max",
    cl::desc("exp(x - m) without its overflow tests where m is an earlier "
             "loop's maximum of the values x reads"),
    cl::init(true), cl::Hidden);

/// m with its single-incoming phis (LCSSA) looked through.
static Value *stripSinglePhis(Value *V) {
  while (auto *P = dyn_cast<PHINode>(V)) {
    if (P->getNumIncomingValues() != 1)
      break;
    V = P->getIncomingValue(0);
  }
  return V;
}

static cl::opt<bool> AGXExpExtendedLoads(
    "agx-exp-extended-loads", cl::init(true), cl::Hidden,
    cl::desc("agx-exp-below-loop-max also where both loops extend their "
             "loads (halves) to float"));

static cl::opt<bool> AGXExpMaskedMax(
    "agx-exp-masked-max", cl::init(true), cl::Hidden,
    cl::desc("agx-exp-below-loop-max also for a maximum of select(c, -inf, "
             "x) whose exp is used only where the same c is false"));

static cl::opt<bool> AGXExpInPlaceStores(
    "agx-exp-in-place-stores", cl::init(true), cl::Hidden,
    cl::desc("exp(x - m) below an earlier loop's maximum also where x's "
             "loop stores to the address it loaded x from"));

/// The addresses P takes in L's iterations, each accessing Size bytes, do
/// not overlap: P is invariant terms plus one of an affine recurrence of L
/// with a constant step, through zero or sign extensions and a constant
/// scale at least Size whose product cannot wrap, the recurrence not
/// wrapping (its width) over L's maximum trip.
static bool disjointIterations(const SCEV *P, const Loop *L,
                               ScalarEvolution &SE, uint64_t Size) {
  const SCEV *BTC = SE.getConstantMaxBackedgeTakenCount(L);
  auto *N = dyn_cast<SCEVConstant>(BTC);
  if (!N || N->getAPInt().getActiveBits() > 32)
    return false;
  APInt Back = N->getAPInt().zext(128);
  // the variant operand of a sum
  while (auto *A = dyn_cast<SCEVAddExpr>(P)) {
    const SCEV *V = nullptr;
    for (const SCEV *Op : A->operands())
      if (!SE.isLoopInvariant(Op, L)) {
        if (V)
          return false;
        V = Op;
      }
    if (!V)
      return false;
    P = V;
  }
  // a scale: c * ext(r), c at least Size, c * 2^width(r) within P's width
  uint64_t Scale = 1;
  if (auto *M = dyn_cast<SCEVMulExpr>(P)) {
    auto *C = dyn_cast<SCEVConstant>(M->getOperand(0));
    if (M->getNumOperands() != 2 || !C || C->getAPInt().isNegative() ||
        C->getAPInt().getActiveBits() > 32)
      return false;
    Scale = C->getAPInt().getZExtValue();
    P = M->getOperand(1);
    auto *Ext = dyn_cast<SCEVCastExpr>(P);
    if (!isa_and_nonnull<SCEVZeroExtendExpr, SCEVSignExtendExpr>(Ext))
      return false;
    unsigned From = Ext->getOperand()->getType()->getScalarSizeInBits();
    unsigned To = Ext->getType()->getScalarSizeInBits();
    if (From > 64 || To > 64 ||
        !(APInt(128, Scale) << From).ule(APInt(128, 1) << To))
      return false;
  }
  while (isa<SCEVZeroExtendExpr, SCEVSignExtendExpr>(P))
    P = cast<SCEVCastExpr>(P)->getOperand();
  auto *R = dyn_cast<SCEVAddRecExpr>(P);
  if (!R || R->getLoop() != L || !R->isAffine())
    return false;
  auto *S = dyn_cast<SCEVConstant>(R->getStepRecurrence(SE));
  if (!S || S->getAPInt().isZero())
    return false;
  unsigned W = R->getType()->getScalarSizeInBits();
  APInt Step = S->getAPInt().abs().zext(128);
  // r's values distinct mod 2^w: every difference j s, 0 < j <= the
  // backedge-taken count,
  // below 2^w; then the addresses differ by at least the step (unscaled)
  // or the scale, and at most 2^w less that.
  APInt Span = Step * Back;
  APInt Top = APInt(128, 1) << W;
  if (Scale == 1)
    return Step.uge(Size) && (Span + Size).ule(Top);
  return Scale >= Size && Span.ult(Top);
}

/// exp(x - m) where m is an earlier loop's running maximum (maxnum,
/// maximumnum or maximum, every iteration) of a load whose address
/// recurrence {s, +, t} is x's load's, x's loop running at most as many
/// iterations, and nothing that writes memory or synchronizes between the
/// two (but x's loop's stores to x's own address after the load, no two
/// iterations overlapping): each x is a value the maximum took in, so x - m is at most 0 (or a
/// denormal where the maximum's comparison flushes) or a NaN, and e^(x - m)
/// does not overflow (a softmax's or cross-entropy's second pass).
/// m where M decodes the SIMD-group's signed maximum of m's order-preserving
/// integer encoding (MLIR's maximumf subgroup reduction), with a NaN m
/// encoded as 0x7fc00000, above every number:
///   M = float((r < 0 ? 0x7fffffff : 0) ^ r), r = simd.reduce(c, smax),
///   c = m uno m ? 0x7fc00000 : (b < 0 ? 0x7fffffff : 0) ^ b, b = bits(m).
/// M is then a NaN or the largest lane's m, at least this lane's own.
Value *AGXCGP::orderedSIMDMaxOf(Value *M) {
  using namespace PatternMatch;
  auto Ord = [](Value *V) -> Value * {
    Value *X, *Y;
    if (match(V, m_c_Xor(m_Select(m_SpecificICmp(ICmpInst::ICMP_SLT,
                                                 m_Value(X), m_Zero()),
                                  m_SpecificInt(0x7fffffff), m_Zero()),
                         m_Value(Y))) &&
        X == Y)
      return X;
    return nullptr;
  };
  Value *E;
  if (!M->getType()->isFloatTy() || !match(M, m_BitCast(m_Value(E))))
    return nullptr;
  auto *R = dyn_cast_or_null<IntrinsicInst>(Ord(E));
  if (!R || R->getIntrinsicID() != Intrinsic::agx_simd_reduce ||
      !match(R->getArgOperand(1), m_SpecificInt(AGX::SIMD_SMAX)))
    return nullptr;
  Value *Cond, *C;
  if (!match(R->getArgOperand(0),
             m_Select(m_Value(Cond), m_SpecificInt(0x7fc00000), m_Value(C))))
    return nullptr;
  Value *B = Ord(C), *Mv;
  if (!B || !match(B, m_BitCast(m_Value(Mv))) || !Mv->getType()->isFloatTy())
    return nullptr;
  // (uno with itself or with a number)
  CmpPredicate P;
  Value *O;
  if (!match(Cond, m_FCmp(P, m_Specific(Mv), m_Value(O))) ||
      P != FCmpInst::FCMP_UNO ||
      !(O == Mv || (isa<ConstantFP>(O) && !cast<ConstantFP>(O)->isNaN())))
    return nullptr;
  return Mv;
}

static bool expBelowLoopMax(IntrinsicInst *E, LoopInfo &LI,
                            ScalarEvolution &SE) {
  using namespace PatternMatch;
  Value *X, *M;
  if (!match(E->getArgOperand(0), m_FSub(m_Value(X), m_Value(M))) ||
      !E->getType()->isFloatTy())
    return false;
  // A SIMD-group's maximum of it (fmax: NaN-dropping, at least this lane's
  // own value, which it takes in where the reduction runs).
  if (auto *R = dyn_cast<IntrinsicInst>(M);
      R && R->getIntrinsicID() == Intrinsic::agx_simd_reduce &&
      match(R->getArgOperand(1), m_SpecificInt(AGX::SIMD_FMAX)))
    M = R->getArgOperand(0);
  else if (Value *Mv = orderedSIMDMaxOf(M))
    M = Mv;
  // L1's value after it, or (a phi) another where L1 did not run, which L2
  // then does not either (the same guard): the exponential only runs in L2.
  PHINode *Exit = dyn_cast<PHINode>(M);
  Value *MV = stripSinglePhis(M);
  if (Exit && Exit->getNumIncomingValues() > 1) {
    MV = nullptr;
    for (Value *In : Exit->incoming_values())
      if (auto *II = dyn_cast<IntrinsicInst>(stripSinglePhis(In)))
        MV = II;
  }
  auto *U = dyn_cast_or_null<IntrinsicInst>(MV);
  if (!U || !(U->getIntrinsicID() == Intrinsic::maxnum ||
              U->getIntrinsicID() == Intrinsic::maximumnum ||
              U->getIntrinsicID() == Intrinsic::maximum))
    return false;
  Loop *L1 = LI.getLoopFor(U->getParent());
  // (or both extensions of loads, the same exact map of the loaded values:
  // a row of halves, L15-E461)
  bool XExt = false;
  if (auto *E2 = dyn_cast<FPExtInst>(X); E2 && AGXExpExtendedLoads) {
    X = E2->getOperand(0);
    XExt = true;
  }
  auto *L2Load = dyn_cast<LoadInst>(X);
  if (!L1 || !L2Load || !L2Load->isSimple())
    return false;
  Loop *L2 = LI.getLoopFor(L2Load->getParent());
  BasicBlock *Latch1 = L1->getLoopLatch();
  if (!L2 || L1 == L2 || L1->contains(L2) || L2->contains(L1) || !Latch1)
    return false;
  // u = max(p, v) with p the header phi it updates, v a load of L1
  PHINode *P = nullptr;
  LoadInst *V = nullptr;
  ICmpInst *Mask = nullptr;
  bool MaskOnTrue = false;
  for (unsigned I = 0; I < 2; ++I) {
    auto *Phi = dyn_cast<PHINode>(U->getArgOperand(I));
    // (or the frozen load, the same value: a load reads no poison here)
    Value *A = U->getArgOperand(1 - I);
    if (auto *Fr = dyn_cast<FreezeInst>(A))
      A = Fr->getOperand(0);
    // (or the load where c1 is false, -inf where it is true: a masked
    // maximum, whose exp the loop with it uses only where the same
    // condition is false, L15-E455)
    ICmpInst *C = nullptr;
    bool OnTrue = false;
    if (auto *S = dyn_cast<SelectInst>(A); S && AGXExpMaskedMax) {
      auto NegInf = [](Value *K) {
        auto *CF = dyn_cast<ConstantFP>(K);
        return CF && CF->isInfinity() && CF->isNegative();
      };
      Value *Ld = nullptr;
      if (NegInf(S->getTrueValue()))
        Ld = S->getFalseValue();
      else if (NegInf(S->getFalseValue()))
        Ld = S->getTrueValue(), OnTrue = true;
      C = dyn_cast<ICmpInst>(S->getCondition());
      if (Ld && C) {
        if (auto *Fr = dyn_cast<FreezeInst>(Ld))
          Ld = Fr->getOperand(0);
        A = Ld;
      } else {
        C = nullptr;
      }
    }
    bool AExt = false;
    if (auto *E1 = dyn_cast<FPExtInst>(A); E1 && AGXExpExtendedLoads) {
      A = E1->getOperand(0);
      AExt = true;
      if (auto *Fr = dyn_cast<FreezeInst>(A))
        A = Fr->getOperand(0);
    }
    auto *Ld = AExt == XExt ? dyn_cast<LoadInst>(A) : nullptr;
    if (Phi && Ld && Phi->getParent() == L1->getHeader() &&
        Phi->getIncomingValueForBlock(Latch1) == U)
      P = Phi, V = Ld, Mask = C, MaskOnTrue = OnTrue;
  }
  if (!P || !V || !V->isSimple() || V->getType() != X->getType() ||
      !L1->contains(V))
    return false;
  // both every iteration
  DominatorTree DT(*E->getFunction());
  if (Exit && Exit->getNumIncomingValues() > 1) {
    CondBrInst *G1 = L1->getLoopGuardBranch(), *G2 = L2->getLoopGuardBranch();
    if (!G1 || !G2 || G1->getCondition() != G2->getCondition() ||
        (G1->getSuccessor(0) == L1->getLoopPreheader()) !=
            (G2->getSuccessor(0) == L2->getLoopPreheader()))
      return false;
    for (unsigned I = 0, N = Exit->getNumIncomingValues(); I < N; ++I)
      if (stripSinglePhis(Exit->getIncomingValue(I)) != U &&
          isPotentiallyReachable(L1->getHeader(), Exit->getIncomingBlock(I),
                                 nullptr, &DT))
        return false;
  }
  if (!DT.dominates(V->getParent(), Latch1) ||
      !DT.dominates(U->getParent(), Latch1))
    return false;
  // The addresses the same function of the iteration: their expressions the
  // same but for L1's recurrences in the one where the other has L2's, with
  // the same operands (sext {r, +, 1} of each loop: iteration k of either
  // reads one address). L1 runs at most once before the load: its maximum
  // is the value of u after its last iteration.
  std::function<bool(const SCEV *, const SCEV *)> Same =
      [&](const SCEV *S1, const SCEV *S2) -> bool {
    if (S1 == S2)
      return SE.isLoopInvariant(S1, L1) && SE.isLoopInvariant(S1, L2);
    if (S1->getSCEVType() != S2->getSCEVType() ||
        S1->getType() != S2->getType())
      return false;
    if (auto *R1 = dyn_cast<SCEVAddRecExpr>(S1)) {
      auto *R2 = cast<SCEVAddRecExpr>(S2);
      if (R1->getLoop() != L1 || R2->getLoop() != L2 ||
          R1->getNumOperands() != R2->getNumOperands())
        return false;
      for (unsigned I = 0, N = R1->getNumOperands(); I < N; ++I)
        if (!Same(R1->getOperand(I), R2->getOperand(I)))
          return false;
      return true;
    }
    if (auto *C1 = dyn_cast<SCEVCastExpr>(S1))
      return Same(C1->getOperand(), cast<SCEVCastExpr>(S2)->getOperand());
    if (auto *N1 = dyn_cast<SCEVNAryExpr>(S1)) {
      auto *N2 = cast<SCEVNAryExpr>(S2);
      if (N1->getNumOperands() != N2->getNumOperands())
        return false;
      for (unsigned I = 0, N = N1->getNumOperands(); I < N; ++I)
        if (!Same(N1->getOperand(I), N2->getOperand(I)))
          return false;
      return true;
    }
    return false;
  };
  if (!Same(SE.getSCEV(V->getPointerOperand()),
            SE.getSCEV(L2Load->getPointerOperand())))
    return false;
  // a masked maximum: every use of the exp a select of it where the same
  // condition of the iteration (the same compare of the same functions of
  // it) has the value that the maximum took the load with
  if (Mask) {
    if (E->use_empty())
      return false;
    for (User *Us : E->users()) {
      auto *S = dyn_cast<SelectInst>(Us);
      auto *C2 = S ? dyn_cast<ICmpInst>(S->getCondition()) : nullptr;
      if (!C2 || C2->getPredicate() != Mask->getPredicate() ||
          !L2->contains(S) || S->getCondition() == E ||
          (MaskOnTrue ? S->getTrueValue() : S->getFalseValue()) != E ||
          (MaskOnTrue ? S->getFalseValue() : S->getTrueValue()) == E ||
          !Same(SE.getSCEV(Mask->getOperand(0)), SE.getSCEV(C2->getOperand(0))) ||
          !Same(SE.getSCEV(Mask->getOperand(1)), SE.getSCEV(C2->getOperand(1))))
        return false;
    }
  }
  if (L1->getLoopDepth() != 1 || L2->getLoopDepth() != 1)
    return false;
  const SCEV *B1 = SE.getBackedgeTakenCount(L1);
  const SCEV *B2 = SE.getBackedgeTakenCount(L2);
  if (isa<SCEVCouldNotCompute>(B1) || isa<SCEVCouldNotCompute>(B2))
    return false;
  // (counts of loops over counters of different widths compared at the
  // wider, both unsigned: a row's maximum over an i32 counter and its sum
  // over an i64 one asserted in SCEV's compare, L15-E743)
  if (B1->getType() != B2->getType()) {
    Type *W = SE.getWiderType(B1->getType(), B2->getType());
    B1 = SE.getNoopOrZeroExtend(B1, W);
    B2 = SE.getNoopOrZeroExtend(B2, W);
  }
  if (!(B1 == B2 || SE.isKnownPredicate(ICmpInst::ICMP_ULE, B2, B1)))
    return false;
  // nothing between L1 and the load writes memory or waits for other threads
  // but, in L2 (an in-place pass: softmax's third), a store after the load
  // to its own address, which no other iteration's access overlaps
  // (L15-E387)
  const SCEV *P2 = SE.getSCEV(L2Load->getPointerOperand());
  const DataLayout &DL = E->getDataLayout();
  auto OwnStore = [&](Instruction &I) {
    auto *St = dyn_cast<StoreInst>(&I);
    return AGXExpInPlaceStores && St && St->isSimple() && L2->contains(St) &&
           SE.getSCEV(St->getPointerOperand()) == P2 &&
           DT.dominates(L2Load, St) &&
           disjointIterations(P2, L2, SE,
                              std::max(DL.getTypeStoreSize(X->getType()),
                                       DL.getTypeStoreSize(
                                           St->getValueOperand()->getType()))
                                  .getFixedValue());
  };
  BasicBlock *H1 = L1->getHeader(), *To = L2Load->getParent();
  for (BasicBlock &BB : *E->getFunction()) {
    if (!isPotentiallyReachable(H1, &BB, nullptr, &DT, &LI) ||
        !isPotentiallyReachable(&BB, To, nullptr, &DT, &LI))
      continue;
    for (Instruction &I : BB)
      // (barriers have side effects; a SIMD-group reduction does not
      // touch memory)
      if ((I.mayWriteToMemory() || I.mayHaveSideEffects() ||
           (isa<CallBase>(I) && !isa<IntrinsicInst>(I))) &&
          !OwnStore(I))
        return false;
  }
  return true;
}

/// The exps expBelowLoopMax finds, marked (!agx.exp.below.max) at the start
/// of the pass: the deferred maximum reductions rewrite the loop's maximum
/// that it matches (L15-E450).
void AGXCGP::markExpsBelowLoopMax(Function &F) {
  if (!AGXExpBelowLoopMax || F.isDeclaration())
    return;
  SmallVector<IntrinsicInst *, 4> Exps;
  for (Instruction &I : instructions(F))
    if (auto *II = dyn_cast<IntrinsicInst>(&I);
        II && isExpOfAnyBase(II->getIntrinsicID()))
      Exps.push_back(II);
  if (Exps.empty())
    return;
  DominatorTree DT(F);
  LoopInfo LI(DT);
  OwnScalarEvolution OwnSE(F, DT, LI);
  ScalarEvolution &SE = OwnSE.SE;
  for (IntrinsicInst *II : Exps)
    if (expBelowLoopMax(II, LI, SE))
      II->setMetadata("agx.exp.below.max", MDNode::get(F.getContext(), {}));
}

static cl::opt<bool> AGXMarkExpsBelowMaxEarly(
    "agx-mark-exps-below-max-early", cl::init(true), cl::Hidden,
    cl::desc("Mark the exps below another loop's maximum in opt, before the "
             "loop unroller (whose copies of the loops it does not match)"));

PreservedAnalyses AGXMarkExpsBelowMaxPass::run(Function &F,
                                               FunctionAnalysisManager &) {
  if (AGXMarkExpsBelowMaxEarly)
    markExpsBelowLoopMax(F);
  // (metadata only)
  return PreservedAnalyses::all();
}

static cl::opt<bool> AGXReciprocalAboveOne(
    "agx-reciprocal-above-one", cl::init(true), cl::Hidden,
    cl::desc("1 / (e^x + c), c >= 1, as the reciprocal step without the "
             "division's scaling and NaN select"));

static cl::opt<bool> AGXReciprocalAboveOneNonNegative(
    "agx-reciprocal-above-one-non-negative", cl::init(true), cl::Hidden,
    cl::desc("1 / (a + c) and 1 / fma(k, a, c), a never below 0, k > 0, "
             "c >= 1, as 1 / (e^x + c)"));

static cl::opt<bool> AGXQuotientAboveOne(
    "agx-quotient-above-one", cl::init(true), cl::Hidden,
    cl::desc("(c' - e) / (e + c), e an exponential of a non-positive value, "
             "as Markstein's quotient step without the division's scaling"));

static cl::opt<bool> AGXSiluQuotient(
    "agx-silu-quotient", cl::init(true), cl::Hidden,
    cl::desc("x / (e^-x + 1) as a scaled Markstein quotient step"));

/// The final NaN select of silu's quotient and 1 / sqrt's reciprocal on the
/// result being a NaN instead of the residual: the same values (a finite
/// residual's step is finite there), and a compare-select of two registers,
/// not three (L15-E699).
static cl::opt<bool> AGXQuotientNaNSelect(
    "agx-quotient-nan-select", cl::init(true), cl::Hidden,
    cl::desc("silu's and 1 / sqrt's NaN select on the result, not the "
             "residual"));

static cl::opt<bool> AGXReciprocalFiniteExp(
    "agx-reciprocal-finite-exp", cl::init(true), cl::Hidden,
    cl::desc("1 / (e^x + c): e^x past its overflow bound as 2^127, not +inf, "
             "and no select of the reciprocal past 2^126"));

static cl::opt<bool> AGXReciprocalConverted(
    "agx-reciprocal-converted", cl::init(true), cl::Hidden,
    cl::desc("1 / (a converted 32-bit integer or widened half) as the "
             "reciprocal step without the division's scaling"));

static cl::opt<bool> AGXReciprocalSqrt(
    "agx-reciprocal-sqrt", cl::init(true), cl::Hidden,
    cl::desc("1 / sqrt(v) as the reciprocal step without the division's "
             "scaling"));

/// 1 / d for d = e^x + c (exp, exp2 or exp10; c >= 1 a constant): d is at
/// least 1 or a NaN, so the division's scaling of d's exponent (whose rcp and
/// fmas scale with it while 1 / d is a normal float) and its NaN select
/// (rcp's NaN goes through the fmas) are not needed: the correctly rounded
/// reciprocal y0 + y0 (1 - d y0) (as in tanh), and +0 past 2^126 where the
/// quotient flushes (+inf included) (L15-E282).
///
/// 1 / sqrt(v) (math.rsqrt) likewise: a square root is +-0, +inf, a NaN or a
/// normal float in [2^-75, 2^64], whose reciprocal is normal; at +-0 and +inf
/// the step's residual 1 - d y0 is a NaN, and rcp's own +-inf and +0 are the
/// quotient (as for a NaN d): rcp, two fmas and a select (L15-E283).
static cl::opt<bool> AGXTanhPlusOne(
    "agx-tanh-plus-one", cl::init(true), cl::Hidden,
    cl::desc("1 + tanh(t) as 2 / (1 + e^-2t), 1 - tanh(t) as 2 / (1 + e^2t)"));

/// 1 + tanh(t) (GELU's tanh form, 0.5 a (1 + tanh(t)); a sigmoid through
/// tanh) is 2 / (1 + e^-2t), and 1 - tanh(t) is 2 / (1 + e^2t): one
/// exponential and the reciprocal of e^x + 1 (reciprocalsAboveOne's,
/// times 2 exactly), not tanh's exponential, reciprocal, small-argument
/// polynomial and selects and the add. Nor does it cancel: 1 + tanh(t) for
/// t well below 0 is 1 less a tanh within an ulp of -1, whose error is the
/// whole result (at t = -5, 1 + tanh(t) = 9.1e-5: thousands of ulps), where
/// the quotient keeps the exponential's accuracy. At t = +-inf and NaN the
/// same values (2, +0, NaN); -2t is exact. Only for a float tanh whose one
/// use is the add (L15-E788).
bool AGXCGP::tanhPlusOnes(Function &F) {
  if (!AGXTanhPlusOne)
    return false;
  using namespace PatternMatch;
  SmallVector<std::tuple<Instruction *, IntrinsicInst *, bool>, 4> Work;
  for (Instruction &I : instructions(F)) {
    Value *H;
    bool Minus;
    if (!I.getType()->isFloatTy() ||
        (I.getOpcode() != Instruction::FAdd &&
         I.getOpcode() != Instruction::FSub) ||
        cast<FPMathOperator>(I).getFastMathFlags().any())
      continue;
    if (match(&I, m_c_FAdd(m_Value(H), m_FPOne())))
      Minus = false;
    else if (match(&I, m_FSub(m_FPOne(), m_Value(H))))
      Minus = true;
    else
      continue;
    auto *T = dyn_cast<IntrinsicInst>(H);
    if (!T || T->getIntrinsicID() != Intrinsic::tanh || !T->hasOneUse() ||
        T->getFastMathFlags().any())
      continue;
    Work.push_back({&I, T, Minus});
  }
  for (auto [I, T, Minus] : Work) {
    IRBuilder<> B(I);
    Type *Ty = I->getType();
    Value *N = B.CreateFMul(T->getArgOperand(0),
                            ConstantFP::get(Ty, Minus ? 2.0 : -2.0));
    Value *E = B.CreateUnaryIntrinsic(Intrinsic::exp, N);
    Value *D = B.CreateFAdd(E, ConstantFP::get(Ty, 1.0));
    Value *R = B.CreateFDiv(ConstantFP::get(Ty, 1.0), D);
    Value *U = B.CreateFMul(R, ConstantFP::get(Ty, 2.0));
    AGX::replaceAndErase(I, U);
    T->eraseFromParent();
  }
  return !Work.empty();
}

static bool reciprocalsAboveOne(Function &F) {
  if (!AGXReciprocalAboveOne)
    return false;
  using namespace PatternMatch;
  auto IsExp = [](Intrinsic::ID ID) {
    return ID == Intrinsic::exp || ID == Intrinsic::exp2 ||
           ID == Intrinsic::exp10;
  };
  SmallVector<std::pair<Instruction *, bool>, 4> Divs;
  for (Instruction &I : instructions(F)) {
    Value *D, *E;
    const APFloat *C;
    if (!I.getType()->isFloatTy() || !match(&I, m_FDiv(m_FPOne(), m_Value(D))) ||
        cast<FPMathOperator>(I).getFastMathFlags().any())
      continue;
    if (AGXReciprocalSqrt && match(D, m_Intrinsic<Intrinsic::sqrt>(m_Value()))) {
      Divs.push_back({&I, true});
      continue;
    }
    // A converted integer of at most 32 bits or a widened half: +-0 or a
    // float of magnitude 2^-24 to 2^32 (a half's denormals are normal
    // floats), whose reciprocal is normal, as a square root's: the same
    // sequence (L15-E295).
    Value *Src;
    if (AGXReciprocalConverted &&
        (((match(D, m_SIToFP(m_Value(Src))) ||
           match(D, m_UIToFP(m_Value(Src)))) &&
          Src->getType()->getScalarSizeInBits() <= 32) ||
         (match(D, m_FPExt(m_Value(Src))) && Src->getType()->isHalfTy()))) {
      Divs.push_back({&I, true});
      continue;
    }
    // (or of any value never below 0, |x|, and fma(k, a, c) of a such a
    // with k > 0: erfc's 1 / (|x| + 2) and 1 / (2 |x| + 1), L15-E500)
    auto NeverNegative = [&](Value *V) {
      return AGXReciprocalAboveOneNonNegative &&
             computeKnownFPClass(V, fcAllFlags,
                                 SimplifyQuery(F.getDataLayout()))
                 .cannotBeOrderedLessThanZero();
    };
    const APFloat *K;
    if (AGXReciprocalAboveOneNonNegative &&
        (match(D, m_Intrinsic<Intrinsic::fma>(m_APFloat(K), m_Value(E),
                                              m_APFloat(C))) ||
         match(D, m_Intrinsic<Intrinsic::fma>(m_Value(E), m_APFloat(K),
                                              m_APFloat(C)))) &&
        K->isFinite() && K->isNonZero() && !K->isNegative() && C->isFinite() &&
        C->compare(APFloat(1.0f)) != APFloat::cmpLessThan && NeverNegative(E)) {
      Divs.push_back({&I, false});
      continue;
    }
    if (!match(D, m_c_FAdd(m_Value(E), m_APFloat(C))) || !C->isFinite() ||
        C->compare(APFloat(1.0f)) == APFloat::cmpLessThan)
      continue;
    auto *II = dyn_cast<IntrinsicInst>(E);
    if ((!II || !IsExp(II->getIntrinsicID())) && !NeverNegative(E))
      continue;
    Divs.push_back({&I, false});
  }
  // n / d, d = e + c and n = c' - e or e + c' (c, c' in [1, 2^20]), e an
  // exponential of a value that is not positive: d in [1, 2^21], n zero or
  // at least 2^-24 in magnitude (1 - e is exact near e = 1), so with y the
  // correctly rounded 1 / d (E282's step) Markstein's q0 = n y, r = n - d q0
  // (exact), q = q0 + r y is the correctly rounded quotient, no value near a
  // denormal: rcp, five fmas (L15-E409; tanh's (1 - e) / (1 + e)).
  SmallVector<Instruction *, 4> Quots;
  if (AGXQuotientAboveOne) {
    auto Bounded = [](const APFloat *C) {
      return C->isFinite() && C->compare(APFloat(1.0f)) != APFloat::cmpLessThan &&
             C->compare(APFloat(0x1p20f)) != APFloat::cmpGreaterThan;
    };
    auto NonPositiveExp = [&](Value *E) {
      auto *II = dyn_cast<IntrinsicInst>(E);
      if (!II || (!IsExp(II->getIntrinsicID()) &&
                  II->getIntrinsicID() != Intrinsic::agx_exp2))
        return false;
      KnownFPClass K = computeKnownFPClass(
          II->getArgOperand(0), fcAllFlags, SimplifyQuery(F.getDataLayout()));
      return K.cannotBeOrderedGreaterThanZero();
    };
    for (Instruction &I : instructions(F)) {
      Value *Nm, *D, *E, *E2;
      const APFloat *C, *C2;
      if (!I.getType()->isFloatTy() ||
          !match(&I, m_FDiv(m_Value(Nm), m_Value(D))) ||
          cast<FPMathOperator>(I).getFastMathFlags().any() ||
          !match(D, m_c_FAdd(m_Value(E), m_APFloat(C))) || !Bounded(C) ||
          !NonPositiveExp(E))
        continue;
      if (!((match(Nm, m_FSub(m_APFloat(C2), m_Value(E2))) ||
             match(Nm, m_c_FAdd(m_Value(E2), m_APFloat(C2)))) &&
            E2 == E && Bounded(C2)))
        continue;
      Quots.push_back(&I);
    }
  }
  // x / (e^-x + 1) (silu): d in [1, +inf] or a NaN, x any float. Scaled
  // by 2^-64 both where d > 2^64 (x < -44: x stays exact), E282's correctly
  // rounded 1 / d and Markstein's q0 = x y, r = x - d q0, q = q0 + r y;
  // at d = +inf and x = +inf, q0.
  // The quotient of one value: checked for every float x (L15-E483).
  SmallVector<Instruction *, 4> Silus;
  if (AGXSiluQuotient)
    for (Instruction &I : instructions(F)) {
      Value *X, *D, *E, *A;
      if (!I.getType()->isFloatTy() ||
          !match(&I, m_FDiv(m_Value(X), m_Value(D))) ||
          cast<FPMathOperator>(I).getFastMathFlags().any() ||
          !match(D, m_c_FAdd(m_Value(E), m_FPOne())) ||
          !match(E, m_Intrinsic<Intrinsic::exp>(m_Value(A))) ||
          cast<FPMathOperator>(E)->getFastMathFlags().any() ||
          !match(A, m_FNeg(m_Specific(X))))
        continue;
      Silus.push_back(&I);
    }
  for (Instruction *I : Silus) {
    IRBuilder<> B(I);
    Value *X = I->getOperand(0), *D = I->getOperand(1);
    Type *Ty = D->getType();
    Value *Big = B.CreateFCmpOGT(D, ConstantFP::get(Ty, 0x1p64));
    Value *Sc = B.CreateSelect(Big, ConstantFP::get(Ty, 0x1p-64),
                               ConstantFP::get(Ty, 1.0));
    Value *DS = B.CreateFMul(D, Sc);
    Value *XS = B.CreateFMul(X, Sc);
    Value *NDS = B.CreateFNeg(DS);
    Value *Y0 = B.CreateIntrinsic(Intrinsic::agx_rcp, {Ty}, {DS});
    Value *E1 = B.CreateIntrinsic(Intrinsic::fma, {Ty},
                                  {NDS, Y0, ConstantFP::get(Ty, 1.0)});
    Value *Y = B.CreateIntrinsic(Intrinsic::fma, {Ty}, {E1, Y0, Y0});
    // (y as 0 at d = +inf, where q0 = x * 0 is then the quotient, -0 or a
    // NaN for x = -inf; and at x = +inf, q0 = +inf is: where the residual
    // is a NaN, q0)
    Y = B.CreateSelect(B.CreateFCmpOEQ(D, ConstantFP::getInfinity(Ty)),
                       ConstantFP::get(Ty, 0.0), Y);
    Value *Q0 = B.CreateFMul(XS, Y);
    // (the residual negated, d q0 - x, and q0 - r' y: the same where x is
    // not zero, and -0 for x = -0, where x - d q0 would be +0)
    Value *R = B.CreateIntrinsic(Intrinsic::fma, {Ty},
                                 {DS, Q0, B.CreateFNeg(XS)});
    Value *Q = B.CreateIntrinsic(Intrinsic::fma, {Ty},
                                 {B.CreateFNeg(R), Y, Q0});
    Value *RN = AGXQuotientNaNSelect ? Q : R;
    Q = B.CreateSelect(B.CreateFCmpUNO(RN, RN), Q0, Q);
    AGX::replaceAndErase(I, Q);
  }
  for (Instruction *I : Quots) {
    IRBuilder<> B(I);
    Value *N = I->getOperand(0), *D = I->getOperand(1);
    Type *Ty = D->getType();
    Value *ND = B.CreateFNeg(D);
    Value *Y0 = B.CreateIntrinsic(Intrinsic::agx_rcp, {Ty}, {D});
    Value *E = B.CreateIntrinsic(Intrinsic::fma, {Ty},
                                 {ND, Y0, ConstantFP::get(Ty, 1.0)});
    Value *Y = B.CreateIntrinsic(Intrinsic::fma, {Ty}, {E, Y0, Y0});
    Value *Q0 = B.CreateFMul(N, Y);
    Value *R = B.CreateIntrinsic(Intrinsic::fma, {Ty}, {ND, Q0, N});
    Value *Q = B.CreateIntrinsic(Intrinsic::fma, {Ty}, {R, Y, Q0});
    AGX::replaceAndErase(I, Q);
  }
  for (auto [I, Sqrt] : Divs) {
    IRBuilder<> B(I);
    Value *D = I->getOperand(1);
    Type *Ty = D->getType();
    Value *Y0 = B.CreateIntrinsic(Intrinsic::agx_rcp, {Ty}, {D});
    Value *E = B.CreateIntrinsic(Intrinsic::fma, {Ty},
                                 {B.CreateFNeg(D), Y0, ConstantFP::get(Ty, 1.0)});
    Value *Y = B.CreateIntrinsic(Intrinsic::fma, {Ty}, {E, Y0, Y0});
    Value *EN = AGXQuotientNaNSelect ? Y : E;
    // (d = e^x + c with e^x used only there: e^x past its overflow bound
    // as 2^127, not +inf, so that d is finite and y0 = rcp(d) flushes to
    // +0 past 2^126, y = +0 then by itself, as the select gave: no select,
    // L15-E719)
    IntrinsicInst *EOnly = nullptr;
    if (AGXReciprocalFiniteExp && !Sqrt) {
      Value *E;
      const APFloat *C;
      if (match(D, m_c_FAdd(m_Value(E), m_APFloat(C))) && C->isFinite())
        if (auto *EI = dyn_cast<IntrinsicInst>(E);
            EI && EI->hasOneUse() && IsExp(EI->getIntrinsicID()) &&
            EI->getType()->isFloatTy())
          EOnly = EI;
    }
    if (EOnly)
      EOnly->setMetadata("agx.exp.overflow.finite",
                         MDNode::get(EOnly->getContext(), {}));
    Value *R = Sqrt ? B.CreateSelect(B.CreateFCmpUNO(EN, EN), Y0, Y)
               : EOnly ? Y
                       : B.CreateSelect(
                             B.CreateFCmpOGT(D, ConstantFP::get(Ty, 0x1p126)),
                             ConstantFP::get(Ty, 0.0), Y);
    AGX::replaceAndErase(I, R);
  }
  return !Divs.empty() || !Quots.empty() || !Silus.empty();
}

/// Whether \p V reaches only f32 arithmetic that flushes a denormal operand
/// (fadd, fsub, fmul, fma; through selects' values, phis, negations and
/// vector moves): a denormal there is the zero of its sign.
static bool onlyFlushingUses(Value *V) {
  SmallVector<Value *, 16> Work{V};
  SmallPtrSet<Value *, 16> Seen{V};
  while (!Work.empty()) {
    Value *X = Work.pop_back_val();
    for (Use &U : X->uses()) {
      auto *I = cast<Instruction>(U.getUser());
      if (!I->getType()->getScalarType()->isFloatTy() &&
          !isa<ExtractElementInst>(I))
        return false;
      // (not with a constant that makes it the identity a fold would turn
      // into the operand itself, unflushed: x + -0, x * 1, ...)
      auto Degenerate = [&](Instruction *J) {
        return any_of(J->operands(), [](Value *O) {
          const APFloat *C;
          return match(O, PatternMatch::m_APFloat(C)) &&
                 (C->isZero() || C->isExactlyValue(1.0) ||
                  C->isExactlyValue(-1.0));
        });
      };
      switch (I->getOpcode()) {
      case Instruction::FAdd:
      case Instruction::FSub:
      case Instruction::FMul:
        if (Degenerate(I))
          return false;
        continue;
      case Instruction::Select:
        if (U.getOperandNo() == 0)
          return false;
        break;
      case Instruction::PHI:
      case Instruction::FNeg:
      case Instruction::InsertElement:
      case Instruction::ShuffleVector:
      case Instruction::ExtractElement:
        if (isa<InsertElementInst>(I) && U.getOperandNo() == 2)
          return false;
        break;
      default:
        if (auto *II = dyn_cast<IntrinsicInst>(I);
            II && (II->getIntrinsicID() == Intrinsic::fma ||
                   II->getIntrinsicID() == Intrinsic::fmuladd) &&
            !Degenerate(II))
          continue;
        return false;
      }
      if (Seen.size() > 64)
        return false;
      if (Seen.insert(I).second)
        Work.push_back(I);
    }
  }
  return true;
}

static cl::opt<bool> AGXExpSelectedNonNegative(
    "agx-exp-selected-non-negative", cl::init(true), cl::Hidden,
    cl::desc("e^(a - b) whose only uses are selects that take it where a > b "
             "(or a >= b) without the underflow clamp and +0 select"));

/// e^(a - b) whose every use is a select taking it only where a > b or
/// a >= b (ordered: then a - b is at least 0, or +0 by a flush): where the
/// value is used its argument is not negative, and elsewhere the select
/// drops it (the expansion makes no poison of a negative argument either:
/// its round is the magic sum, its scale an integer add). cond_compute's
/// v > t ? e^(v - t) : v (L15-E732).
static bool expSelectedNonNegative(IntrinsicInst *E) {
  using namespace PatternMatch;
  Value *A, *Bv;
  const APFloat *K;
  if (!E->getType()->isFloatTy() || E->use_empty())
    return false;
  // (or a + k, instcombine's a - (-k): then compared with -k)
  if (match(E->getArgOperand(0), m_FAdd(m_Value(A), m_APFloat(K))))
    Bv = ConstantFP::get(E->getType(), -*K);
  else if (!match(E->getArgOperand(0), m_FSub(m_Value(A), m_Value(Bv))))
    return false;
  for (User *U : E->users()) {
    auto *S = dyn_cast<SelectInst>(U);
    if (!S || S->getCondition() == E)
      return false;
    bool OnTrue = S->getTrueValue() == E;
    if (OnTrue == (S->getFalseValue() == E))
      return false;
    CmpPredicate P;
    Value *X, *Y;
    if (!match(S->getCondition(), m_FCmp(P, m_Value(X), m_Value(Y))))
      return false;
    // (as a >= b: the predicate the value is taken under, x op y)
    FCmpInst::Predicate Q = OnTrue ? FCmpInst::Predicate(P)
                                   : FCmpInst::getInversePredicate(P);
    if (X == Bv && Y == A)
      Q = FCmpInst::getSwappedPredicate(Q), std::swap(X, Y);
    if (X != A || Y != Bv ||
        (Q != FCmpInst::FCMP_OGT && Q != FCmpInst::FCMP_OGE))
      return false;
  }
  return true;
}

bool AGXCGP::expandMath(Function &F, const AGXSubtarget &ST) {
  bool Changed = expandRoundToInt(F);
  Changed |= expandPowI(F);
  Changed |= expandFRem(F, ST);
  Changed |= convertIntsToBFloatOnce(F);
  // (before exp is expanded, and with flushing f32: the quotient past 2^126)
  if (!ST.hasIEEEFP32())
    Changed |= reciprocalsAboveOne(F);
  // (before the expansions below: the analysis needs the loops and loads
  // as they are)
  SmallPtrSet<IntrinsicInst *, 4> ExpNoOverflow;
  if (AGXExpBelowLoopMax) {
    SmallVector<IntrinsicInst *, 4> Exps;
    for (Instruction &I : instructions(F))
      if (auto *II = dyn_cast<IntrinsicInst>(&I);
          II && isExpOfAnyBase(II->getIntrinsicID()))
        Exps.push_back(II);
    if (!Exps.empty()) {
      DominatorTree DT(F);
      LoopInfo LI(DT);
      OwnScalarEvolution OwnSE(F, DT, LI);
      ScalarEvolution &SE = OwnSE.SE;
      for (IntrinsicInst *II : Exps)
        if (II->getMetadata("agx.exp.below.max") ||
            expBelowLoopMax(II, LI, SE))
          ExpNoOverflow.insert(II);
    }
  }
  // An expansion may use functions that are expanded in turn (tan's sin).
  for (;;) {
    SmallVector<IntrinsicInst *, 8> Calls;
    for (Instruction &I : instructions(F)) {
      auto *II = dyn_cast<IntrinsicInst>(&I);
      if (!II)
        continue;
      // With ieee-fp32, AGXStrictFP computes the precise functions exactly.
      bool Approx = (isa<FPMathOperator>(II) && II->hasApproxFunc()) ||
                    ST.hasIEEEFP32();
      // The type of the operand: sincos returns a pair.
      if (II->arg_size() &&
          AGX::canExpandMath(II->getIntrinsicID(),
                             II->getArgOperand(0)->getType(), Approx))
        Calls.push_back(II);
    }
    if (Calls.empty())
      return Changed;
    for (IntrinsicInst *II : Calls) {
      IRBuilder<> B(II);
      B.setFastMathFlags(II->getFastMathFlags());
      SmallVector<Value *, 2> Args(II->args());
      Value *R = AGX::expandMath(B, II->getIntrinsicID(), Args,
                                 !ST.hasIEEEFP32(), ExpNoOverflow.count(II),
                                 !ST.hasCanonicalNaN(),
                                 !ST.hasIEEEFP32() &&
                                     II->getIntrinsicID() == Intrinsic::exp &&
                                     onlyFlushingUses(II),
                                 !ST.hasIEEEFP32() &&
                                     II->getMetadata("agx.exp.overflow.finite"),
                                 AGXExpSelectedNonNegative &&
                                     II->getIntrinsicID() == Intrinsic::exp &&
                                     expSelectedNonNegative(II));
      R->takeName(II);
      II->replaceAllUsesWith(R);
      ExpNoOverflow.erase(II);
      II->eraseFromParent();
    }
    Changed = true;
  }
}
