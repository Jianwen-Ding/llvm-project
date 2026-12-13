//===-- AGXStrictFP.cpp - IEEE binary32 and canonical NaNs in software ----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The 32-bit floating point ALU flushes denormal operands and results to zero,
// division and square root are not correctly rounded, and NaN results have the
// hardware's bit patterns. Two opt-in subtarget features implement the
// missing behavior in software:
//
//  * ieee-fp32: IEEE 754 binary32 arithmetic in functions whose denormal mode
//    for float is IEEE. Additions, multiplications and fused multiply-adds
//    keep the hardware instruction and recompute the result with integer
//    arithmetic only where the hardware result can be wrong (denormal
//    operands, or a result close to the denormal range). Comparisons,
//    minimum and maximum compare denormals as integers, and rounding
//    functions and the approximate functions (rcp, rsqrt, log2, exp2) treat
//    denormal operands or results explicitly. Division and square root are
//    correctly rounded: refined hardware estimates are corrected with exact
//    remainders for normal operands and results, and computed with integer
//    arithmetic otherwise.
//
//  * canonical-nan: NaN results of floating point arithmetic are the
//    canonical NaN of PTX, 0x7fffffff (0x7fff for half and bfloat).
//
// Exact results are represented as sign * M * 2^E with a 64-bit integer M.
// convert() rounds such a value to nearest even, producing denormals,
// normals or infinities as IEEE 754 requires; values that are not exact keep
// a sticky bit in the low bit of M.
//
//===----------------------------------------------------------------------===//

#include "AGX.h"
#include "AGXSoftF64.h"
#include "AGXSubtarget.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/Analysis/ConstantFolding.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/SimplifyQuery.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/CodeGen/TargetPassConfig.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/IntrinsicsAGX.h"
#include "llvm/IR/MDBuilder.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/IR/ValueMap.h"
#include "llvm/InitializePasses.h"
#include "llvm/Pass.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/IR/Dominators.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/Local.h"
#include "llvm/Transforms/Utils/ValueMapper.h"
#include "llvm/Transforms/Utils/PromoteMemToReg.h"
#include <cmath>

using namespace llvm;

#define DEBUG_TYPE "agx-strict-fp"

namespace {

class AGXStrictFP : public FunctionPass {
public:
  static char ID;
  AGXStrictFP() : FunctionPass(ID) {}

  StringRef getPassName() const override { return "AGX Strict FP"; }
  bool runOnFunction(Function &F) override;
  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.addRequired<TargetPassConfig>();
  }
};

/// A binary floating point format.
struct Format {
  unsigned Precision; // significand bits, including the implicit one
  int Bias;
  unsigned Width;
  int minLSB() const { return 2 - Bias - int(Precision); }
  uint32_t fracMask() const { return (1u << (Precision - 1)) - 1; }
  uint32_t expMask() const { return uint32_t(2 * Bias + 1); }
  uint32_t infBits() const { return expMask() << (Precision - 1); }
  uint32_t signBit() const { return 1u << (Width - 1); }
};
constexpr Format Binary32 = {24, 127, 32};
constexpr Format Binary16 = {11, 15, 16};

/// Rounding directions, numbered like FLT_ROUNDS and llvm.get.rounding.
enum RoundingCode : uint32_t {
  RoundTowardZero = 0,
  RoundNearestEven = 1,
  RoundUp = 2,
  RoundDown = 3,
};

/// sign * M * 2^E: Sign is i1, M is i64 and E is i32.
struct Term {
  Value *Sign;
  Value *M;
  Value *E;
};

static cl::opt<bool> CompareGeKeys(
    "agx-ieee-compare-ge-keys", cl::init(true), cl::Hidden,
    cl::desc("IEEE comparisons: an ordered < <= > >= as the hardware's <= or "
             ">= and the integer keys' order (not a select on equality)"));

static cl::opt<bool> CompareOnEqual(
    "agx-ieee-compare-on-equal", cl::init(true), cl::Hidden,
    cl::desc("IEEE comparisons of operands that may be denormal: the integer "
             "keys where the hardware sees the operands equal, its own result "
             "otherwise (not where both have a zero exponent)"));

static cl::opt<bool> CarryCompareKeys(
    "agx-ieee-compare-key-selects", cl::init(true), cl::Hidden,
    cl::desc("IEEE comparisons: the integer key of a select whose arms' keys "
             "earlier comparisons of the block built, as a select of those "
             "keys"));

/// The integer key (denormalOrder) built for a comparison operand, per
/// function.
static thread_local DenseMap<const Value *, Instruction *> CompareKeyOf;

/// Builds the integer implementations at the builder's insertion point.
static cl::opt<bool> MinMaxKeys(
    "agx-ieee-minmax-keys", cl::init(true), cl::Hidden,
    cl::desc("IEEE min / max: one signed comparison of order keys (the bits, "
             "or 0x7fffffff minus them for a negative number), which order "
             "denormals and -0 < +0, not two comparisons with denormals"));

static cl::opt<bool> ClassKey(
    "agx-ieee-class-key", cl::init(true), cl::Hidden,
    cl::desc("IEEE binary32 denormal and zero tests on 0xfffffe - 2|x| (one "
             "isub with a shifted operand, shared), not on |x| from an and"));

class SoftFloat {
  IRBuilderBase &B;
  const Instruction *CmpI = nullptr; // (the comparison being lowered)
  Type *I1, *I32, *I64, *F32;

public:
  /// The rounding direction (a RoundingCode, constant or not) of the
  /// results built by convert().
  Value *Rounding;

  explicit SoftFloat(IRBuilderBase &B)
      : B(B), I1(B.getInt1Ty()), I32(B.getInt32Ty()), I64(B.getInt64Ty()),
        F32(B.getFloatTy()), Rounding(B.getInt32(RoundNearestEven)) {}

  Value *roundingIs(RoundingCode C) {
    return B.CreateICmpEQ(Rounding, B.getInt32(C));
  }

  Value *c32(uint32_t V) { return B.getInt32(V); }
  Value *c64(uint64_t V) { return B.getInt64(V); }
  Value *bits(Value *F) { return B.CreateBitCast(F, I32); }
  Value *flt(Value *I) { return B.CreateBitCast(I, F32); }
  Value *fconst(float V) { return ConstantFP::get(F32, V); }

  Value *umin(Value *A, Value *X) {
    return B.CreateBinaryIntrinsic(Intrinsic::umin, A, X);
  }
  Value *smax(Value *A, Value *X) {
    return B.CreateBinaryIntrinsic(Intrinsic::smax, A, X);
  }
  /// Bit length of a 64-bit value, as i32 (0 for 0).
  Value *bitLength(Value *M) {
    Value *Lz = B.CreateBinaryIntrinsic(Intrinsic::ctlz, M, B.getFalse());
    return B.CreateTrunc(B.CreateSub(c64(64), Lz), I32);
  }
  /// M << S and M >> S for 0 <= S; amounts of 64 or more give 0.
  Value *shl(Value *M, Value *S) {
    Value *R = B.CreateShl(M, B.CreateZExt(umin(S, c32(63)), I64));
    return B.CreateSelect(B.CreateICmpUGT(S, c32(63)), c64(0), R);
  }
  Value *lshr(Value *M, Value *S) {
    Value *R = B.CreateLShr(M, B.CreateZExt(umin(S, c32(63)), I64));
    return B.CreateSelect(B.CreateICmpUGT(S, c32(63)), c64(0), R);
  }
  /// M >> S with the bits shifted out ORed into the low bit, for 0 <= S.
  Value *lshrSticky(Value *M, Value *S) {
    Value *Q = lshr(M, S);
    Value *Lost = B.CreateICmpNE(B.CreateShl(Q, B.CreateZExt(umin(S, c32(63)), I64)), M);
    Lost = B.CreateOr(Lost, B.CreateAnd(B.CreateICmpUGT(S, c32(63)),
                                        B.CreateICmpNE(M, c64(0))));
    return B.CreateOr(Q, B.CreateZExt(Lost, I64));
  }

  /// The exponent field is 0: zero or denormal.
  Value *expZero(Value *Bits) {
    return B.CreateICmpEQ(B.CreateAnd(Bits, c32(0x7f800000)), c32(0));
  }
  /// 0xfffffe - 2 |x| (mod 2^32), from the bits of x: one isub with a
  /// shifted operand, which the denormal and zero tests share.
  Value *classKey(Value *Bits) {
    return B.CreateSub(c32(0xfffffe), B.CreateShl(Bits, 1));
  }
  Value *isDenormal(Value *Bits) {
    // 2 |x| in [2, 0xfffffe] (the low bit of 2 |x| is 0)
    if (ClassKey)
      return B.CreateICmpULT(classKey(Bits), c32(0xfffffd));
    Value *Abs = B.CreateAnd(Bits, c32(0x7fffffff));
    return B.CreateICmpULT(B.CreateSub(Abs, c32(1)), c32(0x7fffff));
  }
  Value *isZero(Value *Bits) {
    if (ClassKey)
      return B.CreateICmpEQ(classKey(Bits), c32(0xfffffe));
    return B.CreateICmpEQ(B.CreateAnd(Bits, c32(0x7fffffff)), c32(0));
  }
  Value *isInfOrNaN(Value *Bits) {
    return B.CreateICmpEQ(B.CreateAnd(Bits, c32(0x7f800000)), c32(0x7f800000));
  }
  Value *signBit(Value *Bits) { return B.CreateICmpSLT(Bits, c32(0)); }

  /// A finite value (bits in an i32) as sign * M * 2^E with M <
  /// 2^Precision. With Normalize, the most significant bit of a nonzero M is
  /// bit Precision - 1.
  Term unpack(Value *Bits, bool Normalize, Format Fmt = Binary32) {
    unsigned P = Fmt.Precision;
    Value *Exp = B.CreateAnd(B.CreateLShr(Bits, P - 1), c32(Fmt.expMask()));
    Value *Frac = B.CreateAnd(Bits, c32(Fmt.fracMask()));
    Value *Den = B.CreateICmpEQ(Exp, c32(0));
    Value *M = B.CreateSelect(Den, Frac, B.CreateOr(Frac, c32(1u << (P - 1))));
    Value *E = B.CreateSub(B.CreateSelect(Den, c32(1), Exp),
                           c32(Fmt.Bias + P - 1));
    if (Normalize) {
      Value *Lz = B.CreateBinaryIntrinsic(Intrinsic::ctlz, M, B.getFalse());
      Value *Sh = B.CreateSelect(B.CreateICmpEQ(M, c32(0)), c32(0),
                                 B.CreateSub(Lz, c32(32 - P)));
      M = B.CreateShl(M, Sh);
      E = B.CreateSub(E, Sh);
    }
    Value *Sign = B.CreateICmpNE(B.CreateAnd(Bits, c32(Fmt.signBit())), c32(0));
    return {Sign, B.CreateZExt(M, I64), E};
  }

  /// Round sign * M * 2^E in the direction Rounding: the bits of the result
  /// in Fmt (in an i32).
  Value *convert(const Term &T, Format Fmt = Binary32) {
    unsigned P = Fmt.Precision;
    Value *L = bitLength(T.M);
    // Shift so that P significant bits remain, or fewer for denormals.
    Value *S = smax(B.CreateSub(L, c32(P)), B.CreateSub(c32(Fmt.minLSB()), T.E));
    Value *Right = B.CreateICmpSGT(S, c32(0));
    Value *K = B.CreateSelect(Right, umin(S, c32(64)), c32(0));
    Value *Q = lshr(T.M, K);
    Value *Rem = B.CreateSub(T.M, shl(Q, K));
    Value *Half = shl(c64(1), B.CreateSub(smax(K, c32(1)), c32(1)));
    Value *Inexact = B.CreateICmpNE(Rem, c64(0));
    Value *Nearest = B.CreateOr(
        B.CreateICmpUGT(Rem, Half),
        B.CreateAnd(B.CreateICmpEQ(Rem, Half),
                    B.CreateICmpNE(B.CreateAnd(Q, c64(1)), c64(0))));
    Value *Up = B.CreateSelect(
        roundingIs(RoundNearestEven), Nearest,
        B.CreateSelect(roundingIs(RoundUp), B.CreateAnd(Inexact, B.CreateNot(T.Sign)),
                       B.CreateSelect(roundingIs(RoundDown),
                                      B.CreateAnd(Inexact, T.Sign), B.getFalse())));
    Up = B.CreateAnd(Up, Right);
    Value *Rounded = B.CreateAdd(Q, B.CreateZExt(Up, I64));
    Value *Left = shl(T.M, B.CreateSelect(Right, c32(0), B.CreateNeg(S)));
    Value *Mant = B.CreateTrunc(B.CreateSelect(Right, Rounded, Left), I32);
    // The exponent field minus one: the implicit bit of Mant adds the one,
    // and a rounding carry into bit P increments the exponent.
    Value *Biased = B.CreateAdd(B.CreateAdd(T.E, S), c32(Fmt.Bias + P - 2));
    Value *Bits = B.CreateAdd(B.CreateShl(Biased, P - 1), Mant);
    Value *Over = B.CreateOr(B.CreateICmpSGT(Biased, c32(2 * Fmt.Bias - 1)),
                             B.CreateICmpUGE(Bits, c32(Fmt.infBits())));
    // Overflows give infinity, or the largest finite value when rounding
    // toward zero or away from the sign's infinity.
    Value *Max = c32(Fmt.infBits() - 1), *Inf = c32(Fmt.infBits());
    Value *OverBits = B.CreateSelect(
        roundingIs(RoundTowardZero), Max,
        B.CreateSelect(roundingIs(RoundUp), B.CreateSelect(T.Sign, Max, Inf),
                       B.CreateSelect(roundingIs(RoundDown),
                                      B.CreateSelect(T.Sign, Inf, Max), Inf)));
    Bits = B.CreateSelect(Over, OverBits, Bits);
    Bits = B.CreateSelect(B.CreateICmpEQ(T.M, c64(0)), c32(0), Bits);
    return B.CreateOr(Bits, B.CreateSelect(T.Sign, c32(Fmt.signBit()), c32(0)));
  }

  Term mul(const Term &X, const Term &Y) {
    return {B.CreateXor(X.Sign, Y.Sign), B.CreateMul(X.M, Y.M),
            B.CreateAdd(X.E, Y.E)};
  }

  /// X + Y, exact or with a sticky low bit.
  Term add(const Term &X, const Term &Y) {
    Value *TopX = B.CreateAdd(bitLength(X.M), X.E);
    Value *TopY = B.CreateAdd(bitLength(Y.M), Y.E);
    Value *Swap = B.CreateICmpSGT(TopY, TopX);
    Value *SB = B.CreateSelect(Swap, Y.Sign, X.Sign);
    Value *MB = B.CreateSelect(Swap, Y.M, X.M);
    Value *EB = B.CreateSelect(Swap, Y.E, X.E);
    Value *SS = B.CreateSelect(Swap, X.Sign, Y.Sign);
    Value *MS = B.CreateSelect(Swap, X.M, Y.M);
    Value *ES = B.CreateSelect(Swap, X.E, Y.E);
    // The larger term with its most significant bit at bit 61.
    Value *Up = B.CreateSub(c32(62), bitLength(MB));
    MB = shl(MB, Up);
    EB = B.CreateSub(EB, Up);
    Value *D = B.CreateSub(EB, ES);
    Value *Aligned = B.CreateSelect(B.CreateICmpSGT(D, c32(0)),
                                    lshrSticky(MS, D),
                                    shl(MS, B.CreateNeg(D)));
    Value *Same = B.CreateICmpEQ(SB, SS);
    Value *Sum = B.CreateSelect(Same, B.CreateAdd(MB, Aligned),
                                B.CreateSub(MB, Aligned));
    Value *Neg = B.CreateICmpSLT(Sum, c64(0));
    Value *M = B.CreateSelect(Neg, B.CreateNeg(Sum), Sum);
    // An exact cancellation is +0, or -0 when rounding down.
    Value *Sign = B.CreateSelect(B.CreateICmpNE(M, c64(0)), B.CreateXor(SB, Neg),
                                 roundingIs(RoundDown));
    // Zero terms: the other term; the sum of two zeros is negative if both
    // are, or (rounding down) if either is.
    Value *XZero = B.CreateICmpEQ(X.M, c64(0));
    Value *YZero = B.CreateICmpEQ(Y.M, c64(0));
    Value *BothZero = B.CreateAnd(XZero, YZero);
    Value *ZeroSign = B.CreateSelect(roundingIs(RoundDown),
                                     B.CreateOr(X.Sign, Y.Sign),
                                     B.CreateAnd(X.Sign, Y.Sign));
    Sign = B.CreateSelect(BothZero, ZeroSign,
                          B.CreateSelect(XZero, Y.Sign,
                                         B.CreateSelect(YZero, X.Sign, Sign)));
    M = B.CreateSelect(XZero, Y.M, B.CreateSelect(YZero, X.M, M));
    Value *E = B.CreateSelect(XZero, Y.E, B.CreateSelect(YZero, X.E, EB));
    return {Sign, M, E};
  }

  /// A denormal operand replaced by a normal value of the same sign, for the
  /// hardware operations on infinities and NaNs.
  Value *nonzeroNormal(Value *X) {
    Value *Bits = bits(X);
    Value *One = B.CreateOr(B.CreateAnd(Bits, c32(0x80000000)), c32(0x3f800000));
    return flt(B.CreateSelect(isDenormal(Bits), One, Bits));
  }

  /// X * 2^64 for |X| < 2^-62, exact (denormals included).
  Value *scaleUp64(Value *X) {
    Value *Bits = bits(X);
    Value *Frac = B.CreateAnd(Bits, c32(0x7fffff));
    // A denormal is Frac * 2^-149, so X * 2^64 = Frac * 2^-85.
    Value *Den = B.CreateFMul(B.CreateUIToFP(Frac, F32), fconst(0x1p-85f));
    Den = flt(B.CreateOr(bits(Den), B.CreateAnd(Bits, c32(0x80000000))));
    return B.CreateSelect(isDenormal(Bits), Den,
                          B.CreateFMul(X, fconst(0x1p64f)));
  }

  Value *fma(Value *X, Value *Y, Value *Z) {
    return B.CreateIntrinsic(Intrinsic::fma, {F32}, {X, Y, Z});
  }
  /// The neighbors of a positive normal value.
  Value *nextUp(Value *X) { return flt(B.CreateAdd(bits(X), c32(1))); }
  Value *nextDown(Value *X) { return flt(B.CreateSub(bits(X), c32(1))); }

  /// Q, the correctly rounded positive magnitude of a result with sign Neg,
  /// rounded in the direction Rounding instead: Err has the sign of the exact
  /// magnitude minus Q.
  Value *adjustMagnitude(Value *Q, Value *Err, Value *Neg) {
    Value *Above = B.CreateFCmpOGT(Err, fconst(0.0f));
    Value *Below = B.CreateFCmpOLT(Err, fconst(0.0f));
    // Rounding up a positive or down a negative result increases the
    // magnitude; toward zero, down a positive or up a negative one decreases
    // it.
    Value *Away = B.CreateOr(B.CreateAnd(roundingIs(RoundUp), B.CreateNot(Neg)),
                             B.CreateAnd(roundingIs(RoundDown), Neg));
    Value *Toward = B.CreateOr(
        roundingIs(RoundTowardZero),
        B.CreateOr(B.CreateAnd(roundingIs(RoundUp), Neg),
                   B.CreateAnd(roundingIs(RoundDown), B.CreateNot(Neg))));
    Value *R = B.CreateSelect(B.CreateAnd(Away, Above), nextUp(Q), Q);
    return B.CreateSelect(B.CreateAnd(Toward, Below), nextDown(Q), R);
  }

  /// The magnitude of S, rounded to nearest even, rounded in the direction
  /// Rounding instead, with the sign of S: Err is the exact result minus S.
  /// (A unit on the bits of S is a unit on its magnitude, the sign kept, and
  /// the error with the sign of S applied is that of the exact magnitude
  /// minus |S|: no magnitude, no sign put back.)
  Value *adjust(Value *S, Value *Err) {
    Value *SB = bits(S);
    Value *Neg = B.CreateICmpSLT(SB, c32(0));
    // Up or down, known: a unit up in value is +1 on the bits of a positive
    // S and -1 on a negative one (the reverse down), where the exact value
    // is beyond S in that direction.
    if (auto *RC = dyn_cast<ConstantInt>(Rounding);
        RC &&
        (RC->getZExtValue() == RoundUp || RC->getZExtValue() == RoundDown)) {
      bool Up = RC->getZExtValue() == RoundUp;
      Value *Unit = B.CreateSelect(Neg, c32(Up ? -1 : 1), c32(Up ? 1 : -1));
      Value *Beyond = Up ? B.CreateFCmpOGT(Err, fconst(0.0f))
                         : B.CreateFCmpOLT(Err, fconst(0.0f));
      return flt(B.CreateAdd(SB, B.CreateSelect(Beyond, Unit, c32(0))));
    }
    Value *ErrM = flt(B.CreateXor(bits(Err), B.CreateAnd(SB, c32(0x80000000))));
    return adjustMagnitude(S, ErrM, Neg);
  }

  /// X + Y (X - Y) rounded in the direction Rounding, using the hardware: the
  /// error of the sum rounded to nearest even is exact (TwoSum) when the
  /// operands are zero or at least 2^-102 (all values are then multiples of
  /// 2^-125, so none is denormal) and below 2^126 (all values are then
  /// below 1.5 * 2^127, so the sum is finite). Returns the result and
  /// whether it is valid.
  std::pair<Value *, Value *> fastAdd(Value *X, Value *Y, bool Sub) {
    if (Sub)
      Y = B.CreateFNeg(Y);
    Value *S = B.CreateFAdd(X, Y);
    Value *BB = B.CreateFSub(S, X);
    Value *Err = B.CreateFAdd(B.CreateFSub(X, B.CreateFSub(S, BB)), B.CreateFSub(Y, BB));
    // Both operands zero or in [2^-102, 2^126), at once: the smaller
    // magnitude less one (a zero wraps to the largest) and the larger one.
    Value *MX = B.CreateAnd(bits(X), c32(0x7fffffff));
    Value *MY = B.CreateAnd(bits(Y), c32(0x7fffffff));
    Value *Small = B.CreateBinaryIntrinsic(
        Intrinsic::umin, B.CreateSub(MX, c32(1)), B.CreateSub(MY, c32(1)));
    Value *Large = B.CreateBinaryIntrinsic(Intrinsic::umax, MX, MY);
    Value *Valid = B.CreateAnd(B.CreateICmpUGE(Small, c32(0x0c800000 - 1)),
                               B.CreateICmpULT(Large, c32(0x7e800000)));
    Value *SM = B.CreateAnd(bits(S), c32(0x7fffffff));
    // An exact zero sum is -0 rounding down, unless both operands are +0.
    Value *BothPlusZero = B.CreateICmpEQ(B.CreateOr(bits(X), bits(Y)), c32(0));
    Value *DownZero = B.CreateAnd(B.CreateICmpEQ(SM, c32(0)), roundingIs(RoundDown));
    Value *Zero = flt(B.CreateSelect(BothPlusZero, c32(0), c32(0x80000000)));
    return {B.CreateSelect(DownZero, Zero, adjust(S, Err)), Valid};
  }

  /// X * Y rounded in the direction Rounding, using the hardware: the error
  /// of the product rounded to nearest even, fma(x, y, -p), is exact when the
  /// operands are normal with exponents adding up to at least -80 (it is a
  /// multiple of 2^-126) and the product is finite.
  std::pair<Value *, Value *> fastMul(Value *X, Value *Y) {
    Value *P = B.CreateFMul(X, Y);
    Value *Err = fma(X, Y, B.CreateFNeg(P));
    Value *EX = B.CreateAnd(B.CreateLShr(bits(X), 23), c32(0xff));
    Value *EY = B.CreateAnd(B.CreateLShr(bits(Y), 23), c32(0xff));
    auto Normal = [&](Value *E) {
      return B.CreateICmpULT(B.CreateSub(E, c32(1)), c32(254));
    };
    Value *PM = B.CreateAnd(bits(P), c32(0x7fffffff));
    Value *Valid = B.CreateAnd(B.CreateAnd(Normal(EX), Normal(EY)),
                               B.CreateICmpUGE(B.CreateAdd(EX, EY), c32(254 - 80)));
    Valid = B.CreateAnd(Valid, B.CreateICmpULT(PM, c32(0x7f800000)));
    // A zero operand and a zero or normal one: the product is an exact zero.
    auto ZeroOrNormal = [&](Value *V, Value *E) {
      return B.CreateOr(isZero(bits(V)), Normal(E));
    };
    Value *ZeroProduct = B.CreateAnd(B.CreateOr(isZero(bits(X)), isZero(bits(Y))),
                                     B.CreateAnd(ZeroOrNormal(X, EX), ZeroOrNormal(Y, EY)));
    return {B.CreateSelect(ZeroProduct, P, adjust(P, Err)), B.CreateOr(Valid, ZeroProduct)};
  }

  /// X * Y + Z rounded in the direction Rounding, using the hardware: the
  /// fma rounded to nearest even, R, and the sign of its exact error, from
  /// Boldo and Muller's ErrFma ("Exact and Approximated Error of the FMA",
  /// IEEE TC 2011): with (U1, U2) = TwoProd(X, Y), (A1, A2) = TwoSum(Z, U2),
  /// (B1, B2) = TwoSum(U1, A1) and G = RN(RN(B1 - R) + B2), the error is
  /// G + A2 exactly, and RN(G + A2) has its sign. Valid (every intermediate
  /// a multiple of 2^-126, so none denormal, and none overflowing) for normal
  /// X and Y with a product of at least 2^-80 and below 2^123, a Z zero or in
  /// [2^-102, 2^123), and a finite nonzero R; an exact zero takes the general
  /// path (its sign).
  std::pair<Value *, Value *> fastFma(Value *X, Value *Y, Value *Z) {
    auto TwoSum = [&](Value *A, Value *Bv) {
      Value *S = B.CreateFAdd(A, Bv);
      Value *BB = B.CreateFSub(S, A);
      Value *E = B.CreateFAdd(B.CreateFSub(A, B.CreateFSub(S, BB)), B.CreateFSub(Bv, BB));
      return std::pair(S, E);
    };
    Value *R = fma(X, Y, Z);
    Value *U1 = B.CreateFMul(X, Y);
    Value *U2 = fma(X, Y, B.CreateFNeg(U1));
    auto [A1, A2] = TwoSum(Z, U2);
    auto [B1, B2] = TwoSum(U1, A1);
    Value *G = B.CreateFAdd(B.CreateFSub(B1, R), B2);
    Value *Err = B.CreateFAdd(G, A2);
    Value *EX = B.CreateAnd(B.CreateLShr(bits(X), 23), c32(0xff));
    Value *EY = B.CreateAnd(B.CreateLShr(bits(Y), 23), c32(0xff));
    auto Normal = [&](Value *E) {
      return B.CreateICmpULT(B.CreateSub(E, c32(1)), c32(254));
    };
    // biased exponents adding up to 254 - 80 .. 254 + 121 (the product below 2^123)
    Value *ES = B.CreateAdd(EX, EY);
    Value *Valid = B.CreateAnd(B.CreateAnd(Normal(EX), Normal(EY)),
                               B.CreateICmpULT(B.CreateSub(ES, c32(254 - 80)), c32(80 + 121 + 1)));
    Value *ZM = B.CreateAnd(bits(Z), c32(0x7fffffff));
    // Z zero, or in [2^-102, 2^123)
    Value *ZOk = B.CreateOr(B.CreateICmpEQ(ZM, c32(0)),
                            B.CreateICmpULT(B.CreateSub(ZM, c32(0x0c800000)), c32(0x7d000000 - 0x0c800000)));
    Value *RM = B.CreateAnd(bits(R), c32(0x7fffffff));
    Value *ROk = B.CreateAnd(B.CreateICmpNE(RM, c32(0)), B.CreateICmpULT(RM, c32(0x7f800000)));
    Valid = B.CreateAnd(Valid, B.CreateAnd(ZOk, ROk));
    return {adjust(R, Err), Valid};
  }

  /// Division of normal operands with a normal result, using the hardware:
  /// the mantissas (in [1, 2)) are divided with a refined reciprocal, and
  /// the quotient is corrected until the exact remainder shows that it is
  /// the correctly rounded one. Returns the result and whether it is valid.
  std::pair<Value *, Value *> fastDiv(Value *A, Value *D) {
    Value *AB = bits(A), *DB = bits(D);
    Value *EA = B.CreateAnd(B.CreateLShr(AB, 23), c32(0xff));
    Value *ED = B.CreateAnd(B.CreateLShr(DB, 23), c32(0xff));
    auto Normal = [&](Value *E) {
      return B.CreateICmpULT(B.CreateSub(E, c32(1)), c32(254));
    };
    Value *Mant = c32(0x7fffff), *One = c32(0x3f800000);
    Value *A1 = flt(B.CreateOr(B.CreateAnd(AB, Mant), One));
    Value *D1 = flt(B.CreateOr(B.CreateAnd(DB, Mant), One));
    Value *Y0 = B.CreateIntrinsic(Intrinsic::agx_rcp, {F32}, {D1});
    Value *NegD = B.CreateFNeg(D1);
    Value *Y = fma(fma(NegD, Y0, fconst(1.0f)), Y0, Y0);
    Value *Q0 = B.CreateFMul(A1, Y);
    Value *Q = fma(fma(NegD, Q0, A1), Y, Q0);
    for (int I = 0; I < 2; ++I) {
      // a/b lies in (q - gap below / 2, q + gap above / 2] around the
      // correctly rounded q; the remainder r = a - b * q is exact.
      Value *Up = nextUp(Q), *Down = nextDown(Q);
      Value *R = fma(NegD, Q, A1);
      Value *HalfUp = B.CreateFMul(D1, B.CreateFMul(B.CreateFSub(Up, Q), fconst(0.5f)));
      Value *HalfDown = B.CreateFMul(D1, B.CreateFMul(B.CreateFSub(Q, Down), fconst(0.5f)));
      Value *Odd = B.CreateTrunc(bits(Q), I1);
      Value *GoUp = B.CreateOr(B.CreateFCmpOGT(R, HalfUp),
                               B.CreateAnd(B.CreateFCmpOEQ(R, HalfUp), Odd));
      Value *NegHalfDown = B.CreateFNeg(HalfDown);
      Value *GoDown = B.CreateOr(B.CreateFCmpOLT(R, NegHalfDown),
                                 B.CreateAnd(B.CreateFCmpOEQ(R, NegHalfDown), Odd));
      Q = B.CreateSelect(GoUp, Up, B.CreateSelect(GoDown, Down, Q));
    }
    // Directed rounding: the remainder gives the direction of the error of
    // the magnitude.
    Value *Neg = B.CreateICmpSLT(B.CreateXor(AB, DB), c32(0));
    Q = adjustMagnitude(Q, fma(NegD, Q, A1), Neg);
    Value *QB = bits(Q);
    Value *Shift = B.CreateSub(EA, ED);
    Value *Exp = B.CreateAdd(B.CreateAnd(B.CreateLShr(QB, 23), c32(0xff)), Shift);
    Value *Valid = B.CreateAnd(B.CreateAnd(Normal(EA), Normal(ED)), Normal(Exp));
    Value *Sign = B.CreateAnd(B.CreateXor(AB, DB), c32(0x80000000));
    Value *R = B.CreateOr(B.CreateAdd(QB, B.CreateShl(Shift, 23)), Sign);
    return {flt(R), Valid};
  }

  /// The target's division (round to nearest, flushing; tagged exact, so it
  /// is not lowered again), and whether it is the IEEE result: normal
  /// operands and a normal result.
  std::pair<Value *, Value *> hwDiv(Value *A, Value *D) {
    auto *Q = cast<Instruction>(B.CreateFDiv(A, D));
    Q->setMetadata("agx.exact", MDNode::get(Q->getContext(), {}));
    auto Normal = [&](Value *V) {
      Value *E = B.CreateAnd(B.CreateLShr(bits(V), 23), c32(0xff));
      return B.CreateICmpULT(B.CreateSub(E, c32(1)), c32(254));
    };
    return {Q, B.CreateAnd(B.CreateAnd(Normal(A), Normal(D)), Normal(Q))};
  }

  /// The target's square root (round to nearest; tagged exact), valid for a
  /// positive normal operand.
  std::pair<Value *, Value *> hwSqrt(Value *X) {
    auto *S = cast<Instruction>(B.CreateUnaryIntrinsic(Intrinsic::sqrt, X));
    S->setMetadata("agx.exact", MDNode::get(S->getContext(), {}));
    Value *Valid = B.CreateICmpULT(B.CreateSub(bits(X), c32(0x00800000)), c32(0x7f000000));
    return {S, Valid};
  }

  /// Square root of a positive normal value, using the hardware: the root of
  /// the mantissa (in [1, 4)) is refined from rsqrt and corrected until the
  /// midpoint test of Tuckerman shows that it is correctly rounded.
  std::pair<Value *, Value *> fastSqrt(Value *X) {
    Value *XB = bits(X);
    Value *Valid = B.CreateICmpULT(B.CreateSub(XB, c32(0x00800000)),
                                   c32(0x7f000000));
    Value *K = B.CreateSub(B.CreateAnd(B.CreateLShr(XB, 23), c32(0xff)), c32(127));
    Value *Odd = B.CreateAnd(K, c32(1));
    Value *Exp = B.CreateSelect(B.CreateICmpNE(Odd, c32(0)), c32(0x40000000),
                                c32(0x3f800000));
    Value *M = flt(B.CreateOr(B.CreateAnd(XB, c32(0x7fffff)), Exp));
    Value *NegM = B.CreateFNeg(M);
    Value *Y = B.CreateIntrinsic(Intrinsic::agx_rsqrt, {F32}, {M});
    Value *S0 = B.CreateFMul(M, Y);
    Value *S = fma(fma(B.CreateFNeg(S0), S0, M), B.CreateFMul(Y, fconst(0.5f)), S0);
    for (int I = 0; I < 2; ++I) {
      // s is correctly rounded iff s * down(s) < m <= s * up(s) (there are no
      // ties for square roots).
      Value *Up = nextUp(S), *Down = nextDown(S);
      Value *Low = B.CreateFCmpOGE(fma(S, Down, NegM), fconst(0.0f));
      Value *High = B.CreateFCmpOLT(fma(S, Up, NegM), fconst(0.0f));
      S = B.CreateSelect(High, Up, B.CreateSelect(Low, Down, S));
    }
    S = adjustMagnitude(S, fma(B.CreateFNeg(S), S, M), B.getFalse());
    Value *Half = B.CreateAShr(B.CreateSub(K, Odd), 1);
    Value *R = B.CreateAdd(bits(S), B.CreateShl(Half, 23));
    return {flt(R), Valid};
  }

  /// IEEE division of finite or special operands, correctly rounded.
  Value *div(Value *A, Value *D) {
    Value *AB = bits(A), *DB = bits(D);
    Term TA = unpack(AB, true), TD = unpack(DB, true);
    // Q = floor(MA * 2^26 / MD), with MA, MD in [2^23, 2^24): 26 or 27 bits.
    // A floating point estimate is exact to a few units; two integer
    // corrections make it exact.
    Value *X = B.CreateShl(TA.M, 26);
    Value *FD = B.CreateUIToFP(TD.M, F32);
    Value *Inv = B.CreateIntrinsic(Intrinsic::agx_rcp, {F32}, {FD});
    Value *Est = B.CreateFMul(B.CreateFMul(B.CreateUIToFP(TA.M, F32), Inv),
                              fconst(0x1p26f));
    Value *Q = B.CreateZExt(B.CreateFPToUI(Est, I32), I64);
    Value *R = B.CreateSub(X, B.CreateMul(Q, TD.M));
    Value *C = B.CreateFPToSI(
        B.CreateFMul(B.CreateSIToFP(R, F32), Inv), I32);
    Q = B.CreateAdd(Q, B.CreateSExt(C, I64));
    R = B.CreateSub(R, B.CreateMul(B.CreateSExt(C, I64), TD.M));
    for (int I = 0; I < 2; ++I) {
      Value *Low = B.CreateICmpSLT(R, c64(0));
      Q = B.CreateSelect(Low, B.CreateSub(Q, c64(1)), Q);
      R = B.CreateSelect(Low, B.CreateAdd(R, TD.M), R);
      Value *High = B.CreateICmpSGE(R, TD.M);
      Q = B.CreateSelect(High, B.CreateAdd(Q, c64(1)), Q);
      R = B.CreateSelect(High, B.CreateSub(R, TD.M), R);
    }
    Value *M = B.CreateOr(B.CreateShl(Q, 1),
                          B.CreateZExt(B.CreateICmpNE(R, c64(0)), I64));
    Value *E = B.CreateSub(B.CreateSub(TA.E, TD.E), c32(27));
    Value *Sign = B.CreateXor(TA.Sign, TD.Sign);
    Value *Bits = convert({Sign, M, E});

    // Zeros, infinities and NaNs.
    Value *SignBits = B.CreateShl(B.CreateZExt(Sign, I32), 31);
    Value *AZero = isZero(AB), *DZero = isZero(DB);
    Value *AInf = B.CreateICmpEQ(B.CreateAnd(AB, c32(0x7fffffff)), c32(0x7f800000));
    Value *DInf = B.CreateICmpEQ(B.CreateAnd(DB, c32(0x7fffffff)), c32(0x7f800000));
    Value *NaN = B.CreateOr(B.CreateFCmpUNO(A, D),
                            B.CreateOr(B.CreateAnd(AZero, DZero),
                                       B.CreateAnd(AInf, DInf)));
    Value *Inf = B.CreateOr(AInf, DZero);
    Value *Zero = B.CreateOr(AZero, DInf);
    Bits = B.CreateSelect(Zero, SignBits, Bits);
    Bits = B.CreateSelect(Inf, B.CreateOr(SignBits, c32(0x7f800000)), Bits);
    Bits = B.CreateSelect(NaN, c32(0x7fc00000), Bits);
    return flt(Bits);
  }

  /// IEEE square root, correctly rounded.
  Value *sqrt(Value *X) {
    Value *XB = bits(X);
    Term T = unpack(XB, true);
    // An even exponent: M in [2^23, 2^25).
    Value *Odd = B.CreateTrunc(T.E, I1);
    Value *M = B.CreateSelect(Odd, B.CreateShl(T.M, 1), T.M);
    Value *E = B.CreateSelect(Odd, B.CreateSub(T.E, c32(1)), T.E);
    // S = floor(sqrt(M * 2^28)), 26 or 27 bits.
    Value *W = B.CreateShl(M, 28);
    Value *FM = B.CreateUIToFP(M, F32);
    Value *Root = B.CreateFMul(
        FM, B.CreateIntrinsic(Intrinsic::agx_rsqrt, {F32}, {FM}));
    Value *S = B.CreateZExt(
        B.CreateFPToUI(B.CreateFMul(Root, fconst(0x1p14f)), I32), I64);
    Value *R = B.CreateSub(W, B.CreateMul(S, S));
    Value *Half = B.CreateIntrinsic(
        Intrinsic::agx_rcp, {F32},
        {B.CreateFMul(B.CreateUIToFP(S, F32), fconst(2.0f))});
    Value *C = B.CreateFPToSI(B.CreateFMul(B.CreateSIToFP(R, F32), Half), I32);
    S = B.CreateAdd(S, B.CreateSExt(C, I64));
    R = B.CreateSub(W, B.CreateMul(S, S));
    for (int I = 0; I < 2; ++I) {
      Value *Low = B.CreateICmpSLT(R, c64(0));
      R = B.CreateSelect(Low, B.CreateAdd(R, B.CreateSub(B.CreateShl(S, 1),
                                                         c64(1))),
                         R);
      S = B.CreateSelect(Low, B.CreateSub(S, c64(1)), S);
      Value *High = B.CreateICmpSGT(R, B.CreateShl(S, 1));
      R = B.CreateSelect(High, B.CreateSub(R, B.CreateAdd(B.CreateShl(S, 1),
                                                          c64(1))),
                         R);
      S = B.CreateSelect(High, B.CreateAdd(S, c64(1)), S);
    }
    Value *Root2 = B.CreateOr(B.CreateShl(S, 1),
                              B.CreateZExt(B.CreateICmpNE(R, c64(0)), I64));
    Value *RE = B.CreateSub(B.CreateAShr(B.CreateSub(E, c32(28)), 1), c32(1));
    Value *Bits = convert({B.getFalse(), Root2, RE});
    // sqrt(+-0) = +-0, sqrt(+inf) = +inf, NaN for negative values and NaNs.
    Bits = B.CreateSelect(B.CreateICmpEQ(XB, c32(0x7f800000)), XB, Bits);
    Bits = B.CreateSelect(
        B.CreateOr(B.CreateFCmpUNO(X, X),
                   B.CreateAnd(signBit(XB), B.CreateNot(isZero(XB)))),
        c32(0x7fc00000), Bits);
    Bits = B.CreateSelect(isZero(XB), XB, Bits);
    return flt(Bits);
  }

  /// Binary32 X + Y (or X - Y), rounded in the direction Rounding.
  Value *roundedAdd(Value *X, Value *Y, bool Sub) {
    Value *XB = bits(X), *YB = bits(Y);
    Term TX = unpack(XB, false), TY = unpack(YB, false);
    if (Sub)
      TY.Sign = B.CreateNot(TY.Sign);
    Value *Exact = flt(convert(add(TX, TY)));
    // Infinities and NaNs: denormal operands do not change the result.
    Value *HW = Sub ? B.CreateFSub(X, Y) : B.CreateFAdd(X, Y);
    return B.CreateSelect(B.CreateOr(isInfOrNaN(XB), isInfOrNaN(YB)), HW, Exact);
  }

  /// Binary32 X * Y, rounded in the direction Rounding.
  Value *roundedMul(Value *X, Value *Y) {
    Value *XB = bits(X), *YB = bits(Y);
    Value *Exact = flt(convert(mul(unpack(XB, false), unpack(YB, false))));
    Value *HW = B.CreateFMul(nonzeroNormal(X), nonzeroNormal(Y));
    return B.CreateSelect(B.CreateOr(isInfOrNaN(XB), isInfOrNaN(YB)), HW, Exact);
  }

  /// Binary32 X * Y + Z with one rounding in the direction Rounding.
  Value *roundedFma(Value *X, Value *Y, Value *Z) {
    Value *XB = bits(X), *YB = bits(Y), *ZB = bits(Z);
    Term P = mul(unpack(XB, false), unpack(YB, false));
    Value *Exact = flt(convert(add(P, unpack(ZB, false))));
    Value *HW = fma(nonzeroNormal(X), nonzeroNormal(Y), nonzeroNormal(Z));
    Value *Special = B.CreateOr(isInfOrNaN(XB),
                                B.CreateOr(isInfOrNaN(YB), isInfOrNaN(ZB)));
    return B.CreateSelect(Special, HW, Exact);
  }

  /// An integer converted to Fmt (float or half), rounded in the direction
  /// Rounding.
  Value *roundedFromInt(Value *V, bool Signed, Type *Ty) {
    Format Fmt = Ty->isHalfTy() ? Binary16 : Binary32;
    Value *W = Signed ? B.CreateSExtOrTrunc(V, I64) : B.CreateZExtOrTrunc(V, I64);
    Value *Neg = Signed ? B.CreateICmpSLT(W, c64(0)) : B.getFalse();
    Value *M = B.CreateSelect(Neg, B.CreateNeg(W), W);
    Value *Bits = convert({Neg, M, c32(0)}, Fmt);
    return toFloat(Bits, Ty);
  }

  /// A float converted to half, rounded in the direction Rounding.
  Value *roundedToHalf(Value *X) {
    Value *XB = bits(X);
    Value *HW = B.CreateFPTrunc(X, B.getHalfTy());
    Value *NegX = B.CreateICmpSLT(XB, c32(0));
    // A known direction: the hardware's conversion to nearest, one unit
    // toward the direction where it went past X (its half is a normal float
    // or zero, so the comparison is exact; that covers zeros, the overflow
    // to infinity and infinities, NaNs compare false). A float denormal,
    // which the hardware flushes, takes the integer conversion.
    if (auto *RC = dyn_cast<ConstantInt>(Rounding)) {
      uint64_t Dir = RC->getZExtValue();
      if (Dir == RoundNearestEven || Dir == RoundTowardZero || Dir == RoundUp ||
          Dir == RoundDown) {
        Value *R = HW;
        if (Dir != RoundNearestEven) {
          Value *E = B.CreateFPExt(HW, X->getType());
          Value *HB = B.CreateBitCast(HW, B.getInt16Ty());
          Value *Up = B.CreateAdd(HB, ConstantInt::get(B.getInt16Ty(), 1));
          Value *Down = B.CreateSub(HB, ConstantInt::get(B.getInt16Ty(), 1));
          // a unit up or down in magnitude (the sign bit is kept)
          Value *Adj;
          if (Dir == RoundTowardZero) {
            Value *Past =
                B.CreateFCmpOGT(B.CreateUnaryIntrinsic(Intrinsic::fabs, E),
                                B.CreateUnaryIntrinsic(Intrinsic::fabs, X));
            Adj = B.CreateSelect(Past, Down, HB);
          } else {
            bool UpDir = Dir == RoundUp;
            Value *Past = UpDir ? B.CreateFCmpOLT(E, X) : B.CreateFCmpOGT(E, X);
            // toward +inf: a positive grows, a negative shrinks (and the
            // reverse toward -inf)
            Value *Grow = UpDir ? B.CreateNot(NegX) : NegX;
            Adj = B.CreateSelect(Past, B.CreateSelect(Grow, Up, Down), HB);
          }
          R = B.CreateBitCast(Adj, B.getHalfTy());
        }
        // a float denormal (which the hardware flushes) is below half the
        // smallest half denormal: a zero of its sign, or that denormal
        // rounding away from zero
        Value *Mag = B.CreateAnd(XB, c32(0x7fffffff));
        Value *Denormal = B.CreateAnd(B.CreateICmpNE(Mag, c32(0)),
                                      B.CreateICmpULT(Mag, c32(0x800000)));
        Value *Away = Dir == RoundUp     ? B.CreateNot(NegX)
                      : Dir == RoundDown ? NegX
                                         : B.getFalse();
        Value *Tiny = B.CreateOr(
            B.CreateSelect(NegX, ConstantInt::get(B.getInt16Ty(), 0x8000),
                           ConstantInt::get(B.getInt16Ty(), 0)),
            B.CreateZExt(Away, B.getInt16Ty()));
        return B.CreateSelect(Denormal, B.CreateBitCast(Tiny, B.getHalfTy()),
                              R);
      }
    }
    Value *Exact = toFloat(convert(unpack(XB, false), Binary16), B.getHalfTy());
    return B.CreateSelect(isInfOrNaN(XB), HW, Exact);
  }

  /// Bits of Fmt in an i32 as a value of type Ty.
  Value *toFloat(Value *Bits, Type *Ty) {
    if (Ty->isHalfTy())
      return B.CreateBitCast(B.CreateTrunc(Bits, B.getInt16Ty()), Ty);
    return flt(Bits);
  }

  /// Round to an integral value in the direction Rounding.
  Value *roundedIntegral(Value *X) {
    auto Call = [&](Intrinsic::ID ID) { return B.CreateUnaryIntrinsic(ID, X); };
    Value *R = B.CreateSelect(roundingIs(RoundDown), Call(Intrinsic::floor),
                              Call(Intrinsic::roundeven));
    R = B.CreateSelect(roundingIs(RoundUp), Call(Intrinsic::ceil), R);
    return B.CreateSelect(roundingIs(RoundTowardZero), Call(Intrinsic::trunc), R);
  }

  /// flush(X) = |X| below the smallest normal ? +-0 : X, for float or half.
  Value *flushDenormal(Value *X) {
    Type *Ty = X->getType();
    APFloat Min = APFloat::getSmallestNormalized(Ty->getFltSemantics());
    Value *Small = B.CreateFCmpOLT(B.CreateUnaryIntrinsic(Intrinsic::fabs, X),
                                   ConstantFP::get(Ty, Min));
    Value *Zero = B.CreateBinaryIntrinsic(Intrinsic::copysign,
                                          ConstantFP::get(Ty, 0.0), X);
    return B.CreateSelect(Small, Zero, X);
  }

  /// A comparison operand as a signed integer, for zeros and denormals:
  /// -|x| for a negative x is 0x80000000 - x (mod 2^32), so no mask is
  /// needed (and -0 is 0, equal to +0).
  Value *denormalOrder(Value *Bits) {
    return B.CreateSelect(signBit(Bits), B.CreateSub(c32(0x80000000), Bits),
                          Bits);
  }

  /// fcmp of X with a zero, on X's bits alone where that is shorter than
  /// the general form (nullptr otherwise): equality is a zero test, and X
  /// above / below zero a range of its bits (which excludes zeros and NaNs).
  Value *compareZero(CmpInst::Predicate P, Value *X) {
    Value *XB = bits(X);
    switch (P) {
    case CmpInst::FCMP_OEQ:
      return isZero(XB);
    case CmpInst::FCMP_UNE:
      return B.CreateNot(isZero(XB));
    case CmpInst::FCMP_OGT: // bits in [0x00000001, 0x7f800000]
      return B.CreateICmpULT(B.CreateSub(XB, c32(1)), c32(0x7f800000));
    case CmpInst::FCMP_ULE:
      return B.CreateICmpUGE(B.CreateSub(XB, c32(1)), c32(0x7f800000));
    case CmpInst::FCMP_OLT: // bits in [0x80000001, 0xff800000]
      return B.CreateICmpULT(B.CreateSub(XB, c32(0x80000001)),
                             c32(0x7f800000));
    case CmpInst::FCMP_UGE:
      return B.CreateICmpUGE(B.CreateSub(XB, c32(0x80000001)),
                             c32(0x7f800000));
    default:
      return nullptr;
    }
  }

  /// A key built for V earlier in the block of the insertion point, before
  /// Before, or null.
  static Value *earlierKey(const Value *V, const Instruction *Before) {
    auto It = CompareKeyOf.find(V);
    if (It == CompareKeyOf.end())
      return nullptr;
    Instruction *K = It->second;
    if (K->getParent() != Before->getParent() || !K->comesBefore(Before))
      return nullptr;
    return K;
  }

  /// denormalOrder(XB) for the comparison operand X of Cmp, remembered; for a
  /// select of the block whose arms' keys are there already, the select of
  /// those keys (key(select c, a, b) = select c, key(a), key(b)).
  Value *orderKey(Value *X, Value *XB, const Instruction *Cmp) {
    Value *K = nullptr;
    auto *S = dyn_cast<SelectInst>(X);
    if (CarryCompareKeys && Cmp && S && S->getParent() == Cmp->getParent() &&
        !S->getCondition()->getType()->isVectorTy()) {
      Value *KT = earlierKey(S->getTrueValue(), Cmp);
      Value *KF = earlierKey(S->getFalseValue(), Cmp);
      if (KT && KF)
        K = B.CreateSelect(S->getCondition(), KT, KF);
    }
    if (!K)
      K = denormalOrder(XB);
    if (Cmp)
      if (auto *KI = dyn_cast<Instruction>(K))
        CompareKeyOf[X] = KI;
    return K;
  }
  Value *orderKey(Value *X, Value *XB) { return orderKey(X, XB, CmpI); }

  /// fcmp that orders denormals.
  Value *compare(CmpInst::Predicate P, Value *X, Value *Y, Value *HW) {
    if (match(Y, PatternMatch::m_AnyZeroFP()))
      if (Value *R = compareZero(P, X))
        return R;
    if (match(X, PatternMatch::m_AnyZeroFP()))
      if (Value *R = compareZero(CmpInst::getSwappedPredicate(P), Y))
        return R;
    Value *XB = bits(X), *YB = bits(Y);
    CmpI = dyn_cast<FCmpInst>(HW);
    // The hardware's comparison is right unless it sees the operands equal
    // (both flushed to zero, or equal): then the integer keys (an order of
    // all non-NaN values) decide; a NaN operand is never seen equal.
    Value *Both = CompareOnEqual ? B.CreateFCmpOEQ(X, Y)
                                 : B.CreateAnd(expZero(XB), expZero(YB));
    Value *VX = orderKey(X, XB), *VY = orderKey(Y, YB);
    Value *Int;
    switch (P) {
    case CmpInst::FCMP_OEQ:
    case CmpInst::FCMP_UEQ:
      Int = B.CreateICmpEQ(VX, VY);
      break;
    case CmpInst::FCMP_ONE:
    case CmpInst::FCMP_UNE:
      Int = B.CreateICmpNE(VX, VY);
      break;
    case CmpInst::FCMP_OLT:
    case CmpInst::FCMP_ULT:
      Int = B.CreateICmpSLT(VX, VY);
      break;
    case CmpInst::FCMP_OLE:
    case CmpInst::FCMP_ULE:
      Int = B.CreateICmpSLE(VX, VY);
      break;
    case CmpInst::FCMP_OGT:
    case CmpInst::FCMP_UGT:
      Int = B.CreateICmpSGT(VX, VY);
      break;
    case CmpInst::FCMP_OGE:
    case CmpInst::FCMP_UGE:
      Int = B.CreateICmpSGE(VX, VY);
      break;
    default:
      return HW; // ord, uno, true, false: denormals change nothing.
    }
    // An ordered inequality: X > Y (or >=) exactly where the hardware's X >= Y
    // holds and the keys order them so. Flushing is monotonic, so the
    // hardware's >= holds wherever the exact comparison does; it is false
    // for a NaN operand; and on non-NaN values the keys are an order in which
    // -0 equals +0.
    if (CompareGeKeys && !CompareOnEqual.getNumOccurrences())
      switch (P) {
      case CmpInst::FCMP_OGT:
      case CmpInst::FCMP_OGE:
        if (auto *BI = dyn_cast<Instruction>(Both))
          if (BI->use_empty())
            BI->eraseFromParent();
        return B.CreateAnd(B.CreateFCmpOGE(X, Y), Int);
      case CmpInst::FCMP_OLT:
      case CmpInst::FCMP_OLE:
        if (auto *BI = dyn_cast<Instruction>(Both))
          if (BI->use_empty())
            BI->eraseFromParent();
        return B.CreateAnd(B.CreateFCmpOLE(X, Y), Int);
      default:
        break;
      }
    return B.CreateSelect(Both, Int, HW);
  }

  /// X < Y, with denormals.
  Value *less(Value *X, Value *Y) {
    return compare(CmpInst::FCMP_OLT, X, Y, B.CreateFCmpOLT(X, Y));
  }

  /// minimumnum / maximumnum (and minnum / maxnum): a NaN operand is ignored,
  /// -0 < +0. With Propagate (minimum / maximum), NaN operands give NaN.
  Value *minMax(Value *X, Value *Y, bool Min, bool Propagate) {
    Value *XB = bits(X), *YB = bits(Y);
    Value *Pick;
    if (MinMaxKeys) {
      // (a total order of the non-NaN values: equal keys are equal bits)
      auto Key = [&](Value *VB) {
        return B.CreateSelect(B.CreateICmpSLT(VB, c32(0)),
                              B.CreateSub(c32(0x7fffffff), VB), VB);
      };
      Value *KX = Key(XB), *KY = Key(YB);
      Pick = B.CreateSelect(Min ? B.CreateICmpSLT(KX, KY) : B.CreateICmpSGT(KX, KY),
                            XB, YB);
    } else {
      Value *Lt = less(X, Y), *Gt = less(Y, X);
      Pick = Min ? B.CreateSelect(Lt, XB, B.CreateSelect(Gt, YB, B.CreateOr(XB, YB)))
                 : B.CreateSelect(Gt, XB, B.CreateSelect(Lt, YB, B.CreateAnd(XB, YB)));
    }
    Value *XNaN = B.CreateFCmpUNO(X, X), *YNaN = B.CreateFCmpUNO(Y, Y);
    if (Propagate) {
      Pick = B.CreateSelect(YNaN, YB, Pick);
      Pick = B.CreateSelect(XNaN, XB, Pick);
    } else {
      Pick = B.CreateSelect(YNaN, XB, Pick);
      Pick = B.CreateSelect(XNaN, YB, Pick);
    }
    return flt(Pick);
  }
};

} // namespace

char AGXStrictFP::ID = 0;

INITIALIZE_PASS_BEGIN(AGXStrictFP, DEBUG_TYPE, "AGX Strict FP", false, false)
INITIALIZE_PASS_DEPENDENCY(TargetPassConfig)
INITIALIZE_PASS_END(AGXStrictFP, DEBUG_TYPE, "AGX Strict FP", false, false)

FunctionPass *llvm::createAGXStrictFPPass() { return new AGXStrictFP(); }

static bool isF32(const Value *V) { return V->getType()->isFloatTy(); }

static Intrinsic::ID getIntrinsicID(const Instruction &I) {
  if (const auto *II = dyn_cast<IntrinsicInst>(&I))
    return II->getIntrinsicID();
  return Intrinsic::not_intrinsic;
}

/// Floating point operations whose NaN results are canonicalized.
static bool producesArithmeticNaN(const Instruction &I) {
  if (!I.getType()->isFPOrFPVectorTy())
    return false;
  // (nnan: a front end's promise that no NaN comes of it)
  if (isa<FPMathOperator>(I) && I.hasNoNaNs())
    return false;
  switch (I.getOpcode()) {
  case Instruction::FAdd:
  case Instruction::FSub:
  case Instruction::FMul:
  case Instruction::FDiv:
  case Instruction::FRem:
  case Instruction::FPExt:
  case Instruction::FPTrunc:
    return true;
  default:
    break;
  }
  switch (getIntrinsicID(I)) {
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
  case Intrinsic::round:
  case Intrinsic::minnum:
  case Intrinsic::maxnum:
  case Intrinsic::minimum:
  case Intrinsic::maximum:
  case Intrinsic::minimumnum:
  case Intrinsic::maximumnum:
  case Intrinsic::canonicalize:
  case Intrinsic::agx_rcp:
  case Intrinsic::agx_rsqrt:
    return true;
  default:
    return false;
  }
}

static cl::opt<bool> CanonicalNaNAtUses(
    "agx-canonical-nan-at-uses", cl::init(true), cl::Hidden,
    cl::desc("canonical-nan: no canonical NaN for a result whose every use "
             "canonicalizes its own NaN results or only tests for NaN"));

static cl::opt<bool> NaNUnobservedThroughSign(
    "agx-canonical-nan-unobserved-conversions", cl::init(true), cl::Hidden,
    cl::desc("canonical-nan: conversions to integers do not see a NaN's "
             "bits, and a negation or absolute value passes the question to "
             "its own uses"));

/// No use of V (directly or through selects and phis) sees the bits of a NaN
/// V: each is an operation of Canon, whose NaN results are canonicalized
/// whatever the NaN operands' bits (and which gives a NaN for a NaN operand,
/// or ignores it, as IEEE operations do), or a comparison.
static bool nanPayloadUnobserved(const Instruction &V,
                                 const SmallPtrSetImpl<const Instruction *> &Canon,
                                 DenseMap<const Instruction *, bool> &Memo,
                                 unsigned Depth) {
  if (auto It = Memo.find(&V); It != Memo.end())
    return It->second;
  // (a cycle of phis is taken as observed, also while it is being visited)
  Memo[&V] = false;
  if (Depth > 8 || V.use_empty())
    return false;
  bool OK = all_of(V.uses(), [&](const Use &U) {
    auto *UI = dyn_cast<Instruction>(U.getUser());
    if (!UI)
      return false;
    if (isa<FCmpInst>(UI))
      return true;
    if (Canon.contains(UI) && UI->getType()->isFloatingPointTy())
      return true;
    if (NaNUnobservedThroughSign) {
      // (a conversion to an integer: poison for a NaN, or 0 for any NaN
      // when saturating; a sign change: its uses see the payload)
      if (isa<FPToSIInst>(UI) || isa<FPToUIInst>(UI))
        return true;
      // (nnan: poison for a NaN operand)
      if (isa<FPMathOperator>(UI) && UI->hasNoNaNs())
        return true;
      Intrinsic::ID ID = getIntrinsicID(*UI);
      if (ID == Intrinsic::fptosi_sat || ID == Intrinsic::fptoui_sat)
        return true;
      if ((isa<UnaryOperator>(UI) &&
           cast<UnaryOperator>(UI)->getOpcode() == Instruction::FNeg) ||
          ID == Intrinsic::fabs)
        return UI->getType() == V.getType() &&
               nanPayloadUnobserved(*UI, Canon, Memo, Depth + 1);
    }
    if ((isa<PHINode>(UI) ||
         (isa<SelectInst>(UI) && U.getOperandNo() != 0)) &&
        UI->getType() == V.getType())
      return nanPayloadUnobserved(*UI, Canon, Memo, Depth + 1);
    return false;
  });
  Memo[&V] = OK;
  return OK;
}

/// Replace the NaN results of I by the canonical NaN.
static void canonicalizeNaN(Instruction &I) {
  Type *Ty = I.getType();
  const fltSemantics &Sem = Ty->getScalarType()->getFltSemantics();
  unsigned Width = APFloat::getSizeInBits(Sem);
  APFloat NaN(Sem, APInt::getSignedMaxValue(Width));
  IRBuilder<> B(I.getNextNode());
  SmallVector<Use *, 4> Uses;
  for (Use &U : I.uses())
    Uses.push_back(&U);
  Value *R = B.CreateSelect(B.CreateFCmpUNO(&I, &I), ConstantFP::get(Ty, NaN),
                            &I);
  for (Use *U : Uses)
    U->set(R);
}

/// A canonical NaN made on the bits of a float V (a front end does it so where
/// float comparisons may be taken for fast math), either
/// select((bits(V) & Abs) > bits(Inf), Abs, bits(V)) or, as InstCombine makes
/// it, select(bits(fabs(V)) > bits(Inf), NaN, V): returns V, or null. On AGX
/// a float comparison sees NaNs, and one fcmpsel replaces the and and icmpsel.
static Value *matchBitsCanonicalNaN(SelectInst &S) {
  using namespace PatternMatch;
  Value *X, *V;
  const APInt *Abs = nullptr, *Inf, *NaN = nullptr;
  if (match(&S, m_Select(m_SpecificICmp(ICmpInst::ICMP_UGT,
                                        m_And(m_Value(X), m_APInt(Abs)),
                                        m_APInt(Inf)),
                         m_APInt(NaN), m_Deferred(X)))) {
    auto *BC = dyn_cast<BitCastInst>(X);
    if (!BC)
      return nullptr;
    V = BC->getOperand(0);
  } else if (!match(&S, m_Select(m_SpecificICmp(
                                     ICmpInst::ICMP_UGT,
                                     m_BitCast(m_FAbs(m_Value(V))),
                                     m_APInt(Inf)),
                                 m_Constant(), m_Deferred(V)))) {
    return nullptr;
  }
  Type *FTy = V->getType();
  Type *ITy = S.getCondition()->getType();
  if (!FTy->getScalarType()->isFloatingPointTy() ||
      FTy->isVectorTy() != ITy->isVectorTy() ||
      (FTy->isVectorTy() && cast<VectorType>(FTy)->getElementCount() !=
                                cast<VectorType>(ITy)->getElementCount()))
    return nullptr;
  const fltSemantics &Sem = FTy->getScalarType()->getFltSemantics();
  unsigned W = APFloat::getSizeInBits(Sem);
  APInt Max = APInt::getSignedMaxValue(W);
  if (Inf->getBitWidth() != W ||
      *Inf != APFloat::getInf(Sem).bitcastToAPInt())
    return nullptr;
  if (Abs) {
    if (*Abs != Max || *NaN != Max)
      return nullptr;
  } else {
    auto *T = cast<Constant>(S.getTrueValue());
    auto *C = dyn_cast_or_null<ConstantFP>(
        T->getType()->isVectorTy() ? T->getSplatValue() : T);
    if (!C || C->getValueAPF().bitcastToAPInt() != Max)
      return nullptr;
  }
  return V;
}

/// Replace I by Fast where Slow is false, and by the value computed by Build
/// in a conditional block otherwise. Cond is built right after I.
/// Batched IEEE lowering (lowerIEEEGroups): in Collect mode the two helpers
/// below leave the fast result in place and record the condition under which
/// it is wrong; in Exact mode they replace the instruction by its exact
/// software result. Normal: a conditional slow path per operation.
enum class SlowPathMode { Normal, Collect, Exact };
static thread_local SlowPathMode SPMode = SlowPathMode::Normal;
static thread_local SmallVector<Value *, 16> SPInvalid;

/// Hardware results of grouped IEEE operations (lowerIEEEGroup), with the
/// block in which their run's check covers them: there they are never
/// denormal (the hardware flushes its results, and the check fails where the
/// right result is denormal), so operations in that block need not test them.
/// The block is the one holding the recorded instruction (the run's last
/// instruction, then its conditional branch), which per-operation slow paths
/// split off later move along with the run.
static thread_local DenseMap<const Value *, const Instruction *> GroupFast;

static cl::opt<bool> GroupNormal(
    "agx-ieee-group-normal", cl::init(true), cl::Hidden,
    cl::desc("IEEE runs checked together: no denormal tests of the run's "
             "results in the run"));

static cl::opt<bool> Exp2FixNormal(
    "agx-ieee-exp2-fix-normal", cl::init(true), cl::Hidden,
    cl::desc("IEEE runs checked together: an approximate 2^x's bias fix "
             "(fma(r, c, r)) of a run's result is not denormal in the run"));

static cl::opt<bool> Exp2RunNormal(
    "agx-ieee-exp2-run-normal", cl::init(false), cl::Hidden,
    cl::desc("IEEE runs checked together: an approximate 2^x takes the run's "
             "exact path for x <= -125, and an fma adding such a value to a "
             "product of its sign has no result test (off: 2-4% fewer "
             "instructions in softmax_online and attn_decode, 0.3-0.5% "
             "longer in the simulator)"));

static cl::opt<bool> Exp2ZeroWindow(
    "agx-ieee-exp2-zero-window", cl::init(true), cl::Hidden,
    cl::desc("Approximate 2^x: only -150 <= x <= -126 takes the exact path, "
             "x below -150 (2^x rounds to +0, the hardware's result) stays on "
             "the fast path"));

/// Approximate 2^x results (their bias fix) of runs checked together whose
/// check fails for x <= -125: where it passes, at least 2^-126.
static thread_local SmallPtrSet<const Value *, 8> Exp2RunFixed;

/// V is never negative (NaN aside): sign-preserving operations of
/// nonnegative values; a phi's cycle assumes it (each value of the cycle
/// then nonnegative by induction).
static bool knownNonNegative(const Value *V,
                             SmallPtrSetImpl<const Value *> &Visiting,
                             unsigned Depth = 0) {
  if (auto *C = dyn_cast<ConstantFP>(V))
    return !C->isNegative();
  auto *I = dyn_cast<Instruction>(V);
  if (!I || Depth > 8 || !I->getType()->isFloatTy())
    return false;
  if (auto *P = dyn_cast<PHINode>(I)) {
    if (!Visiting.insert(P).second)
      return true;
    return all_of(P->incoming_values(), [&](const Value *In) {
      return knownNonNegative(In, Visiting, Depth + 1);
    });
  }
  if (auto *S = dyn_cast<SelectInst>(I))
    return knownNonNegative(S->getTrueValue(), Visiting, Depth + 1) &&
           knownNonNegative(S->getFalseValue(), Visiting, Depth + 1);
  switch (I->getOpcode()) {
  case Instruction::UIToFP:
    return true;
  case Instruction::FMul:
  case Instruction::FAdd:
    return knownNonNegative(I->getOperand(0), Visiting, Depth + 1) &&
           knownNonNegative(I->getOperand(1), Visiting, Depth + 1);
  default:
    break;
  }
  switch (getIntrinsicID(*I)) {
  case Intrinsic::exp2:
  case Intrinsic::agx_exp2:
  case Intrinsic::exp:
  case Intrinsic::fabs:
  case Intrinsic::sqrt:
  case Intrinsic::agx_rsqrt:
    return true;
  case Intrinsic::fma:
  case Intrinsic::fmuladd:
    return knownNonNegative(I->getOperand(0), Visiting, Depth + 1) &&
           knownNonNegative(I->getOperand(1), Visiting, Depth + 1) &&
           knownNonNegative(I->getOperand(2), Visiting, Depth + 1);
  case Intrinsic::maxnum:
  case Intrinsic::maximum:
    return knownNonNegative(I->getOperand(0), Visiting, Depth + 1) ||
           knownNonNegative(I->getOperand(1), Visiting, Depth + 1);
  default:
    return false;
  }
}

/// V is not denormal where an operation in block At uses it.
static bool knownNotDenormal(Value *V, const BasicBlock *At) {
  for (unsigned D = 0; D < 4; ++D) {
    if (auto *C = dyn_cast<ConstantFP>(V))
      return !C->getValueAPF().isDenormal();
    if (auto It = GroupFast.find(V); It != GroupFast.end())
      return It->second->getParent() == At;
    Value *A;
    if (match(V, PatternMatch::m_FNeg(PatternMatch::m_Value(A))) ||
        match(V, PatternMatch::m_FAbs(PatternMatch::m_Value(A)))) {
      V = A;
      continue;
    }
    // (an approximate 2^x's bias fix r + r c, c >= 0: the hardware's fma,
    // flushed, of a run's result; for x >= 0 the result itself, selected)
    if (auto *S = dyn_cast<SelectInst>(V); Exp2FixNormal && S) {
      auto *F = dyn_cast<IntrinsicInst>(S->getTrueValue());
      if (F && F->getIntrinsicID() == Intrinsic::fma &&
          S->getFalseValue() == F->getArgOperand(0)) {
        V = F;
        continue;
      }
    }
    if (auto *F = dyn_cast<IntrinsicInst>(V);
        Exp2FixNormal && F && F->getIntrinsicID() == Intrinsic::fma &&
        F->getArgOperand(0) == F->getArgOperand(2) &&
        !F->hasMetadata("agx.keep-denormals") && !F->hasMetadata("agx.ieee") &&
        !F->hasMetadata("agx.exact")) {
      V = F->getArgOperand(0);
      continue;
    }
    // (the canonical NaN of a value)
    auto *S = dyn_cast<SelectInst>(V);
    auto *C = S ? dyn_cast<FCmpInst>(S->getCondition()) : nullptr;
    auto *NaN = S ? dyn_cast<ConstantFP>(S->getTrueValue()) : nullptr;
    if (!C || !NaN || !NaN->isNaN() ||
        C->getPredicate() != CmpInst::FCMP_UNO ||
        C->getOperand(0) != S->getFalseValue() ||
        C->getOperand(1) != S->getFalseValue())
      return false;
    V = S->getFalseValue();
  }
  return false;
}

static cl::opt<bool> FlushedResults(
    "agx-ieee-flushed-results", cl::init(true), cl::Hidden,
    cl::desc("IEEE binary32: no denormal tests of the results of untagged "
             "additions, multiplications and fmas in a flushing function "
             "(the hardware's, which flush their results)"));

/// The function's untagged binary32 arithmetic stays the hardware's, which
/// flushes denormal results (no ieee-fp32, or a function that flushes).
static thread_local bool HardwareFlushes = false;

/// Whether a value is never denormal by what computes it (IEEE semantics, the
/// value the lowering keeps): integer conversions, half extensions, square
/// roots, reciprocal square roots and rounding to integers give none, and
/// moves, selects and phis keep the property of what they choose from. A phi
/// cycle is assumed not denormal while it is visited (its values come from
/// its other incoming values through those moves).
static bool neverDenormal(const Value *V, SmallPtrSetImpl<const Value *> &Visiting,
                          unsigned Depth = 0) {
  if (auto *C = dyn_cast<ConstantFP>(V))
    return !C->getValueAPF().isDenormal();
  if (isa<UndefValue>(V))
    return false;
  auto *I = dyn_cast<Instruction>(V);
  if (!I || Depth > 6 || !I->getType()->isFloatTy())
    return false;
  // (an untagged addition, multiplication or fma of a flushing function: the
  // hardware's, which gives zero for a denormal result; a front end leaves
  // the tag off where the flush cannot change the result, x + 0.001f)
  if (FlushedResults && HardwareFlushes &&
      (I->getOpcode() == Instruction::FAdd ||
       I->getOpcode() == Instruction::FSub ||
       I->getOpcode() == Instruction::FMul ||
       getIntrinsicID(*I) == Intrinsic::fma ||
       getIntrinsicID(*I) == Intrinsic::fmuladd) &&
      !I->hasMetadata("agx.keep-denormals") && !I->hasMetadata("agx.ieee") &&
      !I->hasMetadata("agx.exact"))
    return true;
  switch (I->getOpcode()) {
  case Instruction::SIToFP:
  case Instruction::UIToFP:
    return true;
  case Instruction::FPExt:
    return I->getOperand(0)->getType()->isHalfTy();
  case Instruction::FNeg:
    return neverDenormal(I->getOperand(0), Visiting, Depth + 1);
  case Instruction::Select:
    return neverDenormal(I->getOperand(1), Visiting, Depth + 1) &&
           neverDenormal(I->getOperand(2), Visiting, Depth + 1);
  case Instruction::PHI: {
    if (!Visiting.insert(I).second)
      return true;
    bool R = all_of(cast<PHINode>(I)->incoming_values(), [&](const Value *In) {
      return neverDenormal(In, Visiting, Depth + 1);
    });
    Visiting.erase(I);
    return R;
  }
  default:
    break;
  }
  switch (getIntrinsicID(*I)) {
  case Intrinsic::sqrt:
  case Intrinsic::agx_rsqrt:
  case Intrinsic::floor:
  case Intrinsic::ceil:
  case Intrinsic::trunc:
  case Intrinsic::rint:
  case Intrinsic::nearbyint:
  case Intrinsic::roundeven:
  case Intrinsic::round:
    return true;
  case Intrinsic::fabs:
    return neverDenormal(I->getOperand(0), Visiting, Depth + 1);
  case Intrinsic::copysign:
  case Intrinsic::minnum:
  case Intrinsic::maxnum:
  case Intrinsic::minimum:
  case Intrinsic::maximum:
  case Intrinsic::minimumnum:
  case Intrinsic::maximumnum:
    return neverDenormal(I->getOperand(0), Visiting, Depth + 1) &&
           (getIntrinsicID(*I) == Intrinsic::copysign ||
            neverDenormal(I->getOperand(1), Visiting, Depth + 1));
  default:
    return false;
  }
}

static cl::opt<bool> OperandRanges(
    "agx-ieee-operand-ranges", cl::init(true), cl::Hidden,
    cl::desc("IEEE binary32: no denormal tests of operands that are never "
             "denormal by what computes them (conversions from integers and "
             "half, square roots, roundings)"));

/// The operands of each operation that are never denormal (bit K for operand
/// K), from the IR before any lowering: a lowering replaces an operation by
/// one of the same value, so the bits stay right for its users.
static thread_local DenseMap<const Instruction *, unsigned> OperandNotDenormal;

static cl::opt<bool> InvariantAddLimit(
    "agx-ieee-invariant-add-limit", cl::init(true), cl::Hidden,
    cl::desc("IEEE additions with a loop-invariant operand y: the test "
             "|x| < 2^-101 and |y| < 2^-101 as |x| < (|y| < 2^-101 ? 2^-101 "
             ": 0), the limit selected once before the loop"));

static cl::opt<bool> InvariantMulLimit(
    "agx-ieee-invariant-mul-limit", cl::init(true), cl::Hidden,
    cl::desc("IEEE multiplications with a loop-invariant factor y: the test "
             "|x y| <= 2^-125, x != 0 and y != 0 as |x y| <= (y == 0 ? -1 : "
             "2^-125) and x != 0, the limit selected once before the loop"));

/// For an addition, subtraction or multiplication with one operand defined outside a loop
/// containing it (and the other not): that operand's index and where its
/// limit is computed (the terminator of the preheader of the outermost such
/// loop), from the IR before any lowering. The operand dominates the loop's
/// header, so it, or the join that replaces it once lowered, dominates the
/// preheader's end.
static thread_local DenseMap<const Instruction *, std::pair<unsigned, Instruction *>>
    InvariantAddOperand;
/// The limits made so far: (operand, insertion point) -> limit.
static thread_local DenseMap<std::pair<Value *, Instruction *>, Value *> AddLimitOf;
static thread_local DenseMap<std::pair<Value *, Instruction *>, Value *> MulLimitOf;

static void recordInvariantAddOperands(Function &F, ArrayRef<Instruction *> Ops) {
  InvariantAddOperand.clear();
  AddLimitOf.clear();
  MulLimitOf.clear();
  if (!InvariantAddLimit)
    return;
  DominatorTree DT(F);
  LoopInfo LI(DT);
  if (LI.empty())
    return;
  for (Instruction *I : Ops) {
    if (I->getOpcode() != Instruction::FAdd && I->getOpcode() != Instruction::FSub &&
        !(I->getOpcode() == Instruction::FMul && InvariantMulLimit))
      continue;
    Loop *L = LI.getLoopFor(I->getParent());
    if (!L)
      continue;
    // the outermost loop containing I but not operand V's definition
    auto OuterLoop = [&](Value *V) -> Loop * {
      if (isa<Constant>(V))
        return nullptr;
      auto *VI = dyn_cast<Instruction>(V);
      if (!VI && !isa<Argument>(V))
        return nullptr;
      Loop *Out = nullptr;
      for (Loop *M = L; M; M = M->getParentLoop()) {
        if (VI && M->contains(VI->getParent()))
          break;
        Out = M;
      }
      return Out;
    };
    Loop *L0 = OuterLoop(I->getOperand(0)), *L1 = OuterLoop(I->getOperand(1));
    if (!L0 == !L1)
      continue;
    unsigned K = L0 ? 0 : 1;
    BasicBlock *PH = (L0 ? L0 : L1)->getLoopPreheader();
    if (!PH)
      continue;
    InvariantAddOperand[I] = {K, PH->getTerminator()};
  }
}

static void recordOperandRanges(ArrayRef<Instruction *> Ops) {
  OperandNotDenormal.clear();
  CompareKeyOf.clear();
  if (!OperandRanges)
    return;
  for (Instruction *I : Ops) {
    unsigned Mask = 0;
    for (unsigned K = 0, E = std::min(I->getNumOperands(), 8u); K < E; ++K) {
      SmallPtrSet<const Value *, 8> Visiting;
      if (I->getOperand(K)->getType()->isFloatTy() &&
          neverDenormal(I->getOperand(K), Visiting))
        Mask |= 1u << K;
    }
    if (Mask)
      OperandNotDenormal[I] = Mask;
  }
}

/// Operand K of I is not denormal where I uses it.
static bool operandNotDenormal(const Instruction &I, unsigned K) {
  if (auto It = OperandNotDenormal.find(&I);
      It != OperandNotDenormal.end() && (It->second >> K & 1))
    return true;
  return knownNotDenormal(I.getOperand(K), I.getParent());
}

/// Loaded values tested for denormals together where they are loaded
/// (groupLoadTests): each one's group's flag, which an operation's condition
/// includes in place of the value's own denormal test (once per run).
static thread_local DenseMap<const Value *, Value *> GroupFlagOf;
static thread_local SmallPtrSet<Value *, 8> GroupFlagsInRun;

static Value *groupFlag(const Instruction &I, unsigned K) {
  if (GroupFlagOf.empty())
    return nullptr;
  auto It = GroupFlagOf.find(I.getOperand(K));
  return It == GroupFlagOf.end() ? nullptr : It->second;
}

/// Flag F in the condition being built: nullptr where the run has it.
static Value *useGroupFlag(Value *F);

/// The thread's taint (an i1 alloca, promoted at the end): some tested load
/// so far was tiny.
static thread_local AllocaInst *Taint = nullptr;
/// Every finite value of an operation is a multiple of 2^-126 (and so are its
/// float operands) while the taint is clear.
static thread_local SmallPtrSet<const Instruction *, 32> GranSafeOps;
/// Those whose granularity holds without the taint (recordGranSafe).
static thread_local SmallPtrSet<const Instruction *, 32> GranAlwaysOps;
/// The exact copies of -agx-ieee-taint-spans (run only with the taint set):
/// lowered one at a time, not in runs (whose hardware results the copy would
/// compute for nothing).
static thread_local SmallPtrSet<const Instruction *, 32> TaintExactOps;

static cl::opt<bool> TaintSpanExactBlocks(
    "agx-ieee-taint-span-exact-blocks", cl::init(true), cl::Hidden,
    cl::desc("-agx-ieee-taint-spans: each of the exact copy's taint-only "
             "operations is its slow path in a block of its own under the "
             "taint (its operations not interleaved with the others')"));
/// Whether the run being collected has an operation whose result test the
/// taint stands for (loaded once, where the run's check is: after the taint
/// stores of every load group its operations use, which may come between
/// them).
static thread_local bool RunTaint = false;

static cl::opt<bool> GranSafeSingle(
    "agx-ieee-gran-safe-single", cl::init(true), cl::Hidden,
    cl::desc("Operations lowered one at a time (outside IEEE runs) also "
             "replace their result test with the load-group taint"));

static cl::opt<bool> GranSafeOperands(
    "agx-ieee-gran-safe-operands", cl::init(true), cl::Hidden,
    cl::desc("An fma whose result test the taint stands for drops its "
             "operands' denormal tests too"));

/// The taint for operation I's condition at B (nullptr: I is not one whose
/// result test the taint stands for; false in a run, whose check has it).
static Value *granSafe(const Instruction &I, IRBuilderBase &B) {
  if (GranAlwaysOps.contains(&I))
    return B.getFalse();
  if (!Taint || !GranSafeOps.contains(&I))
    return nullptr;
  if (SPMode == SlowPathMode::Collect) {
    RunTaint = true;
    return B.getFalse();
  }
  if (!GranSafeSingle)
    return nullptr;
  return B.CreateLoad(B.getInt1Ty(), Taint);
}


static cl::opt<bool> GroupChain(
    "agx-ieee-group-chain", cl::init(true), cl::Hidden,
    cl::desc("IEEE runs checked together: each multiplication's and fma's "
             "condition as selects that fall back to the run's condition so "
             "far (fcmpsel / icmpsel chains), not or-ed after"));

/// In a run's collection (lowerIEEEGroup): the condition of the run so far,
/// which a chained condition includes.
static thread_local Value *SPPrev = nullptr;
static thread_local bool SPChained = false;
static Value *useGroupFlag(Value *F) {
  if (SPMode == SlowPathMode::Collect && !GroupFlagsInRun.insert(F).second)
    return nullptr;
  return F;
}

static Value *chainPrev() {
  if (SPMode != SlowPathMode::Collect || !GroupChain || !SPPrev)
    return nullptr;
  SPChained = true;
  return SPPrev;
}

/// Prev, or Tiny with neither factor zero: as selects falling back to Prev.
static Value *chainTiny(IRBuilderBase &B, Value *Tiny, Value *ZX, Value *ZY,
                        Value *Prev) {
  if (ZX == ZY) // (a square)
    return B.CreateSelect(Tiny, B.CreateSelect(ZX, Prev, B.getTrue()), Prev);
  Value *NZ = B.CreateSelect(ZY, Prev, B.getTrue());
  NZ = B.CreateSelect(ZX, Prev, NZ);
  return B.CreateSelect(Tiny, NZ, Prev);
}

/// Operand K of I is zero: a float comparison where it is not denormal (which
/// the hardware compares as zero), else on its bits.
static Value *zeroTest(const Instruction &I, unsigned K, SoftFloat &SF,
                       IRBuilderBase &B) {
  Value *V = I.getOperand(K);
  // (a value of a tested group: its flag is in the condition, so where it is
  // denormal, the comparison's zero does not matter)
  if (operandNotDenormal(I, K) || groupFlag(I, K))
    return B.CreateFCmpOEQ(V, ConstantFP::get(V->getType(), 0.0));
  return SF.isZero(SF.bits(V));
}

static cl::opt<bool> SharedFactorKey(
    "agx-ieee-shared-factor-key", cl::init(true), cl::Hidden,
    cl::desc("IEEE products of two operands that may be denormal: their "
             "denormal and zero tests on the unsigned minimum of the two "
             "class keys (a zero factor is the key 0xfffffe, a denormal one "
             "below 0xfffffd, a normal one above)"));

/// V is a factor of one product (fmul / fma) of the function only (not
/// counting the exact paths' copies, which are not in a block yet).
static bool inOneProduct(const Value *V) {
  unsigned N = 0;
  for (const User *U : V->users()) {
    auto *UI = dyn_cast<Instruction>(U);
    if (!UI || !UI->getParent())
      continue;
    Intrinsic::ID ID = getIntrinsicID(*UI);
    if (UI->getOpcode() == Instruction::FMul || ID == Intrinsic::fma ||
        ID == Intrinsic::fmuladd)
      ++N;
  }
  return N <= 1;
}

static cl::opt<bool> RareZeroFactors(
    "agx-ieee-rare-zero-factors", cl::init(true), cl::Hidden,
    cl::desc("IEEE products: no zero test for a factor that is zero only "
             "for an infinite or underflowing argument (a reciprocal, "
             "reciprocal square root or exp2 result): such a zero takes the "
             "exact path, where the test only let a zero product pass"));

/// V is zero only for an infinite argument (rcp, rsqrt) or an underflowing
/// one (exp2), or is a NaN: a select of such values or NaN constants, or a
/// Newton step fma(e, y, y) of such a y. (Only how often the exact path
/// runs depends on this: a zero factor without its test takes it.)
static bool rarelyZero(const Value *V, unsigned Depth = 0) {
  if (auto *C = dyn_cast<ConstantFP>(V))
    return C->isNaN() || !C->isZero();
  if (auto *S = dyn_cast<SelectInst>(V))
    return Depth < 4 && rarelyZero(S->getTrueValue(), Depth + 1) &&
           rarelyZero(S->getFalseValue(), Depth + 1);
  auto *II = dyn_cast<IntrinsicInst>(V);
  switch (II ? II->getIntrinsicID() : Intrinsic::not_intrinsic) {
  case Intrinsic::fma: // a Newton step y + e * y of a rarely zero y
    return Depth < 4 && II->getArgOperand(1) == II->getArgOperand(2) &&
           rarelyZero(II->getArgOperand(2), Depth + 1);
  case Intrinsic::agx_rcp:
  case Intrinsic::agx_rsqrt:
  case Intrinsic::agx_exp2:
    return true;
  default:
    return false;
  }
}

static cl::opt<bool> GeometricMiddle(
    "agx-ieee-geometric-middle", cl::init(true), cl::Hidden,
    cl::desc("IEEE runs: no tiny test for the middle product p2 = b * p1 of "
             "p1 = b * a, p2, p3 = b * p2 (b rarely zero, all three in the "
             "run): |p2| is about the geometric mean of |p1| and |p3|, so it "
             "is tiny only where one of them is; p3's zero test of p2 tests "
             "p1 instead (a flushed p2 is zero where p1 is not)"));

/// The members of the run being collected (lowerIEEEGroup).
static thread_local const SmallPtrSetImpl<Instruction *> *RunMembers = nullptr;

static cl::opt<bool> RunProductZeros(
    "agx-ieee-run-product-zeros", cl::init(true), cl::Hidden,
    cl::desc("IEEE runs: the zero test of a product p = x * y of the run, "
             "as a factor of a later product of the run, is p's own factor "
             "test (x's where y is rarely zero): where the run's check "
             "passes, p is zero only where that test says a factor is "
             "(p's tiny test), and where it says so, p is zero or a NaN, "
             "whose products are NaNs either way"));

/// Products of the run being collected: their factors' zero test (one
/// value, no instruction of its own), built where their check was.
static thread_local DenseMap<const Value *, Value *> RunZeroOf;

static cl::opt<bool> ZeroLimits(
    "agx-ieee-zero-limits", cl::init(false), cl::Hidden,
    cl::desc("IEEE products (fmul, fma): the tiny result test against a "
             "limit, -1 where a factor is zero (no result passes as tiny) "
             "and 2^-125 otherwise, not a zero test chained through the "
             "run's condition: one factor's limit, built once in a run, "
             "serves all its products (a force's factor in three "
             "accumulators). A NaN product of a zero factor takes the exact "
             "path. Off: fewer instructions, but the compare waits on the "
             "limit's select and the simulator times nbody, conv3x3 and "
             "rmsnorm slower"));

/// The run's limits of one zero test, select(Z, -1, 2^-125).
static thread_local DenseMap<Value *, Value *> ZeroLimitOf;

/// The tiny limit of a product of factors with zero tests ZX and ZY.
static Value *zeroLimit(IRBuilderBase &B, SoftFloat &SF, Value *ZX, Value *ZY) {
  auto IsFalse = [](Value *V) {
    auto *C = dyn_cast<Constant>(V);
    return C && C->isNullValue();
  };
  Value *Neg = ConstantFP::get(B.getFloatTy(), -1.0);
  bool Memo = SPMode == SlowPathMode::Collect && RunMembers;
  auto One = [&](Value *Z) -> Value * {
    if (IsFalse(Z))
      return SF.fconst(0x1p-125f);
    if (Memo)
      if (Value *L = ZeroLimitOf.lookup(Z))
        return L;
    Value *L = B.CreateSelect(Z, Neg, SF.fconst(0x1p-125f));
    if (Memo)
      ZeroLimitOf[Z] = L;
    return L;
  };
  if (ZX == ZY || IsFalse(ZY))
    return One(ZX);
  if (IsFalse(ZX))
    return One(ZY);
  // (the factor whose limit the run has already, else y's, inside)
  if (Memo && ZeroLimitOf.count(ZX) && !ZeroLimitOf.count(ZY))
    std::swap(ZX, ZY);
  return B.CreateSelect(ZX, Neg, One(ZY));
}

static Value *runProductZero(const Value *V) {
  if (!RunProductZeros || SPMode != SlowPathMode::Collect || !RunMembers)
    return nullptr;
  auto It = RunZeroOf.find(V);
  return It == RunZeroOf.end() ? nullptr : It->second;
}

/// P = fmul(B, Z) or fmul(Z, B), Z != B: Z.
static Value *mulBy(Value *P, Value *B) {
  auto *PI = dyn_cast<BinaryOperator>(P);
  if (!PI || PI->getOpcode() != Instruction::FMul ||
      PI->getOperand(0) == PI->getOperand(1))
    return nullptr;
  if (PI->getOperand(0) == B)
    return PI->getOperand(1);
  if (PI->getOperand(1) == B)
    return PI->getOperand(0);
  return nullptr;
}

/// P2 is the middle of p1 = b * a, p2 = b * p1, p3 = b * p2 in the run
/// being collected (a not itself b * something, so p1 is tested): p1.
static Instruction *geometricMiddle(Instruction *P2) {
  if (!GeometricMiddle || SPMode != SlowPathMode::Collect || !RunMembers ||
      !RunMembers->contains(P2))
    return nullptr;
  for (unsigned K : {0u, 1u}) {
    Value *Bv = P2->getOperand(K);
    auto *P1 = dyn_cast<Instruction>(P2->getOperand(1 - K));
    if (!P1 || !rarelyZero(Bv) || !RunMembers->contains(P1))
      continue;
    Value *A = mulBy(P1, Bv);
    if (!A || mulBy(A, Bv) || mulBy(P2, Bv) != P1)
      continue;
    for (User *U : P2->users())
      if (auto *P3 = dyn_cast<Instruction>(U);
          P3 && RunMembers->contains(P3) && mulBy(P3, Bv) == P2)
        return P1;
  }
  return nullptr;
}

/// The zero tests of the factors of a product I (operands 0 and 1), and,
/// where both may be denormal, Den set to whether either is: on the minimum
/// of their class keys, one zero test for both (which is "a factor is zero"
/// only where neither is denormal: where one is, the check fails anyway, or
/// for a product alone a denormal times zero takes the exact path).
static bool factorTests(Instruction &I, SoftFloat &SF, IRBuilderBase &B,
                        Value *&ZX, Value *&ZY, Value **Den) {
  Value *X = I.getOperand(0), *Y = I.getOperand(1);
  // (not where both factors are in other products too, an outer product's:
  // a minimum per pair keeps more values live than a test per operand)
  if (SharedFactorKey && ClassKey && X != Y && !operandNotDenormal(I, 0) &&
      !operandNotDenormal(I, 1) && !groupFlag(I, 0) && !groupFlag(I, 1) &&
      (inOneProduct(X) || inOneProduct(Y))) {
    Value *M = SF.umin(SF.classKey(SF.bits(X)), SF.classKey(SF.bits(Y)));
    ZX = ZY = B.CreateICmpEQ(M, SF.c32(0xfffffe));
    if (Den)
      *Den = B.CreateICmpULT(M, SF.c32(0xfffffd));
    return true;
  }
  // (a factor that is rarely zero: no test, a zero product of it is checked
  // like any other tiny result, conservatively)
  // (a geometric middle factor, untested: zero where its tested factor is)
  auto Zero = [&](unsigned K) -> Value * {
    Value *V = I.getOperand(K);
    if (RareZeroFactors && rarelyZero(V))
      return B.getFalse();
    if (Value *Z = runProductZero(V))
      return Z;
    if (auto *VI = dyn_cast<Instruction>(V))
      if (Instruction *P1 = geometricMiddle(VI); P1 && mulBy(&I, VI)) {
        if (Value *Z = runProductZero(P1))
          return Z;
        return B.CreateFCmpOEQ(P1, ConstantFP::get(P1->getType(), 0.0));
      }
    return zeroTest(I, K, SF, B);
  };
  ZX = Zero(0);
  ZY = Y == X ? ZX : Zero(1);
  if (Den)
    *Den = nullptr;
  return false;
}

static cl::opt<bool> RunDenormalFlags(
    "agx-ieee-run-denormal-flags", cl::init(true), cl::Hidden,
    cl::desc("IEEE runs: an operand that an earlier run's join gives (its "
             "hardware result or its exact path's) is tested for denormals "
             "by that run's condition (its exact path taken), once per run, "
             "not by a test of its bits"));

namespace {
/// A run's join (lowerIEEEGroup): its float results are phis of the
/// hardware result, never denormal, and the exact path's; the run's
/// condition (whether it took the exact path) bounds whether any is.
struct RunJoin {
  Value *Bad;
};
} // namespace

static thread_local SmallVector<std::unique_ptr<RunJoin>, 16> RunJoins;
static thread_local DenseMap<const Value *, RunJoin *> JoinOf;
/// The earlier runs whose conditions the run being collected already tests.
static thread_local SmallPtrSet<RunJoin *, 8> FlagsInRun;
/// The earlier runs that give the run being collected enough operands for
/// their condition to replace the operands' own tests.
static thread_local SmallPtrSet<RunJoin *, 8> FlagRuns;

static cl::opt<unsigned> RunDenormalFlagsMin(
    "agx-ieee-run-denormal-flags-min", cl::init(3), cl::Hidden,
    cl::desc("Fewest operands of a run from one earlier run for that run's "
             "condition to stand for their denormal tests (one operand's "
             "test merges with the others' as a minimum of keys)"));

static cl::opt<bool> PhiDenormalFlags(
    "agx-ieee-phi-denormal-flags", cl::init(true), cl::Hidden,
    cl::desc("IEEE runs: the denormal test of a phi (a loop's accumulator) "
             "is one i1 phi for the block's phis, of their incoming values' "
             "flags: false for a normal constant, for a run's result (or a "
             "single operation's) false from its hardware value and the "
             "test of the exact path's value there; where some incoming "
             "value is neither, the phis' own tests after all. Not for a "
             "product's factor (its zero test shares the denormal test's "
             "key)"));

namespace {
/// A block's phis whose denormal tests a run took as one flag phi, which
/// patchPhiFlags fills in.
struct PhiFlag {
  PHINode *Flag = nullptr;
  SmallVector<PHINode *, 4> Phis;
};
} // namespace

static thread_local DenseMap<BasicBlock *, PhiFlag> PhiFlags;
/// The phis of single operations' slow paths (lowerWithSlowPath), of the
/// hardware value (never denormal) first and the slow path's.
static thread_local ValueMap<const Value *, bool> SlowJoinBad;
/// The blocks whose flag the run being collected tests already.
static thread_local SmallPtrSet<BasicBlock *, 4> PhiFlagsInRun;

/// A float phi's denormal test in a run: its block's flag, once per run
/// (nullptr: tested already).
static std::optional<Value *> phiDenormal(Value *V) {
  auto *PN = dyn_cast<PHINode>(V);
  if (!PhiDenormalFlags || !PN || !isF32(PN) ||
      SPMode != SlowPathMode::Collect || JoinOf.count(PN) || SlowJoinBad.count(PN))
    return std::nullopt;
  // (not a product's factor, whose zero test shares the bits' key with the
  // denormal test: the flag would only add its phi)
  for (const Use &U : PN->uses()) {
    auto *UI = dyn_cast<Instruction>(U.getUser());
    if (!UI)
      continue;
    Intrinsic::ID ID = getIntrinsicID(*UI);
    if (UI->getOpcode() == Instruction::FMul ||
        ((ID == Intrinsic::fma || ID == Intrinsic::fmuladd) && U.getOperandNo() < 2))
      return std::nullopt;
  }
  BasicBlock *H = PN->getParent();
  PhiFlag &E = PhiFlags[H];
  if (!E.Flag) {
    IRBuilder<> HB(H, H->begin());
    E.Flag = HB.CreatePHI(HB.getInt1Ty(), PN->getNumIncomingValues(), "denflag");
    for (BasicBlock *P : PN->blocks())
      E.Flag->addIncoming(PoisonValue::get(HB.getInt1Ty()), P);
  }
  if (!is_contained(E.Phis, PN))
    E.Phis.push_back(PN);
  if (!PhiFlagsInRun.insert(H).second)
    return nullptr;
  return E.Flag;
}

/// The flag phis' incoming values (before the runs' joins are forgotten):
/// for each incoming block, the or of its values' flags, a constant's, a
/// run's condition for the run's result, or another block's flag for one of
/// that block's phis (outer loops'), which then gets its own flag phi.
static void patchPhiFlags(Function &F) {
  if (PhiFlags.empty())
    return;
  LLVMContext &Ctx = F.getContext();
  // (a join's flag, for the joins of one run (the same block and the same
  // exact path): an i1 phi of false from the hardware values and the exact
  // values' tests at the end of the exact path)
  using JoinKey = std::pair<BasicBlock *, BasicBlock *>;
  auto KeyOf = [](PHINode *J) {
    return JoinKey(J->getParent(), J->getIncomingBlock(1));
  };
  DenseMap<JoinKey, PHINode *> JoinFlag;
  DenseMap<JoinKey, SmallVector<PHINode *, 4>> JoinsOf;
  auto JoinFlagOf = [&](PHINode *J) -> Value * {
    JoinKey Key = KeyOf(J);
    auto &Js = JoinsOf[Key];
    if (!is_contained(Js, J))
      Js.push_back(J);
    PHINode *&FP = JoinFlag[Key];
    if (!FP) {
      IRBuilder<> JB(J->getParent(), J->getParent()->begin());
      FP = JB.CreatePHI(JB.getInt1Ty(), 2, "denjoin");
      FP->addIncoming(ConstantInt::getFalse(Ctx), J->getIncomingBlock(0));
      FP->addIncoming(PoisonValue::get(JB.getInt1Ty()), J->getIncomingBlock(1));
    }
    return FP;
  };
  // (where X, the value of a phi from P, is known: its flag, or nullptr
  // for a phi to follow; false where it is not known)
  auto Known = [&](Value *X, Value *&Flag) {
    Flag = nullptr;
    if (auto *C = dyn_cast<ConstantFP>(X)) {
      Flag = ConstantInt::getBool(Ctx, C->getValueAPF().isDenormal());
      return true;
    }
    if (isa<UndefValue>(X)) {
      Flag = ConstantInt::getFalse(Ctx);
      return true;
    }
    auto *J = dyn_cast<PHINode>(X);
    if (!J || !isF32(J))
      return false;
    if ((JoinOf.count(J) || SlowJoinBad.count(J)) && J->getNumIncomingValues() == 2 &&
        J->getIncomingBlock(0) != J->getIncomingBlock(1)) {
      Flag = JoinFlagOf(J);
      return true;
    }
    return true; // (a phi to follow)
  };
  for (auto &[H, E] : PhiFlags) {
    // the phis that the flag stands for, by block, closed under incoming
    // phis (an outer loop's)
    MapVector<BasicBlock *, SmallVector<PHINode *, 4>> Blocks;
    SmallVector<PHINode *, 16> Stack(E.Phis.begin(), E.Phis.end());
    SmallPtrSet<PHINode *, 16> Seen(E.Phis.begin(), E.Phis.end());
    bool OK = true;
    while (OK && !Stack.empty()) {
      PHINode *PN = Stack.pop_back_val();
      Blocks[PN->getParent()].push_back(PN);
      for (unsigned K = 0; OK && K < PN->getNumIncomingValues(); ++K) {
        Value *X = PN->getIncomingValue(K), *Flag;
        if (!Known(X, Flag))
          OK = false;
        else if (!Flag && Seen.insert(cast<PHINode>(X)).second)
          Stack.push_back(cast<PHINode>(X));
      }
    }
    if (!OK) {
      // (the phis' own tests, after the phis)
      IRBuilder<> B(H, H->getFirstInsertionPt());
      SoftFloat SF(B);
      Value *Any = nullptr;
      for (PHINode *PN : E.Phis) {
        Value *D = SF.isDenormal(SF.bits(PN));
        Any = Any ? B.CreateOr(Any, D) : D;
      }
      E.Flag->replaceAllUsesWith(Any);
      E.Flag->eraseFromParent();
      continue;
    }
    DenseMap<BasicBlock *, PHINode *> FlagOf;
    for (auto &[BB, Phis] : Blocks) {
      if (BB == H) {
        FlagOf[BB] = E.Flag;
        continue;
      }
      IRBuilder<> HB(BB, BB->begin());
      PHINode *Flag = HB.CreatePHI(HB.getInt1Ty(),
                                   Phis.front()->getNumIncomingValues(), "denflag");
      for (BasicBlock *P : Phis.front()->blocks())
        Flag->addIncoming(PoisonValue::get(HB.getInt1Ty()), P);
      FlagOf[BB] = Flag;
    }
    for (auto &[BB, Phis] : Blocks) {
      PHINode *Flag = FlagOf[BB];
      for (unsigned K = 0; K < Flag->getNumIncomingValues(); ++K) {
        BasicBlock *P = Flag->getIncomingBlock(K);
        SmallVector<Value *, 4> Flags;
        for (PHINode *PN : Phis) {
          Value *X = PN->getIncomingValueForBlock(P), *V;
          Known(X, V);
          if (!V)
            V = FlagOf.lookup(cast<PHINode>(X)->getParent());
          if (auto *CI = dyn_cast<ConstantInt>(V); CI && CI->isZero())
            continue;
          if (!is_contained(Flags, V))
            Flags.push_back(V);
        }
        IRBuilder<> B(P->getTerminator());
        Value *Any = nullptr;
        for (Value *V : Flags)
          Any = Any ? B.CreateOr(Any, V) : V;
        Flag->setIncomingValue(K, Any ? Any : ConstantInt::getFalse(Ctx));
      }
    }
  }
  // the joins' flags: their exact values' tests
  for (auto &[Key, FP] : JoinFlag) {
    IRBuilder<> TB(Key.second->getTerminator());
    SoftFloat SF(TB);
    Value *Any = nullptr;
    for (PHINode *J : JoinsOf[Key]) {
      Value *D = SF.isDenormal(SF.bits(J->getIncomingValue(1)));
      Any = Any ? TB.CreateOr(Any, D) : D;
    }
    FP->setIncomingValue(1, Any);
  }
  PhiFlags.clear();
}

/// Operand V's denormal test in a run being collected: an earlier run's
/// result is that run's flag, once per run (nullptr: no test needed, the
/// run tests the flag already); else the test of its bits.
static Value *operandDenormal(Value *V, Value *VB, SoftFloat &SF) {
  if (std::optional<Value *> D = phiDenormal(V))
    return *D;
  if (RunDenormalFlags && SPMode == SlowPathMode::Collect)
    if (auto It = JoinOf.find(V);
        It != JoinOf.end() && FlagRuns.contains(It->second)) {
      if (!FlagsInRun.insert(It->second).second)
        return nullptr;
      return It->second->Bad;
    }
  return SF.isDenormal(VB);
}

/// A test, in the slow path, of the hardware result being right after all
/// (nullptr: none): the slow computation goes behind it.
using RightFn = function_ref<Value *(SoftFloat &, IRBuilderBase &)>;

template <typename CondFn, typename SlowFn>
static void lowerWithSlowPath(Instruction &I, CondFn BuildCond,
                              SlowFn BuildSlow, RightFn Right = nullptr) {
  SmallVector<Use *, 4> Uses;
  for (Use &U : I.uses())
    Uses.push_back(&U);
  Instruction *Next = I.getNextNode();
  IRBuilder<> B(Next);
  SoftFloat SF(B);
  if (SPMode == SlowPathMode::Exact) {
    Value *Slow = BuildSlow(SF, B);
    I.replaceAllUsesWith(Slow); // (value handles follow)
    I.eraseFromParent();
    return;
  }
  if (TaintSpanExactBlocks && Taint && TaintExactOps.contains(&I)) {
    // (an exact copy of -agx-ieee-taint-spans, which runs with the taint
    // set: the slow path in a block of its own under the taint, so that the
    // scheduler does not interleave the copy's software operations, and no
    // hardware result, which a fast copy's equal one would be hoisted with)
    Instruction *ThenTerm = SplitBlockAndInsertIfThen(
        B.CreateLoad(B.getInt1Ty(), Taint), Next->getIterator(), false);
    BasicBlock *Then = ThenTerm->getParent();
    BasicBlock *Head = Then->getSinglePredecessor();
    B.SetInsertPoint(ThenTerm);
    SlowPathMode Old = SPMode;
    SPMode = SlowPathMode::Exact;
    Value *Slow = BuildSlow(SF, B);
    SPMode = Old;
    B.SetInsertPoint(Next->getParent(), Next->getParent()->begin());
    PHINode *Phi = B.CreatePHI(I.getType(), 2);
    Phi->addIncoming(PoisonValue::get(I.getType()), Head);
    Phi->addIncoming(Slow, ThenTerm->getParent());
    for (Use *U : Uses)
      U->set(Phi);
    if (I.use_empty())
      I.eraseFromParent();
    return;
  }
  Value *Cond = BuildCond(SF, B);
  if (SPMode == SlowPathMode::Collect) {
    SPInvalid.push_back(Cond);
    return;
  }
  Instruction *ThenTerm = SplitBlockAndInsertIfThen(
      Cond, Next->getIterator(), false,
      MDBuilder(I.getContext()).createUnlikelyBranchWeights());
  BasicBlock *Then = ThenTerm->getParent();
  BasicBlock *Head = Then->getSinglePredecessor();
  Value *Slow;
  if (Right) {
    // Then: if (!Right) { Slow }; the hardware result otherwise
    B.SetInsertPoint(ThenTerm);
    Value *OK = Right(SF, B);
    Instruction *SlowTerm =
        SplitBlockAndInsertIfThen(B.CreateNot(OK), ThenTerm->getIterator(), false);
    B.SetInsertPoint(SlowTerm);
    Value *S = BuildSlow(SF, B);
    B.SetInsertPoint(ThenTerm);
    PHINode *P = B.CreatePHI(I.getType(), 2);
    P->addIncoming(&I, Then);
    P->addIncoming(S, SlowTerm->getParent());
    Slow = P;
    Then = ThenTerm->getParent();
  } else {
    B.SetInsertPoint(ThenTerm);
    Slow = BuildSlow(SF, B);
    Then = ThenTerm->getParent();
  }
  B.SetInsertPoint(Next->getParent(), Next->getParent()->begin());
  PHINode *Phi = B.CreatePHI(I.getType(), 2);
  Phi->addIncoming(&I, Head);
  Phi->addIncoming(Slow, Then);
  for (Use *U : Uses)
    U->set(Phi);
  if (isF32(Phi))
    SlowJoinBad[Phi] = true;
}

static cl::opt<bool> AddZerosHardware(
    "agx-ieee-add-zeros-hardware", cl::init(true), cl::Hidden,
    cl::desc("IEEE additions: the slow path tests for two zero operands "
             "first (a sum of zeros, ReLU's or padding's, the hardware gets "
             "right) and skips the software addition for them"));

/// Replace I by the result of BuildFast, or of BuildSlow (in a conditional
/// block) where BuildFast says that its result is not valid.
template <typename BuilderT = IRBuilder<>, typename FastFn, typename SlowFn>
static void replaceWithSlowPath(Instruction &I, FastFn BuildFast,
                                SlowFn BuildSlow) {
  Instruction *Next = I.getNextNode();
  BuilderT B(Next);
  SoftFloat SF(B);
  if (SPMode == SlowPathMode::Exact) {
    Value *Slow = BuildSlow(SF, B);
    Slow->takeName(&I);
    I.replaceAllUsesWith(Slow);
    I.eraseFromParent();
    return;
  }
  auto [Fast, Valid] = BuildFast(SF, B);
  if (SPMode == SlowPathMode::Collect) {
    SPInvalid.push_back(B.CreateNot(Valid));
    Fast->takeName(&I);
    I.replaceAllUsesWith(Fast);
    I.eraseFromParent();
    return;
  }
  Instruction *ThenTerm =
      SplitBlockAndInsertIfThen(B.CreateNot(Valid), Next->getIterator(), false,
                                MDBuilder(I.getContext()).createUnlikelyBranchWeights());
  B.SetInsertPoint(ThenTerm);
  Value *Slow = BuildSlow(SF, B);
  BasicBlock *Then = ThenTerm->getParent();
  BasicBlock *Head = Then->getSinglePredecessor();
  B.SetInsertPoint(Next->getParent(), Next->getParent()->begin());
  PHINode *Phi = B.CreatePHI(I.getType(), 2);
  Phi->addIncoming(Fast, Head);
  Phi->addIncoming(Slow, Then);
  Phi->takeName(&I);
  I.replaceAllUsesWith(Phi);
  I.eraseFromParent();
}

/// Replace I by the value computed by Build right after it.
template <typename BuildFn> static void replace(Instruction &I, BuildFn Build) {
  IRBuilder<> B(I.getNextNode());
  SoftFloat SF(B);
  Value *R = Build(SF, B);
  R->takeName(&I);
  I.replaceAllUsesWith(R);
  I.eraseFromParent();
}

static cl::opt<bool> OneLog2Expansion(
    "agx-ieee-one-log2", cl::init(true), cl::Hidden,
    cl::desc("IEEE log2 / rcp / rsqrt: one evaluation of the operand scaled by "
             "2^64 where it is denormal (not of both and a select)"));

static cl::opt<bool> Exp2Absorbed(
    "agx-ieee-exp2-absorbed", cl::init(true), cl::Hidden,
    cl::desc("IEEE exp2 whose users all add a constant of magnitude >= "
             "2^-100: +0 below the normal range, no slow path"));

static cl::opt<bool> MinMaxResultTest(
    "agx-ieee-minmax-result-test", cl::Hidden, cl::init(true),
    cl::desc("In a keep-denormals run, check a hardware min / max of two "
             "non-constant operands by its result's magnitude"));

static cl::opt<bool> Exp2FastScale(
    "agx-ieee-exp2-fast-scale", cl::init(true), cl::Hidden,
    cl::desc("IEEE exp2: the exponent add where the result is normal, the "
             "integer scaling behind an unlikely branch for denormal results"));

static cl::opt<bool> Exp2UnderflowZero(
    "agx-ieee-exp2-underflow-zero", cl::init(true), cl::Hidden,
    cl::desc("IEEE exp2 with a denormal-range result: +0 for n <= -151 (a "
             "masked softmax's or attention's exponent of a huge negative "
             "value) before the integer scaling, which is only for the "
             "denormal results"));

static cl::opt<bool> Exp2Approx(
    "agx-ieee-exp2-approx", cl::init(true), cl::Hidden,
    cl::desc("IEEE afn exp2 (fast mode's ex2.approx): the hardware's 2^x, "
             "which reads x in fixed point with 23 fraction bits, and one fma "
             "for a negative x's bias, where the result is normal; the "
             "integer scaling only for x <= -126"));

static cl::opt<bool> Exp2RunRange(
    "agx-ieee-exp2-run-range", cl::init(false), cl::Hidden,
    cl::desc("IEEE exp2 in a run checked together: the run's exact path for "
             "x outside [-126, 128) or NaN, so no clamp of x and no select of "
             "the hardware's result for infinities and NaN"));

static cl::opt<bool> AddExactTests(
    "agx-ieee-add-exact-tests", cl::init(true), cl::Hidden,
    cl::desc("IEEE additions: x - x and x + x of a never denormal x keep "
             "the hardware's; x + x tests x for a denormal; operands never "
             "denormal test a zero sum with x != -y (no false alarms for "
             "zeros and tiny normal operands)"));

static cl::opt<bool> AddSmallOr(
    "agx-ieee-add-small-or", cl::init(true), cl::Hidden,
    cl::desc("IEEE additions: the test of both operands small as "
             "1 - ((x | y) << 1) >u 2^32 - 2^29 + 1 (both below 2^-95, not both "
             "zero), so sums of zeros (a SIMD-group reduction's idle lanes, "
             "padding) stay on the fast path instead of a far jump to the "
             "slow path's zero test"));

static cl::opt<bool> AddZeroSelect(
    "agx-ieee-add-zero-select", cl::init(true), cl::Hidden,
    cl::desc("IEEE x + 0: x with -0 made +0 (a select), not the hardware "
             "addition and its check"));

static cl::opt<bool> AddScaledSlow(
    "agx-ieee-add-scaled-slow", cl::init(true), cl::Hidden,
    cl::desc("IEEE additions: the slow path scales two operands below 2^-62 "
             "by 2^64 (exactly, denormals through an integer conversion), "
             "adds them in hardware and scales the sum back (a denormal one "
             "through an integer conversion), not the software addition; "
             "other operands take the hardware's sum"));

/// x + y (x - y) to nearest with denormals: the hardware's sum unless both
/// operands are below 2^-62; for those x 2^64 + y 2^64 (all multiples of
/// 2^-85, normal or zero), whose sum is exact where x + y is below 2^-62 (a
/// multiple of 2^-85 below 2^-62 has at most 23 significant bits) and else
/// rounded once to a normal value, then times 2^-64: exact, a denormal one
/// as the integer |s| 2^85.
static Value *scaledAdd(SoftFloat &SF, IRBuilderBase &B, Instruction &I,
                        Value *X, Value *Y, bool Sub) {
  // (the hardware's sum: I itself, or a new one where I is replaced)
  Value *HW = SPMode != SlowPathMode::Exact ? &I
              : Sub                         ? B.CreateFSub(X, Y)
                                            : B.CreateFAdd(X, Y);
  Value *Lim = SF.fconst(0x1p-62f);
  auto Small = [&](Value *V) {
    return B.CreateFCmpOLT(B.CreateUnaryIntrinsic(Intrinsic::fabs, V), Lim);
  };
  Value *SX = SF.scaleUp64(X), *SY = SF.scaleUp64(Y);
  Value *S = Sub ? B.CreateFSub(SX, SY) : B.CreateFAdd(SX, SY);
  Value *SB = SF.bits(S);
  Value *AbsS = B.CreateUnaryIntrinsic(Intrinsic::fabs, S);
  Value *Den = B.CreateOr(
      B.CreateAnd(SB, SF.c32(0x80000000)),
      B.CreateFPToUI(B.CreateFMul(AbsS, SF.fconst(0x1p85f)), B.getInt32Ty()));
  Value *R = B.CreateSelect(B.CreateFCmpOLT(AbsS, Lim), SF.flt(Den),
                            B.CreateFMul(S, SF.fconst(0x1p-64f)));
  return B.CreateSelect(B.CreateAnd(Small(X), Small(Y)), R, HW);
}

static cl::opt<bool> MulScaledSlow(
    "agx-ieee-mul-scaled-slow", cl::init(true), cl::Hidden,
    cl::desc("IEEE multiplications: the slow path multiplies the operands' "
             "significands in [1, 2) in hardware (a denormal's through its "
             "fraction's exact conversion), with the product's rounding "
             "error from an fma, and scales the product by the exponents' "
             "sum (a denormal result as the integer rounded to nearest even, "
             "a tie settled by the error), not the software multiplication"));

/// x * y to nearest with denormals, for every x and y: |x| = mx 2^ex and |y| =
/// my 2^ey with mx, my in [1, 2), p = mx my rounded (in [1, 4]) and its error
/// l = mx my - p (an fma, exact). A normal result is p 2^(ex + ey) (two exact
/// scalings); a denormal one the integer p 2^(ex + ey + 149) rounded to
/// nearest even (to its neighbour on l's side where p 2^.. is a tie and l is
/// not zero: the half-integers are binary32 values there, so p is on the
/// exact product's side of each), times 2^-149.
static Value *scaledMul(SoftFloat &SF, IRBuilderBase &B, Value *X, Value *Y) {
  Type *F32 = B.getFloatTy();
  Value *XB = SF.bits(X), *YB = SF.bits(Y);
  auto Norm = [&](Value *Bits, Value *&E) -> Value * {
    Value *Den = SF.isDenormal(Bits);
    Value *F = SF.bits(B.CreateUIToFP(B.CreateAnd(Bits, SF.c32(0x7fffff)), F32));
    Value *NB = B.CreateSelect(Den, F, Bits);
    Value *Biased = B.CreateLShr(B.CreateShl(NB, 1), 24);
    E = B.CreateSub(Biased, B.CreateSelect(Den, SF.c32(127 + 149), SF.c32(127)));
    return SF.flt(B.CreateOr(B.CreateAnd(NB, SF.c32(0x7fffff)), SF.c32(0x3f800000)));
  };
  auto Clamp = [&](Value *V, int Lo, int Hi) {
    V = B.CreateBinaryIntrinsic(Intrinsic::smin, V, SF.c32(Hi));
    return B.CreateBinaryIntrinsic(Intrinsic::smax, V, SF.c32(Lo));
  };
  auto Pow2 = [&](Value *E) { // 2^e for -126 <= e <= 127
    return SF.flt(B.CreateShl(B.CreateAdd(E, SF.c32(127)), 23));
  };
  Value *EX, *EY;
  Value *MX = Norm(XB, EX), *MY = Norm(YB, EY);
  Value *P = B.CreateFMul(MX, MY);
  Value *L = SF.fma(MX, MY, B.CreateFNeg(P));
  Value *E = B.CreateAdd(EX, EY);
  Value *E1 = Clamp(E, -126, 127);
  Value *N = B.CreateFMul(B.CreateFMul(P, Pow2(E1)),
                          Pow2(Clamp(B.CreateSub(E, E1), -126, 127)));
  Value *V = B.CreateFMul(P, Pow2(Clamp(B.CreateAdd(E, SF.c32(149)), -3, 24)));
  Value *R = B.CreateUnaryIntrinsic(Intrinsic::roundeven, V);
  Value *D = B.CreateFSub(V, R);
  Value *Up = B.CreateAnd(B.CreateFCmpOEQ(D, SF.fconst(0.5f)),
                          B.CreateFCmpOGT(L, SF.fconst(0.0f)));
  Value *Down = B.CreateAnd(B.CreateFCmpOEQ(D, SF.fconst(-0.5f)),
                            B.CreateFCmpOLT(L, SF.fconst(0.0f)));
  Value *RI = B.CreateSub(
      B.CreateAdd(B.CreateFPToUI(R, B.getInt32Ty()), B.CreateZExt(Up, B.getInt32Ty())),
      B.CreateZExt(Down, B.getInt32Ty()));
  Value *Sign = B.CreateAnd(B.CreateXor(XB, YB), SF.c32(0x80000000));
  Value *Normal = B.CreateFCmpOGE(N, SF.fconst(0x1p-126f));
  Value *Mag = B.CreateSelect(Normal, SF.bits(N), RI);
  Value *Zero = B.CreateOr(SF.isZero(XB), SF.isZero(YB));
  Value *Res = SF.flt(B.CreateOr(Sign, B.CreateSelect(Zero, SF.c32(0), Mag)));
  Value *Special = B.CreateFMul(SF.nonzeroNormal(X), SF.nonzeroNormal(Y));
  return B.CreateSelect(B.CreateOr(SF.isInfOrNaN(XB), SF.isInfOrNaN(YB)),
                        Special, Res);
}

static bool lowerIEEE(Instruction &I) {
  Intrinsic::ID ID = getIntrinsicID(I);
  bool Approx = isa<FPMathOperator>(I) &&
                (I.hasApproxFunc() || I.hasAllowReciprocal());

  switch (I.getOpcode()) {
  case Instruction::FAdd:
  case Instruction::FSub: {
    if (!isF32(&I))
      return false;
    Value *X = I.getOperand(0), *Y = I.getOperand(1);
    bool Sub = I.getOpcode() == Instruction::FSub;
    // (never with an operand of at least 2^-101: a constant one, say)
    auto Large = [](Value *V) {
      auto *C = dyn_cast<ConstantFP>(V);
      return C && !(abs(C->getValueAPF()) < APFloat(0x1p-101f));
    };
    if (Large(X) || Large(Y))
      return false;
    // x + 0 (and x - -0, as the front end's first term of a sum): x, but
    // +0 for x = -0, without the hardware's flush of a denormal x.
    if (AddZeroSelect) {
      auto *CY = dyn_cast<ConstantFP>(Y);
      auto *CX = dyn_cast<ConstantFP>(X);
      Value *V = nullptr;
      if (CY && CY->isZero() && CY->isNegative() == Sub)
        V = X;
      else if (!Sub && CX && CX->isZero() && !CX->isNegative())
        V = Y;
      if (V) {
        replace(I, [&](SoftFloat &SF, IRBuilderBase &B) {
          Value *NegZero = B.CreateICmpEQ(SF.bits(V), SF.c32(0x80000000));
          return B.CreateSelect(NegZero, SF.fconst(0.0f), V);
        });
        return true;
      }
    }
    // x - x: +0 (or NaN) in both, a denormal x flushed or not.
    if (AddExactTests && X == Y && Sub)
      return false;
    // x + x: 2x, exact; wrong only for a denormal x.
    if (AddExactTests && X == Y && operandNotDenormal(I, 0))
      return false;
    // The hardware result is right unless both operands are below 2^-101:
    // otherwise the result is above 2^-102, so a denormal operand is below
    // half an ulp of it, and a cancellation of normal operands cannot reach
    // the denormal range.
    lowerWithSlowPath(
        I,
        [&](SoftFloat &SF, IRBuilderBase &B) {
          // (a sum of multiples of 2^-126 while no tested load was tiny:
          // never denormal, nor are its operands)
          if (Value *T = granSafe(I, B)) {
            if (Value *P = chainPrev())
              return B.CreateSelect(T, B.getTrue(), P);
            return T;
          }
          // (x + x: only a denormal x)
          if (AddExactTests && X == Y) {
            Value *T = SF.isDenormal(SF.bits(X));
            if (Value *P = chainPrev())
              return B.CreateSelect(T, B.getTrue(), P);
            return T;
          }
          Value *Limit = SF.fconst(0x1p-101f);
          auto Small = [&](Value *V) {
            return B.CreateFCmpOLT(
                B.CreateUnaryIntrinsic(Intrinsic::fabs, V), Limit);
          };
          // (a loop-invariant operand: its limit, selected before the loop,
          // and one comparison of the other operand in the loop)
          if (auto It = InvariantAddOperand.find(&I);
              It != InvariantAddOperand.end()) {
            Value *Inv = I.getOperand(It->second.first);
            Value *Var = I.getOperand(1 - It->second.first);
            Value *&Lim = AddLimitOf[{Inv, It->second.second}];
            if (!Lim) {
              IRBuilder<> PB(It->second.second);
              Lim = PB.CreateSelect(
                  PB.CreateFCmpOLT(PB.CreateUnaryIntrinsic(Intrinsic::fabs, Inv),
                                   Limit),
                  Limit, ConstantFP::get(Limit->getType(), 0.0));
            }
            Value *T = B.CreateFCmpOLT(
                B.CreateUnaryIntrinsic(Intrinsic::fabs, Var), Lim);
            if (Value *P = chainPrev())
              return B.CreateSelect(T, B.getTrue(), P);
            return T;
          }
          // (operands never denormal: the hardware's sum is the exact one
          // unless the exact one is denormal, which the hardware flushes to
          // zero; a zero sum is right where x = -y, the zeros included)
          if (AddExactTests && operandNotDenormal(I, 0) &&
              operandNotDenormal(I, 1)) {
            Value *Zero = B.CreateFCmpOEQ(&I, ConstantFP::get(I.getType(), 0.0));
            Value *Ne = B.CreateFCmpUNE(X, Sub ? Y : B.CreateFNeg(Y));
            if (Value *P = chainPrev())
              return B.CreateSelect(Zero, B.CreateSelect(Ne, B.getTrue(), P), P);
            return B.CreateAnd(Zero, Ne);
          }
          if (AddSmallOr) {
            // (2^-95 > 2^-101: more false alarms only for two operands
            // below 2^-95. k = 1 - ((x | y) << 1), one isub of a shifted
            // operand: two zeros' is 1, and v = (x | y) << 1 in [2, 2^29)
            // gives 2^32 + 1 - v, above 2^32 - 2^29 + 1)
            Value *T = B.CreateICmpUGT(
                B.CreateSub(SF.c32(1),
                            B.CreateShl(B.CreateOr(SF.bits(X), SF.bits(Y)), 1)),
                SF.c32(0xE0000001));
            if (Value *P = chainPrev())
              return B.CreateSelect(T, B.getTrue(), P);
            return T;
          }
          if (Value *P = chainPrev())
            return B.CreateSelect(Small(X),
                                  B.CreateSelect(Small(Y), B.getTrue(), P), P);
          return B.CreateAnd(Small(X), Small(Y));
        },
        [&](SoftFloat &SF, IRBuilderBase &B) {
          if (AddScaledSlow)
            return scaledAdd(SF, B, I, X, Y, Sub);
          Term TX = SF.unpack(SF.bits(X), false);
          Term TY = SF.unpack(SF.bits(Y), false);
          if (Sub)
            TY.Sign = B.CreateNot(TY.Sign);
          return SF.flt(SF.convert(SF.add(TX, TY)));
        },
        AddZerosHardware && !AddScaledSlow
            ? RightFn([&](SoftFloat &SF, IRBuilderBase &B) -> Value * {
                // (both operands +-0: (x | y) << 1 == 0)
                return B.CreateICmpEQ(
                    B.CreateShl(B.CreateOr(SF.bits(X), SF.bits(Y)), 1),
                    SF.c32(0));
              })
            : RightFn());
    return true;
  }
  case Instruction::FMul: {
    if (!isF32(&I))
      return false;
    Value *X = I.getOperand(0), *Y = I.getOperand(1);
    lowerWithSlowPath(
        I,
        [&](SoftFloat &SF, IRBuilderBase &B) {
          // (a loop-invariant factor y: y's zero test in the limit, selected
          // before the loop; a NaN product with y = 0 then takes the exact
          // path, which gives the same NaN)
          if (auto It = InvariantAddOperand.find(&I);
              It != InvariantAddOperand.end() && X != Y &&
              !groupFlag(I, 0) && !groupFlag(I, 1)) {
            unsigned K = It->second.first;
            Value *Inv = I.getOperand(K);
            Value *&Lim = MulLimitOf[{Inv, It->second.second}];
            if (!Lim) {
              IRBuilder<> PB(It->second.second);
              Value *Z =
                  operandNotDenormal(I, K)
                      ? PB.CreateFCmpOEQ(Inv, ConstantFP::get(Inv->getType(), 0.0))
                      : PB.CreateICmpEQ(
                            PB.CreateAnd(PB.CreateBitCast(Inv, PB.getInt32Ty()),
                                         PB.getInt32(0x7fffffff)),
                            PB.getInt32(0));
              Lim = PB.CreateSelect(Z, ConstantFP::get(Inv->getType(), -1.0),
                                    SF.fconst(0x1p-125f));
            }
            Value *TinyL = B.CreateFCmpULE(
                B.CreateUnaryIntrinsic(Intrinsic::fabs, &I), Lim);
            Value *ZV = zeroTest(I, 1 - K, SF, B);
            if (Value *P = chainPrev())
              return chainTiny(B, TinyL, ZV, ZV, P);
            return B.CreateAnd(TinyL, B.CreateNot(ZV));
          }
          // (the middle of a geometric run: tested by its neighbours)
          if (geometricMiddle(&I)) {
            if (Value *P = chainPrev())
              return P;
            return (Value *)B.getFalse();
          }
          // (a multiple of 2^-126 while no tested load was tiny, as are
          // its operands: the taint stands for all the tests)
          if (Value *T = granSafe(I, B)) {
            if (Value *P = chainPrev())
              return B.CreateSelect(T, B.getTrue(), P);
            return T;
          }
          // A product at most 2^-125 (or NaN) of nonzero operands.
          Value *Tiny = B.CreateFCmpULE(
              B.CreateUnaryIntrinsic(Intrinsic::fabs, &I),
              SF.fconst(0x1p-125f));
          Value *ZX, *ZY;
          factorTests(I, SF, B, ZX, ZY, nullptr);
          // (one test of no instruction of its own: p's zero test for the
          // later products of the run)
          if (RunProductZeros && SPMode == SlowPathMode::Collect &&
              RunMembers && RunMembers->contains(&I)) {
            auto IsFalse = [](Value *V) {
              auto *C = dyn_cast<Constant>(V);
              return C && C->isNullValue();
            };
            if (ZX == ZY || IsFalse(ZY))
              RunZeroOf[&I] = ZX;
            else if (IsFalse(ZX))
              RunZeroOf[&I] = ZY;
          }
          // (a tested group's value: its zero test is a comparison, which
          // says zero for a denormal one, so the group's flag decides)
          Value *Den = nullptr;
          for (unsigned K : {0u, 1u})
            if (Value *F = groupFlag(I, K))
              if (Value *D = useGroupFlag(F); D && D != Den)
                Den = Den ? B.CreateOr(Den, D) : D;
          if (ZeroLimits) {
            auto *TI = cast<Instruction>(Tiny);
            Value *Abs = TI->getOperand(0);
            TI->eraseFromParent();
            Tiny = B.CreateFCmpULE(Abs, zeroLimit(B, SF, ZX, ZY));
            if (Value *P = chainPrev()) {
              Value *C = B.CreateSelect(Tiny, B.getTrue(), P);
              return Den ? B.CreateSelect(Den, B.getTrue(), C) : C;
            }
            return Den ? B.CreateOr(Den, Tiny) : Tiny;
          }
          if (Value *P = chainPrev()) {
            Value *C = chainTiny(B, Tiny, ZX, ZY, P);
            return Den ? B.CreateSelect(Den, B.getTrue(), C) : C;
          }
          Value *C = B.CreateAnd(Tiny, B.CreateNot(ZX == ZY ? ZX : B.CreateOr(ZX, ZY)));
          return Den ? B.CreateOr(Den, C) : C;
        },
        [&](SoftFloat &SF, IRBuilderBase &B) {
          if (MulScaledSlow)
            return scaledMul(SF, B, X, Y);
          Value *XB = SF.bits(X), *YB = SF.bits(Y);
          Value *Exact = SF.flt(SF.convert(
              SF.mul(SF.unpack(XB, false), SF.unpack(YB, false))));
          Value *Special = B.CreateFMul(SF.nonzeroNormal(X), SF.nonzeroNormal(Y));
          return B.CreateSelect(B.CreateOr(SF.isInfOrNaN(XB), SF.isInfOrNaN(YB)),
                                Special, Exact);
        });
    return true;
  }
  case Instruction::FDiv: {
    if (!isF32(&I) || Approx)
      return false;
    Value *X = I.getOperand(0), *Y = I.getOperand(1);
    // Round to nearest: the fast path is the target's own division (without
    // the features: correctly rounded, denormal operands and results flushed;
    // AGXUsage.rst "Strict floating point"), which is the IEEE result exactly
    // when both operands and the result are normal: a quotient below 2^-126
    // comes back as zero there (invalid: the slow path), and one that rounds
    // to 2^-126 is 2^-126 in both. 19 instructions against fastDiv's ~55.
    replaceWithSlowPath(
        I, [&](SoftFloat &SF, IRBuilderBase &B) { return SF.hwDiv(X, Y); },
        [&](SoftFloat &SF, IRBuilderBase &) { return SF.div(X, Y); });
    return true;
  }
  case Instruction::FCmp: {
    if (!isF32(I.getOperand(0)))
      return false;
    auto *Cmp = cast<FCmpInst>(&I);
    Value *X = Cmp->getOperand(0), *Y = Cmp->getOperand(1);
    CmpInst::Predicate P = Cmp->getPredicate();
    // (the hardware orders zeros and normal numbers)
    if (operandNotDenormal(I, 0) && operandNotDenormal(I, 1))
      return false;
    SmallVector<Use *, 4> Uses;
    for (Use &U : I.uses())
      Uses.push_back(&U);
    IRBuilder<> B(I.getNextNode());
    SoftFloat SF(B);
    Value *R = SF.compare(P, X, Y, &I);
    if (R == &I)
      return false;
    for (Use *U : Uses)
      U->set(R);
    return true;
  }
  default:
    break;
  }

  if (!isF32(&I))
    return false;
  auto *II = dyn_cast<IntrinsicInst>(&I);
  switch (ID) {
  case Intrinsic::fma:
  case Intrinsic::fmuladd: {
    Value *X = II->getArgOperand(0), *Y = II->getArgOperand(1),
          *Z = II->getArgOperand(2);
    lowerWithSlowPath(
        I,
        [&](SoftFloat &SF, IRBuilderBase &B) {
          Value *XB = SF.bits(X), *YB = SF.bits(Y), *ZB = SF.bits(Z);
          Value *ZX, *ZY, *Den;
          bool Shared = factorTests(I, SF, B, ZX, ZY, &Den);
          unsigned K = 0;
          for (Value *VB : {XB, YB, ZB}) {
            // (the factors' tests are Den already where they are shared)
            if (operandNotDenormal(I, K++) || (Shared && K <= 2))
              continue;
            Value *F = groupFlag(I, K - 1);
            Value *D = F ? useGroupFlag(F)
                         : operandDenormal(I.getOperand(K - 1), VB, SF);
            if (!D)
              continue;
            Den = Den ? B.CreateOr(Den, D) : D;
          }
          if (!Den)
            Den = B.getFalse();
          // (multiples of 2^-126 while no tested load was tiny: the
          // thread's taint flag stands for the result test, and for the
          // operands' tests too, nonzero operands being at least 2^-126)
          if (Value *T = granSafe(I, B)) {
            Den = GranSafeOperands || isa<Constant>(Den) ? T : B.CreateOr(Den, T);
            if (Value *P = chainPrev())
              return B.CreateSelect(Den, B.getTrue(), P);
            return Den;
          }
          // (an addend of at least 2^-126 in the run and a product of its
          // sign, zero included: |x y + z| >= |z|, never below the normal
          // range)
          SmallPtrSet<const Value *, 8> VX, VY;
          if (Exp2RunNormal && Exp2RunFixed.contains(Z) &&
              knownNotDenormal(Z, I.getParent()) &&
              knownNonNegative(X, VX) && knownNonNegative(Y, VY)) {
            if (Value *P = chainPrev())
              return B.CreateSelect(Den, B.getTrue(), P);
            return Den;
          }
          if (ZeroLimits) {
            Value *Tiny = B.CreateFCmpULE(
                B.CreateUnaryIntrinsic(Intrinsic::fabs, &I),
                zeroLimit(B, SF, ZX, ZY));
            if (Value *P = chainPrev())
              return B.CreateSelect(Den, B.getTrue(),
                                    B.CreateSelect(Tiny, B.getTrue(), P));
            return B.CreateOr(Den, Tiny);
          }
          Value *Tiny = B.CreateFCmpULE(
              B.CreateUnaryIntrinsic(Intrinsic::fabs, &I), SF.fconst(0x1p-125f));
          if (Value *P = chainPrev())
            return B.CreateSelect(Den, B.getTrue(),
                                  chainTiny(B, Tiny, ZX, ZY, P));
          Tiny = B.CreateAnd(Tiny, B.CreateNot(ZX == ZY ? ZX : B.CreateOr(ZX, ZY)));
          return B.CreateOr(Den, Tiny);
        },
        [&](SoftFloat &SF, IRBuilderBase &B) {
          Value *XB = SF.bits(X), *YB = SF.bits(Y), *ZB = SF.bits(Z);
          Term P = SF.mul(SF.unpack(XB, false), SF.unpack(YB, false));
          Value *Exact = SF.flt(SF.convert(SF.add(P, SF.unpack(ZB, false))));
          Value *Special = B.CreateIntrinsic(
              Intrinsic::fma, {B.getFloatTy()},
              {SF.nonzeroNormal(X), SF.nonzeroNormal(Y), SF.nonzeroNormal(Z)});
          Value *AnySpecial = B.CreateOr(
              SF.isInfOrNaN(XB), B.CreateOr(SF.isInfOrNaN(YB), SF.isInfOrNaN(ZB)));
          return B.CreateSelect(AnySpecial, Special, Exact);
        });
    return true;
  }
  case Intrinsic::sqrt: {
    if (Approx)
      return false;
    Value *X = II->getArgOperand(0);
    // Round to nearest: the target's own square root (correctly rounded for
    // every positive normal operand, whose root is normal) as the fast path.
    replaceWithSlowPath(
        I, [&](SoftFloat &SF, IRBuilderBase &) { return SF.hwSqrt(X); },
        [&](SoftFloat &SF, IRBuilderBase &) { return SF.sqrt(X); });
    return true;
  }
  case Intrinsic::minnum:
  case Intrinsic::maxnum:
  case Intrinsic::minimumnum:
  case Intrinsic::maximumnum:
  case Intrinsic::minimum:
  case Intrinsic::maximum: {
    Value *X = II->getArgOperand(0), *Y = II->getArgOperand(1);
    bool Min = ID == Intrinsic::minnum || ID == Intrinsic::minimumnum ||
               ID == Intrinsic::minimum;
    bool Propagate = ID == Intrinsic::minimum || ID == Intrinsic::maximum;
    if (SPMode != SlowPathMode::Normal) {
      // In a run: the hardware's (which orders zeros, normal numbers and
      // NaNs) unless both operands are below 2^-126 or a NaN, where its
      // compare sees two zeros (the run's exact path). Its result keeps a
      // denormal operand: not a member's never-denormal value.
      replaceWithSlowPath(
          I,
          [&](SoftFloat &SF, IRBuilderBase &B) {
            Value *R = B.CreateBinaryIntrinsic(ID, X, Y, &I);
            Value *T = SF.fconst(0x1p-126f);
            Value *Bad;
            if (MinMaxResultTest && !isa<Constant>(X) && !isa<Constant>(Y)) {
              // |R| >= 2^-126 means an operand was a normal number, so the
              // hardware's order was right, and R is that operand. (A
              // constant operand folds its own test instead, so that
              // max(x, 0) is not sent to the exact path for every x <= 0.)
              Value *TR = B.CreateFCmpOGE(B.CreateUnaryIntrinsic(Intrinsic::fabs, R), T);
              if (Value *P = chainPrev())
                Bad = B.CreateSelect(TR, P, B.getTrue());
              else
                Bad = B.CreateNot(TR);
              return std::pair<Value *, Value *>(R, B.CreateNot(Bad));
            }
            Value *TX = B.CreateFCmpOGE(B.CreateUnaryIntrinsic(Intrinsic::fabs, X), T);
            Value *TY = B.CreateFCmpOGE(B.CreateUnaryIntrinsic(Intrinsic::fabs, Y), T);
            // (both below 2^-126 or NaN; as selects falling back to the
            // run's condition so far where it chains)
            if (Value *P = chainPrev())
              Bad = B.CreateSelect(TX, P, B.CreateSelect(TY, P, B.getTrue()));
            else
              Bad = B.CreateNot(B.CreateOr(TX, TY));
            return std::pair<Value *, Value *>(R, B.CreateNot(Bad));
          },
          [&](SoftFloat &SF, IRBuilderBase &) {
            return SF.minMax(X, Y, Min, Propagate);
          });
      return true;
    }
    replace(I, [&](SoftFloat &SF, IRBuilderBase &) {
      return SF.minMax(X, Y, Min, Propagate);
    });
    return true;
  }
  case Intrinsic::floor:
  case Intrinsic::ceil:
  case Intrinsic::trunc:
  case Intrinsic::rint:
  case Intrinsic::nearbyint:
  case Intrinsic::roundeven:
  case Intrinsic::round: {
    // Denormals round to zero, except away from zero for floor and ceil.
    Value *X = II->getArgOperand(0);
    if (operandNotDenormal(I, 0))
      return false;
    SmallVector<Use *, 4> Uses;
    for (Use &U : I.uses())
      Uses.push_back(&U);
    IRBuilder<> B(I.getNextNode());
    SoftFloat SF(B);
    Value *XB = SF.bits(X);
    Value *Sign = B.CreateAnd(XB, SF.c32(0x80000000));
    Value *Fix = Sign;
    if (ID == Intrinsic::floor)
      Fix = B.CreateSelect(SF.signBit(XB), SF.c32(0xbf800000), SF.c32(0));
    if (ID == Intrinsic::ceil)
      Fix = B.CreateSelect(SF.signBit(XB), SF.c32(0x80000000), SF.c32(0x3f800000));
    Value *R = B.CreateSelect(SF.isDenormal(XB), SF.flt(Fix), &I);
    for (Use *U : Uses)
      U->set(R);
    return true;
  }
  case Intrinsic::agx_rcp:
  case Intrinsic::agx_rsqrt:
  case Intrinsic::log2:
  case Intrinsic::agx_log2: {
    // Denormal operands are scaled by 2^64 first.
    Value *X = II->getArgOperand(0);
    if (operandNotDenormal(I, 0)) {
      if (!(ID == Intrinsic::log2 || ID == Intrinsic::agx_log2))
        return false;
      replace(I, [&](SoftFloat &, IRBuilderBase &B) {
        return AGX::expandMath(B, Intrinsic::log2, {X});
      });
      return true;
    }
    SmallVector<Use *, 4> Uses;
    for (Use &U : I.uses())
      Uses.push_back(&U);
    IRBuilder<> B(I.getNextNode());
    SoftFloat SF(B);
    // (log2 of the strict mode: the precise expansion, within the rounding of the
    // exact result where the hardware's approximation may be off by one)
    bool Log2 = ID == Intrinsic::log2 || ID == Intrinsic::agx_log2;
    Value *Den = SF.isDenormal(SF.bits(X));
    Value *R;
    if (OneLog2Expansion) {
      // one evaluation, of the operand scaled where it is denormal
      Value *Op = B.CreateSelect(Den, SF.scaleUp64(X), X);
      Value *V = Log2 ? AGX::expandMath(B, Intrinsic::log2, {Op})
                      : B.CreateIntrinsic(ID, {B.getFloatTy()}, {Op});
      Value *Fixed;
      if (ID == Intrinsic::agx_rcp)
        Fixed = B.CreateFMul(V, SF.fconst(0x1p64f));
      else if (ID == Intrinsic::agx_rsqrt)
        Fixed = B.CreateFMul(V, SF.fconst(0x1p32f));
      else
        Fixed = B.CreateFSub(V, SF.fconst(64.0f));
      R = B.CreateSelect(Den, Fixed, V);
    } else {
    Value *Scaled = Log2 ? AGX::expandMath(B, Intrinsic::log2, {SF.scaleUp64(X)})
                         : B.CreateIntrinsic(ID, {B.getFloatTy()}, {SF.scaleUp64(X)});
    Value *Normal = Log2 ? AGX::expandMath(B, Intrinsic::log2, {X}) : static_cast<Value *>(&I);
    Value *Fixed;
    if (ID == Intrinsic::agx_rcp)
      Fixed = B.CreateFMul(Scaled, SF.fconst(0x1p64f));
    else if (ID == Intrinsic::agx_rsqrt)
      Fixed = B.CreateFMul(Scaled, SF.fconst(0x1p32f));
    else
      Fixed = B.CreateFSub(Scaled, SF.fconst(64.0f));
    R = B.CreateSelect(Den, Fixed, Normal);
    }
    for (Use *U : Uses)
      U->set(R);
    return true;
  }
  case Intrinsic::exp2:
  case Intrinsic::agx_exp2: {
    // 2^x = 2^f * 2^n with n = floor(x): the hardware computes 2^f in
    // [1, 2), and the scaling by 2^n is exact (rounded once for denormal
    // results), so integral x give exact powers of 2.
    Value *X = II->getArgOperand(0);
    SmallVector<Use *, 4> Uses;
    for (Use &U : I.uses())
      Uses.push_back(&U);
    IRBuilder<> B(I.getNextNode());
    SoftFloat SF(B);
    // (every user adds a constant of magnitude >= 2^-100, 1 + exp(-x) say: a
    // denormal result and +0 give the same sum, so +0 below the normal range)
    bool Absorbed =
        Exp2Absorbed && Exp2FastScale && !I.use_empty() &&
        all_of(I.users(), [](const User *U) {
          auto *A = dyn_cast<BinaryOperator>(U);
          const APFloat *C;
          return A && A->getOpcode() == Instruction::FAdd &&
                 (PatternMatch::match(A->getOperand(0),
                                      PatternMatch::m_APFloat(C)) ||
                  PatternMatch::match(A->getOperand(1),
                                      PatternMatch::m_APFloat(C))) &&
                 C->isFiniteNonZero() &&
                 abs(*C) >= APFloat(0x1p-100f);
        });
    if (Exp2Approx && Exp2FastScale && II->hasApproxFunc()) {
      // (x <= -126: the hardware's 2^x is denormal, flushed to +0, or for
      // x = -126 one unit low (a negative x's fixed point is a ones'
      // complement); NaN and infinities as the hardware gives them. Users
      // that absorb a denormal take the hardware's +0.)
      // A negative x that is a multiple of 2^-23 (every one below -1) reads
      // one unit low: 2^x (1 - ln2 2^-23) before the table's rounding. The
      // fma r + r (ln2 2^-23) for x < 0 takes the bias out (at most 1.53 ulp
      // from 2^x over [-126, 128), against 2.25 without it and 2.04 for
      // 2^f 2^n). (The select after the fma: a bias of 0 for x >= 0 would
      // make the hardware's +inf for x >= 128 inf * 0 + inf, a NaN.)
      Value *Fixed = B.CreateSelect(
          B.CreateFCmpOLT(X, SF.fconst(0.0f)),
          B.CreateIntrinsic(Intrinsic::fma, {B.getFloatTy()},
                            {&I, SF.fconst(0x1.62e43p-24f), &I}),
          &I);
      auto SetUses = [&](Value *V) {
        for (Use *U : Uses)
          U->set(V);
      };
      if (Absorbed) {
        SetUses(Fixed);
        return true;
      }
      // (x <= Hi to the exact path; with -agx-ieee-exp2-zero-window only
      // -150 <= x <= Hi, as |x + (Hi - 150) / 2| <= (Hi + 150) / 2, exact
      // there: below -150 2^x rounds to +0, the hardware's result and its
      // fix, so a softmax's -inf or -3e38 seeds stay on the fast path)
      auto DenTest = [&](float Hi, bool Window) -> Value * {
        if (!Window)
          return B.CreateFCmpOLE(X, SF.fconst(Hi));
        Value *C = B.CreateFAdd(X, SF.fconst(-(Hi - 150.0f) / 2));
        return B.CreateFCmpOLE(B.CreateUnaryIntrinsic(Intrinsic::fabs, C),
                               SF.fconst((Hi + 150.0f) / 2));
      };
      if (SPMode == SlowPathMode::Collect) {
        // (x <= -125 with -agx-ieee-exp2-run-normal: where the run's check
        // passes 2^x >= 2^-125, the hardware's result and its fix at least
        // 2^-126, nonzero: see fmaAddendDominates; the window's +0 is not,
        // so not for a result some fma adds)
        bool Addend = Exp2RunNormal && any_of(I.users(), [&](const User *U) {
          auto *F = dyn_cast<IntrinsicInst>(U);
          return F && (F->getIntrinsicID() == Intrinsic::fma ||
                       F->getIntrinsicID() == Intrinsic::fmuladd) &&
                 F->getArgOperand(2) == &I;
        });
        SPInvalid.push_back(DenTest(Exp2RunNormal ? -125.0f : -126.0f,
                                    Exp2ZeroWindow && !Addend));
        if (Exp2RunNormal && !(Exp2ZeroWindow && !Addend))
          Exp2RunFixed.insert(Fixed);
        SetUses(Fixed);
        return true;
      }
      Value *Den = DenTest(-126.0f, Exp2ZeroWindow);
      BasicBlock *Head = I.getParent();
      Instruction *Br = SplitBlockAndInsertIfThen(
          Den, &*B.GetInsertPoint(), false,
          MDBuilder(I.getContext()).createUnlikelyBranchWeights());
      IRBuilder<> TB(Br);
      SoftFloat TSF(TB);
      Value *XC =
          TB.CreateBinaryIntrinsic(Intrinsic::maxnum, X, TSF.fconst(-160.0f));
      Value *N = TB.CreateUnaryIntrinsic(Intrinsic::floor, XC);
      Value *P = TB.CreateIntrinsic(ID, {TB.getFloatTy()},
                                    {TB.CreateFSub(XC, N)});
      Term T = TSF.unpack(TSF.bits(P), false);
      T.E = TB.CreateAdd(T.E, TB.CreateFPToSI(N, TB.getInt32Ty()));
      Value *Slow = TSF.flt(TSF.convert(T));
      BasicBlock *Join = Br->getSuccessor(0);
      IRBuilder<> JB(Join, Join->getFirstInsertionPt());
      PHINode *Phi = JB.CreatePHI(JB.getFloatTy(), 2);
      Phi->addIncoming(Fixed, Head);
      Phi->addIncoming(Slow, Br->getParent());
      SetUses(Phi);
      return true;
    }
    if (Exp2RunRange && Exp2FastScale && !Absorbed &&
        SPMode == SlowPathMode::Collect) {
      // (in a run checked together: the exponent add for -126 <= x < 128,
      // where 2^x is normal and finite; any other x, NaN and infinities
      // included, takes the run's exact path, so x needs no clamp and the
      // hardware's 2^x for the specials no select)
      Value *N = B.CreateUnaryIntrinsic(Intrinsic::floor, X);
      Value *P = B.CreateIntrinsic(ID, {B.getFloatTy()}, {B.CreateFSub(X, N)});
      Value *NI = B.CreateFPToSI(N, B.getInt32Ty());
      Value *R = SF.flt(B.CreateAdd(SF.bits(P), B.CreateShl(NI, 23)));
      SPInvalid.push_back(B.CreateFCmpULT(X, SF.fconst(-126.0f)));
      SPInvalid.push_back(B.CreateFCmpUGE(X, SF.fconst(128.0f)));
      R->takeName(&I);
      I.replaceAllUsesWith(R);
      I.eraseFromParent();
      return true;
    }
    // Below -152 the result rounds to 0 anyway; clamp so that n fits.
    Value *XC = B.CreateBinaryIntrinsic(Intrinsic::maxnum, X, SF.fconst(-160.0f));
    XC = B.CreateBinaryIntrinsic(Intrinsic::minnum, XC, SF.fconst(160.0f));
    Value *N = B.CreateUnaryIntrinsic(Intrinsic::floor, XC);
    Value *Frac = B.CreateFSub(XC, N);
    Value *P = B.CreateIntrinsic(ID, {B.getFloatTy()}, {Frac});
    Value *NI = B.CreateFPToSI(N, B.getInt32Ty());
    Value *R;
    if (Absorbed) {
      Value *Fast = SF.flt(B.CreateAdd(SF.bits(P), B.CreateShl(NI, 23)));
      Fast = B.CreateSelect(B.CreateICmpSLT(NI, B.getInt32(-126)),
                            SF.fconst(0.0f), Fast);
      // (n > 127: past the largest finite value, +inf; the exponent add
      // would carry into the sign)
      Fast = B.CreateSelect(B.CreateICmpSGT(NI, B.getInt32(127)),
                            SF.fconst(INFINITY), Fast);
      auto *H = I.clone();
      H->insertAfter(I.getIterator());
      Value *Special = B.CreateFCmpUEQ(
          B.CreateUnaryIntrinsic(Intrinsic::fabs, X), SF.fconst(INFINITY));
      R = B.CreateSelect(Special, H, Fast);
      R->takeName(&I);
      I.replaceAllUsesWith(R);
      I.eraseFromParent();
      return true;
    }
    if (Exp2FastScale && SPMode == SlowPathMode::Collect) {
      // (in a run checked together: the exponent add, the run's exact path
      // where the result is denormal)
      Value *Fast = SF.flt(B.CreateAdd(SF.bits(P), B.CreateShl(NI, 23)));
      SPInvalid.push_back(B.CreateICmpSLT(NI, B.getInt32(-126)));
      SPInvalid.push_back(B.CreateICmpSGT(NI, B.getInt32(127)));
      auto *H = I.clone();
      H->insertAfter(I.getIterator());
      Value *Special = B.CreateFCmpUEQ(
          B.CreateUnaryIntrinsic(Intrinsic::fabs, X), SF.fconst(INFINITY));
      R = B.CreateSelect(Special, H, Fast);
      R->takeName(&I);
      I.replaceAllUsesWith(R);
      I.eraseFromParent();
      return true;
    }
    if (Exp2FastScale) {
      // -126 <= n <= 127: 2^f in [1, 2] times 2^n is normal (or infinite at
      // 2^128), and the scaling is the exponent field's: one add. Below, the
      // result is denormal and rounds once, and above it overflows: the
      // integer scaling, rarely.
      Value *Fast = SF.flt(B.CreateAdd(SF.bits(P), B.CreateShl(NI, 23)));
      // (-126 <= n <= 127; past 127 the integer scaling's rounding gives
      // +inf, where the exponent add would carry into the sign)
      Value *Normal = B.CreateICmpULT(B.CreateAdd(NI, B.getInt32(126)),
                                      B.getInt32(254));
      Instruction *Term0 = SplitBlockAndInsertIfThen(
          B.CreateNot(Normal), &*B.GetInsertPoint(), false,
          MDBuilder(I.getContext()).createUnlikelyBranchWeights());
      BasicBlock *Then = Term0->getParent(), *Head = Then->getSinglePredecessor();
      IRBuilder<> TB(Term0);
      Value *Slow;
      if (Exp2UnderflowZero) {
        // (n <= -151: 2^f 2^n <= 2^-150, half the least denormal at most,
        // rounds to +0 (a tie to even): the integer scaling only above)
        Instruction *Term1 = SplitBlockAndInsertIfThen(
            TB.CreateICmpSGT(NI, TB.getInt32(-151)), Term0->getIterator(),
            false);
        IRBuilder<> SB(Term1);
        SoftFloat SSF(SB);
        Term T = SSF.unpack(SSF.bits(P), false);
        T.E = SB.CreateAdd(T.E, NI);
        Value *S = SSF.flt(SSF.convert(T));
        TB.SetInsertPoint(Term0);
        PHINode *P1 = TB.CreatePHI(TB.getFloatTy(), 2);
        P1->addIncoming(SSF.fconst(0.0f), Then);
        P1->addIncoming(S, Term1->getParent());
        Slow = P1;
        Then = Term0->getParent();
      } else {
        SoftFloat TSF(TB);
        Term T = TSF.unpack(TSF.bits(P), false);
        T.E = TB.CreateAdd(T.E, NI);
        Slow = TSF.flt(TSF.convert(T));
      }
      BasicBlock *Join = Term0->getSuccessor(0);
      B.SetInsertPoint(Join, Join->getFirstInsertionPt());
      PHINode *Phi = B.CreatePHI(B.getFloatTy(), 2);
      Phi->addIncoming(Fast, Head);
      Phi->addIncoming(Slow, Then);
      R = Phi;
    } else {
      Term T = SF.unpack(SF.bits(P), false);
      T.E = B.CreateAdd(T.E, NI);
      R = SF.flt(SF.convert(T));
    }
    // NaN and infinities (2^-inf = 0) as the hardware gives them.
    Value *Special = B.CreateFCmpUEQ(B.CreateUnaryIntrinsic(Intrinsic::fabs, X),
                                     SF.fconst(INFINITY));
    R = B.CreateSelect(Special, &I, R);
    for (Use *U : Uses)
      U->set(R);
    return true;
  }
  case Intrinsic::sin:
  case Intrinsic::cos:
  case Intrinsic::agx_sin:
  case Intrinsic::agx_cos: {
    // Below 2^-12, sin x and cos x round to x and 1 (the hardware flushes
    // denormal operands and loses the sign of zero).
    Value *X = II->getArgOperand(0);
    SmallVector<Use *, 4> Uses;
    for (Use &U : I.uses())
      Uses.push_back(&U);
    IRBuilder<> B(I.getNextNode());
    SoftFloat SF(B);
    Value *Small = B.CreateFCmpOLT(B.CreateUnaryIntrinsic(Intrinsic::fabs, X),
                                   SF.fconst(0x1p-12f));
    bool Sin = ID == Intrinsic::sin || ID == Intrinsic::agx_sin;
    Value *R = B.CreateSelect(Small, Sin ? X : SF.fconst(1.0f), &I);
    for (Use *U : Uses)
      U->set(R);
    return true;
  }
  default:
    return false;
  }
}

/// Instructions built by the software implementations themselves, which
/// need no further lowering.
static constexpr const char *ExactTag = "agx.exact";
/// Instructions whose denormals follow IEEE although their function flushes
/// them (their operands and results were flushed explicitly if needed).
static constexpr const char *IEEETag = "agx.ieee";
/// Binary32 operations that keep denormals in any function and with or
/// without ieee-fp32 (AGXUsage.rst, "Floating point"): an IEEE operation the
/// front end needs in otherwise flushing code.
static constexpr const char *KeepDenormalsTag = "agx.keep-denormals";

static cl::opt<bool> IgnoreKeepDenormals(
    "agx-ignore-keep-denormals", cl::init(false), cl::Hidden,
    cl::desc("For measurements: drop every !agx.keep-denormals tag (the "
             "hardware's flushing operations; wrong for subnormal values)"));

static cl::opt<bool> Exp2Absorbs(
    "agx-ieee-exp2-absorbs", cl::init(true), cl::Hidden,
    cl::desc("IEEE binary32: exp2((a - b) * c) with |c| <= 2 keeps no "
             "denormals in the subtraction and the product, whose flush "
             "cannot change the exp2 (1.0 for every tiny argument)"));

/// Division and square root, which the hardware only approximates.
// With ieee-fp32, only the correctly rounded division and square root, every
// function's float denormals flushed: the part of the IEEE binary32 cost that
// is not denormals (agx-bench, EXPERIMENTS.md).
static cl::opt<bool> IEEEFP32NoDenormals(
    "agx-ieee-fp32-no-denormals", cl::Hidden, cl::init(false),
    cl::desc("With ieee-fp32, flush float denormals in every function (only "
             "division and square root correctly rounded)"));

static bool isCorrectlyRounded(const Instruction &I) {
  if (!isF32(&I) || (isa<FPMathOperator>(I) &&
                     (I.hasApproxFunc() || I.hasAllowReciprocal())))
    return false;
  return I.getOpcode() == Instruction::FDiv ||
         getIntrinsicID(I) == Intrinsic::sqrt;
}

/// A correctly rounded operation in a flushing function: the IEEE lowering
/// on flushed operands, with a flushed result.
static bool lowerFlushing(Instruction &I) {
  IRBuilder<> B(&I);
  SoftFloat SF(B);
  for (Use &Op : I.operands())
    if (Op->getType()->isFloatTy())
      Op.set(SF.flushDenormal(Op));
  SmallVector<Use *, 4> Uses;
  for (Use &U : I.uses())
    Uses.push_back(&U);
  B.SetInsertPoint(I.getNextNode());
  Value *Result = SF.flushDenormal(&I);
  for (Use *U : Uses)
    U->set(Result);
  lowerIEEE(I);
  return true;
}

/// bfloat arithmetic as float arithmetic on the extended operands, tagged
/// for the IEEE lowering (bfloat operations keep denormals, which the float
/// hardware flushes), with the result rounded back. Float has more than
/// twice the precision of bfloat, so rounding twice gives the correctly
/// rounded result. Returns false if I is not a bfloat operation.
static cl::opt<bool> BF16FMA(
    "agx-bf16-fma", cl::init(true), cl::Hidden,
    cl::desc("bfloat fma rounded once without ieee-fp32 too (not a float fma "
             "rounded again to bfloat)"));

static cl::opt<bool> BF16FastFMA(
    "agx-strict-bf16-fast-fma", cl::init(true), cl::Hidden,
    cl::desc("Strict bfloat fma in float where that is exact (the software "
             "fma otherwise)"));

/// bfloat fma, rounded once: in float where that is exact (BF16FastFMA), the
/// exact software fma behind an unlikely branch otherwise.
static void lowerBF16FMA(Instruction &I, bool CanonicalNaN) {
  // In float where that is exact: the product of two normal bfloats is
  // exact in float (8-bit significands) while it is normal; with it and
  // the addend zero or in [2^-102, 2^126), TwoSum gives the sum's exact
  // error (no value of it is denormal or overflows), the sum rounded to
  // odd (the odd neighbour where it is inexact) then rounded to nearest
  // bfloat rounds once, float keeping 16 bits more. Otherwise (bfloat
  // denormals, which the float hardware flushes, tiny or huge products,
  // infinities, NaNs) the exact software fma.
  Value *X0 = I.getOperand(0), *Y0 = I.getOperand(1), *Z0 = I.getOperand(2);
  replaceWithSlowPath(
      I,
      [&](SoftFloat &, IRBuilderBase &B) -> std::pair<Value *, Value *> {
        Type *F32 = B.getFloatTy(), *I32 = B.getInt32Ty();
        auto C = [&](uint32_t V) { return B.getInt32(V); };
        auto Bits = [&](Value *V) { return B.CreateBitCast(V, I32); };
        Value *X = B.CreateFPExt(X0, F32), *Y = B.CreateFPExt(Y0, F32),
              *Z = B.CreateFPExt(Z0, F32);
        auto Mag = [&](Value *V) {
          return B.CreateAnd(Bits(V), C(0x7fffffff));
        };
        // zero or in [Lo, Hi) (on the bits: a flushed denormal is not zero)
        auto In = [&](Value *M, uint32_t Lo, uint32_t Hi) {
          return B.CreateOr(
              B.CreateICmpEQ(M, C(0)),
              B.CreateICmpULT(B.CreateSub(M, C(Lo)), C(Hi - Lo)));
        };
        Value *MX = Mag(X), *MY = Mag(Y);
        Value *P = B.CreateFMul(X, Y);
        Value *ZeroOperand =
            B.CreateOr(B.CreateICmpEQ(MX, C(0)), B.CreateICmpEQ(MY, C(0)));
        Value *Valid = B.CreateAnd(In(MX, 0x00800000, 0x7f800000),
                                   In(MY, 0x00800000, 0x7f800000));
        // a nonzero product of nonzero operands in range (a zero product
        // of nonzero ones flushed)
        Value *MP = Mag(P);
        Value *POk =
            B.CreateSelect(ZeroOperand, B.getTrue(),
                           B.CreateICmpULT(B.CreateSub(MP, C(0x0c800000)),
                                           C(0x7e800000 - 0x0c800000)));
        Valid = B.CreateAnd(B.CreateAnd(Valid, POk),
                            In(Mag(Z), 0x0c800000, 0x7e800000));
        Value *S = B.CreateFAdd(P, Z);
        Value *BV = B.CreateFSub(S, P);
        Value *Err = B.CreateFAdd(B.CreateFSub(P, B.CreateFSub(S, BV)),
                                  B.CreateFSub(Z, BV));
        // to odd: one unit toward the exact value where S is inexact and
        // even (a unit on the bits is one on the magnitude, the sign kept)
        Value *SB = Bits(S);
        Value *Inexact = B.CreateFCmpUNE(Err, ConstantFP::get(F32, 0.0));
        Value *Even = B.CreateICmpEQ(B.CreateAnd(SB, C(1)), C(0));
        Value *Away =
            B.CreateICmpEQ(B.CreateICmpSLT(SB, C(0)),
                           B.CreateFCmpOLT(Err, ConstantFP::get(F32, 0.0)));
        Value *Odd =
            B.CreateSelect(B.CreateAnd(Inexact, Even),
                           B.CreateSelect(Away, B.CreateAdd(SB, C(1)),
                                          B.CreateSub(SB, C(1))),
                           SB);
        // to nearest even bfloat
        Value *Lsb = B.CreateAnd(B.CreateLShr(Odd, C(16)), C(1));
        Value *R = B.CreateLShr(B.CreateAdd(Odd, B.CreateAdd(Lsb, C(0x7fff))),
                                C(16));
        Value *Fast =
            B.CreateBitCast(B.CreateTrunc(R, B.getInt16Ty()), I.getType());
        return {Fast, Valid};
      },
      [&](SoftFloat &, IRBuilderBase &B) {
        return AGX::buildSoftFMA(B, X0, Y0, Z0, B.getInt32(RoundNearestEven),
                                 CanonicalNaN);
      });
}

static bool promoteBFloat(Instruction &I, bool CanonicalNaN) {
  bool IsCmp = isa<FCmpInst>(I);
  Type *Ty = IsCmp ? I.getOperand(0)->getType() : I.getType();
  if (!Ty->isBFloatTy())
    return false;
  Intrinsic::ID ID = getIntrinsicID(I);
  switch (ID) {
  case Intrinsic::not_intrinsic:
    if (!isa<BinaryOperator>(I) && !IsCmp)
      return false;
    if (isa<BinaryOperator>(I) && I.getOpcode() == Instruction::FRem)
      return false;
    break;
  case Intrinsic::fma:
  case Intrinsic::fmuladd:
  case Intrinsic::sqrt:
  case Intrinsic::minnum:
  case Intrinsic::maxnum:
  case Intrinsic::minimum:
  case Intrinsic::maximum:
  case Intrinsic::minimumnum:
  case Intrinsic::maximumnum:
  case Intrinsic::floor:
  case Intrinsic::ceil:
  case Intrinsic::trunc:
  case Intrinsic::rint:
  case Intrinsic::nearbyint:
  case Intrinsic::roundeven:
  case Intrinsic::round:
  case Intrinsic::canonicalize:
    break;
  default:
    return false;
  }
  IRBuilder<> B(&I);
  if ((ID == Intrinsic::fma || ID == Intrinsic::fmuladd) && BF16FastFMA) {
    lowerBF16FMA(I, CanonicalNaN);
    return true;
  }
  if (ID == Intrinsic::fma || ID == Intrinsic::fmuladd) {
    // A float fma would round twice: compute it exactly.
    Value *R = AGX::buildSoftFMA(B, I.getOperand(0), I.getOperand(1),
                                 I.getOperand(2), B.getInt32(RoundNearestEven),
                                 CanonicalNaN);
    R->takeName(&I);
    I.replaceAllUsesWith(R);
    I.eraseFromParent();
    return true;
  }
  Type *F32 = B.getFloatTy();
  SmallVector<Value *, 3> Ops;
  unsigned N = isa<CallInst>(I) ? cast<CallInst>(I).arg_size() : I.getNumOperands();
  for (unsigned K = 0; K < N; ++K)
    Ops.push_back(B.CreateFPExt(I.getOperand(K), F32));
  Value *New;
  if (IsCmp)
    New = B.CreateFCmp(cast<FCmpInst>(I).getPredicate(), Ops[0], Ops[1]);
  else if (auto *BO = dyn_cast<BinaryOperator>(&I))
    New = B.CreateBinOp(BO->getOpcode(), Ops[0], Ops[1]);
  else
    New = B.CreateIntrinsic(ID, {F32}, Ops);
  auto *NI = cast<Instruction>(New);
  if (isa<FPMathOperator>(I))
    NI->copyFastMathFlags(&I);
  NI->setMetadata(IEEETag, MDNode::get(I.getContext(), {}));
  Value *R = IsCmp ? New : B.CreateFPTrunc(New, I.getType());
  R->takeName(&I);
  I.replaceAllUsesWith(R);
  I.eraseFromParent();
  return true;
}


static cl::opt<bool> JoinBackEdge(
    "agx-ieee-join-back-edge", cl::init(true), cl::Hidden,
    cl::desc("IEEE runs: a phi's use of a run's result counts at its incoming "
             "block (off: the pre-E238 behaviour, wrong for loop-carried "
             "denormals; for comparisons only)"));

static cl::opt<unsigned> IEEEGroupLimit(
    "agx-ieee-group-limit", cl::init(64), cl::Hidden,
    cl::desc("IEEE binary32 operations of a basic block checked together: the "
             "hardware results of a run of them, one unlikely branch to an "
             "exact recomputation of the whole run (1: one branch each)"));

static cl::opt<bool> GroupExp2(
    "agx-ieee-group-exp2", cl::init(true), cl::Hidden,
    cl::desc("IEEE runs checked together take exp2 (its exponent add, the "
             "run's exact path for a denormal result)"));

static cl::opt<bool> GroupMinMax(
    "agx-ieee-group-minmax", cl::init(true), cl::Hidden,
    cl::desc("IEEE runs checked together take minnum / maxnum (and the "
             "*imumnum forms): the "
             "hardware's, the run's exact path where both operands are below "
             "2^-126 or NaN"));

/// Operations whose IEEE lowering is a fast hardware result with a validity
/// check (lowerWithSlowPath / replaceWithSlowPath): they can share one check.
static bool groupableIEEE(const Instruction &I) {
  if (!isF32(&I) || TaintExactOps.contains(&I))
    return false;
  switch (I.getOpcode()) {
  case Instruction::FAdd:
  case Instruction::FSub:
  case Instruction::FMul:
    return true;
  default:
    break;
  }
  Intrinsic::ID ID = getIntrinsicID(I);
  if ((ID == Intrinsic::exp2 || ID == Intrinsic::agx_exp2) && Exp2FastScale &&
      GroupExp2)
    return true;
  if ((ID == Intrinsic::maxnum || ID == Intrinsic::minnum ||
       ID == Intrinsic::maximumnum || ID == Intrinsic::minimumnum) &&
      GroupMinMax)
    return true;
  return ID == Intrinsic::fma || ID == Intrinsic::fmuladd;
}

/// Operations whose own IEEE lowering has a slow path or a long expansion:
/// a copy in a run's exact path would cost more than the run saves.
static bool slowIEEE(const Instruction &I) {
  if (I.getOpcode() == Instruction::FDiv || I.getOpcode() == Instruction::FRem)
    return true;
  switch (getIntrinsicID(I)) {
  case Intrinsic::sqrt:
  case Intrinsic::exp2:
  case Intrinsic::agx_exp2:
  case Intrinsic::log2:
  case Intrinsic::agx_log2:
    return true;
  default:
    return false;
  }
}

static bool pureForGroup(const Instruction &I) {
  // (a convergent operation, a SIMD-group shuffle say, must not be copied into
  // the divergent exact path)
  if (auto *CB = dyn_cast<CallBase>(&I); CB && CB->isConvergent())
    return false;
  return !I.mayHaveSideEffects() && !I.mayReadOrWriteMemory() &&
         !isa<PHINode>(I) && !I.isTerminator() && !isa<AllocaInst>(I);
}

static cl::opt<bool> GroupCheckedExact(
    "agx-ieee-group-checked-exact", cl::init(true), cl::Hidden,
    cl::desc("IEEE runs checked together: the exact path is the run with "
             "each operation's own check and slow path (as without runs), not "
             "every operation computed in software (whose independent "
             "computations the scheduler interleaves, raising the register "
             "count)"));

/// Lowers the IEEE operations Members of one basic block (in order) with one
/// check: Region holds them and the pure instructions between them that
/// depend on them (in order), which the exact path recomputes. The copies of
/// the region's other operations of Worklist (an IEEE comparison, say) are
/// added to NewWork, which lowers them like the originals.
static cl::opt<unsigned> RunChains(
    "agx-ieee-run-chains", cl::init(1), cl::Hidden,
    cl::desc("IEEE runs: the run's condition built as this many independent "
             "or-chains (members taking turns), or-ed at the end"));

static void lowerIEEEGroup(ArrayRef<Instruction *> Region,
                           const SmallPtrSetImpl<Instruction *> &Members,
                           const SmallPtrSetImpl<Instruction *> &Work,
                           SmallVectorImpl<Instruction *> &NewWork) {
  Instruction *Last = Region.back();
  Instruction *Next = Last->getNextNode();
  // the exact path's copies, made before anything changes
  ValueToValueMapTy VM;
  SmallVector<Instruction *, 32> Clones;
  for (Instruction *I : Region) {
    Instruction *C = I->clone();
    VM[I] = C;
    Clones.push_back(C);
    if (auto It = OperandNotDenormal.find(I); It != OperandNotDenormal.end())
      OperandNotDenormal[C] = It->second;
  }
  for (Instruction *C : Clones)
    RemapInstruction(C, VM, RF_IgnoreMissingLocals | RF_NoModuleLevelChanges);
  // fast results, and the conditions under which they are wrong (or-ed as
  // they come, so that each condition dies at once)
  SmallVector<WeakTrackingVH, 32> FastVals;
  for (Instruction *I : Region)
    FastVals.push_back(I);
  SPMode = SlowPathMode::Collect;
  SPInvalid.clear();
  FlagsInRun.clear();
  PhiFlagsInRun.clear();
  FlagRuns.clear();
  GroupFlagsInRun.clear();
  RunTaint = false;
  {
    DenseMap<RunJoin *, unsigned> Count;
    SmallPtrSet<Value *, 16> Seen;
    for (Instruction *I : Region)
      if (Members.contains(I))
        for (Value *Op : I->operands())
          if (auto It = JoinOf.find(Op); It != JoinOf.end() && Seen.insert(Op).second)
            ++Count[It->second];
    for (auto [R, N] : Count)
      if (N >= RunDenormalFlagsMin)
        FlagRuns.insert(R);
  }
  Value *Bad = nullptr;
  RunMembers = &Members;
  RunZeroOf.clear();
  ZeroLimitOf.clear();
  // (the condition in RunChains independent chains, members taking turns,
  // or-ed at the end: shorter dependence chains)
  SmallVector<Value *, 4> Bads(std::max(1u, unsigned(RunChains)), nullptr);
  unsigned Turn = 0;
  for (auto [I, FV] : zip(Region, FastVals)) {
    if (!Members.contains(I))
      continue;
    Value *&ChainBad = Bads[Turn];
    SPPrev = ChainBad;
    SPChained = false;
    lowerIEEE(*I);
    SPPrev = nullptr;
    // (the members' hardware results, never denormal, are right where the
    // run's check passes: their operand checks in the run can go; not one
    // its lowering replaced, x + 0 say)
    if (GroupNormal && FV == I && SPInvalid.size())
      GroupFast[I] = Last;
    if (!SPInvalid.empty())
      Turn = (Turn + 1) % Bads.size();
    for (Value *C : SPInvalid) {
      if (!ChainBad || SPChained) {
        // (a chained condition includes the run's so far)
        ChainBad = C;
        continue;
      }
      auto *CI = dyn_cast<Instruction>(C);
      IRBuilder<> OB(CI ? CI->getNextNode() : Next);
      ChainBad = OB.CreateOr(ChainBad, C);
    }
    SPInvalid.clear();
  }
  for (Value *B : Bads) {
    if (!B)
      continue;
    if (!Bad) {
      Bad = B;
      continue;
    }
    IRBuilder<> OB(Next);
    Bad = OB.CreateOr(Bad, B);
  }
  SPMode = SlowPathMode::Normal;
  RunMembers = nullptr;
  RunZeroOf.clear();
  ZeroLimitOf.clear();
  if (RunTaint) {
    IRBuilder<> TB(Next);
    Value *T = TB.CreateLoad(TB.getInt1Ty(), Taint);
    if (!Bad || (isa<Constant>(Bad) && cast<Constant>(Bad)->isNullValue()))
      Bad = T;
    else if (!isa<Constant>(Bad))
      Bad = TB.CreateOr(Bad, T);
    RunTaint = false;
  }
  if (!Bad) {
    // (no member needs a check: x + 0, say; the copies use one another)
    for (Instruction *C : Clones)
      C->dropAllReferences();
    for (Instruction *C : Clones)
      C->deleteValue();
    return;
  }
  if (isa<Constant>(Bad)) {
    // (a constant condition: or-ed into the next one's builder above)
    IRBuilder<> B(Next);
    Bad = B.CreateOr(Bad, B.getFalse());
  }
  Instruction *ThenTerm = SplitBlockAndInsertIfThen(
      Bad, Next->getIterator(), false,
      MDBuilder(Next->getContext()).createUnlikelyBranchWeights());
  BasicBlock *Then = ThenTerm->getParent();
  BasicBlock *Head = Then->getSinglePredecessor();
  BasicBlock *Join = Next->getParent();
  for (auto &[V, At] : GroupFast)
    if (At == Last)
      At = Head->getTerminator();
  SmallVector<WeakTrackingVH, 32> ExactVals;
  for (Instruction *C : Clones) {
    C->insertBefore(ThenTerm->getIterator());
    ExactVals.push_back(C);
  }
  if (!GroupCheckedExact) {
    SPMode = SlowPathMode::Exact;
    for (auto [I, C] : zip(Region, Clones))
      if (Members.contains(I))
        lowerIEEE(*C);
    SPMode = SlowPathMode::Normal;
  }
  for (unsigned K = 0; K < Region.size(); ++K)
    if ((GroupCheckedExact && Members.contains(Region[K])) ||
        (!Members.contains(Region[K]) && Work.contains(Region[K])))
      if (Value *E = ExactVals[K])
        if (auto *EI = dyn_cast<Instruction>(E))
          NewWork.push_back(EI);
  IRBuilder<> B(Join, Join->begin());
  auto RJ = std::make_unique<RunJoin>();
  RJ->Bad = Bad;
  bool Exported = false;
  for (unsigned K = 0; K < Region.size(); ++K) {
    Value *F = FastVals[K], *E = ExactVals[K];
    if (!F || !E || F->getType()->isVoidTy())
      continue;
    PHINode *Phi = B.CreatePHI(F->getType(), 2);
    Phi->addIncoming(F, Head);
    Phi->addIncoming(E, Then);
    // (a phi's use is at the end of its incoming block: a loop header's phi
    // in Head takes the run's result over the back edge from the join on)
    F->replaceUsesWithIf(Phi, [&](Use &U) {
      auto *UI = dyn_cast<Instruction>(U.getUser());
      if (!UI || UI == Phi)
        return false;
      const BasicBlock *At = UI->getParent();
      if (auto *PU = dyn_cast<PHINode>(UI); PU && JoinBackEdge)
        At = PU->getIncomingBlock(U);
      return At != Head && At != Then;
    });
    if (Phi->use_empty()) {
      Phi->eraseFromParent();
      continue;
    }
    // (a member's result: its hardware value is never denormal)
    if (isF32(Phi) && Members.contains(Region[K]) && GroupFast.count(F)) {
      JoinOf[Phi] = RJ.get();
      Exported = true;
    }
  }
  if (Exported)
    RunJoins.push_back(std::move(RJ));
}

/// Operations whose IEEE lowering tests their operands for denormals (and
/// needs no slow path of its own).
static bool checksOperands(const Instruction &I) {
  if (isa<FCmpInst>(I))
    return true;
  switch (getIntrinsicID(I)) {
  case Intrinsic::agx_rcp:
  case Intrinsic::agx_rsqrt:
  case Intrinsic::floor:
  case Intrinsic::ceil:
  case Intrinsic::trunc:
  case Intrinsic::rint:
  case Intrinsic::nearbyint:
  case Intrinsic::roundeven:
  case Intrinsic::round:
    return true;
  default:
    return false;
  }
}

static cl::opt<bool> GroupTrailing(
    "agx-ieee-group-trailing", cl::init(true), cl::Hidden,
    cl::desc("IEEE runs keep their trailing dependents that have an IEEE "
             "lowering of their own (rsqrt, comparisons), which then see the "
             "run's results as never denormal"));

static cl::opt<unsigned> IEEEGroupLiveIns(
    "agx-ieee-group-live-ins", cl::init(16), cl::Hidden,
    cl::desc("Most operands of a run of IEEE binary32 operations checked "
             "together that would otherwise die inside it (the exact path "
             "keeps them live to its end)"));

static cl::opt<unsigned> IEEEGroupLiveInsLowPressure(
    "agx-ieee-group-live-ins-low-pressure", cl::init(24), cl::Hidden,
    cl::desc("-agx-ieee-group-live-ins in a block whose loop carries few float "
             "values (-agx-ieee-group-low-pressure-phis): nbody's pair loop, "
             "not sgemm's register tile"));

static cl::opt<unsigned> IEEEGroupLowPressurePhis(
    "agx-ieee-group-low-pressure-phis", cl::init(8), cl::Hidden,
    cl::desc("Most float phis of the innermost loop's header for "
             "-agx-ieee-group-live-ins-low-pressure"));

static cl::opt<unsigned> IEEEGroupDeviceLoadLiveIns(
    "agx-ieee-group-device-load-live-ins", cl::init(3), cl::Hidden,
    cl::desc("Of -agx-ieee-group-live-ins, most that are device memory "
             "loads: a run checked together starts after all of them arrive"));

/// Groups the IEEE operations of each basic block of Ops (in program order)
/// for lowerIEEEGroup; returns the operations left for the per-operation
/// lowering. Copies that need their own lowering are added to NewWork.
static bool lowerIEEEGroups(Function &F, SmallVectorImpl<Instruction *> &Ops,
                            const SmallPtrSetImpl<Instruction *> &Work,
                            SmallVectorImpl<Instruction *> &NewWork) {
  SmallPtrSet<Instruction *, 32> Candidate;
  for (Instruction *I : Ops)
    if (groupableIEEE(*I))
      Candidate.insert(I);
  if (IEEEGroupLimit <= 1 || Candidate.size() < 2)
    return false;
  bool Changed = false;
  SmallVector<SmallVector<Instruction *, 32>, 8> Regions;
  SmallVector<SmallPtrSet<Instruction *, 32>, 8> MemberSets;
  DominatorTree LDT(F);
  LoopInfo LI(LDT);
  for (BasicBlock &BB : F) {
    unsigned LiveInLimit = IEEEGroupLiveIns;
    if (Loop *L = LI.getLoopFor(&BB)) {
      unsigned FP = 0;
      for (PHINode &Phi : L->getHeader()->phis())
        FP += Phi.getType()->getScalarType()->isFloatingPointTy();
      if (FP <= IEEEGroupLowPressurePhis)
        LiveInLimit = std::max<unsigned>(LiveInLimit, IEEEGroupLiveInsLowPressure);
    }
    DenseMap<const Instruction *, unsigned> Pos;
    unsigned N = 0;
    for (Instruction &I : BB)
      Pos[&I] = N++;
    SmallVector<Instruction *, 32> Region;
    SmallPtrSet<Instruction *, 32> Dep, Mem;
    SmallSetVector<Instruction *, 16> Inputs;
    auto Close = [&]() {
      // trailing dependents after the last member are not part of it, except
      // operations with an IEEE lowering of their own (a reciprocal square
      // root, a comparison): in the run they see its members' hardware
      // results, never denormal (GroupFast), and need no operand checks
      while (!Region.empty() && !Mem.contains(Region.back()) &&
             !(GroupTrailing && Work.contains(Region.back()) &&
               checksOperands(*Region.back())))
        Region.pop_back();
      if (Mem.size() >= 2) {
        Regions.push_back(Region);
        MemberSets.push_back(Mem);
      }
      Region.clear();
      Dep.clear();
      Mem.clear();
      Inputs.clear();
    };
    // Operands from outside the run that die in it up to position End: the
    // exact path keeps them live to the run's end.
    auto Extended = [&](unsigned End, unsigned *Loads = nullptr) {
      unsigned K = 0;
      for (Instruction *O : Inputs) {
        bool Dies = all_of(O->users(), [&](User *U) {
          auto *UI = cast<Instruction>(U);
          return UI->getParent() == &BB && !isa<PHINode>(UI) &&
                 Pos.lookup(UI) <= End;
        });
        K += Dies;
        if (Loads && Dies)
          if (auto *L = dyn_cast<LoadInst>(O); L && L->getPointerAddressSpace() == 1)
            ++*Loads;
      }
      return K;
    };
    auto AddInputs = [&](Instruction &I, SmallSetVector<Instruction *, 16> &To) {
      for (Use &U : I.operands())
        if (auto *OI = dyn_cast<Instruction>(U.get()); OI && !Dep.contains(OI))
          To.insert(OI);
    };
    for (Instruction &I : BB) {
      bool UsesDep = any_of(I.operands(), [&](Use &U) {
        auto *OI = dyn_cast<Instruction>(U.get());
        return OI && Dep.contains(OI);
      });
      if (Candidate.contains(&I)) {
        if (Mem.size() >= IEEEGroupLimit)
          Close();
        else if (!Mem.empty() && IEEEGroupLiveIns) {
          SmallSetVector<Instruction *, 16> Saved = Inputs;
          AddInputs(I, Inputs);
          unsigned Loads = 0;
          unsigned K = Extended(Pos[&I], &Loads);
          Inputs = Saved;
          if (K > LiveInLimit || Loads > IEEEGroupDeviceLoadLiveIns)
            Close();
        }
        AddInputs(I, Inputs);
        Region.push_back(&I);
        Dep.insert(&I);
        Mem.insert(&I);
      } else if (UsesDep) {
        if (pureForGroup(I) && !(Work.contains(&I) && slowIEEE(I))) {
          AddInputs(I, Inputs);
          Region.push_back(&I);
          Dep.insert(&I);
        } else {
          Close();
        }
      }
      if (I.isTerminator())
        Close();
    }
    Close();
  }
  for (auto [R, M] : zip(Regions, MemberSets)) {
    lowerIEEEGroup(R, M, Work, NewWork);
    for (Instruction *I : M)
      Candidate.erase(I);
    Changed = true;
  }
  // the grouped ones are done
  SmallPtrSet<Instruction *, 32> Done;
  for (auto &M : MemberSets)
    for (Instruction *I : M)
      Done.insert(I);
  erase_if(Ops, [&](Instruction *I) { return Done.contains(I); });
  return Changed;
}


static cl::opt<bool> CSEExactFMAs(
    "agx-ieee-cse-fmas", cl::init(true), cl::Hidden,
    cl::desc("Hardware fmas of a run's exact path that its fast path computed "
             "already (operands from before the run) reuse those: MachineCSE "
             "keeps both"));

/// Replaces each float fma call by an identical one that dominates it.
static void cseFMAs(Function &F) {
  DominatorTree DT(F);
  DenseMap<std::tuple<Value *, Value *, Value *, Intrinsic::ID>,
           SmallVector<Instruction *, 2>>
      Seen;
  ReversePostOrderTraversal<Function *> RPOT(&F);
  for (BasicBlock *BB : RPOT)
    for (Instruction &I : make_early_inc_range(*BB)) {
      auto *II = dyn_cast<IntrinsicInst>(&I);
      if (!II || !II->getType()->isFloatTy() ||
          (II->getIntrinsicID() != Intrinsic::fma &&
           II->getIntrinsicID() != Intrinsic::fmuladd))
        continue;
      auto &L = Seen[{II->getArgOperand(0), II->getArgOperand(1),
                      II->getArgOperand(2), II->getIntrinsicID()}];
      Instruction *D = nullptr;
      for (Instruction *C : L)
        if (DT.dominates(C, II)) {
          D = C;
          break;
        }
      if (D) {
        II->replaceAllUsesWith(D);
        II->eraseFromParent();
        continue;
      }
      L.push_back(II);
    }
}

static cl::opt<bool> LoadGroupTiny(
    "agx-ieee-load-group-tiny", cl::init(true), cl::Hidden,
    cl::desc("IEEE binary32: tested loaded values also flagged where they are "
             "nonzero and below 2^-40 (their granularity 2^-63 or coarser "
             "then), a per-thread taint keeping every flag so far, and the "
             "fmas whose results are then multiples of 2^-126 (products of "
             "two such values and sums of them, an accumulator's phi) tested "
             "on the taint, not on their results"));

static cl::opt<bool> GranConversions(
    "agx-ieee-gran-conversions", cl::init(true), cl::Hidden,
    cl::desc("Granularities: a half extended to float is a multiple of "
             "2^-24, an integer converted to float of 1"));

static cl::opt<bool> GranSafeMul(
    "agx-ieee-gran-safe-mul", cl::init(true), cl::Hidden,
    cl::desc("Products, sums and differences whose results are multiples of "
             "2^-126 while the taint is clear test the taint, as such fmas "
             "do"));

static cl::opt<bool> LoadGroupAddUses(
    "agx-ieee-load-group-add-uses", cl::init(true), cl::Hidden,
    cl::desc("Load groups count additions and subtractions of the loaded "
             "values as uses too (their granularities under the taint)"));

static cl::opt<bool> LoadGroupStoredAny(
    "agx-ieee-load-group-stored-any", cl::init(true), cl::Hidden,
    cl::desc("A load group of threadgroup arrays whose stores are tested "
             "(one flag load) forms at any number of uses"));

static cl::opt<bool> LoadGroupConvFactors(
    "agx-ieee-load-group-conv-factors", cl::init(true), cl::Hidden,
    cl::desc("Load groups also where every lane is a factor of a product "
             "with a half or an integer converted to float (a dequantized "
             "dot product: one use each, the products then tested on the "
             "taint)"));

/// Granularities (every finite value of v a multiple of 2^g) of the float
/// values, assuming the taint clear: tested loads 2^-63, constants their own,
/// sums the smaller, products the sum; an optimistic fixed point (phis).
static cl::opt<bool> GranShuffles(
    "agx-ieee-gran-shuffles", cl::init(true), cl::Hidden,
    cl::desc("Unconditional granularities: a SIMD-group shuffle of a float "
             "(through i32) has the float's (L16-E245; on with "
             "-agx-sched-keep-loads-ahead, L16-E246)"));

static bool isLaneShuffle(Intrinsic::ID ID) {
  switch (ID) {
  case Intrinsic::agx_simd_shuffle:
  case Intrinsic::agx_simd_shuffle_xor:
  case Intrinsic::agx_simd_shuffle_up:
  case Intrinsic::agx_simd_shuffle_down:
  case Intrinsic::agx_quad_shuffle:
  case Intrinsic::agx_quad_shuffle_xor:
  case Intrinsic::agx_quad_shuffle_up:
  case Intrinsic::agx_quad_shuffle_down:
  case Intrinsic::agx_simd_shuffle_rotate_up:
  case Intrinsic::agx_quad_shuffle_rotate_up:
    return true;
  default:
    return false;
  }
}

static void granularities(Function &F, bool Groups,
                          SmallPtrSetImpl<const Instruction *> &Out) {
  constexpr int Zero = 1 << 20, Any = -(1 << 20);
  DenseMap<const Value *, int> G;
  auto Of = [&](const Value *V) -> int {
    if (auto *C = dyn_cast<ConstantFP>(V)) {
      if (!C->getType()->isFloatTy())
        return Any;
      const APFloat &X = C->getValueAPF();
      if (X.isZero() || X.isInfinity() || X.isNaN())
        return Zero;
      uint32_t U = (uint32_t)X.bitcastToAPInt().getZExtValue();
      uint32_t E = (U >> 23) & 0xFF, M = U & 0x7FFFFF;
      if (E)
        M |= 0x800000;
      return (E ? int(E) - 150 : -149) + llvm::countr_zero(M);
    }
    auto It = G.find(V);
    return It == G.end() ? Any : It->second;
  };
  auto Add = [&](int A, int B) {
    if (A == Zero || B == Zero)
      return Zero;
    if (A == Any || B == Any)
      return Any;
    return A + B;
  };
  auto Step = [&](const Instruction &I) -> int {
    if (Groups && GroupFlagOf.count(&I))
      return -63;
    auto O = [&](unsigned K) { return Of(I.getOperand(K)); };
    switch (I.getOpcode()) {
    case Instruction::FNeg:
      return O(0);
    case Instruction::Select:
      return std::min(O(1), O(2));
    case Instruction::PHI: {
      int R = Zero;
      for (const Use &U : cast<PHINode>(I).incoming_values())
        R = std::min(R, Of(U.get()));
      return R;
    }
    case Instruction::FAdd:
    case Instruction::FSub:
      return std::min(O(0), O(1));
    case Instruction::FMul:
      return Add(O(0), O(1));
    case Instruction::FPExt:
      // (every half, a denormal one too, is a multiple of 2^-24)
      return GranConversions && I.getOperand(0)->getType()->isHalfTy()
                 ? -24
                 : Any;
    case Instruction::SIToFP:
    case Instruction::UIToFP:
      return GranConversions ? 0 : Any;
    case Instruction::BitCast:
      // (another lane's value of the same float, through an i32 shuffle:
      // its granularity, where that holds whatever the inputs; with the
      // taint, another lane's taint would have to be clear too)
      if (!Groups && GranShuffles)
        if (auto *Sh = dyn_cast<IntrinsicInst>(I.getOperand(0));
            Sh && isLaneShuffle(Sh->getIntrinsicID()))
          if (auto *BC = dyn_cast<BitCastInst>(Sh->getArgOperand(0));
              BC && BC->getSrcTy()->isFloatTy())
            return Of(BC->getOperand(0));
      return Any;
    default:
      break;
    }
    switch (getIntrinsicID(I)) {
    case Intrinsic::fabs:
      return O(0);
    case Intrinsic::fma:
    case Intrinsic::fmuladd:
      return std::min(Add(O(0), O(1)), O(2));
    default:
      return Any;
    }
  };
  SmallVector<Instruction *, 64> Vals;
  for (Instruction &I : instructions(F))
    if (I.getType()->isFloatTy()) {
      Vals.push_back(&I);
      G[&I] = Zero;
    }
  for (bool Changed = true; Changed;) {
    Changed = false;
    for (Instruction *I : Vals) {
      int N = std::min(G[I], Step(*I));
      if (N < -149)
        N = Any;
      if (N != G[I]) {
        G[I] = N;
        Changed = true;
      }
    }
  }
  for (Instruction *I : Vals) {
    bool Mul = GranSafeMul && (I->getOpcode() == Instruction::FMul ||
                               I->getOpcode() == Instruction::FAdd ||
                               I->getOpcode() == Instruction::FSub);
    if (getIntrinsicID(*I) != Intrinsic::fma &&
        getIntrinsicID(*I) != Intrinsic::fmuladd && !Mul)
      continue;
    bool Ok = Of(I) >= -126;
    for (unsigned K = 0; K < (Mul ? 2u : 3u) && Ok; ++K)
      Ok = Of(I->getOperand(K)) >= -126;
    if (Ok)
      Out.insert(I);
  }
}

/// Operations whose results and operands are multiples of 2^-126 whatever
/// the inputs (halves and integers converted to float, their sums and
/// products: -agx-ieee-gran-unconditional): no test at all.
static cl::opt<bool> GranUnconditional(
    "agx-ieee-gran-unconditional", cl::init(true), cl::Hidden,
    cl::desc("IEEE operations on multiples of 2^-126 whatever the inputs "
             "(halves and integers converted to float, their sums and "
             "products) are not tested"));

static void recordGranSafe(Function &F) {
  GranSafeOps.clear();
  GranAlwaysOps.clear();
  if (GranUnconditional && GranConversions) {
    granularities(F, false, GranAlwaysOps);
    // (operands and result never denormal: the hardware's is the IEEE one)
    for (const Instruction *I : GranAlwaysOps)
      const_cast<Instruction *>(I)->setMetadata(KeepDenormalsTag, nullptr);
  }
  if (Taint)
    granularities(F, true, GranSafeOps);
}

static cl::opt<bool> TaintSpans(
    "agx-ieee-taint-spans", cl::init(false), cl::Hidden,
    cl::desc("Operations whose only test is the load-group taint (multiples of "
             "2^-126 while it is clear): a span of them in a block, and what "
             "lies between, branches on the taint once before it, to a copy "
             "with the hardware's operations or to one lowered with each "
             "operation's own tests, not one check after each run of them"));

static cl::opt<unsigned> TaintSpanMin(
    "agx-ieee-taint-span-min", cl::init(4), cl::Hidden,
    cl::desc("Fewest taint-only operations of a span for -agx-ieee-taint-spans"));

static cl::opt<bool> TaintSpanExactTaint(
    "agx-ieee-taint-span-exact-taint", cl::init(true), cl::Hidden,
    cl::desc("-agx-ieee-taint-spans: the exact copy's operations still test "
             "the taint (set there: their slow paths), not their own tests, "
             "whose register pressure sets the kernel's"));

static cl::opt<bool> TaintSpanExactSlow(
    "agx-ieee-taint-span-exact-slow", cl::init(true), cl::Hidden,
    cl::desc("-agx-ieee-taint-spans: the exact copy's taint-only operations "
             "are their slow paths alone (the copy runs with the taint set)"));

/// Whether a span of -agx-ieee-taint-spans may not include I: the taint's
/// stores (the span's branch reads it once), phis, terminators and
/// convergent calls (the branch is per thread: a barrier or a lane shuffle in
/// one of its copies would see the other copy's threads inactive).
static bool breaksTaintSpan(const Instruction &I) {
  if (isa<PHINode>(I) || I.isTerminator() || I.isEHPad() || isa<AllocaInst>(I))
    return true;
  if (auto *S = dyn_cast<StoreInst>(&I); S && S->getPointerOperand() == Taint)
    return true;
  if (auto *CB = dyn_cast<CallBase>(&I))
    return CB->isConvergent() || CB->isInlineAsm();
  return false;
}

/// -agx-ieee-taint-spans. The operations of GranSafeOps test nothing but the
/// taint, which only the load groups' stores change. A span of them between
/// two such stores becomes
///   head: br taint, exact, fast
///   fast: the span, those operations the hardware's (untagged)
///   exact: a copy of the span, those operations lowered as without the
///          taint (their own tests and slow paths)
///   join: phis of the span's values used after it
/// so that the fast copy has no check at all, where runs of them checked
/// together had one branch each (a run being cut at -agx-ieee-group-live-ins
/// operands kept live by its exact recomputation: sgemm's register tile is
/// some two dozen of them per tile step). The copies are added to Worklist.
static bool splitTaintSpans(Function &F, SmallVectorImpl<Instruction *> &Worklist) {
  if (!TaintSpans || !Taint || GranSafeOps.empty())
    return false;
  SmallVector<std::pair<Instruction *, Instruction *>, 8> Spans;
  for (BasicBlock &BB : F) {
    Instruction *First = nullptr, *Last = nullptr;
    unsigned N = 0;
    auto Close = [&]() {
      if (First && N >= TaintSpanMin)
        Spans.push_back({First, Last});
      First = Last = nullptr;
      N = 0;
    };
    for (Instruction &I : BB) {
      if (breaksTaintSpan(I)) {
        Close();
        continue;
      }
      if (GranSafeOps.contains(&I) && I.hasMetadata(KeepDenormalsTag)) {
        if (!First)
          First = &I;
        Last = &I;
        ++N;
      }
    }
    Close();
  }
  if (Spans.empty())
    return false;
  Type *I1 = Type::getInt1Ty(F.getContext());
  for (auto [First, Last] : Spans) {
    BasicBlock *Head = First->getParent();
    BasicBlock *Join = Head->splitBasicBlock(Last->getNextNode(), Head->getName() + ".taint.join");
    BasicBlock *Fast = Head->splitBasicBlock(First, Head->getName() + ".taint.fast");
    ValueToValueMapTy VM;
    BasicBlock *Exact = CloneBasicBlock(Fast, VM, ".exact", &F);
    Exact->moveAfter(Fast);
    for (Instruction &I : *Exact)
      RemapInstruction(&I, VM, RF_IgnoreMissingLocals | RF_NoModuleLevelChanges);
    Head->getTerminator()->eraseFromParent();
    IRBuilder<> B(Head);
    B.CreateCondBr(B.CreateLoad(I1, Taint), Exact, Fast,
                   MDBuilder(F.getContext()).createUnlikelyBranchWeights());
    IRBuilder<> JB(Join, Join->begin());
    for (Instruction &I : *Fast) {
      if (I.getType()->isVoidTy() || I.use_empty())
        continue;
      bool Outside = any_of(I.uses(), [&](Use &U) {
        return cast<Instruction>(U.getUser())->getParent() != Fast;
      });
      if (!Outside)
        continue;
      PHINode *Phi = JB.CreatePHI(I.getType(), 2, I.getName());
      Phi->addIncoming(&I, Fast);
      Phi->addIncoming(VM[&I], Exact);
      I.replaceUsesWithIf(Phi, [&](Use &U) {
        auto *UI = cast<Instruction>(U.getUser());
        return UI != Phi && UI->getParent() != Fast;
      });
    }
    for (Instruction &I : *Fast)
      if (GranSafeOps.contains(&I)) {
        if (TaintSpanExactTaint)
          GranSafeOps.insert(cast<Instruction>(VM[&I]));
        TaintExactOps.insert(cast<Instruction>(VM[&I]));
        // (the hardware's: multiples of 2^-126 with the taint clear)
        I.setMetadata(KeepDenormalsTag, nullptr);
        GranAlwaysOps.insert(&I);
      }
    // (a tested load group's values in the span: their copies keep the flag)
    for (Instruction &I : *Fast)
      if (auto It = GroupFlagOf.find(&I); It != GroupFlagOf.end()) {
        Value *Flag = It->second;
        if (Value *M = VM.lookup(Flag))
          Flag = M;
        GroupFlagOf[VM[&I]] = Flag;
      }
    for (Instruction &I : *Exact)
      if (!I.hasMetadata(ExactTag))
        Worklist.push_back(&I);
  }
  return true;
}

static cl::opt<bool> LoadGroupTests(
    "agx-ieee-load-group-tests", cl::init(true), cl::Hidden,
    cl::desc("IEEE binary32: test a few loaded values for denormals once, "
             "where they are loaded, for the keep-denormals operations that "
             "use them (their conditions include the one flag)"));
static cl::opt<bool> LoadGroupOneKey(
    "agx-ieee-load-group-one-key", cl::init(true), cl::Hidden,
    cl::desc("IEEE binary32 load groups with the taint: each value's key as "
             "one isub of its shifted bits, 1 - (bits << 1), and the two "
             "tests on their unsigned maximum, not a shift and a subtraction "
             "of 2 each and their minimum"));
static cl::opt<unsigned> LoadGroupLanes(
    "agx-ieee-load-group-lanes", cl::init(16), cl::Hidden,
    cl::desc("Loaded values tested together at most"));

/// The float values a load gives: the load itself, or the lanes extracted
/// from a vector load (constant indices, its only users, in its block).
static bool loadedScalars(LoadInst &L, SmallVectorImpl<Instruction *> &Out) {
  if (!L.isSimple())
    return false;
  if (L.getType()->isFloatTy()) {
    Out.push_back(&L);
    return true;
  }
  auto *VT = dyn_cast<FixedVectorType>(L.getType());
  if (!VT || !VT->getElementType()->isFloatTy())
    return false;
  for (User *U : L.users()) {
    auto *E = dyn_cast<ExtractElementInst>(U);
    if (!E || E->getParent() != L.getParent() ||
        !isa<ConstantInt>(E->getIndexOperand()))
      return false;
    Out.push_back(E);
  }
  return true;
}

/// Keep-denormals products and fmas test their factors for denormals each
/// time (a class key each); where several use a few loaded values (sgemm's
/// register tile: 8 loaded values, 16 fmas using them twice each), one test
/// of those values where they are loaded serves them all: their zero tests
/// become comparisons and the flag goes in the condition once per run.
/// Loads of a group are brought together first (nothing writes memory
/// between them, and their addresses are there before the first).
static cl::opt<bool> TGStoreIntData(
    "agx-ieee-tg-store-int-data", cl::init(true), cl::Hidden,
    cl::desc("-agx-ieee-tg-store-tests also for stores of integer words "
             "(floats copied as words), tested as the floats of their bits"));

static cl::opt<bool> TGStoreTests(
    "agx-ieee-tg-store-tests", cl::init(true), cl::Hidden,
    cl::desc("IEEE binary32 load groups of threadgroup arrays that only "
             "loads and stores reach: each value tested where it is stored "
             "(a sticky workgroup flag, zeroed at the kernel's entry behind a "
             "barrier, set before a tiny value is stored), and a group's "
             "keys replaced by one load of the flag"));

/// Threadgroup arrays whose stores are tested (StoreTestedFlag: their flag
/// word, nonzero once a value nonzero below 2^-40 was stored to one of them).
static thread_local SmallPtrSet<const Value *, 4> StoreTested;
static thread_local GlobalVariable *StoreTestedFlag = nullptr;
/// The instructions testThreadgroupStores added (removed again when no load
/// group reads the flag).
static thread_local SmallVector<Instruction *, 8> StoreTestCode;

static cl::opt<bool> TGFlagAfterBarrier(
    "agx-ieee-tg-flag-after-barrier", cl::init(true), cl::Hidden,
    cl::desc("IEEE load groups reading the threadgroup store-test flag: one "
             "load of it right after the barrier that dominates the group, "
             "where no other barrier or flag store reaches the group without "
             "passing that barrier again (the flag changes only before a "
             "barrier), not a load per group in the loop"));

/// The flag's loads after barriers (TGFlagAfterBarrier).
static thread_local DenseMap<Instruction *, WeakTrackingVH> FlagAfter;

/// From P (excluded), control reaches U without passing Bar.
static bool reachesAvoiding(Instruction *P, Instruction *U, Instruction *Bar) {
  BasicBlock *PB = P->getParent();
  for (auto It = std::next(P->getIterator()); It != PB->end(); ++It) {
    if (&*It == Bar)
      return false;
    if (&*It == U)
      return true;
  }
  SmallVector<BasicBlock *, 16> Work(successors(PB));
  SmallPtrSet<BasicBlock *, 32> Seen;
  while (!Work.empty()) {
    BasicBlock *BB = Work.pop_back_val();
    if (!Seen.insert(BB).second)
      continue;
    bool Blocked = false;
    for (Instruction &I : *BB) {
      if (&I == U)
        return true;
      if (&I == Bar) {
        Blocked = true;
        break;
      }
    }
    if (!Blocked)
      append_range(Work, successors(BB));
  }
  return false;
}

/// The store-test flag's value for a load group at U: a load after the
/// nearest barrier that dominates U and stands for every path to U, or one
/// at U.
static Value *storeTestFlagAt(IRBuilderBase &B, Instruction *U) {
  Function &F = *U->getFunction();
  if (TGFlagAfterBarrier) {
    SmallVector<Instruction *, 8> Writers, Barriers;
    for (Instruction &I : instructions(F)) {
      if (getIntrinsicID(I) == Intrinsic::agx_threadgroup_barrier)
        Barriers.push_back(&I);
      else if (auto *St = dyn_cast<StoreInst>(&I);
               St && getUnderlyingObject(St->getPointerOperand()) == StoreTestedFlag)
        Writers.push_back(&I);
    }
    DominatorTree DT(F);
    Instruction *Best = nullptr;
    for (Instruction *Bar : Barriers) {
      if (!DT.dominates(Bar, U) ||
          (Best && !DT.dominates(Best, Bar)))
        continue;
      bool OK = true;
      for (Instruction *X : concat<Instruction *>(Barriers, Writers))
        if (X != Bar && reachesAvoiding(X, U, Bar)) {
          OK = false;
          break;
        }
      if (OK)
        Best = Bar;
    }
    if (Best) {
      WeakTrackingVH &L = FlagAfter[Best];
      if (!L) {
        Instruction *At = Best->getNextNode();
        while (isa<FenceInst>(At))
          At = At->getNextNode();
        IRBuilder<> LB(At);
        L = LB.CreateICmpNE(LB.CreateLoad(LB.getInt32Ty(), StoreTestedFlag),
                            LB.getInt32(0));
      }
      return (Value *)L;
    }
  }
  return B.CreateICmpNE(B.CreateLoad(B.getInt32Ty(), StoreTestedFlag),
                        B.getInt32(0));
}

/// The largest key 1 - (bits << 1) of V's float lanes (see groupLoadTests).
static Value *maxTinyKey(IRBuilderBase &B, Value *V) {
  SmallVector<Value *, 4> S;
  if (auto *VT = dyn_cast<FixedVectorType>(V->getType()))
    for (unsigned K = 0; K < VT->getNumElements(); ++K)
      S.push_back(B.CreateExtractElement(V, B.getInt64(K)));
  else
    S.push_back(V);
  Value *Max = nullptr;
  for (Value *X : S) {
    Value *K = B.CreateSub(B.getInt32(1),
                           B.CreateShl(B.CreateBitCast(X, B.getInt32Ty()), 1));
    Max = Max ? B.CreateBinaryIntrinsic(Intrinsic::umax, Max, K) : K;
  }
  return Max;
}

/// Kernels: tests the values stored to threadgroup float arrays that only
/// simple loads and stores of floats reach (all in F), setting a workgroup
/// flag before a value nonzero below 2^-40 is stored. A thread sees a value
/// another stored only after a barrier, which orders the flag's store too.
static void testThreadgroupStores(Function &F) {
  StoreTested.clear();
  StoreTestedFlag = nullptr;
  if (!TGStoreTests || !LoadGroupTiny || !LoadGroupOneKey ||
      F.getCallingConv() != CallingConv::AGX_KERNEL)
    return;
  auto IsF32Data = [](Type *T) {
    if (T->isFloatTy())
      return true;
    auto *VT = dyn_cast<FixedVectorType>(T);
    return VT && VT->getElementType()->isFloatTy();
  };
  // (integer data of whole words, up to 4: the float vector of its bits)
  auto AsFloats = [&](Type *T) -> Type * {
    if (!TGStoreIntData || !(T->isIntegerTy() || (isa<FixedVectorType>(T) &&
                             T->getScalarType()->isIntegerTy())))
      return nullptr;
    unsigned Bits = T->getPrimitiveSizeInBits().getFixedValue();
    if (Bits % 32 || Bits > 128)
      return nullptr;
    Type *F = Type::getFloatTy(T->getContext());
    return Bits == 32 ? F : FixedVectorType::get(F, Bits / 32);
  };
  SmallVector<StoreInst *, 8> Stores;
  for (GlobalVariable &GV : F.getParent()->globals()) {
    if (GV.getAddressSpace() != 3 || GV.use_empty())
      continue;
    SmallVector<StoreInst *, 8> S;
    bool Loads = false, OK = true;
    SmallVector<const Value *, 8> Work{&GV};
    SmallPtrSet<const Value *, 16> Seen;
    while (OK && !Work.empty()) {
      const Value *P = Work.pop_back_val();
      if (!Seen.insert(P).second)
        continue;
      for (const User *U : P->users()) {
        auto *I = dyn_cast<Instruction>(U);
        if (!I) {
          if (auto *CE = dyn_cast<ConstantExpr>(U);
              CE && CE->getOpcode() == Instruction::GetElementPtr)
            Work.push_back(CE);
          else
            OK = false;
          continue;
        }
        if (I->getFunction() != &F)
          OK = false;
        else if (isa<GetElementPtrInst>(I))
          Work.push_back(I);
        else if (auto *L = dyn_cast<LoadInst>(I))
          Loads |= L->isSimple() && IsF32Data(L->getType()), OK &= IsF32Data(L->getType());
        else if (auto *St = dyn_cast<StoreInst>(I);
                 St && St->getPointerOperand() == P && St->isSimple() &&
                 (IsF32Data(St->getValueOperand()->getType()) ||
                  AsFloats(St->getValueOperand()->getType())))
          S.push_back(const_cast<StoreInst *>(St));
        else
          OK = false;
      }
    }
    if (OK && Loads && !S.empty()) {
      StoreTested.insert(&GV);
      append_range(Stores, S);
    }
  }
  if (StoreTested.empty())
    return;
  LLVMContext &C = F.getContext();
  auto *AT = ArrayType::get(Type::getInt32Ty(C), 2);
  StoreTestedFlag = new GlobalVariable(
      *F.getParent(), AT, false, GlobalValue::InternalLinkage, UndefValue::get(AT),
      F.getName() + ".agx_tiny_stored", nullptr, GlobalValue::NotThreadLocal, 3);
  StoreTestedFlag->setAlignment(Align(4));
  IRBuilder<> EB(&*F.getEntryBlock().getFirstInsertionPt());
  StoreTestCode.clear();
  FlagAfter.clear();
  StoreTestCode.push_back(EB.CreateStore(EB.getInt32(0), StoreTestedFlag));
  StoreTestCode.push_back(
      cast<Instruction>(EB.CreateIntrinsic(Intrinsic::agx_threadgroup_barrier, {})));
  for (StoreInst *St : Stores) {
    IRBuilder<> B(St);
    // (integer data, a struct of floats copied as words: its bits as the
    // floats the loads read)
    Value *V = St->getValueOperand();
    if (!IsF32Data(V->getType()))
      V = B.CreateBitCast(V, AsFloats(V->getType()));
    Value *Tiny = B.CreateICmpUGT(maxTinyKey(B, V),
                                  B.getInt32(0xA9000002));
    // (word 0 the flag, word 1 a scratch word for the other stores)
    Value *Slot = B.CreateInBoundsGEP(
        AT, StoreTestedFlag,
        {B.getInt32(0), B.CreateSelect(Tiny, B.getInt32(0), B.getInt32(1))});
    StoreTestCode.push_back(B.CreateStore(B.getInt32(1), Slot));
  }
}

/// Removes the store tests when no load group reads their flag.
static void dropUnusedStoreTests() {
  if (!StoreTestedFlag)
    return;
  // (a load after a barrier that no group kept)
  for (auto &[Bar, L] : FlagAfter)
    if (auto *LI = dyn_cast_or_null<Instruction>((Value *)L))
      RecursivelyDeleteTriviallyDeadInstructions(LI);
  FlagAfter.clear();
  for (User *U : StoreTestedFlag->users())
    if (isa<LoadInst>(U))
      return;
  for (Instruction *I : reverse(StoreTestCode)) {
    Value *Ptr = isa<StoreInst>(I) ? cast<StoreInst>(I)->getPointerOperand()
                                   : nullptr;
    I->eraseFromParent();
    if (auto *PI = dyn_cast_or_null<Instruction>(Ptr))
      RecursivelyDeleteTriviallyDeadInstructions(PI);
  }
  StoreTestCode.clear();
  StoreTestedFlag->eraseFromParent();
  StoreTestedFlag = nullptr;
  StoreTested.clear();
}

/// Load groups only the additions' uses or a tested store's flag formed,
/// with the instructions their tests added.
struct TentativeGroup {
  SmallVector<Instruction *, 8> Lanes;
  SmallVector<Instruction *, 16> Created;
};
static thread_local SmallVector<TentativeGroup, 4> Tentative;

static void recordGranSafe(Function &F);

/// Removes the tentative groups none of whose values an operation testing
/// the taint uses (their tests would cost and replace nothing).
static void pruneTentativeGroups(Function &F) {
  if (Tentative.empty())
    return;
  bool Pruned = false;
  for (TentativeGroup &G : Tentative) {
    bool Used = any_of(G.Lanes, [](Instruction *V) {
      return any_of(V->users(), [](User *U) {
        auto *I = dyn_cast<Instruction>(U);
        return I && GranSafeOps.contains(I);
      });
    });
    if (Used)
      continue;
    for (Instruction *V : G.Lanes)
      GroupFlagOf.erase(V);
    for (Instruction *C : reverse(G.Created))
      if (C->use_empty())
        C->eraseFromParent();
    Pruned = true;
  }
  Tentative.clear();
  if (Pruned)
    recordGranSafe(F);
}

static bool groupLoadTests(Function &F, ArrayRef<Instruction *> Worklist) {
  GroupFlagOf.clear();
  SmallPtrSet<const Instruction *, 32> Ops;
  for (Instruction *I : Worklist)
    if (I->hasMetadata(KeepDenormalsTag) && isF32(I) &&
        (I->getOpcode() == Instruction::FMul ||
         getIntrinsicID(*I) == Intrinsic::fma ||
         getIntrinsicID(*I) == Intrinsic::fmuladd ||
         (LoadGroupAddUses && (I->getOpcode() == Instruction::FAdd ||
                               I->getOpcode() == Instruction::FSub))))
      Ops.insert(I);
  if (Ops.empty())
    return false;
  // Uses of V as a factor (not already known not denormal).
  // (CU: those whose other factor is a half or an integer converted to
  // float)
  auto FactorUses = [&](Instruction *V, unsigned *CU = nullptr,
                        unsigned *MU = nullptr) {
    unsigned N = 0;
    for (Use &U : V->uses())
      if (auto *UI = dyn_cast<Instruction>(U.getUser());
          UI && Ops.contains(UI) && U.getOperandNo() <= 2) {
        SmallPtrSet<const Value *, 8> Visiting;
        if (neverDenormal(V, Visiting))
          continue;
        ++N;
        if (MU && UI->getOpcode() != Instruction::FAdd &&
            UI->getOpcode() != Instruction::FSub)
          ++*MU;
        Value *O = U.getOperandNo() <= 1
                       ? UI->getOperand(1 - U.getOperandNo())
                       : nullptr;
        if (CU && O && (isa<SIToFPInst>(O) || isa<UIToFPInst>(O) ||
                   (isa<FPExtInst>(O) &&
                    cast<FPExtInst>(O)->getSrcTy()->isHalfTy())))
          ++*CU;
      }
    return N;
  };
  bool Changed = false;
  for (BasicBlock &BB : F) {
    SmallVector<LoadInst *, 4> Group;
    SmallVector<Instruction *, 16> Lanes;
    unsigned Uses = 0, ConvUses = 0, MulUses = 0;
    auto Flush = [&]() {
      bool Stored = LoadGroupStoredAny && StoreTestedFlag &&
                    all_of(Lanes, [](Instruction *V) {
                      auto *L = dyn_cast<LoadInst>(V);
                      if (!L)
                        L = cast<LoadInst>(
                            cast<ExtractElementInst>(V)->getVectorOperand());
                      return StoreTested.contains(
                          getUnderlyingObject(L->getPointerOperand()));
                    });
      bool Conv = LoadGroupConvFactors && LoadGroupTiny &&
                  ConvUses >= Lanes.size();
      // (a group only the new rules form, additions' uses or a tested
      // store's flag at few uses, stays only where an operation of its
      // values then tests the taint: see pruneTentativeGroups)
      bool Old = MulUses >= 2 * Lanes.size() + 2 || Conv;
      if (Group.size() && (Old || Uses >= 2 * Lanes.size() + 2 ||
                           (Stored && Uses))) {
        Instruction *Mark = nullptr;
        Instruction *IP = Group.front();
        for (LoadInst *L : drop_begin(Group)) {
          L->moveAfter(IP);
          IP = L;
        }
        for (Instruction *V : Lanes)
          if (!isa<LoadInst>(V)) {
            V->moveAfter(IP);
            IP = V;
          }
        IRBuilder<> B(IP->getNextNode());
        Instruction *After = IP->getNextNode();
        Mark = IP;
        Value *Min = nullptr, *Flag;
        bool FromStores = StoreTestedFlag && all_of(Lanes, [](Instruction *V) {
          auto *L = dyn_cast<LoadInst>(V);
          if (!L)
            L = cast<LoadInst>(cast<ExtractElementInst>(V)->getVectorOperand());
          return StoreTested.contains(getUnderlyingObject(L->getPointerOperand()));
        });
        if (FromStores) {
          // (the values were tested where they were stored: the flag stands
          // for both tests, a tiny value's as well as a denormal's)
          Flag = storeTestFlagAt(B, &*B.GetInsertPoint());
          if (!Taint) {
            IRBuilder<> EB(&*F.getEntryBlock().getFirstInsertionPt());
            Taint = EB.CreateAlloca(EB.getInt1Ty());
            EB.CreateStore(EB.getFalse(), Taint);
          }
          B.CreateStore(B.CreateOr(B.CreateLoad(B.getInt1Ty(), Taint), Flag),
                        Taint);
        } else if (LoadGroupTiny && LoadGroupOneKey) {
          // Keys 1 - (bits << 1), one isub of a shifted operand each: a
          // zero's is 1, the least, and a nonzero value's 2^32 + 1 - 2|x|,
          // larger the smaller its magnitude. The largest key tells both
          // tests: some value denormal (2|x| <= 0xFFFFFE: key at least
          // 0xFF000003) and some value nonzero below 2^-40 (2|x| <=
          // (87 << 24) - 2: key at least 0xA9000003).
          Value *Max = nullptr;
          for (Instruction *V : Lanes) {
            Value *X = B.CreateSub(
                B.getInt32(1), B.CreateShl(B.CreateBitCast(V, B.getInt32Ty()), 1));
            Max = Max ? B.CreateBinaryIntrinsic(Intrinsic::umax, Max, X) : X;
          }
          Flag = B.CreateICmpUGT(Max, B.getInt32(0xFF000002));
          Value *Tiny = B.CreateICmpUGT(Max, B.getInt32(0xA9000002));
          if (!Taint) {
            IRBuilder<> EB(&*F.getEntryBlock().getFirstInsertionPt());
            Taint = EB.CreateAlloca(EB.getInt1Ty());
            EB.CreateStore(EB.getFalse(), Taint);
          }
          B.CreateStore(B.CreateOr(B.CreateLoad(B.getInt1Ty(), Taint), Tiny),
                        Taint);
        } else {
        // Some value denormal: (bits << 1) - 2 below 0xFFFFFE (a zero's is
        // 0xFFFFFFFE, a normal number's at least 0xFFFFFE).
        for (Instruction *V : Lanes) {
          Value *X = B.CreateSub(
              B.CreateShl(B.CreateBitCast(V, B.getInt32Ty()), 1), B.getInt32(2));
          Min = Min ? B.CreateBinaryIntrinsic(Intrinsic::umin, Min, X) : X;
        }
        Flag = B.CreateICmpULT(Min, B.getInt32(0xFFFFFE));
        if (LoadGroupTiny) {
          // The taint: some value nonzero below 2^-40 ((bits << 1) - 2 below
          // (87 << 24) - 2), kept for the rest of the function. (Not the
          // group's flag: the exact paths' operand checks keep testing for
          // denormals only.)
          Value *Tiny = B.CreateICmpULT(Min, B.getInt32((87u << 24) - 2));
          if (!Taint) {
            IRBuilder<> EB(&*F.getEntryBlock().getFirstInsertionPt());
            Taint = EB.CreateAlloca(EB.getInt1Ty());
            EB.CreateStore(EB.getFalse(), Taint);
          }
          B.CreateStore(B.CreateOr(B.CreateLoad(B.getInt1Ty(), Taint), Tiny),
                        Taint);
        }
        }
        for (Instruction *V : Lanes)
          GroupFlagOf[V] = Flag;
        if (!Old) {
          Tentative.emplace_back();
          Tentative.back().Lanes.assign(Lanes.begin(), Lanes.end());
          for (Instruction *C = Mark->getNextNode(); C != After;
               C = C->getNextNode())
            Tentative.back().Created.push_back(C);
        }
        Changed = true;
      }
      Group.clear();
      Lanes.clear();
      Uses = ConvUses = MulUses = 0;
    };
    for (Instruction &I : make_early_inc_range(BB)) {
      auto *L = dyn_cast<LoadInst>(&I);
      SmallVector<Instruction *, 4> S;
      unsigned N = 0, CN = 0, MN = 0;
      if (L && loadedScalars(*L, S))
        for (Instruction *V : S)
          N += FactorUses(V, &CN, &MN);
      if (!L || !N) {
        if (!Group.empty() && (I.mayWriteToMemory() || I.mayHaveSideEffects()))
          Flush();
        continue;
      }
      if (!Group.empty()) {
        auto *P = dyn_cast<Instruction>(L->getPointerOperand());
        if (Lanes.size() + S.size() > LoadGroupLanes ||
            (P && P->getParent() == &BB && !P->comesBefore(Group.front())))
          Flush();
      }
      Group.push_back(L);
      append_range(Lanes, S);
      Uses += N;
      ConvUses += CN;
      MulUses += MN;
    }
    Flush();
  }
  return Changed;
}

bool AGXStrictFP::runOnFunction(Function &F) {
  if (skipFunction(F))
    return false;
  const TargetMachine &TM =
      getAnalysis<TargetPassConfig>().getTM<TargetMachine>();
  const auto &ST = TM.getSubtarget<AGXSubtarget>(F);
  bool FunctionIEEE = F.getDenormalMode(APFloat::IEEEsingle()).Output ==
                          DenormalMode::IEEE &&
                      !IEEEFP32NoDenormals;
  bool CanonicalNaN = ST.hasCanonicalNaN();
  // (measurements only: what the keep-denormals operations cost)
  if (IgnoreKeepDenormals)
    for (Instruction &I : instructions(F))
      I.setMetadata(KeepDenormalsTag, nullptr);
  bool KeepDenormals = any_of(instructions(F), [](const Instruction &I) {
    return I.hasMetadata(KeepDenormalsTag);
  });
  bool Changed = false;
  // Canonical NaNs made on the bits: nothing where the value is canonicalized
  // here anyway, else a float comparison.
  {
    SmallPtrSet<Value *, 32> WillCanonicalize;
    if (CanonicalNaN)
      for (Instruction &I : instructions(F))
        if (!I.hasMetadata(ExactTag) && producesArithmeticNaN(I))
          WillCanonicalize.insert(&I);
    for (Instruction &I : make_early_inc_range(instructions(F))) {
      auto *S = dyn_cast<SelectInst>(&I);
      Value *V = S ? matchBitsCanonicalNaN(*S) : nullptr;
      // (doubles have no float comparison here: AGXSoftF64 has already run)
      if (!V || V->getType()->getScalarType()->isDoubleTy())
        continue;
      // (the value unchanged, as bits or as the float)
      Value *R = S->getFalseValue();
      if (!WillCanonicalize.contains(V)) {
        IRBuilder<> B(S);
        const fltSemantics &Sem =
            V->getType()->getScalarType()->getFltSemantics();
        APFloat NaN(Sem, APInt::getSignedMaxValue(APFloat::getSizeInBits(Sem)));
        R = B.CreateBitCast(
            B.CreateSelect(B.CreateFCmpUNO(V, V),
                           ConstantFP::get(V->getType(), NaN), V),
            S->getType());
      }
      S->replaceAllUsesWith(R);
      R->takeName(S);
      Instruction *Cmp = dyn_cast<Instruction>(S->getCondition());
      S->eraseFromParent();
      if (Cmp)
        RecursivelyDeleteTriviallyDeadInstructions(Cmp);
      Changed = true;
    }
  }

  // bfloat fma rounded once in any mode (the float fma and a rounding to
  // bfloat would round twice); fmuladd, which may round the product, as the
  // bfloat multiplication and addition (each a float operation rounded once
  // to bfloat: the product is exact in float, and float keeps more than
  // twice bfloat's precision for the sum).
  if (!ST.hasIEEEFP32() && BF16FMA) {
    SmallVector<Instruction *, 4> FMAs;
    for (Instruction &I : instructions(F))
      if (I.getType()->isBFloatTy() &&
          (getIntrinsicID(I) == Intrinsic::fma ||
           getIntrinsicID(I) == Intrinsic::fmuladd))
        FMAs.push_back(&I);
    for (Instruction *I : FMAs) {
      if (getIntrinsicID(*I) == Intrinsic::fmuladd) {
        IRBuilder<> B(I);
        auto *Mul = cast<Instruction>(
            B.CreateFMul(I->getOperand(0), I->getOperand(1)));
        Mul->copyFastMathFlags(I);
        auto *Add = cast<Instruction>(B.CreateFAdd(Mul, I->getOperand(2)));
        Add->copyFastMathFlags(I);
        Add->takeName(I);
        I->replaceAllUsesWith(Add);
        I->eraseFromParent();
      } else {
        lowerBF16FMA(*I, CanonicalNaN);
      }
      Changed = true;
    }
  }

  if (!ST.hasIEEEFP32() && !CanonicalNaN && !KeepDenormals)
    return Changed;

  if (ST.hasIEEEFP32()) {
    SmallVector<Instruction *, 8> BFloat;
    for (Instruction &I : instructions(F))
      BFloat.push_back(&I);
    for (Instruction *I : BFloat)
      Changed |= promoteBFloat(*I, CanonicalNaN);
  }

  // exp2((a - b) * c), |c| <= 2, the subtraction and the product used once:
  // flushing a or b leaves a - b as it is or both versions below 2^-100 (one
  // denormal operand d: |d| < 2^-126 is below half an ulp of any |a| >=
  // 2^-102; two: |a - b| < 2^-125), the product keeps that (or gives a
  // denormal, 0 flushed: both below 2^-99), and 2^x of |x| <= 2^-99 is 1.0.
  // So the two are the hardware's (flush harmless, as a front end marks
  // them): a softmax's exp(x - max) checks nothing before its exp2.
  if (Exp2Absorbs) {
    MDNode *Harmless = MDNode::get(F.getContext(), {});
    auto Tagged = [](Value *V) {
      auto *I = dyn_cast<Instruction>(V);
      return I && I->hasMetadata(KeepDenormalsTag) && I->hasOneUse() &&
             isF32(I) && !I->hasMetadata("air.flush.harmless");
    };
    SmallVector<Instruction *, 8> Mark;
    for (Instruction &I : instructions(F)) {
      Intrinsic::ID ID = getIntrinsicID(I);
      if ((ID != Intrinsic::exp2 && ID != Intrinsic::agx_exp2) || !isF32(&I))
        continue;
      Value *X = cast<CallBase>(I).getArgOperand(0);
      if (auto *M = dyn_cast<BinaryOperator>(X);
          M && M->getOpcode() == Instruction::FMul && Tagged(M)) {
        const APFloat *C;
        unsigned K = 1;
        if (!PatternMatch::match(M->getOperand(1), PatternMatch::m_APFloat(C)))
          K = 0;
        if (!PatternMatch::match(M->getOperand(K), PatternMatch::m_APFloat(C)) ||
            !C->isFiniteNonZero() || C->isDenormal() ||
            abs(*C) > APFloat(2.0f))
          continue;
        Mark.push_back(M);
        X = M->getOperand(1 - K);
      }
      if (auto *S = dyn_cast<BinaryOperator>(X);
          S && (S->getOpcode() == Instruction::FSub ||
                S->getOpcode() == Instruction::FAdd) && Tagged(S))
        Mark.push_back(S);
    }
    for (Instruction *I : Mark) {
      I->setMetadata("air.flush.harmless", Harmless);
      Changed = true;
    }
  }

  SmallVector<Instruction *, 32> Worklist;
  for (Instruction &I : instructions(F))
    if (!I.hasMetadata(ExactTag))
      Worklist.push_back(&I);
  HardwareFlushes = !(ST.hasIEEEFP32() && FunctionIEEE);
  Taint = nullptr;
  GroupFlagOf.clear();
  if (LoadGroupTests && KeepDenormals) {
    Tentative.clear();
    testThreadgroupStores(F);
    Changed |= groupLoadTests(F, Worklist);
    recordGranSafe(F);
    pruneTentativeGroups(F);
    dropUnusedStoreTests();
  } else {
    recordGranSafe(F);
  }
  Changed |= splitTaintSpans(F, Worklist);

  recordOperandRanges(Worklist);
  recordInvariantAddOperands(F, Worklist);
  // NaN canonicalization first: the IEEE lowering then replaces the
  // canonicalized value.
  if (CanonicalNaN) {
    SmallPtrSet<const Instruction *, 32> Canon;
    for (Instruction *I : Worklist)
      if (producesArithmeticNaN(*I))
        Canon.insert(I);
    SmallVector<Instruction *, 32> Skip;
    if (CanonicalNaNAtUses) {
      DenseMap<const Instruction *, bool> Memo;
      for (Instruction *I : Worklist)
        if (Canon.contains(I) && I->getType()->isFloatingPointTy() &&
            nanPayloadUnobserved(*I, Canon, Memo, 0))
          Skip.push_back(I);
    }
    SmallPtrSet<Instruction *, 32> SkipSet(Skip.begin(), Skip.end());
    for (Instruction *I : Worklist)
      if (Canon.contains(I) && !SkipSet.contains(I)) {
        canonicalizeNaN(*I);
        Changed = true;
      }
  }
  {
    // IEEE operations that can share one check (lowerIEEEGroups)
    SmallVector<Instruction *, 32> IEEEOps;
    for (Instruction *I : Worklist)
      if (!I->hasMetadata("air.flush.harmless") &&
          (I->hasMetadata(KeepDenormalsTag) ||
           (ST.hasIEEEFP32() && (FunctionIEEE || I->hasMetadata(IEEETag)))))
        IEEEOps.push_back(I);
    SmallVector<Instruction *, 32> Left(IEEEOps);
    SmallPtrSet<Instruction *, 32> Work(Worklist.begin(), Worklist.end());
    SmallVector<Instruction *, 16> NewWork;
    GroupFast.clear();
  Exp2RunFixed.clear();
    Exp2RunFixed.clear();
    if (lowerIEEEGroups(F, Left, Work, NewWork)) {
      Changed = true;
      SmallPtrSet<Instruction *, 32> Keep(Left.begin(), Left.end());
      SmallPtrSet<Instruction *, 32> IEEESet(IEEEOps.begin(), IEEEOps.end());
      erase_if(Worklist, [&](Instruction *I) {
        return IEEESet.contains(I) && !Keep.contains(I);
      });
      append_range(Worklist, NewWork);
    }
  }
  for (Instruction *I : Worklist) {
    // (a front end's operation whose result a flush does not change)
    if (I->hasMetadata("air.flush.harmless"))
      continue;
    if (I->hasMetadata(KeepDenormalsTag) ||
        (ST.hasIEEEFP32() && (FunctionIEEE || I->hasMetadata(IEEETag)))) {
      // (an exact copy's operation: its slow path alone)
      if (TaintSpanExactSlow && !TaintSpanExactBlocks && TaintExactOps.contains(I))
        SPMode = SlowPathMode::Exact;
      Changed |= lowerIEEE(*I);
      SPMode = SlowPathMode::Normal;
    }
    else if (ST.hasIEEEFP32() && isCorrectlyRounded(*I))
      Changed |= lowerFlushing(*I);
  }
  patchPhiFlags(F);
  SlowJoinBad.clear();
  GroupFast.clear();
  Exp2RunFixed.clear();
  OperandNotDenormal.clear();
  GroupFlagOf.clear();
  InvariantAddOperand.clear();
  AddLimitOf.clear();
  MulLimitOf.clear();
  JoinOf.clear();
  RunJoins.clear();
  GranSafeOps.clear();
  GranAlwaysOps.clear();
  TaintExactOps.clear();
  StoreTested.clear();
  StoreTestedFlag = nullptr;
  StoreTestCode.clear();
  FlagAfter.clear();
  RunTaint = false;
  if (Taint) {
    DominatorTree DT(F);
    PromoteMemToReg({Taint}, DT);
    Taint = nullptr;
  }
  if (Changed && CSEExactFMAs)
    cseFMAs(F);
  return Changed;
}

//===----------------------------------------------------------------------===//
// AGXLowerFPEnv
//===----------------------------------------------------------------------===//

namespace {

/// Models the floating point mode register of llvm.agx.set.fpmode and
/// llvm.agx.get.fpmode with a value per program point, and lowers the
/// constrained floating point intrinsics: those that round to nearest even
/// become ordinary operations, the others are computed in software with the
/// rounding direction of their metadata or of the mode. Operations whose
/// denormal mode differs from their function's flush their operands and
/// results explicitly, and are tagged agx.ieee.
class AGXLowerFPEnv : public FunctionPass {
public:
  static char ID;
  AGXLowerFPEnv() : FunctionPass(ID) {}

  StringRef getPassName() const override {
    return "AGX Lower Floating Point Environment";
  }
  bool runOnFunction(Function &F) override;
  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.addRequired<TargetPassConfig>();
  }
};

/// A builder that tags the floating point operations it creates.
struct TaggingBuilder : IRBuilder<ConstantFolder, IRBuilderCallbackInserter> {
  explicit TaggingBuilder(Instruction *IP)
      : IRBuilder(IP->getContext(), ConstantFolder(),
                  IRBuilderCallbackInserter([](Instruction *I) {
                    if (isa<FPMathOperator>(I) || isa<CallBase>(I) ||
                        isa<FPTruncInst>(I))
                      I->setMetadata(ExactTag, MDNode::get(I->getContext(), {}));
                  })) {
    SetInsertPoint(IP);
  }
};

} // namespace

char AGXLowerFPEnv::ID = 0;

INITIALIZE_PASS_BEGIN(AGXLowerFPEnv, "agx-lower-fp-env",
                      "AGX Lower Floating Point Environment", false, false)
INITIALIZE_PASS_DEPENDENCY(TargetPassConfig)
INITIALIZE_PASS_END(AGXLowerFPEnv, "agx-lower-fp-env",
                    "AGX Lower Floating Point Environment", false, false)

FunctionPass *llvm::createAGXLowerFPEnvPass() { return new AGXLowerFPEnv(); }

static constexpr uint32_t ModeHalfShift = 2;
static constexpr uint32_t ModeFloatFlush = 0x10, ModeHalfFlush = 0x20;

static bool flushes(const Function &F, const fltSemantics &Sem) {
  DenormalMode M = F.getDenormalMode(Sem);
  return M.Output != DenormalMode::IEEE && M.Output != DenormalMode::Dynamic;
}

static uint32_t roundingCode(RoundingMode RM) {
  switch (RM) {
  case RoundingMode::TowardZero:
    return RoundTowardZero;
  case RoundingMode::TowardPositive:
    return RoundUp;
  case RoundingMode::TowardNegative:
    return RoundDown;
  default:
    return RoundNearestEven;
  }
}

/// The constrained intrinsic as the ordinary operation.
static Value *lowerToPlain(ConstrainedFPIntrinsic *CI, IRBuilderBase &B) {
  Function &F = *CI->getFunction();
  SmallVector<Value *, 4> Args(CI->args().begin(),
                               CI->args().begin() + CI->getNonMetadataArgCount());
  switch (CI->getIntrinsicID()) {
#define INSTRUCTION(NAME, NARGS, ROUND_MODE, INTRINSIC)                        \
  case Intrinsic::INTRINSIC:                                                   \
    if (Instruction::isBinaryOp(Instruction::NAME))                            \
      return B.CreateBinOp(Instruction::BinaryOps(Instruction::NAME), Args[0], \
                           Args[1]);                                           \
    return B.CreateCast(Instruction::CastOps(Instruction::NAME), Args[0],      \
                        CI->getType());
#define CMP_INSTRUCTION(NAME, NARGS, ROUND_MODE, INTRINSIC, DAGN)              \
  case Intrinsic::INTRINSIC:                                                   \
    return B.CreateFCmp(cast<ConstrainedFPCmpIntrinsic>(CI)->getPredicate(),   \
                        Args[0], Args[1]);
#define FUNCTION(NAME, NARGS, ROUND_MODE, INTRINSIC)                           \
  case Intrinsic::INTRINSIC: {                                                 \
    SmallVector<Type *, 4> ArgTys;                                             \
    for (Value *A : Args)                                                      \
      ArgTys.push_back(A->getType());                                          \
    SmallVector<Type *, 2> OverloadTys;                                        \
    FunctionType *FT = FunctionType::get(CI->getType(), ArgTys, false);        \
    if (!Intrinsic::isSignatureValid(Intrinsic::NAME, FT, OverloadTys))        \
      return nullptr;                                                          \
    return B.CreateCall(Intrinsic::getOrInsertDeclaration(                     \
                            F.getParent(), Intrinsic::NAME, OverloadTys),      \
                        Args);                                                 \
  }
#include "llvm/IR/ConstrainedOps.def"
  default:
    return nullptr;
  }
}

/// The constrained intrinsic computed in software with the rounding
/// direction Rounding (an i32 RoundingCode), or null if it does not depend on
/// the rounding direction.
static Value *lowerRounded(ConstrainedFPIntrinsic *CI, Value *Rounding,
                           bool CanonicalNaN) {
  Type *Ty = CI->getType();
  Value *R = nullptr;
  auto Arg = [&](unsigned I) { return CI->getArgOperand(I); };
  bool Float = Ty->isFloatTy();
  {
    TaggingBuilder B(CI);
    SoftFloat SF(B);
    SF.Rounding = Rounding;
    switch (CI->getIntrinsicID()) {
    case Intrinsic::experimental_constrained_fadd:
    case Intrinsic::experimental_constrained_fsub:
    case Intrinsic::experimental_constrained_fmul:
      // with a fast path below
      break;
    case Intrinsic::experimental_constrained_fma:
    case Intrinsic::experimental_constrained_fmuladd:
      // with a fast path below
      break;
    case Intrinsic::experimental_constrained_sitofp:
    case Intrinsic::experimental_constrained_uitofp:
      if (Float || Ty->isHalfTy())
        R = SF.roundedFromInt(Arg(0), CI->getIntrinsicID() ==
                                          Intrinsic::experimental_constrained_sitofp,
                              Ty);
      break;
    case Intrinsic::experimental_constrained_fptrunc:
      if (Ty->isHalfTy() && Arg(0)->getType()->isFloatTy())
        R = SF.roundedToHalf(Arg(0));
      break;
    case Intrinsic::experimental_constrained_rint:
    case Intrinsic::experimental_constrained_nearbyint:
      R = SF.roundedIntegral(Arg(0));
      break;
    default:
      break;
    }
  }
  Intrinsic::ID ID = CI->getIntrinsicID();
  bool AddOrMul = Float && (ID == Intrinsic::experimental_constrained_fadd ||
                            ID == Intrinsic::experimental_constrained_fsub ||
                            ID == Intrinsic::experimental_constrained_fmul);
  bool Fma = Float && (ID == Intrinsic::experimental_constrained_fma ||
                       ID == Intrinsic::experimental_constrained_fmuladd);
  bool DivOrSqrt = Float && (ID == Intrinsic::experimental_constrained_fdiv ||
                             ID == Intrinsic::experimental_constrained_sqrt);
  if (!R && !DivOrSqrt && !AddOrMul && !Fma)
    return nullptr;
  if (Fma) {
    // Placeholder replaced below by the hardware fma corrected with the sign
    // of its exact error, or the result of integer arithmetic.
    Value *X = Arg(0), *Y = Arg(1), *Z = Arg(2);
    IRBuilder<> B(CI);
    Instruction *Stub = cast<Instruction>(B.CreateFreeze(X));
    replaceWithSlowPath<TaggingBuilder>(
        *Stub,
        [&](SoftFloat &SF, IRBuilderBase &) {
          SF.Rounding = Rounding;
          return SF.fastFma(X, Y, Z);
        },
        [&](SoftFloat &SF, IRBuilderBase &) {
          SF.Rounding = Rounding;
          return SF.roundedFma(X, Y, Z);
        });
    R = &*CI->getParent()->begin();
  }
  if (AddOrMul) {
    // Placeholder replaced below by the hardware result corrected with its
    // exact error, or the result of integer arithmetic.
    Value *X = Arg(0), *Y = Arg(1);
    bool Sub = ID == Intrinsic::experimental_constrained_fsub;
    bool Mul = ID == Intrinsic::experimental_constrained_fmul;
    IRBuilder<> B(CI);
    Instruction *Stub = cast<Instruction>(B.CreateFreeze(X));
    replaceWithSlowPath<TaggingBuilder>(
        *Stub,
        [&](SoftFloat &SF, IRBuilderBase &) {
          SF.Rounding = Rounding;
          return Mul ? SF.fastMul(X, Y) : SF.fastAdd(X, Y, Sub);
        },
        [&](SoftFloat &SF, IRBuilderBase &) {
          SF.Rounding = Rounding;
          return Mul ? SF.roundedMul(X, Y) : SF.roundedAdd(X, Y, Sub);
        });
    R = &*CI->getParent()->begin();
  }
  if (DivOrSqrt) {
    // Placeholder replaced below by the correctly rounded division or root.
    Value *X = Arg(0);
    Value *Y = CI->getIntrinsicID() == Intrinsic::experimental_constrained_fdiv
                   ? Arg(1)
                   : nullptr;
    IRBuilder<> B(CI);
    Instruction *Stub = cast<Instruction>(B.CreateFreeze(X));
    replaceWithSlowPath<TaggingBuilder>(
        *Stub,
        [&](SoftFloat &SF, IRBuilderBase &) {
          SF.Rounding = Rounding;
          return Y ? SF.fastDiv(X, Y) : SF.fastSqrt(X);
        },
        [&](SoftFloat &SF, IRBuilderBase &) {
          SF.Rounding = Rounding;
          return Y ? SF.div(X, Y) : SF.sqrt(X);
        });
    // The phi that replaced the stub is the first instruction of the block
    // that now holds CI.
    R = &*CI->getParent()->begin();
  }
  if (CanonicalNaN) {
    IRBuilder<> B(CI);
    APFloat NaN(Ty->getFltSemantics(),
                APInt::getSignedMaxValue(Ty->getPrimitiveSizeInBits()));
    R = B.CreateSelect(B.CreateFCmpUNO(R, R), ConstantFP::get(Ty, NaN), R);
  }
  return R;
}

/// A vector constrained intrinsic as one scalar call per lane: the scalar
/// calls, or none if CI is not a vector operation.
static SmallVector<ConstrainedFPIntrinsic *, 4>
scalarizeConstrained(ConstrainedFPIntrinsic *CI) {
  SmallVector<ConstrainedFPIntrinsic *, 4> Lanes;
  auto *VT = dyn_cast<FixedVectorType>(CI->getType());
  if (!VT && CI->arg_size())
    VT = dyn_cast<FixedVectorType>(CI->getArgOperand(0)->getType());
  if (!VT)
    return Lanes;
  IRBuilder<> B(CI);
  Type *ResTy = CI->getType()->getScalarType();
  SmallVector<Type *, 4> ArgTys;
  for (Value *A : CI->args())
    ArgTys.push_back(A->getType()->getScalarType());
  SmallVector<Type *, 2> OverloadTys;
  FunctionType *FT = FunctionType::get(ResTy, ArgTys, false);
  if (!Intrinsic::isSignatureValid(CI->getIntrinsicID(), FT, OverloadTys))
    return Lanes;
  Function *Decl = Intrinsic::getOrInsertDeclaration(
      CI->getModule(), CI->getIntrinsicID(), OverloadTys);
  Value *R = PoisonValue::get(CI->getType());
  for (unsigned L = 0, E = VT->getNumElements(); L < E; ++L) {
    SmallVector<Value *, 4> Args;
    for (Value *A : CI->args())
      Args.push_back(A->getType()->isVectorTy() ? B.CreateExtractElement(A, L) : A);
    auto *Lane = cast<ConstrainedFPIntrinsic>(B.CreateCall(Decl, Args));
    Lane->setAttributes(CI->getAttributes());
    Lanes.push_back(Lane);
    R = CI->getType()->isVectorTy() ? B.CreateInsertElement(R, Lane, L) : Lane;
  }
  CI->replaceAllUsesWith(R);
  CI->eraseFromParent();
  return Lanes;
}

/// V with phi P taken to be C: a constant, or null if V depends on other
/// values (only the integer arithmetic of mode computations is followed).
static Constant *evaluateAssuming(Value *V, PHINode *P, Constant *C,
                                  const DataLayout &DL, unsigned Depth = 0) {
  if (V == P)
    return C;
  if (auto *K = dyn_cast<Constant>(V))
    return K;
  auto *I = dyn_cast<Instruction>(V);
  if (!I || Depth > 32)
    return nullptr;
  if (auto *Fr = dyn_cast<FreezeInst>(I))
    return evaluateAssuming(Fr->getOperand(0), P, C, DL, Depth + 1);
  auto *BO = dyn_cast<BinaryOperator>(I);
  if (!BO)
    return nullptr;
  Constant *L = evaluateAssuming(BO->getOperand(0), P, C, DL, Depth + 1);
  Constant *R = L ? evaluateAssuming(BO->getOperand(1), P, C, DL, Depth + 1)
                  : nullptr;
  return R ? ConstantFoldBinaryOpOperands(BO->getOpcode(), L, R, DL) : nullptr;
}

static cl::opt<bool> FoldModePhis(
    "agx-fold-mode-phis", cl::init(true), cl::Hidden,
    cl::desc("Fold the FP mode phis of loops that set the mode and restore "
             "it to the constant they always hold"));

/// The constant that integer phi P always holds: the one constant among its
/// incoming values that every other incoming value gives back when P holds
/// it (by induction over the executions of P).
static Constant *constantModePhi(PHINode &P) {
  if (!FoldModePhis || !P.getType()->isIntegerTy())
    return nullptr;
  Constant *C = nullptr;
  for (Value *In : P.incoming_values())
    if (auto *K = dyn_cast<Constant>(In)) {
      if (C && C != K)
        return nullptr;
      C = K;
    }
  if (!C || isa<UndefValue>(C) || isa<ConstantExpr>(C))
    return nullptr;
  const DataLayout &DL = P.getDataLayout();
  for (Value *In : P.incoming_values())
    if (!isa<Constant>(In) && evaluateAssuming(In, &P, C, DL) != C)
      return nullptr;
  return C;
}

/// Whether the sign bit of V (a float or its bits) is clear: constants,
/// bitcasts, selects of such values, masks without the sign bit, fabs, and
/// maximumnum with a non-negative operand (it returns the other operand of
/// a NaN and orders -0 below +0). A front end's emulation of ftz and of NaN
/// results is selects of bit patterns, which ValueTracking does not follow.
static bool signBitClear(const Value *V, unsigned Depth = 0) {
  if (Depth > 8)
    return false;
  if (auto *C = dyn_cast<ConstantFP>(V))
    return !C->isNegative();
  if (auto *C = dyn_cast<ConstantInt>(V))
    return !C->isNegative();
  if (auto *BC = dyn_cast<BitCastInst>(V))
    return signBitClear(BC->getOperand(0), Depth + 1);
  if (auto *S = dyn_cast<SelectInst>(V))
    return signBitClear(S->getTrueValue(), Depth + 1) &&
           signBitClear(S->getFalseValue(), Depth + 1);
  if (auto *BO = dyn_cast<BinaryOperator>(V);
      BO && BO->getOpcode() == Instruction::And)
    return signBitClear(BO->getOperand(0), Depth + 1) ||
           signBitClear(BO->getOperand(1), Depth + 1);
  if (auto *II = dyn_cast<IntrinsicInst>(V)) {
    if (II->getIntrinsicID() == Intrinsic::fabs)
      return true;
    if (II->getIntrinsicID() == Intrinsic::maximumnum)
      return signBitClear(II->getArgOperand(0), Depth + 1) ||
             signBitClear(II->getArgOperand(1), Depth + 1);
  }
  return false;
}

/// CUDA's roundf: trunc(x + copysign(0.5, x)) with the addition rounded
/// toward zero (add.rz.ftz.f32, then cvt.rzi), or trunc(x + 0.5) once the
/// sign of x is known. That is round(x), half away from zero, for every x:
/// the rounding toward zero never carries x + 0.5 past the next integer,
/// from 2^23 on x is an integer that the addition gives back, and zeros,
/// flushed denormals, infinities and NaN agree, except that -0 + 0.5 gives
/// +0 (where the sign of x is not known to be clear, round(x) + 0). Applies
/// when the truncations of the addition are its only users.
static Value *lowerRoundf(ConstrainedFPIntrinsic &CI, Value *Rounding,
                          IRBuilderBase &B) {
  auto *RC = dyn_cast<ConstantInt>(Rounding);
  if (!RC || RC->getZExtValue() != RoundTowardZero ||
      CI.getIntrinsicID() != Intrinsic::experimental_constrained_fadd ||
      !CI.getType()->isFloatTy() || CI.use_empty())
    return nullptr;
  for (User *U : CI.users()) {
    auto *II = dyn_cast<IntrinsicInst>(U);
    if (!II || (II->getIntrinsicID() != Intrinsic::trunc &&
                II->getIntrinsicID() !=
                    Intrinsic::experimental_constrained_trunc))
      return nullptr;
  }
  auto IsHalf = [](const Value *V) {
    auto *C = dyn_cast<ConstantFP>(V);
    return C && (C->isExactlyValue(0.5) || C->isExactlyValue(-0.5));
  };
  for (unsigned I : {0u, 1u}) {
    Value *X = CI.getArgOperand(I), *H = CI.getArgOperand(1 - I);
    auto *C = dyn_cast<IntrinsicInst>(H);
    bool Copysign = C && C->getIntrinsicID() == Intrinsic::copysign &&
                    C->getArgOperand(1) == X && IsHalf(C->getArgOperand(0));
    auto *K = dyn_cast<ConstantFP>(H);
    bool PlusHalf = K && K->isExactlyValue(0.5);
    if (!Copysign && !PlusHalf)
      continue;
    // copysign(0.5, -0) + -0 is -0.5, which truncates to -0 as round(-0)
    if (Copysign || signBitClear(X))
      return B.CreateUnaryIntrinsic(Intrinsic::round, X);
    if (cannotBeOrderedLessThanZero(X, SimplifyQuery(CI.getDataLayout())))
      return B.CreateFAdd(B.CreateUnaryIntrinsic(Intrinsic::round, X),
                          ConstantFP::get(X->getType(), 0.0));
  }
  return nullptr;
}

bool AGXLowerFPEnv::runOnFunction(Function &F) {
  if (skipFunction(F))
    return false;
  const TargetMachine &TM =
      getAnalysis<TargetPassConfig>().getTM<TargetMachine>();
  const auto &ST = TM.getSubtarget<AGXSubtarget>(F);

  SmallVector<IntrinsicInst *, 8> ModeOps;
  SmallVector<ConstrainedFPIntrinsic *, 16> Constrained;
  SmallVector<ConstrainedFPIntrinsic *, 4> Vector;
  for (Instruction &I : instructions(F)) {
    if (auto *CI = dyn_cast<ConstrainedFPIntrinsic>(&I))
      if (CI->getType()->isVectorTy() ||
          (CI->arg_size() && CI->getArgOperand(0)->getType()->isVectorTy()))
        Vector.push_back(CI);
      else
        Constrained.push_back(CI);
    else if (auto *II = dyn_cast<IntrinsicInst>(&I);
             II && (II->getIntrinsicID() == Intrinsic::agx_set_fpmode ||
                    II->getIntrinsicID() == Intrinsic::agx_get_fpmode))
      ModeOps.push_back(II);
  }
  // Vector operations are rounded lane by lane.
  for (ConstrainedFPIntrinsic *CI : Vector) {
    SmallVector<ConstrainedFPIntrinsic *, 4> Lanes = scalarizeConstrained(CI);
    if (Lanes.empty())
      Constrained.push_back(CI);
    else
      Constrained.append(Lanes.begin(), Lanes.end());
  }
  if (ModeOps.empty() && Constrained.empty())
    return false;

  // The mode as a variable, promoted to SSA values.
  bool FloatFlush = flushes(F, APFloat::IEEEsingle());
  bool HalfFlush = flushes(F, APFloat::IEEEhalf());
  uint32_t Initial = RoundNearestEven | (RoundNearestEven << ModeHalfShift) |
                     (FloatFlush ? ModeFloatFlush : 0) |
                     (HalfFlush ? ModeHalfFlush : 0);
  IRBuilder<> Entry(&*F.getEntryBlock().getFirstInsertionPt());
  AllocaInst *Mode = Entry.CreateAlloca(Entry.getInt32Ty());
  Entry.CreateStore(Entry.getInt32(Initial), Mode);
  for (IntrinsicInst *II : ModeOps) {
    IRBuilder<> B(II);
    if (II->getIntrinsicID() == Intrinsic::agx_set_fpmode) {
      B.CreateStore(II->getArgOperand(0), Mode);
    } else {
      Value *V = B.CreateLoad(B.getInt32Ty(), Mode);
      II->replaceAllUsesWith(V);
    }
    II->eraseFromParent();
  }
  // The mode at each constrained intrinsic, kept through the promotion by a
  // freeze.
  DenseMap<ConstrainedFPIntrinsic *, FreezeInst *> ModeAt;
  for (ConstrainedFPIntrinsic *CI : Constrained) {
    IRBuilder<> B(CI);
    ModeAt[CI] = cast<FreezeInst>(B.CreateFreeze(B.CreateLoad(B.getInt32Ty(), Mode)));
  }
  DominatorTree DT(F);
  PromoteMemToReg({Mode}, DT);
  // The mode is usually known: fold the integer arithmetic on it, so that the
  // operations below see constant rounding directions and denormal modes.
  // A loop that sets the mode and restores it (PTX's add.rz of roundf
  // followed by round-to-nearest code) gives its header a phi of the
  // incoming mode and a function of the phi itself; it is the constant when
  // the function gives that constant back.
  const DataLayout &DL = F.getDataLayout();
  for (bool Changed = true; Changed;) {
    Changed = false;
    for (BasicBlock &BB : F)
      for (PHINode &P : make_early_inc_range(BB.phis()))
        if (Constant *C = constantModePhi(P)) {
          P.replaceAllUsesWith(C);
          P.eraseFromParent();
          Changed = true;
        }
    for (Instruction &I : make_early_inc_range(instructions(F))) {
      if (!I.getType()->isIntegerTy() || isa<CallBase>(I) || isa<FreezeInst>(I) ||
          I.mayHaveSideEffects())
        continue;
      if (Constant *C = ConstantFoldInstruction(&I, DL)) {
        I.replaceAllUsesWith(C);
        I.eraseFromParent();
        Changed = true;
      }
    }
  }

  for (ConstrainedFPIntrinsic *CI : Constrained) {
    FreezeInst *Fr = ModeAt[CI];
    Value *Env = Fr->getOperand(0);
    IRBuilder<> B(CI);
    // The rounding of the result's format and the denormal mode of the
    // operands' format.
    Type *ResTy = CI->getType()->getScalarType();
    Type *OpTy = CI->getArgOperand(0)->getType()->getScalarType();
    bool ResHalf = !ResTy->isFloatTy();
    Value *Rounding;
    if (std::optional<RoundingMode> RM = CI->getRoundingMode();
        RM && *RM != RoundingMode::Dynamic)
      Rounding = B.getInt32(roundingCode(*RM));
    else
      Rounding = B.CreateAnd(ResHalf ? B.CreateLShr(Env, ModeHalfShift) : Env, 3);
    if (Value *R = lowerRoundf(*CI, Rounding, B)) {
      R->takeName(CI);
      CI->replaceAllUsesWith(R);
      CI->eraseFromParent();
      continue;
    }
    bool HasFPOperand = OpTy->isFloatingPointTy();
    Type *FlushTy = HasFPOperand ? OpTy : ResTy;
    bool FlushFloat = FlushTy->isFloatTy();
    Value *Flush = B.CreateICmpNE(
        B.CreateAnd(Env, FlushFloat ? ModeFloatFlush : ModeHalfFlush),
        B.getInt32(0));
    bool Default = FlushFloat ? FloatFlush : HalfFlush;
    bool KnownDefault = isa<ConstantInt>(Flush) &&
                        cast<ConstantInt>(Flush)->isOne() == Default;
    bool Mismatch = !KnownDefault &&
                    (FlushTy->isFloatTy() || FlushTy->isHalfTy()) &&
                    !CI->getType()->isVectorTy();
    SoftFloat SF(B);
    bool Nearest = isa<ConstantInt>(Rounding) &&
                   cast<ConstantInt>(Rounding)->getZExtValue() == RoundNearestEven;
    bool Double = ResTy->isDoubleTy() || OpTy->isDoubleTy();
    // Directed rounding is computed in software, and the half precision ALU
    // keeps denormals (AGXCodeGenPrepare flushes plain half operations, which
    // these become only here): in a function that flushes them, flush the
    // operands and the result explicitly.
    if (!Mismatch && KnownDefault && Default && !Double &&
        (FlushTy->isHalfTy() || (FlushTy->isFloatTy() && !Nearest)) &&
        !CI->getType()->isVectorTy()) {
      Mismatch = true;
      Flush = B.getTrue();
    }
    // A denormal mode that differs from the function's: flush the operands
    // explicitly (and the result below).
    if (Mismatch)
      for (unsigned I = 0, E = CI->getNonMetadataArgCount(); I < E; ++I)
        if (CI->getArgOperand(I)->getType() == FlushTy)
          CI->setArgOperand(I, B.CreateSelect(Flush,
                                              SF.flushDenormal(CI->getArgOperand(I)),
                                              CI->getArgOperand(I)));

    Value *R = Nearest || Double
                   ? nullptr
                   : lowerRounded(CI, Rounding, ST.hasCanonicalNaN());
    if (!R) {
      B.SetInsertPoint(CI);
      R = lowerToPlain(CI, B);
      // Double precision is computed in software in any rounding direction.
      if (Double && !Nearest)
        if (auto *RI = dyn_cast_or_null<Instruction>(R))
          if (Value *D = AGX::lowerDoubleArithmetic(*RI, Rounding,
                                                    ST.hasCanonicalNaN()))
            R = D;
    }
    if (!R)
      continue;
    if (Mismatch) {
      if (auto *RI = dyn_cast<Instruction>(R))
        RI->setMetadata(IEEETag, MDNode::get(F.getContext(), {}));
      if (R->getType() == FlushTy) {
        B.SetInsertPoint(CI);
        R = B.CreateSelect(Flush, SF.flushDenormal(R), R);
      }
    }
    R->takeName(CI);
    CI->replaceAllUsesWith(R);
    CI->eraseFromParent();
  }
  for (auto &[CI, Fr] : ModeAt) {
    Fr->replaceAllUsesWith(Fr->getOperand(0));
    Fr->eraseFromParent();
  }
  return true;
}
