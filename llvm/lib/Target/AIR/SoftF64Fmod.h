//===- SoftF64Fmod.h - fmod on the bits of doubles --------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The parts of an fmod of i64 double bit patterns that AIREmulateF64 (for
// Metal) and AGXSoftF64 (for AGX) share: both handle the special operands
// their own way and leave the finite ones to the remainder loop here.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_AIR_SOFTF64FMOD_H
#define LLVM_LIB_TARGET_AIR_SOFTF64FMOD_H

#include "llvm/IR/IRBuilder.h"
#include <utility>

namespace llvm {
namespace softf64 {

/// The significand of 53 bits of the finite nonzero magnitude V and its
/// exponent (a denormal's 1 - s, s the shift normalizing it).
inline std::pair<Value *, Value *> splitMagnitude(IRBuilder<> &B, Value *V) {
  Type *I32 = B.getInt32Ty(), *I64 = B.getInt64Ty();
  auto K = [&](uint64_t C) { return ConstantInt::get(I64, C); };
  const uint64_t Frac = (1ull << 52) - 1, One = 1ull << 52;
  Value *E = B.CreateTrunc(B.CreateLShr(V, 52), I32);
  Value *Denormal = B.CreateICmpEQ(E, B.getInt32(0));
  Value *S = B.CreateSub(
      B.CreateTrunc(B.CreateBinaryIntrinsic(Intrinsic::ctlz, V, B.getTrue()),
                    I32),
      B.getInt32(11));
  Value *M = B.CreateSelect(Denormal, B.CreateShl(V, B.CreateZExt(S, I64)),
                            B.CreateOr(B.CreateAnd(V, K(Frac)), K(One)));
  return {M, B.CreateSelect(Denormal, B.CreateSub(B.getInt32(1), S), E)};
}

/// The remainder of the significands MX and MY (split by splitMagnitude, a's
/// exponent N0 above b's EY) by shifted subtraction in the empty blocks Loop
/// (entered from Pre) and Tail, then normalized at b's exponent with a's sign
/// SX. Tail branches to Join; returns the result, defined in Tail.
inline Value *fmodLoop(BasicBlock *Pre, BasicBlock *Loop, BasicBlock *Tail,
                       BasicBlock *Join, Value *N0, Value *MX, Value *MY,
                       Value *EY, Value *SX) {
  IRBuilder<> B(Loop);
  Type *I32 = B.getInt32Ty(), *I64 = B.getInt64Ty();
  auto K = [&](uint64_t C) { return ConstantInt::get(I64, C); };
  PHINode *N = B.CreatePHI(I32, 2);
  PHINode *M = B.CreatePHI(I64, 2);
  N->addIncoming(N0, Pre);
  M->addIncoming(MX, Pre);
  Value *D = B.CreateSub(M, MY);
  Value *R = B.CreateSelect(B.CreateICmpSGE(D, K(0)), D, M);
  N->addIncoming(B.CreateSub(N, B.getInt32(1)), Loop);
  M->addIncoming(B.CreateShl(R, K(1)), Loop);
  B.CreateCondBr(B.CreateICmpEQ(N, B.getInt32(0)), Tail, Loop);

  // r below 2^53 at b's exponent: normalized (r = 0 is a signed zero).
  B.SetInsertPoint(Tail);
  Value *Z = B.CreateTrunc(
      B.CreateBinaryIntrinsic(Intrinsic::ctlz, R, B.getFalse()), I32);
  Value *S = B.CreateSub(Z, B.getInt32(11));
  Value *E = B.CreateSub(EY, S);
  Value *RN = B.CreateShl(R, B.CreateZExt(S, I64));
  Value *Normal = B.CreateOr(B.CreateAnd(RN, K((1ull << 52) - 1)),
                             B.CreateShl(B.CreateZExt(E, I64), K(52)));
  Value *Denormal =
      B.CreateLShr(RN, B.CreateZExt(B.CreateSub(B.getInt32(1), E), I64));
  Value *Bits =
      B.CreateSelect(B.CreateICmpSGT(E, B.getInt32(0)), Normal, Denormal);
  Bits = B.CreateSelect(B.CreateICmpEQ(R, K(0)), K(0), Bits);
  Value *Result = B.CreateOr(Bits, SX);
  B.CreateBr(Join);
  return Result;
}

} // namespace softf64
} // namespace llvm

#endif // LLVM_LIB_TARGET_AIR_SOFTF64FMOD_H
