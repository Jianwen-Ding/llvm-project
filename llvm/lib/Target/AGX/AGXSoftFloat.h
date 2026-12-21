//===- AGXSoftFloat.h - Soft floating point definitions ---------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// What AGXStrictFP (binary32 and binary16 in integer arithmetic) and
// AGXSoftF64 (binary64) share: the formats, the rounding directions and the
// unpacked value they compute with.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_AGX_AGXSOFTFLOAT_H
#define LLVM_LIB_TARGET_AGX_AGXSOFTFLOAT_H

#include <cstdint>

namespace llvm {
class Value;

namespace AGX {
namespace softfp {

/// A binary interchange format.
struct Format {
  unsigned Precision; // significand bits, including the implicit one
  int Bias;
  unsigned Width;
  int minLSB() const { return 2 - Bias - int(Precision); }
  uint64_t expMask() const { return 2 * Bias + 1; }
  uint64_t fracMask() const { return (uint64_t(1) << (Precision - 1)) - 1; }
  uint64_t infBits() const { return expMask() << (Precision - 1); }
  uint64_t signBit() const { return uint64_t(1) << (Width - 1); }
  uint64_t maxFinite() const { return infBits() - 1; }
  uint64_t quietBit() const { return uint64_t(1) << (Precision - 2); }
};
constexpr Format Binary64 = {53, 1023, 64};
constexpr Format Binary32 = {24, 127, 32};
constexpr Format Binary16 = {11, 15, 16};
constexpr Format BFloat16 = {8, 127, 16};

/// Rounding directions, numbered like FLT_ROUNDS and llvm.get.rounding.
enum RoundingCode : uint32_t {
  RoundTowardZero = 0,
  RoundNearestEven = 1,
  RoundUp = 2,
  RoundDown = 3,
};

/// sign * M * 2^E: Sign is i1, M is i64 (i128 for a binary64 product) and E
/// is i32.
struct Term {
  Value *Sign;
  Value *M;
  Value *E;
};

} // namespace softfp
} // namespace AGX
} // namespace llvm

#endif // LLVM_LIB_TARGET_AGX_AGXSOFTFLOAT_H
