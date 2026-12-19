//===- BitcodeEncoding.h - AIR bitstream encoding helpers -------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Header-only helpers that map LLVM IR enums to the small integer codes the
/// AIR bitstream expects in INST_BINOP, INST_CAST and MODULE_GLOBAL records.
/// Kept inline because every helper is hot in the FunctionWriter inner loop
/// and the mapping is fixed by the Apple bitcode reader rather than by LLVM
/// (so the values cannot share LLVM's own `Bitcode/LLVMBitCodes.h` constants).
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_AIR_AIRWRITER_BITCODEENCODING_H
#define LLVM_LIB_TARGET_AIR_AIRWRITER_BITCODEENCODING_H

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Bitstream/BitstreamWriter.h"
#include "llvm/IR/GlobalValue.h"
#include "llvm/IR/Instruction.h"
#include "llvm/IR/Operator.h"
#include <optional>

namespace llvm {
namespace metal {

/// Map an LLVM `Instruction::BinaryOps` opcode to the AIR INST_BINOP code.
/// Unknown opcodes return 0 (Add) because the bitstream record requires a
/// value; callers should pre-filter unsupported binops before reaching here.
inline unsigned encodeBinop(unsigned Op) {
  using namespace llvm;
  switch (Op) {
  case Instruction::Add:
  case Instruction::FAdd:
    return 0;
  case Instruction::Sub:
  case Instruction::FSub:
    return 1;
  case Instruction::Mul:
  case Instruction::FMul:
    return 2;
  case Instruction::UDiv:
    return 3;
  case Instruction::SDiv:
  case Instruction::FDiv:
    return 4;
  case Instruction::URem:
    return 5;
  case Instruction::SRem:
  case Instruction::FRem:
    return 6;
  case Instruction::Shl:
    return 7;
  case Instruction::LShr:
    return 8;
  case Instruction::AShr:
    return 9;
  case Instruction::And:
    return 10;
  case Instruction::Or:
    return 11;
  case Instruction::Xor:
    return 12;
  default:
    return 0;
  }
}

/// Map an LLVM `Instruction::CastOps` opcode to the AIR INST_CAST code.
/// See `encodeBinop` for the fallback rationale.
inline unsigned encodeCast(unsigned Op) {
  using namespace llvm;
  switch (Op) {
  case Instruction::Trunc:
    return 0;
  case Instruction::ZExt:
    return 1;
  case Instruction::SExt:
    return 2;
  case Instruction::FPToUI:
    return 3;
  case Instruction::FPToSI:
    return 4;
  case Instruction::UIToFP:
    return 5;
  case Instruction::SIToFP:
    return 6;
  case Instruction::FPTrunc:
    return 7;
  case Instruction::FPExt:
    return 8;
  case Instruction::PtrToInt:
    return 9;
  case Instruction::IntToPtr:
    return 10;
  case Instruction::BitCast:
    return 11;
  case Instruction::AddrSpaceCast:
    return 12;
  default:
    return 0;
  }
}

/// Map an LLVM `GlobalValue::LinkageTypes` enumerator to the AIR
/// MODULE_GLOBAL linkage field. Only the linkages the Triton frontend emits
/// are listed; anything else collapses to External so the metallib loads.
inline unsigned encodeLinkage(llvm::GlobalValue::LinkageTypes L) {
  using namespace llvm;
  switch (L) {
  case GlobalValue::ExternalLinkage:
    return 0;
  case GlobalValue::WeakAnyLinkage:
    return 1;
  case GlobalValue::InternalLinkage:
    return 3;
  case GlobalValue::PrivateLinkage:
    return 9;
  default:
    return 0;
  }
}

/// The optional flags operand of an integer INST_BINOP: nuw (bit 0) and nsw
/// (bit 1) of add / sub / mul / shl, exact (bit 0) of the divisions and right
/// shifts, as every LLVM bitcode reader decodes them. (An or's disjoint, a
/// newer flag in the same bit, is left out: older readers would not know it.)
inline uint64_t encodeIntegerFlags(const llvm::Instruction &I) {
  uint64_t Flags = 0;
  if (const auto *OBO = llvm::dyn_cast<llvm::OverflowingBinaryOperator>(&I)) {
    if (OBO->hasNoUnsignedWrap())
      Flags |= 1 << 0;
    if (OBO->hasNoSignedWrap())
      Flags |= 1 << 1;
  } else if (const auto *PEO =
                 llvm::dyn_cast<llvm::PossiblyExactOperator>(&I)) {
    if (PEO->isExact())
      Flags |= 1 << 0;
  }
  return Flags;
}

/// The fast-math flags operand of a floating-point INST_BINOP or INST_CMP2,
/// in LLVM's bitcode encoding: nnan 1 << 1, ninf 1 << 2, nsz 1 << 3, arcp
/// 1 << 4, contract 1 << 5, afn 1 << 6, reassoc 1 << 7, and with all of them
/// also the legacy "unsafe algebra" bit 0 that readers before reassoc read as
/// fast (Apple's own AIR marks fast operations so).
inline uint64_t encodeFastMathFlags(const llvm::Instruction &I) {
  if (!llvm::isa<llvm::FPMathOperator>(&I))
    return 0;
  llvm::FastMathFlags FMF = I.getFastMathFlags();
  uint64_t Flags = 0;
  if (FMF.noNaNs())
    Flags |= 1 << 1;
  if (FMF.noInfs())
    Flags |= 1 << 2;
  if (FMF.noSignedZeros())
    Flags |= 1 << 3;
  if (FMF.allowReciprocal())
    Flags |= 1 << 4;
  if (FMF.allowContract())
    Flags |= 1 << 5;
  if (FMF.approxFunc())
    Flags |= 1 << 6;
  if (FMF.allowReassoc())
    Flags |= 1 << 7;
  if (FMF.isFast())
    Flags |= 1 << 0;
  return Flags;
}

/// Emit a string (e.g. a symbol name) as a single bitstream record under
/// `Code`, one VBR-encoded character per operand, after the operand `Prefix`
/// if one is given (the ID a name is of).
inline void emitString(llvm::BitstreamWriter &W, unsigned Code,
                       llvm::StringRef S,
                       std::optional<uint64_t> Prefix = std::nullopt) {
  llvm::SmallVector<uint64_t, 64> V;
  if (Prefix)
    V.push_back(*Prefix);
  for (char C : S)
    V.push_back((uint64_t)(unsigned char)C);
  W.EmitRecord(Code, V);
}

} // namespace metal
} // namespace llvm

#endif // LLVM_LIB_TARGET_AIR_AIRWRITER_BITCODEENCODING_H
