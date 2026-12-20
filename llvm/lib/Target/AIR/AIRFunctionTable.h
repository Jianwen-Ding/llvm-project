//===- AIRFunctionTable.h - A row of the AIR function table -----*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The row of the table that -gen-searchable-tables makes of
// AIRIntrinsicMappings.td, for the AIR target (LLVM intrinsics to AIR
// functions) and the AGX target (AIR functions back to intrinsics).
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_AIR_AIRFUNCTIONTABLE_H
#define LLVM_LIB_TARGET_AIR_AIRFUNCTIONTABLE_H

#include "llvm/ADT/StringTable.h"
#include <cstdint>

namespace llvm {
// Layout must match the struct emitted by -gen-searchable-tables for the
// AIRFunction class in AIRIntrinsicMappings.td.
struct AIRFunction {
  StringTable::Offset LLVMName;
  StringTable::Offset AIRName;
  uint8_t Signedness;
  bool HasFast;
  uint8_t NumArgs;
  bool Invertible;
};
} // namespace llvm

#endif // LLVM_LIB_TARGET_AIR_AIRFUNCTIONTABLE_H
