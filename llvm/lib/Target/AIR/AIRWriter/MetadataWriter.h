//===- MetadataWriter.h - AIR metadata-block writer -------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_AIR_AIRWRITER_METADATAWRITER_H
#define LLVM_LIB_TARGET_AIR_AIRWRITER_METADATAWRITER_H

#include "ValueEnumerator.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/IR/Metadata.h"
#include "llvm/Support/CommandLine.h"
#include <optional>
#include <vector>

namespace llvm {
class BitstreamWriter;
namespace metal {

// Metadata ID assignment: strings first, then values, then nodes.
struct MetadataEnumerator {
  std::vector<StringRef> strings;
  DenseMap<const MDString *, unsigned> stringMap;

  struct ValEntry {
    unsigned typeIdx;
    unsigned valueID;
  };
  std::vector<ValEntry> values;
  DenseMap<const ValueAsMetadata *, unsigned> valueMap;

  std::vector<const MDNode *> nodes;
  DenseMap<const MDNode *, unsigned> nodeMap;

  // Also walks instruction-attached metadata across every function so
  // alias.scope / noalias / tbaa MDNodes get IDs.
  void collect(Module &M, ValueEnumerator &E);
  void visitNode(const MDNode *N, ValueEnumerator &E);
  /// A metadata operand of a call (or of a node): its ID.
  void visitOperand(const Metadata *Op, ValueEnumerator &E);
  uint64_t operandID(const Metadata *Op) const;
  /// Whether Op has an ID; operandID(Op) - 1 is then its metadata ID, which
  /// a call argument of metadata type is written as.
  bool hasID(const Metadata *Op) const;

  // Global metadata ID of an MDNode (matches reader's MetadataList index):
  // strings first, then values, then nodes.
  unsigned globalMDID(const MDNode *N) const {
    return strings.size() + values.size() + nodeMap.lookup(N);
  }
};

extern llvm::cl::opt<bool> AIRSkipDeviceChecks;
extern llvm::cl::opt<bool> AIRSkipPointerRepairs;
extern llvm::cl::opt<bool> AIRVerifyWritten;

/// The ID in the file of a metadata kind, if the file has that kind.
std::optional<unsigned> airMetadataKind(StringRef Name);

/// Drops the attachments of kinds the file does not have (the hints for other
/// consumers of AIR, such as agx.atomic.ordering, which Metal does not read).
void dropMetadataOutsideAIRKinds(Module &M);

// The writers of the module's blocks (TypeTableWriter.cpp, ConstantsWriter.cpp,
// MetadataWriter.cpp, FunctionWriter.cpp).
void emitTypeBlock(BitstreamWriter &W, ValueEnumerator &E);
void emitConstantsBlock(
    BitstreamWriter &W, ValueEnumerator &E,
    ArrayRef<const Constant *> Constants, unsigned CodeSize,
    const DenseMap<const Constant *, unsigned> *PoisonPtrTypeIdx = nullptr);
void emitMetadataKindBlock(BitstreamWriter &W);
void emitMetadataBlock(BitstreamWriter &W, Module &M, ValueEnumerator &E,
                       MetadataEnumerator &MD);
void emitOperandBundleTagsBlock(BitstreamWriter &W);
void emitSinglethreadBlock(BitstreamWriter &W);
void emitFunctionBlock(BitstreamWriter &W, const Function &F,
                       ValueEnumerator &E, const MetadataEnumerator &MD);

} // namespace metal
} // namespace llvm

#endif
