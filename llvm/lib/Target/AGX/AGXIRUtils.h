//===- AGXIRUtils.h - IR helpers shared by the AGX IR passes ----*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_AGX_AGXIRUTILS_H
#define LLVM_LIB_TARGET_AGX_AGXIRUTILS_H

#include "llvm/ADT/Twine.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/ValueHandle.h"
#include "llvm/Transforms/Utils/ValueMapper.h"
#include <optional>

namespace llvm {
class DominatorTree;
class IRBuilderBase;
class Loop;
class LoopInfo;

namespace AGX {

/// Whether I is a simple (not volatile, not atomic) load of device memory.
bool isSimpleDeviceLoad(const Instruction &I);

/// Whether V is, or is computed from, a thread position (an llvm.agx.thread.*
/// call within 12 operands of it).
bool dependsOnThreadPosition(const Value *V);

/// An integer min or max of A and B: the intrinsic, or a select of the
/// operands of its compare (select (icmp ugt a, b), a, b is umax(a, b); with
/// the operands swapped, umin).
std::optional<AtomicRMWInst::BinOp> matchIntMinMax(Value *N, Value *&A,
                                                   Value *&B);

/// Versions L on Unsafe: a copy of L as it was runs where it is true, L itself
/// where it is false. L is in simplify form, with one exiting block and one
/// exit block, in LCSSA form. The copy's blocks are named after Tag.
void versionLoopOn(Loop *L, Value *Unsafe, const Twine &Tag, LoopInfo &LI,
                   DominatorTree &DT);

/// Whether ID is one of the llvm.agx.{simd,quad}.shuffle* intrinsics (a lane
/// reading another lane's value).
bool isShuffleIntrinsic(Intrinsic::ID ID);

/// Whether ID reads a value that is the same in every thread of a
/// threadgroup: llvm.agx.threadgroup.position.in.grid.*,
/// llvm.agx.threads.per.threadgroup.* or llvm.agx.threadgroups.per.grid.*.
bool isThreadgroupUniformIntrinsic(Intrinsic::ID ID);

/// Gives F the parameters Params with the attributes ParamAttrs: a new
/// function with F's name, attributes, metadata and body, inserted before F.
/// F is left empty for the caller to rewire its arguments and erase.
Function *recreateWithParams(Function &F, ArrayRef<Type *> Params,
                             ArrayRef<AttributeSet> ParamAttrs);

/// Whether I is a simple (not volatile, not atomic) store to device memory.
bool isSimpleDeviceStore(const Instruction &I);

/// Whether I is a convergent call (a SIMD-group operation, a barrier).
bool isConvergentCall(const Instruction &I);

/// Whether I may write memory or order it: a store, an atomic, a fence, a
/// call that may write, a volatile or atomic load.
bool mayWriteOrOrderMemory(const Instruction &I);

/// Arithmetic that may run earlier, unguarded or twice: no phi, no
/// terminator, no memory access, no side effect, no call but an intrinsic
/// that is not convergent, no integer division (which may trap).
bool isPureArithmetic(const Instruction &I);

/// The innermost loops of LI, in preorder.
SmallVector<Loop *, 8> innermostLoops(const LoopInfo &LI);

/// Whether Cond holds for every active thread of the SIMD-group: a ballot of
/// it equal to a ballot of true. Ballot, if asked for, is Cond's ballot.
Value *createSimdGroupAll(IRBuilderBase &B, Value *Cond,
                          CallInst **Ballot = nullptr);

/// Clones L for a versioning check: L's preheader is split before its
/// terminator (the new block, named PHName, is L's preheader now) and a copy
/// of L with a preheader of its own goes in front of it, its blocks (in
/// Blocks, the preheader first) named after Suffix and its values in VMap.
/// L has one exiting block and one exit block and is in LCSSA form: the exit
/// block's phis take the copy's values too. The block that was the preheader
/// still branches to L alone (the caller makes it choose), and the dominator
/// tree is the caller's to update for that. Returns the copy.
Loop *cloneLoopForVersioning(Loop *L, const Twine &PHName, const Twine &Suffix,
                             ValueToValueMapTy &VMap,
                             SmallVectorImpl<BasicBlock *> &Blocks,
                             LoopInfo &LI, DominatorTree &DT);

/// Orig and its clone Copy (VMap's) both branch to Join: each value of Orig
/// used outside it becomes a phi in Join, named after it with Suffix, of the
/// value and its copy.
void joinCopies(BasicBlock *Orig, BasicBlock *Copy, BasicBlock *Join,
                ValueToValueMapTy &VMap, const Twine &Suffix);

/// While it lives, F's special register reads carry their ranges as range
/// attributes (with ForAnalysis, the kernel's upper bounds and the known
/// grid's too), for an analysis in a ScalarEvolution of the caller's own;
/// taken off again at its end, since codegen leaves those bounds out.
/// Replaces I by V, which takes its name, and erases I.
void replaceAndErase(Instruction *I, Value *V);

class ScopedAnalysisRanges {
  SmallVector<WeakVH, 8> Calls;

public:
  explicit ScopedAnalysisRanges(Function &F, bool ForAnalysis = true);
  ~ScopedAnalysisRanges();
  /// The calls that were given a range.
  ArrayRef<WeakVH> calls() const { return Calls; }
};

/// The pointer operand of a load, store, atomicrmw or cmpxchg, or null for
/// any other instruction (llvm::getPointerOperand knows no atomic ones).
inline Value *memoryPointerOperand(Instruction *I) {
  if (Value *P = getLoadStorePointerOperand(I))
    return P;
  if (auto *RMW = dyn_cast<AtomicRMWInst>(I))
    return RMW->getPointerOperand();
  if (auto *CX = dyn_cast<AtomicCmpXchgInst>(I))
    return CX->getPointerOperand();
  return nullptr;
}

} // namespace AGX
} // namespace llvm

#endif // LLVM_LIB_TARGET_AGX_AGXIRUTILS_H
