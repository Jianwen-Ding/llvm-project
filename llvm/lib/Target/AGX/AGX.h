//===-- AGX.h - Top-level interface for AGX ---------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Entry points of the AGX code generator passes.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_AGX_AGX_H
#define LLVM_LIB_TARGET_AGX_AGX_H

#include <optional>
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/CodeGen/MachineMemOperand.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/IntrinsicsAGX.h"
#include "llvm/IR/PassManager.h"
#include "llvm/IR/ValueHandle.h"
#include "llvm/Pass.h"

namespace llvm {
class BasicBlock;
class DominatorTree;
class Loop;
class LoopInfo;
class Function;
class MachineInstr;
class SCEV;
class ScalarEvolution;
/// The most 32-bit registers that F's IR values hold at once (SSA liveness,
/// each value by its size): an estimate of its register pressure before
/// instruction selection.
unsigned agxEstimatePressure(const Function &F);

class AGXTargetMachine;
class ScheduleDAGMutation;
class ScheduleDAGMI;
struct MachineSchedContext;
class FunctionPass;
class IRBuilderBase;
class Module;
class ModulePass;
class PassRegistry;

bool agxExperimentalLeafCallsEnabled();

// IR passes.
ModulePass *createAGXAlwaysInlinePass();
ModulePass *createAGXGlobalDataArgsPass();
ModulePass *createAGXLowerAIRPass(const AGXTargetMachine *TM);
ModulePass *createAGXPromoteKernelArgsPass();
ModulePass *createAGXCheckedAccessesPass(const AGXTargetMachine *TM);
FunctionPass *createAGXCodeGenPreparePass();
FunctionPass *createAGXUnifyExitsPass();
FunctionPass *createAGXStrictFPPass();
FunctionPass *createAGXLowerFPEnvPass();
FunctionPass *createAGXSoftF64Pass();
FunctionPass *createAGXExpandWideAtomicsPass(const AGXTargetMachine *TM = nullptr);
FunctionPass *createAGXAnnotateControlFlowPass();
FunctionPass *createAGXSinkAddressesPass();
FunctionPass *createAGXRareFallbacksPass();
FunctionPass *createAGXThreadgroupAddressesPass();
FunctionPass *createAGXHoistGuardedLoadsPass();
FunctionPass *createAGXAliasVersioningPass();
FunctionPass *createAGXWideIndexVersioningPass();
FunctionPass *createAGXClusterLoopLoadsPass();
FunctionPass *createAGXPipelineLoopLoadsPass();
FunctionPass *createAGXRerollDoubleLoopsPass();
FunctionPass *createAGXAtomicLoadVersioningPass();
FunctionPass *createAGXBatchGuardedLoadsPass();
FunctionPass *createAGXAlignmentVersioningPass();
FunctionPass *createAGXNarrowInductionsPass();
FunctionPass *createAGXSplitWideAccumulatorsPass();
FunctionPass *createAGXWordCounterVersioningPass();
FunctionPass *createAGXWordIndicesPass();
FunctionPass *createAGXSpecialRegisterRangesPass();
namespace AGX {
/// MachineMemOperand flag of a device load whose lanes are at least 32 bytes
/// apart (each lane its own sector: AGXISelLowering's laneByteStride)
constexpr MachineMemOperand::Flags MOScattered = MachineMemOperand::MOTargetFlag1;
/// MachineMemOperand flag of a device load issued a loop trip ahead of its
/// readers (AGXPipelineLoopLoads' !agx.load.ahead), which the scheduler keeps
/// ahead of the trip's work
constexpr MachineMemOperand::Flags MOAhead = MachineMemOperand::MOTargetFlag2;
} // namespace AGX

namespace AGX {
/// Whether wide constants go to preloaded uniforms (-agx-uniform-constants):
/// then they hold no general purpose registers.
bool uniformConstantsEnabled();
/// Whether x & (2^k - 1) is an and with the mask in a uniform where the
/// constants are (-agx-low-mask-and-uniform), not a bfeil.
bool lowMaskAndInUniforms();
/// Whether a 16-bit field under the clear bits of a constant is one bfeil
/// with that base (-agx-field-base-16).
bool fieldBase16();
/// Whether x & m under the clear bits of a constant is one bfeil as well.
bool fieldBaseAnd();
/// Whether x >> 31 (logical) is a compare-select of x < 0, not a bfeil
/// (-agx-sign-bit-compares).
bool signBitCompares();
/// Whether x << 16 is x's low half under a zero half, not a bfi
/// (-agx-shl16-halves).
bool shl16Halves();
/// Whether x >> 31 (arithmetic) is a compare-select of x < 0 with a uniform
/// -1, with -agx-uniform-constants (-agx-sign-splat-compares).
bool signSplatCompares();
/// Gives the special register reads of F their range return attributes (see
/// AGXSpecialRegisterRanges.cpp), and lists the calls it gave one in Added.
/// With ForAnalysis (ranges the caller takes off again), also the kernel's
/// upper bounds and the known grid's, which codegen itself leaves out.
bool addSpecialRegisterRanges(Function &F,
                              SmallVectorImpl<WeakVH> *Added = nullptr,
                              bool ForAnalysis = false);
/// Whether no use of \p I's value depends on the sign of a zero
/// (AGXCodeGenPrepare's ZeroSignFree, which makes a float min / max nsz,
/// one instruction: L15-E389), without the special registers' ranges.
bool zeroSignFreeValue(Instruction &I);
/// The extent of the grid position an intrinsic reads that the kernel's known
/// grid gives (agx-threads-per-grid, agx-threadgroups-per-grid), if any.
std::optional<uint64_t> knownGridExtent(const Function &F, unsigned IntrinsicID);
/// The extent a position read is below: the known grid's or the kernel's
/// agx-upper-bounds (AGXSpecialRegisterRanges, L15-E391).
std::optional<uint64_t> knownUpperBound(const Function &F, unsigned IntrinsicID);
/// An upper bound on an integer SCEV's value from constants, positions, sums,
/// products, extensions, truncations, minimums and bounded recurrences
/// (AGXNarrowInductions' upperBound), as a 128-bit APInt.
/// AGXCodeGenPrepare's narrowing of 64-bit trees below 2^32 to 32 bits
/// (L15-E405), which AGXNarrowInductions runs again once the counters are
/// narrowed (L15-E426).
bool narrowBoundedI64(Function &F);
/// nuw / nsw on shifts and multiplies of bounded positions (-agx-bounded-position-flags).
bool boundedPositionFlags(Function &F);
std::optional<APInt> scevUpperBound(const SCEV *S, ScalarEvolution &SE,
                                    const Function &F);

/// Whether ID reads another lane's value of its first operand: a SIMD-group
/// or quad-group shuffle.
inline bool isLaneShuffle(Intrinsic::ID ID) {
  switch (ID) {
  case Intrinsic::agx_simd_shuffle:
  case Intrinsic::agx_simd_shuffle_xor:
  case Intrinsic::agx_simd_shuffle_up:
  case Intrinsic::agx_simd_shuffle_down:
  case Intrinsic::agx_simd_shuffle_rotate_up:
  case Intrinsic::agx_quad_shuffle:
  case Intrinsic::agx_quad_shuffle_xor:
  case Intrinsic::agx_quad_shuffle_up:
  case Intrinsic::agx_quad_shuffle_down:
  case Intrinsic::agx_quad_shuffle_rotate_up:
    return true;
  default:
    return false;
  }
}
/// Whether I is a simple (not volatile, not atomic) load of device memory.
bool isSimpleDeviceLoad(const Instruction &I);
/// A float fused or unfused multiply-add.
inline bool isFMA(Intrinsic::ID ID) {
  return ID == Intrinsic::fma || ID == Intrinsic::fmuladd;
}
/// A float minimum or maximum of any kind.
inline bool isFloatMinMax(Intrinsic::ID ID) {
  switch (ID) {
  case Intrinsic::minnum:
  case Intrinsic::maxnum:
  case Intrinsic::minimum:
  case Intrinsic::maximum:
  case Intrinsic::minimumnum:
  case Intrinsic::maximumnum:
    return true;
  default:
    return false;
  }
}
/// A rounding of a float to an integral value.
inline bool isRoundingIntrinsic(Intrinsic::ID ID) {
  switch (ID) {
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
/// Replaces I by R, which takes its name.
inline void replaceAndErase(Instruction *I, Value *R) {
  R->takeName(I);
  I->replaceAllUsesWith(R);
  I->eraseFromParent();
}
inline void replaceAndErase(Instruction &I, Value *R) { replaceAndErase(&I, R); }
/// Whether P's value is computed (within 12 operands) from a read of the
/// thread's position (llvm.agx.thread.*).
bool dependsOnThread(const Value *P);
/// An integer min or max of A and B: the intrinsic, or a select of the
/// operands of its compare.
std::optional<AtomicRMWInst::BinOp> matchIntMinMax(Value *N, Value *&A,
                                                   Value *&B);
/// Versions L on Unsafe: a copy of L (its blocks named with Tag) runs where
/// it is true, L itself where it is false. L is in simplify form, with one
/// exiting block, in LCSSA form.
void versionLoopOn(Loop *L, Value *Unsafe, StringRef Tag, LoopInfo &LI,
                   DominatorTree &DT);
/// Takes off the range attributes addSpecialRegisterRanges listed in Added.
inline void removeSpecialRegisterRanges(ArrayRef<WeakVH> Added) {
  for (const WeakVH &V : Added)
    if (auto *CI = dyn_cast_or_null<CallBase>(V))
      CI->removeRetAttr(Attribute::Range);
}
} // namespace AGX
FunctionPass *createAGXVectorAccessesPass(bool BeforeVectorizer);
FunctionPass *createAGXLowerGenericAddressesPass();

// Replaces recursive functions by state machines over an explicit stack
// (AGXLowerRecursion.cpp).
bool lowerAGXRecursion(Module &M);

// Instruction selection.
FunctionPass *createAGXISelDag(AGXTargetMachine &TM);

// Machine passes.
FunctionPass *createAGXFoldOperandsPass();
FunctionPass *createAGXLoadLanesLivePass();
FunctionPass *createAGXInvariantHalvesPass();
FunctionPass *createAGXPairedHalfBitopsPass();
FunctionPass *createAGXAdvancePointersPass();
FunctionPass *createAGXHoistReloadsPass();
FunctionPass *createAGXUniformConstantsPass();
FunctionPass *createAGXHoistFromElseFlowPass();
FunctionPass *createAGXSinkRematPass();
FunctionPass *createAGXLowerControlFlowPass();
FunctionPass *createAGXInsertWaitsPass();
FunctionPass *createAGXColdRegionsPass();

// Machine scheduler: keeps runs of memory accesses of one kind together.
std::unique_ptr<ScheduleDAGMutation> createAGXMemClusterMutation();
/// Whether MI is a device load (one of AGXMemCluster's kinds).
bool isAGXDeviceLoad(const MachineInstr &MI);
/// Whether a 4-byte aligned <8 x half> / <8 x i16> device load in BB is one
/// 16-byte access (L15-E585, E590), and such a store (L15-E591).
bool agxWideHalfLoadBlock(const BasicBlock &BB);
/// And a 4-byte aligned <16 x i8> (L15-E596).
bool agxWideByteLoadBlock(const BasicBlock &BB);
bool agxWideHalfStores();
/// The post-RA machine scheduler: AGXMemClusterMutation, and cluster members
/// kept together ahead of latency stalls.
ScheduleDAGMI *createAGXPostRAScheduler(MachineSchedContext *C);

void initializeAGXAlwaysInlinePass(PassRegistry &);
void initializeAGXLowerAIRLegacyPass(PassRegistry &);
void initializeAGXPromoteKernelArgsPass(PassRegistry &);
void initializeAGXCheckedAccessesPass(PassRegistry &);
void initializeAGXCodeGenPreparePass(PassRegistry &);
void initializeAGXStrictFPPass(PassRegistry &);
void initializeAGXLowerFPEnvPass(PassRegistry &);
void initializeAGXSoftF64Pass(PassRegistry &);
void initializeAGXExpandWideAtomicsPass(PassRegistry &);
void initializeAGXAnnotateControlFlowPass(PassRegistry &);
void initializeAGXSinkAddressesPass(PassRegistry &);
void initializeAGXRareFallbacksPass(PassRegistry &);
void initializeAGXThreadgroupAddressesPass(PassRegistry &);
void initializeAGXHoistGuardedLoadsPass(PassRegistry &);
void initializeAGXAliasVersioningPass(PassRegistry &);
void initializeAGXWideIndexVersioningPass(PassRegistry &);
void initializeAGXClusterLoopLoadsPass(PassRegistry &);
void initializeAGXPipelineLoopLoadsPass(PassRegistry &);
void initializeAGXRerollDoubleLoopsPass(PassRegistry &);
void initializeAGXAtomicLoadVersioningPass(PassRegistry &);
void initializeAGXBatchGuardedLoadsPass(PassRegistry &);
void initializeAGXAlignmentVersioningPass(PassRegistry &);
void initializeAGXNarrowInductionsPass(PassRegistry &);
void initializeAGXSplitWideAccumulatorsPass(PassRegistry &);
void initializeAGXWordCounterVersioningPass(PassRegistry &);
void initializeAGXWordIndicesPass(PassRegistry &);
void initializeAGXSpecialRegisterRangesPassPass(PassRegistry &);
void initializeAGXVectorAccessesPass(PassRegistry &);
void initializeAGXLowerGenericAddressesPass(PassRegistry &);
void initializeAGXDAGToDAGISelLegacyPass(PassRegistry &);
void initializeAGXFoldOperandsPass(PassRegistry &);
void initializeAGXLoadLanesPass(PassRegistry &);
void initializeAGXInvariantHalvesPassPass(PassRegistry &);
void initializeAGXPairedHalfBitopsPassPass(PassRegistry &);
void initializeAGXAdvancePointersPassPass(PassRegistry &);
void initializeAGXHoistReloadsPassPass(PassRegistry &);
void initializeAGXUniformConstantsPassPass(PassRegistry &);
void initializeAGXHoistFromElseFlowPass(PassRegistry &);
void initializeAGXSinkRematPass(PassRegistry &);
void initializeAGXLowerControlFlowPass(PassRegistry &);
void initializeAGXInsertWaitsPass(PassRegistry &);
void initializeAGXColdRegionsPass(PassRegistry &);
void initializeAGXAsmPrinterPass(PassRegistry &);

class TargetMachine;

/// Compiles a module described by !air.kernel (AIR) as AGX kernels.
/// Straight-line runs of device accesses versioned on their buffers not
/// overlapping, in opt after unrolling (L15-E528).
/// Compare-exchange loops that apply an operation the target has natively,
/// as that atomicrmw (AGXCmpXchgLoops.cpp).
class AGXCmpXchgLoopsPass : public OptionalPassInfoMixin<AGXCmpXchgLoopsPass> {
  const TargetMachine &TM;

public:
  explicit AGXCmpXchgLoopsPass(const TargetMachine &TM) : TM(TM) {}
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &AM);
};

class AGXAliasVersioningPass
    : public OptionalPassInfoMixin<AGXAliasVersioningPass> {
public:
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &AM);
};

/// AGXAliasVersioning's loops, in opt before the loop unroller.
class AGXAliasVersioningLoopsPass
    : public OptionalPassInfoMixin<AGXAliasVersioningLoopsPass> {
public:
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &AM);
};

/// The exps below a maximum another loop takes of the same loads
/// (AGXCodeGenPrepare's expBelowLoopMax) marked !agx.exp.below.max, in opt
/// before the loop unroller, whose copies keep the mark (L15-E731).
class AGXMarkExpsBelowMaxPass
    : public OptionalPassInfoMixin<AGXMarkExpsBelowMaxPass> {
public:
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &AM);
};

/// Innermost device-load loops stepping a 32-bit index by a runtime stride
/// versioned on the index not wrapping, in opt before the loop unroller,
/// which can then count and unroll the copy (AGXStrideLoopVersioning.cpp).
class AGXStrideLoopVersioningPass
    : public OptionalPassInfoMixin<AGXStrideLoopVersioningPass> {
public:
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &AM);
};

/// Loop exits on an increasing index's unsigned wrap as sign tests, which
/// scalar evolution counts, in opt before the loop unroller
/// (AGXWrapExitLoops.cpp).
class AGXWrapExitLoopsPass
    : public OptionalPassInfoMixin<AGXWrapExitLoopsPass> {
public:
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &AM);
};

class AGXLowerAIRPass : public RequiredPassInfoMixin<AGXLowerAIRPass> {
  const TargetMachine &TM;

public:
  explicit AGXLowerAIRPass(const TargetMachine &TM) : TM(TM) {}
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &AM);
};

class Instruction;
class IRBuilderBase;
class MachineInstr;
class Type;
class Value;

namespace AGX {
/// Whether expandMath builds intrinsic \p ID of an operand of type \p Ty
/// (and with afn if \p Approx): tan, asin, acos, atan, atan2, sinh, cosh and
/// tanh of float, half or bfloat (or vectors), and the precise (not afn)
/// float sin, cos, sincos, exp, exp2, exp10, log, log2, log10 and pow.
bool canExpandMath(Intrinsic::ID ID, Type *Ty, bool Approx);
/// The math functions AGX has no instruction for, from the ones it has
/// (AGXMathExpansion.cpp): the intrinsic \p ID of \p Args, or AIR's \p Fn
/// (asinh, acosh, atanh, sinpi, cospi, tanpi) of \p X; nullptr for another.
/// \p FlushF32: f32 arithmetic flushes denormals (no ieee-fp32), so the
/// expansion need not keep denormal operands.
/// \p ExpNoOverflow: exp's argument is known not to reach its overflow
/// (a softmax's x - max), so no clamp above and no +inf select.
/// \p NativeNaN: f32 arithmetic's NaN is 0x7fc00000 (no canonical-nan).
/// \p ExpResultFlushed: exp's result only reaches f32 arithmetic, which
/// flushes a denormal operand.
/// \p ExpOverflowFinite: an exponential's value past its overflow bound is
/// 2^127, not +inf (its only use a reciprocal's sum, which then flushes).
/// \p ExpNonNegative: exp's argument is at least 0 (or +0 by a flush)
/// wherever its value is used, so no underflow clamp and no +0 select.
Value *expandMath(IRBuilderBase &B, Intrinsic::ID ID, ArrayRef<Value *> Args,
                  bool FlushF32 = false, bool ExpNoOverflow = false,
                  bool NativeNaN = false, bool ExpResultFlushed = false,
                  bool ExpOverflowFinite = false, bool ExpNonNegative = false);
Value *expandMath(IRBuilderBase &B, StringRef Fn, Value *X);

/// Whether a device memory access must reach memory shared with the host while
/// the dispatch runs: volatile and system-scope atomic loads and stores
/// (PTX ld/st.volatile, .sys). They are encoded coherent, loads after an f59d
/// and stores before an f533 (ptx-re-blockers B7).
bool isHostCoherentAccess(const Instruction &I);
bool isHostCoherentAccess(const MachineInstr &MI);
} // namespace AGX

} // namespace llvm

/// The ID, registration and create function of the AGX pass Class, which
/// needs no analysis registered before it and is made with no arguments.
/// Arg is its command-line name (usually DEBUG_TYPE).
#define AGX_DEFINE_PASS(Class, Arg, Description, Base, Create)                \
  char Class::ID = 0;                                                          \
  INITIALIZE_PASS(Class, Arg, Description, false, false)                       \
  llvm::Base *llvm::Create() { return new Class(); }

#endif // LLVM_LIB_TARGET_AGX_AGX_H
