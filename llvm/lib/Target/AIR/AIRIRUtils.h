//===- AIRIRUtils.h - IR helpers shared by the AIR passes -------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_AIR_AIRIRUTILS_H
#define LLVM_LIB_TARGET_AIR_AIRIRUTILS_H

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/IR/Instructions.h"

namespace llvm {
namespace metal {

/// The calls whose callee is \p F (its other uses are left out), in the order
/// of F's use list. A copy, so that the calls can be erased while iterating.
SmallVector<CallInst *, 8> directCalls(Function &F);

/// Whether \p M asks for IEEE f32 arithmetic where the GPU's differs (the
/// module flag "air.ieee-fp32", a front end's strict mode).
bool wantsIEEEFP32(const Module &M);

/// Replaces \p I by \p V, which takes its name, and erases I.
void replaceAndTakeName(Instruction *I, Value *V);

/// Describes parameter \p ArgNo of \p Kernel, a read-write buffer, in a
/// pre-baked !air.kernel (nothing to do without one: AIRSystemValues then
/// describes the parameters): its location index, address space, the size,
/// alignment and name of its element type, and its name.
void describeKernelBuffer(Module &M, const Function &Kernel, unsigned ArgNo,
                          unsigned LocationIndex, unsigned AddressSpace,
                          unsigned TypeSize, unsigned TypeAlign,
                          StringRef TypeName, StringRef ArgName);

/// The threadgroup barrier of AIR, and the name older producers gave it
/// (AIRBarrierRename renames those).
constexpr StringLiteral WGBarrier = "air.wg.barrier";
constexpr StringLiteral OldThreadgroupBarrier = "air.threadgroup.barrier";

/// The pointer that \p V is derived from in one step that keeps the object it
/// points into: a GEP, a bitcast, an address space cast or an inttoptr of a
/// ptrtoint (\p ThroughIntegers). Null when V is none of these.
const Value *pointerSource(const Value *V, bool ThroughIntegers = true);

/// Inserts a no-op `bitcast ptr -> ptr` of pointer operand \p OpNo of \p I
/// before I and makes I use it: the AIR writer's typed pointers change
/// pointee type at such a cast.
void insertPointerBitCast(Instruction &I, unsigned OpNo);

} // namespace metal
} // namespace llvm

#endif // LLVM_LIB_TARGET_AIR_AIRIRUTILS_H
