//===- MoveFunctionBody.h - Give a function a new signature -----*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_TRANSFORMS_UTILS_MOVEFUNCTIONBODY_H
#define LLVM_TRANSFORMS_UTILS_MOVEFUNCTIONBODY_H

#include "llvm/IR/Function.h"
#include "llvm/IR/Module.h"

namespace llvm {

/// A function of type FT just before F that takes F's name, attributes
/// (calling convention included), metadata and body. F is left a nameless
/// declaration, whose arguments the caller replaces with the new function's
/// before erasing it.
inline Function *moveBodyToNewSignature(Function &F, FunctionType *FT) {
  Function *NF = Function::Create(FT, F.getLinkage(), F.getAddressSpace());
  NF->copyAttributesFrom(&F);
  NF->copyMetadata(&F, 0);
  NF->takeName(&F);
  F.getParent()->getFunctionList().insert(F.getIterator(), NF);
  NF->splice(NF->begin(), &F);
  return NF;
}

} // namespace llvm

#endif // LLVM_TRANSFORMS_UTILS_MOVEFUNCTIONBODY_H
