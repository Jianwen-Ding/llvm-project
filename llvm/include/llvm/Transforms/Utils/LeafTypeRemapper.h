//===- LeafTypeRemapper.h - Remap the leaves of every type ------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A ValueMapTypeRemapper that changes some leaf types (a pointer's address
// space, a floating-point type) and rebuilds every vector, array, function
// and struct type that contains them.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_TRANSFORMS_UTILS_LEAFTYPEREMAPPER_H
#define LLVM_TRANSFORMS_UTILS_LEAFTYPEREMAPPER_H

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/Transforms/Utils/ValueMapper.h"
#include <string>

namespace llvm {

/// Remaps the leaf types that remapLeaf changes, and the types made of them.
/// A named struct whose elements change is recreated with NameSuffix
/// appended to its name; one whose elements stay is kept.
class LeafTypeRemapper : public ValueMapTypeRemapper {
  DenseMap<Type *, Type *> Cache;
  std::string NameSuffix;

protected:
  /// T's replacement, or null where T is not a leaf to change.
  virtual Type *remapLeaf(Type *T) = 0;

public:
  explicit LeafTypeRemapper(StringRef NameSuffix) : NameSuffix(NameSuffix) {}

  Type *remapType(Type *T) override {
    if (Type *Cached = Cache.lookup(T))
      return Cached;
    Type *R = T;
    if (Type *Leaf = remapLeaf(T)) {
      R = Leaf;
    } else if (auto *VT = dyn_cast<VectorType>(T)) {
      R = VectorType::get(remapType(VT->getElementType()),
                          VT->getElementCount());
    } else if (auto *AT = dyn_cast<ArrayType>(T)) {
      R = ArrayType::get(remapType(AT->getElementType()),
                         AT->getNumElements());
    } else if (auto *FT = dyn_cast<FunctionType>(T)) {
      SmallVector<Type *, 8> Params;
      for (Type *P : FT->params())
        Params.push_back(remapType(P));
      R = FunctionType::get(remapType(FT->getReturnType()), Params,
                            FT->isVarArg());
    } else if (auto *ST = dyn_cast<StructType>(T); ST && !ST->isOpaque()) {
      SmallVector<Type *, 8> Elts;
      for (Type *E : ST->elements())
        Elts.push_back(remapType(E));
      if (!equal(Elts, ST->elements()))
        R = ST->isLiteral()
                ? StructType::get(T->getContext(), Elts, ST->isPacked())
                : StructType::create(T->getContext(), Elts,
                                     ST->getName().str() + NameSuffix,
                                     ST->isPacked());
    }
    Cache[T] = R;
    return R;
  }
};

} // namespace llvm

#endif // LLVM_TRANSFORMS_UTILS_LEAFTYPEREMAPPER_H
