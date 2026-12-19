//===- AIRAliasAnnotate.cpp - AIR-style aliasing metadata ---------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "AIRAliasAnnotate.h"
#include "AIR.h"
#include "AIRAddressSpaces.h"
#include "AIRIRUtils.h"
#include "AIRKernelParams.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/MDBuilder.h"
#include "llvm/IR/Module.h"

using namespace llvm;

#define DEBUG_TYPE "air-alias-annotate"

// Buffer-arg pointer = AS1 (device) or AS3 (threadgroup) pointer parameter.
static bool isBufferArg(const Argument &A) {
  if (!A.getType()->isPointerTy())
    return false;
  unsigned AS = A.getType()->getPointerAddressSpace();
  return AS == metal::AS::Device || AS == metal::AS::Threadgroup;
}

// Walk back through GEP / bitcast / addrspacecast / ptrtoint+inttoptr pairs
// and the inputs of selects and phis, accumulating in R the unique Argument
// the pointer reaches. Return false if ambiguous or unknown (a pointer loaded
// from memory, ...). An already-visited value (a loop phi's back edge, inputs
// converging on one value) adds nothing: its sources are already accounted.
static bool reachingBufferArg(const Value *V,
                              SmallPtrSetImpl<const Value *> &Seen,
                              const Argument *&R) {
  if (!Seen.insert(V).second)
    return true;
  if (auto *A = dyn_cast<Argument>(V)) {
    if (!isBufferArg(*A) || (R && R != A))
      return false;
    R = A;
    return true;
  }
  if (const Value *Source = metal::pointerSource(V))
    return reachingBufferArg(Source, Seen, R);
  // A select or a phi: the one argument that all its inputs reach.
  SmallVector<const Value *, 4> Inputs;
  if (auto *Sel = dyn_cast<SelectInst>(V))
    Inputs = {Sel->getTrueValue(), Sel->getFalseValue()};
  else if (auto *PN = dyn_cast<PHINode>(V))
    Inputs.append(PN->op_begin(), PN->op_end());
  else
    return false;
  for (const Value *In : Inputs)
    if (!reachingBufferArg(In, Seen, R))
      return false;
  return true;
}

static bool annotateFunction(Function &F) {
  SmallVector<Argument *, 8> BufArgs;
  for (Argument &A : F.args())
    if (isBufferArg(A))
      BufArgs.push_back(&A);
  if (BufArgs.empty())
    return false;

  LLVMContext &Ctx = F.getContext();
  MDBuilder MDB(Ctx);

  // A scope domain per kernel, and in it a scope per buffer argument.
  MDNode *Domain = MDB.createAnonymousAliasScopeDomain(
      ("air-alias-scopes(" + F.getName() + ")").str());
  SmallVector<Metadata *, 8> ArgScope;
  DenseMap<const Argument *, unsigned> ArgIdx;
  for (Argument *A : BufArgs) {
    ArgIdx[A] = ArgScope.size();
    ArgScope.push_back(MDB.createAnonymousAliasScope(
        Domain, "air-alias-scope-arg(" + utostr(A->getArgNo()) + ")"));
  }

  bool Changed = false;

  // Tag every load/store whose pointer reaches a single buffer arg.
  for (Instruction &I : instructions(F)) {
    const Value *Ptr = getLoadStorePointerOperand(&I);
    if (!Ptr)
      continue;
    SmallPtrSet<const Value *, 16> Seen;
    const Argument *A = nullptr;
    if (!reachingBufferArg(Ptr, Seen, A) || !A)
      continue;
    // (A is one of F's own arguments, so it is in BufArgs.)
    unsigned Idx = ArgIdx.lookup(A);

    // alias.scope = {this arg's scope}
    I.setMetadata(LLVMContext::MD_alias_scope,
                  MDNode::get(Ctx, {ArgScope[Idx]}));

    // noalias = {all other buffer args' scopes}
    if (BufArgs.size() > 1) {
      SmallVector<Metadata *, 8> N(ArgScope);
      N.erase(N.begin() + Idx);
      I.setMetadata(LLVMContext::MD_noalias, MDNode::get(Ctx, N));
    }
    Changed = true;
  }

  // Mirror Apple's parameter attribute on every buffer-arg pointer.
  for (Argument *A : BufArgs) {
    if (A->hasAttribute("air-buffer-no-alias"))
      continue;
    A->addAttr(Attribute::get(Ctx, "air-buffer-no-alias"));
    Changed = true;
  }

  return Changed;
}

static bool aliasAnnotate(Module &M) {
  bool Changed = false;
  // Kernels: a function they call may be passed one buffer twice.
  for (Function &F : M)
    if (!F.isDeclaration() && !isCalledFunction(F))
      Changed |= annotateFunction(F);
  return Changed;
}

AIR_DEFINE_MODULE_PASS(AIRAliasAnnotate, aliasAnnotate, DEBUG_TYPE,
                       "AIR-style alias-metadata annotate")
