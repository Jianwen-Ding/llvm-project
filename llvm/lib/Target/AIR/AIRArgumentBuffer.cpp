//===- AIRArgumentBuffer.cpp - Pack kernel buffers into an arg buffer ----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "AIRArgumentBuffer.h"
#include "AIR.h"
#include "AIRAddressSpaces.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"

using namespace llvm;

#define DEBUG_TYPE "air-argument-buffer"

namespace {

// A device or constant buffer parameter.
static bool isArgBufferParam(const Argument &A) {
  Type *T = A.getType();
  return T->isPointerTy() &&
         (T->getPointerAddressSpace() == metal::AS::Device ||
          T->getPointerAddressSpace() == metal::AS::Constant);
}

// Packs the buffer parameters of kernel F, if it has any.
static bool packKernel(Module &M, Function &F) {
  // The buffers (the argument buffer's members) and the other parameters.
  SmallVector<Argument *, 8> Buffers, Others;
  for (Argument &A : F.args())
    (isArgBufferParam(A) ? Buffers : Others).push_back(&A);
  if (Buffers.empty())
    return false;

  LLVMContext &Ctx = M.getContext();

  SmallVector<Type *, 8> Members;
  for (Argument *A : Buffers)
    Members.push_back(A->getType());

  StructType *ArgStructTy =
      StructType::create(Ctx, Members, ("argbuf." + F.getName()).str());

  SmallVector<Type *, 8> NewParams;
  NewParams.push_back(PointerType::get(Ctx, metal::AS::Constant));
  for (Argument *A : Others)
    NewParams.push_back(A->getType());

  auto *NewFTy = FunctionType::get(F.getReturnType(), NewParams, F.isVarArg());
  auto *NewF =
      Function::Create(NewFTy, F.getLinkage(), F.getAddressSpace(), "", &M);
  NewF->copyAttributesFrom(&F);
  NewF->setCallingConv(F.getCallingConv());
  NewF->takeName(&F);

  NewF->splice(NewF->begin(), &F);

  Argument *ArgBuf = NewF->getArg(0);
  ArgBuf->setName("argbuf");

  for (auto [Old, New] : zip(Others, drop_begin(NewF->args()))) {
    New.takeName(Old);
    Old->replaceAllUsesWith(&New);
  }

  BasicBlock &Entry = NewF->getEntryBlock();
  IRBuilder<> B(Entry.begin());
  SmallVector<Metadata *, 8> MemberAS;
  for (auto [Field, Old] : enumerate(Buffers)) {
    Value *GEP = B.CreateInBoundsGEP(
        ArgStructTy, ArgBuf,
        {B.getInt32(0), B.getInt32(static_cast<uint32_t>(Field))},
        Old->getName() + ".addr");
    LoadInst *Ld = B.CreateLoad(Old->getType(), GEP, Old->getName());
    Old->replaceAllUsesWith(Ld);
    MemberAS.push_back(ConstantAsMetadata::get(
        B.getInt32(Old->getType()->getPointerAddressSpace())));
  }
  NewF->setMetadata("air.argbuf.member_as", MDNode::get(Ctx, MemberAS));

  F.replaceAllUsesWith(UndefValue::get(F.getType()));
  F.eraseFromParent();
  return true;
}

static bool argumentBuffer(Module &M) {
  SmallVector<Function *, 2> Kernels;
  for (Function &F : M)
    if (!F.isDeclaration() && F.hasFnAttribute("air-from-generic-gpu"))
      Kernels.push_back(&F);

  bool Changed = false;
  for (Function *F : Kernels)
    Changed |= packKernel(M, *F);
  return Changed;
}

} // namespace

AIR_DEFINE_MODULE_PASS(AIRArgumentBuffer, argumentBuffer, DEBUG_TYPE,
                       "Pack kernel buffers into a Metal argument buffer")
