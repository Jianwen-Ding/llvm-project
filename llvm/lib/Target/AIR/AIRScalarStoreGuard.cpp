//===- AIRScalarStoreGuard.cpp - Guard scalar device stores -------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "AIRScalarStoreGuard.h"
#include "AIR.h"
#include "AIRAddressSpaces.h"
#include "AIRKernelParams.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"

using namespace llvm;

#define DEBUG_TYPE "air-scalar-store-guard"

namespace {
// What a function does, with the functions it calls.
struct Summary {
  bool HasDeviceWrite = false;
  bool HasPerThreadIdx = false;
};
} // namespace

static Summary summarize(const Function &F,
                         DenseMap<const Function *, Summary> &Done) {
  if (auto It = Done.find(&F); It != Done.end())
    return It->second;
  Summary S;
  Done[&F] = S; // (no recursion in AIR)
  for (const Instruction &I : instructions(F)) {
    if (auto *SI = dyn_cast<StoreInst>(&I)) {
      S.HasDeviceWrite |= SI->getPointerAddressSpace() == metal::AS::Device;
      continue;
    }
    auto *CI = dyn_cast<CallInst>(&I);
    const Function *Callee = CI ? CI->getCalledFunction() : nullptr;
    if (!Callee)
      continue;
    StringRef Name = Callee->getName();
    // The per-thread index functions, and the device write functions.
    S.HasPerThreadIdx |= Name.starts_with(air::ThreadPositionInGrid) ||
                         Name.starts_with(air::ThreadPositionInThreadgroup) ||
                         Name.starts_with(air::ThreadIndexInSimdgroup);
    S.HasDeviceWrite |= Name.starts_with("air.atomic.global");
    if (!Callee->isDeclaration()) {
      Summary C = summarize(*Callee, Done);
      S.HasDeviceWrite |= C.HasDeviceWrite;
      S.HasPerThreadIdx |= C.HasPerThreadIdx;
    }
  }
  return Done[&F] = S;
}

// A kernel (a function nothing calls) writing device memory with no
// per-thread index, itself or in the functions it calls.
static bool isScalarKernel(Function &F,
                           DenseMap<const Function *, Summary> &Done) {
  if (F.isDeclaration() || isCalledFunction(F))
    return false;
  Summary S = summarize(F, Done);
  return S.HasDeviceWrite && !S.HasPerThreadIdx;
}

static bool scalarStoreGuard(Module &M) {
  // Skip if IR already has !air.kernel metadata (pre-lowered).
  if (M.getNamedMetadata(air::KernelMD))
    return false;

  bool Changed = false;
  LLVMContext &Ctx = M.getContext();
  Type *I32 = Type::getInt32Ty(Ctx);

  DenseMap<const Function *, Summary> Done;
  for (Function &F : M) {
    if (!isScalarKernel(F, Done))
      continue;

    // Insert: if (tid.x != 0) ret; before the existing entry body.
    BasicBlock &Entry = F.getEntryBlock();
    FunctionCallee TidFC = M.getOrInsertFunction(
        air::ThreadPositionInThreadgroup, ArrayType::get(I32, 3));

    BasicBlock *BodyBB =
        Entry.splitBasicBlock(Entry.getFirstNonPHIIt(), "body");
    BasicBlock *ExitBB = BasicBlock::Create(Ctx, "exit", &F);
    IRBuilder<>(ExitBB).CreateRetVoid();

    Entry.getTerminator()->eraseFromParent();
    IRBuilder<> B(&Entry);
    Value *TidResult = B.CreateCall(TidFC, {}, "guard_tid");
    Value *TidX = B.CreateExtractValue(TidResult, {0}, "guard_tid_x");
    Value *IsT0 = B.CreateICmpEQ(TidX, ConstantInt::get(I32, 0), "guard_is_t0");
    B.CreateCondBr(IsT0, BodyBB, ExitBB);

    Changed = true;
  }

  return Changed;
}

AIR_DEFINE_MODULE_PASS(AIRScalarStoreGuard, scalarStoreGuard, DEBUG_TYPE,
                       "AIR Scalar Store Guard")
