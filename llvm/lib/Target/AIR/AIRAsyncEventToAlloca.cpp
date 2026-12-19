//===- AIRAsyncEventToAlloca.cpp - async-event pointer-arg bitcasts ------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "AIRAsyncEventToAlloca.h"
#include "AIR.h"
#include "AIRIRUtils.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"

using namespace llvm;

#define DEBUG_TYPE "air-async-event-to-alloca"

static constexpr StringLiteral kAsyncCopyPrefix("air.simdgroup_async_copy_2d.");
static constexpr StringLiteral
    kWaitSimdgroupEvents("air.wait_simdgroup_events");

static bool asyncEventToAlloca(Module &M) {
  bool Changed = false;

  Type *I64 = Type::getInt64Ty(M.getContext());
  for (Function &F : M) {
    for (Instruction &I : instructions(F)) {
      auto *CI = dyn_cast<CallInst>(&I);
      if (!CI || !CI->getCalledFunction())
        continue;
      StringRef Name = CI->getCalledFunction()->getName();
      bool IsAsyncCopy = Name.starts_with(kAsyncCopyPrefix);
      if (!IsAsyncCopy && Name != kWaitSimdgroupEvents)
        continue;

      for (unsigned K = 0; K < CI->arg_size(); ++K) {
        Value *Arg = CI->getArgOperand(K);
        if (!Arg->getType()->isPointerTy() || isa<BitCastInst>(Arg))
          continue;
        if (IsAsyncCopy) {
          auto *PI = new PtrToIntInst(Arg, I64, "", CI->getIterator());
          CI->setArgOperand(
              K, new IntToPtrInst(PI, Arg->getType(), "", CI->getIterator()));
        } else {
          metal::insertPointerBitCast(*CI, K);
        }
        Changed = true;
      }
    }
  }

  return Changed;
}

AIR_DEFINE_MODULE_PASS(AIRAsyncEventToAlloca, asyncEventToAlloca, DEBUG_TYPE,
                       "AIR Async Event to Alloca")
