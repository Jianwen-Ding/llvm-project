//===- AIRBarrierRename.cpp - Rename threadgroup barrier ----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "AIRBarrierRename.h"
#include "AIR.h"
#include "AIRIRUtils.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"

using namespace llvm;

#define DEBUG_TYPE "air-barrier-rename"

// The AIR 4 JIT rejects calls to air.threadgroup.barrier as an "unlowered
// function call"; only the function name needs updating to air.wg.barrier,
// which the JIT accepts with either the (2,1) or the legacy (1,4) args.
static bool renameOldBarrier(Module &M) {
  Function *OldBarrier = M.getFunction(metal::OldThreadgroupBarrier);
  if (!OldBarrier)
    return false;

  Function *NewBarrier = M.getFunction(metal::WGBarrier);
  if (!NewBarrier)
    NewBarrier =
        Function::Create(OldBarrier->getFunctionType(),
                         OldBarrier->getLinkage(), metal::WGBarrier, &M);

  bool Changed = false;
  for (Function &F : M)
    for (Instruction &I : instructions(F))
      if (auto *CI = dyn_cast<CallInst>(&I))
        if (CI->getCalledFunction() == OldBarrier) {
          CI->setCalledFunction(NewBarrier);
          Changed = true;
        }

  if (OldBarrier->use_empty())
    OldBarrier->eraseFromParent();

  return Changed;
}

// Whether \p A and \p B are calls of \p Barrier with the same constant
// arguments.
static bool sameBarrier(const CallInst *A, const CallInst *B,
                        const Function *Barrier) {
  if (!B || A->getCalledFunction() != Barrier ||
      B->getCalledFunction() != Barrier || A->arg_size() != B->arg_size())
    return false;
  return all_of(zip(A->args(), B->args()), [](const auto &Args) {
    auto *CA = dyn_cast<ConstantInt>(std::get<0>(Args));
    auto *CB = dyn_cast<ConstantInt>(std::get<1>(Args));
    return CA && CB && CA->getValue() == CB->getValue();
  });
}

static bool dropAdjacentDuplicateBarriers(Module &M) {
  Function *Barrier = M.getFunction(metal::WGBarrier);
  if (!Barrier)
    return false;
  SmallVector<CallInst *, 8> Dead;
  for (Function &F : M)
    for (Instruction &I : instructions(F))
      if (auto *CI = dyn_cast<CallInst>(&I))
        if (auto *Next = dyn_cast_or_null<CallInst>(CI->getNextNode());
            sameBarrier(CI, Next, Barrier))
          Dead.push_back(Next);
  for (CallInst *CI : Dead)
    CI->eraseFromParent();
  return !Dead.empty();
}

static bool barrierRename(Module &M) {
  bool Changed = renameOldBarrier(M);
  Changed |= dropAdjacentDuplicateBarriers(M);
  return Changed;
}

AIR_DEFINE_MODULE_PASS(AIRBarrierRename, barrierRename, DEBUG_TYPE,
                       "AIR Barrier Rename")
