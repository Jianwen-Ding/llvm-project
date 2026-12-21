//===- AIRBarrierRename.cpp - Rename threadgroup barrier ----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "AIRBarrierRename.h"
#include "AIR.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"
#include "llvm/InitializePasses.h"

using namespace llvm;

#define DEBUG_TYPE "air-barrier-rename"

// The AIR 4 JIT rejects calls to air.threadgroup.barrier as an "unlowered
// function call"; only the function name needs updating to air.wg.barrier,
// which the JIT accepts with either the (2,1) or the legacy (1,4) args.
static bool barrierRename(Module &M) {
  Function *OldBarrier = M.getFunction(kAIRBarrierOld);
  if (!OldBarrier)
    return false;

  Function *NewBarrier = M.getFunction(kAIRBarrier);
  if (!NewBarrier)
    NewBarrier = Function::Create(OldBarrier->getFunctionType(),
                                  OldBarrier->getLinkage(), kAIRBarrier, &M);

  bool Changed = false;
  for (Function &F : M)
    for (BasicBlock &BB : F)
      for (Instruction &I : BB)
        if (auto *CI = dyn_cast<CallInst>(&I))
          if (CI->getCalledFunction() == OldBarrier) {
            CI->setCalledFunction(NewBarrier);
            Changed = true;
          }

  if (OldBarrier->use_empty())
    OldBarrier->eraseFromParent();

  return Changed;
}

static bool dropAdjacentDuplicateBarriers(Module &M) {
  Function *Barrier = M.getFunction(kAIRBarrier);
  if (!Barrier)
    return false;
  SmallVector<CallInst *, 8> Dead;
  for (Function &F : M)
    for (BasicBlock &BB : F)
      for (Instruction &I : BB) {
        auto *CI = dyn_cast<CallInst>(&I);
        if (!CI || CI->getCalledFunction() != Barrier)
          continue;
        auto *Next = dyn_cast_or_null<CallInst>(CI->getNextNode());
        if (!Next || Next->getCalledFunction() != Barrier ||
            Next->arg_size() != CI->arg_size())
          continue;
        bool Same = all_of(zip(CI->args(), Next->args()), [](auto Args) {
          auto *CA = dyn_cast<ConstantInt>(std::get<0>(Args));
          auto *NA = dyn_cast<ConstantInt>(std::get<1>(Args));
          return CA && NA && CA->getValue() == NA->getValue();
        });
        if (Same)
          Dead.push_back(Next);
      }
  for (CallInst *CI : Dead)
    CI->eraseFromParent();
  return !Dead.empty();
}

static bool renameAndDedupBarriers(Module &M) {
  bool Changed = barrierRename(M);
  Changed |= dropAdjacentDuplicateBarriers(M);
  return Changed;
}

AIR_DEFINE_MODULE_PASS(AIRBarrierRename, renameAndDedupBarriers,
                       "AIR Barrier Rename")
