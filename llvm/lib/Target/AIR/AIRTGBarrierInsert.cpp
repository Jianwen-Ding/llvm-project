//===- AIRTGBarrierInsert.cpp - Insert TG memory barriers ---------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "AIRTGBarrierInsert.h"
#include "AIR.h"
#include "AIRAddressSpaces.h"
#include "AIRIRUtils.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/PostDominators.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Module.h"

using namespace llvm;

#define DEBUG_TYPE "air-tg-barrier-insert"

static bool isTGStore(const Instruction *I) {
  auto *SI = dyn_cast<StoreInst>(I);
  return SI && SI->getPointerAddressSpace() == metal::AS::Threadgroup;
}

static bool isTGLoad(const Instruction *I) {
  auto *LI = dyn_cast<LoadInst>(I);
  return LI && LI->getPointerAddressSpace() == metal::AS::Threadgroup;
}

// A call of the barrier, under its new or its legacy name.
static bool isBarrierCall(const Instruction *I) {
  auto *CI = dyn_cast<CallInst>(I);
  const Function *F = CI ? CI->getCalledFunction() : nullptr;
  return F && (F->getName() == metal::WGBarrier ||
               F->getName() == metal::OldThreadgroupBarrier);
}

/// A threadgroup barrier on threadgroup memory, in the form the module already
/// uses: air.wg.barrier(flags, scope), or from AIR 2.9 (flags, order, scope).
static void createBarrier(Instruction *Before) {
  Module &M = *Before->getModule();
  IRBuilder<> B(Before);
  Type *I32 = B.getInt32Ty();
  Function *Existing = M.getFunction(metal::WGBarrier);
  bool WithOrder = Existing && Existing->arg_size() == 3;
  // mem_threadgroup, (seq_cst,) thread_scope_threadgroup.
  SmallVector<Value *, 3> Args = {B.getInt32(2), B.getInt32(1)};
  if (WithOrder)
    Args.insert(Args.begin() + 1, B.getInt32(5));
  SmallVector<Type *, 3> Params(Args.size(), I32);
  B.CreateCall(M.getOrInsertFunction(metal::WGBarrier,
                                     FunctionType::get(B.getVoidTy(), Params,
                                                       false)),
               Args);
}

/// A barrier at the end of BB. A barrier immediately before a conditional
/// branch in the same block crashes AIR's GPU JIT: the branch is split off
/// (into a block named with Suffix) so they live in separate blocks.
static void createBarrierAtEnd(BasicBlock &BB, const Twine &Suffix) {
  if (isa<CondBrInst>(BB.getTerminator()))
    BB.splitBasicBlock(BB.getTerminator(), BB.getName() + Suffix);
  createBarrier(BB.getTerminator());
}

static bool predecessorEndsWithBarrier(BasicBlock *BB) {
  if (auto *Pred = BB->getSinglePredecessor())
    if (Instruction *Prev = Pred->getTerminator()->getPrevNode())
      return isBarrierCall(Prev);
  return false;
}

static bool ensureBarrierBeforeConditionalBranch(CondBrInst *BI) {
  BasicBlock *Parent = BI->getParent();
  if (Instruction *Prev = BI->getPrevNode())
    if (isBarrierCall(Prev))
      return false;
  if (predecessorEndsWithBarrier(Parent))
    return false;
  createBarrierAtEnd(*Parent, ".tgbr");
  return true;
}

/// Puts a barrier before each access of BB that IsSecond holds for and that
/// follows an access IsFirst holds for with no barrier between them. Returns
/// whether BB ends with an IsFirst access that no barrier follows.
static bool separateAccesses(BasicBlock &BB,
                             function_ref<bool(const Instruction *)> IsFirst,
                             function_ref<bool(const Instruction *)> IsSecond,
                             bool &Changed) {
  bool SeenUnguarded = false;
  for (Instruction &I : BB) {
    if (IsFirst(&I)) {
      SeenUnguarded = true;
    } else if (isBarrierCall(&I)) {
      SeenUnguarded = false;
    } else if (IsSecond(&I) && SeenUnguarded) {
      createBarrier(&I);
      Changed = true;
      SeenUnguarded = false;
    }
  }
  return SeenUnguarded;
}

/// The parameters of kernel F that !air.kernel describes as the thread's index
/// (not the threadgroup's: that is one value for all the threads a barrier syncs).
static SmallVector<unsigned, 2> perThreadKernelArgs(Function &F, Module &M) {
  SmallVector<unsigned, 2> Out;
  NamedMDNode *Kernels = M.getNamedMetadata(air::KernelMD);
  if (!Kernels)
    return Out;
  for (MDNode *K : Kernels->operands()) {
    if (K->getNumOperands() < 3 ||
        mdconst::dyn_extract_or_null<Function>(K->getOperand(0)) != &F)
      continue;
    auto *Args =
        dyn_cast_or_null<MDNode>(K->getOperand(K->getNumOperands() - 1));
    if (!Args)
      continue;
    for (const MDOperand &A : Args->operands()) {
      auto *Node = dyn_cast_or_null<MDNode>(A);
      if (!Node || Node->getNumOperands() < 2)
        continue;
      auto *Idx = mdconst::dyn_extract_or_null<ConstantInt>(Node->getOperand(0));
      auto *Role = dyn_cast_or_null<MDString>(Node->getOperand(1));
      if (!Idx || !Role || Idx->getZExtValue() >= F.arg_size())
        continue;
      StringRef R = Role->getString();
      if (R == air::ThreadPositionInThreadgroup ||
          R == air::ThreadPositionInGrid ||
          R == air::ThreadIndexInThreadgroup ||
          R == air::ThreadIndexInSimdgroup)
        Out.push_back(Idx->getZExtValue());
    }
  }
  return Out;
}

/// A value that may differ between the threads of a threadgroup whatever its
/// operands: the thread's index, what a SIMD-group function or an atomic returns,
/// and what is read from memory that threads write. (Constant buffers are the same
/// for all of them.)
static bool mayDifferBetweenThreads(const Instruction &I) {
  if (auto *L = dyn_cast<LoadInst>(&I))
    return L->getPointerAddressSpace() != metal::AS::Constant;
  if (isa<AtomicRMWInst, AtomicCmpXchgInst>(I))
    return true;
  auto *CI = dyn_cast<CallInst>(&I);
  if (!CI)
    return false;
  const Function *Callee = CI->getCalledFunction();
  if (!Callee)
    return true;
  StringRef N = Callee->getName();
  return N.contains("thread_position") || N.contains("thread_index") ||
         N.starts_with("air.simd") || N.starts_with("air.atomic.");
}

/// Removes the second of two threadgroup barriers in a block with no memory
/// access or call between them.
static bool coalesceBarriers(Function &F) {
  bool Changed = false;
  for (BasicBlock &BB : F) {
    Instruction *PrevBarrier = nullptr;
    SmallVector<Instruction *, 8> ToErase;
    for (Instruction &I : BB) {
      if (isBarrierCall(&I)) {
        if (PrevBarrier)
          ToErase.push_back(&I);
        else
          PrevBarrier = &I;
        continue;
      }
      if (isa<CallInst>(I) || I.mayReadOrWriteMemory())
        PrevBarrier = nullptr;
    }
    for (Instruction *I : ToErase) {
      I->eraseFromParent();
      Changed = true;
    }
  }
  return Changed;
}

/// Whether the module says that it has every barrier its program needs
/// (module flag air.explicit-barriers, nonzero): a producer whose source
/// language makes synchronization explicit, such as PTX (bar.sync) or MLIR's
/// gpu.barrier. The barriers inserted below would only slow such a program
/// down, on the device and in every consumer that reads its AIR back.
static bool hasExplicitBarriers(const Module &M) {
  auto *Flag = mdconst::extract_or_null<ConstantInt>(
      M.getModuleFlag("air.explicit-barriers"));
  return Flag && !Flag->isZero();
}

static bool tgBarrierInsert(Module &M) {
  bool Changed = false;
  const bool Explicit = hasExplicitBarriers(M);

  for (Function &F : M) {
    if (F.isDeclaration())
      continue;
    if (Explicit) {
      Changed |= coalesceBarriers(F);
      continue;
    }

    // Collect blocks with TG stores and loads.
    SmallPtrSet<BasicBlock *, 8> TGStoreBlocks, TGLoadBlocks;
    for (BasicBlock &BB : F) {
      for (Instruction &I : BB) {
        if (isTGStore(&I))
          TGStoreBlocks.insert(&BB);
        if (isTGLoad(&I))
          TGLoadBlocks.insert(&BB);
      }
    }
    if (TGStoreBlocks.empty())
      continue;

    // Conditional-branch successor targets (barrier divergence risk).
    SmallPtrSet<BasicBlock *, 8> CondTargets;
    for (BasicBlock &BB : F) {
      if (auto *BI = dyn_cast<CondBrInst>(BB.getTerminator())) {
        CondTargets.insert(BI->getSuccessor(0));
        CondTargets.insert(BI->getSuccessor(1));
      }
    }

    // A barrier may only be inserted where EVERY thread executes it; a
    // divergent barrier desynchronizes the threadgroup. CondTargets catches
    // direct conditional successors, but blocks reached through further
    // unconditional edges (the optimizer's sink-split blocks) are still
    // divergently executed. Compute divergent regions: forward-taint values
    // from the per-thread index intrinsics, then mark every block between a
    // taint-conditioned branch and its reconvergence point (immediate
    // postdominator) as divergent. Insertion stays allowed everywhere else
    // (loop bodies executed by all threads must keep their barriers).
    PostDominatorTree PDT;
    PDT.recalculate(F);
    SmallPtrSet<const Value *, 32> Tainted;
    SmallPtrSet<BasicBlock *, 16> Divergent;
    {
      SmallVector<const Value *, 32> Work;
      auto Seed = [&](const Value *V) {
        if (Tainted.insert(V).second)
          Work.push_back(V);
      };
      // The thread's index as a kernel parameter that !air.kernel describes
      // (a module that has already been through the portable passes).
      for (unsigned Idx : perThreadKernelArgs(F, M))
        Seed(F.getArg(Idx));
      for (BasicBlock &BB : F)
        for (Instruction &I : BB)
          if (mayDifferBetweenThreads(I))
            Seed(&I);
      // To a fixed point: a divergent branch makes the blocks up to its
      // reconvergence point divergent, and a phi that merges paths of different
      // threads holds a value that differs between them.
      for (bool Grew = true; Grew;) {
        Grew = false;
        while (!Work.empty()) {
          const Value *V = Work.pop_back_val();
          for (const User *U : V->users())
            if (auto *UI = dyn_cast<Instruction>(U))
              Seed(UI);
        }
        for (BasicBlock &BB : F) {
          auto *BI = dyn_cast<CondBrInst>(BB.getTerminator());
          if (!BI || !Tainted.count(BI->getCondition()))
            continue;
          BasicBlock *Reconv = nullptr;
          if (auto *Node = PDT.getNode(&BB))
            if (auto *IPDom = Node->getIDom())
              Reconv = IPDom->getBlock();
          SmallVector<BasicBlock *, 8> Stack(succ_begin(&BB), succ_end(&BB));
          while (!Stack.empty()) {
            BasicBlock *Cur = Stack.pop_back_val();
            if (Cur == Reconv || !Divergent.insert(Cur).second)
              continue;
            Grew = true;
            for (BasicBlock *S : successors(Cur))
              Stack.push_back(S);
          }
          if (Reconv)
            for (PHINode &P : Reconv->phis())
              if (!Tainted.count(&P)) {
                Seed(&P);
                Grew = true;
              }
        }
      }
    }
    auto uniformlyExecuted = [&](BasicBlock *BB) {
      return !Divergent.count(BB);
    };

    // Strategy 1: barrier before TG stores in non-conditional-target blocks.
    // Within a block, only the first TG store in a "store burst" needs the
    // barrier; subsequent consecutive stores by the same thread cannot race
    // with the prior barrier-protected region. A new TG load resets the
    // burst (the load might consume a value that needs fresh synchronisation
    // before the next store).
    for (BasicBlock &BB : F) {
      if (!TGStoreBlocks.count(&BB) || CondTargets.count(&BB) ||
          !uniformlyExecuted(&BB))
        continue;
      bool BarrierActive = false;
      for (Instruction &I : BB) {
        if (isBarrierCall(&I)) {
          BarrierActive = true;
        } else if (isTGLoad(&I)) {
          BarrierActive = false;
        } else if (isTGStore(&I) && !BarrierActive) {
          createBarrier(&I);
          Changed = true;
          BarrierActive = true;
        }
      }
    }

    // Strategy 2: barrier before any conditional branch whose true successor
    // writes TG memory, so all threads participate.
    for (BasicBlock &BB : F) {
      auto *BI = dyn_cast<CondBrInst>(BB.getTerminator());
      if (!BI || !uniformlyExecuted(&BB))
        continue;
      // Either successor: the optimizer freely inverts branch polarity.
      if (TGStoreBlocks.count(BI->getSuccessor(0)) ||
          TGStoreBlocks.count(BI->getSuccessor(1)))
        Changed |= ensureBarrierBeforeConditionalBranch(BI);
    }

    // Strategy 3: WAR hazard - barrier between TG load and TG store.
    for (BasicBlock &BB : F) {
      if (!TGLoadBlocks.count(&BB) || !uniformlyExecuted(&BB))
        continue;
      if (!separateAccesses(BB, isTGLoad, isTGStore, Changed))
        continue;

      // A TG store in a successor, or in a successor's successor that it
      // branches to with no barrier.
      auto HasTGStore = [&](BasicBlock *Succ) {
        return TGStoreBlocks.count(Succ) != 0;
      };
      bool SuccHasTGStore = any_of(successors(&BB), [&](BasicBlock *Succ) {
        return HasTGStore(Succ) ||
               (isa<UncondBrInst, CondBrInst>(Succ->getTerminator()) &&
                any_of(successors(Succ), HasTGStore) &&
                none_of(*Succ, [](const Instruction &I) {
                  return isBarrierCall(&I);
                }));
      });
      if (SuccHasTGStore) {
        createBarrierAtEnd(BB, ".war");
        Changed = true;
      }
    }

    // Strategy 4: RAW hazard - barrier between a TG store and a later TG
    // load, which may read what another thread stored.
    for (BasicBlock &BB : F) {
      if (!TGStoreBlocks.count(&BB) || !uniformlyExecuted(&BB))
        continue;
      if (!separateAccesses(BB, isTGStore, isTGLoad, Changed))
        continue;

      // A TG load in a successor, before any barrier there.
      bool SuccLoadsFirst = any_of(successors(&BB), [](BasicBlock *Succ) {
        for (Instruction &SI : *Succ) {
          if (isBarrierCall(&SI))
            return false;
          if (isTGLoad(&SI))
            return true;
        }
        return false;
      });
      if (SuccLoadsFirst) {
        createBarrierAtEnd(BB, ".raw");
        Changed = true;
      }
    }

    Changed |= coalesceBarriers(F);
  }

  return Changed;
}

AIR_DEFINE_MODULE_PASS(AIRTGBarrierInsert, tgBarrierInsert, DEBUG_TYPE,
                       "AIR Threadgroup Barrier Insertion")
