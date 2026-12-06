//===- AIRTGBarrierInsert.cpp - Insert TG memory barriers ---------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "AIRTGBarrierInsert.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Metadata.h"
#include "AIR.h"
#include "AIRAddressSpaces.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Analysis/PostDominators.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/Function.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"
#include "llvm/InitializePasses.h"

using namespace llvm;

#define DEBUG_TYPE "air-tg-barrier-insert"

// AIR threadgroup address space.

// AIR barrier intrinsic names (new and legacy).
static constexpr StringLiteral kBarrier("air.wg.barrier");
static constexpr StringLiteral kBarrierOld("air.threadgroup.barrier");

static bool isTGStore(const Instruction *I) {
  if (auto *SI = dyn_cast<StoreInst>(I))
    return SI->getPointerAddressSpace() == metal::AS::Threadgroup;
  return false;
}

static bool isTGLoad(const Instruction *I) {
  if (auto *LI = dyn_cast<LoadInst>(I))
    return LI->getPointerAddressSpace() == metal::AS::Threadgroup;
  return false;
}

static bool isBarrierCall(const Instruction *I) {
  if (auto *CI = dyn_cast<CallInst>(I))
    if (const Function *F = CI->getCalledFunction()) {
      StringRef N = F->getName();
      return N == kBarrier || N == kBarrierOld;
    }
  return false;
}

/// A threadgroup barrier on threadgroup memory, in the form the module already
/// uses: air.wg.barrier(flags, scope), or from AIR 2.9 (flags, order, scope).
static CallInst *createBarrier(IRBuilder<> &B, Module &M) {
  LLVMContext &Ctx = M.getContext();
  Type *I32 = Type::getInt32Ty(Ctx);
  Function *Existing = M.getFunction(kBarrier);
  bool WithOrder = Existing && Existing->arg_size() == 3;
  SmallVector<Type *, 3> Params(WithOrder ? 3 : 2, I32);
  FunctionCallee FC = M.getOrInsertFunction(
      kBarrier, FunctionType::get(Type::getVoidTy(Ctx), Params, false));
  // mem_threadgroup, (seq_cst,) thread_scope_threadgroup.
  if (WithOrder)
    return B.CreateCall(FC, {ConstantInt::get(I32, 2), ConstantInt::get(I32, 5),
                             ConstantInt::get(I32, 1)});
  return B.CreateCall(FC, {ConstantInt::get(I32, 2), ConstantInt::get(I32, 1)});
}

static bool predecessorEndsWithBarrier(BasicBlock *BB) {
  if (auto *Pred = BB->getSinglePredecessor())
    if (auto *Term = Pred->getTerminator())
      if (Instruction *Prev = Term->getPrevNode())
        if (isBarrierCall(Prev))
          return true;
  return false;
}

static void ensureBarrierBeforeConditionalBranch(CondBrInst *BI, Module &M,
                                                 bool &Changed) {
  auto *Parent = BI->getParent();
  if (Instruction *Prev = BI->getPrevNode())
    if (isBarrierCall(Prev))
      return;
  if (predecessorEndsWithBarrier(Parent))
    return;

  Parent->splitBasicBlock(BI, Parent->getName() + ".tgbr");
  IRBuilder<> B(Parent->getTerminator());
  createBarrier(B, M);
  Changed = true;
}

/// The parameters of kernel F that !air.kernel describes as the thread's index
/// (not the threadgroup's: that is one value for all the threads a barrier syncs).
static SmallVector<unsigned, 2> perThreadKernelArgs(Function &F, Module &M) {
  SmallVector<unsigned, 2> Out;
  NamedMDNode *Kernels = M.getNamedMetadata("air.kernel");
  if (!Kernels)
    return Out;
  for (MDNode *K : Kernels->operands()) {
    if (K->getNumOperands() < 3 || mdconst::dyn_extract_or_null<Function>(K->getOperand(0)) != &F)
      continue;
    auto *Args = dyn_cast_or_null<MDNode>(K->getOperand(K->getNumOperands() - 1));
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
      if (R == "air.thread_position_in_threadgroup" ||
          R == "air.thread_position_in_grid" ||
          R == "air.thread_index_in_threadgroup" ||
          R == "air.thread_index_in_simdgroup")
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
  if (isa<AtomicRMWInst>(I) || isa<AtomicCmpXchgInst>(I))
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
      if (isTGStore(&I) || isTGLoad(&I) || isa<CallInst>(I) ||
          I.mayReadOrWriteMemory())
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
      for (auto It = BB.begin(); It != BB.end(); ++It) {
        if (isBarrierCall(&*It)) {
          BarrierActive = true;
          continue;
        }
        if (isTGLoad(&*It)) {
          BarrierActive = false;
          continue;
        }
        if (!isTGStore(&*It))
          continue;
        if (BarrierActive)
          continue;
        IRBuilder<> B(&*It);
        createBarrier(B, M);
        Changed = true;
        BarrierActive = true;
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
        ensureBarrierBeforeConditionalBranch(BI, M, Changed);
    }

    // Strategy 3: WAR hazard - barrier between TG load and TG store.
    for (BasicBlock &BB : F) {
      if (!TGLoadBlocks.count(&BB) || !uniformlyExecuted(&BB))
        continue;

      bool SeenUnguardedLoad = false;
      for (auto It = BB.begin(); It != BB.end(); ++It) {
        if (isTGLoad(&*It)) {
          SeenUnguardedLoad = true;
        } else if (isBarrierCall(&*It)) {
          SeenUnguardedLoad = false;
        } else if (isTGStore(&*It) && SeenUnguardedLoad) {
          IRBuilder<> B(&*It);
          createBarrier(B, M);
          Changed = true;
          SeenUnguardedLoad = false;
        }
      }

      if (!SeenUnguardedLoad)
        continue;

      Instruction *Term = BB.getTerminator();
      bool SuccHasTGStore = false;
      for (unsigned I = 0; I < Term->getNumSuccessors(); ++I) {
        BasicBlock *Succ = Term->getSuccessor(I);
        if (TGStoreBlocks.count(Succ)) {
          SuccHasTGStore = true;
          break;
        }
        Instruction *SuccTerm = Succ->getTerminator();
        if (isa<UncondBrInst, CondBrInst>(SuccTerm)) {
          for (unsigned J = 0; J < SuccTerm->getNumSuccessors(); ++J) {
            if (TGStoreBlocks.count(SuccTerm->getSuccessor(J))) {
              bool SuccHasBarrier = false;
              for (Instruction &SI : *Succ)
                if (isBarrierCall(&SI)) {
                  SuccHasBarrier = true;
                  break;
                }
              if (!SuccHasBarrier)
                SuccHasTGStore = true;
            }
          }
        }
      }

      if (SuccHasTGStore) {
        // Barrier immediately before a conditional branch in the same block
        // crashes AIR's GPU JIT. Split off so they live in separate blocks.
        if (isa<CondBrInst>(Term)) {
          BB.splitBasicBlock(Term, BB.getName() + ".war");
          IRBuilder<> B(BB.getTerminator());
          createBarrier(B, M);
        } else {
          IRBuilder<> B(Term);
          createBarrier(B, M);
        }
        Changed = true;
      }
    }

    // Strategy 4: RAW hazard - barrier between a TG store and a later TG
    // load, which may read what another thread stored.
    for (BasicBlock &BB : F) {
      if (!TGStoreBlocks.count(&BB) || !uniformlyExecuted(&BB))
        continue;

      bool SeenUnguardedStore = false;
      for (auto It = BB.begin(); It != BB.end(); ++It) {
        if (isTGStore(&*It)) {
          SeenUnguardedStore = true;
        } else if (isBarrierCall(&*It)) {
          SeenUnguardedStore = false;
        } else if (isTGLoad(&*It) && SeenUnguardedStore) {
          IRBuilder<> B(&*It);
          createBarrier(B, M);
          Changed = true;
          SeenUnguardedStore = false;
        }
      }

      if (!SeenUnguardedStore)
        continue;

      // A TG load in a successor, before any barrier there.
      Instruction *Term = BB.getTerminator();
      bool SuccLoadsFirst = false;
      for (BasicBlock *Succ : successors(&BB)) {
        for (Instruction &SI : *Succ) {
          if (isBarrierCall(&SI))
            break;
          if (isTGLoad(&SI)) {
            SuccLoadsFirst = true;
            break;
          }
        }
      }
      if (!SuccLoadsFirst)
        continue;
      if (isa<CondBrInst>(Term)) {
        BB.splitBasicBlock(Term, BB.getName() + ".raw");
        IRBuilder<> B(BB.getTerminator());
        createBarrier(B, M);
      } else {
        IRBuilder<> B(Term);
        createBarrier(B, M);
      }
      Changed = true;
    }

    Changed |= coalesceBarriers(F);
  }

  return Changed;
}

PreservedAnalyses AIRTGBarrierInsertPass::run(Module &M,
                                                ModuleAnalysisManager &AM) {
  return tgBarrierInsert(M) ? PreservedAnalyses::none()
                            : PreservedAnalyses::all();
}

bool AIRTGBarrierInsertLegacy::runOnModule(Module &M) {
  return tgBarrierInsert(M);
}

char AIRTGBarrierInsertLegacy::ID = 0;

INITIALIZE_PASS(AIRTGBarrierInsertLegacy, DEBUG_TYPE,
                "AIR Threadgroup Barrier Insertion", false, false)

ModulePass *llvm::createAIRTGBarrierInsertLegacyPass() {
  return new AIRTGBarrierInsertLegacy();
}
