//===-- AGXAtomicLoadVersioning.cpp - Loads ahead of a block's atomics ----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// An unrolled scatter-add (index_add) keeps each copy's loads behind the
// previous copy's atomic, which may write the memory they read:
//
//   k0 = idx[i];   v0 = src[i];   atomicrmw fadd out[k0], v0
//   k1 = idx[i+1]; v1 = src[i+1]; atomicrmw fadd out[k1], v1
//   ...
//
// so every copy waits for its loads alone. A relaxed (monotonic) atomic of
// this thread orders a later load of this thread only where the two access
// the same bytes (another thread's write racing with a plain load is a data
// race: the load may see either value). Here the loads after the block's
// first atomic whose addresses need no memory the atomics may write are
// issued once more before it, the atomics' addresses are computed from them,
// and each such load is checked against every atomic before it:
//
//   head: k1' = idx[i+1]; v1' = src[i+1]; ...
//         ok = no atomic before each load overlaps it
//         br ok, fast, slow
//   fast: the atomics, with the loads' early values
//   slow: the block as it was (the loads again, after the atomics)
//
// When every check passes, each early load read what the original would
// have (by induction over the loads in order, the atomics' addresses are
// the original ones too). The early loads read the addresses the original
// loads read in either case: their address arithmetic uses no load after
// the first atomic.
//
//===----------------------------------------------------------------------===//

#include "AGX.h"
#include "Utils/AGXBaseInfo.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/MDBuilder.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/InitializePasses.h"
#include "llvm/Pass.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/ValueMapper.h"

using namespace llvm;

#define DEBUG_TYPE "agx-atomic-load-versioning"

static cl::opt<bool> EnableAtomicLoadVersioning(
    "agx-loads-past-atomics", cl::init(true), cl::Hidden,
    cl::desc("Issue a loop block's device loads ahead of its relaxed atomics, "
             "behind a check that no atomic before a load overlaps it"));

static cl::opt<unsigned> AtomicLoadVersioningMaxChecks(
    "agx-atomic-load-versioning-max-checks", cl::init(16), cl::Hidden,
    cl::desc("Most (atomic, load) overlap checks a block gets"));

static cl::opt<bool> AtomicLoadVersioningRanges(
    "agx-atomic-load-versioning-ranges", cl::init(true), cl::Hidden,
    cl::desc("Check the loads at constant offsets of one base as one range"));

namespace {

class AGXAtomicLoadVersioning : public FunctionPass {
public:
  static char ID;
  AGXAtomicLoadVersioning() : FunctionPass(ID) {}
  StringRef getPassName() const override {
    return "AGX Atomic Load Versioning";
  }
  bool runOnFunction(Function &F) override;
  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.addRequired<LoopInfoWrapperPass>();
  }
};

} // namespace

char AGXAtomicLoadVersioning::ID = 0;

INITIALIZE_PASS_BEGIN(AGXAtomicLoadVersioning, DEBUG_TYPE,
                      "AGX Atomic Load Versioning", false, false)
INITIALIZE_PASS_DEPENDENCY(LoopInfoWrapperPass)
INITIALIZE_PASS_END(AGXAtomicLoadVersioning, DEBUG_TYPE,
                    "AGX Atomic Load Versioning", false, false)

FunctionPass *llvm::createAGXAtomicLoadVersioningPass() {
  return new AGXAtomicLoadVersioning();
}

static cl::opt<bool> AtomicLoadVersioningChecks32(
    "agx-atomic-load-versioning-checks-32", cl::Hidden, cl::init(true),
    cl::desc("Make the overlap checks on the low 32 bits of the addresses "
             "(an overlap is one there too; a distance of a multiple of 4 GiB "
             "only takes the original path)"));
static cl::opt<unsigned> AtomicLoadVersioningSlowWeight(
    "agx-atomic-load-versioning-slow-weight", cl::Hidden, cl::init(1),
    cl::desc("Branch weight of the original path against 1000 for the "
             "checked one (0: no weights)"));
static bool isDeviceLoad(const Instruction &I) {
  auto *LI = dyn_cast<LoadInst>(&I);
  return LI && LI->isSimple() &&
         LI->getPointerAddressSpace() == AGX::DEVICE_ADDRESS;
}

/// Arithmetic that may run earlier or twice: no memory, no side effects, no
/// convergence, no undefined behavior beyond poison.
static bool isPure(const Instruction &I) {
  if (isa<PHINode>(I) || I.isTerminator() || I.mayReadOrWriteMemory() ||
      I.mayHaveSideEffects())
    return false;
  if (auto *CB = dyn_cast<CallBase>(&I))
    return isa<IntrinsicInst>(CB) && !CB->isConvergent() &&
           CB->doesNotAccessMemory();
  // (a division may trap where its operands came from speculated loads)
  return !I.isIntDivRem();
}

static bool isRelaxedDeviceRMW(const Instruction &I) {
  auto *RMW = dyn_cast<AtomicRMWInst>(&I);
  return RMW && RMW->getPointerAddressSpace() == AGX::DEVICE_ADDRESS &&
         (RMW->getOrdering() == AtomicOrdering::Monotonic ||
          RMW->getOrdering() == AtomicOrdering::Unordered);
}

namespace {
struct Plan {
  Instruction *First = nullptr; // the first atomic
  Instruction *Last = nullptr;  // the last early load: the region's end
  SmallVector<LoadInst *, 16> Loads;
  // per load: the atomics before it
  SmallVector<SmallVector<AtomicRMWInst *, 8>, 16> Before;
};
} // namespace

/// Finds the region of BB to version: from its first relaxed device atomic
/// to the last load that can be issued before it.
static bool planBlock(BasicBlock &BB, Plan &P) {
  for (Instruction &I : BB)
    if (isRelaxedDeviceRMW(I)) {
      P.First = &I;
      break;
    }
  if (!P.First)
    return false;
  // AddrOK: computable before the first atomic without reading memory the
  // region reads (an early load's address). ValOK: computable there from
  // AddrOK values and the early loads (an atomic's address).
  SmallPtrSet<Value *, 32> AddrOK, ValOK;
  auto Before = [&](Value *V) {
    auto *I = dyn_cast<Instruction>(V);
    return !I || I->getParent() != &BB || I->comesBefore(P.First);
  };
  auto Addr = [&](Value *V) { return Before(V) || AddrOK.contains(V); };
  auto Val = [&](Value *V) { return Addr(V) || ValOK.contains(V); };
  SmallVector<AtomicRMWInst *, 8> Atomics;
  unsigned Checks = 0;
  for (Instruction *I = P.First; !I->isTerminator(); I = I->getNextNode()) {
    if (isRelaxedDeviceRMW(*I)) {
      auto *RMW = cast<AtomicRMWInst>(I);
      if (!Val(RMW->getPointerOperand()))
        break;
      Atomics.push_back(RMW);
      continue;
    }
    if (isDeviceLoad(*I)) {
      auto *LI = cast<LoadInst>(I);
      // (an invariant load, ld.global.nc, needs no check: AGXClusterLoopLoads
      // moves it past the atomics; nothing writes its memory)
      if (!Addr(LI->getPointerOperand()) ||
          LI->hasMetadata(LLVMContext::MD_invariant_load))
        continue;
      if (Checks + Atomics.size() > AtomicLoadVersioningMaxChecks)
        break;
      Checks += Atomics.size();
      P.Loads.push_back(LI);
      P.Before.push_back(Atomics);
      P.Last = I;
      ValOK.insert(I);
      continue;
    }
    if (isPure(*I)) {
      if (all_of(I->operands(), Addr))
        AddrOK.insert(I);
      else if (all_of(I->operands(), Val))
        ValOK.insert(I);
      continue;
    }
    // (other loads stay in place: not available early)
    if (auto *LI = dyn_cast<LoadInst>(I); LI && LI->isSimple())
      continue;
    // stores, fences, other atomics, calls: the region ends
    break;
  }
  return !P.Loads.empty();
}

/// Materializes V (a value planBlock found available) before IP.
static Value *materialize(Value *V, Instruction *IP, BasicBlock &BB,
                          Instruction *First,
                          DenseMap<Value *, Value *> &Memo) {
  auto *I = dyn_cast<Instruction>(V);
  if (!I || I->getParent() != &BB || I->comesBefore(First))
    return V;
  if (Value *M = Memo.lookup(V))
    return M;
  Instruction *C = I->clone();
  for (Use &U : C->operands())
    U.set(materialize(U.get(), IP, BB, First, Memo));
  C->setName(I->getName() + ".early");
  C->insertBefore(IP->getIterator());
  Memo[V] = C;
  return C;
}

static bool versionBlock(BasicBlock &BB) {
  Plan P;
  if (!planBlock(BB, P))
    return false;
  // (no convergent call in the region: its two copies split the lanes)
  for (Instruction *I = P.First;; I = I->getNextNode()) {
    if (auto *CB = dyn_cast<CallBase>(I); CB && CB->isConvergent())
      return false;
    if (I == P.Last)
      break;
  }
  Function &F = *BB.getParent();
  LLVMContext &Ctx = F.getContext();
  const DataLayout &DL = F.getDataLayout();
  // BB: head | region (First .. Last) | join
  BasicBlock *Slow = BB.splitBasicBlock(P.First, BB.getName() + ".alv.slow");
  BasicBlock *Join =
      Slow->splitBasicBlock(P.Last->getNextNode(), BB.getName() + ".alv.join");
  Instruction *IP = BB.getTerminator();
  DenseMap<Value *, Value *> Memo;
  for (LoadInst *L : P.Loads)
    materialize(L, IP, *Slow, P.First, Memo);
  IRBuilder<> B(IP);
  Type *I64 = AtomicLoadVersioningChecks32 ? Type::getInt32Ty(Ctx)
                                           : Type::getInt64Ty(Ctx);
  auto AsInt = [&](Value *Ptr) -> Value * {
    Value *V = B.CreatePtrToInt(Ptr, B.getInt64Ty());
    return I64->isIntegerTy(64) ? V : B.CreateTrunc(V, I64);
  };
  Value *Ok = nullptr;
  // Per atomic, the loads after it as ranges: loads at constant offsets from
  // one base (a row's consecutive indices) checked as the one range that
  // covers them (-agx-atomic-load-versioning-ranges), each other load alone.
  SmallVector<AtomicRMWInst *, 8> Atomics;
  for (auto &As : P.Before)
    for (AtomicRMWInst *A : As)
      if (!is_contained(Atomics, A))
        Atomics.push_back(A);
  for (AtomicRMWInst *A : Atomics) {
    uint64_t SA = DL.getTypeStoreSize(A->getValOperand()->getType());
    Value *PA =
        AsInt(materialize(A->getPointerOperand(), IP, *Slow, P.First, Memo));
    // base -> [lowest offset, end)
    SmallVector<std::pair<Value *, std::pair<int64_t, int64_t>>, 8> Ranges;
    for (auto [L, As] : zip(P.Loads, P.Before)) {
      if (!is_contained(As, A))
        continue;
      int64_t SL = DL.getTypeStoreSize(L->getType());
      Value *Ptr = materialize(L->getPointerOperand(), IP, *Slow, P.First, Memo);
      APInt Off(DL.getIndexTypeSizeInBits(Ptr->getType()), 0);
      Value *Base = Ptr;
      if (AtomicLoadVersioningRanges)
        Base = Ptr->stripAndAccumulateConstantOffsets(DL, Off, true);
      int64_t O = Off.getSExtValue();
      auto *It = find_if(Ranges, [&](auto &R) { return R.first == Base; });
      // (a range at most 256 bytes: offsets of one row)
      if (It != Ranges.end() &&
          std::max(It->second.second, O + SL) - std::min(It->second.first, O) <=
              256) {
        It->second.first = std::min(It->second.first, O);
        It->second.second = std::max(It->second.second, O + SL);
        continue;
      }
      if (It != Ranges.end())
        Base = Ptr, O = 0;
      Ranges.push_back({Base, {O, O + SL}});
    }
    for (auto &[Base, R] : Ranges) {
      int64_t SL = R.second - R.first;
      // overlap iff -SL < PL - PA < SA, i.e. (PL - PA + SL - 1) <u SA + SL - 1;
      // PL + SL - 1 first, the same for every atomic the range is checked
      // against
      Value *D = B.CreateSub(
          B.CreateAdd(AsInt(Base),
                      ConstantInt::getSigned(I64, R.first + SL - 1)),
          PA);
      Value *Disjoint =
          B.CreateICmpUGE(D, ConstantInt::get(I64, SA + SL - 1), "alv.disjoint");
      Ok = Ok ? B.CreateAnd(Ok, Disjoint) : Disjoint;
    }
  }
  // fast: a copy of the region using the early values
  ValueToValueMapTy VMap;
  BasicBlock *Fast = CloneBasicBlock(Slow, VMap, ".fast", &F);
  Fast->setName(BB.getName() + ".alv.fast");
  Fast->moveAfter(&BB);
  for (Instruction &I : *Fast)
    RemapInstruction(&I, VMap,
                     RF_NoModuleLevelChanges | RF_IgnoreMissingLocals);
  SmallVector<Instruction *, 32> Dead;
  for (auto &[Orig, Early] : Memo) {
    auto *C = cast<Instruction>(VMap[Orig]);
    C->replaceAllUsesWith(Early);
    Dead.push_back(C);
  }
  for (Instruction *I : Dead)
    I->eraseFromParent();
  IP->eraseFromParent();
  auto *Br = CondBrInst::Create(Ok, Fast, Slow, &BB);
  if (AtomicLoadVersioningSlowWeight)
    Br->setMetadata(LLVMContext::MD_prof,
                    MDBuilder(Ctx).createBranchWeights(
                        1000, AtomicLoadVersioningSlowWeight));
  // join: the region's values its two copies define
  for (Instruction &I : *Slow) {
    if (I.isTerminator())
      continue;
    SmallVector<Use *, 8> Outside;
    for (Use &U : I.uses())
      if (cast<Instruction>(U.getUser())->getParent() != Slow)
        Outside.push_back(&U);
    if (Outside.empty())
      continue;
    PHINode *Phi = PHINode::Create(I.getType(), 2, I.getName() + ".alv");
    Phi->insertBefore(Join->begin());
    Phi->addIncoming(&I, Slow);
    Value *FV = VMap[&I];
    if (Value *M = Memo.lookup(&I))
      FV = M;
    Phi->addIncoming(FV, Fast);
    for (Use *U : Outside)
      U->set(Phi);
  }
  (void)Join;
  return true;
}

bool AGXAtomicLoadVersioning::runOnFunction(Function &F) {
  if (!EnableAtomicLoadVersioning || skipFunction(F))
    return false;
  auto &LI = getAnalysis<LoopInfoWrapperPass>().getLoopInfo();
  SmallVector<BasicBlock *, 8> Blocks;
  for (Loop *L : LI.getLoopsInPreorder())
    if (L->isInnermost())
      for (BasicBlock *BB : L->blocks())
        Blocks.push_back(BB);
  bool Changed = false;
  for (BasicBlock *BB : Blocks)
    Changed |= versionBlock(*BB);
  return Changed;
}
