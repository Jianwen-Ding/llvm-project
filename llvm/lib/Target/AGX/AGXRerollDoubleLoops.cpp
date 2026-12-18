//===-- AGXRerollDoubleLoops.cpp - Unrolled double reductions as loops ----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Front ends unroll short reduction loops (clang's runtime unrolling by 8,
// with a remainder loop), and the PTX arrives that way:
//
//   loop: s1 = s + t[i - 4];  s2 = s1 + t[i - 3];  ...  s8 = s7 + t[i + 3]
//         i += 8;  br i == n, exit, loop
//
// Double arithmetic is software on AGX, a hundred instructions an addition,
// so the eight copies are some 6 KB of code, fetched once per core for a loop
// that often runs once: a kernel that ends in such a reduction (ddot's sum of
// the SIMD groups' partial sums) is bound by its instruction fetch. Here the
// copies of a one-block loop whose work is reduction chains of F isomorphic
// copies become an inner loop of F trips running copy 0 with copy k's
// addresses (each copy's address leaves step linearly from the loop's phis):
//
//   loop:  i' = i + 8;  c = i' == n
//   inner: k = phi [0, loop], [k', inner];  r = phi [s, loop], [r', inner]
//          r' = r + t[i - 4 + k];  k' = k + 1;  br k' == 8, latch, inner
//   latch: br c, exit, loop
//
// The outer loop's own phis, increments and exit test are untouched, so its
// trip count is too, and each chain's operations run in their order, so the
// results are bit for bit the same. Only for copies with double arithmetic,
// no memory writes and no convergent calls: the loads of later copies then
// issue after earlier copies' work, which changes nothing a loop without
// writes can see. Copy k's address leaves are Base + Off_0 + k Step, Base the
// same value in every copy (a phi, an invariant, or copy 0's own address,
// which is then computed once before the inner loop).
//
// ddot (the 8 SIMD groups' partial sums added by thread 0): 28 -> 16 KB of
// code, instruction fetch 11.5 -> 6.7 us, 17.68 -> 15.66 us (L16-E368).
//
//===----------------------------------------------------------------------===//

#include "AGX.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Operator.h"
#include "llvm/InitializePasses.h"
#include "llvm/Pass.h"
#include "llvm/Support/CommandLine.h"

using namespace llvm;

#define DEBUG_TYPE "agx-reroll-double-loops"

static cl::opt<bool> RerollDoubleLoops(
    "agx-reroll-copies", cl::init(true), cl::Hidden,
    cl::desc("Turn the unrolled copies of a one-block loop of double "
             "reductions back into an inner loop"));

static cl::opt<unsigned> RerollMaxCopies(
    "agx-reroll-max-copies", cl::init(64), cl::Hidden,
    cl::desc("Most copies of a reduction rerolled"));

namespace {

class AGXRerollDoubleLoops : public FunctionPass {
public:
  static char ID;
  AGXRerollDoubleLoops() : FunctionPass(ID) {}
  StringRef getPassName() const override { return "AGX Reroll Double Loops"; }
  bool runOnFunction(Function &F) override;
  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.addRequired<LoopInfoWrapperPass>();
  }
};

/// One reduction: the phi and its chain c_0 .. c_(F-1) of one binary opcode,
/// c_0 using the phi, c_j using c_(j-1), all in operand ChainIdx; c_(F-1) is
/// the phi's latch value.
struct Chain {
  PHINode *Phi;
  SmallVector<BinaryOperator *, 8> Ops;
  unsigned ChainIdx;
};

/// An address leaf of copy 0, Base + Off, that copy k computes as
/// Base + Off + k * Step.
struct Leaf {
  Value *Base;
  int64_t Off;
  int64_t Step;
  bool Known; // Step set (from copy 1)
};

/// Matches the copies of a loop's block against copy 0.
class CopyMatcher {
public:
  CopyMatcher(BasicBlock *BB, const DataLayout &DL) : BB(BB), DL(DL) {}

  /// Copy 0's instructions (whose clones form the inner loop), the shared
  /// ones (computed once, before it) and the leaves.
  SmallPtrSet<Instruction *, 32> Copy0;
  SmallPtrSet<Instruction *, 8> Shared;
  DenseMap<Instruction *, Leaf> InstLeaves;
  // a leaf's base used directly by copy 0 (offset 0), per use
  DenseMap<std::pair<Instruction *, unsigned>, Leaf> UseLeaves;
  // every instruction of a copy other than 0, and of which copy
  DenseMap<Instruction *, unsigned> CopyOf;

  bool match(Value *A, Value *B, unsigned K, Instruction *UserA, unsigned Idx,
             DenseMap<Value *, Value *> &M);

private:
  BasicBlock *BB;
  const DataLayout &DL;

  bool inBlock(Value *V) const {
    auto *I = dyn_cast<Instruction>(V);
    return I && I->getParent() == BB;
  }
  /// V as Base + Off: a GEP with constant indices or an integer addition of a
  /// constant (of the block), otherwise V itself with offset 0.
  void decompose(Value *V, Value *&Base, int64_t &Off) const;
  /// V, and the block's instructions it is computed from, the same in every
  /// copy: computed once before the inner loop.
  bool markShared(Value *V);
  bool leafMatch(Leaf &L, int64_t OffB, unsigned K);
};

} // namespace

char AGXRerollDoubleLoops::ID = 0;

INITIALIZE_PASS_BEGIN(AGXRerollDoubleLoops, DEBUG_TYPE,
                      "AGX Reroll Double Loops", false, false)
INITIALIZE_PASS_DEPENDENCY(LoopInfoWrapperPass)
INITIALIZE_PASS_END(AGXRerollDoubleLoops, DEBUG_TYPE, "AGX Reroll Double Loops",
                    false, false)

FunctionPass *llvm::createAGXRerollDoubleLoopsPass() {
  return new AGXRerollDoubleLoops();
}

void CopyMatcher::decompose(Value *V, Value *&Base, int64_t &Off) const {
  Base = V;
  Off = 0;
  if (!inBlock(V))
    return;
  if (auto *G = dyn_cast<GetElementPtrInst>(V)) {
    APInt A(DL.getIndexTypeSizeInBits(G->getType()), 0);
    if (G->accumulateConstantOffset(DL, A) && A.getSignificantBits() <= 48) {
      Base = G->getPointerOperand();
      Off = A.getSExtValue();
    }
    return;
  }
  if (auto *Bin = dyn_cast<BinaryOperator>(V)) {
    auto *C = dyn_cast<ConstantInt>(Bin->getOperand(1));
    if (Bin->getOpcode() == Instruction::Add && C &&
        C->getValue().getSignificantBits() <= 48) {
      Base = Bin->getOperand(0);
      Off = C->getSExtValue();
    }
  }
}

bool CopyMatcher::markShared(Value *V) {
  auto *I = dyn_cast<Instruction>(V);
  if (!I || I->getParent() != BB || isa<PHINode>(I) || Shared.count(I))
    return true;
  if (Copy0.count(I) || CopyOf.count(I) || InstLeaves.count(I) ||
      I->isTerminator() || I->mayWriteToMemory())
    return false;
  if (auto *CI = dyn_cast<CallInst>(I); CI && CI->isConvergent())
    return false;
  Shared.insert(I);
  for (Value *Op : I->operands())
    if (!markShared(Op))
      return false;
  return true;
}

bool CopyMatcher::leafMatch(Leaf &L, int64_t OffB, unsigned K) {
  int64_t D = OffB - L.Off;
  if (!L.Known) {
    if (K != 1)
      return false;
    L.Step = D;
    L.Known = true;
    return true;
  }
  return D == (int64_t)K * L.Step;
}

bool CopyMatcher::match(Value *A, Value *B, unsigned K, Instruction *UserA,
                        unsigned Idx, DenseMap<Value *, Value *> &M) {
  auto It = M.find(A);
  // (only copy 0's own instructions are memoized: a shared value or a leaf's
  // base may stand in different places in a copy)
  if (It != M.end())
    return It->second == B;

  if (A == B) {
    // the same value in every copy: an invariant, a phi, or a body
    // instruction computed once before the inner loop
    return markShared(A);
  }

  // Leaves: Base + OffA in copy 0, Base + OffB in copy K, Base the same value
  // in both (and so in every copy).
  Value *BaseA, *BaseB;
  int64_t OffA, OffB;
  decompose(A, BaseA, OffA);
  decompose(B, BaseB, OffB);
  if (BaseA == BaseB && A->getType() == B->getType()) {
    if (!markShared(BaseA))
      return false;
    if (auto *IB = dyn_cast<Instruction>(B); IB && B != BaseB) {
      auto [CIt, New] = CopyOf.try_emplace(IB, K);
      if (!New && CIt->second != K)
        return false;
    }
    if (auto *IA = dyn_cast<Instruction>(A); IA && A != BaseA) {
      if (Shared.count(IA) || Copy0.count(IA))
        return false;
      auto [LIt, New] = InstLeaves.try_emplace(IA, Leaf{BaseA, OffA, 0, false});
      if (!leafMatch(LIt->second, OffB, K))
        return false;
    } else {
      auto Key = std::make_pair(UserA, Idx);
      auto [LIt, New] = UseLeaves.try_emplace(Key, Leaf{BaseA, 0, 0, false});
      if (!leafMatch(LIt->second, OffB, K))
        return false;
    }
    if (A != BaseA)
      M[A] = B;
    return true;
  }

  auto *IA = dyn_cast<Instruction>(A);
  auto *IB = dyn_cast<Instruction>(B);
  if (!IA || !IB || !inBlock(IA) || !inBlock(IB) || isa<PHINode>(IA) ||
      isa<PHINode>(IB) || IA->isTerminator())
    return false;
  if (!IA->isSameOperationAs(IB) || IA->getNumOperands() != IB->getNumOperands())
    return false;
  if (auto *LA = dyn_cast<LoadInst>(IA); LA && !LA->isSimple())
    return false;
  if (auto *CA = dyn_cast<CallInst>(IA)) {
    if (CA->getCalledOperand() != cast<CallInst>(IB)->getCalledOperand() ||
        !CA->onlyReadsMemory() || CA->isConvergent())
      return false;
  } else if (IA->mayWriteToMemory() || IA->mayHaveSideEffects()) {
    return false;
  }
  if (Shared.count(IA) || InstLeaves.count(IA))
    return false;
  auto [CIt, New] = CopyOf.try_emplace(IB, K);
  if (!New && CIt->second != K)
    return false;
  Copy0.insert(IA);
  M[A] = B;
  for (unsigned I = 0, E = IA->getNumOperands(); I != E; ++I)
    if (!match(IA->getOperand(I), IB->getOperand(I), K, IA, I, M))
      return false;
  return true;
}

/// The reduction chain of Phi in BB, if its latch value is one.
static bool chainOf(PHINode *Phi, BasicBlock *BB, Chain &C) {
  C.Phi = Phi;
  Value *Cur = Phi;
  Value *Latch = Phi->getIncomingValueForBlock(BB);
  for (unsigned N = 0; N <= RerollMaxCopies; ++N) {
    Instruction *Next = nullptr;
    for (User *U : Cur->users()) {
      auto *I = dyn_cast<Instruction>(U);
      if (!I || I->getParent() != BB || I == Phi)
        continue;
      if (Next)
        return false; // two users in the loop
      Next = I;
    }
    auto *Op = dyn_cast_or_null<BinaryOperator>(Next);
    if (!Op || (!C.Ops.empty() && Op->getOpcode() != C.Ops[0]->getOpcode()))
      return false;
    unsigned Idx = Op->getOperand(0) == Cur ? 0 : 1;
    if (Op->getOperand(Idx) != Cur || Op->getOperand(1 - Idx) == Cur)
      return false;
    if (C.Ops.empty())
      C.ChainIdx = Idx;
    else if (Idx != C.ChainIdx)
      return false;
    C.Ops.push_back(Op);
    if (Op == Latch)
      return C.Ops.size() >= 2;
    // a partial sum used outside the loop cannot be served
    for (User *U : Op->users())
      if (cast<Instruction>(U)->getParent() != BB)
        return false;
    Cur = Op;
  }
  return false;
}

static bool isDoubleArith(const Instruction &I) {
  return isa<FPMathOperator>(I) && I.getType()->getScalarType()->isDoubleTy();
}

static bool rerollLoop(Loop *L) {
  BasicBlock *BB = L->getHeader();
  // (no preheader needed: the inner loop starts from the block itself)
  if (L->getLoopLatch() != BB || L->getNumBlocks() != 1)
    return false;
  if (!isa<CondBrInst>(BB->getTerminator()))
    return false;
  for (Instruction &I : *BB) {
    if (auto *CI = dyn_cast<CallInst>(&I)) {
      if (!CI->onlyReadsMemory() || CI->isConvergent())
        return false;
    } else if (I.mayWriteToMemory() || (I.mayHaveSideEffects() && !I.isTerminator())) {
      return false;
    }
    if (auto *LI = dyn_cast<LoadInst>(&I); LI && !LI->isSimple())
      return false;
  }

  SmallVector<Chain, 2> Chains;
  for (PHINode &P : BB->phis()) {
    Chain C;
    if (chainOf(&P, BB, C)) {
      if (!Chains.empty() && C.Ops.size() != Chains[0].Ops.size())
        return false;
      Chains.push_back(std::move(C));
    }
  }
  if (Chains.empty())
    return false;
  unsigned F = Chains[0].Ops.size();

  const DataLayout &DL = BB->getDataLayout();
  CopyMatcher CM(BB, DL);
  SmallPtrSet<Instruction *, 16> ChainOps;
  for (Chain &C : Chains)
    for (BinaryOperator *Op : C.Ops)
      ChainOps.insert(Op);
  for (Chain &C : Chains)
    for (unsigned K = 1; K < F; ++K) {
      DenseMap<Value *, Value *> M;
      Value *A = C.Ops[0]->getOperand(1 - C.ChainIdx);
      Value *B = C.Ops[K]->getOperand(1 - C.ChainIdx);
      if (!C.Ops[0]->isSameOperationAs(C.Ops[K]) ||
          !CM.match(A, B, K, C.Ops[0], 1 - C.ChainIdx, M))
        return false;
    }
  for (Instruction *I : ChainOps)
    if (CM.Copy0.count(I) || CM.Shared.count(I) || CM.CopyOf.count(I) ||
        CM.InstLeaves.count(I))
      return false;
  for (auto &[I, L] : CM.InstLeaves)
    if (!L.Known || CM.Copy0.count(I) || CM.Shared.count(I))
      return false;
  for (Instruction *I : CM.Shared)
    if (CM.Copy0.count(I) || CM.CopyOf.count(I) || ChainOps.count(I))
      return false;
  for (auto &[Key, L] : CM.UseLeaves)
    if (!L.Known)
      return false;

  // Every instruction of a copy is used only within its copy (chain ops of
  // that copy included), and copy 0 has double arithmetic.
  auto CopyIndex = [&](Instruction *I) -> int {
    if (CM.Copy0.count(I) || CM.InstLeaves.count(I))
      return 0;
    auto It = CM.CopyOf.find(I);
    return It == CM.CopyOf.end() ? -1 : (int)It->second;
  };
  bool Double = false;
  for (Chain &C : Chains)
    Double |= isDoubleArith(*C.Ops[0]);
  for (Instruction &I : *BB) {
    int K = CopyIndex(&I);
    if (K < 0)
      continue;
    if (K == 0 && isDoubleArith(I))
      Double = true;
    for (User *U : I.users()) {
      auto *UI = cast<Instruction>(U);
      if (UI->getParent() != BB)
        return false;
      if (ChainOps.count(UI)) {
        bool Ok = false;
        for (Chain &C : Chains)
          if (C.Ops[K] == UI)
            Ok = true;
        if (!Ok)
          return false;
        continue;
      }
      if (CopyIndex(UI) != K)
        return false;
    }
  }
  if (!Double)
    return false;
  // Everything else (phis, shared values, the loop's increments and exit test)
  // must not read a copy or a chain op.
  for (Instruction &I : *BB) {
    if (CopyIndex(&I) >= 0 || ChainOps.count(&I))
      continue;
    for (Use &U : I.operands()) {
      auto *OI = dyn_cast<Instruction>(U.get());
      if (!OI || OI->getParent() != BB)
        continue;
      if (CopyIndex(OI) >= 0)
        return false;
      if (ChainOps.count(OI)) {
        // only a phi's latch value: the chain's last op
        bool Last = false;
        for (Chain &C : Chains)
          Last |= (&I == C.Phi && OI == C.Ops.back());
        if (!Last)
          return false;
      }
    }
  }
  // (an instruction of the block that no copy reaches reads no copy, so it
  // stays before the inner loop, computed once a trip as before)
  unsigned NCopy0 = CM.Copy0.size() + CM.InstLeaves.size();

  LLVM_DEBUG(dbgs() << "AGX reroll: " << F << " copies of " << NCopy0
                    << " instructions in " << BB->getName() << "\n");

  // The inner loop between the block's own instructions and its branch.
  LLVMContext &Ctx = BB->getContext();
  Function *Fn = BB->getParent();
  BasicBlock *Latch = BB->splitBasicBlock(BB->getTerminator(), BB->getName() + ".reroll.latch");
  BasicBlock *Inner = BasicBlock::Create(Ctx, BB->getName() + ".reroll", Fn, Latch);
  BB->getTerminator()->setSuccessor(0, Inner);

  IRBuilder<> IB(Inner);
  Type *I32 = Type::getInt32Ty(Ctx);
  PHINode *KPhi = IB.CreatePHI(I32, 2, "reroll.k");
  KPhi->addIncoming(ConstantInt::get(I32, 0), BB);
  SmallVector<PHINode *, 2> RPhis;
  for (Chain &C : Chains) {
    PHINode *R = IB.CreatePHI(C.Phi->getType(), 2, C.Phi->getName() + ".reroll");
    R->addIncoming(C.Phi, BB);
    RPhis.push_back(R);
  }

  auto LeafValue = [&](const Leaf &Lf) -> Value * {
    Type *Ty = Lf.Base->getType();
    Type *IdxTy = Ty->isPointerTy() ? DL.getIndexType(Ty) : Ty;
    Value *KI = IB.CreateZExtOrTrunc(KPhi, IdxTy);
    Value *Off = IB.CreateAdd(IB.CreateMul(KI, ConstantInt::getSigned(IdxTy, Lf.Step)),
                              ConstantInt::getSigned(IdxTy, Lf.Off));
    if (Ty->isPointerTy())
      return IB.CreateGEP(IB.getInt8Ty(), Lf.Base, Off, "reroll.addr");
    return IB.CreateAdd(Lf.Base, Off, "reroll.index");
  };

  DenseMap<Value *, Value *> VMap;
  SmallVector<Value *, 2> Finals(Chains.size());
  for (Instruction &I : make_early_inc_range(*BB)) {
    if (auto It = CM.InstLeaves.find(&I); It != CM.InstLeaves.end()) {
      VMap[&I] = LeafValue(It->second);
      continue;
    }
    unsigned ChainNo = ~0u;
    for (unsigned C = 0; C != Chains.size(); ++C)
      if (Chains[C].Ops[0] == &I)
        ChainNo = C;
    if (!CM.Copy0.count(&I) && ChainNo == ~0u)
      continue;
    Instruction *NI = I.clone();
    for (unsigned Op = 0, E = I.getNumOperands(); Op != E; ++Op) {
      Value *V = I.getOperand(Op);
      if (ChainNo != ~0u && Op == Chains[ChainNo].ChainIdx) {
        NI->setOperand(Op, RPhis[ChainNo]);
        continue;
      }
      if (auto It = CM.UseLeaves.find({&I, Op}); It != CM.UseLeaves.end()) {
        NI->setOperand(Op, LeafValue(It->second));
        continue;
      }
      if (auto It = VMap.find(V); It != VMap.end())
        NI->setOperand(Op, It->second);
    }
    // a flag or an annotation of copy 0 need not hold for the others
    NI->dropPoisonGeneratingAnnotations();
    NI->dropUnknownNonDebugMetadata({LLVMContext::MD_tbaa});
    IB.Insert(NI, I.hasName() ? I.getName() + ".reroll" : "");
    VMap[&I] = NI;
    if (ChainNo != ~0u)
      Finals[ChainNo] = NI;
  }
  Value *KNext = IB.CreateAdd(KPhi, ConstantInt::get(I32, 1), "reroll.k.next");
  KPhi->addIncoming(KNext, Inner);
  for (unsigned C = 0; C != Chains.size(); ++C)
    RPhis[C]->addIncoming(Finals[C], Inner);
  IB.CreateCondBr(IB.CreateICmpEQ(KNext, ConstantInt::get(I32, F)), Latch, Inner);

  // The chains' results replace the last ops; the copies go.
  for (unsigned C = 0; C != Chains.size(); ++C)
    Chains[C].Ops.back()->replaceAllUsesWith(Finals[C]);
  SmallVector<Instruction *, 64> Dead;
  for (Instruction &I : *BB)
    if (CopyIndex(&I) >= 0 || ChainOps.count(&I))
      Dead.push_back(&I);
  for (Instruction *I : Dead)
    I->replaceAllUsesWith(PoisonValue::get(I->getType()));
  for (Instruction *I : Dead)
    I->eraseFromParent();
  return true;
}

bool AGXRerollDoubleLoops::runOnFunction(Function &F) {
  if (!RerollDoubleLoops || skipFunction(F))
    return false;
  LoopInfo &LI = getAnalysis<LoopInfoWrapperPass>().getLoopInfo();
  SmallVector<Loop *, 8> Loops;
  for (Loop *L : LI.getLoopsInPreorder())
    if (L->isInnermost())
      Loops.push_back(L);
  bool Changed = false;
  for (Loop *L : Loops)
    Changed |= rerollLoop(L);
  return Changed;
}
