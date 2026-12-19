//===- AGXIRUtils.cpp - IR helpers shared by the AGX IR passes ------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "AGXIRUtils.h"
#include "AGX.h"
#include "Utils/AGXBaseInfo.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/IntrinsicsAGX.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/LoopUtils.h"

using namespace llvm;

bool AGX::isSimpleDeviceLoad(const Instruction &I) {
  auto *LI = dyn_cast<LoadInst>(&I);
  return LI && LI->isSimple() &&
         LI->getPointerAddressSpace() == AGX::DEVICE_ADDRESS;
}

bool AGX::dependsOnThreadPosition(const Value *V) {
  SmallPtrSet<const Value *, 32> Seen;
  SmallVector<std::pair<const Value *, unsigned>, 16> Work{{V, 0}};
  while (!Work.empty()) {
    auto [X, Depth] = Work.pop_back_val();
    if (!Seen.insert(X).second)
      continue;
    if (auto *C = dyn_cast<CallBase>(X)) {
      if (const Function *F = C->getCalledFunction();
          F && F->getName().starts_with("llvm.agx.thread."))
        return true;
      continue;
    }
    auto *I = dyn_cast<Instruction>(X);
    if (!I || Depth >= 12)
      continue;
    for (const Value *Op : I->operands())
      Work.push_back({Op, Depth + 1});
  }
  return false;
}

std::optional<AtomicRMWInst::BinOp> AGX::matchIntMinMax(Value *N, Value *&A,
                                                        Value *&B) {
  using namespace PatternMatch;
  if (match(N, m_SMax(m_Value(A), m_Value(B))))
    return AtomicRMWInst::Max;
  if (match(N, m_SMin(m_Value(A), m_Value(B))))
    return AtomicRMWInst::Min;
  if (match(N, m_UMax(m_Value(A), m_Value(B))))
    return AtomicRMWInst::UMax;
  if (match(N, m_UMin(m_Value(A), m_Value(B))))
    return AtomicRMWInst::UMin;
  CmpPredicate P;
  Value *T, *F;
  if (!match(N, m_Select(m_ICmp(P, m_Value(A), m_Value(B)), m_Value(T),
                         m_Value(F))) ||
      ICmpInst::isEquality(P))
    return std::nullopt;
  bool Same = T == A && F == B, Swapped = T == B && F == A;
  if (!Same && !Swapped)
    return std::nullopt;
  bool IsMax = (ICmpInst::isGT(P) || ICmpInst::isGE(P)) == Same;
  if (ICmpInst::isSigned(P))
    return IsMax ? AtomicRMWInst::Max : AtomicRMWInst::Min;
  return IsMax ? AtomicRMWInst::UMax : AtomicRMWInst::UMin;
}

bool AGX::isSimpleDeviceStore(const Instruction &I) {
  auto *SI = dyn_cast<StoreInst>(&I);
  return SI && SI->isSimple() &&
         SI->getPointerAddressSpace() == AGX::DEVICE_ADDRESS;
}

bool AGX::isConvergentCall(const Instruction &I) {
  auto *CB = dyn_cast<CallBase>(&I);
  return CB && CB->isConvergent();
}

bool AGX::mayWriteOrOrderMemory(const Instruction &I) {
  auto *LI = dyn_cast<LoadInst>(&I);
  return I.mayWriteToMemory() || (LI && !LI->isSimple());
}

bool AGX::isPureArithmetic(const Instruction &I) {
  if (isa<PHINode>(I) || I.isTerminator() || I.mayReadOrWriteMemory() ||
      I.mayHaveSideEffects())
    return false;
  if (auto *CB = dyn_cast<CallBase>(&I))
    return isa<IntrinsicInst>(CB) && !CB->isConvergent();
  return !I.isIntDivRem();
}

SmallVector<Loop *, 8> AGX::innermostLoops(const LoopInfo &LI) {
  SmallVector<Loop *, 8> Loops;
  for (Loop *L : LI.getLoopsInPreorder())
    if (L->isInnermost())
      Loops.push_back(L);
  return Loops;
}

Value *AGX::createSimdGroupAll(IRBuilderBase &B, Value *Cond,
                               CallInst **Ballot) {
  auto *Votes = cast<CallInst>(
      B.CreateIntrinsic(Intrinsic::agx_simd_ballot, {}, {Cond}));
  if (Ballot)
    *Ballot = Votes;
  return B.CreateICmpEQ(
      Votes, B.CreateIntrinsic(Intrinsic::agx_simd_ballot, {}, {B.getTrue()}));
}

Loop *AGX::cloneLoopForVersioning(Loop *L, const Twine &PHName,
                                  const Twine &Suffix, ValueToValueMapTy &VMap,
                                  SmallVectorImpl<BasicBlock *> &Blocks,
                                  LoopInfo &LI, DominatorTree &DT) {
  BasicBlock *Check = L->getLoopPreheader();
  BasicBlock *PH =
      SplitBlock(Check, Check->getTerminator(), &DT, &LI, nullptr, PHName);
  Loop *Copy =
      cloneLoopWithPreheader(PH, Check, L, VMap, Suffix, &LI, &DT, Blocks);
  remapInstructionsInBlocks(Blocks, VMap);
  BasicBlock *Exiting = L->getExitingBlock();
  auto *CopyExiting = cast<BasicBlock>(VMap[Exiting]);
  for (PHINode &PN : L->getExitBlock()->phis()) {
    Value *V = PN.getIncomingValueForBlock(Exiting);
    Value *Mapped = VMap.lookup(V);
    PN.addIncoming(Mapped ? Mapped : V, CopyExiting);
  }
  return Copy;
}

void AGX::versionLoopOn(Loop *L, Value *Unsafe, const Twine &Tag, LoopInfo &LI,
                        DominatorTree &DT) {
  BasicBlock *CheckBB = L->getLoopPreheader();
  ValueToValueMapTy VMap;
  SmallVector<BasicBlock *, 8> Blocks;
  Loop *Orig =
      cloneLoopForVersioning(L, L->getHeader()->getName() + Tag + ".ph",
                             Tag + ".orig", VMap, Blocks, LI, DT);
  Instruction *Term = CheckBB->getTerminator();
  IRBuilder<>(Term).CreateCondBr(Unsafe, Orig->getLoopPreheader(),
                                 L->getLoopPreheader());
  Term->eraseFromParent();
  DT.changeImmediateDominator(L->getExitBlock(), CheckBB);
  formDedicatedExitBlocks(Orig, &DT, &LI, nullptr, true);
  formDedicatedExitBlocks(L, &DT, &LI, nullptr, true);
}

void AGX::joinCopies(BasicBlock *Orig, BasicBlock *Copy, BasicBlock *Join,
                     ValueToValueMapTy &VMap, const Twine &Suffix) {
  for (Instruction &I : *Orig) {
    SmallVector<Use *, 8> Outside;
    for (Use &U : I.uses())
      if (cast<Instruction>(U.getUser())->getParent() != Orig)
        Outside.push_back(&U);
    if (Outside.empty())
      continue;
    PHINode *PN = PHINode::Create(I.getType(), 2, I.getName() + Suffix);
    PN->insertBefore(Join->begin());
    PN->addIncoming(&I, Orig);
    PN->addIncoming(VMap[&I], Copy);
    for (Use *U : Outside)
      U->set(PN);
  }
}

AGX::ScopedAnalysisRanges::ScopedAnalysisRanges(Function &F,
                                                 bool ForAnalysis) {
  addSpecialRegisterRanges(F, &Calls, ForAnalysis);
}

void AGX::replaceAndErase(Instruction *I, Value *V) {
  V->takeName(I);
  I->replaceAllUsesWith(V);
  I->eraseFromParent();
}

AGX::ScopedAnalysisRanges::~ScopedAnalysisRanges() {
  for (WeakVH &V : Calls)
    if (auto *CB = dyn_cast_or_null<CallBase>(V))
      CB->removeRetAttr(Attribute::Range);
}

bool AGX::isShuffleIntrinsic(Intrinsic::ID ID) {
  switch (ID) {
  case Intrinsic::agx_simd_shuffle:
  case Intrinsic::agx_simd_shuffle_xor:
  case Intrinsic::agx_simd_shuffle_up:
  case Intrinsic::agx_simd_shuffle_down:
  case Intrinsic::agx_simd_shuffle_rotate_up:
  case Intrinsic::agx_quad_shuffle:
  case Intrinsic::agx_quad_shuffle_xor:
  case Intrinsic::agx_quad_shuffle_up:
  case Intrinsic::agx_quad_shuffle_down:
  case Intrinsic::agx_quad_shuffle_rotate_up:
    return true;
  default:
    return false;
  }
}

bool AGX::isThreadgroupUniformIntrinsic(Intrinsic::ID ID) {
  switch (ID) {
  case Intrinsic::agx_threadgroup_position_in_grid_x:
  case Intrinsic::agx_threadgroup_position_in_grid_y:
  case Intrinsic::agx_threadgroup_position_in_grid_z:
  case Intrinsic::agx_threads_per_threadgroup_x:
  case Intrinsic::agx_threads_per_threadgroup_y:
  case Intrinsic::agx_threads_per_threadgroup_z:
  case Intrinsic::agx_threadgroups_per_grid_x:
  case Intrinsic::agx_threadgroups_per_grid_y:
  case Intrinsic::agx_threadgroups_per_grid_z:
    return true;
  default:
    return false;
  }
}

Function *AGX::recreateWithParams(Function &F, ArrayRef<Type *> Params,
                                  ArrayRef<AttributeSet> ParamAttrs) {
  AttributeList Attrs = F.getAttributes();
  FunctionType *NFTy = FunctionType::get(F.getReturnType(), Params, false);
  Function *NF = Function::Create(NFTy, F.getLinkage(), F.getAddressSpace());
  NF->copyAttributesFrom(&F);
  NF->setAttributes(AttributeList::get(F.getContext(), Attrs.getFnAttrs(),
                                       Attrs.getRetAttrs(), ParamAttrs));
  NF->copyMetadata(&F, 0);
  NF->takeName(&F);
  F.getParent()->getFunctionList().insert(F.getIterator(), NF);
  NF->splice(NF->begin(), &F);
  return NF;
}
