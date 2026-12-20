//===-- AGXCodeGenPrepare.h - AGX IR preparation transforms -----*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The transforms that AGXCodeGenPrepare runs (in the order of its
// runOnFunction, AGXCodeGenPrepare.cpp), defined by theme in
// AGXCodeGenPrepare*.cpp, and what those files share.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_AGX_AGXCODEGENPREPARE_H
#define LLVM_LIB_TARGET_AGX_AGXCODEGENPREPARE_H

#include "AGX.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/AssumptionCache.h"
#include "llvm/Analysis/DomConditionCache.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Analysis/ScalarEvolutionExpressions.h"
#include "llvm/Analysis/SimplifyQuery.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/GlobalVariable.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Operator.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/IR/ValueHandle.h"
#include <optional>

namespace llvm {

class AGXSubtarget;
class TargetTransformInfo;

namespace AGXCGP {

/// A scalar evolution of a rewrite's own, with the analyses only it uses.
struct OwnScalarEvolution {
  TargetLibraryInfoImpl TLII;
  TargetLibraryInfo TLI;
  AssumptionCache AC;
  ScalarEvolution SE;
  OwnScalarEvolution(Function &F, DominatorTree &DT, LoopInfo &LI)
      : TLII(F.getParent()->getTargetTriple()), TLI(TLII, &F), AC(F),
        SE(F, TLI, AC, DT, LI) {}
};

/// The special registers' ranges for an analysis only: given at its
/// construction (see AGX::addSpecialRegisterRanges) and taken off again at
/// the end of its scope.
struct AnalysisRanges {
  SmallVector<WeakVH, 8> Ranged;
  explicit AnalysisRanges(Function &F, bool ForAnalysis = false) {
    AGX::addSpecialRegisterRanges(F, &Ranged, ForAnalysis);
  }
  ~AnalysisRanges() { AGX::removeSpecialRegisterRanges(Ranged); }
};

/// The threadgroup memory accesses of a function, each with the
/// threadgroup global it stays within (or none: it may access any), when no
/// other instruction can read or write threadgroup memory (no calls but
/// intrinsics that do not access memory, no generic accesses, no atomics).
struct ThreadgroupAccesses {
  bool Valid = false;
  SmallVector<std::pair<LoadInst *, GlobalVariable *>, 8> Loads;
  std::optional<DominatorTree> DT;
  DomConditionCache DC;
  std::optional<LoopInfo> LI;
  std::optional<OwnScalarEvolution> OwnSE;
  SmallVector<GlobalVariable *, 4> Globals;

  /// The query for an access at I: known bits from the conditions of the
  /// branches that dominate it (a store under lane == 0 at (tid >> 5) * 4).
  SimplifyQuery query(Instruction *I) {
    return SimplifyQuery(I->getDataLayout(), /*TLI=*/nullptr, &*DT,
                         /*AC=*/nullptr, I, /*UseInstrInfo=*/true,
                         /*CanUseUndef=*/true, &DC);
  }

  /// The global a threadgroup pointer accessed by Size bytes stays within:
  /// G + c (constant GEPs), or inttoptr(X + ptrtoint G) + c with X's known
  /// unsigned range in bounds.
  static bool inBounds(GlobalVariable *G, const ConstantRange &R, uint64_t Size,
                       const DataLayout &DL) {
    if (G->getAddressSpace() != 3 || !G->getValueType()->isSized())
      return false;
    uint64_t GSize = DL.getTypeAllocSize(G->getValueType());
    return GSize >= Size && !R.isWrappedSet() &&
           R.getUnsignedMax().ule(GSize - Size);
  }

  /// The global a threadgroup pointer accessed by Size bytes at At stays
  /// within: G + c (constant GEPs), or inttoptr(X) + c where X is
  /// X' + ptrtoint G with X''s known unsigned range in bounds, or where X's
  /// evolution less ptrtoint G is bounded in bounds (a loop's pointer).
  GlobalVariable *within(Value *P, uint64_t Size, Instruction *At) {
    SimplifyQuery SQ = query(At);
    const DataLayout &DL = SQ.DL;
    // The offsets of GEPs, constant or by indices of known signed ranges.
    ConstantRange R(APInt(64, 0));
    for (unsigned Depth = 0; Depth < 8; ++Depth) {
      APInt Off(DL.getIndexTypeSizeInBits(P->getType()), 0);
      P = P->stripAndAccumulateConstantOffsets(DL, Off,
                                               /*AllowNonInbounds=*/true);
      R = R.add(ConstantRange(Off.sextOrTrunc(64)));
      auto *GEP = dyn_cast<GEPOperator>(P);
      if (!GEP)
        break;
      unsigned W = DL.getIndexTypeSizeInBits(GEP->getType());
      SmallMapVector<Value *, APInt, 4> Vars;
      APInt C(W, 0);
      if (!GEP->collectOffset(DL, W, Vars, C))
        return nullptr;
      R = R.add(ConstantRange(C.sextOrTrunc(64)));
      for (auto &[V, Scale] : Vars) {
        if (!V->getType()->isIntegerTy())
          return nullptr;
        ConstantRange VR =
            computeConstantRangeIncludingKnownBits(V, /*ForSigned=*/true, SQ)
                .sextOrTrunc(W)
                .sextOrTrunc(64);
        R = R.add(VR.multiply(ConstantRange(Scale.sextOrTrunc(64))));
      }
      P = GEP->getPointerOperand();
    }
    if (auto *G = dyn_cast<GlobalVariable>(P))
      return inBounds(G, R, Size, DL) ? G : nullptr;
    auto *I2P = dyn_cast<IntToPtrInst>(P);
    if (!I2P || !I2P->getSrcTy()->isIntegerTy(64))
      return nullptr;
    using namespace PatternMatch;
    Value *X, *GP;
    if (match(I2P->getOperand(0), m_c_Add(m_Value(X), m_PtrToInt(m_Value(GP)))))
      if (auto *G = dyn_cast<GlobalVariable>(GP->stripPointerCasts()))
        if (inBounds(G,
                     R.add(computeConstantRangeIncludingKnownBits(
                         X, /*ForSigned=*/false, SQ)),
                     Size, DL))
          return G;
    ScalarEvolution &SE = OwnSE->SE;
    const SCEV *S = SE.getSCEV(I2P->getOperand(0));
    for (GlobalVariable *G : Globals) {
      // (G's address as the IR's ptrtoint gives it)
      const SCEV *D = SE.getMinusSCEV(
          S, SE.getSCEV(ConstantExpr::getPtrToInt(G, S->getType())));
      if (SCEVExprContains(D, [](const SCEV *E) {
            return (isa<SCEVCastExpr>(E) && !isa<SCEVIntegralCastExpr>(E)) ||
                   (isa<SCEVUnknown>(E) &&
                    !isa<Instruction>(cast<SCEVUnknown>(E)->getValue()) &&
                    !isa<Argument>(cast<SCEVUnknown>(E)->getValue()));
          }))
        continue;
      std::optional<APInt> Hi = AGX::scevUpperBound(D, SE, *At->getFunction());
      APInt Lo = SE.getUnsignedRange(D).getUnsignedMin();
      if (!Hi || Hi->getActiveBits() > 63 || Lo.zext(128).ugt(*Hi))
        continue;
      ConstantRange DR(Lo.zextOrTrunc(64), Hi->trunc(64) + 1);
      if (inBounds(G, R.add(DR), Size, DL))
        return G;
    }
    return nullptr;
  }

  void build(Function &F) {
    const DataLayout &DL = F.getDataLayout();
    DT.emplace(F);
    for (BasicBlock &BB : F)
      if (auto *Br = dyn_cast<CondBrInst>(BB.getTerminator()))
        DC.registerBranch(Br);
    LI.emplace(*DT);
    OwnSE.emplace(F, *DT, *LI);
    for (GlobalVariable &G : F.getParent()->globals())
      if (G.getAddressSpace() == 3)
        Globals.push_back(&G);
    for (Instruction &I : instructions(F)) {
      if (auto *CB = dyn_cast<CallBase>(&I)) {
        auto *II = dyn_cast<IntrinsicInst>(CB);
        if (!II || isa<MemIntrinsic>(II) || II->mayReadOrWriteMemory())
          if (!II || II->getIntrinsicID() != Intrinsic::agx_threadgroup_barrier)
            return;
        continue;
      }
      if (!I.mayReadOrWriteMemory())
        continue;
      if (isa<FenceInst>(I))
        continue;
      Value *Ptr = getLoadStorePointerOperand(&I);
      if (!Ptr)
        return; // atomics and the like
      unsigned AS = Ptr->getType()->getPointerAddressSpace();
      if (AS == 3) {
        if (auto *L = dyn_cast<LoadInst>(&I))
          Loads.push_back(
              {L, within(Ptr, DL.getTypeStoreSize(L->getType()), L)});
      } else if (AS != 1 && AS != 2 && AS != 4 && AS != 5) {
        return; // a generic access may reach threadgroup memory
      }
    }
    Valid = true;
  }
};

// Integer division and remainder (AGXCodeGenPrepareDivision.cpp).
/// Sets Pow2Test to the entry test of the copy it makes, or null.
bool pow2DivisorVersions(Function &F, BasicBlock *&Pow2Test);
/// Pow2Test: what pow2DivisorVersions set it to.
bool expandDivisions(Function &F, BasicBlock *Pow2Test);
bool strideDivisions(Function &F);
bool nonNegXorDivisions(Function &F);
bool floorModulos(Function &F);

// SIMD-group lane patterns (AGXCodeGenPrepareLanes.cpp).
bool simdReductions(Function &F, const AGXSubtarget &ST);
bool simdScans(Function &F, const AGXSubtarget &ST);
bool foldLaneIdentities(Function &F);
bool lowerDivergentShuffles(Function &F, const TargetTransformInfo &TTI);
bool lowerMatrixFMA(Function &F, const AGXSubtarget &ST);
bool rangedCompares(Function &F);
bool ownValueShifts(Function &F);
bool quadXorShuffles(Function &F);
bool quadShifts(Function &F);
bool lanePermutations(Function &F);
bool combineUniformAtomics(Function &F, const TargetTransformInfo &TTI);

// Min / max and NaN handling (AGXCodeGenPrepareMinMax.cpp).
bool convertedMinMaxNum(Function &F);
bool satConvertSelects(Function &F);
bool satConvertClampSelects(Function &F);
bool satConvertClamps(Function &F);
bool reluZeroSelects(Function &F);
bool foldNeverNaNTests(Function &F);
bool zeroSignFreeMinMax(Function &F);
bool deferredMinMaxReductions(Function &F);
bool combineDeferredMinMax(Function &F);
bool onlineSoftmaxExps(Function &F);

// Integer narrowing and index arithmetic (AGXCodeGenPrepareNarrowing.cpp).
bool signedWideMuls(Function &F);
bool sinkMulExtensions(Function &F);
bool narrowMaskedIndices(Function &F);
bool relativeIndexSelects(Function &F);
bool rebaseLoopIndices(Function &F);
bool exactDyadicSums(Function &F);
bool narrowSignedCompares(Function &F);
bool narrowTruncatedOps(Function &F);

// Floating point and the math expansion (AGXCodeGenPrepareFloat.cpp).
bool lowerConstrainedFP(Function &F);
bool flushFloatMinMax(Function &F);
bool flushHalfDenormals(Function &F);
bool diagnoseDoubles(Function &F);
bool bfloatSqrts(Function &F, const AGXSubtarget &ST);
bool halfFromFloat(Function &F);
bool halfSelects(Function &F);
bool byteFloatsALU(Function &F);
bool conditionalSums(Function &F);
void markExpsBelowLoopMax(Function &F);
bool tanhPlusOnes(Function &F);
bool expandMath(Function &F, const AGXSubtarget &ST);

// Memory, fences and barriers (AGXCodeGenPrepareMemory.cpp).
bool expandMemIntrinsics(Function &F, const TargetTransformInfo &TTI);
bool forwardOwnSlots(Function &F);
bool mergeMaskedOrs(Function &F);
bool loadBytesApart(Function &F);
bool storeBytesTogether(Function &F);
bool loadBFloatsAsWords(Function &F);
bool permuteBytes(Function &F);
bool hoistInvariantAddressParts(Function &F);
bool speculateThreadgroupLoads(Function &F);
bool sinkBarrierFences(Function &F);
bool useBlockBarriers(Function &F, const AGXSubtarget &ST);
bool fenceHostCoherentAccesses(Function &F);

// Helpers that the files share (documented at their definitions).
bool isExpOfAnyBase(Intrinsic::ID ID);       // AGXCodeGenPrepareMinMax.cpp
std::optional<APFloat> exactHalf(APFloat V); // AGXCodeGenPrepareFloat.cpp
Value *orderedSIMDMaxOf(Value *M);           // AGXCodeGenPrepareFloat.cpp

} // namespace AGXCGP
} // namespace llvm

#endif // LLVM_LIB_TARGET_AGX_AGXCODEGENPREPARE_H
