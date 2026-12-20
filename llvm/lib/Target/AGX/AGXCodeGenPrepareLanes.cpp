//===-- AGXCodeGenPrepareLanes.cpp - AGX SIMD-group lane patterns ---------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// SIMD-group lane patterns for AGXCodeGenPrepare: lane identities of
// shuffles, scans and reductions written with shuffles, shuffles with
// divergent indices on subtargets that merge a quad's low index bits, quad
// shuffles and shifts, lane permutations, compares that a lane index's range
// decides, the simdgroup matrix multiply-add and the atomics of a SIMD-group
// to one address.
//
//===----------------------------------------------------------------------===//

#include "AGX.h"
#include "AGXCodeGenPrepare.h"
#include "AGXSubtarget.h"
#include "llvm/ADT/GenericUniformityImpl.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Analysis/ConstantFolding.h"
#include "llvm/Analysis/CycleAnalysis.h"
#include "llvm/Analysis/InstructionSimplify.h"
#include "llvm/Analysis/ScalarEvolutionExpressions.h"
#include "llvm/Analysis/TargetTransformInfo.h"
#include "llvm/Analysis/UniformityAnalysis.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DiagnosticInfo.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/IntrinsicsAGX.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/IR/ValueHandle.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/Local.h"
#include "llvm/Transforms/Utils/ValueMapper.h"
#include <cmath>
#include <tuple>

using namespace llvm;
using namespace llvm::AGXCGP;

static cl::opt<bool> AGXFoldLaneIdentities(
    "agx-fold-lane-identities", cl::init(true), cl::Hidden,
    cl::desc("Fold shuffles that undo each other (see foldLaneIdentities)"));
// For hardware experiments only (wrong code for most divergent indices).
static cl::opt<bool> AGXUnsplitShuffles(
    "agx-unsplit-shuffles", cl::init(false), cl::Hidden,
    cl::desc("Experiments: never split shuffles of divergent indices"));
static cl::opt<bool> AGXQuadUniformShuffles(
    "agx-quad-uniform-shuffles", cl::init(true), cl::Hidden,
    cl::desc("Do not split shuffles of the thread index whose source quads "
             "hold the positions they are read at"));

/// Whether a lane shuffle (AGX::isLaneShuffle) is a quad-group's, not the
/// SIMD-group's.
static bool isQuadShuffle(Intrinsic::ID ID) {
  switch (ID) {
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

/// A shuffle at an index, or at the thread's own index xor one.
static bool isIndexShuffle(Intrinsic::ID ID) {
  switch (ID) {
  case Intrinsic::agx_simd_shuffle:
  case Intrinsic::agx_simd_shuffle_xor:
  case Intrinsic::agx_quad_shuffle:
  case Intrinsic::agx_quad_shuffle_xor:
    return true;
  default:
    return false;
  }
}

namespace {
/// The value of integer expressions of the thread index and constants in a
/// given thread of the SIMD-group (see foldLaneIdentities).
class LaneEvaluator {
  DenseMap<std::pair<const Value *, unsigned>, std::optional<uint64_t>> Memo;

public:
  std::optional<uint64_t> eval(const Value *V, unsigned Lane,
                               unsigned Depth = 0) {
    auto Key = std::make_pair(V, Lane);
    if (auto It = Memo.find(Key); It != Memo.end())
      return It->second;
    std::optional<uint64_t> R = compute(V, Lane, Depth);
    Memo[Key] = R;
    return R;
  }

private:
  static uint64_t mask(unsigned Bits) {
    return Bits >= 64 ? ~0ULL : (1ULL << Bits) - 1;
  }
  static int64_t sext(uint64_t X, unsigned Bits) {
    return Bits >= 64 ? (int64_t)X : (int64_t)(X << (64 - Bits)) >> (64 - Bits);
  }
  std::optional<uint64_t> compute(const Value *V, unsigned Lane,
                                  unsigned Depth) {
    Type *Ty = V->getType();
    if (!Ty->isIntegerTy() || Ty->getIntegerBitWidth() > 64 || Depth > 24)
      return std::nullopt;
    unsigned Bits = Ty->getIntegerBitWidth();
    uint64_t M = mask(Bits);
    if (auto *C = dyn_cast<ConstantInt>(V))
      return C->getZExtValue() & M;
    if (auto *II = dyn_cast<IntrinsicInst>(V)) {
      switch (II->getIntrinsicID()) {
      case Intrinsic::agx_thread_index_in_simdgroup:
        return Lane & M;
      case Intrinsic::bitreverse:
        if (auto A = eval(II->getArgOperand(0), Lane, Depth + 1))
          return APInt(Bits, *A).reverseBits().getZExtValue();
        return std::nullopt;
      case Intrinsic::bswap:
        if (auto A = eval(II->getArgOperand(0), Lane, Depth + 1))
          return APInt(Bits, *A).byteSwap().getZExtValue();
        return std::nullopt;
      default:
        return std::nullopt;
      }
    }
    auto *I = dyn_cast<Instruction>(V);
    if (!I)
      return std::nullopt;
    auto Op = [&](unsigned N) { return eval(I->getOperand(N), Lane, Depth + 1); };
    if (auto *BO = dyn_cast<BinaryOperator>(I)) {
      auto A = Op(0), B = Op(1);
      if (!A || !B)
        return std::nullopt;
      uint64_t X = *A, Y = *B;
      switch (BO->getOpcode()) {
      case Instruction::Add: return (X + Y) & M;
      case Instruction::Sub: return (X - Y) & M;
      case Instruction::Mul: return (X * Y) & M;
      case Instruction::And: return X & Y;
      case Instruction::Or: return X | Y;
      case Instruction::Xor: return X ^ Y;
      case Instruction::Shl: if (Y >= Bits) return std::nullopt; return (X << Y) & M;
      case Instruction::LShr: if (Y >= Bits) return std::nullopt; return X >> Y;
      case Instruction::AShr: if (Y >= Bits) return std::nullopt; return (uint64_t)(sext(X, Bits) >> Y) & M;
      case Instruction::UDiv: if (!Y) return std::nullopt; return X / Y;
      case Instruction::URem: if (!Y) return std::nullopt; return X % Y;
      default: return std::nullopt;
      }
    }
    if (auto *Cmp = dyn_cast<ICmpInst>(I)) {
      auto A = Op(0), B = Op(1);
      if (!A || !B)
        return std::nullopt;
      unsigned W = Cmp->getOperand(0)->getType()->getIntegerBitWidth();
      int64_t SA = sext(*A, W), SB = sext(*B, W);
      switch (Cmp->getPredicate()) {
      case ICmpInst::ICMP_EQ: return *A == *B;
      case ICmpInst::ICMP_NE: return *A != *B;
      case ICmpInst::ICMP_UGT: return *A > *B;
      case ICmpInst::ICMP_UGE: return *A >= *B;
      case ICmpInst::ICMP_ULT: return *A < *B;
      case ICmpInst::ICMP_ULE: return *A <= *B;
      case ICmpInst::ICMP_SGT: return SA > SB;
      case ICmpInst::ICMP_SGE: return SA >= SB;
      case ICmpInst::ICMP_SLT: return SA < SB;
      case ICmpInst::ICMP_SLE: return SA <= SB;
      default: return std::nullopt;
      }
    }
    if (isa<SelectInst>(I)) {
      auto C = Op(0);
      if (!C)
        return std::nullopt;
      return Op(*C ? 1 : 2);
    }
    switch (I->getOpcode()) {
    case Instruction::ZExt:
      return Op(0);
    case Instruction::Trunc:
      if (auto A = Op(0))
        return *A & M;
      return std::nullopt;
    case Instruction::SExt:
      if (auto A = Op(0))
        return (uint64_t)sext(*A, I->getOperand(0)->getType()->getIntegerBitWidth()) & M;
      return std::nullopt;
    default:
      return std::nullopt;
    }
  }
};

/// Where the bits of element Elt (-1: a scalar) of a value in thread Lane
/// come from.
struct LaneSource {
  Value *V;
  unsigned Lane;
  int Elt;
};
} // namespace

/// Follows V (element Elt, in thread Lane) back through shuffles whose index
/// is a function of the thread index, selects whose condition is one,
/// bitcasts that keep the elements, and constant-index element inserts and
/// extracts, to the value it copies.
static LaneSource traceLane(Value *V, unsigned Lane, int Elt,
                            LaneEvaluator &LE) {
  for (unsigned Step = 0; Step < 96; ++Step) {
    if (auto *II = dyn_cast<IntrinsicInst>(V)) {
      Intrinsic::ID ID = II->getIntrinsicID();
      if (!isIndexShuffle(ID))
        break;
      auto Idx = LE.eval(II->getArgOperand(1), Lane);
      if (!Idx || *Idx >= (isQuadShuffle(ID) ? 4u : 32u))
        break;
      if (ID == Intrinsic::agx_simd_shuffle)
        Lane = *Idx;
      else if (ID == Intrinsic::agx_quad_shuffle)
        Lane = (Lane & ~3u) | *Idx;
      else
        Lane ^= *Idx;
      V = II->getArgOperand(0);
      continue;
    }
    if (auto *Sel = dyn_cast<SelectInst>(V)) {
      if (Sel->getCondition()->getType()->isVectorTy())
        break;
      auto C = LE.eval(Sel->getCondition(), Lane);
      if (!C)
        break;
      V = *C ? Sel->getTrueValue() : Sel->getFalseValue();
      continue;
    }
    if (auto *BC = dyn_cast<BitCastInst>(V)) {
      Type *From = BC->getOperand(0)->getType(), *To = BC->getType();
      auto *FV = dyn_cast<FixedVectorType>(From);
      auto *TV = dyn_cast<FixedVectorType>(To);
      bool Same = (!FV && !TV && From->getPrimitiveSizeInBits() == To->getPrimitiveSizeInBits() &&
                   From->isSingleValueType()) ||
                  (FV && TV && FV->getNumElements() == TV->getNumElements() &&
                   FV->getScalarSizeInBits() == TV->getScalarSizeInBits());
      if (!Same || From->isPointerTy() || To->isPointerTy())
        break;
      V = BC->getOperand(0);
      continue;
    }
    if (auto *EE = dyn_cast<ExtractElementInst>(V)) {
      auto *CI = dyn_cast<ConstantInt>(EE->getIndexOperand());
      if (Elt != -1 || !CI || !isa<FixedVectorType>(EE->getVectorOperandType()))
        break;
      V = EE->getVectorOperand();
      Elt = CI->getZExtValue();
      continue;
    }
    if (auto *IE = dyn_cast<InsertElementInst>(V)) {
      auto *CI = dyn_cast<ConstantInt>(IE->getOperand(2));
      if (Elt == -1 || !CI)
        break;
      if (CI->getZExtValue() == (uint64_t)Elt) {
        V = IE->getOperand(1);
        Elt = -1;
      } else {
        V = IE->getOperand(0);
      }
      continue;
    }
    break;
  }
  return {V, Lane, Elt};
}

static bool isLaneMovement(const Value *V) {
  if (auto *II = dyn_cast<IntrinsicInst>(V))
    return isIndexShuffle(II->getIntrinsicID());
  return isa<SelectInst, BitCastInst, ExtractElementInst, InsertElementInst>(V);
}

/// Shuffles that undo each other: a value whose every thread (and element)
/// is, through shuffles, selects and element moves that depend only on the
/// thread index, the same thread's (and element's) bits of one earlier value
/// is that value. The PTX front end's mma emulation moves the elements of D from the
/// matrix unit's layout to the PTX fragment layout and the next mma's C back:
/// a chain of mmas keeps its accumulator in the unit's layout. Each candidate
/// is checked in all 32 threads.
static cl::opt<bool> AGXSIMDScans(
    "agx-simd-scans", cl::init(true), cl::Hidden,
    cl::desc("A SIMD-group's inclusive integer add scan by shuffles up 1, 2, "
             "4, 8 and 16 as one simd_prefix plus the value"));

/// Whether select(Cond, shuffled, 0) (ShuffleOnTrue; else the arms swapped)
/// keeps the shuffled value exactly in the lanes D and above.
static bool keepsLanesFrom(Value *Cond, bool ShuffleOnTrue, uint64_t D) {
  using namespace PatternMatch;
  CmpPredicate P;
  Value *L;
  const APInt *C;
  if (!match(Cond, m_ICmp(P, m_Value(L), m_APInt(C))) ||
      !match(L, m_Intrinsic<Intrinsic::agx_thread_index_in_simdgroup>()))
    return false;
  ICmpInst::Predicate Pr =
      ShuffleOnTrue ? ICmpInst::Predicate(P) : ICmpInst::getInversePredicate(P);
  uint64_t K = C->getZExtValue();
  switch (Pr) {
  case ICmpInst::ICMP_UGT:
    return K + 1 == D;
  case ICmpInst::ICMP_UGE:
    return K == D;
  case ICmpInst::ICMP_NE:
    return D == 1 && K == 0;
  default:
    return false;
  }
}

// Off by default: a simd reduction is 22.9 cycles of latency and of issue
// interval (instruction-bench), the butterfly about 34 and 13 to 19; with
// many SIMD-groups resident (agx-bench tput) the butterfly is as fast or
// faster in every measured form (L15-E364).
static cl::opt<bool> AGXSIMDReductions(
    "agx-simd-reductions", cl::init(false), cl::Hidden,
    cl::desc("A SIMD-group's xor-butterfly reduction (shuffles xor 1, 2, 4, "
             "8 and 16) as one simd reduction"));

/// The xor butterfly over a SIMD-group's 32 lanes, x' = x op shuffle_xor(x,
/// d) for d = 1, 2, 4, 8 and 16 in any order (quad shuffles for 1 and 2 as
/// well), leaves every lane the reduction of all 32: for a 32- or 16-bit
/// integer add, and, or, xor, or signed / unsigned min / max (exact, in any
/// order) it is the hardware's simd reduction of x, one instruction for ten
/// (L15-E362). A float add or multiply is the same where the butterfly's
/// order is the hardware's: lanes 2k and 2k+1 first, then neighbouring pairs,
/// i.e. d = 1, 2, 4, 8, 16 (in a butterfly a lane and its partner compute
/// a op b and b op a, the same value, so every lane holds that one pairwise
/// tree; the coverage recordings simd_fadd fail with the halves-first tree),
/// rounding each step like fadd / fmul and flushing fp32 denormals like
/// them; not with IEEE fp32 denormals in software, half denormal flushing or
/// canonical NaNs (L15-E363). The halves-first order, d = 16, 8, 4, 2, 1,
/// is that tree over the lanes in bit-reversed order (its level l joins the
/// lanes whose low 5 - l index bits agree, which are the neighbours-first
/// blocks of lanes bitreverse5(i)). The reversal swaps lane bits 0 and 4,
/// and 1 and 3: y = bit 0 != bit 4 ? shuffle_xor(x, 17) : x, then the same
/// with bits 1 and 3 and 10, and the reduction of y, five instructions for
/// ten (one shuffle at the reversed index would read all four threads of a
/// quad, which the quad index merge does not allow). A shuffle
/// from an inactive lane is undefined
/// (as in simdScans), so where some lanes are inactive the reduction of the
/// active ones is one of the original's results.
bool AGXCGP::simdReductions(Function &F, const AGXSubtarget &ST) {
  if (!AGXSIMDReductions || !ST.hasSIMDReduce())
    return false;
  bool Float32 = !ST.hasCanonicalNaN() &&
                 !(ST.hasIEEEFP32() && F.getDenormalMode(APFloat::IEEEsingle()) ==
                                           DenormalMode::getIEEE());
  bool Float16 = !ST.hasCanonicalNaN() &&
                 F.getDenormalMode(APFloat::IEEEhalf()) == DenormalMode::getIEEE();
  // The value a shuffle moves, through the bitcasts around an integer shuffle
  // of a float.
  auto Strip = [](Value *V) {
    if (auto *BC = dyn_cast<BitCastInst>(V))
      return BC->getOperand(0);
    return V;
  };
  // The step v' = op(v, shuffle_xor(v, d)): its op code, v, d and shuffle.
  auto Step = [&](Value *V, int &Op, Value *&Prev, unsigned &D,
                  Instruction *&Shuffle) {
    auto *I = dyn_cast<Instruction>(V);
    if (!I)
      return false;
    Type *Ty = I->getType();
    bool Int = Ty->isIntegerTy(32) || Ty->isIntegerTy(16);
    if (!Int && !(Ty->isFloatTy() && Float32) && !(Ty->isHalfTy() && Float16))
      return false;
    Value *A, *B;
    int O = -1;
    if (auto *BO = dyn_cast<BinaryOperator>(I)) {
      A = BO->getOperand(0);
      B = BO->getOperand(1);
      switch (BO->getOpcode()) {
      case Instruction::Add: O = 16; break;
      case Instruction::And: O = 0; break;
      case Instruction::Or: O = 2; break;
      case Instruction::Xor: O = 4; break;
      case Instruction::FAdd: O = 1; break;
      case Instruction::FMul: O = 3; break;
      default: return false;
      }
    } else if (auto *II = dyn_cast<IntrinsicInst>(I)) {
      switch (II->getIntrinsicID()) {
      case Intrinsic::smin: O = 20; break;
      case Intrinsic::smax: O = 22; break;
      case Intrinsic::umin: O = 28; break;
      case Intrinsic::umax: O = 30; break;
      default: return false;
      }
      A = II->getArgOperand(0);
      B = II->getArgOperand(1);
    } else {
      return false;
    }
    for (int K = 0; K < 2; ++K, std::swap(A, B)) {
      auto *Sh = dyn_cast<IntrinsicInst>(Strip(B));
      if (!Sh || (Sh->getIntrinsicID() != Intrinsic::agx_simd_shuffle_xor &&
                  Sh->getIntrinsicID() != Intrinsic::agx_quad_shuffle_xor))
        continue;
      Value *Src = Sh->getArgOperand(0);
      if (Src != A && Strip(Src) != A)
        continue;
      if (Src->getType()->getPrimitiveSizeInBits() !=
          Ty->getPrimitiveSizeInBits())
        continue;
      auto *C = dyn_cast<ConstantInt>(Sh->getArgOperand(1));
      if (!C)
        continue;
      uint64_t Dist = C->getZExtValue();
      bool Ok = (Sh->getIntrinsicID() == Intrinsic::agx_simd_shuffle_xor &&
                 (Dist == 1 || Dist == 2 || Dist == 4 || Dist == 8 ||
                  Dist == 16)) ||
                (Sh->getIntrinsicID() == Intrinsic::agx_quad_shuffle_xor &&
                 (Dist == 1 || Dist == 2));
      if (!Ok)
        continue;
      Op = O;
      Prev = A;
      D = Dist;
      Shuffle = Sh;
      return true;
    }
    return false;
  };
  // Value handles: a replaced chain's dead steps may be another chain's
  // top or base (a longer butterfly), which is then skipped.
  // The reduction goes after the last shuffle, which the active threads of
  // the butterfly execute (the last op may have been sunk into a branch,
  // e.g. under thread 0's atomic); all its shuffles are in that block.
  SmallVector<std::tuple<WeakVH, WeakVH, int, bool, WeakVH>, 4> Found;
  for (Instruction &I : instructions(F)) {
    int Op = -1, StepOp;
    unsigned Seen = 0, D;
    Value *V = &I, *Prev;
    Instruction *Bottom = nullptr, *Sh, *Top = nullptr;
    bool OneBlock = true;
    // From the top: the hardware's float order is d = 16, 8, 4, 2, 1 here,
    // the bit-reversed one d = 1, 2, 4, 8, 16.
    bool Ordered = true, Reversed = true;
    int N = 0;
    for (; N < 5 && Step(V, StepOp, Prev, D, Sh); ++N) {
      if ((Op != -1 && StepOp != Op) || (Seen & D))
        break;
      if (!Top)
        Top = Sh;
      OneBlock &= Sh->getParent() == Top->getParent();
      Ordered &= D == (16u >> N);
      Reversed &= D == (1u << N);
      Op = StepOp;
      Seen |= D;
      Bottom = cast<Instruction>(V);
      V = Prev;
    }
    if (N != 5 || Seen != 31 || !OneBlock)
      continue;
    bool Permute = false;
    if (I.getType()->isFloatingPointTy()) {
      if (!Ordered && !Reversed)
        continue;
      Permute = !Ordered;
      // A multiply the first add could fuse with: the old code may differ.
      if (Op == 1 && Bottom->hasAllowContract() && isa<FPMathOperator>(V) &&
          cast<Operator>(V)->getOpcode() == Instruction::FMul)
        continue;
    }
    Found.push_back({&I, V, Op, Permute, Top});
  }
  bool Changed = false;
  Value *Swap04 = nullptr, *Swap13 = nullptr;
  for (auto &[IH, XH, Op, Permute, TopH] : Found) {
    auto *I = dyn_cast_or_null<Instruction>(IH);
    auto *Top = dyn_cast_or_null<Instruction>(TopH);
    Value *X = XH;
    if (!I || !X || !Top)
      continue;
    Changed = true;
    if (Permute && !Swap04) {
      // Whether the thread's bits 0 and 4 (1 and 3) differ.
      IRBuilder<> E(&*F.getEntryBlock().getFirstInsertionPt());
      Value *Lane = E.CreateIntrinsic(Intrinsic::agx_thread_index_in_simdgroup,
                                      ArrayRef<Type *>(), ArrayRef<Value *>());
      Value *Mix = E.CreateXor(Lane, E.CreateLShr(Lane, 4));
      Swap04 = E.CreateICmpNE(E.CreateAnd(Mix, 1), E.getInt32(0));
      Value *Mix2 = E.CreateXor(Lane, E.CreateLShr(Lane, 2));
      Swap13 = E.CreateICmpNE(E.CreateAnd(Mix2, 2), E.getInt32(0));
    }
    IRBuilder<> B(Top->getNextNode());
    if (Permute)
      for (auto [Swap, K] : {std::pair(Swap04, 17), std::pair(Swap13, 10)})
        X = B.CreateSelect(
            Swap,
            B.CreateIntrinsic(Intrinsic::agx_simd_shuffle_xor, {X->getType()},
                              {X, B.getInt32(K)}),
            X);
    Value *R = B.CreateIntrinsic(Intrinsic::agx_simd_reduce, {X->getType()},
                                 {X, B.getInt32(Op)});
    R->takeName(I);
    I->replaceAllUsesWith(R);
    RecursivelyDeleteTriviallyDeadInstructions(I);
  }
  return Changed;
}

/// The Hillis-Steele inclusive add scan of a SIMD-group's 32 lanes,
///   x' = x + (lane >= d ? shuffle_up(x, d) : 0), d = 1, 2, 4, 8, 16,
/// is the hardware's exclusive simd_prefix of x0 plus x0: 2 instructions
/// for 15. Integer addition wraps the same in any order, so the values are
/// the same; a shuffle from an inactive lane is undefined (Metal, CUDA,
/// MLIR's gpu.shuffle), so where some lanes are inactive the prefix of the
/// active ones is one of the original's results.
bool AGXCGP::simdScans(Function &F, const AGXSubtarget &ST) {
  using namespace PatternMatch;
  if (!AGXSIMDScans || !ST.hasSIMDReduce())
    return false;
  // The prefix goes after the last shuffle (d = 16), which the threads of
  // the scan execute together: the last add may have been sunk into a
  // branch (e.g. under the last thread's store of the SIMD-group's total),
  // where a prefix would see only that branch's threads. All five shuffles
  // are in one block.
  // (value handles that follow replacement: a scan of another scan's result
  // has that result as its base, which the first replacement replaces)
  SmallVector<std::tuple<WeakTrackingVH, WeakTrackingVH, WeakTrackingVH>, 4>
      Scans;
  for (Instruction &I : instructions(F)) {
    if (I.getOpcode() != Instruction::Add || !I.getType()->isIntegerTy(32))
      continue;
    Value *X = &I;
    Instruction *Top = nullptr;
    bool Ok = true;
    for (uint64_t D : {16, 8, 4, 2, 1}) {
      auto *A = dyn_cast<BinaryOperator>(X);
      if (!A || A->getOpcode() != Instruction::Add) {
        Ok = false;
        break;
      }
      bool Found = false;
      for (unsigned K = 0; K < 2 && !Found; ++K) {
        Value *Prev = A->getOperand(K);
        auto *Sel = dyn_cast<SelectInst>(A->getOperand(1 - K));
        if (!Sel)
          continue;
        for (bool OnTrue : {true, false}) {
          Value *Sh = OnTrue ? Sel->getTrueValue() : Sel->getFalseValue();
          Value *Zero = OnTrue ? Sel->getFalseValue() : Sel->getTrueValue();
          if (match(Zero, m_Zero()) &&
              match(Sh, m_Intrinsic<Intrinsic::agx_simd_shuffle_up>(
                            m_Specific(Prev), m_SpecificInt(D))) &&
              keepsLanesFrom(Sel->getCondition(), OnTrue, D)) {
            auto *ShI = cast<Instruction>(Sh);
            if (!Top)
              Top = ShI;
            if (ShI->getParent() != Top->getParent())
              break;
            X = Prev;
            Found = true;
            break;
          }
        }
      }
      if (!Found) {
        Ok = false;
        break;
      }
    }
    if (Ok)
      Scans.push_back({&I, X, Top});
  }
  bool Changed = false;
  for (auto &[EndH, VH, TopH] : Scans) {
    auto *End = dyn_cast_or_null<Instruction>(EndH);
    auto *Top = dyn_cast_or_null<Instruction>(TopH);
    Value *V = VH;
    if (!End || !Top || !V)
      continue;
    Changed = true;
    IRBuilder<> B(Top->getNextNode());
    Value *Prefix = B.CreateIntrinsic(Intrinsic::agx_simd_prefix,
                                      {V->getType()},
                                      {V, B.getInt32(AGX::SIMD_IADD)});
    End->replaceAllUsesWith(B.CreateAdd(Prefix, V));
    RecursivelyDeleteTriviallyDeadInstructions(End);
  }
  return Changed;
}

bool AGXCGP::foldLaneIdentities(Function &F) {
  if (!AGXFoldLaneIdentities)
    return false;
  if (none_of(instructions(F), [](Instruction &I) {
        return isa<IntrinsicInst>(I) && isLaneMovement(&I);
      }))
    return false;

  LaneEvaluator LE;
  SmallVector<WeakTrackingVH, 32> Roots;
  for (Instruction &I : instructions(F)) {
    if (!isLaneMovement(&I) || I.getType()->isPtrOrPtrVectorTy())
      continue;
    // Only the last move of a chain: its users compute with it.
    if (llvm::all_of(I.users(), [](const User *U) { return isLaneMovement(U); }))
      continue;
    Roots.push_back(&I);
  }

  bool Changed = false;
  for (WeakTrackingVH &H : Roots) {
    auto *I = dyn_cast_or_null<Instruction>(H);
    if (!I || I->use_empty())
      continue;
    auto *VT = dyn_cast<FixedVectorType>(I->getType());
    unsigned Elts = VT ? VT->getNumElements() : 1;
    Value *Base = nullptr;
    int BaseElt = -2;
    bool Identity = true, Moved = false;
    for (unsigned E = 0; E < Elts && Identity; ++E)
      for (unsigned L = 0; L < 32 && Identity; ++L) {
        LaneSource S = traceLane(I, L, VT ? (int)E : -1, LE);
        if (S.V == I || S.Lane != L || (Base && S.V != Base)) {
          Identity = false;
          break;
        }
        Base = S.V;
        Moved |= S.V != I;
        int Want = VT ? (int)E : S.Elt;
        if (VT ? S.Elt != Want : (BaseElt != -2 && S.Elt != BaseElt)) {
          Identity = false;
          break;
        }
        BaseElt = S.Elt;
      }
    if (!Identity || !Moved || !Base || Base == I)
      continue;
    IRBuilder<> B(I);
    Value *R = Base;
    if (!VT && BaseElt != -1)
      R = B.CreateExtractElement(Base, B.getInt64(BaseElt));
    if (R->getType() != I->getType()) {
      if (R->getType()->getPrimitiveSizeInBits() != I->getType()->getPrimitiveSizeInBits())
        continue;
      R = B.CreateBitCast(R, I->getType());
    }
    I->replaceAllUsesWith(R);
    RecursivelyDeleteTriviallyDeadInstructions(I);
    Changed = true;
  }
  return Changed;
}

/// Whether simd_shuffle with index Idx, a function of the thread index
/// alone, reads the thread it names in every thread: the hardware reads from
/// each source quad the thread at the OR of the low two index bits of that
/// quad's own threads (measured: a reader's own low bits do not matter), so
/// every thread of each quad that is read must hold the position its readers
/// ask for. (Inactive threads pass 0 in r0h, which keeps this exact for any
/// execution mask.)
static bool readsNamedThreads(const Value *Idx, LaneEvaluator &LE) {
  unsigned Index[32];
  for (unsigned L = 0; L < 32; ++L) {
    auto I = LE.eval(Idx, L);
    if (!I || *I >= 32)
      return false;
    Index[L] = *I;
  }
  for (unsigned L = 0; L < 32; ++L) {
    unsigned Quad = Index[L] & ~3u, Pos = Index[L] & 3;
    for (unsigned T = Quad; T < Quad + 4; ++T)
      if ((Index[T] & 3) != Pos)
        return false;
  }
  return true;
}

/// simd_shuffle reads from each quad the thread at the OR of the low two
/// index bits of the quad's threads (applegpu documents this, Mesa works
/// around it). A divergent index computed from the thread index alone whose
/// source quads' own threads all hold the position they are read at
/// (readsNamedThreads) reads the thread it names too. A shuffle whose index is the same in a quad (an immediate, or
/// low bits that are uniform) reads the thread it names. Divergent indices
/// are split into the four quad positions:
///
///   r = shuffle(v, idx & ~3); r = idx & 3 == k ? shuffle(v, idx & ~3 | k) : r
///
/// leaving out the positions that the known bits of the index exclude.
/// Quad shuffles take the four immediate positions instead. Relative
/// shuffles with divergent deltas become shuffles of the computed thread;
/// threads whose source is outside the SIMD-group (or quad) keep their own
/// value, as Metal documents for simd_shuffle_up and simd_shuffle_down.
static cl::opt<bool> AGXShuffleSelects(
    "agx-shuffle-selects", cl::init(true), cl::Hidden,
    cl::desc("A shuffle at select(c, i, thread index) as a select between "
             "the shuffle at i and the value (a shuffle_xor for i = thread "
             "index ^ k)"));

/// A thread reads its own value at its own index: a SIMD-group shuffle at
/// select(C, I, thread index) (through a mask that leaves both alone) is
/// select(C, shuffle at I, the value), and a shuffle at the thread index
/// xor a constant is a shuffle_xor, whose index is no longer divergent:
/// partial reductions' butterflies (the lane's partner where it is in range,
/// else the lane) were split into four shuffles each. Takes the shuffles it
/// rewrites out of Worklist and adds the ones it makes that still need a
/// split.
static bool shuffleSelectedLanes(SmallVectorImpl<IntrinsicInst *> &Worklist,
                                 const DataLayout &DL) {
  using namespace PatternMatch;
  bool Changed = false;
  auto IsLane = [](Value *V) {
    auto *II = dyn_cast<IntrinsicInst>(V);
    return II && II->getIntrinsicID() == Intrinsic::agx_thread_index_in_simdgroup;
  };
  SmallVector<IntrinsicInst *, 8> Out;
  for (IntrinsicInst *II : Worklist) {
    Value *Idx = II->getArgOperand(1);
    // a mask that keeps every bit the index can have (the thread index and
    // its xor with a constant are below 32)
    const APInt *K;
    Value *L;
    auto IsLaneXor = [&](Value *V) {
      return match(V, m_c_Xor(m_Value(L), m_APInt(K))) && IsLane(L) &&
             K->ult(32);
    };
    auto Below32 = [&](Value *V) { return IsLane(V) || IsLaneXor(V); };
    const APInt *M;
    Value *X, *C, *T, *E;
    if (match(Idx, m_And(m_Value(X), m_APInt(M))) &&
        ((computeKnownBits(X, DL).Zero | *M).isAllOnes() ||
         (M->countr_one() >= 5 &&
          match(X, m_Select(m_Value(), m_Value(T), m_Value(E))) &&
          Below32(T) && Below32(E))))
      Idx = X;
    if (II->getIntrinsicID() != Intrinsic::agx_simd_shuffle ||
        !match(Idx, m_Select(m_Value(C), m_Value(T), m_Value(E))) ||
        IsLane(T) == IsLane(E)) {
      Out.push_back(II);
      continue;
    }
    bool LaneIfTrue = IsLane(T);
    Value *I = LaneIfTrue ? E : T;
    Value *V = II->getArgOperand(0);
    IRBuilder<> B(II);
    Value *R;
    if (IsLaneXor(I)) {
      R = B.CreateIntrinsic(Intrinsic::agx_simd_shuffle_xor, {V->getType()},
                            {V, B.getInt32(K->getZExtValue())});
    } else {
      auto *S = cast<IntrinsicInst>(B.CreateIntrinsic(
          Intrinsic::agx_simd_shuffle, {V->getType()}, {V, I}));
      R = S;
      if (!isa<Constant>(I))
        Out.push_back(S);
    }
    Value *Sel = LaneIfTrue ? B.CreateSelect(C, V, R) : B.CreateSelect(C, R, V);
    AGX::replaceAndErase(II, Sel);
    Changed = true;
  }
  Worklist.assign(Out.begin(), Out.end());
  return Changed;
}

bool AGXCGP::lowerDivergentShuffles(Function &F,
                                    const TargetTransformInfo &TTI) {
  SmallVector<IntrinsicInst *, 8> Worklist;
  for (Instruction &I : instructions(F)) {
    auto *II = dyn_cast<IntrinsicInst>(&I);
    if (II && AGX::isLaneShuffle(II->getIntrinsicID()) &&
        !isa<Constant>(II->getArgOperand(1)))
      Worklist.push_back(II);
  }

  if (AGXUnsplitShuffles)
    return false;
  bool Changed = false;
  if (AGXShuffleSelects)
    Changed |= shuffleSelectedLanes(Worklist, F.getDataLayout());
  // Most compute kernels have no variable shuffle indices. Do not compute
  // whole-function divergence (and its dominator/cycle analyses) for them.
  // Build it after matrix lowering, which can itself introduce shuffles.
  if (Worklist.empty())
    return Changed;
  DominatorTree DT(F);
  CycleInfo CI;
  CI.compute(F);
  UniformityInfo UI(DT, CI, &TTI);
  UI.compute();
  LaneEvaluator LE;
  llvm::erase_if(Worklist, [&](IntrinsicInst *II) {
    if (!UI.isDivergentAtUse(II->getArgOperandUse(1)))
      return true;
    return AGXQuadUniformShuffles &&
           II->getIntrinsicID() == Intrinsic::agx_simd_shuffle &&
           readsNamedThreads(II->getArgOperand(1), LE);
  });

  for (IntrinsicInst *II : Worklist) {
    IRBuilder<> B(II);
    Value *V = II->getArgOperand(0);
    Value *Idx = II->getArgOperand(1);
    Type *Ty = V->getType();
    Intrinsic::ID ID = II->getIntrinsicID();
    bool Quad = isQuadShuffle(ID);
    unsigned Size = Quad ? 4 : 32;

    // The thread to read, relative to the start of the quad for quad
    // shuffles.
    Value *Lane = nullptr;
    if (ID != Intrinsic::agx_simd_shuffle && ID != Intrinsic::agx_quad_shuffle) {
      Lane = B.CreateIntrinsic(Intrinsic::agx_thread_index_in_simdgroup, {});
      if (Quad)
        Lane = B.CreateAnd(Lane, 3);
    }
    switch (ID) {
    case Intrinsic::agx_simd_shuffle_xor:
    case Intrinsic::agx_quad_shuffle_xor:
      Idx = B.CreateAnd(B.CreateXor(Lane, Idx), Size - 1);
      break;
    case Intrinsic::agx_simd_shuffle_up:
    case Intrinsic::agx_quad_shuffle_up:
      Idx = B.CreateSelect(B.CreateICmpUGE(Lane, Idx), B.CreateSub(Lane, Idx),
                           Lane);
      break;
    case Intrinsic::agx_simd_shuffle_down:
    case Intrinsic::agx_quad_shuffle_down:
      Idx = B.CreateSelect(
          B.CreateICmpULT(Idx, B.CreateSub(B.getInt32(Size), Lane)),
          B.CreateAdd(Lane, Idx), Lane);
      break;
    case Intrinsic::agx_simd_shuffle_rotate_up:
    case Intrinsic::agx_quad_shuffle_rotate_up:
      Idx = B.CreateAnd(B.CreateSub(Lane, Idx), Size - 1);
      break;
    default:
      break;
    }

    Intrinsic::ID Shuffle =
        Quad ? Intrinsic::agx_quad_shuffle : Intrinsic::agx_simd_shuffle;
    Value *Low = B.CreateAnd(Idx, 3);
    Value *Base = Quad ? nullptr : B.CreateAnd(Idx, 0x1c);
    auto Position = [&](unsigned K) -> Value * {
      if (Quad)
        return B.getInt32(K);
      return K ? B.CreateOr(Base, K) : Base;
    };
    // Positions the low bits cannot take need no shuffle.
    KnownBits Known = computeKnownBits(Idx, F.getDataLayout());
    SmallVector<unsigned, 4> Positions;
    for (unsigned K = 0; K < 4; ++K)
      if ((K & Known.Zero.getZExtValue() & 3) == 0 &&
          (~K & Known.One.getZExtValue() & 3) == 0)
        Positions.push_back(K);
    Value *Result =
        B.CreateIntrinsic(Shuffle, {Ty}, {V, Position(Positions[0])});
    for (unsigned K : drop_begin(Positions)) {
      Value *R = B.CreateIntrinsic(Shuffle, {Ty}, {V, Position(K)});
      Result = B.CreateSelect(B.CreateICmpEQ(Low, B.getInt32(K)), R, Result);
    }
    AGX::replaceAndErase(II, Result);
  }
  return Changed || !Worklist.empty();
}

/// llvm.agx.simdgroup.matrix.fma: D = A * B + C on 8x8 matrices spread over
/// the SIMD-group. Thread t holds the elements (r, c) and (r, c + 1) of each
/// matrix, with r = 4 * (t / 16) + (t / 2) % 4 and c = 4 * ((t / 8) % 2) +
/// 2 * (t % 2). Each thread gathers its row of A and its two columns of B
/// with shuffles and accumulates in order of k with fused multiply-adds.
///
/// On G14 the matrix unit (simd_matrix_fmadd32 / 16) computes the same chain
/// of fused multiply-adds for the same layout (measured: Apple-M2-Playground
/// results/2026-10-21-b15-simd-matrix): float flushing denormals like the
/// ALU, half keeping them. It is used where the shuffled form gives the same
/// results: float without IEEE denormals in software (ieee-fp32), half with
/// IEEE denormals, and no canonical NaNs.
bool AGXCGP::lowerMatrixFMA(Function &F, const AGXSubtarget &ST) {
  SmallVector<IntrinsicInst *, 2> Calls;
  for (Instruction &I : instructions(F))
    if (auto *II = dyn_cast<IntrinsicInst>(&I);
        II && II->getIntrinsicID() == Intrinsic::agx_simdgroup_matrix_fma)
      Calls.push_back(II);
  bool Unit = ST.hasSIMDMatrix() && !ST.hasMesaISA() && !ST.hasCanonicalNaN() &&
              ST.getGeneration() == AGXSubtarget::G14;
  bool FloatUnit =
      Unit && !(ST.hasIEEEFP32() &&
                F.getDenormalMode(APFloat::IEEEsingle()) == DenormalMode::getIEEE());
  bool HalfUnit =
      Unit && F.getDenormalMode(APFloat::IEEEhalf()) == DenormalMode::getIEEE();
  for (IntrinsicInst *II : Calls) {
    IRBuilder<> B(II);
    Type *VT = II->getType();
    Value *A = II->getArgOperand(0), *Bm = II->getArgOperand(1),
          *C = II->getArgOperand(2);
    Type *ET = VT->getScalarType();
    if ((ET->isFloatTy() && FloatUnit) || (ET->isHalfTy() && HalfUnit)) {
      Type *IT = ET->isFloatTy() ? B.getInt64Ty() : B.getInt32Ty();
      Intrinsic::ID ID = ET->isFloatTy() ? Intrinsic::agx_simd_matrix_fmadd32
                                         : Intrinsic::agx_simd_matrix_fmadd16;
      Value *D = B.CreateIntrinsic(ID, {},
                                   {B.CreateBitCast(A, IT), B.CreateBitCast(Bm, IT),
                                    B.CreateBitCast(C, IT)});
      II->replaceAllUsesWith(B.CreateBitCast(D, VT));
      II->eraseFromParent();
      continue;
    }
    Value *T = B.CreateIntrinsic(Intrinsic::agx_thread_index_in_simdgroup, {});
    auto Bits = [&](Value *V, unsigned Shift, unsigned Mask) {
      return B.CreateAnd(B.CreateLShr(V, Shift), Mask);
    };
    // The thread holding the elements 2j and 2j + 1 of row r.
    auto Holder = [&](Value *R, Value *J) {
      Value *L = B.CreateShl(B.CreateLShr(R, 2), 4);
      L = B.CreateOr(L, B.CreateShl(B.CreateLShr(J, 1), 3));
      L = B.CreateOr(L, B.CreateShl(B.CreateAnd(R, 3), 1));
      return B.CreateOr(L, B.CreateAnd(J, 1));
    };
    auto Shuffle = [&](Value *V, unsigned Elt, Value *Lane) {
      Value *X = B.CreateExtractElement(V, Elt);
      return B.CreateIntrinsic(Intrinsic::agx_simd_shuffle, {X->getType()}, {X, Lane});
    };
    Value *Row = B.CreateOr(B.CreateShl(Bits(T, 4, 1), 2), Bits(T, 1, 3));
    Value *ColPair = B.CreateOr(B.CreateShl(Bits(T, 3, 1), 1), Bits(T, 0, 1));
    SmallVector<Value *, 8> RowA, ColB0, ColB1;
    for (unsigned J = 0; J < 4; ++J) {
      Value *Lane = Holder(Row, B.getInt32(J));
      RowA.push_back(Shuffle(A, 0, Lane));
      RowA.push_back(Shuffle(A, 1, Lane));
    }
    for (unsigned K = 0; K < 8; ++K) {
      Value *Lane = Holder(B.getInt32(K), ColPair);
      ColB0.push_back(Shuffle(Bm, 0, Lane));
      ColB1.push_back(Shuffle(Bm, 1, Lane));
    }
    Value *D0 = B.CreateExtractElement(C, uint64_t(0));
    Value *D1 = B.CreateExtractElement(C, 1);
    for (unsigned K = 0; K < 8; ++K) {
      D0 = B.CreateIntrinsic(Intrinsic::fma, {D0->getType()}, {RowA[K], ColB0[K], D0});
      D1 = B.CreateIntrinsic(Intrinsic::fma, {D1->getType()}, {RowA[K], ColB1[K], D1});
    }
    Value *R = B.CreateInsertElement(PoisonValue::get(VT), D0, uint64_t(0));
    R = B.CreateInsertElement(R, D1, 1);
    II->replaceAllUsesWith(R);
    II->eraseFromParent();
  }
  return !Calls.empty();
}

static cl::opt<bool> AGXRangedCompares(
    "agx-ranged-compares", cl::init(true), cl::Hidden,
    cl::desc("integer compares that the ranges of a lane or thread index "
             "decide, folded"));

/// The range of V through additions, subtractions and masks by constants,
/// from the ranges ValueTracking gives its leaves (a SIMD lane's [0, 32)).
static cl::opt<bool> AGXRangedComparesBounds(
    "agx-ranged-compares-bounds", cl::init(true), cl::Hidden,
    cl::desc("Ranged compares with the positions' upper bounds and known "
             "bits"));

static ConstantRange rangeThroughOffsets(Value *V, const SimplifyQuery &SQ,
                                         unsigned Depth = 0,
                                         bool KnownBits = false) {
  using namespace PatternMatch;
  unsigned W = V->getType()->getScalarSizeInBits();
  const APInt *C;
  Value *X;
  if (Depth < 6) {
    if (match(V, m_Add(m_Value(X), m_APInt(C))))
      return rangeThroughOffsets(X, SQ, Depth + 1, KnownBits).add(ConstantRange(*C));
    if (match(V, m_Sub(m_Value(X), m_APInt(C))))
      return rangeThroughOffsets(X, SQ, Depth + 1, KnownBits).sub(ConstantRange(*C));
    if (match(V, m_Sub(m_APInt(C), m_Value(X))))
      return ConstantRange(*C).sub(rangeThroughOffsets(X, SQ, Depth + 1, KnownBits));
    if (match(V, m_And(m_Value(X), m_APInt(C))))
      return rangeThroughOffsets(X, SQ, Depth + 1, KnownBits)
          .binaryAnd(ConstantRange(*C));
    if (match(V, m_Or(m_Value(X), m_APInt(C))))
      return rangeThroughOffsets(X, SQ, Depth + 1, KnownBits).binaryOr(ConstantRange(*C));
    if (match(V, m_Xor(m_Value(X), m_APInt(C))))
      return rangeThroughOffsets(X, SQ, Depth + 1, KnownBits)
          .binaryXor(ConstantRange(*C));
  }
  if (auto *CI = dyn_cast<ConstantInt>(V))
    return ConstantRange(CI->getValue());
  if (!V->getType()->isIntegerTy())
    return ConstantRange::getFull(W);
  ConstantRange R =
      computeConstantRange(V, /*ForSigned=*/false, SQ)
          .intersectWith(computeConstantRange(V, /*ForSigned=*/true, SQ));
  // (and its known bits: the or of two bounded positions, a padded
  // stencil's (x' | y') <u W, whose range alone is full: L15-E491)
  if (KnownBits)
    R = R.intersectWith(ConstantRange::fromKnownBits(
        computeKnownBits(V, SQ), /*IsSigned=*/false));
  return R;
}

/// An integer compare of such a value against a constant (a shuffle's
/// segment test lane - k < 32 once the offset k is a constant) that its
/// range decides: the constant (L15-E300).
bool AGXCGP::rangedCompares(Function &F) {
  if (!AGXRangedCompares)
    return false;
  using namespace PatternMatch;
  SimplifyQuery SQ(F.getDataLayout());
  // The special registers' ranges for the analysis only (taken off again,
  // as after straight-line strength reduction: loop strength reduction makes
  // 64-bit offsets with them).
  // (with the kernel's upper bounds of positions and the grid's, as for
  // any analysis whose ranges are taken off again: L15-E491)
  AnalysisRanges Ranges(F, /*ForAnalysis=*/AGXRangedComparesBounds);
  bool Changed = false;
  for (Instruction &I : make_early_inc_range(instructions(F))) {
    auto *Cmp = dyn_cast<ICmpInst>(&I);
    if (!Cmp || !Cmp->getOperand(0)->getType()->isIntegerTy() ||
        (isa<Constant>(Cmp->getOperand(0)) &&
         isa<Constant>(Cmp->getOperand(1))))
      continue;
    SimplifyQuery Q = SQ.getWithInstruction(Cmp);
    ConstantRange R = rangeThroughOffsets(Cmp->getOperand(0), Q);
    ConstantRange K = rangeThroughOffsets(Cmp->getOperand(1), Q);
    std::optional<bool> Known;
    // (deciding it with known bits too: the or of two bounded positions;
    // not for the rebasing below, whose x < c - k for a loop's x + k < c
    // kept two congruent counters apart, L15-E431)
    if (AGXRangedComparesBounds) {
      ConstantRange RB = rangeThroughOffsets(Cmp->getOperand(0), Q, 0, true);
      ConstantRange KB = rangeThroughOffsets(Cmp->getOperand(1), Q, 0, true);
      if (!RB.isFullSet() && !KB.isFullSet()) {
        if (RB.icmp(Cmp->getPredicate(), KB))
          Known = true;
        else if (RB.icmp(Cmp->getInversePredicate(), KB))
          Known = false;
      }
    }
    if (!Known && (R.isFullSet() || K.isFullSet()))
      continue;
    if (Known) {
    } else if (R.icmp(Cmp->getPredicate(), K))
      Known = true;
    else if (R.icmp(Cmp->getInversePredicate(), K))
      Known = false;
    if (!Known) {
      // x + k against c where x's range keeps the addition from wrapping in
      // the compare's signedness: x against c - k (lane - k < 0 is lane < k,
      // which the SIMD scan recognition takes).
      Value *X;
      const APInt *KcP;
      const APInt *Cc = K.getSingleElement();
      APInt KcV;
      if (match(Cmp->getOperand(0), m_Add(m_Value(X), m_APInt(KcP))))
        KcV = *KcP;
      else if (match(Cmp->getOperand(0), m_Sub(m_Value(X), m_APInt(KcP))))
        KcV = -*KcP;
      else
        continue;
      const APInt *Kc = &KcV;
      if (!Cc || Cmp->isEquality())
        continue;
      ConstantRange RX = rangeThroughOffsets(X, Q);
      bool Signed = Cmp->isSigned();
      bool Overflow;
      APInt NewC = Signed ? Cc->ssub_ov(*Kc, Overflow)
                          : Cc->usub_ov(*Kc, Overflow);
      if (Overflow ||
          (Signed ? RX.signedAddMayOverflow(ConstantRange(*Kc))
                  : RX.unsignedAddMayOverflow(ConstantRange(*Kc))) !=
              ConstantRange::OverflowResult::NeverOverflows)
        continue;
      Cmp->setOperand(0, X);
      Cmp->setOperand(1, ConstantInt::get(X->getType(), NewC));
      // (signed and unsigned agree on a non-negative x and c - k: unsigned,
      // the form the scan recognition matches)
      if (Signed && RX.isAllNonNegative() && NewC.isNonNegative())
        Cmp->setPredicate(Cmp->getUnsignedPredicate());
      Changed = true;
      continue;
    }
    SmallSetVector<Instruction *, 4> Users;
    for (User *U : Cmp->users())
      if (auto *UI = dyn_cast<Instruction>(U))
        Users.insert(UI);
    Cmp->replaceAllUsesWith(ConstantInt::getBool(Cmp->getType(), *Known));
    // (the and / or of the other bound with the constant: that bound; the
    // dead instructions are left to the later cleanups)
    for (Instruction *UI : Users)
      if (Value *V = simplifyInstruction(UI, Q))
        UI->replaceAllUsesWith(V);
    Changed = true;
  }
  return Changed;
}

static cl::opt<bool> AGXOwnValueShifts(
    "agx-own-value-shifts", cl::init(true), cl::Hidden,
    cl::desc("a select of the own value where a SIMD-group shift by a "
             "constant has no source lane, dropped"));

/// select(lane < 32 - k, shuffle_down(v, k), v) and
/// select(lane >= k, shuffle_up(v, k), v), k a constant in [1, 32): AIR's
/// shifts leave the lanes without a source their own value (as
/// convert-gpu-to-air takes them for shifts by constants), so the select
/// is the shuffle (a loop-written reduction's step once unrolled)
/// (L15-E302).
bool AGXCGP::ownValueShifts(Function &F) {
  if (!AGXOwnValueShifts)
    return false;
  using namespace PatternMatch;
  bool Changed = false;
  for (Instruction &I : make_early_inc_range(instructions(F))) {
    Value *Cond, *T, *Fv;
    if (!match(&I, m_Select(m_Value(Cond), m_Value(T), m_Value(Fv))))
      continue;
    // (through the bitcasts of a float's shuffle as i32)
    auto Peel = [](Value *V) {
      while (auto *BC = dyn_cast<BitCastInst>(V))
        V = BC->getOperand(0);
      return V;
    };
    auto IsShift = [](IntrinsicInst *Sh) {
      return Sh && (Sh->getIntrinsicID() == Intrinsic::agx_simd_shuffle_down ||
                    Sh->getIntrinsicID() == Intrinsic::agx_simd_shuffle_up);
    };
    bool Swapped = false;
    auto *Sh = dyn_cast<IntrinsicInst>(Peel(T));
    if (!IsShift(Sh)) {
      Sh = dyn_cast<IntrinsicInst>(Peel(Fv));
      std::swap(T, Fv);
      Swapped = true;
    }
    if (!IsShift(Sh) || Peel(Sh->getArgOperand(0)) != Peel(Fv))
      continue;
    const APInt *K, *C;
    CmpPredicate P;
    Value *L;
    if (!match(Sh->getArgOperand(1), m_APInt(K)) || K->uge(32) || K->isZero() ||
        !match(Cond, m_ICmp(P, m_Value(L), m_APInt(C))) ||
        !match(L, m_Intrinsic<Intrinsic::agx_thread_index_in_simdgroup>()))
      continue;
    ICmpInst::Predicate Pr =
        Swapped ? ICmpInst::getInversePredicate(P) : ICmpInst::Predicate(P);
    uint64_t k = K->getZExtValue(), c = C->getZExtValue();
    bool Down = Sh->getIntrinsicID() == Intrinsic::agx_simd_shuffle_down;
    // the condition is exactly "the source lane exists"
    bool Exact = Down ? (Pr == ICmpInst::ICMP_ULT && c == 32 - k) ||
                            (Pr == ICmpInst::ICMP_ULE && c == 31 - k)
                      : (Pr == ICmpInst::ICMP_UGE && c == k) ||
                            (Pr == ICmpInst::ICMP_UGT && c == k - 1);
    if (!Exact)
      continue;
    I.replaceAllUsesWith(T);
    I.eraseFromParent();
    Changed = true;
  }
  return Changed;
}

/// The quad shuffles' selected types: 16- and 32-bit scalars (a wider
/// value's shuffle is split in legalization, which the quad one is not).
static bool isQuadShuffleType(Type *Ty) {
  return !Ty->isVectorTy() && (Ty->getPrimitiveSizeInBits() == 16 ||
                               Ty->getPrimitiveSizeInBits() == 32);
}

static cl::opt<bool> AGXQuadXorShuffles(
    "agx-quad-xor-shuffles", cl::init(true), cl::Hidden,
    cl::desc("a SIMD-group xor shuffle by 1, 2 or 3 as the quad-group's"));

/// simd_shuffle_xor(v, m) for m in {1, 2, 3}: lane ^ m is in the lane's
/// quad, so it is quad_shuffle_xor(v, m), which issues in half the cycles
/// (the M2 Max coverage recordings: 1.04 against 2.0 per step, latency 3.9
/// against 4.8): a butterfly's last two steps, a 2-D 2 x 2 exchange
/// (L15-E304).
bool AGXCGP::quadXorShuffles(Function &F) {
  if (!AGXQuadXorShuffles)
    return false;
  using namespace PatternMatch;
  bool Changed = false;
  for (Instruction &I : instructions(F)) {
    auto *II = dyn_cast<IntrinsicInst>(&I);
    const APInt *M;
    if (!II || II->getIntrinsicID() != Intrinsic::agx_simd_shuffle_xor ||
        !match(II->getArgOperand(1), m_APInt(M)) || M->isZero() ||
        M->ugt(3) || !isQuadShuffleType(II->getType()))
      continue;
    II->setCalledFunction(Intrinsic::getOrInsertDeclaration(
        F.getParent(), Intrinsic::agx_quad_shuffle_xor, {II->getType()}));
    Changed = true;
  }
  return Changed;
}

static cl::opt<bool> AGXQuadShifts(
    "agx-quad-shifts", cl::init(true), cl::Hidden,
    cl::desc("a SIMD-group shift by a constant within segments of 2 or 4 "
             "lanes as the quad-group's"));

/// The values of an integer expression of the SIMD lane alone at each of the
/// 32 lanes, through the constant folding of its instructions, or none where
/// it reads anything else.
static std::optional<std::array<uint64_t, 32>>
laneValues(Value *V, const DataLayout &DL) {
  using namespace PatternMatch;
  std::function<Constant *(Value *, unsigned, unsigned)> Eval =
      [&](Value *V, unsigned L, unsigned Depth) -> Constant * {
    if (auto *C = dyn_cast<Constant>(V))
      return C;
    if (match(V, m_Intrinsic<Intrinsic::agx_thread_index_in_simdgroup>()))
      return ConstantInt::get(V->getType(), L);
    auto *I = dyn_cast<Instruction>(V);
    if (!I || Depth > 8 ||
        !(isa<BinaryOperator, CmpInst, CastInst, SelectInst>(I)))
      return nullptr;
    SmallVector<Constant *, 3> Ops;
    for (Value *Op : I->operands()) {
      Constant *C = Eval(Op, L, Depth + 1);
      if (!C)
        return nullptr;
      Ops.push_back(C);
    }
    return ConstantFoldInstOperands(I, Ops, DL);
  };
  std::array<uint64_t, 32> Values;
  for (unsigned L = 0; L < 32; ++L) {
    auto *C = dyn_cast_or_null<ConstantInt>(Eval(V, L, 0));
    if (!C || C->getBitWidth() > 64)
      return std::nullopt;
    Values[L] = C->getZExtValue();
  }
  return Values;
}

/// The value of a condition of the SIMD lane alone at each of the 32 lanes
/// (bit L: at lane L), or none.
static std::optional<uint32_t> laneTruth(Value *Cond, const DataLayout &DL) {
  std::optional<std::array<uint64_t, 32>> Values = laneValues(Cond, DL);
  if (!Values)
    return std::nullopt;
  uint32_t Mask = 0;
  for (unsigned L = 0; L < 32; ++L)
    if ((*Values)[L] & 1)
      Mask |= 1u << L;
  return Mask;
}

/// A simd_shuffle_down / up by a constant k in [1, 4) whose every use
/// (through bitcasts and truncations) is a select of it and the own value
/// on a condition of the lane that takes it only where lane % 4 + k < 4
/// (down) or lane % 4 >= k (up), as convert-gpu-to-air's gpu.shuffle down /
/// up within 2 or 4 lanes: it reads a lane of the thread's quad wherever it
/// is taken, so it is the quad-group shift, which issues in half the cycles
/// (the M2 Max coverage recordings, as quadXorShuffles). A select that
/// takes it exactly there goes: the quad shift keeps the own value where
/// its source is past the quad (the masked hardware recordings)
/// (L15-E305). The conditions are compared by their values at the 32 lanes,
/// whatever their form (L15-E306).
bool AGXCGP::quadShifts(Function &F) {
  if (!AGXQuadShifts)
    return false;
  const DataLayout &DL = F.getDataLayout();
  using namespace PatternMatch;
  // (through the casts of a 16-bit or float value's shuffle as i32)
  auto Peel = [](Value *V) {
    while (isa<BitCastInst, TruncInst, ZExtInst, SExtInst>(V))
      V = cast<Instruction>(V)->getOperand(0);
    return V;
  };
  bool Changed = false;
  for (Instruction &Inst : instructions(F)) {
    auto *Sh = dyn_cast<IntrinsicInst>(&Inst);
    if (!Sh || (Sh->getIntrinsicID() != Intrinsic::agx_simd_shuffle_down &&
                Sh->getIntrinsicID() != Intrinsic::agx_simd_shuffle_up))
      continue;
    bool Down = Sh->getIntrinsicID() == Intrinsic::agx_simd_shuffle_down;
    const APInt *K;
    Type *Ty = Sh->getType();
    if (!match(Sh->getArgOperand(1), m_APInt(K)) || K->isZero() ||
        K->ugt(3) || !isQuadShuffleType(Ty))
      continue;
    unsigned k = K->getZExtValue();
    // the lanes whose quad shift has a source lane
    uint32_t Quad = 0;
    for (unsigned L = 0; L < 32; ++L)
      if (Down ? (L & 3) + k < 4 : (L & 3) >= k)
        Quad |= 1u << L;
    Value *Own = Peel(Sh->getArgOperand(0));
    SmallVector<Value *, 4> Work{Sh};
    SmallVector<std::pair<SelectInst *, Value *>, 4> Exact;
    bool OK = true;
    while (OK && !Work.empty()) {
      Value *V = Work.pop_back_val();
      for (User *U : V->users()) {
        if (isa<BitCastInst, TruncInst>(U)) {
          Work.push_back(U);
          continue;
        }
        auto *Sel = dyn_cast<SelectInst>(U);
        bool OnTrue = Sel && Sel->getTrueValue() == V;
        Value *OwnSide =
            Sel ? (OnTrue ? Sel->getFalseValue() : Sel->getTrueValue())
                : nullptr;
        std::optional<uint32_t> T =
            Sel && OwnSide != V && Peel(OwnSide) == Own
                ? laneTruth(Sel->getCondition(), DL)
                : std::nullopt;
        if (!T) {
          OK = false;
          break;
        }
        uint32_t Takes = OnTrue ? *T : ~*T;
        if (Takes & ~Quad) {
          OK = false;
          break;
        }
        if (Takes == Quad)
          Exact.push_back({Sel, V});
      }
    }
    if (!OK)
      continue;
    Sh->setCalledFunction(Intrinsic::getOrInsertDeclaration(
        F.getParent(),
        Down ? Intrinsic::agx_quad_shuffle_down : Intrinsic::agx_quad_shuffle_up,
        {Ty}));
    for (auto [Sel, V] : Exact) {
      Sel->replaceAllUsesWith(V);
      Sel->eraseFromParent();
    }
    Changed = true;
  }
  return Changed;
}

static cl::opt<bool> AGXLanePermutations(
    "agx-lane-permutations", cl::init(true), cl::Hidden,
    cl::desc("a tree of shuffles of one value and selects on the lane as "
             "the one shuffle whose source lanes it reads"));

namespace {
/// The source lane of each of the 32 lanes.
using LaneTable = std::array<uint8_t, 32>;

/// The shuffles of a value by a constant (or, for an index shuffle, an index
/// of the lane), and the selects of them on conditions of the lane, as the
/// lane each lane reads (L15-E307).
struct LanePermutation {
  const DataLayout &DL;
  Value *Arg = nullptr;      // the shuffled value
  Type *RootTy = nullptr;    // the selects' type
  SmallVector<std::pair<unsigned, Type *>, 2> Chain; // the shuffles' casts
  bool HasChain = false;
  unsigned Cost = 0; // shuffles' issue (a SIMD-group's 2, a quad's 1) and
                     // selects
  SmallVector<Instruction *, 8> Nodes;

  explicit LanePermutation(const DataLayout &DL) : DL(DL) {}

  /// The lane read at lane L by shuffle ID with index K.
  static unsigned source(Intrinsic::ID ID, unsigned L, uint64_t K) {
    unsigned Q = L & ~3u, I = L & 3;
    switch (ID) {
    case Intrinsic::agx_simd_shuffle:
      return K;
    case Intrinsic::agx_simd_shuffle_xor:
      return (L ^ K) < 32 ? L ^ K : L;
    case Intrinsic::agx_simd_shuffle_up:
      return L >= K ? L - K : L;
    case Intrinsic::agx_simd_shuffle_down:
      return L + K < 32 ? L + K : L;
    case Intrinsic::agx_simd_shuffle_rotate_up:
      return (L - K) & 31;
    case Intrinsic::agx_quad_shuffle:
      return K < 4 ? Q | K : L;
    case Intrinsic::agx_quad_shuffle_xor:
      return (I ^ K) < 4 ? Q | (I ^ K) : L;
    case Intrinsic::agx_quad_shuffle_up:
      return I >= K ? L - K : L;
    case Intrinsic::agx_quad_shuffle_down:
      return I + K < 4 ? L + K : L;
    case Intrinsic::agx_quad_shuffle_rotate_up:
      return Q | ((I - K) & 3);
    default:
      llvm_unreachable("not a shuffle");
    }
  }

  /// The table of V, a node of the tree (its only use the tree's unless it
  /// is the root).
  /// The value the tree shuffles: its first shuffle's.
  static Value *shuffled(Value *V, unsigned Depth = 0) {
    if (Depth > 8)
      return nullptr;
    if (auto *Sel = dyn_cast<SelectInst>(V)) {
      if (Value *A = shuffled(Sel->getTrueValue(), Depth + 1))
        return A;
      return shuffled(Sel->getFalseValue(), Depth + 1);
    }
    while (isa<BitCastInst, TruncInst>(V))
      V = cast<Instruction>(V)->getOperand(0);
    auto *Sh = dyn_cast<IntrinsicInst>(V);
    if (!Sh || !AGX::isLaneShuffle(Sh->getIntrinsicID()))
      return nullptr;
    return Sh->getArgOperand(0);
  }

  std::optional<LaneTable> table(Value *V, bool Root, BasicBlock *BB,
                                 unsigned Depth = 0) {
    if ((!Root && !V->hasOneUse()) || Depth > 8)
      return std::nullopt;
    // (all in the root's block: the lanes the shuffles read are active)
    auto InBlock = [&](Value *X) {
      auto *I = dyn_cast<Instruction>(X);
      return I && I->getParent() == BB;
    };
    if (auto *Sel = dyn_cast<SelectInst>(V)) {
      if (Sel->getType() != RootTy)
        return std::nullopt;
      std::optional<uint32_t> T = laneTruth(Sel->getCondition(), DL);
      if (!T)
        return std::nullopt;
      if (!InBlock(Sel))
        return std::nullopt;
      std::optional<LaneTable> A =
          table(Sel->getTrueValue(), false, BB, Depth + 1);
      if (!A)
        return std::nullopt;
      std::optional<LaneTable> B =
          table(Sel->getFalseValue(), false, BB, Depth + 1);
      if (!B)
        return std::nullopt;
      LaneTable R;
      for (unsigned L = 0; L < 32; ++L)
        R[L] = (*T >> L) & 1 ? (*A)[L] : (*B)[L];
      Nodes.push_back(Sel);
      Cost += 1;
      return R;
    }
    // a shuffle through its casts
    SmallVector<std::pair<unsigned, Type *>, 2> Casts;
    SmallVector<Instruction *, 2> CastInsts;
    Value *P = V;
    while (isa<BitCastInst, TruncInst>(P)) {
      auto *CI = cast<Instruction>(P);
      if (!InBlock(CI))
        return std::nullopt;
      Casts.push_back({CI->getOpcode(), CI->getType()});
      CastInsts.push_back(CI);
      P = CI->getOperand(0);
      if (!P->hasOneUse())
        return std::nullopt;
    }
    auto *Sh = dyn_cast<IntrinsicInst>(P);
    if (!Sh || !AGX::isLaneShuffle(Sh->getIntrinsicID())) {
      // the own value: the shuffled value without its widening casts
      if (Root || !Arg || V->getType() != RootTy)
        return std::nullopt;
      Value *A = Arg;
      while (isa<BitCastInst, ZExtInst, SExtInst>(A) && A != V)
        A = cast<Instruction>(A)->getOperand(0);
      if (A != V)
        return std::nullopt;
      LaneTable R;
      for (unsigned L = 0; L < 32; ++L)
        R[L] = L;
      return R;
    }
    std::reverse(Casts.begin(), Casts.end());
    if (Sh->getArgOperand(0) != Arg || !InBlock(Sh))
      return std::nullopt;
    if (!HasChain) {
      Chain = Casts;
      HasChain = true;
    } else if (Chain != Casts) {
      return std::nullopt;
    }
    Intrinsic::ID ID = Sh->getIntrinsicID();
    Value *Idx = Sh->getArgOperand(1);
    LaneTable R;
    if (auto *C = dyn_cast<ConstantInt>(Idx)) {
      uint64_t K = C->getZExtValue();
      if (K >= 32)
        return std::nullopt;
      for (unsigned L = 0; L < 32; ++L)
        R[L] = source(ID, L, K);
      Cost += isQuadShuffle(ID) ? 1 : 2;
    } else if (ID == Intrinsic::agx_simd_shuffle ||
               ID == Intrinsic::agx_quad_shuffle) {
      // an index of the lane: a shuffle per position in the quad
      std::optional<std::array<uint64_t, 32>> K = laneValues(Idx, DL);
      if (!K)
        return std::nullopt;
      for (unsigned L = 0; L < 32; ++L) {
        if ((*K)[L] >= 32)
          return std::nullopt;
        R[L] = source(ID, L, (*K)[L]);
      }
      Cost += isQuadShuffle(ID) ? 4 : 8;
    } else {
      return std::nullopt;
    }
    Nodes.push_back(Sh);
    Nodes.append(CastInsts.begin(), CastInsts.end());
    return R;
  }
};
} // namespace

/// A tree of shuffles of one value (by constants, or by an index of the
/// lane) and selects of them on conditions of the lane reads, at each lane,
/// a lane of the value given by a table of the 32 lanes. Where that table
/// is one shuffle's (a quad-group's first: xor, shifts, rotate, a lane of
/// the quad; then the SIMD-group's: a lane, xor, shifts, rotate) and the
/// shuffle issues in fewer cycles than the tree, the tree is that shuffle:
/// gpu.rotate's shuffle down and up and their select (L15-E298) are the
/// SIMD-group or quad-group rotate, an index shuffle of (lane + c) & 31 the
/// rotate, an index shuffle of lane ^ 1 the quad xor (L15-E307).
bool AGXCGP::lanePermutations(Function &F) {
  if (!AGXLanePermutations)
    return false;
  const DataLayout &DL = F.getDataLayout();
  SmallVector<WeakTrackingVH, 16> Roots;
  for (Instruction &I : instructions(F)) {
    auto *II = dyn_cast<IntrinsicInst>(&I);
    if (isa<SelectInst>(I) ||
        (II && AGX::isLaneShuffle(II->getIntrinsicID())))
      Roots.push_back(&I);
  }
  bool Changed = false;
  // (the outermost first)
  for (WeakTrackingVH &H : reverse(Roots)) {
    auto *Root = dyn_cast_or_null<Instruction>(H);
    if (!Root)
      continue;
    LanePermutation P(DL);
    P.RootTy = Root->getType();
    P.Arg = LanePermutation::shuffled(Root);
    if (!P.Arg)
      continue;
    Type *Ty = P.Arg->getType();
    if (!isQuadShuffleType(Ty))
      continue;
    std::optional<LaneTable> T = P.table(Root, true, Root->getParent());
    if (!T)
      continue;
    // (one shuffle by a constant is quadXorShuffles' and quadShifts', but
    // for one that reads the own lane)
    auto *First = dyn_cast<IntrinsicInst>(P.Nodes.front());
    bool Lone = P.Nodes.size() == P.Chain.size() + 1 && First &&
                isa<ConstantInt>(First->getArgOperand(1));
    // (the shuffle's casts lead to the root's type)
    Type *OutTy = P.Chain.empty() ? Ty : P.Chain.back().second;
    if (OutTy != Root->getType())
      continue;
    // the cheapest one shuffle with this table
    struct Cand {
      Intrinsic::ID ID;
      unsigned K;
    };
    SmallVector<Cand, 8> Cands;
    for (Intrinsic::ID ID :
         {Intrinsic::agx_quad_shuffle_xor, Intrinsic::agx_quad_shuffle_down,
          Intrinsic::agx_quad_shuffle_up,
          Intrinsic::agx_quad_shuffle_rotate_up, Intrinsic::agx_quad_shuffle})
      for (unsigned K = 0; K < 4; ++K)
        Cands.push_back({ID, K});
    for (Intrinsic::ID ID :
         {Intrinsic::agx_simd_shuffle, Intrinsic::agx_simd_shuffle_xor,
          Intrinsic::agx_simd_shuffle_down, Intrinsic::agx_simd_shuffle_up,
          Intrinsic::agx_simd_shuffle_rotate_up})
      for (unsigned K = 0; K < 32; ++K)
        Cands.push_back({ID, K});
    bool Identity = true;
    for (unsigned L = 0; L < 32; ++L)
      Identity &= (*T)[L] == L;
    std::optional<Cand> Found;
    if (!Identity)
      for (const Cand &C : Cands) {
        bool Same = true;
        for (unsigned L = 0; L < 32 && Same; ++L)
          Same = LanePermutation::source(C.ID, L, C.K) == (*T)[L];
        if (Same) {
          Found = C;
          break;
        }
      }
    if ((!Identity && !Found) || (Lone && !Identity))
      continue;
    unsigned NewCost =
        Identity ? 0 : (isQuadShuffle(Found->ID) ? 1 : 2);
    if (NewCost >= P.Cost)
      continue;
    IRBuilder<> B(Root);
    Value *New = P.Arg;
    if (!Identity)
      New = B.CreateIntrinsic(Found->ID, {Ty}, {P.Arg, B.getInt32(Found->K)});
    for (auto [Op, CastTy] : P.Chain)
      New = B.CreateCast(Instruction::CastOps(Op), New, CastTy);
    New->takeName(Root);
    Root->replaceAllUsesWith(New);
    RecursivelyDeleteTriviallyDeadInstructions(Root);
    Changed = true;
  }
  return Changed;
}

static cl::opt<bool> AGXAtomicOptimizer(
    "agx-atomic-optimizer", cl::init(false), cl::Hidden,
    cl::desc("Combine the atomics of a SIMD-group to one uniform address into "
             "one atomic of the group's reduction (as AMDGPUAtomicOptimizer)"));

/// The AGX SIMD-group reduction operation (AGX::SIMDOp numbering of
/// llvm.agx.simd.reduce) for an atomicrmw, or -1.
static int simdOpFor(const AtomicRMWInst &RMW) {
  bool Int32 = RMW.getType()->isIntegerTy(32);
  switch (RMW.getOperation()) {
  case AtomicRMWInst::Add:
  case AtomicRMWInst::Sub:
    return Int32 ? 16 : -1;
  case AtomicRMWInst::And:
    return Int32 ? 0 : -1;
  case AtomicRMWInst::Or:
    return Int32 ? 2 : -1;
  case AtomicRMWInst::Xor:
    return Int32 ? 4 : -1;
  case AtomicRMWInst::Min:
    return Int32 ? 20 : -1;
  case AtomicRMWInst::Max:
    return Int32 ? 22 : -1;
  case AtomicRMWInst::UMin:
    return Int32 ? 28 : -1;
  case AtomicRMWInst::UMax:
    return Int32 ? 30 : -1;
  default:
    // Not fadd: a reduction rounds and flushes denormals unlike the atomic
    // (PTX-formalization atom-f32-ftz).
    return -1;
  }
}

/// Atomics of every active thread of a SIMD-group to one (uniform) address
/// become one atomic, done by the first active thread, of the reduction of
/// their operands; the others' results are rebuilt from the old value and an
/// exclusive scan (only for add and sub, which have one). 32-bit integers. Same-address
/// atomics serialize in the memory system, which agx_cost does not model:
/// off by default until hardware measurements decide it (EXPERIMENTS.md).
bool AGXCGP::combineUniformAtomics(Function &F,
                                   const TargetTransformInfo &TTI) {
  if (!AGXAtomicOptimizer)
    return false;
  SmallVector<AtomicRMWInst *, 8> Candidates;
  for (Instruction &I : instructions(F))
    if (auto *RMW = dyn_cast<AtomicRMWInst>(&I))
      if (!RMW->isVolatile() && simdOpFor(*RMW) >= 0)
        Candidates.push_back(RMW);
  if (Candidates.empty())
    return false;
  DominatorTree DT(F);
  CycleInfo CI;
  CI.compute(F);
  UniformityInfo UI(DT, CI, &TTI);
  UI.compute();

  bool Changed = false;
  for (AtomicRMWInst *RMW : Candidates) {
    Value *Ptr = RMW->getPointerOperand();
    if (UI.isDivergentAtUse(RMW->getOperandUse(AtomicRMWInst::getPointerOperandIndex())))
      continue;
    AtomicRMWInst::BinOp Op = RMW->getOperation();
    bool Scan = Op == AtomicRMWInst::Add || Op == AtomicRMWInst::Sub;
    if (!RMW->use_empty() && !Scan)
      continue;
    Type *Ty = RMW->getType();
    Value *V = RMW->getValOperand();
    int HWOp = simdOpFor(*RMW);
    IRBuilder<> B(RMW);
    Value *Total, *Before = nullptr;
    // From the ballot of the active threads (the active-thread special
    // registers disagree with it in agx_run).
    Value *Ballot = B.CreateIntrinsic(Intrinsic::agx_simd_ballot,
                                      ArrayRef<Type *>(), {B.getTrue()});
    Value *Lane = B.CreateIntrinsic(Intrinsic::agx_thread_index_in_simdgroup,
                                    ArrayRef<Type *>(), ArrayRef<Value *>());
    Value *Active =
        B.CreateIntrinsic(Intrinsic::ctpop, {B.getInt32Ty()}, {Ballot});
    Value *Below = B.CreateAnd(
        Ballot, B.CreateSub(B.CreateShl(B.getInt32(1), Lane), B.getInt32(1)));
    Value *Index =
        B.CreateIntrinsic(Intrinsic::ctpop, {B.getInt32Ty()}, {Below});
    if (!UI.isDivergentAtUse(RMW->getOperandUse(1)) && Ty->isIntegerTy()) {
      // A uniform operand: n times it for add and sub, itself otherwise.
      bool Sum = Op == AtomicRMWInst::Add || Op == AtomicRMWInst::Sub;
      Total = Sum ? B.CreateMul(V, Active) : V;
      if (Sum && !RMW->use_empty())
        Before = B.CreateMul(V, Index);
    } else {
      Total = B.CreateIntrinsic(Intrinsic::agx_simd_reduce, {Ty},
                                {V, B.getInt32(HWOp)});
      if (!RMW->use_empty())
        Before = B.CreateIntrinsic(Intrinsic::agx_simd_prefix, {Ty},
                                   {V, B.getInt32(HWOp)});
    }
    Value *First = B.CreateICmpEQ(Index, B.getInt32(0));
    Instruction *Then = SplitBlockAndInsertIfThen(First, RMW, false);
    BasicBlock *ThenBB = Then->getParent(), *Tail = RMW->getParent();
    B.SetInsertPoint(Then);
    AtomicRMWInst *One = B.CreateAtomicRMW(Op, Ptr, Total, RMW->getAlign(),
                                           RMW->getOrdering(),
                                           RMW->getSyncScopeID());
    One->setVolatile(false);
    if (!RMW->use_empty()) {
      B.SetInsertPoint(RMW);
      PHINode *Old = B.CreatePHI(Ty, 2);
      Old->addIncoming(One, ThenBB);
      Old->addIncoming(PoisonValue::get(Ty), ThenBB->getSinglePredecessor());
      // The first active thread's lane: the lowest set bit of the ballot.
      Value *FirstLane = B.CreateIntrinsic(Intrinsic::cttz, {B.getInt32Ty()},
                                           {Ballot, B.getTrue()});
      Value *Base = B.CreateIntrinsic(Intrinsic::agx_simd_shuffle, {Ty},
                                      {Old, FirstLane});
      Value *Result = Op == AtomicRMWInst::Sub ? B.CreateSub(Base, Before)
                                               : B.CreateAdd(Base, Before);
      RMW->replaceAllUsesWith(Result);
    }
    (void)Tail;
    RMW->eraseFromParent();
    Changed = true;
  }
  return Changed;
}
