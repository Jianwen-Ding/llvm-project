//===-- AGXCodeGenPrepareMemory.cpp - AGX memory and barriers -------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Memory, fences and barriers for AGXCodeGenPrepare: memory intrinsics,
// threadgroup slots of a thread's own, byte loads, stores and permutes,
// bfloat loads as words, invariant address parts, guarded threadgroup loads,
// the fences of host-coherent accesses and of barriers, and block barriers.
//
//===----------------------------------------------------------------------===//

#include "AGX.h"
#include "AGXCodeGenPrepare.h"
#include "AGXSubtarget.h"
#include "llvm/ADT/GenericUniformityImpl.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Analysis/ScalarEvolutionExpressions.h"
#include "llvm/Analysis/TargetTransformInfo.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/CodeGen/MachineInstr.h"
#include "llvm/CodeGen/MachineMemOperand.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/IntrinsicsAGX.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/IR/ValueHandle.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/Local.h"
#include "llvm/Transforms/Utils/LowerMemIntrinsics.h"
#include "llvm/Transforms/Utils/SSAUpdater.h"
#include "llvm/Transforms/Utils/ValueMapper.h"
#include <tuple>

using namespace llvm;
using namespace llvm::AGXCGP;

bool AGXCGP::expandMemIntrinsics(Function &F, const TargetTransformInfo &TTI) {
  // Instruction selection expands memory intrinsics of a known, small size
  // into loads and stores; everything else becomes a loop.
  constexpr uint64_t MaxInlineSize = 128;
  SmallVector<MemIntrinsic *, 4> Worklist;
  for (Instruction &I : instructions(F)) {
    auto *MI = dyn_cast<MemIntrinsic>(&I);
    if (!MI)
      continue;
    auto *Len = dyn_cast<ConstantInt>(MI->getLength());
    if (Len && Len->getZExtValue() <= MaxInlineSize)
      continue;
    Worklist.push_back(MI);
  }

  for (MemIntrinsic *MI : Worklist) {
    if (auto *Cpy = dyn_cast<MemCpyInst>(MI)) {
      expandMemCpyAsLoop(Cpy, TTI);
    } else if (auto *Move = dyn_cast<MemMoveInst>(MI)) {
      if (!expandMemMoveAsLoop(Move, TTI))
        continue;
    } else if (auto *Set = dyn_cast<MemSetInst>(MI)) {
      expandMemSetAsLoop(Set, TTI);
    } else {
      continue;
    }
    MI->eraseFromParent();
  }
  return !Worklist.empty();
}

static cl::opt<bool> AGXForwardOwnSlots(
    "agx-forward-own-slots", cl::init(true), cl::Hidden,
    cl::desc("Loads of a thread's own slot of threadgroup memory that only "
             "its thread writes as the value it last stored there"));

/// Whether S is a thread's index in its threadgroup, unique to it: the
/// linear index, or the x position in a threadgroup known to be one row
/// ("agx-threads-per-threadgroup"="X,1,1"), maybe extended.
static bool isUniqueThreadIndex(const SCEV *S, const Function &F) {
  while (auto *C = dyn_cast<SCEVCastExpr>(S))
    S = C->getOperand();
  auto *U = dyn_cast<SCEVUnknown>(S);
  auto *II = U ? dyn_cast<IntrinsicInst>(U->getValue()) : nullptr;
  if (!II)
    return false;
  if (II->getIntrinsicID() == Intrinsic::agx_thread_index_in_threadgroup)
    return true;
  if (II->getIntrinsicID() != Intrinsic::agx_thread_position_in_threadgroup_x)
    return false;
  Attribute A = F.getFnAttribute("agx-threads-per-threadgroup");
  if (!A.isStringAttribute())
    return false;
  SmallVector<StringRef, 3> Parts;
  A.getValueAsString().split(Parts, ',');
  return Parts.size() == 3 && Parts[1] == "1" && Parts[2] == "1";
}

/// A threadgroup array (internal, undefined at the start) whose every write
/// is a plain store at G + size * tid, tid unique to each thread (a tree
/// reduction's sh[tid] = v; barrier; sh[tid] = sh[tid] + sh[tid + s]): no
/// other thread ever writes a thread's own slot, so its loads of that slot
/// read what it last stored there (or the undefined start), whatever the
/// barriers between. Those loads become that value (SSAUpdater's phis);
/// the stores stay, for the other threads that read them.
bool AGXCGP::forwardOwnSlots(Function &F) {
  if (!AGXForwardOwnSlots)
    return false;
  DominatorTree DT(F);
  LoopInfo LI(DT);
  OwnScalarEvolution OwnSE(F, DT, LI);
  ScalarEvolution &SE = OwnSE.SE;
  bool Changed = false;
  for (GlobalVariable &G : F.getParent()->globals()) {
    if (G.getAddressSpace() != AGX::THREADGROUP_ADDRESS ||
        !G.hasLocalLinkage() || !G.hasInitializer() ||
        !isa<UndefValue>(G.getInitializer()))
      continue;
    // Every use: addresses, simple loads and stores, in this function.
    SmallVector<LoadInst *, 8> Loads;
    SmallVector<StoreInst *, 8> Stores;
    SmallVector<Value *, 16> Work{&G};
    SmallPtrSet<Value *, 16> Seen;
    bool Ok = true;
    while (!Work.empty() && Ok) {
      Value *V = Work.pop_back_val();
      if (!Seen.insert(V).second)
        continue;
      for (User *U : V->users()) {
        auto *I = dyn_cast<Instruction>(U);
        if (!I) {
          if (isa<ConstantExpr>(U))
            Work.push_back(U);
          else
            Ok = false;
          continue;
        }
        if (I->getFunction() != &F) {
          Ok = false;
        } else if (auto *Ld = dyn_cast<LoadInst>(I)) {
          Ok &= Ld->isSimple();
          Loads.push_back(Ld);
        } else if (auto *St = dyn_cast<StoreInst>(I)) {
          Ok &= St->isSimple() && St->getPointerOperand() == V;
          Stores.push_back(St);
        } else if (isa<GetElementPtrInst, BitCastInst>(I)) {
          Work.push_back(I);
        } else {
          Ok = false;
        }
      }
    }
    if (!Ok || Stores.empty())
      continue;
    // One own slot: every store at G + size * tid.
    const SCEV *Own = SE.getSCEV(Stores.front()->getPointerOperand());
    Type *Ty = Stores.front()->getValueOperand()->getType();
    uint64_t Size = F.getDataLayout().getTypeStoreSize(Ty);
    for (StoreInst *St : Stores)
      if (SE.getSCEV(St->getPointerOperand()) != Own ||
          St->getValueOperand()->getType() != Ty)
        Ok = false;
    const SCEV *Off = SE.getMinusSCEV(Own, SE.getSCEV(&G));
    auto *M = dyn_cast<SCEVMulExpr>(Off);
    auto *K = M && M->getNumOperands() == 2
                  ? dyn_cast<SCEVConstant>(M->getOperand(0))
                  : nullptr;
    if (!Ok || !K || K->getAPInt() != Size ||
        !isUniqueThreadIndex(M->getOperand(1), F))
      continue;
    SSAUpdater SSA;
    SSA.Initialize(Ty, G.getName().str() + ".own");
    for (StoreInst *St : Stores) {
      BasicBlock *BB = St->getParent();
      // (the last store of each block)
      StoreInst *Last = St;
      for (StoreInst *O : Stores)
        if (O->getParent() == BB && Last->comesBefore(O))
          Last = O;
      SSA.AddAvailableValue(BB, Last->getValueOperand());
    }
    for (LoadInst *Ld : Loads) {
      if (Ld->getType() != Ty || SE.getSCEV(Ld->getPointerOperand()) != Own)
        continue;
      Value *V = nullptr;
      for (StoreInst *St : Stores)
        if (St->getParent() == Ld->getParent() && St->comesBefore(Ld) &&
            (!V || cast<StoreInst>(V)->comesBefore(St)))
          V = St;
      V = V ? cast<StoreInst>(V)->getValueOperand()
            : SSA.GetValueInMiddleOfBlock(Ld->getParent());
      Ld->replaceAllUsesWith(V);
      Ld->eraseFromParent();
      Changed = true;
    }
  }
  return Changed;
}

static cl::opt<bool> AGXMergeMaskedOrs(
    "agx-merge-masked-ors", cl::init(true), cl::Hidden,
    cl::desc("Merge the masked parts of one shifted value in an or tree "
             "(byte permutes with constant selectors)"));

/// An or tree (of 32-bit ors with one use) whose leaves are masked parts of
/// a few shifted values, as a byte permute with a constant selector folds to
/// (one leaf per byte): the leaves of one value and shift, (x op c) & m1 and
/// (x op c) & m2, become one, (x op c) & (m1 | m2), which instruction
/// selection then sees as a half of a register or a bit-field insert.
bool AGXCGP::mergeMaskedOrs(Function &F) {
  if (!AGXMergeMaskedOrs)
    return false;
  using namespace PatternMatch;
  bool Changed = false;
  SmallVector<WeakVH, 16> Roots;
  for (Instruction &I : instructions(F)) {
    auto *BO = dyn_cast<BinaryOperator>(&I);
    if (!BO || BO->getOpcode() != Instruction::Or ||
        !BO->getType()->isIntegerTy(32))
      continue;
    // a root: not itself the single-use operand of another or
    if (BO->hasOneUse())
      if (auto *U = dyn_cast<BinaryOperator>(BO->user_back());
          U && U->getOpcode() == Instruction::Or)
        continue;
    Roots.push_back(BO);
  }
  for (WeakVH &H : Roots) {
    // (a root deleted with an earlier tree, as its dead leaf)
    auto *Root = dyn_cast_or_null<BinaryOperator>(H);
    if (!Root)
      continue;
    SmallVector<Value *, 8> Leaves, Work{Root};
    while (!Work.empty()) {
      Value *V = Work.pop_back_val();
      auto *O = dyn_cast<BinaryOperator>(V);
      if (O && O->getOpcode() == Instruction::Or &&
          (O == Root || O->hasOneUse())) {
        Work.push_back(O->getOperand(0));
        Work.push_back(O->getOperand(1));
        continue;
      }
      Leaves.push_back(V);
    }
    if (Leaves.size() < 3)
      continue;
    // a leaf as (shifted value, mask)
    struct Part {
      Value *Shifted;
      APInt Mask;
    };
    SmallVector<Part, 8> Parts;
    for (Value *L : Leaves) {
      Value *X;
      const APInt *M;
      if (match(L, m_And(m_Value(X), m_APInt(M))))
        Parts.push_back({X, *M});
      else
        Parts.push_back({L, APInt::getAllOnes(32)});
    }
    // the same shifted value: one instruction (x << c, x >> c) or the value
    bool Merge = false;
    for (unsigned I = 0; I < Parts.size() && !Merge; ++I)
      for (unsigned J = I + 1; J < Parts.size() && !Merge; ++J)
        Merge = Parts[I].Shifted == Parts[J].Shifted;
    if (!Merge)
      continue;
    SmallVector<Part, 8> Merged;
    for (Part &P : Parts) {
      auto It = llvm::find_if(Merged,
                              [&](Part &Q) { return Q.Shifted == P.Shifted; });
      if (It == Merged.end())
        Merged.push_back(P);
      else
        It->Mask |= P.Mask;
    }
    IRBuilder<> B(Root);
    Value *R = nullptr;
    for (Part &P : Merged) {
      Value *L =
          P.Mask.isAllOnes() ? P.Shifted : B.CreateAnd(P.Shifted, P.Mask);
      R = R ? B.CreateOr(R, L) : L;
    }
    Root->replaceAllUsesWith(R);
    RecursivelyDeleteTriviallyDeadInstructions(Root);
    Changed = true;
  }
  return Changed;
}

static cl::opt<bool> AGXBytePermutes(
    "agx-byte-permutes", cl::init(true), cl::Hidden,
    cl::desc("Build 32-bit values whose bytes are bytes (or sign bytes) of "
             "other values from 16-bit halves: bit-field inserts of bytes"));

namespace {
/// Where a byte of a value comes from: zero, byte Idx of V, or all copies of
/// the sign bit of byte Idx of V.
struct ByteSrc {
  enum Kind { Zero, Byte, Sign } K = Zero;
  Value *V = nullptr;
  unsigned Idx = 0;
  bool operator==(const ByteSrc &O) const {
    return K == O.K && (K == Zero || (V == O.V && Idx == O.Idx));
  }
};
using Bytes4 = std::array<ByteSrc, 4>;
} // namespace

/// The bytes of 32-bit V through ors of disjoint bytes, masks of whole bytes,
/// shifts by whole bytes, sign fills (ashr by whole bytes or by 31) and zero
/// extensions; Tree gets the instructions looked through.
static Bytes4 byteSources(Value *V, unsigned Depth,
                          SmallVectorImpl<Instruction *> &Tree) {
  using namespace PatternMatch;
  auto Leaf = [&](Value *L) {
    Bytes4 R;
    unsigned N = L->getType()->getIntegerBitWidth() / 8;
    for (unsigned I = 0; I < N && I < 4; ++I)
      R[I] = {ByteSrc::Byte, L, I};
    return R;
  };
  auto *I = dyn_cast<Instruction>(V);
  if (auto *C = dyn_cast<ConstantInt>(V); C && C->isZero())
    return Bytes4();
  if (!I || Depth == 0 || !I->getType()->isIntegerTy(32))
    return Leaf(V);
  Value *X, *Y;
  const APInt *C;
  Bytes4 R;
  // (the instructions below this one join Tree only with it)
  SmallVector<Instruction *, 16> Sub;
  if (match(I, m_And(m_Value(X), m_APInt(C)))) {
    for (unsigned B = 0; B < 4; ++B) {
      unsigned M = C->extractBitsAsZExtValue(8, 8 * B);
      if (M != 0 && M != 255)
        return Leaf(V);
    }
    Bytes4 S = byteSources(X, Depth - 1, Sub);
    for (unsigned B = 0; B < 4; ++B)
      if (C->extractBitsAsZExtValue(8, 8 * B))
        R[B] = S[B];
  } else if (match(I, m_Or(m_Value(X), m_Value(Y)))) {
    Bytes4 A = byteSources(X, Depth - 1, Sub);
    Bytes4 Bs = byteSources(Y, Depth - 1, Sub);
    for (unsigned B = 0; B < 4; ++B) {
      if (A[B].K != ByteSrc::Zero && Bs[B].K != ByteSrc::Zero)
        return Leaf(V);
      R[B] = A[B].K != ByteSrc::Zero ? A[B] : Bs[B];
    }
  } else if (match(I, m_Shl(m_Value(X), m_APInt(C))) && C->ult(32) &&
             C->getZExtValue() % 8 == 0) {
    unsigned K = C->getZExtValue() / 8;
    Bytes4 S = byteSources(X, Depth - 1, Sub);
    for (unsigned B = K; B < 4; ++B)
      R[B] = S[B - K];
  } else if (match(I, m_LShr(m_Value(X), m_APInt(C))) && C->ult(32) &&
             C->getZExtValue() % 8 == 0) {
    unsigned K = C->getZExtValue() / 8;
    Bytes4 S = byteSources(X, Depth - 1, Sub);
    for (unsigned B = 0; B + K < 4; ++B)
      R[B] = S[B + K];
  } else if (match(I, m_AShr(m_Value(X), m_APInt(C))) && C->ult(32) &&
             (C->getZExtValue() % 8 == 0 || C->getZExtValue() == 31)) {
    Bytes4 S = byteSources(X, Depth - 1, Sub);
    if (S[3].K == ByteSrc::Zero)
      return Leaf(V);
    ByteSrc Fill = S[3];
    if (Fill.K == ByteSrc::Byte)
      Fill.K = ByteSrc::Sign;
    unsigned K = C->getZExtValue() == 31 ? 4 : C->getZExtValue() / 8;
    for (unsigned B = 0; B < 4; ++B)
      R[B] = B + K < 4 ? S[B + K] : Fill;
  } else if (auto *Sel = dyn_cast<SelectInst>(I);
             Sel && isa<ConstantInt>(Sel->getTrueValue()) &&
             isa<ConstantInt>(Sel->getFalseValue())) {
    // whole bytes of the sign of a byte: c ? m : 0 (or c ? 0 : m) with c
    // testing bit 8 i + 7 of x (as InstCombine writes a sign fill)
    CmpPredicate Pred;
    const APInt *Bit;
    unsigned Pos;
    bool SetWhenTrue;
    if (match(Sel->getCondition(),
              m_ICmp(Pred, m_And(m_Value(X), m_APInt(Bit)), m_Zero())) &&
        Bit->isPowerOf2() && ICmpInst::isEquality(Pred)) {
      Pos = Bit->logBase2();
      SetWhenTrue = Pred == ICmpInst::ICMP_NE;
    } else if (match(Sel->getCondition(),
                     m_SpecificICmp(ICmpInst::ICMP_SLT, m_Value(X), m_Zero())) &&
               X->getType()->isIntegerTy(32)) {
      Pos = 31;
      SetWhenTrue = true;
    } else {
      return Leaf(V);
    }
    const APInt &T = cast<ConstantInt>(Sel->getTrueValue())->getValue();
    const APInt &Fv = cast<ConstantInt>(Sel->getFalseValue())->getValue();
    const APInt &M = SetWhenTrue ? T : Fv;
    if (Pos % 8 != 7 || !X->getType()->isIntegerTy(32) ||
        !(SetWhenTrue ? Fv : T).isZero())
      return Leaf(V);
    ByteSrc Src = byteSources(X, Depth - 1, Sub)[Pos / 8];
    if (Src.K == ByteSrc::Zero)
      return Leaf(V);
    if (Src.K == ByteSrc::Byte)
      Src.K = ByteSrc::Sign;
    for (unsigned B = 0; B < 4; ++B) {
      unsigned Mb = M.extractBitsAsZExtValue(8, 8 * B);
      if (Mb != 0 && Mb != 255)
        return Leaf(V);
      if (Mb)
        R[B] = Src;
    }
  } else if (match(I, m_ZExt(m_Value(X))) &&
             (X->getType()->isIntegerTy(8) || X->getType()->isIntegerTy(16))) {
    // (not a narrower value: Leaf would give it no bytes, all zero, and an
    // or with it would lose it; the cf fuzzer's (x & 255) | zext(i1),
    // L15-E467)
    Value *W;
    if (X->getType()->isIntegerTy(16) && match(X, m_Trunc(m_Value(W))) &&
        W->getType()->isIntegerTy(32)) {
      Bytes4 S = byteSources(W, Depth - 1, Sub);
      R[0] = S[0];
      R[1] = S[1];
    } else {
      R = Leaf(X);
    }
  } else {
    return Leaf(V);
  }
  Tree.append(Sub.begin(), Sub.end());
  Tree.push_back(I);
  return R;
}

/// 32-bit or trees whose bytes are bytes of other values (constant byte
/// permutes, PTX prmt, byte packing and sign extension of bytes), built half
/// by half: each 16-bit half is at most one bit-field insert of one byte
/// into the other's half (and a shift or a sign fill for the byte), the
/// halves the 32-bit register's, where that takes fewer instructions than
/// the tree.
static cl::opt<bool> AGXByteLoads(
    "agx-byte-loads", cl::init(true), cl::Hidden,
    cl::desc("a word loaded only to take its bytes apart as a vector of "
             "bytes (each zero-extended in a 16-bit half)"));

/// A device i32 load whose users only take its bytes apart (trunc, lshr by
/// whole bytes, and with low masks, zext), every value used otherwise being
/// one byte zero-extended, is a <4 x i8> load: the byte format's access puts
/// each byte, zero-extended, in a 16-bit half, without the shifts and masks
/// (RGBA8 pixels). A byte vector load is no more poisonous than the word.
/// Only the bytes up to the last one used: 1 (an i8 load), 2 or 4.
bool AGXCGP::loadBytesApart(Function &F) {
  if (!AGXByteLoads)
    return false;
  using namespace PatternMatch;
  SmallVector<LoadInst *, 8> Loads;
  for (Instruction &I : instructions(F))
    if (auto *L = dyn_cast<LoadInst>(&I);
        L && L->isSimple() &&
        L->getPointerAddressSpace() == AGX::DEVICE_ADDRESS &&
        ((L->getType()->isIntegerTy(32) && L->getAlign() >= 4) ||
         (L->getType()->isIntegerTy(16) && L->getAlign() >= 2)))
      Loads.push_back(L);
  bool Changed = false;
  for (LoadInst *L : Loads) {
    // The bits [Lo, Hi) of the word each value holds, zero-extended above.
    DenseMap<Value *, std::pair<unsigned, unsigned>> Range;
    SmallVector<Instruction *, 16> Work{L};
    SmallVector<std::pair<Instruction *, unsigned>, 8> Bytes;
    unsigned WordBits = L->getType()->getIntegerBitWidth();
    Range[L] = {0, WordBits};
    bool OK = true;
    while (OK && !Work.empty()) {
      Instruction *V = Work.pop_back_val();
      auto [Lo, Hi] = Range[V];
      bool UsedOutside = false;
      for (User *U : V->users()) {
        auto *UI = cast<Instruction>(U);
        unsigned NLo = Lo, NHi = Hi;
        const APInt *C;
        if (isa<TruncInst>(UI))
          NHi = std::min(Hi, Lo + UI->getType()->getScalarSizeInBits());
        else if (isa<ZExtInst>(UI))
          ;
        else if (match(UI, m_LShr(m_Specific(V), m_APInt(C))) &&
                 C->getZExtValue() % 8 == 0)
          NLo = Lo + C->getZExtValue();
        else if (match(UI, m_And(m_Specific(V), m_APInt(C))) && C->isMask())
          NHi = std::min(Hi, Lo + unsigned(C->countr_one()));
        else {
          UsedOutside = true;
          continue;
        }
        if (NLo >= NHi || !UI->getType()->isIntegerTy()) {
          OK = false;
          break;
        }
        auto It = Range.find(UI);
        if (It == Range.end()) {
          Range[UI] = {NLo, NHi};
          Work.push_back(UI);
        } else if (It->second != std::make_pair(NLo, NHi)) {
          OK = false;
        }
      }
      if (!OK)
        break;
      if (!UsedOutside)
        continue;
      // A value used outside the chain must be one byte (not the word), and
      // not sign-extended: signed bytes share one xor of the word instead
      // (E86), which zero-extended halves would lose.
      if (V == L || Hi - Lo != 8 || Lo % 8 ||
          any_of(V->users(), [](const User *U) {
            return isa<SExtInst, SIToFPInst>(U);
          })) {
        OK = false;
        break;
      }
      Bytes.push_back({V, Lo / 8});
    }
    if (!OK || Bytes.empty())
      continue;
    IRBuilder<> B(L);
    // Only the bytes up to the last one used (1, 2 or 4 from the word's
    // address): the others would take registers for nothing.
    unsigned N = 1;
    for (auto [V, K] : Bytes)
      while (N <= K)
        N *= 2;
    Type *VT = N == 1 ? B.getInt8Ty()
                      : (Type *)FixedVectorType::get(B.getInt8Ty(), N);
    LoadInst *NL = B.CreateAlignedLoad(VT, L->getPointerOperand(),
                                       L->getAlign(), L->getName() + ".bytes");
    NL->setAAMetadata(L->getAAMetadata());
    for (auto [V, K] : Bytes) {
      // The byte's value is used outside the chain: its uses there take
      // the vector element instead.
      B.SetInsertPoint(NL->getNextNode());
      Value *E = B.CreateZExt(N == 1 ? (Value *)NL : B.CreateExtractElement(NL, K),
                              V->getType());
      V->replaceUsesWithIf(E, [&](Use &U) { return !Range.count(U.getUser()); });
    }
    for (auto It = Range.begin(); It != Range.end(); ++It)
      if (auto *I = dyn_cast<Instruction>(It->first); I && I != L)
        I->dropAllReferences();
    for (auto It = Range.begin(); It != Range.end(); ++It)
      if (auto *I = dyn_cast<Instruction>(It->first); I && I != L)
        I->eraseFromParent();
    L->eraseFromParent();
    Changed = true;
  }
  return Changed;
}

/// The values whose low bytes make up V, each at its bit offset, if V is
/// only bytes put together: an or of pieces, zext, shl by whole bytes, a
/// value masked by 255, and a value shifted into the top byte (whose other
/// bits are shifted out).
static bool bytePieces(Value *V, unsigned Shift,
                       SmallVectorImpl<std::pair<Value *, unsigned>> &Pieces,
                       unsigned Depth = 0) {
  using namespace PatternMatch;
  if (Depth > 8)
    return false;
  unsigned W = V->getType()->getScalarSizeInBits();
  Value *A, *B;
  const APInt *C;
  if (match(V, m_Or(m_Value(A), m_APInt(C)))) {
    // A constant's nonzero bytes are pieces of their own (an alpha of 255);
    // its zero bytes are the other operand's.
    for (unsigned K = 0; K < W / 8; ++K) {
      uint64_t Byte = C->extractBitsAsZExtValue(8, 8 * K);
      if (Byte)
        Pieces.push_back(
            {ConstantInt::get(Type::getInt8Ty(V->getContext()), Byte),
             Shift + 8 * K});
    }
    return bytePieces(A, Shift, Pieces, Depth + 1);
  }
  if (match(V, m_Or(m_Value(A), m_Value(B))))
    return bytePieces(A, Shift, Pieces, Depth + 1) &&
           bytePieces(B, Shift, Pieces, Depth + 1);
  if (match(V, m_ZExt(m_Value(A)))) {
    if (A->getType()->getScalarSizeInBits() == 8) {
      Pieces.push_back({A, Shift});
      return true;
    }
    return bytePieces(A, Shift, Pieces, Depth + 1);
  }
  if (match(V, m_Shl(m_Value(A), m_APInt(C))) && C->getZExtValue() % 8 == 0 &&
      C->getZExtValue() < W) {
    unsigned Sh = C->getZExtValue();
    if (Sh == W - 8) {
      Pieces.push_back({A, Shift + Sh});
      return true;
    }
    return bytePieces(A, Shift + Sh, Pieces, Depth + 1);
  }
  if (match(V, m_And(m_Value(A), m_SpecificInt(255)))) {
    Pieces.push_back({A, Shift});
    return true;
  }
  // A value known to fit in its low byte (a clamp to [0, 255]).
  if (isa<Instruction>(V) && W > 8 &&
      computeKnownBits(V, cast<Instruction>(V)->getDataLayout())
              .countMinLeadingZeros() >= W - 8) {
    Pieces.push_back({V, Shift});
    return true;
  }
  return false;
}

static cl::opt<bool> AGXByteStores(
    "agx-byte-stores", cl::init(true), cl::Hidden,
    cl::desc("a device word store of four bytes put together as a store of "
             "the bytes (the byte format, from 16-bit halves)"));

/// A device i32 store of four bytes put together (bytePieces) is a <4 x i8>
/// store of them: the byte format's access stores each 16-bit half's low
/// byte, without the shifts, masks and ors that pack the word.
bool AGXCGP::storeBytesTogether(Function &F) {
  if (!AGXByteStores)
    return false;
  SmallVector<StoreInst *, 8> Stores;
  for (Instruction &I : instructions(F))
    if (auto *St = dyn_cast<StoreInst>(&I);
        St && St->getValueOperand()->getType()->isIntegerTy(32) &&
        St->isSimple() && St->getAlign() >= 4 &&
        St->getPointerAddressSpace() == AGX::DEVICE_ADDRESS)
      Stores.push_back(St);
  bool Changed = false;
  for (StoreInst *St : Stores) {
    SmallVector<std::pair<Value *, unsigned>, 4> Pieces;
    if (!bytePieces(St->getValueOperand(), 0, Pieces) || Pieces.size() != 4)
      continue;
    Value *ByOff[4] = {};
    bool OK = true;
    for (auto [P, Off] : Pieces) {
      if (Off % 8 || Off >= 32 || ByOff[Off / 8]) {
        OK = false;
        break;
      }
      ByOff[Off / 8] = P;
    }
    // (two pieces of one byte: an or of them, not a byte each)
    if (!OK)
      continue;
    // Separate values only (conversions' results, say): bytes of the same
    // word (a byte permute, PTX prmt) are built from its halves already
    // (bit-field inserts), which the halves of a byte store would only move.
    SmallPtrSet<Value *, 4> Roots;
    for (Value *P : ByOff) {
      Value *R = P;
      while (isa<TruncInst, ZExtInst>(R) ||
             (isa<BinaryOperator>(R) &&
              (cast<BinaryOperator>(R)->getOpcode() == Instruction::LShr ||
               cast<BinaryOperator>(R)->getOpcode() == Instruction::AShr ||
               cast<BinaryOperator>(R)->getOpcode() == Instruction::And) &&
              isa<Constant>(cast<BinaryOperator>(R)->getOperand(1))))
        R = cast<Instruction>(R)->getOperand(0);
      OK &= Roots.insert(R).second;
    }
    if (!OK)
      continue;
    IRBuilder<> B(St);
    Value *Vec = PoisonValue::get(FixedVectorType::get(B.getInt8Ty(), 4));
    for (unsigned K = 0; K < 4; ++K)
      Vec = B.CreateInsertElement(Vec, B.CreateTrunc(ByOff[K], B.getInt8Ty()), K);
    StoreInst *NS = B.CreateAlignedStore(Vec, St->getPointerOperand(),
                                         St->getAlign());
    NS->setAAMetadata(St->getAAMetadata());
    Value *Old = St->getValueOperand();
    St->eraseFromParent();
    RecursivelyDeleteTriviallyDeadInstructions(Old);
    Changed = true;
  }
  return Changed;
}

static cl::opt<bool> AGXWordBFloatLoads(
    "agx-word-bfloat-loads", cl::init(true), cl::Hidden,
    cl::desc("a vector of bfloats loaded only to be extended to floats as "
             "32-bit words, each pair's floats the word's halves, and "
             "vectors of bfloats stored as 16-bit integers"));

/// A <2k x bfloat> load whose only users extend it to floats: bfloat is not
/// a register type, so the load was split into a 16-bit load per element,
/// each shifted into a float. Loaded as <2k x i16> instead (one load, as k
/// words), each element zero-extended and shifted left by 16: the DAG makes
/// the high element of a word the word with its low half cleared (an and on
/// the ALU), the low element the word shifted left by 16.
bool AGXCGP::loadBFloatsAsWords(Function &F) {
  if (!AGXWordBFloatLoads)
    return false;
  bool Changed = false;
  SmallVector<LoadInst *, 8> Loads;
  for (Instruction &I : instructions(F)) {
    // A <2k x bfloat> store likewise, as <2k x i16> (the same bits element
    // by element): one store of k words instead of one per element.
    if (auto *St = dyn_cast<StoreInst>(&I)) {
      auto *VT = dyn_cast<FixedVectorType>(St->getValueOperand()->getType());
      if (VT && VT->getElementType()->isBFloatTy() &&
          VT->getNumElements() % 2 == 0 && St->isSimple() &&
          St->getAlign() >= 4) {
        // Element by element (the scalarizer's elements, gathered), so
        // that the DAG sees each element's 16 bits.
        IRBuilder<> B(St);
        unsigned N = VT->getNumElements();
        Value *V = PoisonValue::get(FixedVectorType::get(B.getInt16Ty(), N));
        for (unsigned E = 0; E < N; ++E)
          V = B.CreateInsertElement(
              V,
              B.CreateBitCast(B.CreateExtractElement(St->getValueOperand(), E),
                              B.getInt16Ty()),
              E);
        St->setOperand(0, V);
        Changed = true;
      }
      continue;
    }
    auto *L = dyn_cast<LoadInst>(&I);
    auto *VT = L ? dyn_cast<FixedVectorType>(L->getType()) : nullptr;
    if (!VT || !VT->getElementType()->isBFloatTy() ||
        VT->getNumElements() % 2 || !L->isSimple() || L->getAlign() < 4 ||
        L->user_empty())
      continue;
    auto IsFloatExt = [](const User *U) {
      auto *E = dyn_cast<FPExtInst>(U);
      return E && E->getType()->getScalarType()->isFloatTy();
    };
    // The vector extended, or (after the scalarizer) its elements each.
    if (all_of(L->users(), [&](const User *U) {
          if (IsFloatExt(U))
            return true;
          auto *X = dyn_cast<ExtractElementInst>(U);
          return X && isa<ConstantInt>(X->getIndexOperand()) &&
                 !X->user_empty() && all_of(X->users(), IsFloatExt);
        }))
      Loads.push_back(L);
  }
  for (LoadInst *L : Loads) {
    unsigned N = cast<FixedVectorType>(L->getType())->getNumElements();
    IRBuilder<> B(L);
    // As 16-bit integers, which keeps each element's poison its own (a word
    // with a poison half would be poison whole); the DAG sees the vector as
    // words, each element's float a half of one.
    auto *HT = FixedVectorType::get(B.getInt16Ty(), N);
    LoadInst *W = B.CreateAlignedLoad(HT, L->getPointerOperand(),
                                      L->getAlign(), L->getName() + ".bits");
    W->setAAMetadata(L->getAAMetadata());
    for (unsigned K : {LLVMContext::MD_nontemporal,
                       LLVMContext::MD_invariant_load})
      if (MDNode *MD = L->getMetadata(K))
        W->setMetadata(K, MD);
    SmallVector<Value *, 8> Floats;
    for (unsigned I = 0; I < N; ++I) {
      Value *E = B.CreateZExt(B.CreateExtractElement(W, I), B.getInt32Ty());
      Floats.push_back(B.CreateBitCast(B.CreateShl(E, 16), B.getFloatTy()));
    }
    Value *V = nullptr;
    for (User *U : make_early_inc_range(L->users())) {
      auto *E = cast<Instruction>(U);
      if (auto *X = dyn_cast<ExtractElementInst>(E)) {
        uint64_t Idx = cast<ConstantInt>(X->getIndexOperand())->getZExtValue();
        Value *Fl = Idx < N ? Floats[Idx]
                            : PoisonValue::get(B.getFloatTy());
        for (User *XU : make_early_inc_range(X->users())) {
          cast<Instruction>(XU)->replaceAllUsesWith(Fl);
          cast<Instruction>(XU)->eraseFromParent();
        }
        X->eraseFromParent();
        continue;
      }
      if (!V) {
        V = PoisonValue::get(FixedVectorType::get(B.getFloatTy(), N));
        for (unsigned I = 0; I < N; ++I)
          V = B.CreateInsertElement(V, Floats[I], I);
      }
      E->replaceAllUsesWith(V);
      E->eraseFromParent();
    }
    L->eraseFromParent();
  }
  return Changed || !Loads.empty();
}

bool AGXCGP::permuteBytes(Function &F) {
  if (!AGXBytePermutes)
    return false;
  SmallVector<WeakVH, 16> Roots;
  for (Instruction &I : instructions(F)) {
    if (I.getOpcode() != Instruction::Or || !I.getType()->isIntegerTy(32))
      continue;
    if (I.hasOneUse())
      if (auto *U = dyn_cast<Instruction>(I.user_back());
          U && U->getType()->isIntegerTy(32) &&
          (U->getOpcode() == Instruction::Or ||
           U->getOpcode() == Instruction::And ||
           U->getOpcode() == Instruction::Shl ||
           U->getOpcode() == Instruction::LShr ||
           U->getOpcode() == Instruction::AShr))
        continue;
    Roots.push_back(&I);
  }
  bool Changed = false;
  for (WeakVH &H : Roots) {
    auto *Root = dyn_cast_or_null<Instruction>(H);
    if (!Root)
      continue;
    SmallVector<Instruction *, 16> Tree;
    Bytes4 Src = byteSources(Root, 8, Tree);
    if (Tree.empty() || Tree.back() != Root)
      continue;
    // the instructions that go with the tree: the root and those of one use
    unsigned Old = 0;
    for (Instruction *I : Tree)
      Old += I == Root || I->hasOneUse();
    // a byte of a value narrower than 32 bits: its 16-bit half
    auto HalfCost = [](Value *S) {
      return S->getType()->isIntegerTy(8) ? 1u : 0u;
    };
    auto SignCost = [&](const ByteSrc &B) {
      return HalfCost(B.V) + (B.Idx % 2 ? 1u : 2u);
    };
    auto BothZero = [](const ByteSrc &Q0, const ByteSrc &Q1) {
      return Q0.K == ByteSrc::Zero && Q1.K == ByteSrc::Zero;
    };
    // the bytes of a half are those of a half of one value
    auto ValueHalf = [](const ByteSrc &Q0, const ByteSrc &Q1) {
      return Q0.K == ByteSrc::Byte && Q1.K == ByteSrc::Byte && Q0.V == Q1.V &&
             Q0.Idx % 2 == 0 && Q1.Idx == Q0.Idx + 1;
    };
    // the cost of half H (bytes 2H, 2H + 1), and whether it is zero
    auto PlanHalf = [&](const ByteSrc &Q0, const ByteSrc &Q1) -> unsigned {
      if (BothZero(Q0, Q1))
        return 0;
      if (ValueHalf(Q0, Q1))
        return HalfCost(Q0.V);
      if (Q0.K == ByteSrc::Sign && Q0 == Q1)
        return SignCost(Q0);
      auto Carrier = [&](const ByteSrc &Q) -> unsigned {
        if (Q.K == ByteSrc::Sign)
          return SignCost(Q);
        return HalfCost(Q.V) + Q.Idx % 2;
      };
      if (Q1.K == ByteSrc::Zero)
        return Carrier(Q0) + (Q0.K == ByteSrc::Byte && Q0.Idx % 2 ? 0 : 1);
      if (Q0.K == ByteSrc::Zero)
        return (Q1.K == ByteSrc::Sign ? SignCost(Q1) : HalfCost(Q1.V)) + 1;
      // the low byte's carrier, bfi into the high byte's half (or of it)
      unsigned High = Q1.K == ByteSrc::Sign ? SignCost(Q1) : HalfCost(Q1.V);
      return Carrier(Q0) + High + 1;
    };
    bool Z0 = BothZero(Src[0], Src[1]);
    bool Z1 = BothZero(Src[2], Src[3]);
    unsigned New = PlanHalf(Src[0], Src[1]) + PlanHalf(Src[2], Src[3]) +
                   (Z0 != Z1 ? 1 : 0);
    // a sign-extended byte of a 32-bit value: two shifts
    bool SextByte = Src[0].K == ByteSrc::Byte &&
                    Src[0].V->getType()->isIntegerTy(32) &&
                    Src[1].K == ByteSrc::Sign && Src[1].V == Src[0].V &&
                    Src[1].Idx == Src[0].Idx && Src[2] == Src[1] &&
                    Src[3] == Src[1];
    if (SextByte)
      New = std::min(New, Src[0].Idx == 3 ? 1u : 2u);
    // (halves that are halves of values, or zero, are the register halves
    // instruction selection already makes: only trees with bytes moved)
    auto WholeHalf = [&](const ByteSrc &Q0, const ByteSrc &Q1) {
      return BothZero(Q0, Q1) || ValueHalf(Q0, Q1);
    };
    if (WholeHalf(Src[0], Src[1]) && WholeHalf(Src[2], Src[3]))
      continue;
    if (New >= Old)
      continue;
    IRBuilder<> B(Root);
    Type *I16 = B.getInt16Ty();
    Value *R;
    if (SextByte && New == (Src[0].Idx == 3 ? 1u : 2u)) {
      Value *X = Src[0].V;
      if (Src[0].Idx != 3)
        X = B.CreateShl(X, 24 - 8 * Src[0].Idx);
      R = B.CreateAShr(X, 24);
    } else {
      DenseMap<std::pair<Value *, unsigned>, Value *> Halves, Signs;
      auto Half = [&](Value *S, unsigned K) -> Value * {
        Value *&H = Halves[{S, K}];
        if (H)
          return H;
        if (S->getType()->isIntegerTy(32))
          H = B.CreateTrunc(K ? B.CreateLShr(S, 16) : S, I16);
        else
          H = B.CreateZExtOrTrunc(S, I16);
        return H;
      };
      auto Sign = [&](const ByteSrc &Q) -> Value * {
        Value *&G = Signs[{Q.V, Q.Idx}];
        if (G)
          return G;
        Value *H = Half(Q.V, Q.Idx / 2);
        if (Q.Idx % 2 == 0)
          H = B.CreateShl(H, 8);
        G = B.CreateAShr(H, 15);
        return G;
      };
      // a value with byte Q in its low byte
      auto Low = [&](const ByteSrc &Q) -> Value * {
        if (Q.K == ByteSrc::Sign)
          return Sign(Q);
        Value *H = Half(Q.V, Q.Idx / 2);
        return Q.Idx % 2 ? B.CreateLShr(H, 8) : H;
      };
      auto BuildHalf = [&](const ByteSrc &Q0, const ByteSrc &Q1) -> Value * {
        if (BothZero(Q0, Q1))
          return nullptr;
        if (ValueHalf(Q0, Q1))
          return Half(Q0.V, Q0.Idx / 2);
        if (Q0.K == ByteSrc::Sign && Q0 == Q1)
          return Sign(Q0);
        if (Q1.K == ByteSrc::Zero) {
          Value *L = Low(Q0);
          return Q0.K == ByteSrc::Byte && Q0.Idx % 2
                     ? L
                     : B.CreateAnd(L, ConstantInt::get(I16, 255));
        }
        // the high byte: in the high byte of a half (and its mask), or in
        // the low byte of one shifted up
        Value *Hi;
        if (Q1.K == ByteSrc::Sign)
          Hi = B.CreateAnd(Sign(Q1), ConstantInt::get(I16, 0xff00));
        else if (Q1.Idx % 2)
          Hi = B.CreateAnd(Half(Q1.V, Q1.Idx / 2),
                           ConstantInt::get(I16, 0xff00));
        else
          Hi = B.CreateShl(Half(Q1.V, Q1.Idx / 2), 8);
        if (Q0.K == ByteSrc::Zero)
          return Hi;
        Value *L = B.CreateAnd(Low(Q0), ConstantInt::get(I16, 255));
        return B.CreateOr(L, Hi, "", /*IsDisjoint=*/true);
      };
      Value *H0 = BuildHalf(Src[0], Src[1]);
      Value *H1 = BuildHalf(Src[2], Src[3]);
      Type *I32 = B.getInt32Ty();
      Value *W0 = H0 ? B.CreateZExt(H0, I32) : nullptr;
      Value *W1 = H1 ? B.CreateShl(B.CreateZExt(H1, I32), 16) : nullptr;
      R = W0 && W1 ? B.CreateOr(W0, W1, "", /*IsDisjoint=*/true)
                   : (W0 ? W0 : W1);
    }
    R->takeName(Root);
    Root->replaceAllUsesWith(R);
    RecursivelyDeleteTriviallyDeadInstructions(Root);
    Changed = true;
  }
  return Changed;
}

static cl::opt<bool> AGXHoistAddressParts(
    "agx-hoist-address-parts", cl::init(true), cl::Hidden,
    cl::desc("A loop's integer address ((inv + i) << c) + base as "
             "(base + (inv << c)) + (i << c), the sum before the loop"));

/// An address that PTX computes in 64-bit integers, ((Inv + I) << C) + Base
/// with Inv and Base the same every iteration (a row's offset and a buffer)
/// and I the loop's index (a sign-extended 32-bit counter), is
/// (Base + (Inv << C)) + (I << C) modulo 2^64: the first sum goes before
/// the loop, and the access takes the base and the 32-bit index (two 64-bit
/// additions less each iteration). Loop strength reduction does not see it:
/// I's add has no nsw, so its extension is not a recurrence.
bool AGXCGP::hoistInvariantAddressParts(Function &F) {
  if (!AGXHoistAddressParts)
    return false;
  using namespace PatternMatch;
  DominatorTree DT(F);
  LoopInfo LI(DT);
  bool Changed = false;
  for (Loop *L : LI.getLoopsInPreorder()) {
    BasicBlock *Pre = L->getLoopPreheader();
    if (!Pre)
      continue;
    auto Inv = [&](Value *V) { return L->isLoopInvariant(V); };
    for (BasicBlock *BB : L->blocks()) {
      if (LI.getLoopFor(BB) != L)
        continue;
      for (Instruction &I : make_early_inc_range(*BB)) {
        Value *X, *Base, *A, *Bv;
        const APInt *C = nullptr;
        if (!I.getType()->isIntegerTy(64) ||
            !match(&I, m_c_Add(m_Value(X), m_Value(Base))) || !Inv(Base) ||
            Inv(X) || !X->hasOneUse() ||
            !all_of(I.users(), [](User *U) { return isa<IntToPtrInst>(U); }))
          continue;
        Value *Y = X;
        if (match(X, m_Shl(m_Value(Y), m_APInt(C))) &&
            (C->uge(64) || !Y->hasOneUse()))
          continue;
        if (!match(Y, m_c_Add(m_Value(A), m_Value(Bv))) || !isa<Instruction>(Y))
          continue;
        if (!Inv(A))
          std::swap(A, Bv);
        if (!Inv(A) || Inv(Bv))
          continue;
        IRBuilder<> P(Pre->getTerminator());
        Value *Hoisted = P.CreateAdd(Base, C ? P.CreateShl(A, *C) : A);
        IRBuilder<> B(&I);
        Value *New = B.CreateAdd(Hoisted, C ? B.CreateShl(Bv, *C) : Bv);
        New->takeName(&I);
        I.replaceAllUsesWith(New);
        RecursivelyDeleteTriviallyDeadInstructions(&I);
        Changed = true;
      }
    }
  }
  return Changed;
}

static cl::opt<bool> AGXSpeculateThreadgroupLoads(
    "agx-speculate-threadgroup-loads", cl::init(true), cl::Hidden,
    cl::desc("Run a guarded threadgroup load that stays within its global "
             "unconditionally, a select in place of the if"));

/// A: br c, T, J; T: threadgroup loads within their globals and arithmetic
/// that may run anywhere; br J; J: phis (v = c ? sm[l] : x, the PTX front
/// end's block reductions): T's code runs in A and J's phis are selects. The
/// loads read threadgroup memory every thread may read (each global is
/// allocated for the whole threadgroup, and racing stores make a load's
/// value undefined, not the program, which then selects the other value):
/// an if, its skip and pop fewer, for a select.
bool AGXCGP::speculateThreadgroupLoads(Function &F) {
  if (!AGXSpeculateThreadgroupLoads)
    return false;
  struct Candidate {
    BasicBlock *A, *T, *J;
  };
  SmallVector<Candidate, 4> Candidates;
  for (BasicBlock &BB : F) {
    auto *Br = dyn_cast<CondBrInst>(BB.getTerminator());
    if (!Br)
      continue;
    for (unsigned K = 0; K < 2; ++K) {
      BasicBlock *T = Br->getSuccessor(K), *J = Br->getSuccessor(1 - K);
      if (T == J || T == &BB || J == &BB || T->getSinglePredecessor() != &BB ||
          T->getSingleSuccessor() != J ||
          !isa<UncondBrInst>(T->getTerminator()) || pred_size(J) != 2 ||
          isa<PHINode>(T->front()) || T->size() > 17 ||
          std::distance(J->phis().begin(), J->phis().end()) != 1)
        continue;
      bool HasLoad = false, Ok = true;
      for (Instruction &I : *T) {
        if (I.isTerminator())
          continue;
        if (auto *L = dyn_cast<LoadInst>(&I)) {
          Ok &= L->isSimple() && L->getPointerAddressSpace() == 3;
          HasLoad = true;
        } else {
          Ok &= isSafeToSpeculativelyExecute(&I) && !I.mayReadOrWriteMemory();
        }
      }
      if (Ok && HasLoad)
        Candidates.push_back({&BB, T, J});
    }
  }
  if (Candidates.empty())
    return false;
  AnalysisRanges Ranges(F);
  ThreadgroupAccesses TG;
  TG.build(F);
  const DataLayout &DL = F.getDataLayout();
  SmallVector<Candidate, 4> Safe;
  for (Candidate &C : Candidates) {
    // (within at A's end: the bounds must hold without T's condition)
    bool Ok = true;
    for (Instruction &I : *C.T)
      if (auto *L = dyn_cast<LoadInst>(&I))
        Ok &= TG.within(L->getPointerOperand(),
                        DL.getTypeStoreSize(L->getType()),
                        C.A->getTerminator()) != nullptr;
    if (Ok)
      Safe.push_back(C);
  }
  for (Candidate &C : Safe) {
    auto *Br = cast<CondBrInst>(C.A->getTerminator());
    bool TOnTrue = Br->getSuccessor(0) == C.T;
    Value *Cond = Br->getCondition();
    C.T->getTerminator()->eraseFromParent();
    C.A->splice(Br->getIterator(), C.T);
    IRBuilder<> B(Br);
    for (PHINode &P : make_early_inc_range(C.J->phis())) {
      Value *VT = P.getIncomingValueForBlock(C.T);
      Value *VA = P.getIncomingValueForBlock(C.A);
      Value *Sel = TOnTrue ? B.CreateSelect(Cond, VT, VA, P.getName())
                           : B.CreateSelect(Cond, VA, VT, P.getName());
      P.replaceAllUsesWith(Sel);
      P.eraseFromParent();
    }
    UncondBrInst::Create(C.J, Br->getIterator());
    Br->eraseFromParent();
    C.T->eraseFromParent();
  }
  return !Safe.empty();
}

static cl::opt<bool> AGXSinkBarrierFences(
    "agx-sink-barrier-fences", cl::init(true), cl::Hidden,
    cl::desc("Move a workgroup fence that ends a block into its successors "
             "when each begins with a threadgroup barrier and a workgroup "
             "fence, so that the fence right before the barrier orders for "
             "the one after it"));

/// The first instruction of BB from I on that may touch memory (or a
/// terminator), past instructions that only compute.
static Instruction *nextMemoryInstruction(Instruction *I) {
  while (I && !I->isTerminator() && !I->mayReadOrWriteMemory())
    I = I->getNextNode();
  return I;
}

/// A barrier's release fence hoisted above a branch whose successors each
/// run the barrier (SimplifyCFG's common code of an AIR air.wg.barrier in
/// both arms of an if: fence, barrier, fence in each) is no longer right
/// before the barriers, so AGXLowerControlFlow's merge (the fence before a
/// barrier orders for the one after it, -agx-merge-barrier-fences) and the
/// block barriers miss it, and every path runs two fences. Where the fence is
/// followed in its block only by instructions that touch no memory, and every
/// successor has this block as its only predecessor and begins (past such
/// instructions) with a threadgroup barrier and then a workgroup fence, the
/// fence moves to the start of each successor: every path still runs it once,
/// with no memory access crossing it.
bool AGXCGP::sinkBarrierFences(Function &F) {
  if (!AGXSinkBarrierFences)
    return false;
  SyncScope::ID Workgroup = F.getContext().getOrInsertSyncScopeID("workgroup");
  auto IsWorkgroupFence = [&](const Instruction *I) {
    auto *Fence = dyn_cast_or_null<FenceInst>(I);
    return Fence && Fence->getSyncScopeID() == Workgroup;
  };
  bool Changed = false;
  for (BasicBlock &BB : F) {
    Instruction *Term = BB.getTerminator();
    if (!Term || (!isa<CondBrInst, UncondBrInst, SwitchInst>(Term)) ||
        Term->getNumSuccessors() == 0)
      continue;
    // The last instruction before the terminator that may touch memory.
    Instruction *Fence = Term->getPrevNode();
    while (Fence && !Fence->mayReadOrWriteMemory())
      Fence = Fence->getPrevNode();
    if (!IsWorkgroupFence(Fence))
      continue;
    bool AllBarriers = true;
    for (BasicBlock *Succ : successors(&BB)) {
      if (Succ == &BB || Succ->getSinglePredecessor() != &BB) {
        AllBarriers = false;
        break;
      }
      auto *Barrier = dyn_cast<IntrinsicInst>(
          nextMemoryInstruction(&*Succ->getFirstNonPHIIt()));
      if (!Barrier ||
          Barrier->getIntrinsicID() != Intrinsic::agx_threadgroup_barrier ||
          !IsWorkgroupFence(nextMemoryInstruction(Barrier->getNextNode()))) {
        AllBarriers = false;
        break;
      }
    }
    if (!AllBarriers)
      continue;
    for (BasicBlock *Succ : successors(&BB))
      Fence->clone()->insertBefore(Succ->getFirstInsertionPt());
    Fence->eraseFromParent();
    Changed = true;
  }
  return Changed;
}

/// With "agx-max-threads-per-threadgroup" at most 128, the threadgroup is one
/// aligned block of 4 SIMD-groups (or less: a block cut short by the end of
/// the threadgroup does not wait for the missing groups). Its block_barrier
/// waits for the same threads as threadgroup_barrier, about 3x faster on G14,
/// and orders their threadgroup and device memory, so the workgroup-scope
/// fences right around the barrier go too.
bool AGXCGP::useBlockBarriers(Function &F, const AGXSubtarget &ST) {
  unsigned Threads =
      F.getFnAttributeAsParsedInteger("agx-max-threads-per-threadgroup", 0);
  if (!ST.hasBlockBarrier() || Threads == 0 || Threads > 128)
    return false;
  SmallVector<IntrinsicInst *, 4> Barriers;
  for (Instruction &I : instructions(F))
    if (auto *II = dyn_cast<IntrinsicInst>(&I);
        II && II->getIntrinsicID() == Intrinsic::agx_threadgroup_barrier)
      Barriers.push_back(II);
  SyncScope::ID Workgroup = F.getContext().getOrInsertSyncScopeID("workgroup");
  auto IsWorkgroupFence = [&](Instruction *I) {
    auto *Fence = dyn_cast_or_null<FenceInst>(I);
    return Fence && Fence->getSyncScopeID() == Workgroup;
  };
  for (IntrinsicInst *II : Barriers) {
    for (Instruction *Fence : {II->getPrevNode(), II->getNextNode()})
      if (IsWorkgroupFence(Fence))
        Fence->eraseFromParent();
    IRBuilder<> B(II);
    B.CreateIntrinsic(Intrinsic::agx_block_barrier, {});
    II->eraseFromParent();
  }
  return !Barriers.empty();
}

static bool isSystemScope(SyncScope::ID Scope, LLVMContext &Ctx) {
  return Scope == SyncScope::System ||
         Scope == Ctx.getOrInsertSyncScopeID("one-as");
}

/// Whether a volatile or atomic access must be coherent with the host: a
/// system-scope atomic, or a volatile access, unless it is an atomic whose
/// scope is narrower (workgroup, device), which says how far its coherence
/// reaches whatever its volatility (AIR passes nearly every atomic volatile).
static bool needsHostCoherence(bool Volatile, bool Atomic, SyncScope::ID Scope,
                               LLVMContext &Ctx) {
  if (Atomic)
    return isSystemScope(Scope, Ctx);
  return Volatile;
}

bool AGX::isHostCoherentAccess(const Instruction &I) {
  unsigned AS;
  if (const auto *L = dyn_cast<LoadInst>(&I)) {
    if (!needsHostCoherence(L->isVolatile(), L->isAtomic(), L->getSyncScopeID(),
                            I.getContext()))
      return false;
    AS = L->getPointerAddressSpace();
  } else if (const auto *S = dyn_cast<StoreInst>(&I)) {
    if (!needsHostCoherence(S->isVolatile(), S->isAtomic(), S->getSyncScopeID(),
                            I.getContext()))
      return false;
    AS = S->getPointerAddressSpace();
  } else {
    return false;
  }
  return AS == AGX::DEVICE_ADDRESS || AS == AGX::GENERIC_ADDRESS;
}

bool AGX::isHostCoherentAccess(const MachineInstr &MI) {
  LLVMContext &Ctx = MI.getMF()->getFunction().getContext();
  for (const MachineMemOperand *MMO : MI.memoperands())
    if (needsHostCoherence(MMO->isVolatile(), MMO->isAtomic(),
                           MMO->getSyncScopeID(), Ctx))
      return true;
  return false;
}

/// Host memory written during a dispatch is seen only by a coherent load
/// after an f59d, and the host sees a store during the dispatch only when it
/// is coherent and followed by an f533 (ptx-re-blockers B7, Apple-M2-Playground
/// 2026-10-16-cpu-gpu-visibility). The coherency bit is set when the access is
/// encoded (AGXMCInstLower); the barriers go here.
bool AGXCGP::fenceHostCoherentAccesses(Function &F) {
  SmallVector<Instruction *, 8> Accesses;
  for (Instruction &I : instructions(F))
    if (AGX::isHostCoherentAccess(I))
      Accesses.push_back(&I);
  if (Accesses.empty())
    return false;
  Module &M = *F.getParent();
  Function *Barrier = Intrinsic::getOrInsertDeclaration(
      &M, Intrinsic::agx_memory_barrier);
  for (Instruction *I : Accesses) {
    IRBuilder<> B(I);
    if (isa<StoreInst>(I))
      B.SetInsertPoint(I->getNextNode());
    // f59d is memory_barrier 3, 1, 9; f533 is 0, 3, 3.
    unsigned A = isa<LoadInst>(I) ? 3 : 0, Bv = isa<LoadInst>(I) ? 1 : 3,
             C = isa<LoadInst>(I) ? 9 : 3;
    B.CreateCall(Barrier, {B.getInt32(A), B.getInt32(Bv), B.getInt32(C)});
  }
  return true;
}
