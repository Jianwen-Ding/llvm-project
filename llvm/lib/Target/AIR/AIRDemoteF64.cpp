//===- AIRDemoteF64.cpp - Demote double to float -------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "AIRDemoteF64.h"
#include "AIR.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/Module.h"
#include "llvm/InitializePasses.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/raw_ostream.h"

using namespace llvm;

#define DEBUG_TYPE "air-demote-f64"

namespace {

// Whether T is double, a vector of double or an array of those.
static bool hasF64(Type *T) {
  if (auto *AT = dyn_cast<ArrayType>(T))
    return hasF64(AT->getElementType());
  return T->getScalarType()->isDoubleTy();
}

static Type *demoteTy(Type *T) {
  if (!hasF64(T))
    return T;
  if (auto *AT = dyn_cast<ArrayType>(T))
    return ArrayType::get(demoteTy(AT->getElementType()), AT->getNumElements());
  return T->getWithNewType(Type::getFloatTy(T->getContext()));
}

static bool instrTouchesF64(const Instruction &I) {
  return hasF64(I.getType()) || any_of(I.operands(), [](const Value *Op) {
           return hasF64(Op->getType());
         });
}

class F64Demoter {
  Function &F;
  DenseMap<Value *, Value *> Map;
  SmallVector<Instruction *, 32> Dead;

public:
  F64Demoter(Function &F) : F(F) {}

  Value *get(Value *V) {
    if (auto It = Map.find(V); It != Map.end())
      return It->second;
    if (!hasF64(V->getType()))
      return V;
    if (auto *C = dyn_cast<Constant>(V))
      return Map[V] = demoteConstant(C);
    return V;
  }

  Constant *demoteConstant(Constant *C) {
    Type *DT = demoteTy(C->getType());
    if (DT == C->getType())
      return C;
    auto ToSingle = [&](APFloat V) {
      bool Lost;
      V.convert(APFloat::IEEEsingle(), APFloat::rmNearestTiesToEven, &Lost);
      return ConstantFP::get(DT->getContext(), V);
    };
    if (auto *CFP = dyn_cast<ConstantFP>(C))
      return ToSingle(CFP->getValueAPF());
    if (isa<UndefValue>(C))
      return UndefValue::get(DT);
    if (isa<PoisonValue>(C))
      return PoisonValue::get(DT);
    if (C->isNullValue())
      return Constant::getNullValue(DT);
    SmallVector<Constant *, 8> Elts;
    if (auto *CDV = dyn_cast<ConstantDataVector>(C)) {
      for (unsigned I = 0, E = CDV->getNumElements(); I != E; ++I)
        Elts.push_back(ToSingle(CDV->getElementAsAPFloat(I)));
      return ConstantVector::get(Elts);
    }
    if (isa<ConstantVector, ConstantArray>(C)) {
      for (Value *Op : C->operands())
        Elts.push_back(demoteConstant(cast<Constant>(Op)));
      if (auto *AT = dyn_cast<ArrayType>(DT))
        return ConstantArray::get(AT, Elts);
      return ConstantVector::get(Elts);
    }
    LLVM_DEBUG(dbgs() << "air-demote-f64: unhandled f64 constant: " << *C
                      << "\n");
    return C;
  }

  void run() {
    for (Instruction &I : instructions(F))
      if (instrTouchesF64(I))
        processInstruction(&I);

    // (Only the phis made for f64 phis; an fpext of a float phi, say, maps to
    // that phi itself.)
    for (auto &KV : Map) {
      auto *OldPhi = dyn_cast<PHINode>(KV.first);
      auto *NewPhi = dyn_cast_or_null<PHINode>(KV.second);
      if (OldPhi && NewPhi) {
        for (unsigned I = 0, E = OldPhi->getNumIncomingValues(); I != E; ++I)
          NewPhi->setIncomingValue(I, get(OldPhi->getIncomingValue(I)));
      }
    }

    for (Instruction *I : reverse(Dead)) {
      if (!I->use_empty())
        if (Value *R = Map.lookup(I))
          I->replaceAllUsesWith(R);
      if (I->use_empty())
        I->eraseFromParent();
    }
  }

private:
  void record(Instruction *Old, Value *New) {
    Map[Old] = New;
    Dead.push_back(Old);
  }

  void processInstruction(Instruction *I) {
    IRBuilder<> B(I);
    auto RecordWithFMF = [&](Value *NV) {
      if (auto *NI = dyn_cast<Instruction>(NV))
        NI->copyFastMathFlags(I);
      record(I, NV);
    };

    switch (I->getOpcode()) {
    case Instruction::FPTrunc:
    case Instruction::FPExt:
    case Instruction::SIToFP:
    case Instruction::UIToFP:
    case Instruction::FPToSI:
    case Instruction::FPToUI:
    case Instruction::BitCast: {
      // (CreateCast returns Src itself when it already has the type.)
      Value *Src = get(I->getOperand(0));
      if (isa<BitCastInst>(I) && I->getType()->isDoubleTy() &&
          Src->getType()->isIntegerTy(64))
        record(I, narrowDoubleBitsToFloat(Src, B));
      else
        record(I, B.CreateCast(cast<CastInst>(I)->getOpcode(), Src,
                               demoteTy(I->getType()), I->getName()));
      return;
    }
    default:
      break;
    }

    if (auto *BO = dyn_cast<BinaryOperator>(I)) {
      RecordWithFMF(B.CreateBinOp(BO->getOpcode(), get(BO->getOperand(0)),
                                  get(BO->getOperand(1)), BO->getName()));
      return;
    }
    if (auto *UO = dyn_cast<UnaryOperator>(I)) {
      RecordWithFMF(
          B.CreateUnOp(UO->getOpcode(), get(UO->getOperand(0)), UO->getName()));
      return;
    }
    if (auto *FC = dyn_cast<FCmpInst>(I)) {
      RecordWithFMF(B.CreateFCmp(FC->getPredicate(), get(FC->getOperand(0)),
                                 get(FC->getOperand(1)), FC->getName()));
      return;
    }

    if (auto *Sel = dyn_cast<SelectInst>(I)) {
      record(Sel, B.CreateSelect(Sel->getCondition(), get(Sel->getTrueValue()),
                                 get(Sel->getFalseValue()), Sel->getName()));
      return;
    }

    if (auto *Phi = dyn_cast<PHINode>(I)) {
      PHINode *NP = B.CreatePHI(demoteTy(Phi->getType()),
                                Phi->getNumIncomingValues(), Phi->getName());
      for (unsigned i = 0, e = Phi->getNumIncomingValues(); i != e; ++i)
        NP->addIncoming(get(Phi->getIncomingValue(i)),
                        Phi->getIncomingBlock(i));
      record(Phi, NP);
      return;
    }

    if (auto *EE = dyn_cast<ExtractElementInst>(I)) {
      record(EE, B.CreateExtractElement(get(EE->getVectorOperand()),
                                        EE->getIndexOperand(), EE->getName()));
      return;
    }
    if (auto *IE = dyn_cast<InsertElementInst>(I)) {
      record(IE, B.CreateInsertElement(get(IE->getOperand(0)),
                                       get(IE->getOperand(1)),
                                       IE->getOperand(2), IE->getName()));
      return;
    }
    if (auto *SV = dyn_cast<ShuffleVectorInst>(I)) {
      record(SV, B.CreateShuffleVector(get(SV->getOperand(0)),
                                       get(SV->getOperand(1)),
                                       SV->getShuffleMask(), SV->getName()));
      return;
    }

    if (auto *CB = dyn_cast<CallInst>(I)) {
      processCall(CB, B);
      return;
    }

    if (auto *Ret = dyn_cast<ReturnInst>(I)) {
      if (Ret->getReturnValue() && hasF64(Ret->getReturnValue()->getType()))
        LLVM_DEBUG(dbgs() << "air-demote-f64: f64 return in " << F.getName()
                          << "\n");
      return;
    }

    if (auto *LD = dyn_cast<LoadInst>(I)) {
      if (LD->getType()->isDoubleTy())
        LLVM_DEBUG(dbgs() << "air-demote-f64: f64 load in " << F.getName()
                          << "\n");
      return;
    }

    LLVM_DEBUG(dbgs() << "air-demote-f64: unhandled f64 instr: " << *I << "\n");
  }

  Value *narrowDoubleBitsToFloat(Value *Bits64, IRBuilder<> &B) {
    LLVMContext &C = B.getContext();
    Type *I32 = Type::getInt32Ty(C);
    Type *I64 = Type::getInt64Ty(C);
    auto i64 = [&](uint64_t v) { return ConstantInt::get(I64, v); };
    auto i32 = [&](uint32_t v) { return ConstantInt::get(I32, v); };

    Value *Sign = B.CreateTrunc(
        B.CreateLShr(B.CreateAnd(Bits64, i64(0x8000000000000000ULL)), i64(32)),
        I32);
    Value *Exp = B.CreateTrunc(
        B.CreateAnd(B.CreateLShr(Bits64, i64(52)), i64(0x7FF)), I32);
    Value *Mant = B.CreateAnd(Bits64, i64(0xFFFFFFFFFFFFFULL));

    Value *NewExp = B.CreateAdd(B.CreateSub(Exp, i32(1023)), i32(127));
    Value *FullMant = B.CreateOr(Mant, i64(0x10000000000000ULL));

    Value *Subnormal = B.CreateICmpSLE(NewExp, i32(0));
    Value *Sh = B.CreateSelect(
        Subnormal, B.CreateAdd(i32(29), B.CreateSub(i32(1), NewExp)), i32(29));
    Value *Sh64 = B.CreateZExt(Sh, I64);

    Value *Shifted = B.CreateLShr(FullMant, Sh64);
    Value *RoundBit =
        B.CreateAnd(B.CreateLShr(FullMant, B.CreateSub(Sh64, i64(1))), i64(1));
    Value *StickyMask =
        B.CreateSub(B.CreateShl(i64(1), B.CreateSub(Sh64, i64(1))), i64(1));
    Value *Sticky = B.CreateICmpNE(B.CreateAnd(FullMant, StickyMask), i64(0));
    Value *RoundUp = B.CreateAnd(
        B.CreateICmpNE(RoundBit, i64(0)),
        B.CreateOr(Sticky,
                   B.CreateICmpNE(B.CreateAnd(Shifted, i64(1)), i64(0))));
    Value *RoundInc = B.CreateSelect(RoundUp, i64(1), i64(0));

    Value *SubRes =
        B.CreateOr(Sign, B.CreateTrunc(B.CreateAdd(Shifted, RoundInc), I32));

    Value *MantLow = B.CreateAnd(B.CreateTrunc(Shifted, I32), i32(0x7FFFFF));
    Value *NormBase =
        B.CreateOr(Sign, B.CreateOr(B.CreateShl(NewExp, i32(23)), MantLow));
    Value *NormRes = B.CreateAdd(NormBase, B.CreateTrunc(RoundInc, I32));

    Value *IsInfNan = B.CreateICmpEQ(Exp, i32(0x7FF));
    Value *MantNonZero = B.CreateICmpNE(Mant, i64(0));
    Value *InfNanMant = B.CreateSelect(
        MantNonZero,
        B.CreateOr(B.CreateTrunc(B.CreateLShr(Mant, i64(29)), I32),
                   i32(0x400000)),
        i32(0));
    Value *InfNanRes =
        B.CreateOr(Sign, B.CreateOr(i32(0x7F800000), InfNanMant));

    Value *Overflow = B.CreateICmpSGE(NewExp, i32(255));
    Value *OverflowRes = B.CreateOr(Sign, i32(0x7F800000));
    Value *FlushZero =
        B.CreateOr(B.CreateICmpEQ(Exp, i32(0)), B.CreateICmpSGE(Sh, i32(64)));

    Value *Res = B.CreateSelect(Subnormal, SubRes, NormRes);
    Res = B.CreateSelect(FlushZero, Sign, Res);
    Res = B.CreateSelect(Overflow, OverflowRes, Res);
    Res = B.CreateSelect(IsInfNan, InfNanRes, Res);
    return B.CreateBitCast(Res, Type::getFloatTy(C));
  }

  void processCall(CallInst *CB, IRBuilder<> &B) {
    Function *Callee = CB->getCalledFunction();
    bool RetF64 = hasF64(CB->getType());

    if (Callee && Callee->isIntrinsic()) {
      SmallVector<Value *, 4> Args;
      for (Value *A : CB->args())
        Args.push_back(get(A));
      Function *NewFn = Intrinsic::getOrInsertDeclaration(
          F.getParent(), Callee->getIntrinsicID(), {demoteTy(CB->getType())});
      CallInst *NC = B.CreateCall(NewFn, Args);
      NC->setName(CB->getName());
      NC->copyFastMathFlags(CB);
      if (RetF64)
        record(CB, NC);
      else {
        CB->replaceAllUsesWith(NC);
        Dead.push_back(CB);
      }
      return;
    }

    if (RetF64 ||
        any_of(CB->args(), [](Value *A) { return hasF64(A->getType()); }))
      LLVM_DEBUG(dbgs() << "air-demote-f64: f64 user call: " << *CB << "\n");
  }
};

static bool demoteF64(Module &M) {
  bool Changed = false;
  for (Function &F : M) {
    if (!any_of(instructions(F), instrTouchesF64))
      continue;
    F64Demoter(F).run();
    Changed = true;
  }

  for (Function &Fn : make_early_inc_range(M))
    if (Fn.isDeclaration() && Fn.isIntrinsic() && Fn.use_empty() &&
        (hasF64(Fn.getReturnType()) ||
         any_of(Fn.getFunctionType()->params(), hasF64)))
      Fn.eraseFromParent();

  return Changed;
}

} // namespace

AIR_DEFINE_MODULE_PASS(AIRDemoteF64, demoteF64, DEBUG_TYPE,
                       "AIR Demote f64 to f32")
