//===- AIRBFloat16CastDecompose.cpp - Decompose bf16 casts -------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "AIRBFloat16CastDecompose.h"
#include "AIR.h"
#include "AIRIRUtils.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"
#include "llvm/InitializePasses.h"

using namespace llvm;

#define DEBUG_TYPE "air-bfloat16-cast-decompose"

static constexpr StringLiteral kAIRConvertPrefix("air.convert");

/// Under air.ieee-fp32, AIR's functions that take a subnormal for a zero on the M2 Max
/// (air.ceil.f32 of the smallest subnormal gives 0, air.log2.f32 -inf) are told apart on the
/// bits: a float comparison would read the flushed value too.
static bool strictSubnormals(Module &M) {
  if (!metal::wantsIEEEFP32(M))
    return false;
  // The precise functions: strict mode has no error margin to spend.
  for (auto [Fast, Precise] : {std::pair{"air.fast_exp2.f32", "air.exp2.f32"},
                               std::pair{"air.fast_log2.f32", "air.log2.f32"}})
    if (Function *Fn = M.getFunction(Fast)) {
      Fn->setName(Precise);
      Fn->removeFnAttr(Attribute::NoBuiltin);
    }
  SmallVector<CallInst *, 8> Calls;
  for (StringRef Name : {"air.ceil.f32", "air.floor.f32", "air.trunc.f32", "air.rint.f32",
                         "air.sin.f32", "air.fast_sin.f32", "air.log2.f32", "air.exp2.f32"})
    if (Function *Fn = M.getFunction(Name))
      append_range(Calls, metal::directCalls(*Fn));
  for (CallInst *CI : Calls) {
    StringRef Name = CI->getCalledFunction()->getName();
    SmallVector<Use *, 4> Uses(make_pointer_range(CI->uses()));
    IRBuilder<> B(CI->getNextNode());
    Type *F32 = B.getFloatTy();
    Value *X = CI->getArgOperand(0);
    Value *Bits = B.CreateBitCast(X, B.getInt32Ty());
    Value *Neg = B.CreateICmpSLT(Bits, B.getInt32(0));
    Value *Mag = B.CreateAnd(Bits, 0x7fffffff);
    // (nonzero and below the normal numbers)
    Value *Sub = B.CreateICmpULT(B.CreateSub(Mag, B.getInt32(1)), B.getInt32(0x7fffff));
    auto Const = [&](float V) { return ConstantFP::get(F32, V); };
    Value *Signed0 = B.CreateBitCast(B.CreateAnd(Bits, 0x80000000), F32);
    Value *R;
    if (Name == "air.ceil.f32") {
      R = B.CreateSelect(Sub, B.CreateSelect(Neg, Const(-0.0f), Const(1.0f)), CI);
    } else if (Name == "air.floor.f32") {
      R = B.CreateSelect(Sub, B.CreateSelect(Neg, Const(-1.0f), Const(0.0f)), CI);
    } else if (Name == "air.trunc.f32" || Name == "air.rint.f32") {
      R = B.CreateSelect(Sub, Signed0, CI);
    } else if (Name == "air.exp2.f32") {
      // 2^n of an integer n has an exact result (air.exp2.f32 of -1 is 2 ulps below 0.5): its bits.
      Value *Small = B.CreateICmpULE(Mag, B.getInt32(0x42FE0000)); // |x| <= 127
      Value *In = B.CreateSelect(Small, X, Const(0.5f));
      Value *N = B.CreateFPToSI(In, B.getInt32Ty());
      Value *Int = B.CreateFCmpOEQ(B.CreateSIToFP(N, F32), In);
      Value *Normal = B.CreateICmpSGE(N, B.getInt32(-126));
      Value *Exact = B.CreateBitCast(B.CreateShl(B.CreateAdd(N, B.getInt32(127)), 23), F32);
      R = B.CreateSelect(B.CreateAnd(B.CreateAnd(Small, Int), Normal), Exact, CI);
    } else if (Name.ends_with("sin.f32")) {
      // sin x = x below the normal numbers, and for both zeros
      R = B.CreateSelect(B.CreateICmpULT(Mag, B.getInt32(0x800000)), X, CI);
    } else {
      // A subnormal is its mantissa, exact as a normal float, times 2^-149.
      auto *Log = cast<CallInst>(CI->clone());
      Log->setArgOperand(0, B.CreateUIToFP(Mag, F32));
      B.Insert(Log);
      Value *Pos = B.CreateFAdd(Log, Const(-149.0f));
      Value *NaN = B.CreateBitCast(B.getInt32(0x7fffffff), F32);
      R = B.CreateSelect(Sub, B.CreateSelect(Neg, NaN, Pos), CI);
    }
    for (Use *U : Uses)
      U->set(R);
  }
  return !Calls.empty();
}

static bool bfloat16CastDecompose(Module &M) {
  bool Changed = false;
  Type *BF16 = Type::getBFloatTy(M.getContext());
  Type *F32 = Type::getFloatTy(M.getContext());
  Type *I32 = Type::getInt32Ty(M.getContext());
  Type *I16 = Type::getInt16Ty(M.getContext());

  // Elem, or the vector of it with the shape of Ref.
  auto matchShape = [](Type *Elem, Type *Ref) {
    return Ref->getWithNewType(Elem);
  };
  // Replaces I by R, which takes its name.
  auto Replace = [&](Instruction *I, Value *R) {
    metal::replaceAndTakeName(I, R);
    Changed = true;
  };

  // Phase -1: fptosi/fptoui from half or bfloat go through f32, which holds
  // every half and bfloat value exactly. Metal reads a bfloat operand of
  // fptosi as half, and its compiler can hang on half -> i64 (a
  // PTX-formalization cvt.rmi.s64.f16 request never finished compiling). The
  // fpext bfloat this creates is decomposed by phase 0.
  for (Function &F : M)
    for (Instruction &Inst : make_early_inc_range(instructions(F))) {
      Instruction *I = &Inst;
      if (!isa<FPToSIInst, FPToUIInst>(I))
        continue;
      Value *Src = I->getOperand(0);
      Type *SrcElem = Src->getType()->getScalarType();
      if (!SrcElem->isHalfTy() && !SrcElem->isBFloatTy())
        continue;
      IRBuilder<> B(I);
      Value *Wide =
          B.CreateFPExt(Src, matchShape(F32, Src->getType()), "to_f32");
      Replace(I,
              B.CreateCast(cast<CastInst>(I)->getOpcode(), Wide, I->getType()));
    }

  // Phase -1b: AIR's bfloat functions (air.rint.bf16, air.fabs.bf16,
  // air.fma.bf16, ...) and bfloat compares are computed in f32: Metal's
  // compiler never finishes compiling those functions on the M2 Max (the
  // service's runner times out; PTX-formalization cvt.rni.s8.bf16 and the
  // air-gpu bf16_fabs_bits / bf16_fma cases). Every bfloat is an f32; the
  // result is rounded back by the fptrunc phase 0 decomposes.
  SmallVector<Function *, 4> BF16Fns;
  for (Function &F : M)
    for (Instruction &Inst : make_early_inc_range(instructions(F))) {
      Instruction *I = &Inst;
      if (auto *Cmp = dyn_cast<FCmpInst>(I)) {
        if (!Cmp->getOperand(0)->getType()->getScalarType()->isBFloatTy())
          continue;
        IRBuilder<> B(I);
        Type *F32T = matchShape(F32, Cmp->getOperand(0)->getType());
        Replace(I, B.CreateFCmp(Cmp->getPredicate(),
                                B.CreateFPExt(Cmp->getOperand(0), F32T),
                                B.CreateFPExt(Cmp->getOperand(1), F32T)));
        continue;
      }
      auto *CI = dyn_cast<CallInst>(I);
      Function *Callee = CI ? CI->getCalledFunction() : nullptr;
      // Conversions and atomics name more than one type; they are not
      // math on bfloat values.
      if (!Callee || !Callee->getName().starts_with("air.") ||
          !Callee->getName().ends_with("bf16") ||
          Callee->getName().starts_with(kAIRConvertPrefix) ||
          Callee->getName().contains("atomic"))
        continue;
      // air.<fn>.bf16 / air.<fn>.v<N>bf16 -> air.<fn>.f32 / air.<fn>.v<N>f32
      std::string Name = (Callee->getName().drop_back(4) + "f32").str();
      auto Widen = [&](Type *T) {
        return T->getScalarType()->isBFloatTy() ? matchShape(F32, T) : T;
      };
      IRBuilder<> B(I);
      SmallVector<Value *, 4> Args;
      SmallVector<Type *, 4> ArgTys;
      for (Value *A : CI->args()) {
        ArgTys.push_back(Widen(A->getType()));
        Args.push_back(B.CreateFPExt(A, ArgTys.back()));
      }
      Type *RetTy = Widen(CI->getType());
      FunctionCallee Fn =
          M.getOrInsertFunction(Name, FunctionType::get(RetTy, ArgTys, false),
                                Callee->getAttributes());
      Replace(I, B.CreateFPTrunc(B.CreateCall(Fn, Args), CI->getType()));
      if (!is_contained(BF16Fns, Callee))
        BF16Fns.push_back(Callee);
    }
  for (Function *Fn : BF16Fns)
    if (Fn->use_empty())
      Fn->eraseFromParent();

  // Phase 0: decompose fptrunc f32 -> bfloat (round-to-nearest-even) and
  // fpext bfloat -> f32, both as integer bit manipulation — the native casts
  // are miscompiled by the GPU JIT. Scalar and vector.
  //
  // NaNs: the rounding add carries out of a NaN whose high mantissa bits are
  // set (0x7fffffff + 0x7fff + 1 is 0x8000ffff: -0), so a NaN keeps its high
  // bits with the quiet bit set instead. NaN is detected with integer
  // operations only: a `fcmp uno` + `select` is undefined under the module's
  // `air.compile.fast_math_enable` (which implies `nnan`), and the GPU JIT
  // miscompiled that select and its bitcast chain (most visibly inside the
  // bf16 atomic-add CAS loop, which corrupted adjacent lanes into NaN).
  for (Function &F : M)
    for (Instruction &Inst : make_early_inc_range(instructions(F))) {
      Instruction *I = &Inst;
      if (isa<FPTruncInst>(I) && I->getType()->getScalarType() == BF16 &&
          I->getOperand(0)->getType()->getScalarType() == F32) {
        IRBuilder<> B(I);
        Value *Src = I->getOperand(0);
        Type *I32T = matchShape(I32, I->getType());
        Type *I16T = matchShape(I16, I->getType());
        Value *Bits = B.CreateBitCast(Src, I32T, "f32_bits");
        Value *Lsb = B.CreateAnd(B.CreateLShr(Bits, 16), 1, "bf16_lsb");
        Value *Rounded = B.CreateAdd(
            Bits, B.CreateAdd(Lsb, ConstantInt::get(I32T, 0x7fff)), "bf16_rnd");
        Value *Abs = B.CreateAnd(Bits, ConstantInt::get(I32T, 0x7fffffff));
        Value *IsNaN = B.CreateICmpUGT(Abs, ConstantInt::get(I32T, 0x7f800000));
        Value *Quiet =
            B.CreateOr(B.CreateLShr(Bits, 16), ConstantInt::get(I32T, 0x40));
        Rounded = B.CreateSelect(IsNaN, Quiet, B.CreateLShr(Rounded, 16));
        Value *Res = B.CreateTrunc(Rounded, I16T);
        Value *BF = B.CreateBitCast(Res, I->getType(), I->getName());
        I->replaceAllUsesWith(BF);
        I->eraseFromParent();
        Changed = true;
      } else if (isa<FPExtInst>(I) &&
                 I->getOperand(0)->getType()->getScalarType() == BF16 &&
                 I->getType()->getScalarType() == F32) {
        IRBuilder<> B(I);
        Value *Src = I->getOperand(0);
        Type *I32T = matchShape(I32, I->getType());
        Type *I16T = matchShape(I16, I->getType());
        Value *Bits = B.CreateBitCast(Src, I16T, "bf16_bits");
        Value *Wide = B.CreateZExt(Bits, I32T, "bf16_zext");
        Value *Shifted = B.CreateShl(Wide, 16, "f32_bits");
        Value *FP = B.CreateBitCast(Shifted, I->getType(), I->getName());
        I->replaceAllUsesWith(FP);
        I->eraseFromParent();
        Changed = true;
      }
    }

  // Phase 0.5: sink a vector `bitcast <N x i16> -> <N x bfloat>` (the RNE
  // decompose tail) through its extractelement users to scalars. When the i16
  // vector traces back to a simdgroup_matrix accumulator, the AGX JIT
  // miscompiles MULTI-LANE extraction of the narrow <N x i16> register to zero
  // (a single-lane extract, and the integer RNE math itself, are fine — the
  // bug is narrowing the wide simdgroup f32 register to i16 *as a vector* and
  // then pulling several lanes out of it). If the i16 vector is a
  // `trunc <N x i32> -> <N x i16>`, sink the trunc too so the extract reads the
  // <N x i32> (full-width) register and the trunc+reinterpret run on scalars.
  // Every vector op is preserved; only the free trunc/reinterpret moves to
  // scalars — no extra work, no scalarized arithmetic. Same shape for half.
  for (Function &F : M) {
    SmallVector<Instruction *, 8> DeadBC;
    for (Instruction &Inst : instructions(F)) {
      auto *BC = dyn_cast<BitCastInst>(&Inst);
      if (!BC)
        continue;
      auto *DstVT = dyn_cast<FixedVectorType>(BC->getType());
      auto *SrcVT = dyn_cast<FixedVectorType>(BC->getSrcTy());
      if (!DstVT || !SrcVT)
        continue;
      Type *DstElem = DstVT->getElementType();
      if (!DstElem->isBFloatTy() && !DstElem->isHalfTy())
        continue;
      if (!SrcVT->getElementType()->isIntegerTy(16))
        continue;
      if (BC->use_empty() || !all_of(BC->users(), IsaPred<ExtractElementInst>))
        continue;
      // (The source of a trunc to a fixed vector is one too.)
      Value *Vec = BC->getOperand(0);
      if (auto *Trn = dyn_cast<TruncInst>(Vec))
        Vec = Trn->getOperand(0);
      for (User *U : make_early_inc_range(BC->users())) {
        auto *EE = cast<ExtractElementInst>(U);
        IRBuilder<> B(EE);
        // (CreateTrunc of an i16 to i16 is the i16.)
        Value *Si = B.CreateTrunc(
            B.CreateExtractElement(Vec, EE->getIndexOperand()), I16);
        EE->replaceAllUsesWith(B.CreateBitCast(Si, DstElem));
        DeadBC.push_back(EE);
      }
      DeadBC.push_back(BC);
    }
    for (Instruction *I : DeadBC)
      if (I->use_empty())
        I->eraseFromParent();
  }

  // Phase 1: decompose sitofp/uitofp iN -> bfloat via f32 + bit manipulation.
  // The magnitude is first rounded to bfloat's 8 significant bits, to nearest
  // even, in the integer domain: converting to f32 first and truncating to
  // bfloat would round twice (and the truncation alone rounds toward zero).
  // The rounded magnitude q * 2^sh (q < 2^9) then converts to f32 exactly.
  for (Function &F : M)
    for (Instruction &Inst : make_early_inc_range(instructions(F))) {
      Instruction *I = &Inst;
      if (!isa<SIToFPInst, UIToFPInst>(I) ||
          I->getType()->getScalarType() != BF16)
        continue;
      IRBuilder<> B(I);
      Type *F32T = matchShape(F32, I->getType());
      Type *I32T = matchShape(I32, I->getType());
      Type *I16T = matchShape(I16, I->getType());
      Value *X = I->getOperand(0);
      Type *XT = X->getType();
      unsigned W = XT->getScalarSizeInBits();
      if (W < 32) {
        X = isa<SIToFPInst>(I) ? B.CreateSExt(X, I32T) : B.CreateZExt(X, I32T);
        XT = I32T;
        W = 32;
      }
      bool Signed = isa<SIToFPInst>(I);
      Value *Neg =
          Signed ? B.CreateICmpSLT(X, Constant::getNullValue(XT)) : nullptr;
      // |x| as an unsigned value (INT_MIN's magnitude is its bit pattern).
      Value *Mag = Signed ? B.CreateSelect(Neg, B.CreateNeg(X), X) : X;
      auto C = [&](uint64_t V) { return ConstantInt::get(XT, V); };
      // The bit length of |x| from the exponent of its f32 conversion
      // (no llvm.ctlz: LLVMToAIRIntrinsics has run), one less where the
      // conversion rounded up to the next power of two; 0 for 0.
      Value *MagF = B.CreateBitCast(B.CreateUIToFP(Mag, F32T), I32T);
      Value *E =
          B.CreateSub(B.CreateLShr(MagF, 23), ConstantInt::get(I32T, 126));
      E = B.CreateSelect(B.CreateICmpSGT(E, ConstantInt::get(I32T, W)),
                         ConstantInt::get(I32T, W), E);
      Value *Bits = B.CreateZExtOrTrunc(E, XT);
      Value *Top = B.CreateLShr(Mag, B.CreateSub(Bits, C(1)));
      Bits = B.CreateSelect(B.CreateICmpEQ(Top, C(0)), B.CreateSub(Bits, C(1)),
                            Bits);
      Bits = B.CreateSelect(B.CreateICmpEQ(Mag, C(0)), C(0), Bits);
      // sh = max(bits - 8, 0): the bits below bfloat's precision.
      Value *Sh = B.CreateSelect(B.CreateICmpUGT(Bits, C(8)),
                                 B.CreateSub(Bits, C(8)), C(0));
      Value *Q = B.CreateLShr(Mag, Sh);
      Value *Rem = B.CreateSub(Mag, B.CreateShl(Q, Sh));
      // Half of the dropped unit; 0 when nothing is dropped, so that
      // rem > half never holds then.
      Value *Half = B.CreateSelect(B.CreateICmpEQ(Sh, C(0)), C(0),
                                   B.CreateShl(C(1), B.CreateSub(Sh, C(1))));
      Value *Up = B.CreateOr(
          B.CreateICmpUGT(Rem, Half),
          B.CreateAnd(B.CreateICmpEQ(Rem, Half),
                      B.CreateAnd(B.CreateICmpNE(Sh, C(0)),
                                  B.CreateICmpNE(B.CreateAnd(Q, C(1)), C(0)))));
      Q = B.CreateAdd(Q, B.CreateZExt(Up, XT));
      // q <= 2^8 converts exactly; scale by 2^sh through the exponent.
      Value *QF = B.CreateUIToFP(B.CreateTrunc(Q, I32T), F32T);
      Value *Scale =
          B.CreateBitCast(B.CreateShl(B.CreateAdd(B.CreateTrunc(Sh, I32T),
                                                  ConstantInt::get(I32T, 127)),
                                      23),
                          F32T);
      Value *ToFloat = B.CreateFMul(QF, Scale, "to_f32");
      // bf16 = upper 16 bits of f32 (exact: 8 significant bits), with
      // the sign set in the bits (an fneg here would reach Metal as is:
      // AIRLowerFNeg has run).
      Value *AsInt = B.CreateBitCast(ToFloat, I32T, "f32_bits");
      if (Signed)
        AsInt = B.CreateOr(
            AsInt, B.CreateSelect(Neg, ConstantInt::get(I32T, 0x80000000u),
                                  Constant::getNullValue(I32T)));
      Value *Shifted = B.CreateLShr(AsInt, 16, "bf16_bits");
      Value *Narrow = B.CreateTrunc(Shifted, I16T, "bf16_i16");
      Value *Trunc = B.CreateBitCast(Narrow, I->getType(), I->getName());
      I->replaceAllUsesWith(Trunc);
      I->eraseFromParent();
      Changed = true;
    }

  // Phase 2: widen sitofp/uitofp i8/i16 -> float via i32.
  for (Function &F : M)
    for (Instruction &Inst : make_early_inc_range(instructions(F))) {
      Instruction *I = &Inst;
      bool IsSigned = isa<SIToFPInst>(I);
      if (!IsSigned && !isa<UIToFPInst>(I))
        continue;
      if (I->getType() != F32)
        continue;
      Type *SrcTy = I->getOperand(0)->getType();
      unsigned Bits = SrcTy->getIntegerBitWidth();
      if (Bits >= 32)
        continue;

      IRBuilder<> B(I);
      Value *Wide = IsSigned ? B.CreateSExt(I->getOperand(0), I32, "sext_i32")
                             : B.CreateZExt(I->getOperand(0), I32, "zext_i32");
      Value *FP = IsSigned ? B.CreateSIToFP(Wide, F32, I->getName())
                           : B.CreateUIToFP(Wide, F32, I->getName());
      I->replaceAllUsesWith(FP);
      I->eraseFromParent();
      Changed = true;
    }

  // Phase 3: fold sext/zext(trunc i32 to iN) to i32 into bit ops.
  SmallVector<Instruction *, 16> DeadInsts;
  for (Function &F : M)
    for (Instruction &Ext : instructions(F)) {
      if (!isa<SExtInst, ZExtInst>(Ext) || Ext.getType() != I32)
        continue;
      auto *Trn = dyn_cast<TruncInst>(Ext.getOperand(0));
      if (!Trn || Trn->getOperand(0)->getType() != I32)
        continue;

      unsigned NarrowBits = Trn->getType()->getIntegerBitWidth();
      unsigned ShiftAmt = 32 - NarrowBits;
      IRBuilder<> B(&Ext);
      Value *Src = Trn->getOperand(0);
      Value *Result;
      if (isa<SExtInst>(Ext)) {
        Value *Shl = B.CreateShl(Src, ShiftAmt, "sext_shl");
        Result = B.CreateAShr(Shl, ShiftAmt, Ext.getName());
      } else {
        uint32_t Mask = (1u << NarrowBits) - 1;
        Result = B.CreateAnd(Src, Mask, Ext.getName());
      }
      Ext.replaceAllUsesWith(Result);
      DeadInsts.push_back(&Ext);
      Changed = true;
    }
  for (Instruction *I : DeadInsts)
    I->eraseFromParent();

  // Phase 4: erase dead sub-32-bit trunc instructions (iteratively).
  bool Progress = true;
  while (Progress) {
    Progress = false;
    for (Function &F : M)
      for (Instruction &I : make_early_inc_range(instructions(F)))
        if (isa<TruncInst>(I) && I.getType()->isIntegerTy() &&
            I.getType()->getIntegerBitWidth() < 32 && I.use_empty()) {
          I.eraseFromParent();
          Progress = true;
        }
  }

  // Phase 5: remove dead air.convert declarations.
  for (Function &Fn : make_early_inc_range(M)) {
    if (Fn.isDeclaration() && Fn.use_empty() &&
        Fn.getName().starts_with(kAIRConvertPrefix))
      Fn.eraseFromParent();
  }

  return Changed;
}

static bool runOnModule(Module &M) {
  bool Changed = bfloat16CastDecompose(M);
  Changed |= strictSubnormals(M);
  return Changed;
}

AIR_DEFINE_MODULE_PASS(AIRBFloat16CastDecompose, ::runOnModule, DEBUG_TYPE,
                       "AIR BFloat16 Cast Decompose")
