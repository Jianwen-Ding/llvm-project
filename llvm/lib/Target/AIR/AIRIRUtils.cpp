//===- AIRIRUtils.cpp - IR helpers shared by the AIR passes ---------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "AIRIRUtils.h"
#include "llvm/IR/AIR.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Operator.h"

using namespace llvm;

SmallVector<CallInst *, 8> metal::directCalls(Function &F) {
  SmallVector<CallInst *, 8> Calls;
  for (User *U : F.users())
    if (auto *CI = dyn_cast<CallInst>(U))
      if (CI->getCalledFunction() == &F)
        Calls.push_back(CI);
  return Calls;
}

const Value *metal::pointerSource(const Value *V, bool ThroughIntegers) {
  if (isa<GEPOperator, BitCastOperator, AddrSpaceCastOperator>(V))
    return cast<Operator>(V)->getOperand(0);
  if (auto *I2P = dyn_cast<IntToPtrInst>(V); I2P && ThroughIntegers)
    if (auto *P2I = dyn_cast<PtrToIntInst>(I2P->getOperand(0)))
      return P2I->getPointerOperand();
  return nullptr;
}

void metal::insertPointerBitCast(Instruction &I, unsigned OpNo) {
  Value *Ptr = I.getOperand(OpNo);
  I.setOperand(OpNo, CastInst::Create(Instruction::BitCast, Ptr, Ptr->getType(),
                                      "", I.getIterator()));
}

bool metal::wantsIEEEFP32(const Module &M) {
  auto *Flag =
      mdconst::extract_or_null<ConstantInt>(M.getModuleFlag("air.ieee-fp32"));
  return Flag && !Flag->isZero();
}

void metal::replaceAndTakeName(Instruction *I, Value *V) {
  V->takeName(I);
  I->replaceAllUsesWith(V);
  I->eraseFromParent();
}

void metal::describeKernelBuffer(Module &M, const Function &Kernel,
                                 unsigned ArgNo, unsigned LocationIndex,
                                 unsigned AddressSpace, unsigned TypeSize,
                                 unsigned TypeAlign, StringRef TypeName,
                                 StringRef ArgName) {
  NamedMDNode *Kernels = M.getNamedMetadata(air::KernelMD);
  if (!Kernels)
    return;
  LLVMContext &Ctx = M.getContext();
  auto C32 = [&](unsigned V) {
    return ConstantAsMetadata::get(
        ConstantInt::get(Type::getInt32Ty(Ctx), V));
  };
  auto Str = [&](StringRef S) { return MDString::get(Ctx, S); };
  MDNode *Arg = MDNode::get(
      Ctx, {C32(ArgNo), Str(air::Buffer), Str(air::LocationIndex),
            C32(LocationIndex), C32(1), Str(air::ReadWrite),
            Str(air::AddressSpace), C32(AddressSpace), Str(air::ArgTypeSize),
            C32(TypeSize), Str(air::ArgTypeAlignSize), C32(TypeAlign),
            Str(air::ArgTypeName), Str(TypeName), Str(air::ArgName),
            Str(ArgName)});
  for (MDNode *K : Kernels->operands()) {
    auto *F = K->getNumOperands() == 3
                  ? mdconst::dyn_extract_or_null<Function>(K->getOperand(0))
                  : nullptr;
    auto *Args = F == &Kernel ? dyn_cast<MDNode>(K->getOperand(2)) : nullptr;
    if (!Args)
      continue;
    SmallVector<Metadata *, 8> Ops(Args->operands());
    Ops.push_back(Arg);
    K->replaceOperandWith(2, MDNode::get(Ctx, Ops));
  }
}
