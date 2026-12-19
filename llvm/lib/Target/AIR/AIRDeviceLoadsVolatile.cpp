//===- AIRDeviceLoadsVolatile.cpp - Mark loop device loads volatile -----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "AIRDeviceLoadsVolatile.h"
#include "AIR.h"
#include "AIRAddressSpaces.h"
#include "AIRIRUtils.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"

using namespace llvm;

#define DEBUG_TYPE "air-device-loads-volatile"

// Collect the pointer operand of every cmpxchg-named call in F.
static void collectCASPtrs(Function &F,
                           SmallPtrSetImpl<const Value *> &CasPtrs) {
  for (Instruction &I : instructions(F))
    if (auto *CI = dyn_cast<CallInst>(&I))
      if (const Function *Callee = CI->getCalledFunction())
        if (Callee->getName().contains("cmpxchg") && CI->arg_size() >= 1)
          CasPtrs.insert(CI->getArgOperand(0));
}

// True if Ptr transparently derives from any value in CasPtrs via
// GEP / bitcast / addrspacecast / ptrtoint+inttoptr / select / phi.
static bool reachesCASPtr(const Value *V,
                          const SmallPtrSetImpl<const Value *> &CasPtrs,
                          SmallPtrSetImpl<const Value *> &Seen) {
  if (!Seen.insert(V).second)
    return false;
  if (CasPtrs.count(V))
    return true;
  if (const Value *Source = metal::pointerSource(V))
    return reachesCASPtr(Source, CasPtrs, Seen);
  auto Reaches = [&](const Value *In) {
    return reachesCASPtr(In, CasPtrs, Seen);
  };
  if (auto *Sel = dyn_cast<SelectInst>(V))
    return Reaches(Sel->getTrueValue()) || Reaches(Sel->getFalseValue());
  if (auto *PN = dyn_cast<PHINode>(V))
    return any_of(PN->incoming_values(), Reaches);
  return false;
}

static bool derivesFromKernelArg(const Value *V) {
  while (const Value *Source =
             metal::pointerSource(V, /*ThroughIntegers=*/false))
    V = Source;
  return isa<Argument>(V);
}

static std::string coherentTypeSuffix(Type *Ty) {
  auto scalarSuffix = [](Type *T) -> std::string {
    if (T->isFloatTy())
      return "f32";
    if (T->isHalfTy())
      return "f16";
    if (auto *IT = dyn_cast<IntegerType>(T)) {
      unsigned BW = IT->getBitWidth();
      if (BW == 8 || BW == 16 || BW == 32 || BW == 64)
        return "i" + std::to_string(BW);
    }
    return std::string();
  };
  if (auto *VT = dyn_cast<FixedVectorType>(Ty)) {
    std::string Elem = scalarSuffix(VT->getElementType());
    if (Elem.empty())
      return std::string();
    return "v" + std::to_string(VT->getNumElements()) + Elem;
  }
  return scalarSuffix(Ty);
}

// Makes device load or store I an air.{load,store}.device_coherent call, or
// volatile where there is none for its type.
static void makeCoherent(Instruction *I) {
  Module *M = I->getModule();
  LLVMContext &Ctx = M->getContext();
  Type *Ty = getLoadStoreType(I);
  auto *LI = dyn_cast<LoadInst>(I);
  auto *SI = dyn_cast<StoreInst>(I);
  std::string Suf = coherentTypeSuffix(Ty);
  if (Suf.empty()) {
    if (LI)
      LI->setVolatile(true);
    else
      SI->setVolatile(true);
    return;
  }
  PointerType *PtrTy = PointerType::get(Ctx, metal::AS::Device);
  std::string Name = (Twine("air.") + (LI ? "load" : "store") +
                      ".device_coherent." + Suf + ".p1" + Suf)
                         .str();
  IRBuilder<> B(I);
  if (LI) {
    FunctionCallee FC = M->getOrInsertFunction(Name, Ty, PtrTy);
    LI->replaceAllUsesWith(B.CreateCall(FC, {LI->getPointerOperand()}));
  } else {
    FunctionCallee FC =
        M->getOrInsertFunction(Name, Type::getVoidTy(Ctx), Ty, PtrTy);
    B.CreateCall(FC, {SI->getValueOperand(), SI->getPointerOperand()});
  }
  I->eraseFromParent();
}

static bool deviceLoadsVolatile(Module &M) {
  bool Changed = false;

  for (Function &F : M) {
    if (F.isDeclaration())
      continue;

    // CAS atomics: lock-word accesses (pointer derives from a cmpxchg arg) only
    // need volatile. For a true scalar spinlock (a CAS whose pointer is a bare
    // kernel argument), the lock-guarded foreign buffer also needs to bypass the
    // per-threadgroup cache: rewrite those argument-derived accesses to the
    // device_coherent load/store intrinsics (volatile alone does not flush the
    // AGX cache, so cross-threadgroup fences lose the critical section). A
    // per-element CAS / RMW CAS-loop is not a spinlock and is left untouched.
    SmallPtrSet<const Value *, 4> CasPtrs;
    collectCASPtrs(F, CasPtrs);
    if (!CasPtrs.empty()) {
      bool HasScalarLock =
          any_of(CasPtrs, [](const Value *P) { return isa<Argument>(P); });

      SmallVector<Instruction *, 16> ToCoherent;
      for (Instruction &I : instructions(F)) {
        Value *Ptr = getLoadStorePointerOperand(&I);
        if (!Ptr ||
            Ptr->getType()->getPointerAddressSpace() != metal::AS::Device)
          continue;
        SmallPtrSet<const Value *, 16> Seen;
        if (reachesCASPtr(Ptr, CasPtrs, Seen)) {
          if (auto *LI = dyn_cast<LoadInst>(&I))
            LI->setVolatile(true);
          else
            cast<StoreInst>(&I)->setVolatile(true);
          Changed = true;
        } else if (HasScalarLock && derivesFromKernelArg(Ptr)) {
          ToCoherent.push_back(&I);
        }
      }
      for (Instruction *I : ToCoherent)
        makeCoherent(I);
      Changed |= !ToCoherent.empty();
      continue;
    }

    DominatorTree DT(F);
    LoopInfo LI(DT);

    // A device load in a loop that stores to the very pointer it reads.
    for (Loop *L : LI.getLoopsInPreorder()) {
      SmallPtrSet<Value *, 8> StoredPtrs;
      for (BasicBlock *BB : L->blocks())
        for (Instruction &I : *BB)
          if (auto *SI = dyn_cast<StoreInst>(&I);
              SI && SI->getPointerAddressSpace() == metal::AS::Device)
            StoredPtrs.insert(SI->getPointerOperand());
      if (StoredPtrs.empty())
        continue;

      for (BasicBlock *BB : L->blocks()) {
        for (Instruction &I : *BB) {
          auto *LdI = dyn_cast<LoadInst>(&I);
          if (LdI && !LdI->isVolatile() &&
              StoredPtrs.count(LdI->getPointerOperand())) {
            LdI->setVolatile(true);
            Changed = true;
          }
        }
      }
    }
  }

  return Changed;
}

AIR_DEFINE_MODULE_PASS(AIRDeviceLoadsVolatile, deviceLoadsVolatile, DEBUG_TYPE,
                       "AIR Device Loads Volatile")
