//===-- AGXCodeGenPrepare.cpp - AGX IR preparation ------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// IR transformations that AGX code generation relies on:
//
//  * AGXAlwaysInline normally marks every non-kernel function always_inline
//    (and internal, so it disappears once inlined). The opt-in call path keeps
//    eligible functions out of this expansion and removes unused functions.
//    The functions it keeps that use the global data buffer get its address
//    as a parameter (AGXGlobalDataArgs, after inlining): only a kernel has it,
//    in a uniform register.
//  * AGXCodeGenPrepare expands what the hardware has no instruction or
//    library for: integer division, and memory intrinsics that are not
//    small enough to be expanded by instruction selection. There is no
//    floating point environment, so constrained floating point intrinsics
//    become their ordinary operations. It also unifies the function exits,
//    which the control flow structurizer expects.
//  * On subtargets where simd_shuffle merges the low index bits of each quad
//    (quad-shuffle-index-merge), shuffles with divergent indices are
//    expanded into four shuffles whose low index bits are uniform, like
//    Mesa's agx_nir_lower_subgroups.
//  * The hardware flushes 32-bit denormals but keeps 16-bit ones. Functions
//    whose denormal mode for half asks for flushing get explicit flushes of
//    the operands and results of their half operations.
//  * There is no double precision hardware: the double precision arithmetic
//    that AGXSoftF64 does not implement is diagnosed as unsupported.
//  * Tangent, the inverse and the hyperbolic functions are built from the
//    functions the hardware has (AGXMathExpansion.cpp).
//  * A threadgroup of at most 4 SIMD-groups is one aligned block, whose
//    barrier is cheaper: on subtargets with block-barrier its threadgroup
//    barriers become block barriers.
//
// The transforms of AGXCodeGenPrepare are defined by theme in
// AGXCodeGenPrepare*.cpp (declared in AGXCodeGenPrepare.h); this file has the
// passes and the order in which AGXCodeGenPrepare runs them.
//
//===----------------------------------------------------------------------===//

#include "AGXCodeGenPrepare.h"
#include "AGX.h"
#include "AGXMachineFunctionInfo.h"
#include "AGXSubtarget.h"
#include "llvm/ADT/GenericUniformityImpl.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Transforms/Utils/LoopUtils.h"
#include "llvm/Transforms/Utils/ScalarEvolutionExpander.h"
#include "llvm/Analysis/ScalarEvolutionExpressions.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Analysis/InstructionSimplify.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/TargetTransformInfo.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/CodeGen/TargetPassConfig.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DiagnosticInfo.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/IntrinsicsAGX.h"
#include "llvm/IR/MDBuilder.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/IR/ReplaceConstant.h"
#include "llvm/IR/ValueHandle.h"
#include "llvm/InitializePasses.h"
#include "llvm/Pass.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/ValueMapper.h"
#include "llvm/Transforms/Utils/CallPromotionUtils.h"
#include "llvm/Transforms/Utils/Local.h"
#include "llvm/Transforms/Utils/MoveFunctionBody.h"
#include <cmath>
#include <set>
#include <tuple>

using namespace llvm;
using namespace llvm::AGXCGP;

#define DEBUG_TYPE "agx-codegenprepare"

//===----------------------------------------------------------------------===//
// AGXAlwaysInline
//===----------------------------------------------------------------------===//

namespace {

class AGXAlwaysInline : public ModulePass {
public:
  static char ID;
  AGXAlwaysInline() : ModulePass(ID) {}

  StringRef getPassName() const override { return "AGX Always Inline"; }
  bool runOnModule(Module &M) override;
  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.setPreservesAll();
  }
};

} // namespace

AGX_DEFINE_PASS(AGXAlwaysInline, "agx-always-inline", "AGX Always Inline",
                ModulePass, createAGXAlwaysInlinePass)

static bool allocateExperimentalCallType(Type *Ty, unsigned &Slots) {
  if (Ty->isVoidTy())
    return true;
  if (auto *Array = dyn_cast<ArrayType>(Ty)) {
    for (uint64_t I = 0; I < Array->getNumElements(); ++I)
      if (!allocateExperimentalCallType(Array->getElementType(), Slots))
        return false;
    return true;
  }
  if (Ty->isPointerTy() || Ty->isIntegerTy(64)) {
    Slots = alignTo(Slots, 2) + 2;
  } else if (Ty->isIntegerTy(16) || Ty->isIntegerTy(32) ||
             Ty->isHalfTy() || Ty->isFloatTy()) {
    ++Slots;
  } else {
    return false;
  }
  return Slots <= 28;
}

static bool canKeepExperimentalCall(const Function &F) {
  if (F.isDeclaration() || F.hasFnAttribute(Attribute::AlwaysInline) ||
      F.isVarArg() || F.hasStructRetAttr())
    return false;
  // (two slots kept for the global data buffer's address, which
  // AGXGlobalDataArgs may add)
  unsigned ArgSlots = 2;
  for (const Argument &Arg : F.args())
    if (!allocateExperimentalCallType(Arg.getType(), ArgSlots))
      return false;
  unsigned ResultSlots = 0;
  if (!allocateExperimentalCallType(F.getReturnType(), ResultSlots))
    return false;
  unsigned Returns = 0;
  for (const BasicBlock &BB : F)
    for (const Instruction &I : BB) {
      if (isa<CallBrInst>(I))
        return false;
      if (const auto *AI = dyn_cast<AllocaInst>(&I))
        if (!AI->isStaticAlloca())
          return false;
      if (isa<ReturnInst>(I))
        ++Returns;
      if (const auto *CB = dyn_cast<CallBase>(&I)) {
        const Function *Callee = CB->getCalledFunction();
        if (!Callee ||
            (Callee->isIntrinsic() &&
             (Callee->getIntrinsicID() == Intrinsic::agx_texture_sample ||
              Callee->getIntrinsicID() == Intrinsic::agx_threadgroups_per_grid_x ||
              Callee->getIntrinsicID() == Intrinsic::agx_threadgroups_per_grid_y ||
              Callee->getIntrinsicID() == Intrinsic::agx_threadgroups_per_grid_z)))
          return false;
      }
    }
  return Returns == 1;
}

/// The default backend inlines all calls. An indirect call becomes a test of
/// the callee against each address-taken function of its type, with a direct
/// call (inlined later) for each, and a trap if none
/// matches. The addresses of these functions, as values, become their
/// numbers (1, 2, ...), so that they can be stored, compared and passed.
static bool lowerIndirectCalls(Module &M) {
  SmallVector<CallBase *, 8> Indirect;
  for (Function &F : M)
    for (Instruction &I : instructions(F))
      if (auto *CB = dyn_cast<CallBase>(&I); CB && CB->isIndirectCall() &&
                                             !CB->isInlineAsm())
        Indirect.push_back(CB);
  SmallVector<Function *, 8> Taken;
  for (Function &F : M)
    if (!F.isIntrinsic() && F.getCallingConv() != CallingConv::AGX_KERNEL &&
        F.hasAddressTaken(nullptr, /*IgnoreCallbackUses=*/false,
                          /*IgnoreAssumeLikeCalls=*/true,
                          /*IngoreLLVMUsed=*/true))
      Taken.push_back(&F);
  if (Indirect.empty() && Taken.empty())
    return false;
  for (CallBase *CB : Indirect) {
    CallBase *Rest = CB;
    for (Function *F : Taken) {
      if (F->getFunctionType() != CB->getFunctionType())
        continue;
      // The direct call is in the then block; the indirect one stays in the
      // else block.
      promoteCallWithIfThenElse(*Rest, F);
    }
    // No address-taken function of this type matches.
    IRBuilder<> B(Rest);
    B.CreateIntrinsic(Intrinsic::trap, {});
    if (!Rest->getType()->isVoidTy())
      Rest->replaceAllUsesWith(PoisonValue::get(Rest->getType()));
    Rest->eraseFromParent();
  }
  for (auto [N, F] : enumerate(Taken)) {
    Constant *Id = ConstantExpr::getIntToPtr(
        ConstantInt::get(Type::getInt64Ty(M.getContext()), N + 1), F->getType());
    F->replaceUsesWithIf(Id, [](Use &U) {
      auto *CB = dyn_cast<CallBase>(U.getUser());
      return !CB || !CB->isCallee(&U);
    });
  }
  return true;
}

// Single-call inlining on the experimental call path: a function that would
// stay a real call although it has only one call site saves the call, the
// callee-saved spills and restores around it, and the argument / result moves
// when it is inlined into its caller instead, without duplicating any code.
static cl::opt<unsigned> AGXInlineSingleCallMaxInstrs(
    "agx-inline-single-call-max-instrs", cl::Hidden, cl::init(8000),
    cl::desc("On the experimental call path, inline a function with a single "
             "call site (from a kernel or another called function) of at most "
             "this many IR instructions (0: never)"));
static cl::opt<unsigned> AGXInlineSingleCallMaxMerged(
    "agx-inline-single-call-max-merged", cl::Hidden, cl::init(0),
    cl::desc("Upper bound on the IR instructions of a function after single "
             "call inlining into it (0: no bound)"));
static cl::opt<unsigned> AGXInlineSingleCallMaxDepth(
    "agx-inline-single-call-max-depth", cl::Hidden, cl::init(0),
    cl::desc("Upper bound on the levels of single-call functions inlined into "
             "one function (0: no bound)"));
static cl::opt<bool> AGXInlineSingleCallReport(
    "agx-inline-single-call-report", cl::Hidden, cl::init(false),
    cl::desc("Print each single-call inlining decision to stderr"));

/// The functions among \p Kept to inline into their single caller instead of
/// keeping their call (smallest first, as long as the function they end up
/// in stays within the bounds).
static SmallPtrSet<Function *, 16>
selectSingleCallInlines(const SmallPtrSetImpl<Function *> &Kept) {
  SmallPtrSet<Function *, 16> Inline;
  if (AGXInlineSingleCallMaxInstrs == 0)
    return Inline;
  DenseMap<Function *, Function *> CallerOf;
  SmallVector<Function *, 16> Candidates;
  for (Function *F : Kept) {
    if (!F->hasOneUse() || F->hasAddressTaken())
      continue;
    auto *CB = dyn_cast<CallBase>(F->user_back());
    if (!CB || CB->getCalledFunction() != F)
      continue;
    Function *Caller = CB->getFunction();
    // (a caller that is inlined itself would copy the call site)
    if (Caller == F || (Caller->getCallingConv() != CallingConv::AGX_KERNEL &&
                        !Kept.contains(Caller)))
      continue;
    if (F->getInstructionCount() > AGXInlineSingleCallMaxInstrs)
      continue;
    CallerOf[F] = Caller;
    Candidates.push_back(F);
  }
  llvm::stable_sort(Candidates, [](Function *A, Function *B) {
    return A->getInstructionCount() < B->getInstructionCount();
  });
  // Instructions and inlined levels of each function after the decisions
  // so far.
  DenseMap<Function *, unsigned> Size, Levels;
  auto SizeOf = [&](Function *F) {
    auto [It, New] = Size.try_emplace(F, 0);
    if (New)
      It->second = F->getInstructionCount();
    return It->second;
  };
  auto Home = [&](Function *F) {
    while (Inline.contains(F))
      F = CallerOf[F];
    return F;
  };
  for (Function *F : Candidates) {
    Function *Into = Home(CallerOf[F]);
    unsigned Merged = SizeOf(Into) + SizeOf(F);
    unsigned Depth = std::max(Levels.lookup(Into), Levels.lookup(F) + 1);
    bool Ok = (AGXInlineSingleCallMaxMerged == 0 ||
               Merged <= AGXInlineSingleCallMaxMerged) &&
              (AGXInlineSingleCallMaxDepth == 0 ||
               Depth <= AGXInlineSingleCallMaxDepth);
    if (AGXInlineSingleCallReport)
      errs() << "inline single call: " << F->getName() << " ("
             << SizeOf(F) << ") into " << Into->getName() << " (" << Merged
             << ", depth " << Depth << ")" << (Ok ? "" : " skipped") << "\n";
    if (!Ok)
      continue;
    Inline.insert(F);
    Size[Into] = Merged;
    Levels[Into] = Depth;
  }
  return Inline;
}

bool AGXAlwaysInline::runOnModule(Module &M) {
  bool Changed = lowerIndirectCalls(M);
  Changed |= lowerAGXRecursion(M);
  // Modules without any agx_kernel function (for example tests of single
  // functions) compile every external function as an entry point.
  bool HasKernels = any_of(M, [](const Function &F) {
    return F.getCallingConv() == CallingConv::AGX_KERNEL;
  });

  // Compute a conservative static frame depth before inlining wrappers.
  // A shared callee uses its deepest path, leaving every active ancestor's
  // scratch and saved return address in a different region/register.
  DenseMap<const Function *, unsigned> Depth;
  bool CallsWithinLimit = true;
  if (agxExperimentalLeafCallsEnabled()) {
    for (Function &F : M)
      if (!F.isDeclaration() &&
          (F.getCallingConv() == CallingConv::AGX_KERNEL ||
           (!HasKernels && !F.hasLocalLinkage())))
        Depth[&F] = 0;
    for (unsigned Iter = 0; Iter != 8; ++Iter) {
      bool Updated = false;
      for (Function &F : M) {
        auto It = Depth.find(&F);
        if (It == Depth.end())
          continue;
        // (by value: inserting a callee below may move the map's entries)
        unsigned Next = It->second + 1;
        for (const Instruction &I : instructions(F)) {
          const auto *CB = dyn_cast<CallBase>(&I);
          const Function *Callee = CB ? CB->getCalledFunction() : nullptr;
          if (!Callee || Callee->isDeclaration() || Callee->isIntrinsic())
            continue;
          if (Next > Depth.lookup(Callee)) {
            Depth[Callee] = Next;
            Updated = true;
          }
        }
      }
      if (!Updated)
        break;
    }
    unsigned MaxDepth = 0;
    for (auto [F, D] : Depth)
      MaxDepth = std::max(MaxDepth, D);
    CallsWithinLimit = MaxDepth <= 7;
    if (CallsWithinLimit) {
      for (Function &F : M)
        if (auto It = Depth.find(&F); It != Depth.end()) {
          F.addFnAttr("agx-call-depth", Twine(It->second).str());
          Changed = true;
        }
      for (Function &F : M)
        if (F.getCallingConv() == CallingConv::AGX_KERNEL) {
          F.addFnAttr("agx-max-call-depth", Twine(MaxDepth).str());
          Changed = true;
        }
    }
  }

  SmallPtrSet<Function *, 16> SingleCallInlines;
  if (agxExperimentalLeafCallsEnabled() && CallsWithinLimit) {
    SmallPtrSet<Function *, 16> Kept;
    for (Function &F : M)
      if (!F.isDeclaration() && F.getCallingConv() != CallingConv::AGX_KERNEL &&
          (HasKernels || F.hasLocalLinkage()) && !F.use_empty() &&
          !F.hasFnAttribute(Attribute::NoInline) && canKeepExperimentalCall(F))
        Kept.insert(&F);
    SingleCallInlines = selectSingleCallInlines(Kept);
  }

  SmallVector<Function *, 8> Dead;
  for (Function &F : M) {
    if (F.isDeclaration() || F.getCallingConv() == CallingConv::AGX_KERNEL)
      continue;
    if (!HasKernels && !F.hasLocalLinkage())
      continue;
    // With kernels in the module, other functions are only reachable from
    // them: internalize them so that they disappear once inlined, and drop
    // the unused ones (for example from linked device libraries).
    if (HasKernels && !F.hasLocalLinkage()) {
      F.setLinkage(GlobalValue::InternalLinkage);
      F.setVisibility(GlobalValue::DefaultVisibility);
      Changed = true;
    }
    if (F.use_empty()) {
      Dead.push_back(&F);
      continue;
    }
    if (F.hasFnAttribute(Attribute::NoInline))
      continue;
    if (agxExperimentalLeafCallsEnabled() && CallsWithinLimit &&
        !SingleCallInlines.contains(&F) && canKeepExperimentalCall(F)) {
      F.addFnAttr(Attribute::NoInline);
      Changed = true;
      continue;
    }
    F.addFnAttr(Attribute::AlwaysInline);
    Changed = true;
  }
  for (Function *F : Dead)
    F->eraseFromParent();
  Changed |= !Dead.empty();
  // A module with real calls: its functions form call trees, which declare registers for the whole tree
  // (AGXSubtarget's -agx-call-tree-max-gprs)
  if (agxExperimentalLeafCallsEnabled() && CallsWithinLimit &&
      any_of(M, [](const Function &F) {
        return !F.isDeclaration() && F.getCallingConv() != CallingConv::AGX_KERNEL &&
               F.hasFnAttribute(Attribute::NoInline) && !F.use_empty();
      }))
    for (Function &F : M)
      if (!F.isDeclaration() && F.hasFnAttribute("agx-call-depth")) {
        F.addFnAttr("agx-call-tree");
        Changed = true;
      }
  // Called functions after every kernel: a kernel's program runs from its
  // symbol to the end of .text, which must hold what it calls (a module from
  // AIR lists its functions before its kernels).
  if (agxExperimentalLeafCallsEnabled() && HasKernels) {
    // (in increasing call depth: -agx-measured-call-frames places each
    // depth's frames after the shallower ones', recorded as they compile)
    SmallVector<Function *, 16> Called;
    for (Function &F : M)
      if (!F.isDeclaration() && F.getCallingConv() != CallingConv::AGX_KERNEL)
        Called.push_back(&F);
    auto DepthOf = [](const Function *F) {
      unsigned D = 0;
      if (Attribute A = F->getFnAttribute("agx-call-depth");
          A.isStringAttribute())
        (void)A.getValueAsString().getAsInteger(10, D);
      return D;
    };
    llvm::stable_sort(Called, [&](const Function *A, const Function *B) {
      return DepthOf(A) < DepthOf(B);
    });
    for (Function *F : Called) {
      F->removeFromParent();
      M.getFunctionList().push_back(F);
    }
    Changed |= !Called.empty();
  }
  return Changed;
}

//===----------------------------------------------------------------------===//
// AGXGlobalDataArgs
//===----------------------------------------------------------------------===//

namespace {

/// After inlining, the functions that are still called (the experimental
/// call path) and use the global data buffer, and their callers up to the
/// kernels, get its address as a last i64 parameter: a kernel has it in a
/// uniform register (LowerFormalArguments), a called function has no access
/// to it. In those functions each global data variable becomes that address
/// plus its offset in computeGlobalDataLayout's layout, which instruction
/// selection uses for the kernels' own accesses (no global is added or removed
/// after this pass). A kernel passes the address of the layout's first
/// variable less its offset.
class AGXGlobalDataArgs : public ModulePass {
public:
  static char ID;
  AGXGlobalDataArgs() : ModulePass(ID) {}
  StringRef getPassName() const override { return "AGX Global Data Arguments"; }
  bool runOnModule(Module &M) override;
};

} // namespace

char AGXGlobalDataArgs::ID = 0;

ModulePass *llvm::createAGXGlobalDataArgsPass() {
  return new AGXGlobalDataArgs();
}

bool AGXGlobalDataArgs::runOnModule(Module &M) {
  auto IsKernel = [](const Function &F) {
    return F.getCallingConv() == CallingConv::AGX_KERNEL;
  };
  SetVector<Function *> Need;
  for (Function &F : M)
    if (!F.isDeclaration() && !IsKernel(F) && AGX::usesGlobalData(F))
      Need.insert(&F);
  for (unsigned I = 0; I < Need.size(); ++I)
    for (User *U : Need[I]->users())
      if (auto *CB = dyn_cast<CallBase>(U))
        if (Function *Caller = CB->getFunction(); !IsKernel(*Caller))
          Need.insert(Caller);
  if (Need.empty())
    return false;
  AGX::GlobalDataLayout Layout = AGX::computeGlobalDataLayout(M);
  if (Layout.empty())
    return false;
  LLVMContext &Ctx = M.getContext();
  Type *I64 = Type::getInt64Ty(Ctx);

  // Each function with the parameter added (its body moved over).
  DenseMap<Function *, Function *> New;
  for (Function *F : Need) {
    FunctionType *FT = F->getFunctionType();
    SmallVector<Type *, 8> Params(FT->params());
    Params.push_back(I64);
    // (in F's place: AGXAlwaysInline ordered the called functions)
    Function *NF = moveBodyToNewSignature(
        *F, FunctionType::get(FT->getReturnType(), Params, false));
    for (auto [Old, NewArg] : zip(F->args(), NF->args())) {
      NewArg.takeName(&Old);
      Old.replaceAllUsesWith(&NewArg);
    }
    NF->getArg(FT->getNumParams())->setName("agx.global.data");
    New[F] = NF;
  }

  // The global data variables' uses in those functions, as base + offset.
  SmallVector<Constant *, 16> Globals;
  for (auto &[GV, Offset] : Layout.Offsets)
    Globals.push_back(const_cast<GlobalVariable *>(GV));
  for (auto &[F, NF] : New) {
    convertUsersOfConstantsToInstructions(Globals, NF);
    Argument *Base = NF->getArg(NF->arg_size() - 1);
    for (Instruction &I : instructions(*NF))
      for (Use &U : I.operands()) {
        auto *GV = dyn_cast<GlobalVariable>(U.get());
        if (!GV)
          continue;
        std::optional<uint64_t> Offset = Layout.getOffset(GV);
        if (!Offset)
          continue;
        auto *Phi = dyn_cast<PHINode>(&I);
        IRBuilder<> B(Phi ? Phi->getIncomingBlock(U)->getTerminator() : &I);
        U.set(B.CreateIntToPtr(B.CreateAdd(Base, B.getInt64(*Offset)),
                               GV->getType()));
      }
  }

  // The calls, with the caller's address (a kernel's from the layout's
  // first variable).
  // (the calls are in the new functions, whose bodies they are now)
  SmallPtrSet<Function *, 16> Added;
  for (auto &[F, NF] : New)
    Added.insert(NF);
  DenseMap<Function *, Value *> KernelBase;
  auto BaseIn = [&](Function *Caller) -> Value * {
    if (Added.contains(Caller))
      return Caller->getArg(Caller->arg_size() - 1);
    Value *&V = KernelBase[Caller];
    if (!V) {
      auto &[GV, Offset] = Layout.Offsets.front();
      IRBuilder<> B(&*Caller->getEntryBlock().getFirstInsertionPt());
      V = B.CreateSub(
          B.CreatePtrToInt(const_cast<GlobalVariable *>(GV), I64),
          B.getInt64(Offset), "agx.global.data");
    }
    return V;
  };
  for (auto &[F, NF] : New) {
    for (User *U : make_early_inc_range(F->users())) {
      auto *CB = dyn_cast<CallInst>(U);
      if (!CB || CB->getCalledOperand() != F)
        report_fatal_error("AGX: a function using global data is used other "
                           "than called");
      SmallVector<Value *, 8> Args(CB->args());
      Args.push_back(BaseIn(CB->getFunction()));
      auto *NC = CallInst::Create(NF, Args, "", CB->getIterator());
      NC->setCallingConv(CB->getCallingConv());
      NC->setAttributes(CB->getAttributes());
      NC->setTailCallKind(CB->getTailCallKind());
      NC->setDebugLoc(CB->getDebugLoc());
      AGX::replaceAndErase(CB, NC);
    }
    F->eraseFromParent();
  }
  return true;
}

//===----------------------------------------------------------------------===//
// AGXCodeGenPrepare
//===----------------------------------------------------------------------===//

namespace {

class AGXCodeGenPrepare : public FunctionPass {
  /// The entry test of pow2DivisorVersions, where it copied the function.
  BasicBlock *Pow2Test = nullptr;

public:
  static char ID;
  AGXCodeGenPrepare() : FunctionPass(ID) {}

  StringRef getPassName() const override { return "AGX CodeGen Prepare"; }
  bool runOnFunction(Function &F) override;
  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.addRequired<TargetTransformInfoWrapperPass>();
    AU.addRequired<TargetPassConfig>();
  }
};

} // namespace

char AGXCodeGenPrepare::ID = 0;

INITIALIZE_PASS_BEGIN(AGXCodeGenPrepare, DEBUG_TYPE, "AGX CodeGen Prepare",
                      false, false)
INITIALIZE_PASS_DEPENDENCY(TargetTransformInfoWrapperPass)
INITIALIZE_PASS_DEPENDENCY(TargetPassConfig)
INITIALIZE_PASS_END(AGXCodeGenPrepare, DEBUG_TYPE, "AGX CodeGen Prepare",
                    false, false)

FunctionPass *llvm::createAGXCodeGenPreparePass() {
  return new AGXCodeGenPrepare();
}

/// Replace the returns, and unreachable terminators, by branches to a single
/// return block.
static bool agxUnifyExits(Function &F) {
  SmallVector<Instruction *, 4> Exits;
  for (BasicBlock &BB : F) {
    Instruction *T = BB.getTerminator();
    if (isa<ReturnInst, UnreachableInst>(T))
      Exits.push_back(T);
  }
  if (!F.getReturnType()->isVoidTy())
    return false;
  // A thread that reaches unreachable (after llvm.trap, as in __assertfail)
  // returns: an executed trap does nothing on G14C (ptx-re-blockers B21), and
  // the code after the block would otherwise run on.
  if (Exits.size() == 1) {
    if (!isa<UnreachableInst>(Exits.front()))
      return false;
    ReturnInst::Create(F.getContext(), nullptr, Exits.front()->getIterator());
    Exits.front()->eraseFromParent();
    return true;
  }
  if (Exits.empty())
    return false;

  BasicBlock *Ret = BasicBlock::Create(F.getContext(), "unified.return", &F);
  ReturnInst::Create(F.getContext(), Ret);
  for (Instruction *T : Exits) {
    UncondBrInst::Create(Ret, T->getIterator());
    T->eraseFromParent();
  }
  return true;
}

namespace {
/// unifyExits again after the pre-ISel SimplifyCFG, which ends a block that
/// calls llvm.trap (noreturn) with unreachable once more: the structurizer
/// then fails on those exits (PTX-formalization tc-*, fabric*, G14G).
class AGXUnifyExits : public FunctionPass {
public:
  static char ID;
  AGXUnifyExits() : FunctionPass(ID) {}
  StringRef getPassName() const override { return "AGX unify exits"; }
  bool runOnFunction(Function &F) override { return agxUnifyExits(F); }
};
} // namespace
char AGXUnifyExits::ID = 0;
FunctionPass *llvm::createAGXUnifyExitsPass() { return new AGXUnifyExits(); }

static cl::opt<unsigned> AGXMergeLoopExits(
    "agx-merge-loop-exits", cl::init(16), cl::Hidden,
    cl::desc("Largest latch of side-effect-free instructions a two-block loop "
             "exiting from both blocks runs in its header, one exit (0: off)"));

static cl::opt<bool> AGXMergeSameConditionIfs(
    "agx-merge-same-condition-ifs", cl::init(true), cl::Hidden,
    cl::desc("Merge an if on c whose join only holds phis and branches on c "
             "again with the next if (JumpThreading, off on divergent "
             "targets)"));

/// A: br c, T1, M; T1: ...; br M; M: phis; br c, T2, J; T2: ...; br J (the
/// same c, the same side): M's branch takes T2 exactly when A's took T1, so
/// T2's code runs at the end of T1 (with M's phis as T1's values) and A
/// branches to J; M's phis become phis of J. One if instead of two: one
/// push, skip and pop fewer, in the PTX front end's guarded loads
/// (v = c ? a[i] : x; w = c ? b[i] : y). JumpThreading would thread it but
/// does nothing on targets with branch divergence; the threads that run T2
/// are those that run T1 either way. T2 without convergent calls (whose
/// threads would be the same, but which are left in place).
static bool mergeSameConditionIfs(Function &F) {
  if (!AGXMergeSameConditionIfs)
    return false;
  bool Changed = false;
  for (bool Again = true; Again;) {
    Again = false;
    for (BasicBlock &MB : F) {
      BasicBlock *M = &MB;
      auto *Br2 = dyn_cast<CondBrInst>(M->getTerminator());
      if (!Br2 || M->getFirstNonPHIIt() != Br2->getIterator() ||
          pred_size(M) != 2)
        continue;
      Value *C = Br2->getCondition();
      BasicBlock *A = nullptr, *T1 = nullptr;
      unsigned K = 0;
      for (BasicBlock *P : predecessors(M)) {
        auto *Br1 = dyn_cast<CondBrInst>(P->getTerminator());
        if (!Br1 || Br1->getCondition() != C)
          continue;
        for (unsigned I = 0; I < 2; ++I)
          if (Br1->getSuccessor(1 - I) == M && Br1->getSuccessor(I) != M)
            A = P, T1 = Br1->getSuccessor(I), K = I;
      }
      // (T1 is not M: A's successor on that side is not)
      if (!A || !T1->getSinglePredecessor() ||
          T1->getSingleSuccessor() != M ||
          !isa<UncondBrInst>(T1->getTerminator()) || isa<PHINode>(T1->front()))
        continue;
      BasicBlock *T2 = Br2->getSuccessor(K), *J = Br2->getSuccessor(1 - K);
      if (T2 == J || T2 == M || J == M || T2 == T1 || J == A || J == T1 ||
          T2->getSinglePredecessor() != M || T2->getSingleSuccessor() != J ||
          !isa<UncondBrInst>(T2->getTerminator()) ||
          isa<PHINode>(T2->front()) || pred_size(J) != 2)
        continue;
      bool Bad = false;
      for (Instruction &I : *T2)
        if (auto *CB = dyn_cast<CallBase>(&I))
          Bad |= CB->isConvergent();
      SmallVector<PHINode *, 4> Phis;
      for (PHINode &P : M->phis()) {
        Phis.push_back(&P);
        for (Value *V : P.incoming_values())
          if (auto *I = dyn_cast<Instruction>(V))
            Bad |= I->getParent() == M;
      }
      if (Bad)
        continue;
      // J's phis: M's edge becomes A's, T2's becomes T1's (a phi of M as
      // its value from there).
      for (PHINode &Q : J->phis())
        for (unsigned I = 0, E = Q.getNumIncomingValues(); I != E; ++I) {
          BasicBlock *From = Q.getIncomingBlock(I) == M    ? A
                             : Q.getIncomingBlock(I) == T2 ? T1
                                                           : nullptr;
          if (!From)
            continue;
          // (set even when unchanged: it keeps the use lists' order)
          Value *V = Q.getIncomingValue(I);
          auto *P = dyn_cast<PHINode>(V);
          Q.setIncomingValue(
              I, P && P->getParent() == M ? P->getIncomingValueForBlock(From)
                                          : V);
          Q.setIncomingBlock(I, From);
        }
      // T2's code, with T1's values of M's phis, at the end of T1.
      for (PHINode *P : Phis)
        P->replaceUsesWithIf(P->getIncomingValueForBlock(T1), [&](Use &U) {
          return cast<Instruction>(U.getUser())->getParent() == T2;
        });
      T1->getTerminator()->eraseFromParent();
      T1->splice(T1->end(), T2);
      cast<UncondBrInst>(T1->getTerminator())->setSuccessor(0, J);
      cast<CondBrInst>(A->getTerminator())->setSuccessor(1 - K, J);
      for (PHINode *P : Phis) {
        if (!P->use_empty()) {
          PHINode *N = PHINode::Create(P->getType(), 2, P->getName(),
                                       J->begin());
          N->addIncoming(P->getIncomingValueForBlock(A), A);
          N->addIncoming(P->getIncomingValueForBlock(T1), T1);
          P->replaceAllUsesWith(N);
        }
        P->eraseFromParent();
      }
      Br2->eraseFromParent();
      M->eraseFromParent();
      T2->eraseFromParent();
      Changed = Again = true;
      break;
    }
  }
  return Changed;
}

static cl::opt<bool> AGXMergeLoopExitsSelect(
    "agx-merge-loop-exits-select", cl::init(true), cl::Hidden,
    cl::desc("agx-merge-loop-exits' e1 or a == b as (e1 ? b : a) == b"));

static cl::opt<bool> AGXBranchConditionSelects(
    "agx-branch-condition-selects", cl::init(true), cl::Hidden,
    cl::desc("A branch on c or (a p b), p true at equality, as "
             "(c ? b : a) p b, and on c and (a q b), q false there, as "
             "(c ? a : b) q b"));

/// A branch on c1 or c2 (c1 and c2), both compares used only there, c2 an
/// integer compare a p b: c1 selects b (a) where p holds at equality (does
/// not): (c1 ? b : a) p b is c1 or (a p b), (c1 ? a : b) p b is c1 and
/// (a p b). One select, whose compare is c1's, and the branch's compare,
/// not a select of each compare's i1 and their or (2D bounds checks,
/// x >= w || y >= h). Plain or / and only: their poison operands already
/// make the branch undefined, as the select's do (L15-E738).
static bool branchConditionSelects(Function &F, LoopInfo &LI) {
  if (!AGXBranchConditionSelects)
    return false;
  bool Changed = false;
  for (BasicBlock &BB : F) {
    // (not in a loop: find_first's exit on in and v <= t as a select lost
    // its threaded exits, +46%; mergeLoopExits' own form is E735's)
    if (LI.getLoopFor(&BB))
      continue;
    auto *Br = dyn_cast<CondBrInst>(BB.getTerminator());
    auto *BO = Br ? dyn_cast<BinaryOperator>(Br->getCondition()) : nullptr;
    if (!BO || !BO->hasOneUse() || BO->getParent() != &BB ||
        (BO->getOpcode() != Instruction::Or &&
         BO->getOpcode() != Instruction::And))
      continue;
    bool Or = BO->getOpcode() == Instruction::Or;
    auto Fits = [&](Value *V) {
      auto *C = dyn_cast<ICmpInst>(V);
      if (!C || !C->hasOneUse() || C->getParent() != &BB ||
          !C->getOperand(0)->getType()->isIntegerTy())
        return false;
      bool Reflexive = ICmpInst::isTrueWhenEqual(C->getPredicate());
      return Or == Reflexive;
    };
    Value *Op0 = BO->getOperand(0), *Op1 = BO->getOperand(1);
    Value *C1v, *C2v;
    if (Fits(Op1))
      C1v = Op0, C2v = Op1;
    else if (Fits(Op0))
      C1v = Op1, C2v = Op0;
    else
      continue;
    auto *C1 = dyn_cast<CmpInst>(C1v);
    if (!C1 || !C1->hasOneUse() || C1->getParent() != &BB)
      continue;
    auto *C2 = cast<ICmpInst>(C2v);
    Value *A = C2->getOperand(0), *Bv = C2->getOperand(1);
    CmpInst::Predicate P = C2->getPredicate();
    IRBuilder<> B(Br);
    // (b frozen: read twice, an undef b would be two values; alive2's
    // branch-condition-selects tests)
    if (!isGuaranteedNotToBeUndefOrPoison(Bv))
      Bv = B.CreateFreeze(Bv);
    Value *S = Or ? B.CreateSelect(C1, Bv, A) : B.CreateSelect(C1, A, Bv);
    Br->setCondition(B.CreateICmp(P, S, Bv));
    BO->eraseFromParent();
    C2->eraseFromParent();
    Changed = true;
  }
  return Changed;
}

static bool mergeLoopExits(Function &F) {
  if (!AGXMergeLoopExits)
    return false;
  DominatorTree DT(F);
  LoopInfo LI(DT);
  SmallVector<Loop *, 4> Loops;
  for (Loop *L : LI.getLoopsInPreorder())
    if (L->isInnermost() && L->getNumBlocks() == 2)
      Loops.push_back(L);
  bool Changed = false;
  for (Loop *L : Loops) {
    BasicBlock *H = L->getHeader(), *T = L->getLoopLatch();
    if (!T || T == H || T->getSinglePredecessor() != H)
      continue;
    auto *BH = dyn_cast<CondBrInst>(H->getTerminator());
    auto *BT = dyn_cast<CondBrInst>(T->getTerminator());
    if (!BH || !BT)
      continue;
    bool HToT = BH->getSuccessor(0) == T;
    BasicBlock *XH = BH->getSuccessor(HToT ? 1 : 0);
    bool TToH = BT->getSuccessor(0) == H;
    BasicBlock *XT = BT->getSuccessor(TToH ? 1 : 0);
    if (BH->getSuccessor(HToT ? 0 : 1) != T ||
        BT->getSuccessor(TToH ? 0 : 1) != H || L->contains(XH) ||
        L->contains(XT) || XH == XT)
      continue;
    unsigned N = 0;
    bool Ok = true;
    for (Instruction &I : *T) {
      if (I.isTerminator())
        continue;
      if (isa<PHINode>(I) || ++N > AGXMergeLoopExits ||
          !isSafeToSpeculativelyExecute(&I))
        Ok = false;
    }
    if (!Ok)
      continue;
    for (Instruction &I : make_early_inc_range(*T))
      if (!I.isTerminator())
        I.moveBefore(BH->getIterator());
    IRBuilder<> B(BH);
    Value *E1 = BH->getCondition(), *E2 = BT->getCondition();
    if (HToT)
      E1 = B.CreateNot(E1);
    if (TToH)
      E2 = B.CreateNot(E2);
    BasicBlock *X = BasicBlock::Create(F.getContext(), H->getName() + ".exit",
                                       &F, XH);
    // e1 or a == b as (e1 ? b : a) == b, b loop-invariant: one select and
    // the branch's compare, not a select for each condition (mandelbrot's
    // escape test and iteration limit, L15-E735). X then branches on a copy
    // of e1's compare, so that the loop's select reads e1's compare itself.
    Value *Exit = nullptr;
    Instruction *E1Copy = nullptr;
    {
      using namespace PatternMatch;
      Value *A, *Bv;
      auto *C1 = dyn_cast<CmpInst>(E1);
      if (AGXMergeLoopExitsSelect && C1 && C1->hasOneUse() &&
          match(E2, m_SpecificICmp(ICmpInst::ICMP_EQ, m_Value(A),
                                   m_Value(Bv))) &&
          A->getType()->isIntegerTy(32) &&
          (L->isLoopInvariant(A) || L->isLoopInvariant(Bv))) {
        // (compared with the loop-invariant one: the counter then only
        // read by the select, before its increment)
        if (!L->isLoopInvariant(Bv))
          std::swap(A, Bv);
        // (b frozen: read twice; alive2's merged-exit-select test)
        if (!isGuaranteedNotToBeUndefOrPoison(Bv))
          Bv = B.CreateFreeze(Bv);
        Exit = B.CreateICmpEQ(B.CreateSelect(E1, Bv, A), Bv);
        E1Copy = C1->clone();
      }
    }
    if (!Exit)
      Exit = B.CreateOr(E1, E2);
    B.CreateCondBr(Exit, X, H);
    IRBuilder<> XB(X);
    if (E1Copy)
      E1 = XB.Insert(E1Copy);
    XB.CreateCondBr(E1, XH, XT);
    BH->eraseFromParent();
    for (PHINode &P : H->phis())
      P.replaceIncomingBlockWith(T, H);
    for (PHINode &P : XH->phis())
      P.replaceIncomingBlockWith(H, X);
    for (PHINode &P : XT->phis())
      P.replaceIncomingBlockWith(T, X);
    T->eraseFromParent();
    Changed = true;
  }
  return Changed;
}

static cl::opt<unsigned> AGXFoldConditionChains(
    "agx-fold-condition-chains", cl::init(2), cl::Hidden,
    cl::desc("merge a branch on a condition a few more instructions decide "
             "(an || or && of comparisons in their own blocks) into its "
             "predecessor's, with this many speculated instructions at most "
             "(0: off)"));

/// SimplifyCFG's foldBranchToCommonDest on every conditional branch: a
/// block that computes the second half of an || or && and branches to one
/// of its predecessor's successors joins the predecessor's branch (its
/// instructions speculated there). Every branch is execution mask
/// operations (an if, a pop, often a jump over the body), which cost more
/// than a few comparisons; the phis of the empty side that remains become
/// selects in the SimplifyCFG before structurization. (Only this fold:
/// SimplifyCFG's branch simplification would also make switches of
/// comparison chains, whose lowered trees the structurizer cannot always
/// handle.)
static bool foldConditionChains(Function &F, const TargetTransformInfo &TTI) {
  if (!AGXFoldConditionChains)
    return false;
  bool Changed = false;
  for (unsigned Round = 0; Round < 8; ++Round) {
    SmallVector<WeakTrackingVH, 16> Branches;
    for (BasicBlock &BB : F)
      if (auto *BI = dyn_cast<CondBrInst>(BB.getTerminator()))
        Branches.push_back(BI);
    bool Local = false;
    for (WeakTrackingVH &V : Branches)
      if (auto *BI = dyn_cast_or_null<CondBrInst>(V))
        Local |= foldBranchToCommonDest(BI, nullptr, nullptr, &TTI, nullptr,
                                        AGXFoldConditionChains);
    if (!Local)
      break;
    Changed = true;
  }
  if (Changed)
    removeUnreachableBlocks(F);
  return Changed;
}

static cl::opt<bool> AGXMergePhiOperations(
    "agx-merge-phi-operations", cl::init(true), cl::Hidden,
    cl::desc("A phi of the same binary operation of the same operands from "
             "each predecessor as that one operation in the phi's block"));

/// phi [x op y, A], [x op y, B] is x op y in the phi's block, with the
/// flags both had (each original goes where the phi was its only user): x
/// and y dominate every predecessor, so the join. InstCombine's phi folding, which llc does not run: the PTX
/// front end's x + 1 on both sides of a branch (jacobi2d), each then its own
/// register and a copy at the join (L15-E421).
static bool mergePhiOperations(Function &F) {
  if (!AGXMergePhiOperations)
    return false;
  bool Changed = false;
  for (BasicBlock &BB : F)
    for (PHINode &P : make_early_inc_range(BB.phis())) {
      if (P.getNumIncomingValues() < 2)
        continue;
      auto *First = dyn_cast<BinaryOperator>(P.getIncomingValue(0));
      // (not a division: one with other uses would be computed twice)
      if (!First || First->isIntDivRem() ||
          First->getOpcode() == Instruction::FDiv ||
          First->getOpcode() == Instruction::FRem)
        continue;
      bool Same = true;
      for (Value *V : P.incoming_values()) {
        auto *B = dyn_cast<BinaryOperator>(V);
        Same &= B && B->getOpcode() == First->getOpcode() &&
                B->getOperand(0) == First->getOperand(0) &&
                B->getOperand(1) == First->getOperand(1) &&
                B->getParent() != &BB;
      }
      // (two distinct instructions at least; one may come in on several
      // edges)
      SmallPtrSet<Value *, 4> Distinct(P.incoming_values().begin(),
                                       P.incoming_values().end());
      if (!Same || Distinct.size() < 2)
        continue;
      auto *N = BinaryOperator::Create(First->getOpcode(),
                                       First->getOperand(0),
                                       First->getOperand(1), P.getName(),
                                       BB.getFirstInsertionPt());
      N->copyIRFlags(First);
      for (Value *V : P.incoming_values())
        N->andIRFlags(V);
      P.replaceAllUsesWith(N);
      SmallVector<Instruction *, 4> Old;
      for (Value *V : Distinct)
        Old.push_back(cast<Instruction>(V));
      P.eraseFromParent();
      // (one that has other uses stays)
      for (Instruction *I : Old)
        if (I->use_empty())
          I->eraseFromParent();
      Changed = true;
    }
  return Changed;
}

static cl::opt<bool> AGXMaskedTailExits(
    "agx-masked-tail-exits", cl::init(true), cl::Hidden,
    cl::desc("A loop whose reductions take an identity once a mask on an "
             "increasing index holds (a causal mask) exits there"));

/// A loop whose only side effects are loads, and whose values carried
/// around it (other than its induction) are reductions that a mask leaves
/// unchanged, P' = op(P, select(m, identity, x)) or P' = select(m, P, y),
/// where m is a compare of an increasing recurrence with a loop invariant
/// that, once true, stays true (j > k, j >= k: a causal mask's j > row),
/// leaves the loop as soon as the next iteration would be masked: those
/// iterations change nothing (L15-E476).
static cl::opt<bool> AGXMaskedHeadStarts(
    "agx-masked-head-starts", cl::init(true), cl::Hidden,
    cl::desc("agx-masked-tail-exits also starts a loop at the first "
             "iteration a mask true up to some iteration leaves (a sliding "
             "window's lower edge)"));

/// The induction's start S0 (step s, the loop going on while iv.next < UB)
/// advanced past the iterations where the mask A < K (A <= K) holds, A an
/// increasing recurrence with the induction's step: by k = ceil(max(K -
/// A0, 0) / s) steps (K + 1 for <=), but at most to the last iteration the
/// loop ran, k_max = max(UB - (S0 + 1), 0) / s, which the mask then also
/// covers (the loads stay those of iterations that ran) (L15-E481).
static bool raiseMaskedHead(Loop *L, PHINode *IV, BinaryOperator *IVNext,
                            ICmpInst *Exit,
                            const std::tuple<Value *, Value *, CmpPredicate> &M,
                            ScalarEvolution &SE, DominatorTree &DT,
                            Value **Clamped = nullptr) {
  Value *UB = Exit->getOperand(1);
  auto [A, K, Pred] = M;
  auto *ARA = dyn_cast<SCEVAddRecExpr>(SE.getSCEV(A));
  auto *ARI = dyn_cast<SCEVAddRecExpr>(SE.getSCEV(IV));
  auto *Step = dyn_cast<ConstantInt>(IVNext->getOperand(1));
  if (!ARA || !ARI || !Step || IVNext->getOperand(0) != IV ||
      ARA->getStepRecurrence(SE) != ARI->getStepRecurrence(SE) ||
      A->getType() != IV->getType() || K->getType() != IV->getType() ||
      !Step->getValue().isStrictlyPositive())
    return false;
  BasicBlock *PH = L->getLoopPredecessor();
  if (auto *KI = dyn_cast<Instruction>(K);
      KI && !DT.dominates(KI, PH->getTerminator()))
    return false;
  const SCEV *A0 = ARA->getStart();
  SCEVExpander Exp(SE, "maskhead");
  if (!Exp.isSafeToExpand(A0))
    return false;
  Instruction *At = PH->getTerminator();
  Value *A0V = Exp.expandCodeFor(A0, A->getType(), At);
  IRBuilder<> B(At);
  Value *S0 = IV->getIncomingValueForBlock(PH);
  // (in 32 bits where every input fits, extended: the start's range then
  // shows, which the indices' 32-bit rebasing needs; K + 1 saturating at
  // 2^32 - 1 there only advances the start less)
  Type *Wide = IV->getType();
  Type *Ty = Wide;
  if (Wide->getIntegerBitWidth() > 32 &&
      all_of(std::initializer_list<const SCEV *>{SE.getSCEV(UB), SE.getSCEV(K),
                                                 A0, SE.getSCEV(S0)},
             [&](const SCEV *X) {
               return SE.getUnsignedRangeMax(X).isIntN(32);
             }) &&
      Step->getValue().ult(1u << 16)) {
    Ty = B.getInt32Ty();
    UB = B.CreateTrunc(UB, Ty);
    K = B.CreateTrunc(K, Ty);
    A0V = B.CreateTrunc(A0V, Ty);
    S0 = B.CreateTrunc(S0, Ty);
    Step = ConstantInt::get(cast<IntegerType>(Ty), Step->getZExtValue());
  }
  Value *One = ConstantInt::get(Ty, 1);
  Value *KK = Pred == ICmpInst::ICMP_ULE
                  ? B.CreateBinaryIntrinsic(Intrinsic::uadd_sat, K, One)
                  : K;
  Value *D = B.CreateBinaryIntrinsic(Intrinsic::usub_sat, KK, A0V);
  Value *KHead = B.CreateAdd(
      B.CreateUDiv(D, Step),
      B.CreateZExt(B.CreateICmpNE(B.CreateURem(D, Step),
                                  ConstantInt::get(Ty, 0)),
                   Ty));
  Value *KMax = B.CreateUDiv(
      B.CreateBinaryIntrinsic(
          Intrinsic::usub_sat, UB,
          B.CreateBinaryIntrinsic(Intrinsic::uadd_sat, S0, One)),
      Step);
  Value *Kk = B.CreateBinaryIntrinsic(Intrinsic::umin, KHead, KMax);
  // (the start then the last iteration, still masked: the first unmasked one
  // is past it)
  if (Clamped)
    *Clamped = B.CreateICmpUGT(KHead, KMax, "head.clamped");
  Value *NewS0 = B.CreateAdd(S0, B.CreateMul(Kk, Step, "", /*NUW=*/true),
                             "unmasked.start", /*NUW=*/true);
  if (Ty != Wide)
    NewS0 = B.CreateZExt(NewS0, Wide);
  // umin(start, umax(UB, S0)), the start itself (at most the last
  // iteration, below UB, or S0 where that is not below UB), whose range
  // SCEV then bounds by UB's and S0's (the counters' 32-bit narrowing needs
  // it: it does not see through the saturating subtractions)
  Value *S0W = IV->getIncomingValueForBlock(PH);
  Value *UBW = Exit->getOperand(1);
  NewS0 = B.CreateBinaryIntrinsic(
      Intrinsic::umin, NewS0,
      B.CreateBinaryIntrinsic(Intrinsic::umax, UBW, S0W), nullptr,
      "unmasked.start.b");
  IV->setIncomingValueForBlock(PH, NewS0);
  SE.forgetLoop(L);
  return true;
}

static cl::opt<bool> AGXMaskedTailUnmaskedBody(
    "agx-masked-tail-unmasked-body", cl::init(true), cl::Hidden,
    cl::desc("agx-masked-tail-exits' loop skipped where its first iteration "
             "is masked, the mask then false in it"));

/// maskedTailExits' loop L (one block BB) whose iterations are unmasked from
/// the first on under each of Masks (Pred(A, K): the tail's once its bound is
/// in, A increasing; the head's once its start is raised, true up to an
/// iteration): where the first iteration is masked under one of them all
/// iterations are masked (a tail mask stays on; a raised head start is past
/// the head's masked iterations unless clamped to the last one), and each
/// leaves the reductions as they were, so the preheader branches to the exit
/// with their start values there. Then no iteration runs masked: the mask
/// compares in BB are false (their inverses true) (L15-E518, E519).
static void unmaskBody(Loop *L, PHINode *IV, BasicBlock *PH, BasicBlock *BB,
                       ArrayRef<std::tuple<Value *, Value *, CmpPredicate>> Masks,
                       ArrayRef<Value *> Firsts, DominatorTree &DT, LoopInfo &LI,
                       ScalarEvolution &SE) {
  using namespace PatternMatch;
  if (!PH)
    return;
  // (a preheader and an exit of the loop's own, as LoopSimplify makes them)
  if (!L->hasDedicatedExits())
    formDedicatedExitBlocks(L, &DT, &LI, nullptr, /*PreserveLCSSA=*/false);
  if (!L->getLoopPreheader()) {
    BasicBlock *NewPH =
        InsertPreheaderForLoop(L, &DT, &LI, nullptr, /*PreserveLCSSA=*/false);
    if (!NewPH)
      return;
    PH = NewPH;
  }
  BasicBlock *Exit = L->getExitBlock();
  auto *PHBr = dyn_cast<UncondBrInst>(PH->getTerminator());
  if (!Exit || !PHBr || Exit->getSinglePredecessor() != BB ||
      PH->getSingleSuccessor() != BB || L->getLoopPreheader() != PH)
    return;
  // each mask's value at the first iteration: its recurrence's start
  SE.forgetLoop(L);
  SCEVExpander Exp(SE, "unmask");
  for (auto &[A, K, Pred] : Masks) {
    auto *AR = dyn_cast<SCEVAddRecExpr>(SE.getSCEV(A));
    if (!AR || AR->getLoop() != L || !Exp.isSafeToExpand(AR->getStart()))
      return;
    if (auto *KI = dyn_cast<Instruction>(K);
        KI && !DT.dominates(KI, PHBr))
      return;
  }
  formLCSSA(*L, DT, &LI, &SE);
  // each exit phi's value: a reduction's latch value, whose start it takes
  // from the new edge
  SmallVector<std::pair<PHINode *, Value *>, 4> Starts;
  for (PHINode &X : Exit->phis()) {
    Value *V = X.getIncomingValueForBlock(BB);
    PHINode *R = nullptr;
    for (PHINode &P : BB->phis())
      if (&P != IV && P.getIncomingValueForBlock(BB) == V)
        R = &P;
    if (!R)
      return;
    Starts.push_back({&X, R->getIncomingValueForBlock(PH)});
  }
  // the mask compares: Pred(A, K) itself, or its inverse
  MapVector<ICmpInst *, bool> Cmps;
  for (Instruction &I : *BB) {
    auto *C = dyn_cast<ICmpInst>(&I);
    if (!C)
      continue;
    for (auto &[A, K, Pred] : Masks)
      for (bool Swap : {false, true}) {
        Value *X = C->getOperand(Swap), *Y = C->getOperand(!Swap);
        CmpInst::Predicate P =
            Swap ? C->getSwappedPredicate() : C->getPredicate();
        if (X == A && Y == K) {
          if (P == static_cast<CmpInst::Predicate>(Pred))
            Cmps.insert({C, false});
          else if (P == CmpInst::getInversePredicate(Pred))
            Cmps.insert({C, true});
        }
      }
  }
  if (Cmps.empty())
    return;
  IRBuilder<> B(PHBr);
  Value *Masked0 = nullptr;
  for (unsigned Idx = 0; Idx < Masks.size(); ++Idx) {
    auto &[A, K, Pred] = Masks[Idx];
    // (a raised head's: whether its start was clamped, computed already)
    Value *M = Firsts[Idx];
    if (!M) {
      auto *AR = cast<SCEVAddRecExpr>(SE.getSCEV(A));
      Value *A0 = Exp.expandCodeFor(AR->getStart(), A->getType(), PHBr);
      M = B.CreateICmp(Pred, A0, K, "first.masked");
    }
    Masked0 = Masked0 ? B.CreateOr(Masked0, M) : M;
  }
  B.CreateCondBr(Masked0, Exit, BB);
  PHBr->eraseFromParent();
  for (auto [X, V] : Starts)
    X->addIncoming(V, PH);
  for (auto [C, Inverse] : Cmps) {
    C->replaceAllUsesWith(ConstantInt::getBool(C->getContext(), Inverse));
    C->eraseFromParent();
  }
  // (the selects, ands and ors of the constants)
  const DataLayout &DL = BB->getDataLayout();
  for (bool Again = true; Again;) {
    Again = false;
    for (Instruction &I : make_early_inc_range(*BB))
      if (Value *V = simplifyInstruction(&I, SimplifyQuery(DL))) {
        I.replaceAllUsesWith(V);
        I.eraseFromParent();
        Again = true;
      }
  }
  DT.recalculate(*BB->getParent());
  SE.forgetLoop(L);
}

static cl::opt<bool> AGXMaskedHeadUnmaskedBody(
    "agx-masked-head-unmasked-body", cl::init(true), cl::Hidden,
    cl::desc("agx-masked-tail-unmasked-body also for the head mask of a "
             "raised start"));

static cl::opt<bool> AGXMaskedTailOr(
    "agx-masked-tail-or", cl::init(true), cl::Hidden,
    cl::desc("agx-masked-tail-exits also for a mask that is an or with the "
             "tail compare"));

static bool maskedTailExits(Function &F) {
  if (!AGXMaskedTailExits)
    return false;
  using namespace PatternMatch;
  DominatorTree DT(F);
  LoopInfo LI(DT);
  if (LI.empty())
    return false;
  OwnScalarEvolution OwnSE(F, DT, LI);
  ScalarEvolution &SE = OwnSE.SE;
  const DataLayout &DL = F.getDataLayout();
  bool Changed = false;
  for (Loop *L : LI.getLoopsInPreorder()) {
    if (!L->isInnermost() || L->getNumBlocks() != 1)
      continue;
    BasicBlock *BB = L->getHeader();
    auto *Br = dyn_cast<CondBrInst>(BB->getTerminator());
    if (!Br || !L->getExitBlock() || !L->getLoopPredecessor() ||
        pred_size(BB) != 2)
      continue;
    bool ContinueOnTrue = Br->getSuccessor(0) == BB;
    // only loads
    if (any_of(*BB, [](Instruction &I) {
          return I.mayWriteToMemory() || I.mayThrow() ||
                 (isa<CallBase>(I) && !isa<IntrinsicInst>(I)) ||
                 (I.mayReadFromMemory() && !isa<LoadInst>(I)) ||
                 (isa<LoadInst>(I) && !cast<LoadInst>(I).isSimple());
        }))
      continue;
    // m: icmp of an increasing recurrence with an invariant, true from
    // some iteration on; the recurrence and the compare as (A, K, Pred)
    // with Pred(A, K) the mask
    // (Head: a mask true up to some iteration instead, A < K or A <= K)
    auto MaskOf = [&](Value *C, bool Inverse = false, bool Head = false)
        -> std::optional<std::tuple<Value *, Value *, CmpPredicate>> {
      auto *Cmp = dyn_cast<ICmpInst>(C);
      if (!Cmp || Cmp->getParent() != BB)
        return std::nullopt;
      Value *A = Cmp->getOperand(0), *K = Cmp->getOperand(1);
      CmpPredicate P = Inverse ? CmpPredicate(Cmp->getInversePredicate())
                               : Cmp->getCmpPredicate();
      if (L->isLoopInvariant(A)) {
        std::swap(A, K);
        P = CmpInst::getSwappedPredicate(P);
      }
      if (!L->isLoopInvariant(K) || !A->getType()->isIntegerTy())
        return std::nullopt;
      bool Signed = ICmpInst::isSigned(P);
      if (!Head && P != ICmpInst::ICMP_UGT && P != ICmpInst::ICMP_UGE &&
          P != ICmpInst::ICMP_SGT && P != ICmpInst::ICMP_SGE)
        return std::nullopt;
      if (Head && P != ICmpInst::ICMP_ULT && P != ICmpInst::ICMP_ULE)
        return std::nullopt;
      auto *AR = dyn_cast<SCEVAddRecExpr>(SE.getSCEV(A));
      if (!AR || AR->getLoop() != L || !AR->isAffine())
        return std::nullopt;
      auto *Step = dyn_cast<SCEVConstant>(AR->getStepRecurrence(SE));
      if (!Step || !Step->getAPInt().isStrictlyPositive())
        return std::nullopt;
      // not wrapping: SCEV's flag, or the IR's: the induction phi, or an
      // add of it and an invariant, with nuw (nsw) on the add and on the
      // induction's increment (a wrap would be poison, which the reduction
      // then carries anyway)
      auto NoWrap = [&](Value *V) {
        auto *O = dyn_cast<OverflowingBinaryOperator>(V);
        return O && (Signed ? O->hasNoSignedWrap() : O->hasNoUnsignedWrap());
      };
      auto IVNoWrap = [&](Value *V) {
        auto *Phi = dyn_cast<PHINode>(V);
        if (!Phi || Phi->getParent() != BB)
          return false;
        Value *Inc = Phi->getIncomingValueForBlock(BB);
        return NoWrap(Inc) &&
               (cast<Instruction>(Inc)->getOperand(0) == Phi ||
                cast<Instruction>(Inc)->getOperand(1) == Phi);
      };
      bool Monotone =
          (Signed ? AR->hasNoSignedWrap() : AR->hasNoUnsignedWrap()) ||
          IVNoWrap(A);
      if (!Monotone)
        if (auto *Add = dyn_cast<BinaryOperator>(A);
            Add && Add->getOpcode() == Instruction::Add && NoWrap(Add))
          for (unsigned Op = 0; Op < 2; ++Op)
            if (IVNoWrap(Add->getOperand(Op)) &&
                L->isLoopInvariant(Add->getOperand(1 - Op)))
              Monotone = true;
      if (!Monotone)
        return std::nullopt;
      return std::make_tuple(A, K, P);
    };
    // the reductions' masks: the tail compares (true from some iteration
    // on) and the head compares (true up to some iteration) each implies
    using MaskT = std::tuple<Value *, Value *, CmpPredicate>;
    // (a mask that the compare implies: the compare itself, or an or of it
    // with anything; or, negated, the condition of the unmasked values: the
    // inverse compare, or an and of it with anything, as a sliding window's
    // j <= row && j + w >= row: L15-E480)
    std::function<std::optional<MaskT>(Value *, bool, bool, unsigned)>
        Implied = [&](Value *C, bool Unmasked, bool Head,
                      unsigned D) -> std::optional<MaskT> {
      if (auto M = MaskOf(C, /*Inverse=*/Unmasked, Head))
        return M;
      Value *X, *Y;
      if (D < 3 && AGXMaskedTailOr && isa<Instruction>(C) &&
          cast<Instruction>(C)->getParent() == BB &&
          (Unmasked ? match(C, m_LogicalAnd(m_Value(X), m_Value(Y)))
                    : match(C, m_LogicalOr(m_Value(X), m_Value(Y))))) {
        if (auto M = Implied(X, Unmasked, Head, D + 1))
          return M;
        return Implied(Y, Unmasked, Head, D + 1);
      }
      return std::nullopt;
    };
    auto Same = [](const std::optional<MaskT> &X,
                   const std::optional<MaskT> &Y) {
      return X && Y && std::get<0>(*X) == std::get<0>(*Y) &&
             std::get<1>(*X) == std::get<1>(*Y) &&
             static_cast<CmpInst::Predicate>(std::get<2>(*X)) ==
                 static_cast<CmpInst::Predicate>(std::get<2>(*Y));
    };
    // every reduction's mask implies Mask (the tail) / HeadMask, or it is
    // given up (a first reduction sets them)
    std::optional<MaskT> Mask, HeadMask;
    bool First = true, TailOK = true, HeadOK = AGXMaskedHeadStarts;
    auto SameMask = [&](Value *C, bool Unmasked = false) {
      auto T = Implied(C, Unmasked, false, 0);
      auto H = Implied(C, Unmasked, true, 0);
      if (!T && !H)
        return false;
      if (First) {
        Mask = T;
        HeadMask = H;
        First = false;
      }
      TailOK &= Same(T, Mask);
      HeadOK &= Same(H, HeadMask);
      return TailOK || HeadOK;
    };
    // x is P's identity under op where the mask holds
    auto Identity = [&](Instruction *Op, PHINode *P, Value *I) {
      Value *Init = P->getIncomingValueForBlock(L->getLoopPredecessor());
      auto *CF = dyn_cast<ConstantFP>(I);
      auto InitIs = [&](FPClassTest Never) {
        return computeKnownFPClass(Init, DL, Never).isKnownNever(Never);
      };
      if (Op->getOpcode() == Instruction::FAdd)
        return CF && CF->isZero() &&
               (CF->isNegative() || InitIs(fcNegZero));
      if (auto *II = dyn_cast<IntrinsicInst>(Op)) {
        switch (II->getIntrinsicID()) {
        case Intrinsic::maximum:
          return CF && CF->isInfinity() && CF->isNegative();
        case Intrinsic::minimum:
          return CF && CF->isInfinity() && !CF->isNegative();
        case Intrinsic::maxnum:
          return CF && CF->isInfinity() && CF->isNegative() && InitIs(fcNan);
        case Intrinsic::minnum:
          return CF && CF->isInfinity() && !CF->isNegative() && InitIs(fcNan);
        default:
          return false;
        }
      }
      if (Op->getOpcode() == Instruction::Add ||
          Op->getOpcode() == Instruction::Or ||
          Op->getOpcode() == Instruction::Xor)
        return match(I, m_Zero());
      return false;
    };
    bool OK = true;
    PHINode *IV = nullptr;
    for (PHINode &P : BB->phis()) {
      Value *Next = P.getIncomingValueForBlock(BB);
      auto *NI = dyn_cast<Instruction>(Next);
      if (!NI || NI->getParent() != BB) {
        OK = false;
        break;
      }
      // the induction (or another recurrence): left alone, but its value
      // after the loop would change
      if (SE.isSCEVable(P.getType()) && isa<SCEVAddRecExpr>(SE.getSCEV(&P))) {
        for (User *U : NI->users())
          if (cast<Instruction>(U)->getParent() != BB)
            OK = false;
        for (User *U : P.users())
          if (cast<Instruction>(U)->getParent() != BB)
            OK = false;
        IV = &P;
        continue;
      }
      // P' = select(m, P, y), or select(u, y, P), u the unmasked values'
      if (auto *S = dyn_cast<SelectInst>(NI);
          S && ((S->getTrueValue() == &P && SameMask(S->getCondition())) ||
                (S->getFalseValue() == &P &&
                 SameMask(S->getCondition(), /*Unmasked=*/true))))
        continue;
      // P' = op(P, select(m, identity, x)) or op(P, select(u, x, identity)),
      // op commutative here
      bool Found = false;
      if (NI->getNumOperands() >= 2) {
        for (unsigned Idx = 0; Idx < 2 && !Found; ++Idx) {
          if (NI->getOperand(Idx) != &P)
            continue;
          auto *S = dyn_cast<SelectInst>(NI->getOperand(1 - Idx));
          if (!S)
            continue;
          if (Identity(NI, &P, S->getTrueValue()) &&
              SameMask(S->getCondition()))
            Found = true;
          else if (Identity(NI, &P, S->getFalseValue()) &&
                   SameMask(S->getCondition(), /*Unmasked=*/true))
            Found = true;
        }
      }
      if (!Found) {
        OK = false;
        break;
      }
    }
    unsigned IVs = 0;
    for (PHINode &P : BB->phis())
      IVs += SE.isSCEVable(P.getType()) && isa<SCEVAddRecExpr>(SE.getSCEV(&P));
    if (!OK || First || !(TailOK || HeadOK) || !IV)
      continue;
    if (!TailOK)
      Mask.reset();
    if (!HeadOK || IVs != 1)
      HeadMask.reset();
    if (!Mask && !HeadMask)
      continue;
    // after the loop only the reductions' values (theirs at the early exit
    // are their final ones)
    SmallPtrSet<Value *, 8> Finals;
    for (PHINode &P : BB->phis())
      Finals.insert(P.getIncomingValueForBlock(BB));
    if (any_of(*BB, [&](Instruction &I) {
          return !Finals.contains(&I) && any_of(I.users(), [&](User *U) {
                   return cast<Instruction>(U)->getParent() != BB;
                 });
        }))
      continue;
    // The exit: continue while iv.next < UB (unsigned), iv.next = iv + s
    // nuw; the mask A > K (or A >= K), A = iv or iv + c (nuw), c and K
    // invariant: the next iteration is unmasked while iv.next + c <= K, so
    // UB becomes umin(UB, (K + 1) - c) (saturating; K - c for >=), computed
    // before the loop: the exit stays one compare of the induction, for
    // SCEV and the indices' rebasing.
    if (!ContinueOnTrue)
      continue;
    auto *Exit = dyn_cast<ICmpInst>(Br->getCondition());
    if (!Exit || Exit->getPredicate() != ICmpInst::ICMP_ULT ||
        !Exit->hasOneUse())
      continue;
    auto *IVNext = dyn_cast<BinaryOperator>(Exit->getOperand(0));
    Value *UB = Exit->getOperand(1);
    if (!IVNext || IVNext != IV->getIncomingValueForBlock(BB) ||
        IVNext->getOpcode() != Instruction::Add ||
        !IVNext->hasNoUnsignedWrap() || !L->isLoopInvariant(UB) ||
        UB->getType() != IV->getType())
      continue;
    BasicBlock *PH = L->getLoopPredecessor();
    if (auto *UI = dyn_cast<Instruction>(UB);
        UI && !DT.dominates(UI, PH->getTerminator()))
      continue;
    // the tail's bound, then the head's start
    // (the masks the loop's iterations no longer meet once they are known
    // unmasked from the first: the tail's once its bound is in, the head's
    // once its start is raised)
    SmallVector<std::tuple<Value *, Value *, CmpPredicate>, 2> Gone;
    SmallVector<Value *, 2> GoneFirst;
    auto Head = [&] {
      Value *Clamped = nullptr;
      if (HeadMask && raiseMaskedHead(L, IV, IVNext, Exit, *HeadMask, SE, DT,
                                      &Clamped)) {
        Changed = true;
        if (AGXMaskedHeadUnmaskedBody) {
          Gone.push_back(*HeadMask);
          GoneFirst.push_back(Clamped);
        }
      }
      if (!Gone.empty() && AGXMaskedTailUnmaskedBody)
        unmaskBody(L, IV, L->getLoopPredecessor(), BB, Gone, GoneFirst, DT,
                   LI, SE);
    };
    if (!Mask) {
      Head();
      continue;
    }
    auto [A, K, Pred] = *Mask;
    if (ICmpInst::isSigned(Pred) || UB->getType() != A->getType()) {
      Head();
      continue;
    }
    Value *Off = nullptr;
    if (A == IV)
      Off = ConstantInt::get(A->getType(), 0);
    else if (auto *Add = dyn_cast<BinaryOperator>(A);
             Add && Add->getOpcode() == Instruction::Add &&
             Add->hasNoUnsignedWrap())
      for (unsigned Op = 0; Op < 2 && !Off; ++Op)
        if (Add->getOperand(Op) == IV &&
            L->isLoopInvariant(Add->getOperand(1 - Op)))
          Off = Add->getOperand(1 - Op);
    if (!Off) {
      Head();
      continue;
    }
    for (Value *V : {K, Off, UB})
      if (auto *VI = dyn_cast<Instruction>(V); VI && !DT.dominates(VI, PH->getTerminator()))
        Off = nullptr;
    if (!Off) {
      Head();
      continue;
    }
    IRBuilder<> B(PH->getTerminator());
    // max(K - c, 0) (+ 1 for >), the subtraction in the narrower type
    // where K and c are zero extensions of it (exact; extended), the + 1
    // in the wide type, saturating (K - c at the wide maximum masks
    // nothing: the bound is then the maximum, as UB is at most)
    Value *KN = K, *OffN = Off, *X;
    if (match(K, m_ZExt(m_Value(X)))) {
      Type *NT = X->getType();
      Value *Y;
      if (match(Off, m_ZExt(m_Value(Y))) && Y->getType() == NT) {
        KN = X;
        OffN = Y;
      } else if (auto *CI = dyn_cast<ConstantInt>(Off);
                 CI && CI->getValue().isIntN(NT->getIntegerBitWidth())) {
        KN = X;
        OffN = ConstantInt::get(
            NT, CI->getValue().trunc(NT->getIntegerBitWidth()));
      }
    }
    Value *Lim = B.CreateBinaryIntrinsic(Intrinsic::usub_sat, KN, OffN);
    if (KN != K)
      Lim = B.CreateZExt(Lim, K->getType());
    if (Pred == ICmpInst::ICMP_UGT)
      Lim = B.CreateBinaryIntrinsic(Intrinsic::uadd_sat, Lim,
                                    ConstantInt::get(K->getType(), 1));
    Value *NewUB = B.CreateBinaryIntrinsic(Intrinsic::umin, UB, Lim,
                                           nullptr, "unmasked.bound");
    Exit->setOperand(1, NewUB);
    Changed = true;
    // With the loop also skipped where its first iteration is masked (all
    // are then, and each leaves every reduction as it was: the result is
    // their start values), no iteration is masked: the tail compare is false
    // in the loop and the selects take the unmasked values (L15-E518).
    // (after the head's start: the first iteration's mask is the final
    // start's)
    Gone.push_back(*Mask);
    GoneFirst.push_back(nullptr);
    Head();
  }
  return Changed;
}

static cl::opt<bool> AGXThreadDecidedBranches(
    "agx-thread-decided-branches", cl::init(true), cl::Hidden,
    cl::desc("A predecessor's edge into a block whose branch its own "
             "condition decides (and on false, or on true) to that "
             "branch's successor"));

/// A block M ending in br (and C, Y) or br (or C, Y), where a predecessor P
/// branches on C into M on the side that decides M's branch (C false into
/// an and, true into an or): P's edge goes straight to M's successor for
/// that value. An scf.while whose condition guards a load, `in = j < n;
/// v = in ? x[j] : 0; go = in & (v <= t)` (find_first): the loop exits at
/// its header where j reaches n, and the load's block is the latch, without
/// the merge that the guard's if and its phi took (L15-E685). Only where
/// M's successor's phis take, from M, M's own phis or values from outside
/// M (which then dominate P), P is not already its predecessor, and M has
/// nothing the edge would skip: no side effects, its values read only in M
/// or by its successors' phis from it.
static bool threadDecidedBranches(Function &F) {
  if (!AGXThreadDecidedBranches)
    return false;
  using namespace PatternMatch;
  bool Changed = false;
  DominatorTree DT(F);
  for (BasicBlock &M : F) {
    auto *Br = dyn_cast<CondBrInst>(M.getTerminator());
    if (!Br || Br->getSuccessor(0) == Br->getSuccessor(1))
      continue;
    Value *Cond = Br->getCondition(), *A, *Bv;
    bool IsAnd = match(Cond, m_LogicalAnd(m_Value(A), m_Value(Bv)));
    if (!IsAnd && !match(Cond, m_LogicalOr(m_Value(A), m_Value(Bv))))
      continue;
    // (not a loop's header: its preheader's edge stays)
    if (any_of(predecessors(&M),
               [&](BasicBlock *P) { return DT.dominates(&M, P); }))
      continue;
    // (nothing of M's that an edge past it would skip: no side effects, its
    // values read only in M or by its successors' phis from it; a loop's
    // exit block that stores the loop's results was bypassed, the stores
    // lost: agx-loop-fuzz seed 20707)
    if (any_of(M, [&](Instruction &I) {
          if (I.isTerminator())
            return false;
          if (I.mayHaveSideEffects() || I.mayReadFromMemory())
            return true;
          return any_of(I.uses(), [&](Use &U) {
            auto *UI = cast<Instruction>(U.getUser());
            if (UI->getParent() == &M)
              return false;
            auto *PN = dyn_cast<PHINode>(UI);
            return !PN || PN->getIncomingBlock(U) != &M;
          });
        }))
      continue;
    SmallVector<BasicBlock *, 4> Preds(predecessors(&M));
    for (BasicBlock *P : Preds) {
      if (pred_size(&M) < 2)
        break;
      auto *PBr = dyn_cast<CondBrInst>(P->getTerminator());
      if (!PBr || (PBr->getCondition() != A && PBr->getCondition() != Bv) ||
          PBr->getSuccessor(0) == PBr->getSuccessor(1))
        continue;
      unsigned Idx = PBr->getSuccessor(0) == &M ? 0 : 1;
      bool Known = Idx == 0;
      // and(false, _) = false, or(true, _) = true
      if (IsAnd == Known)
        continue;
      BasicBlock *T = Br->getSuccessor(IsAnd ? 1 : 0);
      if (T == &M || is_contained(successors(P), T))
        continue;
      SmallVector<std::pair<PHINode *, Value *>, 4> In;
      bool OK = true;
      for (PHINode &Phi : T->phis()) {
        Value *V = Phi.getIncomingValueForBlock(&M);
        if (auto *VP = dyn_cast<PHINode>(V); VP && VP->getParent() == &M)
          V = VP->getIncomingValueForBlock(P);
        else if (auto *VI = dyn_cast<Instruction>(V);
                 VI && VI->getParent() == &M)
          OK = false;
        In.push_back({&Phi, V});
      }
      if (!OK)
        continue;
      for (auto [Phi, V] : In)
        Phi->addIncoming(V, P);
      for (PHINode &Phi : M.phis())
        Phi.removeIncomingValue(P, /*DeletePHIIfEmpty=*/false);
      PBr->setSuccessor(Idx, T);
      DT.recalculate(F);
      Changed = true;
      // M now entered only past P's other side (its latch, the load's
      // block): C is !Known there, and M's condition the other operand
      BasicBlock *Other = PBr->getSuccessor(1 - Idx);
      auto *CI = dyn_cast<Instruction>(Cond);
      if (CI && CI->getParent() == &M && CI->hasOneUse() &&
          Other->getSinglePredecessor() == P &&
          all_of(predecessors(&M),
                 [&](BasicBlock *Q) { return DT.dominates(Other, Q); })) {
        Value *C = PBr->getCondition();
        Value *Y = A == C ? Bv : A;
        Br->setCondition(Y);
        RecursivelyDeleteTriviallyDeadInstructions(CI);
        break;
      }
    }
  }
  return Changed;
}

bool AGXCodeGenPrepare::runOnFunction(Function &F) {
  if (skipFunction(F))
    return false;
  const TargetTransformInfo &TTI =
      getAnalysis<TargetTransformInfoWrapperPass>().getTTI(F);
  const TargetMachine &TM =
      getAnalysis<TargetPassConfig>().getTM<TargetMachine>();
  const auto &ST = TM.getSubtarget<AGXSubtarget>(F);
  bool Changed = diagnoseDoubles(F);
  // (first: a whole-kernel copy, before any expansion of the divisions)
  Changed |= pow2DivisorVersions(F, Pow2Test);
  // (first: the loops' maxima as the front end wrote them)
  markExpsBelowLoopMax(F);
  Changed |= threadDecidedBranches(F);
  Changed |= mergeSameConditionIfs(F);
  Changed |= mergePhiOperations(F);
  Changed |= signedWideMuls(F);
  // (before the min / max flushes, which hide the NaN selects' operands)
  Changed |= foldNeverNaNTests(F);
  Changed |= zeroSignFreeMinMax(F);
  // (after the zero-sign-free min / max: an nsz link lowers without the fix
  // this defers, to as few instructions)
  Changed |= deferredMinMaxReductions(F);
  Changed |= combineDeferredMinMax(F);
  Changed |= onlineSoftmaxExps(F);
  Changed |= rebaseLoopIndices(F);
  Changed |= relativeIndexSelects(F);
  Changed |= reluZeroSelects(F);
  Changed |= conditionalSums(F);
  // (before the dyadic sums: the conversions they fold)
  Changed |= satConvertClampSelects(F);
  Changed |= exactDyadicSums(F);
  // (after: exactDyadicSums takes converted bytes' sums as integer ones)
  Changed |= byteFloatsALU(F);
  Changed |= AGX::narrowBoundedI64(F);
  // (after the indices are rebased and narrowed, which need the loops' own
  // exit compares)
  Changed |= maskedTailExits(F);
  Changed |= narrowSignedCompares(F);
  Changed |= narrowTruncatedOps(F);
  Changed |= halfFromFloat(F);
  // (before the matrix FMAs become i64 operands, which the fold does not see through)
  Changed |= foldLaneIdentities(F);
  // (before the scan recognition, which matches the folded segment tests)
  Changed |= rangedCompares(F);
  Changed |= simdScans(F, ST);
  Changed |= simdReductions(F, ST);
  Changed |= ownValueShifts(F);
  Changed |= mergeLoopExits(F);
  {
    DominatorTree DT(F);
    LoopInfo LI(DT);
    Changed |= branchConditionSelects(F, LI);
  }
  Changed |= forwardOwnSlots(F);
  Changed |= strideDivisions(F);
  Changed |= lowerMatrixFMA(F, ST);
  Changed |= lanePermutations(F);
  if (ST.hasQuadShuffleIndexMerge())
    Changed |= lowerDivergentShuffles(F, TTI);
  Changed |= combineUniformAtomics(F, TTI);
  Changed |= lowerConstrainedFP(F);
  if (!ST.hasIEEEFP32())
    Changed |= tanhPlusOnes(F);
  Changed |= expandMath(F, ST);
  Changed |= bfloatSqrts(F, ST);
  Changed |= flushHalfDenormals(F);
  Changed |= flushFloatMinMax(F);
  Changed |= expandDivisions(F, Pow2Test);
  // (after the expansions: the exp argument's clamps, the divisions' uses)
  Changed |= halfSelects(F);
  Changed |= mergeMaskedOrs(F);
  Changed |= permuteBytes(F);
  Changed |= loadBFloatsAsWords(F);
  Changed |= foldConditionChains(F, TTI);
  Changed |= nonNegXorDivisions(F);
  Changed |= floorModulos(F);
  // (last: the lane analyses above see the SIMD-group shuffles)
  Changed |= quadXorShuffles(F);
  Changed |= quadShifts(F);
  Changed |= convertedMinMaxNum(F);
  Changed |= satConvertClamps(F);
  Changed |= satConvertSelects(F);
  Changed |= loadBytesApart(F);
  Changed |= storeBytesTogether(F);
  Changed |= sinkMulExtensions(F);
  Changed |= hoistInvariantAddressParts(F);
  Changed |= narrowMaskedIndices(F);
  Changed |= expandMemIntrinsics(F, TTI);
  Changed |= fenceHostCoherentAccesses(F);
  // (before the block barriers, which take the fences right around one)
  Changed |= sinkBarrierFences(F);
  Changed |= useBlockBarriers(F, ST);
  // (late: the folds above see the phis of the guarded loads)
  Changed |= speculateThreadgroupLoads(F);
  Changed |= agxUnifyExits(F);
  return Changed;
}

static cl::opt<bool> AGXRareHardwareBranch(
    "agx-rare-hardware-branch", cl::init(true), cl::Hidden,
    cl::desc("the expansions' hardware fallbacks (sin and cos past 2^22) in "
             "a block run only where a thread needs them"));

static cl::opt<unsigned> AGXRareFallbacksMin(
    "agx-rare-fallbacks-min", cl::init(2), cl::Hidden,
    cl::desc("fewest fallbacks of one condition in a block branched around"));

static cl::opt<bool> AGXRareFallbacksHoist(
    "agx-rare-fallbacks-hoist", cl::init(true), cl::Hidden,
    cl::desc("what follows a branched-around fallback's selects and needs "
             "neither them nor a write before it, ahead of the branch"));

static cl::opt<bool> AGXRareFallbacksMerge(
    "agx-rare-fallbacks-merge", cl::init(true), cl::Hidden,
    cl::desc("the fallbacks of every condition in a block (an unrolled "
             "loop's sins) in one block branched around where no thread "
             "needs any of them"));

/// The expansions' selects sel(c, a, h) whose h is a fallback for rare
/// arguments (a call marked agx.rare: sin and cos's hardware reduction past
/// 2^22) take h from a block branched to only where c is false: a SIMD-group
/// whose threads all have c skips it (L15-E504). The selects of one block and
/// condition share the block (sincos's two); with -agx-rare-fallbacks-merge
/// those of every condition in the block do, branched to where any of the
/// conditions is false, each select there of its own (an unrolled loop's
/// sins, L15-E789). After the SimplifyCFG before structurization, which would
/// speculate h again (AGXRareFallbacks).
static cl::opt<bool> AGXRareUnlikely(
    "agx-rare-fallbacks-unlikely", cl::init(true), cl::Hidden,
    cl::desc("Weight the branch to a rare fallback's block unlikely"));

static bool branchRareFallbacksOnce(Function &F) {
  MapVector<std::pair<BasicBlock *, Value *>, SmallVector<SelectInst *, 2>>
      Groups;
  for (Instruction &I : instructions(F)) {
    auto *S = dyn_cast<SelectInst>(&I);
    // (unused: the half of a sin or cos expansion not asked for, until dead
    // code elimination)
    if (!S || S->use_empty() || !S->getCondition()->getType()->isIntegerTy(1))
      continue;
    auto *H = dyn_cast<CallInst>(S->getFalseValue());
    if (!H || !H->getMetadata("agx.rare") || !H->hasOneUse() ||
        H->getParent() != S->getParent())
      continue;
    Groups[{S->getParent(),
            AGXRareFallbacksMerge ? nullptr : S->getCondition()}]
        .push_back(S);
  }
  bool Changed = false;
  for (auto &[Key, Group] : Groups) {
    // (one hardware sin or cos is 8 instructions, which AGXLowerControlFlow
    // runs with an empty mask rather than jump over: the if would only add
    // its own two)
    if (Group.size() < AGXRareFallbacksMin)
      continue;
    // (the block the selects are in now: an earlier group's split of their
    // block moved them to its tail)
    BasicBlock *BB = Group.front()->getParent();
    if (any_of(Group, [&](SelectInst *S) { return S->getParent() != BB; }))
      continue;
    SelectInst *First = Group.front();
    for (SelectInst *S : Group)
      if (S->comesBefore(First))
        First = S;
    // The rest of the block that needs neither the selects nor a write
    // before it goes ahead of them, out of the join: a load of the tail
    // starts before the branch, as the scheduler had it (L15-E505), and a
    // later select's operands are ready at the branch.
    SmallPtrSet<Instruction *, 16> Stay(Group.begin(), Group.end());
    SmallVector<Instruction *, 16> Hoist;
    SmallPtrSet<Instruction *, 16> Hoisted;
    if (AGXRareFallbacksHoist) {
      bool Wrote = false;
      for (Instruction &I : make_range(std::next(First->getIterator()),
                                       BB->getTerminator()->getIterator())) {
        bool Needs = any_of(I.operands(), [&](Value *V) {
          auto *OI = dyn_cast<Instruction>(V);
          return OI && Stay.count(OI);
        });
        bool Effects = I.mayWriteToMemory() || I.mayHaveSideEffects() ||
                       (isa<CallBase>(I) && cast<CallBase>(I).isConvergent());
        Wrote |= Effects;
        if (Needs || Effects || (Wrote && I.mayReadFromMemory()) ||
            any_of(Group, [&](SelectInst *S) {
              return S->getFalseValue() == &I;
            }))
          Stay.insert(&I);
        else
          Hoist.push_back(&I), Hoisted.insert(&I);
      }
    }
    auto Before = [&](Value *V) {
      auto *I = dyn_cast<Instruction>(V);
      // (without -agx-rare-fallbacks-merge, as before the hoist: E504)
      return !I || I->getParent() != BB || I->comesBefore(First) ||
             (AGXRareFallbacksMerge && Hoisted.count(I));
    };
    // (h moves to the new block: its operands must be there before)
    auto Ready = [&](SelectInst *S) {
      return Before(S->getCondition()) && Before(S->getTrueValue()) &&
             all_of(cast<Instruction>(S->getFalseValue())->operands(),
                    Before);
    };
    SmallVector<SelectInst *, 4> Sels;
    if (AGXRareFallbacksMerge) {
      for (SelectInst *S : Group)
        if (Ready(S))
          Sels.push_back(S);
      if (Sels.empty() || Sels.size() < AGXRareFallbacksMin)
        continue;
    } else {
      if (!all_of(Group, Ready))
        continue;
      Sels.assign(Group.begin(), Group.end());
    }
    for (Instruction *I : Hoist)
      I->moveBefore(First->getIterator());
    BasicBlock *Tail = SplitBlock(BB, First);
    BasicBlock *Rare =
        BasicBlock::Create(F.getContext(), BB->getName() + ".rare", &F, Tail);
    IRBuilder<>(Rare).CreateBr(Tail);
    BB->getTerminator()->eraseFromParent();
    SetVector<Value *> Conds;
    for (SelectInst *S : Sels)
      Conds.insert(S->getCondition());
    IRBuilder<> BBB(BB);
    // (L15-E862) the rare side weighted unlikely, so that AGXColdRegions
    // moves it out of line: skipping it was a taken jump an element
    MDBuilder RMDB(F.getContext());
    if (Conds.size() == 1) {
      BBB.CreateCondBr(Conds[0], Tail, Rare,
                       AGXRareUnlikely ? RMDB.createLikelyBranchWeights()
                                       : nullptr);
    } else {
      // (whether any condition is false, as a chain of selects: each a
      // compare-select of its comparison, no i1 values and'ed)
      Value *Any = BBB.getFalse();
      for (Value *C : Conds)
        Any = BBB.CreateSelect(C, Any, BBB.getTrue());
      BBB.CreateCondBr(Any, Rare, Tail,
                       AGXRareUnlikely ? RMDB.createUnlikelyBranchWeights()
                                       : nullptr);
    }
    // (a comparison again in the rare block, which its select there reads:
    // one compare-select, not the condition kept in a register across the
    // branch)
    DenseMap<Value *, Value *> RareConds;
    for (Value *C : Conds) {
      auto *CI = dyn_cast<CmpInst>(C);
      RareConds[C] = C;
      if (Conds.size() > 1 && CI) {
        Instruction *Clone = CI->clone();
        Clone->insertBefore(Rare->getTerminator()->getIterator());
        // (and its fabs, which the compare-select reads as a modifier: one
        // used across the branch is an and of the bits there)
        for (Use &U : Clone->operands())
          if (auto *A = dyn_cast<IntrinsicInst>(U.get());
              A && A->getIntrinsicID() == Intrinsic::fabs) {
            Instruction *AC = A->clone();
            AC->insertBefore(Clone->getIterator());
            U.set(AC);
          }
        RareConds[C] = Clone;
      }
    }
    for (SelectInst *S : Sels) {
      auto *H = cast<Instruction>(S->getFalseValue());
      H->moveBefore(Rare->getTerminator()->getIterator());
      // (branched around: a later round must not take its select in the
      // rare block for another group)
      H->setMetadata("agx.rare", nullptr);
      // (where another condition is false, this one may be true: its value
      // there the select of the two)
      Value *R = H;
      if (Conds.size() > 1)
        R = SelectInst::Create(RareConds[S->getCondition()],
                               S->getTrueValue(), H, S->getName() + ".rare",
                               Rare->getTerminator()->getIterator());
      PHINode *P = PHINode::Create(S->getType(), 2, S->getName(),
                                   Tail->begin());
      P->addIncoming(S->getTrueValue(), BB);
      P->addIncoming(R, Rare);
      S->replaceAllUsesWith(P);
      S->eraseFromParent();
    }
    Changed = true;
  }
  return Changed;
}

/// branchRareFallbacksOnce until no group is left: with
/// -agx-rare-fallbacks-merge, the selects a block's branch could not take
/// (an operand behind a store) are in its tail, a block of their own.
static bool branchRareFallbacks(Function &F) {
  if (!AGXRareFallbacksMerge)
    return branchRareFallbacksOnce(F);
  bool Changed = false;
  while (branchRareFallbacksOnce(F))
    Changed = true;
  return Changed;
}

namespace {
/// branchRareFallbacks as a pass of its own, after the SimplifyCFG before
/// structurization.
static cl::opt<bool> AGXWideDivisionUnlikely(
    "agx-wide-division-unlikely", cl::init(true), cl::Hidden,
    cl::desc("Weight the 64-bit side of a bypassed division (CodeGenPrepare's "
             "test that both operands fit 32 bits) unlikely"));

/// (L15-E860) CodeGenPrepare's slow-division bypass branches on whether a
/// 64-bit division's operands fit 32 bits (icmp ult (or a, b), 2^32, or the
/// test reused as icmp ugt (or a, b), 2^32 - 1) to a 32-bit division and to
/// the 64-bit one, with no weights. On a GPU the
/// operands are an index and a size nearly always within 32 bits, and the
/// 64-bit side is a long expansion that a jump not taken skipping it would
/// save 34 cycles a division for: weighted unlikely, AGXColdRegions moves it
/// out of line.
static bool weightBypassedDivisions(Function &F) {
  using namespace PatternMatch;
  if (!AGXWideDivisionUnlikely)
    return false;
  bool Changed = false;
  for (BasicBlock &BB : F) {
    auto *Br = dyn_cast<CondBrInst>(BB.getTerminator());
    if (!Br || Br->hasMetadata(LLVMContext::MD_prof) ||
        Br->getSuccessor(0) == Br->getSuccessor(1))
      continue;
    // (a | b) < 2^32: the fits side true; (a | b) > 2^32 - 1: false
    Value *Or;
    bool FitsTrue;
    if (match(Br->getCondition(),
              m_SpecificICmp(ICmpInst::ICMP_ULT, m_Value(Or),
                             m_SpecificInt(APInt(64, 1) << 32))))
      FitsTrue = true;
    else if (match(Br->getCondition(),
                   m_SpecificICmp(ICmpInst::ICMP_UGT, m_Value(Or),
                                  m_SpecificInt(APInt::getLowBitsSet(64, 32)))))
      FitsTrue = false;
    else
      continue;
    if (!match(Or, m_Or(m_Value(), m_Value())))
      continue;
    MDBuilder MDB(F.getContext());
    Br->setMetadata(LLVMContext::MD_prof,
                    FitsTrue ? MDB.createLikelyBranchWeights()
                             : MDB.createUnlikelyBranchWeights());
    // (and the 64-bit side marked cold, for AGXColdRegions: the structurizer
    // keeps the block but not always the probabilities of the edges into it)
    BasicBlock *Slow = Br->getSuccessor(FitsTrue ? 1 : 0);
    if (Slow->getSinglePredecessor() == &BB)
      Slow->getFirstNonPHIIt()->setMetadata("agx.cold",
                                               MDNode::get(F.getContext(), {}));
    Changed = true;
  }
  return Changed;
}

class AGXRareFallbacks : public FunctionPass {
public:
  static char ID;
  AGXRareFallbacks() : FunctionPass(ID) {}
  StringRef getPassName() const override { return "AGX Rare Fallbacks"; }
  bool runOnFunction(Function &F) override {
    if (skipFunction(F))
      return false;
    bool Changed = weightBypassedDivisions(F);
    return (AGXRareHardwareBranch && branchRareFallbacks(F)) || Changed;
  }
};
} // namespace

AGX_DEFINE_PASS(AGXRareFallbacks, "agx-rare-fallbacks", "AGX Rare Fallbacks",
                FunctionPass, createAGXRareFallbacksPass)
