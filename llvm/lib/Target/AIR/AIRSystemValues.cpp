//===- AIRSystemValues.cpp - AIR system-value lowering --------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "AIRSystemValues.h"
#include "AIRKernelParams.h"
#include "AIRLowerAtomicRMW.h"
#include "AIRWriter/AIRVersion.h"
#include "AIRWriter/PointeeTypeMap.h"
#include "AIR.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/StringSaver.h"
#include "llvm/IR/AIR.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/DiagnosticInfo.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Module.h"
#include "llvm/InitializePasses.h"

using namespace llvm;

#define DEBUG_TYPE "air-air-system-values"

namespace {
/// A system value: the AIR function that returns it and the kernel parameter
/// that replaces the function's calls.
struct SysValParam {
  StringRef Name; // the function's name (a prefix of it) and the parameter's
                  // role in !air.kernel
  StringRef ParamName;
  bool IsVector; // true = <3 x i32>, false = i32
};

/// A system-value parameter this pass added to a kernel.
struct AddedSysVal {
  unsigned ArgNo;
  const SysValParam *Info;
};
} // namespace

static const SysValParam kSysVals[] = {
    {air::ThreadgroupPositionInGrid, "pid", true},
    {air::ThreadPositionInGrid, "tid", true},
    {air::ThreadPositionInThreadgroup, "tidtg", true},
    {air::ThreadIndexInSimdgroup, "simdlane", false},
    {air::ThreadgroupsPerGrid, "numprog", true},
    {air::ThreadsPerThreadgroup, "tgsize", true},
    {air::ThreadsPerSimdgroup, "simdsize", false},
    {air::SimdgroupsPerThreadgroup, "numsimd", false},
    {air::SimdgroupIndexInThreadgroup, "simdid", false},
    {air::ThreadsPerGrid, "gridsize", true},
    {air::ThreadIndexInThreadgroup, "tgindex", false},
};

namespace {
/// How !air.kernel describes the type a buffer argument points to.
struct BufferType {
  StringRef Name = "float";
  unsigned Size = 4;
  unsigned Align = 4;
};
} // namespace

// The MSL name of a scalar or of a 2-, 3- or 4-element vector type, or an
// empty string for any other type.
static std::string mslTypeName(Type *T) {
  unsigned N = 1;
  if (auto *VT = dyn_cast<FixedVectorType>(T)) {
    N = VT->getNumElements();
    if (N < 2 || N > 4)
      return "";
    T = VT->getElementType();
  }
  StringRef Name;
  if (T->isHalfTy())
    Name = "half";
  else if (T->isBFloatTy())
    Name = "bfloat";
  else if (T->isFloatTy())
    Name = "float";
  else if (T->isDoubleTy())
    Name = "double";
  else if (T->isIntegerTy(8))
    Name = "char";
  else if (T->isIntegerTy(16))
    Name = "short";
  else if (T->isIntegerTy(32))
    Name = "int";
  else if (T->isIntegerTy(64))
    Name = "long";
  else
    return "";
  return N == 1 ? Name.str() : (Name + Twine(N)).str();
}

// The type a buffer argument points to, from the loads and stores through it
// (as the AIR writer infers it). A pointee that is not a scalar or a short
// vector, or none at all, keeps the default description (float, 4 bytes).
static BufferType describeBuffer(Argument &Arg, const DataLayout &DL,
                                 StringSaver &Names) {
  BufferType BT;
  Type *Pointee = metal::PointeeTypeMap::inferFromUsage(&Arg);
  if (!Pointee)
    return BT;
  std::string Name = mslTypeName(Pointee);
  if (Name.empty())
    return BT;
  BT.Name = Names.save(Name);
  BT.Size = DL.getTypeAllocSize(Pointee);
  BT.Align = DL.getABITypeAlign(Pointee).value();
  return BT;
}

static Function *findDeclByPrefix(Module &M, StringRef Prefix) {
  for (Function &F : M)
    if (F.isDeclaration() && F.getName().starts_with(Prefix))
      return &F;
  return nullptr;
}

static bool airSystemValues(Module &M) {
  auto &Ctx = M.getContext();
  Type *I32 = Type::getInt32Ty(Ctx);
  Type *Vec3 = FixedVectorType::get(I32, 3);
  const DataLayout &DL = M.getDataLayout();
  BumpPtrAllocator Alloc;
  StringSaver Names(Alloc);
  auto Int = [&](uint64_t N) -> Metadata * {
    return ConstantAsMetadata::get(ConstantInt::get(I32, N));
  };
  auto Str = [&](StringRef S) -> Metadata * { return MDString::get(Ctx, S); };
  // How !air.kernel describes a system-value parameter and a buffer.
  auto SysValNode = [&](const SysValParam &SV, const Argument &A) {
    return MDNode::get(Ctx, {Int(A.getArgNo()), Str(SV.Name),
                             Str(air::ArgTypeName),
                             Str(SV.IsVector ? "uint3" : "uint"),
                             Str(air::ArgName), Str(airArgName(A))});
  };
  auto BufferNode = [&](unsigned ArgNo, unsigned Location, unsigned AS,
                        unsigned Size, unsigned Align, StringRef TypeName,
                        StringRef Name) {
    return MDNode::get(
        Ctx, {Int(ArgNo), Str(air::Buffer), Str(air::LocationIndex),
              Int(Location), Int(1), Str(AS == 2 ? air::Read : air::ReadWrite),
              Str(air::AddressSpace), Int(AS), Str(air::ArgTypeSize), Int(Size),
              Str(air::ArgTypeAlignSize), Int(Align), Str(air::ArgTypeName),
              Str(TypeName), Str(air::ArgName), Str(Name)});
  };

  bool Changed = false;
  // The system-value parameters added to each kernel. They, not argument
  // names, say which parameters are system values: a kernel's own argument
  // may be named tid.
  DenseMap<Function *, SmallVector<AddedSysVal, 4>> SysValArgs;

  // The system-value calls in each function.
  struct UsedSysVal {
    Function *F;
    const SysValParam *Info;
    SmallVector<CallInst *, 4> Calls;
  };
  SmallVector<UsedSysVal, 8> UsedSysVals;
  for (const SysValParam &SV : kSysVals) {
    Function *Decl = findDeclByPrefix(M, SV.Name);
    if (!Decl)
      continue;
    MapVector<Function *, SmallVector<CallInst *, 4>> Calls;
    for (User *U : Decl->users())
      if (auto *CI = dyn_cast<CallInst>(U))
        if (CI->getCalledFunction() == Decl)
          Calls[CI->getFunction()].push_back(CI);
    for (auto &[F, FCalls] : Calls) {
      // (Their names are the parameters'.)
      for (CallInst *CI : FCalls)
        CI->setName("");
      UsedSysVals.push_back({F, &SV, std::move(FCalls)});
    }
  }

  // Each function using a system value gets it as a parameter, from its
  // callers, up to the kernel's parameter (a pre-baked !air.kernel's when it
  // has one already).
  NamedMDNode *PreBaked = M.getNamedMetadata(air::KernelMD);
  auto KernelNode = [&](Function &F) -> MDNode * {
    if (PreBaked)
      for (MDNode *K : PreBaked->operands())
        if (K->getNumOperands() == 3 &&
            mdconst::dyn_extract_or_null<Function>(K->getOperand(0)) == &F)
          return K;
    return nullptr;
  };
  auto Existing = [&](Function &F, StringRef Key) -> Argument * {
    MDNode *K = KernelNode(F);
    auto *Args = K ? dyn_cast<MDNode>(K->getOperand(2)) : nullptr;
    if (!Args)
      return nullptr;
    for (const MDOperand &Op : Args->operands()) {
      auto *A = dyn_cast<MDNode>(Op);
      if (!A || A->getNumOperands() < 2)
        continue;
      auto *Tag = dyn_cast<MDString>(A->getOperand(1));
      auto *Idx = mdconst::dyn_extract_or_null<ConstantInt>(A->getOperand(0));
      if (Tag && Idx && Tag->getString() == Key &&
          Idx->getZExtValue() < F.arg_size())
        return F.getArg(Idx->getZExtValue());
    }
    return nullptr;
  };
  SmallVector<AIRKernelParamRequest, 8> Requests;
  for (const UsedSysVal &USV : UsedSysVals)
    Requests.push_back({USV.F, USV.Info->Name, USV.Info->IsVector ? Vec3 : I32,
                        USV.Info->ParamName});
  AIRKernelParams Params = addKernelParams(M, Requests, Existing);
  Changed |= !UsedSysVals.empty();

  // The parameters added to kernels, described in !air.kernel: by the code
  // below, or, pre-baked, here.
  for (auto &[F, Key, A] : Params.Added) {
    // (the keys are kSysVals' names)
    StringRef Role = Key;
    const SysValParam *Info = find_if(
        kSysVals, [&](const SysValParam &SV) { return SV.Name == Role; });
    SysValArgs[F].push_back({A->getArgNo(), Info});
    MDNode *K = KernelNode(*F);
    auto *Args = K ? dyn_cast<MDNode>(K->getOperand(2)) : nullptr;
    if (!Args)
      continue;
    SmallVector<Metadata *, 8> Ops(Args->operands());
    Ops.push_back(SysValNode(*Info, *A));
    K->replaceOperandWith(2, MDNode::get(Ctx, Ops));
  }

  for (UsedSysVal &USV : UsedSysVals) {
    Function *NewF = Params.get(USV.F);
    Argument *SysArg = Params.Args[NewF].lookup(USV.Info->Name);
    if (!USV.Info->IsVector) {
      for (CallInst *CI : USV.Calls) {
        CI->replaceAllUsesWith(SysArg);
        CI->eraseFromParent();
      }
      continue;
    }
    // The components, extracted at the entry only for the calls that return
    // an array (a vector result is the parameter itself, and its users'
    // extractions stay where the calls were).
    BasicBlock &EntryBB = NewF->getEntryBlock();
    Value *Components[3] = {};
    auto Component = [&](unsigned K) {
      if (!Components[K]) {
        static const char *const Dims[3] = {"_x", "_y", "_z"};
        IRBuilder<> B(&*EntryBB.getFirstInsertionPt());
        Components[K] =
            B.CreateExtractElement(SysArg, ConstantInt::get(I32, K),
                                   USV.Info->ParamName + Dims[K]);
      }
      return Components[K];
    };
    for (CallInst *CI : USV.Calls) {
      // The sysval call may return a <3 x i32> vector (extractelement
      // users) instead of the [3 x i32] array aggregate (extractvalue
      // users).  SysArg is the vector form, so it is the exact replacement;
      // the array reconstruction below would assert on a vector type.
      if (CI->getType()->isVectorTy()) {
        CI->replaceAllUsesWith(SysArg);
        CI->eraseFromParent();
        continue;
      }
      SmallVector<ExtractValueInst *, 4> Extracts;
      for (User *U : CI->users())
        if (auto *EV = dyn_cast<ExtractValueInst>(U))
          Extracts.push_back(EV);
      for (ExtractValueInst *EV : Extracts) {
        unsigned Idx = EV->getIndices()[0];
        EV->replaceAllUsesWith(Component(std::min(Idx, 2u)));
        EV->eraseFromParent();
      }
      // Any remaining users (e.g. a `freeze [3 x i32]` inserted by the
      // mid-end between the call and its extractvalue, or the call passed
      // around as a whole aggregate) must see the REAL system value, not
      // undef.  Reconstruct the [3 x i32] aggregate from Components and
      // replace the call with it.  Building it right before the call keeps
      // it dominating every use.  (Previously this RAUW'd undef, which
      // poisoned a freeze-separated extractvalue -> garbage div/rem inputs
      // for any kernel whose program-id / thread-position feeds integer
      // math; the freeze appears at -O2/-O3.)
      if (!CI->use_empty()) {
        IRBuilder<> B(CI);
        Value *Agg = UndefValue::get(CI->getType());
        for (unsigned K = 0; K < 3; ++K)
          Agg = B.CreateInsertValue(Agg, Component(K), {K});
        CI->replaceAllUsesWith(Agg);
      }
      CI->eraseFromParent();
    }
  }

  // Remove unused intrinsic declarations.
  for (const SysValParam &SV : kSysVals)
    if (auto *F = findDeclByPrefix(M, SV.Name); F && F->use_empty())
      F->eraseFromParent();

  // Emit !air.kernel metadata (always; skip if pre-baked).
  if (!PreBaked) {
    auto *KernelMD = M.getOrInsertNamedMetadata(air::KernelMD);
    // Kernels are the functions marked "air-kernel" when the module marks
    // any (as in AIRInlineNonKernel and AIRScalarArgsToConstantBuffers).
    bool HaveKernelAttr = moduleMarksKernels(M);

    for (Function &F : M) {
      if (F.isDeclaration())
        continue;
      if (HaveKernelAttr && !F.hasFnAttribute("air-kernel"))
        continue;
      if (any_of(F.users(), [&](const User *U) {
            auto *CB = dyn_cast<CallBase>(U);
            return CB && CB->getCalledFunction() == &F;
          }))
        continue;

      SmallVector<Metadata *, 16> ParamNodes;
      unsigned ArgIdx = 0;  // device/constant buffer location-index space
      unsigned TGIdx = 0;   // threadgroup buffers have their own index space
      auto *FTy = F.getFunctionType();

      bool HasArgBuf = false;
      if (auto *MAS = F.getMetadata("air.argbuf.member_as")) {
        HasArgBuf = true;
        // The argument buffer takes location 0; the other buffers follow it.
        ArgIdx = 1;
        unsigned PtrSize = DL.getPointerSize(/*AS=*/1);
        unsigned PtrAlign = PtrSize;
        SmallVector<Metadata *, 32> StructInfo;
        for (unsigned Fld = 0; Fld < MAS->getNumOperands(); ++Fld) {
          unsigned MemAS =
              mdconst::extract<ConstantInt>(MAS->getOperand(Fld))->getZExtValue();
          std::string MemName = utostr(Fld);
          StructInfo.append(
              {Int(Fld * PtrSize), Int(PtrSize), Int(0), Str("float"),
               Str(MemName), Str("air.indirect_argument"),
               BufferNode(Fld, Fld, MemAS, 4, 4, "float", MemName)});
        }
        MDNode *StructTypeInfo = MDNode::get(Ctx, StructInfo);
        unsigned BufSize = MAS->getNumOperands() * PtrSize;
        ParamNodes.push_back(MDNode::get(
            Ctx, {Int(0), Str(air::IndirectBuffer), Str("air.buffer_size"),
                  Int(BufSize), Str(air::LocationIndex), Int(0), Int(1),
                  Str(air::Read), Str(air::AddressSpace), Int(2),
                  Str("air.struct_type_info"), StructTypeInfo,
                  Str(air::ArgTypeSize), Int(BufSize),
                  Str(air::ArgTypeAlignSize), Int(PtrAlign),
                  Str(air::ArgTypeName), Str("argbuf"), Str(air::ArgName),
                  Str("argbuf")}));
      }

      // Buffer params: device AS=1, constant AS=2, threadgroup AS=3. Apple
      // tags all three as "air.buffer" but threadgroup args carry
      // air.address_space=3 and live in a separate location_index counter
      // (xcrun's reduce gives the 3rd buffer, a threadgroup arg, index 0).
      for (unsigned I = 0; I < FTy->getNumParams(); ++I) {
        if (HasArgBuf && I == 0)
          continue;
        Type *ParamTy = FTy->getParamType(I);
        if (!ParamTy->isPointerTy())
          continue;
        unsigned AS = cast<PointerType>(ParamTy)->getAddressSpace();
        if (AS != 1 && AS != 2 && AS != 3)
          continue;

        BufferType BT = describeBuffer(*F.getArg(I), DL, Names);
        StringRef ArgName = airArgName(*F.getArg(I));
        std::string Number;
        if (ArgName.empty()) {
          Number = utostr(I);
          ArgName = Number;
        }
        unsigned &LocIdx = (AS == 3) ? TGIdx : ArgIdx;
        // The lock table of emulated atomics (AIRLowerAtomicRMW) has a
        // location index of its own.
        bool LockTable = AS == 1 && ArgName == kAtomicLockTableName;
        ParamNodes.push_back(
            BufferNode(I, LockTable ? kAtomicLockTableIndex : LocIdx, AS,
                       BT.Size, BT.Align, BT.Name, ArgName));
        if (!LockTable)
          LocIdx++;
      }

      // System-value params, in parameter order.
      for (const AddedSysVal &SV : SysValArgs.lookup(&F))
        ParamNodes.push_back(SysValNode(*SV.Info, *F.getArg(SV.ArgNo)));

      auto *EmptyNode = MDNode::get(Ctx, {});
      auto *ParamsNode = MDNode::get(Ctx, ParamNodes);
      KernelMD->addOperand(
          MDNode::get(Ctx, {ValueAsMetadata::get(&F), EmptyNode, ParamsNode}));
    }

    Changed = true;
  }

  // Version metadata: air.version = (2, AIRMinor, 0). The minor is driven by
  // the target macOS major (OSmajor-8), derived from the module triple and
  // falling back to macOS 16 when absent. Empirically verified against Apple's
  // `xcrun metal -mmacosx-version-min=N`.
  auto AIRVer = metal::AIRVersion::fromTriple(M.getTargetTriple().str());

  // The canonical 8-arg device-atomic form (metal::_atomic arg) is only
  // accepted by the Metal compiler at air.version >= (2,9,0) / MSL 4.1. Bump
  // the version for modules that use it; a stale (2,8,0) stamp PSO-crashes the
  // compiler service. Other modules keep their target-derived version.
  unsigned AIRMinor = AIRVer.AIRMinor;
  unsigned MSLMajor = AIRVer.MSLMajor, MSLMinor = AIRVer.MSLMinor;
  if (auto *F = M.getFunction("air.atomic.global.cmpxchg.weak.i32"))
    if (F->getFunctionType()->getNumParams() == 8 && AIRMinor < 9) {
      AIRMinor = 9;
      MSLMajor = 4;
      MSLMinor = 1;
      // The target's own version cannot express the call, and a system
      // without MSL 4.1 rejects the module ("expecting 2.8").
      Ctx.diagnose(DiagnosticInfoGeneric(
          "air.atomic.global.cmpxchg.weak.i32 with memory flags needs AIR "
          "2.9 (MSL 4.1); raising air.version above the target's, so the "
          "library loads only on systems with MSL 4.1",
          DS_Warning));
    }

  auto *VerMD = M.getOrInsertNamedMetadata("air.version");
  if (VerMD->getNumOperands() == 0) {
    VerMD->addOperand(MDNode::get(
        Ctx, {Int(metal::AIRVersion::AIRMajor), Int(AIRMinor), Int(0)}));
    Changed = true;
  }

  // Language version metadata = ("Metal", MSLMajor, MSLMinor, 0). The MSL
  // version the target macOS supports: 13->3.0, 14->3.1, 15->3.2, 16->4.0.
  if (!M.getNamedMetadata("air.language_version")) {
    auto *LangMD = M.getOrInsertNamedMetadata("air.language_version");
    LangMD->addOperand(MDNode::get(
        Ctx, {Str("Metal"), Int(MSLMajor), Int(MSLMinor), Int(0)}));
    Changed = true;
  }

  // air.compile_options — Apple's `xcrun metal` always emits these three
  // top-level options. The stricter macOS 13/14/15 AIR driver rejects AIR
  // that lacks them ("Compiler encountered an internal error"); macOS 26 is
  // lenient. Empirically required for the older-OS path.
  if (!M.getNamedMetadata("air.compile_options")) {
    auto *OptsMD = M.getOrInsertNamedMetadata("air.compile_options");
    // Denormals kept where the module asks for IEEE f32 (air.ieee-fp32): with
    // denorms_disable the Metal compiler may treat a denormal as zero even
    // where the AIR only moves its bits.
    auto *IEEE = mdconst::extract_or_null<ConstantInt>(
        M.getModuleFlag("air.ieee-fp32"));
    OptsMD->addOperand(
        MDNode::get(Ctx, {Str(IEEE && !IEEE->isZero()
                                  ? "air.compile.denorms_enable"
                                  : "air.compile.denorms_disable")}));
    // Fast math (no NaNs or infinities, reassociation) unless the module asks
    // for IEEE math (the module flag air.precise-math, as a front end for a
    // language without fast math by default sets it): under fast math the
    // Metal compiler may fold the error-free transformations the AIR
    // emulations of directed rounding are made of.
    auto *Precise = mdconst::extract_or_null<ConstantInt>(
        M.getModuleFlag("air.precise-math"));
    OptsMD->addOperand(
        MDNode::get(Ctx, {Str(Precise && !Precise->isZero()
                                  ? "air.compile.fast_math_disable"
                                  : "air.compile.fast_math_enable")}));
    OptsMD->addOperand(
        MDNode::get(Ctx, {Str("air.compile.framebuffer_fetch_enable")}));
    Changed = true;
  }

  // Module flags: air.max_* limits.
  if (!M.getModuleFlag("air.max_device_buffers")) {
    static const std::pair<const char *, unsigned> Limits[] = {
        {"air.max_device_buffers", 31},      {"air.max_constant_buffers", 31},
        {"air.max_threadgroup_buffers", 31}, {"air.max_textures", 128},
        {"air.max_read_write_textures", 8},  {"air.max_samplers", 16},
    };
    for (auto [Name, Max] : Limits)
      M.addModuleFlag(Module::Max, Name, ConstantInt::get(I32, Max));
  }

  return Changed;
}

AIR_DEFINE_MODULE_PASS(AIRSystemValues, airSystemValues, "AIR System Values")
