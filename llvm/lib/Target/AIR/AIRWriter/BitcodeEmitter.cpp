//===- BitcodeEmitter.cpp - Metal v1 bitcode emitter ------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Top-level orchestrator for Metal v1 bitcode emission. Delegates to
// ValueEnumerator, TypeTableWriter, ConstantsWriter, MetadataWriter,
// and FunctionWriter.
//
//===----------------------------------------------------------------------===//

#include "BitcodeEmitter.h"
#include "AIRVerify.h"
#include "AIRVersion.h"
#include "AggregateScalarize.h"
#include "BitcodeEncoding.h"
#include "ConstantExprLower.h"
#include "CoopTensorLowering.h"
#include "LowerPointerVectors.h"
#include "LowerVectorSelect.h"
#include "MetadataWriter.h"
#include "NormalizeGEPs.h"
#include "PointerPointeeRepair.h"
#include "ValueEnumerator.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Bitcode/LLVMBitCodes.h"
#include "llvm/Bitstream/BitstreamWriter.h"
#include "llvm/IR/Attributes.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Module.h"
#include "llvm/MC/StringTableBuilder.h"
#include "llvm/Object/IRSymtab.h"
#include "llvm/Support/Allocator.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/raw_ostream.h"
#include <functional>
#include <map>

using namespace llvm;

namespace llvm {
namespace metal {

static bool isAtomicDeviceArg(Argument *Arg) {
  SmallVector<Value *, 8> Work{Arg};
  SmallPtrSet<Value *, 8> Seen;
  while (!Work.empty()) {
    Value *V = Work.pop_back_val();
    if (!Seen.insert(V).second)
      continue;
    for (User *U : V->users()) {
      if (auto *CI = dyn_cast<CallInst>(U)) {
        Function *Callee = CI->getCalledFunction();
        if (Callee && Callee->getName().starts_with("air.atomic.global.") &&
            CI->arg_size() > 0 && CI->getArgOperand(0) == V)
          return true;
        continue;
      }
      if (isa<BitCastInst, GetElementPtrInst, AddrSpaceCastInst>(U))
        Work.push_back(U);
    }
  }
  return false;
}

// The Metal name and the size (which is also the alignment) of a buffer's
// element type, for the types !air.kernel describes buffers of.
static std::optional<std::pair<StringRef, unsigned>>
bufferElementInfo(Type *T) {
  if (T->isBFloatTy())
    return {{"bfloat", 2}};
  if (T->isFloatTy())
    return {{"float", 4}};
  if (T->isHalfTy())
    return {{"half", 2}};
  if (T->isIntegerTy(8))
    return {{"char", 1}};
  if (T->isIntegerTy(16))
    return {{"short", 2}};
  if (T->isIntegerTy(32))
    return {{"int", 4}};
  return std::nullopt;
}

static void fixKernelArgMetadata(Module &M, const PointeeTypeMap &PTM) {
  auto &Ctx = M.getContext();
  auto *AirKernel = M.getNamedMetadata("air.kernel");
  if (!AirKernel)
    return;

  bool AllowAtomicStruct =
      AIRVersion::fromTriple(M.getTargetTriple().str()).OSMajor >= 16;
  auto *I32 = Type::getInt32Ty(Ctx);
  auto Int = [&](unsigned V) {
    return ValueAsMetadata::get(ConstantInt::get(I32, V));
  };

  for (const MDNode *KernelMD : AirKernel->operands()) {
    if (KernelMD->getNumOperands() < 3)
      continue;
    auto *ArgDescs = dyn_cast_or_null<MDNode>(KernelMD->getOperand(2));
    auto *Fn = mdconst::dyn_extract_or_null<Function>(KernelMD->getOperand(0));
    if (!ArgDescs || !Fn)
      continue;

    for (unsigned A = 0; A < ArgDescs->getNumOperands(); A++) {
      auto *ArgMD = dyn_cast_or_null<MDNode>(ArgDescs->getOperand(A));
      if (!ArgMD || ArgMD->getNumOperands() < 2)
        continue;

      bool IsBuffer =
          any_of(drop_begin(ArgMD->operands()), [](const MDOperand &Op) {
            auto *S = dyn_cast_or_null<MDString>(Op);
            return S && S->getString() == "air.buffer";
          });
      auto *IdxCI =
          mdconst::dyn_extract_or_null<ConstantInt>(ArgMD->getOperand(0));
      if (!IsBuffer || !IdxCI)
        continue;
      unsigned ArgIdx = IdxCI->getZExtValue();
      if (ArgIdx >= Fn->arg_size())
        continue;

      Argument *Arg = Fn->getArg(ArgIdx);
      if (!Arg->getType()->isPointerTy())
        continue;
      Type *Pointee = PTM.get(Arg);
      if (!Pointee)
        Pointee = PointeeTypeMap::inferFromUsage(Arg);

      if (!Pointee || Pointee->isFloatTy()) {
        for (auto *U : Arg->users()) {
          auto *BC = dyn_cast<BitCastInst>(U);
          if (!BC)
            continue;
          Type *BcTy = PTM.get(BC);
          if (!BcTy || BcTy->isFloatTy())
            BcTy = PointeeTypeMap::inferFromUsage(BC);
          if (BcTy && !BcTy->isFloatTy()) {
            Pointee = BcTy;
            break;
          }
        }
      }
      if (!Pointee)
        continue;
      auto Info = bufferElementInfo(Pointee);
      if (!Info)
        continue;
      auto [TypeName, TypeSize] = *Info;

      Metadata *StructTypeInfo = nullptr;
      if (AllowAtomicStruct && Pointee->isIntegerTy(32) &&
          isAtomicDeviceArg(Arg)) {
        TypeName = "metal::_atomic";
        StructTypeInfo =
            MDNode::get(Ctx, {Int(0), Int(4), Int(0), MDString::get(Ctx, "int"),
                              MDString::get(Ctx, "__s")});
      }

      // Rewrites the values of the keys that describe the element type.
      SmallVector<Metadata *, 16> NewOps;
      for (unsigned I = 0, N = ArgMD->getNumOperands(); I < N; I++) {
        Metadata *Op = ArgMD->getOperand(I);
        auto *Key = dyn_cast_or_null<MDString>(Op);
        StringRef K = Key && I + 1 < N ? Key->getString() : "";
        if (K == "air.struct_type_info") {
          I++;
          continue;
        }
        if (K == "air.arg_type_size" && StructTypeInfo) {
          NewOps.push_back(MDString::get(Ctx, "air.struct_type_info"));
          NewOps.push_back(StructTypeInfo);
        }
        NewOps.push_back(Op);
        if (K == "air.arg_type_name")
          NewOps.push_back(MDString::get(Ctx, TypeName));
        else if (K == "air.arg_type_size" || K == "air.arg_type_align_size")
          NewOps.push_back(Int(TypeSize));
        else
          continue;
        I++;
      }
      ArgDescs->replaceOperandWith(A, MDNode::get(Ctx, NewOps));
    }
  }
}

// The attribute kinds of the file, for those the writer makes itself (the rest
// are in airEnumAttrKind and airIntAttrKind).
enum : uint64_t {
  BK_NO_CAPTURE = 11,
  BK_NO_UNWIND = 18,
  BK_READ_ONLY = 21,
  BK_CONVERGENT = 43,
  BK_WRITEONLY = 52,
  BK_WILLRETURN = 61,
  BK_NOFREE = 62,
  BK_MUSTPROGRESS = 70,
};

static std::optional<uint64_t> airEnumAttrKind(Attribute::AttrKind K) {
  switch (K) {
  case Attribute::NoAlias:
    return 9;
  case Attribute::NoUnwind:
    return BK_NO_UNWIND;
  case Attribute::ReadNone:
    return 20;
  case Attribute::ReadOnly:
    return BK_READ_ONLY;
  case Attribute::NonNull:
    return 39;
  case Attribute::Convergent:
    return BK_CONVERGENT;
  case Attribute::WriteOnly:
    return BK_WRITEONLY;
  case Attribute::WillReturn:
    return BK_WILLRETURN;
  case Attribute::NoFree:
    return BK_NOFREE;
  case Attribute::NoSync:
    return 63;
  case Attribute::MustProgress:
    return BK_MUSTPROGRESS;
  default:
    return std::nullopt;
  }
}

static std::optional<uint64_t> airIntAttrKind(Attribute::AttrKind K) {
  switch (K) {
  case Attribute::Alignment:
    return 1;
  case Attribute::Dereferenceable:
    return 41;
  case Attribute::DereferenceableOrNull:
    return 42;
  default:
    return std::nullopt;
  }
}

// Appends Attr's encoding to Grp (if given): {0, kind} for an enum attribute,
// {1, kind, value} for an integer one. False if the file has no such kind.
static bool encodeAirAttr(const Attribute &Attr,
                          SmallVectorImpl<uint64_t> *Grp) {
  SmallVector<uint64_t, 3> Enc;
  if (Attr.isEnumAttribute()) {
    if (auto BK = airEnumAttrKind(Attr.getKindAsEnum()))
      Enc = {0, *BK};
  } else if (Attr.isIntAttribute()) {
    if (Attr.getKindAsEnum() == Attribute::Captures) {
      if (capturesNothing(Attr.getCaptureInfo()))
        Enc = {0, BK_NO_CAPTURE};
    } else if (auto BK = airIntAttrKind(Attr.getKindAsEnum())) {
      Enc = {1, *BK, Attr.getValueAsInt()};
    }
  }
  if (Grp)
    Grp->append(Enc);
  return !Enc.empty();
}

static bool hasAirAttrs(const AttributeSet &AS) {
  return any_of(AS, [](Attribute Attr) {
    return Attr.isStringAttribute() || encodeAirAttr(Attr, nullptr);
  });
}

// SIMD-group and quad functions and barriers are convergent: the result
// depends on which threads execute the call together. Without the
// attribute Metal's compiler merged identical calls from both sides of a
// divergent branch into one before it (air.simd_ballot of true gave the
// whole SIMD-group's mask in each branch: PTX activemask and vote in
// divergent code, found on an M2 Max).
static bool isConvergentAIRFunction(StringRef Name) {
  return Name.starts_with("air.simd_") || Name.starts_with("air.quad_") ||
         Name == "air.wg.barrier" || Name == "air.simdgroup.barrier";
}

std::vector<uint8_t> emitAIRBitcode(Module &M, PointeeTypeMap &PTM) {
  dropMetadataOutsideAIRKinds(M);
  // Metal's reader takes a broken module for an unreadable file or, when it
  // builds a pipeline, fails with "Failed to materializeAll".
  if (!AIRSkipDeviceChecks) {
    auto Violations =
        verifyAIR(M, AIRForm::Metal, /*FullVerifier=*/AIRVerifyWritten);
    if (!Violations.empty())
      reportDeviceRejection(Violations.front());
  }

  SmallVector<char, 0> Buf;

  {
    BitstreamWriter W(Buf);

    W.Emit('B', 8);
    W.Emit('C', 8);
    W.Emit(0xC0, 8);
    W.Emit(0xDE, 8);

    W.EnterSubblock(bitc::IDENTIFICATION_BLOCK_ID, 5);
    emitString(W, bitc::IDENTIFICATION_CODE_STRING, "AIRIR");
    {
      SmallVector<uint64_t, 1> V = {0};
      W.EmitRecord(bitc::IDENTIFICATION_CODE_EPOCH, V);
    }
    W.ExitBlock();

    retagTensorOpsExternallyDefined(M);
    scalarizeBoolVectorCasts(M);
    lowerVectorPointerToInt(M);
    lowerVectorSelects(M);
    removeRedundantBitcasts(M, PTM);

    normalizeGEPs(M, PTM);

    fixPhiIncomingTypes(M, PTM);
    fixMMAPointerSuffixMismatch(M, PTM);
    fixSelectPointerArms(M, PTM);
    scalarizeAggregateLoads(M, PTM);
    scalarizeAggregateStores(M, PTM);
    fixTensorRuntimeArgTypes(M, PTM);
    fixAccessTypeMismatch(M, PTM);
    fixAtomicPointerArgs(M, PTM);

    lowerConstantExprs(M);
    normalizeArrayGlobalGEPs(M);
    if (!AIRSkipPointerRepairs) {
      fixGlobalGEPBases(M, PTM);
      fixComparePointerTypes(M, PTM);
      fixMemIntrinsicPointers(M, PTM);
    }
    fixKernelArgMetadata(M, PTM);

    // METAL_DUMP_PREWRITE=1 prints the module as it is written to stderr; any
    // other value names the file to print it to.
    if (const char *PW = getenv("METAL_DUMP_PREWRITE")) {
      if (!PW[0] || !strcmp(PW, "1")) {
        M.print(errs(), nullptr);
      } else {
        std::error_code EC;
        raw_fd_ostream OS(PW, EC);
        if (!EC)
          M.print(OS, nullptr);
      }
    }

    ValueEnumerator E(M, PTM);

    W.EnterSubblock(bitc::MODULE_BLOCK_ID, 4);

    {
      SmallVector<uint64_t, 1> V = {1};
      W.EmitRecord(bitc::MODULE_CODE_VERSION, V);
    }

    struct GroupKey {
      unsigned ListIdx;
      AttributeSet AS;
    };
    struct GroupKeyInfo {
      static unsigned getHashValue(const GroupKey &K) {
        return hash_combine(K.ListIdx,
                            DenseMapInfo<AttributeSet>::getHashValue(K.AS));
      }
      static bool isEqual(const GroupKey &A, const GroupKey &B) {
        return A.ListIdx == B.ListIdx && A.AS == B.AS;
      }
    };

    // The attribute groups of the module's own attributes, in the order of
    // their IDs (from 1), ...
    DenseMap<GroupKey, unsigned, GroupKeyInfo> GroupID;
    SmallVector<GroupKey, 8> GroupOrder;
    auto getGroupID = [&](unsigned ListIdx, AttributeSet AS) -> unsigned {
      GroupKey K{ListIdx, AS};
      auto [It, New] = GroupID.try_emplace(K, GroupID.size() + 1);
      if (New)
        GroupOrder.push_back(K);
      return It->second;
    };

    // ... and those the writer makes for AIR's functions: the enum attributes
    // EnumKinds at Index (~0u: the function's own), with the IDs after them.
    struct SynthGroup {
      uint64_t Index;
      SmallVector<uint64_t, 6> EnumKinds;
    };
    SmallVector<std::pair<unsigned, SynthGroup>, 8> SynthGroups;
    auto addSynthGroup = [&](SynthGroup G) -> unsigned {
      unsigned ID = GroupID.size() + 1 + SynthGroups.size();
      SynthGroups.push_back({ID, std::move(G)});
      return ID;
    };

    // The attribute lists (each the IDs of its groups) and the list of each
    // function that has one, from 1.
    DenseMap<const Function *, unsigned> FnAttrListID;
    SmallVector<SmallVector<unsigned, 4>, 8> AttrLists;
    auto addAttrList = [&](const Function &F, SmallVector<unsigned, 4> Groups) {
      AttrLists.push_back(std::move(Groups));
      FnAttrListID[&F] = AttrLists.size();
    };
    DenseSet<const Function *> LocalUnnamedFns;

    bool HasMMALoad = any_of(M, [](const Function &F) {
      return F.getName().starts_with("air.simdgroup_matrix_8x8_load");
    });
    if (HasMMALoad) {
      GroupKey K{1, AttributeSet()};
      GroupID[K] = 1;
      GroupOrder.push_back(K);
    }

    for (auto &F : M) {
      if (F.isDeclaration())
        continue;
      AttributeList AL = F.getAttributes();
      SmallVector<unsigned, 4> GroupIDs;
      for (unsigned i = 0; i < F.arg_size(); i++)
        if (AttributeSet AS = AL.getParamAttrs(i); hasAirAttrs(AS))
          GroupIDs.push_back(getGroupID(i + 1, AS));
      if (AttributeSet RetAS = AL.getRetAttrs(); hasAirAttrs(RetAS))
        GroupIDs.push_back(getGroupID(0, RetAS));
      if (!GroupIDs.empty())
        addAttrList(F, std::move(GroupIDs));
    }

    for (auto &F : M)
      if (F.isDeclaration() && isConvergentAIRFunction(F.getName()))
        addAttrList(F, {addSynthGroup({~0u,
                                       {BK_CONVERGENT, BK_NO_UNWIND,
                                        BK_WILLRETURN}})});

    for (auto &F : M) {
      if (!F.isDeclaration())
        continue;
      StringRef Name = F.getName();
      if (!Name.starts_with("air.simdgroup_matrix_8x8_"))
        continue;
      bool IsLoad = Name.contains("_load");
      bool IsStore = Name.contains("_store");

      SynthGroup FnG{~0u, {BK_CONVERGENT, BK_MUSTPROGRESS}};
      if (IsLoad)
        FnG.EnumKinds.push_back(BK_NOFREE);
      FnG.EnumKinds.push_back(BK_NO_UNWIND);
      if (IsLoad)
        FnG.EnumKinds.push_back(BK_READ_ONLY);
      FnG.EnumKinds.push_back(BK_WILLRETURN);
      if (IsStore)
        FnG.EnumKinds.push_back(BK_WRITEONLY);
      SmallVector<unsigned, 4> GroupIDs = {addSynthGroup(std::move(FnG))};

      if (IsLoad || IsStore)
        GroupIDs.push_back(addSynthGroup(
            {IsStore ? 2u : 1u,
             {BK_NO_CAPTURE, IsStore ? BK_WRITEONLY : BK_READ_ONLY}}));

      addAttrList(F, std::move(GroupIDs));
      LocalUnnamedFns.insert(&F);
    }

    // A defined function making such calls, itself or in the functions it
    // calls, is convergent too: Metal's compiler must not merge or move its
    // calls across divergent branches either.
    {
      DenseMap<const Function *, bool> Convergent;
      std::function<bool(const Function &)> IsConvergent =
          [&](const Function &F) -> bool {
        if (F.isDeclaration())
          return isConvergentAIRFunction(F.getName()) ||
                 F.getName().starts_with("air.simdgroup_matrix_8x8_");
        if (auto It = Convergent.find(&F); It != Convergent.end())
          return It->second;
        Convergent[&F] = false; // (no recursion in AIR)
        bool C = false;
        for (const BasicBlock &BB : F)
          for (const Instruction &I : BB)
            if (auto *CB = dyn_cast<CallBase>(&I))
              if (const Function *Callee = CB->getCalledFunction())
                C = C || IsConvergent(*Callee);
        return Convergent[&F] = C;
      };
      for (auto &F : M) {
        bool Called = any_of(F.users(), [](const User *U) {
          return isa<CallBase>(U);
        });
        if (F.isDeclaration() || !Called || !IsConvergent(F))
          continue;
        unsigned GID = addSynthGroup({~0u, {BK_CONVERGENT}});
        auto It = FnAttrListID.find(&F);
        if (It != FnAttrListID.end())
          AttrLists[It->second - 1].push_back(GID);
        else
          addAttrList(F, {GID});
      }
    }

    if (!GroupID.empty() || !SynthGroups.empty()) {
      W.EnterSubblock(bitc::PARAMATTR_GROUP_BLOCK_ID, 4);
      for (auto &K : GroupOrder) {
        unsigned ID = GroupID.lookup(K);
        SmallVector<uint64_t, 16> Grp = {ID, K.ListIdx};
        auto AppendCStr = [&](StringRef Str) {
          for (char C : Str)
            Grp.push_back((unsigned char)C);
          Grp.push_back(0);
        };
        if (HasMMALoad && ID == 1 && K.AS.getNumAttributes() == 0)
          Grp.append({0, BK_NO_CAPTURE, 0, BK_READ_ONLY});
        for (Attribute Attr : K.AS) {
          if (!Attr.isStringAttribute()) {
            encodeAirAttr(Attr, &Grp);
            continue;
          }
          // (3: a key alone, 4: a key and a value, each NUL-terminated)
          StringRef Val = Attr.getValueAsString();
          Grp.push_back(Val.empty() ? 3 : 4);
          AppendCStr(Attr.getKindAsString());
          if (!Val.empty())
            AppendCStr(Val);
        }
        W.EmitRecord(bitc::PARAMATTR_GRP_CODE_ENTRY, Grp);
      }

      for (auto &[ID, G] : SynthGroups) {
        SmallVector<uint64_t, 16> Grp = {ID, G.Index};
        for (uint64_t Kind : G.EnumKinds)
          Grp.append({0, Kind});
        W.EmitRecord(bitc::PARAMATTR_GRP_CODE_ENTRY, Grp);
      }
      W.ExitBlock();

      W.EnterSubblock(bitc::PARAMATTR_BLOCK_ID, 4);
      if (HasMMALoad) {
        SmallVector<uint64_t, 2> List = {1};
        W.EmitRecord(bitc::PARAMATTR_CODE_ENTRY, List);
      }
      for (auto &AL : AttrLists)
        W.EmitRecord(bitc::PARAMATTR_CODE_ENTRY, AL);
      W.ExitBlock();
    }

    emitTypeBlock(W, E);

    {
      std::string T = M.getTargetTriple().str();
      if (T.empty() || T == "air")
        T = AIRVersion::fromTriple(T).tripleString();
      emitString(W, bitc::MODULE_CODE_TRIPLE, T);
    }
    {
      StringRef DLStr = M.getDataLayoutStr();
      emitString(W, bitc::MODULE_CODE_DATALAYOUT,
                 !DLStr.empty()
                     ? DLStr
                     : "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64"
                       "-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32"
                       "-v48:64:64-v64:64:64-v96:128:128-v128:128:128"
                       "-v192:256:256-v256:256:256-v512:512:512"
                       "-v1024:1024:1024-n8:16:32");
    }

    if (!M.getSourceFileName().empty())
      emitString(W, bitc::MODULE_CODE_SOURCE_FILENAME, M.getSourceFileName());

    // Every section name, in the order of the first global of each; a
    // global's section is its name's index from 1 (0: none).
    std::map<std::string, unsigned> SectionMap;
    auto sectionIndex = [&](StringRef Sec) -> unsigned {
      if (Sec.empty())
        return 0;
      unsigned &Entry = SectionMap[std::string(Sec)];
      if (!Entry) {
        emitString(W, bitc::MODULE_CODE_SECTIONNAME, Sec);
        Entry = SectionMap.size();
      }
      return Entry;
    };
    for (auto *V : E.globalValues)
      sectionIndex(cast<GlobalObject>(V)->getSection());

    for (auto *V : E.globalValues) {
      if (auto *G = dyn_cast<GlobalVariable>(V)) {
        // (an initializer that is the address of a global is that global's value)
        const Constant *Init = G->hasInitializer() ? G->getInitializer() : nullptr;
        SmallVector<uint64_t, 14> Ops = {
            E.globalPtrTypeIdx(G),
            G->isConstant(),
            !Init                     ? 0
            : isa<GlobalValue>(Init) ? E.globalIdx(Init) + 1
                                     : E.moduleConstIdx(Init) + 1,
            encodeLinkage(G->getLinkage()),
            G->getAlign() ? Log2_32(G->getAlign()->value()) + 1 : 0,
            sectionIndex(G->getSection()),
            0,
            0,
            G->hasGlobalUnnamedAddr(),
            G->isExternallyInitialized(),
            0,
            0,
            G->getAddressSpace(),
            0};
        W.EmitRecord(bitc::MODULE_CODE_GLOBALVAR, Ops);
      } else if (auto *Fn = dyn_cast<Function>(V)) {
        auto It = FnAttrListID.find(Fn);
        unsigned ListID =
            It != FnAttrListID.end() ? It->second + (HasMMALoad ? 1 : 0) : 0;
        SmallVector<uint64_t, 17> Ops = {
            E.functionTypeIdx(Fn),
            Fn->getCallingConv(),
            Fn->isDeclaration(),
            encodeLinkage(Fn->getLinkage()),
            ListID,
            0,
            sectionIndex(Fn->getSection()),
            0,
            0,
            LocalUnnamedFns.contains(Fn) ? 2u : 0u};
        Ops.append(6, 0);
        Ops.push_back(Fn->getAddressSpace());
        W.EmitRecord(bitc::MODULE_CODE_FUNCTION, Ops);
      }
    }

    emitConstantsBlock(W, E, E.moduleConstants, 5);
    emitMetadataKindBlock(W);

    MetadataEnumerator MDEnum;
    MDEnum.collect(M, E);
    emitMetadataBlock(W, M, E, MDEnum);
    emitOperandBundleTagsBlock(W);
    emitSinglethreadBlock(W);

    for (auto *V : E.globalValues)
      if (auto *F = dyn_cast<Function>(V))
        if (!F->isDeclaration())
          emitFunctionBlock(W, *F, E, MDEnum);

    W.EnterSubblock(bitc::VALUE_SYMTAB_BLOCK_ID, 4);
    for (unsigned I = 0; I < E.globalValues.size(); I++)
      if (E.globalValues[I]->hasName())
        emitString(W, bitc::VST_CODE_ENTRY, E.globalValues[I]->getName(),
                   /*Prefix=*/I);
    W.ExitBlock();

    W.ExitBlock();

    bool HasExternallyDefined =
        any_of(M.global_objects(), [](const GlobalObject &GO) {
          return GO.getSection() == kExternallyDefinedSection;
        });
    if (HasExternallyDefined) {
      SmallVector<char, 0> Symtab;
      StringTableBuilder StrtabBuilder(StringTableBuilder::RAW);
      BumpPtrAllocator Alloc;
      Module *Mods[] = {&M};
      if (!irsymtab::build(Mods, Symtab, StrtabBuilder, Alloc)) {
        StrtabBuilder.finalizeInOrder();
        std::vector<char> Strtab(StrtabBuilder.getSize());
        StrtabBuilder.write((uint8_t *)Strtab.data());

        auto emitBlob = [&](unsigned Block, unsigned Record, StringRef Blob) {
          W.EnterSubblock(Block, 3);
          auto Abbv = std::make_shared<BitCodeAbbrev>();
          Abbv->Add(BitCodeAbbrevOp(Record));
          Abbv->Add(BitCodeAbbrevOp(BitCodeAbbrevOp::Blob));
          unsigned AbbrevNo = W.EmitAbbrev(std::move(Abbv));
          W.EmitRecordWithBlob(AbbrevNo, ArrayRef<uint64_t>{Record}, Blob);
          W.ExitBlock();
        };
        emitBlob(bitc::SYMTAB_BLOCK_ID, bitc::SYMTAB_BLOB,
                 {Symtab.data(), Symtab.size()});
        emitBlob(bitc::STRTAB_BLOCK_ID, bitc::STRTAB_BLOB,
                 {Strtab.data(), Strtab.size()});
      }
    }
  }

  std::vector<uint8_t> Bytes(Buf.begin(), Buf.end());
  if (AIRVerifyWritten)
    if (std::string Problem = verifyAIRBitcode(Bytes); !Problem.empty())
      reportDeviceRejection(Problem);
  return Bytes;
}

} // namespace metal
} // namespace llvm
