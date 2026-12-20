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
#include "AggregateScalarize.h"
#include "BitcodeEncoding.h"
#include "ConstantExprLower.h"
#include "CoopTensorLowering.h"
#include "LowerPointerVectors.h"
#include "LowerVectorSelect.h"
#include "MetadataWriter.h"
#include "AIRVerify.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/IR/Verifier.h"
#include "AIRConstraints.h"
#include "AIRVersion.h"
#include "NormalizeGEPs.h"
#include "PointerPointeeRepair.h"
#include "PointerRepairUtil.h"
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
      if (isa<BitCastInst>(U) || isa<GetElementPtrInst>(U) ||
          isa<AddrSpaceCastInst>(U))
        Work.push_back(U);
    }
  }
  return false;
}

static void fixKernelArgMetadata(Module &M, const PointeeTypeMap &PTM) {
  auto &Ctx = M.getContext();
  auto *AirKernel = M.getNamedMetadata("air.kernel");
  if (!AirKernel)
    return;

  bool AllowAtomicStruct =
      AIRVersion::fromTriple(M.getTargetTriple().str()).OSMajor >= 16;

  for (unsigned K = 0; K < AirKernel->getNumOperands(); K++) {
    auto *KernelMD = AirKernel->getOperand(K);
    if (KernelMD->getNumOperands() < 3)
      continue;

    auto *ArgDescs = dyn_cast_or_null<MDNode>(KernelMD->getOperand(2));
    if (!ArgDescs)
      continue;

    auto *FnVAM = dyn_cast_or_null<ValueAsMetadata>(KernelMD->getOperand(0));
    if (!FnVAM)
      continue;
    auto *Fn = dyn_cast<Function>(FnVAM->getValue());
    if (!Fn)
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
      if (!IsBuffer)
        continue;

      auto *IdxVAM = dyn_cast_or_null<ValueAsMetadata>(ArgMD->getOperand(0));
      if (!IdxVAM)
        continue;
      auto *IdxCI = dyn_cast<ConstantInt>(IdxVAM->getValue());
      if (!IdxCI)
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
          if (auto *BC = dyn_cast<BitCastInst>(U)) {
            if (auto *Ty = PTM.get(BC)) {
              if (!Ty->isFloatTy()) {
                Pointee = Ty;
                break;
              }
            }
            Type *BcTy = PointeeTypeMap::inferFromUsage(BC);
            if (BcTy && !BcTy->isFloatTy()) {
              Pointee = BcTy;
              break;
            }
          }
        }
      }
      if (!Pointee)
        continue;

      // (each of these types is aligned to its size)
      StringRef TypeName;
      unsigned TypeSize = 0;
      if (Pointee->isBFloatTy()) {
        TypeName = "bfloat";
        TypeSize = 2;
      } else if (Pointee->isFloatTy()) {
        TypeName = "float";
        TypeSize = 4;
      } else if (Pointee->isHalfTy()) {
        TypeName = "half";
        TypeSize = 2;
      } else if (Pointee->isIntegerTy(8)) {
        TypeName = "char";
        TypeSize = 1;
      } else if (Pointee->isIntegerTy(16)) {
        TypeName = "short";
        TypeSize = 2;
      } else if (Pointee->isIntegerTy(32)) {
        TypeName = "int";
        TypeSize = 4;
      } else {
        continue;
      }

      bool IsAtomic = AllowAtomicStruct && Pointee->isIntegerTy(32) &&
                      isAtomicDeviceArg(Arg);
      Metadata *StructTypeInfo = nullptr;
      if (IsAtomic) {
        TypeName = "metal::_atomic";
        auto *I32 = Type::getInt32Ty(Ctx);
        StructTypeInfo = MDNode::get(
            Ctx, {ValueAsMetadata::get(ConstantInt::get(I32, 0)),
                  ValueAsMetadata::get(ConstantInt::get(I32, 4)),
                  ValueAsMetadata::get(ConstantInt::get(I32, 0)),
                  MDString::get(Ctx, "int"), MDString::get(Ctx, "__s")});
      }

      // Each key that has a value after it gets its value replaced; a struct
      // type info goes, and the new one comes in before the type size.
      SmallVector<Metadata *, 16> NewOps;
      for (unsigned I = 0; I < ArgMD->getNumOperands(); I++) {
        Metadata *Op = ArgMD->getOperand(I);
        auto *KeyS = I + 1 < ArgMD->getNumOperands()
                         ? dyn_cast_or_null<MDString>(Op)
                         : nullptr;
        StringRef Key = KeyS ? KeyS->getString() : StringRef();
        if (Key == "air.struct_type_info") {
          I++;
          continue;
        }
        if (Key == "air.arg_type_size" && StructTypeInfo) {
          NewOps.push_back(MDString::get(Ctx, "air.struct_type_info"));
          NewOps.push_back(StructTypeInfo);
        }
        NewOps.push_back(Op);
        if (Key == "air.arg_type_name") {
          NewOps.push_back(MDString::get(Ctx, TypeName));
          I++;
        } else if (Key == "air.arg_type_size" ||
                   Key == "air.arg_type_align_size") {
          NewOps.push_back(ValueAsMetadata::get(
              ConstantInt::get(Type::getInt32Ty(Ctx), TypeSize)));
          I++;
        }
      }
      auto *NewArgMD = MDNode::get(Ctx, NewOps);
      ArgDescs->replaceOperandWith(A, NewArgMD);
    }
  }
}

static std::optional<uint64_t> airEnumAttrKind(Attribute::AttrKind K) {
  switch (K) {
  case Attribute::NoAlias:
    return 9;
  case Attribute::NoUnwind:
    return 18;
  case Attribute::ReadNone:
    return 20;
  case Attribute::ReadOnly:
    return 21;
  case Attribute::NonNull:
    return 39;
  case Attribute::Convergent:
    return 43;
  case Attribute::WriteOnly:
    return 52;
  case Attribute::WillReturn:
    return 61;
  case Attribute::NoFree:
    return 62;
  case Attribute::NoSync:
    return 63;
  case Attribute::MustProgress:
    return 70;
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

static bool encodeAirAttr(const Attribute &Attr,
                          SmallVectorImpl<uint64_t> *Grp) {
  if (Attr.isEnumAttribute()) {
    if (auto BK = airEnumAttrKind(Attr.getKindAsEnum())) {
      if (Grp) {
        Grp->push_back(0);
        Grp->push_back(*BK);
      }
      return true;
    }
    return false;
  }
  if (Attr.isIntAttribute()) {
    if (Attr.getKindAsEnum() == Attribute::Captures) {
      if (!capturesNothing(Attr.getCaptureInfo()))
        return false;
      if (Grp) {
        Grp->push_back(0);
        Grp->push_back(11);
      }
      return true;
    }
    if (auto BK = airIntAttrKind(Attr.getKindAsEnum())) {
      if (Grp) {
        Grp->push_back(1);
        Grp->push_back(*BK);
        Grp->push_back(Attr.getValueAsInt());
      }
      return true;
    }
    return false;
  }
  return false;
}

static bool hasAirAttrs(const AttributeSet &AS) {
  return any_of(AS, [](Attribute Attr) {
    return Attr.isStringAttribute() || encodeAirAttr(Attr, nullptr);
  });
}

// The declarations whose calls depend on which threads execute them together
// (the simdgroup matrix functions, convergent too, get their own attributes).
static bool isThreadGroupIntrinsicName(StringRef Name) {
  return Name.starts_with("air.simd_") || Name.starts_with("air.quad_") ||
         Name == "air.wg.barrier" || Name == "air.simdgroup.barrier";
}

void emitTypeBlock(BitstreamWriter &W, ValueEnumerator &E);
void emitConstantsBlock(
    BitstreamWriter &W, ValueEnumerator &E,
    ArrayRef<const Constant *> Constants, unsigned CodeSize,
    const DenseMap<const Constant *, unsigned> *PoisonPtrTypeIdx = nullptr);
void emitMetadataKindBlock(BitstreamWriter &W);
void emitMetadataBlock(BitstreamWriter &W, Module &M, ValueEnumerator &E,
                       MetadataEnumerator &MD);
void emitOperandBundleTagsBlock(BitstreamWriter &W);
void emitSinglethreadBlock(BitstreamWriter &W);
void emitFunctionBlock(BitstreamWriter &W, const Function &F,
                       ValueEnumerator &E, const MetadataEnumerator &MD);

/// The bitcode magic and the identification block.
static void emitHeader(BitstreamWriter &W) {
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
}

/// The repairs and lowerings of M that the writer needs (and the module
/// dumped where METAL_DUMP_PREWRITE asks).
static void prepareModule(Module &M, PointeeTypeMap &PTM) {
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

  if (const char *pw = getenv("METAL_DUMP_PREWRITE")) {

    if (pw[0] && strcmp(pw, "1") != 0) {
      std::error_code EC;
      llvm::raw_fd_ostream os(pw, EC);
      if (!EC)
        M.print(os, nullptr);
    } else {
      M.print(llvm::errs(), nullptr);
    }
  }
}

namespace {

struct GroupKey {
  unsigned ListIdx;
  AttributeSet AS;
  bool operator==(const GroupKey &O) const {
    return ListIdx == O.ListIdx && AS == O.AS;
  }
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
struct SynthGroup {
  uint64_t Index;
  SmallVector<uint64_t, 6> EnumKinds;
};

/// The attribute groups and lists of the module block: the parameter and
/// return attributes of the definitions, and the function attributes the
/// writer adds to declarations and convergent definitions.
class AttributeTables {
public:
  DenseMap<GroupKey, unsigned, GroupKeyInfo> GroupID;
  SmallVector<GroupKey, 8> GroupOrder;
  DenseMap<const Function *, unsigned> FnAttrListID;
  SmallVector<SmallVector<unsigned, 4>, 8> AttrLists;
  SmallVector<std::pair<unsigned, SynthGroup>, 8> SynthGroups;
  DenseSet<const Function *> LocalUnnamedFns;
  bool HasMMALoad = false;

  /// Collects the groups and lists of M.
  void collect(Module &M);
  /// The parameter attribute group and parameter attribute blocks.
  void emit(BitstreamWriter &W);

private:
  unsigned getGroupID(unsigned ListIdx, AttributeSet AS) {
    GroupKey K{ListIdx, AS};
    auto It = GroupID.find(K);
    if (It != GroupID.end())
      return It->second;
    unsigned ID = GroupID.size() + 1;
    GroupID[K] = ID;
    GroupOrder.push_back(K);
    return ID;
  }
  void addAttrList(const Function &F, SmallVector<unsigned, 4> Groups) {
    AttrLists.push_back(std::move(Groups));
    FnAttrListID[&F] = AttrLists.size();
  }
  unsigned addSynthGroup(SynthGroup G) {
    unsigned ID = GroupID.size() + 1 + SynthGroups.size();
    SynthGroups.push_back({ID, std::move(G)});
    return ID;
  }
  /// The groups of the definitions' parameter and return attributes.
  void collectParamGroups(Module &M);
  /// convergent on the declarations of thread group functions.
  void addThreadGroupAttrs(Module &M);
  /// The attributes of the simdgroup matrix declarations.
  void addMatrixAttrs(Module &M);
  /// convergent on the called definitions that make convergent calls.
  void addConvergentCallers(Module &M);
};

} // namespace

void AttributeTables::collect(Module &M) {
  HasMMALoad = any_of(M, [](const Function &F) {
    return F.getName().starts_with("air.simdgroup_matrix_8x8_load");
  });
  if (HasMMALoad) {

    GroupKey K{1, AttributeSet()};
    GroupID[K] = 1;
    GroupOrder.push_back(K);
  }
  collectParamGroups(M);
  addThreadGroupAttrs(M);
  addMatrixAttrs(M);
  addConvergentCallers(M);
}

void AttributeTables::collectParamGroups(Module &M) {
  for (auto &F : M) {
    if (F.isDeclaration())
      continue;
    AttributeList AL = F.getAttributes();
    SmallVector<unsigned, 4> GroupIDs;
    for (unsigned i = 0; i < F.arg_size(); i++) {
      AttributeSet AS = AL.getParamAttrs(i);
      if (!AS.hasAttributes() || !hasAirAttrs(AS))
        continue;
      GroupIDs.push_back(getGroupID(i + 1, AS));
    }
    AttributeSet RetAS = AL.getRetAttrs();
    if (RetAS.hasAttributes() && hasAirAttrs(RetAS))
      GroupIDs.push_back(getGroupID(0, RetAS));
    if (!GroupIDs.empty())
      addAttrList(F, std::move(GroupIDs));
  }
}

void AttributeTables::addThreadGroupAttrs(Module &M) {
  // SIMD-group and quad functions and barriers are convergent: the result
  // depends on which threads execute the call together. Without the
  // attribute Metal's compiler merged identical calls from both sides of a
  // divergent branch into one before it (air.simd_ballot of true gave the
  // whole SIMD-group's mask in each branch: PTX activemask and vote in
  // divergent code, found on an M2 Max).
  for (auto &F : M) {
    if (!F.isDeclaration())
      continue;
    if (!isThreadGroupIntrinsicName(F.getName()))
      continue;
    SynthGroup FnG;
    FnG.Index = ~0u;
    FnG.EnumKinds.push_back(BK_CONVERGENT);
    FnG.EnumKinds.push_back(BK_NO_UNWIND);
    FnG.EnumKinds.push_back(BK_WILLRETURN);
    addAttrList(F, {addSynthGroup(std::move(FnG))});
  }
}

void AttributeTables::addMatrixAttrs(Module &M) {
  for (auto &F : M) {
    if (!F.isDeclaration())
      continue;
    StringRef Name = F.getName();
    if (!Name.starts_with("air.simdgroup_matrix_8x8_"))
      continue;
    bool IsLoad = Name.contains("_load");
    bool IsStore = Name.contains("_store");

    SynthGroup FnG;
    FnG.Index = ~0u;
    FnG.EnumKinds.push_back(BK_CONVERGENT);
    FnG.EnumKinds.push_back(BK_MUSTPROGRESS);
    if (IsLoad)
      FnG.EnumKinds.push_back(BK_NOFREE);
    FnG.EnumKinds.push_back(BK_NO_UNWIND);
    if (IsLoad)
      FnG.EnumKinds.push_back(BK_READ_ONLY);
    FnG.EnumKinds.push_back(BK_WILLRETURN);
    if (IsStore)
      FnG.EnumKinds.push_back(BK_WRITEONLY);
    unsigned FnGID = addSynthGroup(std::move(FnG));

    SmallVector<unsigned, 4> GroupIDs;
    GroupIDs.push_back(FnGID);

    if (IsLoad || IsStore) {
      SynthGroup PG;
      PG.Index = IsStore ? 2u : 1u;
      PG.EnumKinds.push_back(BK_NO_CAPTURE);
      PG.EnumKinds.push_back(IsStore ? BK_WRITEONLY : BK_READ_ONLY);
      GroupIDs.push_back(addSynthGroup(std::move(PG)));
    }

    addAttrList(F, std::move(GroupIDs));
    LocalUnnamedFns.insert(&F);
  }
}

void AttributeTables::addConvergentCallers(Module &M) {
  // A defined function making such calls, itself or in the functions it
  // calls, is convergent too: Metal's compiler must not merge or move its
  // calls across divergent branches either.
  DenseMap<const Function *, bool> Convergent;
  std::function<bool(const Function &)> IsConvergent =
      [&](const Function &F) -> bool {
    if (F.isDeclaration())
      return isThreadGroupIntrinsicName(F.getName()) ||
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
    bool Called =
        any_of(F.users(), [](const User *U) { return isa<CallBase>(U); });
    if (F.isDeclaration() || !Called || !IsConvergent(F))
      continue;
    SynthGroup FnG;
    FnG.Index = ~0u;
    FnG.EnumKinds.push_back(BK_CONVERGENT);
    unsigned GID = addSynthGroup(std::move(FnG));
    auto It = FnAttrListID.find(&F);
    if (It != FnAttrListID.end())
      AttrLists[It->second - 1].push_back(GID);
    else
      addAttrList(F, {GID});
  }
}

void AttributeTables::emit(BitstreamWriter &W) {
  if (!GroupID.empty() || !SynthGroups.empty()) {
    W.EnterSubblock(bitc::PARAMATTR_GROUP_BLOCK_ID, 4);
    for (auto &K : GroupOrder) {
      unsigned ID = GroupID.lookup(K);
      SmallVector<uint64_t, 16> Grp;
      Grp.push_back(ID);
      Grp.push_back(K.ListIdx);
      if (HasMMALoad && ID == 1 && K.AS.getNumAttributes() == 0) {

        Grp.push_back(0);
        Grp.push_back(11);
        Grp.push_back(0);
        Grp.push_back(21);
      } else {
        for (Attribute Attr : K.AS) {
          if (Attr.isStringAttribute()) {
            StringRef Key = Attr.getKindAsString();
            StringRef Val = Attr.getValueAsString();

            Grp.push_back(Val.empty() ? 3 : 4);
            for (char C : Key)
              Grp.push_back((unsigned char)C);
            Grp.push_back(0);
            if (!Val.empty()) {
              for (char C : Val)
                Grp.push_back((unsigned char)C);
              Grp.push_back(0);
            }
          } else {
            encodeAirAttr(Attr, &Grp);
          }
        }
      }
      W.EmitRecord(bitc::PARAMATTR_GRP_CODE_ENTRY, Grp);
    }

    for (auto &IDG : SynthGroups) {
      SmallVector<uint64_t, 16> Grp;
      Grp.push_back(IDG.first);
      Grp.push_back(IDG.second.Index);
      for (uint64_t Kind : IDG.second.EnumKinds) {
        Grp.push_back(0);
        Grp.push_back(Kind);
      }
      W.EmitRecord(bitc::PARAMATTR_GRP_CODE_ENTRY, Grp);
    }
    W.ExitBlock();

    W.EnterSubblock(bitc::PARAMATTR_BLOCK_ID, 4);
    if (HasMMALoad) {
      SmallVector<uint64_t, 2> List;
      List.push_back(1);
      W.EmitRecord(2, List);
    }
    for (auto &AL : AttrLists) {
      SmallVector<uint64_t, 8> List(AL.begin(), AL.end());
      W.EmitRecord(2, List);
    }
    W.ExitBlock();
  }
}

/// The module's triple, data layout and source file name.
static void emitModuleInfo(BitstreamWriter &W, Module &M) {
  {
    std::string T = M.getTargetTriple().str();
    if (T.empty() || T == "air")
      T = AIRVersion::fromTriple(M.getTargetTriple().str()).tripleString();
    emitString(W, bitc::MODULE_CODE_TRIPLE, T);
  }
  {
    auto DLStr = M.getDataLayoutStr();
    if (!DLStr.empty()) {
      emitString(W, bitc::MODULE_CODE_DATALAYOUT, DLStr);
    } else {
      emitString(W, bitc::MODULE_CODE_DATALAYOUT,
                 "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64"
                 "-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32"
                 "-v48:64:64-v64:64:64-v96:128:128-v128:128:128"
                 "-v192:256:256-v256:256:256-v512:512:512"
                 "-v1024:1024:1024-n8:16:32");
    }
  }

  if (!M.getSourceFileName().empty())
    emitString(W, bitc::MODULE_CODE_SOURCE_FILENAME, M.getSourceFileName());
}

/// The section names and the records of the global variables and
/// functions.
static void emitGlobalRecords(BitstreamWriter &W, ValueEnumerator &E,
                              const AttributeTables &Attrs) {
  const DenseMap<const Function *, unsigned> &FnAttrListID = Attrs.FnAttrListID;
  bool HasMMALoad = Attrs.HasMMALoad;
  const DenseSet<const Function *> &LocalUnnamedFns = Attrs.LocalUnnamedFns;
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
    if (isa<GlobalVariable>(V) || isa<Function>(V))
      sectionIndex(cast<GlobalObject>(V)->getSection());

  for (auto *V : E.globalValues) {
    if (auto *G = dyn_cast<GlobalVariable>(V)) {
      SmallVector<uint64_t, 14> Ops;
      Ops.push_back(E.globalPtrTypeIdx(G));
      Ops.push_back(G->isConstant() ? 1 : 0);
      // (an initializer that is the address of a global is that global's value)
      const Constant *Init =
          G->hasInitializer() ? G->getInitializer() : nullptr;
      Ops.push_back(!Init                    ? 0
                    : isa<GlobalValue>(Init) ? E.globalIdx(Init) + 1
                                             : E.moduleConstIdx(Init) + 1);
      Ops.push_back(encodeLinkage(G->getLinkage()));
      Ops.push_back(G->getAlign() ? Log2_32(G->getAlign()->value()) + 1 : 0);
      Ops.push_back(sectionIndex(G->getSection()));
      for (int J = 0; J < 2; J++)
        Ops.push_back(0);
      Ops.push_back(G->hasGlobalUnnamedAddr() ? 1 : 0);
      Ops.push_back(G->isExternallyInitialized() ? 1 : 0);
      Ops.push_back(0);
      Ops.push_back(0);
      Ops.push_back(G->getAddressSpace());
      Ops.push_back(0);
      W.EmitRecord(bitc::MODULE_CODE_GLOBALVAR, Ops);
    } else if (auto *Fn = dyn_cast<Function>(V)) {
      SmallVector<uint64_t, 17> Ops;
      Ops.push_back(E.functionTypeIdx(Fn));
      Ops.push_back(Fn->getCallingConv());
      Ops.push_back(Fn->isDeclaration() ? 1 : 0);
      Ops.push_back(encodeLinkage(Fn->getLinkage()));

      unsigned ListID = 0;
      auto It = FnAttrListID.find(Fn);
      if (It != FnAttrListID.end())
        ListID = It->second + (HasMMALoad ? 1 : 0);
      Ops.push_back(ListID);
      Ops.push_back(0);

      Ops.push_back(sectionIndex(Fn->getSection()));
      Ops.push_back(0);
      Ops.push_back(0);
      Ops.push_back(LocalUnnamedFns.contains(Fn) ? 2u : 0u);
      for (int J = 10; J < 16; J++)
        Ops.push_back(0);
      Ops.push_back(Fn->getAddressSpace());
      W.EmitRecord(bitc::MODULE_CODE_FUNCTION, Ops);
    }
  }
}

/// The module's value symbol table.
static void emitValueSymtab(BitstreamWriter &W, ValueEnumerator &E) {
  W.EnterSubblock(bitc::VALUE_SYMTAB_BLOCK_ID, 4);
  for (unsigned I = 0; I < E.globalValues.size(); I++) {
    if (!E.globalValues[I]->hasName())
      continue;
    SmallVector<uint64_t, 32> NV;
    NV.push_back(I);
    for (char C : E.globalValues[I]->getName())
      NV.push_back((uint64_t)(unsigned char)C);
    W.EmitRecord(bitc::VST_CODE_ENTRY, NV);
  }
  W.ExitBlock();
}

/// The symbol and string tables of a module with externally defined
/// globals.
static void emitSymtabBlobs(BitstreamWriter &W, Module &M) {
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

std::vector<uint8_t> emitAIRBitcode(Module &M, PointeeTypeMap &PTM) {
  // Metal's reader takes a broken module for an unreadable file or, when it
  // builds a pipeline, fails with "Failed to materializeAll".
  dropMetadataOutsideAIRKinds(M);
  // Metal's reader takes a broken module for an unreadable file or, when it
  // builds a pipeline, fails with "Failed to materializeAll".
  if (!AIRSkipDeviceChecks) {
    auto Violations =
        verifyAIR(M, AIRForm::Metal, /*FullVerifier=*/AIRVerifyWritten);
    if (!Violations.empty())
      report_fatal_error(
          Twine("AIRWriter: the device would reject this library: ") +
              Violations.front(),
          /*gen_crash_diag=*/false);
  }

  SmallVector<char, 0> Buf;

  {
    BitstreamWriter W(Buf);

    emitHeader(W);
    prepareModule(M, PTM);

    ValueEnumerator E(M, PTM);

    W.EnterSubblock(bitc::MODULE_BLOCK_ID, 4);

    {
      SmallVector<uint64_t, 1> V = {1};
      W.EmitRecord(bitc::MODULE_CODE_VERSION, V);
    }

    AttributeTables Attrs;
    Attrs.collect(M);
    Attrs.emit(W);

    emitTypeBlock(W, E);
    emitModuleInfo(W, M);
    emitGlobalRecords(W, E, Attrs);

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

    emitValueSymtab(W, E);

    W.ExitBlock();

    emitSymtabBlobs(W, M);
  }

  std::vector<uint8_t> Bytes(Buf.begin(), Buf.end());
  if (AIRVerifyWritten) {
    std::string Problem = verifyAIRBitcode(Bytes);
    if (!Problem.empty())
      report_fatal_error(
          Twine("AIRWriter: the device would reject this library: ") + Problem,
          /*gen_crash_diag=*/false);
  }
  return Bytes;
}
}
}
