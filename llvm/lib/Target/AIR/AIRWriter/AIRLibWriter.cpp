//===- AIRLibWriter.cpp - .metallib container writer ----------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// LLVM Module to .metallib container.
//
// metallib container layout:
//   [0:88]   MTLB header (magic + platform + filesize + 4 section descs)
//   [88:...] Section 0: entry headers (u32 count + per-entry blocks)
//   [gap]    2x ENDT (8 bytes, NOT counted in section 0 size)
//   [...]    Section 1: function list (u32(4) + ENDT)
//   [...]    Section 2: public metadata (u32(4) + ENDT)
//   [...]    Section 3: wrapped bitcode (0x0B17C0DE wrapper + raw bitcode)
//
// Entry header tags are 4-byte ASCII + 2-byte LE length + payload.
// Exception: ENDT is just 4 bytes (no length field).
//
//===----------------------------------------------------------------------===//

#include "AIRLibWriter.h"
#include "AIRAddressSpaces.h"
#include "BitcodeEmitter.h"
#include "ConstantExprLower.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DiagnosticInfo.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/EndianStream.h"
#include "llvm/Support/SHA256.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Transforms/Utils/Cloning.h"

using namespace llvm;

namespace llvm {
namespace metal {

// ── Helpers ──────────────────────────────────────────────────────────────

template <typename T> static void writeLE(raw_ostream &OS, T V) {
  support::endian::write(OS, V, endianness::little);
}
static void writeU16(raw_ostream &OS, uint16_t V) { writeLE(OS, V); }
static void writeU32(raw_ostream &OS, uint32_t V) { writeLE(OS, V); }
static void writeU64(raw_ostream &OS, uint64_t V) { writeLE(OS, V); }

static void writeTag(raw_ostream &OS, const char *Name, uint16_t Len) {
  OS.write(Name, 4);
  writeU16(OS, Len);
}

static void writeENDT(raw_ostream &OS) { OS.write("ENDT", 4); }

static void writeBytes(raw_ostream &OS, ArrayRef<uint8_t> Bytes) {
  OS.write(reinterpret_cast<const char *>(Bytes.data()), Bytes.size());
}

// ── Bitcode ──────────────────────────────────────────────────────────────

// The 0x0B17C0DE wrapper around emitAIRBitcode's bitcode, zero-padded to the
// next multiple of 16 bytes (a whole 16 when it already is one).
static std::vector<uint8_t> wrapBitcode(const std::vector<uint8_t> &BC) {
  std::string Buf;
  raw_string_ostream RSO(Buf);
  writeU32(RSO, 0x0B17C0DE); // wrapper magic
  writeU32(RSO, 0);          // version
  writeU32(RSO, 20);         // offset to bitcode
  writeU32(RSO, BC.size());  // bitcode size
  writeU32(RSO, 0xFFFFFFFF); // CPU type
  writeBytes(RSO, BC);
  RSO.write_zeros(16 - Buf.size() % 16);
  return std::vector<uint8_t>(Buf.begin(), Buf.end());
}

// ── Entry header (tags only, no size prefix, no ENDT) ────────────────────

static std::string buildEntryTags(StringRef Name, ArrayRef<uint8_t> Hash,
                                  uint64_t BitcodeSize, uint64_t Intra,
                                  uint64_t BitcodeOffset,
                                  const AIRLibOptions &Opts) {
  std::string Buf;
  raw_string_ostream OS(Buf);

  writeTag(OS, "NAME", Name.size() + 1);
  OS << Name << '\0';

  // TYPE (2 = kernel)
  writeTag(OS, "TYPE", 1);
  OS.write(char(2));

  // HASH (SHA256 of wrapped bitcode)
  writeTag(OS, "HASH", 32);
  writeBytes(OS, Hash.take_front(32));

  // MDSZ (u64 = bitcode section size)
  writeTag(OS, "MDSZ", 8);
  writeU64(OS, BitcodeSize);

  // OFFT (3 × u64); OFFT[2] = cumulative blob offset within section 3
  writeTag(OS, "OFFT", 24);
  writeU64(OS, Intra);
  writeU64(OS, Intra);
  writeU64(OS, BitcodeOffset);

  // VERS (air_major=2, air_minor=8, metal_major, metal_minor)
  writeTag(OS, "VERS", 8);
  writeU16(OS, 2);
  writeU16(OS, 8);
  writeU16(OS, Opts.AIRMajor);
  writeU16(OS, Opts.AIRMinor);

  return Buf;
}

// ── Kernel collection ────────────────────────────────────────────────────

// The function an !air.kernel entry names, if any.
static Function *kernelOf(const MDNode *Node) {
  return Node->getNumOperands()
             ? mdconst::dyn_extract_or_null<Function>(Node->getOperand(0))
             : nullptr;
}

// The names of the defined functions !air.kernel lists, in module order.
static SmallVector<std::string, 4> collectKernelNames(Module &M) {
  SmallVector<std::string, 4> KernelNames;
  NamedMDNode *KMD = M.getNamedMetadata("air.kernel");
  if (!KMD)
    return KernelNames;
  for (auto &F : M) {
    if (F.isDeclaration())
      continue;
    for (const MDNode *Node : KMD->operands())
      if (kernelOf(Node) == &F)
        KernelNames.push_back(F.getName().str());
  }
  return KernelNames;
}

// Clone M into a standalone module containing only kernel Keep (plus its
// dependencies), with every other kernel dropped from !air.kernel so the
// downstream emitter sees a single-kernel module.
static std::unique_ptr<Module> cloneSingleKernel(const Module &M,
                                                 StringRef Keep,
                                                 ArrayRef<std::string> AllKernels) {
  StringSet<> DropNames;
  for (auto &N : AllKernels)
    if (N != Keep)
      DropNames.insert(N);

  ValueToValueMapTy VMap;
  auto Clone = CloneModule(M, VMap, [&](const GlobalValue *GV) {
    return !(isa<Function>(GV) && GV->hasName() &&
             DropNames.count(GV->getName()));
  });

  // Strip the dropped kernels from !air.kernel before erasing their functions
  // (the nodes reference those functions via ValueAsMetadata).
  if (auto *KMD = Clone->getNamedMetadata("air.kernel")) {
    SmallVector<MDNode *, 4> Keepers;
    for (MDNode *Node : KMD->operands())
      if (Function *F = kernelOf(Node); F && F->getName() == Keep)
        Keepers.push_back(Node);
    KMD->clearOperands();
    for (auto *Node : Keepers)
      KMD->addOperand(Node);
  }

  for (auto &Entry : DropNames)
    if (auto *F = Clone->getFunction(Entry.getKey())) {
      F->replaceAllUsesWith(UndefValue::get(F->getType()));
      F->eraseFromParent();
    }

  // The functions only the other kernels call (and the variables only they
  // use) are not this kernel's: dropped, a module holds this kernel's code.
  bool Erased = true;
  while (Erased) {
    Erased = false;
    SmallVector<GlobalValue *, 8> Dead;
    for (Function &F : *Clone)
      if (F.hasLocalLinkage() && F.use_empty())
        Dead.push_back(&F);
    for (GlobalVariable &GV : Clone->globals())
      if (GV.hasLocalLinkage() && GV.use_empty())
        Dead.push_back(&GV);
    for (GlobalValue *GV : Dead) {
      GV->eraseFromParent();
      Erased = true;
    }
  }

  return Clone;
}

// ── Main writer ──────────────────────────────────────────────────────────

// One standalone wrapped-bitcode blob per kernel, concatenated in section 3.
// Each entry's MDSZ is its own blob span and OFFT[2] its cumulative offset
// within section 3; entries are packed with a single ENDT separator (omitted
// after the last) and the entry list is terminated by two trailing ENDTs in a
// gap not counted in Sec0Size. This layout is what Apple emits for any kernel
// count, so the single-kernel case flows through it unchanged.
void writeAIRLib(Module &M, PointeeTypeMap &PTM, raw_ostream &OS,
                 const AIRLibOptions &Opts) {
  SmallVector<std::string, 4> KernelNames = collectKernelNames(M);
  size_t NumKernels = KernelNames.size();

  if (!NumKernels) {
    writeBytes(OS, emitAIRBitcode(M, PTM));
    return;
  }

  // ── Sections 0 and 3 ───────────────────────────────────────────────────
  // Section 0: u32(count) then per entry: u32(blockSize) + tags + (ENDT
  // separator, all but the last entry). blockSize counts the 4-byte size
  // field + tags + the 4-byte ENDT.
  // Section 3: for a single kernel, emitted from the module directly with the
  // caller's PTM; for several, each kernel is cloned into its own module so
  // the emitter sees a single-kernel module per blob.
  std::string Sec0, Sec3;
  raw_string_ostream S0(Sec0), S3(Sec3);
  writeU32(S0, NumKernels);
  for (size_t I = 0; I < NumKernels; I++) {
    std::vector<uint8_t> Bitcode;
    if (NumKernels == 1) {
      Bitcode = emitAIRBitcode(M, PTM);
    } else {
      auto Clone = cloneSingleKernel(M, KernelNames[I], KernelNames);
      lowerConstantExprs(*Clone);
      PointeeTypeMap ClonePTM = buildPointeeTypeMap(*Clone);
      Bitcode = emitAIRBitcode(*Clone, ClonePTM);
    }
    auto WrappedBC = wrapBitcode(Bitcode);
    auto Hash = SHA256::hash(ArrayRef<uint8_t>(WrappedBC));

    std::string Tags = buildEntryTags(KernelNames[I], Hash, WrappedBC.size(),
                                      I == 0 ? 0 : 8, Sec3.size(), Opts);
    writeU32(S0, 4 + Tags.size() + 4);
    S0 << Tags;
    if (I + 1 < NumKernels)
      writeENDT(S0);
    writeBytes(S3, WrappedBC);
  }

  // Section 1 & 2: one (u32(4) + ENDT) pair per kernel.
  std::string Sec12;
  raw_string_ostream S12(Sec12);
  for (size_t I = 0; I < NumKernels; I++) {
    writeU32(S12, 4);
    writeENDT(S12);
  }

  // ── Write MTLB header ─────────────────────────────────────────────────
  OS.write("MTLB", 4);

  uint8_t Platform[12] = {0x01, 0x80, 0x02, 0x00, 0x09, 0x00,
                          0x00, 0x00, 0x00, 0x00, 0x00, 0x00};
  Platform[7] = static_cast<uint8_t>(Opts.Platform);
  Platform[8] = Opts.OSMajor & 0xFF;
  writeBytes(OS, Platform);

  // Two ENDTs terminate section 0; they sit in a gap after the section and are
  // NOT counted in its size (Apple writes exactly two, regardless of N).
  const uint64_t HeaderSize = 88, EndtGapSize = 8;
  uint64_t Sec0Offset = HeaderSize;
  uint64_t Sec1Offset = Sec0Offset + Sec0.size() + EndtGapSize;
  uint64_t Sec2Offset = Sec1Offset + Sec12.size();
  uint64_t Sec3Offset = Sec2Offset + Sec12.size();
  writeU64(OS, Sec3Offset + Sec3.size()); // file size
  writeU64(OS, Sec0Offset);
  writeU64(OS, Sec0.size());
  writeU64(OS, Sec1Offset);
  writeU64(OS, Sec12.size());
  writeU64(OS, Sec2Offset);
  writeU64(OS, Sec12.size());
  writeU64(OS, Sec3Offset);
  writeU64(OS, Sec3.size());

  // ── Write body ─────────────────────────────────────────────────────────
  OS << Sec0;
  writeENDT(OS);
  writeENDT(OS);
  OS << Sec12; // section 1
  OS << Sec12; // section 2
  OS << Sec3;
}

std::vector<uint8_t> serializeAIRObject(Module &M, PointeeTypeMap &PTM) {
  return wrapBitcode(emitAIRBitcode(M, PTM));
}

std::vector<uint8_t> serializeAIRLib(Module &M, PointeeTypeMap &PTM,
                                     const AIRLibOptions &Opts) {
  std::string Buf;
  raw_string_ostream RSO(Buf);
  writeAIRLib(M, PTM, RSO, Opts);
  return std::vector<uint8_t>(Buf.begin(), Buf.end());
}

// ── Preparation shared by the writer and embedder passes ─────────────────

// Reports the module's total threadgroup memory as a "metal-tg" remark:
// the globals laid out one after another at their alignments, then the
// shared-memory block (the global_smem* globals, each at its __off<N>).
static void emitTGBytesRemark(Module &M) {
  auto F = find_if(M, [](Function &Fn) { return !Fn.isDeclaration(); });
  if (F == M.end() || F->empty())
    return;
  const DataLayout &DL = M.getDataLayout();
  uint64_t Total = 0, SmemHigh = 0;
  Align SmemAlign;
  for (const GlobalVariable &GV : M.globals()) {
    if (GV.getAddressSpace() != AS::Threadgroup || GV.isDeclaration())
      continue;
    Align A = GV.getAlign().valueOrOne();
    uint64_t Size = DL.getTypeAllocSize(GV.getValueType());
    StringRef Name = GV.getName();
    if (!Name.starts_with("global_smem")) {
      Total = alignTo(Total, A) + Size;
      continue;
    }
    uint64_t Off = 0;
    if (size_t P = Name.find("__off"); P != StringRef::npos)
      Name.substr(P + 5).consumeInteger(10, Off);
    SmemHigh = std::max(SmemHigh, Off + Size);
    SmemAlign = std::max(SmemAlign, A);
  }
  if (SmemHigh)
    Total = alignTo(Total, SmemAlign) + SmemHigh;
  OptimizationRemark R("metal-tg", "TGBytes", DebugLoc(), &F->getEntryBlock());
  R << "threadgroup memory total "
    << DiagnosticInfoOptimizationBase::Argument("TGBytes", Total);
  M.getContext().diagnose(R);
}

PointeeTypeMap prepareModuleForAIR(Module &M) {
  lowerConstantExprs(M);
  PointeeTypeMap PTM = buildPointeeTypeMap(M);
  emitTGBytesRemark(M);
  return PTM;
}

} // namespace metal
} // namespace llvm
