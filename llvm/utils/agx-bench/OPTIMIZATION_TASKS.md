# PTX -> AIR -> AGX optimization task list

The pipeline is PTX -> ZLUDA (`zluda_metal`) -> AIR metallib -> `llvm-air2agx` ->
AGX machine code. It runs on the AGX Performance Simulator, because there is no
GPU here. The work is split into **three parts**, each owning different files,
so that three sessions (possibly on different machines) can work at the same
time without conflicts.

## Ground rules (all parts)

* **Repositories** (side by side under one root): `llvm-project`, `ZLUDA`,
  `AGX-Performance-Simulator`, `alive2`, `PTX-formalization`, `metal-cpp`.
  The integration branch in each is `claude/kind-hawking-rtjnti`.
* **Ownership:** edit only the paths your part owns (listed per part). For a
  change outside your part, write it as a task in that part's section, marked
  `(requested by part N)`, and leave it to that part.
* **Pushing:** before pushing, run `git fetch origin claude/kind-hawking-rtjnti &&
  git merge --no-edit FETCH_HEAD`. Never force-push. Never rewrite pushed
  history.
* **Claiming a task:** edit only your own part's lines in this file. Change
  `[ ]` to `[~ <host or session> <date>]` when you start, and to
  `[x <commit>]` when it is done. Record a measured-and-rejected task as
  `[-]` with one line on why, and add an entry to `EXPERIMENTS.md`.
* **Correctness first.** A change lands only when every gate below passes and
  no benchmark output changes. Strict FP mode must stay bit-exact, and fast
  mode must stay within its tolerances (4 ulp).
* **Off limits:**
  * No proprietary toolchains: no nvcc, no Metal compiler.
  * Do not read or use the NVIDIA-derived upstream headers in ZLUDA:
    `zluda_bindgen/build/cudaD3D*.h`, `cublasLt_internal.h` and `cuda_types/`.
  * Do not change the simulator's scheduler model or its shared-memory
    out-of-bounds model. Those need measurements on real M-series hardware;
    see `AGX-Performance-Simulator/tasks/m2-run-checklist.md`.
* **Machine:** 4 cores. A full gate run takes 1.5 to 2 hours, so batch your
  changes. Use a private cargo `--target-dir` and pass `--lib` to the tests.
  Never kill processes you did not start.

### Gates
Run from `ZLUDA/zluda_metal`:

```
L=<private>/release/libzluda_metal.so
export ZLUDA_AGX_AIR2AGX=<llvm-project>/build/bin/llvm-air2agx
T=<PTX-formalization>/tests
python3 tests/ptxconf/ptxconf.py --lib $L --backend agx -j 2 --timeout 1200 --fp-mode strict $T $T/zluda
python3 tests/ptxconf/ptxconf.py --lib $L --backend agx -j 2 --timeout 1200 --fp-mode fast   $T $T/zluda
for t in blas sticky device driver; do python3 tests/$t/test_$t.py --lib $L; done
python3 tests/bench/cuda_bench.py --lib $L --fp-mode strict
python3 tests/bench/cuda_bench.py --lib $L --fp-mode fast
```

Set `ZLUDA_AGX_CACHE=<dir>` to reuse compiled objects between gate runs
(keyed by metallib, flags and the llvm-air2agx binary; exact on hit).

For backend changes, also run `llvm-lit llvm/test/CodeGen/AGX llvm/test/MC/AGX
llvm/test/tools/llvm-air2agx`.

Expected results:

| Gate | Expected |
|---|---|
| ptxconf, strict | PASS 595 of 597. The only failures are `sm1x-ftz` and `sm1x-mad`, both deprecated. |
| ptxconf, fast | PASS 584, APPROX 5, APPROX? 7, FAIL 1 (`sm1x-mad`) |
| blas | 190/190 |
| driver | 497/497 |
| sticky | PASS |
| device | PASS |
| bench | every kernel `ok` |

### Baseline
Measured at llvm-project `dbd0efbc8`, ZLUDA `227231b` and simulator `5c33da6`.

* **Bench geomean:** **14.739 us** strict, **13.194 us** fast.
* **Simulator update.** From simulator 0f0d6d0c (merged 2026-12-01), the store
  drain and jump fetch timing (AGX_STORE_DRAIN, AGX_JUMP_FETCH) are on by
  default. The same code then measures **14.991 us** strict and **13.419 us**
  fast: philox +13.8%, rmsnorm +6.2%, softmax_online +6.2%, layernorm_f16
  +5.4%, the rest under 4%. Compare new results against this baseline, with
  ZLUDA built against the merged simulator.
* **From L16-E32/E33 the bench has 30 kernels** (index_add_nc and
  attn_decode_nc added), so compare geomeans per kernel, or with those left out.

| kernel | strict us | fast us | GPRs (strict) | notes |
|---|---|---|---|---|
| attn_decode | 201.6 | 150.8 | 75 | strict gap: precise expf |
| nbody | 177.7 | 119.4 | 53 | strict gap: rsqrt.approx expansion |
| sgemm_reg4x4 | 129.5 | 128.6 | 85 | |
| conv3x3 | 50.5 | 50.0 | 94 | weight-before-pixel order: -8% in the model |
| argmax | 32.9 | 32.9 | 39 | memory bound? |
| softmax_online | 24.6 | 18.6 | 43 | |
| index_add | 24.1 | 24.1 | 28 | atomics |
| q8_matvec | 23.5 | 23.7 | 68 | |
| ddot | 21.0 | 21.1 | 44 | soft f64 |
| q4_matvec | 18.6 | 18.9 | 78 | |
| bitonic_smem | 17.0 | 17.0 | 30 | |
| gelu_f16 | 17.0 | 8.5 | 34 | |
| layernorm_f16 | 12.1 | 11.8 | 46 | |
| rmsnorm | 11.4 | 11.2 | 54 | |
| rope | 9.4 | 4.4 | 52 | |
| swiglu | 9.1 | 5.0 | 36 | |
| compact | 9.1 | 9.1 | 13 | |
| permute4d | 8.5 | 8.5 | 60 | |
| radix_hist | 8.4 | 8.4 | 13 | |
| spmv_csr | 8.0 | 8.1 | 49 | |
| scan_blelloch | 7.8 | 7.8 | 18 | |
| embedding | 6.6 | 6.6 | 12 | |
| blur_rgba8 | 6.1 | 6.1 | 31 | |
| jacobi2d | 5.4 | 5.4 | 25 | |
| spmv_csr_vector | 4.6 | 4.6 | 40 | |
| reduce_shfl | 4.6 | 4.5 | 48 | +3.8% after L16-E21 (scheduling only) |
| mandelbrot | 4.5 | 4.5 | 40 | |
| philox | 4.2 | 4.2 | 14 | |

---

## Part 1: AGX backend code generation
Owns `llvm-project/llvm/lib/Target/AGX/**`, `llvm/test/CodeGen/AGX/**`,
`llvm/test/MC/AGX/**`, `llvm/tools/llvm-air2agx/**` and
`llvm/utils/agx-bench/**`. The one exception is this file, which every part
edits within its own section.

**Taken by:** the session that wrote this list (llvm-project
`claude/kind-hawking-rtjnti`).

### 1.0 Housekeeping
- [x d6d033c33, gates pass] 1.0.1 Merge the unmerged `origin/claude/*` branches of llvm-project into
  `claude/kind-hawking-rtjnti`. For each one, first check with `git cherry`
  whether its commits are already in the branch in another form. Then run the
  lit tests and the full gates.
  Merged focused-franklin-n82lij, dazzling-cori-yxqr10 (scripts/ptx-tv only)
  and metal-cpp-asahi (the duplicate air.atomic load/store handler was
  dropped). Not merged: air-calls-generic-pointers, air-correctness,
  bold-davinci-46xi9q, cycles-from-source, geekbench-agx, perf-air-agx and
  serene-tesla-fwv2f2. These are October and early-November snapshots whose
  tip features are already in the branch; a merge would delete 32,000 to
  67,000 lines of current AGX code. All 473 AGX lit tests pass.
- [ ] 1.0.2 Make `-agx-uniform-constants` the backend default. ZLUDA passes it
  today, but every driver that fills extension 6 could use it. Check with
  metal-cpp's sim device first (requested by part 3: a launcher check).

### 1.1 Strict-FP (IEEE) overhead
In strict mode, attn_decode costs 34% more than in fast mode, nbody 49% and
rope 114%.
- [ ] 1.1.1 Profile the strict-only instructions in nbody, rope, swiglu and
  gelu_f16, by run. List which checks cannot be folded.
- [ ] 1.1.2 Fold denormal tests whose value leaves a run through a join phi.
  Example: the `(x<<1)-1 <u 0xffffff` test in ZLUDA's rsqrt helper (L16-E22).
- [ ] 1.1.3 Merge runs across a select/phi join when both sides are runs
  without checks.
- [- 2026-12-02: AGXStrictFP's neverDenormal already covers integer / half conversions, sqrt / rsqrt, roundings, fabs / fneg, min / max, selects and phis. The next sound rule (a sum of non-negative terms plus a positive constant >= 2^-126 is never denormal: rounding is monotone) finds nothing in the bench: nbody's eps2, rmsnorm's and layernorm_f16's eps are kernel arguments, not constants. E26 bounded the rest (join phis)] 1.1.4 Prove operand ranges, using known-bits and float-range analysis, so
  checks can be dropped. Sources: constants, `fabs`+`fadd` of a normal value,
  and the results of exp/rsqrt helpers.
- [- L16-E30: IR LICM after StrictFP is worse; MachineLICM already hoists what pays] 1.1.5 Hoist loop-invariant denormal checks out of loops. A weight or
  uniform operand is checked once per loop instead of once per iteration.
- [- 2026-12-02: no gain to take: gelu_f16 computes in f32 (h2f / f2h); its strict 2.0x is the correctly rounded tanh helper (table loads and branches, ZLUDA's helper library: Part 2); layernorm_f16 strict / fast is 1.02] 1.1.6 Use the same IEEE treatment for f16 runs as for f32 (gelu_f16 and
  layernorm_f16 in strict mode).
- [ ] 1.1.8 (requested by part 2) canonical-nan: let nanPayloadUnobserved (AGXStrictFP.cpp) see through a bitcast to
  an integer whose every use is payload-insensitive for NaNs: an icmp against a constant after shl / add / and
  by constants that is the same for every NaN bit pattern (ConstantRange of [0x7F800001, 0x7FFFFFFF] and its
  negative, through the ops), or a value that reaches only a select arm that such an icmp never picks for a NaN.
  ZLUDA's f_sqrt_rn (sqrt.rn, rsqrt.approx) tests `(u << 1) - 1 <u 0xFFFFFF` on the bits and converts
  `(u & 0x7FFFFF) << 1` only on that arm; today its operand gets one canonicalizing fcmpsel per call (nbody's
  loop: about 1 of 35 strict instructions per rsqrt, 2026-12-06 measurement).
- [x 6f6f5e062, gates pass] 1.1.7 Revisit the live-in budget of 8 per register class or per kernel.
  It helps sgemm, but costs attn_decode 4% in fast mode.

### 1.2 Memory and loads
- [x f678ffbff, gates pass; L16-E24, L16-E25] 1.2.1 Find out what argmax is waiting on: use agx_cost per-PC stall
  attribution, then try wider (vector) loads in stride loops.
- [- 2026-12-02: not applicable to the bench: every versioned stride loop strides by blockDim (x gridDim), so a thread's masked copies load i, i + s, i + 2s, never adjacent words] 1.2.2 Vectorize device loads in versioned stride loops when the stride
  is 1 and the alignment is proven (masked copies, L16-E18).
- [- 2026-12-02: hardware-gated: q8_matvec's 16 2-byte loads at 2-byte steps (34-byte q8_0 blocks: 2-byte aligned) merge only under -agx-element-aligned-vectors (EXPERIMENTS R23, L15-E360: page-straddling element-aligned vectors unrecorded on hardware)] 1.2.3 Coalesce adjacent 8- and 16-bit loads in q4/q8_matvec into one
  32-bit load plus extracts.
- [ ] 1.2.4 Issue conv3x3's weight load before the pixel load only where the
  ordering is generally sound (uniform address first). The gain may only exist
  in the model, so treat it with caution.
- [- 2026-12-02: checked: spmv_csr's loops issue the col and val loads together (4-wide in the unrolled loop), wait once, then the 4 x[col] gathers together; the only wait between them is the data dependence. embedding is 6 loads in 43 instructions; permute4d's index arithmetic is the (bypassed, L15) division] 1.2.5 Check whether gather/scatter in spmv_csr, embedding and permute4d
  issues address arithmetic ahead of the loads.
- [- no change: the loops of bitonic_smem, scan_blelloch, sgemm, softmax and layernorm keep their loads behind barriers, or already issue them together] 1.2.6 Cluster threadgroup-memory loads like device loads in
  bitonic_smem and scan_blelloch (AGXClusterLoopLoads for addrspace 3).
- [- 2026-12-02: premise refuted: in fast mode -agx-stride-loop-versioning=0 leaves gelu_f16 (8.44), swiglu (4.98) and softmax_online (19.47 us) unchanged, so the masked copies are not what strict mode lacks; the strict / fast gap is the exact helpers themselves] 1.2.8 Stride loop versioning for multi-block loops. In strict mode the
  exact helpers' branches (ex2, tanh) make the grid-stride loops of gelu_f16,
  swiglu and softmax_online multi-block, so AGXStrideLoopVersioning (one
  block only, `L->getNumBlocks() != 1`) skips them. They lose the masked
  copies that fast mode gets; gelu_f16 is 16.9 us strict against 8.4 fast.
  This needs whole-loop cloning and unrolling (LoopVersioning plus
  UnrollLoop) rather than the one-block clone. Measure it against round 1's
  exclusion (compact +0.8% for multi-block). Caveat (2026-12-01): these
  strict loops also exceed `-agx-stride-loop-max-size` (32 instructions) by
  far. gelu_f16's has 28 blocks with the exact tanh inlined, so 8 copies
  would mostly add slow-path code to fetch (compare ddot +142% when software
  f64 was unrolled). The strict-over-fast gap is the helper itself
  (task 2.1.x), so expect little here.
- [- 2026-12-02: no opportunity: no kernel of the 30 (fast) has two `wait`s without an instruction between them; index_add's 25 waits are its atomics' ordering (index_add_nc: 13)] 1.2.7 Reduce wait counts: merge `wait` instructions that fall between
  independent loads.

### 1.3 Registers and occupancy
- [- 2026-12-02: no gain: fewer GPRs do not speed it up (fast, merged simulator: -agx-default-max-gprs 88 / 80 give 50.04 / 50.11 us against 50.06 at 94; 64 spills to 68.04); -agx-sched-target-gprs does not move it] 1.3.1 conv3x3 uses 94 GPRs. Rematerialize address arithmetic so it fits
  under 80 without spills.
- [- 2026-12-02: no gain: capping registers is slower (fast, merged simulator: 72 / 64 / 56 GPRs give 18.75 / 18.78 / 18.91 us against 18.57 at 78)] 1.3.2 q4_matvec uses 78 GPRs, up from 67 before L16-E10. Find where
  stride versioning adds registers.
- [ ] 1.3.3 Make the scheduler's occupancy targets aware of uniform registers:
  a constant in a uniform does not cost a GPR.
- [- 2026-12-02: no gain expected: no bench kernel is GPR-bound (1.3.1 / 1.3.2: fewer GPRs do not speed up conv3x3 or q4_matvec)] 1.3.4 Lower register pressure from 64-bit address pairs: use 32-bit
  offsets from a uniform 64-bit base where the offset cannot overflow.

### 1.4 Integer, control flow and SIMD
- [- 2026-12-02: already modelled: AGXSchedule.td WriteShuffle latency 5, 2 issue cycles; the simulator's measured simd_shuffle is 4.85 cycles, 1.99 issue (cost.rs). reduce_shfl's +3.8% was recovered by L16-E23] 1.4.1 Recover reduce_shfl's +3.8%: let the scheduler see shuffle latency.
- [- L16-E31: mandelbrot no longer loses with the combine (4.58 with it, 4.59 without); the combine pays elsewhere] 1.4.2 Remove more of mandelbrot's compare-select chains (+1.3% since
  L16-E15).
- [- 2026-12-02: already implemented: -agx-aggregate-atomics (default 32, neighbour test) aggregates same-address device atomics; radix_hist has 16384 keys over 262144 threads (at most one iteration a thread); index_add's cost is its loads waiting behind possibly aliasing atomics (index_add_nc: -56%, L16-E32)] 1.4.3 Atomics (index_add 24 us, radix_hist 8.4 us): aggregate
  same-address atomics within a SIMD group without the regressions that
  `-agx-atomic-optimizer` showed (compact).
- [- 2026-12-02: measured: the 30 kernels' ifs are already the cold layout (if_icmp, one jmp_exec_any to the out-of-line body, a pop_exec at the flow block; mostly the IEEE checks' rare exact paths), nothing generic to remove] 1.4.4 Remove more divergent branch overhead (push_exec/pop_exec) by
  if-converting small diamonds into selects.
- [x 2026-12-03: L16-E62, AGXCodeGenPrepare pow2DivisorVersions] 1.4.5 Turn an urem/udiv by a power of two from a runtime argument into
  a shift and mask behind a uniform check. Benchmarks do not use
  `-agx-launch-divisors`.
- [ ] 1.4.6 Combine the 64-bit index arithmetic of grid-stride loops into
  32-bit arithmetic when trip counts fit.

### 1.5 Soft f64
- [- 2026-12-02: worked through already in L15-E658 - E839 (fast paths, field frame, operand checks); nothing sure-fire left found] 1.5.1 Speed up ddot (soft f64 add/mul/fma): add fast paths for normal
  operands with no carry.
- [ ] 1.5.2 Keep f64 values in register pairs across operations without
  repacking.

### 1.6 Compile time and code size
- [x MachineCSE part, L16-E55: 88 -> 2.8 s on tools/compile_stress.py 2000, byte-identical; tex-mip itself needs ZLUDA to re-measure] 1.6.1 Measure `-ftime-report` on tex-mip (7.4 MB of IR, 10 s strict) and
  the tma tests, and fix the slowest passes. Measured with `-j 1 -time-passes`
  on tex-mip strict: 76 s in total. ISel takes 14.3 s and MachineCSE 13.9 s.
  About three quarters of MachineCSE's time, sampled with gdb, is
  `isProfitableToCSE` heuristic #3, which walks every use of CSReg with no
  cap (unlike the pressure check's CSUsesThreshold). A constant register
  with thousands of uses makes that quadratic. Clearing kill flags once per
  register instead gave byte-identical objects and no speedup, so it was
  not kept. A cap would change code. An exact fix needs a per-register cache
  of use blocks and PHI uses, maintained through MachineCSE's use-list
  changes, in generic CodeGen. Tried a per-register summary dropped at
  every use-list change: byte-identical objects, but MachineCSE took 15.2 s
  against 12.2 s. Each CSE invalidates the register queried next, so the
  summary is rebuilt every time. The pressure check's walk of up to 1024
  uses into a SmallPtrSet (`-csuses-threshold`) costs as much. Only
  incremental per-register bookkeeping would help: use counts per block,
  PHI counts and use sets, updated on replace, erase, duplicate and copy
  propagation. Not attempted.
- [ ] 1.6.2 Set the inlining and unrolling thresholds for huge helper-heavy
  kernels so they don't produce multi-MB IR.

---

## Part 2: ZLUDA front end, helper library, runtime and BLAS
Owns `ZLUDA/**`, mainly `zluda_metal/cpp` (PTX->AIR lowering),
`ptx/lib/metal_impl` (helpers), `zluda_metal/src` (driver, launcher, BLAS
host side) and `zluda_metal/blas`. It does not own ZLUDA's test runners,
`zluda_metal/tests/**`, except when it adds tests for its own changes.

**Taken by:** open.

### 2.1 Precise math helpers (strict and fast)
- [ ] 2.1.1 Strict `rsqrt.approx.f32`: find a cheaper bit-exact expansion.
  Today it is a sqrt and a Newton step, then a reciprocal and a Newton step,
  plus denormal scaling. Check it exhaustively over all 2^32 inputs on the
  host.
  Analysis on 2026-12-01 by part 1's session, now released: frsqrt_f32's
  fast path is f_sqrt_rn followed by __zluda_nd_fdiv_f32(1, s). Both are
  never-denormal operations (no !agx.keep-denormals), so the backend emits
  its correctly rounded sequences: about 18 instructions (rsqrt_special and
  two Newton fmas for the root, rcp and two for the quotient, with fix-up
  selects). That is close to the minimum for RN(1/RN(sqrt x)) on hardware
  estimates of unknown exact error. A shorter sequence would have to be
  proven against the real rcp/rsqrt error bounds, which needs hardware.
  nbody's remaining strict-over-fast cost is mostly the canonical-NaN
  handling of every float operation, which strict mode requires.
- [~ 2026-12-07: ex2 re-checked exhaustively (tests/stress/exhaustive/fastpath, 524 s on 4 threads: 0 mismatches); a 64-entry 2^(j/64) table (|s| <= ln2/128) would only drop codd's s^5/120 term (one fma of ~40 operations; s^5/120 ~ 2^-44.5 is at the 2^-44 budget, so the 64-slot exception table could overflow) at twice the table: not worth it. Earlier work: L16-E49, E75-E78] 2.1.2 Strict `ex2.approx`, `lg2.approx` and `sin`/`cos.approx`: the
  same, also checked exhaustively.
- [~ 2026-12-07: the bench's expf is cuda/bench.h fexp = ex2.approx.f32(x * log2 e) (no libdevice range reduction in the PTX), so its range reduction is the strict ex2.approx helper's: see 2.1.2 (exhaustively bit-exact; the 64-entry table would drop one fma of ~40, not worth it). Fast mode already maps it to air.fast_exp2 (2.1.4). A CUDA expf through libdevice (__nv_expf) is out of scope here (no libdevice)] 2.1.3 Precise `expf` as used by attn_decode and softmax: shorten the
  range reduction while keeping it bit-exact.
- [~ 2026-12-07: air_lower.cpp fastFPHelpers already swaps the strict helpers for the air.fast_* units (exp2, log2, sin, cos, rsqrt, rcp ...; sincos pairs split back), tanh as a ~2 ulp polynomial / exp2 form, 16-bit lanes through f32, and the textures' float sampler; left: an ulp audit of each against the 4 ulp tolerance on hardware units, whose exact error the simulator does not model] 2.1.4 Fast mode: use the hardware's transcendental units wherever they
  meet the 4 ulp tolerance. Audit each fast helper against its tolerance.
- [~ 2026-12-07: the f16 / bf16 add / sub / mul / fma instructions already take f32 fast paths (L16-E96); ff_add (memory.inc) is only the element op of the bulk-copy reductions (red_elem: cp.reduce.async.bulk, tensor maps), a rare path, still through f64] 2.1.5 `ff_add`: do f16/bf16 adds in f32 where a double-rounding argument
  proves the result is exact. Strict mode must stay bit-exact.
- [x 2026-12-07: no helpers left: emit.rs emit_defined_int_div emits LLVM udiv/sdiv/urem/srem with the zero / -1 guards as selects on the divisor alone, so a constant divisor folds to a multiply-high and a loop-invariant one keeps its reciprocal out of the loop; uniform (non-constant) divisors are the backend's] 2.1.6 Integer division helpers (div/rem s32/u32/s64/u64): use fewer
  instructions for constant and uniform divisors.

### 2.2 PTX -> AIR lowering quality (air_lower.cpp)
- [x 2026-12-07: GEPs are already all inbounds (emit.rs LLVMBuildInBoundsGEP2); nsw / nuw on the integer adds would be wrong in general: PTX add.s32 / u32 / s64 wrap] 2.2.1 Mark address computations `nuw`/`nsw` and `inbounds` wherever PTX
  semantics allow, so the backend can fold them.
- [x ZLUDA 4f16f30 + llvm 0bde2ed9b, gates pass; L16-E32; ld.const needs nothing: AGXAliasAnalysis already treats the constant address space as constant memory] 2.2.2 (2026-12-01: emit_ld in ptx/src/pass/llvm/emit.rs ignores `non_coherent`; but none of the 28 bench kernels has ld.global.nc, since clang emits it only for `const __restrict__`, and 3 ptxconf tests do, so a bench kernel with `__restrict__` is needed to measure it) Lower `ld.global.nc` and `ld.const` as invariant loads with
  `!invariant.load` and `noalias` metadata.
- [x 2026-12-06: nothing to do in the lowering: the backend's AGXSpecialRegisterRanges gives every special register read its range (1024 threads, .maxntid's bound through agx-max-threads-per-threadgroup) just before instruction selection, deliberately not earlier (L14-E1)] 2.2.3 Emit `llvm.assume` for `ntid`/`nctaid` ranges, and use
  `.reqntid`/`.maxntid` to pass range metadata on thread ids.
- [~ 2026-12-07: air_lower.cpp runCleanup runs SimplifyCFG after SROA / EarlyCSE / InstCombine, which speculates the cheap predicated blocks into selects (its speculation budget); predicated loads / stores stay branches (side effects). Left: kernels where the budget is too small; L16-E189: budgets 3x wider change 1 of 30 CUDA bench kernels by 1% (rope), rejected: the predicated blocks still branching are guarded memory accesses] 2.2.4 Lower predicated instructions to selects, not branches, when they
  are cheap.
- [x 2026-12-06: already native: shfl.sync.bfly/up/down with a full mask become simd_shuffle_xor / quad_shuffle_xor etc. (reduce_shfl, argmax)] 2.2.5 Shuffles (`shfl.sync`): use a single native op wherever the mask
  is full.
- [x 2026-12-07: cvt.inc cvt_fast covers f16 / bf16 / tf32 / e4m3 / e5m2 <-> f32 in rn / rz / rm / rp / rna, .relu / .sat / .satfinite, the integral roundings (rni.. .f32 / .f16, to every integer width; float -> 8/16-bit L16-E139) and f64 <- f32; the rest (scaled / packed mini-float formats, rs) keep the exact decode path] 2.2.6 Lower `cvt` rounding modes without calling helpers where the AIR
  intrinsic is exact.
- [x 2026-12-06: already so: emit.rs gives vector ld/st the vector's alignment (ptx_parser Type::layout), and they stay one xyzw device_load/store (swiglu)] 2.2.7 Vector `ld`/`st` (`.v2`/`.v4`): keep them as vector loads with
  alignment through to AIR.
- [x 2026-12-07: none left outside texture / TMA: emit.rs keeps volatile only for ld/st.volatile (PTX semantics) and the stack-overflow flag; memory.inc's are the mbarrier emulation's spin waits (must be volatile) and the TMA / bulk-tensor byte copies (tma_load_impl, cp.reduce.async.bulk.tensor, tensormap.*)] 2.2.8 Remove the volatile/byte-loop accesses that remain outside
  texture and TMA.
- [x 2026-12-07: L16-E190] 2.2.9 Leave canonical NaNs the backend already produces to the backend: in strict mode on AGX the helper library's x != x ? canonical : x on conversions (cvt.inc) is dropped (air_lower dropBackendCanonicalNaNs), attn_decode -2.1%; in fast mode rejected (L16-E191, attn_decode +2.7% by the backend's scheduling). Survey of the CUDA bench's remaining strict cost (2026-12-07): nbody's loop is one threadgroup_load, the arithmetic and rsqrt per body; q8_matvec / q4_matvec run the same in fast mode (22.8 us), bound by the q8_0 blocks' 2-byte-aligned loads (34-byte blocks: wider loads need the machine's unaligned-access behaviour, 2.1.1); attn_decode's strict / fast gap (107 / 72 us) is the backend's IEEE runs (denormals kept), not the lowering.

### 2.3 Code size and compile time
- [~ 2026-12-07: mma.sync compiles small today: m16n8k16 f32.f16 lowering 0.04 s + llvm-air2agx 0.12 s, a 9.3 KB object; m16n8k32 s8 0.02 + 0.02 s, 1.9 KB; the per-call-site copies matter only for the wgmma shapes, which no test or bench kernel here exercises] 2.3.1 wgmma/wmma: store the fixed-point dot products in a shared loop
  helper instead of copying them per call site (keep them bit-exact).
- [-] 2.3.2 (2026-12-07: not measurable here: the AGX simulator backend does not support textures (agx.rs: texture_heap_half), so only the Metal path, which needs the machine, compiles the sampler) tex-mip strict (7.4 MB of IR): split the sampler by filter mode
  at compile time when the descriptor is uniform and known.
- [x ZLUDA 'agx: an opt-in cache of compiled objects (ZLUDA_AGX_CACHE)'] 2.3.3 Cache compiled metallib/AGX objects on disk, keyed by PTX hash and
  flags, for driver launch latency.
- [~ 2026-12-07: the llvm-air2agx half is already so: compile_ptx emits one AIR module per kernel (zluda_air_lower's kernels[i].air) and llvm-air2agx runs one job per AIR module x processor in parallel (-j, default one per core); left: zluda_air_lower itself clones and optimizes the kernels one after another in one LLVMContext; its per-kernel copy is now of the kernel alone, not the whole module (L16-E188: 8 kernels 30 -> 6.5 ms), so what remains sequential is linear in the module; L16-E193: the inlining top-down, the module's lowering 117 -> 42 ms for 27 conversions, -11% over the 421 conformance programs] 2.3.4 Run `ptx2metallib` and `llvm-air2agx` on several modules in
  parallel when a module has many kernels.

### 2.4 Runtime and launcher
- [-] 2.4.1 (2026-12-07: nothing to pick for CUDA launches: the program fixes the block dimensions; agx.rs's num_registers (clamped 128..256) only sizes the functional model's register file, the timing model takes occupancy from the record's GPR count) Pick the threadgroup and cluster mapping from the kernel's GPR
  count: occupancy-aware launch.
- [-] 2.4.2 (measured and rejected: L16-E98, geomean +0.14% at best) Specialize launch-time constants (block dimensions) for kernels
  that read `ntid`, combined with uniform constants.
- [-] 2.4.3 (2026-12-07: not measurable here: on the simulator the temporaries (agx.rs launch: by-reference args copied into a 16-byte allocation) cost host time only, not device time; on hardware the Metal path would bind them with setBytes, which needs the machine) Avoid argument copies through temporary allocations for
  by-reference structs (agx.rs launch path).

### 2.5 BLAS
- [x 2026-12-07: the rule (32 x 32 tiles where they give >= 256 workgroups, else 16 x 16; split K for few tiles and a long k; gemm_tiny below 16) picks the faster tile at every boundary shape measured (16 / 32 us: 384^3 28.5 / 32.2, 512x256x512 32.0 / 40.6, 1024x128x256 18.5 / 23.0, 768x768x128 35.9 / 25.9, 512^3 61.5 / 46.5); no table needed] 2.5.1 SGEMM/HGEMM tile selection per shape: measure on the simulator
  and keep the best tiles in a table.
- [~ 2026-12-07: f32 sgemv N 2048^2 runs at ~340 GB/s (49.4 us), the bandwidth sdot reaches; little left for wider loads. Later: batched / small GEMVs by column-group count and kernel choice (L16-E186, E187: 64x64x1024 169.6 -> 55.4 us), complex GEMV column split and SIMD-group rows (E179, E180: cgemv N 2048^2 916.2 -> 124.1, T 306.6 -> 113.7), banded / packed / triangular level 2 (E172-E178)] 2.5.2 GEMV: use the q8/q4 matvec techniques (the vectorised
  loads of 1.2.3) in BLAS gemv kernels.
- [x 2026-12-07: pointer-array batches are one launch (aligned on the SIMD-group matrix kernel, small on the register-tiled one); evenly spaced pointer arrays take the strided paths (L16-E153, E155); trsmBatched likewise (E154)] 2.5.3 Batched GEMM: run batches in one launch instead of one launch per
  batch.
- [x 2026-12-07: already one launch each (ssum / samax1); 1M f32: sdot 28.3 us (8 MB read), snrm2 / sasum 15.9, isamax 17.1, the same bandwidth as saxpy (27.6)] 2.5.4 Reductions (asum, nrm2, dot): reduce within the SIMD group first,
  then use one atomic or a second pass.

---

## Part 3: Verification, test scale, simulator tooling and the metal-cpp path
Owns:
* `alive2/**`
* `PTX-formalization/**`
* `ZLUDA/zluda_metal/tests/**`: test runners, benches and stress tests
* `AGX-Performance-Simulator/**`, except its scheduler and shared-memory
  out-of-bounds model
* `metal-cpp/**`

**Taken by:** open.

### 3.1 alive2 coverage of the pipeline's optimizations
- [ ] 3.1.1 Run per-pass alive2 (`zluda_metal/tests/alive/opt_check.py
  --per-pass`) on every ptxconf program, and on stress files that previously
  hit the time cap, using longer SMT timeouts. Fix the gaps in the model.
- [x ZLUDA 'tests/alive: per-pass checks compile one module at a time' (-j 1); streaming the dump is still open] 3.1.1a Fix `opt_check.py --per-pass`. It runs llvm-air2agx without
  `-j 1`, so the IR dumps of a multi-kernel program interleave and the wrong
  module pairs are compared. That caused about 2,231 of 3,259 earlier
  "error" results, over 59 files, and may have checked some "correct" ones
  against the wrong pair. Pass `-j 1`, read the `-print-changed` dump as a
  stream rather than in memory (tex-mip went over 4 GB), then rerun the
  multi-kernel files. A fixed private copy and the file list are noted in
  the 2026-12-01 alive2 coverage report.
- [ ] 3.1.1b alive2 runs out of memory while encoding the tc-*/tcx/tcsp
  kernels; it ran out even at 12 GB. This needs an encoding change, not a
  flag. tex, tex-forms and tex-mip exceed alive2's function size limit
  (tex-mip has 57,041 instructions and 13,401 blocks), so check them per
  helper instead.
- [x part 1's session 2026-12-02] 3.1.2 Check the AGX-specific IR passes (AGXStrideLoopVersioning,
  AGXBatchGuardedLoads, AGXClusterLoopLoads) with alive2 by running
  `opt -passes=...` on the bench kernels' IR, before and after.
  Done (EXPERIMENTS L16-E38): all 30 bench kernels, both modes, the module before and after
  AGXClusterLoopLoads and AGXBatchGuardedLoads (`-print-before/-after`, `-j 1`), alive2 at unroll 0
  and 2; AGXStrideLoopVersioning (a new-PM pass) through `opt_check.py --per-pass --pass StrideLoop`.
  No INCORRECT anywhere. Open: alive2 cannot read `!invariant.load` (index_add_nc's E32 move rests
  on the PTX ld.global.nc contract, not a proof), and the stride pass's checks need > 120 s of SMT.
- [ ] 3.1.3 Model the remaining GPU intrinsics in `llvm_util/gpu.cpp`
  (simd shuffles, ballot, quad ops), so kernels that use them stop giving
  "unsupported" results.
- [ ] 3.1.4 Add FP-mode-aware checks: strict must be refinement-exact; fast
  should be checked with a tolerance or approximation mode where possible.

### 3.2 Larger test suites
- [ ] 3.2.1 Add more generated stress tests (638 today): random PTX kernels
  over every non-deprecated instruction form in PTX-formalization, checked
  against the reference interpreter.
- [ ] 3.2.2 Differential fuzzing: the same PTX in strict mode and in the
  interpreter, with random inputs, focused on edge values (denormals, NaN
  payloads, overflow).
- [ ] 3.2.3 Large kernels: multi-hundred-KB PTX (llm.c-style and
  CUTLASS-style shapes written by hand, no proprietary sources) to test
  compile-time scaling.
- [ ] 3.2.4 Bench: add kernels the suite lacks, e.g. FFT, histogram with
  shared atomics, flash-attention tile, int8 GEMM and stencil 3D.
- [ ] 3.2.5 Make gate runs faster: shard ptxconf over machines and cache
  compiled objects between strict and fast runs where the flags allow.

### 3.3 Simulator tooling (no scheduler or OOB model changes)
- [x simulator 'tests: the fragment setup no longer leaks into other tests'; a test-isolation bug: a fragment test's process-wide setup scaled other tests' cycles by 1.25; the simulation was deterministic] 3.3.1 Fix the flaky test
  `dispatch::tests::observed_peak_controls_partial_wave_and_launch_work`.
  It fails about 8 in 12 runs on HEAD.
- [ ] 3.3.2 Per-PC stall attribution in agx_cost output that part 1 can read,
  covering memory, ALU dependencies, fetch and wait.
- [~ released 2026-12-02: an ignored audit test, isa::tests::audit_decode_encode, is in the simulator; its first run found 24,939 of 89,685 same-form round trips changing an operand-field bit, mostly bits the text does not carry. Next: generate encodings from mesa.rs's forms, so that only meaningful bits count] 3.3.3 Audit the decoder against the encoder for every operand kind.
  This would have caught the cmpsel uniform bit-8 bug (5c33da6): round-trip
  every field over its full range.
- [x 0f0d6d0c] 3.3.4 Merge the simulator's unmerged `origin/claude/*`
  branches. Merged focused-franklin, partial-threadgroups, eager-ptolemy and
  jump-fetch. Skipped agx-cost-launch-inputs: an older copy of history from
  before the squashed import, with all its features already present.
  alive2's branches are merged too (10e431e).

### 3.4 metal-cpp path
- [ ] 3.4.1 Run the ZLUDA bench through metal-cpp's `METAL_ASAHI_DEVICE=sim`
  device and compare its results with ZLUDA's own launcher.
- [ ] 3.4.2 Check that metal-cpp's sim device fills `.agx.kernels` extensions
  6 (constants) and 7 (launch divisors) like ZLUDA's launcher (for 1.0.2).

---

## Needs real hardware (do not start without an M-series GPU)
- Simulator scheduler and functional-model concurrency:
  `AGX-Performance-Simulator/tasks/functional-model-concurrency.md`.
- Shared-memory out-of-bounds behaviour: the same file, and questions 5 and 6
  of `tasks/m2-run-checklist.md`.
- Confirm the model-only gains on hardware (conv3x3 load order, stride
  versioning) before tuning further for them.
