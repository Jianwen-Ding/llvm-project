; RUN: llc -mtriple=agx -mcpu=agx-g13g -stop-after=agx-strict-fp < %s | FileCheck %s
; RUN: llc -mtriple=agx -mcpu=agx-g13g -stop-after=agx-strict-fp -agx-ieee-gran-conversions=0 < %s | FileCheck %s --check-prefix=OFF
; RUN: llc -mtriple=agx -mcpu=agx-g13g -stop-after=agx-strict-fp -agx-ieee-gran-shuffles=0 < %s | FileCheck %s --check-prefix=NOSHUF
; RUN: llc -mtriple=agx -mcpu=agx-g14c -verify-machineinstrs < %s -o /dev/null

; Dequantized dot products: loaded floats (a load group, its values tested
; for tiny ones into the thread's taint) times halves extended to float
; (multiples of 2^-24, -agx-ieee-gran-conversions) and integers converted to
; float (multiples of 1). Products and sums are multiples of 2^-87 while the
; taint is clear, so the fmul, the fma and the fadd test the taint
; (-agx-ieee-gran-safe-mul), not their results or operands.

; CHECK-LABEL: define agx_kernel void @dequant(
; CHECK:         call i32 @llvm.umax.i32
; CHECK-NOT:     f0x01000000
; CHECK-NOT:     f0x0D000000
; CHECK-NOT:     -536870911
; CHECK:         br i1 {{.*}}, !prof
; OFF-LABEL: define agx_kernel void @dequant(
; OFF:         f0x01000000

define agx_kernel void @dequant(ptr addrspace(1) %px, ptr addrspace(1) %out, half %h, i32 %k) #0 {
  %x = load <4 x float>, ptr addrspace(1) %px, align 16
  %x0 = extractelement <4 x float> %x, i64 0
  %x1 = extractelement <4 x float> %x, i64 1
  %x2 = extractelement <4 x float> %x, i64 2
  %x3 = extractelement <4 x float> %x, i64 3
  %d = fpext half %h to float
  %i = sitofp i32 %k to float
  %p0 = fmul float %x0, %d, !agx.keep-denormals !0
  %p1 = call float @llvm.fma.f32(float %x1, float %i, float %p0), !agx.keep-denormals !0
  %p2 = fmul float %x2, %d, !agx.keep-denormals !0
  %p3 = call float @llvm.fma.f32(float %x3, float %i, float %p2), !agx.keep-denormals !0
  %s = fadd float %p1, %p3, !agx.keep-denormals !0
  store float %s, ptr addrspace(1) %out
  ret void
}

; A sum of halves extended to float (multiples of 2^-24 whatever the inputs,
; -agx-ieee-gran-unconditional) reduced across the SIMD-group: the shuffled
; value is another lane's of the same float, so the additions need no test
; (-agx-ieee-gran-shuffles, L16-E245, E246).
; CHECK-LABEL: define agx_kernel void @reduce_halves(
; CHECK-NOT:     f0x0D000000
; CHECK-NOT:     -536870911
; CHECK-NOT:     br i1
; CHECK:         ret void
; NOSHUF-LABEL: define agx_kernel void @reduce_halves(
; NOSHUF:         %r = fadd float %s, %t, !agx.keep-denormals
; OFF-LABEL: define agx_kernel void @reduce_halves(
; OFF:         -536870911

define agx_kernel void @reduce_halves(ptr addrspace(1) %out, half %a, half %b) #0 {
  %x = fpext half %a to float
  %y = fpext half %b to float
  %s = fadd float %x, %y
  %i = bitcast float %s to i32
  %j = call i32 @llvm.agx.simd.shuffle.xor.i32(i32 %i, i32 16)
  %t = bitcast i32 %j to float
  %r = fadd float %s, %t, !agx.keep-denormals !0
  store float %r, ptr addrspace(1) %out
  ret void
}

declare i32 @llvm.agx.simd.shuffle.xor.i32(i32, i32)
declare float @llvm.fma.f32(float, float, float)

attributes #0 = { "denormal-fp-math-f32"="preserve-sign,preserve-sign" }
!0 = !{}
