; RUN: llc -mtriple=agx -mcpu=agx-g13g -stop-after=agx-strict-fp < %s | FileCheck %s
; RUN: llc -mtriple=agx -mcpu=agx-g13g -stop-after=agx-strict-fp -agx-ieee-flushed-results=0 < %s | FileCheck %s --check-prefix=OFF
; RUN: llc -mtriple=agx -mcpu=agx-g14c -verify-machineinstrs < %s -o /dev/null

; In a function that flushes float denormals, an untagged addition stays the
; hardware's, which flushes its result: an rsqrt tagged !agx.keep-denormals of
; it needs no denormal scaling of its operand (a front end's x + 0.001f, which
; it left untagged as the flush cannot change it, before a softening rsqrt).

; CHECK-LABEL: define agx_kernel void @soften(
; CHECK:         %r2 = fadd float %{{[0-9]+}}, 1.000000e-03
; CHECK-NEXT:    %r = call float @llvm.agx.rsqrt.f32(float %r2)
; CHECK-NEXT:    store float %r,
; OFF-LABEL: define agx_kernel void @soften(
; OFF:         %r = call float @llvm.agx.rsqrt.f32(float %r2)
; OFF:         fmul float %r2, f0x5F800000

define agx_kernel void @soften(ptr addrspace(1) %out, float %a, float %b) #0 {
  %s = call float @llvm.fma.f32(float %a, float %a, float %b), !agx.keep-denormals !0
  %r2 = fadd float %s, 1.000000e-03
  %r = call float @llvm.agx.rsqrt.f32(float %r2), !agx.keep-denormals !0
  store float %r, ptr addrspace(1) %out
  ret void
}

; A tagged addition keeps its denormal results: the rsqrt still scales.
; CHECK-LABEL: define agx_kernel void @tagged(
; CHECK:         fmul float {{.*}}, f0x5F800000

define agx_kernel void @tagged(ptr addrspace(1) %out, float %a, float %b) #0 {
  %s = fadd float %a, %b, !agx.keep-denormals !0
  %r = call float @llvm.agx.rsqrt.f32(float %s), !agx.keep-denormals !0
  store float %r, ptr addrspace(1) %out
  ret void
}

declare float @llvm.fma.f32(float, float, float)
declare float @llvm.agx.rsqrt.f32(float)

attributes #0 = { "denormal-fp-math-f32"="preserve-sign" }
!0 = !{}
