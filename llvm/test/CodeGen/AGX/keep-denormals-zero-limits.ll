; RUN: llc -mtriple=agx -mcpu=agx-g13g -stop-after=agx-strict-fp < %s | FileCheck %s

; A force f = q * r (r an rsqrt, rarely zero) in three accumulators
; a_k = fma(d_k, f, a_k) of one run: each accumulator selects on f's zero
; test (q's: where the check passes, f is zero only where q is) through the
; condition so far, not on a limit of -1 where a factor is zero.

; CHECK-LABEL: define agx_kernel void @force(
; CHECK-NOT:       float -1.000000e+00
; CHECK:           br i1

define agx_kernel void @force(ptr addrspace(1) %out, ptr addrspace(1) %in, float %s, float %x, float %y, float %z) #0 {
  %q = load float, ptr addrspace(1) %in
  %pd = getelementptr float, ptr addrspace(1) %in, i32 1
  %v = load <3 x float>, ptr addrspace(1) %pd
  %dx = extractelement <3 x float> %v, i32 0
  %dy = extractelement <3 x float> %v, i32 1
  %dz = extractelement <3 x float> %v, i32 2
  %r = call float @llvm.agx.rsqrt.f32(float %s)
  %f = fmul float %q, %r, !agx.keep-denormals !0
  %ax = call float @llvm.fma.f32(float %dx, float %f, float %x), !agx.keep-denormals !0
  %ay = call float @llvm.fma.f32(float %dy, float %f, float %y), !agx.keep-denormals !0
  %az = call float @llvm.fma.f32(float %dz, float %f, float %z), !agx.keep-denormals !0
  store float %ax, ptr addrspace(1) %out
  %o1 = getelementptr float, ptr addrspace(1) %out, i32 1
  store float %ay, ptr addrspace(1) %o1
  %o2 = getelementptr float, ptr addrspace(1) %out, i32 2
  store float %az, ptr addrspace(1) %o2
  ret void
}

declare float @llvm.agx.rsqrt.f32(float)
declare float @llvm.fma.f32(float, float, float)

attributes #0 = { "denormal-fp-math-f32"="preserve-sign,preserve-sign" }

!0 = !{}
