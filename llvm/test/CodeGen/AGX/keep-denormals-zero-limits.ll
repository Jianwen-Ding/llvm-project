; RUN: llc -mtriple=agx -mcpu=agx-g13g -stop-after=agx-strict-fp -agx-ieee-zero-limits=1 < %s | FileCheck %s
; RUN: llc -mtriple=agx -mcpu=agx-g13g -stop-after=agx-strict-fp -agx-ieee-zero-limits=0 < %s | FileCheck %s --check-prefix=OFF
; RUN: llc -mtriple=agx -mcpu=agx-g14c -verify-machineinstrs -agx-ieee-zero-limits=1 < %s -o /dev/null

; A force f = q * r (r an rsqrt, rarely zero) in three accumulators
; a_k = fma(d_k, f, a_k) of one run (-agx-ieee-zero-limits): each product's
; tiny test compares |result| with a limit, -1 where a factor is zero (no
; result passes as tiny) and 2^-125 otherwise. f's limit, of q's zero test
; (f's own, -agx-ieee-run-product-zeros), is built once; each accumulator's
; is select(d_k == 0, -1, f's limit), and its test one compare-select into
; the run's condition. Without, each accumulator selects on f's zero test
; through the condition so far.

; CHECK-LABEL: define agx_kernel void @force(
; CHECK:         %f = fmul float %q, %r
; CHECK:         [[ZQ:%[0-9]+]] = icmp eq i32 {{.*}}, 16777214
; CHECK:         [[LF:%[0-9]+]] = select i1 [[ZQ]], float -1.000000e+00, float f0x01000000
; CHECK:         %ax = call float @llvm.fma.f32(float {{%[0-9a-z.]+}}, float %f, float %x)
; CHECK:         [[ZX:%[0-9]+]] = icmp eq i32 {{.*}}, 16777214
; CHECK:         [[LX:%[0-9]+]] = select i1 [[ZX]], float -1.000000e+00, float [[LF]]
; CHECK:         fcmp ule float %{{[0-9]+}}, [[LX]]
; CHECK:         %ay = call float @llvm.fma.f32(float {{%[0-9a-z.]+}}, float %f, float %y)
; CHECK:         select i1 %{{[0-9]+}}, float -1.000000e+00, float [[LF]]
; CHECK:         %az = call float @llvm.fma.f32(float {{%[0-9a-z.]+}}, float %f, float %z)
; CHECK:         select i1 %{{[0-9]+}}, float -1.000000e+00, float [[LF]]
; CHECK:         br i1
; OFF-LABEL: define agx_kernel void @force(
; OFF-NOT:       float -1.000000e+00
; OFF:           br i1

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
