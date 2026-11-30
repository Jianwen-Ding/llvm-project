; RUN: llc -mtriple=agx -mcpu=agx-g13g -agx-ieee-group-limit=3 -stop-after=agx-strict-fp < %s | FileCheck %s
; RUN: llc -mtriple=agx -mcpu=agx-g13g -agx-ieee-group-limit=3 -verify-machineinstrs < %s -o /dev/null

; A run's results reach a later run through phis of their hardware values
; (never denormal) and of the exact path's. Where a later run takes three or
; more of them, the earlier run's condition (whether it took its exact path)
; stands for their denormal tests, once, instead of a test of each one's bits.

; CHECK-LABEL: define agx_kernel void @acc(
; CHECK:         br i1 [[BAD:%[0-9]+]], label %{{[0-9]+}}, label %{{[0-9]+}}, !prof
; CHECK:         [[A:%[0-9]+]] = phi float [ %a, %0 ]
; CHECK:         %d = call float @llvm.fma.f32(float %p, float %q, float [[A]])
; CHECK-NEXT:    bitcast float %p to i32
; CHECK-NEXT:    bitcast float %q to i32
; CHECK-NEXT:    [[AB:%[0-9]+]] = bitcast float [[A]] to i32
; CHECK-NOT:     shl i32 [[AB]]
; CHECK:         or i1 %{{[0-9]+}}, [[BAD]]
; CHECK-NOT:     shl i32 [[AB]]
; CHECK:         %e = call float @llvm.fma.f32
define agx_kernel void @acc(ptr addrspace(1) %out, float %x, float %y, float %z, float %w, float %p, float %q) {
  %a = fmul float %x, %y, !agx.keep-denormals !0
  %b = fmul float %y, %z, !agx.keep-denormals !0
  %c = fmul float %z, %w, !agx.keep-denormals !0
  %d = call float @llvm.fma.f32(float %p, float %q, float %a), !agx.keep-denormals !0
  %e = call float @llvm.fma.f32(float %p, float %q, float %b), !agx.keep-denormals !0
  %f = call float @llvm.fma.f32(float %p, float %q, float %c), !agx.keep-denormals !0
  store float %d, ptr addrspace(1) %out
  %o1 = getelementptr float, ptr addrspace(1) %out, i32 1
  store float %e, ptr addrspace(1) %o1
  %o2 = getelementptr float, ptr addrspace(1) %out, i32 2
  store float %f, ptr addrspace(1) %o2
  ret void
}

declare float @llvm.fma.f32(float, float, float)
!0 = !{}
