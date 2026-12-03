; RUN: llc -mtriple=agx -mcpu=agx-g13g -stop-after=agx-strict-fp < %s | FileCheck %s
; RUN: llc -mtriple=agx -mcpu=agx-g13g -stop-after=agx-strict-fp -agx-ieee-load-group-tests=0 < %s | FileCheck %s --check-prefix=OFF
; RUN: llc -mtriple=agx -mcpu=agx-g14c -verify-machineinstrs < %s -o /dev/null

; Two loaded vectors feeding an outer product of keep-denormals fmas (a
; register tile): the eight loaded values are tested for denormals once,
; where they are loaded (a minimum of (bits << 1) - 2), and the fmas' factors
; get comparisons with zero instead of class keys.

; CHECK-LABEL: define agx_kernel void @tile(
; CHECK:         %a = load <4 x float>
; CHECK-NEXT:    %b = load <4 x float>
; CHECK-COUNT-8: = extractelement
; CHECK:         shl i32 {{.*}}, 1
; CHECK:         call i32 @llvm.umin.i32
; CHECK:         [[FLAG:%[0-9]+]] = icmp ult i32 {{.*}}, 16777214
; CHECK:         %c00 = call float @llvm.fma.f32(float %a.i0, float %b.i0
; CHECK:         fcmp oeq float %a.i0, 0.000000e+00
; CHECK:         fcmp oeq float %b.i0, 0.000000e+00
; CHECK:         or i1 [[FLAG]],
; CHECK:         ret void
; OFF-LABEL: define agx_kernel void @tile(
; OFF-NOT:       icmp ult i32 {{.*}}, 16777214
; OFF:           ret void

define agx_kernel void @tile(ptr addrspace(3) %pa, ptr addrspace(3) %pb, ptr addrspace(1) %out) #0 {
  %a = load <4 x float>, ptr addrspace(3) %pa, align 16
  %a0 = extractelement <4 x float> %a, i64 0
  %a1 = extractelement <4 x float> %a, i64 1
  %a2 = extractelement <4 x float> %a, i64 2
  %a3 = extractelement <4 x float> %a, i64 3
  %b = load <4 x float>, ptr addrspace(3) %pb, align 16
  %b0 = extractelement <4 x float> %b, i64 0
  %b1 = extractelement <4 x float> %b, i64 1
  %b2 = extractelement <4 x float> %b, i64 2
  %b3 = extractelement <4 x float> %b, i64 3
  %c00 = call float @llvm.fma.f32(float %a0, float %b0, float 0.0), !agx.keep-denormals !0
  %c01 = call float @llvm.fma.f32(float %a0, float %b1, float %c00), !agx.keep-denormals !0
  %c02 = call float @llvm.fma.f32(float %a0, float %b2, float %c01), !agx.keep-denormals !0
  %c03 = call float @llvm.fma.f32(float %a0, float %b3, float %c02), !agx.keep-denormals !0
  %c10 = call float @llvm.fma.f32(float %a1, float %b0, float %c03), !agx.keep-denormals !0
  %c11 = call float @llvm.fma.f32(float %a1, float %b1, float %c10), !agx.keep-denormals !0
  %c12 = call float @llvm.fma.f32(float %a1, float %b2, float %c11), !agx.keep-denormals !0
  %c13 = call float @llvm.fma.f32(float %a1, float %b3, float %c12), !agx.keep-denormals !0
  %c20 = call float @llvm.fma.f32(float %a2, float %b0, float %c13), !agx.keep-denormals !0
  %c21 = call float @llvm.fma.f32(float %a2, float %b1, float %c20), !agx.keep-denormals !0
  %c22 = call float @llvm.fma.f32(float %a2, float %b2, float %c21), !agx.keep-denormals !0
  %c23 = call float @llvm.fma.f32(float %a2, float %b3, float %c22), !agx.keep-denormals !0
  %c30 = call float @llvm.fma.f32(float %a3, float %b0, float %c23), !agx.keep-denormals !0
  %c31 = call float @llvm.fma.f32(float %a3, float %b1, float %c30), !agx.keep-denormals !0
  %c32 = call float @llvm.fma.f32(float %a3, float %b2, float %c31), !agx.keep-denormals !0
  %c33 = call float @llvm.fma.f32(float %a3, float %b3, float %c32), !agx.keep-denormals !0
  store float %c33, ptr addrspace(1) %out
  ret void
}

; A value used by a single fma: no group (the test would cost what it saves).
; CHECK-LABEL: define agx_kernel void @single(
; CHECK-NOT:     icmp ult i32 {{.*}}, 16777214
; CHECK:         ret void

define agx_kernel void @single(ptr addrspace(3) %pa, ptr addrspace(1) %out, float %y, float %z) #0 {
  %a = load float, ptr addrspace(3) %pa
  %r = call float @llvm.fma.f32(float %a, float %y, float %z), !agx.keep-denormals !0
  store float %r, ptr addrspace(1) %out
  ret void
}

declare float @llvm.fma.f32(float, float, float)

attributes #0 = { "denormal-fp-math-f32"="preserve-sign,preserve-sign" }

!0 = !{}
