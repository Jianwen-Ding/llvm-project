; RUN: llc -mtriple=agx -mcpu=agx-g13g -mattr=+canonical-nan -stop-after=agx-strict-fp < %s | FileCheck %s
; RUN: llc -mtriple=agx -mcpu=agx-g13g -mattr=+canonical-nan -agx-canonical-nan-unobserved-conversions=false -stop-after=agx-strict-fp < %s | FileCheck %s --check-prefix=OFF
; RUN: llc -mtriple=agx -mcpu=agx-g13g -mattr=+canonical-nan -verify-machineinstrs < %s -o /dev/null

; canonical-nan: a NaN result needs the canonical NaN only where a use sees
; its bits. A conversion to an integer does not (poison, or 0 when
; saturating), nor does an nnan operation (poison); a negation or absolute
; value leaves the question to its own uses.

; CHECK-LABEL: define agx_kernel void @conv(
; CHECK-NOT:     fcmp uno
; CHECK:         fptosi float %m to i32
; CHECK-NOT:     fcmp uno
; CHECK:         ret void
; OFF-LABEL: define agx_kernel void @conv(
; OFF:           fcmp uno float %m, %m
define agx_kernel void @conv(ptr addrspace(1) %out, float %a, float %b) {
  %m = fmul float %a, %b
  %i = fptosi float %m to i32
  %s = call i32 @llvm.fptosi.sat.i32.f32(float %m)
  %t = add i32 %i, %s
  store i32 %t, ptr addrspace(1) %out
  ret void
}

; CHECK-LABEL: define agx_kernel void @neg(
; CHECK-NOT:     fcmp uno float %m
; CHECK:         %r = fadd float %n, %f
; CHECK-NEXT:    fcmp uno float %r, %r
; OFF-LABEL: define agx_kernel void @neg(
; OFF:           fcmp uno float %m, %m
define agx_kernel void @neg(ptr addrspace(1) %out, float %a, float %b, float %c) {
  %m = fmul float %a, %b
  %n = fneg float %m
  %f = call float @llvm.fabs.f32(float %m)
  %r = fadd float %n, %f
  store float %r, ptr addrspace(1) %out
  ret void
}

; CHECK-LABEL: define agx_kernel void @nnan(
; CHECK-NOT:     fcmp uno
; CHECK:         ret void
define agx_kernel void @nnan(ptr addrspace(1) %out, float %a, float %b, float %c) {
  %m = fmul float %a, %b
  %r = fmul nnan float %m, %c
  store float %r, ptr addrspace(1) %out
  ret void
}

; A negation that is stored shows the NaN's bits.
; CHECK-LABEL: define agx_kernel void @negstore(
; CHECK:         %m = fmul float %a, %b
; CHECK-NEXT:    fcmp uno float %m, %m
define agx_kernel void @negstore(ptr addrspace(1) %out, float %a, float %b) {
  %m = fmul float %a, %b
  %n = fneg float %m
  store float %n, ptr addrspace(1) %out
  ret void
}

declare i32 @llvm.fptosi.sat.i32.f32(float)
declare float @llvm.fabs.f32(float)
