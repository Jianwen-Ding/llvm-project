; RUN: llc -mtriple=agx -mcpu=agx-g13g -stop-before=agx-strict-fp < %s | FileCheck %s --check-prefix=IN
; RUN: llc -mtriple=agx -mcpu=agx-g13g -stop-after=agx-strict-fp < %s | FileCheck %s
; RUN: llc -mtriple=agx -mcpu=agx-g13g -stop-after=agx-strict-fp -agx-ieee-exp2-absorbs=0 < %s | FileCheck %s --check-prefix=OFF
; RUN: llc -mtriple=agx -mcpu=agx-g14c -verify-machineinstrs < %s -o /dev/null

; exp2((a - b) * c) with |c| <= 2 (a softmax's exp(x - max)): flushing the
; subtraction's or the product's denormals cannot change the exp2, which is
; 1.0 for every argument below 2^-99, so the two stay the hardware's.

; IN-LABEL: define agx_kernel void @softmax_exp(
; IN:         %d = fsub float %x, %m, !agx.keep-denormals
; CHECK-LABEL: define agx_kernel void @softmax_exp(
; CHECK:         %d = fsub float %x, %m, !agx.keep-denormals !0, !air.flush.harmless
; CHECK-NEXT:    %t = fmul float %d, f0x3FB8AA3B, !agx.keep-denormals !0, !air.flush.harmless
; CHECK-NEXT:    call afn float @llvm.exp2.f32(float %t)
; OFF-LABEL: define agx_kernel void @softmax_exp(
; OFF-NOT:     air.flush.harmless

define agx_kernel void @softmax_exp(ptr addrspace(1) %out, float %x, float %m) #0 {
  %d = fsub float %x, %m, !agx.keep-denormals !0
  %t = fmul float %d, 0x3FF7154760000000, !agx.keep-denormals !0
  %e = call afn float @llvm.exp2.f32(float %t), !agx.keep-denormals !0
  store float %e, ptr addrspace(1) %out
  ret void
}

; A factor above 2, or a subtraction used twice: checked as before.
; CHECK-LABEL: define agx_kernel void @not_absorbed(
; CHECK-NOT:     air.flush.harmless
; CHECK:         ret void

define agx_kernel void @not_absorbed(ptr addrspace(1) %out, float %x, float %m) #0 {
  %d = fsub float %x, %m, !agx.keep-denormals !0
  %t = fmul float %d, 4.0, !agx.keep-denormals !0
  %e = call afn float @llvm.exp2.f32(float %t), !agx.keep-denormals !0
  %d2 = fsub float %x, %m, !agx.keep-denormals !0
  %e2 = call afn float @llvm.exp2.f32(float %d2), !agx.keep-denormals !0
  %s = fadd float %e, %e2, !agx.keep-denormals !0
  %u = fadd float %s, %d2, !agx.keep-denormals !0
  store float %u, ptr addrspace(1) %out
  ret void
}

declare float @llvm.exp2.f32(float)

attributes #0 = { "denormal-fp-math-f32"="preserve-sign" }
!0 = !{}
