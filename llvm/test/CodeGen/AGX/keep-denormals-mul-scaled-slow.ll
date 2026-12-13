; RUN: llc -mtriple=agx -mcpu=agx-g14c -stop-after=agx-strict-fp < %s | FileCheck %s
; RUN: llc -mtriple=agx -mcpu=agx-g14c -stop-after=agx-strict-fp -agx-ieee-mul-scaled-slow=false < %s | FileCheck %s --check-prefix=OFF
; RUN: llc -mtriple=agx -mcpu=agx-g14c -verify-machineinstrs < %s -o /dev/null

; A keep-denormals multiplication's slow path (-agx-ieee-mul-scaled-slow): the
; significands in [1, 2) (a denormal's from its fraction converted exactly)
; multiplied in hardware with the rounding error from an fma; a normal result
; is the product scaled by the exponents' sum, a denormal one the integer
; product 2^(e + 149) rounded to nearest even (roundeven, a tie settled by the
; error's sign). The software multiplication (64-bit significand product) is
; gone. ZLUDA's tests/ptxconf/extra/fmul_tiny.ptx runs 2048 such products.

; CHECK-LABEL: @k(
; CHECK: %m = fmul float %x, %y
; CHECK: br i1
; CHECK: uitofp i32
; CHECK: [[P:%.*]] = fmul float [[MX:%.*]], [[MY:%.*]]
; CHECK: [[NP:%.*]] = fneg float [[P]]
; CHECK: call float @llvm.fma.f32(float [[MX]], float [[MY]], float [[NP]])
; CHECK: call float @llvm.roundeven.f32(
; CHECK: fptoui float
; CHECK-NOT: mul i64
; CHECK: phi float [ %m,

; OFF-LABEL: @k(
; OFF: mul i64
define agx_kernel void @k(ptr addrspace(1) %p, float %x, float %y) {
  %m = fmul float %x, %y, !agx.keep-denormals !0
  store float %m, ptr addrspace(1) %p
  ret void
}
!0 = !{}
