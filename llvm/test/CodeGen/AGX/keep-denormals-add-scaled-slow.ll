; RUN: llc -mtriple=agx -mcpu=agx-g14c -stop-after=agx-strict-fp < %s | FileCheck %s
; RUN: llc -mtriple=agx -mcpu=agx-g14c -stop-after=agx-strict-fp -agx-ieee-add-scaled-slow=false < %s | FileCheck %s --check-prefix=OFF
; RUN: llc -mtriple=agx -mcpu=agx-g14c -verify-machineinstrs < %s -o /dev/null

; A keep-denormals addition's slow path (-agx-ieee-add-scaled-slow): both
; operands below 2^-62 are scaled by 2^64 (a denormal from its fraction
; converted exactly, times 2^-85), added in hardware (exact where the result
; is denormal) and scaled back by 2^-64 (a denormal sum as the integer
; |s| 2^85); otherwise the hardware's sum, the instruction itself. ZLUDA's
; tests/ptxconf/extra/fadd_tiny.ptx runs 1024 such sums and differences.

; CHECK-LABEL: @k(
; CHECK: %s = fsub float %x, %y
; CHECK: br i1
; CHECK: uitofp i32
; CHECK: fmul float {{.*}}, f0x15000000
; CHECK: fmul float %x, f0x5F800000
; CHECK: fmul float %y, f0x5F800000
; CHECK: [[S:%.*]] = fsub float
; CHECK: fmul float {{.*}}, f0x6A000000
; CHECK: fptoui float
; CHECK: fmul float [[S]], f0x1F800000
; CHECK: [[R:%.*]] = select i1 {{.*}}, float {{.*}}, float %s
; CHECK-NOT: fsub float %x, %y
; CHECK: phi float [ %s, {{.*}} ], [ [[R]],

; OFF-LABEL: @k(
; OFF: ctlz
define agx_kernel void @k(ptr addrspace(1) %p, float %x, float %y) {
  %s = fsub float %x, %y, !agx.keep-denormals !0
  store float %s, ptr addrspace(1) %p
  ret void
}
!0 = !{}
