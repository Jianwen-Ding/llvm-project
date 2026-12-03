; RUN: llc -mtriple=agx -mcpu=agx-g13g -stop-after=agx-strict-fp < %s | FileCheck %s
; RUN: llc -mtriple=agx -mcpu=agx-g13g -agx-ieee-group-device-load-live-ins=8 -stop-after=agx-strict-fp < %s | FileCheck %s --check-prefix=WIDE
; RUN: llc -mtriple=agx -mcpu=agx-g13g -verify-machineinstrs < %s -o /dev/null

; A run of IEEE operations checked together starts only once all its live-ins
; are available. Device loads take long to arrive, so a run takes at most
; three of them (-agx-ieee-group-device-load-live-ins): the sum of five loads
; is two runs, the first starting after three loads, not five.

; CHECK-LABEL: @sum5(
; CHECK:         %a0 = fadd float %s, %l0
; CHECK-NOT:     br i1
; CHECK:         %a2 = fadd float %a1, %l2
; CHECK-NOT:     %a3 =
; CHECK:         br i1 {{.*}}, !prof
; CHECK:         %a3 = fadd float
; CHECK-NOT:     br i1
; CHECK:         %a4 = fadd float %a3, %l4

; WIDE-LABEL:    @sum5(
; WIDE:          %a0 = fadd float %s, %l0
; WIDE-NOT:      br i1
; WIDE:          %a4 = fadd float %a3, %l4

define agx_kernel void @sum5(ptr addrspace(1) %x0, ptr addrspace(1) %x1, ptr addrspace(1) %x2, ptr addrspace(1) %x3, ptr addrspace(1) %x4, ptr addrspace(1) %out, float %s) {
  %l0 = load float, ptr addrspace(1) %x0, align 4
  %l1 = load float, ptr addrspace(1) %x1, align 4
  %l2 = load float, ptr addrspace(1) %x2, align 4
  %l3 = load float, ptr addrspace(1) %x3, align 4
  %l4 = load float, ptr addrspace(1) %x4, align 4
  %a0 = fadd float %s, %l0, !agx.keep-denormals !0
  %a1 = fadd float %a0, %l1, !agx.keep-denormals !0
  %a2 = fadd float %a1, %l2, !agx.keep-denormals !0
  %a3 = fadd float %a2, %l3, !agx.keep-denormals !0
  %a4 = fadd float %a3, %l4, !agx.keep-denormals !0
  store float %a4, ptr addrspace(1) %out
  ret void
}

!0 = !{}
