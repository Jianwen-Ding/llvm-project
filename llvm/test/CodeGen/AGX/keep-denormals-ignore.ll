; RUN: llc -mtriple=agx -mcpu=agx-g14c -stop-after=agx-strict-fp < %s | FileCheck %s
; RUN: llc -mtriple=agx -mcpu=agx-g14c -stop-after=agx-strict-fp -agx-ignore-keep-denormals < %s | FileCheck %s --check-prefix=IGN

; -agx-ignore-keep-denormals (measurement only) drops !agx.keep-denormals
; before lowering, so the op is the hardware instruction alone (subnormals
; flushed): an upper bound on what the keep-denormals guards cost.

; CHECK-LABEL: @k(
; CHECK: %s = fadd float %x, %y
; CHECK: br i1

; IGN-LABEL: @k(
; IGN: %s = fadd float %x, %y
; IGN-NOT: br i1
; IGN: store float %s

define void @k(ptr addrspace(1) %p, float %x, float %y) {
  %s = fadd float %x, %y, !agx.keep-denormals !0
  store float %s, ptr addrspace(1) %p
  ret void
}

!0 = !{}
