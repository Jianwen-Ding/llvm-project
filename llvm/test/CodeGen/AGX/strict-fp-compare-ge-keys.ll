; RUN: llc -mtriple=agx -mcpu=agx-g13g -stop-after=agx-strict-fp < %s | FileCheck %s
; RUN: llc -mtriple=agx -mcpu=agx-g13g -verify-machineinstrs < %s -o /dev/null

; With IEEE denormals, an ordered < <= > >= is the hardware's <= / >= (false
; for a NaN; flushing is monotonic, so it holds wherever the exact comparison
; does) and the integer keys' order (-0 equals +0): no select on the
; hardware's equality. Unordered comparisons keep that select.

; CHECK-LABEL: define agx_kernel void @gt(
; CHECK-NOT:     fcmp oeq
; CHECK:         [[XK:%.*]] = select i1 {{.*}}, i32 {{.*}}, i32 [[XB:%.*]]
; CHECK:         [[YK:%.*]] = select i1 {{.*}}, i32 {{.*}}, i32 [[YB:%.*]]
; CHECK-NEXT:    [[K:%.*]] = icmp sgt i32 [[XK]], [[YK]]
; CHECK-NEXT:    [[HW:%.*]] = fcmp oge float %x, %y
; CHECK-NEXT:    and i1 [[HW]], [[K]]
define agx_kernel void @gt(ptr addrspace(1) %out, float %x, float %y) {
  %c = fcmp ogt float %x, %y, !agx.keep-denormals !0
  %z = zext i1 %c to i32
  store i32 %z, ptr addrspace(1) %out
  ret void
}

; CHECK-LABEL: define agx_kernel void @le(
; CHECK-NOT:     fcmp oeq
; CHECK:         [[K:%.*]] = icmp sle i32
; CHECK-NEXT:    [[HW:%.*]] = fcmp ole float %x, %y
; CHECK-NEXT:    and i1 [[HW]], [[K]]
define agx_kernel void @le(ptr addrspace(1) %out, float %x, float %y) {
  %c = fcmp ole float %x, %y, !agx.keep-denormals !0
  %z = zext i1 %c to i32
  store i32 %z, ptr addrspace(1) %out
  ret void
}

; CHECK-LABEL: define agx_kernel void @ugt(
; CHECK:         [[EQ:%.*]] = fcmp oeq float %x, %y
; CHECK:         select i1 [[EQ]], i1 {{.*}}, i1 %c
define agx_kernel void @ugt(ptr addrspace(1) %out, float %x, float %y) {
  %c = fcmp ugt float %x, %y, !agx.keep-denormals !0
  %z = zext i1 %c to i32
  store i32 %z, ptr addrspace(1) %out
  ret void
}

!0 = !{}
