; RUN: llc -mtriple=agx -mcpu=agx-g14c -stop-after=agx-codegenprepare < %s | FileCheck %s

; A divisor that only looks like a front end's guard, (g + 1 <u 2) ? 1 : z with
; z not g, is divided by as it is: its -1 gives -x, not the x of a guarded
; division (the guard's matcher used to leave g bound after failing).

; CHECK-LABEL: define agx_kernel void @sd(
; CHECK-NOT: icmp eq i32 %d, -1
; CHECK: [[Z:%[0-9]+]] = icmp eq i32 %d, 0
; CHECK-NEXT: %q = select i1 [[Z]], i32 -1, i32 %{{[0-9]+}}
define agx_kernel void @sd(ptr addrspace(1) %p, i32 %a, i32 %g, i32 %z) {
  %g1 = add i32 %g, 1
  %c = icmp ult i32 %g1, 2
  %d = select i1 %c, i32 1, i32 %z
  %q = sdiv i32 %a, %d
  store i32 %q, ptr addrspace(1) %p
  ret void
}
