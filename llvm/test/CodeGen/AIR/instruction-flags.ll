; RUN: llc -mtriple=air -filetype=obj -air-output=air %s -o %t.air
; RUN: llvm-dis %t.air -o - | FileCheck %s

; The AIR writer keeps the optional flags of binary operators and float
; compares: fast-math flags (fdiv arcp lets the backends use a reciprocal),
; nuw / nsw and exact.

; CHECK-LABEL: define void @flags(
; CHECK: fdiv arcp float
; CHECK: fadd fast float
; CHECK: fmul nnan nsz float
; CHECK: fcmp nnan olt float
; CHECK: shl nuw nsw i32
; CHECK: add nsw i32
; CHECK: sdiv exact i32
; CHECK: lshr exact i32
; CHECK: sub i32
define void @flags(ptr addrspace(1) %in, ptr addrspace(1) %out, <3 x i32> "air-arg-name"="tid" %t) {
  %tid = extractelement <3 x i32> %t, i32 0
  %p = getelementptr float, ptr addrspace(1) %in, i32 %tid
  %a = load float, ptr addrspace(1) %p
  %d = fdiv arcp float 1.0, %a
  %s = fadd fast float %d, %a
  %m = fmul nnan nsz float %s, %a
  %c = fcmp nnan olt float %m, 0.0
  %f = select i1 %c, float %m, float %a
  %i = shl nuw nsw i32 %tid, 2
  %j = add nsw i32 %i, 4
  %q = sdiv exact i32 %j, 4
  %r = lshr exact i32 %q, 1
  %k = sub i32 %r, 1
  %po = getelementptr float, ptr addrspace(1) %out, i32 %k
  store float %f, ptr addrspace(1) %po
  ret void
}

!air.kernel = !{!0}
!0 = !{ptr @flags, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"in"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!5 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"tid"}
