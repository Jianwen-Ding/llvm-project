; RUN: llc -mtriple=air -filetype=obj -air-output=air %s -o %t.air
; RUN: llvm-dis %t.air -o - | FileCheck %s

; A signed 64-bit multiply with overflow (Metal has none) takes the product's
; high word from 32-bit pieces, as the unsigned one does, corrected for the
; signs: it overflows iff that is not the low word's sign extension. No
; 64-bit division (Metal's compiler crashes on some; AGX: 139 instructions).

; CHECK-LABEL: define void @smulo(
; CHECK-NOT: div
; CHECK: [[LO:%[0-9]+]] = mul i64 [[X:%[0-9]+]], [[Y:%[0-9]+]]
; CHECK-DAG: ashr i64 [[X]], 63
; CHECK-DAG: ashr i64 [[Y]], 63
; CHECK-DAG: [[S:%[0-9]+]] = ashr i64 [[LO]], 63
; CHECK: icmp ne i64 {{%[0-9]+}}, [[S]]
; CHECK-NOT: div
; CHECK: ret void
define void @smulo(ptr addrspace(1) %in, ptr addrspace(1) %out, <3 x i32> "air-arg-name"="tid" %t) {
  %tid = extractelement <3 x i32> %t, i32 0
  %p = getelementptr i64, ptr addrspace(1) %in, i32 %tid
  %x = load i64, ptr addrspace(1) %p
  %q = getelementptr i64, ptr addrspace(1) %p, i32 1
  %y = load i64, ptr addrspace(1) %q
  %s = call { i64, i1 } @llvm.smul.with.overflow.i64(i64 %x, i64 %y)
  %v = extractvalue { i64, i1 } %s, 0
  %o = extractvalue { i64, i1 } %s, 1
  %r = select i1 %o, i64 0, i64 %v
  %po = getelementptr i64, ptr addrspace(1) %out, i32 %tid
  store i64 %r, ptr addrspace(1) %po
  ret void
}

declare { i64, i1 } @llvm.smul.with.overflow.i64(i64, i64)

!air.kernel = !{!0}
!0 = !{ptr @smulo, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"long", !"air.arg_name", !"in"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"long", !"air.arg_name", !"out"}
!5 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"tid"}
