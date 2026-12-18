; RUN: opt -mtriple=agx -mcpu=agx-g14c -passes=agx-wrap-exit-loops -S < %s | FileCheck %s
; RUN: opt -mtriple=agx -mcpu=agx-g14c -O3 -S < %s | FileCheck %s --check-prefix=O3
; RUN: opt -mtriple=agx -mcpu=agx-g14c -O3 -agx-wrap-exit-loops=0 -S < %s | FileCheck %s --check-prefix=OFF
; RUN: llc -mtriple=agx -mcpu=agx-g14c -O3 -verify-machineinstrs < %s -o /dev/null

; for (c = lane; c < 64; c += 32) t[c] = a[c], as loop strength reduction
; writes it before PTX: an index i = c - 64 from lane - 32 (or lane, -32) up,
; continued while i + 32 wraps (i >u -33). Its start is in [-32, -1], so the
; test is i < 0, which scalar evolution counts: at most two trips, which the
; unrolling preferences unroll whole (a tile copy), both loads ahead of the
; stores.

; CHECK-LABEL: @lane_copy(
; CHECK:         %cont.sign = icmp slt i32 %i, 0
; CHECK-NEXT:    br i1 %cont.sign, label %loop, label %exit

; O3-LABEL: @lane_copy(
; O3-NOT:      phi
; O3:          load float
; O3:          load float
; O3-NOT:      br
; O3:          ret void

; OFF-LABEL: @lane_copy(
; OFF:         %i = phi i32
; OFF:         icmp ugt i32 %i, -33

define agx_kernel void @lane_copy(ptr addrspace(1) %a, ptr addrspace(3) %t) {
entry:
  %tid = call i32 @llvm.agx.thread.position.in.threadgroup.x()
  %start = or i32 %tid, -32
  br label %loop

loop:
  %i = phi i32 [ %start, %entry ], [ %i.next, %loop ]
  %c = add i32 %i, 32
  %ce = sext i32 %c to i64
  %src = getelementptr float, ptr addrspace(1) %a, i64 %ce
  %v = load float, ptr addrspace(1) %src, align 4
  %dst = getelementptr float, ptr addrspace(3) %t, i32 %c
  store float %v, ptr addrspace(3) %dst, align 4
  %i.next = add i32 %i, 32
  %cont = icmp ugt i32 %i, -33
  br i1 %cont, label %loop, label %exit

exit:
  ret void
}

; The start may be below -32 (or lane, -64): i >u -33 fails at once there, so
; the test stays.

; CHECK-LABEL: @start_below(
; CHECK:         %cont = icmp ugt i32 %i, -33

define agx_kernel void @start_below(ptr addrspace(1) %a, ptr addrspace(3) %t) {
entry:
  %tid = call i32 @llvm.agx.thread.position.in.threadgroup.x()
  %start = or i32 %tid, -64
  br label %loop

loop:
  %i = phi i32 [ %start, %entry ], [ %i.next, %loop ]
  %c = add i32 %i, 64
  %ce = sext i32 %c to i64
  %src = getelementptr float, ptr addrspace(1) %a, i64 %ce
  %v = load float, ptr addrspace(1) %src, align 4
  %dst = getelementptr float, ptr addrspace(3) %t, i32 %c
  store float %v, ptr addrspace(3) %dst, align 4
  %i.next = add i32 %i, 32
  %cont = icmp ugt i32 %i, -33
  br i1 %cont, label %loop, label %exit

exit:
  ret void
}

declare i32 @llvm.agx.thread.position.in.threadgroup.x()
