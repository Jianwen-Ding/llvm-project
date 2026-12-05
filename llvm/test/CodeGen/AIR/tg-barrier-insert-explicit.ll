; A module with the flag air.explicit-barriers has every barrier its program
; needs (PTX's bar.sync through ZLUDA): AIRTGBarrierInsert adds none to it, not
; before the first threadgroup store of a block, not between a threadgroup
; load and a store, and not between a store and a load. It still removes the
; second of two adjacent barriers. Without the flag, the same functions get
; the barriers of tg-barrier-insert.ll and tg-barrier-insert-raw.ll.
; RUN: llc -mtriple=air %s -o - | FileCheck %s
; RUN: sed -e '/air.explicit-barriers/d' -e 's/^!llvm.module.flags = .*//' %s \
; RUN:   | llc -mtriple=air -o - | FileCheck %s --check-prefix=HEURISTIC

; CHECK-LABEL: define void @scan_step
; CHECK: call void @air.wg.barrier(i32 0, i32 1)
; CHECK-NOT: call void @air.wg.barrier
; CHECK: load i32, ptr addrspace(3)
; CHECK-NOT: call void @air.wg.barrier
; CHECK: store i32 %s, ptr addrspace(3)
; CHECK-NEXT: call void @air.wg.barrier(i32 0, i32 1)
; CHECK-NOT: call void @air.wg.barrier
; CHECK: ret void

; HEURISTIC-LABEL: define void @scan_step
; HEURISTIC: load i32, ptr addrspace(3)
; HEURISTIC: call void @air.wg.barrier(i32 2, i32 1)
; HEURISTIC-NOT: call void @air.wg.barrier
; HEURISTIC: store i32 %s, ptr addrspace(3)

; CHECK-LABEL: define void @adjacent
; CHECK: call void @air.wg.barrier(i32 0, i32 1)
; CHECK-NOT: call void @air.wg.barrier
; CHECK: ret void

@tg = internal addrspace(3) global [64 x i32] undef, align 4

declare { i32, i32, i32 } @air.thread_position_in_threadgroup.v3i32()
declare void @air.wg.barrier(i32, i32)

; One step of a Hillis-Steele scan, as PTX writes it: every access to another
; thread's element is ordered by bar.sync already.
define void @scan_step(ptr addrspace(1) %in, ptr addrspace(1) %out) {
entry:
  %lt = call { i32, i32, i32 } @air.thread_position_in_threadgroup.v3i32()
  %lid = extractvalue { i32, i32, i32 } %lt, 0
  %ip = getelementptr i32, ptr addrspace(1) %in, i32 %lid
  %v = load i32, ptr addrspace(1) %ip
  %sp = getelementptr [64 x i32], ptr addrspace(3) @tg, i32 0, i32 %lid
  call void @air.wg.barrier(i32 0, i32 1)
  %own = load i32, ptr addrspace(3) %sp
  %s = add i32 %own, %v
  store i32 %s, ptr addrspace(3) %sp
  call void @air.wg.barrier(i32 0, i32 1)
  %op = getelementptr i32, ptr addrspace(1) %out, i32 %lid
  %r = load i32, ptr addrspace(3) %sp
  store i32 %r, ptr addrspace(1) %op
  ret void
}

define void @adjacent(ptr addrspace(1) %out) {
entry:
  call void @air.wg.barrier(i32 0, i32 1)
  call void @air.wg.barrier(i32 0, i32 1)
  store i32 1, ptr addrspace(1) %out
  ret void
}

!llvm.module.flags = !{!0}
!0 = !{i32 1, !"air.explicit-barriers", i32 1}
