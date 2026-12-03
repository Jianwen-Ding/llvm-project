; RUN: opt -mtriple=agx -mcpu=agx-g14c -passes=agx-stride-loop-versioning -S < %s | FileCheck %s
; RUN: opt -mtriple=agx -mcpu=agx-g14c -passes=agx-stride-loop-versioning -agx-stride-loop-trip-counter=0 -S < %s | FileCheck %s --check-prefix=NOCNT
; RUN: opt -mtriple=agx -mcpu=agx-g14c -passes=agx-stride-loop-versioning -agx-device-unroll-runtime-tg-atomics=0 -S < %s | FileCheck %s --check-prefix=OFF
; RUN: llc -mtriple=agx -mcpu=agx-g14c -O3 -stop-after=agx-cluster-loop-loads < %s | FileCheck %s --check-prefix=CLUSTER
; RUN: llc -mtriple=agx -mcpu=agx-g14c -O3 -stop-after=agx-cluster-loop-loads -agx-loop-loads-past-threadgroup-atomics=0 < %s | FileCheck %s --check-prefix=NOTG
; RUN: llc -mtriple=agx -mcpu=agx-g14c -O3 -verify-machineinstrs < %s -o /dev/null

; A grid-stride histogram: a device load, a relaxed threadgroup atomic per
; element. The unrolling preferences take it as light work (the atomic
; cannot touch device memory), so it is versioned on its index not
; wrapping. Scalar evolution cannot count the copy (the volatile atomic
; gives no proof the index's nsw step is reached), so the copy exits on a
; unit-step counter against its trip count, which the unroller can unroll.

; CHECK-LABEL: @hist(
; CHECK:         %trips = add i32 %{{.*}}, 1
; CHECK:         %trip = phi i32 [ 0, %{{.*}} ], [ %trip.next, %loop ]
; CHECK:         %trip.next = add nuw i32 %trip, 1
; CHECK:         icmp ult i32 %trip.next, %trips
; NOCNT-LABEL: @hist(
; NOCNT-NOT:     %trip
; OFF-LABEL: @hist(
; OFF-NOT:       stride.counted

define agx_kernel void @hist(ptr addrspace(1) %keys, i32 %start, i32 %s, i32 %n) {
entry:
  %c0 = icmp slt i32 %start, %n
  br i1 %c0, label %loop, label %exit

loop:
  %i = phi i32 [ %start, %entry ], [ %i.next, %loop ]
  %w = sext i32 %i to i64
  %p = getelementptr i32, ptr addrspace(1) %keys, i64 %w
  %k = load i32, ptr addrspace(1) %p, align 4
  %d = and i32 %k, 15
  %h = getelementptr i32, ptr addrspace(3) @h, i32 %d
  %a = atomicrmw volatile add ptr addrspace(3) %h, i32 1 syncscope("workgroup") monotonic, align 4
  %i.next = add i32 %i, %s
  %c = icmp slt i32 %i.next, %n
  br i1 %c, label %loop, label %exit

exit:
  ret void
}

; Unrolled, the second copy's device load moves ahead of the first copy's
; threadgroup atomic (AGXClusterLoopLoads): no device load reads
; threadgroup memory.
; CLUSTER-LABEL: @hist2(
; CLUSTER-DAG:   %k0 = load i32, ptr addrspace(1)
; CLUSTER-DAG:   %k1 = load i32, ptr addrspace(1)
; CLUSTER:       atomicrmw volatile add ptr addrspace(3) %h0
; CLUSTER:       atomicrmw volatile add ptr addrspace(3) %h1
; NOTG-LABEL: @hist2(
; NOTG:          atomicrmw volatile add ptr addrspace(3) %h0
; NOTG:          %k1 = load i32, ptr addrspace(1)
define agx_kernel void @hist2(ptr addrspace(1) %keys, i32 %s, i32 %n) {
entry:
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %loop ]
  %p0 = getelementptr i32, ptr addrspace(1) %keys, i32 %i
  %k0 = load i32, ptr addrspace(1) %p0, align 4
  %d0 = and i32 %k0, 15
  %h0 = getelementptr i32, ptr addrspace(3) @h, i32 %d0
  %a0 = atomicrmw volatile add ptr addrspace(3) %h0, i32 1 syncscope("workgroup") monotonic, align 4
  %i1 = add nsw i32 %i, %s
  %p1 = getelementptr i32, ptr addrspace(1) %keys, i32 %i1
  %k1 = load i32, ptr addrspace(1) %p1, align 4
  %d1 = and i32 %k1, 15
  %h1 = getelementptr i32, ptr addrspace(3) @h, i32 %d1
  %a1 = atomicrmw volatile add ptr addrspace(3) %h1, i32 1 syncscope("workgroup") monotonic, align 4
  %i.next = add nsw i32 %i1, %s
  %c = icmp slt i32 %i.next, %n
  br i1 %c, label %loop, label %exit

exit:
  ret void
}

@h = internal addrspace(3) global [16 x i32] undef
