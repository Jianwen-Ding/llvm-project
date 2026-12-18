; RUN: llc -mtriple=agx -mcpu=agx-g14c -O3 -stop-after=agx-atomic-load-versioning < %s | FileCheck %s
; RUN: llc -mtriple=agx -mcpu=agx-g14c -O3 -stop-after=agx-atomic-load-versioning -agx-loads-past-atomics=0 < %s | FileCheck %s --check-prefix=OFF
; RUN: llc -mtriple=agx -mcpu=agx-g14c -O3 -stop-after=agx-atomic-load-versioning -agx-atomic-load-versioning-ranges=0 < %s | FileCheck %s --check-prefix=RANGES0
; RUN: llc -mtriple=agx -mcpu=agx-g14c -O3 -stop-after=agx-atomic-load-versioning -agx-atomic-load-versioning-checks-32=0 < %s | FileCheck %s --check-prefix=CHECKS64
; RUN: llc -mtriple=agx -mcpu=agx-g14c -O3 -verify-machineinstrs < %s -o /dev/null

; An unrolled scatter-add: the second and third copies' loads may read what
; the earlier copies' relaxed atomics write, so they wait for them. They are
; issued again before the first atomic, each checked against every atomic
; before it; where none overlaps, the atomics run with the early values.

; CHECK-LABEL: @scatter3(
; CHECK:       loop:
; CHECK:         %k0 = load i32
; CHECK:         %v0 = load float
; CHECK:         %k1.early = load i32
; CHECK:         %v1.early = load float
; CHECK:         %k2.early = load i32
; CHECK:         %v2.early = load float
; CHECK:         %[[PA:[0-9]+]] = trunc i64 %{{[0-9]+}} to i32
; CHECK:         %[[PL:[0-9]+]] = add i32 %{{[0-9]+}}, 3
; CHECK-NEXT:    %[[D:[0-9]+]] = sub i32 %[[PL]], %[[PA]]
; CHECK-NEXT:    %alv.disjoint = icmp uge i32 %[[D]], 7
; CHECK-COUNT-5: %alv.disjoint{{[0-9]+}} = icmp uge i32
; CHECK-NOT:     icmp uge
; CHECK:         br i1 %{{.*}}, label %loop.alv.fast, label %loop.alv.slow, !prof ![[W:[0-9]+]]
; CHECK:       loop.alv.fast:
; CHECK-NEXT:    atomicrmw volatile fadd ptr addrspace(1) %po0, float %v0
; CHECK-NOT:     load
; CHECK:         atomicrmw volatile fadd ptr addrspace(1) %po1.early, float %v1.early
; CHECK-NOT:     load
; CHECK:         br label %loop.alv.join
; CHECK:       loop.alv.slow:
; CHECK-NEXT:    atomicrmw volatile fadd ptr addrspace(1) %po0, float %v0
; CHECK:         %k1 = load i32
; CHECK:         %v1 = load float
; CHECK:         atomicrmw volatile fadd ptr addrspace(1) %po1, float %v1
; CHECK:         %k2 = load i32
; CHECK:         %v2 = load float
; CHECK:       loop.alv.join:
; CHECK-DAG:     %v2.alv = phi float [ %v2, %loop.alv.slow ], [ %v2.early, %loop.alv.fast ]
; CHECK-DAG:     %k2.alv = phi i32 [ %k2, %loop.alv.slow ], [ %k2.early, %loop.alv.fast ]
; CHECK:         %po2 = getelementptr float, ptr addrspace(1) %out, i32 %k2.alv
; CHECK:         atomicrmw volatile fadd ptr addrspace(1) %po2, float %v2.alv
; CHECKS64-LABEL: @scatter3(
; CHECKS64-COUNT-6: %alv.disjoint{{[0-9]*}} = icmp uge i64 %{{.*}}, 7
; CHECKS64-NOT:     icmp uge
; CHECKS64:         br i1 %{{.*}}, label %loop.alv.fast, label %loop.alv.slow
; OFF-LABEL: @scatter3(
; OFF-NOT:     alv
define agx_kernel void @scatter3(ptr addrspace(1) %out, ptr addrspace(1) %idx, ptr addrspace(1) %src, i32 %s, i32 %n) {
entry:
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %loop ]
  %pk0 = getelementptr i32, ptr addrspace(1) %idx, i32 %i
  %k0 = load i32, ptr addrspace(1) %pk0, align 4
  %pv0 = getelementptr float, ptr addrspace(1) %src, i32 %i
  %v0 = load float, ptr addrspace(1) %pv0, align 4
  %po0 = getelementptr float, ptr addrspace(1) %out, i32 %k0
  %a0 = atomicrmw volatile fadd ptr addrspace(1) %po0, float %v0 syncscope("device") monotonic, align 4
  %i1 = add nsw i32 %i, %s
  %pk1 = getelementptr i32, ptr addrspace(1) %idx, i32 %i1
  %k1 = load i32, ptr addrspace(1) %pk1, align 4
  %pv1 = getelementptr float, ptr addrspace(1) %src, i32 %i1
  %v1 = load float, ptr addrspace(1) %pv1, align 4
  %po1 = getelementptr float, ptr addrspace(1) %out, i32 %k1
  %a1 = atomicrmw volatile fadd ptr addrspace(1) %po1, float %v1 syncscope("device") monotonic, align 4
  %i2 = add nsw i32 %i1, %s
  %pk2 = getelementptr i32, ptr addrspace(1) %idx, i32 %i2
  %k2 = load i32, ptr addrspace(1) %pk2, align 4
  %pv2 = getelementptr float, ptr addrspace(1) %src, i32 %i2
  %v2 = load float, ptr addrspace(1) %pv2, align 4
  %po2 = getelementptr float, ptr addrspace(1) %out, i32 %k2
  %a2 = atomicrmw volatile fadd ptr addrspace(1) %po2, float %v2 syncscope("device") monotonic, align 4
  %i.next = add nsw i32 %i2, %s
  %c = icmp slt i32 %i.next, %n
  br i1 %c, label %loop, label %exit

exit:
  ret void
}

; Left alone: invariant loads (AGXClusterLoopLoads moves them past the
; atomics), a store after the atomic, an acquire atomic (a fence after it
; by now), and a gather (the
; load's address is the result of a load after the atomic).
; CHECK-LABEL: @invariant(
; CHECK-NOT:   alv
; CHECK-LABEL: @store(
; CHECK-NOT:   alv
; CHECK-LABEL: @acquire(
; CHECK-NOT:   alv
; CHECK-LABEL: @gather(
; CHECK-NOT:   alv
; CHECK-LABEL: @consecutive(
define agx_kernel void @invariant(ptr addrspace(1) %out, ptr addrspace(1) %src, i32 %s, i32 %n) {
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %loop ]
  %pv0 = getelementptr float, ptr addrspace(1) %src, i32 %i
  %v0 = load float, ptr addrspace(1) %pv0, align 4, !invariant.load !1
  %a0 = atomicrmw volatile fadd ptr addrspace(1) %out, float %v0 syncscope("device") monotonic, align 4
  %i1 = add nsw i32 %i, %s
  %pv1 = getelementptr float, ptr addrspace(1) %src, i32 %i1
  %v1 = load float, ptr addrspace(1) %pv1, align 4, !invariant.load !1
  %a1 = atomicrmw volatile fadd ptr addrspace(1) %out, float %v1 syncscope("device") monotonic, align 4
  %i.next = add nsw i32 %i1, %s
  %c = icmp slt i32 %i.next, %n
  br i1 %c, label %loop, label %exit
exit:
  ret void
}

define agx_kernel void @store(ptr addrspace(1) %out, ptr addrspace(1) %src, ptr addrspace(1) %log, i32 %s, i32 %n) {
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %loop ]
  %pv0 = getelementptr float, ptr addrspace(1) %src, i32 %i
  %v0 = load float, ptr addrspace(1) %pv0, align 4
  %a0 = atomicrmw volatile fadd ptr addrspace(1) %out, float %v0 syncscope("device") monotonic, align 4
  store float %a0, ptr addrspace(1) %log, align 4
  %i1 = add nsw i32 %i, %s
  %pv1 = getelementptr float, ptr addrspace(1) %src, i32 %i1
  %v1 = load float, ptr addrspace(1) %pv1, align 4
  %a1 = atomicrmw volatile fadd ptr addrspace(1) %out, float %v1 syncscope("device") monotonic, align 4
  %i.next = add nsw i32 %i1, %s
  %c = icmp slt i32 %i.next, %n
  br i1 %c, label %loop, label %exit
exit:
  ret void
}

define agx_kernel void @acquire(ptr addrspace(1) %out, ptr addrspace(1) %src, i32 %s, i32 %n) {
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %loop ]
  %pv0 = getelementptr float, ptr addrspace(1) %src, i32 %i
  %v0 = load float, ptr addrspace(1) %pv0, align 4
  %a0 = atomicrmw volatile fadd ptr addrspace(1) %out, float %v0 syncscope("device") acquire, align 4
  %i1 = add nsw i32 %i, %s
  %pv1 = getelementptr float, ptr addrspace(1) %src, i32 %i1
  %v1 = load float, ptr addrspace(1) %pv1, align 4
  %a1 = atomicrmw volatile fadd ptr addrspace(1) %out, float %v1 syncscope("device") acquire, align 4
  %i.next = add nsw i32 %i1, %s
  %c = icmp slt i32 %i.next, %n
  br i1 %c, label %loop, label %exit
exit:
  ret void
}

define agx_kernel void @gather(ptr addrspace(1) %out, ptr addrspace(1) %idx, ptr addrspace(1) %src, i32 %s, i32 %n) {
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %loop ]
  %a0 = atomicrmw volatile add ptr addrspace(1) %out, i32 1 syncscope("device") monotonic, align 4
  %pk = getelementptr i32, ptr addrspace(1) %idx, i32 %a0
  %k = load i32, ptr addrspace(1) %pk, align 4
  %pv = getelementptr float, ptr addrspace(1) %src, i32 %k
  %v = load float, ptr addrspace(1) %pv, align 4
  %a1 = atomicrmw volatile fadd ptr addrspace(1) %src, float %v syncscope("device") monotonic, align 4
  %i.next = add nsw i32 %i, %s
  %c = icmp slt i32 %i.next, %n
  br i1 %c, label %loop, label %exit
exit:
  ret void
}

; Loads at constant offsets of one base (consecutive indices) are checked as
; one range against each atomic before them: [4, 12) against the first
; atomic, [8, 12) against the second.
; CHECK:         %k1.early = load i32
; CHECK:         %k2.early = load i32
; CHECK:         %alv.disjoint{{[0-9]*}} = icmp uge i32 %{{.*}}, 11
; CHECK:         %alv.disjoint{{[0-9]*}} = icmp uge i32 %{{.*}}, 7
; CHECK-NOT:     icmp uge
; CHECK:         br i1
; RANGES0-LABEL: @consecutive(
; RANGES0-COUNT-3: icmp uge i32 %{{.*}}, 7
; RANGES0-NOT:     icmp uge
; RANGES0:         br i1
define agx_kernel void @consecutive(ptr addrspace(1) %out, ptr addrspace(1) %idx, i32 %n) {
entry:
  br label %loop

loop:
  %p = phi ptr addrspace(1) [ %idx, %entry ], [ %p.next, %loop ]
  %k0 = load i32, ptr addrspace(1) %p, align 4
  %po0 = getelementptr float, ptr addrspace(1) %out, i32 %k0
  %a0 = atomicrmw volatile fadd ptr addrspace(1) %po0, float 1.0 syncscope("device") monotonic, align 4
  %p1 = getelementptr i8, ptr addrspace(1) %p, i64 4
  %k1 = load i32, ptr addrspace(1) %p1, align 4
  %po1 = getelementptr float, ptr addrspace(1) %out, i32 %k1
  %a1 = atomicrmw volatile fadd ptr addrspace(1) %po1, float 1.0 syncscope("device") monotonic, align 4
  %p2 = getelementptr i8, ptr addrspace(1) %p, i64 8
  %k2 = load i32, ptr addrspace(1) %p2, align 4
  %po2 = getelementptr float, ptr addrspace(1) %out, i32 %k2
  %a2 = atomicrmw volatile fadd ptr addrspace(1) %po2, float 1.0 syncscope("device") monotonic, align 4
  %p.next = getelementptr i8, ptr addrspace(1) %p, i64 12
  %e = ptrtoint ptr addrspace(1) %p.next to i64
  %c = icmp ult i64 %e, 4096
  br i1 %c, label %loop, label %exit

exit:
  ret void
}

define agx_kernel void @end() {
  ret void
}

!1 = !{}
; CHECK: ![[W]] = !{!"branch_weights", i32 1000, i32 1}
