; RUN: llc -mtriple=agx -mcpu=agx-g14c -O3 -stop-after=agx-cluster-loop-loads < %s | FileCheck %s
; RUN: llc -mtriple=agx -mcpu=agx-g14c -O3 -stop-after=agx-cluster-loop-loads -agx-loop-loads-to-header=0 < %s | FileCheck %s --check-prefix=OFF
; RUN: llc -mtriple=agx -mcpu=agx-g14c -O3 -verify-machineinstrs < %s -o /dev/null

; A loop split by a branch (an exact helper's slow path, say): the load of
; its last block, which runs whenever the header does, moves into the
; header with its address, where the header's own load issues with it.
; (-agx-loop-loads-to-header)

; CHECK-LABEL: @dot2(
; CHECK:       loop:
; CHECK-DAG:     %k = load float, {{.*}} !invariant.load
; CHECK-DAG:     %v = load float, {{.*}} !invariant.load
; CHECK:         br i1 %big
; OFF-LABEL:   @dot2(
; OFF:         join:
; OFF:           %v = load float
define agx_kernel void @dot2(ptr addrspace(1) %kp, ptr addrspace(1) %vp, ptr addrspace(1) %out, i32 %n) {
entry:
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %join ]
  %acc = phi float [ 0.0, %entry ], [ %acc2, %join ]
  %pk = getelementptr float, ptr addrspace(1) %kp, i32 %i
  %k = load float, ptr addrspace(1) %pk, align 4, !invariant.load !0
  %big = fcmp ogt float %k, 1.0e10
  br i1 %big, label %slow, label %join

slow:
  %ks = fmul float %k, 0.5
  br label %join

join:
  %kk = phi float [ %ks, %slow ], [ %k, %loop ]
  %pv = getelementptr float, ptr addrspace(1) %vp, i32 %i
  %v = load float, ptr addrspace(1) %pv, align 4, !invariant.load !0
  %p = fmul float %kk, %v
  %acc2 = fadd float %acc, %p
  %i.next = add nsw i32 %i, 1
  %c = icmp slt i32 %i.next, %n
  br i1 %c, label %loop, label %exit

exit:
  store float %acc2, ptr addrspace(1) %out, align 4
  ret void
}

!0 = !{}
