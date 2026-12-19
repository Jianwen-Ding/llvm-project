; RUN: llc -mtriple=agx -mcpu=agx-g14c -O3 -start-before=agx-narrow-inductions -stop-after=agx-narrow-inductions -agx-merge-up-counters=0 -debug-pass=Executions -print-after=agx-narrow-inductions %s -o /dev/null 2>&1 | FileCheck %s

; A compare that agx-rebase-compares rewrites (j = lane + c >u row as the
; index i = base + lane + c >u row + base) changes the function on its own:
; the pass reports the change also with -agx-merge-up-counters=0, where
; the up-counter merge that would follow it does not run.

; CHECK: Made Modification 'AGX Narrow Inductions' on Function 'f'
; CHECK: IR Dump After AGX Narrow Inductions
; CHECK: %agx.rebased = add i32 %row, %base
; CHECK: icmp ugt i32 %i, %agx.rebased

target datalayout = "e-m:e-p:64:64-p1:64:64-p3:32:32-p4:64:64-p5:32:32-i1:8-i8:8-i16:16-i32:32-i64:64-f16:16-f32:32-f64:64-v16:16-v32:32-v64:64-v96:32-v128:128-n16:32:64-S32-A5-G1"
target triple = "agx"

define agx_kernel void @f(ptr addrspace(1) %p, ptr addrspace(1) %q) {
entry:
  %lane = tail call range(i32 0, 32) i32 @llvm.agx.thread.index.in.simdgroup()
  %row = tail call range(i32 0, 1024) i32 @llvm.agx.threadgroup.position.in.grid.x()
  %base = shl i32 %row, 10
  %start = add i32 %base, %lane
  br label %loop

loop:
  %i = phi i32 [ %start, %entry ], [ %i.next, %loop ]
  %j = phi i32 [ %lane, %entry ], [ %j.next, %loop ]
  %acc = phi float [ 0.0, %entry ], [ %s, %loop ]
  %iz = zext i32 %i to i64
  %gep = getelementptr inbounds [4 x i8], ptr addrspace(1) %p, i64 %iz
  %v = load float, ptr addrspace(1) %gep, align 4
  %m = icmp ugt i32 %j, %row
  %sel = select i1 %m, float 0.0, float %v
  %s = fadd float %acc, %sel
  %i.next = add i32 %i, 32
  %j.next = add nuw i32 %j, 32
  %c = icmp ult i32 %j.next, 1024
  br i1 %c, label %loop, label %exit

exit:
  store float %s, ptr addrspace(1) %q, align 4
  ret void
}

declare i32 @llvm.agx.thread.index.in.simdgroup()
declare i32 @llvm.agx.threadgroup.position.in.grid.x()
