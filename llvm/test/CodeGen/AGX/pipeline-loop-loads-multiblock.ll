; RUN: llc -mtriple=agx -mcpu=agx-g14c -O3 -stop-after=agx-pipeline-loop-loads -agx-loads-trip-ahead-multi-block-min-size=8 < %s | FileCheck %s
; RUN: llc -mtriple=agx -mcpu=agx-g14c -O3 -stop-after=agx-pipeline-loop-loads -agx-loads-trip-ahead-multi-block-min-size=0 < %s | FileCheck %s --check-prefix=OFF
; RUN: llc -mtriple=agx -mcpu=agx-g14c -O3 -verify-machineinstrs -agx-loads-trip-ahead-multi-block-min-size=8 < %s -o /dev/null

; A guarded grid-stride loop of several blocks (an inlined helper's branch)
; whose header loads x[i]: a preheader is made on the guard's edge, it loads
; the first trip's value, and the header loads the next trip's at the top,
; the index's next value and the continue test copied there from the latch.

; CHECK-LABEL: define agx_kernel void @guarded(
; CHECK:       loop.preheader:
; CHECK:         %v.first = load float, ptr addrspace(1)
; CHECK:         br label %loop
; CHECK:       loop:
; CHECK:         %v.ahead = phi float [ %v.first, %loop.preheader ], [ %v.next, %latch ]
; CHECK:         %i.next.ahead = add nsw i32 %i, %stride
; CHECK:         %cont.ahead = icmp slt i32 %i.next.ahead, %n
; CHECK:         %i.ahead = select i1 %cont.ahead, i32 %i.next.ahead, i32 %i
; CHECK:         %v.next = load float, ptr addrspace(1) {{.*}} !agx.load.ahead
; CHECK:         fcmp ogt float %v.ahead,
; CHECK:       latch:
; CHECK:         br i1 %cont, label %loop, label %exit

; OFF-LABEL: define agx_kernel void @guarded(
; OFF:       loop:
; OFF:         %v = load float
; OFF-NOT:     .ahead

define agx_kernel void @guarded(ptr addrspace(1) %x, ptr addrspace(1) %out, i32 %start, i32 %stride, i32 %n) {
entry:
  %g = icmp slt i32 %start, %n
  br i1 %g, label %loop, label %exit

loop:
  %i = phi i32 [ %start, %entry ], [ %i.next, %latch ]
  %s = phi float [ 0.0, %entry ], [ %s.next, %latch ]
  %idx = sext i32 %i to i64
  %p = getelementptr inbounds float, ptr addrspace(1) %x, i64 %idx
  %v = load float, ptr addrspace(1) %p, align 4
  %big = fcmp ogt float %v, 1.0e3
  br i1 %big, label %slow, label %latch

slow:
  %a = fmul float %v, %v
  %b = fmul float %a, %v
  %c = fadd float %b, %a
  %d = fmul float %c, %c
  %e = fadd float %d, %v
  br label %latch

latch:
  %w = phi float [ %e, %slow ], [ %v, %loop ]
  %s.next = fadd float %s, %w
  %i.next = add nsw i32 %i, %stride
  %cont = icmp slt i32 %i.next, %n
  br i1 %cont, label %loop, label %exit

exit:
  %r = phi float [ 0.0, %entry ], [ %s.next, %latch ]
  store float %r, ptr addrspace(1) %out, align 4
  ret void
}

; A store in the loop: nothing moves.

; CHECK-LABEL: define agx_kernel void @stores(
; CHECK-NOT:   .ahead
; CHECK:       ret void

define agx_kernel void @stores(ptr addrspace(1) %x, ptr addrspace(1) %out, i32 %start, i32 %stride, i32 %n) {
entry:
  %g = icmp slt i32 %start, %n
  br i1 %g, label %loop, label %exit

loop:
  %i = phi i32 [ %start, %entry ], [ %i.next, %latch ]
  %idx = sext i32 %i to i64
  %p = getelementptr inbounds float, ptr addrspace(1) %x, i64 %idx
  %v = load float, ptr addrspace(1) %p, align 4
  %big = fcmp ogt float %v, 1.0e3
  br i1 %big, label %slow, label %latch

slow:
  %a = fmul float %v, %v
  %b = fmul float %a, %v
  %c = fadd float %b, %a
  %d = fmul float %c, %c
  %e = fadd float %d, %v
  br label %latch

latch:
  %w = phi float [ %e, %slow ], [ %v, %loop ]
  %q = getelementptr inbounds float, ptr addrspace(1) %out, i64 %idx
  store float %w, ptr addrspace(1) %q, align 4
  %i.next = add nsw i32 %i, %stride
  %cont = icmp slt i32 %i.next, %n
  br i1 %cont, label %loop, label %exit

exit:
  ret void
}
