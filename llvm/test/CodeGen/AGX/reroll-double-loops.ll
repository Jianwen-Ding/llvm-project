; RUN: llc -mtriple=agx -mcpu=agx-g14c -O3 -stop-after=agx-reroll-double-loops < %s | FileCheck %s
; RUN: llc -mtriple=agx -mcpu=agx-g14c -O3 -stop-after=agx-reroll-double-loops -agx-reroll-copies=0 < %s | FileCheck %s --check-prefix=OFF
; RUN: llc -mtriple=agx -mcpu=agx-g14c -O3 -verify-machineinstrs < %s -o /dev/null

@t = internal addrspace(3) global [64 x double] poison, align 8

; A front end's main loop of a sum unrolled by 8 (runtime unrolling, the
; remainder loop not shown): the eight additions, software on AGX, become an
; inner loop of 8 trips over copy 0 with copy k's address, p - 32 + 8 k. The
; outer loop keeps its phis, increments and exit test.

; CHECK-LABEL: define agx_kernel void @sum8(
; CHECK:       loop:
; CHECK:         %p = phi ptr addrspace(3)
; CHECK:         %n.i = phi i32
; CHECK:         %s = phi double
; CHECK:         br label %loop.reroll
; CHECK:       loop.reroll:
; CHECK-NEXT:    %reroll.k = phi i32 [ 0, %loop ], [ %reroll.k.next, %loop.reroll ]
; CHECK-NEXT:    %s.reroll = phi double [ %s, %loop ], [ %s1.reroll, %loop.reroll ]
; CHECK-NEXT:    [[M:%.*]] = mul i32 %reroll.k, 8
; CHECK-NEXT:    [[O:%.*]] = add i32 [[M]], -32
; CHECK-NEXT:    %reroll.addr = getelementptr i8, ptr addrspace(3) %p, i32 [[O]]
; CHECK-NEXT:    %v0.reroll = load double, ptr addrspace(3) %reroll.addr, align 8
; CHECK-NEXT:    %s1.reroll = fadd double %s.reroll, %v0.reroll
; CHECK-NEXT:    %reroll.k.next = add i32 %reroll.k, 1
; CHECK-NEXT:    [[D:%.*]] = icmp eq i32 %reroll.k.next, 8
; CHECK-NEXT:    br i1 [[D]], label %loop.reroll.latch, label %loop.reroll
; CHECK:       loop.reroll.latch:
; CHECK-NEXT:    br i1 %done, label %exit, label %loop
; CHECK:       exit:
; CHECK-NEXT:    store double %s1.reroll

; OFF-LABEL: define agx_kernel void @sum8(
; OFF-NOT:     reroll
; OFF:         %s8 = fadd double %s7, %v7

define agx_kernel void @sum8(ptr addrspace(1) %out, i32 %n) {
entry:
  %any = icmp ugt i32 %n, 0
  br i1 %any, label %ph, label %end

ph:
  br label %loop

loop:
  %p = phi ptr addrspace(3) [ getelementptr (i8, ptr addrspace(3) @t, i32 32), %ph ], [ %p.next, %loop ]
  %n.i = phi i32 [ 0, %ph ], [ %n.next, %loop ]
  %s = phi double [ 0.0, %ph ], [ %s8, %loop ]
  %a0 = getelementptr inbounds i8, ptr addrspace(3) %p, i32 -32
  %v0 = load double, ptr addrspace(3) %a0, align 8
  %s1 = fadd double %s, %v0
  %a1 = getelementptr inbounds i8, ptr addrspace(3) %p, i32 -24
  %v1 = load double, ptr addrspace(3) %a1, align 8
  %s2 = fadd double %s1, %v1
  %a2 = getelementptr inbounds i8, ptr addrspace(3) %p, i32 -16
  %v2 = load double, ptr addrspace(3) %a2, align 8
  %s3 = fadd double %s2, %v2
  %a3 = getelementptr inbounds i8, ptr addrspace(3) %p, i32 -8
  %v3 = load double, ptr addrspace(3) %a3, align 8
  %s4 = fadd double %s3, %v3
  %v4 = load double, ptr addrspace(3) %p, align 8
  %s5 = fadd double %s4, %v4
  %a5 = getelementptr inbounds nuw i8, ptr addrspace(3) %p, i32 8
  %v5 = load double, ptr addrspace(3) %a5, align 8
  %s6 = fadd double %s5, %v5
  %a6 = getelementptr inbounds nuw i8, ptr addrspace(3) %p, i32 16
  %v6 = load double, ptr addrspace(3) %a6, align 8
  %s7 = fadd double %s6, %v6
  %a7 = getelementptr inbounds nuw i8, ptr addrspace(3) %p, i32 24
  %v7 = load double, ptr addrspace(3) %a7, align 8
  %s8 = fadd double %s7, %v7
  %n.next = add nuw nsw i32 %n.i, 8
  %done = icmp eq i32 %n.next, %n
  %p.next = getelementptr i8, ptr addrspace(3) %p, i32 64
  br i1 %done, label %exit, label %loop

exit:
  store double %s8, ptr addrspace(1) %out, align 8
  br label %end

end:
  ret void
}

; Two reductions over device memory, unrolled by 4: copy k reads x[i + k] and
; y[i + k], by then copy 0's addresses px0 and py0 plus 8 k (computed once a
; trip, before the inner loop). The loop has no preheader of its own (entry
; branches to it or past it), which the inner loop does not need.

; CHECK-LABEL: define agx_kernel void @dot4(
; CHECK:       loop:
; CHECK:         %px0 = getelementptr inbounds double, ptr addrspace(1) %x
; CHECK:         %py0 = getelementptr inbounds double, ptr addrspace(1) %y
; CHECK:       loop.reroll:
; CHECK-DAG:     %s.reroll = phi double [ %s, %loop ], [ %s1.reroll, %loop.reroll ]
; CHECK-DAG:     %q.reroll = phi double [ %q, %loop ], [ %q1.reroll, %loop.reroll ]
; CHECK:         %reroll.addr = getelementptr i8, ptr addrspace(1) %px0, i64
; CHECK:         %x0.reroll = load double, ptr addrspace(1) %reroll.addr
; CHECK:         %reroll.addr1 = getelementptr i8, ptr addrspace(1) %py0, i64
; CHECK:         %y0.reroll = load double, ptr addrspace(1) %reroll.addr1
; CHECK:         %m0.reroll = fmul double %x0.reroll, %y0.reroll
; CHECK:         %s1.reroll = fadd double %s.reroll, %m0.reroll
; CHECK:         %q1.reroll = fadd double %q.reroll, %x0.reroll
; CHECK:         icmp eq i32 %reroll.k.next, 4
; CHECK:       exit:
; CHECK-NEXT:    %r = fadd double %s1.reroll, %q1.reroll

define agx_kernel void @dot4(ptr addrspace(1) noalias %x, ptr addrspace(1) noalias %y, ptr addrspace(1) %out, i32 %n) {
entry:
  %any = icmp sgt i32 %n, 0
  br i1 %any, label %loop, label %end

loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %loop ]
  %s = phi double [ 0.0, %entry ], [ %s4, %loop ]
  %q = phi double [ 0.0, %entry ], [ %q4, %loop ]
  %e0 = zext i32 %i to i64
  %px0 = getelementptr inbounds double, ptr addrspace(1) %x, i64 %e0
  %x0 = load double, ptr addrspace(1) %px0, align 8
  %py0 = getelementptr inbounds double, ptr addrspace(1) %y, i64 %e0
  %y0 = load double, ptr addrspace(1) %py0, align 8
  %m0 = fmul double %x0, %y0
  %s1 = fadd double %s, %m0
  %q1 = fadd double %q, %x0
  %i1 = add i32 %i, 1
  %e1 = zext i32 %i1 to i64
  %px1 = getelementptr inbounds double, ptr addrspace(1) %x, i64 %e1
  %x1 = load double, ptr addrspace(1) %px1, align 8
  %py1 = getelementptr inbounds double, ptr addrspace(1) %y, i64 %e1
  %y1 = load double, ptr addrspace(1) %py1, align 8
  %m1 = fmul double %x1, %y1
  %s2 = fadd double %s1, %m1
  %q2 = fadd double %q1, %x1
  %i2 = add i32 %i, 2
  %e2 = zext i32 %i2 to i64
  %px2 = getelementptr inbounds double, ptr addrspace(1) %x, i64 %e2
  %x2 = load double, ptr addrspace(1) %px2, align 8
  %py2 = getelementptr inbounds double, ptr addrspace(1) %y, i64 %e2
  %y2 = load double, ptr addrspace(1) %py2, align 8
  %m2 = fmul double %x2, %y2
  %s3 = fadd double %s2, %m2
  %q3 = fadd double %q2, %x2
  %i3 = add i32 %i, 3
  %e3 = zext i32 %i3 to i64
  %px3 = getelementptr inbounds double, ptr addrspace(1) %x, i64 %e3
  %x3 = load double, ptr addrspace(1) %px3, align 8
  %py3 = getelementptr inbounds double, ptr addrspace(1) %y, i64 %e3
  %y3 = load double, ptr addrspace(1) %py3, align 8
  %m3 = fmul double %x3, %y3
  %s4 = fadd double %s3, %m3
  %q4 = fadd double %q3, %x3
  %i.next = add i32 %i, 4
  %cont = icmp slt i32 %i.next, %n
  br i1 %cont, label %loop, label %exit

exit:
  %r = fadd double %s4, %q4
  store double %r, ptr addrspace(1) %out, align 8
  br label %end

end:
  ret void
}

; Not rerolled: floats (hardware arithmetic), a store in the loop, and copies
; whose addresses do not step evenly (p, p + 8, p + 24, p + 16).

; CHECK-LABEL: define agx_kernel void @float4(
; CHECK-NOT:     reroll
; CHECK-LABEL: define agx_kernel void @store4(
; CHECK-NOT:     reroll
; CHECK-LABEL: define agx_kernel void @uneven4(
; CHECK-NOT:     reroll
; CHECK:         ret void

define agx_kernel void @float4(ptr addrspace(1) %out, i32 %n) {
entry:
  br label %loop
loop:
  %p = phi ptr addrspace(3) [ @t, %entry ], [ %p.next, %loop ]
  %c = phi i32 [ 0, %entry ], [ %c.next, %loop ]
  %s = phi float [ 0.0, %entry ], [ %s4, %loop ]
  %v0 = load float, ptr addrspace(3) %p, align 4
  %s1 = fadd float %s, %v0
  %a1 = getelementptr i8, ptr addrspace(3) %p, i32 4
  %v1 = load float, ptr addrspace(3) %a1, align 4
  %s2 = fadd float %s1, %v1
  %a2 = getelementptr i8, ptr addrspace(3) %p, i32 8
  %v2 = load float, ptr addrspace(3) %a2, align 4
  %s3 = fadd float %s2, %v2
  %a3 = getelementptr i8, ptr addrspace(3) %p, i32 12
  %v3 = load float, ptr addrspace(3) %a3, align 4
  %s4 = fadd float %s3, %v3
  %c.next = add i32 %c, 4
  %p.next = getelementptr i8, ptr addrspace(3) %p, i32 16
  %done = icmp eq i32 %c.next, %n
  br i1 %done, label %exit, label %loop
exit:
  store float %s4, ptr addrspace(1) %out, align 4
  ret void
}

define agx_kernel void @store4(ptr addrspace(1) %out, i32 %n) {
entry:
  br label %loop
loop:
  %p = phi ptr addrspace(3) [ @t, %entry ], [ %p.next, %loop ]
  %c = phi i32 [ 0, %entry ], [ %c.next, %loop ]
  %s = phi double [ 0.0, %entry ], [ %s4, %loop ]
  %v0 = load double, ptr addrspace(3) %p, align 8
  %s1 = fadd double %s, %v0
  %a1 = getelementptr i8, ptr addrspace(3) %p, i32 8
  %v1 = load double, ptr addrspace(3) %a1, align 8
  %s2 = fadd double %s1, %v1
  %a2 = getelementptr i8, ptr addrspace(3) %p, i32 16
  %v2 = load double, ptr addrspace(3) %a2, align 8
  %s3 = fadd double %s2, %v2
  %a3 = getelementptr i8, ptr addrspace(3) %p, i32 24
  %v3 = load double, ptr addrspace(3) %a3, align 8
  %s4 = fadd double %s3, %v3
  store double %s4, ptr addrspace(3) %p, align 8
  %c.next = add i32 %c, 4
  %p.next = getelementptr i8, ptr addrspace(3) %p, i32 32
  %done = icmp eq i32 %c.next, %n
  br i1 %done, label %exit, label %loop
exit:
  store double %s4, ptr addrspace(1) %out, align 8
  ret void
}

define agx_kernel void @uneven4(ptr addrspace(1) %out, i32 %n) {
entry:
  br label %loop
loop:
  %p = phi ptr addrspace(3) [ @t, %entry ], [ %p.next, %loop ]
  %c = phi i32 [ 0, %entry ], [ %c.next, %loop ]
  %s = phi double [ 0.0, %entry ], [ %s4, %loop ]
  %v0 = load double, ptr addrspace(3) %p, align 8
  %s1 = fadd double %s, %v0
  %a1 = getelementptr i8, ptr addrspace(3) %p, i32 8
  %v1 = load double, ptr addrspace(3) %a1, align 8
  %s2 = fadd double %s1, %v1
  %a2 = getelementptr i8, ptr addrspace(3) %p, i32 24
  %v2 = load double, ptr addrspace(3) %a2, align 8
  %s3 = fadd double %s2, %v2
  %a3 = getelementptr i8, ptr addrspace(3) %p, i32 16
  %v3 = load double, ptr addrspace(3) %a3, align 8
  %s4 = fadd double %s3, %v3
  %c.next = add i32 %c, 4
  %p.next = getelementptr i8, ptr addrspace(3) %p, i32 32
  %done = icmp eq i32 %c.next, %n
  br i1 %done, label %exit, label %loop
exit:
  store double %s4, ptr addrspace(1) %out, align 8
  ret void
}
