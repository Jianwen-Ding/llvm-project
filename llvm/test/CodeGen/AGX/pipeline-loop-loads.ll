; RUN: llc -mtriple=agx -mcpu=agx-g14c -O3 -stop-after=agx-pipeline-loop-loads < %s | FileCheck %s
; RUN: llc -mtriple=agx -mcpu=agx-g14c -O3 -stop-after=agx-pipeline-loop-loads -agx-loads-trip-ahead=0 < %s | FileCheck %s --check-prefix=OFF
; RUN: llc -mtriple=agx -mcpu=agx-g14c -O3 -verify-machineinstrs < %s | FileCheck %s --check-prefix=ASM

; A grid-stride dot product of doubles (software arithmetic, not unrolled):
; the preheader loads the first trip's values, and each trip the next trip's
; (its own where the loop exits), ahead of the trip's fma.

; CHECK-LABEL: define agx_kernel void @ddot(
; CHECK:       ph:
; CHECK:         %a.first = load double, ptr addrspace(1)
; CHECK:         %b.first = load double, ptr addrspace(1)
; CHECK:       loop:
; CHECK-DAG:     %a.ahead = phi double [ %a.first, %ph ], [ %a.next, %loop ]
; CHECK-DAG:     %b.ahead = phi double [ %b.first, %ph ], [ %b.next, %loop ]
; CHECK:         %i.next = add nsw i32 %i, %stride
; CHECK:         %cont = icmp slt i32 %i.next, %n
; CHECK:         %i.ahead = select i1 %cont, i32 %i.next, i32 %i
; CHECK:         %a.next = load double, ptr addrspace(1) {{.*}} !agx.load.ahead
; CHECK:         %b.next = load double, ptr addrspace(1) {{.*}} !agx.load.ahead
; CHECK:         call double @llvm.fma.f64(double %a.ahead, double %b.ahead, double %s)
; CHECK:         br i1 %cont, label %loop, label %exit

; OFF-LABEL: define agx_kernel void @ddot(
; OFF:       loop:
; OFF:         %a = load double
; OFF-NOT:     .ahead

; The next trip's loads come right after the index's arithmetic at the top
; of the loop, ahead of the software fma (not at the trip's end, where the
; bottom-up scheduler puts loads read only by the next trip).
; ASM-LABEL: ddot:
; ASM:         device_load
; ASM:         device_load
; ASM:       .LBB0_2: // %loop
; ASM:         icmpsel slt
; ASM-NEXT:    device_load
; ASM-NEXT:    device_load

define agx_kernel void @ddot(ptr addrspace(1) %x, ptr addrspace(1) %y, ptr addrspace(1) %out, i32 %n, i32 %stride, i32 %start) {
entry:
  %any = icmp slt i32 %start, %n
  br i1 %any, label %ph, label %done

ph:
  br label %loop

loop:
  %i = phi i32 [ %start, %ph ], [ %i.next, %loop ]
  %s = phi double [ 0.0, %ph ], [ %s.next, %loop ]
  %idx = sext i32 %i to i64
  %pa = getelementptr inbounds double, ptr addrspace(1) %x, i64 %idx
  %a = load double, ptr addrspace(1) %pa, align 8
  %pb = getelementptr inbounds double, ptr addrspace(1) %y, i64 %idx
  %b = load double, ptr addrspace(1) %pb, align 8
  %s.next = call double @llvm.fma.f64(double %a, double %b, double %s)
  %i.next = add nsw i32 %i, %stride
  %cont = icmp slt i32 %i.next, %n
  br i1 %cont, label %loop, label %exit

exit:
  %r = phi double [ %s.next, %loop ]
  br label %done

done:
  %v = phi double [ 0.0, %entry ], [ %r, %exit ]
  store double %v, ptr addrspace(1) %out, align 8
  ret void
}

; A store in the loop: the loads stay.
; CHECK-LABEL: define agx_kernel void @daxpy(
; CHECK-NOT:   .ahead
; CHECK:       ret void
define agx_kernel void @daxpy(ptr addrspace(1) %x, ptr addrspace(1) %y, double %al, i32 %n, i32 %stride, i32 %start) {
entry:
  %any = icmp slt i32 %start, %n
  br i1 %any, label %loop, label %done

loop:
  %i = phi i32 [ %start, %entry ], [ %i.next, %loop ]
  %idx = sext i32 %i to i64
  %pa = getelementptr inbounds double, ptr addrspace(1) %x, i64 %idx
  %a = load double, ptr addrspace(1) %pa, align 8
  %pb = getelementptr inbounds double, ptr addrspace(1) %y, i64 %idx
  %b = load double, ptr addrspace(1) %pb, align 8
  %r = call double @llvm.fma.f64(double %al, double %a, double %b)
  store double %r, ptr addrspace(1) %pb, align 8
  %i.next = add nsw i32 %i, %stride
  %cont = icmp slt i32 %i.next, %n
  br i1 %cont, label %loop, label %done

done:
  ret void
}

; Float arithmetic (unrolled and clustered elsewhere): the loads stay.
; CHECK-LABEL: define agx_kernel void @sdot(
; CHECK-NOT:   .ahead
; CHECK:       ret void
define agx_kernel void @sdot(ptr addrspace(1) %x, ptr addrspace(1) %out, i32 %n, i32 %stride, i32 %start) {
entry:
  %any = icmp slt i32 %start, %n
  br i1 %any, label %loop, label %done

loop:
  %i = phi i32 [ %start, %entry ], [ %i.next, %loop ]
  %s = phi float [ 0.0, %entry ], [ %s.next, %loop ]
  %idx = sext i32 %i to i64
  %pa = getelementptr inbounds float, ptr addrspace(1) %x, i64 %idx
  %a = load float, ptr addrspace(1) %pa, align 4
  %s.next = fadd float %s, %a
  %i.next = add nsw i32 %i, %stride
  %cont = icmp slt i32 %i.next, %n
  br i1 %cont, label %loop, label %exit

exit:
  store float %s.next, ptr addrspace(1) %out, align 4
  br label %done

done:
  ret void
}

declare double @llvm.fma.f64(double, double, double)
