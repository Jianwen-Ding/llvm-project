; RUN: llc -mtriple=agx -mcpu=agx-g14c -O3 -stop-after=agx-cluster-loop-loads < %s | FileCheck %s
; RUN: llc -mtriple=agx -mcpu=agx-g14c -O3 -stop-after=agx-cluster-loop-loads -agx-loop-loads-ahead=0 < %s | FileCheck %s --check-prefix=OFF
; RUN: llc -mtriple=agx -mcpu=agx-g14c -O3 -verify-machineinstrs < %s | FileCheck %s --check-prefix=ASM

; An unrolled running maximum: each copy's load sits before the copy's
; compare and select, which depend on the previous copy's. The device loads
; and their addresses move ahead of that work, so that they issue back to
; back and their latencies overlap (the machine scheduler kept each next to
; its reader).

; CHECK-LABEL: @rowmax2(
; CHECK:       loop:
; CHECK:         = load float
; CHECK-NEXT:    = load float
; CHECK-NEXT:    fcmp ogt float %v0
; CHECK:         fcmp ogt float %v1
; OFF-LABEL: @rowmax2(
; OFF:         %v0 = load float
; OFF-NEXT:    %gt0 = fcmp ogt float %v0
; OFF:         %v1 = load float
; ASM-LABEL: rowmax2:
; ASM:         device_load
; ASM-NOT:     wait
; ASM:         device_load
; ASM:         wait
define agx_kernel void @rowmax2(ptr addrspace(1) %x, ptr addrspace(1) %out, i32 %s, i32 %n) {
entry:
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %loop ]
  %m = phi float [ -3.0e38, %entry ], [ %m1, %loop ]
  %p0 = getelementptr float, ptr addrspace(1) %x, i32 %i
  %v0 = load float, ptr addrspace(1) %p0, align 4
  %gt0 = fcmp ogt float %v0, %m
  %m0 = select i1 %gt0, float %v0, float %m
  %i1 = add nsw i32 %i, %s
  %p1 = getelementptr float, ptr addrspace(1) %x, i32 %i1
  %v1 = load float, ptr addrspace(1) %p1, align 4
  %gt1 = fcmp ogt float %v1, %m0
  %m1 = select i1 %gt1, float %v1, float %m0
  %i.next = add nsw i32 %i1, %s
  %c = icmp slt i32 %i.next, %n
  br i1 %c, label %loop, label %exit

exit:
  store float %m1, ptr addrspace(1) %out, align 4
  ret void
}
