; An fpext of a float phi demotes to the phi itself. The pass used to take
; every value that maps to a phi for a demoted f64 phi, and asserted casting
; the fpext to a PHINode.
; RUN: opt -mtriple=air -passes=air-demote-f64 -S < %s | FileCheck %s

; CHECK-LABEL: define void @kernel
; CHECK: %p = phi float [ %a, %entry ], [ %b, %t ]
; CHECK-NEXT: [[M:%.*]] = fmul float %p, 2.000000e+00
; CHECK-NEXT: store float [[M]], ptr addrspace(1) %out
; CHECK-NOT: double

define void @kernel(ptr addrspace(1) %out, float %a, float %b, i1 %c) {
entry:
  br i1 %c, label %t, label %j
t:
  br label %j
j:
  %p = phi float [ %a, %entry ], [ %b, %t ]
  %d = fpext float %p to double
  %m = fmul double %d, 2.000000e+00
  %f = fptrunc double %m to float
  store float %f, ptr addrspace(1) %out, align 4
  ret void
}
