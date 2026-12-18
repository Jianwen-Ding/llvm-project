; RUN: llc -mtriple=agx -mcpu=agx-g14c < %s | FileCheck %s
; RUN: llc -mtriple=agx -mcpu=agx-g14c -agx-minmax-compare-no-zero-fix=0 < %s | FileCheck %s --check-prefix=OFF

; The DAG folds the or of x <= c, y <= c into minimumnum(x, y) <= c. Compares
; order +0 and -0 alike, so the minimum read only by the compare needs no fix
; for zeros of two signs (an or of the bits selected on x == y).

; CHECK-LABEL: either_small:
; CHECK:         fcmpsel ltn
; CHECK-NOT:     fcmpsel eq
; CHECK:         if_fcmp
; OFF-LABEL: either_small:
; OFF:         fcmpsel ltn
; OFF:         fcmpsel eq
; OFF:         if_fcmp

define agx_kernel void @either_small(ptr addrspace(1) %p, float %x, float %y) {
  %ax = call float @llvm.fabs.f32(float %x)
  %ay = call float @llvm.fabs.f32(float %y)
  %cx = fcmp ole float %ax, 1.200000e+01
  %cy = fcmp ole float %ay, 1.200000e+01
  %c = or i1 %cx, %cy
  br i1 %c, label %t, label %e
t:
  store float %x, ptr addrspace(1) %p
  br label %e
e:
  ret void
}

declare float @llvm.fabs.f32(float)
