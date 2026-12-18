; RUN: llc -mtriple=agx -mcpu=agx-g14g < %s | FileCheck %s
; RUN: llc -mtriple=agx -mcpu=agx-g14g -agx-sat-convert-selects=0 < %s | FileCheck %s --check-prefix=OFF

; A saturating conversion expanded for Metal (the AIR writer's selects of the
; out-of-range and NaN results, and -O3's form of them) is the hardware's
; saturating convert.

; CHECK-LABEL: air_form:
; CHECK: convert f_to_s32
; CHECK-NOT: fcmpsel
; CHECK: stop
; OFF-LABEL: air_form:
; OFF: fcmpsel
define agx_kernel void @air_form(ptr addrspace(1) %p, float %x) {
  %c = fptosi float %x to i32
  %lo = fcmp ult float %x, 0xC1E0000000000000
  %a = select i1 %lo, i32 -2147483648, i32 %c
  %hi = fcmp ogt float %x, 0x41DFFFFFE0000000
  %b = select i1 %hi, i32 2147483647, i32 %a
  %n = fcmp uno float %x, %x
  %r = select i1 %n, i32 0, i32 %b
  store i32 %r, ptr addrspace(1) %p
  ret void
}

; CHECK-LABEL: o3_form:
; CHECK: convert f_to_u32
; CHECK-NOT: fcmpsel
; CHECK: stop
define agx_kernel void @o3_form(ptr addrspace(1) %p, float %x) {
  %gt = fcmp ogt float %x, 0.0
  %m = select i1 %gt, float %x, float 0.0
  %c = fptoui float %m to i32
  %hi = fcmp ogt float %x, 0x41EFFFFFE0000000
  %b = select i1 %hi, i32 -1, i32 %c
  %n = fcmp uno float %x, 0.0
  %r = select i1 %n, i32 0, i32 %b
  store i32 %r, ptr addrspace(1) %p
  ret void
}

; An upper bound below the type's limit rounded toward zero clamps more than
; saturation: kept.
; CHECK-LABEL: other_bound:
; CHECK: fcmpsel
define agx_kernel void @other_bound(ptr addrspace(1) %p, float %x) {
  %c = fptosi float %x to i32
  %lo = fcmp ult float %x, 0xC1E0000000000000
  %a = select i1 %lo, i32 -2147483648, i32 %c
  %hi = fcmp ogt float %x, 1.0e6
  %b = select i1 %hi, i32 2147483647, i32 %a
  %n = fcmp uno float %x, %x
  %r = select i1 %n, i32 0, i32 %b
  store i32 %r, ptr addrspace(1) %p
  ret void
}
