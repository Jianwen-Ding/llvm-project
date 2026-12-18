; RUN: llc -mtriple=agx -mcpu=agx-g14g < %s | FileCheck %s
; RUN: llc -mtriple=agx -mcpu=agx-g14g -agx-sat-convert-clamp-selects=0 < %s | FileCheck %s --check-prefix=OFF

; A float clamped to i16's range by compare-selects (ZLUDA's cvt.rni.s16.f32
; helper), its zero / subnormal and NaN results selected, converted to i32
; and masked to a byte, is the narrow saturating conversion: one convert.

; CHECK-LABEL: clamp_s16:
; CHECK: convert f_to_s16
; CHECK-NOT: fcmpsel
; CHECK: stop
; OFF-LABEL: clamp_s16:
; OFF: fcmpsel
define agx_kernel void @clamp_s16(ptr addrspace(1) %p, float %v) {
  %z = call i1 @llvm.is.fpclass.f32(float %v, i32 208)
  %x = select i1 %z, float 0.0, float %v
  %nan = fcmp uno float %x, 0.0
  %hi = fcmp ult float %x, 3.276700e+04
  %lo = fcmp ole float %x, -3.276800e+04
  %y = select i1 %lo, float -3.276800e+04, float %x
  %c = select i1 %hi, float %y, float 3.276700e+04
  %i = fptosi float %c to i32
  %m = and i32 %i, 255
  %r = select i1 %nan, i32 0, i32 %m
  store i32 %r, ptr addrspace(1) %p
  ret void
}

; A sum of bytes times 1/16 plus 1/2, so converted: integer adds and a shift.
; CHECK-LABEL: dyadic_u8:
; CHECK-NOT: convert
; CHECK-NOT: fcmpsel
; CHECK: stop
define agx_kernel void @dyadic_u8(ptr addrspace(1) %p, i16 %a, i16 %b) {
  %am = and i16 %a, 255
  %bm = and i16 %b, 255
  %af = uitofp i16 %am to float
  %bf = uitofp i16 %bm to float
  %s0 = fmul float %af, 6.250000e-02
  %s1 = call float @llvm.fma.f32(float %bf, float 1.250000e-01, float %s0)
  %v = fadd float %s1, 5.000000e-01
  %z = call i1 @llvm.is.fpclass.f32(float %v, i32 208)
  %x = select i1 %z, float 0.0, float %v
  %nan = fcmp uno float %x, 0.0
  %hi = fcmp ult float %x, 3.276700e+04
  %lo = fcmp ole float %x, -3.276800e+04
  %y = select i1 %lo, float -3.276800e+04, float %x
  %c = select i1 %hi, float %y, float 3.276700e+04
  %i = fptosi float %c to i32
  %sh = shl i32 %i, 8
  %m = and i32 %sh, 65280
  %r = select i1 %nan, i32 0, i32 %m
  store i32 %r, ptr addrspace(1) %p
  ret void
}

; Not the type's limits: left alone.
; CHECK-LABEL: other_bounds:
; CHECK: fcmpsel
; CHECK: stop
define agx_kernel void @other_bounds(ptr addrspace(1) %p, float %x) {
  %hi = fcmp ult float %x, 1.000000e+03
  %lo = fcmp ole float %x, -3.276800e+04
  %y = select i1 %lo, float -3.276800e+04, float %x
  %c = select i1 %hi, float %y, float 1.000000e+03
  %i = fptosi float %c to i32
  store i32 %i, ptr addrspace(1) %p
  ret void
}

declare i1 @llvm.is.fpclass.f32(float, i32)
declare float @llvm.fma.f32(float, float, float)
