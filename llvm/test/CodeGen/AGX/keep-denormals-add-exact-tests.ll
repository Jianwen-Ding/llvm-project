; RUN: llc -mtriple=agx -mcpu=agx-g13g -stop-after=agx-strict-fp < %s | FileCheck %s
; RUN: llc -mtriple=agx -mcpu=agx-g13g -verify-machineinstrs < %s -o /dev/null

; Keep-denormals additions (-agx-ieee-add-exact-tests): x - x keeps the
; hardware's +0; x + x of a never-denormal x keeps the hardware's 2x, and
; tests a denormal x otherwise; operands never denormal take the exact path
; only for a zero sum of x != y (not for zeros or tiny normal operands, which
; the |x|, |y| < 2^-101 test sent there: a loop's first iteration from 0).

; CHECK-LABEL: define agx_kernel void @self_sub(
; CHECK-NEXT:    %r = fsub float %x, %x
; CHECK-NEXT:    store float %r

; CHECK-LABEL: define agx_kernel void @double_int(
; CHECK:         %r = fadd float %x, %x
; CHECK-NEXT:    store float %r

; CHECK-LABEL: define agx_kernel void @double_arg(
; CHECK:         %r = fadd float %x, %x
; CHECK-NEXT:    [[B:%[0-9]+]] = bitcast float %x to i32
; CHECK-NEXT:    [[S:%[0-9]+]] = shl i32 [[B]], 1
; CHECK-NEXT:    [[K:%[0-9]+]] = sub i32 16777214, [[S]]
; CHECK-NEXT:    [[D:%[0-9]+]] = icmp ult i32 [[K]], 16777213
; CHECK-NEXT:    br i1 [[D]],

; CHECK-LABEL: define agx_kernel void @sum_normal(
; CHECK:         %r = fsub float %x, %y
; CHECK-NEXT:    [[Z:%[0-9]+]] = fcmp oeq float %r, 0.000000e+00
; CHECK-NEXT:    [[N:%[0-9]+]] = fcmp une float %x, %y
; CHECK-NEXT:    [[A:%[0-9]+]] = and i1 [[Z]], [[N]]
; CHECK-NEXT:    br i1 [[A]],

define agx_kernel void @self_sub(ptr addrspace(1) %out, float %x) #0 {
  %r = fsub float %x, %x, !agx.keep-denormals !0
  store float %r, ptr addrspace(1) %out
  ret void
}

define agx_kernel void @double_int(ptr addrspace(1) %out, float %a) #0 {
  %x = call float @llvm.floor.f32(float %a)
  %r = fadd float %x, %x, !agx.keep-denormals !0
  store float %r, ptr addrspace(1) %out
  ret void
}

define agx_kernel void @double_arg(ptr addrspace(1) %out, float %x) #0 {
  %r = fadd float %x, %x, !agx.keep-denormals !0
  store float %r, ptr addrspace(1) %out
  ret void
}

define agx_kernel void @sum_normal(ptr addrspace(1) %out, float %a, float %b) #0 {
  %x = call float @llvm.floor.f32(float %a)
  %y = call float @llvm.floor.f32(float %b)
  %r = fsub float %x, %y, !agx.keep-denormals !0
  store float %r, ptr addrspace(1) %out
  ret void
}

attributes #0 = { "denormal-fp-math-f32"="preserve-sign,preserve-sign" }
!0 = !{}
