; RUN: llc -mtriple=agx -mcpu=agx-g13g -stop-after=agx-strict-fp -agx-ieee-compare-ge-keys=0 < %s | FileCheck %s
; RUN: llc -mtriple=agx -mcpu=agx-g13g -verify-machineinstrs < %s -o /dev/null

; IEEE comparisons of operands that may be denormal (the hardware compares
; them as zero): where the hardware sees them equal (both flushed to zero, or
; equal), the operands' bits as signed integers, -|x| for a negative x being
; 0x80000000 - x (no mask; -0 is 0, as +0; an order of all non-NaN values);
; the hardware's result otherwise. A comparison with zero needs no hardware compare: equality is a zero
; test of the bits, above / below zero a range of them.

; CHECK-LABEL: define agx_kernel void @gt(
; CHECK:         %c = fcmp ogt float %x, %y
; CHECK:         [[EQ:%.*]] = fcmp oeq float %x, %y
; CHECK:         [[XN:%.*]] = icmp slt i32 [[XB:%.*]], 0
; CHECK-NEXT:    [[XM:%.*]] = sub i32 -2147483648, [[XB]]
; CHECK-NEXT:    [[XK:%.*]] = select i1 [[XN]], i32 [[XM]], i32 [[XB]]
; CHECK-NEXT:    [[YN:%.*]] = icmp slt i32 [[YB:%.*]], 0
; CHECK-NEXT:    [[YM:%.*]] = sub i32 -2147483648, [[YB]]
; CHECK-NEXT:    [[YK:%.*]] = select i1 [[YN]], i32 [[YM]], i32 [[YB]]
; CHECK-NEXT:    [[GT:%.*]] = icmp sgt i32 [[XK]], [[YK]]
; CHECK-NEXT:    select i1 [[EQ]], i1 [[GT]], i1 %c
define agx_kernel void @gt(ptr addrspace(1) %out, float %x, float %y) {
  %c = fcmp ogt float %x, %y, !agx.keep-denormals !0
  %z = zext i1 %c to i32
  store i32 %z, ptr addrspace(1) %out
  ret void
}

; CHECK-LABEL: define agx_kernel void @zero(
; CHECK:         [[XB:%.*]] = bitcast float %x to i32
; CHECK-NEXT:    [[S:%.*]] = shl i32 [[XB]], 1
; CHECK-NEXT:    [[K:%.*]] = sub i32 16777214, [[S]]
; CHECK-NEXT:    [[EQ:%.*]] = icmp eq i32 [[K]], 16777214
; CHECK-NEXT:    zext i1 [[EQ]] to i32
; CHECK:         [[XB2:%.*]] = bitcast float %x to i32
; CHECK-NEXT:    [[D:%.*]] = sub i32 [[XB2]], 1
; CHECK-NEXT:    [[GT:%.*]] = icmp ult i32 [[D]], 2139095040
; CHECK-NEXT:    zext i1 [[GT]] to i32
; CHECK:         [[XB3:%.*]] = bitcast float %x to i32
; CHECK-NEXT:    [[D3:%.*]] = sub i32 [[XB3]], -2147483647
; CHECK-NEXT:    [[LT:%.*]] = icmp ult i32 [[D3]], 2139095040
; CHECK-NEXT:    zext i1 [[LT]] to i32
define agx_kernel void @zero(ptr addrspace(1) %out, float %x) {
  %e = fcmp oeq float %x, 0.0, !agx.keep-denormals !0
  %ez = zext i1 %e to i32
  store i32 %ez, ptr addrspace(1) %out
  %g = fcmp ogt float %x, 0.0, !agx.keep-denormals !0
  %gz = zext i1 %g to i32
  %p1 = getelementptr i32, ptr addrspace(1) %out, i32 1
  store i32 %gz, ptr addrspace(1) %p1
  %l = fcmp olt float %x, 0.0, !agx.keep-denormals !0
  %lz = zext i1 %l to i32
  %p2 = getelementptr i32, ptr addrspace(1) %out, i32 2
  store i32 %lz, ptr addrspace(1) %p2
  ret void
}

!0 = !{}
