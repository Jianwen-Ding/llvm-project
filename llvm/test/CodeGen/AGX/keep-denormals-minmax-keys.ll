; RUN: llc -mtriple=agx -mcpu=agx-g13g -stop-after=agx-strict-fp -agx-ieee-group-minmax=0 < %s | FileCheck %s
; RUN: llc -mtriple=agx -mcpu=agx-g13g -stop-after=agx-strict-fp -agx-ieee-minmax-keys=0 -agx-ieee-group-minmax=0 < %s | FileCheck %s --check-prefix=OFF
; RUN: llc -mtriple=agx -mcpu=agx-g13g -agx-ieee-group-minmax=0 < %s | FileCheck %s --check-prefix=ASM

; A keep-denormals maxnum / minnum: the hardware's comparison flushes
; denormals. With -agx-ieee-minmax-keys (the default) each operand's bits
; become an order key (the bits, or 0x7fffffff minus them for a negative
; number), whose signed order is the order of the non-NaN values with
; denormals and -0 < +0: one comparison picks the result. Then the NaN
; selects as before.

; CHECK-LABEL: define agx_kernel void @mx(
; CHECK:         [[XB:%[0-9]+]] = bitcast float %x to i32
; CHECK:         [[YB:%[0-9]+]] = bitcast float %y to i32
; CHECK:         icmp slt i32 [[XB]], 0
; CHECK:         sub i32 2147483647, [[XB]]
; CHECK:         [[KX:%[0-9]+]] = select i1
; CHECK:         icmp slt i32 [[YB]], 0
; CHECK:         sub i32 2147483647, [[YB]]
; CHECK:         [[KY:%[0-9]+]] = select i1
; CHECK:         [[GT:%[0-9]+]] = icmp sgt i32 [[KX]], [[KY]]
; CHECK:         select i1 [[GT]], i32 [[XB]], i32 [[YB]]
; CHECK:         fcmp uno float %x, %x
; CHECK:         %m = bitcast
; CHECK:         icmp slt i32 {{%[0-9]+}}, {{%[0-9]+}}
; CHECK:         %n = bitcast
; OFF-LABEL: define agx_kernel void @mx(
; OFF-NOT:     sub i32 2147483647
; OFF:         %m = bitcast

; ASM-LABEL: mx:
; ASM-COUNT-2: icmpsel slt
; ASM:         icmpsel sgt
; ASM-COUNT-2: fcmpsel eq
; ASM:         icmpsel slt
; ASM:         icmpsel slt
; ASM-COUNT-2: fcmpsel eq
; ASM-NEXT:    device_store

define agx_kernel void @mx(ptr addrspace(1) %out, float %x, float %y) #0 {
  %m = call float @llvm.maxnum.f32(float %x, float %y), !agx.keep-denormals !0
  %n = call float @llvm.minnum.f32(float %m, float %y), !agx.keep-denormals !0
  store float %n, ptr addrspace(1) %out
  ret void
}

declare float @llvm.maxnum.f32(float, float)
declare float @llvm.minnum.f32(float, float)

attributes #0 = { "denormal-fp-math-f32"="preserve-sign,preserve-sign" }

!0 = !{}
