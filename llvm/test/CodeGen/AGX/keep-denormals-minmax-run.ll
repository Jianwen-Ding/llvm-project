; RUN: llc -mtriple=agx -mcpu=agx-g14c -stop-after=agx-strict-fp < %s | FileCheck %s
; RUN: llc -mtriple=agx -mcpu=agx-g14c -stop-after=agx-strict-fp -agx-ieee-group-minmax=0 < %s | FileCheck %s --check-prefix=OFF
; RUN: llc -mtriple=agx -mcpu=agx-g14c -stop-after=agx-strict-fp -agx-ieee-minmax-result-test=0 < %s | FileCheck %s --check-prefix=OPS
; RUN: llc -mtriple=agx -mcpu=agx-g14c < %s | FileCheck %s --check-prefix=ASM

; A keep-denormals maximumnum in a run checked together (softmax's online
; max before its exp): the hardware's, whose compare sees a denormal as a
; zero, unless both operands are below 2^-126 (or NaN), the run's exact path.
; That is checked by the result: |m| >= 2^-126 only if an operand was normal
; (and m is then that operand). With a constant operand (relu) the other
; operand is tested instead, so max(x, 0) = 0 is not an exact-path case.
; Its flags stay on the hardware call (nsz: no fix for zeros of two signs,
; also once the DAG has pushed a freeze through it).

; CHECK-LABEL: define agx_kernel void @step(
; CHECK:         %m = call nsz float @llvm.maximumnum.f32(float %x, float %y)
; CHECK:         [[AM:%[0-9]+]] = call float @llvm.fabs.f32(float %m)
; CHECK:         fcmp oge float [[AM]], f0x00800000
; CHECK-NOT:     sub i32 2147483647
; CHECK:         br i1
; CHECK-LABEL: define agx_kernel void @relu(
; CHECK:         %m = call {{.*}}float @llvm.maxnum.f32(float %x, float 0.000000e+00)
; CHECK:         [[RX:%[0-9]+]] = call float @llvm.fabs.f32(float %x)
; CHECK:         fcmp oge float [[RX]], f0x00800000
; CHECK:         br i1
; OPS-LABEL: define agx_kernel void @step(
; OPS:         [[AX:%[0-9]+]] = call float @llvm.fabs.f32(float %x)
; OPS:         fcmp oge float [[AX]], f0x00800000
; OPS:         [[AY:%[0-9]+]] = call float @llvm.fabs.f32(float %y)
; OPS:         fcmp oge float [[AY]], f0x00800000
; OFF-LABEL: define agx_kernel void @step(
; OFF:         sub i32 2147483647

; ASM-LABEL: step:
; ASM:         simd_shuffle_xor [[Y:r[0-9]+]], u2, 16
; ASM-NOT:     icmpsel sgt
; ASM-NOT:     fmul32 {{r[0-9]+}}, {{r[0-9]+}}, 1.0
; ASM:         fcmpsel gtn, {{r[0-9]+}}, u2, [[Y]], u2, [[Y]]
; ASM-NOT:     fcmpsel eq, {{r[0-9]+}}, u2, [[Y]]
; ASM:         if_icmp

define agx_kernel void @step(ptr addrspace(1) %out, float %x, float %s, float %s2) #0 {
  %xb = bitcast float %x to i32
  %yb = call i32 @llvm.agx.simd.shuffle.xor.i32(i32 %xb, i32 16)
  %y = bitcast i32 %yb to float
  %m = call nsz float @llvm.maximumnum.f32(float %x, float %y), !agx.keep-denormals !0
  %e = fsub float %x, %m, !agx.keep-denormals !0
  %f = fmul float %e, 1.5, !agx.keep-denormals !0
  %g = call afn float @llvm.exp2.f32(float %f), !agx.keep-denormals !0
  %e2 = fsub float %y, %m, !agx.keep-denormals !0
  %f2 = fmul float %e2, 1.5, !agx.keep-denormals !0
  %g2 = call afn float @llvm.exp2.f32(float %f2), !agx.keep-denormals !0
  %h = fmul float %g2, %s2, !agx.keep-denormals !0
  %r = call float @llvm.fma.f32(float %s, float %g, float %h), !agx.keep-denormals !0
  store float %r, ptr addrspace(1) %out
  %o2 = getelementptr float, ptr addrspace(1) %out, i32 1
  store float %m, ptr addrspace(1) %o2
  ret void
}

define agx_kernel void @relu(ptr addrspace(1) %out, float %x, float %s) #0 {
  %m = call float @llvm.maxnum.f32(float %x, float 0.0), !agx.keep-denormals !0
  %f = fmul float %m, 1.5, !agx.keep-denormals !0
  %g = call afn float @llvm.exp2.f32(float %f), !agx.keep-denormals !0
  %r = fmul float %g, %s, !agx.keep-denormals !0
  store float %r, ptr addrspace(1) %out
  ret void
}

declare i32 @llvm.agx.simd.shuffle.xor.i32(i32, i32)
declare float @llvm.maximumnum.f32(float, float)
declare float @llvm.maxnum.f32(float, float)
declare float @llvm.exp2.f32(float)
declare float @llvm.fma.f32(float, float, float)

attributes #0 = { "denormal-fp-math-f32"="ieee,ieee" }
!0 = !{}
