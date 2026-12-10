; RUN: llc -mtriple=agx -mcpu=agx-g13g -stop-after=agx-strict-fp < %s | FileCheck %s
; RUN: llc -mtriple=agx -mcpu=agx-g13g -stop-after=agx-strict-fp -agx-ieee-exp2-approx=0 < %s | FileCheck %s --check-prefix=OFF
; RUN: llc -mtriple=agx -mcpu=agx-g13g -stop-after=agx-strict-fp -agx-ieee-exp2-zero-window=0 < %s | FileCheck %s --check-prefix=WIN0
; RUN: llc -mtriple=agx -mcpu=agx-g14c -verify-machineinstrs < %s -o /dev/null

; An afn exp2 (fast mode's ex2.approx) keeping denormals
; (-agx-ieee-exp2-approx): the hardware's 2^x, one fma taking out the bias of
; a negative x (read one fixed-point unit low), and the integer scaling only
; for -150 <= x <= -126, where the hardware's result is denormal and flushed
; (below -150 2^x rounds to +0, the hardware's result:
; -agx-ieee-exp2-zero-window).

; CHECK-LABEL: define agx_kernel void @approx(
; CHECK:         %r = tail call afn float @llvm.exp2.f32(float %x)
; CHECK-NEXT:    [[N:%[0-9]+]] = fcmp olt float %x, 0.000000e+00
; CHECK-NEXT:    [[C:%[0-9]+]] = select i1 [[N]], float f0x33B17218, float 0.000000e+00
; CHECK-NEXT:    [[F:%[0-9]+]] = call float @llvm.fma.f32(float %r, float [[C]], float %r)
; CHECK-NEXT:    [[A:%[0-9]+]] = fadd float %x, 1.380000e+02
; CHECK-NEXT:    [[M:%[0-9]+]] = call float @llvm.fabs.f32(float [[A]])
; CHECK-NEXT:    [[D:%[0-9]+]] = fcmp ole float [[M]], 1.200000e+01
; CHECK-NEXT:    br i1 [[D]], {{.*}}, !prof
; CHECK:         call float @llvm.floor.f32
; CHECK:         phi float [ [[F]],
; Without afn, exp2 is the correctly rounded evaluation, not the hardware's.
; CHECK-LABEL: define agx_kernel void @exact(
; CHECK-NOT:     @llvm.exp2.f32(float %x)
; CHECK:         ret void
; WIN0-LABEL: define agx_kernel void @approx(
; WIN0:         fcmp ole float %x, -1.260000e+02
; WIN0-NEXT:    br i1
; OFF-LABEL: define agx_kernel void @approx(
; OFF:         call float @llvm.floor.f32

define agx_kernel void @approx(ptr addrspace(1) %out, float %x) #0 {
  %r = tail call afn float @llvm.exp2.f32(float %x), !agx.keep-denormals !0
  store float %r, ptr addrspace(1) %out
  ret void
}

define agx_kernel void @exact(ptr addrspace(1) %out, float %x) #0 {
  %r = tail call float @llvm.exp2.f32(float %x), !agx.keep-denormals !0
  store float %r, ptr addrspace(1) %out
  ret void
}

declare float @llvm.exp2.f32(float)

attributes #0 = { "denormal-fp-math-f32"="preserve-sign,preserve-sign" }
!0 = !{}
