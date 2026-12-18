; RUN: llc -mtriple=agx -mcpu=agx-g13g -stop-after=agx-strict-fp < %s | FileCheck %s
; RUN: llc -mtriple=agx -mcpu=agx-g13g -stop-after=agx-strict-fp -agx-ieee-exp2-fix-normal=0 < %s | FileCheck %s --check-prefix=OFF
; RUN: llc -mtriple=agx -mcpu=agx-g14c -verify-machineinstrs < %s -o /dev/null

; An online-softmax step s' = s 2^(m - m') + 2^(x - m') checked as one run:
; the approximate 2^x's results reach the fma through their bias fix
; x < 0 ? fma(r, c, r) : r, the hardware's (flushed) fma of a run result, so the fma
; tests neither for a denormal (-agx-ieee-exp2-fix-normal); s it tests.

; CHECK-LABEL: define agx_kernel void @step(
; CHECK:         [[G1:%[0-9]+]] = call float @llvm.fma.f32(float %e1, float f0x33B17218, float %e1)
; CHECK-NEXT:    [[F1:%[0-9]+]] = select i1 {{%[0-9]+}}, float [[G1]], float %e1
; CHECK:         [[G2:%[0-9]+]] = call float @llvm.fma.f32(float %e2, float f0x33B17218, float %e2)
; CHECK-NEXT:    [[F2:%[0-9]+]] = select i1 {{%[0-9]+}}, float [[G2]], float %e2
; CHECK:         %r = tail call float @llvm.fma.f32(float %s, float [[F1]], float [[F2]])
; CHECK-NOT:     call i32 @llvm.umin.i32
; CHECK:         br i1
; OFF-LABEL: define agx_kernel void @step(
; OFF:         %r = tail call float @llvm.fma.f32
; OFF:         call i32 @llvm.umin.i32
; OFF:         br i1

define agx_kernel void @step(ptr addrspace(1) %out, float %s, float %a, float %b) #0 {
  %e1 = tail call afn float @llvm.exp2.f32(float %a), !agx.keep-denormals !0
  %e2 = tail call afn float @llvm.exp2.f32(float %b), !agx.keep-denormals !0
  %r = tail call float @llvm.fma.f32(float %s, float %e1, float %e2), !agx.keep-denormals !0
  store float %r, ptr addrspace(1) %out
  ret void
}

declare float @llvm.exp2.f32(float)
declare float @llvm.fma.f32(float, float, float)

attributes #0 = { "denormal-fp-math-f32"="preserve-sign,preserve-sign" }
!0 = !{}
