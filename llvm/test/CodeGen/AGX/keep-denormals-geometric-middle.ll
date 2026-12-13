; RUN: llc -mtriple=agx -mcpu=agx-g13g -stop-after=agx-strict-fp < %s | FileCheck %s
; RUN: llc -mtriple=agx -mcpu=agx-g13g -stop-after=agx-strict-fp -agx-ieee-geometric-middle=0 -agx-ieee-run-product-zeros=0 < %s | FileCheck %s --check-prefix=OFF
; RUN: llc -mtriple=agx -mcpu=agx-g13g -stop-after=agx-strict-fp -agx-ieee-run-product-zeros=0 < %s | FileCheck %s --check-prefix=PZOFF
; RUN: llc -mtriple=agx -mcpu=agx-g14c -verify-machineinstrs < %s -o /dev/null

; m * r^3 as p1 = m * r, p2 = r * p1, p3 = r * p2 (an inverse-cube force) with
; r an rsqrt, rarely zero (-agx-ieee-geometric-middle): |p2| is about the
; geometric mean of |p1| and |p3|, so only p1 and p3 are tested for tiny
; results; p3's zero exemption tests p1, not p2, which reads as zero where
; the hardware flushed it, and p1's test is m's (-agx-ieee-run-product-zeros:
; where the check passes, p1 is zero only where m is).

; CHECK-LABEL: define agx_kernel void @cube(
; CHECK:         %p1 = fmul float %m, [[R:%[0-9a-z]+]]
; CHECK:         fcmp ule float {{.*}}, f0x01000000
; CHECK:         %p2 = fmul float {{%[0-9a-z]+}}, %p1
; CHECK-NOT:     fcmp
; CHECK:         %p3 = fmul float [[R]], %p2
; CHECK-NOT:     fcmp oeq float %p1, 0.000000e+00
; CHECK-NOT:     fcmp oeq float %p2, 0.000000e+00
; CHECK:         fcmp ule float {{.*}}, f0x01000000
; CHECK:         br i1
; OFF-LABEL: define agx_kernel void @cube(
; OFF:         fcmp oeq float %p2, 0.000000e+00
; PZOFF-LABEL: define agx_kernel void @cube(
; PZOFF:         %p3 = fmul float
; PZOFF:         fcmp oeq float %p1, 0.000000e+00

define agx_kernel void @cube(ptr addrspace(1) %out, float %m, float %s) #0 {
  %r = call float @llvm.agx.rsqrt.f32(float %s), !agx.keep-denormals !0
  %p1 = fmul float %m, %r, !agx.keep-denormals !0
  %p2 = fmul float %r, %p1, !agx.keep-denormals !0
  %p3 = fmul float %r, %p2, !agx.keep-denormals !0
  store float %p3, ptr addrspace(1) %out
  ret void
}

; Without the third product p2 is an end: tested.
; CHECK-LABEL: define agx_kernel void @square(
; CHECK:         %p1 = fmul float %m,
; CHECK:         %p2 = fmul float {{%[0-9a-z]+}}, %p1
; CHECK-NOT:     fcmp oeq float %p1, 0.000000e+00
; CHECK:         fcmp ule float {{.*}}, f0x01000000

define agx_kernel void @square(ptr addrspace(1) %out, float %m, float %s) #0 {
  %r = call float @llvm.agx.rsqrt.f32(float %s), !agx.keep-denormals !0
  %p1 = fmul float %m, %r, !agx.keep-denormals !0
  %p2 = fmul float %r, %p1, !agx.keep-denormals !0
  store float %p2, ptr addrspace(1) %out
  ret void
}

declare float @llvm.agx.rsqrt.f32(float)

attributes #0 = { "denormal-fp-math-f32"="preserve-sign" }
!0 = !{}
