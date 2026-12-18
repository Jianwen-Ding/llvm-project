; RUN: llc -mtriple=agx -mcpu=agx-g13g -stop-after=agx-strict-fp < %s | FileCheck %s
; RUN: llc -mtriple=agx -mcpu=agx-g13g -stop-after=agx-strict-fp -agx-ieee-rare-zero-factors=0 < %s | FileCheck %s --check-prefix=OFF
; RUN: llc -mtriple=agx -mcpu=agx-g13g -verify-machineinstrs < %s -o /dev/null

; A keep-denormals product's check lets a tiny result pass where a factor is
; zero. A reciprocal square root is zero only for +inf: with
; -agx-ieee-rare-zero-factors (the default) it gets no zero test, and such a
; zero product takes the exact path like any other tiny result. The other
; factor keeps its test, and the product's use as a factor takes that test
; (-agx-ieee-run-product-zeros: where the check passes, m is zero only
; where w is).

; CHECK-LABEL: define agx_kernel void @scale(
; CHECK:         %m = fmul float %w, %r
; CHECK-NOT:     fcmp oeq float %r, 0.0
; CHECK:         sub i32 16777214,
; CHECK:         %n = fmul float %m, %z
; CHECK-NOT:     fcmp oeq float %m, 0.000000e+00
; CHECK:         br i1
; OFF-LABEL: define agx_kernel void @scale(
; OFF:         %m = fmul float %w, %r
; OFF:         fcmp oeq float %r, 0.000000e+00
; OFF:         %n = fmul float %m, %z

define agx_kernel void @scale(ptr addrspace(1) %out, float %w, float %y, float %z) #0 {
  %r = call float @llvm.agx.rsqrt.f32(float %y)
  %m = fmul float %w, %r, !agx.keep-denormals !0
  %n = fmul float %m, %z, !agx.keep-denormals !0
  store float %n, ptr addrspace(1) %out
  ret void
}

declare float @llvm.agx.rsqrt.f32(float)

attributes #0 = { "denormal-fp-math-f32"="preserve-sign,preserve-sign" }

!0 = !{}
