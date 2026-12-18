; RUN: llc -mtriple=agx -mcpu=agx-g13g -stop-after=agx-strict-fp -agx-ieee-compare-ge-keys=0 < %s | FileCheck %s
; RUN: llc -mtriple=agx -mcpu=agx-g13g -stop-after=agx-strict-fp -agx-ieee-compare-key-selects=0 -agx-ieee-compare-ge-keys=0 < %s | FileCheck %s --check-prefix=OFF
; RUN: llc -mtriple=agx -mcpu=agx-g14c -verify-machineinstrs < %s -o /dev/null

; Keep-denormals comparisons order denormals with integer keys. A running
; maximum compares each value with the select of the previous step, whose
; key is the select of the keys that step's comparison built.

; CHECK-LABEL: define agx_kernel void @runmax(
; CHECK:         [[KV1:%[0-9]+]] = select i1 %{{[0-9]+}}, i32 %{{[0-9]+}}, i32 %1
; CHECK:         [[KM0:%[0-9]+]] = select i1 %{{[0-9]+}}, i32 %{{[0-9]+}}, i32 %2
; CHECK:         [[C1:%[0-9]+]] = select i1 %{{[0-9]+}}, i1 %{{[0-9]+}}, i1 %c1
; CHECK:         %m1 = select i1 [[C1]], float %v1, float %m0
; CHECK:         [[K:%[0-9]+]] = select i1 [[C1]], i32 [[KV1]], i32 [[KM0]]
; CHECK-NEXT:    icmp sgt i32 %{{[0-9]+}}, [[K]]
; OFF-LABEL: define agx_kernel void @runmax(
; OFF:           [[B:%[0-9]+]] = bitcast float %m1 to i32
; OFF:           sub i32 -2147483648, [[B]]
define agx_kernel void @runmax(ptr addrspace(1) %out, float %m0, float %v1, float %v2) #0 {
  %c1 = fcmp ogt float %v1, %m0, !agx.keep-denormals !0
  %m1 = select i1 %c1, float %v1, float %m0
  %c2 = fcmp ogt float %v2, %m1, !agx.keep-denormals !0
  %m2 = select i1 %c2, float %v2, float %m1
  store float %m2, ptr addrspace(1) %out
  ret void
}

attributes #0 = { "denormal-fp-math-f32"="preserve-sign,preserve-sign" }
!0 = !{}
