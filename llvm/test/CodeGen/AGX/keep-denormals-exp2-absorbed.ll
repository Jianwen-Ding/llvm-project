; RUN: llc -mtriple=agx -mcpu=agx-g13g -stop-after=agx-strict-fp -agx-ieee-exp2-approx=0 < %s | FileCheck %s
; RUN: llc -mtriple=agx -mcpu=agx-g13g -stop-after=agx-strict-fp -agx-ieee-exp2-approx=0 -agx-ieee-exp2-absorbed=0 < %s | FileCheck %s --check-prefix=OFF
; RUN: llc -mtriple=agx -mcpu=agx-g14c -verify-machineinstrs < %s -o /dev/null

; An IEEE exp2 whose users all add a constant of magnitude >= 2^-100 (a
; sigmoid's 1 + exp(-x)): a denormal result and +0 give the same sum, so the
; result is +0 below the normal range, with no integer scaling path.

; CHECK-LABEL: define agx_kernel void @sigmoid_den(
; CHECK:         icmp slt i32 %{{[0-9]+}}, -126
; CHECK-NEXT:    select i1 %{{[0-9]+}}, float 0.000000e+00, float
; CHECK-NOT:     br i1
; CHECK:         ret void
; OFF-LABEL: define agx_kernel void @sigmoid_den(
; OFF:         br i1

define agx_kernel void @sigmoid_den(ptr addrspace(1) %out, float %x) #0 {
  %e = call afn float @llvm.exp2.f32(float %x), !agx.keep-denormals !0
  %d = fadd float %e, 1.000000e+00
  store float %d, ptr addrspace(1) %out
  ret void
}

; Another use keeps the scaling, for denormal results only: n <= -151 gives +0
; first (-agx-ieee-exp2-underflow-zero).
; CHECK-LABEL: define agx_kernel void @kept(
; CHECK:         [[N:%[0-9]+]] = fptosi float
; CHECK:         [[B:%[0-9]+]] = add i32 [[N]], 126
; CHECK-NEXT:    icmp ult i32 [[B]], 254
; CHECK:         br i1 {{.*}}, label %[[DEN:[0-9]+]], label %[[JOIN:[0-9]+]], !prof
; CHECK:       [[DEN]]:
; CHECK-NEXT:    [[ABOVE:%[0-9]+]] = icmp sgt i32 [[N]], -151
; CHECK-NEXT:    br i1 [[ABOVE]], label %[[SCALE:[0-9]+]], label %[[END:[0-9]+]]
; CHECK:       [[END]]:
; CHECK-NEXT:    phi float [ 0.000000e+00, %[[DEN]] ], [ %{{[0-9]+}}, %[[SCALE]] ]
; CHECK:       [[JOIN]]:

define agx_kernel void @kept(ptr addrspace(1) %out, float %x) #0 {
  %e = call afn float @llvm.exp2.f32(float %x), !agx.keep-denormals !0
  %d = fadd float %e, 1.000000e+00
  %m = fmul float %d, %e
  store float %m, ptr addrspace(1) %out
  ret void
}

declare float @llvm.exp2.f32(float)

attributes #0 = { "denormal-fp-math-f32"="preserve-sign" }
!0 = !{}
