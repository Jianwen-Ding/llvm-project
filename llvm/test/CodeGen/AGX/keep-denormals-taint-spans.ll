; RUN: llc -mtriple=agx -mcpu=agx-g14c -stop-after=agx-strict-fp -agx-ieee-taint-spans < %s | FileCheck %s
; RUN: llc -mtriple=agx -mcpu=agx-g14c -stop-after=agx-strict-fp -agx-ieee-taint-spans=false < %s | FileCheck %s --check-prefix=OFF
; RUN: llc -mtriple=agx -mcpu=agx-g14c -verify-machineinstrs -agx-ieee-taint-spans < %s -o /dev/null

; -agx-ieee-taint-spans: the fmas of a register tile over two tested loads
; are multiples of 2^-126 while the thread's taint (a loaded value nonzero
; below 2^-40) is clear, their only test. One branch on the taint before the
; span: the hardware's fmas (untagged), or an exact copy whose fmas are each
; their slow path in a block of its own under the taint, no hardware result.
; ZLUDA's tests/ptxconf/extra/tile_tiny.ptx runs such a tile with tiny values.
; (Off by default while its cost is measured: EXPERIMENTS L16-E327.)

; CHECK-LABEL: @k(
; CHECK: [[T:%.*]] = icmp ugt i32 {{.*}}, -1459617790
; CHECK: [[C:%.*]] = or i1 false, [[T]]
; CHECK-NEXT: br i1 [[C]], label %.taint.fast.exact, label %.taint.fast
; CHECK: .taint.fast:
; CHECK-NEXT: %c00 = call float @llvm.fma.f32(float %a.i0, float %b.i0, float 0.000000e+00){{$}}
; CHECK-NOT: br
; CHECK: %d33 = call float @llvm.fma.f32(float %a.i3, float %b.i3, float %c33){{$}}
; CHECK-NEXT: br label %.taint.join
; CHECK: .taint.fast.exact:
; CHECK-NEXT: br i1 [[C]], label %[[SLOW:.*]], label
; CHECK: [[SLOW]]:
; CHECK-NOT: @llvm.fma.f32(float %a.i0, float %b.i0, float 0.000000e+00)
; CHECK: mul i64
; CHECK: .taint.join:
; CHECK-NEXT: %d00{{.*}} = phi float [ %d00, %.taint.fast ], [

; OFF-LABEL: @k(
; OFF-NOT: taint.fast
; OFF: br i1

define void @k(ptr addrspace(1) %pa, ptr addrspace(1) %pb, ptr addrspace(1) %out) {
  %a = load <4 x float>, ptr addrspace(1) %pa, align 16
  %b = load <4 x float>, ptr addrspace(1) %pb, align 16
  %a0 = extractelement <4 x float> %a, i64 0
  %a1 = extractelement <4 x float> %a, i64 1
  %a2 = extractelement <4 x float> %a, i64 2
  %a3 = extractelement <4 x float> %a, i64 3
  %b0 = extractelement <4 x float> %b, i64 0
  %b1 = extractelement <4 x float> %b, i64 1
  %b2 = extractelement <4 x float> %b, i64 2
  %b3 = extractelement <4 x float> %b, i64 3
  %c00 = call float @llvm.fma.f32(float %a0, float %b0, float 0.0), !agx.keep-denormals !0
  %c01 = call float @llvm.fma.f32(float %a0, float %b1, float 0.0), !agx.keep-denormals !0
  %c02 = call float @llvm.fma.f32(float %a0, float %b2, float 0.0), !agx.keep-denormals !0
  %c03 = call float @llvm.fma.f32(float %a0, float %b3, float 0.0), !agx.keep-denormals !0
  %c10 = call float @llvm.fma.f32(float %a1, float %b0, float 0.0), !agx.keep-denormals !0
  %c11 = call float @llvm.fma.f32(float %a1, float %b1, float 0.0), !agx.keep-denormals !0
  %c12 = call float @llvm.fma.f32(float %a1, float %b2, float 0.0), !agx.keep-denormals !0
  %c13 = call float @llvm.fma.f32(float %a1, float %b3, float 0.0), !agx.keep-denormals !0
  %c20 = call float @llvm.fma.f32(float %a2, float %b0, float 0.0), !agx.keep-denormals !0
  %c21 = call float @llvm.fma.f32(float %a2, float %b1, float 0.0), !agx.keep-denormals !0
  %c22 = call float @llvm.fma.f32(float %a2, float %b2, float 0.0), !agx.keep-denormals !0
  %c23 = call float @llvm.fma.f32(float %a2, float %b3, float 0.0), !agx.keep-denormals !0
  %c30 = call float @llvm.fma.f32(float %a3, float %b0, float 0.0), !agx.keep-denormals !0
  %c31 = call float @llvm.fma.f32(float %a3, float %b1, float 0.0), !agx.keep-denormals !0
  %c32 = call float @llvm.fma.f32(float %a3, float %b2, float 0.0), !agx.keep-denormals !0
  %c33 = call float @llvm.fma.f32(float %a3, float %b3, float 0.0), !agx.keep-denormals !0
  %d00 = call float @llvm.fma.f32(float %a0, float %b0, float %c00), !agx.keep-denormals !0
  %d01 = call float @llvm.fma.f32(float %a1, float %b0, float %c01), !agx.keep-denormals !0
  %d02 = call float @llvm.fma.f32(float %a2, float %b0, float %c02), !agx.keep-denormals !0
  %d03 = call float @llvm.fma.f32(float %a3, float %b0, float %c03), !agx.keep-denormals !0
  %d10 = call float @llvm.fma.f32(float %a0, float %b1, float %c10), !agx.keep-denormals !0
  %d11 = call float @llvm.fma.f32(float %a1, float %b1, float %c11), !agx.keep-denormals !0
  %d12 = call float @llvm.fma.f32(float %a2, float %b1, float %c12), !agx.keep-denormals !0
  %d13 = call float @llvm.fma.f32(float %a3, float %b1, float %c13), !agx.keep-denormals !0
  %d20 = call float @llvm.fma.f32(float %a0, float %b2, float %c20), !agx.keep-denormals !0
  %d21 = call float @llvm.fma.f32(float %a1, float %b2, float %c21), !agx.keep-denormals !0
  %d22 = call float @llvm.fma.f32(float %a2, float %b2, float %c22), !agx.keep-denormals !0
  %d23 = call float @llvm.fma.f32(float %a3, float %b2, float %c23), !agx.keep-denormals !0
  %d30 = call float @llvm.fma.f32(float %a0, float %b3, float %c30), !agx.keep-denormals !0
  %d31 = call float @llvm.fma.f32(float %a1, float %b3, float %c31), !agx.keep-denormals !0
  %d32 = call float @llvm.fma.f32(float %a2, float %b3, float %c32), !agx.keep-denormals !0
  %d33 = call float @llvm.fma.f32(float %a3, float %b3, float %c33), !agx.keep-denormals !0
  %o00 = getelementptr float, ptr addrspace(1) %out, i32 0
  store float %d00, ptr addrspace(1) %o00
  %o01 = getelementptr float, ptr addrspace(1) %out, i32 1
  store float %d01, ptr addrspace(1) %o01
  %o02 = getelementptr float, ptr addrspace(1) %out, i32 2
  store float %d02, ptr addrspace(1) %o02
  %o03 = getelementptr float, ptr addrspace(1) %out, i32 3
  store float %d03, ptr addrspace(1) %o03
  %o10 = getelementptr float, ptr addrspace(1) %out, i32 4
  store float %d10, ptr addrspace(1) %o10
  %o11 = getelementptr float, ptr addrspace(1) %out, i32 5
  store float %d11, ptr addrspace(1) %o11
  %o12 = getelementptr float, ptr addrspace(1) %out, i32 6
  store float %d12, ptr addrspace(1) %o12
  %o13 = getelementptr float, ptr addrspace(1) %out, i32 7
  store float %d13, ptr addrspace(1) %o13
  %o20 = getelementptr float, ptr addrspace(1) %out, i32 8
  store float %d20, ptr addrspace(1) %o20
  %o21 = getelementptr float, ptr addrspace(1) %out, i32 9
  store float %d21, ptr addrspace(1) %o21
  %o22 = getelementptr float, ptr addrspace(1) %out, i32 10
  store float %d22, ptr addrspace(1) %o22
  %o23 = getelementptr float, ptr addrspace(1) %out, i32 11
  store float %d23, ptr addrspace(1) %o23
  %o30 = getelementptr float, ptr addrspace(1) %out, i32 12
  store float %d30, ptr addrspace(1) %o30
  %o31 = getelementptr float, ptr addrspace(1) %out, i32 13
  store float %d31, ptr addrspace(1) %o31
  %o32 = getelementptr float, ptr addrspace(1) %out, i32 14
  store float %d32, ptr addrspace(1) %o32
  %o33 = getelementptr float, ptr addrspace(1) %out, i32 15
  store float %d33, ptr addrspace(1) %o33
  ret void
}

!0 = !{}
