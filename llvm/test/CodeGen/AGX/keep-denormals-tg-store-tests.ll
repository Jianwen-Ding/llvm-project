; RUN: llc -mtriple=agx -mcpu=agx-g13g -stop-after=agx-strict-fp < %s | FileCheck %s
; RUN: llc -mtriple=agx -mcpu=agx-g13g -stop-after=agx-strict-fp -agx-ieee-tg-store-tests=0 < %s | FileCheck %s --check-prefix=OFF
; RUN: llc -mtriple=agx -mcpu=agx-g13g -stop-after=agx-strict-fp -agx-ieee-tg-flag-after-barrier=0 < %s | FileCheck %s --check-prefix=NOHOIST
; RUN: llc -mtriple=agx -mcpu=agx-g14c -verify-machineinstrs < %s -o /dev/null

; Threadgroup arrays written only with stores of floats and read only with
; float loads (-agx-ieee-tg-store-tests): each store tests its value (some
; lane nonzero below 2^-40) and sets a threadgroup flag, cleared on entry
; before a barrier, and a load group reading only such arrays tests the flag
; (one threadgroup load) instead of a key per loaded value. Without a load
; group reading the flag the store tests are removed again.

; CHECK:         @tile.agx_tiny_stored = internal addrspace(3) global [2 x i32] undef, align 4
; CHECK-NOT:     @reduce.agx_tiny_stored
; CHECK-LABEL: define agx_kernel void @tile(
; CHECK-NEXT:    store i32 0, ptr addrspace(3) @tile.agx_tiny_stored
; CHECK-NEXT:    call void @llvm.agx.threadgroup.barrier()
; CHECK:         [[S:%[0-9]+]] = shl i32 {{.*}}, 1
; CHECK-NEXT:    [[K:%[0-9]+]] = sub i32 1, [[S]]
; CHECK-NEXT:    [[T:%[0-9]+]] = icmp ugt i32 [[K]], -1459617790
; CHECK-NEXT:    [[I:%[0-9]+]] = select i1 [[T]], i32 0, i32 1
; CHECK-NEXT:    [[P:%[0-9]+]] = getelementptr inbounds [2 x i32], ptr addrspace(3) @tile.agx_tiny_stored, i32 0, i32 [[I]]
; CHECK-NEXT:    store i32 1, ptr addrspace(3) [[P]]
; CHECK-NEXT:    store float %v, ptr addrspace(3) %pa
; CHECK:         store float %v, ptr addrspace(3) %pb
; CHECK-NEXT:    call void @llvm.agx.threadgroup.barrier()
; CHECK-NEXT:    [[F:%[0-9]+]] = load i32, ptr addrspace(3) @tile.agx_tiny_stored
; CHECK-NEXT:    icmp ne i32 [[F]], 0
; CHECK-NEXT:    %a = load <4 x float>
; CHECK:         %b = load <4 x float>
; CHECK-NOT:     call i32 @llvm.umax.i32
; CHECK-NOT:     load i32, ptr addrspace(3) @tile.agx_tiny_stored
; CHECK:         ret void
; CHECK-LABEL: define agx_kernel void @reduce(
; CHECK-NOT:     agx_tiny_stored
; CHECK:         ret void
; OFF-NOT:       agx_tiny_stored
; Without -agx-ieee-tg-flag-after-barrier the group loads the flag itself.
; NOHOIST-LABEL: define agx_kernel void @tile(
; NOHOIST:         %b = load <4 x float>
; NOHOIST:         [[F:%[0-9]+]] = load i32, ptr addrspace(3) @tile.agx_tiny_stored
; NOHOIST-NEXT:    icmp ne i32 [[F]], 0

@A = internal addrspace(3) global [256 x float] undef, align 16
@B = internal addrspace(3) global [256 x float] undef, align 16
@R = internal addrspace(3) global [256 x float] undef, align 16

define agx_kernel void @tile(ptr addrspace(1) %in, ptr addrspace(1) %out, i32 %t) #0 {
  %v = load float, ptr addrspace(1) %in
  %pa = getelementptr inbounds float, ptr addrspace(3) @A, i32 %t
  %pb = getelementptr inbounds float, ptr addrspace(3) @B, i32 %t
  store float %v, ptr addrspace(3) %pa
  store float %v, ptr addrspace(3) %pb
  call void @llvm.agx.threadgroup.barrier()
  %a = load <4 x float>, ptr addrspace(3) @A, align 16
  %b = load <4 x float>, ptr addrspace(3) @B, align 16
  %a0 = extractelement <4 x float> %a, i64 0
  %a1 = extractelement <4 x float> %a, i64 1
  %a2 = extractelement <4 x float> %a, i64 2
  %a3 = extractelement <4 x float> %a, i64 3
  %b0 = extractelement <4 x float> %b, i64 0
  %b1 = extractelement <4 x float> %b, i64 1
  %b2 = extractelement <4 x float> %b, i64 2
  %b3 = extractelement <4 x float> %b, i64 3
  %c00 = call float @llvm.fma.f32(float %a0, float %b0, float 0.0), !agx.keep-denormals !0
  %c01 = call float @llvm.fma.f32(float %a0, float %b1, float %c00), !agx.keep-denormals !0
  %c02 = call float @llvm.fma.f32(float %a0, float %b2, float %c01), !agx.keep-denormals !0
  %c03 = call float @llvm.fma.f32(float %a0, float %b3, float %c02), !agx.keep-denormals !0
  %c10 = call float @llvm.fma.f32(float %a1, float %b0, float %c03), !agx.keep-denormals !0
  %c11 = call float @llvm.fma.f32(float %a1, float %b1, float %c10), !agx.keep-denormals !0
  %c12 = call float @llvm.fma.f32(float %a1, float %b2, float %c11), !agx.keep-denormals !0
  %c13 = call float @llvm.fma.f32(float %a1, float %b3, float %c12), !agx.keep-denormals !0
  %c20 = call float @llvm.fma.f32(float %a2, float %b0, float %c13), !agx.keep-denormals !0
  %c21 = call float @llvm.fma.f32(float %a2, float %b1, float %c20), !agx.keep-denormals !0
  %c22 = call float @llvm.fma.f32(float %a2, float %b2, float %c21), !agx.keep-denormals !0
  %c23 = call float @llvm.fma.f32(float %a2, float %b3, float %c22), !agx.keep-denormals !0
  %c30 = call float @llvm.fma.f32(float %a3, float %b0, float %c23), !agx.keep-denormals !0
  %c31 = call float @llvm.fma.f32(float %a3, float %b1, float %c30), !agx.keep-denormals !0
  %c32 = call float @llvm.fma.f32(float %a3, float %b2, float %c31), !agx.keep-denormals !0
  %c33 = call float @llvm.fma.f32(float %a3, float %b3, float %c32), !agx.keep-denormals !0
  store float %c33, ptr addrspace(1) %out
  ret void
}

define agx_kernel void @reduce(ptr addrspace(1) %in, ptr addrspace(1) %out, i32 %t) #0 {
  %v = load float, ptr addrspace(1) %in
  %p = getelementptr inbounds float, ptr addrspace(3) @R, i32 %t
  store float %v, ptr addrspace(3) %p
  call void @llvm.agx.threadgroup.barrier()
  %w = load float, ptr addrspace(3) @R
  %r = fadd float %v, %w, !agx.keep-denormals !0
  store float %r, ptr addrspace(1) %out
  ret void
}

declare float @llvm.fma.f32(float, float, float)
declare void @llvm.agx.threadgroup.barrier()

attributes #0 = { "denormal-fp-math-f32"="preserve-sign,preserve-sign" }
!0 = !{}
