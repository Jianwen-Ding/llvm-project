; RUN: llc -mtriple=agx -mcpu=agx-g13g -stop-after=agx-strict-fp < %s | FileCheck %s
; RUN: llc -mtriple=agx -mcpu=agx-g13g -stop-after=agx-strict-fp -agx-ieee-tg-store-int-data=0 < %s | FileCheck %s --check-prefix=NOINT
; RUN: llc -mtriple=agx -mcpu=agx-g14c -verify-machineinstrs < %s -o /dev/null

; An n-body style tile: the threadgroup array is filled with integer-typed
; stores of float bits (<2 x i64>, -agx-ieee-tg-store-int-data) and read back
; as floats whose uses are subtractions (-agx-ieee-load-group-add-uses). The
; load group reads only the stored array, so it tests the threadgroup flag
; (-agx-ieee-load-group-stored-any) instead of a key per loaded value.

; CHECK:         @nbody.agx_tiny_stored = internal addrspace(3) global [2 x i32] undef
; CHECK-LABEL: define agx_kernel void @nbody(
; CHECK:         [[F:%[0-9]+]] = bitcast <2 x i64> [[V:%[0-9]+]] to <4 x float>
; CHECK:         icmp ugt i32 {{.*}}, -1459617790
; CHECK:         store i32 1, ptr addrspace(3)
; CHECK-NEXT:    store <2 x i64> [[V]], ptr addrspace(3) %p
; CHECK:         load i32, ptr addrspace(3) @nbody.agx_tiny_stored
; CHECK:         %q = load <4 x float>
; CHECK-NOT:     call i32 @llvm.umax.i32
; CHECK-NOT:     call i32 @llvm.umax.i32
; CHECK:         ret void
; NOINT-NOT:     agx_tiny_stored

@T = internal addrspace(3) global [256 x <4 x float>] undef, align 16

define agx_kernel void @nbody(ptr addrspace(1) %in, ptr addrspace(1) %out, i32 %t) #0 {
  %v = load <2 x i64>, ptr addrspace(1) %in, align 16
  %p = getelementptr inbounds <4 x float>, ptr addrspace(3) @T, i32 %t
  store <2 x i64> %v, ptr addrspace(3) %p, align 16
  call void @llvm.agx.threadgroup.barrier()
  %q = load <4 x float>, ptr addrspace(3) @T, align 16
  %me = load <4 x float>, ptr addrspace(3) %p, align 16
  %x = extractelement <4 x float> %q, i64 0
  %y = extractelement <4 x float> %q, i64 1
  %z = extractelement <4 x float> %q, i64 2
  %w = extractelement <4 x float> %q, i64 3
  %mx = extractelement <4 x float> %me, i64 0
  %my = extractelement <4 x float> %me, i64 1
  %mz = extractelement <4 x float> %me, i64 2
  %dx = fsub float %x, %mx, !agx.keep-denormals !0
  %dy = fsub float %y, %my, !agx.keep-denormals !0
  %dz = fsub float %z, %mz, !agx.keep-denormals !0
  %d0 = call float @llvm.fma.f32(float %dx, float %dx, float 0x3EB0C6F7A0000000), !agx.keep-denormals !0
  %d1 = call float @llvm.fma.f32(float %dy, float %dy, float %d0), !agx.keep-denormals !0
  %d2 = call float @llvm.fma.f32(float %dz, float %dz, float %d1), !agx.keep-denormals !0
  %s = fmul float %w, %d2, !agx.keep-denormals !0
  %ax = call float @llvm.fma.f32(float %dx, float %s, float 0.0), !agx.keep-denormals !0
  %ay = call float @llvm.fma.f32(float %dy, float %s, float %ax), !agx.keep-denormals !0
  %az = call float @llvm.fma.f32(float %dz, float %s, float %ay), !agx.keep-denormals !0
  store float %az, ptr addrspace(1) %out
  ret void
}

declare float @llvm.fma.f32(float, float, float)
declare void @llvm.agx.threadgroup.barrier()

attributes #0 = { "denormal-fp-math-f32"="preserve-sign,preserve-sign" }
!0 = !{}
