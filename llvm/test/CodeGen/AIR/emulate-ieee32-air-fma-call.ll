; RUN: opt -passes=air-emulate-f64,verify -S %s -o - | FileCheck %s

; Under air.ieee-fp32, a run of f32 operations that includes a call of the AIR
; function air.fma.f32 tests the call's arguments for denormals, not its
; callee (a bitcast of the function to i32 used to fail).

target triple = "air64-apple-macosx15.0.0"

; CHECK-LABEL: define void @k(
; CHECK-NOT: bitcast ptr
; CHECK: %f = call float @llvm.fma.f32(float %m, float %b, float %c)
; CHECK: br i1 %{{[0-9]+}}, label %{{.*}}, label %.split.ieee32.slow
define void @k(ptr addrspace(1) %p, float %a, float %b, float %c) {
  %m = fmul float %a, %b
  %f = call float @air.fma.f32(float %m, float %b, float %c)
  store float %f, ptr addrspace(1) %p
  ret void
}

declare float @air.fma.f32(float, float, float) #0

attributes #0 = { nounwind willreturn memory(none) }

!llvm.module.flags = !{!0}
!0 = !{i32 4, !"air.ieee-fp32", i32 1}
