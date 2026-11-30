; RUN: llc -mtriple=agx -mcpu=agx-g14c -O3 -stop-after=agx-batch-guarded-loads < %s | FileCheck %s
; RUN: llc -mtriple=agx -mcpu=agx-g14c -O3 -stop-after=agx-batch-guarded-loads -agx-guarded-loads-ahead=0 < %s | FileCheck %s --check-prefix=OFF
; RUN: llc -mtriple=agx -mcpu=agx-g14c -O3 -verify-machineinstrs < %s | FileCheck %s --check-prefix=ASM

; A convolution's taps inside the image only: each guarded block loads a
; pixel and a weight and adds their product to the sum. The products and the
; sums move after the last guard, as selects on the guards (the loads
; through phis, zero where a guard skips them), so that the guarded blocks
; hold only their loads and every tap's loads issue before the first wait.

; CHECK-LABEL: @taps(
; CHECK:       t0:
; CHECK-NEXT:    %pa0 = getelementptr
; CHECK-NEXT:    %a0 = load float
; CHECK-NEXT:    %w0 = load float
; CHECK-NEXT:    br label %j0
; CHECK:       j0:
; CHECK-NEXT:    %w0.g = phi float [ %w0, %t0 ], [ 0.000000e+00, %entry ]
; CHECK-NEXT:    %a0.g = phi float [ %a0, %t0 ], [ 0.000000e+00, %entry ]
; CHECK-NEXT:    br i1 %g1, label %t1, label %j1
; CHECK:       t1:
; CHECK-NOT:     fma
; CHECK:         br label %j1
; CHECK:       j1:
; CHECK-NEXT:    %w1.g = phi float [ %w1, %t1 ], [ 0.000000e+00, %j0 ]
; CHECK-NEXT:    %a1.g = phi float [ %a1, %t1 ], [ 0.000000e+00, %j0 ]
; CHECK-NEXT:    %f0 = call float @llvm.fma.f32(float %a0.g, float %w0.g, float 0.000000e+00)
; CHECK-NEXT:    [[S0:%.*]] = select i1 %g0, float %f0, float 0.000000e+00
; CHECK-NEXT:    %f1 = call float @llvm.fma.f32(float %a1.g, float %w1.g, float [[S0]])
; CHECK-NEXT:    [[S1:%.*]] = select i1 %g1, float %f1, float [[S0]]
; CHECK-NEXT:    store float [[S1]]
; OFF-LABEL: @taps(
; OFF:       t0:
; OFF:         %f0 = call float @llvm.fma.f32
; ASM-LABEL: taps:
; ASM:         device_load
; ASM-NOT:     wait
; ASM:         device_load
; ASM-NOT:     wait
; ASM:         device_load
; ASM-NOT:     wait
; ASM:         device_load
; ASM:         wait
define agx_kernel void @taps(ptr addrspace(1) %in, ptr addrspace(1) %wt, ptr addrspace(1) %out, i1 %g0, i1 %g1, i32 %o0, i32 %o1) {
entry:
  br i1 %g0, label %t0, label %j0

t0:
  %pa0 = getelementptr float, ptr addrspace(1) %in, i32 %o0
  %a0 = load float, ptr addrspace(1) %pa0, align 4
  %w0 = load float, ptr addrspace(1) %wt, align 4
  %f0 = call float @llvm.fma.f32(float %a0, float %w0, float 0.0)
  br label %j0

j0:
  %s0 = phi float [ 0.0, %entry ], [ %f0, %t0 ]
  br i1 %g1, label %t1, label %j1

t1:
  %pa1 = getelementptr float, ptr addrspace(1) %in, i32 %o1
  %a1 = load float, ptr addrspace(1) %pa1, align 4
  %pw1 = getelementptr float, ptr addrspace(1) %wt, i32 1
  %w1 = load float, ptr addrspace(1) %pw1, align 4
  %f1 = call float @llvm.fma.f32(float %a1, float %w1, float %s0)
  br label %j1

j1:
  %s1 = phi float [ %s0, %j0 ], [ %f1, %t1 ]
  store float %s1, ptr addrspace(1) %out, align 4
  ret void
}

declare float @llvm.fma.f32(float, float, float)
