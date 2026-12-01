; RUN: llc -mtriple=agx -mcpu=agx-g14c -O3 -stop-after=agx-cluster-loop-loads < %s | FileCheck %s
; RUN: llc -mtriple=agx -mcpu=agx-g14c -O3 -stop-after=agx-cluster-loop-loads -agx-loop-loads-ahead=0 < %s | FileCheck %s --check-prefix=OFF
; RUN: llc -mtriple=agx -mcpu=agx-g14c -O3 -stop-after=agx-cluster-loop-loads -agx-loop-loads-keep-shared-data=0 < %s | FileCheck %s --check-prefix=SHARED
; RUN: llc -mtriple=agx -mcpu=agx-g14c -O3 -stop-after=agx-cluster-loop-loads -agx-loop-loads-invariant-past-barriers=0 < %s | FileCheck %s --check-prefix=NOINV
; RUN: llc -mtriple=agx -mcpu=agx-g14c -O3 -stop-after=agx-cluster-loop-loads -agx-loop-loads-past-shuffles=0 < %s | FileCheck %s --check-prefix=NOSHUF
; RUN: llc -mtriple=agx -mcpu=agx-g14c -O3 -verify-machineinstrs < %s | FileCheck %s --check-prefix=ASM

; An unrolled running maximum: each copy's load sits before the copy's
; compare and select, which depend on the previous copy's. The device loads
; and their addresses move ahead of that work, so that they issue back to
; back and their latencies overlap (the machine scheduler kept each next to
; its reader).

; CHECK-LABEL: @rowmax2(
; CHECK:       loop:
; CHECK:         = load float
; CHECK-NEXT:    = load float
; CHECK-NEXT:    fcmp ogt float %v0
; CHECK:         fcmp ogt float %v1
; OFF-LABEL: @rowmax2(
; OFF:         %v0 = load float
; OFF-NEXT:    %gt0 = fcmp ogt float %v0
; OFF:         %v1 = load float
; ASM-LABEL: rowmax2:
; ASM:         device_load
; ASM-NOT:     wait
; ASM:         device_load
; ASM:         wait
define agx_kernel void @rowmax2(ptr addrspace(1) %x, ptr addrspace(1) %out, i32 %s, i32 %n) {
entry:
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %loop ]
  %m = phi float [ -3.0e38, %entry ], [ %m1, %loop ]
  %p0 = getelementptr float, ptr addrspace(1) %x, i32 %i
  %v0 = load float, ptr addrspace(1) %p0, align 4
  %gt0 = fcmp ogt float %v0, %m
  %m0 = select i1 %gt0, float %v0, float %m
  %i1 = add nsw i32 %i, %s
  %p1 = getelementptr float, ptr addrspace(1) %x, i32 %i1
  %v1 = load float, ptr addrspace(1) %p1, align 4
  %gt1 = fcmp ogt float %v1, %m0
  %m1 = select i1 %gt1, float %v1, float %m0
  %i.next = add nsw i32 %i1, %s
  %c = icmp slt i32 %i.next, %n
  br i1 %c, label %loop, label %exit

exit:
  store float %m1, ptr addrspace(1) %out, align 4
  ret void
}

; A running argmax keeps each copy's index as data (the select of %j1 into
; %b1). Moving the second load ahead would move %j1 with it and keep it live
; across the copies; the load stays (-agx-loop-loads-keep-shared-data), and
; the machine scheduler issues the loads together without the longer range.

; CHECK-LABEL: @argmax2(
; CHECK:       loop:
; CHECK:         %v0 = load float
; CHECK:         %gt0 = fcmp ogt float %v0
; CHECK:         %j1 = select
; CHECK:         %v1 = load float
; SHARED-LABEL: @argmax2(
; SHARED:        %v1 = load float
; SHARED-NEXT:   %v0 = load float
; SHARED-NEXT:   %gt0 = fcmp ogt float %v0
define agx_kernel void @argmax2(ptr addrspace(1) %x, ptr addrspace(1) %out, i32 %s, i32 %n) {
entry:
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %loop ]
  %m = phi float [ -3.0e38, %entry ], [ %m1, %loop ]
  %b = phi i32 [ 0, %entry ], [ %b1, %loop ]
  %p0 = getelementptr float, ptr addrspace(1) %x, i32 %i
  %v0 = load float, ptr addrspace(1) %p0, align 4
  %gt0 = fcmp ogt float %v0, %m
  %m0 = select i1 %gt0, float %v0, float %m
  %b0 = select i1 %gt0, i32 %i, i32 %b
  %i1 = add nsw i32 %i, %s
  %in1 = icmp slt i32 %i1, %n
  %j1 = select i1 %in1, i32 %i1, i32 %i
  %p1 = getelementptr float, ptr addrspace(1) %x, i32 %j1
  %v1 = load float, ptr addrspace(1) %p1, align 4
  %gt1 = fcmp ogt float %v1, %m0
  %m1 = select i1 %gt1, float %v1, float %m0
  %b1 = select i1 %gt1, i32 %j1, i32 %b0
  %i.next = add nsw i32 %i1, %s
  %c = icmp slt i32 %i.next, %n
  br i1 %c, label %loop, label %exit

exit:
  store i32 %b1, ptr addrspace(1) %out, align 4
  ret void
}

; Invariant loads (!invariant.load, PTX's ld.global.nc of const __restrict__
; data) move past the block's stores and atomics: nothing writes their
; memory. The second copy's index and source loads issue with the first
; copy's, before its store (-agx-loop-loads-invariant-past-barriers).

; CHECK-LABEL: @scatter2(
; CHECK:       loop:
; CHECK:         %k1 = load i32, {{.*}} !invariant.load
; CHECK:         %v1 = load float, {{.*}} !invariant.load
; CHECK:         store float %v0
; CHECK:         store float %v1
; NOINV-LABEL: @scatter2(
; NOINV:         store float %v0
; NOINV:         %k1 = load i32
; NOINV:         store float %v1
define agx_kernel void @scatter2(ptr addrspace(1) %out, ptr addrspace(1) %idx, ptr addrspace(1) %src, i32 %s, i32 %n) {
entry:
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %loop ]
  %pk0 = getelementptr i32, ptr addrspace(1) %idx, i32 %i
  %k0 = load i32, ptr addrspace(1) %pk0, align 4, !invariant.load !1
  %pv0 = getelementptr float, ptr addrspace(1) %src, i32 %i
  %v0 = load float, ptr addrspace(1) %pv0, align 4, !invariant.load !1
  %po0 = getelementptr float, ptr addrspace(1) %out, i32 %k0
  store float %v0, ptr addrspace(1) %po0, align 4
  %i1 = add nsw i32 %i, %s
  %pk1 = getelementptr i32, ptr addrspace(1) %idx, i32 %i1
  %k1 = load i32, ptr addrspace(1) %pk1, align 4, !invariant.load !1
  %pv1 = getelementptr float, ptr addrspace(1) %src, i32 %i1
  %v1 = load float, ptr addrspace(1) %pv1, align 4, !invariant.load !1
  %po1 = getelementptr float, ptr addrspace(1) %out, i32 %k1
  store float %v1, ptr addrspace(1) %po1, align 4
  %i.next = add nsw i32 %i1, %s
  %c = icmp slt i32 %i.next, %n
  br i1 %c, label %loop, label %exit

exit:
  ret void
}

!1 = !{}

; A SIMD-group shuffle is convergent but touches no memory: the second
; copy's load moves past the first copy's shuffle (-agx-loop-loads-past-shuffles).

; CHECK-LABEL: @shufsum2(
; CHECK:       loop:
; CHECK-DAG:     %v0 = load float
; CHECK-DAG:     %v1 = load float
; CHECK:         call float @llvm.agx.{{simd|quad}}.shuffle.xor.f32
; NOSHUF-LABEL: @shufsum2(
; NOSHUF:        %v0 = load float
; NOSHUF:        call float @llvm.agx.{{simd|quad}}.shuffle.xor.f32
; NOSHUF:        %v1 = load float
define agx_kernel void @shufsum2(ptr addrspace(1) %x, ptr addrspace(1) %out, i32 %s, i32 %n) {
entry:
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %loop ]
  %acc = phi float [ 0.0, %entry ], [ %a1, %loop ]
  %p0 = getelementptr float, ptr addrspace(1) %x, i32 %i
  %v0 = load float, ptr addrspace(1) %p0, align 4
  %t0 = call float @llvm.agx.simd.shuffle.xor.f32(float %v0, i32 1)
  %u0 = fadd float %v0, %t0
  %a0 = fadd float %acc, %u0
  %i1 = add nsw i32 %i, %s
  %p1 = getelementptr float, ptr addrspace(1) %x, i32 %i1
  %v1 = load float, ptr addrspace(1) %p1, align 4
  %t1 = call float @llvm.agx.simd.shuffle.xor.f32(float %v1, i32 1)
  %u1 = fadd float %v1, %t1
  %a1 = fadd float %a0, %u1
  %i.next = add nsw i32 %i1, %s
  %c = icmp slt i32 %i.next, %n
  br i1 %c, label %loop, label %exit

exit:
  store float %a1, ptr addrspace(1) %out, align 4
  ret void
}

declare float @llvm.agx.simd.shuffle.xor.f32(float, i32)
