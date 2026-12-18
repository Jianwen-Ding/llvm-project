; RUN: llc -mtriple=agx -mcpu=agx-g14g < %s | FileCheck %s
; RUN: llc -mtriple=agx -mcpu=agx-g14g -agx-sink-barrier-fences=0 < %s | FileCheck %s --check-prefix=OFF

; A barrier's release fence that -O3 hoisted above a branch whose arms each run
; the barrier and its acquire fence moves back into the arms, so that the fence
; before each barrier orders for the one after it: one fence a path, not two.

@tg = internal addrspace(3) global [64 x i32] undef, align 4

; CHECK-LABEL: both_arms:
; CHECK: jmp_exec_none
; CHECK-NOT: {{memory_barrier|threadgroup_barrier}}
; CHECK: memory_barrier 1, 2, 9
; CHECK-NEXT: threadgroup_barrier
; CHECK-NOT: memory_barrier
; CHECK: jmp_exec_none
; CHECK-NOT: {{memory_barrier|threadgroup_barrier}}
; CHECK: memory_barrier 1, 2, 9
; CHECK-NEXT: threadgroup_barrier
; CHECK-NOT: memory_barrier
; CHECK: stop
; OFF-LABEL: both_arms:
; OFF-COUNT-3: memory_barrier 1, 2, 9
define agx_kernel void @both_arms(ptr addrspace(1) %in, ptr addrspace(1) %out) {
entry:
  %lid = call i32 @llvm.agx.thread.position.in.threadgroup.x()
  %v = load i32, ptr addrspace(1) %in
  %sp = getelementptr [64 x i32], ptr addrspace(3) @tg, i32 0, i32 %lid
  store i32 %v, ptr addrspace(3) %sp
  %neg = icmp slt i32 %v, 0
  fence syncscope("workgroup") release
  br i1 %neg, label %rev, label %rot
rev:
  call void @llvm.agx.threadgroup.barrier()
  fence syncscope("workgroup") acquire
  %rl = sub i32 63, %lid
  br label %j
rot:
  call void @llvm.agx.threadgroup.barrier()
  fence syncscope("workgroup") acquire
  %l1 = add i32 %lid, 1
  %l2 = and i32 %l1, 63
  br label %j
j:
  %idx = phi i32 [ %rl, %rev ], [ %l2, %rot ]
  %rp = getelementptr [64 x i32], ptr addrspace(3) @tg, i32 0, i32 %idx
  %r = load i32, ptr addrspace(3) %rp
  store i32 %r, ptr addrspace(1) %out
  ret void
}

; One arm without a barrier: the fence stays where it is.
; CHECK-LABEL: one_arm:
; CHECK: memory_barrier 1, 2, 9
; CHECK: if_icmp
define agx_kernel void @one_arm(ptr addrspace(1) %in, ptr addrspace(1) %out) {
entry:
  %lid = call i32 @llvm.agx.thread.position.in.threadgroup.x()
  %v = load i32, ptr addrspace(1) %in
  %sp = getelementptr [64 x i32], ptr addrspace(3) @tg, i32 0, i32 %lid
  store i32 %v, ptr addrspace(3) %sp
  %neg = icmp slt i32 %v, 0
  fence syncscope("workgroup") release
  br i1 %neg, label %rev, label %j
rev:
  call void @llvm.agx.threadgroup.barrier()
  fence syncscope("workgroup") acquire
  br label %j
j:
  %r = load i32, ptr addrspace(3) %sp
  store i32 %r, ptr addrspace(1) %out
  ret void
}

declare i32 @llvm.agx.thread.position.in.threadgroup.x()
declare void @llvm.agx.threadgroup.barrier()
