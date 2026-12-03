; RUN: opt -mtriple=agx -mcpu=agx-g14c -passes=agx-stride-loop-versioning -S < %s | FileCheck %s
; RUN: opt -mtriple=agx -mcpu=agx-g14c -passes=agx-stride-loop-versioning -agx-stride-loop-vote-unroll=0 -S < %s | FileCheck %s --check-prefix=OFF
; RUN: opt -mtriple=agx -mcpu=agx-g14c -passes=agx-stride-loop-versioning -agx-stride-loop-vote-unroll-hoist=0 -S < %s | FileCheck %s --check-prefix=NOHOIST
; RUN: llc -mtriple=agx -mcpu=agx-g14c -O3 -verify-machineinstrs < %s -o /dev/null

; A block-stride loop with a SIMD-group shuffle (attn_decode's dot product
; summed over the SIMD group each iteration). Unrolling it with a remainder
; would let lanes of one SIMD group run different copies, changing which
; lanes each shuffle meets, so it is unrolled by 2 behind a ballot instead:
; the copies run while no active lane is within two strides of n (and the
; adds cannot wrap: s > 0, max(start, n) <= INT_MAX - 2 s), then the loop as
; it was continues from there, at an iteration every lane would run.

; CHECK-LABEL: @dotsum(
; CHECK:         [[S2:%.*]] = mul i32 %s, 2
; CHECK-NEXT:    [[POS:%.*]] = icmp sgt i32 %s, 0
; CHECK-NEXT:    [[SMALL:%.*]] = icmp sle i32 %s, 1073741823
; CHECK-NEXT:    [[POS2:%.*]] = and i1 [[POS]], [[SMALL]]
; CHECK-NEXT:    [[MAX:%.*]] = call i32 @llvm.smax.i32(i32 %start, i32 %n)
; CHECK-NEXT:    [[ROOM:%.*]] = sub i32 2147483647, [[S2]]
; CHECK-NEXT:    [[FITS:%.*]] = icmp sle i32 [[MAX]], [[ROOM]]
; CHECK-NEXT:    [[OK:%.*]] = and i1 [[POS2]], [[FITS]]
; CHECK-NEXT:    br label %loop.vu
; CHECK:       loop.vu:
; CHECK-NEXT:    [[I:%.*]] = phi i32 [ %start, %loop.preheader ], [ [[I2NEXT:%.*]], %loop.vu1 ]
; CHECK-NEXT:    [[ACC:%.*]] = phi float [ 0.000000e+00, %loop.preheader ], [ [[ACC2:%.*]], %loop.vu1 ]
; CHECK-NEXT:    [[IN2:%.*]] = add i32 [[I]], [[S2]]
; CHECK-NEXT:    [[ROOMI:%.*]] = icmp slt i32 [[IN2]], %n
; CHECK-NEXT:    [[GO:%.*]] = and i1 [[ROOMI]], [[OK]]
; CHECK-NEXT:    [[NOTGO:%.*]] = xor i1 [[GO]], true
; CHECK-NEXT:    [[B:%.*]] = call i32 @llvm.agx.simd.ballot(i1 [[NOTGO]])
; CHECK-NEXT:    [[ALL:%.*]] = icmp eq i32 [[B]], 0
; CHECK-NEXT:    br i1 [[ALL]], label %loop.vu0, label %loop.vu.exit
; CHECK:       loop.vu0:
; CHECK:         call float @llvm.agx.simd.shuffle.xor.f32(
; CHECK:         [[ACC1:%.*]] = fadd float [[ACC]],
; CHECK:         [[I1:%.*]] = add i32 [[I]], %s
; CHECK:         br label %loop.vu1
; CHECK:       loop.vu1:
; CHECK:         getelementptr float, ptr addrspace(1) %x, i32 [[I1]]
; CHECK:         call float @llvm.agx.simd.shuffle.xor.f32(
; CHECK:         [[ACC2]] = fadd float [[ACC1]],
; CHECK:         [[I2NEXT]] = add i32 [[I1]], %s
; CHECK:         br label %loop.vu, !llvm.loop [[UMD:![0-9]+]]
; CHECK:       loop.vu.exit:
; CHECK-NEXT:    br label %loop
; CHECK:       loop:
; CHECK-NEXT:    %i = phi i32 [ %i.next, %loop ], [ [[I]], %loop.vu.exit ]
; CHECK-NEXT:    %acc = phi float [ %acc.next, %loop ], [ [[ACC]], %loop.vu.exit ]
; CHECK:         br i1 %c, label %loop, label %exit.loopexit, !llvm.loop [[LMD:![0-9]+]]
; OFF-LABEL: @dotsum(
; OFF-NOT:     ballot
define agx_kernel void @dotsum(ptr addrspace(1) %x, ptr addrspace(1) %out, i32 %start, i32 %s, i32 %n) {
entry:
  %g = icmp slt i32 %start, %n
  br i1 %g, label %loop, label %exit

loop:
  %i = phi i32 [ %start, %entry ], [ %i.next, %loop ]
  %acc = phi float [ 0.0, %entry ], [ %acc.next, %loop ]
  %p = getelementptr float, ptr addrspace(1) %x, i32 %i
  %v = load float, ptr addrspace(1) %p, align 4
  %o = call float @llvm.agx.simd.shuffle.xor.f32(float %v, i32 1)
  %d = fadd float %v, %o
  %acc.next = fadd float %acc, %d
  %i.next = add i32 %i, %s
  %c = icmp slt i32 %i.next, %n
  br i1 %c, label %loop, label %exit

exit:
  %r = phi float [ 0.0, %entry ], [ %acc.next, %loop ]
  store float %r, ptr addrspace(1) %out, align 4
  ret void
}

; Two blocks (a branch in the body) and no store: the second copy's load and
; shuffle, which need only the first copy's index, move to the end of the
; first copy's first block (every lane of the unrolled loop runs it), ahead
; of the first copy's branch.
; CHECK-LABEL: @twoblocks(
; CHECK:       loop.vu0:
; CHECK:         [[O0:%.*]] = call float @llvm.agx.simd.shuffle.xor.f32(
; CHECK:         [[I1:%.*]] = add i32 %i.vu, %s
; CHECK:         [[P1:%.*]] = getelementptr float, ptr addrspace(1) %x, i32 [[I1]]
; CHECK-NEXT:    [[V1:%.*]] = load float, ptr addrspace(1) [[P1]]
; CHECK-NEXT:    call float @llvm.agx.simd.shuffle.xor.f32(float [[V1]], i32 1)
; CHECK:         br i1 %neg.vu0, label %flip.vu0, label %latch.vu0
; CHECK:       loop.vu1:
; CHECK-NEXT:    br i1 %neg.vu1, label %flip.vu1, label %latch.vu1
; NOHOIST-LABEL: @twoblocks(
; NOHOIST-NOT:   ballot
; NOHOIST:       ret void
define agx_kernel void @twoblocks(ptr addrspace(1) %x, ptr addrspace(1) %out, i32 %start, i32 %s, i32 %n) {
entry:
  %g = icmp slt i32 %start, %n
  br i1 %g, label %loop, label %exit

loop:
  %i = phi i32 [ %start, %entry ], [ %i.next, %latch ]
  %acc = phi float [ 0.0, %entry ], [ %acc.next, %latch ]
  %p = getelementptr float, ptr addrspace(1) %x, i32 %i
  %v = load float, ptr addrspace(1) %p, align 4
  %o = call float @llvm.agx.simd.shuffle.xor.f32(float %v, i32 1)
  %neg = fcmp olt float %o, 0.0
  br i1 %neg, label %flip, label %latch

flip:
  %f = fneg float %o
  br label %latch

latch:
  %e = phi float [ %o, %loop ], [ %f, %flip ]
  %acc.next = fadd float %acc, %e
  %i.next = add i32 %i, %s
  %c = icmp slt i32 %i.next, %n
  br i1 %c, label %loop, label %exit

exit:
  %r = phi float [ 0.0, %entry ], [ %acc.next, %latch ]
  store float %r, ptr addrspace(1) %out, align 4
  ret void
}

; Two blocks and a store: its copies could only run one after the other
; (slower than the loop), so it is left alone.
; CHECK-LABEL: @twoblocks_store(
; CHECK-NOT:     ballot
; CHECK:         ret void
define agx_kernel void @twoblocks_store(ptr addrspace(1) %x, ptr addrspace(1) %out, i32 %start, i32 %s, i32 %n) {
entry:
  %g = icmp slt i32 %start, %n
  br i1 %g, label %loop, label %exit

loop:
  %i = phi i32 [ %start, %entry ], [ %i.next, %latch ]
  %p = getelementptr float, ptr addrspace(1) %x, i32 %i
  %v = load float, ptr addrspace(1) %p, align 4
  %o = call float @llvm.agx.simd.shuffle.xor.f32(float %v, i32 1)
  %neg = fcmp olt float %o, 0.0
  br i1 %neg, label %flip, label %latch

flip:
  %q = getelementptr float, ptr addrspace(1) %out, i32 %i
  store float %o, ptr addrspace(1) %q, align 4
  br label %latch

latch:
  %i.next = add i32 %i, %s
  %c = icmp slt i32 %i.next, %n
  br i1 %c, label %loop, label %exit

exit:
  ret void
}

declare float @llvm.agx.simd.shuffle.xor.f32(float, i32)

; CHECK:       [[UMD]] = distinct !{[[UMD]], [[VU:![0-9]+]]}
; CHECK-NEXT:  [[VU]] = !{!"llvm.loop.agx.vote.unrolled"}
; CHECK-NEXT:  [[LMD]] = distinct !{[[LMD]], [[LVU:![0-9]+]]}
; CHECK-NEXT:  [[LVU]] = !{!"llvm.loop.agx.vote.unrolled", i32 0}
