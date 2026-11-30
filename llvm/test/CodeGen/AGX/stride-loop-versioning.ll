; RUN: opt -mtriple=agx -mcpu=agx-g14c -passes=agx-stride-loop-versioning -S < %s | FileCheck %s
; RUN: opt -mtriple=agx -mcpu=agx-g14c -passes=agx-stride-loop-versioning -agx-stride-loop-versioning=0 -S < %s | FileCheck %s --check-prefix=OFF
; RUN: llc -mtriple=agx -mcpu=agx-g14c -O3 -verify-machineinstrs < %s -o /dev/null

; A block-stride loop as a PTX front end gives it: the index steps by the
; threadgroup's size without a no-wrap flag, so scalar evolution cannot count
; it and the unroller leaves each iteration waiting for its own load. It runs
; as two copies: where s > 0 and max(start, n) <= INT_MAX - s, a copy whose
; add is nsw (by smax(s, 1), positive to scalar evolution), marked for the
; unrolling preferences; the loop as it was otherwise.

; CHECK-LABEL: @rowmax(
; CHECK:         [[POS:%.*]] = icmp sgt i32 %s, 0
; CHECK-NEXT:    [[MAX:%.*]] = call i32 @llvm.smax.i32(i32 %start, i32 %n)
; CHECK-NEXT:    [[ROOM:%.*]] = sub i32 2147483647, %s
; CHECK-NEXT:    [[FITS:%.*]] = icmp sle i32 [[MAX]], [[ROOM]]
; CHECK-NEXT:    [[OK:%.*]] = and i1 [[POS]], [[FITS]]
; CHECK-NEXT:    [[UNSAFE:%.*]] = xor i1 [[OK]], true
; CHECK-NEXT:    [[STEP:%.*]] = call i32 @llvm.smax.i32(i32 %s, i32 1)
; CHECK-NEXT:    br i1 [[UNSAFE]], label %{{.*}}cnt.orig, label %loop.cnt.ph
; CHECK:       loop.cnt.orig:
; CHECK:         add i32 %i.cnt.orig, %s
; CHECK:       loop:
; CHECK:         %i.next = add nsw i32 %i, [[STEP]]
; CHECK:         br i1 %c, label %loop, label %{{.*}}, !llvm.loop [[MD:![0-9]+]]
; OFF-LABEL: @rowmax(
; OFF-NOT:     nsw
define agx_kernel void @rowmax(ptr addrspace(1) %x, ptr addrspace(1) %out, i32 %start, i32 %s, i32 %n) {
entry:
  %g = icmp slt i32 %start, %n
  br i1 %g, label %loop, label %exit

loop:
  %i = phi i32 [ %start, %entry ], [ %i.next, %loop ]
  %m = phi float [ -3.0e38, %entry ], [ %m.next, %loop ]
  %p = getelementptr float, ptr addrspace(1) %x, i32 %i
  %v = load float, ptr addrspace(1) %p, align 4
  %gt = fcmp ogt float %v, %m
  %m.next = select i1 %gt, float %v, float %m
  %i.next = add i32 %i, %s
  %c = icmp slt i32 %i.next, %n
  br i1 %c, label %loop, label %exit

exit:
  %r = phi float [ -3.0e38, %entry ], [ %m.next, %loop ]
  store float %r, ptr addrspace(1) %out, align 4
  ret void
}

; A constant stride (a SIMD-group's lanes over a row) is left alone.
; CHECK-LABEL: @lanes(
; CHECK-NOT:     cnt.orig
; CHECK:         ret void
; CHECK:       [[MD]] = distinct !{[[MD]], [[CNT:![0-9]+]]}
; CHECK:       [[CNT]] = !{!"llvm.loop.agx.stride.counted", i32 0}
define agx_kernel void @lanes(ptr addrspace(1) %x, ptr addrspace(1) %out, i32 %start, i32 %n) {
entry:
  %g = icmp slt i32 %start, %n
  br i1 %g, label %loop, label %exit

loop:
  %i = phi i32 [ %start, %entry ], [ %i.next, %loop ]
  %m = phi float [ 0.0, %entry ], [ %m.next, %loop ]
  %p = getelementptr float, ptr addrspace(1) %x, i32 %i
  %v = load float, ptr addrspace(1) %p, align 4
  %m.next = fadd float %m, %v
  %i.next = add i32 %i, 32
  %c = icmp slt i32 %i.next, %n
  br i1 %c, label %loop, label %exit

exit:
  %r = phi float [ 0.0, %entry ], [ %m.next, %loop ]
  store float %r, ptr addrspace(1) %out, align 4
  ret void
}
