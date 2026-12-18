; RUN: llc -mtriple=agx -mcpu=agx-g13g -stop-after=agx-strict-fp -agx-ieee-load-group-tiny=0 < %s | FileCheck %s
; RUN: llc -mtriple=agx -mcpu=agx-g13g -stop-after=agx-strict-fp -agx-ieee-load-group-one-key=0 -agx-ieee-taint-spans=false < %s | FileCheck %s --check-prefix=TINY
; RUN: llc -mtriple=agx -mcpu=agx-g13g -stop-after=agx-strict-fp < %s | FileCheck %s --check-prefix=ONEKEY
; RUN: llc -mtriple=agx -mcpu=agx-g13g -stop-after=agx-strict-fp -agx-ieee-load-group-tests=0 < %s | FileCheck %s --check-prefix=OFF
; RUN: llc -mtriple=agx -mcpu=agx-g14c -verify-machineinstrs < %s -o /dev/null

; Two loaded vectors feeding an outer product of keep-denormals fmas (a
; register tile): the eight loaded values are tested for denormals once,
; where they are loaded (a minimum of (bits << 1) - 2), and the fmas' factors
; get comparisons with zero instead of class keys.

; CHECK-LABEL: define agx_kernel void @tile(
; CHECK:         %a = load <4 x float>
; CHECK-NEXT:    %b = load <4 x float>
; CHECK-COUNT-8: = extractelement
; CHECK:         shl i32 {{.*}}, 1
; CHECK:         call i32 @llvm.umin.i32
; CHECK:         [[FLAG:%[0-9]+]] = icmp ult i32 {{.*}}, 16777214
; CHECK:         %c00 = call float @llvm.fma.f32(float %a.i0, float %b.i0
; CHECK:         fcmp oeq float %a.i0, 0.000000e+00
; CHECK:         fcmp oeq float %b.i0, 0.000000e+00
; CHECK:         or i1 [[FLAG]],
; CHECK:         ret void
; With -agx-ieee-load-group-tiny (the default) the group's flag also catches
; nonzero values below 2^-40, the thread's taint keeps it, and the fmas, whose
; results are then multiples of 2^-126 (products of two loaded values, and
; their sums), test the taint, not their results (one run checked after
; it; with -agx-ieee-taint-spans a span branching on the taint before it,
; see keep-denormals-taint-spans.ll).
; TINY-LABEL: define agx_kernel void @tile(
; TINY:         icmp ult i32 [[MIN:%[0-9]+]], 16777214
; TINY:         [[FLAG:%[0-9]+]] = icmp ult i32 [[MIN]], 1459617790
; TINY:         [[TAINT:%[0-9]+]] = or i1 false, [[FLAG]]
; TINY-NOT:     fcmp ule float
; TINY:         br i1 [[TAINT]], {{.*}}, !prof
; The exact path's first fma, whose operands come from before the run, reuses
; the fast path's (-agx-ieee-cse-fmas).
; TINY-NOT:     call float @llvm.fma.f32(float %a.i0, float %b.i0,
; TINY:         call float @llvm.fma.f32(float %a.i0, float %b.i1,
; TINY:         ret void
; With -agx-ieee-load-group-one-key (the default) each key is one subtraction
; of the shifted bits, 1 - (bits << 1) (a zero's 1, a nonzero value's larger
; the smaller it is), and both tests read the keys' unsigned maximum: some
; value denormal (above 0xFF000002) and some nonzero below 2^-40 (above
; 0xA9000002), the taint.
; ONEKEY-LABEL: define agx_kernel void @tile(
; ONEKEY:         [[S:%[0-9]+]] = shl i32 {{.*}}, 1
; ONEKEY-NEXT:    sub i32 1, [[S]]
; ONEKEY:         call i32 @llvm.umax.i32
; ONEKEY:         icmp ugt i32 [[MAX:%[0-9]+]], -16777214
; ONEKEY:         [[FLAG:%[0-9]+]] = icmp ugt i32 [[MAX]], -1459617790
; ONEKEY:         [[TAINT:%[0-9]+]] = or i1 false, [[FLAG]]
; ONEKEY-NOT:     fcmp ule float
; ONEKEY:         br i1 [[TAINT]], {{.*}}, !prof
; ONEKEY:         ret void
; OFF-LABEL: define agx_kernel void @tile(
; OFF-NOT:       icmp ult i32 {{.*}}, 16777214
; OFF:           ret void

define agx_kernel void @tile(ptr addrspace(3) %pa, ptr addrspace(3) %pb, ptr addrspace(1) %out) #0 {
  %a = load <4 x float>, ptr addrspace(3) %pa, align 16
  %a0 = extractelement <4 x float> %a, i64 0
  %a1 = extractelement <4 x float> %a, i64 1
  %a2 = extractelement <4 x float> %a, i64 2
  %a3 = extractelement <4 x float> %a, i64 3
  %b = load <4 x float>, ptr addrspace(3) %pb, align 16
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

; A value used by a single fma: no group (the test would cost what it saves).
; CHECK-LABEL: define agx_kernel void @single(
; CHECK-NOT:     icmp ult i32 {{.*}}, 16777214
; CHECK:         ret void

define agx_kernel void @single(ptr addrspace(3) %pa, ptr addrspace(1) %out, float %y, float %z) #0 {
  %a = load float, ptr addrspace(3) %pa
  %r = call float @llvm.fma.f32(float %a, float %y, float %z), !agx.keep-denormals !0
  store float %r, ptr addrspace(1) %out
  ret void
}

; An accumulator from a kernel argument (any granularity): the result tests
; stay.
; TINY-LABEL: define agx_kernel void @arg_acc(
; TINY:         icmp ult i32 {{.*}}, 1459617790
; TINY:         fcmp ule float
; TINY:         ret void

define agx_kernel void @arg_acc(ptr addrspace(3) %pa, ptr addrspace(3) %pb, ptr addrspace(1) %out, float %z) #0 {
  %a = load <2 x float>, ptr addrspace(3) %pa, align 8
  %a0 = extractelement <2 x float> %a, i64 0
  %a1 = extractelement <2 x float> %a, i64 1
  %b = load <2 x float>, ptr addrspace(3) %pb, align 8
  %b0 = extractelement <2 x float> %b, i64 0
  %b1 = extractelement <2 x float> %b, i64 1
  %c0 = call float @llvm.fma.f32(float %a0, float %b0, float %z), !agx.keep-denormals !0
  %c1 = call float @llvm.fma.f32(float %a0, float %b1, float %c0), !agx.keep-denormals !0
  %c2 = call float @llvm.fma.f32(float %a1, float %b0, float %c1), !agx.keep-denormals !0
  %c3 = call float @llvm.fma.f32(float %a1, float %b1, float %c2), !agx.keep-denormals !0
  %c4 = call float @llvm.fma.f32(float %a0, float %b0, float %c3), !agx.keep-denormals !0
  %c5 = call float @llvm.fma.f32(float %a1, float %b1, float %c4), !agx.keep-denormals !0
  store float %c5, ptr addrspace(1) %out
  ret void
}

; One run over two load groups (a store between them ends the first): the
; run's check is the taint after the second group's flag, not the one before
; it, which the second group's fmas do not see.
; TINY-LABEL: define agx_kernel void @two_groups(
; TINY:         icmp ult i32 {{.*}}, 1459617790
; TINY:         [[F2:%[0-9]+]] = icmp ult i32 {{.*}}, 1459617790
; TINY:         [[T2:%[0-9]+]] = or i1 {{.*}}, [[F2]]
; TINY-NOT:     fcmp ule float
; TINY:         br i1 [[T2]], {{.*}}, !prof
; TINY:         ret void

define agx_kernel void @two_groups(ptr addrspace(3) %pa, ptr addrspace(3) %pb, ptr addrspace(3) %pc, ptr addrspace(3) %pd, ptr addrspace(1) %out, ptr addrspace(1) %side) #0 {
  %a = load <2 x float>, ptr addrspace(3) %pa, align 8
  %a0 = extractelement <2 x float> %a, i64 0
  %a1 = extractelement <2 x float> %a, i64 1
  %b = load <2 x float>, ptr addrspace(3) %pb, align 8
  %b0 = extractelement <2 x float> %b, i64 0
  %b1 = extractelement <2 x float> %b, i64 1
  %c0 = call float @llvm.fma.f32(float %a0, float %b0, float 0.0), !agx.keep-denormals !0
  %c1 = call float @llvm.fma.f32(float %a0, float %b1, float %c0), !agx.keep-denormals !0
  %c2 = call float @llvm.fma.f32(float %a1, float %b0, float %c1), !agx.keep-denormals !0
  %c3 = call float @llvm.fma.f32(float %a1, float %b1, float %c2), !agx.keep-denormals !0
  %c4 = call float @llvm.fma.f32(float %a0, float %b0, float %c3), !agx.keep-denormals !0
  %c5 = call float @llvm.fma.f32(float %a1, float %b1, float %c4), !agx.keep-denormals !0
  store i32 0, ptr addrspace(1) %side
  %c = load <2 x float>, ptr addrspace(3) %pc, align 8
  %e0 = extractelement <2 x float> %c, i64 0
  %e1 = extractelement <2 x float> %c, i64 1
  %d = load <2 x float>, ptr addrspace(3) %pd, align 8
  %d0 = extractelement <2 x float> %d, i64 0
  %d1 = extractelement <2 x float> %d, i64 1
  %g0 = call float @llvm.fma.f32(float %e0, float %d0, float %c5), !agx.keep-denormals !0
  %g1 = call float @llvm.fma.f32(float %e0, float %d1, float %g0), !agx.keep-denormals !0
  %g2 = call float @llvm.fma.f32(float %e1, float %d0, float %g1), !agx.keep-denormals !0
  %g3 = call float @llvm.fma.f32(float %e1, float %d1, float %g2), !agx.keep-denormals !0
  %g4 = call float @llvm.fma.f32(float %e0, float %d0, float %g3), !agx.keep-denormals !0
  %g5 = call float @llvm.fma.f32(float %e1, float %d1, float %g4), !agx.keep-denormals !0
  store float %g5, ptr addrspace(1) %out
  ret void
}

; A loop accumulating products of values loaded in it: the accumulator's phi
; (from 0) keeps the granularity, and the taint is a phi too.
; TINY-LABEL: define agx_kernel void @loop(
; TINY:         phi i1
; TINY:         icmp ult i32 {{.*}}, 1459617790
; TINY-NOT:     fcmp ule float
; TINY:         br i1 {{.*}}, !prof
; TINY:         ret void

define agx_kernel void @loop(ptr addrspace(3) %pa, ptr addrspace(3) %pb, ptr addrspace(1) %out, i32 %n) #0 {
entry:
  br label %body
body:
  %i = phi i32 [ 0, %entry ], [ %i1, %body ]
  %acc0 = phi float [ 0.0, %entry ], [ %c4, %body ]
  %acc1 = phi float [ 0.0, %entry ], [ %c5, %body ]
  %qa = getelementptr <2 x float>, ptr addrspace(3) %pa, i32 %i
  %qb = getelementptr <2 x float>, ptr addrspace(3) %pb, i32 %i
  %a = load <2 x float>, ptr addrspace(3) %qa, align 8
  %a0 = extractelement <2 x float> %a, i64 0
  %a1 = extractelement <2 x float> %a, i64 1
  %b = load <2 x float>, ptr addrspace(3) %qb, align 8
  %b0 = extractelement <2 x float> %b, i64 0
  %b1 = extractelement <2 x float> %b, i64 1
  %c0 = call float @llvm.fma.f32(float %a0, float %b0, float %acc0), !agx.keep-denormals !0
  %c1 = call float @llvm.fma.f32(float %a1, float %b1, float %c0), !agx.keep-denormals !0
  %c2 = call float @llvm.fma.f32(float %a0, float %b1, float %acc1), !agx.keep-denormals !0
  %c3 = call float @llvm.fma.f32(float %a1, float %b0, float %c2), !agx.keep-denormals !0
  %c4 = call float @llvm.fma.f32(float %a0, float %b0, float %c1), !agx.keep-denormals !0
  %c5 = call float @llvm.fma.f32(float %a1, float %b1, float %c3), !agx.keep-denormals !0
  %i1 = add i32 %i, 1
  %done = icmp eq i32 %i1, %n
  br i1 %done, label %exit, label %body
exit:
  %s = fadd float %c4, %c5
  store float %s, ptr addrspace(1) %out
  ret void
}

declare float @llvm.fma.f32(float, float, float)

attributes #0 = { "denormal-fp-math-f32"="preserve-sign,preserve-sign" }

!0 = !{}
