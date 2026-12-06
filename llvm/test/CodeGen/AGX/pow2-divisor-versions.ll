; RUN: llc -mtriple=agx -mcpu=agx-g14c -stop-after=agx-codegenprepare < %s | FileCheck %s
; RUN: llc -mtriple=agx -mcpu=agx-g14c -stop-after=agx-codegenprepare -agx-pow2-divisor-versions=0 < %s | FileCheck %s --check-prefix=OFF
; RUN: llc -mtriple=agx -mcpu=agx-g14c -verify-machineinstrs < %s -o /dev/null

; A kernel dividing by its launch values is copied behind one test, at its
; entry, that every such value is a positive power of two; in the copy the
; divisions, remainders and multiplies by them are shifts and masks, and the
; front end's guards of the divisors (d == 0) fold.

; CHECK-LABEL: define agx_kernel void @versions(
; CHECK:       pow2.test:
; CHECK:         [[DM1:%.*]] = sub i32 %d, 1
; CHECK-NEXT:    [[DB:%.*]] = and i32 %d, [[DM1]]
; CHECK-NEXT:    [[EM1:%.*]] = sub i32 %ev, 1
; CHECK-NEXT:    [[EB:%.*]] = and i32 %ev, [[EM1]]
; CHECK-NEXT:    [[BITS:%.*]] = or i32 [[DB]], [[EB]]
; CHECK-NEXT:    [[MIN:%.*]] = call i32 @llvm.smin.i32(i32 %d, i32 %ev)
; CHECK:         br i1 {{%.*}}, label %[[POW2:[0-9]+]], label %{{[0-9]+}}
; CHECK:       [[POW2]]:
; CHECK-NEXT:    [[KE:%.*]] = call i32 @llvm.cttz.i32(i32 %ev, i1 true)
; CHECK-NEXT:    [[KD:%.*]] = call i32 @llvm.cttz.i32(i32 %d, i1 true)
; CHECK-NEXT:    %q.pow2 = lshr i32 %x, [[KD]]
; CHECK-NEXT:    [[MASK:%.*]] = sub i32 %d, 1
; CHECK-NEXT:    %r.pow2 = and i32 %x, [[MASK]]
; CHECK-NEXT:    %es.pow2 = sext i32 %ev to i64
; CHECK-NEXT:    [[K64:%.*]] = zext i32 [[KE]] to i64
; CHECK-NEXT:    [[M64:%.*]] = sub i64 %es.pow2, 1
; CHECK-NEXT:    [[SIGN:%.*]] = ashr i64 %y, 63
; CHECK-NEXT:    [[BIAS:%.*]] = and i64 [[SIGN]], [[M64]]
; CHECK-NEXT:    [[BIASED:%.*]] = add i64 %y, [[BIAS]]
; CHECK-NEXT:    %s.pow2 = ashr i64 [[BIASED]], [[K64]]
; CHECK-NEXT:    [[K64B:%.*]] = zext i32 [[KE]] to i64
; CHECK-NEXT:    %m.pow2 = shl i64 %s.pow2, [[K64B]]
; CHECK:         [[NEG:%.*]] = sub i64 0, %es.pow2
; CHECK-NEXT:    [[ROUND:%.*]] = and i64 {{%.*}}, [[NEG]]
; CHECK-NEXT:    %t.pow2 = sub i64 %y, [[ROUND]]
; CHECK-NOT:     select
; CHECK:         store i64 %f.pow2

; OFF-LABEL: define agx_kernel void @versions(
; OFF-NOT:   pow2
define agx_kernel void @versions(ptr addrspace(1) %p, i32 %x, i32 %d, i64 %y, ptr addrspace(4) byref(i32) %e) {
  %q = udiv i32 %x, %d
  %r = urem i32 %x, %d
  %ev = load i32, ptr addrspace(4) %e
  %es = sext i32 %ev to i64
  %z = icmp eq i32 %ev, 0
  %g = select i1 %z, i64 1, i64 %es
  %s = sdiv i64 %y, %g
  %m = mul i64 %s, %g
  %t = srem i64 %y, %g
  %q64 = zext i32 %q to i64
  %r64 = zext i32 %r to i64
  %a = add i64 %q64, %r64
  %b = add i64 %a, %s
  %c = add i64 %b, %m
  %f = add i64 %c, %t
  store i64 %f, ptr addrspace(1) %p
  ret void
}

; A division by a value computed per thread: no copy.
; CHECK-LABEL: define agx_kernel void @per_thread(
; CHECK-NOT:   pow2
; CHECK:       ret void
define agx_kernel void @per_thread(ptr addrspace(1) %p, i32 %x) {
  %tid = call i32 @llvm.agx.thread.position.in.threadgroup.x()
  %q = udiv i32 %x, %tid
  store i32 %q, ptr addrspace(1) %p
  ret void
}

; A 16-bit division (a few float instructions already): no copy.
; CHECK-LABEL: define agx_kernel void @narrow(
; CHECK-NOT:   pow2
; CHECK:       ret void
define agx_kernel void @narrow(ptr addrspace(1) %p, i16 %x, i16 %d) {
  %q = udiv i16 %x, %d
  store i16 %q, ptr addrspace(1) %p
  ret void
}
