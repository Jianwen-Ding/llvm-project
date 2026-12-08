; RUN: llc -mtriple=agx -mcpu=agx-g14c -stop-after=agx-codegenprepare -agx-launch-divisors < %s | FileCheck %s
; RUN: llc -mtriple=agx -mcpu=agx-g14c -stop-after=agx-codegenprepare -agx-launch-divisors -agx-pow2-cheap-divisions=0 < %s | FileCheck %s --check-prefix=CHEAPOFF
; RUN: llc -mtriple=agx -mcpu=agx-g14c -verify-machineinstrs -agx-launch-divisors < %s -o /dev/null

; ZLUDA packs two i32 parameters in one i64 argument: the words of an integer
; argument (trunc a, trunc (a >> 32)) are launch values too, their copies at
; the test. A 64-bit division's 32-bit fast path (the PTX's own bypass), a
; division the launch's multiplier makes cheap, is a shift in the copy as well.

; CHECK-LABEL: define agx_kernel void @packed(
; CHECK:       pow2.test:
; CHECK:         [[HI:%.*]] = lshr i64 %pk, 32
; CHECK-NEXT:    %h.launch = trunc i64 [[HI]] to i32
; CHECK:         br i1 {{%.*}}, label %[[POW2:[0-9a-z.]+]], label %{{[0-9a-z.]+}}
; CHECK:       [[POW2]]:
; CHECK:         [[K:%.*]] = call i32 @llvm.cttz.i32(i32 %h.launch, i1 true)
; CHECK:       small.pow2:
; CHECK-NOT:     udiv
; CHECK:         %q32.pow2 = lshr i32 %x32.pow2, [[K]]
; CHECK:       wide.pow2:
; CHECK-NOT:     sdiv
; CHECK:         %q64.pow2 = ashr i64

; CHEAPOFF-LABEL: define agx_kernel void @packed(
; CHEAPOFF:       small.pow2:
; CHEAPOFF:         call i32 @llvm.agx.launch.value(
; CHEAPOFF:       wide.pow2:
define agx_kernel void @packed(ptr addrspace(1) %p, i64 %x, i64 %pk) {
entry:
  %sh = lshr i64 %pk, 32
  %h = trunc i64 %sh to i32
  %hs = sext i32 %h to i64
  %o = or i64 %x, %hs
  %fits = icmp ult i64 %o, 4294967296
  br i1 %fits, label %small, label %wide

small:
  %x32 = trunc i64 %x to i32
  %d32 = call i32 @llvm.umax.i32(i32 %h, i32 1)
  %q32 = udiv i32 %x32, %d32
  %q32e = zext i32 %q32 to i64
  br label %join

wide:
  %z = icmp eq i32 %h, 0
  %g = select i1 %z, i64 1, i64 %hs
  %q64 = sdiv i64 %x, %g
  br label %join

join:
  %q = phi i64 [ %q32e, %small ], [ %q64, %wide ]
  store i64 %q, ptr addrspace(1) %p
  ret void
}

declare i32 @llvm.umax.i32(i32, i32)
