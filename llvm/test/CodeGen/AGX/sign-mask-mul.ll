; RUN: llc -mtriple=agx -mcpu=agx-g14g < %s | FileCheck %s
; RUN: llc -mtriple=agx -mcpu=agx-g14g -agx-sign-mask-muls=0 < %s | FileCheck %s --check-prefix=OFF

; A 64-bit product with a factor that is 0 or -1 is -(m & x): a signed 64-bit
; multiply-high made of an unsigned one (PTX's mul.hi.s64, -O3's form of an
; i128 product's high half) has two such sign corrections.

; CHECK-LABEL: smulh64:
; CHECK-COUNT-4: imadd
; CHECK-NOT: imadd
; CHECK: stop
; OFF-LABEL: smulh64:
; OFF-COUNT-8: imadd
define agx_kernel void @smulh64(ptr addrspace(1) %p, i64 %a, i64 %b) {
  %sa = ashr i64 %a, 63
  %sb = ashr i64 %b, 63
  %u = call i64 @llvm.umulh.i64(i64 %a, i64 %b)
  %ca = mul i64 %sa, %b
  %cb = mul i64 %sb, %a
  %c = add i64 %ca, %cb
  %h = add i64 %c, %u
  store i64 %h, ptr addrspace(1) %p
  ret void
}

declare i64 @llvm.umulh.i64(i64, i64)
