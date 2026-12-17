; RUN: llc -mtriple=agx -mcpu=agx-g14g < %s | FileCheck %s

; A small 64-bit left shift of a zero-extended i16 (an element index scaled to
; a byte offset): the iadd patterns for shifted extends take only i32 sources,
; so this one is split like any other 64-bit shift (it was not selectable).

; CHECK-LABEL: shl_zext16:
; CHECK: bfeil r1l, 0, u2l, 4, mask 0xF
; CHECK: extr r3, r1, r2, 31
; CHECK: bfi r2, 0, r1, 1
; CHECK: device_store 0, i32, xy, r2_r3
define void @shl_zext16(ptr addrspace(1) %out, i32 %x) {
  %o = or disjoint i32 %x, 1
  %a = and i32 %o, 241
  %t = trunc nsw i32 %a to i16
  %s = lshr i16 %t, 4
  %z = zext nneg i16 %s to i64
  %r = shl i64 %z, 1
  store i64 %r, ptr addrspace(1) %out
  ret void
}

; CHECK-LABEL: shl_sext16:
; CHECK: device_store
define void @shl_sext16(ptr addrspace(1) %out, i16 %x) {
  %z = sext i16 %x to i64
  %r = shl i64 %z, 3
  store i64 %r, ptr addrspace(1) %out
  ret void
}
