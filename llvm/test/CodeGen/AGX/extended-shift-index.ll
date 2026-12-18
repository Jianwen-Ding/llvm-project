; RUN: llc -mtriple=agx -mcpu=agx-g14g < %s | FileCheck %s
; RUN: llc -mtriple=agx -mcpu=agx-g14g -agx-extended-shift-indices=0 < %s | FileCheck %s --check-prefix=OFF

; A byte offset zext(x << c) with nuw (sext(x << c) with nsw), the form -O3
; leaves for an index scaled in 32 bits, is the address's index register x
; scaled by 2^c, without a 64-bit addition.

; CHECK-LABEL: zext_shl:
; CHECK: device_load 0, i32, xyz, {{r[0-9_r]+}}, u0_u1, r{{[0-9]+}}, unsigned, lsl 2
; CHECK: device_store 0, i32, xyz, {{r[0-9_r]+}}, u2_u3, r{{[0-9]+}}, unsigned, lsl 2
; OFF-LABEL: zext_shl:
; OFF: device_load 0, i32, xyz, {{r[0-9_r]+}}, r{{[0-9]+}}_r{{[0-9]+}}, 0
define agx_kernel void @zext_shl(ptr addrspace(1) %in, ptr addrspace(1) %out) {
  %t = call i32 @llvm.agx.thread.position.in.grid.x()
  %s = shl nuw nsw i32 %t, 4
  %o = zext nneg i32 %s to i64
  %pi = getelementptr i8, ptr addrspace(1) %in, i64 %o
  %po = getelementptr i8, ptr addrspace(1) %out, i64 %o
  %v = load <3 x float>, ptr addrspace(1) %pi, align 16
  %r = fmul <3 x float> %v, <float 2.0, float 3.0, float 0.5>
  store <3 x float> %r, ptr addrspace(1) %po, align 16
  ret void
}

; CHECK-LABEL: sext_mul:
; CHECK: device_load 0, i32, x, r{{[0-9]+}}, u0_u1, r{{[0-9]+}}, signed, lsl 1
define agx_kernel void @sext_mul(ptr addrspace(1) %in, ptr addrspace(1) %out, i32 %k) {
  %t = call i32 @llvm.agx.thread.position.in.grid.x()
  %a = add i32 %t, %k
  %s = mul nsw i32 %a, 8
  %o = sext i32 %s to i64
  %pi = getelementptr i8, ptr addrspace(1) %in, i64 %o
  %v = load i32, ptr addrspace(1) %pi, align 4
  store i32 %v, ptr addrspace(1) %out
  ret void
}

; Without nuw the 32-bit shift may wrap: not the index register.
; CHECK-LABEL: zext_shl_wraps:
; CHECK-NOT: unsigned, lsl
; CHECK: stop
define agx_kernel void @zext_shl_wraps(ptr addrspace(1) %in, ptr addrspace(1) %out, i32 %k) {
  %t = call i32 @llvm.agx.thread.position.in.grid.x()
  %a = add i32 %t, %k
  %s = shl i32 %a, 4
  %o = zext i32 %s to i64
  %pi = getelementptr i8, ptr addrspace(1) %in, i64 %o
  %v = load i32, ptr addrspace(1) %pi, align 4
  store i32 %v, ptr addrspace(1) %out
  ret void
}

declare i32 @llvm.agx.thread.position.in.grid.x()
