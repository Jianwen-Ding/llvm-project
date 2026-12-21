; A scalar passed by reference whose value is a pointer is packed as its i64;
; its loads are replaced with an inttoptr of that i64. They used to be
; replaced with the i64 itself, a type-mismatch assert.
; RUN: opt -mtriple=air -passes=air-scalar-buffer-packing -S < %s | FileCheck %s

; CHECK-LABEL: define void @kernel(ptr addrspace(1) %out, ptr addrspace(1) %_scalar_buf)
; CHECK: %p_i64 = or i64 %p_shift, %p_lo64
; CHECK-NEXT: %p = inttoptr i64 %p_i64 to ptr addrspace(1)
; CHECK-NEXT: %v = load float, ptr addrspace(1) %p, align 4

define void @kernel(ptr addrspace(1) %out, ptr addrspace(2) %p_ptr) {
entry:
  %p = load ptr addrspace(1), ptr addrspace(2) %p_ptr, align 8
  %v = load float, ptr addrspace(1) %p, align 4
  store float %v, ptr addrspace(1) %out, align 4
  ret void
}
