; RUN: llc -mtriple=agx -mcpu=agx-g14c -agx-cas-batch-try-first -stop-after=agx-expand-wide-atomics < %s | FileCheck %s
; RUN: llc -mtriple=agx -mcpu=agx-g14c -agx-cas-batch-try-first -verify-machineinstrs < %s -o /dev/null

; With -agx-cas-batch-try-first, a 32-bit operation on a value that is not an
; i32 (an f16x2 addition) casts the first try's loaded word back to the value
; type for the result in the block of the try, before its branch.

; CHECK-LABEL: @add_f16x2(
; CHECK:      [[L:%.*]] = load atomic i32, ptr addrspace(1) %p monotonic
; CHECK:      [[CX:%.*]] = cmpxchg ptr addrspace(1) %p, i32 [[L]]
; CHECK-NEXT: [[OLD:%.*]] = bitcast i32 [[L]] to <2 x half>
; CHECK-NEXT: [[OK:%.*]] = extractvalue { i32, i1 } [[CX]], 1
; CHECK-NEXT: br i1 [[OK]], label %cas.batch.end, label %cas.batch.failed
; CHECK:      cas.batch.end:
; CHECK-NEXT: phi <2 x half> [ [[OLD]], %0 ],
define agx_kernel void @add_f16x2(ptr addrspace(1) %p, <2 x half> %v, ptr addrspace(1) %out) {
  %o = atomicrmw fadd ptr addrspace(1) %p, <2 x half> %v monotonic, align 4
  store <2 x half> %o, ptr addrspace(1) %out
  ret void
}

; an i32 needs no cast
; CHECK-LABEL: @inc(
; CHECK:      [[L:%.*]] = load atomic i32, ptr addrspace(1) %p monotonic
; CHECK:      br i1 %{{.*}}, label %cas.batch.end, label %cas.batch.failed
; CHECK:      cas.batch.end:
; CHECK-NEXT: phi i32 [ [[L]], %0 ],
define agx_kernel void @inc(ptr addrspace(1) %p, i32 %v, ptr addrspace(1) %out) {
  %o = atomicrmw uinc_wrap ptr addrspace(1) %p, i32 %v monotonic, align 4
  store i32 %o, ptr addrspace(1) %out
  ret void
}
