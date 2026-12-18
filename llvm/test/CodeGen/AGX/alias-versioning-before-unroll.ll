; RUN: opt -mtriple=agx -mcpu=agx-g14c -O3 -S < %s | FileCheck %s
; RUN: opt -mtriple=agx -mcpu=agx-g14c -O3 -agx-alias-versioning-before-unroll=0 -S < %s | FileCheck %s --check-prefix=OFF

; In opt's pipeline the loop is versioned on its buffers' ranges before the
; unroller (after it, 32 copies of its accesses are too many to check), with
; the test that its 32-bit index i * 1024 + c does not wrap; in the copy that
; runs where the test holds, the extended index is the 64-bit recurrence, so
; the unrolled copies' accesses of y are apart by constants.

; CHECK-LABEL: define agx_kernel void @col_axpy(
; CHECK:       loop.lver.check:
; CHECK:         %bound0 = icmp ult
; CHECK:         %mul.overflow = icmp ugt
; CHECK:         br i1 %lver.safe, label %loop.lver.orig.preheader, label %loop.ph
; CHECK:       loop:
; CHECK-NEXT:    %indvars.iv = phi i64
; CHECK-NOT:     zext i32
; CHECK:         %vx = load float, ptr addrspace(1) %px, align 4, !alias.scope
; CHECK:         %vy = load float, ptr addrspace(1) %py, align 4, !alias.scope
; CHECK:         store float %o, ptr addrspace(1) %py, align 4, !alias.scope

; OFF-LABEL: define agx_kernel void @col_axpy(
; OFF-NOT:   lver
; y[i * 1024 + c] = x[i * 1024 + c] * w[i] + y[i * 1024 + c] down a column of
; runtime length n, the index in 32 bits (MLIR's col_axpy_dyn).
define agx_kernel void @col_axpy(ptr addrspace(1) %x, ptr addrspace(1) %w, ptr addrspace(1) %y, i32 %n) {
entry:
  %c = call i32 @llvm.agx.thread.position.in.grid.x()
  %pos = icmp sgt i32 %n, 0
  br i1 %pos, label %loop, label %done

loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %loop ]
  %row = shl i32 %i, 10
  %idx = add i32 %row, %c
  %idx64 = zext i32 %idx to i64
  %px = getelementptr inbounds float, ptr addrspace(1) %x, i64 %idx64
  %vx = load float, ptr addrspace(1) %px, align 4
  %i64 = zext i32 %i to i64
  %pw = getelementptr inbounds float, ptr addrspace(1) %w, i64 %i64
  %vw = load float, ptr addrspace(1) %pw, align 4
  %py = getelementptr inbounds float, ptr addrspace(1) %y, i64 %idx64
  %vy = load float, ptr addrspace(1) %py, align 4
  %o = call float @llvm.fma.f32(float %vx, float %vw, float %vy)
  store float %o, ptr addrspace(1) %py, align 4
  %i.next = add nuw nsw i32 %i, 1
  %more = icmp slt i32 %i.next, %n
  br i1 %more, label %loop, label %done

done:
  ret void
}
