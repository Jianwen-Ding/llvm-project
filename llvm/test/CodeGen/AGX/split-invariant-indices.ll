; RUN: llc -mtriple=agx -mcpu=agx-g14c -O3 -verify-machineinstrs < %s | FileCheck %s
; RUN: llc -mtriple=agx -mcpu=agx-g14c -O3 -agx-split-invariant-indices=0 < %s | FileCheck %s --check-prefix=OFF

; agx-bench argmax: logits[(long)blockIdx.x * n + i], i a 32-bit index (here
; a gathered one, which loop strength reduction leaves).
; The address p + ((x + sext i) << 2) took two 64-bit additions per access;
; as (p + (x << 2)) + (sext i << 2), the base made in the preheader, the
; access takes i as its index register.

; CHECK-LABEL: rowsum:
; CHECK:       Loop Header
; CHECK-NOT:   iadd r{{[0-9]+}}_r{{[0-9]+}}
; CHECK:       device_load {{.*}}, i32, x, [[J:r[0-9]+]], u{{[0-9]+}}_u{{[0-9]+}}, r{{[0-9]+}}, unsigned
; CHECK:       device_load {{.*}}, i32, x, r{{[0-9]+}}, r{{[0-9]+}}_r{{[0-9]+}}, [[J]], signed
; CHECK-NOT:   iadd r{{[0-9]+}}_r{{[0-9]+}}
; CHECK:       jmp_exec_any
; OFF-LABEL:   rowsum:
; OFF:         Loop Header
; OFF:         iadd r{{[0-9]+}}_r{{[0-9]+}}, r{{[0-9]+}}_r{{[0-9]+}}, r{{[0-9]+}}.sx

target triple = "agx-apple-macosx"

define agx_kernel void @rowsum(i64 %p, i64 %ix, i64 %out, i32 %n) {
entry:
  %tid = tail call i32 @llvm.agx.thread.position.in.threadgroup.x()
  %bid = tail call i32 @llvm.agx.threadgroup.position.in.grid.x()
  %bd = tail call i32 @llvm.agx.threads.per.threadgroup.x()
  %b64 = zext i32 %bid to i64
  %n64 = sext i32 %n to i64
  %x = mul nsw i64 %n64, %b64
  %go = icmp slt i32 %tid, %n
  br i1 %go, label %loop, label %exit

loop:
  %i = phi i32 [ %tid, %entry ], [ %i.next, %loop ]
  %s = phi i32 [ 0, %entry ], [ %s.next, %loop ]
  %base = inttoptr i64 %p to ptr addrspace(1)
  %ib = inttoptr i64 %ix to ptr addrspace(1)
  %ji = zext i32 %i to i64
  %ja = getelementptr i32, ptr addrspace(1) %ib, i64 %ji
  %j = load i32, ptr addrspace(1) %ja, align 4
  %ie = sext i32 %j to i64
  %idx = add nsw i64 %x, %ie
  %off = shl i64 %idx, 2
  %a = getelementptr i8, ptr addrspace(1) %base, i64 %off
  %v = load i32, ptr addrspace(1) %a, align 4
  %s.next = add i32 %s, %v
  %i.next = add nsw i32 %i, %bd
  %c = icmp slt i32 %i.next, %n
  br i1 %c, label %loop, label %exit

exit:
  %r = phi i32 [ 0, %entry ], [ %s.next, %loop ]
  %o = inttoptr i64 %out to ptr addrspace(1)
  %oi = zext i32 %bid to i64
  %oa = getelementptr i32, ptr addrspace(1) %o, i64 %oi
  store i32 %r, ptr addrspace(1) %oa, align 4
  ret void
}

declare i32 @llvm.agx.thread.position.in.threadgroup.x()
declare i32 @llvm.agx.threadgroup.position.in.grid.x()
declare i32 @llvm.agx.threads.per.threadgroup.x()
