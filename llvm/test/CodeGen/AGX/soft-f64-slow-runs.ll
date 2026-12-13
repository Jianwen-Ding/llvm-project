; RUN: llc -mtriple=agx -mcpu=agx-g13g -o /dev/null -print-after=agx-soft-f64 -agx-soft-f64-slow-runs < %s 2>&1 | FileCheck %s
; RUN: llc -mtriple=agx -mcpu=agx-g13g -o /dev/null -print-after=agx-soft-f64 < %s 2>&1 | FileCheck %s --check-prefix=OFF
; RUN: llc -mtriple=agx -mcpu=agx-g13g -verify-machineinstrs -agx-soft-f64-slow-runs < %s -o /dev/null

; A run of double adds and multiplies in a block: the short paths one after
; the other and one branch for the whole run, to a block that recomputes it
; as without the option (each operation's short path and its own branch to
; its general code; a negation in it cloned); phis after it for
; the values used later. Without the option, a branch per operation.

; CHECK-LABEL: @cmul(
; CHECK: br i1 {{%.*}}, label %[[SLOW:.*]], label %[[JOIN:.*]], !prof
; CHECK: [[SLOW]]:
; CHECK-COUNT-7: br i1
; CHECK: br label %[[JOIN]]
; CHECK: [[JOIN]]:
; CHECK-NEXT: phi double
; CHECK-NEXT: phi double
; CHECK-NOT: br i1
; CHECK: ret void
; OFF-LABEL: @cmul(
; OFF-COUNT-7: br i1
; OFF: ret void
define agx_kernel void @cmul(ptr addrspace(1) %p, ptr addrspace(1) %q) {
  %ar = load double, ptr addrspace(1) %p
  %pi = getelementptr double, ptr addrspace(1) %p, i64 1
  %ai = load double, ptr addrspace(1) %pi
  %br = load double, ptr addrspace(1) %q
  %qi = getelementptr double, ptr addrspace(1) %q, i64 1
  %bi = load double, ptr addrspace(1) %qi
  %m1 = fmul double %ar, %br
  %m2 = fmul double %ai, %bi
  %n2 = fneg double %m2
  %re = fadd double %m1, %n2
  %m3 = fmul double %ar, %bi
  %m4 = fmul double %ai, %br
  %im = fadd double %m3, %m4
  %s = fsub double %re, %im
  store double %s, ptr addrspace(1) %p
  store double %im, ptr addrspace(1) %pi
  ret void
}

; A (volatile: not merged with the other) store ends a run: two runs of two,
; each a branch to two operations with their own branches.
; CHECK-LABEL: @split(
; CHECK-COUNT-6: br i1
; CHECK-NOT: br i1
; CHECK: ret void
define agx_kernel void @split(ptr addrspace(1) %p, double %x, double %y) {
  %a = fmul double %x, %y
  %b = fadd double %a, %y
  store volatile double %b, ptr addrspace(1) %p
  %c = fmul double %b, %x
  %d = fadd double %c, %a
  %p1 = getelementptr double, ptr addrspace(1) %p, i64 1
  store double %d, ptr addrspace(1) %p1
  ret void
}

; x + y and x - y in a run: one short path for both (one alignment of the
; smaller significand, its sticky bit's cttz), two without the pairing.
; RUN: llc -mtriple=agx -mcpu=agx-g13g -o /dev/null -print-after=agx-soft-f64 -agx-soft-f64-slow-runs < %s 2>&1 | FileCheck %s --check-prefix=PAIR
; RUN: llc -mtriple=agx -mcpu=agx-g13g -o /dev/null -print-after=agx-soft-f64 -agx-soft-f64-slow-runs -agx-soft-f64-add-sub-pairs=0 < %s 2>&1 | FileCheck %s --check-prefix=NOPAIR
; PAIR-LABEL: @bfly(
; PAIR: @llvm.cttz.i64
; PAIR-NOT: @llvm.cttz.i64
; PAIR: br i1
; NOPAIR-LABEL: @bfly(
; NOPAIR-COUNT-2: @llvm.cttz.i64
; NOPAIR: br i1
define agx_kernel void @bfly(ptr addrspace(1) %p, double %x, double %y) {
  %s = fadd double %y, %x
  %d = fsub double %x, %y
  store double %s, ptr addrspace(1) %p
  %p1 = getelementptr double, ptr addrspace(1) %p, i64 1
  store double %d, ptr addrspace(1) %p1
  ret void
}
