; Straight-line strength reduction and n-ary reassociation skip a function
; whose chains of integer arithmetic multiply more than
; -agx-straight-line-sr-max-mul-depth times by variables (64 by default):
; scalar evolution expands x = x * a + b repeated n times into a polynomial of
; degree n, and the passes took 4-6 s on a 512-step chain. Here the chain
; a * a * a * a has three such multiplications: with a limit of 2 nothing is
; strength reduced, with the default (b + 1) * s and (b + 2) * s become adds.
; RUN: llc -mtriple=agx -mcpu=agx-g14c -O3 -stop-after=agx-hoist-guarded-loads < %s | FileCheck %s
; RUN: llc -mtriple=agx -mcpu=agx-g14c -O3 -stop-after=agx-hoist-guarded-loads -agx-straight-line-sr-max-mul-depth=2 < %s | FileCheck %s --check-prefix=SKIP

; CHECK-LABEL: define agx_kernel void @k(
; CHECK: %m0 = mul i32 %b, %s
; CHECK-NEXT: %m1 = add i32 %m0, %s
; CHECK-NEXT: %m2 = add i32 %m1, %s

; SKIP-LABEL: define agx_kernel void @k(
; SKIP: %m0 = mul i32 %b, %s
; SKIP-NEXT: %b1 = add i32 %b, 1
; SKIP-NEXT: %m1 = mul i32 %b1, %s
; SKIP-NEXT: %b2 = add i32 %b, 2
; SKIP-NEXT: %m2 = mul i32 %b2, %s

define agx_kernel void @k(ptr addrspace(1) %out, i32 %b, i32 %s, i32 %a) {
  %m0 = mul i32 %b, %s
  %b1 = add i32 %b, 1
  %m1 = mul i32 %b1, %s
  %b2 = add i32 %b, 2
  %m2 = mul i32 %b2, %s
  %c1 = mul i32 %a, %a
  %c2 = mul i32 %c1, %a
  %c3 = mul i32 %c2, %a
  %p1 = getelementptr i32, ptr addrspace(1) %out, i32 1
  %p2 = getelementptr i32, ptr addrspace(1) %out, i32 2
  %p3 = getelementptr i32, ptr addrspace(1) %out, i32 3
  store i32 %m0, ptr addrspace(1) %out
  store i32 %m1, ptr addrspace(1) %p1
  store i32 %m2, ptr addrspace(1) %p2
  store i32 %c3, ptr addrspace(1) %p3
  ret void
}
