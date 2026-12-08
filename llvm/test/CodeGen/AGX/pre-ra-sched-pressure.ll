; The register-pressure aware DAG schedulers find a register class for every
; value type of AGX's nodes (i1, untyped register tuples, ...): they
; dereferenced a null class before (AGXTargetLowering::findRepresentativeClass).
; RUN: llc -mtriple=agx -mcpu=agx-g14g -pre-RA-sched=list-ilp %s -o - | FileCheck %s
; RUN: llc -mtriple=agx -mcpu=agx-g14g -pre-RA-sched=list-hybrid %s -o - | FileCheck %s

; CHECK-LABEL: k:
; CHECK: device_store
define agx_kernel void @k(ptr addrspace(1) %p, i64 %a, i64 %b, i32 %x, i32 %y) {
  %c = icmp ult i32 %x, %y
  %d = icmp slt i64 %a, %b
  %e = and i1 %c, %d
  %m = mul i64 %a, %b
  %s = select i1 %e, i64 %m, i64 %a
  %t = add i64 %s, %b
  store i64 %t, ptr addrspace(1) %p, align 8
  %q = getelementptr i8, ptr addrspace(1) %p, i64 16
  %v = load <4 x i32>, ptr addrspace(1) %q, align 16
  %w = add <4 x i32> %v, %v
  store <4 x i32> %w, ptr addrspace(1) %q, align 16
  ret void
}
