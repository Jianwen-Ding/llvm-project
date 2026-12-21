; A constant pointer cast to a device one (and back), as the AIR for Metal of a
; PTX kernel taking the generic address of a parameter has: both address device
; memory, so the casts are kept and are no-ops on AGX. Casts to other address
; spaces are still rejected (errors.ll).
; RUN: opt -mtriple=agx -passes=agx-lower-air -S %s | FileCheck %s
; RUN: llc -mtriple=agx -mcpu=agx-g14g %s -o - | FileCheck %s --check-prefix=ASM

; CHECK-LABEL: define agx_kernel void @k(
; CHECK: addrspacecast ptr addrspace(4) %{{.*}} to ptr addrspace(1)
; CHECK: addrspacecast ptr addrspace(1) %{{.*}} to ptr addrspace(4)

; ASM-LABEL: k:
; ASM: device_load
; ASM: device_store

target triple = "air64-apple-macosx14.0.0"

define void @k(ptr addrspace(2) %in, ptr addrspace(1) %out) {
  %d = addrspacecast ptr addrspace(2) %in to ptr addrspace(1)
  %v = load i32, ptr addrspace(1) %d, align 4
  %c = addrspacecast ptr addrspace(1) %out to ptr addrspace(2)
  %w = load i32, ptr addrspace(2) %c, align 4
  %s = add i32 %v, %w
  store i32 %s, ptr addrspace(1) %out, align 4
  ret void
}

!air.kernel = !{!0}
!0 = !{ptr @k, !{}, !{!1, !2}}
!1 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"int", !"air.arg_name", !"in"}
!2 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"int", !"air.arg_name", !"out"}
