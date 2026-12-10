; RUN: llc -mtriple=agx -mcpu=agx-g13g -stop-after=agx-strict-fp < %s | FileCheck %s
; RUN: llc -mtriple=agx -mcpu=agx-g13g -agx-ieee-group-live-ins-low-pressure=16 -stop-after=agx-strict-fp < %s | FileCheck %s --check-prefix=FLAT
; RUN: llc -mtriple=agx -mcpu=agx-g13g -verify-machineinstrs < %s -o /dev/null

; A run of IEEE operations is closed once it has more than
; -agx-ieee-group-live-ins (16) live-ins, since they all stay live across the
; run's check. In a loop that carries few float values
; (-agx-ieee-group-low-pressure-phis) registers are plentiful, so the run may
; take -agx-ieee-group-live-ins-low-pressure (24): the sum of twenty values
; computed in the block is two runs in straight-line code but one run in such a
; loop.

; CHECK-LABEL: @straight(
; CHECK:         %s0 = fadd float %s, %v0
; CHECK:         %s15 = fadd float %s14, %v15
; CHECK-NOT:     %s16 =
; CHECK:         br i1 {{.*}}, !prof
; CHECK:         %s16 = fadd float

; CHECK-LABEL: @loop(
; CHECK:         %t0 = fadd float %acc, %v0
; CHECK-NOT:     br i1 {{.*}}, !prof
; CHECK:         %t19 = fadd float %t18, %v19

; FLAT-LABEL:    @loop(
; FLAT:          %t14 = fadd float %t13, %v14
; FLAT-NOT:      %t15 =
; FLAT:          br i1 {{.*}}, !prof
; FLAT:          %t15 = fadd float

define agx_kernel void @straight(ptr addrspace(1) %out, float %s, i32 %b0, i32 %b1, i32 %b2, i32 %b3, i32 %b4, i32 %b5, i32 %b6, i32 %b7, i32 %b8, i32 %b9, i32 %b10, i32 %b11, i32 %b12, i32 %b13, i32 %b14, i32 %b15, i32 %b16, i32 %b17, i32 %b18, i32 %b19) {
  %v0 = bitcast i32 %b0 to float
  %v1 = bitcast i32 %b1 to float
  %v2 = bitcast i32 %b2 to float
  %v3 = bitcast i32 %b3 to float
  %v4 = bitcast i32 %b4 to float
  %v5 = bitcast i32 %b5 to float
  %v6 = bitcast i32 %b6 to float
  %v7 = bitcast i32 %b7 to float
  %v8 = bitcast i32 %b8 to float
  %v9 = bitcast i32 %b9 to float
  %v10 = bitcast i32 %b10 to float
  %v11 = bitcast i32 %b11 to float
  %v12 = bitcast i32 %b12 to float
  %v13 = bitcast i32 %b13 to float
  %v14 = bitcast i32 %b14 to float
  %v15 = bitcast i32 %b15 to float
  %v16 = bitcast i32 %b16 to float
  %v17 = bitcast i32 %b17 to float
  %v18 = bitcast i32 %b18 to float
  %v19 = bitcast i32 %b19 to float
  %s0 = fadd float %s, %v0, !agx.keep-denormals !0
  %s1 = fadd float %s0, %v1, !agx.keep-denormals !0
  %s2 = fadd float %s1, %v2, !agx.keep-denormals !0
  %s3 = fadd float %s2, %v3, !agx.keep-denormals !0
  %s4 = fadd float %s3, %v4, !agx.keep-denormals !0
  %s5 = fadd float %s4, %v5, !agx.keep-denormals !0
  %s6 = fadd float %s5, %v6, !agx.keep-denormals !0
  %s7 = fadd float %s6, %v7, !agx.keep-denormals !0
  %s8 = fadd float %s7, %v8, !agx.keep-denormals !0
  %s9 = fadd float %s8, %v9, !agx.keep-denormals !0
  %s10 = fadd float %s9, %v10, !agx.keep-denormals !0
  %s11 = fadd float %s10, %v11, !agx.keep-denormals !0
  %s12 = fadd float %s11, %v12, !agx.keep-denormals !0
  %s13 = fadd float %s12, %v13, !agx.keep-denormals !0
  %s14 = fadd float %s13, %v14, !agx.keep-denormals !0
  %s15 = fadd float %s14, %v15, !agx.keep-denormals !0
  %s16 = fadd float %s15, %v16, !agx.keep-denormals !0
  %s17 = fadd float %s16, %v17, !agx.keep-denormals !0
  %s18 = fadd float %s17, %v18, !agx.keep-denormals !0
  %s19 = fadd float %s18, %v19, !agx.keep-denormals !0
  store float %s19, ptr addrspace(1) %out
  ret void
}

define agx_kernel void @loop(ptr addrspace(1) %out, i32 %n, i32 %b0, i32 %b1, i32 %b2, i32 %b3, i32 %b4, i32 %b5, i32 %b6, i32 %b7, i32 %b8, i32 %b9, i32 %b10, i32 %b11, i32 %b12, i32 %b13, i32 %b14, i32 %b15, i32 %b16, i32 %b17, i32 %b18, i32 %b19) {
entry:
  br label %body

body:
  %i = phi i32 [ 0, %entry ], [ %i.next, %body ]
  %acc = phi float [ 0.0, %entry ], [ %t19, %body ]
  %v0 = bitcast i32 %b0 to float
  %v1 = bitcast i32 %b1 to float
  %v2 = bitcast i32 %b2 to float
  %v3 = bitcast i32 %b3 to float
  %v4 = bitcast i32 %b4 to float
  %v5 = bitcast i32 %b5 to float
  %v6 = bitcast i32 %b6 to float
  %v7 = bitcast i32 %b7 to float
  %v8 = bitcast i32 %b8 to float
  %v9 = bitcast i32 %b9 to float
  %v10 = bitcast i32 %b10 to float
  %v11 = bitcast i32 %b11 to float
  %v12 = bitcast i32 %b12 to float
  %v13 = bitcast i32 %b13 to float
  %v14 = bitcast i32 %b14 to float
  %v15 = bitcast i32 %b15 to float
  %v16 = bitcast i32 %b16 to float
  %v17 = bitcast i32 %b17 to float
  %v18 = bitcast i32 %b18 to float
  %v19 = bitcast i32 %b19 to float
  %t0 = fadd float %acc, %v0, !agx.keep-denormals !0
  %t1 = fadd float %t0, %v1, !agx.keep-denormals !0
  %t2 = fadd float %t1, %v2, !agx.keep-denormals !0
  %t3 = fadd float %t2, %v3, !agx.keep-denormals !0
  %t4 = fadd float %t3, %v4, !agx.keep-denormals !0
  %t5 = fadd float %t4, %v5, !agx.keep-denormals !0
  %t6 = fadd float %t5, %v6, !agx.keep-denormals !0
  %t7 = fadd float %t6, %v7, !agx.keep-denormals !0
  %t8 = fadd float %t7, %v8, !agx.keep-denormals !0
  %t9 = fadd float %t8, %v9, !agx.keep-denormals !0
  %t10 = fadd float %t9, %v10, !agx.keep-denormals !0
  %t11 = fadd float %t10, %v11, !agx.keep-denormals !0
  %t12 = fadd float %t11, %v12, !agx.keep-denormals !0
  %t13 = fadd float %t12, %v13, !agx.keep-denormals !0
  %t14 = fadd float %t13, %v14, !agx.keep-denormals !0
  %t15 = fadd float %t14, %v15, !agx.keep-denormals !0
  %t16 = fadd float %t15, %v16, !agx.keep-denormals !0
  %t17 = fadd float %t16, %v17, !agx.keep-denormals !0
  %t18 = fadd float %t17, %v18, !agx.keep-denormals !0
  %t19 = fadd float %t18, %v19, !agx.keep-denormals !0
  %i.next = add i32 %i, 1
  %done = icmp eq i32 %i.next, %n
  br i1 %done, label %exit, label %body

exit:
  store float %t19, ptr addrspace(1) %out
  ret void
}

!0 = !{}
