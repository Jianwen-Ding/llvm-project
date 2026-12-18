; RUN: llc -mtriple=agx -mcpu=agx-g13g -stop-after=agx-strict-fp < %s | FileCheck %s
; RUN: llc -mtriple=agx -mcpu=agx-g13g -verify-machineinstrs < %s -o /dev/null

; Two keep-denormals products in a loop's one block, checked together (a run):
; the loop header's phis, in the run's own block, must take the run's joins
; over the back edge (where the exact path gives a denormal result, the
; hardware's flushed one is wrong). ZLUDA:
; zluda_metal/tests/ptxconf/extra/loop_denormal_carry.ptx

; CHECK-LABEL: define agx_kernel void @carry(
; CHECK:       loop:
; CHECK-NEXT:    %x = phi float [ %x0, %entry ], [ [[JX:%[0-9]+]], %[[J:[0-9]+]] ]
; CHECK-NEXT:    %z = phi float [ %x0, %entry ], [ [[JZ:%[0-9]+]], %[[J]] ]
; CHECK:         %x1 = fmul float %x, 7.500000e-01
; CHECK:         %z1 = fmul float %z, 6.250000e-01
; CHECK:       [[J]]:
; CHECK-NEXT:    [[JX]] = phi float [ %x1, %loop ],
; CHECK-NEXT:    [[JZ]] = phi float [ %z1, %loop ],

define agx_kernel void @carry(ptr addrspace(1) %out, float %x0, i32 %n) #0 {
entry:
  br label %loop

loop:
  %x = phi float [ %x0, %entry ], [ %x1, %loop ]
  %z = phi float [ %x0, %entry ], [ %z1, %loop ]
  %i = phi i32 [ 0, %entry ], [ %i1, %loop ]
  %x1 = fmul float %x, 0.75, !agx.keep-denormals !0
  %z1 = fmul float %z, 0.625, !agx.keep-denormals !0
  %i1 = add i32 %i, 1
  %c = icmp ult i32 %i1, %n
  br i1 %c, label %loop, label %exit

exit:
  store float %x1, ptr addrspace(1) %out
  %o2 = getelementptr float, ptr addrspace(1) %out, i32 1
  store float %z1, ptr addrspace(1) %o2
  ret void
}

attributes #0 = { "denormal-fp-math-f32"="preserve-sign,preserve-sign" }

!0 = !{}
