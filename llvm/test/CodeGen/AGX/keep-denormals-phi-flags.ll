; RUN: llc -mtriple=agx -mcpu=agx-g13g -stop-after=agx-strict-fp < %s | FileCheck %s
; RUN: llc -mtriple=agx -mcpu=agx-g13g -stop-after=agx-strict-fp -agx-ieee-phi-denormal-flags=0 < %s | FileCheck %s --check-prefix=OFF
; RUN: llc -mtriple=agx -mcpu=agx-g14c -verify-machineinstrs < %s -o /dev/null

; A loop's accumulator (an addend only), a phi of 0 and the loop's run's
; result, is denormal only where that run's exact path made it so the
; iteration before (-agx-ieee-phi-denormal-flags): its denormal test in the
; run is an i1 phi of false and the run's join's flag, which is false from
; the hardware value and the exact value's test at the end of the exact
; path. Not the run's condition, which includes the flag: one exact path
; would then make every later iteration take its own.

; CHECK-LABEL: define agx_kernel void @dot(
; CHECK:       loop:
; CHECK-NEXT:    [[FLAG:%denflag]] = phi i1 [ false, %entry ], [ [[JF:%denjoin]], %[[JOIN:[0-9]+]] ]
; CHECK:         %acc = phi float [ 0.000000e+00, %entry ], [ %{{[0-9]+}}, %[[JOIN]] ]
; CHECK:         %s = call float @llvm.fma.f32(float %p, float %b, float %acc)
; CHECK:         or i1 {{.*}}[[FLAG]]
; CHECK:       [[JOIN]]:
; CHECK-NEXT:    [[JF]] = phi i1 [ false, %loop ], [ %{{[0-9]+}}, %{{[0-9]+}} ]
; OFF-LABEL: define agx_kernel void @dot(
; OFF-NOT:     denflag
; OFF:         %s = call float @llvm.fma.f32(float %p, float %b, float %acc)
; OFF:         bitcast float %acc to i32

define agx_kernel void @dot(ptr addrspace(1) %out, ptr addrspace(1) %x, float %y, float %b, i32 %n) #0 {
entry:
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %i1, %loop ]
  %acc = phi float [ 0.0, %entry ], [ %s, %loop ]
  %px = getelementptr float, ptr addrspace(1) %x, i32 %i
  %v = load float, ptr addrspace(1) %px
  %p = fmul float %v, %y, !agx.keep-denormals !0
  %s = call float @llvm.fma.f32(float %p, float %b, float %acc), !agx.keep-denormals !0
  %i1 = add i32 %i, 1
  %c = icmp slt i32 %i1, %n
  br i1 %c, label %loop, label %exit

exit:
  store float %s, ptr addrspace(1) %out
  ret void
}

; An inner loop's accumulator that comes from an outer loop's phi: the outer
; phi gets a flag phi too, of false and the inner run's join's flag.

; CHECK-LABEL: define agx_kernel void @nest(
; CHECK:       outer:
; CHECK-NEXT:    [[OFLAG:%denflag[0-9]*]] = phi i1 [ false, %entry ], [ [[JF:%denjoin]], %next ]
; CHECK:       inner:
; CHECK-NEXT:    [[IFLAG:%denflag[0-9]*]] = phi i1 [ [[OFLAG]], %outer ], [ [[JF]], %{{[0-9]+}} ]
; CHECK:         %s = call float @llvm.fma.f32(float %p, float %b, float %acc)
; CHECK:         or i1 {{.*}}[[IFLAG]]
; CHECK:         [[JF]] = phi i1 [ false, %inner ],

define agx_kernel void @nest(ptr addrspace(1) %out, ptr addrspace(1) %x, float %y, float %b, i32 %n) #0 {
entry:
  br label %outer

outer:
  %j = phi i32 [ 0, %entry ], [ %j1, %next ]
  %a0 = phi float [ 0.0, %entry ], [ %s, %next ]
  br label %inner

inner:
  %i = phi i32 [ 0, %outer ], [ %i1, %inner ]
  %acc = phi float [ %a0, %outer ], [ %s, %inner ]
  %px = getelementptr float, ptr addrspace(1) %x, i32 %i
  %v = load float, ptr addrspace(1) %px
  %p = fmul float %v, %y, !agx.keep-denormals !0
  %s = call float @llvm.fma.f32(float %p, float %b, float %acc), !agx.keep-denormals !0
  %i1 = add i32 %i, 1
  %c = icmp slt i32 %i1, %n
  br i1 %c, label %inner, label %next

next:
  %j1 = add i32 %j, 1
  %cj = icmp slt i32 %j1, %n
  br i1 %cj, label %outer, label %exit

exit:
  store float %s, ptr addrspace(1) %out
  ret void
}

; An accumulator that starts from an argument (which may be denormal): the
; phi's own test, after the phis.

; CHECK-LABEL: define agx_kernel void @from_arg(
; CHECK:       loop:
; CHECK-NOT:     denflag
; CHECK:         %acc = phi float [ %a, %entry ]
; CHECK-NEXT:    bitcast float %acc to i32
; CHECK-NEXT:    shl i32
; CHECK-NEXT:    sub i32 16777214,
; CHECK-NEXT:    icmp ult i32 {{.*}}, 16777213

define agx_kernel void @from_arg(ptr addrspace(1) %out, ptr addrspace(1) %x, float %a, float %y, float %b, i32 %n) #0 {
entry:
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %i1, %loop ]
  %acc = phi float [ %a, %entry ], [ %s, %loop ]
  %px = getelementptr float, ptr addrspace(1) %x, i32 %i
  %v = load float, ptr addrspace(1) %px
  %p = fmul float %v, %y, !agx.keep-denormals !0
  %s = call float @llvm.fma.f32(float %p, float %b, float %acc), !agx.keep-denormals !0
  %i1 = add i32 %i, 1
  %c = icmp slt i32 %i1, %n
  br i1 %c, label %loop, label %exit

exit:
  store float %s, ptr addrspace(1) %out
  ret void
}

; A product's factor keeps its own test (its zero test shares the key).
; CHECK-LABEL: define agx_kernel void @factor(
; CHECK-NOT:     denflag
; CHECK:         %t = fmul float %acc, %y

define agx_kernel void @factor(ptr addrspace(1) %out, ptr addrspace(1) %x, float %y, i32 %n) #0 {
entry:
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %i1, %loop ]
  %acc = phi float [ 1.0, %entry ], [ %s, %loop ]
  %px = getelementptr float, ptr addrspace(1) %x, i32 %i
  %v = load float, ptr addrspace(1) %px
  %t = fmul float %acc, %y, !agx.keep-denormals !0
  %s = fadd float %t, %v, !agx.keep-denormals !0
  %i1 = add i32 %i, 1
  %c = icmp slt i32 %i1, %n
  br i1 %c, label %loop, label %exit

exit:
  store float %s, ptr addrspace(1) %out
  ret void
}

declare float @llvm.fma.f32(float, float, float)

attributes #0 = { "denormal-fp-math-f32"="preserve-sign,preserve-sign" }

!0 = !{}
