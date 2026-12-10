; RUN: llc -mtriple=agx -mcpu=agx-g13g -mattr=+ieee-fp32,+canonical-nan -stop-after=agx-strict-fp < %s | FileCheck %s
; RUN: llc -mtriple=agx -mcpu=agx-g13g -mattr=+ieee-fp32,+canonical-nan -stop-after=agx-strict-fp -agx-ieee-invariant-add-limit=false < %s | FileCheck %s --check-prefix=OFF

; Strict f32 addition in a loop with a loop-invariant operand y: the test
; "|x| < 2^-101 and |y| < 2^-101" becomes |x| < limit with the limit
; (|y| < 2^-101 ? 2^-101 : 0) selected in the preheader, once.

; CHECK-LABEL: @inv(
; CHECK: entry:
; CHECK: [[A:%.*]] = call float @llvm.fabs.f32(float %y)
; CHECK: [[C:%.*]] = fcmp olt float [[A]], f0x0D000000
; CHECK: [[L:%.*]] = select i1 [[C]], float f0x0D000000, float 0.000000e+00
; CHECK-NEXT: br label %loop
; CHECK: loop:
; CHECK: fsub float %x, %y
; CHECK: [[X:%.*]] = call float @llvm.fabs.f32(float %x)
; CHECK-NEXT: fcmp olt float [[X]], [[L]]
; CHECK-NOT: call float @llvm.fabs.f32(float %y)
; CHECK: ret void

; OFF-LABEL: @inv(
; OFF: loop:
; OFF: bitcast float %y to i32
; OFF: icmp ugt i32 {{.*}}, -536870911
define void @inv(ptr addrspace(1) %p, float %y, i32 %n) {
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %i1, %loop ]
  %q = getelementptr float, ptr addrspace(1) %p, i32 %i
  %x = load float, ptr addrspace(1) %q
  %s = fsub float %x, %y
  store float %s, ptr addrspace(1) %q
  %i1 = add i32 %i, 1
  %c = icmp slt i32 %i1, %n
  br i1 %c, label %loop, label %exit
exit:
  ret void
}

; Both operands defined in the loop: one test of both (-agx-ieee-add-small-or).
; CHECK-LABEL: @var(
; CHECK: loop:
; CHECK: fadd float [[A:%.*]], [[B:%.*]]
; CHECK-NEXT: [[BA:%.*]] = bitcast float [[A]] to i32
; CHECK-NEXT: [[BB:%.*]] = bitcast float [[B]] to i32
; CHECK-NEXT: [[OR:%.*]] = or i32 [[BA]], [[BB]]
; CHECK-NEXT: [[SH:%.*]] = shl i32 [[OR]], 1
; CHECK-NEXT: [[K:%.*]] = sub i32 1, [[SH]]
; CHECK-NEXT: icmp ugt i32 [[K]], -536870911
define void @var(ptr addrspace(1) %p, i32 %n) {
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %i1, %loop ]
  %q = getelementptr float, ptr addrspace(1) %p, i32 %i
  %x = load float, ptr addrspace(1) %q
  %q2 = getelementptr float, ptr addrspace(1) %q, i32 1
  %z = load float, ptr addrspace(1) %q2
  %s = fadd float %x, %z
  store float %s, ptr addrspace(1) %q
  %i1 = add i32 %i, 1
  %c = icmp slt i32 %i1, %n
  br i1 %c, label %loop, label %exit
exit:
  ret void
}
