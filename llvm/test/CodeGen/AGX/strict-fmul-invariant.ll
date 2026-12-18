; RUN: llc -mtriple=agx -mcpu=agx-g13g -mattr=+ieee-fp32,+canonical-nan -stop-after=agx-strict-fp < %s | FileCheck %s
; RUN: llc -mtriple=agx -mcpu=agx-g13g -mattr=+ieee-fp32,+canonical-nan -stop-after=agx-strict-fp -agx-ieee-invariant-mul-limit=false < %s | FileCheck %s --check-prefix=OFF

; Strict f32 multiplication in a loop by a loop-invariant factor s: the test
; "|x s| <= 2^-125, x != 0 and s != 0" becomes |x s| <= limit and x != 0, the
; limit (s == 0 ? -1 : 2^-125) selected in the preheader, once.

; CHECK-LABEL: @inv(
; CHECK: entry:
; CHECK: [[B:%.*]] = bitcast float %s to i32
; CHECK-NEXT: [[A:%.*]] = and i32 [[B]], 2147483647
; CHECK-NEXT: [[Z:%.*]] = icmp eq i32 [[A]], 0
; CHECK-NEXT: [[L:%.*]] = select i1 [[Z]], float -1.000000e+00, float f0x01000000
; CHECK-NEXT: br label %loop
; CHECK: loop:
; CHECK: [[M:%.*]] = fmul float %x, %s
; CHECK-NEXT: [[F:%.*]] = call float @llvm.fabs.f32(float [[M]])
; CHECK-NEXT: fcmp ule float [[F]], [[L]]
; CHECK-NOT: bitcast float %s
; CHECK: br i1

; OFF-LABEL: @inv(
; OFF: loop:
; OFF: bitcast float %s to i32
define void @inv(ptr addrspace(1) %p, float %s, i32 %n) {
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %i1, %loop ]
  %q = getelementptr float, ptr addrspace(1) %p, i32 %i
  %x = load float, ptr addrspace(1) %q
  %m = fmul float %x, %s
  store float %m, ptr addrspace(1) %q
  %i1 = add i32 %i, 1
  %c = icmp slt i32 %i1, %n
  br i1 %c, label %loop, label %exit
exit:
  ret void
}
