; RUN: llc -mtriple=agx -mcpu=agx-g13g -o /dev/null -print-after=agx-soft-f64 < %s 2>&1 | FileCheck %s
; RUN: llc -mtriple=agx -mcpu=agx-g13g -verify-machineinstrs < %s | FileCheck %s --check-prefix=ASM
; RUN: llc -mtriple=agx -mcpu=agx-g13g -o /dev/null -print-after=agx-soft-f64 -agx-soft-f64-fast-paths=false < %s 2>&1 \
; RUN:   | FileCheck %s --check-prefix=GENERAL

; Double precision arithmetic becomes integer arithmetic on the bits, with
; 128-bit intermediate values; values that are only moved stay double.

; CHECK-LABEL: @arith(
; CHECK-NOT: {{fadd|fmul|fdiv|fpext|fptrunc|fcmp}} double
; CHECK: call i64 @llvm.ctlz.i64
; The product of two normalized significands has 105 or 106 bits: its top
; 64 bits (and a sticky bit) are kept by a fixed shift.
; CHECK: mul i64
; CHECK: lshr i128 {{.*}}, 42
; CHECK: bitcast i64 {{.*}} to double
; ASM-LABEL: arith:
; ASM-NOT: error
define agx_kernel void @arith(ptr addrspace(1) %out, double %a, float %b) {
  %e = fpext float %b to double
  %s = fadd double %a, %e
  %m = fmul double %s, %a
  %d = fdiv double %m, %e
  %t = fptrunc double %d to float
  store float %t, ptr addrspace(1) %out
  %o = getelementptr double, ptr addrspace(1) %out, i32 1
  store double %d, ptr addrspace(1) %o
  ret void
}

; The square root has no loop: an agx_rsqrt estimate refined by a Newton step
; in 32-bit words, two root digits from it (64-bit products, no 128-bit one),
; then corrected with the exact remainder. Rounded to
; nearest, a positive normal operand takes a short path, and the general
; computation (zeros, denormals, negative values, infinities, NaNs) is in a
; conditional block.
; CHECK-LABEL: @root(
; CHECK: call float @llvm.agx.rsqrt.f32
; CHECK-NOT: mul i128
; CHECK: mul i64
; CHECK: br i1 %{{.*}}, label %[[SLOW:[^,]*]], label %[[JOIN:[^,]*]], !prof
; CHECK: [[SLOW]]:
; CHECK: call float @llvm.agx.rsqrt.f32
; CHECK: [[JOIN]]:
; CHECK-NEXT: phi i64
; CHECK: ret void
; GENERAL-LABEL: @root(
; GENERAL-NOT: br
; GENERAL: call float @llvm.agx.rsqrt.f32
; GENERAL: mul i64
; GENERAL-NOT: br
; GENERAL: ret void
define agx_kernel void @root(ptr addrspace(1) %out, double %a) {
  %r = call double @llvm.sqrt.f64(double %a)
  store double %r, ptr addrspace(1) %out
  ret void
}

; A directed rounding mode is applied to the software operation.
; CHECK-LABEL: @toward_zero(
; CHECK-NOT: call {{.*}}constrained
; CHECK-NOT: fadd double
define agx_kernel void @toward_zero(ptr addrspace(1) %out, double %a, double %b) #0 {
  %r = call double @llvm.experimental.constrained.fadd.f64(double %a, double %b, metadata !"round.towardzero", metadata !"fpexcept.ignore") #0
  store double %r, ptr addrspace(1) %out
  ret void
}

; Comparisons are integer comparisons of an order key.
; CHECK-LABEL: @compare(
; CHECK-NOT: fcmp
; CHECK: icmp slt i64
define agx_kernel void @compare(ptr addrspace(1) %out, double %a, double %b) {
  %c = fcmp olt double %a, %b
  %z = zext i1 %c to i32
  store i32 %z, ptr addrspace(1) %out
  ret void
}

declare double @llvm.sqrt.f64(double)
declare double @llvm.experimental.constrained.fadd.f64(double, double, metadata, metadata)

attributes #0 = { strictfp }
