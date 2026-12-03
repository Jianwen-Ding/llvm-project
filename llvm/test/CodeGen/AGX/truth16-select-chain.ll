; RUN: llc -mtriple=agx -mcpu=agx-g14c -O3 -verify-machineinstrs < %s | FileCheck %s
; RUN: llc -mtriple=agx -mcpu=agx-g14c -O3 -agx-select-boolean-logic16=0 < %s | FileCheck %s --check-prefix=OFF

; A chain of i1 selects (the checks of IEEE binary32 operations run together,
; each falling back to the run's condition so far) is promoted to 16 bits,
; where select(c, p, true) became or(not c, p): a compare-select of the 0 / 1
; truth value and an or. The or of a comparison and a 16-bit truth value is
; one compare-select of the half (c ? 1 : p), and the branch on the chain's
; end tests the half, without an and of its low bit: the chain is deeper than
; computeKnownBits looks.

; CHECK-LABEL: k:
; CHECK:         fmul32
; CHECK-NOT:     {{^}}	or
; CHECK:         fcmpsel eq, r{{[0-9]+}}l, u4, 0.0, r{{[0-9]+}}l, 1
; CHECK-NEXT:    fcmpsel gt, [[R:r[0-9]+l]],
; CHECK-NEXT:    if_icmp r0l, nueq, [[R]], 0, 1
; OFF-LABEL: k:
; OFF:           {{^}}	or	r{{[0-9]+}}l
; OFF:           and	r{{[0-9]+}}, r{{[0-9]+}}l, 1
define void @k(ptr addrspace(1) %o, float %x, float %y, float %z, i32 %c) {
entry:
  %p0 = icmp eq i32 %c, 7
  %r = fmul float %x, %y
  %a = call float @llvm.fabs.f32(float %r)
  %tiny = fcmp ule float %a, 0x3820000000000000
  %zx = fcmp oeq float %x, 0.0
  %zy = fcmp oeq float %y, 0.0
  %nz = select i1 %zy, i1 %p0, i1 true
  %nz2 = select i1 %zx, i1 %p0, i1 %nz
  %p1 = select i1 %tiny, i1 %nz2, i1 %p0
  %r2 = fmul float %r, %z
  %a2 = call float @llvm.fabs.f32(float %r2)
  %tiny2 = fcmp ule float %a2, 0x3820000000000000
  %zz = fcmp oeq float %z, 0.0
  %nz3 = select i1 %zz, i1 %p1, i1 true
  %p2 = select i1 %tiny2, i1 %nz3, i1 %p1
  br i1 %p2, label %slow, label %done
slow:
  store float 0.0, ptr addrspace(1) %o
  br label %done
done:
  store float %r2, ptr addrspace(1) %o
  ret void
}
declare float @llvm.fabs.f32(float)
