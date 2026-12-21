; RUN: opt -passes=air-alias-annotate -S %s | FileCheck %s

; A pointer phi whose back edge leads back to itself, and a select whose
; inputs converge on an already-visited value, still reach their unique buffer
; argument and get the same scopes as straight-line accesses. Genuinely
; ambiguous pointers (two arguments, a loaded pointer) get none.

target triple = "air64-apple-macosx14.0.0"

; CHECK-LABEL: define void @k(
; CHECK: %v0 = load float, ptr addrspace(1) %a, align 4, !alias.scope [[SA:![0-9]+]], !noalias [[NA:![0-9]+]]
; CHECK: store float %v0, ptr addrspace(1) %b, align 4, !alias.scope [[SB:![0-9]+]], !noalias [[NB:![0-9]+]]
; CHECK: %v = load float, ptr addrspace(1) %p, align 4, !alias.scope [[SA]], !noalias [[NA]]
; CHECK: store float %v, ptr addrspace(1) %q, align 4, !alias.scope [[SB]], !noalias [[NB]]
; CHECK: %x = load float, ptr addrspace(1) %m, align 4{{$}}
; CHECK: %y = load float, ptr addrspace(1) %r, align 4{{$}}
; CHECK: %w = load float, ptr addrspace(1) %s, align 4, !alias.scope [[SA]], !noalias [[NA]]
; CHECK: store float %w, ptr addrspace(1) %s2, align 4, !alias.scope [[SB]], !noalias [[NB]]
; CHECK: store float %x, ptr addrspace(1) %l, align 4{{$}}
define void @k(ptr addrspace(1) %a, ptr addrspace(1) %b, ptr addrspace(1) %pp, i32 %n) {
entry:
  %v0 = load float, ptr addrspace(1) %a
  store float %v0, ptr addrspace(1) %b
  br label %loop
loop:
  %p = phi ptr addrspace(1) [ %a, %entry ], [ %p.next, %loop ]
  %q = phi ptr addrspace(1) [ %b, %entry ], [ %q.next, %loop ]
  %m = phi ptr addrspace(1) [ %a, %entry ], [ %m.next, %loop ]
  %r = phi ptr addrspace(1) [ %a, %entry ], [ %r.next, %loop ]
  %i = phi i32 [ 0, %entry ], [ %i.next, %loop ]
  %v = load float, ptr addrspace(1) %p
  store float %v, ptr addrspace(1) %q
  %x = load float, ptr addrspace(1) %m
  %y = load float, ptr addrspace(1) %r
  %p.next = getelementptr float, ptr addrspace(1) %p, i64 1
  %q.next = getelementptr float, ptr addrspace(1) %q, i64 1
  ; Loop-carried pointer that switches to the other argument.
  %m.next = getelementptr float, ptr addrspace(1) %b, i64 1
  ; Loop-carried pointer that switches to a loaded pointer.
  %l = load ptr addrspace(1), ptr addrspace(1) %pp
  %r.next = getelementptr float, ptr addrspace(1) %l, i64 1
  %i.next = add i32 %i, 1
  %c = icmp slt i32 %i.next, %n
  br i1 %c, label %loop, label %exit
exit:
  %s = select i1 %c, ptr addrspace(1) %a, ptr addrspace(1) %a
  %w = load float, ptr addrspace(1) %s
  %g = getelementptr float, ptr addrspace(1) %b, i64 4
  %s2 = select i1 %c, ptr addrspace(1) %g, ptr addrspace(1) %b
  store float %w, ptr addrspace(1) %s2
  store float %x, ptr addrspace(1) %l
  ret void
}
