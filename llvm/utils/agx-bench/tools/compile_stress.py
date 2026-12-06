#!/usr/bin/env python3
"""Compile-time stress input for llc: a kernel of N guarded sections (blocks of
their own), each with IEEE (keep-denormals) float work on loads at a common
thread address, so that the same address and constant arithmetic recurs in
thousands of blocks (the shape of a helper-heavy kernel such as tex-mip).

  compile_stress.py 2000 > big.ll
  llc -mtriple=agx -mcpu=agx-g14g -O3 -filetype=obj -time-passes big.ll -o big.o
"""
import sys
n = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
o = []
o.append('declare i32 @llvm.agx.thread.position.in.grid.x()')
o.append('declare float @llvm.fma.f32(float, float, float)')
o.append('define agx_kernel void @big(ptr addrspace(1) %x, ptr addrspace(1) %y, ptr addrspace(1) %m, float %a, i32 %n) {')
o.append('entry:')
o.append('  %i = call i32 @llvm.agx.thread.position.in.grid.x()')
o.append('  br label %s0')
for k in range(n):
    o.append(f's{k}:')
    o.append(f'  %mi{k} = getelementptr i32, ptr addrspace(1) %m, i32 {k}')
    o.append(f'  %mv{k} = load i32, ptr addrspace(1) %mi{k}')
    o.append(f'  %t{k} = and i32 %mv{k}, %i')
    o.append(f'  %c{k} = icmp ne i32 %t{k}, 0')
    o.append(f'  br i1 %c{k}, label %b{k}, label %s{k+1}')
    o.append(f'b{k}:')
    o.append(f'  %j{k} = add i32 %i, {k % 7}')
    o.append(f'  %px{k} = getelementptr float, ptr addrspace(1) %x, i32 %j{k}')
    o.append(f'  %py{k} = getelementptr float, ptr addrspace(1) %y, i32 %i')
    o.append(f'  %vx{k} = load float, ptr addrspace(1) %px{k}')
    o.append(f'  %vy{k} = load float, ptr addrspace(1) %py{k}')
    o.append(f'  %p{k} = fmul float %vx{k}, %a, !agx.keep-denormals !0')
    o.append(f'  %q{k} = fadd float %p{k}, %vy{k}, !agx.keep-denormals !0')
    o.append(f'  %r{k} = call float @llvm.fma.f32(float %q{k}, float %a, float %vx{k}), !agx.keep-denormals !0')
    o.append(f'  store float %r{k}, ptr addrspace(1) %py{k}')
    o.append(f'  br label %s{k+1}')
o.append(f's{n}:')
o.append('  ret void')
o.append('}')
o.append('!0 = !{}')
print('\n'.join(o))
