// agx-cost: --uniform 6=65536 --grid 16384 --wg 256
// Per-warp integer reductions by redux.sync (.add .min .max, unsigned and signed) of hashed values, one atomic per warp.
#include "bench.h"
extern "C" __global__ void warp_red(unsigned *out, const unsigned *in, unsigned *tot, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned sum = 0, lo = ~0u, hi = 0;
  int smin = 0x7fffffff;
  for (int j = i; j < n; j += blockDim.x * gridDim.x) {
    unsigned v = (in[j] + (unsigned)j) * 2654435761u, s;
    int t;
    asm volatile("redux.sync.add.u32 %0, %1, 0xffffffff;" : "=r"(s) : "r"(v >> 8));
    sum += s;
    asm volatile("redux.sync.min.u32 %0, %1, 0xffffffff;" : "=r"(s) : "r"(v));
    lo = s < lo ? s : lo;
    asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(s) : "r"(v));
    hi = s > hi ? s : hi;
    asm volatile("redux.sync.min.s32 %0, %1, 0xffffffff;" : "=r"(t) : "r"((int)v));
    smin = t < smin ? t : smin;
  }
  if ((threadIdx.x & 31) == 0) {
    atomic_add_i((int *)&tot[(i >> 5) & 63], (int)sum);
    out[(i >> 5) * 3] = lo;
    out[(i >> 5) * 3 + 1] = hi;
    out[(i >> 5) * 3 + 2] = (unsigned)smin;
  }
}
