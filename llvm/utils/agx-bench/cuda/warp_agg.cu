// agx-cost: --uniform 6=65536 --grid 16384 --wg 256
// Warp-aggregated histogram: each thread hashes values into 64 bins; lanes with the same bin find each other by
// match.any.sync, the lowest of them adds the group's count with one atomic; a per-warp total by redux.sync.add.
#include "bench.h"
extern "C" __global__ void warp_agg(unsigned *hist, const unsigned *in, unsigned *tot, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned lane = threadIdx.x & 31;
  unsigned sum = 0;
  for (int j = i; j < n; j += blockDim.x * gridDim.x) {
    unsigned v = in[j], bin = ((v + (unsigned)j) * 2654435761u) >> 26;
    unsigned peers;
    asm volatile("match.any.sync.b32 %0, %1, 0xffffffff;" : "=r"(peers) : "r"(bin));
    if ((__builtin_ctz(peers)) == (int)lane)
      atomic_add_i((int *)&hist[bin], __builtin_popcount(peers));
    unsigned s;
    asm volatile("redux.sync.add.u32 %0, %1, 0xffffffff;" : "=r"(s) : "r"((v + (unsigned)j) & 255u));
    sum += s;
  }
  if (lane == 0)
    atomic_add_i((int *)&tot[(i >> 5) & 63], (int)sum);
}
