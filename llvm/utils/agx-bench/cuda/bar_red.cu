// agx-cost: --uniform 4=64 --grid 16384 --wg 256
// CTA-wide predicate reductions (__syncthreads_count / _and / _or) of hashed values, as a filter or a
// stopping test does them each round.
#include "bench.h"
extern "C" __global__ void bar_red(unsigned *out, const unsigned *in, int rounds) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned cnt = 0, all = 0, any = 0, v = in[i] + (unsigned)i;
  for (int r = 0; r < rounds; ++r) {
    v = v * 2654435761u + (unsigned)r;
    cnt += __nvvm_bar0_popc((v >> 28) < 9);
    all += __nvvm_bar0_and((v >> 24) != 0);
    any += __nvvm_bar0_or((v >> 24) == 0);
  }
  if (threadIdx.x == 0) {
    out[blockIdx.x * 3] = cnt;
    out[blockIdx.x * 3 + 1] = all;
    out[blockIdx.x * 3 + 2] = any;
  }
}
