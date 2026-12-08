// agx-cost: --uniform 4=1048576 --uniform 6=12345 --wg 256
// Hashing: a 64-bit avalanche (splitmix64 finalizer, 64-bit multiplies) of each key, 4 rounds, bucketed by its top bits.
#include "bench.h"
extern "C" __global__ void hash64(unsigned long long *out, const unsigned long long *keys, long n, unsigned long long seed) {
  long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  unsigned long long z = keys[i] ^ seed;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    z += 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    z ^= z >> 31;
  }
  out[i] = z;
}
