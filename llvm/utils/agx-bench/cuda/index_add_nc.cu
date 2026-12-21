// agx-cost: --uniform 6=64 --uniform 7=256 --wg 256
// Frameworks: index_add as index_add.cu with read-only inputs declared const __restrict__ (ld.global.nc), as
// PyTorch's kernels declare them: their loads may move past the atomics.
#include "bench.h"
extern "C" __global__ void index_add_nc(float *__restrict__ out, const int *__restrict__ idx,
                                        const float *__restrict__ src, int n, int dim) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= dim)
    return;
  for (int i = 0; i < n; ++i)
    atomic_add(&out[(long)idx[i] * dim + j], src[(long)i * dim + j]);
}
