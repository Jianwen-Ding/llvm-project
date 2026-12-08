// agx-cost: --uniform 4=1024 --uniform 5=1024 --wg 32,8 --wg-id 3,3
// Linear algebra / layout: 32 x 32 tiled matrix transpose through padded shared memory (32 x 8 threads, 4 rows each).
#include "bench.h"
extern "C" __global__ void transpose_smem(float *out, const float *in, int width, int height) {
  __shared__ float tile[32][33];
  int x = blockIdx.x * 32 + threadIdx.x, y = blockIdx.y * 32 + threadIdx.y;
#pragma unroll
  for (int j = 0; j < 32; j += 8)
    if (x < width && y + j < height)
      tile[threadIdx.y + j][threadIdx.x] = in[(long)(y + j) * width + x];
  sync();
  x = blockIdx.y * 32 + threadIdx.x;
  y = blockIdx.x * 32 + threadIdx.y;
#pragma unroll
  for (int j = 0; j < 32; j += 8)
    if (x < height && y + j < width)
      out[(long)(y + j) * height + x] = tile[threadIdx.x][threadIdx.y + j];
}
