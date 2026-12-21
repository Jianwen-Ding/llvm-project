// agx-cost: --uniform 6=256 --uniform 7=256 --uniform 8=256 --wg 128
// Dense: half-precision GEMM on the tensor-core instruction, C (f32, M x N row-major) = A (f16, M x K row-major) *
// B (f16, K x N, stored column-major: column n's K values contiguous). Each warp computes one 16 x 8 tile of C with
// mma.sync.m16n8k16, its fragments loaded straight from global memory in PTX's documented fragment layout (lane
// g = lane / 4, t = lane % 4: A rows g and g + 8, k = 2t, 2t + 1 and 2t + 8, 2t + 9; B column g, the same k; C rows
// g and g + 8, columns 2t and 2t + 1).
#include "bench.h"
static __device__ __forceinline__ uint ld2(const half *p) { return *(const uint *)p; }
extern "C" __global__ void hgemm_mma(float *C, const half *A, const half *B, int M, int N, int K) {
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int g = lane >> 2, t = lane & 3;
  int tile = blockIdx.x * 4 + warp, tilesN = N / 8;
  int row0 = (tile / tilesN) * 16, col0 = (tile % tilesN) * 8;
  if (row0 >= M)
    return;
  const half *a0p = A + (long)(row0 + g) * K + 2 * t, *a1p = a0p + 8L * K;
  const half *bp = B + (long)(col0 + g) * K + 2 * t;
  float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
  for (int k0 = 0; k0 < K; k0 += 16) {
    uint a0 = ld2(a0p + k0), a1 = ld2(a1p + k0), a2 = ld2(a0p + k0 + 8), a3 = ld2(a1p + k0 + 8);
    uint b0 = ld2(bp + k0), b1 = ld2(bp + k0 + 8);
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
                 "{%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  }
  float *cp = C + (long)(row0 + g) * N + col0 + 2 * t;
  cp[0] = c0;
  cp[1] = c1;
  cp[8L * N] = c2;
  cp[8L * N + 1] = c3;
}
