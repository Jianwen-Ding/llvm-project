// agx-cost: --uniform 6=256 --uniform 7=256 --uniform 8=256 --wg 128
// int8 GEMM on mma.sync m16n8k32 .s8.s8.s32: C (s32, M x N) = A (s8, M x K row-major) * B (s8, K x N stored
// column-major). Fragments straight from global memory in PTX's documented layout (g = lane / 4, t = lane % 4:
// A rows g, g + 8, bytes 4t .. 4t + 3 and 16 + 4t ..; B column g, the same k; C rows g, g + 8, columns 2t, 2t + 1).
#include "bench.h"
extern "C" __global__ void i8gemm_mma(int *C, const char *A, const char *B, int M, int N, int K) {
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int g = lane >> 2, t = lane & 3;
  int tile = blockIdx.x * 4 + warp, tilesN = N / 8;
  int row0 = (tile / tilesN) * 16, col0 = (tile % tilesN) * 8;
  if (row0 >= M)
    return;
  const char *a0p = A + (long)(row0 + g) * K + 4 * t, *a1p = a0p + 8L * K;
  const char *bp = B + (long)(col0 + g) * K + 4 * t;
  int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
  for (int k0 = 0; k0 < K; k0 += 32) {
    unsigned a0 = *(const unsigned *)(a0p + k0), a1 = *(const unsigned *)(a1p + k0);
    unsigned a2 = *(const unsigned *)(a0p + k0 + 16), a3 = *(const unsigned *)(a1p + k0 + 16);
    unsigned b0 = *(const unsigned *)(bp + k0), b1 = *(const unsigned *)(bp + k0 + 16);
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
                 "{%8, %9}, {%0, %1, %2, %3};"
                 : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  }
  int *cp = C + (long)(row0 + g) * N + col0 + 2 * t;
  cp[0] = c0;
  cp[1] = c1;
  cp[8L * N] = c2;
  cp[8L * N + 1] = c3;
}
