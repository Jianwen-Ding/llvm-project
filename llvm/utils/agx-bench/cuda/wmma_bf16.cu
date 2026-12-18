// agx-cost: --uniform 6=128 --uniform 7=128 --uniform 8=128 --wg 128
// bf16 GEMM through wmma m16n16k16 (one 16 x 16 tile of C per warp), A row-major, B column-major, C f32 row-major.
#include "bench.h"
extern "C" __global__ void wmma_bf16(float *C, const bf16 *A, const bf16 *B, int M, int N, int K) {
  int warp = threadIdx.x >> 5;
  int tile = blockIdx.x * 4 + warp, tilesN = N / 16;
  int row0 = (tile / tilesN) * 16, col0 = (tile % tilesN) * 16;
  if (row0 >= M)
    return;
  float c0 = 0, c1 = 0, c2 = 0, c3 = 0, c4 = 0, c5 = 0, c6 = 0, c7 = 0;
  for (int k0 = 0; k0 < K; k0 += 16) {
    const bf16 *ap = A + (long)row0 * K + k0, *bp = B + (long)col0 * K + k0;
    unsigned a0, a1, a2, a3, b0, b1, b2, b3;
    asm volatile("wmma.load.a.sync.aligned.row.m16n16k16.global.bf16 {%0, %1, %2, %3}, [%4], %5;"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "l"(ap), "r"(K));
    asm volatile("wmma.load.b.sync.aligned.col.m16n16k16.global.bf16 {%0, %1, %2, %3}, [%4], %5;"
                 : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "l"(bp), "r"(K));
    asm volatile("wmma.mma.sync.aligned.row.col.m16n16k16.f32.bf16.bf16.f32 {%0, %1, %2, %3, %4, %5, %6, %7}, "
                 "{%8, %9, %10, %11}, {%12, %13, %14, %15}, {%0, %1, %2, %3, %4, %5, %6, %7};"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3), "+f"(c4), "+f"(c5), "+f"(c6), "+f"(c7)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(b2), "r"(b3));
  }
  float *cp = C + (long)row0 * N + col0;
  asm volatile("wmma.store.d.sync.aligned.row.m16n16k16.global.f32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8}, %9;"
               :: "l"(cp), "f"(c0), "f"(c1), "f"(c2), "f"(c3), "f"(c4), "f"(c5), "f"(c6), "f"(c7), "r"(N) : "memory");
}
