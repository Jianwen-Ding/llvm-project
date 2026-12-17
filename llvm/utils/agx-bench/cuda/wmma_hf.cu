// agx-cost: --uniform 6=128 --uniform 7=128 --uniform 8=128 --wg 128
// f16 GEMM through wmma m16n16k16 with f32 accumulators (one 16 x 16 tile of C per warp), A row-major, B
// column-major, C f32 row-major.
#include "bench.h"
extern "C" __global__ void wmma_hf(float *C, const half *A, const half *B, int M, int N, int K) {
  int warp = threadIdx.x >> 5;
  int tile = blockIdx.x * 4 + warp, tilesN = N / 16;
  int row0 = (tile / tilesN) * 16, col0 = (tile % tilesN) * 16;
  if (row0 >= M)
    return;
  float c0 = 0, c1 = 0, c2 = 0, c3 = 0, c4 = 0, c5 = 0, c6 = 0, c7 = 0;
  for (int k0 = 0; k0 < K; k0 += 16) {
    const half *ap = A + (long)row0 * K + k0, *bp = B + (long)col0 * K + k0;
    unsigned a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7;
    asm volatile("wmma.load.a.sync.aligned.row.m16n16k16.global.f16 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8], %9;"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3), "=r"(a4), "=r"(a5), "=r"(a6), "=r"(a7) : "l"(ap), "r"(K));
    asm volatile("wmma.load.b.sync.aligned.col.m16n16k16.global.f16 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8], %9;"
                 : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3), "=r"(b4), "=r"(b5), "=r"(b6), "=r"(b7) : "l"(bp), "r"(K));
    asm volatile("wmma.mma.sync.aligned.row.col.m16n16k16.f32.f32 {%0, %1, %2, %3, %4, %5, %6, %7}, "
                 "{%8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19, %20, %21, %22, %23}, {%0, %1, %2, %3, %4, %5, %6, %7};"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3), "+f"(c4), "+f"(c5), "+f"(c6), "+f"(c7)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(a4), "r"(a5), "r"(a6), "r"(a7),
                   "r"(b0), "r"(b1), "r"(b2), "r"(b3), "r"(b4), "r"(b5), "r"(b6), "r"(b7));
  }
  float *cp = C + (long)row0 * N + col0;
  asm volatile("wmma.store.d.sync.aligned.row.m16n16k16.global.f32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8}, %9;"
               :: "l"(cp), "f"(c0), "f"(c1), "f"(c2), "f"(c3), "f"(c4), "f"(c5), "f"(c6), "f"(c7), "r"(N) : "memory");
}
