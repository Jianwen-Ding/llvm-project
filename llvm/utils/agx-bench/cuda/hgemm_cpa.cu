// agx-cost: --uniform 6=256 --uniform 7=256 --uniform 8=256 --wg 128
// f16 GEMM, C (f32, M x N) = A (f16, M x K row-major) * B (f16, K x N column-major), each warp one 16 x 8 tile:
// the warp copies its A tile (16 x 32) and B tile (8 x 32) into shared memory by cp.async (16 bytes), then ldmatrix.x4 (A) and .x2 (B)
// feed mma.sync m16n8k16, two k-steps per staging.
#include "bench.h"
struct __attribute__((aligned(8))) uint2 { unsigned x, y; };
static __device__ __forceinline__ void __syncwarp() { __nvvm_bar_warp_sync(FULL); }
static __device__ __forceinline__ unsigned long long __cvta_generic_to_shared(const void *p) {
  unsigned long long r;
  asm("cvta.to.shared.u64 %0, %1;" : "=l"(r) : "l"(p));
  return r;
}
static __device__ __forceinline__ void cp16(half *dst, const half *src) {
  unsigned d = (unsigned)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(d), "l"(src) : "memory");
}
extern "C" __global__ void hgemm_cpa(float *C, const half *A, const half *B, int M, int N, int K) {
  __shared__ __attribute__((aligned(16))) half sa[4][16 * 40], sb[4][8 * 40];
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int tile = blockIdx.x * 4 + warp, tilesN = N / 8;
  int row0 = (tile / tilesN) * 16, col0 = (tile % tilesN) * 8;
  if (row0 >= M)
    return;
  float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
  half *ta = sa[warp], *tb = sb[warp];
  for (int k0 = 0; k0 < K; k0 += 32) {
    // A: 16 rows x 32 halves = 64 chunks of 8 bytes; B: 8 rows x 32 = 32 chunks
    for (int c = lane; c < 64; c += 32) {
      int r = c >> 2, q = c & 3;
      cp16(ta + r * 40 + 8 * q, A + (long)(row0 + r) * K + k0 + 8 * q);
    }
    {
      int r = lane >> 2, q = lane & 3;
      cp16(tb + r * 40 + 8 * q, B + (long)(col0 + r) * K + k0 + 8 * q);
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncwarp();
    for (int ks = 0; ks < 32; ks += 16) {
      unsigned a0, a1, a2, a3, b0, b1;
      unsigned sa_addr = (unsigned)__cvta_generic_to_shared(ta + (lane & 15) * 40 + ks + 8 * (lane >> 4));
      unsigned sb_addr = (unsigned)__cvta_generic_to_shared(tb + (lane & 7) * 40 + ks + 8 * ((lane >> 3) & 1));
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                   : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(sa_addr));
      asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];" : "=r"(b0), "=r"(b1) : "r"(sb_addr));
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
                   "{%8, %9}, {%0, %1, %2, %3};"
                   : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                   : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
    __syncwarp();
  }
  float *cp = C + (long)(row0 + (lane >> 2)) * N + col0 + 2 * (lane & 3);
  cp[0] = c0;
  cp[1] = c1;
  cp[8L * N] = c2;
  cp[8L * N + 1] = c3;
}
