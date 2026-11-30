#include "kda/kda.h"
#include "common/check.h"
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace kda {
namespace {

__device__ __forceinline__ uint4 ldg_stream128(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, bool pred) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(pred ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

__device__ __forceinline__ void mma_bf16(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_fp8_m16n8k32(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_nvf4_m16n8k64(
    float d[4], const uint32_t a[4], const uint32_t b[2], uint32_t sfa, uint32_t sfb) {
  asm("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "r"(b[0]), "r"(b[1]),
        "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0),
        "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0));
}

__device__ __forceinline__ void cp4(uint32_t dst, const void* src, bool pred) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(dst), "l"(src), "r"(pred ? 4 : 0) : "memory");
}

__device__ __forceinline__ uint2 ldg_stream64(const void* p) {
  uint2 r;
  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p));
  return r;
}
__device__ __forceinline__ uint32_t bperm_kda(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}
__device__ __forceinline__ uint32_t bmul2_kda(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}

// Fast exact FP8 E4M3 x4 -> BF16 x2 (4 instructions, handles normals & subnormals exactly!)
__device__ __forceinline__ void fp8x4_to_bf16x2(uint32_t v, uint32_t& lo, uint32_t& hi) {
  const uint32_t k = 0x7B807B80u;  // bf16 2^120 in both halves
  const uint32_t r0 = bperm_kda(v, 0, 0x4140), r1 = bperm_kda(v, 0, 0x4342);
  lo = bmul2_kda(((r0 << 4) & 0x07F007F0u) | ((r0 << 8) & 0x80008000u), k);
  hi = bmul2_kda(((r1 << 4) & 0x07F007F0u) | ((r1 << 8) & 0x80008000u), k);
}

__device__ __forceinline__ uint32_t e4m3_to_bf16x2_kda(uint32_t s, float mul) {
  const __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)(s & 0xFFu), __NV_E4M3);
  const __nv_bfloat162 r = __float2bfloat162_rn(__half2float(__half(hr)) * mul);
  return *reinterpret_cast<const uint32_t*>(&r);
}

// Fast exact NVFP4 (16 e2m1 nibbles + e4m3 scale) -> 8 bf16x2 words (scaled by 2^-30; restored by scale2 * 2^30)
__device__ __forceinline__ void q4_widen16_kda(uint32_t lo, uint32_t hi, uint32_t f2, uint32_t (&o)[8]) {
  const uint32_t v[2] = {lo, hi};
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint32_t w4 = v[h] >> 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t y = bperm_kda(v[h], w4, (4 + j) << 12 | (4 + j) << 8 | j << 4 | j);
      const uint32_t b = ((y << 12) & 0x80008000u) | ((y << 6) & 0x01C001C0u);
      o[4 * h + j] = bmul2_kda(b, f2);
    }
  }
}

__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x / (1.0f + __expf(-x)); }

// ---- Multi-segment GEMV (1..16 rows) on BF16 tensor cores (BF16, FP8_B128, NVFP4_B16, FP8_ROW) ----
struct GemvSeg {
  const uint8_t* w;
  const float* s;
  float* y;
  int N, ldy, tile0;
  uint32_t fmt;
  float scale2;
  __nv_bfloat16* y_bf16 = nullptr;
};
struct GemvArgs {
  const __nv_bfloat16* x;
  int M, K, nseg, tile_end;
  GemvSeg seg[8];
};

template <int SPLITK, bool R16>
__global__ void __launch_bounds__(32 * SPLITK) k_gemv_multi(GemvArgs a) {
  const int tile = blockIdx.x;
  if (tile >= a.tile_end) return;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  int si = 0;
  for (int i = 0; i < a.nseg; ++i)
    if (tile >= a.seg[i].tile0) si = i;
  const GemvSeg sg = a.seg[si];
  const int n8 = tile - sg.tile0;
  const int nchunks = a.K / 64;
  const int c0 = (nchunks * warp) / SPLITK;
  const int c1 = (nchunks * (warp + 1)) / SPLITK;

  const __nv_bfloat16* x0 = a.x + (size_t)min(g, a.M - 1) * a.K + 16 * t;
  const __nv_bfloat16* x1 = a.x + (size_t)min(g + 8, a.M - 1) * a.K + 16 * t;

  float acc[4] = {0.f, 0.f, 0.f, 0.f};

  if (sg.fmt == kDenseBF16) {
    const uint8_t* base = sg.w + (size_t)n8 * nchunks * 1024 + 16 * lane;
    for (int c = c0; c < c1; ++c) {
      const uint8_t* p = base + (size_t)c * 1024;
      const uint4 w0 = ldg_stream128(p);
      const uint4 w1 = ldg_stream128(p + 512);
      const uint4 xa0 = __ldg(reinterpret_cast<const uint4*>(x0 + 64 * c));
      const uint4 xa1 = __ldg(reinterpret_cast<const uint4*>(x0 + 64 * c + 8));
      uint4 xb0 = make_uint4(0, 0, 0, 0), xb1 = make_uint4(0, 0, 0, 0);
      if constexpr (R16) {
        xb0 = __ldg(reinterpret_cast<const uint4*>(x1 + 64 * c));
        xb1 = __ldg(reinterpret_cast<const uint4*>(x1 + 64 * c + 8));
      }
      mma_bf16(acc, xa0.x, xb0.x, xa0.y, xb0.y, w0.x, w0.y);
      mma_bf16(acc, xa0.z, xb0.z, xa0.w, xb0.w, w0.z, w0.w);
      mma_bf16(acc, xa1.x, xb1.x, xa1.y, xb1.y, w1.x, w1.y);
      mma_bf16(acc, xa1.z, xb1.z, xa1.w, xb1.w, w1.z, w1.w);
    }
  } else if (sg.fmt == kDenseNVFP4) {
    const uint8_t* base = sg.w + (size_t)n8 * nchunks * 288;
    for (int c = c0; c < c1; ++c) {
      const uint8_t* p = base + (size_t)c * 288;
      const uint2 wq = ldg_stream64(p + 8 * lane);
      const uint32_t scb = __ldg(p + 256 + lane);
      uint32_t o[8];
      q4_widen16_kda(wq.x, wq.y, e4m3_to_bf16x2_kda(scb, 0x1p96f), o);
      const uint4 xa0 = __ldg(reinterpret_cast<const uint4*>(x0 + 64 * c));
      const uint4 xa1 = __ldg(reinterpret_cast<const uint4*>(x0 + 64 * c + 8));
      uint4 xb0 = make_uint4(0, 0, 0, 0), xb1 = make_uint4(0, 0, 0, 0);
      if constexpr (R16) {
        xb0 = __ldg(reinterpret_cast<const uint4*>(x1 + 64 * c));
        xb1 = __ldg(reinterpret_cast<const uint4*>(x1 + 64 * c + 8));
      }
      mma_bf16(acc, xa0.x, xb0.x, xa0.y, xb0.y, o[0], o[1]);
      mma_bf16(acc, xa0.z, xb0.z, xa0.w, xb0.w, o[2], o[3]);
      mma_bf16(acc, xa1.x, xb1.x, xa1.y, xb1.y, o[4], o[5]);
      mma_bf16(acc, xa1.z, xb1.z, xa1.w, xb1.w, o[6], o[7]);
    }
  } else if (sg.fmt == kDenseFP8Row) {
    const uint8_t* base = sg.w + (size_t)n8 * nchunks * 512 + 16 * lane;
    for (int c = c0; c < c1; ++c) {
      const uint4 wq = ldg_stream128(base + (size_t)c * 512);
      uint32_t o[8];
      fp8x4_to_bf16x2(wq.x, o[0], o[1]);
      fp8x4_to_bf16x2(wq.y, o[2], o[3]);
      fp8x4_to_bf16x2(wq.z, o[4], o[5]);
      fp8x4_to_bf16x2(wq.w, o[6], o[7]);
      const uint4 xa0 = __ldg(reinterpret_cast<const uint4*>(x0 + 64 * c));
      const uint4 xa1 = __ldg(reinterpret_cast<const uint4*>(x0 + 64 * c + 8));
      uint4 xb0 = make_uint4(0, 0, 0, 0), xb1 = make_uint4(0, 0, 0, 0);
      if constexpr (R16) {
        xb0 = __ldg(reinterpret_cast<const uint4*>(x1 + 64 * c));
        xb1 = __ldg(reinterpret_cast<const uint4*>(x1 + 64 * c + 8));
      }
      mma_bf16(acc, xa0.x, xb0.x, xa0.y, xb0.y, o[0], o[1]);
      mma_bf16(acc, xa0.z, xb0.z, xa0.w, xb0.w, o[2], o[3]);
      mma_bf16(acc, xa1.x, xb1.x, xa1.y, xb1.y, o[4], o[5]);
      mma_bf16(acc, xa1.z, xb1.z, xa1.w, xb1.w, o[6], o[7]);
    }
  } else {
    const uint8_t* base = sg.w + (size_t)n8 * nchunks * 512 + 16 * lane;
    const int sb_n = (n8 * 8) / 128;
    const int kblocks = a.K / 128;
    const float* srow = sg.s + (size_t)sb_n * kblocks;
    for (int c = c0; c < c1; ++c) {
      const uint4 wq = ldg_stream128(base + (size_t)c * 512);
      uint32_t o[8];
      fp8x4_to_bf16x2(wq.x, o[0], o[1]);
      fp8x4_to_bf16x2(wq.y, o[2], o[3]);
      fp8x4_to_bf16x2(wq.z, o[4], o[5]);
      fp8x4_to_bf16x2(wq.w, o[6], o[7]);
      const uint4 xa0 = __ldg(reinterpret_cast<const uint4*>(x0 + 64 * c));
      const uint4 xa1 = __ldg(reinterpret_cast<const uint4*>(x0 + 64 * c + 8));
      uint4 xb0 = make_uint4(0, 0, 0, 0), xb1 = make_uint4(0, 0, 0, 0);
      if constexpr (R16) {
        xb0 = __ldg(reinterpret_cast<const uint4*>(x1 + 64 * c));
        xb1 = __ldg(reinterpret_cast<const uint4*>(x1 + 64 * c + 8));
      }
      float sub[4] = {0.f, 0.f, 0.f, 0.f};
      mma_bf16(sub, xa0.x, xb0.x, xa0.y, xb0.y, o[0], o[1]);
      mma_bf16(sub, xa0.z, xb0.z, xa0.w, xb0.w, o[2], o[3]);
      mma_bf16(sub, xa1.x, xb1.x, xa1.y, xb1.y, o[4], o[5]);
      mma_bf16(sub, xa1.z, xb1.z, xa1.w, xb1.w, o[6], o[7]);
      const float sc = __ldg(srow + (c >> 1));
      acc[0] = fmaf(sc, sub[0], acc[0]);
      acc[1] = fmaf(sc, sub[1], acc[1]);
      acc[2] = fmaf(sc, sub[2], acc[2]);
      acc[3] = fmaf(sc, sub[3], acc[3]);
    }
  }

  __shared__ float red[SPLITK][32][4];
  *reinterpret_cast<float4*>(&red[warp][lane][0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
  __syncthreads();
  if (warp == 0) {
    float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int w = 0; w < SPLITK; ++w) {
      s[0] += red[w][lane][0]; s[1] += red[w][lane][1];
      s[2] += red[w][lane][2]; s[3] += red[w][lane][3];
    }
    const int col = 8 * n8 + 2 * t;
    if (sg.fmt == kDenseNVFP4) {
      const float fac = sg.scale2 * 0x1p30f;
      s[0] *= fac; s[1] *= fac; s[2] *= fac; s[3] *= fac;
    } else if (sg.fmt == kDenseFP8Row) {
      const float sc0 = __ldg(sg.s + col);
      const float sc1 = __ldg(sg.s + col + 1);
      s[0] *= sc0; s[1] *= sc1; s[2] *= sc0; s[3] *= sc1;
    }
    if (g < a.M) {
      sg.y[(size_t)g * sg.ldy + col] = s[0];
      sg.y[(size_t)g * sg.ldy + col + 1] = s[1];
    }
    if constexpr (R16) {
      if (g + 8 < a.M) {
        sg.y[(size_t)(g + 8) * sg.ldy + col] = s[2];
        sg.y[(size_t)(g + 8) * sg.ldy + col + 1] = s[3];
      }
    }
  }
}

// ---- Pipelined cp.async Prefill GEMM (BM=64, BN=128, BK=64, 2x4=8 warps, 3 stages, grouped raster) ----
// FMT: 0 = BF16, 1 = FP8_B128, 2 = NVFP4_B16, 3 = FP8_ROW
template <int FMT>
__global__ void __launch_bounds__(256) k_gemm_prefill_pipe(
    const __nv_bfloat16* __restrict__ X, int M, int K,
    const uint8_t* __restrict__ W, const float* __restrict__ S, int N,
    float* __restrict__ Y, int ldy, int gm, float scale2) {
  constexpr int BM = 64, BN = 128, STAGES = 3;
  constexpr int SA = BM * 128;          // 8192 B (64 rows x 64 bf16, swizzled 16B chunks)
  constexpr int BBLK = (FMT == 0) ? 1024 : (FMT == 2 ? 288 : 512);
  constexpr int SB = 16 * BBLK;         // 16384 (BF16), 8192 (FP8), 4608 (NVFP4)
  constexpr int STG = SA + SB;
  constexpr int NTH = 256;
  constexpr int ACH = (BM * 8) / NTH;   // 2 x 16B per thread
  constexpr int B16_TOT = SB / 16;      // 1024 (BF16), 512 (FP8), 288 (NVFP4)
  constexpr int BCH = (B16_TOT + NTH - 1) / NTH;  // 4, 2, or 2

  extern __shared__ __align__(128) uint8_t smem[];
  int bx = blockIdx.x, by = blockIdx.y;
  if (gm > 0) {
    const int gx = gridDim.x, gy = gridDim.y, id = by * gx + bx, grp = id / (gm * gx), first = grp * gm;
    const int gsz = min(gm, gy - first), in = id - grp * gm * gx;
    by = first + in % gsz;
    bx = in / gsz;
  }
  const int m0 = by * BM, n0 = bx * BN;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int wm = warp & 1;   // 0..1 -> 32 rows (MI=2)
  const int wn = warp >> 1;  // 0..3 -> 32 cols (NI=4)
  const int J = K >> 6;
  const int kblocks = K >> 7;

  const uint8_t* asrc[ACH]; uint32_t adst[ACH]; bool aok[ACH];
#pragma unroll
  for (int j = 0; j < ACH; ++j) {
    const int i = tid + j * NTH, r = i >> 3, c = i & 7, row = m0 + r;
    aok[j] = row < M;
    asrc[j] = reinterpret_cast<const uint8_t*>(X + (size_t)(aok[j] ? row : 0) * K) + 16 * c;
    adst[j] = r * 128 + 16 * (c ^ (r & 1));
  }
  const uint8_t* bsrc[BCH]; uint32_t bdst[BCH]; bool bok[BCH];
#pragma unroll
  for (int j = 0; j < BCH; ++j) {
    const int i = tid + j * NTH;
    if (i < B16_TOT) {
      constexpr int C_PER_TILE = BBLK / 16;  // 64, 32, or 18
      const int nt = i / C_PER_TILE;
      const int off16 = i - nt * C_PER_TILE;
      const int n = n0 + 8 * nt;
      bok[j] = (n < N);
      bsrc[j] = W + ((size_t)(bok[j] ? (n >> 3) : 0) * J) * BBLK + 16 * off16;
      bdst[j] = SA + nt * BBLK + 16 * off16;
    } else {
      bok[j] = false;
      bsrc[j] = W;
      bdst[j] = SA;
    }
  }

  const uint32_t s_base = smem_u32(smem);
  auto load_stage = [&](int kt, int buf) {
    const uint32_t s0 = s_base + buf * STG;
#pragma unroll
    for (int j = 0; j < ACH; ++j) cp16(s0 + adst[j], asrc[j] + (size_t)kt * 128, aok[j]);
#pragma unroll
    for (int j = 0; j < BCH; ++j) {
      if (tid + j * NTH < B16_TOT) cp16(s0 + bdst[j], bsrc[j] + (size_t)kt * BBLK, bok[j]);
    }
  };

  float acc[2][4][4] = {};
  float sub[2][4][4] = {};
  const float* srow = (FMT == 1) ? (S + (size_t)(n0 / 128) * kblocks) : nullptr;

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < J) load_stage(s, s);
    cp_commit();
  }

  for (int kt = 0; kt < J; ++kt) {
    cp_wait<STAGES - 2>();
    __syncthreads();
    const int nk = kt + STAGES - 1;
    if (nk < J) load_stage(nk, nk % STAGES);
    cp_commit();

    const uint8_t* stg = smem + (kt % STAGES) * STG;
    const uint8_t* sa = stg;
    const uint8_t* sb = stg + SA;

    uint4 xa0[2], xa1[2], xb0[2], xb1[2];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      const int r0 = wm * 32 + mi * 16 + g;
      const int r1 = r0 + 8;
      xa0[mi] = *reinterpret_cast<const uint4*>(sa + r0 * 128 + 16 * ((2 * t) ^ (r0 & 1)));
      xa1[mi] = *reinterpret_cast<const uint4*>(sa + r0 * 128 + 16 * ((2 * t + 1) ^ (r0 & 1)));
      xb0[mi] = *reinterpret_cast<const uint4*>(sa + r1 * 128 + 16 * ((2 * t) ^ (r1 & 1)));
      xb1[mi] = *reinterpret_cast<const uint4*>(sa + r1 * 128 + 16 * ((2 * t + 1) ^ (r1 & 1)));
    }

    float (*dst)[4][4] = (FMT == 1) ? sub : acc;

#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int nt = wn * 4 + ni;
      uint32_t o[8];
      if constexpr (FMT == 0) {
        const uint4 w0 = *reinterpret_cast<const uint4*>(sb + nt * 1024 + 16 * lane);
        const uint4 w1 = *reinterpret_cast<const uint4*>(sb + nt * 1024 + 512 + 16 * lane);
        o[0] = w0.x; o[1] = w0.y; o[2] = w0.z; o[3] = w0.w;
        o[4] = w1.x; o[5] = w1.y; o[6] = w1.z; o[7] = w1.w;
      } else if constexpr (FMT == 2) {
        const uint8_t* p = sb + nt * 288;
        const uint2 wq = *reinterpret_cast<const uint2*>(p + 8 * lane);
        const uint32_t scb = p[256 + lane];
        q4_widen16_kda(wq.x, wq.y, e4m3_to_bf16x2_kda(scb, 0x1p96f), o);
      } else {
        const uint4 wq = *reinterpret_cast<const uint4*>(sb + nt * 512 + 16 * lane);
        fp8x4_to_bf16x2(wq.x, o[0], o[1]);
        fp8x4_to_bf16x2(wq.y, o[2], o[3]);
        fp8x4_to_bf16x2(wq.z, o[4], o[5]);
        fp8x4_to_bf16x2(wq.w, o[6], o[7]);
      }
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        mma_bf16(dst[mi][ni], xa0[mi].x, xb0[mi].x, xa0[mi].y, xb0[mi].y, o[0], o[1]);
        mma_bf16(dst[mi][ni], xa0[mi].z, xb0[mi].z, xa0[mi].w, xb0[mi].w, o[2], o[3]);
        mma_bf16(dst[mi][ni], xa1[mi].x, xb1[mi].x, xa1[mi].y, xb1[mi].y, o[4], o[5]);
        mma_bf16(dst[mi][ni], xa1[mi].z, xb1[mi].z, xa1[mi].w, xb1[mi].w, o[6], o[7]);
      }
    }
    if constexpr (FMT == 1) {
      if ((kt & 1) == 1 || kt + 1 == J) {
        const float sc = __ldg(srow + (kt >> 1));
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
          for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              acc[mi][ni][e] = fmaf(sc, sub[mi][ni][e], acc[mi][ni][e]);
              sub[mi][ni][e] = 0.f;
            }
      }
    }
    __syncthreads();
  }

  const float fac = (FMT == 2) ? (scale2 * 0x1p30f) : 1.0f;
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int r0 = m0 + wm * 32 + mi * 16 + g;
    const int r1 = r0 + 8;
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int c0 = n0 + wn * 32 + ni * 8 + 2 * t;
      if (c0 + 1 < N) {
        const float f0 = (FMT == 3) ? __ldg(S + c0) : fac;
        const float f1 = (FMT == 3) ? __ldg(S + c0 + 1) : fac;
        if (r0 < M) {
          Y[(size_t)r0 * ldy + c0]     = acc[mi][ni][0] * f0;
          Y[(size_t)r0 * ldy + c0 + 1] = acc[mi][ni][1] * f1;
        }
        if (r1 < M) {
          Y[(size_t)r1 * ldy + c0]     = acc[mi][ni][2] * f0;
          Y[(size_t)r1 * ldy + c0 + 1] = acc[mi][ni][3] * f1;
        }
      }
    }
  }
}

// Dynamic BF16 -> NVFP4 (e2m1 + ue4m3 per-16 scale) activation quantizer for SM121a prefill GEMMs!
// 1 thread handles 1 group of 16 BF16 elements -> 8 packed nibble bytes (uint2) + 1 ue4m3 scale byte.
__global__ void __launch_bounds__(256) k_quant_bf16_to_nvf4(
    const __nv_bfloat16* __restrict__ X, int M, int K,
    uint8_t* __restrict__ X_nib, uint8_t* __restrict__ X_sf) {
  const int ngrp = K >> 4;
  const size_t gid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t total = (size_t)M * ngrp;
  if (gid >= total) return;
  const uint4 v0 = reinterpret_cast<const uint4*>(X)[gid * 2 + 0];
  const uint4 v1 = reinterpret_cast<const uint4*>(X)[gid * 2 + 1];
  const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
  const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
  float f[16];
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 a = __bfloat1622float2(p0[i]);
    float2 b = __bfloat1622float2(p1[i]);
    f[2 * i] = a.x; f[2 * i + 1] = a.y;
    f[8 + 2 * i] = b.x; f[8 + 2 * i + 1] = b.y;
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y))));
  }
  const float s_raw = fminf(amax * (1.0f / 6.0f), 448.0f);
  const __nv_fp8_storage_t sf_u8 = __nv_cvt_float_to_fp8(s_raw, __NV_SATFINITE, __NV_E4M3);
  const __half_raw hr = __nv_cvt_fp8_to_halfraw(sf_u8, __NV_E4M3);
  const float s_q = __half2float(__half(hr));
  const float inv_s = (s_q > 0.f) ? (1.0f / s_q) : 0.f;
  uint8_t out[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    out[i] = (uint8_t)__nv_cvt_float2_to_fp4x2(
        make_float2(f[2 * i] * inv_s, f[2 * i + 1] * inv_s), __NV_E2M1, cudaRoundNearest);
  }
  reinterpret_cast<uint2*>(X_nib)[gid] = *reinterpret_cast<const uint2*>(out);
  X_sf[gid] = (uint8_t)sf_u8;
}

// Fast NVFP4 -> BF16 dequantizer (1 thread handles 16 elements = uint2 nibbles + 1 byte scale -> 2x uint4 BF16)
__global__ void __launch_bounds__(256) k_dequant_nvf4_to_bf16(
    const uint8_t* __restrict__ X_nib, const uint8_t* __restrict__ X_sf,
    int M, int K, __nv_bfloat16* __restrict__ X) {
  const int ngrp = K >> 4;
  const size_t gid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= (size_t)M * ngrp) return;
  const uint2 wq = reinterpret_cast<const uint2*>(X_nib)[gid];
  const uint32_t scb = X_sf[gid];
  const float sc = __half2float(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)scb, __NV_E4M3)));
  uint32_t o[8];
  q4_widen16_kda(wq.x, wq.y, e4m3_to_bf16x2_kda(scb, 0x1p96f), o);
  const __nv_bfloat162 fac2 = __float2bfloat162_rn(0x1p30f);
  const uint32_t fac_u = *reinterpret_cast<const uint32_t*>(&fac2);
  (void)sc;
#pragma unroll
  for (int i = 0; i < 8; ++i) o[i] = bmul2_kda(o[i], fac_u);
  uint4* dst = reinterpret_cast<uint4*>(X);
  dst[gid * 2 + 0] = make_uint4(o[0], o[1], o[2], o[3]);
  dst[gid * 2 + 1] = make_uint4(o[4], o[5], o[6], o[7]);
}

// Native SM121a NVFP4 x NVFP4 block-scaled Tensor-Core Prefill GEMM (BM=128, BN=128, BK=64, 3 stages = 27.6 KB SMEM).
// Reads NVFP4_B16 weights directly with ZERO dequantization and ZERO shuffles at 4x BF16 MMA throughput!
template <bool OUT_BF16>
__global__ void __launch_bounds__(256) k_gemm_prefill_nvf4(
    const uint8_t* __restrict__ X_nib, const uint8_t* __restrict__ X_sf, int M, int K,
    const uint8_t* __restrict__ W, int N, void* __restrict__ Y_void, int ldy, int gm, float scale2) {
  constexpr int BM = 128, BN = 128, STAGES = 3;
  constexpr int SA_NIB = BM * 32;   // 4096 B (128 rows x 32 B nibbles)
  constexpr int SA_SF  = BM * 4;    //  512 B (128 rows x 4 B ue4m3 scales)
  constexpr int SB     = 16 * 288;  // 4608 B (16 tiles x 288 B NVFP4_B16)
  constexpr int STG    = SA_NIB + SA_SF + SB;  // 9216 B -> 27648 B for 3 stages
  constexpr int NTH    = 256;
  constexpr int B16_TOT = SB / 16;  // 288

  extern __shared__ __align__(128) uint8_t smem[];
  int bx = blockIdx.x, by = blockIdx.y;
  if (gm > 0) {
    const int gx = gridDim.x, gy = gridDim.y, id = by * gx + bx, grp = id / (gm * gx), first = grp * gm;
    const int gsz = min(gm, gy - first), in = id - grp * gm * gx;
    by = first + in % gsz;
    bx = in / gsz;
  }
  const int m0 = by * BM, n0 = bx * BN;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int wm = warp & 1;   // 0..1 -> 64 rows (MI=4)
  const int wn = warp >> 1;  // 0..3 -> 32 cols (NI=4)
  const int J = K >> 6;      // K / 64
  const int K2 = K >> 1;
  const int K16 = K >> 4;

  // A nibble load: 256 threads = 128 rows x 2 chunks of 16 B (1 cp16 per thread!)
  const int ar = tid >> 1, ac = tid & 1;
  const bool a_ok = (m0 + ar) < M;
  const uint8_t* anib_src = X_nib + (size_t)(a_ok ? (m0 + ar) : 0) * K2 + 16 * ac;
  const uint32_t anib_dst = (uint32_t)(ar * 32 + 16 * ac);

  // A scale load: tid < 128 loads 4 B scale for row m0 + tid
  const bool asf_ok = (tid < BM) && ((m0 + tid) < M);
  const uint8_t* asf_src = X_sf + (size_t)(asf_ok ? (m0 + tid) : 0) * K16;
  const uint32_t asf_dst = (uint32_t)(SA_NIB + tid * 4);

  // B NVFP4_B16 load: 288 chunks of 16 B across 256 threads (j=0: all 256, j=1: tid < 32)
  const uint8_t* bsrc[2]; uint32_t bdst[2]; bool bok[2];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int i = tid + j * NTH;
    if (i < B16_TOT) {
      const int nt = i / 18;
      const int off16 = i - nt * 18;
      const int n = n0 + 8 * nt;
      bok[j] = (n < N);
      bsrc[j] = W + ((size_t)(bok[j] ? (n >> 3) : 0) * J) * 288 + 16 * off16;
      bdst[j] = (uint32_t)(SA_NIB + SA_SF + nt * 288 + 16 * off16);
    } else {
      bok[j] = false;
      bsrc[j] = W;
      bdst[j] = SA_NIB + SA_SF;
    }
  }

  const uint32_t s_base = smem_u32(smem);
  auto load_stage = [&](int kt, int buf) {
    const uint32_t s0 = s_base + buf * STG;
    cp16(s0 + anib_dst, anib_src + (size_t)kt * 32, a_ok);
    if (tid < BM) cp4(s0 + asf_dst, asf_src + (size_t)kt * 4, asf_ok);
    cp16(s0 + bdst[0], bsrc[0] + (size_t)kt * 288, bok[0]);
    if (tid + NTH < B16_TOT) cp16(s0 + bdst[1], bsrc[1] + (size_t)kt * 288, bok[1]);
  };

  float acc[4][4][4] = {};

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < J) load_stage(s, s);
    cp_commit();
  }

  for (int kt = 0; kt < J; ++kt) {
    cp_wait<STAGES - 2>();
    __syncthreads();
    const int nk = kt + STAGES - 1;
    if (nk < J) load_stage(nk, nk % STAGES);
    cp_commit();

    const uint8_t* stg = smem + (kt % STAGES) * STG;
    const uint8_t* sa_nib = stg;
    const uint8_t* sa_sf  = stg + SA_NIB;
    const uint8_t* sb     = stg + SA_NIB + SA_SF;

    uint32_t af[4][4];
    uint32_t sfa[4];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      const int r0 = wm * 64 + mi * 16 + g;
      const int r1 = r0 + 8;
      af[mi][0] = *reinterpret_cast<const uint32_t*>(sa_nib + r0 * 32 + t * 4);
      af[mi][1] = *reinterpret_cast<const uint32_t*>(sa_nib + r1 * 32 + t * 4);
      af[mi][2] = *reinterpret_cast<const uint32_t*>(sa_nib + r0 * 32 + 16 + t * 4);
      af[mi][3] = *reinterpret_cast<const uint32_t*>(sa_nib + r1 * 32 + 16 + t * 4);
      sfa[mi]   = *reinterpret_cast<const uint32_t*>(sa_sf + (wm * 64 + mi * 16 + g + 8 * (lane & 1)) * 4);
    }

#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const uint8_t* p = sb + (wn * 4 + ni) * 288;
      uint32_t b[2];
      b[0] = *reinterpret_cast<const uint32_t*>(p + g * 32 + t * 4);
      b[1] = *reinterpret_cast<const uint32_t*>(p + g * 32 + 16 + t * 4);
      const uint32_t sfb = *reinterpret_cast<const uint32_t*>(p + 256 + g * 4);
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        mma_nvf4_m16n8k64(acc[mi][ni], af[mi], b, sfa[mi], sfb);
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    const int r0 = m0 + wm * 64 + mi * 16 + g;
    const int r1 = r0 + 8;
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int c0 = n0 + wn * 32 + ni * 8 + 2 * t;
      if (c0 + 1 < N) {
        if constexpr (OUT_BF16) {
          __nv_bfloat16* Yb = reinterpret_cast<__nv_bfloat16*>(Y_void);
          if (r0 < M) {
            *reinterpret_cast<__nv_bfloat162*>(Yb + (size_t)r0 * ldy + c0) =
                __floats2bfloat162_rn(acc[mi][ni][0] * scale2, acc[mi][ni][1] * scale2);
          }
          if (r1 < M) {
            *reinterpret_cast<__nv_bfloat162*>(Yb + (size_t)r1 * ldy + c0) =
                __floats2bfloat162_rn(acc[mi][ni][2] * scale2, acc[mi][ni][3] * scale2);
          }
        } else {
          float* Yf = reinterpret_cast<float*>(Y_void);
          if (r0 < M) {
            Yf[(size_t)r0 * ldy + c0]     = acc[mi][ni][0] * scale2;
            Yf[(size_t)r0 * ldy + c0 + 1] = acc[mi][ni][1] * scale2;
          }
          if (r1 < M) {
            Yf[(size_t)r1 * ldy + c0]     = acc[mi][ni][2] * scale2;
            Yf[(size_t)r1 * ldy + c0 + 1] = acc[mi][ni][3] * scale2;
          }
        }
      }
    }
  }
}

// Fast 3-stage cp.async pipelined BF16-weight GEMM reading pre-quantized NVFP4 activations (X_nib, X_sf)!
// Grid: (total_c128, (M + 63) / 64), 256 threads (BM=64, BN=128, BK=64).
// Supports up to 4 fused outputs in 1 launch (e.g. KDA fa+ga+b, DSA kv_a+idx_wk+idx_gate+idx_wproj, or moe.gate_w).
struct Bf16Nvf4Out {
  const uint8_t* W;
  float* Y;
  int N, ldy;
};
struct Bf16Nvf4Args {
  const uint8_t* X_nib;
  const uint8_t* X_sf;
  int M, K, n_out, total_c128;
  Bf16Nvf4Out out[4];
  int out_of_c[12], c0_of_c[12];
};

__global__ void __launch_bounds__(256) k_gemm_bf16w_nvf4in_fused(Bf16Nvf4Args a) {
  constexpr int BM = 64, STAGES = 3;
  constexpr int SA_NIB = BM * 32;    // 2048 B
  constexpr int SA_SF  = BM * 4;     //  256 B
  constexpr int SB     = 16 * 1024;  // 16384 B
  constexpr int STG    = SA_NIB + SA_SF + SB;  // 18688 B -> 3 stages = 56064 B
  constexpr int NTH    = 256;

  extern __shared__ __align__(128) uint8_t smem[];
  __nv_bfloat16* sA_bf16 = reinterpret_cast<__nv_bfloat16*>(smem + STAGES * STG);  // 64 * 64 * 2 = 8192 B (total 64256 B)

  const int ci = blockIdx.x;
  const int m0 = blockIdx.y * BM;
  const int oi = a.out_of_c[ci], n0 = a.c0_of_c[ci];
  const Bf16Nvf4Out& out = a.out[oi];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int wm = warp & 1;   // 0..1 -> 32 rows (MI=2)
  const int wn = warp >> 1;  // 0..3 -> 32 cols (NI=4)
  const int J = a.K >> 6;
  const int K2 = a.K >> 1, K16 = a.K >> 4;

  const int ar = tid >> 1, ac = tid & 1;
  const bool a_ok = (tid < 128) && ((m0 + ar) < a.M);
  const uint8_t* anib_src = a.X_nib + (size_t)(a_ok ? (m0 + ar) : 0) * K2 + 16 * ac;
  const bool asf_ok = (tid < BM) && ((m0 + tid) < a.M);
  const uint8_t* asf_src = a.X_sf + (size_t)(asf_ok ? (m0 + tid) : 0) * K16;

  const uint8_t* bsrc[4]; uint32_t bdst[4]; bool bok[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int i = tid + j * NTH;  // 0..1023 chunks of 16B = 16384 B
    const int nt = i >> 6;        // 0..15
    const int off16 = i & 63;     // 0..63
    const int n = n0 + 8 * nt;
    bok[j] = (n < out.N);
    bsrc[j] = out.W + ((size_t)(bok[j] ? (n >> 3) : 0) * J) * 1024 + 16 * off16;
    bdst[j] = (uint32_t)(SA_NIB + SA_SF + nt * 1024 + 16 * off16);
  }

  const uint32_t s_base = smem_u32(smem);
  auto load_stage = [&](int kt, int buf) {
    const uint32_t s0 = s_base + buf * STG;
    if (tid < 128) cp16(s0 + ar * 32 + 16 * ac, anib_src + (size_t)kt * 32, a_ok);
    if (tid < BM)  cp4(s0 + SA_NIB + tid * 4, asf_src + (size_t)kt * 4, asf_ok);
#pragma unroll
    for (int j = 0; j < 4; ++j) cp16(s0 + bdst[j], bsrc[j] + (size_t)kt * 1024, bok[j]);
  };

  float acc[2][4][4] = {};

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < J) load_stage(s, s);
    cp_commit();
  }

  for (int kt = 0; kt < J; ++kt) {
    cp_wait<STAGES - 2>();
    __syncthreads();
    const int nk = kt + STAGES - 1;
    if (nk < J) load_stage(nk, nk % STAGES);
    cp_commit();

    const uint8_t* stg = smem + (kt % STAGES) * STG;
    const uint8_t* sa_nib = stg;
    const uint8_t* sa_sf  = stg + SA_NIB;
    const uint8_t* sb     = stg + SA_NIB + SA_SF;

    // 256 threads widen 64x64 NVFP4 -> 64x64 BF16 in SMEM (1 group of 16 per thread!)
    {
      const int r = tid >> 2, g16 = tid & 3;
      const uint2 wq = *reinterpret_cast<const uint2*>(sa_nib + r * 32 + g16 * 8);
      const uint32_t scb = sa_sf[r * 4 + g16];
      uint32_t o[8];
      q4_widen16_kda(wq.x, wq.y, e4m3_to_bf16x2_kda(scb, 0x1p96f), o);
      uint4* dst = reinterpret_cast<uint4*>(sA_bf16 + r * 64 + g16 * 16);
      dst[0] = make_uint4(o[0], o[1], o[2], o[3]);
      dst[1] = make_uint4(o[4], o[5], o[6], o[7]);
    }
    __syncthreads();

    uint4 xa0[2], xa1[2], xb0[2], xb1[2];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      const int r0 = wm * 32 + mi * 16 + g, r1 = r0 + 8;
      xa0[mi] = *reinterpret_cast<const uint4*>(sA_bf16 + r0 * 64 + 16 * t);
      xa1[mi] = *reinterpret_cast<const uint4*>(sA_bf16 + r0 * 64 + 16 * t + 8);
      xb0[mi] = *reinterpret_cast<const uint4*>(sA_bf16 + r1 * 64 + 16 * t);
      xb1[mi] = *reinterpret_cast<const uint4*>(sA_bf16 + r1 * 64 + 16 * t + 8);
    }
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int nt = wn * 4 + ni;
      const uint4 w0 = *reinterpret_cast<const uint4*>(sb + nt * 1024 + 16 * lane);
      const uint4 w1 = *reinterpret_cast<const uint4*>(sb + nt * 1024 + 512 + 16 * lane);
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        mma_bf16(acc[mi][ni], xa0[mi].x, xb0[mi].x, xa0[mi].y, xb0[mi].y, w0.x, w0.y);
        mma_bf16(acc[mi][ni], xa0[mi].z, xb0[mi].z, xa0[mi].w, xb0[mi].w, w0.z, w0.w);
        mma_bf16(acc[mi][ni], xa1[mi].x, xb1[mi].x, xa1[mi].y, xb1[mi].y, w1.x, w1.y);
        mma_bf16(acc[mi][ni], xa1[mi].z, xb1[mi].z, xa1[mi].w, xb1[mi].w, w1.z, w1.w);
      }
    }
    __syncthreads();
  }

  const float fac = 0x1p30f;
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int r0 = m0 + wm * 32 + mi * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int c = n0 + wn * 32 + ni * 8 + 2 * t;
      if (c + 1 < out.N) {
        if (r0 < a.M) {
          out.Y[(size_t)r0 * out.ldy + c]     = acc[mi][ni][0] * fac;
          out.Y[(size_t)r0 * out.ldy + c + 1] = acc[mi][ni][1] * fac;
        }
        if (r1 < a.M) {
          out.Y[(size_t)r1 * out.ldy + c]     = acc[mi][ni][2] * fac;
          out.Y[(size_t)r1 * out.ldy + c + 1] = acc[mi][ni][3] * fac;
        }
      }
    }
  }
}

// Dynamic per-row BF16 -> FP8 E4M3 activation quantizer for native FP8 Tensor-Core kDenseFP8Row GEMMs!
__global__ void __launch_bounds__(256) k_quant_bf16_to_fp8row(
    const __nv_bfloat16* __restrict__ X, int M, int K,
    uint8_t* __restrict__ X_q, float* __restrict__ X_sc) {
  const int r = blockIdx.x, tid = threadIdx.x;
  if (r >= M) return;
  const uint4* src = reinterpret_cast<const uint4*>(X + (size_t)r * K);
  const int n8 = K >> 3;
  float am = 0.f;
  for (int i = tid; i < n8; i += 256) {
    const uint4 u = src[i];
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(p[j]);
      am = fmaxf(am, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
  }
  __shared__ float s_am[8];
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
  if ((tid & 31) == 0) s_am[tid >> 5] = am;
  __syncthreads();
  if (tid < 32) {
    float v = (tid < 8) ? s_am[tid] : 0.f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    if (tid == 0) s_am[0] = v;
  }
  __syncthreads();
  const float amax = s_am[0];
  const float sc = (amax > 0.f) ? (amax * (1.0f / 448.0f)) : 1.0f;
  const float inv = (amax > 0.f) ? (448.0f / amax) : 0.0f;
  if (tid == 0) X_sc[r] = sc;
  uint2* dst = reinterpret_cast<uint2*>(X_q + (size_t)r * K);
  for (int i = tid; i < n8; i += 256) {
    const uint4 u = src[i];
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
    const float2 f0 = __bfloat1622float2(p[0]), f1 = __bfloat1622float2(p[1]);
    const float2 f2 = __bfloat1622float2(p[2]), f3 = __bfloat1622float2(p[3]);
    const __nv_fp8x4_e4m3 q0(make_float4(f0.x * inv, f0.y * inv, f1.x * inv, f1.y * inv));
    const __nv_fp8x4_e4m3 q1(make_float4(f2.x * inv, f2.y * inv, f3.x * inv, f3.y * inv));
    dst[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&q0), *reinterpret_cast<const uint32_t*>(&q1));
  }
}

// Native SM121a FP8 x FP8 Tensor-Core GEMM (m16n8k32.e4m3.e4m3, BM=128, BN=128, BK=64, 3 stages = 49 KB SMEM)!
// Cuts DSA q_a, q_b, idx_wq_b (kDenseFP8Row) by 2.5x with ZERO software FP8->BF16 widening!
template <bool OUT_BF16>
__global__ void __launch_bounds__(256) k_gemm_prefill_fp8row(
    const uint8_t* __restrict__ X_q, const float* __restrict__ X_sc, int M, int K,
    const uint8_t* __restrict__ W, const float* __restrict__ W_sc, int N,
    void* __restrict__ Y_void, int ldy, int gm) {
  constexpr int BM = 128, BN = 128, STAGES = 3;
  constexpr int SA = BM * 64;        // 8192 B (128 rows x 64 FP8)
  constexpr int SB = 16 * 512;       // 8192 B (16 n8-tiles x 512 B FP8 = 128 rows x 64 FP8!)
  constexpr int STG = SA + SB;       // 16384 B -> 3 stages = 49152 B (2 CTAs/SM!)
  constexpr int NTH = 256;

  extern __shared__ __align__(128) uint8_t smem[];
  int bx = blockIdx.x, by = blockIdx.y;
  if (gm > 0) {
    const int gx = gridDim.x, gy = gridDim.y, id = by * gx + bx, grp = id / (gm * gx), first = grp * gm;
    const int gsz = min(gm, gy - first), in = id - grp * gm * gx;
    by = first + in % gsz;
    bx = in / gsz;
  }
  const int m0 = by * BM, n0 = bx * BN;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int wm = warp & 1;   // 0..1 -> 64 rows (MI=4)
  const int wn = warp >> 1;  // 0..3 -> 32 cols (NI=4)
  const int J = K >> 6;

  // A: 128 * 4 = 512 chunks of 16B -> 2 per thread
  const uint8_t* asrc[2]; uint32_t adst[2]; bool aok[2];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int i = tid + j * NTH, r = i >> 2, c = i & 3, row = m0 + r;
    aok[j] = (row < M);
    asrc[j] = X_q + (size_t)(aok[j] ? row : 0) * K + c * 16;
    adst[j] = (uint32_t)(r * 64 + c * 16);
  }
  // B: 16 * 32 = 512 chunks of 16B -> 2 per thread
  const uint8_t* bsrc[2]; uint32_t bdst[2]; bool bok[2];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int i = tid + j * NTH, nt = i >> 5, off16 = i & 31, n = n0 + 8 * nt;
    bok[j] = (n < N);
    bsrc[j] = W + ((size_t)(bok[j] ? (n >> 3) : 0) * J) * 512 + off16 * 16;
    bdst[j] = (uint32_t)(SA + nt * 512 + off16 * 16);
  }

  const uint32_t s_base = smem_u32(smem);
  auto load_stage = [&](int kt, int buf) {
    const uint32_t s0 = s_base + buf * STG;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      cp16(s0 + adst[j], asrc[j] + (size_t)kt * 64, aok[j]);
      cp16(s0 + bdst[j], bsrc[j] + (size_t)kt * 512, bok[j]);
    }
  };

  float acc[4][4][4] = {};

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < J) load_stage(s, s);
    cp_commit();
  }

  for (int kt = 0; kt < J; ++kt) {
    cp_wait<STAGES - 2>();
    __syncthreads();
    const int nk = kt + STAGES - 1;
    if (nk < J) load_stage(nk, nk % STAGES);
    cp_commit();

    const uint8_t* stg = smem + (kt % STAGES) * STG;
    const uint8_t* sa = stg;
    const uint8_t* sb = stg + SA;

#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
      const int koff = kh * 32;
      uint32_t af[4][4];
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        const int r0 = wm * 64 + mi * 16 + g, r1 = r0 + 8;
        af[mi][0] = *reinterpret_cast<const uint32_t*>(sa + r0 * 64 + koff + 4 * t);
        af[mi][1] = *reinterpret_cast<const uint32_t*>(sa + r1 * 64 + koff + 4 * t);
        af[mi][2] = *reinterpret_cast<const uint32_t*>(sa + r0 * 64 + koff + 16 + 4 * t);
        af[mi][3] = *reinterpret_cast<const uint32_t*>(sa + r1 * 64 + koff + 16 + 4 * t);
      }
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const uint8_t* p = sb + (wn * 4 + ni) * 512 + g * 64 + koff;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(p + 4 * t);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(p + 16 + 4 * t);
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          mma_fp8_m16n8k32(acc[mi][ni], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1);
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    const int r0 = m0 + wm * 64 + mi * 16 + g, r1 = r0 + 8;
    const float xs0 = (r0 < M) ? __ldg(X_sc + r0) : 0.f;
    const float xs1 = (r1 < M) ? __ldg(X_sc + r1) : 0.f;
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int c0 = n0 + wn * 32 + ni * 8 + 2 * t;
      if (c0 + 1 < N) {
        const float ws0 = __ldg(W_sc + c0), ws1 = __ldg(W_sc + c0 + 1);
        if constexpr (OUT_BF16) {
          __nv_bfloat16* Yb = reinterpret_cast<__nv_bfloat16*>(Y_void);
          if (r0 < M) {
            *reinterpret_cast<__nv_bfloat162*>(Yb + (size_t)r0 * ldy + c0) =
                __floats2bfloat162_rn(acc[mi][ni][0] * (xs0 * ws0), acc[mi][ni][1] * (xs0 * ws1));
          }
          if (r1 < M) {
            *reinterpret_cast<__nv_bfloat162*>(Yb + (size_t)r1 * ldy + c0) =
                __floats2bfloat162_rn(acc[mi][ni][2] * (xs1 * ws0), acc[mi][ni][3] * (xs1 * ws1));
          }
        } else {
          float* Y = reinterpret_cast<float*>(Y_void);
          if (r0 < M) {
            Y[(size_t)r0 * ldy + c0]     = acc[mi][ni][0] * (xs0 * ws0);
            Y[(size_t)r0 * ldy + c0 + 1] = acc[mi][ni][1] * (xs0 * ws1);
          }
          if (r1 < M) {
            Y[(size_t)r1 * ldy + c0]     = acc[mi][ni][2] * (xs1 * ws0);
            Y[(size_t)r1 * ldy + c0 + 1] = acc[mi][ni][3] * (xs1 * ws1);
          }
        }
      }
    }
  }
}

void ensure_fp8_act_ws(size_t need_q, size_t need_sc, uint8_t*& d_q, float*& d_sc) {
  static uint8_t* s_q = nullptr;
  static float* s_sc = nullptr;
  static size_t cap_q = 0, cap_sc = 0;
  if (need_q > cap_q) {
    if (s_q) cudaFree(s_q);
    CUDA_CHECK(cudaMalloc(&s_q, need_q));
    cap_q = need_q;
  }
  if (need_sc > cap_sc) {
    if (s_sc) cudaFree(s_sc);
    CUDA_CHECK(cudaMalloc(&s_sc, need_sc * sizeof(float)));
    cap_sc = need_sc;
  }
  d_q = s_q;
  d_sc = s_sc;
}

void ensure_nvf4_act_ws(size_t need_nib, size_t need_sf, uint8_t*& d_nib, uint8_t*& d_sf) {
  static uint8_t *s_nib = nullptr, *s_sf = nullptr;
  static size_t cap_nib = 0, cap_sf = 0;
  if (need_nib > cap_nib) {
    if (s_nib) cudaFree(s_nib);
    CUDA_CHECK(cudaMalloc(&s_nib, need_nib));
    cap_nib = need_nib;
  }
  if (need_sf > cap_sf) {
    if (s_sf) cudaFree(s_sf);
    CUDA_CHECK(cudaMalloc(&s_sf, need_sf));
    cap_sf = need_sf;
  }
  d_nib = s_nib;
  d_sf = s_sf;
}

void ensure_gemm_smem() {
  static bool done = false;
  if (!done) {
    CUDA_CHECK(cudaFuncSetAttribute(k_gemm_prefill_pipe<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, 73728));
    CUDA_CHECK(cudaFuncSetAttribute(k_gemm_prefill_pipe<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152));
    CUDA_CHECK(cudaFuncSetAttribute(k_gemm_prefill_pipe<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, 38400));
    CUDA_CHECK(cudaFuncSetAttribute(k_gemm_prefill_pipe<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152));
    CUDA_CHECK(cudaFuncSetAttribute(k_gemm_bf16w_nvf4in_fused, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
    CUDA_CHECK(cudaFuncSetAttribute(k_gemm_prefill_fp8row<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152));
    CUDA_CHECK(cudaFuncSetAttribute(k_gemm_prefill_fp8row<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152));
    done = true;
  }
}

void launch_bf16w_nvf4in(Bf16Nvf4Args fg, cudaStream_t st) {
  ensure_gemm_smem();
  fg.total_c128 = 0;
  for (int oi = 0; oi < fg.n_out; ++oi) {
    for (int c0 = 0; c0 < fg.out[oi].N; c0 += 128) {
      fg.out_of_c[fg.total_c128] = oi;
      fg.c0_of_c[fg.total_c128] = c0;
      ++fg.total_c128;
    }
  }
  constexpr int smem_b = 3 * (64 * 32 + 64 * 4 + 16 * 1024) + 64 * 64 * 2;
  k_gemm_bf16w_nvf4in_fused<<<dim3(fg.total_c128, (fg.M + 63) / 64), 256, smem_b, st>>>(fg);
}

void launch_linear_multi(const __nv_bfloat16* x, int M, int K, const GemvSeg* segs, int nseg, cudaStream_t st) {
  if (M <= 16) {
    GemvArgs a{};
    a.x = x; a.M = M; a.K = K; a.nseg = nseg;
    int t0 = 0;
    for (int i = 0; i < nseg; ++i) {
      a.seg[i] = segs[i];
      a.seg[i].tile0 = t0;
      t0 += segs[i].N / 8;
    }
    a.tile_end = t0;
    if (M <= 8) k_gemv_multi<4, false><<<t0, 128, 0, st>>>(a);
    else k_gemv_multi<4, true><<<t0, 128, 0, st>>>(a);
  } else {
    ensure_gemm_smem();
    uint8_t *x_nib = nullptr, *x_sf = nullptr;
    bool has_nvf4 = false, has_fp8row = false;
    if (M >= 64 && (K % 64) == 0) {
      for (int i = 0; i < nseg; ++i) {
        if (segs[i].N >= 8 && segs[i].fmt == kDenseNVFP4) has_nvf4 = true;
        if (segs[i].N >= 8 && segs[i].fmt == kDenseFP8Row) has_fp8row = true;
      }
    }
    if (has_nvf4) {
      const size_t ngrp = (size_t)M * (K >> 4);
      ensure_nvf4_act_ws((size_t)M * (K >> 1), ngrp, x_nib, x_sf);
      k_quant_bf16_to_nvf4<<<(unsigned)((ngrp + 255) / 256), 256, 0, st>>>(x, M, K, x_nib, x_sf);
    }
    uint8_t* x_fp8 = nullptr;
    float* x_fp8_sc = nullptr;
    if (has_fp8row) {
      ensure_fp8_act_ws((size_t)M * K, (size_t)M, x_fp8, x_fp8_sc);
      k_quant_bf16_to_fp8row<<<M, 256, 0, st>>>(x, M, K, x_fp8, x_fp8_sc);
    }
    for (int i = 0; i < nseg; ++i) {
      if (segs[i].N >= 8) {
        const int gm = M >= 512 ? 8 : 0;
        if (segs[i].fmt == kDenseNVFP4 && has_nvf4) {
          dim3 grid((segs[i].N + 127) / 128, (M + 127) / 128);
          k_gemm_prefill_nvf4<false><<<grid, 256, 3 * (128 * 32 + 128 * 4 + 16 * 288), st>>>(
              x_nib, x_sf, M, K, segs[i].w, segs[i].N, segs[i].y, segs[i].ldy, gm, segs[i].scale2);
          continue;
        }
        if (segs[i].fmt == kDenseFP8Row && has_fp8row) {
          dim3 grid((segs[i].N + 127) / 128, (M + 127) / 128);
          if (segs[i].y_bf16) {
            k_gemm_prefill_fp8row<true><<<grid, 256, 3 * (128 * 64 + 16 * 512), st>>>(
                x_fp8, x_fp8_sc, M, K, segs[i].w, segs[i].s, segs[i].N, segs[i].y_bf16, segs[i].ldy, gm);
          } else {
            k_gemm_prefill_fp8row<false><<<grid, 256, 3 * (128 * 64 + 16 * 512), st>>>(
                x_fp8, x_fp8_sc, M, K, segs[i].w, segs[i].s, segs[i].N, segs[i].y, segs[i].ldy, gm);
          }
          continue;
        }
        dim3 grid((segs[i].N + 127) / 128, (M + 63) / 64);
        if (segs[i].fmt == kDenseBF16)
          k_gemm_prefill_pipe<0><<<grid, 256, 3 * (64 * 128 + 16 * 1024), st>>>(x, M, K, segs[i].w, segs[i].s, segs[i].N, segs[i].y, segs[i].ldy, gm, 1.0f);
        else if (segs[i].fmt == kDenseNVFP4)
          k_gemm_prefill_pipe<2><<<grid, 256, 3 * (64 * 128 + 16 * 288), st>>>(x, M, K, segs[i].w, segs[i].s, segs[i].N, segs[i].y, segs[i].ldy, gm, segs[i].scale2);
        else if (segs[i].fmt == kDenseFP8Row)
          k_gemm_prefill_pipe<3><<<grid, 256, 3 * (64 * 128 + 16 * 512), st>>>(x, M, K, segs[i].w, segs[i].s, segs[i].N, segs[i].y, segs[i].ldy, gm, 1.0f);
        else
          k_gemm_prefill_pipe<1><<<grid, 256, 3 * (64 * 128 + 16 * 512), st>>>(x, M, K, segs[i].w, segs[i].s, segs[i].N, segs[i].y, segs[i].ldy, gm, 1.0f);
      }
    }
  }
}

// ---- KDA Conv1d + SiLU (decode) ----
__global__ void __launch_bounds__(256) k_kda_conv_decode(
    const float* __restrict__ qp, const float* __restrict__ kp, const float* __restrict__ vp,
    const float* __restrict__ wq, const float* __restrict__ wk, const float* __restrict__ wv,
    float* __restrict__ conv_state, const int* __restrict__ row_slot, int M,
    float* __restrict__ qc, float* __restrict__ kc, float* __restrict__ vc,
    float* __restrict__ conv_end_out = nullptr) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= 3 * kRankCh) return;
  const int stream = idx / kRankCh, ch = idx % kRankCh;
  const float* src = stream == 0 ? qp : stream == 1 ? kp : vp;
  float* dst = stream == 0 ? qc : stream == 1 ? kc : vc;
  const float* cw = (stream == 0 ? wq : stream == 1 ? wk : wv) + (size_t)ch * kConv;
  const float w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3];
  int cur_slot = -1;
  float h0 = 0.f, h1 = 0.f, h2 = 0.f;
  auto sb_of = [&](int sl) -> float* { return conv_state + ((size_t)sl * 3 + stream) * kHist * kRankCh; };
  for (int m = 0; m < M; ++m) {
    const int sl = row_slot ? row_slot[m] : 0;
    if (sl != cur_slot) {
      if (cur_slot >= 0 && !conv_end_out) {
        float* sb = sb_of(cur_slot);
        sb[0 * kRankCh + ch] = h0; sb[1 * kRankCh + ch] = h1; sb[2 * kRankCh + ch] = h2;
      }
      cur_slot = sl;
      float* sb = sb_of(cur_slot);
      h0 = sb[0 * kRankCh + ch]; h1 = sb[1 * kRankCh + ch]; h2 = sb[2 * kRankCh + ch];
    }
    const float x = src[(size_t)m * kRankCh + ch];
    dst[(size_t)m * kRankCh + ch] = silu(h0 * w0 + h1 * w1 + h2 * w2 + x * w3);
    h0 = h1; h1 = h2; h2 = x;
  }
  if (cur_slot >= 0) {
    float* sb = conv_end_out ? (conv_end_out + (size_t)stream * kHist * kRankCh) : sb_of(cur_slot);
    sb[0 * kRankCh + ch] = h0; sb[1 * kRankCh + ch] = h1; sb[2 * kRankCh + ch] = h2;
  }
}

// ---- KDA f_b(f_a x) -> g_log and g_b(g_a x) -> z_gate (tiled for prefill / fast for decode) ----
__global__ void __launch_bounds__(256) k_kda_gz(
    const float* __restrict__ fa, const float* __restrict__ ga,
    const __nv_bfloat16* __restrict__ fb, const __nv_bfloat16* __restrict__ gb,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    int M, float* __restrict__ g_log, float* __restrict__ z_gate) {
  const int m = blockIdx.y;
  const int ch = blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= M || ch >= kRankCh) return;
  __shared__ float s_fa[kGateRank], s_ga[kGateRank];
  if (threadIdx.x < kGateRank) {
    s_fa[threadIdx.x] = fa[(size_t)m * kGateRank + threadIdx.x];
    s_ga[threadIdx.x] = ga[(size_t)m * kGateRank + threadIdx.x];
  }
  __syncthreads();
  const __nv_bfloat16* frow = fb + (size_t)ch * kGateRank;
  const __nv_bfloat16* grow = gb + (size_t)ch * kGateRank;
  float fsum = 0.f, gsum = 0.f;
#pragma unroll 4
  for (int k = 0; k < kGateRank; ++k) {
    fsum = fmaf(__bfloat162float(frow[k]), s_fa[k], fsum);
    gsum = fmaf(__bfloat162float(grow[k]), s_ga[k], gsum);
  }
  const int h = ch / kDim;
  g_log[(size_t)m * kRankCh + ch] = kGateLo * sigm(expf(A_log[h]) * (fsum + dt_bias[ch]));
  z_gate[(size_t)m * kRankCh + ch] = gsum;
}

// Fast BF16 Tensor-Core 64x64 f_b / g_b prefill kernel (128 threads, 34.8 KB SMEM = 2 CTAs/SM!)
// Writes g_log in FP32 (needed for cumulative sum GC) and z_gate in BF16 (halves DRAM traffic!).
__global__ void __launch_bounds__(128, 2) k_kda_gz_pf(
    const float* __restrict__ fa, const float* __restrict__ ga,
    const __nv_bfloat16* __restrict__ fb, const __nv_bfloat16* __restrict__ gb,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    int M, float* __restrict__ g_log, __nv_bfloat16* __restrict__ z_gate) {
  constexpr int TM = 64, TN = 64, TK = kGateRank;  // 128
  __shared__ __nv_bfloat16 xs[TM][TK + 8];         // 17.4 KB
  __shared__ __nv_bfloat16 ws[TN][TK + 8];         // 17.4 KB
  const int c0 = blockIdx.x * TN, m0 = blockIdx.y * TM, mat = blockIdx.z;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const float* xsrc = mat ? ga : fa;
  const __nv_bfloat16* wsrc = mat ? gb : fb;

  for (int i = tid; i < TM * (TK / 4); i += 128) {
    const int r = i >> 5, k4 = (i & 31) << 2;
    uint2 pk = make_uint2(0u, 0u);
    if (m0 + r < M) {
      const float4 v = reinterpret_cast<const float4*>(xsrc + (size_t)(m0 + r) * TK)[k4 >> 2];
      reinterpret_cast<__nv_bfloat162*>(&pk)[0] = __floats2bfloat162_rn(v.x, v.y);
      reinterpret_cast<__nv_bfloat162*>(&pk)[1] = __floats2bfloat162_rn(v.z, v.w);
    }
    *reinterpret_cast<uint2*>(&xs[r][k4]) = pk;
  }
  for (int i = tid; i < TN * (TK / 8); i += 128) {
    const int r = i >> 4, k8 = (i & 15) << 3;
    *reinterpret_cast<uint4*>(&ws[r][k8]) = *reinterpret_cast<const uint4*>(wsrc + (size_t)(c0 + r) * TK + k8);
  }
  __syncthreads();

  const int wrow = warp * 16;
  float acc[8][4] = {};
  for (int kk = 0; kk < TK; kk += 16) {
    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&xs[wrow + g    ][kk + 2 * t]);
    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&xs[wrow + g + 8][kk + 2 * t]);
    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&xs[wrow + g    ][kk + 2 * t + 8]);
    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&xs[wrow + g + 8][kk + 2 * t + 8]);
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&ws[ni * 8 + g][kk + 2 * t]);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&ws[ni * 8 + g][kk + 2 * t + 8]);
      mma_bf16(acc[ni], a0, a1, a2, a3, b0, b1);
    }
  }

  const int r0 = m0 + wrow + g, r1 = r0 + 8;
  const float a_e = (mat == 0) ? __expf(__ldg(A_log + (c0 >> 7))) : 0.f;
#pragma unroll
  for (int ni = 0; ni < 8; ++ni) {
    const int ch0 = c0 + ni * 8 + 2 * t;
    if (mat == 0) {
      const float2 db = *reinterpret_cast<const float2*>(dt_bias + ch0);
      if (r0 < M) {
        const size_t o = (size_t)r0 * kRankCh + ch0;
        *reinterpret_cast<float2*>(g_log + o) = make_float2(
            kGateLo * sigm(a_e * (acc[ni][0] + db.x)),
            kGateLo * sigm(a_e * (acc[ni][1] + db.y)));
      }
      if (r1 < M) {
        const size_t o = (size_t)r1 * kRankCh + ch0;
        *reinterpret_cast<float2*>(g_log + o) = make_float2(
            kGateLo * sigm(a_e * (acc[ni][2] + db.x)),
            kGateLo * sigm(a_e * (acc[ni][3] + db.y)));
      }
    } else {
      if (r0 < M) {
        *reinterpret_cast<__nv_bfloat162*>(z_gate + (size_t)r0 * kRankCh + ch0) =
            __floats2bfloat162_rn(acc[ni][0], acc[ni][1]);
      }
      if (r1 < M) {
        *reinterpret_cast<__nv_bfloat162*>(z_gate + (size_t)r1 * kRankCh + ch0) =
            __floats2bfloat162_rn(acc[ni][2], acc[ni][3]);
      }
    }
  }
}

// ---- KDA Recurrent Decode Step ----
__global__ void __launch_bounds__(256) k_kda_step_decode(
    const float* __restrict__ qc, const float* __restrict__ kc, const float* __restrict__ vc,
    const float* __restrict__ g_log, const float* __restrict__ b_out,
    float* __restrict__ S_base, const int* __restrict__ row_slot, int M,
    float* __restrict__ o_raw, float* __restrict__ S_end_out = nullptr) {
  constexpr int VB = 32, KP = 8, KW = kDim / KP;
  const int h = blockIdx.x, v0 = blockIdx.y * VB;
  const int tid = threadIdx.x, kp = tid / VB, vi = tid % VB, k0 = kp * KW;

  __shared__ float sq[kDim], sk[kDim], sg[kDim];
  __shared__ float red_k[KP][VB + 1], sv_delta[VB], qnorm_sh[4], knorm_sh[4];

  float Sreg[KW];
  int cur_slot = -1;
  auto load_S = [&](int sl) {
    const float* p = S_base + ((size_t)sl * kHeads + h) * kDim * kDim;
#pragma unroll
    for (int i = 0; i < KW; ++i) Sreg[i] = p[(size_t)(k0 + i) * kDim + (v0 + vi)];
  };
  auto store_S = [&](int sl) {
    float* p = S_end_out ? (S_end_out + (size_t)h * kDim * kDim) : (S_base + ((size_t)sl * kHeads + h) * kDim * kDim);
#pragma unroll
    for (int i = 0; i < KW; ++i) p[(size_t)(k0 + i) * kDim + (v0 + vi)] = Sreg[i];
  };

  for (int m = 0; m < M; ++m) {
    const int sl = row_slot ? row_slot[m] : 0;
    if (sl != cur_slot) {
      if (cur_slot >= 0 && !S_end_out) store_S(cur_slot);
      cur_slot = sl;
      load_S(cur_slot);
    }
    if (tid < kDim) {
      const size_t off = (size_t)m * kRankCh + h * kDim + tid;
      const float qv = qc[off], kv = kc[off];
      sq[tid] = qv; sk[tid] = kv; sg[tid] = __expf(g_log[off]);
      float qs = qv * qv, ks = kv * kv;
      for (int o = 16; o > 0; o >>= 1) {
        qs += __shfl_xor_sync(0xffffffffu, qs, o);
        ks += __shfl_xor_sync(0xffffffffu, ks, o);
      }
      if ((tid & 31) == 0) { qnorm_sh[tid >> 5] = qs; knorm_sh[tid >> 5] = ks; }
    }
    __syncthreads();
    if (tid < kDim) {
      sq[tid] *= rsqrtf(qnorm_sh[0] + qnorm_sh[1] + qnorm_sh[2] + qnorm_sh[3] + kL2Eps) * kQScale;
      sk[tid] *= rsqrtf(knorm_sh[0] + knorm_sh[1] + knorm_sh[2] + knorm_sh[3] + kL2Eps);
    }
    __syncthreads();

    float sk_part = 0.f;
#pragma unroll
    for (int i = 0; i < KW; ++i) {
      Sreg[i] *= sg[k0 + i];
      sk_part = fmaf(Sreg[i], sk[k0 + i], sk_part);
    }
    red_k[kp][vi] = sk_part;
    __syncthreads();
    if (kp == 0) {
      float sk_sum = 0.f;
#pragma unroll
      for (int p = 0; p < KP; ++p) sk_sum += red_k[p][vi];
      sv_delta[vi] = (vc[(size_t)m * kRankCh + h * kDim + (v0 + vi)] - sk_sum) * sigm(b_out[(size_t)m * kHeads + h]);
    }
    __syncthreads();

    const float dv = sv_delta[vi];
    float o_part = 0.f;
#pragma unroll
    for (int i = 0; i < KW; ++i) {
      Sreg[i] = fmaf(sk[k0 + i], dv, Sreg[i]);
      o_part = fmaf(Sreg[i], sq[k0 + i], o_part);
    }
    red_k[kp][vi] = o_part;
    __syncthreads();
    if (kp == 0) {
      float o_sum = 0.f;
#pragma unroll
      for (int p = 0; p < KP; ++p) o_sum += red_k[p][vi];
      o_raw[(size_t)m * kRankCh + h * kDim + (v0 + vi)] = o_sum;
    }
    __syncthreads();
  }
  if (cur_slot >= 0) store_S(cur_slot);
}

// ---- KDA Output RMSNorm + Sigmoid Gate -> BF16 (decode) ----
__global__ void __launch_bounds__(128) k_kda_out(
    const float* __restrict__ o_raw, const float* __restrict__ z_gate,
    const __nv_bfloat16* __restrict__ o_norm, int M,
    __nv_bfloat16* __restrict__ o_out) {
  const int h = blockIdx.x, m = blockIdx.y, d = threadIdx.x;
  const size_t off = (size_t)m * kRankCh + h * kDim + d;
  const float ov = o_raw[off];
  float ss = ov * ov;
  __shared__ float wsum[4];
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if ((d & 31) == 0) wsum[d >> 5] = ss;
  __syncthreads();
  const float inv = rsqrtf((wsum[0] + wsum[1] + wsum[2] + wsum[3]) * (1.f / kDim) + kRmsEps);
  o_out[off] = __float2bfloat16_rn(ov * inv * __bfloat162float(o_norm[d]) * sigm(z_gate[off]));
}

// Plain BF16 output RMSNorm + Sigmoid Gate for non-NVFP4 fallback (preserves full BF16 precision!)
__global__ void __launch_bounds__(128) k_kda_out_bf16(
    const __nv_bfloat16* __restrict__ o_raw, const __nv_bfloat16* __restrict__ z_gate,
    const __nv_bfloat16* __restrict__ o_norm, int M,
    __nv_bfloat16* __restrict__ o_out) {
  const int h = blockIdx.x, m = blockIdx.y, d = threadIdx.x;
  const size_t off = (size_t)m * kRankCh + h * kDim + d;
  const float ov = __bfloat162float(o_raw[off]);
  float ss = ov * ov;
  __shared__ float wsum[4];
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if ((d & 31) == 0) wsum[d >> 5] = ss;
  __syncthreads();
  const float inv = rsqrtf((wsum[0] + wsum[1] + wsum[2] + wsum[3]) * (1.f / kDim) + kRmsEps);
  o_out[off] = __float2bfloat16_rn(ov * inv * __bfloat162float(o_norm[d]) * sigm(__bfloat162float(z_gate[off])));
}

// Fused Prefill Output: BF16 o_raw & BF16 z_gate -> RMSNorm * SiLU/Sigmoid Gate -> NVFP4 (o_nib, o_sf) directly!
// Scales activations by 16x before E4M3 quantization (undone via scale2/16 in GEMM) to avoid E4M3 subnormal underflow!
__global__ void __launch_bounds__(128) k_kda_out_nvf4_bf16(
    const __nv_bfloat16* __restrict__ o_raw, const __nv_bfloat16* __restrict__ z_gate,
    const __nv_bfloat16* __restrict__ o_norm, int M,
    uint8_t* __restrict__ o_nib, uint8_t* __restrict__ o_sf) {
  const int h = blockIdx.x, m = blockIdx.y, d = threadIdx.x;
  const size_t off = (size_t)m * kRankCh + h * kDim + d;
  const float ov = __bfloat162float(o_raw[off]);
  float ss = ov * ov;
  __shared__ float wsum[4];
  __shared__ uint8_t snib[64];
  __shared__ uint8_t ssf[8];
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if ((d & 31) == 0) wsum[d >> 5] = ss;
  __syncthreads();
  const float inv = rsqrtf((wsum[0] + wsum[1] + wsum[2] + wsum[3]) * (1.f / kDim) + kRmsEps);
  const float y = ov * inv * __bfloat162float(o_norm[d]) * sigm(__bfloat162float(z_gate[off])) * 16.0f;
  float amax = fabsf(y);
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
  const float s_raw = fminf(amax * (1.0f / 6.0f), 448.0f);
  const __nv_fp8_storage_t sf_u8 = __nv_cvt_float_to_fp8(s_raw, __NV_SATFINITE, __NV_E4M3);
  const float s_q = __half2float(__half(__nv_cvt_fp8_to_halfraw(sf_u8, __NV_E4M3)));
  const float inv_s = (s_q > 0.f) ? (1.0f / s_q) : 0.f;
  const float ys = y * inv_s;
  const float ys_odd = __shfl_down_sync(0xffffffffu, ys, 1);
  if ((d & 1) == 0) {
    snib[d >> 1] = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(ys, ys_odd), __NV_E2M1, cudaRoundNearest);
  }
  if ((d & 15) == 0) ssf[d >> 4] = (uint8_t)sf_u8;
  __syncthreads();
  if (d < 16) {
    reinterpret_cast<uint32_t*>(o_nib + (size_t)m * (kRankCh >> 1) + h * 64)[d] =
        reinterpret_cast<const uint32_t*>(snib)[d];
  } else if (d < 24) {
    o_sf[(size_t)m * (kRankCh >> 4) + h * 8 + (d - 16)] = ssf[d - 16];
  }
}

// ---- Chunk-64 WY Prefill Kernels (BF16 Scratch -> 2x Less DRAM Bandwidth!) ----
// Vectorized uint4 (8 BF16s/thread) + 16-row sliding-window causal depthwise conv1d
__global__ void __launch_bounds__(256) k_kda_conv_pf(
    const __nv_bfloat16* __restrict__ qp, const __nv_bfloat16* __restrict__ kp, const __nv_bfloat16* __restrict__ vp,
    const float* __restrict__ wq, const float* __restrict__ wk, const float* __restrict__ wv,
    const float* __restrict__ conv_state, int slot, int T,
    __nv_bfloat16* __restrict__ qc, __nv_bfloat16* __restrict__ kc, __nv_bfloat16* __restrict__ vc) {
  constexpr int kRankCh8 = kRankCh / 8;  // 256
  const int r0 = blockIdx.y * 16;
  const int idx8 = blockIdx.x * blockDim.x + threadIdx.x;
  if (r0 >= T || idx8 >= 3 * kRankCh8) return;
  const int stream = idx8 / kRankCh8, ch8 = idx8 % kRankCh8, ch = ch8 * 8;
  const uint4* src = reinterpret_cast<const uint4*>(stream == 0 ? qp : stream == 1 ? kp : vp);
  uint4* dst = reinterpret_cast<uint4*>(stream == 0 ? qc : stream == 1 ? kc : vc);
  const float* cw = (stream == 0 ? wq : stream == 1 ? wk : wv) + (size_t)ch * kConv;
  const float* hist = conv_state + ((size_t)slot * 3 + stream) * kHist * kRankCh + ch;

  float w0[8], w1[8], w2[8], w3[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    w0[i] = cw[i * 4 + 0]; w1[i] = cw[i * 4 + 1]; w2[i] = cw[i * 4 + 2]; w3[i] = cw[i * 4 + 3];
  }
  auto load8 = [&](int r, float (&out)[8]) {
    if (r >= 0) {
      const uint4 raw = src[(size_t)r * kRankCh8 + ch8];
      const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(p[i]);
        out[2 * i] = f.x; out[2 * i + 1] = f.y;
      }
    } else {
      const float* hp = hist + (size_t)(kHist + r) * kRankCh;
#pragma unroll
      for (int i = 0; i < 8; ++i) out[i] = hp[i];
    }
  };
  float h0[8], h1[8], h2[8];
  load8(r0 - 3, h0);
  load8(r0 - 2, h1);
  load8(r0 - 1, h2);
  const int r1 = min(T, r0 + 16);
  for (int m = r0; m < r1; ++m) {
    float x[8];
    load8(m, x);
    uint4 pk;
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&pk);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int a = 2 * i, b = 2 * i + 1;
      const float oa = silu(fmaf(h0[a], w0[a], fmaf(h1[a], w1[a], fmaf(h2[a], w2[a], x[a] * w3[a]))));
      const float ob_ = silu(fmaf(h0[b], w0[b], fmaf(h1[b], w1[b], fmaf(h2[b], w2[b], x[b] * w3[b]))));
      ob[i] = __floats2bfloat162_rn(oa, ob_);
      h0[a] = h1[a]; h1[a] = h2[a]; h2[a] = x[a];
      h0[b] = h1[b]; h1[b] = h2[b]; h2[b] = x[b];
    }
    dst[(size_t)m * kRankCh8 + ch8] = pk;
  }
}

__global__ void __launch_bounds__(256) k_kda_conv_end_pf(
    const __nv_bfloat16* __restrict__ qp, const __nv_bfloat16* __restrict__ kp, const __nv_bfloat16* __restrict__ vp,
    float* __restrict__ conv_state, int slot, int T) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= 3 * kRankCh) return;
  const int stream = idx / kRankCh, ch = idx % kRankCh;
  const __nv_bfloat16* src = stream == 0 ? qp : stream == 1 ? kp : vp;
  float* hist = conv_state + ((size_t)slot * 3 + stream) * kHist * kRankCh;
  float h[kHist];
  for (int j = 0; j < kHist; ++j) {
    const int r = T - kHist + j;
    h[j] = r >= 0 ? __bfloat162float(src[(size_t)r * kRankCh + ch]) : hist[(size_t)(kHist + r) * kRankCh + ch];
  }
  for (int j = 0; j < kHist; ++j) hist[(size_t)j * kRankCh + ch] = h[j];
}

// Fast Block-16 Anchor Tensor-Core Intra-chunk WY kernel + Blocked 16x16 Tensor-Core Matrix Inversion!
// - Coalesced 4-thread-per-row Q/K L2 norm across all 256 threads
// - 6 off-diagonal 16x16 blocks on BF16 Tensor Cores + 160-thread zero-divergence 4x4 diagonal tiles
// - Blocked 16x16 -> 32x32 -> 64x64 Tensor-Core triangular inversion (4 __syncthreads() instead of 124!)
// - Phase 2 BF16 Tensor-Core W=(I+M)@kb, U=(I+M)@vb with cached s_gl[32]
__global__ void __launch_bounds__(256, 2) k_kda_wy_intra(
    const __nv_bfloat16* __restrict__ qc, const __nv_bfloat16* __restrict__ kc, const __nv_bfloat16* __restrict__ vc,
    const float* __restrict__ g_log, const float* __restrict__ b_out, int T,
    float* __restrict__ GC, __nv_bfloat16* __restrict__ QE, __nv_bfloat16* __restrict__ KD,
    __nv_bfloat16* __restrict__ W, __nv_bfloat16* __restrict__ U, __nv_bfloat16* __restrict__ AQ) {
  constexpr int CH = kChunk, DT = 16;
  const int h = blockIdx.x, c = blockIdx.y, tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int r0 = c * CH, n = min(CH, T - r0);

  __shared__ float qinv_s[CH], kinv_s[CH], sbeta[CH], s_gl[32];
  __shared__ float Mmat[CH][CH + 1];          // 16.6 KB
  union {
    struct {
      float sQ_f[CH][DT];
      float sK_f[CH][DT];
      float sG_f[CH][DT];
      __nv_bfloat16 sK_anc[48][DT];
      __nv_bfloat16 sQ_hi[96][DT];
      __nv_bfloat16 sK_hi[96][DT];
    } p1;
    struct {
      __nv_bfloat16 sM[CH][CH + 8];
      union {
        __nv_bfloat16 sMt[CH][CH + 8];
        struct {
          __nv_bfloat16 sKB_t[32][CH + 8];
          __nv_bfloat16 sVB_t[32][CH + 8];
        } kv;
      };
    } p2;
  } __shared__ sh;
  // Total static SMEM = ~36.6 KB -> 2 CTAs/SM!

  // Coalesced 4 threads per row (256 threads = 64 rows x 4 threads, each reads 4 uint4 = 32 BF16s!)
  {
    const int row = tid >> 2, sub = tid & 3;
    float qs = 0.f, ks = 0.f;
    if (row < n) {
      const size_t base = (size_t)(r0 + row) * kRankCh + h * kDim;
      const uint4* qp4 = reinterpret_cast<const uint4*>(qc + base);
      const uint4* kp4 = reinterpret_cast<const uint4*>(kc + base);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint4 qv = qp4[sub * 4 + i], kv = kp4[sub * 4 + i];
        const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
        const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 qf = __bfloat1622float2(qb[j]);
          const float2 kf = __bfloat1622float2(kb[j]);
          qs = fmaf(qf.x, qf.x, fmaf(qf.y, qf.y, qs));
          ks = fmaf(kf.x, kf.x, fmaf(kf.y, kf.y, ks));
        }
      }
    }
    qs += __shfl_xor_sync(0xffffffffu, qs, 1);
    qs += __shfl_xor_sync(0xffffffffu, qs, 2);
    ks += __shfl_xor_sync(0xffffffffu, ks, 1);
    ks += __shfl_xor_sync(0xffffffffu, ks, 2);
    if (sub == 0) {
      if (row < n) {
        qinv_s[row] = rsqrtf(qs + kL2Eps) * kQScale;
        kinv_s[row] = rsqrtf(ks + kL2Eps);
        sbeta[row]  = sigm(b_out[(size_t)(r0 + row) * kHeads + h]);
      } else {
        qinv_s[row] = kinv_s[row] = sbeta[row] = 0.f;
      }
    }
  }
  if (tid < kDim) {
    float gsum = 0.f;
    for (int i = 0; i < n; ++i) {
      gsum += g_log[(size_t)(r0 + i) * kRankCh + h * kDim + tid];
      GC[(size_t)(r0 + i) * kRankCh + h * kDim + tid] = gsum;
    }
  }
  __syncthreads();

  static constexpr int kPairBi[6]  = {1, 2, 2, 3, 3, 3};
  static constexpr int kPairBj[6]  = {0, 0, 1, 0, 1, 2};
  static constexpr int kPairOff[6] = {0, 16, 48, 32, 64, 80};
  static constexpr int kOffTi[6]   = {1, 2, 2, 3, 3, 3};
  static constexpr int kOffTj[6]   = {0, 0, 1, 0, 1, 2};

  float aq_off[2][4] = {}, aa_off[2][4] = {};
  float aq_d[4] = {}, aa_d[4] = {};

  // Warps 0..2 (tid 0..95): 24 off-diag 4x4 tiles x 4 rows (100% uniform, 0 divergence!)
  // Warps 6..7 (tid 192..255): 16 diag 4x4 tiles x 4 rows (100% uniform!)
  int d_row = 0, d_bj0 = 0, d_x = 0;
  if (tid < 96) {
    const int tile_id = tid >> 2;
    d_x = tid & 3;
    const int blk = tile_id / 6, lt = tile_id % 6;
    d_row = blk * 16 + kOffTi[lt] * 4 + d_x;
    d_bj0 = blk * 16 + kOffTj[lt] * 4;
  } else if (tid >= 192) {
    const int lt = tid - 192;
    const int blk = lt >> 4, dt = (lt >> 2) & 3;
    d_x = lt & 3;
    d_bj0 = blk * 16 + dt * 4;
    d_row = d_bj0 + d_x;
  }

  for (int d0 = 0; d0 < kDim; d0 += DT) {
    // Coalesced float4/uint4 loads: 256 threads = 64 rows x 4 groups of 4 elements (= 16 dims/row!)
    {
      const int i = tid >> 2, d4 = (tid & 3) << 2;
      if (i < n) {
        const size_t goff = (size_t)(r0 + i) * kRankCh + h * kDim + d0 + d4;
        const uint2 qr = *reinterpret_cast<const uint2*>(qc + goff);
        const uint2 kr = *reinterpret_cast<const uint2*>(kc + goff);
        const float4 gf = *reinterpret_cast<const float4*>(GC + goff);
        const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&qr);
        const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&kr);
        const float qi_s = qinv_s[i], ki_s = kinv_s[i];
        const float2 q0 = __bfloat1622float2(qp[0]), q1 = __bfloat1622float2(qp[1]);
        const float2 k0 = __bfloat1622float2(kp[0]), k1 = __bfloat1622float2(kp[1]);
        *reinterpret_cast<float4*>(&sh.p1.sQ_f[i][d4]) = make_float4(q0.x * qi_s, q0.y * qi_s, q1.x * qi_s, q1.y * qi_s);
        *reinterpret_cast<float4*>(&sh.p1.sK_f[i][d4]) = make_float4(k0.x * ki_s, k0.y * ki_s, k1.x * ki_s, k1.y * ki_s);
        *reinterpret_cast<float4*>(&sh.p1.sG_f[i][d4]) = gf;
      } else {
        const float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
        *reinterpret_cast<float4*>(&sh.p1.sQ_f[i][d4]) = z;
        *reinterpret_cast<float4*>(&sh.p1.sK_f[i][d4]) = z;
        *reinterpret_cast<float4*>(&sh.p1.sG_f[i][d4]) = z;
      }
    }
    __syncthreads();

    for (int x = tid; x < 48 * DT; x += 256) {
      const int r = x >> 4, d = x & 15;
      const int bj = r >> 4;
      const int anch = min(n - 1, bj * 16 + 15);
      const float dec = (r < n) ? __expf(sh.p1.sG_f[anch][d] - sh.p1.sG_f[r][d]) : 0.f;
      sh.p1.sK_anc[r][d] = __float2bfloat16_rn(sh.p1.sK_f[r][d] * dec);
    }
    for (int x = tid; x < 96 * DT; x += 256) {
      const int u = x >> 4, d = x & 15;
      int bj, i;
      if (u < 48)      { bj = 0; i = 16 + u; }
      else if (u < 80) { bj = 1; i = 32 + (u - 48); }
      else             { bj = 2; i = 48 + (u - 80); }
      const int anch = min(n - 1, bj * 16 + 15);
      const float dec = (i < n && anch < i) ? __expf(sh.p1.sG_f[i][d] - sh.p1.sG_f[anch][d]) : 0.f;
      sh.p1.sQ_hi[u][d] = __float2bfloat16_rn(sh.p1.sQ_f[i][d] * dec);
      sh.p1.sK_hi[u][d] = __float2bfloat16_rn(sh.p1.sK_f[i][d] * dec);
    }
    __syncthreads();

    if (warp < 6) {
      const int bj = kPairBj[warp];
      const int u0 = kPairOff[warp];
      const int krow0 = bj * 16 + g;
      const int krow1 = bj * 16 + g + 8;
      const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&sh.p1.sK_anc[krow0][2 * t]);
      const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(&sh.p1.sK_anc[krow0][2 * t + 8]);
      const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&sh.p1.sK_anc[krow1][2 * t]);
      const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&sh.p1.sK_anc[krow1][2 * t + 8]);

      const uint32_t qa0 = *reinterpret_cast<const uint32_t*>(&sh.p1.sQ_hi[u0 + g    ][2 * t]);
      const uint32_t qa1 = *reinterpret_cast<const uint32_t*>(&sh.p1.sQ_hi[u0 + g + 8][2 * t]);
      const uint32_t qa2 = *reinterpret_cast<const uint32_t*>(&sh.p1.sQ_hi[u0 + g    ][2 * t + 8]);
      const uint32_t qa3 = *reinterpret_cast<const uint32_t*>(&sh.p1.sQ_hi[u0 + g + 8][2 * t + 8]);
      mma_bf16(aq_off[0], qa0, qa1, qa2, qa3, b0_0, b0_1);
      mma_bf16(aq_off[1], qa0, qa1, qa2, qa3, b1_0, b1_1);

      const uint32_t ka0 = *reinterpret_cast<const uint32_t*>(&sh.p1.sK_hi[u0 + g    ][2 * t]);
      const uint32_t ka1 = *reinterpret_cast<const uint32_t*>(&sh.p1.sK_hi[u0 + g + 8][2 * t]);
      const uint32_t ka2 = *reinterpret_cast<const uint32_t*>(&sh.p1.sK_hi[u0 + g    ][2 * t + 8]);
      const uint32_t ka3 = *reinterpret_cast<const uint32_t*>(&sh.p1.sK_hi[u0 + g + 8][2 * t + 8]);
      mma_bf16(aa_off[0], ka0, ka1, ka2, ka3, b0_0, b0_1);
      mma_bf16(aa_off[1], ka0, ka1, ka2, ka3, b1_0, b1_1);
    }
    if (tid < 96) {
#pragma unroll 4
      for (int d = 0; d < DT; ++d) {
        const float anch = sh.p1.sG_f[d_bj0 + 3][d];
        const float ei = __expf(sh.p1.sG_f[d_row][d] - anch);
        const float qi = sh.p1.sQ_f[d_row][d] * ei;
        const float ki = sh.p1.sK_f[d_row][d] * ei;
#pragma unroll
        for (int y = 0; y < 4; ++y) {
          const float kj = sh.p1.sK_f[d_bj0 + y][d] * __expf(anch - sh.p1.sG_f[d_bj0 + y][d]);
          aq_d[y] = fmaf(qi, kj, aq_d[y]);
          aa_d[y] = fmaf(ki, kj, aa_d[y]);
        }
      }
    } else if (tid >= 192) {
#pragma unroll 4
      for (int d = 0; d < DT; ++d) {
        const float qi = sh.p1.sQ_f[d_row][d];
        const float ki = sh.p1.sK_f[d_row][d];
        const float gi = sh.p1.sG_f[d_row][d];
#pragma unroll
        for (int y = 0; y < 4; ++y) {
          if (y <= d_x) {
            const float dec = (y == d_x) ? 1.0f : __expf(gi - sh.p1.sG_f[d_bj0 + y][d]);
            const float ky = sh.p1.sK_f[d_bj0 + y][d];
            aq_d[y] = fmaf(qi * ky, dec, aq_d[y]);
            aa_d[y] = fmaf(ki * ky, dec, aa_d[y]);
          }
        }
      }
    }
    __syncthreads();
  }

  for (int x = tid; x < CH * CH; x += 256) {
    const int i = x >> 6, j = x & 63;
    Mmat[i][j] = 0.f;
    if (i < n) AQ[((size_t)(r0 + i) * kHeads + h) * CH + j] = __float2bfloat16_rn(0.f);
  }
  __syncthreads();

  if (warp < 6) {
    const int bi = kPairBi[warp], bj = kPairBj[warp];
    const int i0 = bi * 16 + g, i1 = i0 + 8;
    const int j0 = bj * 16 + 2 * t, j1 = bj * 16 + 8 + 2 * t;
    if (i0 < n) {
      const float sb0 = -sbeta[i0];
      Mmat[i0][j0    ] = sb0 * aa_off[0][0]; Mmat[i0][j0 + 1] = sb0 * aa_off[0][1];
      Mmat[i0][j1    ] = sb0 * aa_off[1][0]; Mmat[i0][j1 + 1] = sb0 * aa_off[1][1];
      __nv_bfloat16* aqr = AQ + ((size_t)(r0 + i0) * kHeads + h) * CH;
      *reinterpret_cast<__nv_bfloat162*>(aqr + j0) = __floats2bfloat162_rn(aq_off[0][0], aq_off[0][1]);
      *reinterpret_cast<__nv_bfloat162*>(aqr + j1) = __floats2bfloat162_rn(aq_off[1][0], aq_off[1][1]);
    }
    if (i1 < n) {
      const float sb1 = -sbeta[i1];
      Mmat[i1][j0    ] = sb1 * aa_off[0][2]; Mmat[i1][j0 + 1] = sb1 * aa_off[0][3];
      Mmat[i1][j1    ] = sb1 * aa_off[1][2]; Mmat[i1][j1 + 1] = sb1 * aa_off[1][3];
      __nv_bfloat16* aqr = AQ + ((size_t)(r0 + i1) * kHeads + h) * CH;
      *reinterpret_cast<__nv_bfloat162*>(aqr + j0) = __floats2bfloat162_rn(aq_off[0][2], aq_off[0][3]);
      *reinterpret_cast<__nv_bfloat162*>(aqr + j1) = __floats2bfloat162_rn(aq_off[1][2], aq_off[1][3]);
    }
  }
  if ((tid < 96 || tid >= 192) && d_row < n) {
    const float sb = -sbeta[d_row];
    __nv_bfloat16* aqr = AQ + ((size_t)(r0 + d_row) * kHeads + h) * CH;
#pragma unroll
    for (int y = 0; y < 4; ++y) {
      const int j = d_bj0 + y;
      if (j <= d_row) {
        if (j < d_row) Mmat[d_row][j] = sb * aa_d[y];
        aqr[j] = __float2bfloat16_rn(aq_d[y]);
      }
    }
  }
  __syncthreads();

  // Blocked 16x16 -> 32x32 -> 64x64 Tensor-Core Triangular Inversion (4 __syncthreads() instead of 124!)
  // Stage 1: Invert 4 diagonal 16x16 blocks in parallel across warps 0..3 (warp-sync only!)
  if (warp < 4) {
    const int base = warp * 16;
    for (int i = 2; i < 16; ++i) {
      float b = 0.f;
      if (lane < i - 1 && base + i < n) {
        b = Mmat[base + i][base + lane];
        for (int m = lane + 1; m < i; ++m) b = fmaf(Mmat[base + i][base + m], Mmat[base + m][base + lane], b);
      }
      __syncwarp();
      if (lane < i - 1 && base + i < n) Mmat[base + i][base + lane] = b;
      __syncwarp();
    }
  }
  __syncthreads();

  for (int x = tid; x < CH * CH; x += 256) {
    const int i = x >> 6, j = x & 63;
    const float mv = (i == j && i < n) ? 1.0f : ((j < i && i < n) ? Mmat[i][j] : 0.f);
    const __nv_bfloat16 bv = __float2bfloat16_rn(mv);
    sh.p2.sM[i][j] = bv;
    sh.p2.sMt[j][i] = bv;
  }
  __syncthreads();

  // Stage 2: 32x32 off-diagonal blocks X_10 = X_11 @ (A_10 @ X_00) and X_32 = X_33 @ (A_32 @ X_22)
  if (warp < 2) {
    const int r_off = warp ? 48 : 16, c_off = warp ? 32 : 0;
    float acc[2][4] = {};
    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh.p2.sM[r_off + g    ][c_off + 2 * t]);
    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh.p2.sM[r_off + g + 8][c_off + 2 * t]);
    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh.p2.sM[r_off + g    ][c_off + 2 * t + 8]);
    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh.p2.sM[r_off + g + 8][c_off + 2 * t + 8]);
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
      const int col = c_off + ni * 8 + g;
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh.p2.sMt[col][c_off + 2 * t]);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh.p2.sMt[col][c_off + 2 * t + 8]);
      mma_bf16(acc[ni], a0, a1, a2, a3, b0, b1);
    }
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
      const int cc = c_off + ni * 8 + 2 * t;
      sh.p2.sMt[cc    ][r_off + g    ] = __float2bfloat16_rn(acc[ni][0]);
      sh.p2.sMt[cc + 1][r_off + g    ] = __float2bfloat16_rn(acc[ni][1]);
      sh.p2.sMt[cc    ][r_off + g + 8] = __float2bfloat16_rn(acc[ni][2]);
      sh.p2.sMt[cc + 1][r_off + g + 8] = __float2bfloat16_rn(acc[ni][3]);
    }
  }
  __syncthreads();

  if (warp < 2) {
    const int r_off = warp ? 48 : 16, c_off = warp ? 32 : 0;
    float acc[2][4] = {};
    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh.p2.sM[r_off + g    ][r_off + 2 * t]);
    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh.p2.sM[r_off + g + 8][r_off + 2 * t]);
    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh.p2.sM[r_off + g    ][r_off + 2 * t + 8]);
    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh.p2.sM[r_off + g + 8][r_off + 2 * t + 8]);
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
      const int col = c_off + ni * 8 + g;
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh.p2.sMt[col][r_off + 2 * t]);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh.p2.sMt[col][r_off + 2 * t + 8]);
      mma_bf16(acc[ni], a0, a1, a2, a3, b0, b1);
    }
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
      const int cc = c_off + ni * 8 + 2 * t;
      const __nv_bfloat16 v0 = __float2bfloat16_rn(acc[ni][0]), v1 = __float2bfloat16_rn(acc[ni][1]);
      const __nv_bfloat16 v2 = __float2bfloat16_rn(acc[ni][2]), v3 = __float2bfloat16_rn(acc[ni][3]);
      sh.p2.sM[r_off + g    ][cc] = v0; sh.p2.sM[r_off + g    ][cc + 1] = v1;
      sh.p2.sM[r_off + g + 8][cc] = v2; sh.p2.sM[r_off + g + 8][cc + 1] = v3;
      sh.p2.sMt[cc    ][r_off + g    ] = v0; sh.p2.sMt[cc + 1][r_off + g    ] = v1;
      sh.p2.sMt[cc    ][r_off + g + 8] = v2; sh.p2.sMt[cc + 1][r_off + g + 8] = v3;
    }
  }
  __syncthreads();

  // Stage 3: 64x64 lower-left 32x32 block X_bot = X_32_63 @ (A_bot @ X_0_31)
  if (warp < 4) {
    const int r_off = 32 + (warp >> 1) * 16, c_off = (warp & 1) * 16;
    float acc[2][4] = {};
#pragma unroll
    for (int kk = 0; kk < 32; kk += 16) {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh.p2.sM[r_off + g    ][kk + 2 * t]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh.p2.sM[r_off + g + 8][kk + 2 * t]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh.p2.sM[r_off + g    ][kk + 2 * t + 8]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh.p2.sM[r_off + g + 8][kk + 2 * t + 8]);
#pragma unroll
      for (int ni = 0; ni < 2; ++ni) {
        const int col = c_off + ni * 8 + g;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh.p2.sMt[col][kk + 2 * t]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh.p2.sMt[col][kk + 2 * t + 8]);
        mma_bf16(acc[ni], a0, a1, a2, a3, b0, b1);
      }
    }
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
      const int cc = c_off + ni * 8 + 2 * t;
      sh.p2.sMt[cc    ][r_off + g    ] = __float2bfloat16_rn(acc[ni][0]);
      sh.p2.sMt[cc + 1][r_off + g    ] = __float2bfloat16_rn(acc[ni][1]);
      sh.p2.sMt[cc    ][r_off + g + 8] = __float2bfloat16_rn(acc[ni][2]);
      sh.p2.sMt[cc + 1][r_off + g + 8] = __float2bfloat16_rn(acc[ni][3]);
    }
  }
  __syncthreads();

  if (warp < 4) {
    const int r_off = 32 + (warp >> 1) * 16, c_off = (warp & 1) * 16;
    float acc[2][4] = {};
#pragma unroll
    for (int kk = 0; kk < 32; kk += 16) {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh.p2.sM[r_off + g    ][32 + kk + 2 * t]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh.p2.sM[r_off + g + 8][32 + kk + 2 * t]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh.p2.sM[r_off + g    ][32 + kk + 2 * t + 8]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh.p2.sM[r_off + g + 8][32 + kk + 2 * t + 8]);
#pragma unroll
      for (int ni = 0; ni < 2; ++ni) {
        const int col = c_off + ni * 8 + g;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh.p2.sMt[col][32 + kk + 2 * t]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh.p2.sMt[col][32 + kk + 2 * t + 8]);
        mma_bf16(acc[ni], a0, a1, a2, a3, b0, b1);
      }
    }
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
      const int cc = c_off + ni * 8 + 2 * t;
      sh.p2.sM[r_off + g    ][cc] = __float2bfloat16_rn(acc[ni][0]);
      sh.p2.sM[r_off + g    ][cc + 1] = __float2bfloat16_rn(acc[ni][1]);
      sh.p2.sM[r_off + g + 8][cc] = __float2bfloat16_rn(acc[ni][2]);
      sh.p2.sM[r_off + g + 8][cc + 1] = __float2bfloat16_rn(acc[ni][3]);
    }
  }
  __syncthreads();

  // Phase 2: BF16 Tensor-Core W = (I + M) @ kb and U = (I + M) @ vb (32 cols/pass, 8 warps = 4x2 tiles)!
  // Vectorized 128-bit loads/stores (4 threads/row x 64 rows = 256 threads -> 8 contiguous dims/thread!)
  const int wm = warp >> 1, wn = warp & 1;
  for (int d0 = 0; d0 < kDim; d0 += 32) {
    if (tid < 32) s_gl[tid] = (n > 0) ? GC[(size_t)(r0 + n - 1) * kRankCh + h * kDim + d0 + tid] : 0.f;
    __syncthreads();
    {
      const int i = tid >> 2, d8 = (tid & 3) << 3;
      if (i < n) {
        const size_t goff = (size_t)(r0 + i) * kRankCh + h * kDim + d0 + d8;
        const uint4 qr = *reinterpret_cast<const uint4*>(qc + goff);
        const uint4 kr = *reinterpret_cast<const uint4*>(kc + goff);
        const uint4 vr = *reinterpret_cast<const uint4*>(vc + goff);
        const float4 gf0 = *reinterpret_cast<const float4*>(GC + goff);
        const float4 gf1 = *reinterpret_cast<const float4*>(GC + goff + 4);
        const float gv[8] = {gf0.x, gf0.y, gf0.z, gf0.w, gf1.x, gf1.y, gf1.z, gf1.w};
        const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&qr);
        const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&kr);
        const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&vr);
        const float qi_s = qinv_s[i], ki_s = kinv_s[i], sb_i = sbeta[i];
        uint4 qe_out, kd_out;
        __nv_bfloat162* qep = reinterpret_cast<__nv_bfloat162*>(&qe_out);
        __nv_bfloat162* kdp = reinterpret_cast<__nv_bfloat162*>(&kd_out);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const float2 qf = __bfloat1622float2(qp[p]);
          const float2 kf = __bfloat1622float2(kp[p]);
          const float2 vf = __bfloat1622float2(vp[p]);
          const int dd0 = d8 + 2 * p, dd1 = dd0 + 1;
          const float gi0 = gv[2 * p], gi1 = gv[2 * p + 1];
          const float eg0 = __expf(gi0), eg1 = __expf(gi1);
          const float qn0 = qf.x * qi_s, qn1 = qf.y * qi_s;
          const float kn0 = kf.x * ki_s, kn1 = kf.y * ki_s;
          qep[p] = __floats2bfloat162_rn(qn0 * eg0, qn1 * eg1);
          kdp[p] = __floats2bfloat162_rn(kn0 * __expf(s_gl[dd0] - gi0), kn1 * __expf(s_gl[dd1] - gi1));
          sh.p2.kv.sKB_t[dd0][i] = __float2bfloat16_rn(kn0 * sb_i * eg0);
          sh.p2.kv.sKB_t[dd1][i] = __float2bfloat16_rn(kn1 * sb_i * eg1);
          sh.p2.kv.sVB_t[dd0][i] = __float2bfloat16_rn(vf.x * sb_i);
          sh.p2.kv.sVB_t[dd1][i] = __float2bfloat16_rn(vf.y * sb_i);
        }
        *reinterpret_cast<uint4*>(QE + goff) = qe_out;
        *reinterpret_cast<uint4*>(KD + goff) = kd_out;
      } else {
        const __nv_bfloat16 zb = __float2bfloat16_rn(0.f);
#pragma unroll
        for (int p = 0; p < 8; ++p) {
          sh.p2.kv.sKB_t[d8 + p][i] = zb;
          sh.p2.kv.sVB_t[d8 + p][i] = zb;
        }
      }
    }
    __syncthreads();

    float aw[2][4] = {}, au[2][4] = {};
#pragma unroll
    for (int kk = 0; kk < CH; kk += 16) {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh.p2.sM[wm * 16 + g    ][kk + 2 * t]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh.p2.sM[wm * 16 + g + 8][kk + 2 * t]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh.p2.sM[wm * 16 + g    ][kk + 2 * t + 8]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh.p2.sM[wm * 16 + g + 8][kk + 2 * t + 8]);
#pragma unroll
      for (int ni = 0; ni < 2; ++ni) {
        const int dcol = wn * 16 + ni * 8 + g;
        const uint32_t bw0 = *reinterpret_cast<const uint32_t*>(&sh.p2.kv.sKB_t[dcol][kk + 2 * t]);
        const uint32_t bw1 = *reinterpret_cast<const uint32_t*>(&sh.p2.kv.sKB_t[dcol][kk + 2 * t + 8]);
        const uint32_t bu0 = *reinterpret_cast<const uint32_t*>(&sh.p2.kv.sVB_t[dcol][kk + 2 * t]);
        const uint32_t bu1 = *reinterpret_cast<const uint32_t*>(&sh.p2.kv.sVB_t[dcol][kk + 2 * t + 8]);
        mma_bf16(aw[ni], a0, a1, a2, a3, bw0, bw1);
        mma_bf16(au[ni], a0, a1, a2, a3, bu0, bu1);
      }
    }
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
      const int r_0 = wm * 16 + g, r_1 = r_0 + 8;
      const int c_0 = d0 + wn * 16 + ni * 8 + 2 * t;
      if (r_0 < n) {
        const size_t goff = (size_t)(r0 + r_0) * kRankCh + h * kDim + c_0;
        *reinterpret_cast<__nv_bfloat162*>(W + goff) = __floats2bfloat162_rn(aw[ni][0], aw[ni][1]);
        *reinterpret_cast<__nv_bfloat162*>(U + goff) = __floats2bfloat162_rn(au[ni][0], au[ni][1]);
      }
      if (r_1 < n) {
        const size_t goff = (size_t)(r0 + r_1) * kRankCh + h * kDim + c_0;
        *reinterpret_cast<__nv_bfloat162*>(W + goff) = __floats2bfloat162_rn(aw[ni][2], aw[ni][3]);
        *reinterpret_cast<__nv_bfloat162*>(U + goff) = __floats2bfloat162_rn(au[ni][2], au[ni][3]);
      }
    }
    __syncthreads();
  }
}

// Ultra-fast Tensor-Core BF16 Inter-chunk WY Recurrence (VB=64, 32 CTAs, 256 threads, 87.5 KB dynamic SMEM)!
// Cuts DRAM reads of W, QE, KD, AQ by 4x vs VB=16 (1.88 GB -> 0.47 GB per layer)!
struct InterSmem {
  float sS[kDim][65];                    // 33,280 B
  __nv_bfloat16 sS_t[64][kDim + 8];      // 17,408 B
  __nv_bfloat16 sV_t[64][kChunk + 8];    //  9,216 B
  union {
    __nv_bfloat16 row[kChunk][kDim + 8];
    __nv_bfloat16 col[kDim][kChunk + 8];
  } sA;                                  // 18,432 B
  __nv_bfloat16 sAQ[kChunk][kChunk + 8]; //  9,216 B -> total 87,552 B <= 101,376 B!
};
static_assert(sizeof(InterSmem) <= 101376, "InterSmem exceeds 99 KB");

__global__ void __launch_bounds__(256, 1) k_kda_wy_inter_tc(
    const float* __restrict__ GC, const __nv_bfloat16* __restrict__ QE, const __nv_bfloat16* __restrict__ KD,
    const __nv_bfloat16* __restrict__ W, const __nv_bfloat16* __restrict__ U, const __nv_bfloat16* __restrict__ AQ,
    float* __restrict__ S_base, int slot, int T,
    __nv_bfloat16* __restrict__ o_raw) {
  constexpr int CH = kChunk, VB = 64;
  extern __shared__ __align__(16) uint8_t smem_raw[];
  InterSmem& sm = *reinterpret_cast<InterSmem*>(smem_raw);
  const int h = blockIdx.x, v0 = blockIdx.y * VB;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 1, wn = warp & 1;  // 4 row-warps (16 rows each) x 2 col-halves (32 cols each = 4 ni-tiles)
  const int g = lane >> 2, t = lane & 3;

  float* Sp = S_base + ((size_t)slot * kHeads + h) * kDim * kDim;
  for (int idx = tid; idx < kDim * VB; idx += 256) {
    const int k = idx / VB, v = idx % VB;
    const float val = Sp[(size_t)k * kDim + (v0 + v)];
    sm.sS[k][v] = val;
    sm.sS_t[v][k] = __float2bfloat16_rn(val);
  }
  __syncthreads();

  const int nchunks = (T + CH - 1) / CH;
  const int wrow = wm * 16;

  for (int c = 0; c < nchunks; ++c) {
    const int r0 = c * CH, n = min(CH, T - r0);

    // 1. Load BF16 W [64][128] (uint4 = 8 BF16s/thread -> 4 iterations!)
    for (int idx8 = tid; idx8 < CH * (kDim / 8); idx8 += 256) {
      const int i = idx8 >> 4, k8 = (idx8 & 15) << 3;
      *reinterpret_cast<uint4*>(&sm.sA.row[i][k8]) = (i < n)
          ? *reinterpret_cast<const uint4*>(W + (size_t)(r0 + i) * kRankCh + h * kDim + k8)
          : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();
    {
      float acc[4][4] = {};
      for (int kk = 0; kk < kDim; kk += 16) {
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.sA.row[wrow + g    ][kk + 2 * t]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.sA.row[wrow + g + 8][kk + 2 * t]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.sA.row[wrow + g    ][kk + 2 * t + 8]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.sA.row[wrow + g + 8][kk + 2 * t + 8]);
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.sS_t[wn * 32 + ni * 8 + g][kk + 2 * t]);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.sS_t[wn * 32 + ni * 8 + g][kk + 2 * t + 8]);
          mma_bf16(acc[ni], a0, a1, a2, a3, b0, b1);
        }
      }
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const int r_0 = wrow + g, r_1 = r_0 + 8, c_0 = wn * 32 + ni * 8 + 2 * t;
        if (r_0 < n) {
          const size_t uo = (size_t)(r0 + r_0) * kRankCh + h * kDim + v0 + c_0;
          const float2 uf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(U + uo));
          sm.sV_t[c_0    ][r_0] = __float2bfloat16_rn(uf.x - acc[ni][0]);
          sm.sV_t[c_0 + 1][r_0] = __float2bfloat16_rn(uf.y - acc[ni][1]);
        } else {
          sm.sV_t[c_0][r_0] = sm.sV_t[c_0 + 1][r_0] = __float2bfloat16_rn(0.f);
        }
        if (r_1 < n) {
          const size_t uo = (size_t)(r0 + r_1) * kRankCh + h * kDim + v0 + c_0;
          const float2 uf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(U + uo));
          sm.sV_t[c_0    ][r_1] = __float2bfloat16_rn(uf.x - acc[ni][2]);
          sm.sV_t[c_0 + 1][r_1] = __float2bfloat16_rn(uf.y - acc[ni][3]);
        } else {
          sm.sV_t[c_0][r_1] = sm.sV_t[c_0 + 1][r_1] = __float2bfloat16_rn(0.f);
        }
      }
    }
    __syncthreads();

    // 2. Load BF16 QE [64][128] and BF16 AQ [64][64] (uint4!)
    for (int idx8 = tid; idx8 < CH * (kDim / 8); idx8 += 256) {
      const int i = idx8 >> 4, k8 = (idx8 & 15) << 3;
      *reinterpret_cast<uint4*>(&sm.sA.row[i][k8]) = (i < n)
          ? *reinterpret_cast<const uint4*>(QE + (size_t)(r0 + i) * kRankCh + h * kDim + k8)
          : make_uint4(0u, 0u, 0u, 0u);
    }
    for (int idx8 = tid; idx8 < CH * (CH / 8); idx8 += 256) {
      const int i = idx8 >> 3, j8 = (idx8 & 7) << 3;
      *reinterpret_cast<uint4*>(&sm.sAQ[i][j8]) = (i < n)
          ? *reinterpret_cast<const uint4*>(AQ + ((size_t)(r0 + i) * kHeads + h) * CH + j8)
          : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();
    {
      float acc[4][4] = {};
      for (int kk = 0; kk < kDim; kk += 16) {
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.sA.row[wrow + g    ][kk + 2 * t]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.sA.row[wrow + g + 8][kk + 2 * t]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.sA.row[wrow + g    ][kk + 2 * t + 8]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.sA.row[wrow + g + 8][kk + 2 * t + 8]);
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.sS_t[wn * 32 + ni * 8 + g][kk + 2 * t]);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.sS_t[wn * 32 + ni * 8 + g][kk + 2 * t + 8]);
          mma_bf16(acc[ni], a0, a1, a2, a3, b0, b1);
        }
      }
      for (int kk = 0; kk < CH; kk += 16) {
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.sAQ[wrow + g    ][kk + 2 * t]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.sAQ[wrow + g + 8][kk + 2 * t]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.sAQ[wrow + g    ][kk + 2 * t + 8]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.sAQ[wrow + g + 8][kk + 2 * t + 8]);
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.sV_t[wn * 32 + ni * 8 + g][kk + 2 * t]);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.sV_t[wn * 32 + ni * 8 + g][kk + 2 * t + 8]);
          mma_bf16(acc[ni], a0, a1, a2, a3, b0, b1);
        }
      }
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const int r_0 = wrow + g, r_1 = r_0 + 8, c_0 = wn * 32 + ni * 8 + 2 * t;
        if (r_0 < n) {
          const size_t oo = (size_t)(r0 + r_0) * kRankCh + h * kDim + v0 + c_0;
          *reinterpret_cast<__nv_bfloat162*>(o_raw + oo) = __floats2bfloat162_rn(acc[ni][0], acc[ni][1]);
        }
        if (r_1 < n) {
          const size_t oo = (size_t)(r0 + r_1) * kRankCh + h * kDim + v0 + c_0;
          *reinterpret_cast<__nv_bfloat162*>(o_raw + oo) = __floats2bfloat162_rn(acc[ni][2], acc[ni][3]);
        }
      }
    }
    __syncthreads();

    // 3. Load BF16 KD [64][128] transposed into sm.sA.col[128][64]
    for (int idx8 = tid; idx8 < CH * (kDim / 8); idx8 += 256) {
      const int i = idx8 >> 4, k8 = (idx8 & 15) << 3;
      const uint4 raw = (i < n)
          ? *reinterpret_cast<const uint4*>(KD + (size_t)(r0 + i) * kRankCh + h * kDim + k8)
          : make_uint4(0u, 0u, 0u, 0u);
      const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
      for (int j = 0; j < 8; ++j) sm.sA.col[k8 + j][i] = p[j];
    }
    __syncthreads();
    for (int mi = 0; mi < 2; ++mi) {
      const int kbase = wm * 32 + mi * 16;
      const float g0 = __expf(GC[(size_t)(r0 + n - 1) * kRankCh + h * kDim + kbase + g]);
      const float g1 = __expf(GC[(size_t)(r0 + n - 1) * kRankCh + h * kDim + kbase + g + 8]);
      float acc[4][4] = {};
      for (int kk = 0; kk < CH; kk += 16) {
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.sA.col[kbase + g    ][kk + 2 * t]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.sA.col[kbase + g + 8][kk + 2 * t]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.sA.col[kbase + g    ][kk + 2 * t + 8]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.sA.col[kbase + g + 8][kk + 2 * t + 8]);
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.sV_t[wn * 32 + ni * 8 + g][kk + 2 * t]);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.sV_t[wn * 32 + ni * 8 + g][kk + 2 * t + 8]);
          mma_bf16(acc[ni], a0, a1, a2, a3, b0, b1);
        }
      }
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const int r_0 = kbase + g, r_1 = r_0 + 8, c_0 = wn * 32 + ni * 8 + 2 * t;
        const float v00 = fmaf(sm.sS[r_0][c_0    ], g0, acc[ni][0]);
        const float v01 = fmaf(sm.sS[r_0][c_0 + 1], g0, acc[ni][1]);
        const float v10 = fmaf(sm.sS[r_1][c_0    ], g1, acc[ni][2]);
        const float v11 = fmaf(sm.sS[r_1][c_0 + 1], g1, acc[ni][3]);
        sm.sS[r_0][c_0    ] = v00; sm.sS_t[c_0    ][r_0] = __float2bfloat16_rn(v00);
        sm.sS[r_0][c_0 + 1] = v01; sm.sS_t[c_0 + 1][r_0] = __float2bfloat16_rn(v01);
        sm.sS[r_1][c_0    ] = v10; sm.sS_t[c_0    ][r_1] = __float2bfloat16_rn(v10);
        sm.sS[r_1][c_0 + 1] = v11; sm.sS_t[c_0 + 1][r_1] = __float2bfloat16_rn(v11);
      }
    }
    __syncthreads();
  }

  for (int idx = tid; idx < kDim * VB; idx += 256) {
    const int k = idx / VB, v = idx % VB;
    Sp[(size_t)k * kDim + (v0 + v)] = sm.sS[k][v];
  }
}

// ---- Fused 34-layer KDA Speculative Commit & Rollback Replay Kernels ----
__global__ void __launch_bounds__(256) k_kda_copy_spec_all(
    const float* __restrict__ S_end, const float* __restrict__ conv_end,
    float* __restrict__ S_all, float* __restrict__ conv_all,
    size_t s_layer_stride, size_t c_layer_stride, int slot) {
  const int L = blockIdx.y;
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  constexpr int kSElems = kHeads * kDim * kDim;       // 262144
  constexpr int kCElems = 3 * kHist * kRankCh;        // 18432
  const int stride = gridDim.x * blockDim.x;
  const float* srcS = S_end + (size_t)L * kSElems;
  float* dstS = S_all + (size_t)L * s_layer_stride + (size_t)slot * kSElems;
  for (int i = tid; i < kSElems; i += stride) dstS[i] = srcS[i];
  const float* srcC = conv_end + (size_t)L * kCElems;
  float* dstC = conv_all + (size_t)L * c_layer_stride + (size_t)slot * kCElems;
  for (int i = tid; i < kCElems; i += stride) dstC[i] = srcC[i];
}

__global__ void __launch_bounds__(256) k_kda_replay_conv_all(
    const float* __restrict__ qp_all, const float* __restrict__ kp_all, const float* __restrict__ vp_all,
    float* __restrict__ conv_all, size_t c_layer_stride, int slot, int max_M, int accept_n) {
  const int L = blockIdx.y;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= 3 * kRankCh) return;
  const int stream = idx / kRankCh, ch = idx % kRankCh;
  const float* src_base = (stream == 0 ? qp_all : stream == 1 ? kp_all : vp_all) + (size_t)L * max_M * kRankCh;
  float* sb = conv_all + (size_t)L * c_layer_stride + ((size_t)slot * 3 + stream) * kHist * kRankCh;
  float h0 = sb[0 * kRankCh + ch], h1 = sb[1 * kRankCh + ch], h2 = sb[2 * kRankCh + ch];
  for (int m = 0; m < accept_n; ++m) {
    const float x = src_base[(size_t)m * kRankCh + ch];
    h0 = h1; h1 = h2; h2 = x;
  }
  sb[0 * kRankCh + ch] = h0; sb[1 * kRankCh + ch] = h1; sb[2 * kRankCh + ch] = h2;
}

__global__ void __launch_bounds__(256) k_kda_replay_S_all(
    const float* __restrict__ kc_all, const float* __restrict__ vc_all,
    const float* __restrict__ g_all, const float* __restrict__ b_all,
    float* __restrict__ S_all, size_t s_layer_stride, int slot, int max_M, int accept_n) {
  constexpr int VB = 32, KP = 8, KW = kDim / KP;
  const int h = blockIdx.x, v0 = blockIdx.y * VB, L = blockIdx.z;
  const int tid = threadIdx.x, kp = tid / VB, vi = tid % VB, k0 = kp * KW;

  __shared__ float sk[kDim], sg[kDim];
  __shared__ float red_k[KP][VB + 1], sv_delta[VB], knorm_sh[4];

  float* Sp = S_all + (size_t)L * s_layer_stride + ((size_t)slot * kHeads + h) * kDim * kDim;
  float Sreg[KW];
#pragma unroll
  for (int i = 0; i < KW; ++i) Sreg[i] = Sp[(size_t)(k0 + i) * kDim + (v0 + vi)];

  const float* kc = kc_all + (size_t)L * max_M * kRankCh;
  const float* vc = vc_all + (size_t)L * max_M * kRankCh;
  const float* g_log = g_all + (size_t)L * max_M * kRankCh;
  const float* b_out = b_all + (size_t)L * max_M * kHeads;

  for (int m = 0; m < accept_n; ++m) {
    if (tid < kDim) {
      const size_t off = (size_t)m * kRankCh + h * kDim + tid;
      const float kv = kc[off];
      sk[tid] = kv;
      sg[tid] = __expf(g_log[off]);
      float ks = kv * kv;
      for (int o = 16; o > 0; o >>= 1) ks += __shfl_xor_sync(0xffffffffu, ks, o);
      if ((tid & 31) == 0) knorm_sh[tid >> 5] = ks;
    }
    __syncthreads();
    if (tid < kDim) sk[tid] *= rsqrtf(knorm_sh[0] + knorm_sh[1] + knorm_sh[2] + knorm_sh[3] + kL2Eps);
    __syncthreads();

    float sk_part = 0.f;
#pragma unroll
    for (int i = 0; i < KW; ++i) {
      Sreg[i] *= sg[k0 + i];
      sk_part = fmaf(Sreg[i], sk[k0 + i], sk_part);
    }
    red_k[kp][vi] = sk_part;
    __syncthreads();
    if (kp == 0) {
      float sk_sum = 0.f;
#pragma unroll
      for (int p = 0; p < KP; ++p) sk_sum += red_k[p][vi];
      sv_delta[vi] = (vc[(size_t)m * kRankCh + h * kDim + (v0 + vi)] - sk_sum) * sigm(b_out[(size_t)m * kHeads + h]);
    }
    __syncthreads();
    const float dv = sv_delta[vi];
#pragma unroll
    for (int i = 0; i < KW; ++i) Sreg[i] = fmaf(sk[k0 + i], dv, Sreg[i]);
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < KW; ++i) Sp[(size_t)(k0 + i) * kDim + (v0 + vi)] = Sreg[i];
}

}  // namespace

void alloc_spec_buf(SpecBuf& sb, int n_layers, int max_M) {
  sb.n_layers = n_layers; sb.max_M = max_M;
  auto mal = [](float*& p, size_t n) { CUDA_CHECK(cudaMalloc(&p, n * sizeof(float))); };
  mal(sb.S_end,    (size_t)n_layers * kHeads * kDim * kDim);
  mal(sb.conv_end, (size_t)n_layers * 3 * kHist * kRankCh);
  mal(sb.qp,       (size_t)n_layers * max_M * kRankCh);
  mal(sb.kp,       (size_t)n_layers * max_M * kRankCh);
  mal(sb.vp,       (size_t)n_layers * max_M * kRankCh);
  mal(sb.kc,       (size_t)n_layers * max_M * kRankCh);
  mal(sb.vc,       (size_t)n_layers * max_M * kRankCh);
  mal(sb.g_log,    (size_t)n_layers * max_M * kRankCh);
  mal(sb.b_out,    (size_t)n_layers * max_M * kHeads);
}
void free_spec_buf(SpecBuf& sb) {
  float* ps[] = {sb.S_end, sb.conv_end, sb.qp, sb.kp, sb.vp, sb.kc, sb.vc, sb.g_log, sb.b_out};
  for (float* p : ps) if (p) cudaFree(p);
  sb = SpecBuf{};
}
void commit_spec(State& st, int slot, const SpecBuf& sb, int accept_n, int M, cudaStream_t stream) {
  if (accept_n <= 0) return;
  if (accept_n >= M) {
    k_kda_copy_spec_all<<<dim3(16, st.n_layers), 256, 0, stream>>>(
        sb.S_end, sb.conv_end, st.S, st.conv, st.s_layer_stride(), st.c_layer_stride(), slot);
  } else {
    k_kda_replay_conv_all<<<dim3((3 * kRankCh + 255) / 256, st.n_layers), 256, 0, stream>>>(
        sb.qp, sb.kp, sb.vp, st.conv, st.c_layer_stride(), slot, sb.max_M, accept_n);
    k_kda_replay_S_all<<<dim3(kHeads, 4, st.n_layers), 256, 0, stream>>>(
        sb.kc, sb.vc, sb.g_log, sb.b_out, st.S, st.s_layer_stride(), slot, sb.max_M, accept_n);
  }
}

void alloc_state(State& st, int n_layers, int slots) {
  st.n_layers = n_layers; st.slots = slots;
  CUDA_CHECK(cudaMalloc(&st.S, (size_t)n_layers * st.s_layer_stride() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&st.conv, (size_t)n_layers * st.c_layer_stride() * sizeof(float)));
  CUDA_CHECK(cudaMemset(st.S, 0, (size_t)n_layers * st.s_layer_stride() * sizeof(float)));
  CUDA_CHECK(cudaMemset(st.conv, 0, (size_t)n_layers * st.c_layer_stride() * sizeof(float)));
}
void free_state(State& st) {
  if (st.S) cudaFree(st.S);
  if (st.conv) cudaFree(st.conv);
  st = State{};
}
void zero_state(State& st, int layer, int slot, cudaStream_t stream) {
  CUDA_CHECK(cudaMemsetAsync(st.S + (size_t)layer * st.s_layer_stride() + (size_t)slot * kHeads * kDim * kDim,
                             0, (size_t)kHeads * kDim * kDim * sizeof(float), stream));
  CUDA_CHECK(cudaMemsetAsync(st.conv + (size_t)layer * st.c_layer_stride() + (size_t)slot * 3 * kHist * kRankCh,
                             0, (size_t)3 * kHist * kRankCh * sizeof(float), stream));
}
void alloc_scratch(Scratch& sc, int max_rows) {
  sc.max_rows = max_rows;
  auto mal = [](float*& p, size_t n) { CUDA_CHECK(cudaMalloc(&p, n * sizeof(float))); };
  mal(sc.q_proj, (size_t)max_rows * kRankCh);
  mal(sc.k_proj, (size_t)max_rows * kRankCh);
  mal(sc.v_proj, (size_t)max_rows * kRankCh);
  mal(sc.fa_out, (size_t)max_rows * kGateRank);
  mal(sc.ga_out, (size_t)max_rows * kGateRank);
  mal(sc.b_out,  (size_t)max_rows * kHeads);
  mal(sc.q_conv, (size_t)max_rows * kRankCh);
  mal(sc.k_conv, (size_t)max_rows * kRankCh);
  mal(sc.v_conv, (size_t)max_rows * kRankCh);
  mal(sc.g_log,  (size_t)max_rows * kRankCh);
  mal(sc.z_gate, (size_t)max_rows * kRankCh);
  mal(sc.o_raw,  (size_t)max_rows * kRankCh);
  CUDA_CHECK(cudaMalloc(&sc.o_normed, (size_t)max_rows * kRankCh * sizeof(__nv_bfloat16)));
  mal(sc.gc, (size_t)max_rows * kRankCh);
  mal(sc.qe, (size_t)max_rows * kRankCh);
  mal(sc.kd, (size_t)max_rows * kRankCh);
  mal(sc.W,  (size_t)max_rows * kRankCh);
  mal(sc.U,  (size_t)max_rows * kRankCh);
  mal(sc.AQ, (size_t)max_rows * kHeads * kChunk);
}
void free_scratch(Scratch& sc) {
  float* ps[] = {sc.q_proj, sc.k_proj, sc.v_proj, sc.fa_out, sc.ga_out, sc.b_out,
                 sc.q_conv, sc.k_conv, sc.v_conv, sc.g_log, sc.z_gate, sc.o_raw,
                 sc.gc, sc.qe, sc.kd, sc.W, sc.U, sc.AQ};
  for (float* p : ps) if (p) cudaFree(p);
  if (sc.o_normed) cudaFree(sc.o_normed);
  sc = Scratch{};
}
void pack_bf16_tiled(const uint16_t* src, int N, int K, uint8_t* dst) {
  const int nchunks = K / 64;
  for (int n8 = 0; n8 < N / 8; ++n8)
    for (int c = 0; c < nchunks; ++c) {
      uint8_t* blk = dst + ((size_t)n8 * nchunks + c) * 1024;
      for (int lane = 0; lane < 32; ++lane) {
        const int g = lane >> 2, t = lane & 3;
        const uint16_t* row = src + (size_t)(8 * n8 + g) * K + 64 * c + 16 * t;
        std::memcpy(blk + 16 * lane, row, 16);
        std::memcpy(blk + 512 + 16 * lane, row + 8, 16);
      }
    }
}
static inline float bf16_bits_to_f32(uint16_t b) {
  uint32_t u = (uint32_t)b << 16; float f; std::memcpy(&f, &u, 4); return f;
}
void quant_pack_fp8_b128(const uint16_t* src, int N, int K, uint8_t* dst_q, float* dst_s) {
  const int nblk = N / 128, kblk = K / 128;
  std::vector<uint8_t> qrow((size_t)N * K);
  for (int nb = 0; nb < nblk; ++nb)
    for (int kb = 0; kb < kblk; ++kb) {
      float amax = 0.f;
      for (int r = 0; r < 128; ++r) {
        const uint16_t* rp = src + (size_t)(128 * nb + r) * K + 128 * kb;
        for (int c = 0; c < 128; ++c) amax = std::max(amax, std::fabs(bf16_bits_to_f32(rp[c])));
      }
      const float sc = amax > 0.f ? (amax / 448.0f) : 1.0f;
      const float inv = amax > 0.f ? (448.0f / amax) : 0.0f;
      dst_s[(size_t)nb * kblk + kb] = sc;
      for (int r = 0; r < 128; ++r) {
        const uint16_t* rp = src + (size_t)(128 * nb + r) * K + 128 * kb;
        uint8_t* qp = qrow.data() + (size_t)(128 * nb + r) * K + 128 * kb;
        for (int c = 0; c < 128; ++c) {
          __nv_fp8_e4m3 v(bf16_bits_to_f32(rp[c]) * inv);
          std::memcpy(qp + c, &v, 1);
        }
      }
    }
  const int nchunks = K / 64;
  for (int n8 = 0; n8 < N / 8; ++n8)
    for (int c = 0; c < nchunks; ++c) {
      uint8_t* blk = dst_q + ((size_t)n8 * nchunks + c) * 512;
      for (int lane = 0; lane < 32; ++lane) {
        const int g = lane >> 2, t = lane & 3;
        std::memcpy(blk + 16 * lane, qrow.data() + (size_t)(8 * n8 + g) * K + 64 * c + 16 * t, 16);
      }
    }
}

void quant_pack_fp8_row(const uint16_t* src, int N, int K, uint8_t* dst_q, float* dst_s) {
  std::vector<uint8_t> qrow((size_t)N * K);
  for (int r = 0; r < N; ++r) {
    const uint16_t* rp = src + (size_t)r * K;
    float amax = 0.f;
    for (int c = 0; c < K; ++c) amax = std::max(amax, std::fabs(bf16_bits_to_f32(rp[c])));
    const float sc = amax > 0.f ? (amax / 448.0f) : 1.0f;
    const float inv = amax > 0.f ? (448.0f / amax) : 0.0f;
    dst_s[r] = sc;
    uint8_t* qp = qrow.data() + (size_t)r * K;
    for (int c = 0; c < K; ++c) {
      __nv_fp8_e4m3 v(bf16_bits_to_f32(rp[c]) * inv);
      std::memcpy(qp + c, &v, 1);
    }
  }
  const int nchunks = K / 64;
  for (int n8 = 0; n8 < N / 8; ++n8)
    for (int c = 0; c < nchunks; ++c) {
      uint8_t* blk = dst_q + ((size_t)n8 * nchunks + c) * 512;
      for (int lane = 0; lane < 32; ++lane) {
        const int g = lane >> 2, t = lane & 3;
        std::memcpy(blk + 16 * lane, qrow.data() + (size_t)(8 * n8 + g) * K + 64 * c + 16 * t, 16);
      }
    }
}

static inline uint8_t quant_e2m1_nib(float x) {
  static constexpr float kLevels[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  static constexpr float kMids[7]   = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f};
  const uint8_t sgn = (x < 0.f) ? 8u : 0u;
  const float ax = std::fabs(x);
  uint8_t mag = 0;
  for (int i = 0; i < 7; ++i) if (ax > kMids[i]) mag = (uint8_t)(i + 1);
  (void)kLevels;
  return sgn | mag;
}

void quant_pack_nvfp4_b16(const uint16_t* src, int N, int K, uint8_t* dst_q, float* out_scale2) {
  float gamax = 0.f;
  const size_t tot = (size_t)N * K;
  for (size_t i = 0; i < tot; ++i) gamax = std::max(gamax, std::fabs(bf16_bits_to_f32(src[i])));
  const float scale2 = gamax > 0.f ? (gamax / (448.0f * 6.0f)) : 1.0f;
  *out_scale2 = scale2;

  const int nchunks = K / 64;
  for (int n8 = 0; n8 < N / 8; ++n8) {
    for (int c = 0; c < nchunks; ++c) {
      uint8_t* blk = dst_q + ((size_t)n8 * nchunks + c) * 288;
      for (int lane = 0; lane < 32; ++lane) {
        const int g = lane >> 2, t = lane & 3;
        const uint16_t* rp = src + (size_t)(8 * n8 + g) * K + 64 * c + 16 * t;
        float vals[16], bmax = 0.f;
        for (int i = 0; i < 16; ++i) {
          vals[i] = bf16_bits_to_f32(rp[i]);
          bmax = std::max(bmax, std::fabs(vals[i]));
        }
        const float s_raw = (scale2 > 0.f) ? (bmax / (6.0f * scale2)) : 0.f;
        __nv_fp8_e4m3 sc_fp8(s_raw);
        uint8_t sc_byte = 0;
        std::memcpy(&sc_byte, &sc_fp8, 1);
        blk[256 + lane] = sc_byte;
        const float eff = (float)sc_fp8 * scale2;
        const float inv = eff > 0.f ? (1.0f / eff) : 0.f;
        uint8_t* out8 = blk + 8 * lane;
        for (int i = 0; i < 8; ++i) {
          const uint8_t lo = quant_e2m1_nib(vals[2 * i] * inv);
          const uint8_t hi = quant_e2m1_nib(vals[2 * i + 1] * inv);
          out8[i] = (uint8_t)(lo | (hi << 4));
        }
      }
    }
  }
}

void decode(const LayerW& w, State& st, int layer, Scratch& sc,
            const __nv_bfloat16* x, const int* row_slot, int M,
            float* y_partial, cudaStream_t stream, SpecBuf* spec) {
  const size_t off_ch = spec ? ((size_t)layer * spec->max_M * kRankCh) : 0;
  const size_t off_h  = spec ? ((size_t)layer * spec->max_M * kHeads) : 0;
  float* qp_buf = spec ? (spec->qp    + off_ch) : sc.q_proj;
  float* kp_buf = spec ? (spec->kp    + off_ch) : sc.k_proj;
  float* vp_buf = spec ? (spec->vp    + off_ch) : sc.v_proj;
  float* kc_buf = spec ? (spec->kc    + off_ch) : sc.k_conv;
  float* vc_buf = spec ? (spec->vc    + off_ch) : sc.v_conv;
  float* gl_buf = spec ? (spec->g_log + off_ch) : sc.g_log;
  float* bo_buf = spec ? (spec->b_out + off_h)  : sc.b_out;

  GemvSeg in_segs[6] = {
      {w.q.w, w.q.s, qp_buf, kRankCh, kRankCh, 0, w.q.fmt, w.q.scale2},
      {w.k.w, w.k.s, kp_buf, kRankCh, kRankCh, 0, w.k.fmt, w.k.scale2},
      {w.v.w, w.v.s, vp_buf, kRankCh, kRankCh, 0, w.v.fmt, w.v.scale2},
      {w.fa.w, w.fa.s, sc.fa_out, kGateRank, kGateRank, 0, w.fa.fmt, w.fa.scale2},
      {w.ga.w, w.ga.s, sc.ga_out, kGateRank, kGateRank, 0, w.ga.fmt, w.ga.scale2},
      {w.b.w, w.b.s, bo_buf, kHeads, kHeads, 0, w.b.fmt, w.b.scale2},
  };
  launch_linear_multi(x, M, kH, in_segs, 6, stream);

  float* conv_l = st.conv + (size_t)layer * st.c_layer_stride();
  float* S_l = st.S + (size_t)layer * st.s_layer_stride();
  float* conv_end_l = spec ? (spec->conv_end + (size_t)layer * 3 * kHist * kRankCh) : nullptr;
  float* S_end_l    = spec ? (spec->S_end    + (size_t)layer * kHeads * kDim * kDim) : nullptr;

  k_kda_conv_decode<<<(3 * kRankCh + 255) / 256, 256, 0, stream>>>(
      qp_buf, kp_buf, vp_buf, w.conv_q, w.conv_k, w.conv_v,
      conv_l, row_slot, M, sc.q_conv, kc_buf, vc_buf, conv_end_l);

  k_kda_gz<<<dim3(kRankCh / 256, M), 256, 0, stream>>>(
      sc.fa_out, sc.ga_out, w.fb, w.gb, w.A_log, w.dt_bias, M, gl_buf, sc.z_gate);

  k_kda_step_decode<<<dim3(kHeads, 4), 256, 0, stream>>>(
      sc.q_conv, kc_buf, vc_buf, gl_buf, bo_buf, S_l, row_slot, M, sc.o_raw, S_end_l);

  k_kda_out<<<dim3(kHeads, M), 128, 0, stream>>>(sc.o_raw, sc.z_gate, w.o_norm, M, sc.o_normed);

  GemvSeg o_seg = {w.o.w, w.o.s, y_partial, kH, kH, 0, w.o.fmt, w.o.scale2};
  launch_linear_multi(sc.o_normed, M, kRankCh, &o_seg, 1, stream);
}

__global__ void __launch_bounds__(256) k_cast_f32_to_bf16_kda(
    const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n4) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n4) return;
  const float4 v = reinterpret_cast<const float4*>(src)[i];
  uint2 pk;
  reinterpret_cast<__nv_bfloat162*>(&pk)[0] = __floats2bfloat162_rn(v.x, v.y);
  reinterpret_cast<__nv_bfloat162*>(&pk)[1] = __floats2bfloat162_rn(v.z, v.w);
  reinterpret_cast<uint2*>(dst)[i] = pk;
}

void prefill(const LayerW& w, State& st, int layer, int slot, Scratch& sc,
             const __nv_bfloat16* x, int T,
             float* y_partial, cudaStream_t stream,
             const uint8_t* x_nib_in, const uint8_t* x_sf_in,
             __nv_bfloat16* y_partial_bf16) {
  auto* qp_b = reinterpret_cast<__nv_bfloat16*>(sc.q_proj);
  auto* kp_b = reinterpret_cast<__nv_bfloat16*>(sc.k_proj);
  auto* vp_b = reinterpret_cast<__nv_bfloat16*>(sc.v_proj);
  auto* qc_b = reinterpret_cast<__nv_bfloat16*>(sc.q_conv);
  auto* kc_b = reinterpret_cast<__nv_bfloat16*>(sc.k_conv);
  auto* vc_b = reinterpret_cast<__nv_bfloat16*>(sc.v_conv);
  auto* zg_b = reinterpret_cast<__nv_bfloat16*>(sc.z_gate);
  auto* qe_b = reinterpret_cast<__nv_bfloat16*>(sc.qe);
  auto* kd_b = reinterpret_cast<__nv_bfloat16*>(sc.kd);
  auto* W_b  = reinterpret_cast<__nv_bfloat16*>(sc.W);
  auto* U_b  = reinterpret_cast<__nv_bfloat16*>(sc.U);
  auto* AQ_b = reinterpret_cast<__nv_bfloat16*>(sc.AQ);
  auto* or_b = reinterpret_cast<__nv_bfloat16*>(sc.o_raw);

  const __nv_bfloat16* qp_src = qp_b;
  const __nv_bfloat16* kp_src = kp_b;
  const __nv_bfloat16* vp_src = vp_b;

  const bool fast_nvf4 = (T >= 64 && w.q.fmt == kDenseNVFP4 && w.k.fmt == kDenseNVFP4 &&
                          w.v.fmt == kDenseNVFP4 && w.fa.fmt == kDenseBF16 &&
                          w.ga.fmt == kDenseBF16 && w.b.fmt == kDenseBF16);
  if (fast_nvf4) {
    const uint8_t* xn = x_nib_in;
    const uint8_t* xs = x_sf_in;
    if (!xn || !xs) {
      uint8_t *wn = nullptr, *ws = nullptr;
      const size_t ngrp = (size_t)T * (kH >> 4);
      ensure_nvf4_act_ws((size_t)T * (kH >> 1), ngrp, wn, ws);
      k_quant_bf16_to_nvf4<<<(unsigned)((ngrp + 255) / 256), 256, 0, stream>>>(x, T, kH, wn, ws);
      xn = wn; xs = ws;
    }
    const int gm = T >= 512 ? 8 : 0;
    dim3 grid_qkv((kRankCh + 127) / 128, (T + 127) / 128);
    constexpr int smem_nvf4 = 3 * (128 * 32 + 128 * 4 + 16 * 288);
    k_gemm_prefill_nvf4<true><<<grid_qkv, 256, smem_nvf4, stream>>>(xn, xs, T, kH, w.q.w, kRankCh, qp_b, kRankCh, gm, w.q.scale2);
    k_gemm_prefill_nvf4<true><<<grid_qkv, 256, smem_nvf4, stream>>>(xn, xs, T, kH, w.k.w, kRankCh, kp_b, kRankCh, gm, w.k.scale2);
    k_gemm_prefill_nvf4<true><<<grid_qkv, 256, smem_nvf4, stream>>>(xn, xs, T, kH, w.v.w, kRankCh, vp_b, kRankCh, gm, w.v.scale2);

    // Fused 1-launch 3-stage cp.async fa[128] + ga[128] + b[16]!
    Bf16Nvf4Args fg{};
    fg.X_nib = xn; fg.X_sf = xs; fg.M = T; fg.K = kH; fg.n_out = 3;
    fg.out[0] = {w.fa.w, sc.fa_out, kGateRank, kGateRank};
    fg.out[1] = {w.ga.w, sc.ga_out, kGateRank, kGateRank};
    fg.out[2] = {w.b.w,  sc.b_out,  kHeads,    kHeads};
    launch_bf16w_nvf4in(fg, stream);
  } else {
    // Fallback for small T (<64) or BF16/FP8 unit tests (bench_kda_layer0 BF16 weights!)
    GemvSeg in_segs[6] = {
        {w.q.w, w.q.s, sc.q_proj, kRankCh, kRankCh, 0, w.q.fmt, w.q.scale2},
        {w.k.w, w.k.s, sc.k_proj, kRankCh, kRankCh, 0, w.k.fmt, w.k.scale2},
        {w.v.w, w.v.s, sc.v_proj, kRankCh, kRankCh, 0, w.v.fmt, w.v.scale2},
        {w.fa.w, w.fa.s, sc.fa_out, kGateRank, kGateRank, 0, w.fa.fmt, w.fa.scale2},
        {w.ga.w, w.ga.s, sc.ga_out, kGateRank, kGateRank, 0, w.ga.fmt, w.ga.scale2},
        {w.b.w, w.b.s, sc.b_out, kHeads, kHeads, 0, w.b.fmt, w.b.scale2},
    };
    launch_linear_multi(x, T, kH, in_segs, 6, stream);
    const size_t n4 = ((size_t)T * kRankCh) >> 2;
    const unsigned g4 = (unsigned)((n4 + 255) / 256);
    k_cast_f32_to_bf16_kda<<<g4, 256, 0, stream>>>(sc.q_proj, qe_b, n4);
    k_cast_f32_to_bf16_kda<<<g4, 256, 0, stream>>>(sc.k_proj, kd_b, n4);
    k_cast_f32_to_bf16_kda<<<g4, 256, 0, stream>>>(sc.v_proj, W_b, n4);
    qp_src = qe_b; kp_src = kd_b; vp_src = W_b;
  }

  float* conv_l = st.conv + (size_t)layer * st.c_layer_stride();
  float* S_l = st.S + (size_t)layer * st.s_layer_stride();

  k_kda_conv_pf<<<dim3((3 * (kRankCh / 8) + 255) / 256, (T + 15) / 16), 256, 0, stream>>>(
      qp_src, kp_src, vp_src, w.conv_q, w.conv_k, w.conv_v,
      conv_l, slot, T, qc_b, kc_b, vc_b);
  k_kda_conv_end_pf<<<(3 * kRankCh + 255) / 256, 256, 0, stream>>>(
      qp_src, kp_src, vp_src, conv_l, slot, T);

  k_kda_gz_pf<<<dim3(kRankCh / 64, (T + 63) / 64, 2), 128, 0, stream>>>(
      sc.fa_out, sc.ga_out, w.fb, w.gb, w.A_log, w.dt_bias, T, sc.g_log, zg_b);

  const int nchunks = (T + kChunk - 1) / kChunk;
  k_kda_wy_intra<<<dim3(kHeads, nchunks), 256, 0, stream>>>(
      qc_b, kc_b, vc_b, sc.g_log, sc.b_out, T,
      sc.gc, qe_b, kd_b, W_b, U_b, AQ_b);

  static bool inter_smem_set = false;
  if (!inter_smem_set) {
    CUDA_CHECK(cudaFuncSetAttribute(k_kda_wy_inter_tc, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(InterSmem)));
    inter_smem_set = true;
  }
  k_kda_wy_inter_tc<<<dim3(kHeads, 2), 256, sizeof(InterSmem), stream>>>(
      sc.gc, qe_b, kd_b, W_b, U_b, AQ_b, S_l, slot, T, or_b);

  if (T >= 64 && w.o.fmt == kDenseNVFP4) {
    uint8_t *on = nullptr, *os = nullptr;
    ensure_nvf4_act_ws((size_t)T * (kRankCh >> 1), (size_t)T * (kRankCh >> 4), on, os);
    k_kda_out_nvf4_bf16<<<dim3(kHeads, T), 128, 0, stream>>>(or_b, zg_b, w.o_norm, T, on, os);
    const int gm = T >= 512 ? 8 : 0;
    dim3 grid_o((kH + 127) / 128, (T + 127) / 128);
    constexpr int smem_nvf4 = 3 * (128 * 32 + 128 * 4 + 16 * 288);
    const float sc_o = w.o.scale2 * (1.0f / 16.0f);
    if (y_partial_bf16) {
      k_gemm_prefill_nvf4<true><<<grid_o, 256, smem_nvf4, stream>>>(on, os, T, kRankCh, w.o.w, kH, y_partial_bf16, kH, gm, sc_o);
    } else {
      k_gemm_prefill_nvf4<false><<<grid_o, 256, smem_nvf4, stream>>>(on, os, T, kRankCh, w.o.w, kH, y_partial, kH, gm, sc_o);
    }
  } else {
    k_kda_out_bf16<<<dim3(kHeads, T), 128, 0, stream>>>(or_b, zg_b, w.o_norm, T, sc.o_normed);
    GemvSeg o_seg = {w.o.w, w.o.s, y_partial, kH, kH, 0, w.o.fmt, w.o.scale2};
    launch_linear_multi(sc.o_normed, T, kRankCh, &o_seg, 1, stream);
  }
}

void linear_mat(const Mat& w, const __nv_bfloat16* x, int M, float* y, int ldy, cudaStream_t stream) {
  GemvSeg seg{w.w, w.s, y, w.N, ldy, 0, w.fmt, w.scale2};
  launch_linear_multi(x, M, w.K, &seg, 1, stream);
}
void linear_mat_bf16_out(const Mat& w, const __nv_bfloat16* x, int M, __nv_bfloat16* y, int ldy, cudaStream_t stream) {
  if (M >= 64 && (w.K % 64) == 0 && w.fmt == kDenseNVFP4) {
    ensure_gemm_smem();
    uint8_t *x_nib = nullptr, *x_sf = nullptr;
    const size_t ngrp = (size_t)M * (w.K >> 4);
    ensure_nvf4_act_ws((size_t)M * (w.K >> 1), ngrp, x_nib, x_sf);
    k_quant_bf16_to_nvf4<<<(unsigned)((ngrp + 255) / 256), 256, 0, stream>>>(x, M, w.K, x_nib, x_sf);
    const int gm = M >= 512 ? 8 : 0;
    dim3 grid((w.N + 127) / 128, (M + 127) / 128);
    k_gemm_prefill_nvf4<true><<<grid, 256, 3 * (128 * 32 + 128 * 4 + 16 * 288), stream>>>(
        x_nib, x_sf, M, w.K, w.w, w.N, y, ldy, gm, w.scale2);
  } else {
    die("linear_mat_bf16_out: unsupported M=%d fmt=%u K=%d", M, (unsigned)w.fmt, w.K);
  }
}
void linear_mat_nvf4_in(const Mat& w, const uint8_t* x_nib, const uint8_t* x_sf, int M, float* y, int ldy, cudaStream_t stream) {
  const int gm = M >= 512 ? 8 : 0;
  if (w.fmt == kDenseNVFP4) {
    dim3 grid((w.N + 127) / 128, (M + 127) / 128);
    k_gemm_prefill_nvf4<false><<<grid, 256, 3 * (128 * 32 + 128 * 4 + 16 * 288), stream>>>(
        x_nib, x_sf, M, w.K, w.w, w.N, y, ldy, gm, w.scale2);
  } else if (w.fmt == kDenseBF16 && w.N <= 1536) {
    Bf16Nvf4Args fg{};
    fg.X_nib = x_nib; fg.X_sf = x_sf; fg.M = M; fg.K = w.K; fg.n_out = 1;
    fg.out[0] = {w.w, y, w.N, ldy};
    launch_bf16w_nvf4in(fg, stream);
  } else {
    die("linear_mat_nvf4_in: unsupported fmt %u N=%d", (unsigned)w.fmt, w.N);
  }
}
void linear_batch(const __nv_bfloat16* x, int M, int K, const LinearBatchItem* items, int n, cudaStream_t stream) {
  GemvSeg segs[8];
  for (int i = 0; i < n; ++i)
    segs[i] = {items[i].w.w, items[i].w.s, items[i].y, items[i].w.N, items[i].ldy, 0, items[i].w.fmt, items[i].w.scale2, items[i].y_bf16};
  launch_linear_multi(x, M, K, segs, n, stream);
}
void linear_batch_nvf4_in(const uint8_t* x_nib, const uint8_t* x_sf, int M, int K, const LinearBatchItem* items, int n, cudaStream_t stream) {
  const int gm = M >= 512 ? 8 : 0;
  constexpr int smem_nvf4 = 3 * (128 * 32 + 128 * 4 + 16 * 288);
  Bf16Nvf4Args fg{};
  fg.X_nib = x_nib; fg.X_sf = x_sf; fg.M = M; fg.K = K;
  int bf_c128 = 0;
  auto flush_bf = [&]() {
    if (fg.n_out > 0) {
      launch_bf16w_nvf4in(fg, stream);
      fg.n_out = 0;
      bf_c128 = 0;
    }
  };
  for (int i = 0; i < n; ++i) {
    if (items[i].w.fmt == kDenseNVFP4) {
      dim3 grid((items[i].w.N + 127) / 128, (M + 127) / 128);
      k_gemm_prefill_nvf4<false><<<grid, 256, smem_nvf4, stream>>>(
          x_nib, x_sf, M, K, items[i].w.w, items[i].w.N, items[i].y, items[i].ldy, gm, items[i].w.scale2);
    } else if (items[i].w.fmt == kDenseBF16) {
      const int nc = (items[i].w.N + 127) / 128;
      if (fg.n_out >= 4 || bf_c128 + nc > 12) flush_bf();
      fg.out[fg.n_out++] = {items[i].w.w, items[i].y, items[i].w.N, items[i].ldy};
      bf_c128 += nc;
    } else {
      linear_mat_nvf4_in(items[i].w, x_nib, x_sf, M, items[i].y, items[i].ldy, stream);
    }
  }
  flush_bf();
}
void quant_bf16_to_nvf4(const __nv_bfloat16* x, int M, int K, uint8_t* x_nib, uint8_t* x_sf, cudaStream_t stream) {
  const size_t ngrp = (size_t)M * (K >> 4);
  k_quant_bf16_to_nvf4<<<(unsigned)((ngrp + 255) / 256), 256, 0, stream>>>(x, M, K, x_nib, x_sf);
}
void dequant_nvf4_to_bf16(const uint8_t* x_nib, const uint8_t* x_sf, int M, int K, __nv_bfloat16* x, cudaStream_t stream) {
  const size_t ngrp = (size_t)M * (K >> 4);
  k_dequant_nvf4_to_bf16<<<(unsigned)((ngrp + 255) / 256), 256, 0, stream>>>(x_nib, x_sf, M, K, x);
}
void prewarm_scratch(int max_rows, cudaStream_t stream) {
  ensure_gemm_smem();
  uint8_t *xn = nullptr, *xs = nullptr, *xf = nullptr;
  float* xfs = nullptr;
  ensure_nvf4_act_ws((size_t)max_rows * (kH >> 1), (size_t)max_rows * (kH >> 4), xn, xs);
  ensure_fp8_act_ws((size_t)max_rows * kH, (size_t)max_rows, xf, xfs);
  CUDA_CHECK(cudaMemsetAsync(xn, 0, (size_t)max_rows * (kH >> 1), stream));
  CUDA_CHECK(cudaMemsetAsync(xf, 0, (size_t)max_rows * kH, stream));
}

}  // namespace kda
