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

__device__ __forceinline__ uint32_t f32_to_tf32(float x) {
  uint32_t r;
  asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ void mma_tf32(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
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

// Native SM121a NVFP4 x NVFP4 block-scaled Tensor-Core Prefill GEMM (BM=128, BN=128, BK=64, 3 stages = 27.6 KB SMEM).
// Reads NVFP4_B16 weights directly with ZERO dequantization and ZERO shuffles at 4x BF16 MMA throughput!
__global__ void __launch_bounds__(256) k_gemm_prefill_nvf4(
    const uint8_t* __restrict__ X_nib, const uint8_t* __restrict__ X_sf, int M, int K,
    const uint8_t* __restrict__ W, int N, float* __restrict__ Y, int ldy, int gm, float scale2) {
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
        if (r0 < M) {
          Y[(size_t)r0 * ldy + c0]     = acc[mi][ni][0] * scale2;
          Y[(size_t)r0 * ldy + c0 + 1] = acc[mi][ni][1] * scale2;
        }
        if (r1 < M) {
          Y[(size_t)r1 * ldy + c0]     = acc[mi][ni][2] * scale2;
          Y[(size_t)r1 * ldy + c0 + 1] = acc[mi][ni][3] * scale2;
        }
      }
    }
  }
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
    done = true;
  }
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
    bool has_nvf4 = false;
    if (M >= 64 && (K % 64) == 0) {
      for (int i = 0; i < nseg; ++i) if (segs[i].N >= 8 && segs[i].fmt == kDenseNVFP4) { has_nvf4 = true; break; }
    }
    if (has_nvf4) {
      const size_t ngrp = (size_t)M * (K >> 4);
      ensure_nvf4_act_ws((size_t)M * (K >> 1), ngrp, x_nib, x_sf);
      k_quant_bf16_to_nvf4<<<(unsigned)((ngrp + 255) / 256), 256, 0, st>>>(x, M, K, x_nib, x_sf);
    }
    for (int i = 0; i < nseg; ++i) {
      if (segs[i].N >= 8) {
        const int gm = M >= 512 ? 8 : 0;
        if (segs[i].fmt == kDenseNVFP4 && has_nvf4) {
          dim3 grid((segs[i].N + 127) / 128, (M + 127) / 128);
          k_gemm_prefill_nvf4<<<grid, 256, 3 * (128 * 32 + 128 * 4 + 16 * 288), st>>>(
              x_nib, x_sf, M, K, segs[i].w, segs[i].N, segs[i].y, segs[i].ldy, gm, segs[i].scale2);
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

// Tiled 64x64 f_b / g_b prefill kernel (16x faster than row-by-row k_kda_gz at T=4096!)
__global__ void __launch_bounds__(256) k_kda_gz_pf(
    const float* __restrict__ fa, const float* __restrict__ ga,
    const __nv_bfloat16* __restrict__ fb, const __nv_bfloat16* __restrict__ gb,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    int M, float* __restrict__ g_log, float* __restrict__ z_gate) {
  constexpr int TM = 64, TN = 64, TK = 64;
  __shared__ float xs[TM][TK + 1];
  __shared__ float ws[TK][TN + 1];
  const int c0 = blockIdx.x * TN, m0 = blockIdx.y * TM, mat = blockIdx.z;
  const int t = threadIdx.x, tx = t & 15, ty = t >> 4;
  const float* xsrc = mat ? ga : fa;
  const __nv_bfloat16* wsrc = mat ? gb : fb;
  float acc[4][4] = {};
  for (int k0 = 0; k0 < kGateRank; k0 += TK) {
    for (int i = t; i < TM * TK; i += 256) {
      const int r = i / TK, k = i % TK;
      xs[r][k] = (m0 + r < M) ? xsrc[(size_t)(m0 + r) * kGateRank + k0 + k] : 0.f;
      ws[k][r] = __bfloat162float(wsrc[(size_t)(c0 + r) * kGateRank + k0 + k]);
    }
    __syncthreads();
#pragma unroll 4
    for (int k = 0; k < TK; ++k) {
      float xv[4], wv[4];
#pragma unroll
      for (int r = 0; r < 4; ++r) xv[r] = xs[ty + 16 * r][k];
#pragma unroll
      for (int c = 0; c < 4; ++c) wv[c] = ws[k][tx + 16 * c];
#pragma unroll
      for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[r][c] = fmaf(xv[r], wv[c], acc[r][c]);
    }
    __syncthreads();
  }
  for (int r = 0; r < 4; ++r) {
    const int m = m0 + ty + 16 * r;
    if (m >= M) continue;
    for (int c = 0; c < 4; ++c) {
      const int ch = c0 + tx + 16 * c, h = ch / kDim;
      const size_t o = (size_t)m * kRankCh + ch;
      if (mat == 0) g_log[o] = kGateLo * sigm(expf(A_log[h]) * (acc[r][c] + dt_bias[ch]));
      else z_gate[o] = acc[r][c];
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

// ---- KDA Output RMSNorm + Sigmoid Gate -> BF16 ----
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

// ---- Chunk-64 WY Prefill Kernels ----
__global__ void __launch_bounds__(256) k_kda_conv_pf(
    const float* __restrict__ qp, const float* __restrict__ kp, const float* __restrict__ vp,
    const float* __restrict__ wq, const float* __restrict__ wk, const float* __restrict__ wv,
    const float* __restrict__ conv_state, int slot, int T,
    float* __restrict__ qc, float* __restrict__ kc, float* __restrict__ vc) {
  const int m = blockIdx.y, idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= T || idx >= 3 * kRankCh) return;
  const int stream = idx / kRankCh, ch = idx % kRankCh;
  const float* src = stream == 0 ? qp : stream == 1 ? kp : vp;
  float* dst = stream == 0 ? qc : stream == 1 ? kc : vc;
  const float* cw = (stream == 0 ? wq : stream == 1 ? wk : wv) + (size_t)ch * kConv;
  const float* hist = conv_state + ((size_t)slot * 3 + stream) * kHist * kRankCh;
  auto get = [&](int r) {
    return r >= 0 ? src[(size_t)r * kRankCh + ch] : hist[(size_t)(kHist + r) * kRankCh + ch];
  };
  dst[(size_t)m * kRankCh + ch] = silu(get(m - 3) * cw[0] + get(m - 2) * cw[1] + get(m - 1) * cw[2] + get(m) * cw[3]);
}

__global__ void __launch_bounds__(256) k_kda_conv_end_pf(
    const float* __restrict__ qp, const float* __restrict__ kp, const float* __restrict__ vp,
    float* __restrict__ conv_state, int slot, int T) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= 3 * kRankCh) return;
  const int stream = idx / kRankCh, ch = idx % kRankCh;
  const float* src = stream == 0 ? qp : stream == 1 ? kp : vp;
  float* hist = conv_state + ((size_t)slot * 3 + stream) * kHist * kRankCh;
  float h[kHist];
  for (int j = 0; j < kHist; ++j) {
    const int r = T - kHist + j;
    h[j] = r >= 0 ? src[(size_t)r * kRankCh + ch] : hist[(size_t)(kHist + r) * kRankCh + ch];
  }
  for (int j = 0; j < kHist; ++j) hist[(size_t)j * kRankCh + ch] = h[j];
}

// Fast Intra-chunk WY kernel: uses 4x4 lower-tile register blocking + __expf() SFU!
__device__ __forceinline__ void i2_tile(int x, bool upper, int& ti, int& tj) {
  int r = upper ? 1 : 0, base = 0;
  while (base + r + (upper ? 0 : 1) <= x) { base += r + (upper ? 0 : 1); ++r; }
  const int a = r, b = x - base;
  if (upper) { ti = b; tj = a; } else { ti = a; tj = b; }
}

__global__ void __launch_bounds__(256, 2) k_kda_wy_intra(
    const float* __restrict__ qc, const float* __restrict__ kc, const float* __restrict__ vc,
    const float* __restrict__ g_log, const float* __restrict__ b_out, int T,
    float* __restrict__ GC, float* __restrict__ QE, float* __restrict__ KD,
    float* __restrict__ W, float* __restrict__ U, float* __restrict__ AQ) {
  constexpr int CH = kChunk, DT = 32, NLOW = 136;
  const int h = blockIdx.x, c = blockIdx.y, tid = threadIdx.x;
  const int r0 = c * CH, n = min(CH, T - r0);

  __shared__ float qinv_s[CH], kinv_s[CH], sbeta[CH];
  __shared__ float Mmat[CH][CH + 1];
  __shared__ float4 u_a[3][DT][CH / 4];  // [q/k/g][d][row/4] -> 24 KB

  if (tid < CH) {
    if (tid < n) {
      const size_t base = (size_t)(r0 + tid) * kRankCh + h * kDim;
      float qs = 0.f, ks = 0.f;
      for (int d = 0; d < kDim; ++d) {
        const float qv = qc[base + d], kv = kc[base + d];
        qs += qv * qv; ks += kv * kv;
      }
      qinv_s[tid] = rsqrtf(qs + kL2Eps) * kQScale;
      kinv_s[tid] = rsqrtf(ks + kL2Eps);
      sbeta[tid]  = sigm(b_out[(size_t)(r0 + tid) * kHeads + h]);
    } else {
      qinv_s[tid] = kinv_s[tid] = sbeta[tid] = 0.f;
    }
  } else if (tid >= 128 && tid < 256) {
    const int d = tid - 128;
    float gsum = 0.f;
    for (int i = 0; i < n; ++i) {
      gsum += g_log[(size_t)(r0 + i) * kRankCh + h * kDim + d];
      GC[(size_t)(r0 + i) * kRankCh + h * kDim + d] = gsum;
    }
  }
  __syncthreads();

  int ti, tj;
  i2_tile(tid < NLOW ? tid : tid - NLOW, tid >= NLOW, ti, tj);
  float aa[4][4] = {}, aq[4][4] = {};
  float* af = reinterpret_cast<float*>(u_a);

  for (int d0 = 0; d0 < kDim; d0 += DT) {
    for (int x = tid; x < DT * CH; x += 256) {
      const int i = x / DT, d = x % DT;
      float q = 0.f, k = 0.f, g = 0.f;
      if (i < n) {
        const size_t goff = (size_t)(r0 + i) * kRankCh + h * kDim + d0 + d;
        q = qc[goff] * qinv_s[i];
        k = kc[goff] * kinv_s[i];
        g = GC[goff];
      }
      af[(0 * DT + d) * CH + i] = q;
      af[(1 * DT + d) * CH + i] = k;
      af[(2 * DT + d) * CH + i] = g;
    }
    __syncthreads();
    if (tid < NLOW) {
      for (int d = 0; d < DT; ++d) {
        const float4 q4 = u_a[0][d][ti], ki4 = u_a[1][d][ti], gi4 = u_a[2][d][ti];
        const float4 kj4 = u_a[1][d][tj], gj4 = u_a[2][d][tj];
        const float qi[4] = {q4.x, q4.y, q4.z, q4.w}, ki[4] = {ki4.x, ki4.y, ki4.z, ki4.w};
        const float gi[4] = {gi4.x, gi4.y, gi4.z, gi4.w}, kj[4] = {kj4.x, kj4.y, kj4.z, kj4.w};
        const float gj[4] = {gj4.x, gj4.y, gj4.z, gj4.w};
#pragma unroll
        for (int x = 0; x < 4; ++x)
#pragma unroll
          for (int y = 0; y < 4; ++y) {
            if (ti == tj && y > x) continue;
            const float dec = __expf(gi[x] - gj[y]);
            aq[x][y] = fmaf(qi[x] * kj[y], dec, aq[x][y]);
            aa[x][y] = fmaf(ki[x] * kj[y], dec, aa[x][y]);
          }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int x = 0; x < 4; ++x)
#pragma unroll
    for (int y = 0; y < 4; ++y) {
      const int i = 4 * ti + x, j = 4 * tj + y;
      const bool on = tid < NLOW && j <= i && i < n;
      Mmat[i][j] = (on && j < i) ? (-sbeta[i] * aa[x][y]) : 0.f;
      if (i < n) AQ[((size_t)(r0 + i) * kHeads + h) * CH + j] = on ? aq[x][y] : 0.f;
    }
  __syncthreads();

  for (int i = 2; i < n; ++i) {
    float b = 0.f;
    if (tid < i - 1) {
      b = Mmat[i][tid];
      for (int m = tid + 1; m < i; ++m) b = fmaf(Mmat[i][m], Mmat[m][tid], b);
    }
    __syncthreads();
    if (tid < i - 1) Mmat[i][tid] = b;
    __syncthreads();
  }

  // Reuse u_a as [2][CH][DT/4] for kb*exp(g) and vb
  float* wf = reinterpret_cast<float*>(u_a);
  const int tx = tid & 7, ty = tid >> 3;  // 8 x 32 -> 4 d per thread, 2 rows per thread
  for (int d0 = 0; d0 < kDim; d0 += DT) {
    for (int x = tid; x < CH * DT; x += 256) {
      const int i = x / DT, d = x % DT;
      float kb = 0.f, vb = 0.f;
      if (i < n) {
        const size_t goff = (size_t)(r0 + i) * kRankCh + h * kDim + d0 + d;
        const float gi = GC[goff], gl = GC[(size_t)(r0 + n - 1) * kRankCh + h * kDim + d0 + d];
        const float qn = qc[goff] * qinv_s[i], kn = kc[goff] * kinv_s[i];
        const float eg = __expf(gi);
        QE[goff] = qn * eg;
        KD[goff] = kn * __expf(gl - gi);
        kb = kn * sbeta[i] * eg;
        vb = vc[goff] * sbeta[i];
      }
      wf[(0 * CH + i) * DT + d] = kb;
      wf[(1 * CH + i) * DT + d] = vb;
    }
    __syncthreads();
    for (int rbase = 0; rbase < CH; rbase += 32) {
      const int i = rbase + ty;
      if (i < n) {
        float wv[4], uv[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          wv[k] = wf[(0 * CH + i) * DT + 4 * tx + k];
          uv[k] = wf[(1 * CH + i) * DT + 4 * tx + k];
        }
        for (int j = 0; j < i; ++j) {
          const float bij = Mmat[i][j];
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            wv[k] = fmaf(bij, wf[(0 * CH + j) * DT + 4 * tx + k], wv[k]);
            uv[k] = fmaf(bij, wf[(1 * CH + j) * DT + 4 * tx + k], uv[k]);
          }
        }
        const size_t goff = (size_t)(r0 + i) * kRankCh + h * kDim + d0 + 4 * tx;
        *reinterpret_cast<float4*>(W + goff) = make_float4(wv[0], wv[1], wv[2], wv[3]);
        *reinterpret_cast<float4*>(U + goff) = make_float4(uv[0], uv[1], uv[2], uv[3]);
      }
    }
    __syncthreads();
  }
}

// Fast Tensor-Core TF32 Inter-chunk WY Recurrence!
// Grid: (kHeads=16, 4) -> 1 CTA owns head h and VB=32 V-columns, 4 warps (128 threads):
//   S[128][32] stays in SMEM (16 KB) across ALL chunks;
//   each warp handles 16 rows of the 64-row chunk (4 warps * 16 = 64 rows!) using mma.sync.aligned.m16n8k8.tf32!
//   Per chunk: 4 tiny TF32 GEMMs (W@S, AQ@Vnew, QE@S, KD^T@Vnew) -> ~0.2 ms/layer at T=4096!
__global__ void __launch_bounds__(128) k_kda_wy_inter_tc(
    const float* __restrict__ GC, const float* __restrict__ QE, const float* __restrict__ KD,
    const float* __restrict__ W, const float* __restrict__ U, const float* __restrict__ AQ,
    float* __restrict__ S_base, int slot, int T,
    float* __restrict__ o_raw) {
  constexpr int CH = kChunk, VB = 32;
  const int h = blockIdx.x, v0 = blockIdx.y * VB;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;

  __shared__ float sS[kDim][VB + 1];     // 16.9 KB: S[k][v]
  __shared__ float sV[CH][VB + 1];       //  8.4 KB: Vnew[i][v]
  __shared__ float sA[CH][kDim + 1];     // 33.0 KB: staged W, QE, or KD [64][128]
  __shared__ float sAQ[CH][CH + 1];      // 16.6 KB: staged AQ [64][64]
  // Total static SMEM = 75 KB -> fits easily in 99 KB!

  float* Sp = S_base + ((size_t)slot * kHeads + h) * kDim * kDim;
  for (int idx = tid; idx < kDim * VB; idx += 128) {
    const int k = idx / VB, v = idx % VB;
    sS[k][v] = Sp[(size_t)k * kDim + (v0 + v)];
  }
  __syncthreads();

  const int nchunks = (T + CH - 1) / CH;
  const int wrow = warp * 16;  // warp owns rows [wrow, wrow+15] of [0..63]

  for (int c = 0; c < nchunks; ++c) {
    const int r0 = c * CH, n = min(CH, T - r0);

    // 1. Load W [64][128] -> compute Vnew = U - W @ S using TF32 MMA (4 warps x 16 rows, 4 x 8 cols = 32 V cols)
    for (int idx = tid; idx < CH * kDim; idx += 128) {
      const int i = idx / kDim, k = idx % kDim;
      sA[i][k] = (i < n) ? W[(size_t)(r0 + i) * kRankCh + h * kDim + k] : 0.f;
    }
    __syncthreads();
    {
      float acc[4][4] = {};
      for (int kk = 0; kk < kDim; kk += 8) {
        const uint32_t a0 = f32_to_tf32(sA[wrow + g][kk + t]);
        const uint32_t a1 = f32_to_tf32(sA[wrow + g + 8][kk + t]);
        const uint32_t a2 = f32_to_tf32(sA[wrow + g][kk + t + 4]);
        const uint32_t a3 = f32_to_tf32(sA[wrow + g + 8][kk + t + 4]);
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          const int vc = ni * 8 + g;
          const uint32_t b0 = f32_to_tf32(sS[kk + t][vc]);
          const uint32_t b1 = f32_to_tf32(sS[kk + t + 4][vc]);
          mma_tf32(acc[ni], a0, a1, a2, a3, b0, b1);
        }
      }
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const int r_0 = wrow + g, r_1 = r_0 + 8, c_0 = ni * 8 + 2 * t;
        if (r_0 < n) {
          const size_t uo = (size_t)(r0 + r_0) * kRankCh + h * kDim + v0 + c_0;
          sV[r_0][c_0]     = U[uo]     - acc[ni][0];
          sV[r_0][c_0 + 1] = U[uo + 1] - acc[ni][1];
        } else { sV[r_0][c_0] = sV[r_0][c_0 + 1] = 0.f; }
        if (r_1 < n) {
          const size_t uo = (size_t)(r0 + r_1) * kRankCh + h * kDim + v0 + c_0;
          sV[r_1][c_0]     = U[uo]     - acc[ni][2];
          sV[r_1][c_0 + 1] = U[uo + 1] - acc[ni][3];
        } else { sV[r_1][c_0] = sV[r_1][c_0 + 1] = 0.f; }
      }
    }
    __syncthreads();

    // 2. Load QE [64][128] and AQ [64][64] -> compute O = QE @ S + AQ @ Vnew
    for (int idx = tid; idx < CH * kDim; idx += 128) {
      const int i = idx / kDim, k = idx % kDim;
      sA[i][k] = (i < n) ? QE[(size_t)(r0 + i) * kRankCh + h * kDim + k] : 0.f;
    }
    for (int idx = tid; idx < CH * CH; idx += 128) {
      const int i = idx / CH, j = idx % CH;
      sAQ[i][j] = (i < n) ? AQ[((size_t)(r0 + i) * kHeads + h) * CH + j] : 0.f;
    }
    __syncthreads();
    {
      float acc[4][4] = {};
      for (int kk = 0; kk < kDim; kk += 8) {
        const uint32_t a0 = f32_to_tf32(sA[wrow + g][kk + t]);
        const uint32_t a1 = f32_to_tf32(sA[wrow + g + 8][kk + t]);
        const uint32_t a2 = f32_to_tf32(sA[wrow + g][kk + t + 4]);
        const uint32_t a3 = f32_to_tf32(sA[wrow + g + 8][kk + t + 4]);
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          const int vc = ni * 8 + g;
          mma_tf32(acc[ni], a0, a1, a2, a3, f32_to_tf32(sS[kk + t][vc]), f32_to_tf32(sS[kk + t + 4][vc]));
        }
      }
      for (int kk = 0; kk < CH; kk += 8) {
        const uint32_t a0 = f32_to_tf32(sAQ[wrow + g][kk + t]);
        const uint32_t a1 = f32_to_tf32(sAQ[wrow + g + 8][kk + t]);
        const uint32_t a2 = f32_to_tf32(sAQ[wrow + g][kk + t + 4]);
        const uint32_t a3 = f32_to_tf32(sAQ[wrow + g + 8][kk + t + 4]);
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          const int vc = ni * 8 + g;
          mma_tf32(acc[ni], a0, a1, a2, a3, f32_to_tf32(sV[kk + t][vc]), f32_to_tf32(sV[kk + t + 4][vc]));
        }
      }
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const int r_0 = wrow + g, r_1 = r_0 + 8, c_0 = ni * 8 + 2 * t;
        if (r_0 < n) {
          const size_t oo = (size_t)(r0 + r_0) * kRankCh + h * kDim + v0 + c_0;
          o_raw[oo] = acc[ni][0]; o_raw[oo + 1] = acc[ni][1];
        }
        if (r_1 < n) {
          const size_t oo = (size_t)(r0 + r_1) * kRankCh + h * kDim + v0 + c_0;
          o_raw[oo] = acc[ni][2]; o_raw[oo + 1] = acc[ni][3];
        }
      }
    }
    __syncthreads();

    // 3. Load KD [64][128] -> S[k][v] = S[k][v] * exp(gc_last[k]) + (KD^T @ Vnew)[k][v]
    for (int idx = tid; idx < CH * kDim; idx += 128) {
      const int i = idx / kDim, k = idx % kDim;
      sA[i][k] = (i < n) ? KD[(size_t)(r0 + i) * kRankCh + h * kDim + k] : 0.f;
    }
    __syncthreads();
    // 4 warps cover 128 k-rows -> 2 tiles of 16 rows per warp (kbase = warp*32 + mi*16)
    for (int mi = 0; mi < 2; ++mi) {
      const int kbase = warp * 32 + mi * 16;
      const float g0 = __expf(GC[(size_t)(r0 + n - 1) * kRankCh + h * kDim + kbase + g]);
      const float g1 = __expf(GC[(size_t)(r0 + n - 1) * kRankCh + h * kDim + kbase + g + 8]);
      float acc[4][4] = {};
      for (int kk = 0; kk < CH; kk += 8) {
        const uint32_t a0 = f32_to_tf32(sA[kk + t][kbase + g]);
        const uint32_t a1 = f32_to_tf32(sA[kk + t][kbase + g + 8]);
        const uint32_t a2 = f32_to_tf32(sA[kk + t + 4][kbase + g]);
        const uint32_t a3 = f32_to_tf32(sA[kk + t + 4][kbase + g + 8]);
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          const int vc = ni * 8 + g;
          mma_tf32(acc[ni], a0, a1, a2, a3, f32_to_tf32(sV[kk + t][vc]), f32_to_tf32(sV[kk + t + 4][vc]));
        }
      }
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const int r_0 = kbase + g, r_1 = r_0 + 8, c_0 = ni * 8 + 2 * t;
        sS[r_0][c_0]     = fmaf(sS[r_0][c_0],     g0, acc[ni][0]);
        sS[r_0][c_0 + 1] = fmaf(sS[r_0][c_0 + 1], g0, acc[ni][1]);
        sS[r_1][c_0]     = fmaf(sS[r_1][c_0],     g1, acc[ni][2]);
        sS[r_1][c_0 + 1] = fmaf(sS[r_1][c_0 + 1], g1, acc[ni][3]);
      }
    }
    __syncthreads();
  }

  for (int idx = tid; idx < kDim * VB; idx += 128) {
    const int k = idx / VB, v = idx % VB;
    Sp[(size_t)k * kDim + (v0 + v)] = sS[k][v];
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

void prefill(const LayerW& w, State& st, int layer, int slot, Scratch& sc,
             const __nv_bfloat16* x, int T,
             float* y_partial, cudaStream_t stream) {
  GemvSeg in_segs[6] = {
      {w.q.w, w.q.s, sc.q_proj, kRankCh, kRankCh, 0, w.q.fmt, w.q.scale2},
      {w.k.w, w.k.s, sc.k_proj, kRankCh, kRankCh, 0, w.k.fmt, w.k.scale2},
      {w.v.w, w.v.s, sc.v_proj, kRankCh, kRankCh, 0, w.v.fmt, w.v.scale2},
      {w.fa.w, w.fa.s, sc.fa_out, kGateRank, kGateRank, 0, w.fa.fmt, w.fa.scale2},
      {w.ga.w, w.ga.s, sc.ga_out, kGateRank, kGateRank, 0, w.ga.fmt, w.ga.scale2},
      {w.b.w, w.b.s, sc.b_out, kHeads, kHeads, 0, w.b.fmt, w.b.scale2},
  };
  launch_linear_multi(x, T, kH, in_segs, 6, stream);

  float* conv_l = st.conv + (size_t)layer * st.c_layer_stride();
  float* S_l = st.S + (size_t)layer * st.s_layer_stride();

  k_kda_conv_pf<<<dim3((3 * kRankCh + 255) / 256, T), 256, 0, stream>>>(
      sc.q_proj, sc.k_proj, sc.v_proj, w.conv_q, w.conv_k, w.conv_v,
      conv_l, slot, T, sc.q_conv, sc.k_conv, sc.v_conv);
  k_kda_conv_end_pf<<<(3 * kRankCh + 255) / 256, 256, 0, stream>>>(
      sc.q_proj, sc.k_proj, sc.v_proj, conv_l, slot, T);

  k_kda_gz_pf<<<dim3(kRankCh / 64, (T + 63) / 64, 2), 256, 0, stream>>>(
      sc.fa_out, sc.ga_out, w.fb, w.gb, w.A_log, w.dt_bias, T, sc.g_log, sc.z_gate);

  const int nchunks = (T + kChunk - 1) / kChunk;
  k_kda_wy_intra<<<dim3(kHeads, nchunks), 256, 0, stream>>>(
      sc.q_conv, sc.k_conv, sc.v_conv, sc.g_log, sc.b_out, T,
      sc.gc, sc.qe, sc.kd, sc.W, sc.U, sc.AQ);

  k_kda_wy_inter_tc<<<dim3(kHeads, 4), 128, 0, stream>>>(
      sc.gc, sc.qe, sc.kd, sc.W, sc.U, sc.AQ, S_l, slot, T, sc.o_raw);

  k_kda_out<<<dim3(kHeads, T), 128, 0, stream>>>(sc.o_raw, sc.z_gate, w.o_norm, T, sc.o_normed);

  GemvSeg o_seg = {w.o.w, w.o.s, y_partial, kH, kH, 0, w.o.fmt, w.o.scale2};
  launch_linear_multi(sc.o_normed, T, kRankCh, &o_seg, 1, stream);
}

void linear_mat(const Mat& w, const __nv_bfloat16* x, int M, float* y, int ldy, cudaStream_t stream) {
  GemvSeg seg{w.w, w.s, y, w.N, ldy, 0, w.fmt, w.scale2};
  launch_linear_multi(x, M, w.K, &seg, 1, stream);
}
void linear_batch(const __nv_bfloat16* x, int M, int K, const LinearBatchItem* items, int n, cudaStream_t stream) {
  GemvSeg segs[8];
  for (int i = 0; i < n; ++i)
    segs[i] = {items[i].w.w, items[i].w.s, items[i].y, items[i].w.N, items[i].ldy, 0, items[i].w.fmt, items[i].w.scale2};
  launch_linear_multi(x, M, K, segs, n, stream);
}

}  // namespace kda
