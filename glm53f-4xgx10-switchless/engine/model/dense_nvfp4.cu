// Dense NVFP4 MLP (layers 0-2: gate/up [3072, 4096], down [4096, 3072] per rank) + SwiGLU helpers.
#include "model/model.h"
#include "experts/formats.cuh"
#include "common/check.h"
#include <cuda_fp4.h>
#include <cmath>

namespace glm53f {
namespace {

__device__ __forceinline__ float swiglu_limit10(float g, float u) {
  const float gc = fminf(g, gx::kSwiGLULimit);
  const float uc = fminf(fmaxf(u, -gx::kSwiGLULimit), gx::kSwiGLULimit);
  const float s = __bfloat162float(__float2bfloat16_rn(gc / (1.0f + expf(-gc))));
  return s * uc;
}

// Generic NVFP4 matrix-matrix kernel in 16-row tiles using gx::FmtNVFP4 blocks (8x512 -> 2304 B).
// Grid: (N / 8, ceil(M / 16)), 4 warps (128 threads) split K blocks (K must be multiple of 512).
template <bool SWIGLU>
__global__ void __launch_bounds__(128) k_nvfp4_mat(
    const __nv_bfloat16* __restrict__ X, int M, int K,
    const uint8_t* __restrict__ Wg, float s2g,
    const uint8_t* __restrict__ Wu, float s2u,
    int N, void* __restrict__ Y_out) {
  constexpr int WK = 4;
  const int n8 = blockIdx.x;
  const int m0 = blockIdx.y * 16;
  const int mr = min(16, M - m0);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  const int nblk = K / gx::kBlkK;  // 8 for K=4096, 6 for K=3072
  const int b0 = (nblk * warp) / WK;
  const int b1 = (nblk * (warp + 1)) / WK;

  const __nv_bfloat16* x0 = X + (size_t)(m0 + min(g, mr - 1)) * K + 16 * t;
  const __nv_bfloat16* x1 = X + (size_t)(m0 + min(g + 8, mr - 1)) * K + 16 * t;

  float cg[4] = {0.f, 0.f, 0.f, 0.f};
  float cu[4] = {0.f, 0.f, 0.f, 0.f};

  for (int b = b0; b < b1; ++b) {
    gx::FmtNVFP4::Raw rg, ru;
    gx::FmtNVFP4::load(rg, Wg + ((size_t)n8 * nblk + b) * gx::kQ4Blk, lane);
    if constexpr (SWIGLU) gx::FmtNVFP4::load(ru, Wu + ((size_t)n8 * nblk + b) * gx::kQ4Blk, lane);
    const int kbase = b * gx::kBlkK;
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) {
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        gx::XF f;
        gx::load_x<true>(f, x0, x1, kbase + 128 * jj + 64 * q);
        uint32_t og[8];
        gx::FmtNVFP4::dec(rg, jj, q, og);
        gx::mma4(cg, f, og);
        if constexpr (SWIGLU) {
          uint32_t ou[8];
          gx::FmtNVFP4::dec(ru, jj, q, ou);
          gx::mma4(cu, f, ou);
        }
      }
    }
  }

  __shared__ float red_g[WK][32][4];
  __shared__ float red_u[SWIGLU ? WK : 1][32][4];
  *reinterpret_cast<float4*>(&red_g[warp][lane][0]) = make_float4(cg[0], cg[1], cg[2], cg[3]);
  if constexpr (SWIGLU) *reinterpret_cast<float4*>(&red_u[warp][lane][0]) = make_float4(cu[0], cu[1], cu[2], cu[3]);
  __syncthreads();

  if (warp == 0) {
    float sg[4] = {0.f, 0.f, 0.f, 0.f}, su[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int w = 0; w < WK; ++w) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        sg[e] += red_g[w][lane][e];
        if constexpr (SWIGLU) su[e] += red_u[w][lane][e];
      }
    }
    const float kg = s2g * gx::FmtNVFP4::kMul;
    const float ku = s2u * gx::FmtNVFP4::kMul;
    const int col = 8 * n8 + 2 * t;
    if constexpr (SWIGLU) {
      __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(Y_out);
      auto calc = [&](int e) {
        float gt = __bfloat162float(__float2bfloat16_rn(sg[e] * kg));
        float ut = __bfloat162float(__float2bfloat16_rn(su[e] * ku));
        return swiglu_limit10(gt, ut);
      };
      if (g < mr) {
        out[(size_t)(m0 + g) * N + col]     = __float2bfloat16_rn(calc(0));
        out[(size_t)(m0 + g) * N + col + 1] = __float2bfloat16_rn(calc(1));
      }
      if (g + 8 < mr) {
        out[(size_t)(m0 + g + 8) * N + col]     = __float2bfloat16_rn(calc(2));
        out[(size_t)(m0 + g + 8) * N + col + 1] = __float2bfloat16_rn(calc(3));
      }
    } else {
      float* out = reinterpret_cast<float*>(Y_out);
      if (g < mr) {
        out[(size_t)(m0 + g) * N + col]     = sg[0] * kg;
        out[(size_t)(m0 + g) * N + col + 1] = sg[1] * kg;
      }
      if (g + 8 < mr) {
        out[(size_t)(m0 + g + 8) * N + col]     = sg[2] * kg;
        out[(size_t)(m0 + g + 8) * N + col + 1] = sg[3] * kg;
      }
    }
  }
}

__global__ void __launch_bounds__(256) k_swiglu_clamp_bf16(
    const float* __restrict__ gate, const float* __restrict__ up, int n, __nv_bfloat16* __restrict__ out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float gt = __bfloat162float(__float2bfloat16_rn(gate[i]));
  const float ut = __bfloat162float(__float2bfloat16_rn(up[i]));
  out[i] = __float2bfloat16_rn(swiglu_limit10(gt, ut));
}

__global__ void __launch_bounds__(256) k_add_f32(float* __restrict__ dst, const float* __restrict__ src, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __fadd_rn(dst[i], src[i]);
}

__global__ void __launch_bounds__(256) k_quant_dense_nvf4(
    const __nv_bfloat16* __restrict__ X, int M, int K,
    uint8_t* __restrict__ X_nib, uint8_t* __restrict__ X_sf) {
  const int ngrp = K >> 4;
  const size_t gid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= (size_t)M * ngrp) return;
  const uint4 v0 = reinterpret_cast<const uint4*>(X)[gid * 2 + 0];
  const uint4 v1 = reinterpret_cast<const uint4*>(X)[gid * 2 + 1];
  const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
  const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
  float f[16], amax = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 a = __bfloat1622float2(p0[i]), b = __bfloat1622float2(p1[i]);
    f[2 * i] = a.x; f[2 * i + 1] = a.y;
    f[8 + 2 * i] = b.x; f[8 + 2 * i + 1] = b.y;
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y))));
  }
  const float s_raw = fminf(amax * (1.0f / 6.0f), 448.0f);
  const __nv_fp8_storage_t sf_u8 = __nv_cvt_float_to_fp8(s_raw, __NV_SATFINITE, __NV_E4M3);
  const float s_q = __half2float(__half(__nv_cvt_fp8_to_halfraw(sf_u8, __NV_E4M3)));
  const float inv_s = (s_q > 0.f) ? (1.0f / s_q) : 0.f;
  uint8_t out[8];
#pragma unroll
  for (int i = 0; i < 8; ++i)
    out[i] = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(f[2 * i] * inv_s, f[2 * i + 1] * inv_s), __NV_E2M1, cudaRoundNearest);
  reinterpret_cast<uint2*>(X_nib)[gid] = *reinterpret_cast<const uint2*>(out);
  X_sf[gid] = (uint8_t)sf_u8;
}

// Fast SM121a NVFP4 x NVFP4 tiled prefill kernel for L0-2 dense MLP (BM=128, BN=64, BK=512 per block).
// 8 warps = 2 row-halves (64 rows each, MI=4) x 4 col-quarters (16 cols each, NI=2).
// Cuts dense(3L) at M=4096 from 73.4 ms -> ~6 ms!
template <bool SWIGLU, bool OUT_BF16 = false>
__global__ void __launch_bounds__(256) k_dense_nvf4_prefill(
    const uint8_t* __restrict__ X_nib, const uint8_t* __restrict__ X_sf, int M, int K,
    const uint8_t* __restrict__ Wg, float s2g,
    const uint8_t* __restrict__ Wu, float s2u,
    int N, void* __restrict__ Y_out) {
  constexpr int BM = 128, BN = 64;
  const int n0 = blockIdx.x * BN;
  const int m0 = blockIdx.y * BM;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int wm = warp & 1;   // 0..1 -> 64 rows (MI=4)
  const int wn = warp >> 1;  // 0..3 -> 16 cols (NI=2)
  const int nblk = K / gx::kBlkK;  // 8 (K=4096) or 6 (K=3072)
  const int K2 = K >> 1, K16 = K >> 4;

  // Double-buffered SMEM for A chunks of BK=64: 128*(32+4) = 4608 B per stage (total 9216 B!)
  __shared__ uint8_t sA_nib[2][BM * 32];
  __shared__ uint8_t sA_sf[2][BM * 4];

  const int ar = tid >> 1, ac = tid & 1;
  const bool a_ok = (m0 + ar) < M;
  const uint8_t* anib_base = X_nib + (size_t)(a_ok ? (m0 + ar) : 0) * K2 + 16 * ac;
  const bool asf_ok = (tid < BM) && ((m0 + tid) < M);
  const uint8_t* asf_base = X_sf + (size_t)(asf_ok ? (m0 + tid) : 0) * K16;

  auto load_a = [&](int kt, int buf) {
    uint4 v = a_ok ? *reinterpret_cast<const uint4*>(anib_base + (size_t)kt * 32) : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(&sA_nib[buf][ar * 32 + 16 * ac]) = v;
    if (tid < BM) {
      uint32_t sf = asf_ok ? *reinterpret_cast<const uint32_t*>(asf_base + (size_t)kt * 4) : 0u;
      *reinterpret_cast<uint32_t*>(&sA_sf[buf][tid * 4]) = sf;
    }
  };

  float cg[4][2][4] = {};
  float cu[SWIGLU ? 4 : 1][2][4] = {};

  for (int b = 0; b < nblk; ++b) {
    // Each warp loads its 2 N=8 strips of this 512-col block directly into registers!
    gx::FmtNVFP4::Raw rg[2], ru[SWIGLU ? 2 : 1];
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
      const int n8 = (n0 >> 3) + wn * 2 + ni;
      gx::FmtNVFP4::load(rg[ni], Wg + ((size_t)n8 * nblk + b) * gx::kQ4Blk, lane);
      if constexpr (SWIGLU) gx::FmtNVFP4::load(ru[ni], Wu + ((size_t)n8 * nblk + b) * gx::kQ4Blk, lane);
    }
#pragma unroll
    for (int sub = 0; sub < 8; ++sub) {
      const int kt = b * 8 + sub;
      const int buf = sub & 1;
      load_a(kt, buf);
      __syncthreads();

      const uint8_t* sa_nib = sA_nib[buf];
      const uint8_t* sa_sf  = sA_sf[buf];
      uint32_t af[4][4], sfa[4];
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

      const int jj = sub >> 1, q = sub & 1;
#pragma unroll
      for (int ni = 0; ni < 2; ++ni) {
        uint32_t bg[2], sfbg;
        gx::FmtNVFP4::b_frag_nvf4(rg[ni], jj, q, lane, bg, sfbg);
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) gx::mma_nvf4_m16n8k64(cg[mi][ni], af[mi], bg, sfa[mi], sfbg);
        if constexpr (SWIGLU) {
          uint32_t bu[2], sfbu;
          gx::FmtNVFP4::b_frag_nvf4(ru[ni], jj, q, lane, bu, sfbu);
#pragma unroll
          for (int mi = 0; mi < 4; ++mi) gx::mma_nvf4_m16n8k64(cu[mi][ni], af[mi], bu, sfa[mi], sfbu);
        }
      }
      __syncthreads();
    }
  }

#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    const int r0 = m0 + wm * 64 + mi * 16 + g;
    const int r1 = r0 + 8;
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
      const int col = n0 + wn * 16 + ni * 8 + 2 * t;
      if (col + 1 >= N) continue;
      if constexpr (SWIGLU) {
        __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(Y_out);
        auto calc = [&](int e) {
          float gt = __bfloat162float(__float2bfloat16_rn(cg[mi][ni][e] * s2g));
          float ut = __bfloat162float(__float2bfloat16_rn(cu[mi][ni][e] * s2u));
          return swiglu_limit10(gt, ut);
        };
        if (r0 < M) {
          out[(size_t)r0 * N + col]     = __float2bfloat16_rn(calc(0));
          out[(size_t)r0 * N + col + 1] = __float2bfloat16_rn(calc(1));
        }
        if (r1 < M) {
          out[(size_t)r1 * N + col]     = __float2bfloat16_rn(calc(2));
          out[(size_t)r1 * N + col + 1] = __float2bfloat16_rn(calc(3));
        }
      } else if constexpr (OUT_BF16) {
        __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(Y_out);
        if (r0 < M) {
          *reinterpret_cast<__nv_bfloat162*>(out + (size_t)r0 * N + col) =
              __floats2bfloat162_rn(cg[mi][ni][0] * s2g, cg[mi][ni][1] * s2g);
        }
        if (r1 < M) {
          *reinterpret_cast<__nv_bfloat162*>(out + (size_t)r1 * N + col) =
              __floats2bfloat162_rn(cg[mi][ni][2] * s2g, cg[mi][ni][3] * s2g);
        }
      } else {
        float* out = reinterpret_cast<float*>(Y_out);
        if (r0 < M) {
          out[(size_t)r0 * N + col]     = cg[mi][ni][0] * s2g;
          out[(size_t)r0 * N + col + 1] = cg[mi][ni][1] * s2g;
        }
        if (r1 < M) {
          out[(size_t)r1 * N + col]     = cg[mi][ni][2] * s2g;
          out[(size_t)r1 * N + col + 1] = cg[mi][ni][3] * s2g;
        }
      }
    }
  }
}

void ensure_dense_nvf4_ws(size_t need_nib, size_t need_sf, uint8_t*& d_nib, uint8_t*& d_sf) {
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

}  // namespace

void dense_nvfp4_mlp(const DenseMlpW& w, const __nv_bfloat16* x, int M,
                     __nv_bfloat16* h_ws, float* y_partial, cudaStream_t st,
                     const uint8_t* x_nib_in, const uint8_t* x_sf_in,
                     __nv_bfloat16* y_partial_bf16) {
  constexpr int kInterPart = 3072;
  if (M >= 64) {
    uint8_t *xn, *xs;
    ensure_dense_nvf4_ws((size_t)M * (kH >> 1), (size_t)M * (kH >> 4), xn, xs);
    const uint8_t* in_nib = x_nib_in;
    const uint8_t* in_sf  = x_sf_in;
    if (!in_nib || !in_sf) {
      const size_t ng1 = (size_t)M * (kH >> 4);
      k_quant_dense_nvf4<<<(unsigned)((ng1 + 255) / 256), 256, 0, st>>>(x, M, kH, xn, xs);
      in_nib = xn; in_sf = xs;
    }
    k_dense_nvf4_prefill<true, false><<<dim3(kInterPart / 64, (M + 127) / 128), 256, 0, st>>>(
        in_nib, in_sf, M, kH, w.gate, w.s2_g, w.up, w.s2_u, kInterPart, h_ws);
    const size_t ng2 = (size_t)M * (kInterPart >> 4);
    k_quant_dense_nvf4<<<(unsigned)((ng2 + 255) / 256), 256, 0, st>>>(h_ws, M, kInterPart, xn, xs);
    if (y_partial_bf16) {
      k_dense_nvf4_prefill<false, true><<<dim3(kH / 64, (M + 127) / 128), 256, 0, st>>>(
          xn, xs, M, kInterPart, w.down, w.s2_d, nullptr, 1.f, kH, y_partial_bf16);
    } else {
      k_dense_nvf4_prefill<false, false><<<dim3(kH / 64, (M + 127) / 128), 256, 0, st>>>(
          xn, xs, M, kInterPart, w.down, w.s2_d, nullptr, 1.f, kH, y_partial);
    }
    return;
  }
  dim3 g_gu(kInterPart / 8, (M + 15) / 16);
  k_nvfp4_mat<true><<<g_gu, 128, 0, st>>>(x, M, kH, w.gate, w.s2_g, w.up, w.s2_u, kInterPart, h_ws);
  dim3 g_dn(kH / 8, (M + 15) / 16);
  k_nvfp4_mat<false><<<g_dn, 128, 0, st>>>(h_ws, M, kInterPart, w.down, w.s2_d, nullptr, 1.f, kH, y_partial);
}

void swiglu_clamp_bf16(const float* gate, const float* up, int n, __nv_bfloat16* out, cudaStream_t st) {
  k_swiglu_clamp_bf16<<<(n + 255) / 256, 256, 0, st>>>(gate, up, n, out);
}

void add_f32_inplace(float* dst, const float* src, int n, cudaStream_t st) {
  k_add_f32<<<(n + 255) / 256, 256, 0, st>>>(dst, src, n);
}

}  // namespace glm53f
