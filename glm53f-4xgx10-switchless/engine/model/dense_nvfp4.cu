// Dense NVFP4 MLP (layers 0-2: gate/up [3072, 4096], down [4096, 3072] per rank) + SwiGLU helpers.
#include "model/model.h"
#include "experts/formats.cuh"
#include "common/check.h"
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

}  // namespace

void dense_nvfp4_mlp(const DenseMlpW& w, const __nv_bfloat16* x, int M,
                     __nv_bfloat16* h_ws, float* y_partial, cudaStream_t st) {
  constexpr int kInterPart = 3072;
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
