#include "mhc/mhc.h"
#include "common/check.h"
#include <cmath>

namespace mhc {
namespace {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }

__global__ void __launch_bounds__(256) k_embed_broadcast(
    const __nv_bfloat16* __restrict__ emb, const int32_t* __restrict__ tok, int M, float* __restrict__ streams) {
  const int m = blockIdx.y;
  const int h = blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= M || h >= kH) return;
  const float v = __bfloat162float(emb[(size_t)tok[m] * kH + h]);
  float* dst = streams + (size_t)m * kFlat;
  dst[0 * kH + h] = v;
  dst[1 * kH + h] = v;
  dst[2 * kH + h] = v;
  dst[3 * kH + h] = v;
}

__global__ void __launch_bounds__(256) k_broadcast_rows(
    const __nv_bfloat16* __restrict__ x, int M, float* __restrict__ streams) {
  const int m = blockIdx.y;
  const int h = blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= M || h >= kH) return;
  const float v = __bfloat162float(x[(size_t)m * kH + h]);
  float* dst = streams + (size_t)m * kFlat;
  dst[0 * kH + h] = v; dst[1 * kH + h] = v; dst[2 * kH + h] = v; dst[3 * kH + h] = v;
}

// Fast SMEM-cached pre_partial for TP=4 (nc == 4096): loads streams[m, c0..c1) ONCE into 16KB SMEM,
// computes sqrsum + all 24 fn_slice dots with vectorized uint4/float4 loads, writes stride-28 partial directly!
// Grid: (1, M), 256 threads (8 warps: each warp computes 3 output rows -> 24 rows total).
__global__ void __launch_bounds__(256) k_pre_partial_4096(
    const float* __restrict__ streams, int M, const __nv_bfloat16* __restrict__ fn_slice,
    int c0, float* __restrict__ partial28) {
  const int m = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  __shared__ float sx[kH];
  __shared__ float s_sq[8];

  const float4* x4 = reinterpret_cast<const float4*>(streams + (size_t)m * kFlat + c0);
  float4* sx4 = reinterpret_cast<float4*>(sx);
  float sq = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int idx = tid + i * 256;  // 0..1023 float4s = 4096 floats
    float4 v = x4[idx];
    sx4[idx] = v;
    sq = fmaf(v.x, v.x, sq);
    sq = fmaf(v.y, v.y, sq);
    sq = fmaf(v.z, v.z, sq);
    sq = fmaf(v.w, v.w, sq);
  }
  sq = warp_sum(sq);
  if (lane == 0) s_sq[warp] = sq;
  __syncthreads();

  float* out = partial28 + (size_t)m * kPartialStride;
  if (tid == 0) {
    float tot = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_sq[w];
    out[24] = tot;
    out[25] = 0.f;
    out[26] = 0.f;
    out[27] = 0.f;
  }

  // Each of the 8 warps computes 3 rows of fn_slice [24, 4096]
  const int o0 = warp * 3;
  const uint4* fn0 = reinterpret_cast<const uint4*>(fn_slice + (size_t)(o0 + 0) * kH);
  const uint4* fn1 = reinterpret_cast<const uint4*>(fn_slice + (size_t)(o0 + 1) * kH);
  const uint4* fn2 = reinterpret_cast<const uint4*>(fn_slice + (size_t)(o0 + 2) * kH);
  float a0 = 0.f, a1 = 0.f, a2 = 0.f;

  // 4096 bf16 = 512 uint4s -> 16 iterations per 32-lane warp
#pragma unroll 4
  for (int k = 0; k < 16; ++k) {
    const int u = lane + k * 32;  // 0..511 uint4 (8 elements each)
    const float4 xa = sx4[2 * u + 0];
    const float4 xb = sx4[2 * u + 1];
    auto dot8 = [&](uint4 raw) -> float {
      const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
      float2 f0 = __bfloat1622float2(p[0]);
      float2 f1 = __bfloat1622float2(p[1]);
      float2 f2 = __bfloat1622float2(p[2]);
      float2 f3 = __bfloat1622float2(p[3]);
      return fmaf(f0.x, xa.x, fmaf(f0.y, xa.y, fmaf(f1.x, xa.z, fmaf(f1.y, xa.w,
             fmaf(f2.x, xb.x, fmaf(f2.y, xb.y, fmaf(f3.x, xb.z, f3.y * xb.w)))))));
    };
    a0 += dot8(fn0[u]);
    a1 += dot8(fn1[u]);
    a2 += dot8(fn2[u]);
  }
  a0 = warp_sum(a0);
  a1 = warp_sum(a1);
  a2 = warp_sum(a2);
  if (lane == 0) {
    out[o0 + 0] = a0;
    out[o0 + 1] = a1;
    out[o0 + 2] = a2;
  }
}

__device__ __forceinline__ void mma_bf16_mhc(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Fast Tensor-Core tiled pre_partial for TP=4 (nc == 4096) when M >= 16:
// Grid: ((M + 31) / 32), 192 threads (6 warps = 2 row-halves x 3 output-blocks of 8 = 24 outputs).
// Reads fn_slice [24, 4096] 32x fewer times and executes all 24 dots on BF16 tensor cores!
__global__ void __launch_bounds__(192) k_pre_partial_4096_tc(
    const float* __restrict__ streams, int M, const __nv_bfloat16* __restrict__ fn_slice,
    int c0, float* __restrict__ partial28) {
  constexpr int BM = 32, BK = 64;
  const int m0 = blockIdx.x * BM;
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int wm = warp / 3;   // 0..1 -> 16 rows
  const int wn = warp % 3;   // 0..2 -> 8 outputs (total 24)
  const int g = lane >> 2, t = lane & 3;

  __shared__ __nv_bfloat16 sA[BM][BK + 8];
  __shared__ __nv_bfloat16 sB[kMix][BK + 8];
  __shared__ float s_sq[BM];

  if (tid < BM) s_sq[tid] = 0.f;
  __syncthreads();

  float acc[4] = {0.f, 0.f, 0.f, 0.f};

  for (int k = 0; k < kH; k += BK) {
    // Load sA [32, 64] from float streams (32 * 16 = 512 float4s across 192 threads) + exact FP32 sqrsum!
    for (int idx = tid; idx < BM * (BK / 4); idx += 192) {
      const int r = idx >> 4;        // 0..31
      const int c4 = idx & 15;       // 0..15 (float4 index in BK=64)
      const int row = m0 + r;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      float sq = 0.f;
      if (row < M) {
        v = reinterpret_cast<const float4*>(streams + (size_t)row * kFlat + c0 + k)[c4];
        sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)));
      }
      // 16-lane reduction within half-warp (c4 = 0..15 share the same row r!)
#pragma unroll
      for (int o = 8; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
      if (c4 == 0 && row < M) s_sq[r] += sq;
      __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
      __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
      *reinterpret_cast<__nv_bfloat162*>(&sA[r][c4 * 4 + 0]) = b0;
      *reinterpret_cast<__nv_bfloat162*>(&sA[r][c4 * 4 + 2]) = b1;
    }
    // Load sB [24, 64] from bf16 fn_slice (24 * 8 = 192 uint4s -> 1 uint4 per thread!)
    {
      const int o = tid >> 3;        // 0..23
      const int u = tid & 7;         // 0..7 (uint4 = 8 bf16)
      *reinterpret_cast<uint4*>(&sB[o][u * 8]) =
          reinterpret_cast<const uint4*>(fn_slice + (size_t)o * kH + k)[u];
    }
    __syncthreads();

    const int ar0 = wm * 16 + g;
    const int ar1 = ar0 + 8;
    const int bo = wn * 8 + g;
#pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sA[ar0][kk + 2 * t]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sA[ar1][kk + 2 * t]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sA[ar0][kk + 2 * t + 8]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sA[ar1][kk + 2 * t + 8]);
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sB[bo][kk + 2 * t]);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sB[bo][kk + 2 * t + 8]);
      mma_bf16_mhc(acc, a0, a1, a2, a3, b0, b1);
    }
    __syncthreads();
  }

  const int r0 = m0 + wm * 16 + g;
  const int r1 = r0 + 8;
  const int col = wn * 8 + 2 * t;
  if (r0 < M) {
    float* out0 = partial28 + (size_t)r0 * kPartialStride;
    out0[col + 0] = acc[0];
    out0[col + 1] = acc[1];
  }
  if (r1 < M) {
    float* out1 = partial28 + (size_t)r1 * kPartialStride;
    out1[col + 0] = acc[2];
    out1[col + 1] = acc[3];
  }
  if (tid < BM && m0 + tid < M) {
    float* out = partial28 + (size_t)(m0 + tid) * kPartialStride;
    out[24] = s_sq[tid];
    out[25] = 0.f;
    out[26] = 0.f;
    out[27] = 0.f;
  }
}

// Generic fallback for single-rank test (nc == 16384 or arbitrary): writes stride-28 partial directly.
__global__ void __launch_bounds__(256) k_pre_partial_generic(
    const float* __restrict__ streams, int M, const __nv_bfloat16* __restrict__ fn_slice,
    int c0, int c1, float* __restrict__ partial28) {
  const int o = blockIdx.x, m = blockIdx.y, tid = threadIdx.x;
  const int nc = c1 - c0;
  const float* x = streams + (size_t)m * kFlat + c0;
  float acc = 0.f;
  if (o < kMix) {
    const __nv_bfloat16* w = fn_slice + (size_t)o * nc;
    for (int i = tid; i < nc; i += 256) acc = fmaf(__bfloat162float(w[i]), x[i], acc);
  } else {
    for (int i = tid; i < nc; i += 256) acc = fmaf(x[i], x[i], acc);
  }
  __shared__ float s_w[8];
  acc = warp_sum(acc);
  if ((tid & 31) == 0) s_w[tid >> 5] = acc;
  __syncthreads();
  if (tid < 32) {
    float v = (tid < 8) ? s_w[tid] : 0.f;
    v = warp_sum(v);
    if (tid == 0) {
      float* out = partial28 + (size_t)m * kPartialStride;
      out[o] = v;
      if (o == 24) { out[25] = 0.f; out[26] = 0.f; out[27] = 0.f; }
    }
  }
}

__global__ void __launch_bounds__(256) k_pre_finish_norm(
    const float* __restrict__ partial28, const float* __restrict__ streams,
    const float* __restrict__ base, const float* __restrict__ scale,
    const __nv_bfloat16* __restrict__ norm_w, int M,
    float* __restrict__ pre_out, float* __restrict__ post_out, float* __restrict__ comb_out,
    __nv_bfloat16* __restrict__ sublayer_in) {
  const int m = blockIdx.x, tid = threadIdx.x;
  __shared__ float s_pre[4], s_sq[8];

  if (tid == 0) {
    const float* p = partial28 + (size_t)m * kPartialStride;
    const float r = rsqrtf(p[24] * (1.0f / kFlat) + kRmsEps);
    const float sc0 = scale[0], sc1 = scale[1], sc2 = scale[2];
    float* po = pre_out + (size_t)m * 4;
    float* qo = post_out + (size_t)m * 4;
    float* co = comb_out + (size_t)m * 16;

    for (int i = 0; i < 4; ++i) {
      float v = sigm(p[i] * r * sc0 + base[i]) + kHcEps;
      po[i] = v;
      s_pre[i] = v;
    }
    for (int i = 0; i < 4; ++i) {
      qo[i] = 2.0f * sigm(p[4 + i] * r * sc1 + base[4 + i]);
    }
    float c[16];
    for (int row = 0; row < 4; ++row) {
      float mx = -INFINITY, rs = 0.f;
      for (int col = 0; col < 4; ++col) {
        c[row * 4 + col] = p[8 + row * 4 + col] * r * sc2 + base[8 + row * 4 + col];
        mx = fmaxf(mx, c[row * 4 + col]);
      }
      for (int col = 0; col < 4; ++col) {
        c[row * 4 + col] = expf(c[row * 4 + col] - mx);
        rs += c[row * 4 + col];
      }
      const float inv = 1.0f / rs;
      for (int col = 0; col < 4; ++col) c[row * 4 + col] = c[row * 4 + col] * inv + kHcEps;
    }
    for (int it = 0; it < kSinkhornIters; ++it) {
      if (it > 0) {
        for (int row = 0; row < 4; ++row) {
          float rs = c[row * 4 + 0] + c[row * 4 + 1] + c[row * 4 + 2] + c[row * 4 + 3];
          float inv = 1.0f / (rs + kHcEps);
          for (int col = 0; col < 4; ++col) c[row * 4 + col] *= inv;
        }
      }
      for (int col = 0; col < 4; ++col) {
        float cs = c[0 * 4 + col] + c[1 * 4 + col] + c[2 * 4 + col] + c[3 * 4 + col];
        float inv = 1.0f / (cs + kHcEps);
        for (int row = 0; row < 4; ++row) c[row * 4 + col] *= inv;
      }
    }
    for (int i = 0; i < 16; ++i) co[i] = c[i];
  }
  __syncthreads();

  const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
  const float4* sr0 = reinterpret_cast<const float4*>(streams + (size_t)m * kFlat + 0 * kH);
  const float4* sr1 = reinterpret_cast<const float4*>(streams + (size_t)m * kFlat + 1 * kH);
  const float4* sr2 = reinterpret_cast<const float4*>(streams + (size_t)m * kFlat + 2 * kH);
  const float4* sr3 = reinterpret_cast<const float4*>(streams + (size_t)m * kFlat + 3 * kH);

  float4 vals[4];
  float sq = 0.f;
#pragma unroll
  for (int idx = 0; idx < 4; ++idx) {
    const int i4 = tid + idx * 256;
    float4 a0 = sr0[i4], a1 = sr1[i4], a2 = sr2[i4], a3 = sr3[i4];
    float4 v;
    v.x = fmaf(p0, a0.x, fmaf(p1, a1.x, fmaf(p2, a2.x, p3 * a3.x)));
    v.y = fmaf(p0, a0.y, fmaf(p1, a1.y, fmaf(p2, a2.y, p3 * a3.y)));
    v.z = fmaf(p0, a0.z, fmaf(p1, a1.z, fmaf(p2, a2.z, p3 * a3.z)));
    v.w = fmaf(p0, a0.w, fmaf(p1, a1.w, fmaf(p2, a2.w, p3 * a3.w)));
    vals[idx] = v;
    sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
  }
  sq = warp_sum(sq);
  if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
  __syncthreads();
  if (tid < 32) {
    float v = tid < 8 ? s_sq[tid] : 0.f;
    v = warp_sum(v);
    if (tid == 0) s_sq[0] = rsqrtf(v * (1.0f / kH) + kRmsEps);
  }
  __syncthreads();
  const float inv = s_sq[0];
  const uint2* nw4 = reinterpret_cast<const uint2*>(norm_w);
  uint2* out4 = reinterpret_cast<uint2*>(sublayer_in + (size_t)m * kH);
#pragma unroll
  for (int idx = 0; idx < 4; ++idx) {
    const int i4 = tid + idx * 256;
    uint2 wr = nw4[i4];
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wr);
    float2 w0 = __bfloat1622float2(wp[0]);
    float2 w1 = __bfloat1622float2(wp[1]);
    float4 v = vals[idx];
    __nv_bfloat162 o0 = __floats2bfloat162_rn(v.x * inv * w0.x, v.y * inv * w0.y);
    __nv_bfloat162 o1 = __floats2bfloat162_rn(v.z * inv * w1.x, v.w * inv * w1.y);
    uint2 packed;
    reinterpret_cast<__nv_bfloat162*>(&packed)[0] = o0;
    reinterpret_cast<__nv_bfloat162*>(&packed)[1] = o1;
    out4[i4] = packed;
  }
}

__global__ void __launch_bounds__(256) k_post_update(
    float* __restrict__ streams, const float* __restrict__ post, const float* __restrict__ comb,
    const float* __restrict__ y, int M) {
  const int m = blockIdx.y;
  const int i4 = blockIdx.x * blockDim.x + threadIdx.x;  // 0..1023
  if (m >= M || i4 >= (kH / 4)) return;
  float4* sr0 = reinterpret_cast<float4*>(streams + (size_t)m * kFlat + 0 * kH);
  float4* sr1 = reinterpret_cast<float4*>(streams + (size_t)m * kFlat + 1 * kH);
  float4* sr2 = reinterpret_cast<float4*>(streams + (size_t)m * kFlat + 2 * kH);
  float4* sr3 = reinterpret_cast<float4*>(streams + (size_t)m * kFlat + 3 * kH);
  const float4 o0 = sr0[i4], o1 = sr1[i4], o2 = sr2[i4], o3 = sr3[i4];
  const float4 yv = reinterpret_cast<const float4*>(y + (size_t)m * kH)[i4];
  const float* po = post + (size_t)m * 4;
  const float* cb = comb + (size_t)m * 16;
  auto upd = [&](int dst) -> float4 {
    const float c0 = cb[0 * 4 + dst], c1 = cb[1 * 4 + dst], c2 = cb[2 * 4 + dst], c3 = cb[3 * 4 + dst], pd = po[dst];
    return make_float4(
        fmaf(pd, yv.x, fmaf(c0, o0.x, fmaf(c1, o1.x, fmaf(c2, o2.x, c3 * o3.x)))),
        fmaf(pd, yv.y, fmaf(c0, o0.y, fmaf(c1, o1.y, fmaf(c2, o2.y, c3 * o3.y)))),
        fmaf(pd, yv.z, fmaf(c0, o0.z, fmaf(c1, o1.z, fmaf(c2, o2.z, c3 * o3.z)))),
        fmaf(pd, yv.w, fmaf(c0, o0.w, fmaf(c1, o1.w, fmaf(c2, o2.w, c3 * o3.w)))));
  };
  sr0[i4] = upd(0);
  sr1[i4] = upd(1);
  sr2[i4] = upd(2);
  sr3[i4] = upd(3);
}

__global__ void __launch_bounds__(256) k_post_update_bf16(
    float* __restrict__ streams, const float* __restrict__ post, const float* __restrict__ comb,
    const __nv_bfloat16* __restrict__ y, int M) {
  const int m = blockIdx.y;
  const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= M || i4 >= (kH / 4)) return;
  float4* sr0 = reinterpret_cast<float4*>(streams + (size_t)m * kFlat + 0 * kH);
  float4* sr1 = reinterpret_cast<float4*>(streams + (size_t)m * kFlat + 1 * kH);
  float4* sr2 = reinterpret_cast<float4*>(streams + (size_t)m * kFlat + 2 * kH);
  float4* sr3 = reinterpret_cast<float4*>(streams + (size_t)m * kFlat + 3 * kH);
  const float4 o0 = sr0[i4], o1 = sr1[i4], o2 = sr2[i4], o3 = sr3[i4];
  uint2 yr = reinterpret_cast<const uint2*>(y + (size_t)m * kH)[i4];
  const __nv_bfloat162* yp = reinterpret_cast<const __nv_bfloat162*>(&yr);
  float2 y0 = __bfloat1622float2(yp[0]), y1 = __bfloat1622float2(yp[1]);
  const float4 yv = make_float4(y0.x, y0.y, y1.x, y1.y);
  const float* po = post + (size_t)m * 4;
  const float* cb = comb + (size_t)m * 16;
  auto upd = [&](int dst) -> float4 {
    const float c0 = cb[0 * 4 + dst], c1 = cb[1 * 4 + dst], c2 = cb[2 * 4 + dst], c3 = cb[3 * 4 + dst], pd = po[dst];
    return make_float4(
        fmaf(pd, yv.x, fmaf(c0, o0.x, fmaf(c1, o1.x, fmaf(c2, o2.x, c3 * o3.x)))),
        fmaf(pd, yv.y, fmaf(c0, o0.y, fmaf(c1, o1.y, fmaf(c2, o2.y, c3 * o3.y)))),
        fmaf(pd, yv.z, fmaf(c0, o0.z, fmaf(c1, o1.z, fmaf(c2, o2.z, c3 * o3.z)))),
        fmaf(pd, yv.w, fmaf(c0, o0.w, fmaf(c1, o1.w, fmaf(c2, o2.w, c3 * o3.w)))));
  };
  sr0[i4] = upd(0);
  sr1[i4] = upd(1);
  sr2[i4] = upd(2);
  sr3[i4] = upd(3);
}

// Fused post_update_bf16 + optional capture_mean_bf16 + next pre_partial_4096 (single DRAM pass for decode M < 16!)
// Grid: (1, M), 256 threads (8 warps). Bit-identical to post_update_bf16 + pre_partial_4096!
__global__ void __launch_bounds__(256) k_post_and_pre_partial_4096(
    float* __restrict__ streams, const float* __restrict__ post, const float* __restrict__ comb,
    const __nv_bfloat16* __restrict__ y, int M,
    const __nv_bfloat16* __restrict__ next_fn_slice, int rank, float* __restrict__ partial28,
    __nv_bfloat16* __restrict__ out_mean, int n_taps, int tap_idx) {
  const int m = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  __shared__ float sx[kH];
  __shared__ float s_sq[8];

  float4* sr0 = reinterpret_cast<float4*>(streams + (size_t)m * kFlat + 0 * kH);
  float4* sr1 = reinterpret_cast<float4*>(streams + (size_t)m * kFlat + 1 * kH);
  float4* sr2 = reinterpret_cast<float4*>(streams + (size_t)m * kFlat + 2 * kH);
  float4* sr3 = reinterpret_cast<float4*>(streams + (size_t)m * kFlat + 3 * kH);
  const uint2* yr4 = reinterpret_cast<const uint2*>(y + (size_t)m * kH);
  uint2* mean4 = out_mean ? reinterpret_cast<uint2*>(out_mean + ((size_t)m * n_taps + tap_idx) * kH) : nullptr;
  float4* sx4 = reinterpret_cast<float4*>(sx);

  const float* po = post + (size_t)m * 4;
  const float* cb = comb + (size_t)m * 16;
  const float p0 = po[0], p1 = po[1], p2 = po[2], p3 = po[3];
  const float c00 = cb[0],  c10 = cb[4],  c20 = cb[8],  c30 = cb[12];
  const float c01 = cb[1],  c11 = cb[5],  c21 = cb[9],  c31 = cb[13];
  const float c02 = cb[2],  c12 = cb[6],  c22 = cb[10], c32 = cb[14];
  const float c03 = cb[3],  c13 = cb[7],  c23 = cb[11], c33 = cb[15];

  float sq = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int i4 = tid + i * 256;
    const float4 o0 = sr0[i4], o1 = sr1[i4], o2 = sr2[i4], o3 = sr3[i4];
    uint2 yr = yr4[i4];
    const __nv_bfloat162* yp = reinterpret_cast<const __nv_bfloat162*>(&yr);
    float2 y0 = __bfloat1622float2(yp[0]), y1 = __bfloat1622float2(yp[1]);
    const float4 yv = make_float4(y0.x, y0.y, y1.x, y1.y);

    float4 u0 = make_float4(
        fmaf(p0, yv.x, fmaf(c00, o0.x, fmaf(c10, o1.x, fmaf(c20, o2.x, c30 * o3.x)))),
        fmaf(p0, yv.y, fmaf(c00, o0.y, fmaf(c10, o1.y, fmaf(c20, o2.y, c30 * o3.y)))),
        fmaf(p0, yv.z, fmaf(c00, o0.z, fmaf(c10, o1.z, fmaf(c20, o2.z, c30 * o3.z)))),
        fmaf(p0, yv.w, fmaf(c00, o0.w, fmaf(c10, o1.w, fmaf(c20, o2.w, c30 * o3.w)))));
    float4 u1 = make_float4(
        fmaf(p1, yv.x, fmaf(c01, o0.x, fmaf(c11, o1.x, fmaf(c21, o2.x, c31 * o3.x)))),
        fmaf(p1, yv.y, fmaf(c01, o0.y, fmaf(c11, o1.y, fmaf(c21, o2.y, c31 * o3.y)))),
        fmaf(p1, yv.z, fmaf(c01, o0.z, fmaf(c11, o1.z, fmaf(c21, o2.z, c31 * o3.z)))),
        fmaf(p1, yv.w, fmaf(c01, o0.w, fmaf(c11, o1.w, fmaf(c21, o2.w, c31 * o3.w)))));
    float4 u2 = make_float4(
        fmaf(p2, yv.x, fmaf(c02, o0.x, fmaf(c12, o1.x, fmaf(c22, o2.x, c32 * o3.x)))),
        fmaf(p2, yv.y, fmaf(c02, o0.y, fmaf(c12, o1.y, fmaf(c22, o2.y, c32 * o3.y)))),
        fmaf(p2, yv.z, fmaf(c02, o0.z, fmaf(c12, o1.z, fmaf(c22, o2.z, c32 * o3.z)))),
        fmaf(p2, yv.w, fmaf(c02, o0.w, fmaf(c12, o1.w, fmaf(c22, o2.w, c32 * o3.w)))));
    float4 u3 = make_float4(
        fmaf(p3, yv.x, fmaf(c03, o0.x, fmaf(c13, o1.x, fmaf(c23, o2.x, c33 * o3.x)))),
        fmaf(p3, yv.y, fmaf(c03, o0.y, fmaf(c13, o1.y, fmaf(c23, o2.y, c33 * o3.y)))),
        fmaf(p3, yv.z, fmaf(c03, o0.z, fmaf(c13, o1.z, fmaf(c23, o2.z, c33 * o3.z)))),
        fmaf(p3, yv.w, fmaf(c03, o0.w, fmaf(c13, o1.w, fmaf(c23, o2.w, c33 * o3.w)))));

    sr0[i4] = u0;
    sr1[i4] = u1;
    sr2[i4] = u2;
    sr3[i4] = u3;

    if (mean4) {
      uint2 mp;
      reinterpret_cast<__nv_bfloat162*>(&mp)[0] = __floats2bfloat162_rn(
          0.25f * (u0.x + u1.x + u2.x + u3.x), 0.25f * (u0.y + u1.y + u2.y + u3.y));
      reinterpret_cast<__nv_bfloat162*>(&mp)[1] = __floats2bfloat162_rn(
          0.25f * (u0.z + u1.z + u2.z + u3.z), 0.25f * (u0.w + u1.w + u2.w + u3.w));
      mean4[i4] = mp;
    }

    const float4 v = (rank == 0) ? u0 : (rank == 1) ? u1 : (rank == 2) ? u2 : u3;
    sx4[i4] = v;
    sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
  }

  sq = warp_sum(sq);
  if (lane == 0) s_sq[warp] = sq;
  __syncthreads();

  float* out = partial28 + (size_t)m * kPartialStride;
  if (tid == 0) {
    float tot = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_sq[w];
    out[24] = tot;
    out[25] = 0.f;
    out[26] = 0.f;
    out[27] = 0.f;
  }

  const int o0 = warp * 3;
  const uint4* fn0 = reinterpret_cast<const uint4*>(next_fn_slice + (size_t)(o0 + 0) * kH);
  const uint4* fn1 = reinterpret_cast<const uint4*>(next_fn_slice + (size_t)(o0 + 1) * kH);
  const uint4* fn2 = reinterpret_cast<const uint4*>(next_fn_slice + (size_t)(o0 + 2) * kH);
  float a0 = 0.f, a1 = 0.f, a2 = 0.f;

#pragma unroll 4
  for (int k = 0; k < 16; ++k) {
    const int u = lane + k * 32;
    const float4 xa = sx4[2 * u + 0];
    const float4 xb = sx4[2 * u + 1];
    auto dot8 = [&](uint4 raw) -> float {
      const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
      float2 f0 = __bfloat1622float2(p[0]);
      float2 f1 = __bfloat1622float2(p[1]);
      float2 f2 = __bfloat1622float2(p[2]);
      float2 f3 = __bfloat1622float2(p[3]);
      return fmaf(f0.x, xa.x, fmaf(f0.y, xa.y, fmaf(f1.x, xa.z, fmaf(f1.y, xa.w,
             fmaf(f2.x, xb.x, fmaf(f2.y, xb.y, fmaf(f3.x, xb.z, f3.y * xb.w)))))));
    };
    a0 += dot8(fn0[u]);
    a1 += dot8(fn1[u]);
    a2 += dot8(fn2[u]);
  }
  a0 = warp_sum(a0);
  a1 = warp_sum(a1);
  a2 = warp_sum(a2);
  if (lane == 0) {
    out[o0 + 0] = a0;
    out[o0 + 1] = a1;
    out[o0 + 2] = a2;
  }
}

__global__ void __launch_bounds__(256) k_capture_mean_bf16(
    const float* __restrict__ streams, int M, __nv_bfloat16* __restrict__ out, int n_taps, int tap_idx) {
  const int m = blockIdx.y, h = blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= M || h >= kH) return;
  const float* sr = streams + (size_t)m * kFlat;
  const float mv = 0.25f * (sr[0 * kH + h] + sr[1 * kH + h] + sr[2 * kH + h] + sr[3 * kH + h]);
  out[((size_t)m * n_taps + tap_idx) * kH + h] = __float2bfloat16_rn(mv);
}

__global__ void __launch_bounds__(256) k_final_collapse_norm(
    const float* __restrict__ streams, const __nv_bfloat16* __restrict__ norm_w, int M,
    __nv_bfloat16* __restrict__ out) {
  const int m = blockIdx.x, tid = threadIdx.x;
  const float* sr = streams + (size_t)m * kFlat;
  float vals[16];
  float sq = 0.f;
#pragma unroll
  for (int idx = 0; idx < 16; ++idx) {
    const int h = tid + idx * 256;
    const float mv = 0.25f * (sr[0 * kH + h] + sr[1 * kH + h] + sr[2 * kH + h] + sr[3 * kH + h]);
    vals[idx] = mv;
    sq = fmaf(mv, mv, sq);
  }
  __shared__ float s_sq[8];
  sq = warp_sum(sq);
  if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
  __syncthreads();
  if (tid < 32) {
    float v = tid < 8 ? s_sq[tid] : 0.f;
    v = warp_sum(v);
    if (tid == 0) s_sq[0] = rsqrtf(v * (1.0f / kH) + kRmsEps);
  }
  __syncthreads();
  const float inv = s_sq[0];
  __nv_bfloat16* dst = out + (size_t)m * kH;
#pragma unroll
  for (int idx = 0; idx < 16; ++idx) {
    const int h = tid + idx * 256;
    dst[h] = __float2bfloat16_rn(vals[idx] * inv * __bfloat162float(norm_w[h]));
  }
}

// ---- Sequence-Parallel BF16 mHC kernels (prefill: each rank owns n_local <= Q rows in BF16!) ----
__global__ void __launch_bounds__(256) k_embed_broadcast_sp_bf16(
    const __nv_bfloat16* __restrict__ emb, const int32_t* __restrict__ tok, int n_local,
    __nv_bfloat16* __restrict__ streams_sp) {
  const int m = blockIdx.y;
  const int i8 = blockIdx.x * blockDim.x + threadIdx.x;  // 0..511 uint4s (8 bf16 each)
  if (m >= n_local || i8 >= (kH / 8)) return;
  const uint4 v = reinterpret_cast<const uint4*>(emb + (size_t)tok[m] * kH)[i8];
  __nv_bfloat16* dst = streams_sp + (size_t)m * kFlat;
  reinterpret_cast<uint4*>(dst + 0 * kH)[i8] = v;
  reinterpret_cast<uint4*>(dst + 1 * kH)[i8] = v;
  reinterpret_cast<uint4*>(dst + 2 * kH)[i8] = v;
  reinterpret_cast<uint4*>(dst + 3 * kH)[i8] = v;
}

__global__ void __launch_bounds__(256) k_broadcast_rows_sp_bf16(
    const __nv_bfloat16* __restrict__ x, int n_rows, __nv_bfloat16* __restrict__ streams_sp) {
  const int m = blockIdx.y;
  const int i8 = blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= n_rows || i8 >= (kH / 8)) return;
  const uint4 v = reinterpret_cast<const uint4*>(x + (size_t)m * kH)[i8];
  __nv_bfloat16* dst = streams_sp + (size_t)m * kFlat;
  reinterpret_cast<uint4*>(dst + 0 * kH)[i8] = v;
  reinterpret_cast<uint4*>(dst + 1 * kH)[i8] = v;
  reinterpret_cast<uint4*>(dst + 2 * kH)[i8] = v;
  reinterpret_cast<uint4*>(dst + 3 * kH)[i8] = v;
}

// Complete partial28 for n_local BF16 rows using fn_full [4][24][4096] on BF16 Tensor Cores (ZERO mhc_ar!)
// Grid: ((n_local + 31) / 32), 192 threads (6 warps = 2 row-halves x 3 output-blocks of 8 = 24 outputs).
__global__ void __launch_bounds__(192) k_pre_partial_sp_tc(
    const __nv_bfloat16* __restrict__ streams_sp, int n_local,
    const __nv_bfloat16* __restrict__ fn_full, float* __restrict__ partial28) {
  constexpr int BM = 32, BK = 64;
  const int m0 = blockIdx.x * BM;
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int wm = warp / 3;
  const int wn = warp % 3;
  const int g = lane >> 2, t = lane & 3;

  __shared__ __nv_bfloat16 sA[BM][BK + 8];
  __shared__ __nv_bfloat16 sB[kMix][BK + 8];
  __shared__ float s_sq[BM];

  if (tid < BM) s_sq[tid] = 0.f;
  __syncthreads();

  float acc[4] = {0.f, 0.f, 0.f, 0.f};

  for (int st_i = 0; st_i < 4; ++st_i) {
    const __nv_bfloat16* fn_s = fn_full + (size_t)st_i * kMix * kH;
    for (int k = 0; k < kH; k += BK) {
      // Load sA [32, 64] BF16 (32 * 8 = 256 uint4s across 192 threads) + exact FP32 sqrsum!
      for (int idx = tid; idx < BM * (BK / 8); idx += 192) {
        const int r = idx >> 3;      // 0..31
        const int u = idx & 7;       // 0..7 (uint4 = 8 bf16)
        const int row = m0 + r;
        uint4 raw = make_uint4(0, 0, 0, 0);
        float sq = 0.f;
        if (row < n_local) {
          raw = reinterpret_cast<const uint4*>(streams_sp + (size_t)row * kFlat + st_i * kH + k)[u];
          const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(p[i]);
            sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
          }
        }
        // 8-lane reduction within quarter-warp (u = 0..7 share row r!)
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if (u == 0 && row < n_local) s_sq[r] += sq;
        *reinterpret_cast<uint4*>(&sA[r][u * 8]) = raw;
      }
      {
        const int o = tid >> 3;
        const int u = tid & 7;
        *reinterpret_cast<uint4*>(&sB[o][u * 8]) =
            reinterpret_cast<const uint4*>(fn_s + (size_t)o * kH + k)[u];
      }
      __syncthreads();

      const int ar0 = wm * 16 + g, ar1 = ar0 + 8;
      const int bo = wn * 8 + g;
#pragma unroll
      for (int kk = 0; kk < BK; kk += 16) {
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sA[ar0][kk + 2 * t]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sA[ar1][kk + 2 * t]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sA[ar0][kk + 2 * t + 8]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sA[ar1][kk + 2 * t + 8]);
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sB[bo][kk + 2 * t]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sB[bo][kk + 2 * t + 8]);
        mma_bf16_mhc(acc, a0, a1, a2, a3, b0, b1);
      }
      __syncthreads();
    }
  }

  const int r0 = m0 + wm * 16 + g, r1 = r0 + 8;
  const int col = wn * 8 + 2 * t;
  if (r0 < n_local) {
    float* out0 = partial28 + (size_t)r0 * kPartialStride;
    out0[col + 0] = acc[0];
    out0[col + 1] = acc[1];
  }
  if (r1 < n_local) {
    float* out1 = partial28 + (size_t)r1 * kPartialStride;
    out1[col + 0] = acc[2];
    out1[col + 1] = acc[3];
  }
  if (tid < BM && m0 + tid < n_local) {
    float* out = partial28 + (size_t)(m0 + tid) * kPartialStride;
    out[24] = s_sq[tid];
    out[25] = out[26] = out[27] = 0.f;
  }
}

__global__ void __launch_bounds__(256) k_pre_finish_norm_sp_bf16(
    const float* __restrict__ partial28, const __nv_bfloat16* __restrict__ streams_sp,
    const float* __restrict__ base, const float* __restrict__ scale,
    const __nv_bfloat16* __restrict__ norm_w, int n_local,
    float* __restrict__ pre_out, float* __restrict__ post_out, float* __restrict__ comb_out,
    __nv_bfloat16* __restrict__ sublayer_in) {
  const int m = blockIdx.x, tid = threadIdx.x;
  __shared__ float s_pre[4], s_sq[8];

  if (tid == 0) {
    const float* p = partial28 + (size_t)m * kPartialStride;
    const float r = rsqrtf(p[24] * (1.0f / kFlat) + kRmsEps);
    const float sc0 = scale[0], sc1 = scale[1], sc2 = scale[2];
    float* po = pre_out + (size_t)m * 4;
    float* qo = post_out + (size_t)m * 4;
    float* co = comb_out + (size_t)m * 16;

    for (int i = 0; i < 4; ++i) {
      float v = sigm(p[i] * r * sc0 + base[i]) + kHcEps;
      po[i] = v;
      s_pre[i] = v;
    }
    for (int i = 0; i < 4; ++i) qo[i] = 2.0f * sigm(p[4 + i] * r * sc1 + base[4 + i]);
    float c[16];
    for (int row = 0; row < 4; ++row) {
      float mx = -INFINITY, rs = 0.f;
      for (int col = 0; col < 4; ++col) {
        c[row * 4 + col] = p[8 + row * 4 + col] * r * sc2 + base[8 + row * 4 + col];
        mx = fmaxf(mx, c[row * 4 + col]);
      }
      for (int col = 0; col < 4; ++col) {
        c[row * 4 + col] = expf(c[row * 4 + col] - mx);
        rs += c[row * 4 + col];
      }
      const float inv = 1.0f / rs;
      for (int col = 0; col < 4; ++col) c[row * 4 + col] = c[row * 4 + col] * inv + kHcEps;
    }
    for (int it = 0; it < kSinkhornIters; ++it) {
      if (it > 0) {
        for (int row = 0; row < 4; ++row) {
          float rs = c[row * 4 + 0] + c[row * 4 + 1] + c[row * 4 + 2] + c[row * 4 + 3];
          float inv = 1.0f / (rs + kHcEps);
          for (int col = 0; col < 4; ++col) c[row * 4 + col] *= inv;
        }
      }
      for (int col = 0; col < 4; ++col) {
        float cs = c[0 * 4 + col] + c[1 * 4 + col] + c[2 * 4 + col] + c[3 * 4 + col];
        float inv = 1.0f / (cs + kHcEps);
        for (int row = 0; row < 4; ++row) c[row * 4 + col] *= inv;
      }
    }
    for (int i = 0; i < 16; ++i) co[i] = c[i];
  }
  __syncthreads();

  const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
  const uint2* sr0 = reinterpret_cast<const uint2*>(streams_sp + (size_t)m * kFlat + 0 * kH);
  const uint2* sr1 = reinterpret_cast<const uint2*>(streams_sp + (size_t)m * kFlat + 1 * kH);
  const uint2* sr2 = reinterpret_cast<const uint2*>(streams_sp + (size_t)m * kFlat + 2 * kH);
  const uint2* sr3 = reinterpret_cast<const uint2*>(streams_sp + (size_t)m * kFlat + 3 * kH);

  float4 vals[4];
  float sq = 0.f;
#pragma unroll
  for (int idx = 0; idx < 4; ++idx) {
    const int i4 = tid + idx * 256;
    auto ld4 = [](uint2 u) -> float4 {
      const __nv_bfloat162* q = reinterpret_cast<const __nv_bfloat162*>(&u);
      float2 a = __bfloat1622float2(q[0]), b = __bfloat1622float2(q[1]);
      return make_float4(a.x, a.y, b.x, b.y);
    };
    float4 a0 = ld4(sr0[i4]), a1 = ld4(sr1[i4]), a2 = ld4(sr2[i4]), a3 = ld4(sr3[i4]);
    float4 v;
    v.x = fmaf(p0, a0.x, fmaf(p1, a1.x, fmaf(p2, a2.x, p3 * a3.x)));
    v.y = fmaf(p0, a0.y, fmaf(p1, a1.y, fmaf(p2, a2.y, p3 * a3.y)));
    v.z = fmaf(p0, a0.z, fmaf(p1, a1.z, fmaf(p2, a2.z, p3 * a3.z)));
    v.w = fmaf(p0, a0.w, fmaf(p1, a1.w, fmaf(p2, a2.w, p3 * a3.w)));
    vals[idx] = v;
    sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
  }
  sq = warp_sum(sq);
  if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
  __syncthreads();
  if (tid < 32) {
    float v = tid < 8 ? s_sq[tid] : 0.f;
    v = warp_sum(v);
    if (tid == 0) s_sq[0] = rsqrtf(v * (1.0f / kH) + kRmsEps);
  }
  __syncthreads();
  const float inv = s_sq[0];
  const uint2* nw4 = reinterpret_cast<const uint2*>(norm_w);
  uint2* out4 = reinterpret_cast<uint2*>(sublayer_in + (size_t)m * kH);
#pragma unroll
  for (int idx = 0; idx < 4; ++idx) {
    const int i4 = tid + idx * 256;
    uint2 wr = nw4[i4];
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wr);
    float2 w0 = __bfloat1622float2(wp[0]), w1 = __bfloat1622float2(wp[1]);
    float4 v = vals[idx];
    uint2 packed;
    reinterpret_cast<__nv_bfloat162*>(&packed)[0] = __floats2bfloat162_rn(v.x * inv * w0.x, v.y * inv * w0.y);
    reinterpret_cast<__nv_bfloat162*>(&packed)[1] = __floats2bfloat162_rn(v.z * inv * w1.x, v.w * inv * w1.y);
    out4[i4] = packed;
  }
}

__global__ void __launch_bounds__(256) k_post_update_sp_bf16(
    __nv_bfloat16* __restrict__ streams_sp, const float* __restrict__ post, const float* __restrict__ comb,
    const __nv_bfloat16* __restrict__ y, int n_local) {
  const int m = blockIdx.y;
  const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= n_local || i4 >= (kH / 4)) return;
  uint2* sr0 = reinterpret_cast<uint2*>(streams_sp + (size_t)m * kFlat + 0 * kH);
  uint2* sr1 = reinterpret_cast<uint2*>(streams_sp + (size_t)m * kFlat + 1 * kH);
  uint2* sr2 = reinterpret_cast<uint2*>(streams_sp + (size_t)m * kFlat + 2 * kH);
  uint2* sr3 = reinterpret_cast<uint2*>(streams_sp + (size_t)m * kFlat + 3 * kH);
  auto ld4 = [](uint2 u) -> float4 {
    const __nv_bfloat162* q = reinterpret_cast<const __nv_bfloat162*>(&u);
    float2 a = __bfloat1622float2(q[0]), b = __bfloat1622float2(q[1]);
    return make_float4(a.x, a.y, b.x, b.y);
  };
  auto st4 = [](float4 v) -> uint2 {
    uint2 u;
    reinterpret_cast<__nv_bfloat162*>(&u)[0] = __floats2bfloat162_rn(v.x, v.y);
    reinterpret_cast<__nv_bfloat162*>(&u)[1] = __floats2bfloat162_rn(v.z, v.w);
    return u;
  };
  const float4 o0 = ld4(sr0[i4]), o1 = ld4(sr1[i4]), o2 = ld4(sr2[i4]), o3 = ld4(sr3[i4]);
  const float4 yv = ld4(reinterpret_cast<const uint2*>(y + (size_t)m * kH)[i4]);
  const float* po = post + (size_t)m * 4;
  const float* cb = comb + (size_t)m * 16;
  auto upd = [&](int dst) -> uint2 {
    const float c0 = cb[0 * 4 + dst], c1 = cb[1 * 4 + dst], c2 = cb[2 * 4 + dst], c3 = cb[3 * 4 + dst], pd = po[dst];
    return st4(make_float4(
        fmaf(pd, yv.x, fmaf(c0, o0.x, fmaf(c1, o1.x, fmaf(c2, o2.x, c3 * o3.x)))),
        fmaf(pd, yv.y, fmaf(c0, o0.y, fmaf(c1, o1.y, fmaf(c2, o2.y, c3 * o3.y)))),
        fmaf(pd, yv.z, fmaf(c0, o0.z, fmaf(c1, o1.z, fmaf(c2, o2.z, c3 * o3.z)))),
        fmaf(pd, yv.w, fmaf(c0, o0.w, fmaf(c1, o1.w, fmaf(c2, o2.w, c3 * o3.w))))));
  };
  sr0[i4] = upd(0);
  sr1[i4] = upd(1);
  sr2[i4] = upd(2);
  sr3[i4] = upd(3);
}

__global__ void __launch_bounds__(256) k_capture_mean_sp_bf16(
    const __nv_bfloat16* __restrict__ streams_sp, int n_local,
    __nv_bfloat16* __restrict__ out, int n_taps, int tap_idx) {
  const int m = blockIdx.y, h = blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= n_local || h >= kH) return;
  const __nv_bfloat16* sr = streams_sp + (size_t)m * kFlat;
  const float mv = 0.25f * (__bfloat162float(sr[0 * kH + h]) + __bfloat162float(sr[1 * kH + h])
                          + __bfloat162float(sr[2 * kH + h]) + __bfloat162float(sr[3 * kH + h]));
  out[((size_t)m * n_taps + tap_idx) * kH + h] = __float2bfloat16_rn(mv);
}

__global__ void __launch_bounds__(256) k_final_collapse_norm_sp_bf16(
    const __nv_bfloat16* __restrict__ streams_sp, const __nv_bfloat16* __restrict__ norm_w,
    int row_idx, __nv_bfloat16* __restrict__ out) {
  const int tid = threadIdx.x;
  const __nv_bfloat16* sr = streams_sp + (size_t)row_idx * kFlat;
  float vals[16], sq = 0.f;
#pragma unroll
  for (int idx = 0; idx < 16; ++idx) {
    const int h = tid + idx * 256;
    const float mv = 0.25f * (__bfloat162float(sr[0 * kH + h]) + __bfloat162float(sr[1 * kH + h])
                            + __bfloat162float(sr[2 * kH + h]) + __bfloat162float(sr[3 * kH + h]));
    vals[idx] = mv;
    sq = fmaf(mv, mv, sq);
  }
  __shared__ float s_sq[8];
  sq = warp_sum(sq);
  if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
  __syncthreads();
  if (tid < 32) {
    float v = tid < 8 ? s_sq[tid] : 0.f;
    v = warp_sum(v);
    if (tid == 0) s_sq[0] = rsqrtf(v * (1.0f / kH) + kRmsEps);
  }
  __syncthreads();
  const float inv = s_sq[0];
#pragma unroll
  for (int idx = 0; idx < 16; ++idx) {
    const int h = tid + idx * 256;
    out[h] = __float2bfloat16_rn(vals[idx] * inv * __bfloat162float(norm_w[h]));
  }
}

}  // namespace

void alloc_state(State& s, int max_rows) {
  s.max_rows = max_rows;
  CUDA_CHECK(cudaMalloc(&s.streams, (size_t)max_rows * kFlat * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&s.pre,     (size_t)max_rows * 4 * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&s.post,    (size_t)max_rows * 4 * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&s.comb,    (size_t)max_rows * 16 * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&s.partial, (size_t)max_rows * kPartialStride * sizeof(float)));
}
void free_state(State& s) {
  if (s.streams) cudaFree(s.streams);
  if (s.pre) cudaFree(s.pre);
  if (s.post) cudaFree(s.post);
  if (s.comb) cudaFree(s.comb);
  if (s.partial) cudaFree(s.partial);
  s = State{};
}
void embed_broadcast(const __nv_bfloat16* emb_table, const int32_t* tokens, int M,
                     float* streams, cudaStream_t st) {
  k_embed_broadcast<<<dim3(kH / 256, M), 256, 0, st>>>(emb_table, tokens, M, streams);
}
void broadcast_rows(const __nv_bfloat16* x, int M, float* streams, cudaStream_t st) {
  k_broadcast_rows<<<dim3(kH / 256, M), 256, 0, st>>>(x, M, streams);
}
void overlay_rows(const __nv_bfloat16* x, int dst_row0, int n_rows, float* streams, cudaStream_t st) {
  if (n_rows <= 0) return;
  k_broadcast_rows<<<dim3(kH / 256, n_rows), 256, 0, st>>>(x, n_rows, streams + (size_t)dst_row0 * kFlat);
}
void pre_partial(const float* streams, int M, const __nv_bfloat16* fn_slice, int c0, int c1,
                 float* partial28, cudaStream_t st) {
  if (c1 - c0 == kH) {
    if (M >= 16) {
      k_pre_partial_4096_tc<<<(M + 31) / 32, 192, 0, st>>>(streams, M, fn_slice, c0, partial28);
    } else {
      k_pre_partial_4096<<<dim3(1, M), 256, 0, st>>>(streams, M, fn_slice, c0, partial28);
    }
  } else {
    k_pre_partial_generic<<<dim3(25, M), 256, 0, st>>>(streams, M, fn_slice, c0, c1, partial28);
  }
}
void pre_finish_norm(const float* partial28, const float* streams, const SublayerW& w, int M,
                     float* pre, float* post, float* comb, __nv_bfloat16* sublayer_in, cudaStream_t st) {
  k_pre_finish_norm<<<M, 256, 0, st>>>(partial28, streams, w.base, w.scale, w.norm, M, pre, post, comb, sublayer_in);
}
void post_update(float* streams, const float* post, const float* comb, const float* y_sublayer,
                 int M, cudaStream_t st) {
  k_post_update<<<dim3((kH / 4) / 256, M), 256, 0, st>>>(streams, post, comb, y_sublayer, M);
}
void post_update_bf16(float* streams, const float* post, const float* comb, const __nv_bfloat16* y_sublayer,
                      int M, cudaStream_t st) {
  k_post_update_bf16<<<dim3((kH / 4) / 256, M), 256, 0, st>>>(streams, post, comb, y_sublayer, M);
}
void post_and_pre_partial_4096(float* streams, const float* post, const float* comb,
                               const __nv_bfloat16* y_sublayer, int M,
                               const __nv_bfloat16* next_fn_slice, int rank, float* partial28,
                               __nv_bfloat16* out_mean, int n_taps, int tap_idx, cudaStream_t st) {
  k_post_and_pre_partial_4096<<<dim3(1, M), 256, 0, st>>>(
      streams, post, comb, y_sublayer, M, next_fn_slice, rank, partial28, out_mean, n_taps, tap_idx);
}
void capture_mean_bf16(const float* streams, int M, __nv_bfloat16* out_mean, cudaStream_t st,
                       int n_taps, int tap_idx) {
  k_capture_mean_bf16<<<dim3(kH / 256, M), 256, 0, st>>>(streams, M, out_mean, n_taps, tap_idx);
}
void final_collapse_norm(const float* streams, const __nv_bfloat16* final_norm, int M,
                         __nv_bfloat16* out_bf16, cudaStream_t st) {
  k_final_collapse_norm<<<M, 256, 0, st>>>(streams, final_norm, M, out_bf16);
}

void embed_broadcast_sp_bf16(const __nv_bfloat16* emb_table, const int32_t* tokens_local, int n_local,
                             __nv_bfloat16* streams_sp, cudaStream_t st) {
  if (n_local <= 0) return;
  k_embed_broadcast_sp_bf16<<<dim3((kH / 8) / 256, n_local), 256, 0, st>>>(emb_table, tokens_local, n_local, streams_sp);
}
void overlay_rows_sp_bf16(const __nv_bfloat16* x, int dst_row0, int n_rows,
                          __nv_bfloat16* streams_sp, cudaStream_t st) {
  if (n_rows <= 0) return;
  k_broadcast_rows_sp_bf16<<<dim3((kH / 8) / 256, n_rows), 256, 0, st>>>(x, n_rows, streams_sp + (size_t)dst_row0 * kFlat);
}
void pre_sp_bf16(const __nv_bfloat16* streams_sp, int n_local,
                 const __nv_bfloat16* fn_full, const SublayerW& w,
                 float* partial28, float* pre, float* post, float* comb,
                 __nv_bfloat16* sublayer_in_local, cudaStream_t st) {
  if (n_local <= 0) return;
  k_pre_partial_sp_tc<<<(n_local + 31) / 32, 192, 0, st>>>(streams_sp, n_local, fn_full, partial28);
  k_pre_finish_norm_sp_bf16<<<n_local, 256, 0, st>>>(
      partial28, streams_sp, w.base, w.scale, w.norm, n_local, pre, post, comb, sublayer_in_local);
}
void post_update_sp_bf16(__nv_bfloat16* streams_sp, const float* post, const float* comb,
                         const __nv_bfloat16* y_local_bf16, int n_local, cudaStream_t st) {
  if (n_local <= 0) return;
  k_post_update_sp_bf16<<<dim3((kH / 4) / 256, n_local), 256, 0, st>>>(streams_sp, post, comb, y_local_bf16, n_local);
}
void capture_mean_sp_bf16(const __nv_bfloat16* streams_sp, int n_local,
                          __nv_bfloat16* out_mean_local, cudaStream_t st, int n_taps, int tap_idx) {
  if (n_local <= 0) return;
  k_capture_mean_sp_bf16<<<dim3(kH / 256, n_local), 256, 0, st>>>(streams_sp, n_local, out_mean_local, n_taps, tap_idx);
}
void final_collapse_norm_sp_bf16(const __nv_bfloat16* streams_sp, const __nv_bfloat16* final_norm,
                                 int row_idx, __nv_bfloat16* out_1row_bf16, cudaStream_t st) {
  k_final_collapse_norm_sp_bf16<<<1, 256, 0, st>>>(streams_sp, final_norm, row_idx, out_1row_bf16);
}

}  // namespace mhc
