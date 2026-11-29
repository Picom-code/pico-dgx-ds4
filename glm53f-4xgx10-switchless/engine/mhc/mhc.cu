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

// Grid: (25, M), 256 threads/CTA: blockIdx.x in 0..23 computes fn_slice[o] . streams[m, c0..c1),
// blockIdx.x == 24 computes sum_{c in [c0,c1)} streams[m, c]^2.
__global__ void __launch_bounds__(256) k_pre_partial(
    const float* __restrict__ streams, int M, const __nv_bfloat16* __restrict__ fn_slice,
    int c0, int c1, float* __restrict__ partial25) {
  const int o = blockIdx.x, m = blockIdx.y, tid = threadIdx.x;
  const int nc = c1 - c0;
  const float* x = streams + (size_t)m * kFlat + c0;
  float acc = 0.f;
  if (o < kMix) {
    const __nv_bfloat16* w = fn_slice + (size_t)o * nc;
    for (int i = tid; i < nc; i += 256) acc = fmaf(x[i], __bfloat162float(w[i]), acc);
  } else {
    for (int i = tid; i < nc; i += 256) { const float v = x[i]; acc = fmaf(v, v, acc); }
  }
  acc = warp_sum(acc);
  __shared__ float wsum[8];
  if ((tid & 31) == 0) wsum[tid >> 5] = acc;
  __syncthreads();
  if (tid < 32) {
    float s = tid < 8 ? wsum[tid] : 0.f;
    s = warp_sum(s);
    if (tid == 0) partial25[(size_t)m * 25 + o] = s;
  }
}

// Grid: (M), 256 threads/CTA: warp 0 runs exact 20-iter Sinkhorn -> pre[4], post[4], comb[16],
// then all 256 threads collapse 4 streams with pre[4] and RMSNorm -> sublayer_in [M, 4096] BF16.
__global__ void __launch_bounds__(256) k_pre_finish_norm(
    const float* __restrict__ partial25, const float* __restrict__ streams,
    const float* __restrict__ base, const float* __restrict__ scale,
    const __nv_bfloat16* __restrict__ norm_w, int M,
    float* __restrict__ pre_out, float* __restrict__ post_out, float* __restrict__ comb_out,
    __nv_bfloat16* __restrict__ sublayer_in) {
  const int m = blockIdx.x, tid = threadIdx.x;
  __shared__ float s_pre[4];
  __shared__ float s_sq[8];

  if (tid < 16) {
    const float* p = partial25 + (size_t)m * 25;
    const float inv_rms = rsqrtf(p[24] * (1.0f / kFlat) + kRmsEps);
    const int i = tid >> 2, j = tid & 3;
    if (tid < 4) {
      const float pr = sigm((p[tid] * inv_rms) * scale[0] + base[tid]) + kHcEps;
      const float po = 2.0f * sigm((p[4 + tid] * inv_rms) * scale[1] + base[4 + tid]);
      s_pre[tid] = pr;
      pre_out[(size_t)m * 4 + tid] = pr;
      post_out[(size_t)m * 4 + tid] = po;
    }
    float c = (p[8 + tid] * inv_rms) * scale[2] + base[8 + tid];
    float mx = -INFINITY;
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) mx = fmaxf(mx, __shfl_sync(0xffffu, c, 4 * i + jj));
    c = expf(c - mx);
    float rsum = 0.f;
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) rsum += __shfl_sync(0xffffu, c, 4 * i + jj);
    c = c / rsum + kHcEps;
    for (int it = 0; it < kSinkhornIters; ++it) {
      if (it > 0) {
        float rs = 0.f;
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) rs += __shfl_sync(0xffffu, c, 4 * i + jj);
        c /= (rs + kHcEps);
      }
      float cs = 0.f;
#pragma unroll
      for (int ii = 0; ii < 4; ++ii) cs += __shfl_sync(0xffffu, c, 4 * ii + j);
      c /= (cs + kHcEps);
    }
    comb_out[(size_t)m * 16 + tid] = c;
  }
  __syncthreads();

  const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
  const float* sr = streams + (size_t)m * kFlat;
  float vals[16];
  float sq = 0.f;
#pragma unroll
  for (int idx = 0; idx < 16; ++idx) {
    const int h = tid + idx * 256;
    const float v = p0 * sr[0 * kH + h] + p1 * sr[1 * kH + h] + p2 * sr[2 * kH + h] + p3 * sr[3 * kH + h];
    vals[idx] = v;
    sq = fmaf(v, v, sq);
  }
  sq = warp_sum(sq);
  if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
  __syncthreads();
  float tot = 0.f;
  if (tid < 32) {
    float v = tid < 8 ? s_sq[tid] : 0.f;
    v = warp_sum(v);
    if (tid == 0) s_sq[0] = rsqrtf(v * (1.0f / kH) + kRmsEps);
  }
  __syncthreads();
  const float inv = s_sq[0];
  __nv_bfloat16* out = sublayer_in + (size_t)m * kH;
#pragma unroll
  for (int idx = 0; idx < 16; ++idx) {
    const int h = tid + idx * 256;
    out[h] = __float2bfloat16_rn(vals[idx] * inv * __bfloat162float(norm_w[h]));
  }
}

__global__ void __launch_bounds__(256) k_post_update(
    float* __restrict__ streams, const float* __restrict__ post, const float* __restrict__ comb,
    const float* __restrict__ y, int M) {
  const int m = blockIdx.y;
  const int h = blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= M || h >= kH) return;
  float* sr = streams + (size_t)m * kFlat;
  const float o0 = sr[0 * kH + h], o1 = sr[1 * kH + h], o2 = sr[2 * kH + h], o3 = sr[3 * kH + h];
  const float yv = y[(size_t)m * kH + h];
  const float* po = post + (size_t)m * 4;
  const float* cb = comb + (size_t)m * 16;  // cb[src*4 + dst]
#pragma unroll
  for (int dst = 0; dst < 4; ++dst) {
    const float mv = cb[0 * 4 + dst] * o0 + cb[1 * 4 + dst] * o1 + cb[2 * 4 + dst] * o2 + cb[3 * 4 + dst] * o3;
    sr[dst * kH + h] = fmaf(po[dst], yv, mv);
  }
}

__global__ void __launch_bounds__(256) k_capture_mean_bf16(
    const float* __restrict__ streams, int M, __nv_bfloat16* __restrict__ out) {
  const int m = blockIdx.y, h = blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= M || h >= kH) return;
  const float* sr = streams + (size_t)m * kFlat;
  const float mv = 0.25f * (sr[0 * kH + h] + sr[1 * kH + h] + sr[2 * kH + h] + sr[3 * kH + h]);
  out[(size_t)m * kH + h] = __float2bfloat16_rn(mv);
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

}  // namespace

void alloc_state(State& s, int max_rows) {
  s.max_rows = max_rows;
  CUDA_CHECK(cudaMalloc(&s.streams, (size_t)max_rows * kFlat * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&s.pre,     (size_t)max_rows * 4 * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&s.post,    (size_t)max_rows * 4 * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&s.comb,    (size_t)max_rows * 16 * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&s.partial, (size_t)max_rows * 25 * sizeof(float)));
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
void pre_partial(const float* streams, int M, const __nv_bfloat16* fn_slice, int c0, int c1,
                 float* partial25, cudaStream_t st) {
  k_pre_partial<<<dim3(25, M), 256, 0, st>>>(streams, M, fn_slice, c0, c1, partial25);
}
void pre_finish_norm(const float* partial25, const float* streams, const SublayerW& w, int M,
                     float* pre, float* post, float* comb, __nv_bfloat16* sublayer_in, cudaStream_t st) {
  k_pre_finish_norm<<<M, 256, 0, st>>>(partial25, streams, w.base, w.scale, w.norm, M, pre, post, comb, sublayer_in);
}
void post_update(float* streams, const float* post, const float* comb, const float* y_sublayer,
                 int M, cudaStream_t st) {
  k_post_update<<<dim3(kH / 256, M), 256, 0, st>>>(streams, post, comb, y_sublayer, M);
}
void capture_mean_bf16(const float* streams, int M, __nv_bfloat16* out_mean, cudaStream_t st) {
  k_capture_mean_bf16<<<dim3(kH / 256, M), 256, 0, st>>>(streams, M, out_mean);
}
void final_collapse_norm(const float* streams, const __nv_bfloat16* final_norm, int M,
                         __nv_bfloat16* out_bf16, cudaStream_t st) {
  k_final_collapse_norm<<<M, 256, 0, st>>>(streams, final_norm, M, out_bf16);
}

}  // namespace mhc
