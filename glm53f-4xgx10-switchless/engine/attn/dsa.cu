#include "attn/attn.h"
#include "common/check.h"
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cmath>
#include <algorithm>
#include <cfloat>
#include <cstdio>
#include <cstring>

namespace dsa {
namespace {

cublasHandle_t get_cublas(cudaStream_t stream) {
  static cublasHandle_t h = nullptr;
  if (!h) {
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
      fprintf(stderr, "dsa: cublasCreate failed\n");
      std::abort();
    }
  }
  cublasSetStream(h, stream);
  return h;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

__device__ __forceinline__ uint32_t e4m3x2_h2_dsa(uint32_t v) {
  uint32_t r;
  asm("{.reg .b16 lo; cvt.u16.u32 lo, %1; cvt.rn.f16x2.e4m3x2 %0, lo;}" : "=r"(r) : "r"(v));
  return r;
}
__device__ __forceinline__ uint32_t e2m1x2_h2_dsa(uint32_t v) {
  uint32_t r;
  asm("{.reg .b8 lo; cvt.u8.u32 lo, %1; cvt.rn.f16x2.e2m1x2 %0, lo;}" : "=r"(r) : "r"(v));
  return r;
}
__device__ __forceinline__ uint32_t hmul2_dsa(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ void mma_m16n8k16_f16(float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__global__ void __launch_bounds__(256) k_f32_to_bf16(const float* __restrict__ in, size_t n, __nv_bfloat16* __restrict__ out) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = __float2bfloat16_rn(in[i]);
}

// 1. RMSNorm of qa_f [M, 1536] -> qa_norm BF16, and kva_f [M, 512] -> kva_norm BF16 + Block-16 FP4 (e2m1 + e4m3/16) KV cache
__global__ void __launch_bounds__(256) k_norm_qa_kva_store(
    const float* __restrict__ qa_f, const float* __restrict__ kva_f,
    const __nv_bfloat16* __restrict__ qa_w, const __nv_bfloat16* __restrict__ kva_w,
    const int* __restrict__ pos, const int* __restrict__ row_slot,
    const int* __restrict__ page_table, int max_pages_per_slot, int M,
    __nv_bfloat16* __restrict__ qa_norm, __nv_bfloat16* __restrict__ kva_norm,
    uint8_t* __restrict__ kv_pages, uint8_t* __restrict__ kv_scales) {
  const int m = blockIdx.x, tid = threadIdx.x;
  __shared__ float s_sq[8];

  const float* qin = qa_f + (size_t)m * kQLora;
  float qv[6];
  float sq = 0.f;
#pragma unroll
  for (int i = 0; i < 6; ++i) {
    const int c = tid + i * 256;
    qv[i] = qin[c];
    sq = fmaf(qv[i], qv[i], sq);
  }
  sq = warp_sum(sq);
  if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
  __syncthreads();
  if (tid < 32) {
    float v = tid < 8 ? s_sq[tid] : 0.f;
    v = warp_sum(v);
    if (tid == 0) s_sq[0] = rsqrtf(v * (1.0f / kQLora) + kRmsEps);
  }
  __syncthreads();
  const float qinv = s_sq[0];
  __nv_bfloat16* qout = qa_norm + (size_t)m * kQLora;
#pragma unroll
  for (int i = 0; i < 6; ++i) {
    const int c = tid + i * 256;
    qout[c] = __float2bfloat16_rn(qv[i] * qinv * __bfloat162float(qa_w[c]));
  }
  __syncthreads();

  // Contiguous pairs (2*tid, 2*tid+1) so each 8-thread group owns one 16-element FP4 scale block!
  const float2 k2 = reinterpret_cast<const float2*>(kva_f + (size_t)m * kKvLora)[tid];
  float ksq = warp_sum(k2.x * k2.x + k2.y * k2.y);
  if ((tid & 31) == 0) s_sq[tid >> 5] = ksq;
  __syncthreads();
  if (tid < 32) {
    float v = tid < 8 ? s_sq[tid] : 0.f;
    v = warp_sum(v);
    if (tid == 0) s_sq[0] = rsqrtf(v * (1.0f / kKvLora) + kRmsEps);
  }
  __syncthreads();
  const float kvinv = s_sq[0];
  const float2 kw2 = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(kva_w)[tid]);
  const float f0 = k2.x * kvinv * kw2.x;
  const float f1 = k2.y * kvinv * kw2.y;
  reinterpret_cast<__nv_bfloat162*>(kva_norm + (size_t)m * kKvLora)[tid] = __floats2bfloat162_rn(f0, f1);

  // Per-16-element amax across 8 consecutive lanes (3 shuffles, 0 SMEM!)
  float am = fmaxf(fabsf(f0), fabsf(f1));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
  const float s_raw = fminf(am * (1.0f / 6.0f), 448.0f);
  const __nv_fp8_storage_t sf_u8 = __nv_cvt_float_to_fp8(s_raw, __NV_SATFINITE, __NV_E4M3);
  const float s_q = __half2float(__half(__nv_cvt_fp8_to_halfraw(sf_u8, __NV_E4M3)));
  const float inv = (s_q > 0.f) ? (1.0f / s_q) : 0.0f;

  const int p = pos[m];
  const int sl = row_slot ? row_slot[m] : 0;
  const int pg = page_table[(size_t)sl * max_pages_per_slot + (p / kPage)];
  const size_t row_idx = (size_t)pg * kPage + (p % kPage);
  kv_pages[row_idx * (kKvLora / 2) + tid] =
      (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(f0 * inv, f1 * inv), __NV_E2M1, cudaRoundNearest);
  if ((tid & 7) == 0) kv_scales[row_idx * (kKvLora / 16) + (tid >> 3)] = (uint8_t)sf_u8;
}

// 2. Absorb q_b [M, 16, 256] @ W_UK [16, 256, 512] -> q_abs [M, 16, 512] BF16 (decode small-M path)
__global__ void __launch_bounds__(128) k_absorb_q(
    const float* __restrict__ qb_f, const __nv_bfloat16* __restrict__ w_uk, int M,
    __nv_bfloat16* __restrict__ q_abs) {
  const int chunk = blockIdx.x, h = blockIdx.y, m = blockIdx.z, tid = threadIdx.x;
  __shared__ float sq[kNope];
  const float* qr = qb_f + ((size_t)m * kHeads + h) * kNope;
  sq[tid] = qr[tid];
  sq[tid + 128] = qr[tid + 128];
  __syncthreads();
  const int col = chunk * 128 + tid;
  const __nv_bfloat16* wh = w_uk + (size_t)h * kNope * kKvLora + col;
  float acc = 0.f;
#pragma unroll 8
  for (int d = 0; d < kNope; ++d) {
    acc = fmaf(sq[d], __bfloat162float(wh[(size_t)d * kKvLora]), acc);
  }
  q_abs[((size_t)m * kHeads + h) * kKvLora + col] = __float2bfloat16_rn(acc);
}

// 3. kpool=4 compression & raw ring update
__global__ void __launch_bounds__(128) k_kpool_compress(
    const float* __restrict__ ik_f, const float* __restrict__ ig_f,
    const __nv_bfloat16* __restrict__ knorm_w, const __nv_bfloat16* __restrict__ knorm_b,
    const __nv_bfloat16* __restrict__ ape,
    const float* __restrict__ raw_ring,
    const int* __restrict__ pos, const int* __restrict__ row_slot,
    const int* __restrict__ page_table, int max_pages_per_slot, int M,
    float* __restrict__ idx_pages) {
  const int r = blockIdx.x, t = threadIdx.x;
  const int p = pos[r];
  if ((p % kKPool) != (kKPool - 1)) return;
  const int sl = row_slot ? row_slot[r] : 0;
  const int pg = page_table[(size_t)sl * max_pages_per_slot + (p / kPage)];

  __shared__ float red[kKPool][4];
  float k[kKPool], g[kKPool], mean[kKPool];
#pragma unroll
  for (int j = 0; j < kKPool; ++j) {
    const int d = kKPool - 1 - j;
    const int qpos = p - d;
    const int r2 = r - d;
    const int sl2 = (r2 >= 0) ? (row_slot ? row_slot[r2] : 0) : -1;
    if (r2 >= 0 && pos[r2] == qpos && sl2 == sl) {
      k[j] = ik_f[(size_t)r2 * kIdxDim + t];
      g[j] = ig_f[(size_t)r2 * kIdxDim + t];
    } else {
      const float* rr = raw_ring + ((size_t)sl * kRawRing + (qpos % kRawRing)) * (2 * kIdxDim);
      k[j] = rr[t];
      g[j] = rr[kIdxDim + t];
    }
    g[j] += __bfloat162float(ape[j * kIdxDim + t]);
  }
  const int w = t >> 5, lane = t & 31;
#pragma unroll
  for (int j = 0; j < kKPool; ++j) {
    const float s = warp_sum(k[j]);
    if (lane == 0) red[j][w] = s;
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < kKPool; ++j) mean[j] = (red[j][0] + red[j][1] + red[j][2] + red[j][3]) * (1.0f / kIdxDim);
  __syncthreads();
#pragma unroll
  for (int j = 0; j < kKPool; ++j) {
    k[j] -= mean[j];
    const float s = warp_sum(k[j] * k[j]);
    if (lane == 0) red[j][w] = s;
  }
  __syncthreads();
  const float nw = __bfloat162float(knorm_w[t]), nb = __bfloat162float(knorm_b[t]);
  float mx = -INFINITY;
#pragma unroll
  for (int j = 0; j < kKPool; ++j) {
    const float var = (red[j][0] + red[j][1] + red[j][2] + red[j][3]) * (1.0f / kIdxDim);
    k[j] = k[j] * rsqrtf(var + kIdxNormEps) * nw + nb;
    mx = fmaxf(mx, g[j]);
  }
  float den = 0.f, acc = 0.f;
#pragma unroll
  for (int j = 0; j < kKPool; ++j) {
    const float e = expf(g[j] - mx);
    den += e;
    acc = fmaf(e, k[j], acc);
  }
  const int pool_in_page = (p / kKPool) % kPagePools;
  idx_pages[((size_t)pg * kPagePools + pool_in_page) * kIdxDim + t] = acc / den;
}

__global__ void __launch_bounds__(256) k_kpool_ring_write(
    const float* __restrict__ ik_f, const float* __restrict__ ig_f,
    const int* __restrict__ pos, const int* __restrict__ row_slot, int M, int start_r,
    float* __restrict__ raw_ring) {
  const int r = start_r + blockIdx.x;
  const int t = threadIdx.x;
  if (r >= M) return;
  const int sl = row_slot ? row_slot[r] : 0;
  const int p = pos[r];
  float* dst = raw_ring + ((size_t)sl * kRawRing + (p % kRawRing)) * (2 * kIdxDim);
  dst[t] = (t < kIdxDim) ? ik_f[(size_t)r * kIdxDim + t] : ig_f[(size_t)r * kIdxDim + (t - kIdxDim)];
}

// 4. Tiled kpool=4 indexer scoring (decode small-M warp path + prefill cuBLAS Tensor-Core path)
__global__ void __launch_bounds__(256) k_idx_score_tile(
    const float* __restrict__ iq_f, const float* __restrict__ iw_f,
    const float* __restrict__ idx_pages,
    const int* __restrict__ pos, const int* __restrict__ row_slot,
    const int* __restrict__ page_table, int max_pages_per_slot,
    int pool_base, int tile_pools, int M,
    float* __restrict__ pool_scores) {
  const int r = blockIdx.y;
  const int p = pos[r];
  if (p < kTopK) return;
  const int vis_pools = (p + 1) / kKPool;
  const int lp = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int gpool = pool_base + lp;
  if (lp >= tile_pools || gpool >= vis_pools) return;

  const int sl = row_slot ? row_slot[r] : 0;
  const int pg = page_table[(size_t)sl * max_pages_per_slot + (gpool / kPagePools)];
  const float* pk = idx_pages + ((size_t)pg * kPagePools + (gpool % kPagePools)) * kIdxDim;

  float4 kv = reinterpret_cast<const float4*>(pk)[lane];
  const float4* iq4 = reinterpret_cast<const float4*>(iq_f + (size_t)r * kIdxHeads * kIdxDim);
  const float* iw = iw_f + (size_t)r * kIdxHeads;
  float total = 0.f;
  for (int h = 0; h < kIdxHeads; ++h) {
    float4 qh = iq4[h * 32 + lane];
    float dot = fmaf(kv.x, qh.x, fmaf(kv.y, qh.y, fmaf(kv.z, qh.z, kv.w * qh.w)));
    dot = warp_sum(dot);
    if (dot > 0.f) total = fmaf(iw[h], dot, total);
  }
  if (lane == 0) pool_scores[(size_t)r * kPoolTile + lp] = total * kIdxScale;
}

__device__ __forceinline__ bool better(float sa, int ia, float sb, int ib) {
  return (sa > sb) || (sa == sb && ia < ib);
}

__global__ void __launch_bounds__(256) k_idx_select_merge(
    const float* __restrict__ pool_scores, const int* __restrict__ pos,
    int pool_base, int tile_pools, bool first_tile, bool last_tile, int M,
    int* __restrict__ topk_pools, float* __restrict__ topk_scores, int* __restrict__ topk_pos) {
  const int r = blockIdx.x, tid = threadIdx.x;
  const int p = pos[r];
  if (p < kTopK) return;
  const int vis_pools = (p + 1) / kKPool;

  __shared__ float s_val[1024];
  __shared__ int   s_idx[1024];

  for (int i = tid; i < 512; i += 256) {
    if (first_tile) { s_val[i] = -INFINITY; s_idx[i] = 0x7fffffff; }
    else { s_val[i] = topk_scores[(size_t)r * kTopPools + i]; s_idx[i] = topk_pools[(size_t)r * kTopPools + i]; }
  }
  __syncthreads();

  const int lim = min(tile_pools, max(0, vis_pools - pool_base));
  for (int off = 0; off < lim; off += 512) {
    for (int i = tid; i < 512; i += 256) {
      const int lp = off + i;
      if (lp < lim) {
        s_val[512 + i] = pool_scores[(size_t)r * kPoolTile + lp];
        s_idx[512 + i] = pool_base + lp;
      } else {
        s_val[512 + i] = -INFINITY;
        s_idx[512 + i] = 0x7fffffff;
      }
    }
    __syncthreads();
    for (int k = 2; k <= 1024; k <<= 1) {
      for (int j = k >> 1; j > 0; j >>= 1) {
        for (int n = tid; n < 512; n += 256) {
          const int ix = ((n / j) * 2 * j) + (n % j);
          const int iy = ix ^ j;
          const bool asc_dir = ((ix & k) != 0);
          const bool a_better = better(s_val[ix], s_idx[ix], s_val[iy], s_idx[iy]);
          if (asc_dir ? a_better : !a_better) {
            const float tv = s_val[ix]; s_val[ix] = s_val[iy]; s_val[iy] = tv;
            const int ti = s_idx[ix]; s_idx[ix] = s_idx[iy]; s_idx[iy] = ti;
          }
        }
        __syncthreads();
      }
    }
  }

  for (int i = tid; i < 512; i += 256) {
    topk_scores[(size_t)r * kTopPools + i] = s_val[i];
    topk_pools[(size_t)r * kTopPools + i] = s_idx[i];
  }
  if (last_tile) {
    int* dst = topk_pos + (size_t)r * (kTopK + kKPool);
    for (int i = tid; i < 512; i += 256) {
      const int pid = s_idx[i];
      const int base_pos = (pid < vis_pools) ? (pid * kKPool) : -1;
      dst[4 * i + 0] = base_pos >= 0 ? base_pos + 0 : -1;
      dst[4 * i + 1] = base_pos >= 0 ? base_pos + 1 : -1;
      dst[4 * i + 2] = base_pos >= 0 ? base_pos + 2 : -1;
      dst[4 * i + 3] = base_pos >= 0 ? base_pos + 3 : -1;
    }
    if (tid < kKPool) {
      const int tail_start = vis_pools * kKPool;
      const int tp = tail_start + tid;
      dst[kTopK + tid] = (tp <= p) ? tp : -1;
    }
  }
}

__device__ __forceinline__ uint32_t dsa_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void dsa_cp16(uint32_t dst, const void* src, bool pred) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(pred ? 16 : 0) : "memory");
}
__device__ __forceinline__ void dsa_cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void dsa_cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

// 5. All-16-Heads-Together 2-Stage cp.async Pipelined FP16 Tensor-Core FlashMLA over Block-16 FP4 KV Cache!
//    - 28 KB SMEM -> 3 CTAs/SM occupancy!
//    - Double-buffered s_k_fp4[2][16][272] + s_k_sc[2][16][32] overlaps 1.78x-smaller 16B cp.async loads
//      with QK^T and P@V FP16 Tensor-Core MMAs (2-instr inline e2m1x2->f16x2 * e4m3 scale!).
template <bool SPLIT>
__global__ void __launch_bounds__(128, 2) k_nope_mla_mma(
    const __nv_bfloat16* __restrict__ q_abs,
    const uint8_t* __restrict__ kv_pages,
    const uint8_t* __restrict__ kv_scales,
    const int* __restrict__ pos, const int* __restrict__ row_slot,
    const int* __restrict__ page_table, int max_pages_per_slot,
    const int* __restrict__ topk_pos, int n_splits, int r_start, int M,
    __nv_bfloat16* __restrict__ ctx_lat,
    float* __restrict__ split_acc, float* __restrict__ split_ml) {
  const int sp = SPLIT ? blockIdx.x : 0;
  const int r  = SPLIT ? blockIdx.y : (blockIdx.x + r_start);
  if (r >= M) return;
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;

  const int p = pos[r];
  const int sl = row_slot ? row_slot[r] : 0;
  const bool dense = (p < kTopK);
  const int nkeys = dense ? (p + 1) : (kTopK + ((p + 1) % kKPool));
  const int* tpos = topk_pos + (size_t)r * (kTopK + kKPool);
  const int* pt = page_table + (size_t)sl * max_pages_per_slot;

  const int chunk = (nkeys + n_splits - 1) / n_splits;
  const int j0 = sp * chunk;
  const int j1 = min(nkeys, j0 + chunk);

  __shared__ __align__(16) uint16_t s_q[16][kKvLora];
  __shared__ __align__(16) uint8_t s_k_fp4[2][16][(kKvLora / 2) + 16];
  __shared__ __align__(16) uint8_t s_k_sc[2][16][kKvLora / 16];
  __shared__ float s_s[4][16][16];
  __shared__ uint16_t s_p[16][16];
  __shared__ float s_m[16], s_l[16], s_alpha[16];
  __shared__ int s_val[2][16];

  const __nv_bfloat16* qr = q_abs + (size_t)r * kHeads * kKvLora;
  for (int idx = tid; idx < 16 * (kKvLora / 8); idx += 128) {
    const int h = idx >> 6, u = idx & 63;
    const uint4 bv = reinterpret_cast<const uint4*>(qr + h * kKvLora)[u];
    const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&bv);
    uint32_t hv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __bfloat1622float2(bp[i]);
      const __half2 h2 = __floats2half2_rn(f.x, f.y);
      hv[i] = *reinterpret_cast<const uint32_t*>(&h2);
    }
    reinterpret_cast<uint4*>(s_q[h])[u] = make_uint4(hv[0], hv[1], hv[2], hv[3]);
  }
  if (tid < 16) { s_m[tid] = -INFINITY; s_l[tid] = 0.f; }
  __syncthreads();

  auto issue_tile = [&](int kb, int stage) {
    if (tid < 16) {
      const int j = kb + tid;
      s_val[stage][tid] = (j < j1) ? (dense ? j : tpos[j]) : -1;
    }
    __syncthreads();
    const uint32_t sk_base = dsa_smem_u32(s_k_fp4[stage]);
    const uint32_t sc_base = dsa_smem_u32(s_k_sc[stage]);
    // 16 x 256 B = 4096 B across 128 threads = 2 cp.async.cg/thread!
#pragma unroll
    for (int rep = 0; rep < 2; ++rep) {
      const int idx = tid + rep * 128;
      const int kk = idx >> 4, u16 = idx & 15;
      const int kp = s_val[stage][kk];
      const bool ok = (kp >= 0);
      const void* src = kv_pages;
      if (ok) {
        const int pg = pt[kp / kPage];
        src = kv_pages + ((size_t)pg * kPage + (kp % kPage)) * (kKvLora / 2) + u16 * 16;
      }
      dsa_cp16(sk_base + (uint32_t)(kk * ((kKvLora / 2) + 16) + u16 * 16), src, ok);
    }
    // 16 x 32 B = 512 B scales = 32 chunks of 16 B
    if (tid < 32) {
      const int kk = tid >> 1, u16 = tid & 1;
      const int kp = s_val[stage][kk];
      const bool ok = (kp >= 0);
      const void* src = kv_scales;
      if (ok) {
        const int pg = pt[kp / kPage];
        src = kv_scales + ((size_t)pg * kPage + (kp % kPage)) * (kKvLora / 16) + u16 * 16;
      }
      dsa_cp16(sc_base + (uint32_t)(kk * 32 + u16 * 16), src, ok);
    }
    dsa_cp_commit();
  };

  float o_acc[16][4];
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) o_acc[nt][0] = o_acc[nt][1] = o_acc[nt][2] = o_acc[nt][3] = 0.f;

  const int ntiles = (j1 > j0) ? ((j1 - j0 + 15) / 16) : 0;
  if (ntiles > 0) issue_tile(j0, 0);

  for (int ti = 0; ti < ntiles; ++ti) {
    const int cur = ti & 1;
    const int nxt = cur ^ 1;
    if (ti + 1 < ntiles) issue_tile(j0 + (ti + 1) * 16, nxt);
    if (ti + 1 < ntiles) dsa_cp_wait<1>();
    else dsa_cp_wait<0>();
    __syncthreads();

    float s0[4] = {0.f, 0.f, 0.f, 0.f};
    float s1[4] = {0.f, 0.f, 0.f, 0.f};
    const int k_start = warp * 128;
#pragma unroll
    for (int ks = 0; ks < 128; ks += 16) {
      const int k0 = k_start + ks;
      uint32_t a[4];
      a[0] = *reinterpret_cast<const uint32_t*>(&s_q[g    ][k0 + 2 * t]);
      a[1] = *reinterpret_cast<const uint32_t*>(&s_q[g + 8][k0 + 2 * t]);
      a[2] = *reinterpret_cast<const uint32_t*>(&s_q[g    ][k0 + 2 * t + 8]);
      a[3] = *reinterpret_cast<const uint32_t*>(&s_q[g + 8][k0 + 2 * t + 8]);
      const uint32_t sc0 = s_k_sc[cur][g    ][k0 >> 4];
      const uint32_t sc1 = s_k_sc[cur][g + 8][k0 >> 4];
      const uint32_t hs0 = e4m3x2_h2_dsa(sc0 | (sc0 << 8));
      const uint32_t hs1 = e4m3x2_h2_dsa(sc1 | (sc1 << 8));
      const uint32_t b00 = hmul2_dsa(e2m1x2_h2_dsa(s_k_fp4[cur][g    ][(k0 >> 1) + t    ]), hs0);
      const uint32_t b01 = hmul2_dsa(e2m1x2_h2_dsa(s_k_fp4[cur][g    ][(k0 >> 1) + t + 4]), hs0);
      const uint32_t b10 = hmul2_dsa(e2m1x2_h2_dsa(s_k_fp4[cur][g + 8][(k0 >> 1) + t    ]), hs1);
      const uint32_t b11 = hmul2_dsa(e2m1x2_h2_dsa(s_k_fp4[cur][g + 8][(k0 >> 1) + t + 4]), hs1);
      mma_m16n8k16_f16(s0, a, b00, b01);
      mma_m16n8k16_f16(s1, a, b10, b11);
    }
    s_s[warp][g    ][2 * t    ] = s0[0];
    s_s[warp][g    ][2 * t + 1] = s0[1];
    s_s[warp][g + 8][2 * t    ] = s0[2];
    s_s[warp][g + 8][2 * t + 1] = s0[3];
    s_s[warp][g    ][8 + 2 * t    ] = s1[0];
    s_s[warp][g    ][8 + 2 * t + 1] = s1[1];
    s_s[warp][g + 8][8 + 2 * t    ] = s1[2];
    s_s[warp][g + 8][8 + 2 * t + 1] = s1[3];
    __syncthreads();

    if (tid < 16) {
      const int h = tid;
      float sc[16];
      float mx = s_m[h];
#pragma unroll
      for (int kk = 0; kk < 16; ++kk) {
        if (s_val[cur][kk] >= 0) {
          sc[kk] = (s_s[0][h][kk] + s_s[1][h][kk] + s_s[2][h][kk] + s_s[3][h][kk]) * kAttnScale;
          mx = fmaxf(mx, sc[kk]);
        } else {
          sc[kk] = -INFINITY;
        }
      }
      const float alpha = (s_m[h] == -INFINITY || mx == -INFINITY) ? 0.f : expf(s_m[h] - mx);
      float l_add = 0.f;
#pragma unroll
      for (int kk = 0; kk < 16; ++kk) {
        const float w = (s_val[cur][kk] >= 0) ? expf(sc[kk] - mx) : 0.f;
        l_add += w;
        const __half wh = __float2half_rn(w);
        s_p[h][kk] = *reinterpret_cast<const uint16_t*>(&wh);
      }
      s_alpha[h] = alpha;
      s_l[h] = s_l[h] * alpha + l_add;
      s_m[h] = mx;
    }
    __syncthreads();

    const float ag0 = s_alpha[g], ag1 = s_alpha[g + 8];
    uint32_t ap[4];
    ap[0] = *reinterpret_cast<const uint32_t*>(&s_p[g    ][2 * t]);
    ap[1] = *reinterpret_cast<const uint32_t*>(&s_p[g + 8][2 * t]);
    ap[2] = *reinterpret_cast<const uint32_t*>(&s_p[g    ][2 * t + 8]);
    ap[3] = *reinterpret_cast<const uint32_t*>(&s_p[g + 8][2 * t + 8]);

    const int col_base = warp * 128;
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      o_acc[nt][0] *= ag0;
      o_acc[nt][1] *= ag0;
      o_acc[nt][2] *= ag1;
      o_acc[nt][3] *= ag1;
      const int col = col_base + nt * 8 + g;
      const int sb_idx = col >> 4, byte_idx = col >> 1, sh = (col & 1) << 2;
      const uint32_t sb0 = s_k_sc[cur][2 * t    ][sb_idx];
      const uint32_t sb1 = s_k_sc[cur][2 * t + 1][sb_idx];
      const uint32_t sb2 = s_k_sc[cur][2 * t + 8][sb_idx];
      const uint32_t sb3 = s_k_sc[cur][2 * t + 9][sb_idx];
      const uint32_t s01 = e4m3x2_h2_dsa(sb0 | (sb1 << 8));
      const uint32_t s23 = e4m3x2_h2_dsa(sb2 | (sb3 << 8));
      const uint32_t n0 = (s_k_fp4[cur][2 * t    ][byte_idx] >> sh) & 0xFu;
      const uint32_t n1 = (s_k_fp4[cur][2 * t + 1][byte_idx] >> sh) & 0xFu;
      const uint32_t n2 = (s_k_fp4[cur][2 * t + 8][byte_idx] >> sh) & 0xFu;
      const uint32_t n3 = (s_k_fp4[cur][2 * t + 9][byte_idx] >> sh) & 0xFu;
      const uint32_t bv0 = hmul2_dsa(e2m1x2_h2_dsa(n0 | (n1 << 4)), s01);
      const uint32_t bv1 = hmul2_dsa(e2m1x2_h2_dsa(n2 | (n3 << 4)), s23);
      mma_m16n8k16_f16(o_acc[nt], ap, bv0, bv1);
    }
    __syncthreads();
  }

  const int col_base = warp * 128;
  if constexpr (!SPLIT) {
    const float inv0 = (s_l[g    ] > 0.f) ? (1.0f / s_l[g    ]) : 0.f;
    const float inv1 = (s_l[g + 8] > 0.f) ? (1.0f / s_l[g + 8]) : 0.f;
    __nv_bfloat16* dst0 = ctx_lat + ((size_t)r * kHeads + g    ) * kKvLora + col_base;
    __nv_bfloat16* dst1 = ctx_lat + ((size_t)r * kHeads + g + 8) * kKvLora + col_base;
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      const int c = nt * 8 + 2 * t;
      dst0[c    ] = __float2bfloat16_rn(o_acc[nt][0] * inv0);
      dst0[c + 1] = __float2bfloat16_rn(o_acc[nt][1] * inv0);
      dst1[c    ] = __float2bfloat16_rn(o_acc[nt][2] * inv1);
      dst1[c + 1] = __float2bfloat16_rn(o_acc[nt][3] * inv1);
    }
  } else {
    if (tid < 16) {
      const size_t base = ((size_t)r * kHeads + tid) * n_splits + sp;
      split_ml[base * 2 + 0] = s_m[tid];
      split_ml[base * 2 + 1] = s_l[tid];
    }
    float* dst0 = split_acc + (((size_t)r * kHeads + g    ) * n_splits + sp) * kKvLora + col_base;
    float* dst1 = split_acc + (((size_t)r * kHeads + g + 8) * n_splits + sp) * kKvLora + col_base;
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      const int c = nt * 8 + 2 * t;
      dst0[c    ] = o_acc[nt][0];
      dst0[c + 1] = o_acc[nt][1];
      dst1[c    ] = o_acc[nt][2];
      dst1[c + 1] = o_acc[nt][3];
    }
  }
}

// ---- ds41f-ported Persistent 32-Key 41 KB SMEM (2 CTAs/SM!) FlashMLA over Block-16 FP4 KV Cache (Prefill M > 16) ----
// - 2 CTAs/SM persistent (256 threads = 8 warps, 40.8 KB SMEM -> double Tensor-Core occupancy vs 64 KB!)
// - 288 B/KV-row (256 B e2m1 + 32 B e4m3/16), double-buffered cp.async swizzled FP4 tiles
// - Q kept in registers (qa[16][4]); next row's Q prefetched while last block computes
// - 2-instr cvt.rn.f16x2.e2m1x2 + mul.rn.f16x2, ldmatrix.x4 on P, named pair-barriers, lazy running max
namespace ds_pa {
constexpr int kThreads = 256;
constexpr int kBlk = 64;
constexpr float kLazy = 8.0f;
constexpr int kCodeB = kBlk * (kKvLora / 2);   // 16384 B (64 x 256 B FP4)
constexpr int kSclB  = kBlk * (kKvLora / 16);  //  2048 B (64 x 32 B E4M3)
constexpr int kPS = kBlk + 8;                  //  72 halves

constexpr int kOffCode  = 0;                                    // 32768 B (2 stages)
constexpr int kOffScl   = kOffCode + 2 * kCodeB;                //  4096 B (2 stages)
constexpr int kOffValid = kOffScl + 2 * kSclB;                  //   128 B (2 stages x 64 B)
constexpr int kOffQ     = kOffValid + 128;                      // 16384 B (16 x 512 BF16)
constexpr int kOffSx    = kOffQ + kHeads * kKvLora * 2;         //  8192 B (8 x 32 x 8 F32)
constexpr int kOffRed   = kOffSx + 8 * 32 * 8 * 4;              //   512 B (2 x 4 x 16 F32)
constexpr int kOffP     = kOffRed + 2 * 4 * kHeads * 4;         //  2304 B (16 x 72 F16)
constexpr int kSmem     = kOffP + kHeads * kPS * 2;             // 64384 B <= 98304 B (1 CTA/SM)
static_assert(kSmem <= 98304, "ds_pa shared memory exceeds 96 KB");

__device__ __forceinline__ int swz(int k, int c) { return c ^ ((k ^ ((c >> 2) & 2)) & 7); }
__device__ __forceinline__ int qswz(int h, int c) { return c ^ (((c >> 3) ^ (h << 2)) & 7); }
__device__ __forceinline__ uint32_t smu32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16(void* dst, const void* src, bool pred) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(smu32(dst)), "l"(src), "r"(pred ? 16 : 0));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void cp_wait0() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smu32(p)) : "memory");
}
__device__ __forceinline__ void mma_f16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_nvf4(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2],
                                         uint32_t sfa, uint32_t sfb) {
  asm("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "r"(b[0]), "r"(b[1]),
        "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0),
        "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0));
}
__device__ __forceinline__ uint32_t e4m3x2_h2(uint32_t v) { return e4m3x2_h2_dsa(v); }
__device__ __forceinline__ uint32_t e2m1x2_h2(uint32_t v) { return e2m1x2_h2_dsa(v); }
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) { return hmul2_dsa(a, b); }
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
  __half2 r = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
  __nv_bfloat162 r = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t word_of(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }

__device__ __forceinline__ void issue_q(const __nv_bfloat16* q_abs, uint8_t* sm, int r) {
  const uint8_t* src = reinterpret_cast<const uint8_t*>(q_abs + (size_t)r * kHeads * kKvLora);
  for (int i = threadIdx.x; i < kHeads * 64; i += kThreads) {
    cp16(sm + kOffQ + (i >> 6) * 1024 + qswz(i >> 6, i & 63) * 16, src + i * 16, true);
  }
}

// Quantize Q[16, 256] (dim-half dg) ONCE per query row into native SM121a NVFP4 m16n8k64 registers!
// Uses ONLY 20 regs (qa[4][4] + sfa[4]) instead of 64 FP16 regs -> 4x QK Tensor-Core throughput, 0 unpacks!
__device__ __forceinline__ void load_q_nvf4(const uint8_t* sm, int dg, uint32_t (&qa)[4][4], uint32_t (&sfa)[4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    uint32_t sfa_ks = 0u;
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int h = g + 8 * hh;
      uint32_t sf_half[2];
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int c = 32 * dg + 8 * ks + 4 * half + t;
        const uint4 v = *reinterpret_cast<const uint4*>(sm + kOffQ + h * 1024 + qswz(h, c) * 16);
        float x[8], am = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t wd = word_of(v, j);
          x[2 * j]     = __uint_as_float(wd << 16);
          x[2 * j + 1] = __uint_as_float(wd & 0xffff0000u);
          am = fmaxf(am, fmaxf(fabsf(x[2 * j]), fabsf(x[2 * j + 1])));
        }
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        const float s_raw = fminf(am * (1.0f / 6.0f), 448.0f);
        const __nv_fp8_storage_t sf_u8 = __nv_cvt_float_to_fp8(s_raw, __NV_SATFINITE, __NV_E4M3);
        const float s_q = __half2float(__half(__nv_cvt_fp8_to_halfraw(sf_u8, __NV_E4M3)));
        const float inv = (s_q > 0.f) ? (1.0f / s_q) : 0.0f;
        uint8_t b[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          b[j] = (uint8_t)__nv_cvt_float2_to_fp4x2(
              make_float2(x[2 * j] * inv, x[2 * j + 1] * inv), __NV_E2M1, cudaRoundNearest);
        }
        qa[ks][2 * half + hh] = (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
        const uint32_t sf0 = __shfl_sync(0xffffffffu, (uint32_t)sf_u8, 4 * g + 0);
        const uint32_t sf1 = __shfl_sync(0xffffffffu, (uint32_t)sf_u8, 4 * g + 2);
        sf_half[half] = sf0 | (sf1 << 8);
      }
      if ((lane & 1) == hh) sfa_ks = sf_half[0] | (sf_half[1] << 16);
    }
    sfa[ks] = sfa_ks;
  }
}

__device__ __forceinline__ void issue_block(
    const uint8_t* kv_pages, const uint8_t* kv_scales, const int* pt,
    const int* tpos, bool dense, int nkeys, uint8_t* sm, int b, int st) {
  const int tid = threadIdx.x;
  uint8_t* cod = sm + kOffCode + st * kCodeB;
  uint8_t* scl = sm + kOffScl + st * kSclB;
  uint8_t* val = sm + kOffValid + st * kBlk;
  const int c = tid & 15;  // 16 threads per key row x 16 B = 256 B FP4!
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int k = (tid >> 4) + 16 * it;
    const int j = b * kBlk + k;
    int kp = -1;
    if (j < nkeys) kp = dense ? j : __ldg(tpos + j);
    const bool ok = (kp >= 0);
    const uint8_t* src = kv_pages;
    const uint8_t* sc_src = kv_scales;
    if (ok) {
      const int pg = __ldg(pt + (kp / kPage));
      const size_t row_idx = (size_t)pg * kPage + (kp % kPage);
      src = kv_pages + row_idx * (kKvLora / 2) + c * 16;
      sc_src = kv_scales + row_idx * (kKvLora / 16) + c * 16;
    }
    cp16(cod + k * (kKvLora / 2) + swz(k, c) * 16, src, ok);
    if (c < 2) cp16(scl + k * (kKvLora / 16) + c * 16, sc_src, ok);
    if (c == 0) val[k] = ok ? 1 : 0;
  }
}

__device__ __forceinline__ void qk_block_nvf4(const uint8_t* cod, const uint8_t* scl, int kg, int dg,
                                              const uint32_t (&qa)[4][4], const uint32_t (&sfa)[4],
                                              float (&acc)[2][4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    const int k = 16 * kg + 8 * j + g;
    const uint8_t* row = cod + k * (kKvLora / 2);
    const uint4 sfb4 = *reinterpret_cast<const uint4*>(scl + k * 32 + 16 * dg);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      uint32_t b[2];
      b[0] = reinterpret_cast<const uint32_t*>(row + swz(k, 8 * dg + 2 * ks    ) * 16)[t];
      b[1] = reinterpret_cast<const uint32_t*>(row + swz(k, 8 * dg + 2 * ks + 1) * 16)[t];
      mma_nvf4(acc[j], qa[ks], b, sfa[ks], word_of(sfb4, ks));
    }
  }
}

__device__ __forceinline__ void pv_block(const uint8_t* cod, const uint8_t* scl, const uint16_t* ps, int w, float (&o)[8][4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int s = 0; s < kBlk / 16; ++s) {
    uint32_t af[4];
    ldsm_x4(af, ps + (lane & 15) * kPS + 16 * s + (lane >> 4) * 8);
    const int k0 = 16 * s + 2 * t;
    const int ks[4] = {k0, k0 + 1, k0 + 8, k0 + 9};
    const int c = 2 * w + (g >> 2), off = (g & 3) * 4;
    uint32_t v[4], sb[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      v[i] = *reinterpret_cast<const uint32_t*>(cod + ks[i] * (kKvLora / 2) + swz(ks[i], c) * 16 + off);
      sb[i] = scl[ks[i] * 32 + 4 * w + (g >> 1)];
    }
    const uint32_t s01 = e4m3x2_h2(sb[0] | (sb[1] << 8));
    const uint32_t s23 = e4m3x2_h2(sb[2] | (sb[3] << 8));
    const uint32_t e01 = (v[0] & 0x0F0F0F0Fu) | ((v[1] & 0x0F0F0F0Fu) << 4);
    const uint32_t o01 = ((v[0] >> 4) & 0x0F0F0F0Fu) | (v[1] & 0xF0F0F0F0u);
    const uint32_t e23 = (v[2] & 0x0F0F0F0Fu) | ((v[3] & 0x0F0F0F0Fu) << 4);
    const uint32_t o23 = ((v[2] >> 4) & 0x0F0F0F0Fu) | (v[3] & 0xF0F0F0F0u);
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      const uint32_t x01 = ((n & 1) ? o01 : e01) >> (8 * (n >> 1));
      const uint32_t x23 = ((n & 1) ? o23 : e23) >> (8 * (n >> 1));
      mma_f16(o[n], af, hmul2(e2m1x2_h2(x01), s01), hmul2(e2m1x2_h2(x23), s23));
    }
  }
}
}  // namespace ds_pa

__global__ void __launch_bounds__(ds_pa::kThreads, 1) k_nope_mla_ds_p(
    const __nv_bfloat16* __restrict__ q_abs,
    const uint8_t* __restrict__ kv_pages,
    const uint8_t* __restrict__ kv_scales,
    const int* __restrict__ pos, const int* __restrict__ row_slot,
    const int* __restrict__ page_table, int max_pages_per_slot,
    const int* __restrict__ topk_pos, int r_start, int M,
    __nv_bfloat16* __restrict__ ctx_lat) {
  using namespace ds_pa;
  extern __shared__ __align__(16) uint8_t sm[];
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, kg = w >> 1, dg = w & 1, g = lane >> 2, t = lane & 3;
  float* sx = reinterpret_cast<float*>(sm + kOffSx);
  float* red_m = reinterpret_cast<float*>(sm + kOffRed);
  float* red_l = red_m + 4 * kHeads;
  uint16_t* ps = reinterpret_cast<uint16_t*>(sm + kOffP);

  const int G = gridDim.x;
  const int rows_total = M - r_start;
  if ((int)blockIdx.x >= rows_total) return;

  auto row_info = [&](int r, bool& dense, int& nkeys, const int*& pt, const int*& tpos) {
    const int p = __ldg(pos + r);
    const int sl = row_slot ? __ldg(row_slot + r) : 0;
    dense = (p < kTopK);
    nkeys = dense ? (p + 1) : (kTopK + ((p + 1) % kKPool));
    pt = page_table + (size_t)sl * max_pages_per_slot;
    tpos = topk_pos + (size_t)r * (kTopK + kKPool);
  };

  int r_cur = r_start + (int)blockIdx.x;
  bool d_cur; int nk_cur; const int *pt_cur, *tp_cur;
  row_info(r_cur, d_cur, nk_cur, pt_cur, tp_cur);
  int nb_cur = (nk_cur + kBlk - 1) / kBlk;

  int st_cur = 0;
  issue_q(q_abs, sm, r_cur);
  if (nb_cur > 0) issue_block(kv_pages, kv_scales, pt_cur, tp_cur, d_cur, nk_cur, sm, 0, st_cur);
  cp_commit();

  uint32_t qa[4][4];
  uint32_t sfa[4];
  float o[8][4];

  while (r_cur < M) {
    const int r_nxt = r_cur + G;
    const bool has_nxt = (r_nxt < M);
    bool d_nxt = false; int nk_nxt = 0; const int *pt_nxt = nullptr, *tp_nxt = nullptr;
    if (has_nxt) row_info(r_nxt, d_nxt, nk_nxt, pt_nxt, tp_nxt);

    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
#pragma unroll
    for (int n = 0; n < 8; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;

    for (int b = 0; b < nb_cur; ++b) {
      const int st_nxt = st_cur ^ 1;
      const bool issue_next_blk = (b + 1 < nb_cur);
      const bool issue_next_row = (!issue_next_blk && has_nxt);
      if (issue_next_blk) {
        issue_block(kv_pages, kv_scales, pt_cur, tp_cur, d_cur, nk_cur, sm, b + 1, st_nxt);
        cp_commit();
        cp_wait<1>();
      } else if (issue_next_row) {
        if (b > 0) {
          issue_q(q_abs, sm, r_nxt);
          if (nk_nxt > 0) issue_block(kv_pages, kv_scales, pt_nxt, tp_nxt, d_nxt, nk_nxt, sm, 0, st_nxt);
          cp_commit();
          cp_wait<1>();
        } else {
          cp_wait0();
        }
      } else {
        cp_wait0();
      }
      __syncthreads();
      if (b == 0) {
        load_q_nvf4(sm, dg, qa, sfa);
        if (!issue_next_blk && has_nxt) {
          __syncthreads();
          issue_q(q_abs, sm, r_nxt);
          if (nk_nxt > 0) issue_block(kv_pages, kv_scales, pt_nxt, tp_nxt, d_nxt, nk_nxt, sm, 0, st_nxt);
          cp_commit();
        }
      }

      const uint8_t* cod = sm + kOffCode + st_cur * kCodeB;
      const uint8_t* scl = sm + kOffScl + st_cur * kSclB;
      const uint8_t* val = sm + kOffValid + st_cur * kBlk;

      float s[2][4];
      qk_block_nvf4(cod, scl, kg, dg, qa, sfa, s);
      {
        float* mine = sx + (w * 32 + lane) * 8;
        *reinterpret_cast<float4*>(mine)     = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
        *reinterpret_cast<float4*>(mine + 4) = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
        bar_sync(1 + kg, 64);
        const float* peer = sx + ((w ^ 1) * 32 + lane) * 8;
        const float4 o0 = *reinterpret_cast<const float4*>(peer);
        const float4 o1 = *reinterpret_cast<const float4*>(peer + 4);
        s[0][0] += o0.x; s[0][1] += o0.y; s[0][2] += o0.z; s[0][3] += o0.w;
        s[1][0] += o1.x; s[1][1] += o1.y; s[1][2] += o1.z; s[1][3] += o1.w;
      }

#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int k0 = 16 * kg + 8 * j + 2 * t;
        const int k1 = k0 + 1;
        s[j][0] = val[k0] ? (s[j][0] * kAttnScale) : -INFINITY;
        s[j][1] = val[k1] ? (s[j][1] * kAttnScale) : -INFINITY;
        s[j][2] = val[k0] ? (s[j][2] * kAttnScale) : -INFINITY;
        s[j][3] = val[k1] ? (s[j][3] * kAttnScale) : -INFINITY;
      }
      float mx0 = fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1]));
      float mx1 = fmaxf(fmaxf(s[0][2], s[0][3]), fmaxf(s[1][2], s[1][3]));
#pragma unroll
      for (int x = 1; x < 4; x <<= 1) {
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, x));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, x));
      }
      if (dg == 0 && t == 0) {
        red_m[kg * kHeads + g    ] = mx0;
        red_m[kg * kHeads + g + 8] = mx1;
      }

      auto make_p = [&](float mm0, float mm1) {
        float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const float p0 = (s[j][0] > -1e29f) ? __expf(s[j][0] - mm0) : 0.f;
          const float p1 = (s[j][1] > -1e29f) ? __expf(s[j][1] - mm0) : 0.f;
          const float p2 = (s[j][2] > -1e29f) ? __expf(s[j][2] - mm1) : 0.f;
          const float p3 = (s[j][3] > -1e29f) ? __expf(s[j][3] - mm1) : 0.f;
          sum0 += p0 + p1;
          sum1 += p2 + p3;
          if (dg == 0) {
            const int col = 16 * kg + 8 * j + 2 * t;
            *reinterpret_cast<uint32_t*>(ps + g * kPS + col)       = pack_h2(p0, p1);
            *reinterpret_cast<uint32_t*>(ps + (g + 8) * kPS + col) = pack_h2(p2, p3);
          }
        }
#pragma unroll
        for (int x = 1; x < 4; x <<= 1) {
          sum0 += __shfl_xor_sync(0xffffffffu, sum0, x);
          sum1 += __shfl_xor_sync(0xffffffffu, sum1, x);
        }
        if (dg == 0 && t == 0) {
          red_l[kg * kHeads + g    ] = sum0;
          red_l[kg * kHeads + g + 8] = sum1;
        }
      };

      if (b > 0) make_p(m0, m1);
      if (__syncthreads_or(b == 0 || mx0 > m0 + kLazy || mx1 > m1 + kLazy)) {
        float bm0 = red_m[g], bm1 = red_m[g + 8];
#pragma unroll
        for (int q = 1; q < 4; ++q) {
          bm0 = fmaxf(bm0, red_m[q * kHeads + g]);
          bm1 = fmaxf(bm1, red_m[q * kHeads + g + 8]);
        }
        const float mn0 = fmaxf(m0, bm0), mn1 = fmaxf(m1, bm1);
        const float al0 = (m0 <= -1e29f || mn0 <= -1e29f) ? 0.f : __expf(m0 - mn0);
        const float al1 = (m1 <= -1e29f || mn1 <= -1e29f) ? 0.f : __expf(m1 - mn1);
        l0 *= al0; l1 *= al1;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          o[n][0] *= al0; o[n][1] *= al0;
          o[n][2] *= al1; o[n][3] *= al1;
        }
        m0 = mn0; m1 = mn1;
        make_p(m0, m1);
        __syncthreads();
      }
      l0 += red_l[g    ] + red_l[kHeads + g    ] + red_l[2 * kHeads + g    ] + red_l[3 * kHeads + g    ];
      l1 += red_l[g + 8] + red_l[kHeads + g + 8] + red_l[2 * kHeads + g + 8] + red_l[3 * kHeads + g + 8];
      pv_block(cod, scl, ps, w, o);
      __syncthreads();
      st_cur = st_nxt;
    }

    const float inv0 = (l0 > 0.f) ? (1.0f / l0) : 0.f;
    const float inv1 = (l1 > 0.f) ? (1.0f / l1) : 0.f;
    const int dbase = 64 * w + 16 * t;
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const float inv = hh ? inv1 : inv0;
      uint32_t wv[8];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        wv[i    ] = pack_bf16(o[2 * i][2 * hh    ] * inv, o[2 * i + 1][2 * hh    ] * inv);
        wv[4 + i] = pack_bf16(o[2 * i][2 * hh + 1] * inv, o[2 * i + 1][2 * hh + 1] * inv);
      }
      uint4* dst = reinterpret_cast<uint4*>(ctx_lat + ((size_t)r_cur * kHeads + g + 8 * hh) * kKvLora + dbase);
      dst[0] = make_uint4(wv[0], wv[1], wv[2], wv[3]);
      dst[1] = make_uint4(wv[4], wv[5], wv[6], wv[7]);
    }

    r_cur = r_nxt;
    d_cur = d_nxt; nk_cur = nk_nxt; pt_cur = pt_nxt; tp_cur = tp_nxt;
    nb_cur = (nk_cur + kBlk - 1) / kBlk;
  }
}

// Gather Block-16 FP4 KV rows [0..N_k-1] -> contiguous scaled BF16 [N_k, 512] for cuBLAS dense attention (p < 2048)!
__global__ void __launch_bounds__(128) k_gather_kv_dense_bf16(
    const uint8_t* __restrict__ kv_pages, const uint8_t* __restrict__ kv_scales,
    const int* __restrict__ page_table, int max_pages_per_slot,
    const int* __restrict__ row_slot, int N_k, __nv_bfloat16* __restrict__ out) {
  const int kp = blockIdx.x, tid = threadIdx.x;
  if (kp >= N_k) return;
  const int sl = row_slot ? row_slot[0] : 0;
  const int pg = page_table[(size_t)sl * max_pages_per_slot + (kp / kPage)];
  const size_t row_idx = (size_t)pg * kPage + (kp % kPage);
  const uint16_t raw = reinterpret_cast<const uint16_t*>(kv_pages + row_idx * (kKvLora / 2))[tid];
  const uint32_t sb = kv_scales[row_idx * (kKvLora / 16) + (tid >> 2)];
  const uint32_t hs = e4m3x2_h2_dsa(sb | (sb << 8));
  const uint32_t h0 = hmul2_dsa(e2m1x2_h2_dsa(raw), hs);
  const uint32_t h1 = hmul2_dsa(e2m1x2_h2_dsa(raw >> 8), hs);
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
  const __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x, f0.y);
  const __nv_bfloat162 b1 = __floats2bfloat162_rn(f1.x, f1.y);
  reinterpret_cast<uint2*>(out + (size_t)kp * kKvLora)[tid] =
      make_uint2(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
}

// Fast 1-pass register causal softmax for dense prefill S [mb*16, N_k] (N_k <= 2048) -> P [mb*16, N_k] BF16
__global__ void __launch_bounds__(256) k_dense_causal_softmax(
    const float* __restrict__ S_f32, const int* __restrict__ pos, int N_k,
    __nv_bfloat16* __restrict__ P_bf16) {
  const int row = blockIdx.x, tid = threadIdx.x;
  const int lr = row / kHeads;
  const int p = pos[lr];
  const float* sr = S_f32 + (size_t)row * N_k;
  __nv_bfloat16* pr = P_bf16 + (size_t)row * N_k;

  float v[8];
  float mx = -INFINITY;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int k = tid + i * 256;
    if (k < N_k && k <= p) {
      v[i] = sr[k];
      mx = fmaxf(mx, v[i]);
    } else {
      v[i] = -INFINITY;
    }
  }
  __shared__ float s_red[8];
  mx = warp_max(mx);
  if ((tid & 31) == 0) s_red[tid >> 5] = mx;
  __syncthreads();
  if (tid < 32) {
    float x = (tid < 8) ? s_red[tid] : -INFINITY;
    x = warp_max(x);
    if (tid == 0) s_red[0] = x;
  }
  __syncthreads();
  mx = s_red[0];

  float l = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int k = tid + i * 256;
    if (k < N_k && k <= p) {
      v[i] = __expf(v[i] - mx);
      l += v[i];
    } else {
      v[i] = 0.f;
    }
  }
  l = warp_sum(l);
  if ((tid & 31) == 0) s_red[tid >> 5] = l;
  __syncthreads();
  if (tid < 32) {
    float x = (tid < 8) ? s_red[tid] : 0.f;
    x = warp_sum(x);
    if (tid == 0) s_red[0] = (x > 0.f) ? (1.0f / x) : 0.f;
  }
  __syncthreads();
  const float inv_l = s_red[0];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int k = tid + i * 256;
    if (k < N_k) pr[k] = __float2bfloat16_rn(v[i] * inv_l);
  }
}

__global__ void __launch_bounds__(256) k_nope_mla_reduce(
    const float* __restrict__ split_acc, const float* __restrict__ split_ml,
    int n_splits, __nv_bfloat16* __restrict__ ctx_lat) {
  const int h = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
  const size_t base = ((size_t)r * kHeads + h) * n_splits;
  float m_all = -INFINITY;
  for (int s = 0; s < n_splits; ++s) m_all = fmaxf(m_all, split_ml[(base + s) * 2 + 0]);
  float l_all = 0.f, v0 = 0.f, v1 = 0.f;
  for (int s = 0; s < n_splits; ++s) {
    const float ms = split_ml[(base + s) * 2 + 0];
    const float ls = split_ml[(base + s) * 2 + 1];
    if (ls > 0.f) {
      const float fac = expf(ms - m_all);
      l_all += ls * fac;
      const float* sa = split_acc + (base + s) * kKvLora;
      v0 = fmaf(fac, sa[tid], v0);
      v1 = fmaf(fac, sa[tid + 256], v1);
    }
  }
  const float inv_l = (l_all > 0.f) ? (1.0f / l_all) : 0.f;
  __nv_bfloat16* dst = ctx_lat + ((size_t)r * kHeads + h) * kKvLora;
  dst[tid] = __float2bfloat16_rn(v0 * inv_l);
  dst[tid + 256] = __float2bfloat16_rn(v1 * inv_l);
}

// ---- ds41f-ported Fused MXFP4 Indexer Scorer + 2-Pass Radix Top-512 Select (Prefill M >= 64) ----
// Replaces 2,816-launch cuBLAS + k_idx_reduce_relu + 55-barrier bitonic sort (678 ms -> ~30 ms at 16K!)
namespace ds_idx {
constexpr int kSThreads = 256, kSWarps = 8, kSTiles = 2;
constexpr int kSPos = kSWarps * kSTiles * 16;  // 256 pools per CTA
constexpr int kSRows = 8;

__device__ __forceinline__ void mma_fp4(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                        uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb) {
  asm("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
}
__device__ __forceinline__ uint32_t key_from_bf16(uint16_t b) { return (b & 0x8000u) ? (~(uint32_t)b & 0xFFFFu) : ((uint32_t)b | 0x8000u); }
__device__ __forceinline__ uint16_t f2bf_u16(float f) {
  __nv_bfloat16 b = __float2bfloat16_rn(f);
  return *reinterpret_cast<const uint16_t*>(&b);
}
__device__ __forceinline__ uint32_t bf16x2_rn(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ uint32_t relu_mul_bf16x2(uint32_t x, uint32_t w) {
  uint32_t r, z = 0;
  asm("{.reg .b32 t; max.bf16x2 t, %1, %3; mul.rn.bf16x2 %0, t, %2;}" : "=r"(r) : "r"(x), "r"(w), "r"(z));
  return r;
}
__device__ __forceinline__ uint8_t ue8m0_from_amax(float amax, float& inv_scale) {
  const float s = amax * (1.0f / 6.0f);
  if (s <= 1e-30f) { inv_scale = 0.f; return 0u; }
  const uint32_t u = __float_as_uint(s);
  int e = (int)((u >> 23) & 0xFFu) + ((u & 0x7FFFFFu) ? 1 : 0);
  if (e < 1) e = 1;
  if (e > 254) e = 254;
  inv_scale = __uint_as_float((uint32_t)(254 - e) << 23);
  return (uint8_t)e;
}

// Quantize one 128-dim float vector -> 64 B pre-permuted MXFP4 (4 uint4 chunks for t=0..3) + uint32_t 4x ue8m0!
// 1 warp (32 threads) per 128-dim vector: lane i handles 4 elements (block b = i >> 3, pos in block = i & 7 -> NO:
// simpler: 4 threads per 128-dim vector, 1 thread per 32-element block!).
template <typename T>
__device__ __forceinline__ void quant_vec128_mxfp4_warp(
    const T* src128, uint4* dst_u4, uint32_t* dst_sc, int sub_lane) {
  // sub_lane in 0..3 owns 32-element block `b = sub_lane` (dims 32*b .. 32*b+31)
  float v[32], amax = 0.f;
  if constexpr (sizeof(T) == 2) {
    const uint4* s4 = reinterpret_cast<const uint4*>(src128 + sub_lane * 32);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint4 raw = s4[i];
      const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(bp[j]);
        v[8 * i + 2 * j + 0] = f.x;
        v[8 * i + 2 * j + 1] = f.y;
        amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
      }
    }
  } else {
    const float4* s4 = reinterpret_cast<const float4*>(src128 + sub_lane * 32);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float4 f = s4[i];
      v[4 * i + 0] = f.x; v[4 * i + 1] = f.y; v[4 * i + 2] = f.z; v[4 * i + 3] = f.w;
      amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w))));
    }
  }
  float inv;
  const uint8_t e = ue8m0_from_amax(amax, inv);
  uint32_t w[4];
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    uint8_t b4[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      b4[j] = (uint8_t)__nv_cvt_float2_to_fp4x2(
          make_float2(v[8 * t + 2 * j] * inv, v[8 * t + 2 * j + 1] * inv), __NV_E2M1, cudaRoundNearest);
    }
    w[t] = (uint32_t)b4[0] | ((uint32_t)b4[1] << 8) | ((uint32_t)b4[2] << 16) | ((uint32_t)b4[3] << 24);
  }
  // Transpose 4x4 (b=sub_lane, t=0..3) across the 4-thread quad so thread `t` writes dst_u4[t] = {w_b0[t], w_b1[t], w_b2[t], w_b3[t]}!
  const int quad = (threadIdx.x & 31) & ~3;
  uint32_t e0 = __shfl_sync(0xffffffffu, (uint32_t)e, quad + 0);
  uint32_t e1 = __shfl_sync(0xffffffffu, (uint32_t)e, quad + 1);
  uint32_t e2 = __shfl_sync(0xffffffffu, (uint32_t)e, quad + 2);
  uint32_t e3 = __shfl_sync(0xffffffffu, (uint32_t)e, quad + 3);
  if (sub_lane == 0) *dst_sc = e0 | (e1 << 8) | (e2 << 16) | (e3 << 24);
  // Each sub_lane t gathers w[t] from b=0,1,2,3:
  uint32_t col0 = __shfl_sync(0xffffffffu, w[0], quad + 0);
  uint32_t col1 = __shfl_sync(0xffffffffu, w[1], quad + 0);
  uint32_t col2 = __shfl_sync(0xffffffffu, w[2], quad + 0);
  uint32_t col3 = __shfl_sync(0xffffffffu, w[3], quad + 0);
  uint32_t u0 = (sub_lane == 0) ? col0 : (sub_lane == 1) ? col1 : (sub_lane == 2) ? col2 : col3;
  col0 = __shfl_sync(0xffffffffu, w[0], quad + 1);
  col1 = __shfl_sync(0xffffffffu, w[1], quad + 1);
  col2 = __shfl_sync(0xffffffffu, w[2], quad + 1);
  col3 = __shfl_sync(0xffffffffu, w[3], quad + 1);
  uint32_t u1 = (sub_lane == 0) ? col0 : (sub_lane == 1) ? col1 : (sub_lane == 2) ? col2 : col3;
  col0 = __shfl_sync(0xffffffffu, w[0], quad + 2);
  col1 = __shfl_sync(0xffffffffu, w[1], quad + 2);
  col2 = __shfl_sync(0xffffffffu, w[2], quad + 2);
  col3 = __shfl_sync(0xffffffffu, w[3], quad + 2);
  uint32_t u2 = (sub_lane == 0) ? col0 : (sub_lane == 1) ? col1 : (sub_lane == 2) ? col2 : col3;
  col0 = __shfl_sync(0xffffffffu, w[0], quad + 3);
  col1 = __shfl_sync(0xffffffffu, w[1], quad + 3);
  col2 = __shfl_sync(0xffffffffu, w[2], quad + 3);
  col3 = __shfl_sync(0xffffffffu, w[3], quad + 3);
  uint32_t u3 = (sub_lane == 0) ? col0 : (sub_lane == 1) ? col1 : (sub_lane == 2) ? col2 : col3;
  dst_u4[sub_lane] = make_uint4(u0, u1, u2, u3);
}

__global__ void __launch_bounds__(256) k_quant_idx_k_mxfp4(
    const float* __restrict__ idx_pages, const int* __restrict__ page_table,
    int max_pages_per_slot, const int* __restrict__ row_slot, int max_pools,
    uint8_t* __restrict__ out_k, uint32_t* __restrict__ out_sc) {
  const int vec_id = ((int)blockIdx.x * blockDim.x + threadIdx.x) >> 2;
  const int sub = threadIdx.x & 3;
  if (vec_id >= max_pools) return;
  const int sl = row_slot ? row_slot[0] : 0;
  const int pg = page_table[(size_t)sl * max_pages_per_slot + (vec_id / kPagePools)];
  const float* src = idx_pages + ((size_t)pg * kPagePools + (vec_id % kPagePools)) * kIdxDim;
  quant_vec128_mxfp4_warp(src, reinterpret_cast<uint4*>(out_k + (size_t)vec_id * 64), out_sc + vec_id, sub);
}

__global__ void __launch_bounds__(256) k_quant_idx_q_mxfp4(
    const float* __restrict__ iq_f, int n_vecs,
    uint8_t* __restrict__ out_q, uint32_t* __restrict__ out_sc) {
  const int vec_id = ((int)blockIdx.x * blockDim.x + threadIdx.x) >> 2;
  const int sub = threadIdx.x & 3;
  if (vec_id >= n_vecs) return;
  quant_vec128_mxfp4_warp(iq_f + (size_t)vec_id * kIdxDim,
                          reinterpret_cast<uint4*>(out_q + (size_t)vec_id * 64), out_sc + vec_id, sub);
}

__global__ void __launch_bounds__(256) k_quant_idx_q_bf16_mxfp4(
    const __nv_bfloat16* __restrict__ iq_b, int n_vecs,
    uint8_t* __restrict__ out_q, uint32_t* __restrict__ out_sc) {
  const int vec_id = ((int)blockIdx.x * blockDim.x + threadIdx.x) >> 2;
  const int sub = threadIdx.x & 3;
  if (vec_id >= n_vecs) return;
  quant_vec128_mxfp4_warp(iq_b + (size_t)vec_id * kIdxDim,
                          reinterpret_cast<uint4*>(out_q + (size_t)vec_id * 64), out_sc + vec_id, sub);
}

struct SSmem {
  uint8_t q[2][kSRows][kIdxHeads][64];
  uint32_t sc[2][kSRows][kIdxHeads];
  float w[2][kSRows][kIdxHeads];
  int len[2][kSRows];
};

__global__ void __launch_bounds__(kSThreads) k_idx_score_ds_p(
    const uint8_t* __restrict__ q, const uint32_t* __restrict__ qsc, const float* __restrict__ w,
    const int* __restrict__ pos, int rows, int rows_per_cta, int max_pools,
    const uint8_t* __restrict__ k, const uint32_t* __restrict__ ksc,
    uint16_t* __restrict__ keys, int keys_stride) {
  __shared__ __align__(16) SSmem sm;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int base = (int)blockIdx.x * kSPos;
  const int r0 = (int)blockIdx.y * rows_per_cta, r1 = min(rows, r0 + rows_per_cta);
  if (base >= max_pools || r0 >= r1) return;

  auto stage = [&](int rc, int st) {
    const int nr = min(kSRows, r1 - rc);
    const uint8_t* qs = q + (size_t)rc * kIdxHeads * 64;
    for (int i = tid; i < nr * kIdxHeads * 4; i += kSThreads)
      ds_pa::cp16(&sm.q[st][0][0][0] + i * 16, qs + i * 16, true);
    for (int i = tid; i < nr * kIdxHeads / 4; i += kSThreads) {
      ds_pa::cp16(&sm.sc[st][0][0] + i * 4, qsc + (size_t)rc * kIdxHeads + i * 4, true);
      ds_pa::cp16(&sm.w[st][0][0] + i * 4, w + (size_t)rc * kIdxHeads + i * 4, true);
    }
    if (tid < nr) {
      const int p = __ldg(pos + rc + tid);
      sm.len[st][tid] = (p >= kTopK) ? ((p + 1) / kKPool) : 0;
    }
  };
  stage(r0, 0);
  ds_pa::cp_commit();

  uint4 k0[kSTiles], k1[kSTiles];
  uint32_t sa[kSTiles];
#pragma unroll
  for (int j = 0; j < kSTiles; ++j) {
    const int i0 = base + (warp * kSTiles + j) * 16, p0 = i0 + g, p1 = i0 + 8 + g;
    k0[j] = k1[j] = make_uint4(0, 0, 0, 0);
    uint32_t s0 = 0x7f7f7f7fu, s1 = 0x7f7f7f7fu;
    if (p0 < max_pools) {
      k0[j] = __ldg(reinterpret_cast<const uint4*>(k + (size_t)p0 * 64) + t);
      s0 = __ldg(ksc + p0);
    }
    if (p1 < max_pools) {
      k1[j] = __ldg(reinterpret_cast<const uint4*>(k + (size_t)p1 * 64) + t);
      s1 = __ldg(ksc + p1);
    }
    sa[j] = (t & 1) ? s1 : s0;
  }
  const int m = lane & 7, src_lo = m < 4 ? 8 * m : 8 * (m - 4) + 1, src_hi = src_lo + 4;

  for (int rc = r0, it = 0; rc < r1; rc += kSRows, ++it) {
    const int st = it & 1, nr = min(kSRows, r1 - rc);
    ds_pa::cp_wait0();
    __syncthreads();
    if (rc + kSRows < r1) { stage(rc + kSRows, st ^ 1); ds_pa::cp_commit(); }
    for (int rr = 0; rr < nr; ++rr) {
      const int len = sm.len[st][rr];
      uint32_t kv[kSTiles];
      if (base < len) {
        float d[kSTiles][4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int h = nt * 8 + g;
          const uint4 qv = *reinterpret_cast<const uint4*>(&sm.q[st][rr][h][16 * t]);
          const uint32_t qs = sm.sc[st][rr][h];
#pragma unroll
          for (int j = 0; j < kSTiles; ++j) {
            d[j][nt][0] = d[j][nt][1] = d[j][nt][2] = d[j][nt][3] = 0.f;
            mma_fp4(d[j][nt], k0[j].x, k1[j].x, k0[j].y, k1[j].y, qv.x, qv.y, sa[j] & 0xffffu, qs & 0xffffu);
            mma_fp4(d[j][nt], k0[j].z, k1[j].z, k0[j].w, k1[j].w, qv.z, qv.w, sa[j] >> 16, qs >> 16);
          }
        }
        uint32_t wpk[4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const float2 ww = *reinterpret_cast<const float2*>(&sm.w[st][rr][nt * 8 + 2 * t]);
          wpk[nt] = bf16x2_rn(ww.x, ww.y);
        }
#pragma unroll
        for (int j = 0; j < kSTiles; ++j) {
          const int i0 = base + (warp * kSTiles + j) * 16;
          float acc0 = 0.f, acc1 = 0.f;
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            const uint32_t u01 = relu_mul_bf16x2(bf16x2_rn(d[j][nt][0], d[j][nt][1]), wpk[nt]);
            const uint32_t u23 = relu_mul_bf16x2(bf16x2_rn(d[j][nt][2], d[j][nt][3]), wpk[nt]);
            acc0 += __uint_as_float(u01 << 16) + __uint_as_float(u01 & 0xffff0000u);
            acc1 += __uint_as_float(u23 << 16) + __uint_as_float(u23 & 0xffff0000u);
          }
          acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
          acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
          acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
          acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
          const uint32_t key0 = (i0 + g < len) ? key_from_bf16(f2bf_u16(acc0)) : 0u;
          const uint32_t key1 = (i0 + 8 + g < len) ? key_from_bf16(f2bf_u16(acc1)) : 0u;
          kv[j] = (t == 0) ? key0 : key1;
        }
      } else {
#pragma unroll
        for (int j = 0; j < kSTiles; ++j) kv[j] = 0u;
      }
      const int r = rc + rr;
      uint32_t wd = 0;
#pragma unroll
      for (int j = 0; j < kSTiles; ++j) {
        const uint32_t lo = __shfl_sync(0xffffffffu, kv[j], src_lo);
        const uint32_t hi = __shfl_sync(0xffffffffu, kv[j], src_hi);
        if ((lane >> 3) == j) wd = lo | (hi << 16);
      }
      if (lane < 8 * kSTiles) {
        const int col_u32 = (base + warp * kSTiles * 16) / 2 + lane;
        if (col_u32 * 2 < keys_stride) {
          reinterpret_cast<uint32_t*>(keys + (size_t)r * keys_stride)[col_u32] = wd;
        }
      }
    }
  }
}

// 2-Pass 8-bit Radix Histogram Top-512 Pool Selector (ONLY 4 __syncthreads() total — O(N) instead of bitonic!)
__global__ void __launch_bounds__(256) k_idx_topk_radix(
    const uint16_t* __restrict__ keys, int keys_stride,
    const int* __restrict__ pos, int r0, int nr,
    int* __restrict__ topk_pos) {
  const int lr = blockIdx.x, tid = threadIdx.x;
  if (lr >= nr) return;
  const int r = r0 + lr;
  const int p = pos[r];
  if (p < kTopK) return;
  const int vis_pools = (p + 1) / kKPool;
  const uint16_t* krow = keys + (size_t)lr * keys_stride;

  __shared__ uint32_t s_hist[256];
  __shared__ uint32_t s_hi, s_above_hi, s_thresh, s_strict_above, s_cnt_gt, s_cnt_eq;

  // Pass 1: 8-bit MSB histogram
  s_hist[tid] = 0;
  __syncthreads();
  for (int i = tid; i < vis_pools; i += 256) atomicAdd(&s_hist[krow[i] >> 8], 1u);
  __syncthreads();
  if (tid == 0) {
    uint32_t acc = 0;
    uint32_t hi = 0;
    for (int b = 255; b >= 0; --b) {
      const uint32_t c = s_hist[b];
      if (acc + c >= (uint32_t)kTopPools) { hi = (uint32_t)b; break; }
      acc += c;
    }
    s_hi = hi;
    s_above_hi = acc;
  }
  __syncthreads();
  const uint32_t hi = s_hi;

  // Pass 2: 8-bit LSB histogram within bucket `hi`
  s_hist[tid] = 0;
  __syncthreads();
  for (int i = tid; i < vis_pools; i += 256) {
    const uint16_t kv = krow[i];
    if ((uint32_t)(kv >> 8) == hi) atomicAdd(&s_hist[kv & 0xFFu], 1u);
  }
  __syncthreads();
  if (tid == 0) {
    uint32_t acc = s_above_hi;
    uint32_t lo = 0;
    for (int b = 255; b >= 0; --b) {
      const uint32_t c = s_hist[b];
      if (acc + c >= (uint32_t)kTopPools) { lo = (uint32_t)b; break; }
      acc += c;
    }
    s_thresh = (hi << 8) | lo;
    s_strict_above = acc;
    s_cnt_gt = 0;
    s_cnt_eq = 0;
  }
  __syncthreads();

  // Pass 3: Emit exact 512 pools -> 2048 token positions + tail!
  const uint32_t thresh = s_thresh;
  const uint32_t strict_above = s_strict_above;
  const uint32_t need_eq = (uint32_t)kTopPools - strict_above;
  int* dst = topk_pos + (size_t)r * (kTopK + kKPool);

  for (int i = tid; i < vis_pools; i += 256) {
    const uint32_t kv = (uint32_t)krow[i];
    int slot = -1;
    if (kv > thresh) {
      slot = (int)atomicAdd(&s_cnt_gt, 1u);
    } else if (kv == thresh) {
      const uint32_t eq = atomicAdd(&s_cnt_eq, 1u);
      if (eq < need_eq) slot = (int)(strict_above + eq);
    }
    if (slot >= 0 && slot < kTopPools) {
      const int bp = i * kKPool;
      dst[4 * slot + 0] = bp + 0;
      dst[4 * slot + 1] = bp + 1;
      dst[4 * slot + 2] = bp + 2;
      dst[4 * slot + 3] = bp + 3;
    }
  }
  if (tid < kKPool) {
    const int tp = vis_pools * kKPool + tid;
    dst[kTopK + tid] = (tp <= p) ? tp : -1;
  }
}

struct IdxWs {
  uint8_t *q = nullptr, *k = nullptr;
  uint32_t *qsc = nullptr, *ksc = nullptr;
  uint16_t* keys = nullptr;
  int cap_rows = 0, cap_pools = 0, cap_keys = 0;
};
IdxWs& get_ws(int rows, int max_pools, int batch, int keys_stride) {
  static IdxWs ws;
  if (rows > ws.cap_rows) {
    if (ws.q) { cudaFree(ws.q); cudaFree(ws.qsc); }
    CUDA_CHECK(cudaMalloc(&ws.q,   (size_t)rows * kIdxHeads * 64));
    CUDA_CHECK(cudaMalloc(&ws.qsc, (size_t)rows * kIdxHeads * sizeof(uint32_t)));
    ws.cap_rows = rows;
  }
  if (max_pools > ws.cap_pools) {
    if (ws.k) { cudaFree(ws.k); cudaFree(ws.ksc); }
    const int cap = std::max(max_pools, 32768);
    CUDA_CHECK(cudaMalloc(&ws.k,   (size_t)cap * 64));
    CUDA_CHECK(cudaMalloc(&ws.ksc, (size_t)cap * sizeof(uint32_t)));
    ws.cap_pools = cap;
  }
  const int need_keys = batch * keys_stride;
  if (need_keys > ws.cap_keys) {
    if (ws.keys) cudaFree(ws.keys);
    CUDA_CHECK(cudaMalloc(&ws.keys, (size_t)need_keys * sizeof(uint16_t)));
    ws.cap_keys = need_keys;
  }
  return ws;
}
}  // namespace ds_idx

// 6. Coalesced warp-per-row W_UV projection (decode small-M path)
__global__ void __launch_bounds__(256) k_proj_uv(
    const __nv_bfloat16* __restrict__ ctx_lat, const __nv_bfloat16* __restrict__ w_uv, int M,
    __nv_bfloat16* __restrict__ attn_v) {
  const int tile = blockIdx.x, h = blockIdx.y, m = blockIdx.z;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  __shared__ float sctx[kKvLora];
  const __nv_bfloat16* cr = ctx_lat + ((size_t)m * kHeads + h) * kKvLora;
  sctx[tid] = __bfloat162float(cr[tid]);
  sctx[tid + 256] = __bfloat162float(cr[tid + 256]);
  __syncthreads();

  const float4* sc4 = reinterpret_cast<const float4*>(sctx);
  const float4 xa0 = sc4[2 * lane + 0], xa1 = sc4[2 * lane + 1];
  const float4 xb0 = sc4[2 * (lane + 32) + 0], xb1 = sc4[2 * (lane + 32) + 1];

#pragma unroll
  for (int rep = 0; rep < 2; ++rep) {
    const int d = tile * 16 + warp * 2 + rep;
    const uint4* wr = reinterpret_cast<const uint4*>(w_uv + ((size_t)h * kVDim + d) * kKvLora);
    uint4 u0 = wr[lane], u1 = wr[lane + 32];
    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
    float2 f0 = __bfloat1622float2(p0[0]), f1 = __bfloat1622float2(p0[1]);
    float2 f2 = __bfloat1622float2(p0[2]), f3 = __bfloat1622float2(p0[3]);
    float2 g0 = __bfloat1622float2(p1[0]), g1 = __bfloat1622float2(p1[1]);
    float2 g2 = __bfloat1622float2(p1[2]), g3 = __bfloat1622float2(p1[3]);
    float sum = fmaf(f0.x, xa0.x, fmaf(f0.y, xa0.y, fmaf(f1.x, xa0.z, fmaf(f1.y, xa0.w,
                fmaf(f2.x, xa1.x, fmaf(f2.y, xa1.y, fmaf(f3.x, xa1.z, f3.y * xa1.w)))))));
    sum += fmaf(g0.x, xb0.x, fmaf(g0.y, xb0.y, fmaf(g1.x, xb0.z, fmaf(g1.y, xb0.w,
           fmaf(g2.x, xb1.x, fmaf(g2.y, xb1.y, fmaf(g3.x, xb1.z, g3.y * xb1.w)))))));
    sum = warp_sum(sum);
    if (lane == 0) attn_v[((size_t)m * kHeads + h) * kVDim + d] = __float2bfloat16_rn(sum);
  }
}

}  // namespace

void alloc_pool(KvPool& p, int n_layers, int n_pages, int slots, int max_pages_per_slot) {
  p.n_layers = n_layers; p.n_pages = n_pages; p.slots = slots; p.max_pages_per_slot = max_pages_per_slot;
  CUDA_CHECK(cudaMalloc(&p.kv_pages,  (size_t)n_layers * p.kv_layer_stride() * sizeof(uint8_t)));
  CUDA_CHECK(cudaMalloc(&p.kv_scales, (size_t)n_layers * p.kv_scale_layer_stride() * sizeof(uint8_t)));
  CUDA_CHECK(cudaMalloc(&p.idx_pages, (size_t)n_layers * p.idx_layer_stride() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&p.raw_ring,  (size_t)n_layers * p.raw_layer_stride() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&p.page_table, (size_t)slots * max_pages_per_slot * sizeof(int)));
  CUDA_CHECK(cudaMemset(p.raw_ring, 0, (size_t)n_layers * p.raw_layer_stride() * sizeof(float)));
}
void free_pool(KvPool& p) {
  if (p.kv_pages) cudaFree(p.kv_pages);
  if (p.kv_scales) cudaFree(p.kv_scales);
  if (p.idx_pages) cudaFree(p.idx_pages);
  if (p.raw_ring) cudaFree(p.raw_ring);
  if (p.page_table) cudaFree(p.page_table);
  p = KvPool{};
}
void alloc_scratch(Scratch& s, int max_rows) {
  s.max_rows = max_rows;
  auto mf = [](float*& p, size_t n) { CUDA_CHECK(cudaMalloc(&p, n * sizeof(float))); };
  auto mb = [](__nv_bfloat16*& p, size_t n) { CUDA_CHECK(cudaMalloc(&p, n * sizeof(__nv_bfloat16))); };
  mf(s.qa_f, (size_t)max_rows * kQLora);
  mf(s.kva_f, (size_t)max_rows * kKvLora);
  mb(s.qa_norm, (size_t)max_rows * kQLora);
  mb(s.kva_norm, (size_t)max_rows * kKvLora);
  mf(s.qb_f, (size_t)max_rows * kHeads * kNope);
  mb(s.qb_bf16, (size_t)max_rows * kHeads * kNope);
  mb(s.q_abs, (size_t)max_rows * kHeads * kKvLora);
  mf(s.iq_f, (size_t)max_rows * kIdxHeads * kIdxDim);
  mb(s.iq_bf16, (size_t)max_rows * kIdxHeads * kIdxDim);
  mf(s.ik_f, (size_t)max_rows * kIdxDim);
  mf(s.ig_f, (size_t)max_rows * kIdxDim);
  mf(s.iw_f, (size_t)max_rows * kIdxHeads);
  mf(s.pool_scores, (size_t)max_rows * kPoolTile);
  mb(s.idx_k_bf16, (size_t)kPoolTile * kIdxDim);
  mf(s.idx_dot, (size_t)64 * kIdxHeads * 4096);
  CUDA_CHECK(cudaMalloc(&s.topk_pools, (size_t)max_rows * kTopPools * sizeof(int)));
  mf(s.topk_scores, (size_t)max_rows * kTopPools);
  CUDA_CHECK(cudaMalloc(&s.topk_pos, (size_t)max_rows * (kTopK + kKPool) * sizeof(int)));
  mf(s.split_acc, (size_t)16 * kHeads * kMaxSplits * kKvLora);
  mf(s.split_ml,  (size_t)16 * kHeads * kMaxSplits * 2);
  mb(s.ctx_lat, (size_t)max_rows * kHeads * kKvLora);
  mb(s.attn_v, (size_t)max_rows * kHeads * kVDim);
  // Pre-init cuBLAS handle & MXFP4 indexer workspace at startup to avoid first-request cudaMalloc latency!
  (void)get_cublas(nullptr);
  if (max_rows >= 64) {
    (void)ds_idx::get_ws(max_rows, 32768, std::min(max_rows, 512), 32768);
  }
}
void free_scratch(Scratch& s) {
  float* fs[] = {s.qa_f, s.kva_f, s.qb_f, s.iq_f, s.ik_f, s.ig_f, s.iw_f,
                 s.pool_scores, s.idx_dot, s.topk_scores, s.split_acc, s.split_ml};
  for (float* p : fs) if (p) cudaFree(p);
  __nv_bfloat16* bs[] = {s.qa_norm, s.kva_norm, s.qb_bf16, s.q_abs, s.iq_bf16, s.idx_k_bf16, s.ctx_lat, s.attn_v};
  for (__nv_bfloat16* p : bs) if (p) cudaFree(p);
  if (s.topk_pools) cudaFree(s.topk_pools);
  if (s.topk_pos) cudaFree(s.topk_pos);
  s = Scratch{};
}

void forward_from_qakva(const LayerW& w, KvPool& pool, int layer, Scratch& sc,
                        const __nv_bfloat16* x, const float* qa_full, const float* kva_full,
                        const int* pos, const int* row_slot, int M,
                        float* y_partial, cudaStream_t stream, int max_ctx_hint,
                        __nv_bfloat16* y_partial_bf16, bool skip_x_idx) {
  uint8_t* kv_l = pool.kv_pages + (size_t)layer * pool.kv_layer_stride();
  uint8_t* kvs_l = pool.kv_scales + (size_t)layer * pool.kv_scale_layer_stride();
  float* idx_l = pool.idx_pages + (size_t)layer * pool.idx_layer_stride();
  float* raw_l = pool.raw_ring + (size_t)layer * pool.raw_layer_stride();

  k_norm_qa_kva_store<<<M, 256, 0, stream>>>(
      qa_full, kva_full, w.q_a_norm, w.kv_a_norm, pos, row_slot,
      pool.page_table, pool.max_pages_per_slot, M, sc.qa_norm, sc.kva_norm, kv_l, kvs_l);

  const bool qb_direct_bf16 = (M >= 64 && w.q_b.fmt == kda::kDenseFP8Row);
  const bool iq_direct_bf16 = (M >= 64 && w.idx_wq_b.fmt == kda::kDenseFP8Row);
  kda::LinearBatchItem qa_items[2] = {
      {w.q_b, sc.qb_f, kHeads * kNope, qb_direct_bf16 ? sc.qb_bf16 : nullptr},
      {w.idx_wq_b, sc.iq_f, kIdxHeads * kIdxDim, iq_direct_bf16 ? sc.iq_bf16 : nullptr},
  };
  kda::linear_batch(sc.qa_norm, M, kQLora, qa_items, 2, stream);

  if (!skip_x_idx) {
    kda::LinearBatchItem x_idx_items[3] = {
        {w.idx_wk, sc.ik_f, kIdxDim},
        {w.idx_gate, sc.ig_f, kIdxDim},
        {w.idx_wproj, sc.iw_f, kIdxHeads},
    };
    kda::linear_batch(x, M, kH, x_idx_items, 3, stream);
  }

  // Absorb q_b [M, 16, 256] @ W_UK [16, 256, 512] -> q_abs [M, 16, 512] BF16
  if (M >= 32) {
    if (!qb_direct_bf16) {
      const size_t nq = (size_t)M * kHeads * kNope;
      k_f32_to_bf16<<<(nq + 255) / 256, 256, 0, stream>>>(sc.qb_f, nq, sc.qb_bf16);
    }
    const float alpha = 1.f, beta = 0.f;
    cublasHandle_t h = get_cublas(stream);
    cublasGemmStridedBatchedEx(
        h, CUBLAS_OP_N, CUBLAS_OP_N,
        kKvLora, M, kNope,
        &alpha,
        w.w_uk, CUDA_R_16BF, kKvLora, (long long)kNope * kKvLora,
        sc.qb_bf16, CUDA_R_16BF, kHeads * kNope, (long long)kNope,
        &beta,
        sc.q_abs, CUDA_R_16BF, kHeads * kKvLora, (long long)kKvLora,
        kHeads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  } else {
    k_absorb_q<<<dim3(4, kHeads, M), 128, 0, stream>>>(sc.qb_f, w.w_uk, M, sc.q_abs);
  }

  k_kpool_compress<<<M, 128, 0, stream>>>(
      sc.ik_f, sc.ig_f, w.idx_knorm_w, w.idx_knorm_b, w.idx_ape, raw_l,
      pos, row_slot, pool.page_table, pool.max_pages_per_slot, M, idx_l);
  const int nring = std::min(M, kRawRing);
  k_kpool_ring_write<<<nring, 256, 0, stream>>>(sc.ik_f, sc.ig_f, pos, row_slot, M, M - nring, raw_l);

  const int max_pools = (max_ctx_hint > 0)
      ? std::min(pool.max_pages_per_slot * kPagePools, (max_ctx_hint + kKPool - 1) / kKPool)
      : (pool.max_pages_per_slot * kPagePools);
  if (max_ctx_hint == 0 || max_ctx_hint > kTopK) {
    if (M >= 64) {
      // ds41f-ported Fused MXFP4 Indexer Scorer + 2-Pass Radix Top-512 Select (zero idx_dot DRAM!)
      const int kstride = ((max_pools + ds_idx::kSPos - 1) / ds_idx::kSPos) * ds_idx::kSPos;
      // Keep keys[batch, kstride] <= 32 MiB (L2-friendly!)
      const int batch = std::max(64, std::min(M, (int)((16ull << 20) / std::max(1, kstride))));
      auto& iws = ds_idx::get_ws(M, max_pools, batch, kstride);
      ds_idx::k_quant_idx_k_mxfp4<<<(max_pools * 4 + 255) / 256, 256, 0, stream>>>(
          idx_l, pool.page_table, pool.max_pages_per_slot, row_slot, max_pools, iws.k, iws.ksc);
      const int nq_vecs = M * kIdxHeads;
      if (iq_direct_bf16) {
        ds_idx::k_quant_idx_q_bf16_mxfp4<<<(nq_vecs * 4 + 255) / 256, 256, 0, stream>>>(
            sc.iq_bf16, nq_vecs, iws.q, iws.qsc);
      } else {
        ds_idx::k_quant_idx_q_mxfp4<<<(nq_vecs * 4 + 255) / 256, 256, 0, stream>>>(
            sc.iq_f, nq_vecs, iws.q, iws.qsc);
      }
      const int nblk = (max_pools + ds_idx::kSPos - 1) / ds_idx::kSPos;
      for (int r0 = 0; r0 < M; r0 += batch) {
        const int nr = std::min(batch, M - r0);
        const int rpc = std::max(ds_idx::kSRows, ((nr + 15) / 16 + 7) & ~7);
        const dim3 grid(nblk, (nr + rpc - 1) / rpc);
        ds_idx::k_idx_score_ds_p<<<grid, ds_idx::kSThreads, 0, stream>>>(
            iws.q + (size_t)r0 * kIdxHeads * 64,
            iws.qsc + (size_t)r0 * kIdxHeads,
            sc.iw_f + (size_t)r0 * kIdxHeads,
            pos + r0, nr, rpc, max_pools, iws.k, iws.ksc, iws.keys, kstride);
        ds_idx::k_idx_topk_radix<<<nr, 256, 0, stream>>>(
            iws.keys, kstride, pos, r0, nr, sc.topk_pos);
      }
    } else {
      const int ntiles = std::max(1, (max_pools + kPoolTile - 1) / kPoolTile);
      for (int ti = 0; ti < ntiles; ++ti) {
        const int pbase = ti * kPoolTile;
        const int tp = std::min(kPoolTile, max_pools - pbase);
        k_idx_score_tile<<<dim3((tp + 7) / 8, M), 256, 0, stream>>>(
            sc.iq_f, sc.iw_f, idx_l, pos, row_slot, pool.page_table, pool.max_pages_per_slot,
            pbase, tp, M, sc.pool_scores);
        k_idx_select_merge<<<M, 256, 0, stream>>>(
            sc.pool_scores, pos, pbase, tp, ti == 0, ti == ntiles - 1, M,
            sc.topk_pools, sc.topk_scores, sc.topk_pos);
      }
    }
  }

  // All-16-heads Tensor-Core FlashMLA over Per-Row FP8 KV Cache + cuBLAS dense fast path for p < 2048!
  const int n_splits = (M <= 16) ? 4 : 1;
  if (n_splits > 1) {
    k_nope_mla_mma<true><<<dim3(n_splits, M), 128, 0, stream>>>(
        sc.q_abs, kv_l, kvs_l, pos, row_slot, pool.page_table, pool.max_pages_per_slot,
        sc.topk_pos, n_splits, 0, M, sc.ctx_lat, sc.split_acc, sc.split_ml);
    k_nope_mla_reduce<<<dim3(kHeads, M), 256, 0, stream>>>(
        sc.split_acc, sc.split_ml, n_splits, sc.ctx_lat);
  } else {
    const int pos0_est = (max_ctx_hint > 0 && max_ctx_hint >= M) ? (max_ctx_hint - M) : -1;
    int r_start = 0;
    if (M > 64 && pos0_est >= 0 && pos0_est < kTopK) {
      const int M_dense = std::min(M, kTopK - pos0_est);
      const int N_k = pos0_est + M_dense;  // <= 2048
      // Reuse sc.idx_dot (32 MiB): K_dense [2 MiB] + S_f32 [8 MiB] + P_bf16 [4 MiB] = 14 MiB!
      uint8_t* ws = reinterpret_cast<uint8_t*>(sc.idx_dot);
      auto* K_dense = reinterpret_cast<__nv_bfloat16*>(ws);
      auto* S_f32   = reinterpret_cast<float*>(ws + (2ull << 20));
      auto* P_bf16  = reinterpret_cast<__nv_bfloat16*>(ws + (10ull << 20));
      k_gather_kv_dense_bf16<<<N_k, 128, 0, stream>>>(
          kv_l, kvs_l, pool.page_table, pool.max_pages_per_slot, row_slot, N_k, K_dense);
      cublasHandle_t h = get_cublas(stream);
      const float alpha_s = kAttnScale, alpha_1 = 1.f, beta_0 = 0.f;
      for (int r0 = 0; r0 < M_dense; r0 += 64) {
        const int mb = std::min(64, M_dense - r0);
        // S [mb*16, N_k] row-major = Q [mb*16, 512] @ K_dense [N_k, 512]^T * kAttnScale
        cublasGemmEx(
            h, CUBLAS_OP_T, CUBLAS_OP_N,
            N_k, mb * kHeads, kKvLora,
            &alpha_s,
            K_dense, CUDA_R_16BF, kKvLora,
            sc.q_abs + (size_t)r0 * kHeads * kKvLora, CUDA_R_16BF, kKvLora,
            &beta_0,
            S_f32, CUDA_R_32F, N_k,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        k_dense_causal_softmax<<<mb * kHeads, 256, 0, stream>>>(S_f32, pos + r0, N_k, P_bf16);
        // ctx_lat [mb*16, 512] row-major = P [mb*16, N_k] @ K_dense [N_k, 512]
        cublasGemmEx(
            h, CUBLAS_OP_N, CUBLAS_OP_N,
            kKvLora, mb * kHeads, N_k,
            &alpha_1,
            K_dense, CUDA_R_16BF, kKvLora,
            P_bf16, CUDA_R_16BF, N_k,
            &beta_0,
            sc.ctx_lat + (size_t)r0 * kHeads * kKvLora, CUDA_R_16BF, kKvLora,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
      }
      r_start = M_dense;
    }
    if (r_start < M) {
      static int nsm = 0;
      if (!nsm) {
        CUDA_CHECK(cudaFuncSetAttribute(k_nope_mla_ds_p, cudaFuncAttributeMaxDynamicSharedMemorySize, ds_pa::kSmem));
        int dev = 0;
        CUDA_CHECK(cudaGetDevice(&dev));
        CUDA_CHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev));
      }
      const int grid = std::min(nsm, M - r_start);
      k_nope_mla_ds_p<<<grid, ds_pa::kThreads, ds_pa::kSmem, stream>>>(
          sc.q_abs, kv_l, kvs_l, pos, row_slot, pool.page_table, pool.max_pages_per_slot,
          sc.topk_pos, r_start, M, sc.ctx_lat);
    }
  }

  // Project ctx_lat [M, 16, 512] @ W_UV [16, 256, 512]^T -> attn_v [M, 16, 256] BF16
  if (M >= 32) {
    const float alpha = 1.f, beta = 0.f;
    cublasHandle_t h = get_cublas(stream);
    cublasGemmStridedBatchedEx(
        h, CUBLAS_OP_T, CUBLAS_OP_N,
        kVDim, M, kKvLora,
        &alpha,
        w.w_uv, CUDA_R_16BF, kKvLora, (long long)kVDim * kKvLora,
        sc.ctx_lat, CUDA_R_16BF, kHeads * kKvLora, (long long)kKvLora,
        &beta,
        sc.attn_v, CUDA_R_16BF, kHeads * kVDim, (long long)kVDim,
        kHeads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  } else {
    k_proj_uv<<<dim3(16, kHeads, M), 256, 0, stream>>>(sc.ctx_lat, w.w_uv, M, sc.attn_v);
  }

  if (y_partial_bf16 && M >= 64 && w.o_proj.fmt == kda::kDenseNVFP4) {
    kda::linear_mat_bf16_out(w.o_proj, sc.attn_v, M, y_partial_bf16, kH, stream);
  } else {
    kda::linear_mat(w.o_proj, sc.attn_v, M, y_partial, kH, stream);
  }
}

void forward(const LayerW& w, KvPool& pool, int layer, Scratch& sc,
             const __nv_bfloat16* x, const int* pos, const int* row_slot, int M,
             float* y_partial, cudaStream_t stream, int max_ctx_hint,
             __nv_bfloat16* y_partial_bf16,
             const uint8_t* x_nib, const uint8_t* x_sf) {
  if (x_nib && x_sf && M >= 64 && w.kv_a.fmt == kda::kDenseBF16 &&
      w.idx_wk.fmt == kda::kDenseBF16 && w.idx_gate.fmt == kda::kDenseBF16 && w.idx_wproj.fmt == kda::kDenseBF16) {
    if (w.q_a.fmt == kda::kDenseNVFP4) {
      kda::linear_mat_nvf4_in(w.q_a, x_nib, x_sf, M, sc.qa_f, kQLora, stream);
    } else {
      kda::linear_mat(w.q_a, x, M, sc.qa_f, kQLora, stream);
    }
    kda::LinearBatchItem bf_items[4] = {
        {w.kv_a, sc.kva_f, kKvLora},
        {w.idx_wk, sc.ik_f, kIdxDim},
        {w.idx_gate, sc.ig_f, kIdxDim},
        {w.idx_wproj, sc.iw_f, kIdxHeads},
    };
    kda::linear_batch_nvf4_in(x_nib, x_sf, M, kH, bf_items, 4, stream);
    forward_from_qakva(w, pool, layer, sc, x, sc.qa_f, sc.kva_f, pos, row_slot, M, y_partial, stream, max_ctx_hint, y_partial_bf16, true);
    return;
  }
  kda::LinearBatchItem a_items[2] = {
      {w.q_a, sc.qa_f, kQLora},
      {w.kv_a, sc.kva_f, kKvLora},
  };
  kda::linear_batch(x, M, kH, a_items, 2, stream);
  forward_from_qakva(w, pool, layer, sc, x, sc.qa_f, sc.kva_f, pos, row_slot, M, y_partial, stream, max_ctx_hint, y_partial_bf16, false);
}

}  // namespace dsa
