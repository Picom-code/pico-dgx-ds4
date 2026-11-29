#include "attn/attn.h"
#include "common/check.h"
#include <cublas_v2.h>
#include <cmath>
#include <algorithm>
#include <cfloat>
#include <cstdio>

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

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float d[4], const uint32_t a[4], const uint32_t b[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__global__ void __launch_bounds__(256) k_f32_to_bf16(const float* __restrict__ in, size_t n, __nv_bfloat16* __restrict__ out) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = __float2bfloat16_rn(in[i]);
}

// 1. RMSNorm of qa_f [M, 1536] -> qa_norm BF16, and kva_f [M, 512] -> kva_norm BF16 + write into paged KV cache
__global__ void __launch_bounds__(256) k_norm_qa_kva_store(
    const float* __restrict__ qa_f, const float* __restrict__ kva_f,
    const __nv_bfloat16* __restrict__ qa_w, const __nv_bfloat16* __restrict__ kva_w,
    const int* __restrict__ pos, const int* __restrict__ row_slot,
    const int* __restrict__ page_table, int max_pages_per_slot, int M,
    __nv_bfloat16* __restrict__ qa_norm, __nv_bfloat16* __restrict__ kva_norm,
    __nv_bfloat16* __restrict__ kv_pages) {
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

  const float* kvin = kva_f + (size_t)m * kKvLora;
  float kv0 = kvin[tid], kv1 = kvin[tid + 256];
  float ksq = warp_sum(kv0 * kv0 + kv1 * kv1);
  if ((tid & 31) == 0) s_sq[tid >> 5] = ksq;
  __syncthreads();
  if (tid < 32) {
    float v = tid < 8 ? s_sq[tid] : 0.f;
    v = warp_sum(v);
    if (tid == 0) s_sq[0] = rsqrtf(v * (1.0f / kKvLora) + kRmsEps);
  }
  __syncthreads();
  const float kvinv = s_sq[0];
  const __nv_bfloat16 b0 = __float2bfloat16_rn(kv0 * kvinv * __bfloat162float(kva_w[tid]));
  const __nv_bfloat16 b1 = __float2bfloat16_rn(kv1 * kvinv * __bfloat162float(kva_w[tid + 256]));
  kva_norm[(size_t)m * kKvLora + tid] = b0;
  kva_norm[(size_t)m * kKvLora + tid + 256] = b1;

  const int p = pos[m];
  const int sl = row_slot ? row_slot[m] : 0;
  const int pg = page_table[(size_t)sl * max_pages_per_slot + (p / kPage)];
  __nv_bfloat16* dst = kv_pages + ((size_t)pg * kPage + (p % kPage)) * kKvLora;
  dst[tid] = b0;
  dst[tid + 256] = b1;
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

// Gather pooled indexer keys for a single-slot prefill chunk into contiguous BF16 [tp, 128]
__global__ void __launch_bounds__(128) k_gather_idx_k_bf16(
    const float* __restrict__ idx_pages, const int* __restrict__ page_table,
    int max_pages_per_slot, const int* __restrict__ row_slot, int pool_base, int tp,
    __nv_bfloat16* __restrict__ out) {
  const int lp = blockIdx.x, t = threadIdx.x;
  const int sl = row_slot ? row_slot[0] : 0;
  const int gpool = pool_base + lp;
  const int pg = page_table[(size_t)sl * max_pages_per_slot + (gpool / kPagePools)];
  const float* pk = idx_pages + ((size_t)pg * kPagePools + (gpool % kPagePools)) * kIdxDim;
  out[(size_t)lp * kIdxDim + t] = __float2bfloat16_rn(pk[t]);
}

// Reduce [mb, 32, sub_tp] dot products -> pool_scores[r0..r0+mb, sub_off..sub_off+sub_tp]
__global__ void __launch_bounds__(256) k_idx_reduce_relu(
    const float* __restrict__ dot, const float* __restrict__ iw_f,
    const int* __restrict__ pos, int r0, int mb, int pool_base, int sub_off, int sub_tp,
    float* __restrict__ pool_scores) {
  const int lp_sub = blockIdx.x * blockDim.x + threadIdx.x;
  const int lr = blockIdx.y;
  if (lp_sub >= sub_tp || lr >= mb) return;
  const int r = r0 + lr;
  const int p = pos[r];
  if (p < kTopK) return;
  const int gpool = pool_base + sub_off + lp_sub;
  if (gpool >= (p + 1) / kKPool) return;
  const float* iw = iw_f + (size_t)r * kIdxHeads;
  const float* d_base = dot + (size_t)lr * kIdxHeads * sub_tp + lp_sub;
  float total = 0.f;
#pragma unroll 8
  for (int h = 0; h < kIdxHeads; ++h) {
    float v = d_base[(size_t)h * sub_tp];
    if (v > 0.f) total = fmaf(iw[h], v, total);
  }
  pool_scores[(size_t)r * kPoolTile + sub_off + lp_sub] = total * kIdxScale;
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

// 5. All-16-Heads-Together BF16 Tensor-Core FlashMLA (m16n8k16) for BOTH decode (Split-K) and prefill (dense & sparse)!
//    1 CTA handles ALL 16 heads of 1 query row `r` (and 1 split `sp`), loading each KV latent row [512] ONCE for all 16 heads!
template <bool SPLIT>
__global__ void __launch_bounds__(128) k_nope_mla_mma(
    const __nv_bfloat16* __restrict__ q_abs,
    const __nv_bfloat16* __restrict__ kv_pages,
    const int* __restrict__ pos, const int* __restrict__ row_slot,
    const int* __restrict__ page_table, int max_pages_per_slot,
    const int* __restrict__ topk_pos, int n_splits, int M,
    __nv_bfloat16* __restrict__ ctx_lat,
    float* __restrict__ split_acc, float* __restrict__ split_ml) {
  const int sp = SPLIT ? blockIdx.x : 0;
  const int r  = SPLIT ? blockIdx.y : blockIdx.x;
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

  // Shared memory (~36 KB total):
  //   s_q[16][512] BF16 (16 KB)  - all 16 heads of Q_abs * kAttnScale
  //   s_k[16][520] BF16 (16.6 KB)- 16-key tile (padded +8 bf16 = +16B stride to kill bank conflicts!)
  //   s_s[4][16][16] F32 (4 KB)  - warp partial scores
  //   s_p[16][16] BF16 (0.5 KB)  - softmax weights
  //   s_m[16], s_l[16], s_alpha[16] F32
  __shared__ __nv_bfloat16 s_q[16][kKvLora];
  __shared__ __nv_bfloat16 s_k[16][kKvLora + 8];
  __shared__ float s_s[4][16][16];
  __shared__ __nv_bfloat16 s_p[16][16];
  __shared__ float s_m[16], s_l[16], s_alpha[16];
  __shared__ int s_valid[16];

  // Cooperative load of all 16 heads of Q_abs [16, 512] verbatim into s_q (8192 bf16 = 64 bf16/thread)
  const __nv_bfloat16* qr = q_abs + (size_t)r * kHeads * kKvLora;
  for (int idx = tid; idx < 16 * (kKvLora / 8); idx += 128) {
    const int h = idx >> 6, u = idx & 63;
    reinterpret_cast<uint4*>(s_q[h])[u] = reinterpret_cast<const uint4*>(qr + h * kKvLora)[u];
  }
  if (tid < 16) { s_m[tid] = -INFINITY; s_l[tid] = 0.f; }
  __syncthreads();

  // Each of the 4 warps owns 16 N=8 output tiles = 128 columns of O [16, 512]!
  //   warp w owns columns [w*128 .. w*128+127] (16 tiles of 8 cols each)
  float o_acc[16][4];
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) o_acc[nt][0] = o_acc[nt][1] = o_acc[nt][2] = o_acc[nt][3] = 0.f;

  for (int kb = j0; kb < j1; kb += 16) {
    // 1. Cooperative load of up to 16 KV rows into s_k[0..15][0..511] (16 * 64 uint4 = 1024 uint4 -> 8/thread)
    if (tid < 16) {
      const int j = kb + tid;
      int kp = -1;
      if (j < j1) kp = dense ? j : tpos[j];
      s_valid[tid] = kp;
    }
    __syncthreads();
    for (int idx = tid; idx < 16 * (kKvLora / 8); idx += 128) {
      const int kk = idx >> 6, u = idx & 63;
      const int kp = s_valid[kk];
      uint4 v = make_uint4(0, 0, 0, 0);
      if (kp >= 0) {
        const int pg = pt[kp / kPage];
        const uint4* kv4 = reinterpret_cast<const uint4*>(
            kv_pages + ((size_t)pg * kPage + (kp % kPage)) * kKvLora);
        v = kv4[u];
      }
      reinterpret_cast<uint4*>(s_k[kk])[u] = v;
    }
    __syncthreads();

    // 2. Q [16, 512] @ K [16, 512]^T -> S [16, 16] split across 4 warps along k (128 dims/warp = 8 MMA steps)
    float s0[4] = {0.f, 0.f, 0.f, 0.f};  // keys 0..7
    float s1[4] = {0.f, 0.f, 0.f, 0.f};  // keys 8..15
    const int k_start = warp * 128;
#pragma unroll
    for (int ks = 0; ks < 128; ks += 16) {
      const int k0 = k_start + ks;
      uint32_t a[4];
      a[0] = *reinterpret_cast<const uint32_t*>(&s_q[g    ][k0 + 2 * t]);
      a[1] = *reinterpret_cast<const uint32_t*>(&s_q[g + 8][k0 + 2 * t]);
      a[2] = *reinterpret_cast<const uint32_t*>(&s_q[g    ][k0 + 2 * t + 8]);
      a[3] = *reinterpret_cast<const uint32_t*>(&s_q[g + 8][k0 + 2 * t + 8]);
      uint32_t b0[2], b1[2];
      b0[0] = *reinterpret_cast<const uint32_t*>(&s_k[g    ][k0 + 2 * t]);
      b0[1] = *reinterpret_cast<const uint32_t*>(&s_k[g    ][k0 + 2 * t + 8]);
      b1[0] = *reinterpret_cast<const uint32_t*>(&s_k[g + 8][k0 + 2 * t]);
      b1[1] = *reinterpret_cast<const uint32_t*>(&s_k[g + 8][k0 + 2 * t + 8]);
      mma_m16n8k16_bf16(s0, a, b0);
      mma_m16n8k16_bf16(s1, a, b1);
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

    // 3. Online softmax over the 16 keys (16 threads in warp 0: 1 thread per head!)
    if (tid < 16) {
      const int h = tid;
      float sc[16];
      float mx = s_m[h];
#pragma unroll
      for (int kk = 0; kk < 16; ++kk) {
        if (s_valid[kk] >= 0) {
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
        const float w = (s_valid[kk] >= 0) ? expf(sc[kk] - mx) : 0.f;
        l_add += w;
        s_p[h][kk] = __float2bfloat16_rn(w);
      }
      s_alpha[h] = alpha;
      s_l[h] = s_l[h] * alpha + l_add;
      s_m[h] = mx;
    }
    __syncthreads();

    // 4. O [16, 512] = alpha * O + P [16, 16] @ K [16, 512] (each warp updates 16 N=8 tiles = 128 cols!)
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
      __nv_bfloat162 b0p = __halves2bfloat162(s_k[2 * t    ][col], s_k[2 * t + 1][col]);
      __nv_bfloat162 b1p = __halves2bfloat162(s_k[2 * t + 8][col], s_k[2 * t + 9][col]);
      uint32_t bv[2] = {*reinterpret_cast<const uint32_t*>(&b0p), *reinterpret_cast<const uint32_t*>(&b1p)};
      mma_m16n8k16_bf16(o_acc[nt], ap, bv);
    }
    __syncthreads();
  }

  // 5. Epilogue: write ctx_lat [M, 16, 512] or split buffers!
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
  CUDA_CHECK(cudaMalloc(&p.kv_pages,  (size_t)n_layers * p.kv_layer_stride() * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMalloc(&p.idx_pages, (size_t)n_layers * p.idx_layer_stride() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&p.raw_ring,  (size_t)n_layers * p.raw_layer_stride() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&p.page_table, (size_t)slots * max_pages_per_slot * sizeof(int)));
  CUDA_CHECK(cudaMemset(p.raw_ring, 0, (size_t)n_layers * p.raw_layer_stride() * sizeof(float)));
}
void free_pool(KvPool& p) {
  if (p.kv_pages) cudaFree(p.kv_pages);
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
                        float* y_partial, cudaStream_t stream, int max_ctx_hint) {
  __nv_bfloat16* kv_l = pool.kv_pages + (size_t)layer * pool.kv_layer_stride();
  float* idx_l = pool.idx_pages + (size_t)layer * pool.idx_layer_stride();
  float* raw_l = pool.raw_ring + (size_t)layer * pool.raw_layer_stride();

  k_norm_qa_kva_store<<<M, 256, 0, stream>>>(
      qa_full, kva_full, w.q_a_norm, w.kv_a_norm, pos, row_slot,
      pool.page_table, pool.max_pages_per_slot, M, sc.qa_norm, sc.kva_norm, kv_l);

  kda::LinearBatchItem qa_items[2] = {
      {w.q_b, sc.qb_f, kHeads * kNope},
      {w.idx_wq_b, sc.iq_f, kIdxHeads * kIdxDim},
  };
  kda::linear_batch(sc.qa_norm, M, kQLora, qa_items, 2, stream);

  kda::LinearBatchItem x_idx_items[3] = {
      {w.idx_wk, sc.ik_f, kIdxDim},
      {w.idx_gate, sc.ig_f, kIdxDim},
      {w.idx_wproj, sc.iw_f, kIdxHeads},
  };
  kda::linear_batch(x, M, kH, x_idx_items, 3, stream);

  // Absorb q_b [M, 16, 256] @ W_UK [16, 256, 512] -> q_abs [M, 16, 512] BF16
  if (M >= 32) {
    const size_t nq = (size_t)M * kHeads * kNope;
    k_f32_to_bf16<<<(nq + 255) / 256, 256, 0, stream>>>(sc.qb_f, nq, sc.qb_bf16);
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
    const bool use_tc_idx = (M >= 64);  // Prefill single-slot tensor-core indexer scoring
    if (use_tc_idx) {
      const size_t niq = (size_t)M * kIdxHeads * kIdxDim;
      k_f32_to_bf16<<<(niq + 255) / 256, 256, 0, stream>>>(sc.iq_f, niq, sc.iq_bf16);
    }
    const int ntiles = std::max(1, (max_pools + kPoolTile - 1) / kPoolTile);
    for (int ti = 0; ti < ntiles; ++ti) {
      const int pbase = ti * kPoolTile;
      const int tp = std::min(kPoolTile, max_pools - pbase);
      if (use_tc_idx) {
        k_gather_idx_k_bf16<<<tp, 128, 0, stream>>>(
            idx_l, pool.page_table, pool.max_pages_per_slot, row_slot, pbase, tp, sc.idx_k_bf16);
        cublasHandle_t h = get_cublas(stream);
        const float alpha = 1.f, beta = 0.f;
        for (int r0 = 0; r0 < M; r0 += 64) {
          const int mb = std::min(64, M - r0);
          for (int sub = 0; sub < tp; sub += 4096) {
            const int stp = std::min(4096, tp - sub);
            // dot [mb*32, stp] row-major = iq_bf16 [mb*32, 128] @ idx_k_bf16 [stp, 128]^T
            // col-major: dot^T [stp, mb*32] = idx_k_bf16^T [stp, 128] @ iq_bf16^T [128, mb*32]
            cublasGemmEx(
                h, CUBLAS_OP_T, CUBLAS_OP_N,
                stp, mb * kIdxHeads, kIdxDim,
                &alpha,
                sc.idx_k_bf16 + (size_t)sub * kIdxDim, CUDA_R_16BF, kIdxDim,
                sc.iq_bf16 + (size_t)r0 * kIdxHeads * kIdxDim, CUDA_R_16BF, kIdxDim,
                &beta,
                sc.idx_dot, CUDA_R_32F, stp,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            k_idx_reduce_relu<<<dim3((stp + 255) / 256, mb), 256, 0, stream>>>(
                sc.idx_dot, sc.iw_f, pos, r0, mb, pbase, sub, stp, sc.pool_scores);
          }
        }
      } else {
        k_idx_score_tile<<<dim3((tp + 7) / 8, M), 256, 0, stream>>>(
            sc.iq_f, sc.iw_f, idx_l, pos, row_slot, pool.page_table, pool.max_pages_per_slot,
            pbase, tp, M, sc.pool_scores);
      }
      k_idx_select_merge<<<M, 256, 0, stream>>>(
          sc.pool_scores, pos, pbase, tp, ti == 0, ti == ntiles - 1, M,
          sc.topk_pools, sc.topk_scores, sc.topk_pos);
    }
  }

  // All-16-heads Tensor-Core FlashMLA (Split-K=4 identically for all M<=16 for lossless batch=solo identity!)
  int n_splits = 1;
  if (M <= 16 && (max_ctx_hint == 0 || max_ctx_hint >= 128)) {
    n_splits = 4;
  }
  if (n_splits > 1) {
    k_nope_mla_mma<true><<<dim3(n_splits, M), 128, 0, stream>>>(
        sc.q_abs, kv_l, pos, row_slot, pool.page_table, pool.max_pages_per_slot,
        sc.topk_pos, n_splits, M, sc.ctx_lat, sc.split_acc, sc.split_ml);
    k_nope_mla_reduce<<<dim3(kHeads, M), 256, 0, stream>>>(
        sc.split_acc, sc.split_ml, n_splits, sc.ctx_lat);
  } else {
    k_nope_mla_mma<false><<<M, 128, 0, stream>>>(
        sc.q_abs, kv_l, pos, row_slot, pool.page_table, pool.max_pages_per_slot,
        sc.topk_pos, 1, M, sc.ctx_lat, nullptr, nullptr);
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

  kda::linear_mat(w.o_proj, sc.attn_v, M, y_partial, kH, stream);
}

void forward(const LayerW& w, KvPool& pool, int layer, Scratch& sc,
             const __nv_bfloat16* x, const int* pos, const int* row_slot, int M,
             float* y_partial, cudaStream_t stream, int max_ctx_hint) {
  kda::LinearBatchItem a_items[2] = {
      {w.q_a, sc.qa_f, kQLora},
      {w.kv_a, sc.kva_f, kKvLora},
  };
  kda::linear_batch(x, M, kH, a_items, 2, stream);
  forward_from_qakva(w, pool, layer, sc, x, sc.qa_f, sc.kva_f, pos, row_slot, M, y_partial, stream, max_ctx_hint);
}

}  // namespace dsa
