#include "attn/attn.h"
#include "common/check.h"
#include <cmath>
#include <algorithm>
#include <cfloat>

namespace dsa {
namespace {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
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

// 2. Absorb q_b [M, 16, 256] @ W_UK [16, 256, 512] -> q_abs [M, 16, 512] BF16
__global__ void __launch_bounds__(256) k_absorb_q(
    const float* __restrict__ qb_f, const __nv_bfloat16* __restrict__ w_uk, int M,
    __nv_bfloat16* __restrict__ q_abs) {
  const int h = blockIdx.x, m = blockIdx.y, tid = threadIdx.x;
  __shared__ float sq[kNope];
  sq[tid] = qb_f[((size_t)m * kHeads + h) * kNope + tid];
  __syncthreads();
  const __nv_bfloat16* wh = w_uk + (size_t)h * kNope * kKvLora;
  float a0 = 0.f, a1 = 0.f;
  const int c0 = tid, c1 = tid + 256;
#pragma unroll 4
  for (int d = 0; d < kNope; ++d) {
    const float qd = sq[d];
    a0 = fmaf(qd, __bfloat162float(wh[(size_t)d * kKvLora + c0]), a0);
    a1 = fmaf(qd, __bfloat162float(wh[(size_t)d * kKvLora + c1]), a1);
  }
  __nv_bfloat16* dst = q_abs + ((size_t)m * kHeads + h) * kKvLora;
  dst[c0] = __float2bfloat16_rn(a0);
  dst[c1] = __float2bfloat16_rn(a1);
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

// 4. Tiled kpool=4 indexer scoring & exact top-512 pool selection + incomplete tail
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

  float kv[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) kv[i] = pk[lane + 32 * i];

  const float* iq = iq_f + (size_t)r * kIdxHeads * kIdxDim;
  const float* iw = iw_f + (size_t)r * kIdxHeads;
  float total = 0.f;
  for (int h = 0; h < kIdxHeads; ++h) {
    const float* qh = iq + (size_t)h * kIdxDim;
    float dot = kv[0] * qh[lane] + kv[1] * qh[lane + 32] + kv[2] * qh[lane + 64] + kv[3] * qh[lane + 96];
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

// 5. Absorbed NoPE MLA Attention (online softmax over up to 2052 keys)
__global__ void __launch_bounds__(128) k_nope_mla_attn(
    const __nv_bfloat16* __restrict__ q_abs,
    const __nv_bfloat16* __restrict__ kv_pages,
    const int* __restrict__ pos, const int* __restrict__ row_slot,
    const int* __restrict__ page_table, int max_pages_per_slot,
    const int* __restrict__ topk_pos, int M,
    __nv_bfloat16* __restrict__ ctx_lat) {
  const int h = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
  const int p = pos[r];
  const int sl = row_slot ? row_slot[r] : 0;
  const bool dense = (p < kTopK);
  const int nkeys = dense ? (p + 1) : (kTopK + ((p + 1) % kKPool));
  const int* tpos = topk_pos + (size_t)r * (kTopK + kKPool);
  const int* pt = page_table + (size_t)sl * max_pages_per_slot;

  const __nv_bfloat16* qr = q_abs + ((size_t)r * kHeads + h) * kKvLora;
  float qv[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) qv[i] = __bfloat162float(qr[tid + 128 * i]) * kAttnScale;

  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  float m_run = -INFINITY, l_run = 0.f;
  __shared__ float s_dot[4];

  for (int j = 0; j < nkeys; ++j) {
    const int kp = dense ? j : tpos[j];
    if (kp < 0) continue;
    const int pg = pt[kp / kPage];
    const __nv_bfloat16* kv = kv_pages + ((size_t)pg * kPage + (kp % kPage)) * kKvLora;
    float k0 = __bfloat162float(kv[tid]);
    float k1 = __bfloat162float(kv[tid + 128]);
    float k2 = __bfloat162float(kv[tid + 256]);
    float k3 = __bfloat162float(kv[tid + 384]);
    float dot = qv[0] * k0 + qv[1] * k1 + qv[2] * k2 + qv[3] * k3;
    dot = warp_sum(dot);
    if ((tid & 31) == 0) s_dot[tid >> 5] = dot;
    __syncthreads();
    const float sc = s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3];
    const float m_new = fmaxf(m_run, sc);
    const float alpha = (m_run == -INFINITY) ? 0.f : expf(m_run - m_new);
    const float w = expf(sc - m_new);
    l_run = l_run * alpha + w;
    acc[0] = acc[0] * alpha + w * k0;
    acc[1] = acc[1] * alpha + w * k1;
    acc[2] = acc[2] * alpha + w * k2;
    acc[3] = acc[3] * alpha + w * k3;
    m_run = m_new;
    __syncthreads();
  }
  const float inv_l = (l_run > 0.f) ? (1.0f / l_run) : 0.f;
  __nv_bfloat16* dst = ctx_lat + ((size_t)r * kHeads + h) * kKvLora;
  dst[tid]       = __float2bfloat16_rn(acc[0] * inv_l);
  dst[tid + 128] = __float2bfloat16_rn(acc[1] * inv_l);
  dst[tid + 256] = __float2bfloat16_rn(acc[2] * inv_l);
  dst[tid + 384] = __float2bfloat16_rn(acc[3] * inv_l);
}

// 6. Project ctx_lat [M, 16, 512] @ W_UV [16, 256, 512]^T -> attn_v [M, 16, 256] BF16
__global__ void __launch_bounds__(256) k_proj_uv(
    const __nv_bfloat16* __restrict__ ctx_lat, const __nv_bfloat16* __restrict__ w_uv, int M,
    __nv_bfloat16* __restrict__ attn_v) {
  const int h = blockIdx.x, m = blockIdx.y, d = threadIdx.x;
  __shared__ float sctx[kKvLora];
  const __nv_bfloat16* cr = ctx_lat + ((size_t)m * kHeads + h) * kKvLora;
  sctx[d] = __bfloat162float(cr[d]);
  sctx[d + 256] = __bfloat162float(cr[d + 256]);
  __syncthreads();
  const __nv_bfloat16* wr = w_uv + ((size_t)h * kVDim + d) * kKvLora;
  float sum = 0.f;
#pragma unroll 4
  for (int l = 0; l < kKvLora; ++l) sum = fmaf(sctx[l], __bfloat162float(wr[l]), sum);
  attn_v[((size_t)m * kHeads + h) * kVDim + d] = __float2bfloat16_rn(sum);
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
  mb(s.q_abs, (size_t)max_rows * kHeads * kKvLora);
  mf(s.iq_f, (size_t)max_rows * kIdxHeads * kIdxDim);
  mf(s.ik_f, (size_t)max_rows * kIdxDim);
  mf(s.ig_f, (size_t)max_rows * kIdxDim);
  mf(s.iw_f, (size_t)max_rows * kIdxHeads);
  mf(s.pool_scores, (size_t)max_rows * kPoolTile);
  CUDA_CHECK(cudaMalloc(&s.topk_pools, (size_t)max_rows * kTopPools * sizeof(int)));
  mf(s.topk_scores, (size_t)max_rows * kTopPools);
  CUDA_CHECK(cudaMalloc(&s.topk_pos, (size_t)max_rows * (kTopK + kKPool) * sizeof(int)));
  mb(s.ctx_lat, (size_t)max_rows * kHeads * kKvLora);
  mb(s.attn_v, (size_t)max_rows * kHeads * kVDim);
}
void free_scratch(Scratch& s) {
  float* fs[] = {s.qa_f, s.kva_f, s.qb_f, s.iq_f, s.ik_f, s.ig_f, s.iw_f, s.pool_scores, s.topk_scores};
  for (float* p : fs) if (p) cudaFree(p);
  __nv_bfloat16* bs[] = {s.qa_norm, s.kva_norm, s.q_abs, s.ctx_lat, s.attn_v};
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

  k_absorb_q<<<dim3(kHeads, M), 256, 0, stream>>>(sc.qb_f, w.w_uk, M, sc.q_abs);

  k_kpool_compress<<<M, 128, 0, stream>>>(
      sc.ik_f, sc.ig_f, w.idx_knorm_w, w.idx_knorm_b, w.idx_ape, raw_l,
      pos, row_slot, pool.page_table, pool.max_pages_per_slot, M, idx_l);
  const int nring = std::min(M, kRawRing);
  k_kpool_ring_write<<<nring, 256, 0, stream>>>(sc.ik_f, sc.ig_f, pos, row_slot, M, M - nring, raw_l);

  const int max_pools = (max_ctx_hint > 0)
      ? std::min(pool.max_pages_per_slot * kPagePools, (max_ctx_hint + kKPool - 1) / kKPool)
      : (pool.max_pages_per_slot * kPagePools);
  if (max_ctx_hint == 0 || max_ctx_hint > kTopK) {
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

  k_nope_mla_attn<<<dim3(kHeads, M), 128, 0, stream>>>(
      sc.q_abs, kv_l, pos, row_slot, pool.page_table, pool.max_pages_per_slot, sc.topk_pos, M, sc.ctx_lat);

  k_proj_uv<<<dim3(kHeads, M), 256, 0, stream>>>(sc.ctx_lat, w.w_uv, M, sc.attn_v);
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
