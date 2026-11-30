#include "dflash2/dflash2.h"
#include "comm/collectives.h"
#include "common/check.h"
#include <algorithm>
#include <cmath>
#include <cstdio>

namespace dflash2 {
namespace {

kda::Mat bind_bf16(const glw::RankWeights& rw, const std::string& name) {
  const auto& e = rw.entry(name);
  kda::Mat m;
  m.w = rw.ptr_as<uint8_t>(name);
  m.N = (int)e.rows;
  m.K = (int)e.cols;
  m.scale2 = e.scale2;
  if (e.fmt == glw::kFP8_B128) {
    m.s = rw.ptr_as<float>(name + ".s");
    m.fmt = kda::kDenseFP8;
  } else if (e.fmt == glw::kNVFP4_B16) {
    m.s = nullptr;
    m.fmt = kda::kDenseNVFP4;
  } else if (e.fmt == glw::kFP8_ROW) {
    m.s = rw.ptr_as<float>(name + ".s");
    m.fmt = kda::kDenseFP8Row;
  } else {
    m.s = nullptr;
    m.fmt = kda::kDenseBF16;
  }
  return m;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// Slice [n, 20480] taps -> [n, 5120] for rank `rank`
__global__ void __launch_bounds__(256) k_slice_taps(
    const __nv_bfloat16* __restrict__ taps, int n, int col0, __nv_bfloat16* __restrict__ out) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int r = blockIdx.y;
  if (r < n && c < kFcInPart) out[(size_t)r * kFcInPart + c] = taps[(size_t)r * kFcIn + col0 + c];
}

// RMSNorm F32 -> BF16 ([n, 4096])
__global__ void __launch_bounds__(256) k_rms_f32_to_bf16(
    const float* __restrict__ in, const __nv_bfloat16* __restrict__ w, int n, __nv_bfloat16* __restrict__ out) {
  const int r = blockIdx.x, tid = threadIdx.x;
  const float* x = in + (size_t)r * kH;
  float v[16], sq = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    v[i] = x[tid + i * 256];
    sq = fmaf(v[i], v[i], sq);
  }
  __shared__ float s_sq[8];
  sq = warp_sum(sq);
  if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
  __syncthreads();
  if (tid < 32) {
    float s = tid < 8 ? s_sq[tid] : 0.f;
    s = warp_sum(s);
    if (tid == 0) s_sq[0] = rsqrtf(s * (1.0f / kH) + kRmsEps);
  }
  __syncthreads();
  const float inv = s_sq[0];
  __nv_bfloat16* o = out + (size_t)r * kH;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int c = tid + i * 256;
    o[c] = __float2bfloat16_rn(v[i] * inv * __bfloat162float(w[c]));
  }
}

// Per-head RMSNorm + NeoX RoPE (theta=10000) + store into SWA-2048 ring buffer!
// Grid: (kKvHeads, n_ctx), 128 threads (1 head_dim per thread)
__global__ void __launch_bounds__(128) k_ctx_kv_norm_rope_store(
    const float* __restrict__ k_f, const float* __restrict__ v_f,
    const __nv_bfloat16* __restrict__ k_norm_w,
    int pos0, int n_ctx,
    __nv_bfloat16* __restrict__ ring_k, __nv_bfloat16* __restrict__ ring_v) {
  const int h = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
  const float* kr = k_f + ((size_t)r * kKvHeads + h) * kHeadDim;
  const float* vr = v_f + ((size_t)r * kKvHeads + h) * kHeadDim;
  float kv = kr[d];
  float sq = warp_sum(kv * kv);
  __shared__ float s_sq[4], s_k[kHeadDim];
  if ((d & 31) == 0) s_sq[d >> 5] = sq;
  __syncthreads();
  if (d < 32) {
    float s = d < 4 ? s_sq[d] : 0.f;
    s = warp_sum(s);
    if (d == 0) s_sq[0] = rsqrtf(s * (1.0f / kHeadDim) + kRmsEps);
  }
  __syncthreads();
  s_k[d] = kv * s_sq[0] * __bfloat162float(k_norm_w[d]);
  __syncthreads();

  const int pos = pos0 + r;
  const int half = kHeadDim / 2;  // 64
  const int pair = (d < half) ? d : (d - half);
  const float freq = 1.0f / powf(kRopeTheta, (2.0f * pair) / (float)kHeadDim);
  const float ang = (float)pos * freq;
  float co, si;
  __sincosf(ang, &si, &co);
  const float k_rot = (d < half)
      ? (s_k[pair] * co - s_k[pair + half] * si)
      : (s_k[pair + half] * co + s_k[pair] * si);

  const int ring_pos = pos % kWindow;
  const size_t dst = ((size_t)ring_pos * kKvHeads + h) * kHeadDim + d;
  ring_k[dst] = __float2bfloat16_rn(k_rot);
  ring_v[dst] = __float2bfloat16_rn(vr[d]);
}

// Build B=8 query token IDs & positions + embed into d_res_ [8, 4096] FP32
__global__ void __launch_bounds__(256) k_init_query(
    const int32_t* __restrict__ d_anchor_tok, const int* __restrict__ d_pos_anchor,
    const __nv_bfloat16* __restrict__ embed,
    int32_t* __restrict__ q_ids, int* __restrict__ q_pos, float* __restrict__ res) {
  const int r = blockIdx.y;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int32_t tok = (r == 0) ? d_anchor_tok[0] : kMaskTok;
  if (c == 0) {
    q_ids[r] = tok;
    q_pos[r] = d_pos_anchor[0] + r;
  }
  if (c < kH) res[(size_t)r * kH + c] = __bfloat162float(embed[(size_t)tok * kH + c]);
}

// Fused residual add + RMSNorm: if add_h != nullptr, res += add_h (BF16); then out = RMSNorm(res, w)
__global__ void __launch_bounds__(256) k_add_rms_norm(
    float* __restrict__ res, const __nv_bfloat16* __restrict__ add_h,
    const __nv_bfloat16* __restrict__ w, int M, __nv_bfloat16* __restrict__ out) {
  const int r = blockIdx.x, tid = threadIdx.x;
  float* rr = res + (size_t)r * kH;
  float v[16], sq = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int c = tid + i * 256;
    float x = rr[c];
    if (add_h) {
      x += __bfloat162float(add_h[(size_t)r * kH + c]);
      rr[c] = x;
    }
    v[i] = x;
    sq = fmaf(x, x, sq);
  }
  __shared__ float s_sq[8];
  sq = warp_sum(sq);
  if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
  __syncthreads();
  if (tid < 32) {
    float s = tid < 8 ? s_sq[tid] : 0.f;
    s = warp_sum(s);
    if (tid == 0) s_sq[0] = rsqrtf(s * (1.0f / kH) + kRmsEps);
  }
  __syncthreads();
  const float inv = s_sq[0];
  __nv_bfloat16* o = out + (size_t)r * kH;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int c = tid + i * 256;
    o[c] = __float2bfloat16_rn(v[i] * inv * __bfloat162float(w[c]));
  }
}

// DFlash2 dynamic grouped convolution (block_size=8, taps=2, group_size=16)
// Input x can be BF16 (side=0) or F32 (side=1, directly from ring AR!).
template <typename InT>
__global__ void __launch_bounds__(256) k_grouped_conv(
    const InT* __restrict__ x, const float* __restrict__ delta_all,
    const __nv_bfloat16* __restrict__ base_all, int side, __nv_bfloat16* __restrict__ out) {
  const int r = blockIdx.y;  // 0..7
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= kH) return;
  const int g = c / kConvGroupSize;
  const __nv_bfloat16* base = base_all + (size_t)side * kConvTaps * kH;
  // delta_all layout: [8, 2(side), 2(tap), 256(group)]
  const float* d_side = delta_all + ((size_t)r * 2 + side) * (kConvTaps * kConvGroups);

  auto to_f = [](InT v) -> float {
    if constexpr (std::is_same_v<InT, __nv_bfloat16>) return __bfloat162float(v);
    else return v;
  };
  float c0 = __bfloat162float(base[0 * kH + c]) + d_side[0 * kConvGroups + g];
  float acc = c0 * to_f(x[(size_t)r * kH + c]);
  if (r >= 1) {
    float c1 = __bfloat162float(base[1 * kH + c]) + d_side[1 * kConvGroups + g];
    acc = fmaf(c1, to_f(x[(size_t)(r - 1) * kH + c]), acc);
  }
  out[(size_t)r * kH + c] = __float2bfloat16_rn(acc);
}

// Per-head RMSNorm + NeoX RoPE for query Q [8, 8, 128] and K [8, 2, 128] (and F32->BF16 for V [8, 2, 128])
__global__ void __launch_bounds__(128) k_qkv_norm_rope(
    const float* __restrict__ q_f, const float* __restrict__ k_f, const float* __restrict__ v_f,
    const __nv_bfloat16* __restrict__ q_norm_w, const __nv_bfloat16* __restrict__ k_norm_w,
    const int* __restrict__ q_pos,
    __nv_bfloat16* __restrict__ q_b, __nv_bfloat16* __restrict__ k_b, __nv_bfloat16* __restrict__ v_b) {
  const int h_idx = blockIdx.x;  // 0..7 = Q heads, 8..9 = K heads, 10..11 = V heads
  const int r = blockIdx.y;
  const int d = threadIdx.x;

  if (h_idx >= kQHeads + kKvHeads) {
    const int vh = h_idx - (kQHeads + kKvHeads);
    const size_t off = ((size_t)r * kKvHeads + vh) * kHeadDim + d;
    v_b[off] = __float2bfloat16_rn(v_f[off]);
    return;
  }

  const bool is_q = (h_idx < kQHeads);
  const int h = is_q ? h_idx : (h_idx - kQHeads);
  const int n_h = is_q ? kQHeads : kKvHeads;
  const float* src = (is_q ? q_f : k_f) + ((size_t)r * n_h + h) * kHeadDim;
  const __nv_bfloat16* nw = is_q ? q_norm_w : k_norm_w;

  float val = src[d];
  float sq = warp_sum(val * val);
  __shared__ float s_sq[4], s_x[kHeadDim];
  if ((d & 31) == 0) s_sq[d >> 5] = sq;
  __syncthreads();
  if (d < 32) {
    float s = d < 4 ? s_sq[d] : 0.f;
    s = warp_sum(s);
    if (d == 0) s_sq[0] = rsqrtf(s * (1.0f / kHeadDim) + kRmsEps);
  }
  __syncthreads();
  s_x[d] = val * s_sq[0] * __bfloat162float(nw[d]);
  __syncthreads();

  const int pos = q_pos[r];
  const int half = kHeadDim / 2;
  const int pair = (d < half) ? d : (d - half);
  const float freq = 1.0f / powf(kRopeTheta, (2.0f * pair) / (float)kHeadDim);
  const float ang = (float)pos * freq;
  float co, si;
  __sincosf(ang, &si, &co);
  const float rot = (d < half)
      ? (s_x[pair] * co - s_x[pair + half] * si)
      : (s_x[pair + half] * co + s_x[pair] * si);

  __nv_bfloat16* dst = (is_q ? q_b : k_b) + ((size_t)r * n_h + h) * kHeadDim;
  dst[d] = __float2bfloat16_rn(rot);
}

// GQA-4:1 Shared-KV Split-K=4 Non-causal SWA-2048 Attention for B=8 queries (8 Q heads / 2 KV heads, head_dim=128).
// Each CTA handles 1 (kv_head, query_row, split_k) = 4*2*8 = 64 CTAs (saturates GB10!).
// All 4 warps (4 Q heads sharing 1 KV head) load 16 (K, V) rows ONCE into SMEM -> 4x less KV DRAM traffic!
constexpr int kSwaSplits = 4;
constexpr int kSwaTile = 16;

__global__ void __launch_bounds__(128) k_dflash_swa_attn_gqa(
    const __nv_bfloat16* __restrict__ q_b,
    const __nv_bfloat16* __restrict__ qk_b, const __nv_bfloat16* __restrict__ qv_b,
    const __nv_bfloat16* __restrict__ ring_k, const __nv_bfloat16* __restrict__ ring_v,
    const int* __restrict__ d_pos_anchor,
    float* __restrict__ split_acc, float* __restrict__ split_ml) {
  const int sp = blockIdx.x;   // 0..3
  const int kvh = blockIdx.y;  // 0..1
  const int r = blockIdx.z;    // 0..7
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int qh = kvh * 4 + warp;

  const int pos_anchor = d_pos_anchor[0];
  const int qpos = pos_anchor + r;
  const int ctx_start = max(0, qpos - kWindow + 1);
  const int n_ctx = max(0, pos_anchor - ctx_start);
  const int total_keys = n_ctx + kBlockSize;

  const int chunk = (total_keys + kSwaSplits - 1) / kSwaSplits;
  const int i0 = sp * chunk;
  const int i1 = min(total_keys, i0 + chunk);

  // Each lane holds 4 elements of its warp's Q head: [lane*4 .. lane*4+3]
  const __nv_bfloat16* qr = q_b + ((size_t)r * kQHeads + qh) * kHeadDim;
  uint2 qr2 = reinterpret_cast<const uint2*>(qr)[lane];
  const __nv_bfloat162* qp2 = reinterpret_cast<const __nv_bfloat162*>(&qr2);
  float2 q0 = __bfloat1622float2(qp2[0]), q1 = __bfloat1622float2(qp2[1]);
  const float qv0 = q0.x * kAttnScale, qv1 = q0.y * kAttnScale;
  const float qv2 = q1.x * kAttnScale, qv3 = q1.y * kAttnScale;

  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
  float m_run = -INFINITY, l_run = 0.f;

  // SMEM: 16 K rows + 16 V rows = 16 * 128 * 2 * 2 = 8192 bytes!
  __shared__ __nv_bfloat16 s_k[kSwaTile][kHeadDim];
  __shared__ __nv_bfloat16 s_v[kSwaTile][kHeadDim];

  for (int kb = i0; kb < i1; kb += kSwaTile) {
    const int n_tile = min(kSwaTile, i1 - kb);
    // Cooperative load of n_tile K & V rows (128 threads = 4 warps; 32 lanes * 4 bf16 = 128 bf16 = 1 row per warp!)
    for (int t = warp; t < n_tile; t += 4) {
      const int idx = kb + t;
      const __nv_bfloat16 *kp, *vp;
      if (idx < n_ctx) {
        const int rp = (ctx_start + idx) % kWindow;
        const size_t off = ((size_t)rp * kKvHeads + kvh) * kHeadDim;
        kp = ring_k + off;
        vp = ring_v + off;
      } else {
        const int qi = idx - n_ctx;
        const size_t off = ((size_t)qi * kKvHeads + kvh) * kHeadDim;
        kp = qk_b + off;
        vp = qv_b + off;
      }
      reinterpret_cast<uint2*>(s_k[t])[lane] = reinterpret_cast<const uint2*>(kp)[lane];
      reinterpret_cast<uint2*>(s_v[t])[lane] = reinterpret_cast<const uint2*>(vp)[lane];
    }
    __syncthreads();

    // All 4 warps (4 Q heads) attend over the same n_tile K,V rows from SMEM!
    for (int t = 0; t < n_tile; ++t) {
      uint2 kr = reinterpret_cast<const uint2*>(s_k[t])[lane];
      uint2 vr = reinterpret_cast<const uint2*>(s_v[t])[lane];
      const __nv_bfloat162* kp2 = reinterpret_cast<const __nv_bfloat162*>(&kr);
      const __nv_bfloat162* vp2 = reinterpret_cast<const __nv_bfloat162*>(&vr);
      float2 k0 = __bfloat1622float2(kp2[0]), k1 = __bfloat1622float2(kp2[1]);
      float2 v0 = __bfloat1622float2(vp2[0]), v1 = __bfloat1622float2(vp2[1]);
      float dot = fmaf(qv0, k0.x, fmaf(qv1, k0.y, fmaf(qv2, k1.x, qv3 * k1.y)));
      const float sc = warp_sum(dot);
      const float m_new = fmaxf(m_run, sc);
      const float alpha = (m_run == -INFINITY) ? 0.f : expf(m_run - m_new);
      const float w = expf(sc - m_new);
      l_run = l_run * alpha + w;
      a0 = fmaf(w, v0.x, a0 * alpha);
      a1 = fmaf(w, v0.y, a1 * alpha);
      a2 = fmaf(w, v1.x, a2 * alpha);
      a3 = fmaf(w, v1.y, a3 * alpha);
      m_run = m_new;
    }
    __syncthreads();
  }

  const size_t base = ((size_t)r * kQHeads + qh) * kSwaSplits + sp;
  if (lane == 0) {
    split_ml[base * 2 + 0] = m_run;
    split_ml[base * 2 + 1] = l_run;
  }
  float4* dst = reinterpret_cast<float4*>(split_acc + base * kHeadDim);
  dst[lane] = make_float4(a0, a1, a2, a3);
}

__global__ void __launch_bounds__(128) k_dflash_swa_reduce(
    const float* __restrict__ split_acc, const float* __restrict__ split_ml,
    __nv_bfloat16* __restrict__ attn_out) {
  const int qh = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
  const size_t base = ((size_t)r * kQHeads + qh) * kSwaSplits;
  float m_all = -INFINITY;
#pragma unroll
  for (int s = 0; s < kSwaSplits; ++s) m_all = fmaxf(m_all, split_ml[(base + s) * 2 + 0]);
  float l_all = 0.f, val = 0.f;
#pragma unroll
  for (int s = 0; s < kSwaSplits; ++s) {
    const float ms = split_ml[(base + s) * 2 + 0];
    const float ls = split_ml[(base + s) * 2 + 1];
    if (ls > 0.f) {
      const float fac = expf(ms - m_all);
      l_all += ls * fac;
      val = fmaf(fac, split_acc[(base + s) * kHeadDim + tid], val);
    }
  }
  const float inv_l = (l_all > 0.f) ? (1.0f / l_all) : 0.f;
  attn_out[((size_t)r * kQHeads + qh) * kHeadDim + tid] = __float2bfloat16_rn(val * inv_l);
}

// Standard Qwen3 SwiGLU (no clamp): silu(gate) * up
__global__ void __launch_bounds__(256) k_silu_mul_bf16(
    const float* __restrict__ gate, const float* __restrict__ up, int n, __nv_bfloat16* __restrict__ out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float g = gate[i];
  out[i] = __float2bfloat16_rn((g / (1.0f + expf(-g))) * up[i]);
}

// Local top-16 per row over kVocabPart = 38720 logits (1 CTA per draft step r in 0..6, 256 threads).
// Each thread tracks a tiny sorted/min-heap or warp-top16? Simplest & exact: iterative 16-pass argmax
// in registers or 256-thread block reduction (16 passes x 1 warp reduction = ~4 us for 38720 floats!).
// Actually, scanning 38720 floats 16 times would read 2.4 MB x 16; instead each thread keeps its OWN
// top-16? Better: 1 pass! Each of 256 threads tracks its own top-2 (or top-4), wait: 16 could all land
// in 1 thread only if stride-256 hits all 16, impossible with top-16 per thread — even better, keep
// a tiny 16-element local buffer in registers? No, 8 warps: each warp keeps a 16-element sorted top-16
// in SMEM? Easiest, fastest, 100% EXACT single-pass algorithm:
//   Step 1: Single pass over 38720 floats -> each thread keeps top-4? No, warp-level insertion into
//   SMEM! Or: 1 pass to find top-1 per thread (256 candidates) won't guarantee global top-16 if 2 are
//   in the same thread. Keeping top-16 per warp (8 warps x 16 = 128 floats) takes 1 compare per element
//   against the warp's 16th-largest threshold (`min_val`), and only updates when `v > min_val` (almost
//   never after the first 100 elements!!). That's 100% EXACT in a SINGLE PASS!
__global__ void __launch_bounds__(256) k_local_top16(
    const float* __restrict__ logits, int rank, TopKEntry* __restrict__ out) {
  const int r = blockIdx.x, tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const float* row = logits + (size_t)r * kVocabPart;
  const int tok_base = rank * kVocabPart;

  __shared__ float s_v[8][kSelTopK];
  __shared__ int32_t s_i[8][kSelTopK];
  __shared__ float s_min[8];
  __shared__ int s_min_pos[8];

  if (lane < kSelTopK) { s_v[warp][lane] = -INFINITY; s_i[warp][lane] = 0; }
  if (lane == 0) { s_min[warp] = -INFINITY; s_min_pos[warp] = 0; }
  __syncwarp();

  for (int base = warp * 32; base < kVocabPart; base += 256) {
    const int idx = base + lane;
    const int gtok = tok_base + idx;
    const float val = (idx < kVocabPart && gtok < 154856) ? row[idx] : -INFINITY;
    unsigned mask = __ballot_sync(0xffffffffu, val > s_min[warp]);
    while (mask) {
      const int src = __ffs(mask) - 1;
      mask &= (mask - 1);
      const float cand_v = __shfl_sync(0xffffffffu, val, src);
      const int32_t cand_i = __shfl_sync(0xffffffffu, gtok, src);
      if (lane == 0 && cand_v > s_min[warp]) {
        const int mp = s_min_pos[warp];
        s_v[warp][mp] = cand_v;
        s_i[warp][mp] = cand_i;
        float mn = s_v[warp][0];
        int mi = 0;
#pragma unroll
        for (int k = 1; k < kSelTopK; ++k) {
          if (s_v[warp][k] < mn) { mn = s_v[warp][k]; mi = k; }
        }
        s_min[warp] = mn;
        s_min_pos[warp] = mi;
      }
      __syncwarp();
    }
  }
  __syncthreads();

  // Merge 8 * 16 = 128 candidates in thread 0 (tiny: 128 elements -> top 16 sorted descending!)
  if (tid == 0) {
    TopKEntry buf[8 * kSelTopK];
    for (int w = 0; w < 8; ++w)
      for (int k = 0; k < kSelTopK; ++k) buf[w * kSelTopK + k] = {s_v[w][k], s_i[w][k]};
    for (int k = 0; k < kSelTopK; ++k) {
      int best = k;
      for (int j = k + 1; j < 8 * kSelTopK; ++j)
        if (buf[j].val > buf[best].val || (buf[j].val == buf[best].val && buf[j].tok < buf[best].tok)) best = j;
      TopKEntry tmp = buf[k]; buf[k] = buf[best]; buf[best] = tmp;
      out[(size_t)r * kSelTopK + k] = buf[k];
    }
  }
}

// Merge 4 ranks x 16 = 64 gathered candidates -> global top-16 per step [7, 16]
__global__ void __launch_bounds__(32) k_global_top16(
    const TopKEntry* __restrict__ all, int32_t* __restrict__ cand_ids, float* __restrict__ cand_logits) {
  const int r = blockIdx.x;
  if (threadIdx.x != 0) return;
  TopKEntry buf[4 * kSelTopK];
  for (int rk = 0; rk < 4; ++rk)
    for (int k = 0; k < kSelTopK; ++k)
      buf[rk * kSelTopK + k] = all[(rk * kDraftSteps + r) * kSelTopK + k];
  for (int k = 0; k < kSelTopK; ++k) {
    int best = k;
    for (int j = k + 1; j < 4 * kSelTopK; ++j)
      if (buf[j].val > buf[best].val || (buf[j].val == buf[best].val && buf[j].tok < buf[best].tok)) best = j;
    TopKEntry tmp = buf[k]; buf[k] = buf[best]; buf[best] = tmp;
    cand_ids[r * kSelTopK + k] = buf[k].tok;
    cand_logits[r * kSelTopK + k] = buf[k].val;
  }
}

__device__ __forceinline__ uint64_t splitmix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

__device__ __forceinline__ float gumbel32(uint64_t seed, uint64_t salt, int32_t tok) {
  const uint64_t h = splitmix64(seed ^ (salt * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)(uint32_t)tok * 0xd1b54a32d192ed03ULL));
  const float x = ((float)(uint32_t)(h >> 32) + 0.5f) * 2.3283064365386963e-10f;
  return -logf(-log1pf(-x));
}

// Sequential DFlash2 CandidateSelector walk over 7 steps (1 CTA, 256 threads = 16 candidates x 16 threads/cand?
// Even simpler: 256 threads = kSelRank=256! For each step s=0..6, load pred[prev_tok]*hidden[s] into SMEM,
// score all 16 candidates in parallel with 16 warps? No, 8 warps x 2 candidates = 16 candidates,
// 32 lanes x 8 dims = 256 dims!) -> takes < 5 microseconds!
__global__ void __launch_bounds__(256) k_candidate_walk(
    const int32_t* __restrict__ d_anchor_tok,
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ cand_logits,
    const float* __restrict__ sel_h,
    const __nv_bfloat16* __restrict__ pred_cb,
    const __nv_bfloat16* __restrict__ succ_cb,
    SampleCfg sc,
    int32_t* __restrict__ out_drafts,
    float* __restrict__ out_probs,
    float* __restrict__ out_qprobs) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  __shared__ float s_ph[kSelRank];
  __shared__ float s_score[kSelTopK];
  __shared__ int32_t s_prev;

  if (tid == 0) s_prev = d_anchor_tok[0];
  __syncthreads();

  for (int s = 0; s < kDraftSteps; ++s) {
    const int32_t prev = s_prev;
    // Compute ph[d] = pred_cb[prev, d] * sel_h[s, d]
    s_ph[tid] = __bfloat162float(pred_cb[(size_t)prev * kSelRank + tid]) * sel_h[(size_t)s * kSelRank + tid];
    __syncthreads();

    // 8 warps x 2 candidates each = 16 candidates; each lane dots 8 dims
    for (int rep = 0; rep < 2; ++rep) {
      const int c = warp * 2 + rep;
      const int32_t cid = cand_ids[s * kSelTopK + c];
      const __nv_bfloat16* scb = succ_cb + (size_t)cid * kSelRank;
      float dot = 0.f;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int d = lane + k * 32;
        dot = fmaf(s_ph[d], __bfloat162float(scb[d]), dot);
      }
      dot = warp_sum(dot);
      if (lane == 0) s_score[c] = cand_logits[s * kSelTopK + c] + dot;
    }
    __syncthreads();

    if (tid == 0) {
      float max_s = -INFINITY;
      for (int c = 0; c < kSelTopK; ++c) {
        if (s_score[c] > max_s) max_s = s_score[c];
      }
      const float inv_t = (sc.temperature > 0.f) ? (1.0f / sc.temperature) : 1.0f;
      float probs[kSelTopK];
      float denom = 0.f;
      for (int c = 0; c < kSelTopK; ++c) {
        probs[c] = expf((s_score[c] - max_s) * inv_t);
        denom += probs[c];
      }
      const float inv_d = (denom > 0.f) ? (1.0f / denom) : 0.f;
      for (int c = 0; c < kSelTopK; ++c) probs[c] *= inv_d;

      // Respect top_p nucleus over the 16 candidates when temperature > 0 and top_p < 1.0
      bool in_nuc[kSelTopK];
      for (int c = 0; c < kSelTopK; ++c) in_nuc[c] = true;
      int nuc_cnt = kSelTopK;
      if (sc.temperature > 0.f && sc.top_p < 0.9999f) {
        int ord[kSelTopK];
        for (int c = 0; c < kSelTopK; ++c) { ord[c] = c; in_nuc[c] = false; }
        for (int i = 0; i < kSelTopK; ++i) {
          int bi = i;
          for (int j = i + 1; j < kSelTopK; ++j)
            if (s_score[ord[j]] > s_score[ord[bi]]) bi = j;
          int tmp = ord[i]; ord[i] = ord[bi]; ord[bi] = tmp;
        }
        float cum = 0.f;
        nuc_cnt = 0;
        for (int i = 0; i < kSelTopK; ++i) {
          in_nuc[ord[i]] = true;
          ++nuc_cnt;
          cum += probs[ord[i]];
          if (cum >= sc.top_p) break;
        }
      }

      float nuc_sum = 0.f;
      for (int c = 0; c < kSelTopK; ++c) if (in_nuc[c]) nuc_sum += probs[c];
      const float inv_ns = (nuc_sum > 0.f) ? (1.0f / nuc_sum) : 0.f;
      if (out_qprobs) {
        for (int c = 0; c < kSelTopK; ++c) {
          out_qprobs[s * kSelTopK + c] = in_nuc[c] ? (probs[c] * inv_ns) : 0.f;
        }
      }

      float best_v = -INFINITY, second_v = -INFINITY;
      int best_c = 0;
      for (int c = 0; c < kSelTopK; ++c) {
        if (!in_nuc[c]) continue;
        float v = s_score[c];
        if (sc.temperature > 0.f) {
          v = v * inv_t + gumbel32(sc.seed, sc.step_salt + (uint64_t)s, cand_ids[s * kSelTopK + c]);
        }
        if (v > best_v) { second_v = best_v; best_v = v; best_c = c; }
        else if (v > second_v) { second_v = v; }
      }
      if (out_probs) {
        out_probs[s] = probs[best_c];
      }
      const int32_t pick = cand_ids[s * kSelTopK + best_c];
      out_drafts[s] = pick;
      s_prev = pick;
    }
    __syncthreads();
  }
}

__global__ void __launch_bounds__(256) k_f32_to_bf16_df(
    const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n) {
  const size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
  if (i + 3 < n) {
    float4 v = *reinterpret_cast<const float4*>(src + i);
    uint2 p;
    reinterpret_cast<__nv_bfloat162*>(&p)[0] = __floats2bfloat162_rn(v.x, v.y);
    reinterpret_cast<__nv_bfloat162*>(&p)[1] = __floats2bfloat162_rn(v.z, v.w);
    *reinterpret_cast<uint2*>(dst + i) = p;
  } else {
    for (size_t j = i; j < n && j < i + 4; ++j) dst[j] = __float2bfloat16_rn(src[j]);
  }
}

}  // namespace

void Drafter::allreduce_f32_any(float* buf, size_t n, cudaStream_t st) {
  if (n * sizeof(float) <= ch_.cap) comm::allreduce_f32(ch_, buf, buf, n, st);
  else comm::allreduce_bulk_f32(ch_, buf, buf, n, st);
}

void Drafter::allreduce_bf16_from_f32(const float* src, __nv_bfloat16* dst, size_t n, cudaStream_t st) {
  const size_t n4 = (n + 3) / 4;
  k_f32_to_bf16_df<<<(unsigned)((n4 + 255) / 256), 256, 0, st>>>(src, dst, n);
  if (n * sizeof(__nv_bfloat16) <= ch_.cap) comm::allreduce_bf16(ch_, dst, dst, n, st);
  else comm::allreduce_bulk_bf16(ch_, dst, dst, n, st);
}

void Drafter::init(const std::string& glw_path, const comm::DevChannel& ch,
                   const __nv_bfloat16* target_embed, const kda::Mat& target_lm_head, int max_slots) {
  ch_ = ch;
  embed_tokens_ = target_embed;
  lm_head_ = target_lm_head;
  max_slots_ = max_slots;
  rw_ = glw::RankWeights::load(glw_path, false);

  fc_slice_ = bind_bf16(rw_, "fc");
  hidden_norm_ = rw_.ptr_as<__nv_bfloat16>("hidden_norm");
  norm_ = rw_.ptr_as<__nv_bfloat16>("norm");
  sel_hidden_proj_ = bind_bf16(rw_, "sel.hidden_proj");
  pred_cb_ = rw_.ptr_as<__nv_bfloat16>("sel.pred_cb");
  succ_cb_ = rw_.ptr_as<__nv_bfloat16>("sel.succ_cb");

  for (int L = 0; L < kLayers; ++L) {
    auto& lb = layers_[L];
    const std::string p = "L" + std::to_string(L) + ".";
    lb.in_norm = rw_.ptr_as<__nv_bfloat16>(p + "in_norm");
    lb.post_norm = rw_.ptr_as<__nv_bfloat16>(p + "post_norm");
    lb.attn_conv.base = rw_.ptr_as<__nv_bfloat16>(p + "aconv.base");
    lb.attn_conv.proj = bind_bf16(rw_, p + "aconv.proj");
    lb.mlp_conv.base  = rw_.ptr_as<__nv_bfloat16>(p + "mconv.base");
    lb.mlp_conv.proj  = bind_bf16(rw_, p + "mconv.proj");
    lb.q_proj = bind_bf16(rw_, p + "q");
    lb.k_proj = bind_bf16(rw_, p + "k");
    lb.v_proj = bind_bf16(rw_, p + "v");
    lb.o_proj = bind_bf16(rw_, p + "o");
    lb.q_norm = rw_.ptr_as<__nv_bfloat16>(p + "q_norm");
    lb.k_norm = rw_.ptr_as<__nv_bfloat16>(p + "k_norm");
    lb.gate_proj = bind_bf16(rw_, p + "gate");
    lb.up_proj   = bind_bf16(rw_, p + "up");
    lb.down_proj = bind_bf16(rw_, p + "down");
  }

  const size_t kv_elems = (size_t)max_slots * kLayers * kWindow * kKvHeads * kHeadDim;
  CUDA_CHECK(cudaMalloc(&kv_k_, kv_elems * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMalloc(&kv_v_, kv_elems * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMemset(kv_k_, 0, kv_elems * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMemset(kv_v_, 0, kv_elems * sizeof(__nv_bfloat16)));

  CUDA_CHECK(cudaMalloc(&d_fc_in_,    (size_t)kMaxIngest * kFcInPart * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMalloc(&d_ctx_f_,    (size_t)kMaxIngest * kH * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_ctx_norm_, (size_t)kMaxIngest * kH * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMalloc(&d_ck_f_,     (size_t)kMaxIngest * kKvHeads * kHeadDim * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_cv_f_,     (size_t)kMaxIngest * kKvHeads * kHeadDim * sizeof(float)));

  CUDA_CHECK(cudaMalloc(&d_q_ids_, kBlockSize * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_q_pos_, kBlockSize * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_res_,   (size_t)kBlockSize * kH * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_h_,     (size_t)kBlockSize * kH * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMalloc(&d_h2_,    (size_t)kBlockSize * kH * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMalloc(&d_conv_delta_, (size_t)kBlockSize * 1024 * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_q_f_,   (size_t)kBlockSize * kQHeads * kHeadDim * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_k_f_,   (size_t)kBlockSize * kKvHeads * kHeadDim * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_v_f_,   (size_t)kBlockSize * kKvHeads * kHeadDim * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_q_b_,   (size_t)kBlockSize * kQHeads * kHeadDim * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMalloc(&d_k_b_,   (size_t)kBlockSize * kKvHeads * kHeadDim * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMalloc(&d_v_b_,   (size_t)kBlockSize * kKvHeads * kHeadDim * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMalloc(&d_attn_o_, (size_t)kBlockSize * kQHeads * kHeadDim * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMalloc(&d_part_,  (size_t)kBlockSize * kH * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_part_bf16_, (size_t)kBlockSize * kH * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMalloc(&d_mlp_g_, (size_t)kBlockSize * kInterPart * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_mlp_u_, (size_t)kBlockSize * kInterPart * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_mlp_h_, (size_t)kBlockSize * kInterPart * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMalloc(&d_logits_, (size_t)kDraftSteps * kVocabPart * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_top_loc_, (size_t)kDraftSteps * kSelTopK * sizeof(TopKEntry)));
  CUDA_CHECK(cudaMalloc(&d_top_all_, (size_t)4 * kDraftSteps * kSelTopK * sizeof(TopKEntry)));
  CUDA_CHECK(cudaMalloc(&d_cand_ids_, (size_t)kDraftSteps * kSelTopK * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_cand_logits_, (size_t)kDraftSteps * kSelTopK * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_cand_qprobs_, (size_t)kDraftSteps * kSelTopK * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_sel_h_, (size_t)kDraftSteps * kSelRank * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_swa_acc_, (size_t)kSwaSplits * kBlockSize * kQHeads * kHeadDim * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_swa_ml_,  (size_t)kSwaSplits * kBlockSize * kQHeads * 2 * sizeof(float)));
}

void Drafter::destroy() {
  for (auto& g : prop_graphs_) {
    if (g.exec) cudaGraphExecDestroy(g.exec);
  }
  prop_graphs_.clear();
  void* ps[] = {kv_k_, kv_v_, d_fc_in_, d_ctx_f_, d_ctx_norm_, d_ck_f_, d_cv_f_,
                d_q_ids_, d_q_pos_, d_res_, d_h_, d_h2_, d_conv_delta_, d_q_f_, d_k_f_, d_v_f_,
                d_q_b_, d_k_b_, d_v_b_, d_attn_o_, d_part_, d_part_bf16_, d_mlp_g_, d_mlp_u_, d_mlp_h_,
                d_logits_, d_top_loc_, d_top_all_, d_cand_ids_, d_cand_logits_, d_cand_qprobs_, d_sel_h_,
                d_swa_acc_, d_swa_ml_};
  for (void* p : ps) if (p) cudaFree(p);
  rw_.free();
}

void Drafter::reset_slot(int slot, cudaStream_t st) {
  const size_t stride = (size_t)kLayers * kWindow * kKvHeads * kHeadDim;
  CUDA_CHECK(cudaMemsetAsync(kv_k_ + (size_t)slot * stride, 0, stride * sizeof(__nv_bfloat16), st));
  CUDA_CHECK(cudaMemsetAsync(kv_v_ + (size_t)slot * stride, 0, stride * sizeof(__nv_bfloat16), st));
}

void Drafter::ingest_context(const __nv_bfloat16* d_taps, int n_ctx, int pos0, int slot, cudaStream_t st) {
  const size_t slot_stride = (size_t)kLayers * kWindow * kKvHeads * kHeadDim;
  const size_t layer_stride = (size_t)kWindow * kKvHeads * kHeadDim;
  for (int off = 0; off < n_ctx; off += kMaxIngest) {
    const int n = std::min(kMaxIngest, n_ctx - off);
    k_slice_taps<<<dim3((kFcInPart + 255) / 256, n), 256, 0, st>>>(
        d_taps + (size_t)off * kFcIn, n, ch_.rank * kFcInPart, d_fc_in_);
    kda::linear_mat(fc_slice_, d_fc_in_, n, d_ctx_f_, kH, st);
    allreduce_f32_any(d_ctx_f_, (size_t)n * kH, st);
    k_rms_f32_to_bf16<<<n, 256, 0, st>>>(d_ctx_f_, hidden_norm_, n, d_ctx_norm_);
    for (int L = 0; L < kLayers; ++L) {
      kda::LinearBatchItem kv_items[2] = {
          {layers_[L].k_proj, d_ck_f_, kKvHeads * kHeadDim},
          {layers_[L].v_proj, d_cv_f_, kKvHeads * kHeadDim},
      };
      kda::linear_batch(d_ctx_norm_, n, kH, kv_items, 2, st);
      __nv_bfloat16* rk = kv_k_ + (size_t)slot * slot_stride + (size_t)L * layer_stride;
      __nv_bfloat16* rv = kv_v_ + (size_t)slot * slot_stride + (size_t)L * layer_stride;
      k_ctx_kv_norm_rope_store<<<dim3(kKvHeads, n), 128, 0, st>>>(
          d_ck_f_, d_cv_f_, layers_[L].k_norm, pos0 + off, n, rk, rv);
    }
  }
}

__global__ void __launch_bounds__(32) k_prep_verify_inputs(
    int32_t anchor, const int32_t* __restrict__ drafts, int pos, int slot, int nd,
    int32_t* __restrict__ vtok, int* __restrict__ vpos, int* __restrict__ vslot) {
  const int i = threadIdx.x;
  if (i <= nd) {
    vtok[i] = (i == 0) ? anchor : drafts[i - 1];
    vpos[i] = pos + i;
    vslot[i] = slot;
  }
}

void Drafter::prep_verify_inputs(int32_t anchor, const int32_t* d_drafts, int pos, int slot, int nd,
                                 int32_t* d_vtok, int* d_vpos, int* d_vslot, cudaStream_t st) {
  k_prep_verify_inputs<<<1, 32, 0, st>>>(anchor, d_drafts, pos, slot, nd, d_vtok, d_vpos, d_vslot);
}

void Drafter::propose_dev(const int32_t* d_anchor_tok, const int* d_pos_anchor, int slot,
                          const SampleCfg& sc, int32_t* d_out_drafts, cudaStream_t st, float* d_out_probs) {
  const size_t slot_stride = (size_t)kLayers * kWindow * kKvHeads * kHeadDim;
  const size_t layer_stride = (size_t)kWindow * kKvHeads * kHeadDim;

  auto run_body = [&]() {
    k_init_query<<<dim3(kH / 256, kBlockSize), 256, 0, st>>>(
        d_anchor_tok, d_pos_anchor, embed_tokens_, d_q_ids_, d_q_pos_, d_res_);

    for (int L = 0; L < kLayers; ++L) {
      const auto& lb = layers_[L];
      k_add_rms_norm<<<kBlockSize, 256, 0, st>>>(d_res_, (L == 0) ? nullptr : d_h_, lb.in_norm, kBlockSize, d_h_);

      // attention_conv.prepare
      kda::linear_mat(lb.attn_conv.proj, d_h_, kBlockSize, d_conv_delta_, 1024, st);
      k_grouped_conv<__nv_bfloat16><<<dim3(kH / 256, kBlockSize), 256, 0, st>>>(
          d_h_, d_conv_delta_, lb.attn_conv.base, 0, d_h2_);

      // QKV projections + norm + RoPE + non-causal SWA-2048 attention + O proj
      kda::LinearBatchItem qkv[3] = {
          {lb.q_proj, d_q_f_, kQHeads * kHeadDim},
          {lb.k_proj, d_k_f_, kKvHeads * kHeadDim},
          {lb.v_proj, d_v_f_, kKvHeads * kHeadDim},
      };
      kda::linear_batch(d_h2_, kBlockSize, kH, qkv, 3, st);
      k_qkv_norm_rope<<<dim3(kQHeads + 2 * kKvHeads, kBlockSize), 128, 0, st>>>(
          d_q_f_, d_k_f_, d_v_f_, lb.q_norm, lb.k_norm, d_q_pos_, d_q_b_, d_k_b_, d_v_b_);

      const __nv_bfloat16* rk = kv_k_ + (size_t)slot * slot_stride + (size_t)L * layer_stride;
      const __nv_bfloat16* rv = kv_v_ + (size_t)slot * slot_stride + (size_t)L * layer_stride;
      k_dflash_swa_attn_gqa<<<dim3(kSwaSplits, kKvHeads, kBlockSize), 128, 0, st>>>(
          d_q_b_, d_k_b_, d_v_b_, rk, rv, d_pos_anchor, d_swa_acc_, d_swa_ml_);
      k_dflash_swa_reduce<<<dim3(kQHeads, kBlockSize), 128, 0, st>>>(
          d_swa_acc_, d_swa_ml_, d_attn_o_);

      kda::linear_mat(lb.o_proj, d_attn_o_, kBlockSize, d_part_, kH, st);
      allreduce_bf16_from_f32(d_part_, d_part_bf16_, (size_t)kBlockSize * kH, st);

      // attention_conv.finish -> d_h_
      k_grouped_conv<__nv_bfloat16><<<dim3(kH / 256, kBlockSize), 256, 0, st>>>(
          d_part_bf16_, d_conv_delta_, lb.attn_conv.base, 1, d_h_);

      // post_attention_layernorm (adds d_h_ to d_res_)
      k_add_rms_norm<<<kBlockSize, 256, 0, st>>>(d_res_, d_h_, lb.post_norm, kBlockSize, d_h_);

      // mlp_conv.prepare
      kda::linear_mat(lb.mlp_conv.proj, d_h_, kBlockSize, d_conv_delta_, 1024, st);
      k_grouped_conv<__nv_bfloat16><<<dim3(kH / 256, kBlockSize), 256, 0, st>>>(
          d_h_, d_conv_delta_, lb.mlp_conv.base, 0, d_h2_);

      // Qwen3 SwiGLU MLP
      kda::LinearBatchItem gu[2] = {
          {lb.gate_proj, d_mlp_g_, kInterPart},
          {lb.up_proj,   d_mlp_u_, kInterPart},
      };
      kda::linear_batch(d_h2_, kBlockSize, kH, gu, 2, st);
      k_silu_mul_bf16<<<(kBlockSize * kInterPart + 255) / 256, 256, 0, st>>>(
          d_mlp_g_, d_mlp_u_, kBlockSize * kInterPart, d_mlp_h_);
      kda::linear_mat(lb.down_proj, d_mlp_h_, kBlockSize, d_part_, kH, st);
      allreduce_bf16_from_f32(d_part_, d_part_bf16_, (size_t)kBlockSize * kH, st);

      // mlp_conv.finish -> d_h_
      k_grouped_conv<__nv_bfloat16><<<dim3(kH / 256, kBlockSize), 256, 0, st>>>(
          d_part_bf16_, d_conv_delta_, lb.mlp_conv.base, 1, d_h_);
    }

    // Final add + norm -> d_h_ [8, 4096], then sample positions 1..7!
    k_add_rms_norm<<<kBlockSize, 256, 0, st>>>(d_res_, d_h_, norm_, kBlockSize, d_h_);
    const __nv_bfloat16* h_sample = d_h_ + kH;  // rows 1..7

    // Target lm_head + CandidateSelector hidden_proj
    kda::linear_mat(lm_head_, h_sample, kDraftSteps, d_logits_, kVocabPart, st);
    kda::linear_mat(sel_hidden_proj_, h_sample, kDraftSteps, d_sel_h_, kSelRank, st);

    // Exact local top-16 -> ring all-gather -> global top-16
    k_local_top16<<<kDraftSteps, 256, 0, st>>>(d_logits_, ch_.rank, d_top_loc_);
    comm::allgather(ch_, d_top_loc_, d_top_all_, (size_t)kDraftSteps * kSelTopK * sizeof(TopKEntry), st);
    k_global_top16<<<kDraftSteps, 32, 0, st>>>(d_top_all_, d_cand_ids_, d_cand_logits_);
  };

  static const bool no_graph = (std::getenv("GLM53F_NO_GRAPH") && std::getenv("GLM53F_NO_GRAPH")[0] == '1');
  if (no_graph || st == nullptr) {
    run_body();
  } else {
    cudaGraphExec_t exec = nullptr;
    for (const auto& g : prop_graphs_) {
      if (g.slot == slot && g.anc == d_anchor_tok && g.pos == d_pos_anchor) { exec = g.exec; break; }
    }
    if (!exec) {
      if (prop_graphs_.size() >= 16) {
        cudaGraphExecDestroy(prop_graphs_.front().exec);
        prop_graphs_.erase(prop_graphs_.begin());
      }
      cudaGraph_t gr = nullptr;
      CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
      run_body();
      CUDA_CHECK(cudaStreamEndCapture(st, &gr));
      CUDA_CHECK(cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0));
      CUDA_CHECK(cudaGraphDestroy(gr));
      prop_graphs_.push_back({slot, d_anchor_tok, d_pos_anchor, exec});
    }
    CUDA_CHECK(cudaGraphLaunch(exec, st));
  }
  k_candidate_walk<<<1, 256, 0, st>>>(
      d_anchor_tok, d_cand_ids_, d_cand_logits_, d_sel_h_, pred_cb_, succ_cb_, sc, d_out_drafts, d_out_probs, d_cand_qprobs_);
}

void Drafter::propose(int32_t anchor_tok, int pos_anchor, int slot, const SampleCfg& sc,
                      int32_t* d_out_drafts, cudaStream_t st) {
  CUDA_CHECK(cudaMemcpyAsync(d_q_ids_, &anchor_tok, sizeof(int32_t), cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(d_q_pos_, &pos_anchor, sizeof(int), cudaMemcpyHostToDevice, st));
  propose_dev(d_q_ids_, d_q_pos_, slot, sc, d_out_drafts, st);
}

}  // namespace dflash2
