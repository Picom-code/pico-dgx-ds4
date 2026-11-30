// Distributed vocab-split greedy, 32-bit log1pf(-x) Gumbel-max & single-pass exact nucleus top_p sampler.
#include "model/model.h"
#include "comm/collectives.h"
#include "common/check.h"
#include <cmath>
#include <algorithm>

namespace glm53f {
namespace {

constexpr int kTopPLocal = 64;   // per-rank top-64 -> 256 global candidates in ONE allgather!
constexpr int kWarpTop = 24;     // per-warp top-24 (8 warps x 24 = 192 candidates -> exact local top-64)
constexpr int kRejCands = 16;    // DFlash2 top-16 candidates per draft step

struct alignas(16) LocalTopP {
  float max_v;
  float sum_exp;
  float v[kTopPLocal];
  int32_t id[kTopPLocal];
  float cand_logit[kRejCands];  // target logit for each of the 16 draft candidates (or -INF if not on this rank)
  uint32_t pad[2];              // 8 + 256 + 256 + 64 + 8 = 592 bytes (16-byte aligned)
};
static_assert(sizeof(LocalTopP) % 16 == 0, "LocalTopP must be 16-byte aligned");

__device__ __forceinline__ uint64_t splitmix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

// Strict finite 32-bit Gumbel noise: -log(-log(u)) with u in [2^-33, 1 - 2^-33] via log1pf(-x) (PR #40).
__device__ __forceinline__ float gumbel_32(uint64_t seed, uint64_t salt, uint32_t tok_id) {
  const uint64_t h = splitmix64(seed ^ (salt * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)tok_id * 0xd1b54a32d192ed03ULL));
  const float x = ((float)(uint32_t)(h >> 32) + 0.5f) * 2.3283064365386963e-10f;
  const float neg_log_u = -log1pf(-x);
  return -logf(neg_log_u);
}

__device__ __forceinline__ float uniform_32(uint64_t seed, uint64_t salt) {
  const uint64_t h = splitmix64(seed ^ (salt * 0x9e3779b97f4a7c15ULL) ^ 0x517cc1b727220a95ULL);
  return ((float)(uint32_t)(h >> 32) + 0.5f) * 2.3283064365386963e-10f;
}

// Per-row local argmax over kVocabPart (used for greedy T=0 and full-vocab top_p=1.0).
__global__ void __launch_bounds__(256) k_local_argmax_rows(
    const float* __restrict__ logits, int M, int rank,
    const Sampling* __restrict__ rows_sp, LocalPick* __restrict__ out) {
  const int m = blockIdx.x, tid = threadIdx.x;
  const int base_tok = rank * kVocabPart;
  const float* row = logits + (size_t)m * kVocabPart;
  const Sampling sp = rows_sp[m];
  const bool use_gumbel = (sp.temperature > 0.f);
  const float inv_temp = use_gumbel ? (1.0f / sp.temperature) : 1.0f;

  float best_v = -INFINITY;
  int32_t best_id = 0x7fffffff;

  for (int i = tid; i < kVocabPart; i += 256) {
    const int32_t gid = base_tok + i;
    if (gid >= kVocabUsed) continue;
    const float raw = row[i];
    const float v = use_gumbel ? (raw * inv_temp + gumbel_32(sp.seed, sp.step_salt, (uint32_t)gid)) : raw;
    if (v > best_v || (v == best_v && gid < best_id)) {
      best_v = v;
      best_id = gid;
    }
  }

  for (int o = 16; o > 0; o >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, best_v, o);
    int32_t oi = __shfl_xor_sync(0xffffffffu, best_id, o);
    if (ov > best_v || (ov == best_v && oi < best_id)) { best_v = ov; best_id = oi; }
  }
  __shared__ float sv[8];
  __shared__ int32_t si[8];
  if ((tid & 31) == 0) { sv[tid >> 5] = best_v; si[tid >> 5] = best_id; }
  __syncthreads();
  if (tid < 32) {
    float v = tid < 8 ? sv[tid] : -INFINITY;
    int32_t id = tid < 8 ? si[tid] : 0x7fffffff;
    for (int o = 4; o > 0; o >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, v, o);
      int32_t oi = __shfl_xor_sync(0xffffffffu, id, o);
      if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
    }
    if (tid == 0) out[m] = LocalPick{v, id, {0, 0}};
  }
}

__global__ void __launch_bounds__(64) k_global_argmax(
    const LocalPick* __restrict__ gathered, int M, int32_t* __restrict__ out_toks) {
  const int m = blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= M) return;
  float best_v = -INFINITY;
  int32_t best_id = 0x7fffffff;
  for (int r = 0; r < kTP; ++r) {
    const LocalPick p = gathered[(size_t)r * M + m];
    if (p.score > best_v || (p.score == best_v && p.tok < best_id)) {
      best_v = p.score;
      best_id = p.tok;
    }
  }
  out_toks[m] = best_id;
}

__global__ void __launch_bounds__(64) k_fill_uniform_sp(Sampling sp, int M, Sampling* __restrict__ out) {
  const int m = blockIdx.x * blockDim.x + threadIdx.x;
  if (m < M) {
    Sampling s = sp;
    s.step_salt = sp.step_salt + (uint64_t)m;
    out[m] = s;
  }
}

// Single-pass local (max, sum_exp, top-64, optional 16 draft-candidate logits) per row over kVocabPart = 38720!
__global__ void __launch_bounds__(256) k_local_top64_sum(
    const float* __restrict__ logits, int M, int rank,
    const Sampling* __restrict__ rows_sp, const int32_t* __restrict__ cand_ids, int nd,
    LocalTopP* __restrict__ out) {
  const int m = blockIdx.x, tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int base_tok = rank * kVocabPart;
  const float* row = logits + (size_t)m * kVocabPart;
  const Sampling sp = rows_sp[m];
  const float inv_t = (sp.temperature > 0.f) ? (1.0f / sp.temperature) : 1.0f;

  __shared__ float s_v[8][kWarpTop];
  __shared__ int32_t s_i[8][kWarpTop];
  __shared__ float s_min[8];
  __shared__ int s_min_pos[8];
  __shared__ float s_wm[8];
  __shared__ float s_wl[8];

  if (lane < kWarpTop) { s_v[warp][lane] = -INFINITY; s_i[warp][lane] = 0x7fffffff; }
  if (lane == 0) { s_min[warp] = -INFINITY; s_min_pos[warp] = 0; }
  __syncwarp();

  float m_run = -INFINITY;
  float l_run = 0.f;

  for (int base = warp * 32; base < kVocabPart; base += 256) {
    const int idx = base + lane;
    const int32_t gtok = base_tok + idx;
    const bool ok = (idx < kVocabPart && gtok < kVocabUsed);
    const float val = ok ? row[idx] : -INFINITY;

    if (ok) {
      if (val > m_run) {
        l_run = (m_run == -INFINITY) ? 1.f : (l_run * expf((m_run - val) * inv_t) + 1.f);
        m_run = val;
      } else {
        l_run += expf((val - m_run) * inv_t);
      }
    }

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
        for (int k = 1; k < kWarpTop; ++k) {
          if (s_v[warp][k] < mn) { mn = s_v[warp][k]; mi = k; }
        }
        s_min[warp] = mn;
        s_min_pos[warp] = mi;
      }
      __syncwarp();
    }
  }

  // Warp-reduce online (m_run, l_run)
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float om = __shfl_xor_sync(0xffffffffu, m_run, o);
    const float ol = __shfl_xor_sync(0xffffffffu, l_run, o);
    const float mx = fmaxf(m_run, om);
    if (mx != -INFINITY) {
      l_run = (m_run == -INFINITY ? 0.f : l_run * expf((m_run - mx) * inv_t))
            + (om    == -INFINITY ? 0.f : ol    * expf((om    - mx) * inv_t));
    }
    m_run = mx;
  }
  if (lane == 0) { s_wm[warp] = m_run; s_wl[warp] = l_run; }
  __syncthreads();

  // Merge 8 warps' (m, l) and 8 * 24 = 192 candidates -> top-64 in parallel via 256-thread bitonic sort!
  __shared__ float b_v[256];
  __shared__ int32_t b_i[256];
  if (tid < 8 * kWarpTop) {
    b_v[tid] = s_v[tid / kWarpTop][tid % kWarpTop];
    b_i[tid] = s_i[tid / kWarpTop][tid % kWarpTop];
  } else {
    b_v[tid] = -INFINITY;
    b_i[tid] = 0x7fffffff;
  }
  __syncthreads();

  // Bitonic sort 256 elements descending (by val, tie-break smaller token id)
  for (int k = 2; k <= 256; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      const int ix = tid;
      const int iy = ix ^ j;
      if (iy > ix) {
        const bool desc = ((ix & k) == 0);
        const float vx = b_v[ix], vy = b_v[iy];
        const int32_t idx_x = b_i[ix], idx_y = b_i[iy];
        const bool x_better = (vx > vy) || (vx == vy && idx_x < idx_y);
        if (desc ? !x_better : x_better) {
          b_v[ix] = vy; b_v[iy] = vx;
          b_i[ix] = idx_y; b_i[iy] = idx_x;
        }
      }
      __syncthreads();
    }
  }

  LocalTopP* dst = out + m;
  if (tid < kTopPLocal) {
    dst->v[tid] = b_v[tid];
    dst->id[tid] = b_i[tid];
  }
  if (tid < kRejCands) {
    float cl = -INFINITY;
    if (cand_ids && m < nd) {
      const int32_t cid = cand_ids[m * kRejCands + tid];
      const int local_i = cid - base_tok;
      if (local_i >= 0 && local_i < kVocabPart && cid < kVocabUsed) cl = row[local_i];
    }
    dst->cand_logit[tid] = cl;
  }
  if (tid == 0) {
    float bm = -INFINITY;
    for (int w = 0; w < 8; ++w) bm = fmaxf(bm, s_wm[w]);
    float bl = 0.f;
    for (int w = 0; w < 8; ++w) {
      if (s_wm[w] != -INFINITY) bl += s_wl[w] * expf((s_wm[w] - bm) * inv_t);
    }
    dst->max_v = bm;
    dst->sum_exp = bl;
    dst->pad[0] = 0;
    dst->pad[1] = 0;
  }
}

// Merge 4 ranks x 64 = 256 top candidates -> exact nucleus cutoff + Gumbel-32 sample!
__global__ void __launch_bounds__(256) k_global_topp_sample(
    const LocalTopP* __restrict__ all, int M, const Sampling* __restrict__ rows_sp,
    int32_t* __restrict__ out_toks) {
  const int m = blockIdx.x, tid = threadIdx.x;
  const Sampling sp = rows_sp[m];
  const float inv_t = (sp.temperature > 0.f) ? (1.0f / sp.temperature) : 1.0f;

  __shared__ float s_v[256];
  __shared__ int32_t s_id[256];
  __shared__ int s_n_nuc;

  const int rk = tid >> 6;     // 0..3
  const int ci = tid & 63;     // 0..63
  const LocalTopP& src = all[(size_t)rk * M + m];
  s_v[tid] = src.v[ci];
  s_id[tid] = src.id[ci];
  __syncthreads();

  // Parallel 256-element bitonic sort descending
  for (int k = 2; k <= 256; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      const int ix = tid;
      const int iy = ix ^ j;
      if (iy > ix) {
        const bool desc = ((ix & k) == 0);
        const float vx = s_v[ix], vy = s_v[iy];
        const int32_t idx_x = s_id[ix], idx_y = s_id[iy];
        const bool x_better = (vx > vy) || (vx == vy && idx_x < idx_y);
        if (desc ? !x_better : x_better) {
          s_v[ix] = vy; s_v[iy] = vx;
          s_id[ix] = idx_y; s_id[iy] = idx_x;
        }
      }
      __syncthreads();
    }
  }

  if (tid == 0) {
    if (sp.temperature <= 0.f) {
      s_n_nuc = 0;
    } else if (sp.top_p >= 0.9999f) {
      s_n_nuc = 255;
    } else {
      float gmax = -INFINITY;
      for (int r = 0; r < kTP; ++r) gmax = fmaxf(gmax, all[(size_t)r * M + m].max_v);
      float gsum = 0.f;
      for (int r = 0; r < kTP; ++r) {
        const float rm = all[(size_t)r * M + m].max_v;
        if (rm != -INFINITY) gsum += all[(size_t)r * M + m].sum_exp * expf((rm - gmax) * inv_t);
      }
      const float target_mass = sp.top_p * gsum;
      float cum = 0.f;
      int n_nuc = 255;
      for (int k = 0; k < 256; ++k) {
        if (s_id[k] >= kVocabUsed) { n_nuc = max(0, k - 1); break; }
        cum += expf((s_v[k] - gmax) * inv_t);
        if (cum >= target_mass) { n_nuc = k; break; }
      }
      s_n_nuc = n_nuc;
    }
  }
  __syncthreads();

  if (sp.temperature <= 0.f) {
    if (tid == 0) out_toks[m] = s_id[0];
    return;
  }

  float score = -INFINITY;
  int32_t tok = 0x7fffffff;
  if (tid <= s_n_nuc && s_id[tid] < kVocabUsed) {
    tok = s_id[tid];
    score = s_v[tid] * inv_t + gumbel_32(sp.seed, sp.step_salt, (uint32_t)tok);
  }

  for (int o = 16; o > 0; o >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, score, o);
    int32_t oi = __shfl_xor_sync(0xffffffffu, tok, o);
    if (ov > score || (ov == score && oi < tok)) { score = ov; tok = oi; }
  }
  __shared__ float sv[8];
  __shared__ int32_t si[8];
  if ((tid & 31) == 0) { sv[tid >> 5] = score; si[tid >> 5] = tok; }
  __syncthreads();
  if (tid < 32) {
    float v = tid < 8 ? sv[tid] : -INFINITY;
    int32_t id = tid < 8 ? si[tid] : 0x7fffffff;
    for (int o = 4; o > 0; o >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, v, o);
      int32_t oi = __shfl_xor_sync(0xffffffffu, id, o);
      if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
    }
    if (tid == 0) out_toks[m] = id;
  }
}

// Exact Leviathan et al. (2023) lossless speculative rejection sampling per row:
//   - Rows m < nd: accept draft d_m with prob min(1, p_m(d_m) / q_m(d_m)); on reject sample from norm(max(0, p_m - q_m)).
//   - Row  m == nd: sample bonus token directly from p_nd (respecting temperature & top_p).
__global__ void __launch_bounds__(256) k_global_reject_sample(
    const LocalTopP* __restrict__ all, int M, int nd,
    const Sampling* __restrict__ rows_sp,
    const int32_t* __restrict__ drafts,
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ cand_qprobs,
    int32_t* __restrict__ out_toks) {
  const int m = blockIdx.x, tid = threadIdx.x;
  const Sampling sp = rows_sp[m];
  const float inv_t = (sp.temperature > 0.f) ? (1.0f / sp.temperature) : 1.0f;

  __shared__ float s_v[256];
  __shared__ int32_t s_id[256];
  __shared__ float s_gmax, s_nuc_sum;
  __shared__ int s_n_nuc;
  __shared__ int s_accepted;
  __shared__ int32_t s_cid[kRejCands];
  __shared__ float s_qp[kRejCands];

  const int rk = tid >> 6;
  const int ci = tid & 63;
  const LocalTopP& src = all[(size_t)rk * M + m];
  s_v[tid] = src.v[ci];
  s_id[tid] = src.id[ci];
  if (m < nd && tid < kRejCands) {
    s_cid[tid] = cand_ids[m * kRejCands + tid];
    s_qp[tid] = cand_qprobs[m * kRejCands + tid];
  }
  __syncthreads();

  // Parallel 256-element bitonic sort descending
  for (int k = 2; k <= 256; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      const int ix = tid;
      const int iy = ix ^ j;
      if (iy > ix) {
        const bool desc = ((ix & k) == 0);
        const float vx = s_v[ix], vy = s_v[iy];
        const int32_t idx_x = s_id[ix], idx_y = s_id[iy];
        const bool x_better = (vx > vy) || (vx == vy && idx_x < idx_y);
        if (desc ? !x_better : x_better) {
          s_v[ix] = vy; s_v[iy] = vx;
          s_id[ix] = idx_y; s_id[iy] = idx_x;
        }
      }
      __syncthreads();
    }
  }

  if (tid == 0) {
    float gmax = -INFINITY;
    for (int r = 0; r < kTP; ++r) gmax = fmaxf(gmax, all[(size_t)r * M + m].max_v);
    float gsum = 0.f;
    for (int r = 0; r < kTP; ++r) {
      const float rm = all[(size_t)r * M + m].max_v;
      if (rm != -INFINITY) gsum += all[(size_t)r * M + m].sum_exp * expf((rm - gmax) * inv_t);
    }
    int n_nuc = 255;
    float nuc_sum = gsum;
    if (sp.top_p < 0.9999f) {
      const float target_mass = sp.top_p * gsum;
      float cum = 0.f;
      for (int k = 0; k < 256; ++k) {
        if (s_id[k] >= kVocabUsed) { n_nuc = max(0, k - 1); break; }
        cum += expf((s_v[k] - gmax) * inv_t);
        if (cum >= target_mass) { n_nuc = k; break; }
      }
      nuc_sum = cum;
    }
    s_gmax = gmax;
    s_nuc_sum = (nuc_sum > 0.f) ? nuc_sum : 1.f;
    s_n_nuc = n_nuc;
    s_accepted = 0;

    if (m < nd) {
      const int32_t dm = drafts[m];
      float q_d = 0.f;
      float l_d = -INFINITY;
      for (int c = 0; c < kRejCands; ++c) {
        if (s_cid[c] == dm) {
          q_d = s_qp[c];
          for (int r = 0; r < kTP; ++r) l_d = fmaxf(l_d, all[(size_t)r * M + m].cand_logit[c]);
          break;
        }
      }
      bool in_nuc = (sp.top_p >= 0.9999f);
      if (!in_nuc) {
        const float cut_v = s_v[n_nuc];
        const int32_t cut_id = s_id[n_nuc];
        in_nuc = (l_d > cut_v) || (l_d == cut_v && dm <= cut_id);
      }
      const float p_d = (in_nuc && l_d != -INFINITY) ? (expf((l_d - gmax) * inv_t) / s_nuc_sum) : 0.f;
      const float u = uniform_32(sp.seed, sp.step_salt);
      if (q_d > 0.f && u * q_d <= p_d) {
        s_accepted = 1;
        out_toks[m] = dm;
      }
    }
  }
  __syncthreads();

  if (s_accepted) return;

  // Bonus row (m == nd) OR rejected row (m < nd): sample from p_nd or residual max(0, p_m - q_m)!
  float score = -INFINITY;
  int32_t tok = 0x7fffffff;
  if (tid <= s_n_nuc && s_id[tid] < kVocabUsed) {
    tok = s_id[tid];
    float p_k = expf((s_v[tid] - s_gmax) * inv_t) / s_nuc_sum;
    if (m < nd) {
      float q_k = 0.f;
#pragma unroll
      for (int c = 0; c < kRejCands; ++c) {
        if (s_cid[c] == tok) { q_k = s_qp[c]; break; }
      }
      const float res_k = p_k - q_k;
      if (res_k > 1e-12f) {
        score = logf(res_k) + gumbel_32(sp.seed, sp.step_salt ^ 0xA5A5A5A5ULL, (uint32_t)tok);
      }
    } else {
      score = s_v[tid] * inv_t + gumbel_32(sp.seed, sp.step_salt, (uint32_t)tok);
    }
  }

  for (int o = 16; o > 0; o >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, score, o);
    int32_t oi = __shfl_xor_sync(0xffffffffu, tok, o);
    if (ov > score || (ov == score && oi < tok)) { score = ov; tok = oi; }
  }
  __shared__ float sv[8];
  __shared__ int32_t si[8];
  if ((tid & 31) == 0) { sv[tid >> 5] = score; si[tid >> 5] = tok; }
  __syncthreads();
  if (tid < 32) {
    float v = tid < 8 ? sv[tid] : -INFINITY;
    int32_t id = tid < 8 ? si[tid] : 0x7fffffff;
    for (int o = 4; o > 0; o >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, v, o);
      int32_t oi = __shfl_xor_sync(0xffffffffu, id, o);
      if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
    }
    if (tid == 0) {
      // Numerical guard: if p == q to float precision (all res_k <= 0), accept draft dm!
      out_toks[m] = (v > -INFINITY) ? id : ((m < nd) ? drafts[m] : s_id[0]);
    }
  }
}

}  // namespace

size_t sample_topp_ws_bytes(int max_rows) {
  return (size_t)(1 + kTP) * max_rows * sizeof(LocalTopP);
}

void sample_distributed_rows(const comm::DevChannel& ch, const float* logits_local, int M, int rank,
                             const Sampling* d_rows_sp, bool any_top_p,
                             LocalPick* d_local, LocalPick* d_gathered,
                             float* d_topp_ws, int32_t* d_out_toks, cudaStream_t st) {
  if (any_top_p && d_topp_ws) {
    auto* loc = reinterpret_cast<LocalTopP*>(d_topp_ws);
    auto* all = loc + kMaxRows;
    k_local_top64_sum<<<M, 256, 0, st>>>(logits_local, M, rank, d_rows_sp, nullptr, 0, loc);
    comm::allgather(ch, loc, all, (size_t)M * sizeof(LocalTopP), st);
    k_global_topp_sample<<<M, 256, 0, st>>>(all, M, d_rows_sp, d_out_toks);
    return;
  }
  k_local_argmax_rows<<<M, 256, 0, st>>>(logits_local, M, rank, d_rows_sp, d_local);
  comm::allgather(ch, d_local, d_gathered, (size_t)M * sizeof(LocalPick), st);
  k_global_argmax<<<(M + 63) / 64, 64, 0, st>>>(d_gathered, M, d_out_toks);
}

void sample_distributed(const comm::DevChannel& ch, const float* logits_local, int M, int rank,
                        const Sampling& sp, LocalPick* d_local, LocalPick* d_gathered,
                        Sampling* d_sp_ws, float* d_topp_ws, int32_t* d_out_toks, cudaStream_t st) {
  k_fill_uniform_sp<<<(M + 63) / 64, 64, 0, st>>>(sp, M, d_sp_ws);
  const bool any_top_p = (sp.temperature > 0.f && sp.top_p < 0.9999f);
  sample_distributed_rows(ch, logits_local, M, rank, d_sp_ws, any_top_p, d_local, d_gathered, d_topp_ws, d_out_toks, st);
}

void verify_rejection_distributed(const comm::DevChannel& ch, const float* logits_local, int M, int rank,
                                  const Sampling& sp, const int32_t* d_drafts, const int32_t* d_cand_ids,
                                  const float* d_cand_qprobs, LocalPick* d_local, LocalPick* d_gathered,
                                  Sampling* d_sp_ws, float* d_topp_ws, int32_t* d_out_toks, cudaStream_t st) {
  if (sp.temperature <= 0.f || !d_drafts || !d_cand_ids || !d_cand_qprobs || !d_topp_ws) {
    sample_distributed(ch, logits_local, M, rank, sp, d_local, d_gathered, d_sp_ws, d_topp_ws, d_out_toks, st);
    return;
  }
  const int nd = M - 1;
  k_fill_uniform_sp<<<(M + 63) / 64, 64, 0, st>>>(sp, M, d_sp_ws);
  auto* loc = reinterpret_cast<LocalTopP*>(d_topp_ws);
  auto* all = loc + kMaxRows;
  k_local_top64_sum<<<M, 256, 0, st>>>(logits_local, M, rank, d_sp_ws, d_cand_ids, nd, loc);
  comm::allgather(ch, loc, all, (size_t)M * sizeof(LocalTopP), st);
  k_global_reject_sample<<<M, 256, 0, st>>>(all, M, nd, d_sp_ws, d_drafts, d_cand_ids, d_cand_qprobs, d_out_toks);
}

}  // namespace glm53f
