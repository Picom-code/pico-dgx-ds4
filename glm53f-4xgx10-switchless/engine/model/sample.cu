// Distributed vocab-split greedy, 32-bit log1pf(-x) Gumbel-max & exact nucleus top_p sampler (PR #40 fix baked in).
#include "model/model.h"
#include "comm/collectives.h"
#include "common/check.h"
#include <cmath>
#include <algorithm>

namespace glm53f {
namespace {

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

// Per-row local argmax over kVocabPart (supports optional logit floor cutoff per row for top_p!)
__global__ void __launch_bounds__(256) k_local_argmax_rows(
    const float* __restrict__ logits, int M, int rank,
    const Sampling* __restrict__ rows_sp, const float* __restrict__ cutoff,
    LocalPick* __restrict__ out) {
  const int m = blockIdx.x, tid = threadIdx.x;
  const int base_tok = rank * kVocabPart;
  const float* row = logits + (size_t)m * kVocabPart;
  const Sampling sp = rows_sp[m];
  const bool use_gumbel = (sp.temperature > 0.f);
  const float inv_temp = use_gumbel ? (1.0f / sp.temperature) : 1.0f;
  const float cut = cutoff ? cutoff[m] : -INFINITY;

  float best_v = -INFINITY;
  int32_t best_id = 0x7fffffff;

  for (int i = tid; i < kVocabPart; i += 256) {
    const int32_t gid = base_tok + i;
    if (gid >= kVocabUsed) continue;
    float raw = row[i];
    if (raw < cut) continue;
    float v = use_gumbel ? (raw * inv_temp + gumbel_32(sp.seed, sp.step_salt, (uint32_t)gid)) : raw;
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

// Compute local max logit per row (for top_p softmax stability)
__global__ void __launch_bounds__(256) k_local_max(
    const float* __restrict__ logits, int M, int rank, LocalPick* __restrict__ out) {
  const int m = blockIdx.x, tid = threadIdx.x;
  const int base_tok = rank * kVocabPart;
  const float* row = logits + (size_t)m * kVocabPart;
  float mx = -INFINITY;
  for (int i = tid; i < kVocabPart; i += 256) {
    if (base_tok + i < kVocabUsed) mx = fmaxf(mx, row[i]);
  }
  for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  __shared__ float sv[8];
  if ((tid & 31) == 0) sv[tid >> 5] = mx;
  __syncthreads();
  if (tid < 32) {
    float v = tid < 8 ? sv[tid] : -INFINITY;
    for (int o = 4; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    if (tid == 0) out[m] = LocalPick{v, 0, {0, 0}};
  }
}

// Local sum of exp((x - max)/T) and sum of exp((x - max)/T) for x >= thresh (for distributed top_p bisection!)
__global__ void __launch_bounds__(256) k_local_mass(
    const float* __restrict__ logits, int M, int rank,
    const Sampling* __restrict__ rows_sp, const LocalPick* __restrict__ max_all,
    const float* __restrict__ thresh, float* __restrict__ mass_pad) {
  const int m = blockIdx.x, tid = threadIdx.x;
  const int base_tok = rank * kVocabPart;
  const float* row = logits + (size_t)m * kVocabPart;
  const Sampling sp = rows_sp[m];
  float gmax = -INFINITY;
  for (int r = 0; r < kTP; ++r) gmax = fmaxf(gmax, max_all[(size_t)r * M + m].score);
  const float inv_t = (sp.temperature > 0.f) ? (1.0f / sp.temperature) : 1.0f;
  const float th = thresh ? thresh[m] : -INFINITY;

  float s_tot = 0.f, s_abv = 0.f;
  for (int i = tid; i < kVocabPart; i += 256) {
    if (base_tok + i >= kVocabUsed) continue;
    const float x = row[i];
    const float e = expf((x - gmax) * inv_t);
    s_tot += e;
    if (x >= th) s_abv += e;
  }
  for (int o = 16; o > 0; o >>= 1) {
    s_tot += __shfl_xor_sync(0xffffffffu, s_tot, o);
    s_abv += __shfl_xor_sync(0xffffffffu, s_abv, o);
  }
  __shared__ float st[8], sa[8];
  if ((tid & 31) == 0) { st[tid >> 5] = s_tot; sa[tid >> 5] = s_abv; }
  __syncthreads();
  if (tid < 32) {
    float vt = tid < 8 ? st[tid] : 0.f;
    float va = tid < 8 ? sa[tid] : 0.f;
    for (int o = 4; o > 0; o >>= 1) {
      vt += __shfl_xor_sync(0xffffffffu, vt, o);
      va += __shfl_xor_sync(0xffffffffu, va, o);
    }
    if (tid == 0) {
      mass_pad[m * 4 + 0] = vt;
      mass_pad[m * 4 + 1] = va;
      mass_pad[m * 4 + 2] = 0.f;
      mass_pad[m * 4 + 3] = 0.f;
    }
  }
}

__global__ void __launch_bounds__(64) k_bisect_init(
    const LocalPick* __restrict__ max_all, const Sampling* __restrict__ rows_sp, int M,
    float* __restrict__ lo, float* __restrict__ hi, float* __restrict__ mid) {
  const int m = blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= M) return;
  float gmax = -INFINITY;
  for (int r = 0; r < kTP; ++r) gmax = fmaxf(gmax, max_all[(size_t)r * M + m].score);
  const float span = 20.0f * fmaxf(rows_sp[m].temperature, 0.05f);
  lo[m] = gmax - span;
  hi[m] = gmax;
  mid[m] = gmax - 0.5f * span;
}

__global__ void __launch_bounds__(64) k_bisect_step(
    const float* __restrict__ mass_pad, const Sampling* __restrict__ rows_sp, int M,
    float* __restrict__ lo, float* __restrict__ hi, float* __restrict__ mid) {
  const int m = blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= M) return;
  const float tot = mass_pad[m * 4 + 0];
  const float abv = mass_pad[m * 4 + 1];
  const float frac = (tot > 0.f) ? (abv / tot) : 0.f;
  if (frac >= rows_sp[m].top_p) lo[m] = mid[m];
  else hi[m] = mid[m];
  mid[m] = 0.5f * (lo[m] + hi[m]);
}

__global__ void __launch_bounds__(64) k_bisect_finish(
    const float* __restrict__ lo, const Sampling* __restrict__ rows_sp, int M, float* __restrict__ cut) {
  const int m = blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= M) return;
  cut[m] = (rows_sp[m].temperature > 0.f && rows_sp[m].top_p < 0.9999f) ? lo[m] : -INFINITY;
}

}  // namespace

void sample_distributed_rows(const comm::DevChannel& ch, const float* logits_local, int M, int rank,
                             const Sampling* d_rows_sp, bool any_top_p,
                             LocalPick* d_local, LocalPick* d_gathered,
                             float* d_topp_ws, int32_t* d_out_toks, cudaStream_t st) {
  const float* cutoff = nullptr;
  if (any_top_p && d_topp_ws) {
    // d_topp_ws layout: lo[M], hi[M], mid[M], mass_pad[4*M] (total 7*M floats <= 448 floats)
    float* lo = d_topp_ws;
    float* hi = lo + kMaxRows;
    float* mid = hi + kMaxRows;
    float* mass = mid + kMaxRows;
    k_local_max<<<M, 256, 0, st>>>(logits_local, M, rank, d_local);
    comm::allgather(ch, d_local, d_gathered, (size_t)M * sizeof(LocalPick), st);
    k_bisect_init<<<(M + 63) / 64, 64, 0, st>>>(d_gathered, d_rows_sp, M, lo, hi, mid);
    for (int it = 0; it < 10; ++it) {
      k_local_mass<<<M, 256, 0, st>>>(logits_local, M, rank, d_rows_sp, d_gathered, mid, mass);
      comm::allreduce_f32(ch, mass, mass, (size_t)M * 4, st);
      k_bisect_step<<<(M + 63) / 64, 64, 0, st>>>(mass, d_rows_sp, M, lo, hi, mid);
    }
    k_bisect_finish<<<(M + 63) / 64, 64, 0, st>>>(lo, d_rows_sp, M, mid);
    cutoff = mid;
  }
  k_local_argmax_rows<<<M, 256, 0, st>>>(logits_local, M, rank, d_rows_sp, cutoff, d_local);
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

}  // namespace glm53f
