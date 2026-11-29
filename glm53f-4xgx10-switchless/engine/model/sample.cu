// Distributed vocab-split greedy & 32-bit log1pf(-x) Gumbel-max sampler (PR #40 fix baked in).
#include "model/model.h"
#include "comm/collectives.h"
#include "common/check.h"
#include <cmath>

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
  // 32-bit uniform strictly inside (0, 1): x = (u32 + 0.5) * 2^-32, so 1 - x is strictly in (0, 1)
  const float x = ((float)(uint32_t)(h >> 32) + 0.5f) * 2.3283064365386963e-10f;
  const float neg_log_u = -log1pf(-x);  // strictly > 0, full 32-bit upper tail, never +inf
  return -logf(neg_log_u);
}

__global__ void __launch_bounds__(256) k_local_argmax(
    const float* __restrict__ logits, int M, int rank, float inv_temp, bool use_gumbel,
    uint64_t seed, uint64_t salt, LocalPick* __restrict__ out) {
  const int m = blockIdx.x, tid = threadIdx.x;
  const int base_tok = rank * kVocabPart;
  const float* row = logits + (size_t)m * kVocabPart;

  float best_v = -INFINITY;
  int32_t best_id = 0x7fffffff;

  for (int i = tid; i < kVocabPart; i += 256) {
    const int32_t gid = base_tok + i;
    if (gid >= kVocabUsed) continue;
    float v = row[i];
    if (use_gumbel) v = v * inv_temp + gumbel_32(seed, salt + (uint64_t)m, (uint32_t)gid);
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

}  // namespace

void sample_distributed(const comm::DevChannel& ch, const float* logits_local, int M, int rank,
                        const Sampling& sp, LocalPick* d_local, LocalPick* d_gathered,
                        int32_t* d_out_toks, cudaStream_t st) {
  const bool use_gumbel = (sp.temperature > 0.f);
  const float inv_t = use_gumbel ? (1.0f / sp.temperature) : 1.0f;
  k_local_argmax<<<M, 256, 0, st>>>(logits_local, M, rank, inv_t, use_gumbel, sp.seed, sp.step_salt, d_local);
  comm::allgather(ch, d_local, d_gathered, (size_t)M * sizeof(LocalPick), st);
  k_global_argmax<<<(M + 63) / 64, 64, 0, st>>>(d_gathered, M, d_out_toks);
}

}  // namespace glm53f
