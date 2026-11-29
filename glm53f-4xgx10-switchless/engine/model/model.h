// GLM-5.3-Flash 45-layer TP=4 model runner (34 KDA + 11 NoPE DSA; L0-2 NVFP4 dense + L3-44 288E NVFP4 MoE).
#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "comm/ring.h"
#include "weights/glw.h"
#include "mhc/mhc.h"
#include "kda/kda.h"
#include "attn/attn.h"
#include "experts/experts.h"

namespace glm53f {

inline constexpr int kLayers = 45;
inline constexpr int kDenseLayers = 3;
inline constexpr int kH = 4096;
inline constexpr int kTP = 4;
inline constexpr int kVocab = 154880;
inline constexpr int kVocabUsed = 154856;
inline constexpr int kVocabPart = kVocab / kTP;  // 38720
inline constexpr int kMaxRows = 64;
inline constexpr int kMaxChunk = 4096;
inline constexpr int kPartialPad = 28;  // 25 floats padded to 28 (112 B, 16-byte aligned for ring AR)

struct Sampling {
  float temperature = 0.f;  // 0 = greedy
  float top_p = 1.f;
  uint64_t seed = 0;
  uint64_t step_salt = 0;
};

struct Options {
  int max_slots = 16;
  int kv_pages = 16384;          // 16384 * 64 = 1,048,576 tokens (12.4 GiB/rank)
  int max_pages_per_slot = 16384;
  int max_prefill_chunk = 2048;  // scratch sizing
};

struct DenseMlpW {
  const uint8_t *gate = nullptr, *up = nullptr, *down = nullptr;
  float s2_g = 1.f, s2_u = 1.f, s2_d = 1.f;
};

struct MoeW {
  kda::Mat gate_w;
  const float* gate_b = nullptr;
  kda::Mat sh_g, sh_u, sh_d;
  gx::LayerW routed;
};

struct LayerBinding {
  mhc::SublayerW hc_attn, hc_ffn;
  bool is_dsa = false;
  int sub_idx = 0;  // 0..33 for KDA, 0..10 for DSA
  kda::LayerW kda;
  dsa::LayerW dsa;
  bool is_dense = false;
  DenseMlpW dense;
  MoeW moe;
};

// NVFP4 dense MLP L0-2 & shared expert helpers (dense_nvfp4.cu)
void dense_nvfp4_mlp(const DenseMlpW& w, const __nv_bfloat16* x, int M,
                     __nv_bfloat16* h_ws, float* y_partial, cudaStream_t st);
void swiglu_clamp_bf16(const float* gate, const float* up, int n, __nv_bfloat16* out, cudaStream_t st);
void add_f32_inplace(float* dst, const float* src, int n, cudaStream_t st);

// Distributed vocab-split sampler (sample.cu, 32-bit log1pf(-x) Gumbel-max)
struct LocalPick {
  float score;
  int32_t tok;
  uint32_t pad[2];
};
static_assert(sizeof(LocalPick) == 16, "LocalPick is 16 B");

void sample_distributed(const comm::DevChannel& ch, const float* logits_local, int M, int rank,
                        const Sampling& sp, LocalPick* d_local, LocalPick* d_gathered,
                        int32_t* d_out_toks, cudaStream_t st);

class Model {
 public:
  void init(const std::string& glw_path, const comm::DevChannel& ch, const Options& opt = Options{});
  void destroy();

  void reset_slot(int slot, cudaStream_t st);

  // Decode/verify step (M <= kMaxRows, rows of one slot consecutive in pos order).
  // If d_taps != nullptr, writes DFlash2 5-layer mean taps [M, 5, 4096] BF16 for layers {5,14,24,33,42}.
  void step(const int32_t* d_tokens, const int* d_pos, const int* d_slot, int M,
            const Sampling& sp, int32_t* d_out_toks, cudaStream_t st,
            int max_ctx_hint = 0, __nv_bfloat16* d_taps = nullptr);

  // Prefill T tokens of one slot starting at pos0; samples the token after the last prompt token!
  void prefill(const int32_t* h_tokens, int T, int pos0, int slot,
               const Sampling& sp, int32_t* h_next_tok, cudaStream_t st,
               __nv_bfloat16* d_last_taps = nullptr);

  int rank() const { return ch_.rank; }
  const glw::RankWeights& weights() const { return rw_; }
  const kda::Mat& lm_head() const { return lm_head_; }
  const __nv_bfloat16* embed_tokens() const { return embed_tokens_; }

 private:
  void run_layers(int M, const int* d_pos, const int* d_slot, bool is_prefill, int pf_slot,
                  int max_ctx_hint, __nv_bfloat16* d_taps, cudaStream_t st);
  void allreduce_f32_any(float* buf, size_t n, cudaStream_t st);

  glw::RankWeights rw_;
  comm::DevChannel ch_{};
  Options opt_{};

  const __nv_bfloat16* embed_tokens_ = nullptr;
  const __nv_bfloat16* final_norm_ = nullptr;
  kda::Mat lm_head_;
  LayerBinding layers_[kLayers];

  mhc::State mhc_st_;
  kda::State kda_st_;
  kda::Scratch kda_sc_;
  dsa::KvPool dsa_pool_;
  dsa::Scratch dsa_sc_;

  // Step & prefill scratch buffers
  __nv_bfloat16 *d_sub_in_ = nullptr, *d_final_in_ = nullptr, *d_dense_h_ = nullptr, *d_sh_h_ = nullptr;
  float *d_part_ = nullptr, *d_ys_ = nullptr, *d_gate_logits_ = nullptr;
  float *d_sh_g_ = nullptr, *d_sh_u_ = nullptr, *d_logits_ = nullptr;
  int *d_route_idx_ = nullptr;
  float *d_route_w_ = nullptr;
  void *d_moe_dec_ws_ = nullptr, *d_moe_pf_ws_ = nullptr;
  LocalPick *d_pick_loc_ = nullptr, *d_pick_all_ = nullptr;
  int32_t *d_tok_buf_ = nullptr;
  int *d_pos_buf_ = nullptr, *d_slot_buf_ = nullptr;
  int32_t *d_out_buf_ = nullptr;
};

}  // namespace glm53f
