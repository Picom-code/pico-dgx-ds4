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
inline constexpr int kMaxChunk = 32768;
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
                     __nv_bfloat16* h_ws, float* y_partial, cudaStream_t st,
                     const uint8_t* x_nib = nullptr, const uint8_t* x_sf = nullptr,
                     __nv_bfloat16* y_partial_bf16 = nullptr);
void swiglu_clamp_bf16(const float* gate, const float* up, int n, __nv_bfloat16* out, cudaStream_t st);
void add_f32_inplace(float* dst, const float* src, int n, cudaStream_t st);

// Distributed vocab-split sampler (sample.cu, 32-bit log1pf(-x) Gumbel-max)
struct LocalPick {
  float score;
  int32_t tok;
  uint32_t pad[2];
};
static_assert(sizeof(LocalPick) == 16, "LocalPick is 16 B");

size_t sample_topp_ws_bytes(int max_rows);

void sample_distributed(const comm::DevChannel& ch, const float* logits_local, int M, int rank,
                        const Sampling& sp, LocalPick* d_local, LocalPick* d_gathered,
                        Sampling* d_sp_ws, float* d_topp_ws, int32_t* d_out_toks, cudaStream_t st);
void sample_distributed_rows(const comm::DevChannel& ch, const float* logits_local, int M, int rank,
                             const Sampling* d_rows_sp, bool any_top_p,
                             LocalPick* d_local, LocalPick* d_gathered,
                             float* d_topp_ws, int32_t* d_out_toks, cudaStream_t st);
void verify_rejection_distributed(const comm::DevChannel& ch, const float* logits_local, int M, int rank,
                                  const Sampling& sp, const int32_t* d_drafts, const int32_t* d_cand_ids,
                                  const float* d_cand_qprobs, LocalPick* d_local, LocalPick* d_gathered,
                                  Sampling* d_sp_ws, float* d_topp_ws, int32_t* d_out_toks, cudaStream_t st);

struct ImgOverlay {
  int pos_start = 0;         // prompt position where this image span begins
  int n_rows = 0;            // number of 4096-dim BF16 rows
  const __nv_bfloat16* d_rows = nullptr;  // device pointer [n_rows, 4096] BF16
};

struct StepProfile {
  float mhc_compute = 0.f;
  float mhc_ar = 0.f;
  float kda = 0.f;
  float dsa = 0.f;
  float attn_ar = 0.f;
  float dense_mlp = 0.f;
  float moe_route = 0.f;
  float moe_shared = 0.f;
  float moe_routed = 0.f;
  float mlp_ar = 0.f;
  float lm_head = 0.f;
};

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

  // Multi-session heterogeneous batch decode step (per-row Sampling array on device).
  void step_batch(const int32_t* d_tokens, const int* d_pos, const int* d_slot, int M,
                  const Sampling* d_rows_sp, bool any_top_p, int32_t* d_out_toks, cudaStream_t st,
                  int max_ctx_hint = 0, __nv_bfloat16* d_taps = nullptr);

  // Speculative verify step (single slot, M <= kMaxRows): KDA state is NOT mutated until commit_verify().
  // When d_drafts/d_cand_ids/d_cand_qprobs are provided and sp.temperature > 0, runs exact Leviathan et al.
  // lossless rejection sampling (min(1, p/q) + residual resampling).
  void step_verify(const int32_t* d_tokens, const int* d_pos, const int* d_slot, int M,
                   const Sampling& sp, int32_t* d_out_toks, cudaStream_t st,
                   int max_ctx_hint = 0, __nv_bfloat16* d_taps = nullptr,
                   const int32_t* d_drafts = nullptr, const int32_t* d_cand_ids = nullptr,
                   const float* d_cand_qprobs = nullptr);
  void commit_verify(int slot, int accept_n, int M, cudaStream_t st);

  // Single prefill chunk (for interleaved serving, vision overlays, and 4K-aligned KDA checkpoints).
  // If sample_last is true, writes sampled next token after the last row of this chunk into d_out_tok [1].
  void prefill_chunk(const int32_t* h_tokens, int n, int pos0, int slot,
                     const ImgOverlay* imgs, int n_imgs,
                     bool sample_last, const Sampling& sp, int32_t* d_out_tok,
                     cudaStream_t st, __nv_bfloat16* d_taps_out = nullptr);

  // Dynamic KV page table & KDA+DSA state checkpointing (host RAM buffer).
  void set_slot_pages(int slot, const int* h_pages, int n_pages, cudaStream_t st);
  size_t ckpt_bytes() const;
  void save_ckpt(int slot, void* h_buf, cudaStream_t st) const;
  void load_ckpt(int slot, const void* h_buf, cudaStream_t st);
  void copy_slot_state(int dst_slot, int src_slot, cudaStream_t st);

  // Run one profiled step (non-graphed, synchronizes events) and fill per-component ms.
  StepProfile profile_step(const int32_t* d_tokens, const int* d_pos, const int* d_slot, int M,
                           const Sampling& sp, int32_t* d_out_toks, cudaStream_t st, int max_ctx_hint = 0,
                           bool is_prefill = false);

  // Prefill T tokens of one slot starting at pos0; samples the token after the last prompt token!
  // If d_tail_taps != nullptr, captures 5-layer taps for the last `min(T, max_tail_taps)` prompt tokens
  // into d_tail_taps [n_captured, 5, 4096] BF16 and sets *out_tail_start_pos = pos0 + T - n_captured.
  void prefill(const int32_t* h_tokens, int T, int pos0, int slot,
               const Sampling& sp, int32_t* h_next_tok, cudaStream_t st,
               __nv_bfloat16* d_tail_taps = nullptr, int max_tail_taps = 0, int* out_tail_n = nullptr);

  int rank() const { return ch_.rank; }
  const glw::RankWeights& weights() const { return rw_; }
  const kda::Mat& lm_head() const { return lm_head_; }
  const __nv_bfloat16* embed_tokens() const { return embed_tokens_; }

 private:
  struct FwdGraphEntry {
    int M = 0;
    int ctx_bucket = 0;
    bool is_verify = false;
    const void* tok = nullptr;
    const void* pos = nullptr;
    const void* slot = nullptr;
    const void* taps = nullptr;
    cudaGraphExec_t exec = nullptr;
  };
  void run_forward_graphed(const int32_t* d_tokens, const int* d_pos, const int* d_slot, int M,
                           int max_ctx_hint, __nv_bfloat16* d_taps, bool is_verify, cudaStream_t st);
  void run_layers(int M, const int* d_pos, const int* d_slot, bool is_prefill, int pf_slot,
                  int max_ctx_hint, __nv_bfloat16* d_taps, cudaStream_t st, kda::SpecBuf* spec = nullptr);
  void allreduce_f32_any(float* buf, size_t n, cudaStream_t st);
  void allreduce_and_post(float* part_f32, int M, cudaStream_t st);
  std::vector<FwdGraphEntry> fwd_graphs_;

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
  kda::SpecBuf kda_spec_;
  dsa::KvPool dsa_pool_;
  dsa::Scratch dsa_sc_;

  // Step & prefill scratch buffers
  __nv_bfloat16 *d_sub_in_ = nullptr, *d_final_in_ = nullptr, *d_dense_h_ = nullptr, *d_sh_h_ = nullptr;
  __nv_bfloat16 *d_part_bf16_ = nullptr, *d_pf_taps_ = nullptr;
  // Sequence-Parallel BF16 mHC buffers for prefill (M >= 64)
  __nv_bfloat16 *d_mhc_fn_full_ = nullptr;  // [2*kLayers, 4, 24, 4096] BF16 (69 MiB)
  __nv_bfloat16 *d_streams_sp_ = nullptr;   // [maxQ, 4, 4096] BF16 (32 MiB)
  __nv_bfloat16 *d_sub_in_loc_ = nullptr;   // [maxQ, 4096] BF16 (8 MiB)
  __nv_bfloat16 *d_pf_taps_loc_ = nullptr;  // [maxQ, 5, 4096] BF16 (40 MiB)
  uint8_t *d_sp_nib_loc_ = nullptr;         // [maxQ, 2048] NVFP4 nibbles (3.55x smaller SP AllGather!)
  uint8_t *d_sp_sf_loc_  = nullptr;         // [maxQ, 256]  NVFP4 E4M3 scales
  uint8_t *d_sp_nib_all_ = nullptr;         // [maxR_pad, 2048] gathered NVFP4 nibbles
  uint8_t *d_sp_sf_all_  = nullptr;         // [maxR_pad, 256]  gathered NVFP4 scales
  float *d_part_ = nullptr, *d_ys_ = nullptr, *d_gate_logits_ = nullptr;
  float *d_sh_g_ = nullptr, *d_sh_u_ = nullptr, *d_logits_ = nullptr;
  int *d_route_idx_ = nullptr;
  float *d_route_w_ = nullptr;
  void *d_moe_dec_ws_ = nullptr, *d_moe_pf_ws_ = nullptr;
  LocalPick *d_pick_loc_ = nullptr, *d_pick_all_ = nullptr;
  Sampling *d_sp_ws_ = nullptr;
  float *d_topp_ws_ = nullptr;
  int32_t *d_tok_buf_ = nullptr;
  int *d_pos_buf_ = nullptr, *d_slot_buf_ = nullptr;
  int32_t *d_out_buf_ = nullptr;
};

}  // namespace glm53f
