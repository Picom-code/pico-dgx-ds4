// Native CUDA DFlash2 drafter for GLM-5.3-Flash (5-layer non-causal Qwen3 SWA-2048 + grouped conv + CandidateSelector).
#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include "comm/ring.h"
#include "weights/glw.h"
#include "kda/kda.h"

namespace dflash2 {

inline constexpr int kLayers = 5;
inline constexpr int kH = 4096;
inline constexpr int kTaps = 5;              // target layers {5, 14, 24, 33, 42}
inline constexpr int kFcIn = kTaps * kH;     // 20480
inline constexpr int kFcInPart = kFcIn / 4;  // 5120 per rank at TP=4
inline constexpr int kQHeadsAll = 32;
inline constexpr int kKvHeadsAll = 8;
inline constexpr int kQHeads = 8;            // per rank at TP=4
inline constexpr int kKvHeads = 2;           // per rank at TP=4
inline constexpr int kHeadDim = 128;
inline constexpr int kInterPart = 3072;      // 12288 / 4 per rank
inline constexpr int kWindow = 2048;         // sliding_window = 2048
inline constexpr int kBlockSize = 8;         // 1 anchor + 7 mask tokens
inline constexpr int kDraftSteps = 7;        // 7 proposed tokens
inline constexpr int kMaskTok = 154856;
inline constexpr int kConvGroups = 256;      // 4096 / 16
inline constexpr int kConvGroupSize = 16;
inline constexpr int kConvTaps = 2;
inline constexpr int kSelRank = 256;
inline constexpr int kSelTopK = 16;
inline constexpr int kVocab = 154880;
inline constexpr int kVocabPart = kVocab / 4;  // 38720
inline constexpr float kRmsEps = 1e-5f;
inline constexpr float kRopeTheta = 10000.0f;
inline constexpr float kAttnScale = 0.08838834764831845f;  // 1 / sqrt(128)

struct ConvW {
  const __nv_bfloat16* base = nullptr;  // [2, 2, 4096] BF16
  kda::Mat proj;                        // [1024, 4096] BF16 (replicated)
};

struct LayerW {
  const __nv_bfloat16* in_norm = nullptr;    // [4096]
  const __nv_bfloat16* post_norm = nullptr;  // [4096]
  ConvW attn_conv;
  ConvW mlp_conv;
  kda::Mat q_proj;     // [1024, 4096] (8 heads/rank)
  kda::Mat k_proj;     // [256, 4096]  (2 kv heads/rank)
  kda::Mat v_proj;     // [256, 4096]  (2 kv heads/rank)
  kda::Mat o_proj;     // [4096, 1024]
  const __nv_bfloat16* q_norm = nullptr;  // [128]
  const __nv_bfloat16* k_norm = nullptr;  // [128]
  kda::Mat gate_proj;  // [3072, 4096]
  kda::Mat up_proj;    // [3072, 4096]
  kda::Mat down_proj;  // [4096, 3072]
};

struct TopKEntry {
  float val;
  int32_t tok;
};

struct SampleCfg {
  float temperature = 0.f;  // 0 = greedy
  float top_p = 1.f;
  uint64_t seed = 0;
  uint64_t step_salt = 0;
};

class Drafter {
 public:
  // Load TP=4 packed dflash2_rank<r>.glw and borrow target's embed_tokens + lm_head!
  void init(const std::string& glw_path, const comm::DevChannel& ch,
            const __nv_bfloat16* target_embed, const kda::Mat& target_lm_head,
            int max_slots = 4);
  void destroy();

  void reset_slot(int slot, cudaStream_t st);

  // Ingest `n_ctx` newly accepted target tap rows (`d_taps` [n_ctx, 5, 4096] BF16) at positions `pos0 .. pos0+n_ctx-1`
  // into the DFlash2 SWA-2048 context KV ring buffer for `slot`.
  void ingest_context(const __nv_bfloat16* d_taps, int n_ctx, int pos0, int slot, cudaStream_t st);

  // Propose 7 draft tokens starting after `anchor_tok` at position `pos_anchor` (so drafts are at pos_anchor+1..+7).
  // Writes 7 token IDs to `d_out_drafts` [7] (replicated identically on all 4 ranks).
  void propose(int32_t anchor_tok, int pos_anchor, int slot, const SampleCfg& sc,
               int32_t* d_out_drafts, cudaStream_t st);

  // Device-pointer overload (CUDA-graph friendly): reads anchor token from `d_anchor_tok` [1] and pos from `d_pos_anchor` [1].
  // Optional `d_out_probs` [7] receives the per-step top-16 softmax confidence of each chosen draft token.
  void propose_dev(const int32_t* d_anchor_tok, const int* d_pos_anchor, int slot, const SampleCfg& sc,
                   int32_t* d_out_drafts, cudaStream_t st, float* d_out_probs = nullptr);

  // Realized top-16 candidate IDs [7, 16] and normalized proposal probabilities q [7, 16] from last propose_dev()
  // (used for exact lossless speculative rejection sampling when temperature > 0).
  const int32_t* cand_ids() const { return d_cand_ids_; }
  const float* cand_qprobs() const { return d_cand_qprobs_; }

  // Fill verify inputs [anchor, drafts[0..nd-1]] & positions [pos..pos+nd] & slot on GPU without host sync!
  static void prep_verify_inputs(int32_t anchor, const int32_t* d_drafts, int pos, int slot, int nd,
                                 int32_t* d_vtok, int* d_vpos, int* d_vslot, cudaStream_t st);

 private:
  struct ProposeGraph {
    int slot = -1;
    const void* anc = nullptr;
    const void* pos = nullptr;
    cudaGraphExec_t exec = nullptr;
  };
  void allreduce_f32_any(float* buf, size_t n, cudaStream_t st);
  void allreduce_bf16_from_f32(const float* src, __nv_bfloat16* dst, size_t n, cudaStream_t st);
  std::vector<ProposeGraph> prop_graphs_;

  glw::RankWeights rw_;
  comm::DevChannel ch_{};
  const __nv_bfloat16* embed_tokens_ = nullptr;
  kda::Mat lm_head_;
  int max_slots_ = 0;

  kda::Mat fc_slice_;                   // [4096, 5120] BF16
  const __nv_bfloat16* hidden_norm_ = nullptr;
  const __nv_bfloat16* norm_ = nullptr;
  LayerW layers_[kLayers];
  kda::Mat sel_hidden_proj_;            // [256, 4096] BF16
  const __nv_bfloat16* pred_cb_ = nullptr;  // [154880, 256] BF16
  const __nv_bfloat16* succ_cb_ = nullptr;  // [154880, 256] BF16

  // SWA-2048 context KV ring per slot: [max_slots][kLayers][kWindow][kKvHeads][kHeadDim] BF16
  __nv_bfloat16 *kv_k_ = nullptr, *kv_v_ = nullptr;

  // Scratch buffers (sized for max_ctx_chunk = 256 for ingest, B = 8 for propose)
  static constexpr int kMaxIngest = 256;
  __nv_bfloat16 *d_fc_in_ = nullptr;      // [kMaxIngest, 5120]
  float *d_ctx_f_ = nullptr;             // [kMaxIngest, 4096]
  __nv_bfloat16 *d_ctx_norm_ = nullptr;  // [kMaxIngest, 4096]
  float *d_ck_f_ = nullptr, *d_cv_f_ = nullptr;  // [kMaxIngest, 256]

  // Propose B=8 buffers
  int32_t *d_q_ids_ = nullptr;           // [8]
  int *d_q_pos_ = nullptr;               // [8]
  float *d_res_ = nullptr;               // [8, 4096] FP32 residual
  __nv_bfloat16 *d_h_ = nullptr;         // [8, 4096]
  __nv_bfloat16 *d_h2_ = nullptr;        // [8, 4096]
  float *d_conv_delta_ = nullptr;        // [8, 1024]
  float *d_q_f_ = nullptr, *d_k_f_ = nullptr, *d_v_f_ = nullptr;  // [8, 1024/256/256]
  __nv_bfloat16 *d_q_b_ = nullptr, *d_k_b_ = nullptr, *d_v_b_ = nullptr;
  __nv_bfloat16 *d_attn_o_ = nullptr;    // [8, 1024]
  float *d_part_ = nullptr;              // [8, 4096]
  __nv_bfloat16 *d_part_bf16_ = nullptr; // [8, 4096]
  float *d_mlp_g_ = nullptr, *d_mlp_u_ = nullptr;  // [8, 3072]
  __nv_bfloat16 *d_mlp_h_ = nullptr;     // [8, 3072]
  float *d_logits_ = nullptr;            // [7, kVocabPart]
  TopKEntry *d_top_loc_ = nullptr;       // [7, kSelTopK] (16 * 8 = 128 B/row)
  TopKEntry *d_top_all_ = nullptr;       // [4, 7, kSelTopK]
  int32_t *d_cand_ids_ = nullptr;        // [7, kSelTopK]
  float *d_cand_logits_ = nullptr;       // [7, kSelTopK]
  float *d_cand_qprobs_ = nullptr;       // [7, kSelTopK] realized proposal distribution q
  float *d_sel_h_ = nullptr;             // [7, kSelRank]
  float *d_swa_acc_ = nullptr;           // [4, 8, 8, 128] Split-K=4 SWA partials
  float *d_swa_ml_ = nullptr;            // [4, 8, 8, 2]
};

}  // namespace dflash2
