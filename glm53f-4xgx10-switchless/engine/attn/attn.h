// GLM-5.3-Flash NoPE DSA Sparse MLA + kpool=4 Indexer (11 layers: 3, 7, ..., 43) for 1 rank at TP=4.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include "kda/kda.h"

namespace dsa {

inline constexpr int kLayers = 11;
inline constexpr int kH = 4096;
inline constexpr int kHeadsAll = 64;
inline constexpr int kHeads = 16;          // per rank at TP=4
inline constexpr int kQLora = 1536;
inline constexpr int kKvLora = 512;
inline constexpr int kNope = 256;          // qk_head_dim = qk_nope_head_dim = 256 (NoPE: qk_rope = 0)
inline constexpr int kVDim = 256;
inline constexpr float kAttnScale = 0.0625f;      // 1 / sqrt(256)
inline constexpr float kRmsEps = 1e-5f;
inline constexpr float kIdxNormEps = 1e-6f;

// Indexer (kpool = 4, replicated across ranks, 32 heads x 128 dim)
inline constexpr int kIdxHeads = 32;
inline constexpr int kIdxDim = 128;
inline constexpr int kKPool = 4;
inline constexpr int kTopPools = 512;      // 512 pools x 4 = 2048 tokens
inline constexpr int kTopK = kTopPools * kKPool;  // 2048
inline constexpr float kIdxScale = 0.015625f;     // 1 / (sqrt(128) * sqrt(32)) = 1/64
inline constexpr int kPage = 64;                  // tokens per KV page (16 pools per page)
inline constexpr int kPagePools = kPage / kKPool; // 16
inline constexpr int kRawRing = 128;              // raw indexer key+gate ring per session (>= max verify M + 4)
inline constexpr int kPoolTile = 16384;           // 64K tokens per tiled indexer scoring pass
inline constexpr int kMaxSplits = 8;              // Split-K FlashDecoding max splits (for M <= 16)

inline constexpr bool is_dsa_layer(int l) { return l >= 0 && l < 45 && (l % 4 == 3); }
inline constexpr int dsa_slot(int l) { return l / 4; }

struct LayerW {
  kda::Mat q_a;           // [1536, 4096]
  kda::Mat kv_a;          // [512, 4096]
  kda::Mat q_b;           // [4096, 1536] (this rank: 16 heads x 256)
  kda::Mat o_proj;        // [4096, 4096] (this rank: 4096 x 16*256 -> partial sum)
  const __nv_bfloat16* q_a_norm = nullptr;   // [1536]
  const __nv_bfloat16* kv_a_norm = nullptr;  // [512]
  const __nv_bfloat16* w_uk = nullptr;       // [16, 256, 512]
  const __nv_bfloat16* w_uv = nullptr;       // [16, 256, 512]
  kda::Mat idx_wq_b;      // [4096, 1536] (32 heads x 128)
  kda::Mat idx_wk;        // [128, 4096]
  kda::Mat idx_gate;      // [128, 4096]
  kda::Mat idx_wproj;     // [32, 4096]
  const __nv_bfloat16* idx_knorm_w = nullptr; // [128]
  const __nv_bfloat16* idx_knorm_b = nullptr; // [128]
  const __nv_bfloat16* idx_ape = nullptr;     // [4, 128]
};

struct KvPool {
  uint8_t* kv_pages = nullptr;        // [n_layers][n_pages][64][256] Block-16 FP4 E2M1 (256 B/row)
  uint8_t* kv_scales = nullptr;       // [n_layers][n_pages][64][32]  Block-16 FP8 E4M3 scales (32 B/row)
  float* idx_pages = nullptr;         // [n_layers][n_pages][16][128] F32 pooled keys
  float* raw_ring = nullptr;          // [n_layers][slots][64][256] F32 (128 raw_k + 128 raw_gate)
  int* page_table = nullptr;          // [slots][max_pages_per_slot] physical page id
  int n_layers = 1;
  int n_pages = 0;
  int slots = 1;
  int max_pages_per_slot = 0;
  size_t kv_layer_stride() const { return (size_t)n_pages * kPage * (kKvLora / 2); }
  size_t kv_scale_layer_stride() const { return (size_t)n_pages * kPage * (kKvLora / 16); }
  size_t idx_layer_stride() const { return (size_t)n_pages * kPagePools * kIdxDim; }
  size_t raw_layer_stride() const { return (size_t)slots * kRawRing * (2 * kIdxDim); }
};

struct Scratch {
  float *qa_f = nullptr, *kva_f = nullptr;              // [max_rows, 1536 / 512]
  __nv_bfloat16 *qa_norm = nullptr, *kva_norm = nullptr;// [max_rows, 1536 / 512]
  float *qb_f = nullptr;                                // [max_rows, 16*256]
  __nv_bfloat16 *q_abs = nullptr;                       // [max_rows, 16*512]
  float *iq_f = nullptr, *ik_f = nullptr, *ig_f = nullptr, *iw_f = nullptr; // indexer projections
  float *pool_scores = nullptr;                         // [max_rows, kPoolTile]
  int *topk_pools = nullptr;                            // [max_rows, kTopPools]
  float *topk_scores = nullptr;                         // [max_rows, kTopPools]
  int *topk_pos = nullptr;                              // [max_rows, kTopK + kKPool]
  float *split_acc = nullptr;                           // [16, kHeads, kMaxSplits, kKvLora] F32
  float *split_ml = nullptr;                            // [16, kHeads, kMaxSplits, 2] F32 (m, l)
  __nv_bfloat16 *qb_bf16 = nullptr;                     // [max_rows, 16*256] BF16 for cuBLAS absorb_q
  __nv_bfloat16 *iq_bf16 = nullptr;                     // [max_rows, 32*128] BF16 for cuBLAS indexer
  __nv_bfloat16 *idx_k_bf16 = nullptr;                  // [kPoolTile, 128] BF16 gathered pooled keys
  float *idx_dot = nullptr;                             // [64 * 32 * 4096] F32 indexer GEMM tile (32 MiB)
  __nv_bfloat16 *ctx_lat = nullptr;                     // [max_rows, 16*512]
  __nv_bfloat16 *attn_v = nullptr;                      // [max_rows, 16*256]
  int max_rows = 0;
};

void alloc_pool(KvPool& p, int n_layers, int n_pages, int slots, int max_pages_per_slot);
void free_pool(KvPool& p);
void alloc_scratch(Scratch& s, int max_rows);
void free_scratch(Scratch& s);

void forward(const LayerW& w, KvPool& pool, int layer, Scratch& sc,
             const __nv_bfloat16* x, const int* pos, const int* row_slot, int M,
             float* y_partial, cudaStream_t stream, int max_ctx_hint = 0,
             __nv_bfloat16* y_partial_bf16 = nullptr,
             const uint8_t* x_nib = nullptr, const uint8_t* x_sf = nullptr);

void forward_from_qakva(const LayerW& w, KvPool& pool, int layer, Scratch& sc,
                        const __nv_bfloat16* x, const float* qa_full, const float* kva_full,
                        const int* pos, const int* row_slot, int M,
                        float* y_partial, cudaStream_t stream, int max_ctx_hint = 0,
                        __nv_bfloat16* y_partial_bf16 = nullptr, bool skip_x_idx = false);

}  // namespace dsa
