// GLM-5.3-Flash 4-stream mHC (Manifold-Constrained Hyper-Connections), H = 4096.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace mhc {

inline constexpr int kH = 4096;
inline constexpr int kStreams = 4;
inline constexpr int kFlat = kStreams * kH;  // 16384
inline constexpr int kMix = 24;              // 4 pre + 4 post + 16 comb
inline constexpr int kPartialStride = 28;    // 25 floats padded to 28 (112 B, 16-byte aligned for ring AR)
inline constexpr int kSinkhornIters = 20;
inline constexpr float kHcEps = 1e-6f;
inline constexpr float kRmsEps = 1e-5f;

struct SublayerW {
  const __nv_bfloat16* fn = nullptr;     // [24, 16384] BF16 (or TP-sliced [24, 4096] for distributed)
  const float* base = nullptr;           // [24] F32
  const float* scale = nullptr;          // [3]  F32
  const __nv_bfloat16* norm = nullptr;   // [4096] BF16 (input_layernorm or post_attention_layernorm)
};

struct State {
  float* streams = nullptr;  // [max_rows, 4, 4096] FP32
  float* pre = nullptr;      // [max_rows, 4]
  float* post = nullptr;     // [max_rows, 4]
  float* comb = nullptr;     // [max_rows, 16] comb[src*4 + dst]
  float* partial = nullptr;  // [max_rows, 28] (24 mix dots + 1 sqrsum + 3 zero pad)
  int max_rows = 0;
};

void alloc_state(State& s, int max_rows);
void free_state(State& s);

// Model entry: broadcast embedding rows [M, 4096] BF16 into all 4 FP32 streams [M, 4, 4096]
void embed_broadcast(const __nv_bfloat16* emb_table, const int32_t* tokens, int M,
                     float* streams, cudaStream_t st);
void broadcast_rows(const __nv_bfloat16* x, int M, float* streams, cudaStream_t st);
// Overlay vision embedding rows [n_rows, 4096] BF16 into streams starting at chunk row `dst_row0`.
void overlay_rows(const __nv_bfloat16* x, int dst_row0, int n_rows, float* streams, cudaStream_t st);

// Compute local partial [M, 28] over stream columns [c0, c1) (c0=0, c1=16384 for single-rank;
// c0=rank*4096, c1=(rank+1)*4096 for TP=4 followed directly by 28*M float ring all-reduce).
void pre_partial(const float* streams, int M, const __nv_bfloat16* fn_slice, int c0, int c1,
                 float* partial28, cudaStream_t st);

// From summed partial28 [M, 28]: Sinkhorn -> pre/post/comb, then collapse & RMSNorm -> sublayer_in [M, 4096] BF16
void pre_finish_norm(const float* partial28, const float* streams, const SublayerW& w, int M,
                     float* pre, float* post, float* comb, __nv_bfloat16* sublayer_in, cudaStream_t st);

// Update 4 FP32 streams in-place: streams_new[dst] = sum_src comb[src*4+dst]*streams[src] + post[dst]*y
void post_update(float* streams, const float* post, const float* comb, const float* y_sublayer,
                 int M, cudaStream_t st);
void post_update_bf16(float* streams, const float* post, const float* comb, const __nv_bfloat16* y_sublayer,
                      int M, cudaStream_t st);

// Fused decode boundary (M < 16, TP=4): updates 4 FP32 streams in-place from BF16 y_sublayer,
// optionally captures 4-stream mean tap (when out_mean != nullptr), and directly computes the
// next sublayer's partial28 from stream `rank` without re-reading `streams` from DRAM!
void post_and_pre_partial_4096(float* streams, const float* post, const float* comb,
                               const __nv_bfloat16* y_sublayer, int M,
                               const __nv_bfloat16* next_fn_slice, int rank, float* partial28,
                               __nv_bfloat16* out_mean, int n_taps, int tap_idx, cudaStream_t st);

// Optional mean capture of the 4 streams (used for DFlash2 taps at layers 5,14,24,33,42).
// Writes out_mean[(m * n_taps + tap_idx) * kH + h] so rows are [M, n_taps, 4096] contiguous!
void capture_mean_bf16(const float* streams, int M, __nv_bfloat16* out_mean, cudaStream_t st,
                       int n_taps = 1, int tap_idx = 0);

// Model exit after layer 44: mean of 4 streams -> RMSNorm(final_norm, eps=1e-5) -> [M, 4096] BF16
void final_collapse_norm(const float* streams, const __nv_bfloat16* final_norm, int M,
                         __nv_bfloat16* out_bf16, cudaStream_t st);

// ---- Sequence-Parallel BF16 mHC for prefill (each rank owns n_local <= Q rows in BF16; ZERO mhc_ar!) ----
void embed_broadcast_sp_bf16(const __nv_bfloat16* emb_table, const int32_t* tokens_local, int n_local,
                             __nv_bfloat16* streams_sp, cudaStream_t st);
void overlay_rows_sp_bf16(const __nv_bfloat16* x, int dst_row0, int n_rows,
                          __nv_bfloat16* streams_sp, cudaStream_t st);
// fn_full layout: [4][24][4096] BF16 (direct allgather of each rank's [24, 4096] slice).
void pre_sp_bf16(const __nv_bfloat16* streams_sp, int n_local,
                 const __nv_bfloat16* fn_full, const SublayerW& w,
                 float* partial28, float* pre, float* post, float* comb,
                 __nv_bfloat16* sublayer_in_local, cudaStream_t st);
void pre_partial_sp_bf16(const __nv_bfloat16* streams_sp, int n_local,
                         const __nv_bfloat16* fn_full, float* partial28, cudaStream_t st);
void pre_finish_norm_nvf4_sp_bf16(const float* partial28, const __nv_bfloat16* streams_sp,
                                  const SublayerW& w, int n_local, int Q,
                                  float* pre, float* post, float* comb,
                                  uint8_t* out_nib, uint8_t* out_sf, cudaStream_t st);
void post_and_pre_partial_sp_bf16(__nv_bfloat16* streams_sp, const float* post, const float* comb,
                                  const __nv_bfloat16* y_local_bf16, int n_local,
                                  const __nv_bfloat16* next_fn_full, float* partial28,
                                  __nv_bfloat16* out_mean_local, int n_taps, int tap_idx, cudaStream_t st);
// Ultra-fused L2-resident SP boundary: post_update + next partial28 + Sinkhorn + collapse + RMSNorm + NVFP4 quant!
void boundary_sp_nvf4_bf16(__nv_bfloat16* streams_sp, float* pre, float* post, float* comb,
                           const __nv_bfloat16* y_local_bf16, int n_local, int Q,
                           const __nv_bfloat16* next_fn_full, const SublayerW& next_w,
                           uint8_t* out_nib, uint8_t* out_sf,
                           __nv_bfloat16* out_mean_local, int n_taps, int tap_idx, cudaStream_t st);
void post_update_sp_bf16(__nv_bfloat16* streams_sp, const float* post, const float* comb,
                         const __nv_bfloat16* y_local_bf16, int n_local, cudaStream_t st);
void capture_mean_sp_bf16(const __nv_bfloat16* streams_sp, int n_local,
                          __nv_bfloat16* out_mean_local, cudaStream_t st, int n_taps, int tap_idx);
void final_collapse_norm_sp_bf16(const __nv_bfloat16* streams_sp, const __nv_bfloat16* final_norm,
                                 int row_idx, __nv_bfloat16* out_1row_bf16, cudaStream_t st);

}  // namespace mhc
