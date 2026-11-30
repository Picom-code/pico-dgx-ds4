// GLM-5.3-Flash KDA (Kimi Delta Attention) for 1 rank at TP=4 (16 of 64 heads, head_dim=128).
// Dual dense precision: kDenseBF16 (lossless) and kDenseFP8 (128x128 block-scaled E4M3).
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace kda {

inline constexpr int kLayers = 34;
inline constexpr int kH = 4096;
inline constexpr int kHeadsAll = 64;
inline constexpr int kHeads = 16;          // per rank at TP=4
inline constexpr int kDim = 128;           // head_dim (DK = DV = 128)
inline constexpr int kRankCh = kHeads * kDim;  // 2048
inline constexpr int kGateRank = 128;      // f_a / g_a output dim
inline constexpr int kConv = 4;
inline constexpr int kHist = kConv - 1;    // 3
inline constexpr int kChunk = 64;          // WY prefill chunk size
inline constexpr float kGateLo = -5.0f;
inline constexpr float kL2Eps = 1e-6f;
inline constexpr float kRmsEps = 1e-5f;
inline constexpr float kQScale = 0.08838834764831845f;  // 1 / sqrt(128)

enum DenseFmt : uint32_t { kDenseBF16 = 0, kDenseFP8 = 1, kDenseNVFP4 = 2, kDenseFP8Row = 3 };

// Row-major tiled matrix:
//   BF16    : [N/8][K/64][32 lanes][2 halves][16 B] (exact 8x64 lane-tiled for m16n8k16)
//   FP8     : [N/8][K/64][32 lanes][16 B] E4M3 + scales F32 [N/128][K/128]
//   NVFP4   : [N/8][K/64](256 B E2M1 nibbles + 32 B E4M3 block-16 scales = 288 B) + tensor scale2
//   FP8Row  : [N/8][K/64][32 lanes][16 B] E4M3 + per-row scales F32 [N]
struct Mat {
  const uint8_t* w = nullptr;
  const float* s = nullptr;  // nullptr for BF16/NVFP4; [N/128][K/128] for FP8; [N] for FP8Row
  int N = 0, K = 0;
  DenseFmt fmt = kDenseBF16;
  float scale2 = 1.0f;       // per-tensor scale2 for NVFP4
};

struct LayerW {
  Mat q, k, v;               // [2048, 4096]
  Mat o;                     // [4096, 2048]
  Mat fa, ga;                // [128, 4096] BF16 (replicated or gathered)
  Mat b;                     // [16, 4096]  BF16 (this rank heads)
  const __nv_bfloat16* fb = nullptr;   // [2048, 128] row-major BF16
  const __nv_bfloat16* gb = nullptr;   // [2048, 128] row-major BF16
  const float* conv_q = nullptr;       // [2048, 4] F32
  const float* conv_k = nullptr;       // [2048, 4] F32
  const float* conv_v = nullptr;       // [2048, 4] F32
  const float* A_log = nullptr;        // [16] F32
  const float* dt_bias = nullptr;      // [2048] F32
  const __nv_bfloat16* o_norm = nullptr;  // [128] BF16
};

struct State {
  float* S = nullptr;        // [n_layers][slots][16][128][128]
  float* conv = nullptr;     // [n_layers][slots][3][3][2048]
  int n_layers = 1;
  int slots = 1;
  size_t s_layer_stride() const { return (size_t)slots * kHeads * kDim * kDim; }
  size_t c_layer_stride() const { return (size_t)slots * 3 * kHist * kRankCh; }
};

struct Scratch {
  // Decode/prefill intermediates for up to max_rows:
  float *q_proj = nullptr, *k_proj = nullptr, *v_proj = nullptr;  // [max_rows, 2048]
  float *fa_out = nullptr, *ga_out = nullptr, *b_out = nullptr;   // [max_rows, 128/128/16]
  float *q_conv = nullptr, *k_conv = nullptr, *v_conv = nullptr;  // [max_rows, 2048]
  float *g_log = nullptr, *z_gate = nullptr;                      // [max_rows, 2048]
  float *o_raw = nullptr;                                         // [max_rows, 2048]
  __nv_bfloat16* o_normed = nullptr;                              // [max_rows, 2048]
  // Prefill WY scratch:
  float *gc = nullptr, *qe = nullptr, *kd = nullptr, *W = nullptr, *U = nullptr, *AQ = nullptr;
  int max_rows = 0;
};

struct SpecBuf {
  float* S_end = nullptr;       // [n_layers][16][128][128]
  float* conv_end = nullptr;    // [n_layers][3][3][2048]
  float* qp = nullptr;          // [n_layers][max_M][2048]
  float* kp = nullptr;          // [n_layers][max_M][2048]
  float* vp = nullptr;          // [n_layers][max_M][2048]
  float* kc = nullptr;          // [n_layers][max_M][2048]
  float* vc = nullptr;          // [n_layers][max_M][2048]
  float* g_log = nullptr;       // [n_layers][max_M][2048]
  float* b_out = nullptr;       // [n_layers][max_M][16]
  int n_layers = 0;
  int max_M = 0;
};

void alloc_state(State& st, int n_layers, int slots);
void free_state(State& st);
void zero_state(State& st, int layer, int slot, cudaStream_t stream);
void alloc_scratch(Scratch& sc, int max_rows);
void free_scratch(Scratch& sc);
void alloc_spec_buf(SpecBuf& sb, int n_layers, int max_M);
void free_spec_buf(SpecBuf& sb);
// Commit speculative verify result: if accept_n == M, copies S_end/conv_end into slot;
// if accept_n < M, replays rows [0..accept_n-1] onto untouched slot state across all layers in 1 launch!
void commit_spec(State& st, int slot, const SpecBuf& sb, int accept_n, int M, cudaStream_t stream);

// Host packers from canonical row-major BF16 [N, K]:
void pack_bf16_tiled(const uint16_t* src, int N, int K, uint8_t* dst);
void quant_pack_fp8_b128(const uint16_t* src, int N, int K, uint8_t* dst_q, float* dst_s);
void quant_pack_fp8_row(const uint16_t* src, int N, int K, uint8_t* dst_q, float* dst_s);
void quant_pack_nvfp4_b16(const uint16_t* src, int N, int K, uint8_t* dst_q, float* out_scale2);

// Decode 1..64 rows (rows of one slot consecutive in position order):
// x: [M, 4096] BF16; y_partial: [M, 4096] F32 (partial sum before ring all-reduce).
// If spec != nullptr (single-slot speculative verify), st is NOT mutated; final state goes to spec->S_end/conv_end.
void decode(const LayerW& w, State& st, int layer, Scratch& sc,
            const __nv_bfloat16* x, const int* row_slot, int M,
            float* y_partial, cudaStream_t stream, SpecBuf* spec = nullptr);

// Prefill T rows of one slot using chunk-64 WY algorithm:
// If x_nib/x_sf are non-null, skips input BF16->NVFP4 quantization (direct from NVFP4 SP AllGather!).
// If y_partial_bf16 is non-null, writes BF16 partial output directly (skips F32->BF16 cast!).
void prefill(const LayerW& w, State& st, int layer, int slot, Scratch& sc,
             const __nv_bfloat16* x, int T,
             float* y_partial, cudaStream_t stream,
             const uint8_t* x_nib = nullptr, const uint8_t* x_sf = nullptr,
             __nv_bfloat16* y_partial_bf16 = nullptr);

void linear_mat(const Mat& w, const __nv_bfloat16* x, int M, float* y, int ldy, cudaStream_t stream);
void linear_mat_bf16_out(const Mat& w, const __nv_bfloat16* x, int M, __nv_bfloat16* y, int ldy, cudaStream_t stream);
void linear_mat_nvf4_in(const Mat& w, const uint8_t* x_nib, const uint8_t* x_sf, int M, float* y, int ldy, cudaStream_t stream);
struct LinearBatchItem { Mat w; float* y; int ldy; __nv_bfloat16* y_bf16 = nullptr; };
void linear_batch(const __nv_bfloat16* x, int M, int K, const LinearBatchItem* items, int n, cudaStream_t stream);
void linear_batch_nvf4_in(const uint8_t* x_nib, const uint8_t* x_sf, int M, int K, const LinearBatchItem* items, int n, cudaStream_t stream);
void quant_bf16_to_nvf4(const __nv_bfloat16* x, int M, int K, uint8_t* x_nib, uint8_t* x_sf, cudaStream_t stream);
void dequant_nvf4_to_bf16(const uint8_t* x_nib, const uint8_t* x_sf, int M, int K, __nv_bfloat16* x, cudaStream_t stream);
void prewarm_scratch(int max_rows, cudaStream_t stream);

}  // namespace kda
