#include "model/model.h"
#include "comm/collectives.h"
#include "common/check.h"
#include <algorithm>
#include <cstdio>
#include <numeric>

namespace glm53f {
namespace {

kda::Mat bind_mat(const glw::RankWeights& rw, const std::string& name) {
  const auto& e = rw.entry(name);
  kda::Mat m;
  m.w = rw.ptr_as<uint8_t>(name);
  m.N = (int)e.rows;
  m.K = (int)e.cols;
  if (e.fmt == glw::kFP8_B128) {
    m.fmt = kda::kDenseFP8;
    m.s = rw.ptr_as<float>(name + ".s");
  } else {
    m.fmt = kda::kDenseBF16;
    m.s = nullptr;
  }
  return m;
}

// Pad/unpad mHC 25-float partial <-> 28-float 16B-aligned buffer for ring all-reduce
__global__ void __launch_bounds__(256) k_pad25_to_28(const float* __restrict__ in25, int M, float* __restrict__ out28) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= M * kPartialPad) return;
  const int m = i / kPartialPad, c = i % kPartialPad;
  out28[i] = (c < 25) ? in25[(size_t)m * 25 + c] : 0.f;
}
__global__ void __launch_bounds__(256) k_unpad28_to_25(const float* __restrict__ in28, int M, float* __restrict__ out25) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= M * 25) return;
  const int m = i / 25, c = i % 25;
  out25[i] = in28[(size_t)m * kPartialPad + c];
}

// DFlash2 tap layer index mapping: {5, 14, 24, 33, 42} -> 0..4, else -1
inline int dflash_tap_idx(int L) {
  switch (L) {
    case 5:  return 0;
    case 14: return 1;
    case 24: return 2;
    case 33: return 3;
    case 42: return 4;
    default: return -1;
  }
}

}  // namespace

void Model::init(const std::string& glw_path, const comm::DevChannel& ch, const Options& opt) {
  ch_ = ch;
  opt_ = opt;
  rw_ = glw::RankWeights::load(glw_path, false);
  if ((int)rw_.hdr.rank != ch.rank) {
    fprintf(stderr, "Model::init: weight rank %u != comm rank %d\n", rw_.hdr.rank, ch.rank);
    std::abort();
  }

  embed_tokens_ = rw_.ptr_as<__nv_bfloat16>("embed_tokens");
  final_norm_ = rw_.ptr_as<__nv_bfloat16>("final_norm");
  lm_head_ = bind_mat(rw_, "lm_head");

  for (int L = 0; L < kLayers; ++L) {
    auto& lb = layers_[L];
    const std::string p = "L" + std::to_string(L) + ".";
    lb.hc_attn = {rw_.ptr_as<__nv_bfloat16>(p + "hc_attn_fn"),
                  rw_.ptr_as<float>(p + "hc_attn_base"),
                  rw_.ptr_as<float>(p + "hc_attn_scale"),
                  rw_.ptr_as<__nv_bfloat16>(p + "in_norm")};
    lb.hc_ffn  = {rw_.ptr_as<__nv_bfloat16>(p + "hc_ffn_fn"),
                  rw_.ptr_as<float>(p + "hc_ffn_base"),
                  rw_.ptr_as<float>(p + "hc_ffn_scale"),
                  rw_.ptr_as<__nv_bfloat16>(p + "post_norm")};

    lb.is_dsa = dsa::is_dsa_layer(L);
    if (!lb.is_dsa) {
      lb.sub_idx = L - L / 4;
      auto& k = lb.kda;
      k.q = bind_mat(rw_, p + "kda.q");
      k.k = bind_mat(rw_, p + "kda.k");
      k.v = bind_mat(rw_, p + "kda.v");
      k.o = bind_mat(rw_, p + "kda.o");
      k.fa = bind_mat(rw_, p + "kda.fa");
      k.ga = bind_mat(rw_, p + "kda.ga");
      k.b = bind_mat(rw_, p + "kda.b");
      k.fb = rw_.ptr_as<__nv_bfloat16>(p + "kda.fb");
      k.gb = rw_.ptr_as<__nv_bfloat16>(p + "kda.gb");
      k.conv_q = rw_.ptr_as<float>(p + "kda.cq");
      k.conv_k = rw_.ptr_as<float>(p + "kda.ck");
      k.conv_v = rw_.ptr_as<float>(p + "kda.cv");
      k.A_log = rw_.ptr_as<float>(p + "kda.A_log");
      k.dt_bias = rw_.ptr_as<float>(p + "kda.dt_bias");
      k.o_norm = rw_.ptr_as<__nv_bfloat16>(p + "kda.o_norm");
    } else {
      lb.sub_idx = dsa::dsa_slot(L);
      auto& d = lb.dsa;
      d.q_a = bind_mat(rw_, p + "dsa.q_a");
      d.kv_a = bind_mat(rw_, p + "dsa.kv_a");
      d.q_b = bind_mat(rw_, p + "dsa.q_b");
      d.o_proj = bind_mat(rw_, p + "dsa.o");
      d.q_a_norm = rw_.ptr_as<__nv_bfloat16>(p + "dsa.q_a_norm");
      d.kv_a_norm = rw_.ptr_as<__nv_bfloat16>(p + "dsa.kv_a_norm");
      d.w_uk = rw_.ptr_as<__nv_bfloat16>(p + "dsa.w_uk");
      d.w_uv = rw_.ptr_as<__nv_bfloat16>(p + "dsa.w_uv");
      d.idx_wq_b = bind_mat(rw_, p + "dsa.idx_wq_b");
      d.idx_wk = bind_mat(rw_, p + "dsa.idx_wk");
      d.idx_gate = bind_mat(rw_, p + "dsa.idx_gate");
      d.idx_wproj = bind_mat(rw_, p + "dsa.idx_wproj");
      d.idx_knorm_w = rw_.ptr_as<__nv_bfloat16>(p + "dsa.idx_knw");
      d.idx_knorm_b = rw_.ptr_as<__nv_bfloat16>(p + "dsa.idx_knb");
      d.idx_ape = rw_.ptr_as<__nv_bfloat16>(p + "dsa.idx_ape");
    }

    lb.is_dense = (L < kDenseLayers);
    if (lb.is_dense) {
      lb.dense.gate = rw_.ptr_as<uint8_t>(p + "dense.gate_proj");
      lb.dense.up   = rw_.ptr_as<uint8_t>(p + "dense.up_proj");
      lb.dense.down = rw_.ptr_as<uint8_t>(p + "dense.down_proj");
      lb.dense.s2_g = rw_.entry(p + "dense.gate_proj").scale2;
      lb.dense.s2_u = rw_.entry(p + "dense.up_proj").scale2;
      lb.dense.s2_d = rw_.entry(p + "dense.down_proj").scale2;
    } else {
      lb.moe.gate_w = bind_mat(rw_, p + "moe.gate_w");
      lb.moe.gate_b = rw_.ptr_as<float>(p + "moe.gate_b");
      lb.moe.sh_g   = bind_mat(rw_, p + "moe.sh_g");
      lb.moe.sh_u   = bind_mat(rw_, p + "moe.sh_u");
      lb.moe.sh_d   = bind_mat(rw_, p + "moe.sh_d");
      lb.moe.routed = gx::LayerW{};
      lb.moe.routed.pool = rw_.ptr_as<uint8_t>(p + "moe.pool");
      lb.moe.routed.desc = rw_.ptr_as<gx::MatDesc>(p + "moe.desc");
      lb.moe.routed.fmt = gx::kNVFP4;
    }
  }

  const int maxR = std::max(kMaxRows, opt.max_prefill_chunk);
  mhc::alloc_state(mhc_st_, maxR);
  kda::alloc_state(kda_st_, kda::kLayers, opt.max_slots);
  kda::alloc_scratch(kda_sc_, maxR);
  dsa::alloc_pool(dsa_pool_, dsa::kLayers, opt.kv_pages, opt.max_slots, opt.max_pages_per_slot);
  dsa::alloc_scratch(dsa_sc_, maxR);

  // Initialize simple contiguous page table per slot (slot 0 gets all pages by default; server remaps dynamically)
  std::vector<int> pt((size_t)opt.max_slots * opt.max_pages_per_slot, 0);
  const int per_slot = opt.kv_pages / std::max(1, opt.max_slots);
  for (int s = 0; s < opt.max_slots; ++s) {
    const int n = std::min(opt.max_pages_per_slot, s == 0 ? opt.kv_pages : per_slot);
    for (int i = 0; i < n; ++i) pt[(size_t)s * opt.max_pages_per_slot + i] = (s == 0 ? i : s * per_slot + i);
  }
  CUDA_CHECK(cudaMemcpy(dsa_pool_.page_table, pt.data(), pt.size() * sizeof(int), cudaMemcpyHostToDevice));

  CUDA_CHECK(cudaMalloc(&d_sub_in_,  (size_t)maxR * kH * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMalloc(&d_final_in_, (size_t)maxR * kH * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMalloc(&d_dense_h_, (size_t)maxR * 3072 * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMalloc(&d_sh_h_,    (size_t)maxR * gx::kI * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMalloc(&d_part_,    (size_t)maxR * kH * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_ys_,      (size_t)maxR * kH * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_gate_logits_, (size_t)maxR * gx::kE * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_sh_g_,    (size_t)maxR * gx::kI * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_sh_u_,    (size_t)maxR * gx::kI * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_logits_,  (size_t)kMaxRows * kVocabPart * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_route_idx_, (size_t)maxR * gx::kTopK * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_route_w_,   (size_t)maxR * gx::kTopK * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_moe_dec_ws_, gx::decode_ws_bytes()));
  CUDA_CHECK(cudaMemset(d_moe_dec_ws_, 0, gx::decode_ws_bytes()));
  CUDA_CHECK(cudaMalloc(&d_moe_pf_ws_, gx::prefill_ws_bytes(maxR)));
  CUDA_CHECK(cudaMemset(d_moe_pf_ws_, 0, gx::prefill_ws_bytes(maxR)));
  CUDA_CHECK(cudaMalloc(&d_pick_loc_, (size_t)kMaxRows * sizeof(LocalPick)));
  CUDA_CHECK(cudaMalloc(&d_pick_all_, (size_t)kTP * kMaxRows * sizeof(LocalPick)));
  CUDA_CHECK(cudaMalloc(&d_tok_buf_,  (size_t)maxR * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_pos_buf_,  (size_t)maxR * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_slot_buf_, (size_t)maxR * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_out_buf_,  (size_t)kMaxRows * sizeof(int32_t)));
}

void Model::destroy() {
  mhc::free_state(mhc_st_);
  kda::free_state(kda_st_);
  kda::free_scratch(kda_sc_);
  dsa::free_pool(dsa_pool_);
  dsa::free_scratch(dsa_sc_);
  void* ps[] = {d_sub_in_, d_final_in_, d_dense_h_, d_sh_h_, d_part_, d_ys_, d_gate_logits_,
                d_sh_g_, d_sh_u_, d_logits_, d_route_idx_, d_route_w_, d_moe_dec_ws_, d_moe_pf_ws_,
                d_pick_loc_, d_pick_all_, d_tok_buf_, d_pos_buf_, d_slot_buf_, d_out_buf_};
  for (void* p : ps) if (p) cudaFree(p);
  rw_.free();
}

void Model::reset_slot(int slot, cudaStream_t st) {
  for (int i = 0; i < kda::kLayers; ++i) kda::zero_state(kda_st_, i, slot, st);
  for (int i = 0; i < dsa::kLayers; ++i) {
    float* r = dsa_pool_.raw_ring + (size_t)i * dsa_pool_.raw_layer_stride() + (size_t)slot * dsa::kRawRing * (2 * dsa::kIdxDim);
    CUDA_CHECK(cudaMemsetAsync(r, 0, (size_t)dsa::kRawRing * (2 * dsa::kIdxDim) * sizeof(float), st));
  }
}

void Model::allreduce_f32_any(float* buf, size_t n, cudaStream_t st) {
  if (n * sizeof(float) <= ch_.cap) comm::allreduce_f32(ch_, buf, buf, n, st);
  else comm::allreduce_bulk_f32(ch_, buf, buf, n, st);
}

void Model::run_layers(int M, const int* d_pos, const int* d_slot, bool is_prefill, int pf_slot,
                       int max_ctx_hint, __nv_bfloat16* d_taps, cudaStream_t st) {
  const int c0 = ch_.rank * kH;
  const int c1 = c0 + kH;

  auto run_mhc_pre = [&](const mhc::SublayerW& w) {
    mhc::pre_partial(mhc_st_.streams, M, w.fn, c0, c1, mhc_st_.partial, st);
    // Pad 25 -> 28 floats into d_part_ (16-byte aligned), all-reduce, unpad -> mhc_st_.partial
    k_pad25_to_28<<<(M * kPartialPad + 255) / 256, 256, 0, st>>>(mhc_st_.partial, M, d_part_);
    allreduce_f32_any(d_part_, (size_t)M * kPartialPad, st);
    k_unpad28_to_25<<<(M * 25 + 255) / 256, 256, 0, st>>>(d_part_, M, mhc_st_.partial);
    mhc::pre_finish_norm(mhc_st_.partial, mhc_st_.streams, w, M, mhc_st_.pre, mhc_st_.post, mhc_st_.comb, d_sub_in_, st);
  };

  for (int L = 0; L < kLayers; ++L) {
    const auto& lb = layers_[L];

    // 1. Attention sublayer (KDA or NoPE DSA)
    run_mhc_pre(lb.hc_attn);
    if (!lb.is_dsa) {
      if (is_prefill) kda::prefill(lb.kda, kda_st_, lb.sub_idx, pf_slot, kda_sc_, d_sub_in_, M, d_part_, st);
      else kda::decode(lb.kda, kda_st_, lb.sub_idx, kda_sc_, d_sub_in_, d_slot, M, d_part_, st);
    } else {
      dsa::forward(lb.dsa, dsa_pool_, lb.sub_idx, dsa_sc_, d_sub_in_, d_pos, d_slot, M, d_part_, st, max_ctx_hint);
    }
    allreduce_f32_any(d_part_, (size_t)M * kH, st);
    mhc::post_update(mhc_st_.streams, mhc_st_.post, mhc_st_.comb, d_part_, M, st);

    // 2. MLP sublayer (Dense NVFP4 or 288E NVFP4 MoE + Shared)
    run_mhc_pre(lb.hc_ffn);
    if (lb.is_dense) {
      dense_nvfp4_mlp(lb.dense, d_sub_in_, M, d_dense_h_, d_part_, st);
    } else {
      // Router logits + top-8 selection
      kda::linear_mat(lb.moe.gate_w, d_sub_in_, M, d_gate_logits_, gx::kE, st);
      gx::route(d_gate_logits_, lb.moe.gate_b, M, d_route_idx_, d_route_w_, st, false);
      // Shared expert
      kda::LinearBatchItem sh_in[2] = {{lb.moe.sh_g, d_sh_g_, gx::kI}, {lb.moe.sh_u, d_sh_u_, gx::kI}};
      kda::linear_batch(d_sub_in_, M, kH, sh_in, 2, st);
      swiglu_clamp_bf16(d_sh_g_, d_sh_u_, M * gx::kI, d_sh_h_, st);
      kda::linear_mat(lb.moe.sh_d, d_sh_h_, M, d_ys_, kH, st);
      // Routed NVFP4 experts
      if (M <= gx::kMaxRows) {
        gx::DecodeCfg dcfg;
        dcfg.up = 0; dcfg.down = 3; dcfg.pdl = false;  // best Phase 0 variants: nt1 wk8 p1 / down nt2 p2
        gx::moe_decode(lb.moe.routed, d_sub_in_, d_route_idx_, d_route_w_, M, d_moe_dec_ws_, d_part_, nullptr, st, dcfg);
      } else {
        gx::PrefillCfg pcfg;
        pcfg.shared = false; pcfg.up = 0; pcfg.down = 1;
        gx::moe_prefill(lb.moe.routed, d_sub_in_, d_route_idx_, d_route_w_, M, d_moe_pf_ws_, d_part_, nullptr, st, pcfg);
      }
      // Sum routed + shared partial in F32 before the single all-reduce
      add_f32_inplace(d_part_, d_ys_, M * kH, st);
    }
    allreduce_f32_any(d_part_, (size_t)M * kH, st);
    mhc::post_update(mhc_st_.streams, mhc_st_.post, mhc_st_.comb, d_part_, M, st);

    // Optional DFlash2 4-stream mean tap at layers {5, 14, 24, 33, 42}
    if (d_taps) {
      const int ti = dflash_tap_idx(L);
      if (ti >= 0) mhc::capture_mean_bf16(mhc_st_.streams, M, d_taps + (size_t)ti * M * kH, st);
    }
  }
}

void Model::step(const int32_t* d_tokens, const int* d_pos, const int* d_slot, int M,
                 const Sampling& sp, int32_t* d_out_toks, cudaStream_t st,
                 int max_ctx_hint, __nv_bfloat16* d_taps) {
  mhc::embed_broadcast(embed_tokens_, d_tokens, M, mhc_st_.streams, st);
  run_layers(M, d_pos, d_slot, false, 0, max_ctx_hint, d_taps, st);
  mhc::final_collapse_norm(mhc_st_.streams, final_norm_, M, d_final_in_, st);
  kda::linear_mat(lm_head_, d_final_in_, M, d_logits_, kVocabPart, st);
  sample_distributed(ch_, d_logits_, M, ch_.rank, sp, d_pick_loc_, d_pick_all_, d_out_toks, st);
}

void Model::prefill(const int32_t* h_tokens, int T, int pos0, int slot,
                    const Sampling& sp, int32_t* h_next_tok, cudaStream_t st,
                    __nv_bfloat16* d_last_taps) {
  const int chunk = opt_.max_prefill_chunk;
  std::vector<int> h_pos(chunk), h_sl(chunk, slot);
  for (int off = 0; off < T; off += chunk) {
    const int n = std::min(chunk, T - off);
    std::iota(h_pos.begin(), h_pos.begin() + n, pos0 + off);
    CUDA_CHECK(cudaMemcpyAsync(d_tok_buf_, h_tokens + off, n * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_pos_buf_, h_pos.data(), n * sizeof(int), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_slot_buf_, h_sl.data(), n * sizeof(int), cudaMemcpyHostToDevice, st));

    mhc::embed_broadcast(embed_tokens_, d_tok_buf_, n, mhc_st_.streams, st);
    const bool is_last = (off + n >= T);
    run_layers(n, d_pos_buf_, d_slot_buf_, true, slot, pos0 + off + n, is_last ? d_last_taps : nullptr, st);

    if (is_last) {
      // Only collapse and sample the very last prompt row!
      mhc::final_collapse_norm(mhc_st_.streams + (size_t)(n - 1) * mhc::kFlat, final_norm_, 1, d_final_in_, st);
      kda::linear_mat(lm_head_, d_final_in_, 1, d_logits_, kVocabPart, st);
      sample_distributed(ch_, d_logits_, 1, ch_.rank, sp, d_pick_loc_, d_pick_all_, d_out_buf_, st);
      CUDA_CHECK(cudaMemcpyAsync(h_next_tok, d_out_buf_, sizeof(int32_t), cudaMemcpyDeviceToHost, st));
      CUDA_CHECK(cudaStreamSynchronize(st));
    }
  }
}

}  // namespace glm53f
