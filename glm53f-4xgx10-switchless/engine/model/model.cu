#include "model/model.h"
#include "comm/collectives.h"
#include "common/check.h"
#include <cuda_fp8.h>
#include <cuda_fp4.h>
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
  m.scale2 = e.scale2;
  if (e.fmt == glw::kFP8_B128) {
    m.fmt = kda::kDenseFP8;
    m.s = rw.ptr_as<float>(name + ".s");
  } else if (e.fmt == glw::kNVFP4_B16) {
    m.fmt = kda::kDenseNVFP4;
    m.s = nullptr;
  } else if (e.fmt == glw::kFP8_ROW) {
    m.fmt = kda::kDenseFP8Row;
    m.s = rw.ptr_as<float>(name + ".s");
  } else {
    m.fmt = kda::kDenseBF16;
    m.s = nullptr;
  }
  return m;
}

__global__ void __launch_bounds__(256) k_f32_to_bf16_vec(
    const float* __restrict__ in, __nv_bfloat16* __restrict__ out, size_t n4) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n4) return;
  const float4 v = reinterpret_cast<const float4*>(in)[i];
  uint2 pk;
  reinterpret_cast<__nv_bfloat162*>(&pk)[0] = __floats2bfloat162_rn(v.x, v.y);
  reinterpret_cast<__nv_bfloat162*>(&pk)[1] = __floats2bfloat162_rn(v.z, v.w);
  reinterpret_cast<uint2*>(out)[i] = pk;
}

inline void cast_f32_to_bf16(const float* in, __nv_bfloat16* out, size_t n, cudaStream_t st) {
  const size_t n4 = n >> 2;
  k_f32_to_bf16_vec<<<(unsigned)((n4 + 255) / 256), 256, 0, st>>>(in, out, n4);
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
  kda::alloc_spec_buf(kda_spec_, kda::kLayers, kMaxRows);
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

  const int maxQ = ((maxR + 3) / 4 + 3) & ~3;
  const int maxR_pad = 4 * maxQ;

  CUDA_CHECK(cudaMalloc(&d_sub_in_,    (size_t)maxR_pad * kH * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMalloc(&d_final_in_,  (size_t)maxR_pad * kH * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMalloc(&d_dense_h_,   (size_t)maxR * 3072 * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMalloc(&d_sh_h_,      (size_t)maxR * gx::kI * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMalloc(&d_part_bf16_, (size_t)maxR_pad * kH * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMalloc(&d_pf_taps_,   (size_t)maxR_pad * 5 * kH * sizeof(__nv_bfloat16)));

  // Gather full [4, 24, 4096] mHC fn weights once at init for zero-AR Sequence-Parallel BF16 prefill!
  const size_t fn_slice_elems = (size_t)mhc::kMix * kH;
  const size_t fn_full_elems = 4 * fn_slice_elems;
  CUDA_CHECK(cudaMalloc(&d_mhc_fn_full_, (size_t)(2 * kLayers) * fn_full_elems * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMalloc(&d_streams_sp_,  (size_t)maxQ * mhc::kFlat * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMalloc(&d_sub_in_loc_,  (size_t)maxQ * kH * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMalloc(&d_pf_taps_loc_, (size_t)maxQ * 5 * kH * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMalloc(&d_sp_nib_loc_,  (size_t)maxQ * (kH >> 1)));
  CUDA_CHECK(cudaMalloc(&d_sp_sf_loc_,   (size_t)maxQ * (kH >> 4)));
  CUDA_CHECK(cudaMalloc(&d_sp_nib_all_,  (size_t)maxR_pad * (kH >> 1)));
  CUDA_CHECK(cudaMalloc(&d_sp_sf_all_,   (size_t)maxR_pad * (kH >> 4)));
  {
    cudaStream_t init_st = nullptr;
    CUDA_CHECK(cudaStreamCreate(&init_st));
    kda::prewarm_scratch(maxR, init_st);
    for (int L = 0; L < kLayers; ++L) {
      comm::allgather(ch_, layers_[L].hc_attn.fn,
                      d_mhc_fn_full_ + (size_t)(2 * L + 0) * fn_full_elems,
                      fn_slice_elems * sizeof(__nv_bfloat16), init_st);
      comm::allgather(ch_, layers_[L].hc_ffn.fn,
                      d_mhc_fn_full_ + (size_t)(2 * L + 1) * fn_full_elems,
                      fn_slice_elems * sizeof(__nv_bfloat16), init_st);
    }
    CUDA_CHECK(cudaStreamSynchronize(init_st));
    CUDA_CHECK(cudaStreamDestroy(init_st));
  }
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
  CUDA_CHECK(cudaMalloc(&d_sp_ws_,    (size_t)kMaxRows * sizeof(Sampling)));
  CUDA_CHECK(cudaMalloc(&d_topp_ws_,  sample_topp_ws_bytes(kMaxRows)));
  CUDA_CHECK(cudaMalloc(&d_tok_buf_,  (size_t)maxR * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_pos_buf_,  (size_t)maxR * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_slot_buf_, (size_t)maxR * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_out_buf_,  (size_t)kMaxRows * sizeof(int32_t)));
}

void Model::destroy() {
  for (auto& g : fwd_graphs_) {
    if (g.exec) cudaGraphExecDestroy(g.exec);
  }
  fwd_graphs_.clear();
  mhc::free_state(mhc_st_);
  kda::free_state(kda_st_);
  kda::free_scratch(kda_sc_);
  kda::free_spec_buf(kda_spec_);
  dsa::free_pool(dsa_pool_);
  dsa::free_scratch(dsa_sc_);
  void* ps[] = {d_sub_in_, d_final_in_, d_dense_h_, d_sh_h_, d_part_bf16_, d_pf_taps_,
                d_mhc_fn_full_, d_streams_sp_, d_sub_in_loc_, d_pf_taps_loc_,
                d_sp_nib_loc_, d_sp_sf_loc_, d_sp_nib_all_, d_sp_sf_all_,
                d_part_, d_ys_, d_gate_logits_,
                d_sh_g_, d_sh_u_, d_logits_, d_route_idx_, d_route_w_, d_moe_dec_ws_, d_moe_pf_ws_,
                d_pick_loc_, d_pick_all_, d_sp_ws_, d_topp_ws_, d_tok_buf_, d_pos_buf_, d_slot_buf_, d_out_buf_};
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
  // Use single-phase low-latency ring AR for all decode/verify batches M<=16 (<= 256 KiB)
  // so every M=1..16 shares identical rank-summation order (lossless batch=solo) and minimum latency.
  if (n * sizeof(float) <= (256ull << 10) && n * sizeof(float) <= ch_.cap) {
    comm::allreduce_f32(ch_, buf, buf, n, st);
  } else {
    comm::allreduce_bulk_f32(ch_, buf, buf, n, st);
  }
}

void Model::allreduce_and_post(float* part_f32, int M, cudaStream_t st) {
  const size_t n = (size_t)M * kH;
  cast_f32_to_bf16(part_f32, d_part_bf16_, n, st);
  if (M <= kMaxRows && n * sizeof(__nv_bfloat16) <= ch_.cap) {
    comm::allreduce_bf16(ch_, d_part_bf16_, d_part_bf16_, n, st);
  } else {
    comm::allreduce_bulk_bf16(ch_, d_part_bf16_, d_part_bf16_, n, st);
  }
  mhc::post_update_bf16(mhc_st_.streams, mhc_st_.post, mhc_st_.comb, d_part_bf16_, M, st);
}

void Model::run_layers(int M, const int* d_pos, const int* d_slot, bool is_prefill, int pf_slot,
                       int max_ctx_hint, __nv_bfloat16* d_taps, cudaStream_t st, kda::SpecBuf* spec) {
  const int c0 = ch_.rank * kH;
  const int c1 = c0 + kH;

  auto run_mhc_pre = [&](const mhc::SublayerW& w) {
    mhc::pre_partial(mhc_st_.streams, M, w.fn, c0, c1, mhc_st_.partial, st);
    allreduce_f32_any(mhc_st_.partial, (size_t)M * mhc::kPartialStride, st);
    mhc::pre_finish_norm(mhc_st_.partial, mhc_st_.streams, w, M, mhc_st_.pre, mhc_st_.post, mhc_st_.comb, d_sub_in_, st);
  };

  auto allreduce_part_bf16 = [&]() {
    const size_t n = (size_t)M * kH;
    cast_f32_to_bf16(d_part_, d_part_bf16_, n, st);
    if (M <= kMaxRows && n * sizeof(__nv_bfloat16) <= ch_.cap) {
      comm::allreduce_bf16(ch_, d_part_bf16_, d_part_bf16_, n, st);
    } else {
      comm::allreduce_bulk_bf16(ch_, d_part_bf16_, d_part_bf16_, n, st);
    }
  };
  const bool use_sp = (is_prefill && M >= 64);
  if (use_sp) {
    const int Q = ((M + 3) / 4 + 3) & ~3;
    const int M_pad = 4 * Q;
    const int row0 = ch_.rank * Q;
    const int n_local = std::max(0, std::min(M, row0 + Q) - row0);
    const size_t fn_full_elems = (size_t)4 * mhc::kMix * kH;
    // Initial partial28 for layer 0 attention; every subsequent sublayer fuses post_update + next partial28!
    mhc::pre_partial_sp_bf16(d_streams_sp_, n_local, d_mhc_fn_full_, mhc_st_.partial, st);

    auto sp_pre = [&](const mhc::SublayerW& w, bool need_bf16) {
      mhc::pre_finish_norm_nvf4_sp_bf16(mhc_st_.partial, d_streams_sp_, w, n_local, Q,
                                        mhc_st_.pre, mhc_st_.post, mhc_st_.comb,
                                        d_sp_nib_loc_, d_sp_sf_loc_, st);
      comm::AgSeg segs[2] = {
          {d_sp_nib_loc_, d_sp_nib_all_, (size_t)Q * (kH >> 1)},
          {d_sp_sf_loc_,  d_sp_sf_all_,  (size_t)Q * (kH >> 4)},
      };
      comm::allgather_multi(ch_, segs, 2, st, 48);
      if (need_bf16) {
        kda::dequant_nvf4_to_bf16(d_sp_nib_all_, d_sp_sf_all_, M, kH, d_sub_in_, st);
      }
    };
    auto sp_rs_bf16 = [&]() {
      if (M < M_pad) {
        CUDA_CHECK(cudaMemsetAsync(d_part_bf16_ + (size_t)M * kH, 0,
                                   (size_t)(M_pad - M) * kH * sizeof(__nv_bfloat16), st));
      }
      comm::reduce_scatter_bulk_fp8_128(ch_, d_part_bf16_, d_sub_in_loc_, (size_t)M_pad * kH, st, 48);
    };
    auto sp_rs_f32 = [&]() {
      cast_f32_to_bf16(d_part_, d_part_bf16_, (size_t)M * kH, st);
      sp_rs_bf16();
    };

    for (int L = 0; L < kLayers; ++L) {
      const auto& lb = layers_[L];
      const bool kda_nvf4 = (!lb.is_dsa && lb.kda.q.fmt == kda::kDenseNVFP4);
      const bool dsa_need_bf16 = (lb.is_dsa && lb.dsa.q_a.fmt != kda::kDenseNVFP4);
      sp_pre(lb.hc_attn, dsa_need_bf16 || (!lb.is_dsa && !kda_nvf4));
      if (!lb.is_dsa) {
        if (kda_nvf4) {
          kda::prefill(lb.kda, kda_st_, lb.sub_idx, pf_slot, kda_sc_, nullptr, M, d_part_, st,
                       d_sp_nib_all_, d_sp_sf_all_, d_part_bf16_);
          sp_rs_bf16();
        } else {
          kda::prefill(lb.kda, kda_st_, lb.sub_idx, pf_slot, kda_sc_, d_sub_in_, M, d_part_, st);
          sp_rs_f32();
        }
      } else {
        if (lb.dsa.o_proj.fmt == kda::kDenseNVFP4) {
          dsa::forward(lb.dsa, dsa_pool_, lb.sub_idx, dsa_sc_, d_sub_in_, d_pos, d_slot, M, d_part_, st, max_ctx_hint,
                       d_part_bf16_, d_sp_nib_all_, d_sp_sf_all_);
          sp_rs_bf16();
        } else {
          dsa::forward(lb.dsa, dsa_pool_, lb.sub_idx, dsa_sc_, d_sub_in_, d_pos, d_slot, M, d_part_, st, max_ctx_hint,
                       nullptr, d_sp_nib_all_, d_sp_sf_all_);
          sp_rs_f32();
        }
      }
      mhc::post_and_pre_partial_sp_bf16(d_streams_sp_, mhc_st_.post, mhc_st_.comb, d_sub_in_loc_, n_local,
                                        d_mhc_fn_full_ + (size_t)(2 * L + 1) * fn_full_elems, mhc_st_.partial,
                                        nullptr, 1, 0, st);

      const bool sh_nvf4 = (!lb.is_dense && lb.moe.sh_g.fmt == kda::kDenseNVFP4);
      sp_pre(lb.hc_ffn, !lb.is_dense && !sh_nvf4);
      if (lb.is_dense) {
        dense_nvfp4_mlp(lb.dense, nullptr, M, d_dense_h_, d_part_, st,
                        d_sp_nib_all_, d_sp_sf_all_, d_part_bf16_);
        sp_rs_bf16();
      } else {
        kda::linear_mat_nvf4_in(lb.moe.gate_w, d_sp_nib_all_, d_sp_sf_all_, M, d_gate_logits_, gx::kE, st);
        kda::LinearBatchItem sh_in[2] = {{lb.moe.sh_g, d_sh_g_, gx::kI}, {lb.moe.sh_u, d_sh_u_, gx::kI}};
        if (sh_nvf4) kda::linear_batch_nvf4_in(d_sp_nib_all_, d_sp_sf_all_, M, kH, sh_in, 2, st);
        else kda::linear_batch(d_sub_in_, M, kH, sh_in, 2, st);
        swiglu_clamp_bf16(d_sh_g_, d_sh_u_, M * gx::kI, d_sh_h_, st);
        const bool sh_d_bf16 = (lb.moe.sh_d.fmt == kda::kDenseNVFP4);
        auto* d_ys_b = reinterpret_cast<__nv_bfloat16*>(d_ys_);
        if (sh_d_bf16) kda::linear_mat_bf16_out(lb.moe.sh_d, d_sh_h_, M, d_ys_b, kH, st);
        else kda::linear_mat(lb.moe.sh_d, d_sh_h_, M, d_ys_, kH, st);
        gx::route(d_gate_logits_, lb.moe.gate_b, M, d_route_idx_, d_route_w_, st, false);
        gx::PrefillCfg pcfg;
        pcfg.shared = false; pcfg.up = 2; pcfg.down = 2;
        pcfg.yr_bf16 = d_part_bf16_;
        pcfg.x_nib = d_sp_nib_all_;
        pcfg.x_sf  = d_sp_sf_all_;
        if (sh_d_bf16) {
          gx::moe_prefill_phases(lb.moe.routed, d_sub_in_, d_route_idx_, d_route_w_, M, d_moe_pf_ws_, d_part_, nullptr, st, pcfg,
                                 gx::kPhBucket | gx::kPhUp | gx::kPhDown);
          const auto cv = gx::ds_moe_combine_view(M);
          comm::moe_combine_rs_fp8_128(ch_, cv.dout8, cv.dout_sc, d_route_idx_, cv.pos_of, d_ys_b, d_sub_in_loc_, M, M_pad, st, 48);
        } else {
          gx::moe_prefill(lb.moe.routed, d_sub_in_, d_route_idx_, d_route_w_, M, d_moe_pf_ws_, d_part_, d_ys_, st, pcfg);
          sp_rs_bf16();
        }
      }

      const int ti = d_taps ? dflash_tap_idx(L) : -1;
      if (L + 1 < kLayers) {
        mhc::post_and_pre_partial_sp_bf16(d_streams_sp_, mhc_st_.post, mhc_st_.comb, d_sub_in_loc_, n_local,
                                          d_mhc_fn_full_ + (size_t)(2 * (L + 1) + 0) * fn_full_elems, mhc_st_.partial,
                                          (ti >= 0) ? d_pf_taps_loc_ : nullptr, 5, (ti >= 0) ? ti : 0, st);
      } else {
        mhc::post_update_sp_bf16(d_streams_sp_, mhc_st_.post, mhc_st_.comb, d_sub_in_loc_, n_local, st);
        if (ti >= 0) mhc::capture_mean_sp_bf16(d_streams_sp_, n_local, d_pf_taps_loc_, st, 5, ti);
      }
    }
    if (d_taps) {
      comm::AgSeg tseg{d_pf_taps_loc_, d_pf_taps_, (size_t)Q * 5 * kH * sizeof(__nv_bfloat16)};
      comm::allgather_multi(ch_, &tseg, 1, st, 48);
      if (d_taps != d_pf_taps_) {
        CUDA_CHECK(cudaMemcpyAsync(d_taps, d_pf_taps_, (size_t)M * 5 * kH * sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToDevice, st));
      }
    }
    return;
  }

  const bool fuse_mhc = (!is_prefill && M < 16);
  if (fuse_mhc) {
    mhc::pre_partial(mhc_st_.streams, M, layers_[0].hc_attn.fn, c0, c1, mhc_st_.partial, st);
  }

  for (int L = 0; L < kLayers; ++L) {
    const auto& lb = layers_[L];

    // 1. Attention sublayer (KDA or NoPE DSA)
    if (fuse_mhc) {
      allreduce_f32_any(mhc_st_.partial, (size_t)M * mhc::kPartialStride, st);
      mhc::pre_finish_norm(mhc_st_.partial, mhc_st_.streams, lb.hc_attn, M, mhc_st_.pre, mhc_st_.post, mhc_st_.comb, d_sub_in_, st);
    } else {
      run_mhc_pre(lb.hc_attn);
    }
    if (!lb.is_dsa) {
      if (is_prefill) kda::prefill(lb.kda, kda_st_, lb.sub_idx, pf_slot, kda_sc_, d_sub_in_, M, d_part_, st);
      else kda::decode(lb.kda, kda_st_, lb.sub_idx, kda_sc_, d_sub_in_, d_slot, M, d_part_, st, spec);
    } else {
      dsa::forward(lb.dsa, dsa_pool_, lb.sub_idx, dsa_sc_, d_sub_in_, d_pos, d_slot, M, d_part_, st, max_ctx_hint);
    }
    if (fuse_mhc) {
      allreduce_part_bf16();
      mhc::post_and_pre_partial_4096(mhc_st_.streams, mhc_st_.post, mhc_st_.comb, d_part_bf16_, M,
                                     lb.hc_ffn.fn, ch_.rank, mhc_st_.partial, nullptr, 1, 0, st);
    } else {
      allreduce_and_post(d_part_, M, st);
    }

    // 2. MLP sublayer (Dense NVFP4 or 288E NVFP4 MoE + Shared)
    if (fuse_mhc) {
      allreduce_f32_any(mhc_st_.partial, (size_t)M * mhc::kPartialStride, st);
      mhc::pre_finish_norm(mhc_st_.partial, mhc_st_.streams, lb.hc_ffn, M, mhc_st_.pre, mhc_st_.post, mhc_st_.comb, d_sub_in_, st);
    } else {
      run_mhc_pre(lb.hc_ffn);
    }
    if (lb.is_dense) {
      dense_nvfp4_mlp(lb.dense, d_sub_in_, M, d_dense_h_, d_part_, st);
    } else {
      kda::linear_mat(lb.moe.gate_w, d_sub_in_, M, d_gate_logits_, gx::kE, st);
      kda::LinearBatchItem sh_in[2] = {{lb.moe.sh_g, d_sh_g_, gx::kI}, {lb.moe.sh_u, d_sh_u_, gx::kI}};
      kda::linear_batch(d_sub_in_, M, kH, sh_in, 2, st);
      swiglu_clamp_bf16(d_sh_g_, d_sh_u_, M * gx::kI, d_sh_h_, st);
      kda::linear_mat(lb.moe.sh_d, d_sh_h_, M, d_ys_, kH, st);
      if (M <= gx::kMaxRows) {
        gx::DecodeCfg dcfg;
        dcfg.up = 0; dcfg.down = 4; dcfg.pdl = true; dcfg.dyn = true; dcfg.xpf = true; dcfg.ysum = true;
        dcfg.logits = d_gate_logits_; dcfg.bias = lb.moe.gate_b;
        gx::moe_decode(lb.moe.routed, d_sub_in_, nullptr, nullptr, M, d_moe_dec_ws_, d_part_, d_ys_, st, dcfg);
      } else {
        gx::route(d_gate_logits_, lb.moe.gate_b, M, d_route_idx_, d_route_w_, st, false);
        gx::PrefillCfg pcfg;
        pcfg.shared = false; pcfg.up = 2; pcfg.down = 2;
        gx::moe_prefill(lb.moe.routed, d_sub_in_, d_route_idx_, d_route_w_, M, d_moe_pf_ws_, d_part_, nullptr, st, pcfg);
        add_f32_inplace(d_part_, d_ys_, M * kH, st);
      }
    }
    const int ti = d_taps ? dflash_tap_idx(L) : -1;
    if (fuse_mhc && L + 1 < kLayers) {
      allreduce_part_bf16();
      mhc::post_and_pre_partial_4096(mhc_st_.streams, mhc_st_.post, mhc_st_.comb, d_part_bf16_, M,
                                     layers_[L + 1].hc_attn.fn, ch_.rank, mhc_st_.partial,
                                     (ti >= 0) ? d_taps : nullptr, 5, (ti >= 0) ? ti : 0, st);
    } else {
      allreduce_and_post(d_part_, M, st);
      if (ti >= 0) mhc::capture_mean_bf16(mhc_st_.streams, M, d_taps, st, 5, ti);
    }
  }
}

StepProfile Model::profile_step(const int32_t* d_tokens, const int* d_pos, const int* d_slot, int M,
                                const Sampling& sp, int32_t* d_out_toks, cudaStream_t st, int max_ctx_hint,
                                bool is_prefill) {
  StepProfile pf;
  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));
  auto timed = [&](float& bucket, auto fn) {
    CUDA_CHECK(cudaEventRecord(e0, st));
    fn();
    CUDA_CHECK(cudaEventRecord(e1, st));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    bucket += ms;
  };
  const bool use_sp = (is_prefill && M >= 64);
  if (use_sp) {
    const int Q = ((M + 3) / 4 + 3) & ~3;
    const int M_pad = 4 * Q;
    const int row0 = ch_.rank * Q;
    const int n_local = std::max(0, std::min(M, row0 + Q) - row0);
    const size_t fn_full_elems = (size_t)4 * mhc::kMix * kH;
    timed(pf.mhc_compute, [&]() {
      mhc::embed_broadcast_sp_bf16(embed_tokens_, d_tokens + row0, n_local, d_streams_sp_, st);
      mhc::pre_partial_sp_bf16(d_streams_sp_, n_local, d_mhc_fn_full_, mhc_st_.partial, st);
    });
    for (int L = 0; L < kLayers; ++L) {
      const auto& lb = layers_[L];
      timed(pf.mhc_compute, [&]() {
        mhc::pre_finish_norm_nvf4_sp_bf16(mhc_st_.partial, d_streams_sp_, lb.hc_attn, n_local, Q,
                                          mhc_st_.pre, mhc_st_.post, mhc_st_.comb,
                                          d_sp_nib_loc_, d_sp_sf_loc_, st);
      });
      timed(pf.attn_ar, [&]() {
        comm::AgSeg segs[2] = {
            {d_sp_nib_loc_, d_sp_nib_all_, (size_t)Q * (kH >> 1)},
            {d_sp_sf_loc_,  d_sp_sf_all_,  (size_t)Q * (kH >> 4)},
        };
        comm::allgather_multi(ch_, segs, 2, st, 48);
        if (lb.is_dsa && lb.dsa.q_a.fmt != kda::kDenseNVFP4)
          kda::dequant_nvf4_to_bf16(d_sp_nib_all_, d_sp_sf_all_, M, kH, d_sub_in_, st);
      });
      if (!lb.is_dsa) {
        timed(pf.kda, [&]() {
          kda::prefill(lb.kda, kda_st_, lb.sub_idx, 0, kda_sc_, nullptr, M, d_part_, st,
                       d_sp_nib_all_, d_sp_sf_all_, d_part_bf16_);
        });
        timed(pf.attn_ar, [&]() {
          if (M < M_pad) CUDA_CHECK(cudaMemsetAsync(d_part_bf16_ + (size_t)M * kH, 0, (size_t)(M_pad - M) * kH * sizeof(__nv_bfloat16), st));
          comm::reduce_scatter_bulk_fp8_128(ch_, d_part_bf16_, d_sub_in_loc_, (size_t)M_pad * kH, st, 48);
        });
      } else {
        const bool dsa_o_bf16 = (lb.dsa.o_proj.fmt == kda::kDenseNVFP4);
        timed(pf.dsa, [&]() {
          dsa::forward(lb.dsa, dsa_pool_, lb.sub_idx, dsa_sc_, d_sub_in_, d_pos, d_slot, M, d_part_, st, max_ctx_hint,
                       dsa_o_bf16 ? d_part_bf16_ : nullptr, d_sp_nib_all_, d_sp_sf_all_);
        });
        timed(pf.attn_ar, [&]() {
          if (!dsa_o_bf16) cast_f32_to_bf16(d_part_, d_part_bf16_, (size_t)M * kH, st);
          if (M < M_pad) CUDA_CHECK(cudaMemsetAsync(d_part_bf16_ + (size_t)M * kH, 0, (size_t)(M_pad - M) * kH * sizeof(__nv_bfloat16), st));
          comm::reduce_scatter_bulk_fp8_128(ch_, d_part_bf16_, d_sub_in_loc_, (size_t)M_pad * kH, st, 48);
        });
      }
      timed(pf.mhc_compute, [&]() {
        mhc::post_and_pre_partial_sp_bf16(d_streams_sp_, mhc_st_.post, mhc_st_.comb, d_sub_in_loc_, n_local,
                                          d_mhc_fn_full_ + (size_t)(2 * L + 1) * fn_full_elems, mhc_st_.partial,
                                          nullptr, 1, 0, st);
        mhc::pre_finish_norm_nvf4_sp_bf16(mhc_st_.partial, d_streams_sp_, lb.hc_ffn, n_local, Q,
                                          mhc_st_.pre, mhc_st_.post, mhc_st_.comb,
                                          d_sp_nib_loc_, d_sp_sf_loc_, st);
      });
      timed(pf.mlp_ar, [&]() {
        comm::AgSeg segs[2] = {
            {d_sp_nib_loc_, d_sp_nib_all_, (size_t)Q * (kH >> 1)},
            {d_sp_sf_loc_,  d_sp_sf_all_,  (size_t)Q * (kH >> 4)},
        };
        comm::allgather_multi(ch_, segs, 2, st, 48);
      });
      if (lb.is_dense) {
        timed(pf.dense_mlp, [&]() {
          dense_nvfp4_mlp(lb.dense, nullptr, M, d_dense_h_, d_part_, st,
                          d_sp_nib_all_, d_sp_sf_all_, d_part_bf16_);
        });
        timed(pf.mlp_ar, [&]() {
          if (M < M_pad) CUDA_CHECK(cudaMemsetAsync(d_part_bf16_ + (size_t)M * kH, 0, (size_t)(M_pad - M) * kH * sizeof(__nv_bfloat16), st));
          comm::reduce_scatter_bulk_fp8_128(ch_, d_part_bf16_, d_sub_in_loc_, (size_t)M_pad * kH, st, 48);
        });
      } else {
        timed(pf.moe_route, [&]() {
          kda::linear_mat_nvf4_in(lb.moe.gate_w, d_sp_nib_all_, d_sp_sf_all_, M, d_gate_logits_, gx::kE, st);
          gx::route(d_gate_logits_, lb.moe.gate_b, M, d_route_idx_, d_route_w_, st, false);
        });
        const bool sh_d_bf16 = (lb.moe.sh_d.fmt == kda::kDenseNVFP4);
        auto* d_ys_b = reinterpret_cast<__nv_bfloat16*>(d_ys_);
        timed(pf.moe_shared, [&]() {
          kda::LinearBatchItem sh_in[2] = {{lb.moe.sh_g, d_sh_g_, gx::kI}, {lb.moe.sh_u, d_sh_u_, gx::kI}};
          kda::linear_batch_nvf4_in(d_sp_nib_all_, d_sp_sf_all_, M, kH, sh_in, 2, st);
          swiglu_clamp_bf16(d_sh_g_, d_sh_u_, M * gx::kI, d_sh_h_, st);
          if (sh_d_bf16) kda::linear_mat_bf16_out(lb.moe.sh_d, d_sh_h_, M, d_ys_b, kH, st);
          else kda::linear_mat(lb.moe.sh_d, d_sh_h_, M, d_ys_, kH, st);
        });
        timed(pf.moe_routed, [&]() {
          gx::PrefillCfg pcfg;
          pcfg.shared = false; pcfg.up = 2; pcfg.down = 2;
          pcfg.yr_bf16 = d_part_bf16_;
          pcfg.x_nib = d_sp_nib_all_;
          pcfg.x_sf  = d_sp_sf_all_;
          if (sh_d_bf16) {
            gx::moe_prefill_phases(lb.moe.routed, d_sub_in_, d_route_idx_, d_route_w_, M, d_moe_pf_ws_, d_part_, nullptr, st, pcfg,
                                   gx::kPhBucket | gx::kPhUp | gx::kPhDown);
          } else {
            gx::moe_prefill(lb.moe.routed, d_sub_in_, d_route_idx_, d_route_w_, M, d_moe_pf_ws_, d_part_, d_ys_, st, pcfg);
          }
        });
        timed(pf.mlp_ar, [&]() {
          if (sh_d_bf16) {
            const auto cv = gx::ds_moe_combine_view(M);
            comm::moe_combine_rs_fp8_128(ch_, cv.dout8, cv.dout_sc, d_route_idx_, cv.pos_of, d_ys_b, d_sub_in_loc_, M, M_pad, st, 48);
          } else {
            if (M < M_pad) CUDA_CHECK(cudaMemsetAsync(d_part_bf16_ + (size_t)M * kH, 0, (size_t)(M_pad - M) * kH * sizeof(__nv_bfloat16), st));
            comm::reduce_scatter_bulk_fp8_128(ch_, d_part_bf16_, d_sub_in_loc_, (size_t)M_pad * kH, st, 48);
          }
        });
      }
      timed(pf.mhc_compute, [&]() {
        if (L + 1 < kLayers) {
          mhc::post_and_pre_partial_sp_bf16(d_streams_sp_, mhc_st_.post, mhc_st_.comb, d_sub_in_loc_, n_local,
                                            d_mhc_fn_full_ + (size_t)(2 * (L + 1) + 0) * fn_full_elems, mhc_st_.partial,
                                            nullptr, 1, 0, st);
        } else {
          mhc::post_update_sp_bf16(d_streams_sp_, mhc_st_.post, mhc_st_.comb, d_sub_in_loc_, n_local, st);
        }
      });
    }
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
    return pf;
  }

  const int c0 = ch_.rank * kH, c1 = c0 + kH;
  timed(pf.mhc_compute, [&]() { mhc::embed_broadcast(embed_tokens_, d_tokens, M, mhc_st_.streams, st); });
  for (int L = 0; L < kLayers; ++L) {
    const auto& lb = layers_[L];
    timed(pf.mhc_compute, [&]() { mhc::pre_partial(mhc_st_.streams, M, lb.hc_attn.fn, c0, c1, mhc_st_.partial, st); });
    timed(pf.mhc_ar,      [&]() { allreduce_f32_any(mhc_st_.partial, (size_t)M * mhc::kPartialStride, st); });
    timed(pf.mhc_compute, [&]() { mhc::pre_finish_norm(mhc_st_.partial, mhc_st_.streams, lb.hc_attn, M, mhc_st_.pre, mhc_st_.post, mhc_st_.comb, d_sub_in_, st); });
    if (!lb.is_dsa) {
      if (is_prefill) timed(pf.kda, [&]() { kda::prefill(lb.kda, kda_st_, lb.sub_idx, 0, kda_sc_, d_sub_in_, M, d_part_, st); });
      else timed(pf.kda, [&]() { kda::decode(lb.kda, kda_st_, lb.sub_idx, kda_sc_, d_sub_in_, d_slot, M, d_part_, st); });
    } else {
      timed(pf.dsa, [&]() { dsa::forward(lb.dsa, dsa_pool_, lb.sub_idx, dsa_sc_, d_sub_in_, d_pos, d_slot, M, d_part_, st, max_ctx_hint); });
    }
    timed(pf.attn_ar, [&]() {
      cast_f32_to_bf16(d_part_, d_part_bf16_, (size_t)M * kH, st);
      if (M <= kMaxRows && (size_t)M * kH * 2 <= ch_.cap) comm::allreduce_bf16(ch_, d_part_bf16_, d_part_bf16_, (size_t)M * kH, st);
      else comm::allreduce_bulk_bf16(ch_, d_part_bf16_, d_part_bf16_, (size_t)M * kH, st);
    });
    timed(pf.mhc_compute, [&]() { mhc::post_update_bf16(mhc_st_.streams, mhc_st_.post, mhc_st_.comb, d_part_bf16_, M, st); });

    timed(pf.mhc_compute, [&]() { mhc::pre_partial(mhc_st_.streams, M, lb.hc_ffn.fn, c0, c1, mhc_st_.partial, st); });
    timed(pf.mhc_ar,      [&]() { allreduce_f32_any(mhc_st_.partial, (size_t)M * mhc::kPartialStride, st); });
    timed(pf.mhc_compute, [&]() { mhc::pre_finish_norm(mhc_st_.partial, mhc_st_.streams, lb.hc_ffn, M, mhc_st_.pre, mhc_st_.post, mhc_st_.comb, d_sub_in_, st); });
    if (lb.is_dense) {
      timed(pf.dense_mlp, [&]() { dense_nvfp4_mlp(lb.dense, d_sub_in_, M, d_dense_h_, d_part_, st); });
    } else {
      timed(pf.moe_route, [&]() {
        kda::linear_mat(lb.moe.gate_w, d_sub_in_, M, d_gate_logits_, gx::kE, st);
        if (M > gx::kMaxRows) gx::route(d_gate_logits_, lb.moe.gate_b, M, d_route_idx_, d_route_w_, st, false);
      });
      timed(pf.moe_shared, [&]() {
        kda::LinearBatchItem sh_in[2] = {{lb.moe.sh_g, d_sh_g_, gx::kI}, {lb.moe.sh_u, d_sh_u_, gx::kI}};
        kda::linear_batch(d_sub_in_, M, kH, sh_in, 2, st);
        swiglu_clamp_bf16(d_sh_g_, d_sh_u_, M * gx::kI, d_sh_h_, st);
        kda::linear_mat(lb.moe.sh_d, d_sh_h_, M, d_ys_, kH, st);
      });
      timed(pf.moe_routed, [&]() {
        if (M <= gx::kMaxRows) {
          gx::DecodeCfg dcfg;
          dcfg.up = 0; dcfg.down = 4; dcfg.pdl = true; dcfg.dyn = true; dcfg.xpf = true; dcfg.ysum = true;
          dcfg.logits = d_gate_logits_; dcfg.bias = lb.moe.gate_b;
          gx::moe_decode(lb.moe.routed, d_sub_in_, nullptr, nullptr, M, d_moe_dec_ws_, d_part_, d_ys_, st, dcfg);
        } else {
          gx::PrefillCfg pcfg;
          pcfg.shared = false; pcfg.up = 2; pcfg.down = 2;
          gx::moe_prefill(lb.moe.routed, d_sub_in_, d_route_idx_, d_route_w_, M, d_moe_pf_ws_, d_part_, nullptr, st, pcfg);
          add_f32_inplace(d_part_, d_ys_, M * kH, st);
        }
      });
    }
    timed(pf.mlp_ar, [&]() {
      cast_f32_to_bf16(d_part_, d_part_bf16_, (size_t)M * kH, st);
      if (M <= kMaxRows && (size_t)M * kH * 2 <= ch_.cap) comm::allreduce_bf16(ch_, d_part_bf16_, d_part_bf16_, (size_t)M * kH, st);
      else comm::allreduce_bulk_bf16(ch_, d_part_bf16_, d_part_bf16_, (size_t)M * kH, st);
    });
    timed(pf.mhc_compute, [&]() { mhc::post_update_bf16(mhc_st_.streams, mhc_st_.post, mhc_st_.comb, d_part_bf16_, M, st); });
  }
  if (!is_prefill) {
    timed(pf.lm_head, [&]() {
      mhc::final_collapse_norm(mhc_st_.streams, final_norm_, M, d_final_in_, st);
      kda::linear_mat(lm_head_, d_final_in_, M, d_logits_, kVocabPart, st);
      sample_distributed(ch_, d_logits_, M, ch_.rank, sp, d_pick_loc_, d_pick_all_, d_sp_ws_, d_topp_ws_, d_out_toks, st);
    });
  }
  CUDA_CHECK(cudaEventDestroy(e0));
  CUDA_CHECK(cudaEventDestroy(e1));
  return pf;
}

static int graph_ctx_bucket(int h) {
  if (h <= 0) return 0;
  if (h <= 2048) return 2048;
  if (h <= 16384) return 16384;
  if (h <= 65536) return 65536;
  if (h <= 262144) return 262144;
  return 1048576;
}

void Model::run_forward_graphed(const int32_t* d_tokens, const int* d_pos, const int* d_slot, int M,
                                int max_ctx_hint, __nv_bfloat16* d_taps, bool is_verify, cudaStream_t st) {
  static const bool no_graph = (std::getenv("GLM53F_NO_GRAPH") && std::getenv("GLM53F_NO_GRAPH")[0] == '1');
  kda::SpecBuf* spec = is_verify ? &kda_spec_ : nullptr;
  if (no_graph || st == nullptr || M <= 0 || M > kMaxRows) {
    mhc::embed_broadcast(embed_tokens_, d_tokens, M, mhc_st_.streams, st);
    run_layers(M, d_pos, d_slot, false, 0, max_ctx_hint, d_taps, st, spec);
    mhc::final_collapse_norm(mhc_st_.streams, final_norm_, M, d_final_in_, st);
    kda::linear_mat(lm_head_, d_final_in_, M, d_logits_, kVocabPart, st);
    return;
  }
  const int cb = graph_ctx_bucket(max_ctx_hint);
  for (const auto& g : fwd_graphs_) {
    if (g.M == M && g.ctx_bucket == cb && g.is_verify == is_verify &&
        g.tok == d_tokens && g.pos == d_pos && g.slot == d_slot && g.taps == d_taps) {
      CUDA_CHECK(cudaGraphLaunch(g.exec, st));
      return;
    }
  }
  // Keep graph cache bounded (max 32 graphs)
  if (fwd_graphs_.size() >= 32) {
    cudaGraphExecDestroy(fwd_graphs_.front().exec);
    fwd_graphs_.erase(fwd_graphs_.begin());
  }
  cudaGraph_t graph = nullptr;
  CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
  mhc::embed_broadcast(embed_tokens_, d_tokens, M, mhc_st_.streams, st);
  run_layers(M, d_pos, d_slot, false, 0, cb, d_taps, st, spec);
  mhc::final_collapse_norm(mhc_st_.streams, final_norm_, M, d_final_in_, st);
  kda::linear_mat(lm_head_, d_final_in_, M, d_logits_, kVocabPart, st);
  CUDA_CHECK(cudaStreamEndCapture(st, &graph));
  cudaGraphExec_t exec = nullptr;
  CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  CUDA_CHECK(cudaGraphDestroy(graph));
  FwdGraphEntry e;
  e.M = M;
  e.ctx_bucket = cb;
  e.is_verify = is_verify;
  e.tok = d_tokens;
  e.pos = d_pos;
  e.slot = d_slot;
  e.taps = d_taps;
  e.exec = exec;
  fwd_graphs_.push_back(e);
  CUDA_CHECK(cudaGraphLaunch(exec, st));
}

void Model::step(const int32_t* d_tokens, const int* d_pos, const int* d_slot, int M,
                 const Sampling& sp, int32_t* d_out_toks, cudaStream_t st,
                 int max_ctx_hint, __nv_bfloat16* d_taps) {
  run_forward_graphed(d_tokens, d_pos, d_slot, M, max_ctx_hint, d_taps, false, st);
  sample_distributed(ch_, d_logits_, M, ch_.rank, sp, d_pick_loc_, d_pick_all_, d_sp_ws_, d_topp_ws_, d_out_toks, st);
}

void Model::step_batch(const int32_t* d_tokens, const int* d_pos, const int* d_slot, int M,
                       const Sampling* d_rows_sp, bool any_top_p, int32_t* d_out_toks, cudaStream_t st,
                       int max_ctx_hint, __nv_bfloat16* d_taps) {
  run_forward_graphed(d_tokens, d_pos, d_slot, M, max_ctx_hint, d_taps, false, st);
  sample_distributed_rows(ch_, d_logits_, M, ch_.rank, d_rows_sp, any_top_p, d_pick_loc_, d_pick_all_, d_topp_ws_, d_out_toks, st);
}

void Model::step_verify(const int32_t* d_tokens, const int* d_pos, const int* d_slot, int M,
                        const Sampling& sp, int32_t* d_out_toks, cudaStream_t st,
                        int max_ctx_hint, __nv_bfloat16* d_taps,
                        const int32_t* d_drafts, const int32_t* d_cand_ids,
                        const float* d_cand_qprobs) {
  run_forward_graphed(d_tokens, d_pos, d_slot, M, max_ctx_hint, d_taps, true, st);
  if (sp.temperature > 0.f && d_drafts && d_cand_ids && d_cand_qprobs) {
    verify_rejection_distributed(ch_, d_logits_, M, ch_.rank, sp, d_drafts, d_cand_ids, d_cand_qprobs,
                                 d_pick_loc_, d_pick_all_, d_sp_ws_, d_topp_ws_, d_out_toks, st);
  } else {
    sample_distributed(ch_, d_logits_, M, ch_.rank, sp, d_pick_loc_, d_pick_all_, d_sp_ws_, d_topp_ws_, d_out_toks, st);
  }
}

void Model::commit_verify(int slot, int accept_n, int M, cudaStream_t st) {
  kda::commit_spec(kda_st_, slot, kda_spec_, accept_n, M, st);
}

void Model::prefill_chunk(const int32_t* h_tokens, int n, int pos0, int slot,
                          const ImgOverlay* imgs, int n_imgs,
                          bool sample_last, const Sampling& sp, int32_t* d_out_tok,
                          cudaStream_t st, __nv_bfloat16* d_taps_out) {
  std::vector<int> h_pos(n), h_sl(n, slot);
  std::iota(h_pos.begin(), h_pos.end(), pos0);
  CUDA_CHECK(cudaMemcpyAsync(d_tok_buf_, h_tokens, (size_t)n * sizeof(int32_t), cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(d_pos_buf_, h_pos.data(), (size_t)n * sizeof(int), cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(d_slot_buf_, h_sl.data(), (size_t)n * sizeof(int), cudaMemcpyHostToDevice, st));

  const bool use_sp = (n >= 64);
  if (use_sp) {
    const int Q = ((n + 3) / 4 + 3) & ~3;
    const int row0 = ch_.rank * Q;
    const int n_local = std::max(0, std::min(n, row0 + Q) - row0);
    mhc::embed_broadcast_sp_bf16(embed_tokens_, d_tok_buf_ + row0, n_local, d_streams_sp_, st);
    for (int i = 0; i < n_imgs; ++i) {
      const int s0 = std::max(pos0 + row0, imgs[i].pos_start);
      const int s1 = std::min(pos0 + row0 + n_local, imgs[i].pos_start + imgs[i].n_rows);
      if (s0 < s1) {
        mhc::overlay_rows_sp_bf16(imgs[i].d_rows + (size_t)(s0 - imgs[i].pos_start) * kH,
                                  s0 - (pos0 + row0), s1 - s0, d_streams_sp_, st);
      }
    }
    run_layers(n, d_pos_buf_, d_slot_buf_, true, slot, pos0 + n, d_taps_out, st, nullptr);
    if (sample_last) {
      const int owner = (n - 1) / Q;
      const int lrow = (n - 1) - owner * Q;
      if (ch_.rank == owner) {
        mhc::final_collapse_norm_sp_bf16(d_streams_sp_, final_norm_, lrow, d_sub_in_loc_, st);
      }
      comm::allgather(ch_, d_sub_in_loc_, d_final_in_, (size_t)kH * sizeof(__nv_bfloat16), st);
      kda::linear_mat(lm_head_, d_final_in_ + (size_t)owner * kH, 1, d_logits_, kVocabPart, st);
      sample_distributed(ch_, d_logits_, 1, ch_.rank, sp, d_pick_loc_, d_pick_all_, d_sp_ws_, d_topp_ws_, d_out_tok, st);
    }
    return;
  }

  mhc::embed_broadcast(embed_tokens_, d_tok_buf_, n, mhc_st_.streams, st);
  for (int i = 0; i < n_imgs; ++i) {
    const int s0 = std::max(pos0, imgs[i].pos_start);
    const int s1 = std::min(pos0 + n, imgs[i].pos_start + imgs[i].n_rows);
    if (s0 < s1) {
      mhc::overlay_rows(imgs[i].d_rows + (size_t)(s0 - imgs[i].pos_start) * kH,
                        s0 - pos0, s1 - s0, mhc_st_.streams, st);
    }
  }
  run_layers(n, d_pos_buf_, d_slot_buf_, true, slot, pos0 + n, d_taps_out, st, nullptr);
  if (sample_last) {
    mhc::final_collapse_norm(mhc_st_.streams + (size_t)(n - 1) * mhc::kFlat, final_norm_, 1, d_final_in_, st);
    kda::linear_mat(lm_head_, d_final_in_, 1, d_logits_, kVocabPart, st);
    sample_distributed(ch_, d_logits_, 1, ch_.rank, sp, d_pick_loc_, d_pick_all_, d_sp_ws_, d_topp_ws_, d_out_tok, st);
  }
}

void Model::set_slot_pages(int slot, const int* h_pages, int n_pages, cudaStream_t st) {
  if (n_pages <= 0) return;
  int* dst = dsa_pool_.page_table + (size_t)slot * dsa_pool_.max_pages_per_slot;
  CUDA_CHECK(cudaMemcpyAsync(dst, h_pages, (size_t)n_pages * sizeof(int), cudaMemcpyHostToDevice, st));
}

size_t Model::ckpt_bytes() const {
  const size_t kda_s = (size_t)kda::kLayers * kda::kHeads * kda::kDim * kda::kDim * sizeof(float);
  const size_t kda_c = (size_t)kda::kLayers * 3 * kda::kHist * kda::kRankCh * sizeof(float);
  const size_t dsa_r = (size_t)dsa::kLayers * dsa::kRawRing * (2 * dsa::kIdxDim) * sizeof(float);
  return kda_s + kda_c + dsa_r;
}

void Model::save_ckpt(int slot, void* h_buf, cudaStream_t st) const {
  uint8_t* p = static_cast<uint8_t*>(h_buf);
  const size_t s_one = (size_t)kda::kHeads * kda::kDim * kda::kDim * sizeof(float);
  const size_t c_one = (size_t)3 * kda::kHist * kda::kRankCh * sizeof(float);
  const size_t r_one = (size_t)dsa::kRawRing * (2 * dsa::kIdxDim) * sizeof(float);
  for (int i = 0; i < kda::kLayers; ++i) {
    const float* src = kda_st_.S + (size_t)i * kda_st_.s_layer_stride() + (size_t)slot * kda::kHeads * kda::kDim * kda::kDim;
    CUDA_CHECK(cudaMemcpyAsync(p, src, s_one, cudaMemcpyDeviceToHost, st));
    p += s_one;
  }
  for (int i = 0; i < kda::kLayers; ++i) {
    const float* src = kda_st_.conv + (size_t)i * kda_st_.c_layer_stride() + (size_t)slot * 3 * kda::kHist * kda::kRankCh;
    CUDA_CHECK(cudaMemcpyAsync(p, src, c_one, cudaMemcpyDeviceToHost, st));
    p += c_one;
  }
  for (int i = 0; i < dsa::kLayers; ++i) {
    const float* src = dsa_pool_.raw_ring + (size_t)i * dsa_pool_.raw_layer_stride() + (size_t)slot * dsa::kRawRing * (2 * dsa::kIdxDim);
    CUDA_CHECK(cudaMemcpyAsync(p, src, r_one, cudaMemcpyDeviceToHost, st));
    p += r_one;
  }
  CUDA_CHECK(cudaStreamSynchronize(st));
}

void Model::load_ckpt(int slot, const void* h_buf, cudaStream_t st) {
  const uint8_t* p = static_cast<const uint8_t*>(h_buf);
  const size_t s_one = (size_t)kda::kHeads * kda::kDim * kda::kDim * sizeof(float);
  const size_t c_one = (size_t)3 * kda::kHist * kda::kRankCh * sizeof(float);
  const size_t r_one = (size_t)dsa::kRawRing * (2 * dsa::kIdxDim) * sizeof(float);
  for (int i = 0; i < kda::kLayers; ++i) {
    float* dst = kda_st_.S + (size_t)i * kda_st_.s_layer_stride() + (size_t)slot * kda::kHeads * kda::kDim * kda::kDim;
    CUDA_CHECK(cudaMemcpyAsync(dst, p, s_one, cudaMemcpyHostToDevice, st));
    p += s_one;
  }
  for (int i = 0; i < kda::kLayers; ++i) {
    float* dst = kda_st_.conv + (size_t)i * kda_st_.c_layer_stride() + (size_t)slot * 3 * kda::kHist * kda::kRankCh;
    CUDA_CHECK(cudaMemcpyAsync(dst, p, c_one, cudaMemcpyHostToDevice, st));
    p += c_one;
  }
  for (int i = 0; i < dsa::kLayers; ++i) {
    float* dst = dsa_pool_.raw_ring + (size_t)i * dsa_pool_.raw_layer_stride() + (size_t)slot * dsa::kRawRing * (2 * dsa::kIdxDim);
    CUDA_CHECK(cudaMemcpyAsync(dst, p, r_one, cudaMemcpyHostToDevice, st));
    p += r_one;
  }
}

void Model::copy_slot_state(int dst_slot, int src_slot, cudaStream_t st) {
  if (dst_slot == src_slot) return;
  const size_t s_one = (size_t)kda::kHeads * kda::kDim * kda::kDim * sizeof(float);
  const size_t c_one = (size_t)3 * kda::kHist * kda::kRankCh * sizeof(float);
  const size_t r_one = (size_t)dsa::kRawRing * (2 * dsa::kIdxDim) * sizeof(float);
  for (int i = 0; i < kda::kLayers; ++i) {
    CUDA_CHECK(cudaMemcpyAsync(
        kda_st_.S + (size_t)i * kda_st_.s_layer_stride() + (size_t)dst_slot * kda::kHeads * kda::kDim * kda::kDim,
        kda_st_.S + (size_t)i * kda_st_.s_layer_stride() + (size_t)src_slot * kda::kHeads * kda::kDim * kda::kDim,
        s_one, cudaMemcpyDeviceToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(
        kda_st_.conv + (size_t)i * kda_st_.c_layer_stride() + (size_t)dst_slot * 3 * kda::kHist * kda::kRankCh,
        kda_st_.conv + (size_t)i * kda_st_.c_layer_stride() + (size_t)src_slot * 3 * kda::kHist * kda::kRankCh,
        c_one, cudaMemcpyDeviceToDevice, st));
  }
  for (int i = 0; i < dsa::kLayers; ++i) {
    CUDA_CHECK(cudaMemcpyAsync(
        dsa_pool_.raw_ring + (size_t)i * dsa_pool_.raw_layer_stride() + (size_t)dst_slot * dsa::kRawRing * (2 * dsa::kIdxDim),
        dsa_pool_.raw_ring + (size_t)i * dsa_pool_.raw_layer_stride() + (size_t)src_slot * dsa::kRawRing * (2 * dsa::kIdxDim),
        r_one, cudaMemcpyDeviceToDevice, st));
  }
}

void Model::prefill(const int32_t* h_tokens, int T, int pos0, int slot,
                    const Sampling& sp, int32_t* h_next_tok, cudaStream_t st,
                    __nv_bfloat16* d_tail_taps, int max_tail_taps, int* out_tail_n) {
  const int chunk = opt_.max_prefill_chunk;
  const int tail_n = (d_tail_taps && max_tail_taps > 0) ? std::min(T, max_tail_taps) : 0;
  const int tail_start = T - tail_n;
  if (out_tail_n) *out_tail_n = tail_n;

  for (int off = 0; off < T; off += chunk) {
    const int n = std::min(chunk, T - off);
    const bool is_last = (off + n >= T);
    const bool need_taps = (tail_n > 0) && (off + n > tail_start);
    prefill_chunk(h_tokens + off, n, pos0 + off, slot, nullptr, 0, is_last, sp, d_out_buf_, st,
                  need_taps ? d_pf_taps_ : nullptr);
    if (need_taps) {
      const int c0 = std::max(0, tail_start - off);
      const int cnt = n - c0;
      const int dst_row = (off + c0) - tail_start;
      CUDA_CHECK(cudaMemcpyAsync(
          d_tail_taps + (size_t)dst_row * 5 * kH,
          d_pf_taps_ + (size_t)c0 * 5 * kH,
          (size_t)cnt * 5 * kH * sizeof(__nv_bfloat16),
          cudaMemcpyDeviceToDevice, st));
    }
    if (is_last) {
      CUDA_CHECK(cudaMemcpyAsync(h_next_tok, d_out_buf_, sizeof(int32_t), cudaMemcpyDeviceToHost, st));
      CUDA_CHECK(cudaStreamSynchronize(st));
    }
  }
}

}  // namespace glm53f
