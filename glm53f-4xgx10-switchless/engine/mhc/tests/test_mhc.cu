#include "mhc/mhc.h"
#include "common/check.h"
#include "weights/safetensors.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using namespace mhc;

static inline float bf2f(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; std::memcpy(&f, &u, 4); return f; }
static inline uint16_t f2bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); u += 0x7FFFu + ((u >> 16) & 1u); return (uint16_t)(u >> 16); }

static std::vector<uint16_t> read_bf16(const dsw::Checkpoint& ck, const std::string& name) {
  const auto& t = ck.at(name);
  std::vector<uint16_t> out(t.bytes / 2);
  std::ifstream ifs(ck.shards[t.shard], std::ios::binary);
  ifs.seekg((std::streamoff)t.offset);
  ifs.read(reinterpret_cast<char*>(out.data()), (std::streamsize)t.bytes);
  return out;
}

int main() {
  const std::string ckpt = "/srv/spark-llm/models/glm53-flash-nvfp4-nvidia";
  dsw::Checkpoint ck = dsw::Checkpoint::open(ckpt);
  auto fn   = read_bf16(ck, "model.language_model.layers.0.hc_attn_fn");
  auto base_bf = read_bf16(ck, "model.language_model.layers.0.hc_attn_base");
  auto scale_bf = read_bf16(ck, "model.language_model.layers.0.hc_attn_scale");
  auto norm = read_bf16(ck, "model.language_model.layers.0.input_layernorm.weight");

  std::vector<float> base(24), scale(3);
  for (int i = 0; i < 24; ++i) base[i] = bf2f(base_bf[i]);
  for (int i = 0; i < 3; ++i) scale[i] = bf2f(scale_bf[i]);

  const int M = 8;
  std::mt19937 rng(123);
  std::normal_distribution<float> nd(0.f, 0.7f);
  std::vector<float> h_streams((size_t)M * kFlat), h_y((size_t)M * kH);
  for (auto& v : h_streams) v = nd(rng);
  for (auto& v : h_y) v = nd(rng);

  // Exact FP64 CPU reference
  std::vector<double> ref_in((size_t)M * kH), ref_streams((size_t)M * kFlat);
  for (int m = 0; m < M; ++m) {
    double sq = 0.0;
    for (int c = 0; c < kFlat; ++c) { double v = h_streams[(size_t)m * kFlat + c]; sq += v * v; }
    double inv = 1.0 / std::sqrt(sq / kFlat + (double)kRmsEps);
    double mix[24];
    for (int o = 0; o < 24; ++o) {
      double s = 0.0;
      for (int c = 0; c < kFlat; ++c) s += (double)h_streams[(size_t)m * kFlat + c] * (double)bf2f(fn[(size_t)o * kFlat + c]);
      mix[o] = s * inv;
    }
    auto dsig = [](double v) { return 1.0 / (1.0 + std::exp(-v)); };
    double pre[4], post[4], comb[16];
    for (int i = 0; i < 4; ++i) {
      pre[i] = dsig(mix[i] * scale[0] + base[i]) + (double)kHcEps;
      post[i] = 2.0 * dsig(mix[4 + i] * scale[1] + base[4 + i]);
      double mx = -1e30, rs = 0.0;
      for (int j = 0; j < 4; ++j) { comb[4 * i + j] = mix[8 + 4 * i + j] * scale[2] + base[8 + 4 * i + j]; mx = std::max(mx, comb[4 * i + j]); }
      for (int j = 0; j < 4; ++j) { comb[4 * i + j] = std::exp(comb[4 * i + j] - mx); rs += comb[4 * i + j]; }
      for (int j = 0; j < 4; ++j) comb[4 * i + j] = comb[4 * i + j] / rs + (double)kHcEps;
    }
    for (int it = 0; it < kSinkhornIters; ++it) {
      if (it > 0) for (int i = 0; i < 4; ++i) {
        double rs = 0.0; for (int j = 0; j < 4; ++j) rs += comb[4 * i + j];
        for (int j = 0; j < 4; ++j) comb[4 * i + j] /= (rs + (double)kHcEps);
      }
      for (int j = 0; j < 4; ++j) {
        double cs = 0.0; for (int i = 0; i < 4; ++i) cs += comb[4 * i + j];
        for (int i = 0; i < 4; ++i) comb[4 * i + j] /= (cs + (double)kHcEps);
      }
    }
    double rsq = 0.0;
    std::vector<double> tmp(kH);
    for (int h = 0; h < kH; ++h) {
      double v = 0.0;
      for (int s = 0; s < 4; ++s) v += pre[s] * h_streams[(size_t)m * kFlat + s * kH + h];
      tmp[h] = v; rsq += v * v;
    }
    double rinv = 1.0 / std::sqrt(rsq / kH + (double)kRmsEps);
    for (int h = 0; h < kH; ++h)
      ref_in[(size_t)m * kH + h] = (double)bf2f(f2bf((float)(tmp[h] * rinv * (double)bf2f(norm[h]))));
    for (int dst = 0; dst < 4; ++dst)
      for (int h = 0; h < kH; ++h) {
        double mv = 0.0;
        for (int src = 0; src < 4; ++src) mv += comb[src * 4 + dst] * h_streams[(size_t)m * kFlat + src * kH + h];
        ref_streams[(size_t)m * kFlat + dst * kH + h] = mv + post[dst] * h_y[(size_t)m * kH + h];
      }
  }

  // GPU test: split into 4 TP slices and sum partials to also verify TP=4 slice exactness!
  State st; alloc_state(st, M);
  CUDA_CHECK(cudaMemcpy(st.streams, h_streams.data(), h_streams.size() * 4, cudaMemcpyHostToDevice));
  float *d_base, *d_scale, *d_y, *d_p[4];
  __nv_bfloat16 *d_fn_slice[4], *d_norm, *d_in;
  CUDA_CHECK(cudaMalloc(&d_base, 24 * 4)); CUDA_CHECK(cudaMemcpy(d_base, base.data(), 24 * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMalloc(&d_scale, 3 * 4)); CUDA_CHECK(cudaMemcpy(d_scale, scale.data(), 3 * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMalloc(&d_norm, kH * 2)); CUDA_CHECK(cudaMemcpy(d_norm, norm.data(), kH * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMalloc(&d_y, h_y.size() * 4)); CUDA_CHECK(cudaMemcpy(d_y, h_y.data(), h_y.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMalloc(&d_in, (size_t)M * kH * 2));
  std::vector<float> psum((size_t)M * kPartialStride, 0.f);
  for (int r = 0; r < 4; ++r) {
    std::vector<uint16_t> sl(24 * 4096);
    for (int o = 0; o < 24; ++o) std::memcpy(&sl[o * 4096], &fn[(size_t)o * kFlat + r * 4096], 4096 * 2);
    CUDA_CHECK(cudaMalloc(&d_fn_slice[r], sl.size() * 2));
    CUDA_CHECK(cudaMemcpy(d_fn_slice[r], sl.data(), sl.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_p[r], (size_t)M * kPartialStride * 4));
    pre_partial(st.streams, M, d_fn_slice[r], r * 4096, (r + 1) * 4096, d_p[r], 0);
    std::vector<float> pr((size_t)M * kPartialStride);
    CUDA_CHECK(cudaMemcpy(pr.data(), d_p[r], pr.size() * 4, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < pr.size(); ++i) psum[i] += pr[i];
  }
  CUDA_CHECK(cudaMemcpy(st.partial, psum.data(), psum.size() * 4, cudaMemcpyHostToDevice));
  SublayerW w{nullptr, d_base, d_scale, d_norm};
  pre_finish_norm(st.partial, st.streams, w, M, st.pre, st.post, st.comb, d_in, 0);
  post_update(st.streams, st.post, st.comb, d_y, M, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<uint16_t> got_in((size_t)M * kH);
  std::vector<float> got_streams((size_t)M * kFlat);
  CUDA_CHECK(cudaMemcpy(got_in.data(), d_in, got_in.size() * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(got_streams.data(), st.streams, got_streams.size() * 4, cudaMemcpyDeviceToHost));

  double e_in = 0.0, d_in_n = 0.0, e_st = 0.0, d_st_n = 0.0;
  for (size_t i = 0; i < ref_in.size(); ++i) {
    double g = bf2f(got_in[i]); e_in += (g - ref_in[i]) * (g - ref_in[i]); d_in_n += ref_in[i] * ref_in[i];
  }
  for (size_t i = 0; i < ref_streams.size(); ++i) {
    double g = got_streams[i]; e_st += (g - ref_streams[i]) * (g - ref_streams[i]); d_st_n += ref_streams[i] * ref_streams[i];
  }
  double r_in = std::sqrt(e_in / d_in_n), r_st = std::sqrt(e_st / d_st_n);
  printf("test_mhc (real Layer-0 hc_attn, 4-rank TP-split partials): sublayer_in rel_l2=%.2e, post_streams rel_l2=%.2e\n", r_in, r_st);
  if (r_in > 1e-4 || r_st > 1e-5) { fprintf(stderr, "FAIL!\n"); return 1; }
  printf("test_mhc PASS\n");
  return 0;
}
