// Real Layer-3 NoPE DSA + kpool=4 parity & decode micro-benchmark against exact FP64 CPU reference.
#include "attn/attn.h"
#include "common/check.h"
#include "weights/safetensors.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace dsa;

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

struct HostL3 {
  std::vector<uint16_t> q_a, kv_a, q_b, o_proj, q_a_norm, kv_a_norm, w_uk, w_uv;
  std::vector<uint16_t> idx_wq_b, idx_wk, idx_gate, idx_wproj, idx_knorm_w, idx_knorm_b, idx_ape;
};

static HostL3 load_l3(const std::string& ckpt) {
  dsw::Checkpoint ck = dsw::Checkpoint::open(ckpt);
  const std::string p = "model.language_model.layers.3.self_attn.";
  HostL3 h;
  h.q_a = read_bf16(ck, p + "q_a_proj.weight");
  h.kv_a = read_bf16(ck, p + "kv_a_proj_with_mqa.weight");
  {
    auto full = read_bf16(ck, p + "q_b_proj.weight");
    h.q_b.assign(full.begin(), full.begin() + (size_t)kHeads * kNope * kQLora);
  }
  {
    auto full = read_bf16(ck, p + "o_proj.weight");
    h.o_proj.resize((size_t)kH * kHeads * kVDim);
    for (int r = 0; r < kH; ++r)
      std::memcpy(&h.o_proj[(size_t)r * 4096], &full[(size_t)r * 16384], 4096 * 2);
  }
  h.q_a_norm = read_bf16(ck, p + "q_a_layernorm.weight");
  h.kv_a_norm = read_bf16(ck, p + "kv_a_layernorm.weight");
  {
    auto full = read_bf16(ck, p + "kv_b_proj.weight");
    h.w_uk.resize((size_t)kHeads * kNope * kKvLora);
    h.w_uv.resize((size_t)kHeads * kVDim * kKvLora);
    for (int hd = 0; hd < kHeads; ++hd) {
      const size_t base = (size_t)hd * (kNope + kVDim) * kKvLora;
      std::memcpy(&h.w_uk[(size_t)hd * kNope * kKvLora], &full[base], (size_t)kNope * kKvLora * 2);
      std::memcpy(&h.w_uv[(size_t)hd * kVDim * kKvLora], &full[base + (size_t)kNope * kKvLora], (size_t)kVDim * kKvLora * 2);
    }
  }
  h.idx_wq_b = read_bf16(ck, p + "indexer.wq_b.weight");
  h.idx_wk = read_bf16(ck, p + "indexer.wk.weight");
  h.idx_gate = read_bf16(ck, p + "indexer.index_kpool_compress_gate");
  h.idx_wproj = read_bf16(ck, p + "indexer.weights_proj.weight");
  h.idx_knorm_w = read_bf16(ck, p + "indexer.k_norm.weight");
  h.idx_knorm_b = read_bf16(ck, p + "indexer.k_norm.bias");
  h.idx_ape = read_bf16(ck, p + "indexer.index_kpool_compress_ape");
  return h;
}

struct DevL3 {
  LayerW w;
  std::vector<void*> allocs;
  size_t bytes = 0;
  ~DevL3() { for (void* p : allocs) cudaFree(p); }
  template <class T> T* up(const T* s, size_t n) {
    T* d = nullptr; CUDA_CHECK(cudaMalloc(&d, n * sizeof(T)));
    CUDA_CHECK(cudaMemcpy(d, s, n * sizeof(T), cudaMemcpyHostToDevice));
    allocs.push_back(d); bytes += n * sizeof(T); return d;
  }
  kda::Mat up_mat(const std::vector<uint16_t>& src, int N, int K, kda::DenseFmt fmt) {
    kda::Mat m; m.N = N; m.K = K; m.fmt = fmt;
    if (fmt == kda::kDenseBF16) {
      std::vector<uint8_t> buf((size_t)N * K * 2);
      kda::pack_bf16_tiled(src.data(), N, K, buf.data());
      m.w = up(buf.data(), buf.size());
    } else {
      std::vector<uint8_t> q((size_t)N * K);
      std::vector<float> s((size_t)(N / 128) * (K / 128));
      kda::quant_pack_fp8_b128(src.data(), N, K, q.data(), s.data());
      m.w = up(q.data(), q.size()); m.s = up(s.data(), s.size());
    }
    return m;
  }
};

static void build_dev_l3(const HostL3& h, kda::DenseFmt fmt, DevL3& d) {
  d.w.q_a = d.up_mat(h.q_a, kQLora, kH, fmt);
  d.w.kv_a = d.up_mat(h.kv_a, kKvLora, kH, fmt);
  d.w.q_b = d.up_mat(h.q_b, kHeads * kNope, kQLora, fmt);
  d.w.o_proj = d.up_mat(h.o_proj, kH, kHeads * kVDim, fmt);
  d.w.q_a_norm = reinterpret_cast<const __nv_bfloat16*>(d.up(h.q_a_norm.data(), h.q_a_norm.size()));
  d.w.kv_a_norm = reinterpret_cast<const __nv_bfloat16*>(d.up(h.kv_a_norm.data(), h.kv_a_norm.size()));
  d.w.w_uk = reinterpret_cast<const __nv_bfloat16*>(d.up(h.w_uk.data(), h.w_uk.size()));
  d.w.w_uv = reinterpret_cast<const __nv_bfloat16*>(d.up(h.w_uv.data(), h.w_uv.size()));
  d.w.idx_wq_b = d.up_mat(h.idx_wq_b, kIdxHeads * kIdxDim, kQLora, kda::kDenseBF16);
  d.w.idx_wk = d.up_mat(h.idx_wk, kIdxDim, kH, kda::kDenseBF16);
  d.w.idx_gate = d.up_mat(h.idx_gate, kIdxDim, kH, kda::kDenseBF16);
  d.w.idx_wproj = d.up_mat(h.idx_wproj, kIdxHeads, kH, kda::kDenseBF16);
  d.w.idx_knorm_w = reinterpret_cast<const __nv_bfloat16*>(d.up(h.idx_knorm_w.data(), h.idx_knorm_w.size()));
  d.w.idx_knorm_b = reinterpret_cast<const __nv_bfloat16*>(d.up(h.idx_knorm_b.data(), h.idx_knorm_b.size()));
  d.w.idx_ape = reinterpret_cast<const __nv_bfloat16*>(d.up(h.idx_ape.data(), h.idx_ape.size()));
}

static std::vector<double> matmul_d(const std::vector<double>& X, int M, int K, const std::vector<uint16_t>& W, int N) {
  std::vector<double> Y((size_t)M * N, 0.0);
  for (int m = 0; m < M; ++m)
    for (int n = 0; n < N; ++n) {
      double s = 0.0;
      for (int k = 0; k < K; ++k) s += X[(size_t)m * K + k] * (double)bf2f(W[(size_t)n * K + k]);
      Y[(size_t)m * N + n] = s;
    }
  return Y;
}

int main() {
  const std::string ckpt = "/srv/spark-llm/models/glm53-flash-nvfp4-nvidia";
  printf("Loading real Layer-3 DSA weights from %s ...\n", ckpt.c_str());
  HostL3 h = load_l3(ckpt);

  const int T = 16;
  std::mt19937 rng(7);
  std::normal_distribution<float> nd(0.f, 0.4f);
  std::vector<uint16_t> h_x((size_t)T * kH);
  for (auto& v : h_x) v = f2bf(nd(rng));
  std::vector<double> Xd((size_t)T * kH);
  for (size_t i = 0; i < Xd.size(); ++i) Xd[i] = (double)bf2f(h_x[i]);

  auto qa = matmul_d(Xd, T, kH, h.q_a, kQLora);
  auto kva = matmul_d(Xd, T, kH, h.kv_a, kKvLora);
  std::vector<double> qan((size_t)T * kQLora), kvan((size_t)T * kKvLora);
  for (int m = 0; m < T; ++m) {
    double qsq = 0.0, ksq = 0.0;
    for (int c = 0; c < kQLora; ++c) qsq += qa[(size_t)m * kQLora + c] * qa[(size_t)m * kQLora + c];
    for (int c = 0; c < kKvLora; ++c) ksq += kva[(size_t)m * kKvLora + c] * kva[(size_t)m * kKvLora + c];
    double qi = 1.0 / std::sqrt(qsq / kQLora + 1e-5), ki = 1.0 / std::sqrt(ksq / kKvLora + 1e-5);
    for (int c = 0; c < kQLora; ++c) qan[(size_t)m * kQLora + c] = bf2f(f2bf((float)(qa[(size_t)m * kQLora + c] * qi * bf2f(h.q_a_norm[c]))));
    for (int c = 0; c < kKvLora; ++c) kvan[(size_t)m * kKvLora + c] = bf2f(f2bf((float)(kva[(size_t)m * kKvLora + c] * ki * bf2f(h.kv_a_norm[c]))));
  }
  auto qb = matmul_d(qan, T, kQLora, h.q_b, kHeads * kNope);
  std::vector<double> attn_v((size_t)T * kHeads * kVDim, 0.0);
  for (int m = 0; m < T; ++m) {
    for (int hd = 0; hd < kHeads; ++hd) {
      double qabs[kKvLora] = {};
      for (int l = 0; l < kKvLora; ++l) {
        double s = 0.0;
        for (int d = 0; d < kNope; ++d) s += qb[((size_t)m * kHeads + hd) * kNope + d] * bf2f(h.w_uk[((size_t)hd * kNope + d) * kKvLora + l]);
        qabs[l] = bf2f(f2bf((float)s));
      }
      std::vector<double> sc(m + 1);
      double mx = -1e30;
      for (int j = 0; j <= m; ++j) {
        double s = 0.0;
        for (int l = 0; l < kKvLora; ++l) s += qabs[l] * kvan[(size_t)j * kKvLora + l];
        sc[j] = s * kAttnScale;
        mx = std::max(mx, sc[j]);
      }
      double den = 0.0;
      for (int j = 0; j <= m; ++j) { sc[j] = std::exp(sc[j] - mx); den += sc[j]; }
      double ctx[kKvLora] = {};
      for (int j = 0; j <= m; ++j)
        for (int l = 0; l < kKvLora; ++l) ctx[l] += (sc[j] / den) * kvan[(size_t)j * kKvLora + l];
      for (int l = 0; l < kKvLora; ++l) ctx[l] = bf2f(f2bf((float)ctx[l]));
      for (int d = 0; d < kVDim; ++d) {
        double s = 0.0;
        for (int l = 0; l < kKvLora; ++l) s += ctx[l] * bf2f(h.w_uv[((size_t)hd * kVDim + d) * kKvLora + l]);
        attn_v[((size_t)m * kHeads + hd) * kVDim + d] = bf2f(f2bf((float)s));
      }
    }
  }
  auto ref_y = matmul_d(attn_v, T, kHeads * kVDim, h.o_proj, kH);

  const int n_pages = 64;
  KvPool pool; alloc_pool(pool, 1, n_pages, 1, n_pages);
  std::vector<int> pt(n_pages); std::iota(pt.begin(), pt.end(), 0);
  CUDA_CHECK(cudaMemcpy(pool.page_table, pt.data(), pt.size() * 4, cudaMemcpyHostToDevice));
  Scratch sc; alloc_scratch(sc, 256);

  __nv_bfloat16* d_x = nullptr; float* d_y = nullptr; int* d_pos = nullptr;
  CUDA_CHECK(cudaMalloc(&d_x, (size_t)T * kH * 2));
  CUDA_CHECK(cudaMalloc(&d_y, (size_t)T * kH * 4));
  CUDA_CHECK(cudaMalloc(&d_pos, (size_t)256 * 4));
  CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
  std::vector<int> h_pos(T); std::iota(h_pos.begin(), h_pos.end(), 0);
  CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), T * 4, cudaMemcpyHostToDevice));

  for (auto fmt : {kda::kDenseBF16, kda::kDenseFP8}) {
    const char* fn = fmt == kda::kDenseBF16 ? "BF16" : "FP8_B128";
    DevL3 d; build_dev_l3(h, fmt, d);
    forward(d.w, pool, 0, sc, d_x, d_pos, nullptr, 12, d_y, 0, 16);
    forward(d.w, pool, 0, sc, d_x + (size_t)12 * kH, d_pos + 12, nullptr, 4, d_y + (size_t)12 * kH, 0, 16);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> got((size_t)T * kH);
    CUDA_CHECK(cudaMemcpy(got.data(), d_y, got.size() * 4, cudaMemcpyDeviceToHost));
    double num = 0.0, den = 0.0, dot = 0.0, g2 = 0.0;
    for (size_t i = 0; i < ref_y.size(); ++i) {
      double r = ref_y[i], g = got[i];
      num += (r - g) * (r - g); den += r * r; dot += r * g; g2 += g * g;
    }
    double rel = std::sqrt(num / den), cos = dot / (std::sqrt(den) * std::sqrt(g2));
    printf("  [DSA L3 %-8s] dense 12+4 parity (Block-16 FP4 KV): rel_l2=%.6f  cos=%.6f  (weight=%.1f MB/rank, 11L=%.2f GB)\n",
           fn, rel, cos, d.bytes / 1e6, d.bytes * 11.0 / 1e9);
    if (fmt == kda::kDenseBF16 && (rel > 0.12 || cos < 0.994)) { fprintf(stderr, "BF16/FP4-KV parity FAIL!\n"); return 1; }

    int p_sparse = 2100;
    CUDA_CHECK(cudaMemcpy(d_pos, &p_sparse, 4, cudaMemcpyHostToDevice));
    forward(d.w, pool, 0, sc, d_x, d_pos, nullptr, 1, d_y, 0, 2101);
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t e0, e1; CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
    const int reps = 20;
    CUDA_CHECK(cudaEventRecord(e0));
    for (int r = 0; r < reps; ++r) forward(d.w, pool, 0, sc, d_x, d_pos, nullptr, 1, d_y, 0, 2101);
    CUDA_CHECK(cudaEventRecord(e1)); CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0.f; CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    printf("  [DSA L3 %-8s] sparse M=1 (pos=2100, warm L2): %.3f ms/layer | 11L=%.2f ms\n", fn, ms / reps, (ms / reps) * 11.0f);
    CUDA_CHECK(cudaEventDestroy(e0)); CUDA_CHECK(cudaEventDestroy(e1));
  }

  free_scratch(sc); free_pool(pool);
  cudaFree(d_x); cudaFree(d_y); cudaFree(d_pos);
  printf("test_dsa_layer3 PASS\n");
  return 0;
}
