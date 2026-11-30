// Phase 0 KDA Layer-0 micro-benchmark & FP64 reference parity test on real GLM-5.3-Flash weights.
// Loads model.language_model.layers.0.self_attn.* from safetensors, shards to TP=4 rank 0 (16 of 64 heads),
// checks numerical parity (BF16 and FP8_B128) against exact FP64 CPU reference for decode & chunk-64 prefill,
// and benchmarks L2-cold decode (M=1,4,8,16, cycling 34 layer copies) and prefill (M=64,1024,4096).
#include "kda/kda.h"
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

using namespace kda;

static inline float bf16_to_f(uint16_t b) {
  uint32_t u = (uint32_t)b << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
static inline uint16_t f_to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}

static std::vector<uint8_t> read_tensor_raw(const dsw::Checkpoint& ck, const std::string& name) {
  const auto& t = ck.at(name);
  std::vector<uint8_t> buf(t.bytes);
  std::ifstream ifs(ck.shards[t.shard], std::ios::binary);
  if (!ifs) { fprintf(stderr, "open %s failed\n", ck.shards[t.shard].c_str()); std::abort(); }
  ifs.seekg((std::streamoff)t.offset);
  ifs.read(reinterpret_cast<char*>(buf.data()), (std::streamsize)t.bytes);
  if (!ifs) { fprintf(stderr, "read %s failed\n", name.c_str()); std::abort(); }
  return buf;
}

struct HostL0 {
  // Rank 0 shards (heads 0..15 -> channels 0..2047)
  std::vector<uint16_t> q, k, v;     // [2048, 4096]
  std::vector<uint16_t> o;           // [4096, 2048]
  std::vector<uint16_t> fa, ga;      // [128, 4096]
  std::vector<uint16_t> b;           // [16, 4096]
  std::vector<uint16_t> fb, gb;      // [2048, 128]
  std::vector<float> cq, ck, cv;     // [2048, 4]
  std::vector<float> A_log;          // [16]
  std::vector<float> dt_bias;        // [2048]
  std::vector<uint16_t> o_norm;      // [128]
};

static HostL0 load_layer0(const std::string& ckpt_dir) {
  dsw::Checkpoint ck = dsw::Checkpoint::open(ckpt_dir);
  const std::string p = "model.language_model.layers.0.self_attn.";
  auto load_bf16_rows = [&](const std::string& suf, int rows, int cols) {
    auto raw = read_tensor_raw(ck, p + suf);
    std::vector<uint16_t> out((size_t)rows * cols);
    std::memcpy(out.data(), raw.data(), out.size() * 2);
    return out;
  };
  auto load_f32_prefix = [&](const std::string& suf, size_t n) {
    auto raw = read_tensor_raw(ck, p + suf);
    std::vector<float> out(n);
    std::memcpy(out.data(), raw.data(), n * 4);
    return out;
  };
  HostL0 h;
  h.q = load_bf16_rows("q_proj.weight", kRankCh, kH);
  h.k = load_bf16_rows("k_proj.weight", kRankCh, kH);
  h.v = load_bf16_rows("v_proj.weight", kRankCh, kH);
  // o_proj [4096, 8192] -> slice columns [0..2047]
  {
    auto raw = read_tensor_raw(ck, p + "o_proj.weight");
    const uint16_t* src = reinterpret_cast<const uint16_t*>(raw.data());
    h.o.resize((size_t)kH * kRankCh);
    for (int r = 0; r < kH; ++r) std::memcpy(&h.o[(size_t)r * kRankCh], &src[(size_t)r * 8192], kRankCh * 2);
  }
  h.fa = load_bf16_rows("f_a_proj.weight", kGateRank, kH);
  h.ga = load_bf16_rows("g_a_proj.weight", kGateRank, kH);
  h.b  = load_bf16_rows("b_proj.weight", kHeads, kH);
  h.fb = load_bf16_rows("f_b_proj.weight", kRankCh, kGateRank);
  h.gb = load_bf16_rows("g_b_proj.weight", kRankCh, kGateRank);
  h.cq = load_f32_prefix("q_conv1d.weight", (size_t)kRankCh * kConv);
  h.ck = load_f32_prefix("k_conv1d.weight", (size_t)kRankCh * kConv);
  h.cv = load_f32_prefix("v_conv1d.weight", (size_t)kRankCh * kConv);
  h.A_log   = load_f32_prefix("A_log", kHeads);
  h.dt_bias = load_f32_prefix("dt_bias", kRankCh);
  h.o_norm  = load_bf16_rows("o_norm.weight", 1, kDim);
  return h;
}

// Exact FP64 token-by-token reference of rank-0 KDA partial output [M, 4096]
static std::vector<double> cpu_ref_kda(const HostL0& h, const std::vector<uint16_t>& x_bf16, int M) {
  auto matmul = [](const std::vector<double>& X, int M, int K, const std::vector<uint16_t>& W, int N) {
    std::vector<double> Y((size_t)M * N, 0.0);
    for (int m = 0; m < M; ++m)
      for (int n = 0; n < N; ++n) {
        double s = 0.0;
        const uint16_t* wr = &W[(size_t)n * K];
        const double* xr = &X[(size_t)m * K];
        for (int k = 0; k < K; ++k) s += xr[k] * (double)bf16_to_f(wr[k]);
        Y[(size_t)m * N + n] = s;
      }
    return Y;
  };
  std::vector<double> X((size_t)M * kH);
  for (size_t i = 0; i < X.size(); ++i) X[i] = (double)bf16_to_f(x_bf16[i]);

  auto qp = matmul(X, M, kH, h.q, kRankCh);
  auto kp = matmul(X, M, kH, h.k, kRankCh);
  auto vp = matmul(X, M, kH, h.v, kRankCh);
  auto fa = matmul(X, M, kH, h.fa, kGateRank);
  auto ga = matmul(X, M, kH, h.ga, kGateRank);
  auto bp = matmul(X, M, kH, h.b, kHeads);

  auto dsilu = [](double v) { return v / (1.0 + std::exp(-v)); };
  auto dsigm = [](double v) { return 1.0 / (1.0 + std::exp(-v)); };

  std::vector<double> qc((size_t)M * kRankCh), kc((size_t)M * kRankCh), vc((size_t)M * kRankCh);
  auto do_conv = [&](const std::vector<double>& src, const std::vector<float>& w, std::vector<double>& dst) {
    for (int m = 0; m < M; ++m)
      for (int c = 0; c < kRankCh; ++c) {
        double acc = 0.0;
        for (int j = 0; j < kConv; ++j) {
          int r = m - 3 + j;
          double xv = r >= 0 ? src[(size_t)r * kRankCh + c] : 0.0;
          acc += xv * (double)w[(size_t)c * kConv + j];
        }
        dst[(size_t)m * kRankCh + c] = dsilu(acc);
      }
  };
  do_conv(qp, h.cq, qc);
  do_conv(kp, h.ck, kc);
  do_conv(vp, h.cv, vc);

  std::vector<double> gl((size_t)M * kRankCh), zg((size_t)M * kRankCh);
  for (int m = 0; m < M; ++m) {
    for (int c = 0; c < kRankCh; ++c) {
      double fs = 0.0, gs = 0.0;
      for (int k = 0; k < kGateRank; ++k) {
        fs += fa[(size_t)m * kGateRank + k] * (double)bf16_to_f(h.fb[(size_t)c * kGateRank + k]);
        gs += ga[(size_t)m * kGateRank + k] * (double)bf16_to_f(h.gb[(size_t)c * kGateRank + k]);
      }
      int hd = c / kDim;
      gl[(size_t)m * kRankCh + c] = (double)kGateLo * dsigm(std::exp((double)h.A_log[hd]) * (fs + (double)h.dt_bias[c]));
      zg[(size_t)m * kRankCh + c] = gs;
    }
  }

  std::vector<double> S((size_t)kHeads * kDim * kDim, 0.0);
  std::vector<double> onormed((size_t)M * kRankCh, 0.0);
  for (int m = 0; m < M; ++m) {
    for (int hd = 0; hd < kHeads; ++hd) {
      double qv[kDim], kv[kDim], vv[kDim], gv[kDim];
      double qss = 0.0, kss = 0.0;
      for (int d = 0; d < kDim; ++d) {
        size_t o = (size_t)m * kRankCh + hd * kDim + d;
        qv[d] = qc[o]; kv[d] = kc[o]; vv[d] = vc[o]; gv[d] = std::exp(gl[o]);
        qss += qv[d] * qv[d]; kss += kv[d] * kv[d];
      }
      double qi = 1.0 / std::sqrt(qss + 1e-6) / std::sqrt(128.0);
      double ki = 1.0 / std::sqrt(kss + 1e-6);
      for (int d = 0; d < kDim; ++d) { qv[d] *= qi; kv[d] *= ki; }
      double beta = dsigm(bp[(size_t)m * kHeads + hd]);
      double* Sh = &S[(size_t)hd * kDim * kDim];
      double sk[kDim] = {};
      for (int k = 0; k < kDim; ++k)
        for (int v = 0; v < kDim; ++v) {
          Sh[k * kDim + v] *= gv[k];
          sk[v] += Sh[k * kDim + v] * kv[k];
        }
      double delta[kDim];
      for (int v = 0; v < kDim; ++v) delta[v] = (vv[v] - sk[v]) * beta;
      double ov[kDim] = {};
      for (int k = 0; k < kDim; ++k)
        for (int v = 0; v < kDim; ++v) {
          Sh[k * kDim + v] += kv[k] * delta[v];
          ov[v] += Sh[k * kDim + v] * qv[k];
        }
      double oss = 0.0;
      for (int v = 0; v < kDim; ++v) oss += ov[v] * ov[v];
      double rms = 1.0 / std::sqrt(oss / kDim + 1e-5);
      for (int v = 0; v < kDim; ++v) {
        size_t o = (size_t)m * kRankCh + hd * kDim + v;
        double y = ov[v] * rms * (double)bf16_to_f(h.o_norm[v]) * dsigm(zg[o]);
        onormed[o] = (double)bf16_to_f(f_to_bf16((float)y));
      }
    }
  }
  return matmul(onormed, M, kRankCh, h.o, kH);
}

struct DevL0 {
  LayerW w;
  std::vector<void*> allocs;
  size_t weight_bytes = 0;
  ~DevL0() { for (void* p : allocs) cudaFree(p); }
  template <class T> T* upload(const T* src, size_t n) {
    T* d = nullptr;
    CUDA_CHECK(cudaMalloc(&d, n * sizeof(T)));
    CUDA_CHECK(cudaMemcpy(d, src, n * sizeof(T), cudaMemcpyHostToDevice));
    allocs.push_back(d);
    weight_bytes += n * sizeof(T);
    return d;
  }
  Mat upload_mat(const std::vector<uint16_t>& src, int N, int K, DenseFmt fmt) {
    Mat m; m.N = N; m.K = K; m.fmt = fmt;
    if (fmt == kDenseBF16) {
      std::vector<uint8_t> buf((size_t)N * K * 2);
      pack_bf16_tiled(src.data(), N, K, buf.data());
      m.w = upload(buf.data(), buf.size());
    } else {
      std::vector<uint8_t> q((size_t)N * K);
      std::vector<float> s((size_t)(N / 128) * (K / 128));
      quant_pack_fp8_b128(src.data(), N, K, q.data(), s.data());
      m.w = upload(q.data(), q.size());
      m.s = upload(s.data(), s.size());
    }
    return m;
  }
};

static void build_dev_l0(const HostL0& h, DenseFmt fmt, DevL0& d) {
  d.w.q  = d.upload_mat(h.q, kRankCh, kH, fmt);
  d.w.k  = d.upload_mat(h.k, kRankCh, kH, fmt);
  d.w.v  = d.upload_mat(h.v, kRankCh, kH, fmt);
  d.w.o  = d.upload_mat(h.o, kH, kRankCh, fmt);
  d.w.fa = d.upload_mat(h.fa, kGateRank, kH, kDenseBF16);
  d.w.ga = d.upload_mat(h.ga, kGateRank, kH, kDenseBF16);
  d.w.b  = d.upload_mat(h.b, kHeads, kH, kDenseBF16);
  d.w.fb = reinterpret_cast<const __nv_bfloat16*>(d.upload(h.fb.data(), h.fb.size()));
  d.w.gb = reinterpret_cast<const __nv_bfloat16*>(d.upload(h.gb.data(), h.gb.size()));
  d.w.conv_q = d.upload(h.cq.data(), h.cq.size());
  d.w.conv_k = d.upload(h.ck.data(), h.ck.size());
  d.w.conv_v = d.upload(h.cv.data(), h.cv.size());
  d.w.A_log  = d.upload(h.A_log.data(), h.A_log.size());
  d.w.dt_bias = d.upload(h.dt_bias.data(), h.dt_bias.size());
  d.w.o_norm = reinterpret_cast<const __nv_bfloat16*>(d.upload(h.o_norm.data(), h.o_norm.size()));
}

static void report_err(const char* tag, const std::vector<double>& ref, const std::vector<float>& got) {
  double num = 0.0, den = 0.0, dot = 0.0, g2 = 0.0, mx = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    double r = ref[i], g = (double)got[i], d = std::abs(r - g);
    num += d * d; den += r * r; dot += r * g; g2 += g * g;
    mx = std::max(mx, d);
  }
  double rel = std::sqrt(num / std::max(den, 1e-30));
  double cos = dot / (std::sqrt(std::max(den, 1e-30)) * std::sqrt(std::max(g2, 1e-30)));
  printf("  [PARITY] %-28s rel_l2=%.6f  cos=%.6f  max_abs=%.6f\n", tag, rel, cos, mx);
}

static double time_graph_ms(int reps, cudaStream_t st, cudaGraphExec_t ge) {
  CUDA_CHECK(cudaGraphLaunch(ge, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));
  std::vector<double> ts;
  for (int r = 0; r < reps; ++r) {
    CUDA_CHECK(cudaEventRecord(e0, st));
    CUDA_CHECK(cudaGraphLaunch(ge, st));
    CUDA_CHECK(cudaEventRecord(e1, st));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    ts.push_back(ms);
  }
  CUDA_CHECK(cudaEventDestroy(e0));
  CUDA_CHECK(cudaEventDestroy(e1));
  std::sort(ts.begin(), ts.end());
  return ts[ts.size() / 2];
}

int main(int argc, char** argv) {
  std::string ckpt = "/srv/spark-llm/models/glm53-flash-nvfp4-nvidia";
  for (int i = 1; i + 1 < argc; ++i)
    if (std::string(argv[i]) == "--ckpt") ckpt = argv[++i];

  printf("Loading Layer 0 KDA weights from %s ...\n", ckpt.c_str());
  HostL0 h = load_layer0(ckpt);

  // Random BF16 inputs for parity
  std::mt19937 rng(42);
  std::normal_distribution<float> nd(0.0f, 0.5f);
  const int M_pf_ref = 128;
  std::vector<uint16_t> x_ref((size_t)M_pf_ref * kH);
  for (auto& v : x_ref) v = f_to_bf16(nd(rng));

  printf("Computing exact FP64 CPU reference (M=1, M=8, M=128)...\n");
  auto ref_m1   = cpu_ref_kda(h, std::vector<uint16_t>(x_ref.begin(), x_ref.begin() + 1 * kH), 1);
  auto ref_m8   = cpu_ref_kda(h, std::vector<uint16_t>(x_ref.begin(), x_ref.begin() + 8 * kH), 8);
  auto ref_m128 = cpu_ref_kda(h, x_ref, M_pf_ref);

  cudaStream_t st;
  CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

  __nv_bfloat16* d_x = nullptr;
  float* d_y = nullptr;
  const int maxM = 4096;
  CUDA_CHECK(cudaMalloc(&d_x, (size_t)maxM * kH * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMalloc(&d_y, (size_t)maxM * kH * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_x, x_ref.data(), x_ref.size() * 2, cudaMemcpyHostToDevice));

  Scratch sc;
  alloc_scratch(sc, maxM);

  for (DenseFmt fmt : {kDenseBF16, kDenseFP8}) {
    const char* fn = fmt == kDenseBF16 ? "BF16" : "FP8_B128";
    printf("\n================ MODE: %s ================\n", fn);

    // 34 copies to bust L2 cache (34 * 70 MB BF16 ~ 2.38 GB; 34 * 37 MB FP8 ~ 1.26 GB)
    // Use 12 copies (~840 MB BF16 / ~440 MB FP8 >> 24 MB L2) for fast upload & cold L2!
    const int ncopies = 12;
    std::vector<DevL0> copies(ncopies);
    for (int i = 0; i < ncopies; ++i) build_dev_l0(h, fmt, copies[i]);
    const double layer_mb = (double)copies[0].weight_bytes / 1e6;
    printf("  Per-rank Layer 0 weight bytes: %.2f MB (34L = %.2f GB/rank)\n", layer_mb, layer_mb * 34.0 / 1e3);

    State state;
    alloc_state(state, ncopies, 1);

    // Parity checks: decode M=1, M=8; prefill M=128
    std::vector<float> got_m1((size_t)1 * kH), got_m8((size_t)8 * kH), got_m128((size_t)M_pf_ref * kH);

    zero_state(state, 0, 0, st);
    decode(copies[0].w, state, 0, sc, d_x, nullptr, 1, d_y, st);
    CUDA_CHECK(cudaMemcpyAsync(got_m1.data(), d_y, got_m1.size() * 4, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    report_err((std::string(fn) + " decode M=1").c_str(), ref_m1, got_m1);

    zero_state(state, 0, 0, st);
    decode(copies[0].w, state, 0, sc, d_x, nullptr, 8, d_y, st);
    CUDA_CHECK(cudaMemcpyAsync(got_m8.data(), d_y, got_m8.size() * 4, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    report_err((std::string(fn) + " decode M=8").c_str(), ref_m8, got_m8);

    zero_state(state, 0, 0, st);
    prefill(copies[0].w, state, 0, 0, sc, d_x, M_pf_ref, d_y, st);
    CUDA_CHECK(cudaMemcpyAsync(got_m128.data(), d_y, got_m128.size() * 4, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    report_err((std::string(fn) + " prefill WY M=128").c_str(), ref_m128, got_m128);

    // Decode benchmarks (L2-cold across ncopies)
    for (int M : {1, 4, 8, 16}) {
      cudaGraph_t gr; cudaGraphExec_t ge;
      CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
      for (int c = 0; c < ncopies; ++c)
        decode(copies[c].w, state, c, sc, d_x, nullptr, M, d_y, st);
      CUDA_CHECK(cudaStreamEndCapture(st, &gr));
      CUDA_CHECK(cudaGraphInstantiate(&ge, gr, 0));
      double ms_all = time_graph_ms(9, st, ge);
      double ms_layer = ms_all / ncopies;
      double total_bytes = copies[0].weight_bytes + 2.0 * (double)kHeads * kDim * kDim * 4.0;
      double gbs = (total_bytes / 1e9) / (ms_layer / 1e3);
      printf("  [DECODE]  %-8s M=%2d : %.3f ms/layer | 34L=%.2f ms | %.1f GB/s\n",
             fn, M, ms_layer, ms_layer * 34.0, gbs);
      CUDA_CHECK(cudaGraphExecDestroy(ge));
      CUDA_CHECK(cudaGraphDestroy(gr));
    }

    // Prefill benchmarks
    for (int T : {64, 1024, 4096}) {
      cudaGraph_t gr; cudaGraphExec_t ge;
      const int nstep = T >= 1024 ? 3 : 6;
      CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
      for (int c = 0; c < nstep; ++c)
        prefill(copies[c % ncopies].w, state, c % ncopies, 0, sc, d_x, T, d_y, st);
      CUDA_CHECK(cudaStreamEndCapture(st, &gr));
      CUDA_CHECK(cudaGraphInstantiate(&ge, gr, 0));
      double ms_all = time_graph_ms(5, st, ge);
      double ms_layer = ms_all / nstep;
      double ms_34 = ms_layer * 34.0;
      double toks_34 = (double)T / (ms_34 / 1e3);
      printf("  [PREFILL] %-8s T=%4d: %.3f ms/layer | 34L=%.2f ms | 34L_only=%.0f tok/s\n",
             fn, T, ms_layer, ms_34, toks_34);
      CUDA_CHECK(cudaGraphExecDestroy(ge));
      CUDA_CHECK(cudaGraphDestroy(gr));
    }

    free_state(state);
  }

  free_scratch(sc);
  cudaFree(d_x);
  cudaFree(d_y);
  cudaStreamDestroy(st);
  return 0;
}
