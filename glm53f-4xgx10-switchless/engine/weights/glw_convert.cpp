// Multithreaded C++20 converter: NVIDIA GLM-5.3-Flash-NVFP4 safetensors -> 4x TP=4 rank<r>.glw files
// Also supports --verify to read back and byte-verify NVFP4/BF16 tensors against the source safetensors.
#include "weights/glw.h"
#include "weights/safetensors.h"
#include "experts/layout.h"
#include "kda/kda.h"
#include "attn/attn.h"
#include "mhc/mhc.h"

#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <omp.h>
#include <string>
#include <vector>

using namespace glw;

static inline uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) & ~(a - 1); }

static std::vector<uint8_t> read_raw(const dsw::Checkpoint& ck, const std::string& name) {
  const auto& t = ck.at(name);
  std::vector<uint8_t> buf(t.bytes);
  int fd = ::open(ck.shards[t.shard].c_str(), O_RDONLY);
  if (fd < 0) { fprintf(stderr, "open %s failed\n", ck.shards[t.shard].c_str()); std::abort(); }
  size_t done = 0;
  while (done < t.bytes) {
    ssize_t n = ::pread(fd, buf.data() + done, t.bytes - done, (off_t)(t.offset + done));
    if (n <= 0) { fprintf(stderr, "pread %s failed\n", name.c_str()); std::abort(); }
    done += (size_t)n;
  }
  ::close(fd);
  return buf;
}

static float read_scalar_f32(const dsw::Checkpoint& ck, const std::string& name) {
  auto b = read_raw(ck, name);
  float v = 0.f;
  std::memcpy(&v, b.data(), 4);
  return v;
}

static std::vector<uint16_t> slice_rows_bf16(const std::vector<uint8_t>& raw, int r0, int nr, int cols) {
  const uint16_t* src = reinterpret_cast<const uint16_t*>(raw.data());
  std::vector<uint16_t> out((size_t)nr * cols);
  std::memcpy(out.data(), src + (size_t)r0 * cols, out.size() * 2);
  return out;
}

static std::vector<uint16_t> slice_cols_bf16(const std::vector<uint8_t>& raw, int rows, int full_cols, int c0, int nc) {
  const uint16_t* src = reinterpret_cast<const uint16_t*>(raw.data());
  std::vector<uint16_t> out((size_t)rows * nc);
  for (int r = 0; r < rows; ++r)
    std::memcpy(&out[(size_t)r * nc], &src[(size_t)r * full_cols + c0], (size_t)nc * 2);
  return out;
}

static std::vector<float> bf16_to_f32_vec(const std::vector<uint8_t>& raw) {
  const uint16_t* s = reinterpret_cast<const uint16_t*>(raw.data());
  const size_t n = raw.size() / 2;
  std::vector<float> out(n);
  for (size_t i = 0; i < n; ++i) {
    uint32_t u = (uint32_t)s[i] << 16;
    std::memcpy(&out[i], &u, 4);
  }
  return out;
}

struct Writer {
  int fd = -1;
  uint64_t pos = kAlign;
  std::vector<Entry> entries;

  explicit Writer(const std::string& path) {
    fd = ::open(path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (fd < 0) { fprintf(stderr, "cannot create %s\n", path.c_str()); std::abort(); }
    std::vector<uint8_t> z(kAlign, 0);
    if (::pwrite(fd, z.data(), z.size(), 0) != (ssize_t)z.size()) std::abort();
  }

  void add(const std::string& name, const void* data, size_t bytes, TensorFmt fmt, uint32_t rows, uint32_t cols, float s2 = 1.f) {
    if (name.size() >= sizeof(Entry::name)) { fprintf(stderr, "tensor name too long: %s\n", name.c_str()); std::abort(); }
    pos = align_up(pos, kAlign);
    Entry e{};
    std::memcpy(e.name, name.c_str(), name.size());
    e.offset = pos;
    e.bytes = bytes;
    e.fmt = (uint32_t)fmt;
    e.rows = rows;
    e.cols = cols;
    e.scale2 = s2;
    e.crc32 = crc32c_sw(data, bytes);

    const uint8_t* p = static_cast<const uint8_t*>(data);
    size_t done = 0;
    while (done < bytes) {
      const size_t ch = std::min<size_t>(bytes - done, 1ull << 28);
      ssize_t w = ::pwrite(fd, p + done, ch, (off_t)(pos + done));
      if (w <= 0) { fprintf(stderr, "pwrite failed on %s\n", name.c_str()); std::abort(); }
      done += (size_t)w;
    }
    pos += bytes;
    entries.push_back(e);
  }

  void add_linear(const std::string& name, const std::vector<uint16_t>& bf16_rowmajor, int N, int K, int mode) {
    // mode: 0 = BF16T, 1 = FP8_B128, 2 = NVFP4_B16, 3 = FP8_ROW
    if (mode == 0) {
      std::vector<uint8_t> tiled((size_t)N * K * 2);
      kda::pack_bf16_tiled(bf16_rowmajor.data(), N, K, tiled.data());
      add(name, tiled.data(), tiled.size(), kBF16T, N, K);
    } else if (mode == 2) {
      std::vector<uint8_t> q((size_t)(N / 8) * (K / 64) * 288);
      float s2 = 1.0f;
      kda::quant_pack_nvfp4_b16(bf16_rowmajor.data(), N, K, q.data(), &s2);
      add(name, q.data(), q.size(), kNVFP4_B16, N, K, s2);
    } else if (mode == 3) {
      std::vector<uint8_t> q((size_t)N * K);
      std::vector<float> s((size_t)N);
      kda::quant_pack_fp8_row(bf16_rowmajor.data(), N, K, q.data(), s.data());
      add(name, q.data(), q.size(), kFP8_ROW, N, K);
      add(name + ".s", s.data(), s.size() * 4, kF32, N, 1);
    } else {
      std::vector<uint8_t> q((size_t)N * K);
      std::vector<float> s((size_t)(N / 128) * (K / 128));
      kda::quant_pack_fp8_b128(bf16_rowmajor.data(), N, K, q.data(), s.data());
      add(name, q.data(), q.size(), kFP8_B128, N, K);
      add(name + ".s", s.data(), s.size() * 4, kF32, N / 128, K / 128);
    }
  }

  void finish(uint32_t rank, uint32_t nranks, uint32_t dense_fmt) {
    pos = align_up(pos, kAlign);
    const uint64_t toc_off = pos;
    const size_t toc_bytes = entries.size() * sizeof(Entry);
    if (::pwrite(fd, entries.data(), toc_bytes, (off_t)toc_off) != (ssize_t)toc_bytes) std::abort();
    pos += toc_bytes;
    Header h{};
    std::memcpy(h.magic, kMagic, 8);
    h.version = kVersion;
    h.rank = rank;
    h.nranks = nranks;
    h.dense_fmt = dense_fmt;
    h.n_entries = (uint32_t)entries.size();
    h.toc_offset = toc_off;
    h.total_bytes = pos;
    if (::pwrite(fd, &h, sizeof(h), 0) != (ssize_t)sizeof(h)) std::abort();
    ::fsync(fd);
    ::close(fd);
    fd = -1;
  }
};

// Pack a single NVFP4 matrix slice into gx::FmtNVFP4 blocks (8x512 -> 2304 B/block).
// w_rowmajor: [N, K/2] U8 (low nibble = even k); s_rowmajor: [N, K/16] E4M3 U8.
static void pack_nvfp4_slice(const uint8_t* w, const uint8_t* s, int N, int K, uint8_t* dst) {
  gx::pack_nvfp4(w, s, N, K, dst);
}

static void convert_rank(const dsw::Checkpoint& ck, const std::string& out_path, int rank, int dense_mode) {
  // dense_mode: 0 = bf16, 1 = fp8 (KDA+shared FP8_B128, DSA+lm_head BF16),
  //             2 = w4  (KDA+shared+DSA.o NVFP4_B16, DSA q_a/q_b/idx_wq_b + lm_head FP8_ROW)
  const auto t0 = std::chrono::steady_clock::now();
  const char* mname = dense_mode == 2 ? "w4" : (dense_mode == 1 ? "fp8" : "bf16");
  printf("[rank %d] converting -> %s (dense=%s)...\n", rank, out_path.c_str(), mname);
  fflush(stdout);

  Writer wr(out_path);
  constexpr int kTP = 4;
  constexpr int kH = 4096;
  const int kda_m = (dense_mode == 2) ? 2 : dense_mode;
  const int dsa_q_m = (dense_mode == 2) ? 3 : 0;
  const int dsa_o_m = (dense_mode == 2) ? 2 : 0;
  const int lmh_m = (dense_mode == 2) ? 3 : 0;

  // Globals
  {
    auto emb = read_raw(ck, "model.language_model.embed_tokens.weight");
    wr.add("embed_tokens", emb.data(), emb.size(), kBF16, 154880, kH);
    auto fn = read_raw(ck, "model.language_model.norm.weight");
    wr.add("final_norm", fn.data(), fn.size(), kBF16, 1, kH);
    auto lmh = read_raw(ck, "lm_head.weight");
    const int vpart = 154880 / kTP;
    auto lmh_r = slice_rows_bf16(lmh, rank * vpart, vpart, kH);
    wr.add_linear("lm_head", lmh_r, vpart, kH, lmh_m);
  }

  for (int L = 0; L < 45; ++L) {
    const std::string lp = "model.language_model.layers." + std::to_string(L) + ".";
    const std::string p = "L" + std::to_string(L) + ".";

    // mHC + layernorms
    for (const char* sub : {"hc_attn", "hc_ffn"}) {
      auto fn_raw = read_raw(ck, lp + sub + "_fn");
      auto fn_r = slice_cols_bf16(fn_raw, 24, 16384, rank * 4096, 4096);
      wr.add(p + sub + "_fn", fn_r.data(), fn_r.size() * 2, kBF16, 24, 4096);
      auto b_f = bf16_to_f32_vec(read_raw(ck, lp + sub + "_base"));
      auto s_f = bf16_to_f32_vec(read_raw(ck, lp + sub + "_scale"));
      wr.add(p + sub + "_base", b_f.data(), b_f.size() * 4, kF32, 1, 24);
      wr.add(p + sub + "_scale", s_f.data(), s_f.size() * 4, kF32, 1, 3);
    }
    {
      auto n0 = read_raw(ck, lp + "input_layernorm.weight");
      auto n1 = read_raw(ck, lp + "post_attention_layernorm.weight");
      wr.add(p + "in_norm", n0.data(), n0.size(), kBF16, 1, kH);
      wr.add(p + "post_norm", n1.data(), n1.size(), kBF16, 1, kH);
    }

    // Attention: KDA (L % 4 != 3) or NoPE DSA (L % 4 == 3)
    const std::string ap = lp + "self_attn.";
    if (!dsa::is_dsa_layer(L)) {
      const int ch0 = rank * 2048;
      auto q = slice_rows_bf16(read_raw(ck, ap + "q_proj.weight"), ch0, 2048, kH);
      auto k = slice_rows_bf16(read_raw(ck, ap + "k_proj.weight"), ch0, 2048, kH);
      auto v = slice_rows_bf16(read_raw(ck, ap + "v_proj.weight"), ch0, 2048, kH);
      auto o = slice_cols_bf16(read_raw(ck, ap + "o_proj.weight"), kH, 8192, ch0, 2048);
      wr.add_linear(p + "kda.q", q, 2048, kH, kda_m);
      wr.add_linear(p + "kda.k", k, 2048, kH, kda_m);
      wr.add_linear(p + "kda.v", v, 2048, kH, kda_m);
      wr.add_linear(p + "kda.o", o, kH, 2048, kda_m);

      auto fa = slice_rows_bf16(read_raw(ck, ap + "f_a_proj.weight"), 0, 128, kH);
      auto ga = slice_rows_bf16(read_raw(ck, ap + "g_a_proj.weight"), 0, 128, kH);
      auto bp = slice_rows_bf16(read_raw(ck, ap + "b_proj.weight"), rank * 16, 16, kH);
      wr.add_linear(p + "kda.fa", fa, 128, kH, 0);
      wr.add_linear(p + "kda.ga", ga, 128, kH, 0);
      wr.add_linear(p + "kda.b",  bp, 16,  kH, 0);

      auto fb = slice_rows_bf16(read_raw(ck, ap + "f_b_proj.weight"), ch0, 2048, 128);
      auto gb = slice_rows_bf16(read_raw(ck, ap + "g_b_proj.weight"), ch0, 2048, 128);
      wr.add(p + "kda.fb", fb.data(), fb.size() * 2, kBF16, 2048, 128);
      wr.add(p + "kda.gb", gb.data(), gb.size() * 2, kBF16, 2048, 128);

      for (auto [kname, outn] : std::vector<std::pair<const char*, const char*>>{
               {"q_conv1d.weight", "cq"}, {"k_conv1d.weight", "ck"}, {"v_conv1d.weight", "cv"}}) {
        auto raw = read_raw(ck, ap + kname);
        const float* fp = reinterpret_cast<const float*>(raw.data());
        wr.add(p + "kda." + outn, fp + (size_t)ch0 * 4, (size_t)2048 * 4 * 4, kF32, 2048, 4);
      }
      {
        auto al = read_raw(ck, ap + "A_log");
        wr.add(p + "kda.A_log", al.data() + rank * 16 * 4, 16 * 4, kF32, 1, 16);
        auto dt = read_raw(ck, ap + "dt_bias");
        wr.add(p + "kda.dt_bias", dt.data() + ch0 * 4, 2048 * 4, kF32, 1, 2048);
        auto on = read_raw(ck, ap + "o_norm.weight");
        wr.add(p + "kda.o_norm", on.data(), on.size(), kBF16, 1, 128);
      }
    } else {
      // DSA stays 100% BF16 (only ~0.95 GB/rank across all 11 layers, exact attention fidelity!)
      auto qa = slice_rows_bf16(read_raw(ck, ap + "q_a_proj.weight"), 0, 1536, kH);
      auto kva = slice_rows_bf16(read_raw(ck, ap + "kv_a_proj_with_mqa.weight"), 0, 512, kH);
      auto qb = slice_rows_bf16(read_raw(ck, ap + "q_b_proj.weight"), rank * 4096, 4096, 1536);
      auto op = slice_cols_bf16(read_raw(ck, ap + "o_proj.weight"), kH, 16384, rank * 4096, 4096);
      wr.add_linear(p + "dsa.q_a", qa, 1536, kH, dsa_q_m);
      wr.add_linear(p + "dsa.kv_a", kva, 512, kH, 0);
      wr.add_linear(p + "dsa.q_b", qb, 4096, 1536, dsa_q_m);
      wr.add_linear(p + "dsa.o", op, kH, 4096, dsa_o_m);

      auto qan = read_raw(ck, ap + "q_a_layernorm.weight");
      auto kvan = read_raw(ck, ap + "kv_a_layernorm.weight");
      wr.add(p + "dsa.q_a_norm", qan.data(), qan.size(), kBF16, 1, 1536);
      wr.add(p + "dsa.kv_a_norm", kvan.data(), kvan.size(), kBF16, 1, 512);

      // kv_b_proj [32768, 512] -> rank's 16 heads w_uk [16, 256, 512] + w_uv [16, 256, 512]
      auto kvb = read_raw(ck, ap + "kv_b_proj.weight");
      const uint16_t* kvbs = reinterpret_cast<const uint16_t*>(kvb.data());
      std::vector<uint16_t> wuk(16 * 256 * 512), wuv(16 * 256 * 512);
      for (int hd = 0; hd < 16; ++hd) {
        const size_t base = (size_t)(rank * 16 + hd) * 512 * 512;
        std::memcpy(&wuk[(size_t)hd * 256 * 512], &kvbs[base], 256 * 512 * 2);
        std::memcpy(&wuv[(size_t)hd * 256 * 512], &kvbs[base + 256 * 512], 256 * 512 * 2);
      }
      wr.add(p + "dsa.w_uk", wuk.data(), wuk.size() * 2, kBF16, 16 * 256, 512);
      wr.add(p + "dsa.w_uv", wuv.data(), wuv.size() * 2, kBF16, 16 * 256, 512);

      // Indexer
      auto iqb = slice_rows_bf16(read_raw(ck, ap + "indexer.wq_b.weight"), 0, 4096, 1536);
      auto iwk = slice_rows_bf16(read_raw(ck, ap + "indexer.wk.weight"), 0, 128, kH);
      auto igt = slice_rows_bf16(read_raw(ck, ap + "indexer.index_kpool_compress_gate"), 0, 128, kH);
      auto iwp = slice_rows_bf16(read_raw(ck, ap + "indexer.weights_proj.weight"), 0, 32, kH);
      wr.add_linear(p + "dsa.idx_wq_b", iqb, 4096, 1536, dsa_q_m);
      wr.add_linear(p + "dsa.idx_wk", iwk, 128, kH, 0);
      wr.add_linear(p + "dsa.idx_gate", igt, 128, kH, 0);
      wr.add_linear(p + "dsa.idx_wproj", iwp, 32, kH, 0);
      auto knw = read_raw(ck, ap + "indexer.k_norm.weight");
      auto knb = read_raw(ck, ap + "indexer.k_norm.bias");
      auto ape = read_raw(ck, ap + "indexer.index_kpool_compress_ape");
      wr.add(p + "dsa.idx_knw", knw.data(), knw.size(), kBF16, 1, 128);
      wr.add(p + "dsa.idx_knb", knb.data(), knb.size(), kBF16, 1, 128);
      wr.add(p + "dsa.idx_ape", ape.data(), ape.size(), kBF16, 4, 128);
    }

    // MLP: Dense NVFP4 (L < 3) or 288-expert NVFP4 MoE + Shared (L >= 3)
    const std::string mp = lp + "mlp.";
    if (L < 3) {
      // gate_proj/up_proj [12288, 4096] -> rows [rank*3072 .. +3072]; down_proj [4096, 12288] -> cols [rank*3072 .. +3072]
      for (const char* nm : {"gate_proj", "up_proj"}) {
        auto w = read_raw(ck, mp + nm + ".weight");        // [12288, 2048] U8
        auto s = read_raw(ck, mp + nm + ".weight_scale");  // [12288, 256] E4M3
        float s2 = read_scalar_f32(ck, mp + nm + ".weight_scale_2");
        const uint8_t* wr0 = w.data() + (size_t)rank * 3072 * (kH / 2);
        const uint8_t* sr0 = s.data() + (size_t)rank * 3072 * (kH / 16);
        std::vector<uint8_t> packed(gx::mat_bytes(gx::kNVFP4, 3072, kH));
        pack_nvfp4_slice(wr0, sr0, 3072, kH, packed.data());
        wr.add(p + "dense." + nm, packed.data(), packed.size(), kNVFP4, 3072, kH, s2);
      }
      {
        auto w = read_raw(ck, mp + "down_proj.weight");        // [4096, 6144] U8
        auto s = read_raw(ck, mp + "down_proj.weight_scale");  // [4096, 768] E4M3
        float s2 = read_scalar_f32(ck, mp + "down_proj.weight_scale_2");
        std::vector<uint8_t> wc((size_t)kH * (3072 / 2)), sc((size_t)kH * (3072 / 16));
        for (int r = 0; r < kH; ++r) {
          std::memcpy(&wc[(size_t)r * 1536], &w[(size_t)r * 6144 + rank * 1536], 1536);
          std::memcpy(&sc[(size_t)r * 192],  &s[(size_t)r * 768  + rank * 192],  192);
        }
        std::vector<uint8_t> packed(gx::mat_bytes(gx::kNVFP4, kH, 3072));
        pack_nvfp4_slice(wc.data(), sc.data(), kH, 3072, packed.data());
        wr.add(p + "dense.down_proj", packed.data(), packed.size(), kNVFP4, kH, 3072, s2);
      }
    } else {
      // Router gate + bias
      auto gw = slice_rows_bf16(read_raw(ck, mp + "gate.weight"), 0, 288, kH);
      auto gb = read_raw(ck, mp + "gate.e_score_correction_bias");
      wr.add_linear(p + "moe.gate_w", gw, 288, kH, 0);
      wr.add(p + "moe.gate_b", gb.data(), gb.size(), kF32, 1, 288);

      // Shared expert (TP=4 split intermediate 2048 -> 512/rank)
      auto sg = slice_rows_bf16(read_raw(ck, mp + "shared_experts.gate_proj.weight"), rank * 512, 512, kH);
      auto su = slice_rows_bf16(read_raw(ck, mp + "shared_experts.up_proj.weight"), rank * 512, 512, kH);
      auto sd = slice_cols_bf16(read_raw(ck, mp + "shared_experts.down_proj.weight"), kH, 2048, rank * 512, 512);
      wr.add_linear(p + "moe.sh_g", sg, 512, kH, kda_m);
      wr.add_linear(p + "moe.sh_u", su, 512, kH, kda_m);
      wr.add_linear(p + "moe.sh_d", sd, kH, 512, kda_m);

      // 288 routed NVFP4 experts -> parallel pack into single layer pool!
      const size_t mb = gx::mat_bytes(gx::kNVFP4, 512, kH);  // 1,179,648 B (same for gate, up, down!)
      std::vector<gx::MatDesc> descs(288 * 3);
      std::vector<uint8_t> pool((size_t)288 * 3 * mb);

      #pragma omp parallel for schedule(dynamic, 4)
      for (int e = 0; e < 288; ++e) {
        const std::string ep = mp + "experts." + std::to_string(e) + ".";
        // 0: gate_proj [2048, 4096] -> rows [rank*512 .. +512]
        // 1: up_proj   [2048, 4096] -> rows [rank*512 .. +512]
        const char* names[2] = {"gate_proj", "up_proj"};
        for (int mi = 0; mi < 2; ++mi) {
          auto w = read_raw(ck, ep + names[mi] + ".weight");
          auto s = read_raw(ck, ep + names[mi] + ".weight_scale");
          float s2 = read_scalar_f32(ck, ep + names[mi] + ".weight_scale_2");
          const size_t off = ((size_t)e * 3 + mi) * mb;
          pack_nvfp4_slice(w.data() + (size_t)rank * 512 * (kH / 2),
                           s.data() + (size_t)rank * 512 * (kH / 16),
                           512, kH, pool.data() + off);
          descs[e * 3 + mi] = gx::make_desc(off, s2, gx::kNVFP4);
        }
        // 2: down_proj [4096, 2048] -> cols [rank*512 .. +512]
        {
          auto w = read_raw(ck, ep + "down_proj.weight");        // [4096, 1024] U8
          auto s = read_raw(ck, ep + "down_proj.weight_scale");  // [4096, 128] E4M3
          float s2 = read_scalar_f32(ck, ep + "down_proj.weight_scale_2");
          std::vector<uint8_t> wc((size_t)kH * 256), sc((size_t)kH * 32);
          for (int r = 0; r < kH; ++r) {
            std::memcpy(&wc[(size_t)r * 256], &w[(size_t)r * 1024 + rank * 256], 256);
            std::memcpy(&sc[(size_t)r * 32],  &s[(size_t)r * 128  + rank * 32],  32);
          }
          const size_t off = ((size_t)e * 3 + 2) * mb;
          pack_nvfp4_slice(wc.data(), sc.data(), kH, 512, pool.data() + off);
          descs[e * 3 + 2] = gx::make_desc(off, s2, gx::kNVFP4);
        }
      }
      wr.add(p + "moe.desc", descs.data(), descs.size() * sizeof(gx::MatDesc), kMatDesc, 288 * 3, 1);
      wr.add(p + "moe.pool", pool.data(), pool.size(), kNVFP4, 288 * 3, (uint32_t)mb);
    }

    if (L % 10 == 0 || L == 44) {
      const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      printf("  [rank %d] layer %2d/44 packed (%.1fs, %.2f GiB written)\n", rank, L, sec, wr.pos / (double)(1ull << 30));
      fflush(stdout);
    }
  }

  wr.finish((uint32_t)rank, kTP, (uint32_t)dense_mode);
  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  printf("[rank %d] DONE: %zu tensors, %.2f GiB in %.1fs\n", rank, wr.entries.size(), wr.pos / (double)(1ull << 30), sec);
}

int main(int argc, char** argv) {
  std::string ckpt = "/srv/spark-llm/models/glm53-flash-nvfp4-nvidia";
  std::string out_dir = "/srv/spark-llm/models/glm53-flash-pico";
  int dense_mode = 2;  // 0=bf16, 1=fp8, 2=w4
  int only_rank = -1;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--ckpt" && i + 1 < argc) ckpt = argv[++i];
    else if (a == "--out" && i + 1 < argc) out_dir = argv[++i];
    else if (a == "--dense" && i + 1 < argc) {
      std::string d = argv[++i];
      dense_mode = (d == "w4") ? 2 : (d == "fp8" ? 1 : 0);
    }
    else if (a == "--rank" && i + 1 < argc) only_rank = std::stoi(argv[++i]);
  }
  std::filesystem::create_directories(out_dir);
  dsw::Checkpoint ck = dsw::Checkpoint::open(ckpt);
  printf("Opened checkpoint %s (%zu tensors across %zu shards)\n", ckpt.c_str(), ck.tensors.size(), ck.shards.size());
  const std::string tag = dense_mode == 2 ? "w4" : (dense_mode == 1 ? "fp8" : "bf16");
  for (int r = 0; r < 4; ++r) {
    if (only_rank >= 0 && r != only_rank) continue;
    convert_rank(ck, out_dir + "/rank" + std::to_string(r) + "." + tag + ".glw", r, dense_mode);
  }
  return 0;
}
