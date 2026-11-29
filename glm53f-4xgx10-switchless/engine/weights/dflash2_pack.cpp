// Pack DFlash2 BF16 checkpoint (/srv/spark-llm/models/glm53-flash-dflash2-bf582e4e) -> TP=4 dflash2_rank<r>.glw
// Usage: ./dflash2_pack --ckpt <dir> --out <dir> --rank <0..3>
#include "weights/glw.h"
#include "weights/safetensors.h"
#include "kda/kda.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) & ~(a - 1); }

static std::vector<uint16_t> read_bf16(const dsw::Checkpoint& ck, const std::string& name) {
  const auto& t = ck.at(name);
  std::vector<uint16_t> out(t.bytes / 2);
  std::ifstream ifs(ck.shards[t.shard], std::ios::binary);
  ifs.seekg((std::streamoff)t.offset);
  ifs.read(reinterpret_cast<char*>(out.data()), (std::streamsize)t.bytes);
  return out;
}

static std::vector<uint16_t> slice_rows(const std::vector<uint16_t>& src, int cols, int r0, int nr) {
  std::vector<uint16_t> dst((size_t)nr * cols);
  std::memcpy(dst.data(), src.data() + (size_t)r0 * cols, (size_t)nr * cols * 2);
  return dst;
}

static std::vector<uint16_t> slice_cols(const std::vector<uint16_t>& src, int rows, int cols, int c0, int nc) {
  std::vector<uint16_t> dst((size_t)rows * nc);
  for (int r = 0; r < rows; ++r) {
    std::memcpy(dst.data() + (size_t)r * nc, src.data() + (size_t)r * cols + c0, (size_t)nc * 2);
  }
  return dst;
}

struct GlwWriter {
  std::ofstream ofs;
  std::vector<glw::Entry> entries;
  uint64_t cur = glw::kAlign;

  explicit GlwWriter(const std::string& path) : ofs(path, std::ios::binary | std::ios::trunc) {
    if (!ofs) { fprintf(stderr, "Cannot open %s\n", path.c_str()); std::abort(); }
    std::vector<char> z(glw::kAlign, 0);
    ofs.write(z.data(), (std::streamsize)z.size());
  }

  void write_raw(const std::string& name, const void* data, uint64_t bytes, glw::TensorFmt fmt, uint32_t rows, uint32_t cols, float s2 = 1.f) {
    const uint64_t off = align_up(cur, glw::kAlign);
    if (off > cur) {
      std::vector<char> pad(off - cur, 0);
      ofs.write(pad.data(), (std::streamsize)pad.size());
    }
    ofs.write(static_cast<const char*>(data), (std::streamsize)bytes);
    glw::Entry e{};
    std::snprintf(e.name, sizeof(e.name), "%s", name.c_str());
    e.offset = off;
    e.bytes = bytes;
    e.fmt = fmt;
    e.rows = rows;
    e.cols = cols;
    e.scale2 = s2;
    e.crc32 = glw::crc32c_sw(data, bytes);
    entries.push_back(e);
    cur = off + bytes;
  }

  void write_bf16(const std::string& name, const std::vector<uint16_t>& data, uint32_t rows, uint32_t cols) {
    write_raw(name, data.data(), (uint64_t)data.size() * 2, glw::kBF16, rows, cols);
  }

  void write_bf16_tiled(const std::string& name, const std::vector<uint16_t>& data, uint32_t rows, uint32_t cols) {
    std::vector<uint8_t> tiled((size_t)rows * cols * 2);
    kda::pack_bf16_tiled(data.data(), (int)rows, (int)cols, tiled.data());
    write_raw(name, tiled.data(), tiled.size(), glw::kBF16T, rows, cols);
  }

  void write_fp8_b128(const std::string& name, const std::vector<uint16_t>& data, uint32_t rows, uint32_t cols) {
    std::vector<uint8_t> q((size_t)rows * cols);
    std::vector<float> s((size_t)(rows / 128) * (cols / 128));
    kda::quant_pack_fp8_b128(data.data(), (int)rows, (int)cols, q.data(), s.data());
    write_raw(name, q.data(), q.size(), glw::kFP8_B128, rows, cols);
    write_raw(name + ".s", s.data(), s.size() * sizeof(float), glw::kF32, rows / 128, cols / 128);
  }

  void write_nvfp4_b16(const std::string& name, const std::vector<uint16_t>& data, uint32_t rows, uint32_t cols) {
    std::vector<uint8_t> q((size_t)(rows / 8) * (cols / 64) * 288);
    float s2 = 1.f;
    kda::quant_pack_nvfp4_b16(data.data(), (int)rows, (int)cols, q.data(), &s2);
    write_raw(name, q.data(), q.size(), glw::kNVFP4_B16, rows, cols, s2);
  }

  void finish(uint32_t rank) {
    const uint64_t toc_off = align_up(cur, glw::kAlign);
    if (toc_off > cur) {
      std::vector<char> pad(toc_off - cur, 0);
      ofs.write(pad.data(), (std::streamsize)pad.size());
    }
    const uint64_t toc_bytes = entries.size() * sizeof(glw::Entry);
    ofs.write(reinterpret_cast<const char*>(entries.data()), (std::streamsize)toc_bytes);
    glw::Header h{};
    std::memcpy(h.magic, glw::kMagic, 8);
    h.version = glw::kVersion;
    h.rank = rank;
    h.nranks = 4;
    h.dense_fmt = 0;
    h.n_entries = (uint32_t)entries.size();
    h.toc_offset = toc_off;
    h.total_bytes = toc_off + toc_bytes;
    ofs.seekp(0);
    ofs.write(reinterpret_cast<const char*>(&h), sizeof(h));
    ofs.close();
    printf("[rank %u] Wrote DFlash2 GLW: %zu tensors, %.2f MiB\n", rank, entries.size(), h.total_bytes / 1048576.0);
  }
};

int main(int argc, char** argv) {
  std::string ckpt = "/srv/spark-llm/models/glm53-flash-dflash2-bf582e4e";
  std::string out_dir = "/srv/spark-llm/models/glm53-flash-pico";
  int rank = 0;
  int mode = 2;  // 0=bf16, 1=fp8, 2=w4 (NVFP4_B16)
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--ckpt" && i + 1 < argc) ckpt = argv[++i];
    else if (a == "--out" && i + 1 < argc) out_dir = argv[++i];
    else if (a == "--rank" && i + 1 < argc) rank = std::stoi(argv[++i]);
    else if (a == "--bf16") mode = 0;
    else if (a == "--fp8") mode = 1;
    else if (a == "--w4") mode = 2;
  }
  dsw::Checkpoint ck = dsw::Checkpoint::open(ckpt);
  const std::string out_path = out_dir + "/dflash2_rank" + std::to_string(rank) + ".glw";
  GlwWriter w(out_path);
  auto write_mat = [&](const std::string& name, const std::vector<uint16_t>& data, uint32_t rows, uint32_t cols) {
    if (mode == 2 && (rows % 8) == 0 && (cols % 64) == 0) w.write_nvfp4_b16(name, data, rows, cols);
    else if (mode == 1 && (rows % 128) == 0 && (cols % 128) == 0) w.write_fp8_b128(name, data, rows, cols);
    else w.write_bf16_tiled(name, data, rows, cols);
  };

  auto fc = read_bf16(ck, "fc.weight");
  write_mat("fc", slice_cols(fc, 4096, 20480, rank * 5120, 5120), 4096, 5120);
  w.write_bf16("hidden_norm", read_bf16(ck, "hidden_norm.weight"), 1, 4096);
  w.write_bf16("norm", read_bf16(ck, "norm.weight"), 1, 4096);

  w.write_bf16_tiled("sel.hidden_proj", read_bf16(ck, "candidate_selector.hidden_projection.weight"), 256, 4096);
  w.write_bf16("sel.pred_cb", read_bf16(ck, "candidate_selector.predecessor_codebook"), 154880, 256);
  w.write_bf16("sel.succ_cb", read_bf16(ck, "candidate_selector.successor_codebook"), 154880, 256);

  for (int L = 0; L < 5; ++L) {
    const std::string sp = "layers." + std::to_string(L) + ".";
    const std::string dp = "L" + std::to_string(L) + ".";
    w.write_bf16(dp + "in_norm",    read_bf16(ck, sp + "input_layernorm.weight"), 1, 4096);
    w.write_bf16(dp + "post_norm",  read_bf16(ck, sp + "post_attention_layernorm.weight"), 1, 4096);
    w.write_bf16(dp + "aconv.base", read_bf16(ck, sp + "attention_conv.base_kernel"), 4, 4096);
    write_mat(dp + "aconv.proj", read_bf16(ck, sp + "attention_conv.kernel_projection.weight"), 1024, 4096);
    w.write_bf16(dp + "mconv.base", read_bf16(ck, sp + "mlp_conv.base_kernel"), 4, 4096);
    write_mat(dp + "mconv.proj", read_bf16(ck, sp + "mlp_conv.kernel_projection.weight"), 1024, 4096);

    auto q = read_bf16(ck, sp + "self_attn.q_proj.weight");
    auto k = read_bf16(ck, sp + "self_attn.k_proj.weight");
    auto v = read_bf16(ck, sp + "self_attn.v_proj.weight");
    auto o = read_bf16(ck, sp + "self_attn.o_proj.weight");
    write_mat(dp + "q", slice_rows(q, 4096, rank * 1024, 1024), 1024, 4096);
    write_mat(dp + "k", slice_rows(k, 4096, rank * 256,  256),  256,  4096);
    write_mat(dp + "v", slice_rows(v, 4096, rank * 256,  256),  256,  4096);
    write_mat(dp + "o", slice_cols(o, 4096, 4096, rank * 1024, 1024), 4096, 1024);
    w.write_bf16(dp + "q_norm", read_bf16(ck, sp + "self_attn.q_norm.weight"), 1, 128);
    w.write_bf16(dp + "k_norm", read_bf16(ck, sp + "self_attn.k_norm.weight"), 1, 128);

    auto g = read_bf16(ck, sp + "mlp.gate_proj.weight");
    auto u = read_bf16(ck, sp + "mlp.up_proj.weight");
    auto d = read_bf16(ck, sp + "mlp.down_proj.weight");
    write_mat(dp + "gate", slice_rows(g, 4096, rank * 3072, 3072), 3072, 4096);
    write_mat(dp + "up",   slice_rows(u, 4096, rank * 3072, 3072), 3072, 4096);
    write_mat(dp + "down", slice_cols(d, 4096, 12288, rank * 3072, 3072), 4096, 3072);
  }
  w.finish((uint32_t)rank);
  return 0;
}
