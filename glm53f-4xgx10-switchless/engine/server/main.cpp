// Production 4-Spark TP=4 ring inference server for GLM-5.3-Flash (glm53f_rank).
// Features: Unix-socket frontend_protocol.h, continuous batching (<=16 slots), paged 1M KV pool,
// KDA+DSA prefix checkpoints (4K-aligned & terminal), --interleave-pct, GLM53F_END_EARLY=1,
// native CUDA DFlash2 drafter (T>=0 coupled Gumbel-max), DSGB10_COPY/GLM53F_COPY + --prediction,
// and multimodal vision embedding injection (4096-dim BF16 spans).
#include "common/frontend_protocol.h"
#include "common/check.h"
#include "model/model.h"
#include "dflash2/dflash2.h"
#include "server/cmd_bus.h"
#include "server/copy.h"

#include <sys/socket.h>
#include <sys/un.h>
#include <sys/stat.h>
#include <signal.h>
#include <unistd.h>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
inline uint64_t now_us() {
  return (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(Clock::now().time_since_epoch()).count();
}

std::atomic<bool> g_stop{false};
void on_sig(int) { g_stop.store(true); }

// ---- Wire commands broadcast from Rank 0 -> Ranks 1..3 ----
enum CmdType : uint32_t {
  kCmdResetSlot = 1,
  kCmdSetPages = 2,
  kCmdCopySlot = 3,
  kCmdSaveCkpt = 4,
  kCmdLoadCkpt = 5,
  kCmdFreeCkpt = 6,
  kCmdPrefillChunk = 7,
  kCmdDFlashIngest = 8,
  kCmdDFlashPropose = 9,
  kCmdStepBatch = 10,
  kCmdStepVerify = 11,
  kCmdCommitVerify = 12,
  kCmdDFlashRound = 13,
  kCmdShutdown = 99,
};

struct RingBus {
  comm::Ring* ring = nullptr;
  int rank = 0;
  static constexpr size_t kEnvBytes = 256;
  static constexpr size_t kInlineMax = kEnvBytes - 4;
  static constexpr size_t kPiece = 65536;
  std::vector<uint8_t> all_env = std::vector<uint8_t>(4 * kEnvBytes);
  std::vector<uint8_t> mine_env = std::vector<uint8_t>(kEnvBytes);
  std::vector<uint8_t> all_chunk = std::vector<uint8_t>(4 * kPiece);
  std::vector<uint8_t> mine_chunk = std::vector<uint8_t>(kPiece);

  void init(comm::Ring* r, int rk) { ring = r; rank = rk; }
  void close_all() {}

  void bcast_send(const void* data, size_t n) {
    const uint32_t len = (uint32_t)n;
    std::memcpy(mine_env.data(), &len, 4);
    const size_t inl = std::min(n, kInlineMax);
    if (inl > 0) std::memcpy(mine_env.data() + 4, data, inl);
    ring->allgather_host(mine_env.data(), all_env.data(), kEnvBytes);
    const uint8_t* p = static_cast<const uint8_t*>(data);
    for (size_t off = inl; off < n; off += kPiece) {
      const size_t c = std::min(kPiece, n - off);
      std::memcpy(mine_chunk.data(), p + off, c);
      ring->allgather_host(mine_chunk.data(), all_chunk.data(), c);
    }
  }

  bool bcast_recv(std::vector<uint8_t>& out) {
    ring->allgather_host(mine_env.data(), all_env.data(), kEnvBytes);
    uint32_t len = 0;
    std::memcpy(&len, all_env.data(), 4);
    out.resize(len);
    const size_t inl = std::min((size_t)len, kInlineMax);
    if (inl > 0) std::memcpy(out.data(), all_env.data() + 4, inl);
    for (size_t off = inl; off < (size_t)len; off += kPiece) {
      const size_t c = std::min(kPiece, (size_t)len - off);
      ring->allgather_host(mine_chunk.data(), all_chunk.data(), c);
      std::memcpy(out.data() + off, all_chunk.data(), c);
    }
    return true;
  }
};

struct BufWriter {
  std::vector<uint8_t> b;
  template <class T>
  void put(const T& v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    b.insert(b.end(), p, p + sizeof(T));
  }
  void put_bytes(const void* p, size_t n) {
    const uint8_t* u = static_cast<const uint8_t*>(p);
    b.insert(b.end(), u, u + n);
  }
};

struct BufReader {
  const uint8_t* p = nullptr;
  size_t n = 0, off = 0;
  template <class T>
  T get() {
    T v{};
    std::memcpy(&v, p + off, sizeof(T));
    off += sizeof(T);
    return v;
  }
  const uint8_t* ptr(size_t bytes) {
    const uint8_t* r = p + off;
    off += bytes;
    return r;
  }
};

// ---- Frontend socket inbox message (rank 0 only) ----
struct FeEvent {
  uint16_t type = 0;
  fe::SubmitHeader sub{};
  std::vector<uint32_t> stop_ids;
  std::vector<int32_t> prompt;
  std::vector<int32_t> prediction;
  std::vector<fe::ImageSpan> img_spans;
  std::vector<uint16_t> img_rows;  // [sum_rows * 4096] BF16
  uint64_t cancel_req_id = 0;
  uint64_t release_session_id = 0;
  uint64_t rx_us = 0;
};

struct FeConn {
  int fd = -1;
  std::mutex wmu;
  std::mutex qmu;
  std::condition_variable qcv;
  std::deque<FeEvent> inbox;
  std::atomic<bool> connected{false};

  bool send_frame(uint16_t type, const void* payload, uint32_t size) {
    std::lock_guard<std::mutex> lk(wmu);
    if (fd < 0) return false;
    fe::FrameHeader fh{size, type, 0};
    if (!srv::write_exact(fd, &fh, sizeof(fh))) return false;
    if (size > 0 && !srv::write_exact(fd, payload, size)) return false;
    return true;
  }

  void send_tokens(uint64_t req_id, const int32_t* ids, int n) {
    if (n <= 0) return;
    BufWriter w;
    fe::TokensHeader th{req_id, (uint32_t)n, 0};
    w.put(th);
    for (int i = 0; i < n; ++i) {
      uint32_t u = (uint32_t)ids[i];
      w.put(u);
    }
    send_frame(fe::kTokens, w.b.data(), (uint32_t)w.b.size());
  }

  void send_done(const fe::DoneHeader& dh, const std::string& err = "") {
    BufWriter w;
    fe::DoneHeader d = dh;
    d.error_len = (uint32_t)err.size();
    w.put(d);
    if (!err.empty()) w.put_bytes(err.data(), err.size());
    send_frame(fe::kDone, w.b.data(), (uint32_t)w.b.size());
  }
};

// Hash token + image-span prefix for checkpoint keying
uint64_t hash_prefix(const int32_t* toks, int n, const std::vector<fe::ImageSpan>& spans) {
  uint64_t h = 0x9E3779B97F4A7C15ULL ^ (uint64_t)n;
  for (int i = 0; i < n; ++i) {
    h ^= (uint64_t)(uint32_t)toks[i];
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 31;
  }
  for (const auto& s : spans) {
    if ((int)s.start < n) {
      h ^= s.hash ^ ((uint64_t)s.start << 32) ^ s.rows;
      h *= 0x94D049BB133111EBULL;
      h ^= h >> 29;
    }
  }
  return h;
}

// Compute longest common prefix respecting image spans (an image token matches only if same span hash & offset!)
int compute_lcp(const std::vector<int32_t>& a, const std::vector<fe::ImageSpan>& sa,
                const std::vector<int32_t>& b, const std::vector<fe::ImageSpan>& sb) {
  const int lim = (int)std::min(a.size(), b.size());
  int i = 0;
  for (; i < lim; ++i) {
    if (a[i] != b[i]) break;
  }
  // Verify image span alignment within [0, i)
  auto span_at = [](const std::vector<fe::ImageSpan>& ss, int pos) -> const fe::ImageSpan* {
    for (const auto& s : ss) if (pos >= (int)s.start && pos < (int)(s.start + s.rows)) return &s;
    return nullptr;
  };
  for (int p = 0; p < i; ++p) {
    if (a[p] == (int32_t)fe::kImageTokenId) {
      const auto* x = span_at(sa, p);
      const auto* y = span_at(sb, p);
      if (!x || !y || x->start != y->start || x->rows != y->rows || x->hash != y->hash) return p;
    }
  }
  return i;
}

// ---- Ref-counted KV page pool (rank 0 manages; ranks 1..3 just update page_table) ----
struct PagePool {
  int total = 0;
  std::vector<int> ref;
  std::vector<int> free_list;

  void init(int n) {
    total = n;
    ref.assign(n, 0);
    free_list.resize(n);
    for (int i = 0; i < n; ++i) free_list[i] = n - 1 - i;
  }
  int free_count() const { return (int)free_list.size(); }
  int alloc_one() {
    if (free_list.empty()) return -1;
    int pg = free_list.back();
    free_list.pop_back();
    ref[pg] = 1;
    return pg;
  }
  void incref(int pg) { if (pg >= 0) ++ref[pg]; }
  void decref(int pg) {
    if (pg >= 0 && --ref[pg] == 0) free_list.push_back(pg);
  }
  void release_vec(std::vector<int>& v) {
    for (int pg : v) decref(pg);
    v.clear();
  }
};

// ---- Host-RAM KDA+DSA Checkpoint entry (mirrored on all 4 ranks by ckpt_id!) ----
struct HostCkpt {
  uint64_t id = 0;
  uint64_t hash = 0;
  int pos = 0;
  std::vector<int32_t> tokens;
  std::vector<fe::ImageSpan> spans;
  std::vector<int> pages;  // ref-counted full pages [0 .. pos/64)
  uint64_t last_used = 0;
};

// ---- Active / Resident GPU Slot (rank 0 view) ----
enum SlotState { kSlotFree = 0, kSlotIdleResident = 1, kSlotPrefilling = 2, kSlotDecoding = 3 };

struct Slot {
  int idx = 0;
  SlotState state = kSlotFree;
  uint64_t session_id = 0;
  uint64_t req_id = 0;
  uint64_t last_touch = 0;

  // Token & image history already committed into GPU KV + KDA state
  std::vector<int32_t> hist_tokens;
  std::vector<fe::ImageSpan> hist_spans;
  std::vector<int> pages;  // physical pages owned by this slot
  int pos = 0;             // next position to write (== hist_tokens.size() when idle/decoding)
  bool dflash_valid = false;
  int dflash_ctx_end = 0;  // last position ingested into DFlash2 KV ring

  // Active request state (when Prefilling or Decoding)
  fe::SubmitHeader sub{};
  std::unordered_set<int32_t> stop_set;
  std::vector<int32_t> prompt;
  std::vector<int32_t> prediction;
  std::vector<fe::ImageSpan> img_spans;
  std::vector<uint16_t> img_rows;
  int pf_pos = 0;          // next prompt index to prefill
  int cached_tokens = 0;
  int completion_tokens = 0;
  int32_t last_tok = 0;    // token to feed next decode step (at position `pos`)
  uint64_t rx_us = 0, pf_start_us = 0, first_tok_us = 0;
  uint64_t rng_seed = 0;

  // Copy-drafting & speculative decoding stats (for draft-meter.py / /metrics)
  srv::CopyCorpus copy_corpus;
  srv::CopySrc copy_src;
  uint64_t draft_steps = 0;
  uint64_t draft_verified = 0;
  uint64_t draft_accepted = 0;
  // Online Adaptive-K per-slot conditional acceptance rates c[0..6] and active draft count
  float ak_c[7] = {0.72f, 0.65f, 0.58f, 0.52f, 0.48f, 0.44f, 0.40f};
  int ak_k = 4;
};

// ---- Local rank execution state (all 4 ranks hold identical model + drafter + ckpt buffers!) ----
struct RankExec {
  glm53f::Model model;
  dflash2::Drafter drafter;
  bool use_dflash2 = false;
  cudaStream_t st = nullptr;
  int max_slots = 16;
  int kv_pages = 16384;
  int max_chunk = 2048;

  // Device buffers for steps / verify / taps / image overlays
  int32_t *d_tok = nullptr, *d_out = nullptr, *d_drafts = nullptr;
  float *d_dprobs = nullptr;
  int *d_pos = nullptr, *d_slot = nullptr;
  glm53f::Sampling *d_rows_sp = nullptr;
  __nv_bfloat16 *d_taps = nullptr;        // [max_chunk, 5, 4096]
  __nv_bfloat16 *d_img_buf = nullptr;
  size_t img_buf_cap = 0;

  // CUDA graphs for M=1 decode and DFlash2 propose / M=8 verify (dense bucket pos < 2048)
  cudaGraph_t gr_dflash = nullptr;
  cudaGraphExec_t ge_dflash = nullptr;
  int dflash_graph_slot = -1;

  // Mirrored host-RAM checkpoints (indexed by ckpt_id)
  std::unordered_map<uint64_t, std::vector<uint8_t>> ckpt_mem;

  void alloc_aux() {
    CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    CUDA_CHECK(cudaMalloc(&d_tok,     glm53f::kMaxRows * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_out,     glm53f::kMaxRows * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_drafts,  dflash2::kDraftSteps * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_dprobs,  dflash2::kDraftSteps * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pos,     glm53f::kMaxRows * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_slot,    glm53f::kMaxRows * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_rows_sp, glm53f::kMaxRows * sizeof(glm53f::Sampling)));
    CUDA_CHECK(cudaMalloc(&d_taps,    (size_t)max_chunk * 5 * glm53f::kH * sizeof(__nv_bfloat16)));
  }

  void ensure_img_buf(size_t bytes) {
    if (bytes <= img_buf_cap) return;
    if (d_img_buf) cudaFree(d_img_buf);
    CUDA_CHECK(cudaMalloc(&d_img_buf, bytes));
    img_buf_cap = bytes;
  }

  void destroy() {
    if (ge_dflash) cudaGraphExecDestroy(ge_dflash);
    if (gr_dflash) cudaGraphDestroy(gr_dflash);
    if (d_tok) cudaFree(d_tok);
    if (d_out) cudaFree(d_out);
    if (d_drafts) cudaFree(d_drafts);
    if (d_dprobs) cudaFree(d_dprobs);
    if (d_pos) cudaFree(d_pos);
    if (d_slot) cudaFree(d_slot);
    if (d_rows_sp) cudaFree(d_rows_sp);
    if (d_taps) cudaFree(d_taps);
    if (d_img_buf) cudaFree(d_img_buf);
    if (st) cudaStreamDestroy(st);
    if (use_dflash2) drafter.destroy();
    model.destroy();
  }

  // Execute one serialized command on this rank; fills h_out_toks if applicable!
  void exec_cmd(const uint8_t* data, size_t len, std::vector<int32_t>* h_out_toks = nullptr) {
    BufReader rd{data, len, 0};
    const uint32_t type = rd.get<uint32_t>();
    switch (type) {
      case kCmdResetSlot: {
        const int sl = rd.get<int>();
        model.reset_slot(sl, st);
        if (use_dflash2) drafter.reset_slot(sl, st);
        break;
      }
      case kCmdSetPages: {
        const int sl = rd.get<int>();
        const int np = rd.get<int>();
        const int* pgs = reinterpret_cast<const int*>(rd.ptr((size_t)np * sizeof(int)));
        model.set_slot_pages(sl, pgs, np, st);
        break;
      }
      case kCmdCopySlot: {
        const int dst = rd.get<int>(), src = rd.get<int>();
        model.copy_slot_state(dst, src, st);
        if (use_dflash2) drafter.reset_slot(dst, st);
        break;
      }
      case kCmdSaveCkpt: {
        const uint64_t cid = rd.get<uint64_t>();
        const int sl = rd.get<int>();
        auto& buf = ckpt_mem[cid];
        buf.resize(model.ckpt_bytes());
        model.save_ckpt(sl, buf.data(), st);
        break;
      }
      case kCmdLoadCkpt: {
        const uint64_t cid = rd.get<uint64_t>();
        const int sl = rd.get<int>();
        auto it = ckpt_mem.find(cid);
        if (it != ckpt_mem.end()) model.load_ckpt(sl, it->second.data(), st);
        if (use_dflash2) drafter.reset_slot(sl, st);
        break;
      }
      case kCmdFreeCkpt: {
        const uint64_t cid = rd.get<uint64_t>();
        ckpt_mem.erase(cid);
        break;
      }
      case kCmdPrefillChunk: {
        const int sl = rd.get<int>();
        const int pos0 = rd.get<int>();
        const int n = rd.get<int>();
        const int need_taps = rd.get<int>();
        const int sample_last = rd.get<int>();
        const auto sp = rd.get<glm53f::Sampling>();
        const int32_t* toks = reinterpret_cast<const int32_t*>(rd.ptr((size_t)n * sizeof(int32_t)));
        const int n_imgs = rd.get<int>();
        std::vector<glm53f::ImgOverlay> ovs;
        if (n_imgs > 0) {
          struct SpanHdr { int pos_start; int n_rows; };
          std::vector<SpanHdr> sh(n_imgs);
          size_t tot_rows = 0;
          for (int i = 0; i < n_imgs; ++i) {
            sh[i].pos_start = rd.get<int>();
            sh[i].n_rows = rd.get<int>();
            tot_rows += (size_t)sh[i].n_rows;
          }
          const size_t img_bytes = tot_rows * glm53f::kH * sizeof(uint16_t);
          const uint8_t* raw_imgs = rd.ptr(img_bytes);
          ensure_img_buf(img_bytes);
          CUDA_CHECK(cudaMemcpyAsync(d_img_buf, raw_imgs, img_bytes, cudaMemcpyHostToDevice, st));
          size_t row_off = 0;
          for (int i = 0; i < n_imgs; ++i) {
            ovs.push_back({sh[i].pos_start, sh[i].n_rows, d_img_buf + row_off * glm53f::kH});
            row_off += (size_t)sh[i].n_rows;
          }
        }
        model.prefill_chunk(toks, n, pos0, sl, ovs.data(), (int)ovs.size(),
                            sample_last != 0, sp, d_out, st, need_taps ? d_taps : nullptr);
        if (need_taps && use_dflash2) {
          const int take = std::min(n, dflash2::kWindow);
          const int off = n - take;
          drafter.ingest_context(d_taps + (size_t)off * 5 * glm53f::kH, take, pos0 + off, sl, st);
        }
        if (sample_last) {
          int32_t tok0 = 0;
          CUDA_CHECK(cudaMemcpyAsync(&tok0, d_out, sizeof(int32_t), cudaMemcpyDeviceToHost, st));
          CUDA_CHECK(cudaStreamSynchronize(st));
          if (h_out_toks) { h_out_toks->assign(1, tok0); }
        } else {
          CUDA_CHECK(cudaStreamSynchronize(st));
        }
        break;
      }
      case kCmdDFlashIngest: {
        const int sl = rd.get<int>();
        const int pos0 = rd.get<int>();
        const int n_ctx = rd.get<int>();
        if (use_dflash2 && n_ctx > 0) {
          drafter.ingest_context(d_taps, n_ctx, pos0, sl, st);
        }
        break;
      }
      case kCmdDFlashPropose: {
        const int sl = rd.get<int>();
        const int32_t anchor = rd.get<int32_t>();
        const int pos_anchor = rd.get<int>();
        const auto dsc = rd.get<dflash2::SampleCfg>();
        CUDA_CHECK(cudaMemcpyAsync(d_tok, &anchor, sizeof(int32_t), cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_pos, &pos_anchor, sizeof(int), cudaMemcpyHostToDevice, st));
        drafter.propose_dev(d_tok, d_pos, sl, dsc, d_drafts, st);
        int32_t dr[dflash2::kDraftSteps];
        CUDA_CHECK(cudaMemcpyAsync(dr, d_drafts, sizeof(dr), cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        if (h_out_toks) h_out_toks->assign(dr, dr + dflash2::kDraftSteps);
        break;
      }
      case kCmdStepBatch: {
        const int M = rd.get<int>();
        const int max_ctx = rd.get<int>();
        const int any_top_p = rd.get<int>();
        const int tap_mask = rd.get<int>();
        const int32_t* toks = reinterpret_cast<const int32_t*>(rd.ptr((size_t)M * sizeof(int32_t)));
        const int* poss     = reinterpret_cast<const int*>(rd.ptr((size_t)M * sizeof(int)));
        const int* sls      = reinterpret_cast<const int*>(rd.ptr((size_t)M * sizeof(int)));
        const auto* sps     = reinterpret_cast<const glm53f::Sampling*>(rd.ptr((size_t)M * sizeof(glm53f::Sampling)));
        CUDA_CHECK(cudaMemcpyAsync(d_tok, toks, (size_t)M * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_pos, poss, (size_t)M * sizeof(int), cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_slot, sls, (size_t)M * sizeof(int), cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_rows_sp, sps, (size_t)M * sizeof(glm53f::Sampling), cudaMemcpyHostToDevice, st));
        model.step_batch(d_tok, d_pos, d_slot, M, d_rows_sp, any_top_p != 0, d_out, st, max_ctx,
                         (tap_mask != 0 && use_dflash2) ? d_taps : nullptr);
        if (tap_mask != 0 && use_dflash2) {
          for (int m = 0; m < M; ++m) {
            if ((tap_mask >> m) & 1) {
              drafter.ingest_context(d_taps + (size_t)m * 5 * glm53f::kH, 1, poss[m], sls[m], st);
            }
          }
        }
        std::vector<int32_t> out(M);
        CUDA_CHECK(cudaMemcpyAsync(out.data(), d_out, (size_t)M * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        if (h_out_toks) *h_out_toks = std::move(out);
        break;
      }
      case kCmdStepVerify: {
        const int M = rd.get<int>();
        const int max_ctx = rd.get<int>();
        const int sl = rd.get<int>();
        const int capture_taps = rd.get<int>();
        const auto sp = rd.get<glm53f::Sampling>();
        const int32_t* toks = reinterpret_cast<const int32_t*>(rd.ptr((size_t)M * sizeof(int32_t)));
        const int* poss     = reinterpret_cast<const int*>(rd.ptr((size_t)M * sizeof(int)));
        std::vector<int> sls(M, sl);
        CUDA_CHECK(cudaMemcpyAsync(d_tok, toks, (size_t)M * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_pos, poss, (size_t)M * sizeof(int), cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_slot, sls.data(), (size_t)M * sizeof(int), cudaMemcpyHostToDevice, st));
        model.step_verify(d_tok, d_pos, d_slot, M, sp, d_out, st, max_ctx, capture_taps ? d_taps : nullptr);
        std::vector<int32_t> out(M);
        CUDA_CHECK(cudaMemcpyAsync(out.data(), d_out, (size_t)M * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        if (h_out_toks) *h_out_toks = std::move(out);
        break;
      }
      case kCmdCommitVerify: {
        const int sl = rd.get<int>();
        const int accept_n = rd.get<int>();
        const int M = rd.get<int>();
        const int ingest_pos0 = rd.get<int>();
        model.commit_verify(sl, accept_n, M, st);
        if (ingest_pos0 >= 0 && use_dflash2 && accept_n > 0) {
          drafter.ingest_context(d_taps, accept_n, ingest_pos0, sl, st);
        }
        break;
      }
      case kCmdDFlashRound: {
        const int sl = rd.get<int>();
        const int32_t anchor = rd.get<int32_t>();
        const int pos = rd.get<int>();
        const int max_nd = rd.get<int>();
        const int use_conf = rd.get<int>();
        const float ak_cal = rd.get<float>();
        float cost_ms[8];
        std::memcpy(cost_ms, rd.ptr(8 * sizeof(float)), 8 * sizeof(float));
        const auto sp = rd.get<glm53f::Sampling>();
        const auto dsc = rd.get<dflash2::SampleCfg>();

        static const bool timing_on = (std::getenv("GLM53F_TIMING") && std::getenv("GLM53F_TIMING")[0] == '1');
        static double t_prop_acc = 0.0, t_ver_acc = 0.0, t_com_acc = 0.0;
        static int t_cnt = 0;
        const uint64_t tt0 = timing_on ? now_us() : 0;

        CUDA_CHECK(cudaMemcpyAsync(d_tok, &anchor, sizeof(int32_t), cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_pos, &pos, sizeof(int), cudaMemcpyHostToDevice, st));
        drafter.propose_dev(d_tok, d_pos, sl, dsc, d_drafts, st, use_conf ? d_dprobs : nullptr);

        int nd = max_nd;
        if (use_conf && max_nd >= 3) {
          float h_probs[dflash2::kDraftSteps];
          CUDA_CHECK(cudaMemcpyAsync(h_probs, d_dprobs, sizeof(h_probs), cudaMemcpyDeviceToHost, st));
          CUDA_CHECK(cudaStreamSynchronize(st));
          static constexpr int kCands[5] = {2, 3, 4, 5, 7};
          float best_s = -1.f;
          int best_k = std::min(3, max_nd);
          for (int k : kCands) {
            if (k > max_nd) continue;
            float exp_tok = 1.0f, surv = 1.0f;
            for (int i = 0; i < k; ++i) {
              const float pi = std::max(0.05f, std::min(0.99f, h_probs[i] * ak_cal));
              surv *= pi;
              exp_tok += surv;
            }
            const float sc = exp_tok / std::max(cost_ms[k], 1.0f);
            if (sc > best_s) { best_s = sc; best_k = k; }
          }
          nd = best_k;
        } else if (timing_on) {
          CUDA_CHECK(cudaStreamSynchronize(st));
        }
        const uint64_t tt1 = timing_on ? now_us() : 0;
        const int M = 1 + nd;
        const int max_ctx = pos + M;
        dflash2::Drafter::prep_verify_inputs(anchor, d_drafts, pos, sl, nd, d_tok, d_pos, d_slot, st);
        model.step_verify(d_tok, d_pos, d_slot, M, sp, d_out, st, max_ctx, d_taps,
                          d_drafts, drafter.cand_ids(), drafter.cand_qprobs());
        int32_t h_dr[dflash2::kDraftSteps];
        int32_t h_vo[dflash2::kBlockSize];
        CUDA_CHECK(cudaMemcpyAsync(h_dr, d_drafts, (size_t)nd * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaMemcpyAsync(h_vo, d_out, (size_t)M * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        const uint64_t tt2 = timing_on ? now_us() : 0;
        int matched = 0;
        bool hit_eos = false;
        while (matched < nd && h_vo[matched] == h_dr[matched]) {
          const int32_t t = h_vo[matched];
          ++matched;
          if (t == 154820 || t == 154827 || t == 154829) { hit_eos = true; break; }
        }
        const int commit_n = hit_eos ? matched : (matched + 1);
        model.commit_verify(sl, commit_n, M, st);
        drafter.ingest_context(d_taps, commit_n, pos, sl, st);
        if (timing_on && h_out_toks) {
          CUDA_CHECK(cudaStreamSynchronize(st));
          const uint64_t tt3 = now_us();
          t_prop_acc += (tt1 - tt0) * 1e-3;
          t_ver_acc  += (tt2 - tt1) * 1e-3;
          t_com_acc  += (tt3 - tt2) * 1e-3;
          if (++t_cnt % 100 == 0) {
            fprintf(stderr, "TIMING(100 steps): propose=%.2f ms  verify=%.2f ms  commit+ingest=%.2f ms  sum=%.2f ms (nd=%d)\n",
                    t_prop_acc / 100.0, t_ver_acc / 100.0, t_com_acc / 100.0,
                    (t_prop_acc + t_ver_acc + t_com_acc) / 100.0, nd);
            t_prop_acc = t_ver_acc = t_com_acc = 0.0;
          }
        }
        if (h_out_toks) {
          h_out_toks->clear();
          h_out_toks->reserve((size_t)commit_n + 1);
          h_out_toks->push_back(nd);
          h_out_toks->insert(h_out_toks->end(), h_vo, h_vo + commit_n);
        }
        break;
      }
      default: break;
    }
  }
};

// ---- Frontend Unix socket listener thread (rank 0 only) ----
void fe_listener_loop(const std::string& sock_path, const fe::HelloEngine& hello,
                      const std::string& model_name, FeConn* conn) {
  ::unlink(sock_path.c_str());
  int lfd = ::socket(AF_UNIX, SOCK_STREAM, 0);
  if (lfd < 0) { perror("AF_UNIX socket"); std::abort(); }
  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  std::snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", sock_path.c_str());
  if (::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 || ::listen(lfd, 8) != 0) {
    perror("AF_UNIX bind/listen");
    std::abort();
  }
  ::chmod(sock_path.c_str(), 0666);
  fprintf(stderr, "[rank 0] Listening for frontend on %s\n", sock_path.c_str());

  while (!g_stop.load()) {
    int cfd = ::accept(lfd, nullptr, nullptr);
    if (cfd < 0) {
      if (g_stop.load()) break;
      continue;
    }
    fprintf(stderr, "[rank 0] Frontend connected (fd=%d)\n", cfd);
    {
      std::lock_guard<std::mutex> lk(conn->wmu);
      if (conn->fd >= 0) ::close(conn->fd);
      conn->fd = cfd;
    }
    conn->connected.store(true);

    while (!g_stop.load()) {
      fe::FrameHeader fh{};
      if (!srv::read_exact(cfd, &fh, sizeof(fh))) break;
      std::vector<uint8_t> pay(fh.size);
      if (fh.size > 0 && !srv::read_exact(cfd, pay.data(), fh.size)) break;

      if (fh.type == fe::kHello) {
        BufWriter w;
        w.put(hello);
        w.put_bytes(model_name.data(), model_name.size());
        conn->send_frame(fe::kHelloEngine, w.b.data(), (uint32_t)w.b.size());
        continue;
      }

      FeEvent ev;
      ev.type = fh.type;
      ev.rx_us = now_us();
      BufReader rd{pay.data(), pay.size(), 0};
      if (fh.type == fe::kSubmit) {
        ev.sub = rd.get<fe::SubmitHeader>();
        ev.stop_ids.resize(ev.sub.n_stop_ids);
        for (uint32_t i = 0; i < ev.sub.n_stop_ids; ++i) ev.stop_ids[i] = rd.get<uint32_t>();
        ev.prompt.resize(ev.sub.n_prompt);
        for (uint32_t i = 0; i < ev.sub.n_prompt; ++i) ev.prompt[i] = (int32_t)rd.get<uint32_t>();
        if ((ev.sub.flags & fe::kFlagPrediction) && ev.sub.reserved > 0) {
          ev.prediction.resize(ev.sub.reserved);
          for (uint32_t i = 0; i < ev.sub.reserved; ++i) ev.prediction[i] = (int32_t)rd.get<uint32_t>();
        }
        if (ev.sub.flags & fe::kFlagImages) {
          const uint32_t n_img = rd.get<uint32_t>();
          ev.img_spans.resize(n_img);
          size_t tot_rows = 0;
          for (uint32_t i = 0; i < n_img; ++i) {
            ev.img_spans[i] = rd.get<fe::ImageSpan>();
            tot_rows += ev.img_spans[i].rows;
          }
          const size_t n_u16 = tot_rows * fe::kImageDim;
          ev.img_rows.resize(n_u16);
          if (n_u16 > 0) std::memcpy(ev.img_rows.data(), rd.ptr(n_u16 * 2), n_u16 * 2);
        }
      } else if (fh.type == fe::kCancel) {
        ev.cancel_req_id = rd.get<fe::Cancel>().req_id;
      } else if (fh.type == fe::kRelease) {
        ev.release_session_id = rd.get<fe::Release>().session_id;
      } else {
        continue;
      }
      {
        std::lock_guard<std::mutex> lk(conn->qmu);
        conn->inbox.push_back(std::move(ev));
      }
      conn->qcv.notify_one();
    }
    fprintf(stderr, "[rank 0] Frontend disconnected\n");
    {
      std::lock_guard<std::mutex> lk(conn->wmu);
      if (conn->fd == cfd) { ::close(conn->fd); conn->fd = -1; }
    }
    conn->connected.store(false);
  }
  ::close(lfd);
  ::unlink(sock_path.c_str());
}

}  // namespace

int main(int argc, char** argv) {
  ::signal(SIGINT, on_sig);
  ::signal(SIGTERM, on_sig);
  ::signal(SIGPIPE, SIG_IGN);

  std::string fleet;
  std::string dir = "/srv/spark-llm/models/glm53-flash-pico";
  std::string dense = "fp8";
  std::string sock_path = fe::kDefaultSocket;
  std::string model_name = "GLM-5.3-Flash-Pico";
  std::string master_ip;
  int rank = -1;
  int slots = 16;
  int kv_pages = 16384;  // 1,048,576 tokens
  int max_chunk = 2048;
  int port = 18624;
  int ctrl_port = 18625;
  int interleave_pct = 50;
  double keep_gib = 8.0;
  bool use_dflash2 = false;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--fleet" && i + 1 < argc) fleet = argv[++i];
    else if (a == "--rank" && i + 1 < argc) rank = std::stoi(argv[++i]);
    else if (a == "--dir" && i + 1 < argc) dir = argv[++i];
    else if (a == "--dense" && i + 1 < argc) dense = argv[++i];
    else if (a == "--socket" && i + 1 < argc) sock_path = argv[++i];
    else if (a == "--name" && i + 1 < argc) model_name = argv[++i];
    else if (a == "--master-ip" && i + 1 < argc) master_ip = argv[++i];
    else if (a == "--slots" && i + 1 < argc) slots = std::stoi(argv[++i]);
    else if (a == "--kv-pages" && i + 1 < argc) kv_pages = std::stoi(argv[++i]);
    else if (a == "--chunk" && i + 1 < argc) max_chunk = std::stoi(argv[++i]);
    else if (a == "--port" && i + 1 < argc) port = std::stoi(argv[++i]);
    else if (a == "--ctrl-port" && i + 1 < argc) ctrl_port = std::stoi(argv[++i]);
    else if (a == "--interleave-pct" && i + 1 < argc) interleave_pct = std::stoi(argv[++i]);
    else if (a == "--keep-gib" && i + 1 < argc) keep_gib = std::stod(argv[++i]);
    else if (a == "--dflash2") use_dflash2 = true;
  }

  // Respect GLM53F_COPY=1 as alias for DSGB10_COPY=1
  if (const char* gc = std::getenv("GLM53F_COPY"); gc && gc[0] == '1') {
    setenv("DSGB10_COPY", "1", 0);
  }
  const bool copy_on = srv::CopyKnobs::get().on != 0;
  const int copy_max_rows = std::min(glm53f::kMaxRows, srv::CopyKnobs::get().rows);
  const bool end_early = !(std::getenv("GLM53F_END_EARLY") && std::string(std::getenv("GLM53F_END_EARLY")) == "0");
  int fixed_draft_k = 0;
  if (const char* fk = std::getenv("GLM53F_DRAFT_K"); fk && fk[0] >= '1' && fk[0] <= '7') {
    fixed_draft_k = fk[0] - '0';
  }
  float ak_cal = 0.96f;
  if (const char* ac = std::getenv("GLM53F_AK_CAL"); ac && ac[0]) {
    ak_cal = std::max(0.50f, std::min(1.20f, std::stof(ac)));
  }
  float ak_global_c[7] = {0.72f, 0.65f, 0.58f, 0.52f, 0.48f, 0.44f, 0.40f};
  // Measured online per-K round cost (ms) on 4x GB10 W4 (updated live via EMA)
  float ak_cost_ms[8] = {20.0f, 23.0f, 26.5f, 28.5f, 30.5f, 32.5f, 34.5f, 36.5f};

  comm::Options cop;
  cop.fleet = fleet;
  cop.rank = rank;
  cop.cap = 16ull << 20;
  cop.port = port;
  comm::Ring ring(cop);
  const comm::DevChannel ch = ring.dev();

  (void)master_ip;
  (void)ctrl_port;
  RingBus bus;
  bus.init(&ring, ch.rank);

  RankExec exec;
  exec.max_slots = slots;
  exec.kv_pages = kv_pages;
  exec.max_chunk = max_chunk;
  exec.use_dflash2 = use_dflash2;

  const std::string glw_path = dir + "/rank" + std::to_string(ch.rank) + "." + dense + ".glw";
  const auto tb0 = Clock::now();
  glm53f::Options mopt;
  mopt.max_slots = slots;
  mopt.kv_pages = kv_pages;
  mopt.max_pages_per_slot = kv_pages;
  mopt.max_prefill_chunk = max_chunk;
  exec.model.init(glw_path, ch, mopt);
  const double load_s = std::chrono::duration<double>(Clock::now() - tb0).count();
  fprintf(stderr, "[rank %d] Loaded %s in %.2f s (kv_pages=%d -> %d tok)\n",
          ch.rank, glw_path.c_str(), load_s, kv_pages, kv_pages * dsa::kPage);

  if (use_dflash2) {
    const std::string df_path = dir + "/dflash2_rank" + std::to_string(ch.rank) + ".glw";
    const auto td0 = Clock::now();
    exec.drafter.init(df_path, ch, exec.model.embed_tokens(), exec.model.lm_head(), slots);
    fprintf(stderr, "[rank %d] Loaded %s in %.2f s\n",
            ch.rank, df_path.c_str(), std::chrono::duration<double>(Clock::now() - td0).count());
  }
  exec.alloc_aux();

  // ---- Workers (ranks 1..3): block on CmdBus (0% CPU/GPU while idle) ----
  if (ch.rank != 0) {
    std::vector<uint8_t> pkt;
    while (!g_stop.load() && bus.bcast_recv(pkt)) {
      if (pkt.size() >= 4) {
        uint32_t t = 0;
        std::memcpy(&t, pkt.data(), 4);
        if (t == kCmdShutdown) break;
        exec.exec_cmd(pkt.data(), pkt.size());
      }
    }
    bus.close_all();
    exec.destroy();
    return 0;
  }

  // ---- Rank 0 Scheduler ----
  fe::HelloEngine hello{};
  hello.version = fe::kVersion;
  hello.max_context = (uint32_t)(kv_pages * dsa::kPage);
  hello.vocab_size = glm53f::kVocabUsed;
  hello.eos_id = 154820;
  hello.max_sessions = (uint32_t)slots;
  hello.name_len = (uint32_t)model_name.size();

  FeConn fe_conn;
  std::thread fe_thr(fe_listener_loop, sock_path, hello, model_name, &fe_conn);

  auto dispatch = [&](const BufWriter& w, std::vector<int32_t>* out = nullptr) {
    bus.bcast_send(w.b.data(), w.b.size());
    exec.exec_cmd(w.b.data(), w.b.size(), out);
  };

  PagePool pp;
  pp.init(kv_pages);
  std::vector<Slot> sls(slots);
  for (int i = 0; i < slots; ++i) sls[i].idx = i;

  const size_t ckpt_sz = exec.model.ckpt_bytes();
  const int max_ckpts = std::max(4, (int)((keep_gib * 1073741824.0) / (double)ckpt_sz));
  std::vector<HostCkpt> ckpts;
  uint64_t next_ckpt_id = 1;
  uint64_t touch_tick = 1;
  uint64_t next_auto_seed = 0x123456789ABCDEF0ULL;

  fprintf(stderr, "[rank 0] Ready: slots=%d kv=%d tok max_ckpts=%d (%.1f GiB) dflash2=%d copy=%d(rows=%d) interleave=%d%% end_early=%d\n",
          slots, kv_pages * dsa::kPage, max_ckpts, keep_gib, (int)use_dflash2, (int)copy_on, copy_max_rows, interleave_pct, (int)end_early);

  auto cmd_set_pages = [&](Slot& s) {
    BufWriter w;
    w.put((uint32_t)kCmdSetPages);
    w.put(s.idx);
    w.put((int)s.pages.size());
    w.put_bytes(s.pages.data(), s.pages.size() * sizeof(int));
    dispatch(w);
  };
  auto cmd_reset_slot = [&](Slot& s) {
    BufWriter w;
    w.put((uint32_t)kCmdResetSlot);
    w.put(s.idx);
    dispatch(w);
    s.dflash_valid = false;
    s.dflash_ctx_end = 0;
  };
  auto evict_oldest_ckpt = [&]() -> bool {
    if (ckpts.empty()) return false;
    size_t bi = 0;
    for (size_t i = 1; i < ckpts.size(); ++i) if (ckpts[i].last_used < ckpts[bi].last_used) bi = i;
    BufWriter w;
    w.put((uint32_t)kCmdFreeCkpt);
    w.put(ckpts[bi].id);
    dispatch(w);
    pp.release_vec(ckpts[bi].pages);
    ckpts.erase(ckpts.begin() + bi);
    return true;
  };
  auto free_slot_resources = [&](Slot& s) {
    pp.release_vec(s.pages);
    s.hist_tokens.clear();
    s.hist_spans.clear();
    s.pos = 0;
    s.session_id = 0;
    s.req_id = 0;
    s.state = kSlotFree;
    s.dflash_valid = false;
    s.dflash_ctx_end = 0;
  };
  auto evict_one_idle_slot = [&]() -> int {
    int bi = -1;
    for (int i = 0; i < slots; ++i) {
      if (sls[i].state == kSlotIdleResident) {
        if (bi < 0 || sls[i].last_touch < sls[bi].last_touch) bi = i;
      }
    }
    if (bi >= 0) free_slot_resources(sls[bi]);
    return bi;
  };
  auto ensure_pages = [&](Slot& s, int need_tokens) -> bool {
    const int need_pg = (need_tokens + dsa::kPage - 1) / dsa::kPage;
    if (need_pg <= (int)s.pages.size()) return true;
    while (pp.free_count() < need_pg - (int)s.pages.size()) {
      if (evict_one_idle_slot() >= 0) continue;
      if (evict_oldest_ckpt()) continue;
      return false;
    }
    while ((int)s.pages.size() < need_pg) {
      int pg = pp.alloc_one();
      if (pg < 0) return false;
      s.pages.push_back(pg);
    }
    cmd_set_pages(s);
    return true;
  };
  auto save_slot_ckpt = [&](Slot& s, int at_pos) {
    if (at_pos <= 0 || (at_pos % dsa::kPage) != 0 || max_ckpts <= 0) return;
    std::vector<fe::ImageSpan> c_spans;
    for (const auto& sp : s.hist_spans) if ((int)sp.start < at_pos) c_spans.push_back(sp);
    const uint64_t h = hash_prefix(s.hist_tokens.data(), at_pos, c_spans);
    for (auto& existing : ckpts) {
      if (existing.pos == at_pos && existing.hash == h) {
        existing.last_used = ++touch_tick;
        return;
      }
    }
    if ((int)ckpts.size() >= max_ckpts) evict_oldest_ckpt();
    if ((int)ckpts.size() >= max_ckpts) return;
    HostCkpt c;
    c.id = next_ckpt_id++;
    c.pos = at_pos;
    c.tokens.assign(s.hist_tokens.begin(), s.hist_tokens.begin() + at_pos);
    c.spans = std::move(c_spans);
    c.hash = h;
    const int np = at_pos / dsa::kPage;
    c.pages.assign(s.pages.begin(), s.pages.begin() + np);
    for (int pg : c.pages) pp.incref(pg);
    c.last_used = ++touch_tick;
    BufWriter w;
    w.put((uint32_t)kCmdSaveCkpt);
    w.put(c.id);
    w.put(s.idx);
    dispatch(w);
    ckpts.push_back(std::move(c));
  };

  std::deque<FeEvent> pending_submits;

  auto try_admit = [&](FeEvent& ev) -> bool {
    const int n_prompt = (int)ev.prompt.size();
    const int max_ctx = kv_pages * dsa::kPage;
    if (n_prompt <= 0 || n_prompt >= max_ctx) {
      fe::DoneHeader dh{};
      dh.req_id = ev.sub.req_id;
      dh.reason = fe::kError;
      dh.prompt_tokens = (uint32_t)n_prompt;
      fe_conn.send_done(dh, "prompt exceeds max_context");
      return true;
    }

    // 1. Check if the exact session_id is already idle-resident!
    int slot_idx = -1;
    int reuse_pos = 0;
    int reuse_ckpt_idx = -1;
    int reuse_from_slot = -1;

    for (int i = 0; i < slots; ++i) {
      if (sls[i].state == kSlotIdleResident &&
          (sls[i].session_id == ev.sub.session_id ||
           (ev.sub.base_session_id != 0 && sls[i].session_id == ev.sub.base_session_id))) {
        const int lcp = compute_lcp(sls[i].hist_tokens, sls[i].hist_spans, ev.prompt, ev.img_spans);
        if (lcp == sls[i].pos && lcp < n_prompt) {
          // Exact terminal continuation on the same slot! Zero copy, zero KDA reload!
          slot_idx = i;
          reuse_pos = lcp;
          break;
        }
      }
    }

    // 2. Otherwise search best matching resident idle slot (exact terminal match) or host checkpoint (page-aligned)!
    if (slot_idx < 0) {
      // Find a free or evictable slot
      for (int i = 0; i < slots; ++i) if (sls[i].state == kSlotFree) { slot_idx = i; break; }
      if (slot_idx < 0) slot_idx = evict_one_idle_slot();
      if (slot_idx < 0) return false;  // all 16 slots actively busy -> queue

      // Search checkpoints for deepest prefix match < n_prompt (strictly < n_prompt so we prefill >= 1 token to sample!)
      for (int ci = 0; ci < (int)ckpts.size(); ++ci) {
        if (ckpts[ci].pos < n_prompt && ckpts[ci].pos > reuse_pos) {
          const int lcp = compute_lcp(ckpts[ci].tokens, ckpts[ci].spans, ev.prompt, ev.img_spans);
          if (lcp == ckpts[ci].pos) {
            reuse_pos = ckpts[ci].pos;
            reuse_ckpt_idx = ci;
          }
        }
      }
      // Also check any OTHER idle resident slot with exact terminal prefix match (e.g. forked session or shared system prompt)
      for (int i = 0; i < slots; ++i) {
        if (i != slot_idx && sls[i].state == kSlotIdleResident && sls[i].pos > reuse_pos && sls[i].pos < n_prompt &&
            (sls[i].pos % dsa::kPage) == 0) {
          const int lcp = compute_lcp(sls[i].hist_tokens, sls[i].hist_spans, ev.prompt, ev.img_spans);
          if (lcp == sls[i].pos) {
            reuse_pos = sls[i].pos;
            reuse_ckpt_idx = -1;
            reuse_from_slot = i;
          }
        }
      }
    }

    Slot& s = sls[slot_idx];
    s.last_touch = ++touch_tick;

    if (reuse_pos > 0 && reuse_ckpt_idx < 0 && reuse_from_slot < 0) {
      // Continuing in-place on the same idle resident slot!
    } else if (reuse_ckpt_idx >= 0) {
      free_slot_resources(s);
      auto& c = ckpts[reuse_ckpt_idx];
      c.last_used = ++touch_tick;
      s.pages = c.pages;
      for (int pg : s.pages) pp.incref(pg);
      s.hist_tokens = c.tokens;
      s.hist_spans = c.spans;
      s.pos = c.pos;
      cmd_set_pages(s);
      BufWriter w;
      w.put((uint32_t)kCmdLoadCkpt);
      w.put(c.id);
      w.put(s.idx);
      dispatch(w);
      s.dflash_valid = false;
    } else if (reuse_from_slot >= 0) {
      free_slot_resources(s);
      auto& src = sls[reuse_from_slot];
      const int np = src.pos / dsa::kPage;
      s.pages.assign(src.pages.begin(), src.pages.begin() + np);
      for (int pg : s.pages) pp.incref(pg);
      s.hist_tokens = src.hist_tokens;
      s.hist_spans = src.hist_spans;
      s.pos = src.pos;
      cmd_set_pages(s);
      BufWriter w;
      w.put((uint32_t)kCmdCopySlot);
      w.put(s.idx);
      w.put(src.idx);
      dispatch(w);
      s.dflash_valid = false;
    } else {
      free_slot_resources(s);
      cmd_reset_slot(s);
    }

    if (!ensure_pages(s, n_prompt + 16)) {
      fe::DoneHeader dh{};
      dh.req_id = ev.sub.req_id;
      dh.reason = fe::kError;
      dh.prompt_tokens = (uint32_t)n_prompt;
      fe_conn.send_done(dh, "out of KV pages");
      free_slot_resources(s);
      return true;
    }

    s.state = kSlotPrefilling;
    s.session_id = ev.sub.session_id;
    s.req_id = ev.sub.req_id;
    s.sub = ev.sub;
    s.stop_set.clear();
    for (uint32_t id : ev.stop_ids) s.stop_set.insert((int32_t)id);
    s.prompt = std::move(ev.prompt);
    s.prediction = std::move(ev.prediction);
    s.img_spans = std::move(ev.img_spans);
    s.img_rows = std::move(ev.img_rows);
    s.pf_pos = reuse_pos;
    s.cached_tokens = reuse_pos;
    s.completion_tokens = 0;
    s.rx_us = ev.rx_us;
    s.pf_start_us = now_us();
    s.first_tok_us = 0;
    s.rng_seed = (ev.sub.flags & fe::kFlagSeed) ? ev.sub.seed : (++next_auto_seed);
    s.draft_steps = 0;
    s.draft_verified = 0;
    s.draft_accepted = 0;
    for (int i = 0; i < 7; ++i) s.ak_c[i] = ak_global_c[i];
    s.ak_k = fixed_draft_k > 0 ? fixed_draft_k : 4;
    return true;
  };

  auto finish_slot = [&](Slot& s, fe::DoneReason reason) {
    const uint64_t t_end = now_us();
    fe::DoneHeader dh{};
    dh.req_id = s.req_id;
    dh.reason = reason;
    dh.prompt_tokens = (uint32_t)s.prompt.size();
    dh.cached_tokens = (uint32_t)s.cached_tokens;
    dh.completion_tokens = (uint32_t)s.completion_tokens;
    dh.queue_us = (s.pf_start_us > s.rx_us) ? (s.pf_start_us - s.rx_us) : 0;
    dh.prefill_us = (s.first_tok_us > s.pf_start_us) ? (s.first_tok_us - s.pf_start_us) : 0;
    dh.decode_us = (s.first_tok_us > 0 && t_end > s.first_tok_us) ? (t_end - s.first_tok_us) : 0;
    fe_conn.send_done(dh);

    const double pf_ms = dh.prefill_us / 1000.0;
    const double dec_ms = dh.decode_us / 1000.0;
    const int cold = std::max(0, (int)dh.prompt_tokens - (int)dh.cached_tokens);
    const double pf_tps = (pf_ms > 0.01) ? (cold * 1000.0 / pf_ms) : 0.0;
    const double dec_tps = (dec_ms > 0.01 && dh.completion_tokens > 1)
        ? ((dh.completion_tokens - 1) * 1000.0 / dec_ms) : 0.0;
    std::printf("serve: req %llu session %llu: prompt %u, reused %u (%s), "
                "prefill %.1f ms (%.0f tok/s), %u tokens in %.1f ms (%.1f tok/s)\n",
                (unsigned long long)dh.req_id, (unsigned long long)s.session_id,
                dh.prompt_tokens, dh.cached_tokens, dh.cached_tokens > 0 ? "hit" : "cold",
                pf_ms, pf_tps, dh.completion_tokens, dec_ms, dec_tps);
    if (s.draft_steps > 0) {
      std::printf("serve: req %llu drafts: %llu verify steps, %.2f drafts verified and %.2f accepted per step\n",
                  (unsigned long long)dh.req_id, (unsigned long long)s.draft_steps,
                  (double)s.draft_verified / (double)s.draft_steps,
                  (double)s.draft_accepted / (double)s.draft_steps);
    }
    std::printf("serve: kv %d/%d\n", kv_pages - pp.free_count(), kv_pages);
    std::fflush(stdout);

    s.prompt.clear();
    s.prediction.clear();
    s.img_spans.clear();
    s.img_rows.clear();
    s.req_id = 0;
    s.last_touch = ++touch_tick;

    // Keep terminal state resident when kFlagKeep or GLM53F_CACHE=terminal!
    const bool keep_term = (s.sub.flags & fe::kFlagKeep) ||
        !(std::getenv("GLM53F_CACHE") && std::string(std::getenv("GLM53F_CACHE")) == "off");
    if (keep_term && reason != fe::kError && reason != fe::kCancelled) {
      s.state = kSlotIdleResident;
    } else {
      free_slot_resources(s);
    }
  };

  int decode_burst_credit = 0;

  while (!g_stop.load()) {
    // 1. Drain frontend inbox (block briefly only when completely idle!)
    bool any_active = false;
    for (const auto& s : sls) if (s.state == kSlotPrefilling || s.state == kSlotDecoding) { any_active = true; break; }
    {
      std::unique_lock<std::mutex> lk(fe_conn.qmu);
      if (!any_active && pending_submits.empty() && fe_conn.inbox.empty()) {
        fe_conn.qcv.wait_for(lk, std::chrono::milliseconds(10));
      }
      while (!fe_conn.inbox.empty()) {
        FeEvent ev = std::move(fe_conn.inbox.front());
        fe_conn.inbox.pop_front();
        lk.unlock();
        if (ev.type == fe::kSubmit) {
          pending_submits.push_back(std::move(ev));
        } else if (ev.type == fe::kCancel) {
          for (auto& s : sls) {
            if ((s.state == kSlotPrefilling || s.state == kSlotDecoding) && s.req_id == ev.cancel_req_id) {
              finish_slot(s, fe::kCancelled);
              break;
            }
          }
          for (auto it = pending_submits.begin(); it != pending_submits.end(); ++it) {
            if (it->sub.req_id == ev.cancel_req_id) {
              fe::DoneHeader dh{};
              dh.req_id = ev.cancel_req_id;
              dh.reason = fe::kCancelled;
              fe_conn.send_done(dh);
              pending_submits.erase(it);
              break;
            }
          }
        } else if (ev.type == fe::kRelease) {
          for (auto& s : sls) {
            if (s.state == kSlotIdleResident && s.session_id == ev.release_session_id) {
              free_slot_resources(s);
              break;
            }
          }
        }
        lk.lock();
      }
    }

    // 2. Admit queued submits into available slots
    while (!pending_submits.empty()) {
      if (!try_admit(pending_submits.front())) break;
      pending_submits.pop_front();
    }

    // Collect prefilling & decoding slots
    int pf_slot = -1;
    std::vector<int> dec_slots;
    for (int i = 0; i < slots; ++i) {
      if (sls[i].state == kSlotPrefilling && pf_slot < 0) pf_slot = i;
      else if (sls[i].state == kSlotDecoding) dec_slots.push_back(i);
    }
    if (pf_slot < 0 && dec_slots.empty()) continue;

    // 3. Decide whether to run a prefill chunk or a decode step (--interleave-pct)
    const bool do_prefill = (pf_slot >= 0) && (dec_slots.empty() || decode_burst_credit <= 0);
    if (do_prefill) {
      Slot& s = sls[pf_slot];
      const int total_p = (int)s.prompt.size();
      const int rem = total_p - s.pf_pos;
      int n = std::min(max_chunk, rem);
      const int ckpt_pos = (max_ckpts > 0 && total_p >= 256)
          ? (((total_p - 1) / dsa::kPage) * dsa::kPage) : 0;
      if (ckpt_pos >= 256 && s.pf_pos < ckpt_pos && s.pf_pos + n > ckpt_pos) {
        n = ckpt_pos - s.pf_pos;
      }
      const bool is_last = (s.pf_pos + n >= total_p);
      const bool need_taps = use_dflash2 && (s.pf_pos + n > total_p - dflash2::kWindow);

      glm53f::Sampling sp;
      sp.temperature = s.sub.temperature;
      sp.top_p = (s.sub.top_p > 0.f && s.sub.top_p <= 1.f) ? s.sub.top_p : 1.f;
      sp.seed = s.rng_seed;
      sp.step_salt = (uint64_t)(total_p - 1);

      // Collect overlapping image spans for this chunk [pf_pos, pf_pos + n)
      struct ChunkImg { int pos_start; int n_rows; size_t row_off; };
      std::vector<ChunkImg> cimgs;
      size_t src_row_off = 0;
      for (const auto& spn : s.img_spans) {
        const int s0 = std::max(s.pf_pos, (int)spn.start);
        const int s1 = std::min(s.pf_pos + n, (int)(spn.start + spn.rows));
        if (s0 < s1) {
          cimgs.push_back({s0, s1 - s0, src_row_off + (size_t)(s0 - (int)spn.start)});
        }
        src_row_off += spn.rows;
      }

      BufWriter w;
      w.put((uint32_t)kCmdPrefillChunk);
      w.put(s.idx);
      w.put(s.pf_pos);
      w.put(n);
      w.put(need_taps ? 1 : 0);
      w.put(is_last ? 1 : 0);
      w.put(sp);
      w.put_bytes(s.prompt.data() + s.pf_pos, (size_t)n * sizeof(int32_t));
      w.put((int)cimgs.size());
      for (const auto& ci : cimgs) { w.put(ci.pos_start); w.put(ci.n_rows); }
      for (const auto& ci : cimgs) {
        w.put_bytes(s.img_rows.data() + ci.row_off * fe::kImageDim,
                    (size_t)ci.n_rows * fe::kImageDim * sizeof(uint16_t));
      }

      std::vector<int32_t> out_tok;
      dispatch(w, is_last ? &out_tok : nullptr);

      s.hist_tokens.insert(s.hist_tokens.end(), s.prompt.begin() + s.pf_pos, s.prompt.begin() + s.pf_pos + n);
      for (const auto& spn : s.img_spans) {
        if ((int)spn.start >= s.pf_pos && (int)spn.start < s.pf_pos + n) s.hist_spans.push_back(spn);
      }
      s.pf_pos += n;
      s.pos = s.pf_pos;
      if (ckpt_pos >= 256 && s.pos == ckpt_pos) {
        save_slot_ckpt(s, ckpt_pos);
      }
      if (!is_last) {
        std::printf("serve: req %llu prefill_chunk %d (%d/%d) kv %d/%d\n",
                    (unsigned long long)s.req_id, n, s.pf_pos, total_p,
                    kv_pages - pp.free_count(), kv_pages);
        std::fflush(stdout);
      }

      // Save aligned prefix checkpoints at 4K/8K/16K/32K/64K... boundaries during prefill!
      const int ckpt_stride = (s.pos <= 32768) ? 4096 : 16384;
      if (!is_last && (s.pos % ckpt_stride) == 0 && (s.pos % dsa::kPage) == 0) {
        save_slot_ckpt(s, s.pos);
      }

      if (is_last) {
        const int32_t tok0 = out_tok[0];
        s.first_tok_us = now_us();
        s.completion_tokens = 1;
        s.last_tok = tok0;
        s.dflash_valid = use_dflash2;
        s.dflash_ctx_end = s.pos;

        // Save page-aligned checkpoint if prompt ended on/near page boundary (and > 256 tokens)
        if (s.pos >= 256 && (s.pos % dsa::kPage) == 0) save_slot_ckpt(s, s.pos);

        fe_conn.send_tokens(s.req_id, &tok0, 1);

        if (copy_on) {
          s.copy_corpus.set(s.prompt.data(), (int)s.prompt.size());
          s.copy_src.init(&s.copy_corpus, s.prompt.data(), (int)s.prompt.size(), tok0, s.prediction);
        }

        if (s.stop_set.count(tok0)) {
          finish_slot(s, fe::kStop);
        } else if (s.completion_tokens >= (int)s.sub.max_new_tokens) {
          finish_slot(s, fe::kLength);
        } else {
          s.state = kSlotDecoding;
        }
      }
      if (!dec_slots.empty() && interleave_pct > 0) {
        decode_burst_credit = std::max(1, interleave_pct / 10);
      }
      continue;
    }

    // 4. Decode step!
    if (decode_burst_credit > 0) --decode_burst_credit;
    const int C = (int)dec_slots.size();

    // ---- Case A: Lone active decoding request (Copy-Drafting or DFlash2 or M=1) ----
    if (C == 1) {
      Slot& s = sls[dec_slots[0]];
      const int max_ctx = kv_pages * dsa::kPage;
      const int rem_gen = (int)s.sub.max_new_tokens - s.completion_tokens;
      const int rem_ctx = max_ctx - s.pos - 1;
      const int can_emit = std::min(rem_gen, rem_ctx);
      if (can_emit <= 0) {
        finish_slot(s, rem_gen <= 0 ? fe::kLength : fe::kContext);
        continue;
      }

      // Check Copy-Drafting first (`DSGB10_COPY=1` / `GLM53F_COPY=1` + `--prediction`!)
      const auto& ckn = srv::CopyKnobs::get();
      bool did_spec = false;
      if (copy_on && s.completion_tokens >= ckn.mintok && can_emit >= 4 && s.copy_src.ready(ckn.match)) {
        const int max_w = std::min({copy_max_rows - 1, s.copy_src.width, can_emit - 1});
        std::vector<int32_t> drafts(max_w);
        const int nd = s.copy_src.window(drafts.data(), max_w);
        if (nd >= 3 && ensure_pages(s, s.pos + nd + 2)) {
          const int M = 1 + nd;
          std::vector<int32_t> vtok(M);
          std::vector<int> vpos(M);
          vtok[0] = s.last_tok;
          vpos[0] = s.pos;
          for (int k = 0; k < nd; ++k) { vtok[1 + k] = drafts[k]; vpos[1 + k] = s.pos + 1 + k; }

          glm53f::Sampling sp;
          sp.temperature = s.sub.temperature;
          sp.top_p = (s.sub.top_p > 0.f && s.sub.top_p <= 1.f) ? s.sub.top_p : 1.f;
          sp.seed = s.rng_seed;
          sp.step_salt = (uint64_t)s.pos;

          BufWriter w;
          w.put((uint32_t)kCmdStepVerify);
          w.put(M);
          w.put(s.pos + M);
          w.put(s.idx);
          w.put(use_dflash2 ? 1 : 0);
          w.put(sp);
          w.put_bytes(vtok.data(), (size_t)M * sizeof(int32_t));
          w.put_bytes(vpos.data(), (size_t)M * sizeof(int));
          std::vector<int32_t> vout;
          dispatch(w, &vout);

          int matched = 0;
          while (matched < nd && vout[matched] == drafts[matched]) ++matched;
          const int commit_n = matched + 1;
          s.draft_steps += 1;
          s.draft_verified += (uint64_t)nd;
          s.draft_accepted += (uint64_t)matched;
          s.copy_src.copied(nd, matched, copy_max_rows - 1);

          BufWriter wc;
          wc.put((uint32_t)kCmdCommitVerify);
          wc.put(s.idx);
          wc.put(commit_n);
          wc.put(M);
          wc.put(s.dflash_valid ? s.pos : -1);
          dispatch(wc);

          std::vector<int32_t> emit;
          fe::DoneReason done_r = fe::kStop;
          bool ended = false;
          for (int k = 0; k < commit_n; ++k) {
            s.hist_tokens.push_back(vtok[k]);
            ++s.pos;
            const int32_t t = vout[k];
            emit.push_back(t);
            ++s.completion_tokens;
            s.copy_src.feed(t);
            s.last_tok = t;
            if (s.stop_set.count(t)) { done_r = fe::kStop; ended = true; break; }
            if (s.completion_tokens >= (int)s.sub.max_new_tokens) { done_r = fe::kLength; ended = true; break; }
            if (s.pos >= max_ctx - 1) { done_r = fe::kContext; ended = true; break; }
          }
          if (s.dflash_valid) s.dflash_ctx_end = s.pos;
          fe_conn.send_tokens(s.req_id, emit.data(), (int)emit.size());
          if (ended && end_early) finish_slot(s, done_r);
          did_spec = true;
        }
      }

      // DFlash2 speculative step (fused single-broadcast + per-step confidence Adaptive-K in {2,3,4,5,7}!)
      if (!did_spec && use_dflash2 && s.dflash_valid && can_emit >= 2 &&
          ensure_pages(s, s.pos + dflash2::kBlockSize + 2)) {
        const int max_nd = fixed_draft_k > 0 ? std::min(fixed_draft_k, can_emit - 1)
                                             : std::min(dflash2::kDraftSteps, can_emit - 1);
        const int use_conf = (fixed_draft_k == 0 && max_nd >= 3) ? 1 : 0;

        glm53f::Sampling sp;
        sp.temperature = s.sub.temperature;
        sp.top_p = (s.sub.top_p > 0.f && s.sub.top_p <= 1.f) ? s.sub.top_p : 1.f;
        sp.seed = s.rng_seed;
        sp.step_salt = (uint64_t)s.pos;

        dflash2::SampleCfg dsc;
        dsc.temperature = s.sub.temperature;
        dsc.top_p = sp.top_p;
        dsc.seed = s.rng_seed;
        dsc.step_salt = (uint64_t)s.pos;  // aligns with verify row k's step_salt = pos + k!

        BufWriter wr;
        wr.put((uint32_t)kCmdDFlashRound);
        wr.put(s.idx);
        wr.put(s.last_tok);
        wr.put(s.pos);
        wr.put(max_nd);
        wr.put(use_conf);
        wr.put(ak_cal);
        wr.put_bytes(ak_cost_ms, 8 * sizeof(float));
        wr.put(sp);
        wr.put(dsc);
        std::vector<int32_t> res_vec;
        const uint64_t tr0 = now_us();
        dispatch(wr, &res_vec);
        const float round_ms = (float)(now_us() - tr0) / 1000.0f;

        const int nd = res_vec.empty() ? max_nd : res_vec[0];
        const int commit_n = std::max(0, (int)res_vec.size() - 1);
        const int matched = std::max(0, commit_n - 1);
        s.draft_steps += 1;
        s.draft_verified += (uint64_t)nd;
        s.draft_accepted += (uint64_t)matched;

        if (fixed_draft_k == 0 && nd >= 2 && nd <= 7 && round_ms > 8.0f && round_ms < 100.0f) {
          ak_cost_ms[nd] = 0.85f * ak_cost_ms[nd] + 0.15f * round_ms;
        }

        std::vector<int32_t> emit;
        fe::DoneReason done_r = fe::kStop;
        bool ended = false;
        for (int k = 0; k < commit_n; ++k) {
          s.hist_tokens.push_back(s.last_tok);
          ++s.pos;
          const int32_t t = res_vec[1 + k];
          emit.push_back(t);
          ++s.completion_tokens;
          if (copy_on) s.copy_src.feed(t);
          s.last_tok = t;
          if (s.stop_set.count(t)) { done_r = fe::kStop; ended = true; break; }
          if (s.completion_tokens >= (int)s.sub.max_new_tokens) { done_r = fe::kLength; ended = true; break; }
          if (s.pos >= max_ctx - 1) { done_r = fe::kContext; ended = true; break; }
        }
        s.dflash_ctx_end = s.pos;
        fe_conn.send_tokens(s.req_id, emit.data(), (int)emit.size());
        if (ended) finish_slot(s, done_r);
        did_spec = true;
      }

      if (did_spec) continue;
    }

    // ---- Case B: Multi-session continuous batch (C = 1..16) via lossless Model::step_batch ----
    std::vector<int32_t> b_tok;
    std::vector<int> b_pos, b_sl, b_idx;
    std::vector<glm53f::Sampling> b_sp;
    int max_ctx_hint = 0;
    bool any_top_p = false;
    int tap_mask = 0;
    for (int si : dec_slots) {
      Slot& s = sls[si];
      if (!ensure_pages(s, s.pos + 2)) {
        finish_slot(s, fe::kContext);
        continue;
      }
      if (use_dflash2 && s.dflash_valid && (int)b_idx.size() < 16) tap_mask |= (1 << (int)b_idx.size());
      b_idx.push_back(si);
      b_tok.push_back(s.last_tok);
      b_pos.push_back(s.pos);
      b_sl.push_back(s.idx);
      glm53f::Sampling sp;
      sp.temperature = s.sub.temperature;
      sp.top_p = (s.sub.top_p > 0.f && s.sub.top_p <= 1.f) ? s.sub.top_p : 1.f;
      sp.seed = s.rng_seed;
      sp.step_salt = (uint64_t)s.pos;
      if (sp.temperature > 0.f && sp.top_p < 0.9999f) any_top_p = true;
      b_sp.push_back(sp);
      max_ctx_hint = std::max(max_ctx_hint, s.pos + 1);
    }
    if (b_idx.empty()) continue;

    const int M = (int)b_idx.size();
    BufWriter wb;
    wb.put((uint32_t)kCmdStepBatch);
    wb.put(M);
    wb.put(max_ctx_hint);
    wb.put(any_top_p ? 1 : 0);
    wb.put(tap_mask);
    wb.put_bytes(b_tok.data(), (size_t)M * sizeof(int32_t));
    wb.put_bytes(b_pos.data(), (size_t)M * sizeof(int));
    wb.put_bytes(b_sl.data(),  (size_t)M * sizeof(int));
    wb.put_bytes(b_sp.data(),  (size_t)M * sizeof(glm53f::Sampling));
    std::vector<int32_t> bout;
    dispatch(wb, &bout);

    const int max_ctx = kv_pages * dsa::kPage;
    for (int m = 0; m < M; ++m) {
      Slot& s = sls[b_idx[m]];
      s.hist_tokens.push_back(b_tok[m]);
      ++s.pos;
      if (s.dflash_valid) s.dflash_ctx_end = s.pos;

      const int32_t t = bout[m];
      ++s.completion_tokens;
      if (copy_on) s.copy_src.feed(t);
      s.last_tok = t;
      fe_conn.send_tokens(s.req_id, &t, 1);

      if (s.stop_set.count(t)) {
        finish_slot(s, fe::kStop);
      } else if (s.completion_tokens >= (int)s.sub.max_new_tokens) {
        finish_slot(s, fe::kLength);
      } else if (s.pos >= max_ctx - 1) {
        finish_slot(s, fe::kContext);
      }
    }
  }

  // Graceful shutdown
  BufWriter ws;
  ws.put((uint32_t)kCmdShutdown);
  bus.bcast_send(ws.b.data(), ws.b.size());
  bus.close_all();
  exec.destroy();
  if (fe_thr.joinable()) fe_thr.detach();
  return 0;
}
