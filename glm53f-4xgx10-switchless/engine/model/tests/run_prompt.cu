// 4-rank ring bring-up, profiling, prefill & DFlash2 speculative decoding benchmark for GLM-5.3-Flash!
#include "model/model.h"
#include "dflash2/dflash2.h"
#include "common/check.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

static std::vector<int32_t> parse_csv(const std::string& s) {
  std::vector<int32_t> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) if (!item.empty()) out.push_back(std::stoi(item));
  return out;
}

int main(int argc, char** argv) {
  std::string fleet = "";
  std::string dir = "/srv/spark-llm/models/glm53-flash-pico";
  std::string dense = "fp8";
  std::string tok_s = "154820,154822,154827,10,8991,264,13027,729,311,14865,67128,5109,13,154828,10";
  int gen_n = 128;
  int rank = -1;
  int prefill_bench = 0;
  int prefill_chunk = 2048;
  bool use_graph = true;
  bool do_profile = false;
  bool use_dflash2 = false;
  bool check_parity = false;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--fleet" && i + 1 < argc) fleet = argv[++i];
    else if (a == "--dir" && i + 1 < argc) dir = argv[++i];
    else if (a == "--dense" && i + 1 < argc) dense = argv[++i];
    else if (a == "--tokens" && i + 1 < argc) tok_s = argv[++i];
    else if (a == "--gen" && i + 1 < argc) gen_n = std::stoi(argv[++i]);
    else if (a == "--rank" && i + 1 < argc) rank = std::stoi(argv[++i]);
    else if (a == "--prefill-bench" && i + 1 < argc) prefill_bench = std::stoi(argv[++i]);
    else if (a == "--chunk" && i + 1 < argc) prefill_chunk = std::stoi(argv[++i]);
    else if (a == "--no-graph") use_graph = false;
    else if (a == "--profile") do_profile = true;
    else if (a == "--dflash2") use_dflash2 = true;
    else if (a == "--check-parity") check_parity = true;
  }

  comm::Options cop;
  cop.fleet = fleet;
  cop.rank = rank;
  cop.cap = 16ull << 20;
  cop.port = 18624;
  comm::Ring ring(cop);
  const comm::DevChannel ch = ring.dev();

  const std::string glw_path = dir + "/rank" + std::to_string(ch.rank) + "." + dense + ".glw";
  const auto tb0 = std::chrono::steady_clock::now();
  glm53f::Options opt;
  opt.max_slots = 4;
  opt.kv_pages = 4096;
  opt.max_pages_per_slot = 4096;
  opt.max_prefill_chunk = prefill_chunk;
  glm53f::Model model;
  model.init(glw_path, ch, opt);
  const double boot_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tb0).count();
  if (ch.rank == 0) printf("[rank 0] Loaded %s in %.2f s\n", glw_path.c_str(), boot_s);

  dflash2::Drafter drafter;
  if (use_dflash2) {
    const std::string df_path = dir + "/dflash2_rank" + std::to_string(ch.rank) + ".glw";
    const auto td0 = std::chrono::steady_clock::now();
    drafter.init(df_path, ch, model.embed_tokens(), model.lm_head(), 4);
    const double df_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
    if (ch.rank == 0) printf("[rank 0] Loaded %s in %.2f s\n", df_path.c_str(), df_s);
  }

  cudaStream_t st;
  CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  model.reset_slot(0, st);
  if (use_dflash2) drafter.reset_slot(0, st);
  CUDA_CHECK(cudaStreamSynchronize(st));

  glm53f::Sampling sp;
  sp.temperature = 0.f;
  int32_t next_tok = 0;

  if (do_profile && prefill_bench == 0) {
    for (int M : {1, 2, 4, 8}) {
      int32_t *d_t, *d_o; int *d_p, *d_s;
      CUDA_CHECK(cudaMalloc(&d_t, M*4)); CUDA_CHECK(cudaMalloc(&d_o, M*4));
      CUDA_CHECK(cudaMalloc(&d_p, M*4)); CUDA_CHECK(cudaMalloc(&d_s, M*4));
      std::vector<int32_t> ht(M); std::vector<int> hp(M), hs(M, 0);
      for (int i = 0; i < M; ++i) { ht[i] = 1000 + i * 7919; hp[i] = 64 + i; }
      CUDA_CHECK(cudaMemcpy(d_t, ht.data(), M*4, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_p, hp.data(), M*4, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_s, hs.data(), M*4, cudaMemcpyHostToDevice));
      model.reset_slot(0, st);
      model.step(d_t, d_p, d_s, M, sp, d_o, st, 128);
      CUDA_CHECK(cudaStreamSynchronize(st));
      auto pf = model.profile_step(d_t, d_p, d_s, M, sp, d_o, st, 128, false);
      if (ch.rank == 0) {
        float tot = pf.mhc_compute + pf.mhc_ar + pf.kda + pf.dsa + pf.attn_ar +
                    pf.dense_mlp + pf.moe_route + pf.moe_shared + pf.moe_routed + pf.mlp_ar + pf.lm_head;
        printf("[rank 0] Decode Profile M=%d (sum=%.2f ms = %.1f step/s):\n"
               "  mhc_compute=%.2f  mhc_ar=%.2f\n"
               "  kda(34L)=%.2f     dsa(11L)=%.2f    attn_ar=%.2f\n"
               "  dense(3L)=%.2f    route(42L)=%.2f  shared(42L)=%.2f  routed(42L)=%.2f  mlp_ar=%.2f  lm_head=%.2f\n",
               M, tot, 1000.0f/tot, pf.mhc_compute, pf.mhc_ar, pf.kda, pf.dsa, pf.attn_ar,
               pf.dense_mlp, pf.moe_route, pf.moe_shared, pf.moe_routed, pf.mlp_ar, pf.lm_head);
      }
      cudaFree(d_t); cudaFree(d_o); cudaFree(d_p); cudaFree(d_s);
    }
    cudaStreamDestroy(st); model.destroy(); return 0;
  }

  if (prefill_bench > 0) {
    std::vector<int32_t> big(prefill_bench);
    for (int i = 0; i < prefill_bench; ++i) big[i] = 100 + (i * 7919) % 50000;
    model.prefill(big.data(), std::min(256, prefill_bench), 0, 0, sp, &next_tok, st);
    model.reset_slot(0, st);
    CUDA_CHECK(cudaStreamSynchronize(st));
    const auto tp0 = std::chrono::steady_clock::now();
    model.prefill(big.data(), prefill_bench, 0, 0, sp, &next_tok, st);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
    if (ch.rank == 0) {
      printf("[rank 0] Prefill bench T=%d (chunk=%d): %.1f ms (%.1f tok/s, next=%d)\n",
             prefill_bench, prefill_chunk, ms, prefill_bench / (ms / 1e3), next_tok);
    }
    if (do_profile) {
      int n = std::min(prefill_chunk, prefill_bench);
      int32_t* d_t; int *d_p, *d_s;
      CUDA_CHECK(cudaMalloc(&d_t, n * 4)); CUDA_CHECK(cudaMalloc(&d_p, n * 4)); CUDA_CHECK(cudaMalloc(&d_s, n * 4));
      std::vector<int> hp(n), hs(n, 0);
      for (int i = 0; i < n; ++i) hp[i] = i;
      CUDA_CHECK(cudaMemcpy(d_t, big.data(), n * 4, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_p, hp.data(), n * 4, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_s, hs.data(), n * 4, cudaMemcpyHostToDevice));
      model.reset_slot(0, st);
      auto pf = model.profile_step(d_t, d_p, d_s, n, sp, nullptr, st, n, true);
      if (ch.rank == 0) {
        float tot = pf.mhc_compute + pf.mhc_ar + pf.kda + pf.dsa + pf.attn_ar +
                    pf.dense_mlp + pf.moe_route + pf.moe_shared + pf.moe_routed + pf.mlp_ar;
        printf("[rank 0] Prefill Profile M=%d (sum=%.1f ms = %.1f tok/s):\n"
               "  mhc_compute=%.1f  mhc_ar=%.1f\n"
               "  kda(34L)=%.1f     dsa(11L)=%.1f    attn_ar=%.1f\n"
               "  dense(3L)=%.1f    route(42L)=%.1f  shared(42L)=%.1f  routed(42L)=%.1f  mlp_ar=%.1f\n",
               n, tot, n / (tot / 1e3), pf.mhc_compute, pf.mhc_ar, pf.kda, pf.dsa, pf.attn_ar,
               pf.dense_mlp, pf.moe_route, pf.moe_shared, pf.moe_routed, pf.mlp_ar);
      }
      cudaFree(d_t); cudaFree(d_p); cudaFree(d_s);
    }
    model.reset_slot(0, st);
    CUDA_CHECK(cudaStreamSynchronize(st));
  }

  auto prompt = parse_csv(tok_s);
  std::vector<int32_t> golden;

  // Undrafted run (always if !use_dflash2, or if --check-parity is requested)
  if (!use_dflash2 || check_parity) {
    model.reset_slot(0, st);
    const auto tp0 = std::chrono::steady_clock::now();
    model.prefill(prompt.data(), (int)prompt.size(), 0, 0, sp, &next_tok, st);
    const double pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
    golden.push_back(next_tok);

    int32_t *d_tok = nullptr, *d_out = nullptr;
    int *d_pos = nullptr, *d_slot = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tok, 4)); CUDA_CHECK(cudaMalloc(&d_out, 4));
    CUDA_CHECK(cudaMalloc(&d_pos, 4)); CUDA_CHECK(cudaMalloc(&d_slot, 4));
    CUDA_CHECK(cudaMemset(d_slot, 0, 4));
    cudaGraph_t gr = nullptr; cudaGraphExec_t ge = nullptr;

    int pos = (int)prompt.size();
    const auto td0 = std::chrono::steady_clock::now();
    for (int i = 1; i < gen_n; ++i) {
      CUDA_CHECK(cudaMemcpyAsync(d_tok, &next_tok, 4, cudaMemcpyHostToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(d_pos, &pos, 4, cudaMemcpyHostToDevice, st));
      if (use_graph && pos < dsa::kTopK) {
        if (!ge) {
          CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
          model.step(d_tok, d_pos, d_slot, 1, sp, d_out, st, dsa::kTopK);
          CUDA_CHECK(cudaStreamEndCapture(st, &gr));
          CUDA_CHECK(cudaGraphInstantiate(&ge, gr, 0));
        }
        CUDA_CHECK(cudaGraphLaunch(ge, st));
      } else {
        model.step(d_tok, d_pos, d_slot, 1, sp, d_out, st, pos + 1);
      }
      CUDA_CHECK(cudaMemcpyAsync(&next_tok, d_out, 4, cudaMemcpyDeviceToHost, st));
      CUDA_CHECK(cudaStreamSynchronize(st));
      golden.push_back(next_tok);
      ++pos;
      if (next_tok == 154820 || next_tok == 154827 || next_tok == 154829) break;
    }
    const double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
    if (ch.rank == 0) {
      const int ndec = (int)golden.size() - 1;
      printf("[rank 0] Undrafted Prefill %zu tok: %.2f ms (%.1f tok/s)\n", prompt.size(), pf_ms, prompt.size() / (pf_ms / 1e3));
      printf("[rank 0] Undrafted Decode  %d tok: %.2f ms (%.2f ms/tok, %.2f tok/s, graph=%d)\n",
             ndec, dec_ms, ndec > 0 ? dec_ms / ndec : 0.0, ndec > 0 ? ndec / (dec_ms / 1e3) : 0.0, (int)use_graph);
    }
    if (ge) cudaGraphExecDestroy(ge);
    if (gr) cudaGraphDestroy(gr);
    cudaFree(d_tok); cudaFree(d_out); cudaFree(d_pos); cudaFree(d_slot);
  }

  // DFlash2 speculative decoding run!
  if (use_dflash2) {
    model.reset_slot(0, st);
    drafter.reset_slot(0, st);
    __nv_bfloat16 *d_tail_taps = nullptr, *d_vtaps = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tail_taps, (size_t)dflash2::kWindow * 5 * glm53f::kH * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_vtaps,     (size_t)dflash2::kBlockSize * 5 * glm53f::kH * sizeof(__nv_bfloat16)));

    int tail_n = 0;
    model.prefill(prompt.data(), (int)prompt.size(), 0, 0, sp, &next_tok, st, d_tail_taps, dflash2::kWindow, &tail_n);
    drafter.ingest_context(d_tail_taps, tail_n, (int)prompt.size() - tail_n, 0, st);
    CUDA_CHECK(cudaStreamSynchronize(st));

    int32_t *d_anchor = nullptr, *d_drafts = nullptr, *d_vtok = nullptr, *d_vout = nullptr;
    int *d_pos_anc = nullptr, *d_vpos = nullptr, *d_vslot = nullptr;
    CUDA_CHECK(cudaMalloc(&d_anchor, 4));
    CUDA_CHECK(cudaMalloc(&d_pos_anc, 4));
    CUDA_CHECK(cudaMalloc(&d_drafts, dflash2::kDraftSteps * 4));
    CUDA_CHECK(cudaMalloc(&d_vtok, dflash2::kBlockSize * 4));
    CUDA_CHECK(cudaMalloc(&d_vout, dflash2::kBlockSize * 4));
    CUDA_CHECK(cudaMalloc(&d_vpos, dflash2::kBlockSize * 4));
    CUDA_CHECK(cudaMalloc(&d_vslot, dflash2::kBlockSize * 4));
    CUDA_CHECK(cudaMemset(d_vslot, 0, dflash2::kBlockSize * 4));

    cudaGraph_t gr_d = nullptr, gr_v = nullptr;
    cudaGraphExec_t ge_d = nullptr, ge_v = nullptr;
    dflash2::SampleCfg dsc;
    dsc.temperature = 0.f;

    std::vector<int32_t> spec_out;
    spec_out.push_back(next_tok);
    int32_t anchor = next_tok;
    int pos = (int)prompt.size();
    int rounds = 0, total_acc = 0;
    double draft_ms_sum = 0.0, verify_ms_sum = 0.0, commit_ms_sum = 0.0;

    // Warmup graph capture on first round, then time remaining rounds!
    auto run_start = std::chrono::steady_clock::now();
    bool timed_started = false;
    int timed_toks = 0;

    while ((int)spec_out.size() < gen_n) {
      if (rounds == 1 && !timed_started) {
        run_start = std::chrono::steady_clock::now();
        timed_started = true;
      }
      const auto t0 = std::chrono::steady_clock::now();
      CUDA_CHECK(cudaMemcpyAsync(d_anchor, &anchor, 4, cudaMemcpyHostToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(d_pos_anc, &pos, 4, cudaMemcpyHostToDevice, st));
      if (use_graph) {
        if (!ge_d) {
          CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
          drafter.propose_dev(d_anchor, d_pos_anc, 0, dsc, d_drafts, st);
          CUDA_CHECK(cudaStreamEndCapture(st, &gr_d));
          CUDA_CHECK(cudaGraphInstantiate(&ge_d, gr_d, 0));
        }
        CUDA_CHECK(cudaGraphLaunch(ge_d, st));
      } else {
        drafter.propose_dev(d_anchor, d_pos_anc, 0, dsc, d_drafts, st);
      }
      int32_t h_drafts[dflash2::kDraftSteps];
      CUDA_CHECK(cudaMemcpyAsync(h_drafts, d_drafts, sizeof(h_drafts), cudaMemcpyDeviceToHost, st));
      CUDA_CHECK(cudaStreamSynchronize(st));
      const auto t1 = std::chrono::steady_clock::now();

      int32_t h_vtok[dflash2::kBlockSize];
      int h_vpos[dflash2::kBlockSize];
      h_vtok[0] = anchor;
      h_vpos[0] = pos;
      for (int k = 0; k < dflash2::kDraftSteps; ++k) {
        h_vtok[1 + k] = h_drafts[k];
        h_vpos[1 + k] = pos + 1 + k;
      }
      CUDA_CHECK(cudaMemcpyAsync(d_vtok, h_vtok, sizeof(h_vtok), cudaMemcpyHostToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(d_vpos, h_vpos, sizeof(h_vpos), cudaMemcpyHostToDevice, st));
      if (use_graph && pos + dflash2::kBlockSize < dsa::kTopK) {
        if (!ge_v) {
          CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
          model.step_verify(d_vtok, d_vpos, d_vslot, dflash2::kBlockSize, sp, d_vout, st, dsa::kTopK, d_vtaps);
          CUDA_CHECK(cudaStreamEndCapture(st, &gr_v));
          CUDA_CHECK(cudaGraphInstantiate(&ge_v, gr_v, 0));
        }
        CUDA_CHECK(cudaGraphLaunch(ge_v, st));
      } else {
        model.step_verify(d_vtok, d_vpos, d_vslot, dflash2::kBlockSize, sp, d_vout, st, pos + dflash2::kBlockSize, d_vtaps);
      }
      int32_t h_vout[dflash2::kBlockSize];
      CUDA_CHECK(cudaMemcpyAsync(h_vout, d_vout, sizeof(h_vout), cudaMemcpyDeviceToHost, st));
      CUDA_CHECK(cudaStreamSynchronize(st));
      const auto t2 = std::chrono::steady_clock::now();

      int matched = 0;
      while (matched < dflash2::kDraftSteps && h_vout[matched] == h_drafts[matched]) ++matched;
      const int commit_n = matched + 1;  // 1..8 new tokens!

      model.commit_verify(0, commit_n, dflash2::kBlockSize, st);
      drafter.ingest_context(d_vtaps, commit_n, pos, 0, st);
      CUDA_CHECK(cudaStreamSynchronize(st));
      const auto t3 = std::chrono::steady_clock::now();

      if (rounds >= 1) {
        draft_ms_sum  += std::chrono::duration<double, std::milli>(t1 - t0).count();
        verify_ms_sum += std::chrono::duration<double, std::milli>(t2 - t1).count();
        commit_ms_sum += std::chrono::duration<double, std::milli>(t3 - t2).count();
        timed_toks += commit_n;
      }
      ++rounds;
      total_acc += commit_n;

      bool hit_stop = false;
      for (int k = 0; k < commit_n && (int)spec_out.size() < gen_n; ++k) {
        spec_out.push_back(h_vout[k]);
        if (h_vout[k] == 154820 || h_vout[k] == 154827 || h_vout[k] == 154829) { hit_stop = true; break; }
      }
      anchor = h_vout[commit_n - 1];
      pos += commit_n;
      if (hit_stop) break;
    }
    const double steady_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - run_start).count();
    if (ch.rank == 0) {
      const int sr = std::max(1, rounds - 1);
      printf("[rank 0] DFlash2: %zu tok in %d rounds (mean_acc=%.2f tok/round | steady %.2f tok/s | draft=%.2fms verify=%.2fms commit=%.2fms)\n",
             spec_out.size() - 1, rounds, (double)total_acc / std::max(1, rounds),
             timed_toks / (steady_ms / 1e3), draft_ms_sum / sr, verify_ms_sum / sr, commit_ms_sum / sr);
      if (check_parity) {
        int ncmp = (int)std::min(golden.size(), spec_out.size());
        int diffs = 0;
        for (int i = 0; i < ncmp; ++i) {
          if (golden[i] != spec_out[i]) {
            if (diffs < 5) printf("  MISMATCH at idx=%d: golden=%d spec=%d\n", i, golden[i], spec_out[i]);
            ++diffs;
          }
        }
        printf("[rank 0] DFlash2 Greedy Parity vs Undrafted (%d tok): %s (diffs=%d)\n",
               ncmp, diffs == 0 ? "EXACT PASS" : "DIFF", diffs);
      }
    }
    if (ge_d) cudaGraphExecDestroy(ge_d);
    if (gr_d) cudaGraphDestroy(gr_d);
    if (ge_v) cudaGraphExecDestroy(ge_v);
    if (gr_v) cudaGraphDestroy(gr_v);
    cudaFree(d_tail_taps); cudaFree(d_vtaps); cudaFree(d_anchor); cudaFree(d_pos_anc);
    cudaFree(d_drafts); cudaFree(d_vtok); cudaFree(d_vout); cudaFree(d_vpos); cudaFree(d_vslot);
    drafter.destroy();
  }

  cudaStreamDestroy(st);
  model.destroy();
  return 0;
}
