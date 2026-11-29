// 4-rank ring bring-up & greedy generation benchmark for GLM-5.3-Flash!
// Run across all 4 Sparks:
//   ./run_prompt --fleet fleet/sparks-ring.conf --dir /srv/spark-llm/models/glm53-flash-pico --dense fp8 --tokens 154820,154822,... --gen 64
#include "model/model.h"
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
  int gen_n = 64;
  int rank = -1;
  bool use_graph = true;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--fleet" && i + 1 < argc) fleet = argv[++i];
    else if (a == "--dir" && i + 1 < argc) dir = argv[++i];
    else if (a == "--dense" && i + 1 < argc) dense = argv[++i];
    else if (a == "--tokens" && i + 1 < argc) tok_s = argv[++i];
    else if (a == "--gen" && i + 1 < argc) gen_n = std::stoi(argv[++i]);
    else if (a == "--rank" && i + 1 < argc) rank = std::stoi(argv[++i]);
    else if (a == "--no-graph") use_graph = false;
  }

  comm::Options cop;
  cop.fleet = fleet;
  cop.rank = rank;
  cop.cap = 16ull << 20;  // 16 MiB ring buffer -> covers prefill chunks cleanly
  cop.port = 18624;
  comm::Ring ring(cop);
  const comm::DevChannel ch = ring.dev();

  const std::string glw_path = dir + "/rank" + std::to_string(ch.rank) + "." + dense + ".glw";
  const auto tb0 = std::chrono::steady_clock::now();
  glm53f::Options opt;
  opt.max_slots = 4;
  opt.kv_pages = 4096;  // 262K tokens for bring-up test
  opt.max_pages_per_slot = 4096;
  opt.max_prefill_chunk = 1024;
  glm53f::Model model;
  model.init(glw_path, ch, opt);
  const double boot_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tb0).count();
  if (ch.rank == 0) printf("[rank 0] Loaded %s in %.2f s\n", glw_path.c_str(), boot_s);

  cudaStream_t st;
  CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  model.reset_slot(0, st);
  CUDA_CHECK(cudaStreamSynchronize(st));

  auto prompt = parse_csv(tok_s);
  glm53f::Sampling sp;
  sp.temperature = 0.f;
  int32_t next_tok = 0;

  const auto tp0 = std::chrono::steady_clock::now();
  model.prefill(prompt.data(), (int)prompt.size(), 0, 0, sp, &next_tok, st);
  const double pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();

  std::vector<int32_t> generated;
  generated.push_back(next_tok);

  int32_t *d_tok = nullptr, *d_out = nullptr;
  int *d_pos = nullptr, *d_slot = nullptr;
  CUDA_CHECK(cudaMalloc(&d_tok, 4));
  CUDA_CHECK(cudaMalloc(&d_out, 4));
  CUDA_CHECK(cudaMalloc(&d_pos, 4));
  CUDA_CHECK(cudaMalloc(&d_slot, 4));
  CUDA_CHECK(cudaMemset(d_slot, 0, 4));

  // Optional CUDA graph capture for M=1 decode (context <= 2048 dense bucket)
  cudaGraph_t gr = nullptr;
  cudaGraphExec_t ge = nullptr;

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
    generated.push_back(next_tok);
    ++pos;
    if (next_tok == 154820 || next_tok == 154827 || next_tok == 154829) break;
  }
  const double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();

  if (ch.rank == 0) {
    const int ndec = (int)generated.size() - 1;
    printf("[rank 0] Prefill %zu tok: %.2f ms (%.1f tok/s)\n", prompt.size(), pf_ms, prompt.size() / (pf_ms / 1e3));
    printf("[rank 0] Decode  %d tok: %.2f ms (%.2f ms/tok, %.2f tok/s, graph=%d)\n",
           ndec, dec_ms, ndec > 0 ? dec_ms / ndec : 0.0, ndec > 0 ? ndec / (dec_ms / 1e3) : 0.0, (int)use_graph);
    printf("[rank 0] Generated IDs:");
    for (int32_t t : generated) printf(" %d", t);
    printf("\n");
  }

  if (ge) cudaGraphExecDestroy(ge);
  if (gr) cudaGraphDestroy(gr);
  cudaFree(d_tok); cudaFree(d_out); cudaFree(d_pos); cudaFree(d_slot);
  cudaStreamDestroy(st);
  model.destroy();
  return 0;
}
