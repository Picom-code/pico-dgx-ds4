#include "weights/glw.h"
#include "common/check.h"
#include <cuda_runtime.h>
#include <fcntl.h>
#include <unistd.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <vector>

namespace glw {

uint32_t crc32c_sw(const void* data, size_t len, uint32_t seed) {
  static uint32_t tbl[256];
  static bool init = false;
  if (!init) {
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int k = 0; k < 8; ++k) c = (c & 1) ? (0x82F63B78u ^ (c >> 1)) : (c >> 1);
      tbl[i] = c;
    }
    init = true;
  }
  uint32_t c = ~seed;
  const uint8_t* p = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < len; ++i) c = tbl[(c ^ p[i]) & 0xFFu] ^ (c >> 8);
  return ~c;
}

static void pread_all(int fd, void* buf, size_t len, uint64_t off) {
  uint8_t* p = static_cast<uint8_t*>(buf);
  size_t done = 0;
  while (done < len) {
    const size_t chunk = std::min<size_t>(len - done, 1ull << 26);
    ssize_t n = ::pread(fd, p + done, chunk, (off_t)(off + done));
    if (n <= 0) {
      fprintf(stderr, "glw::load: pread failed at off=%llu len=%zu\n", (unsigned long long)(off + done), len - done);
      std::abort();
    }
    done += (size_t)n;
  }
}

RankWeights RankWeights::load(const std::string& path, bool verify_crc) {
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    fprintf(stderr, "glw::load: cannot open %s\n", path.c_str());
    std::abort();
  }
#ifdef POSIX_FADV_SEQUENTIAL
  ::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif
  RankWeights rw;
  pread_all(fd, &rw.hdr, sizeof(Header), 0);
  if (std::memcmp(rw.hdr.magic, kMagic, 8) != 0 || rw.hdr.version != kVersion) {
    fprintf(stderr, "glw::load: bad magic/version in %s\n", path.c_str());
    std::abort();
  }
  rw.entries.resize(rw.hdr.n_entries);
  pread_all(fd, rw.entries.data(), rw.entries.size() * sizeof(Entry), rw.hdr.toc_offset);
  for (size_t i = 0; i < rw.entries.size(); ++i) rw.index[rw.entries[i].name] = i;

  rw.dev_bytes = rw.hdr.toc_offset;
  CUDA_CHECK(cudaMalloc(&rw.dev_base, rw.dev_bytes));

  // 8-thread parallel pread into double-buffered pinned host memory + async H2D copy.
  const int kThreads = 8;
  const size_t kChunk = 32ull << 20;  // 32 MiB per chunk (8 * 2 * 32 = 512 MiB pinned transient)
  const uint64_t total_payload = rw.dev_bytes - kAlign;
  const uint64_t n_chunks = (total_payload + kChunk - 1) / kChunk;
  std::atomic<uint64_t> next_chunk{0};

  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));

  std::vector<std::thread> workers;
  workers.reserve(kThreads);
  for (int t = 0; t < kThreads; ++t) {
    workers.emplace_back([&, t]() {
      CUDA_CHECK(cudaSetDevice(dev));
      cudaStream_t st;
      CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
      void* buf[2] = {nullptr, nullptr};
      cudaEvent_t ev[2] = {nullptr, nullptr};
      for (int b = 0; b < 2; ++b) {
        CUDA_CHECK(cudaMallocHost(&buf[b], kChunk));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev[b], cudaEventDisableTiming));
      }
      int cur = 0;
      bool pending[2] = {false, false};
      while (true) {
        const uint64_t ci = next_chunk.fetch_add(1, std::memory_order_relaxed);
        if (ci >= n_chunks) break;
        if (pending[cur]) {
          CUDA_CHECK(cudaEventSynchronize(ev[cur]));
          pending[cur] = false;
        }
        const uint64_t off = kAlign + ci * kChunk;
        const size_t n = (size_t)std::min<uint64_t>(kChunk, rw.dev_bytes - off);
        pread_all(fd, buf[cur], n, off);
        CUDA_CHECK(cudaMemcpyAsync(static_cast<uint8_t*>(rw.dev_base) + off, buf[cur], n,
                                   cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaEventRecord(ev[cur], st));
        pending[cur] = true;
        cur ^= 1;
      }
      CUDA_CHECK(cudaStreamSynchronize(st));
      for (int b = 0; b < 2; ++b) {
        CUDA_CHECK(cudaEventDestroy(ev[b]));
        CUDA_CHECK(cudaFreeHost(buf[b]));
      }
      CUDA_CHECK(cudaStreamDestroy(st));
    });
  }
  for (auto& w : workers) w.join();

  if (verify_crc) {
    std::vector<uint8_t> tmp;
    for (const auto& e : rw.entries) {
      tmp.resize(e.bytes);
      CUDA_CHECK(cudaMemcpy(tmp.data(), static_cast<const uint8_t*>(rw.dev_base) + e.offset, e.bytes, cudaMemcpyDeviceToHost));
      uint32_t got = crc32c_sw(tmp.data(), e.bytes);
      if (got != e.crc32) {
        fprintf(stderr, "glw::load: CRC mismatch on %s (got 0x%08x want 0x%08x)\n", e.name, got, e.crc32);
        std::abort();
      }
    }
  }
  ::close(fd);
  return rw;
}

void RankWeights::free() {
  if (dev_base) cudaFree(dev_base);
  dev_base = nullptr;
  dev_bytes = 0;
  entries.clear();
  index.clear();
}

const Entry& RankWeights::entry(const std::string& name) const {
  auto it = index.find(name);
  if (it == index.end()) {
    fprintf(stderr, "glw: missing tensor '%s'\n", name.c_str());
    std::abort();
  }
  return entries[it->second];
}

const void* RankWeights::ptr(const std::string& name) const {
  const auto& e = entry(name);
  return static_cast<const uint8_t*>(dev_base) + e.offset;
}

}  // namespace glw
