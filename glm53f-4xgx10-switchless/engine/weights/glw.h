// GLM-5.3-Flash rank weight container (.glw): 4 KiB-aligned entries, CRC32C per tensor, TP=4 sharded.
#pragma once
#include <cstdint>
#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

namespace glw {

inline constexpr char kMagic[8] = {'G', '5', '3', 'F', 'W', '1', '\0', '\0'};
inline constexpr uint32_t kVersion = 1;
inline constexpr uint64_t kAlign = 4096;

enum TensorFmt : uint32_t {
  kF32 = 0,
  kBF16 = 1,
  kBF16T = 2,      // 8x64 lane-tiled BF16 for kda::linear_mat
  kFP8_B128 = 3,   // 8x64 lane-tiled E4M3 (scales stored in separate "<name>.s" kF32 tensor)
  kNVFP4 = 4,      // gx::FmtNVFP4 blocks (2304 B per 8x512 block)
  kMatDesc = 5,    // gx::MatDesc array
  kNVFP4_B16 = 6,  // 8x64 lane-tiled NVFP4 block-16 (288 B/blk, tensor scale2 in Entry::scale2)
  kFP8_ROW = 7,    // 8x64 lane-tiled E4M3 with per-row F32 scales "<name>.s" [N]
};

struct alignas(64) Header {
  char magic[8];
  uint32_t version;
  uint32_t rank;
  uint32_t nranks;
  uint32_t dense_fmt;  // 0 = BF16, 1 = FP8_B128 (for KDA q/k/v/o + shared experts; DSA stays BF16)
  uint32_t n_entries;
  uint32_t rsv0;
  uint64_t toc_offset;
  uint64_t total_bytes;
  uint8_t pad[16];
};
static_assert(sizeof(Header) == 64, "Header is 64 B");

struct alignas(128) Entry {
  char name[72];
  uint64_t offset;
  uint64_t bytes;
  uint32_t fmt;
  uint32_t rows;
  uint32_t cols;
  float scale2;
  uint32_t crc32;
  uint32_t rsv[5];
};
static_assert(sizeof(Entry) == 128, "Entry is 128 B");

uint32_t crc32c_sw(const void* data, size_t len, uint32_t seed = 0);

struct RankWeights {
  Header hdr{};
  std::vector<Entry> entries;
  std::unordered_map<std::string, size_t> index;
  void* dev_base = nullptr;
  size_t dev_bytes = 0;

  // Loads rank file from disk directly into GPU unified memory (cudaMalloc + parallel pread),
  // optionally verifying CRC32C of every tensor.
  static RankWeights load(const std::string& path, bool verify_crc = false);
  void free();

  const Entry& entry(const std::string& name) const;
  bool has(const std::string& name) const { return index.count(name) > 0; }
  const void* ptr(const std::string& name) const;
  template <class T>
  const T* ptr_as(const std::string& name) const {
    return reinterpret_cast<const T*>(ptr(name));
  }
};

}  // namespace glw
