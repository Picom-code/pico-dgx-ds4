// Front-end <-> rank-0 protocol over a Unix stream socket for GLM-5.3-Flash Pico engine.
// Wire-compatible with Pico ds41f frontend protocol (kImageDim=4096, kImageTokenId=154854).
#pragma once
#include <cstddef>
#include <cstdint>

namespace fe {

constexpr uint32_t kVersion = 2;
constexpr const char* kDefaultSocket = "/tmp/glm53f-engine.sock";

enum MsgType : uint16_t {
  kHello = 0x01,        // HelloFe
  kSubmit = 0x02,       // SubmitHeader, uint32 stop_ids[], uint32 prompt[], [uint32 pred[]], [n_images, ImageSpan[], bf16 rows[]]
  kCancel = 0x03,       // Cancel
  kRelease = 0x04,      // Release
  kHelloEngine = 0x81,  // HelloEngine, char name[name_len]
  kTokens = 0x82,       // TokensHeader, uint32 ids[n], [float logprob[n]], [TopLogprob top[n * n_top]]
  kDone = 0x83,         // DoneHeader, char error[error_len]
};

struct FrameHeader {
  uint32_t size;
  uint16_t type;
  uint16_t reserved;
};

struct HelloFe {
  uint32_t version;
  uint32_t reserved;
};

enum SubmitFlags : uint32_t {
  kFlagSeed = 1,
  kFlagKeep = 2,
  kFlagLogprobs = 4,
  kFlagImages = 8,
  kFlagPrediction = 16,
};

struct ImageSpan {
  uint32_t start;
  uint32_t rows;
  uint64_t hash;
};
constexpr int kImageDim = 4096;
constexpr uint32_t kMaxImages = 100;
constexpr uint32_t kMaxImageRows = 8000;
constexpr uint32_t kImageTokenId = 154854;

struct SubmitHeader {
  uint64_t req_id;
  uint64_t session_id;
  uint64_t base_session_id;
  uint64_t seed;
  float temperature;
  float top_p;
  uint32_t top_k;
  uint32_t max_new_tokens;
  uint32_t flags;
  uint32_t n_top_logprobs;
  uint32_t prefix_hint;
  uint32_t n_stop_ids;
  uint32_t n_prompt;
  uint32_t reserved;  // kFlagPrediction: prediction token count
};

struct Cancel {
  uint64_t req_id;
};

struct Release {
  uint64_t session_id;
};

struct HelloEngine {
  uint32_t version;
  uint32_t max_context;
  uint32_t vocab_size;
  uint32_t eos_id;
  uint32_t max_sessions;
  uint32_t name_len;
};

enum TokensFlags : uint32_t {
  kTokLogprobs = 1,
  kTokTop = 2,
};

struct TokensHeader {
  uint64_t req_id;
  uint32_t n;
  uint32_t flags;
};

struct TopLogprob {
  uint32_t id;
  float logprob;
};

enum DoneReason : uint32_t {
  kStop = 0,
  kLength = 1,
  kCancelled = 2,
  kContext = 3,
  kError = 4,
};

struct DoneHeader {
  uint64_t req_id;
  uint32_t reason;
  uint32_t prompt_tokens;
  uint32_t cached_tokens;
  uint32_t completion_tokens;
  uint64_t queue_us;
  uint64_t prefill_us;
  uint64_t decode_us;
  uint32_t error_len;
  uint32_t reserved;
};

static_assert(sizeof(FrameHeader) == 8);
static_assert(sizeof(HelloFe) == 8);
static_assert(sizeof(SubmitHeader) == 72);
static_assert(sizeof(HelloEngine) == 24);
static_assert(sizeof(TokensHeader) == 16);
static_assert(sizeof(TopLogprob) == 8);
static_assert(sizeof(ImageSpan) == 16);
static_assert(sizeof(DoneHeader) == 56);

}  // namespace fe
