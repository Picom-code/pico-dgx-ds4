// The prefill interleave (--prefill-chunk, docs/batching.md "The prefill interleave"): while other
// requests decode, a request's first run prefills in chunks of at most --prefill-chunk rows, and after
// each chunk but the last the requests decoding run a few tokens (--prefill-decode), so a long prompt no
// longer stops every stream for its whole prefill. Without requests decoding, or with --prefill-chunk 0,
// the chunks are --prefill-rows, as before. Pure logic, so tests/interleave_test.cpp checks it on a host.
#pragma once
#include <algorithm>

namespace srv {

struct ChunkPlan {
  int rows = 0;        // the chunk's rows, positions [pos, pos + rows)
  bool yield = false;  // the requests decoding run after it (never after the prompt's last chunk)
};

// The chunk at pos of a prompt that ends at n (pos < n). prefill_rows: the chunk size without the
// interleave (the prefill path's buffers hold that many rows); chunk: --prefill-chunk (0: off);
// decoders: requests other than this one decode (live in their slots). A tail of at most half a chunk
// joins the chunk before it (when the prefill buffers hold both): a yield just before the end would only
// delay this request's first token.
inline ChunkPlan plan_chunk(int pos, int n, int prefill_rows, int chunk, bool decoders) {
  ChunkPlan p;
  const int left = n - pos;
  if (left <= 0) return p;
  if (chunk <= 0 || !decoders || chunk >= prefill_rows) {
    // off, alone, or chunks as large as the buffers: today's chunking; with requests decoding a large
    // --prefill-chunk still yields between --prefill-rows chunks
    p.rows = std::min(prefill_rows, left);
    p.yield = chunk > 0 && decoders && p.rows < left;
    return p;
  }
  p.rows = left <= chunk + chunk / 2 && left <= prefill_rows ? left : chunk;
  p.yield = p.rows < left;
  return p;
}

}  // namespace srv
