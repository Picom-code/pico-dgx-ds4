// The prefill interleave's chunk plan (interleave.h) on a host, no GPU:
//   c++ -std=c++20 -I engine engine/server/tests/interleave_test.cpp -o /tmp/interleave_test && /tmp/interleave_test
// or the interleave_test target. It walks prompts the way serve.cpp's prefill loop does and checks that
// the chunks cover [q, n) in order, fit the prefill buffers, never yield after the last chunk, keep
// today's chunking when off or alone, and yield as often as the flag says while others decode.
#include "server/interleave.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

using srv::ChunkPlan;
using srv::plan_chunk;

static int failures = 0;
#define CHECK(c)                                                         \
  do {                                                                   \
    if (!(c)) {                                                          \
      std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);           \
      ++failures;                                                        \
    }                                                                    \
  } while (0)

struct Walk {
  std::vector<int> rows;
  int yields = 0;
};

// the prefill loop: decoders(k) says whether others decode before chunk k (they may end between chunks)
template <class F>
static Walk walk(int q, int n, int prefill_rows, int chunk, F decoders) {
  Walk w;
  int pos = q;
  for (int k = 0; pos < n; ++k) {
    const ChunkPlan p = plan_chunk(pos, n, prefill_rows, chunk, decoders(k));
    CHECK(p.rows >= 1);
    CHECK(p.rows <= prefill_rows);
    CHECK(pos + p.rows <= n);
    if (p.rows < 1) break;
    w.rows.push_back(p.rows);
    pos += p.rows;
    CHECK(!(p.yield && pos == n));  // never after the last chunk
    w.yields += p.yield;
  }
  CHECK(pos == n);
  return w;
}

static Walk today(int q, int n, int prefill_rows) {  // serve.cpp before the interleave
  Walk w;
  for (int pos = q; pos < n; pos += w.rows.back()) w.rows.push_back(std::min(prefill_rows, n - pos));
  return w;
}

int main() {
  const auto on = [](int) { return true; };
  const auto off = [](int) { return false; };
  // off (chunk 0) or nobody decoding: today's chunks, no yield
  for (const int n : {1, 7, 8, 9, 4096, 8192, 8193, 93000, 360000})
    for (const int q : {0, 1, 5000}) {
      if (q >= n) continue;
      for (const int pr : {4096, 8192}) {
        const Walk t = today(q, n, pr);
        const Walk a = walk(q, n, pr, 0, on), b = walk(q, n, pr, 2048, off);
        CHECK(a.rows == t.rows && a.yields == 0);
        CHECK(b.rows == t.rows && b.yields == 0);
      }
    }
  // 93k-token prompt, 2048-row chunks while others decode: 45 chunks, the tail of 832 rows joined to the last
  {
    const Walk w = walk(0, 93000, 8192, 2048, on);
    CHECK((int)w.rows.size() == 45);
    CHECK(w.yields == 44);
    CHECK(w.rows.back() == 93000 - 44 * 2048);
    for (size_t i = 0; i + 1 < w.rows.size(); ++i) CHECK(w.rows[i] == 2048);
  }
  // a tail of more than half a chunk stays a chunk of its own
  {
    const Walk w = walk(0, 2048 * 3 + 1500, 8192, 2048, on);
    CHECK((int)w.rows.size() == 4 && w.rows.back() == 1500 && w.yields == 3);
  }
  // a prompt no longer than 1.5 chunks: one chunk, no yield (its first token would only come later)
  {
    const Walk w = walk(0, 3000, 8192, 2048, on);
    CHECK((int)w.rows.size() == 1 && w.yields == 0);
  }
  // a chunk at least --prefill-rows: --prefill-rows chunks, a yield between each while others decode
  {
    const Walk w = walk(0, 360000, 8192, 8192, on);
    CHECK(w.rows == today(0, 360000, 8192).rows);
    CHECK(w.yields == (int)w.rows.size() - 1);
    const Walk x = walk(0, 360000, 8192, 65536, on);
    CHECK(x.rows == w.rows && x.yields == w.yields);
  }
  // a restart point inside the prompt: the chunks start there
  {
    const Walk w = walk(100000, 110000, 8192, 4096, on);
    CHECK((int)w.rows.size() == 2 && w.rows[0] == 4096 && w.rows[1] == 5904 && w.yields == 1);
  }
  // the others end part way: chunks go back to --prefill-rows, without yields
  {
    const Walk w = walk(0, 50000, 8192, 2048, [](int k) { return k < 3; });
    CHECK(w.yields == 3);
    CHECK(w.rows[0] == 2048 && w.rows[2] == 2048 && w.rows[3] == 8192);
  }
  // prefill buffers smaller than the tail join: the tail is cut to them
  {
    const ChunkPlan p = plan_chunk(0, 3000, 2048, 2000, true);
    CHECK(p.rows == 2000 && p.yield);
  }
  if (failures) {
    std::printf("interleave_test: %d failures\n", failures);
    return 1;
  }
  std::printf("interleave_test: ok\n");
  return 0;
}
