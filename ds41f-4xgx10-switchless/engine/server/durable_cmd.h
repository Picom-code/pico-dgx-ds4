// All-rank durable ordinary checkpoints. No request content or error text is logged.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

#include "model/durable_load_result.h"

namespace srv::durable {
using LoadResult = model::DurableLoadResult;
using LoadVotes = std::array<LoadResult, 4>;

inline const char* load_result_name(LoadResult result) {
  switch (result) {
    case LoadResult::Ok: return "ok";
    case LoadResult::Precondition: return "precondition";
    case LoadResult::FileOpenOrMetadata: return "file_open_or_metadata";
    case LoadResult::FileReadOrBlockChecksum: return "file_read_or_block_checksum";
    case LoadResult::LayoutOrHeaderChecksum: return "layout_or_header_checksum";
    case LoadResult::PoolHeadroom: return "pool_headroom";
    case LoadResult::PoolFragmentation: return "pool_fragmentation";
    case LoadResult::DeviceStaging: return "device_staging";
    case LoadResult::SnapshotValidation: return "snapshot_validation";
  }
  return "unknown";
}

constexpr int32_t save = 22, load = 23, drop = 24;
template<class Ring> bool vote(Ring& ring, bool yes) {
  const int32_t mine = yes ? 1 : 0;
  int32_t all[4]{};
  ring.allgather_host(&mine, all, sizeof mine);
  return std::all_of(all, all + 4, [](int32_t v) { return v == 1; });
}
template<class Ring>
bool vote_load(Ring& ring, LoadResult mine, LoadVotes* refusals) {
  const auto status = static_cast<int32_t>(mine);
  std::array<int32_t, 4> all{};
  ring.allgather_host(&status, all.data(), sizeof status);
  const bool accepted = std::all_of(all.begin(), all.end(), [](int32_t result) {
    return result == static_cast<int32_t>(LoadResult::Ok);
  });
  if (!accepted && refusals) {
    std::transform(all.begin(), all.end(), refusals->begin(),
                   [](int32_t result) { return static_cast<LoadResult>(result); });
  }
  return accepted;
}
template<class Model> bool restartable(Model& m, int h, int snap) {
  if (h <= 0 || (snap & ~1) <= 0) return false;
  const auto info = m.state_info(h);
  return info.saved >= (snap & ~1) && std::find(info.snaps.begin(), info.snaps.end(), snap) != info.snaps.end();
}
// Save false owns no new file; save true owns only its newly published file.
// Load h must be absent on every rank. Never free a preexisting handle on refusal.
template<class Model, class Ring>
bool run(Model& m, Ring& ring, int32_t op, int h, uint64_t generation, int snap, bool encoder_only,
         LoadVotes* refusals = nullptr) {
  if (!vote(ring, generation != 0 && (op == save || op == load || op == drop))) return false;
  if (op == drop) { m.state_durable_drop(generation); return vote(ring, true); }
  if (op == save) {
    if (!vote(ring, restartable(m, h, snap))) return false;
    const bool ok = m.state_durable_save(h, generation, snap, encoder_only);
    const bool committed = vote(ring, ok);
    if (!committed && ok) m.state_durable_drop(generation);
    return vote(ring, committed);
  }
  const auto handles = m.state_sessions();
  const bool fresh = h > 0 && (snap & ~1) > 0 &&
      std::find(handles.begin(), handles.end(), h) == handles.end();
  if (!vote_load(ring, fresh ? LoadResult::Ok : LoadResult::Precondition, refusals)) return false;
  auto result = m.state_durable_load(h, generation, snap, encoder_only);
  if (result == LoadResult::Ok && !restartable(m, h, snap)) result = LoadResult::SnapshotValidation;
  const bool complete = vote_load(ring, result, refusals);
  if (!complete) m.state_free(h);
  return vote(ring, complete);
}
template<class Model, class Ring>
bool prune(Model& m, Ring& ring, const std::vector<uint64_t>& committed) {
  auto unique = committed;
  std::sort(unique.begin(), unique.end());
  const bool valid = unique.size() <= 128 && (unique.empty() || unique.front() != 0) &&
      std::adjacent_find(unique.begin(), unique.end()) == unique.end();
  if (!vote(ring, valid)) return false;
  return vote(ring, m.state_durable_prune(committed));
}
}  // namespace srv::durable
