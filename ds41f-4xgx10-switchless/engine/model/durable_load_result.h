#pragma once
#include <cstdint>

namespace model {

// Internal ordinary checkpoint restore stages. These carry no request data.
enum class DurableLoadResult : int32_t {
  Ok = 1,
  Precondition,
  FileOpenOrMetadata,
  FileReadOrBlockChecksum,
  LayoutOrHeaderChecksum,
  PoolHeadroom,
  PoolFragmentation,
  DeviceStaging,
  SnapshotValidation,
};

}  // namespace model
