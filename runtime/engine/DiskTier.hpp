#pragma once

#include "engine/CacheDirectory.hpp"
#include "engine/DiskSpace.hpp"
#include "ops/PagedKv.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace splash::engine {

struct RuntimeResourcesConfig;

// `kv` holds one file per kv::Component, base first.
struct PersistentCacheFiles final {
  std::unique_ptr<CacheDirectory> directory;
  std::vector<std::shared_ptr<model::SlotFile>> kv;
  std::shared_ptr<model::SlotFile> states;
};

// All empty when the tier is off; only `kv` is empty when just the KV files could not be made.
struct DiskTier final {
  std::shared_ptr<model::DiskBudget> budget;
  std::shared_ptr<model::SlotFile> states;
  std::vector<std::shared_ptr<model::SlotFile>> kv;
  PersistentCacheFiles persistent;
  std::unique_ptr<DiskSpace> space;
  // Set when the tier is off although it had a quota.
  std::string offReason;
  // What this start deleted of caches that 1.9.2 and older wrote in plain text.
  uint64_t plainDeletedBytes = 0;
};

[[nodiscard]] uint64_t activeRoomBytes(const RuntimeResourcesConfig &config, uint64_t quotaBytes);

// The automatic tier needs room for two states and 1 GiB of KV, but not for a relaunch that spills.
[[nodiscard]] DiskTier openDiskTier(const RuntimeResourcesConfig &config, const std::string &cacheNamespace,
                                    uint64_t quotaBytes, const kv::Layout &kvLayout, uint64_t stateBytes,
                                    bool relaunchSpills, const std::shared_ptr<model::SsdReaders> &readers);

} // namespace splash::engine
