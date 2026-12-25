#pragma once

#include "model/LatencyHistogram.hpp"

#include <cstdint>
#include <vector>

namespace splash::model {

// A block that could not be read for item `lane` of a command.
struct KvReadFailure final {
  uint32_t lane = 0;
  uint64_t block = 0;

  bool operator==(const KvReadFailure &) const = default;
};

// `paged` counts entries on Full pages; a miss is read once for all the lanes
// that listed it; a ghost hit missed a block recently given up.
struct KvReadStats final {
  uint64_t resolves = 0;
  uint64_t entries = 0;
  uint64_t paged = 0;
  uint64_t hits = 0;
  uint64_t misses = 0;
  uint64_t ghostHits = 0;
  uint64_t readBytes = 0;
  uint64_t readFailures = 0;

  KvReadStats &operator+=(const KvReadStats &other) noexcept {
    resolves += other.resolves;
    entries += other.entries;
    paged += other.paged;
    hits += other.hits;
    misses += other.misses;
    ghostHits += other.ghostHits;
    readBytes += other.readBytes;
    readFailures += other.readFailures;
    return *this;
  }
};

struct KvBlockCacheStats final {
  uint64_t bytes = 0;
  uint64_t tableBytes = 0;
  uint64_t targetBytes = 0;
  uint64_t floorBytes = 0;
  uint32_t slotsPerLayer = 0;
  uint32_t lanes = 0;
  KvReadStats reads;
  LatencyStats resolve, read, pickup, work, resume;
};

struct KvStreamResult final {
  std::vector<KvReadFailure> failures;
  uint64_t readBytes = 0;
};

// `read` times a layer's reads from their start to their last page, `wait` the
// commands waiting on them.
struct KvHistoryStreamStats final {
  uint64_t commands = 0;
  uint64_t layers = 0;
  uint64_t pages = 0;
  uint64_t bytes = 0;
  uint64_t stagingBytes = 0;
  uint64_t tableBytes = 0;
  uint32_t buffers = 0;
  LatencyStats read, wait;
};

} // namespace splash::model
