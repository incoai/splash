#pragma once

// Adapters that expose the model's elastic memories to the engine as ElasticPools.

#include "model/ElasticPool.hpp"
#include "model/ExpertStore.hpp"
#include "model/KvBlockCache.hpp"
#include "model/QwenState.hpp"
#include "ops/AneSplit.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <utility>

namespace splash::model {

// Calls `releaseOne`, which returns a unit's bytes or 0 when none is left, until `bytes` are released.
template <class ReleaseOne> uint64_t releaseUnits(uint64_t bytes, ReleaseOne releaseOne) {
  uint64_t released = 0;
  while (released < bytes) {
    const uint64_t unit = releaseOne();
    if (!unit) break;
    released += unit;
  }
  return released;
}

// The store of streamed experts. A unit is an elastic chunk. Released while idle, it holds nothing, not even its floor.
class ExpertStorePool final : public ElasticPool {
public:
  explicit ExpertStorePool(ExpertStore &store) noexcept : store_(store) {}

  [[nodiscard]] PoolState state() const override {
    const ExpertStoreStats stats = store_.stats();
    return {.name = "experts",
            .floorBytes = stats.liveBytes ? stats.floorBytes : 0,
            .currentBytes = stats.liveBytes,
            .capBytes = stats.capBytes,
            .releaseUnitBytes = stats.releaseUnits.empty() ? 0 : stats.releaseUnits.front(),
            .releaseUnits = stats.releaseUnits,
            .growUnitBytes = stats.growUnitBytes,
            .lent = stats.lent};
  }
  uint64_t release(uint64_t bytes) override {
    return releaseUnits(bytes, [this] { return store_.releaseAboveFloor(); });
  }
  metal::AllocationResult grow(const metal::AllocationAdmission &admit) override {
    return store_.growTowardCap(admit);
  }

private:
  ExpertStore &store_;
};

// The hot block cache of spilled K/V. A unit is an extent; the floor is that of the lanes decoding over Index pages.
class HotBlocksPool final : public ElasticPool {
public:
  explicit HotBlocksPool(KvBlockCache &cache) noexcept : cache_(cache) {}

  [[nodiscard]] PoolState state() const override {
    const KvBlockCacheStats stats = cache_.stats();
    const uint64_t extent = cache_.extentBytes();
    return {.name = "hot_kv",
            .floorBytes = stats.floorBytes,
            .currentBytes = stats.bytes,
            .capBytes = std::max(stats.targetBytes, stats.bytes),
            .releaseUnitBytes = stats.bytes > stats.floorBytes ? extent : 0,
            .growUnitBytes = stats.lanes && stats.bytes < stats.targetBytes ? extent : 0,
            .rebuildOnly = !cache_.readsAboveFloor()};
  }
  uint64_t release(uint64_t bytes) override {
    return releaseUnits(bytes, [this] { return cache_.releaseAboveFloor(); });
  }
  metal::AllocationResult grow(const metal::AllocationAdmission &admit) override {
    return cache_.growTowardTarget(admit);
  }

private:
  KvBlockCache &cache_;
};

// The SSD cache's state staging: one unit, held only while the tier takes cache writes.
class StateStagingPool final : public ElasticPool {
public:
  explicit StateStagingPool(QwenStateStorage &states) noexcept : states_(states) {}

  [[nodiscard]] PoolState state() const override { return states_.stagingState(); }
  uint64_t release(uint64_t bytes) override { return bytes ? states_.releaseStaging() : 0; }
  metal::AllocationResult grow(const metal::AllocationAdmission &admit) override {
    return states_.growStaging(admit);
  }

private:
  QwenStateStorage &states_;
};

// The Neural Engine split's memory as an elastic pool of one unit. A request may take it from step 6 of the ledger's
// order on, as the GPU then runs the split's work alone until the unit grows back. A split that stopped gives it back.
class AneSplitPool final : public ElasticPool {
public:
  // `split` is empty until the start set it up; `idle` tells whether the weights are released for idleness, when nothing
  // is loaded on the Neural Engine.
  AneSplitPool(const std::unique_ptr<ops::AneSplit> &split, std::function<bool()> idle)
      : split_(split), idle_(std::move(idle)) {}

  [[nodiscard]] PoolState state() const override {
    const uint64_t bytes = split_ ? split_->elasticBytes() : 0;
    const bool gone = !split_ || split_->gaveBack(), stopped = split_ && split_->retired();
    return {.name = "neural_engine",
            .currentBytes = gone ? 0 : bytes,
            .capBytes = stopped ? 0 : bytes,
            .releaseUnitBytes = !gone && split_->canGiveBack() ? bytes : 0,
            .growUnitBytes = gone && !stopped && !idle_() ? bytes : 0};
  }
  uint64_t release(uint64_t bytes) override { return bytes && split_ ? split_->giveBack() : 0; }
  metal::AllocationResult grow(const metal::AllocationAdmission &admit) override {
    return split_ ? split_->takeBack(admit) : metal::AllocationResult{};
  }

private:
  const std::unique_ptr<ops::AneSplit> &split_;
  std::function<bool()> idle_;
};

} // namespace splash::model
