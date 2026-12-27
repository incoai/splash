#pragma once

#include "engine/Cache.hpp"
#include "engine/KvPool.hpp"
#include "model/WeightMemory.hpp"

#include <cstdint>
#include <string>

namespace splash::engine {

// Releases and restores the KV pool and prefix cache of a resident target on idle or manual memory release.
class ResidentKvMemory final : public model::WeightMemory {
public:
  ResidentKvMemory(KvPool &pool, Cache &cache) noexcept : pool_(pool), cache_(cache) {}

  [[nodiscard]] bool released() const noexcept override {
    return pool_.allocatedExtents(kv::PageForm::Full) == 0;
  }

  void release() override {
    cache_.setWantedChains({});
    const uint64_t targetBytes = pool_.allocatedBytes();
    if (!targetBytes) return;
    VictimQuery query;
    query.need.bytes = targetBytes;
    query.lackingBytes = targetBytes;
    query.rights.units = true;
    query.rights.inUse = true;
    query.rights.certainReuse = TakeRights::CertainReuse::All;
    query.rights.reserves = TakeRights::Reserves::NextExtent;
    while (const auto victim = cache_.peek(query, nullptr)) {
      if (!cache_.take(query, *victim).gave()) break;
    }
    static_cast<void>(cache_.releaseEmptyExtents(false));
  }

  [[nodiscard]] bool restore(const metal::AllocationAdmission &) override {
    const metal::AllocationResult restored = pool_.fillRunway(kv::PageForm::Full);
    if (!restored)
      throw metal::MetalAllocationError(
          "unable to restore KV history: " + std::string(metal::allocationFailureName(restored.failure)),
          restored.failure);
    return true;
  }

private:
  KvPool &pool_;
  Cache &cache_;
};

} // namespace splash::engine
