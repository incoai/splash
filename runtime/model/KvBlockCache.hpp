#pragma once

// The hot block cache of spilled K/V, which every lane shares; slot s of a layer is place s & 7 of cache page s >> 3.
// The host steps of the command in flight own the directory, the engine thread between commands.

#include "Checked.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/KvExtent.h"
#include "metal/abi/PagedAttention.h"
#include "model/KvReadStats.hpp"
#include "model/Model.hpp"
#include "model/SsdReaders.hpp"
#include "ops/KvSlotFormat.hpp"
#include "ops/PagedAttention.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

namespace splash::model {

struct KvBlockCacheOptions final {
  SparseKvShape shape;
  // The size it grows toward while lanes hold floors.
  uint64_t targetBytes = 0;
  std::shared_ptr<SsdReaders> readers;
  // The pool layout's.
  kv::SlotFormat format;
  uint32_t lanes = ExecutionLimits::defaultLanes;
};

class KvBlockCache final {
public:
  // `layout` and `extentPages` are the pool's. Throws std::invalid_argument for a layout that cannot spill or options
  // that do not fit it.
  KvBlockCache(metal::MetalBackend &backend, metal::AllocationAdmission admission, const kv::Layout &layout,
               uint32_t extentPages, KvBlockCacheOptions options);
  ~KvBlockCache();
  KvBlockCache(const KvBlockCache &) = delete;
  KvBlockCache &operator=(const KvBlockCache &) = delete;
  // The page table's bytes for the most extents it may hold, in either extent size, as the memory plan is made before
  // the pool's.
  [[nodiscard]] static constexpr uint64_t tableBytes(const kv::Layout &layout, const SparseKvShape &shape,
                                                     uint64_t targetBytes, uint32_t lanes) {
    return layout.mostOverExtents([&](uint32_t extentPages) {
      return alignUp(mostPages(layout, extentPages, shape, targetBytes, lanes) * sizeof(SplashKvPage));
    });
  }

  // Between commands: grows the cache to the floors of the lanes that hold one and this one, or refuses with nothing
  // changed.
  [[nodiscard]] ModelMemoryAdmission reserveLane(uint32_t stateLane);
  void releaseLane(uint32_t stateLane) noexcept;
  [[nodiscard]] bool holdsLane(uint32_t stateLane) const;
  // Whether a lane holds a floor and the target is past the floors.
  [[nodiscard]] bool readsAboveFloor() const noexcept;
  // The bytes the floors of `lanes` more lanes need together, past the extents that stay for them.
  [[nodiscard]] uint64_t lanesShortfallBytes(uint32_t lanes) const;
  // Between commands: at most one extent more toward the target.
  [[nodiscard]] metal::AllocationResult growTowardTarget(const metal::AllocationAdmission &admit);
  // Gives back the last extent above the floors and returns its bytes; zero at its floors.
  [[nodiscard]] uint64_t releaseAboveFloor();
  // What the cache grows and gives back at a time.
  [[nodiscard]] uint64_t extentBytes() const noexcept;
  [[nodiscard]] uint64_t floorBytes(uint32_t lanes) const noexcept;

  // A host step that resolves `layer`'s block lists, lane l's from blocks.list + l x laneLists on, and writes their
  // locations. A lane's source is null when none of its pages holds only its index. When `beside` is set, its
  // dispatches run on the GPU while the resolve runs on the CPU; they must not access `locations` or this cache's
  // extents.
  [[nodiscard]] ops::AttentionBlocks addResolve(metal::CommandGraph &graph, uint32_t layer,
                                                std::span<const std::shared_ptr<const KvPageSources>> lanes,
                                                const ops::AttentionBlocks &blocks, uint32_t laneLists,
                                                const metal::MetalBuffer &locations,
                                                std::shared_ptr<KvReadStats> stats,
                                                const std::function<void()> &beside = {});
  // Once the command completed: the blocks its resolves could not read, once for every failed read and lane.
  [[nodiscard]] std::vector<KvReadFailure> takeFailures();

  // Engine thread, once a command completed; returns the bytes its resolves read.
  uint64_t mergeStats(const KvReadStats &stats);
  [[nodiscard]] KvBlockCacheStats stats() const;

private:
  [[nodiscard]] static constexpr uint32_t floorExtents(uint32_t lanes, const SparseKvShape &shape,
                                                       uint32_t extentPages) noexcept {
    const uint64_t extentSlots = uint64_t{extentPages} << SPLASH_ATTENTION_LOCATION_BLOCK_BITS;
    return static_cast<uint32_t>((shape.requiredSlots(lanes) + extentSlots - 1) / extentSlots);
  }
  [[nodiscard]] static constexpr uint32_t targetExtents(const kv::Layout &layout, uint32_t extentPages,
                                                        uint64_t targetBytes) noexcept {
    const uint64_t pages = targetBytes / layout.kvBytesPerModelPage();
    return static_cast<uint32_t>(layout.capacityPages(pages, extentPages) / extentPages);
  }
  [[nodiscard]] static constexpr uint64_t mostPages(const kv::Layout &layout, uint32_t extentPages,
                                                    const SparseKvShape &shape, uint64_t targetBytes,
                                                    uint32_t lanes) noexcept {
    return uint64_t{std::max(targetExtents(layout, extentPages, targetBytes),
                             floorExtents(lanes, shape, extentPages))} *
           extentPages;
  }

  struct Impl;
  std::shared_ptr<Impl> impl_;
};

} // namespace splash::model
