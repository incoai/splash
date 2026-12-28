#pragma once

#include "metal/DeviceCapabilities.hpp"
#include "model/Model.hpp"
#include "ops/GDN.hpp"
#include "ops/PagedKv.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace splash::json {
class Writer;
} // namespace splash::json

namespace splash::engine {

inline constexpr uint64_t kMiB = 1024ULL * 1024;
inline constexpr uint64_t kGiB = 1024ULL * 1024 * 1024;
// The context of a typical chat, agent turn and long document.
inline constexpr std::array<uint32_t, 3> kTypicalContextTokens{4096, 16384, 32768};

// What one request needs at the least, with the KV runway of `lanes` lanes; nullopt on overflow.
[[nodiscard]] std::optional<uint64_t>
minimumRequiredBytes(uint64_t fixedBytes, uint64_t laneStateBytes,
                     const kv::Layout &layout, uint32_t lanes) noexcept;

// One request's KV capacity in a budget of `pages` pages, in whole extents.
[[nodiscard]] uint64_t kvCapacityPagesFor(const kv::Layout &layout, uint64_t pages) noexcept;

// Zero without a window. `commandPages` is what a lane's command writes, zero for a prefill chunk's.
[[nodiscard]] constexpr uint32_t kvWindowFloorBlocks(uint32_t windowPages, uint32_t commandPages) noexcept {
  const uint32_t command = commandPages ? commandPages : model::ExecutionLimits::prefillTokenBudget / kv::kPageTokens;
  return windowPages ? windowPages + command + 1 : 0;
}
[[nodiscard]] inline uint32_t kvWindowFloorBlocks(const kv::Layout &layout, uint32_t commandPages) noexcept {
  return layout.windowUnitPages() ? kvWindowFloorBlocks(layout.windowPages(), commandPages) : 0;
}
// The pages of `blocks` blocks, of which `floorBlocks` are whole. kvPageBlocks is the inverse.
[[nodiscard]] constexpr uint64_t kvBlockPages(uint32_t unitPages, uint64_t blocks, uint32_t floorBlocks) noexcept {
  return blocks + uint64_t{unitPages} * std::min<uint64_t>(blocks, floorBlocks);
}
[[nodiscard]] inline uint64_t kvBlockPages(const kv::Layout &layout, uint64_t blocks, uint32_t floorBlocks) noexcept {
  return kvBlockPages(layout.windowUnitPages(), blocks, floorBlocks);
}
[[nodiscard]] uint64_t kvPageBlocks(const kv::Layout &layout, uint64_t pages, uint32_t floorBlocks) noexcept;
// The cached states a streaming plan leaves room for beside one request's K/V; zero without a window.
[[nodiscard]] uint64_t kvCachedStates(const kv::Layout &layout, uint64_t capacityPages) noexcept;
// Bytes in whole extents of `extentPages` pages. kvPagesWithin is the inverse, and counts the lookup index too.
[[nodiscard]] uint64_t kvPagesBytes(const kv::Layout &layout, uint64_t pages, uint32_t extentPages) noexcept;
[[nodiscard]] uint64_t kvPagesWithin(const kv::Layout &layout, uint64_t bytes, uint32_t floorBlocks,
                                     uint32_t extentPages) noexcept;
// The fewest bytes in which kvPagesWithin finds `pages` pages at one page an extent.
[[nodiscard]] uint64_t kvPagesCost(const kv::Layout &layout, uint64_t pages, uint32_t floorBlocks) noexcept;

// Size: a store of exactly `bytes`, or loaded whole if that holds it all. Loaded: a store of `bytes` already sized.
struct StreamedSetting final {
  enum class Mode : uint8_t { Auto, Off, Size, Loaded };
  Mode mode = Mode::Auto;
  uint64_t bytes = 0;

  bool operator==(const StreamedSetting &) const = default;
};

// allBytes: loaded whole. minimumBytes: the smallest store that streams it. storeBytes: one that holds all of it.
struct StreamedPart final {
  uint64_t allBytes = 0;
  uint64_t minimumBytes = 0;
  StreamedSetting setting;
  uint64_t storeBytes = allBytes;
  // It never loads whole (Hy4's Engram table).
  bool streamsOnly = false;
};

// What a model takes, as its files give it before it loads or as it loaded.
struct ModelMemoryFootprint {
  uint64_t targetWeightsBytes = 0;
  uint64_t draftWeightsBytes = 0;
  uint64_t visionWeightsBytes = 0;
  model::ModelMemoryPlan runtime{};
  // The buffer through which a state goes to disk; zero without a disk tier.
  uint64_t stateStagingBytes = 0;
  // The prefill FFN's Neural Engine split.
  uint64_t aneFfnBytes = 0;
  // Host memory, not Metal's, but charged like the weights it stands in for.
  uint64_t streamedTableBytes = 0;
  // The expert store's bytes above its floor, but lent ones: planned but not allocated at the start.
  uint64_t hostHeldBackBytes = 0;
  // Room for cached states beside one request's K/V, only in a plan that streams.
  uint64_t cachedStatesBytes = 0;
  uint64_t restoreStateBytes = 0;
};

// For requests whose K/V lies on the SSD. Readers and tables at the most of any extent size, chosen only later.
struct KvSpillPlan final {
  bool enabled = false;
  // Pages a Spill request keeps Full: its dense history, its tail window, and up to two prefill groups awaiting copies.
  uint32_t densePages = 0;
  uint32_t windowPages = 0;
  uint32_t groupPages = 0;
  uint64_t slotBytes = 0;
  uint64_t laneSlots = 0;
  uint64_t hotFloorBytes = 0;
  uint64_t hotTargetBytes = 0;
  // The hot cache's target, or the floors of the most lanes if those need more.
  uint64_t hotLimitBytes = 0;
  uint32_t stagingBuffers = 0;
  uint64_t stagingBytes = 0;
  uint64_t indexRunwayBytes = 0;
  // The page tables of the hot cache and of each staging buffer.
  uint64_t tableBytes = 0;
  // The context for which the floors hold one Spill request.
  uint32_t floorTokens = 0;
  uint64_t floorBytes = 0;
  // Held from the start whatever the requests do.
  [[nodiscard]] uint64_t heldBytes() const noexcept { return enabled ? indexRunwayBytes + tableBytes : 0; }
  // For one Spill request's readers. More lanes may take more, out of the KV's memory.
  [[nodiscard]] uint64_t readerBytes() const noexcept { return std::max(hotTargetBytes, stagingBytes); }
  // The longest contexts that memory and the SSD cache's room for active KV allow.
  uint32_t memoryTokens = 0;
  uint32_t diskTokens = 0;
};

struct ModelMemoryProfile final {
  std::string name;
  uint32_t maximumContextTokens = 0;
  kv::Layout targetKvLayout;
  ModelMemoryFootprint footprint;
  ops::GdnStateFormat stateFormat = ops::GdnStateFormat::Float32;
  KvSpillPlan spill{};
  // The most pages one lane's prefill command writes; zero for a chunk's.
  uint32_t commandPages = 0;
  uint32_t requestedContextTokens = 0;
  // Whether it loads a draft's weights.
  bool draftWeights = true;

  [[nodiscard]] std::optional<std::string> validationError() const;
  [[nodiscard]] uint64_t fixedRuntimeBytes() const;
};

struct EngineMemoryPolicy {
  // Metal's recommended working set is already safe, so only a small margin stays below it.
  static constexpr uint64_t minimumWorkingSetMarginBytes = 1 * kGiB;
  static constexpr uint32_t workingSetMarginPercent = 2;

  [[nodiscard]] static constexpr uint64_t
  workingSetMarginBytes(uint64_t recommendedWorkingSetBytes) noexcept {
    uint64_t proportional =
        (recommendedWorkingSetBytes / 100) * workingSetMarginPercent +
        ((recommendedWorkingSetBytes % 100) * workingSetMarginPercent) / 100;
    return proportional > minimumWorkingSetMarginBytes
               ? proportional
               : minimumWorkingSetMarginBytes;
  }

  // Unwired share of the Mac's memory under the automatic budget. With nearly all wired, macOS can panic.
  static constexpr uint32_t unwiredFloorPercent = 10;

  // A `maximumMemoryBytes` that the user set is capped by the recommendation alone; zero: automatic.
  [[nodiscard]] static constexpr uint64_t
  hardBudgetBytes(uint64_t recommendedWorkingSetBytes,
                  uint64_t maximumMemoryBytes, uint64_t physicalMemoryBytes) noexcept {
    const uint64_t margin = workingSetMarginBytes(recommendedWorkingSetBytes);
    const uint64_t recommended = recommendedWorkingSetBytes > margin
                                     ? recommendedWorkingSetBytes - margin
                                     : 0;
    if (maximumMemoryBytes)
      return maximumMemoryBytes < recommended ? maximumMemoryBytes : recommended;
    const uint64_t floored = physicalMemoryBytes - physicalMemoryBytes / 100 * unwiredFloorPercent;
    return floored < recommended ? floored : recommended;
  }

  [[nodiscard]] static constexpr uint64_t
  hostAvailableReserveBytes(uint64_t physicalMemoryBytes) noexcept {
    return std::min<uint64_t>(physicalMemoryBytes / 10, 2 * kGiB);
  }
  // Left to other applications by growth that no request in service needs, such as the cache.
  [[nodiscard]] static constexpr uint64_t
  hostSpareReserveBytes(uint64_t physicalMemoryBytes) noexcept {
    return std::clamp<uint64_t>(physicalMemoryBytes / 100 * 7, 2 * kGiB, 7 * kGiB);
  }
};

enum class BudgetErrorCode {
  None,
  InvalidDeviceCapabilities,
  InvalidModelSpec,
  WorkingSetTooSmall,
  ArithmeticOverflow,
  KvPoolDoesNotFit,
};

// The longest context by each limit; `asked` is --max-context, zero for none.
struct ContextBounds final {
  uint32_t window = 0;
  uint32_t resident = 0;
  uint32_t spilled = 0;
  uint32_t disk = 0;
  uint32_t asked = 0;

  [[nodiscard]] uint32_t maximum() const noexcept;
  // "asked", "model", "memory" or "disk".
  [[nodiscard]] std::string_view bound() const noexcept;
};

// The model's footprint and what the budget makes of it.
struct EngineMemoryBreakdown : ModelMemoryFootprint {
  uint64_t physicalMemoryBytes = 0;
  uint64_t recommendedWorkingSetBytes = 0;
  // The user's ceiling, zero for the automatic one. It never raises the safe one.
  uint64_t configuredMemoryLimitBytes = 0;
  uint64_t workingSetMarginBytes = 0;
  uint64_t hardBudgetBytes = 0;

  // `defaultLanesContextTokens` is what the default number of lanes would serve.
  uint32_t maximumBatchWidth = model::ExecutionLimits::defaultLanes;
  uint32_t defaultLanesContextTokens = 0;
  uint64_t laneStateBytes = 0;
  uint64_t sharedPrefillBytes = 0;
  uint64_t sharedDecodeBytes = 0;
  uint64_t pipelineReserveBytes = model::kPipelineReserveBytes;
  uint64_t runtimeOverheadReserveBytes = model::kRuntimeOverheadReserveBytes;
  uint64_t fixedRuntimeBytes = 0;

  // Lane states, cached states and KV extents all grow from this budget; none is allocated ahead.
  uint64_t dynamicBudgetBytes = 0;

  uint32_t kvPageTokens = 0;
  uint64_t kvPageBytes = 0;
  // The pool grows and shrinks in extents of this size. Never the cache block size.
  uint32_t kvExtentPages = 0;
  uint32_t kvSmallestExtentPages = 0;
  uint64_t kvExtentBytes = 0;
  // One request's KV capacity in whole extents. It says nothing of how many requests run at once.
  uint32_t kvWindowFloorPages = 0;
  uint32_t kvCapacityPages = 0;
  uint64_t kvCapacityBytes = 0;
  uint64_t kvCapacityTokens = 0;
  // A page that holds only its blocks' index.
  uint64_t kvIndexPageBytes = 0;
  KvSpillPlan kvSpill{};
  ContextBounds contextBounds{};

  uint64_t minimumDynamicBytes = 0;
  uint64_t minimumRequiredBytes = 0;
  uint64_t deficitBytes = 0;

  // Requests at once beside one of the served context; what one more needs: a shorter context, or more bytes.
  uint32_t concurrentRequests = 0;
  uint32_t moreRequestsContextTokens = 0;
  uint64_t moreRequestsBytes = 0;
  // Requests that run at once at each of kTypicalContextTokens; zero past the context served.
  std::array<uint32_t, kTypicalContextTokens.size()> typicalRequests{};

  [[nodiscard]] std::string describe() const;
};

struct BudgetValidationStatus {
  bool valid = false;
  BudgetErrorCode code = BudgetErrorCode::None;
  std::string message;
  EngineMemoryBreakdown breakdown;

  [[nodiscard]] std::string describe() const;
};

// What admission needs of the plan to decide which requests spill. residentTokens is for a request that cannot spill.
struct SpillGeometry final {
  uint64_t fullPageBytes = 0;
  uint64_t indexPageBytes = 0;
  uint64_t slotBytes = 0;
  uint32_t residentTokens = 0;
  uint32_t densePages = 0;
  uint32_t windowPages = 0;
  uint32_t groupPages = 0;

  [[nodiscard]] uint64_t residentBytes(uint64_t tokens) const noexcept { return kv::pagesOf(tokens) * fullPageBytes; }
  // Every page's index, and the pages it keeps Full.
  [[nodiscard]] uint64_t spillFloorBytes(uint64_t tokens) const noexcept {
    const uint64_t all = kv::pagesOf(tokens);
    const uint64_t full = std::min<uint64_t>(all, uint64_t{densePages} + windowPages + 2ULL * groupPages);
    return full * fullPageBytes + (all - full) * indexPageBytes;
  }
  [[nodiscard]] uint64_t releasedPageBytes() const noexcept {
    return fullPageBytes - std::min(fullPageBytes, indexPageBytes);
  }
};

// `always` spills every request, for validation. Up to `denseTokens` a row may read its history whole.
struct EngineSpillConfig final {
  bool capable = false;
  bool always = false;
  uint32_t denseTokens = 0;
  SpillGeometry geometry;
};

struct EngineMemoryPlanResult;

class EngineMemoryPlan {
public:
  [[nodiscard]] const EngineMemoryBreakdown &breakdown() const noexcept {
    return breakdown_;
  }
  [[nodiscard]] const ModelMemoryProfile &model() const noexcept { return model_; }
  // The longest request the runtime accepts.
  [[nodiscard]] uint32_t maximumContextTokens() const noexcept;
  [[nodiscard]] SpillGeometry spillGeometry() const noexcept;
  // `lone`: its claims may evict every cached state and shrink the expert store to its floor.
  [[nodiscard]] uint64_t residentTokensBeside(uint64_t besideBytes, bool lone = false) const noexcept;
  // With its lane's state, lookup index and a cycle's scratch.
  [[nodiscard]] uint64_t residentRequestBytes(uint32_t tokens) const noexcept;
  // The parts of a start's warmup that the budget holds beside a KV runway of `runwayPages` pages.
  struct Warmup final {
    uint32_t decodeWidth = 0;
    bool restore = false;
  };
  [[nodiscard]] Warmup warmup(uint32_t runwayPages) const noexcept;
  // Records and returns the context that `defaultLanes` would serve, where it is longer than `servedTokens`.
  uint32_t compareDefaultLanes(const EngineMemoryPlan &defaultLanes, uint32_t servedTokens) noexcept;
  // Records the breakdown's request counts and returns the first.
  uint32_t noteConcurrentRequests(uint32_t servedTokens) noexcept;
  // Whether it runs as many requests at once as `other`, each plan beside a request of its own whole context, and holds
  // the floors of spilled K/V, which are sized before it.
  [[nodiscard]] bool runsAsMany(EngineMemoryPlan other) const;

  friend void writeJson(json::Writer &w, const EngineMemoryPlan &plan);

private:
  EngineMemoryPlan(DeviceCapabilities device, ModelMemoryProfile model,
                   EngineMemoryBreakdown breakdown);

  DeviceCapabilities device_;
  ModelMemoryProfile model_;
  EngineMemoryBreakdown breakdown_;

  friend EngineMemoryPlanResult
  evaluateEngineMemoryPlan(const DeviceCapabilities &,
                           const ModelMemoryProfile &,
                           uint64_t);
};

struct EngineMemoryPlanResult {
  std::optional<EngineMemoryPlan> plan;
  BudgetValidationStatus status;
};

[[nodiscard]] EngineMemoryPlanResult
evaluateEngineMemoryPlan(const DeviceCapabilities &device,
                         const ModelMemoryProfile &model,
                         uint64_t maximumMemoryBytes);

} // namespace splash::engine
