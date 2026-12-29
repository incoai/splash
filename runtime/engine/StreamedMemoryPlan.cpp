#include "engine/StreamedMemoryPlan.hpp"
#include "Checked.hpp"
#include "metal/abi/PagedAttention.h"
#include "model/KvBlockCache.hpp"
#include "model/KvHistoryStream.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace splash::engine {
namespace {

// The context every target keeps resident before the streamed stores may take the rest of the budget.
constexpr uint64_t kResidentAllowanceTokens = 65'536;
// The pages before its open page that a Spill request keeps Full, since a decode reads its latest blocks most.
constexpr uint32_t kSpillWindowPages = 64;

// Every context holds its speculative rows too.
uint64_t kvTokens(uint64_t tokens) noexcept { return tokens + model::ExecutionLimits::speculativeScratchTokens; }

// In whole extents, the worst case over the extent sizes: the plan is made before the pool picks one.
uint64_t extentsBytes(const kv::Layout &layout, uint64_t pages, uint64_t pageBytes) {
  return layout.mostOverExtents(
      [&](uint32_t extentPages) { return (pages + extentPages - 1) / extentPages * extentPages * pageBytes; });
}

// Keep another 8 rows of selections between steps when the budget allows it.
uint64_t hotTarget(const StreamedMemoryInputs &in, uint32_t lanes) {
  const auto &shape = *in.sparseKv;
  const uint64_t slots = shape.requiredSlots(lanes) + uint64_t{8} * shape.selectedBlocks;
  return extentsBytes(in.kvLayout, slots >> SPLASH_ATTENTION_LOCATION_BLOCK_BITS, in.kvLayout.kvBytesPerModelPage());
}

// An automatic part may load whole or grow with the budget.
struct Part final {
  uint64_t charged = 0;  // bytes the floors charge it
  uint64_t all = 0;
  bool automatic = false;
  bool streams = false;
};

std::optional<Part> resolve(const StreamedPart &part, std::string_view option, std::string &error) {
  if (!part.allBytes) return Part{};
  const uint64_t bytes = part.setting.bytes;
  switch (part.setting.mode) {
  case StreamedSetting::Mode::Auto:
    if (part.minimumBytes < part.allBytes) return Part{part.minimumBytes, part.allBytes, true, false};
    [[fallthrough]];
  case StreamedSetting::Mode::Off:
    return Part{part.allBytes, part.allBytes, false, false};
  case StreamedSetting::Mode::Size:
    if (bytes >= part.allBytes) return Part{part.allBytes, part.allBytes, false, false};
    if (bytes < part.minimumBytes) {
      error = std::string(option) + " of " + std::to_string(bytes / kMiB) + " MiB is less than its smallest store, " +
              std::to_string((part.minimumBytes + kMiB - 1) / kMiB) + " MiB";
      return std::nullopt;
    }
    [[fallthrough]];
  case StreamedSetting::Mode::Loaded:
    return Part{bytes, bytes, false, true};
  }
  return Part{};
}

// The page tables of the hot block cache and of `buffers` buffers of staged history.
uint64_t readerTableBytes(const StreamedMemoryInputs &in, uint64_t hotTargetBytes, uint32_t buffers) {
  return model::KvBlockCache::tableBytes(in.kvLayout, *in.sparseKv, hotTargetBytes, in.lanes) +
         buffers * model::KvHistoryStream::tableBytes(in.kvLayout);
}

// The least a Spill request needs. Hot cache and staging share memory, so only the larger counts.
struct SpillFloors final {
  const StreamedMemoryInputs &in;
  SpillGeometry geometry;
  uint64_t hotFloorBytes = 0;
  uint64_t indexRunwayBytes = 0;

  [[nodiscard]] uint64_t stagingBytes(uint64_t tokens, uint32_t buffers) const {
    return buffers * extentsBytes(in.kvLayout, kv::pagesOf(kvTokens(tokens)), in.kvLayout.bytesPerLayerPage());
  }
  [[nodiscard]] uint64_t bytes(uint64_t tokens, uint32_t buffers) const {
    return geometry.spillFloorBytes(kvTokens(tokens)) + kvTokens(tokens) * model::kLookupIndexTokenBytes +
           indexRunwayBytes + readerTableBytes(in, hotFloorBytes, buffers) +
           std::max(stagingBytes(tokens, buffers), hotFloorBytes);
  }
};

// Disabled if the target cannot spill or the budget cannot hold even an empty Spill request beside `floors`.
KvSpillPlan planSpill(const StreamedMemoryInputs &in, uint64_t floors) {
  KvSpillPlan spill;
  const kv::Layout &layout = in.kvLayout;
  if (!in.sparseKv || !layout.spillable() || !in.tierWritable) return spill;
  const model::SparseKvShape &shape = *in.sparseKv;
  const SpillFloors spillFloors{
      .in = in,
      .geometry = {.fullPageBytes = layout.bytesPerModelPage(),
                   .indexPageBytes = layout.indexBytesPerModelPage(),
                   .densePages = static_cast<uint32_t>(kv::pagesOf(shape.denseHistoryTokens)),
                   .windowPages = kSpillWindowPages,
                   .groupPages = in.groupPages},
      .hotFloorBytes = extentsBytes(layout, shape.requiredSlots(1) >> SPLASH_ATTENTION_LOCATION_BLOCK_BITS,
                                    layout.kvBytesPerModelPage()),
      .indexRunwayBytes = layout.mostOverExtents(
          [&](uint32_t extentPages) { return uint64_t{extentPages} * layout.indexBytesPerModelPage(); })};
  const uint64_t room = saturatingSubtract(in.hardBudgetBytes, floors);
  const auto fits = [&](uint32_t tokens) { return spillFloors.bytes(tokens, 1) <= room; };
  if (!fits(0)) return spill;
  // The longest context the floors hold.
  uint32_t low = 0, high = in.windowTokens;
  while (low < high) {
    const uint32_t middle = high - (high - low) / 2;
    if (fits(middle))
      low = middle;
    else
      high = middle - 1;
  }
  const uint64_t states = uint64_t{in.lanes} * in.stateSlotBytes;
  spill.enabled = true;
  spill.memoryTokens = low;
  // The room follows the volume's free space, so it bounds only a first start: a relaunch keeps its context.
  spill.diskTokens = static_cast<uint32_t>(std::min<uint64_t>(
      in.windowTokens,
      std::max<uint64_t>(in.relaunchContextTokens,
                         in.kvSlotBytes
                             ? saturatingSubtract(in.activeLimitBytes, states) / in.kvSlotBytes * kv::kPageTokens
                             : 0)));
  spill.floorTokens = std::min({in.requestedContextTokens ? in.requestedContextTokens : in.windowTokens,
                                spill.memoryTokens, spill.diskTokens});
  spill.stagingBuffers = 1;
  spill.densePages = spillFloors.geometry.densePages;
  spill.windowPages = spillFloors.geometry.windowPages;
  spill.groupPages = in.groupPages;
  spill.slotBytes = in.kvSlotBytes;
  spill.laneSlots = shape.laneSlots();
  spill.hotFloorBytes = spill.hotTargetBytes = spillFloors.hotFloorBytes;
  spill.hotLimitBytes = hotTarget(in, in.lanes);
  spill.indexRunwayBytes = spillFloors.indexRunwayBytes;
  spill.stagingBytes = spillFloors.stagingBytes(spill.floorTokens, spill.stagingBuffers);
  spill.tableBytes = readerTableBytes(in, spill.hotTargetBytes, spill.stagingBuffers);
  spill.floorBytes = spillFloors.bytes(spill.floorTokens, spill.stagingBuffers);
  return spill;
}

StreamedMemoryResult planParts(const StreamedMemoryInputs &in, const Part &experts, const Part &table,
                               uint64_t arenaBytes, uint64_t spillArenaBytes) {
  const kv::Layout &layout = in.kvLayout;
  const auto overflow = [] { return StreamedMemoryResult{std::nullopt, "the memory plan overflows uint64"}; };
  // The floors: what loads, the arenas, the smallest stores, a lane's state and the KV runway.
  uint64_t loaded = 0;
  for (const uint64_t bytes : {in.fixedBytes, arenaBytes, experts.charged, table.charged})
    if (!checkedAdd(loaded, bytes, loaded)) return overflow();
  const std::optional<uint64_t> minimum = minimumRequiredBytes(loaded, in.laneStateBytes, layout, in.lanes);
  if (!minimum) return overflow();
  const uint64_t runwayBytes = *minimum - loaded - in.laneStateBytes;
  uint64_t floors = *minimum;
  // A plan that spills has arenas of its own, at least as large.
  uint64_t spillFloors = 0;
  if (!checkedAdd(floors, saturatingSubtract(spillArenaBytes, arenaBytes), spillFloors)) return overflow();
  StreamedMemoryPlan plan{.spill = planSpill(in, spillFloors)};
  KvSpillPlan &spill = plan.spill;
  if (spill.enabled) floors = spillFloors;
  if (!checkedAdd(floors, spill.floorBytes, floors)) return overflow();
  if (floors > in.hardBudgetBytes)
    return {std::nullopt,
            "the floors of the memory plan require " + std::to_string(floors) +
                " bytes but the Metal memory budget is " + std::to_string(in.hardBudgetBytes) + " bytes",
            floors};
  // A larger cache can give back its extra extents, but its table stays for the life of the engine.
  const auto setHotTarget = [&](uint64_t target, uint64_t table) {
    spill.hotTargetBytes = target;
    spill.floorBytes += table;
    spill.tableBytes += table;
  };
  // Preserve one lane's reuse when it fits. Only an explicit target can refuse a start.
  if (spill.enabled) {
    const uint64_t target = in.hotCacheBytes.value_or(hotTarget(in, 1));
    if (target < spill.hotFloorBytes)
      return {std::nullopt, "--sparse-kv-memory of " + std::to_string(target / kMiB) +
                                " MiB is less than the hot block cache's floor, " +
                                std::to_string(spill.hotFloorBytes / kMiB) + " MiB"};
    const uint64_t readers = spill.readerBytes(),
                   table = readerTableBytes(in, target, spill.stagingBuffers) - spill.tableBytes,
                   added = saturatingSubtract(target, readers) + table;
    if (added <= in.hardBudgetBytes - floors) {
      setHotTarget(target, table);
      spill.hotLimitBytes = std::max(spill.hotLimitBytes, target);
      floors += added;
    } else if (in.hotCacheBytes) {
      return {std::nullopt, "--sparse-kv-memory of " + std::to_string(target / kMiB) +
                                " MiB is more than the readers' floor, the larger of the hot block cache's floor "
                                "and the history staging, " +
                                std::to_string(readers / kMiB) + " MiB, and the " +
                                std::to_string((in.hardBudgetBytes - floors) / kMiB) + " MiB the floors leave"};
    }
  }
  // A second staging buffer reads the next layer during this one's attention; costing only its table, it goes first.
  const auto readersAdded = [&] {
    return std::max(spill.hotTargetBytes, 2 * spill.stagingBytes) - spill.readerBytes();
  };
  const auto tableAdded = [&] { return readerTableBytes(in, spill.hotTargetBytes, 2) - spill.tableBytes; };
  const auto stageTwice = [&] {
    const uint64_t one = spill.stagingBytes, table = tableAdded();
    spill.floorBytes += std::max(2 * one, spill.hotFloorBytes) - std::max(one, spill.hotFloorBytes) + table;
    spill.tableBytes += table;
    spill.stagingBuffers = 2;
    spill.stagingBytes = 2 * one;
  };
  // An automatic hot cache grows into the staging, which costs only a table: decode uses one, prefill the other.
  const auto growHotTarget = [&](uint64_t available) -> uint64_t {
    if (!spill.enabled || in.hotCacheBytes) return 0;
    const uint64_t target = std::max(spill.hotTargetBytes, std::min(spill.hotLimitBytes, spill.readerBytes()));
    const uint64_t table = readerTableBytes(in, target, spill.stagingBuffers) - spill.tableBytes;
    if (target <= spill.hotTargetBytes || table > available) return 0;
    setHotTarget(target, table);
    return table;
  };
  if (spill.enabled && !readersAdded() && tableAdded() <= in.hardBudgetBytes - floors) {
    floors += tableAdded();
    stageTwice();
  }
  floors += growHotTarget(in.hardBudgetBytes - floors);

  // What the floors leave goes to the experts first, then to the table, beside the KV allowance.
  int64_t rest = static_cast<int64_t>(in.hardBudgetBytes - floors);
  const auto floorBlocks = [&](bool streaming) { return kvWindowFloorBlocks(layout, streaming ? in.groupPages : 0); };
  // The KV of one request of `tokens` tokens, in the whole extents of a pool of its own.
  const auto poolPages = [&](uint64_t tokens, bool streaming) {
    const uint64_t pages = kvBlockPages(layout, kv::pagesOf(kvTokens(tokens)), floorBlocks(streaming));
    uint64_t budget = pages;
    while (kvCapacityPagesFor(layout, budget) < pages) ++budget;
    return budget;
  };
  const auto poolBytes = [&](uint64_t tokens, bool streaming) {
    return kvPagesCost(layout, poolPages(tokens, streaming), floorBlocks(streaming));
  };
  // All of the requested context, or for a spill-capable target the resident allowance.
  const uint64_t cap = std::min<uint64_t>(in.windowTokens, kResidentAllowanceTokens);
  const uint64_t requested = in.requestedContextTokens;
  const uint64_t allowanceTokens = !requested ? cap : spill.enabled ? std::min(cap, requested) : requested;
  // Priced exactly as the engine's plan prices it, so that the requested context always fits.
  const auto allowance = [&](bool streaming) -> int64_t {
    return static_cast<int64_t>(saturatingSubtract(poolBytes(allowanceTokens, streaming), runwayBytes));
  };
  const int64_t tableShare =
      table.automatic
          ? static_cast<int64_t>(saturatingSubtract(std::min(table.all, in.tableShareBytes), table.charged))
          : 0;
  bool expertsStream = experts.streams;
  plan.expertBytes = experts.streams ? experts.charged : 0;
  if (experts.automatic) {
    const auto above = static_cast<int64_t>(experts.all - experts.charged);
    if (rest - allowance(false) - tableShare >= above) {
      rest -= above;
    } else {
      // Room for the cached states whose tails the KV capacity holds comes before the experts' growth.
      expertsStream = true;
      const uint64_t capacityPages = kvCapacityPagesFor(layout, poolPages(allowanceTokens, true));
      const int64_t room =
          std::clamp<int64_t>(rest - allowance(true) - tableShare, 0,
                              static_cast<int64_t>(kvCachedStates(layout, capacityPages) * in.cachedStateBytes));
      const int64_t bytes = std::clamp<int64_t>(rest - allowance(true) - room - tableShare, 0, above);
      plan.expertBytes = experts.charged + static_cast<uint64_t>(bytes);
      plan.cachedStatesBytes = static_cast<uint64_t>(room);
      rest -= bytes + room;
    }
  }
  uint64_t left = static_cast<uint64_t>(std::max<int64_t>(rest - allowance(expertsStream), 0));
  const uint64_t above = table.all - table.charged;
  // Beside the whole window, so that a larger budget never serves a shorter context.
  const bool tableLoads = in.tableLoads && table.automatic && !expertsStream && left >= above &&
                          runwayBytes + static_cast<uint64_t>(allowance(false)) + left - above >=
                              poolBytes(in.windowTokens, false);
  const uint64_t rows = std::min(left, tableLoads ? above : static_cast<uint64_t>(tableShare));
  const bool rowsStream = table.automatic && table.charged + rows < table.all;
  plan.tableBytes = rowsStream ? table.charged + rows : table.streams ? table.charged : 0;
  left -= rows;
  // The second staging buffer, if what is left holds it.
  if (spill.enabled && spill.stagingBuffers == 1) {
    const uint64_t needed = readersAdded() + tableAdded();
    if (left >= needed) {
      stageTwice();
      left -= needed;
      left -= growHotTarget(left);
    }
  }
  // One cached state before the table's rows, as the row cache never shrinks and no point would be left to resume from.
  const uint64_t growth = saturatingSubtract(plan.expertBytes, experts.charged);
  const uint64_t missing = saturatingSubtract(in.cachedStateBytes, plan.cachedStatesBytes + left + growth);
  if (rowsStream && missing && missing <= rows) {
    plan.tableBytes -= missing;
    plan.expertBytes -= growth;
    plan.cachedStatesBytes = in.cachedStateBytes;
  }
  if (experts.automatic && plan.expertBytes) {
    if (spill.enabled) {
      // Lend idle spill memory, including automatic reuse above the floor that staging does not already cover.
      const uint64_t reuse = in.hotCacheBytes ? 0 : spill.readerBytes() - std::max(spill.hotFloorBytes, spill.stagingBytes);
      plan.expertLentBytes = std::min(spill.floorBytes - spill.heldBytes() + reuse,
                                      saturatingSubtract(in.experts.storeBytes, plan.expertBytes));
    } else
      plan.expertFloorShare = kExpertFloorShare;
  }
  return {plan, {}};
}

} // namespace

StreamedMemoryResult planStreamedMemory(const StreamedMemoryInputs &in) {
  if (!in.kvLayout.valid() || !in.windowTokens || in.requestedContextTokens > in.windowTokens ||
      (in.sparseKv && !in.sparseKv->laneSlots()))
    return {std::nullopt, "invalid memory planner inputs"};
  std::string error;
  const std::optional<Part> experts = resolve(in.experts, "--expert-memory", error);
  const std::optional<Part> table = experts ? resolve(in.table, "--ple-memory", error) : std::nullopt;
  if (!table) return {std::nullopt, error};
  // Plan again with the arenas of the parts it streams. Parts only ever start to stream, so this ends.
  bool expertsStream = experts->streams, tableStreams = table->streams;
  for (;;) {
    StreamedMemoryResult result = planParts(in, *experts, *table, in.arenaBytes[expertsStream][tableStreams],
                                            in.spillArenaBytes[expertsStream][tableStreams]);
    if (!result.plan || ((expertsStream || !result.plan->expertBytes) && (tableStreams || !result.plan->tableBytes)))
      return result;
    expertsStream = expertsStream || result.plan->expertBytes;
    tableStreams = tableStreams || result.plan->tableBytes;
  }
}

} // namespace splash::engine
