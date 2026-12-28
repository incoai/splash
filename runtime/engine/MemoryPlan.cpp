#include "engine/MemoryPlan.hpp"
#include "Checked.hpp"
#include "engine/Json.hpp"

#include <algorithm>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace splash::engine {
namespace {

std::string bytesAndMiB(uint64_t bytes) {
  std::ostringstream out;
  out << bytes << " bytes (" << std::fixed << std::setprecision(2)
      << static_cast<long double>(bytes) / kMiB << " MiB)";
  return out.str();
}

BudgetValidationStatus failure(BudgetErrorCode code, std::string message,
                               EngineMemoryBreakdown breakdown) {
  return {false, code, std::move(message), std::move(breakdown)};
}

uint64_t oneRequestKvBytes(const EngineMemoryBreakdown &budget, const KvSpillPlan &spill) noexcept {
  return saturatingSubtract(budget.dynamicBudgetBytes,
                            budget.laneStateBytes + budget.cachedStatesBytes + spill.heldBytes());
}

// The pages `roomBytes` hold one request, no more than any larger budget's pool holds with as many bytes more.
uint64_t kvPagesHeld(const kv::Layout &layout, uint64_t budgetBytes, uint64_t roomBytes,
                     uint32_t floorBlocks) noexcept {
  constexpr uint64_t most = std::numeric_limits<uint32_t>::max();
  const auto pagesIn = [&](uint64_t bytes) { return std::min(kvPagesWithin(layout, bytes, floorBlocks, 1), most); };
  uint64_t held = std::numeric_limits<uint64_t>::max();
  for (uint64_t budget = pagesIn(budgetBytes);; ++budget) {
    const uint64_t more = saturatingSubtract(kvPagesCost(layout, budget, floorBlocks), budgetBytes);
    const uint64_t pages = pagesIn(roomBytes + more);
    held = std::min(held, layout.capacityPages(pages, layout.extentPagesFor(budget)));
    if (!held || budget == most || pages >= held + layout.maximumExtentPages())
      return held;
  }
}

std::string_view budgetErrorCodeName(BudgetErrorCode code) {
  switch (code) {
  case BudgetErrorCode::None:
    return "none";
  case BudgetErrorCode::InvalidDeviceCapabilities:
    return "invalid_device_capabilities";
  case BudgetErrorCode::InvalidModelSpec:
    return "invalid_model_spec";
  case BudgetErrorCode::WorkingSetTooSmall:
    return "working_set_too_small";
  case BudgetErrorCode::ArithmeticOverflow:
    return "arithmetic_overflow";
  case BudgetErrorCode::KvPoolDoesNotFit:
    return "kv_pool_does_not_fit";
  }
  return "unknown";
}

void writeSpillPlan(json::Writer &w, const KvSpillPlan &spill) {
  if (!spill.enabled) {
    w.null();
    return;
  }
  w.object([&] {
    w.field("dense_pages", spill.densePages)
        .field("window_pages", spill.windowPages)
        .field("group_pages", spill.groupPages)
        .field("slot_bytes", spill.slotBytes)
        .field("lane_slots", spill.laneSlots)
        .field("hot_floor_bytes", spill.hotFloorBytes)
        .field("hot_target_bytes", spill.hotTargetBytes)
        .field("hot_limit_bytes", spill.hotLimitBytes)
        .field("staging_buffers", spill.stagingBuffers)
        .field("staging_bytes", spill.stagingBytes)
        .field("index_runway_bytes", spill.indexRunwayBytes)
        .field("floor_tokens", spill.floorTokens)
        .field("floor_bytes", spill.floorBytes);
  });
}

void writeDevice(json::Writer &w, const DeviceCapabilities &device) {
  w.object([&] {
    w.field("device_name", device.deviceName)
        .field("macos_version", device.macosVersion())
        .field("apple_gpu_family", device.appleGpuFamily)
        .field("gpu_core_count", device.gpuCoreCount)
        .field("physical_memory_bytes", device.physicalMemoryBytes)
        .field("recommended_max_working_set_bytes", device.recommendedMaxWorkingSetBytes)
        .field("max_buffer_length_bytes", device.maxBufferLengthBytes)
        .field("max_threadgroup_memory_bytes", device.maxThreadgroupMemoryBytes)
        .field("max_threadgroup_width", device.maxThreadgroupWidth)
        .field("has_unified_memory", device.hasUnifiedMemory);
  });
}

void writeModel(json::Writer &w, const ModelMemoryProfile &model) {
  const ModelMemoryFootprint &footprint = model.footprint;
  w.object([&] {
    w.field("model_name", model.name)
        .field("maximum_context_tokens", model.maximumContextTokens)
        .field("attention_layers", model.targetKvLayout.attentionLayers)
        .field("kv_heads", model.targetKvLayout.kvHeads)
        .field("head_dimension", model.targetKvLayout.headDimension)
        .field("kv_page_tokens", kv::kPageTokens)
        .field("kv_format", kv::formatName(model.targetKvLayout.format))
        .field("kv_elements_per_scale", model.targetKvLayout.elementsPerScale())
        .field("kv_page_bytes", model.targetKvLayout.bytesPerModelPage())
        .field("state_format", ops::formatName(model.stateFormat));
    w.object("memory", [&] {
      w.field("target_weights_bytes", footprint.targetWeightsBytes)
          .field("draft_weights_bytes", footprint.draftWeightsBytes)
          .field("vision_weights_bytes", footprint.visionWeightsBytes)
          .field("lane_state_bytes", footprint.runtime.laneStatePlannedAllocatedBytes)
          .field("shared_prefill_bytes", footprint.runtime.sharedPrefillPlannedAllocatedBytes)
          .field("shared_decode_bytes", footprint.runtime.sharedDecodePlannedAllocatedBytes)
          .field("page_table_bytes", footprint.runtime.pageTableBytes)
          .field("window_table_bytes", footprint.runtime.windowTableBytes)
          .field("pipeline_reserve_bytes", model::kPipelineReserveBytes)
          .field("runtime_overhead_reserve_bytes", model::kRuntimeOverheadReserveBytes)
          .field("streamed_table_bytes", footprint.streamedTableBytes)
          .field("ane_ffn_bytes", footprint.aneFfnBytes)
          .field("state_staging_bytes", footprint.stateStagingBytes);
    });
  });
}

// Each calls `part` with the JSON key, the words and the bytes of the budget's parts, the counts of lanes between them.
void eachWeightPart(const EngineMemoryBreakdown &budget, const auto &part) {
  part("physical_memory_bytes", "physical memory", budget.physicalMemoryBytes);
  part("recommended_working_set_bytes", "recommended working set", budget.recommendedWorkingSetBytes);
  part("configured_memory_limit_bytes", "configured memory limit", budget.configuredMemoryLimitBytes);
  part("working_set_margin_bytes", "working-set margin (max of 1 GiB or 2%)", budget.workingSetMarginBytes);
  part("hard_budget_bytes", "hard budget", budget.hardBudgetBytes);
  part("target_weights_bytes", "target weights", budget.targetWeightsBytes);
  part("draft_weights_bytes", "draft weights", budget.draftWeightsBytes);
  part("vision_weights_bytes", "vision weights", budget.visionWeightsBytes);
}
void eachRuntimePart(const EngineMemoryBreakdown &budget, const auto &part) {
  part("lane_state_bytes", "lane state", budget.laneStateBytes);
  part("shared_prefill_bytes", "shared prefill", budget.sharedPrefillBytes);
  part("shared_decode_bytes", "shared decode", budget.sharedDecodeBytes);
  part("pipeline_reserve_bytes", "pipeline reserve", budget.pipelineReserveBytes);
  part("runtime_overhead_reserve_bytes", "allocator/runtime reserve", budget.runtimeOverheadReserveBytes);
  part("streamed_table_bytes", "streamed table cache", budget.streamedTableBytes);
  part("ane_ffn_bytes", "Neural Engine split", budget.aneFfnBytes);
  part("state_staging_bytes", "SSD cache state staging", budget.stateStagingBytes);
  part("host_held_back_bytes", "expert store above its floor at the start", budget.hostHeldBackBytes);
  part("fixed_runtime_bytes", "fixed runtime", budget.fixedRuntimeBytes);
  part("dynamic_budget_bytes", "elastic state/KV budget", budget.dynamicBudgetBytes);
  part("cached_states_bytes", "of it, cached states beside the KV", budget.cachedStatesBytes);
}

void writeBudget(json::Writer &w, const EngineMemoryBreakdown &budget) {
  const auto part = [&](std::string_view key, std::string_view, uint64_t bytes) { w.field(key, bytes); };
  w.object([&] {
    eachWeightPart(budget, part);
    w.field("maximum_batch_width", budget.maximumBatchWidth)
        .field("default_lanes_context_tokens", budget.defaultLanesContextTokens);
    eachRuntimePart(budget, part);
    w.field("kv_page_tokens", budget.kvPageTokens)
        .field("kv_page_bytes", budget.kvPageBytes)
        .field("kv_extent_pages", budget.kvExtentPages)
        .field("kv_smallest_extent_pages", budget.kvSmallestExtentPages)
        .field("kv_extent_bytes", budget.kvExtentBytes)
        .field("kv_capacity_pages", budget.kvCapacityPages)
        .field("kv_capacity_bytes", budget.kvCapacityBytes)
        .field("kv_capacity_tokens", budget.kvCapacityTokens)
        .field("kv_index_page_bytes", budget.kvIndexPageBytes)
        .field("concurrent_requests", budget.concurrentRequests)
        .field("more_requests_context_tokens", budget.moreRequestsContextTokens)
        .field("more_requests_bytes", budget.moreRequestsBytes);
    w.array("typical_requests", [&] {
      for (size_t i = 0; i < kTypicalContextTokens.size(); ++i)
        if (budget.typicalRequests[i])
          w.object([&] {
            w.field("context_tokens", kTypicalContextTokens[i]).field("requests", budget.typicalRequests[i]);
          });
    });
    if (budget.kvWindowFloorPages)
      w.object("kv_window", [&] { w.field("floor_pages", budget.kvWindowFloorPages); });
    w.key("kv_spill");
    writeSpillPlan(w, budget.kvSpill);
    w.object("context_bounds", [&] {
      const ContextBounds &bounds = budget.contextBounds;
      w.field("window", bounds.window)
          .field("resident", bounds.resident)
          .field("spilled", bounds.spilled)
          .field("disk", bounds.disk)
          .field("asked", bounds.asked)
          .field("bound", bounds.bound());
    });
    w.field("minimum_dynamic_bytes", budget.minimumDynamicBytes)
        .field("minimum_required_bytes", budget.minimumRequiredBytes)
        .field("deficit_bytes", budget.deficitBytes);
  });
}

} // namespace

std::optional<uint64_t> minimumRequiredBytes(uint64_t fixedBytes,
                                             uint64_t laneStateBytes,
                                             const kv::Layout &layout, uint32_t lanes) noexcept {
  // A window unit's pages take no lookup index.
  const uint32_t blockPages = layout.blockPages();
  const uint64_t pages = model::ExecutionLimits::runwayPages(layout.minimumExtentPages(), lanes, blockPages);
  uint64_t runwayBytes = 0, dynamicBytes = 0, result = 0;
  if (!checkedMultiply(layout.bytesPerModelPage(), pages, runwayBytes) ||
      !checkedAdd(runwayBytes, pages / blockPages * kv::kPageTokens * model::kLookupIndexTokenBytes, runwayBytes) ||
      !checkedAdd(laneStateBytes, runwayBytes, dynamicBytes) ||
      !checkedAdd(fixedBytes, dynamicBytes, result))
    return std::nullopt;
  return result;
}

uint64_t kvCapacityPagesFor(const kv::Layout &layout, uint64_t pages) noexcept {
  return layout.capacityPages(pages, layout.extentPagesFor(pages));
}

uint64_t kvPageBlocks(const kv::Layout &layout, uint64_t pages, uint32_t floorBlocks) noexcept {
  const uint64_t unit = layout.windowUnitPages();
  const uint64_t floor = uint64_t{floorBlocks} * (1 + unit);
  return pages >= floor ? pages - unit * floorBlocks : pages / (1 + unit);
}

uint64_t kvCachedStates(const kv::Layout &layout, uint64_t capacityPages) noexcept {
  const uint64_t tailPages = uint64_t{layout.windowPages()} * layout.windowUnitPages();
  return tailPages ? capacityPages / tailPages : 0;
}

uint64_t kvPagesBytes(const kv::Layout &layout, uint64_t pages, uint32_t extentPages) noexcept {
  return pages ? ((pages - 1) / extentPages + 1) * extentPages * layout.bytesPerModelPage() : 0;
}

uint64_t kvPagesCost(const kv::Layout &layout, uint64_t pages, uint32_t floorBlocks) noexcept {
  const uint64_t index = uint64_t{kv::kPageTokens} * model::kLookupIndexTokenBytes;
  const uint64_t page = layout.bytesPerModelPage(), unit = layout.windowUnitPages();
  if (pages >= floorBlocks * (1 + unit))
    return pages * (page + index) - unit * floorBlocks * index;
  return (pages * (page * (1 + unit) + index) + unit) / (1 + unit);
}

uint64_t kvPagesWithin(const kv::Layout &layout, uint64_t bytes, uint32_t floorBlocks, uint32_t extentPages) noexcept {
  const uint64_t index = uint64_t{kv::kPageTokens} * model::kLookupIndexTokenBytes;
  const uint64_t page = layout.bytesPerModelPage(), unit = layout.windowUnitPages();
  // Past the floor a page is a block and its index; within it a block is its base page, its unit and its index.
  const uint64_t past = (bytes + unit * floorBlocks * index) / (page + index);
  const uint64_t pages =
      past >= floorBlocks * (1 + unit) ? past : bytes * (1 + unit) / (page * (1 + unit) + index);
  return pages / extentPages * extentPages;
}

uint32_t ContextBounds::maximum() const noexcept {
  return std::min(asked ? asked : window, std::max(resident, std::min(spilled, disk)));
}

std::string_view ContextBounds::bound() const noexcept {
  const uint32_t context = maximum();
  if (asked && context == asked) return "asked";
  if (context == window) return "model";
  return context == resident || disk >= spilled ? "memory" : "disk";
}

std::optional<std::string> ModelMemoryProfile::validationError() const {
  if (name.empty()) return "model_name_required";
  if (!maximumContextTokens ||
      maximumContextTokens > kv::kMaximumLogicalTokens) {
    return "invalid_model_context_length";
  }
  if (!targetKvLayout.valid()) return "invalid_target_kv_layout";
  if (spill.enabled && !targetKvLayout.spillable()) return "spill_plan_needs_a_spillable_layout";
  if (!ops::validFormat(stateFormat)) return "invalid_state_format";
  if (!footprint.targetWeightsBytes) return "target_weight_bytes_required";
  if (draftWeights && !footprint.draftWeightsBytes) return "draft_weight_bytes_required";
  if (!footprint.runtime.laneStatePlannedAllocatedBytes) {
    return "lane_state_bytes_required";
  }
  if (!footprint.runtime.sharedPrefillPlannedAllocatedBytes) {
    return "shared_prefill_bytes_required";
  }
  if (!footprint.runtime.sharedDecodePlannedAllocatedBytes) {
    return "shared_decode_bytes_required";
  }
  try {
    static_cast<void>(fixedRuntimeBytes());
  } catch (const std::overflow_error &) {
    return "fixed_runtime_cost_overflow";
  }
  return std::nullopt;
}

uint64_t ModelMemoryProfile::fixedRuntimeBytes() const {
  uint64_t result = 0;
  for (uint64_t value : {
           footprint.targetWeightsBytes, footprint.draftWeightsBytes,
           footprint.visionWeightsBytes,
           footprint.runtime.sharedPrefillPlannedAllocatedBytes,
           footprint.runtime.sharedDecodePlannedAllocatedBytes,
           model::kPipelineReserveBytes, model::kRuntimeOverheadReserveBytes,
           footprint.streamedTableBytes, footprint.aneFfnBytes, footprint.stateStagingBytes,
           footprint.hostHeldBackBytes}) {
    if (!checkedAdd(result, value, result)) {
      throw std::overflow_error("fixed runtime cost overflow");
    }
  }
  return result;
}

std::string EngineMemoryBreakdown::describe() const {
  std::ostringstream out;
  const auto part = [&](std::string_view key, std::string_view words, uint64_t bytes) {
    const bool automatic = !bytes && key == "configured_memory_limit_bytes";
    out << words << ": " << (automatic ? "automatic" : bytesAndMiB(bytes)) << '\n';
  };
  eachWeightPart(*this, part);
  out << "maximum DFlash batch width: " << maximumBatchWidth << '\n';
  eachRuntimePart(*this, part);
  out << "KV page: " << kvPageTokens << " tokens, "
      << bytesAndMiB(kvPageBytes) << '\n'
      << "KV extent: " << kvExtentPages << " pages, "
      << bytesAndMiB(kvExtentBytes) << '\n'
      << "KV capacity of one request: " << kvCapacityPages << " pages / "
      << kvCapacityTokens << " tokens\n";
  if (kvWindowFloorPages)
    out << "KV past the windows: base pages, a lane keeping the window units of " << kvWindowFloorPages
        << " pages\n";
  if (kvSpill.enabled)
    out << "KV on the SSD cache: Index pages of " << bytesAndMiB(kvIndexPageBytes) << "; a Spill request keeps "
        << kvSpill.densePages << " dense, " << kvSpill.windowPages << " window and 2 x " << kvSpill.groupPages
        << " group pages Full; floors of " << bytesAndMiB(kvSpill.floorBytes) << " at "
        << kvSpill.floorTokens << " tokens: hot block cache " << bytesAndMiB(kvSpill.hotFloorBytes)
        << " (target " << bytesAndMiB(kvSpill.hotTargetBytes) << "), history staging "
        << bytesAndMiB(kvSpill.stagingBytes) << " in " << kvSpill.stagingBuffers << ", Index runway "
        << bytesAndMiB(kvSpill.indexRunwayBytes) << '\n';
  out << "context: " << contextBounds.maximum() << " tokens (" << contextBounds.bound() << "; window "
      << contextBounds.window << ", resident " << contextBounds.resident << ", spilled " << contextBounds.spilled
      << ", disk " << contextBounds.disk << ")\n"
      << "minimum dynamic runtime: " << bytesAndMiB(minimumDynamicBytes) << '\n'
      << "minimum required: " << bytesAndMiB(minimumRequiredBytes) << '\n'
      << "deficit: " << bytesAndMiB(deficitBytes);
  return out.str();
}

std::string BudgetValidationStatus::describe() const {
  std::ostringstream out;
  out << (valid ? "engine memory plan valid"
                : "engine memory budget validation failed")
      << " [" << budgetErrorCodeName(code) << "]: " << message << '\n'
      << breakdown.describe();
  return out.str();
}

EngineMemoryPlan::EngineMemoryPlan(DeviceCapabilities device,
                                   ModelMemoryProfile model,
                                   EngineMemoryBreakdown breakdown)
    : device_(std::move(device)), model_(std::move(model)),
      breakdown_(std::move(breakdown)) {}

uint32_t EngineMemoryPlan::maximumContextTokens() const noexcept { return breakdown_.contextBounds.maximum(); }

SpillGeometry EngineMemoryPlan::spillGeometry() const noexcept {
  const KvSpillPlan &spill = breakdown_.kvSpill;
  return {.fullPageBytes = breakdown_.kvPageBytes,
          .indexPageBytes = breakdown_.kvIndexPageBytes,
          .slotBytes = spill.slotBytes,
          .residentTokens = breakdown_.contextBounds.resident,
          .densePages = spill.densePages,
          .windowPages = spill.windowPages,
          .groupPages = spill.groupPages};
}

uint64_t EngineMemoryPlan::residentTokensBeside(uint64_t besideBytes, bool lone) const noexcept {
  const kv::Layout &layout = model_.targetKvLayout;
  const uint64_t beside = breakdown_.laneStateBytes + model_.spill.heldBytes();
  const uint32_t floorBlocks = kvWindowFloorBlocks(layout, model_.commandPages);
  const uint64_t room = saturatingSubtract(breakdown_.dynamicBudgetBytes + (lone ? breakdown_.hostHeldBackBytes : 0),
                                           beside + besideBytes);
  const uint64_t held = kvPagesHeld(layout, oneRequestKvBytes(breakdown_, model_.spill), room, floorBlocks);
  return saturatingSubtract(uint64_t{kv::kPageTokens} * kvPageBlocks(layout, held, floorBlocks),
                            model::ExecutionLimits::speculativeScratchTokens);
}

uint64_t EngineMemoryPlan::residentRequestBytes(uint32_t tokens) const noexcept {
  const kv::Layout &layout = model_.targetKvLayout;
  const uint32_t floorBlocks = kvWindowFloorBlocks(layout, model_.commandPages);
  const uint64_t blocks = kv::pagesOf(tokens + model::ExecutionLimits::speculativeScratchTokens);
  return breakdown_.laneStateBytes + kvPagesCost(layout, kvBlockPages(layout, blocks, floorBlocks), floorBlocks);
}

EngineMemoryPlan::Warmup EngineMemoryPlan::warmup(uint32_t runwayPages) const noexcept {
  const uint64_t lane = breakdown_.laneStateBytes, restore = model_.footprint.restoreStateBytes;
  const uint64_t room = saturatingSubtract(breakdown_.dynamicBudgetBytes,
                                           uint64_t{runwayPages} * breakdown_.kvPageBytes + model_.spill.heldBytes());
  const bool restores = room >= lane + restore;
  const uint64_t widths = (room - (restores ? restore : 0)) / lane;
  return {static_cast<uint32_t>(std::min<uint64_t>(breakdown_.maximumBatchWidth, widths)), restores};
}

uint32_t EngineMemoryPlan::noteConcurrentRequests(uint32_t servedTokens) noexcept {
  EngineMemoryBreakdown &budget = breakdown_;
  // Past the resident context a request holds only its spill floor, index and readers in memory (Engine::placement).
  const KvSpillPlan &spill = model_.spill;
  const SpillGeometry geometry = spillGeometry();
  const auto spilledBytes = [&](uint64_t kvTokens) {
    return geometry.spillFloorBytes(kvTokens) + kvTokens * model::kLookupIndexTokenBytes + spill.readerBytes();
  };
  const auto contextBeside = [&](uint64_t besideBytes) {
    const uint64_t resident = residentTokensBeside(besideBytes);
    if (!spill.enabled || servedTokens <= budget.contextBounds.resident)
      return resident;
    const uint64_t room = saturatingSubtract(budget.dynamicBudgetBytes, budget.laneStateBytes + budget.cachedStatesBytes +
                                                                            spill.heldBytes() + besideBytes);
    uint64_t low = 0, high = std::min(model_.maximumContextTokens, spill.diskTokens);
    while (low < high) {
      const uint64_t middle = high - (high - low) / 2;
      if (spilledBytes(middle + model::ExecutionLimits::speculativeScratchTokens) <= room)
        low = middle;
      else
        high = middle - 1;
    }
    return low > budget.contextBounds.resident ? low : resident;
  };
  const auto holds = [&](uint64_t besideBytes) { return contextBeside(besideBytes) >= servedTokens; };
  // The requests that fit, each placed as Engine::placement does: KV in memory, or spilled where that takes less.
  for (size_t i = 0; i < kTypicalContextTokens.size(); ++i) {
    const uint32_t tokens = kTypicalContextTokens[i];
    const uint64_t resident = residentRequestBytes(tokens);
    const uint64_t spilled = spill.enabled && tokens > uint64_t{spill.densePages} * kv::kPageTokens
                                 ? budget.laneStateBytes +
                                       spilledBytes(tokens + model::ExecutionLimits::speculativeScratchTokens)
                                 : resident;
    uint32_t fit = 0;
    for (uint64_t beside = 0; tokens <= servedTokens && fit < budget.maximumBatchWidth; ++fit) {
      if (residentTokensBeside(beside) >= tokens)
        beside += resident;
      else if (spilled < resident && budget.cachedStatesBytes + spill.heldBytes() + beside + spilled <=
                                         budget.dynamicBudgetBytes)
        beside += spilled;
      else
        break;
    }
    budget.typicalRequests[i] = fit;
  }
  uint32_t requests = 1;
  while (requests < budget.maximumBatchWidth && holds(uint64_t{requests} * budget.laneStateBytes))
    ++requests;
  budget.concurrentRequests = requests;
  budget.moreRequestsContextTokens = 0;
  budget.moreRequestsBytes = 0;
  if (requests < budget.maximumBatchWidth) {
    const uint64_t beside = uint64_t{requests} * budget.laneStateBytes;
    budget.moreRequestsContextTokens =
        static_cast<uint32_t>(std::min<uint64_t>(contextBeside(beside), std::numeric_limits<uint32_t>::max()));
    // The fewest bytes more that hold one more lane's state beside the served context.
    uint64_t low = 0, high = beside;
    while (low < high) {
      const uint64_t middle = low + (high - low) / 2;
      if (holds(beside - middle))
        high = middle;
      else
        low = middle + 1;
    }
    budget.moreRequestsBytes = low;
  }
  return requests;
}

bool EngineMemoryPlan::runsAsMany(EngineMemoryPlan other) const {
  EngineMemoryPlan own = *this;
  const uint32_t requests = own.noteConcurrentRequests(own.maximumContextTokens());
  const KvSpillPlan &spill = breakdown_.kvSpill;
  const bool holdsFloors =
      !spill.enabled || breakdown_.minimumRequiredBytes + spill.floorBytes <= breakdown_.hardBudgetBytes;
  return holdsFloors && requests >= other.noteConcurrentRequests(other.maximumContextTokens()) &&
         std::ranges::equal(own.breakdown_.typicalRequests, other.breakdown_.typicalRequests, std::greater_equal{});
}

uint32_t EngineMemoryPlan::compareDefaultLanes(const EngineMemoryPlan &defaultLanes, uint32_t servedTokens) noexcept {
  const uint32_t tokens = defaultLanes.maximumContextTokens();
  return breakdown_.defaultLanesContextTokens = tokens > servedTokens ? tokens : 0;
}

void writeJson(json::Writer &w, const EngineMemoryPlan &plan) {
  w.object([&] {
    w.field("valid", true).field("maximum_context_tokens", plan.maximumContextTokens()).key("device");
    writeDevice(w, plan.device_);
    w.key("model");
    writeModel(w, plan.model_);
    w.key("budget");
    writeBudget(w, plan.breakdown_);
  });
}

EngineMemoryPlanResult
evaluateEngineMemoryPlan(const DeviceCapabilities &device,
                         const ModelMemoryProfile &model,
                         uint64_t maximumMemoryBytes) {
  EngineMemoryBreakdown breakdown{model.footprint};
  breakdown.physicalMemoryBytes = device.physicalMemoryBytes;
  breakdown.recommendedWorkingSetBytes = device.recommendedMaxWorkingSetBytes;
  breakdown.configuredMemoryLimitBytes = maximumMemoryBytes;
  breakdown.laneStateBytes = model.footprint.runtime.laneStatePlannedAllocatedBytes;
  breakdown.sharedPrefillBytes = model.footprint.runtime.sharedPrefillPlannedAllocatedBytes;
  breakdown.sharedDecodeBytes = model.footprint.runtime.sharedDecodePlannedAllocatedBytes;
  breakdown.maximumBatchWidth = model.footprint.runtime.lanes;
  breakdown.kvPageTokens = kv::kPageTokens;

  if (auto error = device.validationError()) {
    return {std::nullopt, failure(BudgetErrorCode::InvalidDeviceCapabilities,
                                  *error, std::move(breakdown))};
  }
  if (auto error = model.validationError()) {
    return {std::nullopt, failure(BudgetErrorCode::InvalidModelSpec, *error,
                                  std::move(breakdown))};
  }

  breakdown.workingSetMarginBytes = EngineMemoryPolicy::workingSetMarginBytes(
      breakdown.recommendedWorkingSetBytes);
  if (breakdown.recommendedWorkingSetBytes <=
      breakdown.workingSetMarginBytes) {
    return {std::nullopt,
            failure(BudgetErrorCode::WorkingSetTooSmall,
                    "recommended working set does not exceed the working-set "
                    "margin",
                    std::move(breakdown))};
  }
  breakdown.hardBudgetBytes = EngineMemoryPolicy::hardBudgetBytes(
      breakdown.recommendedWorkingSetBytes, maximumMemoryBytes, breakdown.physicalMemoryBytes);

  breakdown.kvPageBytes = model.targetKvLayout.bytesPerModelPage();
  breakdown.fixedRuntimeBytes = model.fixedRuntimeBytes();
  breakdown.dynamicBudgetBytes =
      breakdown.hardBudgetBytes > breakdown.fixedRuntimeBytes
          ? breakdown.hardBudgetBytes - breakdown.fixedRuntimeBytes
          : 0;
  const std::optional<uint64_t> required =
      minimumRequiredBytes(breakdown.fixedRuntimeBytes, breakdown.laneStateBytes, model.targetKvLayout,
                           breakdown.maximumBatchWidth);
  if (!required) {
    return {std::nullopt,
            failure(BudgetErrorCode::ArithmeticOverflow,
                    "minimum elastic runtime footprint overflows uint64",
                    std::move(breakdown))};
  }
  breakdown.minimumRequiredBytes = *required;
  breakdown.minimumDynamicBytes = *required - breakdown.fixedRuntimeBytes;
  breakdown.kvIndexPageBytes = model.targetKvLayout.indexBytesPerModelPage();
  breakdown.kvSpill = model.spill;
  const kv::Layout &kvLayout = model.targetKvLayout;
  // Priced as a lone start's claim (Engine::residentRoom), so that it can take the context advertised.
  const uint64_t availableForOneRequestKv = oneRequestKvBytes(breakdown, model.spill);
  // A windowed layout's request holds whole only its lane's window and the blocks its command writes.
  const uint32_t floorBlocks = kvWindowFloorBlocks(kvLayout, model.commandPages);
  breakdown.kvWindowFloorPages = floorBlocks * kvLayout.windowUnitPages();
  const uint64_t budgetPages = std::min<uint64_t>(kvPagesWithin(kvLayout, availableForOneRequestKv, floorBlocks, 1),
                                                  std::numeric_limits<uint32_t>::max());
  breakdown.kvExtentPages = kvLayout.extentPagesFor(budgetPages);
  breakdown.kvSmallestExtentPages = kvLayout.minimumExtentPages();
  breakdown.kvCapacityPages = static_cast<uint32_t>(kvCapacityPagesFor(kvLayout, budgetPages));
  breakdown.kvCapacityBytes = kvPagesBytes(kvLayout, breakdown.kvCapacityPages, breakdown.kvExtentPages);

  if (!checkedMultiply(breakdown.kvPageBytes, breakdown.kvExtentPages,
                       breakdown.kvExtentBytes) ||
      !checkedMultiply(breakdown.kvPageTokens, kvPageBlocks(kvLayout, breakdown.kvCapacityPages, floorBlocks),
                       breakdown.kvCapacityTokens)) {
    return {std::nullopt, failure(BudgetErrorCode::ArithmeticOverflow,
                                  "KV capacity overflows uint64",
                                  std::move(breakdown))};
  }
  const KvSpillPlan &spill = model.spill;
  // The footprint's cap bounds the context memory holds, not the window.
  const uint32_t cap = model.footprint.runtime.contextCapTokens;
  breakdown.contextBounds = {
      .window = model.maximumContextTokens,
      .resident = static_cast<uint32_t>(std::min<uint64_t>(
          std::min(model.maximumContextTokens, cap),
          saturatingSubtract(breakdown.kvCapacityTokens, model::ExecutionLimits::speculativeScratchTokens))),
      .spilled = std::min(spill.memoryTokens, cap),
      .disk = spill.diskTokens,
      .asked = model.requestedContextTokens};
  if (!breakdown.kvExtentPages ||
      breakdown.dynamicBudgetBytes < breakdown.minimumDynamicBytes) {
    if (breakdown.minimumRequiredBytes > breakdown.hardBudgetBytes) {
      breakdown.deficitBytes =
          breakdown.minimumRequiredBytes - breakdown.hardBudgetBytes;
    }
    return {
        std::nullopt,
        failure(
            BudgetErrorCode::KvPoolDoesNotFit,
            "hard budget cannot fit one lane's state and the KV runway",
            std::move(breakdown))};
  }

  BudgetValidationStatus status{true, BudgetErrorCode::None,
                                "memory plan fits hard budget", breakdown};
  EngineMemoryPlan plan(device, model, breakdown);
  return {std::move(plan), std::move(status)};
}

} // namespace splash::engine
