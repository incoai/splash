#pragma once

// The options with which the native tools that load a model (the runtime
// oracle, weight-digests, decode-profile and teacher-logits) stream parts of
// its weights from their files and load its 16-bit projections, named as
// splash serve's, what a load with them holds, and the stores splash serve's
// memory plan gives the parts they leave to it (decode-profile's and
// teacher-logits').

#include "engine/MemoryPlan.hpp"
#include "engine/StreamedMemoryPlan.hpp"
#include "metal/MetalBackend.hpp"
#include "model/ModelFactory.hpp"
#include "model/ModelSizing.hpp"
#include "model/RuntimeArenas.hpp"
#include "ops/ExecutionPlans.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

namespace splash::tools {

// A positive byte count with an optional K, M or G suffix, of 1024, 1024^2 or
// 1024^3; zero for anything else.
[[nodiscard]] inline uint64_t parseBytes(std::string_view value) {
  uint64_t unit = 1;
  if (!value.empty())
    if (const size_t power = std::string_view("KMG").find(value.back()); power != std::string_view::npos) {
      unit = uint64_t{1} << (10 * (power + 1));
      value.remove_suffix(1);
    }
  uint64_t count = 0;
  const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), count);
  if (error != std::errc{} || end != value.data() + value.size() || count > UINT64_MAX / unit)
    return 0;
  return count * unit;
}

// How a tool that plans the parts of a model that can stream
// (planStreamedParts) holds each: as splash serve's memory plan has it (auto,
// the default, as serve's), whole (off), or through the store of a SIZE.
struct StreamedSettings final {
  engine::StreamedSetting experts;
  engine::StreamedSetting table;
};

// Takes `option` and its `value` into `options` when it is one of these, and
// returns false for any other option: --expert-memory SIZE streams a MoE
// target's routed experts through a store of SIZE bytes, and --ple-memory
// SIZE the PLE table of a target that has one (Qwen3.8-Flash-Next's and
// Qwen4-35B-A3B's), where its rows can stream, through a row cache of SIZE
// bytes (model::ModelLoadOptions); a part neither sets loads whole. A tool
// that plans its parts takes their settings into `planned` too, and auto
// and off as splash serve does (StreamedSettings).
// SIZE as parseBytes reads it, without the fraction (7.5G) and the
// spellings (7GB, 7g) splash serve also takes. Unlike splash serve, which loads a part whole
// where SIZE holds all of it, any SIZE streams. The expert store is SIZE
// from the load on, all of it its floor, as splash serve's is. --weights and
// --expert-weights load the target's projections and routed experts as
// splash serve's modes do, and --ple-file-cache on|off|auto reads a streamed
// table as its does.
// Throws std::invalid_argument for a value that is not a size, or of
// --weights or --ple-file-cache, none of its values.
[[nodiscard]] inline bool takeLoadOption(std::string_view option, std::string_view value,
                                         model::ModelLoadOptions &options, StreamedSettings *planned = nullptr) {
  if (option == "--weights") {
    if (value == "original") options.weights = model::gguf::Float16Weights::Published;
    else if (value == "auto") options.weights = model::gguf::Float16Weights::Q8_0;
    else if (value == "q6k") options.weights = model::gguf::Float16Weights::Q6_K;
    else if (value == "q5k-dense") options.weights = model::gguf::Float16Weights::Q5_K_Dense;
    else if (value == "q5k") options.weights = model::gguf::Float16Weights::Q5_K;
    else if (value == "q4k-dense") options.weights = model::gguf::Float16Weights::Q4_K_Dense;
    else if (value == "q4k") options.weights = model::gguf::Float16Weights::Q4_K;
    else throw std::invalid_argument("--weights takes original, auto, q6k, q5k-dense, q5k, q4k-dense or q4k");
    return true;
  }
  if (option == "--expert-weights") {
    if (value != "original" && value != "q4k" && value != "q3k")
      throw std::invalid_argument("--expert-weights takes original, q4k or q3k");
    options.expertWeights = value == "q4k"   ? model::gguf::ExpertWeights::Q4_K
                            : value == "q3k" ? model::gguf::ExpertWeights::Q3_K
                                             : model::gguf::ExpertWeights::Published;
    return true;
  }
  if (option == "--ple-file-cache") {
    if (value != "on" && value != "off" && value != "auto")
      throw std::invalid_argument("--ple-file-cache takes on, off or auto");
    options.tableFileCache = value == "on"     ? model::TableFileCache::On
                             : value == "auto" ? model::TableFileCache::Auto
                                               : model::TableFileCache::Off;
    return true;
  }
  const bool experts = option == "--expert-memory";
  if (!experts && option != "--ple-memory") return false;
  const bool named = planned && (value == "auto" || value == "off");
  const uint64_t bytes = named ? 0 : parseBytes(value);
  if (!named && !bytes)
    throw std::invalid_argument(std::string(option) + " takes " + (planned ? "auto, off or " : "") +
                                "a size such as " + (experts ? "16G" : "2G"));
  if (experts)
    options.expertMemoryBytes = options.expertFloorBytes = bytes;
  else
    options.streamedTableBytes = bytes;
  if (planned)
    (experts ? planned->experts : planned->table) = {
        value == "auto" ? engine::StreamedSetting::Mode::Auto
        : named         ? engine::StreamedSetting::Mode::Off
                        : engine::StreamedSetting::Mode::Size,
        bytes};
  return true;
}

// What a load of the model in `root` with `options` holds, sized from its
// files before it loads (model::streamableWeights): the images that load,
// and the store of each part that streams, of the SIZE it was given, but no
// more than the part whole, which is all a store holds.
[[nodiscard]] inline uint64_t weightBytes(const std::filesystem::path &root, const model::ModelDescriptor &descriptor,
                                          const model::ModelLoadOptions &options) {
  const model::StreamableWeights streamable =
      model::streamableWeights(root, descriptor,
                               {.streamExperts = options.expertMemoryBytes != 0,
                                .streamTable = options.streamedTableBytes != 0,
                                .weights = options.weights,
                                .expertWeights = options.expertWeights});
  return streamable.loadedBytes + std::min(options.expertMemoryBytes, streamable.expertBytes) +
         std::min(options.streamedTableBytes, streamable.tableBytes);
}

// The stores of the parts of the model in `root` that `settings` leaves to
// splash serve's memory plan (auto, its default), as the plan sizes them
// (engine::planStreamedMemory): for a start of `lanes` lanes on `backend`
// with `operators`' plans, KV of `kvFormat` and states of `stateFormat`, at
// the automatic context, without an SSD cache or the Neural Engine split,
// under --max-memory `maximumMemoryBytes`, zero for none, beside the parts
// `settings` loads whole (off) or streams through a SIZE, which `options`
// holds (takeLoadOption). A part the plan holds whole loads with the weights,
// and one it streams streams through the store it gives the part, the
// routed experts' all of it its floor from the load on, as a SIZE's is:
// serve's grows to it as memory allows. `untrackedReserveBytes`, when
// given, is the reserve a start measured, charged in place of the
// compile-time reserves so the tool plans beside the same floors. Throws
// std::runtime_error where the plan cannot hold the model, with why.
inline void planStreamedParts(metal::MetalBackend &backend, const std::filesystem::path &root,
                              const model::ModelDescriptor &descriptor, const ops::ExecutionPlans &operators,
                              kv::Format kvFormat, ops::GdnStateFormat stateFormat, uint32_t lanes,
                              uint64_t maximumMemoryBytes, const StreamedSettings &settings,
                              model::ModelLoadOptions &options, uint64_t untrackedReserveBytes = 0) {
  using Mode = engine::StreamedSetting::Mode;
  if (settings.experts.mode != Mode::Auto && settings.table.mode != Mode::Auto)
    return;
  const model::StreamableWeights streamable = model::streamableWeights(
      root, descriptor,
      {.streamExperts = true,
       .streamTable = settings.table.mode != Mode::Off,
       .weights = options.weights,
       .expertWeights = options.expertWeights});
  if ((settings.experts.mode != Mode::Auto || !streamable.expertBytes) &&
      (settings.table.mode != Mode::Auto || !streamable.tableBytes))
    return;
  kv::Layout kvLayout = descriptor.targetKvLayout;
  kvLayout.format = kvFormat;
  model::CompositeStateLayout states = descriptor.stateLayout;
  states.target.format = stateFormat;
  states.target.cachedCodes = true;
  // The arenas by what streams, from the geometry the target's files give,
  // its table streaming through its smallest row cache.
  const model::QwenTargetGeometry target = model::plannedTargetGeometry(
      backend, root, descriptor, streamable.tableBytes ? streamable.tableMinimumBytes : 0, options.readers,
      options.weights);
  const bool sharded = model::ModelMemoryPlan::plannedWithShardedSelection(0);
  std::array<std::array<uint64_t, 2>, 2> arenaBytes{};
  for (const bool table : {false, true})
    for (const bool experts : {false, true}) {
      const model::ModelMemoryPlan arenas = model::plannedRuntimeMemory(
          descriptor, target, operators, kvFormat, stateFormat,
          {.experts = experts && streamable.expertBytes, .tableRowBytes = table ? streamable.tableRowBytes : 0},
          lanes, sharded);
      arenaBytes[experts][table] =
          arenas.sharedPrefillPlannedAllocatedBytes + arenas.sharedDecodePlannedAllocatedBytes;
    }
  const DeviceCapabilities &device = backend.capabilities();
  const engine::StreamedMemoryResult planned = engine::planStreamedMemory(
      {.hardBudgetBytes = engine::EngineMemoryPolicy::hardBudgetBytes(device.recommendedMaxWorkingSetBytes,
                                                                      maximumMemoryBytes, device.physicalMemoryBytes),
       .fixedBytes = streamable.loadedBytes +
                     (untrackedReserveBytes ? untrackedReserveBytes
                                            : model::kPipelineReserveBytes + model::kRuntimeOverheadReserveBytes),
       .arenaBytes = arenaBytes,
       .laneStateBytes = states.laneBytes(),
       .kvLayout = kvLayout,
       .windowTokens = descriptor.capabilities.maximumContextTokens,
       .experts = {streamable.expertBytes, streamable.expertMinimumBytes, settings.experts},
       .table = {streamable.tableBytes, streamable.tableMinimumBytes, settings.table},
       .tableShareBytes = streamable.tableShareBytes,
       .sparseKv = descriptor.capabilities.sparseKv,
       .cachedStateBytes = states.cachedBytes(),
       .groupPages = model::kPrefillGroupChunks * model::ExecutionLimits::prefillTokenBudget / kv::kPageTokens,
       .lanes = lanes});
  if (!planned.plan)
    throw std::runtime_error("the memory plan cannot hold " + descriptor.name + ": " + planned.error);
  if (settings.experts.mode == Mode::Auto)
    options.expertMemoryBytes = options.expertFloorBytes = planned.plan->expertBytes;
  if (settings.table.mode == Mode::Auto)
    options.streamedTableBytes = planned.plan->tableBytes;
}

} // namespace splash::tools
