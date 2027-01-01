#pragma once

// The options with which the native tools that load a model (the runtime
// oracle, weight-digests, decode-profile and teacher-logits) stream parts of
// its weights from their files and load its 16-bit projections, named as
// splash serve's, what a load with them holds, and the stores splash serve's
// memory plan gives the parts they leave to it (decode-profile's and
// teacher-logits').

#include "AwakeClock.hpp"
#include "Supervision.hpp"
#include "engine/MemoryGovernor.hpp"
#include "engine/MemoryPlan.hpp"
#include "engine/RuntimeResources.hpp"
#include "metal/MetalBackend.hpp"
#include "model/ModelFactory.hpp"
#include "model/ModelSizing.hpp"
#include "ops/ExecutionPlans.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>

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
// from the load on, all of it its floor, as splash serve's is. --weights
// original|auto loads the target's 16-bit projections as splash serve's does,
// and --ple-file-cache on|off|auto reads a streamed table as its does.
// Throws std::invalid_argument for a value that is not a size, or of
// --weights or --ple-file-cache, none of its values.
[[nodiscard]] inline bool takeLoadOption(std::string_view option, std::string_view value,
                                         model::ModelLoadOptions &options, StreamedSettings *planned = nullptr) {
  // --route-prior PRIOR and --route-protect RANKS: the expert store's routing
  // prior, as splash serve's (model::ExpertStoreOptions::routePrior).
  if (option == "--route-prior") {
    const std::string text(value);
    char *end = nullptr;
    const double prior = std::strtod(text.c_str(), &end);
    if (text.empty() || end != text.c_str() + text.size() || !(prior >= 0.0 && prior < 1.0))
      throw std::invalid_argument("--route-prior takes a number in [0, 1)");
    options.expertRoutePrior.prior = static_cast<float>(prior);
    return true;
  }
  if (option == "--route-protect") {
    uint32_t ranks = 0;
    const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), ranks);
    if (error != std::errc{} || end != value.data() + value.size())
      throw std::invalid_argument("--route-protect takes a nonnegative integer");
    options.expertRoutePrior.protectedRanks = ranks;
    return true;
  }
  if (option == "--weights") {
    if (value != "auto" && value != "original") throw std::invalid_argument("--weights takes original or auto");
    options.weights = value == "auto" ? model::gguf::Float16Weights::Q8_0 : model::gguf::Float16Weights::Published;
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
    options.expertMemoryBytes = bytes;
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
                                .weights = options.weights});
  return streamable.loadedBytes + std::min(options.expertMemoryBytes, streamable.expertBytes) +
         std::min(options.streamedTableBytes, streamable.tableBytes);
}

// Ends the tool at any later Metal operation that finds macOS short of memory: a Mac with nearly all of it wired panics.
inline void guardHostMemory(metal::MetalBackend &backend) {
  const auto shortfall = [reserveBytes = engine::EngineMemoryPolicy::hostAvailableReserveBytes(
                              backend.capabilities().physicalMemoryBytes)](uint64_t bytes = 0) {
    return engine::hostShortfall(engine::queryHostMemory(), reserveBytes,
                                 engine::querySystemMemoryPressure().value_or(engine::MemoryPressure::Critical), bytes);
  };
  // The memory of a process that has just exited can come back a moment later.
  const auto deadline = AwakeClock::now() + supervision::kStartRetryWindow;
  while (shortfall() && AwakeClock::now() < deadline)
    std::this_thread::sleep_for(std::chrono::seconds(1));
  backend.setOperationGuard([shortfall](uint64_t bytes) {
    if (const std::optional<std::string> why = shortfall(bytes))
      throw metal::MetalBackendError("stopped to leave macOS its memory: " + *why);
  });
}

// Loads the model in `root` under guardHostMemory, refusing weights past the automatic memory budget of a start.
[[nodiscard]] inline model::LoadedModel loadModel(metal::MetalBackend &backend, const std::filesystem::path &root,
                                                  const model::ModelDescriptor &descriptor,
                                                  const model::ModelLoadOptions &options) {
  const DeviceCapabilities &device = backend.capabilities();
  const uint64_t bytes = weightBytes(root, descriptor, options);
  const uint64_t budget = engine::EngineMemoryPolicy::hardBudgetBytes(device.recommendedMaxWorkingSetBytes, 0,
                                                                     device.physicalMemoryBytes);
  if (bytes > budget)
    throw std::runtime_error("the weights need " + std::to_string(bytes / engine::kMiB) +
                             " MiB, and the Metal memory budget is " + std::to_string(budget / engine::kMiB) +
                             " MiB; --expert-memory SIZE streams a MoE target's routed experts and "
                             "--ple-memory SIZE a Qwen3.8-Flash-Next target's PLE table");
  guardHostMemory(backend);
  return model::loadModel(backend, root, descriptor, options);
}

// Loads the vision tower that a load with streamed experts left out, into the memory their store held for it.
inline void loadVision(const model::LoadedModel &model,
                       const metal::AllocationAdmission &admit = metal::admittedWithin) {
  if (model.images->deferredBytes() && !(model.expertStore()->returnLoan(admit) && model.images->loadDeferred(admit)))
    throw std::runtime_error("the vision tower did not load");
}

// The stores of the parts of the model in `root` that `settings` leaves to
// splash serve's memory plan (auto, its default), as the plan sizes them
// (engine::planStreamedMemory): for a start of `options`' lanes on `backend`
// with `operators`' plans, KV of `kvFormat` and states of `stateFormat`, at
// the automatic context, without an SSD cache or the Neural Engine split,
// under --max-memory `maximumMemoryBytes`, zero for none, beside the parts
// `settings` loads whole (off) or streams through a SIZE, which `options`
// holds (takeLoadOption). A part the plan holds whole loads with the weights,
// and one it streams streams through the store it gives the part, the
// routed experts' all of it its floor from the load on, as a SIZE's is:
// serve's grows to it as memory allows. Throws std::runtime_error where the
// plan cannot hold the model, with why.
inline void planStreamedParts(metal::MetalBackend &backend, const std::filesystem::path &root,
                              const model::ModelDescriptor &descriptor, const ops::ExecutionPlans &operators,
                              kv::Format kvFormat, ops::GdnStateFormat stateFormat,
                              uint64_t maximumMemoryBytes, const StreamedSettings &settings,
                              model::ModelLoadOptions &options) {
  using Mode = engine::StreamedSetting::Mode;
  if (settings.experts.mode != Mode::Auto && settings.table.mode != Mode::Auto)
    return;
  engine::RuntimeResourcesConfig config;
  config.modelRoot = root;
  config.model = descriptor;
  config.kvFormat = kvFormat;
  config.stateFormat = stateFormat;
  config.maximumMemoryBytes = maximumMemoryBytes;
  config.expertMemory = settings.experts;
  config.pleMemory = settings.table;
  config.weights = options.weights;
  config.verifyRows = options.verifyRows;
  config.lanes = options.lanes;
  const engine::ModelFiles files = engine::readModelFiles(backend, config, operators, options.readers);
  if ((settings.experts.mode != Mode::Auto || !files.weights.expertBytes) &&
      (settings.table.mode != Mode::Auto || !files.weights.tableBytes))
    return;
  const engine::StreamedMemoryResult planned = engine::planStreamedMemory(
      engine::streamedMemoryInputs(config, files, backend.capabilities(), operators, 0, options.lanes));
  if (!planned.plan)
    throw std::runtime_error("the memory plan cannot hold " + descriptor.name + ": " + planned.error);
  if (settings.experts.mode == Mode::Auto)
    options.expertMemoryBytes = planned.plan->expertBytes;
  if (settings.table.mode == Mode::Auto)
    options.streamedTableBytes = planned.plan->tableBytes;
}

// Whether a group's experts run in pairs of chunks where the plan has room (model::ModelMemoryPlan::joinExperts).
inline bool servedJoinsExperts(const ops::ExecutionPlans &operators) {
  return operators.calibration().matmulLanes == ops::MatmulLanes::Quads;
}

} // namespace splash::tools
