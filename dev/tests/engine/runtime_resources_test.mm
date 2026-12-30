#include "BatchedLanes.hpp"
#include "ClaimScope.hpp"
#include "ProtocolPeer.hpp"
#include "SyntheticModels.hpp"
#include "TestAdmission.hpp"
#include "TestChecks.hpp"
#include "TestFiles.hpp"
#include "TestCheckpoint.hpp"
#include "TestDrafts.hpp"
#include "TestStderr.hpp"
#include "engine/Bootstrap.hpp"
#include "engine/RuntimeResources.hpp"
#include "engine/Engine.hpp"
#include "engine/MemoryPlan.hpp"
#include "engine/SplitLoan.hpp"
#include "model/ModelSizing.hpp"
#include "model/Qwen4Exp.hpp"
#include "model/Runtime.hpp"
#include "model/RuntimeArenas.hpp"
#include "model/SparseRowStore.hpp"
#include "model/SsdReaders.hpp"
#include "model/WorkFormulas.hpp"
#include "ops/AneFfn.hpp"
#include "tools/LoadOptions.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <sys/time.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace splash;
using namespace splash::engine;

using splash::test::flashNextConfig;
using splash::test::kMoeExperts;
using splash::test::kMoeLayers;
using splash::test::loadableConfig;
using splash::test::localVolume;
using splash::test::moeConfig;
using splash::test::PlannedModel;
using splash::test::plannedModel;
using splash::test::reading;
using splash::test::rejects;
using splash::test::require;

// The whole installed model of `model` under root, its vision tower with
// its target and draft: weight planning reads every part before any loads.
void writeModel(const std::filesystem::path &root, const model::ModelDescriptor &model) {
  std::visit([&](const auto &target) { test::writeSyntheticModel(root, target, model.draft, model.vision); },
             model.target);
}

// What a start sized, reported and logged, and how many times it loaded the weights.
struct StreamedStart final {
  uint32_t context = 0;
  uint64_t minimumRequired = 0, arenaBytes = 0, dynamicBudget = 0, table = 0, heldBack = 0;
  std::optional<model::ExpertStoreStats> experts;
  bool tier = false;
  uint64_t volumeAvailable = 0;
  metal::MetalMemoryStats memory;
  std::string log;
  size_t loads = 0;
};

// How many times `part` is in `text`.
size_t occurrences(std::string_view text, std::string_view part) {
  size_t count = 0;
  for (size_t at = text.find(part); at != std::string_view::npos; at = text.find(part, at + 1)) ++count;
  return count;
}

// A start of `config` asked for `requestedContextTokens` (--max-context),
// zero for the automatic context.
StreamedStart startStreamed(const RuntimeResourcesConfig &config, uint32_t requestedContextTokens = 0) {
  StreamedStart started;
  started.log = test::capturedStderr([&] {
    auto resources = RuntimeResources::create(config, requestedContextTokens);
    const EngineMemoryBreakdown &budget = resources->memoryPlan().breakdown();
    started.context = resources->memoryPlan().maximumContextTokens();
    const model::ModelMemoryPlan &plan = resources->memoryPlan().model().footprint.runtime;
    // Of the plan that joins no experts, as the least a start takes.
    started.minimumRequired = budget.minimumRequiredBytes - (plan.joinsExperts ? plan.joinedExpertBytes : 0);
    started.arenaBytes = budget.sharedPrefillBytes + budget.sharedDecodeBytes;
    started.dynamicBudget = budget.dynamicBudgetBytes;
    started.table = budget.streamedTableBytes;
    started.heldBack = budget.hostHeldBackBytes;
    started.experts = resources->streamedExpertStats();
    const KvTierSnapshot tier = resources->cache().snapshot().kvTier;
    started.tier = tier.capacityBytes != 0;
    started.volumeAvailable = tier.volumeAvailableBytes;
    started.memory = resources->backend().refreshMemoryStats();
  });
  started.loads = occurrences(started.log, "Weights loaded");
  return started;
}

// The KV of the first 64K tokens (or the window), with speculative rows, kept before a part loads whole.
uint64_t residentAllowanceBytes(const RuntimeResourcesConfig &config) {
  kv::Layout layout = config.model.targetKvLayout;
  layout.format = config.kvFormat;
  const uint64_t tokens = std::min<uint64_t>(config.model.capabilities.maximumContextTokens, 65'536) +
                          model::ExecutionLimits::speculativeScratchTokens;
  const uint64_t pages = (tokens + kv::kPageTokens - 1) / kv::kPageTokens;
  uint64_t budget = pages;
  while (kvCapacityPagesFor(layout, budget) < pages) ++budget;
  const uint64_t index = kv::kPageTokens * model::kLookupIndexTokenBytes;
  const uint64_t runway = model::ExecutionLimits::runwayPages(layout.minimumExtentPages(), config.lanes, layout.blockPages());
  return kvPagesBytes(layout, budget, layout.extentPagesFor(budget)) + budget * index -
         runway * (layout.bytesPerModelPage() + index);
}

// The planning holds at most the slot table of routed experts, 4 bytes an expert, in the meantime.
void requireArenasPlannedFromTheFiles(metal::MetalBackend &backend, const RuntimeResourcesConfig &config,
                                      std::span<const model::LoadedModel *const> loaded, uint64_t table) {
  const ops::ExecutionPlans operators(backend.capabilities(),
                                       config.int8Activations.value_or(config.model.activations()));
  const metal::MetalMemoryStats before = backend.refreshMemoryStats();
  backend.restartPeaks();
  const model::QwenTargetGeometry planned =
      model::targetGeometry(model::plannedTarget(backend, config.modelRoot, config.model,
                                                 {.streamedTableBytes = table,
                                                  .readers = std::make_shared<model::SsdReaders>(model::kSsdReaders),
                                                  .weights = config.weights}));
  const metal::MetalMemoryStats after = backend.refreshMemoryStats();
  require(after.allocatedBytes == before.allocatedBytes &&
              after.peakAllocatedBytes <= before.allocatedBytes + static_cast<uint64_t>(getpagesize()),
          "planning the arenas from the files held memory: " +
              std::to_string(after.peakAllocatedBytes - before.allocatedBytes) + " bytes at most");
  const model::StreamableWeights weights =
      model::streamableWeights(config.modelRoot, config.model, {.streamExperts = true, .streamTable = true});
  kv::Layout layout = config.model.targetKvLayout;
  layout.format = config.kvFormat;
  const bool spills = config.model.capabilities.sparseKv && layout.spillable();
  for (const bool experts : {false, true})
    for (const bool streamedTable : {false, true})
      for (const bool kv : {false, true}) {
        if (kv && !spills) continue;
        const model::StreamedParts parts{.experts = experts && weights.expertBytes,
                                         .tableRowBytes = streamedTable ? weights.tableRowBytes : 0,
                                         .kv = kv};
        const model::ModelMemoryPlan plan = model::plannedRuntimeMemory(config.model, planned, operators,
                                                                        config.kvFormat, config.stateFormat, parts);
        for (const model::LoadedModel *load : loaded) {
          const model::ModelMemoryPlan as =
              model::plannedRuntimeMemory(*load, operators, config.kvFormat, config.stateFormat, parts);
          require(plan.laneStatePlannedAllocatedBytes == as.laneStatePlannedAllocatedBytes &&
                      plan.sharedPrefillPlannedAllocatedBytes == as.sharedPrefillPlannedAllocatedBytes &&
                      plan.sharedDecodePlannedAllocatedBytes == as.sharedDecodePlannedAllocatedBytes,
                  config.model.name + ": the runtime memory its files plan is not the loaded model's");
        }
      }
}

// The images with and without the routed experts, and the smallest store, which refuses a byte less.
void testStreamableWeightsAreWhatLoads(const RuntimeResourcesConfig &config) {
  const std::filesystem::path &root = config.modelRoot;
  const model::StreamableWeights weights =
      model::streamableWeights(root, config.model, {.streamExperts = true, .streamTable = true});
  require(weights.expertBytes > weights.expertMinimumBytes && weights.expertMinimumBytes && !weights.tableBytes &&
              !weights.tableMinimumBytes && !weights.tableRowBytes && weights.tableRefusal.empty(),
          "the streamable weights of a MoE without a table are not its experts'");
  const auto allocated = [](const model::LoadedModel &loaded) {
    return loaded.targetActualAllocatedBytes() + loaded.draft.actualAllocatedBytes +
           loaded.vision.actualAllocatedBytes;
  };
  metal::MetalBackend backend(config.metallibPath.string());
  const model::LoadedModel whole = model::loadModel(backend, root, config.model);
  require(allocated(whole) == weights.loadedBytes + weights.expertBytes,
          "the experts loaded with their layers did not take what was planned");
  // Streamed experts read on a pool of SSD readers, as the engine's do.
  const auto readers = std::make_shared<model::SsdReaders>(model::kSsdReaders);
  const model::LoadedModel streamed = model::loadModel(
      backend, root, config.model, {.expertMemoryBytes = weights.expertMinimumBytes, .readers = readers});
  require(streamed.expertStore(), "the smallest store did not stream the experts");
  const model::ExpertStoreStats smallest = streamed.expertStore()->stats();
  require(smallest.slots - smallest.loanBytes / smallest.slotBytes.front() == kMoeExperts &&
              allocated(streamed) <= weights.loadedBytes + weights.expertMinimumBytes,
          "the smallest store did not hold a layer's experts within its bytes");
  const std::array<const model::LoadedModel *, 2> loads{&whole, &streamed};
  requireArenasPlannedFromTheFiles(backend, config, loads, 0);
  const ops::ExecutionPlans operators(backend.capabilities(),
                                       config.int8Activations.value_or(config.model.activations()));
  const auto arenas = [&](model::StreamedParts parts) {
    const model::ModelMemoryPlan plan =
        model::plannedRuntimeMemory(whole, operators, config.kvFormat, config.stateFormat, parts);
    return plan.sharedPrefillPlannedAllocatedBytes + plan.sharedDecodePlannedAllocatedBytes;
  };
  require(arenas({.experts = true}) > arenas({}), "the prefill groups of streamed experts took no more arenas");
  rejects([&] {
    static_cast<void>(
        model::loadModel(backend, root, config.model,
                         {.expertMemoryBytes = weights.expertMinimumBytes - 1, .readers = readers}));
  }, "holds fewer slots", "a store a byte below the smallest loaded");
}

// Flash-Next's whether its table loads whole or streams.
void testArenasArePlannedFromTheFiles(const char *metallibPath) {
  metal::MetalBackend backend(metallibPath);
  {
    const test::TemporaryDirectory root("splash-planned-dense");
    const RuntimeResourcesConfig dense = loadableConfig(metallibPath, root.path(), "planned-dense");
    const model::LoadedModel loaded = model::loadModel(backend, dense.modelRoot, dense.model);
    const std::array<const model::LoadedModel *, 1> loads{&loaded};
    requireArenasPlannedFromTheFiles(backend, dense, loads, 0);
  }
  const test::TemporaryDirectory root("splash-planned-flash-next");
  const RuntimeResourcesConfig flash = flashNextConfig(metallibPath, root.path());
  const model::StreamableWeights weights =
      model::streamableWeights(flash.modelRoot, flash.model, {.streamExperts = true, .streamTable = true});
  const model::LoadedModel whole = model::loadModel(backend, flash.modelRoot, flash.model);
  const model::LoadedModel streamed = model::loadModel(
      backend, flash.modelRoot, flash.model,
      {.streamedTableBytes = weights.tableMinimumBytes, .readers = std::make_shared<model::SsdReaders>(model::kSsdReaders)});
  require(weights.tableRowBytes && !whole.streamedTable() && streamed.streamedTable(),
          "Flash-Next's fixture did not load its table whole and through its smallest row cache");
  const std::array<const model::LoadedModel *, 2> loads{&whole, &streamed};
  requireArenasPlannedFromTheFiles(backend, flash, loads, weights.tableMinimumBytes);
}

// In whole slots, all of it the floor. Between the smallest store and every expert.
void testAToolsStoreIsItsSize(const RuntimeResourcesConfig &config) {
  const model::StreamableWeights weights =
      model::streamableWeights(config.modelRoot, config.model, {.streamExperts = true});
  const uint64_t size = (weights.expertMinimumBytes + weights.expertBytes) / 2;
  model::ModelLoadOptions options{.readers = std::make_shared<model::SsdReaders>(model::kSsdReaders)};
  require(tools::takeLoadOption("--expert-memory", std::to_string(size), options),
          "--expert-memory is not a tool's load option");
  metal::MetalBackend backend(config.metallibPath.string());
  const model::LoadedModel loaded = model::loadModel(backend, config.modelRoot, config.model, options);
  require(loaded.expertStore() != nullptr, "a tool's --expert-memory below every expert did not stream them");
  const model::ExpertStoreStats store = loaded.expertStore()->stats();
  const uint64_t own = store.capBytes - store.loanBytes;
  require(store.floorBytes == store.capBytes && store.liveBytes == store.capBytes && own <= size &&
              size - own < 2 * store.arenaBytes / store.slots,
          "a tool's store of --expert-memory " + std::to_string(size) + " bytes has a floor of " +
              std::to_string(store.floorBytes) + " bytes and holds " + std::to_string(store.liveBytes) +
              " of its " + std::to_string(store.capBytes));
  const uint64_t unheld = loaded.unheldVisionBytes();
  require(store.loanBytes && loaded.expertStore()->returnLoan(test::admitAll) &&
              loaded.unheldVisionBytes() == unheld + store.loanBytes,
          "a tool's store lent the vision tower's memory to no expert, or did not give it back");
  loaded.expertStore()->release();
  require(loaded.unheldVisionBytes() == unheld, "a released store's loan is charged beside the floor that takes it back");
  require(loaded.expertStore()->restore(test::admitAll), "a tool's store did not come back");
  const uint64_t held = backend.memoryStats().allocatedBytes;
  tools::loadVision(loaded);
  require(backend.memoryStats().allocatedBytes == held + unheld && !loaded.images->deferredBytes(),
          "a tool loaded the vision tower beside the memory its expert store held for it");
}

// A tool that plans its streamed parts holds what splash serve does without an SSD cache. Returns the start.
StreamedStart requireAToolsStoresAreTheStarts(const RuntimeResourcesConfig &config, const std::string &budget) {
  const StreamedStart start = startStreamed(config);
  metal::MetalBackend backend(config.metallibPath.string());
  const ops::ExecutionPlans operators(backend.capabilities(),
                                      config.int8Activations.value_or(config.model.activations()));
  model::ModelLoadOptions options{.readers = std::make_shared<model::SsdReaders>(model::kSsdReaders),
                                  .weights = config.weights,
                                  .lanes = config.lanes};
  tools::planStreamedParts(backend, config.modelRoot, config.model, operators, config.kvFormat, config.stateFormat,
                           config.maximumMemoryBytes, {config.expertMemory, config.pleMemory}, options);
  const model::LoadedModel loaded = model::loadModel(backend, config.modelRoot, config.model, options);
  const model::ExpertStore *experts = loaded.expertStore();
  const uint64_t table = loaded.streamedTable() ? loaded.streamedTable()->committedBytes() : 0;
  const auto own = [](const model::ExpertStoreStats &store) { return store.capBytes - store.loanBytes; };
  require((experts != nullptr) == start.experts.has_value() && table == start.table &&
              (!experts || (own(experts->stats()) == own(*start.experts) &&
                            experts->stats().floorBytes == experts->stats().capBytes)),
          config.buildId + " under " + budget + ": a tool that plans its stores streamed " +
              (experts ? std::to_string(experts->stats().capBytes) : std::string("no")) + " bytes of experts and " +
              std::to_string(table) + " of its table, where the start streams " +
              (start.experts ? std::to_string(start.experts->capBytes) : std::string("no")) + " and " +
              std::to_string(start.table));
  return start;
}

// Under budgets where each part loads whole and where it streams, by default, on auto and off.
void testAToolsStoresAreTheStarts(RuntimeResourcesConfig moe, const char *metallibPath) {
  const StreamedStart whole = requireAToolsStoresAreTheStarts(moe, "no limit");
  require(!whole.experts, "the MoE model's experts did not load whole under a roomy budget");
  const uint64_t holdsEvery = whole.minimumRequired + residentAllowanceBytes(moe);
  for (const uint64_t limit : {holdsEvery - 1, holdsEvery - whole.arenaBytes - 1}) {
    moe.maximumMemoryBytes = limit;
    require(requireAToolsStoresAreTheStarts(moe, std::to_string(limit) + " bytes").experts.has_value(),
            "the MoE model's experts did not stream under a budget short of them");
  }
  const test::TemporaryDirectory root("splash-tool-table");
  RuntimeResourcesConfig flash = flashNextConfig(metallibPath, root.path(), 491'520);
  const model::StreamableWeights weights =
      model::streamableWeights(flash.modelRoot, flash.model, {.streamExperts = true, .streamTable = true});
  const StreamedStart roomy = requireAToolsStoresAreTheStarts(flash, "no limit");
  require(!roomy.table, "Flash-Next's table did not load whole under a roomy budget");
  flash.maximumMemoryBytes = roomy.minimumRequired + residentAllowanceBytes(flash) -
                             (weights.tableBytes - weights.tableMinimumBytes) / 2;
  require(requireAToolsStoresAreTheStarts(flash, std::to_string(flash.maximumMemoryBytes) + " bytes").table != 0,
          "Flash-Next's table did not stream under a budget short of it");
  flash.pleMemory = {StreamedSetting::Mode::Off, 0};
  flash.maximumMemoryBytes = 0;
  require(!requireAToolsStoresAreTheStarts(flash, "--ple-memory off").table, "--ple-memory off streamed the table");
}

// One load either way, as the plan is made before the weights load. The automatic SSD cache gives its staging up where
// it alone would stream the experts.
void testAutomaticExpertMemory(RuntimeResourcesConfig config) {
  const model::StreamableWeights weights =
      model::streamableWeights(config.modelRoot, config.model, {.streamExperts = true});
  const StreamedStart whole = startStreamed(config);
  require(!whole.experts && whole.loads == 1 &&
              whole.log.find("Routed experts load with their layers") != std::string::npos,
          "routed experts memory holds did not load with their layers in one load");
  const auto streams = [&](const StreamedStart &start, const char *message) {
    require(start.experts && start.experts->slots > kMoeExperts &&
                start.experts->slots < kMoeLayers * kMoeExperts && start.loads == 1 &&
                start.log.find("--expert-memory auto leaves it beside the floors") != std::string::npos &&
                start.context >= 65'536 && start.memory.peakAllocatedBytes < weights.loadedBytes + weights.expertBytes,
            message);
  };
  // The budget that holds every expert: the floors, all of the experts and
  // the KV kept resident (residentAllowanceBytes).
  const uint64_t holdsEvery = whole.minimumRequired + residentAllowanceBytes(config);
  // A byte short of it, which holds every expert beside all but the arenas.
  config.maximumMemoryBytes = holdsEvery - 1;
  const StreamedStart beside = startStreamed(config);
  streams(beside,
          "experts that fit beside everything but the arenas did not stream through the store the plan sizes, "
          "in one load");
  // The store starts at its floor, the chunks above it reserved and held in
  // the plan (testTwoLaunchesGetOneFloor).
  require(beside.experts->chunks < beside.experts->capChunks &&
              beside.experts->liveBytes == beside.experts->floorBytes &&
              beside.heldBack == beside.experts->capBytes - beside.experts->liveBytes,
          "a streamed store did not start at its floor, the chunks above it held in the plan");
  // Short of that by the arenas too.
  config.maximumMemoryBytes = holdsEvery - whole.arenaBytes - 1;
  streams(startStreamed(config),
          "routed experts memory cannot hold did not stream through the store the plan sizes, in one load");

  // A byte short of every expert beside the automatic SSD cache's staging:
  // the cache gives it up, and they load whole in one load.
  config.cacheDisk = {.automatic = true};
  config.diskVolume = reading(localVolume(500 * kGiB));
  config.maximumMemoryBytes = holdsEvery + config.model.stateLayout.cachedBytes() - 1;
  const StreamedStart yielded = startStreamed(config);
  require(!yielded.experts && !yielded.tier && yielded.loads == 1 &&
              yielded.log.find("SSD cache off: the start holds every routed expert only without it") !=
                  std::string::npos,
          "the automatic SSD cache's staging streamed experts that load whole without it");
  config.maximumMemoryBytes += 1;
  const StreamedStart kept = startStreamed(config);
  require(!kept.experts && kept.tier && kept.loads == 1, "the automatic SSD cache yielded room it had");
  config.cacheDisk = {};
  config.diskVolume = RuntimeResourcesConfig{}.diskVolume;

  config.expertMemory = {StreamedSetting::Mode::Off, 0};
  config.maximumMemoryBytes = 0;
  require(!startStreamed(config).experts, "--expert-memory off streamed the experts");
  // A budget that holds the weights but not their arenas stops the start
  // before anything loads, short by what the arenas lack.
  config.maximumMemoryBytes = whole.minimumRequired - whole.arenaBytes / 2;
  std::optional<protocol::StartShortfall> shortfall;
  const std::string refused = test::capturedStderr([&] {
    try {
      static_cast<void>(RuntimeResources::create(config, 0));
    } catch (const RuntimeResourcesError &error) {
      if (error.stage() == RuntimeResourceStage::MemoryPlanning)
        shortfall = error.shortfall();
    }
  });
  require(shortfall && shortfall->requiredBytes == whole.minimumRequired &&
              shortfall->requiredBytes - shortfall->budgetBytes == whole.arenaBytes / 2 &&
              refused.find("Weights loaded") == std::string::npos,
          "a start without room for its arenas loaded its weights, or was refused without what its floors require");
  config.maximumMemoryBytes = 0;
  const uint64_t size = (weights.expertMinimumBytes + weights.expertBytes) / 2;
  config.expertMemory = {StreamedSetting::Mode::Size, size};
  for (const uint64_t limit : {uint64_t{0}, whole.minimumRequired - 1}) {
    config.maximumMemoryBytes = limit;
    const StreamedStart sized = startStreamed(config);
    const uint64_t own = sized.experts ? sized.experts->capBytes - sized.experts->loanBytes : 0;
    require(sized.experts && sized.loads == 1 && sized.experts->floorBytes == sized.experts->capBytes &&
                sized.experts->liveBytes == sized.experts->capBytes && own <= size &&
                size - own < 2 * sized.experts->arenaBytes / sized.experts->slots &&
                !sized.heldBack &&
                sized.log.find("the " + std::to_string(size >> 20) + " MiB --expert-memory sets") !=
                    std::string::npos &&
                sized.log.find("it gives none back") != std::string::npos,
            "an explicit size did not stream the experts through a store of that size, its floor and its cap, "
            "in one load");
  }
  config.maximumMemoryBytes = 0;
  config.expertMemory = {StreamedSetting::Mode::Size, weights.expertMinimumBytes - 1};
  try {
    static_cast<void>(RuntimeResources::create(config, 0));
    throw std::runtime_error("a size below the smallest store was accepted");
  } catch (const RuntimeResourcesError &error) {
    require(error.stage() == RuntimeResourceStage::Configuration &&
                std::string_view(error.what()).find("is less than its smallest store") != std::string_view::npos,
            "a size below the smallest store was not refused by name before loading");
  }
}

// Under the governor's admission of its arenas, as Bootstrap builds it.
std::unique_ptr<model::Runtime> runtimeOf(RuntimeResources &resources) {
  const EngineMemoryBreakdown &budget = resources.memoryPlan().breakdown();
  std::unique_ptr<model::Runtime> runtime;
  require(static_cast<bool>(resources.memoryGovernor().allocationAdmission()(
              budget.sharedPrefillBytes + budget.sharedDecodeBytes,
              [&] { runtime = std::make_unique<model::Runtime>(resources.modelContext()); })),
          "the runtime's arenas were refused");
  return runtime;
}

// The start names the mode in one line, and the runtime built on it runs it.
void testVerifyRows(const char *metallibPath, RuntimeResourcesConfig moe) {
  struct Started final {
    std::string log;
    bool budget = false;
  };
  const auto start = [](const RuntimeResourcesConfig &config) {
    Started started;
    started.log = test::capturedStderr([&] {
      const auto resources = RuntimeResources::create(config, 0);
      const std::unique_ptr<model::Runtime> runtime = runtimeOf(*resources);
      started.budget = runtime->telemetry().verifyBudget;
    });
    return started;
  };
  const auto requireStart = [&](const RuntimeResourcesConfig &config, std::string_view line, bool budget,
                                const char *message) {
    const Started started = start(config);
    require(started.log.find(line) != std::string::npos && started.budget == budget, message);
  };
  const std::string_view budgeted = "Decode cycles verify the rows of the step their measured costs choose "
                                    "(--verify-rows auto): greedy and seeded outputs can differ from run to run.";
  requireStart(moe, budgeted, true, "a MoE target with resident experts did not budget its rows");
  // A budget a byte short of the whole model's minimum, below the one that
  // holds every expert and the KV allowance, streams them.
  moe.maximumMemoryBytes = startStreamed(moe).minimumRequired - 1;
  requireStart(moe,
               "Decode cycles verify the rows their cost line's floor passes (--verify-rows auto): greedy and "
               "seeded outputs can differ from run to run.",
               true, "a MoE target whose experts stream did not follow its cost line's floor");
  moe.verifyRows = model::VerifyRows::All;
  requireStart(moe, "Decode cycles verify up to eight rows a request (--verify-rows all).", false,
               "--verify-rows all did not verify every row of a MoE target");
  const test::TemporaryDirectory root("splash-verify-rows");
  requireStart(loadableConfig(metallibPath, root.path(), "verify-rows-test"), budgeted, true,
               "a dense target's steps did not follow the verify budget");
}

// The start of config loads its weights and assembles its resources:
// everything the engine checks before and after loading them let it through.
void requireStarts(const RuntimeResourcesConfig &config, const std::string &message) {
  try {
    require(RuntimeResources::create(config, 0) != nullptr, message);
  } catch (const RuntimeResourcesError &error) {
    throw std::runtime_error(message + ": " + error.what());
  }
}

// The arenas its files give, the reserves, one lane's state and the KV runway.
uint64_t minimumBytes(const RuntimeResourcesConfig &config) {
  metal::MetalBackend backend(config.metallibPath.string());
  const ops::ExecutionPlans operators(backend.capabilities(),
                                       config.int8Activations.value_or(config.model.activations()));
  const model::ModelMemoryPlan arenas = model::plannedRuntimeMemory(
      config.model,
      model::targetGeometry(model::plannedTarget(backend, config.modelRoot, config.model, {.weights = config.weights})),
      operators, config.kvFormat, config.stateFormat, {}, config.lanes);
  return minimumRequiredBytes(model::streamableWeights(config.modelRoot, config.model, {}).loadedBytes +
                                  arenas.sharedPrefillPlannedAllocatedBytes +
                                  arenas.sharedDecodePlannedAllocatedBytes + model::kPipelineReserveBytes +
                                  model::kRuntimeOverheadReserveBytes,
                              config.model.stateLayout.laneBytes(),
                              config.model.targetKvLayout, config.lanes)
      .value();
}

void testPersistentCacheNamespace() {
  const model::ModelDescriptor model = model::makeModelDescriptor(
      "namespace-test", model::Qwen3_8Layout{}, test::qwen3_8Draft(),
      test::qwen3_8Vision(), model::TargetSource::Safetensors,
      model::VisionSource::Safetensors);
  const auto identity = [&](char models, std::string_view build, kv::Format format) {
    kv::Layout layout = model.targetKvLayout;
    layout.format = format;
    return makeRuntimeCacheIdentity(std::string(64, models), std::string(64, 'b'), build,
                                    layout, {});
  };
  const std::string name =
      persistentCacheNamespace(identity('a', "build", kv::Format::Int8), model.stateLayout);
  require(name.size() == 32 && name.find_first_not_of("0123456789abcdef") == std::string::npos,
          "a cache namespace is not 32 lowercase hex digits");
  require(persistentCacheNamespace(identity('a', "another build", kv::Format::Int8),
                                   model.stateLayout) == name,
          "the build changed the cache namespace");
  model::CompositeStateLayout states = model.stateLayout, bfloatStates = model.stateLayout;
  ++states.draft.layers;
  bfloatStates.target.format = ops::GdnStateFormat::BFloat16;
  require(persistentCacheNamespace(identity('c', "build", kv::Format::Int8), model.stateLayout) !=
                  name &&
              persistentCacheNamespace(identity('a', "build", kv::Format::BFloat16),
                                       model.stateLayout) != name &&
              persistentCacheNamespace(identity('a', "build", kv::Format::Int8), states) != name,
          "other models or layouts shared a cache namespace");
  // Cached states hold codes whatever the running format, so both formats share a namespace; bf16 activations do not.
  for (const kv::Format format : {kv::Format::Int8, kv::Format::BFloat16}) {
    RuntimeCacheIdentity automatic = identity('a', "build", format), bf16 = automatic;
    bf16.activations = ops::Int8Activations::Off;
    RuntimeCacheIdentity otherBuild = identity('a', "another build", format);
    otherBuild.activations = ops::Int8Activations::Off;
    require(persistentCacheNamespace(bf16, model.stateLayout) != persistentCacheNamespace(automatic, model.stateLayout) &&
                persistentCacheNamespace(bf16, model.stateLayout) == persistentCacheNamespace(otherBuild, model.stateLayout),
            "bf16 activations shared auto's cache namespace, or the build changed theirs");
  }
  // Format 3's name was 0b4ff9eaa3b883eed2a98ac9a4fc5b93: 1.9.1 wrote copies computed from misread experts under it.
  require(name == "615aee96cea4ae32683cf4f7085586e4" &&
              persistentCacheNamespace(identity('a', "build", kv::Format::Int8), model.stateLayout) == name &&
              persistentCacheNamespace(identity('a', "build", kv::Format::Int8), bfloatStates) == name,
          "a dense layout's cache namespace is not the one its codes name in format 4");
  // A QSA layout's pages hold token-major values and the index's pooled
  // keys, and its states the PLE history and the index's pending keys.
  RuntimeCacheIdentity tokenMajor = identity('a', "build", kv::Format::Int8), indexed = tokenMajor;
  tokenMajor.kvLayout.valuesTokenMajor = true;
  indexed.kvLayout.indexDimension = 128;
  model::CompositeStateLayout auxiliary = model.stateLayout;
  auxiliary.target.auxiliaryBytes = 9216;
  require(persistentCacheNamespace(tokenMajor, model.stateLayout) != name &&
              persistentCacheNamespace(indexed, model.stateLayout) != name &&
              persistentCacheNamespace(identity('a', "build", kv::Format::Int8), auxiliary) != name,
          "token-major values, an index or auxiliary state shared a dense layout's cache namespace");
  const auto scaled = [&](double factor) {
    kv::Layout layout = model.targetKvLayout;
    layout.format = kv::Format::Int8;
    return persistentCacheNamespace(makeRuntimeCacheIdentity(std::string(64, 'a'), std::string(64, 'b'), "build",
                                                             layout, {factor, 262144}),
                                    model.stateLayout);
  };
  require(scaled(1.0) == name && scaled(4.0) != name && scaled(2.0) != name && scaled(2.0) != scaled(4.0),
          "YaRN's keys shared a cache namespace with another scaling's");
  // Factors that print alike to six digits still rotate keys differently.
  require(scaled(3.9999999) != scaled(4.0) && scaled(1.0000001) != scaled(1.0000004),
          "factors alike to six digits shared a cache namespace");
  // A target without GDN layers stores nothing in the state format.
  const RuntimeCacheIdentity dense = identity('a', "build", kv::Format::Int8);
  model::CompositeStateLayout attentionOnly{{}, model.stateLayout.draft}, bfloatAttentionOnly = attentionOnly;
  bfloatAttentionOnly.target.format = ops::GdnStateFormat::BFloat16;
  require(persistentCacheNamespace(dense, attentionOnly) != name &&
              persistentCacheNamespace(dense, attentionOnly) == persistentCacheNamespace(dense, bfloatAttentionOnly),
          "a target without GDN layers shared a hybrid's namespace, or took another for its state format");
  RuntimeCacheIdentity windowed = dense, otherWindow = dense, otherLayers = dense;
  windowed.kvLayout.windowTokens = otherLayers.kvLayout.windowTokens = 512;
  otherWindow.kvLayout.windowTokens = 1024;
  windowed.kvLayout.windowedLayers = otherWindow.kvLayout.windowedLayers = 0b1100;
  otherLayers.kvLayout.windowedLayers = 0b0110;
  const std::string windowName = persistentCacheNamespace(windowed, model.stateLayout);
  require(windowName != name && persistentCacheNamespace(otherWindow, model.stateLayout) != windowName &&
              persistentCacheNamespace(otherLayers, model.stateLayout) != windowName,
          "a window, or another window or windowed layers, shared a cache namespace");
}

// The host's refusal is retryable, the engine's limit's is not.
void testWeightBudgetBeforeLoading(const char *metallibPath) {
  const test::TemporaryDirectory root("splash-budget");
  RuntimeResourcesConfig config = loadableConfig(metallibPath, root.path(), "budget-test");

  {
    config.memoryPressure = [] { return MemoryPressure::Critical; };
    try {
      auto resources = RuntimeResources::create(config, 0);
      throw std::runtime_error("model load ignored system pressure");
    } catch (const RuntimeResourcesError &error) {
      require(error.kind() == protocol::StartFailureKind::HostMemory,
              "startup pressure did not remain retryable");
      require(std::string_view(error.what()).find("not enough free memory") !=
                  std::string_view::npos,
              "startup pressure reached the weight loader");
    }
  }
  config.memoryPressure = [] { return MemoryPressure::Warning; };

  // The low ceiling is one byte short of the minimum, so admission must
  // charge the weights and all a model needs beside them.
  const uint64_t minimum = minimumBytes(config);
  config.maximumMemoryBytes = minimum - 1;
  try {
    auto resources = RuntimeResources::create(config, 0);
    throw std::runtime_error("a model beyond its ceiling started");
  } catch (const RuntimeResourcesError &error) {
    require(error.kind() == protocol::StartFailureKind::MemoryBudget,
            "hard weight budget lost its engine-capacity classification");
    const std::string_view text = error.what();
    require(error.stage() == RuntimeResourceStage::MemoryPlanning &&
                text.find("require " + std::to_string(minimum) + " bytes") != std::string_view::npos &&
                text.find("budget is " + std::to_string(minimum - 1) + " bytes") != std::string_view::npos,
            "weight loading began before checking the memory ceiling");
    require(text.find("the vision tower (--language-only leaves it out)") != std::string_view::npos,
            "the refusal of a model with vision did not name its tower");
    // What the start reports in place of Ready (engine::startFailedEvent).
    require(error.shortfall() == protocol::StartShortfall{.bound = protocol::ShortfallBound::MaxMemory,
                                                          .requiredBytes = minimum,
                                                          .budgetBytes = minimum - 1},
            "the refusal lost what the plan's floors require against the ceiling");
  }
  // At the minimum, without a ceiling, or with one above the most it can set
  // on this Mac, which a notice names, the model starts.
  for (const uint64_t ceiling : {minimum, uint64_t{0}, 1024 * kGiB}) {
    config.maximumMemoryBytes = ceiling;
    const std::string log = test::capturedStderr([&] {
      requireStarts(config, "a sufficient weight budget did not start the model");
    });
    require((log.find("--max-memory capped: its 1024.0 GiB exceed the most it can set on this Mac, ") !=
             std::string::npos) == (ceiling == 1024 * kGiB),
            "a ceiling above the budget was capped without a notice, or no ceiling was named");
  }
}

void testMissingAneLayersRefuseStartup(const char *metallibPath) {
  const test::TemporaryDirectory root("splash-missing-ane-layers");
  RuntimeResourcesConfig config = test::museGlimmerConfig(metallibPath, root.path());
  const std::filesystem::path layers = root.path() / "user's layers";
  config.aneFfn = engine::AneFfnSetting::throughLayers(layers);
  config.aneFfn.layerUnits = 1;
  const auto checkRefusal = [&](bool otherPrograms) {
    try {
      static_cast<void>(RuntimeResources::create(config, 0));
    } catch (const std::exception &error) {
      const std::string message = error.what();
      require(message.find("0 of 4 layers match in " + layers.string() + " (--ane-layers)") != std::string::npos,
              "missing Neural Engine layers were not named in the startup refusal: " + message);
      require((message.find("same resolved model root") != std::string::npos) == otherPrograms,
              "startup did not distinguish a different layer key from missing layers: " + message);
      require(message.ends_with("splash' ane-layers '" + root.path().string() + "/user'\\''s layers' '" +
                                root.path().string() + "'"),
              "startup did not quote the command to prepare Neural Engine layers: " + message);
      return;
    }
    throw std::runtime_error("startup accepted a model with missing Neural Engine layers");
  };
  checkRefusal(false);
  const auto foreign = layers / "layers-0123456789abcdef-000-0";
  std::filesystem::create_directories(foreign);
  std::ofstream(foreign / "model.mil") << "other program";
  checkRefusal(true);
}

// No retry changes it, so it goes before any pressure.
void testIncompleteModelIsNamed(const char *metallibPath) {
  const test::TemporaryDirectory root("splash-incomplete");
  RuntimeResourcesConfig config = loadableConfig(metallibPath, root.path(), "incomplete-test");
  std::filesystem::remove_all(root.path() / "vision");
  for (const MemoryPressure pressure : {MemoryPressure::Normal, MemoryPressure::Critical}) {
    config.memoryPressure = [pressure] { return pressure; };
    try {
      auto resources = RuntimeResources::create(config, 0);
      throw std::runtime_error("a model without its vision tower started");
    } catch (const RuntimeResourcesError &error) {
      const std::string_view text = error.what();
      require(error.kind() == protocol::StartFailureKind::Model &&
                  error.stage() == RuntimeResourceStage::ModelLoading &&
                  text.find("incomplete-test") != std::string_view::npos &&
                  text.find("no safetensors weights in " + (root.path() / "vision").string()) !=
                      std::string_view::npos,
              "a model without its vision tower was refused as \"" + std::string(text) + "\"");
    }
  }
}

// An explicit quota's staging is planned whatever it costs, the automatic one's never costs a start.
void testStateStagingNeedsAStartedTier(const char *metallibPath) {
  const test::TemporaryDirectory root("splash-budget");
  RuntimeResourcesConfig config = loadableConfig(metallibPath, root.path(), "budget-test");
  const uint64_t minimum = minimumBytes(config);
  const uint64_t stateBytes = config.model.stateLayout.cachedBytes();
  config.maximumMemoryBytes = minimum;
  config.cacheDisk = {.bytes = stateBytes - 1};
  const std::string notice = test::capturedStderr([&] {
    requireStarts(config, "a quota that holds no state set staging aside");
  });
  require(notice.find("SSD cache off: its quota holds no state of " +
                      std::to_string(stateBytes >> 20) + " MiB") != std::string::npos,
          "the notice of a quota that holds no state did not name the SSD cache");

  // The automatic tier lets a budget with no room for its staging start,
  // and says why it is off.
  config.cacheDisk = {.automatic = true};
  const std::string automatic = test::capturedStderr([&] {
    requireStarts(config, "the automatic tier's staging refused a start");
  });
  require(automatic.find("SSD cache off: the start holds the model only without it") != std::string::npos,
          "the automatic tier did not say the memory budget turned it off");

  config.cacheDisk = {.bytes = stateBytes};
  try {
    auto resources = RuntimeResources::create(config, 0);
    throw std::runtime_error("a model beyond its ceiling started");
  } catch (const RuntimeResourcesError &error) {
    require(error.kind() == protocol::StartFailureKind::MemoryBudget &&
                error.stage() == RuntimeResourceStage::MemoryPlanning &&
                std::string_view(error.what())
                        .find("SSD cache state staging require " +
                              std::to_string(minimum + stateBytes) +
                              " bytes") != std::string_view::npos,
            "a started tier's staging was not counted by name before loading");
  }
  config.maximumMemoryBytes = minimum + stateBytes;
  requireStarts(config, "a budget with room for the staging did not start the model");
}

void testImagePatchCapIsBounded(const char *metallibPath) {
  const test::TemporaryDirectory root("splash-budget");
  RuntimeResourcesConfig config = loadableConfig(metallibPath, root.path(), "budget-test");
  for (const uint32_t patches : {ops::kMaximumImagePatches + 4, 6U}) {
    config.maximumImagePatches = patches;
    try {
      auto resources = RuntimeResources::create(config, 0);
      throw std::runtime_error("an image patch cap outside the protocol's was accepted");
    } catch (const RuntimeResourcesError &error) {
      require(error.stage() == RuntimeResourceStage::Configuration,
              "an invalid image patch cap was not a configuration error");
    }
  }
  config.maximumImagePatches = 4096;
  requireStarts(config, "a smaller image patch cap did not start the model");
}

void testHostMemoryProbeIsRequired(const char *metallibPath) {
  const test::TemporaryDirectory root("splash-budget");
  for (const bool memory : {true, false}) {
    RuntimeResourcesConfig config = loadableConfig(metallibPath, root.path(), "budget-test");
    if (memory)
      config.hostMemory = {};
    else
      config.diskVolume = {};
    try {
      auto resources = RuntimeResources::create(config, 0);
      throw std::runtime_error("resources were assembled without a host memory or volume probe");
    } catch (const RuntimeResourcesError &error) {
      require(error.stage() == RuntimeResourceStage::Configuration,
              memory ? "a missing host memory probe was not a configuration error"
                     : "a missing volume probe was not a configuration error");
    }
  }
}

// The weights alone fit, but not what runs beside them. --max-memory binds, or the most it can set on this Mac.
void testModelBeyondBudgetIsRefusedBeforeLoading(const char *metallibPath) {
  const test::TemporaryDirectory root("splash-budget");
  RuntimeResourcesConfig config = loadableConfig(metallibPath, root.path(), "budget-test");
  config.model = model::makeModelDescriptor("budget-test", model::Qwen3_8Layout{}, test::qwen3_8Draft(),
                                            test::qwen3_8Vision(), model::TargetSource::Safetensors,
                                            model::VisionSource::Safetensors);
  writeModel(root.path(), config.model);
  const DeviceCapabilities capabilities = metal::probeDeviceCapabilities();
  const uint64_t device = EngineMemoryPolicy::hardBudgetBytes(capabilities.recommendedMaxWorkingSetBytes,
                                                              UINT64_MAX, capabilities.physicalMemoryBytes);
  const uint64_t above = model::streamableWeights(root.path(), config.model, {}).loadedBytes + kGiB / 2;
  std::vector<uint64_t> limits{above};
  if (above >= device)
    limits.push_back(device - kGiB / 2);
  for (const uint64_t limit : limits) {
    config.maximumMemoryBytes = limit;
    const bool maxMemory = limit <= device;
    const uint64_t budget = maxMemory ? limit : device;
    try {
      auto resources = RuntimeResources::create(config, 0);
      throw std::runtime_error("a model that cannot fit unexpectedly loaded");
    } catch (const RuntimeResourcesError &error) {
      require(error.kind() == protocol::StartFailureKind::MemoryBudget &&
                  error.stage() == RuntimeResourceStage::MemoryPlanning,
              "a model that cannot fit reached the weight loader");
      require(error.shortfall() &&
                  error.shortfall()->bound ==
                      (maxMemory ? protocol::ShortfallBound::MaxMemory : protocol::ShortfallBound::DeviceMemory) &&
                  error.shortfall()->budgetBytes == budget && error.shortfall()->requiredBytes > budget,
              maxMemory ? "the refusal of a model beyond --max-memory lost what it needed against it"
                        : "the refusal of a model beyond this Mac's Metal budget lost what it needed against it");
    }
  }
}

// A model larger than reclaimable memory starts where swapping makes room, and is refused before it loads elsewhere.
void testStartupAdmissionWeighsWhatIsNotWired(const char *metallibPath) {
  const test::TemporaryDirectory root("splash-budget");
  RuntimeResourcesConfig config = loadableConfig(metallibPath, root.path(), "budget-test");
  model::Qwen3_8Layout target;
  target.layers = 16;
  model::DFlashDraftLayout draft = test::qwen3_8Draft();
  draft.targetLayers = {1, 4, 7, 10, 13};
  config.model = model::makeModelDescriptor("budget-test", target, draft, test::qwen3_8Vision(),
                                            model::TargetSource::Safetensors, model::VisionSource::Safetensors);
  writeModel(root.path(), config.model);
  require(model::streamableWeights(root.path(), config.model, {}).loadedBytes > 3 * kGiB,
          "the model must exceed the sample");
  config.hostMemory = [] { return std::optional<HostMemory>(HostMemory{3 * kGiB, 3 * kGiB, 64 * kGiB}); };
  requireStarts(config, "a model larger than reclaimable host memory refused to start");

  // Unmeasurable telemetry waits the same way.
  for (std::optional<uint64_t> available :
       {std::optional<uint64_t>(3 * kGiB), std::optional<uint64_t>()}) {
    config.hostMemory = [available] {
      return available ? std::optional<HostMemory>(HostMemory{*available, *available}) : std::nullopt;
    };
    try {
      auto resources = RuntimeResources::create(config, 0);
      throw std::runtime_error("model load ignored the macOS reserve");
    } catch (const RuntimeResourcesError &error) {
      require(error.kind() == protocol::StartFailureKind::HostMemory,
              "exhausted host memory did not remain retryable");
      require(std::string_view(error.what()).find("not enough free memory") !=
                  std::string_view::npos,
              "exhausted host memory reached the weight loader");
    }
  }
}

// The memory plan takes the vision category from what loaded, so a model
// with vision whose loader produced no vision bytes must stop here.
void testLoadedVisionIsRequiredOnlyWithVision() {
  model::LoadedModel loaded;
  loaded.descriptor = model::makeModelDescriptor(
      "loaded-test", model::Qwen3_8Layout{}, test::qwen3_8Draft(),
      test::qwen3_8Vision(), model::TargetSource::Safetensors,
      model::VisionSource::Safetensors);
  model::Qwen3_8Weights target;
  target.actualAllocatedBytes = 1;
  target.manifestFingerprintSha256 = "target";
  loaded.target = std::move(target);
  loaded.draft.actualAllocatedBytes = 1;
  loaded.manifestFingerprintSha256 = "model";
  require(loaded.descriptor.hasVision(), "the test model has no vision");
  rejects([&] { requireLoadedModel(loaded); },
          "loaded model has incomplete allocation accounting",
          "a multimodal model without loaded vision weights was accepted");
  loaded.vision.actualAllocatedBytes = 1;
  requireLoadedModel(loaded);
  loaded.vision.actualAllocatedBytes = 0;
  loaded.descriptor.visionSource = model::VisionSource::None;
  requireLoadedModel(loaded);
}

// At its real throw site; here the host's refusal before the weights are opened.
void testFailedStepIsNamed(const char *metallibPath) {
  using namespace std::chrono_literals;
  const test::TemporaryDirectory root("splash-assembly");
  RuntimeResourcesConfig config = loadableConfig(metallibPath, root.path(), "assembly-test");
  const auto host = [&](uint64_t available) {
    config.hostMemory = [available] { return std::optional<HostMemory>(HostMemory{available, available}); };
  };
  // The suite's one complete start also reports the SSD cache's quota, by its volume's room.
  host(64 * kGiB);
  const std::optional<DiskVolume> temporary = volumeOf(std::filesystem::temp_directory_path());
  require(temporary && temporary->local, "the temporary files' volume is not a local volume measured");
  config.cacheDisk = {.bytes = temporary->sizeBytes};
  const std::string started =
      test::capturedStderr([&] { static_cast<void>(RuntimeResources::create(config, 0)); });
  const size_t at = started.find("SSD cache: up to ");
  const std::string line =
      at == std::string::npos ? std::string() : started.substr(at, started.find('\n', at) - at);
  require(line.find(" of temporary files in ") != std::string::npos &&
              line.find(" (the ") != std::string::npos &&
              line.find(" its volume has beyond the ") != std::string::npos &&
              line.find("; KV pages of ") != std::string::npos &&
              line.find("--max-cache-disk 0 turns it off.") != std::string::npos,
          "a start did not report its SSD cache by that name, or a size its volume limits as the "
          "volume's room");
  config.cacheDisk = {};
  const auto refusal = [&] {
    try {
      static_cast<void>(RuntimeResources::create(config, 0));
    } catch (const RuntimeResourcesError &error) {
      return RuntimeBootstrapError(error).report();
    }
    throw std::runtime_error("resources were assembled on a host short of memory");
  };
  const auto failure = [&](uint64_t available) {
    host(available);
    return refusal();
  };
  const uint64_t reserve = EngineMemoryPolicy::hostAvailableReserveBytes(
      metal::probeDeviceCapabilities().physicalMemoryBytes);
  const RuntimeBootstrapReport before = failure(reserve / 2);
  require(before.resourceStage == RuntimeResourceStage::ModelLoading &&
              before.kind == protocol::StartFailureKind::HostMemory &&
              before.message.find("not enough free memory to start") != std::string::npos,
          "a start the host refused before the weights loaded named another step");
  require(before.message.find("--max-memory") != std::string::npos,
          "a start the host refused did not name --max-memory as a remedy");
  const auto first = StartupRetryWindow::Clock::time_point{};
  require(StartupRetryWindow(30s).retryUntil(before, first) == first + 30s,
          "a start the host refused was not retried");
  // The host has its reserve, but not what the weights take beside it.
  const RuntimeBootstrapReport next = failure(reserve + 1);
  require(next.kind == protocol::StartFailureKind::HostMemory &&
              next.message.find(" MiB needed next, " + std::to_string(reserve / kMiB) + " MiB protected for macOS") !=
                  std::string::npos,
          "a model the host has no room for was not refused by its size: " + next.message);
  // Short only once the weights are loaded, as a streamed table's rows can leave it.
  uint64_t available = 64 * kGiB;
  config.hostMemory = [&] { return std::optional<HostMemory>(HostMemory{available, available}); };
  config.cacheDisk = {.automatic = true};
  config.diskVolume = [&](const std::filesystem::path &) {
    available = reserve / 2;
    return std::optional<DiskVolume>(localVolume(0));
  };
  const std::string message = refusal().message;
  require(message.starts_with("not enough free memory to start ("),
          "a host short of memory once the weights were loaded refused the start as: " + message);
}

// No start retries it, as a retry would take the memory from another process. The read of the cache's volume stands in
// for a command of the assembly.
void testACommandOutOfMemoryInAssemblyIsCommandMemory(const char *metallibPath) {
  using namespace std::chrono_literals;
  using Kind = protocol::StartFailureKind;
  const test::TemporaryDirectory root("splash-command-memory");
  RuntimeResourcesConfig config = loadableConfig(metallibPath, root.path(), "command-memory-test");
  config.cacheDisk = {.automatic = true};
  for (const bool outOfMemory : {true, false}) {
    config.diskVolume = [outOfMemory](const std::filesystem::path &) -> std::optional<DiskVolume> {
      throw metal::MetalBackendError("Metal command 2 failed: Insufficient Memory", outOfMemory);
    };
    const std::string what = outOfMemory ? "for want of GPU memory" : "otherwise";
    try {
      static_cast<void>(test::capturedStderr([&] { static_cast<void>(RuntimeResources::create(config, 0)); }));
      throw std::runtime_error("resources were assembled past a command that failed " + what);
    } catch (const RuntimeResourcesError &error) {
      const RuntimeBootstrapReport report = RuntimeBootstrapError(error).report();
      const Kind kind = startFailedEvent(report).kind;
      require(report.resourceStage == RuntimeResourceStage::StorageAllocation &&
                  kind == (outOfMemory ? Kind::CommandMemory : Kind::Internal) &&
                  report.message == (outOfMemory ? startMemoryRefusal("Metal command 2 failed: Insufficient Memory")
                                                 : "Metal command 2 failed: Insufficient Memory"),
              "a start whose command failed " + what + " in resource assembly failed as kind " +
                  std::to_string(static_cast<int>(kind)));
      require(!StartupRetryWindow(30s).retryUntil(report, StartupRetryWindow::Clock::time_point{}),
              "a start whose command failed " + what + " in resource assembly was retried");
    }
  }
}

// Until serving begins, only what would refuse loading refuses what the start allocates.
void testStartGrowsThroughHostPressure(const char *metallibPath) {
  const test::TemporaryDirectory root("splash-start-pressure");
  RuntimeResourcesConfig config = loadableConfig(metallibPath, root.path(), "start-pressure-test");
  const uint64_t reserve = EngineMemoryPolicy::hostAvailableReserveBytes(
      metal::probeDeviceCapabilities().physicalMemoryBytes);
  // A host with its reserve but not the warning margin beyond it, then one
  // with ample room while macOS warns.
  for (const bool warning : {false, true}) {
    const uint64_t available = warning ? 64 * kGiB : reserve + kHostMarginBytes / 2;
    config.hostMemory = [available] {
      return std::optional<HostMemory>(HostMemory{available, available});
    };
    config.memoryPressure = [warning] {
      return warning ? MemoryPressure::Warning : MemoryPressure::Normal;
    };
    const std::string host = warning ? "under macOS's warning" : "short of the warning margin";
    std::unique_ptr<RuntimeResources> resources;
    static_cast<void>(
        test::capturedStderr([&] { resources = RuntimeResources::create(config, 0); }));
    const metal::AllocationAdmission admit = resources->memoryGovernor().allocationAdmission();
    const EngineMemoryBreakdown &budget = resources->memoryPlan().breakdown();
    std::unique_ptr<model::RuntimeModel> runtime;
    require(static_cast<bool>(admit(budget.sharedPrefillBytes + budget.sharedDecodeBytes, [&] {
              runtime = model::createRuntime(resources->modelContext());
            })),
            "the start's arenas waited " + host);
    {
      const test::ClaimScope request(resources->memoryGovernor(), ClaimClass::Start);
    }
    // The warmup's lane state; it throws if refused.
    {
      const KvPool::RunwayHold runway(resources->kvPool());
      static_cast<void>(runtime->warmupPrefill(runtime->maximumPrefillWarmupRows(),
                                               model::PrefillWarmup::RunFirstLayers));
      static_cast<void>(runtime->warmupDecodeBatch(1));
    }
    resources->beginServing();
    const test::ClaimScope growth(resources->memoryGovernor(), ClaimClass::Growth);
    const metal::AllocationResult grown = admit(kMiB, [] {});
    require(!grown && grown.failure == metal::AllocationFailure::HostPressure,
            "growth that no request in service needs went on " + host + " once serving began");
  }
}

// macOS counts the lanes' states given back only a moment later, so the last check must wait for that.
void testStartChecksTheReserveWithWhatItServes(const char *metallibPath) {
  const test::TemporaryDirectory root("splash-start-reserve");
  RuntimeBootstrapConfig config;
  // A build no start has served measures every width's step costs.
  config.resources = loadableConfig(metallibPath, root.path(), root.path().filename().string());
  // The host refuses the next two checks after a lane's state went back, as macOS would.
  id<MTLDevice> device = MTLCreateSystemDefaultDevice();
  const uint64_t lane = config.resources.model.stateLayout.laneBytes();
  uint64_t checked = 0;
  uint64_t peak = 0;
  int refused = 0;
  config.resources.hostMemory = [&, host = config.resources.hostMemory] {
    checked = device.currentAllocatedSize;
    peak = std::max(peak, checked);
    if (checked + lane <= peak && refused < 2) {
      ++refused;
      return std::optional<HostMemory>(HostMemory{0, 0});
    }
    return host();
  };
  std::unique_ptr<ServingRuntime> bootstrap;
  std::vector<uint8_t> output;
  const std::string started = test::capturedStderr([&] {
    bootstrap = ServingRuntime::start(
        config, [&](std::span<const uint8_t> bytes) { output.insert(output.end(), bytes.begin(), bytes.end()); },
        [] { return 0.0; });
    bootstrap->announceReady();
  });
  const size_t at = started.find("Runtime precision on GPU family ");
  require(at != std::string::npos && started.find("Weights loaded") < at &&
              started.find(" cores: weights original, as their files store them (--weights), KV cache int8 "
                           "(--kv-format), cached states ",
                           at) != std::string::npos &&
              started.find(" (--activations)", at) != std::string::npos,
          "a start did not name the precision it runs at after its warmup:\n" + started);
  require(refused == 2, "the start checked the host before it gave back its warmups' idle state");
  // Under shader validation less than a lane of it leaves Metal's count only a moment later.
  require(checked < device.currentAllocatedSize + 2 * lane,
          "the start's last check of the host counted the lanes' state its warmups left idle");
  // The device count of status left it at once, without a sample.
  const metal::MetalBackend &backend = bootstrap->resources().backend();
  const uint64_t reported = backend.memoryStats().deviceCurrentAllocatedBytes;
  const uint64_t sampled = backend.refreshMemoryStats().deviceCurrentAllocatedBytes;
  require(std::max(reported, sampled) - std::min(reported, sampled) < lane,
          "the device count status reports kept the state the start gave back until the next sample");
  // The runtime answers its loop's status requests itself.
  require(bootstrap->nativeLoop().receive(protocol::peer::serialize(protocol::StatusRequestFrame{1})),
          "the loop refused a status request");
  std::string status;
  for (const protocol::EngineEvent &event : protocol::peer::decodeEvents(output))
    if (const auto *answer = std::get_if<protocol::StatusJsonEvent>(&event); answer && answer->correlationId == 1)
      status = answer->json;
  require(status.find("\"memory_limited_steps\":[]") != std::string::npos &&
              status.find("\"memory_audit\":{\"scope\":\"startup_warmup\",\"valid\":true,") != std::string::npos,
          "the start did not warm every decode width, or its loop did not answer with its status: " + status);
}

// The start names the factor and the context; arenas and RoPE tables take YaRN's frequencies and attention factor.
void testYarnRuntime(const char *metallibPath) {
  const test::TemporaryDirectory root("splash-yarn");
  RuntimeResourcesConfig config = loadableConfig(metallibPath, root.path(), "yarn-test");
  config.model = model::servedFor(std::move(config.model), 1'010'000);
  std::unique_ptr<RuntimeResources> resources;
  const std::string started =
      test::capturedStderr([&] { resources = RuntimeResources::create(config, 0); });
  require(started.find("YaRN is on: the target's RoPE is scaled by 3.85284 for 1010000 tokens of context, past the "
                       "native window of 262144. Static YaRN changes answers at every length, so pass a "
                       "--max-context above 262144 only when a request needs it.") != std::string::npos,
          "a start with YaRN did not name its factor and the context it serves");
  const model::RuntimeContext context = resources->modelContext();
  const auto geometry = model::RuntimeGeometry::from(context.model, kv::Format::Int8, ops::GdnStateFormat::Float32);
  require(geometry.target.ropeScaling == config.model.ropeScaling && geometry.target.contextTokens() == 1'010'000,
          "the runtime's geometry lost YaRN or its window");
  std::array<float, SPLASH_TARGET_ROPE_PAIRS> expected{};
  model::rotaryInverseFrequencies(geometry.target.rotaryTheta, geometry.target.rotaryPairs,
                                  geometry.target.ropeScaling, expected);
  const metal::AllocationAdmission admit = resources->memoryGovernor().allocationAdmission();
  const EngineMemoryBreakdown &budget = resources->memoryPlan().breakdown();
  std::unique_ptr<model::RuntimeModel> runtime;
  require(static_cast<bool>(admit(budget.sharedPrefillBytes + budget.sharedDecodeBytes, [&] {
            const model::PrefillArena arena(context.backend, geometry, context.operators);
            require(std::memcmp(arena.get(model::PrefillTensor::TargetInverseFrequencies).contents(),
                                expected.data(), sizeof(expected)) == 0,
                    "the prefill arena does not hold YaRN's frequencies");
          })),
          "the YaRN prefill arena was refused");
  require(static_cast<bool>(admit(budget.sharedPrefillBytes + budget.sharedDecodeBytes,
                                  [&] { runtime = model::createRuntime(context); })),
          "the YaRN runtime's arenas were refused");
  const KvPool::RunwayHold runway(resources->kvPool());
  static_cast<void>(runtime->warmupPrefill(runtime->maximumPrefillWarmupRows(),
                                           model::PrefillWarmup::RunFirstLayers));
  static_cast<void>(runtime->warmupDecodeBatch(1));
}

// As a start warms prefill (Bootstrap).
void warmPrefill(model::RuntimeModel &runtime) {
  static_cast<void>(runtime.warmupPrefill(runtime.maximumPrefillWarmupRows(),
                                          model::PrefillWarmup::RunFirstLayers));
  for (const uint32_t rows : runtime.prefillRowClasses())
    static_cast<void>(runtime.warmupPrefill(rows, model::PrefillWarmup::PipelinesOnly));
}

// A start short of memory may skip the restore's warmup: prefill warmups must create the draft rebuild's pipelines.
void testARestoreAfterTheOtherWarmupsCreatesNothing(const char *metallibPath) {
  const test::TemporaryDirectory root("splash-restore-pipelines");
  RuntimeResourcesConfig config = loadableConfig(metallibPath, root.path(), "restore-pipelines-test");
  std::unique_ptr<RuntimeResources> resources;
  static_cast<void>(test::capturedStderr([&] { resources = RuntimeResources::create(config, 0); }));
  const std::unique_ptr<model::Runtime> runtime = runtimeOf(*resources);
  const KvPool::RunwayHold runway(resources->kvPool());
  warmPrefill(*runtime);
  static_cast<void>(runtime->warmupDecodeBatch(1));
  metal::MetalBackend &backend = resources->backend();
  backend.beginServing();
  const std::string log = test::capturedStderr([&] { static_cast<void>(runtime->warmupCompositeStateRestore()); });
  require(backend.pipelinesCreatedWhileServing() == 0,
          "a restore after the start's other warmups created pipelines: " + log);
}

// Its prefill, every decode width and the state restore, on one, two, three and five lanes.
void testRuntimesOfOtherLanesWarm(const char *metallibPath) {
  for (const uint32_t lanes : {1U, 2U, 3U, 5U}) {
    const test::TemporaryDirectory root("splash-lanes-" + std::to_string(lanes));
    RuntimeResourcesConfig config = loadableConfig(metallibPath, root.path(), "lanes-test");
    config.lanes = lanes;
    std::unique_ptr<RuntimeResources> resources;
    static_cast<void>(test::capturedStderr([&] { resources = RuntimeResources::create(config, 0); }));
    const EngineMemoryBreakdown &budget = resources->memoryPlan().breakdown();
    require(budget.maximumBatchWidth == lanes, "a start of " + std::to_string(lanes) + " lanes planned others");
    const std::unique_ptr<model::Runtime> runtime = runtimeOf(*resources);
    require(runtime->commandLimits().lanes == lanes, "a runtime of " + std::to_string(lanes) + " lanes runs others");
    const KvPool::RunwayHold runway(resources->kvPool());
    static_cast<void>(runtime->warmupPrefill(runtime->maximumPrefillWarmupRows(),
                                             model::PrefillWarmup::RunFirstLayers));
    for (uint32_t width = 1; width <= lanes; ++width) static_cast<void>(runtime->warmupDecodeBatch(width));
    static_cast<void>(test::capturedStderr([&] { static_cast<void>(runtime->warmupCompositeStateRestore()); }));
    rejects([&] { static_cast<void>(runtime->warmupDecodeBatch(lanes + 1)); }, "invalid decode warmup width",
            "a runtime of " + std::to_string(lanes) + " lanes warmed a wider batch");
  }
}

// Widths 2 and 3 prepared without a step (RuntimeModel::prepareDecodeBatches), or not, which the check must see.
void testAPreparedWidthCreatesNothingWhileServing(const char *metallibPath) {
  for (const bool prepared : {false, true}) {
    const test::TemporaryDirectory root(std::string("splash-prepared-width-") + (prepared ? "on" : "off"));
    RuntimeResourcesConfig config = loadableConfig(metallibPath, root.path(), "prepared-width-test");
    config.lanes = 3;
    config.verifyRows = model::VerifyRows::All;
    std::unique_ptr<RuntimeResources> resources;
    static_cast<void>(test::capturedStderr([&] { resources = RuntimeResources::create(config, 0); }));
    const std::unique_ptr<model::Runtime> runtime = runtimeOf(*resources);
    const KvPool::RunwayHold runway(resources->kvPool());
    warmPrefill(*runtime);
    static_cast<void>(runtime->warmupDecodeBatch(1));
    static_cast<void>(test::capturedStderr([&] {
      if (prepared) runtime->prepareDecodeBatches(std::vector<uint32_t>{2, 3}, [](uint32_t) {});
      static_cast<void>(runtime->warmupCompositeStateRestore());
    }));
    metal::MetalBackend &backend = resources->backend();
    backend.beginServing();
    auto &executor = dynamic_cast<model::Runtime &>(*runtime);
    const std::vector<uint32_t> prompt{11, 12, 13, 14, 15, 16, 17, 18};
    const std::string log = test::capturedStderr([&] {
      std::vector<ModelBatchItem> items;
      for (uint32_t lane = 0; lane < config.lanes; ++lane) {
        const uint64_t id = 900 + lane;
        // Two pages a lane: its prompt and two verify blocks.
        const std::vector<uint32_t> pages{2 * lane, 2 * lane + 1};
        executor.beginColdRequest({.id = id, .prompt = prompt, .maxNewTokens = 64}, lane);
        ModelBatchItem item{.requestId = id,
                            .logicalPosition = 0,
                            .tokenCount = static_cast<uint32_t>(prompt.size()),
                            .pageTable = pages,
                            .pageTableRevision = 1};
        item.inputTokens = prompt;
        const auto prefilled = executor.prefill(
            {.kind = WorkKind::Prefill, .items = {{id, static_cast<uint32_t>(prompt.size())}}},
            std::span<const ModelBatchItem>(&item, 1));
        require(prefilled.size() == 1 && prefilled[0].failure.empty(), "a lane's prompt failed");
        items.push_back({.requestId = id,
                         .logicalPosition = prompt.size(),
                         .pageTable = pages,
                         .pageTableRevision = 1});
      }
      for (const uint32_t width : {2u, 3u}) {
        BatchPlan plan{.kind = WorkKind::Decode};
        for (uint32_t lane = 0; lane < width; ++lane) plan.items.push_back({items[lane].requestId, 0});
        const auto decoded = executor.decode(plan, std::span(items).first(width));
        require(decoded.size() == width, "a wider cycle failed");
        for (uint32_t lane = 0; lane < width; ++lane) {
          require(decoded[lane].failure.empty() && !decoded[lane].outputTokens.empty(), "a lane's cycle failed");
          items[lane].logicalPosition += decoded[lane].outputTokens.size() - decoded[lane].outputTokensWithoutKv;
        }
      }
      for (const ModelBatchItem &item : items) executor.end(item.requestId);
    });
    if (prepared)
      require(backend.pipelinesCreatedWhileServing() == 0,
              "a width prepared without its warmup created pipelines while serving: " + log);
    else
      require(backend.pipelinesCreatedWhileServing() > 0,
              "a width neither warmed nor prepared created no pipeline serving: the check sees nothing");
  }
}

// Every prompt chunk and decode width warms, and cycles of one and two lanes then create no pipeline.
void requireTwoLanesServe(RuntimeResourcesConfig config, const std::string &what) {
  config.lanes = 2;
  std::unique_ptr<RuntimeResources> resources;
  static_cast<void>(test::capturedStderr([&] { resources = RuntimeResources::create(config, 0); }));
  const std::unique_ptr<model::Runtime> runtime = runtimeOf(*resources);
  const KvPool::RunwayHold runway(resources->kvPool());
  warmPrefill(*runtime);
  for (uint32_t width = 1; width <= config.lanes; ++width) static_cast<void>(runtime->warmupDecodeBatch(width));
  static_cast<void>(test::capturedStderr([&] { static_cast<void>(runtime->warmupCompositeStateRestore()); }));
  metal::MetalBackend &backend = resources->backend();
  backend.beginServing();
  auto &executor = dynamic_cast<model::Runtime &>(*runtime);
  const std::vector<uint32_t> prompt{11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21};
  const uint32_t unitPages = config.model.targetKvLayout.windowUnitPages(), blockPages = 1 + unitPages;
  std::vector<std::vector<uint32_t>> pageTables(config.lanes);
  std::vector<std::vector<std::vector<uint32_t>>> windowTables(config.lanes);
  for (uint32_t lane = 0; lane < config.lanes; ++lane) {
    const uint32_t first = 2 * lane * blockPages;
    pageTables[lane] = {first, first + blockPages};
    for (uint32_t unit = 1; unit <= unitPages; ++unit)
      windowTables[lane].push_back({first + unit, first + blockPages + unit});
  }
  const std::string log = test::capturedStderr([&] {
    std::vector<ModelBatchItem> items;
    for (uint32_t lane = 0; lane < config.lanes; ++lane) {
      const uint64_t id = 700 + lane;
      const std::vector<uint32_t> &pages = pageTables[lane];
      executor.beginColdRequest({.id = id, .prompt = prompt, .maxNewTokens = 64}, lane);
      ModelBatchItem item{.requestId = id,
                          .logicalPosition = 0,
                          .tokenCount = static_cast<uint32_t>(prompt.size()),
                          .pageTable = pages,
                          .pageTableRevision = 1,
                          .windowTables = windowTables[lane]};
      item.inputTokens = prompt;
      const auto prefilled =
          executor.prefill({.kind = WorkKind::Prefill, .items = {{id, static_cast<uint32_t>(prompt.size())}}},
                           std::span<const ModelBatchItem>(&item, 1));
      require(prefilled.size() == 1 && prefilled[0].failure.empty(),
              "a lane's prompt failed on " + what + (prefilled.size() == 1 ? ": " + prefilled[0].failure : ""));
      items.push_back({.requestId = id,
                       .logicalPosition = prompt.size(),
                       .pageTable = pages,
                       .pageTableRevision = 1,
                       .windowTables = windowTables[lane]});
    }
    for (const uint32_t width : {1u, 2u, 2u}) {
      BatchPlan plan{.kind = WorkKind::Decode};
      for (uint32_t lane = 0; lane < width; ++lane) plan.items.push_back({items[lane].requestId, 0});
      const auto decoded = executor.decode(plan, std::span(items).first(width));
      require(decoded.size() == width, "a cycle failed on " + what);
      for (uint32_t lane = 0; lane < width; ++lane) {
        require(decoded[lane].failure.empty() && !decoded[lane].outputTokens.empty(),
                "a lane's cycle failed on " + what + ": " + decoded[lane].failure);
        items[lane].logicalPosition += decoded[lane].outputTokens.size() - decoded[lane].outputTokensWithoutKv;
      }
    }
    for (const ModelBatchItem &item : items) executor.end(item.requestId);
  });
  require(backend.pipelinesCreatedWhileServing() == 0, what + " created pipelines while serving: " + log);
}

// 16 query heads over 2 KV heads and causal rows, as RadixArk's Qwen4-35B-A3B draft has.
void testANarrowCausalDraftServes(const char *metallibPath) {
  const test::TemporaryDirectory root("splash-narrow-draft");
  const RuntimeResourcesConfig config =
      loadableConfig(metallibPath, root.path(), "narrow-draft-test", {.query = 16, .kv = 2, .causal = true});
  require(config.model.draft.attentionShape() == ops::DraftAttentionShape{2048, 512, 2560, 2048, 16, 2, 128, true},
          "the narrow causal draft made another attention");
  requireTwoLanesServe(config, "the narrow causal draft's model");
}

// The arena of the split's own chunks over memory lent in pieces (model::PrefillArena's constructor over them) holds
// what an arena of its own memory holds: every tensor of the same size, two of them in shared memory where the other
// arena's are and nowhere else, each inside one piece, and the same constants once written, whatever the lender left.
// Pieces of other sizes are refused, as is the loan of a workspace such an arena does not own.
void testAnArenaOverLentPieces(const char *metallibPath) {
  const test::TemporaryDirectory root("splash-lent-arena");
  const RuntimeResourcesConfig config = test::museGlimmerConfig(metallibPath, root.path());
  metal::MetalBackend backend(metallibPath);
  const model::LoadedModel loaded = model::loadModel(backend, config.modelRoot, config.model);
  const ops::ExecutionPlans plans(backend.capabilities(), ops::Int8Activations::Off);
  const std::optional<model::RuntimeGeometry> geometry =
      model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32).splitGeometry();
  require(geometry.has_value(), "a small Muse Glimmer has no chunks of the split's own");
  std::vector<metal::MetalBuffer> pieces;
  for (const uint64_t bytes : model::prefillArenaLayout(*geometry, plans).pieces()) {
    pieces.push_back(backend.allocateBuffer(bytes, metal::BufferStorage::Shared, "lent-piece"));
    std::memset(pieces.back().contents(), 0xA7, bytes);
  }
  const model::PrefillArena own(backend, *geometry, plans), lent(backend, *geometry, plans, pieces);
  const auto untouched = [&] {
    return std::ranges::all_of(pieces, [](const metal::MetalBuffer &piece) {
      const auto *bytes = static_cast<const uint8_t *>(piece.contents());
      return std::all_of(bytes, bytes + piece.sizeBytes(), [](uint8_t byte) { return byte == 0xA7; });
    });
  };
  require(untouched(), "an arena over lent memory wrote to it before it was told to");
  // Every tensor of both arenas, a group's by its last chunk's view, which ends where the tensor ends.
  std::vector<std::pair<metal::MetalBuffer, metal::MetalBuffer>> tensors;
  const auto add = [&](const metal::MetalBuffer &a, const metal::MetalBuffer &b, const std::string &name) {
    require(static_cast<bool>(a) == static_cast<bool>(b) && (!a || a.sizeBytes() == b.sizeBytes()),
            "an arena over lent memory holds another " + name);
    if (a) tensors.push_back({a, b});
  };
  for (uint32_t chunk = 0; chunk < geometry->prefillChunks; ++chunk) {
    for (uint32_t index = 0; index < model::prefillTensorCount; ++index)
      add(own.get(static_cast<model::PrefillTensor>(index), chunk), lent.get(static_cast<model::PrefillTensor>(index), chunk),
          "prefill tensor " + std::to_string(index));
    for (uint32_t index = 0; index < model::targetTensorCount; ++index)
      add(own.target().get(static_cast<model::TargetTensor>(index), chunk),
          lent.target().get(static_cast<model::TargetTensor>(index), chunk), "target tensor " + std::to_string(index));
  }
  const auto within = [](const metal::MetalBuffer &view, const metal::MetalBuffer &whole) {
    const auto *at = static_cast<const uint8_t *>(view.contents()), *from = static_cast<const uint8_t *>(whole.contents());
    return at >= from && at + view.sizeBytes() <= from + whole.sizeBytes();
  };
  const auto meet = [](const metal::MetalBuffer &a, const metal::MetalBuffer &b) {
    const auto *x = static_cast<const uint8_t *>(a.contents()), *y = static_cast<const uint8_t *>(b.contents());
    return x < y + b.sizeBytes() && y < x + a.sizeBytes();
  };
  size_t shared = 0;
  for (size_t i = 0; i < tensors.size(); ++i) {
    require(std::ranges::count_if(pieces, [&](const auto &piece) { return within(tensors[i].second, piece); }) == 1,
            "a tensor of an arena over lent memory does not lie in one piece");
    for (size_t j = 0; j < i; ++j) {
      const bool expected = meet(tensors[i].first, tensors[j].first);
      shared += expected;
      require(meet(tensors[i].second, tensors[j].second) == expected,
              "tensors " + std::to_string(j) + " and " + std::to_string(i) + " of an arena over lent memory " +
                  (expected ? "do not share memory" : "share memory"));
    }
  }
  require(tensors.size() > 20 && shared, "the arenas' tensors were not compared");
  lent.writeConstants(*geometry);
  for (const model::PrefillTensor tensor : {model::PrefillTensor::TargetInverseFrequencies,
                                            model::PrefillTensor::DraftInverseFrequencies,
                                            model::PrefillTensor::LinearCounters})
    require(!own.get(tensor) || !std::memcmp(own.get(tensor).contents(), lent.get(tensor).contents(), own.get(tensor).sizeBytes()),
            "an arena over lent memory holds other constants");
  require(!lent.borrowTarget(backend, 4096, 0), "an arena over lent memory lent on what it does not own");
  std::swap(pieces[0], pieces[1]);
  rejects([&] { const model::PrefillArena refused(backend, *geometry, plans, pieces); }, "not of its pieces' sizes",
          "an arena took pieces of other sizes");
  std::swap(pieces[0], pieces[1]);
  pieces.pop_back();
  rejects([&] { const model::PrefillArena refused(backend, *geometry, plans, pieces); }, "not of its pieces' sizes",
          "an arena took a piece too few");
}

// The arena of commands of more than two of the split's steps (model::SplitArenaPlan) lies in the usual arena's idle
// tensors and in lent memory. Whatever its commands write, the usual arena keeps its constants, and whatever the usual
// commands write in what lies between commands, the split's keeps its own; a carried tensor's copies are its chunks' in
// turn, and no two tensors of one phase meet; and a chunk's captured rows begin past those of the chunks before,
// those of the draft's sum past the whole tiles its passes write (DFlashDraftLayout::contextByLayers).
void testAnArenaInTheUsualOnesIdleTensors(const char *metallibPath, bool byLayers) {
  const test::TemporaryDirectory root("splash-shared-arena");
  RuntimeResourcesConfig config = test::museGlimmerConfig(metallibPath, root.path());
  std::get<model::MuseGlimmerLayout>(config.model.target).splitPrefillSteps = 6;
  config.model.draft.contextByLayers = byLayers;
  metal::MetalBackend backend(metallibPath);
  const model::LoadedModel loaded = model::loadModel(backend, config.modelRoot, config.model);
  const ops::ExecutionPlans plans(backend.capabilities(), ops::Int8Activations::Off);
  const model::RuntimeGeometry geometry =
      model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32);
  const model::RuntimeGeometry split = geometry.splitGeometry().value();
  require(split.sharesRows && split.prefillChunks == 6, "a small Muse Glimmer has no commands of six steps");
  const model::PrefillArena usual(backend, geometry, plans);
  const model::SplitArenaPlan plan = model::splitArenaPlan(geometry, split, plans);
  std::vector<metal::MetalBuffer> pieces;
  for (const uint64_t bytes : plan.lentBytes()) {
    pieces.push_back(backend.allocateBuffer(bytes, metal::BufferStorage::Shared, "lent-piece"));
    std::memset(pieces.back().contents(), 0xA7, bytes);
  }
  const model::PrefillArena arena(backend, split, plans, plan, usual.buffer(), pieces);
  constexpr std::array kConstants{model::PrefillTensor::TargetInverseFrequencies,
                                  model::PrefillTensor::DraftInverseFrequencies, model::PrefillTensor::LinearCounters};
  const auto read = [&](const model::PrefillArena &from) {
    std::vector<uint8_t> bytes;
    for (const model::PrefillTensor tensor : kConstants)
      if (const metal::MetalBuffer buffer = from.get(tensor)) {
        const auto *at = static_cast<const uint8_t *>(buffer.contents());
        bytes.insert(bytes.end(), at, at + buffer.sizeBytes());
      }
    return bytes;
  };
  const auto fill = [&](const model::PrefillArena &into, uint32_t chunks, bool transient) {
    for (uint32_t chunk = 0; chunk < chunks; ++chunk) {
      for (uint32_t index = 0; index < model::prefillTensorCount; ++index) {
        const auto tensor = static_cast<model::PrefillTensor>(index);
        if (std::ranges::count(kConstants, tensor) || (model::prefillContextTensor(tensor) && !transient)) continue;
        if (const metal::MetalBuffer buffer = into.get(tensor, chunk)) std::memset(buffer.contents(), 0x5A, buffer.sizeBytes());
      }
      for (uint32_t index = 0; index < model::targetTensorCount; ++index) {
        const auto tensor = static_cast<model::TargetTensor>(index);
        if (model::targetTensorPhase(tensor) != model::TargetPhase::Carried && !transient) continue;
        if (const metal::MetalBuffer buffer = into.target().get(tensor, chunk))
          std::memset(buffer.contents(), 0x5A, buffer.sizeBytes());
      }
    }
  };
  const std::vector<uint8_t> kept = read(usual);
  arena.writeConstants(split);
  const std::vector<uint8_t> written = read(arena);
  require(!kept.empty() && read(usual) == kept, "the split's constants lie over the usual arena's");
  fill(arena, split.prefillChunks, true);
  require(read(usual) == kept, "a command of the split's writes over the usual arena's constants");
  require(read(arena) == written, "a command of the split's writes over its own constants");
  fill(usual, geometry.prefillChunks, true);
  require(read(arena) == written, "a usual command writes over the split's constants");

  const auto at = [](const metal::MetalBuffer &buffer) { return static_cast<const uint8_t *>(buffer.contents()); };
  const auto meet = [&](const metal::MetalBuffer &a, const metal::MetalBuffer &b) {
    return at(a) < at(b) + b.sizeBytes() && at(b) < at(a) + a.sizeBytes();
  };
  // Every copy of a carried tensor and every tensor of the prompt's own, as one range each.
  const model::TargetRows shape = model::prefillTargetRows(split, plans);
  std::vector<std::pair<std::string, metal::MetalBuffer>> apart;
  for (uint32_t index = 0; index < model::targetTensorCount; ++index) {
    const auto tensor = static_cast<model::TargetTensor>(index);
    if (model::targetTensorPhase(tensor) != model::TargetPhase::Carried || !arena.target().get(tensor, 0)) continue;
    const uint32_t slots = model::targetTensorSlots(tensor, shape);
    for (uint32_t chunk = 0; chunk < split.prefillChunks; ++chunk) {
      const metal::MetalBuffer view = arena.target().get(tensor, chunk);
      if (chunk < slots) apart.emplace_back("target tensor " + std::to_string(index) + " copy " + std::to_string(chunk), view);
      else require(at(view) == at(arena.target().get(tensor, chunk % slots)), "a chunk takes another copy than its turn's");
    }
  }
  for (uint32_t index = 0; index < model::prefillTensorCount; ++index) {
    const auto tensor = static_cast<model::PrefillTensor>(index);
    if (model::prefillContextTensor(tensor)) continue;
    if (const metal::MetalBuffer view = arena.get(tensor, 0)) apart.emplace_back("prefill tensor " + std::to_string(index), view);
  }
  for (uint32_t index = 0; index < model::targetTensorCount; ++index)
    if (model::targetTensorPhase(static_cast<model::TargetTensor>(index)) != model::TargetPhase::Carried)
      if (const metal::MetalBuffer view = arena.target().get(static_cast<model::TargetTensor>(index), 0))
        for (const auto &[name, other] : apart)
          require(!meet(view, other), name + " lies in the transient tensors' memory");
  require(apart.size() > 12, "the shared arena's tensors were not compared");
  for (size_t i = 0; i < apart.size(); ++i)
    for (size_t j = 0; j < i; ++j)
      require(!meet(apart[i].second, apart[j].second), apart[i].first + " and " + apart[j].first + " share memory");

  const metal::MetalBuffer captured = arena.get(model::PrefillTensor::Captured, 0);
  const uint64_t row = uint64_t{byLayers ? split.draft.hiddenSize : split.target.capturedHiddenSize()} * 2;
  require(split.draft.promptCaptureSize() * uint64_t{2} == row && !arena.get(model::PrefillTensor::CapturedLayer) == !byLayers,
          "a prompt keeps other rows of the target's layers for the draft than its context takes");
  // A command captures a window's rows and a page's more, and the draft's projection of the last ones reads whole tiles
  // from wherever they begin: as many rows as its own plan says (a prompt of 20,000 tokens captured 904 from row 1,176,
  // whose tiles end 8 rows past an allowance of 16).
  constexpr uint32_t most = 2048 + 32;
  const ops::ProjectionShape context{split.draft.hiddenSize, split.draft.promptCaptureSize()};
  uint32_t past = 0;
  if (byLayers) {
    // However a command's captured rows fall to its chunks: each writes whole tiles, up to where the next one's begin
    // and inside the tensor, and its layer's rows have room for the tiles its passes read.
    const metal::MetalBuffer layer = arena.get(model::PrefillTensor::CapturedLayer, 5);
    std::mt19937 rng(11);
    for (int turn = 0; turn < 20'000; ++turn) {
      uint32_t before = 0, left = most;
      for (uint32_t chunk = 0; chunk < split.prefillChunks && left; ++chunk) {
        const uint32_t captures = std::min({1u + uint32_t(rng() % (turn % 2 ? 40 : 1024)), left, 1024u}),
                       writes = plans.draftLinear().storageRows(captures, context);
        const metal::MetalBuffer rows = arena.captured(backend, chunk, before);
        require(rows && at(rows) == at(captured) + before * row && rows.sizeBytes() >= uint64_t{writes} * row,
                std::to_string(captures) + " rows of the draft's sum from " + std::to_string(before) + " leave its tensor");
        require(split.capturedStride(captures) >= writes, "a chunk's sum begins inside the tiles the one before writes");
        require(layer.sizeBytes() >= uint64_t{writes} * row, "a chunk's layer has no room for the tiles its passes read");
        past = std::max(past, writes - captures);
        before += split.capturedStride(captures), left -= captures;
      }
    }
  }
  for (uint32_t before = 0; !byLayers && before < most; ++before) {
    const metal::MetalBuffer rows = arena.captured(backend, 5, before);
    require(at(rows) == at(captured) + before * row, "a chunk's captured rows do not follow the ones before");
    const uint32_t own = std::min(1024u, most - before);
    for (const uint32_t captures : {own, own > 7 ? own - 7 : own, own / 2 + 1}) {
      const uint32_t reads = plans.draftLinear().storageRows(captures, context);
      past = std::max(past, reads - captures);
      require(rows.sizeBytes() >= uint64_t{reads} * row,
              std::to_string(captures) + " captured rows from " + std::to_string(before) + " end before their last tile does");
    }
  }
  require(past > 16, "no plan of the draft's reads past its rows by more than half a tile, so that this shows nothing");
  require(!arena.captured(backend, 5, split.commandCapturedRows() - 32), "rows are captured past what a command takes");
  require(at(usual.captured(backend, 1, 300)) == at(usual.get(model::PrefillTensor::Captured, 1)),
          "a chunk of the usual arena captures its rows in another's");

  rejects([&] { const model::PrefillArena refused(backend, split, plans); }, "lies as its plan says",
          "an arena whose chunks share rows was laid out whole");
  if (!pieces.empty()) {
    pieces.pop_back();
    rejects([&] { const model::PrefillArena refused(backend, split, plans, plan, usual.buffer(), pieces); },
            "not of its pieces' sizes", "an arena took a piece too few");
  }
}

// What the draft lends the arena of the split's own chunks (engine::splitArenaPieces) is what a runtime of the same
// lanes takes, of commands of four steps and of six: a start of one lane (--max-concurrent-requests 1) lent the default
// lanes' and was refused. Neither the state format nor sharded selection changes it. (The usual arena of so small a
// model does not hold the workspace of two steps' 2,048 rows, whatever the lanes.)
void testTheDraftLendsWhatTheStartsLanesTake(const char *metallibPath) {
  constexpr uint32_t usual = model::ExecutionLimits::defaultLanes;
  for (const uint32_t steps : {4u, 6u}) {
    std::vector<std::vector<uint64_t>> each;
    for (const uint32_t lanes : {1u, 2u, usual, usual + 1}) {
      const std::string name = std::to_string(lanes) + " lanes and " + std::to_string(steps) + " steps";
      const test::TemporaryDirectory root("splash-lent-lanes");
      RuntimeResourcesConfig config = test::museGlimmerConfig(metallibPath, root.path());
      std::get<model::MuseGlimmerLayout>(config.model.target).splitPrefillSteps = steps;
      config.lanes = lanes;
      config.aneFfn.enabled = false;
      const std::unique_ptr<RuntimeResources> resources = RuntimeResources::create(config, 4096);
      model::RuntimeContext context = resources->modelContext();
      require(context.lanes == lanes, "a start of " + name + " runs others");
      const std::vector<uint64_t> pieces =
          engine::splitArenaPieces(context.model, context.operators, config.kvFormat, lanes);
      require(!pieces.empty(), "a split of " + name + " takes nothing of the draft's memory");
      for (const uint64_t bytes : pieces)
        context.splitArena.push_back(context.backend.allocateBuffer(bytes, metal::BufferStorage::Shared, "lent-piece"));
      try {
        const std::unique_ptr<model::RuntimeModel> runtime = model::createRuntime(context);
        require(runtime->commandLimits().lanes == lanes, "a runtime of " + name + " runs others");
      } catch (const std::invalid_argument &error) {
        throw std::runtime_error("a runtime of " + name + " does not take what it is lent: " + error.what());
      }
      for (const ops::GdnStateFormat state : {ops::GdnStateFormat::Float32, config.stateFormat})
        for (const bool sharded : {false, true}) {
          const model::RuntimeGeometry geometry = model::RuntimeGeometry::from(
              context.model, config.kvFormat, state, model::StreamedParts::loaded(context.model), lanes, sharded);
          const model::RuntimeGeometry split = geometry.splitGeometry().value();
          require(model::splitArenaPlan(geometry, split, context.operators).lentBytes() == pieces,
                  "a state format or sharded selection changes what a split of " + name + " takes");
        }
      each.push_back(pieces);
    }
    // The lanes size it for one of the tensors at least, or this test compares nothing.
    require(each.front() != each.back(), "the lanes size nothing of what a split takes");
  }
}

// Its norms, post norms and scaled logits run in chunks and steps alike, and the Neural Engine takes its FFNs.
void testASmallMuseGlimmerServes(const char *metallibPath) {
  const test::TemporaryDirectory root("splash-muse-glimmer");
  const RuntimeResourcesConfig config = test::museGlimmerConfig(metallibPath, root.path());
  {
    metal::MetalBackend backend(metallibPath);
    const model::LoadedModel loaded = model::loadModel(backend, config.modelRoot, config.model);
    require(!ops::AneFfn::unsupported(model::aneFfnLayers(loaded)),
            "the Neural Engine's split does not take FFNs that end in a post norm");
    const std::array<const model::LoadedModel *, 1> loads{&loaded};
    requireArenasPlannedFromTheFiles(backend, config, loads, 0);
  }
  requireTwoLanesServe(config, "a small Muse Glimmer");
}

// Four lanes' context is capped by --max-context alone, never by the relaunch's.
void testARelaunchKeepsTheLanesNote(const char *metallibPath) {
  const test::TemporaryDirectory root("splash-lanes-note");
  RuntimeResourcesConfig config = loadableConfig(metallibPath, root.path(), "lanes-note");
  config.lanes = 8;
  const auto start = [&] {
    std::unique_ptr<RuntimeResources> resources;
    static_cast<void>(test::capturedStderr([&] { resources = RuntimeResources::create(config, 0); }));
    return std::pair(resources->aneFfnOutcome().context, resources->memoryPlan().breakdown());
  };
  // A budget whose memory, not the window, bounds the context.
  config.maximumMemoryBytes = start().second.minimumRequiredBytes + 64 * kMiB;
  const auto [served, first] = start();
  require(first.defaultLanesContextTokens > served,
          "eight lanes that leave less context than four did not carry four's");
  config.relaunchContext = served;
  require(start().second.defaultLanesContextTokens == first.defaultLanesContextTokens,
          "a relaunch of eight lanes did not carry four lanes' context");
}

// A long history, more than eight rows a lane and a group's joined experts choose other kernels, which the warmups must
// create.
enum class LongRequest : uint8_t { Dense, Mixture, StreamedMixture };
void testALongRequestAfterTheWarmupsCreatesNothing(const char *metallibPath, LongRequest which) {
  const test::TemporaryDirectory root("splash-long-request-pipelines");
  RuntimeResourcesConfig config = which == LongRequest::Dense
                                      ? loadableConfig(metallibPath, root.path(), "long-request-pipelines-test")
                                      : moeConfig(metallibPath, root.path());
  const bool streams = which == LongRequest::StreamedMixture;
  if (streams) config.maximumMemoryBytes = startStreamed(config).minimumRequired - 1;
  std::unique_ptr<RuntimeResources> resources;
  static_cast<void>(test::capturedStderr([&] { resources = RuntimeResources::create(config, 0); }));
  const std::unique_ptr<model::Runtime> runtime = runtimeOf(*resources);
  const KvPool::RunwayHold runway(resources->kvPool());
  warmPrefill(*runtime);
  static_cast<void>(runtime->warmupDecodeBatch(1));
  metal::MetalBackend &backend = resources->backend();
  backend.beginServing();
  // The prompt's pages repeat the runway's: what its attention reads does
  // not matter here.
  constexpr uint32_t history = 4 * model::ExecutionLimits::prefillTokenBudget;
  const uint32_t rows = runtime->commandLimits().commandRows;
  require(rows == (streams ? history : model::ExecutionLimits::prefillTokenBudget),
          "the long request's commands hold " + std::to_string(rows) + " rows");
  const std::vector<uint32_t> prompt(history, 7);
  std::vector<uint32_t> pages((history + model::ExecutionLimits::targetVerifyRows + kv::kPageTokens - 1) /
                              kv::kPageTokens);
  for (uint32_t page = 0; page < pages.size(); ++page) pages[page] = page % model::ExecutionLimits::warmupKvPages;
  auto &executor = dynamic_cast<model::Runtime &>(*runtime);
  constexpr uint64_t id = 736;
  ThinkingBudget thinking{0, {}, 0};
  for (uint32_t token = 100; token <= 116; ++token) thinking.end.push_back(token);
  thinking.alsoEnds = thinking.end.back();
  const std::string log = test::capturedStderr([&] {
    executor.beginColdRequest({.id = id, .prompt = prompt, .maxNewTokens = 32, .thinkingBudget = &thinking}, 0);
    for (uint32_t position = 0; position < history; position += rows) {
      ModelBatchItem item{
          .requestId = id, .logicalPosition = position, .tokenCount = rows, .pageTable = pages, .pageTableRevision = 1};
      item.inputTokens = std::span(prompt).subspan(position, rows);
      const auto prefilled = executor.prefill({.kind = WorkKind::Prefill, .items = {{id, rows}}},
                                              std::span<const ModelBatchItem>(&item, 1));
      require(prefilled.size() == 1 && prefilled[0].failure.empty() && prefilled[0].outputTokens.empty(),
              "a command of the long request failed or ended it");
    }
    const ModelBatchItem item{
        .requestId = id, .logicalPosition = history, .pageTable = pages, .pageTableRevision = 1};
    const auto decoded = executor.decode({.kind = WorkKind::Decode, .items = {{id, 0}}},
                                         std::span<const ModelBatchItem>(&item, 1));
    require(decoded.size() == 1 && decoded[0].failure.empty(), "the long request's decode failed");
    const std::vector<uint32_t> &tokens = decoded[0].outputTokens;
    require(tokens.size() > model::ExecutionLimits::draftQueryRows &&
                std::ranges::mismatch(tokens, thinking.end).in1 == tokens.end(),
            "the long request's first cycle did not output more than eight tokens of its thinking's end");
    executor.end(id);
  });
  require(backend.pipelinesCreatedWhileServing() == 0,
          "a request of 8K tokens after the start's warmups created pipelines: " + log);
}

// The capture folds the verify's tape, which no prompt runs, so each decode warmup must create its pipeline.
void testAReplyCaptureAfterTheWarmupsCreatesNothing(const char *metallibPath) {
  const test::TemporaryDirectory root("splash-reply-capture-pipelines");
  RuntimeResourcesConfig config = loadableConfig(metallibPath, root.path(), "reply-capture-pipelines-test");
  std::unique_ptr<RuntimeResources> resources;
  static_cast<void>(test::capturedStderr([&] { resources = RuntimeResources::create(config, 0); }));
  const std::unique_ptr<model::Runtime> runtime = runtimeOf(*resources);
  require(runtime->capturesInDecode(), "the reply capture's model captures no state in decode");
  const KvPool::RunwayHold runway(resources->kvPool());
  warmPrefill(*runtime);
  static_cast<void>(runtime->warmupDecodeBatch(1));
  metal::MetalBackend &backend = resources->backend();
  backend.beginServing();
  // A prompt a row short of a page, whose first cycle's first retained row
  // reaches the page, on the runway's pages.
  constexpr uint32_t tokens = kv::kPageTokens - 1;
  const std::vector<uint32_t> prompt(tokens, 7);
  const std::vector<uint32_t> pages{0, 1};
  auto &executor = dynamic_cast<model::Runtime &>(*runtime);
  constexpr uint64_t id = 737;
  bool captured = false;
  const std::string log = test::capturedStderr([&] {
    executor.beginColdRequest({.id = id, .prompt = prompt, .maxNewTokens = 16}, 0);
    ModelBatchItem chunk{.requestId = id, .tokenCount = tokens, .pageTable = pages, .pageTableRevision = 1};
    chunk.inputTokens = prompt;
    const auto prefilled = executor.prefill({.kind = WorkKind::Prefill, .items = {{id, tokens}}},
                                            std::span<const ModelBatchItem>(&chunk, 1));
    require(prefilled.size() == 1 && prefilled[0].failure.empty() && prefilled[0].outputTokens.empty(),
            "the reply's prompt failed or ended it");
    ModelBatchItem item{.requestId = id, .logicalPosition = tokens, .pageTable = pages, .pageTableRevision = 1};
    metal::AllocationFailure refusal;
    item.stateCaptures.push_back({kv::kPageTokens, executor.reserveState(id, kv::kPageTokens, refusal)});
    require(item.stateCaptures.back().reservation != nullptr, "the buffers of the reply's state were refused");
    auto decoded = executor.decode({.kind = WorkKind::Decode, .items = {{id, 0}}},
                                   std::span<const ModelBatchItem>(&item, 1));
    require(decoded.size() == 1 && decoded[0].failure.empty() && !decoded[0].outputTokens.empty(),
            "the reply's cycle failed");
    captured = decoded[0].capturedStates.size() == 1;
    decoded.clear();
    item = {};
    executor.end(id);
  });
  require(captured, "the reply's cycle captured no state at its page: " + log);
  require(backend.pipelinesCreatedWhileServing() == 0,
          "a cycle that captured a reply's state after the start's warmups created pipelines: " + log);
}

// The page may lie further ahead than the cycle's rows; a later cycle whose retained rows reach it seals the state.
void testADecodeCapturePastItsCycleWaits(const char *metallibPath) {
  const test::TemporaryDirectory root("splash-decode-capture");
  RuntimeResourcesConfig config = loadableConfig(metallibPath, root.path(), "decode-capture-test");
  std::unique_ptr<RuntimeResources> resources;
  static_cast<void>(test::capturedStderr([&] { resources = RuntimeResources::create(config, 0); }));
  const std::unique_ptr<model::Runtime> runtime = runtimeOf(*resources);
  const KvPool::RunwayHold runway(resources->kvPool());
  auto &executor = dynamic_cast<model::Runtime &>(*runtime);
  require(executor.capturesInDecode(), "the planned model captures no state in decode");
  // The prompt ends 12 rows before the page; its pages repeat the runway's.
  constexpr uint32_t page = kv::kPageTokens, promptTokens = page - 12;
  static_assert(page - promptTokens > model::ExecutionLimits::draftQueryRows &&
                    page - promptTokens <= model::ExecutionLimits::targetVerifyRows,
                "the page lies past a cycle's lane rows and within a verify block's");
  const std::vector<uint32_t> prompt(promptTokens, 7);
  std::vector<uint32_t> pages(3);
  for (uint32_t index = 0; index < pages.size(); ++index) pages[index] = index % model::ExecutionLimits::warmupKvPages;
  constexpr uint64_t id = 738;
  const test::ClaimScope claim(resources->memoryGovernor(), ClaimClass::Optional);
  executor.beginColdRequest({.id = id, .prompt = prompt, .maxNewTokens = 64}, 0);
  ModelBatchItem chunk{.requestId = id, .tokenCount = promptTokens, .pageTable = pages, .pageTableRevision = 1};
  chunk.inputTokens = prompt;
  const auto prefilled = executor.prefill({.kind = WorkKind::Prefill, .items = {{id, promptTokens}}},
                                          std::span<const ModelBatchItem>(&chunk, 1));
  require(prefilled.size() == 1 && prefilled[0].failure.empty() && prefilled[0].outputTokens.empty(),
          "the prompt failed or ended the request");
  uint64_t position = promptTokens;
  for (uint32_t cycle = 0; position < page; ++cycle) {
    require(cycle < page - promptTokens, "the lane's cycles never reached its page");
    ModelBatchItem item{.requestId = id, .logicalPosition = position, .pageTable = pages, .pageTableRevision = 1};
    metal::AllocationFailure refusal = metal::AllocationFailure::None;
    item.stateCaptures.push_back({page, executor.reserveState(id, page, refusal)});
    require(item.stateCaptures.back().reservation != nullptr, "the state to capture was refused");
    const auto decoded =
        executor.decode({.kind = WorkKind::Decode, .items = {{id, 0}}}, std::span<const ModelBatchItem>(&item, 1));
    require(decoded.size() == 1 && decoded[0].failure.empty(), "a cycle given a page to capture failed");
    position += decoded[0].outputTokens.size() - decoded[0].outputTokensWithoutKv;
    require(decoded[0].capturedStates.size() == (position >= page ? 1U : 0U),
            position >= page ? "the cycle that reached its page sealed no state"
                             : "a cycle that fell short of its page sealed a state");
  }
  executor.end(id);
}

// Zero weights make every logit equal, so under a presence penalty each token is the least one the output lacks: it
// counts up from 0, also past a suspension, after which the request goes on in another lane.
void testASuspendedRequestKeepsItsPenalties(const char *metallibPath) {
  const test::TemporaryDirectory root("splash-suspended-request");
  const RuntimeResourcesConfig config = loadableConfig(metallibPath, root.path(), "suspended-request-test");
  std::unique_ptr<RuntimeResources> resources;
  static_cast<void>(test::capturedStderr([&] { resources = RuntimeResources::create(config, 0); }));
  const std::unique_ptr<model::Runtime> runtime = runtimeOf(*resources);
  const KvPool::RunwayHold runway(resources->kvPool());
  const test::ClaimScope claim(resources->memoryGovernor(), ClaimClass::InService);
  constexpr uint32_t kPrompt = 8, kOutput = 24;
  const std::vector<uint32_t> pages{0, 1};
  static_assert(kPrompt + kOutput + model::ExecutionLimits::targetVerifyRows <= 2 * kv::kPageTokens);
  // The prompt and the output so far, which every start reads whole.
  std::vector<uint32_t> tokens(kPrompt, 7);
  ModelRequest request{.id = 739, .maxNewTokens = kOutput, .sampling = {.presencePenalty = 1.0F}};
  const auto run = [&](WorkKind kind) {
    const uint32_t rows = kind == WorkKind::Prefill ? static_cast<uint32_t>(tokens.size()) : 0;
    ModelBatchItem item{.requestId = request.id, .logicalPosition = tokens.size() - rows, .tokenCount = rows,
                        .pageTable = pages, .pageTableRevision = 1};
    item.inputTokens = std::span(tokens).first(rows);
    const BatchPlan plan{.kind = kind, .items = {{request.id, rows}}};
    std::vector<ModelStepResult> results =
        rows ? runtime->prefill(plan, std::span(&item, 1)) : runtime->decode(plan, std::span(&item, 1));
    require(results.size() == 1 && results[0].failure.empty(), "a step of the penalized request failed");
    return std::move(results[0]);
  };
  request.prompt = tokens;
  runtime->beginColdRequest(request, 0);
  require(run(WorkKind::Prefill).firstToken == 0U, "the penalized request's first token is not the least");
  for (uint32_t lane = 0; tokens.size() < kPrompt + kOutput;) {
    const ModelStepResult cycle = run(WorkKind::Decode);
    tokens.insert(tokens.end(), cycle.outputTokens.begin(), cycle.outputTokens.end());
    require(resources->modelContext().stateStorage.metadata(lane).lengths.targetTokens ==
                tokens.size() - cycle.outputTokensWithoutKv,
            "a cycle did not commit the rows it told");
    if (lane || tokens.size() < kPrompt + kOutput / 2) continue;
    runtime->suspend(request.id);
    // Another request takes the lane it left.
    runtime->beginColdRequest({.id = 740, .prompt = std::span(tokens).first(1), .maxNewTokens = 1}, lane);
    request.prompt = tokens;
    const StateAdmission resumed = runtime->resume(request);
    require(resumed.granted() && *resumed.lane != lane, "the suspended request did not go on in another lane");
    lane = *resumed.lane;
    runtime->setDraftContextPlan(request.id, planDraftContext(0, static_cast<uint32_t>(tokens.size()), {}));
    require(!run(WorkKind::Prefill).firstToken, "a suspended request's replay selected its next token anew");
  }
  for (uint32_t token = 0; token < kOutput; ++token)
    require(tokens[kPrompt + token] == token,
            "a penalized request's token " + std::to_string(token) + " is " + std::to_string(tokens[kPrompt + token]));
}

// The SSD cache holds no write back unless a write budget is set; one that
// is set starts with a quarter of a day's.
void testWriteBudgetOnlyWhenSet(const char *metallibPath) {
  const test::TemporaryDirectory root("splash-write-budget");
  RuntimeResourcesConfig config = loadableConfig(metallibPath, root.path(), "write-budget-test");
  config.cacheDisk = {.bytes = kGiB};
  const auto tier = [&] {
    KvTierSnapshot snapshot;
    static_cast<void>(test::capturedStderr([&] {
      snapshot = RuntimeResources::create(config, 0)->cache().snapshot().kvTier;
    }));
    return snapshot;
  };
  const KvTierSnapshot unset = tier();
  require(unset.capacityBytes == kGiB && !unset.writeBudgetBytes &&
              unset.writesGated == DiskWritesGate::No,
          "the SSD cache had a write budget nobody set");
  config.cacheDiskWritesPerDay = 8 * kGiB;
  const KvTierSnapshot set = tier();
  require(set.writeBudgetBytes == 2 * kGiB && set.writesGated == DiskWritesGate::No,
          "a write budget that was set did not start with a quarter of a day's");
}

// Also one without --persistent-cache or without the SSD cache.
void testStaleCachesGoAtEveryStart(const char *metallibPath) {
  const test::TemporaryDirectory root("splash-stale-model"), caches("splash-stale");
  RuntimeResourcesConfig config = loadableConfig(metallibPath, root.path(), "stale-test");
  config.cacheRoot = caches.path() / "prefix-cache";
  const std::string stale(CacheDirectory::kNamespaceDigits, 'a'),
      fresh(CacheDirectory::kNamespaceDigits, 'b');
  for (const std::string &name : {stale, fresh}) {
    auto directory = CacheDirectory::open(config.cacheRoot, name, std::chrono::milliseconds(0));
    std::ofstream(directory->kvSlots()) << "cache";
  }
  const timeval old[2] = {{0, 0}, {1000000000, 0}};
  for (const char *file : {"lock", "kv.slots"})
    require(::utimes((config.cacheRoot / stale / file).c_str(), old) == 0,
            "a cache file could not be aged");
  static_cast<void>(test::capturedStderr([&] { static_cast<void>(RuntimeResources::create(config, 0)); }));
  require(!std::filesystem::exists(config.cacheRoot / stale) &&
              std::filesystem::exists(config.cacheRoot / fresh / "kv.slots"),
          "a start without a persistent cache kept a stale cache under its root, or removed another");
}

// Auto takes the namespace without an activations line.
void testActivationsKeepCachesApart(const char *metallibPath) {
  const test::TemporaryDirectory root("splash-activations-model"), caches("splash-activations");
  RuntimeResourcesConfig config = loadableConfig(metallibPath, root.path(), "activations-test");
  config.cacheDisk = {.bytes = kGiB};
  config.persistentCache = true;
  config.cacheRoot = caches.path() / "prefix-cache";
  config.diskVolume = reading(localVolume(500 * kGiB));
  const auto start = [&](ops::Int8Activations activations) {
    config.int8Activations = activations;
    std::unique_ptr<RuntimeResources> resources;
    static_cast<void>(test::capturedStderr([&] { resources = RuntimeResources::create(config, 0); }));
    RuntimeCacheIdentity automatic = resources->cacheIdentity();
    require(std::filesystem::path(resources->repliesFile()) ==
                config.cacheRoot / persistentCacheNamespace(automatic, config.model.stateLayout) / "splash-replies",
            "a start did not name the replies file of its own cache");
    require(resources->cache().snapshot().kvTier.capacityBytes == kGiB - CacheDirectory::kRepliesBytes,
            "a persistent cache's quota did not set its replies file aside");
    automatic.activations = ops::Int8Activations::On;
    std::set<std::string> names;
    for (const auto &entry : std::filesystem::directory_iterator(config.cacheRoot))
      names.insert(entry.path().filename().string());
    return std::pair{names, persistentCacheNamespace(automatic, config.model.stateLayout)};
  };
  const auto [first, automatic] = start(ops::Int8Activations::On);
  const auto [second, unused] = start(ops::Int8Activations::Off);
  const auto [third, again] = start(ops::Int8Activations::Off);
  require(first == std::set<std::string>{automatic} && second.size() == 2 && second.contains(automatic) &&
              third == second,
          "an auto start did not open 1.7.3's namespace, or a bf16 start shared it or did not keep its own");
}

// A cache root the engine makes for a persistent cache stays out of Time
// Machine backups; one that was there keeps its own setting.
void testMadeCacheRootStaysOutOfBackups(const char *metallibPath) {
  const test::TemporaryDirectory root("splash-backups-model"), caches("splash-backups");
  RuntimeResourcesConfig config = loadableConfig(metallibPath, root.path(), "backups-test");
  config.cacheDisk = {.bytes = kGiB};
  config.persistentCache = true;
  const auto excluded = [](const std::filesystem::path &path) {
    NSURL *url = [NSURL fileURLWithPath:@(path.c_str()) isDirectory:YES];
    NSNumber *value = nil;
    return [url getResourceValue:&value forKey:NSURLIsExcludedFromBackupKey error:nil] &&
           value.boolValue;
  };
  config.cacheRoot = caches.path() / "made" / "prefix-cache";
  static_cast<void>(test::capturedStderr([&] { static_cast<void>(RuntimeResources::create(config, 0)); }));
  require(std::filesystem::is_directory(config.cacheRoot) && excluded(config.cacheRoot) &&
              !excluded(caches.path() / "made"),
          "the cache root the engine made was not excluded from backups, or its parent was");
  config.cacheRoot = caches.path() / "there";
  std::filesystem::create_directory(config.cacheRoot);
  static_cast<void>(test::capturedStderr([&] { static_cast<void>(RuntimeResources::create(config, 0)); }));
  require(!excluded(config.cacheRoot), "a cache root that was there was excluded from backups");
}

// The start turns the tier off with one line and plans as without it.
void testAutomaticTierYieldsToTheContext(const char *metallibPath) {
  const test::TemporaryDirectory root("splash-automatic");
  RuntimeResourcesConfig config = loadableConfig(metallibPath, root.path(), "automatic-test");
  config.diskVolume = reading(localVolume(500 * kGiB));
  uint64_t minimumRequired = 0;
  // The status's off_reason of the last start.
  std::string offReason;
  const auto start = [&](uint32_t requestedContextTokens, uint32_t &contextTokens,
                         bool &tier) {
    return test::capturedStderr([&] {
      auto resources = RuntimeResources::create(config, requestedContextTokens);
      contextTokens = resources->memoryPlan().maximumContextTokens();
      minimumRequired = resources->memoryPlan().breakdown().minimumRequiredBytes;
      tier = resources->cache().snapshot().kvTier.capacityBytes != 0;
      offReason = resources->cache().snapshot().kvTier.offReason;
    });
  };
  uint32_t without = 0, with = 0, yielded = 0;
  bool tier = false;
  static_cast<void>(start(0, without, tier));
  // A budget whose KV the staging shortens: the plan's least, the staging
  // and a little KV.
  config.maximumMemoryBytes =
      minimumRequired + config.model.stateLayout.cachedBytes() + 64 * kMiB;
  static_cast<void>(start(0, without, tier));
  require(!tier && without, "a start without the SSD cache had one, or no context");
  config.cacheDisk = {.automatic = true};
  static_cast<void>(start(0, with, tier));
  require(tier && with < without && offReason.empty(),
          "the automatic tier did not start, or its staging cost the plan no context");
  const std::string off = start(without, yielded, tier);
  const std::string reason =
      "the start holds more of a " + std::to_string(without) + "-token context only without it";
  require(!tier && yielded == without && off.find("SSD cache off: " + reason) != std::string::npos &&
              offReason == reason,
          "the automatic tier kept staging the requested context needs, or its status did not say why");
}

// The staging is decided by memory alone, so a relaunch on a fuller disk serves the same context; the volume decides
// only whether the files open.
void testAutomaticContextIgnoresTheVolume(const char *metallibPath) {
  const test::TemporaryDirectory root("splash-volume"), caches("splash-volume-root");
  RuntimeResourcesConfig config = loadableConfig(metallibPath, root.path(), "volume-test");
  struct Started {
    uint32_t context = 0, planContext = 0;
    uint64_t staging = 0, minimumRequired = 0;
    bool tier = false, persistent = false;
    std::string log, offReason;
  };
  const auto start = [&] {
    Started started;
    started.log = test::capturedStderr([&] {
      auto resources = RuntimeResources::create(config, 0);
      started.context = resources->aneFfnOutcome().context;
      started.planContext = resources->memoryPlan().maximumContextTokens();
      started.staging = resources->memoryPlan().breakdown().stateStagingBytes;
      started.minimumRequired = resources->memoryPlan().breakdown().minimumRequiredBytes;
      const CacheSnapshot cache = resources->cache().snapshot();
      started.tier = cache.kvTier.capacityBytes != 0;
      started.persistent = cache.persistent;
      started.offReason = cache.kvTier.offReason;
    });
    return started;
  };
  const auto offOnce = [](const Started &started, std::string_view reason) {
    const size_t at = started.log.find("SSD cache off: ");
    return at != std::string::npos && started.log.find("SSD cache off", at + 1) == std::string::npos &&
           started.log.find(reason, at) != std::string::npos &&
           started.log.find("; the state staging the plan set aside stays unused.", at) !=
               std::string::npos;
  };
  // A budget whose KV the staging shortens: the plan's least, the staging
  // and a little KV.
  config.maximumMemoryBytes =
      start().minimumRequired + config.model.stateLayout.cachedBytes() + 64 * kMiB;
  const Started off = start();
  config.cacheDisk = {.automatic = true};
  config.diskVolume = reading(localVolume(500 * kGiB));
  const Started room = start();
  require(!off.tier && room.tier && room.staging == config.model.stateLayout.cachedBytes() &&
              room.context == room.planContext && room.context < off.context && room.offReason.empty(),
          "the automatic tier did not start beside its staging, or the staging cost no context");
  // A cached state in the running format (--cached-states exact) stages and
  // counts as a lane's cell and window, more than its codes.
  model::CompositeStateLayout running = config.model.stateLayout;
  running.target.format = config.stateFormat;
  running.target.cachedCodes = false;
  config.exactCachedStates = true;
  config.maximumMemoryBytes += running.cachedBytes();
  const Started exact = start();
  require(exact.tier && exact.staging == running.cachedBytes() &&
              running.cachedBytes() > config.model.stateLayout.cachedBytes(),
          "an exact cached state did not stage as the running state holds it");
  config.exactCachedStates = false;
  config.maximumMemoryBytes -= running.cachedBytes();
  const std::array<std::pair<std::optional<DiskVolume>, std::string>, 3> refusals{{
      {localVolume(6 * kGiB), "6.0 GiB available on /Volumes/Test is too little beyond the 10.0 GiB"},
      {std::nullopt, "its volume cannot be measured"},
      {DiskVolume{"/Volumes/Share", 500 * kGiB, 1000 * kGiB, false}, "/Volumes/Share is not a local volume"},
  }};
  for (const auto &[volume, reason] : refusals) {
    config.diskVolume = reading(volume);
    const Started refused = start();
    require(!refused.tier && refused.staging == room.staging && refused.context == room.context &&
                refused.planContext == room.planContext && offOnce(refused, reason) &&
                refused.offReason.find(reason) == 0,
            "a volume without room changed the automatic context, or did not leave the tier off "
            "once, saying why in its status (" + reason + ")");
  }
  // A persistent cache's root without room leaves the tier temporary files;
  // with no room for those either, it is off.
  config.persistentCache = true;
  config.cacheRoot = caches.path() / "prefix-cache";
  config.diskVolume = [&](const std::filesystem::path &directory) {
    return std::optional(localVolume(directory == config.cacheRoot ? 6 * kGiB : 500 * kGiB));
  };
  const Started temporary = start();
  require(temporary.tier && !temporary.persistent && temporary.context == room.context &&
              temporary.log.find("Persistent cache off: 6.0 GiB available on /Volumes/Test") !=
                  std::string::npos &&
              temporary.log.find("SSD cache off") == std::string::npos,
          "a persistent cache whose root had no room did not keep temporary files");
  config.diskVolume = reading(localVolume(6 * kGiB));
  const Started neither = start();
  require(!neither.tier && neither.context == room.context &&
              offOnce(neither, "for its root, 6.0 GiB available on /Volumes/Test"),
          "a persistent cache with no room anywhere did not leave the tier off once");
}

// The persistent root's, or the temporary directory's where that root has no room.
void testTheCacheMeasuresItsFilesFolder(const char *metallibPath) {
  const test::TemporaryDirectory root("splash-measured"), caches("splash-measured-root");
  RuntimeResourcesConfig config = loadableConfig(metallibPath, root.path(), "measured-test");
  config.cacheDisk = {.automatic = true};
  config.cacheRoot = caches.path() / "prefix-cache";
  std::filesystem::create_directory(config.cacheRoot);
  constexpr uint64_t kTemporary = 300 * kGiB, kOther = 200 * kGiB;
  uint64_t rootAvailable = 400 * kGiB;
  config.diskVolume = [&](const std::filesystem::path &directory) {
    std::error_code error;
    return std::optional(localVolume(
        std::filesystem::equivalent(directory, config.cacheRoot, error)                         ? rootAvailable
        : std::filesystem::equivalent(directory, std::filesystem::temp_directory_path(), error) ? kTemporary
                                                                                                : kOther));
  };
  // The volume the cache measured, and whether it is persistent.
  const auto measured = [&] {
    std::pair<uint64_t, bool> result;
    static_cast<void>(test::capturedStderr([&] {
      const CacheSnapshot cache = RuntimeResources::create(config, 0)->cache().snapshot();
      result = {cache.kvTier.volumeAvailableBytes, cache.persistent};
    }));
    return result;
  };
  config.persistentCache = true;
  require(measured() == std::pair{rootAvailable, true}, "a persistent SSD cache did not measure its root's volume");
  config.persistentCache = false;
  require(measured() == std::pair{kTemporary, false},
          "an SSD cache of temporary files did not measure their directory's volume");
  config.persistentCache = true;
  rootAvailable = 6 * kGiB;
  require(measured() == std::pair{kTemporary, false},
          "a persistent cache whose root had no room did not measure its temporary files' volume");
}

// A first start without room serves what memory holds; a relaunch keeps its context and opens the files anyway.
void testRelaunchKeepsTheSpilledContext(const char *metallibPath) {
  const test::TemporaryDirectory root("splash-relaunch");
  RuntimeResourcesConfig config = flashNextConfig(metallibPath, root.path());
  config.cacheDisk = {.automatic = true};
  config.diskVolume = reading(localVolume(500 * kGiB));
  // A budget whose memory holds less of the window than spilling does.
  config.maximumMemoryBytes = startStreamed(config).minimumRequired + 512 * kMiB;
  const StreamedStart first = startStreamed(config);
  require(first.volumeAvailable == 500 * kGiB,
          "an SSD cache whose files opened did not read the volume its start read to open them");
  require(startStreamed(config, first.context).context >= first.context,
          "a --max-context of the context a start spills for was not held");
  config.diskVolume = reading(localVolume(6 * kGiB));
  const StreamedStart refused = startStreamed(config);
  require(first.tier && !refused.tier && refused.context < first.context &&
              refused.log.find("SSD cache off: 6.0 GiB available on /Volumes/Test") != std::string::npos,
          "a block-sparse target did not spill past what its memory holds, or spilled to an SSD cache "
          "whose volume has no room for it");
  config.relaunchContext = first.context;
  const StreamedStart relaunch = startStreamed(config);
  require(relaunch.tier && relaunch.context >= first.context,
          "a relaunch served less than its first engine's context for want of SSD room");
  const StreamedStart explicitRelaunch = startStreamed(config, first.context);
  require(explicitRelaunch.tier && explicitRelaunch.context >= first.context,
          "a relaunch for --max-context served less than its first engine's context for want of SSD room");
}

// Beside the bounds of what the plan holds.
void testTheStartLineStatesTheAskedContext(const char *metallibPath) {
  const test::TemporaryDirectory root("splash-asked-context");
  RuntimeResourcesConfig config = flashNextConfig(metallibPath, root.path());
  config.cacheDisk = {.automatic = true};
  config.diskVolume = reading(localVolume(500 * kGiB));
  const StreamedStart automatic = startStreamed(config), asked = startStreamed(config, 131'072);
  require(automatic.context > 131'072 && asked.context == 131'072 &&
              asked.log.find("Long requests keep their KV on the SSD cache: 131072 tokens of context (bound: asked; "
                             "window ") != std::string::npos,
          "a start asked for 131072 of the " + std::to_string(automatic.context) +
              " tokens its plan holds did not serve and state them: " + asked.log);
}

// Nor does a setting that no memory holds turn the automatic SSD cache off.
void testAWrongHotCacheIsRefused(const char *metallibPath) {
  const test::TemporaryDirectory root("splash-wrong-hot-cache");
  RuntimeResourcesConfig config = flashNextConfig(metallibPath, root.path());
  config.cacheDisk = {.automatic = true};
  config.diskVolume = reading(localVolume(500 * kGiB));
  config.sparseKvMemory = 1;
  rejects([&] { static_cast<void>(startStreamed(config)); }, "is less than the hot block cache's floor",
          "a --sparse-kv-memory below its floor was not refused");
}

// A store with a slot for every expert ends a lone prompt's groups once it holds them all, but not under
// --verify-rows all, which promises the same chunks each time.
void requireOnlyAutoGroupsByWhatTheStoreHolds(RuntimeResourcesConfig config) {
  for (const model::VerifyRows rows : {model::VerifyRows::Auto, model::VerifyRows::All}) {
    config.verifyRows = rows;
    std::unique_ptr<RuntimeResources> resources;
    static_cast<void>(test::capturedStderr([&] { resources = RuntimeResources::create(config, 0); }));
    const std::unique_ptr<model::Runtime> runtime = runtimeOf(*resources);
    model::ExpertStore &store = *resources->modelContext().model.expertStore();
    require(!store.whole() && runtime->commandLimits().streamsWeights, "a store that lacks experts runs no groups");
    while (store.stats().growUnitBytes)
      require(static_cast<bool>(store.growTowardCap(test::admitAll)), "a store did not grow to its cap");
    while (runtime->readIdle()) {}
    require(store.whole(),
            "a store of " + std::to_string(store.stats().slots) + " slots did not come to hold every expert");
    require(runtime->commandLimits().streamsWeights == (rows == model::VerifyRows::All),
            "a store that holds every expert kept its groups under auto, or ended them under --verify-rows all");
  }
}

// Where the SSD cache's files cannot be made, the run serves through the same store.
void testAStoreBesideASpillIsLentItsFloors(const char *metallibPath) {
  const test::TemporaryDirectory root("splash-store-floor");
  RuntimeResourcesConfig config = flashNextConfig(metallibPath, root.path());
  config.cacheDisk = {.automatic = true};
  config.diskVolume = reading(localVolume(500 * kGiB));
  // Halving from the least memory a start needs, where the experts stream
  // through their smallest store, to 2 GiB above it, where they load whole.
  uint64_t streams = startStreamed(config).minimumRequired, whole = streams + 2 * kGiB;
  while (streams + 1 < whole) {
    config.maximumMemoryBytes = streams + (whole - streams) / 2;
    (startStreamed(config).experts ? streams : whole) = config.maximumMemoryBytes;
  }
  config.maximumMemoryBytes = streams;
  requireOnlyAutoGroupsByWhatTheStoreHolds(config);
  const model::StreamableWeights weights =
      model::streamableWeights(config.modelRoot, config.model, {.streamExperts = true});
  config.maximumMemoryBytes = streams - (weights.expertBytes - weights.expertMinimumBytes);
  const StreamedStart spilling = startStreamed(config);
  require(spilling.tier && spilling.experts && spilling.experts->lent && !spilling.heldBack &&
              spilling.experts->floorBytes == weights.expertMinimumBytes &&
              spilling.experts->floorBytes < spilling.experts->capBytes,
          "a store sized beside a spill was not lent the idle spill floors above what the plan charges it");
  // A start of `at` with the temporary directory a regular file while the
  // runtime starts, where no file of the SSD cache can be made.
  const auto startClosed = [&](const RuntimeResourcesConfig &at) {
    const char *const saved = std::getenv("TMPDIR");
    const std::string temporary = saved ? saved : "";
    const auto restore = [&] { saved ? ::setenv("TMPDIR", temporary.c_str(), 1) : ::unsetenv("TMPDIR"); };
    StreamedStart closed;
    closed.log = test::capturedStderr([&] {
      ::setenv("TMPDIR", (root.path() / "target" / "model.gguf").c_str(), 1);
      try {
        const auto resources = RuntimeResources::create(at, 0);
        closed.experts = resources->streamedExpertStats();
        closed.tier = resources->cache().snapshot().kvTier.capacityBytes != 0;
      } catch (...) {
        restore();
        throw;
      }
      restore();
    });
    closed.loads = occurrences(closed.log, "Weights loaded");
    return closed;
  };
  const StreamedStart closed = startClosed(config);
  require(!closed.tier && closed.experts && closed.experts->capBytes == spilling.experts->capBytes &&
              closed.experts->floorBytes == spilling.experts->floorBytes && closed.loads == 1,
          "a run that could not make the spill its store was sized beside served through another store");
}

// The automatic SSD cache gives its staging up for it again, unless the budget holds less by now.
void testAnExplicitRelaunchServesItsFirstContext(const char *metallibPath) {
  const test::TemporaryDirectory root("splash-explicit-relaunch");
  RuntimeBootstrapConfig config;
  config.resources = loadableConfig(metallibPath, root.path(), "explicit-relaunch-test");
  config.resources.diskVolume = reading(localVolume(500 * kGiB));
  // The context the plan of a start asked for `requestedContextTokens`
  // holds, and the least memory it needs.
  const auto plan = [&](uint32_t requestedContextTokens) {
    std::pair<uint32_t, uint64_t> planned;
    static_cast<void>(test::capturedStderr([&] {
      const auto resources = RuntimeResources::create(config.resources, requestedContextTokens);
      planned = {resources->memoryPlan().maximumContextTokens(),
                 resources->memoryPlan().breakdown().minimumRequiredBytes};
    }));
    return planned;
  };
  // The plan's least, the staging and a little KV.
  config.resources.maximumMemoryBytes =
      plan(0).second + config.resources.model.stateLayout.cachedBytes() + 64 * kMiB;
  const uint32_t first = plan(0).first;
  config.resources.cacheDisk = {.automatic = true};
  config.resources.relaunchContext = first;
  require(plan(0).first < first && plan(first).first == first,
          "the automatic SSD cache's staging cost a relaunch planned as an automatic start no context, or "
          "one planned for --max-context did not hold it");
  // What the relaunch announces (Ready's maxContextTokens, which the status
  // reports), and its log.
  config.nativeLoop.engine.maxContext = first;
  const auto relaunch = [&] {
    std::unique_ptr<ServingRuntime> bootstrap;
    const std::string log = test::capturedStderr([&] {
      bootstrap = ServingRuntime::start(config, [](std::span<const uint8_t>) {}, [] { return 0.0; });
      bootstrap->announceReady();
    });
    return std::pair{bootstrap->nativeLoop().statusSnapshot().maximumContextTokens, log};
  };
  require(relaunch().first == first, "a relaunch on its first engine's budget served less than its --max-context");
  config.resources.maximumMemoryBytes -= 32 * kMiB;
  const uint32_t held = plan(first).first;
  const auto [served, log] = relaunch();
  require(held < first && served == held &&
              log.find("The memory plan holds " + std::to_string(held) + " tokens of context, less than the " +
                       std::to_string(first) + " the server's first engine served.") != std::string::npos,
          "a relaunch whose plan holds less than its --max-context did not serve what the plan holds");
  config.resources.relaunchContext = 0;
  const uint32_t most = plan(first).first;
  try {
    static_cast<void>(relaunch());
    throw std::runtime_error("a first start served less than its --max-context");
  } catch (const RuntimeBootstrapError &error) {
    const RuntimeBootstrapReport &report = error.report();
    require(most < first && report.kind == protocol::StartFailureKind::ContextBudget && report.shortfall &&
                report.shortfall->planContextTokens == most,
            "a --max-context past the plan was not refused with the context the plan holds: " + report.message);
  }
}

void testTableShareHoldsAPromptsIds(const char *metallibPath) {
  const test::TemporaryDirectory root("splash-table-share");
  const RuntimeResourcesConfig config = flashNextConfig(metallibPath, root.path());
  const model::StreamableWeights weights =
      model::streamableWeights(config.modelRoot, config.model, {.streamExperts = true, .streamTable = true});
  const auto &layout = std::get<model::Qwen4ExpLayout>(config.model.target);
  const model::SparseRowStoreOptions rows = model::streamedTableRows(layout);
  require(weights.tableRowBytes &&
              weights.tableShareBytes ==
                  model::SparseRowStore::workingBytes(weights.tableRowBytes, rows.prefetchRows, rows.stageRows) +
                      model::SparseRowStore::cacheBytesFor(uint64_t{128 * 1024} * layout.pleHeads(),
                                                           weights.tableRowBytes) &&
              weights.tableShareBytes > weights.tableMinimumBytes,
          "--ple-memory auto's share is not the rows of every id a 128K-token prompt stages");
}

// Under a limit that leaves half of the table, a host with no spare room gives the roomy host's plan.
void testTheTableIgnoresTheHostsSpareMemory(const char *metallibPath) {
  const test::TemporaryDirectory root("splash-table-host");
  RuntimeResourcesConfig config = flashNextConfig(metallibPath, root.path(), 491'520);
  config.expertMemory = {StreamedSetting::Mode::Off, 0};
  const model::StreamableWeights weights =
      model::streamableWeights(config.modelRoot, config.model, {.streamTable = true});
  const StreamedStart whole = startStreamed(config);
  require(weights.tableMinimumBytes < weights.tableBytes && !whole.table,
          "the fixture's table does not stream above its smallest, or loads whole on a roomy limit");
  config.maximumMemoryBytes = whole.minimumRequired + residentAllowanceBytes(config) -
                              (weights.tableBytes - weights.tableMinimumBytes) / 2;
  const StreamedStart roomy = startStreamed(config);
  require(roomy.table > weights.tableMinimumBytes,
          "a limit that leaves the table half of it above its smallest kept its row cache at its smallest");
  RuntimeResourcesConfig bounded = config;
  const uint64_t spareReserve =
      EngineMemoryPolicy::hostSpareReserveBytes(metal::probeDeviceCapabilities().physicalMemoryBytes);
  bounded.hostMemory = [spareReserve] {
    return std::optional<HostMemory>(HostMemory{64 * kGiB, spareReserve + kHostMarginBytes});
  };
  const StreamedStart held = startStreamed(bounded);
  require(held.table == roomy.table && !held.heldBack &&
              held.context == roomy.context && held.dynamicBudget == roomy.dynamicBudget,
          "a host with no spare room started the table below the row cache the limit gives it");
}

// Also cap, context and budget: the chunks above the floor count in the plan.
void testTwoLaunchesGetOneFloor(const RuntimeResourcesConfig &config) {
  const StreamedStart roomy = startStreamed(config);
  RuntimeResourcesConfig bounded = config;
  const uint64_t spareReserve =
      EngineMemoryPolicy::hostSpareReserveBytes(metal::probeDeviceCapabilities().physicalMemoryBytes);
  bounded.hostMemory = [spareReserve] {
    return std::optional<HostMemory>(HostMemory{64 * kGiB, spareReserve + kHostMarginBytes});
  };
  const StreamedStart held = startStreamed(bounded);
  require(roomy.experts && held.experts && held.experts->floorBytes == roomy.experts->floorBytes &&
              held.experts->capBytes == roomy.experts->capBytes && held.experts->chunks == roomy.experts->chunks &&
              held.experts->liveBytes == held.experts->floorBytes && held.heldBack == roomy.heldBack &&
              held.context == roomy.context && held.dynamicBudget == roomy.dynamicBudget,
          "two launches on hosts that spare different memory got floors of " +
              std::to_string(roomy.experts ? roomy.experts->floorBytes : 0) + " and " +
              std::to_string(held.experts ? held.experts->floorBytes : 0) + " bytes, or did not start at them");
  require(held.log.find("it starts at its floor and grows toward its cap as memory allows") != std::string::npos,
          "the start did not say the store starts at its floor");
}

// As the server makes one; `maxContext` 0 for the automatic context.
std::unique_ptr<ServingRuntime> bootstrapOf(const RuntimeResourcesConfig &resources, std::string &log,
                                            uint32_t maxContext = 0) {
  RuntimeBootstrapConfig config;
  config.resources = resources;
  config.nativeLoop.engine.maxContext = maxContext;
  std::unique_ptr<ServingRuntime> bootstrap;
  log = test::capturedStderr([&] {
    bootstrap = ServingRuntime::start(config, [](std::span<const uint8_t>) {}, [] { return 0.0; });
    bootstrap->announceReady();
  });
  return bootstrap;
}

// The ledger's account named `name` in `memory`, or nullptr.
const MemoryAccountSnapshot *accountOf(const MemoryGovernorSnapshot &memory, std::string_view name) {
  const auto found = std::ranges::find(memory.accounts, name, &MemoryAccountSnapshot::name);
  return found == memory.accounts.end() ? nullptr : &*found;
}

// A byte the plan leaves out is a byte one request's KV lacks.
void testThePlanCountsEveryBuffer(const char *metallibPath) {
  const test::TemporaryDirectory root("splash-plan-buffers");
  std::string log;
  const std::unique_ptr<ServingRuntime> bootstrap =
      bootstrapOf(loadableConfig(metallibPath, root.path(), "plan-buffers"), log);
  RuntimeResources &resources = bootstrap->resources();
  const MemoryAuditResult audit = auditActualMemory(
      resources.memoryPlan(), resources.actualMemoryReport(bootstrap->modelRuntime().actualRuntimeMemory()));
  require(audit.valid && !audit.backendUnclassifiedBytes,
          "the backend holds " + std::to_string(audit.backendUnclassifiedBytes) +
              " bytes of buffers the memory plan does not count");
}

// Distinct prompts decode the same tokens and states in their lanes in order and reversed, with the pipelines that the
// warmups created.
void testTheMostLanesServeAlike(const char *metallibPath) {
  // Past every base page the check takes at 64 lanes: from page 40, eight a
  // request.
  constexpr uint32_t kWindowStride = 1024;
  // Muse Glimmer twice: at its family's default, bf16 activations, and as --activations auto starts it.
  constexpr const char *kMuseGlimmerAuto = "Muse Glimmer on auto's activations";
  for (const std::string what : {"dense", "MoE", "Muse Glimmer", kMuseGlimmerAuto}) {
    const test::TemporaryDirectory root(std::string("splash-most-lanes-") +
                                        (what == "dense" ? "dense" : what == "MoE" ? "moe" : "muse-glimmer"));
    RuntimeResourcesConfig config =
        what == "MoE"     ? moeConfig(metallibPath, root.path(), test::SyntheticFill::Hashed)
        : what == "dense" ? loadableConfig(metallibPath, root.path(), "most-lanes-test", {}, test::SyntheticFill::Hashed)
                          : test::museGlimmerConfig(metallibPath, root.path(), test::SyntheticFill::Hashed);
    if (what == kMuseGlimmerAuto) config.int8Activations = ops::Int8Activations::On;
    config.lanes = model::ExecutionLimits::maximumBatchWidth;
    config.verifyRows = model::VerifyRows::All;
    std::string log;
    const std::unique_ptr<ServingRuntime> bootstrap = bootstrapOf(config, log);
    auto &executor = dynamic_cast<model::Runtime &>(bootstrap->modelRuntime());
    model::QwenStateStorage &states = bootstrap->resources().modelContext().stateStorage;
    // The lanes' requests and pages, in service outside the engine.
    const test::ClaimScope claim(bootstrap->resources().memoryGovernor(), ClaimClass::InService);
    KvPool &pool = bootstrap->resources().kvPool();
    const uint32_t unitPages = config.model.targetKvLayout.windowUnitPages();
    const KvPool::RunwayHold runway(pool, unitPages ? (1 + unitPages) * kWindowStride : pool.runwayPages());
    std::vector<uint32_t> seed(1000);
    std::iota(seed.begin(), seed.end(), 11u);
    // Each request's window tables, which its items view.
    std::map<uint64_t, std::vector<std::vector<uint32_t>>> windows;
    test::requireBatchedLanesMatchReordered(executor, states, seed, [&](ModelBatchItem each) {
      each.pageTableRevision = 1;
      std::vector<std::vector<uint32_t>> &tables = windows[each.requestId];
      tables.assign(unitPages, {});
      for (uint32_t table = 0; table < unitPages; ++table)
        for (const uint32_t page : each.pageTable) tables[table].push_back(page + (table + 1) * kWindowStride);
      each.windowTables = tables;
      return each;
    });
    require(bootstrap->resources().backend().pipelinesCreatedWhileServing() == 0,
            what + ": a cycle of the start's lanes created pipelines while serving: " + log);
    const uint64_t laneBytes = uint64_t{config.lanes} * states.layout().laneBytes();
    const uint32_t cells = states.layout().target.layers ? 2 * config.lanes : 0;
    require(states.actualAllocatedBytes() == laneBytes && states.idleCells() == cells,
            what + ": the pool holds " + std::to_string(states.actualAllocatedBytes()) + " bytes and " +
                std::to_string(states.idleCells()) + " cells after every lane ran, not each lane's " +
                std::to_string(laneBytes) + " and " + std::to_string(cells) + " cells");
    uint64_t released = 0;
    while (const uint64_t bytes = states.releaseOneIdle(false)) released += bytes;
    require(released == laneBytes && !states.actualAllocatedBytes(),
            what + ": the pool gave back " + std::to_string(released) + " bytes of its lanes' " +
                std::to_string(laneBytes));
  }
}

// The arena holds that scratch, 131,104 B a row, only past 128K tokens; a budget that cannot hold it serves 128K.
void testShardedSelectionOnlyWhereTheContextReachesIt(const char *metallibPath) {
  const test::TemporaryDirectory root("splash-sharded-selection");
  RuntimeResourcesConfig config = flashNextConfig(metallibPath, root.path());
  // Streamed at every budget, as experts in memory join, whose scratch takes K/V too.
  config.expertMemory = {StreamedSetting::Mode::Size,
                         model::streamableWeights(config.modelRoot, config.model, {.streamExperts = true})
                             .expertMinimumBytes};
  struct Started final {
    uint64_t planned = 0, allocated = 0, taken = 0;
    uint32_t context = 0;
    bool sharded = false;
    ContextBounds bounds;
  };
  // A start asked for `maxContext` (zero: automatic), with its runtime
  // where `runtime`.
  const auto start = [&](uint32_t maxContext, bool runtime = true) {
    std::unique_ptr<RuntimeResources> resources;
    static_cast<void>(test::capturedStderr([&] { resources = RuntimeResources::create(config, maxContext); }));
    const EngineMemoryPlan &plan = resources->memoryPlan();
    const model::ModelMemoryPlan &arenas = plan.model().footprint.runtime;
    Started started{plan.breakdown().sharedDecodeBytes, 0, arenas.shardedSelectionBytes, plan.maximumContextTokens(),
                    arenas.shardedSelection, plan.breakdown().contextBounds};
    if (!runtime)
      return started;
    std::unique_ptr<model::RuntimeModel> model;
    require(static_cast<bool>(resources->memoryGovernor().allocationAdmission()(
                plan.breakdown().sharedPrefillBytes + plan.breakdown().sharedDecodeBytes,
                [&] { model = model::createRuntime(resources->modelContext()); })),
            "the runtime's arenas were refused");
    started.allocated = model->actualRuntimeMemory().sharedDecodeActualAllocatedBytes;
    return started;
  };
  const Started below = start(131'072), past = start(163'840), automatic = start(0);
  require(!below.sharded && past.sharded && past.planned - below.planned == 8'404'992 &&
              past.allocated - below.allocated == 8'404'992,
          "Flash-Next's decode arena did not hold sharded selection's scratch past --max-context 128K alone (" +
              std::to_string(past.planned - below.planned) + " bytes planned, " +
              std::to_string(past.allocated - below.allocated) + " allocated)");
  require(automatic.context > 131'072 && automatic.sharded,
          "an automatic context past 128K tokens did not hold sharded selection's scratch");
  require(past.taken == 8'404'992 && automatic.taken == 8'404'992,
          "the plan of --max-context 160K or of an automatic context did not count sharded selection's scratch");
  // The least budget a start needs, and a budget whose KV holds about 50K
  // tokens beside the floors (4,416 B a token), its parts streaming.
  const uint64_t least = startStreamed(config).minimumRequired;
  config.maximumMemoryBytes = least + 256 * kMiB;
  const Started tight = start(0, false);
  require(tight.context <= 131'072 && !tight.sharded,
          "an automatic context of " + std::to_string(tight.context) + " tokens held sharded selection's scratch");
  config.relaunchContext = 163'840;
  const Started relaunched = start(163'840, false);
  config.relaunchContext = 0;
  const Started at128 = start(131'072, false);
  require(!relaunched.sharded && relaunched.context <= 131'072 && relaunched.planned == at128.planned,
          "a relaunch of --max-context 160K whose budget holds " + std::to_string(relaunched.context) +
              " tokens kept sharded selection's scratch: its decode arena " +
              std::to_string(relaunched.planned - at128.planned) + " bytes past a start of 128K's");
  // Halves to the least budget whose automatic context holds the scratch.
  uint64_t without = config.maximumMemoryBytes, with = least + 2 * kGiB;
  config.maximumMemoryBytes = with;
  require(start(0, false).sharded, "an automatic context 2 GiB above the least budget did not hold the scratch");
  while (without + kMiB < with) {
    config.maximumMemoryBytes = without + (with - without) / 2;
    (start(0, false).sharded ? with : without) = config.maximumMemoryBytes;
  }
  config.maximumMemoryBytes = with - kMiB;
  const Started capped = start(0, false);
  require(!capped.sharded && capped.context == 131'072,
          "an automatic context that reaches 128K tokens without sharded selection's scratch but not with it "
          "served " + std::to_string(capped.context) + " tokens" + (capped.sharded ? " with it" : ""));
  require(capped.bounds.bound() == "memory" && capped.bounds.window == automatic.bounds.window,
          "the context capped at 128K for the scratch memory lacks was bound by " +
              std::string(capped.bounds.bound()) + ", window " + std::to_string(capped.bounds.window) + " of " +
              std::to_string(automatic.bounds.window));
}

// Each row tensor by its own row size; rows past the step's and past a lane's own tensor are refused.
void testDecodeArenaHoldsAStepsPackedRows(const char *metallibPath) {
  const test::TemporaryDirectory root("splash-decode-rows");
  const RuntimeResourcesConfig config = loadableConfig(metallibPath, root.path(), "decode-rows");
  metal::MetalBackend backend(metallibPath);
  const model::LoadedModel loaded = model::loadModel(backend, config.modelRoot, config.model);
  const auto geometry = model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32);
  const ops::ExecutionPlans operators(backend.capabilities(), ops::Int8Activations::On);
  const model::DecodeArena arena(backend, geometry, operators);
  constexpr uint32_t kStepRows = 64;
  const auto at = [](const metal::MetalBuffer &buffer) { return static_cast<const std::byte *>(buffer.contents()); };
  // A lane's rows after lanes of 16 and 5.
  constexpr ops::LaneRows lane{21, 11};
  const uint64_t hiddenRow = uint64_t{geometry.target.hiddenSize} * sizeof(uint16_t);
  const std::pair<model::DecodeTensor, uint64_t> rowTensors[] = {
      {model::DecodeTensor::Logits, uint64_t{geometry.target.vocabularySize} * sizeof(float)},
      {model::DecodeTensor::InputTokens, sizeof(uint32_t)},
      {model::DecodeTensor::OutputTokens, sizeof(uint32_t)},
      {model::DecodeTensor::TreeRows, sizeof(ops::TreeRow)},
      {model::DecodeTensor::FinalHidden, hiddenRow},
      {model::DecodeTensor::CapturedTargetHidden, uint64_t{geometry.target.capturedHiddenSize()} * sizeof(uint16_t)}};
  for (const auto &[tensor, row] : rowTensors) {
    const metal::MetalBuffer step = arena.all(tensor);
    const metal::MetalBuffer rows = arena.rows(tensor, lane);
    require(step.sizeBytes() == kStepRows * row && arena.rows(tensor, {0, kStepRows}).sizeBytes() == step.sizeBytes() &&
                at(rows) == at(step) + lane.first * row && rows.sizeBytes() == lane.rows * row,
            "a lane's rows of a decode row tensor are not its packed rows");
  }
  const metal::MetalBuffer hidden = arena.target().get(model::TargetTensor::Hidden0);
  const metal::MetalBuffer hiddenRows = arena.rows(model::TargetTensor::Hidden0, lane);
  require(hidden.sizeBytes() == kStepRows * hiddenRow && at(hiddenRows) == at(hidden) + lane.first * hiddenRow &&
              hiddenRows.sizeBytes() == lane.rows * hiddenRow,
          "a lane's rows of a target row tensor are not its packed rows");
  rejects([&] { static_cast<void>(arena.rows(model::DecodeTensor::Logits, {kStepRows - 1, 2})); },
          "invalid decode step rows", "rows past a decode step's were viewed");
  rejects([&] { static_cast<void>(arena.rows(model::DecodeTensor::ConstraintMasks, {0, 1})); },
          "holds no step rows", "a lane's own decode tensor was viewed as a step's rows");
}

// The fixed account holds the rest, so that the sum is exact.
void testLedgerAccountsSumToTheBackend(const RuntimeResourcesConfig &config) {
  std::string log;
  const std::unique_ptr<ServingRuntime> bootstrap = bootstrapOf(config, log);
  RuntimeResources &resources = bootstrap->resources();
  const MemoryGovernorSnapshot memory = resources.memoryGovernor().snapshot();
  const MemoryAccountSnapshot *kv = accountOf(memory, "kv"), *states = accountOf(memory, "states"),
                              *experts = accountOf(memory, "experts");
  require(!memory.accounts.empty() && memory.accounts.front().name == "fixed" && kv && states && experts,
          "the ledger has no account of the KV pages, the lane states or the expert store");
  uint64_t booked = 0;
  for (const MemoryAccountSnapshot &account : memory.accounts) booked += account.currentBytes;
  require(booked == memory.chargedBytes && memory.accounts.front().currentBytes > 0,
          "the ledger's accounts did not sum to the charged bytes, " + std::to_string(booked) + " of " +
              std::to_string(memory.chargedBytes));
  const ActualMemoryReport actual = resources.actualMemoryReport(bootstrap->modelRuntime().actualRuntimeMemory());
  require(kv->currentBytes == resources.kvPool().allocatedBytes() && states->currentBytes == actual.stateAllocatedBytes &&
              experts->currentBytes == resources.streamedExpertStats()->liveBytes,
          "an account did not book what its owner holds");
}

// To the cap on a roomy host, not at all where the spare memory keeps less than the margin.
void testStartupGrowsByTheHostRule(const RuntimeResourcesConfig &config) {
  constexpr uint32_t kContext = 98'304;
  std::string log;
  model::ExpertStoreStats grown;
  {
    const std::unique_ptr<ServingRuntime> roomy = bootstrapOf(config, log, kContext);
    grown = *roomy->resources().streamedExpertStats();
    const MemoryGovernorSnapshot memory = roomy->resources().memoryGovernor().snapshot();
    const MemoryAccountSnapshot *experts = accountOf(memory, "experts");
    size_t logged = 0;
    for (size_t at = log.find("Memory: experts grew"); at != std::string::npos;
         at = log.find("Memory: experts grew", at + 1))
      ++logged;
    require(grown.chunks == grown.capChunks && grown.liveBytes == grown.capBytes &&
                grown.floorBytes < grown.capBytes && experts && experts->grows == grown.regrows && grown.regrows &&
                logged == grown.regrows,
            "a roomy host's start did not grow the store from its floor to its cap by the ledger, one logged "
            "decision a chunk: " + std::to_string(grown.chunks) + " of " + std::to_string(grown.capChunks) +
                " chunks, " + std::to_string(grown.liveBytes) + " of " + std::to_string(grown.capBytes) +
                " bytes, " + std::to_string(experts ? experts->grows : 0) + " grows, " + std::to_string(logged) +
                " logged, " + std::to_string(memory.headroomBytes) + " bytes of headroom");
    static_cast<void>(roomy->controlPass(MemoryPressure::Normal));
    require(roomy->resources().streamedExpertStats()->liveBytes == grown.liveBytes,
            "the first control pass after Ready gave back what the start grew");
  }
  RuntimeResourcesConfig bounded = config;
  const uint64_t spareReserve =
      EngineMemoryPolicy::hostSpareReserveBytes(metal::probeDeviceCapabilities().physicalMemoryBytes);
  bounded.hostMemory = [spareReserve] {
    return std::optional<HostMemory>(HostMemory{64 * kGiB, spareReserve + kHostMarginBytes / 2});
  };
  const std::unique_ptr<ServingRuntime> held = bootstrapOf(bounded, log, kContext);
  const model::ExpertStoreStats floor = *held->resources().streamedExpertStats();
  require(floor.liveBytes == floor.floorBytes && floor.floorBytes == grown.floorBytes && !floor.regrows &&
              log.find("Memory: experts grew") == std::string::npos,
          "a start on a host inside the margin grew the store past its floor");
}

// A borrowed decode capture is private until its lane ends. Restore the
// independent copy and compare its continuation with an ordinary capture.
void testABorrowedReplyRestoresLikeAnOrdinaryCapture(const char *metallibPath) {
  const test::TemporaryDirectory root("splash-borrowed-reply");
  const auto config = loadableConfig(metallibPath, root.path(), "borrowed-reply-test");
  const auto resources = RuntimeResources::create(config, 0);
  auto runtime = runtimeOf(*resources);
  auto &governor = resources->memoryGovernor();
  const KvPool::RunwayHold runway(resources->kvPool());
  const test::ClaimScope claim(governor, ClaimClass::Optional);
  constexpr uint32_t page = kv::kPageTokens, first = page - 1;
  const std::vector<uint32_t> prompt(first, 7);
  const std::vector<uint32_t> pages{0, 1, 2, 3};
  const auto run = [&](bool borrow, bool cancel = false) -> std::vector<uint32_t> {
    constexpr uint64_t id = 739;
    runtime->beginColdRequest({.id = id, .prompt = prompt, .maxNewTokens = 96}, 0);
    ModelBatchItem chunk{.requestId = id, .tokenCount = first, .pageTable = pages, .pageTableRevision = 1};
    chunk.inputTokens = prompt;
    const auto prefill = runtime->prefill({.kind = WorkKind::Prefill, .items = {{id, first}}}, std::span(&chunk, 1));
    require(prefill.size() == 1 && prefill.front().failure.empty(), "reply prefill failed");
    const auto before = resources->backend().refreshMemoryStats().allocatedBytes;
    std::shared_ptr<const CompositeState> state;
    std::vector<uint32_t> continuation = prompt;
    constexpr uint32_t boundary = 2 * page;
    for (unsigned cycle = 0; continuation.size() < boundary; ++cycle) {
      require(cycle < boundary, "the reply never reached its second page");
      const uint32_t position = static_cast<uint32_t>(continuation.size());
      ModelBatchItem item{.requestId = id, .logicalPosition = position, .pageTable = pages, .pageTableRevision = 1};
      const uint32_t target = position < page ? page : boundary;
      if (target - position <= model::ExecutionLimits::targetVerifyRows) {
        metal::AllocationFailure refusal = metal::AllocationFailure::None;
        item.stateCaptures.push_back({target, borrow ? runtime->borrowReply(id) : runtime->reserveState(id, target, refusal)});
        require(item.stateCaptures.front().reservation != nullptr, "no room for a reply capture");
      }
      auto result = runtime->decode({.kind = WorkKind::Decode, .items = {{id, 0}}}, std::span(&item, 1));
      require(result.size() == 1 && result.front().failure.empty() && !result.front().outputTokens.empty() &&
                  !result.front().outputTokensWithoutKv, "reply capture failed");
      const auto &tokens = result.front().outputTokens;
      continuation.insert(continuation.end(), tokens.begin(), tokens.end());
      if (borrow) {
        require(runtime->stagedReply(id) == (continuation.size() >= boundary ? boundary : page) &&
                    result.front().capturedStates.empty(), "a temporary capture escaped or was overwritten");
        if (cancel) {
          // The ticket has drained, but the caller dropped the reply.
          runtime->end(id);
          require(!runtime->stagedReply(id), "a cancelled reply outlived its lane");
          return {};
        }
      } else if (!result.front().capturedStates.empty()) {
        state = result.front().capturedStates.front();
      }
    }
    if (borrow) {
      const test::ClaimScope ending(governor, {.cls = ClaimClass::Optional, .timing = NeedTiming::Immediate});
      state = runtime->finishReply(id);
      require(resources->backend().refreshMemoryStats().allocatedBytes <= before,
              "a borrowed capture grew past its lane's charge");
    }
    runtime->end(id);
    require(state && !runtime->stagedReply(id), "no independent reply state");
    continuation.resize(boundary);
    continuation.resize(boundary + 8, 5);
    runtime->beginColdRequest({.id = id, .prompt = continuation, .maxNewTokens = 16}, 0);
    require(!runtime->beginRestore(id, boundary, state, true, {}), "a resident reply required a disk restore");
    runtime->setDraftContextPlan(id, planDraftContext(boundary, boundary + 8, {}));
    ModelBatchItem suffix{.requestId = id, .logicalPosition = boundary, .tokenCount = 8,
                          .pageTable = pages, .pageTableRevision = 1};
    suffix.inputTokens = std::span(continuation).subspan(boundary);
    const auto resumed = runtime->prefill({.kind = WorkKind::Prefill, .items = {{id, 8}}}, std::span(&suffix, 1));
    require(resumed.size() == 1 && resumed.front().failure.empty(), "a restored reply lost its context");
    ModelBatchItem step{.requestId = id, .logicalPosition = boundary + 8, .pageTable = pages, .pageTableRevision = 1};
    auto result = runtime->decode({.kind = WorkKind::Decode, .items = {{id, 0}}}, std::span(&step, 1));
    runtime->end(id);
    require(result.size() == 1 && result.front().failure.empty() && !result.front().outputTokens.empty(),
            "a restored reply failed to decode");
    return result.front().outputTokens;
  };
  static_cast<void>(run(true, true));
  const auto borrowed = run(true);
  require(run(false) == borrowed, "the borrowed reply changed the continuation");
}

// A reply's first cycles run without the draft's proposals while their weights are read back (BatchPlan::proposes):
// each takes one token, the one its reply takes anyhow; none reads what the images lent hold, nor leaves the draft's
// rings other than cycles beside those weights do; and the cycles after them propose again. A small Muse Glimmer's
// replies of the same prompt, greedy and sampled: with proposals throughout, with none for the first six cycles, and
// with none while the images hold NaN.
void testARepliesFirstCyclesWithoutProposals(const char *metallibPath) {
  const test::TemporaryDirectory root("splash-plain-cycles");
  auto config = test::museGlimmerConfig(metallibPath, root.path(), test::SyntheticFill::Hashed);
  // Every cycle verifies the same rows (--verify-rows all): a reply repeats bit for bit, so the poisoned and plain
  // runs below differ only in the lent images' bytes, never in a depth the costs measured.
  config.verifyRows = model::VerifyRows::All;
  const auto resources = RuntimeResources::create(config, 0);
  auto runtime = runtimeOf(*resources);
  constexpr uint32_t kWindowStride = 1024, kPrompt = 40, kReply = 48, kPlain = 6;
  const uint32_t unitPages = config.model.targetKvLayout.windowUnitPages();
  KvPool &pool = resources->kvPool();
  const KvPool::RunwayHold runway(pool, unitPages ? (1 + unitPages) * kWindowStride : pool.runwayPages());
  const std::vector<uint32_t> pages{0, 1, 2, 3};
  std::vector<std::vector<uint32_t>> windows(unitPages);
  for (uint32_t table = 0; table < unitPages; ++table)
    for (const uint32_t at : pages) windows[table].push_back(at + (table + 1) * kWindowStride);
  const model::RuntimeContext context = resources->modelContext();
  const std::vector<metal::MetalBuffer> images =
      context.model.images->buffers(context.model.firstProposalImage, context.model.lastProposalImage);
  require(!images.empty(), "a small Muse Glimmer's draft has no proposal images");
  struct Reply final {
    std::vector<uint32_t> tokens;
    std::vector<uint8_t> rings; // after the first kPlain cycles
    uint32_t proposed = 0;
  };
  const auto run = [&](float temperature, uint32_t plain, bool poison) {
    constexpr uint64_t id = 741;
    std::vector<uint32_t> prompt(kPrompt);
    for (uint32_t at = 0; at < kPrompt; ++at) prompt[at] = 11 + at * 7 % 90;
    const SamplingParameters sampling{.temperature = temperature, .topP = 0.95F, .topK = 20, .seed = 211};
    runtime->beginColdRequest({.id = id, .prompt = prompt, .maxNewTokens = kReply, .sampling = sampling}, 0);
    // The rings' unwritten slots hold earlier runs' bytes (a lane's clear does not reach them all), so the capture
    // below compares from zero: only what this run's prefill and cycles write can differ.
    for (const model::DFlashDraftRingLayer &layer : context.stateStorage.draft(0))
      for (const metal::MetalBuffer *tensor : {&layer.keys, &layer.values})
        std::memset(tensor->contents(), 0, tensor->sizeBytes());
    ModelBatchItem chunk{.requestId = id, .tokenCount = kPrompt, .pageTable = pages, .pageTableRevision = 1};
    chunk.inputTokens = prompt;
    chunk.windowTables = windows;
    const auto prefill = runtime->prefill({.kind = WorkKind::Prefill, .items = {{id, kPrompt}}}, std::span(&chunk, 1));
    require(prefill.size() == 1 && prefill.front().failure.empty(), "a prompt before plain cycles failed");
    std::vector<std::vector<uint8_t>> kept;
    if (poison)
      for (const metal::MetalBuffer &image : images) {
        auto *bytes = static_cast<uint8_t *>(image.contents());
        kept.emplace_back(bytes, bytes + image.sizeBytes());
        std::memset(bytes, 0xFF, image.sizeBytes());
      }
    Reply reply;
    uint64_t position = kPrompt;
    bool finished = false;
    // The budget's end is the caller's to see (ModelStepResult::finished is a stop token's):
    // a cycle past it is refused as a completed request.
    for (uint32_t cycle = 0; !finished && reply.tokens.size() < kReply; ++cycle) {
      require(cycle <= kReply, "a reply never ended");
      if (cycle == kPlain) {
        for (size_t image = 0; image < kept.size(); ++image)
          std::memcpy(images[image].contents(), kept[image].data(), kept[image].size());
        for (const model::DFlashDraftRingLayer &layer : context.stateStorage.draft(0))
          for (const metal::MetalBuffer *tensor : {&layer.keys, &layer.values}) {
            const auto *bytes = static_cast<const uint8_t *>(tensor->contents());
            reply.rings.insert(reply.rings.end(), bytes, bytes + tensor->sizeBytes());
          }
      }
      ModelBatchItem item{.requestId = id, .logicalPosition = position, .pageTable = pages, .pageTableRevision = 1};
      item.windowTables = windows;
      BatchPlan plan{.kind = WorkKind::Decode, .items = {{id, 0}}};
      plan.proposes = cycle >= plain;
      const auto result = runtime->decode(plan, std::span(&item, 1));
      require(result.size() == 1 && result[0].failure.empty() && !result[0].outputTokens.empty(),
              "a cycle without proposals, or after one, failed");
      // One token with a KV row, proposals none: the budget's last cycle may also emit its final token without one.
      if (cycle < plain)
        require(result[0].outputTokens.size() - result[0].outputTokensWithoutKv == 1 && !result[0].draftedTokens,
                "a cycle without proposals proposed");
      else
        reply.proposed += result[0].draftedTokens;
      reply.tokens.insert(reply.tokens.end(), result[0].outputTokens.begin(), result[0].outputTokens.end());
      position += result[0].outputTokens.size() - result[0].outputTokensWithoutKv;
      finished = result[0].finished;
    }
    runtime->end(id);
    return reply;
  };
  for (const float temperature : {0.0F, 0.8F}) {
    const std::string kind = temperature > 0 ? "sampled" : "greedy";
    const Reply whole = run(temperature, 0, false), plain = run(temperature, kPlain, false),
                lent = run(temperature, kPlain, true);
    require(whole.proposed && plain.proposed && lent.proposed, "a " + kind + " reply's later cycles proposed nothing");
    // Whole against plain is not held to the same words: a cycle without proposals runs the target's rows alone,
    // where a cycle with them verifies a full step, and the last bits of a row's sums follow the step's shape, so a
    // near-tied word can fall the other way (on this hashed model: one plain cycle's reply parts at token 7, six
    // and all-plain at token 11; whole against itself is bit-identical, and --verify-rows auto against all parted
    // only at token 48). What plain cycles must not do is read the lent weights, which the poisoned run proves
    // exactly, shape for shape, below; the live build's answers are scored paired, as every step's are.
    require(lent.tokens == plain.tokens, "a " + kind + " cycle without proposals read the lent images");
    require(std::ranges::any_of(plain.rings, [](uint8_t byte) { return byte != 0; }) && lent.rings == plain.rings,
            "a " + kind + " cycle without proposals left other draft rings beside lent images");
  }
}

// The hot cache's page table and each staging buffer's (KvSpillPlan::tableBytes).
void testThePlanCountsTheSpilledKvReadersTables(const char *metallibPath) {
  const test::TemporaryDirectory root("splash-plan-spill-tables");
  RuntimeResourcesConfig config = flashNextConfig(metallibPath, root.path());
  config.cacheDisk = {.automatic = true};
  config.diskVolume = reading(localVolume(500 * kGiB));
  // A start of `config` with a lane, whose state the audit counts as a
  // warmup's; the extent its pool takes.
  const auto holdsThePlannedTables = [&] {
    const std::unique_ptr<RuntimeResources> resources = RuntimeResources::create(config, 0);
    const std::unique_ptr<model::Runtime> runtime = runtimeOf(*resources);
    const std::vector<uint32_t> prompt(64, 7);
    ModelRequest request;
    request.id = 1;
    request.prompt = prompt;
    request.maxNewTokens = 1;
    runtime->beginColdRequest(request, 0);
    const ActualMemoryReport report = resources->actualMemoryReport(runtime->actualRuntimeMemory());
    const MemoryAuditResult audit = auditActualMemory(resources->memoryPlan(), report);
    const EngineMemoryBreakdown &budget = resources->memoryPlan().breakdown();
    const KvSpillPlan &spill = budget.kvSpill;
    require(spill.enabled && spill.tableBytes && report.spilledKvTableBytes == spill.tableBytes && audit.valid &&
                !audit.backendUnclassifiedBytes,
            "a start that spills " + std::string(kv::formatName(config.kvFormat)) + " KV in extents of " +
                std::to_string(budget.kvExtentPages) + " pages holds " + std::to_string(report.spilledKvTableBytes) +
                " bytes of its readers' tables where its plan counts " + std::to_string(spill.tableBytes) +
                ", and " + std::to_string(audit.backendUnclassifiedBytes) + " bytes the plan does not count (" +
                audit.message + ")");
    return budget.kvExtentPages;
  };
  config.maximumMemoryBytes = startStreamed(config).minimumRequired + 512 * kMiB;
  static_cast<void>(holdsThePlannedTables());
  config.kvFormat = kv::Format::BFloat16;
  config.maximumMemoryBytes = 0;
  const uint64_t least = startStreamed(config).minimumRequired;
  kv::Layout layout = config.model.targetKvLayout;
  layout.format = config.kvFormat;
  config.sparseKvMemory = 4'196 * layout.kvBytesPerModelPage();
  std::set<uint32_t> extents;
  for (uint64_t step = 0; step < 8; ++step) {
    config.maximumMemoryBytes = least + 2 * kGiB + step * 7 * kMiB;
    extents.insert(holdsThePlannedTables());
  }
  require(extents.size() > 1, "BF16 starts across budgets took KV extents of one size");
}

// A full chunk's attention pairs at the end of a native window of 262,144 tokens.
constexpr uint64_t kLayerPairs = 534'774'784;
constexpr uint32_t kChunk = model::ExecutionLimits::prefillTokenBudget;

// The names of a runtime's pools, in order.
std::vector<std::string> poolNames(model::Runtime &runtime) {
  std::vector<std::string> names;
  for (const model::ElasticPool *pool : runtime.pools()) names.emplace_back(pool->state().name);
  return names;
}

// A prompt of `tokens` tokens prefilled on the runway's pages (KvPool::RunwayHold) as one command in `passes`
// passes of the target's layers, each its own command; its last pass's results.
std::vector<ModelStepResult> prefillInPasses(model::Runtime &runtime, uint64_t id, uint32_t tokens, uint32_t passes) {
  std::vector<uint32_t> prompt(tokens);
  for (uint32_t index = 0; index < tokens; ++index) prompt[index] = 1 + index * 37 % 997;
  ModelRequest request;
  request.id = id;
  request.prompt = prompt;
  request.maxNewTokens = 4;
  runtime.beginColdRequest(request, 0);
  std::vector<uint32_t> pages((tokens + kv::kPageTokens - 1) / kv::kPageTokens);
  std::iota(pages.begin(), pages.end(), 0u);
  ModelBatchItem item{.requestId = id, .logicalPosition = 0, .tokenCount = tokens, .pageTable = pages,
                      .pageTableRevision = 1};
  item.inputTokens = prompt;
  std::vector<ModelStepResult> results;
  try {
    BatchPlan plan{
        .kind = WorkKind::Prefill, .items = {{id, tokens}}, .decodeStage = DecodeStage::Regular, .passes = passes};
    for (; plan.pass < passes; plan = followingPass(plan, runtime.commandLimits().layers)) {
      const uint32_t pass = plan.pass;
      results = runtime.submit(plan, std::span(&item, 1), {})->wait();
      require(results.size() == 1 && results[0].failure.empty() &&
                  (pass + 1 == passes || !results[0].consumedPromptTokens),
              "a pass before a command's last committed its rows, or a pass failed");
    }
  } catch (...) {
    runtime.end(id);
    throw;
  }
  runtime.end(id);
  return results;
}

// A command in two passes leaves what it leaves whole; one in more passes than layers is refused before it runs.
void testDenseRuntimeBoundary(const char *metallibPath) {
  const test::TemporaryDirectory root("splash-boundary-dense");
  const RuntimeResourcesConfig config = loadableConfig(metallibPath, root.path(), "boundary-test");
  const std::unique_ptr<RuntimeResources> resources = RuntimeResources::create(config, 0);
  require(!resources->kvPool().freePageCount(kv::PageForm::Index), "a start that cannot spill holds an Index runway");
  const std::unique_ptr<model::Runtime> runtime = runtimeOf(*resources);
  const uint32_t layers = test::plannedModel().target.layers;
  const KvPool::RunwayHold runway(resources->kvPool());
  const std::vector<ModelStepResult> once = prefillInPasses(*runtime, 902, 64, 1);
  const std::vector<ModelStepResult> twice = prefillInPasses(*runtime, 903, 64, 2);
  require(once[0].consumedPromptTokens == 64 && twice[0].consumedPromptTokens == 64 && once[0].firstToken &&
              once[0].firstToken == twice[0].firstToken,
          "a resident command in two passes did not leave what it leaves whole");
  rejects([&] { static_cast<void>(prefillInPasses(*runtime, 901, 64, layers + 1)); }, "passes are not ones",
          "a command in more passes than the target's layers ran");
  require(runtime->commandLimits() == model::CommandLimits{.commandRows = kChunk,
                                                           .layers = layers,
                                                           .lanes =
                                                               resources->memoryPlan().breakdown().maximumBatchWidth,
                                                           .indexPageLanes = 0,
                                                           .attentionPairs = kLayerPairs},
          "a resident dense runtime's command limits are not a chunk in a pass a layer, with the per-layer bound");
  const std::array<model::PrefillLane, 1> chunk{{{.position = 0, .rows = kChunk}}};
  const model::CommandWork whole = runtime->prefillWork(chunk);
  const uint64_t pairs = model::denseAttentionPairs(0, kChunk);
  require(whole == model::CommandWork{.attentionPairs = pairs, .layerAttentionPairs = pairs},
          "a chunk's work is not its attention layer's pairs over the target's layers");
  require(poolNames(*runtime) == std::vector<std::string>{"vision_arena", "embeddings"},
          "a model that serves vision does not have its vision arena and embeddings as pools");
  require(runtime->pools()[0]->state().rebuildOnly && runtime->pools()[1]->state().rebuildOnly,
          "the vision arena or the embeddings is not a pool whose units cost only their rebuild");
}

// A group's experts run in pairs of chunks where the GPU has matmul quads and the plan has room.
bool joinsExperts(RuntimeResources &resources) {
  const model::ModelMemoryPlan &plan = resources.memoryPlan().model().footprint.runtime;
  const bool quads =
      ops::KernelCalibration::of(resources.backend().capabilities()).matmulLanes == ops::MatmulLanes::Quads;
  require(quads == (plan.joinedExpertBytes != 0), "the plan does not price joined experts by the GPU's lanes");
  return plan.joinsExperts;
}

// The store sizes itself; a unit taken and given back moves the backend's allocations by its bytes.
void testStreamedRuntimeBoundary(RuntimeResourcesConfig moe) {
  moe.maximumMemoryBytes = startStreamed(moe).minimumRequired - 1;
  const std::unique_ptr<RuntimeResources> resources = RuntimeResources::create(moe, 0);
  const std::unique_ptr<model::Runtime> runtime = runtimeOf(*resources);
  require(resources->streamedExpertStats().has_value(), "the MoE start did not stream its experts");
  require(runtime->commandLimits() == model::CommandLimits{.commandRows = 4 * kChunk,
                                                           .layers = kMoeLayers,
                                                           .lanes =
                                                               resources->memoryPlan().breakdown().maximumBatchWidth,
                                                           .indexPageLanes = 0,
                                                           .streamsWeights = true,
                                                           .expertLoads = resources->modelContext()
                                                                              .model.expertStore()->commandLoads(),
                                                           .attentionPairs = kLayerPairs},
          "a streamed MoE runtime's command limits are not a group's rows in a pass a layer");
  require(poolNames(*runtime) == std::vector<std::string>{"experts", "vision_arena", "embeddings"},
          "a streamed MoE runtime's pools are not its store's and its vision's");
  require(!runtime->pools()[0]->state().rebuildOnly && runtime->pools()[1]->state().rebuildOnly &&
              runtime->pools()[2]->state().rebuildOnly,
          "the store, which the lanes in service read through, is a pool a start may take, or its vision's are not");
  // The store starts at its floor: a unit it takes, then gives back.
  model::ElasticPool &experts = *runtime->pools()[0];
  metal::MetalBackend &backend = resources->backend();
  const auto allocated = [&] { return backend.refreshMemoryStats().allocatedBytes; };
  uint64_t before = allocated();
  const model::PoolState floor = experts.state();
  require(floor.currentBytes == floor.floorBytes && floor.growUnitBytes &&
              static_cast<bool>(experts.grow(resources->memoryGovernor().allocationAdmission())) &&
              allocated() - before >= floor.growUnitBytes && allocated() - before - floor.growUnitBytes < 16384 &&
              experts.state().currentBytes == floor.currentBytes + floor.growUnitBytes,
          "a unit the store took did not take the backend's allocations");
  before = allocated();
  const model::PoolState state = experts.state();
  const uint64_t released = experts.release(1);
  const uint64_t freed = before - allocated();
  require(released && released == state.releaseUnitBytes && freed >= released && freed - released < 16384 &&
              experts.state().currentBytes == state.currentBytes - released,
          "a unit the store gave back did not leave the backend's allocations");
  // Even at critical pressure the first image gets the tower into the memory charged for it all along, after one whose
  // start a tower written since the load failed; then the encoder refuses this small one.
  MemoryGovernor &governor = resources->memoryGovernor();
  const model::RuntimeContext context = resources->modelContext();
  const uint64_t waiting = context.model.images->deferredBytes(), charged = governor.snapshot().chargedBytes;
  const std::vector<uint32_t> prompt(8, 7);
  const std::array<ImageSpan, 1> images{{{0, 1, 2, 2, 139, 431}}};
  const std::vector<uint8_t> pixels(images[0].pixelBytes(context.model.descriptor.vision.patchSize));
  governor.setPressure(MemoryPressure::Critical);
  const ModelRequest request{.id = 912, .prompt = prompt, .images = images, .imagePixels = pixels, .maxNewTokens = 1};
  const std::filesystem::path tower = moe.modelRoot / "vision" / "model.safetensors";
  const auto written = std::filesystem::last_write_time(tower);
  std::filesystem::last_write_time(tower, written + std::chrono::seconds(1));
  require(runtime->begin(request).failure == StateFailure::VisionUnreadable && waiting &&
              context.model.images->deferredBytes() == waiting && governor.snapshot().chargedBytes == charged,
          "a tower written since the load did not fail its image's start alone, or changed the charge");
  std::filesystem::last_write_time(tower, written);
  const test::ClaimScope start(governor, ClaimClass::Start);
  rejects([&] { static_cast<void>(runtime->begin(request)); }, "vision kernels are specialized",
          "the encoder took the test's tower");
  require(!context.model.images->deferredBytes() && governor.snapshot().chargedBytes == charged &&
              !governor.allocationAdmission()(1, [] {}),
          "the first image did not find the tower's memory, or its load changed the charge or paid for more");
}

// A budget where the scratch would run a request fewer starts without it. A relaunch decides as the first start did.
void testJoinedExpertsCostNoRequestItsPlace(const char *metallibPath) {
  const test::TemporaryDirectory root("splash-joined-places");
  RuntimeResourcesConfig config = flashNextConfig(metallibPath, root.path());
  // Streamed, as groups alone join, at every budget.
  config.expertMemory = {StreamedSetting::Mode::Size,
                         model::streamableWeights(config.modelRoot, config.model, {.streamExperts = true})
                             .expertMinimumBytes};
  config.maximumMemoryBytes = startStreamed(config).minimumRequired + 320 * kMiB;
  const std::unique_ptr<RuntimeResources> tight = RuntimeResources::create(config, 0);
  ModelMemoryProfile apart = tight->memoryPlan().model();
  const uint64_t scratchBytes = apart.footprint.runtime.joinedExpertBytes;
  if (!scratchBytes) return;
  if (joinsExperts(*tight)) apart.footprint.runtime.sharedPrefillPlannedAllocatedBytes -= scratchBytes;
  ModelMemoryProfile joined = apart;
  joined.footprint.runtime.sharedPrefillPlannedAllocatedBytes += scratchBytes;
  uint64_t fewer = 0, asMany = 0;
  for (uint64_t limit = config.maximumMemoryBytes, end = limit + 256 * kMiB; limit < end && !(fewer && asMany);
       limit += kMiB) {
    const DeviceCapabilities &device = tight->backend().capabilities();
    EngineMemoryPlanResult without = evaluateEngineMemoryPlan(device, apart, limit),
                           with = evaluateEngineMemoryPlan(device, joined, limit);
    if (!with.plan) continue;
    const uint32_t context = with.plan->maximumContextTokens();
    if (!with.plan->runsAsMany(*without.plan))
      fewer = limit;
    else if (without.plan->noteConcurrentRequests(context) > with.plan->noteConcurrentRequests(context))
      asMany = limit;
  }
  require(fewer && asMany, "no budget runs a request fewer beside joined experts, or none as many of a shorter context");
  config.maximumMemoryBytes = fewer;
  require(!joinsExperts(*RuntimeResources::create(config, 0)), "joined experts cost a request its place");
  config.maximumMemoryBytes = asMany;
  const std::unique_ptr<RuntimeResources> first = RuntimeResources::create(config, 0);
  config.relaunchContext = first->aneFfnOutcome().context;
  require(joinsExperts(*first) && joinsExperts(*RuntimeResources::create(config, 0)),
          "a start whose requests keep their places, or its relaunch, did not join two chunks' experts");
}

// A pass per layer, one lane of streamed history, and pools of which only the stagings and the hot blocks no lane reads
// cost only their rebuild.
void testSpilledRuntimeBoundary(const char *metallibPath) {
  const test::TemporaryDirectory root("splash-boundary-spill");
  RuntimeResourcesConfig config = flashNextConfig(metallibPath, root.path());
  config.cacheDisk = {.automatic = true};
  config.diskVolume = reading(localVolume(500 * kGiB));
  // A budget whose memory holds less of the window than spilling does
  // (testRelaunchKeepsTheSpilledContext).
  config.maximumMemoryBytes = startStreamed(config).minimumRequired + 512 * kMiB;
  const std::unique_ptr<RuntimeResources> resources = RuntimeResources::create(config, 0);
  const model::RuntimeContext context = resources->modelContext();
  require(context.blockCache && context.historyStream, "the Flash-Next start did not spill its K/V");
  // An empty Index extent from the start, where a lane's first conversion
  // lands its pages at the memory wall.
  require(resources->kvPool().freePageCount(kv::PageForm::Index) != 0,
          "a start that can spill holds no Index runway");
  const bool streamsExperts = resources->streamedExpertStats().has_value();
  const std::unique_ptr<model::Runtime> runtime = runtimeOf(*resources);
  const uint32_t layers = std::get<model::Qwen4ExpLayout>(config.model.target).layers;
  require(runtime->commandLimits() == model::CommandLimits{.commandRows = 4 * kChunk,
                                                           .layers = layers,
                                                           .lanes =
                                                               resources->memoryPlan().breakdown().maximumBatchWidth,
                                                           .indexPageLanes = 1,
                                                           .streamsWeights = streamsExperts,
                                                           .expertLoads = streamsExperts
                                                               ? context.model.expertStore()->commandLoads() : 0,
                                                           .attentionPairs = kLayerPairs},
          "a spilling Flash-Next runtime's command limits do not stream one lane's history");
  require(joinsExperts(*resources) ==
              (ops::KernelCalibration::of(resources->backend().capabilities()).matmulLanes == ops::MatmulLanes::Quads),
          "a spilling Flash-Next's plan does not join experts by the GPU's lanes alone");
  std::vector<std::string> pools{"state_staging", "hot_kv", "kv_staging"};
  if (streamsExperts) pools.insert(pools.begin() + 1, "experts");
  require(poolNames(*runtime) == pools && runtime->pools()[0]->state().currentBytes &&
              runtime->pools()[0]->state().rebuildOnly,
          "a spilling Flash-Next runtime's pools are not its state staging's, store's, hot block cache's and "
          "staging's, or its tier, which takes writes, holds no state staging");
  ModelRequest request;
  const std::vector<uint32_t> prompt(2 * kChunk, 7);
  request.id = 911;
  request.prompt = prompt;
  request.maxNewTokens = 4;
  model::ElasticPool &hot = *runtime->pools()[1 + streamsExperts], &staging = *runtime->pools()[2 + streamsExperts];
  require(staging.state().rebuildOnly && hot.state().rebuildOnly &&
              !(streamsExperts && runtime->pools()[1]->state().rebuildOnly),
          "the staging or the hot block cache no lane reads is not a pool whose units cost only their rebuild, "
          "or the store, which the lanes in service read through, is");
  const struct {
    model::SpilledReadNeed need;
    model::ElasticPool &pool;
  } needs[] = {{{.kind = WorkKind::Decode}, hot}, {{.kind = WorkKind::Prefill, .pages = 128}, staging}};
  // Through the model's interface, as the engine places and reserves them.
  model::Model &reads = *runtime;
  const auto shortfallOf = [&](const model::SpilledReadNeed &need) {
    return need.kind == WorkKind::Decode ? reads.hotFloorShortfall(std::span(&request.id, 1))
                                         : reads.stagingShortfall(request.id, need.pages);
  };
  std::array<uint64_t, 2> placed{};
  for (size_t index = 0; index < placed.size(); ++index)
    placed[index] = shortfallOf(needs[index].need);
  runtime->beginColdRequest(request, 0);
  for (size_t index = 0; index < placed.size(); ++index) {
    const auto &[need, pool] = needs[index];
    const uint64_t shortfall = shortfallOf(need);
    const uint64_t before = pool.state().currentBytes;
    require(shortfall && shortfall == placed[index] && reads.reserveSpilledReads(request.id, need).granted() &&
                pool.state().currentBytes - before == shortfall && !shortfallOf(need),
            std::string(need.kind == WorkKind::Decode ? "a lane's decode reads" : "a prompt's staging") +
                " did not allocate the shortfall it named before and after the request began");
  }
  // Other prompts that reserved it meanwhile and were suspended or ended leave it, as do idle reclaims.
  const uint64_t held = staging.state().currentBytes;
  for (const bool suspends : {true, false}) {
    ModelRequest other = request;
    other.id = suspends ? 912 : 913;
    runtime->beginColdRequest(other, 1);
    require(reads.reserveSpilledReads(other.id, {.kind = WorkKind::Prefill, .pages = 64}).granted(),
            "a prompt's staging within what the staging holds was refused");
    if (suspends) runtime->suspend(other.id);
    else runtime->end(other.id);
    require(staging.state().currentBytes == held &&
                !reads.stagingShortfall(request.id, 128),
            std::string("a prompt's staging went with another prompt that reserved it and ") +
                (suspends ? "was suspended" : "ended"));
  }
  require(!staging.release(UINT64_MAX) && reads.reserveSpilledReads(request.id, {.kind = WorkKind::Decode}).granted() &&
              staging.state().currentBytes == held,
          "a release of the pool or a decode's floor took the staging of a prompt that goes on");
  runtime->end(request.id);
  require(!staging.state().currentBytes, "the staging stayed once every request it was reserved for left");
  runtime->end(912);
}

// Inside the warning margin the host refuses a start, and a request in service until nothing in place meets it.
void testEngineFollowsTheGovernor(const char *metallibPath) {
  metal::MetalBackend backend(metallibPath);
  constexpr uint64_t kGiB = 1ULL << 30;
  constexpr uint64_t hostReserve = 2 * kGiB;
  std::optional<uint64_t> available = hostReserve + 8 * kGiB;
  const metal::MetalMemoryStats memory = backend.memoryStats();
  MemoryGovernor governor(
      backend, std::max(memory.allocatedBytes, memory.deviceCurrentAllocatedBytes) + kGiB,
      hostReserve, hostReserve,
      [&available] { return std::optional<HostMemory>(HostMemory{*available, *available}); }, 0);
  EngineConfig config;
  connectToGovernor(config, governor);
  require(config.governor == &governor, "the engine was not connected to the governor");
  const auto admits = [admit = governor.allocationAdmission()] {
    return static_cast<bool>(admit(1024, [] {}));
  };
  available = hostReserve + kGiB / 2;
  {
    const test::ClaimScope start(governor, ClaimClass::Start);
    require(!admits(), "the host's margin admitted a start");
  }
  const test::ClaimScope inService(governor, ClaimClass::InService);
  require(!admits(), "the host's margin admitted a request in service before what it holds");
  require(governor.free(inService.id(), governor.need(inService.id())).outcome == FreeOutcome::Met && admits(),
          "a request in service did not pass the host's margin once nothing in place met its need");
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      // The one test alone, for work on it.
      if (argc == 3 && std::string_view(argv[2]) == "plain-cycles") {
        testARepliesFirstCyclesWithoutProposals(argv[1]);
        std::cout << "plain cycles passed\n";
        return EXIT_SUCCESS;
      }
      if (argc == 3 && std::string_view(argv[2]) == "missing-ane-layers") {
        testMissingAneLayersRefuseStartup(argv[1]);
        std::cout << "missing ANE layers refusal passed\n";
        return EXIT_SUCCESS;
      }
      require(argc == 2, "expected metallib path");
      testLoadedVisionIsRequiredOnlyWithVision();
      testPersistentCacheNamespace();
      testArenasArePlannedFromTheFiles(argv[1]);
      testWeightBudgetBeforeLoading(argv[1]);
      testMissingAneLayersRefuseStartup(argv[1]);
      testIncompleteModelIsNamed(argv[1]);
      testStateStagingNeedsAStartedTier(argv[1]);
      testImagePatchCapIsBounded(argv[1]);
      testHostMemoryProbeIsRequired(argv[1]);
      testModelBeyondBudgetIsRefusedBeforeLoading(argv[1]);
      testStartupAdmissionWeighsWhatIsNotWired(argv[1]);
      testFailedStepIsNamed(argv[1]);
      testACommandOutOfMemoryInAssemblyIsCommandMemory(argv[1]);
      testStartGrowsThroughHostPressure(argv[1]);
      testStartChecksTheReserveWithWhatItServes(argv[1]);
      testYarnRuntime(argv[1]);
      testARestoreAfterTheOtherWarmupsCreatesNothing(argv[1]);
      for (const LongRequest which : {LongRequest::Dense, LongRequest::Mixture, LongRequest::StreamedMixture})
        testALongRequestAfterTheWarmupsCreatesNothing(argv[1], which);
      testAReplyCaptureAfterTheWarmupsCreatesNothing(argv[1]);
      testADecodeCapturePastItsCycleWaits(argv[1]);
      testASuspendedRequestKeepsItsPenalties(argv[1]);
      testABorrowedReplyRestoresLikeAnOrdinaryCapture(argv[1]);
      testWriteBudgetOnlyWhenSet(argv[1]);
      testStaleCachesGoAtEveryStart(argv[1]);
      testActivationsKeepCachesApart(argv[1]);
      testMadeCacheRootStaysOutOfBackups(argv[1]);
      testAutomaticTierYieldsToTheContext(argv[1]);
      testAutomaticContextIgnoresTheVolume(argv[1]);
      testTheCacheMeasuresItsFilesFolder(argv[1]);
      testRelaunchKeepsTheSpilledContext(argv[1]);
      testTheStartLineStatesTheAskedContext(argv[1]);
      testAWrongHotCacheIsRefused(argv[1]);
      testAStoreBesideASpillIsLentItsFloors(argv[1]);
      testAnExplicitRelaunchServesItsFirstContext(argv[1]);
      testTableShareHoldsAPromptsIds(argv[1]);
      testTheTableIgnoresTheHostsSpareMemory(argv[1]);
      testEngineFollowsTheGovernor(argv[1]);
      testThePlanCountsEveryBuffer(argv[1]);
      testDecodeArenaHoldsAStepsPackedRows(argv[1]);
      testShardedSelectionOnlyWhereTheContextReachesIt(argv[1]);
      testDenseRuntimeBoundary(argv[1]);
      testRuntimesOfOtherLanesWarm(argv[1]);
      testAPreparedWidthCreatesNothingWhileServing(argv[1]);
      testANarrowCausalDraftServes(argv[1]);
      testASmallMuseGlimmerServes(argv[1]);
      testAnArenaOverLentPieces(argv[1]);
      testAnArenaInTheUsualOnesIdleTensors(argv[1], false);
      testAnArenaInTheUsualOnesIdleTensors(argv[1], true);
      testTheDraftLendsWhatTheStartsLanesTake(argv[1]);
      testTheMostLanesServeAlike(argv[1]);
      testARelaunchKeepsTheLanesNote(argv[1]);
      testJoinedExpertsCostNoRequestItsPlace(argv[1]);
      testSpilledRuntimeBoundary(argv[1]);
      testThePlanCountsTheSpilledKvReadersTables(argv[1]);
      {
        const test::TemporaryDirectory root("splash-moe");
        const RuntimeResourcesConfig moe = moeConfig(argv[1], root.path());
        testStreamableWeightsAreWhatLoads(moe);
        testAToolsStoreIsItsSize(moe);
        testAToolsStoresAreTheStarts(moe, argv[1]);
        testAutomaticExpertMemory(moe);
        testVerifyRows(argv[1], moe);
        testStreamedRuntimeBoundary(moe);
        RuntimeResourcesConfig streamed = moe;
        streamed.maximumMemoryBytes = startStreamed(moe).minimumRequired - 1;
        testLedgerAccountsSumToTheBackend(streamed);
        testTwoLaunchesGetOneFloor(streamed);
        testStartupGrowsByTheHostRule(streamed);
      }
      std::cout << "runtime resources tests passed\n";
      return EXIT_SUCCESS;
    } catch (const std::exception &error) {
      std::cerr << "runtime resources tests failed: " << error.what() << '\n';
      return EXIT_FAILURE;
    }
  }
}
