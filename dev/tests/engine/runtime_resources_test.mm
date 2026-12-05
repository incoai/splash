#include "ClaimScope.hpp"
#include "GgufFixtures.hpp"
#include "Inkling2Fixtures.hpp"
#include "ProtocolPeer.hpp"
#include "SyntheticModels.hpp"
#include "TestChecks.hpp"
#include "TestFiles.hpp"
#include "TestCheckpoint.hpp"
#include "TestDrafts.hpp"
#include "TestStderr.hpp"
#include "engine/Bootstrap.hpp"
#include "engine/RuntimeResources.hpp"
#include "engine/Engine.hpp"
#include "engine/MemoryPlan.hpp"
#include "model/ModelDescriptor.hpp"
#include "model/ModelFactory.hpp"
#include "model/ModelSizing.hpp"
#include "model/Qwen4Exp.hpp"
#include "model/Qwen4ExpTarget.hpp"
#include "model/Qwen4Loop.hpp"
#include "model/Runtime.hpp"
#include "model/RuntimeArenas.hpp"
#include "model/SparseRowStore.hpp"
#include "model/SsdReaders.hpp"
#include "model/WorkFormulas.hpp"
#include "tools/LoadOptions.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <sys/time.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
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

// What a start sized: its context, the least memory its plan needs, its
// arenas, the budget of states and KV, its streamed table's row cache and
// what the host held back of the streamed stores, its routed experts' store,
// whether its SSD cache started and what that cache measured free on its
// volume, its backend's memory, its log and how many times it loaded the
// weights.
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
    started.minimumRequired = budget.minimumRequiredBytes;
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

// The KV allowance an automatic start of `config` keeps beside the floors
// before a streamable part loads whole: the first 64K tokens (the window
// where that is less) and their speculative rows, in the fewest pages whose
// extents hold them as one request's KV capacity rounds them
// (kvCapacityPagesFor), with their tokens' lookup index, less the runway
// among the floors. A part loads whole only where the budget holds its
// floors, all of it and this allowance.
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

// The runtime memory a start plans of a model of `config` before its weights
// load, from the geometry its target's files give (model::plannedTargetGeometry,
// with `table` the PLE row cache a table that may stream streams through
// meanwhile), is that of the model as `loaded`, for whatever streams: the
// routed experts, the table and the K/V of a target whose K/V spills. The
// planning holds no memory once done, and at most a page meanwhile: the slot
// table of routed experts read with their layers' reserved images, of 4
// bytes an expert.
void requireArenasPlannedFromTheFiles(metal::MetalBackend &backend, const RuntimeResourcesConfig &config,
                                      std::span<const model::LoadedModel *const> loaded, uint64_t table) {
  const ops::ExecutionPlans operators(backend.capabilities(),
                                       config.int8Activations.value_or(config.model.activations()));
  const metal::MetalMemoryStats before = backend.refreshMemoryStats();
  backend.restartPeaks();
  const model::QwenTargetGeometry planned =
      model::plannedTargetGeometry(backend, config.modelRoot, config.model, table,
                                   std::make_shared<model::SsdReaders>(model::kSsdReaders), config.weights);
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

// The sizes a model's weights take, planned from its files before it loads,
// are what it loads: the images without its routed experts and those with
// all of them, and the smallest store, which holds a layer's experts and
// refuses a byte less. So are the arenas its files plan, for whatever
// streams, whether the experts load whole or stream
// (requireArenasPlannedFromTheFiles), of which prefill groups take more.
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
  require(streamed.expertStore() && streamed.expertStore()->stats().slots == kMoeExperts &&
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

// A dense target's files plan the runtime memory of the loaded model, and
// Flash-Next's those of the model whether its PLE table loads whole or
// streams, its spilled K/V's among them (requireArenasPlannedFromTheFiles).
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

// A tool's --expert-memory SIZE (tools::takeLoadOption) is the store, as
// splash serve's is: SIZE in whole slots, all of it its floor, which it
// starts at and keeps. A SIZE between the smallest store and every expert;
// the synthetic target's experts are of one size, so the store is short of
// SIZE by less than two slots (one, and its buffers' page rounding).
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
  require(store.floorBytes == store.capBytes && store.liveBytes == store.capBytes && store.capBytes <= size &&
              size - store.capBytes < 2 * store.arenaBytes / store.slots,
          "a tool's store of --expert-memory " + std::to_string(size) + " bytes has a floor of " +
              std::to_string(store.floorBytes) + " bytes and holds " + std::to_string(store.liveBytes) +
              " of its " + std::to_string(store.capBytes));
}

// --expert-memory auto loads a MoE target's routed experts where the plan
// holds them, and otherwise streams them through a store of all that the
// first 64K tokens of KV leave: in one load either way, as the plan, its
// arenas among its floors, is made before the weights load, and no load
// holds every expert where they stream. The automatic SSD cache gives its
// state staging up where it alone would stream them. Off loads them whatever
// the budget, a budget without room for their arenas stops the start before
// anything loads, with what its floors require, a size streams them through
// a store of exactly that size in whole slots, its floor and its cap, in one
// load, whether or not memory holds every expert, and a size below the
// smallest store is refused by name before anything loads.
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
              yielded.log.find("SSD cache off: its " + std::to_string(config.model.stateLayout.cachedBytes() >> 20) +
                               " MiB of state staging would stream the routed experts") != std::string::npos,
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
      if (error.stage() == RuntimeResourceStage::MemoryPlanning &&
          error.failure() == RuntimeResourceFailure::EngineCapacity)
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
    require(sized.experts && sized.loads == 1 && sized.experts->floorBytes == sized.experts->capBytes &&
                sized.experts->liveBytes == sized.experts->capBytes && sized.experts->capBytes <= size &&
                size - sized.experts->capBytes < 2 * sized.experts->arenaBytes / sized.experts->slots &&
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

// --verify-rows: by default a target's decode cycles verify the rows of the
// step their measured costs choose, a MoE target's whose routed experts load
// with their layers too, and those of a target whose experts stream from the
// SSD the rows their cost line's floor passes (model::CostLine); `all`
// verifies every row of a draft's block. The start says which in one line a
// mode, and the runtime built on what it assembled runs it.
void testVerifyRows(const char *metallibPath, RuntimeResourcesConfig moe) {
  struct Started final {
    std::string log;
    bool budget = false;
  };
  const auto start = [](const RuntimeResourcesConfig &config) {
    Started started;
    started.log = test::capturedStderr([&] {
      const auto resources = RuntimeResources::create(config, 0);
      const EngineMemoryBreakdown &budget = resources->memoryPlan().breakdown();
      std::unique_ptr<model::RuntimeModel> runtime;
      require(static_cast<bool>(resources->memoryGovernor().allocationAdmission()(
                  budget.sharedPrefillBytes + budget.sharedDecodeBytes,
                  [&] { runtime = model::createRuntime(resources->modelContext()); })),
              "a runtime's arenas were refused");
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
  requireStart(moe, "Decode cycles verify every row of the draft's block (--verify-rows all).", false,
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

// Beside its weights a model with nothing to stream needs at least their
// arenas, which its target's files give, the runtime reserves, one lane's
// state and the KV runway.
uint64_t minimumBytes(const RuntimeResourcesConfig &config) {
  metal::MetalBackend backend(config.metallibPath.string());
  const ops::ExecutionPlans operators(backend.capabilities(),
                                       config.int8Activations.value_or(config.model.activations()));
  const model::ModelMemoryPlan arenas = model::plannedRuntimeMemory(
      config.model, model::plannedTargetGeometry(backend, config.modelRoot, config.model, 0, nullptr, config.weights),
      operators, config.kvFormat, config.stateFormat, {}, config.lanes);
  return minimumRequiredBytes(model::streamableWeights(config.modelRoot, config.model, {}).loadedBytes +
                                  arenas.sharedPrefillPlannedAllocatedBytes +
                                  arenas.sharedDecodePlannedAllocatedBytes + model::kPipelineReserveBytes +
                                  model::kRuntimeOverheadReserveBytes,
                              config.model.stateLayout.laneBytes(),
                              config.model.targetKvLayout, config.lanes)
      .value();
}

// A persistent cache's directory is named for what its copies hold: the same
// models and layouts name the same one under any build, and a change to any
// of them, or to the RoPE scaling its keys went through, names another.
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
  // A cached state holds the codes of its recurrent layers (ops::StateCodec)
  // whatever the lanes' state format, so both formats read one namespace:
  // the dense layout's, whose change would leave every 27B's and 35B's
  // persistent cache cold.
  // bf16 activations (--activations bf16) compute other pages and states
  // than auto's, whatever the KV format: each mode has a namespace of its
  // own, and auto's is the one 1.7.3 named (above).
  for (const kv::Format format : {kv::Format::Int8, kv::Format::BFloat16}) {
    RuntimeCacheIdentity automatic = identity('a', "build", format), bf16 = automatic;
    bf16.activations = ops::Int8Activations::Off;
    RuntimeCacheIdentity otherBuild = identity('a', "another build", format);
    otherBuild.activations = ops::Int8Activations::Off;
    require(persistentCacheNamespace(bf16, model.stateLayout) != persistentCacheNamespace(automatic, model.stateLayout) &&
                persistentCacheNamespace(bf16, model.stateLayout) == persistentCacheNamespace(otherBuild, model.stateLayout),
            "bf16 activations shared auto's cache namespace, or the build changed theirs");
  }
  require(name == "88a6a28cadb13dc02b99998aa48baa72" &&
              persistentCacheNamespace(identity('a', "build", kv::Format::Int8), bfloatStates) == name,
          "a dense layout's cache namespace is not the one its codes name");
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
  // A sliding window orders a page's regions and labels its slots with their
  // page's form: each window and each set of windowed layers names a cache of
  // its own.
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

// A whole model under macOS's critical pressure is refused as host
// capacity, which a client retries, before its weights load; under a
// ceiling one byte short of all it needs it is refused by the engine's
// budget; under any ceiling that holds that, it starts.
void testWeightBudgetBeforeLoading(const char *metallibPath) {
  const test::TemporaryDirectory root("splash-budget");
  RuntimeResourcesConfig config = loadableConfig(metallibPath, root.path(), "budget-test");

  {
    config.memoryPressure = [] { return MemoryPressure::Critical; };
    try {
      auto resources = RuntimeResources::create(config, 0);
      throw std::runtime_error("model load ignored system pressure");
    } catch (const RuntimeResourcesError &error) {
      require(error.failure() == RuntimeResourceFailure::HostCapacity,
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
    require(error.failure() == RuntimeResourceFailure::EngineCapacity,
            "hard weight budget lost its engine-capacity classification");
    const std::string_view text = error.what();
    require(error.stage() == RuntimeResourceStage::MemoryPlanning &&
                text.find("require " + std::to_string(minimum) + " bytes") != std::string_view::npos &&
                text.find("budget is " + std::to_string(minimum - 1) + " bytes") != std::string_view::npos,
            "weight loading began before checking the memory ceiling");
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

// A model whose vision tower is not installed is refused before its
// weights load, under any pressure, as the model it is: an error that names
// the model and the directory that is missing, which no retry changes.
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
      require(error.failure() == RuntimeResourceFailure::Other && error.stage() == RuntimeResourceStage::ModelLoading &&
                  text.find("incomplete-test") != std::string_view::npos &&
                  text.find("no safetensors weights in " + (root.path() / "vision").string()) !=
                      std::string_view::npos,
              "a model without its vision tower was refused as \"" + std::string(text) + "\"");
    }
  }
}

// A state's write to the disk tier stages through a state-sized buffer the
// plan sets aside only when the tier starts: a quota that holds no state
// leaves the tier off and the budget to KV. An explicit quota's staging is
// planned whatever it costs, and the automatic one never costs a start. The
// notices and the refusal name the tier as users know it, the SSD cache.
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
  require(automatic.find("SSD cache off: the memory budget has no room for its " +
                         std::to_string(stateBytes >> 20) +
                         " MiB of state staging beside the model") != std::string::npos,
          "the automatic tier did not say the memory budget turned it off");

  config.cacheDisk = {.bytes = stateBytes};
  try {
    auto resources = RuntimeResources::create(config, 0);
    throw std::runtime_error("a model beyond its ceiling started");
  } catch (const RuntimeResourcesError &error) {
    require(error.failure() == RuntimeResourceFailure::EngineCapacity &&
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

// The image patch limit is a positive multiple of four up to the
// protocol's per-image ceiling; anything else is refused before the backend
// is created.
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

// Startup and the governor sample host memory through the config's probe,
// and the automatic SSD cache its volume through another: without either,
// the config is refused before the backend is created.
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

// The 27B under a budget half a GiB above its weights: the weights alone fit,
// but not with what the runtime needs beside them. Startup refuses it before
// any weight is loaded, against the bound that binds: --max-memory, or the
// most it can set on this Mac where that is lower, the recommended working
// set less its margin (a 16 GB Mac's 10.8 GiB). There, a --max-memory half a
// GiB below that binds instead.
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
      require(error.failure() == RuntimeResourceFailure::EngineCapacity &&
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

// The rule that keeps users off the startup floor: admission weighs
// reclaimable memory against the macOS reserve, never against the model.
// A model far larger than everything reclaimable still starts, because the
// operation guard checks each image's allocation as loading builds the
// residency up. A quarter of the 27B's layers keeps it within the automatic
// budget of a 24 GB Mac.
void testStartupAdmissionIgnoresModelSize(const char *metallibPath) {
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
  config.hostMemory = [] { return std::optional<HostMemory>(HostMemory{3 * kGiB, 3 * kGiB}); };
  requireStarts(config, "a model larger than reclaimable host memory refused to start");

  // Below the reserve macOS is the one at risk, so startup waits instead.
  // Unmeasurable telemetry waits the same way.
  for (std::optional<uint64_t> available :
       {std::optional<uint64_t>(64 * kMiB), std::optional<uint64_t>()}) {
    config.hostMemory = [available] {
      return available ? std::optional<HostMemory>(HostMemory{*available, *available}) : std::nullopt;
    };
    try {
      auto resources = RuntimeResources::create(config, 0);
      throw std::runtime_error("model load ignored the macOS reserve");
    } catch (const RuntimeResourcesError &error) {
      require(error.failure() == RuntimeResourceFailure::HostCapacity,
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

// Resource assembly names the step it fails at, at its real throw site: a
// host with less than its reserve refuses the start before the weights are
// opened, and the startup retry window retries it. Past the weights the host
// refuses only what loading would (testStartGrowsThroughHostPressure).
void testFailedStepIsNamed(const char *metallibPath) {
  using namespace std::chrono_literals;
  const test::TemporaryDirectory root("splash-assembly");
  RuntimeResourcesConfig config = loadableConfig(metallibPath, root.path(), "assembly-test");
  const auto host = [&](uint64_t available) {
    config.hostMemory = [available] { return std::optional<HostMemory>(HostMemory{available, available}); };
  };
  // Nothing but the host refuses this model. The suite's one complete start
  // also reports the SSD cache a disk quota gives it, by that name: a size of
  // its temporary files' whole volume, which the room the volume has beyond
  // its floor always limits, as that room.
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
  const auto failure = [&](uint64_t available) {
    host(available);
    try {
      static_cast<void>(RuntimeResources::create(config, 0));
    } catch (const RuntimeResourcesError &error) {
      return RuntimeBootstrapError(error).report();
    }
    throw std::runtime_error("resources were assembled on a host short of memory");
  };
  const uint64_t reserve = EngineMemoryPolicy::hostAvailableReserveBytes(
      metal::probeDeviceCapabilities().physicalMemoryBytes);
  const RuntimeBootstrapReport before = failure(reserve / 2);
  require(before.resourceStage == RuntimeResourceStage::ModelLoading &&
              before.resourceFailure == RuntimeResourceFailure::HostCapacity &&
              before.message.find("not enough free memory to start") != std::string::npos,
          "a start the host refused before the weights loaded named another step");
  require(before.message.find("--max-memory") != std::string::npos,
          "a start the host refused did not name --max-memory as a remedy");
  const auto first = StartupRetryWindow::Clock::time_point{};
  require(StartupRetryWindow(30s).retryUntil(before, first) == first + 30s,
          "a start the host refused was not retried");
}

// A Metal command of resource assembly that ran out of GPU memory fails the
// start as CommandMemory, which no start retries, as a warmup's does: the
// Neural Engine split's setup and calibration run theirs before any warmup.
// Another process holds what the commands need, and a retry, in the process
// or the server's relaunch, would take it from that process. A command that
// failed otherwise fails its step as before. The automatic SSD cache's
// volume, read as its files open, stands in for the split's command here.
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

// What a start allocates, the KV runway and then the arenas and the warmup as
// ServingRuntime::start allocates them, is memory a request in service
// needs: neither the warning margin above the spare reserve nor macOS's
// warning refuses it, only what refuses loading, and a claim the engine
// opens meanwhile leaves the start's admission in place. Once serving
// begins, growth that no request in service needs keeps to both again.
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
      static_cast<void>(runtime->warmupPrefill(model::ExecutionLimits::prefillTokenBudget));
      static_cast<void>(runtime->warmupDecodeBatch(1));
    }
    resources->beginServing();
    const test::ClaimScope growth(resources->memoryGovernor(), ClaimClass::Growth);
    const metal::AllocationResult grown = admit(kMiB, [] {});
    require(!grown && grown.failure == metal::AllocationFailure::HostPressure,
            "growth that no request in service needs went on " + host + " once serving began");
  }
}

// A start checks the host's reserve one last time before Ready, with what
// the engine serves with. Its decode warmups past one lane leave their
// lanes' state idle, which goes back to macOS before Ready, and macOS counts
// it as available only a moment later: a check that still counted it, or
// that did not wait for that moment, would refuse a start the host has room
// for (#572).
void testStartChecksTheReserveWithWhatItServes(const char *metallibPath) {
  const test::TemporaryDirectory root("splash-start-reserve");
  RuntimeBootstrapConfig config;
  config.resources = loadableConfig(metallibPath, root.path(), "start-reserve-test");
  // The process's Metal memory at the last check of the host. Once the start
  // has given back a lane's state, the host refuses its next two checks, as
  // macOS would before it counts what Metal freed.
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
  // Once warmup has planned every class, the start names the precision it
  // runs at, its 16-bit projections' --weights first (ExecutionPlans::
  // activationsDescription checks the activations' clauses).
  const size_t at = started.find("Runtime precision on GPU family ");
  require(at != std::string::npos && started.find("Weights loaded") < at &&
              started.find(" cores: weights original, as their files store them (--weights), KV cache int8 "
                           "(--kv-format), cached states ",
                           at) != std::string::npos &&
              started.find(" (--activations)", at) != std::string::npos,
          "a start did not name the precision it runs at after its warmup:\n" + started);
  require(refused == 2, "the start checked the host before it gave back its warmups' idle state");
  // The warmups leave three lanes' state idle beside the lane the engine
  // keeps. Under shader validation (MTL_SHADER_VALIDATION), less than a lane
  // of it leaves Metal's count only a moment later, which the last check may
  // still see.
  require(checked < device.currentAllocatedSize + 2 * lane,
          "the start's last check of the host counted the lanes' state its warmups left idle");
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

// A model served with YaRN starts and runs as any other, with YaRN all the
// way into its runtime: the start names its factor and the context it
// serves, the runtime's geometry serves that window, its arenas hold YaRN's
// rotary frequencies, and its prefill and decode build the target's RoPE
// tables with the attention factor.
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
  static_cast<void>(runtime->warmupPrefill(model::ExecutionLimits::prefillTokenBudget));
  static_cast<void>(runtime->warmupDecodeBatch(1));
}

// A restored lane's first chunk begins with its draft rebuild, which only a
// restore runs, and a start's restore warmup may be memory-limited, as a
// 16 GB Mac's is. After the start's other warmups, a restore in service
// creates no pipeline: each prefill warmup created the rebuild's.
void testARestoreAfterTheOtherWarmupsCreatesNothing(const char *metallibPath) {
  const test::TemporaryDirectory root("splash-restore-pipelines");
  RuntimeResourcesConfig config = loadableConfig(metallibPath, root.path(), "restore-pipelines-test");
  std::unique_ptr<RuntimeResources> resources;
  static_cast<void>(test::capturedStderr([&] { resources = RuntimeResources::create(config, 0); }));
  const EngineMemoryBreakdown &budget = resources->memoryPlan().breakdown();
  std::unique_ptr<model::RuntimeModel> runtime;
  require(static_cast<bool>(resources->memoryGovernor().allocationAdmission()(
              budget.sharedPrefillBytes + budget.sharedDecodeBytes,
              [&] { runtime = model::createRuntime(resources->modelContext()); })),
          "the runtime's arenas were refused");
  const KvPool::RunwayHold runway(resources->kvPool());
  static_cast<void>(runtime->warmupPrefill(model::ExecutionLimits::prefillTokenBudget));
  for (const uint32_t rows : runtime->prefillRowClasses())
    static_cast<void>(runtime->warmupPrefill(rows));
  static_cast<void>(runtime->warmupDecodeBatch(1));
  metal::MetalBackend &backend = resources->backend();
  backend.beginServing();
  const std::string log = test::capturedStderr([&] { static_cast<void>(runtime->warmupCompositeStateRestore()); });
  require(backend.pipelinesCreatedWhileServing() == 0,
          "a restore after the start's other warmups created pipelines: " + log);
}

// A start of any lanes the option offers is a runtime that warms as a start
// does: its arenas, its sampling policies' pipelines, its prefill and every
// decode width up to its lanes (a draft step of one lane may store two
// lanes' rows, decodeArenaLanes) and the state restore, which moves a state
// to another state lane where it has one. One, two, three and five lanes.
void testRuntimesOfOtherLanesWarm(const char *metallibPath) {
  for (const uint32_t lanes : {1U, 2U, 3U, 5U}) {
    const test::TemporaryDirectory root("splash-lanes-" + std::to_string(lanes));
    RuntimeResourcesConfig config = loadableConfig(metallibPath, root.path(), "lanes-test");
    config.lanes = lanes;
    std::unique_ptr<RuntimeResources> resources;
    static_cast<void>(test::capturedStderr([&] { resources = RuntimeResources::create(config, 0); }));
    const EngineMemoryBreakdown &budget = resources->memoryPlan().breakdown();
    require(budget.maximumBatchWidth == lanes, "a start of " + std::to_string(lanes) + " lanes planned others");
    std::unique_ptr<model::RuntimeModel> runtime;
    require(static_cast<bool>(resources->memoryGovernor().allocationAdmission()(
                budget.sharedPrefillBytes + budget.sharedDecodeBytes,
                [&] { runtime = model::createRuntime(resources->modelContext()); })),
            "the runtime's arenas were refused");
    require(runtime->commandLimits().lanes == lanes, "a runtime of " + std::to_string(lanes) + " lanes runs others");
    const KvPool::RunwayHold runway(resources->kvPool());
    static_cast<void>(runtime->warmupPrefill(model::ExecutionLimits::prefillTokenBudget));
    for (uint32_t width = 1; width <= lanes; ++width) static_cast<void>(runtime->warmupDecodeBatch(width));
    static_cast<void>(test::capturedStderr([&] { static_cast<void>(runtime->warmupCompositeStateRestore()); }));
    rejects([&] { static_cast<void>(runtime->warmupDecodeBatch(lanes + 1)); }, "invalid decode warmup width",
            "a runtime of " + std::to_string(lanes) + " lanes warmed a wider batch");
  }
}

// A width the start's memory does not afford to warm, which the engine still
// admits (Bootstrap): with its pipelines created at the start without a step
// run or a lane of its own (RuntimeModel::prepareDecodeBatch), its cycles
// create none while serving; without, a cycle of it creates them, which the
// check must see for it to test anything. Three lanes, width 1 warmed, 2 and
// 3 prepared or not; then a cycle of two lanes and one of three, every lane
// its whole verify block (--verify-rows all), the lanes' pages the runway's.
void testAPreparedWidthCreatesNothingWhileServing(const char *metallibPath) {
  for (const bool prepared : {false, true}) {
    const test::TemporaryDirectory root(std::string("splash-prepared-width-") + (prepared ? "on" : "off"));
    RuntimeResourcesConfig config = loadableConfig(metallibPath, root.path(), "prepared-width-test");
    config.lanes = 3;
    config.verifyRows = model::VerifyRows::All;
    std::unique_ptr<RuntimeResources> resources;
    static_cast<void>(test::capturedStderr([&] { resources = RuntimeResources::create(config, 0); }));
    const EngineMemoryBreakdown &budget = resources->memoryPlan().breakdown();
    std::unique_ptr<model::RuntimeModel> runtime;
    require(static_cast<bool>(resources->memoryGovernor().allocationAdmission()(
                budget.sharedPrefillBytes + budget.sharedDecodeBytes,
                [&] { runtime = model::createRuntime(resources->modelContext()); })),
            "the runtime's arenas were refused");
    const KvPool::RunwayHold runway(resources->kvPool());
    static_cast<void>(runtime->warmupPrefill(model::ExecutionLimits::prefillTokenBudget));
    for (const uint32_t rows : runtime->prefillRowClasses()) static_cast<void>(runtime->warmupPrefill(rows));
    static_cast<void>(runtime->warmupDecodeBatch(1));
    static_cast<void>(test::capturedStderr([&] {
      if (prepared)
        for (uint32_t width = 2; width <= config.lanes; ++width) static_cast<void>(runtime->prepareDecodeBatch(width));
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

// A model whose draft has 16 query heads over 2 KV heads and causal block
// rows (RadixArk's Qwen4-35B-A3B draft's attention) serves through the one
// draft path: its start warms every decode width up to its two lanes, and a
// cycle of one lane and cycles of two, after each lane's prompt, run without
// a failure or a pipeline created while serving, its draft's own kernels
// among those the warmups made.
void testANarrowCausalDraftServes(const char *metallibPath) {
  const test::TemporaryDirectory root("splash-narrow-draft");
  RuntimeResourcesConfig config =
      loadableConfig(metallibPath, root.path(), "narrow-draft-test", {.query = 16, .kv = 2, .causal = true});
  config.lanes = 2;
  require(config.model.draft.attentionShape() == ops::DraftAttentionShape{2048, 512, 2560, 2048, 16, 2, 128, true},
          "the narrow causal draft made another attention");
  std::unique_ptr<RuntimeResources> resources;
  static_cast<void>(test::capturedStderr([&] { resources = RuntimeResources::create(config, 0); }));
  const EngineMemoryBreakdown &budget = resources->memoryPlan().breakdown();
  std::unique_ptr<model::RuntimeModel> runtime;
  require(static_cast<bool>(resources->memoryGovernor().allocationAdmission()(
              budget.sharedPrefillBytes + budget.sharedDecodeBytes,
              [&] { runtime = model::createRuntime(resources->modelContext()); })),
          "the narrow draft runtime's arenas were refused");
  const KvPool::RunwayHold runway(resources->kvPool());
  static_cast<void>(runtime->warmupPrefill(model::ExecutionLimits::prefillTokenBudget));
  for (const uint32_t rows : runtime->prefillRowClasses()) static_cast<void>(runtime->warmupPrefill(rows));
  for (uint32_t width = 1; width <= config.lanes; ++width) static_cast<void>(runtime->warmupDecodeBatch(width));
  static_cast<void>(test::capturedStderr([&] { static_cast<void>(runtime->warmupCompositeStateRestore()); }));
  metal::MetalBackend &backend = resources->backend();
  backend.beginServing();
  auto &executor = dynamic_cast<model::Runtime &>(*runtime);
  const std::vector<uint32_t> prompt{11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21};
  const std::string log = test::capturedStderr([&] {
    std::vector<ModelBatchItem> items;
    for (uint32_t lane = 0; lane < config.lanes; ++lane) {
      const uint64_t id = 700 + lane;
      const std::vector<uint32_t> pages{2 * lane, 2 * lane + 1};
      executor.beginColdRequest({.id = id, .prompt = prompt, .maxNewTokens = 64}, lane);
      ModelBatchItem item{.requestId = id,
                          .logicalPosition = 0,
                          .tokenCount = static_cast<uint32_t>(prompt.size()),
                          .pageTable = pages,
                          .pageTableRevision = 1};
      item.inputTokens = prompt;
      const auto prefilled =
          executor.prefill({.kind = WorkKind::Prefill, .items = {{id, static_cast<uint32_t>(prompt.size())}}},
                           std::span<const ModelBatchItem>(&item, 1));
      require(prefilled.size() == 1 && prefilled[0].failure.empty(), "a narrow draft lane's prompt failed");
      items.push_back(
          {.requestId = id, .logicalPosition = prompt.size(), .pageTable = pages, .pageTableRevision = 1});
    }
    for (const uint32_t width : {1u, 2u, 2u}) {
      BatchPlan plan{.kind = WorkKind::Decode};
      for (uint32_t lane = 0; lane < width; ++lane) plan.items.push_back({items[lane].requestId, 0});
      const auto decoded = executor.decode(plan, std::span(items).first(width));
      require(decoded.size() == width, "a narrow draft cycle failed");
      for (uint32_t lane = 0; lane < width; ++lane) {
        require(decoded[lane].failure.empty() && !decoded[lane].outputTokens.empty(),
                "a narrow draft lane's cycle failed: " + decoded[lane].failure);
        items[lane].logicalPosition += decoded[lane].outputTokens.size() - decoded[lane].outputTokensWithoutKv;
      }
    }
    for (const ModelBatchItem &item : items) executor.end(item.requestId);
  });
  require(backend.pipelinesCreatedWhileServing() == 0,
          "the narrow causal draft created pipelines while serving: " + log);
}

// Where eight lanes leave less context than four would, the start says so
// (EngineMemoryBreakdown::defaultLanesContextTokens), and a relaunch, which
// serves its first engine's context, says it again: four's context is capped
// by --max-context alone, never by the relaunch's.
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

// A verify's kernels follow its lanes' history, which the decode warmups'
// is short of: past 7.2K tokens Apple10's INT8 attention scores INT8 queries
// (attention_q8q_split; no Apple9 GPU does). They follow its step's lane cap
// too: a lane of more than eight rows takes the 16-row GDN kernels. After
// the start's warmups, a request of 8K tokens creates no pipeline in its
// first cycle, which a thinking budget of no tokens fills with its end's 16
// tokens, each certain, so that the cycle takes a verify block's rows: each
// decode warmup created the steps' of each lane cap after the longest
// history.
void testALongRequestAfterTheWarmupsCreatesNothing(const char *metallibPath) {
  const test::TemporaryDirectory root("splash-long-request-pipelines");
  RuntimeResourcesConfig config = loadableConfig(metallibPath, root.path(), "long-request-pipelines-test");
  std::unique_ptr<RuntimeResources> resources;
  static_cast<void>(test::capturedStderr([&] { resources = RuntimeResources::create(config, 0); }));
  const EngineMemoryBreakdown &budget = resources->memoryPlan().breakdown();
  std::unique_ptr<model::RuntimeModel> runtime;
  require(static_cast<bool>(resources->memoryGovernor().allocationAdmission()(
              budget.sharedPrefillBytes + budget.sharedDecodeBytes,
              [&] { runtime = model::createRuntime(resources->modelContext()); })),
          "the runtime's arenas were refused");
  const KvPool::RunwayHold runway(resources->kvPool());
  static_cast<void>(runtime->warmupPrefill(model::ExecutionLimits::prefillTokenBudget));
  for (const uint32_t rows : runtime->prefillRowClasses())
    static_cast<void>(runtime->warmupPrefill(rows));
  static_cast<void>(runtime->warmupDecodeBatch(1));
  metal::MetalBackend &backend = resources->backend();
  backend.beginServing();
  // The prompt's pages repeat the runway's: what its attention reads does
  // not matter here.
  constexpr uint32_t chunk = model::ExecutionLimits::prefillTokenBudget, history = 4 * chunk;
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
    for (uint32_t position = 0; position < history; position += chunk) {
      ModelBatchItem item{
          .requestId = id, .logicalPosition = position, .tokenCount = chunk, .pageTable = pages, .pageTableRevision = 1};
      item.inputTokens = std::span(prompt).subspan(position, chunk);
      const auto prefilled = executor.prefill({.kind = WorkKind::Prefill, .items = {{id, chunk}}},
                                              std::span<const ModelBatchItem>(&item, 1));
      require(prefilled.size() == 1 && prefilled[0].failure.empty() && prefilled[0].outputTokens.empty(),
              "a chunk of the long request failed or ended it");
    }
    const ModelBatchItem item{
        .requestId = id, .logicalPosition = history, .pageTable = pages, .pageTableRevision = 1};
    const auto decoded = executor.decode({.kind = WorkKind::Decode, .items = {{id, 0}}},
                                         std::span<const ModelBatchItem>(&item, 1));
    require(decoded.size() == 1 && decoded[0].failure.empty() && !decoded[0].outputTokens.empty(),
            "the long request's decode failed");
    require(decoded[0].outputTokens.size() > model::ExecutionLimits::draftQueryRows,
            "the long request's first cycle verified no more than eight rows");
    executor.end(id);
  });
  require(backend.pipelinesCreatedWhileServing() == 0,
          "a request of 8K tokens after the start's warmups created pipelines: " + log);
}

// A reply's state is captured in decode, at the page its cycle's retained
// rows reach (Model::capturesInDecode), by a fold of the verify's tape that no
// prompt runs. After the start's warmups, a cycle that captures a state at
// its page creates no pipeline: each decode warmup created the capture's.
void testAReplyCaptureAfterTheWarmupsCreatesNothing(const char *metallibPath) {
  const test::TemporaryDirectory root("splash-reply-capture-pipelines");
  RuntimeResourcesConfig config = loadableConfig(metallibPath, root.path(), "reply-capture-pipelines-test");
  std::unique_ptr<RuntimeResources> resources;
  static_cast<void>(test::capturedStderr([&] { resources = RuntimeResources::create(config, 0); }));
  const EngineMemoryBreakdown &budget = resources->memoryPlan().breakdown();
  std::unique_ptr<model::RuntimeModel> runtime;
  require(static_cast<bool>(resources->memoryGovernor().allocationAdmission()(
              budget.sharedPrefillBytes + budget.sharedDecodeBytes,
              [&] { runtime = model::createRuntime(resources->modelContext()); })),
          "the runtime's arenas were refused");
  require(runtime->capturesInDecode(), "the reply capture's model captures no state in decode");
  const KvPool::RunwayHold runway(resources->kvPool());
  static_cast<void>(runtime->warmupPrefill(model::ExecutionLimits::prefillTokenBudget));
  for (const uint32_t rows : runtime->prefillRowClasses())
    static_cast<void>(runtime->warmupPrefill(rows));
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

// The engine reserves a state to capture in decode at a page up to a verify
// block's rows ahead (Engine::reserveReplyCapture), not knowing the rows the
// runtime gives the lane in a cycle. A cycle of 8 rows a lane given a page 12
// rows ahead captures nothing and fails nothing, as one whose acceptance
// falls short does; the cycle whose retained rows reach the page seals the
// state.
void testADecodeCapturePastItsCycleWaits(const char *metallibPath) {
  const test::TemporaryDirectory root("splash-decode-capture");
  RuntimeResourcesConfig config = loadableConfig(metallibPath, root.path(), "decode-capture-test");
  std::unique_ptr<RuntimeResources> resources;
  static_cast<void>(test::capturedStderr([&] { resources = RuntimeResources::create(config, 0); }));
  const EngineMemoryBreakdown &budget = resources->memoryPlan().breakdown();
  std::unique_ptr<model::RuntimeModel> runtime;
  require(static_cast<bool>(resources->memoryGovernor().allocationAdmission()(
              budget.sharedPrefillBytes + budget.sharedDecodeBytes,
              [&] { runtime = model::createRuntime(resources->modelContext()); })),
          "the runtime's arenas were refused");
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

// Every start removes the caches under its root that nobody used for two
// weeks and keeps the others, one without --persistent-cache or the SSD
// cache too.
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

// A start's persistent cache is its options' namespace: one with
// --activations bf16 opens a directory of its own, which another bf16 start
// takes again, and an auto start the namespace persistentCacheNamespace gives
// without an activations line, 1.7.3's (testPersistentCacheNamespace pins it).
void testActivationsKeepCachesApart(const char *metallibPath) {
  const test::TemporaryDirectory root("splash-activations-model"), caches("splash-activations");
  RuntimeResourcesConfig config = loadableConfig(metallibPath, root.path(), "activations-test");
  config.cacheDisk = {.bytes = kGiB};
  config.persistentCache = true;
  config.cacheRoot = caches.path() / "prefix-cache";
  const auto start = [&](ops::Int8Activations activations) {
    config.int8Activations = activations;
    std::unique_ptr<RuntimeResources> resources;
    static_cast<void>(test::capturedStderr([&] { resources = RuntimeResources::create(config, 0); }));
    RuntimeCacheIdentity automatic = resources->cacheIdentity();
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

// The automatic tier keeps its staging only where the plan holds the
// requested context beside it. Asked for the context the plan holds without
// the staging but not with it, a start turns the tier off with one line and
// plans as without it.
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
      "the memory plan cannot hold a " + std::to_string(without) + "-token context beside its state staging";
  require(!tier && yielded == without && off.find("SSD cache off: " + reason) != std::string::npos &&
              offReason == reason,
          "the automatic tier kept staging the requested context needs, or its status did not say why");
}

// The automatic tier's staging is decided by memory alone, so a start serves
// the same context whatever room the volume its files would go to has: a
// relaunch after something else filled the disk announces the context the
// server serves. The volume decides only whether the files open. A volume
// without room, one that cannot be measured or one that is not local leaves
// the tier off with one line and the staging the plan set aside unused; a
// persistent cache whose root has no room keeps temporary files.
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
      {localVolume(11 * kGiB), "11.0 GiB available on /Volumes/Test is too little beyond the 10.0 GiB"},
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
    return std::optional(localVolume(directory == config.cacheRoot ? 11 * kGiB : 500 * kGiB));
  };
  const Started temporary = start();
  require(temporary.tier && !temporary.persistent && temporary.context == room.context &&
              temporary.log.find("Persistent cache off: 11.0 GiB available on /Volumes/Test") !=
                  std::string::npos &&
              temporary.log.find("SSD cache off") == std::string::npos,
          "a persistent cache whose root had no room did not keep temporary files");
  config.diskVolume = reading(localVolume(11 * kGiB));
  const Started neither = start();
  require(!neither.tier && neither.context == room.context &&
              offOnce(neither, "for its root, 11.0 GiB available on /Volumes/Test"),
          "a persistent cache with no room anywhere did not leave the tier off once");
}

// Once its files open, the SSD cache measures the volume of the folder they
// opened in, through the probe the start read volumes with: a persistent
// tier's root, else the temporary files' directory, as for a persistent cache
// whose root has no room. The probe gives the root, the temporary directory and
// any other folder volumes of their own.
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
  rootAvailable = 11 * kGiB;
  require(measured() == std::pair{kTemporary, false},
          "a persistent cache whose root had no room did not measure its temporary files' volume");
}

// A block-sparse target's context past what memory holds spills to the SSD
// cache, so where the automatic cache's volume has no room for it, a first
// start serves only what memory holds. A relaunch keeps its first engine's
// context whatever room the volume has left since, that of a server started
// with --max-context, which asks for it again, as well: its spilling plan
// opens the cache's temporary files however little room their volume has.
// Once its files open, the cache measures the volume the start read for them.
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
  config.diskVolume = reading(localVolume(11 * kGiB));
  const StreamedStart refused = startStreamed(config);
  require(first.tier && !refused.tier && refused.context < first.context &&
              refused.log.find("SSD cache off: 11.0 GiB available on /Volumes/Test") != std::string::npos,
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

// An automatic expert store keeps every slot as its floor only where the run
// spills, except at its smallest size, where every slot is its floor at any
// share. A byte short of the least budget that loads every expert,
// Flash-Next's experts stream through a store the plan sizes beside a spill,
// all of it its floor, in one load. Where the SSD cache's files then cannot
// be made, the run serves without spilling: the weights load once more, and
// the store keeps kExpertFloorShare of its slots, as in a run that cannot
// spill. A budget lower by the experts' bytes above their smallest store
// gives that store, beside a spill too: without the SSD cache's files it is
// all its floor still, and the weights load as often as where the run
// spills. Each start reports the store once, as the run serves it.
void testAStoreKeepsTheFloorOfTheRunsSpill(const char *metallibPath) {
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
  const StreamedStart spilling = startStreamed(config);
  require(spilling.tier && spilling.experts && spilling.experts->floorBytes == spilling.experts->capBytes &&
              spilling.loads == 1,
          "a store sized beside a spill did not keep all of it as its floor, in one load");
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
              closed.experts->floorBytes < closed.experts->capBytes && closed.loads == 2 &&
              occurrences(closed.log, "Routed experts stream") == 1 &&
              closed.log.find(std::to_string(static_cast<int>(model::kExpertFloorShare * 100)) +
                              "% of its slots") != std::string::npos,
          "a store sized beside a spill the run could not make kept all of it as its floor");
  const model::StreamableWeights weights =
      model::streamableWeights(config.modelRoot, config.model, {.streamExperts = true});
  config.maximumMemoryBytes = streams - (weights.expertBytes - weights.expertMinimumBytes);
  const StreamedStart least = startStreamed(config), smallest = startClosed(config);
  require(least.tier && least.experts && least.experts->capBytes == weights.expertMinimumBytes,
          "a budget lower by the experts' bytes above their smallest store gave another store");
  require(!smallest.tier && smallest.experts && smallest.experts->capBytes == weights.expertMinimumBytes &&
              smallest.experts->floorBytes == smallest.experts->capBytes && smallest.loads == least.loads &&
              occurrences(smallest.log, "Routed experts stream") == 1 &&
              smallest.log.find("100% of its slots") != std::string::npos,
          "a store at its smallest size, sized beside a spill the run could not make, loaded again");
}

// A relaunch is planned as its first engine was. That of a server started
// with --max-context asks for it again, beside the context the first engine
// served (server/server.py `_native_command`), and on the budget that engine
// had announces that context: the automatic SSD cache turns its staging off
// for it, as it did for the first engine, where a relaunch planned as an
// automatic start keeps the staging and holds less. On a budget that holds
// less, as once this Mac's memory shrank, it serves what its plan holds.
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
  // A budget whose KV the staging shortens: the plan's least, the staging
  // and a little KV. Without the SSD cache it holds the context a first
  // engine started with --max-context serves.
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
}

// --ple-memory auto takes at most the rows of every id a 128K-token prompt
// stages beside the row cache's working memory: on the Flash-Next fixture,
// 128K tokens of its PLE heads' ids.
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

// The PLE table's row cache is what the engine's limit gives it, whatever
// the host spares as the engine starts: Flash-Next's fixture of a table three
// times its row cache's working memory, under a limit that leaves half of
// the table above its smallest beside the floors and the KV kept resident
// (residentAllowanceBytes), which streams it through a row cache above its
// smallest, starts on a host with no spare room with the roomy host's row
// cache, context and budget of states and KV, nothing held back.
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

// Two launches of one model on hosts that spare different memory get one
// floor: the store starts at its floor either way, the share of its slots
// the model's plan sets, its cap the limit's, the chunks above its floor
// held in the plan, so the floor, the store's start, the context and the
// budget of states and KV are the roomy host's on a host whose spare memory
// holds nothing past the governor's reserve and margin.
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
  require(held.log.find("it starts at its floor and grows toward its cap as memory allows") != std::string::npos &&
              held.log.find(std::to_string(static_cast<int>(model::kExpertFloorShare * 100)) + "% of its slots") !=
                  std::string::npos,
          "the start did not say the store starts at the floor share of its slots");
}

// A start of `resources` as the server makes one, asked for `maxContext`
// tokens (--max-context, zero for the automatic context), whose log it keeps
// in `log`.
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

// At Ready the plan counts every buffer the backend allocates: the memory
// audit finds none outside its categories. The governor charges each buffer
// whole beside the runtime reserves, so a byte the plan leaves out is a byte
// one request's KV lacks: the decode arena's scratch counted short of its
// whole pages left Qwen3.8-Flash-Next's context at --max-memory 9.4G a KV
// extent more than one request could use.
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

// The decode arena holds a step of four lanes of a verify block's 16 rows,
// packed: a lane's rows of a row tensor, the step's own or its target's, are
// those from its first row on, by the tensor's row (fp32 logits of the
// vocabulary, a token, three rotary positions, a tree row, a hidden row), and
// every row of a step fits; rows past the step's and a lane's own tensor are
// refused.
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
  rejects([&] { static_cast<void>(arena.rows(model::DecodeTensor::SamplingUniforms, {0, 1})); },
          "holds no step rows", "a lane's own decode tensor was viewed as a step's rows");
}

// The ledger's accounts sum to what the governor charges: at Ready a start of
// streamed experts books the KV pages and the lane states as their storage
// counts them and the expert store as its pool reports it, and the fixed
// account holds the rest, so that the accounts' current bytes add up to the
// charged bytes exactly.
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

// Before Ready the ledger grows the store from its floor into the room the
// host's rule for growth leaves: on a roomy host to its cap, one logged
// decision a chunk, and on a host whose spare memory keeps less than the
// margin beyond the spare reserve not at all. The first control pass after
// Ready gives nothing back. The starts ask for 98,304 tokens of context, KV
// of two extents, of which the engine at Ready holds the runway's one: the
// store's growth does not rest on the memory Metal holds beside the
// backend's buffers.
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

// The runtime of a start, built under the governor's admission of its
// arenas, as Bootstrap builds it.
std::unique_ptr<model::Runtime> runtimeOf(RuntimeResources &resources) {
  const EngineMemoryBreakdown &budget = resources.memoryPlan().breakdown();
  std::unique_ptr<model::Runtime> runtime;
  require(static_cast<bool>(resources.memoryGovernor().allocationAdmission()(
              budget.sharedPrefillBytes + budget.sharedDecodeBytes,
              [&] { runtime = std::make_unique<model::Runtime>(resources.modelContext()); })),
          "a runtime's arenas were refused");
  return runtime;
}

// The plan counts every buffer of a start whose KV spills too
// (testThePlanCountsEveryBuffer): the page tables its readers allocate, the
// hot block cache's and one for each staging buffer, are the plan's
// (KvSpillPlan::tableBytes), which holds them beside one request's KV, as a
// lone start's claim finds them held (ContextBounds::resident). Left out,
// Qwen3.8-Flash-Next's 589,824 bytes of them and its Index runway cost a lone
// start the last KV extent the plan advertised wherever the room past it was
// short of them. The plan is made before the pool's extent is, so the readers
// size their tables for whichever extent it takes (kv::Layout::
// mostOverExtents). BF16 KV's extents range widest: under a hot target of
// 4,196 pages the cache's table, an entry for each page of the target's whole
// extents, takes a host page more in extents of some sizes than of others,
// and starts at budgets whose pools take extents of several sizes hold the
// tables the plan counts.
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

// The bound of one attention layer's pairs a command may compute: a full
// chunk's at the end of the native window of 262,144 tokens of every family
// (Bootstrap.mm's former EngineConfig::maximumPrefillAttentionPairs).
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

// A resident dense start's runtime: a command in two passes, which the
// runtime refused while only streamed targets ran passes, leaves what it
// leaves whole, and one in more passes than its layers is refused before
// anything of it runs; its command limits are one chunk's rows in up to a
// pass per layer, one lane past a chunk, no streamed history and the
// per-layer pair bound. What a command computes counts its attention
// layer's pairs over the layers its pass runs, the heaviest layer's whatever
// the pass.
// Loading read its weights from the SSD, and its pools are the vision arena
// and the embedding cache of a model that serves vision, units that cost
// only their rebuild, which a start may take (model::PoolState::rebuildOnly,
// amend/M.md B2 as the owner amended it 11-03; their value once an image's
// start built the arena is the runtime oracle's, whose model's tower the
// vision kernels run).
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
                                                           .maximumPasses = layers,
                                                           .lanesPastChunk = 1,
                                                           .lanes =
                                                               resources->memoryPlan().breakdown().maximumBatchWidth,
                                                           .indexPageLanes = 0,
                                                           .attentionPairs = kLayerPairs},
          "a resident dense runtime's command limits are not a chunk in a pass a layer, with the per-layer bound");
  const std::array<model::PrefillLane, 1> chunk{{{.position = 0, .rows = kChunk}}};
  const model::CommandWork whole = runtime->prefillWork(chunk, 0, 1);
  const uint64_t pairs = model::denseAttentionPairs(0, kChunk);
  require(whole == model::CommandWork{.attentionPairs = pairs, .layerAttentionPairs = pairs},
          "a chunk's work is not its attention layer's pairs over the target's layers");
  // The planned model's one attention layer is its last.
  require(runtime->prefillWork(chunk, 0, 2) == model::CommandWork{.layerAttentionPairs = pairs} &&
              runtime->prefillWork(chunk, layers / 2, 1).attentionPairs == pairs,
          "a pass's work does not count its own layers' pairs and the heaviest layer's of the target");
  require(poolNames(*runtime) == std::vector<std::string>{"vision_arena", "embeddings"},
          "a model that serves vision does not have its vision arena and embeddings as pools");
  require(runtime->pools()[0]->state().rebuildOnly && runtime->pools()[1]->state().rebuildOnly,
          "the vision arena or the embeddings is not a pool whose units cost only their rebuild");
}

// A streamed MoE start's runtime, its store sized automatically: a prefill
// group's rows in a pass per layer and no streamed history. Its pool is the
// expert store's, whose bytes are Metal's: a unit taken above its floor and
// given back again moves the backend's allocations by its bytes, rounded to
// whole pages.
void testStreamedRuntimeBoundary(RuntimeResourcesConfig moe) {
  moe.maximumMemoryBytes = startStreamed(moe).minimumRequired - 1;
  const std::unique_ptr<RuntimeResources> resources = RuntimeResources::create(moe, 0);
  const std::unique_ptr<model::Runtime> runtime = runtimeOf(*resources);
  require(resources->streamedExpertStats().has_value(), "the MoE start did not stream its experts");
  require(runtime->commandLimits() == model::CommandLimits{.commandRows = 4 * kChunk,
                                                           .layers = kMoeLayers,
                                                           .maximumPasses = kMoeLayers,
                                                           .lanesPastChunk = 1,
                                                           .lanes =
                                                               resources->memoryPlan().breakdown().maximumBatchWidth,
                                                           .indexPageLanes = 0,
                                                           .streamsWeights = true,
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
}

// A Flash-Next start whose K/V spills: its commands hold a prefill group's
// rows, stream one lane's history, and run a pass per layer. Its pools are
// its SSD cache's state staging, which it holds while its tier takes cache
// writes (a9b33e9e), its store's where the plan streams its experts, its hot
// block cache's and its history's staging; of them only the stagings and the
// hot blocks, which no lane in service reads through, cost only their rebuild
// (model::PoolState::rebuildOnly), and
// its value is its reservations and the time allocating it took, which the
// next reservation pays once it went. A lane's decode reads and a prompt's staging lack
// what a reservation of them then allocates, and nothing once they hold it;
// before the runtime begins the request, which the engine places first,
// they lack the same. The staging stays a prompt's while it goes on,
// whatever other prompts reserved since. (The fixture runs no command: no
// hyper-connection kernel takes its 256-wide hidden state.)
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
                                                           .maximumPasses = layers,
                                                           .lanesPastChunk = 1,
                                                           .lanes =
                                                               resources->memoryPlan().breakdown().maximumBatchWidth,
                                                           .indexPageLanes = 1,
                                                           .streamsWeights = streamsExperts,
                                                           .attentionPairs = kLayerPairs},
          "a spilling Flash-Next runtime's command limits do not stream one lane's history");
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
  // The staging stays the prompt's while it goes on, as its command in
  // passes reserved it once, before its first pass, whatever other prompts
  // reserved meanwhile: one that reserved it and was suspended, and one that
  // reserved it and ended, leave it, and so do an idle reclaim, a release of
  // the pool and a decode's floor; it goes once none of the requests it was
  // reserved for holds a lane.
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

// The engine allocates for its requests' claims in the governor's ledger
// (EngineConfig::governor): inside the warning margin the host refuses a
// start, and a request in service until nothing in place meets its need.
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

// Synthetic 12-layer Qwen4Exp GGUF at Qwen4-35B-A3B kernel widths (H=2048) and
// parameterizable-rank loop adapter helpers shared by loop regression tests.
struct SyntheticLoopFixture final {
  test::TemporaryDirectory root{"splash-loop-fixture"};
  model::Qwen4ExpLayout layout = model::kQwen4_35BLayout;
  model::DFlashDraftLayout draft;
  model::ModelDescriptor baseDesc;

  SyntheticLoopFixture() {
    layout.layers = 12;
    layout.fullAttentionPeriod = 4;
    layout.pleLayer = 1;
    layout.vocabularySize = 256;
    layout.maskToken = 252;
    layout.stopTokens = {250, 251};
    layout.draftVocabulary = {};
    layout.pleEosToken = 250;
    layout.pleImageToken = 253;
    layout.experts = 8;
    layout.expertsPerToken = 2;
    layout.expertIntermediateSize = 256;
    constexpr std::array<uint32_t, 4> draftCaptures{2, 5, 7, 10};
    draft = model::draftLayout(layout.hiddenSize, layout.vocabularySize, 1, 512, 10'000'000.0F, draftCaptures,
                               {.query = 16, .kv = 2, .causal = true});

    constexpr uint64_t kPleRows = 96;
    gguf_fixtures::TensorTypes types = gguf_fixtures::qwen4ExpTypes();
    for (const char *name : {"hc_attn_down.weight", "hc_attn_inject.weight", "hc_attn_up.weight", "hc_ffn_down.weight",
                             "hc_ffn_inject.weight", "hc_ffn_up.weight", "output_hc_down.weight", "output_hc_up.weight",
                             "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight",
                             "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"})
      types[name] = gguf_fixtures::kQ8_0;
    std::vector<gguf_fixtures::Tensor> tensors = gguf_fixtures::targetTensors(layout, types, kPleRows);
    gguf_fixtures::randomize(tensors, 4035);
    std::mt19937 scaleRng(7711);
    for (gguf_fixtures::Tensor &tensor : tensors) {
      if (tensor.type == gguf_fixtures::kQ8_0 && !tensor.dims.empty()) {
        gguf_fixtures::scaleBlocks(tensor, tensor.dims[0], scaleRng);
      } else if (tensor.type == model::ggml::kF32) {
        const uint64_t count = tensor.data.size() / sizeof(float);
        if (tensor.name.ends_with("norm.weight"))
          for (uint64_t i = 0; i < count; ++i) gguf_fixtures::storeFloat(tensor.data, i, 1.0F);
        else if (tensor.name.ends_with("ssm_a"))
          for (uint64_t i = 0; i < count; ++i) gguf_fixtures::storeFloat(tensor.data, i, -1.5F);
        else if (tensor.name.ends_with("ssm_dt.bias"))
          for (uint64_t i = 0; i < count; ++i) gguf_fixtures::storeFloat(tensor.data, i, -0.5F);
        else if (tensor.name.ends_with("_conv1d.weight"))
          for (uint64_t i = 0; i < count; ++i) gguf_fixtures::storeFloat(tensor.data, i, 0.0625F);
        else if (tensor.name.ends_with("ffn_gate_inp.weight"))
          for (uint64_t i = 0; i < count; ++i)
            gguf_fixtures::storeFloat(
                tensor.data, i, gguf_fixtures::loadFloat(tensor.data, i) * 0.05F / std::sqrt(float(tensor.dims[0])));
        else if (tensor.name.ends_with(".q_proj.weight") || tensor.name.ends_with(".k_proj.weight") ||
                 tensor.name.ends_with("_inject.weight"))
          for (uint64_t i = 0; i < count; ++i)
            gguf_fixtures::storeFloat(
                tensor.data, i, gguf_fixtures::loadFloat(tensor.data, i) * 0.1F / std::sqrt(float(tensor.dims[0])));
      }
    }
    std::vector<test::gguf::Key> keys = gguf_fixtures::metadata(layout);
    const std::string ple = std::string(model::Qwen4ExpLayout::ggufArchitecture) + ".ple.";
    const uint32_t heads = layout.pleHeads(), headRows = static_cast<uint32_t>(kPleRows / heads);
    std::vector<int32_t> offsets, headCounts(heads, static_cast<int32_t>(headRows));
    for (uint32_t h = 0; h < heads; ++h) offsets.push_back(static_cast<int32_t>(h * headRows));
    keys.push_back(test::gguf::int32ArrayKey(ple + "layer_multipliers", {1, 31, 961}));
    keys.push_back(test::gguf::int32ArrayKey(ple + "head_offsets", offsets));
    keys.push_back(test::gguf::int32ArrayKey(ple + "head_vocab_sizes", headCounts));
    keys.push_back(test::gguf::uint32Key(ple + "eos_token_id", layout.pleEosToken));
    std::filesystem::create_directories(modelDir() / "target");
    test::writeFile(modelDir() / "target" / "qwen4-loop-cd.gguf", test::gguf::file(keys, tensors));
    test::writeSyntheticShard(modelDir() / "draft" / "model.safetensors", test::draftTensors(draft));
    baseDesc = model::makeModelDescriptor(
        "qwen4-loop-cd-test", layout, draft, ops::visionLayout(layout.visionTower, layout.hiddenSize),
        model::TargetSource::Gguf, model::VisionSource::None);
    baseDesc.sourceIdentity = "synthetic-12l";
  }

  [[nodiscard]] std::filesystem::path modelDir() const { return root.path() / "model"; }

  [[nodiscard]] std::filesystem::path writeAdapter(const std::string &name, uint32_t passes, uint64_t rank = 16) const {
    const std::filesystem::path dir = root.path() / name;
    std::filesystem::create_directories(dir);
    const std::string manifest =
        R"({"format": "mlx_serve_looped_qwen4_exp_v1", "num_passes": )" + std::to_string(passes) +
        R"(, "core_start": 4, "core_end": 8, "hc_count": 4, "hidden_size": 2048, "mixer_layers": [7],)"
        R"( "mixer_source": "core_exit", "s_hat_mode": "rms_match", "delta_rms_match": true,)"
        R"( "sushi_compat": false, "strip_zero_loras": true, "max_trained_passes": 3, "coda_lora_layers": 0,)"
        R"( "gate_lora_rank": )" +
        std::to_string(rank) +
        R"(, "loop_cd_omega": 0.0, "loop_cd_ref": "first",)"
        R"( "has_dflash_bridges": false, "dtype": "bfloat16", "tensor_count": )" +
        std::to_string(7 + 6 * (passes - 1)) + "}";
    test::writeFile(dir / model::kLoopAdapterManifest, manifest);
    const uint64_t streams = layout.hyperConnections, hidden = layout.hiddenSize, width = layout.streamWidth();
    const auto constantF32 = [&](float value) {
      std::vector<uint8_t> data(width * 4);
      for (uint64_t i = 0; i < width; ++i) std::memcpy(data.data() + 4 * i, &value, 4);
      return data;
    };
    std::mt19937 adapterRng(991 + passes);
    const auto randomBf16 = [&](uint64_t rows, uint64_t cols) {
      std::vector<uint8_t> data(rows * cols * 2);
      for (uint64_t i = 0; i < rows * cols; ++i) {
        const float v = (float(int(adapterRng() % 17) - 8)) * 0.015625F;
        uint32_t bits = 0;
        std::memcpy(&bits, &v, 4);
        const uint16_t bf = static_cast<uint16_t>(bits >> 16);
        std::memcpy(data.data() + 2 * i, &bf, 2);
      }
      return data;
    };
    std::vector<test::SyntheticTensor> adapterTensors{
        {"workspace_entry.norm_s.weight", "F32", {streams, hidden}},
        {"workspace_entry.norm_a.weight", "F32", {streams, hidden}},
        {"workspace_entry.entry_a_t", "BF16", {2 * width, rank}, randomBf16(2 * width, rank)},
        {"workspace_entry.entry_b_t", "BF16", {rank, width}, randomBf16(rank, width)},
        {"mixer.7.norm.weight", "F32", {streams, hidden}},
        {"mixer.7.mix_a_t", "BF16", {width, rank}, randomBf16(width, rank)},
        {"mixer.7.mix_b_t", "BF16", {rank, width}, randomBf16(rank, width)}};
    for (uint32_t pass = 1; pass < passes; ++pass) {
      const std::string prefix = "pass." + std::to_string(pass) + ".";
      adapterTensors.push_back({prefix + "workspace_entry.gs_tanh", "F32", {streams, hidden}, constantF32(0.15F * pass)});
      adapterTensors.push_back({prefix + "workspace_entry.gm_tanh", "F32", {streams, hidden}, constantF32(0.05F * pass)});
      adapterTensors.push_back({prefix + "mixer.7.one_plus_dkappa_tanh", "F32", {streams, hidden}, constantF32(1.05F)});
      adapterTensors.push_back({prefix + "mixer.7.gamma_tanh", "F32", {streams, hidden}, constantF32(0.08F * pass)});
    }
    test::writeSyntheticShard(dir / model::kLoopAdapterWeights, adapterTensors);
    return dir;
  }

  static std::vector<uint32_t> runPrompt(metal::MetalBackend &backend, MemoryGovernor &gov, const model::LoadedModel &m,
                                         const ops::ExecutionPlans &operators, std::span<const uint32_t> prompt,
                                         uint32_t splitAt, uint32_t decodeSteps) {
    const kv::Layout kvLayout = m.targetKvLayout(kv::Format::BFloat16);
    const uint32_t extent = kvLayout.maximumExtentPages();
    const uint32_t lanePages = 4;
    const uint32_t pageCount = ((lanePages) + extent - 1) / extent * extent;
    kv::PageStorage pages(backend, gov.allocationAdmission(), kvLayout, pageCount, extent);
    for (uint32_t e = 0; e < pageCount / extent; ++e)
      require(static_cast<bool>(pages.allocateExtent(e)), "could not allocate KV extent");
    model::QwenStateStorage states(backend, gov.allocationAdmission(), m.stateLayout(ops::GdnStateFormat::Float32),
                                   nullptr);
    std::vector<uint32_t> pageTable(lanePages);
    std::iota(pageTable.begin(), pageTable.end(), 0u);
    model::RuntimeContext context{backend, m, pages, states, operators, nullptr, nullptr, nullptr,
                                  model::VerifyRows::All, {}, {}, {}, 1};
    model::Runtime runtime(context);
    EngineRequest req;
    req.id = 1;
    req.prompt.assign(prompt.begin(), prompt.end());
    req.maxNewTokens = decodeSteps + 2;
    req.sampling.temperature = 0.0F;
    runtime.beginColdRequest(req.modelView(), 0);
    std::vector<ModelStepResult> prefilled;
    const std::array<uint32_t, 2> cuts{0u, splitAt};
    const uint32_t count = splitAt ? 2u : 1u;
    for (uint32_t idx = 0; idx < count; ++idx) {
      const uint32_t begin = cuts[idx];
      const uint32_t end = (idx + 1 < count) ? cuts[idx + 1] : static_cast<uint32_t>(prompt.size());
      const uint32_t rows = end - begin;
      BatchPlan plan{.kind = WorkKind::Prefill, .items = {{req.id, rows, begin}}, .decodeStage = DecodeStage::Regular};
      ModelBatchItem item{req.id, begin, rows, pageTable, 1};
      item.inputTokens = prompt.subspan(begin, rows);
      prefilled = runtime.prefill(plan, std::span(&item, 1));
      require(prefilled.size() == 1 && prefilled[0].failure.empty(),
              "loop prefill failed: " + (prefilled.empty() ? "" : prefilled[0].failure));
    }
    require(prefilled[0].firstToken.has_value(), "loop prefill produced no token");
    std::vector<uint32_t> tokens{*prefilled[0].firstToken};
    uint64_t pos = prompt.size();
    for (uint32_t step = 0; step < decodeSteps; ++step) {
      BatchPlan dp{.kind = WorkKind::Decode, .items = {{req.id, 0}}, .decodeStage = DecodeStage::Regular};
      ModelBatchItem di{req.id, pos, 0, pageTable, 1};
      const auto dec = runtime.decode(dp, std::span(&di, 1));
      require(dec.size() == 1 && dec[0].failure.empty(), "loop decode failed: " + (dec.empty() ? "" : dec[0].failure));
      for (uint32_t tok : dec[0].outputTokens) tokens.push_back(tok);
      pos += dec[0].outputTokens.size();
    }
    runtime.end(req.id);
    return tokens;
  }
};

// Loop adapters whose projection rank is divisible by 8 but not 32 (e.g. rank
// 16) must fall back from NeuralAccelerator to Simdgroup in
// Qwen4ExpTarget::addLoopProjection for prefill prompts >= 16 rows on Apple10/11.
void testLoopRankNotDivisibleBy32Prefill(const char *metallibPath) {
  const SyntheticLoopFixture fixture;
  const std::filesystem::path dirT3 = fixture.writeAdapter("adapter-t3-rank16", 3, 16);
  metal::MetalBackend backend(metallibPath);
  const ops::ExecutionPlans operators(backend.capabilities(), ops::Int8Activations::Off);
  const model::ModelDescriptor desc = model::withLoopAdapter(fixture.baseDesc, dirT3);
  const model::LoadedModel loaded = model::loadModel(backend, fixture.modelDir(), desc);
  MemoryGovernor gov(backend, backend.capabilities().recommendedMaxWorkingSetBytes, 1, 1,
                     []() -> std::optional<HostMemory> { return HostMemory{64 * kGiB, 64 * kGiB}; }, 0);
  const splash::test::ClaimScope claim(gov, ClaimClass::Floor);
  std::vector<uint32_t> prompt(40);
  for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = static_cast<uint32_t>((i * 29 + 7) % 240);
  const auto whole = SyntheticLoopFixture::runPrompt(backend, gov, loaded, operators, prompt, 0, 2);
  const auto split = SyntheticLoopFixture::runPrompt(backend, gov, loaded, operators, prompt, 16, 2);
  require(whole.size() >= 3 && whole == split, "40-token rank-16 loop prefill failed or split prefill diverged");
}

// LoopCD-Hidden across model loading, namespace/step-costs isolation, scratch
// accounting (loopCdSavesFirst only for T>=3 + First), multi-pass prefill,
// decode with defersCombine, and cold-vs-warm prefix-cache restore at token 32
// on a synthetic 12-layer Qwen4Exp GGUF at Qwen4-35B-A3B kernel dimensions.
void testLoopCdCachesCostsAndEndToEnd(const char *metallibPath) {
  const SyntheticLoopFixture fixture;
  const std::filesystem::path dirT3 = fixture.writeAdapter("adapter-t3", 3, 16);
  const std::filesystem::path dirT2 = fixture.writeAdapter("adapter-t2", 2, 16);
  metal::MetalBackend backend(metallibPath);
  const ops::ExecutionPlans operators(backend.capabilities(), ops::Int8Activations::Off);

  const model::ModelDescriptor descZero = model::withLoopAdapter(fixture.baseDesc, dirT3, 0.0);
  const model::ModelDescriptor descNegZero = model::withLoopAdapter(fixture.baseDesc, dirT3, -0.0);
  const model::ModelDescriptor descFirst = model::withLoopAdapter(fixture.baseDesc, dirT3, 0.25, model::LoopCdRef::First);
  const model::ModelDescriptor descPrev = model::withLoopAdapter(fixture.baseDesc, dirT3, 0.25, model::LoopCdRef::Prev);
  const model::ModelDescriptor descOther = model::withLoopAdapter(fixture.baseDesc, dirT3, 0.5, model::LoopCdRef::First);
  const model::ModelDescriptor descT2Zero = model::withLoopAdapter(fixture.baseDesc, dirT2, 0.0);
  const model::ModelDescriptor descT2First = model::withLoopAdapter(fixture.baseDesc, dirT2, 0.25, model::LoopCdRef::First);

  const model::LoadedModel mZero = model::loadModel(backend, fixture.modelDir(), descZero);
  const model::LoadedModel mNegZero = model::loadModel(backend, fixture.modelDir(), descNegZero);
  const model::LoadedModel mFirst = model::loadModel(backend, fixture.modelDir(), descFirst);
  const model::LoadedModel mPrev = model::loadModel(backend, fixture.modelDir(), descPrev);
  const model::LoadedModel mOther = model::loadModel(backend, fixture.modelDir(), descOther);
  const model::LoadedModel mT2Zero = model::loadModel(backend, fixture.modelDir(), descT2Zero);
  const model::LoadedModel mT2First = model::loadModel(backend, fixture.modelDir(), descT2First);

  const auto scratchOf = [&](const model::LoadedModel &m) {
    return model::qwenTargetScratchBytes(
        std::get<model::Qwen4ExpLayout>(m.descriptor.target),
        model::RuntimeGeometry::from(m, kv::Format::BFloat16, ops::GdnStateFormat::Float32).target, 1, 0);
  };
  const model::QwenTargetScratchBytes sZero = scratchOf(mZero), sFirst = scratchOf(mFirst),
                                      sPrev = scratchOf(mPrev), sT2Zero = scratchOf(mT2Zero),
                                      sT2 = scratchOf(mT2First);
  require(sZero.prefill == sPrev.prefill && sZero.decode == sPrev.decode &&
              sT2Zero.prefill == sT2.prefill && sT2Zero.decode == sT2.decode &&
              sFirst.prefill > sZero.prefill && sFirst.decode > sZero.decode,
          "LoopCD scratch accounting did not allocate loopCdRef solely for T >= 3 with First");

  MemoryGovernor gov(backend, backend.capabilities().recommendedMaxWorkingSetBytes, 1, 1,
                     []() -> std::optional<HostMemory> { return HostMemory{64 * kGiB, 64 * kGiB}; }, 0);
  const splash::test::ClaimScope claim(gov, ClaimClass::Floor);
  const auto keyAndNs = [&](const model::LoadedModel &m) {
    const kv::Layout kvLayout = m.targetKvLayout(kv::Format::BFloat16);
    kv::PageStorage kvPages(backend, gov.allocationAdmission(), kvLayout, kvLayout.maximumExtentPages(),
                            kvLayout.maximumExtentPages());
    model::QwenStateStorage states(backend, gov.allocationAdmission(), m.stateLayout(ops::GdnStateFormat::Float32),
                                   nullptr);
    const std::string key = model::stepCostsKey(m, kvPages, states, operators, backend, "test-build");
    const std::string ns = persistentCacheNamespace(
        makeRuntimeCacheIdentity(m.manifestFingerprintSha256, std::string(64, 'b'), "test-build", kvLayout, {}),
        m.descriptor.stateLayout);
    return std::pair{key, ns};
  };
  const auto [keyZero, nsZero] = keyAndNs(mZero);
  const auto [keyNegZero, nsNegZero] = keyAndNs(mNegZero);
  const auto [keyFirst, nsFirst] = keyAndNs(mFirst);
  const auto [keyPrev, nsPrev] = keyAndNs(mPrev);
  const auto [keyOther, nsOther] = keyAndNs(mOther);
  require(keyZero == keyNegZero && nsZero == nsNegZero && keyZero != keyFirst && keyFirst != keyPrev &&
              keyZero != keyPrev && keyFirst != keyOther && nsZero != nsFirst && nsFirst != nsPrev &&
              nsZero != nsPrev && nsFirst != nsOther,
          "LoopCD did not separate persistentCacheNamespace and stepCostsKey across non-zero settings");

  std::vector<uint32_t> prompt(40);
  for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = static_cast<uint32_t>((i * 29 + 7) % 240);
  for (const model::LoadedModel *m : {&mZero, &mFirst, &mPrev, &mT2First}) {
    const auto whole = SyntheticLoopFixture::runPrompt(backend, gov, *m, operators, prompt, 0, 2);
    const auto split = SyntheticLoopFixture::runPrompt(backend, gov, *m, operators, prompt, 16, 2);
    require(whole == split, "LoopCD split prefill + decode diverged from single-command prefill");
  }

  // Cold vs warm prefix-cache determinism at page boundary 32 for T=3 First and Prev.
  for (const model::LoadedModel *m : {&mFirst, &mPrev}) {
    const kv::Layout kvLayout = m->targetKvLayout(kv::Format::BFloat16);
    const uint32_t extent = kvLayout.maximumExtentPages();
    const uint32_t pageCount = ((4u) + extent - 1) / extent * extent;
    const auto makePages = [&] {
      auto p = std::make_unique<kv::PageStorage>(backend, gov.allocationAdmission(), kvLayout, pageCount, extent);
      for (uint32_t e = 0; e < pageCount / extent; ++e)
        require(static_cast<bool>(p->allocateExtent(e)), "could not allocate KV extent for cache restore test");
      return p;
    };
    auto coldPages = makePages(), warmPages = makePages();
    model::QwenStateStorage coldStates(backend, gov.allocationAdmission(),
                                       m->stateLayout(ops::GdnStateFormat::Float32), nullptr);
    model::QwenStateStorage warmStates(backend, gov.allocationAdmission(),
                                       m->stateLayout(ops::GdnStateFormat::Float32), nullptr);
    std::vector<uint32_t> pageTable{0, 1, 2, 3};
    model::RuntimeContext coldCtx{backend, *m, *coldPages, coldStates, operators, nullptr, nullptr, nullptr,
                                  model::VerifyRows::All, {}, {}, {}, 1};
    model::Runtime coldRuntime(coldCtx);
    EngineRequest coldReq;
    coldReq.id = 10;
    coldReq.prompt = prompt;
    coldReq.maxNewTokens = 5;
    coldReq.sampling.temperature = 0.0F;
    coldRuntime.beginColdRequest(coldReq.modelView(), 0);
    const std::array<uint32_t, 1> boundary{32};
    coldRuntime.setDraftContextPlan(coldReq.id, planDraftContext(0, 40, boundary));
    metal::AllocationFailure refusal;
    std::shared_ptr<StateReservation> res = coldRuntime.reserveState(coldReq.id, 32, refusal);
    require(res != nullptr, "cold prefix reservation refused under LoopCD");
    std::vector<StateCapture> captures{{32, std::move(res)}};
    BatchPlan p1Plan{.kind = WorkKind::Prefill, .items = {{coldReq.id, 32, 0}}, .decodeStage = DecodeStage::Regular};
    ModelBatchItem p1Item{coldReq.id, 0, 32, pageTable, 1};
    p1Item.inputTokens = std::span(prompt).first(32);
    p1Item.stateCaptures = captures;
    const auto p1Res = coldRuntime.prefill(p1Plan, std::span(&p1Item, 1));
    require(p1Res.size() == 1 && p1Res[0].failure.empty() && p1Res[0].capturedStates.size() == 1 &&
                p1Res[0].capturedStates[0] != nullptr,
            "cold prefix seal at token 32 failed under LoopCD");
    std::shared_ptr<const CompositeState> cached = p1Res[0].capturedStates[0];
    const auto coldSpans = coldPages->spans(0), warmSpans = warmPages->spans(0);
    require(coldSpans.size() == warmSpans.size(), "KV page span count mismatch");
    for (size_t s = 0; s < coldSpans.size(); ++s) {
      require(coldSpans[s].size() == warmSpans[s].size(), "KV page span size mismatch");
      std::memcpy(warmSpans[s].data(), coldSpans[s].data(), coldSpans[s].size());
    }
    const auto finish = [&](model::Runtime &rt, uint64_t id) {
      BatchPlan p2Plan{.kind = WorkKind::Prefill, .items = {{id, 8, 0}}, .decodeStage = DecodeStage::Regular};
      ModelBatchItem p2Item{id, 32, 8, pageTable, 1};
      p2Item.inputTokens = std::span(prompt).subspan(32);
      const auto p2Res = rt.prefill(p2Plan, std::span(&p2Item, 1));
      require(p2Res.size() == 1 && p2Res[0].failure.empty() && p2Res[0].firstToken.has_value(),
              "suffix prefill failed under LoopCD");
      std::vector<uint32_t> out{*p2Res[0].firstToken};
      uint64_t pos = prompt.size();
      for (int d = 0; d < 2; ++d) {
        BatchPlan dp{.kind = WorkKind::Decode, .items = {{id, 0}}, .decodeStage = DecodeStage::Regular};
        ModelBatchItem di{id, pos, 0, pageTable, 1};
        const auto dr = rt.decode(dp, std::span(&di, 1));
        require(dr.size() == 1 && dr[0].failure.empty(), "decode failed under LoopCD");
        for (uint32_t tok : dr[0].outputTokens) out.push_back(tok);
        pos += dr[0].outputTokens.size();
      }
      return out;
    };
    const auto coldOut = finish(coldRuntime, coldReq.id);
    model::RuntimeContext warmCtx{backend, *m, *warmPages, warmStates, operators, nullptr, nullptr, nullptr,
                                  model::VerifyRows::All, {}, {}, {}, 1};
    model::Runtime warmRuntime(warmCtx);
    EngineRequest warmReq;
    warmReq.id = 20;
    warmReq.prompt = prompt;
    warmReq.maxNewTokens = 5;
    warmReq.sampling.temperature = 0.0F;
    warmRuntime.beginColdRequest(warmReq.modelView(), 0);
    require(!warmRuntime.beginRestore(warmReq.id, 32, cached, true, {}),
            "warm restore unexpectedly requested an async disk read");
    warmRuntime.setDraftContextPlan(warmReq.id, planDraftContext(32, 40, {}));
    const auto warmOut = finish(warmRuntime, warmReq.id);
    require(coldOut == warmOut, "cold vs warm prefix-cache restore diverged under LoopCD");
    coldRuntime.end(coldReq.id);
    warmRuntime.end(warmReq.id);
  }
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      require(argc == 2, "expected metallib path");
      testLoadedVisionIsRequiredOnlyWithVision();
      testPersistentCacheNamespace();
      testArenasArePlannedFromTheFiles(argv[1]);
      testWeightBudgetBeforeLoading(argv[1]);
      testIncompleteModelIsNamed(argv[1]);
      testStateStagingNeedsAStartedTier(argv[1]);
      testImagePatchCapIsBounded(argv[1]);
      testHostMemoryProbeIsRequired(argv[1]);
      testModelBeyondBudgetIsRefusedBeforeLoading(argv[1]);
      testStartupAdmissionIgnoresModelSize(argv[1]);
      testFailedStepIsNamed(argv[1]);
      testACommandOutOfMemoryInAssemblyIsCommandMemory(argv[1]);
      testStartGrowsThroughHostPressure(argv[1]);
      testStartChecksTheReserveWithWhatItServes(argv[1]);
      testYarnRuntime(argv[1]);
      testARestoreAfterTheOtherWarmupsCreatesNothing(argv[1]);
      testALongRequestAfterTheWarmupsCreatesNothing(argv[1]);
      testAReplyCaptureAfterTheWarmupsCreatesNothing(argv[1]);
      testADecodeCapturePastItsCycleWaits(argv[1]);
      testWriteBudgetOnlyWhenSet(argv[1]);
      testStaleCachesGoAtEveryStart(argv[1]);
      testActivationsKeepCachesApart(argv[1]);
      testMadeCacheRootStaysOutOfBackups(argv[1]);
      testAutomaticTierYieldsToTheContext(argv[1]);
      testAutomaticContextIgnoresTheVolume(argv[1]);
      testTheCacheMeasuresItsFilesFolder(argv[1]);
      testRelaunchKeepsTheSpilledContext(argv[1]);
      testAStoreKeepsTheFloorOfTheRunsSpill(argv[1]);
      testAnExplicitRelaunchServesItsFirstContext(argv[1]);
      testTableShareHoldsAPromptsIds(argv[1]);
      testTheTableIgnoresTheHostsSpareMemory(argv[1]);
      testEngineFollowsTheGovernor(argv[1]);
      testThePlanCountsEveryBuffer(argv[1]);
      testDecodeArenaHoldsAStepsPackedRows(argv[1]);
      testDenseRuntimeBoundary(argv[1]);
      testRuntimesOfOtherLanesWarm(argv[1]);
      testAPreparedWidthCreatesNothingWhileServing(argv[1]);
      testANarrowCausalDraftServes(argv[1]);
      testARelaunchKeepsTheLanesNote(argv[1]);
      testSpilledRuntimeBoundary(argv[1]);
      testThePlanCountsTheSpilledKvReadersTables(argv[1]);
      testLoopRankNotDivisibleBy32Prefill(argv[1]);
      testLoopCdCachesCostsAndEndToEnd(argv[1]);
      {
        const test::TemporaryDirectory root("splash-moe");
        const RuntimeResourcesConfig moe = moeConfig(argv[1], root.path());
        testStreamableWeightsAreWhatLoads(moe);
        testAToolsStoreIsItsSize(moe);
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
