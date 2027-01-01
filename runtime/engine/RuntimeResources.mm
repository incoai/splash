#include "engine/RuntimeResources.hpp"
#include "AwakeClock.hpp"
#include "Checked.hpp"
#include "StderrLine.hpp"
#include "Supervision.hpp"
#include "engine/AneFfnModel.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/PagedAttention.h"
#include "model/ExpertStore.hpp"
#include "model/RuntimeArenas.hpp"
#include "model/WeightStore.hpp"
#include "ops/KvSlotFormat.hpp"

#include <array>
#include <chrono>
#include <iomanip>
#include <limits>
#include <optional>
#include <sstream>
#include <utility>

namespace splash::engine {
namespace {

uint8_t hexNibble(char value) {
  if (value >= '0' && value <= '9') {
    return static_cast<uint8_t>(value - '0');
  }
  if (value >= 'a' && value <= 'f') {
    return static_cast<uint8_t>(value - 'a' + 10);
  }
  if (value >= 'A' && value <= 'F') {
    return static_cast<uint8_t>(value - 'A' + 10);
  }
  throw std::invalid_argument("manifest SHA-256 is not hexadecimal");
}

uint64_t mebibytes(uint64_t bytes) noexcept { return bytes / kMiB; }

// Bump on a change to the files, copies, labels or block identities, or a kernel fix of wrong values, not of rounding.
constexpr uint32_t kPersistentCacheFormat = 6;
constexpr auto kProbation = supervision::kProbation;

RuntimeResourcesError planRefusal(const StreamedMemoryResult &result, uint64_t configuredLimitBytes,
                                  uint64_t hardBudgetBytes, const model::StreamableWeights &streamable,
                                  const model::ModelDescriptor &model, uint32_t lanes) {
  std::string floors = "model weights and their arenas" +
                       (lanes > model::ExecutionLimits::defaultLanes
                            ? " of " + std::to_string(lanes) + " lanes (--max-concurrent-requests; fewer take less)"
                            : std::string()) +
                       " with the runtime reserves, one lane's state, the KV runway";
  if (model.hasVision())
    floors += ", the vision tower (--language-only leaves it out)";
  if (streamable.expertBytes || streamable.tableBytes)
    floors += ", the streamed stores at their smallest or at the size --expert-memory or --ple-memory sets";
  if (model.capabilities.sparseKv)
    floors += ", the floors of KV on the SSD cache";
  return RuntimeResourcesError(RuntimeResourceStage::MemoryPlanning,
                               floors + " and any SSD cache state staging require " +
                                   std::to_string(result.requiredBytes) + " bytes but the Metal memory budget is " +
                                   std::to_string(hardBudgetBytes) + " bytes",
                               {},
                               protocol::StartShortfall{.bound = memoryBound(configuredLimitBytes, hardBudgetBytes),
                                                        .requiredBytes = result.requiredBytes,
                                                        .budgetBytes = hardBudgetBytes});
}

// --max-memory only ever lowers this Mac's own budget; the room of the SSD cache bounds a context whose KV spills.
RuntimeResourcesError contextRefusal(uint32_t requestedContextTokens, const EngineMemoryPlan &plan) {
  const EngineMemoryBreakdown &budget = plan.breakdown();
  const std::string held = std::to_string(plan.maximumContextTokens());
  const protocol::ShortfallBound bound = budget.contextBounds.bound() == "disk"
                                             ? protocol::ShortfallBound::Disk
                                             : memoryBound(budget.configuredMemoryLimitBytes, budget.hardBudgetBytes);
  return RuntimeResourcesError(
      RuntimeResourceStage::MemoryPlanning,
      "--max-context " + std::to_string(requestedContextTokens) + " exceeds the " + held + " tokens the model and " +
          (bound == protocol::ShortfallBound::Disk        ? "the SSD cache's room for its KV"
           : bound == protocol::ShortfallBound::MaxMemory ? "--max-memory"
                                                          : "this Mac's memory") +
          " allow; omit it or pass at most " + held,
      budget.describe(),
      protocol::StartShortfall{.bound = bound, .planContextTokens = plan.maximumContextTokens()});
}

// Logs an explicit size that changes nothing: there is nothing to stream, or the size holds all of it.
void reportIgnoredSetting(std::string_view option, const StreamedSetting &setting, uint64_t allBytes,
                          std::string_view modelName, std::string_view what, std::string_view loads) {
  if (setting.mode != StreamedSetting::Mode::Size)
    return;
  if (!allBytes)
    logLine(option, " ignored: ", modelName, " has no ", what, " to stream");
  else if (setting.bytes >= allBytes)
    logLine(option, " ignored: its ", setting.bytes / kMiB, " MiB hold all of the ", what, " (",
            allBytes / kMiB, " MiB), which ", loads);
}

ModelMemoryFootprint weightsBeside(const StreamedMemoryPlan &stores, const model::StreamableWeights &all) {
  const auto expertFloorBytes = static_cast<uint64_t>(stores.expertFloorShare * double(stores.expertBytes));
  return {.targetWeightsBytes = all.loadedBytes - all.draftBytes +
                                (stores.expertBytes ? expertFloorBytes : all.expertBytes) +
                                (stores.tableBytes ? 0 : all.tableBytes),
          .draftWeightsBytes = all.draftBytes,
          .streamedTableBytes = stores.tableBytes,
          .hostHeldBackBytes = stores.expertBytes - expertFloorBytes};
}

uint64_t arenaBytesOf(const model::ModelMemoryPlan &runtime) noexcept {
  return runtime.sharedPrefillPlannedAllocatedBytes + runtime.sharedDecodePlannedAllocatedBytes;
}

model::ModelMemoryPlan plannedRuntime(const RuntimeResourcesConfig &config, const ModelFiles &files,
                                      const ops::ExecutionPlans &operators, uint32_t requestedContextTokens,
                                      uint32_t lanes, model::StreamedParts parts) {
  return model::plannedRuntimeMemory(config.model, files.geometry, operators, config.kvFormat, config.stateFormat,
                                     parts, lanes,
                                     model::ModelMemoryPlan::plannedWithShardedSelection(requestedContextTokens));
}

// The stores were sized beside the arenas planned from the files; the loaded model's must be the same.
void requirePlannedArenas(const model::ModelMemoryPlan &planned, const RuntimeResourcesConfig &config,
                          const model::LoadedModel &loaded, const ops::ExecutionPlans &operators, bool kvSpills) {
  const model::ModelMemoryPlan runtime = model::plannedRuntimeMemory(
      loaded, operators, config.kvFormat, config.stateFormat, model::StreamedParts::loaded(loaded, kvSpills),
      config.lanes, planned.shardedSelection);
  if (arenaBytesOf(planned) != arenaBytesOf(runtime))
    throw std::runtime_error(std::string("the arenas of a runtime whose K/V ") +
                             (kvSpills ? "spills" : "is in memory") + " that the model's files planned, " +
                             std::to_string(arenaBytesOf(planned)) +
                             " bytes, are not those of the model as it loaded, " +
                             std::to_string(arenaBytesOf(runtime)) + " bytes");
}

void reportStreamedStores(const model::LoadedModel &loaded, const model::StreamableWeights &streamable,
                          const StreamedSetting &experts, const StreamedSetting &table) {
  const auto automatic = [](const StreamedSetting &setting, std::string_view option, std::string_view beside) {
    return setting.mode == StreamedSetting::Mode::Auto
               ? std::string(", all that ") + std::string(option) + " auto leaves it beside " + std::string(beside)
               : std::string();
  };
  if (const model::SparseRowStore *store = loaded.streamedTable()) {
    const model::SparseRowStats stats = store->stats();
    logLine("Table ", stats.table, " streams from its file: ", stats.tableBytes / kMiB,
            " MiB stay on the SSD; row cache of ", stats.cacheCapacityRows, " rows in ",
            store->committedBytes() / kMiB, " MiB",
            table.mode == StreamedSetting::Mode::Auto && store->committedBytes() == streamable.tableShareBytes
                ? ", the most --ple-memory auto takes"
                : automatic(table, "--ple-memory", "the floors and the KV kept resident"),
            "; ", model::kSsdReaders, " readers.");
  } else if (streamable.tableBytes && table.mode == StreamedSetting::Mode::Auto) {
    logLine("The ", streamable.tableName, " loads with the weights: memory holds its ", streamable.tableBytes / kMiB,
            " MiB (--ple-memory auto).");
  }
  if (const model::ExpertStore *store = loaded.expertStore()) {
    const model::ExpertStoreStats stats = store->stats();
    const bool sized = experts.mode == StreamedSetting::Mode::Size;
    // A set size is rounded to whole slots and chunks, and all of it is the store's floor.
    const std::string size =
        sized ? ", the " + std::to_string(experts.bytes / kMiB) + " MiB --expert-memory sets" +
                    ((stats.capBytes - stats.loanBytes) / kMiB != experts.bytes / kMiB ? " in whole slots and chunks"
                                                                                       : "")
              : automatic(experts, "--expert-memory", "the floors and the KV kept resident");
    const std::string floor = std::to_string(stats.floorBytes / kMiB) + " MiB";
    const std::string shrinks =
        stats.floorBytes < stats.capBytes
            ? std::string("; it starts at its floor and grows toward its cap as memory allows") +
                  (stats.lent ? ", into what the plan keeps for long requests while none needs it" : "") +
                  "; while memory is short it gives chunks back down to its floor, " + floor
            : "; it gives none back, its floor, " + floor + ", being all of it";
    const std::string loan =
        stats.loanBytes
            ? "; until an image comes " + std::to_string(stats.loanBytes / kMiB) + " MiB of them are the vision tower's"
            : "";
    logLine("Routed experts stream from their files: ", stats.slots, " slots for ", stats.experts, " experts (",
            stats.slots * 100 / std::max<uint64_t>(stats.experts, 1), "%) in ", stats.arenaBytes / kMiB,
            " MiB, a store of ", stats.capBytes / kMiB, " MiB in ", stats.capChunks, " chunks", size, shrinks, loan,
            ".");
  } else if (streamable.expertBytes && experts.mode == StreamedSetting::Mode::Auto) {
    logLine("Routed experts load with their layers: memory holds their ", streamable.expertBytes / kMiB,
            " MiB (--expert-memory auto).");
  }
}

// Without a draft a lane's rows are its anchor and its host chain, whole where no cost line prices them.
void reportVerifyRows(model::VerifyRows rows, bool streamed, bool drafts) {
  if (!drafts && !streamed)
    logLine("Decode cycles verify every row of the host chains.");
  else if (rows == model::VerifyRows::All)
    logLine("Decode cycles verify up to eight rows a request (--verify-rows all).");
  else
    logLine("Decode cycles verify the rows ",
            streamed ? "their cost line's floor passes" : "of the step their measured costs choose",
            " (--verify-rows auto): greedy and seeded outputs can differ from run to run.");
}

// What lanes past the default cost: larger or streamed stores, else a context shorter than that of `fewer` lanes.
void reportLanesPastDefault(EngineMemoryPlan &plan, const std::optional<EngineMemoryPlan> &fewer,
                            const StreamedMemoryPlan &stores, const StreamedMemoryPlan &fewerStores,
                            std::string_view tableName, uint32_t lanes, uint32_t served) {
  const auto storeCosts = [&](std::string_view part, uint64_t StreamedMemoryPlan::*bytes) {
    const uint64_t these = stores.*bytes, those = fewerStores.*bytes;
    if (these != those)
      logLine("A concurrency limit of ", lanes, " (--max-concurrent-requests) streams the ", part, " through ",
              gibibytes(these), "; ", model::ExecutionLimits::defaultLanes, " would ",
              those ? "stream it through " + gibibytes(those) : std::string("load it whole"), ".");
    return these != those;
  };
  const bool expertsCost = storeCosts("routed experts", &StreamedMemoryPlan::expertBytes);
  const bool tableCosts = storeCosts(tableName, &StreamedMemoryPlan::tableBytes);
  if (!expertsCost && !tableCosts && fewer)
    if (const uint32_t more = plan.compareDefaultLanes(*fewer, served))
      logLine("A concurrency limit of ", lanes, " (--max-concurrent-requests) leaves ", served,
              " tokens of context; ", model::ExecutionLimits::defaultLanes, " would leave ", more, ".");
}

// Only where memory runs fewer requests at once than there are lanes.
void reportConcurrentRequests(const EngineMemoryBreakdown &budget, uint32_t served, const model::ExpertStore *store,
                              const model::CompositeStateLayout &states) {
  const uint32_t lanes = budget.maximumBatchWidth, requests = budget.concurrentRequests;
  std::string typical, lighter;
  bool typicalFewer = false;
  for (size_t i = 0; i < kTypicalContextTokens.size(); ++i)
    if (const uint32_t fit = budget.typicalRequests[i]) {
      typical += (typical.empty() ? "" : ", ") + std::to_string(fit) + " at " +
                 std::to_string(kTypicalContextTokens[i] / 1024) + "K";
      typicalFewer |= fit < lanes;
    }
  if (requests >= lanes && !typicalFewer)
    return;
  if (!typical.empty())
    logLine("Memory runs requests at once by their context: ", typical, " tokens, of the ", lanes,
            " lanes (--max-concurrent-requests)", typicalFewer ? "; further requests wait for a lane's memory." : ".");
  if (states.target.layers && states.target.format == ops::GdnStateFormat::Float32) {
    model::CompositeStateLayout bf16 = states;
    bf16.target.format = ops::GdnStateFormat::BFloat16;
    lighter = "--state-format bf16 (a lane's state " + std::to_string(mebibytes(bf16.laneBytes())) + " MiB, not " +
              std::to_string(mebibytes(states.laneBytes())) + ")";
  }
  if (budget.visionWeightsBytes)
    lighter += (lighter.empty() ? "" : ", or ") + std::string("--language-only (the vision tower's ") +
               std::to_string(mebibytes(budget.visionWeightsBytes)) + " MiB)";
  if (!lighter.empty())
    logLine("States and KV take more of the memory with ", lighter, ".");
  if (requests >= lanes)
    return;
  std::vector<std::string> remedies;
  if (store) {
    const model::ExpertStoreStats stats = store->stats();
    if (stats.chargedBytes > budget.moreRequestsBytes)
      remedies.push_back("--expert-memory " + std::to_string((stats.chargedBytes - budget.moreRequestsBytes) / kMiB) +
                         "M or less (its store holds " + std::to_string(stats.chargedBytes / kMiB) + " MiB)");
  } else if (budget.configuredMemoryLimitBytes) {
    const uint64_t asked = budget.hardBudgetBytes + budget.moreRequestsBytes;
    if (EngineMemoryPolicy::hardBudgetBytes(budget.recommendedWorkingSetBytes, asked, budget.physicalMemoryBytes) ==
        asked)
      remedies.push_back("--max-memory " + std::to_string((asked + kMiB - 1) / kMiB) + "M or more");
  }
  if (budget.moreRequestsContextTokens)
    remedies.push_back("--max-context " + std::to_string(budget.moreRequestsContextTokens) + " or less");
  std::string more;
  for (size_t index = 0; index < remedies.size(); ++index)
    more += (index ? ", or " : "") + remedies[index];
  logLine("Beside one request of the whole ", served, "-token context, memory runs ", requests,
          requests == 1 ? " request at a time" : " requests at once", ": the plan's ",
          mebibytes(budget.dynamicBudgetBytes), " MiB for states and KV hold its KV and ", requests,
          requests == 1 ? " lane's state" : " lanes' states", " of ", mebibytes(budget.laneStateBytes),
          " MiB, and further requests wait for a lane's memory", more.empty() ? "" : "; " + std::to_string(requests + 1),
          more.empty() ? "" : " at once take " + more, ".");
}

std::string spillOffReason(const model::ModelDescriptor &model, const kv::Layout &layout,
                           const KvSpillPlan &spill, bool tierWritable) {
  if (spill.enabled)
    return {};
  if (!model.capabilities.sparseKv)
    return "its attention is dense";
  if (!layout.spillable())
    return "its KV layout cannot keep a page's index alone";
  if (!tierWritable)
    return "the SSD cache is off";
  return "the floors of KV on the SSD cache do not fit beside the model";
}

void reportSpill(const model::ModelDescriptor &model, const EngineMemoryBreakdown &budget,
                 std::string_view offReason, uint64_t activeLimitBytes) {
  if (!model.capabilities.sparseKv)
    return;
  const ContextBounds &bounds = budget.contextBounds;
  const KvSpillPlan &spill = budget.kvSpill;
  if (!spill.enabled) {
    logLine("Long requests keep their KV in memory, ", offReason, ": ", bounds.maximum(), " tokens of context.");
    return;
  }
  logLine("Long requests keep their KV on the SSD cache: ", bounds.maximum(), " tokens of context (bound: ",
          bounds.bound(), "; window ", bounds.window, ", resident ", bounds.resident, ", spilled ", bounds.spilled,
          ", disk ", bounds.disk, "); hot block cache ", spill.hotTargetBytes / kMiB, " MiB (floor ",
          spill.hotFloorBytes / kMiB, " MiB); history staging in ", spill.stagingBuffers,
          " buffers; SSD room for active KV ", gibibytes(activeLimitBytes), ".");
}

// Names the model: a missing or unreadable part fails the same way at every start, so it is never retried.
std::string weightRefusal(const model::ModelDescriptor &model, const model::WeightStoreError &error) {
  return model.name + " cannot load: " + error.what();
}

std::array<uint8_t, 32> parseSha256(std::string_view value) {
  if (value.size() != 64) {
    throw std::invalid_argument(
        "manifest SHA-256 must contain exactly 64 hex characters");
  }
  std::array<uint8_t, 32> result{};
  for (size_t index = 0; index < result.size(); ++index) {
    result[index] = static_cast<uint8_t>((hexNibble(value[index * 2]) << 4) |
                                         hexNibble(value[index * 2 + 1]));
  }
  return result;
}

protocol::StartFailureKind stageFailureKind(RuntimeResourceStage stage) noexcept {
  using Kind = protocol::StartFailureKind;
  switch (stage) {
  case RuntimeResourceStage::Configuration:
    return Kind::Configuration;
  case RuntimeResourceStage::CapabilityValidation:
    return Kind::Device;
  case RuntimeResourceStage::ModelLoading:
    return Kind::Model;
  case RuntimeResourceStage::MemoryPlanning:
    return Kind::MemoryBudget;
  case RuntimeResourceStage::BackendCreation:
  case RuntimeResourceStage::StorageAllocation:
    return Kind::Internal;
  }
  return Kind::Internal;
}

} // namespace

std::string startMemoryRefusal(std::string_view why) {
  return "not enough free memory to start (" + std::string(why) +
         "): close other applications for the best performance, or pass --max-memory to limit Splash's memory";
}

void requireLoadedModel(const model::LoadedModel &loaded) {
  if (!loaded.targetActualAllocatedBytes() ||
      (loaded.descriptor.draft.present() && !loaded.draft.actualAllocatedBytes) ||
      (loaded.descriptor.hasVision() && !loaded.vision.actualAllocatedBytes) ||
      loaded.manifestFingerprintSha256.empty() ||
      loaded.targetManifestFingerprint().empty()) {
    throw std::invalid_argument(
        "loaded model has incomplete allocation accounting");
  }
}

std::string_view runtimeResourceStageName(RuntimeResourceStage stage) {
  switch (stage) {
  case RuntimeResourceStage::Configuration:
    return "configuration";
  case RuntimeResourceStage::BackendCreation:
    return "backend_creation";
  case RuntimeResourceStage::CapabilityValidation:
    return "capability_validation";
  case RuntimeResourceStage::ModelLoading:
    return "model_loading";
  case RuntimeResourceStage::MemoryPlanning:
    return "memory_planning";
  case RuntimeResourceStage::StorageAllocation:
    return "storage_allocation";
  }
  return "unknown";
}

RuntimeCacheIdentity makeRuntimeCacheIdentity(std::string_view combinedManifestSha256,
                                              std::string_view targetManifestSha256, std::string_view buildId,
                                              kv::Layout targetKvLayout, model::RopeScaling ropeScaling) {
  if (buildId.empty()) {
    throw std::invalid_argument("runtime build id is required");
  }
  if (!targetKvLayout.valid()) {
    throw std::invalid_argument("runtime target KV layout is invalid");
  }
  // Parsing rejects a malformed digest before the KV pool and the cache are built.
  RuntimeCacheIdentity result;
  result.modelLayoutSha256 = model::digestHex(parseSha256(combinedManifestSha256));
  result.buildId = buildId;
  result.kvLayout = targetKvLayout;
  result.ropeScaling = ropeScaling;
  result.targetModelSha256 = model::digestHex(parseSha256(targetManifestSha256));
  return result;
}

std::string persistentCacheNamespace(const RuntimeCacheIdentity &identity,
                                     const model::CompositeStateLayout &states) {
  const kv::Layout &kv = identity.kvLayout;
  const model::GdnStateLayout &gdn = states.target;
  const model::DraftStateLayout &draft = states.draft;
  std::ostringstream canonical;
  canonical << "splash-persistent-cache-v" << kPersistentCacheFormat << '\n'
            << identity.modelLayoutSha256 << '\n'
            << "kv " << kv::kPageTokens << ' ' << kv.attentionLayers << ' ' << kv.kvHeads << ' '
            << kv.headDimension << ' ' << kv::formatName(kv.format)
            // Dimension-major values are not named, so dense layouts keep the caches they wrote.
            << (kv.valuesTokenMajor ? " values-token-major" : "") << (kv.inBlocks() ? " in-blocks" : "");
  // Change this line when a block's key is pooled, normalized or rotated differently.
  if (kv.indexDimension)
    canonical << " index " << kv.indexDimension << ' ' << kv.indexName() << ' ' << kv.indexTokens;
  if (kv.windowedLayers)
    canonical << " window " << kv.windowTokens << " layers 0x" << std::hex << kv.windowedLayers << std::dec;
  canonical << KvPageTier::slotFormatToken(kv) << '\n'
            << "gdn " << gdn.layers << ' ' << gdn.convolutionHistory << ' '
            << gdn.convolutionChannels << ' ' << gdn.recurrentGroups << ' ' << gdn.recurrentRows
            << ' ' << gdn.recurrentColumns
            // Cached states hold codes whatever the running format, or that format itself (--cached-states exact).
            << (!gdn.layers        ? ""
                : gdn.cachedCodes ? " codes int8 block " + std::to_string(SPLASH_STATE_CODEC_BLOCK) + " bf16"
                                  : " exact " + std::string(ops::formatName(gdn.format)));
  // A model family's own state after its recurrent layers.
  if (gdn.auxiliaryBytes) canonical << " auxiliary " << gdn.auxiliaryBytes;
  canonical << '\n'
            << "draft " << draft.layers << ' ' << draft.kvHeads << ' ' << draft.headDimension << ' '
            << SPLASH_DRAFT_SLIDING_WINDOW << '\n'
            << "context " << draft.contextWidth << " q4 " << SPLASH_DRAFT_CONTEXT_GROUP << '\n';
  // Left out without YaRN, so existing caches stay valid. All digits, so that no two factors share a namespace.
  if (const model::RopeScaling &rope = identity.ropeScaling; rope.yarn())
    canonical << "rope yarn " << std::setprecision(std::numeric_limits<double>::max_digits10) << rope.factor
              << ' ' << rope.originalContextTokens << '\n';
  // Left out for auto, too. bf16 activations compute other pages and states.
  if (identity.activations == ops::Int8Activations::Off) canonical << "activations bf16\n";
  // Left out while the Neural Engine may take its int8 share of a prompt.
  if (identity.aneOff) canonical << "ane off\n";
  return model::weightDigest(canonical.str()).substr(0, CacheDirectory::kNamespaceDigits);
}

protocol::StartFailureKind startFailureKind(const std::exception &error) noexcept {
  using Kind = protocol::StartFailureKind;
  if (const auto *refused = dynamic_cast<const metal::MetalAllocationError *>(&error))
    switch (refused->failure()) {
    case metal::AllocationFailure::HostPressure:
      return Kind::HostMemory;
    case metal::AllocationFailure::EngineBudget:
      return Kind::MemoryBudget;
    case metal::AllocationFailure::DriverRejected:
      return Kind::DriverAllocation;
    case metal::AllocationFailure::None:
      return Kind::Internal;
    }
  const auto *command = dynamic_cast<const metal::MetalBackendError *>(&error);
  return command && command->outOfMemory() ? Kind::CommandMemory : Kind::Internal;
}

RuntimeResourcesError::RuntimeResourcesError(RuntimeResourceStage stage, std::string message,
                                             std::string budgetDescription,
                                             std::optional<protocol::StartShortfall> shortfall)
    : std::runtime_error(std::move(message)), stage_(stage),
      kind_(shortfall && shortfall->planContextTokens ? protocol::StartFailureKind::ContextBudget
                                                      : stageFailureKind(stage)),
      budgetDescription_(std::move(budgetDescription)), shortfall_(std::move(shortfall)) {}

RuntimeResourcesError::RuntimeResourcesError(RuntimeResourceStage stage, const std::exception &error,
                                             std::string budgetDescription)
    : RuntimeResourcesError(stage, error.what(), std::move(budgetDescription)) {
  if (dynamic_cast<const metal::MetalBackendError *>(&error))
    kind_ = startFailureKind(error);
}

RuntimeResources::RuntimeResources(const RuntimeResourcesConfig &config, std::unique_ptr<metal::MetalBackend> backend,
                                   std::shared_ptr<model::SsdReaders> readers, model::LoadedModel model,
                                   ops::ExecutionPlans operators, const EngineMemoryPlan &memoryPlan,
                                   RuntimeCacheIdentity cacheIdentity, const model::CompositeStateLayout &states,
                                   DiskTier disk, std::unique_ptr<MemoryGovernor> memoryGovernor, ClaimId startClaim,
                                   std::unique_ptr<MemoryGovernor::Scope> startScope, AneFfnStart aneFfn)
    : persistentCache_(std::move(disk.persistent)), backend_(std::move(backend)), readers_(std::move(readers)),
      model_(std::move(model)), operators_(std::move(operators)), memoryPlan_(memoryPlan),
      cacheIdentity_(std::move(cacheIdentity)), memoryGovernor_(std::move(memoryGovernor)), startClaim_(startClaim),
      startScope_(std::move(startScope)), diskSpace_(std::move(disk.space)), aneFfn_(std::move(aneFfn.split)),
      releasableMemory_(model_.images.get(), model_.expertStore(),
                        ReleasableMemory::Split{[this] { return aneFfn_ && aneFfn_->release(); },
                                                [this] {
                                                  if (aneFfn_) aneFfn_->restore();
                                                }}),
      aneFfnOutcome_(aneFfn.outcome), kvFormat_(config.kvFormat), buildId_(config.buildId),
      cancelled_(config.cancelled), spillAlways_(config.kvSpillAlways), verifyRows_(config.verifyRows) {
  const EngineMemoryBreakdown &budget = memoryPlan_.breakdown();
  const KvSpillPlan &spill = budget.kvSpill;
  const kv::Layout &kvLayout = cacheIdentity_.kvLayout;
  const kv::SlotFormat kvFormat(kvLayout);
  const metal::AllocationAdmission admission = memoryGovernor_->allocationAdmission();
  // For every extent the hard budget could hold, of the smallest pages: the governor limits the pool, not the ids.
  const uint64_t idExtentBytes =
      spill.enabled ? uint64_t{budget.kvExtentPages} * budget.kvIndexPageBytes : budget.kvExtentBytes;
  const uint64_t poolExtents = std::min<uint64_t>((budget.hardBudgetBytes + idExtentBytes - 1) / idExtentBytes,
                                                  std::numeric_limits<uint32_t>::max() / budget.kvExtentPages);
  kvPages_ = std::make_unique<kv::PageStorage>(*backend_, admission, kvLayout,
                                               static_cast<uint32_t>(poolExtents * budget.kvExtentPages),
                                               budget.kvExtentPages);
  kvPool_ = std::make_unique<KvPool>(
      *kvPages_,
      model::ExecutionLimits::runwayPages(budget.kvExtentPages, budget.maximumBatchWidth, kvLayout.blockPages()));
  stateStorage_ = std::make_unique<model::QwenStateStorage>(*backend_, admission, states, disk.states);
  if (!disk.kv.empty())
    kvTier_ = std::make_unique<KvPageTier>(*kvPages_, kvFormat, disk.kv, readers_);
  std::optional<CacheSpillPolicy> spillPolicy;
  if (spill.enabled)
    spillPolicy = CacheSpillPolicy{
        .densePages = spill.densePages, .windowPages = spill.windowPages, .always = config.kvSpillAlways};
  std::optional<CacheWindowPolicy> windowPolicy;
  if (kvLayout.windowedLayers)
    windowPolicy = CacheWindowPolicy{.windowPages = kvLayout.windowPages(), .unitPages = kvLayout.windowUnitPages()};
  cache_ = std::make_unique<engine::Cache>(*kvPool_, kvTier_.get(), disk.budget, spillPolicy, windowPolicy);
  cache_->sparseHistory(config.cacheHistorySpacingTokens);
  if (DiskSpace *space = diskSpace_.get())
    cache_->setDiskMeasure([space] { space->measure(); }, [space] { return space->fullReportWaits(); });
  cache_->setDiskOff(std::move(disk.offReason));
  cache_->setPlainDeleted(disk.plainDeletedBytes);
  // A lane's first conversion at the memory wall lands there. No claim and no idle release takes it.
  if (spill.enabled)
    if (const metal::AllocationResult runway = kvPool_->fillRunway(kv::PageForm::Index); !runway)
      throw metal::MetalAllocationError("the KV pool's Index runway was refused", runway.failure);
  MemoryLedger &ledger = memoryGovernor_->ledger();
  ledger.addAccount("kv", [pages = kvPages_.get()] { return pages->actualAllocatedBytes(); });
  ledger.addAccount("states", [states = stateStorage_.get()] { return states->actualAllocatedBytes(); });
  if (spill.enabled) {
    blockCache_ = std::make_unique<model::KvBlockCache>(
        *backend_, admission, kvLayout, budget.kvExtentPages,
        model::KvBlockCacheOptions{.shape = *config.model.capabilities.sparseKv,
                                   .targetBytes = spill.hotTargetBytes,
                                   .readers = readers_,
                                   .format = kvFormat,
                                   .lanes = budget.maximumBatchWidth});
    historyStream_ = std::make_unique<model::KvHistoryStream>(*backend_, admission, kvLayout, budget.kvExtentPages,
                                                              readers_, kvFormat, spill.stagingBuffers);
  }

  if (stateStorage_->actualAllocatedBytes() != 0)
    throw std::runtime_error("lane state was allocated eagerly");
  const metal::MetalMemoryStats memory = backend_->memoryStats();
  if (!backend_->healthy())
    throw std::runtime_error("Metal backend became unhealthy during resource allocation: " +
                             backend_->unhealthyReason());
  if (memory.allocatedBytes > budget.hardBudgetBytes || memory.deviceCurrentAllocatedBytes > budget.hardBudgetBytes)
    throw std::runtime_error("base Metal allocation exceeds immutable hard budget");
  memoryGovernor_->setUnheld([this] { return model_.unheldVisionBytes(); });
  if (aneFfn.outcome.kind == AneFfnOutcome::Kind::Pending) aneFfnPending_ = std::move(aneFfn);
}

void RuntimeResources::finishAneFfn(double prefillMilliseconds, model::RuntimeModel &runtime) {
  if (!aneFfnPending_) throw std::logic_error("the Neural Engine split was not left to set up");
  AneFfnTiming timing;
  timing.cancelled = cancelled_;
  timing.buffers = [&runtime](const AneFfnTiming::Use &use) { runtime.withPrefillFfn(use); };
  AneFfnFinished finished =
      engine::finishAneFfn(aneFfnModel(*backend_, model_, operators_, kvFormat_, buildId_, std::move(timing)),
                           *aneFfnPending_, prefillMilliseconds, cancelled_);
  aneFfnPending_.reset();
  aneFfn_ = std::move(finished.split);
  aneFfnOutcome_ = std::move(finished.outcome);
  runtime.setAneFfn(aneFfn_.get());
}

ModelFiles readModelFiles(metal::MetalBackend &backend, const RuntimeResourcesConfig &config,
                          const ops::ExecutionPlans &operators, const std::shared_ptr<model::SsdReaders> &readers) {
  ModelFiles files;
  // A table set off is among the images that load, so its streaming is never planned.
  files.weights = model::streamableWeights(config.modelRoot, config.model,
                                           {.streamExperts = true,
                                            .streamTable = config.pleMemory.mode != StreamedSetting::Mode::Off,
                                            .weights = config.weights});
  if (files.weights.tableStreamsOnly && config.pleMemory.mode == StreamedSetting::Mode::Off)
    throw RuntimeResourcesError(RuntimeResourceStage::Configuration, "--ple-memory off: the table only streams");
  // A table that may stream goes through its smallest row cache here.
  files.target = model::plannedTarget(
      backend, config.modelRoot, config.model,
      {.streamedTableBytes = files.weights.tableBytes ? files.weights.tableMinimumBytes : 0,
       .readers = readers,
       .weights = config.weights,
       .verifyRows = config.verifyRows,
       .lanes = config.lanes});
  files.geometry = model::targetGeometry(files.target, &operators);
  files.weights.loadedBytes += files.geometry.headNormBytes;
  return files;
}

StreamedMemoryInputs streamedMemoryInputs(const RuntimeResourcesConfig &config, const ModelFiles &files,
                                          const DeviceCapabilities &device, const ops::ExecutionPlans &operators,
                                          uint32_t requestedContextTokens, uint32_t lanes) {
  const model::StreamableWeights &weights = files.weights;
  const model::ModelCapabilities &capabilities = config.model.capabilities;
  const kv::Layout kvLayout = config.model.kvLayout(config.kvFormat);
  model::CompositeStateLayout states = config.model.stateLayout;
  states.target.format = config.stateFormat;
  states.target.cachedCodes = !config.exactCachedStates;
  StreamedMemoryInputs inputs{
      .hardBudgetBytes = EngineMemoryPolicy::hardBudgetBytes(device.recommendedMaxWorkingSetBytes,
                                                             config.maximumMemoryBytes, device.physicalMemoryBytes),
      .fixedBytes = weights.loadedBytes + model::kPipelineReserveBytes + model::kRuntimeOverheadReserveBytes,
      .laneStateBytes = states.laneBytes(),
      .kvLayout = kvLayout,
      .windowTokens = capabilities.maximumContextTokens,
      .requestedContextTokens = requestedContextTokens,
      .relaunchContextTokens = config.relaunchContext,
      .experts = {weights.expertBytes, weights.expertMinimumBytes, config.expertMemory, weights.expertWholeStoreBytes},
      .table = {weights.tableBytes, weights.tableMinimumBytes, config.pleMemory, weights.tableBytes,
                weights.tableStreamsOnly},
      .tableLoads = weights.tableLoads,
      .tableShareBytes = weights.tableShareBytes,
      .hotCacheBytes = config.sparseKvMemory,
      .sparseKv = capabilities.sparseKv,
      .stateSlotBytes = model::SlotFile::slotBytesFor(states.cachedBytes()),
      .cachedStateBytes = states.cachedBytes(),
      .groupPages = model::kPrefillGroupChunks * model::ExecutionLimits::prefillTokenBudget / kv::kPageTokens,
      .lanes = lanes};
  const kv::SlotFormat kvFormat(kvLayout);
  for (const kv::Component part : kv::kAllComponents)
    if (kvLayout.components() & kv::componentBit(part))
      inputs.kvSlotBytes += model::SlotFile::slotBytesFor(kvFormat.payloadBytes(part));
  for (const bool experts : {false, true})
    for (const bool table : {false, true}) {
      model::StreamedParts parts{.experts = experts && weights.expertBytes,
                                 .tableRowBytes = table ? weights.tableRowBytes : 0};
      const auto arenas = [&] {
        return arenaBytesOf(plannedRuntime(config, files, operators, requestedContextTokens, lanes, parts));
      };
      inputs.arenaBytes[experts][table] = arenas();
      parts.kv = capabilities.sparseKv && kvLayout.spillable();
      inputs.spillArenaBytes[experts][table] = arenas();
    }
  return inputs;
}

std::unique_ptr<RuntimeResources>
RuntimeResources::create(const RuntimeResourcesConfig &config,
                         uint32_t requestedContextTokens) {
  if (config.metallibPath.empty() || config.modelRoot.empty() ||
      !kv::validFormat(config.kvFormat) || !ops::validFormat(config.stateFormat) ||
      !config.model.valid() || !config.hostMemory || !config.diskVolume ||
      config.buildId.empty() || !config.maximumImagePatches ||
      config.maximumImagePatches % 4 ||
      config.maximumImagePatches > ops::kMaximumImagePatches) {
    throw RuntimeResourcesError(
        RuntimeResourceStage::Configuration,
        "metallib path, model root, a valid model layout, KV and state format, "
        "host memory and volume probes, build id and a merge-aligned image "
        "patch limit no larger than the protocol's are required");
  }
  if (const std::optional<std::string> refusal = model::kvFormatRefusal(config.model, config.kvFormat))
    throw RuntimeResourcesError(RuntimeResourceStage::Configuration, *refusal);
  if (const std::optional<std::string> refusal = model::lanesRefusal(config.model, config.lanes))
    throw RuntimeResourcesError(RuntimeResourceStage::Configuration, *refusal);
  std::unique_ptr<metal::MetalBackend> backend;
  try {
    backend = std::make_unique<metal::MetalBackend>(config.metallibPath.string(),
                                                    config.idleReleaseSeconds);
  } catch (const std::exception &error) {
    throw RuntimeResourcesError(RuntimeResourceStage::BackendCreation, error);
  }

  const DeviceCapabilities &device = backend->capabilities();
  if (auto error = device.validationError()) {
    throw RuntimeResourcesError(RuntimeResourceStage::CapabilityValidation,
                                *error);
  }

  const auto admitMetalOperation = [cancelled = config.cancelled, pressure = config.memoryPressure,
                                    hostMemory = config.hostMemory,
                                    reserveBytes = EngineMemoryPolicy::hostAvailableReserveBytes(
                                        device.physicalMemoryBytes)](uint64_t bytes = 0) {
    if (cancelled && cancelled())
      throw metal::MetalBackendError("startup cancelled");
    if (const std::optional<std::string> why = hostShortfall(
            hostMemory(), reserveBytes, pressure ? pressure() : MemoryPressure::Normal, bytes))
      throw metal::MetalAllocationError(startMemoryRefusal(*why), metal::AllocationFailure::HostPressure);
  };
  backend->setOperationGuard(admitMetalOperation);
  // Kept after startup: a synchronous command wait gives up when the process shuts down.
  backend->setWaitInterrupt(config.cancelled);
  model::CompositeStateLayout stateLayout = config.model.stateLayout;
  stateLayout.target.format = config.stateFormat;
  stateLayout.target.cachedCodes = !config.exactCachedStates;
  const uint64_t stateBytes = stateLayout.cachedBytes();
  const uint64_t diskQuotaBytes = config.cacheDisk.automatic ? kAutomaticCacheDiskBytes : config.cacheDisk.bytes;
  const uint64_t cacheDiskBytes =
      diskQuotaBytes - (config.persistentCacheKey.empty() ? 0 : std::min(diskQuotaBytes, CacheDirectory::kRepliesBytes));
  // One staging buffer for the tier's state writes, charged beside the weights and set aside before KV is sized.
  uint64_t stateStagingBytes = 0;
  std::string diskOffReason;
  const auto diskOff = [&](std::string_view reason) {
    logLine("SSD cache off: ", reason, "; no state staging is set aside.");
    diskOffReason = reason;
    stateStagingBytes = 0;
  };
  // Without room for a state, KV on disk restores no prefix, so the tier stays off. Only a spilling plan depends on it.
  if (cacheDiskBytes >= model::SlotFile::slotBytesFor(stateBytes))
    stateStagingBytes = stateBytes;
  else if (diskQuotaBytes)
    diskOff("its quota holds no state of " + std::to_string(mebibytes(stateBytes)) + " MiB");
  // Declared before the model and the tier, which read on it, so that it is destroyed after them.
  auto readers = std::make_shared<model::SsdReaders>(model::kSsdReaders);

  const kv::Layout kvLayout = config.model.kvLayout(config.kvFormat);
  const bool kvMaySpill = config.model.capabilities.sparseKv && kvLayout.spillable();
  // Once the files open the room can only be lower, so the floors the stores were sized beside only shrink.
  uint64_t activeLimitBytes = kvMaySpill ? activeRoomBytes(config, cacheDiskBytes) : cacheDiskBytes;
  bool kvFileOpen = true;
  ops::ExecutionPlans operators(device, config.model.activations(config.int8Activations));

  // The files give the weights and the arenas before anything loads: it loads once, with its stores.
  ModelFiles files;
  StreamedMemoryInputs inputs;
  const auto inputsOf = [&](uint32_t lanes) {
    return streamedMemoryInputs(config, files, device, operators, requestedContextTokens, lanes);
  };
  const auto runtimeWith = [&](const StreamedMemoryPlan &stores, uint32_t lanes, bool kvSpills) {
    return plannedRuntime(config, files, operators, requestedContextTokens, lanes,
                          {.experts = stores.expertBytes != 0,
                           .tableRowBytes = stores.tableBytes ? files.weights.tableRowBytes : 0,
                           .kv = kvSpills});
  };
  const auto streamedPlan = [&](StreamedMemoryInputs in, uint64_t stagingBytes, uint64_t aneFfnBytes) {
    in.fixedBytes += stagingBytes + aneFfnBytes;
    in.tierWritable = stagingBytes && kvFileOpen;
    in.activeLimitBytes = activeLimitBytes;
    return planStreamedMemory(in);
  };
  const uint32_t asked = config.relaunchContext ? config.relaunchContext : requestedContextTokens;
  // The engine's plan beside the stores as they were sized: the context and KV never rest on what one may give back.
  const auto planWith = [&](const StreamedMemoryPlan &stores, const ModelMemoryFootprint &weights,
                            StreamedMemoryInputs in, uint64_t stagingBytes, uint64_t aneFfnBytes) {
    const auto sized = [](uint64_t storeBytes) {
      return storeBytes ? StreamedSetting{StreamedSetting::Mode::Loaded, storeBytes}
                        : StreamedSetting{StreamedSetting::Mode::Off, 0};
    };
    in.experts.setting = sized(stores.expertBytes);
    in.table.setting = sized(stores.tableBytes);
    const StreamedMemoryResult streamed = streamedPlan(in, stagingBytes, aneFfnBytes);
    ModelMemoryFootprint footprint = weights;
    footprint.runtime = runtimeWith(stores, in.lanes, streamed.plan && streamed.plan->spill.enabled);
    footprint.stateStagingBytes = stagingBytes;
    footprint.aneFfnBytes = aneFfnBytes;
    footprint.cachedStatesBytes = stores.cachedStatesBytes;
    footprint.restoreStateBytes = stateBytes;
    // A lane's command writes a group where experts stream. The profile takes --max-context, not a relaunch's.
    ModelMemoryProfile modelProfile{
        config.model.name, config.model.capabilities.maximumContextTokens, kvLayout, footprint, config.stateFormat,
        streamed.plan ? streamed.plan->spill : KvSpillPlan{}, stores.expertBytes ? in.groupPages : 0,
        requestedContextTokens};
    EngineMemoryPlanResult result = evaluateEngineMemoryPlan(device, modelProfile, config.maximumMemoryBytes);
    while (result.plan && modelProfile.footprint.runtime.holdShardedSelection(asked, result.plan->maximumContextTokens()))
      result = evaluateEngineMemoryPlan(device, modelProfile, config.maximumMemoryBytes);
    // A context asked for and the requests that run at once come before the scratch of joined experts.
    if (result.plan && modelProfile.footprint.runtime.joinExperts(result.plan->breakdown().dynamicBudgetBytes))
      if (EngineMemoryPlanResult joined = evaluateEngineMemoryPlan(device, modelProfile, config.maximumMemoryBytes);
          joined.plan &&
          joined.plan->maximumContextTokens() >= std::min(asked, result.plan->maximumContextTokens()) &&
          joined.plan->runsAsMany(*result.plan))
        result = std::move(joined);
    if (streamed.plan || !result.plan)
      return result;
    BudgetValidationStatus &status = result.status;
    status.valid = false;
    status.code = BudgetErrorCode::KvPoolDoesNotFit;
    status.message = streamed.error;
    if (streamed.requiredBytes) {
      status.breakdown.minimumRequiredBytes = streamed.requiredBytes;
      status.breakdown.deficitBytes = streamed.requiredBytes - status.breakdown.hardBudgetBytes;
    }
    return EngineMemoryPlanResult{std::nullopt, std::move(status)};
  };
  // The slot sizes the routed experts' layouts share, 0 for a size each.
  uint32_t expertSlotSizes = 0;
  // The stores beside `stagingBytes`. A setting that no budget holds is refused at once.
  const auto planStores = [&](uint64_t stagingBytes) {
    StreamedMemoryResult planned = streamedPlan(inputs, stagingBytes, 0);
    // Shared slot sizes (model::ExpertStoreOptions::slotSizes) where a size per layout does not fit and they do.
    if (!planned.plan && files.weights.expertSharedMinimumBytes < inputs.experts.minimumBytes) {
      StreamedMemoryInputs shared = inputs;
      shared.experts.minimumBytes = files.weights.expertSharedMinimumBytes;
      if (StreamedMemoryResult result = streamedPlan(shared, stagingBytes, 0); result.plan) {
        inputs = shared;
        expertSlotSizes = model::kExpertSharedSlotSizes;
        planned = std::move(result);
      }
    }
    if (!planned.plan && !planned.requiredBytes)
      throw RuntimeResourcesError(RuntimeResourceStage::Configuration, planned.error);
    return planned;
  };
  // This start's, and those of the default lanes where it runs more.
  StreamedMemoryPlan stores, fewerStores;
  // What the plan charges for the weights: as the files give them, then as they loaded.
  ModelMemoryFootprint weights;
  const auto planMemory = [&](uint64_t aneFfnBytes) {
    return planWith(stores, weights, inputs, stateStagingBytes, aneFfnBytes);
  };
  const auto requirePlan = [&] {
    EngineMemoryPlanResult planResult = planMemory(0);
    if (!planResult.plan) {
      const BudgetValidationStatus &status = planResult.status;
      const EngineMemoryBreakdown &budget = status.breakdown;
      std::optional<protocol::StartShortfall> shortfall;
      if (status.code == BudgetErrorCode::KvPoolDoesNotFit)
        shortfall = protocol::StartShortfall{
            .bound = memoryBound(budget.configuredMemoryLimitBytes, budget.hardBudgetBytes),
            .requiredBytes = budget.minimumRequiredBytes,
            .budgetBytes = budget.hardBudgetBytes};
      throw RuntimeResourcesError(RuntimeResourceStage::MemoryPlanning, status.message, status.describe(), shortfall);
    }
    return std::move(*planResult.plan);
  };
  const auto requireContext = [&](const EngineMemoryPlan &plan) {
    if (!config.relaunchContext && requestedContextTokens > plan.maximumContextTokens())
      throw contextRefusal(requestedContextTokens, plan);
  };
  try {
    files = readModelFiles(*backend, config, operators, readers);
    if (!files.weights.tableRefusal.empty()) {
      if (config.pleMemory.mode == StreamedSetting::Mode::Size)
        throw RuntimeResourcesError(RuntimeResourceStage::Configuration,
                                    "--ple-memory cannot stream the " + std::string(files.weights.tableName) + ": " +
                                        files.weights.tableRefusal);
      logLine("The ", files.weights.tableName, " loads with the weights: ", files.weights.tableRefusal,
              " (--ple-memory auto).");
    }
    reportIgnoredSetting("--ple-memory", config.pleMemory, files.weights.tableBytes, config.model.name,
                         files.weights.tableName, "loads with the weights");
    reportIgnoredSetting("--expert-memory", config.expertMemory, files.weights.expertBytes, config.model.name,
                         "routed experts", "load with their layers");
    inputs = inputsOf(config.lanes);
    if (config.maximumMemoryBytes > inputs.hardBudgetBytes)
      logLine("--max-memory capped: its ", gibibytes(config.maximumMemoryBytes),
              " exceed the most it can set on this Mac, ", gibibytes(inputs.hardBudgetBytes),
              ", Metal's recommended working set less its margin.");
    // The automatic tier gives way where the start holds more without its staging and floors.
    if (stateStagingBytes && config.cacheDisk.automatic) {
      const AneFfnModel split =
          aneFfnModel(*backend, files.target, operators, config.kvFormat, config.buildId, {config.cancelled, {}});
      // From what a start needs most to least.
      const std::array<std::string, 5> parts{
          "the model", "more of a " + std::to_string(requestedContextTokens) + "-token context",
          "every routed expert", "the whole " + std::string(files.weights.tableName), "the Neural Engine FFN split"};
      const auto held = [&](uint64_t stagingBytes) -> std::array<uint32_t, 5> {
        const std::optional<StreamedMemoryPlan> sized = planStores(stagingBytes).plan;
        if (!sized)
          return {};
        const auto plan = [&](uint64_t aneFfnBytes) {
          return planWith(*sized, weightsBeside(*sized, files.weights), inputs, stagingBytes, aneFfnBytes);
        };
        const EngineMemoryPlanResult planned = plan(0);
        const uint32_t context = planned.plan ? planned.plan->maximumContextTokens() : 0;
        if (!context)
          return {};
        // A plan that spills counts its parts as whole.
        const bool spills = planned.plan->breakdown().kvSpill.enabled;
        return {1, std::min(requestedContextTokens, context), spills || !sized->expertBytes,
                spills || !sized->tableBytes, !aneFfnRefused(split, config.aneFfn, requestedContextTokens, plan)};
      };
      const std::array<uint32_t, 5> with = held(stateStagingBytes), without = held(0);
      if (const auto [kept, whole] = std::ranges::mismatch(with, without); kept != with.end() && *kept < *whole)
        diskOff("the start holds " + parts[kept - with.begin()] + " only without it");
    }
    // It holds an adapter's weights already.
    files.target = {};
    // Refuse a model that cannot fit before loading its weights.
    const StreamedMemoryResult planned = planStores(stateStagingBytes);
    if (!planned.plan)
      throw planRefusal(planned, config.maximumMemoryBytes, inputs.hardBudgetBytes, files.weights, config.model,
                        config.lanes);
    stores = *planned.plan;
    weights = weightsBeside(stores, files.weights);
    // Before the load only where the plan is final: stores round to whole slots, and spilled KV waits for its files.
    if (!stores.expertBytes && !stores.tableBytes)
      if (const EngineMemoryPlan plan = requirePlan(); !plan.breakdown().kvSpill.enabled)
        requireContext(plan);
    if (config.lanes > model::ExecutionLimits::defaultLanes)
      fewerStores =
          streamedPlan(inputsOf(model::ExecutionLimits::defaultLanes), stateStagingBytes, 0).plan.value_or(stores);
    // Fail before loading what macOS cannot make room for; the guard keeps checking as residency grows.
    admitMetalOperation(weights.targetWeightsBytes + weights.draftWeightsBytes);
  } catch (const RuntimeResourcesError &) {
    throw;
  } catch (const metal::MetalAllocationError &error) {
    // No command has run: whatever else Metal refuses is the model's.
    throw RuntimeResourcesError(RuntimeResourceStage::ModelLoading, error);
  } catch (const model::WeightStoreError &error) {
    throw RuntimeResourcesError(RuntimeResourceStage::ModelLoading, weightRefusal(config.model, error));
  } catch (const std::exception &error) {
    throw RuntimeResourcesError(RuntimeResourceStage::ModelLoading, error.what());
  }

  model::LoadedModel loaded;
  try {
    const auto started = AwakeClock::now();
    backend->restartPeaks();
    loaded = model::loadModel(*backend, config.modelRoot, config.model,
                              {.streamedTableBytes = stores.tableBytes,
                               .tableFileCache = config.pleFileCache,
                               .expertMemoryBytes = stores.expertBytes,
                               .expertLentBytes = stores.expertLentBytes,
                               .expertFloorShare = stores.expertFloorShare,
                               .expertFileCache = config.expertFileCache,
                               .expertSlotSizes = expertSlotSizes,
                               .expertRoutePrior = config.routePrior,
                               .readers = readers,
                               .weights = config.weights,
                               .verifyRows = config.verifyRows,
                               .lanes = config.lanes});
    requireLoadedModel(loaded);
    const std::chrono::duration<double> loading = AwakeClock::now() - started;
    logLine("Weights loaded in ", std::fixed, std::setprecision(2), loading.count(), " s.");
  } catch (const model::WeightStoreError &error) {
    throw RuntimeResourcesError(RuntimeResourceStage::ModelLoading, weightRefusal(config.model, error));
  } catch (const std::exception &error) {
    throw RuntimeResourcesError(RuntimeResourceStage::ModelLoading, error);
  }
  try {
    requirePlannedArenas(runtimeWith(stores, config.lanes, false), config, loaded, operators, false);
    if (kvMaySpill)
      requirePlannedArenas(runtimeWith(stores, config.lanes, true), config, loaded, operators, true);
  } catch (const std::exception &error) {
    throw RuntimeResourcesError(RuntimeResourceStage::MemoryPlanning, error.what());
  }

  if (model::SparseRowStore *table = loaded.streamedTable())
    table->commit();
  weights = {.targetWeightsBytes = loaded.targetActualAllocatedBytes(),
             .draftWeightsBytes = loaded.draft.actualAllocatedBytes,
             .visionWeightsBytes = loaded.vision.actualAllocatedBytes,
             .streamedTableBytes = loaded.streamedTable() ? loaded.streamedTable()->committedBytes() : 0};
  // The store's chunks above the floor it starts at, now, so that the host checks of its growth see it whole.
  if (const model::ExpertStore *store = loaded.expertStore()) {
    const model::ExpertStoreStats stats = store->stats();
    weights.hostHeldBackBytes = stats.chargedBytes - (stats.liveBytes - stats.loanBytes);
  }
  const AneFfnModel splitModel =
      aneFfnModel(*backend, loaded, operators, config.kvFormat, config.buildId, {config.cancelled, {}});
  reportVerifyRows(config.verifyRows, loaded.expertStore() != nullptr, loaded.descriptor.draft.present());
  EngineMemoryPlan memoryPlan = requirePlan();

  RuntimeCacheIdentity cacheIdentity;
  try {
    cacheIdentity = makeRuntimeCacheIdentity(loaded.manifestFingerprintSha256, loaded.targetManifestFingerprint(),
                                             config.buildId, kvLayout, loaded.descriptor.ropeScaling);
    const model::GdnStateLayout &gdn = stateLayout.target;
    cacheIdentity.cachedStates = !gdn.layers ? "none" : gdn.cachedCodes ? "int8" : "exact";
    cacheIdentity.activations = operators.linear().int8Activations();
    cacheIdentity.aneOff = splitModel.dense && !config.aneFfn.enabled;
  } catch (const std::exception &error) {
    throw RuntimeResourcesError(RuntimeResourceStage::ModelLoading, error.what(), memoryPlan.breakdown().describe());
  }

  try {
    // Planned again with the room the files have: floors only shrink. A relaunch opens them whatever the room.
    DiskTier disk = openDiskTier(config, persistentCacheNamespace(cacheIdentity, stateLayout),
                                 stateStagingBytes ? cacheDiskBytes : 0, kvLayout, stateBytes,
                                 config.relaunchContext && memoryPlan.breakdown().kvSpill.enabled, readers);
    if (memoryPlan.breakdown().kvSpill.enabled) {
      kvFileOpen = !disk.kv.empty();
      if (disk.budget)
        activeLimitBytes = std::min(activeLimitBytes, disk.budget->activeLimitBytes());
      memoryPlan = requirePlan();
    }
    requireContext(memoryPlan);
    reportStreamedStores(loaded, files.weights, config.expertMemory, config.pleMemory);

    // The streamed table took its memory after the load's last check of the pressure.
    admitMetalOperation();
    // The reserves cover pipelines and driver allocations, so the governor charges other memory only beyond them.
    auto memoryGovernor = std::make_unique<MemoryGovernor>(*backend, memoryPlan.breakdown(), config.hostMemory);
    if (config.memoryPressure)
      memoryGovernor->setPressure(config.memoryPressure());
    // What the start allocates needs only the reserve short of critical pressure; margin and warning hold back serving.
    const ClaimId startClaim = memoryGovernor->ledger().open({.cls = ClaimClass::Floor});
    auto startScope = std::make_unique<MemoryGovernor::Scope>(*memoryGovernor, startClaim);
    if (const model::RopeScaling &rope = config.model.ropeScaling; rope.yarn())
      logLine("YaRN is on: the target's RoPE is scaled by ", rope.factor, " for ",
              config.model.capabilities.maximumContextTokens, " tokens of context, past the native window of ",
              rope.originalContextTokens, ". Static YaRN changes answers at every length, so pass a --max-context "
              "above ", rope.originalContextTokens, " only when a request needs it.");
    const RequestedContext splitContext =
        requestedContextTokens ? RequestedContext{.tokens = requestedContextTokens}
                               : RequestedContext{.tokens = config.relaunchContext,
                                                  .relaunch = config.relaunchContext != 0};
    AneFfnStart aneFfn = startAneFfn(splitModel, config.aneFfn, splitContext, planMemory, config.cancelled);
    if (aneFfn.plan)
      memoryPlan = std::move(*aneFfn.plan);
    const uint32_t served = asked ? std::min(asked, memoryPlan.maximumContextTokens()) : aneFfn.outcome.context;
    if (config.lanes > model::ExecutionLimits::defaultLanes)
      reportLanesPastDefault(memoryPlan,
                             planWith(stores, weights, inputsOf(model::ExecutionLimits::defaultLanes),
                                      stateStagingBytes, memoryPlan.breakdown().aneFfnBytes).plan,
                             stores, fewerStores, files.weights.tableName, config.lanes, served);
    memoryPlan.noteConcurrentRequests(served);
    reportConcurrentRequests(memoryPlan.breakdown(), served, loaded.expertStore(), stateLayout);
    const EngineMemoryBreakdown &budget = memoryPlan.breakdown();
    const KvSpillPlan &spill = budget.kvSpill;
    const std::string spillOff = spillOffReason(config.model, kvLayout, spill, stateStagingBytes && kvFileOpen);
    reportSpill(config.model, budget, spillOff, activeLimitBytes);
    if (!spill.enabled) {
      if (config.kvSpillAlways)
        logLine("--kv-spill always ignored: ", config.model.name, " keeps its KV in memory, ", spillOff, ".");
      if (config.sparseKvMemory)
        logLine("--sparse-kv-memory ignored: ", config.model.name, " keeps its KV in memory, ", spillOff, ".");
    }

    if (disk.offReason.empty())
      disk.offReason = diskOffReason;
    auto result = std::unique_ptr<RuntimeResources>(new RuntimeResources(
        config, std::move(backend), std::move(readers), std::move(loaded), std::move(operators), memoryPlan,
        std::move(cacheIdentity), stateLayout, std::move(disk), std::move(memoryGovernor), startClaim,
        std::move(startScope), std::move(aneFfn)));
    result->adoptPersistentCache();
    return result;
  } catch (const RuntimeResourcesError &) {
    throw;
  } catch (const std::exception &error) {
    throw RuntimeResourcesError(RuntimeResourceStage::StorageAllocation, error, memoryPlan.breakdown().describe());
  }
}

RuntimeResources::~RuntimeResources() {
  stopProbation();
  if (persistentCache_.directory) {
    for (const auto &file : persistentCache_.kv)
      file->seal();
    persistentCache_.states->seal();
  }
}

void RuntimeResources::adoptPersistentCache() {
  if (!persistentCache_.directory)
    return;
  CacheDirectory &directory = *persistentCache_.directory;
  if (!directory.coldReason().empty())
    logLine("Persistent cache emptied: ", directory.coldReason(), ".");
  std::vector<PersistedKv> blocks;
  for (size_t index = 0; index < persistentCache_.kv.size(); ++index) {
    const kv::Component part = kv::kAllComponents[index];
    for (const model::SlotRecord &record : persistentCache_.kv[index]->records())
      blocks.push_back({record.label,
                        [this, record, part](std::shared_ptr<KvDiskSlot> into) {
                          return kvTier_->adopt(record, part, std::move(into));
                        },
                        part});
  }
  // Counts the points past the end of a file cut short, too; finishAdoption() lets go of the records.
  const std::optional<model::SlotFile::CutShort> &statesCut = persistentCache_.states->cutShort();
  const size_t points = persistentCache_.states->records().size() + (statesCut ? statesCut->cut : 0);
  std::vector<PersistedState> states;
  for (const model::SlotRecord &record : persistentCache_.states->records())
    states.push_back({record.label, [this, record](uint32_t tokens) {
                        return stateStorage_->adopt(record, tokens);
                      }});
  const CacheAdoption adoption = cache_->adopt(std::move(blocks), std::move(states));
  for (const auto &file : persistentCache_.kv)
    file->finishAdoption();
  persistentCache_.states->finishAdoption();
  logLine("Persistent cache ", directory.path().string(), ": took back ", adoption.states,
          " restore points over ", adoption.blocks, " KV blocks (", adoption.bytes / kMiB,
          " MiB); left ", adoption.dropped, " copies behind.",
          directory.uncleanExit() ? " The last process did not stop cleanly." : "");
  std::vector<const model::SlotFile *> files{persistentCache_.states.get()};
  for (const auto &file : persistentCache_.kv)
    files.push_back(file.get());
  for (const model::SlotFile *file : files)
    if (const std::optional<model::SlotFile::CutShort> &cut = file->cutShort())
      logLine("Persistent cache file ", cut->path, " is cut short: it ends at ", cut->fileBytes / kMiB,
              " MiB, and its records reach ", cut->reachBytes / kMiB, " MiB; ", cut->cut, " of its ", cut->records,
              " copies lay past its end and were left behind. The start took back ", adoption.states, " of the ",
              points, " restore points the records describe; requests recompute what the others held.");
}

void RuntimeResources::beginServing() {
  startScope_.reset();
  memoryGovernor_->ledger().close(startClaim_);
  CacheDirectory *directory = persistentCache_.directory.get();
  if (!directory)
    return;
  try {
    directory->beginServing();
  } catch (const std::exception &error) {
    logLine("Persistent cache cannot mark this process serving (", error.what(),
            "); the next start will not know how it ended.");
    return;
  }
  probation_ = std::thread([this, directory] {
    std::unique_lock lock(probationMutex_);
    if (probationWake_.wait_until(lock, AwakeClock::now() + kProbation,
                                  [this] { return probationStopped_; }))
      return;
    try {
      directory->endProbation();
    } catch (const std::exception &error) {
      logLine("Persistent cache probation did not end (", error.what(), ").");
    }
  });
}

void RuntimeResources::stopProbation() noexcept {
  {
    std::lock_guard lock(probationMutex_);
    probationStopped_ = true;
  }
  probationWake_.notify_all();
  if (probation_.joinable())
    probation_.join();
}

bool RuntimeResources::closePersistentCache() {
  if (!persistentCache_.directory)
    return true;
  stopProbation();
  // A freed slot's punch clears its record, so each file runs it first. Nothing starts past kDrain.
  const auto drainEnd = AwakeClock::now() + supervision::kDrain;
  cache_->closePersistentTier(drainEnd);
  std::vector<std::shared_ptr<model::SlotFile::Operation>> kv;
  for (const auto &file : persistentCache_.kv) {
    file->seal(drainEnd);
    kv.push_back(file->synchronize());
  }
  const auto states = persistentCache_.states->synchronize();
  bool kvSynchronized = true;
  for (const auto &operation : kv)
    kvSynchronized = operation->wait() && kvSynchronized;
  if (!states->wait() || !kvSynchronized)
    return false;
  try {
    persistentCache_.directory->close();
  } catch (const std::exception &) {
    return false;
  }
  return true;
}

model::RuntimeContext RuntimeResources::modelContext() {
  const std::string key =
      model::stepCostsKey(model_, *kvPages_, *stateStorage_, operators_, *backend_, cacheIdentity_.buildId);
  return {*backend_, model_, *kvPages_, *stateStorage_, operators_, aneFfn_.get(), blockCache_.get(),
          historyStream_.get(), verifyRows_, ane::recall(key).value_or(""),
          [key](std::string_view line) { ane::remember(key, line); },
          memoryPlan_.breakdown().maximumBatchWidth, memoryPlan_.model().footprint.runtime.shardedSelection,
          memoryPlan_.model().footprint.runtime.joinsExperts,
          memoryGovernor_->unheldAdmission()};
}

EngineSpillConfig RuntimeResources::spillConfig() const noexcept {
  const KvSpillPlan &spill = memoryPlan_.breakdown().kvSpill;
  return {.capable = spill.enabled,
          .always = spillAlways_,
          .denseTokens = spill.densePages * kv::kPageTokens,
          .geometry = memoryPlan_.spillGeometry()};
}

std::optional<KvSpillSnapshot> RuntimeResources::kvSpillSnapshot() const {
  if (!memoryPlan_.breakdown().kvSpill.enabled)
    return std::nullopt;
  return cache_->spillSnapshot();
}

std::optional<model::KvBlockCacheStats> RuntimeResources::kvBlockCacheStats() const {
  if (blockCache_) return blockCache_->stats();
  return std::nullopt;
}

std::optional<model::KvHistoryStreamStats> RuntimeResources::kvHistoryStreamStats() const {
  if (historyStream_) return historyStream_->stats();
  return std::nullopt;
}

std::optional<model::SparseRowStats> RuntimeResources::streamedTableStats() const {
  if (const model::SparseRowStore *table = model_.streamedTable()) return table->stats();
  return std::nullopt;
}

std::optional<model::ExpertStoreStats> RuntimeResources::streamedExpertStats() const {
  if (const model::ExpertStore *experts = model_.expertStore()) return experts->stats();
  return std::nullopt;
}

AneFfnSnapshot RuntimeResources::aneFfnSnapshot() const {
  if (!aneFfn_)
    return {.reason = aneFfnOutcome_.reason};
  const bool stopped = aneFfn_->retired();
  const ops::AneFfn::Served &served = aneFfn_->served();
  return {stopped ? AneFfnSnapshot::State::Stopped : AneFfnSnapshot::State::Split,
          stopped ? aneFfn_->reason() : aneFfnOutcome_.reason,
          aneFfnShare(),
          aneFfn_->minimumRows(),
          served.commands,
          served.evaluations,
          served.milliseconds};
}

ActualMemoryReport RuntimeResources::actualMemoryReport(
    const model::ModelMemoryActual &modelMemory) const {
  ActualMemoryReport report;
  report.targetWeightsBytes = model_.targetActualAllocatedBytes();
  report.draftWeightsBytes = model_.draft.actualAllocatedBytes;
  report.visionWeightsBytes = model_.vision.actualAllocatedBytes - model_.unheldVisionBytes();
  report.stateAllocatedBytes = modelMemory.stateActualAllocatedBytes;
  report.sharedPrefillBytes = modelMemory.sharedPrefillActualAllocatedBytes;
  report.sharedDecodeBytes = modelMemory.sharedDecodeActualAllocatedBytes;
  if (kvPool_->allocatedBytes() != kvPages_->actualAllocatedBytes()) {
    throw std::logic_error("the KV pool and its storage disagree on allocated extents");
  }
  report.kvAllocatedBytes = kvPool_->allocatedBytes();
  if (blockCache_) {
    const model::KvBlockCacheStats hot = blockCache_->stats();
    report.spilledKvHotBytes = hot.bytes;
    report.spilledKvTableBytes += hot.tableBytes;
  }
  if (historyStream_) {
    const model::KvHistoryStreamStats staging = historyStream_->stats();
    report.spilledKvStagingBytes = staging.stagingBytes;
    report.spilledKvTableBytes += staging.tableBytes;
  }
  report.stateStagingBytes = modelMemory.stateStagingBytes;
  report.aneFfnBytes = aneFfn_ ? aneFfn_->allocatedBytes() : 0;
  if (const auto table = streamedTableStats()) report.streamedTableBytes = table->cacheBytes;
  // An optional warmup may end with a rolled-back allocation and no command after it, so refresh the counts.
  metal::MetalMemoryStats memory = backend_->refreshMemoryStats();
  report.backendAllocatedBytes = memory.allocatedBytes;
  report.deviceCurrentAllocatedBytes = memory.deviceCurrentAllocatedBytes;
  report.devicePeakAllocatedBytes = memory.devicePeakAllocatedBytes;
  // Keeps the peak of a warmup whose partial allocation was rolled back.
  report.backendPeakAllocatedBytes = memory.peakAllocatedBytes;
  return report;
}

} // namespace splash::engine
