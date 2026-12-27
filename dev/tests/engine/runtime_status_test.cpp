#include "TestChecks.hpp"
#include "TestModel.hpp"
#include "TestStderr.hpp"
#include "engine/RuntimeResources.hpp"
#include "StderrLine.hpp"
#include "engine/Status.hpp"

#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

using namespace splash;
using namespace splash::engine;

namespace {

using splash::test::capturedStderr;
using splash::test::require;

// The 27B's plan, or with another KV layout and a spill plan.
EngineMemoryPlan plan(const kv::Layout &kvLayout = kv::Layout{16, 4, 256}, const KvSpillPlan &spill = {}) {
  DeviceCapabilities device;
  device.deviceName = "test";
  device.appleGpuFamily = 9;
  device.macosMajor = 26;
  device.macosMinor = 4;
  device.physicalMemoryBytes = 32 * kGiB;
  device.recommendedMaxWorkingSetBytes = 24 * kGiB;
  device.maxBufferLengthBytes = 16 * kGiB;
  device.maxThreadgroupMemoryBytes = 32 * 1024;
  device.maxThreadgroupWidth = 1024;
  device.hasUnifiedMemory = true;
  ModelMemoryProfile profile = test::modelMemoryProfile(2 * kGiB, 1 * kGiB, 1 * kGiB);
  profile.targetKvLayout = kvLayout;
  profile.spill = spill;
  return test::requireMemoryPlan(device, profile);
}

MemoryAuditResult audit(const EngineMemoryPlan &memoryPlan) {
  const auto &b = memoryPlan.breakdown();
  ActualMemoryReport actual;
  actual.targetWeightsBytes = b.targetWeightsBytes;
  actual.draftWeightsBytes = b.draftWeightsBytes;
  actual.visionWeightsBytes = b.visionWeightsBytes;
  actual.stateAllocatedBytes = b.laneStateBytes;
  actual.sharedPrefillBytes = b.sharedPrefillBytes;
  actual.sharedDecodeBytes = b.sharedDecodeBytes;
  actual.kvAllocatedBytes = b.kvExtentBytes;
  actual.backendAllocatedBytes =
      actual.targetWeightsBytes + actual.draftWeightsBytes +
      actual.visionWeightsBytes + actual.stateAllocatedBytes +
      actual.sharedPrefillBytes + actual.sharedDecodeBytes +
      actual.kvAllocatedBytes;
  actual.deviceCurrentAllocatedBytes = actual.backendAllocatedBytes;
  actual.devicePeakAllocatedBytes = actual.backendAllocatedBytes;
  actual.backendPeakAllocatedBytes = actual.backendAllocatedBytes;
  return auditActualMemory(memoryPlan, actual);
}

// The document of `sample` under `memoryPlan`, with an empty cache identity
// unless one is given.
std::string statusOf(const EngineMemoryPlan &memoryPlan, const StatusSample &sample, const WarmupReport &warmup = {},
                     const MemoryAuditResult &memoryAudit = {}, const engine::RuntimeCacheIdentity &identity = {}) {
  const StatusStart start{.plan = memoryPlan, .cacheIdentity = identity, .warmup = warmup, .memoryAudit = memoryAudit};
  return runtimeStatusJson(sample, &start);
}

// What one status document is written from: what the start fixed, and a
// sample.
struct StatusInputs {
  EngineMemoryPlan memoryPlan;
  engine::RuntimeCacheIdentity identity;
  WarmupReport warmup;
  MemoryAuditResult memoryAudit;
  StatusSample sample;

  [[nodiscard]] std::string json() const { return statusOf(memoryPlan, sample, warmup, memoryAudit, identity); }
};

// A representative status document, every section of it set.
StatusInputs representativeStatus() {
  EngineMemoryPlan memoryPlan = plan();
  engine::EngineSnapshot engine;
  engine.maximumContextTokens = 102400;
  require(memoryPlan.maximumContextTokens() > engine.maximumContextTokens,
          "context regression needs a model capacity larger than the limit");
  // As a start notes them (RuntimeResources): its lanes all run at once.
  memoryPlan.noteConcurrentRequests(engine.maximumContextTokens);
  engine.submitted = 4;
  engine.completed = 2;
  engine.timedOut = 1;
  engine.pixelsRequested = 1;
  engine.cacheHits = 1;
  engine.coldMisses = 2;
  engine.reusedTokens = 64;
  engine.promptTokens = 256;
  engine.reusedDiskTokens = 32;
  engine.reuseEnds = {2, 1, 0, 0};
  engine.deduplicatedKvTokens = 96;
  engine.junctionMaterializations = 1;
  engine.checkpointPublications = 3;
  engine.checkpointPublicationFailures = 1;
  engine.resourceReplayTokens = 1234;
  engine.resourceSuspensions = 5;
  engine.prioritySuspensions = 2;
  engine.deduplicatedStatePublications = 2;
  engine.recycledStatePublications = 1;
  engine.scheduler.waitingPrefix = 3;
  engine.diskStatePublications = 4;
  engine.stateCaptures = 6;
  engine.captureCuts = 1;
  engine.scheduler.prefillBatches = 4;
  engine.scheduler.prefillRows = 4096;
  engine.scheduler.decodeBatches = 4;
  engine.scheduler.decodeBatchesByWidth = {1, 1, 1, 1};
  engine.activeRequests = {{.id = 7,
                            .phase = engine::Phase::Prefill,
                            .priority = engine::RequestPriority::Foreground,
                            .promptTokens = 4096,
                            .promptProcessed = 2048,
                            .maxNewTokens = 256,
                            .ageMilliseconds = 1500.5},
                           {.id = 9,
                            .phase = engine::Phase::Decode,
                            .promptTokens = 512,
                            .promptProcessed = 512,
                            .generatedTokens = 40,
                            .maxNewTokens = 128,
                            .ageMilliseconds = 2250.25}};
  // Four extents of 32 pages: the 24 pages requests hold are in two of them.
  engine.resources.pool = {{128, 72, 24, 32, 128 * 4096ULL, 32 * 4096ULL, 2, 64 * 4096ULL}, 5, 3, 2.5, 0.75, 2, 9};
  engine.resources.extentCompactMaxMilliseconds = 1.25;
  engine.resources.stateCache = {2, 0, 128, 1, 1, 2, 0};
  engine.resources.stateCache.checkpointEntries = 1;
  engine.resources.stateCache.checkpointBytes = 64;
  engine.resources.stateCache.checkpointEvictions = 4;
  engine.resources.stateCache.checkpointRetirements = 3;
  engine.resources.stateCache.inUse = 2;
  engine.resources.stateCache.inUseEvictions = 5;
  engine.resources.lookup = {.probeHashedBlocks = 7,
                             .kvHitTokens = 128,
                             .stateDiskHits = 1,
                             .lazyJunctions = 1};
  engine.resources.activeRequests = 1;
  engine.resources.kvTier.restores = 3;
  engine.resources.kvTier.quotaGivenUp = {0, 4, 1, 3, 0};
  engine.resources.kvTier.readBytes = 12345;
  engine.resources.kvTier.writtenBytes = 67890;
  engine.resources.kvTier.writeRate = {.hourBytes = 16384, .dayBytes = 65536};
  engine.resources.kvTier.fileBytes = 24680;
  engine.resources.kvTier.capacityBytes = 34359738368;
  engine.resources.kvTier.limitBytes = 8589934592;
  engine.resources.kvTier.usedBytes = 4096;
  engine.resources.kvTier.volumeAvailableBytes = 46170898432;
  engine.resources.kvTier.writesGated = engine::DiskWritesGate::Budget;
  engine.resources.kvTier.writesDeferredMicroseconds = 2'500;
  engine.resources.persistent = true;
  engine.resources.kvTier.copies = 64;
  engine.resources.adoption = {2, 96, 4096, 1};
  engine.writeBehind = {1, 5, 3, 0};
  // A GPU share of 60%, whose waits held commands back 1.2 s in all.
  engine.gpuSharePercent = 60;
  engine.pausedMilliseconds = 1234.5;
  // Sliding windows, and a target whose KV can spill: a request spilled,
  // one converted and one's output was bounded.
  engine.resources.window =
      engine::KvWindowSnapshot{.windowPages = 16, .pinnedBlocks = 4, .windowUnits = 6, .upgrades = 1, .refusedStates = 2};
  engine.spill = {.spill = 1, .resident = 2, .converted = 1, .bounded = 1};
  // Prefill ran six units, three of them beside decoders; a command ran in
  // passes and a superseding plan abandoned it between them; one plan was
  // prepared again.
  engine.scheduler.decodeGapTargetMilliseconds = 500.0;
  // Four decode gaps past the bound: three a prefill unit caused, priced at
  // 1.2 s and taking 1.5 s, and one a claim's wait caused.
  engine.decodeGapCauses.gaps[static_cast<size_t>(engine::GapCause::PrefillUnit)] = 3;
  engine.decodeGapCauses.milliseconds[static_cast<size_t>(engine::GapCause::PrefillUnit)] = 1950.5;
  engine.decodeGapCauses.gaps[static_cast<size_t>(engine::GapCause::ClaimWait)] = 1;
  engine.decodeGapCauses.milliseconds[static_cast<size_t>(engine::GapCause::ClaimWait)] = 700.0;
  engine.decodeGapCauses.prefillMilliseconds = 1500.0;
  engine.scheduler.contendedPrefill = {.count = 3, .totalMilliseconds = 1200, .maximumMilliseconds = 480,
                                       .p50Milliseconds = 262.144, .p95Milliseconds = 524.288,
                                       .p99Milliseconds = 524.288};
  engine.scheduler.prefillUnits = 6;
  engine.scheduler.passCommands = 1;
  engine.scheduler.abandonedPassCommands = 1;
  engine.scheduler.boundCuts = 1;
  engine.scheduler.indexPageConflicts = 2;
  // Two of the units uncontended, two cut, a rest an overdue request led and
  // a group's pass.
  const auto units = [&](engine::UnitCause cause, uint64_t count, double milliseconds, uint64_t rows, uint64_t lanes,
                         uint64_t overdue) {
    engine.scheduler.units[static_cast<size_t>(cause)] = {
        .milliseconds = {.count = count, .totalMilliseconds = count * milliseconds,
                         .maximumMilliseconds = milliseconds, .p50Milliseconds = milliseconds,
                         .p95Milliseconds = milliseconds, .p99Milliseconds = milliseconds},
        .rows = rows, .lanes = lanes, .overdueLeaders = overdue, .longPromptMilliseconds = overdue * milliseconds};
  };
  units(engine::UnitCause::Uncontended, 2, 3400.0, 4096, 2, 0);
  units(engine::UnitCause::Cut, 2, 480.0, 592, 2, 0);
  units(engine::UnitCause::Rest, 1, 240.0, 408, 1, 1);
  units(engine::UnitCause::GroupPass, 1, 450.0, 8192, 1, 0);
  engine.replans = 1;
  // Twelve ticks submitted a command, the longest after 1.75 ms of planning.
  engine.tickHostMilliseconds = {.count = 12, .totalMilliseconds = 4.5, .maximumMilliseconds = 1.75,
                                 .p50Milliseconds = 0.512, .p95Milliseconds = 1.024, .p99Milliseconds = 2.048};

  WarmupReport warmup;
  warmup.maximumPrefill = WarmupStepStatus::Complete;
  warmup.prefillRowClasses = WarmupStepStatus::Complete;
  warmup.decodeBatches.fill(WarmupStepStatus::Complete);
  warmup.compositeStateRestore = WarmupStepStatus::Complete;
  warmup.maximumPrefillDetail = "rows=2048";

  RuntimeMetricsSnapshot metrics;
  metrics.prefillInputTokens = 4096;
  metrics.decodeOutputTokens = 32;
  metrics.decodeWallMilliseconds = 10.0;
  metrics.decodeCycleMilliseconds = 12.5;
  metrics.draftedTokens = 28;
  metrics.acceptedDraftTokens = 20;
  metrics.draftAcceptanceRate = 20.0 / 28.0;
  metrics.decodeGap = {.count = 31, .totalMilliseconds = 1240, .maximumMilliseconds = 96.5,
                       .p50Milliseconds = 32.768, .p95Milliseconds = 65.536, .p99Milliseconds = 131.072};
  // Two first tokens: their own prefill and the rest held them.
  metrics.ttftParts[static_cast<size_t>(engine::TtftPart::OwnPrefill)] = {
      .count = 2, .totalMilliseconds = 900, .maximumMilliseconds = 600,
      .p50Milliseconds = 524.288, .p95Milliseconds = 1048.576, .p99Milliseconds = 1048.576};
  metrics.ttftParts[static_cast<size_t>(engine::TtftPart::Rest)] = {
      .count = 2, .totalMilliseconds = 30, .maximumMilliseconds = 20,
      .p50Milliseconds = 16.384, .p95Milliseconds = 32.768, .p99Milliseconds = 32.768};

  engine::RuntimeCacheIdentity identity;
  identity.modelLayoutSha256 = std::string(64, 'a');
  identity.buildId = "build";
  identity.kvLayout = kv::Layout{16, 4, 256};
  identity.targetModelSha256 = std::string(64, 'b');

  metal::MetalMemoryStats metal;
  metal.allocatedBytes = 4 * kGiB;
  metal.peakAllocatedBytes = metal.allocatedBytes;
  metal.deviceCurrentAllocatedBytes = metal.allocatedBytes;
  metal.devicePeakAllocatedBytes = metal.allocatedBytes;

  MemoryGovernorSnapshot governor;
  governor.limitBytes = memoryPlan.breakdown().hardBudgetBytes;
  governor.chargedBytes = metal.allocatedBytes;
  governor.headroomBytes = governor.limitBytes - governor.chargedBytes;
  governor.hostMeasurementValid = true;
  governor.hostAvailableBytes = 8 * kGiB;
  governor.hostReserveBytes = 2 * kGiB;
  governor.hostSpareBytes = 8 * kGiB;
  governor.hostSpareReserveBytes = 2 * kGiB;
  governor.hostHeadroomBytes = 6 * kGiB;
  governor.hostGrowthAllowed = true;
  // The host as macOS counts it: the process's footprint, part of it
  // compressed, the host's file-backed and inactive pages and its file
  // cache's minimum.
  governor.hostTelemetry = HostTelemetry{.physFootprintBytes = 5 * kGiB,
                                         .compressedBytes = 256 * kMiB,
                                         .fileBackedBytes = 3 * kGiB,
                                         .inactiveBytes = 2 * kGiB,
                                         .fileCacheMinimumBytes = 6 * kGiB};
  // The ledger's KV account, of extents of 32 pages, and the experts' pool;
  // two demotions return two extents, one of them
  // owed to the requests that wait for memory.
  governor.accounts = {{.name = "kv",
                        .floorBytes = 32 * 4096ULL,
                        .currentBytes = 128 * 4096ULL,
                        .capBytes = 256 * 4096ULL,
                        .unitBytes = 32 * 4096ULL,
                        .grows = 5,
                        .shrinks = 3},
                       {.name = "experts",
                        .floorBytes = 512 * kMiB,
                        .currentBytes = 768 * kMiB,
                        .capBytes = 1 * kGiB,
                        .unitBytes = 256 * kMiB,
                        .grows = 1,
                        .shrinks = 2}};
  governor.owed = {.transfers = 2, .bytes = 64 * 4096ULL, .toClaimsBytes = 32 * 4096ULL, .oldestMilliseconds = 12.5};
  governor.claims = {.waiting = 2, .bytes = 32 * 4096ULL, .oldestMilliseconds = 1250.0};
  // Of 40 takes on a count that covered what their claim lacked, one freed
  // less; two releases taken first freed less than they counted.
  governor.countChecks = {.coveredRuns = 40, .overcountedRuns = 1, .shortReleases = 2};

  // A streamed table, the experts' store and KV on the SSD cache with its
  // readers.
  model::SparseRowStats table;
  table.table = "per_layer_token_embd.weight";
  table.tableBytes = 28800138240;
  table.cacheBytes = 2147483648;
  table.cacheCapacityRows = 18000000;
  table.cachedRows = 1200;
  table.uses[1] = {10, 1280, 1000, 750, 250, {10, 12.5, 3.25, 1.024, 2.048, 4.096}};
  table.readBytes = 22500;
  model::ExpertStoreStats experts{.capBytes = 1 * kGiB,
                                  .floorBytes = 512 * kMiB,
                                  .capChunks = 4,
                                  .chunks = 3,
                                  .arenaBytes = 768 * kMiB,
                                  .stagingBytes = 32 * kMiB,
                                  .slots = 3072,
                                  .experts = 10240,
                                  .resident = 3000,
                                  .slotBytes = {262'144},
                                  .shrinks = 2,
                                  .regrows = 1};
  experts.uses[1] = {
      .loads = 480, .routed = 4000, .read = 1000, .prefetched = 600, .readAhead = 900, .readBytes = 1973000000};
  StatusSample::KvSpill spill;
  spill.cache = {.spilledPages = 640,
                 .spilledBytes = 272'629'760,
                 .writeThroughPages = 640,
                 .writeThroughBytes = 272'629'760,
                 .spillMoves = 640,
                 .indexRestores = 2,
                 .activeLimitBytes = 32 * kGiB,
                 .heldBytes = 272'629'760};
  spill.blockCache = model::KvBlockCacheStats{
      .bytes = 408'944'640,
      .targetBytes = 408'944'640,
      .floorBytes = 408'944'640,
      .slotsPerLayer = 8'192,
      .lanes = 1,
      .reads = {.resolves = 24, .entries = 98'304, .hits = 60'000, .misses = 37'280, .readBytes = 310'000'000}};
  spill.historyStream = model::KvHistoryStreamStats{
      .commands = 2, .layers = 24, .pages = 7'500, .bytes = 249'600'000, .stagingBytes = 1'056'440'320, .buffers = 2};

  model::ModelTelemetry executorTelemetry;
  executorTelemetry.stateAllocatedBytes = 350'224'384;
  executorTelemetry.idleGdnCells = 1;
  executorTelemetry.idleCachedCells = 4;
  executorTelemetry.idleDraftRings = 2;
  executorTelemetry.idleContextWindows = 3;
  executorTelemetry.targetPrefillRows = 10000;
  executorTelemetry.draftContextRowsActive = 2048;
  executorTelemetry.draftContextRowsMaterialization = 31;
  executorTelemetry.draftContextRowsAvoided = 7921;
  executorTelemetry.draftStateRestoreSkipped = 1;
  executorTelemetry.draftStateResets = 2;
  executorTelemetry.constrainedMaskOverlapBatches = 5;
  executorTelemetry.constrainedMaskOverlapRequests = 8;
  executorTelemetry.lastConstrainedTargetForwardGpuSeconds = 0.0725;
  executorTelemetry.totalConstrainedTargetForwardGpuSeconds = 0.25;
  executorTelemetry.lastConstrainedMaskWaitSeconds = 0.0015;
  executorTelemetry.totalConstrainedMaskWaitSeconds = 0.012;
  executorTelemetry.lastPrefillGpuSeconds = 5.25;
  executorTelemetry.lastPrefillWallSeconds = 116.921479;
  executorTelemetry.totalPrefillGpuSeconds = 500.5;
  executorTelemetry.totalPrefillWallSeconds = 700.25;
  executorTelemetry.lastDecodeGpuSeconds = 0.0725;
  executorTelemetry.lastDecodeWallSeconds = 0.083;
  executorTelemetry.totalDecodeGpuSeconds = 1.125;
  executorTelemetry.totalDecodeWallSeconds = 1.5;
  executorTelemetry.imageEncodes = 3;
  executorTelemetry.imageEmbeddingReuses = 4;
  executorTelemetry.imageEmbeddingEvictions = 9;
  executorTelemetry.visionArenaBytes = 5;
  executorTelemetry.embeddingCacheBytes = 6;
  executorTelemetry.stateHeldImageBytes = 7;
  executorTelemetry.imageRowsBytes = 8;
  executorTelemetry.aneFfnReruns = 1;
  executorTelemetry.verifyBudget = true;
  executorTelemetry.stepResidualMilliseconds[0] = 0.75;
  executorTelemetry.stepResidualMilliseconds[3] = -1.25;
  const AneFfnSnapshot aneFfn{AneFfnSnapshot::State::Stopped,
                              "an evaluation did not complete within 2 s",
                              0.235,
                              1037,
                              12,
                              768,
                              10752.5};
  const ResourceWaitSnapshot wait{.memory = 2, .concurrency = 1, .heldBehindRefusal = 4,
                                  .restoring = 1, .suspended = 1,
                                  .oldestWaitMilliseconds = 1250.0, .draining = true};
  const MemoryAuditResult memoryAudit = audit(memoryPlan);
  return {.memoryPlan = std::move(memoryPlan),
          .identity = std::move(identity),
          .warmup = std::move(warmup),
          .memoryAudit = memoryAudit,
          .sample = {.engine = std::move(engine),
                     .resourceWait = wait,
                     .weights = {600.0, false, false, 2, 1},
                     .metrics = metrics,
                     .telemetry = executorTelemetry,
                     .metalMemory = metal,
                     .memoryGovernor = std::move(governor),
                     .aneFfn = aneFfn,
                     .thermalState = ThermalState::Fair,
                     .loopMaxTickMilliseconds = 1843.25,
                     .streamedTable = std::move(table),
                     .streamedExperts = experts,
                     .kvSpill = std::move(spill)}};
}

// The representative document and the golden copy of it that the server's
// reading of it is tested on (dev/tests/server/test_status_contract.py).
void testCleanRuntimeStatus(const char *goldenPath) {
  const StatusInputs status = representativeStatus();
  const std::string json = status.json();
  std::ifstream golden(goldenPath);
  const std::string expected{std::istreambuf_iterator<char>(golden), {}};
  require(golden && json + '\n' == expected,
          std::string(goldenPath) + " is not the status document, which is now:\n" + json);
  StatusInputs bf16 = status;
  bf16.identity.kvLayout = kv::Layout{16, 4, 256, kv::Format::BFloat16};
  const std::string bf16Status = bf16.json();
  require(bf16Status.find("\"format\":\"bf16\"") != std::string::npos &&
              bf16Status.find("\"scale_type\":\"none\"") != std::string::npos,
          "BF16 cache identity advertised INT8 storage");
  // Qwen4-35B-A3B's NVFP4 pages: its storage, quantization and E4M3 scales;
  // INT8's and BF16's documents as they were (the golden, above).
  StatusInputs nvfp4 = status;
  nvfp4.identity.kvLayout =
      kv::Layout{10, 2, 256, kv::Format::Nvfp4, 128, true, 0, 0, kv::Reads::SelectedBlocks};
  const std::string nvfp4Status = nvfp4.json();
  require(nvfp4Status.find("\"dtype\":\"e2m1_e4m3_scale_per_16_k_token_major_v_token_major\"") != std::string::npos &&
              nvfp4Status.find("\"format\":\"nvfp4\",\"quantization\":\"e2m1_block16\",\"scale_type\":\"float8_e4m3\","
                               "\"key_layout\":\"token_major\",\"value_layout\":\"token_major\"") != std::string::npos,
          "NVFP4 cache identity advertised another storage");
  StatusInputs q4 = status;
  q4.identity.kvLayout = kv::Layout{52, 2, 128, kv::Format::Q4, 0, false, 2047, 0x7777777777777};
  const std::string q4Status = q4.json();
  require(q4Status.find("\"dtype\":\"q4_gs32_zpf16_k_token_major_v_dimension_major_window_bf16\"") != std::string::npos &&
              q4Status.find("\"format\":\"q4_gs32_zpf16\",\"quantization\":\"affine_int4_group32\",\"scale_type\":\"float16\","
                            "\"key_layout\":\"token_major\",\"value_layout\":\"dimension_major\"") != std::string::npos,
          "Muse Q4 cache identity did not describe its full and windowed layers");
  // YaRN's factor, to the digits that read back as it, as a context of a
  // million tokens takes it, and its original window, which every key went
  // through; the rest of the document keeps its precision.
  StatusInputs yarn = status;
  yarn.identity.ropeScaling = {3.814697265625, 262144};
  std::string yarnExpected = json;
  const std::string unscaled = "\"rope_scaling\":null";
  yarnExpected.replace(yarnExpected.find(unscaled), unscaled.size(),
                       "\"rope_scaling\":{\"type\":\"yarn\",\"factor\":3.814697265625,"
                       "\"original_context_tokens\":262144}");
  require(yarn.json() == yarnExpected,
          "the cache identity did not report YaRN, or the status after it lost its precision");
  StatusInputs tokenMajor = status;
  tokenMajor.identity.kvLayout.valuesTokenMajor = true;
  const std::string tokenMajorStatus = tokenMajor.json();
  require(tokenMajorStatus.find("\"dtype\":\"q8s8_f32_scale_per_token_head_blocks_of_4_tokens_by_32_dimensions\"") !=
                  std::string::npos &&
              tokenMajorStatus.find("\"value_layout\":\"token_major\"") != std::string::npos,
          "token-major values were reported dimension-major");
  // The precision options a start ran at besides the KV format, which every
  // cached page and state was computed at (--cached-states, --activations).
  StatusInputs exact = status;
  exact.identity.cachedStates = "exact";
  exact.identity.activations = ops::Int8Activations::Off;
  const std::string exactStatus = exact.json();
  require(json.find("\"cached_states\":\"int8\",\"activations\":\"auto\"") != std::string::npos &&
              exactStatus.find("\"cached_states\":\"exact\",\"activations\":\"bf16\"") != std::string::npos,
          "the cache identity did not report the cached states' storage and the activations a start ran at");

  StatusInputs unmeasuredInputs = status;
  unmeasuredInputs.sample.telemetry = {};
  const std::string unmeasured = unmeasuredInputs.json();
  require(unmeasured.find("\"model_timing\":{\"scope\":\"model_lifetime\","
                          "\"prefill\":{\"last_gpu_ms\":0,\"last_wall_ms\":0,"
                          "\"total_gpu_ms\":0,\"total_wall_ms\":0},"
                          "\"decode\":{\"last_gpu_ms\":0,\"last_wall_ms\":0,"
                          "\"total_gpu_ms\":0,\"total_wall_ms\":0}}") !=
              std::string::npos,
          "status invented model timings from request metrics");
  require(unmeasured.find("\"verify_rows\":\"all\"") != std::string::npos,
          "status lost the rows decode cycles verify");
}

// Whole documents for the branches the representative one leaves out. A
// spilling target: the plan's kv_spill, readers not yet built, a Spill
// request, the Neural Engine split serving, SSD writes closed and two warmup
// steps memory-limited. A resident target with windows: no kv_spill or
// kv.window, no host telemetry, the idle release off, the split off, the
// streamed stores absent, SSD writes open, Metal failed with a reason that
// needs escaping after it created two pipelines while serving, YaRN, BF16
// token-major KV, no requests, no ledger accounts and one warmup step
// memory-limited.
std::vector<std::pair<const char *, StatusInputs>> statusVariants() {
  const StatusInputs representative = representativeStatus();

  StatusInputs spilling = representative;
  spilling.memoryPlan = plan(test::sparseKvLayout(), KvSpillPlan{.enabled = true,
                                                                 .densePages = 64,
                                                                 .windowPages = 65,
                                                                 .groupPages = 256,
                                                                 .slotBytes = 425'984,
                                                                 .laneSlots = 4'096,
                                                                 .hotFloorBytes = 408'944'640,
                                                                 .hotTargetBytes = 817'889'280,
                                                                 .hotLimitBytes = 1'635'778'560,
                                                                 .stagingBuffers = 2,
                                                                 .stagingBytes = 1'056'440'320,
                                                                 .indexRunwayBytes = 6'291'456,
                                                                 .floorTokens = 2'048,
                                                                 .floorBytes = 1'500'000'000,
                                                                 .memoryTokens = 300'000,
                                                                 .diskTokens = 400'000});
  spilling.memoryAudit = audit(spilling.memoryPlan);
  spilling.sample.kvSpill->blockCache.reset();
  spilling.sample.kvSpill->historyStream.reset();
  spilling.sample.engine.activeRequests[1].kvMode = engine::KvMode::Spill;
  spilling.sample.aneFfn = {AneFfnSnapshot::State::Split, "at share 0.41 for chunks of 640 rows or more", 0.41, 640, 3,
                     192, 1234.5};
  spilling.sample.engine.resources.kvTier.writesGated = engine::DiskWritesGate::Closed;
  spilling.warmup.decodeBatches[2] = WarmupStepStatus::MemoryLimited;
  spilling.warmup.decodeBatches[3] = WarmupStepStatus::MemoryLimited;

  constexpr uint64_t windowedLayers = [] {
    uint64_t layers = (uint64_t{1} << 48) - 4;
    for (uint32_t layer = 5; layer < 48; layer += 4)
      layers &= ~(uint64_t{1} << layer);
    return layers;
  }();
  StatusInputs resident = representative;
  resident.memoryPlan = plan(kv::Layout{49, 4, 128, kv::Format::Int8, 0, false, 512, windowedLayers});
  resident.memoryAudit = audit(resident.memoryPlan);
  resident.sample.kvSpill.reset();
  resident.sample.engine.resources.window.reset();
  resident.sample.engine.activeRequests.clear();
  resident.sample.memoryGovernor.hostTelemetry.reset();
  resident.sample.memoryGovernor.accounts.clear();
  resident.sample.weights.idleReleaseSeconds = std::numeric_limits<double>::infinity();
  resident.sample.aneFfn = {.reason = "as given"};
  resident.sample.streamedTable.reset();
  resident.sample.streamedExperts.reset();
  resident.sample.engine.resources.kvTier.writesGated = engine::DiskWritesGate::No;
  // An SSD cache the start asked for that its volume left off says why.
  resident.sample.engine.resources.kvTier.offReason =
      "1.3 GiB available on /System/Volumes/Data is too little beyond the 10.0 GiB it keeps free";
  resident.sample.metalHealthy = false;
  resident.sample.metalFailureReason = "command buffer \"decode\" failed:\n\tGPU timeout";
  resident.sample.pipelinesCreatedWhileServing = 2;
  resident.identity.ropeScaling = {3.814697265625, 262144};
  resident.identity.kvLayout = kv::Layout{16, 4, 256, kv::Format::BFloat16};
  resident.identity.kvLayout.valuesTokenMajor = true;
  resident.warmup.maximumPrefill = WarmupStepStatus::Pending;
  resident.warmup.compositeStateRestore = WarmupStepStatus::MemoryLimited;
  return {{"spilling", std::move(spilling)}, {"resident", std::move(resident)}};
}

void testStatusVariants(const char *goldenPath) {
  std::string documents;
  for (const auto &[name, inputs] : statusVariants())
    documents += std::string("{\"variant\":\"") + name + "\",\"status\":" + inputs.json() + "}\n";
  std::ifstream golden(goldenPath);
  const std::string expected{std::istreambuf_iterator<char>(golden), {}};
  require(golden && documents == expected,
          std::string(goldenPath) + " is not the variant documents, which are now:\n" + documents);
}

void testFixedMemoryStatus() {
  StatusSample sample;
  sample.memoryGovernor.limitBytes = kGiB;
  sample.metalMemory.allocatedBytes = kGiB;
  sample.engine.cancelled = 3;
  sample.metrics.prefillInputTokens = 4097;
  sample.residentLanes = 8;
  sample.engine.scheduler.decodeBatchesByWidth[7] = 1;
  require(runtimeStatusJson(sample).find("\"b8\":null") != std::string::npos,
          "an unpriced first cycle reported a timing residual");
  sample.engine.scheduler.decodeBatchesByWidth[7] = 13;
  sample.telemetry.stepResidualMilliseconds[7] = -0.5;
  const auto status = runtimeStatusJson(sample);
  require(status.find("\"ready\":true") != std::string::npos && status.find("\"cancelled\":3") != std::string::npos &&
              status.find("\"prefill_input_tokens\":4097") != std::string::npos &&
              status.find("\"memory_plan\"") == std::string::npos,
          "fixed-size target did not report real request counters and readiness");
  require(status.find("\"decode_batches_by_width\":{\"b1\":0,\"b2\":0,\"b3\":0,\"b4\":0,"
                      "\"b5\":0,\"b6\":0,\"b7\":0,\"b8\":13}") != std::string::npos &&
              status.find("\"step_residual_ms\":{\"b1\":null,\"b2\":null,\"b3\":null,\"b4\":null,"
                          "\"b5\":null,\"b6\":null,\"b7\":null,\"b8\":-0.5}") != std::string::npos,
          "resident status did not report every configured decode width");
  sample.metalMemory.allocatedBytes++;
  require(runtimeStatusJson(sample).find("\"ready\":false") != std::string::npos,
          "fixed-size target exceeded its memory budget");
  sample.metalMemory.allocatedBytes--;
  sample.memoryGovernor.pressure = MemoryPressure::Critical;
  require(runtimeStatusJson(sample).find("\"ready\":false") != std::string::npos,
          "critical pressure did not stop admission");
}

void testCurrentReadinessAndSimultaneousPeak() {
  const EngineMemoryPlan memoryPlan = plan();
  require(memoryPlan.breakdown().hardBudgetBytes == 23 * kGiB,
          "readiness regression requires a 23 GiB budget");
  WarmupReport warmup;
  warmup.maximumPrefill = WarmupStepStatus::Complete;
  warmup.decodeBatches.fill(WarmupStepStatus::Complete);
  warmup.compositeStateRestore = WarmupStepStatus::Complete;
  MemoryGovernorSnapshot governor;
  governor.hostMeasurementValid = true;
  governor.hostAvailableBytes = 8 * kGiB;
  governor.hostReserveBytes = 2 * kGiB;
  metal::MetalMemoryStats memory;
  // KV extents are ordinary allocations: their bytes are part of the
  // backend's current and peak bytes.
  memory.allocatedBytes = 22 * kGiB;
  memory.peakAllocatedBytes = 22 * kGiB;
  memory.deviceCurrentAllocatedBytes = 22 * kGiB;
  memory.devicePeakAllocatedBytes = 22 * kGiB;
  auto status = [&] {
    return statusOf(memoryPlan, {.metalMemory = memory, .memoryGovernor = governor}, warmup, audit(memoryPlan));
  };
  const std::string healthy = status();
  require(healthy.find("\"ready\":true") != std::string::npos &&
              healthy.find("\"peak_bytes\":" + std::to_string(22 * kGiB)) !=
                  std::string::npos,
          "allocations within the budget were not ready or lost their peak");

  memory.allocatedBytes = 24 * kGiB;
  memory.peakAllocatedBytes = 24 * kGiB;
  memory.deviceCurrentAllocatedBytes = 24 * kGiB;
  memory.devicePeakAllocatedBytes = 24 * kGiB;
  require(status().find("\"ready\":false") != std::string::npos,
          "current over-budget allocation was marked ready");
  memory.allocatedBytes = 22 * kGiB;
  memory.deviceCurrentAllocatedBytes = 22 * kGiB;
  const std::string recovered = status();
  require(recovered.find("\"ready\":true") != std::string::npos &&
              recovered.find("\"peak_bytes\":" + std::to_string(24 * kGiB)) !=
                  std::string::npos,
          "historical overage permanently poisoned recovered readiness");

  // Reaching the host reserve is a warning: growth pauses and cache is shed
  // while requests keep running, so the server stays ready. Only the
  // governor's critical verdict marks it not ready.
  governor.hostAvailableBytes = 2 * kGiB;
  governor.pressure = MemoryPressure::Warning;
  governor.hostGrowthAllowed = false;
  require(status().find("\"ready\":true") != std::string::npos,
          "reaching the host reserve under warning marked the server not ready");
  governor.hostAvailableBytes = 1 * kGiB;
  governor.pressure = MemoryPressure::Critical;
  require(status().find("\"ready\":false") != std::string::npos,
          "critical memory pressure was marked ready");
  governor.hostAvailableBytes = 8 * kGiB;
  governor.pressure = MemoryPressure::Normal;
  governor.hostGrowthAllowed = true;
}

void testWarmupStepsReportMeasurementTruth() {
  const EngineMemoryPlan memoryPlan = plan();
  WarmupReport warmup;
  warmup.maximumPrefill = WarmupStepStatus::Complete;
  warmup.prefillRowClasses = WarmupStepStatus::Complete;
  warmup.decodeBatches.fill(WarmupStepStatus::Complete);
  warmup.compositeStateRestore = WarmupStepStatus::Complete;
  MemoryGovernorSnapshot governor;
  governor.hostMeasurementValid = true;
  governor.hostAvailableBytes = 8 * kGiB;
  governor.hostReserveBytes = 2 * kGiB;
  auto status = [&] {
    return statusOf(memoryPlan, {.memoryGovernor = governor}, warmup, audit(memoryPlan));
  };
  require(status().find("\"memory_limited_steps\":[]") != std::string::npos,
          "fully measured warmup listed a memory-limited step");

  struct OptionalStep {
    WarmupStepStatus *state;
    const char *name;
  };
  const OptionalStep optional[] = {
      {&warmup.decodeBatches[1], "decode_b2"},
      {&warmup.decodeBatches[2], "decode_b3"},
      {&warmup.decodeBatches[3], "decode_b4"},
      {&warmup.compositeStateRestore, "composite_state_restore"},
  };
  for (const auto &step : optional) {
    const std::string key = std::string("\"") + step.name + "\":";
    *step.state = WarmupStepStatus::Pending;
    const std::string pending = status();
    require(pending.find(key + "false") != std::string::npos &&
                pending.find("\"memory_limited_steps\":[]") != std::string::npos,
            "unexecuted optional warmup was treated as memory-limited");

    *step.state = WarmupStepStatus::MemoryLimited;
    const std::string limited = status();
    require(limited.find(key + "false") != std::string::npos &&
                limited.find(std::string("\"memory_limited_steps\":[\"") +
                             step.name + "\"]") != std::string::npos,
            "memory-limited warmup was reported as measured or not listed");

    *step.state = WarmupStepStatus::Complete;
    require(status().find(key + "true") != std::string::npos,
            "completed optional warmup was not reported as measured");
  }
  for (const auto &step : optional)
    *step.state = WarmupStepStatus::MemoryLimited;
  const std::string limited = status();
  require(limited.find("\"memory_limited_steps\":[\"decode_b2\",\"decode_b3\","
                       "\"decode_b4\",\"composite_state_restore\"]") !=
                  std::string::npos &&
              limited.find("\"decode_b1\":true") != std::string::npos,
          "single-lane status omitted or mislabeled memory-limited steps");
  // A decode width the start does not measure is prepared without a step.
  warmup.decodeBatches[1] = WarmupStepStatus::Prepared;
  const std::string prepared = status();
  require(prepared.find("\"decode_b2\":false") != std::string::npos &&
              prepared.find("\"prepared_steps\":[\"decode_b2\"]") != std::string::npos &&
              prepared.find("\"memory_limited_steps\":[\"decode_b3\",\"decode_b4\",\"composite_state_restore\"]") !=
                  std::string::npos,
          "a prepared decode width was reported as run, memory-limited or not listed");
}

void testMemoryPressureTelemetry() {
  const EngineMemoryPlan memoryPlan = plan();
  MemoryGovernorSnapshot governor;
  governor.limitBytes = 10 * kGiB;
  governor.headroomBytes = 5 * kGiB;
  governor.hostMeasurementValid = true;
  governor.hostAvailableBytes = 2 * kGiB;
  governor.hostReserveBytes = 2 * kGiB;
  governor.pressure = MemoryPressure::Critical;
  governor.hostGrowthAllowed = false;
  auto status = [&] {
    return statusOf(memoryPlan, {.memoryGovernor = governor});
  };
  const std::string hostLimited = status();
  require(hostLimited.find("\"memory_pressure\":\"critical\"") !=
                  std::string::npos &&
              hostLimited.find("\"system_pressure\":\"normal\"") !=
                  std::string::npos &&
              hostLimited.find("\"headroom_bytes\":" + std::to_string(5 * kGiB)) !=
                  std::string::npos &&
              hostLimited.find("\"host_headroom_bytes\":0") != std::string::npos &&
              hostLimited.find("\"growth_allowed\":false") != std::string::npos,
          "host shortage was hidden by unused engine budget or OS Normal");
  governor.systemPressure = MemoryPressure::Warning;
  governor.pressure = MemoryPressure::Warning;
  require(status().find("\"system_pressure\":\"warning\"") != std::string::npos,
          "OS pressure was not exposed independently");
  governor.hostMeasurementValid = false;
  governor.hostAvailableBytes = 0;
  governor.pressure = MemoryPressure::Critical;
  require(status().find("\"host_measurement_valid\":false") != std::string::npos,
          "missing host measurement was reported as a valid zero");
  require(status().find("\"host_telemetry\":null") != std::string::npos,
          "host telemetry macOS did not report was reported as zeros");
}

void testResourceWaitDiagnostics() {
  ResourceWaitSnapshot wait{.memory = 2, .concurrency = 1, .heldBehindRefusal = 4,
                            .restoring = 1, .suspended = 1,
                            .oldestWaitMilliseconds = 1250.0, .stalledWaitMilliseconds = 250.0,
                            .draining = true};
  const auto memoryPlan = plan();
  const std::string json = statusOf(memoryPlan, {.resourceWait = wait});
  require(json.find("\"admission\":{\"waiting\":3,\"waiting_memory\":2,"
                    "\"waiting_concurrency\":1,\"held_behind_refusal\":4,\"restoring\":1,"
                    "\"suspended\":1,\"draining\":true,"
                    "\"oldest_wait_ms\":1250,\"stalled_wait_ms\":250},\"loop\":{\"max_tick_ms\":0,\"stall_budget_ms\":30000,") !=
              std::string::npos,
          "resource wait summary is missing or inaccurate");
  const std::string ticked = statusOf(memoryPlan, {.resourceWait = wait, .loopMaxTickMilliseconds = 1843.25});
  require(ticked.find("\"loop\":{\"max_tick_ms\":1843.25,\"stall_budget_ms\":30000,\"tick_host_ms\":{\"p50\":0,"
                      "\"p95\":0,\"p99\":0,\"max\":0,\"total\":0,\"samples\":0}}") != std::string::npos,
          "the loop's longest tick, its stall budget or its ticks' host time is missing");
  // A measurement that is not finite is null, and the rest of the document
  // still reads.
  for (const double unmeasured :
       {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
    const std::string json = statusOf(memoryPlan, {.resourceWait = wait, .loopMaxTickMilliseconds = unmeasured});
    require(json.find("\"loop\":{\"max_tick_ms\":null,\"stall_budget_ms\":30000,") != std::string::npos &&
                json.find(":nan") == std::string::npos && json.find(":-nan") == std::string::npos &&
                json.find(":inf") == std::string::npos && json.find(":-inf") == std::string::npos,
            "a loop tick that is not finite is not null: " + json);
  }
}

// The weights' idle release, null with --idle-release off, whether they are
// released and whether a restore is under way, how often they were written
// back and how often a restore gave up.
void testWeightsStatus() {
  const auto memoryPlan = plan();
  const auto status = [&](WeightsSnapshot weights) {
    return statusOf(memoryPlan, {.weights = weights});
  };
  require(status({600.0, true, false, 2, 1})
                  .find("\"weights\":{\"idle_release_seconds\":600,\"released\":true,"
                        "\"restoring\":false,\"restores\":2,\"restore_failures\":1}") !=
              std::string::npos,
          "the weights' status is missing or inaccurate");
  require(status({600.0, true, true, 2, 1})
                  .find("\"released\":true,\"restoring\":true,") != std::string::npos,
          "a restore under way is missing from the weights' status");
  require(status({1234567.5, false, false, 0}).find("\"idle_release_seconds\":1234567.5,") !=
              std::string::npos,
          "the idle release lost precision");
  require(status({std::numeric_limits<double>::infinity(), false, false, 0})
                  .find("\"weights\":{\"idle_release_seconds\":null,\"released\":false,"
                        "\"restoring\":false,\"restores\":0,\"restore_failures\":0}") !=
              std::string::npos,
          "an idle release that is off is not null");
}

// Streamed routed experts' store (--expert-memory): null without one; with
// one its cap and floor, its live chunks and those at the cap, its shrinks
// and regrows, its live arena, staging, slots, residency, loads, hit rate,
// the latencies of its host steps' round trips, the line of its loads' work
// against their reads (the loads on it, a miss's price, its slope, and a
// load's own work at that price) and its failure. An added field: the
// schema version stays.
void testStreamedExpertsStatus() {
  const auto memoryPlan = plan();
  const auto status = [&](const std::optional<model::ExpertStoreStats> &experts) {
    return statusOf(memoryPlan, {.streamedExperts = experts});
  };
  require(status(std::nullopt).find(",\"streamed_experts\":null,") != std::string::npos,
          "a model without streamed experts does not report null");
  model::ExpertStoreStats experts{.capBytes = 18602770432,
                                  .floorBytes = 15837691904,
                                  .capChunks = 4,
                                  .chunks = 3,
                                  .arenaBytes = 17179869184,
                                  .stagingBytes = 452984832,
                                  .slots = 8192,
                                  .experts = 25088,
                                  .resident = 8000,
                                  .slotBytes = {2'097'152, 1'048'576},
                                  .shrinks = 2,
                                  .regrows = 1};
  experts.uses[1] = {.loads = 480,
                     .routed = 4000,
                     .read = 1000,
                     .prefetched = 600,
                     .readAhead = 900,
                     .readBytes = 1973000000,
                     .pickup = {.count = 500, .totalMilliseconds = 11.5, .maximumMilliseconds = 0.09,
                                .p50Milliseconds = 0.032, .p95Milliseconds = 0.032, .p99Milliseconds = 0.064},
                     .work = {.count = 500, .totalMilliseconds = 240, .maximumMilliseconds = 9.5,
                              .p50Milliseconds = 0.512, .p95Milliseconds = 2.048, .p99Milliseconds = 8.192},
                     .resume = {.count = 500, .totalMilliseconds = 48.5, .maximumMilliseconds = 12.5,
                                .p50Milliseconds = 0.128, .p95Milliseconds = 0.128, .p99Milliseconds = 16.384}};
  experts.failure = "injected";
  const std::string none = "{\"p50\":0,\"p95\":0,\"p99\":0,\"max\":0,\"total\":0,\"samples\":0}";
  require(status(experts).find(
              "\"streamed_experts\":{\"cap_bytes\":18602770432,\"floor_bytes\":15837691904,\"chunks\":3,"
              "\"cap_chunks\":4,\"shrinks\":2,\"regrows\":1,\"arena_bytes\":17179869184,"
              "\"staging_bytes\":452984832,\"slots\":8192,"
              "\"experts\":25088,\"resident\":8000,\"slot_bytes\":[2097152,1048576],\"prefill\":{\"loads\":0,\"routed\":0,\"read\":0,\"prefetched\":0,"
              "\"read_ahead\":0,\"hit_rate\":0,\"read_bytes\":0,\"host_steps\":{\"pickup_ms\":" +
              none + ",\"work_ms\":" + none + ",\"resume_ms\":" + none +
              "}},"
              "\"decode\":{\"loads\":480,\"routed\":4000,\"read\":1000,\"prefetched\":600,"
              "\"read_ahead\":900,\"hit_rate\":0.75,\"read_bytes\":1973000000,\"host_steps\":"
              "{\"pickup_ms\":{\"p50\":0.032,\"p95\":0.032,\"p99\":0.064,\"max\":0.09,\"total\":11.5,"
              "\"samples\":500},\"work_ms\":{\"p50\":0.512,\"p95\":2.048,\"p99\":8.192,\"max\":9.5,"
              "\"total\":240,\"samples\":500},\"resume_ms\":{\"p50\":0.128,\"p95\":0.128,\"p99\":16.384,"
              "\"max\":12.5,\"total\":48.5,\"samples\":500}}},\"failure\":\"injected\"}") != std::string::npos,
          "streamed experts' status differs");
  // Both uses' reads count among the weights' reads beside the SSD cache's.
  experts.uses[0].readBytes = 27000;
  require(status(experts).find("\"weights_read_bytes\":1973027000,") != std::string::npos,
          "the streamed experts' reads are not the disk's weights_read_bytes");
}

// A target whose KV can spill reports what spilling does under kv_spill,
// and each active request's kv_mode; one whose KV stays in memory reports
// neither, as before (its plan's kv_spill is null). The pages that hold only their
// index are the pool's pages of that form in use, each a spilled block's,
// which a request holds as the cache does: counted once. An added section:
// the schema version stays.
void testKvSpillStatus() {
  engine::EngineSnapshot engine;
  engine.activeRequests = {{.id = 7, .phase = engine::Phase::Decode, .promptTokens = 4096, .maxNewTokens = 256},
                           {.id = 9,
                            .phase = engine::Phase::Decode,
                            .promptTokens = 1'000'000,
                            .promptProcessed = 1'000'000,
                            .maxNewTokens = 512,
                            .kvMode = engine::KvMode::Spill}};
  // That one spilled, 7 others did after they converted, the quota bounded
  // the output of 6, 4 of them converted, and 5 ended at that bound, 2 of
  // them converted; one was refused for want of quota, and another start
  // waits for it. The counts differ, so one reported under another's key
  // fails.
  engine.spill = {.spill = 1,
                  .resident = 3,
                  .converted = 7,
                  .bounded = 6,
                  .lengthEnds = 5,
                  .convertedBounded = 4,
                  .convertedLengthEnds = 2,
                  .refusedQuota = 1};
  // 31,250 of its pages hold only their index, of 24 KiB, and a free extent of
  // them is the runway.
  engine.resources.pool.index = {.pagesAllocated = 31'506,
                                 .pagesFree = 256,
                                 .pagesActive = 31'250,
                                 .pagesPrefix = 31'250,
                                 .allocatedBytes = 31'506 * 24'576ULL};
  ResourceWaitSnapshot wait;
  wait.diskQuota = 1;
  StatusSample::KvSpill spill;
  spill.cache = {.spilledPages = 31'250,
                 .spilledBytes = 13'312'000'000,
                 .writeThroughPages = 31'250,
                 .writeThroughBytes = 13'312'000'000,
                 .writeThroughInFlight = 3,
                 .spillMoves = 31'250,
                 .releases = 3,
                 .releasedPages = 1'536,
                 .indexRestores = 12,
                 .wholeRestores = 2,
                 .restore = {.count = 2, .totalMilliseconds = 1.5, .maximumMilliseconds = 1, .p50Milliseconds = 0.5,
                             .p95Milliseconds = 1, .p99Milliseconds = 1},
                 .activeLimitBytes = 32 * kGiB,
                 .heldBytes = 13'312'000'000,
                 .committedBytes = 55'000'000};
  spill.blockCache = model::KvBlockCacheStats{.bytes = 408'944'640,
                                              .targetBytes = 408'944'640,
                                              .floorBytes = 408'944'640,
                                              .slotsPerLayer = 8'192,
                                              .lanes = 1,
                                              .reads = {.resolves = 24,
                                                        .entries = 98'304,
                                                        .paged = 1'024,
                                                        .hits = 60'000,
                                                        .misses = 37'280,
                                                        .ghostHits = 512,
                                                        .readBytes = 310'000'000}};
  // Two commands read 24 layers' history in 5 s.
  spill.historyStream = model::KvHistoryStreamStats{
      .commands = 2,
      .layers = 24,
      .pages = 750'000,
      .bytes = 24'960'000'000,
      .stagingBytes = 1'056'440'320,
      .buffers = 2,
      .read = {.count = 24, .totalMilliseconds = 5'000, .maximumMilliseconds = 250, .p50Milliseconds = 262.144,
               .p95Milliseconds = 262.144, .p99Milliseconds = 262.144}};
  const auto status = [&](const EngineMemoryPlan &memoryPlan, const std::optional<StatusSample::KvSpill> &kvSpill) {
    return statusOf(memoryPlan, {.engine = engine, .resourceWait = wait, .kvSpill = kvSpill});
  };
  const std::string resident = status(plan(), std::nullopt);
  const size_t planned = resident.find("\"kv_spill\":null");
  require(planned < resident.find("\"memory_actual\"") &&
              resident.find("\"kv_spill\"", planned + 1) == std::string::npos &&
              resident.find("\"kv_mode\"") == std::string::npos,
          "a target whose KV stays in memory reported spilling");
  const std::string json = status(plan(test::sparseKvLayout()), spill);
  require(json.find("\"id\":7,") < json.find("\"kv_mode\":\"resident\"") &&
              json.find("\"id\":9,") < json.find("\"kv_mode\":\"spill\""),
          "the active requests' KV modes are missing");
  const std::string none = "{\"p50\":0,\"p95\":0,\"p99\":0,\"max\":0,\"total\":0,\"samples\":0}";
  const std::string expected =
      "\"kv_spill\":{\"requests\":{\"spill\":1,\"resident\":3,\"converted\":7,\"bounded\":6,\"length_ends\":5,"
      "\"converted_bounded\":4,\"converted_length_ends\":2,\"refused\":{\"quota\":1,\"write_budget\":0,"
      "\"closed\":0},\"waiting_quota\":1},\"pages\":{\"index\":31250,"
      "\"index_bytes\":768000000,\"spilled\":31250,\"spilled_bytes\":13312000000},\"write_through\":{\"pages\":31250,"
      "\"bytes\":13312000000,\"in_flight\":3,\"failures\":0,\"paused\":false},\"spill_moves\":31250,\"unspills\":0,"
      "\"releases\":3,\"released_pages\":1536,\"rewrites\":0,\"restores\":{\"index_pages\":12,\"whole_pages\":2,"
      "\"ms\":{\"p50\":0.5,\"p95\":1,\"p99\":1,\"max\":1,\"total\":1.5,\"samples\":2}},\"quota\":"
      "{\"active_limit_bytes\":34359738368,\"held_bytes\":13312000000,\"committed_bytes\":55000000,"
      "\"revoked\":0},\"index_runway_bytes\":6291456,\"block_cache\":"
      "{\"bytes\":408944640,\"target_bytes\":408944640,\"floor_bytes\":408944640,\"slots_per_layer\":8192,\"lanes\":1,"
      "\"resolves\":24,\"entries\":98304,\"paged\":1024,\"hits\":60000,\"read\":37280,\"hit_rate\":0.6167763158,"
      "\"ghost_hits\":512,\"read_bytes\":310000000,\"read_failures\":0,\"resolve_ms\":" +
      none + ",\"read_ms\":" + none + ",\"host_steps\":{\"pickup_ms\":" + none + ",\"work_ms\":" + none +
      ",\"resume_ms\":" + none +
      "}},\"history_stream\":{\"commands\":2,\"layers\":24,\"pages\":750000,"
      "\"bytes\":24960000000,\"staging_bytes\":1056440320,\"buffers\":2,\"read_ms\":{\"p50\":262.144,"
      "\"p95\":262.144,\"p99\":262.144,\"max\":250,\"total\":5000,\"samples\":24},\"wait_ms\":" +
      none + "}}";
  require(json.find(expected) != std::string::npos, "the spilling target's kv_spill differs:\n" + json);
  // The spilled K/V the block cache and the history stream read is part of the SSD cache's reads.
  require(json.find("\"spilled_kv_read_bytes\":25270000000,") != std::string::npos,
          "the spilled K/V reads are not the disk's spilled_kv_read_bytes:\n" + json);
}

// A windowed target's KV reports its window under kv.window: the pages a
// row's window and a state's tail read, the blocks states' tails hold, and
// the blocks that took the page of a writer that computed them again.
// Another target reports none.
void testKvWindowStatus() {
  engine::EngineSnapshot engine;
  engine.resources.pool = {{.pagesAllocated = 1024, .pagesFree = 124, .pagesActive = 300, .pagesPrefix = 700}};
  const auto status = [&] {
    return statusOf(plan(), {.engine = engine});
  };
  require(status().find("\"window_pages\"") == std::string::npos, "a target without a window reported one");
  engine.resources.window =
      engine::KvWindowSnapshot{.windowPages = 16, .pinnedBlocks = 48, .windowUnits = 52, .upgrades = 3, .refusedStates = 1};
  require(status().find("\"window\":{\"window_pages\":16,\"pinned_blocks\":48,\"window_units\":52,\"upgrades\":3,"
                        "\"refused_states\":1}") !=
              std::string::npos,
          "a windowed target's kv.window differs:\n" + status());
}

// A streamed table's store (--ple-memory): null without one; with one its
// memory, per use its stages, rows, hit rate, stages and rows read through
// the file cache and stage latencies, its reads, prefetches, the spans it
// reads through the file cache (null without them) and failure. An added
// field: the schema version stays.
void testStreamedTableStatus() {
  const auto memoryPlan = plan();
  const auto status = [&](const std::optional<model::SparseRowStats> &table) {
    return statusOf(memoryPlan, {.streamedTable = table});
  };
  require(status(std::nullopt).find(",\"streamed_table\":null,") != std::string::npos,
          "a model without a streamed table does not report null");
  model::SparseRowStats table;
  table.table = "per_layer_token_embd.weight";
  table.tableBytes = 28800138240;
  table.cacheBytes = 2147483648;
  table.cacheCapacityRows = 18000000;
  table.cachedRows = 1200;
  table.uses[1] = {10, 1280, 1000, 750, 250, {10, 12.5, 3.25, 1.024, 2.048, 4.096}, 8, 6, 190};
  table.readBytes = 22500;
  table.prefetchRequestedRows = 32768;
  table.prefetchReadRows = 30000;
  table.poisoned = true;
  table.failure = "injected";
  require(status(table).find("\"prefetch_dropped_rows\":0,\"file_cache\":null,\"poisoned\":true,") !=
              std::string::npos,
          "a streamed table that reads nothing through the file cache does not report null for it");
  table.fileCache = model::CachedSpansStats{.bytes = 1279262720, .cached = true, .samples = 42, .drops = 1};
  const std::string json = status(table);
  require(json.find("\"streamed_table\":{\"table\":\"per_layer_token_embd.weight\",\"table_bytes\":28800138240,"
                    "\"cache_bytes\":2147483648,\"cache_capacity_rows\":18000000,\"cached_rows\":1200,"
                    "\"evictions\":0,\"prefill\":{\"stages\":0,") != std::string::npos &&
              json.find("\"decode\":{\"stages\":10,\"requested_rows\":1280,\"unique_rows\":1000,"
                        "\"hit_rows\":750,\"read_rows\":250,\"hit_rate\":0.75,\"read_stages\":8,"
                        "\"cached_stages\":6,\"cached_read_rows\":190,\"stage_ms\":{\"p50\":1.024,"
                        "\"p95\":2.048,\"p99\":4.096,\"max\":3.25,\"total\":12.5,\"samples\":10}}") !=
                  std::string::npos &&
              json.find("\"read_errors\":0,\"read_ms\":{\"p50\":0,\"p95\":0,\"p99\":0,\"max\":0,\"total\":0,"
                        "\"samples\":0},\"prefetch_requested_rows\":32768,") != std::string::npos &&
              json.find("\"prefetch_read_rows\":30000,\"prefetch_dropped_rows\":0,\"file_cache\":{\"bytes\":"
                        "1279262720,\"cached\":true,\"samples\":42,\"drops\":1},\"poisoned\":true,"
                        "\"failure\":\"injected\"}") != std::string::npos &&
              json.find("\"weights_read_bytes\":22500,") != std::string::npos,
          "the streamed table's status is missing or inaccurate");
}

// The prefill FFN's Neural Engine split: off with the start's reason and no
// share, serving with the start's, stopped with why, and what it ran beside
// the chunks the GPU ran again.
void testAneFfnStatus() {
  const auto memoryPlan = plan();
  const auto status = [&](const AneFfnSnapshot &split, uint64_t reruns) {
    model::ModelTelemetry telemetry;
    telemetry.aneFfnReruns = reruns;
    return statusOf(memoryPlan, {.telemetry = telemetry, .aneFfn = split});
  };
  require(status({.reason = "as given"}, 0)
                  .find("\"ane_ffn\":{\"state\":\"off\",\"share\":0,\"minimum_rows\":0,"
                        "\"reason\":\"as given\",\"split_commands\":0,\"reruns\":0,\"ane_ms\":0,"
                        "\"evaluations\":0},\"kv\":") != std::string::npos,
          "a split the start left off is missing or inaccurate");
  require(status({AneFfnSnapshot::State::Split, "at share 0.41 for chunks of 640 rows or more", 0.41, 640, 3,
                  192, 1234.5},
                 0)
                  .find("\"ane_ffn\":{\"state\":\"split\",\"share\":0.41,\"minimum_rows\":640,"
                        "\"reason\":\"at share 0.41 for chunks of 640 rows or more\",\"split_commands\":3,"
                        "\"reruns\":0,\"ane_ms\":1234.5,\"evaluations\":192}") != std::string::npos,
          "a split that serves is missing or inaccurate");
  require(status({AneFfnSnapshot::State::Stopped,
                  "losing to the GPU alone (19.4 ms on the Neural Engine per 2048-row layer against 19.0 ms "
                  "on the GPU alone)",
                  0.26, 1037, 8, 512, 9932.8},
                 0)
                  .find("\"state\":\"stopped\",\"share\":0.26,\"minimum_rows\":1037,\"reason\":\"losing "
                        "to the GPU alone (19.4 ms on the Neural Engine per 2048-row layer against 19.0 ms on the "
                        "GPU alone)\",\"split_commands\":8,\"reruns\":0,\"ane_ms\":9932.8,"
                        "\"evaluations\":512}") != std::string::npos,
          "a split the breaker stopped is missing or inaccurate");
  require(status({AneFfnSnapshot::State::Stopped, "an evaluation failed", 0.26, 1037, 2, 128, 100.0}, 1)
                  .find("\"reason\":\"an evaluation failed\",\"split_commands\":2,\"reruns\":1,") !=
              std::string::npos,
          "a split that failed lost its rerun");
}

// The thermal state beside the memory pressure, in each of its spellings; a
// hot Mac serves slower but stays ready.
void testThermalStateStatus() {
  const auto memoryPlan = plan();
  const auto status = [&](ThermalState state) {
    return statusOf(memoryPlan, {.thermalState = state});
  };
  for (const auto &[state, name] :
       {std::pair{ThermalState::Nominal, "nominal"}, std::pair{ThermalState::Fair, "fair"},
        std::pair{ThermalState::Serious, "serious"},
        std::pair{ThermalState::Critical, "critical"}}) {
    const std::string json = status(state);
    require(json.find("\"memory_pressure\":\"normal\",\"thermal_state\":\"" +
                      std::string(name) + "\",\"admission\":") != std::string::npos,
            std::string("the thermal state ") + name + " is missing or misspelled");
    require(json.find("\"ready\":true") != std::string::npos,
            std::string("the thermal state ") + name + " made the engine unready");
  }
}

// The log names the thermal state once per change: a start at nominal says
// nothing, a warm start names its state, and a repeat says nothing.
void testThermalStateTransitions() {
  ThermalStateReporter cool;
  require(cool.update(ThermalState::Nominal).empty() &&
              cool.state() == ThermalState::Nominal,
          "a start at nominal was logged");
  require(cool.update(ThermalState::Fair) == "Thermal state: nominal → fair" &&
              cool.update(ThermalState::Fair).empty() &&
              cool.update(ThermalState::Serious) == "Thermal state: fair → serious" &&
              cool.update(ThermalState::Nominal) == "Thermal state: serious → nominal" &&
              cool.state() == ThermalState::Nominal,
          "a thermal transition was not logged once");
  ThermalStateReporter warm;
  require(warm.state() == ThermalState::Nominal &&
              warm.update(ThermalState::Serious) == "Thermal state: serious" &&
              warm.state() == ThermalState::Serious &&
              warm.update(ThermalState::Serious).empty(),
          "a warm start was not logged once");
}

// The server reads the runtime's stderr from a pipe, which, once full, keeps a
// write whole only up to PIPE_BUF (512 bytes on macOS): 8 threads write lines
// of 2 KiB at once while the reader drains the pipe 256 bytes at a time, and
// every line arrives whole.
void testStderrLinesStayWhole() {
  int ends[2];
  require(::pipe(ends) == 0, "no pipe");
  const int saved = ::dup(STDERR_FILENO);
  ::dup2(ends[1], STDERR_FILENO);
  ::close(ends[1]);
  std::string received;
  std::thread reader([&] {
    char chunk[256];
    for (ssize_t got; (got = ::read(ends[0], chunk, sizeof chunk)) > 0;) {
      received.append(chunk, static_cast<size_t>(got));
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
  });
  std::vector<std::thread> writers;
  for (int writer = 0; writer < 8; ++writer)
    writers.emplace_back([writer] {
      for (int line = 0; line < 50; ++line)
        writeStderrLine("writer " + std::to_string(writer) + " line " +
                        std::to_string(line) + ' ' + std::string(2048, char('a' + writer)));
    });
  for (std::thread &writer : writers)
    writer.join();
  // The pipe's last write end closes: the reader reads to its end.
  ::dup2(saved, STDERR_FILENO);
  ::close(saved);
  reader.join();
  ::close(ends[0]);
  std::istringstream lines(received);
  const std::regex head("writer ([0-7]) line [0-9]+ ");
  int count = 0;
  for (std::string line; std::getline(lines, line); ++count) {
    std::smatch parts;
    require(std::regex_search(line, parts, head, std::regex_constants::match_continuous) &&
                line.substr(parts.length(0)) ==
                    std::string(2048, char('a' + std::stoi(parts[1].str()))),
            "a stderr line was broken");
  }
  require(count == 8 * 50, "stderr lines were lost or merged");
}

// A notice carries the time first, as the server's console lines do, and
// stays on its line: an exception message's newline becomes a space.
void testNoticesCarryTheTime() {
  const std::string notice = capturedStderr([] {
    logLine("Weights restored in ", std::fixed, std::setprecision(2), 1.5,
            " s (first line\nsecond line)");
  });
  require(std::regex_match(notice,
                           std::regex("[0-9]{2}:[0-9]{2}:[0-9]{2} Weights restored in "
                                      "1\\.50 s \\(first line second line\\)\n")),
          "a notice did not carry the time on one line: " + notice);
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 3) {
    std::cerr << "usage: " << argv[0] << " status_golden.json status_variants_golden.jsonl\n";
    return 2;
  }
  try {
    testCleanRuntimeStatus(argv[1]);
    testStatusVariants(argv[2]);
    testFixedMemoryStatus();
    testCurrentReadinessAndSimultaneousPeak();
    testWarmupStepsReportMeasurementTruth();
    testMemoryPressureTelemetry();
    testResourceWaitDiagnostics();
    testWeightsStatus();
    testAneFfnStatus();
    testStreamedTableStatus();
    testStreamedExpertsStatus();
    testKvSpillStatus();
    testKvWindowStatus();
    testThermalStateStatus();
    testThermalStateTransitions();
    testStderrLinesStayWhole();
    testNoticesCarryTheTime();
    std::cout << "runtime status tests passed\n";
    return EXIT_SUCCESS;
  } catch (const std::exception &error) {
    std::cerr << "runtime status tests failed: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
}
