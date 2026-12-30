#include "TestChecks.hpp"
#include "TestImmediateTicket.hpp"
#include "TestKvPool.hpp"
#include "Supervision.hpp"
#include "engine/Bootstrap.hpp"
#include "metal/MetalBackend.hpp"
#include "model/ModelDescriptor.hpp"
#include "TestModel.hpp"
#include "ane/Program.hpp"

#include <algorithm>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace splash;
using namespace splash::engine;

using splash::test::rejects;
using splash::test::require;

// The identity reports the loaded model's digests in lowercase hex and the
// KV layout as loaded; a malformed digest or a missing build id fails before
// anything is served.
void testRuntimeCacheIdentityReportsTheLoadedModel() {
  constexpr kv::Layout int8Layout{16, 4, 256};
  constexpr kv::Layout bf16Layout{16, 4, 256, kv::Format::BFloat16};
  const std::string combined(64, 'A');
  const std::string target(64, 'c');
  const engine::RuntimeCacheIdentity int8 =
      engine::makeRuntimeCacheIdentity(combined, target, "build", int8Layout, {});
  require(int8.modelLayoutSha256 == std::string(64, 'a') &&
              int8.targetModelSha256 == target && int8.buildId == "build" &&
              int8.kvLayout == int8Layout,
          "the cache identity did not report the loaded model");
  const engine::RuntimeCacheIdentity bf16 =
      engine::makeRuntimeCacheIdentity(combined, target, "build", bf16Layout, {});
  require(bf16.kvLayout == bf16Layout && bf16.kvLayout.format != int8.kvLayout.format,
          "the cache identity did not report the KV format");
  const auto identity = [&](std::string_view combinedDigest, std::string_view targetDigest,
                            std::string_view build) {
    static_cast<void>(
        engine::makeRuntimeCacheIdentity(combinedDigest, targetDigest, build, int8Layout, {}));
  };
  rejects([&] { identity(std::string(63, 'a'), target, "build"); },
          "manifest SHA-256 must contain exactly 64 hex characters",
          "a digest of 63 characters was accepted");
  rejects([&] { identity(combined, std::string(63, 'c') + 'g', "build"); },
          "manifest SHA-256 is not hexadecimal", "a digest that is not hexadecimal was accepted");
  rejects([&] { identity(combined, target, ""); }, "runtime build id is required",
          "an empty build id was accepted");
}

DeviceCapabilities device() {
  DeviceCapabilities result;
  result.deviceName = "bootstrap-test";
  result.appleGpuFamily = 9;
  result.macosMajor = 26;
  result.macosMinor = 4;
  result.physicalMemoryBytes = 32 * kGiB;
  result.recommendedMaxWorkingSetBytes = 24 * kGiB;
  result.maxBufferLengthBytes = 16 * kGiB;
  result.maxThreadgroupMemoryBytes = 32 * 1024;
  result.maxThreadgroupWidth = 1024;
  result.hasUnifiedMemory = true;
  return result;
}

EngineMemoryPlan memoryPlan() {
  return test::requireMemoryPlan(
      device(), test::modelMemoryProfile(2 * kGiB, 1 * kGiB, 1 * kGiB));
}

ActualMemoryReport validActual(const EngineMemoryPlan &plan,
                               std::optional<uint64_t> kvBytes = std::nullopt) {
  const auto &budget = plan.breakdown();
  ActualMemoryReport actual;
  actual.targetWeightsBytes = budget.targetWeightsBytes;
  actual.draftWeightsBytes = budget.draftWeightsBytes;
  actual.visionWeightsBytes = budget.visionWeightsBytes;
  actual.stateAllocatedBytes = budget.laneStateBytes;
  actual.sharedPrefillBytes = budget.sharedPrefillBytes;
  actual.sharedDecodeBytes = budget.sharedDecodeBytes;
  actual.kvAllocatedBytes = kvBytes.value_or(budget.kvExtentBytes);
  actual.backendAllocatedBytes =
      actual.targetWeightsBytes + actual.draftWeightsBytes +
      actual.visionWeightsBytes +
      actual.stateAllocatedBytes + actual.sharedPrefillBytes +
      actual.sharedDecodeBytes + actual.kvAllocatedBytes;
  actual.deviceCurrentAllocatedBytes = actual.backendAllocatedBytes;
  actual.devicePeakAllocatedBytes = actual.backendAllocatedBytes;
  actual.backendPeakAllocatedBytes = actual.backendAllocatedBytes;
  return actual;
}

class Executor final : public model::RuntimeModel {
public:
  explicit Executor(int throwingStep = -1) : throwingStep_(throwingStep) {}

  StateAdmission begin(const ModelRequest &) override {
    return {0, StateFailure::None};
  }
  void suspend(uint64_t) override {}
  StateAdmission resume(const ModelRequest &) override {
    return {0, StateFailure::None};
  }
  std::unique_ptr<StateRestore> beginRestore(uint64_t, uint32_t,
                                             std::shared_ptr<const CompositeState>, bool,
                                             std::function<void()>) override {
    return {};
  }
  void setDraftContextPlan(uint64_t, DraftContextPlan) override {}
  std::vector<ModelStepResult> prefill(const BatchPlan &,
                                          std::span<const ModelBatchItem>) {
    return {};
  }
  std::vector<ModelStepResult> decode(const BatchPlan &,
                                         std::span<const ModelBatchItem>) {
    return {};
  }
  std::unique_ptr<ModelBatchTicket>
  submit(const BatchPlan &plan, std::span<const ModelBatchItem> items,
              std::function<void()> completion) override {
    return test::immediateTicket(plan.kind == WorkKind::Prefill
                                     ? prefill(plan, items)
                                     : decode(plan, items),
                                 completion);
  }
  std::shared_ptr<StateReservation> reserveState(uint64_t, uint32_t,
                                                 metal::AllocationFailure &refusal) override {
    refusal = metal::AllocationFailure::EngineBudget;
    return {};
  }
  std::shared_ptr<const CompositeState> snapshot(uint64_t) override { return {}; }
  uint64_t releaseIdleBuffer(bool) noexcept override { return 0; }
  std::optional<std::string> provideMask(uint64_t, std::span<const uint32_t>,
                                         std::span<const uint32_t>) override {
    return std::nullopt;
  }
  void end(uint64_t) override {}

  model::CommandLimits commandLimits() const noexcept override {
    model::CommandLimits limits = model::RuntimeModel::commandLimits();
    limits.commandRows = commandRows;
    return limits;
  }
  std::vector<uint32_t> prefillRowClasses() const override { return {}; }
  std::string activationsDescription(uint32_t) const override { return "bf16"; }
  model::WarmupStepResult warmupPrefill(uint32_t rows, model::PrefillWarmup warmupKind) override {
    if (!rows || rows > model::ExecutionLimits::prefillTokenBudget)
      throw std::invalid_argument("invalid prefill warmup rows");
    prefillRows.push_back(rows);
    prefillWarmups.push_back(warmupKind);
    return warmup(0);
  }
  bool runsDecodeWarmup(uint32_t width) const override {
    using model::ExecutionLimits;
    return width == 1 || (firstStart && std::ranges::binary_search(
                                            ExecutionLimits::measuredLanes(ExecutionLimits::maximumBatchWidth), width));
  }
  model::WarmupStepResult warmupDecodeBatch(uint32_t width) override {
    if (width < 1 || width > model::ExecutionLimits::maximumBatchWidth) {
      throw std::invalid_argument("invalid decode width");
    }
    return warmup(static_cast<int>(width));
  }
  void prepareDecodeBatches(std::span<const uint32_t> widths, const std::function<void(uint32_t)> &prepared) override {
    for (const uint32_t width : widths) {
      preparedWidths.push_back(width);
      if (prepareHook) prepareHook(width);
      prepared(width);
    }
  }
  model::WarmupStepResult warmupCompositeStateRestore() override {
    return warmup(5);
  }
  model::ModelMemoryActual actualRuntimeMemory() const override {
    return {1, 1};
  }
  model::ModelTelemetry telemetry() const noexcept override {
    return {};
  }

  std::vector<int> calls;
  std::vector<uint32_t> prefillRows;
  std::vector<model::PrefillWarmup> prefillWarmups;
  bool firstStart = true;
  uint32_t commandRows = model::ExecutionLimits::prefillTokenBudget;
  // The widths whose pipelines a start created without their warmup, and
  // what a test has each preparation do.
  std::vector<uint32_t> preparedWidths;
  std::function<void(uint32_t)> prepareHook;
  std::function<void(int, model::WarmupStepResult &)> warmupHook;

private:
  model::WarmupStepResult warmup(int step) {
    calls.push_back(step);
    if (step == throwingStep_) {
      throw std::runtime_error("injected warmup exception");
    }
    model::WarmupStepResult result{"measured", 0.001, {}};
    if (warmupHook)
      warmupHook(step, result);
    return result;
  }

  int throwingStep_ = -1;
};

class Harness final {
public:
  explicit Harness(int throwingStep = -1, uint32_t runwayPages = model::ExecutionLimits::warmupKvPages)
      : backing_(runwayPages, 4096, 4), pool_(backing_, runwayPages), executor_(throwingStep) {}

  Executor &executor() noexcept { return executor_; }
  KvPool &pool() noexcept { return pool_; }

  // Takes the Warming events of its warmup into `progress`, in order.
  WarmupProgress recorder() {
    return [this](const protocol::WarmingEvent &event) { progress.push_back(event); };
  }
  std::vector<protocol::WarmingEvent> progress;

private:
  test::TestKvStorage backing_;
  KvPool pool_;
  Executor executor_;
};

RuntimeBootstrapReport warmup(Harness &harness, const EngineMemoryPlan &plan,
                              std::span<const uint32_t> prefillRowClasses = {}) {
  return ServingRuntime::requireWarmup(plan, prefillRowClasses, harness.executor(), harness.pool(),
                                       harness.recorder(), [&] { return validActual(plan); });
}

// The Warming events of a warmup of `steps` that ended `done` of them: one as
// it began, and one as each step ended.
std::vector<protocol::WarmingEvent> counted(uint32_t done, uint32_t steps) {
  std::vector<protocol::WarmingEvent> events;
  for (uint32_t step = 0; step <= done; ++step)
    events.push_back({step, steps});
  return events;
}

void requireReady(const RuntimeBootstrapReport &report) {
  require(report.stage == RuntimeBootstrapStage::Ready && report.memoryAudit.valid,
          "memory-limited warmup did not become ready");
}

void testAllNativeWarmupsPrecedeReady() {
  const EngineMemoryPlan plan = memoryPlan();
  Harness harness;
  constexpr uint32_t rowClasses[] = {1, 9, 17, 33};
  auto report = warmup(harness, plan, rowClasses);
  require(report.stage == RuntimeBootstrapStage::Ready && report.memoryAudit.valid,
          "successful native bootstrap was incomplete");
  require(harness.executor().calls == std::vector<int>({0, 0, 0, 0, 0, 1, 2, 3, 4, 5}),
          "bootstrap did not warm its prefills and B1/B2/B3/B4 in order");
  require(harness.executor().prefillRows ==
              std::vector<uint32_t>({model::ExecutionLimits::prefillTokenBudget, 1, 9, 17, 33}),
          "bootstrap did not warm a prefill of maximum rows and one of each row class");
  using enum model::PrefillWarmup;
  require(harness.executor().prefillWarmups ==
              std::vector({RunFirstLayers, PipelinesOnly, PipelinesOnly, PipelinesOnly, PipelinesOnly}),
          "bootstrap ran more than the first layers of the largest prefill");
  require(report.warmup.prefillRowClasses == WarmupStepStatus::Complete &&
              report.warmup.decodeBatches[2] == WarmupStepStatus::Complete,
          "bootstrap report omitted the row classes' prefills or the real B3 graph");
  // The prefill of the most rows, four row classes, four widths and the
  // restore.
  require(harness.progress == counted(10, 10),
          "bootstrap did not count each warmup step done as it ended");
}

// A row class's prefill is required, as the prefill of the most rows is: it
// needs no memory that one did not, so any failure of it, a refused
// allocation too, fails the start at its stage with the runway released.
void testPrefillRowClassesAreRequired() {
  const EngineMemoryPlan plan = memoryPlan();
  constexpr uint32_t rowClasses[] = {1, 9, 17};
  const std::function<void()> failures[] = {
      [] { throw metal::MetalAllocationError("injected allocation denial"); },
      [] { throw metal::MetalBackendError("injected GPU command failure"); }};
  for (const std::function<void()> &failure : failures) {
    Harness harness;
    harness.executor().warmupHook = [&harness, &failure](int step, model::WarmupStepResult &) {
      if (step == 0 && harness.executor().prefillRows.back() == 9)
        failure();
    };
    try {
      static_cast<void>(warmup(harness, plan, rowClasses));
      throw std::runtime_error("a row class's failed prefill passed");
    } catch (const RuntimeBootstrapError &error) {
      require(error.report().stage == RuntimeBootstrapStage::PrefillRowClasses &&
                  harness.executor().prefillRows ==
                      std::vector<uint32_t>({model::ExecutionLimits::prefillTokenBudget, 1, 9}) &&
                  harness.pool().snapshot().pagesActive == 0,
              "a row class's failed prefill did not fail the start at its stage, or kept the runway held");
      require(harness.progress == counted(2, 9), "a failed warmup step was counted done");
    }
  }
}


// Warmup runs on the KV runway and holds its pages as a request holds its
// own (KvPool::RunwayHold); none is held once the engine is Ready.
void testWarmupHoldsTheRunway() {
  const EngineMemoryPlan plan = memoryPlan();
  Harness harness;
  int warmups = 0;
  harness.executor().warmupHook = [&](int, model::WarmupStepResult &) {
    ++warmups;
    for (uint32_t page = 0; page < model::ExecutionLimits::warmupKvPages; ++page)
      require(harness.pool().pageActive(page), "a warmup ran on a runway page no request held");
  };
  const auto report = warmup(harness, plan);
  require(report.stage == RuntimeBootstrapStage::Ready && warmups == 6 &&
              harness.pool().snapshot().pagesActive == 0,
          "warmup held the runway past Ready");
}

void testBudgetLimitedWarmupTriesOnlyWidthsThatFit() {
  const auto complete = memoryPlan().breakdown();
  for (uint32_t width : {1U, 2U, 3U}) {
    // Enough for the requested lanes' state and the KV runway, with less
    // than one more lane's state to spare. This is a valid single-lane plan.
    const uint64_t ceiling = complete.minimumRequiredBytes +
                            (width - 1) * complete.laneStateBytes +
                            complete.laneStateBytes / 2;
    const EngineMemoryPlan plan = test::requireMemoryPlan(
        device(), test::modelMemoryProfile(2 * kGiB, 1 * kGiB, 1 * kGiB),
        ceiling);
    Harness harness;
    const auto report = warmup(harness, plan);
    requireReady(report);
    std::vector<int> expected{0};
    for (uint32_t lane = 1; lane <= width; ++lane)
      expected.push_back(static_cast<int>(lane));
    expected.push_back(5);
    require(harness.executor().calls == expected,
            "warmup attempted a decode width that cannot fit the plan");
    std::vector<uint32_t> prepared;
    for (uint32_t lane = width + 1; lane <= plan.breakdown().maximumBatchWidth; ++lane) prepared.push_back(lane);
    require(harness.executor().preparedWidths == prepared,
            "a decode width memory kept from its warmup was not prepared, or a warmed one was");
    for (uint32_t lane = 0; lane < plan.breakdown().maximumBatchWidth; ++lane) {
      require(report.warmup.decodeBatches[lane] ==
                  (lane < width ? WarmupStepStatus::Complete
                                : WarmupStepStatus::MemoryLimited),
              "budget-skipped decode was reported as measured or pending");
    }
    require(harness.progress == counted(6, 6), "a budget-skipped decode was not counted done");
  }
}

// The restore warmup caches a state beside the lanes the decodes warmed,
// taking one they left idle (Runtime::warmupCompositeStateRestore), and the
// audit counts it with them and with what the start holds from its outset:
// the KV runway and, on a target that spills, its Index runway and readers'
// tables (KvSpillPlan::heldBytes). The decodes leave the restore its room,
// and where a lane and its state do not fit beside what the start holds, the
// restore is what memory keeps from its warmup. Every budget from the least
// the plan takes to four lanes more starts on the runway that least counts,
// a third of the cached state apart or of what a spilling start holds where
// that is less (a 27B of 8 lanes on a 24 GB M6 failed its start's audit by
// 15 MiB: its decodes' lanes left 26 MiB beside a cached state of 41); a
// target that spills from the least its floors take (planStreamedMemory),
// here what it holds and the hot block cache's floor, which no start
// allocates.
void testWarmupLeavesTheRestoreItsState() {
  ModelMemoryProfile spilling = test::modelMemoryProfile(2 * kGiB, 1 * kGiB, 1 * kGiB);
  spilling.targetKvLayout = test::sparseKvLayout();
  // Qwen3.8-Flash-Next's: its Index runway, its readers' tables with two
  // staging buffers, and its hot block cache's floor.
  spilling.spill = {.enabled = true,
                    .hotFloorBytes = 613'416'960,
                    .indexRunwayBytes = 6'291'456,
                    .tableBytes = 589'824,
                    .floorBytes = 6'881'280 + 613'416'960};
  uint32_t restored = 0, kept = 0;
  for (const ModelMemoryProfile &profile : {test::modelMemoryProfile(2 * kGiB, 1 * kGiB, 1 * kGiB), spilling}) {
    const EngineMemoryPlan least = test::requireMemoryPlan(device(), profile);
    const KvSpillPlan &spill = profile.spill;
    const uint64_t lane = least.breakdown().laneStateBytes;
    const uint64_t cached = profile.footprint.restoreStateBytes;
    require(cached && cached < lane, "the test model's cached state is not less than its lane's state");
    const kv::Layout &layout = profile.targetKvLayout;
    const uint32_t runwayPages = model::ExecutionLimits::runwayPages(
        layout.minimumExtentPages(), least.breakdown().maximumBatchWidth, layout.blockPages());
    const uint64_t apart = (spill.enabled ? std::min(cached, spill.heldBytes()) : cached) / 3;
    for (uint64_t extra = 0; extra <= 4 * lane; extra += apart) {
      const EngineMemoryPlan plan = test::requireMemoryPlan(
          device(), profile, least.breakdown().minimumRequiredBytes + spill.floorBytes + extra);
      const auto &budget = plan.breakdown();
      Harness harness(-1, runwayPages);
      const uint64_t runway = uint64_t{runwayPages} * budget.kvPageBytes;
      // The memory the warmups allocated: the lanes of the widest decode they
      // ran, and the state the restore cached, where it ran; beside what the
      // start holds, its runway and a spilling start's Index runway and tables.
      const auto allocated = [&] {
        uint64_t lanes = 0;
        bool cachedOne = false;
        for (const int step : harness.executor().calls) {
          if (step >= 1 && static_cast<uint32_t>(step) <= budget.maximumBatchWidth)
            lanes = std::max<uint64_t>(lanes, static_cast<uint64_t>(step));
          cachedOne |= step == 5;
        }
        ActualMemoryReport actual = validActual(plan, runway + spill.indexRunwayBytes);
        actual.stateAllocatedBytes = lanes * lane + (cachedOne ? cached : 0);
        actual.spilledKvTableBytes = spill.tableBytes;
        actual.backendAllocatedBytes += actual.stateAllocatedBytes - lane + spill.tableBytes;
        actual.deviceCurrentAllocatedBytes = actual.devicePeakAllocatedBytes = actual.backendPeakAllocatedBytes =
            actual.backendAllocatedBytes;
        return actual;
      };
      const RuntimeBootstrapReport report = ServingRuntime::requireWarmup(
          plan, {}, harness.executor(), harness.pool(), harness.recorder(), allocated);
      requireReady(report);
      const bool restoreFits = budget.dynamicBudgetBytes - runway - spill.heldBytes() >= lane + cached;
      require(report.warmup.compositeStateRestore ==
                  (restoreFits ? WarmupStepStatus::Complete : WarmupStepStatus::MemoryLimited),
              "the restore warmup ran where a lane and its state did not fit, or memory kept one that did");
      require(harness.progress == counted(6, 6), "a warmup step memory kept was not counted done");
      ++(restoreFits ? restored : kept);
    }
  }
  require(restored && kept, "the budgets did not both keep the restore from its warmup and run it");
}

// A start whose preparation of the widths fails, for memory or anything else, serves as without it.
void testAFailedPreparationStillServes() {
  const auto complete = memoryPlan().breakdown();
  const EngineMemoryPlan plan = test::requireMemoryPlan(
      device(), test::modelMemoryProfile(2 * kGiB, 1 * kGiB, 1 * kGiB),
      complete.minimumRequiredBytes + complete.laneStateBytes / 2);
  for (const bool memory : {true, false}) {
    Harness harness;
    harness.executor().prepareHook = [&](uint32_t) {
      if (memory) throw metal::MetalAllocationError("injected allocation denial");
      throw std::logic_error("injected preparation failure");
    };
    const auto report = warmup(harness, plan);
    requireReady(report);
    require(report.warmup.decodeBatches[0] == WarmupStepStatus::Complete,
            "a failed preparation took the warmed width with it");
    for (uint32_t lane = 1; lane < plan.breakdown().maximumBatchWidth; ++lane)
      require(report.warmup.decodeBatches[lane] == WarmupStepStatus::MemoryLimited,
              "a width whose preparation failed was reported warmed");
  }
}

// A start warms the first width and those whose step costs it measures. Every other is Prepared once its pipelines are
// created without a step, and stays Pending where that fails.
void testUnmeasuredWidthsArePrepared() {
  constexpr uint32_t lanes = std::min(16U, model::ExecutionLimits::maximumBatchWidth);
  ModelMemoryProfile profile = test::modelMemoryProfile(2 * kGiB, 1 * kGiB, 1 * kGiB);
  profile.footprint.runtime.lanes = lanes;
  const EngineMemoryPlan plan = test::requireMemoryPlan(device(), profile);
  for (const auto &[fails, firstStart] : {std::pair{false, true}, {true, true}, {false, false}}) {
    Harness harness;
    harness.executor().firstStart = firstStart;
    harness.executor().prepareHook = [&](uint32_t) {
      if (fails) throw std::logic_error("injected preparation failure");
    };
    const auto report = warmup(harness, plan);
    requireReady(report);
    std::vector<uint32_t> prepared;
    for (uint32_t width = 1; width <= lanes; ++width) {
      const bool warmed = harness.executor().runsDecodeWarmup(width);
      if (!warmed && (!fails || prepared.empty())) prepared.push_back(width);
      require(report.warmup.decodeBatches[width - 1] == (warmed  ? WarmupStepStatus::Complete
                                                         : fails ? WarmupStepStatus::Pending
                                                                 : WarmupStepStatus::Prepared),
              "a width of " + std::to_string(width) + " lanes was reported other than as its warmup or "
              "preparation went");
    }
    require(harness.executor().preparedWidths == prepared,
            "a start prepared other widths than those it does not run");
    require(harness.progress == counted(lanes + 2, lanes + 2), "a prepared width was not counted done");
  }
}

void testOptionalAllocationFailuresAreMemoryLimited() {
  const EngineMemoryPlan plan = memoryPlan();
  for (int deniedWidth : {-1, 2, 3, 4}) {
    for (bool denyRestore : {false, true}) {
      Harness harness;
      harness.executor().warmupHook = [&](int step, model::WarmupStepResult &) {
        if (step == deniedWidth || (step == 5 && denyRestore))
          throw metal::MetalAllocationError("injected allocation denial");
      };
      const auto report = warmup(harness, plan);
      requireReady(report);
      const uint32_t completedWidth = deniedWidth < 0 ? 4 : deniedWidth - 1;
      std::vector<int> expected{0};
      for (uint32_t width = 1; width <= completedWidth; ++width)
        expected.push_back(static_cast<int>(width));
      if (deniedWidth >= 0)
        expected.push_back(deniedWidth);
      expected.push_back(5);
      require(harness.executor().calls == expected,
              "bootstrap retried wider batches after allocation denial");
      std::vector<uint32_t> prepared;
      for (uint32_t width = completedWidth + 1; width <= plan.breakdown().maximumBatchWidth; ++width)
        prepared.push_back(width);
      require(harness.executor().preparedWidths == prepared,
              "a decode width an allocation denial kept from its warmup was not prepared");
      for (uint32_t lane = 0; lane < plan.breakdown().maximumBatchWidth; ++lane) {
        require(report.warmup.decodeBatches[lane] ==
                    (lane < completedWidth ? WarmupStepStatus::Complete
                                           : WarmupStepStatus::MemoryLimited),
                "allocation-limited decode status is incorrect");
      }
      require(report.warmup.compositeStateRestore ==
                  (denyRestore ? WarmupStepStatus::MemoryLimited
                               : WarmupStepStatus::Complete),
              "restore allocation denial was reported as a measured success");
      require(harness.progress == counted(6, 6), "an allocation-limited step was not counted done");
    }
  }
}

void testResourceFailureClassificationSurvivesBootstrap() {
  using Kind = protocol::StartFailureKind;
  using Refused = metal::AllocationFailure;
  for (RuntimeResourceStage stage : {RuntimeResourceStage::ModelLoading,
                                    RuntimeResourceStage::MemoryPlanning}) {
    for (const auto &[failure, kind] : {std::pair{Refused::HostPressure, Kind::HostMemory},
                                        std::pair{Refused::EngineBudget, Kind::MemoryBudget},
                                        std::pair{Refused::DriverRejected, Kind::DriverAllocation}}) {
      // Text must neither opt a generic error into retries nor opt a real
      // capacity shortage out. Preserve the diagnostics through wrapping.
      for (const char *message : {
               "currently available; close memory-heavy applications and retry",
               "different diagnostic wording"}) {
        RuntimeResourcesError resourceError(stage, metal::MetalAllocationError(message, failure), "budget details");
        RuntimeBootstrapError error(resourceError);
        const auto &report = error.report();
        require(report.stage == RuntimeBootstrapStage::ResourceAssembly &&
                    report.resourceStage == stage &&
                    report.kind == kind &&
                    report.message == message &&
                    report.budgetDescription == "budget details",
                "bootstrap lost resource failure classification or diagnostics");
        require(report.describe().starts_with(
                    "runtime bootstrap failed [resource_assembly/" +
                    std::string(runtimeResourceStageName(stage)) + "]: "),
                "the failure did not name its step of resource assembly");
      }
    }
  }
  RuntimeResourcesError unclassified(RuntimeResourceStage::BackendCreation,
                                      "currently available; close memory-heavy ");
  require(RuntimeBootstrapError(unclassified).report().kind == Kind::Internal,
          "resource error became retryable without explicit classification");
}

void testRequiredWarmupPreservesAllocationFailure() {
  const EngineMemoryPlan plan = memoryPlan();
  using Kind = protocol::StartFailureKind;
  for (const auto &[failure, kind] : {std::pair{metal::AllocationFailure::HostPressure, Kind::HostMemory},
                                      std::pair{metal::AllocationFailure::EngineBudget, Kind::MemoryBudget},
                                      std::pair{metal::AllocationFailure::DriverRejected, Kind::DriverAllocation}}) {
    Harness harness;
    harness.executor().warmupHook =
        [failure = failure](int step, model::WarmupStepResult &) {
          if (step == 0)
            throw metal::MetalAllocationError("required allocation", failure);
        };
    try {
      static_cast<void>(warmup(harness, plan));
      throw std::runtime_error("required allocation refusal passed");
    } catch (const RuntimeBootstrapError &error) {
      require(error.report().kind == kind,
              "required warmup erased allocation refusal classification");
    }
  }
}

void testFinalHostPressurePreventsReady() {
  const EngineMemoryPlan plan = memoryPlan();
  Harness harness;
  try {
    static_cast<void>(ServingRuntime::requireWarmup(
        plan, {}, harness.executor(), harness.pool(), harness.recorder(),
        []() -> ActualMemoryReport {
          throw metal::MetalAllocationError("pressure after warmup",
                                             metal::AllocationFailure::HostPressure);
        }));
    throw std::runtime_error("final pressure check passed");
  } catch (const RuntimeBootstrapError &error) {
    require(error.report().kind == protocol::StartFailureKind::HostMemory,
            "final host pressure lost retryability");
  }
}

void testWarmupErrorsCannotMasqueradeAsMemoryLimits() {
  enum class Failure {
    Allocation, Backend, General, ZeroTime, InfiniteTime, NanTime
  };
  constexpr RuntimeBootstrapStage stages[] = {
      RuntimeBootstrapStage::MaximumPrefill,
      RuntimeBootstrapStage::DecodeWarmup,
      RuntimeBootstrapStage::DecodeWarmup,
      RuntimeBootstrapStage::DecodeWarmup,
      RuntimeBootstrapStage::DecodeWarmup,
      RuntimeBootstrapStage::CompositeStateRestore,
  };
  const EngineMemoryPlan plan = memoryPlan();
  for (int step = 0; step < 6; ++step) {
    for (Failure failure : {Failure::Allocation, Failure::Backend,
                            Failure::General, Failure::ZeroTime,
                            Failure::InfiniteTime, Failure::NanTime}) {
      if (failure == Failure::Allocation &&
          (step == 2 || step == 3 || step == 4 || step == 5))
        continue; // Only these paths may skip a real allocation refusal.
      Harness harness;
      harness.executor().warmupHook =
          [&](int current, model::WarmupStepResult &result) {
            if (current != step)
              return;
            switch (failure) {
            case Failure::Allocation:
              throw metal::MetalAllocationError("injected required allocation");
            case Failure::Backend:
              throw metal::MetalBackendError("injected GPU command failure");
            case Failure::General:
              throw std::runtime_error("injected general warmup failure");
            case Failure::ZeroTime:
              result.wallSeconds = 0.0;
              break;
            case Failure::InfiniteTime:
              result.wallSeconds = std::numeric_limits<double>::infinity();
              break;
            case Failure::NanTime:
              result.wallSeconds = std::numeric_limits<double>::quiet_NaN();
              break;
            }
          };
      try {
        static_cast<void>(warmup(harness, plan));
        throw std::runtime_error("invalid warmup passed");
      } catch (const RuntimeBootstrapError &error) {
        require(error.report().stage == stages[step] &&
                    (failure == Failure::Allocation ||
                     error.report().kind == protocol::StartFailureKind::Internal) &&
                    harness.executor().calls.back() == step,
                "warmup failure was swallowed as a memory-limited success");
      }
    }
  }
}

void testExceptionsAndMemoryAreFailClosed() {
  const EngineMemoryPlan plan = memoryPlan();
  {
    Harness harness(3);
    try {
      static_cast<void>(engine::ServingRuntime::requireWarmup(
          plan, {}, harness.executor(), harness.pool(), harness.recorder(),
          [] { return ActualMemoryReport{}; }));
      throw std::runtime_error("warmup exception passed");
    } catch (const engine::RuntimeBootstrapError &error) {
      require(error.report().stage ==
                      engine::RuntimeBootstrapStage::DecodeWarmup &&
                  harness.pool().snapshot().pagesActive == 0,
              "warmup exception was not contained or kept the runway held");
    }
  }
  {
    Harness harness;
    try {
      static_cast<void>(engine::ServingRuntime::requireWarmup(
          plan, {}, harness.executor(), harness.pool(), harness.recorder(),
          [] { return ActualMemoryReport{}; }));
      throw std::runtime_error("invalid memory report passed");
    } catch (const engine::RuntimeBootstrapError &error) {
      require(error.report().stage ==
                      engine::RuntimeBootstrapStage::MemoryAudit,
              "invalid memory report escaped the audit");
    }
  }
}

// The split a start left to set up joins as the warmup's last step, counted
// as one: after every other step and the audit that gives back what the
// engine does not keep idle, with the prefill of the most rows' GPU time,
// then a prefill of the rows it returns, none where no split joined, on the
// runway; the audit then runs again. That prefill is skipped where memory is
// refused it. A cancel or an interrupted wait for the Neural Engine fails the
// start at the set-up's own stage with the runway released: serveNative ends
// that as a stop where the stop was asked for (main.mm).
void testTheSplitSetsUpLast() {
  const EngineMemoryPlan plan = memoryPlan();
  for (const uint32_t rows : {0u, 512u}) {
    Harness harness;
    std::vector<int> before;
    uint32_t audits = 0, auditsBefore = 0;
    std::optional<double> given;
    const RuntimeBootstrapReport report = ServingRuntime::requireWarmup(
        plan, {}, harness.executor(), harness.pool(), harness.recorder(),
        [&] {
          ++audits;
          return validActual(plan);
        },
        [&](double gpuMilliseconds, uint32_t prefillRows) {
          before = harness.executor().calls;
          auditsBefore = audits;
          given = gpuMilliseconds;
          require(prefillRows == model::ExecutionLimits::prefillTokenBudget,
                  "requireWarmup did not pass the warmed prefill row count");
          return rows;
        });
    std::vector<int> calls{0, 1, 2, 3, 4, 5};
    if (rows) calls.push_back(0);
    require(report.stage == RuntimeBootstrapStage::Ready && before == std::vector<int>({0, 1, 2, 3, 4, 5}) &&
                auditsBefore == 1 && audits == 2 && given && harness.executor().calls == calls &&
                harness.executor().prefillWarmups.front() == model::PrefillWarmup::Run &&
                (!rows || harness.executor().prefillRows.back() == rows) && harness.progress == counted(7, 7) &&
                harness.pool().snapshot().pagesActive == 0,
            "the split did not set up last, between the audits, as a step of its own, after the whole of the largest "
            "prefill and with its prefill of " + std::to_string(rows) + " rows");
  }
  {
    Harness harness;
    harness.executor().warmupHook = [&](int, model::WarmupStepResult &) {
      if (harness.executor().prefillRows.size() == 2)
        throw metal::MetalAllocationError("injected refusal of the kernels' prefill");
    };
    const RuntimeBootstrapReport report = ServingRuntime::requireWarmup(
        plan, {}, harness.executor(), harness.pool(), harness.recorder(), [&] { return validActual(plan); },
        [](double, uint32_t) { return 512u; });
    require(report.stage == RuntimeBootstrapStage::Ready && harness.progress == counted(7, 7),
            "a start whose split's kernel prefill memory refused did not go on without it");
  }
  Harness harness;
  try {
    static_cast<void>(ServingRuntime::requireWarmup(
        plan, {}, harness.executor(), harness.pool(), harness.recorder(), [&] { return validActual(plan); },
        [](double, uint32_t) -> uint32_t {
          throw ane::Interrupted("the wait for the Neural Engine ended: the start was cancelled");
        }));
    throw std::runtime_error("a start cancelled while its split set up went on");
  } catch (const RuntimeBootstrapError &error) {
    require(error.report().stage == RuntimeBootstrapStage::AneFfnSetUp &&
                error.report().message.find("start was cancelled") != std::string::npos &&
                harness.pool().snapshot().pagesActive == 0,
            "a start cancelled while its split set up did not fail at the set-up: " + error.report().message);
  }
}

void testTheSplitRestoresItsRunwayPages() {
  const EngineMemoryPlan plan = memoryPlan();
  constexpr uint32_t extentPages = 48;
  constexpr uint32_t runwayPages = model::ExecutionLimits::runwayPages(extentPages, 4, 1);
  constexpr uint32_t rows = 285;
  constexpr uint32_t prefillPages = 9;
  for (bool refuse : {false, true}) {
    test::TestKvStorage backing(runwayPages, 4096, extentPages);
    KvPool pool(backing, runwayPages);
    Executor executor;
    executor.warmupHook = [&](int step, model::WarmupStepResult &) {
      if (step != 0 || executor.prefillRows.back() != rows)
        return;
      require(backing.allocated(0) && backing.form(0) == kv::PageForm::Full &&
                  pool.snapshot().pagesActive == prefillPages,
              "the split's prefill did not restore and hold only the pages it needed");
      for (uint32_t page = 0; page < prefillPages; ++page)
        require(pool.pageActive(page), "the split's prefill did not hold its page prefix");
    };
    uint32_t audits = 0;
    std::vector<protocol::WarmingEvent> progress;
    const auto report = ServingRuntime::requireWarmup(
        plan, {}, executor, pool,
        [&](const protocol::WarmingEvent &event) { progress.push_back(event); },
        [&] {
          const auto snapshot = pool.snapshot();
          require(snapshot.pagesActive == 0 && snapshot.allocatedBytes == backing.allocatedBytes(),
                  "warmup kept pages held at the audit or disagreed with storage");
          const auto actual = validActual(plan, snapshot.allocatedBytes);
          static_cast<void>(pool.reclaimEmptyExtents(true, std::numeric_limits<uint32_t>::max()));
          ++audits;
          return actual;
        },
        [&](double, uint32_t prefillRows) {
          require(prefillRows == model::ExecutionLimits::prefillTokenBudget,
                  "requireWarmup did not pass the warmed prefill row count");
          require(audits == 1 && !backing.allocated(0) && backing.allocated(1),
                  "the audit did not trim the first extent of the runway");
          backing.growthBlocked = refuse;
          return rows;
        });
    requireReady(report);
    std::vector<uint32_t> prefills{model::ExecutionLimits::prefillTokenBudget};
    if (!refuse)
      prefills.push_back(rows);
    require(executor.prefillRows == prefills && backing.allocationAttempts == 3,
            "the split's prefill did not follow the runway allocation's result");
    require(audits == 2 && progress == counted(7, 7) &&
                pool.snapshot().pagesActive == 0 && pool.snapshot().pagesAllocated == extentPages,
            "the split's prefill did not return the runway to the second audit");
  }
}

void testStartupRetryWindowOpensAtFirstFailure() {
  using namespace std::chrono_literals;
  // A refusal of host memory before the weights load.
  RuntimeBootstrapReport failure;
  failure.resourceStage = RuntimeResourceStage::ModelLoading;
  failure.kind = protocol::StartFailureKind::HostMemory;
  StartupRetryWindow window(30s);
  // A slow start fails for the first time minutes in.
  const auto first = StartupRetryWindow::Clock::time_point{} + 5min;
  require(window.retryUntil(failure, first) == first + 30s &&
              window.retryUntil(failure, first + 29s) == first + 30s &&
              !window.retryUntil(failure, first + 30s),
          "the startup retry window did not open at the first failure");
  // A retry that fails later in startup made progress: a new window opens,
  // at a later step of resource assembly, as after the weights loaded, and at
  // a later stage. Failing again there or before does not extend it.
  failure.resourceStage = RuntimeResourceStage::StorageAllocation;
  require(window.retryUntil(failure, first + 40s) == first + 70s,
          "progress through resource assembly did not open a new window");
  failure.stage = RuntimeBootstrapStage::MaximumPrefill;
  failure.resourceStage.reset();
  require(window.retryUntil(failure, first + 80s) == first + 110s,
          "progress to a later startup stage did not open a new window");
  for (const auto &[stage, resourceStage] :
       {std::pair{RuntimeBootstrapStage::MaximumPrefill,
                  std::optional<RuntimeResourceStage>()},
        std::pair{RuntimeBootstrapStage::ResourceAssembly,
                  std::optional(RuntimeResourceStage::StorageAllocation)},
        std::pair{RuntimeBootstrapStage::ResourceAssembly,
                  std::optional(RuntimeResourceStage::ModelLoading)}}) {
    failure.stage = stage;
    failure.resourceStage = resourceStage;
    require(window.retryUntil(failure, first + 90s) == first + 110s,
            "a failure without progress extended the retry window");
  }
  failure.kind = protocol::StartFailureKind::DriverAllocation;
  require(StartupRetryWindow(30s).retryUntil(failure, first) == first + 30s,
          "a driver allocation failure was not retried");
  for (auto other : {protocol::StartFailureKind::Internal, protocol::StartFailureKind::MemoryBudget,
                     protocol::StartFailureKind::CommandMemory}) {
    failure.kind = other;
    require(!StartupRetryWindow(30s).retryUntil(failure, first),
            "a failure that cannot recover was retried");
  }
}

// The parser's limits follow the model: prompts and outputs up to the served
// context, the engine's step and a lane's most verify rows, and a mask row of
// the vocabulary for each of those and the anchor.
void testProtocolLimitsFollowTheModel() {
  model::ModelCapabilities capabilities;
  capabilities.vocabularySize = 248320;
  const protocol::ProtocolLimits limits = protocolLimitsFor(capabilities, 4096);
  require(limits.maxMaskWords == 7760 * 17 && limits.maxSimulationTokens == 16 &&
              limits.maxTokenBatch == 17 && limits.maxPromptTokens == 4096 &&
              limits.maxLogicalOutputTokens == 4096,
          "the protocol limits do not follow the model and the served context");
}

// Ready says what the start serves: the engine's lanes, the context it
// resolved, vision iff it admits images, and the target's vocabulary, stop
// tokens and mask rows, which the server sizes its constraints by.
void testReadyEventForTheServedModel() {
  model::ModelDescriptor flint;
  flint.target = model::FlintLayout{};
  flint.capabilities.vocabularySize = 150144;
  EngineConfig engine;
  engine.maxContext = 73721;
  engine.maxImagePatches = 16384;
  const protocol::ReadyEvent vision =
      readyEventFor(flint, engine, protocolLimitsFor(flint.capabilities, engine.maxContext), 8);
  require(vision == protocol::ReadyEvent{8, 73721, true, 150144, {150001, 150003, 150005, 150018}, 17},
          "Ready did not announce what a start serving Flint with images serves");
  model::ModelDescriptor dense;
  dense.target = model::Qwen3_8Layout{};
  dense.capabilities.vocabularySize = 248320;
  engine.maxContext = 262144;
  engine.maxImagePatches = 0;
  const protocol::ReadyEvent text =
      readyEventFor(dense, engine, protocolLimitsFor(dense.capabilities, engine.maxContext), 4);
  require(text == protocol::ReadyEvent{4, 262144, false, 248320, {248044, 248046}, 17},
          "Ready did not announce what a start serving a model without images serves");
}

// The failure a start reports in place of Ready names its class, which the
// server's restart policy and the app's words read, with what a memory or
// context refusal needed against what it had.
void testStartFailuresAreClassed() {
  using Kind = protocol::StartFailureKind;
  using Bound = protocol::ShortfallBound;
  require(memoryBound(kGiB, kGiB) == Bound::MaxMemory && memoryBound(0, 24 * kGiB) == Bound::DeviceMemory &&
              memoryBound(64 * kGiB, 24 * kGiB) == Bound::DeviceMemory,
          "a budget --max-memory set was not told from this Mac's own");
  const protocol::StartShortfall memory{Bound::MaxMemory, 10'858'659'840ULL, kGiB, 0};
  const RuntimeBootstrapError refused(RuntimeResourcesError(
      RuntimeResourceStage::MemoryPlanning, "the plan's floors require more", "budget", memory));
  const protocol::StartFailedEvent plan = startFailedEvent(refused.report());
  require(plan.kind == Kind::MemoryBudget && plan.shortfall == memory &&
              plan.message == "the plan's floors require more",
          "a plan the budget cannot hold was not a memory budget failure with its numbers");
  const auto kindOf = [](RuntimeResourceStage stage, const std::exception &error) {
    const protocol::StartFailedEvent event =
        startFailedEvent(RuntimeBootstrapError(RuntimeResourcesError(stage, error)).report());
    require(event.shortfall == protocol::StartShortfall{}, "a failure without numbers reported a shortfall");
    return event.kind;
  };
  using Stage = RuntimeResourceStage;
  const std::runtime_error other("another failure");
  require(kindOf(Stage::ModelLoading, metal::MetalAllocationError("", metal::AllocationFailure::HostPressure)) ==
                  Kind::HostMemory &&
              kindOf(Stage::ModelLoading, metal::MetalBackendError("a failed command")) == Kind::Internal &&
              kindOf(Stage::Configuration, other) == Kind::Configuration &&
              kindOf(Stage::CapabilityValidation, other) == Kind::Device &&
              kindOf(Stage::ModelLoading, other) == Kind::Model &&
              kindOf(Stage::MemoryPlanning, other) == Kind::MemoryBudget &&
              kindOf(Stage::BackendCreation, other) == Kind::Internal &&
              kindOf(Stage::StorageAllocation, other) == Kind::Internal,
          "a start failure was not classed by what Metal refused and else by its stage");
}

// A warmup command that ran out of GPU memory fails the start as
// CommandMemory, which the start never retries: another process holds what
// the model's commands need, and a retry would take it from that process. A
// command failure of another kind is Internal. One that ran out while the
// weights loaded or in warmup says so as a start refused before loading
// does, with its advice; another keeps its message.
void testAStartCommandOutOfMemoryIsCommandMemoryAndNotRetried() {
  const EngineMemoryPlan plan = memoryPlan();
  const std::string refused = "not enough free memory to start (";
  const std::string advice = "): close other applications for the best performance, or pass --max-memory to "
                             "limit Splash's memory";
  for (const bool outOfMemory : {true, false}) {
    const std::string raw = "Metal command 766 failed: Insufficient Memory";
    const RuntimeBootstrapError loading(RuntimeResourcesError(
        RuntimeResourceStage::ModelLoading, metal::MetalBackendError(raw, outOfMemory)));
    const protocol::StartFailedEvent event = startFailedEvent(loading.report());
    require(event.message == (outOfMemory ? refused + raw + advice : raw) &&
                std::string_view(loading.what()).find(event.message) != std::string_view::npos,
            "a command that failed while the weights loaded said: " + event.message);
    Harness harness;
    harness.executor().warmupHook = [&](int step, model::WarmupStepResult &) {
      if (step == 0)
        throw metal::MetalBackendError("Metal command 3 failed", outOfMemory);
    };
    try {
      static_cast<void>(warmup(harness, plan));
      throw std::runtime_error("a failed warmup command passed");
    } catch (const RuntimeBootstrapError &error) {
      const RuntimeBootstrapReport &report = error.report();
      require(report.message.starts_with(outOfMemory ? refused + "maximum_prefill threw: " : "maximum_prefill") &&
                  report.message.ends_with(outOfMemory ? advice : "failed") &&
                  startFailedEvent(report).kind ==
                      (outOfMemory ? protocol::StartFailureKind::CommandMemory
                                   : protocol::StartFailureKind::Internal),
              "a warmup command's want of GPU memory was not classed as CommandMemory");
      StartupRetryWindow window(supervision::kStartRetryWindow);
      require(!window.retryUntil(report, StartupRetryWindow::Clock::now()),
              "a start whose command failed was retried in-process");
    }
  }
}

void testWarmupPassesMatchedPrefillRows() {
  const EngineMemoryPlan plan = memoryPlan();
  for (const uint32_t commandRows : {1024u, model::ExecutionLimits::prefillTokenBudget,
                                     2 * model::ExecutionLimits::prefillTokenBudget}) {
    const uint32_t expected = std::min(commandRows, model::ExecutionLimits::prefillTokenBudget);
    Harness harness;
    harness.executor().commandRows = commandRows;
    std::optional<uint32_t> passed;
    const RuntimeBootstrapReport report = ServingRuntime::requireWarmup(
        plan, {}, harness.executor(), harness.pool(), harness.recorder(), [&] { return validActual(plan); },
        [&](double, uint32_t prefillRows) {
          passed = prefillRows;
          return 0u;
        });
    requireReady(report);
    require(harness.executor().prefillRows == std::vector<uint32_t>{expected} && passed == expected,
            "requireWarmup passed " + std::to_string(passed.value_or(0)) + " rows for a " +
                std::to_string(expected) + "-row prefill warmup");
  }
}

} // namespace

int main() {
  try {
    testRuntimeCacheIdentityReportsTheLoadedModel();
    testAllNativeWarmupsPrecedeReady();
    testWarmupHoldsTheRunway();
    testPrefillRowClassesAreRequired();
    testBudgetLimitedWarmupTriesOnlyWidthsThatFit();
    testWarmupLeavesTheRestoreItsState();
    testAFailedPreparationStillServes();
    testUnmeasuredWidthsArePrepared();
    testOptionalAllocationFailuresAreMemoryLimited();
    testResourceFailureClassificationSurvivesBootstrap();
    testRequiredWarmupPreservesAllocationFailure();
    testFinalHostPressurePreventsReady();
    testWarmupErrorsCannotMasqueradeAsMemoryLimits();
    testExceptionsAndMemoryAreFailClosed();
    testTheSplitSetsUpLast();
    testTheSplitRestoresItsRunwayPages();
    testWarmupPassesMatchedPrefillRows();
    testStartupRetryWindowOpensAtFirstFailure();
    testProtocolLimitsFollowTheModel();
    testReadyEventForTheServedModel();
    testStartFailuresAreClassed();
    testAStartCommandOutOfMemoryIsCommandMemoryAndNotRetried();
    std::cout << "native bootstrap tests passed\n";
    return EXIT_SUCCESS;
  } catch (const std::exception &error) {
    std::cerr << "native bootstrap tests failed: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
}
