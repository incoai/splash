#include "engine/Bootstrap.hpp"
#include "StderrLine.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <span>
#include <sstream>
#include <thread>
#include <utility>
#include <variant>

namespace splash::engine {
namespace {

// macOS counts the memory Metal frees as available only a moment later, 0.5
// to 1 s after Metal's own count drops on a 24 GB Mac mini. A start's last
// check of the host's reserve waits up to this long, checking again at this
// interval, for what the start gave back: the lanes its warmups left idle
// and the state of a warmup the host refused.
constexpr auto kMemoryReleaseWait = std::chrono::seconds(2);
constexpr auto kMemoryReleasePoll = std::chrono::milliseconds(100);

RuntimeBootstrapReport reportForPlan(const EngineMemoryPlan &plan) {
  RuntimeBootstrapReport report;
  report.budgetDescription = plan.breakdown().describe();
  report.untrackedReserveBytes = plan.breakdown().untrackedReserveBytes;
  return report;
}

RuntimeBootstrapReport
reportForResourceFailure(const RuntimeResourcesError &error) {
  RuntimeBootstrapReport report;
  report.resourceStage = error.stage();
  report.resourceFailure = error.failure();
  report.message = error.commandOutOfMemory() ? startMemoryRefusal(error.what()) : error.what();
  report.budgetDescription = error.budgetDescription();
  report.shortfall = error.shortfall();
  report.commandFailed = error.commandFailed();
  report.commandOutOfMemory = error.commandOutOfMemory();
  report.untrackedReserveBytes = error.untrackedReserveBytes();
  return report;
}

[[noreturn]] void fail(RuntimeBootstrapReport report,
                       RuntimeBootstrapStage stage, std::string message) {
  report.stage = stage;
  report.message = report.commandOutOfMemory ? startMemoryRefusal(message) : std::move(message);
  throw RuntimeBootstrapError(std::move(report));
}

// The --weights mode as the runtime precision line names it, and the
// --expert-weights mode after it: a start that loads q6k dense projections and
// Q4_K experts must not report "original", and the line has to name the mode
// the engine actually loaded (Bootstrap's precision line).
const char *weightsModeDescription(model::gguf::Float16Weights weights) noexcept {
  using Weights = model::gguf::Float16Weights;
  switch (weights) {
  case Weights::Published:
    return "original, as their files store them";
  case Weights::Q8_0:
    return "auto, 16-bit projections as Q8_0";
  case Weights::Q6_K:
    return "q6k, projection planes and the head as Q6_K";
  case Weights::Q5_K_Dense:
    return "q5k-dense, dense projections as Q5_K, the head Q6_K";
  case Weights::Q5_K:
    return "q5k, projection planes and the head as Q5_K";
  case Weights::Q4_K_Dense:
    return "q4k-dense, dense projections as Q4_K, the head Q6_K";
  case Weights::Q4_K:
    return "q4k, projection planes and the head as Q4_K";
  }
  return "unknown";
}

} // namespace

std::string_view runtimeBootstrapStageName(RuntimeBootstrapStage stage) {
  switch (stage) {
  case RuntimeBootstrapStage::ResourceAssembly:
    return "resource_assembly";
  case RuntimeBootstrapStage::ModelCreation:
    return "model_creation";
  case RuntimeBootstrapStage::MaximumPrefill:
    return "maximum_prefill";
  case RuntimeBootstrapStage::PrefillRowClasses:
    return "prefill_row_classes";
  case RuntimeBootstrapStage::DecodeWarmup:
    return "decode_warmup";
  case RuntimeBootstrapStage::CompositeStateRestore:
    return "composite_state_restore";
  case RuntimeBootstrapStage::AneFfnSetUp:
    return "ane_ffn_set_up";
  case RuntimeBootstrapStage::MemoryAudit:
    return "memory_audit";
  case RuntimeBootstrapStage::Ready:
    return "ready";
  }
  return "unknown";
}

std::string RuntimeBootstrapReport::describe() const {
  std::ostringstream out;
  out << (stage == RuntimeBootstrapStage::Ready ? "runtime bootstrap ready"
                                                : "runtime bootstrap failed")
      << " [" << runtimeBootstrapStageName(stage);
  if (resourceStage)
    out << '/' << runtimeResourceStageName(*resourceStage);
  out << "]: " << message;
  if (!memoryAudit.message.empty()) {
    out << '\n' << memoryAudit.describe();
  }
  if (!budgetDescription.empty())
    out << '\n' << budgetDescription;
  return out.str();
}

RuntimeBootstrapError::RuntimeBootstrapError(RuntimeBootstrapReport report)
    : std::runtime_error(report.describe()), report_(std::move(report)) {}

RuntimeBootstrapError::RuntimeBootstrapError(const RuntimeResourcesError &error)
    : RuntimeBootstrapError(reportForResourceFailure(error)) {}

std::optional<StartupRetryWindow::Clock::time_point>
StartupRetryWindow::retryUntil(const RuntimeBootstrapReport &failure,
                               Clock::time_point now) {
  if (failure.resourceFailure != RuntimeResourceFailure::HostCapacity &&
      failure.resourceFailure != RuntimeResourceFailure::DriverAllocation)
    return std::nullopt;
  const std::pair reached{failure.stage, failure.resourceStage};
  if (!deadline_ || reached > reached_) {
    deadline_ = now + length_;
    reached_ = reached;
  }
  if (now >= *deadline_)
    return std::nullopt;
  return deadline_;
}

protocol::ProtocolLimits protocolLimitsFor(
    const model::ModelCapabilities &capabilities, uint32_t maxContext) noexcept {
  protocol::ProtocolLimits limits;
  limits.maxPromptTokens = maxContext;
  limits.maxLogicalOutputTokens = maxContext;
  limits.maxTokenBatch = model::ExecutionLimits::maximumStepTokens;
  // A mask row at a lane's anchor and after each of its verify rows' tokens.
  limits.maxSimulationTokens = model::ExecutionLimits::targetVerifyRows;
  limits.maxMaskWords = model::maskWordsPerToken(capabilities.vocabularySize) *
                        (model::ExecutionLimits::targetVerifyRows + 1);
  limits.imagePatchPixels = capabilities.imagePatchPixels;
  return limits;
}

protocol::ReadyEvent readyEventFor(const model::ModelDescriptor &model,
                                   const EngineConfig &engine,
                                   const protocol::ProtocolLimits &limits, uint32_t lanes) {
  const std::span<const uint32_t> stops = std::visit(
      [](const auto &layout) { return layout.stopTokens.tokens(); }, model.target);
  return {.maxConcurrentRequests = lanes,
          .maxContextTokens = engine.maxContext,
          .vision = engine.maxImagePatches != 0,
          .vocabularySize = model.capabilities.vocabularySize,
          .stopTokens = {stops.begin(), stops.end()},
          .maskRows = limits.maxSimulationTokens + 1};
}

protocol::StartFailedEvent startFailedEvent(const RuntimeBootstrapReport &report) {
  using Kind = protocol::StartFailureKind;
  Kind kind = Kind::Internal;
  // A command that failed classes the start whatever its stage:
  // CommandMemory for want of GPU memory, else Internal. Neither the model's
  // files, a setting nor the budget refused it.
  if (report.commandFailed)
    kind = report.commandOutOfMemory ? Kind::CommandMemory : Kind::Internal;
  else if (report.shortfall)
    // A context refusal names the context its plan holds, at least one token.
    kind = report.shortfall->planContextTokens ? Kind::ContextBudget : Kind::MemoryBudget;
  else if (report.resourceFailure == RuntimeResourceFailure::HostCapacity)
    kind = Kind::HostMemory;
  else if (report.resourceFailure == RuntimeResourceFailure::DriverAllocation)
    kind = Kind::DriverAllocation;
  else if (report.resourceFailure == RuntimeResourceFailure::EngineCapacity)
    // The budget refused an allocation; no plan numbers.
    kind = Kind::MemoryBudget;
  else if (report.resourceStage)
    switch (*report.resourceStage) {
    case RuntimeResourceStage::Configuration:
      kind = Kind::Configuration;
      break;
    case RuntimeResourceStage::CapabilityValidation:
      kind = Kind::Device;
      break;
    case RuntimeResourceStage::ModelLoading:
      kind = Kind::Model;
      break;
    case RuntimeResourceStage::MemoryPlanning:
      kind = Kind::MemoryBudget;
      break;
    case RuntimeResourceStage::BackendCreation:
    case RuntimeResourceStage::StorageAllocation:
      break;
    }
  return {kind, report.shortfall.value_or(protocol::StartShortfall{}), report.message};
}

ServingRuntime::ServingRuntime(std::unique_ptr<RuntimeResources> resources,
                               std::unique_ptr<model::RuntimeModel> modelRuntime,
                               std::unique_ptr<NativeRuntime> nativeLoop,
                               protocol::ReadyEvent ready,
                               RuntimeBootstrapReport report,
                               std::function<double()> loopMaxTick)
    : resources_(std::move(resources)), model_(std::move(modelRuntime)),
      nativeLoop_(std::move(nativeLoop)),
      memoryControl_(resources_->memoryGovernor(), resources_->backend(),
                     *nativeLoop_),
      ready_(std::move(ready)), report_(std::move(report)), loopMaxTick_(std::move(loopMaxTick)) {
  sampleThermalState();
  // The runtime owns the loop and is never moved, so the loop never calls
  // a runtime that is gone.
  nativeLoop_->serveStatus([this] { return statusJson(); });
}

ServingRuntime::~ServingRuntime() {
  // Refuse new commands before the loop, the model and the resources they
  // reach are destroyed.
  resources_->backend().stop();
}

void ServingRuntime::announceReady() {
  // The per-operation guard RuntimeResources installed is only for startup:
  // once Ready, the engine meets memory pressure between its ticks, and the
  // backend counts each pipeline the warmups did not create.
  resources_->backend().setOperationGuard({});
  resources_->backend().beginServing();
  nativeLoop_->announceReady(ready_);
  resources_->beginServing();
}

std::string ServingRuntime::statusJson() {
  // Status can arrive during GPU work; allocation/command boundaries and
  // the safe-point pressure monitor already refresh the cached sample.
  metal::MetalBackend &backend = resources_->backend();
  const bool healthy = backend.healthy();
  StatusSample sample{.engine = nativeLoop_->statusSnapshot(),
                      .resourceWait = nativeLoop_->resourceWaitSnapshot(),
                      .weights = nativeLoop_->weightsSnapshot(),
                      .metrics = nativeLoop_->metricsSnapshot(),
                      .telemetry = model_->telemetry(),
                      .metalMemory = backend.memoryStats(),
                      .metalHealthy = healthy,
                      .metalFailureReason = healthy ? std::string{} : backend.unhealthyReason(),
                      .pipelinesCreatedWhileServing = backend.pipelinesCreatedWhileServing(),
                      .memoryGovernor = resources_->memoryGovernor().snapshot(),
                      .aneFfn = resources_->aneFfnSnapshot(),
                      .thermalState = thermalState_.state(),
                      .loopMaxTickMilliseconds = loopMaxTick_(),
                      .streamedTable = resources_->streamedTableStats(),
                      .streamedExperts = resources_->streamedExpertStats()};
  sample.cacheDamage = model::slotFileDamage();
  if (std::optional<KvSpillSnapshot> spill = resources_->kvSpillSnapshot())
    sample.kvSpill = StatusSample::KvSpill{.cache = std::move(*spill),
                                           .blockCache = resources_->kvBlockCacheStats(),
                                           .historyStream = resources_->kvHistoryStreamStats()};
  return runtimeStatusJson({.plan = resources_->memoryPlan(),
                            .cacheIdentity = resources_->cacheIdentity(),
                            .warmup = report_.warmup,
                            .memoryAudit = report_.memoryAudit},
                           sample);
}

void ServingRuntime::sampleThermalState() {
  const std::string transition = thermalState_.update(queryThermalState());
  if (!transition.empty())
    logLine(transition);
}

RuntimeBootstrapReport ServingRuntime::requireWarmup(
    const EngineMemoryPlan &memoryPlan, std::span<const uint32_t> prefillRowClasses,
    model::RuntimeModel &modelRuntime, KvPool &kvPool, WarmupProgress progress,
    ActualMemoryReporter memoryReporter, const std::function<uint32_t(double)> &setUp) {
  RuntimeBootstrapReport report = reportForPlan(memoryPlan);
  // Its steps: the prefill of the most rows, one of each row class, each
  // decode width, the state restore and, where given, the split's set-up,
  // each counted done as it ends.
  protocol::WarmingEvent warming{.steps = static_cast<uint32_t>(prefillRowClasses.size()) +
                                          memoryPlan.breakdown().maximumBatchWidth + 2 + (setUp ? 1 : 0)};
  progress(warming);
  const auto ended = [&] {
    ++warming.stepsDone;
    progress(warming);
  };
  auto run = [&](RuntimeBootstrapStage stage, WarmupStepStatus &status,
                 auto &&operation, bool optional = false) {
    model::WarmupStepResult result;
    const std::string name(runtimeBootstrapStageName(stage));
    try {
      result = operation();
    } catch (const metal::MetalAllocationError &error) {
      if (optional) {
        status = WarmupStepStatus::MemoryLimited;
        ended();
        return model::WarmupStepResult{};
      }
      report.resourceFailure = resourceAllocationFailure(error.failure());
      fail(report, stage, name + " threw: " + error.what());
    } catch (const metal::MetalBackendError &error) {
      report.commandFailed = true;
      report.commandOutOfMemory = error.outOfMemory();
      fail(report, stage, name + " threw: " + error.what());
    } catch (const std::exception &error) {
      fail(report, stage, name + " threw: " + error.what());
    } catch (...) {
      fail(report, stage, name + " threw an unknown exception");
    }
    if (!(result.wallSeconds > 0.0) || !std::isfinite(result.wallSeconds)) {
      std::string message = name + " did not complete a real measured path";
      if (!result.detail.empty())
        message += ": " + result.detail;
      fail(report, stage, std::move(message));
    }
    status = WarmupStepStatus::Complete;
    ended();
    return result;
  };

  double mostRowsMilliseconds = 0.0;
  {
    const KvPool::RunwayHold runway(kvPool);
    model::WarmupStepResult maximumPrefill =
        run(RuntimeBootstrapStage::MaximumPrefill, report.warmup.maximumPrefill,
            [&] {
              const double before = modelRuntime.telemetry().totalPrefillGpuSeconds;
              model::WarmupStepResult result = modelRuntime.warmupPrefill(model::ExecutionLimits::prefillTokenBudget);
              mostRowsMilliseconds = 1000.0 * (modelRuntime.telemetry().totalPrefillGpuSeconds - before);
              return result;
            });
    report.warmup.maximumPrefillDetail = maximumPrefill.detail;
    // A pipeline is created the first time a dispatch names it, so a class of
    // prefill chunk no warmup ran would create its kernels while its request
    // waited: 19 s cold for the 27B's first 17-row chunk on a 16-core Apple9
    // plan. A class needs no memory the prefill of the most rows did not, and
    // is required as that one is.
    for (const uint32_t rows : prefillRowClasses)
      run(RuntimeBootstrapStage::PrefillRowClasses, report.warmup.prefillRowClasses,
          [&] { return modelRuntime.warmupPrefill(rows); });
    const auto &budget = memoryPlan.breakdown();
    // Startup exercises only the widths and the restore the plan holds beside
    // what the start holds from its outset (EngineMemoryPlan::warmup); memory
    // keeps the others from their warmup. This is not a serving concurrency
    // limit: the engine still admits lanes dynamically.
    const EngineMemoryPlan::Warmup fits = memoryPlan.warmup(kvPool.runwayPages());
    for (uint32_t width = 1; width <= budget.maximumBatchWidth; ++width) {
      WarmupStepStatus &status = report.warmup.decodeBatches[width - 1];
      if (width > fits.decodeWidth ||
          (width > 1 && report.warmup.decodeBatches[width - 2] ==
                            WarmupStepStatus::MemoryLimited)) {
        status = WarmupStepStatus::MemoryLimited;
        ended();
      } else {
        run(RuntimeBootstrapStage::DecodeWarmup, status,
            [&] { return modelRuntime.warmupDecodeBatch(width); }, width > 1);
      }
      // The engine still admits a width memory kept from its warmup, whose
      // first cycle would create its kernels while its requests waited (a
      // cold 48- or 64-row tile took 0.9-1.6 s on a 24 GB M6): its cycles'
      // pipelines are created here, with no step run and no lane of its own
      // (RuntimeModel::prepareDecodeBatch). Where that fails the width
      // creates them as it serves, as it did without it.
      if (status != WarmupStepStatus::MemoryLimited)
        continue;
      try {
        static_cast<void>(modelRuntime.prepareDecodeBatch(width));
      } catch (const std::exception &error) {
        logWarning("The decode pipelines of ", width, " lanes were not created at the start: ", error.what());
      }
    }
    if (fits.restore) {
      run(RuntimeBootstrapStage::CompositeStateRestore, report.warmup.compositeStateRestore,
          [&] { return modelRuntime.warmupCompositeStateRestore(); }, true);
    } else {
      report.warmup.compositeStateRestore = WarmupStepStatus::MemoryLimited;
      ended();
    }
  }

  const auto audit = [&] {
    ActualMemoryReport actual;
    try {
      actual = memoryReporter();
    } catch (const metal::MetalAllocationError &error) {
      report.resourceFailure = resourceAllocationFailure(error.failure());
      fail(report, RuntimeBootstrapStage::MemoryAudit,
           std::string("actual memory reporting failed: ") + error.what());
    } catch (const std::exception &error) {
      fail(report, RuntimeBootstrapStage::MemoryAudit,
           std::string("actual memory reporting failed: ") + error.what());
    } catch (...) {
      fail(report, RuntimeBootstrapStage::MemoryAudit,
           "actual memory reporting failed with an unknown exception");
    }
    report.memoryAudit = auditActualMemory(memoryPlan, actual);
    if (!report.memoryAudit.valid) {
      fail(report, RuntimeBootstrapStage::MemoryAudit,
           report.memoryAudit.describe());
    }
  };
  audit();
  // The split a start left to set up joins last, at the least memory the
  // engine holds (1.7.0's joined before the KV pool and warmup): the audit
  // above gave back what the engine does not keep idle, and runs again after
  // it so that it sees the split.
  if (setUp) {
    WarmupStepStatus status = WarmupStepStatus::Pending;
    run(RuntimeBootstrapStage::AneFfnSetUp, status, [&] {
      const auto started = AwakeClock::now();
      if (const uint32_t rows = setUp(mostRowsMilliseconds)) {
        const KvPool::RunwayHold runway(kvPool, (rows + kv::kPageTokens - 1) / kv::kPageTokens *
                                                    memoryPlan.model().targetKvLayout.blockPages());
        return modelRuntime.warmupPrefill(rows);
      }
      // A set-up that left the GPU alone took at least the clock's tick (1 ns), even where the clock read none.
      return model::WarmupStepResult{"the GPU alone", std::max(millisecondsSince(started) / 1000.0, 1e-9), {}};
    }, true);
    audit();
  }
  report.stage = RuntimeBootstrapStage::Ready;
  report.message = "required warmup paths and memory audit passed";
  return report;
}

std::unique_ptr<ServingRuntime> ServingRuntime::start(
    RuntimeBootstrapConfig config,
    NativeRuntime::ByteSink output,
    std::function<double()> loopMaxTick) {
  if (!loopMaxTick)
    throw std::invalid_argument("the serving runtime was given no measure of its loop's ticks");
  std::unique_ptr<RuntimeResources> resources;
  try {
    resources = RuntimeResources::create(config.resources, config.nativeLoop.engine.maxContext);
  } catch (const RuntimeResourcesError &error) {
    throw RuntimeBootstrapError(error);
  }

  RuntimeBootstrapReport base = reportForPlan(resources->memoryPlan());
  const uint32_t planContext =
      resources->memoryPlan().maximumContextTokens();
  if (!planContext) {
    fail(std::move(base), RuntimeBootstrapStage::ModelCreation,
         "memory plan cannot hold one model token");
  }
  const uint32_t relaunchContext = config.resources.relaunchContext;
  if (relaunchContext) {
    // A relaunch, planned as the server's first engine was, for
    // --max-context or the automatic context, serves the context that
    // engine served, which its split left. A plan that holds less, as when
    // this Mac's memory budget shrank, has the relaunch serve that, and the
    // server adopts it from Ready (server/runtime.py).
    if (relaunchContext > planContext)
      logLine("The memory plan holds ", planContext, " tokens of context, less than the ",
              relaunchContext, " the server's first engine served.");
    config.nativeLoop.engine.maxContext = std::min(relaunchContext, planContext);
  } else if (!config.nativeLoop.engine.maxContext) {
    // The automatic context, which the plan holds and every start of the
    // model on this Mac that takes its calibration serves alike
    // (AneFfnOutcome::context).
    config.nativeLoop.engine.maxContext = resources->aneFfnOutcome().context;
  } else if (config.nativeLoop.engine.maxContext > planContext) {
    // --max-memory sets the budget only below this Mac's own; the SSD cache's
    // room bounds a context whose KV spills (ContextBounds::bound).
    const auto &budget = resources->memoryPlan().breakdown();
    const protocol::ShortfallBound bound =
        budget.contextBounds.bound() == "disk"
            ? protocol::ShortfallBound::Disk
            : memoryBound(budget.configuredMemoryLimitBytes, budget.hardBudgetBytes);
    base.shortfall = protocol::StartShortfall{.bound = bound, .planContextTokens = planContext};
    fail(std::move(base), RuntimeBootstrapStage::ModelCreation,
         "--max-context " + std::to_string(config.nativeLoop.engine.maxContext) +
             " exceeds the " + std::to_string(planContext) + " tokens the model and " +
             (bound == protocol::ShortfallBound::Disk        ? "the SSD cache's room for its KV"
              : bound == protocol::ShortfallBound::MaxMemory ? "--max-memory"
                                                             : "this Mac's memory") +
             " allow; omit it or pass at most " + std::to_string(planContext));
  }
  config.nativeLoop.engine.vocabularySize =
      config.resources.model.capabilities.vocabularySize;
  // Images are admitted up to the server's pixel cap; a model without vision
  // admits none.
  config.nativeLoop.engine.maxImagePatches =
      config.resources.model.hasVision() ? config.resources.maximumImagePatches
                                         : 0;
  config.nativeLoop.engine.imagePatchPixels = config.resources.model.capabilities.imagePatchPixels;
  // An image start whose vision memory and prompt cannot fit together spills,
  // or else is refused before it takes any (Engine::imagesFit).
  if (config.nativeLoop.engine.maxImagePatches)
    config.nativeLoop.engine.residentTokensBeside = [plan = resources->memoryPlan()](uint64_t bytes) {
      return plan.residentTokensBeside(bytes, true);
    };

  std::unique_ptr<model::RuntimeModel> modelRuntime;
  try {
    // The plan's fixed bytes already proved the arenas' sum fits.
    const auto &budget = resources->memoryPlan().breakdown();
    // Admission reports a refusal by its failure alone. One raised while the
    // runtime allocates keeps its own message, which says what to do.
    std::string refusal;
    const metal::AllocationResult arenas =
        resources->memoryGovernor().allocationAdmission()(
            budget.sharedPrefillBytes + budget.sharedDecodeBytes, [&] {
              try {
                modelRuntime = model::createRuntime(resources->modelContext());
              } catch (const metal::MetalAllocationError &error) {
                refusal = error.what();
                throw;
              }
            });
    if (!arenas) {
      throw metal::MetalAllocationError(
          refusal.empty() ? std::string("unable to admit model arenas: ") +
                                metal::allocationFailureName(arenas.failure)
                          : refusal,
          arenas.failure);
    }
  } catch (const metal::MetalAllocationError &error) {
    base.resourceFailure = resourceAllocationFailure(error.failure());
    fail(std::move(base), RuntimeBootstrapStage::ModelCreation,
         std::string("modelRuntime creation failed: ") + error.what());
  } catch (const std::exception &error) {
    fail(std::move(base), RuntimeBootstrapStage::ModelCreation,
         std::string("modelRuntime creation failed: ") + error.what());
  } catch (...) {
    fail(std::move(base), RuntimeBootstrapStage::ModelCreation,
         "modelRuntime creation failed with an unknown exception");
  }
  // The parser and engine consume the same resolved ceiling. In automatic
  // mode it cannot be known until resource planning has measured the device.
  const protocol::ProtocolLimits limits = protocolLimitsFor(
      config.resources.model.capabilities, config.nativeLoop.engine.maxContext);
  const protocol::ReadyEvent ready =
      readyEventFor(config.resources.model, config.nativeLoop.engine, limits,
                    resources->memoryPlan().breakdown().maximumBatchWidth);
  std::unique_ptr<NativeRuntime> nativeLoop;
  try {
    connectToGovernor(config.nativeLoop.engine, resources->memoryGovernor());
    // The model's pools join the ledger, which ranks them after the sources
    // the engine registers as it is built (the cache, then the engine's own
    // victims), and the ledger logs each decision it makes.
    MemoryLedger &ledger = resources->memoryGovernor().ledger();
    for (model::ElasticPool *pool : modelRuntime->pools())
      ledger.addPool(*pool);
    ledger.setDecisionLog([](std::string_view line) { logLine(line); });
    config.nativeLoop.engine.spill = resources->spillConfig();
    config.nativeLoop.engine.weights = WeightResidencyConfig{
        .weights = &resources->releasableMemory(),
        .admit = resources->memoryGovernor().allocationAdmission(),
        .idleReleaseMilliseconds = 1000.0 * config.resources.idleReleaseSeconds};
    config.nativeLoop.engineFailed = [owner = resources.get()] { owner->engineFailed(); };
    nativeLoop = std::make_unique<NativeRuntime>(
        config.nativeLoop, resources->cache(),
        *modelRuntime, std::move(output), limits);
  } catch (const metal::MetalAllocationError &error) {
    base.resourceFailure = resourceAllocationFailure(error.failure());
    fail(std::move(base), RuntimeBootstrapStage::ModelCreation,
         std::string("native loop creation failed: ") + error.what());
  } catch (const std::exception &error) {
    fail(std::move(base), RuntimeBootstrapStage::ModelCreation,
         std::string("native loop creation failed: ") + error.what());
  }

  RuntimeResources *resourcesPointer = resources.get();
  model::RuntimeModel *modelPointer = modelRuntime.get();
  NativeRuntime *loopPointer = nativeLoop.get();
  // A split left to set up joins as the warmup's last step, with the GPU time
  // of its prefill of a full chunk on the GPU alone, which gives the mixer;
  // a prefill of the least rows it takes creates its kernels.
  std::function<uint32_t(double)> aneFfn;
  if (resources->aneFfnPending())
    aneFfn = [resourcesPointer, modelPointer, loopPointer](double gpuMilliseconds) {
      resourcesPointer->finishAneFfn(gpuMilliseconds, *modelPointer);
      loopPointer->refreshCommandLimits();
      return resourcesPointer->aneFfnMinimumRows();
    };
  RuntimeBootstrapReport report = requireWarmup(
      resources->memoryPlan(), modelRuntime->prefillRowClasses(), *modelRuntime, resources->kvPool(),
      [loopPointer](const protocol::WarmingEvent &event) { loopPointer->announceWarming(event); },
      [resourcesPointer, modelPointer] {
        // Audit every attempted warmup before reclaiming idle buffers.
        // Wider batches and cache memory grow on demand after Ready.
        ActualMemoryReport report = resourcesPointer->actualMemoryReport(
            modelPointer->actualRuntimeMemory());
        // Keep what the first request starts from: one lane's state buffers
        // and one empty KV extent. No cache data is evicted.
        while (modelPointer->releaseIdleBuffer(true)) {
        }
        static_cast<void>(resourcesPointer->cache().releaseEmptyExtents(true));
        // The last check of the host's reserve before Ready weighs what the
        // engine serves with, not the lanes the optional warmups left idle.
        const auto deadline = AwakeClock::now() + kMemoryReleaseWait;
        for (;;) {
          try {
            resourcesPointer->backend().checkOperation();
            break;
          } catch (const metal::MetalAllocationError &) {
            if (AwakeClock::now() >= deadline)
              throw;
          }
          std::this_thread::sleep_for(kMemoryReleasePoll);
        }
        return report;
      },
      aneFfn);
  // The precision the runtime runs at, once warmup has planned every class of
  // chunk and step: how the target's 16-bit projections loaded, then its KV
  // cache, cached states and activations.
  const DeviceCapabilities &device = resources->backend().capabilities();
  logLine("Runtime precision on GPU family ", device.appleGpuFamily, " with ", device.gpuCoreCount, " cores: weights ",
          weightsModeDescription(config.resources.weights), " (--weights), KV cache ",
          kv::formatName(resources->cacheIdentity().kvLayout.format), " (--kv-format), cached states ",
          resources->cacheIdentity().cachedStates, " (--cached-states), activations ",
          modelRuntime->activationsDescription(config.nativeLoop.engine.maxContext), " (--activations)",
          resources->aneFfnMinimumRows() ? "; the Neural Engine FFN split multiplies its share in int8" : "",
          config.resources.expertWeights == model::gguf::ExpertWeights::Q4_K
              ? ", routed experts above Q4_K as Q4_K (--expert-weights)"
          : config.resources.expertWeights == model::gguf::ExpertWeights::Q3_K
              ? ", routed down experts above Q3_K as Q3_K, gate/up above Q4_K as Q4_K (--expert-weights)"
              : "",
          ".");
  // The pools start at their floors and grow before Ready into the room the
  // host's rule for growth leaves (MemoryGovernor::growToTargets), which
  // serving's control passes keep to, at macOS's pressure now: a warning that
  // began during the start holds them at their floors.
  resources->memoryGovernor().growToTargets(nativeLoop->monotonicMilliseconds(),
                                            config.resources.memoryPressure ? config.resources.memoryPressure()
                                                                            : MemoryPressure::Normal);

  return std::unique_ptr<ServingRuntime>(
      new ServingRuntime(std::move(resources), std::move(modelRuntime), std::move(nativeLoop), ready,
                         std::move(report), std::move(loopMaxTick)));
}

} // namespace splash::engine
