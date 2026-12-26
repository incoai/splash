#include "engine/Bootstrap.hpp"
#include "StderrLine.hpp"
#include "model/WeightStore.hpp"

#include <algorithm>
#include <cmath>
#include <span>
#include <sstream>
#include <thread>
#include <utility>
#include <variant>

namespace splash::engine {
namespace {

// macOS counts what Metal frees as available a moment later; a start's last check of the reserve waits for it.
constexpr auto kMemoryReleaseWait = std::chrono::seconds(2);
constexpr auto kMemoryReleasePoll = std::chrono::milliseconds(100);

RuntimeBootstrapReport reportForPlan(const EngineMemoryPlan &plan) {
  RuntimeBootstrapReport report;
  report.budgetDescription = plan.breakdown().describe();
  return report;
}

// `why`, and the advice where another process holds the memory.
std::string startFailureMessage(protocol::StartFailureKind kind, std::string why) {
  return kind == protocol::StartFailureKind::CommandMemory ? startMemoryRefusal(why) : why;
}

[[noreturn]] void fail(RuntimeBootstrapReport report,
                       RuntimeBootstrapStage stage, std::string message) {
  report.stage = stage;
  report.message = startFailureMessage(report.kind, std::move(message));
  throw RuntimeBootstrapError(std::move(report));
}

[[noreturn]] void fail(RuntimeBootstrapReport report, RuntimeBootstrapStage stage, const std::string &what,
                       const std::exception &error) {
  report.kind = startFailureKind(error);
  fail(std::move(report), stage, what + error.what());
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
    : RuntimeBootstrapError(RuntimeBootstrapReport{.resourceStage = error.stage(),
                                                   .kind = error.kind(),
                                                   .message = startFailureMessage(error.kind(), error.what()),
                                                   .budgetDescription = error.budgetDescription(),
                                                   .shortfall = error.shortfall()}) {}

std::optional<StartupRetryWindow::Clock::time_point>
StartupRetryWindow::retryUntil(const RuntimeBootstrapReport &failure,
                               Clock::time_point now) {
  if (failure.kind != protocol::StartFailureKind::HostMemory &&
      failure.kind != protocol::StartFailureKind::DriverAllocation)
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
  // One mask row at a lane's anchor and one after each of its verify rows.
  limits.maxSimulationTokens = model::ExecutionLimits::targetVerifyRows;
  limits.maxMaskWords = model::maskWordsPerToken(capabilities.vocabularySize) *
                        (model::ExecutionLimits::targetVerifyRows + 1);
  limits.imagePatchPixels = capabilities.imagePatchPixels;
  limits.videoPool = capabilities.videoPool;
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
  return {report.kind, report.shortfall.value_or(protocol::StartShortfall{}), report.message};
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
  // Safe: the runtime owns the loop and is never moved.
  nativeLoop_->serveStatus([this] { return statusJson(); });
}

ServingRuntime::~ServingRuntime() {
  // Before the loop, the model and the resources that commands reach are destroyed.
  resources_->backend().stop();
}

void ServingRuntime::announceReady() {
  // The per-operation guard is only for startup: from here on the engine meets memory pressure between its ticks.
  resources_->backend().setOperationGuard({});
  resources_->backend().beginServing();
  nativeLoop_->announceReady(ready_);
  resources_->beginServing();
}

std::string ServingRuntime::statusJson() {
  // Status can arrive during GPU work, so it reads cached samples and does not refresh them.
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
  // Each step counts as done when it ends, whatever its outcome.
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
    } catch (const std::exception &error) {
      if (!optional || !dynamic_cast<const metal::MetalAllocationError *>(&error))
        fail(report, stage, name + " threw: ", error);
      status = WarmupStepStatus::MemoryLimited;
      ended();
      return model::WarmupStepResult{};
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
              // The split's set-up needs the time of every layer.
              model::WarmupStepResult result =
                  modelRuntime.warmupPrefill(model::ExecutionLimits::prefillTokenBudget,
                                             setUp ? model::PrefillWarmup::Run : model::PrefillWarmup::RunFirstLayers);
              mostRowsMilliseconds = 1000.0 * (modelRuntime.telemetry().totalPrefillGpuSeconds - before);
              return result;
            });
    report.warmup.maximumPrefillDetail = maximumPrefill.detail;
    // A request would wait for these kernels. A class needs no more memory than the largest prefill, so it is required.
    for (const uint32_t rows : prefillRowClasses)
      run(RuntimeBootstrapStage::PrefillRowClasses, report.warmup.prefillRowClasses,
          [&] { return modelRuntime.warmupPrefill(rows, model::PrefillWarmup::PipelinesOnly); });
    const auto &budget = memoryPlan.breakdown();
    // Warms only the widths that fit now; this is no limit on concurrency when serving.
    const EngineMemoryPlan::Warmup fits = memoryPlan.warmup(kvPool.runwayPages());
    std::vector<uint32_t> unrun;
    for (uint32_t width = 1; width <= budget.maximumBatchWidth; ++width) {
      WarmupStepStatus &status = report.warmup.decodeBatches[width - 1];
      if (width > fits.decodeWidth ||
          (width > 1 && report.warmup.decodeBatches[width - 2] ==
                            WarmupStepStatus::MemoryLimited))
        status = WarmupStepStatus::MemoryLimited;
      if (status == WarmupStepStatus::Pending && modelRuntime.runsDecodeWarmup(width))
        run(RuntimeBootstrapStage::DecodeWarmup, status,
            [&] { return modelRuntime.warmupDecodeBatch(width); }, width > 1);
      else
        ended();
      if (status != WarmupStepStatus::Complete)
        unrun.push_back(width);
    }
    // Those not created here are created while serving.
    try {
      if (!unrun.empty())
        modelRuntime.prepareDecodeBatches(unrun, [&](uint32_t width) {
          WarmupStepStatus &status = report.warmup.decodeBatches[width - 1];
          if (status == WarmupStepStatus::Pending)
            status = WarmupStepStatus::Prepared;
        });
    } catch (const std::exception &error) {
      logWarning("The decode pipelines of some batch widths were not created at the start: ", error.what());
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
    } catch (const std::exception &error) {
      fail(report, RuntimeBootstrapStage::MemoryAudit, "actual memory reporting failed: ", error);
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
  // The split joins last, when the engine holds the least memory. The second audit then sees it.
  if (setUp) {
    WarmupStepStatus status = WarmupStepStatus::Pending;
    run(RuntimeBootstrapStage::AneFfnSetUp, status, [&] {
      const auto started = AwakeClock::now();
      if (const uint32_t rows = setUp(mostRowsMilliseconds)) {
        const KvPool::RunwayHold runway(kvPool, kv::pagesOf(rows) * memoryPlan.model().targetKvLayout.blockPages());
        return modelRuntime.warmupPrefill(rows);
      }
      // More than zero even where the clock did not advance, as run() requires a measured time.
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
  if (config.resources.model.lora) {
    config.nativeLoop.engine.defaultAdapterInvocationTokens = config.resources.model.lora->invocationTokens;
    config.nativeLoop.startupAdapter = NativeLoopConfig::StartupAdapter{
        config.resources.model.lora->addedTokens, config.resources.model.lora->firstAddedToken,
        model::weightDigest("startup:" + resources->cacheIdentity().targetModelSha256)};
  }
  const uint32_t planContext =
      resources->memoryPlan().maximumContextTokens();
  if (!planContext) {
    fail(std::move(base), RuntimeBootstrapStage::ModelCreation,
         "memory plan cannot hold one model token");
  }
  const uint32_t relaunchContext = config.resources.relaunchContext;
  if (relaunchContext) {
    // A relaunch keeps the context the server's first engine served, or serves less where the plan now holds less.
    if (relaunchContext > planContext)
      logLine("The memory plan holds ", planContext, " tokens of context, less than the ",
              relaunchContext, " the server's first engine served.");
    config.nativeLoop.engine.maxContext = std::min(relaunchContext, planContext);
  } else if (!config.nativeLoop.engine.maxContext) {
    config.nativeLoop.engine.maxContext = resources->aneFfnOutcome().context;
  } else if (config.nativeLoop.engine.maxContext > planContext) {
    // --max-memory only ever lowers this Mac's own budget; the room of the SSD cache bounds a context whose KV spills.
    const auto &budget = resources->memoryPlan().breakdown();
    const protocol::ShortfallBound bound =
        budget.contextBounds.bound() == "disk"
            ? protocol::ShortfallBound::Disk
            : memoryBound(budget.configuredMemoryLimitBytes, budget.hardBudgetBytes);
    base.kind = protocol::StartFailureKind::ContextBudget;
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
  config.nativeLoop.engine.maxImagePatches =
      config.resources.model.hasVision() ? config.resources.maximumImagePatches
                                         : 0;
  config.nativeLoop.engine.imagePatchPixels = config.resources.model.capabilities.imagePatchPixels;
  if (config.nativeLoop.engine.maxImagePatches) {
    config.nativeLoop.engine.pixelStagingBytes =
        pixelStagingFor(config.resources.model.capabilities.videoPool, config.resources.maximumVideoBytes);
    // An image request whose vision memory and prompt do not fit together spills or is refused before it takes any.
    config.nativeLoop.engine.residentTokensBeside = [plan = resources->memoryPlan()](uint64_t bytes) {
      return plan.residentTokensBeside(bytes, true);
    };
  }

  std::unique_ptr<model::RuntimeModel> modelRuntime;
  try {
    // The plan already proved that the arenas fit.
    const auto &budget = resources->memoryPlan().breakdown();
    // Admission reports only the kind of failure, so the message of the exception is kept, which says what to do.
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
  } catch (const std::exception &error) {
    fail(std::move(base), RuntimeBootstrapStage::ModelCreation, "modelRuntime creation failed: ", error);
  } catch (...) {
    fail(std::move(base), RuntimeBootstrapStage::ModelCreation,
         "modelRuntime creation failed with an unknown exception");
  }
  // Parser and engine share this limit, which is known only once the resources are planned.
  const protocol::ProtocolLimits limits = protocolLimitsFor(
      config.resources.model.capabilities, config.nativeLoop.engine.maxContext);
  protocol::ReadyEvent ready =
      readyEventFor(config.resources.model, config.nativeLoop.engine, limits,
                    resources->memoryPlan().breakdown().maximumBatchWidth);
  ready.repliesFile = resources->repliesFile();
  std::unique_ptr<NativeRuntime> nativeLoop;
  try {
    connectToGovernor(config.nativeLoop.engine, resources->memoryGovernor());
    // The ledger ranks the pools after the victim sources, which the engine registers as it is built.
    MemoryLedger &ledger = resources->memoryGovernor().ledger();
    for (model::ElasticPool *pool : modelRuntime->pools())
      ledger.addPool(*pool);
    ledger.setDecisionLog([](std::string_view line) { logLine(line); });
    config.nativeLoop.engine.spill = resources->spillConfig();
    resources->releasableMemory().addStepScratch(modelRuntime->stepScratch());
    config.nativeLoop.engine.weights = WeightResidencyConfig{
        .weights = &resources->releasableMemory(),
        .admit = resources->memoryGovernor().allocationAdmission(),
        .idleReleaseMilliseconds = 1000.0 * config.resources.idleReleaseSeconds};
    config.nativeLoop.prepareAdapter = [model = modelRuntime.get(), owner = resources.get()](
                                           const std::filesystem::path &path, const model::AdapterReuse &reuse,
                                           const model::AdapterOwner &engineThread) {
      bool resident = false;
      engineThread.run([&] { resident = !owner->releasableMemory().released(); }, false);
      const metal::AllocationAdmission admit = [owner](uint64_t bytes, const auto &allocation) {
        MemoryGovernor &governor = owner->memoryGovernor();
        MemoryLedger &ledger = governor.ledger();
        const ClaimId claim = ledger.open({.cls = ClaimClass::Optional, .timing = NeedTiming::Immediate});
        struct CloseClaim {
          MemoryLedger &ledger;
          ClaimId claim;
          ~CloseClaim() { ledger.close(claim); }
        } close{ledger, claim};
        const MemoryGovernor::Scope scope(governor, claim);
        return governor.allocationAdmission()(bytes, allocation);
      };
      return model->prepareRequestAdapter(path, admit, reuse, resident, engineThread);
    };
    config.nativeLoop.releaseAdapterWorkspace = [model = modelRuntime.get()] { model->releaseAdapterWorkspace(); };
    nativeLoop = std::make_unique<NativeRuntime>(
        config.nativeLoop, resources->cache(),
        *modelRuntime, std::move(output), limits);
  } catch (const std::exception &error) {
    fail(std::move(base), RuntimeBootstrapStage::ModelCreation, "native loop creation failed: ", error);
  }

  RuntimeResources *resourcesPointer = resources.get();
  model::RuntimeModel *modelPointer = modelRuntime.get();
  NativeRuntime *loopPointer = nativeLoop.get();
  // Given the GPU time of the warmup's full-chunk prefill; returns the fewest rows the split takes.
  std::function<uint32_t(double)> aneFfn;
  if (resources->aneFfnPending())
    aneFfn = [resourcesPointer, modelPointer](double gpuMilliseconds) {
      resourcesPointer->finishAneFfn(gpuMilliseconds, *modelPointer);
      return resourcesPointer->aneFfnMinimumRows();
    };
  RuntimeBootstrapReport report = requireWarmup(
      resources->memoryPlan(), modelRuntime->prefillRowClasses(), *modelRuntime, resources->kvPool(),
      [loopPointer](const protocol::WarmingEvent &event) { loopPointer->announceWarming(event); },
      [resourcesPointer, modelPointer] {
        // Audit every warmup before reclaiming idle buffers.
        ActualMemoryReport report = resourcesPointer->actualMemoryReport(
            modelPointer->actualRuntimeMemory());
        // Keep what the first request starts from: one lane's state buffers and one empty KV extent.
        static_cast<void>(modelPointer->releaseIdleBuffers(true));
        static_cast<void>(resourcesPointer->cache().releaseEmptyExtents(true));
        // The last check of the host's reserve weighs what the engine serves with, not the warmups' idle lanes.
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
  // Logged after warmup, which has planned every kind of chunk and step.
  const DeviceCapabilities &device = resources->backend().capabilities();
  logLine("Runtime precision on GPU family ", device.appleGpuFamily, " with ", device.gpuCoreCount, " cores: weights ",
          config.resources.weights == model::gguf::Float16Weights::Q8_0 ? "auto, 16-bit projections as Q8_0"
                                                                        : "original, as their files store them",
          " (--weights), KV cache ", kv::formatName(resources->cacheIdentity().kvLayout.format),
          " (--kv-format), cached states ",
          resources->cacheIdentity().cachedStates, " (--cached-states), activations ",
          modelRuntime->activationsDescription(config.nativeLoop.engine.maxContext), " (--activations)",
          resources->aneFfnMinimumRows() ? "; the Neural Engine FFN split multiplies its share in int8" : "", ".");
  // The pools start at their floors. A memory warning that began during the start keeps them there.
  resources->memoryGovernor().growToTargets(nativeLoop->monotonicMilliseconds(),
                                            config.resources.memoryPressure ? config.resources.memoryPressure()
                                                                            : MemoryPressure::Normal);

  return std::unique_ptr<ServingRuntime>(
      new ServingRuntime(std::move(resources), std::move(modelRuntime), std::move(nativeLoop), ready,
                         std::move(report), std::move(loopMaxTick)));
}

} // namespace splash::engine
