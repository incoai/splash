#include "AwakeClock.hpp"
#include "LegacyWeightCache.hpp"
#include "StderrLine.hpp"
#include "Supervision.hpp"
#include "VideoFrames.hpp"
#include "engine/FdTransport.hpp"
#include "engine/Bootstrap.hpp"
#include "engine/Json.hpp"
#include "engine/MemoryPlan.hpp"
#include "engine/NativeArguments.hpp"
#include "engine/ResidentCache.hpp"
#include "model/ModelDescriptor.hpp"

#include <IOKit/pwr_mgt/IOPMLib.h>
#include <dispatch/dispatch.h>
#include <mach-o/dyld.h>
#include <mach/mach_error.h>
#include <sysexits.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#ifndef SPLASH_BUILD_ID
#error "production build requires the generated BuildIdentity.hpp"
#endif

namespace splash {
namespace {

// The dispatch queue only wakes control; the native thread samples the pressure and decides on allocation and reclaim.
class MemoryPressureMonitor final {
public:
  explicit MemoryPressureMonitor(std::function<void()> notify)
      : queue_(dispatch_queue_create("com.splash.memory-pressure",
                                     DISPATCH_QUEUE_SERIAL)) {
    source_ = dispatch_source_create(
        DISPATCH_SOURCE_TYPE_MEMORYPRESSURE, 0,
        DISPATCH_MEMORYPRESSURE_NORMAL | DISPATCH_MEMORYPRESSURE_WARN |
            DISPATCH_MEMORYPRESSURE_CRITICAL, queue_);
    if (!source_)
      throw std::runtime_error("unable to create memory-pressure monitor");
    dispatch_source_set_event_handler(source_, ^{ notify(); });
    dispatch_activate(source_);
    timer_ = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, queue_);
    if (!timer_) {
      dispatch_source_cancel(source_);
      dispatch_sync(queue_, ^{});
      throw std::runtime_error("unable to create memory-pressure timer");
    }
    // Notifications are coarse, so the control handler also samples host headroom twice a second. An idle engine's
    // write-behind, weight release and trim run on these wake-ups too.
    dispatch_source_set_timer(
        timer_, dispatch_time(DISPATCH_TIME_NOW, 500 * NSEC_PER_MSEC),
        500 * NSEC_PER_MSEC, 100 * NSEC_PER_MSEC);
    dispatch_source_set_event_handler(timer_, ^{ notify(); });
    dispatch_activate(timer_);
  }
  ~MemoryPressureMonitor() {
    dispatch_source_cancel(timer_);
    dispatch_source_cancel(source_);
    dispatch_sync(queue_, ^{});
  }
  MemoryPressureMonitor(const MemoryPressureMonitor &) = delete;
  MemoryPressureMonitor &operator=(const MemoryPressureMonitor &) = delete;
  [[nodiscard]] engine::MemoryPressure pressure() const noexcept {
    // Notifications select individual processes and may arrive late, so sample the system level.
    return engine::querySystemMemoryPressure().value_or(engine::MemoryPressure::Normal);
  }

private:
  dispatch_queue_t queue_;
  dispatch_source_t source_;
  dispatch_source_t timer_;
};

// Prevents idle sleep while held, as `caffeinate -i` does; without the assertion the engine serves on.
class IdleSleepAssertion final {
public:
  IdleSleepAssertion() = default;
  ~IdleSleepAssertion() { hold(false); }
  IdleSleepAssertion(const IdleSleepAssertion &) = delete;
  IdleSleepAssertion &operator=(const IdleSleepAssertion &) = delete;

  void hold(bool held) noexcept {
    if (held == (assertion_ != kIOPMNullAssertionID))
      return;
    if (!held) {
      IOPMAssertionRelease(assertion_);
      assertion_ = kIOPMNullAssertionID;
      return;
    }
    const IOReturn result = IOPMAssertionCreateWithName(
        kIOPMAssertPreventUserIdleSystemSleep, kIOPMAssertionLevelOn,
        CFSTR("Splash is serving a request"), &assertion_);
    if (result == kIOReturnSuccess)
      return;
    assertion_ = kIOPMNullAssertionID;
    if (reported_)
      return;
    reported_ = true;
    logLine("Splash cannot keep the Mac awake while requests run (",
            mach_error_string(result), "); it may sleep during one.");
  }

private:
  IOPMAssertionID assertion_ = kIOPMNullAssertionID;
  bool reported_ = false;
};

void printUsage(std::string_view executable) {
  const std::string command(executable);
  writeStderrLine(
      "usage: " + command +
      " serve-native MODEL_DIRECTORY"
      " MAX_CONTEXT|auto MAX_MEMORY_BYTES|auto [MAX_CACHE_DISK_BYTES]"
      " [--kv-format int8|bf16|nvfp4|q4_gs32_zpf16] [--state-format fp32|bf16] [--cached-states int8|exact] [--decode-share SHARE]"
      " [--decode-gap MS] [--gpu-share PERCENT]"
      " [--max-image-patches PATCHES] [--max-video-bytes BYTES] [--persistent-cache on|off] [--cache-dir DIRECTORY]"
      " [--max-cache-disk-writes BYTES] [--cache-history-spacing TOKENS]"
      " [--cache-point-spacing TOKENS] [--cache-first oldest|newest] [--prefill-checkpoints TOKENS]"
      " [--idle-release SECONDS|off] [--idle-sleep prevent|allow] [--ane on|off] [--ane-calibration again]"
      " [--activations auto|bf16] [--weights original|auto] [--relaunch-context TOKENS]"
      " [--ple-memory BYTES|auto|off] [--ple-file-cache on|off|auto]"
      " [--expert-memory BYTES|auto|off] [--expert-file-cache on|off] [--experts-per-token N] [--output-keep-list FILE]"
      " [--mtp-keep-list FILE] [--ane-delta on|off] [--row-bits 4] [--head-screen on|off]"
      " [--sparse-kv-format fp8|bf16|int8|int4[,PREDICTOR]] [--sparse-kv-window TOKENS[,IMPORTANT]]"
      " [--sparse-kv-memory BYTES|auto]"
      " [--kv-spill always] [--verify-rows auto|all]"
      " [--max-concurrent-requests REQUESTS] [--loop-adapter DIRECTORY]");
  writeStderrLine("       " + command + " model-check mlx-affine none|safetensors CONFIG [SHARDS] [DRAFT_CONFIG]");
  writeStderrLine("       " + command + " model-check mistral none|safetensors PARAMS SHARDS");
  writeStderrLine("       " + command + " model-check gguf none|gguf CONFIG GGUF_HEADERS [DRAFT_CONFIG]");
  writeStderrLine("       " + command + " vision-check mlx-affine|gguf safetensors|gguf CONFIG ROOT [headers]");
  writeStderrLine("       " + command + " device-check");
  writeStderrLine("       " + command + " families");
  writeStderrLine("       " + command + " video-frames VIDEO_FILE");
}

// Reports the exception in flight on stderr and returns its exit status from sysexits(3).
int reportFailure(std::string_view executable) {
  try {
    throw;
  } catch (const engine::UsageError &error) {
    writeStderrLine(std::string("error: ") + error.what());
    printUsage(executable);
    return EX_USAGE;
  } catch (const engine::ModelRootError &error) {
    writeStderrLine(std::string("error: ") + error.what());
    return EX_DATAERR;
  } catch (const std::system_error &error) {
    writeStderrLine(std::string("error: native runtime I/O failed: ") + error.what());
    return static_cast<int>(engine::NativeProcessExit::IoFailure);
  } catch (const std::exception &error) {
    writeStderrLine(std::string("error: ") + error.what());
    return static_cast<int>(engine::NativeProcessExit::EngineFailure);
  }
}

std::filesystem::path executablePath() {
  uint32_t size = 0;
  _NSGetExecutablePath(nullptr, &size);
  std::string path(size, '\0');
  if (_NSGetExecutablePath(path.data(), &size) != 0)
    throw std::runtime_error("could not resolve executable path");
  return std::filesystem::canonical(path.c_str());
}

// Empty without a home directory.
std::filesystem::path splashCaches() {
  const char *home = std::getenv("HOME");
  return home && *home ? std::filesystem::path(home) / "Library/Caches/Splash"
                       : std::filesystem::path();
}

engine::RuntimeBootstrapConfig
bootstrapConfig(const engine::NativeArguments &arguments) {
  engine::RuntimeBootstrapConfig config{.resources = arguments.resources};
  config.resources.metallibPath =
      executablePath().parent_path() / "splash.metallib";
  config.resources.buildId = SPLASH_BUILD_ID;
  if (const std::filesystem::path caches = splashCaches();
      config.resources.cacheRoot.empty() && !caches.empty())
    config.resources.cacheRoot = caches / "prefix-cache";
  config.nativeLoop.engine.cachePointSpacingTokens = arguments.cachePointSpacingTokens;
  config.nativeLoop.engine.cacheNewestPointFirst = arguments.cacheNewestPointFirst;
  config.nativeLoop.engine.prefillCheckpointTokens =
      arguments.prefillCheckpointTokens.value_or(engine::kPrefillCheckpointTokens);
  config.nativeLoop.engine.maxContext = arguments.maxContext;
  config.nativeLoop.engine.scheduling = arguments.scheduling;
  config.nativeLoop.gpuSharePercent = arguments.gpuSharePercent;
  return config;
}

// Writes the newest restore points to disk, then closes the cache; one whose engine fails meanwhile ends uncleanly.
void closePersistentCache(engine::FdTransport &transport, engine::NativeRuntime &loop,
                          const std::function<bool()> &close) {
  const bool flushed = transport.runFlush(loop, supervision::kFlush);
  if (!loop.engineHealthy()) {
    writeStderrLine("error: the engine failed while it saved its newest restore points (" +
                    loop.engineFailure() + ")");
    return;
  }
  if (!flushed)
    logLine("Persistent cache: stopping before every newest restore point reached the disk.");
  if (!close())
    writeStderrLine("error: the persistent cache did not reach the disk; the next start takes it "
                    "back on probation.");
}

// Ends a start that failed before Ready: the report on stderr first, then the StartFailed frame,
// so that the server's line follows the report.
int refuseStart(engine::FdTransport &transport, std::string_view executable) {
  const int exit = reportFailure(executable);
  using Kind = protocol::StartFailureKind;
  protocol::StartFailedEvent failure;
  try {
    throw;
  } catch (const engine::UsageError &error) {
    failure = {.kind = Kind::Configuration, .message = error.what()};
  } catch (const engine::ModelRootError &error) {
    failure = {.kind = Kind::Model, .message = error.what()};
  } catch (const engine::RuntimeBootstrapError &error) {
    failure = engine::startFailedEvent(error.report());
  } catch (const std::exception &error) {
    failure = {.kind = Kind::Internal, .message = error.what()};
  }
  const auto frame = protocol::serializeEvent(failure, protocol::ProtocolLimits{});
  if (!frame)
    return exit;
  try {
    transport.outputSink()(*frame.value);
  } catch (...) {
  }
  return exit;
}

// Single-sequence targets own their KV extent and state. They share the
// native scheduler, framing, command control and memory admission with
// targets whose external draft and paged state need a full resource plan.
int serveResident(engine::RuntimeBootstrapConfig config, engine::FdTransport &transport) {
  using namespace engine;
  auto &resources = config.resources;
  auto &core = config.nativeLoop.engine;
  const auto context = core.maxContext;
  const auto lanes = resources.lanes;
  core.maxImagePatches = std::filesystem::is_directory(resources.modelRoot / "vision") ? resources.maximumImagePatches : 0;
  core.imagePatchPixels = ResidentModel::imagePatchPixels;
  metal::MetalBackend backend(resources.metallibPath.string(), resources.idleReleaseSeconds);
  const auto &device = backend.capabilities();
  const auto physical = device.physicalMemoryBytes;
  const auto limit = EngineMemoryPolicy::hardBudgetBytes(device.recommendedMaxWorkingSetBytes,
                                                         resources.maximumMemoryBytes, physical);
  MemoryGovernor governor(backend, limit, EngineMemoryPolicy::hostAvailableReserveBytes(physical),
                          EngineMemoryPolicy::hostSpareReserveBytes(physical), resources.hostMemory,
                          model::kPipelineReserveBytes + model::kRuntimeOverheadReserveBytes);
  governor.setPressure(resources.memoryPressure());
  auto admit = governor.allocationAdmission();
  std::unique_ptr<ResidentModel> target;
  const bool quantizeTrunk = resources.weights == model::gguf::Float16Weights::Q8_0;
  auto layout = ResidentModel::weightLayout(resources.modelRoot / "target");
  layout.q8Trunk |= quantizeTrunk;
  layout.int8Activations = resources.int8Activations.value_or(ops::Int8Activations::On) == ops::Int8Activations::On &&
                           device.gpuClass() >= GpuClass::Apple10;
  layout.kv = resources.sparseKv;
  const auto draftPath = resources.modelRoot / "draft";
  const std::optional<std::filesystem::path> draftDir =
      std::filesystem::is_directory(draftPath) ? std::optional{draftPath} : std::nullopt;
  const bool externalDraft = draftDir.has_value();
  ResidentModel::ExpertStreaming expertStreaming{};
  // First, as it reads what the pack's experts take from its headers.
  const uint64_t minExperts = ResidentModel::minimumExpertMemoryBytes(resources.modelRoot / "target", externalDraft);
  const uint64_t residentBytes =
      ResidentModel::requiredBytes(context, lanes, layout, 0, externalDraft, core.maxImagePatches);
  const uint64_t allExperts = ResidentModel::totalExpertMemoryBytes();
  const uint64_t charged = governor.snapshot().chargedBytes;
  const uint64_t budget = limit > charged ? limit - charged : 0;
  // Experts of the grid formats run from the store alone: with all of them in
  // memory it is as large as they are and reads none once it is full.
  const ResidentModel::ExpertStreaming everyExpert =
      ResidentModel::expertsNeedStore()
          ? ResidentModel::ExpertStreaming{.memoryBytes = allExperts, .floorBytes = allExperts}
          : ResidentModel::ExpertStreaming{};
  switch (resources.expertMemory.mode) {
    case StreamedSetting::Mode::Off:
      expertStreaming = everyExpert;
      break;
    case StreamedSetting::Mode::Size:
    case StreamedSetting::Mode::Loaded:
      if (resources.expertMemory.bytes < minExperts)
        throw UsageError("--expert-memory needs at least " + std::to_string((minExperts + (1ULL << 20) - 1) >> 20) +
                         " MiB for " + std::string(ResidentModel::family));
      if (resources.expertMemory.bytes < allExperts)
        expertStreaming = {.memoryBytes = resources.expertMemory.bytes,
                           .floorBytes = resources.expertMemory.bytes,
                           .fileCache = resources.expertFileCache};
      else expertStreaming = everyExpert;
      break;
    case StreamedSetting::Mode::Auto:
      if (residentBytes > budget) {
        const uint64_t nonExpert =
            ResidentModel::nonExpertBytes(context, lanes, layout, externalDraft, core.maxImagePatches, true);
        if (budget < nonExpert + minExperts)
          throw UsageError("resident target needs at least " + std::to_string((nonExpert + minExperts) >> 20) +
                           " MiB with streamed experts (budget " + std::to_string(budget >> 20) + " MiB)");
        expertStreaming = {.memoryBytes = std::min(budget - nonExpert, allExperts),
                           .floorBytes = 0,
                           .fileCache = resources.expertFileCache};
      } else {
        expertStreaming = everyExpert;
      }
      break;
  }
  // One pool reads the streamed experts and the SSD cache.
  const auto readers = std::make_shared<model::SsdReaders>(model::kSsdReaders);
  expertStreaming.readers = readers;
  if (resources.expertsPerToken) expertStreaming.perToken = resources.expertsPerToken;
  const ClaimId claim = governor.ledger().open({.cls = ClaimClass::Floor});
  {
    MemoryGovernor::Scope start(governor, claim);
    const uint64_t startupExpertBytes =
        expertStreaming.memoryBytes
            ? (expertStreaming.floorBytes
                   ? expertStreaming.floorBytes
                   : std::clamp(static_cast<uint64_t>(double(expertStreaming.memoryBytes) * kExpertFloorShare),
                                minExperts, expertStreaming.memoryBytes))
            : 0;
    const auto bytes =
        ResidentModel::requiredBytes(context, lanes, layout, startupExpertBytes, externalDraft, core.maxImagePatches);
    const auto result = admit(bytes, [&] {
      target = std::make_unique<ResidentModel>(backend, resources.modelRoot / "target", context, core.maxImagePatches,
                                               lanes, quantizeTrunk, expertStreaming, draftDir, admit,
                                               resources.outputKeepList, resources.mtpKeepList, resources.aneDelta,
                                               resources.rowBits, resources.headScreen, layout.int8Activations,
                                               layout.kv);
    });
    if (!result)
      throw UsageError("resident target needs " + std::to_string(bytes >> 20) + " MiB: " +
                       metal::allocationFailureName(result.failure));
  }
  governor.ledger().close(claim);
  for (model::ElasticPool *elastic : target->pools()) governor.ledger().addPool(*elastic);
  ResidentCache resident(resources, *target, readers);
  core.vocabularySize = ResidentModel::vocabulary;
  core.weights = WeightResidencyConfig{&target->weightMemory(), admit, resources.idleReleaseSeconds * 1000};
  connectToGovernor(core, governor);
  protocol::ProtocolLimits limits;
  limits.imagePatchPixels = core.imagePatchPixels;
  limits.imageRowSeparators = ResidentModel::imageRowSeparators;
  limits.maxPromptTokens = limits.maxLogicalOutputTokens = context;
  NativeRuntime loop(config.nativeLoop, resident.cache(), *target, transport.outputSink(), limits);
  MemoryControl control(governor, backend, loop);
  loop.serveStatus([&] {
    const bool healthy = backend.healthy();
    return runtimeStatusJson({.engine = loop.statusSnapshot(),
                              .resourceWait = loop.resourceWaitSnapshot(),
                              .weights = loop.weightsSnapshot(),
                              .metrics = loop.metricsSnapshot(),
                              .telemetry = target->telemetry(),
                              .metalMemory = backend.memoryStats(),
                              .metalHealthy = healthy,
                              .metalFailureReason = healthy ? std::string{} : backend.unhealthyReason(),
                              .pipelinesCreatedWhileServing = backend.pipelinesCreatedWhileServing(),
                              .memoryGovernor = governor.snapshot(),
                              .thermalState = queryThermalState(),
                              .loopMaxTickMilliseconds = transport.maxTickMilliseconds(),
                              .streamedExperts = target->expertStoreStats()});
  });
  target->preparePipelines();
  governor.growToTargets(loop.monotonicMilliseconds(), resources.memoryPressure());
  backend.beginServing();
  transport.setControlHandler([&] {
    const bool again = control.run(resources.memoryPressure());
    const auto weights = loop.weightsSnapshot();
    return (weights.released && !weights.restoring && resident.drainReleased()) || again;
  });
  loop.announceReady({.maxConcurrentRequests = lanes,.maxContextTokens = context, .vision = core.maxImagePatches != 0,
                      .vocabularySize = core.vocabularySize, .stopTokens = {2}, .maskRows = 1,
                      .repliesFile = resident.repliesFile()});
  resident.beginServing();
  const auto exit = transport.run(loop);
  if (!loop.engineHealthy()) writeStderrLine("error: " + loop.engineFailure());
  if (!backend.healthy()) _exit(static_cast<int>(exit));
  if (resident.cache().persistent() && loop.engineHealthy())
    closePersistentCache(transport, loop, [&] { return resident.closePersistentCache(); });
  backend.stop();
  return static_cast<int>(exit);
}

// The transport opens before the command line is read, so that every failure before Ready reaches the server.
int serveNative(int argc, char **argv) {
  if (const std::filesystem::path caches = splashCaches(); !caches.empty())
    reportLegacyWeightCache(caches / "weights");
  engine::FdTransport transport(STDIN_FILENO, STDOUT_FILENO);
  engine::StopSignals signals(transport);
  std::optional<MemoryPressureMonitor> pressureMonitor;
  IdleSleepAssertion idleSleep;

  std::unique_ptr<engine::ServingRuntime> runtime;
  try {
    const engine::NativeArguments arguments = engine::parseNativeArguments(argc, argv);
    pressureMonitor.emplace(transport.controlNotifier());
    engine::StartupRetryWindow recovery(supervision::kStartRetryWindow);
    bool reportedRecoveryWait = false;
    while (!runtime) {
      if (transport.shutdownRequested())
        return static_cast<int>(engine::NativeProcessExit::CleanEof);
      engine::RuntimeBootstrapConfig config = bootstrapConfig(arguments);
      config.resources.memoryPressure = [&] { return pressureMonitor->pressure(); };
      config.resources.cancelled = [&] { return transport.shutdownRequested(); };
      if (arguments.preventIdleSleep)
        config.nativeLoop.holdingRequests = [&](bool held) { idleSleep.hold(held); };
      if (arguments.residentTarget) return serveResident(std::move(config), transport);
      try {
        runtime = engine::ServingRuntime::start(std::move(config), transport.outputSink(),
                                                [&transport] { return transport.maxTickMilliseconds(); });
      } catch (const engine::RuntimeBootstrapError &error) {
        if (transport.shutdownRequested())
          return static_cast<int>(engine::NativeProcessExit::CleanEof);
        const auto now = AwakeClock::now();
        const auto recoveryDeadline = recovery.retryUntil(error.report(), now);
        if (!recoveryDeadline)
          throw;
        if (!reportedRecoveryWait) {
          logLine("Waiting for sufficient available memory to start; "
                  "the macOS reserve remains protected...");
          reportedRecoveryWait = true;
        }
        const auto resumeAt =
            std::min(now + engine::kStartupMemoryRecoveryPoll, *recoveryDeadline);
        while (AwakeClock::now() < resumeAt &&
               !transport.shutdownRequested()) {
          std::this_thread::sleep_for(std::chrono::milliseconds(200));
        }
      }
    }
  } catch (const std::exception &) {
    return refuseStart(transport, argv[0]);
  }
  // The server takes a StartFailed after Ready for a protocol failure, so from here a failure only reports.
  try {
    runtime->announceReady();
  } catch (const std::exception &) {
    // A stop requested meanwhile cuts the Ready write short (FdTransport::writeAll), which is no failure.
    if (transport.shutdownRequested())
      return static_cast<int>(engine::NativeProcessExit::CleanEof);
    throw;
  }

  transport.setControlHandler([&pressureMonitor, &runtime] {
    return runtime->controlPass(pressureMonitor->pressure());
  });
  const auto exit = transport.run(runtime->nativeLoop());
  switch (exit) {
  case engine::NativeProcessExit::CleanEof:
    break;
  case engine::NativeProcessExit::ProtocolFailure:
    writeStderrLine(
        "error: native transport stopped after a protocol failure");
    break;
  case engine::NativeProcessExit::EngineFailure:
    writeStderrLine(
        "error: native transport stopped after an engine failure (" +
        (transport.failure().empty() ? runtime->nativeLoop().engineFailure()
                                     : transport.failure()) +
        ")");
    // A command the backend gave up on may never complete, and teardown would wait for it.
    if (!runtime->resources().backend().healthy()) {
      writeStderrLine(
          "error: the Metal backend is unhealthy; exiting without teardown");
      _exit(static_cast<int>(exit));
    }
    break;
  case engine::NativeProcessExit::IoFailure:
    writeStderrLine(
        "error: native transport stopped after an I/O failure (" +
        transport.failure() + ")");
    break;
  }
  // Not only after CleanEof: a protocol or I/O failure leaves the engine healthy.
  if (runtime->resources().cache().persistent() && runtime->nativeLoop().engineHealthy())
    closePersistentCache(transport, runtime->nativeLoop(),
                         [&] { return runtime->resources().closePersistentCache(); });
  return static_cast<int>(exit);
}

// The device rule, which the launcher runs before any download.
int checkDevice(int argc) {
  if (argc != 2)
    throw engine::UsageError("device-check takes no arguments");
  const auto message = metal::probeDeviceCapabilities().validationMessage();
  if (!message)
    return 0;
  writeStderrLine("error: " + *message);
  return static_cast<int>(engine::NativeProcessExit::EngineFailure);
}

// The rules for an upstream model's configuration, which the installer runs before any weight download:
// prints the family as JSON, or refuses.
int checkModel(int argc, char **argv) {
  // The draft's config follows the target's config and headers directory, which a GGUF always has.
  const bool headers = argc > 2 && (std::string_view(argv[2]) == "gguf" ||
                                    (argc > 5 && std::filesystem::is_directory(argv[5])));
  const int draftIndex = headers ? 6 : 5;
  if (argc != draftIndex && argc != draftIndex + 1)
    throw engine::UsageError(
        "model-check takes the source formats, the target's config, the target's headers and the draft's config");
  const auto path = [&](int index) {
    return index < argc ? std::optional<std::filesystem::path>(argv[index]) : std::nullopt;
  };
  std::optional<model::gguf::WeightModes> weights;
  const std::string_view family = model::inspectSourceConfiguration(
      argv[2], argv[3], argv[4], draftIndex == 6 ? path(5) : std::nullopt, path(draftIndex), &weights);
  // The last three are absent without the checkpoint's headers; memory_budget_bytes is the automatic budget.
  json::Writer w;
  w.object([&] {
    w.field("family", family);
    w.array("vision_prefixes", [&] {
      for (const std::string_view prefix : model::visionTensorPrefixes()) w.value(prefix);
    });
    if (weights) {
      w.field("quantizable_weights", weights->differ);
      w.key("weight_bytes");
      w.object([&] {
        w.field("original", weights->originalBytes);
        w.field("auto", weights->autoBytes);
      });
      const DeviceCapabilities device = metal::probeDeviceCapabilities();
      w.field("memory_budget_bytes", engine::EngineMemoryPolicy::hardBudgetBytes(
                                         device.recommendedMaxWorkingSetBytes, 0, device.physicalMemoryBytes));
    }
  });
  std::printf("%s\n", w.str().c_str());
  return 0;
}

// Checks the tower in ROOT/vision, bound to its headers alone with `headers`, else prepared from the downloaded files.
int checkVision(int argc, char **argv) {
  const bool headers = argc == 7 && std::string_view(argv[6]) == "headers";
  if (argc != 6 && !headers)
    throw engine::UsageError("vision-check takes the source formats, the target's config, the tower's root and, "
                             "for its headers alone, headers");
  model::checkVisionSource(argv[2], argv[3], argv[4], argv[5],
                           headers ? model::SourceContents::Headers : model::SourceContents::Files);
  return 0;
}

// Prints model::familyFacts as JSON by family, for install/families.py.
int printFamilies(int argc) {
  if (argc != 2)
    throw engine::UsageError("families takes no arguments");
  json::Writer w;
  w.object([&] {
    for (const model::FamilyFacts &facts : model::familyFacts())
      w.object(json::Key(facts.family), [&] {
        w.field("experts", facts.experts)
            .field("recurrent_state", facts.recurrentState)
            .field("ple_table", facts.pleTable)
            .field("sparse_kv", facts.sparseKv)
            .field("dense_ffn", facts.denseFfn)
            .field("context_tokens", facts.contextTokens)
            .field("max_context_tokens", facts.maximumContextTokens)
            .field("activations", facts.activations)
            .array("kv_formats", [&] {
              for (const kv::FormatFacts &format : kv::kFormatFacts)
                if (facts.kvFormats & kv::formatBit(format.format)) w.value(format.name);
            });
      });
  });
  std::printf("%s\n", w.str().c_str());
  return 0;
}

// Prints a JSON line of the video's frame count and rate, then a frame for each of the ascending indices stdin holds:
// width and height (little-endian uint32), then its RGB rows. The server runs it sandboxed (server/video_worker.py).
int videoFrames(int argc, char **argv) {
  if (argc != 3)
    throw engine::UsageError("video-frames takes a video file");
  const std::filesystem::path path(argv[2]);
  try {
    const video::Track track = video::probe(path);
    json::Writer w;
    w.object([&] {
      w.field("frames", track.frames);
      w.key("fps").exact(track.fps);
    });
    std::printf("%s\n", w.str().c_str());
    if (std::fflush(stdout) != 0)
      throw std::system_error(errno, std::generic_category(), "cannot write the video's track");
    std::vector<uint64_t> indices;
    for (uint64_t index = 0; std::cin >> index;) indices.push_back(index);
    video::decode(path, indices, [](const video::Frame &frame) {
      const uint32_t sides[2] = {frame.width, frame.height};
      if (std::fwrite(sides, sizeof sides, 1, stdout) != 1 ||
          std::fwrite(frame.rgb.data(), 1, frame.rgb.size(), stdout) != frame.rgb.size() || std::fflush(stdout) != 0)
        throw std::system_error(errno, std::generic_category(), "cannot write a video frame");
    });
    return 0;
  } catch (const video::VideoError &error) {
    writeStderrLine(std::string("error: ") + error.what());
    return EX_DATAERR;
  }
}

} // namespace
} // namespace splash

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      const std::string_view command = argc > 1 ? argv[1] : "";
      if (command == "device-check")
        return splash::checkDevice(argc);
      if (command == "model-check")
        return splash::checkModel(argc, argv);
      if (command == "vision-check")
        return splash::checkVision(argc, argv);
      if (command == "families")
        return splash::printFamilies(argc);
      if (command == "serve-native")
        return splash::serveNative(argc, argv);
      if (command == "video-frames")
        return splash::videoFrames(argc, argv);
      throw splash::engine::UsageError(command.empty() ? std::string("expected a command")
                                                       : "unknown command " + std::string(command));
    } catch (const std::exception &) {
      return splash::reportFailure(argc > 0 ? argv[0] : "splash");
    }
  }
}
