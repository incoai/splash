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
#include "model/ModelDescriptor.hpp"

#include <IOKit/pwr_mgt/IOPMLib.h>
#include <dispatch/dispatch.h>
#include <mach-o/dyld.h>
#include <mach/mach_error.h>
#include <sysexits.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <limits.h>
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

// One observer spans bootstrap and serving. The dispatch queue only records
// pressure and wakes control; all allocation/reclaim decisions stay on the
// native thread. RAII also covers failed or interrupted startup.
class MemoryPressureMonitor final {
public:
  explicit MemoryPressureMonitor(std::function<void()> notify)
      : pending_(std::make_shared<std::atomic<engine::MemoryPressure>>(
            engine::MemoryPressure::Normal)),
        queue_(dispatch_queue_create("com.splash.memory-pressure",
                                     DISPATCH_QUEUE_SERIAL)) {
    source_ = dispatch_source_create(
        DISPATCH_SOURCE_TYPE_MEMORYPRESSURE, 0,
        DISPATCH_MEMORYPRESSURE_NORMAL | DISPATCH_MEMORYPRESSURE_WARN |
            DISPATCH_MEMORYPRESSURE_CRITICAL, queue_);
    if (!source_)
      throw std::runtime_error("unable to create memory-pressure monitor");
    const auto pending = pending_;
    const auto source = source_;
    dispatch_source_set_event_handler(source_, ^{
      const unsigned long event = dispatch_source_get_data(source);
      engine::MemoryPressure pressure = engine::MemoryPressure::Normal;
      if (event & DISPATCH_MEMORYPRESSURE_CRITICAL)
        pressure = engine::MemoryPressure::Critical;
      else if (event & DISPATCH_MEMORYPRESSURE_WARN)
        pressure = engine::MemoryPressure::Warning;
      pending->store(pressure, std::memory_order_release);
      notify();
    });
    dispatch_activate(source_);
    timer_ = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, queue_);
    if (!timer_) {
      dispatch_source_cancel(source_);
      dispatch_sync(queue_, ^{});
      throw std::runtime_error("unable to create memory-pressure timer");
    }
    // Notifications are coarse. The same safe-point control handler also
    // samples live host headroom twice a second, without dispatch-thread IO.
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
    // Notifications select individual processes and may arrive late. Sample
    // the current system level at the same safe points as host availability.
    return engine::querySystemMemoryPressure().value_or(
        pending_->load(std::memory_order_acquire));
  }

private:
  std::shared_ptr<std::atomic<engine::MemoryPressure>> pending_;
  dispatch_queue_t queue_;
  dispatch_source_t source_;
  dispatch_source_t timer_;
};

// Keeps the Mac from sleeping automatically while held, as `caffeinate -i`
// does: the display may still sleep, and the lid, the Sleep command or a low
// battery still sleep the Mac; requests continue when it wakes. Without the
// assertion the engine serves on and says so once.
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
      " [--idle-release SECONDS|off] [--idle-sleep prevent|allow] [--ane on|off]"
      " [--activations auto|bf16] [--weights original|auto] [--relaunch-context TOKENS]"
      " [--ple-memory BYTES|auto|off] [--ple-file-cache on|off|auto]"
      " [--expert-memory BYTES|auto|off] [--expert-file-cache on|off] [--sparse-kv-memory BYTES|auto]"
      " [--kv-spill always] [--verify-rows auto|all] [--mtp-depth DEPTH] [--mtp-precision 4bit|bf16]"
      " [--mtp-keep-list FILE] [--output-keep-list FILE] [--organs FILE[,FILE...]] [--organs-observe FILE[,FILE...]] [--log-reuse-divergence on|off]"
      " [--experts-per-token N] [--expert-weight-scale raw|mass]"
      " [--ane-dense-ffn ROWS] [--ane-dense-ffn-precision w8a8|fp16] [--cpu-prefill auto|off|on|SHARE]"
      " [--ane-attention off|on|auto]"
      " [--max-concurrent-requests REQUESTS]");
  writeStderrLine("       " + command + " model-check mlx-affine none|safetensors CONFIG [SHARDS] [DRAFT_CONFIG]");
  writeStderrLine("       " + command + " model-check gguf none|gguf CONFIG GGUF_HEADERS [DRAFT_CONFIG]");
  writeStderrLine("       " + command + " vision-check mlx-affine|gguf safetensors|gguf CONFIG ROOT [headers]");
  writeStderrLine("       " + command + " device-check");
  writeStderrLine("       " + command + " families");
  writeStderrLine("       " + command + " video-frames VIDEO_FILE");
}

// Reports the exception in flight on stderr, as every command ends on one,
// and returns its exit status from sysexits(3): EX_USAGE, after the usage,
// for a command line; EX_DATAERR for a model root it cannot serve; EX_IOERR
// for an I/O failure; else EX_SOFTWARE.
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
  uint32_t size = PATH_MAX;
  std::vector<char> buffer(size);
  if (_NSGetExecutablePath(buffer.data(), &size) != 0) {
    buffer.resize(size);
    if (_NSGetExecutablePath(buffer.data(), &size) != 0) {
      throw std::runtime_error("could not resolve executable path");
    }
  }
  std::error_code error;
  std::filesystem::path path = std::filesystem::canonical(buffer.data(), error);
  if (error) {
    throw std::runtime_error("could not canonicalize executable path: " +
                             error.message());
  }
  return path;
}

// Splash's caches in the home directory; empty without one.
std::filesystem::path splashCaches() {
  const char *home = std::getenv("HOME");
  return home && *home ? std::filesystem::path(home) / "Library/Caches/Splash"
                       : std::filesystem::path();
}

// serve-native's --experts-per-token N (0: the model's) and
// --expert-weight-scale raw|mass, taken out of argv before the engine reads
// its options (takeServedExperts), then applied to the model it inspected
// (serveExperts).
// ponytail: read beside parseNativeArguments, whose runtime/engine line
// budget is the owner's to raise; into NativeArguments once raised.
struct ServedExperts final {
  uint32_t perToken = 0;
  bool mass = false;
};
ServedExperts takeServedExperts(int &argc, char **argv) {
  ServedExperts served;
  int kept = 0;
  for (int index = 0; index < argc; ++index) {
    const std::string_view option = argv[index];
    if (option != "--experts-per-token" && option != "--expert-weight-scale") {
      argv[kept++] = argv[index];
      continue;
    }
    const std::string_view value = index + 1 < argc ? argv[++index] : "";
    if (option == "--expert-weight-scale") {
      if (value != "raw" && value != "mass") throw engine::UsageError("--expert-weight-scale requires raw or mass");
      served.mass = value == "mass";
    } else if (const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), served.perToken);
               error != std::errc() || end != value.data() + value.size() || !served.perToken ||
               served.perToken > model::kMaximumServedExpertsPerToken) {
      throw engine::UsageError("--experts-per-token requires an integer in [1, " +
                               std::to_string(model::kMaximumServedExpertsPerToken) + "]");
    }
  }
  argc = kept;
  return served;
}
// serve-native's --ane-dense-ffn ROWS, taken out of argv as
// takeServedExperts takes its options: a GELU dense FFN beside the experts
// (Gemma 4's) whole on the Neural Engine in prefill chunks of ROWS or more,
// 128 to the prefill budget (engine::AneFfnSetting::wholeRows); 0: off; and
// --ane-dense-ffn-precision w8a8|fp16 (engine::AneFfnSetting::wholeFp16).
struct AneDenseFfn final {
  uint32_t rows = 0;
  bool fp16 = false;
};
AneDenseFfn takeAneDenseFfn(int &argc, char **argv) {
  AneDenseFfn taken;
  int kept = 0;
  for (int index = 0; index < argc; ++index) {
    const std::string_view option = argv[index];
    if (option != "--ane-dense-ffn" && option != "--ane-dense-ffn-precision") {
      argv[kept++] = argv[index];
      continue;
    }
    const std::string_view value = index + 1 < argc ? argv[++index] : "";
    if (option == "--ane-dense-ffn-precision") {
      if (value != "w8a8" && value != "fp16") throw engine::UsageError("--ane-dense-ffn-precision requires w8a8 or fp16");
      taken.fp16 = value == "fp16";
    } else if (const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), taken.rows);
               error != std::errc() || end != value.data() + value.size() ||
               taken.rows < ops::AneFfn::kLeastWholeRows || taken.rows > ops::AneFfn::kMaximumRows) {
      throw engine::UsageError("--ane-dense-ffn requires rows in [" + std::to_string(ops::AneFfn::kLeastWholeRows) +
                               ", " + std::to_string(ops::AneFfn::kMaximumRows) + "]");
    }
  }
  if (taken.fp16 && !taken.rows) throw engine::UsageError("--ane-dense-ffn-precision fp16 requires --ane-dense-ffn");
  argc = kept;
  return taken;
}

// serve-native's --ane-attention off|on|auto, taken out of argv as
// takeServedExperts takes its options: the Neural Engine's share of a long
// prompt's attention (ops::AneAttention); off by default.
ops::AneAttention::Mode takeAneAttention(int &argc, char **argv) {
  using Mode = ops::AneAttention::Mode;
  Mode mode = Mode::Off;
  int kept = 0;
  for (int index = 0; index < argc; ++index) {
    if (std::string_view(argv[index]) != "--ane-attention") {
      argv[kept++] = argv[index];
      continue;
    }
    const std::string_view value = index + 1 < argc ? argv[++index] : "";
    if (value != "off" && value != "on" && value != "auto")
      throw engine::UsageError("--ane-attention requires off, on or auto");
    mode = value == "on" ? Mode::On : value == "auto" ? Mode::Auto : Mode::Off;
  }
  argc = kept;
  return mode;
}

// serve-native's --cpu-prefill auto|off|on|SHARE, taken out of argv as
// takeServedExperts takes its options: the share of a prompt chunk's attention
// input projections the CPU computes (ops::CpuPrefill), 0 none; auto by default.
double takeCpuPrefill(int &argc, char **argv) {
  double share = ops::CpuPrefill::kAuto;
  int kept = 0;
  for (int index = 0; index < argc; ++index) {
    if (std::string_view(argv[index]) != "--cpu-prefill") {
      argv[kept++] = argv[index];
      continue;
    }
    const std::string value = index + 1 < argc ? argv[++index] : "";
    char *end = nullptr;
    share = value == "auto" ? ops::CpuPrefill::kAuto : value == "off" ? 0.0
            : value == "on" ? ops::CpuPrefill::kShare : std::strtod(value.c_str(), &end);
    if (end && (value.empty() || *end || !(share > 0.0 && share <= ops::CpuPrefill::kMostShare)))
      throw engine::UsageError("--cpu-prefill requires auto, off, on or a share above 0 and up to 0.5");
  }
  argc = kept;
  return share;
}

// `model` served with `served`'s routing, whose start logs a MoE target's
// experts a token and their weights' scale (model::routedExpertsLine).
model::ModelDescriptor serveExperts(const model::ModelDescriptor &model, ServedExperts served) {
  try {
    model::ModelDescriptor result = model::servedExperts(model, served.perToken, served.mass);
    if (const std::string line = model::routedExpertsLine(result); !line.empty()) logLine(line);
    return result;
  } catch (const std::invalid_argument &error) {
    throw engine::UsageError(error.what());
  }
}

engine::RuntimeBootstrapConfig
bootstrapConfig(const engine::NativeArguments &arguments) {
  engine::RuntimeBootstrapConfig config;
  config.resources.metallibPath =
      executablePath().parent_path() / "splash.metallib";
  config.resources.modelRoot = arguments.modelRoot;
  config.resources.model = arguments.model;
  config.resources.buildId = SPLASH_BUILD_ID;
  config.resources.maximumMemoryBytes = arguments.maxMemoryBytes;
  config.resources.cacheDisk = arguments.maxCacheDisk;
  config.resources.cacheDiskWritesPerDay = arguments.maxCacheDiskWritesBytes;
  config.resources.cacheHistorySpacingTokens = arguments.cacheHistorySpacingTokens;
  config.resources.persistentCache = arguments.persistentCache;
  config.resources.cacheRoot = arguments.cacheRoot;
  if (const std::filesystem::path caches = splashCaches();
      config.resources.cacheRoot.empty() && !caches.empty())
    config.resources.cacheRoot = caches / "prefix-cache";
  config.resources.kvFormat = arguments.kvFormat;
  config.resources.stateFormat = arguments.stateFormat;
  config.resources.exactCachedStates = arguments.exactCachedStates;
  config.resources.maximumImagePatches = arguments.maxImagePatches;
  config.resources.maximumVideoBytes = arguments.maxVideoBytes;
  config.resources.idleReleaseSeconds = arguments.idleReleaseSeconds;
  config.resources.aneFfn.enabled = arguments.neuralEngine;
  config.resources.aneFfn.recalibrate = arguments.recalibrateAne;
  config.resources.relaunchContext = arguments.relaunchContext;
  config.resources.pleMemory = arguments.pleMemory;
  config.resources.pleFileCache = arguments.pleFileCache;
  config.resources.expertMemory = arguments.expertMemory;
  config.resources.expertFileCache = arguments.expertFileCache;
  config.resources.sparseKvMemory = arguments.sparseKvMemory;
  config.resources.kvSpillAlways = arguments.kvSpillAlways;
  config.resources.verifyRows = arguments.verifyRows;
  config.resources.lanes = arguments.lanes;
  config.resources.int8Activations = arguments.int8Activations;
  config.resources.weights = arguments.weights;
  config.resources.mtpDepth = arguments.mtpDepth;
  config.resources.mtpBfloat16 = arguments.mtpBfloat16;
  config.resources.mtpKeepList = arguments.mtpKeepList;
  config.resources.outputKeepList = arguments.outputKeepList;
  config.resources.organs = arguments.organs;
  config.resources.observedOrgans = arguments.observedOrgans;
  config.nativeLoop.engine.maxContext = arguments.maxContext;
  config.nativeLoop.engine.scheduling.decodeShare = arguments.decodeShare;
  config.nativeLoop.engine.scheduling.decodeGapMilliseconds = arguments.decodeGapMilliseconds;
  config.nativeLoop.gpuSharePercent = arguments.gpuSharePercent;
  config.nativeLoop.engine.logReuseDivergence = arguments.logReuseDivergence;
  return config;
}

// The time the newest restore points of a persistent cache get to reach the
// disk once the transport has ended, before the cache closes; the server
// waits supervision::kStop for the engine to exit.
constexpr auto kFlushBudget = supervision::kFlush;

// A clean close of a persistent cache, however the transport ended: the
// newest restore points reach the disk, then the cache closes. An engine
// that fails meanwhile writes nothing more, and its cache counts as ending
// uncleanly.
void closePersistentCache(engine::FdTransport &transport,
                          engine::ServingRuntime &runtime) {
  engine::NativeRuntime &loop = runtime.nativeLoop();
  const bool flushed = transport.runFlush(loop, kFlushBudget);
  if (!loop.engineHealthy()) {
    writeStderrLine("error: the engine failed while it saved its newest restore points (" +
                    loop.engineFailure() + ")");
    return;
  }
  if (!flushed)
    logLine("Persistent cache: stopping before every newest restore point reached the disk.");
  if (!runtime.resources().closePersistentCache())
    writeStderrLine("error: the persistent cache did not reach the disk; the next start takes it "
                    "back on probation.");
}

// Ends a start that failed before Ready, as the exception in flight says: the
// report and exit status of any failure (reportFailure), then the failure's
// class in place of the ReadyEvent: Configuration for the command line, Model
// for the model root it names, the bootstrap's (engine::startFailedEvent),
// else Internal. The frame follows the report, so the server's line about it
// follows the report too.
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

// serve-native. Its transport is the server's pipes, open before the command
// line is read, so that every start that fails before Ready tells the server
// why (refuseStart), and a start whose server has gone stops: the input's end
// before run() requests a shutdown (FdTransport).
int serveNative(int argc, char **argv) {
  if (const std::filesystem::path caches = splashCaches(); !caches.empty())
    reportLegacyWeightCache(caches / "weights");
  engine::FdTransport transport(STDIN_FILENO, STDOUT_FILENO);
  engine::StopSignals signals(transport);
  std::optional<MemoryPressureMonitor> pressureMonitor;
  IdleSleepAssertion idleSleep;

  std::unique_ptr<engine::ServingRuntime> runtime;
  try {
    const ServedExperts experts = takeServedExperts(argc, argv);
    const AneDenseFfn aneDense = takeAneDenseFfn(argc, argv);
    const double cpuPrefill = takeCpuPrefill(argc, argv);
    const ops::AneAttention::Mode aneAttention = takeAneAttention(argc, argv);
    engine::NativeArguments arguments = engine::parseNativeArguments(argc, argv);
    arguments.model = serveExperts(arguments.model, experts);
    pressureMonitor.emplace(transport.controlNotifier());
    engine::StartupRetryWindow recovery(supervision::kStartRetryWindow);
    bool reportedRecoveryWait = false;
    while (!runtime) {
      if (transport.shutdownRequested())
        return static_cast<int>(engine::NativeProcessExit::CleanEof);
      engine::RuntimeBootstrapConfig config = bootstrapConfig(arguments);
      config.resources.aneFfn.wholeRows = aneDense.rows;
      config.resources.aneFfn.wholeFp16 = aneDense.fp16;
      config.resources.cpuPrefillShare = cpuPrefill;
      config.resources.aneAttention = aneAttention;
      config.resources.memoryPressure = [&] { return pressureMonitor->pressure(); };
      config.resources.cancelled = [&] { return transport.shutdownRequested(); };
      if (arguments.preventIdleSleep)
        config.nativeLoop.holdingRequests = [&](bool held) { idleSleep.hold(held); };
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
  // Ready follows the start, out of refuseStart's reach: the server takes a
  // StartFailed after Ready for a protocol failure, so a failure from Ready
  // on ends the process with its report alone.
  try {
    runtime->announceReady();
  } catch (const std::exception &) {
    // A stop requested meanwhile ends the process as a stop: it cuts the
    // Ready write short (FdTransport::writeAll), which is no failure.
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
    // A command the backend gave up on may never complete; teardown would
    // wait for it. The OS and the driver reclaim everything, as after
    // SIGKILL.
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
  // Not only after CleanEof: a protocol or I/O failure leaves the engine
  // healthy, and its newest restore points still reach the disk.
  if (runtime->resources().cache().persistent() && runtime->nativeLoop().engineHealthy())
    closePersistentCache(transport, *runtime);
  return static_cast<int>(exit);
}

// The engine's device rule, which the launcher runs before any download:
// serve-native applies it only once the model is prepared.
int checkDevice(int argc) {
  if (argc != 2)
    throw engine::UsageError("device-check takes no arguments");
  const auto message = metal::probeDeviceCapabilities().validationMessage();
  if (!message)
    return 0;
  writeStderrLine("error: " + *message);
  return static_cast<int>(engine::NativeProcessExit::EngineFailure);
}

// The engine's rules for an upstream model's configuration, which the
// installer applies before any weight download: the family it describes, as
// JSON, or the refusal (model::inspectSourceConfiguration).
int checkModel(int argc, char **argv) {
  // The draft's config, when given, follows the target's: its config, and
  // the directory of its headers after it, which a GGUF always has.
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
  // vision_prefixes: the prefixes a safetensors checkpoint gives a vision
  // tower's tensors, which no target's tensor has, and by which the
  // installer tells the tower's shards from the target's
  // (model::visionTensorPrefixes); quantizable_weights: whether
  // --weights auto loads any weight of the target in another format;
  // weight_bytes: the bytes its weights load into under either;
  // memory_budget_bytes: the most this Mac's GPU holds of a start without
  // --max-memory, weights and all (the engine's automatic budget); these
  // three absent where its headers were not given.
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

// The tower of an upstream model's configuration checked from ROOT's
// vision/, which the installer links the tower's files into: bound to their
// headers alone, which it copies before any download, with `headers`
// after ROOT; else prepared once from the downloaded files. Nothing but its
// status, or the refusal (model::checkVisionSource).
int checkVision(int argc, char **argv) {
  const bool headers = argc == 7 && std::string_view(argv[6]) == "headers";
  if (argc != 6 && !headers)
    throw engine::UsageError("vision-check takes the source formats, the target's config, the tower's root and, "
                             "for its headers alone, headers");
  model::checkVisionSource(argv[2], argv[3], argv[4], argv[5],
                           headers ? model::SourceContents::Headers : model::SourceContents::Files);
  return 0;
}

// What each family's layout gives the options a start takes
// (model::familyFacts), as JSON by family, which the installer reports to the
// app (install/families.py).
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
            .field("mtp_drafter", facts.mtpDrafter)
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

// The frame indices of `line`, separated by spaces, as video-frames reads
// them: ascending, a frame repeated as wanted, each below the video's
// `frames`.
std::vector<uint64_t> frameIndices(std::string_view line, uint64_t frames) {
  std::vector<uint64_t> indices;
  for (const char *at = line.data(), *end = at + line.size(); at < end;) {
    if (*at == ' ') {
      ++at;
      continue;
    }
    uint64_t index = 0;
    const auto [stop, error] = std::from_chars(at, end, index);
    if (error != std::errc() || index >= frames || (!indices.empty() && index < indices.back()))
      throw engine::UsageError("video-frames reads ascending frame indices below the video's frame count");
    indices.push_back(index);
    at = stop;
  }
  return indices;
}

// The frames of a video file a client sent, which the server runs sandboxed
// (server/video_worker.py), as it samples them: first one JSON line of the
// video's frame count and rate (video::probe), then, for the frame indices
// the line on stdin names (frameIndices), each frame (video::decode) as its
// upright width and height (two little-endian uint32) and its RGB rows; the
// server times a frame by its index, as the reference does. Everything goes
// through stdout's stream, flushed after the line and after each frame,
// which the server reads as it comes. A file it cannot take as a video ends
// it with EX_DATAERR and the reason on stderr.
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
    std::string line;
    std::getline(std::cin, line);
    const std::vector<uint64_t> indices = frameIndices(line, track.frames);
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
