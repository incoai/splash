#include "AwakeClock.hpp"
#include "LegacyWeightCache.hpp"
#include "StderrLine.hpp"
#include "Supervision.hpp"
#include "engine/FdTransport.hpp"
#include "engine/Bootstrap.hpp"
#include "engine/Json.hpp"
#include "engine/NativeArguments.hpp"
#include "model/ModelDescriptor.hpp"
#include "VulkanChecks.hpp"

#if defined(__APPLE__)
#include <IOKit/pwr_mgt/IOPMLib.h>
#include <dispatch/dispatch.h>
#include <mach-o/dyld.h>
#include <mach/mach_error.h>
#endif
#include <sysexits.h>
#include <unistd.h>

#include <algorithm>
#include <numeric>
#include <atomic>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <cstdlib>
#include <filesystem>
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
            engine::MemoryPressure::Normal)) {
#if defined(__APPLE__)
    queue_ = dispatch_queue_create("com.splash.memory-pressure",
                                   DISPATCH_QUEUE_SERIAL);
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
#else
    // No memory-pressure notifications exist on Linux; one thread samples
    // the system level on the same half-second cadence and wakes control on
    // a change.
    worker_ = std::thread([pending = pending_, notify,
                           stopping = stopping_] {
      auto last = engine::querySystemMemoryPressure().value_or(
          engine::MemoryPressure::Normal);
      pending->store(last, std::memory_order_release);
      while (!stopping->load(std::memory_order_acquire)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        if (stopping->load(std::memory_order_acquire)) return;
        const auto level = engine::querySystemMemoryPressure();
        if (!level || *level == last) {
          notify();
          continue;
        }
        last = *level;
        pending->store(last, std::memory_order_release);
        notify();
      }
    });
#endif
  }
  ~MemoryPressureMonitor() {
#if defined(__APPLE__)
    dispatch_source_cancel(timer_);
    dispatch_source_cancel(source_);
    dispatch_sync(queue_, ^{});
#else
    stopping_->store(true, std::memory_order_release);
    worker_.join();
#endif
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
#if defined(__APPLE__)
  dispatch_queue_t queue_;
  dispatch_source_t source_;
  dispatch_source_t timer_;
#else
  std::shared_ptr<std::atomic<bool>> stopping_{std::make_shared<std::atomic<bool>>(false)};
  std::thread worker_;
#endif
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

  void hold([[maybe_unused]] bool held) noexcept {
#if defined(__APPLE__)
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
#endif
  }

private:
#if defined(__APPLE__)
  IOPMAssertionID assertion_ = kIOPMNullAssertionID;
#endif
  bool reported_ = false;
};

void printUsage(std::string_view executable) {
  const std::string command(executable);
  writeStderrLine(
      "usage: " + command +
      " serve-native MODEL_DIRECTORY"
      " MAX_CONTEXT|auto MAX_MEMORY_BYTES|auto [MAX_CACHE_DISK_BYTES]"
      " [--kv-format int8|bf16] [--state-format fp32|bf16] [--cached-states int8|exact] [--decode-share SHARE]"
      " [--max-image-patches PATCHES] [--persistent-cache on|off] [--cache-dir DIRECTORY]"
      " [--max-cache-disk-writes BYTES] [--cache-history-spacing TOKENS]"
      " [--idle-release SECONDS|off] [--idle-sleep prevent|allow] [--ane on|off]"
      " [--activations auto|bf16] [--weights original|auto] [--relaunch-context TOKENS]"
      " [--ple-memory BYTES|auto|off]"
      " [--expert-memory BYTES|auto|off] [--sparse-kv-memory BYTES|auto]"
      " [--kv-spill always] [--verify-rows auto|all]"
      " [--max-concurrent-requests REQUESTS]");
  writeStderrLine("       " + command + " model-check mlx-affine none|safetensors CONFIG [SHARDS] [DRAFT_CONFIG]");
  writeStderrLine("       " + command + " model-check gguf none|gguf CONFIG GGUF_HEADERS [DRAFT_CONFIG]");
  writeStderrLine("       " + command + " vision-check mlx-affine|gguf safetensors|gguf CONFIG ROOT");
  writeStderrLine("       " + command + " device-check");
  writeStderrLine("       " + command + " families");
#if !defined(__APPLE__)
  writeStderrLine("       " + command + " vulkan-check SPIRV_MODULE");
  writeStderrLine("       " + command + " vulkan-matmul SPIRV_MODULE [ROWS K OUTPUTS] [tiled]");
  writeStderrLine("       " + command + " vulkan-gguf SPIRV_MODULE [ROWS K OUTPUTS]");
  writeStderrLine("       " + command +
                  " vulkan-moe SPIRV_MODULE [ROWS TOP_K HIDDEN INTER EXPERTS]");
  writeStderrLine("       " + command + " vulkan-rms SPIRV_MODULE [ROWS WIDTH]");
  writeStderrLine("       " + command + " vulkan-silu SPIRV_MODULE [COUNT]");
  writeStderrLine("       " + command + " vulkan-rope SPIRV_MODULE [TARGET DRAFT]");
  writeStderrLine("       " + command + " vulkan-attention SPIRV_MODULE [ROWS HEADS DIM]");
  writeStderrLine("       " + command + " vulkan-block LINKED_SPV");
  writeStderrLine("       " + command + " vulkan-gdn LINKED_SPV [LANES]");
  writeStderrLine("       " + command + " vulkan-sparse LINKED_SPV [COMMITTED ROWS SPLITS]");
  writeStderrLine("       " + command + " vulkan-sparse-q8 PRODUCTION_SPV [COMMITTED ROWS SPLITS]");
  writeStderrLine("       " + command + " vulkan-submits PRODUCTION_SPV [COUNT]");
  writeStderrLine("       " + command + " vulkan-tree PRODUCTION_SPV");
  writeStderrLine("       " + command + " vulkan-moe-m8 PRODUCTION_SPV [COUNT [ROWS]]");
  writeStderrLine("       " + command +
                  " vulkan-indexer LINKED_SPV [FIRST ROWS TOP_BLOCKS]");
#endif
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
#if defined(__APPLE__)
  uint32_t size = PATH_MAX;
  std::vector<char> buffer(size);
  if (_NSGetExecutablePath(buffer.data(), &size) != 0) {
    buffer.resize(size);
    if (_NSGetExecutablePath(buffer.data(), &size) != 0) {
      throw std::runtime_error("could not resolve executable path");
    }
  }
#else
  std::vector<char> buffer(PATH_MAX);
  const ssize_t size = readlink("/proc/self/exe", buffer.data(), buffer.size() - 1);
  if (size < 0) throw std::runtime_error("could not resolve executable path");
  buffer[size] = 0;
#endif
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
  config.resources.idleReleaseSeconds = arguments.idleReleaseSeconds;
  config.resources.aneFfn.enabled = arguments.neuralEngine;
  config.resources.aneFfn.recalibrate = arguments.recalibrateAne;
  config.resources.relaunchContext = arguments.relaunchContext;
  config.resources.pleMemory = arguments.pleMemory;
  config.resources.expertMemory = arguments.expertMemory;
  config.resources.sparseKvMemory = arguments.sparseKvMemory;
  config.resources.kvSpillAlways = arguments.kvSpillAlways;
  config.resources.verifyRows = arguments.verifyRows;
  config.resources.lanes = arguments.lanes;
  config.resources.int8Activations = arguments.int8Activations;
  config.resources.weights = arguments.weights;
  config.nativeLoop.engine.maxContext = arguments.maxContext;
  config.nativeLoop.engine.decodeShare = arguments.decodeShare;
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
  std::optional<bool> quantizable;
  const std::string_view family = model::inspectSourceConfiguration(
      argv[2], argv[3], argv[4], draftIndex == 6 ? path(5) : std::nullopt, path(draftIndex), &quantizable);
  // quantizable_weights: whether --weights auto loads any weight of the
  // target in another format; absent where its headers were not given or do
  // not plan.
  json::Writer w;
  w.object([&] {
    w.field("family", family);
    if (quantizable) w.field("quantizable_weights", *quantizable);
  });
  std::printf("%s\n", w.str().c_str());
  return 0;
}

// The tower of an upstream model's configuration prepared once from ROOT's
// vision/, which the installer links its downloaded files into: nothing but
// its status, or the refusal (model::checkVisionSource).
int checkVision(int argc, char **argv) {
  if (argc != 6)
    throw engine::UsageError("vision-check takes the source formats, the target's config and the tower's root");
  model::checkVisionSource(argv[2], argv[3], argv[4], argv[5]);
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
            .field("activations", facts.activations);
      });
  });
  std::printf("%s\n", w.str().c_str());
  return 0;
}

} // namespace
} // namespace splash

int main(int argc, char **argv) {
#if defined(__APPLE__)
  @autoreleasepool {
#endif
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
#if !defined(__APPLE__)
      if (command == "vulkan-check")
        return splash::checkVulkan(argc, argv);
      if (command == "vulkan-matmul")
        return splash::checkVulkanMatmul(argc, argv);
      if (command == "vulkan-gguf")
        return splash::checkVulkanGguf(argc, argv);
      if (command == "vulkan-moe")
        return splash::checkVulkanMoe(argc, argv);
      if (command == "vulkan-rms")
        return splash::checkVulkanRms(argc, argv);
      if (command == "vulkan-silu")
        return splash::checkVulkanSilu(argc, argv);
      if (command == "vulkan-rope")
        return splash::checkVulkanRope(argc, argv);
      if (command == "vulkan-attention")
        return splash::checkVulkanAttention(argc, argv);
      if (command == "vulkan-block")
        return splash::checkVulkanBlock(argc, argv);
      if (command == "vulkan-gdn")
        return splash::checkVulkanGdn(argc, argv);
      if (command == "vulkan-sparse")
        return splash::checkVulkanSparse(argc, argv);
      if (command == "vulkan-sparse-q8")
        return splash::checkVulkanSparseQ8(argc, argv);
      if (command == "vulkan-submits")
        return splash::checkVulkanSubmits(argc, argv);
      if (command == "vulkan-tree")
        return splash::checkVulkanTree(argc, argv);
      if (command == "vulkan-moe-m8")
        return splash::checkVulkanMoeM8(argc, argv);
      if (command == "vulkan-indexer")
        return splash::checkVulkanIndexer(argc, argv);
#endif
      if (command == "serve-native")
        return splash::serveNative(argc, argv);
      throw splash::engine::UsageError(command.empty() ? std::string("expected a command")
                                                       : "unknown command " + std::string(command));
    } catch (const std::exception &) {
      return splash::reportFailure(argc > 0 ? argv[0] : "splash");
    }
#if defined(__APPLE__)
  }
#endif
}
