#include "AwakeClock.hpp"
#include "LegacyWeightCache.hpp"
#include "StderrLine.hpp"
#include "Supervision.hpp"
#include "engine/FdTransport.hpp"
#include "engine/Bootstrap.hpp"
#include "engine/Json.hpp"
#include "engine/NativeArguments.hpp"
#include "model/ModelDescriptor.hpp"
#include "metal/abi/KvExtent.h"
#include "metal/abi/Sampling.h"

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

#if !defined(__APPLE__)
// The Vulkan backend's smoke dispatch (metal/VulkanBackend.hpp): SPV is a
// SPIR-V module whose "main" entry point (kernels/smoke.comp) writes
// base + i*scale + ADD at index i; this verifies a dispatch, a storage
// buffer binding, a bytes binding and a specialization constant.
int checkVulkan(int argc, char **argv) {
  if (argc != 3)
    throw engine::UsageError("vulkan-check takes the SPIR-V module the smoke kernel is compiled to");
  metal::MetalBackend backend(argv[2], metal::kResidencyKeepAliveSeconds, 30.0);
  constexpr uint32_t lanes = 64, base = 7, scale = 3, add = 11;
  metal::MetalBuffer out =
      backend.allocateBuffer(lanes * sizeof(uint32_t), metal::BufferStorage::Shared, "vulkan-check");

  std::memset(out.contents(), 0xAB, lanes * sizeof(uint32_t));
  const uint32_t params[] = {base, scale};
  metal::ComputeDispatch dispatch;
  dispatch.pipelineName = "main";
  dispatch.buffers.push_back({.index = 0, .buffer = out});
  dispatch.bytes.push_back({.index = 1, .data = params, .sizeBytes = sizeof(params)});
  dispatch.constants = {add};
  dispatch.threadgroups = {1, 1, 1};
  dispatch.threadsPerThreadgroup = {lanes, 1, 1};
  const metal::CommandTiming timing = backend.submit(dispatch);
  const auto *values = static_cast<const uint32_t *>(out.contents());
  for (uint32_t i = 0; i < lanes; ++i)
    if (values[i] != base + i * scale + add)
      throw metal::MetalBackendError("vulkan-check read back " + std::to_string(values[i]) + " at index " +
                              std::to_string(i) + ", expected " +
                              std::to_string(base + i * scale + add));
  std::printf("vulkan-check: dispatch verified (%u values, %.3f ms on %s)\n", lanes,
              timing.wallSeconds * 1000.0, backend.capabilities().deviceName.c_str());
  return 0;
}
// Packs a bf16 pair (dense_linear.comp's operand layout): element 2i the
// word's low half, element 2i+1 its high half.
uint32_t bf16Pair(float lo, float hi) {
  const auto half = [](float f) {
    const uint32_t bits = [](float v) { uint32_t b; std::memcpy(&b, &v, 4); return b; }(f);
    return (bits + 0x8000u) >> 16;
  };
  return half(lo) | (half(hi) << 16);
}

// The dense bf16 projection's Linux check: a real matmul dispatch
// (kernels/dense_linear.comp) of output[r][n] = sum_k in[r][k] w[n][k] +
// bias[n] against the host's fp32 reference.
int checkVulkanMatmul(int argc, char **argv) {
  if (argc < 3 || argc > 7)
    throw engine::UsageError(
        "vulkan-matmul takes the SPIR-V module and optional ROWS K OUTPUTS [tiled]");
  const bool tiled = argc > 6 && std::string_view(argv[6]) == "tiled";
  const uint32_t rows = argc > 3 ? std::stoul(argv[3]) : 64;
  const uint32_t inputSize = argc > 4 ? std::stoul(argv[4]) : 512;
  const uint32_t outputSize = argc > 5 ? std::stoul(argv[5]) : 256;
  if (!rows || !outputSize || !inputSize || (inputSize & 1) || (outputSize & 1))
    throw engine::UsageError("vulkan-matmul takes nonzero sizes and even K, outputs");
  // Deterministic contents in bf16's exact range, so host and device sums
  // agree bit-tightly: input[r][k] = ((r*3 + k*5) % 97 - 48) / 64.
  const auto value = [](uint32_t a, uint32_t b, uint32_t salt) {
    return float(int(a * 3 + b * 5 + salt) % 97 - 48) / 64.0f;
  };
  const auto pack = [&](uint32_t count, uint32_t salt) {
    std::vector<uint32_t> words(count / 2 + count % 2);
    for (uint32_t i = 0; i + 1 < count; i += 2)
      words[i / 2] = bf16Pair(value(i, i / 7, salt), value(i + 1, (i + 1) / 7, salt));
    return words;
  };
  const std::vector<uint32_t> input = pack(rows * inputSize, 0);
  const std::vector<uint32_t> weights = pack(outputSize * inputSize, 11);
  const std::vector<uint32_t> bias = pack(outputSize, 23);
  const auto halfOf = [](uint32_t word, uint32_t element) {
    const uint32_t bits = (word >> ((element & 1) * 16) & 0xffffu) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
  };
  std::vector<float> reference(rows * outputSize);
  for (uint32_t r = 0; r < rows; ++r)
    for (uint32_t n = 0; n < outputSize; ++n) {
      float sum = 0;
      for (uint32_t k = 0; k < inputSize; ++k)
        sum += halfOf(input[(r * inputSize + k) / 2], k) *
               halfOf(weights[(n * inputSize + k) / 2], k);
      reference[r * outputSize + n] = sum + halfOf(bias[n / 2], n);
    }
  metal::MetalBackend backend(argv[2], metal::kResidencyKeepAliveSeconds, 30.0);
  const auto buffer = [&](const std::vector<uint32_t> &data) {
    metal::MetalBuffer b =
        backend.allocateBuffer(data.size() * sizeof(uint32_t), metal::BufferStorage::Shared,
                               "vulkan-matmul");
    std::memcpy(b.contents(), data.data(), data.size() * sizeof(uint32_t));
    return b;
  };
  metal::MetalBuffer in = buffer(input), w = buffer(weights), biasB = buffer(bias);
  const uint32_t items = rows * outputSize;
  // The kernels write packed bf16 pairs: one word per two outputs.
  metal::MetalBuffer out = backend.allocateBuffer(
      (items / 2) * sizeof(uint32_t), metal::BufferStorage::Shared, "vulkan-matmul");
  const uint32_t params[] = {rows, outputSize, inputSize, 0};
  metal::ComputeDispatch dispatch;
  dispatch.pipelineName = "main";
  dispatch.buffers = {{.index = 0, .buffer = in},
                      {.index = 1, .buffer = w},
                      {.index = 2, .buffer = biasB},
                      {.index = 3, .buffer = out}};
  dispatch.bytes = {{.index = 4, .data = params, .sizeBytes = sizeof(params)}};
  // The flat kernel's 256-wide 1-D grid over every packed output word, or
  // the tiled kernel's 16x16 workgroups (dense_linear_tiled.comp).
  const uint32_t words = items / 2;
  dispatch.threadgroups = tiled ? metal::DispatchSize{(rows + 15) / 16,
                                                    (outputSize + 15) / 16, 1}
                                : metal::DispatchSize{(words + 255) / 256, 1, 1};
  dispatch.threadsPerThreadgroup = tiled ? metal::DispatchSize{16, 16, 1}
                                         : metal::DispatchSize{256, 1, 1};
  const metal::CommandTiming timing = backend.submit(dispatch);
  const auto *values = static_cast<const uint32_t *>(out.contents());
  double worst = 0, scale = 0;
  for (uint32_t i = 0; i < items; ++i) {
    scale = std::max(scale, double(std::fabs(reference[i])));
    worst = std::max(worst, double(std::fabs(halfOf(values[i / 2], i) - reference[i])));
  }
  if (worst > 0.02 * scale + 0.01)
    throw metal::MetalBackendError("vulkan-matmul worst error " + std::to_string(worst));
  std::printf("vulkan-matmul: %ux%ux%u verified (%.2f GFLOP/s, %.3f ms on %s)\n", rows, inputSize,
              outputSize, 2.0 * rows * outputSize * inputSize / timing.wallSeconds / 1e9,
              timing.wallSeconds * 1000.0, backend.capabilities().deviceName.c_str());
  return 0;
}

// The af4g64 GGUF linear's Linux check (kernels/gguf_linear.comp, the
// column tile of linear_gguf_column.metal): Splash's tiled planes
// (metal/abi/QuantFormat.h) against the host's fp32 dequant reference in
// the kernel's pair order.
int checkVulkanGguf(int argc, char **argv) {
  if (argc < 3 || argc > 6)
    throw engine::UsageError("vulkan-gguf takes the SPIR-V module and optional ROWS K OUTPUTS");
  const uint32_t rows = argc > 3 ? std::stoul(argv[3]) : 2;
  const uint32_t inputSize = argc > 4 ? std::stoul(argv[4]) : 2048;
  const uint32_t outputSize = argc > 5 ? std::stoul(argv[5]) : 512;
  constexpr uint32_t T = 64; // QUANT_TILE_ROWS
  if (!rows || !outputSize || !inputSize || inputSize % 64 || outputSize % T)
    throw engine::UsageError("vulkan-gguf takes K a multiple of 64 and outputs of 64");
  const uint32_t groups = inputSize / 32, units = groups / 2;
  // Deterministic codes and bf16 meta: scale, bias in bf16's exact range.
  const auto metaOf = [](uint32_t n, uint32_t unit) {
    const float scale = float(int(n * 3 + unit * 7) % 33 - 16) / 128.0f + 0.5f;
    const float bias = float(int(n * 11 + unit * 5) % 41 - 20) / 64.0f;
    const auto half = [](float f) {
      uint32_t b;
      std::memcpy(&b, &f, 4);
      return (b + 0x8000u) >> 16;
    };
    return half(scale) | (half(bias) << 16);
  };
  const auto codeOf = [](uint32_t n, uint32_t g, uint32_t slot) {
    return (n * 13 + g * 29 + slot * 7) & 0xfu;
  };
  // plane0 [N/T][G][T][4 words]: word c's pair p holds element e0 at bits
  // 4p, e1 = e0 + 1 at bits 16 + 4p (the Q4_K nibble order).
  std::vector<uint32_t> plane0(size_t(outputSize / T) * groups * T * 4, 0);
  std::vector<uint32_t> meta(size_t(outputSize / T) * units * T, 0);
  for (uint32_t n = 0; n < outputSize; ++n) {
    const uint32_t tile = n / T, row = n % T;
    for (uint32_t u = 0; u < units; ++u)
      meta[(size_t(tile) * units + u) * T + row] = metaOf(n, u);
    for (uint32_t g = 0; g < groups; ++g) {
      for (uint32_t c = 0; c < 4; ++c) {
        uint32_t word = 0;
        for (uint32_t p = 0; p < 4; ++p) {
          word |= codeOf(n, g, 8 * c + 2 * p) << (4 * p);
          word |= codeOf(n, g, 8 * c + 2 * p + 1) << (16 + 4 * p);
        }
        plane0[(size_t(tile) * groups + g) * T * 4 + row * 4 + c] = word;
      }
    }
  }
  const auto value = [](uint32_t i) { return float(int(i * 7) % 97 - 48) / 64.0f; };
  std::vector<uint32_t> input(size_t(rows) * inputSize / 2);
  for (uint32_t i = 0; i + 1 < rows * inputSize; i += 2)
    input[i / 2] = bf16Pair(value(i), value(i + 1));
  const auto halfOf = [](uint32_t word, uint32_t element) {
    const uint32_t bits = (word >> ((element & 1) * 16) & 0xffffu) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
  };
  const auto bf16f = [](uint32_t bits) {
    float f;
    const uint32_t b = bits << 16;
    std::memcpy(&f, &b, 4);
    return f;
  };
  // The kernel's accumulation order: per group, chunks c then pairs p.
  std::vector<float> reference(size_t(rows) * outputSize);
  for (uint32_t r = 0; r < rows; ++r)
    for (uint32_t n = 0; n < outputSize; ++n) {
      const uint32_t tile = n / T, row = n % T;
      float sum = 0;
      for (uint32_t g = 0; g < groups; ++g) {
        const uint32_t mu = meta[(size_t(tile) * units + g / 2) * T + row];
        const float s = bf16f(mu & 0xffffu), z = bf16f(mu >> 16);
        for (uint32_t c = 0; c < 4; ++c) {
          const uint32_t w = plane0[(size_t(tile) * groups + g) * T * 4 + row * 4 + c];
          for (uint32_t p = 0; p < 4; ++p) {
            const uint32_t e0 = 16 * (p >> 1) + 4 * c + 2 * (p & 1);
            const uint32_t xw = input[(size_t(r) * inputSize + g * 32 + e0) / 2];
            sum += (float((w >> (4 * p)) & 0xfu) * s + z) * halfOf(xw, 0);
            sum += (float((w >> (16 + 4 * p)) & 0xfu) * s + z) * halfOf(xw, 1);
          }
        }
      }
      reference[size_t(r) * outputSize + n] = sum;
    }
  metal::MetalBackend backend(argv[2], metal::kResidencyKeepAliveSeconds, 30.0);
  const auto buffer = [&](const std::vector<uint32_t> &data, const char *label) {
    metal::MetalBuffer b =
        backend.allocateBuffer(data.size() * sizeof(uint32_t), metal::BufferStorage::Shared, label);
    std::memcpy(b.contents(), data.data(), data.size() * sizeof(uint32_t));
    return b;
  };
  metal::MetalBuffer in = buffer(input, "vulkan-gguf"), p0 = buffer(plane0, "vulkan-gguf"),
                       mt = buffer(meta, "vulkan-gguf");
  metal::MetalBuffer out = backend.allocateBuffer(
      size_t(rows) * outputSize / 2 * sizeof(uint32_t), metal::BufferStorage::Shared, "vulkan-gguf");
  const uint32_t params[] = {rows, outputSize, inputSize, 26 /* GGUF_FMT_AF4G64 */};
  metal::ComputeDispatch dispatch;
  dispatch.pipelineName = "main";
  dispatch.buffers = {{.index = 0, .buffer = in},
                      {.index = 1, .buffer = p0},
                      {.index = 2, .buffer = mt},
                      {.index = 3, .buffer = out}};
  dispatch.bytes = {{.index = 4, .data = params, .sizeBytes = sizeof(params)}};
  const uint32_t words = rows * outputSize / 2;
  dispatch.threadgroups = metal::DispatchSize{(words + 255) / 256, 1, 1};
  dispatch.threadsPerThreadgroup = metal::DispatchSize{256, 1, 1};
  const metal::CommandTiming timing = backend.submit(dispatch);
  const auto *values = static_cast<const uint32_t *>(out.contents());
  double worst = 0, scale = 0;
  for (uint32_t i = 0; i < rows * outputSize; ++i) {
    scale = std::max(scale, double(std::fabs(reference[i])));
    worst = std::max(worst, double(std::fabs(halfOf(values[i / 2], i) - reference[i])));
  }
  if (worst > 0.01 * scale + 0.005)
    throw metal::MetalBackendError("vulkan-gguf worst error " + std::to_string(worst));
  std::printf("vulkan-gguf: %ux%ux%u af4g64 verified (%.2f GFLOP/s, %.3f ms on %s)\n", rows,
              inputSize, outputSize, 2.0 * rows * outputSize * inputSize / timing.wallSeconds / 1e9,
              timing.wallSeconds * 1000.0, backend.capabilities().deviceName.c_str());
  return 0;
}

// The af4g64 MoE expert path's Linux check (kernels/moe_gguf.comp +
// moe_reduce.comp in the linked moe.spv, moe_gguf.metal's expert passes):
// rows of bf16 input through routed gate/up (silu-gated) and down expert
// projections against the host's fp32 dequant reference.
int checkVulkanMoe(int argc, char **argv) {
  if (argc < 3 || argc > 8)
    throw engine::UsageError(
        "vulkan-moe takes the linked SPIR-V module and optional ROWS TOP_K HIDDEN INTER EXPERTS");
  const uint32_t rows = argc > 3 ? std::stoul(argv[3]) : 2;
  const uint32_t topK = argc > 4 ? std::stoul(argv[4]) : 3;
  const uint32_t hidden = argc > 5 ? std::stoul(argv[5]) : 128;
  const uint32_t inter = argc > 6 ? std::stoul(argv[6]) : 128;
  const uint32_t experts = argc > 7 ? std::stoul(argv[7]) : 8;
  constexpr uint32_t T = 64; // QUANT_TILE_ROWS
  if (!rows || !topK || topK > experts || hidden % T || inter % T)
    throw engine::UsageError("vulkan-moe takes hidden, inter multiples of 64 and top_k <= experts");
  if (inter > 4096) throw engine::UsageError("vulkan-moe inter fits the kernel's stage of 4096");
  const auto halfBits = [](float f) {
    uint32_t b;
    std::memcpy(&b, &f, 4);
    return (b + 0x8000u) >> 16;
  };
  const auto bf16f = [](uint32_t bits) {
    float f;
    const uint32_t b = bits << 16;
    std::memcpy(&f, &b, 4);
    return f;
  };
  const auto halfOf = [](uint32_t word, uint32_t element) {
    const uint32_t bits = (word >> ((element & 1) * 16) & 0xffffu) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
  };
  // One expert's af4g64 planes of a [columns, k] tensor: plane0
  // [cols/T][k/32][T][16B], meta [cols/T][k/64][T][4B] — stacked over
  // experts, so expert e's bases are e * the plane's word counts.
  struct Af4Planes {
    std::vector<uint32_t> p0, meta;
    uint32_t columns, k;
  };
  const auto buildPlanes = [&](uint32_t columns, uint32_t k, uint32_t salt) {
    Af4Planes planes;
    planes.columns = columns;
    planes.k = k;
    const uint32_t groups = k / 32, units = groups / 2;
    planes.p0.assign(size_t(experts) * (columns / T) * groups * T * 4, 0);
    planes.meta.assign(size_t(experts) * (columns / T) * units * T, 0);
    for (uint32_t e = 0; e < experts; ++e)
      for (uint32_t n = 0; n < columns; ++n) {
        const uint32_t tile = n / T, row = n % T;
        for (uint32_t u = 0; u < units; ++u) {
          const float s = float(int(e * 17 + n * 3 + u * 7 + salt) % 33 - 16) / 128.0f + 0.5f;
          const float z = float(int(e * 5 + n * 11 + u * 13 + salt) % 41 - 20) / 64.0f;
          planes.meta[(size_t(e) * (columns / T) + tile) * units * T + u * T + row] =
              halfBits(s) | (halfBits(z) << 16);
        }
        for (uint32_t g = 0; g < groups; ++g)
          for (uint32_t c = 0; c < 4; ++c) {
            uint32_t word = 0;
            for (uint32_t p = 0; p < 4; ++p) {
              word |= ((e * 31 + n * 13 + g * 29 + (8 * c + 2 * p) * 7 + salt) & 0xfu) << (4 * p);
              word |= ((e * 31 + n * 13 + g * 29 + (8 * c + 2 * p + 1) * 7 + salt) & 0xfu)
                      << (16 + 4 * p);
            }
            planes.p0[(size_t(e) * (columns / T) + tile) * groups * T * 4 + g * T * 4 + row * 4 +
                      c] = word;
          }
      }
    return planes;
  };
  // A column dot of an expert's af4g64 tensor over fp32 x values, in the
  // kernel's pair order (g, c, p).
  const auto columnDot = [&](const Af4Planes &planes, uint32_t e, uint32_t n,
                             const float *x) {
    const uint32_t groups = planes.k / 32, units = groups / 2;
    const uint32_t tile = n / T, row = n % T;
    const size_t p0Base =
        (size_t(e) * (planes.columns / T) + tile) * groups * T * 4 + row * 4;
    const size_t mtBase = (size_t(e) * (planes.columns / T) + tile) * units * T + row;
    float sum = 0;
    for (uint32_t g = 0; g < groups; ++g) {
      const uint32_t mu = planes.meta[mtBase + (g / 2) * T];
      const float s = bf16f(mu & 0xffffu), z = bf16f(mu >> 16);
      for (uint32_t c = 0; c < 4; ++c) {
        const uint32_t w = planes.p0[p0Base + g * T * 4 + c];
        for (uint32_t p = 0; p < 4; ++p) {
          const uint32_t e0 = 16 * (p >> 1) + 4 * c + 2 * (p & 1);
          sum += (float((w >> (4 * p)) & 0xfu) * s + z) * x[g * 32 + e0];
          sum += (float((w >> (16 + 4 * p)) & 0xfu) * s + z) * x[g * 32 + e0 + 1];
        }
      }
    }
    return sum;
  };
  const Af4Planes gatePlanes = buildPlanes(inter, hidden, 0),
                  upPlanes = buildPlanes(inter, hidden, 3),
                  downPlanes = buildPlanes(hidden, inter, 7);
  const auto value = [](uint32_t i) { return float(int(i * 7) % 97 - 48) / 64.0f; };
  std::vector<uint32_t> input(size_t(rows) * hidden / 2);
  for (uint32_t i = 0; i + 1 < rows * hidden; i += 2)
    input[i / 2] = bf16Pair(value(i), value(i + 1));
  // Deterministic routes: row r's slot s expert (r*2 + s*3) % experts, and
  // its scale; a real router would softmax, the dispatch does not care.
  std::vector<uint32_t> routes(rows * topK);
  std::vector<float> scales(rows * topK);
  for (uint32_t r = 0; r < rows; ++r)
    for (uint32_t s = 0; s < topK; ++s) {
      routes[r * topK + s] = (r * 2 + s * 3) % experts;
      scales[r * topK + s] = 0.5f + float(int(r + s) % 4) / 8.0f;
    }
  const auto silu = [](float x) { return x / (1.0f + exp2f(-x * 1.4426950408889634f)); };
  // The host reference: partials then the slot-order reduce, as the device.
  std::vector<float> x(rows * hidden), reference(rows * hidden, 0);
  for (uint32_t r = 0; r < rows; ++r)
    for (uint32_t k = 0; k < hidden; ++k)
      x[size_t(r) * hidden + k] = halfOf(input[(size_t(r) * hidden + k) / 2], k);
  for (uint32_t r = 0; r < rows; ++r)
    for (uint32_t s = 0; s < topK; ++s) {
      const uint32_t e = routes[r * topK + s];
      std::vector<float> stage(inter);
      for (uint32_t i = 0; i < inter; ++i)
        stage[i] = silu(columnDot(gatePlanes, e, i, x.data() + size_t(r) * hidden)) *
                   columnDot(upPlanes, e, i, x.data() + size_t(r) * hidden);
      for (uint32_t d = 0; d < hidden; ++d)
        reference[size_t(r) * hidden + d] +=
            scales[r * topK + s] * columnDot(downPlanes, e, d, stage.data());
    }
  metal::MetalBackend backend(argv[2], metal::kResidencyKeepAliveSeconds, 30.0);
  const auto buffer = [&](const void *data, size_t bytes, const char *label) {
    metal::MetalBuffer b = backend.allocateBuffer(bytes, metal::BufferStorage::Shared, label);
    std::memcpy(b.contents(), data, bytes);
    return b;
  };
  metal::MetalBuffer in = buffer(input.data(), input.size() * 4, "vulkan-moe"),
                       rt = buffer(routes.data(), routes.size() * 4, "vulkan-moe"),
                       sc = buffer(scales.data(), scales.size() * 4, "vulkan-moe"),
                       gp = buffer(gatePlanes.p0.data(), gatePlanes.p0.size() * 4, "vulkan-moe"),
                       gm = buffer(gatePlanes.meta.data(), gatePlanes.meta.size() * 4, "vulkan-moe"),
                       ub = buffer(upPlanes.p0.data(), upPlanes.p0.size() * 4, "vulkan-moe"),
                       um = buffer(upPlanes.meta.data(), upPlanes.meta.size() * 4, "vulkan-moe"),
                       dp = buffer(downPlanes.p0.data(), downPlanes.p0.size() * 4, "vulkan-moe"),
                       dm = buffer(downPlanes.meta.data(), downPlanes.meta.size() * 4, "vulkan-moe");
  metal::MetalBuffer partials = backend.allocateBuffer(
      size_t(rows) * topK * hidden * 4, metal::BufferStorage::Shared, "vulkan-moe");
  metal::MetalBuffer out = backend.allocateBuffer(
      size_t(rows) * hidden / 2 * 4, metal::BufferStorage::Shared, "vulkan-moe");
  const uint32_t params[] = {rows, topK, hidden, inter};
  metal::ComputeDispatch pass;
  pass.pipelineName = "moe_gguf";
  pass.buffers = {{.index = 0, .buffer = in},    {.index = 1, .buffer = rt},
                  {.index = 2, .buffer = sc},    {.index = 3, .buffer = gp},
                  {.index = 4, .buffer = gm},    {.index = 5, .buffer = ub},
                  {.index = 6, .buffer = um},    {.index = 7, .buffer = dp},
                  {.index = 8, .buffer = dm},    {.index = 9, .buffer = partials}};
  pass.bytes = {{.index = 10, .data = params, .sizeBytes = sizeof(params)}};
  pass.threadgroups = metal::DispatchSize{rows, topK, 1};
  pass.threadsPerThreadgroup = metal::DispatchSize{256, 1, 1};
  const uint32_t reduceParams[] = {rows, topK, hidden, 0};
  metal::ComputeDispatch reduce;
  reduce.pipelineName = "moe_reduce";
  reduce.buffers = {{.index = 0, .buffer = partials}, {.index = 1, .buffer = out}};
  reduce.bytes = {{.index = 2, .data = reduceParams, .sizeBytes = sizeof(reduceParams)}};
  const uint32_t words = rows * hidden / 2;
  reduce.threadgroups = metal::DispatchSize{(words + 255) / 256, 1, 1};
  reduce.threadsPerThreadgroup = metal::DispatchSize{256, 1, 1};
  const metal::ComputeDispatch dispatches[] = {pass, reduce};
  metal::CommandTicket ticket =
      backend.submitCommandAsync(metal::Command{std::span<const metal::ComputeDispatch>(dispatches),
                                                std::span<const metal::EventStep>()});
  const metal::CommandTiming timing = ticket.wait();
  const auto *values = static_cast<const uint32_t *>(out.contents());
  double worst = 0, scaleMax = 0;
  for (uint32_t i = 0; i < rows * hidden; ++i) {
    scaleMax = std::max(scaleMax, double(std::fabs(reference[i])));
    worst = std::max(worst, double(std::fabs(halfOf(values[i / 2], i) - reference[i])));
  }
  if (worst > 0.02 * scaleMax + 0.01)
    throw metal::MetalBackendError("vulkan-moe worst error " + std::to_string(worst));
  const double flops = rows * topK * (2.0 * hidden * inter * 2 + 2.0 * inter * hidden);
  std::printf("vulkan-moe: %u rows x %u of %u experts %ux%u af4g64 verified (%.2f GFLOP/s, "
              "%.3f ms on %s)\n",
              rows, topK, experts, hidden, inter, flops / timing.wallSeconds / 1e9,
              timing.wallSeconds * 1000.0, backend.capabilities().deviceName.c_str());
  return 0;
}

// The GDN decode batch's Linux check (kernels/gdn_decode.comp, decode/
// gdn.metal's verify_gdn_fused, the {16,48,128,10240,16640} shape): two
// lanes, one a chain block and one a tree block, each with pending rows.
// The host reference reproduces the kernel's operation order and bf16
// rounding points; the step's tape, next conv and recurrent states and
// hidden rows are all compared.
int checkVulkanGdn(int argc, char **argv) {
  if (argc < 3 || argc > 4)
    throw engine::UsageError("vulkan-gdn takes the SPIR-V module and optional LANES");
  const uint32_t lanes = argc > 3 ? std::stoul(argv[3]) : 2;
  if (!lanes || lanes > 2) throw engine::UsageError("vulkan-gdn takes 1 or 2 lanes");
  constexpr uint32_t KeyHeads = 16, ValueHeads = 48, HeadDim = 128, ConvDim = 10240,
                     PackedW = 16640, Rows = 16, Taps = 4, Carried = 3, ValueHeadsPerKey = 3;
  constexpr uint32_t KeyW = KeyHeads * HeadDim, ValueW = ValueHeads * HeadDim, KvW = KeyW + ValueW;
  constexpr uint32_t BOff = ConvDim + ValueW, AOff = BOff + ValueHeads;
  constexpr uint32_t tapeKvOff = Rows * ConvDim * 2, tapeDecayOff = tapeKvOff + Rows * KvW * 2,
                     tapeBetaOff = tapeDecayOff + Rows * ValueHeads * 4;
  constexpr uint32_t tapeLayerBytes = (tapeBetaOff + Rows * ValueHeads * 2 + 15) / 16 * 16;
  constexpr uint32_t convLayerBytes = Carried * ConvDim * 2;
  constexpr uint64_t recurrentLayerBytes = uint64_t(ValueHeads) * HeadDim * HeadDim * 4;
  constexpr uint64_t convolutionStateBytes = convLayerBytes;
  constexpr uint64_t cellBytes = convolutionStateBytes + recurrentLayerBytes;
  // Lane 0 a chain of 8 with pending rows 0,1; lane 1 a tree of 6 with
  // pending rows 0,2 (the anchor's row always first, ops::GDN's rule).
  const uint32_t laneFirst[2] = {0, 8}, laneRows[2] = {8, 6},
                 lanePending[2] = {0b011u, 0b101u};
  const uint32_t treeAnc0[8] = {1, 3, 7, 15, 31, 63, 127, 255};
  const uint32_t treeAnc1[6] = {1, 3, 7, 9, 25, 35}; // row3 hangs off row0: a tree
  const uint32_t rowsTotal = lanes == 2 ? 14 : 8;
  const auto bits = [](float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
  };
  const auto bf16r = [&](float f) {
    uint32_t u = bits(f) << 16;
    float r;
    std::memcpy(&r, &u, 4);
    return r;
  };
  const auto u16f = [](uint16_t h) {
    uint32_t u = uint32_t(h) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
  };
  const auto value = [](uint32_t i) { return float(int(i * 7 + 3) % 97 - 48) / 64.0f; };
  // Packed rows: conv inputs, z gates, b and a columns.
  std::vector<uint16_t> packed(size_t(rowsTotal) * PackedW);
  for (size_t i = 0; i < packed.size(); ++i) {
    const uint32_t column = uint32_t(i % PackedW);
    const float v = column >= BOff ? float(int(i * 13) % 41 - 20) / 16.0f : value(uint32_t(i));
    packed[i] = uint16_t(bits(v));
  }
  std::vector<uint16_t> convW(ConvDim * Taps);
  for (size_t i = 0; i < convW.size(); ++i)
    convW[i] = uint16_t(bits(float(int(i * 5) % 33 - 16) / 64.0f));
  std::vector<float> aScale(ValueHeads), normW(HeadDim);
  std::vector<uint16_t> dtBias(ValueHeads);
  for (uint32_t h = 0; h < ValueHeads; ++h) {
    aScale[h] = -0.4f - 0.05f * (h % 7); // decays under one
    dtBias[h] = uint16_t(bits(float(int(h * 11) % 25 - 12) / 16.0f));
  }
  for (uint32_t d = 0; d < HeadDim; ++d) normW[d] = 0.8f + 0.01f * (d % 41);
  // Per-lane state cells: conv carried rows then the fp32 recurrent state.
  std::vector<uint16_t> currentU16;
  currentU16.resize(size_t(lanes) * cellBytes / 2, 0x5555);
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    uint16_t *cell = currentU16.data() + size_t(lane) * cellBytes / 2;
    for (uint32_t i = 0; i < Carried * ConvDim; ++i)
      cell[i] = uint16_t(bits(value(i + 7000 * lane)));
    float *rec = reinterpret_cast<float *>(cell + convolutionStateBytes / 2);
    for (size_t i = 0; i < size_t(ValueHeads) * HeadDim * HeadDim; ++i)
      rec[i] = float(int(i * 17 + lane) % 251 - 125) / 512.0f;
  }
  // Tape: pending slots hold the previous step's rows; step slots sentinel.
  std::vector<uint16_t> tape(size_t(4) * tapeLayerBytes / 2, 0xdead);
  const auto tapeAt = [&](uint32_t slot, uint32_t byteOff, uint32_t elem) -> uint16_t & {
    return tape[(size_t(slot) * tapeLayerBytes + byteOff) / 2 + elem];
  };
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    const uint32_t slot = lane * 2;
    for (uint32_t r = 0; r < Rows; ++r) {
      for (uint32_t c = 0; c < ConvDim; ++c)
        tapeAt(slot, 0, r * ConvDim + c) = uint16_t(bits(value(r * ConvDim + c + 9000 * lane)));
      for (uint32_t c = 0; c < KvW; ++c)
        tapeAt(slot, tapeKvOff, r * KvW + c) = uint16_t(bits(value(r * KvW + c + 13000 * lane)));
      for (uint32_t h = 0; h < ValueHeads; ++h) {
        float *decay = reinterpret_cast<float *>(&tapeAt(slot, tapeDecayOff, (r * ValueHeads + h) * 2));
        *decay = 0.7f + 0.01f * ((r + h) % 23);
        tapeAt(slot, tapeBetaOff, r * ValueHeads + h) = uint16_t(bits(0.2f + 0.02f * ((r + h) % 31)));
      }
    }
  }
  std::vector<uint32_t> tree(rowsTotal * 2, 0), laneRowsBuf(4, 0);
  for (uint32_t r = 0; r < 8; ++r) tree[r * 2] = treeAnc0[r];
  if (lanes == 2)
    for (uint32_t r = 0; r < 6; ++r) tree[(8 + r) * 2] = treeAnc1[r];
  laneRowsBuf[0] = laneFirst[0];
  laneRowsBuf[1] = laneRows[0];
  laneRowsBuf[2] = laneFirst[1];
  laneRowsBuf[3] = laneRows[1];

  // ---------------- host reference ----------------
  std::vector<uint16_t> refTape = tape;
  std::vector<uint16_t> refNext(currentU16.size(), 0x7777);
  std::vector<uint16_t> refHidden(size_t(rowsTotal) * ValueW, 0xdead);
  const auto pathRow = [](uint32_t path, uint32_t depth) {
    for (uint32_t i = 0; i < depth; ++i) path &= path - 1;
    return uint32_t(std::countr_zero(path));
  };
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    const uint32_t first = laneFirst[lane], nrows = laneRows[lane],
                   ppath = lanePending[lane], pending = uint32_t(std::popcount(ppath));
    const uint32_t pendSlot = lane * 2, stepSlot = lane * 2 + 1;
    const uint16_t *cellIn = currentU16.data() + size_t(lane) * cellBytes / 2;
    uint16_t *cellOut = refNext.data() + size_t(lane) * cellBytes / 2;
    const auto pendU16 = [&](uint32_t byteOff, uint32_t elem) -> uint16_t {
      return refTape[(size_t(pendSlot) * tapeLayerBytes + byteOff) / 2 + elem];
    };
    const auto stepU16 = [&](uint32_t byteOff, uint32_t elem) -> uint16_t & {
      return refTape[(size_t(stepSlot) * tapeLayerBytes + byteOff) / 2 + elem];
    };
    const auto histAt = [&](uint32_t row, uint32_t channel) {
      const uint32_t source = pending + row;
      if (source < Carried) return u16f(cellIn[source * ConvDim + channel]);
      const uint32_t index = source - Carried;
      const uint32_t r = ppath ? pathRow(ppath, index) : index;
      return u16f(pendU16(0, r * ConvDim + channel));
    };
    const auto convSilu = [&](const uint32_t tapPos[Taps], const bool tapHist[Taps], uint32_t ch) {
      float v = 0;
      for (uint32_t t = 0; t < Taps; ++t) {
        const float x = tapHist[t] ? histAt(tapPos[t], ch)
                                   : u16f(packed[size_t(tapPos[t]) * PackedW + ch]);
        v += x * u16f(convW[ch * Taps + t]);
      }
      v = bf16r(v);
      return bf16r(v / (1.0f + std::exp2(-1.44269504089f * v)));
    };
    // The conv carry rows of the next cell.
    for (uint32_t r = 0; r < Carried; ++r)
      for (uint32_t c = 0; c < ConvDim; ++c)
        cellOut[r * ConvDim + c] = uint16_t(bits(histAt(r, c)));
    // Per-token per-head quantities: normed q/k, v, beta and decay.
    std::vector<float> qNorm(size_t(nrows) * KeyHeads * HeadDim),
        kNorm(size_t(nrows) * KeyHeads * HeadDim), vAll(size_t(nrows) * ValueHeads * HeadDim),
        betaAll(size_t(nrows) * ValueHeads), decayAll(size_t(nrows) * ValueHeads);
    for (uint32_t token = 0; token < nrows; ++token) {
      const uint32_t path = tree[(first + token) * 2] & ((2u << token) - 1u);
      uint32_t pathRows[Taps], up = path;
      for (uint32_t t = Taps; t-- > 0;) {
        pathRows[t] = up ? uint32_t(31 - std::countl_zero(up)) : 0;
        up &= ~(1u << pathRows[t]);
      }
      const uint32_t depth = uint32_t(std::popcount(path)) - 1;
      uint32_t tapPos[Taps];
      bool tapHist[Taps];
      for (uint32_t t = 0; t < Taps; ++t) {
        tapHist[t] = depth + t < Carried;
        tapPos[t] = tapHist[t] ? depth + t : first + pathRows[t];
      }
      const size_t prow = size_t(first + token) * PackedW;
      for (uint32_t kh = 0; kh < KeyHeads; ++kh) {
        float qsum = 0, ksum = 0;
        for (uint32_t d = 0; d < HeadDim; ++d) {
          const float q = convSilu(tapPos, tapHist, kh * HeadDim + d);
          const float k = convSilu(tapPos, tapHist, KeyW + kh * HeadDim + d);
          qNorm[(size_t(token) * KeyHeads + kh) * HeadDim + d] = q;
          kNorm[(size_t(token) * KeyHeads + kh) * HeadDim + d] = k;
          qsum += q * q;
          ksum += k * k;
        }
        const float qs = 1.0f / std::sqrt(qsum / HeadDim + 1e-6f),
                    ks = 1.0f / std::sqrt(ksum / HeadDim + 1e-6f);
        for (uint32_t d = 0; d < HeadDim; ++d) {
          qNorm[(size_t(token) * KeyHeads + kh) * HeadDim + d] =
              bf16r(bf16r(qNorm[(size_t(token) * KeyHeads + kh) * HeadDim + d] * qs) * 0.0078125f);
          kNorm[(size_t(token) * KeyHeads + kh) * HeadDim + d] =
              bf16r(bf16r(kNorm[(size_t(token) * KeyHeads + kh) * HeadDim + d] * ks) * 0.08838834765f);
        }
      }
      for (uint32_t vh = 0; vh < ValueHeads; ++vh) {
        for (uint32_t d = 0; d < HeadDim; ++d)
          vAll[(size_t(token) * ValueHeads + vh) * HeadDim + d] =
              convSilu(tapPos, tapHist, 2 * KeyW + vh * HeadDim + d);
        const float b = u16f(packed[prow + BOff + vh]);
        betaAll[size_t(token) * ValueHeads + vh] =
            bf16r(1.0f / (1.0f + std::exp2(-1.44269504089f * b)));
        const float xf = bf16r(u16f(packed[prow + AOff + vh]) + u16f(dtBias[vh]));
        const float softplus =
            bf16r(std::max(xf, 0.0f) +
                  std::log2(1.0f + std::exp2(-1.44269504089f * std::fabs(xf))) * 0.69314718056f);
        decayAll[size_t(token) * ValueHeads + vh] = std::exp(aScale[vh] * softplus);
      }
      // The step tape's row: inputs (the packed row), k/v, gates.
      for (uint32_t c = 0; c < ConvDim; ++c)
        stepU16(0, token * ConvDim + c) = packed[prow + c];
      for (uint32_t kh = 0; kh < KeyHeads; ++kh)
        for (uint32_t d = 0; d < HeadDim; ++d)
          stepU16(tapeKvOff, token * KvW + kh * HeadDim + d) =
              uint16_t(bits(kNorm[(size_t(token) * KeyHeads + kh) * HeadDim + d]));
      for (uint32_t vh = 0; vh < ValueHeads; ++vh) {
        for (uint32_t d = 0; d < HeadDim; ++d)
          stepU16(tapeKvOff, token * KvW + KeyW + vh * HeadDim + d) =
              uint16_t(bits(vAll[(size_t(token) * ValueHeads + vh) * HeadDim + d]));
        stepU16(tapeBetaOff, token * ValueHeads + vh) =
            uint16_t(bits(betaAll[size_t(token) * ValueHeads + vh]));
        float *dt = reinterpret_cast<float *>(
            &stepU16(tapeDecayOff, (token * ValueHeads + vh) * 2));
        *dt = decayAll[size_t(token) * ValueHeads + vh];
      }
    }
    // The scan per value head: fold pending, store committed, rows' outputs.
    float *stateOut = reinterpret_cast<float *>(cellOut + convolutionStateBytes / 2);
    const float *stateIn = reinterpret_cast<const float *>(cellIn + convolutionStateBytes / 2);
    const bool chain = lane == 0;
    for (uint32_t vh = 0; vh < ValueHeads; ++vh) {
      const uint32_t kh = vh / ValueHeadsPerKey;
      std::vector<float> S(size_t(HeadDim) * HeadDim);
      for (size_t i = 0; i < S.size(); ++i) S[i] = stateIn[size_t(vh) * HeadDim * HeadDim + i];
      const auto pendK = [&](uint32_t token, uint32_t i) {
        return u16f(pendU16(tapeKvOff, pathRow(ppath, token) * KvW + kh * HeadDim + i));
      };
      const auto pendV = [&](uint32_t token, uint32_t vd) {
        return u16f(pendU16(tapeKvOff, pathRow(ppath, token) * KvW + KeyW + vh * HeadDim + vd));
      };
      for (uint32_t token = 0; token < pending; ++token) {
        const uint32_t prow = pathRow(ppath, token);
        const float d = *reinterpret_cast<const float *>(
            &tape[(size_t(pendSlot) * tapeLayerBytes + tapeDecayOff) / 2 +
                  (prow * ValueHeads + vh) * 2]);
        const float b = u16f(pendU16(tapeBetaOff, prow * ValueHeads + vh));
        for (uint32_t vd = 0; vd < HeadDim; ++vd) {
          float memory = 0;
          for (uint32_t i = 0; i < HeadDim; ++i) {
            S[size_t(vd) * HeadDim + i] *= d;
            memory += S[size_t(vd) * HeadDim + i] * pendK(token, i);
          }
          const float delta = (pendV(token, vd) - memory) * b;
          for (uint32_t i = 0; i < HeadDim; ++i)
            S[size_t(vd) * HeadDim + i] += pendK(token, i) * delta;
        }
      }
      for (size_t i = 0; i < S.size(); ++i) stateOut[size_t(vh) * HeadDim * HeadDim + i] = S[i];
      std::vector<float> recRows(size_t(nrows) * HeadDim);
      const auto key = [&](uint32_t token, uint32_t i) {
        return kNorm[(size_t(token) * KeyHeads + kh) * HeadDim + i];
      };
      const auto val = [&](uint32_t token, uint32_t vd) {
        return vAll[(size_t(token) * ValueHeads + vh) * HeadDim + vd];
      };
      for (uint32_t token = 0; token < nrows; ++token) {
        const uint32_t path = tree[(first + token) * 2] & ((2u << token) - 1u);
        if (chain) {
          const float d = decayAll[size_t(token) * ValueHeads + vh];
          const float b = betaAll[size_t(token) * ValueHeads + vh];
          for (uint32_t vd = 0; vd < HeadDim; ++vd) {
            float memory = 0;
            for (uint32_t i = 0; i < HeadDim; ++i) {
              S[size_t(vd) * HeadDim + i] *= d;
              memory += S[size_t(vd) * HeadDim + i] * key(token, i);
            }
            const float delta = (val(token, vd) - memory) * b;
            float result = 0;
            for (uint32_t i = 0; i < HeadDim; ++i) {
              S[size_t(vd) * HeadDim + i] += key(token, i) * delta;
              result += S[size_t(vd) * HeadDim + i] *
                        qNorm[(size_t(token) * KeyHeads + kh) * HeadDim + i];
            }
            recRows[size_t(token) * HeadDim + vd] = result;
          }
        } else {
          // The transformed query z and the path rows' coefficients.
          std::vector<float> z(HeadDim), coeff(Rows, 0);
          for (uint32_t i = 0; i < HeadDim; ++i)
            z[i] = qNorm[(size_t(token) * KeyHeads + kh) * HeadDim + i];
          uint32_t up = path;
          while (up) {
            const uint32_t row = uint32_t(31 - std::countl_zero(up));
            up &= ~(1u << row);
            float product = 0;
            for (uint32_t i = 0; i < HeadDim; ++i) product += key(row, i) * z[i];
            const float c = betaAll[size_t(row) * ValueHeads + vh] * product;
            const float d = decayAll[size_t(row) * ValueHeads + vh];
            for (uint32_t i = 0; i < HeadDim; ++i) z[i] = d * (z[i] - c * key(row, i));
            coeff[row] = c;
          }
          for (uint32_t vd = 0; vd < HeadDim; ++vd) {
            // The kernel's per-lane partial is coeff*v plus a 4-wide dot
            // chunk, summed serially over the 32 lanes.
            float result = 0;
            for (uint32_t l = 0; l < 32; ++l) {
              const bool onPath = l < Rows && ((path >> l) & 1u) != 0;
              float partial = onPath ? coeff[l] * val(l, vd) : 0.0f;
              for (uint32_t i = 0; i < 4; ++i)
                partial += S[size_t(vd) * HeadDim + l * 4 + i] * z[l * 4 + i];
              result += partial;
            }
            recRows[size_t(token) * HeadDim + vd] = result;
          }
        }
      }
      // The gated RMSNorm of each row, at the head's output position.
      const uint32_t outHead = vh % ValueHeadsPerKey * KeyHeads + vh / ValueHeadsPerKey;
      for (uint32_t token = 0; token < nrows; ++token) {
        float total = 0;
        for (uint32_t d = 0; d < HeadDim; ++d) {
          const float v = bf16r(recRows[size_t(token) * HeadDim + d]);
          recRows[size_t(token) * HeadDim + d] = v;
          total += v * v;
        }
        const float inverse = 1.0f / std::sqrt(total / HeadDim + 1e-6f);
        for (uint32_t d = 0; d < HeadDim; ++d) {
          const float normalized = bf16r(recRows[size_t(token) * HeadDim + d] * inverse * normW[d]);
          const float zz = u16f(packed[size_t(first + token) * PackedW + ConvDim + vh * HeadDim + d]);
          const float gated = bf16r(normalized / (1.0f + std::exp2(-1.44269504089f * zz)));
          refHidden[(size_t(first + token) * ValueHeads + outHead) * HeadDim + d] =
              uint16_t(bits(gated));
        }
      }
    }
  }
  // ---------------- dispatch ----------------
  struct VkGdnParams {
    uint32_t flags;
    uint32_t layer;
    uint64_t conv_layer_bytes;
    uint64_t recurrent_layer_bytes;
    uint64_t convolution_state_bytes;
    uint64_t pending_tape[8];
    uint64_t step_tape[8];
    uint32_t pending_path[8];
    uint64_t current_off[8];
    uint64_t next_off[8];
  };
  static_assert(sizeof(VkGdnParams) == 320, "params layout matches the shader's");
  VkGdnParams params{3u /* tiled | sigmoid */, 0, convLayerBytes, recurrentLayerBytes,
                     convolutionStateBytes, {}, {}, {}, {}, {}};
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    params.pending_tape[lane] = uint64_t(lane * 2) * tapeLayerBytes;
    params.step_tape[lane] = uint64_t(lane * 2 + 1) * tapeLayerBytes;
    params.pending_path[lane] = lanePending[lane];
    params.current_off[lane] = uint64_t(lane) * cellBytes;
    params.next_off[lane] = uint64_t(lane) * cellBytes;
  }
  metal::MetalBackend backend(argv[2], metal::kResidencyKeepAliveSeconds, 30.0);
  const auto buffer = [&](const void *data, size_t bytes, const char *label) {
    metal::MetalBuffer b =
        backend.allocateBuffer(bytes, metal::BufferStorage::Shared, label);
    std::memcpy(b.contents(), data, bytes);
    return b;
  };
  std::vector<uint16_t> nextInit(currentU16.size(), 0x7777),
      hiddenInit(size_t(rowsTotal) * ValueW, 0xdead);
  metal::MetalBuffer packedB = buffer(packed.data(), packed.size() * 2, "vulkan-gdn"),
                       convB = buffer(convW.data(), convW.size() * 2, "vulkan-gdn"),
                       curB = buffer(currentU16.data(), currentU16.size() * 2, "vulkan-gdn"),
                       nxtB = buffer(nextInit.data(), nextInit.size() * 2, "vulkan-gdn"),
                       tapeB = buffer(tape.data(), tape.size() * 2, "vulkan-gdn"),
                       asB = buffer(aScale.data(), aScale.size() * 4, "vulkan-gdn"),
                       dtB = buffer(dtBias.data(), dtBias.size() * 2, "vulkan-gdn"),
                       nwB = buffer(normW.data(), normW.size() * 4, "vulkan-gdn"),
                       hidB = buffer(hiddenInit.data(), hiddenInit.size() * 2, "vulkan-gdn"),
                       treeB = buffer(tree.data(), tree.size() * 4, "vulkan-gdn"),
                       lrB = buffer(laneRowsBuf.data(), laneRowsBuf.size() * 4, "vulkan-gdn"),
                       prmB = buffer(&params, sizeof(params), "vulkan-gdn");
  metal::ComputeDispatch dispatch;
  dispatch.pipelineName = "gdn_decode";
  dispatch.buffers = {{.index = 0, .buffer = packedB}, {.index = 1, .buffer = convB},
                      {.index = 2, .buffer = curB},    {.index = 3, .buffer = nxtB},
                      {.index = 4, .buffer = tapeB},   {.index = 5, .buffer = asB},
                      {.index = 6, .buffer = dtB},     {.index = 7, .buffer = nwB},
                      {.index = 8, .buffer = hidB},    {.index = 9, .buffer = treeB},
                      {.index = 10, .buffer = lrB},    {.index = 11, .buffer = prmB}};
  dispatch.threadgroups = metal::DispatchSize{ValueHeads, lanes, 1};
  dispatch.threadsPerThreadgroup = metal::DispatchSize{256, 1, 1};
  const metal::CommandTiming timing = backend.submit(dispatch);
  // ---------------- verify ----------------
  const uint16_t *devNext = static_cast<const uint16_t *>(nxtB.contents());
  const uint16_t *devTape = static_cast<const uint16_t *>(tapeB.contents());
  const uint16_t *devHidden = static_cast<const uint16_t *>(hidB.contents());
  double worst = 0;
  const auto bf16Check = [&](uint16_t got, float want) {
    const float g = u16f(got);
    const float tol = 0.02f * std::fabs(want) + 1e-4f;
    worst = std::max(worst, double(std::fabs(g - want)));
    return std::fabs(g - want) <= tol;
  };
  uint32_t mismatches = 0;
  const auto note = [&](bool ok, const char *what) {
    if (!ok && mismatches++ < 8) std::fprintf(stderr, "vulkan-gdn: mismatch at %s\n", what);
  };
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    const uint32_t first = laneFirst[lane], nrows = laneRows[lane];
    const uint32_t stepSlot = lane * 2 + 1;
    for (uint32_t token = 0; token < nrows; ++token) {
      for (uint32_t c = 0; c < ConvDim; ++c)
        note(bf16Check(devTape[(size_t(stepSlot) * tapeLayerBytes) / 2 + token * ConvDim + c],
                       u16f(refTape[(size_t(stepSlot) * tapeLayerBytes) / 2 + token * ConvDim + c])),
             "step tape inputs");
      for (uint32_t c = 0; c < KvW; ++c)
        note(bf16Check(
                 devTape[(size_t(stepSlot) * tapeLayerBytes + tapeKvOff) / 2 + token * KvW + c],
                 u16f(refTape[(size_t(stepSlot) * tapeLayerBytes + tapeKvOff) / 2 + token * KvW + c])),
             "step tape kv");
      for (uint32_t h = 0; h < ValueHeads; ++h) {
        note(bf16Check(
                 devTape[(size_t(stepSlot) * tapeLayerBytes + tapeBetaOff) / 2 +
                         token * ValueHeads + h],
                 u16f(refTape[(size_t(stepSlot) * tapeLayerBytes + tapeBetaOff) / 2 +
                              token * ValueHeads + h])),
             "step tape beta");
        const float gd = *reinterpret_cast<const float *>(
            &devTape[(size_t(stepSlot) * tapeLayerBytes + tapeDecayOff) / 2 +
                     (token * ValueHeads + h) * 2]);
        const float rd = *reinterpret_cast<const float *>(
            &refTape[(size_t(stepSlot) * tapeLayerBytes + tapeDecayOff) / 2 +
                     (token * ValueHeads + h) * 2]);
        note(std::fabs(gd - rd) <= 1e-4f * std::fabs(rd) + 1e-6f, "step tape decay");
      }
      for (uint32_t c = 0; c < ValueW; ++c)
        note(bf16Check(devHidden[(size_t(first + token) * ValueHeads) * HeadDim + c],
                       u16f(refHidden[(size_t(first + token) * ValueHeads) * HeadDim + c])),
             "hidden");
    }
    const uint16_t *cellOut = devNext + size_t(lane) * cellBytes / 2;
    const uint16_t *cellRef = refNext.data() + size_t(lane) * cellBytes / 2;
    for (uint32_t i = 0; i < Carried * ConvDim; ++i)
      note(bf16Check(cellOut[i], u16f(cellRef[i])), "conv carry");
    const float *dS = reinterpret_cast<const float *>(cellOut + convolutionStateBytes / 2);
    const float *rS = reinterpret_cast<const float *>(cellRef + convolutionStateBytes / 2);
    for (size_t i = 0; i < size_t(ValueHeads) * HeadDim * HeadDim; ++i) {
      worst = std::max(worst, double(std::fabs(dS[i] - rS[i])));
      note(std::fabs(dS[i] - rS[i]) <= 1e-3f * std::fabs(rS[i]) + 1e-5f, "recurrent state");
    }
  }
  if (mismatches)
    throw metal::MetalBackendError("vulkan-gdn " + std::to_string(mismatches) +
                                   " mismatches, worst error " + std::to_string(worst));
  // ---- fold phase (kernels/gdn_fold.comp, verify_gdn_fold): a
  // non-prefix retained path of lane 0's step folded into the committed
  // state, stored as the codec's codes ----
  const uint32_t retainedPath = 0b10111011u, foldRows = 6;
  const uint64_t codesLayerBytes =
      uint64_t(ValueHeads) * HeadDim * HeadDim +
      uint64_t(ValueHeads) * HeadDim * (HeadDim / 32) * 2;
  struct VkGdnFoldParams {
    uint64_t conv_layer_bytes;
    uint64_t recurrent_layer_bytes;
    uint64_t convolution_state_bytes;
    uint64_t codes_layer_bytes;
    uint64_t step_tape;
    uint32_t rows;
    uint32_t padding;
  };
  static_assert(sizeof(VkGdnFoldParams) == 48, "fold params match GDNFoldParams");
  VkGdnFoldParams foldParams{convLayerBytes,
                             recurrentLayerBytes,
                             convolutionStateBytes,
                             codesLayerBytes,
                             uint64_t(tapeLayerBytes) /* lane 0's step slot */,
                             foldRows,
                             0};
  // The host fold: retained tape rows into the committed state, then codes.
  const uint32_t foldCellU16 = uint32_t((convolutionStateBytes + codesLayerBytes) / 2);
  std::vector<uint16_t> refFold(foldCellU16, 0);
  {
    const uint32_t stepSlot = 1; // lane 0's step tape
    for (uint32_t r = 0; r < Carried; ++r) {
      const uint32_t prow = pathRow(retainedPath, foldRows + r - Carried);
      for (uint32_t c = 0; c < ConvDim; ++c)
        refFold[r * ConvDim + c] =
            refTape[(size_t(stepSlot) * tapeLayerBytes) / 2 + prow * ConvDim + c];
    }
    int8_t *codes = reinterpret_cast<int8_t *>(
        refFold.data() + convolutionStateBytes / 2);
    uint16_t *scales = reinterpret_cast<uint16_t *>(
        refFold.data() + (convolutionStateBytes + uint64_t(ValueHeads) * HeadDim * HeadDim) / 2);
    const float *stateIn =
        reinterpret_cast<const float *>(refNext.data() + convolutionStateBytes / 2);
    for (uint32_t vh = 0; vh < ValueHeads; ++vh) {
      const uint32_t kh = vh / ValueHeadsPerKey;
      std::vector<float> S(size_t(HeadDim) * HeadDim);
      for (size_t i = 0; i < S.size(); ++i)
        S[i] = stateIn[size_t(vh) * HeadDim * HeadDim + i];
      for (uint32_t token = 0; token < foldRows; ++token) {
        const uint32_t prow = pathRow(retainedPath, token);
        const float d = *reinterpret_cast<const float *>(
            &refTape[(size_t(stepSlot) * tapeLayerBytes + tapeDecayOff) / 2 +
                     (prow * ValueHeads + vh) * 2]);
        const float b = u16f(refTape[(size_t(stepSlot) * tapeLayerBytes + tapeBetaOff) / 2 +
                                     prow * ValueHeads + vh]);
        for (uint32_t vd = 0; vd < HeadDim; ++vd) {
          float memory = 0;
          for (uint32_t i = 0; i < HeadDim; ++i) {
            S[size_t(vd) * HeadDim + i] *= d;
            memory += S[size_t(vd) * HeadDim + i] *
                      u16f(refTape[(size_t(stepSlot) * tapeLayerBytes + tapeKvOff) / 2 +
                                   prow * KvW + kh * HeadDim + i]);
          }
          const float delta =
              (u16f(refTape[(size_t(stepSlot) * tapeLayerBytes + tapeKvOff) / 2 + prow * KvW +
                            KeyW + vh * HeadDim + vd]) -
               memory) *
              b;
          for (uint32_t i = 0; i < HeadDim; ++i)
            S[size_t(vd) * HeadDim + i] +=
                u16f(refTape[(size_t(stepSlot) * tapeLayerBytes + tapeKvOff) / 2 + prow * KvW +
                             kh * HeadDim + i]) *
                delta;
        }
      }
      // The codec: a 32-column block's scale, each value's int8 code.
      for (uint32_t vd = 0; vd < HeadDim; ++vd) {
        const size_t base = (size_t(vh) * HeadDim + vd) * HeadDim;
        for (uint32_t block = 0; block < HeadDim / 32; ++block) {
          uint32_t amax = 0;
          for (uint32_t i = 0; i < 32; ++i) {
            uint32_t b;
            std::memcpy(&b, &S[size_t(vd) * HeadDim + block * 32 + i], 4);
            amax = std::max(amax, b & 0x7fffffffu);
          }
          uint16_t scaleBits;
          if (amax < 0x7f800000u) {
            float am;
            std::memcpy(&am, &amax, 4);
            scaleBits = uint16_t(bits(am * (1.0f / 127.0f)));
          } else {
            scaleBits = 0x7fc0;
          }
          scales[(base + block * 32) / 32] = scaleBits;
          const float wide = u16f(scaleBits);
          for (uint32_t i = 0; i < 32; ++i) {
            const float v = S[size_t(vd) * HeadDim + block * 32 + i];
            const int c = wide > 0
                ? int(std::clamp(std::nearbyint(v / wide), -127.0f, 127.0f)) : 0;
            codes[base + block * 32 + i] = int8_t(c);
          }
        }
      }
    }
  }
  metal::MetalBuffer foldB =
      backend.allocateBuffer(size_t(foldCellU16) * 2, metal::BufferStorage::Shared, "vulkan-gdn"),
                       retainedB = buffer(&retainedPath, 4, "vulkan-gdn"),
                       foldPrmB = buffer(&foldParams, sizeof(foldParams), "vulkan-gdn");
  {
    uint16_t *init = static_cast<uint16_t *>(foldB.contents());
    for (uint32_t i = 0; i < foldCellU16; ++i) init[i] = 0x7777;
  }
  metal::ComputeDispatch foldPass;
  foldPass.pipelineName = "gdn_fold";
  foldPass.buffers = {{.index = 0, .buffer = nxtB},
                      {.index = 1, .buffer = foldB},
                      {.index = 2, .buffer = tapeB},
                      {.index = 3, .buffer = retainedB},
                      {.index = 4, .buffer = foldPrmB}};
  foldPass.threadgroups = metal::DispatchSize{ValueHeads, 1, 1};
  foldPass.threadsPerThreadgroup = metal::DispatchSize{256, 1, 1};
  const metal::CommandTiming foldTiming = backend.submit(foldPass);
  const uint16_t *devFold = static_cast<const uint16_t *>(foldB.contents());
  for (uint32_t i = 0; i < Carried * ConvDim; ++i)
    note(devFold[i] == refFold[i], "fold conv carry");
  const int8_t *devCodes = reinterpret_cast<const int8_t *>(
      devFold + convolutionStateBytes / 2);
  const int8_t *refCodes = reinterpret_cast<const int8_t *>(
      refFold.data() + convolutionStateBytes / 2);
  uint32_t codeSkips = 0;
  for (size_t i = 0; i < size_t(ValueHeads) * HeadDim * HeadDim; ++i) {
    const int d = int(devCodes[i]) - int(refCodes[i]);
    if (std::abs(d) > 1) {
      if (mismatches++ < 8)
        std::fprintf(stderr, "vulkan-gdn: fold code %zu dev %d ref %d\n", i,
                     int(devCodes[i]), int(refCodes[i]));
    } else if (d != 0) {
      ++codeSkips;
    }
  }
  const uint16_t *devScales = reinterpret_cast<const uint16_t *>(
      devFold + (convolutionStateBytes + uint64_t(ValueHeads) * HeadDim * HeadDim) / 2);
  const uint16_t *refScales = reinterpret_cast<const uint16_t *>(
      refFold.data() + (convolutionStateBytes + uint64_t(ValueHeads) * HeadDim * HeadDim) / 2);
  for (uint32_t i = 0; i < ValueHeads * HeadDim * (HeadDim / 32); ++i)
    note(bf16Check(devScales[i], u16f(refScales[i])), "fold scale");
  if (mismatches)
    throw metal::MetalBackendError("vulkan-gdn fold " + std::to_string(mismatches) +
                                   " mismatches");
  std::printf("vulkan-gdn-fold: %u retained rows of lane 0 folded, %u one-code "
              "roundings (%zu codes exact, %.3f ms on %s)\n",
              foldRows, codeSkips, size_t(ValueHeads) * HeadDim * HeadDim - codeSkips,
              foldTiming.wallSeconds * 1000.0, backend.capabilities().deviceName.c_str());
  const double flops =
      double(lanes) * ValueHeads * HeadDim * HeadDim * 2.0 *
      (std::popcount(lanePending[0]) + (lanes == 2 ? std::popcount(lanePending[1]) : 0u) +
       laneRows[0] + (lanes == 2 ? laneRows[1] : 0u));
  std::printf("vulkan-gdn: %u lanes, rows {%u,%u}, worst error %.4f verified (%.2f GFLOP/s, "
              "%.3f ms on %s)\n",
              lanes, laneRows[0], lanes == 2 ? laneRows[1] : 0u, worst,
              flops / timing.wallSeconds / 1e9, timing.wallSeconds * 1000.0,
              backend.capabilities().deviceName.c_str());
  return 0;
}

// The QSA sparse-attention chain's Linux check (kernels/sparse_*.comp,
// shared/sparse_attention.metal's block lists + kv2_g8 split + reduce): one
// sequence of `rows` at `committed` tokens on `pages` bf16 pages, its rows'
// block masks listed, attended in `splits` splits and reduced gated into the
// out-projection's input, all in one command.
int checkVulkanSparse(int argc, char **argv) {
  if (argc < 3 || argc > 6)
    throw engine::UsageError(
        "vulkan-sparse takes the linked SPIR-V module and optional COMMITTED ROWS SPLITS");
  const uint32_t committed = argc > 3 ? std::stoul(argv[3]) : 96;
  const uint32_t rows = argc > 4 ? std::stoul(argv[4]) : 8;
  const uint32_t splits = argc > 5 ? std::stoul(argv[5]) : 4;
  constexpr uint32_t Heads = 2, Group = 8, HeadDim = 256, TileRows = 8,
                     BlockTokens = 4, PageTokens = 32, PageBlocks = PageTokens / BlockTokens,
                     M = TileRows * Group, MaxSplits = 128;
  constexpr uint32_t PackedW = Heads * Group * 2 * HeadDim + 2 * Heads * HeadDim;
  constexpr uint32_t OutW = Heads * Group * HeadDim;
  constexpr uint32_t MaskWords = 1, Stride = 64;
  if (!rows || rows > TileRows || !splits || splits > MaxSplits || committed % BlockTokens ||
      (committed + rows + PageTokens - 1) / PageTokens > 16)
    throw engine::UsageError(
        "vulkan-sparse takes committed a multiple of 4, rows <= 8 and splits <= 128");
  const uint32_t pages = (committed + rows + PageTokens - 1) / PageTokens;
  const uint32_t pageEntries = pages + 1;
  const uint32_t history = (committed + rows + BlockTokens - 1) / BlockTokens;
  const uint32_t tiles = (rows + TileRows - 1) / TileRows;
  const uint32_t slots = tiles * Heads * splits;
  const auto bits = [](float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
  };
  const auto u16f = [](uint16_t h) {
    uint32_t u = uint32_t(h) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
  };
  const auto value = [](uint32_t i) { return float(int(i * 7 + 3) % 97 - 48) / 64.0f; };
  // Row masks: a word per packed row, bit b of word 0 for block b, a varied
  // pattern per row including bits past the row's causal end (the kernels
  // apply causality themselves).
  std::vector<uint32_t> mask(rows * MaskWords, 0);
  for (uint32_t r = 0; r < rows; ++r) {
    for (uint32_t b = 0; b < history && b < MaskWords * 32; ++b)
      if (b < 3 || ((b * 7 + r) % 3) == 0)
        mask[r * MaskWords] |= 1u << b;
  }
  // The tile's list as the kernel builds it: each attended block, its
  // attending rows' bits.
  std::vector<uint32_t> refList;
  for (uint32_t b = 0; b < history; ++b) {
    uint32_t e = b << 8;
    bool any = false;
    for (uint32_t r = 0; r < rows; ++r) {
      const uint32_t bit =
          b < MaskWords * 32 ? (mask[r * MaskWords] >> b) & 1u : 0u;
      e |= bit << r;
      any |= bit != 0;
    }
    if (any) refList.push_back(e);
  }
  // The page table names page indices of the bound extent (entries bake an
  // extent's address on Metal; the check binds one extent).
  std::vector<uint64_t> pageTable(pageEntries);
  for (uint32_t i = 0; i < pageEntries; ++i) pageTable[i] = i;
  // The pool: page p's keys then its values, each [head][token][dimension]
  // token-major of HeadDim bf16.
  const uint32_t pageSlab = Heads * PageTokens * HeadDim;
  std::vector<uint16_t> pool(size_t(pages) * 2 * pageSlab);
  for (size_t i = 0; i < pool.size(); ++i)
    pool[i] = uint16_t(bits(value(uint32_t(i) + 5000)));
  const auto keyAt = [&](uint32_t page, uint32_t head, uint32_t token, uint32_t d) {
    return u16f(pool[(size_t(page) * pageSlab + (head * PageTokens + token) * HeadDim + d)]);
  };
  const auto valAt = [&](uint32_t page, uint32_t head, uint32_t token, uint32_t d) {
    return u16f(pool[(size_t(pages + page) * pageSlab +
                     (head * PageTokens + token) * HeadDim + d)]);
  };
  // Queries [head][row][query head][dimension] of chunk_stride 32 rows each.
  std::vector<uint16_t> queries(size_t(Heads) * 32 * Group * HeadDim);
  for (size_t i = 0; i < queries.size(); ++i)
    queries[i] = uint16_t(bits(value(uint32_t(i) + 9000)));
  // Packed rows: per query head a query vector then its gate.
  std::vector<uint16_t> packed(size_t(rows) * PackedW);
  for (size_t i = 0; i < packed.size(); ++i)
    packed[i] = uint16_t(bits(value(uint32_t(i) + 13000)));
  std::vector<uint32_t> layout = {0, rows};

  // ---------------- host reference ----------------
  // hidden[out row][query head][dim] = combined value * sigmoid(gate).
  std::vector<float> reference(size_t(rows) * OutW, 0.0f);
  for (uint32_t kvh = 0; kvh < Heads; ++kvh) {
    for (uint32_t f = 0; f < M; ++f) {
      const uint32_t row = std::min(f / Group, rows - 1);
      const uint32_t qh = kvh * Group + f % Group;
      const uint32_t causal = committed + row + 1;
      std::vector<float> scores;
      std::vector<uint32_t> toks;
      for (const uint32_t e : refList) {
        if (!((e >> row) & 1u)) continue;
        const uint32_t block = e >> 8;
        for (uint32_t t = 0; t < BlockTokens; ++t) {
          const uint32_t pos = block * BlockTokens + t;
          if (pos >= causal) continue;
          const uint32_t token = (block % PageBlocks) * BlockTokens + t;
          float s = 0.0f;
          for (uint32_t d = 0; d < HeadDim; ++d)
            s += u16f(queries[(size_t(kvh) * 32 + row) * Group * HeadDim +
                              (f % Group) * HeadDim + d]) *
                 keyAt(block / PageBlocks, kvh, token, d);
          scores.push_back(s);
          toks.push_back(token | (block / PageBlocks) << 16);
        }
      }
      float mx = -1e30f;
      for (const float s : scores) mx = std::max(mx, s * 0.0625f);
      double den = 0.0;
      std::vector<double> num(HeadDim, 0.0);
      for (size_t j = 0; j < scores.size(); ++j) {
        const double p = std::exp(double(scores[j]) * 0.0625 - mx);
        den += p;
        const uint32_t page = toks[j] >> 16, token = toks[j] & 0xffffu;
        for (uint32_t d = 0; d < HeadDim; ++d)
          num[d] += p * valAt(page, kvh, token, d);
      }
      const uint32_t outRow = row;
      for (uint32_t d = 0; d < HeadDim; ++d) {
        const float v = den > 0.0 ? float(num[d] / den) : 0.0f;
        const float gate = u16f(packed[(size_t(outRow) * PackedW) + qh * 2 * HeadDim + HeadDim + d]);
        reference[(size_t(outRow) * OutW) + qh * HeadDim + d] = v / (1.0f + std::exp(-gate));
      }
    }
  }

  // ---------------- dispatch ----------------
  uint32_t blParams[37] = {TileRows, MaskWords, Stride, 1, rows,
                           0, rows, committed, 0};
  uint32_t params[96] = {1, 0, rows, tiles, 0, 0, pages, 0,
                         committed, rows, 0, 0, 32, pageEntries, splits, 0, 0, Stride, 0};
  metal::MetalBackend backend(argv[2], metal::kResidencyKeepAliveSeconds, 30.0);
  const auto buffer = [&](const void *data, size_t bytes, const char *label) {
    metal::MetalBuffer b =
        backend.allocateBuffer(bytes, metal::BufferStorage::Shared, label);
    std::memcpy(b.contents(), data, bytes);
    return b;
  };
  const auto empty = [&](size_t bytes, const char *label) {
    return backend.allocateBuffer(bytes, metal::BufferStorage::Shared, label);
  };
  const uint32_t zeros[8] = {};
  metal::MetalBuffer maskB = buffer(mask.data(), mask.size() * 4, "vulkan-sparse"),
                       listsB = empty(Stride * tiles * 4, "vulkan-sparse"),
                       countsB = empty(tiles * 4, "vulkan-sparse"),
                       layB = buffer(layout.data(), layout.size() * 4, "vulkan-sparse"),
                       qB = buffer(queries.data(), queries.size() * 2, "vulkan-sparse"),
                       poolB = buffer(pool.data(), pool.size() * 2, "vulkan-sparse"),
                       packB = buffer(packed.data(), packed.size() * 2, "vulkan-sparse"),
                       ptB = buffer(pageTable.data(), pageTable.size() * 8, "vulkan-sparse"),
                       zeroB = buffer(zeros, sizeof(zeros), "vulkan-sparse"),
                       hidB = empty(size_t(rows) * OutW * 2, "vulkan-sparse"),
                       partB = empty(size_t(slots) * M * HeadDim * 4, "vulkan-sparse"),
                       statB = empty(size_t(slots) * M * 2 * 4, "vulkan-sparse");
  metal::ComputeDispatch lists, split, reduce;
  lists.pipelineName = "sparse_block_lists";
  lists.buffers = {{.index = 0, .buffer = maskB}, {.index = 1, .buffer = listsB},
                   {.index = 2, .buffer = countsB}, {.index = 3, .buffer = layB}};
  lists.bytes = {{.index = 4, .data = blParams, .sizeBytes = sizeof(blParams)}};
  lists.threadgroups = metal::DispatchSize{tiles, 1, 1};
  lists.threadsPerThreadgroup = metal::DispatchSize{256, 1, 1};
  split.pipelineName = "sparse_split_g8";
  split.buffers = {{.index = 0, .buffer = qB},      {.index = 1, .buffer = partB},
                   {.index = 2, .buffer = statB},   {.index = 3, .buffer = ptB},
                   {.index = 4, .buffer = ptB},     {.index = 5, .buffer = ptB},
                   {.index = 6, .buffer = ptB},     {.index = 7, .buffer = ptB},
                   {.index = 8, .buffer = ptB},     {.index = 9, .buffer = ptB},
                   {.index = 10, .buffer = ptB},    {.index = 11, .buffer = zeroB},
                   {.index = 12, .buffer = layB},   {.index = 13, .buffer = listsB},
                   {.index = 14, .buffer = countsB}, {.index = 15, .buffer = zeroB},
                   {.index = 17, .buffer = poolB}};
  split.bytes = {{.index = 16, .data = params, .sizeBytes = sizeof(params)}};
  split.threadgroups = metal::DispatchSize{splits * Heads, tiles, 1};
  split.threadsPerThreadgroup = metal::DispatchSize{256, 1, 1};
  reduce.pipelineName = "sparse_reduce_g8";
  reduce.buffers = {{.index = 0, .buffer = partB},  {.index = 1, .buffer = statB},
                    {.index = 2, .buffer = packB},  {.index = 3, .buffer = hidB},
                    {.index = 4, .buffer = zeroB},  {.index = 5, .buffer = zeroB},
                    {.index = 6, .buffer = layB},   {.index = 7, .buffer = countsB}};
  reduce.bytes = {{.index = 8, .data = params, .sizeBytes = sizeof(params)}};
  reduce.threadgroups = metal::DispatchSize{Heads, M, tiles};
  reduce.threadsPerThreadgroup = metal::DispatchSize{256, 1, 1};
  const metal::ComputeDispatch dispatches[] = {lists, split, reduce};
  const metal::CommandTiming timing =
      backend.submitCommandAsync(
          metal::Command{std::span<const metal::ComputeDispatch>(dispatches),
                         std::span<const metal::EventStep>()})
          .wait();

  // ---------------- verify ----------------
  const uint32_t *devLists = static_cast<const uint32_t *>(listsB.contents());
  const uint32_t *devCounts = static_cast<const uint32_t *>(countsB.contents());
  const uint16_t *devHidden = static_cast<const uint16_t *>(hidB.contents());
  if (devCounts[0] != refList.size())
    throw metal::MetalBackendError("vulkan-sparse list count " +
                                   std::to_string(devCounts[0]) + " != " +
                                   std::to_string(refList.size()));
  for (size_t i = 0; i < refList.size(); ++i)
    if (devLists[i] != refList[i])
      throw metal::MetalBackendError("vulkan-sparse list entry " + std::to_string(i));
  double worst = 0;
  for (size_t i = 0; i < reference.size(); ++i)
    worst = std::max(worst, double(std::fabs(u16f(devHidden[i]) - reference[i])));
  if (worst > 0.02 + 1e-3)
    throw metal::MetalBackendError("vulkan-sparse worst error " + std::to_string(worst));
  std::printf("vulkan-sparse: %u rows at %u, %u blocks listed, %u splits, worst "
              "error %.4f verified (%.3f ms on %s)\n",
              rows, committed, unsigned(refList.size()), splits, worst,
              timing.wallSeconds * 1000.0, backend.capabilities().deviceName.c_str());
  return 0;
}

// The production module's int8 sparse attention (attention_block_lists,
// attention_q8_sparse_kv2_g8_vt, attention_sparse_reduce_kv2_g8_vt): one
// layer's pages in an Addressed extent, int8 keys and token-major values
// with one fp32 scale per (head, token) of each tensor, reached through page
// entries of the extent's address, as PageStorage writes them; the output
// row verified against the host's dequantized reference.
int checkVulkanSparseQ8(int argc, char **argv) {
  if (argc < 3 || argc > 6)
    throw engine::UsageError(
        "vulkan-sparse-q8 takes the production SPIR-V module and optional COMMITTED ROWS SPLITS");
  const uint32_t committed = argc > 3 ? std::stoul(argv[3]) : 96;
  const uint32_t rows = argc > 4 ? std::stoul(argv[4]) : 8;
  const uint32_t splits = argc > 5 ? std::stoul(argv[5]) : 4;
  constexpr uint32_t Heads = 2, Group = 8, HeadDim = 256, TileRows = 8,
                     BlockTokens = 4, PageTokens = 32, PageBlocks = PageTokens / BlockTokens,
                     M = TileRows * Group, MaxSplits = 128;
  constexpr uint32_t PackedW = Heads * Group * 2 * HeadDim + 2 * Heads * HeadDim;
  constexpr uint32_t OutW = Heads * Group * HeadDim;
  constexpr uint32_t MaskWords = 1, Stride = 64;
  constexpr uint32_t DataBytes = Heads * PageTokens * HeadDim, ScaleBytes = Heads * PageTokens * 4;
  if (!rows || rows > TileRows || !splits || splits > MaxSplits || committed % BlockTokens ||
      (committed + rows + PageTokens - 1) / PageTokens > 16)
    throw engine::UsageError(
        "vulkan-sparse-q8 takes committed a multiple of 4, rows <= 8 and splits <= 128");
  const uint32_t pages = (committed + rows + PageTokens - 1) / PageTokens;
  const uint32_t pageEntries = pages + 1;
  const uint32_t history = (committed + rows + BlockTokens - 1) / BlockTokens;
  const uint32_t tiles = (rows + TileRows - 1) / TileRows;
  const uint32_t slots = tiles * Heads * splits;
  const auto bits = [](float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
  };
  const auto u16f = [](uint16_t h) {
    uint32_t u = uint32_t(h) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
  };
  const auto value = [](uint32_t i) { return float(int(i * 7 + 3) % 97 - 48) / 64.0f; };
  const auto code = [](uint32_t i) { return int8_t(int(i * 11 + 5) % 191 - 95); };
  const auto scale = [](uint32_t i) { return 0.01f * float(1 + i % 7); };
  std::vector<uint32_t> mask(rows * MaskWords, 0);
  for (uint32_t r = 0; r < rows; ++r)
    for (uint32_t b = 0; b < history && b < MaskWords * 32; ++b)
      if (b < 3 || ((b * 7 + r) % 3) == 0) mask[r * MaskWords] |= 1u << b;
  std::vector<uint32_t> refList;
  for (uint32_t b = 0; b < history; ++b) {
    uint32_t e = b << 8;
    bool any = false;
    for (uint32_t r = 0; r < rows; ++r) {
      const uint32_t bit = b < MaskWords * 32 ? (mask[r * MaskWords] >> b) & 1u : 0u;
      e |= bit << r;
      any |= bit != 0;
    }
    if (any) refList.push_back(e);
  }
  // The extent: one layer of `pages` pages, keys, key scales, values, value
  // scales (abi/KvExtent.h), SplashKvLayer {pages, 0}.
  const uint32_t extentPages = pages;
  std::vector<uint8_t> extent(size_t(extentPages) * 2 * (DataBytes + ScaleBytes));
  const auto slab = [&](uint32_t tensor, uint32_t page) {
    return (tensor + 1) / 2 * size_t(extentPages) * DataBytes + tensor / 2 * size_t(extentPages) * ScaleBytes +
           size_t(page) * (tensor % 2 ? ScaleBytes : DataBytes);
  };
  for (uint32_t page = 0; page < pages; ++page)
    for (uint32_t h = 0; h < Heads; ++h)
      for (uint32_t t = 0; t < PageTokens; ++t) {
        const uint32_t row = (page * Heads + h) * PageTokens + t;
        for (uint32_t d = 0; d < HeadDim; ++d) {
          extent[slab(0, page) + (h * PageTokens + t) * HeadDim + d] = uint8_t(code(row * HeadDim + d));
          extent[slab(2, page) + (h * PageTokens + t) * HeadDim + d] = uint8_t(code(row * HeadDim + d + 77777));
        }
        const float ks = scale(row), vs = scale(row + 3);
        std::memcpy(&extent[slab(1, page) + (h * PageTokens + t) * 4], &ks, 4);
        std::memcpy(&extent[slab(3, page) + (h * PageTokens + t) * 4], &vs, 4);
      }
  const auto keyAt = [&](uint32_t page, uint32_t head, uint32_t token, uint32_t d) {
    const uint32_t row = (page * Heads + head) * PageTokens + token;
    return float(code(row * HeadDim + d)) * scale(row);
  };
  const auto valAt = [&](uint32_t page, uint32_t head, uint32_t token, uint32_t d) {
    const uint32_t row = (page * Heads + head) * PageTokens + token;
    return float(code(row * HeadDim + d + 77777)) * scale(row + 3);
  };
  std::vector<uint16_t> queries(size_t(Heads) * 32 * Group * HeadDim);
  for (size_t i = 0; i < queries.size(); ++i) queries[i] = uint16_t(bits(value(uint32_t(i) + 9000)));
  std::vector<uint16_t> packed(size_t(rows) * PackedW);
  for (size_t i = 0; i < packed.size(); ++i) packed[i] = uint16_t(bits(value(uint32_t(i) + 13000)));
  std::vector<uint32_t> layout = {0, rows};

  std::vector<float> reference(size_t(rows) * OutW, 0.0f);
  for (uint32_t kvh = 0; kvh < Heads; ++kvh)
    for (uint32_t f = 0; f < M; ++f) {
      const uint32_t row = std::min(f / Group, rows - 1);
      const uint32_t qh = kvh * Group + f % Group;
      const uint32_t causal = committed + row + 1;
      std::vector<float> scores;
      std::vector<uint32_t> toks;
      for (const uint32_t e : refList) {
        if (!((e >> row) & 1u)) continue;
        const uint32_t block = e >> 8;
        for (uint32_t t = 0; t < BlockTokens; ++t) {
          const uint32_t pos = block * BlockTokens + t;
          if (pos >= causal) continue;
          const uint32_t token = (block % PageBlocks) * BlockTokens + t;
          float s = 0.0f;
          for (uint32_t d = 0; d < HeadDim; ++d)
            s += u16f(queries[(size_t(kvh) * 32 + row) * Group * HeadDim + (f % Group) * HeadDim + d]) *
                 keyAt(block / PageBlocks, kvh, token, d);
          scores.push_back(s);
          toks.push_back(token | (block / PageBlocks) << 16);
        }
      }
      float mx = -1e30f;
      for (const float s : scores) mx = std::max(mx, s * 0.0625f);
      double den = 0.0;
      std::vector<double> num(HeadDim, 0.0);
      for (size_t j = 0; j < scores.size(); ++j) {
        const double p = std::exp(double(scores[j]) * 0.0625 - mx);
        den += p;
        const uint32_t page = toks[j] >> 16, token = toks[j] & 0xffffu;
        for (uint32_t d = 0; d < HeadDim; ++d) num[d] += p * valAt(page, kvh, token, d);
      }
      for (uint32_t d = 0; d < HeadDim; ++d) {
        const float v = den > 0.0 ? float(num[d] / den) : 0.0f;
        const float gate = u16f(packed[(size_t(row) * PackedW) + qh * 2 * HeadDim + HeadDim + d]);
        reference[(size_t(row) * OutW) + qh * HeadDim + d] = v / (1.0f + std::exp(-gate));
      }
    }

  uint32_t blParams[37] = {TileRows, MaskWords, Stride, 1, rows, 0, rows, committed, 0};
  uint32_t params[96] = {1, 0, rows, tiles, 0, 0, extentPages, 0,
                         committed, rows, 0, 0, 32, pageEntries, splits, 0, 0, Stride, 0};
  metal::MetalBackend backend(argv[2], metal::kResidencyKeepAliveSeconds, 30.0);
  const auto buffer = [&](const void *data, size_t bytes, const char *label) {
    metal::MetalBuffer b = backend.allocateBuffer(bytes, metal::BufferStorage::Shared, label);
    std::memcpy(b.contents(), data, bytes);
    return b;
  };
  const auto empty = [&](size_t bytes, const char *label) {
    return backend.allocateBuffer(bytes, metal::BufferStorage::Shared, label);
  };
  metal::MetalBuffer extentB = backend.allocateBuffer(extent.size(), metal::BufferStorage::Shared,
                                                      "vulkan-sparse-q8", metal::BufferReach::Addressed);
  std::memcpy(extentB.contents(), extent.data(), extent.size());
  if (extentB.gpuAddress() & SPLASH_KV_PAGE_INDEX_MASK)
    throw metal::MetalBackendError("vulkan-sparse-q8 extent address is not page-index aligned");
  std::vector<uint64_t> pageTable(pageEntries);
  for (uint32_t i = 0; i < pageEntries; ++i) pageTable[i] = splash_kv_page_entry(extentB.gpuAddress(), i);
  const uint32_t zeros[8] = {};
  metal::MetalBuffer maskB = buffer(mask.data(), mask.size() * 4, "vulkan-sparse-q8"),
                     listsB = empty(Stride * tiles * 4, "vulkan-sparse-q8"),
                     countsB = empty(tiles * 4, "vulkan-sparse-q8"),
                     layB = buffer(layout.data(), layout.size() * 4, "vulkan-sparse-q8"),
                     qB = buffer(queries.data(), queries.size() * 2, "vulkan-sparse-q8"),
                     packB = buffer(packed.data(), packed.size() * 2, "vulkan-sparse-q8"),
                     ptB = buffer(pageTable.data(), pageTable.size() * 8, "vulkan-sparse-q8"),
                     zeroB = buffer(zeros, sizeof(zeros), "vulkan-sparse-q8"),
                     hidB = empty(size_t(rows) * OutW * 2, "vulkan-sparse-q8"),
                     partB = empty(size_t(slots) * M * HeadDim * 4, "vulkan-sparse-q8"),
                     statB = empty(size_t(slots) * M * 2 * 4, "vulkan-sparse-q8");
  const metal::MetalBuffer reached[] = {extentB};
  backend.setTableReach(ptB, reached);
  metal::ComputeDispatch lists, split, reduce;
  lists.pipelineName = "attention_block_lists";
  lists.buffers = {{.index = 0, .buffer = maskB}, {.index = 1, .buffer = listsB},
                   {.index = 2, .buffer = countsB}, {.index = 3, .buffer = layB}};
  lists.bytes = {{.index = 4, .data = blParams, .sizeBytes = sizeof(blParams)}};
  lists.threadgroups = metal::DispatchSize{tiles, 1, 1};
  lists.threadsPerThreadgroup = metal::DispatchSize{256, 1, 1};
  split.pipelineName = "attention_q8_sparse_kv2_g8_vt";
  split.buffers = {{.index = 0, .buffer = qB},      {.index = 1, .buffer = partB},
                   {.index = 2, .buffer = statB},   {.index = 3, .buffer = ptB},
                   {.index = 4, .buffer = ptB},     {.index = 5, .buffer = ptB},
                   {.index = 6, .buffer = ptB},     {.index = 7, .buffer = ptB},
                   {.index = 8, .buffer = ptB},     {.index = 9, .buffer = ptB},
                   {.index = 10, .buffer = ptB},    {.index = 11, .buffer = zeroB},
                   {.index = 12, .buffer = layB},   {.index = 13, .buffer = listsB},
                   {.index = 14, .buffer = countsB}, {.index = 15, .buffer = zeroB}};
  split.bytes = {{.index = 16, .data = params, .sizeBytes = sizeof(params)}};
  split.threadgroups = metal::DispatchSize{splits * Heads, tiles, 1};
  split.threadsPerThreadgroup = metal::DispatchSize{256, 1, 1};
  reduce.pipelineName = "attention_sparse_reduce_kv2_g8_vt";
  reduce.buffers = {{.index = 0, .buffer = partB},  {.index = 1, .buffer = statB},
                    {.index = 2, .buffer = packB},  {.index = 3, .buffer = hidB},
                    {.index = 4, .buffer = zeroB},  {.index = 5, .buffer = zeroB},
                    {.index = 6, .buffer = layB},   {.index = 7, .buffer = countsB}};
  reduce.bytes = {{.index = 8, .data = params, .sizeBytes = sizeof(params)}};
  reduce.threadgroups = metal::DispatchSize{Heads, M, tiles};
  reduce.threadsPerThreadgroup = metal::DispatchSize{256, 1, 1};
  const metal::ComputeDispatch dispatches[] = {lists, split, reduce};
  const metal::CommandTiming timing =
      backend.submitCommandAsync(metal::Command{std::span<const metal::ComputeDispatch>(dispatches),
                                                std::span<const metal::EventStep>()})
          .wait();

  const uint32_t *devCounts = static_cast<const uint32_t *>(countsB.contents());
  const uint16_t *devHidden = static_cast<const uint16_t *>(hidB.contents());
  if (devCounts[0] != refList.size())
    throw metal::MetalBackendError("vulkan-sparse-q8 list count " + std::to_string(devCounts[0]) +
                                   " != " + std::to_string(refList.size()));
  double worst = 0, largest = 0;
  for (size_t i = 0; i < reference.size(); ++i) {
    worst = std::max(worst, double(std::fabs(u16f(devHidden[i]) - reference[i])));
    largest = std::max(largest, double(std::fabs(reference[i])));
  }
  // Three bf16 roundings (the value-scaled probability, the output, the
  // gate), 2^-8 relative each: 1.07% seen at one attended token.
  if (worst > 0.02 * largest + 1e-3)
    throw metal::MetalBackendError("vulkan-sparse-q8 worst error " + std::to_string(worst) +
                                   " of values up to " + std::to_string(largest));
  std::printf("vulkan-sparse-q8: %u rows at %u, %u blocks listed, %u splits, worst error %.4f "
              "of values up to %.3f verified (%.3f ms on %s)\n",
              rows, committed, unsigned(refList.size()), splits, worst, largest,
              timing.wallSeconds * 1000.0, backend.capabilities().deviceName.c_str());
  return 0;
}

// A submit-rate check: the production module's attention_block_lists, one
// group, submitted and waited for COUNT times in a row (SPLASH_VULKAN_STEP
// runs a warmup as thousands of such one-dispatch commands; jw16's Borealis
// raised a GPU timeout after 4533 and 6075 of them on 2026-12-06).
// The draft tree pair of a decode cycle (decode/sampling.metal's
// draft_select_tree, then draft_verify_rows), one greedy lane over a
// synthetic lattice: candidate i of every position scores -i/2 with no edges,
// no host chain, depth 15, four children. The tree's rows must be 1..16 with
// parents before them, and the verify rows must lay them out and end; run 9
// on the 16-inch M1 Max hung on the dispatch after draft_select_tree.
int checkVulkanTree(int argc, char **argv) {
  if (argc != 3) throw engine::UsageError("vulkan-tree takes the production SPIR-V module");
  constexpr uint32_t Positions = 7, Candidates = 16, Shards = 32, Rows = 16, Children = 4, Lanes = 8;
  std::vector<uint32_t> candidates(Positions * Candidates);
  std::vector<float> unary(Positions * Candidates);
  for (uint32_t p = 0; p < Positions; ++p)
    for (uint32_t i = 0; i < Candidates; ++i) {
      candidates[p * Candidates + i] = 1000 + p * 100 + i;
      unary[p * Candidates + i] = -0.5f * float(i);
    }
  std::vector<float> partials(size_t(Positions) * Shards * Candidates + size_t(Positions) * Candidates * Candidates, 0.0f);
  std::vector<uint32_t> chainTokens(Rows - 1, 0xffffffffu);
  std::vector<float> chainRates((Rows - 1) * 4, 0.0f);
  DraftTreeParams tree{};
  tree.anchor[0] = 5;
  tree.depth[0] = 15;
  tree.children[0] = Children;
  tree.lanes = 1;
  for (uint32_t &stop : tree.stop_tokens) stop = 0xffffffffu;
  tree.slope[0] = 1.0f;
  const VerifyRowsParams verify{.lanes = 1, .rows = Rows, .lane_cap = Rows, .floor = 0.0f};
  metal::MetalBackend backend(argv[2], metal::kResidencyKeepAliveSeconds, 30.0);
  const auto buffer = [&](const void *data, size_t bytes) {
    metal::MetalBuffer b = backend.allocateBuffer(bytes, metal::BufferStorage::Shared, "vulkan-tree");
    std::memcpy(b.contents(), data, bytes);
    return b;
  };
  const auto empty = [&](size_t bytes) {
    metal::MetalBuffer b = backend.allocateBuffer(bytes, metal::BufferStorage::Shared, "vulkan-tree");
    std::memset(b.contents(), 0xee, bytes);
    return b;
  };
  metal::MetalBuffer candB = buffer(candidates.data(), candidates.size() * 4), unaryB = buffer(unary.data(), unary.size() * 4),
                     partB = buffer(partials.data(), partials.size() * 4),
                     chainB = buffer(chainTokens.data(), chainTokens.size() * 4),
                     ratesB = buffer(chainRates.data(), chainRates.size() * 4), tokensB = empty(Rows * 4),
                     treesB = empty(Rows * 8), scoresB = empty(Rows * 8), sizesB = empty(Lanes * 4),
                     drawsB = empty(Rows * Children), nextB = empty(Rows * Candidates * 4), capsB = empty(Rows * 4),
                     inputB = empty(Rows * 4), rowsB = empty(Rows * 8), laneRowsB = empty(Lanes * 8),
                     sourcesB = empty(Rows * 4);
  metal::ComputeDispatch select, rows;
  select.pipelineName = "draft_select_tree";
  select.buffers = {{.index = 0, .buffer = candB},   {.index = 1, .buffer = unaryB}, {.index = 2, .buffer = partB},
                    {.index = 3, .buffer = chainB},  {.index = 4, .buffer = ratesB}, {.index = 5, .buffer = tokensB},
                    {.index = 6, .buffer = treesB},  {.index = 7, .buffer = scoresB}, {.index = 8, .buffer = sizesB},
                    {.index = 9, .buffer = drawsB},  {.index = 10, .buffer = nextB}, {.index = 11, .buffer = capsB}};
  select.bytes = {{.index = 12, .data = &tree, .sizeBytes = sizeof(tree)}};
  select.threadgroups = metal::DispatchSize{1, 1, 1};
  select.threadsPerThreadgroup = metal::DispatchSize{Positions * Candidates, 1, 1};
  rows.pipelineName = "draft_verify_rows";
  rows.buffers = {{.index = 0, .buffer = tokensB}, {.index = 1, .buffer = treesB}, {.index = 2, .buffer = scoresB},
                  {.index = 3, .buffer = sizesB},  {.index = 4, .buffer = inputB}, {.index = 5, .buffer = rowsB},
                  {.index = 6, .buffer = laneRowsB}, {.index = 7, .buffer = sourcesB}};
  rows.bytes = {{.index = 8, .data = &verify, .sizeBytes = sizeof(verify)}};
  rows.threadgroups = metal::DispatchSize{1, 1, 1};
  rows.threadsPerThreadgroup = metal::DispatchSize{SPLASH_VERIFY_ROWS_THREADS, 1, 1};
  const metal::CommandTiming first = backend.submitCommandAsync(std::span<const metal::ComputeDispatch>(&select, 1)).wait();
  const uint32_t *sizes = static_cast<const uint32_t *>(sizesB.contents());
  const uint32_t *tokens = static_cast<const uint32_t *>(tokensB.contents());
  const uint32_t *trees = static_cast<const uint32_t *>(treesB.contents());
  const float *scores = static_cast<const float *>(scoresB.contents());
  std::printf("vulkan-tree: lane 0 made %u rows in %.3f ms\n", sizes[0], first.wallSeconds * 1000.0);
  if (sizes[0] < 1 || sizes[0] > Rows) throw metal::MetalBackendError("vulkan-tree: sizes[0] out of 1..16");
  for (uint32_t r = 0; r < sizes[0]; ++r) {
    const uint32_t ancestors = trees[2 * r], parent = trees[2 * r + 1] & 0xffffu, depth = trees[2 * r + 1] >> 16;
    std::printf("  row %2u token %5u ancestors %04x parent %5u depth %2u q %.3f estimate %.3f\n", r, tokens[r], ancestors,
                parent, depth, scores[2 * r], scores[2 * r + 1]);
    if (r == 0 ? (parent != SPLASH_TREE_ROOT || tokens[0] != 5 || ancestors != 1 || depth != 0)
               : (parent >= r || !(ancestors & (1u << r)) || ancestors != ((trees[2 * parent]) | (1u << r)) ||
                  depth != (trees[2 * parent + 1] >> 16) + 1))
      throw metal::MetalBackendError("vulkan-tree: row " + std::to_string(r) + " is not a tree row");
  }
  const metal::CommandTiming second = backend.submitCommandAsync(std::span<const metal::ComputeDispatch>(&rows, 1)).wait();
  const uint32_t *laneRows = static_cast<const uint32_t *>(laneRowsB.contents());
  const uint32_t *input = static_cast<const uint32_t *>(inputB.contents());
  const uint32_t *sources = static_cast<const uint32_t *>(sourcesB.contents());
  std::printf("vulkan-tree: verify rows laid out lane 0 at %u with %u rows in %.3f ms; tokens", laneRows[0], laneRows[1],
              second.wallSeconds * 1000.0);
  for (uint32_t r = 0; r < Rows; ++r) std::printf(" %u/%u", input[r], sources[r]);
  std::printf("\n");
  if (laneRows[0] != 0 || laneRows[1] != sizes[0] || input[0] != 5)
    throw metal::MetalBackendError("vulkan-tree: the verify rows do not hold the tree");
  return 0;
}

// The narrow expert pass in isolation: the production module's
// moe_expert_gguf_m8_gate_up at a warmup row class's shape (25 rows of 9
// routes, 81 live tiles of 1 to 5 rows under a 139-tile cap, af4g64 routed
// planes of one chunk through the address table, af8g128 shared planes
// bound), dispatched COUNT times. On the 16-inch M1 Max this dispatch wedged
// the GPU at random in 6 of 7 warmups of 2026-12-06 with sane inputs.
int checkVulkanMoeM8(int argc, char **argv) {
  if (argc < 3 || argc > 6)
    throw engine::UsageError("vulkan-moe-m8 takes the production SPIR-V module and optional COUNT [ROWS]");
  const uint32_t count = argc > 3 ? std::stoul(argv[3]) : 300;
  const uint32_t rows = argc > 4 ? std::stoul(argv[4]) : 25;
  constexpr uint32_t K = 2048, N = 512, Experts = 256, Routes = 9, Cap = 256, Groups = K / 32;
  constexpr uint32_t RoutedFormat = 26, SharedFormat = 36; // af4g64, af8g128 (GGUF_FMT_* ids)
  constexpr uint64_t RoutedPlane0 = uint64_t(Experts) * N * Groups * 16, RoutedMeta = uint64_t(Experts) * N * (Groups / 2) * 4;
  constexpr uint64_t SharedPlane0 = uint64_t(N) * Groups * 32, SharedMeta = uint64_t(N) * (Groups / 4) * 4;
  if (!rows || rows * Routes > Cap) throw engine::UsageError("vulkan-moe-m8 takes 1 to 28 rows");
  const uint32_t routes = rows * Routes;
  // Tiles as the grouping writes them for rows of differing routing: each
  // route its own tile of 1 row but every fifth expert, which takes up to
  // 5; the shared expert (id Experts) last, every row in tiles of 8.
  std::vector<uint32_t> tiles(Cap * 3, 0xeeeeeeeeu);
  uint32_t t = 0, first = 0;
  for (uint32_t r = 0; r < routes - rows;) {
    const uint32_t expert = 1 + (t * 37) % (Experts - 1);
    const uint32_t n = expert % 5 == 0 ? std::min<uint32_t>(5, routes - rows - r) : 1;
    tiles[3 * t] = expert;
    tiles[3 * t + 1] = n;
    tiles[3 * t + 2] = first;
    first += n;
    r += n;
    ++t;
  }
  for (uint32_t r = 0; r < rows; r += 8, ++t) {
    tiles[3 * t] = Experts;
    tiles[3 * t + 1] = std::min<uint32_t>(8, rows - r);
    tiles[3 * t + 2] = first + r;
  }
  const uint32_t live = argc > 5 ? std::min<uint32_t>(t, std::stoul(argv[5])) : t;
  uint32_t tileCount[20] = {live, live, 16, live, 1, 32, live, 1, 16, live, 1, 32, live, 1, 16, 0, 1, 32, 0, 1};
  if (std::getenv("SPLASH_MOE_M8_TILES"))
    for (uint32_t i = 0; i < live; ++i)
      std::printf("tile %u: expert %u rows %u first_row %u\n", i, tiles[3 * i], tiles[3 * i + 1], tiles[3 * i + 2]);
  std::vector<uint32_t> slots(Experts);
  for (uint32_t e = 0; e < Experts; ++e) slots[e] = e;
  std::vector<float> scales(3 * Experts, 1.0f);
  std::vector<uint32_t> routesBuf(Cap);
  for (uint32_t r = 0; r < Cap; ++r) routesBuf[r] = r;
  const auto bits = [](float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
  };
  std::vector<uint16_t> input(size_t(Cap) * K);
  for (size_t i = 0; i < input.size(); ++i) input[i] = bits(float(int(i * 7 + 3) % 97 - 48) / 64.0f);
  const uint32_t params[12] = {K, N, Experts, RoutedFormat, SharedFormat, RoutedFormat, SharedFormat,
                               Experts, Experts, 0, 0, Routes};
  metal::MetalBackend backend(argv[2], metal::kResidencyKeepAliveSeconds, 600.0);
  const auto buffer = [&](const void *data, size_t bytes) {
    metal::MetalBuffer b = backend.allocateBuffer(bytes, metal::BufferStorage::Shared, "vulkan-moe-m8");
    std::memcpy(b.contents(), data, bytes);
    return b;
  };
  const auto filled = [&](size_t bytes, metal::BufferReach reach) {
    metal::MetalBuffer b = backend.allocateBuffer(bytes, metal::BufferStorage::Shared, "vulkan-moe-m8", reach);
    auto *words = static_cast<uint32_t *>(b.contents());
    for (size_t i = 0; i < bytes / 4; ++i) words[i] = 0x3c003c00u ^ uint32_t(i * 2654435761u);
    return b;
  };
  metal::MetalBuffer inputB = buffer(input.data(), input.size() * 2), tilesB = buffer(tiles.data(), tiles.size() * 4),
                     countB = buffer(tileCount, sizeof(tileCount)),
                     gsw0 = filled(SharedPlane0, metal::BufferReach::Bound),
                     gsmeta = filled(SharedMeta, metal::BufferReach::Bound),
                     usw0 = filled(SharedPlane0, metal::BufferReach::Bound),
                     usmeta = filled(SharedMeta, metal::BufferReach::Bound),
                     outputB = backend.allocateBuffer(size_t(Cap) * N * 2, metal::BufferStorage::Shared, "vulkan-moe-m8"),
                     slotsB = buffer(slots.data(), slots.size() * 4), scalesB = buffer(scales.data(), scales.size() * 4),
                     routesB = buffer(routesBuf.data(), routesBuf.size() * 4),
                     plane0 = filled(RoutedPlane0, metal::BufferReach::Addressed),
                     meta = filled(RoutedMeta, metal::BufferReach::Addressed);
  // Neither format has a plane1: its entry names the meta region.
  // SPLASH_MOE_M8_BALLAST_GB: that many 1 GiB Addressed buffers named as
  // further chunks, which no slot reaches: the serve's GPU VM holds ~28 GB
  // of expert planes the warmup's wedges may need.
  const auto chunks = std::make_shared<std::vector<metal::MetalBuffer>>(
      std::vector<metal::MetalBuffer>{plane0, meta, meta, plane0, meta, meta, plane0, meta, meta});
  const char *ballastEnv = std::getenv("SPLASH_MOE_M8_BALLAST_GB");
  for (uint32_t g = ballastEnv ? std::stoul(ballastEnv) : 0; g; --g) {
    const metal::MetalBuffer ballast = filled(uint64_t{1} << 30, metal::BufferReach::Addressed);
    for (uint32_t i = 0; i < MOE_EXPERT_CHUNK_ADDRESSES; ++i) chunks->push_back(ballast);
  }
  metal::ComputeDispatch gateUp;
  gateUp.pipelineName = "moe_expert_gguf_m8_gate_up";
  gateUp.buffers = {{.index = 0, .buffer = inputB}, {.index = 1, .buffer = tilesB}, {.index = 2, .buffer = countB},
                    {.index = 3, .buffer = gsw0},   {.index = 4, .buffer = gsmeta}, {.index = 5, .buffer = gsmeta},
                    {.index = 6, .buffer = usw0},   {.index = 7, .buffer = usmeta}, {.index = 8, .buffer = usmeta},
                    {.index = 9, .buffer = outputB}, {.index = 10, .buffer = slotsB}, {.index = 11, .buffer = scalesB},
                    {.index = 12, .buffer = routesB}};
  gateUp.bytes = {{.index = 13, .data = params, .sizeBytes = sizeof(params)}};
  gateUp.addresses = {.index = 14, .buffers = chunks, .writes = false};
  gateUp.constants = {RoutedFormat, SharedFormat, RoutedFormat, SharedFormat};
  gateUp.threadgroups = metal::DispatchSize{N / GGUF_STAGED_COLUMNS, Cap, 1};
  gateUp.threadsPerThreadgroup = metal::DispatchSize{GGUF_STAGED_THREADS, 1, 1};
  // SPLASH_MOE_M8_GROUP=1: the production moe_group_routes and
  // moe_gather_rows run before every gate_up, each its own command as
  // SPLASH_VULKAN_STEP submits them, on routes the grouping sorts itself:
  // every warmup wedge was the gate_up right after one of those two.
  const bool group = std::getenv("SPLASH_MOE_M8_GROUP") != nullptr;
  const uint32_t topK = Routes - 1;
  std::vector<uint32_t> selected(routes);
  for (uint32_t r = 0, seed = 12345; r < routes; ++r) {
    seed = seed * 1664525u + 1013904223u;
    selected[r] = r % Routes < topK ? 1 + (seed >> 8) % (Experts - 1) : Experts;
  }
  metal::MetalBuffer selectedB = buffer(selected.data(), selected.size() * 4),
                     routeRowsB = backend.allocateBuffer(routes * 4, metal::BufferStorage::Shared, "vulkan-moe-m8"),
                     expertSlotsB = backend.allocateBuffer(Experts * 4, metal::BufferStorage::Shared, "vulkan-moe-m8"),
                     groupedB = backend.allocateBuffer(size_t(routes + 7) * K * 2, metal::BufferStorage::Shared,
                                                       "vulkan-moe-m8");
  const uint32_t groupParams[8] = {rows, topK, 8, Experts, N / GGUF_STAGED_COLUMNS, K / GGUF_STAGED_COLUMNS, 0, 0};
  const uint32_t gatherParams[2] = {K, Routes};
  metal::ComputeDispatch grouping, gather;
  grouping.pipelineName = "moe_group_routes";
  grouping.buffers = {{.index = 0, .buffer = selectedB}, {.index = 1, .buffer = tilesB}, {.index = 2, .buffer = countB},
                      {.index = 3, .buffer = routesB},   {.index = 4, .buffer = routeRowsB}, {.index = 5, .buffer = slotsB},
                      {.index = 6, .buffer = expertSlotsB}};
  grouping.bytes = {{.index = 7, .data = groupParams, .sizeBytes = sizeof(groupParams)}};
  grouping.threadgroups = metal::DispatchSize{1, 1, 1};
  grouping.threadsPerThreadgroup = metal::DispatchSize{256, 1, 1};
  gather.pipelineName = "moe_gather_rows";
  gather.buffers = {{.index = 0, .buffer = inputB}, {.index = 1, .buffer = routesB}, {.index = 2, .buffer = tilesB},
                    {.index = 3, .buffer = countB}, {.index = 4, .buffer = groupedB}};
  gather.bytes = {{.index = 5, .data = gatherParams, .sizeBytes = sizeof(gatherParams)}};
  // The production tile cap: a tile a routed route at worst, the shared rows in eights.
  const uint32_t cap = rows * topK + (rows + 7) / 8;
  gather.threadgroups = metal::DispatchSize{cap, K / 256, 1};
  gather.threadsPerThreadgroup = metal::DispatchSize{256, 1, 1};
  if (group) {
    gateUp.buffers[0].buffer = groupedB;
    gateUp.threadgroups = metal::DispatchSize{N / GGUF_STAGED_COLUMNS, cap, 1};
  }
  // SPLASH_MOE_M8_GAP_MS: the GPU idles that long between dispatches (the
  // warmup's wedges followed the host's gap after a 0.15 ms gather).
  const char *gapEnv = std::getenv("SPLASH_MOE_M8_GAP_MS");
  const uint32_t gapMs = gapEnv ? std::stoul(gapEnv) : 0;
  const auto started = AwakeClock::now();
  double longest = 0;
  const auto run = [&](const metal::ComputeDispatch &dispatch) {
    return backend.submitCommandAsync(std::span<const metal::ComputeDispatch>(&dispatch, 1)).wait();
  };
  for (uint32_t i = 1; i <= count; ++i) {
    if (gapMs) std::this_thread::sleep_for(std::chrono::milliseconds(gapMs));
    if (group) {
      run(grouping);
      run(gather);
    }
    const metal::CommandTiming timing = run(gateUp);
    longest = std::max(longest, timing.wallSeconds * 1000.0);
    if (i % 50 == 0 || i == count)
      std::printf("vulkan-moe-m8: %u dispatches of %u live tiles (%u rows) in %.1f s, longest %.1f ms (%s)\n", i, live,
                  rows, millisecondsSince(started) / 1000.0, longest, backend.capabilities().deviceName.c_str());
  }
  const uint16_t *out = static_cast<const uint16_t *>(outputB.contents());
  std::printf("vulkan-moe-m8: output[0..3] %04x %04x %04x %04x\n", out[0], out[1], out[2], out[3]);
  if (group) {
    const auto *counted = static_cast<const uint32_t *>(countB.contents());
    std::printf("vulkan-moe-m8: the grouping wrote %u tiles (%u resident) of a %u-tile cap\n", counted[0], counted[1], cap);
  }
  return 0;
}

int checkVulkanSubmits(int argc, char **argv) {
  if (argc < 3 || argc > 4)
    throw engine::UsageError("vulkan-submits takes the production SPIR-V module and optional COUNT");
  const uint32_t count = argc > 3 ? std::stoul(argv[3]) : 8000;
  constexpr uint32_t rows = 8, MaskWords = 1, Stride = 64;
  std::vector<uint32_t> mask(rows * MaskWords, 7u), layout = {0, rows};
  uint32_t blParams[37] = {8, MaskWords, Stride, 1, rows, 0, rows, 96, 0};
  metal::MetalBackend backend(argv[2], metal::kResidencyKeepAliveSeconds, 30.0);
  const auto buffer = [&](const void *data, size_t bytes) {
    metal::MetalBuffer b = backend.allocateBuffer(bytes, metal::BufferStorage::Shared, "vulkan-submits");
    std::memcpy(b.contents(), data, bytes);
    return b;
  };
  metal::MetalBuffer maskB = buffer(mask.data(), mask.size() * 4),
                     listsB = backend.allocateBuffer(Stride * 4, metal::BufferStorage::Shared, "vulkan-submits"),
                     countsB = backend.allocateBuffer(4, metal::BufferStorage::Shared, "vulkan-submits"),
                     layB = buffer(layout.data(), layout.size() * 4);
  metal::ComputeDispatch lists;
  lists.pipelineName = "attention_block_lists";
  lists.buffers = {{.index = 0, .buffer = maskB}, {.index = 1, .buffer = listsB},
                   {.index = 2, .buffer = countsB}, {.index = 3, .buffer = layB}};
  lists.bytes = {{.index = 4, .data = blParams, .sizeBytes = sizeof(blParams)}};
  lists.threadgroups = metal::DispatchSize{1, 1, 1};
  lists.threadsPerThreadgroup = metal::DispatchSize{256, 1, 1};
  const auto started = AwakeClock::now();
  for (uint32_t i = 1; i <= count; ++i) {
    (void)backend.submitCommandAsync(std::span<const metal::ComputeDispatch>(&lists, 1)).wait();
    if (i % 1000 == 0 || i == count)
      std::printf("vulkan-submits: %u submits in %.1f s (%s)\n", i, millisecondsSince(started) / 1000.0,
                  backend.capabilities().deviceName.c_str());
  }
  return 0;
}

// The block indexer's Linux check (kernels/bi_*.comp, block_indexer.metal's
// five prompt-path entries): a sequence from a mid-block first_position over
// ROWS rows — project the query/key heads, pool the blocks the step
// completes into the index plane, shift the open block's pending keys, score
// every row's complete blocks and radix-select each row's bitmap — each
// stage verified against the host's reference.
int checkVulkanIndexer(int argc, char **argv) {
  if (argc < 3 || argc > 6)
    throw engine::UsageError(
        "vulkan-indexer takes the linked SPIR-V module and optional FIRST ROWS TOP_BLOCKS");
  const uint32_t first = argc > 3 ? std::stoul(argv[3]) : 6;
  const uint32_t rows = argc > 4 ? std::stoul(argv[4]) : 120;
  const uint32_t topBlocks = argc > 5 ? std::stoul(argv[5]) : 3;
  constexpr uint32_t Dim = 128, Heads = 4, Block = 4, Pending = 3, Pairs = 32,
                     PageBlocks = 8, ScoreRows = 8, ScoreBlocks = 32;
  const uint32_t end = first + rows;
  if (!rows || end / Block > 31)
    throw engine::UsageError("vulkan-indexer takes first + rows to complete at most 31 blocks");
  const uint32_t blocks = end / Block; // complete block count (index holds them all)
  const uint32_t open0 = first / Block * Block;
  const uint32_t records = blocks - open0 / Block; // blocks this step completes
  const uint32_t pages = (blocks + PageBlocks - 1) / PageBlocks;
  const uint32_t scoreStride = 64, maskWords = 4, indexOffset = 512;
  const auto bits = [](float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
  };
  const auto u16f = [](uint16_t h) {
    uint32_t u = uint32_t(h) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
  };
  const auto value = [](uint32_t i) { return float(int(i * 13 + 5) % 83 - 41) / 64.0f; };
  // Source heads: query [row][head][dim], key [row][dim], both fp32; the
  // norms fp32 [dim]; the inverse frequencies fp32 [pairs]; the rows' RoPE
  // tables fp32 [row][pairs] of cos/sin at position first + row.
  std::vector<float> queryF(size_t(rows) * Heads * Dim), keyF(size_t(rows) * Dim),
      qnorm(Dim), knorm(Dim), invFreq(Pairs), ropeCos(size_t(rows) * Pairs),
      ropeSin(size_t(rows) * Pairs);
  for (size_t i = 0; i < queryF.size(); ++i) queryF[i] = value(uint32_t(i) + 100);
  for (size_t i = 0; i < keyF.size(); ++i) keyF[i] = value(uint32_t(i) + 30000);
  for (uint32_t d = 0; d < Dim; ++d) {
    qnorm[d] = 0.5f + 0.5f * value(d + 60000);
    knorm[d] = 0.5f + 0.5f * value(d + 70000);
  }
  for (uint32_t i = 0; i < Pairs; ++i)
    invFreq[i] = std::exp(-float(i) * 0.05f) * 0.1f;
  for (uint32_t r = 0; r < rows; ++r)
    for (uint32_t i = 0; i < Pairs; ++i) {
      const float angle = float(first + r) * invFreq[i];
      ropeCos[size_t(r) * Pairs + i] = std::cos(angle);
      ropeSin[size_t(r) * Pairs + i] = std::sin(angle);
    }
  // The open block's pending keys before the step (its tokens before first).
  std::vector<uint16_t> pendingIn(Pending * Dim);
  for (uint32_t i = 0; i < Pending * Dim; ++i)
    pendingIn[i] = uint16_t(bits(value(i + 80000 + open0)));
  // The step's block records: blocks open0/Block..blocks-1, positions and
  // three-axis RoPE positions of their first tokens.
  std::vector<uint32_t> blockRecords(size_t(records) * 4);
  for (uint32_t i = 0; i < records; ++i) {
    const uint32_t pos = (open0 / Block + i) * Block;
    blockRecords[i * 4 + 0] = pos;
    blockRecords[i * 4 + 1] = pos;
    blockRecords[i * 4 + 2] = pos % 97;
    blockRecords[i * 4 + 3] = pos % 89;
  }
  std::vector<uint64_t> indexTable(pages);
  for (uint32_t i = 0; i < pages; ++i) indexTable[i] = i;
  // The index plane: index_offset bytes then one block's key per slot. Block
  // 0 predates the step; the rest arrive from the pool.
  std::vector<uint16_t> indexPlane(indexOffset / 2 + size_t(pages) * PageBlocks * Dim,
                                   uint16_t(0));
  for (uint32_t d = 0; d < Dim; ++d)
    indexPlane[indexOffset / 2 + d] = uint16_t(bits(value(d + 90000)));
  std::vector<uint32_t> layout = {0, rows};

  // ---------------- host reference ----------------
  const float rmsEps = 1e-6f;
  const auto rotate = [&](float (&v)[Dim], uint32_t base, const float *cs, const float *sn) {
    for (uint32_t i = 0; i < Pairs; ++i) {
      const float a = v[i], b = v[i + Pairs];
      v[i] = a * cs[base + i] - b * sn[base + i];
      v[i + Pairs] = b * cs[base + i] + a * sn[base + i];
    }
  };
  // project: queries[r][h][d], keys[r][d] as bf16 codes.
  std::vector<uint16_t> refQueries(size_t(rows) * Heads * Dim), refKeys(size_t(rows) * Dim);
  for (uint32_t r = 0; r < rows; ++r) {
    for (uint32_t h = 0; h < Heads; ++h) {
      float ssq = 0.0f;
      for (uint32_t d = 0; d < Dim; ++d)
        ssq += queryF[(size_t(r) * Heads + h) * Dim + d] * queryF[(size_t(r) * Heads + h) * Dim + d];
      const float scale = 1.0f / std::sqrt(ssq / Dim + rmsEps);
      float v[Dim];
      for (uint32_t d = 0; d < Dim; ++d)
        v[d] = queryF[(size_t(r) * Heads + h) * Dim + d] * scale * qnorm[d];
      rotate(v, r * Pairs, ropeCos.data(), ropeSin.data());
      for (uint32_t d = 0; d < Dim; ++d)
        refQueries[(size_t(r) * Heads + h) * Dim + d] = uint16_t(bits(v[d]));
    }
    for (uint32_t d = 0; d < Dim; ++d)
      refKeys[size_t(r) * Dim + d] = uint16_t(bits(keyF[size_t(r) * Dim + d]));
  }
  // pending: the open block after the rows, slots from their keys or the
  // step's incoming pending keys.
  const uint32_t openEnd = end / Block * Block;
  std::vector<uint16_t> refPending(Pending * Dim, uint16_t(0));
  for (uint32_t s = 0; s < Pending; ++s) {
    const uint32_t pos = openEnd + s;
    if (pos >= end) continue;
    for (uint32_t d = 0; d < Dim; ++d)
      refPending[s * Dim + d] = pos >= first ? refKeys[(size_t(pos - first)) * Dim + d]
                                             : pendingIn[s * Dim + d];
  }
  // pool: each record's pooled key into the plane at its block's slot.
  std::vector<uint16_t> refPlane = indexPlane;
  for (uint32_t i = 0; i < records; ++i) {
    const uint32_t pos = blockRecords[i * 4];
    float v[Dim];
    for (uint32_t d = 0; d < Dim; ++d) {
      float sum = 0.0f;
      for (uint32_t t = 0; t < Block; ++t) {
        const uint32_t p = pos + t;
        sum += p >= first ? u16f(refKeys[(size_t(p - first)) * Dim + d])
                          : u16f(pendingIn[t * Dim + d]);
      }
      v[d] = sum / float(Block);
    }
    float ssq = 0.0f;
    for (uint32_t d = 0; d < Dim; ++d) ssq += v[d] * v[d];
    const float scale = 1.0f / std::sqrt(ssq / Dim + rmsEps);
    float cs[Pairs], sn[Pairs];
    for (uint32_t i2 = 0; i2 < Pairs; ++i2) {
      const float angle = float(blockRecords[i * 4 + 1 + i2 % 3]) * invFreq[i2];
      cs[i2] = std::cos(angle);
      sn[i2] = std::sin(angle);
    }
    for (uint32_t d = 0; d < Dim; ++d) v[d] *= scale * knorm[d];
    for (uint32_t i2 = 0; i2 < Pairs; ++i2) {
      const float a = v[i2], b = v[i2 + Pairs];
      v[i2] = a * cs[i2] - b * sn[i2];
      v[i2 + Pairs] = b * cs[i2] + a * sn[i2];
    }
    const uint32_t blk = pos / Block, page = uint32_t(indexTable[blk / PageBlocks] & 0x3fff);
    for (uint32_t d = 0; d < Dim; ++d)
      refPlane[indexOffset / 2 + (size_t(page) * PageBlocks + blk % PageBlocks) * Dim + d] =
          uint16_t(bits(v[d]));
  }
  // score: rows' relu-summed head dots over sqrt(dim) for the tile's blocks.
  std::vector<float> refScores(size_t(rows) * scoreStride, 0.0f);
  const auto planeKey = [&](uint32_t blk, uint32_t d) {
    const uint32_t page = uint32_t(indexTable[blk / PageBlocks] & 0x3fff);
    return u16f(refPlane[indexOffset / 2 + (size_t(page) * PageBlocks + blk % PageBlocks) * Dim + d]);
  };
  for (uint32_t tile = 0; tile < (rows + ScoreRows - 1) / ScoreRows; ++tile) {
    const uint32_t row0 = tile * ScoreRows, last = std::min(rows, row0 + ScoreRows);
    const uint32_t complete = (first + 0 + last) / Block;
    if (complete <= topBlocks) continue;
    for (uint32_t r = row0; r < last; ++r)
      for (uint32_t b = 0; b < complete; ++b) {
        float score = 0.0f;
        for (uint32_t h = 0; h < Heads; ++h) {
          float dot = 0.0f;
          for (uint32_t d = 0; d < Dim; ++d)
            dot += u16f(refQueries[(size_t(r) * Heads + h) * Dim + d]) * planeKey(b, d);
          score += std::max(dot, 0.0f);
        }
        refScores[size_t(r) * scoreStride + b] = score / std::sqrt(float(Dim));
      }
  }
  // select: per row its bitmap — causal when complete <= top_blocks, else the
  // top_blocks highest scores (earliest on ties) plus the tail block.
  std::vector<uint32_t> refMask(size_t(rows) * maskWords, 0);
  for (uint32_t r = 0; r < rows; ++r) {
    const uint32_t complete = (first + 0 + r + 1) / Block;
    const uint32_t words = std::min(maskWords, (complete + 2) / 32 + 1);
    if (complete <= topBlocks) {
      for (uint32_t w = 0; w < words; ++w) {
        const uint32_t f = w * 32, e = complete + 1;
        refMask[size_t(r) * maskWords + w] =
            f >= e ? 0u : (e - f >= 32 ? 0xffffffffu : (1u << (e - f)) - 1u);
      }
      continue;
    }
    std::vector<uint32_t> order(complete);
    std::iota(order.begin(), order.end(), 0u);
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
      return refScores[size_t(r) * scoreStride + a] > refScores[size_t(r) * scoreStride + b];
    });
    for (uint32_t i = 0; i < topBlocks && i < order.size(); ++i)
      refMask[size_t(r) * maskWords + order[i] / 32] |= 1u << (order[i] % 32);
    refMask[size_t(r) * maskWords + complete / 32] |= 1u << (complete % 32);
  }

  // ---------------- dispatch ----------------
  if (getenv("SPLASH_IDX_HOST_ONLY")) return 0;
  metal::MetalBackend backend(argv[2], metal::kResidencyKeepAliveSeconds, 30.0);
  const auto buffer = [&](const void *data, size_t bytes, const char *label) {
    metal::MetalBuffer b =
        backend.allocateBuffer(bytes, metal::BufferStorage::Shared, label);
    std::memcpy(b.contents(), data, bytes);
    return b;
  };
  const auto empty = [&](size_t bytes, const char *label) {
    return backend.allocateBuffer(bytes, metal::BufferStorage::Shared, label);
  };
  metal::MetalBuffer qfB = buffer(queryF.data(), queryF.size() * 4, "vulkan-indexer"),
                       kfB = buffer(keyF.data(), keyF.size() * 4, "vulkan-indexer"),
                       qnB = buffer(qnorm.data(), qnorm.size() * 4, "vulkan-indexer"),
                       knB = buffer(knorm.data(), knorm.size() * 4, "vulkan-indexer"),
                       ifB = buffer(invFreq.data(), invFreq.size() * 4, "vulkan-indexer"),
                       rcB = buffer(ropeCos.data(), ropeCos.size() * 4, "vulkan-indexer"),
                       rsB = buffer(ropeSin.data(), ropeSin.size() * 4, "vulkan-indexer"),
                       piB = buffer(pendingIn.data(), pendingIn.size() * 2, "vulkan-indexer"),
                       blkB = buffer(blockRecords.data(), blockRecords.size() * 4, "vulkan-indexer"),
                       itB = buffer(indexTable.data(), indexTable.size() * 8, "vulkan-indexer"),
                       ipB = buffer(indexPlane.data(), indexPlane.size() * 2, "vulkan-indexer"),
                       layB = buffer(layout.data(), layout.size() * 4, "vulkan-indexer"),
                       qB = empty(size_t(rows) * Heads * Dim * 2, "vulkan-indexer"),
                       kB = empty(size_t(rows) * Dim * 2, "vulkan-indexer"),
                       poB = empty(Pending * Dim * 2, "vulkan-indexer"),
                       scB = empty(size_t(rows) * scoreStride * 4, "vulkan-indexer"),
                       mkB = empty(size_t(rows) * maskWords * 4, "vulkan-indexer");
  uint32_t projParams[4] = {1, rows, 0, 0};
  uint32_t pendParams[4] = {first, rows, 0, 0};
  uint32_t seqParams[12] = {first, rows, blocks, 0, topBlocks, maskWords,
                            scoreStride, indexOffset, 0, 0, 0, 0};
  {
    const float one = 1.0f;
    std::memcpy(&seqParams[8], &one, 4);
  }
  metal::ComputeDispatch project, pending, pool, score, select;
  project.pipelineName = "bi_project";
  project.buffers = {{.index = 0, .buffer = qfB}, {.index = 1, .buffer = kfB},
                     {.index = 2, .buffer = qnB}, {.index = 3, .buffer = rcB},
                     {.index = 4, .buffer = rsB}, {.index = 5, .buffer = qB},
                     {.index = 6, .buffer = kB},  {.index = 7, .buffer = layB}};
  project.bytes = {{.index = 8, .data = projParams, .sizeBytes = sizeof(projParams)}};
  project.threadgroups = metal::DispatchSize{rows, Heads + 1, 1};
  project.threadsPerThreadgroup = metal::DispatchSize{Dim, 1, 1};
  pending.pipelineName = "bi_pending";
  pending.buffers = {{.index = 0, .buffer = kB},
                     {.index = 1, .buffer = piB},
                     {.index = 2, .buffer = poB}};
  pending.bytes = {{.index = 3, .data = pendParams, .sizeBytes = sizeof(pendParams)}};
  pending.threadgroups = metal::DispatchSize{1, 1, 1};
  pending.threadsPerThreadgroup = metal::DispatchSize{Dim, 1, 1};
  pool.pipelineName = "bi_pool";
  pool.buffers = {{.index = 0, .buffer = blkB}, {.index = 1, .buffer = kB},
                  {.index = 2, .buffer = piB},  {.index = 3, .buffer = knB},
                  {.index = 4, .buffer = ifB},  {.index = 5, .buffer = itB},
                  {.index = 7, .buffer = ipB}};
  pool.bytes = {{.index = 6, .data = seqParams, .sizeBytes = sizeof(seqParams)}};
  pool.threadgroups = metal::DispatchSize{records, 1, 1};
  pool.threadsPerThreadgroup = metal::DispatchSize{Dim, 1, 1};
  score.pipelineName = "bi_score";
  score.buffers = {{.index = 0, .buffer = qB},  {.index = 1, .buffer = itB},
                   {.index = 2, .buffer = scB}, {.index = 4, .buffer = ipB}};
  score.bytes = {{.index = 3, .data = seqParams, .sizeBytes = sizeof(seqParams)}};
  score.threadgroups =
      metal::DispatchSize{(blocks + ScoreBlocks - 1) / ScoreBlocks,
                          (rows + ScoreRows - 1) / ScoreRows, 1};
  score.threadsPerThreadgroup = metal::DispatchSize{256, 1, 1};
  select.pipelineName = "bi_select";
  select.buffers = {{.index = 0, .buffer = scB}, {.index = 1, .buffer = mkB}};
  select.bytes = {{.index = 2, .data = seqParams, .sizeBytes = sizeof(seqParams)}};
  select.threadgroups = metal::DispatchSize{rows, 1, 1};
  select.threadsPerThreadgroup = metal::DispatchSize{1024, 1, 1};
  const metal::ComputeDispatch dispatches[] = {project, pending, pool, score, select};
  const metal::CommandTiming timing =
      backend.submitCommandAsync(
          metal::Command{std::span<const metal::ComputeDispatch>(dispatches),
                         std::span<const metal::EventStep>()})
          .wait();
  if (getenv("SPLASH_IDX_DISPATCH_ONLY")) return 0;

  // ---------------- verify ----------------
  const uint16_t *devQ = static_cast<const uint16_t *>(qB.contents());
  const uint16_t *devK = static_cast<const uint16_t *>(kB.contents());
  const uint16_t *devP = static_cast<const uint16_t *>(poB.contents());
  const uint16_t *devIp = static_cast<const uint16_t *>(ipB.contents());
  const float *devSc = static_cast<const float *>(scB.contents());
  const uint32_t *devM = static_cast<const uint32_t *>(mkB.contents());
  auto nearest = [&](const uint16_t *a, const uint16_t *b, size_t n, const char *what) {
    size_t bad = 0;
    for (size_t i = 0; i < n; ++i)
      if (std::abs(int(a[i]) - int(b[i])) > 1 && ++bad < 8)
        writeStderrLine("vulkan-indexer: " + std::string(what) + " element " +
                        std::to_string(i) + " " + std::to_string(a[i]) + " != " +
                        std::to_string(b[i]));
    if (bad) throw metal::MetalBackendError(std::string("vulkan-indexer ") + what);
  };
  nearest(devQ, refQueries.data(), refQueries.size(), "queries");
  nearest(devK, refKeys.data(), refKeys.size(), "keys");
  for (size_t i = 0; i < refPending.size(); ++i)
    if (devP[i] != refPending[i])
      throw metal::MetalBackendError("vulkan-indexer pending slot " + std::to_string(i));
  nearest(devIp, refPlane.data(), refPlane.size(), "index");
  double worst = 0;
  for (uint32_t r = 0; r < rows; ++r) {
    const uint32_t tileLast = std::min(rows, r / ScoreRows * ScoreRows + ScoreRows);
    const uint32_t complete = (first + 0 + tileLast) / Block;
    for (uint32_t b = 0; b < complete; ++b)
      worst = std::max(worst,
                       double(std::fabs(devSc[size_t(r) * scoreStride + b] -
                                        refScores[size_t(r) * scoreStride + b])));
  }
  if (worst > 0.01)
    throw metal::MetalBackendError("vulkan-indexer score worst " + std::to_string(worst));
  for (size_t i = 0; i < refMask.size(); ++i)
    if (devM[i] != refMask[i])
      throw metal::MetalBackendError("vulkan-indexer mask word " + std::to_string(i) + " " +
                                     std::to_string(devM[i]) + " != " +
                                     std::to_string(refMask[i]));
  std::printf("vulkan-indexer: %u rows at %u, %u blocks pooled, top %u, worst "
              "score error %.4f, bitmaps exact (%.3f ms on %s)\n",
              rows, first, records, topBlocks, worst, timing.wallSeconds * 1000.0,
              backend.capabilities().deviceName.c_str());
  return 0;
}

// The RMS norm's Linux check (kernels/rms_norm.comp, normalization.metal's
// norm_rms): rows of `width` bf16 values against the host's fp32 reference.
int checkVulkanRms(int argc, char **argv) {
  if (argc < 3 || argc > 5)
    throw engine::UsageError("vulkan-rms takes the SPIR-V module and optional ROWS WIDTH");
  const uint32_t rows = argc > 3 ? std::stoul(argv[3]) : 32;
  const uint32_t width = argc > 4 ? std::stoul(argv[4]) : 5120;
  if (!rows || !width) throw engine::UsageError("vulkan-rms takes nonzero sizes");
  const auto value = [](uint32_t i) { return float(int(i * 7) % 65 - 32) / 32.0f; };
  const auto half = [](float f) {
    uint32_t b;
    std::memcpy(&b, &f, 4);
    return (b + 0x8000u) >> 16;
  };
  const auto pack = [&](uint32_t count, uint32_t salt) {
    std::vector<uint32_t> words((count + 1) / 2);
    for (uint32_t i = 0; i < count; ++i)
      words[i / 2] |= half(value(i + salt)) << ((i & 1) * 16);
    return words;
  };
  const std::vector<uint32_t> input = pack(rows * width, 0);
  const std::vector<uint32_t> weights = pack(width, 977);
  const auto halfOf = [](uint32_t word, uint32_t element) {
    const uint32_t bits = (word >> ((element & 1) * 16) & 0xffffu) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
  };
  std::vector<float> reference(rows * width);
  for (uint32_t r = 0; r < rows; ++r) {
    double squares = 0;
    for (uint32_t c = 0; c < width; ++c) {
      const float v = halfOf(input[(r * width + c) / 2], c);
      squares += double(v) * v;
    }
    const float inverse = float(1.0 / std::sqrt(squares / width + 1e-6));
    for (uint32_t c = 0; c < width; ++c)
      reference[r * width + c] = halfOf(input[(r * width + c) / 2], c) * inverse *
                                 halfOf(weights[c / 2], c);
  }
  metal::MetalBackend backend(argv[2], metal::kResidencyKeepAliveSeconds, 30.0);
  const auto buffer = [&](const std::vector<uint32_t> &data) {
    metal::MetalBuffer b = backend.allocateBuffer(
        data.size() * sizeof(uint32_t), metal::BufferStorage::Shared, "vulkan-rms");
    std::memcpy(b.contents(), data.data(), data.size() * sizeof(uint32_t));
    return b;
  };
  metal::MetalBuffer in = buffer(input), w = buffer(weights);
  metal::MetalBuffer out = backend.allocateBuffer(
      input.size() * sizeof(uint32_t), metal::BufferStorage::Shared, "vulkan-rms");
  metal::ComputeDispatch dispatch;
  dispatch.pipelineName = "main";
  dispatch.buffers = {{.index = 0, .buffer = in},
                      {.index = 1, .buffer = w},
                      {.index = 2, .buffer = out}};
  dispatch.bytes = {{.index = 3, .data = &width, .sizeBytes = sizeof(width)}};
  dispatch.threadgroups = {rows, 1, 1};
  dispatch.threadsPerThreadgroup = {256, 1, 1};
  const metal::CommandTiming timing = backend.submit(dispatch);
  const auto *words = static_cast<const uint32_t *>(out.contents());
  double worst = 0;
  for (uint32_t i = 0; i < rows * width; ++i)
    worst = std::max(worst, double(std::fabs(halfOf(words[i / 2], i) - reference[i])));
  // A bf16 output rounds to ~2^-8 relative; the reference holds the same
  // inputs' fp32 math.
  if (worst > 0.02)
    throw metal::MetalBackendError("vulkan-rms worst error " + std::to_string(worst));
  std::printf("vulkan-rms: %ux%u verified (%.3f ms on %s)\n", rows, width,
              timing.wallSeconds * 1000.0, backend.capabilities().deviceName.c_str());
  return 0;
}

// The gated SiLU's Linux check (kernels/silu_gate.comp): out = silu(g) * u,
// every element against the host's fp32 silu.
int checkVulkanSilu(int argc, char **argv) {
  if (argc < 3 || argc > 4)
    throw engine::UsageError("vulkan-silu takes the SPIR-V module and optional COUNT");
  const uint32_t count = argc > 3 ? std::stoul(argv[3]) : 8192;
  if (!count || (count & 1)) throw engine::UsageError("vulkan-silu takes a nonzero even count");
  const auto value = [](uint32_t i, uint32_t salt) {
    return float(int(i * 11 + salt) % 61 - 30) / 8.0f;
  };
  const auto pack = [&](uint32_t salt) {
    std::vector<uint32_t> words(count / 2);
    for (uint32_t i = 0; i < count; i += 2)
      words[i / 2] = bf16Pair(value(i, salt), value(i + 1, salt));
    return words;
  };
  const std::vector<uint32_t> gate = pack(3), up = pack(41);
  const auto halfOf = [](uint32_t word, uint32_t element) {
    const uint32_t bits = (word >> ((element & 1) * 16) & 0xffffu) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
  };
  std::vector<float> reference(count);
  for (uint32_t i = 0; i < count; ++i) {
    const float g = halfOf(gate[i / 2], i);
    reference[i] = g / (1.0f + std::exp2f(-1.44269504089f * g)) * halfOf(up[i / 2], i);
  }
  metal::MetalBackend backend(argv[2], metal::kResidencyKeepAliveSeconds, 30.0);
  const auto buffer = [&](const std::vector<uint32_t> &data, const char *name) {
    metal::MetalBuffer b = backend.allocateBuffer(
        data.size() * sizeof(uint32_t), metal::BufferStorage::Shared, name);
    std::memcpy(b.contents(), data.data(), data.size() * sizeof(uint32_t));
    return b;
  };
  metal::MetalBuffer g = buffer(gate, "silu"), u = buffer(up, "silu");
  metal::MetalBuffer out = buffer(gate, "silu");  // sized like the inputs; zeroed below
  std::memset(out.contents(), 0, gate.size() * sizeof(uint32_t));
  metal::ComputeDispatch dispatch;
  dispatch.pipelineName = "main";
  dispatch.buffers = {{.index = 0, .buffer = g},
                      {.index = 1, .buffer = u},
                      {.index = 2, .buffer = out}};
  dispatch.bytes = {{.index = 3, .data = &count, .sizeBytes = sizeof(count)}};
  dispatch.threadgroups = {(count / 2 + 255) / 256, 1, 1};
  dispatch.threadsPerThreadgroup = {256, 1, 1};
  const metal::CommandTiming timing = backend.submit(dispatch);
  const auto *words = static_cast<const uint32_t *>(out.contents());
  double worst = 0;
  for (uint32_t i = 0; i < count; ++i)
    worst = std::max(worst, double(std::fabs(halfOf(words[i / 2], i) - reference[i])));
  if (worst > 0.02)
    throw metal::MetalBackendError("vulkan-silu worst error " + std::to_string(worst));
  std::printf("vulkan-silu: %u verified (%.3f ms on %s)\n", count,
              timing.wallSeconds * 1000.0, backend.capabilities().deviceName.c_str());
  return 0;
}

// The RoPE table build's Linux check (kernels/rope_tables.comp): target rows
// of (t, h, w) positions and draft rows of scalar positions against the
// host's angles.
int checkVulkanRope(int argc, char **argv) {
  if (argc < 3 || argc > 5)
    throw engine::UsageError("vulkan-rope takes the SPIR-V module and optional TARGET DRAFT");
  const uint32_t targetRows = argc > 3 ? std::stoul(argv[3]) : 16;
  const uint32_t draftRows = argc > 4 ? std::stoul(argv[4]) : 16;
  if (!targetRows || !draftRows)
    throw engine::UsageError("vulkan-rope takes nonzero row counts");
  std::vector<uint32_t> targetPositions(targetRows * 3);
  for (uint32_t r = 0; r < targetRows; ++r)
    for (uint32_t a = 0; a < 3; ++a)
      targetPositions[r * 3 + a] = r * 17 + a * 53 + 11;
  std::vector<uint32_t> draftPositions(draftRows);
  for (uint32_t r = 0; r < draftRows; ++r) draftPositions[r] = r * 29 + 7;
  std::vector<float> targetFreqs(32), draftFreqs(64);
  for (uint32_t i = 0; i < 32; ++i) targetFreqs[i] = std::exp2f(-float(i) / 8.0f);
  for (uint32_t i = 0; i < 64; ++i) draftFreqs[i] = std::exp2f(-float(i) / 16.0f);
  const float targetScale = 1.0f;
  const uint32_t targetElements = targetRows * 32, draftElements = draftRows * 64;
  metal::MetalBackend backend(argv[2], metal::kResidencyKeepAliveSeconds, 30.0);
  const auto buffer = [&](const void *data, size_t size, const char *name) {
    metal::MetalBuffer b = backend.allocateBuffer(size, metal::BufferStorage::Shared, name);
    std::memcpy(b.contents(), data, size);
    return b;
  };
  metal::MetalBuffer tp = buffer(targetPositions.data(), targetPositions.size() * 4, "rope");
  metal::MetalBuffer dp = buffer(draftPositions.data(), draftPositions.size() * 4, "rope");
  metal::MetalBuffer tf = buffer(targetFreqs.data(), targetFreqs.size() * 4, "rope");
  metal::MetalBuffer df = buffer(draftFreqs.data(), draftFreqs.size() * 4, "rope");
  metal::MetalBuffer tc = backend.allocateBuffer(targetElements * 4, metal::BufferStorage::Shared, "rope");
  metal::MetalBuffer ts = backend.allocateBuffer(targetElements * 4, metal::BufferStorage::Shared, "rope");
  metal::MetalBuffer dc = backend.allocateBuffer(draftElements * 4, metal::BufferStorage::Shared, "rope");
  metal::MetalBuffer ds = backend.allocateBuffer(draftElements * 4, metal::BufferStorage::Shared, "rope");
  const uint32_t params[] = {targetRows, draftRows,
                             std::bit_cast<uint32_t>(targetScale)};
  metal::ComputeDispatch dispatch;
  dispatch.pipelineName = "main";
  dispatch.buffers = {{.index = 0, .buffer = tp}, {.index = 1, .buffer = dp},
                      {.index = 2, .buffer = tf}, {.index = 3, .buffer = df},
                      {.index = 4, .buffer = tc}, {.index = 5, .buffer = ts},
                      {.index = 6, .buffer = dc}, {.index = 7, .buffer = ds}};
  dispatch.bytes = {{.index = 8, .data = params, .sizeBytes = sizeof(params)}};
  const uint32_t elements = targetElements + draftElements;
  dispatch.threadgroups = {(elements + 255) / 256, 1, 1};
  dispatch.threadsPerThreadgroup = {256, 1, 1};
  const metal::CommandTiming timing = backend.submit(dispatch);
  double worst = 0;
  const auto *tcos = static_cast<const float *>(tc.contents());
  const auto *tsin = static_cast<const float *>(ts.contents());
  const auto *dcos = static_cast<const float *>(dc.contents());
  const auto *dsin = static_cast<const float *>(ds.contents());
  for (uint32_t i = 0; i < targetElements; ++i) {
    const uint32_t row = i / 32, pair = i % 32;
    const float angle = float(targetPositions[row * 3 + pair % 3]) * targetFreqs[pair];
    worst = std::max(worst, double(std::fabs(tcos[i] - std::cos(angle) * targetScale)));
    worst = std::max(worst, double(std::fabs(tsin[i] - std::sin(angle) * targetScale)));
  }
  for (uint32_t i = 0; i < draftElements; ++i) {
    const float angle = float(draftPositions[i / 64]) * draftFreqs[i % 64];
    worst = std::max(worst, double(std::fabs(dcos[i] - std::cos(angle))));
    worst = std::max(worst, double(std::fabs(dsin[i] - std::sin(angle))));
  }
  // Angles reach ~40 rad at these positions; fp32 argument reduction in
  // cos/sin differs between drivers by a few 1e-4 (the Metal kernels'
  // device trig diverges the same way), so the check tolerates it.
  if (worst > 5e-4)
    throw metal::MetalBackendError("vulkan-rope worst error " + std::to_string(worst));
  std::printf("vulkan-rope: %u target + %u draft rows verified (%.3f ms on %s)\n",
              targetRows, draftRows, timing.wallSeconds * 1000.0,
              backend.capabilities().deviceName.c_str());
  return 0;
}

// The dense self-attention's Linux check (kernels/dense_attention.comp):
// heads of `dim` dimensions, every row over every key of the sequence, bf16
// packed operands, fp32 softmax, against the host's reference.
int checkVulkanAttention(int argc, char **argv) {
  if (argc < 3 || argc > 6)
    throw engine::UsageError("vulkan-attention takes the SPIR-V module and optional ROWS HEADS DIM");
  const uint32_t rows = argc > 3 ? std::stoul(argv[3]) : 64;
  const uint32_t heads = argc > 4 ? std::stoul(argv[4]) : 8;
  const uint32_t dim = argc > 5 ? std::stoul(argv[5]) : 64;
  if (!rows || !heads || !dim || dim > 128 || (dim & 1))
    throw engine::UsageError("vulkan-attention takes nonzero sizes, even DIM <= 128");
  const uint32_t padded = (dim + 15) / 16 * 16;
  const auto value = [](uint32_t i, uint32_t salt) {
    return float(int(i * 7 + salt) % 33 - 16) / 16.0f;
  };
  const auto pack = [&](uint32_t count, uint32_t salt) {
    std::vector<uint32_t> words((count + 1) / 2, 0);
    for (uint32_t i = 0; i + 1 < count; i += 2)
      words[i / 2] = bf16Pair(value(i, salt), value(i + 1, salt));
    return words;
  };
  const std::vector<uint32_t> q = pack(heads * rows * padded, 5);
  const std::vector<uint32_t> k = pack(heads * rows * padded, 13);
  const std::vector<uint32_t> v = pack(heads * rows * dim, 29);
  const auto halfOf = [](uint32_t word, uint32_t element) {
    const uint32_t bits = (word >> ((element & 1) * 16) & 0xffffu) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
  };
  const float scale = float(1.0 / std::sqrt(double(dim)));
  std::vector<float> reference(heads * rows * dim);
  for (uint32_t h = 0; h < heads; ++h)
    for (uint32_t r = 0; r < rows; ++r) {
      std::vector<double> logits(rows);
      double peak = -1e30;
      for (uint32_t j = 0; j < rows; ++j) {
        double dot = 0;
        for (uint32_t d = 0; d < dim; ++d)
          dot += double(halfOf(q[(h * rows + r) * padded / 2 + d / 2], d)) *
                 halfOf(k[(h * rows + j) * padded / 2 + d / 2], d);
        logits[j] = dot * scale;
        peak = std::max(peak, logits[j]);
      }
      double total = 0;
      for (auto &l : logits) total += (l = std::exp(l - peak));
      for (uint32_t d = 0; d < dim; ++d) {
        double sum = 0;
        for (uint32_t j = 0; j < rows; ++j)
          sum += logits[j] * halfOf(v[(h * rows + j) * dim / 2 + d / 2], d) / total;
        reference[(h * rows + r) * dim + d] = float(sum);
      }
    }
  metal::MetalBackend backend(argv[2], metal::kResidencyKeepAliveSeconds, 30.0);
  const auto buffer = [&](const std::vector<uint32_t> &data, const char *name) {
    metal::MetalBuffer b = backend.allocateBuffer(
        data.size() * sizeof(uint32_t), metal::BufferStorage::Shared, name);
    std::memcpy(b.contents(), data.data(), data.size() * sizeof(uint32_t));
    return b;
  };
  metal::MetalBuffer qb = buffer(q, "attn"), kb = buffer(k, "attn"), vb = buffer(v, "attn");
  metal::MetalBuffer out = backend.allocateBuffer(
      heads * rows * dim * sizeof(float), metal::BufferStorage::Shared, "attn");
  // DenseAttentionParams + dims (44 bytes), strides in elements: head
  // strides span a head's rows, row strides a padded row for q/k and a
  // plain row for v/out.
  const uint32_t params[] = {rows, std::bit_cast<uint32_t>(scale),
                             rows * padded, rows * padded, rows * dim, rows * dim,
                             padded, padded, dim, dim, dim};
  metal::ComputeDispatch dispatch;
  dispatch.pipelineName = "main";
  dispatch.buffers = {{.index = 0, .buffer = qb}, {.index = 1, .buffer = kb},
                      {.index = 2, .buffer = vb}, {.index = 3, .buffer = out}};
  dispatch.bytes = {{.index = 4, .data = params, .sizeBytes = sizeof(params)}};
  dispatch.threadgroups = {rows, heads, 1};
  dispatch.threadsPerThreadgroup = {128, 1, 1};
  const metal::CommandTiming timing = backend.submit(dispatch);
  // The output is written as packed bf16 rows of `dim`.
  const auto *words = static_cast<const uint32_t *>(out.contents());
  double worst = 0;
  for (uint32_t i = 0; i < heads * rows * dim; ++i)
    worst = std::max(worst, double(std::fabs(halfOf(words[i / 2], i) - reference[i])));
  if (worst > 0.02)
    throw metal::MetalBackendError("vulkan-attention worst error " + std::to_string(worst));
  const double flops = 2.0 * heads * rows * rows * dim * 2;
  std::printf("vulkan-attention: %u rows x %u heads x %u dim verified (%.2f GFLOP/s, %.3f ms on %s)\n",
              rows, heads, dim, flops / timing.wallSeconds / 1e9,
              timing.wallSeconds * 1000.0, backend.capabilities().deviceName.c_str());
  return 0;
}

// The end-to-end transformer-block check (kernels/block.spv): one command
// chains rms_norm, three dense_linear QKV projections, dense_attention,
// the output projection, a residual add, a second norm, the FFN's gate
// and up projections, silu_gate, the down projection and the second
// residual add -- the ops' own dispatch order, every output verified
// against the host's fp32 block.
int checkVulkanBlock(int argc, char **argv) {
  if (argc != 3)
    throw engine::UsageError("vulkan-block takes the linked SPIR-V module");
  const uint32_t rows = 32, dim = 64, heads = 2, ffn = 128;
  const uint32_t qkv = heads * dim;
  const auto value = [](uint32_t i, uint32_t salt) {
    return float(int(i * 13 + salt) % 29 - 14) / 64.0f;
  };
  const auto pack = [&](uint32_t count, uint32_t salt) {
    std::vector<uint32_t> words((count + 1) / 2, 0);
    for (uint32_t i = 0; i + 1 < count; i += 2)
      words[i / 2] = bf16Pair(value(i, salt), value(i + 1, salt));
    return words;
  };
  const auto normWeights = [&](uint32_t salt) {
    std::vector<uint32_t> words(dim / 2, 0);
    for (uint32_t i = 0; i + 1 < dim; i += 2)
      words[i / 2] = bf16Pair(1.0f + value(i, salt) / 8.0f, 1.0f + value(i + 1, salt) / 8.0f);
    return words;
  };
  const auto at = [](const std::vector<uint32_t> &buf, uint32_t i) {
    const uint32_t bits = (buf[i / 2] >> ((i & 1) * 16) & 0xffffu) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
  };
  // The device rounds every stage's output to bf16; the reference does the
  // same so the check isolates real divergence, not quantization noise.
  const auto roundBf16 = [](std::vector<float> &v) {
    for (float &f : v) {
      uint32_t b;
      std::memcpy(&b, &f, 4);
      b = (b + 0x8000u) & 0xffff0000u;
      std::memcpy(&f, &b, 4);
    }
  };
  const std::vector<uint32_t> x = pack(rows * dim, 7);
  const std::vector<uint32_t> nw1 = normWeights(3), nw2 = normWeights(17);
  const std::vector<uint32_t> wq = pack(qkv * dim, 19), wk = pack(qkv * dim, 23),
                            wv = pack(qkv * dim, 31);
  const std::vector<uint32_t> bq = pack(qkv, 37), bk = pack(qkv, 41), bv = pack(qkv, 43);
  const std::vector<uint32_t> wo = pack(dim * qkv, 47), bo = pack(dim, 53);
  const std::vector<uint32_t> wg = pack(ffn * dim, 59), wu = pack(ffn * dim, 61);
  const std::vector<uint32_t> wd = pack(dim * ffn, 67), bd = pack(dim, 71);

  // The host's fp32 block over the same bf16 operands.
  const auto rms = [&](const std::vector<float> &row, const std::vector<uint32_t> &w) {
    double squares = 0;
    for (float v : row) squares += double(v) * v;
    const float inv = float(1.0 / std::sqrt(squares / row.size() + 1e-6));
    std::vector<float> out(row.size());
    for (uint32_t i = 0; i < row.size(); ++i) out[i] = row[i] * inv * at(w, i);
    return out;
  };
  const auto linear = [&](const std::vector<float> &in, const std::vector<uint32_t> &w,
                          const std::vector<uint32_t> &bias, uint32_t ks, uint32_t outs) {
    std::vector<float> out(in.size() / ks * outs);
    for (uint32_t r = 0; r < in.size() / ks; ++r)
      for (uint32_t n = 0; n < outs; ++n) {
        float sum = 0;
        for (uint32_t k = 0; k < ks; ++k)
          sum += in[r * ks + k] * at(w, n * ks + k);
        out[r * outs + n] = sum + (bias.empty() ? 0.0f : at(bias, n));
      }
    return out;
  };
  std::vector<float> xf(rows * dim);
  for (uint32_t i = 0; i < rows * dim; ++i) xf[i] = at(x, i);
  std::vector<float> h1(rows * dim);
  for (uint32_t r = 0; r < rows; ++r) {
    const std::vector<float> row(xf.begin() + r * dim, xf.begin() + (r + 1) * dim);
    const std::vector<float> normed = rms(row, nw1);
    std::copy(normed.begin(), normed.end(), h1.begin() + r * dim);
  }
  roundBf16(h1);
  std::vector<float> q = linear(h1, wq, bq, dim, qkv);
  std::vector<float> k = linear(h1, wk, bk, dim, qkv);
  std::vector<float> v = linear(h1, wv, bv, dim, qkv);
  roundBf16(q);
  roundBf16(k);
  roundBf16(v);
  const float scale = float(1.0 / std::sqrt(double(dim)));
  std::vector<float> attn(rows * qkv);
  for (uint32_t h = 0; h < heads; ++h)
    for (uint32_t r = 0; r < rows; ++r) {
      std::vector<double> logits(rows);
      double peak = -1e30;
      for (uint32_t j = 0; j < rows; ++j) {
        double dot = 0;
        for (uint32_t d = 0; d < dim; ++d)
          dot += double(q[r * qkv + h * dim + d]) * k[j * qkv + h * dim + d];
        logits[j] = dot * scale;
        peak = std::max(peak, logits[j]);
      }
      double total = 0;
      for (auto &l : logits) total += (l = std::exp(l - peak));
      for (uint32_t d = 0; d < dim; ++d) {
        double sum = 0;
        for (uint32_t j = 0; j < rows; ++j)
          sum += logits[j] * v[j * qkv + h * dim + d] / total;
        attn[r * qkv + h * dim + d] = float(sum);
      }
    }
  roundBf16(attn);
  std::vector<float> ao = linear(attn, wo, bo, qkv, dim);
  roundBf16(ao);
  std::vector<float> x2(rows * dim);
  for (uint32_t i = 0; i < rows * dim; ++i) x2[i] = xf[i] + ao[i];
  roundBf16(x2);
  std::vector<float> h2(rows * dim);
  for (uint32_t r = 0; r < rows; ++r) {
    const std::vector<float> row(x2.begin() + r * dim, x2.begin() + (r + 1) * dim);
    const std::vector<float> normed = rms(row, nw2);
    std::copy(normed.begin(), normed.end(), h2.begin() + r * dim);
  }
  roundBf16(h2);
  std::vector<float> g = linear(h2, wg, std::vector<uint32_t>(), dim, ffn);
  std::vector<float> u = linear(h2, wu, std::vector<uint32_t>(), dim, ffn);
  roundBf16(g);
  roundBf16(u);
  std::vector<float> act(rows * ffn);
  for (uint32_t i = 0; i < rows * ffn; ++i)
    act[i] = g[i] / (1.0f + std::exp2f(-1.44269504089f * g[i])) * u[i];
  roundBf16(act);
  std::vector<float> down = linear(act, wd, bd, ffn, dim);
  roundBf16(down);
  std::vector<float> reference(rows * dim);
  for (uint32_t i = 0; i < rows * dim; ++i) reference[i] = x2[i] + down[i];
  roundBf16(reference);

  metal::MetalBackend backend(argv[2], metal::kResidencyKeepAliveSeconds, 30.0);
  const auto buffer = [&](const std::vector<uint32_t> &data, const char *name) {
    metal::MetalBuffer b = backend.allocateBuffer(
        data.size() * sizeof(uint32_t), metal::BufferStorage::Shared, name);
    std::memcpy(b.contents(), data.data(), data.size() * sizeof(uint32_t));
    return b;
  };
  const auto scratch = [&](uint32_t elements, const char *name) {
    return backend.allocateBuffer((elements + 1) / 2 * sizeof(uint32_t),
                                  metal::BufferStorage::Shared, name);
  };
  metal::MetalBuffer xb = buffer(x, "block");
  metal::MetalBuffer nw1b = buffer(nw1, "block"), nw2b = buffer(nw2, "block");
  metal::MetalBuffer wqb = buffer(wq, "block"), wkb = buffer(wk, "block"),
                     wvb = buffer(wv, "block");
  metal::MetalBuffer bqb = buffer(bq, "block"), bkb = buffer(bk, "block"),
                     bvb = buffer(bv, "block");
  metal::MetalBuffer wob = buffer(wo, "block"), bob = buffer(bo, "block");
  metal::MetalBuffer wgb = buffer(wg, "block"), wub = buffer(wu, "block");
  metal::MetalBuffer wdb = buffer(wd, "block"), bdb = buffer(bd, "block");
  metal::MetalBuffer h1b = scratch(rows * dim, "block");
  metal::MetalBuffer qb = scratch(rows * qkv, "block"), kb = scratch(rows * qkv, "block"),
                     vb2 = scratch(rows * qkv, "block");
  metal::MetalBuffer ab = scratch(rows * qkv, "block"), aob = scratch(rows * dim, "block");
  metal::MetalBuffer x2b = scratch(rows * dim, "block"), h2b = scratch(rows * dim, "block");
  metal::MetalBuffer gb = scratch(rows * ffn, "block"), ub = scratch(rows * ffn, "block");
  metal::MetalBuffer actb = scratch(rows * ffn, "block"), dwnb = scratch(rows * dim, "block");
  metal::MetalBuffer outb = scratch(rows * dim, "block");
  // The FFN's gate and up projections carry no bias; a zero vector binds
  // where the dispatch needs one.
  std::vector<uint32_t> zeros(ffn / 2, 0);
  metal::MetalBuffer zb = buffer(zeros, "block");

  const uint32_t linearQkv[] = {rows, qkv, dim, 0};
  const uint32_t linearOut[] = {rows, dim, qkv, 0};
  const uint32_t linearFfn[] = {rows, ffn, dim, 0};
  const uint32_t linearDown[] = {rows, dim, ffn, 0};
  const float scaleBits = scale;
  const uint32_t attnParams[] = {rows, std::bit_cast<uint32_t>(scaleBits),
                                 dim, dim, dim, dim, qkv, qkv, qkv, qkv, dim};
  const uint32_t width = dim, siluCount = rows * ffn, addCount = rows * dim;
  const auto linearDispatch = [&](const metal::MetalBuffer &in, const metal::MetalBuffer &w,
                                  const metal::MetalBuffer &bias, const metal::MetalBuffer &out,
                                  const uint32_t (&params)[4]) {
    metal::ComputeDispatch d;
    d.pipelineName = "dense_linear";
    d.buffers = {{.index = 0, .buffer = in}, {.index = 1, .buffer = w},
                 {.index = 2, .buffer = bias}, {.index = 3, .buffer = out}};
    d.bytes = {{.index = 4, .data = params, .sizeBytes = sizeof(params)}};
    const uint32_t items = params[0] * params[1] / 2;
    d.threadgroups = {(items + 255) / 256, 1, 1};
    d.threadsPerThreadgroup = {256, 1, 1};
    return d;
  };
  const auto normDispatch = [&](const metal::MetalBuffer &in, const metal::MetalBuffer &w,
                                const metal::MetalBuffer &out) {
    metal::ComputeDispatch d;
    d.pipelineName = "rms_norm";
    d.buffers = {{.index = 0, .buffer = in}, {.index = 1, .buffer = w},
                 {.index = 2, .buffer = out}};
    d.bytes = {{.index = 3, .data = &width, .sizeBytes = sizeof(width)}};
    d.threadgroups = {rows, 1, 1};
    d.threadsPerThreadgroup = {256, 1, 1};
    return d;
  };
  const auto addDispatch = [&](const metal::MetalBuffer &a, const metal::MetalBuffer &b,
                               const metal::MetalBuffer &out, const uint32_t &count) {
    metal::ComputeDispatch d;
    d.pipelineName = "add_rows";
    d.buffers = {{.index = 0, .buffer = a}, {.index = 1, .buffer = b},
                 {.index = 2, .buffer = out}};
    d.bytes = {{.index = 3, .data = &count, .sizeBytes = sizeof(count)}};
    d.threadgroups = {(count / 2 + 255) / 256, 1, 1};
    d.threadsPerThreadgroup = {256, 1, 1};
    return d;
  };

  std::vector<metal::ComputeDispatch> dispatches;
  dispatches.push_back(normDispatch(xb, nw1b, h1b));
  dispatches.push_back(linearDispatch(h1b, wqb, bqb, qb, linearQkv));
  dispatches.push_back(linearDispatch(h1b, wkb, bkb, kb, linearQkv));
  dispatches.push_back(linearDispatch(h1b, wvb, bvb, vb2, linearQkv));
  {
    metal::ComputeDispatch d;
    d.pipelineName = "dense_attention";
    d.buffers = {{.index = 0, .buffer = qb}, {.index = 1, .buffer = kb},
                 {.index = 2, .buffer = vb2}, {.index = 3, .buffer = ab}};
    d.bytes = {{.index = 4, .data = attnParams, .sizeBytes = sizeof(attnParams)}};
    d.threadgroups = {rows, heads, 1};
    d.threadsPerThreadgroup = {128, 1, 1};
    dispatches.push_back(d);
  }
  dispatches.push_back(linearDispatch(ab, wob, bob, aob, linearOut));
  dispatches.push_back(addDispatch(xb, aob, x2b, addCount));
  dispatches.push_back(normDispatch(x2b, nw2b, h2b));
  dispatches.push_back(linearDispatch(h2b, wgb, zb, gb, linearFfn));
  dispatches.push_back(linearDispatch(h2b, wub, zb, ub, linearFfn));
  {
    metal::ComputeDispatch d;
    d.pipelineName = "silu_gate";
    d.buffers = {{.index = 0, .buffer = gb}, {.index = 1, .buffer = ub},
                 {.index = 2, .buffer = actb}};
    d.bytes = {{.index = 3, .data = &siluCount, .sizeBytes = sizeof(siluCount)}};
    d.threadgroups = {(siluCount / 2 + 255) / 256, 1, 1};
    d.threadsPerThreadgroup = {256, 1, 1};
    dispatches.push_back(d);
  }
  dispatches.push_back(linearDispatch(actb, wdb, bdb, dwnb, linearDown));
  dispatches.push_back(addDispatch(x2b, dwnb, outb, addCount));

  metal::CommandTicket ticket =
      backend.submitCommandAsync(metal::Command{std::span<const metal::ComputeDispatch>(dispatches),
                                                std::span<const metal::EventStep>()});
  const metal::CommandTiming timing = ticket.wait();
  // Every intermediate is checked, not just the final residual: a stage's
  // error names the dispatch that wrote it.
  const auto stage = [&](const metal::MetalBuffer &b, const std::vector<float> &ref,
                         const char *name) {
    const auto *w = static_cast<const uint32_t *>(b.contents());
    double werr = 0;
    for (uint32_t i = 0; i < ref.size(); ++i) {
      const uint32_t bits = (w[i / 2] >> ((i & 1) * 16) & 0xffffu) << 16;
      float f;
      std::memcpy(&f, &bits, 4);
      werr = std::max(werr, double(std::fabs(f - ref[i])));
    }
    if (werr > 0.05)
      throw metal::MetalBackendError(std::string("vulkan-block stage ") + name +
                                     " worst error " + std::to_string(werr));
    return werr;
  };
  double worst = stage(h1b, h1, "h1");
  worst = std::max(worst, stage(qb, q, "q"));
  worst = std::max(worst, stage(ab, attn, "attn"));
  worst = std::max(worst, stage(aob, ao, "ao"));
  worst = std::max(worst, stage(x2b, x2, "x2"));
  worst = std::max(worst, stage(h2b, h2, "h2"));
  worst = std::max(worst, stage(gb, g, "g"));
  worst = std::max(worst, stage(actb, act, "act"));
  worst = std::max(worst, stage(outb, reference, "out"));
  const double flops = 2.0 * rows *
      (3 * qkv * dim + 2 * heads * rows * dim + dim * qkv + 2 * ffn * dim + dim * ffn);
  std::printf("vulkan-block: transformer block of %u rows verified, worst stage error %.4f"
              " (%.2f GFLOP/s, %.3f ms on %s)\n",
              rows, worst, flops / timing.wallSeconds / 1e9, timing.wallSeconds * 1000.0,
              backend.capabilities().deviceName.c_str());
  return 0;
}
#endif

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
