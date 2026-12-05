#include "AwakeClock.hpp"
#include "LegacyWeightCache.hpp"
#include "StderrLine.hpp"
#include "Supervision.hpp"
#include "engine/FdTransport.hpp"
#include "engine/Bootstrap.hpp"
#include "engine/Json.hpp"
#include "engine/NativeArguments.hpp"
#include "model/ModelDescriptor.hpp"

#if defined(__APPLE__)
#include <IOKit/pwr_mgt/IOPMLib.h>
#include <dispatch/dispatch.h>
#include <mach-o/dyld.h>
#include <mach/mach_error.h>
#endif
#include <sysexits.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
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
  writeStderrLine("       " + command + " vulkan-rms SPIRV_MODULE [ROWS WIDTH]");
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
  if (!rows || !outputSize || !inputSize || (inputSize & 1))
    throw engine::UsageError("vulkan-matmul takes nonzero sizes and an even K");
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
  metal::MetalBuffer out = backend.allocateBuffer(
      reference.size() * sizeof(float), metal::BufferStorage::Shared, "vulkan-matmul");
  const uint32_t params[] = {rows, outputSize, inputSize, 0};
  metal::ComputeDispatch dispatch;
  dispatch.pipelineName = "main";
  dispatch.buffers = {{.index = 0, .buffer = in},
                      {.index = 1, .buffer = w},
                      {.index = 2, .buffer = biasB},
                      {.index = 3, .buffer = out}};
  dispatch.bytes = {{.index = 4, .data = params, .sizeBytes = sizeof(params)}};
  const uint32_t items = rows * outputSize;
  // The flat kernel's 256-wide 1-D grid over every output element, or the
  // tiled kernel's 16x16 workgroups (dense_linear_tiled.comp).
  dispatch.threadgroups = tiled ? metal::DispatchSize{(rows + 15) / 16,
                                                    (outputSize + 15) / 16, 1}
                                : metal::DispatchSize{(items + 255) / 256, 1, 1};
  dispatch.threadsPerThreadgroup = tiled ? metal::DispatchSize{16, 16, 1}
                                         : metal::DispatchSize{256, 1, 1};
  const metal::CommandTiming timing = backend.submit(dispatch);
  const auto *values = static_cast<const float *>(out.contents());
  double worst = 0;
  for (uint32_t i = 0; i < items; ++i)
    worst = std::max(worst, double(std::fabs(values[i] - reference[i])));
  if (worst > 0.02)
    throw metal::MetalBackendError("vulkan-matmul worst error " + std::to_string(worst));
  std::printf("vulkan-matmul: %ux%ux%u verified (%.2f GFLOP/s, %.3f ms on %s)\n", rows, inputSize,
              outputSize, 2.0 * rows * outputSize * inputSize / timing.wallSeconds / 1e9,
              timing.wallSeconds * 1000.0, backend.capabilities().deviceName.c_str());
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
      if (command == "vulkan-rms")
        return splash::checkVulkanRms(argc, argv);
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
