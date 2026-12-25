#pragma once

#include "engine/Engine.hpp"
#include "engine/RuntimeResources.hpp"
#include "model/ModelDescriptor.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <stdexcept>

namespace splash::engine {

// A command line the native process cannot run.
class UsageError final : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

// A model root serve-native cannot serve: MODEL_DIRECTORY names no directory
// holding the model's target/ and draft/, or one whose model
// model::inspectModelRoot refuses.
class ModelRootError final : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

// What the serve-native command line asks for. server/server.py
// `_native_command` writes it, and dev/tests/engine/native_command_golden.txt
// pins the lines both sides agree on.
struct NativeArguments final {
  std::filesystem::path modelRoot;
  bool residentTarget = false;
  // The model the directory holds, served for MAX_CONTEXT (model::servedFor):
  // with YaRN for a context past its native window.
  model::ModelDescriptor model;
  // Zero for auto.
  uint32_t maxContext = 0;
  // --relaunch-context TOKENS: the context the server's first engine served,
  // which the server passes to every relaunch beside that engine's
  // MAX_CONTEXT (RuntimeResourcesConfig::relaunchContext); zero for none.
  uint32_t relaunchContext = 0;
  uint64_t maxMemoryBytes = 0;
  // Automatic without MAX_CACHE_DISK_BYTES, as the server's default.
  CacheDiskQuota maxCacheDisk{.automatic = true};
  // --max-cache-disk-writes BYTES: the SSD cache's write budget, the most it
  // writes a day on average; zero for none.
  uint64_t maxCacheDiskWritesBytes = 0;
  // --cache-history-spacing TOKENS: how far apart sparse history writes a
  // conversation's earlier turns, from Cache::kSparseHistoryFloorTokens.
  uint32_t cacheHistorySpacingTokens = Cache::kSparseHistoryTokens;
  // --cache-point-spacing TOKENS and --cache-first oldest|newest: how far
  // apart a persistent cache copies a conversation's newest points, from
  // WriteBehind::kMinimumTokens, and which of those due goes first.
  uint32_t cachePointSpacingTokens = WriteBehind::kMinimumTokens;
  bool cacheNewestPointFirst = false;
  // --prefill-checkpoints TOKENS: how far apart a prompt read from its start
  // leaves states, whole prefill chunks, 0 for none; 4K without.
  std::optional<uint32_t> prefillCheckpointTokens;
  // --persistent-cache on|off: whether the cache tier keeps its files for the
  // next process, instead of temporary ones.
  bool persistentCache = false;
  // --cache-dir: where persistent caches live; empty for the default,
  // ~/Library/Caches/Splash/prefix-cache.
  std::filesystem::path cacheRoot;
  kv::Format kvFormat = kv::Format::Int8;
  ops::GdnStateFormat stateFormat = ops::GdnStateFormat::Float32;
  // --cached-states exact: cached states keep stateFormat, not codes.
  bool exactCachedStates = false;
  double decodeShare = SchedulerConfig{}.decodeShare;
  // --decode-gap MS: G (SchedulerConfig::decodeGapMilliseconds), whole
  // milliseconds up to the loop-stall budget (supervision::kLoopStall).
  double decodeGapMilliseconds = kDefaultDecodeGapMilliseconds;
  // --gpu-share PERCENT: the share of the time the engine keeps the GPU at
  // work from Ready on (NativeLoopConfig::gpuSharePercent).
  uint32_t gpuSharePercent = 100;
  uint32_t maxImagePatches = ops::kMaximumImagePatches;
  // --max-video-bytes BYTES: the RGB bytes of the largest video a request
  // carries, its server's video format's most, which a tower that takes
  // video stages beside its images (pixelStagingFor); 0 without one.
  uint64_t maxVideoBytes = 0;
  // --idle-release SECONDS|off, infinite for off.
  double idleReleaseSeconds = RuntimeResourcesConfig{}.idleReleaseSeconds;
  // --idle-sleep prevent|allow: whether the engine keeps the Mac from sleeping
  // automatically while it holds a request.
  bool preventIdleSleep = true;
  // --ane on|off: whether a dense target's prefill FFN may split with the
  // Neural Engine when that is faster (splash serve --disable-ane turns it
  // off).
  bool neuralEngine = true;
  // --ane-calibration again: the split's start calibrates again instead of
  // taking this Mac's record (splash serve --recalibrate-ane,
  // AneFfnSetting::recalibrate).
  bool recalibrateAne = false;
  // --ple-memory BYTES|auto|off and --expert-memory BYTES|auto|off: a
  // target's per-layer embedding (PLE) table through a row cache of BYTES and
  // a MoE target's routed experts through a store of BYTES, which
  // stream the rest from the SSD, as the memory planner decides (auto,
  // without the option) or loaded whole (off)
  // (RuntimeResourcesConfig::pleMemory, expertMemory).
  StreamedSetting pleMemory, expertMemory;
  // --experts-per-token EXPERTS (RuntimeResourcesConfig::expertsPerToken).
  uint32_t expertsPerToken = 0;
  // --output-keep-list FILE (RuntimeResourcesConfig::outputKeepList).
  std::filesystem::path outputKeepList;
  // --mtp-keep-list FILE (RuntimeResourcesConfig::mtpKeepList).
  std::filesystem::path mtpKeepList;
  // --ane-delta on|off (RuntimeResourcesConfig::aneDelta).
  bool aneDelta = false;
  // --row-bits 4 (RuntimeResourcesConfig::rowBits).
  uint32_t rowBits = 0;
  // --head-screen on|off (RuntimeResourcesConfig::headScreen).
  bool headScreen = false;
  // --expert-file-cache on|off (RuntimeResourcesConfig::expertFileCache).
  bool expertFileCache = false;
  // --ple-file-cache on|off|auto (RuntimeResourcesConfig::pleFileCache).
  model::TableFileCache pleFileCache = model::TableFileCache::Auto;
  // --sparse-kv-memory BYTES|auto: the target of a block-sparse target's hot
  // block cache; none, auto, its floor (RuntimeResourcesConfig::sparseKvMemory).
  std::optional<uint64_t> sparseKvMemory;
  // --kv-spill always: every request of a target that can spill keeps its
  // KV on the SSD cache, for validation; without it, the requests memory
  // cannot hold (EngineSpillConfig::always).
  bool kvSpillAlways = false;
  // --verify-rows auto|all: the rows of the draft's block a decode
  // cycle verifies (RuntimeResourcesConfig::verifyRows).
  model::VerifyRows verifyRows = model::VerifyRows::Auto;
  // --max-concurrent-requests REQUESTS: the lanes the runtime runs, 1 to
  // ExecutionLimits::maximumBatchWidth (RuntimeResourcesConfig::lanes).
  uint32_t lanes = model::ExecutionLimits::defaultLanes;
  // --activations auto|bf16: whether activations may round to int8 where
  // an int8-activation path takes them; none where it is not given
  // (RuntimeResourcesConfig::int8Activations).
  std::optional<ops::Int8Activations> int8Activations;
  // --weights original|auto: whether the target's 16-bit projections load as
  // Q8_0 or as their files store them (RuntimeResourcesConfig::weights).
  model::gguf::Float16Weights weights = model::gguf::Float16Weights::Published;
};

// Reads `serve-native MODEL_DIRECTORY MAX_CONTEXT|auto MAX_MEMORY_BYTES|auto
// [MAX_CACHE_DISK_BYTES] [--name value]...`, whose command main has matched,
// and inspects the model the directory, its model root, holds. Throws
// UsageError for a command line it refuses and ModelRootError for the model
// root it names.
[[nodiscard]] NativeArguments parseNativeArguments(int argc,
                                                   const char *const *argv);

} // namespace splash::engine
