#include "engine/NativeArguments.hpp"
#include "Supervision.hpp"
#include "model/NemoChonk.hpp"

#include <charconv>
#include <cmath>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>

namespace splash::engine {
namespace {

template <typename T>
bool parsePositive(std::string_view value, T &result) {
  const char *end = value.data() + value.size();
  auto parsed = std::from_chars(value.data(), end, result);
  return parsed.ec == std::errc{} && parsed.ptr == end && result != 0;
}

template <typename T>
T parseLimit(std::string_view value, std::string_view name) {
  T result = 0;
  if (value != "auto" && !parsePositive(value, result))
    throw UsageError(std::string(name) + " must be auto or a positive integer");
  return result;
}

uint32_t parseMaxImagePatches(std::string_view value) {
  uint32_t result = 0;
  if (!parsePositive(value, result) || result % 4 ||
      result > ops::kMaximumImagePatches)
    throw UsageError("--max-image-patches requires a positive multiple of 4 "
                     "up to " + std::to_string(ops::kMaximumImagePatches));
  return result;
}

bool parseFinite(std::string_view value, double &result) {
  const char *end = value.data() + value.size();
  auto parsed = std::from_chars(value.data(), end, result);
  return parsed.ec == std::errc{} && parsed.ptr == end && std::isfinite(result);
}

double parseIdleRelease(std::string_view value) {
  if (value == "off")
    return std::numeric_limits<double>::infinity();
  double result = 0.0;
  if (!parseFinite(value, result) || result <= 0.0)
    throw UsageError("--idle-release requires off or a positive number of seconds");
  return result;
}

double parseDecodeShare(std::string_view value) {
  double result = 0.0;
  if (!parseFinite(value, result) || result < 0.0)
    throw UsageError("--decode-share requires a nonnegative number");
  return result;
}

// G in whole milliseconds from 1 to the loop-stall budget
// (supervision::kLoopStall), past which the server takes a silent engine for
// hung.
double parseDecodeGap(std::string_view value) {
  uint32_t milliseconds = 0;
  if (!parsePositive(value, milliseconds) || milliseconds > supervision::kLoopStall.count())
    throw UsageError("--decode-gap requires whole milliseconds in [1, " +
                     std::to_string(supervision::kLoopStall.count()) + "]");
  return milliseconds;
}

// BYTES|auto|off, as the server writes the memory of a store of streamed
// weights (--expert-memory, --ple-memory).
StreamedSetting parseStreamedSetting(std::string_view option, std::string_view value) {
  if (value == "auto")
    return {};
  if (value == "off")
    return {StreamedSetting::Mode::Off, 0};
  StreamedSetting result{StreamedSetting::Mode::Size, 0};
  if (!parsePositive(value, result.bytes))
    throw UsageError(std::string(option) + " requires a positive byte count, auto or off");
  return result;
}

void requireModelRoot(std::string_view argument, NativeArguments &result) {
  std::error_code error;
  auto &root = result.modelRoot;
  root = std::filesystem::canonical(argument, error);
  if (error || !std::filesystem::is_directory(root, error))
    throw ModelRootError("MODEL_DIRECTORY must name an existing directory");
  result.residentTarget = model::NemoChonk::isResidentRoot(root);
  if (!std::filesystem::is_directory(root / "target", error) ||
      (!result.residentTarget && !std::filesystem::is_directory(root / "draft", error)))
    throw ModelRootError("MODEL_DIRECTORY must hold the model's target/ and draft/ directories");
}

// The model `root` holds (model::inspectModelRoot), with its loop adapter
// (model::withLoopAdapter), whose refusal is the root's.
model::ModelDescriptor inspectModel(const std::filesystem::path &root,
                                    const std::optional<std::filesystem::path> &loopAdapter) {
  try {
    model::ModelDescriptor model = model::inspectModelRoot(root);
    return loopAdapter ? model::withLoopAdapter(std::move(model), *loopAdapter) : model;
  } catch (const std::exception &error) {
    throw ModelRootError(error.what());
  }
}

} // namespace

NativeArguments parseNativeArguments(int argc, const char *const *argv) {
  if (argc < 5)
    throw UsageError("serve-native requires MODEL_DIRECTORY, MAX_CONTEXT and MAX_MEMORY_BYTES");
  NativeArguments result;
  // Read once the model's own context is known.
  std::optional<std::string_view> relaunchContext;
  std::optional<std::filesystem::path> loopAdapter;
  int next = 5;
  if (next < argc && !std::string_view(argv[next]).starts_with("--")) {
    const std::string_view quota(argv[next++]);
    result.maxCacheDisk = {};
    if (quota != "0" && !parsePositive(quota, result.maxCacheDisk.bytes))
      throw UsageError("MAX_CACHE_DISK_BYTES must be a nonnegative integer");
  }
  // Options follow as --name value pairs; a missing value fails its check.
  for (; next < argc; next += 2) {
    const std::string_view option(argv[next]);
    const std::string_view value(next + 1 < argc ? argv[next + 1] : "");
    const auto enabled = [&] {
      if (value != "on" && value != "off") throw UsageError(std::string(option) + " requires on or off");
      return value == "on";
    };
    if (option == "--kv-format") {
      const std::optional<kv::Format> format = kv::parseFormat(value);
      if (!format) throw UsageError("--kv-format requires " + kv::formatChoices());
      result.kvFormat = *format;
    } else if (option == "--state-format") {
      if (value != "fp32" && value != "bf16")
        throw UsageError("--state-format requires fp32 or bf16");
      result.stateFormat =
          value == "fp32" ? ops::GdnStateFormat::Float32 : ops::GdnStateFormat::BFloat16;
    } else if (option == "--cached-states") {
      if (value != "int8" && value != "exact")
        throw UsageError("--cached-states requires int8 or exact");
      result.exactCachedStates = value == "exact";
    } else if (option == "--decode-share") {
      result.decodeShare = parseDecodeShare(value);
    } else if (option == "--decode-gap") {
      result.decodeGapMilliseconds = parseDecodeGap(value);
    } else if (option == "--max-image-patches") {
      result.maxImagePatches = parseMaxImagePatches(value);
    } else if (option == "--max-video-bytes") {
      if (!parsePositive(value, result.maxVideoBytes))
        throw UsageError("--max-video-bytes requires a positive integer byte count");
    } else if (option == "--persistent-cache") {
      result.persistentCache = enabled();
    } else if (option == "--max-cache-disk-writes") {
      if (value != "0" && !parsePositive(value, result.maxCacheDiskWritesBytes))
        throw UsageError("--max-cache-disk-writes requires a nonnegative integer byte count");
    } else if (option == "--cache-history-spacing") {
      if (!parsePositive(value, result.cacheHistorySpacingTokens) ||
          result.cacheHistorySpacingTokens < Cache::kSparseHistoryFloorTokens)
        throw UsageError("--cache-history-spacing requires a token count of at least " +
                         std::to_string(Cache::kSparseHistoryFloorTokens));
    } else if (option == "--cache-point-spacing") {
      if (!parsePositive(value, result.cachePointSpacingTokens) ||
          result.cachePointSpacingTokens < WriteBehind::kMinimumTokens)
        throw UsageError("--cache-point-spacing requires a token count of at least " +
                         std::to_string(WriteBehind::kMinimumTokens));
    } else if (option == "--cache-first") {
      if (value != "oldest" && value != "newest") throw UsageError("--cache-first requires oldest or newest");
      result.cacheNewestPointFirst = value == "newest";
    } else if (option == "--prefill-checkpoints") {
      uint32_t tokens = 0;
      if (value != "0" && (!parsePositive(value, tokens) || tokens % model::ExecutionLimits::prefillTokenBudget))
        throw UsageError("--prefill-checkpoints requires 0 or a multiple of " +
                         std::to_string(model::ExecutionLimits::prefillTokenBudget) + " tokens");
      result.prefillCheckpointTokens = tokens;
    } else if (option == "--cache-dir") {
      if (value.empty())
        throw UsageError("--cache-dir requires a directory");
      result.cacheRoot = std::filesystem::absolute(std::filesystem::path(value));
    } else if (option == "--idle-release") {
      result.idleReleaseSeconds = parseIdleRelease(value);
    } else if (option == "--idle-sleep") {
      if (value != "prevent" && value != "allow")
        throw UsageError("--idle-sleep requires prevent or allow");
      result.preventIdleSleep = value == "prevent";
    } else if (option == "--ple-memory") {
      result.pleMemory = parseStreamedSetting(option, value);
    } else if (option == "--ple-file-cache") {
      if (value != "on" && value != "off" && value != "auto")
        throw UsageError("--ple-file-cache requires on, off or auto");
      result.pleFileCache = value == "on"     ? model::TableFileCache::On
                            : value == "auto" ? model::TableFileCache::Auto
                                              : model::TableFileCache::Off;
    } else if (option == "--expert-memory") {
      result.expertMemory = parseStreamedSetting(option, value);
    } else if (option == "--experts-per-token") {
      if (!parsePositive(value, result.expertsPerToken) || result.expertsPerToken > model::NemoChonk::expertsPerToken)
        throw UsageError("--experts-per-token requires an integer in [1, " +
                         std::to_string(model::NemoChonk::expertsPerToken) + "]");
    } else if (option == "--output-keep-list") {
      result.outputKeepList = std::filesystem::absolute(std::filesystem::path(value));
    } else if (option == "--mtp-keep-list") {
      result.mtpKeepList = std::filesystem::absolute(std::filesystem::path(value));
    } else if (option == "--ane-delta") {
      result.aneDelta = enabled();
    } else if (option == "--row-bits") {
      // ponytail: Q4_K is the one narrower row format with kernels; more values with more kernels.
      if (std::string_view(value) != "4") throw UsageError("--row-bits takes 4");
      result.rowBits = 4;
    } else if (option == "--head-screen") {
      result.headScreen = enabled();
    } else if (option == "--expert-file-cache") {
      result.expertFileCache = enabled();
    } else if (option == "--sparse-kv-memory") {
      uint64_t bytes = 0;
      if (value != "auto" && !parsePositive(value, bytes))
        throw UsageError("--sparse-kv-memory requires a positive byte count or auto");
      result.sparseKvMemory = bytes ? std::optional<uint64_t>(bytes) : std::nullopt;
    } else if (option == "--kv-spill") {
      if (value != "always")
        throw UsageError("--kv-spill requires always");
      result.kvSpillAlways = true;
    } else if (option == "--ane") {
      result.neuralEngine = enabled();
    } else if (option == "--ane-calibration") {
      if (value != "again")
        throw UsageError("--ane-calibration requires again");
      result.recalibrateAne = true;
    } else if (option == "--activations") {
      if (value != "auto" && value != "bf16")
        throw UsageError("--activations requires auto or bf16");
      result.int8Activations = value == "auto" ? ops::Int8Activations::On : ops::Int8Activations::Off;
    } else if (option == "--weights") {
      if (value != "auto" && value != "original")
        throw UsageError("--weights requires original or auto");
      result.weights = value == "auto" ? model::gguf::Float16Weights::Q8_0 : model::gguf::Float16Weights::Published;
    } else if (option == "--verify-rows") {
      if (value != "auto" && value != "all")
        throw UsageError("--verify-rows requires auto or all");
      result.verifyRows = value == "all" ? model::VerifyRows::All : model::VerifyRows::Auto;
    } else if (option == "--gpu-share") {
      if (!parsePositive(value, result.gpuSharePercent) || result.gpuSharePercent < kLeastGpuSharePercent ||
          result.gpuSharePercent > 100)
        throw UsageError("--gpu-share requires a percent in [" + std::to_string(kLeastGpuSharePercent) + ", 100]");
    } else if (option == "--max-concurrent-requests") {
      if (!parsePositive(value, result.lanes) || result.lanes > model::ExecutionLimits::maximumBatchWidth)
        throw UsageError("--max-concurrent-requests requires an integer in [1, " +
                         std::to_string(model::ExecutionLimits::maximumBatchWidth) + "]");
    } else if (option == "--relaunch-context") {
      relaunchContext = value;
    } else if (option == "--loop-adapter") {
      loopAdapter = std::filesystem::absolute(std::filesystem::path(value));
    } else {
      throw UsageError("unexpected argument " + std::string(option));
    }
  }
  if (result.persistentCache && !result.maxCacheDisk.automatic && !result.maxCacheDisk.bytes)
    throw UsageError("--persistent-cache requires an SSD cache, which MAX_CACHE_DISK_BYTES 0 turns off");
  if (result.maxCacheDiskWritesBytes && !result.maxCacheDisk.automatic && !result.maxCacheDisk.bytes)
    throw UsageError("--max-cache-disk-writes requires an SSD cache, which MAX_CACHE_DISK_BYTES 0 turns off");
  if (result.cacheHistorySpacingTokens != Cache::kSparseHistoryTokens && !result.maxCacheDisk.automatic &&
      !result.maxCacheDisk.bytes)
    throw UsageError("--cache-history-spacing requires an SSD cache, which MAX_CACHE_DISK_BYTES 0 turns off");
  if ((result.cachePointSpacingTokens != WriteBehind::kMinimumTokens || result.cacheNewestPointFirst) &&
      !result.persistentCache)
    throw UsageError("--cache-point-spacing and --cache-first require --persistent-cache on");
  if (!result.cacheRoot.empty() && !result.persistentCache)
    throw UsageError("--cache-dir requires --persistent-cache on");
  requireModelRoot(argv[2], result);
  result.maxContext = parseLimit<uint32_t>(argv[3], "MAX_CONTEXT");
  if (result.residentTarget) {
    if (loopAdapter)
      throw UsageError("this target runs without a loop adapter");
    if (result.lanes > model::NemoChonk::maximumLanes)
      throw UsageError("--max-concurrent-requests requires an integer in [1, " +
                       std::to_string(model::NemoChonk::maximumLanes) + "] for this target");
    if (result.maxContext > model::NemoChonk::maximumContext)
      throw UsageError("MAX_CONTEXT exceeds the target's native context");
    if (!result.maxContext) result.maxContext = model::NemoChonk::maximumContext;
  } else if (result.expertsPerToken) {
    throw UsageError("--experts-per-token requires a NemoChonk target");
  } else if (!result.outputKeepList.empty()) {
    throw UsageError("--output-keep-list requires a NemoChonk target");
  } else if (!result.mtpKeepList.empty()) {
    throw UsageError("--mtp-keep-list requires a NemoChonk target");
  } else if (result.aneDelta) {
    throw UsageError("--ane-delta requires a NemoChonk target");
  } else if (result.rowBits) {
    throw UsageError("--row-bits requires a NemoChonk target");
  } else if (result.headScreen) {
    throw UsageError("--head-screen requires a NemoChonk target");
  } else {
    try {
      result.model = model::servedFor(inspectModel(result.modelRoot, loopAdapter), result.maxContext);
    } catch (const std::invalid_argument &error) {
      throw UsageError(std::string("MAX_CONTEXT: ") + error.what());
    }
  }
  // A relaunch's context is one its first engine served: MAX_CONTEXT at
  // most, which a relaunch passes as that engine's, else one the model holds.
  if (relaunchContext) {
    const uint32_t most =
        result.maxContext ? result.maxContext : result.model.capabilities.maximumContextTokens;
    if (!parsePositive(*relaunchContext, result.relaunchContext) || result.relaunchContext > most)
      throw UsageError("--relaunch-context requires an integer in [1, " + std::to_string(most) + "]");
  }
  result.maxMemoryBytes = parseLimit<uint64_t>(argv[4], "MAX_MEMORY_BYTES");
  return result;
}

} // namespace splash::engine
