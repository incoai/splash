#include "engine/NativeArguments.hpp"
#include "Supervision.hpp"

#include <algorithm>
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

uint64_t parseMaxMemory(std::string_view value) {
  if (value == "auto")
    return 0;
  uint64_t result = 0;
  if (!parsePositive(value, result))
    throw UsageError("MAX_MEMORY_BYTES must be auto or a positive integer");
  return result;
}

// Whether `value` is a context of 1 to `most` tokens, which `result` then
// holds.
bool parseContext(std::string_view value, uint32_t most, uint32_t &result) {
  return parsePositive(value, result) && result <= most;
}

// MAX_CONTEXT, zero for auto; the model bounds it (model::servedFor).
uint32_t parseMaxContext(std::string_view value) {
  if (value == "auto")
    return 0;
  uint32_t result = 0;
  if (!parsePositive(value, result))
    throw UsageError("MAX_CONTEXT must be auto or a positive integer");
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

std::filesystem::path requireModelRoot(std::string_view argument) {
  std::error_code error;
  const std::filesystem::path root =
      std::filesystem::canonical(std::filesystem::path(argument), error);
  if (error || !std::filesystem::is_directory(root, error))
    throw ModelRootError("MODEL_DIRECTORY must name an existing directory");
  // draft/ is the model's to judge: model::inspectModelRoot refuses its absence unless draftOptional.
  if (!std::filesystem::is_directory(root / "target", error))
    throw ModelRootError("MODEL_DIRECTORY must hold the model's target/ directory");
  return root;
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
    } else if (option == "--log-reuse-divergence") {
      if (value != "on" && value != "off")
        throw UsageError("--log-reuse-divergence requires on or off");
      result.logReuseDivergence = value == "on";
    } else if (option == "--expert-memory") {
      result.expertMemory = parseStreamedSetting(option, value);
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
    } else if (option == "--mtp-depth") {
      uint32_t depth = 0;
      if ((value != "0" && !parsePositive(value, depth)) || depth > model::kMaximumMtpDepth)
        throw UsageError("--mtp-depth requires an integer in [0, " + std::to_string(model::kMaximumMtpDepth) + "]");
      result.mtpDepth = depth;
    } else if (option == "--mtp-precision") {
      if (value != "4bit" && value != "bf16")
        throw UsageError("--mtp-precision requires 4bit or bf16");
      result.mtpBfloat16 = value == "bf16";
    } else if (const bool mtp = option == "--mtp-keep-list"; mtp || option == "--output-keep-list") {
      if (value.empty())
        throw UsageError(std::string(option) + " requires a file");
      (mtp ? result.mtpKeepList : result.outputKeepList) = std::filesystem::absolute(std::filesystem::path(value));
    } else if (const bool observe = option == "--organs-observe"; observe || option == "--organs") {
      for (size_t start = 0, end = 0; start <= value.size(); start = end + 1) {
        end = std::min(value.find(',', start), value.size());
        if (end == start) throw UsageError(std::string(option) + " requires files separated by commas");
        (observe ? result.observedOrgans : result.organs)
            .push_back(std::filesystem::absolute(std::filesystem::path(value.substr(start, end - start))));
      }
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
  if (!result.cacheRoot.empty() && !result.persistentCache)
    throw UsageError("--cache-dir requires --persistent-cache on");
  result.modelRoot = requireModelRoot(argv[2]);
  model::ModelDescriptor inspected = inspectModel(result.modelRoot, loopAdapter);
  result.maxContext = parseMaxContext(argv[3]);
  try {
    result.model = model::servedFor(std::move(inspected), result.maxContext);
  } catch (const std::invalid_argument &error) {
    throw UsageError(std::string("MAX_CONTEXT: ") + error.what());
  }
  // A relaunch's context is one its first engine served: MAX_CONTEXT at
  // most, which a relaunch passes as that engine's, else one the model holds.
  if (relaunchContext) {
    const uint32_t most =
        result.maxContext ? result.maxContext : result.model.capabilities.maximumContextTokens;
    if (!parseContext(*relaunchContext, most, result.relaunchContext))
      throw UsageError("--relaunch-context requires an integer in [1, " + std::to_string(most) + "]");
  }
  result.maxMemoryBytes = parseMaxMemory(argv[4]);
  return result;
}

} // namespace splash::engine
