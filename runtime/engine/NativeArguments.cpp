#include "engine/NativeArguments.hpp"
#include "Supervision.hpp"

#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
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

// Zero for auto.
template <typename T>
T parseLimit(std::string_view name, std::string_view value) {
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

// Whole milliseconds, up to the loop stall after which the server takes the engine for hung.
double parseDecodeGap(std::string_view value) {
  uint32_t milliseconds = 0;
  if (!parsePositive(value, milliseconds) || milliseconds > supervision::kLoopStall.count())
    throw UsageError("--decode-gap requires whole milliseconds in [1, " +
                     std::to_string(supervision::kLoopStall.count()) + "]");
  return milliseconds;
}

bool isHexSha256(std::string_view value) noexcept {
  if (value.size() != MK_SHA256_HEX_LEN)
    return false;
  for (unsigned char c : value) {
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F')))
      return false;
  }
  return true;
}

// BYTES|auto|off.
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
  for (const char *role : {"target", "draft"}) {
    if (!std::filesystem::is_directory(root / role, error))
      throw ModelRootError(
          "MODEL_DIRECTORY must hold the model's target/ and draft/ directories");
  }
  return root;
}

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
  RuntimeResourcesConfig &resources = result.resources;
  // Read once the model's own context is known.
  std::optional<std::string_view> relaunchContext;
  std::optional<std::filesystem::path> loopAdapter;
  int next = 5;
  if (next < argc && !std::string_view(argv[next]).starts_with("--")) {
    const std::string_view quota(argv[next++]);
    resources.cacheDisk = {};
    if (quota != "0" && !parsePositive(quota, resources.cacheDisk.bytes))
      throw UsageError("MAX_CACHE_DISK_BYTES must be a nonnegative integer");
  }
  // A missing value fails its option's check.
  for (; next < argc; next += 2) {
    const std::string_view option(argv[next]);
    const std::string_view value(next + 1 < argc ? argv[next + 1] : "");
    // Whether the value is the first of the option's two words.
    const auto isFirst = [&](std::string_view first, std::string_view second) {
      if (value != first && value != second)
        throw UsageError(std::string(option) + " requires " + std::string(first) + " or " + std::string(second));
      return value == first;
    };
    if (option == "--kv-format") {
      const std::optional<kv::Format> format = kv::parseFormat(value);
      if (!format) throw UsageError("--kv-format requires " + kv::formatChoices());
      resources.kvFormat = *format;
    } else if (option == "--state-format") {
      resources.stateFormat = isFirst("fp32", "bf16") ? ops::GdnStateFormat::Float32 : ops::GdnStateFormat::BFloat16;
    } else if (option == "--cached-states") {
      resources.exactCachedStates = !isFirst("int8", "exact");
    } else if (option == "--decode-share") {
      result.scheduling.decodeShare = parseDecodeShare(value);
    } else if (option == "--decode-gap") {
      result.scheduling.decodeGapMilliseconds = parseDecodeGap(value);
    } else if (option == "--max-image-patches") {
      resources.maximumImagePatches = parseMaxImagePatches(value);
    } else if (option == "--max-video-bytes") {
      if (!parsePositive(value, resources.maximumVideoBytes))
        throw UsageError("--max-video-bytes requires a positive integer byte count");
    } else if (option == "--persistent-cache") {
      if (value.empty())
        throw UsageError("--persistent-cache requires a key file");
      resources.persistentCacheKey = std::filesystem::absolute(std::filesystem::path(value));
    } else if (option == "--max-cache-disk-writes") {
      if (value != "0" && !parsePositive(value, resources.cacheDiskWritesPerDay))
        throw UsageError("--max-cache-disk-writes requires a nonnegative integer byte count");
    } else if (option == "--cache-history-spacing") {
      if (!parsePositive(value, resources.cacheHistorySpacingTokens) ||
          resources.cacheHistorySpacingTokens < Cache::kSparseHistoryFloorTokens)
        throw UsageError("--cache-history-spacing requires a token count of at least " +
                         std::to_string(Cache::kSparseHistoryFloorTokens));
    } else if (option == "--cache-dir") {
      if (value.empty())
        throw UsageError("--cache-dir requires a directory");
      resources.cacheRoot = std::filesystem::absolute(std::filesystem::path(value));
    } else if (option == "--idle-release") {
      resources.idleReleaseSeconds = parseIdleRelease(value);
    } else if (option == "--idle-sleep") {
      result.preventIdleSleep = isFirst("prevent", "allow");
    } else if (option == "--ple-memory") {
      resources.pleMemory = parseStreamedSetting(option, value);
    } else if (option == "--ple-file-cache") {
      if (value != "on" && value != "off" && value != "auto")
        throw UsageError("--ple-file-cache requires on, off or auto");
      resources.pleFileCache = value == "on"     ? model::TableFileCache::On
                               : value == "auto" ? model::TableFileCache::Auto
                                                 : model::TableFileCache::Off;
    } else if (option == "--expert-memory") {
      resources.expertMemory = parseStreamedSetting(option, value);
    } else if (option == "--expert-file-cache") {
      resources.expertFileCache = isFirst("on", "off");
    } else if (option == "--sparse-kv-memory") {
      uint64_t bytes = 0;
      if (value != "auto" && !parsePositive(value, bytes))
        throw UsageError("--sparse-kv-memory requires a positive byte count or auto");
      resources.sparseKvMemory = bytes ? std::optional<uint64_t>(bytes) : std::nullopt;
    } else if (option == "--kv-spill") {
      if (value != "always")
        throw UsageError("--kv-spill requires always");
      resources.kvSpillAlways = true;
    } else if (option == "--ane") {
      resources.aneFfn.enabled = isFirst("on", "off");
    } else if (option == "--ane-calibration") {
      if (value != "again")
        throw UsageError("--ane-calibration requires again");
      resources.aneFfn.recalibrate = true;
    } else if (option == "--activations") {
      resources.int8Activations = isFirst("auto", "bf16") ? ops::Int8Activations::On : ops::Int8Activations::Off;
    } else if (option == "--weights") {
      resources.weights =
          isFirst("original", "auto") ? model::gguf::Float16Weights::Published : model::gguf::Float16Weights::Q8_0;
    } else if (option == "--verify-rows") {
      resources.verifyRows = isFirst("auto", "all") ? model::VerifyRows::Auto : model::VerifyRows::All;
    } else if (option == "--gpu-share") {
      if (!parsePositive(value, result.gpuSharePercent) || result.gpuSharePercent < kLeastGpuSharePercent ||
          result.gpuSharePercent > 100)
        throw UsageError("--gpu-share requires a percent in [" + std::to_string(kLeastGpuSharePercent) + ", 100]");
    } else if (option == "--max-concurrent-requests") {
      if (!parsePositive(value, resources.lanes) || resources.lanes > model::ExecutionLimits::maximumBatchWidth)
        throw UsageError("--max-concurrent-requests requires an integer in [1, " +
                         std::to_string(model::ExecutionLimits::maximumBatchWidth) + "]");
    } else if (option == "--relaunch-context") {
      relaunchContext = value;
    } else if (option == "--loop-adapter") {
      loopAdapter = std::filesystem::absolute(std::filesystem::path(value));
    } else if (option == "--enable-mongrel-kv-dir") {
      if (value.empty())
        throw UsageError("--enable-mongrel-kv-dir requires a directory");
      resources.mongrelKv.allowedDirs.push_back(std::filesystem::absolute(std::filesystem::path(value)));
    } else if (option == "--mongrel-kv-expected-base-fingerprint") {
      if (!isHexSha256(value))
        throw UsageError("--mongrel-kv-expected-base-fingerprint requires a 64-hex-char SHA-256 digest");
      resources.mongrelKv.expectedBaseFingerprint = std::string(value);
    } else if (option == "--mongrel-kv-expected-system-prompt-sha256") {
      if (!isHexSha256(value))
        throw UsageError("--mongrel-kv-expected-system-prompt-sha256 requires a 64-hex-char SHA-256 digest");
      resources.mongrelKv.expectedSystemPromptSha256 = std::string(value);
    } else if (option == "--mongrel-kv-hmac-key-env") {
      if (value.empty())
        throw UsageError("--mongrel-kv-hmac-key-env requires an environment variable name");
      resources.mongrelKv.hmacKeyEnv = std::string(value);
    } else if (option == "--mongrel-kv-require-manifest") {
      resources.mongrelKv.requireManifest = isFirst("on", "off");
    } else if (option == "--mongrel-kv-require-checksum") {
      resources.mongrelKv.requireChecksum = isFirst("on", "off");
    } else if (option == "--mongrel-kv-require-system-prompt-sha256") {
      resources.mongrelKv.requireSystemPromptSha256 = isFirst("on", "off");
    } else if (option == "--mongrel-kv-require-base-fingerprint") {
      resources.mongrelKv.requireBaseFingerprint = isFirst("on", "off");
    } else if (option == "--mongrel-kv-strict-bolt-geometry") {
      resources.mongrelKv.strictBoltGeometry = isFirst("on", "off");
    } else {
      throw UsageError("unexpected argument " + std::string(option));
    }
  }
  if (!resources.mongrelKv.enabled() && resources.mongrelKv.hasPolicyFlags())
    throw UsageError("MongrelKV policy flags require at least one --enable-mongrel-kv-dir");
  if (resources.mongrelKv.hmacKeyEnv) {
    const char *rawKey = std::getenv(resources.mongrelKv.hmacKeyEnv->c_str());
    if (!rawKey || !*rawKey)
      throw UsageError("environment variable named by --mongrel-kv-hmac-key-env is unset or empty");
    resources.mongrelKv.hmacKey.assign(reinterpret_cast<const uint8_t *>(rawKey),
                                       reinterpret_cast<const uint8_t *>(rawKey) + std::strlen(rawKey));
  }
  if (!resources.persistentCacheKey.empty() && !resources.cacheDisk.automatic && !resources.cacheDisk.bytes)
    throw UsageError("--persistent-cache requires an SSD cache, which MAX_CACHE_DISK_BYTES 0 turns off");
  if (resources.cacheDiskWritesPerDay && !resources.cacheDisk.automatic && !resources.cacheDisk.bytes)
    throw UsageError("--max-cache-disk-writes requires an SSD cache, which MAX_CACHE_DISK_BYTES 0 turns off");
  if (resources.cacheHistorySpacingTokens != Cache::kSparseHistoryTokens && !resources.cacheDisk.automatic &&
      !resources.cacheDisk.bytes)
    throw UsageError("--cache-history-spacing requires an SSD cache, which MAX_CACHE_DISK_BYTES 0 turns off");
  if (!resources.cacheRoot.empty() && resources.persistentCacheKey.empty())
    throw UsageError("--cache-dir requires --persistent-cache");
  resources.modelRoot = requireModelRoot(argv[2]);
  if (resources.mongrelKv.enabled()) {
    try {
      static_cast<void>(resources.mongrelKv.loadModelDirBaseFingerprint(resources.modelRoot));
    } catch (const MongrelKvError &error) {
      throw UsageError(error.what());
    }
  }
  model::ModelDescriptor inspected = inspectModel(resources.modelRoot, loopAdapter);
  result.maxContext = parseLimit<uint32_t>("MAX_CONTEXT", argv[3]);
  try {
    resources.model = model::servedFor(std::move(inspected), result.maxContext);
  } catch (const std::invalid_argument &error) {
    throw UsageError(std::string("MAX_CONTEXT: ") + error.what());
  }
  // A relaunch may not exceed the context its first engine served.
  if (relaunchContext) {
    const uint32_t most =
        result.maxContext ? result.maxContext : resources.model.capabilities.maximumContextTokens;
    if (!parsePositive(*relaunchContext, resources.relaunchContext) || resources.relaunchContext > most)
      throw UsageError("--relaunch-context requires an integer in [1, " + std::to_string(most) + "]");
  }
  resources.maximumMemoryBytes = parseLimit<uint64_t>("MAX_MEMORY_BYTES", argv[4]);
  return result;
}

} // namespace splash::engine
