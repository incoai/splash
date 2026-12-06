#include "engine/NativeArguments.hpp"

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

float parsePhaseTemperature(std::string_view option, std::string_view value) {
  double result = 0.0;
  if (!parseFinite(value, result) || result < 0.0)
    throw UsageError(std::string(option) + " requires a nonnegative finite number");
  return static_cast<float>(result);
}

uint32_t parseNonNegativeU32(std::string_view option, std::string_view value) {
  uint32_t result = 0;
  const char *end = value.data() + value.size();
  auto parsed = std::from_chars(value.data(), end, result);
  if (parsed.ec != std::errc{} || parsed.ptr != end)
    throw UsageError(std::string(option) + " requires a nonnegative integer");
  return result;
}

std::vector<uint32_t> parseTokenIdList(std::string_view option, std::string_view value) {
  if (value.empty())
    throw UsageError(std::string(option) + " requires one or more comma-separated token IDs");
  std::vector<uint32_t> tokens;
  size_t pos = 0;
  while (pos <= value.size()) {
    const size_t comma = value.find(',', pos);
    const std::string_view part =
        comma == std::string_view::npos ? value.substr(pos) : value.substr(pos, comma - pos);
    if (part.empty())
      throw UsageError(std::string(option) + " requires one or more comma-separated token IDs");
    tokens.push_back(parseNonNegativeU32(option, part));
    if (comma == std::string_view::npos)
      break;
    pos = comma + 1;
  }
  return tokens;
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
  for (const char *role : {"target", "draft"}) {
    if (!std::filesystem::is_directory(root / role, error))
      throw ModelRootError(
          "MODEL_DIRECTORY must hold the model's target/ and draft/ directories");
  }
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
    if (option == "--kv-format") {
      if (value != "int8" && value != "bf16")
        throw UsageError("--kv-format requires int8 or bf16");
      result.kvFormat = value == "int8" ? kv::Format::Int8 : kv::Format::BFloat16;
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
    } else if (option == "--max-image-patches") {
      result.maxImagePatches = parseMaxImagePatches(value);
    } else if (option == "--persistent-cache") {
      if (value != "on" && value != "off")
        throw UsageError("--persistent-cache requires on or off");
      result.persistentCache = value == "on";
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
    } else if (option == "--expert-memory") {
      result.expertMemory = parseStreamedSetting(option, value);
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
      if (value != "on" && value != "off")
        throw UsageError("--ane requires on or off");
      result.neuralEngine = value == "on";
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
    } else if (option == "--max-concurrent-requests") {
      if (!parsePositive(value, result.lanes) || result.lanes > model::ExecutionLimits::maximumBatchWidth)
        throw UsageError("--max-concurrent-requests requires an integer in [1, " +
                         std::to_string(model::ExecutionLimits::maximumBatchWidth) + "]");
    } else if (option == "--relaunch-context") {
      relaunchContext = value;
    } else if (option == "--loop-adapter") {
      loopAdapter = std::filesystem::absolute(std::filesystem::path(value));
    } else if (option == "--thinking-temperature") {
      result.thinkingTemperature.thinkingTemperature = parsePhaseTemperature(option, value);
    } else if (option == "--output-temperature") {
      result.thinkingTemperature.outputTemperature = parsePhaseTemperature(option, value);
    } else if (option == "--thinking-anneal-tokens") {
      result.thinkingTemperature.annealTokens = parseNonNegativeU32(option, value);
    } else if (option == "--thinking-start-tokens") {
      result.thinkingTemperature.startTokens = parseTokenIdList(option, value);
    } else if (option == "--thinking-end-token") {
      result.thinkingTemperature.endToken = parseNonNegativeU32(option, value);
    } else if (option == "--thinking-also-end-token") {
      result.thinkingTemperature.alsoEndToken = parseNonNegativeU32(option, value);
    } else {
      throw UsageError("unexpected argument " + std::string(option));
    }
  }
  if (result.thinkingTemperature.annealTokens > 0 && !result.thinkingTemperature.enabled())
    throw UsageError("--thinking-anneal-tokens requires --thinking-temperature or --output-temperature");
  if ((!result.thinkingTemperature.startTokens.empty() || result.thinkingTemperature.endToken ||
       result.thinkingTemperature.alsoEndToken) &&
      !result.thinkingTemperature.enabled())
    throw UsageError("--thinking-start-tokens and --thinking-end-token require --thinking-temperature or --output-temperature");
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
  if (result.thinkingTemperature.enabled()) {
    const bool explicitDelimiters =
        !result.thinkingTemperature.startTokens.empty() || result.thinkingTemperature.endToken.has_value();
    auto defaults = model::defaultThinkingDelimiters(result.model.target);
    if (result.thinkingTemperature.startTokens.empty())
      result.thinkingTemperature.startTokens = std::move(defaults.startTokens);
    if (!result.thinkingTemperature.endToken)
      result.thinkingTemperature.endToken = defaults.endToken;
    if (!explicitDelimiters && !result.thinkingTemperature.alsoEndToken)
      result.thinkingTemperature.alsoEndToken = defaults.alsoEndToken;
  }
  return result;
}

} // namespace splash::engine
