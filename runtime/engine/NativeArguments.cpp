#include "engine/NativeArguments.hpp"
#include "model/LoopedQwen4Exp.hpp"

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
    } else if (option == "--ple-file-cache") {
      if (value != "on" && value != "off")
        throw UsageError("--ple-file-cache requires on or off");
      result.pleFileCache = value == "on";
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
      if (value.empty()) throw UsageError("--loop-adapter requires a folder or a file path");
      // A folder is a looped Qwen4 adapter (model::withLoopAdapter); a file is
      // a Looped Qwen3.8 adapter's safetensors (model::LoopedQwen3_8).
      if (std::filesystem::is_directory(std::filesystem::path(value)))
        loopAdapter = std::filesystem::absolute(std::filesystem::path(value));
      else
        result.loopAdapterPath = value;
    } else if (option == "--loop-passes") {
      uint32_t passes = 0;
      if (!parsePositive(value, passes) || passes > 8)
        throw UsageError("--loop-passes requires an integer in [1, 8]");
      result.loopConfig.numPasses = passes;
    } else if (option == "--loop-cd-omega") {
      try {
        size_t consumed = 0;
        const std::string s(value);
        const float omega = std::stof(s, &consumed);
        if (consumed != s.size() || !std::isfinite(omega)) throw std::invalid_argument("bad float");
        result.loopConfig.loopCdOmega = omega;
      } catch (...) {
        throw UsageError("--loop-cd-omega requires a finite number");
      }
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
  if (result.loopAdapterPath.empty() && !loopAdapter &&
      (std::holds_alternative<model::Qwen3_8Layout>(result.model.target) ||
       std::holds_alternative<model::Qwen4ExpLayout>(result.model.target))) {
    const auto probe = [](const std::filesystem::path &dir) -> std::filesystem::path {
      std::error_code ec;
      const auto p = dir / "loop_adapter.safetensors";
      return std::filesystem::is_regular_file(p, ec) ? p : std::filesystem::path{};
    };
    std::filesystem::path found = probe(result.modelRoot);
    if (found.empty()) found = probe(result.modelRoot / "target");
    if (found.empty()) {
      std::error_code ec;
      for (const auto &entry : std::filesystem::directory_iterator(result.modelRoot / "target", ec)) {
        if (ec) break;
        const auto p = entry.path();
        if (std::filesystem::is_symlink(p, ec)) {
          const auto linkTarget = std::filesystem::read_symlink(p, ec);
          if (!ec) {
            const auto resolved = linkTarget.is_absolute() ? linkTarget : (p.parent_path() / linkTarget);
            found = probe(resolved.parent_path());
            if (!found.empty()) break;
          }
        }
        const auto canon = std::filesystem::canonical(p, ec);
        if (!ec) {
          found = probe(canon.parent_path());
          if (!found.empty()) break;
        }
      }
    }
    if (!found.empty()) {
      result.loopAdapterPath = std::move(found);
      result.loopConfig.numPasses = 2;
      result.loopConfig.loopCdOmega =
          std::holds_alternative<model::Qwen4ExpLayout>(result.model.target) ? 0.0F : 0.25F;
    }
  }
  if (!result.loopAdapterPath.empty() && result.loopConfig.numPasses > 1) {
    if (!std::filesystem::is_regular_file(result.loopAdapterPath))
      throw UsageError("--loop-adapter file not found: " + result.loopAdapterPath.string());
    if (std::holds_alternative<model::Qwen3_8Layout>(result.model.target)) {
      const model::LoopedQwen3_8Schedule schedule(result.loopConfig);
      if (!schedule.valid()) throw UsageError("invalid Looped-Qwen3.8 configuration");
      const model::Qwen3_8Layout expanded = schedule.expandedLayout();
      result.model.targetKvLayout = expanded.kvLayout();
      result.model.stateLayout.target = expanded.gdnStateLayout();
      result.neuralEngine = false;
    } else if (const auto *qwen4 = std::get_if<model::Qwen4ExpLayout>(&result.model.target)) {
      model::LoopedQwen4ExpConfig cfg4;
      cfg4.numPasses = result.loopConfig.numPasses;
      cfg4.loopCdOmega = result.loopConfig.loopCdOmega;
      cfg4.loopCdRefPass = result.loopConfig.loopCdRefPass;
      cfg4.loopCdRmsMatch = result.loopConfig.loopCdRmsMatch;
      const model::LoopedQwen4ExpSchedule schedule(cfg4);
      if (!schedule.valid()) throw UsageError("invalid Looped-Qwen3.8-Flash-Next configuration");
      const model::Qwen4ExpLayout expanded = schedule.expandedLayout(*qwen4);
      result.model.targetKvLayout = expanded.kvLayout();
      result.model.stateLayout.target = expanded.gdnStateLayout();
      result.neuralEngine = false;
    } else {
      throw UsageError("--loop-adapter is only supported for Qwen3.8-27B and Qwen3.8-Flash-Next models");
    }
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
