// The serve-native command lines the server writes, as the engine reads them
// (native_command_golden.txt), and the ones the engine refuses.

#include "TestChecks.hpp"
#include "TestFiles.hpp"
#include "engine/NativeArguments.hpp"
#include "model/ModelFactory.hpp"
#include "model/NemoChonk.hpp"
#include "model/WeightSource.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace splash;
using engine::NativeArguments;
using engine::StreamedSetting;
using splash::test::rejects;
using splash::test::require;

// The directory of the model configurations (dev/tests/fixtures/model-configs).
std::filesystem::path modelConfigs;

// A model directory the engine accepts: the target and draft directories and
// the assembly's record and configurations of an MLX Qwen3.8-27B.
class ModelDirectory final {
public:
  ModelDirectory() {
    for (const char *directory : {"target", "draft"})
      std::filesystem::create_directory(path() / directory);
    test::writeFile(path() / "model.json",
                    R"({"version":1,"model":"mlx-community/Qwen3.8-27B-4bit",)"
                    R"("target_format":"mlx-affine","vision_format":"none"})");
    const std::filesystem::path configs = modelConfigs / "qwen3.8-27b";
    std::filesystem::copy_file(configs / "config.json", path() / "config.json");
    std::filesystem::copy_file(configs / "draft" / "config.json", path() / "draft" / "config.json");
  }

  [[nodiscard]] const std::filesystem::path &path() const noexcept {
    return directory_.path();
  }

private:
  test::TemporaryDirectory directory_{"splash-native-arguments"};
};

// The whole command line, after the executable's name.
NativeArguments parseCommand(const std::vector<std::string> &arguments) {
  std::vector<const char *> argv{"splash"};
  for (const std::string &argument : arguments)
    argv.push_back(argument.c_str());
  return engine::parseNativeArguments(static_cast<int>(argv.size()),
                                      argv.data());
}

// serve-native with the model directory and the arguments after it.
NativeArguments parse(const ModelDirectory &model,
                      const std::vector<std::string> &arguments) {
  std::vector<std::string> command{"serve-native", model.path().string()};
  command.insert(command.end(), arguments.begin(), arguments.end());
  return parseCommand(command);
}

// Each golden line's arguments after MODEL_DIRECTORY, by its name; the serve
// options between are the server's to read.
std::map<std::string, std::vector<std::string>> readGolden(const char *path) {
  std::ifstream file(path);
  if (!file)
    throw std::runtime_error(std::string("cannot read ") + path);
  std::map<std::string, std::vector<std::string>> golden;
  for (std::string line; std::getline(file, line);) {
    if (line.empty() || line.front() == '#')
      continue;
    const size_t options = line.find('|');
    const size_t arguments = line.find('|', options + 1);
    if (arguments == std::string::npos)
      throw std::runtime_error("golden line without its arguments: " + line);
    std::string name;
    std::istringstream(line.substr(0, options)) >> name;
    std::istringstream words(line.substr(arguments + 1));
    std::vector<std::string> values;
    for (std::string word; words >> word;)
      values.push_back(word);
    golden.emplace(std::move(name), std::move(values));
  }
  return golden;
}

// Every line the server writes reads as the server means it: what the
// engine reads with no options, with what the line changes and nothing else.
void testServerCommandLines(const char *path) {
  const ModelDirectory model;
  constexpr uint64_t kGiB = uint64_t{1} << 30;
  NativeArguments defaults;
  defaults.resources.modelRoot = std::filesystem::canonical(model.path());
  using Change = std::function<void(NativeArguments &)>;
  const std::map<std::string, Change> changes{
      {"defaults", [](NativeArguments &) {}},
      {"limits",
       [](NativeArguments &read) {
         read.maxContext = 102400;
         read.resources.maximumMemoryBytes = 32 * kGiB;
       }},
      // No quota is the automatic one.
      {"disk_auto", [](NativeArguments &) {}},
      {"disk_off", [](NativeArguments &read) { read.resources.cacheDisk = {}; }},
      {"disk", [](NativeArguments &read) { read.resources.cacheDisk = {.bytes = 5 * kGiB}; }},
      {"disk_writes", [](NativeArguments &read) { read.resources.cacheDiskWritesPerDay = 200 * kGiB; }},
      {"history_spacing", [](NativeArguments &read) { read.resources.cacheHistorySpacingTokens = 16384; }},
      {"persistent_auto", [](NativeArguments &read) { read.resources.persistentCache = true; }},
      {"persistent",
       [](NativeArguments &read) {
         read.resources.cacheDisk = {.bytes = 5 * kGiB};
         read.resources.persistentCache = true;
       }},
      {"persistent_dir",
       [](NativeArguments &read) {
         read.resources.cacheDisk = {.bytes = 5 * kGiB};
         read.resources.persistentCache = true;
         read.resources.cacheRoot = "/srv/cache";
       }},
      {"bf16", [](NativeArguments &read) { read.resources.kvFormat = kv::Format::BFloat16; }},
      {"nvfp4", [](NativeArguments &read) { read.resources.kvFormat = kv::Format::Nvfp4; }},
      {"q4_gs32_zpf16", [](NativeArguments &read) { read.resources.kvFormat = kv::Format::Q4; }},
      {"disk_bf16",
       [](NativeArguments &read) {
         read.resources.cacheDisk = {.bytes = 5 * kGiB};
         read.resources.kvFormat = kv::Format::BFloat16;
       }},
      {"state_bf16",
       [](NativeArguments &read) { read.resources.stateFormat = ops::GdnStateFormat::BFloat16; }},
      {"idle_release", [](NativeArguments &read) { read.resources.idleReleaseSeconds = 1800.0; }},
      {"idle_release_off",
       [](NativeArguments &read) {
         read.resources.idleReleaseSeconds = std::numeric_limits<double>::infinity();
       }},
      {"decode_share",
       [](NativeArguments &read) {
         read.resources.cacheDisk = {.bytes = 5 * kGiB};
         read.scheduling.decodeShare = 0.0;
       }},
      {"decode_gap", [](NativeArguments &read) { read.scheduling.decodeGapMilliseconds = 250.0; }},
      {"decode_gap_most", [](NativeArguments &read) { read.scheduling.decodeGapMilliseconds = 30000.0; }},
      {"decode_gap_default", [](NativeArguments &read) { read.scheduling.decodeGapMilliseconds = 500.0; }},
      {"gpu_share", [](NativeArguments &read) { read.gpuSharePercent = 60; }},
      {"gpu_share_default", [](NativeArguments &read) { read.gpuSharePercent = 100; }},
      {"image_patches", [](NativeArguments &read) { read.resources.maximumImagePatches = 4096; }},
      {"image_patches_rounded",
       [](NativeArguments &read) { read.resources.maximumImagePatches = 3904; }},
      // The server's default pixel limit is the engine's default limit of
      // 4194304 / (16 x 16) patches, so the server leaves it out.
      {"image_patches_default",
       [](NativeArguments &read) { read.resources.maximumImagePatches = 16384; }},
      // A family whose server takes video states its video format's most:
      // Muse Glimmer's 600 frames of 256 tokens of 56 x 56 RGB pixels.
      {"video_muse_glimmer", [](NativeArguments &read) { read.resources.maximumVideoBytes = 1'445'068'800; }},
      {"idle_sleep", [](NativeArguments &read) { read.preventIdleSleep = false; }},
      {"disable_ane", [](NativeArguments &read) { read.resources.aneFfn.enabled = false; }},
      {"recalibrate_ane", [](NativeArguments &read) { read.resources.aneFfn.recalibrate = true; }},
      {"activations_bf16", [](NativeArguments &read) { read.resources.int8Activations = ops::Int8Activations::Off; }},
      {"verify_rows_all", [](NativeArguments &read) { read.resources.verifyRows = model::VerifyRows::All; }},
      // The defaults the server leaves out are the engine's: each meaning
      // names the value, so a change of the engine's default fails it.
      {"verify_rows_auto", [](NativeArguments &read) { read.resources.verifyRows = model::VerifyRows::Auto; }},
      {"activations_auto", [](NativeArguments &read) { read.resources.int8Activations = ops::Int8Activations::On; }},
      {"max_concurrent_requests", [](NativeArguments &read) { read.resources.lanes = 64; }},
      {"max_concurrent_requests_default", [](NativeArguments &read) { read.resources.lanes = 4; }},
      {"kv_format_default", [](NativeArguments &read) { read.resources.kvFormat = kv::Format::Int8; }},
      {"state_format_default",
       [](NativeArguments &read) { read.resources.stateFormat = ops::GdnStateFormat::Float32; }},
      {"cached_states_exact", [](NativeArguments &read) { read.resources.exactCachedStates = true; }},
      {"cached_states_default", [](NativeArguments &read) { read.resources.exactCachedStates = false; }},
      {"weights_auto", [](NativeArguments &read) { read.resources.weights = model::gguf::Float16Weights::Q8_0; }},
      {"weights_default",
       [](NativeArguments &read) { read.resources.weights = model::gguf::Float16Weights::Published; }},
      // A relaunch asks for the first engine's context beside that engine's
      // MAX_CONTEXT: it is planned as that engine was, and serves what its
      // plan holds of the context.
      {"relaunch", [](NativeArguments &read) { read.resources.relaunchContext = 61433; }},
      {"relaunch_limits",
       [](NativeArguments &read) {
         read.maxContext = 102400;
         read.resources.relaunchContext = 61433;
         read.resources.maximumMemoryBytes = 32 * kGiB;
       }},
      // Past the native window, YaRN by the context over it.
      {"yarn",
       [](NativeArguments &read) {
         read.maxContext = 1000000;
         read.resources.model.ropeScaling = {3.814697265625, 262144};
       }},
      {"yarn_double",
       [](NativeArguments &read) {
         read.maxContext = 524288;
         read.resources.model.ropeScaling = {2.0, 262144};
       }},
      {"ple_memory", [](NativeArguments &read) { read.resources.pleMemory = {StreamedSetting::Mode::Size, 2 * kGiB}; }},
      {"ple_memory_off", [](NativeArguments &read) { read.resources.pleMemory = {StreamedSetting::Mode::Off, 0}; }},
      {"ple_file_cache", [](NativeArguments &read) { read.resources.pleFileCache = model::TableFileCache::On; }},
      {"ple_file_cache_off", [](NativeArguments &read) { read.resources.pleFileCache = model::TableFileCache::Off; }},
      {"ple_file_cache_default",
       [](NativeArguments &read) { read.resources.pleFileCache = model::TableFileCache::Auto; }},
      {"expert_memory",
       [](NativeArguments &read) { read.resources.expertMemory = {StreamedSetting::Mode::Size, 16 * kGiB}; }},
      {"expert_memory_off",
       [](NativeArguments &read) { read.resources.expertMemory = {StreamedSetting::Mode::Off, 0}; }},
      // Auto is the engine's default, which the server leaves out.
      {"expert_memory_auto", [](NativeArguments &) {}},
      {"expert_file_cache", [](NativeArguments &read) { read.resources.expertFileCache = true; }},
      {"expert_file_cache_off", [](NativeArguments &) {}},
      {"sparse_kv_memory", [](NativeArguments &read) { read.resources.sparseKvMemory = 1200 * (kGiB >> 10); }},
  };
  // Every field but the model inspected from the directory, whose RoPE
  // scaling MAX_CONTEXT sets.
  const auto same = [](const NativeArguments &read, const NativeArguments &meant) {
    const engine::RuntimeResourcesConfig &a = read.resources, &b = meant.resources;
    return read.maxContext == meant.maxContext && read.gpuSharePercent == meant.gpuSharePercent &&
           read.scheduling.decodeShare == meant.scheduling.decodeShare &&
           read.scheduling.decodeGapMilliseconds == meant.scheduling.decodeGapMilliseconds &&
           read.preventIdleSleep == meant.preventIdleSleep &&
           a.modelRoot == b.modelRoot && a.model.ropeScaling == b.model.ropeScaling &&
           a.relaunchContext == b.relaunchContext && a.maximumMemoryBytes == b.maximumMemoryBytes &&
           a.cacheDisk.automatic == b.cacheDisk.automatic && a.cacheDisk.bytes == b.cacheDisk.bytes &&
           a.cacheDiskWritesPerDay == b.cacheDiskWritesPerDay &&
           a.cacheHistorySpacingTokens == b.cacheHistorySpacingTokens &&
           a.persistentCache == b.persistentCache && a.cacheRoot == b.cacheRoot &&
           a.kvFormat == b.kvFormat && a.stateFormat == b.stateFormat &&
           a.exactCachedStates == b.exactCachedStates && a.maximumImagePatches == b.maximumImagePatches &&
           a.maximumVideoBytes == b.maximumVideoBytes && a.idleReleaseSeconds == b.idleReleaseSeconds &&
           a.aneFfn.enabled == b.aneFfn.enabled && a.aneFfn.recalibrate == b.aneFfn.recalibrate &&
           a.pleMemory == b.pleMemory && a.pleFileCache == b.pleFileCache &&
           a.expertMemory == b.expertMemory && a.expertFileCache == b.expertFileCache &&
           a.sparseKvMemory == b.sparseKvMemory && a.kvSpillAlways == b.kvSpillAlways &&
           a.verifyRows == b.verifyRows && a.int8Activations == b.int8Activations &&
           a.weights == b.weights && a.lanes == b.lanes;
  };
  const auto golden = readGolden(path);
  require(golden.size() == changes.size(),
          "a golden command line has no meaning to check, or a meaning no line");
  for (const auto &[name, arguments] : golden) {
    const auto change = changes.find(name);
    require(change != changes.end(), "the golden command line " + name + " has no meaning");
    NativeArguments meant = defaults;
    change->second(meant);
    require(same(parse(model, arguments), meant),
            "the engine did not read the server's " + name + " command line as "
            "the server means it");
  }
}

// The Neural Engine split is on unless --ane off turns it off; --ane on, which
// the server never writes, keeps it on.
void testNeuralEngine() {
  const ModelDirectory model;
  require(parse(model, {"auto", "auto"}).resources.aneFfn.enabled &&
              parse(model, {"auto", "auto", "--ane", "on"}).resources.aneFfn.enabled &&
              !parse(model, {"auto", "auto", "--ane", "off"}).resources.aneFfn.enabled,
          "--ane did not reach the arguments as given");
}

// Activations may round to int8 under --activations auto and stay bf16 under
// --activations bf16; without the option the arguments name neither, and the
// model's family gives its default (ModelDescriptor::activations).
void testInt8Activations() {
  const ModelDirectory model;
  const auto activations = [&](const std::vector<std::string> &arguments) {
    return parse(model, arguments).resources.int8Activations;
  };
  require(!activations({"auto", "auto"}) &&
              activations({"auto", "auto", "--activations", "auto"}) == ops::Int8Activations::On &&
              activations({"auto", "auto", "--activations", "bf16"}) == ops::Int8Activations::Off,
          "--activations did not reach the arguments as given");
}

// --verify-rows auto, which the server never writes, is the engine's rule.
void testVerifyRows() {
  const ModelDirectory model;
  require(parse(model, {"auto", "auto"}).resources.verifyRows == model::VerifyRows::Auto &&
              parse(model, {"auto", "auto", "--verify-rows", "auto"}).resources.verifyRows == model::VerifyRows::Auto,
          "--verify-rows auto was not the engine's rule");
}

// --ple-file-cache is auto unless given, the engine's as the server's: an
// MLX checkpoint's table reads through the file cache on a Mac of 48 GiB or
// more, and a GGUF's table, or any table on a smaller Mac, as off
// (model::tableFileCacheOf). The Mac's memory is given, not read.
void testPleFileCacheDefault() {
  const ModelDirectory model;
  constexpr uint64_t kGiB = uint64_t{1} << 30;
  using enum model::TableFileCache;
  require(!parse(model, {"auto", "auto"}).resources.expertFileCache &&
              !parse(model, {"auto", "auto", "--expert-file-cache", "off"}).resources.expertFileCache &&
              !engine::RuntimeResourcesConfig{}.expertFileCache && !model::ModelLoadOptions{}.expertFileCache,
          "--expert-file-cache must default to off");
  const model::TableFileCache asked = parse(model, {"auto", "auto"}).resources.pleFileCache;
  require(asked == Auto && engine::RuntimeResourcesConfig{}.pleFileCache == Auto &&
              model::ModelLoadOptions{}.tableFileCache == Auto,
          "--ple-file-cache is not auto unless given");
  for (const uint64_t memory : {48 * kGiB, 64 * kGiB, 128 * kGiB})
    require(model::tableFileCacheOf(asked, true, memory) == Auto,
            "by default an MLX table read uncached on a Mac of 48 GiB or more");
  for (const uint64_t memory : {48 * kGiB - 16384, 36 * kGiB, 24 * kGiB, 16 * kGiB})
    require(model::tableFileCacheOf(asked, true, memory) == Off,
            "by default an MLX table read through the file cache on a Mac under 48 GiB");
  for (const uint64_t memory : {16 * kGiB, 48 * kGiB, 128 * kGiB})
    require(model::tableFileCacheOf(asked, false, memory) == Off,
            "by default a GGUF's table read through the file cache");
}

// The stores' memory is the planner's unless set, which the server writes
// only for off or a size; --kv-spill always, which only validation passes,
// spills every request of a target that can.
void testStreamedMemoryAndSpill() {
  const ModelDirectory model;
  const NativeArguments automatic =
      parse(model, {"auto", "auto", "--expert-memory", "auto", "--ple-memory", "auto", "--sparse-kv-memory", "auto"});
  require(automatic.resources.expertMemory == StreamedSetting{} && automatic.resources.pleMemory == StreamedSetting{} &&
              !automatic.resources.sparseKvMemory && !automatic.resources.kvSpillAlways,
          "auto did not leave the stores to the planner");
  require(parse(model, {"auto", "auto", "--kv-spill", "always"}).resources.kvSpillAlways,
          "--kv-spill always was not read");
}

// A command line the server never writes is refused with what is wrong.
void testRefusals() {
  const ModelDirectory model;
  const auto refuses = [&](const std::vector<std::string> &arguments,
                           std::string_view expected) {
    rejects([&] { static_cast<void>(parse(model, arguments)); }, expected,
            "the engine read a command line it must refuse");
  };
  refuses({"auto", "auto", "--kv-format", "fp16"},
          "--kv-format requires int8, bf16, nvfp4 or q4_gs32_zpf16");
  // An option's missing value fails its check.
  refuses({"auto", "auto", "--kv-format"}, "--kv-format requires int8, bf16, nvfp4 or q4_gs32_zpf16");
  refuses({"auto", "auto", "--state-format", "fp16"},
          "--state-format requires fp32 or bf16");
  refuses({"auto", "auto", "--state-format"}, "--state-format requires fp32 or bf16");
  refuses({"auto", "auto", "--cached-states", "fp32"}, "--cached-states requires int8 or exact");
  for (const char *share : {"-1", "nan", "inf", "half"})
    refuses({"auto", "auto", "--decode-share", share},
            "--decode-share requires a nonnegative number");
  for (const char *gap : {"0", "-250", "nan", "inf", "soon", "", "37.5", "30001", "1e300", "1e-300", "5e-324"})
    refuses({"auto", "auto", "--decode-gap", gap}, "--decode-gap requires whole milliseconds in [1, 30000]");
  for (const char *percent : {"49", "10", "9", "101", "0", "60.5", "-60", ""})
    refuses({"auto", "auto", "--gpu-share", percent}, "--gpu-share requires a percent in [50, 100]");
  for (const uint32_t percent : {50U, 75U, 100U})
    require(parse(model, {"auto", "auto", "--gpu-share", std::to_string(percent)}).gpuSharePercent == percent,
            "--gpu-share " + std::to_string(percent) + " was not read");
  for (const char *patches : {"0", "6", "16388"})
    refuses({"auto", "auto", "--max-image-patches", patches},
            "--max-image-patches requires a positive multiple of 4");
  for (const char *bytes : {"0", "-1", "1.5G", ""})
    refuses({"auto", "auto", "--max-video-bytes", bytes}, "--max-video-bytes requires a positive integer byte count");
  // The server passes seconds: a duration's unit is its to resolve.
  for (const char *release : {"0", "-1", "30m", "inf"})
    refuses({"auto", "auto", "--idle-release", release},
            "--idle-release requires off or a positive number of seconds");
  refuses({"auto", "auto", "--idle-sleep", "never"},
          "--idle-sleep requires prevent or allow");
  refuses({"auto", "auto", "--ane", "gpu"}, "--ane requires on or off");
  refuses({"auto", "auto", "--ane-calibration", "on"}, "--ane-calibration requires again");
  for (const char *value : {"on", "off", "BF16", ""})
    refuses({"auto", "auto", "--activations", value}, "--activations requires auto or bf16");
  for (const char *value : {"q8", "published", "16", "AUTO", "bf16", ""})
    refuses({"auto", "auto", "--weights", value}, "--weights requires original or auto");
  for (const char *requests : {"0", "65", "-1", "eight", ""})
    refuses({"auto", "auto", "--max-concurrent-requests", requests},
            "--max-concurrent-requests requires an integer in [1, 64]");
  for (const char *rows : {"budget", "every", "ALL", ""})
    refuses({"auto", "auto", "--verify-rows", rows}, "--verify-rows requires auto or all");
  // The server passes bytes, auto or off.
  for (const char *size : {"0", "2G", "OFF", ""})
    refuses({"auto", "auto", "--ple-memory", size}, "--ple-memory requires a positive byte count, auto or off");
  for (const char *value : {"AUTO", "ON", "1", ""})
    refuses({"auto", "auto", "--ple-file-cache", value}, "--ple-file-cache requires on, off or auto");
  for (const char *value : {"auto", "ON", "true", ""})
    refuses({"auto", "auto", "--expert-file-cache", value}, "--expert-file-cache requires on or off");
  for (const char *size : {"0", "16G", "Auto", ""})
    refuses({"auto", "auto", "--expert-memory", size},
            "--expert-memory requires a positive byte count, auto or off");
  for (const char *size : {"0", "off", "1200M", ""})
    refuses({"auto", "auto", "--sparse-kv-memory", size}, "--sparse-kv-memory requires a positive byte count or auto");
  for (const char *spill : {"never", "auto", ""})
    refuses({"auto", "auto", "--kv-spill", spill}, "--kv-spill requires always");
  refuses({"auto", "auto", "--kv-window-trim", "off"}, "unexpected argument --kv-window-trim");
  refuses({"auto", "auto", "--persistent-cache", "yes"}, "--persistent-cache requires on or off");
  refuses({"auto", "auto", "0", "--persistent-cache", "on"},
          "--persistent-cache requires an SSD cache, which MAX_CACHE_DISK_BYTES 0 turns off");
  refuses({"auto", "auto", "5368709120", "--cache-dir", "/srv/cache"},
          "--cache-dir requires --persistent-cache on");
  refuses({"auto", "auto", "5368709120", "--persistent-cache", "on", "--cache-dir", ""},
          "--cache-dir requires a directory");
  refuses({"auto", "auto", "5G"},
          "MAX_CACHE_DISK_BYTES must be a nonnegative integer");
  for (const char *writes : {"200G", "-1", "1.5", ""})
    refuses({"auto", "auto", "5368709120", "--max-cache-disk-writes", writes},
            "--max-cache-disk-writes requires a nonnegative integer byte count");
  refuses({"auto", "auto", "0", "--max-cache-disk-writes", "214748364800"},
          "--max-cache-disk-writes requires an SSD cache, which MAX_CACHE_DISK_BYTES 0 turns off");
  require(parse(model, {"auto", "auto", "5368709120", "--max-cache-disk-writes", "0"})
                  .resources.cacheDiskWritesPerDay == 0,
          "--max-cache-disk-writes 0 set a write budget");
  for (const char *spacing : {"4095", "0", "16K", "-1", ""})
    refuses({"auto", "auto", "--cache-history-spacing", spacing},
            "--cache-history-spacing requires a token count of at least 4096");
  refuses({"auto", "auto", "0", "--cache-history-spacing", "16384"},
          "--cache-history-spacing requires an SSD cache, which MAX_CACHE_DISK_BYTES 0 turns off");
  require(parse(model, {"auto", "auto", "--cache-history-spacing", "4096"}).resources.cacheHistorySpacingTokens == 4096,
          "--cache-history-spacing did not take its floor");
  refuses({"auto", "auto", "--max-memory", "32G"},
          "unexpected argument --max-memory");
  for (const char *memory : {"0", "32G", "-1"})
    refuses({"auto", memory}, "MAX_MEMORY_BYTES must be auto or a positive integer");
  // MAX_CONTEXT serves the model as it is up to its native window, and past
  // it with YaRN by the context over the native window, up to the 1,010,000
  // tokens Qwen validates.
  const std::string maximum = std::to_string(
      model::inspectModelRoot(model.path()).capabilities.maximumContextTokens);
  for (const char *context : {"0", "-1", "100K", "1M", ""})
    refuses({context, "auto"}, "MAX_CONTEXT must be auto or a positive integer");
  refuses({"1010001", "auto"}, "MAX_CONTEXT: Qwen3.8-27B serves at most 1010000 tokens of context");
  const NativeArguments native = parse(model, {maximum, "auto"});
  require(native.maxContext == 262144 && !native.resources.model.ropeScaling.yarn() &&
              native.resources.model.capabilities.maximumContextTokens == 262144,
          "the native window was not served as it is");
  for (const auto [context, factor] : {std::pair{262'145U, 1.000003814697265625}, {524'288U, 2.0},
                                       {1'000'000U, 3.814697265625}, {1'010'000U, 3.85284423828125}}) {
    const NativeArguments stretched = parse(model, {std::to_string(context), "auto"});
    require(stretched.maxContext == context && stretched.resources.model.capabilities.maximumContextTokens == context &&
                stretched.resources.model.ropeScaling == model::RopeScaling{factor, 262144},
            "MAX_CONTEXT " + std::to_string(context) + " was not served with YaRN by its ratio to the native window");
  }
  // A relaunch's context is one its first engine served: at most MAX_CONTEXT,
  // and without it at most the model holds; auto never serves it with YaRN.
  for (const std::string &context : {std::string("0"), std::string("auto"), std::string("100K"),
                                     std::to_string(std::stoull(maximum) + 1), std::string()})
    refuses({"auto", "auto", "--relaunch-context", context},
            "--relaunch-context requires an integer in [1, " + maximum + "]");
  refuses({"auto", "auto", "--relaunch-context"},
          "--relaunch-context requires an integer in [1, " + maximum + "]");
  refuses({"102400", "auto", "--relaunch-context", "102401"},
          "--relaunch-context requires an integer in [1, 102400]");
  require(parse(model, {"auto", "auto", "--relaunch-context", maximum}).resources.relaunchContext ==
              std::stoul(maximum),
          "the model's whole context was refused a relaunch");

  const auto commandRefused = [](const std::vector<std::string> &command,
                                 std::string_view expected) {
    rejects([&] { static_cast<void>(parseCommand(command)); }, expected,
            "the engine ran a command it must refuse");
  };
  commandRefused({"serve-native", model.path().string(), "auto"},
                 "serve-native requires MODEL_DIRECTORY, MAX_CONTEXT and MAX_MEMORY_BYTES");
  commandRefused({"serve-native", (model.path() / "missing").string(), "auto", "auto"},
                 "MODEL_DIRECTORY must name an existing directory");
  const test::TemporaryDirectory empty("splash-native-arguments-empty");
  commandRefused({"serve-native", empty.path().string(), "auto", "auto"},
                 "MODEL_DIRECTORY must hold the model's target/ and draft/ directories");

  // A resident root with a truncated GGUF or invalid params.json fails as ModelRootError.
  const test::TemporaryDirectory resident("splash-native-arguments-resident");
  std::filesystem::create_directories(resident.path() / "target");
  {
    std::ofstream config(resident.path() / "config.json");
    config << R"({"model_type":"nemochonk"})";
  }
  {
    std::ofstream gguf(resident.path() / "target/model.gguf", std::ios::binary);
    gguf.write("GGUF\x03\x00\x00\x00", 8);
  }
  bool threwModelRoot = false;
  try {
    static_cast<void>(parseCommand({"serve-native", resident.path().string(), "8192", "auto"}));
  } catch (const splash::engine::ModelRootError &error) {
    threwModelRoot = std::string_view(error.what()).find("GGUF") != std::string_view::npos;
  }
  require(threwModelRoot, "truncated resident GGUF did not throw ModelRootError");
  std::filesystem::remove(resident.path() / "target/model.gguf");
  {
    std::ofstream params(resident.path() / "target/params.json");
    params << R"({"dim":)";
  }
  threwModelRoot = false;
  try {
    static_cast<void>(parseCommand({"serve-native", resident.path().string(), "8192", "auto"}));
  } catch (const splash::engine::ModelRootError &) {
    threwModelRoot = true;
  }
  require(threwModelRoot, "truncated resident params.json did not throw ModelRootError");
}

// Resident file prevalidation checks target files and external DFlash2 draft
// checkpoints on CPU, independent of Metal availability or physical memory.
void testResidentValidateFiles() {
  const test::TemporaryDirectory resident("splash-resident-validate-files");
  const auto target = resident.path() / "target";
  const auto draft = resident.path() / "draft";
  std::filesystem::create_directories(target);
  std::filesystem::create_directories(draft);

  // Valid GGUF v3 header with no metadata or tensors.
  {
    std::ofstream gguf(target / "model.gguf", std::ios::binary);
    const char header[24] = {'G', 'G', 'U', 'F', 3, 0, 0, 0};
    gguf.write(header, sizeof(header));
  }
  rejects([&] { model::NemoChonk::validateFiles(target, std::nullopt, false); }, "",
          "minimal GGUF header without tensors passed resident prevalidation");

  // Valid GGUF v3 header declaring one 1024-byte F32 tensor whose payload runs past EOF.
  {
    std::ofstream gguf(target / "model.gguf", std::ios::binary | std::ios::trunc);
    const auto writeU32 = [&](uint32_t v) { gguf.write(reinterpret_cast<const char *>(&v), sizeof(v)); };
    const auto writeU64 = [&](uint64_t v) { gguf.write(reinterpret_cast<const char *>(&v), sizeof(v)); };
    gguf.write("GGUF", 4);
    writeU32(3);
    writeU64(1);
    writeU64(0);
    writeU64(1);
    gguf.write("x", 1);
    writeU32(1);
    writeU64(256);
    writeU32(0);
    writeU64(0);
  }
  rejects([&] { model::NemoChonk::validateFiles(target, std::nullopt, false); }, "",
          "GGUF with truncated tensor payload passed resident prevalidation");

  // Valid DFlash2 draft config.json with missing, empty, or truncated safetensors weights
  // must fail during prevalidation before memory admission.
  test::writeFile(draft / "config.json",
                  R"({"architectures":["DFlash2DraftModel"],"hidden_size":3072,"vocab_size":262144,)"
                  R"("head_dim":128,"sliding_window":2048,"rms_norm_eps":1e-6,"hidden_act":"silu",)"
                  R"("attention_bias":false,"tie_word_embeddings":false,"num_hidden_layers":5,)"
                  R"("intermediate_size":6144,"num_attention_heads":16,"num_key_value_heads":2,)"
                  R"("is_causal":false,"layer_types":["sliding_attention","sliding_attention",)"
                  R"("sliding_attention","sliding_attention","sliding_attention"],)"
                  R"("rope_parameters":{"rope_type":"default","rope_theta":10000.0},)"
                  R"("dflash_config":{"block_size":8,"conv_group_size":16,"conv_kernel_size":2,)"
                  R"("selector_rank":256,"selector_top_k":16,"mask_token_id":500,)"
                  R"("target_layer_ids":[5,21,39,57,72]}})");

  rejects([&] { model::NemoChonk::validateFiles(target, draft, false); }, "safetensors",
          "valid draft config with missing safetensors weights passed resident prevalidation");

  {
    std::ofstream st(draft / "model.safetensors", std::ios::binary | std::ios::trunc);
    const uint64_t headerLen = 2;
    st.write(reinterpret_cast<const char *>(&headerLen), sizeof(headerLen));
    st.write("{}", 2);
  }
  rejects([&] { model::NemoChonk::validateFiles(target, draft, false); }, "layers.0.input_layernorm.weight",
          "valid draft config with empty safetensors weights passed resident prevalidation");

  {
    std::ofstream st(draft / "model.safetensors", std::ios::binary | std::ios::trunc);
    const std::string header =
        R"({"layers.0.input_layernorm.weight":{"dtype":"BF16","shape":[3072],"data_offsets":[0,6144]}})";
    const uint64_t headerLen = header.size();
    st.write(reinterpret_cast<const char *>(&headerLen), sizeof(headerLen));
    st.write(header.data(), static_cast<std::streamsize>(header.size()));
  }
  rejects([&] { model::NemoChonk::validateFiles(target, draft, false); }, "safetensors",
          "valid draft config with truncated safetensors payload passed resident prevalidation");
}

} // namespace

// A relaunch of a server started with --max-context keeps it as MAX_CONTEXT
// beside the first engine's context, so that it is planned as that engine
// was (RuntimeResources::create) and serves the model as that engine did,
// with YaRN past the native window.
void testARelaunchKeepsItsFirstEnginesMaxContext() {
  const ModelDirectory model;
  const NativeArguments relaunch = parse(model, {"1000000", "auto", "--relaunch-context", "1000000"});
  require(relaunch.maxContext == 1'000'000 && relaunch.resources.relaunchContext == 1'000'000 &&
              relaunch.resources.model.ropeScaling == model::RopeScaling{3.814697265625, 262144} &&
              relaunch.resources.model.capabilities.maximumContextTokens == 1'000'000,
          "a relaunch of a --max-context past the native window lost it or its YaRN");
  const NativeArguments native = parse(model, {"102400", "auto", "--relaunch-context", "102400"});
  require(native.maxContext == 102400 && native.resources.relaunchContext == 102400 &&
              !native.resources.model.ropeScaling.yarn(),
          "a relaunch of a --max-context within the native window lost it, or was served with YaRN");
}

int main(int argc, char **argv) {
  if (argc != 3) {
    std::cerr << "usage: " << argv[0] << " native_command_golden.txt MODEL_CONFIGS\n";
    return 2;
  }
  modelConfigs = argv[2];
  try {
    testServerCommandLines(argv[1]);
    testNeuralEngine();
    testInt8Activations();
    testVerifyRows();
    testPleFileCacheDefault();
    testStreamedMemoryAndSpill();
    testRefusals();
    testResidentValidateFiles();
    testARelaunchKeepsItsFirstEnginesMaxContext();
    std::cout << "native arguments tests passed\n";
    return EXIT_SUCCESS;
  } catch (const std::exception &error) {
    std::cerr << "native arguments tests failed: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
}
