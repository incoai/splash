// The serve-native command lines the server writes, as the engine reads them
// (native_command_golden.txt), and the ones the engine refuses.

#include "TestChecks.hpp"
#include "TestFiles.hpp"
#include "engine/NativeArguments.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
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

// A model directory the engine accepts for a GGUF target: as ModelDirectory's,
// of a Qwen3.8-Flash-Next whose GGUF the inspection reads no part of (its
// target/ stays empty; the plan reads the GGUF at load, not at inspection).
class GgufModelDirectory final {
public:
  GgufModelDirectory() {
    for (const char *directory : {"target", "draft"})
      std::filesystem::create_directory(path() / directory);
    test::writeFile(path() / "model.json",
                    R"({"version":1,"model":"unsloth/Qwen3.8-Flash-Next-GGUF",)"
                    R"("target_format":"gguf","vision_format":"none"})");
    const std::filesystem::path configs = modelConfigs / "qwen3.8-flash-next";
    std::filesystem::copy_file(configs / "config.json", path() / "config.json");
    std::filesystem::copy_file(configs / "draft" / "config.json", path() / "draft" / "config.json");
  }

  [[nodiscard]] const std::filesystem::path &path() const noexcept {
    return directory_.path();
  }

private:
  test::TemporaryDirectory directory_{"splash-native-arguments-gguf"};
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

NativeArguments parse(const GgufModelDirectory &model,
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
  defaults.modelRoot = std::filesystem::canonical(model.path());
  using Change = std::function<void(NativeArguments &)>;
  const std::map<std::string, Change> changes{
      {"defaults", [](NativeArguments &) {}},
      {"limits",
       [](NativeArguments &read) {
         read.maxContext = 102400;
         read.maxMemoryBytes = 32 * kGiB;
       }},
      // No quota is the automatic one.
      {"disk_auto", [](NativeArguments &) {}},
      {"disk_off", [](NativeArguments &read) { read.maxCacheDisk = {}; }},
      {"disk", [](NativeArguments &read) { read.maxCacheDisk = {.bytes = 5 * kGiB}; }},
      {"disk_writes", [](NativeArguments &read) { read.maxCacheDiskWritesBytes = 200 * kGiB; }},
      {"history_spacing", [](NativeArguments &read) { read.cacheHistorySpacingTokens = 16384; }},
      {"persistent_auto", [](NativeArguments &read) { read.persistentCache = true; }},
      {"persistent",
       [](NativeArguments &read) {
         read.maxCacheDisk = {.bytes = 5 * kGiB};
         read.persistentCache = true;
       }},
      {"persistent_dir",
       [](NativeArguments &read) {
         read.maxCacheDisk = {.bytes = 5 * kGiB};
         read.persistentCache = true;
         read.cacheRoot = "/srv/cache";
       }},
      {"bf16", [](NativeArguments &read) { read.kvFormat = kv::Format::BFloat16; }},
      {"disk_bf16",
       [](NativeArguments &read) {
         read.maxCacheDisk = {.bytes = 5 * kGiB};
         read.kvFormat = kv::Format::BFloat16;
       }},
      {"state_bf16",
       [](NativeArguments &read) { read.stateFormat = ops::GdnStateFormat::BFloat16; }},
      {"idle_release", [](NativeArguments &read) { read.idleReleaseSeconds = 1800.0; }},
      {"idle_release_off",
       [](NativeArguments &read) {
         read.idleReleaseSeconds = std::numeric_limits<double>::infinity();
       }},
      {"decode_share",
       [](NativeArguments &read) {
         read.maxCacheDisk = {.bytes = 5 * kGiB};
         read.decodeShare = 0.0;
       }},
      {"image_patches", [](NativeArguments &read) { read.maxImagePatches = 4096; }},
      {"image_patches_rounded",
       [](NativeArguments &read) { read.maxImagePatches = 3904; }},
      // The server's default pixel limit is the engine's default limit of
      // 4194304 / (16 x 16) patches, so the server leaves it out.
      {"image_patches_default",
       [](NativeArguments &read) { read.maxImagePatches = 16384; }},
      {"idle_sleep", [](NativeArguments &read) { read.preventIdleSleep = false; }},
      {"disable_ane", [](NativeArguments &read) { read.neuralEngine = false; }},
      {"recalibrate_ane", [](NativeArguments &read) { read.recalibrateAne = true; }},
      {"activations_bf16", [](NativeArguments &read) { read.int8Activations = ops::Int8Activations::Off; }},
      {"verify_rows_all", [](NativeArguments &read) { read.verifyRows = model::VerifyRows::All; }},
      // The defaults the server leaves out are the engine's: each meaning
      // names the value, so a change of the engine's default fails it.
      {"verify_rows_auto", [](NativeArguments &read) { read.verifyRows = model::VerifyRows::Auto; }},
      {"activations_auto", [](NativeArguments &read) { read.int8Activations = ops::Int8Activations::On; }},
      {"max_concurrent_requests", [](NativeArguments &read) { read.lanes = 8; }},
      {"max_concurrent_requests_default", [](NativeArguments &read) { read.lanes = 4; }},
      {"kv_format_default", [](NativeArguments &read) { read.kvFormat = kv::Format::Int8; }},
      {"state_format_default",
       [](NativeArguments &read) { read.stateFormat = ops::GdnStateFormat::Float32; }},
      {"cached_states_exact", [](NativeArguments &read) { read.exactCachedStates = true; }},
      {"cached_states_default", [](NativeArguments &read) { read.exactCachedStates = false; }},
      {"weights_auto", [](NativeArguments &read) { read.weights = model::gguf::Float16Weights::Q8_0; }},
      {"weights_default",
       [](NativeArguments &read) { read.weights = model::gguf::Float16Weights::Published; }},
      // A relaunch asks for the first engine's context beside that engine's
      // MAX_CONTEXT: it is planned as that engine was, and serves what its
      // plan holds of the context.
      {"relaunch", [](NativeArguments &read) { read.relaunchContext = 61433; }},
      {"relaunch_limits",
       [](NativeArguments &read) {
         read.maxContext = 102400;
         read.relaunchContext = 61433;
         read.maxMemoryBytes = 32 * kGiB;
       }},
      // Past the native window, YaRN by the context over it.
      {"yarn",
       [](NativeArguments &read) {
         read.maxContext = 1000000;
         read.model.ropeScaling = {3.814697265625, 262144};
       }},
      {"yarn_double",
       [](NativeArguments &read) {
         read.maxContext = 524288;
         read.model.ropeScaling = {2.0, 262144};
       }},
      {"ple_memory", [](NativeArguments &read) { read.pleMemory = {StreamedSetting::Mode::Size, 2 * kGiB}; }},
      {"ple_memory_off", [](NativeArguments &read) { read.pleMemory = {StreamedSetting::Mode::Off, 0}; }},
      {"expert_memory",
       [](NativeArguments &read) { read.expertMemory = {StreamedSetting::Mode::Size, 16 * kGiB}; }},
      {"expert_memory_off", [](NativeArguments &read) { read.expertMemory = {StreamedSetting::Mode::Off, 0}; }},
      // Auto is the engine's default, which the server leaves out.
      {"expert_memory_auto", [](NativeArguments &) {}},
      {"sparse_kv_memory", [](NativeArguments &read) { read.sparseKvMemory = 1200 * (kGiB >> 10); }},
  };
  // Every field but the model inspected from the directory, whose RoPE
  // scaling MAX_CONTEXT sets.
  const auto same = [](const NativeArguments &read, const NativeArguments &meant) {
    return read.modelRoot == meant.modelRoot && read.maxContext == meant.maxContext &&
           read.model.ropeScaling == meant.model.ropeScaling &&
           read.relaunchContext == meant.relaunchContext &&
           read.maxMemoryBytes == meant.maxMemoryBytes &&
           read.maxCacheDisk.automatic == meant.maxCacheDisk.automatic &&
           read.maxCacheDisk.bytes == meant.maxCacheDisk.bytes &&
           read.maxCacheDiskWritesBytes == meant.maxCacheDiskWritesBytes &&
           read.cacheHistorySpacingTokens == meant.cacheHistorySpacingTokens &&
           read.persistentCache == meant.persistentCache && read.cacheRoot == meant.cacheRoot &&
           read.kvFormat == meant.kvFormat && read.stateFormat == meant.stateFormat &&
           read.exactCachedStates == meant.exactCachedStates &&
           read.decodeShare == meant.decodeShare &&
           read.maxImagePatches == meant.maxImagePatches &&
           read.idleReleaseSeconds == meant.idleReleaseSeconds &&
           read.preventIdleSleep == meant.preventIdleSleep &&
           read.neuralEngine == meant.neuralEngine && read.recalibrateAne == meant.recalibrateAne &&
           read.pleMemory == meant.pleMemory &&
           read.expertMemory == meant.expertMemory && read.sparseKvMemory == meant.sparseKvMemory &&
           read.kvSpillAlways == meant.kvSpillAlways &&
           read.verifyRows == meant.verifyRows && read.int8Activations == meant.int8Activations &&
           read.weights == meant.weights && read.lanes == meant.lanes;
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
  require(parse(model, {"auto", "auto"}).neuralEngine &&
              parse(model, {"auto", "auto", "--ane", "on"}).neuralEngine &&
              !parse(model, {"auto", "auto", "--ane", "off"}).neuralEngine,
          "--ane did not reach the arguments as given");
}

// Activations may round to int8 under --activations auto and stay bf16 under
// --activations bf16; without the option the arguments name neither, and the
// model's family gives its default (ModelDescriptor::activations).
void testInt8Activations() {
  const ModelDirectory model;
  require(!parse(model, {"auto", "auto"}).int8Activations &&
              parse(model, {"auto", "auto", "--activations", "auto"}).int8Activations == ops::Int8Activations::On &&
              parse(model, {"auto", "auto", "--activations", "bf16"}).int8Activations == ops::Int8Activations::Off,
          "--activations did not reach the arguments as given");
}

// --verify-rows auto, which the server never writes, is the engine's rule.
void testVerifyRows() {
  const ModelDirectory model;
  require(parse(model, {"auto", "auto"}).verifyRows == model::VerifyRows::Auto &&
              parse(model, {"auto", "auto", "--verify-rows", "auto"}).verifyRows == model::VerifyRows::Auto,
          "--verify-rows auto was not the engine's rule");
}

// The stores' memory is the planner's unless set, which the server writes
// only for off or a size; --kv-spill always, which only validation passes,
// spills every request of a target that can.
void testStreamedMemoryAndSpill() {
  const ModelDirectory model;
  const NativeArguments automatic =
      parse(model, {"auto", "auto", "--expert-memory", "auto", "--ple-memory", "auto", "--sparse-kv-memory", "auto"});
  require(automatic.expertMemory == StreamedSetting{} && automatic.pleMemory == StreamedSetting{} &&
              !automatic.sparseKvMemory && !automatic.kvSpillAlways,
          "auto did not leave the stores to the planner");
  require(parse(model, {"auto", "auto", "--kv-spill", "always"}).kvSpillAlways, "--kv-spill always was not read");
}

// --expert-limit with --expert-importance keeps the first N ids of every
// layer's saliency-ordered importance lists, sorted and compacted into the
// indices the served model routes over (model::withExpertLimit), and holds
// the model to that count. The lists name the target's experts, once each.
void testExpertLimit() {
  const GgufModelDirectory model;
  const test::TemporaryDirectory temp("splash-native-arguments-experts");
  // A manifest of the target's 48 layers: layer L lists its 512 experts
  // rotated by L, so every layer's first ids differ from its neighbours'.
  const auto manifestOf = [](uint64_t experts, uint32_t layers, uint64_t shift) {
    std::string manifest = "{";
    for (uint32_t layer = 0; layer < layers; ++layer) {
      if (layer) manifest += ",";
      manifest += "\"" + std::to_string(layer) + "\":[";
      for (uint64_t id = 0; id < experts; ++id) {
        if (id) manifest += ",";
        manifest += std::to_string((id + layer + shift) % experts);
      }
      manifest += "]";
    }
    return manifest + "}";
  };
  const std::filesystem::path lists = temp.path() / "importance.json";
  test::writeFile(lists, manifestOf(512, 48, 0));
  test::writeFile(temp.path() / "wider.json", manifestOf(600, 48, 0));
  const std::filesystem::path shifted = temp.path() / "shifted.json";
  test::writeFile(shifted, manifestOf(512, 48, 1));

  const NativeArguments whole = parse(model, {"auto", "auto"});
  require(!whole.expertPrune && std::get<model::Qwen4ExpLayout>(whole.model.target).experts == 512,
          "a model without an expert limit serves all of its experts");
  const NativeArguments limited =
      parse(model, {"auto", "auto", "--expert-limit", "16", "--expert-importance", lists.string()});
  const auto kept = [](uint32_t from) {
    std::vector<uint32_t> ids(16);
    std::iota(ids.begin(), ids.end(), from);
    return ids;
  };
  require(limited.expertPrune && limited.expertPrune->limit == 16 && limited.expertPrune->fileExperts == 512 &&
              limited.expertPrune->keep.size() == 48 && limited.expertPrune->keep[0] == kept(0) &&
              limited.expertPrune->keep[1] == kept(1) && limited.expertPrune->keep[3] == kept(3) &&
              limited.expertPrune->source == lists,
          "the expert limit did not keep the first ids of every layer's list, sorted");
  require(std::get<model::Qwen4ExpLayout>(limited.model.target).experts == 16 &&
              limited.model.sourceIdentity != whole.model.sourceIdentity,
          "the expert limit did not hold the model to its count, or its manifest left no mark on the source");
  require(parse(model, {"auto", "auto", "--expert-limit", "512", "--expert-importance", lists.string()})
                  .expertPrune->limit == 512,
          "a limit of every expert was not served as the no-op cut it is");
  // Two manifests that keep different experts gather different rows, and do
  // not share a source identity: the weights' manifest and the caches'
  // namespaces take it (WeightFileRecord::contentIdentity).
  const NativeArguments other =
      parse(model, {"auto", "auto", "--expert-limit", "16", "--expert-importance", shifted.string()});
  require(other.expertPrune && other.expertPrune->keep[0] == kept(1) &&
              other.model.sourceIdentity != limited.model.sourceIdentity,
          "two manifests that keep different experts shared a source identity");

  const auto refuses = [&](const std::vector<std::string> &arguments, std::string_view expected) {
    rejects([&] { static_cast<void>(parse(model, arguments)); }, expected,
            "the engine read an expert limit it must refuse");
  };
  refuses({"auto", "auto", "--expert-limit", "16"},
          "--expert-limit needs the importance lists --expert-importance names");
  refuses({"auto", "auto", "--expert-importance", lists.string()},
          "--expert-importance needs the expert count --expert-limit keeps");
  for (const char *count : {"0", "-1", "eight", ""})
    refuses({"auto", "auto", "--expert-limit", count, "--expert-importance", lists.string()},
            "--expert-limit requires a positive expert count");
  refuses({"auto", "auto", "--expert-importance"}, "--expert-importance requires a file");
  // A count the family does not serve: below the experts each token takes, or
  // not whole tiles of the router's projection, or past the family's.
  refuses({"auto", "auto", "--expert-limit", "8", "--expert-importance", lists.string()},
          "expert limit: 8, Qwen3.8-Flash-Next a multiple of 8 from 16 to 512");
  refuses({"auto", "auto", "--expert-limit", "12", "--expert-importance", lists.string()},
          "expert limit: 12, Qwen3.8-Flash-Next a multiple of 8 from 16 to 512");
  refuses({"auto", "auto", "--expert-limit", "520", "--expert-importance", (temp.path() / "wider.json").string()},
          "expert limit: 520, Qwen3.8-Flash-Next a multiple of 8 from 16 to 512");
  // The manifest: missing, malformed, or not the target's experts once each.
  refuses({"auto", "auto", "--expert-limit", "16", "--expert-importance", (temp.path() / "missing.json").string()},
          "could not read expert importance manifest");
  test::writeFile(temp.path() / "broken.json", "{\"0\": [");
  refuses({"auto", "auto", "--expert-limit", "16", "--expert-importance", (temp.path() / "broken.json").string()},
          "could not parse expert importance manifest");
  const auto rejectsManifest = [&](const std::string &json, std::string_view expected) {
    const std::filesystem::path file = temp.path() / "case.json";
    test::writeFile(file, json);
    rejects([&] { static_cast<void>(parse(model, {"auto", "auto", "--expert-limit", "16", "--expert-importance", file.string()})); },
            expected, "the engine read an importance manifest it must refuse");
  };
  rejectsManifest("{}", "expert importance manifest holds no layer");
  rejectsManifest(R"({"0": [1, 1, 2]})", "expert importance manifest layer 0 holds a duplicate id 1");
  rejectsManifest(R"({"0": [0, 1, 5], "1": [0, 1, 2]})", "expert importance manifest layer 0 holds id 5, past its 3 experts");
  rejectsManifest(R"({"0": [0, 1], "1": [0, 1, 2]})", "expert importance manifest layer 1 holds 3 ids, the manifest's layers hold 2");
  rejectsManifest(manifestOf(16, 47, 0), "expert importance manifest holds no list for layer 47");
  rejectsManifest(R"({"48": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]})",
                  "expert importance manifest holds a key past the target's 48 layers: 48");
  rejectsManifest(R"({"0": "experts"})", "expert importance manifest layer 0 must be an array");
  rejectsManifest(R"({"0": [0, 1.5]})", "expert importance manifest layer 0 must be a whole number");
  rejectsManifest(R"({"-1": [0, 1]})", "expert importance manifest holds a key that is not a layer index: -1");
  // A limit serves a GGUF target alone.
  const ModelDirectory mlx;
  rejects([&] { static_cast<void>(parse(mlx, {"auto", "auto", "--expert-limit", "16", "--expert-importance", lists.string()})); },
          "an expert limit serves a GGUF target alone", "the engine limited a checkpoint's experts");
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
          "--kv-format requires int8 or bf16");
  // An option's missing value fails its check.
  refuses({"auto", "auto", "--kv-format"}, "--kv-format requires int8 or bf16");
  refuses({"auto", "auto", "--state-format", "fp16"},
          "--state-format requires fp32 or bf16");
  refuses({"auto", "auto", "--state-format"}, "--state-format requires fp32 or bf16");
  refuses({"auto", "auto", "--cached-states", "fp32"}, "--cached-states requires int8 or exact");
  for (const char *share : {"-1", "nan", "inf", "half"})
    refuses({"auto", "auto", "--decode-share", share},
            "--decode-share requires a nonnegative number");
  for (const char *patches : {"0", "6", "16388"})
    refuses({"auto", "auto", "--max-image-patches", patches},
            "--max-image-patches requires a positive multiple of 4");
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
  for (const char *requests : {"0", "9", "-1", "eight", ""})
    refuses({"auto", "auto", "--max-concurrent-requests", requests},
            "--max-concurrent-requests requires an integer in [1, 8]");
  for (const char *rows : {"budget", "every", "ALL", ""})
    refuses({"auto", "auto", "--verify-rows", rows}, "--verify-rows requires auto or all");
  // The server passes bytes, auto or off.
  for (const char *size : {"0", "2G", "OFF", ""})
    refuses({"auto", "auto", "--ple-memory", size}, "--ple-memory requires a positive byte count, auto or off");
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
                  .maxCacheDiskWritesBytes == 0,
          "--max-cache-disk-writes 0 set a write budget");
  for (const char *spacing : {"4095", "0", "16K", "-1", ""})
    refuses({"auto", "auto", "--cache-history-spacing", spacing},
            "--cache-history-spacing requires a token count of at least 4096");
  refuses({"auto", "auto", "0", "--cache-history-spacing", "16384"},
          "--cache-history-spacing requires an SSD cache, which MAX_CACHE_DISK_BYTES 0 turns off");
  require(parse(model, {"auto", "auto", "--cache-history-spacing", "4096"}).cacheHistorySpacingTokens == 4096,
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
  require(native.maxContext == 262144 && !native.model.ropeScaling.yarn() &&
              native.model.capabilities.maximumContextTokens == 262144,
          "the native window was not served as it is");
  for (const auto [context, factor] : {std::pair{262'145U, 1.000003814697265625}, {524'288U, 2.0},
                                       {1'000'000U, 3.814697265625}, {1'010'000U, 3.85284423828125}}) {
    const NativeArguments stretched = parse(model, {std::to_string(context), "auto"});
    require(stretched.maxContext == context && stretched.model.capabilities.maximumContextTokens == context &&
                stretched.model.ropeScaling == model::RopeScaling{factor, 262144},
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
  require(parse(model, {"auto", "auto", "--relaunch-context", maximum}).relaunchContext ==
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
}

} // namespace

// A relaunch of a server started with --max-context keeps it as MAX_CONTEXT
// beside the first engine's context, so that it is planned as that engine
// was (RuntimeResources::create) and serves the model as that engine did,
// with YaRN past the native window.
void testARelaunchKeepsItsFirstEnginesMaxContext() {
  const ModelDirectory model;
  const NativeArguments relaunch = parse(model, {"1000000", "auto", "--relaunch-context", "1000000"});
  require(relaunch.maxContext == 1'000'000 && relaunch.relaunchContext == 1'000'000 &&
              relaunch.model.ropeScaling == model::RopeScaling{3.814697265625, 262144} &&
              relaunch.model.capabilities.maximumContextTokens == 1'000'000,
          "a relaunch of a --max-context past the native window lost it or its YaRN");
  const NativeArguments native = parse(model, {"102400", "auto", "--relaunch-context", "102400"});
  require(native.maxContext == 102400 && native.relaunchContext == 102400 && !native.model.ropeScaling.yarn(),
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
    testStreamedMemoryAndSpill();
    testExpertLimit();
    testRefusals();
    testARelaunchKeepsItsFirstEnginesMaxContext();
    std::cout << "native arguments tests passed\n";
    return EXIT_SUCCESS;
  } catch (const std::exception &error) {
    std::cerr << "native arguments tests failed: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
}
