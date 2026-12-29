#pragma once

#include "DFlashDraft.hpp"
#include "Flint.hpp"
#include "GgufImage.hpp"
#include "Inkling2Loop.hpp"
#include "Model.hpp"
#include "MuseGlimmer.hpp"
#include "NemoChonk.hpp"
#include "Qwen3_6Moe.hpp"
#include "Qwen3_8.hpp"
#include "Qwen4Exp.hpp"
#include "RopeScaling.hpp"
#include "SafetensorsCheckpoint.hpp"
#include "ops/Vision.hpp"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <regex>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <variant>
#include <vector>

namespace splash::model {

using TargetLayout = std::variant<Qwen3_8Layout, Qwen3_6MoeLayout, Qwen4ExpLayout, FlintLayout, Inkling2LoopLayout,
                                  MuseGlimmerLayout, NemoChonkLayout>;

// In the order refusals name them.
inline constexpr std::tuple kFamilies{Qwen3_8Layout{},  Qwen3_6MoeLayout{}, kQwen3_5_122BLayout,  Qwen4ExpLayout{},
                                      kQwen4_35BLayout, FlintLayout{},      Inkling2LoopLayout{}, MuseGlimmerLayout{},
                                      NemoChonkLayout{}};
static_assert(std::apply([](const auto &...family) { return ((family.attentionNormMean > 0.0F) && ...); },
                         kFamilies),
              "every family states its attentionNormMean, by which its safetensors checkpoints' norm storage is told");

template <class Use> constexpr void forEachFamily(Use use) {
  std::apply([&](const auto &...family) { (use(family), ...); }, kFamilies);
}

// Zero is no source: a descriptor that leaves one unset is not valid.
enum class TargetSource : uint8_t { Safetensors = 1, Gguf };
enum class VisionSource : uint8_t { Safetensors = 1, Gguf, None };

// A module's update is `scale` B (A x), scale = alpha / rank, or alpha / sqrt(rank) with rsLora;
// PEFT's patterns override rank and alpha for the modules they match.
struct LoraAdapterLayout final {
  LoraAdapterLayout() = default;
  LoraAdapterLayout(uint32_t moduleRank, float moduleScale)
      : rank(moduleRank), scale(moduleScale), alpha(double(moduleScale) * moduleRank) {}
  uint32_t rank = 0;
  float scale = 0.0f;
  double alpha = 0.0;
  bool rsLora = false;
  bool useDora = false, loraBias = false;
  enum class BaseBias { None, All, LoraOnly };
  BaseBias baseBias = BaseBias::None;
  std::vector<uint32_t> trainableTokens;
  uint32_t firstAddedToken = 0;
  std::vector<std::string> addedTokens;
  std::map<std::string, uint32_t> rankPattern;
  std::map<std::string, double> alphaPattern;
  std::vector<std::string> rankPatternOrder, alphaPatternOrder;
  std::vector<std::shared_ptr<const std::regex>> compiledRankPattern, compiledAlphaPattern;
  template<class T> static std::optional<T> patternValue(
      const std::map<std::string, T> &patterns, const std::vector<std::string> &order,
      const std::vector<std::shared_ptr<const std::regex>> &compiled, std::string_view name) {
    if (!order.empty()) {
      for (size_t i = 0; i < order.size(); ++i)
        if (std::regex_match(name.begin(), name.end(), *compiled[i])) return patterns.at(order[i]);
    } else {
      // Programmatically constructed layouts have no JSON order.
      for (const auto &[key, value] : patterns)
        if (std::regex_match(name.begin(), name.end(), std::regex("(.*\\.)?(" + key + ")$"))) return value;
    }
    return std::nullopt;
  }
  [[nodiscard]] std::optional<uint32_t> rankFor(std::string_view name) const {
    return patternValue(rankPattern, rankPatternOrder, compiledRankPattern, name);
  }
  [[nodiscard]] std::optional<double> alphaFor(std::string_view name) const {
    return patternValue(alphaPattern, alphaPatternOrder, compiledAlphaPattern, name);
  }
  enum class TargetModules { Unspecified, None, List, Regex, AllLinear };
  TargetModules targetModulesKind = TargetModules::Unspecified;
  std::vector<std::string> targetModules;
  std::string targetModulesRegex;
  std::shared_ptr<const std::regex> compiledTargetModules;
  enum class ExcludeModules { None, List, Regex };
  ExcludeModules excludeModulesKind = ExcludeModules::None;
  std::vector<std::string> excludeModules;
  std::string excludeModulesRegex;
  std::shared_ptr<const std::regex> compiledExcludeModules;
  std::vector<uint32_t> layersToTransform;
  std::vector<std::string> layersPattern;
  [[nodiscard]] bool excludesModule(std::string_view name) const {
    if (!layersToTransform.empty()) {
      bool selected = false;
      size_t start = 0;
      while (start < name.size()) {
        const size_t dot = name.find('.', start);
        if (dot == std::string_view::npos) break;
        const auto component = name.substr(start, dot - start);
        const size_t end = name.find('.', dot + 1);
        if (end != std::string_view::npos &&
            (layersPattern.empty() || std::find(layersPattern.begin(), layersPattern.end(), component) != layersPattern.end())) {
          const auto index = name.substr(dot + 1, end - dot - 1);
          uint32_t layer = 0;
          const auto [ptr, ec] = std::from_chars(index.data(), index.data() + index.size(), layer);
          if (!index.empty() && ec == std::errc{} && ptr == index.data() + index.size()) {
            selected = std::find(layersToTransform.begin(), layersToTransform.end(), layer) != layersToTransform.end();
            break;
          }
        }
        start = dot + 1;
      }
      if (!selected) return true;
    }
    if (compiledExcludeModules && std::regex_match(name.begin(), name.end(), *compiledExcludeModules)) return true;
    for (const auto &selector : excludeModules)
      if (name == selector || (name.size() > selector.size() && name.ends_with(selector) &&
                               name[name.size() - selector.size() - 1] == '.')) return true;
    return false;
  }
  [[nodiscard]] bool selectsModule(std::string_view name, bool outputHead = false) const {
    if (excludesModule(name)) return false;
    if (targetModulesKind == TargetModules::Unspecified) return true;
    if (targetModulesKind == TargetModules::AllLinear) return !outputHead;
    if (targetModulesKind == TargetModules::Regex)
      return std::regex_match(name.begin(), name.end(), *compiledTargetModules);
    if (targetModulesKind != TargetModules::List) return false;
    for (const auto &selector : targetModules)
      if (name == selector || (name.size() > selector.size() && name.ends_with(selector) &&
                               name[name.size() - selector.size() - 1] == '.')) return true;
    return false;
  }
  std::vector<std::string> targetParameters;
  std::vector<std::string> modulesToSave;
  [[nodiscard]] bool savesHead() const {
    if (!addedTokens.empty()) return true;
    for (const auto &name : modulesToSave)
      if (name == "lm_head" || name.ends_with(".lm_head")) return true;
    return false;
  }
  std::vector<uint32_t> invocationTokens;
  // The most rank a module may have.
  static constexpr uint32_t kMaximumRank = 256;
  bool operator==(const LoraAdapterLayout &other) const {
    if (baseBias != other.baseBias || trainableTokens != other.trainableTokens ||
        firstAddedToken != other.firstAddedToken || addedTokens != other.addedTokens) return false;
    return std::tie(rank, scale, alpha, rsLora, useDora, loraBias, rankPattern, alphaPattern,
                    rankPatternOrder, alphaPatternOrder, targetModulesKind, targetModules, targetModulesRegex,
                    excludeModulesKind, excludeModules, excludeModulesRegex, targetParameters, modulesToSave,
                    invocationTokens, layersToTransform, layersPattern) ==
           std::tie(other.rank, other.scale, other.alpha, other.rsLora, other.useDora, other.loraBias,
                    other.rankPattern, other.alphaPattern, other.rankPatternOrder, other.alphaPatternOrder,
                    other.targetModulesKind, other.targetModules, other.targetModulesRegex, other.excludeModulesKind,
                    other.excludeModules, other.excludeModulesRegex, other.targetParameters, other.modulesToSave,
                    other.invocationTokens, other.layersToTransform, other.layersPattern);
  }
};

struct ModelDescriptor final {
  std::string name;
  TargetLayout target;
  DFlashDraftLayout draft;
  ops::VisionLayout vision;
  ModelCapabilities capabilities;
  kv::Layout targetKvLayout;
  CompositeStateLayout stateLayout;
  TargetSource targetSource{};
  VisionSource visionSource{};
  std::vector<gguf::IntegerScheme> integerSchemes;
  // The trellis modules in an otherwise ordinary MLX checkpoint.
  OqhManifest oqh;
  // SHA-256 of the assembly's model.json, which names the digest of every source file.
  std::string sourceIdentity;
  // The installed target source and tokenizer used to validate request adapters.
  std::string targetRepository;
  // Immutable commit recorded for the prepared target, if available.
  std::string targetRevision;
  std::filesystem::path tokenizerDirectory;
  // The target's RoPE scaling (servedFor), which stretches the window
  // capabilities states beyond the layout's native one.
  RopeScaling ropeScaling;
  std::optional<std::filesystem::path> loopAdapter;
  std::optional<LoraAdapterLayout> lora;

  [[nodiscard]] bool hasVision() const noexcept {
    return visionSource != VisionSource::None;
  }
  [[nodiscard]] std::string_view family() const noexcept {
    return std::visit([](const auto &layout) { return layout.family; }, target);
  }
  // Of --activations as `given`, or of the family's default.
  [[nodiscard]] ops::Int8Activations activations(std::optional<ops::Int8Activations> given = {}) const noexcept {
    return std::visit([&](const auto &layout) {
      const ops::Int8Activations value = given.value_or(layout.activations);
      return value == ops::Int8Activations::On && layout.int8EveryStep ? ops::Int8Activations::EveryStep : value;
    }, target);
  }
  [[nodiscard]] kv::Formats kvFormats() const noexcept {
    return std::visit([](const auto &layout) { return layout.kvFormats; }, target);
  }
  [[nodiscard]] bool valid() const noexcept;
};

// Why `model` does not take `format`, naming the families that do; none where it does.
[[nodiscard]] std::optional<std::string> kvFormatRefusal(const ModelDescriptor &model, kv::Format format);

[[nodiscard]] ModelDescriptor makeModelDescriptor(std::string name,
                                                  TargetLayout target,
                                                  DFlashDraftLayout draft,
                                                  ops::VisionLayout vision,
                                                  TargetSource targetSource,
                                                  VisionSource visionSource);
[[nodiscard]] ModelDescriptor
inspectModelRoot(const std::filesystem::path &root);
// Throws std::invalid_argument naming every adapter_config.json key Splash does not apply.
[[nodiscard]] LoraAdapterLayout loraAdapterLayout(const std::filesystem::path &directory);
// Read the layout from the same config whose base provenance was validated.
LoraAdapterLayout checkRequestAdapter(const ModelDescriptor &model, const std::filesystem::path &directory,
                                      std::string_view targetBaseFingerprint = {}, bool deferBinding = false);
// `model` served for a context of `contextTokens`, zero for auto: as it is
// within its native window, and past it with YaRN by the context over the
// native window (RopeScaling), whose window is that context
// (QwenTargetDimensions::servedContextTokens). std::invalid_argument past
// the family's YaRN window, or the native one of a family YaRN does not
// serve, or for a model that is already scaled.
[[nodiscard]] ModelDescriptor servedFor(ModelDescriptor model, uint32_t contextTokens);
// `model` with the loop in `adapter`. Throws for a target other than a Qwen4 or a loop Splash does not run.
[[nodiscard]] ModelDescriptor withLoopAdapter(ModelDescriptor model, const std::filesystem::path &adapter);

// What the installer reports of a family to the app (the engine's families command).
struct FamilyFacts final {
  std::string_view family;
  bool experts = false;
  bool recurrentState = false;
  bool streamedTable = false;
  bool sparseKv = false;
  bool denseFfn = false;
  uint32_t contextTokens = 0;
  uint32_t maximumContextTokens = 0;
  std::string_view activations = "auto";
  kv::Formats kvFormats = kv::kElementFormats;
};

// In kFamilies' order.
[[nodiscard]] std::vector<FamilyFacts> familyFacts();

// The model-check command, run before any weight download: returns the family, or throws as a start
// would. *weights stays unset without targetHeaders, the target's files or headers.
[[nodiscard]] std::string_view
inspectSourceConfiguration(std::string_view targetFormat, std::string_view visionFormat,
                           const std::filesystem::path &config,
                           const std::optional<std::filesystem::path> &targetHeaders,
                           const std::optional<std::filesystem::path> &draft,
                           std::optional<gguf::WeightModes> *weights = nullptr);

// The vision-check command. Only whole files, not headers, show a weight that is not exactly a BF16.
void checkVisionSource(std::string_view targetFormat, std::string_view visionFormat,
                       const std::filesystem::path &config, const std::filesystem::path &root,
                       SourceContents contents);

// By these the installer tells a vision tower's shards from the target's.
[[nodiscard]] std::span<const std::string_view> visionTensorPrefixes() noexcept;

} // namespace splash::model
