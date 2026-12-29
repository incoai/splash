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
#include "SoloSpec.hpp"
#include "ops/Vision.hpp"

#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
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
  std::map<std::string, uint32_t> rankPattern;
  std::map<std::string, double> alphaPattern;
  static constexpr uint32_t kMaximumRank = 256;
  bool operator==(const LoraAdapterLayout &) const = default;
};

// What a SoloSpec release holds under lora/: the PEFT drafting adapter and its
// matched LiteTree scorer. Both are recorded so a retrained pair gets a new
// identity.
struct SoloSpecLayout final {
  LoraAdapterLayout adapter;
  SoloSpecHeadConfig head;
  bool operator==(const SoloSpecLayout &) const = default;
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
  RopeScaling ropeScaling;
  std::optional<std::filesystem::path> loopAdapter;
  std::optional<LoraAdapterLayout> lora;
  // The target's SoloSpec release, if its lora/ folder also holds a matched
  // LiteTree head (litetree/config.json and head.safetensors). Its adapter is
  // then drafting-only and never applied to baseline verification, so lora is
  // empty for it.
  std::optional<SoloSpecLayout> soloSpec;
  [[nodiscard]] uint32_t decodeWriteRows() const noexcept {
    return soloSpec ? ExecutionLimits::soloSpecBlockRows : ExecutionLimits::targetVerifyRows;
  }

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
// `model` for a context of `contextTokens` (zero for auto), with YaRN past its native window.
// Throws std::invalid_argument past the family's largest, or for a model already scaled.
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
