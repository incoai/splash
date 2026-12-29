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

// Where a model's weights come from: a safetensors checkpoint (MLX's, Model
// Optimizer's or compressed-tensors'), GGUF, or FITQ, prepared into images when it
// loads. The vision tower is None for a model installed with --language-only.
// Zero is no source: a descriptor states its sources (makeModelDescriptor),
// and one that leaves either unset is not valid.
enum class TargetSource : uint8_t { Safetensors = 1, Gguf, Fitq };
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

// The family of an upstream model's configuration, checked by the rules
// inspectModelRoot holds its assembly to: config, the target's config.json
// or the one the installer derives from its GGUF; targetFormat and
// visionFormat, the source formats its record names (mlx-affine, gguf or fitq;
// none, safetensors or gguf); and draft, once chosen, the DFlash2 draft's
// config.json. The installer runs it before any weight download
// (the engine's model-check command). targetHeaders is the directory of the
// target's files or their headers as the installer read them: a GGUF's (its
// one file's, or each split part's under the part's name), which it needs, or
// a safetensors checkpoint's shards'. It plans the target from them as every
// start plans it (gguf::planImages, safetensorsTargetPlan), without the
// values a start reads (SafetensorsCheckpoint::holdsValues), and refuses what
// a start would. With them it sets *weights to the target's weights under
// the two --weights modes (gguf::weightModes); it leaves it unset for a
// checkpoint without them.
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
