#pragma once

#include "DFlashDraft.hpp"
#include "Flint.hpp"
#include "Gemma4.hpp"
#include "Inkling2Loop.hpp"
#include "Model.hpp"
#include "Qwen3_6Moe.hpp"
#include "Qwen3_8.hpp"
#include "Qwen4Exp.hpp"
#include "RopeScaling.hpp"
#include "ops/Vision.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <variant>
#include <vector>

namespace splash::model {

using TargetLayout =
    std::variant<Qwen3_8Layout, Qwen3_6MoeLayout, Qwen4ExpLayout, FlintLayout, Inkling2LoopLayout, Gemma4Layout>;

// The families Splash serves, values of the layout types TargetLayout holds,
// one type for each architecture's code. A family of an architecture is one
// more value here. Refusals name them in this order, and a config's model type
// finds its family among those of its type in it (describeSourceModel).
// Gemma4Layout is last (Gemma-4-26B-A4B, GGUF only), so every other family keeps its place.
inline constexpr std::tuple kFamilies{Qwen3_8Layout{},  Qwen3_6MoeLayout{}, kQwen3_5_122BLayout, Qwen4ExpLayout{},
                                      kQwen4_35BLayout, FlintLayout{},      Inkling2LoopLayout{}, Gemma4Layout{}};
static_assert(std::apply([](const auto &...family) { return ((family.attentionNormMean > 0.0F) && ...); },
                         kFamilies),
              "every family states its attentionNormMean, by which its safetensors checkpoints' norm storage is told");

// Calls `use` with each family's layout, in kFamilies' order.
template <class Use> constexpr void forEachFamily(Use use) {
  std::apply([&](const auto &...family) { (use(family), ...); }, kFamilies);
}

// Where a model's weights come from: a safetensors checkpoint (MLX's, Model
// Optimizer's or compressed-tensors') or a GGUF, prepared into images when it
// loads. The vision tower is None for a model installed with --language-only.
// Zero is no source: a descriptor states its sources (makeModelDescriptor),
// and one that leaves either unset is not valid.
enum class TargetSource : uint8_t { Safetensors = 1, Gguf };
enum class VisionSource : uint8_t { Safetensors = 1, Gguf, None };

// A model's metadata, validated before its weight buffers are loaded. The
// engine consumes capabilities; model loading consumes the concrete layouts.
struct ModelDescriptor final {
  std::string name;
  TargetLayout target;
  DFlashDraftLayout draft;
  ops::VisionLayout vision;
  ModelCapabilities capabilities;
  kv::Layout targetKvLayout;
  CompositeStateLayout stateLayout;
  // Container selection belongs to loading; runtime dispatch follows each weight.
  TargetSource targetSource{};
  VisionSource visionSource{};
  // The SHA-256 of the record that names the digest of every source file,
  // an assembly's model.json, which the installer verifies at every start
  // (inspectModelRoot): what every image is written from
  // (WeightFileRecord).
  std::string sourceIdentity;
  // The target's RoPE scaling (servedFor), which stretches the window
  // capabilities states beyond the layout's native one.
  RopeScaling ropeScaling;
  // The folder of a looped Qwen4's adapter (withLoopAdapter), whose loop its
  // target's layout runs.
  std::optional<std::filesystem::path> loopAdapter;

  // A model installed with --language-only has no vision tower: it loads no
  // vision weights and serves no image requests.
  [[nodiscard]] bool hasVision() const noexcept {
    return visionSource != VisionSource::None;
  }
  [[nodiscard]] std::string_view family() const noexcept {
    return std::visit([](const auto &layout) { return layout.family; }, target);
  }
  // The activations its plans take where a start gives no --activations: its family's default
  // (QwenTargetDimensions::activations).
  [[nodiscard]] ops::Int8Activations activations() const noexcept {
    return std::visit([](const auto &layout) { return layout.activations; }, target);
  }
  // The KV formats its starts take (QwenTargetDimensions::kvFormats).
  [[nodiscard]] kv::Formats kvFormats() const noexcept {
    return std::visit([](const auto &layout) { return layout.kvFormats; }, target);
  }
  // Whether its family may run without a draft (a layout's kDraftOptional,
  // Gemma 4's alone): such a descriptor's draft may be absent().
  [[nodiscard]] bool draftOptional() const noexcept {
    return std::visit(
        [](const auto &layout) {
          using Layout = std::remove_cvref_t<decltype(layout)>;
          if constexpr (requires { Layout::kDraftOptional; }) return Layout::kDraftOptional;
          else return false;
        },
        target);
  }
  [[nodiscard]] bool valid() const noexcept;
};

// Why `model` does not take the KV format `format`: one its family does
// not (ModelDescriptor::kvFormats), as the message a start stops with names
// it and the families that take it; none where it does. The engine's start
// (engine::RuntimeResources::create) and every runtime's geometry
// (RuntimeGeometry::from) ask before they plan anything of it.
[[nodiscard]] std::optional<std::string> kvFormatRefusal(const ModelDescriptor &model, kv::Format format);

// Derives the capabilities and cache layouts the engine consumes from the
// concrete target and draft layouts.
[[nodiscard]] ModelDescriptor makeModelDescriptor(std::string name,
                                                  TargetLayout target,
                                                  DFlashDraftLayout draft,
                                                  ops::VisionLayout vision,
                                                  TargetSource targetSource,
                                                  VisionSource visionSource);
[[nodiscard]] ModelDescriptor
inspectModelRoot(const std::filesystem::path &root);
// `model` served for a context of `contextTokens`, zero for auto: as it is
// within its native window, and past it with YaRN by the context over the
// native window (RopeScaling), whose window is that context
// (QwenTargetDimensions::servedContextTokens). std::invalid_argument past
// the family's YaRN window, or the native one of a family YaRN does not
// serve, or for a model that is already scaled.
[[nodiscard]] ModelDescriptor servedFor(ModelDescriptor model, uint32_t contextTokens);
// `model` with the loop adapter in `adapter` (model/Qwen4Loop.hpp): its
// manifest's loop over the target's layers (Qwen4ExpLayout::withLoop), the
// KV and state of every layer application, the draft reading the last pass's
// rows of each layer it reads, and a source identity of the adapter's files
// too. std::invalid_argument for a target other than a Qwen4 one, or a
// manifest whose loop or steps Splash does not run.
[[nodiscard]] ModelDescriptor withLoopAdapter(ModelDescriptor model, const std::filesystem::path &adapter);

// What a family's layout gives the options a start takes, which the
// installer reports to the app (the engine's families command): whether its
// FFN is a MoE, whose experts can stream from the SSD (ModelSizing); whether
// it keeps GDN state; whether it has a PLE n-gram table; whether its
// attention selects KV blocks, which a cache reads back from the SSD
// (SparseKvShape); whether every FFN layer is dense, as the ANE split takes
// them (aneFfnLayers); its native window and the most context it serves,
// past that window with YaRN (servedFor); and the KV formats it takes.
struct FamilyFacts final {
  std::string_view family;
  bool experts = false;
  bool recurrentState = false;
  bool pleTable = false;
  bool sparseKv = false;
  bool denseFfn = false;
  uint32_t contextTokens = 0;
  uint32_t maximumContextTokens = 0;
  // Its default --activations (QwenTargetDimensions::activations), as the option spells it.
  std::string_view activations = "auto";
  // The --kv-format values it takes (QwenTargetDimensions::kvFormats).
  kv::Formats kvFormats = kv::kElementFormats;
};

// Each family's facts, in kFamilies' order.
[[nodiscard]] std::vector<FamilyFacts> familyFacts();

// The family of an upstream model's configuration, checked by the rules
// inspectModelRoot holds its assembly to: config, the target's config.json
// or the one the installer derives from its GGUF; targetFormat and
// visionFormat, the source formats its record names (mlx-affine or gguf;
// none, safetensors or gguf); ggufHeaders, the directory of a GGUF target's
// headers as the installer read them (its one file's, or each split part's
// under the part's name), from which it plans the target as every start
// plans the GGUF (gguf::planImages); and draft, once chosen, the DFlash2
// draft's config.json. The installer runs it before any weight download
// (the engine's model-check command). targetHeaders is the directory of the
// target's files or their headers: a GGUF's, which it needs, or a
// checkpoint's shards, which the installer gives it once it has them. With them it sets
// *quantizableWeights to whether --weights auto loads any of the target's
// tensors in another format than --weights original does (gguf::imageFormats
// of its two plans), which the app offers the option by; it leaves it unset
// for a checkpoint without them, or one whose headers do not plan.
[[nodiscard]] std::string_view
inspectSourceConfiguration(std::string_view targetFormat, std::string_view visionFormat,
                           const std::filesystem::path &config,
                           const std::optional<std::filesystem::path> &targetHeaders,
                           const std::optional<std::filesystem::path> &draft,
                           std::optional<bool> *quantizableWeights = nullptr);

// Prepares once the image of the vision tower that an upstream model's
// configuration describes (inspectSourceConfiguration's arguments but the
// headers and draft): written from its source in root's vision/ as every
// start writes it, then freed. A tower whose files preparation refuses, one
// quantized or of a weight not exactly a BF16, is so refused at installation,
// which runs it once the tower downloaded (the engine's vision-check
// command), instead of at every start.
void checkVisionSource(std::string_view targetFormat, std::string_view visionFormat,
                       const std::filesystem::path &config, const std::filesystem::path &root);

} // namespace splash::model
