#pragma once

#include "DFlashDraft.hpp"
#include "Flint.hpp"
#include "Gemma4.hpp"
#include "GgufImage.hpp"
#include "Inkling2Loop.hpp"
#include "Model.hpp"
#include "MuseGlimmer.hpp"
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
                                  MuseGlimmerLayout, Gemma4Layout>;

// The families Splash serves, values of the layout types TargetLayout holds,
// one type for each architecture's code. A family of an architecture is one
// more value here. Refusals name them in this order, and a config's model type
// finds its family among those of its type in it (describeSourceModel).
// Gemma4Layout is last (Gemma-4-26B-A4B), so every other family keeps its place.
inline constexpr std::tuple kFamilies{Qwen3_8Layout{},     Qwen3_6MoeLayout{}, kQwen3_5_122BLayout,
                                      Qwen4ExpLayout{},    kQwen4_35BLayout,   FlintLayout{},
                                      Inkling2LoopLayout{}, MuseGlimmerLayout{}, Gemma4Layout{}};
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

// A LoRA adapter the model's root holds beside its target, in lora/
// (model/LoraAdapter.hpp): a module has `rank`, and its update is `scale`
// B (A x), the adapter's lora_alpha over its rank (over its rank's root with
// rsLora), unless PEFT's rank_pattern or alpha_pattern names it: a key that
// matches its name as PEFT matches one, re.match(r"(.*\.)?(key)$"), gives it
// that rank or alpha, and its scale is that alpha over that rank.
struct LoraAdapterLayout final {
  LoraAdapterLayout() = default;
  // One rank and scale for every module, of alpha scale * rank.
  LoraAdapterLayout(uint32_t moduleRank, float moduleScale)
      : rank(moduleRank), scale(moduleScale), alpha(double(moduleScale) * moduleRank) {}
  uint32_t rank = 0;
  float scale = 0.0f;
  double alpha = 0.0;
  bool rsLora = false;
  std::map<std::string, uint32_t> rankPattern;
  std::map<std::string, double> alphaPattern;
  // The most rank a module may have.
  static constexpr uint32_t kMaximumRank = 256;
  bool operator==(const LoraAdapterLayout &) const = default;
};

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
  // Integer group boundaries and zero conventions are not determined by tensor shapes.
  std::vector<gguf::IntegerScheme> integerSchemes;
  // The trellis modules in an otherwise ordinary MLX checkpoint.
  OqhManifest oqh;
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
  // The target's LoRA adapter, if its root holds one.
  std::optional<LoraAdapterLayout> lora;
  // Whether the load attached an MTP drafter of the target's own checkpoint
  // (a family whose layout has kTargetDrafter: Gemma 4's language_model.mtp.*,
  // loadGemma4Mtp), so that a model whose draft is absent() still drafts.
  // loadModel sets it; inspectModelRoot, which reads no tensor, leaves it
  // false.
  bool targetDrafter = false;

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

// Whether a start packs a base view's layers in their slots
// (kv::Layout::packedBase): SPLASH_KV_PACK_BASE=1 in its environment. Off
// by default; a layout that cannot pack keeps its own.
[[nodiscard]] bool kvPackBaseRequested() noexcept;

// Derives the capabilities and cache layouts the engine consumes from the
// concrete target and draft layouts; the KV layout packed where
// kvPackBaseRequested() and it fits.
[[nodiscard]] ModelDescriptor makeModelDescriptor(std::string name,
                                                  TargetLayout target,
                                                  DFlashDraftLayout draft,
                                                  ops::VisionLayout vision,
                                                  TargetSource targetSource,
                                                  VisionSource visionSource);
[[nodiscard]] ModelDescriptor
inspectModelRoot(const std::filesystem::path &root);
// The layout of the PEFT LoRA adapter in `directory` (a root's lora/, which
// inspectModelRoot reads with it), from its adapter_config.json;
// std::invalid_argument naming every key of a variant Splash does not apply.
[[nodiscard]] LoraAdapterLayout loraAdapterLayout(const std::filesystem::path &directory);
// `model` served for a context of `contextTokens`, zero for auto: as it is
// within its native window, and past it with YaRN by the context over the
// native window (RopeScaling), whose window is that context
// (QwenTargetDimensions::servedContextTokens). std::invalid_argument past
// the family's YaRN window, or the native one of a family YaRN does not
// serve, or for a model that is already scaled.
[[nodiscard]] ModelDescriptor servedFor(ModelDescriptor model, uint32_t contextTokens);
// The most routed experts a token takes as served (--experts-per-token).
inline constexpr uint32_t kMaximumServedExpertsPerToken = 16;
// `model` routing `expertsPerToken` experts a token, 0 for its own count,
// their weights the softmax of theirs or with `mass` their share of its own
// count's mass (QwenTargetDimensions::servedExpertsPerToken,
// expertWeightMass). Its own count serves as it loads, under either scale.
// std::invalid_argument for a target other than Gemma 4's and a count past
// kMaximumServedExpertsPerToken or its experts.
[[nodiscard]] ModelDescriptor servedExperts(ModelDescriptor model, uint32_t expertsPerToken, bool mass);
// The start's line naming a MoE target's routed experts a token, of how
// many, and their weights' scale as served; empty for a dense target.
[[nodiscard]] std::string routedExpertsLine(const ModelDescriptor &model);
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
  // Its checkpoints may hold an MTP drafter of the target's own
  // (ModelDescriptor::targetDrafter), which --mtp-* options act on.
  bool mtpDrafter = false;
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

// Checks the vision tower that an upstream model's configuration describes
// (inspectSourceConfiguration's arguments but the headers and draft) from
// its source in root's vision/, as every start reads it (the engine's
// vision-check command). Of its headers alone, as the installer copies them
// before any download, the tower is bound to them as every start binds it,
// which refuses one quantized, or of a tensor missing or of a type or shape
// preparation does not read. Of its files, once downloaded, its image is
// also written once, then freed, which refuses one of a weight not exactly a
// BF16, which headers do not show: so refused at installation instead of at
// every start.
void checkVisionSource(std::string_view targetFormat, std::string_view visionFormat,
                       const std::filesystem::path &config, const std::filesystem::path &root,
                       SourceContents contents);

// The prefixes a safetensors checkpoint gives a vision tower's tensors, any
// family's (vision::kCheckpointPrefixes), which no target's tensor has: the
// installer tells the tower's shards from the target's by them (the
// engine's model-check).
[[nodiscard]] std::span<const std::string_view> visionTensorPrefixes() noexcept;

} // namespace splash::model
