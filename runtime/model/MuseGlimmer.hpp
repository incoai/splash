#pragma once

// Muse Glimmer 1.5 (meta-models/Muse-Glimmer-1.5-30B; GGUF architecture
// muse-glimmer, text model type muse_glimmer_text): a decoder whose 52 layers
// all attend. Its own model: its layout and weights here, its GGUF plan in
// model/MuseGlimmerGguf.cpp, its checkpoints' in
// model/MuseGlimmerSafetensors.cpp and its target, with its own layer loop, in
// model/MuseGlimmerTarget.hpp. What it shares with the other families are
// operators and kernels (ops::PagedAttention, ops::Linear,
// ops::Normalization, ops::LogitFinish), the runtime's dimensions
// (QwenHybridLayout, as a layout with no GDN layers) and the Qwen target's
// attention mixer and head, as they are.
//  - Its token rows, and the image rows written over them, pass an RMS norm
//    without weights before its first layer.
//  - Each sublayer's output passes a post norm before it adds to the
//    residual: x + post(attention(norm(x))), then x + post(ffn(norm(x))).
//    Its norms' epsilon is 1e-5, its post norms' 1e-8; a GGUF stores the
//    weights each multiplies by.
//  - Attention of 32 query heads over 2 KV heads of 128, with an output gate
//    (a projection of the layer's normed input, a value for each channel of
//    every query head): three layers of every four over a sliding window of
//    the 2048 keys that end at a row, rotated by RoPE over whole heads (theta
//    5e5), and the fourth over every key with no RoPE. Its queries and keys
//    pass a norm without weights and the queries a scale of 3.87
//    (qk_scale_factor), which its GGUFs hold as the weights of the q and k
//    norms the attention's kernels run.
//  - A dense SwiGLU of 19968 in every layer, which the Neural Engine's split
//    of a prefill's FFN takes as Qwen3.8-27B's, with its post norm
//    (ops::AneFfn::End::PostNorm).
//  - Its head's logits take a multiplier, 1 / sqrt(26), and then a softcap of
//    20. The DFlash2 drafts trained for it take neither, and read its token
//    table's rows as stored.
//  - Two tokens end a turn, and its drafts' mask token is one of its reserved
//    special tokens.
//  - A LoRA adapter's modules are its layers' projections and its head
//    (model/LoraAdapter.hpp), its attention's gates a module of their own
//    (self_attn.gate_proj), whose rows follow every head's queries.

#include "GgufTarget.hpp"
#include "QwenHybridLayout.hpp"
#include "QwenTarget.hpp"
#include "QwenTargetFiles.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "ops/Linear.hpp"
#include "ops/Normalization.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <string_view>
#include <vector>

namespace splash::model {

struct SafetensorsTargetPlan;
struct SparseRowStoreOptions;

// Muse Glimmer's layers.
inline constexpr uint32_t kMuseGlimmerLayers = 52;
// Its sliding layers, a bit per layer (every layer attends): all but every
// fourth (3, 7, ..., 51), which attend every key, without RoPE.
inline constexpr uint64_t kMuseGlimmerSlidingLayers = [] {
  uint64_t layers = 0;
  for (uint32_t layer = 0; layer < kMuseGlimmerLayers; ++layer)
    if (layer % 4 != 3) layers |= uint64_t{1} << layer;
  return layers;
}();

struct MuseGlimmerLayout final : QwenHybridLayout {
  // Its config's text model type, in its config.json's text_config, and its
  // GGUFs' architecture.
  static constexpr std::string_view modelType = "muse_glimmer_text";
  static constexpr std::string_view ggufArchitecture = "muse-glimmer";
  // Its vision tower (ops::kMuseGlimmerVisionLayout), whose weights a clip
  // muse-glimmer-1.5 mmproj holds (model/MuseGlimmerVision.hpp).
  static constexpr ops::VisionTower visionTower = ops::VisionTower::MuseGlimmer;
  // Its image rows take their tokens' positions: the reference
  // implementation rotates every row of a prompt at its index, an image's
  // too, and its RoPE has no axes of an image's grid.
  static constexpr bool sequentialImagePositions = true;
  // The scale its queries take after their norm (a config's qk_scale_factor),
  // which is every weight of the q norm its GGUFs hold (attn_q_norm), beside
  // a k norm of 1s: no kernel takes it apart.
  static constexpr float queryScale = 3.87F;

  // The epsilon of its post norms, the RMS norm each sublayer's output passes
  // before it adds to the residual (a config's post_norm_eps): a constant its
  // kernel is compiled for, as its norms' rmsEpsilon is. A GGUF's header and
  // a config state the epsilons as F32 or decimal values, which are held to
  // these and never read into a norm's weights.
  double postNormEpsilon = SPLASH_RMS_EPSILON_E8;
  // The multiplier its logits take before their softcap, c tanh(m l / c) (a
  // config's output_multiplier, a GGUF's logit_scale). Its head is linear, so
  // no kernel takes it: its images hold the final norm's weights times it.
  // A LoRA adapter's update of lm_head takes it there too, with no factor of
  // its own: (W + dW)(m n) = m (W + dW) n for the normed rows n.
  double logitMultiplier = 0.19611613513818404;

  // Muse-Glimmer-1.5-30B's, its first family (kFamilies). Its context is the
  // native one: its full layers have no RoPE to stretch. attentionNormMean is
  // the mean of the weights its GGUFs' q and k norms hold, queryScale and 1:
  // its checkpoints' q and k norms have no weights, so no safetensors
  // checkpoint of it is told by it.
  constexpr MuseGlimmerLayout()
      : QwenHybridLayout{{.nativeContextTokens = 1'048'576,
                          .layers = kMuseGlimmerLayers,
                          .hiddenSize = 6656,
                          .vocabularySize = 202048,
                          .packedFullWidth = 8704,
                          .attentionWidth = 4096,
                          .attentionQueryHeads = 32,
                          .attentionKvHeads = 2,
                          .attentionHeadDimension = 128,
                          .attentionGatesAfterQueries = true,
                          .float32NormsOnly = true,
                          .attentionNormMean = (queryScale + 1.0F) / 2.0F,
                          .rotaryPairs = 64,
                          .rotaryTheta = 500'000.0F,
                          .slidingWindow = 2048,
                          .slidingLayers = kMuseGlimmerSlidingLayers,
                          .unrotatedLayers = ~kMuseGlimmerSlidingLayers & ((uint64_t{1} << kMuseGlimmerLayers) - 1),
                          .fullAttentionPeriod = 1,
                          .rmsEpsilon = SPLASH_RMS_EPSILON_E5,
                          .maskToken = 201818,
                          .stopTokens = {200001, 200008},
                          .logitSoftcap = 20.0F,
                          .draftSoftcap = false,
                          .ffnKind = QwenFfnKind::Dense,
                          .ffnEndsOnResidual = false,
                          .intermediateSize = 19968,
                          // Its GPU's activations are bf16 unless a start gives --activations auto, whose int8 paths
                          // move its next tokens further than INT8 KV alone moves them, and shorten its prefill by
                          // how many of its projections take them: an MLX pack's most, a Q4_K GGUF's, which take
                          // none, least (docs/server.md, --activations).
                          .activations = ops::Int8Activations::Off,
                          // INT8, BF16 and its trained Q4: its attention kernels' host rows
                          // (ops::PagedAttention's compiled geometries, its path commits) take no
                          // rotated format yet.
                          .kvFormats = kv::kElementFormats | kv::formatBit(kv::Format::Q4)},
                         "Muse-Glimmer-1.5-30B"} {}
  bool operator==(const MuseGlimmerLayout &) const = default;
};

// A layer: the norm before its attention, the attention (the Qwen target's
// mixer weights: its packed q, gate, k and v projection, its q and k norms
// and its output projection) and the post norm its output passes; the norm
// before its FFN, its dense SwiGLU and the FFN's post norm.
struct MuseGlimmerLayerWeights final {
  ops::NormWeights inputNorm;
  QwenAttentionWeights mixer;
  ops::NormWeights attentionPostNorm;
  ops::NormWeights ffnNorm;
  ops::Projection gateProjection;
  ops::Projection upProjection;
  ops::Projection downProjection;
  ops::NormWeights ffnPostNorm;

  [[nodiscard]] ops::SwiGluProjections ffn() const noexcept {
    return {&gateProjection, &upProjection, &downProjection};
  }
};

// The target's weights: its layers, the weights of 1 of the norm its token
// rows pass, and the norm its head reads its last layer's rows through, its
// weights times the logits' multiplier.
struct MuseGlimmerWeights final : QwenTargetWeightsBase {
  MuseGlimmerLayout layout;
  std::vector<MuseGlimmerLayerWeights> layers;
  ops::NormWeights tokenNorm;
  ops::NormWeights finalNorm;
};

// Its weights from the images of its GGUF or its checkpoint
// (model/MuseGlimmerSections.hpp): a layer image a layer, then the head's and
// the embedding's.
[[nodiscard]] MuseGlimmerWeights loadMuseGlimmerWeights(metal::MetalBackend &backend, MuseGlimmerLayout layout,
                                                        const QwenTargetFiles &files);

// How its GGUFs plan: a layer image a layer, then the head's and the
// embedding's, its metadata checked key by key (model/MuseGlimmerGguf.cpp).
[[nodiscard]] GgufTargetPlan ggufTargetPlan(const MuseGlimmerLayout &layout);
// How its safetensors checkpoints plan, its release's and its Model
// Optimizer one's: the images its GGUFs' plan lays out, of the tensors each
// names for them (model/MuseGlimmerSafetensors.cpp).
[[nodiscard]] SafetensorsTargetPlan safetensorsTargetPlan(const MuseGlimmerLayout &layout);

// No layer of it holds a MoE block; its every layer's FFN is dense
// (QwenTarget.hpp's qwenMoeBlock), and ends in its post norm
// (ffnEndsOnResidual false), which its target passes with it
// (QwenTarget::addPrefillPostNormedFfn).
[[nodiscard]] const ops::BlockMoeWeights *qwenMoeBlock(const MuseGlimmerLayerWeights &layer) noexcept;
[[nodiscard]] std::optional<ops::SwiGluProjections> denseFfn(const MuseGlimmerLayerWeights &layer) noexcept;

// The family's target (model/MuseGlimmerTarget.hpp); it keeps no step scratch
// of its own.
[[nodiscard]] std::unique_ptr<QwenTarget> makeQwenTarget(const MuseGlimmerWeights &weights,
                                                         const QwenTargetGeometry &geometry,
                                                         metal::MetalBackend &backend,
                                                         const ops::ExecutionPlans &operators,
                                                         uint32_t prefillChunks);
// It has no table to stream.
[[nodiscard]] SparseRowStoreOptions streamedTableRows(const MuseGlimmerLayout &layout);

} // namespace splash::model
