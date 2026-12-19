#pragma once

// Muse Glimmer 30B (meta-models/Muse-Glimmer-30B; GGUF architecture
// muse-glimmer, text model type muse_glimmer_text): a dense decoder whose
// layers all attend, as a layout of the Qwen hybrid's with no GDN layers
// (QwenHybridLayout). What it changes are values of the blocks the Qwen
// targets share:
//  - Attention of 32 query heads over 2 KV heads of 128 with a sigmoid output
//    gate, as Qwen3.5's, but of a projection of its own (gate_proj, which a
//    GGUF stores as attn_gate), whose rows pack after every head's queries
//    (gatesAfterQueries); on 39 of its 52 layers a
//    sliding window of the 2048 keys that end at a row, rotated by RoPE over
//    whole heads (theta 5e5); its other 13 layers (3, 7, ..., 51) attend
//    every key with no RoPE.
//  - q/k norms without weight, the queries then times 3.87
//    (kMuseGlimmerQueryScale): a GGUF stores the products as F32 q/k norm
//    weights (3.87s and ones), and an MLX checkpoint's images hold them so
//    (model/SafetensorsImage.hpp).
//  - Sandwich norms (QwenTarget.cpp SandwichLayer): beside the norms before
//    the attention and before the FFN, the outputs of both take an RMS norm
//    of their own before they add to the residual, at an epsilon of 1e-8
//    (postNormEpsilon). Its other norms, q/k and final included, and its
//    draft's run at its stated 1e-5 (statedNormEpsilon).
//  - Its token rows take an RMS norm without weight (embeddingNorm), and its
//    head's finish (ops::LogitFinish) scales its logits by
//    0.19611613513818404 and caps them by 20 tanh(x / 20), as its DFlash2
//    draft's logits take it before their selector.
//  - A dense SwiGLU of 19968 on every layer.
// A GGUF folds the centered norms' 1 + w into their weights, as llama.cpp's
// converter writes them; an MLX checkpoint (mlx-vlm's muse_glimmer) stores
// their w, whose 1 + w its images hold as F32 norms, and its output gates in
// a gate_proj, which its images hold after its queries as a GGUF's
// attn_gate. Its target is the Qwen3.5 architecture's
// (model/QwenTarget.cpp) over its layers.

#include "QwenHybridLayout.hpp"
#include "QwenTarget.hpp"
#include "QwenTargetFiles.hpp"
#include "ops/Linear.hpp"
#include "ops/MoE.hpp"
#include "ops/Normalization.hpp"

#include <cstdint>
#include <string_view>

namespace splash::model {

struct SafetensorsTargetPlan;
struct SparseRowStoreOptions;

// Its sliding layers, a bit per layer (every layer attends): all but every
// fourth (3, 7, ..., 51), which attend every key without RoPE.
inline constexpr uint32_t kMuseGlimmerLayers = 52;
inline constexpr uint64_t kMuseGlimmerSlidingLayers = [] {
  uint64_t layers = 0;
  for (uint32_t layer = 0; layer < kMuseGlimmerLayers; ++layer)
    if ((layer + 1) % 4 != 0) layers |= uint64_t{1} << layer;
  return layers;
}();
// What its queries are multiplied by after their weightless RMS norm (its
// config's qk_scale_factor).
inline constexpr float kMuseGlimmerQueryScale = 3.87F;

struct MuseGlimmerLayout final : QwenHybridLayout {
  // Its config's text model type and its GGUFs' architecture; its
  // safetensors checkpoints (MLX's) load too.
  static constexpr std::string_view modelType = "muse_glimmer_text";
  static constexpr std::string_view ggufArchitecture = "muse-glimmer";
  static constexpr bool loadsSafetensors = true;
  static constexpr ops::VisionTower visionTower = ops::VisionTower::MuseGlimmer;

  // Its context is the native one: its full layers have no RoPE to stretch.
  // Its families differ only in the window their configs state: 1.0's
  // 131'072, and 1.5's (meta-models/Muse-Glimmer-1.5-30B) the runtime's,
  // which no YaRN stretches either.
  constexpr MuseGlimmerLayout(uint32_t nativeContextTokens, std::string_view familyName)
      : QwenHybridLayout{{.nativeContextTokens = nativeContextTokens,
                          .layers = kMuseGlimmerLayers,
                          .hiddenSize = 6656,
                          .vocabularySize = 202'048,
                          .packedFullWidth = 8704,
                          .attentionWidth = 4096,
                          .attentionQueryHeads = 32,
                          .attentionKvHeads = 2,
                          .attentionHeadDimension = 128,
                          .attentionGate = true,
                          .gatesAfterQueries = true,
                          // Its kernels read F32 norms alone: its GGUFs' norms are F32, and
                          // its safetensors plan (safetensorsTargetPlan) writes them as F32.
                          .float32NormsOnly = true,
                          // Its checkpoints store no q/k norm weights (its plan writes them
                          // as constants), so no storage is told by them: 1 as Inkling 2's.
                          .attentionNormMean = 1.0F,
                          .rotaryPairs = 64,
                          .rotaryTheta = 500'000.0F,
                          .slidingWindow = 2048,
                          .slidingLayers = kMuseGlimmerSlidingLayers,
                          .unrotatedLayers = ~kMuseGlimmerSlidingLayers & ((uint64_t{1} << kMuseGlimmerLayers) - 1),
                          .fullAttentionPeriod = 1,
                          .maskToken = 201'818,
                          .stopTokens = {200'001, 200'008},
                          .logitSoftcap = 20.0F,
                          .logitScale = 0.19611613513818404F,
                          .ffnKind = QwenFfnKind::Dense,
                          .intermediateSize = 19'968,
                          .embeddingNorm = true,
                          .embeddingNormEpsilon = 1e-5F,
                          .postNormEpsilon = 1e-8F,
                          .statedNormEpsilon = 1e-5F,
                          .ropeAxes = 1},
                         familyName} {}
  constexpr MuseGlimmerLayout() : MuseGlimmerLayout(131'072, "Muse Glimmer") {}
  bool operator==(const MuseGlimmerLayout &) const = default;
};

// Muse Glimmer 1.5: the same model at the runtime's native window, its
// config's max_position_embeddings stating 1'048'576. Its DFlash2 draft is
// qwen3's (meta-models/Muse-Glimmer-1.5-30B-assistant), which states no
// finish of its own and takes its target's (readDraftLayout).
inline constexpr MuseGlimmerLayout kMuseGlimmer15Layout{1'048'576, "Muse Glimmer 1.5"};

// A layer: the norm before its attention, the attention, the attention
// output's post norm, the norm before its FFN (postAttentionNorm, as the
// Qwen layers name it), the dense SwiGLU and its output's post norm.
struct MuseGlimmerLayerWeights final {
  ops::NormWeights inputNorm;
  QwenMixerWeights mixer;
  ops::NormWeights postMixerNorm;
  ops::NormWeights postAttentionNorm;
  ops::Projection gateProjection;
  ops::Projection upProjection;
  ops::Projection downProjection;
  ops::NormWeights postFfnNorm;
};

using MuseGlimmerWeights = QwenTargetWeights<MuseGlimmerLayout, MuseGlimmerLayerWeights>;

// Its weights from its GGUF (GgufImage.cpp MuseGlimmerGguf) or its MLX
// checkpoint (SafetensorsImage.cpp), whose images hold the same sections.
[[nodiscard]] MuseGlimmerWeights loadMuseGlimmerWeights(metal::MetalBackend &backend, MuseGlimmerLayout layout,
                                                        const QwenTargetFiles &files);

// Its every layer's FFN is dense (QwenTarget.hpp's qwenMoeBlock).
// Its safetensors checkpoints' plan: safetensors::planMuseGlimmerImages, an
// image a layer, every norm F32.
[[nodiscard]] SafetensorsTargetPlan safetensorsTargetPlan(const MuseGlimmerLayout &layout);

[[nodiscard]] const ops::BlockMoeWeights *qwenMoeBlock(const MuseGlimmerLayerWeights &layer) noexcept;
[[nodiscard]] ops::SwiGluProjections denseFfn(const MuseGlimmerLayerWeights &layer) noexcept;
// It has no table to stream.
[[nodiscard]] SparseRowStoreOptions streamedTableRows(const MuseGlimmerLayout &layout);

} // namespace splash::model
