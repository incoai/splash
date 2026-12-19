#pragma once

// Muse-Glimmer-30B, the family of Muse-Glimmer-1.5-30B (meta-models/
// Muse-Glimmer-1.5-30B; GGUF architecture muse-glimmer, model type
// muse_glimmer_text), text only: a dense decoder of 52 layers that all
// attend, as a layout of the Qwen hybrid's with no GDN layers
// (QwenHybridLayout), Flint's attention plan with Gemma 4's sandwich norms.
// Its values, at source (the text_config of Muse-Glimmer-1.5-30B's
// config.json: max_position_embeddings 1048576; its vision_config and
// video/image token ids are ignored for the text model; llama.cpp
// src/models/muse-glimmer.cpp; the meta-models INT4-Q4_K GGUF's header,
// whose context_length is 1048576):
//  - Attention of 32 query heads over 2 KV heads of 128, with a sigmoid
//    output gate (attn_gate, a projection of the attention's input beside q)
//    before attn_output, as the Qwen targets' gate; a weighted RMS norm per
//    head on q and k (q's weights hold qk_scale_factor 3.87, k's are ones: the
//    converter folds the scale), scores scaled by 1 / sqrt(128).
//  - 39 sliding layers with a window of 2048, rotated by RoPE over whole
//    heads (theta 5e5); every fourth from layer 3 (3, 7, ..., 51) attends
//    every key without RoPE (llama.cpp rotates the sliding layers alone).
//    The GGUF's q and k rows are in llama.cpp's interleaved RoPE order (its
//    converter undoes HF's rotate_half permutation): the GGUF plan permutes
//    them back to the NeoX order the RoPE kernels take.
//  - Sandwich norms: attn_norm before the attention, post_attention_norm
//    (eps 1e-8) on its output before the residual adds it; ffn_norm before a
//    dense SwiGLU FFN of 19968, post_ffw_norm (eps 1e-8) after it. The GGUF's
//    norm weights hold Glimmer's `weight + 1` already.
//  - The token rows take an unweighted RMS norm (eps 1e-5) before layer 0,
//    and no sqrt(d) scale. The head is untied (output, Q5_K in the Q4_K_M);
//    its logits are multiplied by 0.19611613 (output_multiplier) and then
//    softcapped at 20.
//  - Two tokens end a turn: <|end_of_text|> 200001 and <|eot|> 200008. Its
//    DFlash2 draft (meta-models/Muse-Glimmer-1.5-30B-assistant) masks with
//    201818 and reads target layers 1, 13, 25, 37 and 49.

#include "QwenHybridLayout.hpp"
#include "QwenTarget.hpp"
#include "QwenTargetFiles.hpp"
#include "ops/Linear.hpp"
#include "ops/MoE.hpp"
#include "ops/Normalization.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <string_view>

namespace splash::model {

struct SafetensorsTargetPlan;
struct SparseRowStoreOptions;

// Glimmer's sliding layers, a bit per layer (every layer attends): all of
// its 52 but every fourth from layer 3, which attend every key, without RoPE.
inline constexpr uint64_t kGlimmerSlidingLayers = [] {
  uint64_t layers = 0;
  for (uint32_t layer = 0; layer < 52; ++layer)
    if (layer % 4 != 3) layers |= uint64_t{1} << layer;
  return layers;
}();
inline constexpr uint64_t kGlimmerFullLayers = ~kGlimmerSlidingLayers & ((uint64_t{1} << 52) - 1);

struct GlimmerLayout final : QwenHybridLayout {
  // Its text config's model type and its GGUFs' architecture.
  static constexpr std::string_view modelType = "muse_glimmer_text";
  static constexpr std::string_view ggufArchitecture = "muse-glimmer";
  // Its vision tower (ops::kGlimmerVisionLayout), from Meta's
  // muse-glimmer-1.5 mmproj (model/GlimmerVision.hpp).
  static constexpr ops::VisionTower visionTower = ops::VisionTower::Glimmer;
  // What no other family's blocks do, which its target applies: the token
  // rows' unweighted RMS norm, the post-norms' epsilon and the logits'
  // multiplier before the softcap (QwenTargetDimensions::logitSoftcap).
  static constexpr bool kEmbeddingNorm = true;
  static constexpr float kPostNormEpsilon = 1e-8F;
  static constexpr float kLogitMultiplier = 0.19611613513818404F;
  // The GGUF's q and k rows are in interleaved RoPE order (see above).
  static constexpr bool kInterleavedQkRows = true;

  constexpr GlimmerLayout()
      : QwenHybridLayout{{.nativeContextTokens = 1'048'576,
                          .layers = 52,
                          .hiddenSize = 6656,
                          .vocabularySize = 202'048,
                          // q and its gate (32 x 128 each), k and v (2 x 128 each).
                          .packedFullWidth = 8704,
                          .attentionWidth = 4096,
                          .attentionQueryHeads = 32,
                          .attentionKvHeads = 2,
                          .attentionHeadDimension = 128,
                          .attentionGate = true,
                          // Its attention kernels are compiled for F32 norms alone (GGUF alone).
                          .float32NormsOnly = true,
                          // Its GGUF's q norms hold qk_scale_factor 3.87, its k norms ones:
                          // their mean. No safetensors plan reads it (GGUF alone).
                          .attentionNormMean = 2.435F,
                          .rotaryPairs = 64,
                          .rotaryTheta = 500'000.0F,
                          // HF sliding_window: the 2048 keys that end at a row,
                          // its own included (llama.cpp's STANDARD window).
                          .slidingWindow = 2048,
                          .slidingLayers = kGlimmerSlidingLayers,
                          .unrotatedLayers = kGlimmerFullLayers,
                          .fullAttentionPeriod = 1,
                          .maskToken = 201'818,
                          .stopTokens = {200001, 200008},
                          .logitSoftcap = 20.0F,
                          .logitMultiplier = kLogitMultiplier,
                          .draftSoftcapBeforeEdges = true,
                          .rmsEpsilon = 1e-5,
                          .ffnKind = QwenFfnKind::Dense,
                          .intermediateSize = 19968,
                          .embeddingNorm = true},
                         "Muse-Glimmer-30B"} {}

  bool operator==(const GlimmerLayout &) const = default;
};

static_assert(__builtin_popcountll(kGlimmerFullLayers) == 13);
static_assert(((kGlimmerFullLayers >> 3) & (kGlimmerFullLayers >> 51) & ~(kGlimmerFullLayers >> 50) & 1) == 1);

// A layer's dense SwiGLU (every layer's).
struct GlimmerFfnWeights final {
  ops::Projection gate;
  ops::Projection up;
  ops::Projection down;

  [[nodiscard]] ops::SwiGluProjections projections() const noexcept { return {&gate, &up, &down}; }
};

// A layer, in its image's order (GgufImage.cpp GlimmerGguf): attn_norm; its
// attention (readQwenAttention: the gated query projection [q_h | gate_h] per
// head, k and v as one fused projection of packedFullWidth, the q and k
// norms, attn_output); post_attention_norm; ffn_norm; the dense SwiGLU;
// post_ffw_norm. The two post-norms take kPostNormEpsilon.
struct GlimmerLayerWeights final {
  ops::NormWeights inputNorm;           // attn_norm
  QwenAttentionWeights mixer;           // attn_q | attn_gate (zipped), attn_k, attn_v, q/k norms, attn_output
  ops::NormWeights attentionOutputNorm; // post_attention_norm
  ops::NormWeights ffnNorm;             // ffn_norm
  GlimmerFfnWeights ffn;                // ffn_gate, ffn_up, ffn_down
  ops::NormWeights ffnOutputNorm;       // post_ffw_norm
};

using GlimmerWeights = QwenTargetWeights<GlimmerLayout, GlimmerLayerWeights>;

// Reads Glimmer's images (gguf::planImages for muse-glimmer): each layer's
// sections in GlimmerGguf's order, then the head (output_norm and the untied
// output, readQwenTargetHead) and the embedding. A GGUF source alone (its
// MLX checkpoint would need the norms' + 1 and the q norm's scale folded).
[[nodiscard]] GlimmerWeights loadGlimmerWeights(metal::MetalBackend &backend, GlimmerLayout layout,
                                                const QwenTargetFiles &files);

// No MoE block; every layer's dense SwiGLU.
[[nodiscard]] const ops::BlockMoeWeights *qwenMoeBlock(const GlimmerLayerWeights &layer) noexcept;
[[nodiscard]] std::optional<ops::SwiGluProjections> denseFfn(const GlimmerLayerWeights &layer) noexcept;

// Its target (GlimmerTarget.cpp), and the families' other overloads for it: no safetensors plan (it serves its
// GGUF alone) and no streamed table.
[[nodiscard]] std::unique_ptr<QwenTarget> makeQwenTarget(const GlimmerWeights &weights,
                                                         const QwenTargetGeometry &geometry,
                                                         metal::MetalBackend &backend,
                                                         const ops::ExecutionPlans &operators,
                                                         uint32_t prefillChunks);
[[nodiscard]] SafetensorsTargetPlan safetensorsTargetPlan(const GlimmerLayout &layout);
[[nodiscard]] SparseRowStoreOptions streamedTableRows(const GlimmerLayout &layout);

} // namespace splash::model
