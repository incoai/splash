#pragma once

// Gemma 4 26B-A4B (google/gemma-4-26B-A4B-it; GGUF architecture
// gemma4, model type gemma4_text), text only: a decoder of 30 layers that all
// attend, as a layout of the Qwen hybrid's with no GDN layers
// (QwenHybridLayout), each with a MoE block and, beside it, a dense FFN. Its
// values, at source (llama.cpp's Gemma 4 graph and the QAT Q4_0
// GGUF's header):
//  - Two attention geometries. 25 sliding layers (all but 5, 11, 17, 23 and
//    29): 16 query heads over 8 KV heads of 256, a window of the 1024 keys
//    that end at a row, NeoX RoPE over whole heads at base 1e4. 5 full
//    layers: 16 query heads over 2 KV heads of 512, no v projection (K = V:
//    the values are the k projection's rows), NeoX RoPE of 256 pairs at base
//    1e6 of which the first 64 rotate (rope_freqs: 1, then 1e30). Every
//    layer's q and k take a weighted RMS norm per head, its values a
//    weightless one, and its scores no 1 / sqrt(d) (scale 1).
//  - Sandwich norms: attn_norm before the attention, post_attention_norm on
//    its output before the residual adds it. Then, from that residual, a
//    dense GELU-tanh FFN of 2112 (ffn_norm before it, post_ffw_norm_1 after)
//    and a MoE (pre_ffw_norm_2 before it, post_ffw_norm_2 after) whose
//    outputs are summed, normed (post_ffw_norm) and added; the layer's output
//    is then multiplied by its layer_output_scale.
//  - The MoE: 128 experts of 704, GELU-tanh gated, the top 8 of a softmax
//    over all 128 of a router that reads rms_norm(residual) * 2816^-1/2 *
//    ffn_gate_inp.scale, renormalized to sum 1, each expert's output times
//    its ffn_down_exps.scale value; no shared expert.
//  - The token table's rows times sqrt(2816) in fp32 (53.0659981, llama.cpp's
//    1.0f * sqrtf(n_embd), which the CPU reference and its goldens take;
//    HF's bf16 53 differs by 0.12%), tied to the head (Q6_K), the logits
//    softcapped at 30. Three tokens end a turn: <eos> 1, <turn|> 106 and
//    <|tool_response> 50.
// Its layout, weights and GGUF plan and its target (
// Gemma4Target.cpp: the layer order above on the shared attention, the
// Gemma4Ffn ops and the MoE routing), served as one of kFamilies from its
// GGUF or from an MLX conversion's safetensors (mlx-vlm's names, text only).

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
#include <vector>

namespace splash::model {

struct SafetensorsTargetPlan;
struct SparseRowStoreOptions;

// Gemma 4 26B-A4B's full-attention layers: every sixth from layer 5. Every
// other layer slides (a bit per layer: every layer attends).
inline constexpr uint64_t kGemma4FullLayers =
    (uint64_t{1} << 5) | (uint64_t{1} << 11) | (uint64_t{1} << 17) | (uint64_t{1} << 23) | (uint64_t{1} << 29);
inline constexpr uint64_t kGemma4SlidingLayers = ((uint64_t{1} << 30) - 1) & ~kGemma4FullLayers;

struct Gemma4Layout final : QwenHybridLayout {
  // Its text config's model type and its GGUFs' architecture.
  static constexpr std::string_view modelType = "gemma4_text";
  static constexpr std::string_view ggufArchitecture = "gemma4";
  // No DFlash2 draft exists for Gemma 4: a root without draft/ serves it
  // with plain steps (ModelDescriptor::draftOptional).
  static constexpr bool kDraftOptional = true;
  // Its vision tower (ops::kGemma4VisionLayout), from an MLX checkpoint.
  static constexpr ops::VisionTower visionTower = ops::VisionTower::Gemma4;
  // Its MLX checkpoints may hold an MTP drafter (language_model.mtp.*),
  // which a start loads beside the target (loadGemma4Mtp).
  static constexpr bool kTargetDrafter = true;

  constexpr Gemma4Layout()
      : QwenHybridLayout{{.nativeContextTokens = 262'144,
                          .layers = 30,
                          .hiddenSize = 2816,
                          .vocabularySize = 262'144,
                          // q (16 x 256) + k and v (8 x 256 each) of a sliding layer.
                          .packedFullWidth = 8192,
                          .attentionWidth = 4096,
                          .attentionQueryHeads = 16,
                          .attentionKvHeads = 8,
                          .attentionHeadDimension = 256,
                          .attentionGate = false,
                          .float32NormsOnly = true,
                          // The mean of every layer's attn_q_norm and attn_k_norm values in the QAT Q4_0
                          // GGUF (0.5559; the q norms' near 0.12, the k norms' near 1.0).
                          .attentionNormMean = 0.556F,
                          .rotaryPairs = 128,
                          .rotaryTheta = 10'000.0F,
                          .slidingWindow = 1024,
                          .slidingLayers = kGemma4SlidingLayers,
                          .fullAttentionPeriod = 1,
                          // <mask>, which z-lab's DFlash draft of it reads.
                          .maskToken = 4,
                          .stopTokens = {1, 106, 50},
                          .logitSoftcap = 30.0F,
                          // Its head is its token table (no output.weight in its GGUFs).
                          .tiedEmbeddings = true,
                          .ffnKind = QwenFfnKind::SparseMoe,
                          .intermediateSize = 2112,
                          .experts = 128,
                          .expertsPerToken = 8,
                          .expertIntermediateSize = 704,
                          .moeRouter = ops::MoeRouter::Softmax,
                          .sharedExpertSlices = 0,
                          .sharedExpertGate = false,
                          .fullAttentionQueryHeads = 16,
                          .fullAttentionKvHeads = 2,
                          .fullAttentionHeadDimension = 512,
                          .fullAttentionRotaryPairs = 256,
                          .fullAttentionRotatedPairs = 64,
                          .fullAttentionRotaryTheta = 1'000'000.0F,
                          .fullAttentionSharedKv = true,
                          .valueNorm = true,
                          .attentionScale = 1.0F,
                          .sandwichNorms = true,
                          .parallelDenseFfn = true,
                          .geluFfn = true,
                          .routerInputScale = true,
                          .layerOutputScale = true,
                          // sqrtf(2816) in fp32 (above).
                          .embeddingScale = 53.0659981F},
                         "Gemma-4-26B-A4B"} {}
  bool operator==(const Gemma4Layout &) const = default;
};

// The F32 factor of each pair of the full layers' RoPE in its GGUF
// (rope_freqs.weight): 1 for a rotated pair, kGemma4UnrotatedFactor for one
// that does not rotate (its frequency over 1e30 is 0 in fp32 at any position
// the window holds).
inline constexpr float kGemma4UnrotatedFactor = 1e30F;

// The dense GELU-tanh FFN beside a layer's MoE block. Its projections run as
// the SwiGLU's gate/up plan does, with GELU in place of SiLU.
struct Gemma4DenseFfnWeights final {
  ops::Projection gate;
  ops::Projection up;
  ops::Projection down;

  [[nodiscard]] ops::SwiGluProjections projections() const noexcept { return {&gate, &up, &down}; }
};

// A layer, in its image's order (GgufImage.cpp Gemma4Gguf). Its attention is
// a QwenAttentionWeights of its own geometry
// (QwenTargetDimensions::attentionGeometry): a sliding layer's fused q | k |
// v, a full layer's q | k (K = V), its q and k norms of its head dimension,
// and its output projection of its query width.
struct Gemma4LayerWeights final {
  ops::NormWeights inputNorm;           // attn_norm
  QwenAttentionWeights mixer;           // attn_q | attn_k (| attn_v), q/k norms, attn_output
  ops::NormWeights attentionOutputNorm; // post_attention_norm (on the attention's output)
  ops::NormWeights denseNorm;           // ffn_norm (before the dense FFN)
  Gemma4DenseFfnWeights dense;          // ffn_gate, ffn_up, ffn_down
  ops::NormWeights denseOutputNorm;     // post_ffw_norm_1
  ops::NormWeights moeNorm;             // pre_ffw_norm_2 (the experts' input)
  ops::NormWeights routerInputScale;    // ffn_gate_inp.scale, F32 [hidden], as stored (not times 2816^-1/2)
  ops::BlockMoeWeights moe;             // router (F32), experts, expert scales (down: ffn_down_exps.scale)
  ops::NormWeights moeOutputNorm;       // post_ffw_norm_2
  ops::NormWeights ffnOutputNorm;       // post_ffw_norm (on the summed FFN output)
  metal::MetalBuffer layerOutputScale;  // layer_output_scale, one F32
};

// Gemma 4's MTP drafter (mlx-vlm's gemma4_assistant, language_model.mtp.*):
// a step reads the target's token embedding beside the hidden row the step
// before it left (the target's final-normed row, then its own
// post_projection), projects them to its width (pre_projection), runs its
// layers, each a query alone over the K/V the target's last layer of its
// type keeps, and reads its next token from its own embed_tokens as the
// logits' head. Its projections load 4-bit (af4g64) or as stored (BF16).
inline constexpr uint32_t kGemma4MtpLayers = 4;
// Its layers' types: sliding but the last, which is full.
[[nodiscard]] constexpr bool gemma4MtpFullLayer(uint32_t layer) noexcept { return layer + 1 == kGemma4MtpLayers; }

struct Gemma4MtpLayerWeights final {
  ops::NormWeights inputNorm;           // input_layernorm
  ops::Projection query;                // self_attn.q_proj
  ops::NormWeights queryNorm;           // self_attn.q_norm, F32 (the q/k prepare kernels' norms)
  ops::Projection output;               // self_attn.o_proj
  ops::NormWeights postAttentionNorm;   // post_attention_layernorm
  ops::NormWeights preFeedforwardNorm;  // pre_feedforward_layernorm
  Gemma4DenseFfnWeights mlp;            // mlp.gate_proj, up_proj, down_proj
  ops::NormWeights postFeedforwardNorm; // post_feedforward_layernorm
  metal::MetalBuffer layerScalar;       // layer_scalar, one bf16
};

struct Gemma4MtpWeights final {
  // Its width and its FFN's (1024 and 8192), as its tensors give them.
  uint32_t hiddenSize = 0;
  uint32_t intermediateSize = 0;
  ops::Projection preProjection; // [hidden, embedding | target hidden]
  std::vector<Gemma4MtpLayerWeights> layers;
  ops::NormWeights finalNorm;
  ops::Projection head;           // model.embed_tokens as the logits' projection, fp32 out
  uint32_t headRows = 0;          // the target's vocabulary
  // Under a keep-list, a copy of its tokens' rows of the head (the last
  // repeated to whole tiles), the token of each row (U32) and the list; none
  // without one. A chain drafts over it where its lane's recent tokens lie in
  // the list (Gemma4MtpChain::add), else over the whole head.
  ops::Projection narrowHead;
  uint32_t narrowRows = 0;
  metal::MetalBuffer narrowTokens;
  std::vector<uint32_t> keepList;
  ops::Projection postProjection; // [target hidden, hidden]
  // The tokens a chain drafts.
  uint32_t depth = 0;
};

// Gemma 4's weights: the Qwen targets' head and records, its layers, the final
// norm, and the full layers' RoPE factors (rope_freqs, F32 [256]), which a
// GGUF's head image holds once for every full layer, as llama.cpp's GGUF
// does; none from an MLX checkpoint, which stores none.
struct Gemma4Weights final : QwenTargetWeightsBase {
  Gemma4Layout layout;
  std::vector<Gemma4LayerWeights> layers;
  ops::NormWeights finalNorm;
  metal::MetalBuffer ropeFactors;
  // Its MTP drafter, where its checkpoint holds one and a start loads it.
  std::optional<Gemma4MtpWeights> mtp;
  // The organs its final-normed rows pass before the head (--organ); none without.
  std::shared_ptr<const ops::OrganSet> organs;
};

// Reads Gemma 4's images (planned by gguf::planImages for gemma4): each
// layer's sections in Gemma4Gguf's order, then the head image's final norm,
// RoPE factors and logits projection (the tied token table, Q6_K), then the
// embedding image; or an MLX checkpoint's (safetensorsTargetPlan), the same
// sections without the RoPE factors.
[[nodiscard]] Gemma4Weights loadGemma4Weights(metal::MetalBackend &backend, Gemma4Layout layout,
                                              const QwenTargetFiles &files);

// A layer's MoE block and its dense FFN, which every Gemma layer has both of
// (qwenTargetGeometry includes each).
[[nodiscard]] const ops::BlockMoeWeights *qwenMoeBlock(const Gemma4LayerWeights &layer) noexcept;
[[nodiscard]] std::optional<ops::SwiGluProjections> denseFfn(const Gemma4LayerWeights &layer) noexcept;

// A layer's dense gate and up projections side by side
// (ops::Projection::sideBySide: one dispatch of rows gate | up, each segment
// the bits of its own plan), which Gemma4Target runs where the two are one
// shape and format (the QAT GGUF's Q4_0 pair); none otherwise, where they
// run apart.
[[nodiscard]] std::optional<ops::Projection> denseGateUp(const Gemma4LayerWeights &layer);
// The projections its layers dispatch beyond what
// qwenTargetGeometry includes of every family (the mixers, the dense FFN's
// gate, up and down): each layer's gate | up (denseGateUp).
void includeFamilyProjections(QwenTargetGeometry &geometry, const Gemma4Weights &weights);
// Its target (Gemma4Target.cpp), and the families' other
// overloads for it: its MLX checkpoints' plan (the GGUF plan's sections from
// mlx-vlm's tensors, Gemma4Target.cpp) and no streamed table.
[[nodiscard]] std::unique_ptr<QwenTarget> makeQwenTarget(const Gemma4Weights &weights,
                                                         const QwenTargetGeometry &geometry,
                                                         metal::MetalBackend &backend,
                                                         const ops::ExecutionPlans &operators,
                                                         uint32_t prefillChunks);
[[nodiscard]] SafetensorsTargetPlan safetensorsTargetPlan(const Gemma4Layout &layout);
[[nodiscard]] SparseRowStoreOptions streamedTableRows(const Gemma4Layout &layout);

} // namespace splash::model
