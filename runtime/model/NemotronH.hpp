#pragma once

// Nemotron-Labs-Cascade-3-30B-A3B (model_type "nemotron_h", GGUF architecture
// "nemotron_h_moe"): a 52-layer hybrid Mamba-2 + MoE + NoPE GQA decoder with
// single-block layers (one RMSNorm at eps=1e-5 + one mixer + residual add):
//  - 23 Mamba-2 ('M') layers: 64 heads x 64 head_dim (inner 4096), 8 groups,
//    state size 128, 4-tap causal conv1d with bias and SiLU, grouped RMSNorm
//    after gating (norm_before_gate=False, group size 512, eps=1e-5), exact
//    FP32 recurrent state.
//  - 23 MoE ('E') layers: 128 routed ungated ReLU^2 experts (width 1856, top-6
//    biased sigmoid router normalized and scaled by 2.5) plus 1 dense ReLU^2
//    shared expert (width 3712).
//  - 6 NoPE attention ('*') layers (indices 5, 12, 19, 26, 33, 42): 32 query
//    heads, 2 KV heads, head_dim 128, no RoPE, no Q/K norm, no output gate,
//    no sinks.
//  - Draftless serving (no DFlash2 draft model). A checkpoint may hold an MTP
//    head (mtp.layers.0, an attention block fusing a token's embedding with
//    the hidden row before it, and mtp.layers.1, a MoE block), whose chains
//    the target's steps verify (NemotronHLayout::mtpDepth).
//
// Architecture conventions informed by incoai/splash#771 (@ansoncat).

#include "QwenHybridLayout.hpp"
#include "QwenTarget.hpp"
#include "QwenTargetFiles.hpp"
#include "ops/Linear.hpp"
#include "ops/Mamba2.hpp"
#include "ops/MoE.hpp"
#include "ops/Normalization.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <string_view>
#include <variant>

namespace splash::model {

struct GgufTargetPlan;
class SafetensorsCheckpoint;
struct SafetensorsTargetPlan;
struct SparseRowStoreOptions;

enum class NemotronHLayerKind : uint8_t { Mamba2, Moe, Attention };

// Layer schedule of nvidia/Nemotron-Labs-Cascade-3-30B-A3B (52 layers):
// 23 Mamba-2 ('M'), 23 MoE ('E'), 6 Attention ('*').
inline constexpr std::string_view kNemotronCascade3Pattern =
    "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME";

inline constexpr uint64_t nemotronPatternMask(std::string_view pattern, char symbol) noexcept {
  uint64_t mask = 0;
  for (size_t i = 0; i < pattern.size() && i < 64; ++i)
    if (pattern[i] == symbol) mask |= uint64_t{1} << i;
  return mask;
}

// The MTP head's blocks, images after the layers', and its state beside a
// lane's Mamba-2 state (GdnStateLayout::auxiliaryBytes): a ring of the K/V
// rows of its latest positions, position t in row t % kNemotronMtpRing, then
// one of the target's final-normed hidden rows, position t in row
// t % kNemotronMtpHidden. A verify writes the rows of every row it laid, whose
// positions past those its lane retained the lane's next step writes again:
// its attention leaves out the kNemotronMtpHidden oldest rows, which such rows
// may have overwritten, so that a state needs no trim.
inline constexpr uint32_t kNemotronMtpBlocks = 2;
inline constexpr uint32_t kNemotronMtpRing = 1024;
inline constexpr uint32_t kNemotronMtpHidden = ExecutionLimits::targetVerifyRows;
// The tokens an MTP head's chain drafts by default, the depth Nemotron 3.5
// Lightning's head decoded fastest at of those measured, and the most a verify
// block's rows past its anchor take.
inline constexpr uint32_t kDefaultMtpDepth = 2;
inline constexpr uint32_t kMaximumMtpDepth = kNemotronMtpHidden - 1;

inline constexpr uint64_t kNemotronCascade3AttentionMask = nemotronPatternMask(kNemotronCascade3Pattern, '*');
inline constexpr uint64_t kNemotronCascade3MambaMask = nemotronPatternMask(kNemotronCascade3Pattern, 'M');

struct NemotronHLayout final : QwenHybridLayout {
  static constexpr std::string_view modelType = "nemotron_h";
  static constexpr bool flatConfig = true;
  static constexpr std::string_view ggufArchitecture = "nemotron_h_moe";
  static constexpr bool hasDraft = false;

  // Its checkpoints may hold an MTP head, which a start loads with the target.
  static constexpr bool targetDrafter = true;

  std::string_view layerPattern = kNemotronCascade3Pattern;
  // The tokens a chain of the checkpoint's MTP head drafts, 0 for a target
  // that loads none (withMtpHead).
  uint32_t mtpDepth = 0;

  // Measured mean of backbone.layers.{5,12,19,26,33,42}.norm.weight across
  // nvidia/Nemotron-Labs-Cascade-3-30B-A3B BF16 safetensors: 0.7734.
  constexpr NemotronHLayout()
      : QwenHybridLayout{{.nativeContextTokens = 1'048'576,
                          .layers = 52,
                          .hiddenSize = 2688,
                          .vocabularySize = 131'072,
                          .packedGdnWidth = 10'304,
                          .packedFullWidth = 4608,
                          .convolutionDimension = 6144,
                          .gdnKeyHeads = 8,
                          .gdnValueHeads = 64,
                          .gdnHeadDimension = 64,
                          .mamba2StateDimension = 128,
                          .attentionWidth = 4096,
                          .attentionQueryHeads = 32,
                          .attentionKvHeads = 2,
                          .attentionHeadDimension = 128,
                          .attentionGate = false,
                          .attentionSinks = false,
                          .attentionQkNorm = false,
                          .float32NormsOnly = true,
                          .attentionNormMean = 0.7734F,
                          .rotaryPairs = 0,
                          .rotaryTheta = 0.0F,
                          .unrotatedLayers = (uint64_t{1} << 6) - 1,
                          .fullAttentionPeriod = 0,
                          .attentionLayerMask = kNemotronCascade3AttentionMask,
                          .recurrentLayerMask = kNemotronCascade3MambaMask,
                          .rmsEpsilon = SPLASH_RMS_EPSILON_E5,
                          .stopTokens = {2, 11},
                          .ffnKind = QwenFfnKind::SparseMoe,
                          .intermediateSize = 3712,
                          .experts = 128,
                          .expertsPerToken = 6,
                          .expertIntermediateSize = 1856,
                          .moeRouter = ops::MoeRouter::SigmoidNormalized,
                          .sharedExpertSlices = 0,
                          .sharedExpertGate = false,
                          .expertSelectionBias = true,
                          .expertRoutedScale = 2.5F,
                          .expertUngatedRelu2 = true,
                          .leadingDenseLayers = 0,
                          .loraAdapters = false},
                         "Nemotron-Cascade-3-30B-A3B"} {}
  // A family of the architecture.
  constexpr explicit NemotronHLayout(const QwenHybridLayout &family) : QwenHybridLayout(family) {}

  [[nodiscard]] constexpr NemotronHLayerKind layerKind(uint32_t layer) const noexcept {
    const char c = layer < layerPattern.size() ? layerPattern[layer] : 'M';
    if (c == '*') return NemotronHLayerKind::Attention;
    if (c == 'E') return NemotronHLayerKind::Moe;
    return NemotronHLayerKind::Mamba2;
  }
  [[nodiscard]] constexpr uint32_t moeLayerCount() const noexcept {
    uint32_t count = 0;
    for (const char c : layerPattern) count += (c == 'E');
    return count;
  }
  [[nodiscard]] constexpr ops::Mamba2Shape mamba2Shape() const noexcept {
    return {gdnKeyHeads, gdnValueHeads, gdnHeadDimension, mamba2StateDimension};
  }
  // The values of a K/V row of the MTP head: its heads' keys, then values.
  [[nodiscard]] constexpr uint32_t mtpKvWidth() const noexcept {
    return 2 * attentionKvHeads * attentionHeadDimension;
  }
  [[nodiscard]] constexpr uint64_t mtpRingBytes() const noexcept {
    return uint64_t{kNemotronMtpRing} * mtpKvWidth() * GdnStateLayout::bfloat16Bytes;
  }
  // The Mamba-2 layers' state and, with an MTP head, the head's.
  [[nodiscard]] constexpr GdnStateLayout gdnStateLayout() const noexcept {
    GdnStateLayout state = QwenHybridLayout::gdnStateLayout();
    if (mtpDepth)
      state.auxiliaryBytes =
          mtpRingBytes() + uint64_t{kNemotronMtpHidden} * hiddenSize * GdnStateLayout::bfloat16Bytes;
    return state;
  }

  bool operator==(const NemotronHLayout &) const = default;
};

// NVIDIA-Nemotron-3.5-Lightning-30B-A3B: Cascade-3's architecture, sizes and
// layer schedule, with a 262,144-token window (its max_position_embeddings).
// Its attention norms' mean is Cascade-3's until one is measured on its own
// checkpoint: the storage it tells holds within 0.5 of it.
inline constexpr NemotronHLayout kNemotronLightningLayout = [] {
  QwenHybridLayout family = NemotronHLayout{};
  family.nativeContextTokens = 262'144;
  family.family = "Nemotron-3.5-Lightning-30B-A3B";
  return NemotronHLayout{family};
}();

struct NemotronHMamba2Weights final {
  ops::Projection inputProjection;  // [10304, 2688]: z (4096) | xBC (6144) | dt (64)
  ops::Mamba2Weights mamba;         // conv, convBias, a (-exp(A_log)), dtBias, d, norm
  ops::Projection outputProjection; // [2688, 4096]
};

struct NemotronHMoeWeights final {
  ops::BlockMoeWeights routed; // 128 ungated ReLU^2 routed experts + biased sigmoid router
  ops::Projection sharedUp;    // [3712, 2688]
  ops::Projection sharedDown;  // [2688, 3712]
};

using NemotronHLayerMixer = std::variant<NemotronHMamba2Weights, NemotronHMoeWeights, QwenAttentionWeights>;

struct NemotronHLayerWeights final {
  ops::NormWeights norm;
  NemotronHLayerMixer mixer;
};

// The checkpoint's MTP head: h = fusion(embeddingNorm(token's embedding) |
// hiddenNorm(hidden row that selected the token)), h += attention over its own
// K/V, h += its MoE block, and finalNorm(h), which the target's vocabulary
// head reads and the chain's next step takes as its hidden row.
struct NemotronHMtpWeights final {
  ops::Projection fusion; // [2688, 2 * 2688]
  ops::NormWeights embeddingNorm, hiddenNorm;
  ops::NormWeights attentionNorm;
  ops::Projection query;    // [4096, 2688]
  ops::Projection keyValue; // [512, 2688]: k | v
  ops::Projection output;   // [2688, 4096]
  ops::NormWeights moeNorm;
  NemotronHMoeWeights moe;
  ops::NormWeights finalNorm;
};

struct NemotronHWeights final : QwenTargetWeightsBase {
  NemotronHLayout layout;
  std::vector<NemotronHLayerWeights> layers;
  ops::NormWeights finalNorm;
  std::optional<NemotronHMtpWeights> mtp;
};

// Whether a safetensors checkpoint holds an MTP head: any tensor under mtp.,
// which must then be a whole head (safetensorsTargetPlan).
[[nodiscard]] bool holdsMtpHead(const SafetensorsCheckpoint &checkpoint);

void requireNemotronHLayout(const NemotronHLayout &layout);

[[nodiscard]] NemotronHWeights loadNemotronHWeights(metal::MetalBackend &backend, NemotronHLayout layout,
                                                    const QwenTargetFiles &files);

[[nodiscard]] GgufTargetPlan ggufTargetPlan(const NemotronHLayout &layout);
[[nodiscard]] SafetensorsTargetPlan safetensorsTargetPlan(const NemotronHLayout &layout);
[[nodiscard]] SparseRowStoreOptions streamedTableRows(const NemotronHLayout &layout);

[[nodiscard]] std::unique_ptr<QwenTarget> makeQwenTarget(const NemotronHWeights &weights,
                                                         const QwenTargetGeometry &geometry,
                                                         metal::MetalBackend &backend,
                                                         const ops::ExecutionPlans &operators,
                                                         uint32_t prefillChunks);
// The MTP head's own scratch, which its prompt rows and drafts share.
[[nodiscard]] QwenTargetScratchBytes qwenTargetScratchBytes(const NemotronHLayout &layout,
                                                            const QwenTargetGeometry &geometry, uint32_t prefillChunks,
                                                            uint64_t tableRowBytes);

inline void includeMixer(QwenTargetGeometry &geometry, const NemotronHLayerMixer &mixer) {
  std::visit(
      [&](const auto &kind) {
        using T = std::decay_t<decltype(kind)>;
        if constexpr (std::is_same_v<T, NemotronHMoeWeights>) {
          geometry.include(kind.sharedUp);
          geometry.include(kind.sharedDown);
        } else {
          geometry.include(kind.inputProjection);
          geometry.include(kind.outputProjection);
        }
      },
      mixer);
}

// The MTP head's projections, whose plans the arenas' linear scratch holds.
inline void includeFamilyProjections(QwenTargetGeometry &geometry, const NemotronHWeights &weights) {
  if (!weights.mtp) return;
  const NemotronHMtpWeights &head = *weights.mtp;
  for (const ops::Projection *projection :
       {&head.fusion, &head.query, &head.keyValue, &head.output, &head.moe.sharedUp, &head.moe.sharedDown})
    geometry.include(*projection);
}

[[nodiscard]] inline const ops::BlockMoeWeights *qwenMoeBlock(const NemotronHLayerWeights &layer) noexcept {
  if (const auto *moe = std::get_if<NemotronHMoeWeights>(&layer.mixer)) return &moe->routed;
  return nullptr;
}

[[nodiscard]] inline std::optional<ops::SwiGluProjections> denseFfn(const NemotronHLayerWeights &) noexcept {
  return std::nullopt;
}

} // namespace splash::model
