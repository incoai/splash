#pragma once

// NemoChonk (Mistral 5 Nano): layout, weights and target factory. A layer is a block: a mixer, a gated delta
// product or attention over selected tokens, then a mixture, a dense FFN or nothing. The residual is three streams.

#include "QwenHybridLayout.hpp"
#include "QwenTarget.hpp"
#include "QwenTargetFiles.hpp"
#include "ops/DeltaProduct.hpp"
#include "ops/Linear.hpp"
#include "ops/MoE.hpp"
#include "ops/Normalization.hpp"
#include "ops/TokenAttention.hpp"
#include "ops/TokenIndexer.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <variant>
#include <vector>

namespace splash::model {

struct GgufTargetPlan;
struct SafetensorsTargetPlan;
struct SparseRowStoreOptions;

// What a file states. The masks have a bit a block; one in neither FFN mask has no FFN.
struct NemoChonkSizes final {
  std::string_view family;
  uint32_t blocks = 0;
  uint64_t attention = 0;
  uint64_t mixture = 0;
  uint64_t dense = 0;
  uint32_t contextTokens = 0;
  uint32_t hiddenSize = 0;
  uint32_t vocabularySize = 0;
  uint32_t intermediateSize = 0;
  uint32_t deltaHeads = 0;
  uint32_t queryHeads = 0;
  uint32_t indexerHeads = 0;
  uint32_t selectedTokens = 0;
  uint32_t experts = 0;
  uint32_t expertsPerToken = 0;
  uint32_t latentSize = 0;
  uint32_t expertIntermediateSize = 0;
  float routedScale = 0.0F;
  // Whether the sizes agree with each other and with what the kernels take.
  [[nodiscard]] constexpr bool valid() const noexcept;
  bool operator==(const NemoChonkSizes &) const = default;
};
inline constexpr NemoChonkSizes kNemoChonkNano{.family = "NemoChonk-Nano-95B-A7B",
                                               .blocks = 40,
                                               .attention = 0x11'0842'1088,
                                               .mixture = 0x37'7BDE'F7B8,
                                               .dense = 0xC0'0000'0003,
                                               .contextTokens = 1'048'576,
                                               .hiddenSize = 3072,
                                               .vocabularySize = 262'144,
                                               .intermediateSize = 12'288,
                                               .deltaHeads = 24,
                                               .queryHeads = 16,
                                               .indexerHeads = 4,
                                               .selectedTokens = 2048,
                                               .experts = 512,
                                               .expertsPerToken = 10,
                                               .latentSize = 768,
                                               .expertIntermediateSize = 4096,
                                               .routedScale = 3.16F};

struct NemoChonkLayout final : QwenHybridLayout {
  static constexpr std::string_view modelType = "mistral_large5";
  static constexpr std::string_view ggufArchitecture = "nemochonk";
  static constexpr ops::VisionTower visionTower = ops::VisionTower::Pixtral;
  // Its layers rotate nothing by position.
  static constexpr bool sequentialImagePositions = true;
  static constexpr uint32_t kStreams = 3;

  NemoChonkSizes sizes;

  constexpr explicit NemoChonkLayout(const NemoChonkSizes &sizes = kNemoChonkNano)
      : QwenHybridLayout{{.nativeContextTokens = sizes.contextTokens,
                          .layers = sizes.blocks,
                          .hiddenSize = sizes.hiddenSize,
                          .vocabularySize = sizes.vocabularySize,
                          .packedFullWidth = ops::TokenAttentionShape{sizes.queryHeads}.packedWidth(),
                          .deltaProduct = {sizes.deltaHeads, packedDeltaWidth(sizes.deltaHeads)},
                          .attentionWidth = sizes.queryHeads * TOKEN_ATTENTION_HEAD_DIMENSION,
                          .attentionQueryHeads = sizes.queryHeads,
                          .attentionKvHeads = 1,
                          .attentionHeadDimension = TOKEN_ATTENTION_HEAD_DIMENSION,
                          .attentionGate = false,
                          .float32NormsOnly = true,
                          // Never read: there are no attention q and k norms.
                          .attentionNormMean = 1.0F,
                          .attentionLayerMask = sizes.attention,
                          .rmsEpsilon = SPLASH_RMS_EPSILON_E5,
                          .maskToken = 999,
                          .stopTokens = {2},
                          .draftReads = DraftReads::MixerInputs,
                          .ffnKind = QwenFfnKind::SparseMoe,
                          .intermediateSize = sizes.intermediateSize,
                          .experts = sizes.experts,
                          .expertsPerToken = sizes.expertsPerToken,
                          .expertIntermediateSize = sizes.expertIntermediateSize,
                          .expertInputSize = sizes.latentSize,
                          .expertActivation = ops::ExpertActivation::ClampedSquare,
                          .moeRouter = ops::MoeRouter::SigmoidNormalized,
                          .sharedExpertSlices = 0,
                          .sharedExpertGate = false,
                          .expertSelectionBias = true,
                          .expertRoutedScale = sizes.routedScale,
                          .mixtureLayerMask = sizes.mixture,
                          .residualStreams = kStreams,
                          .indexerHeads = sizes.indexerHeads,
                          .indexerHeadDimension = TOKEN_INDEXER_DIMENSION,
                          .indexerTopBlocks = sizes.selectedTokens,
                          .indexerBlockTokens = 1,
                          .streamsTokenTable = true},
                         sizes.family},
        sizes(sizes) {
    unrotatedLayers = (uint64_t{1} << attentionLayerCount()) - 1;
    // Adapters update the mixers' outputs, the FFNs' downs and the mixtures' latent-ups (LoraAdapter.hpp).
    loraAdapters = true;
  }

  [[nodiscard]] constexpr bool mixes(uint32_t block) const noexcept { return sizes.mixture >> block & 1; }
  [[nodiscard]] constexpr bool dense(uint32_t block) const noexcept { return sizes.dense >> block & 1; }
  // Where the block's mixer stands among the sublayers, by which drafts name what they read; past the last block the
  // readout.
  [[nodiscard]] constexpr uint32_t sublayer(uint32_t block) const noexcept {
    return block + bitsBelow(sizes.mixture | sizes.dense, block);
  }
  [[nodiscard]] constexpr uint32_t draftLayers() const noexcept { return sublayer(layers); }
  [[nodiscard]] constexpr std::optional<uint32_t> draftLayer(uint32_t id) const noexcept {
    for (uint32_t block = 0; block <= layers; ++block)
      if (sublayer(block) == id) return block;
    return std::nullopt;
  }
  [[nodiscard]] constexpr ops::TokenIndexerShape indexer() const noexcept {
    return {hiddenSize, sizes.indexerHeads, sizes.selectedTokens};
  }
  [[nodiscard]] constexpr ops::TokenAttentionShape attention() const noexcept {
    return {sizes.queryHeads, sizes.selectedTokens};
  }
  [[nodiscard]] constexpr GdnStateLayout gdnStateLayout() const noexcept {
    return {.layers = gdnLayerCount(),
            .convolutionHistory = kGdnConvolutionTaps - 1,
            .convolutionChannels = deltaProduct.channels(),
            .recurrentGroups = deltaProduct.heads,
            .recurrentRows = DELTA_PRODUCT_VALUE,
            .recurrentColumns = DELTA_PRODUCT_KEY,
            .tapeLayerBytes = ops::DeltaProduct::tapeLayerBytes(deltaProduct)};
  }
  bool operator==(const NemoChonkLayout &) const = default;

private:
  [[nodiscard]] static constexpr uint32_t packedDeltaWidth(uint32_t heads) noexcept {
    const uint32_t values = ops::DeltaProductShape{heads}.packedValues();
    return (values + GGUF_TILE_COLUMNS - 1) / GGUF_TILE_COLUMNS * GGUF_TILE_COLUMNS;
  }
};

constexpr bool NemoChonkSizes::valid() const noexcept {
  const uint64_t every = blocks < 64 ? (uint64_t{1} << blocks) - 1 : ~uint64_t{0};
  if (!blocks || blocks > 64 || !attention || attention == every || !mixture || mixture & dense ||
      (attention | mixture | dense) & ~every || !contextTokens || !hiddenSize || !vocabularySize || !intermediateSize ||
      !indexerHeads || !selectedTokens || !latentSize || !(routedScale > 0.0F))
    return false;
  const NemoChonkLayout layout(*this);
  return layout.deltaProduct.valid() && layout.moeBlockShape().valid() && layout.kvLayout().valid() &&
         layout.gdnStateLayout().valid();
}

static_assert([] {
  constexpr NemoChonkLayout nano;
  const auto reads = [&](uint32_t id, uint32_t block) { return nano.draftLayer(id) == block; };
  return kNemoChonkNano.valid() && nano.gdnLayerCount() == 32 && nano.attentionLayerCount() == 8 &&
         nano.moeBlock(39) == 28 && nano.deltaProduct.packedWidth == 18'560 &&
         nano.gdnStateLayout().tapeLayerBytes == 989'184 && nano.draftLayers() == 72 && reads(5, 3) && reads(21, 12) &&
         reads(39, 22) && reads(57, 32) && reads(72, 40) && !nano.draftLayer(6);
}());

struct NemoChonkDeltaWeights final {
  ops::Projection inputProjection;  // q | k | v | z | beta | alpha, a head's updates side by side
  ops::DeltaProductWeights rule;
  ops::Projection outputProjection;
};
struct NemoChonkAttentionWeights final {
  ops::Projection inputProjection;  // q | k | v
  ops::TokenIndexerWeights indexer;
  ops::Projection outputProjection;
};
// down(clampedSquare(up x))
struct NemoChonkFfnWeights final {
  ops::Projection up;
  ops::Projection down;
};
struct NemoChonkMixtureWeights final {
  metal::MetalBuffer read;  // F32 [kStreams], of the streams before the mixer
  ops::NormWeights norm;
  ops::Projection latentDown;
  ops::Projection latentUp;
  ops::NormWeights routedNorm;  // [latent]
  ops::BlockMoeWeights experts;
};
// A read weighs the streams by F32 [kStreams]; a write is h_s = keep_s h_s + gain_s u, F32 [2][kStreams] of keep, then
// gain.
struct NemoChonkLayerWeights final {
  metal::MetalBuffer mixerRead;
  ops::NormWeights mixerNorm;
  std::variant<NemoChonkDeltaWeights, NemoChonkAttentionWeights> mixer;
  metal::MetalBuffer mixerWrite;
  // Empty in a block without FFN; `ffn` is the dense FFN or the mixture's shared expert.
  metal::MetalBuffer ffnRead;
  ops::NormWeights ffnNorm;
  metal::MetalBuffer ffnWrite;
  std::optional<NemoChonkFfnWeights> ffn;
  std::optional<NemoChonkMixtureWeights> mixture;
};
struct NemoChonkWeights final : QwenTargetWeightsBase {
  NemoChonkLayout layout;
  std::vector<NemoChonkLayerWeights> layers;
  metal::MetalBuffer headRead;
  ops::NormWeights finalNorm;
};

// Throws unless the layout's values agree with each other and with the kernels' constants.
void requireQwenLayout(const NemoChonkLayout &layout);
[[nodiscard]] NemoChonkWeights loadTargetWeights(metal::MetalBackend &backend, NemoChonkLayout layout,
                                                 const QwenTargetFiles &files);
[[nodiscard]] GgufTargetPlan ggufTargetPlan(const NemoChonkLayout &layout);
[[nodiscard]] SafetensorsTargetPlan safetensorsTargetPlan(const NemoChonkLayout &layout);

[[nodiscard]] QwenTargetGeometry qwenTargetGeometry(const NemoChonkWeights &weights,
                                                    std::span<const uint32_t> captureLayers);
[[nodiscard]] std::unique_ptr<QwenTarget> makeQwenTarget(const NemoChonkWeights &weights,
                                                         const QwenTargetGeometry &geometry,
                                                         metal::MetalBackend &backend,
                                                         const ops::ExecutionPlans &operators, uint32_t prefillChunks);
// `tableRowBytes`: a streamed token table's row; zero when the table loads.
[[nodiscard]] QwenTargetScratchBytes qwenTargetScratchBytes(const NemoChonkLayout &layout,
                                                            const QwenTargetGeometry &geometry,
                                                            uint32_t prefillChunks, uint64_t tableRowBytes);
[[nodiscard]] ops::AttentionWorkspace qwenTargetAttentionWorkspace(const NemoChonkLayout &layout,
                                                                   const ops::ExecutionPlans &operators,
                                                                   const QwenTargetGeometry &geometry,
                                                                   ops::StepKind step);
[[nodiscard]] SparseRowStoreOptions streamedTableRows(const NemoChonkLayout &layout);

} // namespace splash::model
