#pragma once

// The Qwen4 architecture (Qwen3.8-Flash-Next, Qwen4-35B-A3B): the Qwen3.5 MoE hybrid with hyper-connections for norms,
// QSA sparse attention and a PLE n-gram embedding.

#include "LayerLoop.hpp"
#include "Qwen4Loop.hpp"
#include "QwenHybridLayout.hpp"
#include "QwenTarget.hpp"
#include "QwenTargetFiles.hpp"
#include "metal/abi/BlockIndexer.h"
#include "metal/abi/HyperConnection.h"
#include "metal/abi/NgramEmbedding.h"
#include "metal/abi/RoPE.h"
#include "ops/MoE.hpp"
#include "ops/Normalization.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string_view>
#include <vector>

namespace splash::model {

struct GgufTargetPlan;
struct SafetensorsTargetPlan;
struct SparseRowStoreOptions;

struct Qwen4ExpLayout final : QwenHybridLayout {
  // Checkpoints of Qwen4-35B-A3B name qwen4_moe_text.
  static constexpr std::string_view modelType = "qwen4_exp_text";
  static constexpr std::array<std::string_view, 1> otherModelTypes{"qwen4_moe_text"};
  static constexpr std::string_view ggufArchitecture = "qwen4exp";
  // The end-of-sequence token cuts an n-gram short; the image token stands at every position of an image.
  uint32_t pleEosToken = stopTokens.ids[0];
  uint32_t pleImageToken = 248056;
  // The reference's config default, which no config.json states.
  uint64_t pleSeed = 1234;
  // A loop adapter's loop (model/Qwen4Loop.hpp): layers [loopFirstLayer, loopEndLayer) run loopPasses times a token,
  // and `layers` then counts layer applications. loopMixerLayers has a bit a weight layer.
  uint32_t loopFirstLayer = 0;
  uint32_t loopEndLayer = 0;
  uint32_t loopPasses = 1;
  uint64_t loopMixerLayers = 0;

  // Qwen3.8-Flash-Next's.
  constexpr Qwen4ExpLayout()
      : QwenHybridLayout{{.nativeContextTokens = 262'144,
                          .yarnContextTokens = 1'010'000,
                          .layers = 48,
                          .hiddenSize = 2560,
                          .vocabularySize = 248320,
                          // qkv 10240 | z 6144 | beta, alpha 96, to whole 64-column tiles.
                          .packedGdnWidth = 16512,
                          .packedFullWidth = 13312,
                          .convolutionDimension = 10240,
                          .gdnKeyHeads = 16,
                          .gdnValueHeads = 48,
                          .gdnHeadDimension = 128,
                          .gdnSigmoidGate = true,
                          .attentionWidth = 6144,
                          .attentionQueryHeads = 24,
                          .attentionKvHeads = 2,
                          .attentionHeadDimension = 256,
                          .float32NormsOnly = true,
                          .attentionNormMean = 1.454F,
                          .rotaryPairs = SPLASH_TARGET_ROPE_PAIRS,
                          .rotaryTheta = 10'000'000.0F,
                          .fullAttentionPeriod = 4,
                          .maskToken = 248077,
                          .stopTokens = {248044, 248046},
                          .draftVocabulary = kQwenDraftVocabulary,
                          .narrowDraftVocabulary = kQwenNarrowDraftVocabulary,
                          .ffnKind = QwenFfnKind::SparseMoe,
                          .experts = 512,
                          .expertsPerToken = 10,
                          .expertIntermediateSize = 640,
                          .hyperConnections = 4,
                          .hyperRank = 320,
                          .indexerHeads = 4,
                          .indexerHeadDimension = 128,
                          .indexerTopBlocks = 512,
                          .indexerBlockTokens = 4,
                          .pleLayer = 1,
                          .pleNgram = 3,
                          .pleHeadsPerNgram = 8,
                          .pleHeadDimension = 160,
                          .pleConvolutionTaps = 4},
                         "Qwen3.8-Flash-Next"} {}
  constexpr explicit Qwen4ExpLayout(const QwenHybridLayout &family) : QwenHybridLayout(family) {}
  bool operator==(const Qwen4ExpLayout &) const = default;

  [[nodiscard]] constexpr bool looped() const noexcept { return loopPasses > 1; }
  [[nodiscard]] constexpr uint32_t weightLayers() const noexcept {
    return layers - (loopPasses - 1) * (loopEndLayer - loopFirstLayer);
  }
  [[nodiscard]] constexpr LayerLoop loop() const noexcept {
    return {weightLayers(), loopFirstLayer, loopEndLayer, loopPasses};
  }
  // Whether a loop fits: whole periods of attention layers, after the PLE layer, whose history a pass would advance
  // again, with its mixers inside it.
  [[nodiscard]] constexpr bool loopFits(uint32_t first, uint32_t end, uint32_t passes,
                                        uint64_t mixers) const noexcept {
    const uint64_t below = [](uint32_t n) { return n >= 64 ? ~uint64_t{0} : (uint64_t{1} << n) - 1; }(end);
    const uint64_t inside = first >= 64 ? 0 : below & ~((uint64_t{1} << first) - 1);
    return !looped() && passes >= 2 && first < end && end <= layers && first < 64 && fullAttentionPeriod &&
           (end - first) % fullAttentionPeriod == 0 && (!pleNgram || pleLayer < first) && (mixers & ~inside) == 0;
  }
  [[nodiscard]] constexpr Qwen4ExpLayout withLoop(uint32_t first, uint32_t end, uint32_t passes,
                                                  uint64_t mixers) const noexcept {
    Qwen4ExpLayout looped = *this;
    looped.layers = layers + (passes - 1) * (end - first);
    looped.loopFirstLayer = first;
    looped.loopEndLayer = end;
    looped.loopPasses = passes;
    looped.loopMixerLayers = mixers;
    return looped;
  }
  // The layout its weights load as: its own without the loop.
  [[nodiscard]] constexpr Qwen4ExpLayout weightLayout() const noexcept {
    Qwen4ExpLayout base = *this;
    base.layers = weightLayers();
    base.loopFirstLayer = base.loopEndLayer = 0;
    base.loopPasses = 1;
    base.loopMixerLayers = 0;
    return base;
  }
};

// Qwen4-35B-A3B, whose native window is the runtime's, so YaRN does not stretch it.
inline constexpr Qwen4ExpLayout kQwen4_35BLayout{
    QwenHybridLayout{{.nativeContextTokens = 1'048'576,
                      .yarnContextTokens = 0,
                      .layers = 40,
                      .hiddenSize = 2048,
                      .vocabularySize = 248320,
                      // qkv 8192 | z 4096 | beta, alpha 64, as Qwen3.6-35B-A3B packs its rows.
                      .packedGdnWidth = 12544,
                      .packedFullWidth = 9216,
                      .convolutionDimension = 8192,
                      .gdnKeyHeads = 16,
                      .gdnValueHeads = 32,
                      .gdnHeadDimension = 128,
                      .gdnSigmoidGate = true,
                      .attentionWidth = 4096,
                      .attentionQueryHeads = 16,
                      .attentionKvHeads = 2,
                      .attentionHeadDimension = 256,
                      .float32NormsOnly = true,
                      // Its release's q and k norms store 0.490 below theirs.
                      .attentionNormMean = 1.490F,
                      .rotaryPairs = SPLASH_TARGET_ROPE_PAIRS,
                      .rotaryTheta = 10'000'000.0F,
                      .fullAttentionPeriod = 4,
                      .maskToken = 248077,
                      .stopTokens = {248044, 248046},
                      .draftVocabulary = kQwenDraftVocabulary,
                      .narrowDraftVocabulary = kQwenNarrowDraftVocabulary,
                      .draftReads = DraftReads::NextMix,
                      .ffnKind = QwenFfnKind::SparseMoe,
                      .experts = 256,
                      .expertsPerToken = 8,
                      .expertIntermediateSize = 512,
                      .hyperConnections = 4,
                      .hyperRank = 256,
                      .indexerHeads = 4,
                      .indexerHeadDimension = 128,
                      .indexerTopBlocks = 512,
                      .indexerBlockTokens = 4,
                      .pleLayer = 1,
                      .pleNgram = 3,
                      .pleHeadsPerNgram = 8,
                      .pleHeadDimension = 128,
                      .pleConvolutionTaps = 4,
                      // Its attention was trained for NVFP4 KV.
                      .kvFormats = kv::kElementFormats | kv::formatBit(kv::Format::Nvfp4)},
                     "Qwen4-35B-A3B"}};

// Agnes-3.1-Flash: Qwen4-35B-A3B's shape at 48 layers, as its GGUF header states.
inline constexpr Qwen4ExpLayout kAgnes31FlashLayout = [] {
  Qwen4ExpLayout layout = kQwen4_35BLayout;
  layout.layers = 48;
  layout.family = "Agnes-3.1-Flash";
  // Qwen4-35B-A3B's draft reads layers 19, 23, 27, 31 and 35 of 40, which are 27, 31, 35, 39 and 43 of 48 counted
  // from the end; those layers are the full-attention ones.
  layout.draftReadIds = {27, 31, 35, 39, 43};
  layout.draftReadCount = 5;
  return layout;
}();

constexpr bool compiledForQwen4Kernels(const Qwen4ExpLayout &layout) {
  return layout.hyperConnections == HYPER_CONNECTION_MAXIMUM_STREAMS &&
         hyper_connection_norm_compiled(layout.hiddenSize) && layout.pleNgram <= NGRAM_EMBEDDING_MAXIMUM_NGRAM &&
         layout.pleHeads() <= NGRAM_EMBEDDING_MAXIMUM_HEADS && layout.indexerHeads == BLOCK_INDEXER_HEADS &&
         layout.indexerHeadDimension == BLOCK_INDEXER_DIMENSION && layout.indexerBlockTokens == BLOCK_INDEXER_BLOCK;
}
static_assert(compiledForQwen4Kernels(Qwen4ExpLayout{}) && compiledForQwen4Kernels(kQwen4_35BLayout),
              "the hyper-connection, n-gram and QSA kernels are compiled for each Qwen4 family's shape");

// Looped-Qwen4-35B-A3B's loop: layers 12-27 three times a token, 72 applications.
static_assert([] {
  constexpr uint64_t mixers = uint64_t{1} << 15 | uint64_t{1} << 19 | uint64_t{1} << 23 | uint64_t{1} << 27;
  static_assert(kQwen4_35BLayout.loopFits(12, 28, 3, mixers) && kQwen4_35BLayout.loop().applications() == 40);
  constexpr Qwen4ExpLayout looped = kQwen4_35BLayout.withLoop(12, 28, 3, mixers);
  constexpr LayerLoop loop = looped.loop();
  for (uint32_t application = 0; application < looped.layers; ++application)
    if (looped.isFullAttentionLayer(application) != looped.isFullAttentionLayer(loop.weightLayer(application)))
      return false;
  return looped.layers == 72 && looped.weightLayout() == kQwen4_35BLayout && loop.weightLayer(28) == 12 &&
         loop.pass(59) == 2 && loop.weightLayer(60) == 28 && loop.lastApplication(19) == 51 &&
         loop.lastApplication(35) == 67 && looped.attentionLayerCount() == 18 && !looped.loopFits(12, 28, 3, mixers);
}());

// The multiplier of each n-gram position (0 past pleNgram), each head's table rows and the table's.
struct Qwen4PleHash final {
  std::array<uint64_t, NGRAM_EMBEDDING_MAXIMUM_NGRAM> multipliers{};
  std::vector<uint32_t> headOffsets;
  std::vector<uint32_t> headVocabularies;
  uint64_t tableRows = 0;
};

// The reference's multipliers (_build_layer_multipliers), for a checkpoint that keeps no hash buffers.
[[nodiscard]] std::vector<uint64_t> qwen4PleMultipliers(const Qwen4ExpLayout &layout);

// One mix; the injection weights are [hyperConnections][streamWidth()], for a mix that has them.
struct Qwen4HyperWeights final {
  ops::NormWeights norm;
  ops::Projection down;
  ops::Projection up;
  metal::MetalBuffer inject;
};

// The QSA indexer of a full-attention layer: query [heads * dim, hidden] and key [dim, hidden].
struct Qwen4IndexerWeights final {
  ops::Projection query;
  ops::Projection key;
  ops::NormWeights queryNorm;
  ops::NormWeights keyNorm;
};

// The PLE layer; its convolution's taps are [streamWidth()][taps] F32.
struct Qwen4PleWeights final {
  ops::Projection key;
  ops::Projection value;
  ops::NormWeights keyNorm;
  ops::NormWeights queryNorm;
  ops::NormWeights convolutionNorm;
  metal::MetalBuffer convolution;
};

struct Qwen4ExpLayerWeights final {
  Qwen4HyperWeights mixerHyper;
  QwenMixerWeights mixer;
  std::optional<Qwen4IndexerWeights> indexer;
  Qwen4HyperWeights ffnHyper;
  ops::BlockMoeWeights ffn;
  std::optional<Qwen4PleWeights> ple;
};

struct Qwen4ExpWeights final : QwenTargetWeightsBase {
  Qwen4ExpLayout layout;
  std::vector<Qwen4ExpLayerWeights> layers;
  // The last mix, which feeds the head in place of a final norm.
  Qwen4HyperWeights finalHyper;
  // Rows of pleHeadDimension values as stored; empty when the table streams.
  ops::EmbeddingWeights pleTable;
  uint32_t pleFormat = 0;
  Qwen4PleHash pleHash;
  std::optional<Qwen4LoopWeights> loop;
};

[[nodiscard]] Qwen4ExpWeights loadTargetWeights(metal::MetalBackend &backend, Qwen4ExpLayout layout,
                                                const QwenTargetFiles &files,
                                                const std::function<WeightFile()> &openLoop = {});
// Plans of the weight layers, whatever loop runs over them.
[[nodiscard]] GgufTargetPlan ggufTargetPlan(const Qwen4ExpLayout &layout);
[[nodiscard]] SafetensorsTargetPlan safetensorsTargetPlan(const Qwen4ExpLayout &layout);

[[nodiscard]] std::unique_ptr<QwenTarget> makeQwenTarget(const Qwen4ExpWeights &weights,
                                                         const QwenTargetGeometry &geometry,
                                                         metal::MetalBackend &backend,
                                                         const ops::ExecutionPlans &operators,
                                                         uint32_t prefillChunks);
// `tableRowBytes`: a streamed PLE table's row; zero when the table loads.
[[nodiscard]] QwenTargetScratchBytes qwenTargetScratchBytes(const Qwen4ExpLayout &layout,
                                                            const QwenTargetGeometry &geometry,
                                                            uint32_t prefillChunks, uint64_t tableRowBytes);
void includeFamilyProjections(QwenTargetGeometry &geometry, const Qwen4ExpWeights &weights);
// The rows of a streamed PLE table that a step stages and the read-ahead may have queued; none without a table.
[[nodiscard]] SparseRowStoreOptions streamedTableRows(const QwenTargetDimensions &layout);

} // namespace splash::model
