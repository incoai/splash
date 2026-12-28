#pragma once

#include "metal/abi/ExecutionGeometry.h"
#include "model/RopeScaling.hpp"
#include "model/StateLayout.hpp"
#include "ops/DeltaProduct.hpp"
#include "ops/DraftSelector.hpp"
#include "ops/LogitFinish.hpp"
#include "ops/MoE.hpp"
#include "ops/PagedKv.hpp"
#include "ops/RelativeAttention.hpp"
#include "ops/StopTokens.hpp"
#include "ops/Vision.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <optional>
#include <string_view>

namespace splash::model {

enum class QwenFfnKind : uint8_t { Dense, SparseMoe };

// What a draft reads at a target layer id: the rows a layer puts out or takes in, the normed input of its mixer, or the
// mix of its streams that the next layer's mixer reads.
enum class DraftReads : uint8_t { LayerOutputs, LayerInputs, MixerInputs, NextMix };

// The set bits of a layer mask before bit `end`.
[[nodiscard]] constexpr uint32_t bitsBelow(uint64_t mask, uint32_t end) noexcept {
  return static_cast<uint32_t>(std::popcount(end < 64 ? mask & ((uint64_t{1} << end) - 1) : mask));
}

// The first 148,288 tokens (English, code, Chinese) and the last 320 (chat, tools, thinking).
inline constexpr ops::DraftVocabulary kQwenDraftVocabulary{148'288, 248'000};
// Without the CJK-only tokens, 95,724 to 148,274.
inline constexpr ops::DraftVocabulary kQwenNarrowDraftVocabulary{95'744, 248'000};

// Hy4's absorbed MLA, latent experts, hyper-connections and Engram.
struct Hy4Dimensions final {
  uint32_t queryRank = 0;
  uint32_t kvRank = 0;
  uint32_t qkHeadDimension = 0;
  uint32_t valueHeadDimension = 0;
  uint32_t nextnLayers = 0;
  bool mtpEnabled = false;
  // The MTP block is another GGUF's (Hy4MtpSource).
  bool mtpExternal = false;
  bool dflyEnabled = false;
  uint32_t hcStreams = 0;
  float hcEpsilon = 0.0F;
  float hcMagnitude = 0.0F;
  float normEpsilon = 0.0F;
  float slidingRopeTheta = 0.0F;
  float swigluLimit = 0.0F;
  uint32_t indexerHeads = 0;
  uint32_t indexerHeadDimension = 0;
  uint32_t indexerTopK = 0;
  uint32_t indexerPool = 0;
  uint64_t indexerLayers = 0;
  uint64_t engramLayers = 0;
  uint32_t engramNgram = 0;
  uint32_t engramHeads = 0;
  uint32_t engramHeadDimension = 0;
  uint32_t engramPadToken = 0;
  std::array<uint32_t, 64> attentionHeads{};

  [[nodiscard]] constexpr bool present() const noexcept { return queryRank != 0; }
  [[nodiscard]] constexpr uint32_t engramColumns() const noexcept { return (engramNgram - 1) * engramHeads; }
  bool operator==(const Hy4Dimensions &) const = default;
};

// The dimensions and tokens of a hybrid target: every fullAttentionPeriod-th layer or those of attentionLayerMask
// attend, the others are recurrent.
struct QwenTargetDimensions {
  // yarnContextTokens is zero for a family YaRN does not serve.
  uint32_t nativeContextTokens = 0;
  uint32_t yarnContextTokens = 0;
  uint32_t layers = 0;
  uint32_t hiddenSize = 0;
  uint32_t vocabularySize = 0;
  uint32_t packedGdnWidth = 0;
  uint32_t packedFullWidth = 0;
  uint32_t convolutionDimension = 0;
  uint32_t gdnKeyHeads = 0;
  uint32_t gdnValueHeads = 0;
  uint32_t gdnHeadDimension = 0;
  // sigmoid(z) rather than silu(z).
  bool gdnSigmoidGate = false;
  // Without heads the recurrent layers are GDN.
  ops::DeltaProductShape deltaProduct{};
  uint32_t attentionWidth = 0;
  uint32_t attentionQueryHeads = 0;
  uint32_t attentionKvHeads = 0;
  uint32_t attentionHeadDimension = 0;
  // Whether the q projection also holds an output gate per query head, taken through a sigmoid.
  bool attentionGate = true;
  // [q | gate] over all heads rather than [q_h | gate_h] for each.
  bool attentionGatesAfterQueries = false;
  bool attentionSinks = false;
  // The norm kernels take F32 weights only, so images widen bf16 norms.
  bool float32NormsOnly = false;
  // The mean multiplier of the q and k norms, by which safetensors::normStorage tells how a
  // checkpoint stores its norms.
  float attentionNormMean = 0.0F;
  uint32_t rotaryPairs = 0;
  float rotaryTheta = 0.0F;
  // Masks with bit a for the a-th attention layer: sliding layers read the slidingWindow keys that
  // end at their row, its own included; unrotated ones take no RoPE.
  uint32_t slidingWindow = 0;
  uint64_t slidingLayers = 0;
  uint64_t unrotatedLayers = 0;
  uint32_t fullAttentionPeriod = 0;
  // For up to 64 layers of no period: a bit each, here and in mixtureLayerMask.
  uint64_t attentionLayerMask = 0;
  // x * rsqrt(mean(x^2) + epsilon) * w, compiled into the norm kernels.
  double rmsEpsilon = SPLASH_RMS_EPSILON;
  // The token of a draft's mask rows. A family without one gives a range its drafts choose from,
  // and maskToken is then the draft's.
  uint32_t maskToken = 0;
  uint32_t firstDraftMaskToken = 0;
  uint32_t lastDraftMaskToken = 0;
  ops::StopTokens stopTokens{};
  // The tokens drafts propose from while a lane's text stays in them; empty for the whole
  // vocabulary.
  ops::DraftVocabulary draftVocabulary{};
  // A narrower subset, tried first; empty for none.
  ops::DraftVocabulary narrowDraftVocabulary{};
  // c tanh(l / c), zero for none. Head rows past vocabularyTokens (zero for all) are padding
  // nothing selects.
  float logitSoftcap = 0.0F;
  uint32_t vocabularyTokens = 0;
  bool draftSoftcap = true;
  DraftReads draftReads = DraftReads::LayerOutputs;
  bool draftEmbeddingNorm = false;
  QwenFfnKind ffnKind = QwenFfnKind::Dense;
  // Without a post norm. False holds the residual stream in fp32 (residualElement).
  bool ffnEndsOnResidual = true;
  uint32_t intermediateSize = 0;
  // The shared expert is sharedExpertSlices routed experts wide, zero for none. expertSelectionBias
  // ranks by score plus bias. Softcaps are c tanh(x / c), zero for none.
  uint32_t experts = 0;
  uint32_t expertsPerToken = 0;
  uint32_t expertIntermediateSize = 0;
  // Zero for hiddenSize, which the router reads in any case.
  uint32_t expertInputSize = 0;
  ops::ExpertActivation expertActivation = ops::ExpertActivation::SwiGlu;
  ops::MoeRouter moeRouter = ops::MoeRouter::Softmax;
  uint32_t sharedExpertSlices = 1;
  bool sharedExpertGate = true;
  bool expertSelectionBias = false;
  float expertRoutedScale = 1.0F;
  uint32_t expertGateSoftcap = 0;
  uint32_t expertUpSoftcap = 0;
  uint32_t leadingDenseLayers = 0;
  uint64_t mixtureLayerMask = 0;
  // Streams of a residual that constants of each layer mix; zero for one stream or hyper-connections.
  uint32_t residualStreams = 0;
  // The Qwen4 architecture's hyper-connections, QSA indexer and PLE n-gram embedding; zero for
  // none.
  uint32_t hyperConnections = 0;
  uint32_t hyperRank = 0;
  uint32_t indexerHeads = 0;
  uint32_t indexerHeadDimension = 0;
  uint32_t indexerTopBlocks = 0;
  uint32_t indexerBlockTokens = 0;
  uint32_t pleLayer = 0;
  uint32_t pleNgram = 0;
  uint32_t pleHeadsPerNgram = 0;
  uint32_t pleHeadDimension = 0;
  uint32_t pleConvolutionTaps = 0;
  // Where a start gives no --activations, and whether `auto` stands for the recipe of Int8Activations::EveryStep.
  ops::Int8Activations activations = ops::Int8Activations::On;
  bool int8EveryStep = false;
  Hy4Dimensions hy4{};

  [[nodiscard]] constexpr bool latentFamily() const noexcept { return hy4.present(); }
  kv::Formats kvFormats = kv::kElementFormats | kv::kRotatedFormats;
  // The token table may stay in its file, each step's rows staged.
  bool streamsTokenTable = false;
  // LoRA modules are the Qwen layers' projections; a family of other layers takes no adapter.
  bool loraAdapters = true;

  [[nodiscard]] constexpr bool
  isFullAttentionLayer(uint32_t layer) const noexcept {
    if (attentionLayerMask) return attentionLayerMask >> layer & 1;
    return fullAttentionPeriod && (layer + 1) % fullAttentionPeriod == 0;
  }
  [[nodiscard]] constexpr uint32_t attentionLayersBefore(uint32_t layer) const noexcept {
    if (attentionLayerMask) return bitsBelow(attentionLayerMask, layer);
    return fullAttentionPeriod ? layer / fullAttentionPeriod : 0;
  }
  [[nodiscard]] constexpr uint32_t attentionLayerCount() const noexcept { return attentionLayersBefore(layers); }
  [[nodiscard]] constexpr uint32_t gdnLayerCount() const noexcept { return layers - attentionLayerCount(); }
  [[nodiscard]] constexpr bool draftChoosesMaskToken() const noexcept { return lastDraftMaskToken != 0; }
  [[nodiscard]] constexpr uint32_t tokens() const noexcept {
    return vocabularyTokens ? vocabularyTokens : vocabularySize;
  }
  [[nodiscard]] constexpr ops::LogitFinishValues logitFinish() const noexcept { return {logitSoftcap, tokens()}; }
  [[nodiscard]] constexpr bool finishesLogits() const noexcept {
    return logitSoftcap != 0.0F || tokens() != vocabularySize;
  }
  [[nodiscard]] constexpr ops::LogitFinishValues draftLogitFinish() const noexcept {
    return {draftSoftcap ? logitSoftcap : 0.0F, tokens()};
  }
  // Where drafts read a layer's or its mixer's input, the id past the last layer is the final readout. No mix follows
  // the last layer.
  [[nodiscard]] constexpr uint32_t draftReadableLayers() const noexcept {
    const bool readout = draftReads == DraftReads::LayerInputs || draftReads == DraftReads::MixerInputs;
    return layers + (readout ? 1u : 0u) - (draftReads == DraftReads::NextMix ? 1u : 0u);
  }
  [[nodiscard]] constexpr bool isMoeLayer(uint32_t layer) const noexcept {
    if (mixtureLayerMask) return mixtureLayerMask >> layer & 1;
    return ffnKind == QwenFfnKind::SparseMoe && layer >= leadingDenseLayers;
  }
  [[nodiscard]] constexpr uint32_t moeBlock(uint32_t layer) const noexcept {
    return mixtureLayerMask ? bitsBelow(mixtureLayerMask, layer) : layer - leadingDenseLayers;
  }
  // Without the formats of the expert weights.
  [[nodiscard]] constexpr ops::MoeShape moeBlockShape() const noexcept {
    return {.hiddenSize = expertInputSize ? expertInputSize : hiddenSize,
            .experts = experts,
            .expertsPerToken = expertsPerToken,
            .expertIntermediateSize = expertIntermediateSize,
            .router = moeRouter,
            .sharedSlices = sharedExpertSlices,
            .sharedGate = sharedExpertGate,
            .selectionBias = expertSelectionBias,
            .routedScale = expertRoutedScale,
            .gateSoftcap = expertGateSoftcap,
            .upSoftcap = expertUpSoftcap,
            .swigluLimit = static_cast<uint32_t>(hy4.swigluLimit),
            .flooredRouting = hy4.present(),
            .routerInputSize = expertInputSize ? hiddenSize : 0,
            .activation = expertActivation};
  }
  // Rounded, so that a factor taken as a context over the native window serves that context.
  [[nodiscard]] uint32_t servedContextTokens(const RopeScaling &scaling) const noexcept {
    if (!scaling.yarn())
      return nativeContextTokens;
    return static_cast<uint32_t>(std::lround(nativeContextTokens * scaling.factor));
  }
  [[nodiscard]] constexpr uint32_t maximumContextTokens() const noexcept {
    return nativeContextTokens > yarnContextTokens ? nativeContextTokens : yarnContextTokens;
  }
  // fp32 where sublayers end in a post norm, whose sum rounds nowhere else.
  [[nodiscard]] constexpr ops::FloatOutput residualElement() const noexcept {
    return ffnEndsOnResidual ? ops::FloatOutput::BFloat16 : ops::FloatOutput::Float32;
  }
  [[nodiscard]] constexpr bool hyperConnected() const noexcept { return hyperConnections != 0; }
  [[nodiscard]] constexpr bool hasIndexer() const noexcept { return indexerHeads != 0; }
  [[nodiscard]] constexpr uint32_t streamWidth() const noexcept { return hyperConnections * hiddenSize; }
  [[nodiscard]] constexpr uint32_t pleHeads() const noexcept {
    return pleNgram ? (pleNgram - 1) * pleHeadsPerNgram : 0;
  }
  [[nodiscard]] constexpr uint32_t pleWidth() const noexcept { return pleHeads() * pleHeadDimension; }
  // In rows; the dilation is the n-gram size.
  [[nodiscard]] constexpr uint32_t pleHistory() const noexcept {
    return pleConvolutionTaps ? (pleConvolutionTaps - 1) * pleNgram : 0;
  }
  // bf16 rows of the streams.
  [[nodiscard]] constexpr uint64_t pleHistoryBytes() const noexcept {
    return uint64_t{pleHistory()} * streamWidth() * GdnStateLayout::bfloat16Bytes;
  }
  [[nodiscard]] constexpr uint32_t indexerTokens() const noexcept { return indexerTopBlocks * indexerBlockTokens; }
  // Per attention layer, the raw bf16 keys of the block a sequence has not completed, all but its
  // last token's.
  [[nodiscard]] constexpr uint64_t indexerPendingBytes() const noexcept {
    return indexerBlockTokens ? uint64_t{attentionLayerCount()} * (indexerBlockTokens - 1) * indexerHeadDimension *
                                    GdnStateLayout::bfloat16Bytes
                              : 0;
  }
  [[nodiscard]] constexpr uint32_t hy4SparseLayers() const noexcept {
    return static_cast<uint32_t>(std::popcount(hy4.indexerLayers));
  }
  [[nodiscard]] constexpr uint32_t hy4KvLayers() const noexcept { return hy4SparseLayers() + hy4.mtpEnabled; }
  [[nodiscard]] constexpr uint64_t hy4PendingLayerBytes() const noexcept {
    return uint64_t{hy4.indexerPool - 1} * 2 * hy4.indexerHeadDimension * sizeof(uint16_t);
  }
  [[nodiscard]] constexpr uint32_t hy4SparseLayer(uint32_t layer) const noexcept {
    return bitsBelow(hy4.indexerLayers, layer);
  }
  [[nodiscard]] constexpr uint64_t hy4WindowLayerBytes() const noexcept {
    return uint64_t{slidingWindow} * attentionHeadDimension * GdnStateLayout::bfloat16Bytes;
  }
  [[nodiscard]] constexpr uint64_t hy4WindowBytes() const noexcept {
    return std::popcount(slidingLayers) * hy4WindowLayerBytes();
  }
  bool operator==(const QwenTargetDimensions &) const = default;
};

// An architecture's layout type; each family is a value of it (model::kFamilies). A config.json of one of
// flatModelTypes holds the text model's keys at its top level.
struct QwenHybridLayout : QwenTargetDimensions {
  static constexpr std::array<std::string_view, 0> flatModelTypes{};
  static constexpr std::array<std::string_view, 0> otherModelTypes{};
  static constexpr ops::VisionTower visionTower = ops::VisionTower::Qwen;
  // Whether image rows take their tokens' positions rather than M-RoPE's (t, h, w).
  static constexpr bool sequentialImagePositions = false;

  // As install/families.py names it.
  std::string_view family;

  [[nodiscard]] constexpr std::array<ops::RelativeAttentionVariant, 0> relativeAttention() const noexcept {
    return {};
  }
  [[nodiscard]] constexpr bool messageGates() const noexcept { return false; }
  // The layers a draft's config counts, and the layer one of its ids names; hidden by a family that numbers otherwise.
  [[nodiscard]] constexpr uint32_t draftLayers() const noexcept { return layers; }
  [[nodiscard]] constexpr std::optional<uint32_t> draftLayer(uint32_t id) const noexcept { return id; }

  // A sliding layer reads slidingWindow - 1 keys before its row's.
  [[nodiscard]] constexpr kv::Layout kvLayout() const noexcept {
    if (hy4.present())
      return {.attentionLayers = hy4KvLayers(),
              .kvHeads = 1,
              .headDimension = attentionHeadDimension,
              .format = kv::Format::BFloat16,
              .indexDimension = hy4.indexerHeadDimension,
              .sharedKeyValue = true};
    const kv::Reads reads = !hasIndexer()             ? kv::Reads::EveryPage
                            : indexerBlockTokens == 1 ? kv::Reads::SelectedTokens
                                                      : kv::Reads::SelectedBlocks;
    return {.attentionLayers = attentionLayerCount(),
            .kvHeads = attentionKvHeads,
            .headDimension = attentionHeadDimension,
            .indexDimension = indexerHeadDimension,
            .valuesTokenMajor = kv::valuesTokenMajorFor(reads),
            .windowTokens = slidingWindow ? slidingWindow - 1 : 0,
            .windowedLayers = slidingLayers,
            .reads = reads,
            .indexTokens = hasIndexer() ? indexerBlockTokens : kv::Layout{}.indexTokens};
  }
  // The auxiliary bytes hold the PLE history, then the indexer's pending keys; Hy4's its windows, its pending indexer
  // keys and its drafts' hidden row.
  [[nodiscard]] constexpr GdnStateLayout gdnStateLayout() const noexcept {
    if (hy4.present())
      return {.auxiliaryBytes = hy4WindowBytes() + hy4KvLayers() * hy4PendingLayerBytes() +
                                (hy4.mtpEnabled || hy4.dflyEnabled ? hiddenSize * sizeof(uint16_t) : 0)};
    return {.layers = gdnLayerCount(),
            .convolutionHistory = gdnLayerCount() ? kGdnConvolutionTaps - 1 : 0,
            .convolutionChannels = convolutionDimension,
            .recurrentGroups = gdnValueHeads,
            .recurrentRows = gdnHeadDimension,
            .recurrentColumns = gdnHeadDimension,
            .auxiliaryBytes = pleHistoryBytes() + indexerPendingBytes(),
            .tapeLayerBytes = gdn_tape_layer_bytes(
                convolutionDimension, (gdnKeyHeads + gdnValueHeads) * gdnHeadDimension, gdnValueHeads)};
  }
  // Where --kv-format names none. Hy4's INT8 latent rows match BF16's on 8K texts and raise a long text's NLL by 0.055
  // to 0.068 a token.
  [[nodiscard]] constexpr kv::Format defaultKvFormat() const noexcept {
    return latentFamily() ? kv::Format::BFloat16 : kv::Format::Int8;
  }
  bool operator==(const QwenHybridLayout &) const = default;
};

} // namespace splash::model
