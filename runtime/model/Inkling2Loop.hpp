#pragma once

// Inkling-2-Mini: a target of 24 weight layers, all attending, of which layers 6 to 17 run three times a token; each
// of the 48 layer applications has its own KV and convolution state.

#include "LayerLoop.hpp"
#include "QwenHybridLayout.hpp"
#include "QwenTarget.hpp"
#include "QwenTargetFiles.hpp"
#include "metal/abi/ShortConvolution.h"
#include "ops/Linear.hpp"
#include "ops/MoE.hpp"
#include "ops/Normalization.hpp"
#include "ops/RelativeAttention.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string_view>
#include <variant>
#include <vector>

namespace splash::ops {
struct Fv51InklingWeights;
} // namespace splash::ops

namespace splash::model {

struct GgufTargetPlan;
struct SafetensorsTargetPlan;

// Where an application reads or writes its bf16 rows: buffers.hidden[index], plane `index` of the block stack, or
// plane `index` of the pass before's states (Inkling2LoopScratch).
enum class Inkling2LoopRowsKind : uint8_t { Hidden, Stack, Previous };
struct Inkling2LoopRows final {
  Inkling2LoopRowsKind kind = Inkling2LoopRowsKind::Hidden;
  uint32_t index = 0;
  bool operator==(const Inkling2LoopRows &) const = default;
};

// In the order of their state columns (convolutionColumn).
enum class Inkling2LoopConvolution : uint8_t { Key, Value, Mixer, Ffn };

// The order of a token's layer applications and the rows each reads, so that a command may stop between any two;
// slidingWeightLayers has a bit a weight layer.
struct Inkling2LoopSchedule final : LayerLoop {
  uint32_t blockResidualPeriod = 0;
  uint64_t slidingWeightLayers = 0;
  uint32_t hiddenSize = 0;
  uint32_t kvWidth = 0;
  uint32_t convolutionTaps = 0;

  // An application is a bit of kv::Layout::windowedLayers, hence at most 64.
  [[nodiscard]] constexpr bool valid() const noexcept {
    const uint32_t period = blockResidualPeriod;
    return period && weightLayers % period == 0 && passes && first % period == 0 && end % period == 0 && first < end &&
           end <= weightLayers && applications() <= 64 && convolutionTaps > 1 && hiddenSize && kvWidth;
  }
  // Whether it pushes its input rows onto the block stack; its mixer's output is then the residual alone.
  [[nodiscard]] constexpr bool boundary(uint32_t application) const noexcept {
    return weightLayer(application) % blockResidualPeriod == 0;
  }
  // Whether it attends every key rather than a window.
  [[nodiscard]] constexpr bool full(uint32_t application) const noexcept {
    return !(slidingWeightLayers >> weightLayer(application) & 1);
  }
  // A bit each (kv::Layout::windowedLayers).
  [[nodiscard]] constexpr uint64_t slidingApplications() const noexcept {
    uint64_t bits = 0;
    for (uint32_t application = 0; application < applications() && application < 64; ++application)
      if (!full(application)) bits |= uint64_t{1} << application;
    return bits;
  }
  // Whether messages of the pass before gate its inputs.
  [[nodiscard]] constexpr bool gated(uint32_t application) const noexcept {
    return isLoopLayer(weightLayer(application)) && pass(application) > 0;
  }
  // Whether a pass restarts at it, from the stack planes that nothing writes after the layer before the loop.
  [[nodiscard]] constexpr bool restarts(uint32_t application) const noexcept {
    return gated(application) && weightLayer(application) == first;
  }

  [[nodiscard]] constexpr uint32_t stackPlanes() const noexcept { return weightLayers / blockResidualPeriod; }
  // The block states its mixer's mix reads beside its input: those pushed before its weight layer.
  [[nodiscard]] constexpr uint32_t mixerStates(uint32_t application) const noexcept {
    const uint32_t period = blockResidualPeriod;
    return (weightLayer(application) + period - 1) / period;
  }
  // The block states its FFN's mix reads beside its residual, its own push included.
  [[nodiscard]] constexpr uint32_t ffnStates(uint32_t application) const noexcept {
    return weightLayer(application) / blockResidualPeriod + 1;
  }
  [[nodiscard]] constexpr uint32_t headStates() const noexcept { return stackPlanes(); }

  // The pass before's states that messages mix: its block states from firstPassPlane() on, then its output.
  [[nodiscard]] constexpr uint32_t previousPlanes() const noexcept { return loopLayers() / blockResidualPeriod; }
  [[nodiscard]] constexpr uint32_t firstPassPlane() const noexcept { return first / blockResidualPeriod + 1; }

  [[nodiscard]] constexpr Inkling2LoopRows input(uint32_t application) const noexcept {
    const uint32_t layer = weightLayer(application);
    if (layer % blockResidualPeriod == 0) return {Inkling2LoopRowsKind::Stack, layer / blockResidualPeriod};
    return {Inkling2LoopRowsKind::Hidden, application & 1};
  }
  // The next application's input, but for a pass's output before another pass and for the last application's.
  [[nodiscard]] constexpr Inkling2LoopRows output(uint32_t application) const noexcept {
    if (application + 1 == applications()) return {Inkling2LoopRowsKind::Hidden, (application + 1) & 1};
    const uint32_t layer = weightLayer(application);
    if (isLoopLayer(layer) && layer + 1 == end && pass(application) + 1 < passes)
      return {Inkling2LoopRowsKind::Previous, previousPlanes() - 1};
    return input(application + 1);
  }

  // A lane's bf16 [taps - 1][stateColumns()], oldest row first: each application's four convolutions side by side.
  [[nodiscard]] constexpr uint32_t applicationColumns() const noexcept { return 2 * kvWidth + 2 * hiddenSize; }
  [[nodiscard]] constexpr uint32_t stateColumns() const noexcept { return applications() * applicationColumns(); }
  [[nodiscard]] constexpr uint32_t stateRows() const noexcept { return convolutionTaps - 1; }
  [[nodiscard]] constexpr uint64_t stateBytes() const noexcept {
    return uint64_t{stateRows()} * stateColumns() * GdnStateLayout::bfloat16Bytes;
  }
  [[nodiscard]] constexpr uint32_t convolutionColumn(uint32_t application,
                                                     Inkling2LoopConvolution convolution) const noexcept {
    const uint32_t offsets[] = {0, kvWidth, 2 * kvWidth, 2 * kvWidth + hiddenSize};
    return application * applicationColumns() + offsets[static_cast<uint32_t>(convolution)];
  }
};

// `layers` counts the applications a step runs, all attending without RoPE; the loop's members count weight layers.
struct Inkling2LoopLayout final : QwenHybridLayout {
  static constexpr std::string_view modelType = "inkling2_loop_text";
  // As llama.cpp's converter writes it; Unsloth's own layout says inkling2.
  static constexpr std::string_view ggufArchitecture = "inkling2_loop";
  static constexpr ops::VisionTower visionTower = ops::VisionTower::Inkling;
  [[nodiscard]] constexpr ops::RelativeAttentionVariant fullAttention() const noexcept {
    return {.windowTokens = 0};
  }
  [[nodiscard]] constexpr ops::RelativeAttentionVariant slidingAttention() const noexcept {
    return {.windowTokens = kvLayout().windowTokens};
  }
  [[nodiscard]] constexpr std::array<ops::RelativeAttentionVariant, 2> relativeAttention() const noexcept {
    return {fullAttention(), slidingAttention()};
  }
  [[nodiscard]] constexpr bool messageGates() const noexcept { return loopPasses > 1; }

  uint32_t weightLayers = 24;
  uint32_t loopFirstLayer = 6;
  uint32_t loopEndLayer = 18;
  uint32_t loopPasses = 3;
  uint32_t loopGateRank = 64;
  uint32_t blockResidualPeriod = 6;
  // A bit each; the last layer of each block attends every key.
  uint64_t slidingWeightLayers = 0x7D'F7DF;
  // The relative bias: a score of relativeRank values per row and head, L2-clipped to relativeClip, against the bias
  // row of the distance to a key; zero from relativeExtent on.
  uint32_t relativeRank = 16;
  uint32_t relativeExtent = 1024;
  float relativeClip = 8.0F;
  // The L2 clip of the queries and keys per head: 16 sqrt(2).
  float queryClip = 22.627416997969522F;
  // Of the full layers: 1 + logScalingAlpha * ln(max((position + 1) / logScalingFloor, 1)).
  uint32_t logScalingFloor = 8192;
  float logScalingAlpha = 0.1F;
  uint32_t convolutionTaps = 4;

  // The model's own window.
  uint32_t modelContextTokens = 1'048'576;

  // Whether the values are those the attention's and convolutions' kernels compile in.
  [[nodiscard]] constexpr bool matchesKernels() const noexcept {
    return attentionQueryHeads == ops::RelativeAttention::kQueryHeads &&
           relativeRank == SPLASH_RELATIVE_ATTENTION_STATES && relativeExtent == SPLASH_RELATIVE_ATTENTION_EXTENT &&
           relativeClip == SPLASH_RELATIVE_ATTENTION_STATE_CLIP && queryClip == SPLASH_RELATIVE_ATTENTION_QK_CLIP &&
           static_cast<float>(logScalingFloor) == SPLASH_RELATIVE_ATTENTION_LOG_SCALE_FLOOR &&
           logScalingAlpha == SPLASH_RELATIVE_ATTENTION_LOG_SCALE_ALPHA && convolutionTaps == SHORT_CONVOLUTION_TAPS;
  }

  constexpr Inkling2LoopLayout()
      : QwenHybridLayout{{// What Splash serves, below the model's own window.
                          .nativeContextTokens = 1'010'000,
                          .layers = 48,
                          .hiddenSize = 2304,
                          // The head's and the token table's rows, of which the first vocabularyTokens are tokens.
                          .vocabularySize = 201'024,
                          // Queries | gate | relative scores | sinks, to whole 64-column tiles.
                          .packedFullWidth = 6592,
                          .attentionWidth = 3072,
                          .attentionQueryHeads = 24,
                          .attentionKvHeads = 8,
                          .attentionHeadDimension = 128,
                          .float32NormsOnly = true,
                          // Never read: there are no attention q and k norms.
                          .attentionNormMean = 1.0F,
                          .slidingWindow = 1024,
                          .fullAttentionPeriod = 1,
                          // The DFlash2 draft's, <|unused_200056|>; the vocabulary has none.
                          .maskToken = 200'056,
                          .stopTokens = {200'006},
                          .logitSoftcap = 30.0F,
                          .vocabularyTokens = 200'058,
                          // The residual before an application, not the mixes its norms read.
                          .draftReads = DraftReads::LayerInputs,
                          .draftEmbeddingNorm = true,
                          .ffnKind = QwenFfnKind::SparseMoe,
                          .experts = 128,
                          .expertsPerToken = 8,
                          .expertIntermediateSize = 1152,
                          .moeRouter = ops::MoeRouter::SigmoidNormalized,
                          .sharedExpertSlices = 0,
                          .sharedExpertGate = false,
                          .expertSelectionBias = true,
                          .expertRoutedScale = 8.0F,
                          .expertGateSoftcap = 4,
                          .expertUpSoftcap = 25,
                          // Int8 ones move its next tokens more than any other model's.
                          .activations = ops::Int8Activations::Off},
                         "Inkling-2-Mini"} {
    slidingLayers = schedule().slidingApplications();
    unrotatedLayers = (uint64_t{1} << layers) - 1;
    loraAdapters = false;
  }

  [[nodiscard]] constexpr Inkling2LoopSchedule schedule() const noexcept {
    return {{weightLayers, loopFirstLayer, loopEndLayer, loopPasses}, blockResidualPeriod, slidingWeightLayers,
            hiddenSize, kvWidth(), convolutionTaps};
  }

  [[nodiscard]] constexpr bool slides(uint32_t layer) const noexcept { return slidingWeightLayers >> layer & 1; }
  // The block mix queries before its mixer: none before layer 0, whose input is the residual itself, and one per q, k
  // and v input of a full layer; a sliding layer's inputs are one row.
  [[nodiscard]] constexpr uint32_t mixerQueries(uint32_t layer) const noexcept {
    return layer == 0 ? 0 : slides(layer) ? 1 : 3;
  }

  [[nodiscard]] constexpr uint32_t relativeWidth() const noexcept { return attentionQueryHeads * relativeRank; }
  [[nodiscard]] constexpr uint32_t querySegmentsWidth() const noexcept {
    return 2 * attentionWidth + relativeWidth() + attentionQueryHeads;
  }
  [[nodiscard]] constexpr uint32_t queryProjectionWidth() const noexcept {
    return (querySegmentsWidth() + QUANT_TILE_ROWS - 1) / QUANT_TILE_ROWS * QUANT_TILE_ROWS;
  }
  [[nodiscard]] constexpr uint32_t kvWidth() const noexcept { return attentionKvHeads * attentionHeadDimension; }
  [[nodiscard]] constexpr uint32_t convolutionTapsWidth() const noexcept {
    return attentionKvHeads * convolutionTaps;
  }
  [[nodiscard]] constexpr GdnStateLayout gdnStateLayout() const noexcept {
    GdnStateLayout layout = QwenHybridLayout::gdnStateLayout();
    layout.auxiliaryBytes = schedule().stateBytes();
    return layout;
  }
  bool operator==(const Inkling2LoopLayout &) const = default;
};

// Checked against the source's forward (modeling_inkling2_loop.py, Inkling2LoopTextModel.forward).
static_assert([] {
  constexpr Inkling2LoopLayout layout;
  constexpr Inkling2LoopSchedule s = layout.schedule();
  using K = Inkling2LoopRowsKind;
  const kv::Layout kv = layout.kvLayout();
  return layout.matchesKernels() && s.valid() && s.applications() == 48 && layout.layers == s.applications() &&
         layout.attentionLayerCount() == layout.layers && layout.gdnLayerCount() == 0 &&
         layout.attentionWidth == layout.attentionQueryHeads * layout.attentionHeadDimension &&
         layout.packedFullWidth == layout.queryProjectionWidth() && layout.querySegmentsWidth() == 6552 &&
         layout.vocabularyTokens <= layout.vocabularySize && s.weightLayer(17) == 17 && s.weightLayer(18) == 6 &&
         s.weightLayer(41) == 17 && s.weightLayer(42) == 18 && s.weightLayer(47) == 23 && s.pass(30) == 2 &&
         s.pass(42) == 0 && s.restarts(18) && s.restarts(30) && !s.restarts(6) && s.gated(29) && !s.gated(17) &&
         !s.gated(42) && s.full(5) && s.full(29) && !s.full(28) && s.boundary(24) && !s.boundary(25) &&
         s.input(0) == Inkling2LoopRows{K::Stack, 0} && s.output(5) == Inkling2LoopRows{K::Stack, 1} &&
         s.input(18) == Inkling2LoopRows{K::Stack, 1} && s.output(17) == Inkling2LoopRows{K::Previous, 1} &&
         s.output(29) == Inkling2LoopRows{K::Previous, 1} && s.output(41) == Inkling2LoopRows{K::Stack, 3} &&
         s.output(23) == Inkling2LoopRows{K::Stack, 2} && s.output(47) == Inkling2LoopRows{K::Hidden, 0} &&
         s.mixerStates(0) == 0 && s.mixerStates(6) == 1 && s.ffnStates(6) == 2 && s.mixerStates(47) == 4 &&
         s.previousPlanes() == 2 && s.firstPassPlane() == 2 && s.stateColumns() == 48 * 6656 &&
         s.stateBytes() == 1'916'928 && s.slidingApplications() == 0x7DF7DF7DF7DFull &&
         kv.attentionLayers == 48 && kv.windowedLayers == 0x7DF7DF7DF7DFull && kv.windowTokens == 1023 &&
         layout.gdnStateLayout().auxiliaryBytes == 1'916'928;
}(), "Inkling-2-Mini's schedule follows its source's forward");

// The gate of one input: down [loopGateRank, 2 hiddenSize] of the unweighted norms of the input and of its message
// side by side, then forget and gain [hiddenSize, loopGateRank]; F32 or BF16 rows.
struct Inkling2LoopGateWeights final {
  ops::Projection down;
  ops::Projection forget;
  ops::Projection gain;
};

// queries is F32 [4][hiddenSize]; queries and gates are of the q, k, v and FFN inputs, in that order.
struct Inkling2LoopMessageWeights final {
  metal::MetalBuffer queries;
  std::array<Inkling2LoopGateWeights, 4> gates;
};

// Gates [first, end) of a loop layer, run in one call, whose weights the kernels take in one format.
struct Inkling2LoopGateCall final {
  uint32_t first = 0;
  uint32_t end = 0;
};
// The mixer's call, of the q, k and v gates, then the FFN's.
inline constexpr std::array<Inkling2LoopGateCall, 2> kInkling2LoopGateCalls{{{0, 3}, {3, 4}}};
static_assert(kInkling2LoopGateCalls[0].first == 0 && kInkling2LoopGateCalls[0].end == kInkling2LoopGateCalls[1].first &&
                  kInkling2LoopGateCalls[1].end == std::tuple_size_v<decltype(Inkling2LoopMessageWeights::gates)>,
              "a loop layer's calls take its gates in order, each once");
[[nodiscard]] constexpr Inkling2LoopGateCall inkling2LoopGateCall(size_t gate) noexcept {
  return kInkling2LoopGateCalls[gate < kInkling2LoopGateCalls[0].end ? 0 : 1];
}

// The q, k and v inputs share one norm.
struct Inkling2LoopSlidingInputs final {
  ops::NormWeights norm;
};
// keyTaps and valueTaps [convolutionTapsWidth, hiddenSize] add to the key and value convolutions' taps; they write a
// whole tile of 64 bf16 columns, those past convolutionTapsWidth padding.
struct Inkling2LoopFullInputs final {
  ops::NormWeights queryNorm;
  ops::NormWeights keyNorm;
  ops::NormWeights valueNorm;
  ops::Projection keyTaps;
  ops::Projection valueTaps;
};

// inputProjection packs queries | gate | relative scores, quantized, then a sink logit per query head, a float segment
// run apart; its columns past querySegmentsWidth() are padding. The learned scales apply before the L2 clips.
struct Inkling2LoopAttentionWeights final {
  ops::Projection inputProjection;
  ops::Projection key;
  ops::Projection value;
  // F32: [heads][headDimension], [heads][relativeRank], [relativeExtent][relativeRank]; the taps [channels][taps].
  metal::MetalBuffer queryScale;
  metal::MetalBuffer relativeScale;
  metal::MetalBuffer relativeBias;
  metal::MetalBuffer keyConvolution;
  metal::MetalBuffer valueConvolution;
  ops::Projection outputProjection;
  metal::MetalBuffer outputConvolution;
};

// mixerQueries is F32 [mixerQueries(layer)][hiddenSize], ffnQuery F32 [hiddenSize], ffnConvolution F32
// [hiddenSize][taps]; only loop layers have messages.
struct Inkling2LoopLayerWeights final {
  metal::MetalBuffer mixerQueries;
  std::variant<Inkling2LoopSlidingInputs, Inkling2LoopFullInputs> inputs;
  Inkling2LoopAttentionWeights mixer;
  metal::MetalBuffer ffnQuery;
  ops::NormWeights ffnNorm;
  ops::BlockMoeWeights ffn;
  metal::MetalBuffer ffnConvolution;
  std::optional<Inkling2LoopMessageWeights> messages;
};

// outputQuery is the head's F32 block mix query; logitsProjection's rows past vocabularyTokens are padding.
struct Inkling2LoopWeights final : QwenTargetWeightsBase {
  Inkling2LoopLayout layout;
  std::vector<Inkling2LoopLayerWeights> layers;
  ops::NormWeights embeddingNorm;
  metal::MetalBuffer outputQuery;
  ops::NormWeights finalNorm;
  std::shared_ptr<ops::Fv51InklingWeights> fv51;
};

// Throws unless the layout's values agree with each other, the shared dimensions and the kernels' constants.
void requireQwenLayout(const Inkling2LoopLayout &layout);

// From the images of a GGUF or a checkpoint: one per weight layer, then the head's and the embedding's.
[[nodiscard]] Inkling2LoopWeights loadTargetWeights(metal::MetalBackend &backend, Inkling2LoopLayout layout,
                                                    const QwenTargetFiles &files);

[[nodiscard]] GgufTargetPlan ggufTargetPlan(const Inkling2LoopLayout &layout);
// Lays out the same images as the GGUF's plan.
[[nodiscard]] SafetensorsTargetPlan safetensorsTargetPlan(const Inkling2LoopLayout &layout);

// The projections dispatched beyond the mixers' fused queries and outputs (includeMixer).
void includeFamilyProjections(QwenTargetGeometry &geometry, const Inkling2LoopWeights &weights);

// A sliding layer's keys then values in one projection; none for a full layer or tensors of two formats.
[[nodiscard]] std::optional<ops::Projection> keyValueProjection(const Inkling2LoopLayerWeights &layer);

[[nodiscard]] std::unique_ptr<QwenTarget> makeQwenTarget(const Inkling2LoopWeights &weights,
                                                         const QwenTargetGeometry &geometry,
                                                         metal::MetalBackend &backend,
                                                         const ops::ExecutionPlans &operators,
                                                         uint32_t prefillChunks);
[[nodiscard]] QwenTargetScratchBytes qwenTargetScratchBytes(const Inkling2LoopLayout &layout,
                                                            const QwenTargetGeometry &geometry,
                                                            uint32_t prefillChunks, uint64_t tableRowBytes);
// Of its relative attention, not the shared one.
[[nodiscard]] ops::AttentionWorkspace qwenTargetAttentionWorkspace(const Inkling2LoopLayout &layout,
                                                                   const ops::ExecutionPlans &operators,
                                                                   const QwenTargetGeometry &geometry,
                                                                   ops::StepKind step);

} // namespace splash::model
