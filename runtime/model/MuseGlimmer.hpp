#pragma once

// Muse Glimmer 1.5: layout, weights and target factory. Every layer attends, three of four over a sliding window with
// RoPE, the fourth over every key without it; each sublayer's output passes a post norm before the residual.

#include "GgufTarget.hpp"
#include "QwenHybridLayout.hpp"
#include "QwenTarget.hpp"
#include "QwenTargetFiles.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "ops/Linear.hpp"
#include "ops/Normalization.hpp"

#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

namespace splash::model {

struct SafetensorsTargetPlan;

inline constexpr uint32_t kMuseGlimmerLayers = 52;
// A bit per layer: all but every fourth (3, 7, ..., 51).
inline constexpr uint64_t kMuseGlimmerSlidingLayers = [] {
  uint64_t layers = 0;
  for (uint32_t layer = 0; layer < kMuseGlimmerLayers; ++layer)
    if (layer % 4 != 3) layers |= uint64_t{1} << layer;
  return layers;
}();

struct MuseGlimmerLayout final : QwenHybridLayout {
  static constexpr std::string_view modelType = "muse_glimmer_text";
  static constexpr std::string_view ggufArchitecture = "muse-glimmer";
  static constexpr ops::VisionTower visionTower = ops::VisionTower::MuseGlimmer;
  // Its RoPE has no axes of an image's grid.
  static constexpr bool sequentialImagePositions = true;
  // qk_scale_factor: its GGUFs hold it as every weight of the q norm, beside a k norm of 1s.
  static constexpr float queryScale = 3.87F;

  // A kernel compile-time constant (a config's post_norm_eps), never read from the file.
  double postNormEpsilon = SPLASH_RMS_EPSILON_E8;
  // The factor m of c tanh(m l / c) before the softcap; the head's image holds the final norm's weights times it.
  double logitMultiplier = 0.19611613513818404;

  // attentionNormMean is the mean of queryScale and 1, the weights its GGUFs' q and k norms hold.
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
                          // Its publisher trained it with int8 inputs of its projections and unrounded queries.
                          .int8EveryStep = true,
                          .kvFormats = kv::kElementFormats | kv::formatBit(kv::Format::Q4)},
                         "Muse-Glimmer-1.5-30B"} {}
  bool operator==(const MuseGlimmerLayout &) const = default;
};

struct MuseGlimmerLayerWeights final {
  ops::NormWeights inputNorm;
  QwenAttentionWeights mixer;
  ops::NormWeights attentionPostNorm;
  ops::NormWeights ffnNorm;
  QwenDenseFfnWeights ffn;
  ops::NormWeights ffnPostNorm;
};

// tokenNorm's weights are 1; finalNorm's hold the logits' multiplier.
struct MuseGlimmerWeights final : QwenTargetWeightsBase {
  MuseGlimmerLayout layout;
  std::vector<MuseGlimmerLayerWeights> layers;
  ops::NormWeights tokenNorm;
  ops::NormWeights finalNorm;
};

[[nodiscard]] MuseGlimmerWeights loadTargetWeights(metal::MetalBackend &backend, MuseGlimmerLayout layout,
                                                   const QwenTargetFiles &files);

[[nodiscard]] GgufTargetPlan ggufTargetPlan(const MuseGlimmerLayout &layout);
[[nodiscard]] SafetensorsTargetPlan safetensorsTargetPlan(const MuseGlimmerLayout &layout);

[[nodiscard]] std::unique_ptr<QwenTarget> makeQwenTarget(const MuseGlimmerWeights &weights,
                                                         const QwenTargetGeometry &geometry,
                                                         metal::MetalBackend &backend,
                                                         const ops::ExecutionPlans &operators,
                                                         uint32_t prefillChunks);

} // namespace splash::model
