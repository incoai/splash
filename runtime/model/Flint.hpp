#pragma once

// Flint (RecursiveSI/flint): a Qwen hybrid layout without GDN layers.

#include "QwenHybridLayout.hpp"
#include "QwenTarget.hpp"
#include "QwenTargetFiles.hpp"
#include "ops/Linear.hpp"
#include "ops/MoE.hpp"
#include "ops/Normalization.hpp"

#include <cstdint>
#include <string_view>
#include <variant>

namespace splash::model {

// Bit i: layer i slides. The others attend every key, without RoPE.
inline constexpr uint64_t kFlintSlidingLayers = [] {
  uint64_t layers = 0;
  for (uint32_t layer = 2; layer < 48; ++layer)
    if (layer % 4 != 1) layers |= uint64_t{1} << layer;
  return layers;
}();

struct FlintLayout final : QwenHybridLayout {
  // Its config.json holds the model's keys at its top level.
  static constexpr std::string_view modelType = "flint";
  static constexpr bool flatConfig = true;
  static constexpr std::string_view ggufArchitecture = "flint";

  constexpr FlintLayout()
      : QwenHybridLayout{{.nativeContextTokens = 262'144,
                          .layers = 49,
                          .hiddenSize = 2048,
                          .vocabularySize = 150144,
                          .packedFullWidth = 5120,
                          .attentionWidth = 4096,
                          .attentionQueryHeads = 32,
                          .attentionKvHeads = 4,
                          .attentionHeadDimension = 128,
                          .attentionGate = false,
                          .attentionSinks = true,
                          .float32NormsOnly = true,
                          .attentionNormMean = 1.707F,
                          .rotaryPairs = 64,
                          .rotaryTheta = 10'000.0F,
                          .slidingWindow = 513,
                          .slidingLayers = kFlintSlidingLayers,
                          .unrotatedLayers = ~kFlintSlidingLayers & ((uint64_t{1} << 49) - 1),
                          .fullAttentionPeriod = 1,
                          .firstDraftMaskToken = 150019,
                          .lastDraftMaskToken = 150143,
                          .stopTokens = {150001, 150003, 150005, 150018},
                          .ffnKind = QwenFfnKind::SparseMoe,
                          .intermediateSize = 6144,
                          .experts = 256,
                          .expertsPerToken = 6,
                          .expertIntermediateSize = 512,
                          .moeRouter = ops::MoeRouter::SigmoidNormalized,
                          .sharedExpertSlices = 2,
                          .sharedExpertGate = false,
                          .leadingDenseLayers = 2},
                         "Flint"} {}
  bool operator==(const FlintLayout &) const = default;
};

struct FlintLayerWeights final {
  ops::NormWeights inputNorm;
  QwenMixerWeights mixer;
  ops::NormWeights postAttentionNorm;
  // Dense in a leading layer.
  std::variant<QwenDenseFfnWeights, ops::BlockMoeWeights> ffn;
};

using FlintWeights = QwenTargetWeights<FlintLayout, FlintLayerWeights>;

[[nodiscard]] FlintWeights loadTargetWeights(metal::MetalBackend &backend, FlintLayout layout,
                                             const QwenTargetFiles &files);

} // namespace splash::model
