#pragma once

#include "QwenHybridLayout.hpp"
#include "QwenTarget.hpp"
#include "QwenTargetFiles.hpp"
#include "metal/abi/RoPE.h"
#include "ops/Linear.hpp"
#include "ops/Normalization.hpp"
#include "ops/Vision.hpp"

#include <cstdint>
#include <string_view>

namespace splash::model {

struct Qwen3_8Layout final : QwenHybridLayout {
  // Its config's text model type and its GGUFs' architecture; a safetensors
  // checkpoint of it loads too.
  static constexpr std::string_view modelType = "qwen3_5_text";
  static constexpr std::string_view ggufArchitecture = "qwen35";
  static constexpr uint32_t kPhysicalLayers = 64;

  // Qwen3.8-27B's dimensions, over `layers` layer applications.
  static constexpr QwenHybridLayout dimensions(uint32_t layers) {
    return QwenHybridLayout{{.nativeContextTokens = 262'144,
                             .yarnContextTokens = 1'010'000,
                             .layers = layers,
                             .hiddenSize = 5120,
                             .vocabularySize = 248320,
                             .packedGdnWidth = 16640,
                             .packedFullWidth = 14336,
                             .convolutionDimension = 10240,
                             .gdnKeyHeads = 16,
                             .gdnValueHeads = 48,
                             .gdnHeadDimension = 128,
                             .attentionWidth = 6144,
                             .attentionQueryHeads = 24,
                             .attentionKvHeads = 4,
                             .attentionHeadDimension = 256,
                             .attentionNormMean = 1.491F,
                             .rotaryPairs = SPLASH_TARGET_ROPE_PAIRS,
                             .rotaryTheta = 10'000'000.0F,
                             .fullAttentionPeriod = 4,
                             .maskToken = 248070,
                             .stopTokens = {248044, 248046},
                             .draftVocabulary = kQwenDraftVocabulary,
                             .narrowDraftVocabulary = kQwenNarrowDraftVocabulary,
                             .ffnKind = QwenFfnKind::Dense,
                             .intermediateSize = 17408},
                            "Qwen3.8-27B"};
  }

  // Qwen3.8-27B's, its first family (kFamilies).
  constexpr Qwen3_8Layout() : Qwen3_8Layout(LoopResConfig{}) {}
  // The family with a LoopRes core (Sabi-Noema-1.5): `loopRes`, over the
  // layer applications its physical layers make.
  constexpr explicit Qwen3_8Layout(const LoopResConfig &loopRes)
      : QwenHybridLayout(dimensions(kPhysicalLayers + loopRes.extraLayers())) {
    this->loopRes = loopRes;
  }
  bool operator==(const Qwen3_8Layout &) const = default;
};


struct Qwen3_8LayerWeights final {
  ops::NormWeights inputNorm;
  QwenMixerWeights mixer;
  ops::NormWeights postAttentionNorm;
  ops::Projection gateProjection;
  ops::Projection upProjection;
  ops::Projection downProjection;
};

// Its every layer's FFN is dense (QwenTarget.hpp's qwenMoeBlock).
[[nodiscard]] const ops::BlockMoeWeights *qwenMoeBlock(const Qwen3_8LayerWeights &layer) noexcept;
[[nodiscard]] std::optional<ops::SwiGluProjections> denseFfn(const Qwen3_8LayerWeights &layer) noexcept;

class Qwen3_8LoopFiles;

using Qwen3_8Weights = QwenTargetWeights<Qwen3_8Layout, Qwen3_8LayerWeights>;

[[nodiscard]] Qwen3_8Weights
loadQwen3_8Weights(metal::MetalBackend &backend, Qwen3_8Layout layout,
                   const QwenTargetFiles &files, Qwen3_8LoopFiles *loop = nullptr);

} // namespace splash::model
