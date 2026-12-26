#pragma once

#include "QwenHybridLayout.hpp"
#include "QwenTarget.hpp"
#include "QwenTargetFiles.hpp"
#include "metal/abi/RoPE.h"
#include "ops/MoE.hpp"
#include "ops/Normalization.hpp"
#include "ops/Vision.hpp"

#include <string_view>

namespace splash::model {

// The Qwen3.5 MoE architecture: Qwen3.6-35B-A3B and Qwen3.5-122B-A10B.
struct Qwen3_6MoeLayout final : QwenHybridLayout {
  static constexpr std::string_view modelType = "qwen3_5_moe_text";
  static constexpr std::string_view ggufArchitecture = "qwen35moe";

  // Qwen3.6-35B-A3B's.
  constexpr Qwen3_6MoeLayout()
      : QwenHybridLayout{{.nativeContextTokens = 262'144,
                          .yarnContextTokens = 1'010'000,
                          .layers = 40,
                          .hiddenSize = 2048,
                          .vocabularySize = 248320,
                          .packedGdnWidth = 12544,
                          .packedFullWidth = 9216,
                          .convolutionDimension = 8192,
                          .gdnKeyHeads = 16,
                          .gdnValueHeads = 32,
                          .gdnHeadDimension = 128,
                          .attentionWidth = 4096,
                          .attentionQueryHeads = 16,
                          .attentionKvHeads = 2,
                          .attentionHeadDimension = 256,
                          .attentionNormMean = 1.490F,
                          .rotaryPairs = SPLASH_TARGET_ROPE_PAIRS,
                          .rotaryTheta = 10'000'000.0F,
                          .fullAttentionPeriod = 4,
                          .maskToken = 248077,
                          .stopTokens = {248044, 248046},
                          .draftVocabulary = kQwenDraftVocabulary,
                          .narrowDraftVocabulary = kQwenNarrowDraftVocabulary,
                          .ffnKind = QwenFfnKind::SparseMoe,
                          .overlapsMixers = true,
                          .experts = 256,
                          .expertsPerToken = 8,
                          .expertIntermediateSize = 512},
                         "Qwen3.6-35B-A3B"} {}
  constexpr explicit Qwen3_6MoeLayout(const QwenHybridLayout &family) : QwenHybridLayout(family) {}
  bool operator==(const Qwen3_6MoeLayout &) const = default;
};

// Qwen3.5-122B-A10B and its fine-tunes.
inline constexpr Qwen3_6MoeLayout kQwen3_5_122BLayout{
    QwenHybridLayout{{.nativeContextTokens = 262'144,
                      .yarnContextTokens = 1'010'000,
                      .layers = 48,
                      .hiddenSize = 3072,
                      .vocabularySize = 248320,
                      .packedGdnWidth = 20736,
                      .packedFullWidth = 17408,
                      .convolutionDimension = 12288,
                      .gdnKeyHeads = 16,
                      .gdnValueHeads = 64,
                      .gdnHeadDimension = 128,
                      .attentionWidth = 8192,
                      .attentionQueryHeads = 32,
                      .attentionKvHeads = 2,
                      .attentionHeadDimension = 256,
                      .attentionNormMean = 1.414F,
                      .rotaryPairs = SPLASH_TARGET_ROPE_PAIRS,
                      .rotaryTheta = 10'000'000.0F,
                      .fullAttentionPeriod = 4,
                      .maskToken = 248077,
                      .stopTokens = {248044, 248046},
                      .draftVocabulary = kQwenDraftVocabulary,
                      .narrowDraftVocabulary = kQwenNarrowDraftVocabulary,
                      .ffnKind = QwenFfnKind::SparseMoe,
                      .overlapsMixers = true,
                      .experts = 256,
                      .expertsPerToken = 8,
                      .expertIntermediateSize = 1024},
                     "Qwen3.5-122B-A10B"}};

struct Qwen3_6MoeLayerWeights final {
  ops::NormWeights inputNorm;
  QwenMixerWeights mixer;
  ops::NormWeights postAttentionNorm;
  ops::BlockMoeWeights ffn;
};

using Qwen3_6MoeWeights = QwenTargetWeights<Qwen3_6MoeLayout, Qwen3_6MoeLayerWeights>;

[[nodiscard]] Qwen3_6MoeWeights loadTargetWeights(metal::MetalBackend &backend, Qwen3_6MoeLayout layout,
                                                  const QwenTargetFiles &files);

} // namespace splash::model
