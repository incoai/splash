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

  // Qwen3.8-27B's, its first family (kFamilies).
  constexpr Qwen3_8Layout()
      : QwenHybridLayout{{.nativeContextTokens = 262'144,
                          .yarnContextTokens = 1'010'000,
                          .layers = 64,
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
                         "Qwen3.8-27B"} {}
  // A family of the architecture.
  constexpr explicit Qwen3_8Layout(const QwenHybridLayout &family) : QwenHybridLayout(family) {}
  bool operator==(const Qwen3_8Layout &) const = default;
};

// Qwen3.5-9B and its fine-tunes: the architecture at a 4096 hidden width,
// its GDN 16 key heads over 32 value heads and its attention 16 query heads
// over 4 KV heads, each of the 27B's widths. Its vision tower is the 27B's.
inline constexpr Qwen3_8Layout kQwen3_5_9BLayout{
    QwenHybridLayout{{.nativeContextTokens = 262'144,
                      .yarnContextTokens = 1'010'000,
                      .layers = 32,
                      .hiddenSize = 4096,
                      .vocabularySize = 248320,
                      .packedGdnWidth = 12544,
                      .packedFullWidth = 10240,
                      .convolutionDimension = 8192,
                      .gdnKeyHeads = 16,
                      .gdnValueHeads = 32,
                      .gdnHeadDimension = 128,
                      .attentionWidth = 4096,
                      .attentionQueryHeads = 16,
                      .attentionKvHeads = 4,
                      .attentionHeadDimension = 256,
                      .attentionNormMean = 1.492F,
                      .rotaryPairs = SPLASH_TARGET_ROPE_PAIRS,
                      .rotaryTheta = 10'000'000.0F,
                      .fullAttentionPeriod = 4,
                      .maskToken = 248077,
                      .stopTokens = {248044, 248046},
                      .draftVocabulary = kQwenDraftVocabulary,
                      .ffnKind = QwenFfnKind::Dense,
                      .intermediateSize = 12288},
                     "Qwen3.5-9B"}};

// Qwen3.5-4B and its fine-tunes: the 9B's heads at a 2560 hidden width, its
// FFN 9216 wide and its head its token table (tiedEmbeddings).
inline constexpr Qwen3_8Layout kQwen3_5_4BLayout{
    QwenHybridLayout{{.nativeContextTokens = 262'144,
                      .yarnContextTokens = 1'010'000,
                      .layers = 32,
                      .hiddenSize = 2560,
                      .vocabularySize = 248320,
                      .packedGdnWidth = 12544,
                      .packedFullWidth = 10240,
                      .convolutionDimension = 8192,
                      .gdnKeyHeads = 16,
                      .gdnValueHeads = 32,
                      .gdnHeadDimension = 128,
                      .attentionWidth = 4096,
                      .attentionQueryHeads = 16,
                      .attentionKvHeads = 4,
                      .attentionHeadDimension = 256,
                      .attentionNormMean = 1.497F,
                      .rotaryPairs = SPLASH_TARGET_ROPE_PAIRS,
                      .rotaryTheta = 10'000'000.0F,
                      .fullAttentionPeriod = 4,
                      .maskToken = 248077,
                      .stopTokens = {248044, 248046},
                      .draftVocabulary = kQwenDraftVocabulary,
                      .tiedEmbeddings = true,
                      .ffnKind = QwenFfnKind::Dense,
                      .intermediateSize = 9216},
                     "Qwen3.5-4B",
                     ops::kQwen3_5SmallVisionLayout}};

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

using Qwen3_8Weights = QwenTargetWeights<Qwen3_8Layout, Qwen3_8LayerWeights>;

[[nodiscard]] Qwen3_8Weights
loadQwen3_8Weights(metal::MetalBackend &backend, Qwen3_8Layout layout,
                   const QwenTargetFiles &files);

} // namespace splash::model
