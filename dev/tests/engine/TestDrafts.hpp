#pragma once

#include "model/DFlashDraft.hpp"
#include "model/Flint.hpp"
#include "model/Inkling2Loop.hpp"
#include "model/MuseGlimmer.hpp"
#include "model/NemoChonk.hpp"
#include "model/Qwen3_6Moe.hpp"
#include "model/Qwen3_8.hpp"
#include "model/Qwen4Exp.hpp"
#include "ops/Vision.hpp"

#include <array>
#include <cstdint>

namespace splash::test {

// The drafts the configs in dev/tests/fixtures/model-configs describe.
[[nodiscard]] inline model::DFlashDraftLayout qwen3_8Draft() {
  constexpr model::Qwen3_8Layout target;
  constexpr std::array<uint32_t, 5> targetLayers{5, 19, 33, 47, 61};
  return model::draftLayout(target.hiddenSize, target.vocabularySize, 5, 17408, 10'000'000.0F, targetLayers, {},
                            target.rmsEpsilon);
}
[[nodiscard]] inline model::DFlashDraftLayout qwen3_6MoeDraft() {
  constexpr model::Qwen3_6MoeLayout target;
  constexpr std::array<uint32_t, 8> targetLayers{1, 6, 11, 16, 22, 27, 32, 37};
  return model::draftLayout(target.hiddenSize, target.vocabularySize, 6, 6144, 10'000'000.0F, targetLayers, {},
                            target.rmsEpsilon);
}
[[nodiscard]] inline model::DFlashDraftLayout qwen3_5_122BDraft() {
  constexpr model::Qwen3_6MoeLayout target = model::kQwen3_5_122BLayout;
  constexpr std::array<uint32_t, 8> targetLayers{1, 7, 14, 20, 26, 32, 39, 45};
  return model::draftLayout(target.hiddenSize, target.vocabularySize, 6, 9216, 10'000'000.0F, targetLayers,
                            {.longestBlock = SPLASH_DRAFT_LONG_QUERY_ROWS}, target.rmsEpsilon);
}
[[nodiscard]] inline model::DFlashDraftLayout flashNextDraft() {
  constexpr model::Qwen4ExpLayout target;
  constexpr std::array<uint32_t, 4> targetLayers{3, 17, 31, 47};
  return model::draftLayout(target.hiddenSize, target.vocabularySize, 3, 5120, 1'000'000.0F, targetLayers, {},
                            target.rmsEpsilon);
}
// qwen4-35b-a3b/draft/config.json.
[[nodiscard]] inline model::DFlashDraftLayout qwen4_35bDraft() {
  constexpr model::Qwen4ExpLayout target = model::kQwen4_35BLayout;
  constexpr std::array<uint32_t, 5> targetLayers{19, 23, 27, 31, 35};
  return model::draftLayout(target.hiddenSize, target.vocabularySize, 5, 6144, 10'000'000.0F, targetLayers,
                            {.query = 16, .kv = 2, .causal = true}, target.rmsEpsilon);
}

[[nodiscard]] inline model::DFlashDraftLayout flintDraft() {
  constexpr model::FlintLayout target;
  constexpr std::array<uint32_t, 5> targetLayers{1, 12, 24, 35, 47};
  return model::draftLayout(target.hiddenSize, target.vocabularySize, 1, 6144, 10'000'000.0F, targetLayers, {},
                            target.rmsEpsilon);
}

[[nodiscard]] inline model::DFlashDraftLayout inkling2Draft() {
  constexpr model::Inkling2LoopLayout target;
  constexpr std::array<uint32_t, 4> targetLayers{5, 23, 41, 48};
  return model::draftLayout(target.hiddenSize, target.vocabularySize, 5, 6912, 10'000.0F, targetLayers, {},
                            target.rmsEpsilon);
}

[[nodiscard]] inline model::DFlashDraftLayout museGlimmerDraft() {
  constexpr model::MuseGlimmerLayout target;
  constexpr std::array<uint32_t, 5> targetLayers{1, 13, 25, 37, 49};
  return model::draftLayout(target.hiddenSize, target.vocabularySize, 5, 19968, 500'000.0F, targetLayers,
                            {.longestBlock = SPLASH_DRAFT_LONG_QUERY_ROWS}, target.rmsEpsilon);
}

// Its config's ids 5, 21, 39, 57 and 72 name sublayers.
[[nodiscard]] inline model::DFlashDraftLayout nemoChonkDraft() {
  constexpr model::NemoChonkLayout target;
  constexpr std::array<uint32_t, 5> targetLayers{3, 12, 22, 32, 40};
  return model::draftLayout(target.hiddenSize, target.vocabularySize, 5, 6144, 10'000.0F, targetLayers,
                            {.query = 16, .kv = 2, .causal = true, .longestBlock = SPLASH_DRAFT_LONG_QUERY_ROWS},
                            SPLASH_RMS_EPSILON);
}

[[nodiscard]] constexpr ops::VisionLayout qwen3_8Vision() {
  return {.outputHiddenSize = model::Qwen3_8Layout{}.hiddenSize};
}

} // namespace splash::test
