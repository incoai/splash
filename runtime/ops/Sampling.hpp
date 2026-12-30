#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/Sampling.h"
#include "metal/MetalBackend.hpp"
#include "ops/LaneRows.hpp"
#include "ops/StopTokens.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <span>

namespace splash::ops {

// Repetition applies to every token of the prompt or the output, presence and frequency to the output's alone.
struct SamplingPenalties final {
  float repetition = 1.0F;
  float presence = 0.0F;
  float frequency = 0.0F;

  [[nodiscard]] bool active() const noexcept {
    return repetition != 1.0F || presence != 0.0F || frequency != 0.0F;
  }
};

// Where a lane's thinking budget runs out: its rows of depth `row` on take the `end` tokens in order,
// unless a draft token before them ended thinking (the last of `end`, or `alsoEnds`).
struct ThinkingCutoff final {
  uint32_t row = 0;
  std::span<const uint32_t> end{};
  uint32_t alsoEnds = 0;
  // The end starts at the path's first row whose mask admits its first token.
  bool waitsForMask = false;

  // How many of the lane's proposals, from the first, the end makes.
  [[nodiscard]] uint32_t replacedProposals() const noexcept {
    return row || waitsForMask ? 0 : static_cast<uint32_t>(std::min<size_t>(end.size(), SPLASH_TREE_CHAIN_TOKENS));
  }
};

// Tokens past which a lane's acceptance retains no row; none where thinking sets no limit.
struct ThinkingEnds final {
  uint32_t close = SPLASH_NO_TOKEN;
  uint32_t alsoEnds = SPLASH_NO_TOKEN;
};

// The noise by which a sampled lane selects the token at `position` of its context (SPLASH_NOISE_STRIDE).
[[nodiscard]] constexpr uint64_t samplingNoise(uint64_t seed, uint64_t position) noexcept {
  return seed + position * SPLASH_NOISE_STRIDE;
}

// One lane's target policy; the defaults are greedy.
struct SamplingPolicy final {
  // Filters apply in order: minP, topK (0: all), topP.
  uint32_t topK = 0;
  float temperature = 0.0F;
  float topP = 1.0F;
  bool constrained = false;
  // The target never selects a stop token, though the draft may propose one.
  bool excludesStopTokens = false;
  SamplingPenalties penalties{};
  // Drops tokens less likely than minP times the likeliest.
  float minP = 0.0F;
  std::optional<ThinkingCutoff> thinkingCutoff{};
  // A token none of the lane's rows selects.
  uint32_t excludedToken = SPLASH_NO_TOKEN;
  // Where not empty, only rows whose context ends with these exclude excludedToken. Bit j of
  // excludedAfterRead: the lane's tokens through its anchor end with the first j.
  std::span<const uint32_t> excludedAfter{};
  uint32_t excludedAfterRead = 0;
  // The samplingNoise of the token its first row selects.
  uint64_t noise = 0;

  // Otherwise the lane is greedy: the lowest id among equal logits.
  [[nodiscard]] bool samples() const noexcept { return temperature > 0.0F && minP < 1.0F && topK != 1; }
};

// One row of vocabulary words per state lane, and the row each dispatch lane reads: dispatch lanes
// follow the batch plan, not state lanes.
struct PenaltyTable final {
  metal::MetalBuffer words;
  std::span<const uint32_t> rows;
};

struct SamplingWorkspace final {
  uint64_t argmaxValuesBytes = 0;
  uint64_t argmaxIndicesBytes = 0;
  uint64_t partialMassesBytes = 0;
  uint64_t vocabularyRowsBytes = 0;
};

struct SamplingBuffers final {
  // fp32 [rows][vocabulary].
  metal::MetalBuffer logits;
  // Per sampled row workspace (TargetSamplingRowScratch).
  metal::MetalBuffer partialMasses;
  // Per sampled row (TargetVocabularyRow).
  metal::MetalBuffer vocabularyRows;
  metal::MetalBuffer constraintMasks;
  metal::MetalBuffer outputTokens;
  metal::MetalBuffer argmaxValues;
  metal::MetalBuffer argmaxIndices;
  // Verify input tokens [rows], a lane's anchor first, and their tree rows (metal/abi/VerifyTree.h).
  metal::MetalBuffer inputTokens;
  metal::MetalBuffer treeRows;
  // SplashLaneRows: a decode step's from ops::DraftSelector::addVerifyRows, a first token's from addInitial.
  metal::MetalBuffer laneRows;
  // Host-visible, and rewritten as a selection is encoded: every command that read it must have completed.
  metal::MetalBuffer cutoffTokens;
  // HeadRanks::rows of a ranked head's logits, else empty.
  metal::MetalBuffer ranks{};
};

struct AcceptanceBuffers final {
  metal::MetalBuffer inputTokens;
  metal::MetalBuffer treeRows;
  // The verify's selections [rows]; acceptance writes each lane's retained tokens from its first row.
  metal::MetalBuffer outputTokens;
  metal::MetalBuffer retainedCounts;
  metal::MetalBuffer acceptedCounts;
  // A mask of the lane's block (AcceptBatchParams).
  metal::MetalBuffer retainedRows;
  metal::MetalBuffer laneRows;
};

// Target token policy and acceptance of a verify block's rows.
class Sampling final {
public:
  explicit Sampling(uint32_t vocabulary);

  // For a selection whose lanes' rows end before logits row `rows`.
  [[nodiscard]] static SamplingWorkspace workspace(uint32_t rows);

  // How many of a row's greatest logits the lanes' selections read; 0 where one may read past GGUF_RANKED_TOKENS.
  [[nodiscard]] static uint32_t ranks(std::span<const SamplingPolicy> policies) noexcept;

  // Rebuilds a request's penalty words from its history: its prompt, then its generatedTokens outputs.
  // Every token must be inside the vocabulary.
  static void rebuildPenaltyWords(std::span<uint32_t> words,
                                  std::span<const uint32_t> history,
                                  uint64_t generatedTokens,
                                  std::optional<uint32_t> pendingToken,
                                  bool markPrompt);
  static void countPenaltyTokens(std::span<uint32_t> words,
                                 std::span<const uint32_t> selected);

  // Selects each lane's rows and writes each token at its logits row. Active penalties first rewrite
  // the lane's logits in place, so the rows must hold the LM head's fresh output.
  void addInitial(metal::CommandGraph &graph,
                  std::span<const SamplingPolicy> policies,
                  SamplingBuffers buffers, std::span<const uint32_t> rows,
                  const StopTokens &stopTokens,
                  const PenaltyTable &penalties) const;
  void addVerify(metal::CommandGraph &graph,
                 std::span<const SamplingPolicy> policies,
                 SamplingBuffers buffers, const StepRows &step,
                 const StopTokens &stopTokens,
                 const PenaltyTable &penalties) const;
  // Retains the path each lane's selections follow from its anchor: at most maximumRetained[lane] rows,
  // none past a stop token or its thinkingEnds[lane].
  void addAcceptance(metal::CommandGraph &graph, AcceptanceBuffers buffers, const StepRows &step,
                     std::span<const uint32_t> maximumRetained, const StopTokens &stopTokens,
                     std::span<const ThinkingEnds> thinkingEnds = {}) const;

private:
  // The logits row the lanes' rows end before, the most rows of a lane and the first lane's mask row.
  struct TargetRows final {
    uint64_t end = 0;
    uint32_t laneCap = 0;
    uint32_t maskRow = 0;
  };

  // Throws unless the table and buffers hold what the penalties reach. Must follow selection(), which
  // checks every lane's logits.
  [[nodiscard]] SamplingPenaltyParams penaltyParams(std::span<const SamplingPolicy> policies,
                                                    const SamplingBuffers &buffers, const PenaltyTable &table,
                                                    const TargetRows &rows) const;
  void addPenalties(metal::CommandGraph &graph, const SamplingBuffers &buffers, const PenaltyTable &table,
                    const SamplingPenaltyParams &params) const;
  // Throws unless the buffers hold what the selection's kernels reach.
  [[nodiscard]] TargetSamplingParams selection(std::span<const SamplingPolicy> policies,
                                               const SamplingBuffers &buffers, const TargetRows &rows,
                                               const StopTokens &stopTokens) const;
  void addSelection(metal::CommandGraph &graph, const TargetSamplingParams &selection,
                    std::span<const SamplingPolicy> policies, const SamplingBuffers &buffers,
                    const TargetRows &rows) const;

  uint32_t vocabulary_ = 0;
  uint32_t maskWords_ = 0;
};

} // namespace splash::ops
