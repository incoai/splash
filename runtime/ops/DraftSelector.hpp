#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/Sampling.h"
#include "ops/LaneRows.hpp"
#include "ops/StopTokens.hpp"
#include "ops/Weights.hpp"

#include <array>
#include <cstdint>
#include <span>

namespace splash::ops {

struct DraftSelectorWorkspace final {
  uint64_t partialIdsBytes = 0;
  uint64_t partialValuesBytes = 0;
  uint64_t candidatesBytes = 0;
  uint64_t unaryBytes = 0;
};

struct DraftSelectorBuffers final {
  // fp32, laid out by the step's DraftLogits; no row for a lane's anchor.
  metal::MetalBuffer logits;
  metal::MetalBuffer partialIds;
  metal::MetalBuffer partialValues;
  metal::MetalBuffer candidates;
  metal::MetalBuffer unary;
  // bf16 [places][positions][SPLASH_DRAFT_SELECTOR_RANK].
  metal::MetalBuffer selectorHidden;
  // Host chains: uint32 [lanes][SPLASH_TREE_CHAIN_TOKENS], and their fp32 estimates by SPLASH_TREE_AGREEMENTS.
  metal::MetalBuffer chainTokens;
  metal::MetalBuffer chainRates;
  // Each lane's tree from row lane x SPLASH_LONGEST_VERIFY_ROWS, best row first (DraftTreeParams).
  metal::MetalBuffer treeTokens;
  metal::MetalBuffer trees;
  metal::MetalBuffer treeScores;
  metal::MetalBuffer treeSizes;
  metal::MetalBuffer treeCaps;
  // The decode step's rows packed in lane order (addVerifyRows).
  metal::MetalBuffer inputTokens;
  metal::MetalBuffer treeRows;
  metal::MetalBuffer laneRows;
  // The two verify blocks' rows of a step past one, which one lane has alone.
  std::array<metal::MetalBuffer, 2> blockRows{};
};

// logit(estimate) = slope * logit(q) + intercepts[proposal position], the last one's at the positions past it.
struct DraftCalibration final {
  float slope = 1.0F;
  std::array<float, SPLASH_DRAFT_PROPOSAL_TOKENS> intercepts{};
};

// At most depth + 1 rows, none deeper than `depth`, the first `chain` tokens from the host chain.
// `children` 0 grows the chain alone; temperature and noise are of the lane's SamplingPolicy, 0 where greedy.
struct DraftTreeLane final {
  uint32_t anchor = 0;
  uint32_t depth = 0;
  uint32_t chain = 0;
  uint32_t children = SPLASH_TREE_CHILDREN;
  DraftCalibration calibration{};
  float temperature = 0.0F;
  uint64_t noise = 0;
};

// The vocabulary's first `leading` tokens and those from `trailing` on; the default holds every token.
struct DraftVocabulary final {
  uint32_t leading = 0;
  uint32_t trailing = 0;

  [[nodiscard]] constexpr uint32_t columns(uint32_t vocabulary) const noexcept {
    return leading + (vocabulary - trailing);
  }
  [[nodiscard]] constexpr bool holds(uint32_t token) const noexcept { return token < leading || token >= trailing; }
  [[nodiscard]] constexpr std::array<Projection::RowRange, 2> rows(uint32_t vocabulary) const noexcept {
    return {{{0, leading}, {trailing, vocabulary - trailing}}};
  }
  // The tokens it holds and `within`, a part of it, does not.
  [[nodiscard]] constexpr std::array<Projection::RowRange, 2> rowsPast(DraftVocabulary within) const noexcept {
    const uint32_t lead = *this == DraftVocabulary{} ? within.trailing : leading,
                   trail = *this == DraftVocabulary{} ? within.trailing : trailing;
    return {{{within.leading, lead - within.leading}, {trail, within.trailing - trail}}};
  }
  bool operator==(const DraftVocabulary &) const = default;
};

// Where a draft step's logits lie, in blocks of a head's outputs, and each lane's place in them.
struct DraftLogits final {
  std::array<DraftTokenRun, SPLASH_DRAFT_TOKEN_RUNS> runs{};
  uint32_t count = 0;
  std::array<uint8_t, SPLASH_MAXIMUM_BATCH_WIDTH> places{};

  // Adds the block of places 0 to `lanes` - 1, rows `stride` floats apart from float `first` on.
  void add(std::span<const Projection::RowRange> tokens, uint32_t stride, uint32_t lanes, uint64_t first);
  [[nodiscard]] static DraftLogits of(DraftVocabulary subset, uint32_t vocabulary, uint32_t stride, uint32_t lanes);
};

// Score the edge from a predecessor candidate to each candidate of the next position.
struct DraftCodebooks final {
  metal::MetalBuffer predecessor;
  metal::MetalBuffer successor;
};

// The DFlash draft's proposal policy (draft_select_* in metal/kernels/decode/sampling.metal): grows
// each lane's tree best first by the estimate that the target accepts a row's path.
class DraftSelector final {
public:
  explicit DraftSelector(uint32_t vocabulary, StopTokens stopTokens = {});

  // At SPLASH_DRAFT_SAMPLING_MOST_SHARDS shards a row.
  [[nodiscard]] static DraftSelectorWorkspace workspace(uint32_t positions);
  // A power of two; `threadgroupsPerFourCores` is what every four GPU cores keep resident.
  [[nodiscard]] static uint32_t shards(uint32_t lanes, uint32_t cores, uint32_t threadgroupsPerFourCores,
                                       uint32_t positions = SPLASH_DRAFT_PROPOSAL_TOKENS);

  // The first block of `logits` holds every lane. `softcap` 0 is none. `positions`: a lane's proposals.
  void add(metal::CommandGraph &graph, const DraftSelectorBuffers &buffers, const DraftCodebooks &codebooks,
           const DraftLogits &logits, std::span<const DraftTreeLane> lanes, uint32_t shards,
           float softcap = 0.0F, uint32_t positions = SPLASH_DRAFT_PROPOSAL_TOKENS) const;
  // After add. Drops rows past an anchor estimated below `floor`; numbers each lane's in preorder.
  static void addVerifyRows(metal::CommandGraph &graph, const DraftSelectorBuffers &buffers, const StepRows &step,
                            float floor = 0.0F);

private:
  uint32_t vocabulary_ = 0;
  StopTokens stopTokens_;
};

} // namespace splash::ops
