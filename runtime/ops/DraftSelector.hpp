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
  // fp32, where the step's DraftLogits lay them: a row of each proposal
  // position of a lane, none of its anchor's, whose query row proposes
  // nothing.
  metal::MetalBuffer logits;
  metal::MetalBuffer partialIds;
  metal::MetalBuffer partialValues;
  metal::MetalBuffer candidates;
  metal::MetalBuffer unary;
  // bf16 [places][SPLASH_DRAFT_PROPOSAL_TOKENS][SPLASH_DRAFT_SELECTOR_RANK],
  // at the lanes' places (DraftLogits).
  metal::MetalBuffer selectorHidden;
  // Each lane's host chain (DraftTreeParams in metal/abi/Sampling.h): uint32
  // [lanes][SPLASH_TREE_CHAIN_TOKENS] tokens, and fp32
  // [lanes][SPLASH_TREE_CHAIN_TOKENS][SPLASH_TREE_AGREEMENTS] estimates.
  metal::MetalBuffer chainTokens;
  metal::MetalBuffer chainRates;
  // Each lane's tree (DraftTreeParams), up to SPLASH_TARGET_VERIFY_ROWS rows
  // from row lane x SPLASH_TARGET_VERIFY_ROWS in the order the selector took
  // them, best first: each row's token, its tree row (metal/abi/VerifyTree.h)
  // and its scores, fp32 pairs of its draft probability (-1 for a row a host
  // chain token made) and its estimate, the chance that the target accepts
  // it, which a later step's choice of rows reads; uint32 [lanes], the rows
  // each tree holds; and of each row the candidate indices of the children
  // it drew, in the order drawn (uint8 [SPLASH_TREE_CHILDREN], 0xff past
  // them), and its next position's candidates' probabilities (fp32
  // [SPLASH_DRAFT_CANDIDATES]), which a sampled verify row's selection tests
  // (metal/abi/Sampling.h); and each row's cap (fp32), at most which the
  // draft step to it estimated it (DraftTreeParams; 1 for a row of no draft
  // probability).
  metal::MetalBuffer treeTokens;
  metal::MetalBuffer trees;
  metal::MetalBuffer treeScores;
  metal::MetalBuffer treeSizes;
  metal::MetalBuffer treeDraws;
  metal::MetalBuffer treeNext;
  metal::MetalBuffer treeCaps;
  // A decode step's rows (ops::StepRows) as addVerifyRows lays them out from
  // the trees: each row's token, its verify input, its tree row, and its
  // source, the row of its lane's tree it is (uint32, SPLASH_NO_TOKEN for a
  // row of no lane), packed in lane order; and each lane's rows
  // (SplashLaneRows).
  metal::MetalBuffer inputTokens;
  metal::MetalBuffer treeRows;
  metal::MetalBuffer laneRows;
  metal::MetalBuffer verifySources;
};

// The estimate of a draft step of probability q at proposal position p:
// logit(estimate) = slope * logit(q) + intercepts[p] (DraftTreeParams).
struct DraftCalibration final {
  float slope = 1.0F;
  std::array<float, SPLASH_DRAFT_PROPOSAL_TOKENS> intercepts{};
};

// How one lane's tree grows (DraftTreeParams): from its anchor, over a
// verify block's rows, no row deeper than `depth` (the tokens it may retain
// less one) nor more rows than depth + 1, with the first `chain` tokens of
// its host chain and up to
// `children` children a draft row (none: its rows are its host chain's), its
// draft steps estimated by `calibration`. A greedy lane (temperature 0) takes
// a row's most likely candidates; a sampled lane draws them without
// replacement at its temperature, with the cycle's `noise`.
struct DraftTreeLane final {
  uint32_t anchor = 0;
  uint32_t depth = 0;
  uint32_t chain = 0;
  uint32_t children = SPLASH_TREE_CHILDREN;
  DraftCalibration calibration{};
  float temperature = 0.0F;
  uint64_t noise = 0;
};

// The tokens a draft proposes from: the vocabulary's first `leading`, then its
// tokens from `trailing` to its end. The default holds every token.
struct DraftVocabulary final {
  uint32_t leading = 0;
  uint32_t trailing = 0;

  // Its tokens in a vocabulary of `vocabulary` tokens.
  [[nodiscard]] constexpr uint32_t columns(uint32_t vocabulary) const noexcept {
    return leading + (vocabulary - trailing);
  }
  [[nodiscard]] constexpr bool holds(uint32_t token) const noexcept { return token < leading || token >= trailing; }
  // The rows of a vocabulary head of `vocabulary` rows that write its tokens'
  // logits, in order (Projection::rows): the head's view over it.
  [[nodiscard]] constexpr std::array<Projection::RowRange, 2> rows(uint32_t vocabulary) const noexcept {
    return {{{0, leading}, {trailing, vocabulary - trailing}}};
  }
  // The same of the tokens it holds and `within`, a part of it, does not.
  [[nodiscard]] constexpr std::array<Projection::RowRange, 2> rowsPast(DraftVocabulary within) const noexcept {
    const uint32_t lead = *this == DraftVocabulary{} ? within.trailing : leading,
                   trail = *this == DraftVocabulary{} ? within.trailing : trailing;
    return {{{within.leading, lead - within.leading}, {trail, within.trailing - trail}}};
  }
  bool operator==(const DraftVocabulary &) const = default;
};

// Where a draft step's logits lie (DraftTokenRun in metal/abi/Sampling.h), in
// blocks of a head's outputs each, and each lane's place in them: its
// proposal rows' in every block and its selector hidden rows'.
struct DraftLogits final {
  std::array<DraftTokenRun, SPLASH_DRAFT_TOKEN_RUNS> runs{};
  uint32_t count = 0;
  std::array<uint8_t, SPLASH_MAXIMUM_BATCH_WIDTH> places{};

  // Adds the block of the lanes at places 0 to `lanes` - 1, whose rows hold
  // the tokens of `tokens` in order, `stride` floats apart from float `first`
  // of the logits on.
  void add(std::span<const Projection::RowRange> tokens, uint32_t stride, uint32_t lanes, uint64_t first);
  // `lanes` lanes at their own places, all proposing from `subset` of a
  // vocabulary of `vocabulary` tokens, in one block.
  [[nodiscard]] static DraftLogits of(DraftVocabulary subset, uint32_t vocabulary, uint32_t stride, uint32_t lanes);
};

// The draft's selector codebooks, which score the edge from a proposal
// position's predecessor candidate to each of its candidates.
struct DraftCodebooks final {
  metal::MetalBuffer predecessor;
  metal::MetalBuffer successor;
};

// A row of one step of a chain a draft's head proposes token by token from
// logits over the whole vocabulary (ChainDrawParams): the lane of the decode
// step it drafts for, and how the lane draws, with a uniform of its own in
// [0, 1), where it samples; a greedy lane's row keeps the step's greedy token.
struct ChainDrawRow final {
  uint32_t lane = 0;
  bool samples = false;
  float temperature = 0.0F;
  uint32_t topK = 0;
  float topP = 1.0F;
  float minP = 0.0F;
  float uniform = 0.0F;
};

// The DFlash draft's proposal policy (draft_select_* in
// metal/kernels/decode/sampling.metal): each lane keeps the
// SPLASH_DRAFT_CANDIDATES most likely draft tokens of every proposal
// position, scores each candidate with its edge from the previous position's
// candidate, and grows its verify block's rows into a tree over them and its
// host chain, best first by the estimate that the target accepts each row's
// path (DraftTreeParams), a greedy lane's rows its most likely candidates
// and a sampled lane's its draws, which its verify rows' rejection sampling
// tests, no row past a stop token of its target's and a greedy lane's of
// none. A greedy tree of one child a row and no chain is the draft's most
// likely chain.
class DraftSelector final {
public:
  // Over a target's `vocabulary`, whose sequences `stopTokens` end.
  explicit DraftSelector(uint32_t vocabulary, StopTokens stopTokens = {});

  // Exact scratch/output bytes for that many proposal positions, at the
  // most shards a row (SPLASH_DRAFT_SAMPLING_MOST_SHARDS).
  [[nodiscard]] static DraftSelectorWorkspace workspace(uint32_t positions);
  // The shards of each proposal row's top-16 in a step of `lanes` lanes on
  // `cores` GPU cores, every four of which keep `threadgroupsPerFourCores`
  // of its threadgroups resident (KernelCalibration::draft): the power of
  // two from 2 to SPLASH_DRAFT_SAMPLING_MOST_SHARDS nearest in ratio to the
  // rows' share of them; the most where no share binds (kNever).
  [[nodiscard]] static uint32_t shards(uint32_t lanes, uint32_t cores, uint32_t threadgroupsPerFourCores);

  // Each lane's proposals from the tokens of the blocks that hold its place in
  // `logits`, the first of which holds every lane (a padded head's columns of
  // no token lie in no run), each row's top-16 over `shards` shards of them
  // (shards), each candidate's score after its edge softcapped at `softcap`
  // (DraftTreeParams; 0: none).
  void add(metal::CommandGraph &graph, const DraftSelectorBuffers &buffers, const DraftCodebooks &codebooks,
           const DraftLogits &logits, std::span<const DraftTreeLane> lanes, uint32_t shards,
           float softcap = 0.0F) const;
  // After add: the rows of a decode step of `step.lanes` lanes
  // (VerifyRowsParams), the trees' best rows that the step's rows and its
  // lane cap hold, none past an anchor estimated below `floor`, each lane's
  // numbered in preorder, and the step's rows past them of no lane.
  static void addVerifyRows(metal::CommandGraph &graph, const DraftSelectorBuffers &buffers, const StepRows &step,
                            float floor = 0.0F);
  // One step of a chain drawn from a head's logits (draft_chain_draw), Hy4-flash's sampled MTP chain's alone:
  // `logits` holds a row of `vocabulary` fp32 logits for each of `rows`, the
  // step's proposals after each lane's tree row `position`. A sampled row
  // draws its token from its candidates' probabilities under its policy and
  // writes it to `tokens` (uint32 [rows], which hold the step's greedy tokens
  // and keep them for the other rows), with the candidates, their
  // probabilities and the draw in `buffers` (candidates, treeNext and
  // treeDraws, by the row's lane), which the lane's sampled verify row at
  // that tree row tests; partialIds and partialValues hold each row's shards'
  // best (SPLASH_CHAIN_DRAW_SHARDS x SPLASH_DRAFT_CANDIDATES a row) between
  // its two dispatches. Encodes nothing where no row samples.
  static void addChainDraw(metal::CommandGraph &graph, uint32_t vocabulary, metal::MetalBuffer logits,
                           metal::MetalBuffer tokens, const DraftSelectorBuffers &buffers, uint32_t position,
                           std::span<const ChainDrawRow> rows);

private:
  uint32_t vocabulary_ = 0;
  StopTokens stopTokens_;
};

} // namespace splash::ops
