#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/Sampling.h"
#include "ops/LaneRows.hpp"
#include "ops/Linear.hpp"
#include "ops/StopTokens.hpp"
#include "ops/Weights.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <variant>

namespace splash::ops {

struct DraftSelectorWorkspace final {
  uint64_t partialIdsBytes = 0;
  uint64_t partialValuesBytes = 0;
  uint64_t candidatesBytes = 0;
  uint64_t unaryBytes = 0;
};

struct DraftSelectorBuffers final {
  // fp32 [rows][the columns of the draft's vocabulary] (DraftVocabulary).
  metal::MetalBuffer logits;
  metal::MetalBuffer partialIds;
  metal::MetalBuffer partialValues;
  metal::MetalBuffer candidates;
  metal::MetalBuffer unary;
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

// The tokens a draft proposes from, which its logits rows hold in order: the
// vocabulary's first `leading`, then its tokens from `trailing` to its end.
// The default holds every token.
struct DraftVocabulary final {
  uint32_t leading = 0;
  uint32_t trailing = 0;

  // The columns of its logits rows in a vocabulary of `vocabulary` tokens.
  [[nodiscard]] constexpr uint32_t columns(uint32_t vocabulary) const noexcept {
    return leading + (vocabulary - trailing);
  }
  [[nodiscard]] constexpr bool holds(uint32_t token) const noexcept { return token < leading || token >= trailing; }
  // The token of logits column `column`, as the selector reads it
  // (draft_select_top16_sharded, SelectorBatchParams).
  [[nodiscard]] constexpr uint32_t token(uint32_t column) const noexcept {
    return column < leading ? column : column - leading + trailing;
  }
  // The rows of a vocabulary head of `vocabulary` rows that write its logits
  // columns, in column order (Projection::rows): the head's view over it.
  [[nodiscard]] constexpr std::array<Projection::RowRange, 2> rows(uint32_t vocabulary) const noexcept {
    return {{{0, leading}, {trailing, vocabulary - trailing}}};
  }
  bool operator==(const DraftVocabulary &) const = default;
};

// The draft's selector codebooks, which score the edge from a proposal
// position's predecessor candidate to each of its candidates.
struct DraftCodebooks final {
  metal::MetalBuffer predecessor;
  metal::MetalBuffer successor;
};

// A DSpine draft's exact-sender edges (draft_select_senders and
// draft_sender_* in metal/kernels/decode/sampling.metal): the score of each
// candidate after its row's last bridge write redone with each predecessor
// candidate as the sender, less its unary score (DraftSenderParams in
// metal/abi/DraftBridge.h). `linear` runs `sender`, the code projection's
// [p; v] rows, and `write`, the last layer's write projection, over each of
// a lane's SPLASH_DRAFT_PROPOSAL_TOKENS x SPLASH_DRAFT_CANDIDATES sender rows. The last bridge's
// buffers (ops::DraftBridge): its raw rows, outputs, RMSes, packed codes and
// messages; its codebook and gate bias; the sender table, bf16 [vocabulary]
// [SPLASH_DRAFT_BRIDGE_RANK], each token's head row through the final norm's
// weight and the last write; and the sender rows' bf16 codes, [p; v],
// messages and written rows. The scores build on the unary scores, the
// head's logits of bf16 rows, so two candidates closer than that rounding
// may rank the other way than the reference's fp32 scores (draft_sender_edges).
struct DraftSenderEdges final {
  const Linear *linear = nullptr;
  LinearScratch scratch{};
  Projection sender{};
  Projection write{};
  uint32_t hidden = 0;
  metal::MetalBuffer raw, output, rms, packed, message;
  metal::MetalBuffer codebook, gateBias, senderTable;
  metal::MetalBuffer senderCodes, senderValues, senderMessages, senderWritten;
};

// How a draft scores the edge from a proposal position's predecessor
// candidate to each of its candidates.
using DraftEdges = std::variant<DraftCodebooks, DraftSenderEdges>;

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

  // Proposals from `vocabulary`'s tokens, whose logits rows buffers.logits
  // holds `stride` floats apart (the head's outputs; a padded head's columns
  // past the tokens are never read), each row's top-16 over `shards` shards
  // of them (shards), each candidate's score after its edge (`edges`) softcapped at
  // `softcap` (DraftTreeParams; 0: none).
  void add(metal::CommandGraph &graph, const DraftSelectorBuffers &buffers, const DraftEdges &edges,
           DraftVocabulary vocabulary, uint32_t stride, std::span<const DraftTreeLane> lanes, uint32_t shards,
           float softcap = 0.0F) const;
  // After add: the rows of a decode step of `step.lanes` lanes
  // (VerifyRowsParams), the trees' best rows that the step's rows and its
  // lane cap hold, none past an anchor estimated below `floor`, each lane's
  // numbered in preorder, and the step's rows past them of no lane.
  static void addVerifyRows(metal::CommandGraph &graph, const DraftSelectorBuffers &buffers, const StepRows &step,
                            float floor = 0.0F);

private:
  void requireSenderEdges(const DraftSenderEdges &edges, uint32_t lanes) const;
  void addSenderEdges(metal::CommandGraph &graph, const DraftSelectorBuffers &buffers, const DraftSenderEdges &edges,
                      const SelectorBatchParams &params) const;

  uint32_t vocabulary_ = 0;
  StopTokens stopTokens_;
};

} // namespace splash::ops
