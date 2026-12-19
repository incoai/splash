// A DFlash draft's head and selection on the device (model::DFlashDraft::
// addHead and addSelection), from the layers' last hidden rows to each lane's
// tree, over a small vocabulary head of 4-bit weights: a lane's candidates,
// their scores and its tree are bit for bit those of a step of that lane
// alone, whatever lanes run beside it and whatever vocabularies they propose
// from, where the step's rows keep the lane's tiles (sameTiles), and within a
// tile's rounding of them in a wider step; its anchor's query row, which
// proposes nothing, is read by neither and computes no logits: the head runs
// seven rows a lane, and its rows that a lane's text does not need only for the
// lanes that do.
//
//   draft-head METALLIB
#include "MoeFixture.hpp"
#include "TestChecks.hpp"
#include "TestLanes.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/Sampling.h"
#include "model/DFlashDraft.hpp"
#include "ops/DraftSelector.hpp"
#include "ops/ExecutionPlans.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <random>
#include <span>
#include <string>
#include <vector>

namespace {

using namespace splash;
using metal::CommandGraph;
using metal::MetalBackend;
using metal::MetalBuffer;
using moe_fixture::bfloatBuffer;
using moe_fixture::zeros;
using ops::DraftVocabulary;
using test::require;

constexpr uint32_t kWidth = 2048, kVocabulary = 8192, kRank = SPLASH_DRAFT_SELECTOR_RANK;
constexpr uint32_t kQueryRows = SPLASH_DRAFT_QUERY_ROWS, kPositions = SPLASH_DRAFT_PROPOSAL_TOKENS;
constexpr uint32_t kBlock = SPLASH_TARGET_VERIFY_ROWS, kRanked = kPositions * SPLASH_DRAFT_CANDIDATES;
constexpr DraftVocabulary kNarrow{2048, 7936}, kSubset{4096, 7936};
// The most a candidate's score may differ between two tiles, a share of its
// position's highest (at most 8.7e-5 at 10 to 64 lanes on a 10-core M4, 1.6e-6
// on a 12-core M6, none on a 32-core M5 Max), and the largest share seen.
constexpr float kTileRounding = 2.5e-4F;
float largestRounding = 0.0F;

// A draft of no layers' weights but its final norm's, its selector's and its
// codebooks', and its target's head, all of random values of its own seed.
struct Draft final {
  model::DFlashDraftWeights weights;
  ops::Projection head;

  explicit Draft(MetalBackend &backend) {
    std::mt19937 rng(0xd4af7);
    weights.layout.layers = 2;
    weights.layout.hiddenSize = kWidth;
    weights.layout.vocabularySize = kVocabulary;
    weights.layout.selectorRank = kRank;
    weights.finalNorm = {bfloatBuffer(backend, moe_fixture::activations(kWidth, rng), "final norm")};
    weights.selectorProjection = projection(backend, kRank, rng);
    weights.predecessorCodebook =
        bfloatBuffer(backend, moe_fixture::activations(uint64_t{kVocabulary} * kRank, rng), "predecessor codebook");
    weights.successorCodebook =
        bfloatBuffer(backend, moe_fixture::activations(uint64_t{kVocabulary} * kRank, rng), "successor codebook");
    head = projection(backend, kVocabulary, rng);
    head.destination = ops::FloatOutput::Float32;
  }

private:
  static ops::Projection projection(MetalBackend &backend, uint32_t outputs, std::mt19937 &rng) {
    const auto tensor = moe_fixture::quantized(backend, gguf_reference::Fmt(GGUF_FMT_AF4G64), outputs, kWidth, rng);
    return ops::Projection(outputs, kWidth, ops::BlockWeights{{tensor.segment}});
  }
};

// What a step leaves of its lanes' proposals.
struct Proposals final {
  ops::DraftSelectorBuffers buffers;
  CommandGraph graph;

  template <class T> [[nodiscard]] const T *of(const MetalBuffer &buffer, uint32_t lane, uint32_t stride) const {
    return static_cast<const T *>(buffer.contents()) + uint64_t{lane} * stride;
  }
};

// A step of `lanes` (each a lane's hidden query rows and the tokens it read,
// its anchor the last), through the draft's head and its selector.
struct Lane final {
  std::vector<float> hidden;
  std::vector<uint32_t> tokens;
};

Proposals run(MetalBackend &backend, const ops::ExecutionPlans &plans, const Draft &draft, std::span<const Lane> lanes) {
  const uint32_t count = uint32_t(lanes.size());
  const model::DFlashDraft drafting(draft.weights, backend, plans, draft.head, kSubset, {.tokens = kVocabulary},
                                    ops::StopTokens{}, kNarrow);
  std::vector<float> hidden;
  std::vector<uint32_t> lengths(count, 64);
  std::vector<std::span<const uint32_t>> tokens;
  std::vector<ops::DraftTreeLane> trees;
  for (const Lane &lane : lanes) {
    hidden.insert(hidden.end(), lane.hidden.begin(), lane.hidden.end());
    tokens.push_back(std::span(lane.tokens).first(lane.tokens.size() - 1));
    trees.push_back({lane.tokens.back(), kBlock - 1, 0, SPLASH_TREE_CHILDREN});
  }
  // Room for the rows of the plans' whole tiles.
  const uint32_t rows = std::max(count * kQueryRows, 16U) * 2;
  hidden.resize(uint64_t{rows} * kWidth);
  model::DFlashDecodeBuffers buffers;
  buffers.hidden[0] = bfloatBuffer(backend, hidden, "draft hidden");
  buffers.normalized = zeros(backend, uint64_t{rows} * kWidth * 2, "draft normalized");
  buffers.finalHidden = zeros(backend, uint64_t{rows} * kWidth * 2, "draft final hidden");
  buffers.logits = zeros(backend, uint64_t{rows} * kVocabulary * 4, "draft logits");
  buffers.selectorHidden = zeros(backend, uint64_t{rows} * kRank * 2, "draft selector hidden");
  ops::LinearScratchSize scratch = plans.decodeLinear().scratchSize(draft.head.shape(), rows);
  scratch.include(plans.draftLinear().scratchSize(draft.weights.selectorProjection.shape(), rows));
  buffers.linearScratch = {.input = zeros(backend, scratch.input, "linear input"),
                           .sums = zeros(backend, scratch.sums, "linear sums"),
                           .partials = zeros(backend, scratch.partials, "linear partials"),
                           .counters = zeros(backend, scratch.counters, "linear counters")};
  const auto workspace = ops::DraftSelector::workspace(count * kPositions);
  const uint64_t treeRows = uint64_t{count} * kBlock;
  Proposals result{.buffers = {buffers.logits,
                               zeros(backend, workspace.partialIdsBytes, "partial ids"),
                               zeros(backend, workspace.partialValuesBytes, "partial values"),
                               zeros(backend, workspace.candidatesBytes, "candidates"),
                               zeros(backend, workspace.unaryBytes, "unary"),
                               buffers.selectorHidden,
                               zeros(backend, uint64_t{count} * SPLASH_TREE_CHAIN_TOKENS * 4, "chain tokens"),
                               zeros(backend, uint64_t{count} * SPLASH_TREE_CHAIN_TOKENS * SPLASH_TREE_AGREEMENTS * 4,
                                     "chain rates"),
                               zeros(backend, treeRows * 4, "tree tokens"),
                               zeros(backend, treeRows * sizeof(ops::TreeRow), "tree rows"),
                               zeros(backend, treeRows * 8, "tree scores"),
                               zeros(backend, uint64_t{count} * 4, "tree sizes"),
                               zeros(backend, treeRows * SPLASH_TREE_CHILDREN, "tree draws"),
                               zeros(backend, treeRows * SPLASH_DRAFT_CANDIDATES * 4, "tree next"),
                               zeros(backend, treeRows * 4, "tree caps"),
                               {}, {}, {}, {}},
                   .graph = {}};
  const model::DFlashDraftStep step = drafting.step(lengths, tokens, trees);
  drafting.addHead(result.graph, buffers, step);
  drafting.addSelection(result.graph, result.buffers, step);
  static_cast<void>(backend.submitCommandAsync(result.graph.dispatches()).wait());
  return result;
}

// Lane `index` of a step: hidden rows of its own, which its index and text
// seed, its anchor's at NaN, after text of token `text` + index: in the
// narrower subset by default.
constexpr uint32_t kSubsetText = kNarrow.leading + 5, kWholeText = kSubset.leading + 5;
Lane laneOf(uint32_t index, uint32_t text = 5) {
  std::seed_seq seeds{index, text};
  std::mt19937 rng(seeds);
  Lane lane{moe_fixture::activations(uint64_t{kQueryRows} * kWidth, rng), std::vector<uint32_t>(80, text + index)};
  std::fill_n(lane.hidden.begin(), kWidth, std::numeric_limits<float>::quiet_NaN());
  return lane;
}

// Whether the head and the selector's projection run the rows of `lanes` lanes
// on the tiles they run one lane's on, each of which gives a row the same bits
// at any rows: Apple9's register tile holds 32 rows, and the selector's
// projection runs the prefill tile past 64 on Apple10 and Apple11.
bool sameTiles(const ops::ExecutionPlans &plans, const Draft &draft, uint32_t lanes) {
  const auto same = [&](const ops::Linear &linear, const ops::Projection &projection) {
    const auto tile = [&](uint32_t rows) { return linear.plan(projection, rows).configuration().tile; };
    return tile(kPositions) == tile(lanes * kPositions);
  };
  return same(plans.decodeLinear(), draft.head) && same(plans.draftLinear(), draft.weights.selectorProjection);
}

// A lane's candidates of a step whose rows run on other tiles than one lane's:
// each position's scores, the highest first, within a rounding of those the
// lane finds alone, and each candidate one of its own at such a score but at
// the last places, where another token's score may lie within it.
void requireWithinRounding(const Proposals &step, uint32_t lane, const Proposals &alone, const std::string &label) {
  constexpr uint32_t candidates = SPLASH_DRAFT_CANDIDATES;
  const float *scores = step.of<float>(step.buffers.unary, lane, kRanked), *own = alone.of<float>(alone.buffers.unary, 0, kRanked);
  const uint32_t *tokens = step.of<uint32_t>(step.buffers.candidates, lane, kRanked),
                 *ownTokens = alone.of<uint32_t>(alone.buffers.candidates, 0, kRanked);
  for (uint32_t position = 0; position < kPositions; ++position, scores += candidates, own += candidates,
                tokens += candidates, ownTokens += candidates)
    for (uint32_t rank = 0; rank < candidates; ++rank) {
      const float rounding = kTileRounding * std::abs(own[0]);
      largestRounding = std::max(largestRounding, std::abs(scores[rank] - own[rank]) / std::abs(own[0]));
      const auto found = size_t(std::find(ownTokens, ownTokens + candidates, tokens[rank]) - ownTokens);
      require(std::abs(scores[rank] - own[rank]) <= rounding &&
                  (found < candidates ? std::abs(scores[rank] - own[found]) <= rounding
                                      : scores[rank] <= own[candidates - 1] + rounding),
              label + ", position " + std::to_string(position) + ": candidate " + std::to_string(rank) +
                  " is not within a tile's rounding of the one it takes alone");
    }
}

void requireAsAlone(MetalBackend &backend, const ops::ExecutionPlans &plans, const Draft &draft,
                    std::span<const Lane> lanes) {
  const bool bitwise = sameTiles(plans, draft, uint32_t(lanes.size()));
  const Proposals step = run(backend, plans, draft, lanes);
  for (uint32_t lane = 0; lane < lanes.size(); ++lane) {
    const Proposals alone = run(backend, plans, draft, lanes.subspan(lane, 1));
    const auto same = [&](MetalBuffer ops::DraftSelectorBuffers::*member, uint32_t bytes) {
      return !std::memcmp(step.of<uint8_t>(step.buffers.*member, lane, bytes),
                          alone.of<uint8_t>(alone.buffers.*member, 0, bytes), bytes);
    };
    const std::string label = "lane " + std::to_string(lane) + " of " + std::to_string(lanes.size());
    const float *scores = step.of<float>(step.buffers.unary, lane, kRanked);
    require(std::all_of(scores, scores + kRanked, [](float score) { return std::isfinite(score); }),
            label + " scored its candidates from its anchor's row");
    if (!bitwise) {
      requireWithinRounding(step, lane, alone, label);
      continue;
    }
    require(same(&ops::DraftSelectorBuffers::candidates, kRanked * 4) &&
                same(&ops::DraftSelectorBuffers::unary, kRanked * 4),
            label + " does not keep the candidates it keeps alone");
    require(same(&ops::DraftSelectorBuffers::treeSizes, 4) && same(&ops::DraftSelectorBuffers::treeTokens, kBlock * 4) &&
                same(&ops::DraftSelectorBuffers::treeScores, kBlock * 8),
            label + " does not grow the tree it grows alone");
  }
}

// The dispatches of `graph` that bind the first plane of `head`, the target's
// head or a view of its rows.
std::vector<const metal::ComputeDispatch *> headDispatches(const CommandGraph &graph, const ops::Projection &head) {
  const MetalBuffer &plane = head.blocks().segments.front().plane0;
  std::vector<const metal::ComputeDispatch *> reading;
  for (const metal::ComputeDispatch &dispatch : graph.dispatches())
    if (std::ranges::any_of(dispatch.buffers, [&](const auto &binding) { return binding.buffer.sameView(plane); }))
      reading.push_back(&dispatch);
  return reading;
}

// Whether a step's graph runs `head` over `rows` activation rows: in the
// kernels, grids and parameters the head alone takes for them
// (ops::Linear::addHead).
bool runsRows(MetalBackend &backend, const ops::ExecutionPlans &plans, const CommandGraph &step,
              const ops::Projection &head, uint32_t rows) {
  const ops::Linear &linear = plans.decodeLinear();
  const uint64_t stored = linear.headStorageRows(rows, head.shape());
  const ops::LinearScratchSize scratch = linear.scratchSize(head.shape(), uint32_t(stored));
  CommandGraph alone;
  (void)linear.addHead(alone, backend,
                       {.input = zeros(backend, stored * kWidth * 2, "head input"),
                        .output = zeros(backend, stored * head.outputSize * 4, "head output"),
                        .scratch = {.input = zeros(backend, scratch.input, "linear input"),
                                    .sums = zeros(backend, scratch.sums, "linear sums"),
                                    .partials = zeros(backend, scratch.partials, "linear partials"),
                                    .counters = zeros(backend, scratch.counters, "linear counters")}},
                       head, rows);
  return std::ranges::equal(headDispatches(step, head), headDispatches(alone, head), [](const auto *a, const auto *b) {
    return a->pipelineName == b->pipelineName && a->threadgroups.x == b->threadgroups.x &&
           a->threadgroups.y == b->threadgroups.y && a->threadgroups.z == b->threadgroups.z &&
           std::ranges::equal(a->bytes, b->bytes, [](const auto &x, const auto &y) {
             return x.sizeBytes == y.sizeBytes && !std::memcmp(x.data, y.data, x.sizeBytes);
           });
  });
}

std::vector<Lane> lanesOf(uint32_t count) {
  std::vector<Lane> lanes;
  for (uint32_t lane = 0; lane < count; ++lane) lanes.push_back(laneOf(lane));
  return lanes;
}

// The head's rows that the draft's vocabulary `index`, the narrowest first,
// adds to the one before it, as the draft runs them.
ops::Projection headOf(MetalBackend &backend, const Draft &draft, size_t index) {
  constexpr std::array<DraftVocabulary, 3> vocabularies{kNarrow, kSubset, DraftVocabulary{}};
  const std::array<ops::Projection::RowRange, 2> added =
      index ? vocabularies[index].rowsPast(vocabularies[index - 1]) : kNarrow.rows(kVocabulary);
  return draft.head.rows(backend, {added[0], added[1]}).plannedAs(kSubset.columns(kVocabulary));
}

void lanesProposeAsAlone(MetalBackend &backend, const ops::ExecutionPlans &plans, const Draft &draft) {
  for (const uint32_t count : {1U, 2U, 4U, 5U, 9U}) requireAsAlone(backend, plans, draft, lanesOf(count));
  // The head runs the proposal rows alone, seven a lane, in a step of one plan
  // and of several; an anchor's row beside them would be seen in nine lanes'
  // 72 on every device's tile.
  const ops::Projection head = headOf(backend, draft, 0);
  for (const uint32_t count : {9U, 16U, 20U, uint32_t{SPLASH_MAXIMUM_BATCH_WIDTH}}) {
    const Proposals step = run(backend, plans, draft, lanesOf(count));
    require(runsRows(backend, plans, step.graph, head, count * kPositions) &&
                !runsRows(backend, plans, step.graph, head, count * kQueryRows),
            "the head of " + std::to_string(count) + " lanes does not run their proposal rows alone");
  }
}

// Lanes of every mix of the three vocabularies, the wider ones' first, last,
// apart and alone, and of steps whose rows pass the tiles of fewer, up to a
// batch's. A step runs the rows of the head past the narrower subset for the
// one lane whose text leaves it, and not at all where no lane's does.
void lanesProposeFromTheirOwnVocabularies(MetalBackend &backend, const ops::ExecutionPlans &plans, const Draft &draft) {
  const std::array<uint32_t, 8> mixed{kSubsetText, 5, kWholeText, 5, kSubsetText, kWholeText, kWholeText, 5};
  for (const std::vector<uint32_t> &texts :
       {std::vector<uint32_t>{kWholeText}, {kSubsetText}, {5, kWholeText}, {kWholeText, 5}, {5, kSubsetText, kWholeText},
        {kSubsetText, 5, kWholeText, 5}, test::tiled(mixed, 8), {5, 5, 5, 5, 5, 5, 5, 5, kWholeText},
        std::vector<uint32_t>(9, kWholeText), test::tiled(mixed, 10), test::tiled(mixed, 20),
        test::tiled(mixed, SPLASH_MAXIMUM_BATCH_WIDTH)}) {
    std::vector<Lane> lanes;
    for (uint32_t lane = 0; lane < texts.size(); ++lane) lanes.push_back(laneOf(lane, texts[lane]));
    requireAsAlone(backend, plans, draft, lanes);
  }
  std::vector<Lane> lanes = lanesOf(8);
  for (const bool wider : {false, true}) {
    if (wider) lanes[3] = laneOf(3, kWholeText);
    const Proposals step = run(backend, plans, draft, lanes);
    for (const size_t past : {size_t{1}, size_t{2}}) {
      const ops::Projection head = headOf(backend, draft, past);
      require(wider ? runsRows(backend, plans, step.graph, head, kPositions) : headDispatches(step.graph, head).empty(),
              "a step does not run the head's rows past the narrower subset for the lanes that leave it alone");
    }
  }
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 2) throw std::invalid_argument("usage: draft-head METALLIB");
    MetalBackend backend(argv[1]);
    const ops::ExecutionPlans plans(backend.capabilities(), ops::Int8Activations::On);
    const Draft draft(backend);
    lanesProposeAsAlone(backend, plans, draft);
    lanesProposeFromTheirOwnVocabularies(backend, plans, draft);
    std::cout << "draft head: PASS, a wide step's scores within " << largestRounding << " of a lane's alone\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "draft head: FAIL: " << error.what() << '\n';
    return 1;
  }
}
