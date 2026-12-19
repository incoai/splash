#include "ops/DraftSelector.hpp"

#include "metal/abi/Sampling.h"
#include "ops/BufferExtent.hpp"
#include "ops/KernelCalibration.hpp"

#include <algorithm>
#include <bitset>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace splash::ops {
namespace {

constexpr uint32_t kMostShards = SPLASH_DRAFT_SAMPLING_MOST_SHARDS;
constexpr uint32_t kPositions = SPLASH_DRAFT_PROPOSAL_TOKENS;
// Each position's group scores its 16 x 16 edge table eight edges per
// simdgroup task; eight simdgroups balance the seven-group B1 dispatch
// against the 28 groups of B4 (wider groups speed up B1 and slow down B4).
constexpr uint32_t kEdgeThreads = 256;

} // namespace

void DraftLogits::add(std::span<const Projection::RowRange> tokens, uint32_t stride, uint32_t lanes, uint64_t first) {
  for (const Projection::RowRange range : tokens) {
    if (!range.count) continue;
    if (count == runs.size()) throw std::invalid_argument("a draft's logits hold at most SPLASH_DRAFT_TOKEN_RUNS runs");
    if (first > std::numeric_limits<uint32_t>::max())
      throw std::overflow_error("a draft's logits exceed the kernel ABI");
    runs[count++] = {range.first, range.count, static_cast<uint32_t>(first), stride, lanes};
    first += range.count;
  }
}

DraftLogits DraftLogits::of(DraftVocabulary subset, uint32_t vocabulary, uint32_t stride, uint32_t lanes) {
  if (subset.leading > subset.trailing || subset.trailing > vocabulary)
    throw std::invalid_argument("a draft's tokens lie in its vocabulary");
  DraftLogits result;
  result.add(subset.rows(vocabulary), stride, lanes, 0);
  std::iota(result.places.begin(), result.places.end(), uint8_t{0});
  return result;
}

DraftSelector::DraftSelector(uint32_t vocabulary, StopTokens stopTokens)
    : vocabulary_(vocabulary), stopTokens_(stopTokens) {
  if (!vocabulary)
    throw std::invalid_argument("invalid draft selector vocabulary");
}

DraftSelectorWorkspace DraftSelector::workspace(uint32_t positions) {
  if (!positions)
    throw std::invalid_argument("invalid draft selector workspace position count");
  const uint64_t candidates = uint64_t{positions} * SPLASH_DRAFT_CANDIDATES;
  // Room for the most shards' partial values, then each position's 16 x 16
  // edge table.
  return {candidates * kMostShards * sizeof(uint32_t),
          candidates * (kMostShards + SPLASH_DRAFT_CANDIDATES) * sizeof(float),
          candidates * sizeof(uint32_t), candidates * sizeof(float)};
}

uint32_t DraftSelector::shards(uint32_t lanes, uint32_t cores, uint32_t threadgroupsPerFourCores) {
  if (!lanes || lanes > SPLASH_MAXIMUM_BATCH_WIDTH)
    throw std::invalid_argument("invalid draft selector batch");
  if (!cores)
    throw std::invalid_argument("a draft selector's shards are of a GPU's cores");
  if (threadgroupsPerFourCores == kNever)
    return kMostShards;
  // The rows' share x = resident / rows; the power of two p nearest it in
  // ratio, p / sqrt(2) <= x < p sqrt(2), doubles while x^2 >= 2 p^2.
  const uint64_t resident = uint64_t{threadgroupsPerFourCores} * cores;
  const uint64_t rows = uint64_t{4} * kPositions * lanes;
  uint32_t shards = 2;
  while (shards < kMostShards && resident * resident >= 2 * uint64_t{shards} * shards * rows * rows)
    shards *= 2;
  return shards;
}

void DraftSelector::add(metal::CommandGraph &graph, const DraftSelectorBuffers &buffers,
                        const DraftCodebooks &codebooks, const DraftLogits &logits,
                        std::span<const DraftTreeLane> lanes, uint32_t shards, float softcap) const {
  if (lanes.empty() || lanes.size() > SPLASH_MAXIMUM_BATCH_WIDTH)
    throw std::invalid_argument("invalid draft selector batch");
  if (shards < 2 || shards > kMostShards || (shards & (shards - 1)))
    throw std::invalid_argument("a draft selector's rows take a power of two of shards, 2 to its most");
  if (!(softcap >= 0.0F && std::isfinite(softcap)))
    throw std::invalid_argument("invalid draft selector softcap");
  const uint32_t count = static_cast<uint32_t>(lanes.size());
  const uint64_t proposalRows = uint64_t{count} * kPositions;
  const std::span<const DraftTokenRun> runs = std::span(logits.runs).first(logits.count);
  if (runs.empty() || runs.front().lanes != count)
    throw std::invalid_argument("a draft's first logits hold every lane");
  uint64_t logitFloats = 0;
  for (size_t run = 0; run < runs.size(); ++run) {
    const DraftTokenRun &r = runs[run];
    if (uint64_t{r.token} + r.tokens > vocabulary_)
      throw std::invalid_argument("a draft's tokens lie in its vocabulary");
    if (r.stride < r.tokens)
      throw std::invalid_argument("a draft's logits rows hold its tokens' columns");
    if (!r.lanes || (run && r.lanes > runs[run - 1].lanes))
      throw std::invalid_argument("a draft's later logits hold no more lanes");
    logitFloats = std::max(logitFloats, r.logits + (uint64_t{r.lanes} * kPositions - 1) * r.stride + r.tokens);
  }
  SelectorBatchParams params{};
  params.lanes = count;
  params.vocabulary = vocabulary_;
  params.shards = shards;
  params.runs = logits.count;
  std::ranges::copy(runs, params.run);
  std::bitset<SPLASH_MAXIMUM_BATCH_WIDTH> taken;
  DraftTreeParams tree{};
  tree.lanes = count;
  tree.softcap = softcap;
  std::ranges::copy(stopTokens_.ids, tree.stop_tokens);
  for (uint32_t lane = 0; lane < count; ++lane) {
    const DraftTreeLane &l = lanes[lane];
    // A tree's rows hold its anchor and every row's path below it, a verify
    // block's rows.
    if (l.depth >= SPLASH_TARGET_VERIFY_ROWS || l.chain > SPLASH_TREE_CHAIN_TOKENS ||
        l.children > SPLASH_TREE_CHILDREN)
      throw std::invalid_argument("invalid draft tree lane");
    if (!std::isfinite(l.calibration.slope) ||
        !std::ranges::all_of(l.calibration.intercepts, [](float value) { return std::isfinite(value); }))
      throw std::invalid_argument("invalid draft tree calibration");
    if (!(l.temperature >= 0.0F && std::isfinite(l.temperature)))
      throw std::invalid_argument("invalid draft tree temperature");
    const uint8_t place = logits.places[lane];
    if (place >= count || taken[place])
      throw std::invalid_argument("a draft's lanes each have a place of their own");
    taken.set(place);
    params.place[lane] = place;
    params.anchor[lane] = tree.anchor[lane] = l.anchor;
    tree.depth[lane] = l.depth;
    tree.chain[lane] = l.chain;
    tree.children[lane] = l.children;
    tree.slope[lane] = l.calibration.slope;
    std::ranges::copy(l.calibration.intercepts, tree.intercept[lane]);
    tree.temperature[lane] = l.temperature;
    tree.noise[lane][0] = static_cast<uint32_t>(l.noise);
    tree.noise[lane][1] = static_cast<uint32_t>(l.noise >> 32);
  }
  // A lane's proposal positions each take a row of the logits and the selector
  // hidden rows; its tree takes a verify block's rows.
  const DraftSelectorWorkspace workspace = DraftSelector::workspace(count * kPositions);
  const uint64_t codebook = uint64_t{vocabulary_} * SPLASH_DRAFT_SELECTOR_RANK * 2;
  const uint64_t treeRows = uint64_t{count} * SPLASH_TARGET_VERIFY_ROWS;
  requireBytes(buffers.logits, logitFloats * sizeof(float), "draft logits");
  requireBytes(buffers.partialIds, workspace.partialIdsBytes, "draft selector partial id");
  requireBytes(buffers.partialValues, workspace.partialValuesBytes, "draft selector partial value");
  requireBytes(buffers.candidates, workspace.candidatesBytes, "draft candidate");
  requireBytes(buffers.unary, workspace.unaryBytes, "draft candidate score");
  requireBytes(buffers.selectorHidden, proposalRows * SPLASH_DRAFT_SELECTOR_RANK * 2, "draft selector hidden");
  requireBytes(codebooks.predecessor, codebook, "draft predecessor codebook");
  requireBytes(codebooks.successor, codebook, "draft successor codebook");
  requireBytes(buffers.chainTokens, uint64_t{count} * SPLASH_TREE_CHAIN_TOKENS * sizeof(uint32_t),
               "draft tree chain token");
  requireBytes(buffers.chainRates,
               uint64_t{count} * SPLASH_TREE_CHAIN_TOKENS * SPLASH_TREE_AGREEMENTS * sizeof(float),
               "draft tree chain rate");
  requireBytes(buffers.treeTokens, treeRows * sizeof(uint32_t), "draft tree token");
  requireBytes(buffers.trees, treeRows * sizeof(TreeRow), "draft tree row");
  requireBytes(buffers.treeScores, treeRows * 2 * sizeof(float), "draft tree score");
  requireBytes(buffers.treeSizes, uint64_t{count} * sizeof(uint32_t), "draft tree size");
  requireBytes(buffers.treeDraws, treeRows * SPLASH_TREE_CHILDREN, "draft tree draw");
  requireBytes(buffers.treeNext, treeRows * SPLASH_DRAFT_CANDIDATES * sizeof(float), "draft tree next");
  requireBytes(buffers.treeCaps, treeRows * sizeof(float), "draft tree cap");
  graph.add("draft_select_top16_sharded",
            {buffers.logits, buffers.partialIds, buffers.partialValues},
            params, {uint64_t{count} * kPositions * shards, 1, 1});
  graph.add("draft_select_edges",
            {buffers.partialIds, buffers.partialValues, buffers.candidates,
             buffers.unary, buffers.selectorHidden, codebooks.predecessor,
             codebooks.successor},
            params, {uint64_t{count} * kPositions, 1, 1},
            {kEdgeThreads, 1, 1});
  // A group's threads take the lattice's rows, one a position and
  // predecessor, before its first thread grows the tree.
  graph.add("draft_select_tree",
            {buffers.candidates, buffers.unary, buffers.partialValues, buffers.chainTokens, buffers.chainRates,
             buffers.treeTokens, buffers.trees, buffers.treeScores, buffers.treeSizes, buffers.treeDraws,
             buffers.treeNext, buffers.treeCaps},
            tree, {count, 1, 1}, {kPositions * SPLASH_DRAFT_CANDIDATES, 1, 1});
}

void DraftSelector::addVerifyRows(metal::CommandGraph &graph, const DraftSelectorBuffers &buffers,
                                  const StepRows &step, float floor) {
  requireStepRows(step);
  if (!(floor >= 0.0F && std::isfinite(floor)))
    throw std::invalid_argument("invalid verify rows floor");
  const VerifyRowsParams params{.lanes = step.lanes, .rows = step.rows, .lane_cap = step.laneCap, .floor = floor};
  // It reads each lane's tree and writes the step's rows, in a thread a row
  // of the lanes' trees.
  const uint64_t treeRows = uint64_t{step.lanes} * SPLASH_TARGET_VERIFY_ROWS;
  requireBytes(buffers.treeTokens, treeRows * sizeof(uint32_t), "draft tree token");
  requireBytes(buffers.trees, treeRows * sizeof(TreeRow), "draft tree row");
  requireBytes(buffers.treeScores, treeRows * 2 * sizeof(float), "draft tree score");
  requireBytes(buffers.treeSizes, uint64_t{step.lanes} * sizeof(uint32_t), "draft tree size");
  requireBytes(buffers.inputTokens, uint64_t{step.rows} * sizeof(uint32_t), "verify input token");
  requireBytes(buffers.treeRows, uint64_t{step.rows} * sizeof(TreeRow), "verify tree row");
  requireBytes(buffers.laneRows, uint64_t{step.lanes} * sizeof(LaneRows), "verify lane rows");
  requireBytes(buffers.verifySources, uint64_t{step.rows} * sizeof(uint32_t), "verify source");
  graph.add("draft_verify_rows",
            {buffers.treeTokens, buffers.trees, buffers.treeScores, buffers.treeSizes, buffers.inputTokens,
             buffers.treeRows, buffers.laneRows, buffers.verifySources},
            params, {1, 1, 1}, {treeRows, 1, 1});
}

void DraftSelector::addChainDraw(metal::CommandGraph &graph, uint32_t vocabulary, metal::MetalBuffer logits,
                                 metal::MetalBuffer tokens, const DraftSelectorBuffers &buffers, uint32_t position,
                                 std::span<const ChainDrawRow> rows) {
  if (!vocabulary || rows.empty() || rows.size() > SPLASH_MAXIMUM_BATCH_WIDTH || position >= kPositions)
    throw std::invalid_argument("invalid chain draw");
  ChainDrawParams params{};
  params.vocabulary = vocabulary;
  params.rows = static_cast<uint32_t>(rows.size());
  params.position = position;
  uint32_t lanes = 0;
  bool samples = false;
  for (uint32_t row = 0; row < rows.size(); ++row) {
    const ChainDrawRow &r = rows[row];
    if (r.lane >= SPLASH_MAXIMUM_BATCH_WIDTH)
      throw std::invalid_argument("invalid chain draw lane");
    params.lane[row] = r.lane;
    lanes = std::max(lanes, r.lane + 1);
    if (!r.samples)
      continue;
    if (!(r.temperature > 0.0F && std::isfinite(r.temperature)) || !(r.topP > 0.0F && r.topP <= 1.0F) ||
        !(r.minP >= 0.0F && r.minP < 1.0F) || !(r.uniform >= 0.0F && r.uniform < 1.0F))
      throw std::invalid_argument("invalid chain draw policy");
    params.samples[row] = 1;
    samples = true;
    params.temperature[row] = r.temperature;
    params.top_k[row] = r.topK;
    params.top_p[row] = r.topP;
    params.min_p[row] = r.minP;
    params.uniform[row] = r.uniform;
  }
  if (!samples)
    return;
  const uint64_t treeRows = uint64_t{lanes} * SPLASH_TARGET_VERIFY_ROWS;
  requireBytes(logits, uint64_t{params.rows} * vocabulary * sizeof(float), "chain draw logits");
  requireBytes(tokens, uint64_t{params.rows} * sizeof(uint32_t), "chain draw token");
  requireBytes(buffers.candidates, uint64_t{lanes} * kPositions * SPLASH_DRAFT_CANDIDATES * sizeof(uint32_t),
               "draft candidate");
  requireBytes(buffers.treeNext, treeRows * SPLASH_DRAFT_CANDIDATES * sizeof(float), "draft tree next");
  requireBytes(buffers.treeDraws, treeRows * SPLASH_TREE_CHILDREN, "draft tree draw");
  const uint64_t partials = uint64_t{params.rows} * SPLASH_CHAIN_DRAW_SHARDS * SPLASH_DRAFT_CANDIDATES;
  requireBytes(buffers.partialIds, partials * sizeof(uint32_t), "chain draw partial id");
  requireBytes(buffers.partialValues, partials * sizeof(float), "chain draw partial value");
  graph.add("draft_chain_top16_sharded", {std::move(logits), buffers.partialIds, buffers.partialValues}, params,
            {uint64_t{params.rows} * SPLASH_CHAIN_DRAW_SHARDS, 1, 1}, {256, 1, 1});
  graph.add("draft_chain_draw",
            {buffers.partialIds, buffers.partialValues, std::move(tokens), buffers.candidates, buffers.treeNext,
             buffers.treeDraws},
            params, {params.rows, 1, 1}, {32, 1, 1});
}

} // namespace splash::ops
