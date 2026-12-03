#include "ops/DraftSelector.hpp"

#include "metal/abi/DraftBridge.h"
#include "metal/abi/Sampling.h"
#include "ops/BufferExtent.hpp"
#include "ops/KernelCalibration.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace splash::ops {
namespace {

constexpr uint32_t kMostShards = SPLASH_DRAFT_SAMPLING_MOST_SHARDS;
constexpr uint32_t kPositions = SPLASH_DRAFT_PROPOSAL_TOKENS;
// Each position's group scores its 16 x 16 edge table eight edges per
// simdgroup task; eight simdgroups balance the seven-group B1 dispatch
// against the 28 groups of B4 (wider groups speed up B1 and slow down B4).
constexpr uint32_t kEdgeThreads = 256;
// A sender's message takes one thread of a 128-thread group per value of
// its SPLASH_DRAFT_BRIDGE_RANK (512): four values a thread.
constexpr uint32_t kSenderThreads = 128;

} // namespace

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
                        const DraftEdges &edges, DraftVocabulary vocabulary, uint32_t stride,
                        std::span<const DraftTreeLane> lanes, uint32_t shards, float softcap) const {
  if (lanes.empty() || lanes.size() > SPLASH_MAXIMUM_BATCH_WIDTH)
    throw std::invalid_argument("invalid draft selector batch");
  if (shards < 2 || shards > kMostShards || (shards & (shards - 1)))
    throw std::invalid_argument("a draft selector's rows take a power of two of shards, 2 to its most");
  if (!(softcap >= 0.0F && std::isfinite(softcap)))
    throw std::invalid_argument("invalid draft selector softcap");
  if (vocabulary.leading > vocabulary.trailing || vocabulary.trailing > vocabulary_ || !vocabulary.columns(vocabulary_))
    throw std::invalid_argument("a draft's tokens lie in its vocabulary");
  const uint32_t count = static_cast<uint32_t>(lanes.size());
  const uint32_t columns = vocabulary.columns(vocabulary_);
  if (stride < columns)
    throw std::invalid_argument("a draft's logits rows hold its tokens' columns");
  SelectorBatchParams params{};
  params.lanes = count;
  params.vocabulary = vocabulary_;
  params.columns = columns;
  params.stride = stride;
  params.leading = vocabulary.leading;
  params.trailing = vocabulary.trailing;
  params.shards = shards;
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
  // A lane's proposal positions take rows 1-7 of its eight query rows of the
  // logits and the selector hidden rows; its tree takes a verify block's rows.
  const DraftSelectorWorkspace workspace = DraftSelector::workspace(count * kPositions);
  const uint64_t queryRows = uint64_t{count} * SPLASH_DRAFT_QUERY_ROWS;
  const uint64_t treeRows = uint64_t{count} * SPLASH_TARGET_VERIFY_ROWS;
  requireBytes(buffers.logits, queryRows * stride * sizeof(float), "draft logits");
  requireBytes(buffers.partialIds, workspace.partialIdsBytes, "draft selector partial id");
  requireBytes(buffers.partialValues, workspace.partialValuesBytes, "draft selector partial value");
  requireBytes(buffers.candidates, workspace.candidatesBytes, "draft candidate");
  requireBytes(buffers.unary, workspace.unaryBytes, "draft candidate score");
  if (const auto *codebooks = std::get_if<DraftCodebooks>(&edges)) {
    const uint64_t codebook = uint64_t{vocabulary_} * SPLASH_DRAFT_SELECTOR_RANK * 2;
    requireBytes(buffers.selectorHidden, queryRows * SPLASH_DRAFT_SELECTOR_RANK * 2, "draft selector hidden");
    requireBytes(codebooks->predecessor, codebook, "draft predecessor codebook");
    requireBytes(codebooks->successor, codebook, "draft successor codebook");
  } else {
    requireSenderEdges(std::get<DraftSenderEdges>(edges), count);
  }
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
  if (const auto *codebooks = std::get_if<DraftCodebooks>(&edges)) {
    graph.add("draft_select_edges",
              {buffers.partialIds, buffers.partialValues, buffers.candidates, buffers.unary, buffers.selectorHidden,
               codebooks->predecessor, codebooks->successor},
              params, {uint64_t{count} * kPositions, 1, 1}, {kEdgeThreads, 1, 1});
  } else {
    addSenderEdges(graph, buffers, std::get<DraftSenderEdges>(edges), params);
  }
  // A group's threads take the lattice's rows, one a position and
  // predecessor, before its first thread grows the tree.
  graph.add("draft_select_tree",
            {buffers.candidates, buffers.unary, buffers.partialValues, buffers.chainTokens, buffers.chainRates,
             buffers.treeTokens, buffers.trees, buffers.treeScores, buffers.treeSizes, buffers.treeDraws,
             buffers.treeNext, buffers.treeCaps},
            tree, {count, 1, 1}, {kPositions * SPLASH_DRAFT_CANDIDATES, 1, 1});
}

void DraftSelector::requireSenderEdges(const DraftSenderEdges &edges, uint32_t lanes) const {
  if (!edges.linear || !edges.hidden)
    throw std::invalid_argument("invalid draft sender edges");
  constexpr uint64_t code = SPLASH_DRAFT_BRIDGE_CODE, rank = SPLASH_DRAFT_BRIDGE_RANK;
  const uint64_t queryRows = uint64_t{lanes} * SPLASH_DRAFT_QUERY_ROWS;
  // Each block row has room for its candidates' senders; an anchor row's
  // are never written nor read.
  const uint64_t senders = queryRows * SPLASH_DRAFT_CANDIDATES;
  const uint64_t hidden = edges.hidden;
  requireBytes(edges.raw, queryRows * hidden * 2, "draft bridge raw");
  requireBytes(edges.output, queryRows * hidden * 2, "draft bridge output");
  requireBytes(edges.rms, queryRows * sizeof(float), "draft bridge rms");
  requireBytes(edges.packed, queryRows * 3 * rank * 2, "draft bridge packed code");
  requireBytes(edges.message, queryRows * rank * 2, "draft bridge message");
  requireBytes(edges.codebook, uint64_t{vocabulary_} * code * 2, "draft bridge codebook");
  requireBytes(edges.gateBias, rank * 2, "draft bridge gate bias");
  requireBytes(edges.senderTable, uint64_t{vocabulary_} * rank * 2, "draft sender table");
  requireBytes(edges.senderCodes, senders * code * 2, "draft sender code");
  requireBytes(edges.senderValues, senders * 2 * rank * 2, "draft sender value");
  requireBytes(edges.senderMessages, senders * rank * 2, "draft sender message");
  requireBytes(edges.senderWritten, senders * hidden * 2, "draft sender write");
}

void DraftSelector::addSenderEdges(metal::CommandGraph &graph, const DraftSelectorBuffers &buffers,
                                   const DraftSenderEdges &edges, const SelectorBatchParams &params) const {
  const uint64_t senders = uint64_t{params.lanes} * SPLASH_DRAFT_QUERY_ROWS * SPLASH_DRAFT_CANDIDATES;
  const DraftSenderParams sender{.lanes = params.lanes, .hidden = edges.hidden, .vocabulary = vocabulary_};
  const uint64_t rows = uint64_t{params.lanes} * kPositions;
  graph.add("draft_select_senders",
            {buffers.partialIds, buffers.partialValues, buffers.candidates, buffers.unary, edges.codebook,
             edges.senderCodes},
            params, {rows, 1, 1}, {kEdgeThreads, 1, 1});
  const auto project = [&](const metal::MetalBuffer &input, const Projection &projection,
                           const metal::MetalBuffer &output) {
    edges.linear->add(graph, {.input = input, .output = output, .scratch = edges.scratch}, projection,
                      edges.linear->plan(projection, static_cast<uint32_t>(senders)));
  };
  project(edges.senderCodes, edges.sender, edges.senderValues);
  graph.add("draft_sender_messages", {edges.senderValues, edges.packed, edges.gateBias, edges.senderMessages},
            sender, {rows * SPLASH_DRAFT_CANDIDATES, 1, 1}, {kSenderThreads, 1, 1});
  project(edges.senderMessages, edges.write, edges.senderWritten);
  graph.add("draft_sender_edges",
            {buffers.candidates, buffers.unary, buffers.partialValues, edges.senderMessages, edges.senderWritten,
             edges.raw, edges.output, edges.rms, edges.message, edges.senderTable},
            sender, {rows, 1, 1}, {SPLASH_DRAFT_CANDIDATES * SPLASH_DRAFT_CANDIDATES, 1, 1});
}

void DraftSelector::addVerifyRows(metal::CommandGraph &graph, const DraftSelectorBuffers &buffers,
                                  const StepRows &step, float floor) {
  requireStepRows(step);
  if (!(floor >= 0.0F && std::isfinite(floor)))
    throw std::invalid_argument("invalid verify rows floor");
  const VerifyRowsParams params{.lanes = step.lanes, .rows = step.rows, .lane_cap = step.laneCap, .floor = floor};
  // It reads each lane's tree and writes the step's rows.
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
            params, {1, 1, 1}, {SPLASH_VERIFY_ROWS_THREADS, 1, 1});
}

} // namespace splash::ops
