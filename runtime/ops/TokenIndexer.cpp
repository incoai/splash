#include "ops/TokenIndexer.hpp"

#include "ops/AttentionPlanning.hpp"
#include "ops/BufferExtent.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace splash::ops {
namespace {

constexpr uint32_t kDimension = TOKEN_INDEXER_DIMENSION;

uint32_t endOf(const kv::ChunkedPrefillParams &sequence) { return sequence.committed_tokens + sequence.chunk_tokens; }
uint32_t mostRows(std::span<const kv::ChunkedPrefillParams> sequences) {
  return commandRows(sequences, {.kvHeads = 1}).mostRows;
}

// Checks what every kernel of a step reads of its sequences.
TokenIndexerParams indexerParams(const TokenIndex &index, std::span<const kv::ChunkedPrefillParams> sequences,
                                 const AttentionRows &layout, TokenIndexerShape shape) {
  if (!shape.hidden || shape.heads != TOKEN_INDEXER_HEADS || !shape.selected)
    throw std::invalid_argument("no token indexer kernel for the shape");
  requireRows(layout, commandRows(sequences, {.kvHeads = 1}), sequences.size());
  requirePageTables(index.tables, sequences);
  TokenIndexerParams params{.hidden = shape.hidden,
                            .selected = shape.selected,
                            .selects = TokenIndexer::selects(sequences, shape) ? 1U : 0U,
                            .index_offset = index.offset,
                            .trees = layout.tree ? 1U : 0U,
                            .bounded = 0,
                            .bounding = 0,
                            .first_position = {}};
  for (size_t s = 0; s < sequences.size(); ++s) params.first_position[s] = sequences[s].committed_tokens;
  return params;
}

void requireProjected(const TokenIndexerRows &rows, const AttentionRows &layout) {
  const uint64_t values = TokenIndexer::projectedRows(layout.rows) * TOKEN_INDEXER_PROJECTED;
  requireBytes(rows.projected, values * sizeof(float), "indexer projection");
}

} // namespace

bool TokenIndexer::selects(std::span<const kv::ChunkedPrefillParams> sequences, TokenIndexerShape shape) noexcept {
  return std::ranges::any_of(sequences, [&](const auto &sequence) { return endOf(sequence) > shape.selected; });
}

void TokenIndexer::addProject(metal::CommandGraph &graph, const metal::MetalBuffer &input,
                              const TokenIndexerWeights &weights, const TokenIndexerRows &rows,
                              const TokenIndex &index, std::span<const kv::ChunkedPrefillParams> sequences,
                              const AttentionRows &layout, TokenIndexerShape shape, FloatPlan plan) {
  const TokenIndexerParams params = indexerParams(index, sequences, layout, shape);
  const uint32_t queryWidth = shape.heads * kDimension;
  if (weights.query.outputSize != queryWidth || weights.key.outputSize != kDimension ||
      weights.query.inputSize != shape.hidden || weights.key.inputSize != shape.hidden ||
      weights.headWeights.formatId != QuantizedSegment::kFloat32)
    throw std::invalid_argument("token indexer weights are of another shape");
  requireBytes(weights.headWeights.plane0, uint64_t{shape.heads} * shape.hidden * sizeof(float), "indexer head weight");
  requireProjected(rows, layout);
  if (params.selects) {
    Normalization::addLayer(graph, input, weights.queryNorm, rows.normalized, shape.hidden, layout.rows,
                            TOKEN_INDEXER_EPSILON, FloatOutput::BFloat16, FloatOutput::BFloat16);
    addGgufFloat(graph, rows.normalized, weights.query, rows.queries, layout.rows, queryWidth, 0,
                 FloatOutput::Float32, plan);
  }
  addGgufFloat(graph, input, weights.key, rows.projected, layout.rows, TOKEN_INDEXER_PROJECTED, 0,
               FloatOutput::Float32, plan);
  graph.add("token_index_project",
            {input, weights.headWeights.plane0, weights.keyNorm.weight, weights.keyNorm.bias,
             params.selects ? rows.queries : input, rows.projected, layout.layout},
            params, {mostRows(sequences), sequences.size(), 1}, {kDimension, 1, 1});
  graph.addresses(index.tables, true);
}

void TokenIndexer::addSelect(metal::CommandGraph &graph, const TokenIndexerRows &rows, const TokenIndex &index,
                             const metal::MetalBuffer &positions, std::span<const kv::ChunkedPrefillParams> sequences,
                             const AttentionRows &layout, TokenIndexerShape shape) {
  if (!selects(sequences, shape)) return;
  TokenIndexerParams params = indexerParams(index, sequences, layout, shape);
  requireProjected(rows, layout);
  requireBytes(rows.scores, uint64_t{layout.rows} * sizeof(TokenIndexScores), "indexer score");
  requireBytes(positions, uint64_t{layout.rows} * shape.selected * sizeof(uint32_t), "indexer positions");
  const uint32_t end = endOf(*std::ranges::max_element(sequences, {}, endOf)), pages = kv::pagesOf(end);
  if (end >> TOKEN_INDEXER_SLOT_BITS) throw std::invalid_argument("too many tokens for the token indexer");
  params.bounded = end > TOKEN_INDEXER_DENSE_TOKENS;
  // As many as the sample holds of the selected tokens and six deviations of that count more: a row that lists fewer
  // than it selects makes all its scores again.
  const double expected = double(shape.selected) / kv::kPageTokens;
  params.bounding = static_cast<uint32_t>(std::ceil(expected + 6 * std::sqrt(expected)));
  const auto count = static_cast<uint32_t>(sequences.size()), most = mostRows(sequences);
  const metal::DispatchSize rowGrid{most, count, 1}, selectThreads{TOKEN_INDEXER_SELECT_THREADS, 1, 1};
  const metal::MetalBuffer &tree = layout.tree ? layout.tree : layout.layout;
  const auto addTiles = [&](const char *kernel, metal::BufferList buffers, uint32_t steps) {
    // Enough threadgroups for the largest GPU, then of eight steps each.
    const uint32_t rowGroups = (most - 1) / TOKEN_INDEXER_GROUP_ROWS + 1;
    graph.add(kernel, std::move(buffers), params,
              {std::min(steps, std::max(256 / (rowGroups * count), steps / 8 + 1)), rowGroups, count},
              {TOKEN_INDEXER_SCORE_THREADS, 1, 1});
    graph.addresses(index.tables);
  };
  if (params.bounded) {
    addTiles("token_index_sample", {rows.projected, layout.layout, rows.scores}, kv::pagesOf(pages));
    graph.add("token_index_bound", {layout.layout, rows.scores}, params, rowGrid, selectThreads);
    addTiles("token_index_shortlist", {rows.projected, layout.layout, tree, rows.scores}, pages);
    graph.alternate("token_index_score");
  } else {
    addTiles("token_index_score", {rows.projected, layout.layout, rows.scores}, pages);
  }
  graph.add("token_index_select", {rows.projected, layout.layout, tree, rows.scores, positions}, params, rowGrid,
            selectThreads);
  graph.addresses(index.tables);
}

void TokenIndexer::addCommit(metal::CommandGraph &graph, const LaneTable &indexTables, uint32_t indexLayerBytes,
                             uint32_t layers, std::span<const uint32_t> committed, const metal::MetalBuffer &paths) {
  const auto lanes = static_cast<uint32_t>(committed.size());
  if (!layers || !lanes || lanes > SPLASH_MAXIMUM_BATCH_WIDTH)
    throw std::invalid_argument("invalid token index commit");
  requireBytes(paths, uint64_t{lanes} * sizeof(uint32_t), "indexer accepted paths");
  TokenIndexCommitParams params{.index_layer_bytes = indexLayerBytes, .first_position = {}};
  std::ranges::copy(committed, std::begin(params.first_position));
  requireLaneTable(indexTables, lanes, {{0, "indexer index table"}});
  graph.add("token_index_commit", {paths}, params, {layers, lanes, 1}, {kDimension, 1, 1});
  graph.addresses(indexTables, true);
}

} // namespace splash::ops
