#include "ops/TokenAttention.hpp"

#include "ops/AttentionPlanning.hpp"
#include "ops/BufferExtent.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace splash::ops {
namespace {

constexpr uint32_t kDimension = TokenAttentionShape::kHeadDimension;
constexpr metal::DispatchSize kThreads{TOKEN_ATTENTION_THREADS, 1, 1};

// Of a row that sees `tokens` tokens.
uint32_t partsOf(uint32_t tokens) { return (tokens + TOKEN_ATTENTION_PART_TOKENS - 1) / TOKEN_ATTENTION_PART_TOKENS; }

void requireShape(TokenAttentionShape shape, kv::Layout layout) {
  if (!TokenAttention::compiles(shape, layout)) throw std::invalid_argument("no token attention kernel for the shape");
}

std::string kernel(const char *name, kv::Layout layout) {
  return "token_attention_" + std::string(name) + "_" + kernelFormat(layout);
}
std::string commitKernel(kv::Layout layout) { return kernel("commit", layout); }

} // namespace

bool TokenAttention::compiles(TokenAttentionShape shape, kv::Layout layout) noexcept {
  return layout.valid() && (kv::formatBit(layout.format) & kv::kElementFormats) && layout.kvHeads == 1 &&
         layout.headDimension == kDimension && layout.reads == kv::Reads::SelectedTokens &&
         shape.queryHeads == TOKEN_ATTENTION_QUERY_HEADS && shape.selected &&
         partsOf(shape.selected) <= TOKEN_ATTENTION_PARTS;
}

AttentionWorkspace TokenAttention::stepWorkspace(TokenAttentionShape shape, uint32_t rows) noexcept {
  return attentionWorkspace(uint64_t{rows} * partsOf(shape.selected) * shape.queryHeads, kDimension);
}

void TokenAttention::addStore(metal::CommandGraph &graph, const metal::MetalBuffer &packed, SplashKvLayer layer,
                              const LaneTable &pageTables, std::span<const kv::ChunkedPrefillParams> sequences,
                              const AttentionRows &rows, TokenAttentionShape shape, kv::Layout layout) {
  requireShape(shape, layout);
  const CommandRows command = commandRows(sequences, layout);
  requireRows(rows, command, sequences.size());
  requirePageTables(pageTables, sequences);
  requireBytes(packed, uint64_t{rows.rows} * shape.packedWidth() * sizeof(uint16_t), "attention packed");
  graph.add(kernel("store", layout), {packed, rows.layout}, everyRow(sequences, command, rows, layer),
            {command.mostRows, sequences.size(), 1}, kThreads);
  graph.addresses(pageTables, true);
}

PreparedInput TokenAttention::add(metal::CommandGraph &graph, const TokenAttentionBuffers &buffers, SplashKvLayer layer,
                                  const LaneTable &pageTables, std::span<const kv::ChunkedPrefillParams> sequences,
                                  const AttentionRows &rows, TokenAttentionShape shape, kv::Layout layout,
                                  StepKind step, MatmulLanes lanes) {
  requireShape(shape, layout);
  const CommandRows command = commandRows(sequences, layout);
  requireRows(rows, command, sequences.size());
  requirePageTables(pageTables, sequences);
  const bool decode = step == StepKind::Decode, table = buffers.input != LinearInput::Plain;
  if (decode ? !rows.tree || command.mostRows > SPLASH_LONGEST_VERIFY_ROWS : table)
    throw std::invalid_argument("invalid token attention rows");
  requireBytes(buffers.packed, uint64_t{rows.rows} * shape.packedWidth() * sizeof(uint16_t), "attention packed");
  requireBytes(buffers.hidden, uint64_t{rows.rows} * shape.outputWidth() * sizeof(uint16_t), "attention hidden");
  TokenAttentionParams params{.kv = layer,
                              .selected = shape.selected,
                              .parts = partsOf(shape.selected),
                              .writes_table = table ? 1U : 0U,
                              .first_position = {}};
  uint32_t most = 0;
  for (size_t s = 0; s < sequences.size(); ++s) {
    params.first_position[s] = sequences[s].committed_tokens;
    most = std::max(most, sequences[s].committed_tokens + sequences[s].chunk_tokens);
  }
  if (most > shape.selected)
    requireBytes(buffers.positions, uint64_t{rows.rows} * shape.selected * sizeof(uint32_t), "attention positions");
  // Rows without a list read none.
  const metal::MetalBuffer &positions = most > shape.selected ? buffers.positions : rows.layout;
  if (!decode) {
    graph.add(kernel("rows", layout) + (lanes == MatmulLanes::Pairs ? "_pairs" : ""),
              {buffers.packed, positions, rows.layout, buffers.hidden}, params, {command.mostRows, sequences.size(), 1},
              kThreads);
    graph.addresses(pageTables);
    return {};
  }
  const AttentionWorkspace workspace = stepWorkspace(shape, rows.rows);
  requireBytes(buffers.partials, workspace.partialsBytes, "attention partials");
  requireBytes(buffers.statistics, workspace.statisticsBytes, "attention statistics");
  if (table) requireTableScratch(buffers.scratch, buffers.input, shape.outputWidth(), rows.rows);
  graph.add(kernel("split", layout),
            {buffers.packed, positions, rows.layout, rows.tree, buffers.partials, buffers.statistics}, params,
            {partsOf(std::min(most, shape.selected)), command.mostRows, sequences.size()}, kThreads);
  graph.addresses(pageTables);
  graph.add("token_attention_reduce",
            {buffers.partials, buffers.statistics, rows.layout, rows.tree, buffers.hidden,
             table ? buffers.scratch.input : buffers.hidden, table ? buffers.scratch.sums : buffers.hidden},
            params, {command.mostRows, sequences.size(), 1}, kThreads);
  return table ? PreparedInput{buffers.hidden, buffers.input} : PreparedInput{};
}

void TokenAttention::addPathCommit(metal::CommandGraph &graph, kv::Layout layout, uint32_t regions,
                                   uint32_t extentPages, const LaneTable &pageTables,
                                   std::span<const uint32_t> committed, uint32_t laneRows,
                                   const metal::MetalBuffer &paths) {
  addKvPathCommit(graph, commitKernel, layout, regions, extentPages, pageTables, committed, laneRows, paths);
}

} // namespace splash::ops
