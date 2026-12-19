#include "ops/RelativeAttention.hpp"

#include "Bfloat16.hpp"
#include "ops/AttentionPlanning.hpp"
#include "ops/BufferExtent.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace splash::ops {

namespace {

constexpr uint32_t kStates = SPLASH_RELATIVE_ATTENTION_STATES;
static_assert(SPLASH_RELATIVE_ATTENTION_PARTS(kNarrowLaneRows) == 1, "a lane of the narrow cap's rows is one part");
// The grid's threads: a simdgroup per 32 of a head's dimensions.
constexpr metal::DispatchSize kPartThreads{RelativeAttention::kHeadDimension, 1, 1};
constexpr uint32_t kStepPages = SPLASH_RELATIVE_ATTENTION_STEP_PAGES;

void requireLayout(kv::Layout layout) {
  if (!RelativeAttention::stores(layout)) throw std::invalid_argument("no relative attention kernel for layout");
}

// A layout's KV path commit kernel.
std::string commitKernel(kv::Layout layout) { return "relative_attention_" + kernelFormat(layout) + "_commit"; }

} // namespace

AttentionWorkspace RelativeAttentionPlan::workspace() const noexcept {
  uint64_t slots = 0;
  for (const Dispatch &dispatch : dispatches()) slots = std::max<uint64_t>(slots, dispatch.slots);
  return attentionWorkspace(slots * SPLASH_RELATIVE_ATTENTION_PART_ROWS, RelativeAttention::kHeadDimension);
}

bool RelativeAttention::stores(kv::Layout layout) noexcept {
  return layout.valid() && (kv::formatBit(layout.format) & (kv::kElementFormats | kv::kRotatedFormats)) &&
         layout.kvHeads == kKvHeads &&
         layout.headDimension == kHeadDimension &&
         layout.reads == kv::Reads::EveryPage && !layout.valuesTokenMajor && !layout.indexDimension;
}

bool RelativeAttention::writeBiasTable(std::span<const float> bias, std::span<uint16_t> table) {
  constexpr uint32_t kExtent = SPLASH_RELATIVE_ATTENTION_EXTENT;
  if (bias.size() != uint64_t{kExtent} * kStates || table.size() != kBiasTableValues)
    throw std::invalid_argument("a relative bias table holds a row of states a distance");
  std::ranges::fill(table, uint16_t{0});
  bool low = false;
  for (uint32_t distance = 0; distance < kExtent; ++distance)
    for (uint32_t state = 0; state < kStates; ++state) {
      const float value = bias[distance * kStates + state];
      if (!std::isfinite(value)) throw std::invalid_argument("a relative bias is not finite");
      const uint16_t high = roundBfloat16(value), rest = roundBfloat16(value - widenBfloat16(high));
      const uint64_t entry = uint64_t{SPLASH_RELATIVE_ATTENTION_TABLE_TOP - distance} * kStates + state;
      table[entry] = high;
      table[uint64_t{SPLASH_RELATIVE_ATTENTION_TABLE_ROWS} * kStates + entry] = rest;
      low |= widenBfloat16(rest) != 0.0f;
    }
  return low;
}

AttentionWorkspace RelativeAttention::sequenceWorkspace(kv::Layout layout) {
  requireLayout(layout);
  return attentionWorkspace(uint64_t{kKvHeads} * SPLASH_RELATIVE_ATTENTION_PARTS(SPLASH_PREFILL_TOKEN_BUDGET) *
                                SPLASH_RELATIVE_ATTENTION_PART_ROWS,
                            kHeadDimension);
}

AttentionWorkspace RelativeAttention::stepWorkspace(kv::Layout layout, uint32_t lanes) {
  requireLayout(layout);
  const uint64_t slots =
      std::min<uint64_t>(uint64_t{lanes} * kKvHeads * SPLASH_RELATIVE_ATTENTION_SPLITS, kDispatchSlots);
  return attentionWorkspace(slots * SPLASH_RELATIVE_ATTENTION_PART_ROWS, kHeadDimension);
}

RelativeAttentionPlan RelativeAttention::plan(std::span<const kv::ChunkedPrefillParams> sequences, kv::Layout layout,
                                              const AttentionCalibration &calibration, Int8Activations int8Activations,
                                              AttentionWorkspace capacity, RelativeAttentionVariant variant,
                                              StepKind step, std::optional<uint32_t> splits) {
  requireLayout(layout);
  static_cast<void>(commandRows(sequences, layout));
  if (variant.windowTokens && variant.windowTokens != kWindowTokens)
    throw std::invalid_argument("no relative attention kernel for the variant: a full layer attends its whole "
                                "history, a sliding layer its window");
  if (splits && (!*splits || *splits > SPLASH_RELATIVE_ATTENTION_SPLITS))
    throw std::invalid_argument("relative attention takes 1 to 32 splits");
  const bool decode = step == StepKind::Decode;
  // A decode step's lanes share the step's lane cap, and so their parts.
  if (decode)
    for (const kv::ChunkedPrefillParams &chunk : sequences)
      if (chunk.chunk_tokens != sequences.front().chunk_tokens || chunk.chunk_tokens > SPLASH_TARGET_VERIFY_ROWS)
        throw std::invalid_argument("a decode step's lanes share a lane cap of at most a verify block's rows");
  RelativeAttentionPlan plan(layout, step);
  const AttentionWorkspace slot = attentionWorkspace(SPLASH_RELATIVE_ATTENTION_PART_ROWS, kHeadDimension);
  const uint64_t slots = std::min({capacity.partialsBytes / slot.partialsBytes,
                                   capacity.statisticsBytes / slot.statisticsBytes, uint64_t{kDispatchSlots}});
  std::vector<uint64_t> pages;
  for (const kv::ChunkedPrefillParams &chunk : sequences) {
    pages.push_back(readPages(uint64_t{chunk.committed_tokens} + chunk.chunk_tokens, variant.windowTokens));
    plan.sequences_[plan.sequenceCount_++] = {chunk.chunk_tokens, chunk.committed_tokens, splits.value_or(1)};
  }
  const uint32_t int8FromPages = int8Activations == Int8Activations::On && layout.format == kv::Format::Int8
                                     ? calibration.int8QueriesFromPages
                                     : kNever;
  // relative_attention.metal compiles INT8 queries in the quads layout alone.
  if (int8FromPages != kNever && calibration.matmulLanes != MatmulLanes::Quads)
    throw std::invalid_argument("no relative attention kernel scores INT8 queries in this family's matmul lanes");
  if (!decode && !splits)
    plan.passPages_ = calibration.chunkPassBytes /
                      (kv::kPageTokens * (layout.dataBytesPerTokenHead() + layout.valueBytesPerTokenHead()));
  // The pages every part of the sequences reads, of which each takes its share
  // of the GPU (chunkSplits): a prompt chunk's sequences', or a step's lanes'.
  uint64_t work = 0, reads = 0;
  for (uint32_t s = 0; s < plan.sequenceCount_; ++s) work += pages[s] * kKvHeads * plan.parts(plan.sequences_[s]);
  for (uint32_t s = 0; s < plan.sequenceCount_; ++s) {
    RelativeAttentionPlan::Sequence &sequence = plan.sequences_[s];
    if (!splits) {
      const ChunkPartCosts &part = calibration.relativePart;
      const uint32_t groups = kKvHeads * plan.parts(sequence);
      // As many as the workspace holds the partials of, each of a step's pages
      // at least.
      const auto most = static_cast<uint32_t>(std::clamp<uint64_t>(
          std::min<uint64_t>(slots / groups, (pages[s] + kStepPages - 1) / kStepPages), 1,
          SPLASH_RELATIVE_ATTENTION_SPLITS));
      const ChunkRuns runs = chunkRuns(part, calibration.cores, kHeadDimension, groups, pages[s], plan.passPages_);
      // Each part's last split combines it, where a dense chunk's sequences take
      // a reduce each: chunkSplits counts one for a sequence's parts, or for as
      // many of all the sequences' as the GPU has cores.
      const uint64_t combined = std::max<uint64_t>(
          groups, std::min<uint64_t>((work + pages[s] - 1) / pages[s], calibration.cores));
      // A sequence that reads its history in passes takes one split of it.
      sequence.passes = runs.passes;
      sequence.splits = runs.passes > 1 ? 1
                                        : chunkSplits(part, calibration.cores, kHeadDimension, combined, pages[s], work,
                                                      runs.fewestSplits, most);
    }
    sequence.splits = static_cast<uint32_t>(std::min<uint64_t>(sequence.splits, pages[s]));
    reads = std::max(reads, (pages[s] + sequence.splits - 1) / sequence.splits);
  }
  const auto kernel = [&](bool int8Queries) {
    return "relative_attention_" + (int8Queries ? std::string("q8q") : kernelFormat(layout)) +
           (calibration.matmulLanes == MatmulLanes::Pairs ? "_pairs" : "") + (decode ? "_lanes" : "") +
           (variant.windowTokens ? "_w" + std::to_string(variant.windowTokens) : "");
  };
  plan.pipeline_ = kernel(reads >= int8FromPages);
  if (int8FromPages != kNever) plan.alternate_ = kernel(reads < int8FromPages);
  for (uint32_t s = 0; s < plan.sequenceCount_; ++s) {
    const uint32_t threadgroups = plan.threadgroups(plan.sequences_[s]);
    if (threadgroups > slots) throw std::invalid_argument("the attention workspace holds no sequence's splits");
    // A sequence that does not fit the last dispatch starts the next.
    if (!plan.dispatchCount_ || plan.dispatches_[plan.dispatchCount_ - 1].slots + threadgroups > slots)
      plan.dispatches_[plan.dispatchCount_++] = {.first = s};
    RelativeAttentionPlan::Dispatch &dispatch = plan.dispatches_[plan.dispatchCount_ - 1];
    ++dispatch.sequences;
    dispatch.slots += threadgroups;
  }
  return plan;
}

void RelativeAttention::addStore(metal::CommandGraph &graph, const RelativeAttentionRows &layerRows,
                                 SplashKvLayer layer, const LaneTable &pageTables,
                                 std::span<const kv::ChunkedPrefillParams> sequences, const AttentionRows &rows,
                                 kv::Layout layout) {
  requireLayout(layout);
  const CommandRows command = commandRows(sequences, layout);
  requirePageTables(pageTables, sequences);
  requireRows(rows, command, sequences.size());
  const uint64_t kvBytes = uint64_t{rows.rows} * kKvHeads * kHeadDimension * 2;
  requireBytes(layerRows.keys, kvBytes, "attention keys");
  requireBytes(layerRows.values, kvBytes, "attention values");
  kv::AttentionParams params{.sequences = static_cast<uint32_t>(sequences.size()),
                             .first_sequence = 0,
                             .rows = rows.rows,
                             .tiles = 0,
                             .trees = 0,
                             .last_rows = 0,
                             .kv = layer,
                             .sequence = {},
                             .tile_sequence = {}};
  for (size_t s = 0; s < sequences.size(); ++s) params.sequence[s] = sequenceRows(sequences[s], command, s, 0);
  graph.add("relative_attention_" + kernelFormat(layout) + "_store", {layerRows.keys, layerRows.values, rows.layout},
            params, {kKvHeads, (command.mostRows + kv::kPageTokens - 1) / kv::kPageTokens, sequences.size()},
            {2 * kHeadDimension, 1, 1});
  graph.addresses(pageTables);
}

PreparedInput RelativeAttention::addAttention(metal::CommandGraph &graph, const RelativeAttentionPlan &plan,
                                              const RelativeAttentionRows &layerRows,
                                              const RelativeAttentionWeights &weights,
                                              const RelativeAttentionWorkspace &workspace,
                                              std::span<const kv::ChunkedPrefillParams> sequences,
                                              const LaneTable &pageTables, std::span<const AttentionHistory> histories,
                                              const AttentionRows &rows, const AttentionOutputRows &output) {
  // No target attends a chunk's last rows alone through it (QwenTarget's
  // paged attention does).
  if (output.output != AttentionOutput::Every)
    throw std::invalid_argument("relative attention writes every row, not each sequence's last row alone");
  const bool decode = plan.step == StepKind::Decode, table = output.input != LinearInput::Plain;
  const CommandRows command = commandRows(sequences, plan.layout);
  const std::span<const RelativeAttentionPlan::Sequence> planned = plan.sequences();
  if (planned.size() != sequences.size() || histories.size() != sequences.size())
    throw std::invalid_argument("attention sequences do not match the plan");
  for (size_t s = 0; s < sequences.size(); ++s) {
    if (sequences[s].chunk_tokens != planned[s].rows || sequences[s].committed_tokens != planned[s].historyTokens)
      throw std::invalid_argument("attention sequences do not match the plan");
    if (histories[s].blocks.stride) throw std::invalid_argument("relative attention reads every page");
  }
  if (rows.tree && !decode) throw std::invalid_argument("a prompt chunk's rows are a chain");
  requirePageTables(pageTables, sequences);
  requireRows(rows, command, sequences.size());
  requireBytes(layerRows.projection, rowBytes(rows.rows, kProjectionStride, kProjectionWidth, 2),
               "attention projection rows");
  if (decode) {
    const uint64_t kvBytes = uint64_t{rows.rows} * kKvHeads * kHeadDimension * 2;
    requireBytes(layerRows.keys, kvBytes, "attention keys");
    requireBytes(layerRows.values, kvBytes, "attention values");
  }
  requireBytes(weights.queryScale, uint64_t{kQueryHeads} * kHeadDimension * sizeof(float), "attention query scale");
  requireBytes(weights.relativeScale, uint64_t{kQueryHeads} * kStates * sizeof(float), "attention relative scale");
  requireBytes(weights.bias.table, kBiasTableBytes, "attention relative bias");
  const uint32_t width = kQueryHeads * kHeadDimension;
  requireBytes(output.hidden, uint64_t{rows.rows} * width * 2, "attention hidden");
  if (table) requireTableScratch(output.scratch, output.input, width, rows.rows);
  const AttentionWorkspace needed = plan.workspace();
  requireBytes(workspace.partials, needed.partialsBytes, "attention partials");
  requireBytes(workspace.statistics, needed.statisticsBytes, "attention statistics");
  requireBytes(workspace.counters, kCountersBytes, "attention counters");
  // Without tree rows the kernel binds another buffer of the dispatch for
  // them, of which it reads nothing, as a prompt chunk's of K and V rows.
  const metal::BufferList bindings{layerRows.projection,
                                   decode ? layerRows.keys : layerRows.projection,
                                   decode ? layerRows.values : layerRows.projection,
                                   weights.queryScale,
                                   weights.relativeScale,
                                   weights.bias.table,
                                   workspace.partials,
                                   workspace.statistics,
                                   workspace.counters,
                                   output.hidden,
                                   table ? output.scratch.input : output.hidden,
                                   table ? output.scratch.sums : output.hidden,
                                   rows.tree ? rows.tree : layerRows.projection,
                                   rows.layout};
  for (const RelativeAttentionPlan::Dispatch &dispatch : plan.dispatches()) {
    const uint32_t end = dispatch.first + dispatch.sequences;
    for (uint32_t first = dispatch.first, next = first; first < end; first = next) {
      const SplashKvLayer layer = histories[first].kv;
      SplashRelativeAttentionParams params{.attention = {.sequences = 0,
                                                         .first_sequence = first,
                                                         .rows = rows.rows,
                                                         .tiles = 0,
                                                         .trees = rows.tree ? 1U : 0U,
                                                         .last_rows = 0,
                                                         .kv = layer,
                                                         .sequence = {},
                                                         .tile_sequence = {}},
                                           .writes_table = table ? 1U : 0U,
                                           .low_table = weights.bias.low ? 1U : 0U,
                                           .pass = 0,
                                           .pass_pages = plan.passPages(),
                                           .passes = {}};
      kv::AttentionParams &attention = params.attention;
      uint32_t slots = 0, most = 1;
      for (; next < end && sameLayer(histories[next].kv, layer); ++next) {
        const uint32_t d = attention.sequences++;
        SplashAttentionSequence &entry = attention.sequence[d];
        entry = sequenceRows(sequences[next], command, next, 0);
        entry.split_count = planned[next].splits;
        params.passes[d] = static_cast<uint8_t>(planned[next].passes);
        most = std::max(most, planned[next].passes);
        entry.first_slot = slots;
        const uint32_t tiles = plan.threadgroups(planned[next]) / kKvHeads;
        placeTiles(attention, d, attention.tiles, tiles);
        attention.tiles += tiles;
        slots += tiles * kKvHeads;
      }
      for (; params.pass < most; ++params.pass) {
        graph.add(plan.pipeline(), metal::BufferList(bindings), params, {slots, 1, 1}, kPartThreads);
        graph.addresses(pageTables);
        if (!plan.alternate().empty()) graph.alternate(plan.alternate());
      }
    }
  }
  return table ? PreparedInput{output.hidden, output.input} : PreparedInput{};
}

void RelativeAttention::addPathCommit(metal::CommandGraph &graph, kv::Layout layout, uint32_t regions,
                                      uint32_t extentPages, const LaneTable &pageTables,
                                      std::span<const uint32_t> committed, uint32_t laneRows,
                                      const metal::MetalBuffer &paths) {
  requireLayout(layout);
  addKvPathCommit(graph, commitKernel, layout, regions, extentPages, pageTables, committed, laneRows, paths);
}

} // namespace splash::ops
