#include "diffusion/Attention.hpp"

#include "metal/abi/Diffusion.h"
#include "ops/BufferExtent.hpp"
#include "ops/DenseAttention.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace splash::diffusion {

// A probability is a power of two of its score.
float scoreScale(uint32_t dimensions) {
  return std::numbers::log2e_v<float> / std::sqrt(static_cast<float>(dimensions));
}

// A code is less than one above its share.
float greatestShare(uint32_t keys, float most) noexcept {
  constexpr float kEightBits = 7.988685f;  // log2(254)
  const double codes = std::numeric_limits<int32_t>::max() / (double{most} * keys);
  return std::min(kEightBits, static_cast<float>(std::log2(codes - 1.0)));
}

namespace {

using metal::MetalBuffer;

// Values less their mean sum to zero, so at most half the keys push a sum one way, by
// 127 each.
constexpr float kMostOfAll = 64.0f;

constexpr uint64_t kDimensions = DIFFUSION_ATTENTION_HEAD, kKeys = DIFFUSION_ATTENTION_KEYS;

// The bytes of each tensor of KeyCodes, which in bf16 have neither scales nor
// means.
struct CodeBytes final {
  CodeBytes(Arithmetic arithmetic, uint64_t heads, uint64_t headRows)
      : int8(arithmetic == Arithmetic::Int8), codes(heads * headRows * kDimensions * (int8 ? 1 : 2)),
        keyScales(int8 ? heads * headRows / kKeys * sizeof(float) : 0),
        valueScales(int8 ? heads * kDimensions * sizeof(float) : 0), means(2 * valueScales) {}
  bool int8;
  uint64_t codes, keyScales, valueScales, means;
};
uint64_t rangeBytes(uint64_t heads) {
  return 2 * heads * kDimensions * DIFFUSION_ATTENTION_CHUNKS * sizeof(DiffusionRange);
}

MetalBuffer allocate(metal::MetalBackend &backend, uint64_t bytes, const char *label) {
  return bytes ? backend.allocateBuffer(bytes, metal::BufferStorage::Private, label) : MetalBuffer{};
}

} // namespace

uint64_t KeyCodes::bytes(Arithmetic arithmetic, uint32_t heads, uint32_t rows) noexcept {
  const CodeBytes b(arithmetic, heads, ops::DenseAttention::paddedKeys(rows));
  return 2 * b.codes + b.keyScales + b.valueScales + b.means;
}

KeyCodes::KeyCodes(metal::MetalBackend &backend, Arithmetic arithmetic, uint32_t heads, uint32_t rows)
    : arithmetic(arithmetic), rows(rows), headRows(ops::DenseAttention::paddedKeys(rows)) {
  const CodeBytes b(arithmetic, heads, headRows);
  keys = allocate(backend, b.codes, "attention key codes");
  values = allocate(backend, b.codes, "attention value codes");
  keyScales = allocate(backend, b.keyScales, "attention key scales");
  valueScales = allocate(backend, b.valueScales, "attention value scales");
  means = allocate(backend, b.means, "attention means");
}

uint64_t SelfAttention::int8WorkspaceBytes(uint32_t heads, uint32_t headRows) noexcept {
  return KeyCodes::bytes(Arithmetic::Int8, heads, headRows) +
         uint64_t{heads} * headRows * (kDimensions + 2 * sizeof(float)) + rangeBytes(heads);
}

SelfAttention::SelfAttention(metal::MetalBackend &backend, Arithmetic arithmetic, uint32_t heads, uint32_t headRows,
                             uint32_t planes)
    : backend_(&backend), arithmetic_(arithmetic), heads_(heads * planes), planes_(planes),
      scoreScale_(scoreScale(planes * kDimensions)) {
  if (arithmetic == Arithmetic::Bf16) return;
  own_ = KeyCodes(backend, arithmetic, heads_, headRows);
  const uint64_t rows = uint64_t{heads_} * headRows;
  queryCodes_ = allocate(backend, rows * kDimensions, "attention query codes");
  queryScales_ = allocate(backend, rows * sizeof(float), "attention query scales");
  ranges_ = allocate(backend, rangeBytes(heads_), "attention ranges");
  beforeWeights_ = allocate(backend, rows * sizeof(float), "attention weights");
}

uint64_t SelfAttention::codeBytes(uint32_t headRows) const noexcept {
  return CodeBytes(arithmetic_, heads_, headRows).codes;
}

KeyCodes SelfAttention::ownCodes(const HeadTensors &heads, uint32_t rows, const KeyRuns &runs) const {
  KeyCodes own = own_;
  if (arithmetic_ == Arithmetic::Bf16) own.keys = heads.keys, own.values = heads.values;
  own.rows = rows;
  own.headRows = heads.headRows;
  if (const KeyCodes *kept = runs.kept) {
    if (kept->arithmetic != arithmetic_ || kept->rows != rows || kept->headRows != heads.headRows)
      throw std::invalid_argument("the keys to keep are of another arithmetic or number of rows");
    own = *kept;
  }
  ops::requireBytes(own.keys, codeBytes(heads.headRows), "attention keys");
  return own;
}

void SelfAttention::addCodes(metal::CommandGraph &graph, const HeadTensors &heads, uint32_t rows, const KeyRuns &runs,
                             const RowOrders &orders) const {
  const KeyCodes own = ownCodes(heads, rows, runs);
  if (arithmetic_ == Arithmetic::Bf16) {
    // 16 bytes a thread.
    if (runs.kept)
      graph.add("diffusion_attention_keep", {heads.keys, heads.values, own.keys, own.values},
                {codeBytes(heads.headRows) / 16 / metal::CommandGraph::kDefaultThreads, 1, 1});
    return;
  }
  ops::requireBytes(queryCodes_, codeBytes(heads.headRows), "attention workspace");
  const KeyCodes *const before = runs.before;
  DiffusionAttentionParams params{rows, heads_, heads.headRows, scoreScale_, 0, 0, 0.0f};
  graph.add("diffusion_attention_ranges", {heads.keys, heads.values, ranges_}, params,
            {DIFFUSION_ATTENTION_CHUNKS, heads_, 2}, {DIFFUSION_ATTENTION_HEAD, 1, 1});
  graph.add("diffusion_attention_means", {ranges_, own.means, own.valueScales}, params, {heads_, 2, 1},
            {DIFFUSION_ATTENTION_HEAD, 1, 1});
  if (orders.order) params.rows = orders.places;
  graph.add("diffusion_attention_quantize",
            {heads.queries, heads.keys, heads.values, own.means, own.valueScales, queryCodes_, own.keys, own.values,
             queryScales_, own.keyScales, before ? before->means : own.means, beforeWeights_},
            params, {tiles(params.rows, kKeys), heads_, 3});
  graph.specialize({{DIFFUSION_ATTENTION_CONSTANT_BEFORE, before != nullptr},
                    {DIFFUSION_ATTENTION_CONSTANT_ORDERED, static_cast<bool>(orders.order)}});
  if (orders.order) {
    graph.alsoBind(orders.order);
    graph.alsoBind(orders.orders);
  }
}

metal::BufferList SelfAttention::codes(const MetalBuffer &output) const {
  return {queryCodes_, own_.keys, own_.values, queryScales_, own_.keyScales, own_.valueScales, own_.means, output};
}

void SelfAttention::addAttended(metal::CommandGraph &graph, const HeadTensors &heads, uint32_t first, uint32_t count,
                                const MetalBuffer &output, uint32_t rows, const MetalBuffer &ends,
                                const KeyRuns &runs) const {
  if (first % DIFFUSION_ATTENTION_ROWS || first + count > rows)
    throw std::invalid_argument("a run of attending rows starts a tile and ends within them");
  ops::requireBytes(output, uint64_t{count} * heads_ * kDimensions * 2, "attention output");
  if (ends) ops::requireBytes(ends, uint64_t{rows} * sizeof(uint32_t), "attention ends");
  // From the first row on, by the bytes of one. A head's rows stay as far apart.
  const auto from = [&](const MetalBuffer &buffer, uint64_t bytes) {
    return first ? backend_->view(buffer, first * bytes, buffer.sizeBytes() - first * bytes) : buffer;
  };
  const MetalBuffer rowEnds = ends ? from(ends, sizeof(uint32_t)) : ends;
  const KeyCodes own = ownCodes(heads, rows, runs);
  const KeyCodes *const before = runs.before;
  if (before && before->arithmetic != arithmetic_)
    throw std::invalid_argument("the keys before are of another arithmetic");
  if (arithmetic_ == Arithmetic::Bf16) {
    ops::requireBytes(heads.queries, codeBytes(heads.headRows), "attention queries");
    if (before) ops::requireBytes(before->keys, codeBytes(before->headRows), "attention keys");
    // What it reads nothing of, keys before the rows' own or ends, binds their own.
    const KeyCodes &prior = before ? *before : own;
    // A simdgroup computes a tile of queries, or without matrix units one its
    // scores and one the sums of each plane.
    const bool matrixUnits = backend_->capabilities().hasMatrixUnits();
    const uint32_t rowTile = matrixUnits ? DIFFUSION_ATTENTION_BF16_ROWS : DIFFUSION_ATTENTION_QUERIES;
    graph.add(matrixUnits ? "diffusion_attention_bf16" : "diffusion_attention_alu",
              {from(heads.queries, kDimensions * 2), own.keys, own.values, prior.keys, prior.values,
               rowEnds ? rowEnds : own.keys, output},
              DiffusionAttentionBf16Params{count, heads_, heads.headRows, scoreScale_, own.rows,
                                           before ? before->rows : 0, prior.headRows},
              {tiles(count, rowTile) * (heads_ / planes_), 1, 1},
              {32 * (matrixUnits ? rowTile / DIFFUSION_ATTENTION_QUERIES : 1 + planes_), 1, 1});
    graph.specialize({{DIFFUSION_ATTENTION_CONSTANT_ENDED, static_cast<bool>(ends)},
                      {DIFFUSION_ATTENTION_CONSTANT_PLANES, planes_}});
    return;
  }
  const MetalBuffer queryCodes = from(queryCodes_, kDimensions), queryScales = from(queryScales_, sizeof(float)),
                    beforeWeights = from(beforeWeights_, sizeof(float));
  const auto attend = [&](const KeyCodes &run, const MetalBuffer &runEnds) {
    ops::requireBytes(run.keys, codeBytes(run.headRows), "attention keys");
    const DiffusionAttentionParams params{count,    heads_,       heads.headRows,          scoreScale_,
                                          run.rows, run.headRows, greatestShare(run.rows, kMostOfAll)};
    graph.add("diffusion_attention_int8",
              {queryCodes, run.keys, run.values, queryScales, run.keyScales, run.valueScales, run.means, output,
               beforeWeights, runEnds ? runEnds : queryScales},
              params, {tiles(count, DIFFUSION_ATTENTION_ROWS) * (heads_ / planes_), 1, 1},
              {DIFFUSION_ATTENTION_ROWS * 2, 1, 1});
    graph.specialize({{DIFFUSION_ATTENTION_CONSTANT_BEFORE, before && &run != before},
                      {DIFFUSION_ATTENTION_CONSTANT_AFTER, &run == before},
                      {DIFFUSION_ATTENTION_CONSTANT_ENDED, static_cast<bool>(runEnds)},
                      {DIFFUSION_ATTENTION_CONSTANT_PLANES, planes_}});
  };
  if (before) attend(*before, {});
  attend(own, rowEnds);
}

AttentionPlan::AttentionPlan(metal::MetalBackend &backend, std::span<const AttendingRows> groups) {
  std::vector<DiffusionQueryRun> queries;
  std::vector<DiffusionKeyRun> keys;
  const auto cut = [](const std::vector<RowRun> &runs, uint32_t tile, const auto &add) {
    for (const auto &[row, rows] : runs)
      for (uint32_t i = 0; i < rows; i += tile) add(row + i, std::min(tile, rows - i));
  };
  for (const AttendingRows &group : groups) {
    const auto first = static_cast<uint32_t>(keys.size());
    cut(group.keys, DIFFUSION_ATTENTION_KEYS, [&](uint32_t row, uint32_t rows) { keys.push_back({row, rows}); });
    const auto count = static_cast<uint32_t>(keys.size()) - first;
    cut(group.queries, DIFFUSION_ATTENTION_QUERIES,
        [&](uint32_t row, uint32_t rows) { queries.push_back({row, rows, first, count}); });
  }
  const auto upload = [&](const auto &runs, const char *label) {
    const uint64_t bytes = runs.size() * sizeof(runs.front());
    const MetalBuffer table = backend.allocateBuffer(bytes, metal::BufferStorage::Shared, label);
    std::memcpy(table.contents(), runs.data(), bytes);
    return table;
  };
  queryRuns = upload(queries, "attention queries");
  keyRuns = upload(keys, "attention keys");
}

void addUnitAttention(metal::CommandGraph &graph, const AttentionPlan &plan, const HeadTensors &tensors,
                      const MetalBuffer &output, uint32_t heads) {
  const auto runs = static_cast<uint32_t>(plan.queryRuns.sizeBytes() / sizeof(DiffusionQueryRun));
  graph.add("diffusion_unit_attention",
            {tensors.queries, tensors.keys, tensors.values, output, plan.queryRuns, plan.keyRuns},
            DiffusionUnitAttentionParams{runs, heads, tensors.headRows, scoreScale(DIFFUSION_UNIT_ATTENTION_HEAD)},
            {uint64_t{runs} * heads, 1, 1}, {32, 1, 1});
}

} // namespace splash::diffusion
