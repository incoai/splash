#include "HostKvExtents.hpp"
#include "LinearInputReference.hpp"
#include "LinearNumerics.hpp"
#include "RotatedKv.hpp"
#include "TestBuffers.hpp"
#include "TestChecks.hpp"
#include "TestFamilies.hpp"
#include "TestLanes.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/KvExtent.h"
#include "metal/abi/RelativeAttention.h"
#include "ops/KernelCalibration.hpp"
#include "ops/LaneRows.hpp"
#include "ops/PagedAttention.hpp"
#include "ops/RelativeAttention.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

// Relative attention (ops::RelativeAttention): 24 query heads over 8 KV heads
// of 128 dimensions, its queries and keys clipped heads, its values
// normalized ones, each score biased by the row's relative states mixed with
// the layer's table at the key's backward distance below 1024, a sink of the
// row's own for each query head, its output gated; each row over its whole
// history (the full layers', their queries and states scaled by the row's
// log scale) or a window of the 1023 keys before it. Each case runs the
// production encoders and holds the K/V they store, and every checked output
// over the K/V the pages hold, against fp64, with the source's bf16 roundings
// of the queries and states: prompt chunks of every part count, alone, as
// several and reading their histories in passes, and decode steps of lanes of
// as many rows as their cap, or of any fewer, as chains and as trees, at every
// split count. A rotated format's pages hold its rotated heads' codes
// (RotatedKv.hpp): its K/V are checked rotated, its queries rotated as the
// kernel rotates them, and each output against the fp64 attention in the
// rotated space turned back.

namespace {

using namespace splash;
using test::HostKvExtents;
using test::bf16ToFloat;
using test::floatToBf16;
using test::rejects;
using test::require;
using test::ulpBf16;
using ops::RelativeAttention;

constexpr uint32_t kQueryHeads = RelativeAttention::kQueryHeads, kKvHeads = RelativeAttention::kKvHeads;
constexpr uint32_t kGroup = kQueryHeads / kKvHeads, kHeadDimension = RelativeAttention::kHeadDimension;
constexpr uint32_t kStates = SPLASH_RELATIVE_ATTENTION_STATES, kExtent = SPLASH_RELATIVE_ATTENTION_EXTENT;
constexpr uint32_t kWindow = RelativeAttention::kWindowTokens;
// The projection's blocks, and its rows' stride (whole tiles of the
// projection's outputs: its padding columns hold NaNs, which no kernel reads).
constexpr uint64_t kWidth = RelativeAttention::kProjectionWidth, kStride = RelativeAttention::kProjectionStride;
static_assert(kStride == 6592, "the projection's rows are 103 tiles of 64 outputs");
constexpr uint32_t kGateOffset = kQueryHeads * kHeadDimension, kStateOffset = 2 * kQueryHeads * kHeadDimension;
constexpr uint32_t kSinkOffset = kStateOffset + kQueryHeads * kStates;
constexpr uint32_t kPageTokens = kv::kPageTokens;
constexpr uint32_t kLaneRows = ops::kNarrowLaneRows;
// The layer under test is the second of a pool's two.
constexpr uint32_t kLayer = 1;
// A sliding layer's variant and a full layer's.
constexpr ops::RelativeAttentionVariant kSliding{.windowTokens = kWindow};
constexpr ops::RelativeAttentionVariant kFull{.windowTokens = 0};
// Sinks below, inside and above the scores, and above every score: a row's
// head h takes kSinks[(h + row) % 4] and a quarter for each four heads before
// it, so that each row's and head's sink is its own.
constexpr std::array kSinks{-9.0f, 0.0f, 12.4f, 60.0f};
kv::Layout layoutOf(kv::Format format, uint32_t layers = 1) {
  return {.attentionLayers = layers, .kvHeads = kKvHeads, .headDimension = kHeadDimension, .format = format};
}

// A value in [-1, 1) that depends on every bit of `seed`.
float unit(uint64_t seed) {
  seed += 0x9e3779b97f4a7c15ULL;
  seed = (seed ^ (seed >> 30)) * 0xbf58476d1ce4e5b9ULL;
  seed = (seed ^ (seed >> 27)) * 0x94d049bb133111ebULL;
  seed ^= seed >> 31;
  return float(seed >> 40) / float(1U << 23) - 1.0f;
}
uint64_t seedOf(uint32_t kind, uint32_t lane, uint32_t token, uint32_t column) {
  return ((uint64_t{kind} * 8 + lane) * 32768 + token) * 8192 + column;
}
float bf16(float value) { return bf16ToFloat(floatToBf16(value)); }

// A lane's row's inputs, by absolute row of the lane's rows: its projection
// row's column (queries of three magnitudes a head, so that the clip holds
// some heads and passes others; gates; relative states; sinks) and its
// convolved K and V rows (keys of growing magnitude a head, values of any:
// the norm takes it).
float projection(uint32_t lane, uint32_t row, uint32_t column) {
  if (column >= kSinkOffset) {
    const uint32_t head = column - kSinkOffset;
    return bf16(kSinks[(head + row) % kSinks.size()] + 0.25f * float(head / kSinks.size()));
  }
  const float amplitude = column < kGateOffset ? 1.0f + float(column / kHeadDimension % 3) : 2.0f;
  return bf16(amplitude * unit(seedOf(0, lane, row, column)));
}
float chunkKey(uint32_t lane, uint32_t row, uint32_t head, uint32_t dimension) {
  return bf16((0.5f + 0.5f * float(head)) * unit(seedOf(1, lane, row, head * kHeadDimension + dimension)));
}
float chunkValue(uint32_t lane, uint32_t row, uint32_t head, uint32_t dimension) {
  return bf16((0.25f + float(head)) * unit(seedOf(2, lane, row, head * kHeadDimension + dimension)));
}

// The layer's weights: query scales, relative-state scales (both around one,
// head by head apart) and the bias table.
float queryScale(uint32_t head, uint32_t dimension) {
  return 0.4f + 0.15f * float(head % 8) + 0.1f * unit(seedOf(3, 0, head, dimension));
}
float relativeScale(uint32_t head, uint32_t state) {
  return 0.5f + 0.4f * float(head % 6) + 0.1f * unit(seedOf(4, 0, head, state));
}
// The bias table's values: BF16's, as Inkling-2-Mini's are, or `fine` ones,
// which a second bf16 holds the rest of.
float biasOf(uint32_t distance, uint32_t state, bool fine) {
  const float value = 0.6f * unit(seedOf(5, 0, distance, state));
  return fine ? value : bf16(value);
}

metal::MetalBuffer filled(metal::MetalBackend &backend, uint64_t bytes, int byte) {
  metal::MetalBuffer buffer = test::sharedBuffer(backend, std::max<uint64_t>(bytes, 1));
  std::memset(buffer.contents(), byte, buffer.sizeBytes());
  return buffer;
}
metal::MetalBuffer zeroed(metal::MetalBackend &backend, uint64_t bytes) { return filled(backend, bytes, 0); }
// Partials of NaNs: a reduce that combines a split which wrote nothing reads
// them.
metal::MetalBuffer poisoned(metal::MetalBackend &backend, uint64_t bytes) { return filled(backend, bytes, 0xff); }
template <class T> T *contents(const metal::MetalBuffer &buffer) { return static_cast<T *>(buffer.contents()); }

double logScale(uint32_t position) {
  return 1.0 + double(SPLASH_RELATIVE_ATTENTION_LOG_SCALE_ALPHA) *
                   std::log(std::max(double(position + 1) / SPLASH_RELATIVE_ATTENTION_LOG_SCALE_FLOOR, 1.0));
}
// The clip of a head to an L2 norm of at most `clip`, in fp64.
double clipFactor(std::span<const double> head, double clip) {
  double squares = 0;
  for (const double value : head) squares += value * value;
  return std::min(clip / (std::sqrt(squares) + SPLASH_RELATIVE_ATTENTION_CLIP_EPSILON), 1.0);
}

// One attention of `lanes` lanes after their histories, as
// attention_variants_metal_test.mm's cases: each lane's pages mixed over the
// extents of a pool of two layers, its history written into them directly;
// with a window, the entries of a lane's table below its first row's window
// name a page of NaNs, and the slots past a lane's history hold keys of NaNs
// (or INT8 scales of them, of the values too) until its rows are stored: a
// token no row sees weighs nothing whatever its score.
struct Case final {
  kv::Layout layout;
  ops::RelativeAttentionVariant variant;
  bool int8Queries;
  uint32_t lanes;
  uint32_t rows;
  std::vector<uint32_t> histories;
  HostKvExtents pool;
  SplashKvLayer layer;
  std::array<std::vector<uint32_t>, SPLASH_MAXIMUM_BATCH_WIDTH> pages;
  // The lanes' page tables, a lane table.
  ops::LaneTable tables;
  uint32_t poisoned = 0;
  ops::RelativeAttentionWeights weights;
  bool fineBias = false;

  [[nodiscard]] uint32_t page(uint32_t lane, uint32_t token) const { return pages[lane][token / kPageTokens]; }
  [[nodiscard]] double key(uint32_t lane, uint32_t head, uint32_t token, uint32_t dimension) const {
    if (kv::rotated(layout.format))
      return test::storedValue(layout, SPLASH_KV_KEYS, pool.slab<std::byte>(kLayer, SPLASH_KV_KEYS, page(lane, token)),
                               pool.slab<float>(kLayer, SPLASH_KV_KEY_SCALES, page(lane, token)), head,
                               token % kPageTokens, dimension);
    const uint64_t index = splash_kv_key_element(head, token % kPageTokens, dimension, kHeadDimension);
    if (layout.format == kv::Format::BFloat16)
      return bf16ToFloat(pool.slab<uint16_t>(kLayer, SPLASH_KV_KEYS, page(lane, token))[index]);
    return double(pool.slab<int8_t>(kLayer, SPLASH_KV_KEYS, page(lane, token))[index]) *
           pool.slab<float>(kLayer, SPLASH_KV_KEY_SCALES, page(lane, token))[
               splash_kv_scale_element(head, token % kPageTokens)];
  }
  [[nodiscard]] double value(uint32_t lane, uint32_t head, uint32_t token, uint32_t dimension) const {
    if (kv::rotated(layout.format))
      return test::storedValue(layout, SPLASH_KV_VALUES,
                               pool.slab<std::byte>(kLayer, SPLASH_KV_VALUES, page(lane, token)),
                               pool.slab<float>(kLayer, SPLASH_KV_VALUE_SCALES, page(lane, token)), head,
                               token % kPageTokens, dimension);
    const uint64_t index = pool.valueElement(head, token % kPageTokens, dimension);
    if (layout.format == kv::Format::BFloat16)
      return bf16ToFloat(pool.slab<uint16_t>(kLayer, SPLASH_KV_VALUES, page(lane, token))[index]);
    return double(pool.slab<int8_t>(kLayer, SPLASH_KV_VALUES, page(lane, token))[index]) *
           pool.slab<float>(kLayer, SPLASH_KV_VALUE_SCALES, page(lane, token))[
               splash_kv_scale_element(head, token % kPageTokens)];
  }
};

uint32_t windowStart(ops::RelativeAttentionVariant variant, uint32_t position) {
  return variant.windowTokens && position > variant.windowTokens ? position - variant.windowTokens : 0;
}

Case makeCase(metal::MetalBackend &backend, kv::Format format, bool int8Queries, ops::RelativeAttentionVariant variant,
              uint32_t lanes, uint32_t rows, std::vector<uint32_t> histories, bool fineBias = false) {
  std::array<uint32_t, SPLASH_MAXIMUM_BATCH_WIDTH> pageCounts{};
  uint32_t allPages = 1;
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    pageCounts[lane] = (histories[lane] + rows + kPageTokens - 1) / kPageTokens;
    allPages += pageCounts[lane];
  }
  const auto spread = HostKvExtents::spread(allPages + 2);
  const std::vector<uint32_t> ids = HostKvExtents::mixedPages(spread, allPages, histories[0] + rows + lanes);
  Case data{layoutOf(format), variant, int8Queries, lanes, rows, histories,
            HostKvExtents(backend, layoutOf(format, kLayer + 1), spread.extentPages, spread.extents),
            {}, {}, {}, 0,
            {zeroed(backend, kQueryHeads * kHeadDimension * sizeof(float)),
             zeroed(backend, kQueryHeads * kStates * sizeof(float)),
             {zeroed(backend, RelativeAttention::kBiasTableBytes), false}},
            fineBias};
  data.layer = data.pool.layer(kLayer);
  for (uint32_t head = 0; head < kQueryHeads; ++head) {
    for (uint32_t dimension = 0; dimension < kHeadDimension; ++dimension)
      contents<float>(data.weights.queryScale)[head * kHeadDimension + dimension] = queryScale(head, dimension);
    for (uint32_t state = 0; state < kStates; ++state)
      contents<float>(data.weights.relativeScale)[head * kStates + state] = relativeScale(head, state);
  }
  std::vector<float> bias(kExtent * kStates);
  for (uint32_t distance = 0; distance < kExtent; ++distance)
    for (uint32_t state = 0; state < kStates; ++state)
      bias[distance * kStates + state] = biasOf(distance, state, fineBias);
  data.weights.bias.low = RelativeAttention::writeBiasTable(
      bias, {contents<uint16_t>(data.weights.bias.table), RelativeAttention::kBiasTableValues});
  require(data.weights.bias.low == fineBias, "a bias table needs its second rows for BF16's values, or not for others");
  const bool quantized = test::quantized(format);
  const uint32_t nan = ids.back();
  for (uint32_t tensor = SPLASH_KV_KEYS; tensor <= SPLASH_KV_VALUE_SCALES; ++tensor) {
    const auto bytes = data.pool.layerSpans(nan, kLayer)[tensor];
    if (tensor % 2 == 0 && quantized)
      std::fill(bytes.begin(), bytes.end(), std::byte{0x7f});
    else
      for (size_t at = 0; at + 4 <= bytes.size(); at += 4) {
        const uint32_t bits = tensor % 2 ? 0x7fc00000u : 0x7fc07fc0u;
        std::memcpy(bytes.data() + at, &bits, 4);
      }
  }
  uint32_t firstPage = 0;
  std::vector<metal::MetalBuffer> tables(lanes);
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    data.pages[lane].assign(ids.begin() + firstPage, ids.begin() + firstPage + pageCounts[lane]);
    firstPage += pageCounts[lane];
    std::vector<uint32_t> table = data.pages[lane];
    if (variant.windowTokens)
      for (uint32_t page = 0; page < windowStart(variant, histories[lane]) / kPageTokens; ++page) {
        table[page] = nan;
        ++data.poisoned;
      }
    tables[lane] = zeroed(backend, table.size() * sizeof(SplashKvPage));
    data.pool.writeTable(table, tables[lane]);
    for (uint32_t token = 0; token < pageCounts[lane] * kPageTokens; ++token)
      for (uint32_t head = 0; head < kKvHeads; ++head) {
        const uint32_t id = data.page(lane, token), place = token % kPageTokens;
        const uint64_t scale = splash_kv_scale_element(head, place);
        if (token >= histories[lane]) {
          if (quantized)
            for (const uint32_t tensor : {SPLASH_KV_KEY_SCALES, SPLASH_KV_VALUE_SCALES})
              data.pool.slab<float>(kLayer, tensor, id)[scale] = std::nanf("");
          else
            for (uint32_t dimension = 0; dimension < kHeadDimension; ++dimension)
              data.pool.slab<uint16_t>(kLayer, SPLASH_KV_KEYS, id)[splash_kv_key_element(head, place, dimension,
                                                                                         kHeadDimension)] = 0x7fc0;
          continue;
        }
        if (quantized) {
          data.pool.slab<float>(kLayer, SPLASH_KV_KEY_SCALES, id)[scale] = 0.02f * (1 + float((token + head) % 9) / 16);
          data.pool.slab<float>(kLayer, SPLASH_KV_VALUE_SCALES, id)[scale] =
              0.008f * (1 + float((token * 5 + head) % 11) / 16);
        }
        for (uint32_t dimension = 0; dimension < kHeadDimension; ++dimension) {
          const float key = unit(seedOf(6, lane, token, head * kHeadDimension + dimension));
          const float value = unit(seedOf(7, lane, token, head * kHeadDimension + dimension));
          const uint64_t keyIndex = splash_kv_key_element(head, place, dimension, kHeadDimension);
          const uint64_t valueIndex = data.pool.valueElement(head, place, dimension);
          if (kv::rotated(format)) {
            // INT8 codes, or a 4-bit tensor's codes of the same pattern, a
            // dimension's nibble of its pair's byte, and group factors of
            // the token's own.
            for (const auto [tensor, code] : {std::pair{SPLASH_KV_KEYS, std::lround(127 * key)},
                                              std::pair{SPLASH_KV_VALUES, std::lround(127 * value)}}) {
              auto *slab = data.pool.slab<uint8_t>(kLayer, tensor, id);
              auto *byte = slab + test::elementByte(data.layout, tensor, head, place, dimension);
              if (test::tensorBits(format, tensor) == 8) {
                *byte = uint8_t(int8_t(code));
                continue;
              }
              *byte = uint8_t(dimension % 2 ? (*byte & 0x0f) | (uint32_t(code) & 0xf) << 4
                                            : (*byte & 0xf0) | (uint32_t(code) & 0xf));
              if (dimension % test::kCodeGroup == 0)
                slab[test::factorByte(data.layout, tensor, head, place, dimension)] = uint8_t(
                    int8_t(std::lround(127 * unit(seedOf(8 + tensor, lane, token, head * kHeadDimension + dimension)))));
            }
          } else if (quantized) {
            data.pool.slab<int8_t>(kLayer, SPLASH_KV_KEYS, id)[keyIndex] = int8_t(std::lround(127 * key));
            data.pool.slab<int8_t>(kLayer, SPLASH_KV_VALUES, id)[valueIndex] = int8_t(std::lround(127 * value));
          } else {
            data.pool.slab<uint16_t>(kLayer, SPLASH_KV_KEYS, id)[keyIndex] = floatToBf16(2.5f * key);
            data.pool.slab<uint16_t>(kLayer, SPLASH_KV_VALUES, id)[valueIndex] = floatToBf16(value);
          }
        }
      }
  }
  data.tables = ops::laneTable({tables});
  return data;
}

// A verify block's rows as a tree (metal/abi/VerifyTree.h): each row's
// parent before it, the anchor's none. A chain's row r follows r - 1.
struct Tree final {
  std::vector<uint32_t> parent;

  [[nodiscard]] std::vector<uint32_t> path(uint32_t row) const {
    std::vector<uint32_t> rows{row};
    while (rows.front()) rows.insert(rows.begin(), parent[rows.front()]);
    return rows;
  }
  [[nodiscard]] SplashTreeRow place(uint32_t row) const {
    uint32_t ancestors = 0;
    for (const uint32_t on : path(row)) ancestors |= 1U << on;
    return {ancestors, static_cast<uint16_t>(row ? parent[row] : SPLASH_TREE_ROOT),
            static_cast<uint16_t>(path(row).size() - 1)};
  }
};

// The rows of a command: rows [first, first + rows) of each lane's, `stride`
// rows a KV head staged, each lane's rows after the one before it, or with
// trees each lane's block of rows as a tree; their inputs and output
// rows. A lane's layout entry may hold fewer rows than its bound (laneRows,
// as a decode step's proposer writes them): the rest of its packed rows are
// in no lane.
struct Step final {
  uint32_t first;
  uint32_t rows;
  uint32_t stride;
  std::vector<Tree> trees;
  std::vector<uint32_t> laneRows;
  ops::RelativeAttentionRows inputs;
  metal::MetalBuffer output, layout, tree;

  [[nodiscard]] uint64_t outputIndex(uint32_t lane, uint32_t head, uint32_t row, uint32_t dimension) const {
    return ((uint64_t{lane} * rows + row) * kQueryHeads + head) * kHeadDimension + dimension;
  }
  // A lane's row's position after `history`, and its depth.
  [[nodiscard]] uint32_t depth(uint32_t lane, uint32_t row) const {
    return trees.empty() ? first + row : uint32_t(trees[lane].path(row).size() - 1);
  }
};

std::vector<kv::ChunkedPrefillParams> sequencesOf(const Case &data, const Step &step) {
  std::vector<kv::ChunkedPrefillParams> sequences;
  for (uint32_t lane = 0; lane < data.lanes; ++lane)
    sequences.push_back(ops::PagedAttention::chunkParams(data.histories[lane] + step.first, step.rows, step.stride,
                                                         uint32_t(data.pages[lane].size())));
  return sequences;
}

Step makeStep(metal::MetalBackend &backend, const Case &data, uint32_t first, uint32_t rows, uint32_t stride,
              std::vector<Tree> trees = {}, std::vector<uint32_t> laneRows = {}) {
  const uint64_t packed = uint64_t{data.lanes} * rows;
  if (laneRows.empty()) laneRows.assign(data.lanes, rows);
  Step step{first, rows, stride, std::move(trees), std::move(laneRows), {}, {}, {}, {}};
  step.inputs = {poisoned(backend, packed * kStride * 2), zeroed(backend, packed * kKvHeads * kHeadDimension * 2),
                 zeroed(backend, packed * kKvHeads * kHeadDimension * 2)};
  step.output = zeroed(backend, packed * kQueryHeads * kHeadDimension * 2);
  step.layout = zeroed(backend, uint64_t{data.lanes} * sizeof(SplashLaneRows));
  if (!step.trees.empty()) step.tree = zeroed(backend, packed * sizeof(SplashTreeRow));
  for (uint32_t lane = 0; lane < data.lanes; ++lane) {
    contents<SplashLaneRows>(step.layout)[lane] = {lane * rows, step.laneRows[lane]};
    for (uint32_t row = 0; row < rows; ++row) {
      const uint64_t at = uint64_t{lane} * rows + row;
      for (uint32_t column = 0; column < kWidth; ++column)
        contents<uint16_t>(step.inputs.projection)[at * kStride + column] =
            floatToBf16(projection(lane, first + row, column));
      for (uint32_t head = 0; head < kKvHeads; ++head)
        for (uint32_t dimension = 0; dimension < kHeadDimension; ++dimension) {
          const uint64_t element = (at * kKvHeads + head) * kHeadDimension + dimension;
          contents<uint16_t>(step.inputs.keys)[element] = floatToBf16(chunkKey(lane, first + row, head, dimension));
          contents<uint16_t>(step.inputs.values)[element] = floatToBf16(chunkValue(lane, first + row, head, dimension));
        }
      if (!step.trees.empty()) contents<SplashTreeRow>(step.tree)[at] = step.trees[lane].place(row);
    }
  }
  return step;
}

// A step's plan on this device, or at `splits` a part, in the workspaces the
// runtime holds for it: a decode step's its lanes' own
// (Inkling2LoopTarget's), in which the plan caps a lane's splits, or two
// lanes' where `splits` forces more than one lane's holds; a prompt chunk's
// sequences' each, two at least. Its INT8 pages are scored with INT8 queries
// or never, as the case says; with passPages, the plan is that of a device
// whose caches hold so many pages and which few parts fill.
ops::RelativeAttentionPlan planOf(const metal::MetalBackend &backend, const Case &data, const Step &step,
                                  ops::StepKind kind, std::optional<uint32_t> splits = std::nullopt,
                                  uint32_t passPages = 0) {
  ops::AttentionCalibration calibration = ops::KernelCalibration::of(backend.capabilities()).attention;
  calibration.int8QueriesFromPages = data.int8Queries ? 1 : ops::kNever;
  if (passPages) {
    calibration.cores = 1;
    calibration.chunkPassBytes =
        passPages * kPageTokens * (data.layout.dataBytesPerTokenHead() + data.layout.valueBytesPerTokenHead());
  }
  const bool decode = kind == ops::StepKind::Decode;
  const uint32_t lanes = std::max(data.lanes, 2u);
  const ops::AttentionWorkspace sequence = RelativeAttention::sequenceWorkspace(data.layout);
  const ops::AttentionWorkspace workspace =
      decode ? RelativeAttention::stepWorkspace(data.layout, splits ? lanes : data.lanes)
             : ops::AttentionWorkspace{sequence.partialsBytes * lanes, sequence.statisticsBytes * lanes};
  return RelativeAttention::plan(sequencesOf(data, step), data.layout, calibration, ops::Int8Activations::On, workspace,
                                 data.variant, kind, splits);
}

// A step as the runtime encodes it, its attention after the store of its K/V
// where the plan's sequences do not store their own, on a poisoned workspace
// and zero counters, which it leaves zero; `output` its rows, with their
// Table16 where it asks.
void run(metal::MetalBackend &backend, const Case &data, const Step &step, const ops::RelativeAttentionPlan &plan,
         const ops::AttentionOutputRows &output) {
  const ops::AttentionWorkspace bytes = plan.workspace();
  const ops::RelativeAttentionWorkspace workspace{poisoned(backend, bytes.partialsBytes),
                                                  poisoned(backend, bytes.statisticsBytes),
                                                  zeroed(backend, RelativeAttention::kCountersBytes)};
  const std::vector<kv::ChunkedPrefillParams> sequences = sequencesOf(data, step);
  const ops::AttentionRows rows{step.layout, data.lanes * step.rows, step.tree};
  const std::vector<ops::AttentionHistory> histories(data.lanes, {data.layer});
  const auto encode = [&](metal::CommandGraph &graph) {
    if (plan.storesApart())
      RelativeAttention::addStore(graph, step.inputs, data.layer, data.tables, sequences, rows, data.layout);
    const ops::PreparedInput prepared = RelativeAttention::addAttention(
        graph, plan, step.inputs, data.weights, workspace, sequences, data.tables, histories, rows, output);
    require(prepared.layout == output.input, "an attention describes another input than it writes");
  };
  metal::CommandGraph graph, start;
  encode(graph);
  start.prepareAlternates();
  encode(start);
  size_t dispatches = plan.storesApart();
  for (const ops::RelativeAttentionPlan::Dispatch &dispatch : plan.dispatches()) {
    uint32_t passes = 1;
    for (const auto &sequence : plan.sequences().subspan(dispatch.first, dispatch.sequences))
      passes = std::max(passes, sequence.passes);
    dispatches += passes;
  }
  require(graph.dispatches().size() == dispatches &&
              graph.dispatches().back().pipelineName == plan.pipeline(),
          "an attention runs other dispatches than its plan's");
  require(start.dispatches().back().pipelineName == (plan.alternate().empty() ? plan.pipeline() : plan.alternate()),
          "a start's graph does not name the kernel of the other queries' format");
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  const auto *counters = contents<uint32_t>(workspace.counters);
  require(std::all_of(counters, counters + RelativeAttention::kCountersBytes / 4, [](uint32_t c) { return !c; }),
          "an attention left a counter it arrived at");
}
void run(metal::MetalBackend &backend, const Case &data, const Step &step, const ops::RelativeAttentionPlan &plan) {
  run(backend, data, step, plan, {step.inputs.projection, step.output});
}

// ---- The store --------------------------------------------------------------

// Within a bf16 step of `expected`.
void near(double actual, double expected, const std::string &what) {
  if (!(std::fabs(actual - expected) <= 1.01 * ulpBf16(float(expected)) * (1 + 1e-6)))
    throw std::runtime_error(what + " is " + std::to_string(actual) + ", fp64 " + std::to_string(expected));
}

// The stored keys and values of every row of a step, against fp64.
void checkStore(const Case &data, const Step &step, const std::string &what) {
  for (uint32_t lane = 0; lane < data.lanes; ++lane)
    for (uint32_t row = 0; row < step.laneRows[lane]; ++row) {
      const uint32_t absolute = step.first + row;
      const std::string at = what + ": lane " + std::to_string(lane) + " row " + std::to_string(absolute);
      // The row's K/V at the slot of its row.
      const uint32_t token = data.histories[lane] + absolute;
      for (uint32_t head = 0; head < kKvHeads; ++head) {
        std::vector<double> keys(kHeadDimension), values(kHeadDimension);
        double squares = 0;
        for (uint32_t d = 0; d < kHeadDimension; ++d) {
          keys[d] = chunkKey(lane, absolute, head, d);
          values[d] = chunkValue(lane, absolute, head, d);
          squares += values[d] * values[d];
        }
        const double keyClip = clipFactor(keys, SPLASH_RELATIVE_ATTENTION_QK_CLIP);
        const double inverse = 1 / std::sqrt(squares / kHeadDimension + 1e-6);
        if (kv::rotated(data.layout.format)) {
          // The kernel's keys and values before the rotation, each within an
          // ulp of its clip or norm in fp32.
          std::vector<double> key(kHeadDimension), keyBound(kHeadDimension), valueBound(kHeadDimension);
          std::vector<uint16_t> value(kHeadDimension);
          for (uint32_t d = 0; d < kHeadDimension; ++d) {
            key[d] = keys[d] * keyClip;
            keyBound[d] = 1.01 * ulpBf16(float(key[d]));
            value[d] = floatToBf16(float(values[d] * inverse));
            valueBound[d] = 1.01 * ulpBf16(float(values[d] * inverse));
          }
          const uint32_t id = data.page(lane, token);
          test::checkRotatedRow(
              data.layout, false, head, token, key, keyBound, value.data(), nullptr,
              [&](uint32_t tensor) { return data.pool.slab<std::byte>(kLayer, tensor, id); }, valueBound);
          continue;
        }
        double keyLargest = 0, valueLargest = 0;
        for (uint32_t d = 0; d < kHeadDimension; ++d) {
          keyLargest = std::max(keyLargest, std::fabs(keys[d] * keyClip));
          valueLargest = std::max(valueLargest, std::fabs(values[d] * inverse));
        }
        for (uint32_t d = 0; d < kHeadDimension; ++d) {
          const double key = keys[d] * keyClip, value = values[d] * inverse;
          if (data.layout.format == kv::Format::BFloat16) {
            near(data.key(lane, head, token, d), key, at + " key");
            near(data.value(lane, head, token, d), value, at + " value");
          } else {
            require(std::fabs(data.key(lane, head, token, d) - key) <= keyLargest / 127 * 0.51 + ulpBf16(float(key)) &&
                        std::fabs(data.value(lane, head, token, d) - value) <=
                            valueLargest / 127 * 0.51 + ulpBf16(float(value)),
                    at + ": a stored INT8 key or value is off its row");
          }
        }
      }
    }
}

// ---- The attention ---------------------------------------------------------

// A key a row attends: its slot and its backward distance from the row.
struct Key final {
  uint32_t token;
  uint32_t distance;
};

// The keys a lane's row attends: of a chain's row at position p, those of
// its window or its whole history to p, at distance p - t; of a tree's, at
// the anchor's position plus its depth, that position's window of the
// history and its path's rows of the block, each at the slot of its row and
// at the distance of their depths.
std::vector<Key> keysOf(const Case &data, const Step &step, uint32_t lane, uint32_t row) {
  const uint32_t history = data.histories[lane];
  std::vector<Key> keys;
  if (step.trees.empty()) {
    const uint32_t position = history + step.first + row;
    for (uint32_t token = windowStart(data.variant, position); token <= position; ++token)
      keys.push_back({token, position - token});
    return keys;
  }
  const std::vector<uint32_t> path = step.trees[lane].path(row);
  const uint32_t depth = uint32_t(path.size() - 1), position = history + depth;
  for (uint32_t token = windowStart(data.variant, position); token < history; ++token)
    keys.push_back({token, position - token});
  for (uint32_t on = 0; on < path.size(); ++on) keys.push_back({history + path[on], depth - on});
  return keys;
}

struct Reference final {
  std::array<double, kHeadDimension> output{};
  std::array<double, kHeadDimension> mass{};
};

// The stored K/V of a lane's tokens [first, end), dequantized once (exact in
// fp32: a bf16, or an INT8 code times its fp32 scale rounded once, well
// inside the bound): [token - first][KV head][dimension].
struct StoredKv final {
  uint32_t first = 0;
  std::vector<float> keys, values;

  [[nodiscard]] uint64_t index(uint32_t head, uint32_t token, uint32_t dimension) const {
    return (uint64_t{token - first} * kKvHeads + head) * kHeadDimension + dimension;
  }
};

StoredKv stored(const Case &data, uint32_t lane, uint32_t first, uint32_t end) {
  StoredKv kv{first, std::vector<float>(uint64_t{end - first} * kKvHeads * kHeadDimension), {}};
  kv.values.resize(kv.keys.size());
  for (uint32_t token = first; token < end; ++token)
    for (uint32_t head = 0; head < kKvHeads; ++head)
      for (uint32_t dimension = 0; dimension < kHeadDimension; ++dimension) {
        kv.keys[kv.index(head, token, dimension)] = float(data.key(lane, head, token, dimension));
        kv.values[kv.index(head, token, dimension)] = float(data.value(lane, head, token, dimension));
      }
  return kv;
}

// The fp64 attention of a lane's row and query head over the K/V the pages
// hold: its query, scaled, clipped and, position-scaled, scaled by its
// position, rounded to bf16 after each as the source rounds it (as INT8 codes
// times their row's scale where the case scores INT8 queries), its relative
// states alike, whose dot with the bias table's row of a key's distance below
// the extent adds to its score, and its sink, a key with no value.
Reference reference(const Case &data, const Step &step, const StoredKv &kv, uint32_t lane, uint32_t row,
                    uint32_t head) {
  const uint32_t absolute = step.first + row;
  // A full layer's are position-scaled, a sliding layer's not.
  const bool positionScaled = !data.variant.windowTokens;
  const double scale = positionScaled ? logScale(data.histories[lane] + step.depth(lane, row)) : 1.0;
  const auto prepared = [&](uint32_t count, double clip, auto value) {
    std::vector<double> values(count);
    for (uint32_t i = 0; i < count; ++i) values[i] = value(i);
    const double factor = clipFactor(values, clip);
    for (double &v : values) {
      v = bf16(float(v * factor));
      if (positionScaled) v = bf16(float(v * scale));
    }
    return values;
  };
  std::vector<double> queries = prepared(kHeadDimension, SPLASH_RELATIVE_ATTENTION_QK_CLIP, [&](uint32_t d) {
    return double(projection(lane, absolute, head * kHeadDimension + d)) * double(queryScale(head, d));
  });
  const std::vector<double> states = prepared(kStates, SPLASH_RELATIVE_ATTENTION_STATE_CLIP, [&](uint32_t k) {
    return double(projection(lane, absolute, kStateOffset + head * kStates + k)) * double(relativeScale(head, k));
  });
  // A rotated format's queries, turned as its keys are and rounded again.
  if (kv::rotated(data.layout.format)) {
    queries = test::rotate(queries);
    for (double &v : queries) v = bf16(float(v));
  }
  if (data.int8Queries) {
    float largest = 0;
    for (const double value : queries) largest = std::max(largest, float(std::fabs(value)));
    const test::Int8Block block = test::int8Block(largest);
    for (double &value : queries) value = double(test::int8Code(float(value), block)) * block.scale;
  }
  const double sink = projection(lane, absolute, kSinkOffset + head);
  const std::vector<Key> keys = keysOf(data, step, lane, row);
  std::vector<double> scores(keys.size());
  double maximum = sink;
  for (size_t i = 0; i < keys.size(); ++i) {
    double score = 0;
    const float *stored = &kv.keys[kv.index(head / kGroup, keys[i].token, 0)];
    for (uint32_t d = 0; d < kHeadDimension; ++d) score += queries[d] * stored[d];
    score /= std::sqrt(double(kHeadDimension));
    if (keys[i].distance < kExtent)
      for (uint32_t k = 0; k < kStates; ++k)
        score += states[k] * double(biasOf(keys[i].distance, k, data.fineBias));
    scores[i] = score;
    maximum = std::max(maximum, score);
  }
  double denominator = std::exp(sink - maximum);
  for (double &score : scores) {
    score = std::exp(score - maximum);
    denominator += score;
  }
  Reference result;
  for (size_t i = 0; i < keys.size(); ++i) {
    const double weight = scores[i] / denominator;
    const float *stored = &kv.values[kv.index(head / kGroup, keys[i].token, 0)];
    for (uint32_t d = 0; d < kHeadDimension; ++d) {
      const double value = stored[d];
      result.output[d] += weight * value;
      result.mass[d] += weight * std::fabs(value);
    }
  }
  // A rotated format's row turned back: each dimension of R^T y takes every
  // rotated dimension's error over sqrt(D).
  if (kv::rotated(data.layout.format)) {
    const std::vector<double> turned = test::unrotate(result.output);
    const double mass = std::accumulate(result.mass.begin(), result.mass.end(), 0.0) / std::sqrt(kHeadDimension);
    std::copy(turned.begin(), turned.end(), result.output.begin());
    result.mass.fill(mass);
  }
  return result;
}

// The rows of a step the reference checks: all of a short one's, and of a
// long one those of its first and last two tiles, those about the window's
// and the extent's ends, and a spread of the others.
std::vector<uint32_t> checkedRows(uint32_t position, uint32_t rows) {
  std::vector<uint32_t> checked;
  for (uint32_t row = 0; row < rows; ++row) {
    const uint32_t tile = row / kv::kAttentionTileRows, tiles = kv::attentionTiles(rows);
    const bool edge =
        tile < 2 || tile + 2 >= tiles || (position + row >= kExtent - 16 && position + row < kExtent + 16);
    if (rows <= 64 || edge || row % 13 == 0) checked.push_back(row);
  }
  return checked;
}

// Each checked output against the reference, gated by its head's gate: within
// the bf16 rounding of the probabilities (2^-9 of the mass, twice over) and of
// the attention row, both times the gate, and of the gated row. The kernel's
// FP16 biases (relative_attention_part.h: a weight off by a factor of at most
// e^(1/256) for biases of 8 to 16, e^(1/128) past 16, where a full layer's
// position scale takes a model's past 8K tokens, by 1.35 at 256K) have no term
// of their own. Returns the largest error in units of that bound.
double checkOutput(const Case &data, const Step &step, const std::string &what) {
  double largest = 0;
  for (uint32_t lane = 0; lane < data.lanes; ++lane) {
    // Every key a checked row attends: from the first row's window (a tree's
    // anchor's) to the step's last row's slot.
    const uint32_t position = data.histories[lane] + step.first;
    const StoredKv kv = stored(data, lane, windowStart(data.variant, position), position + step.laneRows[lane]);
    for (const uint32_t row : checkedRows(position, step.laneRows[lane]))
      for (uint32_t head = 0; head < kQueryHeads; ++head) {
        const Reference expected = reference(data, step, kv, lane, row, head);
        for (uint32_t d = 0; d < kHeadDimension; ++d) {
          const double gate = 1 / (1 + std::exp(-double(projection(lane, step.first + row,
                                                                   kGateOffset + head * kHeadDimension + d))));
          const double exact = expected.output[d] * gate;
          const double actual = bf16ToFloat(contents<uint16_t>(step.output)[step.outputIndex(lane, head, row, d)]);
          const double bound =
              gate * (expected.mass[d] / 256 + ulpBf16(float(expected.output[d]))) + ulpBf16(float(exact));
          const double error = std::fabs(actual - exact);
          if (!(std::isfinite(actual) && error <= bound))
            throw std::runtime_error(what + ": lane " + std::to_string(lane) + " row " +
                                     std::to_string(step.first + row) + " head " + std::to_string(head) +
                                     " dimension " + std::to_string(d) + " is " +
                                     std::to_string(actual) + ", the reference " + std::to_string(exact) +
                                     " (bound " + std::to_string(bound) + ")");
          largest = std::max(largest, error / bound);
        }
      }
  }
  return largest;
}

std::string label(kv::Format format, bool int8Queries) {
  return std::string(kv::formatName(format)) + (int8Queries ? " with INT8 queries" : "");
}
std::string describe(const Case &data, std::string_view phase) {
  std::string text = std::string(phase) + " " + label(data.layout.format, data.int8Queries) +
                     (data.variant.windowTokens ? " window " + std::to_string(data.variant.windowTokens)
                                                : " whole history, position-scaled");
  for (uint32_t lane = 0; lane < data.lanes; ++lane) text += " " + std::to_string(data.histories[lane]);
  return text;
}

// A prefill of `rows` rows after a cached prefix of `history` tokens, as one
// chunk, and again as the chunks `split` lists, each over the K/V its
// predecessors stored, at the device's splits and at `splits` a part: its
// stores and its every checked row.
void checkPrefill(metal::MetalBackend &backend, kv::Format format, bool int8Queries,
                  ops::RelativeAttentionVariant variant, uint32_t history, uint32_t rows,
                  std::vector<uint32_t> split = {}, std::vector<uint32_t> splits = {}) {
  const Case data = makeCase(backend, format, int8Queries, variant, 1, rows, {history});
  const std::string what = describe(data, "prefill") + " rows " + std::to_string(rows);
  double largest = 0;
  split.insert(split.begin(), rows);
  splits.insert(splits.begin(), 0);
  for (const uint32_t chunk : split)
    for (uint32_t first = 0; first < rows; first += chunk) {
      const uint32_t chunkRows = std::min(chunk, rows - first);
      const Step step =
          makeStep(backend, data, first, chunkRows, (chunkRows + kPageTokens - 1) / kPageTokens * kPageTokens);
      for (const uint32_t forced : splits) {
        run(backend, data, step,
            planOf(backend, data, step, ops::StepKind::Prefill, forced ? std::optional(forced) : std::nullopt));
        checkStore(data, step, what);
        largest = std::max(largest, checkOutput(data, step, what + " in chunks of " + std::to_string(chunk) +
                                                                " at " + std::to_string(forced) + " splits"));
      }
    }
  std::cout << what << (split.size() > 1 ? " and in chunks" : "") << ": " << data.poisoned
            << " table entries of NaNs below the window, largest error " << largest << " of its bound PASS\n";
}

// Chunks whose parts read their histories in passes of four pages, a dispatch
// each: one of two passes at their edge and a token to each side of it, two of
// more, and two sequences in a command, of eight passes and of one.
void checkPasses(metal::MetalBackend &backend, kv::Format format, bool int8Queries) {
  constexpr uint32_t kPassPages = 4, kRows = 37;
  double largest = 0;
  for (const std::vector<uint32_t> &histories :
       {std::vector<uint32_t>{219}, {218}, {220}, {478}, {1003}, {1003, 100}}) {
    const auto lanes = static_cast<uint32_t>(histories.size());
    const Case data = makeCase(backend, format, int8Queries, kFull, lanes, kRows, histories);
    const Step step = makeStep(backend, data, 0, kRows, (kRows + kPageTokens - 1) / kPageTokens * kPageTokens);
    const ops::RelativeAttentionPlan plan =
        planOf(backend, data, step, ops::StepKind::Prefill, std::nullopt, kPassPages);
    for (uint32_t s = 0; s < lanes; ++s) {
      const uint32_t pages = (histories[s] + kRows + kPageTokens - 1) / kPageTokens;
      require(plan.sequences()[s].passes == (pages < 2 * kPassPages ? 1 : pages / kPassPages) &&
                  (plan.sequences()[s].passes == 1 || plan.sequences()[s].splits == 1),
              "a chunk of few parts' waves reads its history in other passes than its pages fill");
    }
    run(backend, data, step, plan);
    const std::string what = describe(data, "prefill in passes");
    checkStore(data, step, what);
    largest = std::max(largest, checkOutput(data, step, what));
  }
  std::cout << "prefill in passes of " << kPassPages << " pages " << label(format, int8Queries) << ": largest error "
            << largest << " of its bound PASS\n";
}

// Lanes' blocks of `rows` rows as trees, lane by lane in turn: a chain, a
// branch off the third row that runs through the second tile, two children a
// row, and a random tree, so that a row's ancestors sit at the slots of rows
// other than their depths and its bias takes their depths' distances, and its
// log scale its depth's position.
std::vector<Tree> treesOf(uint32_t lanes, uint32_t rows) {
  std::vector<Tree> trees(lanes);
  for (uint32_t lane = 0; lane < lanes; ++lane)
    for (uint32_t row = 0; row < rows; ++row) {
      const uint32_t back = std::min(row, 1 + uint32_t((unit(seedOf(8, lane, row, 0)) + 1) * 2) % 4);
      trees[lane].parent.push_back(!row            ? 0
                                   : lane % 4 == 0 ? row - 1
                                   : lane % 4 == 1 ? (row == 8 ? 2 : row - 1)
                                   : lane % 4 == 2 ? (row - 1) / 2
                                                   : row - back);
    }
  return trees;
}

// A decode step over lanes of `bound` rows a lane (the step's lane cap), each
// holding laneRows of them as a decode step's proposer chooses, chains or
// trees (treesOf), at the device's splits and at `splits` a part: its stores,
// every checked row, and no row past a lane's rows written.
void checkDecode(metal::MetalBackend &backend, kv::Format format, bool int8Queries,
                 ops::RelativeAttentionVariant variant, std::span<const uint32_t> histories, uint32_t bound,
                 std::span<const uint32_t> laneRows, bool trees, std::vector<uint32_t> splits = {},
                 bool fineBias = false) {
  const auto count = uint32_t(histories.size());
  const Case data = makeCase(backend, format, int8Queries, variant, count, bound, {histories.begin(), histories.end()},
                             fineBias);
  const Step step = makeStep(backend, data, 0, bound, kPageTokens, trees ? treesOf(count, bound) : std::vector<Tree>{},
                             std::vector<uint32_t>(laneRows.begin(), laneRows.end()));
  std::string what = describe(data, trees ? "tree decode" : "decode") + (fineBias ? " of an F32 bias" : "") + " rows";
  for (const uint32_t rows : laneRows) what += " " + std::to_string(rows);
  what += " of " + std::to_string(bound);
  double largest = 0;
  splits.insert(splits.begin(), 0);
  for (const uint32_t forced : splits) {
    std::memset(step.output.contents(), 0, step.output.sizeBytes());
    run(backend, data, step,
        planOf(backend, data, step, ops::StepKind::Decode, forced ? std::optional(forced) : std::nullopt));
    const std::string at = what + " at " + std::to_string(forced) + " splits";
    checkStore(data, step, at);
    largest = std::max(largest, checkOutput(data, step, at));
    for (uint32_t lane = 0; lane < count; ++lane)
      for (uint32_t row = step.laneRows[lane]; row < bound; ++row)
        for (uint32_t head = 0; head < kQueryHeads; ++head)
          for (uint32_t d = 0; d < kHeadDimension; ++d)
            require(!contents<uint16_t>(step.output)[step.outputIndex(lane, head, row, d)],
                    at + ": a row past its lane's rows was written");
  }
  std::cout << what << (splits.size() > 1 ? " at " + std::to_string(splits.size()) + " split counts" : "")
            << ": largest error " << largest << " of its bound PASS\n";
}

// A sliding layer whose window holds a step's whole history attends as a full
// layer does, bit for bit, at one split count, as both read the same pages in
// the same splits: chains of lanes of the narrow cap's rows and trees of a
// verify block's rows after histories of none to 1015 tokens, and prompt
// chunks of 600 rows from position 0 and of 24 after 900, all within the
// window and short of the positions a full layer scales.
void checkWindowWithinHistory(metal::MetalBackend &backend, kv::Format format, bool int8Queries) {
  constexpr uint32_t kSplits = 2;
  const auto outputs = [&](ops::RelativeAttentionVariant variant, ops::StepKind kind, std::vector<uint32_t> histories,
                           uint32_t rows, bool trees) {
    const auto lanes = uint32_t(histories.size());
    const Case data = makeCase(backend, format, int8Queries, variant, lanes, rows, std::move(histories));
    const Step step =
        makeStep(backend, data, 0, rows, (rows + kPageTokens - 1) / kPageTokens * kPageTokens,
                 trees ? treesOf(lanes, rows) : std::vector<Tree>{});
    run(backend, data, step, planOf(backend, data, step, kind, kSplits));
    const auto *begin = contents<uint16_t>(step.output);
    return std::vector<uint16_t>(begin, begin + step.output.sizeBytes() / 2);
  };
  const auto same = [&](ops::StepKind kind, std::vector<uint32_t> histories, uint32_t rows, bool trees) {
    return outputs(kSliding, kind, histories, rows, trees) == outputs(kFull, kind, histories, rows, trees);
  };
  const std::vector<uint32_t> within{0, 31, 500, 1015, 1, 300, 700, 1008};
  require(same(ops::StepKind::Decode, within, kLaneRows, false),
          "a sliding layer's decode within its window differs from a full layer's");
  require(same(ops::StepKind::Decode, {0, 31, 500, 1008}, SPLASH_TARGET_VERIFY_ROWS, true),
          "a sliding layer's tree decode within its window differs from a full layer's");
  require(same(ops::StepKind::Prefill, {0}, 600, false) && same(ops::StepKind::Prefill, {900}, 24, false),
          "a sliding layer's prefill within its window differs from a full layer's");
  std::cout << "windows within the history " << label(format, int8Queries)
            << ": bit for bit a full layer's PASS\n";
}

// A row's bits are its own: each lane's output in a step of lanes of unequal
// rows, whatever rows its neighbours take, at one split count.
void checkNeighbours(metal::MetalBackend &backend, kv::Format format, bool int8Queries,
                     ops::RelativeAttentionVariant variant) {
  constexpr std::array<uint32_t, 4> kHistories{3, 1015, 2000, 8190};
  const auto outputs = [&](std::vector<uint32_t> laneRows) {
    const Case data = makeCase(backend, format, int8Queries, variant, 4, SPLASH_TARGET_VERIFY_ROWS,
                               {kHistories.begin(), kHistories.end()});
    const Step step = makeStep(backend, data, 0, SPLASH_TARGET_VERIFY_ROWS, kPageTokens,
                               treesOf(4, SPLASH_TARGET_VERIFY_ROWS), std::move(laneRows));
    run(backend, data, step, planOf(backend, data, step, ops::StepKind::Decode, 3));
    const uint64_t lane = step.outputIndex(1, 0, 0, 0);
    const auto *output = contents<uint16_t>(step.output);
    return std::vector<uint16_t>(output + lane, output + lane + 5 * kQueryHeads * kHeadDimension);
  };
  require(outputs({16, 5, 2, 3}) == outputs({1, 5, 16, 9}), "a lane's bits follow its neighbours' rows");
  std::cout << "a lane of 5 rows beside lanes of other rows " << label(format, int8Queries)
            << (variant.windowTokens ? " window" : " whole history") << ": the same bits PASS\n";
}

// The out-projection's Table16 of a decode step's rows and its sums, those
// the preparation of a plain input makes of the rows it wrote.
void checkTable(metal::MetalBackend &backend, kv::Format format, uint32_t bound, std::vector<uint32_t> splits) {
  constexpr uint32_t kLanes = 3, kWidthOut = kQueryHeads * kHeadDimension;
  const Case data = makeCase(backend, format, false, kSliding, kLanes, bound, {40, 1015, 2000});
  const Step step = makeStep(backend, data, 0, bound, kPageTokens);
  const uint32_t rows = kLanes * bound;
  const uint64_t tableBytes = ops::tableBytes(kWidthOut, uint64_t{ops::tableTiles(rows)} * GGUF_TABLE16_ROWS),
                 sumsBytes = ops::tableSumsBytes(ops::LinearInput::Table16, kWidthOut, rows);
  for (const uint32_t forced : splits) {
    const ops::LinearScratch written{zeroed(backend, tableBytes), zeroed(backend, sumsBytes), {}, {}},
        expected{zeroed(backend, tableBytes), zeroed(backend, sumsBytes), {}, {}};
    run(backend, data, step, planOf(backend, data, step, ops::StepKind::Decode, forced),
        {step.inputs.projection, step.output, ops::AttentionOutput::Every, written, ops::LinearInput::Table16});
    metal::CommandGraph graph;
    test::addReferencePreparation(graph, ops::LinearInput::Table16, step.output, expected.input, expected.sums,
                                  kWidthOut, ops::tableTiles(rows));
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    require(!std::memcmp(written.input.contents(), expected.input.contents(), tableBytes),
            "a decode step's table is not its rows'");
    // As values: the preparation's seed of a padding row, past the step's in
    // their last tile, is -0, where no producer writes.
    const auto *sums = contents<float>(written.sums);
    require(std::equal(sums, sums + sumsBytes / sizeof(float), contents<float>(expected.sums)),
            "a decode step's table sums are not its rows'");
  }
  std::cout << "Table16 of lanes of " << bound << " rows " << label(format, false) << " PASS\n";
}

// The plans: their kernels, parts, splits and dispatches on this device, and
// what they and the encoder refuse.
void checkPlans(const metal::MetalBackend &backend) {
  const ops::AttentionCalibration device = ops::KernelCalibration::of(backend.capabilities()).attention;
  const auto row = [&](uint32_t int8QueriesFromPages) {
    ops::AttentionCalibration calibration = device;
    calibration.int8QueriesFromPages = int8QueriesFromPages;
    return calibration;
  };
  const auto chunk = [](uint32_t history, uint32_t rows) {
    return ops::PagedAttention::chunkParams(history, rows, (rows + kPageTokens - 1) / kPageTokens * kPageTokens,
                                            (history + rows + kPageTokens - 1) / kPageTokens);
  };
  const std::array prompt{chunk(5000, 300)}, few{chunk(5000, 3)};
  const bool quads = device.matmulLanes == ops::MatmulLanes::Quads;
  const std::string pairs = quads ? "" : "_pairs";
  for (const kv::Format format :
       {kv::Format::Int8, kv::Format::BFloat16, kv::Format::Rotated8, kv::Format::RotatedK8V4, kv::Format::Rotated4}) {
    const kv::Layout layout = layoutOf(format);
    const std::string name(kv::formatFacts(format)->kernelPrefix);
    const ops::AttentionWorkspace sequence = RelativeAttention::sequenceWorkspace(layout);
    for (const auto variant : {kSliding, kFull}) {
      const std::string window = variant.windowTokens ? "_w1023" : "";
      const auto of = [&](std::span<const kv::ChunkedPrefillParams> sequences, uint32_t int8From, ops::StepKind step,
                          std::optional<uint32_t> splits = std::nullopt) {
        const auto count = static_cast<uint32_t>(sequences.size());
        const ops::AttentionWorkspace workspace =
            step == ops::StepKind::Decode
                ? RelativeAttention::stepWorkspace(layout, count)
                : ops::AttentionWorkspace{sequence.partialsBytes * count, sequence.statisticsBytes * count};
        return RelativeAttention::plan(sequences, layout, row(int8From), ops::Int8Activations::On, workspace, variant,
                                       step, splits);
      };
      // 300 rows are 900 fused rows, 29 parts a KV head.
      const ops::RelativeAttentionPlan chunks = of(prompt, ops::kNever, ops::StepKind::Prefill);
      require(chunks.pipeline() == "relative_attention_" + name + pairs + window &&
                  chunks.parts(chunks.sequences()[0]) == 29 && chunks.dispatches().size() == 1 &&
                  chunks.dispatches()[0].slots == 29 * kKvHeads * chunks.sequences()[0].splits,
              "a prompt chunk's plan is not its parts'");
      // INT8 queries score INT8 pages alone, in the quads layout alone: a row
      // of pairs that asks for them is refused.
      if (quads || format != kv::Format::Int8)
        require(of(prompt, 1, ops::StepKind::Prefill).pipeline() ==
                    "relative_attention_" + std::string(format == kv::Format::Int8 ? "q8q" : name) + pairs + window,
                "INT8 queries score INT8 pages alone");
      else
        rejects([&] { static_cast<void>(of(prompt, 1, ops::StepKind::Prefill)); },
                "no relative attention kernel scores INT8 queries",
                "a row of pairs planned INT8 queries, which no kernel of its lanes scores");
      require(of(few, ops::kNever, ops::StepKind::Prefill).sequences()[0].splits >= chunks.sequences()[0].splits,
              "fewer rows take fewer splits of one history");
      for (const uint32_t cap : {kLaneRows, uint32_t{SPLASH_TARGET_VERIFY_ROWS}}) {
        const std::array lanes{chunk(5000, cap), chunk(70, cap)};
        const ops::RelativeAttentionPlan step = of(lanes, ops::kNever, ops::StepKind::Decode);
        // 16 rows are 48 fused rows, two parts a KV head, which a dispatch before them stores the K/V of.
        require(step.pipeline() == "relative_attention_" + name + pairs + "_lanes" + window &&
                    step.parts(step.sequences()[0]) == (cap > kLaneRows ? 2 : 1) &&
                    step.storesApart() == (cap > kLaneRows) && step.dispatches().size() == 1,
                "a decode step's plan is not its lanes' parts'");
        // Every lane reads as many pages a split.
        const auto each = [&](size_t s) {
          const uint32_t pages = (lanes[s].committed_tokens + cap + kPageTokens - 1) / kPageTokens,
                         read = variant.windowTokens ? std::min(pages, kv::windowAttentionPages(kWindow)) : pages;
          return (read + step.sequences()[s].splits - 1) / step.sequences()[s].splits;
        };
        require(each(1) <= each(0), "a decode step's lanes read other pages a split");
        require(of(lanes, ops::kNever, ops::StepKind::Decode, 2).sequences()[0].splits == 2,
                "a forced split count gave way");
      }
    }
  }
  const kv::Layout layout = layoutOf(kv::Format::Int8);
  const ops::AttentionWorkspace capacity = RelativeAttention::sequenceWorkspace(layout);
  const auto plan = [&](std::span<const kv::ChunkedPrefillParams> sequences, ops::RelativeAttentionVariant variant,
                        ops::StepKind step, ops::AttentionWorkspace held) {
    return RelativeAttention::plan(sequences, layout, device, ops::Int8Activations::On, held, variant, step);
  };
  rejects([&] { static_cast<void>(plan(prompt, {.windowTokens = 512}, ops::StepKind::Prefill, capacity)); },
          "no relative attention kernel", "a window no layer attends was planned");
  for (const uint32_t cap : {kLaneRows + 1, uint32_t{SPLASH_TARGET_VERIFY_ROWS} + 1})
    rejects(
        [&] {
          const std::array steps{chunk(5000, kLaneRows), chunk(70, cap)};
          const auto lanes = cap > SPLASH_TARGET_VERIFY_ROWS ? std::span(steps).last(1) : std::span(steps);
          static_cast<void>(plan(lanes, kSliding, ops::StepKind::Decode, capacity));
        },
        "share a lane cap", "a decode step of lanes of other caps, or past a verify block, was planned");
  rejects([&] { static_cast<void>(plan(prompt, kSliding, ops::StepKind::Prefill, {1 << 20, 1 << 20})); },
          "holds no sequence's splits", "a chunk was planned into less than its parts take");
  kv::Layout wider = layout;
  wider.kvHeads = 4;
  rejects([&] { static_cast<void>(RelativeAttention::sequenceWorkspace(wider)); }, "no relative attention kernel",
          "a layout of other heads was accepted");
  // Before any buffer: relative attention writes every row.
  metal::CommandGraph graph;
  rejects(
      [&] {
        const ops::RelativeAttentionPlan planned = plan(prompt, kSliding, ops::StepKind::Prefill, capacity);
        static_cast<void>(RelativeAttention::addAttention(graph, planned, {}, {}, {}, prompt, {}, {}, {},
                                                          {{}, {}, ops::AttentionOutput::Last}));
      },
      "writes every row", "an attention of each sequence's last row was encoded");
  std::cout << "plans: kernels, parts and refusals PASS\n";
}

// A rotated format through a sample of the cases INT8 runs in full: prompt
// chunks past the window, the extent and 8192 positions, one in passes, and
// decode lanes, chains and trees of the narrow cap and of a verify block's
// rows, on either layer kind; a format of INT8 codes (rot8) a chunk and the
// decode lanes alone. Its parts are INT8's over expanded codes, so the sample
// checks the codes, the plane tile's steps and the turn back, and INT8's full
// set the parts; --all-formats runs every case for every format.
void checkRotatedSample(metal::MetalBackend &backend, kv::Format format) {
  constexpr std::array<uint32_t, 4> kTrees{3, 1015, 2000, 8190};
  constexpr std::array<uint32_t, 8> kWide{0, 1020, 1031, 9000, 3, 1015, 2000, 8190};
  constexpr std::array<uint32_t, 8> kEight{8, 8, 8, 8, 8, 8, 8, 8};
  constexpr std::array<uint32_t, 4> kSixteen{16, 16, 16, 16};
  const bool codes8 = test::keyBits(format) == 8 && test::valueBits(format) == 8;
  checkPrefill(backend, format, false, kSliding, 4103, 1100, {509});
  if (!codes8) {
    checkPrefill(backend, format, false, kSliding, 1023, 33, {}, {1, 2, 5});
    checkPrefill(backend, format, false, kFull, 8180, 100, {31}, {3});
    checkPasses(backend, format, false);
  }
  for (const auto variant : {kSliding, kFull}) {
    checkDecode(backend, format, false, variant, kWide, kLaneRows, kEight, true);
    if (codes8) continue;
    checkDecode(backend, format, false, variant, kTrees, SPLASH_TARGET_VERIFY_ROWS, kSixteen, true);
    checkDecode(backend, format, false, variant, kTrees, SPLASH_TARGET_VERIFY_ROWS,
                std::array<uint32_t, 4>{9, 1, 16, 12}, true, {1, 2});
  }
}

} // namespace

int main(int argc, char **argv) {
  try {
    const bool allFormats = argc == 3 && std::string_view(argv[2]) == "--all-formats";
    require(argc == 2 || allFormats, "usage: relative-attention METALLIB [--all-formats]");
    metal::MetalBackend backend(argv[1]);
    checkPlans(backend);
    const bool int8 = ops::KernelCalibration::of(backend.capabilities()).matmulLanes == ops::MatmulLanes::Quads;
    // INT8, with and without INT8 queries, and BF16; of the rotated formats
    // rot8 and rot4, whose codes hold rot-k8v4's keys' and values' widths,
    // through a sample of the cases (checkRotatedSample); every format
    // through every case with --all-formats.
    std::vector<std::pair<kv::Format, bool>> formats{{kv::Format::Int8, false},
                                                     {kv::Format::Int8, true},
                                                     {kv::Format::BFloat16, false},
                                                     {kv::Format::Rotated8, false},
                                                     {kv::Format::Rotated4, false}};
    if (allFormats) formats.insert(formats.end(), {kv::Format::RotatedK8V4, false});
    for (const auto &[format, int8Queries] : formats) {
      // INT8 queries run in the quads layout alone (no Apple9 GPU scores them).
      if (int8Queries && !int8) continue;
      if (kv::rotated(format) && !allFormats) {
        checkRotatedSample(backend, format);
        continue;
      }
      // Sliding layers: prompt chunks from position 0 and after cached
      // prefixes on either side of the window (its start's page entries of
      // NaNs), whose windows and extents coincide; a chunk again as several,
      // and few rows at more splits than one.
      checkPrefill(backend, format, int8Queries, kSliding, 0, 2048);
      for (const uint32_t history : {31U, 1000U, 1023U, 1024U, 1025U, 1056U})
        for (const uint32_t rows : {1U, 5U, 8U, 33U})
          checkPrefill(backend, format, int8Queries, kSliding, history, rows, {}, {1, 2, 5});
      checkPrefill(backend, format, int8Queries, kSliding, 4103, 1100, {509});
      checkPrefill(backend, format, int8Queries, kSliding, 1000, 13, {1, 3}, {3});
      // Full layers: from position 0 past the extent, after prefixes that
      // straddle it, and past 8192 positions, where the log scale grows.
      checkPrefill(backend, format, int8Queries, kFull, 0, 1300, {257});
      checkPrefill(backend, format, int8Queries, kFull, 1010, 40, {7}, {2, 7});
      checkPrefill(backend, format, int8Queries, kFull, 8180, 100, {31}, {3});
      checkPrefill(backend, format, int8Queries, kFull, 20000, 17, {}, {1, 4, 32});
      checkPasses(backend, format, int8Queries);
      // Decode steps, before, at and past the window and the extent, and past
      // 8192: chains of one to four lanes of the narrow cap's rows, and of a
      // row a lane (a cycle without a draft); trees of the narrow cap and of a
      // verify block's rows, whole and of fewer rows on the device; a lone
      // lane of a verify block's rows after a long history, a server's of
      // one lane (--max-concurrent-requests 1), whose workspace of one lane
      // caps its splits; a full batch of lanes at the same histories in
      // turn; and every split count, of rows on two pages, which at some are
      // two splits', each of which stores its own page's.
      for (const auto variant : {kSliding, kFull}) {
        constexpr std::array<uint32_t, 4> kHistories{0, 1020, 1031, 9000};
        constexpr std::array<uint32_t, 4> kTrees{3, 1015, 2000, 8190};
        constexpr std::array<uint32_t, 8> kEvery{0, 1020, 1031, 9000, 3, 1015, 2000, 8190};
        constexpr std::array<uint32_t, 4> kEight{8, 8, 8, 8}, kOne{1, 1, 1, 1}, kSixteen{16, 16, 16, 16};
        constexpr uint32_t kWide = SPLASH_TARGET_VERIFY_ROWS;
        for (uint32_t lanes = 1; lanes <= 4; ++lanes)
          checkDecode(backend, format, int8Queries, variant, std::span(kHistories).first(lanes), kLaneRows,
                      std::span(kEight).first(lanes), false);
        checkDecode(backend, format, int8Queries, variant, kHistories, kLaneRows, kOne, false, {1, 2});
        checkDecode(backend, format, int8Queries, variant, kTrees, kLaneRows, std::array<uint32_t, 4>{8, 1, 5, 3},
                    true);
        checkDecode(backend, format, int8Queries, variant, kTrees, kWide, kSixteen, true);
        checkDecode(backend, format, int8Queries, variant, kTrees, kWide, std::array<uint32_t, 4>{9, 1, 16, 12}, true);
        checkDecode(backend, format, int8Queries, variant, kTrees, kWide, std::array<uint32_t, 4>{16, 2, 3, 2}, true,
                    {}, true);
        checkDecode(backend, format, int8Queries, variant, std::array<uint32_t, 1>{20000}, kWide,
                    std::array<uint32_t, 1>{kWide}, true);
        checkDecode(backend, format, int8Queries, variant, test::tiled(kEvery, SPLASH_MAXIMUM_BATCH_WIDTH), kLaneRows,
                    test::tiled(kEight, SPLASH_MAXIMUM_BATCH_WIDTH), true);
        std::vector<uint32_t> splits(SPLASH_RELATIVE_ATTENTION_SPLITS);
        std::iota(splits.begin(), splits.end(), 1U);
        for (const uint32_t cap : {kLaneRows, kWide})
          checkDecode(backend, format, int8Queries, variant, std::array<uint32_t, 1>{4092}, cap,
                      std::array<uint32_t, 1>{cap}, true, splits);
        checkNeighbours(backend, format, int8Queries, variant);
      }
      checkWindowWithinHistory(backend, format, int8Queries);
    }
    for (const kv::Format format : {kv::Format::Int8, kv::Format::BFloat16})
      for (const uint32_t cap : {kLaneRows, uint32_t{SPLASH_TARGET_VERIFY_ROWS}})
        checkTable(backend, format, cap, {1, 4});
    std::cout << "relative attention PASS\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "relative attention FAIL: " << error.what() << "\n";
    return 1;
  }
}
