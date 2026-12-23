// Gemma 4 26B-A4B's attention kernels on the GPU, through the
// production encoders (ops::PagedAttention), against fp64 references:
//   - the sliding geometry (16 query heads over 8 KV heads of 256, a window of
//     the 1023 keys before each row, 1,024 with its own) and the full one (16
//     over a view of 2 heads of 512 in pages of 8 x 256, K = V), scores scaled
//     by 1 and no sinks: prefill chunks and decode lanes of up to a batch,
//     BF16 and INT8 pages, INT8 queries or not; pages below a sliding row's
//     window hold NaNs, so a read of one shows;
//   - their q/k/v prepares (attention_*_qkv_kv8_g2_f32, _kv2_g8_d512_view_f32):
//     weighted q/k RMS norms, the weightless v norm (of the v rows, of the raw
//     k rows with K = V), NeoX RoPE of 128 pairs, or of the first 64 of 256
//     (proportional: the rest pass through), the stores into page slots;
//   - the path commits of both (the view's on the base page), every byte
//     outside the moved rows unchanged;
//   - the RoPE tables of 128 pairs at theta 1e4 and of the full layers' 64
//     rotated pairs at 1e6 (model::proportionalInverseFrequencies).
// GPU only.
//   gemma4-attention-metal METALLIB
#include "HostKvExtents.hpp"
#include "LinearNumerics.hpp"
#include "NormReference.hpp"
#include "TestBuffers.hpp"
#include "TestChecks.hpp"
#include "TestFamilies.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/KvExtent.h"
#include "model/RopeScaling.hpp"
#include "ops/KernelCalibration.hpp"
#include "ops/LaneRows.hpp"
#include "ops/PagedAttention.hpp"
#include "ops/RoPE.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <span>
#include <string>
#include <vector>

namespace {

using namespace splash;
using test::HostKvExtents;
using test::bf16ToFloat;
using test::floatToBf16;
using test::require;
using test::ulpBf16;

constexpr uint32_t kPageTokens = kv::kPageTokens;
constexpr uint32_t kQueryHeads = 16;
// The layer under test is the second of a pool's two.
constexpr uint32_t kLayer = 1;

// One of the two geometries: its heads, the window of its variant, the pairs
// of its RoPE table's rows (RotaryPairs) and the half split of its heads
// (NeoX pairs (i, i + half)), K = V, and whether it is a view in 8 x 256 pages.
struct Geometry final {
  const char *name;
  uint32_t kvHeads, headDimension, windowTokens, rotaryPairs, rotaryHalf;
  bool sharedKv, view;
  [[nodiscard]] uint32_t group() const { return kQueryHeads / kvHeads; }
  [[nodiscard]] ops::AttentionVariant variant() const { return {.rotated = true, .windowTokens = windowTokens}; }
  [[nodiscard]] std::string suffix() const { return view ? "_kv2_g8_d512_view" : "_kv8_g2"; }
};
constexpr Geometry kSliding{"sliding", 8, 256, 1023, 128, 128, false, false};
constexpr Geometry kFull{"full", 2, 512, 0, 64, 256, true, true};

// The pool's pages: 8 heads of 256 in two layers; and the layout a geometry
// attends in (the view's: kv::Layout::baseView of Gemma's pool).
kv::Layout poolLayout(kv::Format format) {
  return {.attentionLayers = 2, .kvHeads = 8, .headDimension = 256, .format = format};
}
kv::Layout attentionLayout(const Geometry &g, kv::Format format) {
  kv::Layout layout = poolLayout(format);
  if (g.view) {
    layout.kvHeads = g.kvHeads;
    layout.headDimension = g.headDimension;
    layout.pageKvHeads = 8;
    layout.pageHeadDimension = 256;
  }
  require(layout.valid(), "invalid test layout");
  return layout;
}

float unit(uint64_t seed) {
  seed += 0x9e3779b97f4a7c15ULL;
  seed = (seed ^ (seed >> 30)) * 0xbf58476d1ce4e5b9ULL;
  seed = (seed ^ (seed >> 27)) * 0x94d049bb133111ebULL;
  seed ^= seed >> 31;
  return float(seed >> 40) / float(1U << 23) - 1.0f;
}
uint64_t seedOf(uint32_t kind, uint32_t lane, uint32_t head, uint32_t token, uint32_t dimension) {
  return ((((uint64_t{kind} * 9 + lane) * 64 + head) * 16384 + token) << 10) + dimension;
}

metal::MetalBuffer filled(metal::MetalBackend &backend, uint64_t bytes, int byte) {
  metal::MetalBuffer buffer = test::sharedBuffer(backend, std::max<uint64_t>(bytes, 1));
  std::memset(buffer.contents(), byte, buffer.sizeBytes());
  return buffer;
}
metal::MetalBuffer zeroed(metal::MetalBackend &backend, uint64_t bytes) { return filled(backend, bytes, 0); }
metal::MetalBuffer poisoned(metal::MetalBackend &backend, uint64_t bytes) { return filled(backend, bytes, 0xff); }
template <class T> T *contents(const metal::MetalBuffer &buffer) { return static_cast<T *>(buffer.contents()); }

// A head's elements inside a page's slab of the layer (the pool's slab is
// the view's head 0 slab: splash_kv_view_slab), as the kernels place them.
uint64_t keyIndex(const Geometry &g, uint32_t head, uint32_t token, uint32_t d) {
  return splash_kv_key_element(head, token % kPageTokens, d, g.headDimension);
}
uint64_t valueIndex(const Geometry &g, uint32_t head, uint32_t token, uint32_t d) {
  return splash_kv_value_element(head, token % kPageTokens, d, g.headDimension);
}

// ---------------------------------------------------------------- attention

struct Case final {
  Geometry g;
  kv::Layout layout;
  bool int8Queries;
  uint32_t lanes, rows;
  std::vector<uint32_t> histories;
  HostKvExtents pool;
  SplashKvLayer layer;
  std::vector<std::vector<uint32_t>> pages;
  std::vector<metal::MetalBuffer> tables;
  uint32_t poisonedEntries = 0;
  // The layer's place in its slot (kv::Layout::packedBase): its heads sit
  // after place x kvHeads view heads.
  uint32_t place = 0;

  [[nodiscard]] uint32_t page(uint32_t lane, uint32_t token) const { return pages[lane][token / kPageTokens]; }
  [[nodiscard]] double key(uint32_t lane, uint32_t kvHead, uint32_t token, uint32_t d) const {
    const uint32_t id = page(lane, token), head = kvHead + place * g.kvHeads;
    if (layout.format == kv::Format::BFloat16)
      return bf16ToFloat(pool.slab<uint16_t>(kLayer, SPLASH_KV_KEYS, id)[keyIndex(g, head, token, d)]);
    return double(pool.slab<int8_t>(kLayer, SPLASH_KV_KEYS, id)[keyIndex(g, head, token, d)]) *
           pool.slab<float>(kLayer, SPLASH_KV_KEY_SCALES, id)[splash_kv_scale_element(head, token % kPageTokens)];
  }
  [[nodiscard]] double value(uint32_t lane, uint32_t kvHead, uint32_t token, uint32_t d) const {
    const uint32_t id = page(lane, token), head = kvHead + place * g.kvHeads;
    if (layout.format == kv::Format::BFloat16)
      return bf16ToFloat(pool.slab<uint16_t>(kLayer, SPLASH_KV_VALUES, id)[valueIndex(g, head, token, d)]);
    return double(pool.slab<int8_t>(kLayer, SPLASH_KV_VALUES, id)[valueIndex(g, head, token, d)]) *
           pool.slab<float>(kLayer, SPLASH_KV_VALUE_SCALES, id)[splash_kv_scale_element(head, token % kPageTokens)];
  }
};

// Queries small enough that scores at scale 1 stay near unit spread.
float query(uint32_t lane, uint32_t head, uint32_t row, uint32_t d) {
  return bf16ToFloat(floatToBf16(0.12f * unit(seedOf(2, lane, head, row, d))));
}

uint32_t windowStart(const Geometry &g, uint32_t position) {
  return g.windowTokens && position > g.windowTokens ? position - g.windowTokens : 0;
}

// Every lane's history and rows written into its pages as the store would
// leave them (the attention reads the rows' K/V from the pages); a sliding
// lane's pages wholly below its first row's window are a page of NaNs.
// At place `place` of the slot (kv::Layout::packedBase) the layer's heads
// move by place x kvHeads, every other byte of its pages a NaN where a format
// has one (INT8 scales, BF16 elements), so a read of the other place shows.
Case makeCase(metal::MetalBackend &backend, const Geometry &g, kv::Format format, bool int8Queries, uint32_t rows,
              std::vector<uint32_t> histories, uint32_t place = 0) {
  const auto lanes = uint32_t(histories.size());
  uint32_t allPages = 1;
  std::vector<uint32_t> counts(lanes);
  for (uint32_t lane = 0; lane < lanes; ++lane) allPages += counts[lane] = (histories[lane] + rows + 31) / 32;
  const auto spread = HostKvExtents::spread(allPages + 2);
  const std::vector<uint32_t> ids = HostKvExtents::mixedPages(spread, allPages, histories[0] + rows + lanes);
  Case data{g, attentionLayout(g, format), int8Queries, lanes, rows, histories,
            HostKvExtents(backend, poolLayout(format), spread.extentPages, spread.extents), {}, {}, {}, 0};
  data.layer = data.pool.layer(kLayer);
  data.place = place;
  data.layer.offset |= place;
  const bool quantized = format == kv::Format::Int8;
  const uint32_t nan = ids.back();
  const auto poison = [&](uint32_t id) {
    for (uint32_t tensor = SPLASH_KV_KEYS; tensor <= SPLASH_KV_VALUE_SCALES; ++tensor) {
      const auto bytes = data.pool.layerSpans(id, kLayer)[tensor];
      if (tensor % 2 == 0 && quantized)
        std::fill(bytes.begin(), bytes.end(), std::byte{0x7f});
      else
        for (size_t at = 0; at + 4 <= bytes.size(); at += 4) {
          const uint32_t bits = tensor % 2 ? 0x7fc00000u : 0x7fc07fc0u;
          std::memcpy(bytes.data() + at, &bits, 4);
        }
    }
  };
  poison(nan);
  for (uint32_t lane = 0, first = 0; lane < lanes; first += counts[lane++]) {
    data.pages.emplace_back(ids.begin() + first, ids.begin() + first + counts[lane]);
    std::vector<uint32_t> table = data.pages[lane];
    if (g.windowTokens)
      for (uint32_t p = 0; p < windowStart(g, histories[lane]) / kPageTokens; ++p, ++data.poisonedEntries) table[p] = nan;
    data.tables.push_back(zeroed(backend, table.size() * sizeof(SplashKvPage)));
    data.pool.writeTable(table, data.tables.back());
    // A view's other place holds another layer's K/V (seeds 5 and 6, larger
    // scales): a read of it parts from the reference.
    for (uint32_t token = 0; token < histories[lane] + rows; ++token)
      for (uint32_t at = 0; at < (g.view ? 2U : 1U); ++at)
      for (uint32_t kvHead = 0; kvHead < g.kvHeads; ++kvHead) {
        const uint32_t id = data.page(lane, token), head = kvHead + at * g.kvHeads;
        const bool own = at == place;
        if (quantized) {
          const uint64_t scale = splash_kv_scale_element(head, token % kPageTokens);
          data.pool.slab<float>(kLayer, SPLASH_KV_KEY_SCALES, id)[scale] =
              (own ? 0.012f : 0.05f) * (1 + float((token + kvHead) % 9) / 16);
          data.pool.slab<float>(kLayer, SPLASH_KV_VALUE_SCALES, id)[scale] =
              (own ? 0.008f : 0.03f) * (1 + float((token * 5 + kvHead) % 11) / 16);
        }
        // The same values at either place.
        for (uint32_t d = 0; d < g.headDimension; ++d) {
          const float key = unit(seedOf(own ? 3 : 5, lane, kvHead, token, d)),
                      value = unit(seedOf(own ? 4 : 6, lane, kvHead, token, d));
          if (quantized) {
            data.pool.slab<int8_t>(kLayer, SPLASH_KV_KEYS, id)[keyIndex(g, head, token, d)] = int8_t(std::lround(127 * key));
            data.pool.slab<int8_t>(kLayer, SPLASH_KV_VALUES, id)[valueIndex(g, head, token, d)] =
                int8_t(std::lround(127 * value));
          } else {
            data.pool.slab<uint16_t>(kLayer, SPLASH_KV_KEYS, id)[keyIndex(g, head, token, d)] = floatToBf16(key);
            data.pool.slab<uint16_t>(kLayer, SPLASH_KV_VALUES, id)[valueIndex(g, head, token, d)] = floatToBf16(value);
          }
        }
      }
  }
  return data;
}

// The fp64 attention of a lane's row and query head: scale 1, no sink.
void reference(const Case &data, uint32_t lane, uint32_t row, uint32_t head, std::vector<double> &output,
               std::vector<double> &mass) {
  const Geometry &g = data.g;
  const uint32_t position = data.histories[lane] + row, kvHead = head / g.group();
  const uint32_t start = windowStart(g, position);
  std::vector<double> queries(g.headDimension);
  for (uint32_t d = 0; d < g.headDimension; ++d) queries[d] = query(lane, head, row, d);
  if (data.int8Queries) {
    float largest = 0;
    for (const double value : queries) largest = std::max(largest, float(std::fabs(value)));
    const test::Int8Block block = test::int8Block(largest);
    for (double &value : queries) value = double(test::int8Code(float(value), block)) * block.scale;
  }
  std::vector<double> scores(position + 1 - start);
  double maximum = -INFINITY;
  for (uint32_t token = start; token <= position; ++token) {
    double score = 0;
    for (uint32_t d = 0; d < g.headDimension; ++d) score += queries[d] * data.key(lane, kvHead, token, d);
    scores[token - start] = score;
    maximum = std::max(maximum, score);
  }
  double denominator = 0;
  for (double &score : scores) denominator += score = std::exp(score - maximum);
  output.assign(g.headDimension, 0);
  mass.assign(g.headDimension, 0);
  for (uint32_t token = start; token <= position; ++token) {
    const double weight = scores[token - start] / denominator;
    for (uint32_t d = 0; d < g.headDimension; ++d) {
      const double value = data.value(lane, kvHead, token, d);
      output[d] += weight * value;
      mass[d] += weight * std::fabs(value);
    }
  }
}

// One attention of a case's rows: staged queries [lane][KV head][row][query
// head in group][dimension], the plan's split and reduce, every output row
// against the reference within the bf16 bound of attention_variants; the
// layer at `place` of its slot (kv::Layout::packedBase). Returns the output.
std::vector<uint16_t> checkAttention(metal::MetalBackend &backend, const Geometry &g, kv::Format format,
                                     bool int8Queries, uint32_t rows, const std::vector<uint32_t> &histories,
                                     uint32_t place = 0) {
  const Case data = makeCase(backend, g, format, int8Queries, rows, histories, place);
  const uint32_t stride = (rows + kPageTokens - 1) / kPageTokens * kPageTokens;
  const uint32_t width = kQueryHeads * g.headDimension;
  const metal::MetalBuffer queries = zeroed(backend, uint64_t{data.lanes} * g.kvHeads * stride * g.group() * g.headDimension * 2);
  const metal::MetalBuffer output = poisoned(backend, uint64_t{data.lanes} * rows * width * 2);
  const metal::MetalBuffer layoutRows = zeroed(backend, uint64_t{data.lanes} * sizeof(SplashLaneRows));
  std::vector<kv::ChunkedPrefillParams> sequences;
  std::vector<ops::AttentionHistory> attended;
  for (uint32_t lane = 0; lane < data.lanes; ++lane) {
    contents<SplashLaneRows>(layoutRows)[lane] = {lane * rows, rows};
    sequences.push_back(ops::PagedAttention::chunkParams(histories[lane], rows, stride, uint32_t(data.pages[lane].size())));
    attended.push_back({data.layer, {}});
    for (uint32_t row = 0; row < rows; ++row)
      for (uint32_t head = 0; head < kQueryHeads; ++head)
        for (uint32_t d = 0; d < g.headDimension; ++d)
          contents<uint16_t>(queries)[(((uint64_t{lane} * g.kvHeads + head / g.group()) * stride + row) * g.group() +
                                       head % g.group()) *
                                          g.headDimension +
                                      d] = floatToBf16(query(lane, head, row, d));
  }
  // One row of one lane is a decode step's, which the full layers' one-row split takes.
  const bool oneRow = rows == 1 && data.lanes == 1;
  const ops::AttentionPlan plan = ops::PagedAttention::plan(
      sequences, kQueryHeads, data.layout, test::attentionRow(int8Queries ? 1U : ops::kNever), ops::Int8Activations::On,
      ops::PagedAttention::workspace(data.lanes * ops::kAttentionSequenceSplits, kQueryHeads, data.layout),
      oneRow ? ops::StepKind::Decode : ops::StepKind::Prefill, g.variant());
  const std::string f = format == kv::Format::Int8 ? "q8" : "bf16";
  const std::string window = g.windowTokens ? "_w" + std::to_string(g.windowTokens) : "";
  require(!plan.sinks && plan.splitPipeline() == "attention_" + (int8Queries ? std::string("q8q") : f) + "_split" +
                                                     g.suffix() + window +
                                                     (oneRow && g.view && !int8Queries ? "_r1" : "") &&
              plan.reducePipeline() == "attention_reduce" + g.suffix() + window,
          std::string(g.name) + ": the plan names another geometry's kernels");
  const metal::MetalBuffer partials = poisoned(backend, plan.workspace().partialsBytes);
  const metal::MetalBuffer statistics = poisoned(backend, plan.workspace().statisticsBytes);
  metal::CommandGraph graph;
  const ops::AttentionRows attentionRows{layoutRows, data.lanes * rows};
  if (plan.stepSplits()) ops::PagedAttention::addStepSplits(graph, plan, attentionRows);
  ops::PagedAttention::addAttention(graph, plan, queries, partials, statistics, sequences,
                                    ops::laneTable({data.tables}), attended, attentionRows, {{}, output});
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  std::string what = std::string(g.name) + " " + std::string(kv::formatName(format)) +
                     (int8Queries ? " INT8 queries" : "") + " rows " + std::to_string(rows) + " histories";
  for (const uint32_t history : histories) what += " " + std::to_string(history);
  if (place) what += " place " + std::to_string(place);
  double largest = 0;
  std::vector<double> expected, mass;
  for (uint32_t lane = 0; lane < data.lanes; ++lane)
    for (uint32_t row = 0; row < rows; ++row) {
      if (rows > 64 && row % 7 && row + 2 < rows && row > 33) continue;
      for (uint32_t head = 0; head < kQueryHeads; ++head) {
        reference(data, lane, row, head, expected, mass);
        for (uint32_t d = 0; d < g.headDimension; ++d) {
          const double actual = bf16ToFloat(contents<uint16_t>(output)[((uint64_t{lane} * rows + row) * kQueryHeads + head) *
                                                                          g.headDimension +
                                                                      d]);
          const double bound = mass[d] / 256 + ulpBf16(float(expected[d]));
          const double error = std::fabs(actual - expected[d]);
          if (!(std::isfinite(actual) && error <= bound))
            throw std::runtime_error(what + ": lane " + std::to_string(lane) + " row " + std::to_string(row) + " head " +
                                     std::to_string(head) + " dimension " + std::to_string(d) + " is " +
                                     std::to_string(actual) + ", the reference " + std::to_string(expected[d]));
          largest = std::max(largest, error / bound);
        }
      }
    }
  std::cout << what << ": " << data.poisonedEntries << " NaN entries below the window, largest error " << largest
            << " of its bound PASS\n";
  const auto *first = contents<uint16_t>(output);
  return {first, first + uint64_t{data.lanes} * rows * width};
}

// The full layer at either place of a packed slot (kv::Layout::packedBase)
// attends bit for bit as at place 0, the other place holding another
// layer's K/V.
void checkPackedPlaces(metal::MetalBackend &backend, kv::Format format, bool int8Queries, uint32_t rows,
                       const std::vector<uint32_t> &histories) {
  const std::vector<uint16_t> first = checkAttention(backend, kFull, format, int8Queries, rows, histories, 0);
  const std::vector<uint16_t> second = checkAttention(backend, kFull, format, int8Queries, rows, histories, 1);
  require(first == second, std::string("packed places: ") + std::string(kv::formatName(format)) +
                               " place 1's attention is not bit-identical to place 0's");
  std::cout << "packed places " << kv::formatName(format) << (int8Queries ? " INT8 queries" : "") << " rows " << rows
            << ": " << first.size() << " output elements bit-identical PASS\n";
}

// ---------------------------------------------------------------- prepare

// The q/k/v prepare of `lanes` sequences of `rows` rows after 100 x lane
// tokens, against fp64: q and k the weighted RMS norm rounded to bf16, then
// NeoX pairs (p, p + half) for p < rotaryPairs rotated by the row's table
// entry, the rest as normed; v the weightless RMS norm of its v row (of the
// raw k row with K = V), unrotated. Queries staged, K/V in their page slots.
// At `place` of the slot (kv::Layout::packedBase) the K/V go to the view
// heads after place x kvHeads, the other place's bytes untouched. Returns
// the stored heads' bytes, page by page, tensor by tensor.
std::vector<std::byte> checkPrepare(metal::MetalBackend &backend, const Geometry &g, kv::Format format, bool verify,
                                    uint32_t place = 0) {
  const kv::Layout layout = attentionLayout(g, format);
  const bool int8 = format == kv::Format::Int8;
  const uint32_t lanes = verify ? 3 : 1, rows = verify ? ops::kNarrowLaneRows : 37, stride = verify ? kPageTokens : 64;
  const uint32_t D = g.headDimension, kvRows = g.sharedKv ? 1 : 2;
  const uint32_t packedWidth = (kQueryHeads + kvRows * g.kvHeads) * D;
  require(packedWidth == ops::PagedAttention::packedRowWidth(kQueryHeads, layout), "packed width");
  const metal::MetalBuffer packed = zeroed(backend, uint64_t{lanes} * rows * packedWidth * 2);
  const metal::MetalBuffer ropeCos = zeroed(backend, uint64_t{lanes} * rows * g.rotaryPairs * 4);
  const metal::MetalBuffer ropeSin = zeroed(backend, ropeCos.sizeBytes());
  const metal::MetalBuffer queries = zeroed(backend, uint64_t{lanes} * kQueryHeads * stride * D * 2);
  uint64_t seed = (g.view ? 300 : 400) + (verify ? 1 : 0) + (int8 ? 10 : 0);
  for (uint64_t i = 0; i < packed.sizeBytes() / 2; ++i) contents<uint16_t>(packed)[i] = floatToBf16(2 * unit(seed++ << 20));
  for (uint64_t i = 0; i < ropeCos.sizeBytes() / 4; ++i) {
    const double angle = 3.14159265358979 * unit(seed++ << 20);
    contents<float>(ropeCos)[i] = float(std::cos(angle));
    contents<float>(ropeSin)[i] = float(std::sin(angle));
  }
  const auto weight = [&](uint32_t) { return float(1.0 + 0.3 * unit(seed++ << 20)); };
  const ops::NormWeights queryNorm = test::makeNormWeights(backend, D, true, weight);
  const ops::NormWeights keyNorm = test::makeNormWeights(backend, D, true, weight);
  const ops::NormWeights ones = test::makeNormWeights(backend, D, true, [](uint32_t) { return 1.0f; });
  std::vector<kv::ChunkedPrefillParams> sequences;
  const metal::MetalBuffer layoutRows = zeroed(backend, uint64_t{lanes} * sizeof(SplashLaneRows));
  uint32_t allPages = 0;
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    sequences.push_back(ops::PagedAttention::chunkParams(100 * lane, rows, stride, (100 * lane + rows + 31) / 32));
    contents<SplashLaneRows>(layoutRows)[lane] = {lane * rows, rows};
    allPages += sequences.back().page_table_entries;
  }
  const auto spread = HostKvExtents::spread(allPages);
  HostKvExtents pool(backend, poolLayout(format), spread.extentPages, spread.extents);
  std::vector<std::vector<uint32_t>> pageIds;
  std::vector<metal::MetalBuffer> tables;
  for (uint32_t lane = 0, first = 0; lane < lanes; first += sequences[lane++].page_table_entries) {
    pageIds.emplace_back(sequences[lane].page_table_entries);
    std::iota(pageIds.back().begin(), pageIds.back().end(), first);
    tables.push_back(zeroed(backend, uint64_t{sequences[lane].page_table_entries} * sizeof(SplashKvPage)));
    pool.writeTable(pageIds.back(), tables.back());
  }
  metal::CommandGraph graph;
  SplashKvLayer layer = pool.layer(0);
  layer.offset |= place;
  ops::PagedAttention::addProjection(graph, packed, queryNorm, keyNorm, ropeCos, ropeSin, queries, layer,
                                     ops::laneTable({tables}), sequences, {layoutRows, lanes * rows}, kQueryHeads, layout, g.variant());
  const std::string kernel = ops::PagedAttention::projectionKernel(kQueryHeads, layout, g.variant(), true);
  require(graph.dispatches().size() == 1 && graph.dispatches()[0].pipelineName == kernel &&
              kernel == std::string("attention_") + (int8 ? "q8" : "bf16") + "_qkv" + g.suffix() + "_f32",
          std::string(g.name) + ": the prepare runs another kernel");
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  const auto stored = [&](uint32_t lane, uint32_t row, bool value, uint32_t kvHead, uint32_t d) {
    const uint32_t token = sequences[lane].committed_tokens + row, id = pageIds[lane][token / 32];
    const uint32_t head = kvHead + place * g.kvHeads;
    const uint64_t index = value ? valueIndex(g, head, token, d) : keyIndex(g, head, token, d);
    if (!int8)
      return std::pair{double(bf16ToFloat(pool.slab<uint16_t>(0, value ? SPLASH_KV_VALUES : SPLASH_KV_KEYS, id)[index])),
                       0.0};
    const double scale = pool.slab<float>(0, value ? SPLASH_KV_VALUE_SCALES : SPLASH_KV_KEY_SCALES,
                                          id)[splash_kv_scale_element(head, token % 32)];
    return std::pair{double(pool.slab<int8_t>(0, value ? SPLASH_KV_VALUES : SPLASH_KV_KEYS, id)[index]) * scale, scale};
  };
  for (uint32_t lane = 0; lane < lanes; ++lane)
    for (uint32_t row = 0; row < rows; ++row) {
      const uint16_t *packedRow = contents<uint16_t>(packed) + (uint64_t{lane} * rows + row) * packedWidth;
      const uint64_t rope = (uint64_t{lane} * rows + row) * g.rotaryPairs;
      for (uint32_t head = 0; head < kQueryHeads + g.kvHeads; ++head) {
        const bool isQuery = head < kQueryHeads;
        const uint32_t h = isQuery ? head : head - kQueryHeads;
        const uint16_t *source = packedRow + (isQuery ? h : kQueryHeads + h) * D;
        const uint16_t *out = contents<uint16_t>(queries) +
                              (((uint64_t{lane} * g.kvHeads + h / g.group()) * stride + row) * g.group() + h % g.group()) * D;
        const std::vector<double> normalized = test::rmsNorm(source, isQuery ? queryNorm : keyNorm, D);
        const auto output = [&](uint32_t d) {
          return isQuery ? std::pair{double(bf16ToFloat(out[d])), 0.0} : stored(lane, row, false, h, d);
        };
        for (uint32_t pair = 0; pair < g.rotaryHalf; ++pair) {
          const double first = bf16ToFloat(floatToBf16(float(normalized[pair])));
          const double second = bf16ToFloat(floatToBf16(float(normalized[pair + g.rotaryHalf])));
          double halves[2] = {first, second};
          if (pair < g.rotaryPairs) {
            const double c = contents<float>(ropeCos)[rope + pair], s = contents<float>(ropeSin)[rope + pair];
            halves[0] = first * c - second * s;
            halves[1] = second * c + first * s;
          }
          for (uint32_t half = 0; half < 2; ++half) {
            const auto [actual, scale] = output(pair + half * g.rotaryHalf);
            require(std::fabs(actual - halves[half]) <= ulpBf16(float(halves[half])) +
                                                             ulpBf16(float(std::max(std::fabs(first), std::fabs(second)))) +
                                                             0.51 * scale,
                    std::string(g.name) + ": the prepare's " + (isQuery ? "query" : "key") + " differs from fp64 at pair " +
                        std::to_string(pair) + (pair < g.rotaryPairs ? " (rotated)" : " (unrotated)"));
          }
        }
        if (!isQuery) {
          // The value: the weightless norm of its v row, or of the raw k row.
          const uint16_t *valueSource = g.sharedKv ? source : packedRow + (kQueryHeads + g.kvHeads + h) * D;
          const std::vector<double> value = test::rmsNorm(valueSource, ones, D);
          for (uint32_t d = 0; d < D; ++d) {
            const auto [actual, scale] = stored(lane, row, true, h, d);
            require(std::fabs(actual - value[d]) <= ulpBf16(float(value[d])) + 0.51 * scale,
                    std::string(g.name) + ": the prepare's value is not the weightless norm of its row");
          }
        }
      }
    }
  // The place's heads' bytes, and the rest of each view page as it was (zero).
  std::vector<std::byte> own;
  const uint64_t slabElements = uint64_t{kPageTokens} * g.kvHeads * D, element = int8 ? 1 : 2;
  for (const std::vector<uint32_t> &ids : pageIds)
    for (const uint32_t id : ids)
      for (uint32_t tensor = SPLASH_KV_KEYS; tensor <= SPLASH_KV_VALUE_SCALES; ++tensor) {
        const std::span<std::byte> bytes = pool.layerSpans(id, 0)[tensor];
        if (bytes.empty()) continue;
        const bool scales = tensor % 2;
        const uint64_t size = g.view ? (scales ? uint64_t{kPageTokens} * g.kvHeads * 4 : slabElements * element)
                                     : bytes.size();
        const uint64_t begin = g.view ? place * size : 0;
        own.insert(own.end(), bytes.begin() + begin, bytes.begin() + begin + size);
        for (uint64_t at = 0; at < bytes.size(); ++at)
          require((at >= begin && at < begin + size) || bytes[at] == std::byte{0},
                  std::string(g.name) + ": the prepare wrote outside its place");
      }
  std::cout << "prepare " << g.name << " " << kv::formatName(format) << (verify ? " lanes" : " chunk")
            << (place ? " place " + std::to_string(place) : std::string()) << " PASS\n";
  return own;
}

// ---------------------------------------------------------------- commit

// Two lanes' decode rows stored at the slots after committed[lane], paths
// accepted, committed through the layout's commit kernel in both layers;
// after it each path's row at depth k sits at committed + k in every head
// of the geometry, and every other byte of every extent is as it was.
// Packed (kv::Layout::packedBase): the base page's commit of both places'
// view heads at once (kv::Layout::pageLayout), 4 of 512.
void checkCommit(metal::MetalBackend &backend, const Geometry &g, kv::Format format, bool packed = false) {
  kv::Layout layout = attentionLayout(g, format);
  if (packed) layout.kvHeads *= 2;
  require(layout.valid(), "invalid commit layout");
  const bool int8 = format == kv::Format::Int8;
  const std::array<uint32_t, 2> committed{30, 61}, paths{0b10101101u, 0b11u};
  const uint32_t laneRows = 8;
  const auto spread = HostKvExtents::spread(8);
  HostKvExtents pool(backend, poolLayout(format), spread.extentPages, spread.extents);
  std::vector<std::vector<uint32_t>> ids{{5, 1}, {2, 7, 0}};
  std::vector<metal::MetalBuffer> tables;
  for (uint32_t lane = 0; lane < 2; ++lane) {
    tables.push_back(zeroed(backend, ids[lane].size() * sizeof(SplashKvPage)));
    pool.writeTable(ids[lane], tables.back());
  }
  // Random bytes everywhere, the sentinels of what must not move: each at
  // most 0x7e, so that no F32 scale or bf16 element is a NaN, whose payload a
  // GPU copy may canonicalize.
  uint64_t seed = g.view ? 900 : 800;
  for (uint32_t e = 0; e < pool.extentCount(); ++e)
    for (std::byte &b : pool.bytes(e)) b = std::byte(uint8_t((unit(seed++ << 8) + 1.0f) * 63.0f));
  std::vector<std::vector<std::byte>> before;
  for (uint32_t e = 0; e < pool.extentCount(); ++e) before.emplace_back(pool.bytes(e).begin(), pool.bytes(e).end());
  // The host's commit of the same rows on the copy `expected`, as the kernel
  // moves them (kv_path_commit.h): element by element at the geometry's
  // places, in depth order.
  std::vector<std::vector<std::byte>> expected = before;
  const uint64_t element = int8 ? 1 : 2;
  const auto at = [&](std::vector<std::vector<std::byte>> &extents, uint32_t layer, uint32_t tensor, uint32_t page,
                      uint64_t index, uint64_t size) {
    std::byte *slab = pool.slab<std::byte>(layer, tensor, page);
    const uint32_t extent = page / pool.extentPages();
    const uint64_t offset = uint64_t(slab - pool.bytes(extent).data()) + index * size;
    return extents[extent].data() + offset;
  };
  for (uint32_t lane = 0; lane < 2; ++lane)
    for (uint32_t layer = 0; layer < 2; ++layer)
      for (uint32_t head = 0; head < layout.kvHeads; ++head)
        for (uint32_t depth = 0, rows = paths[lane]; rows; ++depth, rows &= rows - 1) {
          const auto row = uint32_t(std::countr_zero(rows));
          if (row == depth) continue;
          const uint32_t from = committed[lane] + row, to = committed[lane] + depth;
          const uint32_t fromPage = ids[lane][from / 32], toPage = ids[lane][to / 32];
          for (uint32_t d = 0; d < g.headDimension; ++d) {
            std::memcpy(at(expected, layer, SPLASH_KV_KEYS, toPage, keyIndex(g, head, to, d), element),
                        at(expected, layer, SPLASH_KV_KEYS, fromPage, keyIndex(g, head, from, d), element), element);
            std::memcpy(at(expected, layer, SPLASH_KV_VALUES, toPage, valueIndex(g, head, to, d), element),
                        at(expected, layer, SPLASH_KV_VALUES, fromPage, valueIndex(g, head, from, d), element), element);
          }
          if (int8)
            for (const uint32_t tensor : {SPLASH_KV_KEY_SCALES, SPLASH_KV_VALUE_SCALES})
              std::memcpy(at(expected, layer, tensor, toPage, splash_kv_scale_element(head, to % 32), 4),
                          at(expected, layer, tensor, fromPage, splash_kv_scale_element(head, from % 32), 4), 4);
        }
  const metal::MetalBuffer pathBuffer = zeroed(backend, sizeof(paths));
  std::memcpy(pathBuffer.contents(), paths.data(), sizeof(paths));
  metal::CommandGraph graph;
  ops::PagedAttention::addPathCommit(graph, layout, 2, pool.extentPages(), ops::laneTable({tables}), committed, laneRows, pathBuffer);
  const std::string kernel = ops::PagedAttention::pathCommitKernel(layout);
  require(graph.dispatches().size() == 1 && graph.dispatches()[0].pipelineName == kernel &&
              kernel == std::string("attention_") + (int8 ? "q8" : "bf16") + "_commit" +
                            (packed ? "_kv4_d512_view" : g.view ? "_kv2_d512_view" : "_kv8"),
          std::string(g.name) + ": the commit runs another kernel");
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  for (uint32_t e = 0; e < pool.extentCount(); ++e)
    require(!std::memcmp(pool.bytes(e).data(), expected[e].data(), expected[e].size()),
            std::string(g.name) + " " + std::string(kv::formatName(format)) +
                ": the commit's extents differ from the host's moves of the path rows");
  std::cout << "path commit " << g.name << (packed ? " packed (both places)" : "") << " " << kv::formatName(format)
            << " PASS\n";
}

// ---------------------------------------------------------------- RoPE

void checkRopeTable(metal::MetalBackend &backend, bool full) {
  const uint32_t pairs = full ? 64 : 128;
  const std::vector<uint32_t> positions{0, 1, 511, 1023, 1024, 4097, 262143};
  const auto rows = uint32_t(positions.size());
  const metal::MetalBuffer targetPositions = zeroed(backend, rows * 3 * 4);
  for (uint32_t row = 0; row < rows; ++row) std::fill_n(contents<uint32_t>(targetPositions) + row * 3, 3, positions[row]);
  const metal::MetalBuffer inverse = zeroed(backend, pairs * 4);
  if (full)
    model::proportionalInverseFrequencies(1.0e6F, 256, 64, {}, {contents<float>(inverse), pairs});
  else
    model::rotaryInverseFrequencies(1.0e4F, pairs, {}, {contents<float>(inverse), pairs});
  const metal::MetalBuffer cosine = zeroed(backend, rows * pairs * 4), sine = zeroed(backend, cosine.sizeBytes());
  const metal::MetalBuffer draft = zeroed(backend, SPLASH_DRAFT_ROPE_PAIRS * 4);
  metal::CommandGraph graph;
  ops::RoPE::addTables(graph, targetPositions, draft, inverse, draft, cosine, sine, draft, draft, {rows, 0, 1.0F}, 2048,
                       pairs);
  require(graph.dispatches().size() == 1 &&
              graph.dispatches()[0].pipelineName == (full ? "rope_build_tables_p64" : "rope_build_tables_p128"),
          "the RoPE table runs another kernel");
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  double largest = 0;
  for (uint32_t row = 0; row < rows; ++row)
    for (uint32_t pair = 0; pair < pairs; ++pair) {
      const float angle = float(positions[row]) * contents<float>(inverse)[pair];
      largest = std::max({largest, std::fabs(contents<float>(cosine)[row * pairs + pair] - std::cos(double{angle})),
                          std::fabs(contents<float>(sine)[row * pairs + pair] - std::sin(double{angle}))});
    }
  require(largest < 1e-6, "the RoPE table lost precision");
  std::cout << "RoPE table " << (full ? "full 64 of 256 pairs, theta 1e6" : "sliding 128 pairs, theta 1e4")
            << ": largest error " << largest << " PASS\n";
}

} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "usage: gemma4-attention-metal METALLIB");
    metal::MetalBackend backend(argv[1]);
    checkRopeTable(backend, false);
    checkRopeTable(backend, true);
    for (const Geometry &g : {kSliding, kFull})
      for (const kv::Format format : {kv::Format::Int8, kv::Format::BFloat16}) {
        for (const bool verify : {false, true}) checkPrepare(backend, g, format, verify);
        checkCommit(backend, g, format);
      }
    for (const auto &[format, int8Queries] : {std::pair{kv::Format::Int8, false}, std::pair{kv::Format::Int8, true},
                                              std::pair{kv::Format::BFloat16, false}})
      for (const Geometry &g : {kSliding, kFull}) {
        // Prefill: from the start, after a prefix on either side of the
        // sliding window and a page, long chunks after a long prefix.
        checkAttention(backend, g, format, int8Queries, 64, {0});
        for (const uint32_t history : {31U, 1022U, 1023U, 1024U, 1057U})
          for (const uint32_t rows : {1U, 8U, 33U}) checkAttention(backend, g, format, int8Queries, rows, {history});
        checkAttention(backend, g, format, int8Queries, 512, {3000});
        // One decode row, the full layers' one-row split, from no history to one of every split a lane takes.
        for (const uint32_t history : {0U, 4097U, 25600U}) checkAttention(backend, g, format, int8Queries, 1, {history});
        // Decode lanes of one to a full batch, histories before, at and past
        // the window, up to 10,000 tokens.
        checkAttention(backend, g, format, int8Queries, ops::kNarrowLaneRows, {0, 1023, 4097, 10000});
        checkAttention(backend, g, format, int8Queries, ops::kNarrowLaneRows, {31, 32, 1024, 7, 520, 2047, 9000, 1});
      }
    for (const auto &[format, int8Queries] : {std::pair{kv::Format::Int8, false}, std::pair{kv::Format::Int8, true},
                                              std::pair{kv::Format::BFloat16, false}}) {
      checkPackedPlaces(backend, format, int8Queries, 1, {4097});
      checkPackedPlaces(backend, format, int8Queries, 33, {1057});
      checkPackedPlaces(backend, format, int8Queries, 512, {3000});
      checkPackedPlaces(backend, format, int8Queries, ops::kNarrowLaneRows, {0, 1023, 4097, 10000});
    }
    for (const kv::Format format : {kv::Format::Int8, kv::Format::BFloat16}) {
      checkCommit(backend, kFull, format, true);
      for (const bool verify : {false, true})
        require(checkPrepare(backend, kFull, format, verify, 0) == checkPrepare(backend, kFull, format, verify, 1),
                "packed places: the prepare's stored bytes at place 1 differ from place 0's");
    }
    std::cout << "gemma4 attention metal: PASS\n";
  } catch (const std::exception &error) {
    std::cerr << "gemma4 attention metal: FAIL: " << error.what() << '\n';
    return 1;
  }
}
