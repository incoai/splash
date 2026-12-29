#include "HostKvExtents.hpp"
#include "LinearInputReference.hpp"
#include "LinearNumerics.hpp"
#include "NormReference.hpp"
#include "Q4PageFormatReference.hpp"
#include "StagedKvStore.hpp"
#include "TestBuffers.hpp"
#include "TestChecks.hpp"
#include "TestFamilies.hpp"
#include "TestLanes.hpp"
#include "cpu/HistoryAttention.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/KvExtent.h"
#include "model/MuseGlimmer.hpp"
#include "model/RopeScaling.hpp"
#include "ops/AttentionPlanning.hpp"
#include "ops/HistoryShare.hpp"
#include "ops/Linear.hpp"
#include "ops/PagedAttention.hpp"
#include "ops/RoPE.hpp"
#include "ops/KernelCalibration.hpp"
#include "ops/LaneRows.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

// The attention variants of a compiled geometry of 32 query heads, Flint's or as attention-variants-kv2 Muse Glimmer's.

namespace {

using namespace splash;
using test::HostKvExtents;
using test::bf16ToFloat;
using test::floatToBf16;
using test::rejects;
using test::require;
using test::ulpBf16;

// What tells the two families apart; the last field is each checkChunkSplits chunk's splits on one core.
struct Family final {
  uint32_t kvHeads;
  uint32_t window;
  bool gated;
  bool gatesAfterQueries;
  bool sinks;
  float theta;
  double epsilon;
  std::string_view suffix;
  std::string_view stores;
  std::string_view norms;
  std::array<uint32_t, 3> chunkSplits;
};
// The build names one by its place.
constexpr std::array kFamilies{
    Family{4, 512, false, false, true, 1.0e4F, SPLASH_RMS_EPSILON, "_kv4_g8_d128", "_kv4_d128", "", {1, 1, 1}},
    Family{2, 2047, true, true, false, 5.0e5F, SPLASH_RMS_EPSILON_E5, "_kv2_g16_d128", "_kv2_d128", "_e5",
           {2, 2, 1}}};
#ifndef ATTENTION_VARIANTS_FAMILY
#define ATTENTION_VARIANTS_FAMILY 0
#endif
constexpr Family kFamily = kFamilies[ATTENTION_VARIANTS_FAMILY];

constexpr uint32_t kQueryHeads = 32, kKvHeads = kFamily.kvHeads, kGroup = kQueryHeads / kKvHeads,
                   kHeadDimension = 128;
constexpr test::AttentionGeometry kGeometry{kQueryHeads, kKvHeads, kHeadDimension, kv::Reads::EveryPage};
constexpr uint32_t kWindow = kFamily.window, kRotaryPairs = kHeadDimension / 2;
// Decode lanes then run in a chunk's parts at any history.
bool laneParts = false;
// Query heads lie kQueryStride apart, each followed by its gate or with every gate after the last, then K and V heads.
constexpr uint32_t kQueryStride = (kFamily.gated && !kFamily.gatesAfterQueries ? 2 : 1) * kHeadDimension;
constexpr uint32_t kQueryWidth = (kFamily.gated ? 2 : 1) * kQueryHeads * kHeadDimension;
constexpr uint32_t kPackedWidth = kQueryWidth + 2 * kKvHeads * kHeadDimension;
constexpr uint32_t gateColumn(uint32_t head) {
  return kFamily.gatesAfterQueries ? (kQueryHeads + head) * kHeadDimension : head * kQueryStride + kHeadDimension;
}
constexpr uint32_t kPageTokens = kv::kPageTokens;
constexpr uint32_t kLaneRows = ops::kNarrowLaneRows;
// The second of a pool's two layers, so that its region starts past the first one's in every extent.
constexpr uint32_t kLayer = 1;
constexpr ops::AttentionVariant kWindowed{.rotated = true, .windowTokens = kWindow};
constexpr ops::AttentionVariant kWhole{.rotated = false, .windowTokens = 0};
// A different sink for each query head, below, at and above the scores.
constexpr std::array kSinks{-9.0f, 0.0f, 12.4f, 60.0f};
float sinkOf(uint32_t head) {
  return kSinks[head % kSinks.size()] + 0.25f * float(head / kSinks.size());
}

kv::Layout layoutOf(kv::Format format, uint32_t layers = 1) {
  return {.attentionLayers = layers, .kvHeads = kKvHeads, .headDimension = kHeadDimension, .format = format};
}

float unit(uint64_t seed) {
  seed += 0x9e3779b97f4a7c15ULL;
  seed = (seed ^ (seed >> 30)) * 0xbf58476d1ce4e5b9ULL;
  seed = (seed ^ (seed >> 27)) * 0x94d049bb133111ebULL;
  seed ^= seed >> 31;
  return float(seed >> 40) / float(1U << 23) - 1.0f;
}

uint64_t seedOf(uint32_t kind, uint32_t lane, uint32_t head, uint32_t token, uint32_t dimension) {
  return ((((uint64_t{kind} * 5 + lane) * 64 + head) * 16384 + token) << 8) + dimension;
}

metal::MetalBuffer filled(metal::MetalBackend &backend, uint64_t bytes, int byte) {
  metal::MetalBuffer buffer = test::sharedBuffer(backend, std::max<uint64_t>(bytes, 1));
  std::memset(buffer.contents(), byte, buffer.sizeBytes());
  return buffer;
}

metal::MetalBuffer zeroed(metal::MetalBackend &backend, uint64_t bytes) { return filled(backend, bytes, 0); }

// A reduce that reads a split that wrote nothing gives NaNs.
metal::MetalBuffer poisoned(metal::MetalBackend &backend, uint64_t bytes) { return filled(backend, bytes, 0xff); }

template <class T> T *contents(const metal::MetalBuffer &buffer) { return static_cast<T *>(buffer.contents()); }

// A windowed lane's table names a page of NaNs below its first row's window.
struct Case final {
  kv::Layout layout;
  ops::AttentionVariant variant;
  // INT8 pages then score INT8 queries in every split.
  bool int8Queries;
  uint32_t lanes;
  uint32_t rows;
  std::vector<uint32_t> histories;
  HostKvExtents pool;
  SplashKvLayer layer;
  std::array<std::vector<uint32_t>, SPLASH_MAXIMUM_BATCH_WIDTH> pages;
  ops::LaneTable tables;
  uint32_t poisoned = 0;
  metal::MetalBuffer sinks;
  uint32_t cores = 16;
  bool parts = true;
  // Not set: the GPU's own.
  std::optional<uint32_t> passPages{};

  [[nodiscard]] uint32_t page(uint32_t lane, uint32_t token) const { return pages[lane][token / kPageTokens]; }
  [[nodiscard]] ops::AttentionCalibration attention() const {
    ops::AttentionCalibration row = test::attentionRow(int8Queries ? 1U : ops::kNever);
    if (!parts) row.chunkPart.reset();
    row.lanePartPages = laneParts ? 0 : ops::kNever;
    if (passPages) row.chunkPassBytes = *passPages * 2 * kPageTokens * layout.dataBytesPerTokenHead();
    return row;
  }

  [[nodiscard]] test::q4::Row q4Row(uint32_t tensor, uint32_t lane, uint32_t head, uint32_t token) const {
    return test::q4::row(pool, kLayer, tensor, page(lane, token), head, token % kPageTokens);
  }

  [[nodiscard]] double key(uint32_t lane, uint32_t head, uint32_t token, uint32_t dimension) const {
    if (layout.format == kv::Format::Q4) return q4Row(SPLASH_KV_KEYS, lane, head, token).load(dimension);
    const uint64_t index = splash_kv_key_element(head, token % kPageTokens, dimension, kHeadDimension);
    if (layout.format == kv::Format::BFloat16)
      return bf16ToFloat(pool.slab<uint16_t>(kLayer, SPLASH_KV_KEYS, page(lane, token))[index]);
    return double(pool.slab<int8_t>(kLayer, SPLASH_KV_KEYS, page(lane, token))[index]) *
           pool.slab<float>(kLayer, SPLASH_KV_KEY_SCALES, page(lane, token))[
               splash_kv_scale_element(head, token % kPageTokens)];
  }
  [[nodiscard]] double value(uint32_t lane, uint32_t head, uint32_t token, uint32_t dimension) const {
    if (layout.format == kv::Format::Q4) return q4Row(SPLASH_KV_VALUES, lane, head, token).load(dimension);
    const uint64_t index = pool.valueElement(head, token % kPageTokens, dimension);
    if (layout.format == kv::Format::BFloat16)
      return bf16ToFloat(pool.slab<uint16_t>(kLayer, SPLASH_KV_VALUES, page(lane, token))[index]);
    return double(pool.slab<int8_t>(kLayer, SPLASH_KV_VALUES, page(lane, token))[index]) *
           pool.slab<float>(kLayer, SPLASH_KV_VALUE_SCALES, page(lane, token))[
               splash_kv_scale_element(head, token % kPageTokens)];
  }
};

// By a lane's absolute row, whatever chunk stages it.
float chunkKey(uint32_t lane, uint32_t head, uint32_t row, uint32_t dimension) {
  return bf16ToFloat(floatToBf16(1.5f * unit(seedOf(0, lane, head, row, dimension))));
}
float chunkValue(uint32_t lane, uint32_t head, uint32_t row, uint32_t dimension) {
  return bf16ToFloat(floatToBf16(unit(seedOf(1, lane, head, row, dimension))));
}
float query(uint32_t lane, uint32_t head, uint32_t row, uint32_t dimension) {
  return bf16ToFloat(floatToBf16(2.0f * unit(seedOf(2, lane, head, row, dimension))));
}

Case makeCase(metal::MetalBackend &backend, kv::Format format, bool int8Queries, ops::AttentionVariant variant,
              uint32_t lanes, uint32_t rows, std::vector<uint32_t> histories) {
  std::array<uint32_t, SPLASH_MAXIMUM_BATCH_WIDTH> pageCounts{};
  uint32_t allPages = 1;  // and the page of NaNs
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    pageCounts[lane] = (histories[lane] + rows + kPageTokens - 1) / kPageTokens;
    allPages += pageCounts[lane];
  }
  const auto spread = HostKvExtents::spread(allPages + 2);
  const std::vector<uint32_t> ids = HostKvExtents::mixedPages(spread, allPages, histories[0] + rows + lanes);
  Case data{layoutOf(format), variant, int8Queries, lanes, rows, histories,
            HostKvExtents(backend, layoutOf(format, kLayer + 1), spread.extentPages, spread.extents),
            {}, {}, {}, 0, kFamily.sinks ? zeroed(backend, kQueryHeads * sizeof(float)) : metal::MetalBuffer{}};
  data.layer = data.pool.layer(kLayer);
  data.parts = backend.capabilities().gpuClass() != GpuClass::Apple9;
  for (uint32_t head = 0; kFamily.sinks && head < kQueryHeads; ++head)
    contents<float>(data.sinks)[head] = sinkOf(head);
  const bool quantized = format == kv::Format::Int8;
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
      for (uint32_t page = 0; page < (histories[lane] - std::min(histories[lane], kWindow)) / kPageTokens; ++page) {
        table[page] = nan;
        ++data.poisoned;
      }
    tables[lane] = zeroed(backend, table.size() * sizeof(SplashKvPage));
    data.pool.writeTable(table, tables[lane]);
    // NaN scales past the live tokens, as the page's last occupant may leave.
    if (format == kv::Format::Q4)
      for (const uint32_t tensor : {SPLASH_KV_KEY_SCALES, SPLASH_KV_VALUE_SCALES}) {
        auto scales = data.pool.layerSpans(table.back(), kLayer)[tensor];
        std::fill(scales.begin(), scales.end(), std::byte{0xff});
      }
    for (uint32_t token = 0; token < histories[lane]; ++token)
      for (uint32_t head = 0; head < kKvHeads; ++head) {
        const uint32_t id = data.page(lane, token), place = token % kPageTokens;
        if (format == kv::Format::Q4) {
          std::array<float, kHeadDimension> keys, values;
          for (uint32_t d = 0; d < kHeadDimension; ++d) {
            keys[d] = bf16ToFloat(floatToBf16(1.5f * unit(seedOf(3, lane, head, token, d))));
            values[d] = bf16ToFloat(floatToBf16(unit(seedOf(4, lane, head, token, d))));
          }
          test::q4::Encoded(keys).store(data.q4Row(SPLASH_KV_KEYS, lane, head, token));
          test::q4::Encoded(values).store(data.q4Row(SPLASH_KV_VALUES, lane, head, token));
          continue;
        }
        const uint64_t scale = splash_kv_scale_element(head, place);
        if (quantized) {
          // Scales differ by token, so that one read at another token's place shows.
          data.pool.slab<float>(kLayer, SPLASH_KV_KEY_SCALES, id)[scale] = 0.012f * (1 + float((token + head) % 9) / 16);
          data.pool.slab<float>(kLayer, SPLASH_KV_VALUE_SCALES, id)[scale] = 0.008f * (1 + float((token * 5 + head) % 11) / 16);
        }
        for (uint32_t dimension = 0; dimension < kHeadDimension; ++dimension) {
          const float key = unit(seedOf(3, lane, head, token, dimension)), value = unit(seedOf(4, lane, head, token, dimension));
          const uint64_t keyIndex = splash_kv_key_element(head, place, dimension, kHeadDimension);
          const uint64_t valueIndex = data.pool.valueElement(head, place, dimension);
          if (quantized) {
            data.pool.slab<int8_t>(kLayer, SPLASH_KV_KEYS, id)[keyIndex] = int8_t(std::lround(127 * key));
            data.pool.slab<int8_t>(kLayer, SPLASH_KV_VALUES, id)[valueIndex] = int8_t(std::lround(127 * value));
          } else {
            data.pool.slab<uint16_t>(kLayer, SPLASH_KV_KEYS, id)[keyIndex] = floatToBf16(1.5f * key);
            data.pool.slab<uint16_t>(kLayer, SPLASH_KV_VALUES, id)[valueIndex] = floatToBf16(value);
          }
        }
      }
  }
  data.tables = ops::laneTable({tables});
  return data;
}

// Gates are +inf, a sigmoid of 1, unless a check sets them.
struct Staging final {
  uint32_t first;
  uint32_t rows;
  uint32_t stride;
  metal::MetalBuffer keys, values, queries, output;
  metal::MetalBuffer layout, splits;
  metal::MetalBuffer packed;

  [[nodiscard]] uint64_t queryIndex(uint32_t lane, uint32_t head, uint32_t row, uint32_t dimension) const {
    return (((uint64_t{lane} * kKvHeads + head / kGroup) * stride + row) * kGroup + head % kGroup) * kHeadDimension +
           dimension;
  }
  [[nodiscard]] uint64_t outputIndex(uint32_t lane, uint32_t head, uint32_t row, uint32_t dimension) const {
    return ((uint64_t{lane} * rows + row) * kQueryHeads + head) * kHeadDimension + dimension;
  }
  [[nodiscard]] uint64_t gateIndex(uint32_t lane, uint32_t head, uint32_t row, uint32_t dimension) const {
    return (uint64_t{lane} * rows + row) * kPackedWidth + gateColumn(head) + dimension;
  }
};

Staging stage(metal::MetalBackend &backend, const Case &data, uint32_t first, uint32_t rows, uint32_t stride) {
  const uint64_t kvElements = uint64_t{data.lanes} * kKvHeads * stride * kHeadDimension;
  Staging staging{first,
                  rows,
                  stride,
                  zeroed(backend, kvElements * 2),
                  zeroed(backend, kvElements * 2),
                  zeroed(backend, kvElements * kGroup * 2),
                  zeroed(backend, kvElements * kGroup * 2),
                  zeroed(backend, uint64_t{data.lanes} * sizeof(SplashLaneRows)),
                  zeroed(backend, sizeof(SplashAttentionSplits)),
                  {}};
  if (kFamily.gated) {
    staging.packed = zeroed(backend, uint64_t{data.lanes} * rows * kPackedWidth * 2);
    std::fill_n(contents<uint16_t>(staging.packed), uint64_t{data.lanes} * rows * kPackedWidth, uint16_t{0x7F80});
  }
  for (uint32_t lane = 0; lane < data.lanes; ++lane) {
    contents<SplashLaneRows>(staging.layout)[lane] = {lane * rows, rows};
    for (uint32_t row = 0; row < rows; ++row) {
      for (uint32_t head = 0; head < kKvHeads; ++head)
        for (uint32_t dimension = 0; dimension < kHeadDimension; ++dimension) {
          const uint64_t base = (uint64_t{lane} * kKvHeads + head) * stride;
          contents<uint16_t>(staging.keys)[(base + row) * kHeadDimension + dimension] =
              floatToBf16(chunkKey(lane, head, first + row, dimension));
          contents<uint16_t>(staging.values)[(base * kHeadDimension) + uint64_t{dimension} * stride + row] =
              floatToBf16(chunkValue(lane, head, first + row, dimension));
        }
      for (uint32_t head = 0; head < kQueryHeads; ++head)
        for (uint32_t dimension = 0; dimension < kHeadDimension; ++dimension)
          contents<uint16_t>(staging.queries)[staging.queryIndex(lane, head, row, dimension)] =
              floatToBf16(query(lane, head, first + row, dimension));
    }
  }
  return staging;
}

void setGates(const Staging &staging, uint32_t lanes) {
  if (!kFamily.gated) return;
  for (uint32_t row = 0; row < lanes * staging.rows; ++row)
    for (uint32_t head = 0; head < kQueryHeads; ++head)
      for (uint32_t dimension = 0; dimension < kHeadDimension; ++dimension)
        contents<uint16_t>(staging.packed)[staging.gateIndex(0, head, row, dimension)] =
            floatToBf16(float(int((row * 7919 + head * 104729 + dimension * 31) % 1999) - 999) / 333.0f);
}

uint32_t windowStart(ops::AttentionVariant variant, uint32_t position) {
  return variant.windowTokens && position > variant.windowTokens ? position - variant.windowTokens : 0;
}

// Dequantized once: [token - first][KV head][dimension].
struct StoredKv final {
  uint32_t first = 0;
  std::vector<double> keys, values;

  [[nodiscard]] uint64_t index(uint32_t head, uint32_t token, uint32_t dimension) const {
    return (uint64_t{token - first} * kKvHeads + head) * kHeadDimension + dimension;
  }
};

StoredKv stored(const Case &data, uint32_t lane, uint32_t first, uint32_t end) {
  StoredKv kv{first, std::vector<double>(uint64_t{end - first} * kKvHeads * kHeadDimension), {}};
  kv.values.resize(kv.keys.size());
  for (uint32_t token = first; token < end; ++token)
    for (uint32_t head = 0; head < kKvHeads; ++head)
      for (uint32_t dimension = 0; dimension < kHeadDimension; ++dimension) {
        kv.keys[kv.index(head, token, dimension)] = data.key(lane, head, token, dimension);
        kv.values[kv.index(head, token, dimension)] = data.value(lane, head, token, dimension);
      }
  return kv;
}

// `mass`, the sum of weights times magnitudes, bounds the bf16 probabilities' error.
struct Reference final {
  std::array<double, kHeadDimension> output{};
  std::array<double, kHeadDimension> mass{};
};

double sinkLogit(const Case &data, uint32_t head) {
  return kFamily.sinks ? contents<float>(data.sinks)[head] : -INFINITY;
}

Reference reference(const Case &data, const StoredKv &kv, uint32_t lane, uint32_t row, uint32_t head) {
  const uint32_t position = data.histories[lane] + row, kvHead = head / kGroup;
  const uint32_t start = windowStart(data.variant, position);
  const double sink = sinkLogit(data, head);
  std::array<double, kHeadDimension> queries{};
  for (uint32_t dimension = 0; dimension < kHeadDimension; ++dimension)
    queries[dimension] = query(lane, head, row, dimension);
  if (data.int8Queries) {
    float largest = 0;
    for (const double value : queries) largest = std::max(largest, float(std::fabs(value)));
    const test::Int8Block block = test::int8Block(largest);
    for (double &value : queries) value = double(test::int8Code(float(value), block)) * block.scale;
  }
  std::vector<double> scores(position + 1 - start);
  double maximum = sink;
  for (uint32_t token = start; token <= position; ++token) {
    const double *keys = &kv.keys[kv.index(kvHead, token, 0)];
    double score = 0;
    for (uint32_t dimension = 0; dimension < kHeadDimension; ++dimension) score += queries[dimension] * keys[dimension];
    scores[token - start] = score / std::sqrt(double(kHeadDimension));
    maximum = std::max(maximum, scores[token - start]);
  }
  double denominator = std::exp(sink - maximum);
  for (double &score : scores) {
    score = std::exp(score - maximum);
    denominator += score;
  }
  Reference result;
  for (uint32_t token = start; token <= position; ++token) {
    const double weight = scores[token - start] / denominator;
    const double *values = &kv.values[kv.index(kvHead, token, 0)];
    for (uint32_t dimension = 0; dimension < kHeadDimension; ++dimension) {
      result.output[dimension] += weight * values[dimension];
      result.mass[dimension] += weight * std::fabs(values[dimension]);
    }
  }
  return result;
}

// All of a short chunk's rows; of a long one's its ends, those whose windows begin about the history's start, and a
// spread.
std::vector<uint32_t> checkedRows(uint32_t position, uint32_t rows) {
  std::vector<uint32_t> checked;
  for (uint32_t row = 0; row < rows; ++row) {
    const uint32_t tile = row / kv::kAttentionTileRows, tiles = kv::attentionTiles(rows);
    const bool edge = tile < 2 || tile + 2 >= tiles || (position + row >= kWindow - 16 && position + row < kWindow + 16);
    if (rows <= 64 || edge || row % 13 == 0) checked.push_back(row);
  }
  return checked;
}

// The largest error, in units of the bf16 rounding of the probabilities and of the output.
double checkOutput(const Case &data, const Staging &staging, const std::string &what) {
  double largest = 0;
  for (uint32_t lane = 0; lane < data.lanes; ++lane) {
    const uint32_t position = data.histories[lane] + staging.first;
    const StoredKv kv = stored(data, lane, windowStart(data.variant, position), position + staging.rows);
    for (const uint32_t row : checkedRows(position, staging.rows))
      for (uint32_t head = 0; head < kQueryHeads; ++head) {
        const Reference expected = reference(data, kv, lane, staging.first + row, head);
        for (uint32_t dimension = 0; dimension < kHeadDimension; ++dimension) {
          const double actual =
              bf16ToFloat(contents<uint16_t>(staging.output)[staging.outputIndex(lane, head, row, dimension)]);
          const double bound = expected.mass[dimension] / 256 + ulpBf16(float(expected.output[dimension]));
          const double error = std::fabs(actual - expected.output[dimension]);
          if (!(std::isfinite(actual) && error <= bound))
            throw std::runtime_error(what + ": lane " + std::to_string(lane) + " row " +
                                     std::to_string(staging.first + row) + " head " + std::to_string(head) +
                                     " dimension " + std::to_string(dimension) + " is " + std::to_string(actual) +
                                     ", the reference " + std::to_string(expected.output[dimension]) + " (bound " +
                                     std::to_string(bound) + ")");
          largest = std::max(largest, error / bound);
        }
      }
  }
  return largest;
}

// BF16 bit for bit, INT8 within half a step of its row's scale, Q4 with the reference's codes and parameters.
void checkStore(const Case &data, const Staging &staging, const std::string &what) {
  for (uint32_t lane = 0; lane < data.lanes; ++lane)
    for (uint32_t row = 0; row < staging.rows; ++row) {
      const uint32_t token = data.histories[lane] + staging.first + row;
      for (uint32_t head = 0; head < kKvHeads; ++head)
        for (const bool values : {false, true}) {
          if (data.layout.format == kv::Format::Q4) {
            const uint32_t tensor = values ? SPLASH_KV_VALUES : SPLASH_KV_KEYS;
            const auto *input = contents<uint16_t>(values ? staging.values : staging.keys) +
                                (uint64_t{lane} * kKvHeads + head) * staging.stride * kHeadDimension;
            std::array<float, kHeadDimension> source;
            for (uint32_t d = 0; d < kHeadDimension; ++d)
              source[d] = bf16ToFloat(input[values ? d * staging.stride + row : row * kHeadDimension + d]);
            require(test::q4::Encoded(source).matches(data.q4Row(tensor, lane, head, token)),
                    what + ": Q4 codes or parameters differ from the staged row at token " + std::to_string(token));
            continue;
          }
          float largest = 0;
          for (uint32_t dimension = 0; dimension < kHeadDimension; ++dimension)
            largest = std::max(largest, std::fabs(values ? chunkValue(lane, head, staging.first + row, dimension)
                                                         : chunkKey(lane, head, staging.first + row, dimension)));
          const double scale = largest / 127;
          for (uint32_t dimension = 0; dimension < kHeadDimension; ++dimension) {
            const double source = values ? chunkValue(lane, head, staging.first + row, dimension)
                                         : chunkKey(lane, head, staging.first + row, dimension);
            const double stored = values ? data.value(lane, head, token, dimension) : data.key(lane, head, token, dimension);
            const bool kept = data.layout.format == kv::Format::BFloat16
                                  ? stored == source
                                  : std::fabs(stored - source) <= scale * (0.5 + 1e-5);
            require(kept, what + ": the store's row differs from its staging");
          }
        }
    }
}

std::vector<kv::ChunkedPrefillParams> sequencesOf(const Case &data, const Staging &staging) {
  std::vector<kv::ChunkedPrefillParams> sequences;
  for (uint32_t lane = 0; lane < data.lanes; ++lane)
    sequences.push_back(ops::PagedAttention::chunkParams(data.histories[lane] + staging.first, staging.rows,
                                                         uint32_t(data.pages[lane].size())));
  return sequences;
}

uint64_t pagesOf(const Case &data, const Staging &staging, uint32_t lane) {
  const uint64_t pages = (uint64_t{data.histories[lane]} + staging.first + staging.rows + kPageTokens - 1) / kPageTokens;
  return data.variant.windowTokens ? std::min<uint64_t>(pages, kv::windowAttentionPages(data.variant.windowTokens))
                                   : pages;
}

ops::AttentionPlan planOf(const Case &data, const Staging &staging, ops::StepKind step) {
  return ops::PagedAttention::plan(
      sequencesOf(data, staging), kQueryHeads, data.layout,
      test::onCores(data.attention(), step == ops::StepKind::Prefill ? data.cores : 32), ops::Int8Activations::On,
      ops::PagedAttention::workspace(data.lanes * ops::kAttentionSequenceSplits, kQueryHeads, data.layout), step,
      data.variant);
}

std::pair<metal::CommandGraph, ops::PreparedInput> encode(const Case &data, const Staging &staging,
                                                          const ops::AttentionPlan &plan,
                                                          const metal::MetalBuffer &partials,
                                                          const metal::MetalBuffer &statistics,
                                                          const metal::MetalBuffer &tree = {},
                                                          const ops::AttentionOutputRows *output = nullptr) {
  metal::CommandGraph graph;
  const std::vector<kv::ChunkedPrefillParams> sequences = sequencesOf(data, staging);
  const ops::AttentionRows rows{staging.layout, data.lanes * staging.rows, tree, staging.splits};
  test::addStagedStore(graph, data.layer, staging.keys, staging.values, data.tables, sequences, rows, data.layout);
  if (plan.stepSplits()) ops::PagedAttention::addStepSplits(graph, plan, rows);
  const std::vector<ops::AttentionHistory> histories(data.lanes, {data.layer});
  const ops::PreparedInput prepared =
      ops::PagedAttention::addAttention(graph, plan, staging.queries, partials, statistics, sequences, data.tables,
                                        histories, rows,
                                        output ? *output : ops::AttentionOutputRows{staging.packed, staging.output},
                                        data.sinks);
  return {std::move(graph), prepared};
}

void checkPlan(const Case &data, const Staging &staging, const ops::AttentionPlan &plan,
               const metal::CommandGraph &graph, ops::StepKind step) {
  const std::string suffix = std::string(kFamily.suffix) +
                             (data.variant.windowTokens ? "_w" + std::to_string(data.variant.windowTokens) : "");
  const std::string sinks = kFamily.sinks ? "_sinks" : "";
  const std::string format(kv::formatFacts(data.layout.format)->kernelPrefix);
  const metal::MetalBuffer &gates = kFamily.gated ? staging.packed : staging.output;
  // The gates and output rows from `first` on, and after `others` more the sinks.
  const auto writes = [&](const metal::ComputeDispatch &dispatch, size_t first, size_t others) {
    const size_t bound = first + 2 + others + (kFamily.sinks ? 1 : 0);
    return dispatch.threadsPerThreadgroup.x == kHeadDimension && dispatch.buffers.size() >= bound &&
           dispatch.buffers[first].buffer.sameView(gates) &&
           dispatch.buffers[first + 1].buffer.sameView(staging.output) &&
           (!kFamily.sinks || dispatch.buffers[bound - 1].buffer.sameView(data.sinks));
  };
  require(plan.chunk == (step == ops::StepKind::Prefill && data.parts), "a step attends in the other kernels");
  if (plan.chunk) {
    const auto &chunk = graph.dispatches();
    require(plan.sinks == kFamily.sinks &&
                plan.splitPipeline() ==
                    "attention_" + (data.int8Queries ? std::string("q8q") : format) + "_chunk" + suffix &&
                plan.reducePipeline() == "attention_chunk_reduce" + suffix + sinks,
            "a chunk's plan names another variant's kernels");
    uint32_t passes = 1;
    for (const ops::AttentionPlan::Sequence &sequence : plan.sequences()) passes = std::max(passes, sequence.passes);
    for (uint32_t pass = 1; pass <= passes; ++pass)
      require(chunk.size() > pass && chunk[pass].pipelineName == plan.splitPipeline() &&
                  writes(chunk[pass], 3, 1) && chunk[pass].buffers.size() == (kFamily.sinks ? 7U : 6U),
              "a chunk's split binds no output rows, or not the geometry's gates or sinks");
    size_t next = 1 + passes;
    for (const ops::AttentionPlan::Sequence &sequence : plan.sequences()) {
      require(!data.variant.windowTokens || sequence.splits <= kv::windowAttentionPages(kWindow),
              "a windowed chunk takes more splits than its window's pages");
      if (sequence.splits == 1) continue;
      require(chunk.size() > next && chunk[next].pipelineName == plan.reducePipeline() &&
                  writes(chunk[next], 2, 1) && chunk[next].buffers.size() == (kFamily.sinks ? 6U : 5U),
              "a chunk's sequence of several splits has no reduce with the geometry's gates or sinks");
      ++next;
    }
    require(chunk.size() == next, "a reduce follows a sequence of one split");
    return;
  }
  require(plan.sinks == kFamily.sinks &&
              plan.splitPipeline() ==
                  "attention_" + (data.int8Queries ? std::string("q8q") : format) +
                      (laneParts && step == ops::StepKind::Decode ? "_lanes" : "_split") + suffix &&
              plan.reducePipeline() == "attention_reduce" + suffix + sinks,
          "the plan names another variant's kernels");
  const bool listed = step == ops::StepKind::Decode;
  const auto &dispatches = graph.dispatches();
  const size_t split = listed ? 2 : 1, reduce = split + 1;
  require(plan.stepSplits().has_value() == listed && dispatches.size() == reduce + 1 &&
              dispatches[0].pipelineName == "test_staged_kv_store_" + format + std::string(kFamily.stores) &&
              dispatches[0].threadsPerThreadgroup.x == kHeadDimension &&
              // The table's input and sums and the layout lie between the rows and the sinks.
              writes(dispatches[reduce], 2, 3) &&
              dispatches[reduce].buffers.size() == 7U + (kFamily.sinks ? 1 : 0) + (listed ? 1 : 0),
          "the store and reduce run a thread per dimension, the reduce with the geometry's gates or sinks");
  require(listed ? dispatches[1].pipelineName == "attention_step_splits" &&
                       dispatches[split].indirectThreadgroups.buffer.sameView(staging.splits) &&
                       dispatches[split].buffers.back().buffer.sameView(staging.splits) &&
                       dispatches[reduce].buffers.back().buffer.sameView(staging.splits)
                 : !dispatches[split].indirectThreadgroups.buffer && dispatches[split].bytes.size() == 2 &&
                       dispatches[reduce].bytes.size() == 2,
          "a split and its reduce do not read the one list of splits, the device's of a decode step");
  for (uint32_t lane = 0; lane < data.lanes; ++lane) {
    const auto pages = static_cast<uint32_t>(pagesOf(data, staging, lane));
    const uint32_t own = listed ? std::min(pages, kv::kAttentionMaximumSplits)
                                : test::attentionSplits(staging.rows, data.histories[lane] + staging.first, false,
                                                        data.variant.windowTokens);
    require(plan.sequences()[lane].splits == own && (!listed || plan.stepSplits()->pages[lane] == pages),
            "a lane's splits are not its rows' and window's");
  }
}

void run(metal::MetalBackend &backend, const Case &data, const Staging &staging, const ops::AttentionPlan &plan,
         const metal::MetalBuffer &tree = {}, ops::StepKind step = ops::StepKind::Prefill) {
  const metal::MetalBuffer partials = poisoned(backend, plan.workspace().partialsBytes);
  const metal::MetalBuffer statistics = poisoned(backend, plan.workspace().statisticsBytes);
  const metal::CommandGraph graph = encode(data, staging, plan, partials, statistics, tree).first;
  checkPlan(data, staging, plan, graph, step);
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
}

std::string formatLabel(kv::Format format, bool int8Queries) {
  return std::string(kv::formatName(format)) + (int8Queries ? " with INT8 queries" : "");
}

std::string describe(const Case &data, std::string_view phase) {
  std::string text = std::string(phase) + " " + formatLabel(data.layout.format, data.int8Queries) +
                     (data.variant.windowTokens ? " window " + std::to_string(data.variant.windowTokens) : " whole") +
                     " history";
  for (uint32_t lane = 0; lane < data.lanes; ++lane) text += " " + std::to_string(data.histories[lane]);
  return text;
}

// As one chunk, and as the chunks `split` lists.
void checkPrefill(metal::MetalBackend &backend, kv::Format format, bool int8Queries, ops::AttentionVariant variant,
                  uint32_t history, uint32_t rows, std::vector<uint32_t> split = {}) {
  const Case data = makeCase(backend, format, int8Queries, variant, 1, rows, {history});
  const std::string what = describe(data, "prefill") + " rows " + std::to_string(rows);
  double largest = 0;
  split.insert(split.begin(), rows);
  bool whole = true;
  for (const uint32_t chunk : split) {
    for (uint32_t first = 0; first < rows; first += chunk) {
      const uint32_t chunkRows = std::min(chunk, rows - first);
      const Staging staging = stage(backend, data, first, chunkRows, (chunkRows + kPageTokens - 1) / kPageTokens * kPageTokens);
      run(backend, data, staging, planOf(data, staging, ops::StepKind::Prefill));
      checkStore(data, staging, what);
      largest = std::max(largest, checkOutput(data, staging, what + (whole ? "" : " in chunks of " + std::to_string(chunk))));
    }
    whole = false;
  }
  std::cout << what << (split.size() > 1 ? " and in chunks" : "") << ": " << data.poisoned
            << " table entries of NaNs below the window, largest error " << largest << " of its bound PASS\n";
}

void checkVerify(metal::MetalBackend &backend, kv::Format format, bool int8Queries, ops::AttentionVariant variant,
                 std::span<const uint32_t> histories) {
  const Case data = makeCase(backend, format, int8Queries, variant, uint32_t(histories.size()), kLaneRows,
                             {histories.begin(), histories.end()});
  const Staging staging = stage(backend, data, 0, kLaneRows, kPageTokens);
  run(backend, data, staging, planOf(data, staging, ops::StepKind::Decode), {}, ops::StepKind::Decode);
  const std::string what = describe(data, "verify");
  checkStore(data, staging, what);
  const double largest = checkOutput(data, staging, what);
  std::cout << what << ": " << data.poisoned << " table entries of NaNs below the windows, largest error "
            << largest << " of its bound PASS\n";
}

// Histories whose pages hold values of far other magnitudes, as a split that carries FP16 weights must rescale between
// them (paged_attention_lanes.h, `gain`): pages 2^3 times as large each as the one before them, over 2^36 and again from
// the least, the same falling, and a page of zeros first, among and after them. Every row lies within checkOutput's
// bound of what it sums, a long chunk's and a verify step's.
void checkValueRange(metal::MetalBackend &backend, bool int8Queries, ops::AttentionVariant variant) {
  constexpr uint32_t kHistory = 1500, kRows = 70, kSteps = 13;
  double largest = 0;
  for (const bool rising : {true, false})
    for (const bool verify : {false, true}) {
      const Case data = makeCase(backend, kv::Format::Int8, int8Queries, variant, 1, verify ? kLaneRows : kRows, {kHistory});
      for (uint32_t token = 0; token < kHistory; ++token) {
        const uint32_t page = token / kPageTokens, step = page % kSteps;
        const bool zeros = page == 0 || page == 20 || page == 40;
        for (uint32_t head = 0; head < kKvHeads; ++head)
          data.pool.slab<float>(kLayer, SPLASH_KV_VALUE_SCALES, data.page(0, token))[
              splash_kv_scale_element(head, token % kPageTokens)] *=
              zeros ? 0.0f : std::ldexp(1.0f, 3 * int(rising ? step : kSteps - 1 - step) - 18);
      }
      const Staging staging = stage(backend, data, 0, verify ? kLaneRows : kRows, verify ? kPageTokens : 3 * kPageTokens);
      const ops::StepKind step = verify ? ops::StepKind::Decode : ops::StepKind::Prefill;
      run(backend, data, staging, planOf(data, staging, step), {}, step);
      largest = std::max(largest, checkOutput(data, staging, describe(data, verify ? "verify" : "prefill") +
                                                                 (rising ? ", pages of rising values" : ", pages of falling values")));
    }
  std::cout << "value range " << formatLabel(kv::Format::Int8, int8Queries)
            << (variant.windowTokens ? " window" : " whole") << ": pages of zeros and of values 2^36 apart, rising and "
            << "falling, largest error " << largest << " of its bound PASS\n";
}

// The bits of a step's output rows.
std::vector<uint16_t> outputBits(metal::MetalBackend &backend, const Case &data, const Staging &staging, ops::StepKind step) {
  run(backend, data, staging, planOf(data, staging, step), {}, step);
  const auto *begin = contents<uint16_t>(staging.output);
  return std::vector<uint16_t>(begin, begin + staging.output.sizeBytes() / 2);
}

// What a page's slots past a step's rows hold is nothing's: another chat's, or never written. Whatever is there moves no
// bit of the output, nor does what a later row of the step stores move one of an earlier row's.
void checkLeftovers(metal::MetalBackend &backend, kv::Format format, bool int8Queries, ops::AttentionVariant variant) {
  constexpr uint32_t kRows = kLaneRows;
  const bool quantized = format == kv::Format::Int8;
  for (const ops::StepKind step : {ops::StepKind::Decode, ops::StepKind::Prefill})
    for (const uint32_t history : {3U, 127U, 1100U, kWindow + 60}) {
      const Case data = makeCase(backend, format, int8Queries, variant, 1, kRows, {history});
      const uint32_t used = (history + kRows - 1) % kPageTokens + 1;
      require(used < kPageTokens, "a case without slots past its rows");
      const uint32_t id = data.page(0, history + kRows - 1);
      const auto leave = [&](float scale, float code) {
        for (uint32_t head = 0; head < kKvHeads; ++head)
          for (uint32_t place = used; place < kPageTokens; ++place)
            for (const uint32_t tensor : {SPLASH_KV_KEYS, SPLASH_KV_VALUES}) {
              if (quantized)
                data.pool.slab<float>(kLayer, tensor + 1, id)[splash_kv_scale_element(head, place)] = scale;
              for (uint32_t d = 0; d < kHeadDimension; ++d) {
                const uint64_t at = tensor == SPLASH_KV_KEYS ? splash_kv_key_element(head, place, d, kHeadDimension)
                                                             : data.pool.valueElement(head, place, d);
                if (quantized)
                  data.pool.slab<int8_t>(kLayer, tensor, id)[at] = int8_t(code);
                else
                  data.pool.slab<uint16_t>(kLayer, tensor, id)[at] = floatToBf16(code * scale);
              }
            }
      };
      const Staging staging = stage(backend, data, 0, kRows, kPageTokens);
      const std::string what = describe(data, step == ops::StepKind::Decode ? "verify" : "prefill");
      leave(0.0f, 0.0f);
      const std::vector<uint16_t> clean = outputBits(backend, data, staging, step);
      static_cast<void>(checkOutput(data, staging, what));
      std::vector<float> scales{1.0f, 1e9f, 1e30f};
      if (quantized) scales.insert(scales.end(), {INFINITY, NAN});
      for (const float scale : scales)
        for (const float code : {127.0f, -127.0f}) {
          leave(scale, code);
          require(outputBits(backend, data, staging, step) == clean,
                  what + ": the slots past its rows, of scale " + std::to_string(scale) + ", changed its output");
        }
      leave(0.0f, 0.0f);
      // The last row's values 2^40 times as large.
      for (uint32_t head = 0; head < kKvHeads; ++head)
        for (uint32_t d = 0; d < kHeadDimension; ++d) {
          uint16_t &value = contents<uint16_t>(
              staging.values)[uint64_t{head} * staging.stride * kHeadDimension + uint64_t{d} * staging.stride + kRows - 1];
          value = floatToBf16(std::ldexp(bf16ToFloat(value), 40));
        }
      const std::vector<uint16_t> loud = outputBits(backend, data, staging, step);
      const uint64_t earlier = uint64_t{kRows - 1} * kQueryHeads * kHeadDimension;
      require(std::equal(clean.begin(), clean.begin() + earlier, loud.begin()),
              what + ": the last row's values changed an earlier row's output");
    }
  std::cout << "leftovers: " << formatLabel(format, int8Queries) << (variant.windowTokens ? " window" : " whole")
            << ": slots past a step's rows, and its later rows, change no bit PASS\n";
}

// Values and queries near a float's least: the inverse of their power of two is past its largest. The output is as near
// the reference as any other's, less what flushing subnormal numbers takes.
void checkTiny(metal::MetalBackend &backend, bool int8Queries, ops::AttentionVariant variant) {
  constexpr uint32_t kHistory = 300, kRows = kLaneRows;
  const auto finite = [](const std::vector<uint16_t> &bits) {
    return std::all_of(bits.begin(), bits.end(), [](uint16_t value) { return std::isfinite(bf16ToFloat(value)); });
  };
  for (const ops::StepKind step : {ops::StepKind::Decode, ops::StepKind::Prefill}) {
    const char *const phase = step == ops::StepKind::Decode ? "verify" : "prefill";
    // Values of 2^-110 to 2^-132, by their scales; the rows' own as they are read from the pages.
    for (const int power : {-110, -122, -124, -126, -132}) {
      const Case data = makeCase(backend, kv::Format::Int8, int8Queries, variant, 1, kRows, {kHistory});
      for (uint32_t token = 0; token < kHistory; ++token)
        for (uint32_t head = 0; head < kKvHeads; ++head)
          data.pool.slab<float>(kLayer, SPLASH_KV_VALUE_SCALES, data.page(0, token))[
              splash_kv_scale_element(head, token % kPageTokens)] = std::ldexp(1.0f, power);
      const Staging staging = stage(backend, data, 0, kRows, kPageTokens);
      std::fill_n(contents<uint16_t>(staging.values), staging.values.sizeBytes() / 2, floatToBf16(std::ldexp(1.0f, power)));
      const std::vector<uint16_t> bits = outputBits(backend, data, staging, step);
      const std::string what = describe(data, phase) + ": values of 2^" + std::to_string(power);
      require(finite(bits), what + " gave an output that is not finite");
      for (const uint16_t value : bits)
        require(std::fabs(bf16ToFloat(value)) <= std::ldexp(128.0f, power), what + " gave a larger output");
    }
    // Queries so small that every token scores nothing: each row is its tokens' plain mean.
    if (kFamily.sinks) continue;
    for (const int power : {-100, -120, -126, -130, -133}) {
      const Case data = makeCase(backend, kv::Format::Int8, int8Queries, variant, 1, kRows, {kHistory});
      const Staging staging = stage(backend, data, 0, kRows, kPageTokens);
      auto *const queries = contents<uint16_t>(staging.queries);
      for (uint64_t at = 0; at < staging.queries.sizeBytes() / 2; ++at)
        queries[at] = floatToBf16(at % 3 ? std::ldexp(1.0f, power) : -std::ldexp(1.0f, power));
      const std::vector<uint16_t> bits = outputBits(backend, data, staging, step);
      const std::string what = describe(data, phase) + ": queries of 2^" + std::to_string(power);
      const StoredKv kv = stored(data, 0, 0, kHistory + kRows);
      for (uint32_t row = 0; row < kRows; ++row)
        for (uint32_t head = 0; head < kQueryHeads; ++head)
          for (uint32_t d = 0; d < kHeadDimension; ++d) {
            double mean = 0, mass = 0;
            for (uint32_t token = 0; token <= kHistory + row; ++token) {
              const double value = kv.values[kv.index(head / kGroup, token, d)];
              mean += value;
              mass += std::fabs(value);
            }
            mean /= kHistory + row + 1;
            mass /= kHistory + row + 1;
            const double actual = bf16ToFloat(bits[staging.outputIndex(0, head, row, d)]);
            require(std::isfinite(actual) && std::fabs(actual - mean) <= mass / 256 + ulpBf16(float(mean)),
                    what + " gave " + std::to_string(actual) + ", the tokens' mean " + std::to_string(mean));
          }
    }
  }
  std::cout << "tiny values and queries: " << formatLabel(kv::Format::Int8, int8Queries)
            << (variant.windowTokens ? " window" : " whole") << " PASS\n";
}

// Each row's parent; the anchor has none.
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

// A row attends its window of the history and its path's rows of the block, at their own slots.
Reference treeReference(const Case &data, const StoredKv &kv, uint32_t lane, const Tree &tree, uint32_t row,
                        uint32_t head) {
  const uint32_t history = data.histories[lane], kvHead = head / kGroup;
  const std::vector<uint32_t> path = tree.path(row);
  std::vector<uint32_t> tokens;
  for (uint32_t token = windowStart(data.variant, history + uint32_t(path.size()) - 1); token < history; ++token)
    tokens.push_back(token);
  for (const uint32_t on : path) tokens.push_back(history + on);
  const double sink = sinkLogit(data, head);
  std::array<double, kHeadDimension> queries{};
  for (uint32_t dimension = 0; dimension < kHeadDimension; ++dimension)
    queries[dimension] = query(lane, head, row, dimension);
  if (data.int8Queries) {
    float largest = 0;
    for (const double value : queries) largest = std::max(largest, float(std::fabs(value)));
    const test::Int8Block block = test::int8Block(largest);
    for (double &value : queries) value = double(test::int8Code(float(value), block)) * block.scale;
  }
  std::vector<double> scores(tokens.size());
  double maximum = sink;
  for (size_t i = 0; i < tokens.size(); ++i) {
    const double *keys = &kv.keys[kv.index(kvHead, tokens[i], 0)];
    double score = 0;
    for (uint32_t dimension = 0; dimension < kHeadDimension; ++dimension) score += queries[dimension] * keys[dimension];
    scores[i] = score / std::sqrt(double(kHeadDimension));
    maximum = std::max(maximum, scores[i]);
  }
  double denominator = std::exp(sink - maximum);
  for (double &score : scores) {
    score = std::exp(score - maximum);
    denominator += score;
  }
  Reference result;
  for (size_t i = 0; i < tokens.size(); ++i) {
    const double weight = scores[i] / denominator;
    const double *values = &kv.values[kv.index(kvHead, tokens[i], 0)];
    for (uint32_t dimension = 0; dimension < kHeadDimension; ++dimension) {
      result.output[dimension] += weight * values[dimension];
      result.mass[dimension] += weight * std::fabs(values[dimension]);
    }
  }
  return result;
}

double checkTreeRows(const Case &data, const Staging &staging, std::span<const Tree> trees,
                     std::span<const SplashLaneRows> blocks, const std::string &what) {
  double largest = 0;
  for (uint32_t lane = 0; lane < data.lanes; ++lane) {
    const uint32_t history = data.histories[lane];
    const StoredKv kv = stored(data, lane, windowStart(data.variant, history), history + blocks[lane].rows);
    for (uint32_t row = 0; row < blocks[lane].rows; ++row)
      for (uint32_t head = 0; head < kQueryHeads; ++head) {
        const Reference expected = treeReference(data, kv, lane, trees[lane], row, head);
        for (uint32_t dimension = 0; dimension < kHeadDimension; ++dimension) {
          const double actual = bf16ToFloat(
              contents<uint16_t>(staging.output)[staging.outputIndex(0, head, blocks[lane].first + row, dimension)]);
          const double bound = expected.mass[dimension] / 256 + ulpBf16(float(expected.output[dimension]));
          const double error = std::fabs(actual - expected.output[dimension]);
          if (!(std::isfinite(actual) && error <= bound))
            throw std::runtime_error(what + ": lane " + std::to_string(lane) + " tree row " + std::to_string(row) +
                                     " head " + std::to_string(head) + " dimension " + std::to_string(dimension) +
                                     " is " + std::to_string(actual) + ", the reference " +
                                     std::to_string(expected.output[dimension]) + " (bound " +
                                     std::to_string(bound) + ")");
          largest = std::max(largest, error / bound);
        }
      }
  }
  return largest;
}

// Rows of the second tile attend ancestors in the first. Without a window a chain equals the causal block bit for bit.
void checkTreeVerify(metal::MetalBackend &backend, kv::Format format, bool int8Queries, ops::AttentionVariant variant,
                     std::span<const uint32_t> histories) {
  constexpr uint32_t kRows = SPLASH_TARGET_VERIFY_ROWS;
  static_assert(kRows == 2 * kv::kAttentionTileRows, "a block of two tiles");
  const auto count = uint32_t(histories.size());
  const Case data = makeCase(backend, format, int8Queries, variant, count, kRows, {histories.begin(), histories.end()});
  std::array<Tree, 4> trees;
  for (uint32_t row = 0; row < kRows; ++row) {
    trees[0].parent.push_back(row ? row - 1 : 0);
    trees[1].parent.push_back(row == 8 ? 2 : row ? row - 1 : 0);
    trees[2].parent.push_back(row ? (row - 1) / 2 : 0);
    const uint32_t back = std::min(row, 1 + uint32_t((unit(seedOf(4, 3, 0, row, 0)) + 1) * 2) % 4);
    trees[3].parent.push_back(row ? row - back : 0);
  }
  const metal::MetalBuffer tree = zeroed(backend, uint64_t{count} * kRows * sizeof(SplashTreeRow));
  for (uint32_t lane = 0; lane < count; ++lane)
    for (uint32_t row = 0; row < kRows; ++row) contents<SplashTreeRow>(tree)[lane * kRows + row] = trees[lane].place(row);
  const Staging staging = stage(backend, data, 0, kRows, kPageTokens);
  const ops::AttentionPlan plan = planOf(data, staging, ops::StepKind::Decode);
  run(backend, data, staging, plan, tree, ops::StepKind::Decode);
  const std::string what = describe(data, "tree verify");
  checkStore(data, staging, what);
  std::array<SplashLaneRows, 4> blocks{};
  for (uint32_t lane = 0; lane < count; ++lane) blocks[lane] = {lane * kRows, kRows};
  const double largest = checkTreeRows(data, staging, trees, std::span(blocks).first(count), what);
  if (!variant.windowTokens) {
    const std::vector<uint16_t> trees16(contents<uint16_t>(staging.output),
                                        contents<uint16_t>(staging.output) + staging.output.sizeBytes() / 2);
    run(backend, data, staging, plan, {}, ops::StepKind::Decode);
    for (uint32_t row = 0; row < kRows; ++row)
      for (uint32_t head = 0; head < kQueryHeads; ++head)
        for (uint32_t dimension = 0; dimension < kHeadDimension; ++dimension) {
          const uint64_t at = staging.outputIndex(0, head, row, dimension);
          require(trees16[at] == contents<uint16_t>(staging.output)[at],
                  what + ": a chain's tree rows differ from its causal rows");
        }
  }
  std::cout << what << ": largest error " << largest << " of its bound PASS\n";
}

// The tree rows of no lane hold 0xFF, so that a lane that took another's would show.
void checkRaggedTreeVerify(metal::MetalBackend &backend, kv::Format format, bool int8Queries,
                           ops::AttentionVariant variant, const std::array<uint32_t, 8> &histories) {
  constexpr uint32_t kRows = SPLASH_TARGET_VERIFY_ROWS, kLanes = SPLASH_MAXIMUM_BATCH_WIDTH;
  const std::vector<uint32_t> blockRows = test::tiled(std::array<uint32_t, 8>{16, 5, 9, 12, 11, 1, 3, 7}, kLanes);
  const Case data = makeCase(backend, format, int8Queries, variant, kLanes, kRows, test::tiled(histories, kLanes));
  const Staging staging = stage(backend, data, 0, kRows, kPageTokens);
  const metal::MetalBuffer tree = poisoned(backend, uint64_t{kLanes} * kRows * sizeof(SplashTreeRow));
  std::array<Tree, kLanes> trees;
  std::array<SplashLaneRows, kLanes> blocks{};
  for (uint32_t lane = 0; lane < kLanes; ++lane) {
    blocks[lane] = {lane ? blocks[lane - 1].first + blocks[lane - 1].rows : 0, blockRows[lane]};
    for (uint32_t row = 0; row < blockRows[lane]; ++row) {
      const uint32_t back = std::min(row, 1 + uint32_t((unit(seedOf(5, lane, 0, row, 0)) + 1) * 2) % 4);
      trees[lane].parent.push_back(!row            ? 0
                                   : lane % 4 == 0 ? (row == 8 ? 2 : row - 1)
                                   : lane % 4 == 2 ? row - back
                                                   : (row - 1) / 2);
      contents<SplashTreeRow>(tree)[blocks[lane].first + row] = trees[lane].place(row);
    }
    contents<SplashLaneRows>(staging.layout)[lane] = blocks[lane];
  }
  run(backend, data, staging, planOf(data, staging, ops::StepKind::Decode), tree, ops::StepKind::Decode);
  const std::string what = describe(data, "ragged tree verify");
  const double largest = checkTreeRows(data, staging, trees, blocks, what);
  std::cout << what << ": lanes of 16, 5, 9, 12, 11, 1, 3 and 7 tree rows in turn, packed,"
            << " largest error " << largest << " of its bound PASS\n";
}

// Past the window's pages too.
void checkSplitCounts(metal::MetalBackend &backend, kv::Format format, bool int8Queries) {
  const auto counts = [&](const Case &data, std::span<const uint32_t> splitCounts) {
    const Staging staging = stage(backend, data, 0, kLaneRows, kPageTokens);
    const ops::AttentionPlan plan = planOf(data, staging, ops::StepKind::Decode);
    run(backend, data, staging, plan, {}, ops::StepKind::Decode);
    // Poisoned again before each split count.
    const ops::AttentionWorkspace workspace =
        ops::PagedAttention::workspace(data.lanes * kv::kAttentionMaximumSplits, kQueryHeads, data.layout);
    const metal::MetalBuffer partials = poisoned(backend, workspace.partialsBytes);
    const metal::MetalBuffer statistics = poisoned(backend, workspace.statisticsBytes);
    const std::vector<kv::ChunkedPrefillParams> sequences = sequencesOf(data, staging);
    for (const uint32_t splits : splitCounts) {
      std::memset(partials.contents(), 0xff, partials.sizeBytes());
      std::memset(statistics.contents(), 0xff, statistics.sizeBytes());
      std::memset(staging.output.contents(), 0xff, staging.output.sizeBytes());
      SplashAttentionParams params{.sequences = data.lanes, .first_sequence = 0, .rows = data.lanes * kLaneRows,
                                   .trees = 0, .last_rows = 0, .shared_pages = 0, .kv = data.layer,
                                   .sequence = {}, .tile_sequence = {}};
      for (uint32_t lane = 0; lane < data.lanes; ++lane) {
        params.sequence[lane] = {.committed_tokens = sequences[lane].committed_tokens,
                                 .row_bound = kLaneRows,
                                 .layout_row = 0,
                                 .stage_row = lane * kKvHeads * kPageTokens,
                                 .chunk_stride = kPageTokens,
                                 .page_table_entries = sequences[lane].page_table_entries,
                                 .split_count = splits,
                                 .first_tile = lane,
                                 .first_slot = lane * kKvHeads * splits,
                                 .block_stride = 0,
                                 .block_list = 0};
        ops::placeTiles(params, lane, lane, 1);
      }
      const SplashAttentionSplits listed = ops::listSplits(params, kKvHeads, plan.stepSplits()->parts);
      metal::CommandGraph graph;
      graph.add(plan.splitPipeline(), {staging.queries, partials, statistics, partials, staging.layout}, params,
                {kKvHeads, listed.threadgroups[1], 1},
                {laneParts ? kHeadDimension : metal::CommandGraph::kDefaultThreads, 1, 1});
      graph.alsoBind(listed);
      graph.addresses(data.tables);
      // What a reduce does not read is bound to the output rows.
      metal::BufferList reduce{partials,       statistics,     kFamily.gated ? staging.packed : staging.output,
                               staging.output, staging.output, staging.output,
                               staging.layout};
      if (kFamily.sinks) reduce.push_back(data.sinks);
      graph.add(plan.reducePipeline(), std::move(reduce), params, {kKvHeads, kLaneRows * kGroup, data.lanes},
                {kHeadDimension, 1, 1});
      graph.alsoBind(listed);
      static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
      checkOutput(data, staging, describe(data, "lanes") + " of " + std::to_string(splits) + " splits");
    }
  };
  // Many full pages and a masked tail in one split.
  counts(makeCase(backend, format, int8Queries, kWhole, 1, kLaneRows, {4091}), std::array<uint32_t, 1>{1});
  constexpr std::array<uint32_t, 9> laneCounts{
      1, 2, 3, 7, 17, 18, 19, 32, SPLASH_ATTENTION_LISTED_SPLITS / SPLASH_ATTENTION_LANE_PARTS(kGroup) / 3};
  counts(makeCase(backend, format, int8Queries, kWindowed, 3, kLaneRows, {4097, kWindow + 3, 10000}), laneCounts);
  std::array<uint32_t, kv::kAttentionMaximumSplits> every{};
  std::iota(every.begin(), every.end(), 1U);
  counts(makeCase(backend, format, int8Queries, kWindowed, 1, kLaneRows, {4103}), every);
  std::cout << "split counts: " << formatLabel(format, int8Queries)
            << " three lanes of 1-" << laneCounts.back() << " splits and one lane of 1-128 PASS\n";
}

void checkChunkSplits(metal::MetalBackend &backend, kv::Format format, bool int8Queries) {
  uint32_t chunk = 0;
  for (const auto &[variant, history, rows] :
       {std::tuple{kWindowed, 4103U, 1U}, std::tuple{kWhole, 3000U, 5U}, std::tuple{kWhole, 200U, 24U}}) {
    Case data = makeCase(backend, format, int8Queries, variant, 1, rows, {history});
    if (!data.parts) return;
    const Staging staging = stage(backend, data, 0, rows, kPageTokens);
    std::vector<uint32_t> counts;
    for (const uint32_t cores : {1U, 2U, 3U, 4U, 6U, 8U, 12U, 20U, 40U, 80U}) {
      data.cores = cores;
      const ops::AttentionPlan plan = planOf(data, staging, ops::StepKind::Prefill);
      if (std::find(counts.begin(), counts.end(), plan.sequences()[0].splits) != counts.end()) continue;
      counts.push_back(plan.sequences()[0].splits);
      std::memset(staging.output.contents(), 0xff, staging.output.sizeBytes());
      run(backend, data, staging, plan);
      checkOutput(data, staging, describe(data, "chunk") + " of " + std::to_string(counts.back()) + " splits");
    }
    require(counts.front() == kFamily.chunkSplits[chunk] && counts.size() > 1,
            "a chunk's split counts do not follow the cores: " + std::to_string(counts.front()) + " on one, of chunk " +
                std::to_string(chunk));
    ++chunk;
  }
  std::cout << "chunk split counts: " << formatLabel(format, int8Queries) << " on 1 to 80 cores PASS\n";
}

// Within one BF16 step of one pass's value.
void checkChunkPasses(metal::MetalBackend &backend, kv::Format format, bool int8Queries) {
  constexpr uint32_t kRows = 24;
  Case data = makeCase(backend, format, int8Queries, kWhole, 3, kRows, {100, 1100, 3000});
  if (!data.parts) return;
  data.cores = 1;
  const Staging staging = stage(backend, data, 0, kRows, kPageTokens);
  const auto outputs = [&](uint32_t passPages, const std::array<uint32_t, 3> &passes) {
    data.passPages = passPages;
    const ops::AttentionPlan plan = planOf(data, staging, ops::StepKind::Prefill);
    for (uint32_t lane = 0; lane < data.lanes; ++lane)
      require(plan.sequences()[lane].passes == passes[lane], "a chunk takes other passes than its history's");
    std::memset(staging.output.contents(), 0xff, staging.output.sizeBytes());
    run(backend, data, staging, plan);
    checkOutput(data, staging, describe(data, "chunk in passes of ") + std::to_string(passPages) + " pages");
    // The staging holds more rows than the command's.
    const auto *begin = contents<uint16_t>(staging.output);
    return std::vector<uint16_t>(begin, begin + size_t{data.lanes} * kRows * kQueryHeads * kHeadDimension);
  };
  const std::vector<uint16_t> whole = outputs(0, {1, 1, 1}), passes = outputs(16, {1, 2, 5});
  for (size_t i = 0; i < whole.size(); ++i) {
    const float value = bf16ToFloat(whole[i]);
    require(std::fabs(bf16ToFloat(passes[i]) - value) <= ulpBf16(value), "a chunk attends otherwise in passes");
  }
  std::cout << "chunk passes: " << formatLabel(format, int8Queries) << " of 16 pages, 1, 2 and 5 PASS\n";
}

void writeToken(const Case &data, uint32_t tensor, uint32_t head, uint32_t token,
                const std::array<float, kHeadDimension> &row) {
  const uint32_t id = data.page(0, token), place = token % kPageTokens;
  if (data.layout.format == kv::Format::Q4) {
    test::q4::Encoded(row).store(data.q4Row(tensor, 0, head, token));
    return;
  }
  float largest = 1e-30f;
  for (const float element : row) largest = std::max(largest, std::fabs(element));
  if (data.layout.format == kv::Format::Int8)
    data.pool.slab<float>(kLayer, tensor + 1, id)[splash_kv_scale_element(head, place)] = largest / 127;
  for (uint32_t dimension = 0; dimension < kHeadDimension; ++dimension) {
    const uint64_t at = tensor == SPLASH_KV_KEYS ? splash_kv_key_element(head, place, dimension, kHeadDimension)
                                                 : data.pool.valueElement(head, place, dimension);
    if (data.layout.format == kv::Format::Int8)
      data.pool.slab<int8_t>(kLayer, tensor, id)[at] = int8_t(std::lround(127 * row[dimension] / largest));
    else
      data.pool.slab<uint16_t>(kLayer, tensor, id)[at] = floatToBf16(row[dimension]);
  }
}

// Scores that rise by 60, and weights of 2^-20 that make the whole output; no row's bits follow its neighbours'.
void checkChunkReferences(metal::MetalBackend &backend, kv::Format format, bool int8Queries) {
  constexpr uint32_t kRows = 5, kHistory = 1500, kRow = 1, kHead = 3;
  for (const bool rising : {true, false}) {
    Case data = makeCase(backend, format, int8Queries, kWhole, 1, kRows, {kHistory});
    if (!data.parts) return;
    for (uint32_t kvHead = 0; kvHead < kKvHeads; ++kvHead) {
      std::array<float, kHeadDimension> along{};
      double squared = 0;
      for (uint32_t d = 0; d < kHeadDimension; ++d) {
        along[d] = query(0, kvHead * kGroup + kHead, kRow, d);
        squared += double(along[d]) * along[d];
      }
      for (uint32_t token = 0; token < (rising ? kHistory : 1); ++token) {
        const double score = rising ? 60.0 * token / kHistory : 14.0;
        std::array<float, kHeadDimension> key{};
        for (uint32_t d = 0; d < kHeadDimension; ++d)
          key[d] = float(score * std::sqrt(double(kHeadDimension)) / squared * along[d]) +
                   0.2f * unit(seedOf(6, 0, kvHead, token, d));
        writeToken(data, SPLASH_KV_KEYS, kvHead, token, key);
      }
      if (!rising) writeToken(data, SPLASH_KV_VALUES, kvHead, 0, {});
    }
    const std::string what = describe(data, rising ? "rising scores" : "a token that outweighs the rest");
    for (const uint32_t cores : {1U, 16U}) {
      data.cores = cores;
      const Staging staging = stage(backend, data, 0, kRows, kPageTokens);
      const ops::AttentionPlan plan = planOf(data, staging, ops::StepKind::Prefill);
      require((plan.sequences()[0].splits == 1) == (cores == 1), what + ": a chunk does not split as its cores ask");
      const auto outputs = [&] {
        run(backend, data, staging, plan);
        const auto *begin = contents<uint16_t>(staging.output);
        return std::vector<uint16_t>(begin, begin + staging.output.sizeBytes() / 2);
      };
      const std::vector<uint16_t> whole = outputs();
      const double largest = checkOutput(data, staging, what);
      for (uint32_t kvHead = 0; kvHead < kKvHeads; ++kvHead)
        for (uint32_t d = 0; d < kHeadDimension; ++d)
          contents<uint16_t>(staging.queries)[staging.queryIndex(0, kvHead * kGroup + kHead, kRow, d)] = 0;
      const std::vector<uint16_t> without = outputs();
      for (uint32_t row = 0; row < kRows; ++row)
        for (uint32_t head = 0; head < kQueryHeads; ++head)
          for (uint32_t d = 0; d < kHeadDimension; ++d) {
            const uint64_t at = staging.outputIndex(0, head, row, d);
            require((row == kRow && head % kGroup == kHead) || whole[at] == without[at],
                    what + ": a row's bits follow another row's scores");
          }
      std::cout << what << " in " << plan.sequences()[0].splits << " splits: largest error " << largest
                << " of its bound PASS\n";
    }
  }
}

// The first key of a row's window makes its output, and the key before it has no part in it.
void checkWindowEdges(metal::MetalBackend &backend, kv::Format format, bool int8Queries) {
  constexpr uint32_t kHead = 3;
  for (const bool verify : {false, true}) {
    const uint32_t rows = verify ? kLaneRows : 21, history = kWindow + (verify ? 60 : 53);
    const Case data = makeCase(backend, format, int8Queries, kWindowed, 1, rows, {history});
    for (uint32_t row = 0; row < rows; ++row)
      for (const uint32_t kvHead : {0U, 1U}) {
        const uint32_t token = history + row - kWindow - kvHead;
        std::array<float, kHeadDimension> along{}, key{};
        double squared = 0;
        for (uint32_t d = 0; d < kHeadDimension; ++d) {
          along[d] = query(0, kvHead * kGroup + kHead, row, d);
          squared += double(along[d]) * along[d];
        }
        for (uint32_t d = 0; d < kHeadDimension; ++d)
          key[d] = float(14.0 * std::sqrt(double(kHeadDimension)) / squared * along[d]) +
                   0.2f * unit(seedOf(6, 0, kvHead, token, d));
        writeToken(data, SPLASH_KV_KEYS, kvHead, token, key);
      }
    const Staging staging = stage(backend, data, 0, rows, kPageTokens);
    const ops::StepKind step = verify ? ops::StepKind::Decode : ops::StepKind::Prefill;
    run(backend, data, staging, planOf(data, staging, step), {}, step);
    const std::string what = describe(data, verify ? "verify with keys at its windows' edges"
                                                   : "prefill with keys at its windows' edges");
    const double largest = checkOutput(data, staging, what);
    std::cout << what << ": largest error " << largest << " of its bound PASS\n";
  }
}

// Within a bf16 step: in the reduce, or for a chunk's sequence of one split in its split.
void checkGatedRows(metal::MetalBackend &backend, kv::Format format, bool int8Queries, ops::StepKind step,
                    uint32_t cores) {
  const bool verify = step == ops::StepKind::Decode;
  const uint32_t lanes = verify ? 3 : 1, rows = verify ? kLaneRows : 24;
  Case data = makeCase(backend, format, int8Queries, kWhole, lanes, rows,
                       verify ? std::vector<uint32_t>{0, 300, 3000} : std::vector<uint32_t>{3000});
  data.cores = cores;
  const Staging staging = stage(backend, data, 0, rows, kPageTokens);
  const ops::AttentionPlan plan = planOf(data, staging, step);
  const auto outputs = [&] {
    run(backend, data, staging, plan, {}, step);
    const auto *begin = contents<uint16_t>(staging.output);
    return std::vector<uint16_t>(begin, begin + size_t{lanes} * rows * kQueryHeads * kHeadDimension);
  };
  const std::vector<uint16_t> open = outputs();
  setGates(staging, lanes);
  const std::vector<uint16_t> gated = outputs();
  for (uint32_t row = 0; row < lanes * rows; ++row)
    for (uint32_t head = 0; head < kQueryHeads; ++head)
      for (uint32_t d = 0; d < kHeadDimension; ++d) {
        const double gate = bf16ToFloat(contents<uint16_t>(staging.packed)[staging.gateIndex(0, head, row, d)]);
        const uint64_t at = staging.outputIndex(0, head, row, d);
        const double product = double(bf16ToFloat(open[at])) / (1 + std::exp(-gate));
        require(std::fabs(bf16ToFloat(gated[at]) - product) <= ulpBf16(float(product)),
                "a gated row is not its attention row times its gate's sigmoid");
      }
  std::cout << "gated rows: " << formatLabel(format, int8Queries)
            << (verify ? " lanes" : " of a chunk in " + std::to_string(plan.sequences()[0].splits) + " splits")
            << " PASS\n";
}

void checkWindowWithinHistory(metal::MetalBackend &backend, kv::Format format, bool int8Queries) {
  const auto outputs = [&](ops::AttentionVariant variant, bool verify, uint32_t lanes, uint32_t rows,
                           const std::vector<uint32_t> &histories) {
    const Case data = makeCase(backend, format, int8Queries, variant, lanes, rows, histories);
    const Staging staging = stage(backend, data, 0, rows, verify ? kPageTokens : (rows + 31) / 32 * 32);
    const ops::StepKind step = verify ? ops::StepKind::Decode : ops::StepKind::Prefill;
    run(backend, data, staging, planOf(data, staging, step), {}, step);
    const auto *begin = contents<uint16_t>(staging.output);
    return std::vector<uint16_t>(begin, begin + staging.output.sizeBytes() / 2);
  };
  const ops::AttentionVariant whole{.rotated = true, .windowTokens = 0};
  const std::vector<uint32_t> within = test::tiled(
      std::array<uint32_t, 8>{0, 31, 200, kWindow - 8, 1, 100, 300, kWindow - 16}, SPLASH_MAXIMUM_BATCH_WIDTH);
  require(outputs(kWindowed, true, within.size(), 8, within) == outputs(whole, true, within.size(), 8, within),
          "a windowed verify inside its window differs from the whole history's");
  require(outputs(kWindowed, false, 1, 300, {0}) == outputs(whole, false, 1, 300, {0}) &&
              outputs(kWindowed, false, 1, 24, {200}) == outputs(whole, false, 1, 24, {200}),
          "a windowed prefill inside its window differs from the whole history's");
  std::cout << "windows within the history: " << formatLabel(format, int8Queries)
            << " bit for bit the whole history's PASS\n";
}

// Its own row is zeros, and every other output keeps its bits.
void checkNonFiniteQueries(metal::MetalBackend &backend, bool int8Queries, ops::StepKind step, uint32_t cores) {
  constexpr uint32_t kRows = SPLASH_TARGET_VERIFY_ROWS, kHistory = 300;
  Case data = makeCase(backend, kv::Format::Int8, int8Queries, kWhole, 1, kRows, {kHistory});
  data.cores = cores;
  const Staging staging = stage(backend, data, 0, kRows, kPageTokens);
  const ops::AttentionPlan plan = planOf(data, staging, step);
  const auto outputs = [&] {
    run(backend, data, staging, plan, {}, step);
    const auto *begin = contents<uint16_t>(staging.output);
    return std::vector<uint16_t>(begin, begin + staging.output.sizeBytes() / 2);
  };
  const std::vector<uint16_t> clean = outputs();
  struct Poison final {
    uint32_t row, head, dimension;
    uint16_t bits;
  };
  constexpr std::array<Poison, 2> kPoisons{{{3, 5, 17, 0x7FC0}, {13, 26, 100, 0x7F80}}};
  for (const Poison &poison : kPoisons)
    contents<uint16_t>(staging.queries)[staging.queryIndex(0, poison.head, poison.row, poison.dimension)] =
        poison.bits;
  const std::vector<uint16_t> poisoned = outputs();
  for (uint32_t row = 0; row < kRows; ++row)
    for (uint32_t head = 0; head < kQueryHeads; ++head) {
      const bool hit = std::any_of(kPoisons.begin(), kPoisons.end(), [&](const Poison &poison) {
        return poison.row == row && poison.head == head;
      });
      for (uint32_t dimension = 0; dimension < kHeadDimension; ++dimension) {
        const uint64_t at = staging.outputIndex(0, head, row, dimension);
        require(hit ? bf16ToFloat(poisoned[at]) == 0.0f : poisoned[at] == clean[at],
                formatLabel(kv::Format::Int8, int8Queries) + ": row " + std::to_string(row) + " head " +
                    std::to_string(head) + " output " + std::to_string(bf16ToFloat(poisoned[at])) +
                    (hit ? " beside a non-finite query, not 0" : " changed beside another row's non-finite query"));
      }
    }
  std::cout << "non-finite queries: " << formatLabel(kv::Format::Int8, int8Queries)
            << (step == ops::StepKind::Decode ? "" : " of a chunk in " + std::to_string(plan.sequences()[0].splits) + " splits")
            << " write their rows alone as zeros PASS\n";
}

void checkPlans(metal::MetalBackend &backend) {
  const kv::Layout layout = layoutOf(kv::Format::Int8);
  const kv::Layout qwen{.attentionLayers = 1, .kvHeads = 4, .headDimension = 256};
  constexpr ops::Int8Activations off = ops::Int8Activations::Off;
  // A decode lane's plan, or past a verify block's rows a prompt chunk's.
  const auto planOf = [&](uint32_t rows, uint32_t history, uint32_t heads, const kv::Layout &of,
                          ops::AttentionVariant variant = {}) {
    const std::array sequence{ops::PagedAttention::chunkParams(history, rows, (history + rows + 31) / 32)};
    return ops::PagedAttention::plan(sequence, heads, of, test::onCores(ops::kApple10Attention, 16), off,
                                     ops::PagedAttention::workspace(ops::kAttentionSequenceSplits, heads, of),
                                     rows > SPLASH_TARGET_VERIFY_ROWS ? ops::StepKind::Prefill : ops::StepKind::Decode,
                                     variant);
  };
  if (kKvHeads == 2) {
    rejects([&] { (void)planOf(8, 0, kQueryHeads, layoutOf(kv::Format::Q4), kWindowed); },
            "no windowed attention", "a Q4-only page was read as a BF16 window");
    auto mixed = model::MuseGlimmerLayout{}.kvLayout();
    mixed.format = kv::Format::Q4;
    for (uint32_t rows : {8U, 257U}) {
      const auto full = planOf(rows, 8192, kQueryHeads, mixed, kWhole);
      const auto window = planOf(rows, 8192, kQueryHeads, mixed, kWindowed);
      require(full.layout.format == kv::Format::Q4 && window.layout.format == kv::Format::BFloat16 &&
                  full.splitPipeline().starts_with("attention_q4_") &&
                  window.splitPipeline().starts_with("attention_bf16_"),
              "mixed KV selected the wrong full or windowed attention");
    }
  }
  const auto splitsAfter = [&](uint32_t rows, uint32_t history, ops::AttentionVariant variant) {
    return planOf(rows, history, kQueryHeads, layout, variant).sequences()[0].splits;
  };
  require(kv::windowAttentionPages(512) == 18 && kv::windowAttentionPages(2047) == 66 &&
              splitsAfter(8, 0, kWindowed) == 1 &&
              splitsAfter(8, 1'000'000, kWindowed) == kv::windowAttentionPages(kWindow) &&
              splitsAfter(8, 1'000'000, kWhole) == 128,
          "a window's lane takes more splits than the pages it reads");
  // A windowed chunk keeps its splits as the history grows; a whole layer's that leaves cores idle takes more.
  require(splitsAfter(24, 2 * kWindow, kWindowed) == splitsAfter(24, 65536, kWindowed) &&
              splitsAfter(24, 1024, kWhole) < splitsAfter(24, 65536, kWhole),
          "a windowed chunk's splits follow its history, or a whole chunk's do not");
  for (const ops::AttentionVariant variant : {ops::AttentionVariant{.rotated = true, .windowTokens = 256},
                                              ops::AttentionVariant{.rotated = false, .windowTokens = 1024}})
    rejects([&] { (void)planOf(8, 0, kQueryHeads, layout, variant); }, "no attention kernel for the layer's variant",
            "a window the geometry has no kernels for was accepted");
  for (const ops::AttentionVariant variant : {kWindowed, kWhole})
    rejects([&] { (void)planOf(8, 0, 24, qwen, variant); }, "no attention kernel for the layer's variant",
            "a variant of a geometry without it was accepted");
  require(!planOf(8, 0, 24, qwen).sinks && planOf(8, 0, 24, qwen).reducePipeline() == "attention_reduce",
          "a geometry without sinks takes none");
  require(ops::PagedAttention::compiles(kQueryHeads, layout, kFamily.gated, kRotaryPairs,
                                        kFamily.gatesAfterQueries) &&
              !ops::PagedAttention::compiles(kQueryHeads, layout, kFamily.gated, kRotaryPairs,
                                             !kFamily.gatesAfterQueries) &&
              ops::PagedAttention::compiles(24, qwen, true, 32) &&
              !ops::PagedAttention::compiles(24, qwen, true, 32, true),
          "a geometry's kernels read the gates of another layout than they are compiled for");
  const metal::MetalBuffer buffer = zeroed(backend, 1 << 23), sinks = zeroed(backend, kQueryHeads * 4);
  const metal::MetalBuffer fewSinks = zeroed(backend, kQueryHeads * 4 - 4);
  const std::array chunk{ops::PagedAttention::chunkParams(0, 8, 1)};
  const ops::AttentionOutputRows output{buffer, buffer};
  const ops::LaneTable tables = ops::laneTable({std::array{buffer}});
  const std::array histories{ops::AttentionHistory{{1, 0}}};
  const ops::AttentionRows rows{buffer, 8, {}, buffer};
  const auto plan = planOf(8, 0, kQueryHeads, layout, kWindowed);
  metal::CommandGraph graph;
  if (kFamily.sinks) {
    rejects([&] {
      ops::PagedAttention::addAttention(graph, plan, buffer, buffer, buffer, chunk, tables, histories, rows, output);
    }, "attention sinks buffer holds", "a plan with sinks encoded without them");
    rejects([&] {
      ops::PagedAttention::addAttention(graph, plan, buffer, buffer, buffer, chunk, tables, histories, rows, output,
                                        fewSinks);
    }, "attention sinks buffer holds", "a plan with sinks encoded with too few");
  } else {
    rejects([&] {
      ops::PagedAttention::addAttention(graph, plan, buffer, buffer, buffer, chunk, tables, histories, rows, output,
                                        sinks);
    }, "the attention kernels take no sinks", "a plan of a geometry without sinks encoded with some");
  }
  if (kFamily.gated)
    rejects([&] {
      ops::PagedAttention::addAttention(graph, plan, buffer, buffer, buffer, chunk, tables, histories, rows,
                                        {fewSinks, buffer});
    }, "attention gate buffer holds", "a gated plan encoded without its packed rows");
  rejects([&] {
    ops::PagedAttention::addAttention(graph, planOf(8, 0, 24, qwen), buffer, buffer, buffer, chunk, tables,
                                      histories, rows, output, sinks);
  }, "the attention kernels take no sinks", "a plan without sinks encoded with some");
  require(graph.empty(), "a refused attention encoded a dispatch");
  std::cout << "variant plans PASS\n";
}

// An unrotated projection binds no table.
void checkProjection(metal::MetalBackend &backend, kv::Format format, bool rotated, bool float32, bool verify) {
  const ops::AttentionVariant variant{.rotated = rotated, .windowTokens = 0};
  const kv::Layout layout = layoutOf(format);
  const bool int8 = format == kv::Format::Int8;
  const uint32_t lanes = verify ? 3 : 1, rows = verify ? kLaneRows : 37, stride = verify ? kPageTokens : 64;
  const metal::MetalBuffer packed = zeroed(backend, uint64_t{lanes} * rows * kPackedWidth * 2);
  const metal::MetalBuffer ropeCos = rotated ? zeroed(backend, uint64_t{lanes} * rows * kRotaryPairs * 4) : metal::MetalBuffer{};
  const metal::MetalBuffer ropeSin = rotated ? zeroed(backend, ropeCos.sizeBytes()) : metal::MetalBuffer{};
  const metal::MetalBuffer queries = zeroed(backend, uint64_t{lanes} * kQueryHeads * stride * kHeadDimension * 2);
  uint64_t seed = (rotated ? 100 : 200) + (float32 ? 10 : 0) + (verify ? 1 : 0);
  for (uint64_t i = 0; i < packed.sizeBytes() / 2; ++i)
    contents<uint16_t>(packed)[i] = floatToBf16((i / kPackedWidth % 3 == 1 ? 0x1p-9f : 2.0f) * unit(seed++ << 20));
  for (uint64_t i = 0; rotated && i < ropeCos.sizeBytes() / 4; ++i) {
    const double angle = 3.14159265358979 * unit(seed++ << 20);
    contents<float>(ropeCos)[i] = float(std::cos(angle));
    contents<float>(ropeSin)[i] = float(std::sin(angle));
  }
  const auto weight = [&](uint32_t) { return float(1.0 + 0.3 * unit(seed++ << 20)); };
  const ops::NormWeights queryNorm = test::makeNormWeights(backend, kHeadDimension, float32, weight, kFamily.epsilon);
  const ops::NormWeights keyNorm = test::makeNormWeights(backend, kHeadDimension, float32, weight, kFamily.epsilon);
  std::vector<kv::ChunkedPrefillParams> sequences;
  const metal::MetalBuffer layoutRows = zeroed(backend, uint64_t{lanes} * sizeof(SplashLaneRows));
  uint32_t allPages = 0;
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    sequences.push_back(ops::PagedAttention::chunkParams(100 * lane, rows, (100 * lane + rows + 31) / 32));
    contents<SplashLaneRows>(layoutRows)[lane] = {lane * rows, rows};
    allPages += sequences.back().page_table_entries;
  }
  const auto spread = HostKvExtents::spread(allPages);
  HostKvExtents pool(backend, layout, spread.extentPages, spread.extents);
  std::vector<std::vector<uint32_t>> pageIds;
  std::vector<metal::MetalBuffer> tables;
  for (uint32_t lane = 0, first = 0; lane < lanes; first += sequences[lane++].page_table_entries) {
    pageIds.emplace_back(sequences[lane].page_table_entries);
    std::iota(pageIds.back().begin(), pageIds.back().end(), first);
    tables.push_back(zeroed(backend, uint64_t{sequences[lane].page_table_entries} * sizeof(SplashKvPage)));
    pool.writeTable(pageIds.back(), tables.back());
  }
  metal::CommandGraph graph;
  ops::PagedAttention::addProjection(graph, packed, queryNorm, keyNorm, ropeCos, ropeSin, queries, pool.layer(0),
                                     ops::laneTable({tables}), sequences, {layoutRows, lanes * rows}, kQueryHeads,
                                     layout, variant);
  const std::string kernel = std::string(int8 ? "attention_q8_qkv" : "attention_bf16_qkv") +
                             std::string(kFamily.suffix) + (rotated ? "" : "_nope") + std::string(kFamily.norms) +
                             (float32 ? "_f32" : "");
  require(graph.dispatches().size() == 1 && graph.dispatches()[0].pipelineName == kernel &&
              graph.dispatches()[0].threadsPerThreadgroup.x == kHeadDimension &&
              graph.dispatches()[0].buffers.size() == (rotated ? 7U : 5U) &&
              graph.dispatches()[0].addresses.buffers->size() == lanes,
          "the projection runs another kernel or binds tables it does not read");
  // The value and its scale, 0 for BF16.
  const auto stored = [&](uint32_t lane, uint32_t row, bool value, uint32_t head, uint32_t d) {
    const uint32_t token = sequences[lane].committed_tokens + row, id = pageIds[lane][token / 32], slot = token % 32;
    const uint64_t index =
        value ? pool.valueElement(head, slot, d) : splash_kv_key_element(head, slot, d, kHeadDimension);
    if (!int8)
      return std::pair{double(bf16ToFloat(pool.slab<uint16_t>(0, value ? SPLASH_KV_VALUES : SPLASH_KV_KEYS, id)[index])),
                       0.0};
    const double scale =
        pool.slab<float>(0, value ? SPLASH_KV_VALUE_SCALES : SPLASH_KV_KEY_SCALES, id)[splash_kv_scale_element(head, slot)];
    return std::pair{double(pool.slab<int8_t>(0, value ? SPLASH_KV_VALUES : SPLASH_KV_KEYS, id)[index]) * scale, scale};
  };
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  for (uint32_t lane = 0; lane < lanes; ++lane)
    for (uint32_t row = 0; row < rows; ++row) {
      const uint64_t packedRow = (uint64_t{lane} * rows + row) * kPackedWidth;
      const uint64_t rope = (uint64_t{lane} * rows + row) * kRotaryPairs;
      for (uint32_t head = 0; head < kQueryHeads + kKvHeads; ++head) {
        const bool isQuery = head < kQueryHeads;
        const uint32_t h = isQuery ? head : head - kQueryHeads;
        const uint16_t *source = contents<uint16_t>(packed) + packedRow +
                                 (isQuery ? h * kQueryStride : kQueryWidth + h * kHeadDimension);
        const uint16_t *out =
            contents<uint16_t>(queries) +
            (((uint64_t{lane} * kKvHeads + h / kGroup) * stride + row) * kGroup + h % kGroup) * kHeadDimension;
        const std::vector<double> normalized = test::rmsNorm(source, isQuery ? queryNorm : keyNorm, kHeadDimension);
        // A key is off by at most half its scale more.
        const auto output = [&](uint32_t d) {
          return isQuery ? std::pair{double(bf16ToFloat(out[d])), 0.0} : stored(lane, row, false, h, d);
        };
        for (uint32_t d = 0; d < kRotaryPairs; ++d) {
          if (!rotated) {
            for (const uint32_t at : {d, d + kRotaryPairs}) {
              const auto [actual, scale] = output(at);
              require(scale ? std::fabs(actual - normalized[at]) <= ulpBf16(float(normalized[at])) + 0.51 * scale
                            : test::roundedOnceToBf16(floatToBf16(float(actual)), normalized[at]),
                      "the unrotated prepare is not the norm rounded once");
            }
            continue;
          }
          const double first = bf16ToFloat(floatToBf16(float(normalized[d])));
          const double second = bf16ToFloat(floatToBf16(float(normalized[d + kRotaryPairs])));
          const double c = contents<float>(ropeCos)[rope + d], s = contents<float>(ropeSin)[rope + d];
          const double rotatedHalves[2] = {first * c - second * s, second * c + first * s};
          for (uint32_t half = 0; half < 2; ++half) {
            const auto [actual, scale] = output(d + half * kRotaryPairs);
            require(std::fabs(actual - rotatedHalves[half]) <=
                        ulpBf16(float(rotatedHalves[half])) +
                            ulpBf16(float(std::max(std::fabs(first), std::fabs(second)))) + 0.51 * scale,
                    "the prepare's rotation differs from NeoX's half split in fp64");
          }
        }
        if (!isQuery)
          for (uint32_t d = 0; d < kHeadDimension; ++d) {
            const double source_value = bf16ToFloat(source[kKvHeads * kHeadDimension + d]);
            const auto [actual, scale] = stored(lane, row, true, h, d);
            require(scale ? std::fabs(actual / scale - std::nearbyint(source_value / scale)) <= 1
                          : actual == source_value,
                    "the prepare's value store differs");
          }
      }
    }
  // Q4 packs the BF16 keys and values just checked: every code and both group parameters, across page boundaries.
  if (kKvHeads == 2 && !rotated && !int8) {
    const auto q4 = layoutOf(kv::Format::Q4);
    HostKvExtents compressed(backend, q4, spread.extentPages, spread.extents);
    for (uint32_t lane = 0; lane < lanes; ++lane) compressed.writeTable(pageIds[lane], tables[lane]);
    metal::CommandGraph encoded;
    const auto q4Queries = zeroed(backend, queries.sizeBytes());
    ops::PagedAttention::addProjection(encoded, packed, queryNorm, keyNorm, {}, {}, q4Queries, compressed.layer(0),
                                       ops::laneTable({tables}), sequences, {layoutRows, lanes * rows}, kQueryHeads,
                                       q4, variant);
    static_cast<void>(backend.submitCommandAsync(encoded.dispatches()).wait());
    require(!std::memcmp(queries.contents(), q4Queries.contents(), queries.sizeBytes()), "Q4 changed the queries");
    for (uint32_t lane = 0; lane < lanes; ++lane)
      for (uint32_t row = 0; row < rows; ++row) {
        const uint32_t token = sequences[lane].committed_tokens + row;
        for (uint32_t head = 0; head < kKvHeads; ++head)
          for (const uint32_t tensor : {SPLASH_KV_KEYS, SPLASH_KV_VALUES}) {
            std::array<float, kHeadDimension> source;
            for (uint32_t d = 0; d < kHeadDimension; ++d)
              source[d] = float(stored(lane, row, tensor == SPLASH_KV_VALUES, head, d).first);
            const auto dest =
                test::q4::row(compressed, 0, tensor, pageIds[lane][token / kPageTokens], head, token % kPageTokens);
            require(test::q4::Encoded(source).matches(dest), "Q4 projection differs from packing the BF16 projection");
          }
      }
  }
  std::cout << "attention prepare: " << kv::formatName(format) << (rotated ? " RoPE 64" : " NoPE")
            << (verify ? " lanes" : " chunk") << (float32 ? " f32" : " bf16") << " norms PASS\n";
}

// A row's position times each pair's inverse frequency, up to the KV ceiling.
void checkRopeTables(metal::MetalBackend &backend) {
  const std::vector<uint32_t> positions{0, 1, 511, 512, 4097, 262143, kv::kMaximumLogicalTokens - 1};
  const auto rows = uint32_t(positions.size());
  const metal::MetalBuffer targetPositions = zeroed(backend, rows * 3 * 4);
  for (uint32_t row = 0; row < rows; ++row)
    std::fill_n(contents<uint32_t>(targetPositions) + row * 3, 3, positions[row]);
  const metal::MetalBuffer inverse = zeroed(backend, kRotaryPairs * 4);
  model::rotaryInverseFrequencies(kFamily.theta, kRotaryPairs, {}, {contents<float>(inverse), kRotaryPairs});
  const metal::MetalBuffer cosine = zeroed(backend, rows * kRotaryPairs * 4), sine = zeroed(backend, cosine.sizeBytes());
  const metal::MetalBuffer draft = zeroed(backend, SPLASH_DRAFT_ROPE_PAIRS * 4);
  metal::CommandGraph graph;
  ops::RoPE::addTables(graph, targetPositions, draft, inverse, draft, cosine, sine, draft, draft, {rows, 0, 1.0F},
                       2048, kRotaryPairs);
  require(graph.dispatches().size() == 1 && graph.dispatches()[0].pipelineName == "rope_build_tables_p64",
          "tables of 64 pairs run another kernel");
  rejects([&] {
    ops::RoPE::addTables(graph, targetPositions, draft, inverse, draft, cosine, sine, draft, draft, {rows, 0, 1.0F},
                         2048, 48);
  }, "no RoPE table kernel for the target's rotary pairs", "tables of pairs no kernel builds were accepted");
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  double largest = 0;
  for (uint32_t row = 0; row < rows; ++row)
    for (uint32_t pair = 0; pair < kRotaryPairs; ++pair) {
      const float angle = float(positions[row]) * contents<float>(inverse)[pair];
      const double frequency = std::pow(double{kFamily.theta}, -double(pair) / kRotaryPairs);
      require(std::fabs(double(contents<float>(inverse)[pair]) - frequency) <= 1e-6 * frequency,
              "the inverse frequencies are not NeoX's of the family's theta");
      largest = std::max({largest, std::fabs(contents<float>(cosine)[row * kRotaryPairs + pair] - std::cos(double{angle})),
                          std::fabs(contents<float>(sine)[row * kRotaryPairs + pair] - std::sin(double{angle}))});
    }
  require(largest < 1e-6, "the tables of 64 pairs lost precision");
  std::cout << "RoPE tables of 64 pairs to position " << positions.back() << ": largest error " << largest
            << " PASS\n";
}

// Every row, or each sequence's last as row `lane`, under its own gates. A chunk in parts leaves the table to the
// projection.
void checkOutputRows(metal::MetalBackend &backend, uint32_t lanes, uint32_t rows, std::vector<uint32_t> histories,
                     ops::StepKind step, uint32_t lastSplits = 1) {
  constexpr uint32_t kWidth = kQueryHeads * kHeadDimension;
  Case data = makeCase(backend, kv::Format::Int8, false, kWindowed, lanes, rows, std::move(histories));
  // On one core a chunk takes one split a sequence, which writes its rows itself.
  data.cores = 1;
  const Staging staging = stage(backend, data, 0, rows, (rows + kPageTokens - 1) / kPageTokens * kPageTokens);
  setGates(staging, lanes);
  const ops::AttentionPlan plan = planOf(data, staging, step);
  if (plan.chunk)
    for (const auto &sequence : plan.sequences())
      require(sequence.splits == 1, "a chunk in parts took more than one split a sequence on one core");
  run(backend, data, staging, plan, {}, step);
  const auto attend = [&](const ops::AttentionPlan &of, const ops::AttentionOutputRows &output) {
    const metal::MetalBuffer partials = poisoned(backend, of.workspace().partialsBytes);
    const metal::MetalBuffer statistics = poisoned(backend, of.workspace().statisticsBytes);
    const auto [graph, prepared] = encode(data, staging, of, partials, statistics, {}, &output);
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    return std::pair{graph.dispatches().back().pipelineName, prepared.layout};
  };
  const std::string writer = plan.chunk ? plan.splitPipeline() : std::string(plan.reducePipeline());
  if (step == ops::StepKind::Prefill) {
    const metal::MetalBuffer last = poisoned(backend, uint64_t{lanes} * kWidth * 2);
    const ops::AttentionPlan tails = ops::PagedAttention::lastTiles(plan);
    const bool reduced = plan.chunk && lastSplits > 1;
    if (plan.chunk)
      for (uint32_t lane = 0; lane < lanes; ++lane)
        require(tails.sequences()[lane].splits == plan.sequences()[lane].lastSplits &&
                    tails.sequences()[lane].splits == lastSplits,
                "a chunk's last rows took other splits than its plan states, or than their parts'");
    require(attend(tails, {staging.packed, last, ops::AttentionOutput::Last}) ==
                std::pair{reduced ? std::string(tails.reducePipeline()) : writer, ops::LinearInput::Plain},
            "the last rows ran another kernel or wrote a table");
    for (uint32_t lane = 0; lane < lanes; ++lane) {
      const uint16_t *alone = contents<uint16_t>(last) + uint64_t{lane} * kWidth;
      const uint16_t *among = contents<uint16_t>(staging.output) + staging.outputIndex(lane, 0, rows - 1, 0);
      // In one split the row's bits are its row's among them; in more, the same sums in another order.
      for (uint32_t i = 0; i < kWidth; ++i)
        require(reduced ? std::fabs(bf16ToFloat(alone[i]) - bf16ToFloat(among[i])) <= 0x1p-6f : alone[i] == among[i],
                "a lane's last row differs from its row among every row's");
    }
  }
  const uint32_t outputRows = lanes * rows, tiles = (outputRows + 7) / 8;
  const auto tableScratch = [&] {
    return ops::LinearScratch{zeroed(backend, ops::tableBytes(kWidth, uint64_t{tiles} * 8)),
                              zeroed(backend, ops::tableSumsBytes(ops::LinearInput::Table16, kWidth, outputRows)),
                              {},
                              {}};
  };
  const ops::LinearScratch scratch = tableScratch(), expected = tableScratch();
  const metal::MetalBuffer tabled = poisoned(backend, uint64_t{outputRows} * kWidth * 2);
  require(attend(plan, {staging.packed, tabled, ops::AttentionOutput::Every, scratch, ops::LinearInput::Table16}) ==
              (plan.chunk ? std::pair{writer, ops::LinearInput::Plain}
                          : std::pair{writer + "_table16", ops::LinearInput::Table16}),
          "rows for a table ran another kernel, or reported another layout than they have");
  require(!std::memcmp(tabled.contents(), staging.output.contents(), tabled.sizeBytes()),
          "the rows for a table differ from the plain ones");
  if (plan.chunk) return;
  metal::CommandGraph reference;
  test::addReferencePreparation(reference, ops::LinearInput::Table16, staging.output, expected.input,
                                expected.sums, kWidth, tiles);
  static_cast<void>(backend.submitCommandAsync(reference.dispatches()).wait());
  require(!std::memcmp(scratch.input.contents(), expected.input.contents(), scratch.input.sizeBytes()),
          "the table reduce's table differs from its rows' preparation");
  // Compared as values: the seed of a padding row is -0 where no producer writes.
  const auto *sums = contents<float>(scratch.sums), *preparedSums = contents<float>(expected.sums);
  require(std::equal(sums, sums + scratch.sums.sizeBytes() / sizeof(float), preparedSums),
          "the table reduce's sums differ from its rows' preparation");
}

// The store alone, so that NaNs cannot reach the attention: rounding, subnormal and constant scales, ties, invalid
// groups.
void checkQ4Edges(metal::MetalBackend &backend) {
  constexpr uint32_t rows = 8;
  const Case data = makeCase(backend, kv::Format::Q4, false, kWhole, 1, rows, {29});
  const Staging staging = stage(backend, data, 0, rows, kPageTokens);
  for (uint32_t row = 0; row < rows; ++row)
    for (uint32_t head = 0; head < kKvHeads; ++head)
      for (uint32_t d = 0; d < kHeadDimension; ++d) {
        const uint32_t i = d % test::q4::kGroup;
        const auto value = [&](uint32_t group) -> float {
          switch (group % 8) {
          case 0: return row % 2 ? -0.0f : 0.0f;
          case 1: return -1.5f;
          case 2: return 3;
          case 3: return i == 0 ? -182 : i == 1 ? 0.87109375f : 0;
          case 4: return i == 1 ? 0x1.2cp-19f : 0;
          case 5: return i == 0 ? INFINITY : 0;
          case 6: return i == 31 ? NAN : 0;
          default: {
            constexpr std::array<float, rows> scales{3, 5, 7, 11, 13, 0.375f, 0x1.8p-11f, 0x1.4p-18f};
            return scales[row] * (i == 0 ? -8.0f : i == 1 ? 7.0f : float((i - 2) % 15) - 7.5f);
          }
          }
        };
        const uint32_t group = (head * kHeadDimension + d) / test::q4::kGroup;
        contents<uint16_t>(staging.keys)[(head * kPageTokens + row) * kHeadDimension + d] = floatToBf16(value(group));
        contents<uint16_t>(staging.values)[(head * kHeadDimension + d) * kPageTokens + row] = floatToBf16(value(7 - group));
      }
  metal::CommandGraph graph;
  test::addStagedStore(graph, data.layer, staging.keys, staging.values, data.tables, sequencesOf(data, staging),
                        {staging.layout, rows}, data.layout);
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  checkStore(data, staging, "Q4 groups");
  std::cout << "Q4 KV store and rounding edges PASS\n";
}

// Q4 has no windows.
void checkLanes(metal::MetalBackend &backend, kv::Format format, bool int8Queries) {
  using Histories = std::vector<uint32_t>;
  checkVerify(backend, format, int8Queries, kWhole,
              test::tiled(std::array<uint32_t, 8>{0, 31, 1000, 2047, 5, 4096, 513, 300}, SPLASH_MAXIMUM_BATCH_WIDTH));
  checkTreeVerify(backend, format, int8Queries, kWhole, Histories{0, 31, 1000, 2047});
  // The longest within four times the mean, or 64 lanes of 16 rows would not run in parts (PagedAttention::plan).
  checkRaggedTreeVerify(backend, format, int8Queries, kWhole, {1000, 31, 1288, 2, 3, 2047, 11, 0});
  if (kFamily.gated) checkGatedRows(backend, format, int8Queries, ops::StepKind::Decode, 16);
  if (format == kv::Format::Q4) return;
  // Before, at and past their windows.
  for (const Histories &histories :
       {Histories{0}, Histories{kWindow - 1, kWindow}, Histories{kWindow + 1, kWindow + 32, 2 * kWindow - 1},
        Histories{0, kWindow - 7, 4097, 10000},
        test::tiled(std::array<uint32_t, 8>{31, 32, 4096, 7, kWindow + 8, 2047, 9000, 1}, SPLASH_MAXIMUM_BATCH_WIDTH)})
    checkVerify(backend, format, int8Queries, kWindowed, histories);
  // Two tiles, before, at and past their windows.
  for (const Histories &histories :
       {Histories{0, kWindow - 7, 4097, 10000}, Histories{kWindow - 1, kWindow, kWindow + 1, kWindow + 32}})
    checkTreeVerify(backend, format, int8Queries, kWindowed, histories);
  // Lanes 0, 1 and 5 of each eight past or at their windows, the others over short histories.
  checkRaggedTreeVerify(backend, format, int8Queries, kWindowed, {4097, kWindow, 7, 0, 5, 4600, 9, 2});
  checkSplitCounts(backend, format, int8Queries);
  if (format == kv::Format::Int8) checkNonFiniteQueries(backend, int8Queries, ops::StepKind::Decode, 16);
}

} // namespace

// Page `id` as the host attends it.
cpu::HistoryAttention::Page hostPage(const Case &data, uint32_t id) {
  if (data.layout.format == kv::Format::BFloat16)
    return {data.pool.slab<uint16_t>(kLayer, SPLASH_KV_KEYS, id), data.pool.slab<uint16_t>(kLayer, SPLASH_KV_VALUES, id)};
  return {data.pool.slab<int8_t>(kLayer, SPLASH_KV_KEYS, id), data.pool.slab<int8_t>(kLayer, SPLASH_KV_VALUES, id),
          data.pool.slab<float>(kLayer, SPLASH_KV_KEY_SCALES, id), data.pool.slab<float>(kLayer, SPLASH_KV_VALUE_SCALES, id)};
}

// The host attends the first pages of a history (PagedAttention::shared,
// cpu::HistoryAttention), and the GPU's reduce joins its part with those of the
// splits over the others: the reference still, for any share of whole pages up
// to all of them, steps of whole tiles and not, and a step after others of its
// command. A share of none is the plan as it was. Without the host's part, whose
// slots hold NaNs, every row is zeros, as the reduce writes any row whose
// statistics are NaN (checkNonFiniteQueries).
void checkHostShare(metal::MetalBackend &backend) {
  if (!cpu::HistoryAttention::supported()) {
    std::cout << "a history shared with the host: no matrix units\n";
    return;
  }
  using Elements = cpu::HistoryAttention::Elements;
  cpu::HistoryAttention codes({kKvHeads, kGroup, 256}), wide({kKvHeads, kGroup, 256, Elements::Bf16});
  // INT8 queries take the tile kernel, bf16 ones the kernel in SIMD lanes, whose splits skip the host's pages too.
  for (const auto &[format, int8Queries] :
       {std::pair{kv::Format::Int8, true}, std::pair{kv::Format::Int8, false}, std::pair{kv::Format::BFloat16, false}})
  for (const auto &[history, before, rows, pages] :
       {std::tuple{4103U, 0U, 64U, 51U}, std::tuple{4103U, 0U, 64U, 1U}, std::tuple{4096U, 0U, 64U, 128U},
        std::tuple{3000U, 130U, 77U, 40U}, std::tuple{700U, 0U, 5U, 12U}, std::tuple{4096U, 1024U, 1024U, 45U}}) {
    cpu::HistoryAttention &host = format == kv::Format::BFloat16 ? wide : codes;
    Case data = makeCase(backend, format, int8Queries, kWhole, 1, before + rows, {history});
    data.parts = false; // Apple9's, whose chunks attend in tiles
    const Staging staging = stage(backend, data, before, rows, (rows + kPageTokens - 1) / kPageTokens * kPageTokens);
    if (before) { // the rows before, into their pages
      const Staging first = stage(backend, data, 0, before, (before + kPageTokens - 1) / kPageTokens * kPageTokens);
      run(backend, data, first, planOf(data, first, ops::StepKind::Prefill));
    }
    const ops::AttentionPlan alone = planOf(data, staging, ops::StepKind::Prefill);
    require(ops::PagedAttention::shared(alone, 0).sequences()[0].splits == alone.sequences()[0].splits,
            "a share of no pages changes the plan");
    run(backend, data, staging, alone);
    const std::string what = describe(data, "host's share") + " of " + std::to_string(pages) + " pages of " +
                             std::to_string(history + before) + " tokens";
    const double gpu = checkOutput(data, staging, what + ", the GPU alone");

    const ops::AttentionPlan plan = ops::PagedAttention::shared(alone, pages);
    const uint32_t parts = ops::PagedAttention::hostParts(plan), partRows = ops::PagedAttention::hostRows(plan),
                   stepParts = (rows * kGroup + partRows - 1) / partRows;
    std::vector<uint64_t> slots;
    for (uint32_t head = 0; head < kKvHeads; ++head)
      for (uint32_t part = 0; part < stepParts; ++part)
        slots.push_back(ops::PagedAttention::hostSlot(plan, part / parts, head, part % parts));
    auto kept = std::make_shared<cpu::HistoryAttention::History>();
    for (uint32_t page = 0; page < pages; ++page) kept->push_back(hostPage(data, data.pages[0][page]));
    for (const bool attends : {true, false}) {
      const metal::MetalBuffer partials = poisoned(backend, plan.workspace().partialsBytes);
      const metal::MetalBuffer statistics = poisoned(backend, plan.workspace().statisticsBytes);
      std::memset(staging.output.contents(), 0xff, staging.output.sizeBytes());
      if (attends) {
        std::atomic<bool> done{false};
        host.queue({[] { return true; }, kept, contents<uint16_t>(staging.queries), staging.stride, rows, partRows, slots,
                    contents<float>(partials), contents<float>(statistics), [&] { done = true; }});
        for (int i = 0; !done; ++i) {
          require(i < 100000, what + ": the host never ended");
          std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
      }
      metal::CommandGraph graph;
      const std::vector<kv::ChunkedPrefillParams> sequences = sequencesOf(data, staging);
      const ops::AttentionRows command{staging.layout, rows, {}, staging.splits};
      const std::vector<ops::AttentionHistory> histories(1, {data.layer});
      size_t waits = 0;
      test::addStagedStore(graph, data.layer, staging.keys, staging.values, data.tables, sequences, command, data.layout);
      static_cast<void>(ops::PagedAttention::addAttention(
          graph, plan, staging.queries, partials, statistics, sequences, data.tables, histories, command,
          ops::AttentionOutputRows{staging.packed, staging.output}, data.sinks,
          [&] { waits = waits * 100 + graph.dispatches().size(); }));
      require(waits == 2 && graph.dispatches().size() == 3, what + ": the host is not awaited between split and reduce");
      static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
      if (attends) {
        const double both = checkOutput(data, staging, what);
        std::cout << what << ": " << both << " of the bound, the GPU alone " << gpu << '\n';
      } else {
        for (uint64_t i = 0; i < uint64_t{rows} * kQueryHeads * kHeadDimension; ++i)
          require(bf16ToFloat(contents<uint16_t>(staging.output)[i]) == 0.0f,
                  what + ": a row without the host's part is " +
                      std::to_string(bf16ToFloat(contents<uint16_t>(staging.output)[i])) + ", not the zeros of a NaN sum");
      }
    }
  }
  std::cout << "a history shared with the host PASS\n";
}

// The same through ops::HistoryShare, as a prompt command uses it: two steps of
// one layer in one command, which share the pages before the command, the second
// attending the first's rows on the GPU. A job past its bound fails the command,
// which ends all the same; a step out of its order is refused.
void checkHistoryShare(metal::MetalBackend &backend, kv::Format format) {
  if (!cpu::HistoryAttention::supported()) return;
  using namespace std::chrono_literals;
  constexpr uint32_t history = 4103, rows = 64;
  Case data = makeCase(backend, format, format == kv::Format::Int8, kWhole, 1, 2 * rows, {history});
  data.parts = false;
  const auto refused = [](const std::string &what, auto &&call) {
    try {
      call();
    } catch (const std::logic_error &) { // std::invalid_argument is one
      return;
    }
    throw std::runtime_error("HistoryShare takes " + what);
  };
  for (const double part : {0.0, 1.0, -0.5, double(NAN)})
    refused("a part of " + std::to_string(part), [&] { ops::HistoryShare(backend, part, kQueryHeads, data.layout, 1s); });
  refused("Q4 pages", [&] { ops::HistoryShare(backend, 0.5, kQueryHeads, layoutOf(kv::Format::Q4), 1s); });

  ops::HistoryShare share(backend, 0.5, kQueryHeads, data.layout, 5s);
  constexpr uint32_t least = ops::HistoryShare::kLeastPages, most = ops::HistoryShare::kMostPages;
  for (const auto &[committed, end, expected] :
       {std::tuple{0U, 8192U, 0U}, std::tuple{least * 32 - 1, 8192U, 0U}, std::tuple{least * 32, 8192U, least},
        std::tuple{4096U, 4096U, 64U}, std::tuple{4032U, 4032U, 0U}, std::tuple{8192U, 12288U, 192U},
        std::tuple{40960U, 45056U, most}, std::tuple{126976U, 131072U, most}})
    require(share.pages(committed, end) == expected, "HistoryShare takes " + std::to_string(share.pages(committed, end)) +
                                                         " pages of " + std::to_string(committed) + " to " +
                                                         std::to_string(end) + " tokens, not " + std::to_string(expected));

  const uint32_t pages = share.pages(history, history + 2 * rows);
  require(pages == 66, "the command's share is not half its pages");
  uint32_t asked = 0;
  const auto kept = [&] {
    ++asked;
    cpu::HistoryAttention::History of;
    for (uint32_t page = 0; page < pages; ++page) of.push_back(hostPage(data, data.pages[0][page]));
    return of;
  };
  struct Step final {
    Staging staging;
    ops::AttentionPlan plan;
    metal::MetalBuffer partials, statistics;
  };
  const auto encode = [&](ops::HistoryShare &by, metal::CommandGraph &graph) {
    std::vector<Step> steps;
    for (uint32_t first = 0; first < 2 * rows; first += rows) {
      Staging staging = stage(backend, data, first, rows, rows);
      ops::AttentionPlan plan = ops::PagedAttention::shared(planOf(data, staging, ops::StepKind::Prefill), pages);
      metal::MetalBuffer partials = poisoned(backend, plan.workspace().partialsBytes),
                         statistics = poisoned(backend, plan.workspace().statisticsBytes);
      steps.push_back({std::move(staging), std::move(plan), std::move(partials), std::move(statistics)});
    }
    by.begin();
    for (const Step &step : steps) {
      const Staging &staging = step.staging;
      const std::vector<kv::ChunkedPrefillParams> sequences = sequencesOf(data, staging);
      const ops::AttentionRows command{staging.layout, rows, {}, staging.splits};
      const std::vector<ops::AttentionHistory> histories(1, {data.layer});
      test::addStagedStore(graph, data.layer, staging.keys, staging.values, data.tables, sequences, command, data.layout);
      by.add(graph, kLayer, step.plan, staging.queries, staging.stride, step.partials, step.statistics, kept);
      require(!by.joined(), "HistoryShare is joined before its part is awaited");
      static_cast<void>(ops::PagedAttention::addAttention(
          graph, step.plan, staging.queries, step.partials, step.statistics, sequences, data.tables, histories, command,
          ops::AttentionOutputRows{staging.packed, staging.output}, data.sinks, [&] { by.wait(graph); }));
    }
    return steps;
  };
  for (uint32_t round = 0; round < 3; ++round) { // the pages packed for one command are not the next one's
    metal::CommandGraph graph;
    asked = 0;
    const std::vector<Step> steps = encode(share, graph);
    require(asked == 1, "HistoryShare asks for a layer's pages " + std::to_string(asked) + " times a command");
    metal::CommandTicket ticket = backend.submitCommandAsync(graph.command());
    share.queue();
    static_cast<void>(ticket.wait());
    require(share.finish().has_value(), "HistoryShare failed: " + share.reason());
    for (const Step &step : steps) static_cast<void>(checkOutput(data, step.staging, "HistoryShare's step"));
  }
  // A command nobody reads, whose GPU work never raises what the jobs wait for: they are done at once without a value
  // written, the share goes on, and the next command's rows are right.
  {
    ops::HistoryShare stopped(backend, 0.5, kQueryHeads, data.layout, 2s);
    for (uint32_t round = 0; round < 2; ++round) {
      metal::CommandGraph graph;
      const std::vector<Step> steps = encode(stopped, graph);
      stopped.queue();
      std::this_thread::sleep_for(20ms); // the pages are packed, or being so
      require(!stopped.idle(), "HistoryShare's jobs ran before the GPU's rows were there");
      const auto from = std::chrono::steady_clock::now();
      stopped.giveUp();
      const auto took = std::chrono::steady_clock::now() - from;
      require(stopped.idle() && took < 500ms, "HistoryShare's jobs go on after a command was given up");
      require(stopped.finish().has_value(), "a command given up stops HistoryShare: " + stopped.reason());
      for (const Step &step : steps)
        for (const metal::MetalBuffer &buffer : {step.partials, step.statistics}) {
          const metal::MetalBuffer untouched = poisoned(backend, buffer.sizeBytes());
          require(!std::memcmp(buffer.contents(), untouched.contents(), buffer.sizeBytes()), "a job nobody reads did its work");
        }
      metal::CommandGraph next;
      const std::vector<Step> read = encode(stopped, next);
      metal::CommandTicket ticket = backend.submitCommandAsync(next.command());
      stopped.queue();
      static_cast<void>(ticket.wait());
      require(stopped.finish().has_value(), "HistoryShare failed after a command given up: " + stopped.reason());
      for (const Step &step : read) static_cast<void>(checkOutput(data, step.staging, "HistoryShare's step after one given up"));
    }
  }
  {
    ops::HistoryShare late(backend, 0.5, kQueryHeads, data.layout, 1us);
    metal::CommandGraph graph;
    const std::vector<Step> steps = encode(late, graph);
    metal::CommandTicket ticket = backend.submitCommandAsync(graph.command());
    late.queue();
    static_cast<void>(ticket.wait()); // ends, whatever its rows hold
    require(!late.finish().has_value(), "HistoryShare calls a job on time that ran past 1 us");
    for (int i = 0; !late.idle(); ++i) {
      require(i < 100000, "HistoryShare's late job never ended");
      std::this_thread::sleep_for(100us);
    }
  }
  {
    metal::CommandGraph graph;
    const Staging staging = stage(backend, data, 0, rows, rows);
    const ops::AttentionPlan alone = planOf(data, staging, ops::StepKind::Prefill);
    const ops::AttentionPlan plan = ops::PagedAttention::shared(alone, pages);
    const metal::MetalBuffer partials = poisoned(backend, plan.workspace().partialsBytes),
                             statistics = poisoned(backend, plan.workspace().statisticsBytes);
    const auto add = [&](uint32_t layer, const ops::AttentionPlan &of, const metal::MetalBuffer &to, auto &&from) {
      share.add(graph, layer, of, staging.queries, staging.stride, to, statistics, from);
    };
    share.begin();
    refused("a wait for nothing", [&] { share.wait(graph); });
    refused("a plan that shares nothing", [&] { add(kLayer, alone, partials, kept); });
    refused("fewer pages than the plan's", [&] {
      add(kLayer, plan, partials, [&] {
        cpu::HistoryAttention::History of = kept();
        of.pop_back();
        return of;
      });
    });
    share.begin();
    refused("partials that end early", [&] { add(kLayer, plan, poisoned(backend, 4096), kept); });
    add(kLayer, plan, partials, kept);
    refused("a second part before the first is awaited", [&] { add(kLayer, plan, partials, kept); });
    share.cancel("the test ends here");
    require(share.idle(), "a cancelled HistoryShare still reads a command's buffers");
  }
  std::cout << "HistoryShare over " << (format == kv::Format::Int8 ? "INT8" : "BF16") << " pages PASS\n";
}

int main(int argc, char **argv) {
  try {
    const bool alone = argc == 3 && argv[2] == std::string_view("leftovers");
    require(argc == 2 || alone, "usage: attention-variants METALLIB [leftovers]");
    metal::MetalBackend backend(argv[1]);
    for (const ops::AttentionVariant variant : {kWindowed, kWhole}) {
      for (const bool int8Queries : {false, true}) {
        checkLeftovers(backend, kv::Format::Int8, int8Queries, variant);
        checkTiny(backend, int8Queries, variant);
      }
      checkLeftovers(backend, kv::Format::BFloat16, false, variant);
    }
    if (alone) return 0;
    checkPlans(backend);
    if (kKvHeads == 2) {
      checkHostShare(backend);
      for (const kv::Format format : {kv::Format::Int8, kv::Format::BFloat16}) checkHistoryShare(backend, format);
    }
    checkRopeTables(backend);
    if (kKvHeads == 2) {
      constexpr auto q4 = kv::Format::Q4;
      checkQ4Edges(backend);
      checkPrefill(backend, q4, false, kWhole, 31, 517, {129});
      checkPrefill(backend, q4, false, kWhole, 8191, 35, {17});
      checkChunkPasses(backend, q4, false);
      checkChunkReferences(backend, q4, false);
      for (const uint32_t cores : {1U, 16U}) checkGatedRows(backend, q4, false, ops::StepKind::Prefill, cores);
    }
    for (const bool rotated : {true, false})
      for (const bool float32 : test::familyNorms(kGeometry))
        for (const bool verify : {false, true})
          for (const kv::Format format : {kv::Format::Int8, kv::Format::BFloat16})
            checkProjection(backend, format, rotated, float32, verify);
    checkOutputRows(backend, 1, 301, {kWindow + 88}, ops::StepKind::Prefill, kFamily.chunkSplits[0]);
    for (const ops::StepKind step : {ops::StepKind::Prefill, ops::StepKind::Decode})
      checkOutputRows(backend, 3, kLaneRows, {0, kWindow - 7, 4097}, step);
    std::cout << "output rows: every row and last rows of chunks, and lanes' with Table16 PASS\n";
    for (const auto &[format, int8Queries] : {std::pair{kv::Format::Int8, false}, std::pair{kv::Format::Int8, true},
                                              std::pair{kv::Format::BFloat16, false}}) {
      // On either side of a window and of a page, and one chunk again as several.
      checkPrefill(backend, format, int8Queries, kWindowed, 0, 2048);
      checkPrefill(backend, format, int8Queries, kWindowed, kWindow / 2, 2048);
      for (const uint32_t history : {31U, 32U, kWindow - 1, kWindow, kWindow + 1, kWindow + 32})
        for (const uint32_t rows : {1U, 8U, 33U})
          checkPrefill(backend, format, int8Queries, kWindowed, history, rows);
      // A short, unaligned split beyond the window catches reuse of PV weights on Apple10 without shader validation.
      for (uint32_t repeat = 0; repeat < (format == kv::Format::BFloat16 ? 4u : 1u); ++repeat)
        checkPrefill(backend, format, int8Queries, kWindowed, 4130, 35, {17});
      checkPrefill(backend, format, int8Queries, kWindowed, 4103, 2048, {509});
      checkPrefill(backend, format, int8Queries, kWindowed, kWindow + 188, 1057, {31, 512});
      checkPrefill(backend, format, int8Queries, kWindowed, kWindow - 7, 13, {1, 3});
      checkPrefill(backend, format, int8Queries, kWhole, 0, 300);
      checkPrefill(backend, format, int8Queries, kWhole, 300, 517, {129});
      checkWindowEdges(backend, format, int8Queries);
      if (format == kv::Format::Int8)
        for (const ops::AttentionVariant variant : {kWindowed, kWhole}) checkValueRange(backend, int8Queries, variant);
      checkChunkSplits(backend, format, int8Queries);
      checkChunkPasses(backend, format, int8Queries);
      checkChunkReferences(backend, format, int8Queries);
      checkWindowWithinHistory(backend, format, int8Queries);
      if (kFamily.gated)
        for (const uint32_t cores : {1U, 16U})
          checkGatedRows(backend, format, int8Queries, ops::StepKind::Prefill, cores);
    }
    for (const bool int8Queries : {false, true})
      for (const uint32_t cores : {1U, 16U}) checkNonFiniteQueries(backend, int8Queries, ops::StepKind::Prefill, cores);
    for (const bool parts : {false, true}) {
      if (parts && backend.capabilities().gpuClass() == GpuClass::Apple9) break;
      laneParts = parts;
      std::cout << "decode lanes in " << (parts ? "parts" : "tiles") << '\n';
      if (kKvHeads == 2) checkLanes(backend, kv::Format::Q4, false);
      checkLanes(backend, kv::Format::Int8, false);
      checkLanes(backend, kv::Format::Int8, true);
      checkLanes(backend, kv::Format::BFloat16, false);
    }
    std::cout << "attention variants: PASS\n";
  } catch (const std::exception &error) {
    std::cerr << "attention variants: FAIL: " << error.what() << '\n';
    return 1;
  }
}
