#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "HostKvExtents.hpp"
#include "TestChecks.hpp"
#include "TestFamilies.hpp"
#include "ops/AttentionPlanning.hpp"
#include "ops/PagedAttention.hpp"
#include "Q8PageFormatReference.hpp"
#include "ops/KernelCalibration.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

using namespace splash::kv;
using splash::test::HostKvExtents;

namespace {

constexpr uint32_t kQueryHeads = 24;
constexpr uint32_t kQueryHeadsPerKvHead = 6;
// The test library's store of the K/V the test stages (attention_store_test.metal).
constexpr std::string_view kChunkedPrefillStorePipeline = "test_staged_kv_store_q8";
constexpr std::string_view kPrefillAttentionSplitPipeline = "attention_q8_chunk";
constexpr std::string_view kPrefillAttentionReducePipeline = "attention_chunk_reduce";
struct AttentionPipelines {
  id<MTLComputePipelineState> split;
  id<MTLComputePipelineState> reduce;
};

uint64_t attentionIndex(uint32_t stride, uint32_t head, uint32_t row,
                        uint32_t dimension) {
  uint32_t kvHead = head / kQueryHeadsPerKvHead;
  uint32_t localHead = head % kQueryHeadsPerKvHead;
  return ((uint64_t{kvHead} * stride + row) * kQueryHeadsPerKvHead +
          localHead) *
             kHeadDimension +
         dimension;
}

// The attention's output of a row, as the reduce writes the out-projection's
// input rows: [row][query head][dimension].
uint64_t outputIndex(uint32_t head, uint32_t row, uint32_t dimension) {
  return (uint64_t{row} * kQueryHeads + head) * kHeadDimension + dimension;
}

using splash::test::require;

id<MTLBuffer> makeBuffer(id<MTLDevice> device, uint64_t bytes) {
  id<MTLBuffer> result =
      [device newBufferWithLength:std::max<uint64_t>(bytes, 1)
                          options:MTLResourceStorageModeShared];
  if (!result)
    throw std::runtime_error("Metal buffer allocation failed");
  std::memset(result.contents, 0, result.length);
  return result;
}

id<MTLComputePipelineState> makePipeline(id<MTLDevice> device,
                                         id<MTLLibrary> library,
                                         const char *name) {
  id<MTLFunction> function =
      [library newFunctionWithName:[NSString stringWithUTF8String:name]];
  if (!function)
    throw std::runtime_error(std::string("missing Metal kernel: ") + name);
  NSError *error = nil;
  id<MTLComputePipelineState> result =
      [device newComputePipelineStateWithFunction:function error:&error];
  if (!result)
    throw std::runtime_error(error.localizedDescription.UTF8String);
  return result;
}

void finish(id<MTLCommandBuffer> command) {
  [command commit];
  [command waitUntilCompleted];
  if (command.status != MTLCommandBufferStatusCompleted) {
    std::string message = "Metal command failed";
    if (command.error) {
      message += ": ";
      message += command.error.localizedDescription.UTF8String;
    }
    throw std::runtime_error(message);
  }
}

float keyPattern(uint32_t token, uint32_t head, uint32_t dimension,
                 uint32_t variant = 0) {
  int32_t centered = int32_t((uint64_t{token + 13 * variant} * 37 +
                               head * 101 + dimension * 17 +
                               uint64_t{token + variant} * dimension * 3) %
                              2003) -
                     1001;
  return float(centered) / 2002.0f;
}

float valuePattern(uint32_t token, uint32_t head, uint32_t dimension,
                   uint32_t variant = 0) {
  int32_t centered = int32_t((uint64_t{token + 17 * variant} * 53 +
                               head * 79 + dimension * 29 +
                               uint64_t{token + variant} * dimension * 5) %
                              2011) -
                     1005;
  return float(centered) / 1005.0f;
}

float queryPattern(uint32_t row, uint32_t head, uint32_t dimension) {
  int32_t centered = int32_t((uint64_t{row} * 43 + head * 67 +
                               dimension * 11 +
                               uint64_t{head} * dimension * 7) %
                              1019) -
                     509;
  return float(centered) / 2036.0f;
}

// The attention layer under test is the second of a pool's two, so its region
// starts past the first one's in every extent.
constexpr uint32_t kLayer = 1;

// A pool of extents for the oracle's geometry, one layer ahead of the tested
// one, and the dispatches' residency for them: kernels reach the extents only
// through page entries.
struct Pool {
  std::vector<id<MTLBuffer>> extents;
  std::unique_ptr<HostKvExtents> pages;

  Pool(id<MTLDevice> device, HostKvExtents::Geometry geometry) {
    Layout layout{kLayer + 1, kKvHeads, kHeadDimension};
    std::vector<HostKvExtents::Extent> views;
    for (uint32_t extent = 0; extent < geometry.extents; ++extent) {
      extents.push_back(makeBuffer(
          device, HostKvExtents::extentBytes(layout, geometry.extentPages)));
      views.push_back({static_cast<std::byte *>(extents.back().contents),
                       extents.back().gpuAddress});
    }
    pages = std::make_unique<HostKvExtents>(layout, geometry.extentPages,
                                            std::move(views));
  }
  void use(id<MTLComputeCommandEncoder> encoder, MTLResourceUsage usage) const {
    for (id<MTLBuffer> extent : extents)
      [encoder useResource:extent usage:usage];
  }
};

struct Case {
  ChunkedPrefillParams params;
  // The layer's place in the pool's extents.
  SplashKvLayer layer{};
  // Page ids, and their entries for the kernels.
  std::vector<uint32_t> pageTable;
  id<MTLBuffer> pageTableBuffer;
  std::unique_ptr<Pool> pool;
  id<MTLBuffer> chunkKeys;
  id<MTLBuffer> chunkValues;
  id<MTLBuffer> queries;
  // The packed projection rows, from which the reduce reads each query
  // head's gate: every gate +inf, whose sigmoid is 1, so that it writes each
  // attention row as it is into the output rows (outputIndex).
  id<MTLBuffer> packed;
  id<MTLBuffer> output;
  id<MTLBuffer> partials;
  id<MTLBuffer> statistics;
  // The command's one sequence's rows (SplashLaneRows), written as each
  // dispatch is encoded from the case's params.
  id<MTLBuffer> layout;

  template <typename T> T *slab(uint32_t tensor, uint32_t logicalPage) const {
    return pool->pages->slab<T>(kLayer, tensor, pageTable[logicalPage]);
  }
};

uint64_t keyChunkIndex(uint32_t stride, uint32_t head, uint32_t token,
                       uint32_t dimension) {
  return (uint64_t{head} * stride + token) * kHeadDimension + dimension;
}

uint64_t valueChunkIndex(uint32_t stride, uint32_t head, uint32_t token,
                         uint32_t dimension) {
  return (uint64_t{head} * kHeadDimension + dimension) * stride + token;
}

// The case's pages are mixed over three or more extents of its pool, with
// pages to spare that no table leases.
Case makeCase(id<MTLDevice> device, uint32_t committed, uint32_t chunk,
              uint32_t stride) {
  Case result;
  uint32_t pages = (committed + chunk + kPageTokens - 1) / kPageTokens;
  const auto geometry = HostKvExtents::spread(2 * pages + 1);
  result.pool = std::make_unique<Pool>(device, geometry);
  result.pageTable = HostKvExtents::mixedPages(geometry, pages, committed + chunk);
  result.params = {committed, chunk, stride, pages};
  result.layer = result.pool->pages->layer(kLayer);
  require(chunkedPrefillValidationError(result.params).empty(),
          "invalid generated params");
  result.pageTableBuffer = makeBuffer(device, pages * sizeof(SplashKvPage));
  result.pool->pages->writeTable(result.pageTable, result.pageTableBuffer.contents);
  uint64_t chunkElements = uint64_t{kKvHeads} * stride * kHeadDimension;
  result.chunkKeys = makeBuffer(device, chunkElements * sizeof(BFloat16Bits));
  result.chunkValues =
      makeBuffer(device, chunkElements * sizeof(BFloat16Bits));
  uint64_t queryElements = uint64_t{kQueryHeads} * stride * kHeadDimension;
  result.queries = makeBuffer(device, queryElements * sizeof(BFloat16Bits));
  constexpr uint64_t kPackedWidth = uint64_t{2 * kQueryHeads + 2 * kKvHeads} * kHeadDimension;
  result.packed = makeBuffer(device, stride * kPackedWidth * sizeof(BFloat16Bits));
  for (uint64_t row = 0; row < stride; ++row)
    for (uint32_t head = 0; head < kQueryHeads; ++head)
      std::fill_n(static_cast<BFloat16Bits *>(result.packed.contents) + row * kPackedWidth +
                      (uint64_t{head} * 2 + 1) * kHeadDimension,
                  kHeadDimension, BFloat16Bits{0x7f80});
  result.output = makeBuffer(device, queryElements * sizeof(BFloat16Bits));
  const auto workspace = splash::ops::PagedAttention::workspace(splash::ops::kAttentionSequenceSplits, kQueryHeads,
                                                               {1, kKvHeads, kHeadDimension});
  result.partials = makeBuffer(device, workspace.partialsBytes);
  result.statistics = makeBuffer(device, workspace.statisticsBytes);
  result.layout = makeBuffer(device, sizeof(SplashLaneRows));
  return result;
}

void fillHistory(Case &data) {
  std::vector<float> pageKeys;
  std::vector<float> pageValues;
  auto quantized = std::make_unique<Q8LayerPage>();
  uint32_t committedPages =
      (data.params.committed_tokens + kPageTokens - 1) / kPageTokens;
  for (uint32_t logicalPage = 0; logicalPage < committedPages; ++logicalPage) {
    uint32_t valid = std::min(kPageTokens,
                              data.params.committed_tokens -
                                  logicalPage * kPageTokens);
    pageKeys.assign(uint64_t{valid} * kKvHeads * kHeadDimension, 0.0f);
    pageValues.assign(uint64_t{valid} * kKvHeads * kHeadDimension, 0.0f);
    for (uint32_t token = 0; token < valid; ++token) {
      uint32_t global = logicalPage * kPageTokens + token;
      for (uint32_t head = 0; head < kKvHeads; ++head) {
        for (uint32_t dimension = 0; dimension < kHeadDimension;
             ++dimension) {
          uint64_t index = logicalIndex(token, head, dimension);
          pageKeys[index] = bfloat16ToFloat(
              floatToBFloat16(keyPattern(global, head, dimension)));
          pageValues[index] = bfloat16ToFloat(
              floatToBFloat16(valuePattern(global, head, dimension)));
        }
      }
    }
    quantizeLayerPage(pageKeys, pageValues, valid, *quantized);
    std::copy(quantized->keys.begin(), quantized->keys.end(),
              data.slab<int8_t>(SPLASH_KV_KEYS, logicalPage));
    std::copy(quantized->keyScales.begin(), quantized->keyScales.end(),
              data.slab<float>(SPLASH_KV_KEY_SCALES, logicalPage));
    std::copy(quantized->values.begin(), quantized->values.end(),
              data.slab<int8_t>(SPLASH_KV_VALUES, logicalPage));
    std::copy(quantized->valueScales.begin(), quantized->valueScales.end(),
              data.slab<float>(SPLASH_KV_VALUE_SCALES, logicalPage));
  }
}

void fillCurrent(Case &data, uint32_t variant = 0, uint32_t queryOffset = 0) {
  auto *keys = static_cast<BFloat16Bits *>(data.chunkKeys.contents);
  auto *values = static_cast<BFloat16Bits *>(data.chunkValues.contents);
  auto *queries = static_cast<BFloat16Bits *>(data.queries.contents);
  std::memset(keys, 0, data.chunkKeys.length);
  std::memset(values, 0, data.chunkValues.length);
  for (uint32_t head = 0; head < kKvHeads; ++head) {
    for (uint32_t token = 0; token < data.params.chunk_tokens; ++token) {
      uint32_t global = data.params.committed_tokens + token;
      for (uint32_t dimension = 0; dimension < kHeadDimension; ++dimension) {
        keys[keyChunkIndex(data.params.chunk_stride, head, token, dimension)] =
            floatToBFloat16(keyPattern(global, head, dimension, variant));
        values[valueChunkIndex(data.params.chunk_stride, head, token,
                               dimension)] =
            floatToBFloat16(valuePattern(global, head, dimension, variant));
      }
    }
  }
  for (uint32_t head = 0; head < kQueryHeads; ++head) {
    for (uint32_t token = 0; token < data.params.chunk_tokens; ++token) {
      for (uint32_t dimension = 0; dimension < kHeadDimension; ++dimension) {
        queries[attentionIndex(data.params.chunk_stride, head, token,
                               dimension)] =
            floatToBFloat16(queryPattern(queryOffset + token, head, dimension));
      }
    }
  }
}

// The case's rows as a dispatch's one sequence (SplashAttentionParams), its
// tiles taking `splits` history splits each.
SplashAttentionParams sequenceParams(const Case &data, uint32_t splits = 0) {
  SplashAttentionParams params{.sequences = 1, .first_sequence = 0, .rows = data.params.chunk_tokens,
                               .tiles = attentionTiles(data.params.chunk_tokens), .trees = 0, .last_rows = 0,
                               .kv = data.layer, .sequence = {}, .tile_sequence = {}};
  params.sequence[0] = {.committed_tokens = data.params.committed_tokens,
                        .row_bound = data.params.chunk_tokens,
                        .layout_row = 0,
                        .stage_row = 0,
                        .chunk_stride = data.params.chunk_stride,
                        .page_table_entries = data.params.page_table_entries,
                        .split_count = splits,
                        .first_tile = 0,
                        .first_slot = 0,
                        .block_stride = 0,
                        .block_list = 0};
  return params;
}

// The command's page tables at `index`, a lane table (kernels/common/
// lane_table.h) of each sequence's in turn, which the encoder makes resident.
void setPageTables(id<MTLComputeCommandEncoder> encoder, std::span<const id<MTLBuffer>> tables, NSUInteger index) {
  std::vector<uint64_t> addresses;
  for (id<MTLBuffer> table : tables) {
    addresses.push_back(table.gpuAddress);
    [encoder useResource:table usage:MTLResourceUsageRead];
  }
  [encoder setBytes:addresses.data() length:addresses.size() * sizeof(uint64_t) atIndex:index];
}

// The case's one sequence as the command's layout: its rows from row 0.
void setLayout(id<MTLComputeCommandEncoder> encoder, const Case &data, NSUInteger index) {
  *static_cast<SplashLaneRows *>(data.layout.contents) = {0, data.params.chunk_tokens};
  [encoder setBuffer:data.layout offset:0 atIndex:index];
}

void encodeStore(id<MTLComputeCommandEncoder> encoder,
                 id<MTLComputePipelineState> pipeline, const Case &data) {
  const SplashAttentionParams params = sequenceParams(data);
  [encoder setComputePipelineState:pipeline];
  setLayout(encoder, data, 0);
  [encoder setBuffer:data.chunkKeys offset:0 atIndex:1];
  [encoder setBuffer:data.chunkValues offset:0 atIndex:2];
  [encoder setBytes:&params length:sizeof(params) atIndex:3];
  setPageTables(encoder, std::span(&data.pageTableBuffer, 1), 4);
  data.pool->use(encoder, MTLResourceUsageWrite);
  [encoder dispatchThreadgroups:MTLSizeMake(kKvHeads, data.params.chunk_tokens, 1)
             threadsPerThreadgroup:MTLSizeMake(kHeadDimension, 1, 1)];
}

// The case's plan in a prompt chunk's workspace on a GPU of 16 cores.
splash::ops::AttentionPlan planOf(const Case &data) {
  const std::array sequence{data.params};
  const splash::kv::Layout layout{1, kKvHeads, kHeadDimension};
  return splash::ops::PagedAttention::plan(
      sequence, kQueryHeads, layout, splash::test::onCores(splash::ops::kApple10Attention, 16),
      splash::ops::Int8Activations::Off,
      splash::ops::PagedAttention::workspace(splash::ops::kAttentionSequenceSplits, kQueryHeads, layout),
      splash::ops::StepKind::Prefill);
}

void encodeAttention(id<MTLComputeCommandEncoder> encoder,
                     const AttentionPipelines &pipelines, const Case &data,
                     const SplashAttentionParams *overrideParams = nullptr) {
  const auto plan = planOf(data);
  require(plan.workspace().partialsBytes <= data.partials.length &&
              plan.workspace().statisticsBytes <= data.statistics.length,
          "attention splits exceed the shared arena");
  // A sequence of one split writes its rows itself; another's splits leave
  // partials for the reduce. Its history is too short for two passes.
  require(plan.sequences()[0].passes == 1, "the chunk reads its history in passes");
  const SplashAttentionChunkParams params{
      .attention = overrideParams ? *overrideParams : sequenceParams(data, plan.sequences()[0].splits),
      .sequence = 0, .entry_shift = 0, .pass = 0, .pass_pages = plan.passPages(), .passes = {1}, .place_sequence = {}};
  const auto split = plan.splitGroups(plan.dispatches()[0]), reduce = plan.chunkReduceGroups(plan.sequences()[0]);
  [encoder setComputePipelineState:pipelines.split];
  [encoder setBuffer:data.queries offset:0 atIndex:0];
  [encoder setBuffer:data.partials offset:0 atIndex:1];
  [encoder setBuffer:data.statistics offset:0 atIndex:2];
  [encoder setBuffer:data.packed offset:0 atIndex:3];
  [encoder setBuffer:data.output offset:0 atIndex:4];
  setLayout(encoder, data, 5);
  [encoder setBytes:&params length:sizeof(params) atIndex:6];
  setPageTables(encoder, std::span(&data.pageTableBuffer, 1), 7);
  data.pool->use(encoder, MTLResourceUsageRead);
  [encoder dispatchThreadgroups:MTLSizeMake(split.x, split.y, split.z)
             threadsPerThreadgroup:MTLSizeMake(kHeadDimension, 1, 1)];
  if (params.attention.sequence[0].split_count == 1) return;
  [encoder setComputePipelineState:pipelines.reduce];
  [encoder setBuffer:data.partials offset:0 atIndex:0];
  [encoder setBuffer:data.statistics offset:0 atIndex:1];
  [encoder setBuffer:data.packed offset:0 atIndex:2];
  [encoder setBuffer:data.output offset:0 atIndex:3];
  setLayout(encoder, data, 4);
  [encoder setBytes:&params length:sizeof(params) atIndex:5];
  [encoder dispatchThreadgroups:MTLSizeMake(reduce.x, reduce.y, reduce.z)
             threadsPerThreadgroup:MTLSizeMake(kHeadDimension, 1, 1)];
}

float loadKey(const Case &data, uint32_t token, uint32_t head,
              uint32_t dimension) {
  uint32_t logicalPage = token / kPageTokens;
  uint32_t pageToken = token % kPageTokens;
  float scale = data.slab<const float>(SPLASH_KV_KEY_SCALES, logicalPage)[
      splash_kv_scale_element(head, pageToken)];
  return float(data.slab<const int8_t>(SPLASH_KV_KEYS, logicalPage)[
             splash_kv_key_element(head, pageToken, dimension)]) *
         scale;
}

float loadValue(const Case &data, uint32_t token, uint32_t head,
                uint32_t dimension) {
  uint32_t logicalPage = token / kPageTokens;
  uint32_t pageToken = token % kPageTokens;
  float scale = data.slab<const float>(SPLASH_KV_VALUE_SCALES, logicalPage)[
      splash_kv_scale_element(head, pageToken)];
  return float(data.slab<const int8_t>(SPLASH_KV_VALUES, logicalPage)[
             splash_kv_value_element(head, pageToken, dimension)]) *
         scale;
}

std::vector<BFloat16Bits> cpuAttention(const Case &data,
                                      std::span<const uint32_t> rows,
                                      std::span<const uint32_t> heads) {
  std::vector<BFloat16Bits> output(
      uint64_t{kQueryHeads} * data.params.chunk_stride * kHeadDimension);
  const auto *queries =
      static_cast<const BFloat16Bits *>(data.queries.contents);
  for (uint32_t queryHead : heads) {
    uint32_t kvHead = queryHead / kQueryHeadsPerKvHead;
    for (uint32_t row : rows) {
      uint32_t visible = data.params.committed_tokens + row + 1;
      std::vector<float> scores(visible);
      float maximum = -std::numeric_limits<float>::infinity();
      for (uint32_t token = 0; token < visible; ++token) {
        float score = 0.0f;
        for (uint32_t dimension = 0; dimension < kHeadDimension; ++dimension) {
          float query = bfloat16ToFloat(
              queries[attentionIndex(data.params.chunk_stride, queryHead, row,
                                     dimension)]);
          score += query * loadKey(data, token, kvHead, dimension);
        }
        scores[token] = score * 0.0625f;
        maximum = std::max(maximum, scores[token]);
      }
      float denominator = 0.0f;
      for (float &score : scores) {
        const float probability = std::exp(score - maximum);
        denominator += probability;
        // The BF16 probability is identical for every output dimension.
        // Preserve each dimension's token accumulation order while avoiding
        // another exponential evaluation for every dimension.
        score = bfloat16ToFloat(floatToBFloat16(probability));
      }
      for (uint32_t dimension = 0; dimension < kHeadDimension; ++dimension) {
        float value = 0.0f;
        for (uint32_t token = 0; token < visible; ++token)
          value += scores[token] * loadValue(data, token, kvHead, dimension);
        output[attentionIndex(data.params.chunk_stride, queryHead, row,
                              dimension)] =
            floatToBFloat16(value / denominator);
      }
    }
  }
  return output;
}

void validateAttention(const Case &data,
                       std::span<const uint32_t> rows = {},
                       std::span<const uint32_t> heads = {}) {
  std::vector<uint32_t> allRows;
  std::array<uint32_t, kQueryHeads> allHeads{};
  if (rows.empty()) {
    allRows.resize(data.params.chunk_tokens);
    std::iota(allRows.begin(), allRows.end(), 0U);
    rows = allRows;
  }
  if (heads.empty()) {
    std::iota(allHeads.begin(), allHeads.end(), 0U);
    heads = allHeads;
  }
  std::vector<BFloat16Bits> expected = cpuAttention(data, rows, heads);
  const auto *actual = static_cast<const BFloat16Bits *>(data.output.contents);
  double dot = 0.0;
  double actualSquared = 0.0;
  double expectedSquared = 0.0;
  float maximumAbsolute = 0.0f;
  std::string worst;
  for (uint32_t head : heads) {
    for (uint32_t row : rows) {
      for (uint32_t dimension = 0; dimension < kHeadDimension; ++dimension) {
        float observed = bfloat16ToFloat(actual[outputIndex(head, row, dimension)]);
        float reference = bfloat16ToFloat(
            expected[attentionIndex(data.params.chunk_stride, head, row, dimension)]);
        if (!std::isfinite(observed)) {
          throw std::runtime_error(
              "non-finite attention output: head=" +
              std::to_string(head) + " row=" + std::to_string(row) +
              " dimension=" + std::to_string(dimension));
        }
        if (std::abs(observed - reference) > maximumAbsolute) {
          maximumAbsolute = std::abs(observed - reference);
          worst = " at head=" + std::to_string(head) +
                  " row=" + std::to_string(row) +
                  " dimension=" + std::to_string(dimension) + " (" +
                  std::to_string(observed) + " vs " +
                  std::to_string(reference) + ")";
        }
        dot += double(observed) * reference;
        actualSquared += double(observed) * observed;
        expectedSquared += double(reference) * reference;
      }
    }
  }
  double cosine = dot / std::sqrt(actualSquared * expectedSquared);
  if (!(cosine > 0.999) || !(maximumAbsolute < 0.035f)) {
    throw std::runtime_error(
        "prefill attention mismatch (committed=" +
        std::to_string(data.params.committed_tokens) +
        " chunk=" + std::to_string(data.params.chunk_tokens) +
        "): cosine=" + std::to_string(cosine) +
        " maximum_absolute=" + std::to_string(maximumAbsolute) + worst);
  }
}

std::vector<uint32_t> chunkReferenceRows(const Case &data) {
  const uint32_t count = data.params.chunk_tokens;
  const uint32_t committed = data.params.committed_tokens;
  std::vector<uint32_t> rows{0, count / 2, count - 1};
  const auto add = [&](int64_t row) {
    if (row >= 0 && row < count)
      rows.push_back(static_cast<uint32_t>(row));
  };
  // Both sides of a query-tile boundary and the first/last Page32 causal
  // boundaries in this chunk. Keep long-history scalar work bounded to nine
  // rows; the caller still checks every active output and inactive guard.
  add(kAttentionTileRows - 1);
  add(kAttentionTileRows);
  const uint32_t firstPageEnd = kPageTokens - 1 - committed % kPageTokens;
  add(firstPageEnd);
  add(firstPageEnd + 1);
  const int64_t lastPageStart =
      int64_t{(committed + count - 1) / kPageTokens * kPageTokens} - committed;
  add(lastPageStart - 1);
  add(lastPageStart);
  std::sort(rows.begin(), rows.end());
  rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
  return rows;
}

std::vector<int8_t> expectedRow(const Case &data, bool valueTensor,
                                uint32_t chunkToken, uint32_t variant,
                                float &scale) {
  std::vector<float> values(kHeadDimension);
  std::vector<int8_t> quantized(kHeadDimension);
  uint32_t global = data.params.committed_tokens + chunkToken;
  uint32_t head = 0;
  float maximum = 0.0f;
  for (uint32_t dimension = 0; dimension < kHeadDimension; ++dimension) {
    float source = valueTensor
                       ? valuePattern(global, head, dimension, variant)
                       : keyPattern(global, head, dimension, variant);
    values[dimension] =
        bfloat16ToFloat(floatToBFloat16(source));
    maximum = std::max(maximum, std::abs(values[dimension]));
  }
  scale = maximum == 0.0f ? 0.0f : maximum / 127.0f;
  for (uint32_t dimension = 0; dimension < kHeadDimension; ++dimension) {
    quantized[dimension] = maximum == 0.0f
                              ? 0
                              : static_cast<int8_t>(std::clamp(
                                    int(std::nearbyint(values[dimension] *
                                                       127.0f / maximum)),
                                    -127, 127));
  }
  return quantized;
}

void validateStoredRow(const Case &data, bool valueTensor,
                       uint32_t chunkToken, uint32_t variant) {
  float expectedScale = 0.0f;
  std::vector<int8_t> expected =
      expectedRow(data, valueTensor, chunkToken, variant, expectedScale);
  uint32_t logical = data.params.committed_tokens + chunkToken;
  uint32_t logicalPage = logical / kPageTokens;
  uint32_t pageToken = logical % kPageTokens;
  const auto *scales = data.slab<const float>(
      valueTensor ? SPLASH_KV_VALUE_SCALES : SPLASH_KV_KEY_SCALES, logicalPage);
  float observedScale = scales[splash_kv_scale_element(0, pageToken)];
  require(std::abs(observedScale - expectedScale) <= 2e-7f,
          "stored Q8 row scale differs");
  const auto *stored = data.slab<const int8_t>(
      valueTensor ? SPLASH_KV_VALUES : SPLASH_KV_KEYS, logicalPage);
  for (uint32_t dimension = 0; dimension < kHeadDimension; ++dimension) {
    uint64_t index = valueTensor ? splash_kv_value_element(0, pageToken, dimension)
                                 : splash_kv_key_element(0, pageToken, dimension);
    require(stored[index] == expected[dimension],
            "stored Q8 row payload differs");
  }
}

void testAttentionAndDirectStore(id<MTLDevice> device,
                                 id<MTLCommandQueue> queue,
                                 id<MTLComputePipelineState> store,
                                 const AttentionPipelines &attention) {
  Case data = makeCase(device, 133, 32, 32);
  fillHistory(data);
  fillCurrent(data);
  id<MTLCommandBuffer> command = [queue commandBuffer];
  id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
  encodeStore(encoder, store, data);
  encodeAttention(encoder, attention, data);
  [encoder endEncoding];
  finish(command);
  validateStoredRow(data, false, 0, 0);
  validateStoredRow(data, true, 31, 0);
  validateAttention(data);
}

// A chunk ending mid-page over a long history, several query tiles over a
// short history, a ragged tile over three balanced splits, and a long chunk
// whose baseline uses one balanced history split.
void testAttentionGeometries(id<MTLDevice> device, id<MTLCommandQueue> queue,
                             id<MTLComputePipelineState> store,
                             const AttentionPipelines &attention) {
  struct Geometry {
    uint32_t committed;
    uint32_t chunk;
    uint32_t stride;
  };
  for (const Geometry &geometry : {Geometry{70, 77, 96}, Geometry{2500, 32, 32},
                                   Geometry{17, 96, 96}, Geometry{100, 77, 96},
                                   Geometry{5, 1056, 1056}}) {
    Case data = makeCase(device, geometry.committed, geometry.chunk,
                         geometry.stride);
    fillHistory(data);
    fillCurrent(data);
    id<MTLCommandBuffer> command = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
    encodeStore(encoder, store, data);
    encodeAttention(encoder, attention, data);
    [encoder endEncoding];
    finish(command);
    validateAttention(data);
  }
}

// Keep the logical query, stored Q8 representation and causal row fixed while
// checking each unaligned host chunk, and with it each chunk's split count,
// against a bounded scalar Q8 oracle. Different partitionings can legitimately
// round differently.
void testChunkReference(id<MTLDevice> device, id<MTLCommandQueue> queue,
                        id<MTLComputePipelineState> store,
                        const AttentionPipelines &attention) {
  constexpr uint32_t history = 4093, rows = 2048;
  Case data = makeCase(device, history, rows, rows);
  fillHistory(data);
  const std::array whole{rows};
  const std::array fragmented{1U, 31U, 33U, 511U, 1472U};
  std::array<uint32_t, 2 * kKvHeads> referenceHeads{};
  for (uint32_t kvHead = 0; kvHead < kKvHeads; ++kvHead) {
    referenceHeads[2 * kvHead] = kvHead * kQueryHeadsPerKvHead;
    referenceHeads[2 * kvHead + 1] = (kvHead + 1) * kQueryHeadsPerKvHead - 1;
  }
  for (std::span<const uint32_t> chunks :
       {std::span<const uint32_t>(whole), std::span<const uint32_t>(fragmented)}) {
    uint32_t offset = 0;
    for (uint32_t chunk : chunks) {
      data.params.committed_tokens = history + offset;
      data.params.chunk_tokens = chunk;
      fillCurrent(data, 0, offset);
      std::memset(data.output.contents, 0xff, data.output.length);
      id<MTLCommandBuffer> command = [queue commandBuffer];
      id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
      encodeStore(encoder, store, data);
      encodeAttention(encoder, attention, data);
      [encoder endEncoding];
      finish(command);
      const auto referenceRows = chunkReferenceRows(data);
      validateAttention(data, referenceRows, referenceHeads);
      const auto *output = static_cast<const BFloat16Bits *>(data.output.contents);
      const std::vector<BFloat16Bits> first(
          output, output + data.output.length / sizeof(BFloat16Bits));
      // The reduction writes the chunk's rows, and nothing past them.
      const auto validateCoverage = [&] {
        for (uint32_t head = 0; head < kQueryHeads; ++head)
          for (uint32_t row = 0; row < rows; ++row)
            for (uint32_t dimension = 0; dimension < kHeadDimension; ++dimension) {
              const auto value = output[outputIndex(head, row, dimension)];
              if (row < chunk)
                require(std::isfinite(bfloat16ToFloat(value)), "chunked output is nonfinite");
              else
                require(value == 0xffff, "prefill attention wrote past its chunk's rows");
            }
      };
      validateCoverage();
      std::memset(data.output.contents, 0xff, data.output.length);
      command = [queue commandBuffer];
      encoder = [command computeCommandEncoder];
      encodeAttention(encoder, attention, data);
      [encoder endEncoding];
      finish(command);
      validateCoverage();
      size_t differences = 0;
      float maximumError = 0;
      uint32_t worstRow = 0, worstHead = 0;
      double dot = 0, firstSquared = 0, repeatedSquared = 0;
      for (uint32_t head = 0; head < kQueryHeads; ++head)
        for (uint32_t row = 0; row < chunk; ++row)
          for (uint32_t dimension = 0; dimension < kHeadDimension; ++dimension) {
            const auto index = outputIndex(head, row, dimension);
            const float left = bfloat16ToFloat(first[index]);
            const float right = bfloat16ToFloat(output[index]);
            differences += first[index] != output[index];
            if (const float error = std::abs(left - right); error > maximumError) {
              maximumError = error;
              worstRow = row;
              worstHead = head;
            }
            dot += double(left) * right;
            firstSquared += double(left) * left;
            repeatedSquared += double(right) * right;
          }
      const double cosine = dot / std::sqrt(firstSquared * repeatedSquared);
      require(maximumError < 0.035f && cosine > 0.999,
              "repeated attention exceeds numerical tolerance");
      if (differences) {
        std::cout << "attention repeat: history=" << data.params.committed_tokens
                  << " chunk=" << chunk << " differences=" << differences
                  << " maximum_absolute_error=" << maximumError
                  << " cosine=" << cosine << '\n';
        // Expand the independent reference sample to include the worst
        // difference. Keep its aggregate cosine domain: a near-zero vector
        // alone can have low cosine despite negligible absolute error.
        std::vector<uint32_t> checkedRows(referenceRows);
        std::vector<uint32_t> checkedHeads(referenceHeads.begin(), referenceHeads.end());
        checkedRows.push_back(worstRow);
        checkedHeads.push_back(worstHead);
        for (auto *indices : {&checkedRows, &checkedHeads}) {
          std::sort(indices->begin(), indices->end());
          indices->erase(std::unique(indices->begin(), indices->end()), indices->end());
        }
        validateAttention(data, checkedRows, checkedHeads);
      }
      offset += chunk;
    }
    require(offset == rows, "chunk reference test changed total logical rows");
    // Pages no table leases, and the other layer of every page, must keep
    // their zeros through the direct stores.
    const HostKvExtents &pages = *data.pool->pages;
    for (uint32_t page = 0; page < pages.pageCount(); ++page) {
      const bool leased = std::find(data.pageTable.begin(), data.pageTable.end(),
                                    page) != data.pageTable.end();
      for (uint32_t layer = 0; layer <= kLayer; ++layer)
        for (uint32_t tensor = SPLASH_KV_KEYS; tensor <= SPLASH_KV_VALUE_SCALES; ++tensor) {
          if (leased && layer == kLayer) continue;
          const auto *bytes = pages.slab<const uint8_t>(layer, tensor, page);
          const uint64_t pageBytes =
              tensor % 2 ? kKeyScaleBytesPerLayerPage : kKeyDataBytesPerLayerPage;
          require(std::all_of(bytes, bytes + pageBytes,
                              [](uint8_t value) { return value == 0; }),
                  "an unleased Q8 page or another layer was overwritten");
        }
    }
  }
}

void testInvalidAttentionParams(id<MTLDevice> device, id<MTLCommandQueue> queue,
                                const AttentionPipelines &attention) {
  Case data = makeCase(device, 33, 17, 32);
  const SplashAttentionParams valid = sequenceParams(data, planOf(data).sequences()[0].splits);
  for (uint32_t invalidField = 0; invalidField < 3; ++invalidField) {
    auto params = valid;
    if (invalidField == 0) params.sequence[0].split_count = 0;
    if (invalidField == 1) params.sequence[0].split_count = kAttentionMaximumSplits + 1;
    if (invalidField == 2) params.kv.extent_pages = 0;
    for (id<MTLBuffer> buffer : {data.partials, data.statistics, data.output})
      std::memset(buffer.contents, 0xa5, buffer.length);
    id<MTLCommandBuffer> command = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
    encodeAttention(encoder, attention, data, &params);
    [encoder endEncoding];
    finish(command);
    for (id<MTLBuffer> buffer : {data.partials, data.statistics, data.output}) {
      const auto *bytes = static_cast<const uint8_t *>(buffer.contents);
      require(std::all_of(bytes, bytes + buffer.length,
                          [](uint8_t value) { return value == 0xa5; }),
              "invalid prefill split count or KV layer wrote scratch/output");
    }
  }
}

void testCommitIndexOverwrite(id<MTLDevice> device,
                              id<MTLCommandQueue> queue,
                              id<MTLComputePipelineState> store) {
  Case data = makeCase(device, 127, 8, 32);
  fillCurrent(data, 1);
  id<MTLCommandBuffer> first = [queue commandBuffer];
  id<MTLComputeCommandEncoder> encoder = [first computeCommandEncoder];
  encodeStore(encoder, store, data);
  [encoder endEncoding];
  finish(first);

  // Accept only three candidates. The logical commit index moves 127 -> 130;
  // the five rejected physical rows remain invisible.
  data.params.committed_tokens = 130;
  data.params.chunk_tokens = 5;
  fillCurrent(data, 2);
  id<MTLCommandBuffer> second = [queue commandBuffer];
  encoder = [second computeCommandEncoder];
  encodeStore(encoder, store, data);
  [encoder endEncoding];
  finish(second);

  // The accepted rows 127..129 still contain variant 1. Temporarily express
  // their original command coordinates for the common row oracle.
  ChunkedPrefillParams secondParams = data.params;
  data.params.committed_tokens = 127;
  data.params.chunk_tokens = 8;
  for (uint32_t token = 0; token < 3; ++token) {
    validateStoredRow(data, false, token, 1);
    validateStoredRow(data, true, token, 1);
  }
  data.params = secondParams;
  for (uint32_t token = 0; token < 5; ++token) {
    validateStoredRow(data, false, token, 2);
    validateStoredRow(data, true, token, 2);
  }
}

// One store of a full batch's lanes of eight rows each, lane after lane:
// each lane's rows and staging follow the lanes' before it, its page table
// its own.
void testBatchedStore(id<MTLDevice> device, id<MTLCommandQueue> queue,
                      id<MTLComputePipelineState> store) {
  constexpr uint32_t lanes = SPLASH_MAXIMUM_BATCH_WIDTH;
  constexpr uint32_t committed = 31;
  constexpr uint32_t rows = 8;
  constexpr uint32_t stride = 32;
  constexpr uint64_t laneElements =
      uint64_t{kKvHeads} * stride * kHeadDimension;

  id<MTLBuffer> chunkKeys =
      makeBuffer(device, lanes * laneElements * sizeof(BFloat16Bits));
  id<MTLBuffer> chunkValues =
      makeBuffer(device, lanes * laneElements * sizeof(BFloat16Bits));
  const auto geometry = HostKvExtents::spread(2 * lanes);
  const Pool pool(device, geometry);
  const std::vector<uint32_t> ids =
      HostKvExtents::mixedPages(geometry, 2 * lanes, lanes);

  SplashAttentionParams params{.sequences = lanes, .first_sequence = 0, .rows = lanes * rows, .tiles = lanes,
                               .trees = 0, .last_rows = 0, .kv = pool.pages->layer(kLayer),
                               .sequence = {}, .tile_sequence = {}};
  id<MTLBuffer> layout = makeBuffer(device, lanes * sizeof(SplashLaneRows));
  std::array<std::array<uint32_t, 2>, lanes> tables{};
  std::array<id<MTLBuffer>, lanes> tableBuffers{};
  auto *keys = static_cast<BFloat16Bits *>(chunkKeys.contents);
  auto *values = static_cast<BFloat16Bits *>(chunkValues.contents);
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    static_cast<SplashLaneRows *>(layout.contents)[lane] = {lane * rows, rows};
    params.sequence[lane] = {.committed_tokens = committed,
                             .row_bound = rows,
                             .layout_row = 0,
                             .stage_row = lane * kKvHeads * stride,
                             .chunk_stride = stride,
                             .page_table_entries = 2,
                             .split_count = 0,
                             .first_tile = lane,
                             .first_slot = 0,
                             .block_stride = 0,
                             .block_list = 0};
    tables[lane] = {ids[lane * 2], ids[lane * 2 + 1]};
    tableBuffers[lane] = makeBuffer(device, 2 * sizeof(SplashKvPage));
    pool.pages->writeTable(tables[lane], tableBuffers[lane].contents);
    for (uint32_t head = 0; head < kKvHeads; ++head) {
      for (uint32_t token = 0; token < rows; ++token) {
        const uint32_t global = committed + token;
        for (uint32_t dimension = 0; dimension < kHeadDimension;
             ++dimension) {
          const uint64_t base = uint64_t{lane} * laneElements;
          keys[base + keyChunkIndex(stride, head, token, dimension)] =
              floatToBFloat16(
                  keyPattern(global, head, dimension, lane + 1));
          values[base + valueChunkIndex(stride, head, token, dimension)] =
              floatToBFloat16(
                  valuePattern(global, head, dimension, lane + 1));
        }
      }
    }
  }

  id<MTLCommandBuffer> command = [queue commandBuffer];
  id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
  [encoder setComputePipelineState:store];
  [encoder setBuffer:layout offset:0 atIndex:0];
  [encoder setBuffer:chunkKeys offset:0 atIndex:1];
  [encoder setBuffer:chunkValues offset:0 atIndex:2];
  [encoder setBytes:&params length:sizeof(params) atIndex:3];
  setPageTables(encoder, tableBuffers, 4);
  pool.use(encoder, MTLResourceUsageWrite);
  [encoder dispatchThreadgroups:MTLSizeMake(kKvHeads, rows, lanes)
             threadsPerThreadgroup:MTLSizeMake(kHeadDimension, 1, 1)];
  [encoder endEncoding];
  finish(command);

  for (uint32_t lane = 0; lane < lanes; ++lane) {
    for (uint32_t token : {0U, rows - 1}) {
      const uint32_t global = committed + token;
      const uint32_t page = tables[lane][global / kPageTokens];
      const uint32_t pageToken = global % kPageTokens;
      const auto slab = [&](uint32_t tensor) {
        return pool.pages->slab<const std::byte>(kLayer, tensor, page);
      };
      for (bool valueTensor : {false, true}) {
        float maximum = 0.0f;
        std::array<float, kHeadDimension> source{};
        for (uint32_t dimension = 0; dimension < kHeadDimension;
             ++dimension) {
          const float raw = valueTensor
                                ? valuePattern(global, 0, dimension, lane + 1)
                                : keyPattern(global, 0, dimension, lane + 1);
          source[dimension] = bfloat16ToFloat(floatToBFloat16(raw));
          maximum = std::max(maximum, std::abs(source[dimension]));
        }
        const float expectedScale = maximum / 127.0f;
        const float observedScale = reinterpret_cast<const float *>(
            slab(valueTensor ? SPLASH_KV_VALUE_SCALES : SPLASH_KV_KEY_SCALES))[
            splash_kv_scale_element(0, pageToken)];
        require(std::abs(expectedScale - observedScale) <= 2e-7f,
                "batched store scale differs");
        for (uint32_t dimension = 0; dimension < kHeadDimension;
             ++dimension) {
          const int8_t expected = static_cast<int8_t>(std::clamp(
              int(std::nearbyint(source[dimension] * 127.0f / maximum)),
              -127, 127));
          const uint64_t index =
              valueTensor ? splash_kv_value_element(0, pageToken, dimension)
                          : splash_kv_key_element(0, pageToken, dimension);
          require(reinterpret_cast<const int8_t *>(
                      slab(valueTensor ? SPLASH_KV_VALUES : SPLASH_KV_KEYS))[index] ==
                      expected,
                  "batched store payload differs");
        }
      }
    }
  }
}

void testContract() {
  static_assert(sizeof(SplashAttentionSequence) == 44);
  static_assert(offsetof(SplashAttentionSequence, committed_tokens) == 0);
  static_assert(offsetof(SplashAttentionSequence, row_bound) == 4);
  static_assert(offsetof(SplashAttentionSequence, layout_row) == 8);
  static_assert(offsetof(SplashAttentionSequence, stage_row) == 12);
  static_assert(offsetof(SplashAttentionSequence, chunk_stride) == 16);
  static_assert(offsetof(SplashAttentionSequence, page_table_entries) == 20);
  static_assert(offsetof(SplashAttentionSequence, split_count) == 24);
  static_assert(offsetof(SplashAttentionSequence, first_tile) == 28);
  static_assert(offsetof(SplashAttentionSequence, first_slot) == 32);
  static_assert(offsetof(SplashAttentionSequence, block_stride) == 36);
  static_assert(offsetof(SplashAttentionSequence, block_list) == 40);
  static_assert(offsetof(SplashAttentionParams, kv) == 24 && offsetof(SplashAttentionParams, sequence) == 32 &&
                offsetof(SplashAttentionParams, tile_sequence) == 32 + 44 * SPLASH_MAXIMUM_BATCH_WIDTH &&
                sizeof(SplashAttentionParams) ==
                    32 + 44 * SPLASH_MAXIMUM_BATCH_WIDTH + SPLASH_ATTENTION_DISPATCH_TILES);
  // The list's grid leads it, where an indirect dispatch reads it.
  static_assert(offsetof(SplashAttentionSplits, threadgroups) == 0 && offsetof(SplashAttentionSplits, first_slot) == 12 &&
                offsetof(SplashAttentionSplits, split_count) == 12 + 4 * SPLASH_MAXIMUM_BATCH_WIDTH &&
                offsetof(SplashAttentionSplits, part) == 12 + 8 * SPLASH_MAXIMUM_BATCH_WIDTH &&
                offsetof(SplashAttentionSplits, sequence) ==
                    offsetof(SplashAttentionSplits, part) + 2 * SPLASH_ATTENTION_LISTED_SPLITS &&
                offsetof(SplashAttentionSplits, index) ==
                    offsetof(SplashAttentionSplits, sequence) + SPLASH_ATTENTION_LISTED_SPLITS);
  ChunkedPrefillParams params{129, 8, 32, 5};
  require(chunkedPrefillValidationError(params).empty(),
          "partial committed page must be a valid direct-Q8 input");
  require(chunkedPrefillRequiredPages(params) == 5,
          "page plan must include speculative destination slots");
  params.page_table_entries = 4;
  require(chunkedPrefillValidationError(params) == "page_table_too_short",
          "short page table was accepted");

  ChunkedPrefillParams finalCycle{
      splash::kv::kMaximumLogicalTokens - 1,
      SPLASH_TARGET_VERIFY_ROWS,
      32,
      (splash::kv::kMaximumPhysicalTokens + kPageTokens - 1) /
          kPageTokens};
  require(chunkedPrefillValidationError(finalCycle).empty(),
          "the final cycle's verification rows exceeded physical KV scratch");
  ++finalCycle.committed_tokens;
  require(chunkedPrefillValidationError(finalCycle) == "context_out_of_range",
          "physical KV scratch exceeded its fixed fifteen-row allowance");
}

void run(const char *libraryPath) {
  id<MTLDevice> device = MTLCreateSystemDefaultDevice();
  if (!device)
    throw std::runtime_error("Metal device unavailable");
  NSError *error = nil;
  NSURL *url = [NSURL
      fileURLWithPath:[NSString stringWithUTF8String:libraryPath]];
  id<MTLLibrary> library = [device newLibraryWithURL:url error:&error];
  if (!library)
    throw std::runtime_error(error.localizedDescription.UTF8String);
  id<MTLComputePipelineState> store =
      makePipeline(device, library, kChunkedPrefillStorePipeline.data());
  const AttentionPipelines attention{
      makePipeline(device, library, kPrefillAttentionSplitPipeline.data()),
      makePipeline(device, library, kPrefillAttentionReducePipeline.data())};
  id<MTLCommandQueue> queue = [device newCommandQueue];
  testContract();
  // An Apple9's chunk attends in the decode lanes' tiles, which
  // paged-attention-plan checks.
  if ([device supportsFamily:MTLGPUFamilyApple10]) {
    testAttentionAndDirectStore(device, queue, store, attention);
    testAttentionGeometries(device, queue, store, attention);
    testChunkReference(device, queue, store, attention);
    testInvalidAttentionParams(device, queue, attention);
  }
  testCommitIndexOverwrite(device, queue, store);
  testBatchedStore(device, queue, store);
  std::cout << "q8_chunked_prefill_metal_test: ok\n";
}

} // namespace

int main(int argc, const char *argv[]) {
  @autoreleasepool {
    try {
      if (argc != 2)
        throw std::runtime_error(
            "usage: q8_chunked_prefill_metal_test <metallib>");
      run(argv[1]);
      return 0;
    } catch (const std::exception &error) {
      std::cerr << "q8_chunked_prefill_metal_test: " << error.what() << '\n';
      return 1;
    }
  }
}
