#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "HostKvExtents.hpp"
#include "TestChecks.hpp"
#include "TestFamilies.hpp"
#include "ops/AttentionPlanning.hpp"
#include "ops/PagedAttention.hpp"
#include "Q8PageFormatReference.hpp"
#include "ops/KernelCalibration.hpp"
#include "ops/LaneRows.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

using namespace splash::kv;
using splash::test::HostKvExtents;

namespace {

constexpr uint32_t kStride = kPageTokens;
constexpr uint32_t kQueryStride = kStride;
constexpr uint32_t kRows = kAttentionTileRows;
static_assert(kRows == splash::ops::kNarrowLaneRows, "a lane of the narrow cap's rows is one tile");

struct Shape {
  uint32_t kvHeads;
  uint32_t queryHeadsPerKvHead;
  splash::kv::Reads reads;
  bool int8Queries = false;
  uint32_t queryHeads() const { return kvHeads * queryHeadsPerKvHead; }
  uint32_t fusedRows() const { return kRows * queryHeadsPerKvHead; }
  bool sparse() const { return reads == splash::kv::Reads::SelectedBlocks; }
  uint32_t parts() const { return sparse() ? 1 : SPLASH_ATTENTION_TILE_PARTS(queryHeadsPerKvHead); }
  // [KV head][part][split][the part's fused row].
  uint64_t partialRow(uint32_t head, uint32_t slotSplits, uint32_t split, uint32_t row) const {
    const uint32_t partRows = fusedRows() / parts();
    return ((uint64_t{head} * parts() + row / partRows) * slotSplits + split) * partRows + row % partRows;
  }
  Layout layout() const {
    return {.attentionLayers = 1, .kvHeads = kvHeads, .headDimension = kHeadDimension,
            .valuesTokenMajor = splash::kv::valuesTokenMajorFor(reads), .reads = reads};
  }
  std::string split() const { return plan().splitPipeline(); }
  std::string reduce() const { return plan().reducePipeline(); }

private:
  splash::ops::AttentionPlan plan() const {
    using splash::GpuClass;
    static const GpuClass gpu =
        [MTLCreateSystemDefaultDevice() supportsFamily:MTLGPUFamilyApple10] ? GpuClass::Apple10 : GpuClass::Apple9;
    const std::array lane{splash::ops::PagedAttention::chunkParams(0, kRows, 1)};
    return splash::ops::PagedAttention::plan(
        lane, queryHeads(), layout(),
        splash::test::onGpu(splash::test::onCores(splash::test::attentionRow(int8Queries ? 1U : splash::ops::kNever), 16),
                            gpu),
        splash::ops::Int8Activations::On,
        splash::ops::PagedAttention::workspace(kAttentionMaximumSplits, queryHeads(), layout()),
        splash::ops::StepKind::Decode);
  }
};
const std::vector<Shape> kShapes = [] {
  std::vector<Shape> shapes;
  for (const splash::test::AttentionGeometry &geometry : splash::test::familyAttentionGeometries()) {
    shapes.push_back({geometry.kvHeads, geometry.queryHeads / geometry.kvHeads, geometry.reads});
    if (geometry.reads == splash::kv::Reads::EveryPage)
      shapes.push_back({geometry.kvHeads, geometry.queryHeads / geometry.kvHeads, geometry.reads, true});
  }
  return shapes;
}();

using splash::test::require;

void testContract() {
  ChunkedPrefillParams finalCycle{
      splash::kv::kMaximumLogicalTokens - 1, SPLASH_TARGET_VERIFY_ROWS, kStride,
      (splash::kv::kMaximumPhysicalTokens + kPageTokens - 1) / kPageTokens};
  require(chunkedPrefillValidationError(finalCycle).empty(),
          "the final cycle's verification rows exceeded physical KV scratch");
  // A SoloSpec draft block gives the physical scratch its 32-row allowance.
  finalCycle.committed_tokens = splash::kv::kMaximumLogicalTokens + SPLASH_SOLOSPEC_BLOCK_ROWS -
                                SPLASH_TARGET_VERIFY_ROWS + 1;
  require(chunkedPrefillValidationError(finalCycle) == "context_out_of_range",
          "physical KV scratch exceeded its fixed 32-row allowance");
}

id<MTLBuffer> makeBuffer(id<MTLDevice> device, uint64_t bytes) {
  id<MTLBuffer> result =
      [device newBufferWithLength:std::max<uint64_t>(bytes, 1)
                          options:MTLResourceStorageModeShared];
  if (!result)
    throw std::runtime_error("Metal buffer allocation failed");
  std::memset(result.contents, 0, result.length);
  return result;
}

// Gates of +inf, a sigmoid of 1, so that the reduce writes each attention row as it is.
id<MTLBuffer> identityGates(id<MTLDevice> device, Shape shape, uint64_t rows) {
  const uint64_t width = (uint64_t{shape.queryHeads()} * 2 + uint64_t{shape.kvHeads} * 2) * kHeadDimension;
  id<MTLBuffer> packed = makeBuffer(device, rows * width * sizeof(uint16_t));
  auto *elements = static_cast<uint16_t *>(packed.contents);
  for (uint64_t row = 0; row < rows; ++row)
    for (uint32_t head = 0; head < shape.queryHeads(); ++head)
      std::fill_n(elements + row * width + (uint64_t{head} * 2 + 1) * kHeadDimension, kHeadDimension,
                  uint16_t{0x7f80});
  return packed;
}

id<MTLComputePipelineState>
makePipeline(id<MTLDevice> device, id<MTLLibrary> library,
             const std::string &name) {
  id<MTLFunction> function =
      [library newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
  if (!function)
    throw std::runtime_error("missing Metal kernel: " + name);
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

float keyPattern(uint32_t token, uint32_t head, uint32_t dimension) {
  int32_t centered =
      int32_t((uint64_t{token} * 37 + head * 101 + dimension * 17 +
               uint64_t{token} * dimension * 3) %
              2003) -
      1001;
  return float(centered) / 2002.0f;
}

float valuePattern(uint32_t token, uint32_t head, uint32_t dimension) {
  int32_t centered =
      int32_t((uint64_t{token} * 53 + head * 79 + dimension * 29 +
               uint64_t{token} * dimension * 5) %
              2011) -
      1005;
  return float(centered) / 1005.0f;
}

float queryPattern(uint32_t row, uint32_t head, uint32_t dimension) {
  int32_t centered = int32_t((uint64_t{row} * 43 + head * 67 + dimension * 11 +
                              uint64_t{head} * dimension * 7) %
                             1019) -
                     509;
  return float(centered) / 2036.0f;
}

// The second of a pool's two layers, so that its region starts past the first one's in every extent.
constexpr uint32_t kLayer = 1;

struct Case {
  Shape shape;
  SplashAttentionSequence params;
  std::vector<uint32_t> pageTable;
  id<MTLBuffer> pageTableBuffer;
  std::vector<id<MTLBuffer>> extents;
  std::unique_ptr<HostKvExtents> pool;
  id<MTLBuffer> queries;
  std::vector<uint32_t> mask;
  uint32_t maskWords = 0;
  // A row sees its ancestors and itself, through QSA masks only those its row mask holds. Empty: causal rows.
  std::vector<SplashTreeRow> tree;
  bool bidirectional = false;
  std::vector<uint32_t> rowMasks;
  // The token and the row whose patterns each slot holds: its own, or for a chain of a tree's path its rows'.
  std::vector<uint32_t> tokens;
  std::vector<uint32_t> queryRows;
  float queryGain = 1.0f;

  uint32_t token(uint32_t slot) const { return tokens.empty() ? slot : tokens[slot]; }
  uint32_t queryRow(uint32_t row) const { return queryRows.empty() ? row : queryRows[row]; }
  bool attends(uint32_t row, uint32_t token) const {
    if (!maskWords) return true;
    const uint32_t block = token / SPLASH_ATTENTION_BLOCK_TOKENS;
    return (mask[uint64_t{row} * maskWords + block / 32] >> (block % 32)) & 1u;
  }
  bool onPath(uint32_t row, uint32_t token) const {
    const uint32_t visible = tree.empty() ? 0u : tree[row].ancestors & (maskWords ? rowMasks[row] : ~0u);
    return tree.empty() || token < params.committed_tokens || ((visible >> (token - params.committed_tokens)) & 1u);
  }

  uint64_t outputIndex(uint32_t lane, uint32_t head, uint32_t row, uint32_t dimension) const {
    return ((uint64_t{lane} * params.row_bound + row) * shape.queryHeads() + head) * kHeadDimension + dimension;
  }
  uint64_t queryIndex(uint32_t head, uint32_t row, uint32_t dimension) const {
    const uint32_t kvHead = head / shape.queryHeadsPerKvHead;
    const uint32_t localHead = head % shape.queryHeadsPerKvHead;
    return ((uint64_t{kvHead} * kQueryStride + row) * shape.queryHeadsPerKvHead +
            localHead) *
               kHeadDimension +
           dimension;
  }
  template <typename T> T *slab(uint32_t tensor, uint32_t logicalPage) const {
    return pool->slab<T>(kLayer, tensor, pageTable[logicalPage]);
  }
};

// Pages are mixed over three or more extents, or lie in one.
Case makeCase(id<MTLDevice> device, Shape shape, uint32_t committed,
              uint32_t activeRows, uint32_t splits, bool oneExtent = false) {
  Case result;
  result.shape = shape;
  Layout layout = shape.layout();
  layout.attentionLayers = kLayer + 1;
  uint32_t pages = (committed + activeRows + kPageTokens - 1) / kPageTokens;
  const auto spread = HostKvExtents::spread(pages + 2);
  const HostKvExtents::Geometry geometry =
      oneExtent ? HostKvExtents::Geometry{spread.extentPages * spread.extents, 1} : spread;
  std::vector<HostKvExtents::Extent> extents;
  for (uint32_t extent = 0; extent < geometry.extents; ++extent) {
    result.extents.push_back(makeBuffer(
        device, HostKvExtents::extentBytes(layout, geometry.extentPages)));
    extents.push_back({static_cast<std::byte *>(result.extents.back().contents),
                       result.extents.back().gpuAddress});
  }
  result.pool = std::make_unique<HostKvExtents>(layout, geometry.extentPages,
                                                std::move(extents));
  result.pageTable = HostKvExtents::mixedPages(spread, pages, committed + activeRows);
  result.pageTableBuffer = makeBuffer(device, pages * sizeof(SplashKvPage));
  result.pool->writeTable(result.pageTable, result.pageTableBuffer.contents);
  result.params = {.committed_tokens = committed,
                   .row_bound = activeRows,
                   .layout_row = 0,
                   .stage_row = 0,
                   .chunk_stride = kStride,
                   .page_table_entries = pages,
                   .split_count = splits,
                   .first_tile = 0,
                   .first_slot = 0,
                   .block_stride = 0,
                   .block_list = 0};
  uint64_t queryElements =
      uint64_t{shape.queryHeads()} * kQueryStride * kHeadDimension;
  result.queries = makeBuffer(device, queryElements * sizeof(BFloat16Bits));
  return result;
}

Case oneExtentCopy(id<MTLDevice> device, const Case &data) {
  Case result = makeCase(device, data.shape, data.params.committed_tokens,
                         data.params.row_bound, data.params.split_count, true);
  const Layout layout = data.shape.layout();
  const uint64_t dataBytes = layout.dataBytesPerLayerPage();
  const uint64_t scaleBytes = layout.scaleBytesPerLayerPage();
  for (uint32_t page = 0; page < data.pageTable.size(); ++page)
    for (uint32_t tensor = SPLASH_KV_KEYS; tensor <= SPLASH_KV_VALUE_SCALES; ++tensor)
      std::memcpy(result.slab<std::byte>(tensor, page), data.slab<std::byte>(tensor, page),
                  tensor % 2 ? scaleBytes : dataBytes);
  std::memcpy(result.queries.contents, data.queries.contents, data.queries.length);
  result.mask = data.mask;
  result.maskWords = data.maskWords;
  result.tree = data.tree;
  result.rowMasks = data.rowMasks;
  return result;
}

// Past this many complete blocks a row selects; up to there it attends every block up to its own.
constexpr uint32_t kQsaTopBlocks = 40;
// Lists of every block around a dispatch's own, which a tile that read another's list would attend.
constexpr uint32_t kQsaJunkLists = 3;

// Each block of its rows' history that one of them attends, with their bits.
std::vector<uint32_t> blockList(const Case &data, uint32_t part) {
  constexpr uint32_t kBlockTokens = SPLASH_ATTENTION_BLOCK_TOKENS;
  const uint32_t history = (data.params.committed_tokens + data.params.row_bound + kBlockTokens - 1) / kBlockTokens;
  const uint32_t first = part * SPLASH_ATTENTION_LIST_ROWS,
                 end = std::min(data.params.row_bound, first + SPLASH_ATTENTION_LIST_ROWS);
  std::vector<uint32_t> result;
  for (uint32_t block = 0; block < history; ++block) {
    uint32_t rows = 0;
    for (uint32_t row = first; row < end; ++row)
      rows |= uint32_t(data.attends(row, block * kBlockTokens)) << (row - first);
    if (rows) result.push_back(block << SPLASH_ATTENTION_BLOCK_ROW_BITS | rows);
  }
  return result;
}

struct BlockLists {
  id<MTLBuffer> lists;
  id<MTLBuffer> counts;
  uint32_t stride;
};

BlockLists qsaBlockLists(id<MTLDevice> device, const Case &data, uint32_t copies) {
  std::array<std::vector<uint32_t>, SPLASH_SPARSE_PARTS> parts;
  for (uint32_t part = 0; part < SPLASH_SPARSE_PARTS; ++part) parts[part] = blockList(data, part);
  constexpr uint32_t kBlockTokens = SPLASH_ATTENTION_BLOCK_TOKENS;
  const uint32_t history = (data.params.committed_tokens + data.params.row_bound + kBlockTokens - 1) / kBlockTokens;
  const uint32_t total = copies * SPLASH_SPARSE_PARTS + 2 * kQsaJunkLists;
  BlockLists result{makeBuffer(device, uint64_t{total} * history * 4), makeBuffer(device, total * 4), history};
  auto *entries = static_cast<uint32_t *>(result.lists.contents);
  auto *counts = static_cast<uint32_t *>(result.counts.contents);
  for (uint32_t index = 0; index < total; ++index) {
    uint32_t *out = entries + uint64_t{index} * history;
    const bool junk = index < kQsaJunkLists || index >= kQsaJunkLists + copies * SPLASH_SPARSE_PARTS;
    const std::vector<uint32_t> &list = parts[(index - kQsaJunkLists) % SPLASH_SPARSE_PARTS];
    if (junk)
      for (uint32_t block = 0; block < history; ++block)
        out[block] = block << SPLASH_ATTENTION_BLOCK_ROW_BITS | ((1u << kRows) - 1u);
    else
      std::copy(list.begin(), list.end(), out);
    counts[index] = junk ? history : uint32_t(list.size());
  }
  return result;
}

// Whole pages for every row, one block a row, half a page or a block of one row, pages of none, each row's own block.
void setQsaMask(Case &data) {
  constexpr uint32_t kBlockTokens = SPLASH_ATTENTION_BLOCK_TOKENS;
  constexpr uint32_t kPageBlocks = kPageTokens / kBlockTokens;
  const uint32_t visible = data.params.committed_tokens + data.params.row_bound;
  data.maskWords = visible / kBlockTokens / 32 + 2;
  data.mask.assign(uint64_t{data.params.row_bound} * data.maskWords, 0u);
  for (uint32_t row = 0; row < data.params.row_bound; ++row) {
    uint32_t *bits = data.mask.data() + uint64_t{row} * data.maskWords;
    const uint32_t complete = (data.params.committed_tokens + row + 1) / kBlockTokens;
    for (uint32_t block = 0; block <= complete; ++block) {
      const uint32_t page = block / kPageBlocks, slot = block % kPageBlocks;
      const bool take = complete <= kQsaTopBlocks || block == complete ||
                        page % 5 == 0 || (page % 5 == 2 && slot == row % 8) ||
                        (page % 11 == 1 + row % 8 && slot % 2 == 0) ||
                        (page % 13 == 2 + row % 8 && slot == (page + row) % 8);
      if (take) bits[block / 32] |= 1u << (block % 32);
    }
  }
}

// A two-head page is the first two heads of the four-head oracle's.
void fill(Case &data) {
  const Shape shape = data.shape;
  const Layout layout = shape.layout();
  std::vector<float> pageKeys;
  std::vector<float> pageValues;
  auto quantized = std::make_unique<Q8LayerPage>();
  uint32_t visibleTokens = data.params.committed_tokens + data.params.row_bound;
  uint32_t visiblePages = (visibleTokens + kPageTokens - 1) / kPageTokens;
  for (uint32_t logicalPage = 0; logicalPage < visiblePages; ++logicalPage) {
    uint32_t valid =
        std::min(kPageTokens, visibleTokens - logicalPage * kPageTokens);
    pageKeys.assign(uint64_t{valid} * kKvHeads * kHeadDimension, 0.0f);
    pageValues.assign(uint64_t{valid} * kKvHeads * kHeadDimension, 0.0f);
    for (uint32_t token = 0; token < valid; ++token) {
      uint32_t global = logicalPage * kPageTokens + token;
      for (uint32_t head = 0; head < shape.kvHeads; ++head) {
        for (uint32_t dimension = 0; dimension < kHeadDimension; ++dimension) {
          uint64_t index = logicalIndex(token, head, dimension);
          pageKeys[index] = bfloat16ToFloat(
              floatToBFloat16(keyPattern(data.token(global), head, dimension)));
          pageValues[index] = bfloat16ToFloat(
              floatToBFloat16(valuePattern(data.token(global), head, dimension)));
        }
      }
    }
    quantizeLayerPage(pageKeys, pageValues, valid, *quantized);
    const uint64_t scales = uint64_t{kPageTokens} * layout.kvHeads * layout.headDimension / layout.elementsPerScale();
    int8_t *keys = data.slab<int8_t>(SPLASH_KV_KEYS, logicalPage);
    std::copy_n(quantized->keyScales.begin(), scales,
                data.slab<float>(SPLASH_KV_KEY_SCALES, logicalPage));
    int8_t *values = data.slab<int8_t>(SPLASH_KV_VALUES, logicalPage);
    for (uint32_t head = 0; head < shape.kvHeads; ++head)
      for (uint32_t token = 0; token < kPageTokens; ++token)
        for (uint32_t dimension = 0; dimension < kHeadDimension; ++dimension) {
          keys[data.pool->keyElement(head, token, dimension)] =
              quantized->keys[splash_kv_key_element(head, token, dimension, kHeadDimension)];
          values[data.pool->valueElement(head, token, dimension)] =
              quantized->values[splash_kv_value_element(head, token, dimension, kHeadDimension)];
        }
    std::copy_n(quantized->valueScales.begin(), scales,
                data.slab<float>(SPLASH_KV_VALUE_SCALES, logicalPage));
  }

  auto *queries = static_cast<BFloat16Bits *>(data.queries.contents);
  for (uint32_t head = 0; head < shape.queryHeads(); ++head)
    for (uint32_t row = 0; row < data.params.row_bound; ++row)
      for (uint32_t dimension = 0; dimension < kHeadDimension; ++dimension)
        queries[data.queryIndex(head, row, dimension)] =
            floatToBFloat16(queryPattern(data.queryRow(row), head, dimension) * data.queryGain);
}

float loadKey(const Case &data, uint32_t token, uint32_t head,
              uint32_t dimension) {
  uint32_t logicalPage = token / kPageTokens;
  uint32_t pageToken = token % kPageTokens;
  float scale = data.slab<const float>(SPLASH_KV_KEY_SCALES, logicalPage)[
      splash_kv_scale_element(head, pageToken)];
  return float(data.slab<const int8_t>(SPLASH_KV_KEYS, logicalPage)[
             data.pool->keyElement(head, pageToken, dimension)]) *
         scale;
}

float loadValue(const Case &data, uint32_t token, uint32_t head,
                uint32_t dimension) {
  uint32_t logicalPage = token / kPageTokens;
  uint32_t pageToken = token % kPageTokens;
  float scale = data.slab<const float>(SPLASH_KV_VALUE_SCALES, logicalPage)[
      splash_kv_scale_element(head, pageToken)];
  return float(data.slab<const int8_t>(SPLASH_KV_VALUES, logicalPage)[
             data.pool->valueElement(head, pageToken, dimension)]) *
         scale;
}

// Rounded to BF16 only at the output.
std::vector<BFloat16Bits> cpuReference(const Case &data, bool quantized) {
  const Shape shape = data.shape;
  std::vector<BFloat16Bits> output(
      uint64_t{shape.queryHeads()} * kQueryStride * kHeadDimension,
      BFloat16Bits{0});
  const auto *queries =
      static_cast<const BFloat16Bits *>(data.queries.contents);
  for (uint32_t queryHead = 0; queryHead < shape.queryHeads(); ++queryHead) {
    uint32_t kvHead = queryHead / shape.queryHeadsPerKvHead;
    for (uint32_t row = 0; row < data.params.row_bound; ++row) {
      uint32_t visible = data.params.committed_tokens + (data.bidirectional ? data.params.row_bound : row + 1);
      std::vector<double> weights(visible);
      double maximum = -std::numeric_limits<double>::infinity();
      for (uint32_t token = 0; token < visible; ++token) {
        double score = 0.0;
        for (uint32_t dimension = 0; dimension < kHeadDimension; ++dimension) {
          const float query = bfloat16ToFloat(
              queries[data.queryIndex(queryHead, row, dimension)]);
          const float key =
              quantized
                  ? loadKey(data, token, kvHead, dimension)
                  : bfloat16ToFloat(floatToBFloat16(
                        keyPattern(data.token(token), kvHead, dimension)));
          score += double(query) * key;
        }
        weights[token] = data.attends(row, token) && data.onPath(row, token)
                             ? score * 0.0625
                             : -std::numeric_limits<double>::infinity();
        maximum = std::max(maximum, weights[token]);
      }
      double denominator = 0.0;
      for (double &weight : weights) {
        weight = std::exp(weight - maximum);
        denominator += weight;
      }
      for (uint32_t dimension = 0; dimension < kHeadDimension; ++dimension) {
        double value = 0.0;
        for (uint32_t token = 0; token < visible; ++token) {
          const float storedValue =
              quantized
                  ? loadValue(data, token, kvHead, dimension)
                  : bfloat16ToFloat(floatToBFloat16(
                        valuePattern(data.token(token), kvHead, dimension)));
          value += weights[token] * storedValue;
        }
        output[data.queryIndex(queryHead, row, dimension)] =
            floatToBFloat16(float(value / denominator));
      }
    }
  }
  return output;
}

struct Pipelines {
  std::string splitName;
  id<MTLComputePipelineState> split;
  id<MTLComputePipelineState> reduce;
};

Pipelines makePipelines(id<MTLDevice> device, id<MTLLibrary> library,
                        Shape shape) {
  Pipelines result;
  result.splitName = shape.split();
  result.split = makePipeline(device, library, result.splitName);
  result.reduce = makePipeline(device, library, shape.reduce());
  // Under shader validation the printed lengths hold its instrumentation too.
  std::cout << "pipeline=" << result.splitName << " threadgroup_bytes=" << result.split.staticThreadgroupMemoryLength
            << (splash::test::shaderValidation() ? " (instrumented by shader validation)" : "")
            << '\n';
  return result;
}

// A byte no kernel wrote holds 0xa5.
struct Dispatch {
  std::vector<uint8_t> output;
  std::vector<uint8_t> partials;
  std::vector<uint8_t> statistics;
};

std::vector<uint8_t> copyOf(id<MTLBuffer> buffer) {
  const auto *bytes = static_cast<const uint8_t *>(buffer.contents);
  return {bytes, bytes + buffer.length};
}

// `tree` is empty for causal rows.
struct DispatchLane {
  uint32_t rows;
  std::vector<SplashTreeRow> tree;
};

// The tree rows of no lane hold 0xFF, a chain's. `invalidate` makes parameters and splits no plan gives.
using Invalidate = std::function<void(SplashAttentionParams &, SplashAttentionSplits &)>;
Dispatch runLanes(id<MTLDevice> device, id<MTLCommandQueue> queue,
                  id<MTLComputePipelineState> split,
                  id<MTLComputePipelineState> reduce, const Case &data,
                  std::span<const DispatchLane> lanes, const Invalidate &invalidate) {
  const Shape shape = data.shape;
  const auto width = uint32_t(lanes.size());
  const uint32_t splits = data.params.split_count, bound = data.params.row_bound;
  const uint32_t laneTiles = (bound + kRows - 1) / kRows;
  std::vector<uint32_t> first;
  uint64_t rows = 0;
  for (const DispatchLane &lane : lanes) {
    require(lane.rows <= bound, "a dispatch's lane holds more rows than its bound");
    require(!data.maskWords || (laneTiles == 1 && lane.rows == bound),
            "a dispatch's QSA lanes are its case's rows, a tile each");
    first.push_back(uint32_t(rows));
    rows += lane.rows;
  }
  const uint64_t laneBytes = data.queries.length;
  id<MTLBuffer> queries = makeBuffer(device, width * laneBytes);
  id<MTLBuffer> packed = identityGates(device, shape, rows);
  id<MTLBuffer> output = makeBuffer(device, rows * shape.queryHeads() * kHeadDimension * sizeof(BFloat16Bits));
  const splash::ops::AttentionWorkspace workspace = splash::ops::PagedAttention::workspace(
      width * laneTiles * kAttentionMaximumSplits, shape.queryHeads(), shape.layout());
  id<MTLBuffer> partials = makeBuffer(device, workspace.partialsBytes);
  id<MTLBuffer> statistics = makeBuffer(device, workspace.statisticsBytes);
  for (id<MTLBuffer> buffer : {output, partials, statistics})
    std::memset(buffer.contents, 0xa5, buffer.length);
  for (uint32_t lane = 0; lane < width; ++lane) {
    std::memcpy(static_cast<uint8_t *>(queries.contents) + lane * laneBytes,
                data.queries.contents, laneBytes);
  }
  const BlockLists blocks = data.maskWords ? qsaBlockLists(device, data, width) : BlockLists{partials, partials, 0};
  id<MTLBuffer> tree = partials, rowMasks = partials;
  const bool trees = !lanes.empty() && !lanes[0].tree.empty();
  if (trees) {
    tree = makeBuffer(device, uint64_t{width} * bound * sizeof(SplashTreeRow));
    std::memset(tree.contents, 0xFF, tree.length);
    for (uint32_t lane = 0; lane < width; ++lane) {
      require(lanes[lane].tree.size() == lanes[lane].rows, "a lane's tree is not its rows'");
      std::copy(lanes[lane].tree.begin(), lanes[lane].tree.end(),
                static_cast<SplashTreeRow *>(tree.contents) + first[lane]);
    }
  }
  if (!data.rowMasks.empty()) {
    rowMasks = makeBuffer(device, uint64_t{width} * bound * sizeof(uint32_t));
    for (uint32_t lane = 0; lane < width; ++lane)
      std::copy(data.rowMasks.begin(), data.rowMasks.end(), static_cast<uint32_t *>(rowMasks.contents) + first[lane]);
  }
  SplashAttentionParams params{.sequences = width, .first_sequence = 0, .rows = uint32_t(rows),
                               .trees = trees ? (data.bidirectional ? 2U : 1U) : 0U, .last_rows = 0, .kv = data.pool->layer(kLayer),
                               .sequence = {}, .tile_sequence = {}};
  id<MTLBuffer> layout = makeBuffer(device, width * sizeof(SplashLaneRows));
  for (uint32_t lane = 0; lane < width; ++lane) {
    static_cast<SplashLaneRows *>(layout.contents)[lane] = {first[lane], lanes[lane].rows};
    SplashAttentionSequence &sequence = params.sequence[lane];
    sequence = data.params;
    sequence.stage_row = lane * shape.kvHeads * kStride;
    sequence.first_tile = lane * laneTiles;
    std::fill_n(params.tile_sequence + sequence.first_tile, laneTiles, static_cast<uint8_t>(lane));
    sequence.first_slot = lane * laneTiles * shape.kvHeads * splits;
    sequence.block_stride = blocks.stride;
    sequence.block_list = blocks.stride ? kQsaJunkLists + lane * SPLASH_SPARSE_PARTS : 0;
  }
  SplashAttentionSplits listed =
      shape.sparse() ? SplashAttentionSplits{} : splash::ops::listSplits(params, shape.kvHeads, shape.parts());
  if (invalidate) invalidate(params, listed);
  id<MTLCommandBuffer> command = [queue commandBuffer];
  id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
  [encoder setComputePipelineState:split];
  [encoder setBuffer:queries offset:0 atIndex:0];
  [encoder setBuffer:partials offset:0 atIndex:1];
  [encoder setBuffer:statistics offset:0 atIndex:2];
  // What a split does not read is bound to another buffer.
  [encoder setBuffer:tree offset:0 atIndex:3];
  [encoder setBuffer:layout offset:0 atIndex:4];
  NSUInteger paramsIndex = 5;
  if (shape.sparse()) {
    [encoder setBuffer:blocks.lists offset:0 atIndex:paramsIndex++];
    [encoder setBuffer:blocks.counts offset:0 atIndex:paramsIndex++];
    [encoder setBuffer:rowMasks offset:0 atIndex:paramsIndex++];
  }
  [encoder setBytes:&params length:sizeof(params) atIndex:paramsIndex];
  if (!shape.sparse()) [encoder setBytes:&listed length:sizeof(listed) atIndex:++paramsIndex];
  const std::vector<uint64_t> tables(width, data.pageTableBuffer.gpuAddress);
  [encoder setBytes:tables.data() length:tables.size() * sizeof(uint64_t) atIndex:paramsIndex + 1];
  [encoder useResource:data.pageTableBuffer usage:MTLResourceUsageRead];
  for (id<MTLBuffer> extent : data.extents)
    [encoder useResource:extent usage:MTLResourceUsageRead];
  [encoder dispatchThreadgroups:shape.sparse() ? MTLSizeMake(shape.kvHeads * SPLASH_SPARSE_PARTS * splits,
                                                             width * laneTiles, 1)
                                               : MTLSizeMake(shape.kvHeads, listed.threadgroups[1], 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  // A plain reduce writes no table: the output takes the bindings of the table and its sums.
  [encoder setComputePipelineState:reduce];
  [encoder setBuffer:partials offset:0 atIndex:0];
  [encoder setBuffer:statistics offset:0 atIndex:1];
  [encoder setBuffer:packed offset:0 atIndex:2];
  for (NSUInteger index = 3; index < 6; ++index)
    [encoder setBuffer:output offset:0 atIndex:index];
  [encoder setBuffer:layout offset:0 atIndex:6];
  paramsIndex = 7;
  if (shape.sparse())
    [encoder setBuffer:blocks.counts offset:0 atIndex:paramsIndex++];
  [encoder setBytes:&params length:sizeof(params) atIndex:paramsIndex];
  if (!shape.sparse()) [encoder setBytes:&listed length:sizeof(listed) atIndex:paramsIndex + 1];
  [encoder dispatchThreadgroups:MTLSizeMake(shape.kvHeads, shape.fusedRows(), width * laneTiles)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  [encoder endEncoding];
  finish(command);
  return {copyOf(output), copyOf(partials), copyOf(statistics)};
}

Dispatch dispatch(id<MTLDevice> device, id<MTLCommandQueue> queue,
                  id<MTLComputePipelineState> split,
                  id<MTLComputePipelineState> reduce, const Case &data,
                  std::span<const DispatchLane> lanes, const Invalidate &invalidate = {}) {
  @autoreleasepool {
    return runLanes(device, queue, split, reduce, data, lanes, invalidate);
  }
}

Dispatch dispatch(id<MTLDevice> device, id<MTLCommandQueue> queue, id<MTLComputePipelineState> split,
                  id<MTLComputePipelineState> reduce, const Case &data, uint32_t width,
                  const Invalidate &invalidate = {}) {
  const std::vector<DispatchLane> lanes(width, DispatchLane{data.params.row_bound, data.tree});
  return dispatch(device, queue, split, reduce, data, lanes, invalidate);
}

// No splits, too many, or a layer of no pages write neither scratch nor output.
void invalidParams(id<MTLDevice> device, id<MTLCommandQueue> queue, const Pipelines &pipelines, Shape shape) {
  Case data = makeCase(device, shape, 33, kRows, 32);
  fill(data);
  const auto check = [&](const std::string &what, const Invalidate &invalidate) {
    const Dispatch run = dispatch(device, queue, pipelines.split, pipelines.reduce, data, 2, invalidate);
    for (const std::vector<uint8_t> *bytes : {&run.output, &run.partials, &run.statistics})
      require(std::ranges::all_of(*bytes, [](uint8_t byte) { return byte == 0xa5; }),
              pipelines.splitName + ": " + what + " wrote scratch or output");
  };
  for (const uint32_t splits : {0U, kAttentionMaximumSplits + 1})
    check("a lane of " + std::to_string(splits) + " splits",
          [&](SplashAttentionParams &params, SplashAttentionSplits &listed) {
            for (uint32_t lane = 0; lane < params.sequences; ++lane)
              (shape.sparse() ? params.sequence[lane].split_count : listed.split_count[lane]) = splits;
          });
  check("a layer of no pages",
        [](SplashAttentionParams &params, SplashAttentionSplits &) { params.kv.extent_pages = 0; });
}

// BF16 measures INT8's fidelity at short histories alone.
void checkOutput(const Case &data, uint32_t width,
                 const std::vector<BFloat16Bits> &expectedQ8,
                 const std::vector<BFloat16Bits> &expectedBf16,
                 const std::vector<uint8_t> &outputBytes, bool qualityGate,
                 const std::string &label) {
  const Shape shape = data.shape;
  const uint32_t activeRows = data.params.row_bound;
  const auto *actual =
      reinterpret_cast<const BFloat16Bits *>(outputBytes.data());
  require(outputBytes.size() ==
              uint64_t{width} * activeRows * shape.queryHeads() * kHeadDimension * sizeof(BFloat16Bits),
          "attention output size departed from its lanes");
  double dot = 0.0;
  double actualSquared = 0.0;
  double expectedSquared = 0.0;
  float maximumAbsolute = 0.0f;
  double qualityDot = 0.0;
  double qualityActualSquared = 0.0;
  double qualityBf16Squared = 0.0;
  float qualityMaximumAbsolute = 0.0f;
  uint32_t top1Matches = 0;
  uint32_t top1Rows = 0;
  // A row that lost blocks must not hide in the cosine pooled over every row.
  std::vector<std::array<double, 3>> rowSums(uint64_t{width} * activeRows, {0.0, 0.0, 0.0});
  for (uint32_t lane = 0; lane < width; ++lane) {
    for (uint32_t head = 0; head < shape.queryHeads(); ++head) {
      for (uint32_t row = 0; row < activeRows; ++row) {
        std::array<double, 3> &rowSum = rowSums[uint64_t{lane} * activeRows + row];
        uint32_t actualTop = 0;
        float actualTopValue = -std::numeric_limits<float>::infinity();
        float bf16TopValue = -std::numeric_limits<float>::infinity();
        for (uint32_t dimension = 0; dimension < kHeadDimension; ++dimension) {
          const uint64_t local = data.queryIndex(head, row, dimension);
          const uint64_t index = data.outputIndex(lane, head, row, dimension);
          const float observed = bfloat16ToFloat(actual[index]);
          const float q8Reference = bfloat16ToFloat(expectedQ8[local]);
          const float bf16Reference = bfloat16ToFloat(expectedBf16[local]);
          maximumAbsolute =
              std::max(maximumAbsolute, std::abs(observed - q8Reference));
          dot += double(observed) * q8Reference;
          actualSquared += double(observed) * observed;
          expectedSquared += double(q8Reference) * q8Reference;
          rowSum[0] += double(observed) * q8Reference;
          rowSum[1] += double(observed) * observed;
          rowSum[2] += double(q8Reference) * q8Reference;
          qualityMaximumAbsolute = std::max(
              qualityMaximumAbsolute, std::abs(observed - bf16Reference));
          qualityDot += double(observed) * bf16Reference;
          qualityActualSquared += double(observed) * observed;
          qualityBf16Squared += double(bf16Reference) * bf16Reference;
          if (observed > actualTopValue) {
            actualTopValue = observed;
            actualTop = dimension;
          }
          bf16TopValue = std::max(bf16TopValue, bf16Reference);
        }
        // The reference can hold a bf16 tie between dimensions.
        top1Matches += bfloat16ToFloat(expectedBf16[data.queryIndex(
                           head, row, actualTop)]) == bf16TopValue;
        ++top1Rows;
      }
    }
  }
  double cosine = dot / std::sqrt(actualSquared * expectedSquared);
  const double qualityCosine =
      qualityDot / std::sqrt(qualityActualSquared * qualityBf16Squared);
  const double top1Agreement = double(top1Matches) / top1Rows;
  std::cout << label << " lanes=" << width
            << " active_rows=" << activeRows
            << " committed=" << data.params.committed_tokens
            << " splits=" << data.params.split_count << " q8_cosine=" << cosine
            << " bf16_cosine=" << qualityCosine
            << " bf16_max_absolute=" << qualityMaximumAbsolute
            << " bf16_top1=" << top1Agreement << '\n';
  require(cosine > 0.9995,
          "production batch attention differs from its Q8 reference");
  if (data.maskWords)
    for (const auto &[rowDot, rowActual, rowExpected] : rowSums)
      require(rowDot / std::sqrt(rowActual * rowExpected) > 0.999,
              "a QSA row's attention differs from its Q8 reference");
  require(maximumAbsolute < 0.02f,
          "production batch attention exceeds its Q8 error bound");
  require(!qualityGate ||
              (qualityCosine > 0.9999 && qualityMaximumAbsolute < 0.01f &&
               top1Agreement >= 0.98),
          "Q8 production attention failed its BF16 quality gate");
}

void requireIdentical(const std::string &pipeline, const Case &data,
                      uint32_t width, const Dispatch &first,
                      const Dispatch &repeat, const char *repeated) {
  struct Buffer {
    const char *name;
    const std::vector<uint8_t> Dispatch::*bytes;
    size_t elementBytes;
  };
  constexpr std::array<Buffer, 3> buffers{
      {{"output", &Dispatch::output, sizeof(BFloat16Bits)},
       {"partials", &Dispatch::partials, sizeof(float)},
       {"statistics", &Dispatch::statistics, sizeof(float)}}};
  for (const Buffer &buffer : buffers) {
    const std::vector<uint8_t> &left = first.*buffer.bytes;
    const std::vector<uint8_t> &right = repeat.*buffer.bytes;
    const auto [leftAt, rightAt] =
        std::mismatch(left.begin(), left.end(), right.begin(), right.end());
    if (leftAt == left.end() && rightAt == right.end())
      continue;
    const size_t element = size_t(leftAt - left.begin()) / buffer.elementBytes;
    const auto value = [&](const std::vector<uint8_t> &bytes) {
      const size_t at = element * buffer.elementBytes;
      if (at + buffer.elementBytes > bytes.size())
        return std::string("absent");
      if (buffer.elementBytes == sizeof(float)) {
        float decoded = 0.0f;
        std::memcpy(&decoded, bytes.data() + at, sizeof decoded);
        return std::to_string(decoded);
      }
      BFloat16Bits decoded{};
      std::memcpy(&decoded, bytes.data() + at, sizeof decoded);
      return std::to_string(bfloat16ToFloat(decoded));
    };
    size_t differing = 0;
    for (size_t i = 0; i < std::min(left.size(), right.size()); ++i)
      differing += left[i] != right[i];
    differing += std::max(left.size(), right.size()) - std::min(left.size(), right.size());
    std::cout << repeated << " differs from the first submission: pipeline="
              << pipeline << " kv_heads=" << data.shape.kvHeads
              << " group=" << data.shape.queryHeadsPerKvHead
              << " committed=" << data.params.committed_tokens
              << " active_rows=" << data.params.row_bound
              << " lanes=" << width
              << " splits=" << data.params.split_count << " buffer=" << buffer.name
              << " first_differing_element=" << element << " first=" << value(left)
              << " repeat=" << value(right) << " differing_bytes=" << differing
              << " of " << left.size() << '\n';
    throw std::runtime_error(std::string(repeated) +
                             " is not bit-identical to the first submission");
  }
}

// A tree's row is within a bf16 step of its path run as a chain, whose K/V sit at other slots of another list.
void treeAgainstChains(id<MTLDevice> device, id<MTLCommandQueue> queue, const Pipelines &pipelines, Shape shape,
                       uint32_t committed, uint32_t splits, bool qualityGate) {
  constexpr uint32_t kBlockTokens = SPLASH_ATTENTION_BLOCK_TOKENS;
  constexpr std::array<int, kRows> kParents{-1, 0, 1, 2, 0, 4, 1, 6};
  std::vector<SplashTreeRow> tree;
  for (uint32_t row = 0; row < kRows; ++row) {
    const int parent = kParents[row];
    tree.push_back(parent < 0 ? SplashTreeRow{1u, SPLASH_TREE_ROOT, 0}
                              : SplashTreeRow{tree[parent].ancestors | 1u << row, static_cast<uint16_t>(parent),
                                              static_cast<uint16_t>(tree[parent].depth + 1)});
  }
  const uint32_t anchor = committed, history = anchor / kBlockTokens;
  // Past kQsaTopBlocks complete blocks some of the history's by page and of the block's by row; else every block.
  const auto selects = [&](uint32_t t, uint32_t block) {
    const uint32_t complete = (anchor + tree[t].depth + 1) / kBlockTokens;
    if (complete <= kQsaTopBlocks || block >= complete) return block <= complete;
    const uint32_t page = block / 8;
    return block >= history ? (block + t) % 2 == 0 : page % 5 == 0 || (page % 3 == 1 && block % 8 == (t + page) % 8);
  };
  const auto setMasks = [&](Case &data, const std::vector<uint32_t> &of) {
    data.maskWords = (data.params.committed_tokens + data.params.row_bound) / kBlockTokens / 32 + 2;
    data.mask.assign(uint64_t{data.params.row_bound} * data.maskWords, 0u);
    data.rowMasks.assign(data.params.row_bound, 0u);
    for (uint32_t r = 0; r < data.params.row_bound; ++r) {
      uint32_t *bits = data.mask.data() + uint64_t{r} * data.maskWords;
      for (uint32_t block = 0; block < history; ++block)
        if (selects(of[r], block)) bits[block / 32] |= 1u << (block % 32);
      uint32_t depth = 0;
      for (uint32_t rest = data.tree[r].ancestors; rest; rest &= rest - 1, ++depth) {
        if (!selects(of[r], (anchor + depth) / kBlockTokens)) continue;
        const uint32_t slot = std::countr_zero(rest), block = (anchor + slot) / kBlockTokens;
        data.rowMasks[r] |= 1u << slot;
        bits[block / 32] |= 1u << (block % 32);
      }
    }
  };
  const std::string name = pipelines.splitName + "_tree_chains";
  Case whole = makeCase(device, shape, committed, kRows, splits);
  whole.tree = tree;
  std::vector<uint32_t> own(kRows);
  for (uint32_t row = 0; row < kRows; ++row) own[row] = row;
  setMasks(whole, own);
  fill(whole);
  const Dispatch treeRun = dispatch(device, queue, pipelines.split, pipelines.reduce, whole, 1);
  checkOutput(whole, 1, cpuReference(whole, true), cpuReference(whole, false), treeRun.output, qualityGate, name);
  const auto *treeOut = reinterpret_cast<const BFloat16Bits *>(treeRun.output.data());
  uint64_t compared = 0, differing = 0;
  float worst = 0.0f;
  for (uint32_t leaf = 0; leaf < kRows; ++leaf) {
    if (std::find(kParents.begin(), kParents.end(), int(leaf)) != kParents.end()) continue;
    std::vector<uint32_t> path;
    for (uint32_t rest = tree[leaf].ancestors; rest; rest &= rest - 1) path.push_back(std::countr_zero(rest));
    const uint32_t rows = static_cast<uint32_t>(path.size());
    Case chain = makeCase(device, shape, committed, rows, splits);
    for (uint32_t row = 0; row < rows; ++row)
      chain.tree.push_back({(2u << row) - 1u, static_cast<uint16_t>(row ? row - 1 : SPLASH_TREE_ROOT),
                            static_cast<uint16_t>(row)});
    for (uint32_t slot = 0; slot < committed + rows; ++slot)
      chain.tokens.push_back(slot < anchor ? slot : anchor + path[slot - anchor]);
    chain.queryRows = path;
    setMasks(chain, path);
    fill(chain);
    const Dispatch chainRun = dispatch(device, queue, pipelines.split, pipelines.reduce, chain, 1);
    checkOutput(chain, 1, cpuReference(chain, true), cpuReference(chain, false), chainRun.output, qualityGate,
                name + "_leaf" + std::to_string(leaf));
    const auto *chainOut = reinterpret_cast<const BFloat16Bits *>(chainRun.output.data());
    for (uint32_t head = 0; head < shape.queryHeads(); ++head)
      for (uint32_t row = 0; row < rows; ++row) {
        float largest = 0.0f, difference = 0.0f;
        for (uint32_t dimension = 0; dimension < kHeadDimension; ++dimension) {
          const float a = bfloat16ToFloat(treeOut[whole.outputIndex(0, head, path[row], dimension)]);
          const float b = bfloat16ToFloat(chainOut[chain.outputIndex(0, head, row, dimension)]);
          largest = std::max({largest, std::abs(a), std::abs(b)});
          difference = std::max(difference, std::abs(a - b));
          differing += a != b;
          ++compared;
        }
        worst = std::max(worst, difference / (largest / 128.0f));
      }
  }
  std::cout << name << " committed=" << committed << " values=" << compared << " differing=" << differing
            << " worst_in_bf16_steps_of_the_row=" << worst << '\n';
  require(worst <= 1.0f, "a tree row's attention departs from its path's chain by more than its rounding");
}

// The tree rows of no lane hold 0xFF, so that a lane that took another's would show.
void raggedTrees(id<MTLDevice> device, id<MTLCommandQueue> queue, const Pipelines &pipelines, Shape shape,
                 uint32_t committed, uint32_t splits, bool qualityGate) {
  constexpr uint32_t kBound = SPLASH_TARGET_VERIFY_ROWS;
  // A chain with a branch, two children a row, a chain with two branches, and two children a row again.
  const std::array<std::vector<int>, 4> kParents{
      std::vector<int>{-1, 0, 1, 2, 3, 4, 5, 6, 2, 8, 9, 10, 11, 12, 13, 14}, std::vector<int>{-1, 0, 0, 1, 1},
      std::vector<int>{-1, 0, 1, 2, 1, 4, 5, 4, 7}, std::vector<int>{-1, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5}};
  std::array<DispatchLane, 4> lanes;
  for (uint32_t lane = 0; lane < lanes.size(); ++lane) {
    std::vector<SplashTreeRow> &tree = lanes[lane].tree;
    for (uint32_t row = 0; row < kParents[lane].size(); ++row) {
      const int parent = kParents[lane][row];
      tree.push_back(parent < 0 ? SplashTreeRow{1u, SPLASH_TREE_ROOT, 0}
                                : SplashTreeRow{tree[parent].ancestors | 1u << row, static_cast<uint16_t>(parent),
                                                static_cast<uint16_t>(tree[parent].depth + 1)});
    }
    lanes[lane].rows = uint32_t(tree.size());
  }
  Case data = makeCase(device, shape, committed, kBound, splits);
  fill(data);
  const std::string name = pipelines.splitName + "_ragged_trees";
  const Dispatch packed = dispatch(device, queue, pipelines.split, pipelines.reduce, data, lanes);
  const uint64_t rowBytes = uint64_t{shape.queryHeads()} * kHeadDimension * sizeof(BFloat16Bits);
  uint64_t first = 0;
  for (uint32_t lane = 0; lane < lanes.size(); ++lane) {
    const Dispatch alone =
        dispatch(device, queue, pipelines.split, pipelines.reduce, data, std::span(lanes).subspan(lane, 1));
    Case reference = makeCase(device, shape, committed, lanes[lane].rows, splits);
    reference.tree = lanes[lane].tree;
    fill(reference);
    checkOutput(reference, 1, cpuReference(reference, true), cpuReference(reference, false), alone.output,
                qualityGate, name + "_lane" + std::to_string(lane));
    require(!std::memcmp(packed.output.data() + first * rowBytes, alone.output.data(), lanes[lane].rows * rowBytes),
            name + ": lane " + std::to_string(lane) + " of a packed step attends otherwise than alone");
    first += lanes[lane].rows;
  }
}


// Running maxima grow on later pages, each row's on its own, so that an output left at an earlier scale shows.
void growingMaxima(Case &data) {
  data.queryGain = 32.0f;
  for (uint32_t slot = 0; slot < data.params.committed_tokens + data.params.row_bound; ++slot)
    data.tokens.push_back(slot * 1237 % 4099);
}

void runCase(id<MTLDevice> device, id<MTLCommandQueue> queue,
             const Pipelines &pipelines, Shape shape,
             uint32_t committed, uint32_t activeRows, uint32_t width,
             bool qualityGate = true, uint32_t splits = 32,
             bool qsa = false, bool tree = false, void (*prepare)(Case &) = nullptr) {
  require(width >= 1 && width <= 4 && activeRows >= 1 && activeRows <= kRows &&
              splits <= kAttentionMaximumSplits,
          "invalid attention case");
  Case data = makeCase(device, shape, committed, activeRows, splits);
  if (prepare) prepare(data);
  fill(data);
  if (qsa) setQsaMask(data);
  if (tree) {
    // Row r follows kParents[r].
    constexpr std::array<uint32_t, kRows> kParents{0, 0, 0, 1, 2, 3, 1, 4};
    for (uint32_t row = 0; row < activeRows; ++row) {
      const SplashTreeRow parent = row ? data.tree[kParents[row]] : SplashTreeRow{0, SPLASH_TREE_ROOT, 0};
      data.tree.push_back({(row ? parent.ancestors : 0u) | 1u << row,
                           static_cast<uint16_t>(row ? kParents[row] : SPLASH_TREE_ROOT),
                           static_cast<uint16_t>(row ? parent.depth + 1 : 0)});
    }
    // A third of the rows leave out their parent and a third themselves.
    if (qsa)
      for (uint32_t row = 0; row < activeRows; ++row)
        data.rowMasks.push_back(row % 3 == 1 ? ~(1u << kParents[row]) : row % 3 == 2 ? ~(1u << row) : ~0u);
  }
  const Case oneExtent = oneExtentCopy(device, data);
  const std::vector<BFloat16Bits> expectedQ8 = cpuReference(data, true);
  const std::vector<BFloat16Bits> expectedBf16 = cpuReference(data, false);
  const std::string name = pipelines.splitName + (qsa ? "_qsa" : "") + (tree ? "_tree" : "");
  const auto run = [&](const Case &c) { return dispatch(device, queue, pipelines.split, pipelines.reduce, c, width); };
  const Dispatch first = run(data);
  checkOutput(data, width, expectedQ8, expectedBf16, first.output, qualityGate, name);
  const Dispatch repeat = run(data);
  checkOutput(data, width, expectedQ8, expectedBf16, repeat.output, qualityGate,
              name + "_repeat");
  requireIdentical(name, data, width, first, repeat, "attention repeat");
  requireIdentical(name, data, width, first, run(oneExtent), "attention over one extent");
}

// Large differences in maxima, cancellation, ragged split counts, and inactive rows, which it leaves.
void checkReduce(id<MTLDevice> device, id<MTLCommandQueue> queue,
                 id<MTLLibrary> library, Shape shape, uint32_t splits,
                 uint32_t activeRows) {
  const uint32_t m = shape.fusedRows(), d = kHeadDimension;
  auto partials = makeBuffer(device, uint64_t{shape.kvHeads} * splits * m * d * 4);
  auto stats = makeBuffer(device, uint64_t{shape.kvHeads} * splits * m * 2 * 4);
  auto *p = static_cast<float *>(partials.contents);
  auto *t = static_cast<float *>(stats.contents);
  for (uint32_t head = 0; head < shape.kvHeads; ++head)
    for (uint32_t split = 0; split < splits; ++split)
      for (uint32_t row = 0; row < m; ++row) {
        const uint64_t index = shape.partialRow(head, splits, split, row);
        const bool active = row / shape.queryHeadsPerKvHead < activeRows;
        // Underflow-scale differences beside fractional weights.
        const float spacing = row % 2 ? 0.25f : 500.0f;
        t[index * 2] = active ? float(int(split % 5) - 2) * spacing : -INFINITY;
        t[index * 2 + 1] = active ? 1.0f + float(split % 7) : 0.0f;
        for (uint32_t dim = 0; dim < d; ++dim)
          p[index * d + dim] = float(int((split * 71 + dim * 37 + row * 13) % 257) - 128) * 0.125f;
      }
  id<MTLBuffer> layout = makeBuffer(device, sizeof(SplashLaneRows));
  *static_cast<SplashLaneRows *>(layout.contents) = {0, activeRows};
  id<MTLBuffer> packed = identityGates(device, shape, kRows);
  const auto reduce = [&](const SplashAttentionParams &params) {
    id<MTLBuffer> output = makeBuffer(device, uint64_t{kRows} * shape.queryHeads() * d * 2);
    std::memset(output.contents, 0xa5, output.length);
    id<MTLCommandBuffer> command = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
    [encoder setComputePipelineState:makePipeline(device, library, shape.reduce())];
    [encoder setBuffer:partials offset:0 atIndex:0];
    [encoder setBuffer:stats offset:0 atIndex:1];
    [encoder setBuffer:packed offset:0 atIndex:2];
    for (NSUInteger index = 3; index < 6; ++index)
      [encoder setBuffer:output offset:0 atIndex:index];
    [encoder setBuffer:layout offset:0 atIndex:6];
    NSUInteger paramsIndex = 7;
    if (shape.sparse())
      [encoder setBuffer:partials offset:0 atIndex:paramsIndex++];
    [encoder setBytes:&params length:sizeof(params) atIndex:paramsIndex];
    const SplashAttentionSplits listed =
        shape.sparse() ? SplashAttentionSplits{} : splash::ops::listSplits(params, shape.kvHeads, shape.parts());
    if (!shape.sparse()) [encoder setBytes:&listed length:sizeof(listed) atIndex:paramsIndex + 1];
    [encoder dispatchThreadgroups:MTLSizeMake(shape.kvHeads, m, 1)
           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [encoder endEncoding];
    finish(command);
    return output;
  };
  const auto check = [&](id<MTLBuffer> output) {
    const auto *out = static_cast<const BFloat16Bits *>(output.contents);
    for (uint32_t head = 0; head < shape.kvHeads; ++head)
      for (uint32_t row = 0; row < m; ++row) {
        const uint64_t offset = (uint64_t{row / shape.queryHeadsPerKvHead} * shape.queryHeads() +
                                 head * shape.queryHeadsPerKvHead + row % shape.queryHeadsPerKvHead) *
                                d;
        const bool active = row / shape.queryHeadsPerKvHead < activeRows;
        if (!active) {
          for (uint32_t dim = 0; dim < d; ++dim)
            require(out[offset + dim] == 0xa5a5, "attention merge wrote an inactive row");
          continue;
        }
        double maximum = -INFINITY;
        for (uint32_t split = 0; split < splits; ++split)
          maximum = std::max(maximum, double(t[shape.partialRow(head, splits, split, row) * 2]));
        for (uint32_t dim = 0; dim < d; ++dim) {
          double numerator = 0, denominator = 0;
          for (uint32_t split = 0; split < splits; ++split) {
            const uint64_t index = shape.partialRow(head, splits, split, row);
            const double weight = std::exp(double(t[index * 2]) - maximum);
            numerator += weight * p[index * d + dim];
            denominator += weight * t[index * 2 + 1];
          }
          const double expected = numerator / denominator;
          const double actual = bfloat16ToFloat(out[offset + dim]);
          // Cancellation takes an absolute floor, so that a zero reference still checks.
          require(std::isfinite(actual) &&
                      std::abs(actual - expected) <= std::abs(expected) * 0.004 + 0.000002,
                  "attention merge differs from fp64 reference");
        }
      }
  };
  // A history every split takes a share of.
  const uint32_t splitTokens = shape.sparse() ? SPLASH_SPARSE_SPLIT_BLOCKS * SPLASH_ATTENTION_BLOCK_TOKENS : 32;
  const uint32_t committed = splits * splitTokens - activeRows;
  const uint32_t pages = splits * splitTokens / 32;
  SplashAttentionParams params{.sequences = 1, .first_sequence = 0, .rows = activeRows, .trees = 0,
                               .last_rows = 0, .kv = {1, 0}, .sequence = {}, .tile_sequence = {}};
  params.sequence[0] = {.committed_tokens = committed,
                        .row_bound = activeRows,
                        .layout_row = 0,
                        .stage_row = 0,
                        .chunk_stride = kStride,
                        .page_table_entries = pages,
                        .split_count = splits,
                        .first_tile = 0,
                        .first_slot = 0,
                        .block_stride = 0,
                        .block_list = 0};
  check(reduce(params));
}

void run(const char *libraryPath) {
  testContract();
  id<MTLDevice> device = MTLCreateSystemDefaultDevice();
  if (!device)
    throw std::runtime_error("Metal device unavailable");
  NSError *error = nil;
  NSURL *url =
      [NSURL fileURLWithPath:[NSString stringWithUTF8String:libraryPath]];
  id<MTLLibrary> library = [device newLibraryWithURL:url error:&error];
  if (!library)
    throw std::runtime_error(error.localizedDescription.UTF8String);
  id<MTLCommandQueue> queue = [device newCommandQueue];
  for (const Shape shape : kShapes) @autoreleasepool {
    // The INT8-query entries share their geometry's reduce.
    if (!shape.int8Queries)
      for (uint32_t splits : {1U, 3U, 7U, 32U, 65U, 128U}) @autoreleasepool {
        checkReduce(device, queue, library, shape, splits, kRows);
        checkReduce(device, queue, library, shape, splits, 1);
      }
    const Pipelines pipelines = makePipelines(device, library, shape);
    invalidParams(device, queue, pipelines, shape);
    for (uint32_t width = 1; width <= 4; ++width)
      runCase(device, queue, pipelines, shape, 127, 8, width);
    runCase(device, queue, pipelines, shape, 0, 8, 4);
    for (uint32_t activeRows = 1; activeRows < kRows; ++activeRows)
      runCase(device, queue, pipelines, shape, 127, activeRows, 1);
    runCase(device, queue, pipelines, shape, 129, 8, 4);
    runCase(device, queue, pipelines, shape, 421, 3, 1);
    runCase(device, queue, pipelines, shape, 421, 3, 4);
    // Several pages a split, a partial last page, and splits left empty.
    runCase(device, queue, pipelines, shape, 1'100, 8, 2, false);
    runCase(device, queue, pipelines, shape, 4'093, 5, 1, false);
    // Every split count a plan can give, a ragged last split too.
    runCase(device, queue, pipelines, shape, 4'093, 8, 1, false, 64);
    runCase(device, queue, pipelines, shape, 4'093, 8, 3, false, 65);
    runCase(device, queue, pipelines, shape, 4'093, 8, 2, false,
            kAttentionMaximumSplits);
    runCase(device, queue, pipelines, shape, 1'100, 8, 1, false, 1);
    runCase(device, queue, pipelines, shape, 8'192, 5, 1, false);
    runCase(device, queue, pipelines, shape, 32'768, 7, 1, false);
    runCase(device, queue, pipelines, shape, 32'768, 8, 2, false, 65);
    for (const uint32_t splits : {1U, 3U, 32U}) {
      runCase(device, queue, pipelines, shape, 4'093, 8, 1, false, splits, false, false, growingMaxima);
      runCase(device, queue, pipelines, shape, 4'093, 3, 2, false, splits, false, false, growingMaxima);
    }
    // Fewer rows than half a tile.
    runCase(device, queue, pipelines, shape, 4'093, 4, 1, false);
    runCase(device, queue, pipelines, shape, 4'093, 2, 2, false, 65);
    runCase(device, queue, pipelines, shape, 32'768, 3, 1, false, 65);
    runCase(device, queue, pipelines, shape, 0, 8, 1, true, 32, false, true);
    runCase(device, queue, pipelines, shape, 127, 8, 4, true, 32, false, true);
    runCase(device, queue, pipelines, shape, 4'093, 7, 2, false, 65, false, true);
    // At the long history a lane's second tile reads a page more than its first.
    raggedTrees(device, queue, pipelines, shape, 0, 32, true);
    raggedTrees(device, queue, pipelines, shape, 127, 32, true);
    raggedTrees(device, queue, pipelines, shape, 4'083, shape.sparse() ? 65 : 32, false);
    // The first eight rows end a page, which second tiles read below their first rows.
    raggedTrees(device, queue, pipelines, shape, 120, 32, true);
    if (!shape.sparse()) {
      // The first tile ends exactly on a page. Both split and reduce must
      // include the page holding the remaining 24 rows of a draft block.
      Case block = makeCase(device, shape, 24, SPLASH_SOLOSPEC_BLOCK_ROWS, 32);
      block.bidirectional = true;
      for (uint32_t row = 0; row < block.params.row_bound; ++row)
        block.tree.push_back({~0u, static_cast<uint16_t>(row ? row - 1 : SPLASH_TREE_ROOT),
                              static_cast<uint16_t>(row)});
      fill(block);
      const Dispatch result = dispatch(device, queue, pipelines.split, pipelines.reduce, block, 1);
      checkOutput(block, 1, cpuReference(block, true), cpuReference(block, false), result.output,
                  true, pipelines.splitName + "_full_block");
    }
    if (shape.sparse()) {
      runCase(device, queue, pipelines, shape, 160, 8, 2, true, 32, true, true);
      runCase(device, queue, pipelines, shape, 4'093, 8, 3, false, 65, true, true);
      treeAgainstChains(device, queue, pipelines, shape, 162, 32, true);
      treeAgainstChains(device, queue, pipelines, shape, 4'094, 65, false);
      // Causal rows, tiles that cross into sparse rows, and sparse rows over ragged and empty splits.
      runCase(device, queue, pipelines, shape, 127, 8, 1, true, 32, true);
      runCase(device, queue, pipelines, shape, 160, 8, 2, true, 32, true);
      runCase(device, queue, pipelines, shape, 158, 6, 1, true, 32, true);
      runCase(device, queue, pipelines, shape, 1'100, 8, 2, false, 32, true);
      runCase(device, queue, pipelines, shape, 1'100, 8, 1, false, 1, true);
      runCase(device, queue, pipelines, shape, 4'093, 5, 1, false, 32, true);
      runCase(device, queue, pipelines, shape, 4'093, 8, 3, false, 65, true);
      runCase(device, queue, pipelines, shape, 32'768, 7, 1, false, 32, true);
      runCase(device, queue, pipelines, shape, 32'768, 8, 2, false, 65, true);
      // Without a list the history is shorter: past 64K tokens bf16 probabilities alone pass the cosine bound.
      runCase(device, queue, pipelines, shape, 131'072, 8, 2, false, kAttentionMaximumSplits, true);
      runCase(device, queue, pipelines, shape, 65'536, 8, 1, false, kAttentionMaximumSplits);
    }
  }
  std::cout << "q8_flash_attention_metal_test: ok\n";
}

} // namespace

int main(int argc, const char *argv[]) {
  @autoreleasepool {
    try {
      if (argc != 2)
        throw std::runtime_error(
            "usage: q8_flash_attention_metal_test <metallib>");
      run(argv[1]);
      return 0;
    } catch (const std::exception &error) {
      std::cerr << "q8_flash_attention_metal_test: " << error.what() << '\n';
      return 1;
    }
  }
}
