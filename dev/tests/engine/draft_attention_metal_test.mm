// Draft sliding-window attention against a direct CPU reference, for each
// head pair the kernels are built for (32/8 and 16/2), each with block rows
// that see the whole block and causal ones. The kernel
// streams the 2048-slot ring in ring-aligned 128-token tiles over a fixed
// number of splits and combines their partials in split order; these cases
// cover an unaligned wrap, a wrap that starts exactly one slot before the ring
// end, the short prefix before any wrap, aligned wraps, windows that fill
// exactly one or several splits, and the last slot of the ring, so that tile
// bounds, the window mask, empty splits and the empty-row softmax guard are
// all exercised.
#include "ChainRows.hpp"
#include "LinearNumerics.hpp"
#include "TestBuffers.hpp"
#include "TestChecks.hpp"
#include "TestLanes.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/DraftAttention.h"
#include "metal/abi/ExecutionGeometry.h"
#include "ops/DraftAttention.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using splash::metal::BufferStorage;
using splash::metal::MetalBackend;
using splash::metal::MetalBuffer;
using splash::metal::CommandGraph;
using namespace splash::ops;
using splash::test::bf16ToFloat;
using splash::test::floatToBf16;
using splash::test::ulpBf16;
using splash::test::mostRows;
using splash::test::rowsEnd;

constexpr uint32_t kRows = 8;
// A lane's RoPE rows, its verify block's positions, of which its draft's rows
// take the first kRows.
constexpr uint32_t kRopeRows = SPLASH_TARGET_VERIFY_ROWS;

// Lanes' rows of a step as its proposer writes them on the device
// (SplashLaneRows), and the step of them: their rows' end and most rows.
MetalBuffer laneRowsBuffer(MetalBackend &backend, std::span<const LaneRows> lanes) {
  MetalBuffer buffer =
      backend.allocateBuffer(lanes.size() * sizeof(LaneRows), BufferStorage::Shared, "draft lane rows");
  std::ranges::copy(lanes, static_cast<LaneRows *>(buffer.contents()));
  return buffer;
}
StepRows stepOf(std::span<const LaneRows> lanes) {
  return {static_cast<uint32_t>(lanes.size()), static_cast<uint32_t>(rowsEnd(lanes)), mostRows(lanes)};
}
constexpr uint32_t kGroupQueryHeads = 4;
constexpr uint32_t kHeadDim = 128;
constexpr uint32_t kWindow = 2048;
constexpr uint32_t kLanes = SPLASH_MAXIMUM_BATCH_WIDTH;
// Split counts the core runs every case at: one, the old four, a count of no
// whole share of the 16 ring tiles and the ring's tiles; and the fp32 partial
// one split leaves per (lane, head) behind the grouped queries: 32 rows x (128
// + max + sum).
constexpr std::array<uint32_t, 5> kSplitCounts{1, 3, 4, 7, SPLASH_DRAFT_ATTENTION_MOST_SPLITS};
constexpr uint32_t kSplits = 4;
constexpr uint64_t kPartialBytes = uint64_t{32} * 130 * sizeof(float);
// A query group's rows: four query heads of one KV head, eight proposal rows
// each, the attention core's 32.
constexpr uint32_t kGroupRows = kGroupQueryHeads * kRows;
constexpr float kScale = 0.08838834765F;

// The drafts of Qwen3.8-27B, Qwen3.8-Flash-Next, Qwen3.6-35B-A3B and
// Qwen3.5-122B-A10B (32 query heads over 8 KV heads, the block seen whole):
// one convolution kernel takes every hidden width. Then RadixArk's
// Qwen4-35B-A3B draft (16 over 2, causal), and the other two pairings of
// heads and causality, so every attention core instantiation runs; and Muse
// Glimmer's draft, 32 over 8 at 6656, whose q/k norms are of epsilon 1e-5.
constexpr std::array kShapes{
    DraftAttentionShape{5120, 1280, 6144, 4096, 32, 8, 128},
    DraftAttentionShape{2560, 640, 6144, 4096, 32, 8, 128},
    DraftAttentionShape{2048, 512, 6144, 4096, 32, 8, 128},
    DraftAttentionShape{3072, 768, 6144, 4096, 32, 8, 128},
    DraftAttentionShape{2048, 512, 2560, 2048, 16, 2, 128, true},
    DraftAttentionShape{2048, 512, 2560, 2048, 16, 2, 128, false},
    DraftAttentionShape{2048, 512, 6144, 4096, 32, 8, 128, true},
    DraftAttentionShape{6656, 1664, 6144, 4096, 32, 8, 128, false, SPLASH_RMS_EPSILON_E5}};

// A shape's query groups, and the KV head whose keys and values group
// `group`'s four query heads read.
constexpr uint32_t groupsOf(DraftAttentionShape shape) { return shape.queryHeads / kGroupQueryHeads; }
constexpr uint32_t kvHeadOf(DraftAttentionShape shape, uint32_t group) {
  return group * kGroupQueryHeads / (shape.queryHeads / shape.kvHeads);
}
// One lane's ring of a layer's keys, or values, in elements.
constexpr uint64_t ringElementsOf(DraftAttentionShape shape) {
  return uint64_t{shape.kvHeads} * 2048 * kHeadDim;
}

using splash::test::checkedLanes;
using splash::test::packedRows;
using splash::test::rejects;
using splash::test::require;
using splash::test::tiled;

class Random final {
public:
  explicit Random(uint64_t seed) : state_(seed) {}
  float unit() {
    state_ = state_ * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<float>((state_ >> 40) & 0xFFFFFF) / 8388608.0F - 1.0F;
  }

private:
  uint64_t state_;
};

MetalBuffer randomBfloat(MetalBackend &backend, uint64_t count, Random &random,
                         const char *label) {
  MetalBuffer buffer =
      backend.allocateBuffer(count * sizeof(uint16_t), BufferStorage::Shared,
                             label);
  auto *values = static_cast<uint16_t *>(buffer.contents());
  for (uint64_t index = 0; index < count; ++index)
    values[index] = floatToBf16(random.unit());
  return buffer;
}

// Scales every `every`-th row of `width` values, from row `first` on, by
// 2^-10: a head of such a row has a mean square of about 3e-7, below every
// epsilon a norm is compiled for, so that its norm is the epsilon's and a
// kernel that computed another's is off by half or more.
void shrinkRows(const MetalBuffer &buffer, uint64_t width, uint64_t first, uint64_t every) {
  auto *values = static_cast<uint16_t *>(buffer.contents());
  for (uint64_t row = first; (row + 1) * width * 2 <= buffer.sizeBytes(); row += every)
    for (uint64_t index = row * width; index < (row + 1) * width; ++index)
      values[index] = floatToBf16(bf16ToFloat(values[index]) * 0x1p-10F);
}

// Reference for one lane and query group: every row attends to the ring
// window it can see plus the eight current rows, those up to its own where
// `causal`, exactly as the kernel's mask defines.
void referenceRows(const uint16_t *queries, const uint16_t *keys,
                   const uint16_t *values, const uint16_t *queryKeys,
                   const uint16_t *queryValues, uint32_t cacheLength,
                   bool causal, std::vector<float> &output) {
  const uint32_t commonStart =
      cacheLength >= kWindow - 1 ? cacheLength - (kWindow - 1) : 0;
  const uint32_t oldCount = cacheLength - commonStart;
  std::vector<double> scores(oldCount + kRows);
  std::vector<double> accumulated(kHeadDim);
  for (uint32_t row = 0; row < kGroupRows; ++row) {
    const uint32_t proposal = row % kRows;
    const uint32_t queryPosition = cacheLength + proposal;
    const uint32_t rowStart =
        queryPosition >= kWindow - 1 ? queryPosition - (kWindow - 1) : 0;
    const uint32_t hiddenPrefix = rowStart - commonStart;
    const uint16_t *query = queries + uint64_t{row} * kHeadDim;
    double best = -INFINITY;
    for (uint32_t key = 0; key < oldCount + kRows; ++key) {
      double score = -INFINITY;
      if (key >= oldCount && (!causal || key - oldCount <= proposal)) {
        const uint32_t current = key - oldCount;
        double dot = 0.0;
        for (uint32_t d = 0; d < kHeadDim; ++d) {
          dot += double(bf16ToFloat(query[d])) *
                 bf16ToFloat(queryKeys[current * kHeadDim + d]);
        }
        score = dot * kScale;
      } else if (key < oldCount && key >= hiddenPrefix) {
        const uint32_t slot = (commonStart + key) % kWindow;
        double dot = 0.0;
        for (uint32_t d = 0; d < kHeadDim; ++d) {
          dot += double(bf16ToFloat(query[d])) *
                 bf16ToFloat(keys[uint64_t{slot} * kHeadDim + d]);
        }
        score = dot * kScale;
      }
      scores[key] = score;
      best = std::max(best, score);
    }
    double sum = 0.0;
    std::fill(accumulated.begin(), accumulated.end(), 0.0);
    for (uint32_t key = 0; key < oldCount + kRows; ++key) {
      if (scores[key] == -INFINITY)
        continue;
      const double probability = std::exp(scores[key] - best);
      sum += probability;
      for (uint32_t d = 0; d < kHeadDim; ++d) {
        const float value =
            key >= oldCount
                ? bf16ToFloat(queryValues[uint64_t{d} * kRows + key - oldCount])
                : bf16ToFloat(values[uint64_t{d} * kWindow + (commonStart + key) % kWindow]);
        accumulated[d] += probability * value;
      }
    }
    for (uint32_t d = 0; d < kHeadDim; ++d)
      output[uint64_t{row} * kHeadDim + d] =
          static_cast<float>(accumulated[d] / sum);
  }
}

// Where the attention leaves row `row` of a query group's 32 reference rows,
// its four query heads' eight proposal rows each, in its lane's rows: they
// are in [proposal row][query head][dim] order, the output projection's
// input.
constexpr uint64_t attentionOffset(DraftAttentionShape shape, uint32_t group, uint64_t row) {
  return (row % kRows * shape.queryHeads + group * kGroupQueryHeads + row / kRows) * kHeadDim;
}

void runCase(MetalBackend &backend, uint32_t lanes, DraftAttentionShape shape,
             const std::vector<uint32_t> &cacheLengths, uint32_t splits) {
  Random random(0x5eed0000ULL + cacheLengths[0]);
  const uint64_t ringElements = ringElementsOf(shape);
  // The grouped-queries tensor is sized by the plan so the split partials
  // behind the query rows end exactly at the allocation under validation.
  MetalBuffer queries = randomBfloat(
      backend, DraftAttention::plan(shape, lanes, splits).workspace().groupedQueriesBytes / 2,
      random, "draft queries");
  std::vector<MetalBuffer> keys;
  std::vector<MetalBuffer> values;
  // Each tensor follows the last head's ring with one 128-token tile of bf16
  // NaN. Shader validation does not see the MPP loads of a tile that reads
  // past the ring, but a masked NaN value still reaches its row as
  // 0 x NaN, which the finiteness check below rejects.
  const uint64_t tailElements = uint64_t{128} * kHeadDim;
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    keys.push_back(randomBfloat(backend, ringElements + tailElements, random,
                                "draft keys"));
    values.push_back(randomBfloat(backend, ringElements + tailElements, random,
                                  "draft values"));
    for (const MetalBuffer &tensor : {keys.back(), values.back()})
      std::fill_n(static_cast<uint16_t *>(tensor.contents()) + ringElements,
                  tailElements, uint16_t{0x7FC0});
  }
  MetalBuffer queryKeys = randomBfloat(
      backend, uint64_t{lanes} * shape.kvHeads * kRows * kHeadDim, random,
      "draft query keys");
  MetalBuffer queryValues = randomBfloat(
      backend, uint64_t{lanes} * shape.kvHeads * kHeadDim * kRows, random,
      "draft query values");
  std::vector<uint16_t> input(
      static_cast<const uint16_t *>(queries.contents()),
      static_cast<const uint16_t *>(queries.contents()) +
          uint64_t{lanes} * kRows * shape.attentionSize);

  const DraftAttentionPlan plan = DraftAttention::plan(shape, lanes, splits);
  MetalBuffer lengths = backend.allocateBuffer(sizeof(DraftAttentionBatchParams), BufferStorage::Shared, "lengths");
  DraftAttention::writeLengths(lengths, std::span(cacheLengths).first(lanes), plan);
  CommandGraph graph;
  DraftAttention::addDecode(graph, {queries, laneTable({keys, values}), queryKeys, queryValues}, lengths, plan);
  const auto dispatches = graph.dispatches();
  require(dispatches.size() == 2 &&
              dispatches[0].threadgroups.x == groupsOf(shape) &&
              dispatches[0].threadgroups.y == lanes &&
              dispatches[0].threadgroups.z == splits &&
              dispatches[1].threadgroups.x == groupsOf(shape) &&
              dispatches[1].threadgroups.y == lanes &&
              dispatches[1].threadgroups.z == 1,
          "draft attention core dispatch changed");
  // The split reaches each lane's key ring, then its value ring, through a
  // table it reads after the attention's parameters.
  const auto &rings = dispatches[0].addresses;
  require(!rings.writes && rings.index == dispatches[0].buffers.size() && rings.buffers->size() == 2 * lanes,
          "draft attention does not read a table of its lanes' rings after its parameters");
  for (uint32_t lane = 0; lane < lanes; ++lane)
    require((*rings.buffers)[2 * lane].sameView(keys[lane]) && (*rings.buffers)[2 * lane + 1].sameView(values[lane]),
            "draft attention's table does not hold each lane's key ring, then its value ring");
  static_cast<void>(backend.submitCommandAsync(dispatches).wait());

  const auto *output = static_cast<const uint16_t *>(queries.contents());
  std::vector<float> reference(uint64_t{kGroupRows} * kHeadDim);
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    // Every query group: the final KV head's ring is the one the NaN tile
    // follows, and together the groups write every value of the lane's rows.
    for (uint32_t group = 0; group < groupsOf(shape); ++group) {
      const uint32_t head = kvHeadOf(shape, group);
      const uint64_t laneOffset = uint64_t{lane} * kRows * shape.attentionSize;
      const uint64_t queryOffset =
          laneOffset + uint64_t{group} * kGroupRows * kHeadDim;
      referenceRows(
          input.data() + queryOffset,
          static_cast<const uint16_t *>(keys[lane].contents()) +
              uint64_t{head} * kWindow * kHeadDim,
          static_cast<const uint16_t *>(values[lane].contents()) +
              uint64_t{head} * kWindow * kHeadDim,
          static_cast<const uint16_t *>(queryKeys.contents()) +
              (uint64_t{lane} * shape.kvHeads + head) * kRows * kHeadDim,
          static_cast<const uint16_t *>(queryValues.contents()) +
              (uint64_t{lane} * shape.kvHeads + head) * kHeadDim * kRows,
          cacheLengths[lane], shape.causal, reference);
      for (uint64_t index = 0; index < reference.size(); ++index) {
        const uint64_t row = index / kHeadDim;
        const uint64_t dim = index % kHeadDim;
        const float actual = bf16ToFloat(output[laneOffset + attentionOffset(shape, group, row) + dim]);
        const float expected = reference[index];
        if (!std::isfinite(actual) ||
            std::fabs(actual - expected) >
                0.02F + 0.02F * std::fabs(expected)) {
          std::cerr << "heads " << shape.queryHeads << "/" << shape.kvHeads
                    << (shape.causal ? " causal" : "") << " lane " << lane
                    << " group " << group << " length "
                    << cacheLengths[lane] << " row " << row
                    << " dim " << dim << ": " << actual
                    << " vs " << expected << '\n';
          throw std::runtime_error("draft attention diverged from reference");
        }
      }
    }
  }
}

// The draft's inputs of the step after a verify (DraftAttention::addAhead):
// each lane's verify block's positions from its start plus the rows it
// retained, its draft block's tokens its anchor, the last token it retained
// by its lane rows, then the mask token (the mask token alone for a lane that
// retained none), and the attention's parameters with each lane's cache
// length, byte for byte those the host writes (DraftAttention::writeLengths),
// the lanes past the step's untouched; and the attention over the lengths the
// GPU wrote, bitwise the one over the host's.
void aheadCase(MetalBackend &backend, uint32_t lanes, DraftAttentionShape shape,
               const std::vector<uint32_t> &starts, const std::vector<uint32_t> &retained, uint32_t splits) {
  constexpr uint32_t kMaskToken = 248077;
  Random random(0xa11ead00ULL + starts[0] + retained[0]);
  const DraftAttentionPlan plan = DraftAttention::plan(shape, lanes, splits);
  // Every lane's rows of a step, an unaligned first row each.
  std::vector<LaneRows> layout;
  for (uint32_t lane = 0; lane < lanes; ++lane)
    layout.push_back({lane * kRopeRows + lane % 3, kRopeRows - lane % 3});
  MetalBuffer laneRows = laneRowsBuffer(backend, layout);
  const uint32_t outputRows = kLanes * kRopeRows + 8;
  MetalBuffer outputTokens = backend.allocateBuffer(outputRows * sizeof(uint32_t), BufferStorage::Shared, "outputs");
  auto *output = static_cast<uint32_t *>(outputTokens.contents());
  for (uint32_t row = 0; row < outputRows; ++row) output[row] = static_cast<uint32_t>((random.unit() + 1.0F) * 120000.0F);
  MetalBuffer counts = backend.allocateBuffer(lanes * sizeof(uint32_t), BufferStorage::Shared, "retained");
  std::copy_n(retained.begin(), lanes, static_cast<uint32_t *>(counts.contents()));
  MetalBuffer tokens = backend.allocateBuffer(lanes * kRows * sizeof(uint32_t), BufferStorage::Shared, "tokens");
  MetalBuffer positions =
      backend.allocateBuffer(lanes * kRopeRows * sizeof(uint32_t), BufferStorage::Shared, "positions");
  MetalBuffer lengths =
      backend.allocateBuffer(sizeof(DraftAttentionBatchParams), BufferStorage::Shared, "lengths");
  for (const MetalBuffer *stale : {&tokens, &positions, &lengths})
    std::memset(stale->contents(), 0xa5, stale->sizeBytes());

  // Two copies of the same attention inputs: one over the lengths the GPU
  // writes, one over the lengths the host writes.
  const uint64_t ringElements = ringElementsOf(shape);
  std::vector<MetalBuffer> keys, values;
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    keys.push_back(randomBfloat(backend, ringElements, random, "draft keys"));
    values.push_back(randomBfloat(backend, ringElements, random, "draft values"));
  }
  const LaneTable rings = laneTable({keys, values});
  MetalBuffer queryKeys = randomBfloat(backend, uint64_t{lanes} * shape.kvHeads * kRows * kHeadDim, random, "qk");
  MetalBuffer queryValues = randomBfloat(backend, uint64_t{lanes} * shape.kvHeads * kHeadDim * kRows, random, "qv");
  const uint64_t queryBytes = plan.workspace().groupedQueriesBytes;
  MetalBuffer ahead = randomBfloat(backend, queryBytes / 2, random, "draft queries");
  MetalBuffer given = backend.allocateBuffer(queryBytes, BufferStorage::Shared, "draft queries given");
  std::memcpy(given.contents(), ahead.contents(), queryBytes);

  CommandGraph graph;
  DraftAttention::addAhead(graph, counts, laneRows, outputTokens, tokens, positions, lengths,
                           std::span(starts).first(lanes), kMaskToken, plan);
  DraftAttention::addDecode(graph, {ahead, rings, queryKeys, queryValues}, lengths, plan);
  std::array<uint32_t, kLanes> cacheLengths{};
  for (uint32_t lane = 0; lane < lanes; ++lane) cacheLengths[lane] = starts[lane] + retained[lane];
  MetalBuffer hostLengths =
      backend.allocateBuffer(sizeof(DraftAttentionBatchParams), BufferStorage::Shared, "host lengths");
  std::memset(hostLengths.contents(), 0xa5, hostLengths.sizeBytes());
  DraftAttention::writeLengths(hostLengths, std::span(cacheLengths).first(lanes), plan);
  DraftAttention::addDecode(graph, {given, rings, queryKeys, queryValues}, hostLengths, plan);
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());

  const auto *written = static_cast<const uint32_t *>(tokens.contents());
  const auto *rows = static_cast<const uint32_t *>(positions.contents());
  const auto *params = static_cast<const DraftAttentionBatchParams *>(lengths.contents());
  require(params->value_stride == kWindow && params->lanes == lanes && params->splits == splits,
          "a draft step ahead wrote other attention parameters");
  for (uint32_t lane = 0; lane < kLanes; ++lane) {
    if (lane >= lanes) {
      require(params->cache_length[lane] == 0xa5a5a5a5u, "a draft step ahead wrote a lane past its own");
      continue;
    }
    const uint32_t start = starts[lane] + retained[lane];
    require(params->cache_length[lane] == start, "a draft step ahead wrote the wrong cache length");
    for (uint32_t row = 0; row < kRopeRows; ++row)
      require(rows[lane * kRopeRows + row] == start + row, "a draft step ahead wrote the wrong positions");
    const uint32_t anchor =
        retained[lane] ? output[layout[lane].first + retained[lane] - 1] : kMaskToken;
    require(written[lane * kRows] == anchor, "a draft step ahead wrote the wrong anchor");
    for (uint32_t row = 1; row < kRows; ++row)
      require(written[lane * kRows + row] == kMaskToken, "a draft step ahead wrote the wrong block token");
  }
  require(std::memcmp(params, hostLengths.contents(),
                      offsetof(DraftAttentionBatchParams, cache_length) + lanes * sizeof(uint32_t)) == 0,
          "a draft step ahead wrote other attention parameters than the host writes");
  require(std::memcmp(ahead.contents(), given.contents(), uint64_t{lanes} * kRows * shape.attentionSize * 2) == 0,
          "the draft attention over lengths the GPU wrote differs from the one over the host's");
}

// The attention's parameters the host writes (DraftAttention::writeLengths)
// over stale bytes: the window, the plan's lanes and splits, and each lane's
// cache length. A count of lengths other than the plan's lanes, a length past
// the context limit and a buffer short of the parameters are refused before a
// byte is written, and a buffer the host cannot see is refused.
void hostLengths(MetalBackend &backend, DraftAttentionShape shape) {
  MetalBuffer lengths = backend.allocateBuffer(sizeof(DraftAttentionBatchParams), BufferStorage::Shared, "lengths");
  const std::vector<uint32_t> cacheLengths =
      tiled(std::array<uint32_t, 8>{SPLASH_MAXIMUM_CONTEXT_TOKENS, 0, 2047, 2048, 6000, 1, 8191, 300}, kLanes);
  const auto *params = static_cast<const DraftAttentionBatchParams *>(lengths.contents());
  for (const uint32_t lanes : checkedLanes(kLanes))
    for (const uint32_t splits : kSplitCounts) {
      std::memset(lengths.contents(), 0xa5, lengths.sizeBytes());
      DraftAttention::writeLengths(lengths, std::span(cacheLengths).first(lanes),
                                   DraftAttention::plan(shape, lanes, splits));
      require(params->value_stride == kWindow && params->lanes == lanes && params->splits == splits,
              "the host wrote other attention parameters");
      for (uint32_t lane = 0; lane < lanes; ++lane)
        require(params->cache_length[lane] == cacheLengths[lane], "the host wrote the wrong cache lengths");
    }
  const DraftAttentionPlan plan = DraftAttention::plan(shape, 3, kSplits);
  std::memset(lengths.contents(), 0xa5, lengths.sizeBytes());
  const std::vector<uint8_t> stale(static_cast<const uint8_t *>(lengths.contents()),
                                   static_cast<const uint8_t *>(lengths.contents()) + lengths.sizeBytes());
  rejects([&] { DraftAttention::writeLengths(lengths, std::span(cacheLengths).first(2), plan); },
          "invalid draft attention geometry", "fewer cache lengths than lanes were accepted");
  rejects([&] { DraftAttention::writeLengths(lengths, std::span(cacheLengths).first(4), plan); },
          "invalid draft attention geometry", "more cache lengths than lanes were accepted");
  const std::array<uint32_t, 3> past{0, SPLASH_MAXIMUM_CONTEXT_TOKENS + 1, 0};
  rejects([&] { DraftAttention::writeLengths(lengths, past, plan); }, "draft attention cache length exceeds limit",
          "a cache length past the context limit was accepted");
  rejects(
      [&] {
        DraftAttention::writeLengths(backend.view(lengths, 0, sizeof(DraftAttentionBatchParams) - 4),
                                     std::span(cacheLengths).first(3), plan);
      },
      "draft attention lengths buffer holds", "a lengths buffer one element short was accepted");
  require(std::memcmp(lengths.contents(), stale.data(), stale.size()) == 0,
          "a refused write of the attention's parameters wrote some");
  const MetalBuffer device =
      backend.allocateBuffer(sizeof(DraftAttentionBatchParams), BufferStorage::Private, "device lengths");
  rejects([&] { DraftAttention::writeLengths(device, std::span(cacheLengths).first(3), plan); },
          "draft attention lengths are not visible to the host", "a private lengths buffer was written");
}

void planGeometry() {
  for (const auto shape : kShapes) {
    for (const uint32_t lanes : checkedLanes(kLanes)) {
      const uint64_t rows = uint64_t{lanes} * kRows;
      for (const uint32_t splits : kSplitCounts) {
      const auto plan = DraftAttention::plan(shape, lanes, splits);
      const auto workspace = plan.workspace();
      require(plan.lanes() == lanes && plan.shape() == shape && plan.splits() == splits &&
                  workspace.convolutionBytes == rows * shape.hiddenSize * 2 &&
                  workspace.qkvBytes == rows * shape.qkvSize * 2 &&
                  workspace.groupedQueriesBytes ==
                      rows * shape.attentionSize * 2 +
                          uint64_t{lanes} * groupsOf(shape) * splits * kPartialBytes &&
                  workspace.queryKeysBytes == rows * shape.kvHeads * 128 * 2 &&
                  workspace.queryValuesBytes == rows * shape.kvHeads * 128 * 2,
              "draft plan padded lanes or changed tensor storage");
      }
    }
    for (const uint32_t splits : {0U, SPLASH_DRAFT_ATTENTION_MOST_SPLITS + 1})
      rejects([&] { (void)DraftAttention::plan(shape, 1, splits); },
              "a draft attention plan splits a ring into 1 to its tiles", "an impossible split count was accepted");
    rejects([&] { (void)DraftAttention::plan(shape, 0, kSplits); }, "invalid draft batch width",
            "a draft plan of no lanes was accepted");
    rejects([&] { (void)DraftAttention::plan(shape, kLanes + 1, kSplits); }, "invalid draft batch width",
            "a draft plan wider than a batch was accepted");
  }
  auto unsupported = kShapes[0];
  unsupported.queryHeads = 16;
  rejects([&] { (void)DraftAttention::plan(unsupported, 1, kSplits); },
          "unsupported compiled draft attention shape",
          "a draft shape without a compiled kernel was accepted");
  // The q/k norms' epsilon is one their kernels are compiled for: 1e-5 for
  // the first pair of heads alone, and no other but SPLASH_RMS_EPSILON.
  for (const auto &[shape, epsilon] :
       {std::pair{kShapes[4], SPLASH_RMS_EPSILON_E5}, std::pair{kShapes[0], SPLASH_RMS_EPSILON_E8},
        std::pair{kShapes[0], 1e-7}}) {
    auto other = shape;
    other.epsilon = epsilon;
    rejects([&] { (void)DraftAttention::plan(other, 1, kSplits); }, "unsupported compiled draft attention shape",
            "a draft whose q/k norms no kernel computes was accepted");
  }
  // Head pairs the kernels are not built for, with widths that agree with
  // their heads: 16 over 8, 32 over 2 and 8 over 2.
  for (const auto &[query, kv] : std::array<std::pair<uint32_t, uint32_t>, 3>{{{16, 8}, {32, 2}, {8, 2}}}) {
    const DraftAttentionShape heads{2048, 512, (query + 2 * kv) * 128, query * 128, query, kv, 128};
    rejects([&] { (void)DraftAttention::plan(heads, 1, kSplits); }, "unsupported compiled draft attention shape",
            "a draft of " + std::to_string(query) + " query heads over " + std::to_string(kv) + " was accepted");
  }
  // A hidden width of a partial convolution group.
  const DraftAttentionShape partialGroup{2056, 512, 6144, 4096, 32, 8, 128};
  rejects([&] { (void)DraftAttention::plan(partialGroup, 1, kSplits); },
          "unsupported compiled draft attention shape",
          "a draft of a partial convolution group was accepted");
  rejects([&] { (void)DraftAttention::plan({}, 1, kSplits); }, "unsupported compiled draft attention shape",
          "an empty draft shape was accepted");
}

void fillDyadic(const MetalBuffer &buffer, uint32_t multiplier, uint32_t modulus) {
  auto *values = static_cast<uint16_t *>(buffer.contents());
  for (uint64_t i = 0; i < buffer.sizeBytes() / 2; ++i)
    values[i] = floatToBf16((int((i * multiplier) % modulus) - int(modulus / 2)) / 8.0F);
}

void surroundingPhases(MetalBackend &backend, DraftAttentionShape shape,
                       uint32_t lanes) {
  const auto plan = DraftAttention::plan(shape, lanes, kSplits);
  const auto workspace = plan.workspace();
  const uint64_t rows = uint64_t{lanes} * kRows;
  auto allocate = [&](uint64_t bytes) {
    return backend.allocateBuffer(bytes, BufferStorage::Shared, "draft phases");
  };
  const auto input = allocate(workspace.convolutionBytes);
  const auto dynamic = allocate(rows * shape.dynamicSize * 2);
  const auto weights = allocate(uint64_t{4} * shape.hiddenSize * 2);
  const auto residual = allocate(workspace.convolutionBytes);
  const auto output = allocate(workspace.convolutionBytes);
  fillDyadic(input, 7, 23);
  fillDyadic(dynamic, 5, 17);
  fillDyadic(weights, 3, 13);
  fillDyadic(residual, 11, 19);
  const auto *in = static_cast<const uint16_t *>(input.contents());
  const auto *dyn = static_cast<const uint16_t *>(dynamic.contents());
  const auto *base = static_cast<const uint16_t *>(weights.contents());
  const auto *res = static_cast<const uint16_t *>(residual.contents());
  const uint32_t channelsPerGroup = 16;
  const uint32_t convolutionGroups = shape.hiddenSize / channelsPerGroup;

  Random random(0x5eed1234 + shape.hiddenSize + lanes);
  const auto qkv = randomBfloat(backend, workspace.qkvBytes / 2, random, "QKV");
  // Each lane's last row is tiny, where the epsilon makes its heads' norms.
  shrinkRows(qkv, shape.qkvSize, kRows - 1, kRows);
  const auto queries = allocate(workspace.groupedQueriesBytes);
  const auto queryKeys = allocate(workspace.queryKeysBytes);
  const auto queryValues = allocate(workspace.queryValuesBytes);
  const auto queryNorm = allocate(kHeadDim * 2);
  const auto keyNorm = allocate(kHeadDim * 2);
  std::fill_n(static_cast<uint16_t *>(queryNorm.contents()), kHeadDim,
              floatToBf16(1));
  std::fill_n(static_cast<uint16_t *>(keyNorm.contents()), kHeadDim,
              floatToBf16(1));
  // A lane's RoPE rows are its verify block's, kRopeRows from lane x
  // kRopeRows, of which its draft's rows take the first kRows.
  const uint64_t ropeRows = uint64_t{lanes} * kRopeRows;
  const auto ropeCos = allocate(ropeRows * kHeadDim / 2 * sizeof(float));
  const auto ropeSin = allocate(ropeRows * kHeadDim / 2 * sizeof(float));
  for (uint64_t i = 0; i < ropeRows * kHeadDim / 2; ++i) {
    static_cast<float *>(ropeCos.contents())[i] = std::cos(float(i) * 0.01F);
    static_cast<float *>(ropeSin.contents())[i] = std::sin(float(i) * 0.01F);
  }
  std::vector<uint16_t> originalQkv(
      static_cast<const uint16_t *>(qkv.contents()),
      static_cast<const uint16_t *>(qkv.contents()) + workspace.qkvBytes / 2);
  for (const auto stage : {DraftConvolutionStage::Prepare,
                          DraftConvolutionStage::Residual}) {
    std::memset(output.contents(), 0xFF, output.sizeBytes());
    CommandGraph graph;
    DraftAttention::addConvolution(graph,
        {input, dynamic, weights, residual, output}, plan, stage);
    const bool finish = stage == DraftConvolutionStage::Residual;
    std::array<uint32_t, 2> params{};
    std::memcpy(params.data(), graph.dispatches()[0].bytes[0].data, sizeof(params));
    require(graph.dispatches()[0].threadgroups.x == (kRows * shape.hiddenSize + 255) / 256 &&
                params[0] == (finish ? 1U : 0U) && params[1] == shape.hiddenSize,
            "convolution dispatch does not cover each element once");
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    const auto *actual = static_cast<const uint16_t *>(output.contents());
    const uint32_t kind = finish ? 1 : 0;
    for (uint64_t row = 0; row < rows; ++row) {
      for (uint32_t channel = 0; channel < shape.hiddenSize; ++channel) {
        const uint64_t index = row * shape.hiddenSize + channel;
        const uint32_t group = channel / channelsPerGroup;
        float value = bf16ToFloat(in[index]) *
            (bf16ToFloat(base[(kind * 2) * shape.hiddenSize + channel]) +
             bf16ToFloat(dyn[row * shape.dynamicSize +
                             (kind * 2) * convolutionGroups + group]));
        if (row % kRows != 0)
          value += bf16ToFloat(in[index - shape.hiddenSize]) *
              (bf16ToFloat(base[(kind * 2 + 1) * shape.hiddenSize + channel]) +
               bf16ToFloat(dyn[row * shape.dynamicSize +
                               (kind * 2 + 1) * convolutionGroups + group]));
        if (finish)
          value += bf16ToFloat(res[index]);
        require(actual[index] == floatToBf16(value),
                "draft convolution differed from exact CPU arithmetic");
      }
    }
  }

  CommandGraph graph;
  DraftAttention::addPrepare(graph,
      {qkv, queries, queryNorm, keyNorm, ropeCos, ropeSin, queryKeys,
       queryValues}, plan);
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  require(std::equal(originalQkv.begin(), originalQkv.end(),
                     static_cast<const uint16_t *>(qkv.contents())),
          "draft prepare wrote its QKV input");
  require(graph.dispatches()[0].pipelineName ==
              std::string("draft_attention_qkv") + (shape.queryHeads == 16 ? "_q16kv2" : "") +
                  (shape.epsilon == SPLASH_RMS_EPSILON ? "" : "_e5"),
          "draft prepare runs another head pair's kernel, or another epsilon's");
  // Every query and key head RMS-normalized by the shape's epsilon (unit norm
  // weights), rounded to bf16 and rotated, and every value head copied. A
  // rotated value is within
  // an ulp of the fp64 rotation of the bf16-rounded norms plus an ulp of the
  // larger input, which covers fp32 rounding a norm to its other neighbour.
  const uint32_t kPacked = shape.qkvSize, kAttention = shape.attentionSize, kKvHeads = shape.kvHeads;
  constexpr uint32_t kPairs = kHeadDim / 2;
  for (uint32_t lane = 0; lane < lanes; ++lane)
    for (uint32_t row = 0; row < kRows; ++row) {
      const uint64_t laneRow = uint64_t{lane} * kRows + row;
      const uint16_t *packedRow = originalQkv.data() + laneRow * kPacked;
      for (uint32_t head = 0; head < shape.queryHeads + kKvHeads; ++head) {
        const bool query = head < shape.queryHeads;
        const uint32_t h = query ? head : head - shape.queryHeads;
        const uint16_t *source = packedRow + (query ? 0 : kAttention) + h * kHeadDim;
        const auto *prepared = static_cast<const uint16_t *>(
            (query ? queries : queryKeys).contents()) +
            ((uint64_t{lane} * (query ? shape.queryHeads : kKvHeads) + h) * kRows + row) * kHeadDim;
        double squares = 0;
        for (uint32_t d = 0; d < kHeadDim; ++d)
          squares += double(bf16ToFloat(source[d])) * bf16ToFloat(source[d]);
        const double inverse = 1 / std::sqrt(squares / kHeadDim + shape.epsilon);
        for (uint32_t d = 0; d < kPairs; ++d) {
          const double first = bf16ToFloat(
              floatToBf16(float(bf16ToFloat(source[d]) * inverse)));
          const double second = bf16ToFloat(
              floatToBf16(float(bf16ToFloat(source[d + kPairs]) * inverse)));
          const uint64_t ropeRow = uint64_t{lane} * kRopeRows + row;
          const double c = static_cast<const float *>(ropeCos.contents())[ropeRow * kPairs + d];
          const double s = static_cast<const float *>(ropeSin.contents())[ropeRow * kPairs + d];
          const double rotated[2] = {first * c - second * s, second * c + first * s};
          for (uint32_t half = 0; half < 2; ++half)
            require(std::fabs(bf16ToFloat(prepared[d + half * kPairs]) - rotated[half]) <=
                        ulpBf16(float(rotated[half])) +
                            ulpBf16(float(std::max(std::fabs(first), std::fabs(second)))),
                    "draft prepare differs from the fp64 norm and rotation");
        }
        if (!query)
          for (uint32_t d = 0; d < kHeadDim; ++d)
            require(static_cast<const uint16_t *>(queryValues.contents())
                            [((uint64_t{lane} * kKvHeads + h) * kHeadDim + d) * kRows + row] ==
                        packedRow[kAttention + kKvHeads * kHeadDim + h * kHeadDim + d],
                    "draft prepare value copy differs");
      }
    }

  // The attention over those prepared rows, every lane's ring empty: it only
  // reads the prepared keys and values, and it replaces the grouped query
  // rows with its own rows. A ring of NaN shows that an empty ring is unread.
  const auto snapshot = [](const MetalBuffer &buffer, uint64_t bytes) {
    const auto *begin = static_cast<const uint16_t *>(buffer.contents());
    return std::vector<uint16_t>(begin, begin + bytes / 2);
  };
  const auto preparedQueries = snapshot(queries, rows * kAttention * 2);
  const auto preparedKeys = snapshot(queryKeys, workspace.queryKeysBytes);
  const auto preparedValues = snapshot(queryValues, workspace.queryValuesBytes);
  const uint64_t ringBytes = ringElementsOf(shape) * 2;
  const auto ring = allocate(ringBytes);
  auto *const empty = static_cast<uint16_t *>(ring.contents());
  std::fill_n(empty, ringBytes / 2, uint16_t{0x7FC0});
  const std::vector<MetalBuffer> rings(lanes, ring);
  const std::array<uint32_t, kLanes> cacheLengths{};
  const auto lengths = allocate(sizeof(DraftAttentionBatchParams));
  DraftAttention::writeLengths(lengths, std::span(cacheLengths).first(lanes), plan);
  CommandGraph attention;
  DraftAttention::addDecode(attention, {queries, laneTable({rings, rings}), queryKeys, queryValues}, lengths, plan);
  static_cast<void>(backend.submitCommandAsync(attention.dispatches()).wait());
  require(preparedKeys == snapshot(queryKeys, workspace.queryKeysBytes) &&
              preparedValues == snapshot(queryValues, workspace.queryValuesBytes),
          "draft attention changed its prepared keys or values");
  const auto *attended = static_cast<const uint16_t *>(queries.contents());
  std::vector<float> reference(uint64_t{kGroupRows} * kHeadDim);
  for (uint32_t lane = 0; lane < lanes; ++lane)
    for (uint32_t group = 0; group < groupsOf(shape); ++group) {
      const uint64_t kvHead = uint64_t{lane} * kKvHeads + kvHeadOf(shape, group);
      referenceRows(preparedQueries.data() + (uint64_t{lane} * groupsOf(shape) + group) * kGroupRows * kHeadDim,
                    empty, empty, preparedKeys.data() + kvHead * kRows * kHeadDim,
                    preparedValues.data() + kvHead * kHeadDim * kRows, 0, shape.causal, reference);
      for (uint64_t index = 0; index < reference.size(); ++index) {
        const float actual = bf16ToFloat(attended[uint64_t{lane} * kRows * kAttention +
                                                  attentionOffset(shape, group, index / kHeadDim) + index % kHeadDim]);
        require(std::isfinite(actual) &&
                    std::fabs(actual - reference[index]) <= 0.02F + 0.02F * std::fabs(reference[index]),
                "draft attention over the prepared rows differs from the CPU reference");
      }
    }
}

// The context writers against a CPU ring: a row's key is RMS-normalized by
// the shape's epsilon, scaled by the key norm and rotated, its value copied,
// into slot position % 2048 of each KV head's ring (keys [head][slot][dim],
// values [head][dim][slot]); every other slot keeps its bits. The prefill
// writes its rows from a start position, the commit each lane's retained
// verify rows (at most eight). Every third row is tiny, where the epsilon
// makes its keys' norms. The buffers hold exactly what the writers read.
void contextWriters(MetalBackend &backend, DraftAttentionShape shape) {
  // A context row holds its keys, then its values.
  const uint32_t kKvHeads = shape.kvHeads, kRowWidth = shape.qkvSize - shape.attentionSize, kKeyColumn = 0,
                 kValueColumn = kKvHeads * kHeadDim;
  constexpr uint16_t kUntouched = 0xC2C2;
  const uint64_t ringElements = ringElementsOf(shape);
  Random random(0xc0de0000ULL + shape.hiddenSize + shape.qkvSize);
  const MetalBuffer keyNorm =
      randomBfloat(backend, kHeadDim, random, "draft key norm");
  const auto *norm = static_cast<const uint16_t *>(keyNorm.contents());
  const auto ring = [&] {
    MetalBuffer buffer = backend.allocateBuffer(
        ringElements * 2, BufferStorage::Shared, "draft ring");
    std::fill_n(static_cast<uint16_t *>(buffer.contents()), ringElements,
                kUntouched);
    return buffer;
  };
  const auto table = [&](uint64_t rows, bool sine) {
    MetalBuffer buffer =
        backend.allocateBuffer(rows * kHeadDim / 2 * sizeof(float),
                               BufferStorage::Shared, "draft rope");
    for (uint64_t i = 0; i < rows * kHeadDim / 2; ++i)
      static_cast<float *>(buffer.contents())[i] =
          sine ? std::sin(float(i) * 0.37F) : std::cos(float(i) * 0.37F);
    return buffer;
  };
  // Compares one lane's rings with `rows` rows of `kv` and the RoPE tables
  // written from `start` on.
  const auto check = [&](const MetalBuffer &keys, const MetalBuffer &values,
                         const uint16_t *kv, const float *cosines,
                         const float *sines, uint32_t rows, uint32_t start) {
    std::vector<uint16_t> wantValues(ringElements, kUntouched);
    std::vector<float> wantKeys(ringElements, NAN);
    for (uint32_t row = 0; row < rows; ++row) {
      const uint32_t slot = (start + row) % kWindow;
      for (uint32_t head = 0; head < kKvHeads; ++head) {
        const uint16_t *key =
            kv + uint64_t{row} * kRowWidth + kKeyColumn + head * kHeadDim;
        const uint16_t *value =
            kv + uint64_t{row} * kRowWidth + kValueColumn + head * kHeadDim;
        float square = 0.0F;
        for (uint32_t d = 0; d < kHeadDim; ++d)
          square += bf16ToFloat(key[d]) * bf16ToFloat(key[d]);
        const float inverse =
            1.0F / std::sqrt(square / kHeadDim + float(shape.epsilon));
        std::array<float, kHeadDim> normalized;
        for (uint32_t d = 0; d < kHeadDim; ++d)
          normalized[d] = bf16ToFloat(
              floatToBf16(bf16ToFloat(key[d]) * inverse * bf16ToFloat(norm[d])));
        float *out =
            wantKeys.data() + (uint64_t{head} * kWindow + slot) * kHeadDim;
        for (uint32_t d = 0; d < kHeadDim / 2; ++d) {
          const float c = cosines[uint64_t{row} * kHeadDim / 2 + d],
                      s = sines[uint64_t{row} * kHeadDim / 2 + d];
          out[d] = normalized[d] * c - normalized[d + kHeadDim / 2] * s;
          out[d + kHeadDim / 2] =
              normalized[d + kHeadDim / 2] * c + normalized[d] * s;
        }
        for (uint32_t d = 0; d < kHeadDim; ++d)
          wantValues[(uint64_t{head} * kHeadDim + d) * kWindow + slot] =
              value[d];
      }
    }
    const auto *gotKeys = static_cast<const uint16_t *>(keys.contents());
    const auto *gotValues = static_cast<const uint16_t *>(values.contents());
    for (uint64_t i = 0; i < ringElements; ++i) {
      const float expected = wantKeys[i],
                  actual = bf16ToFloat(gotKeys[i]);
      require(gotValues[i] == wantValues[i] &&
                  (std::isnan(expected)
                       ? gotKeys[i] == kUntouched
                       : std::fabs(actual - expected) <=
                             0.02F + 0.02F * std::fabs(expected)),
              "draft context writer diverged from the CPU ring");
    }
  };

  // Prefill: 37 rows from position 6130 (slot 2034), across the ring's end.
  constexpr uint32_t kTokens = 37, kStart = 6130;
  const MetalBuffer kv = randomBfloat(backend, uint64_t{kTokens} * kRowWidth,
                                      random, "draft context kv");
  shrinkRows(kv, kRowWidth, 1, 3);
  const MetalBuffer ropeCos = table(kTokens, false),
                    ropeSin = table(kTokens, true);
  const MetalBuffer keys = ring(), values = ring();
  CommandGraph prefill;
  DraftAttention::addContextPrefill(prefill, kv, keyNorm, ropeCos, ropeSin,
                                    keys, values, kTokens, kStart, shape);
  static_cast<void>(backend.submitCommandAsync(prefill.dispatches()).wait());
  check(keys, values, static_cast<const uint16_t *>(kv.contents()),
        static_cast<const float *>(ropeCos.contents()),
        static_cast<const float *>(ropeSin.contents()), kTokens, kStart);

  // Commit: three lanes retaining the first 8, 3 and (clamped) 8 of their
  // verify rows.
  constexpr uint32_t kCommitLanes = 3;
  const std::array<uint32_t, kCommitLanes> starts{2044, 0, 4101};
  const uint32_t retained[kCommitLanes] = {8, 3, 12};
  const uint32_t retainedMasks[kCommitLanes] = {0xFF, 0x7, 0xFFF};
  const MetalBuffer laneKv =
      randomBfloat(backend, uint64_t{kCommitLanes} * kRows * kRowWidth, random,
                   "draft lane kv");
  shrinkRows(laneKv, kRowWidth, 1, 3);
  const MetalBuffer laneCos = table(kCommitLanes * kRopeRows, false),
                    laneSin = table(kCommitLanes * kRopeRows, true);
  MetalBuffer retainedRows = backend.allocateBuffer(
      sizeof(retainedMasks), BufferStorage::Shared, "draft retained rows");
  std::memcpy(retainedRows.contents(), retainedMasks, sizeof(retainedMasks));
  std::vector<MetalBuffer> laneKeys, laneValues;
  for (uint32_t lane = 0; lane < kCommitLanes; ++lane) {
    laneKeys.push_back(ring());
    laneValues.push_back(ring());
  }
  const LaneTable laneRings = laneTable({laneKeys, laneValues});
  const std::array<LaneRows, kCommitLanes> blocks{{{0, kRows}, {kRows, kRows}, {2 * kRows, kRows}}};
  const MetalBuffer laneRows = laneRowsBuffer(backend, blocks);
  CommandGraph commit;
  DraftAttention::addContextCommit(commit, laneKv, keyNorm, laneCos, laneSin,
                                   laneRings, retainedRows, laneRows, starts,
                                   stepOf(blocks), shape);
  // The commit reaches each lane's rings through a table it writes after its
  // parameters.
  const auto &written = commit.dispatches().back().addresses;
  require(written.writes && written.index == commit.dispatches().back().buffers.size() + 1 &&
              written.buffers == laneRings,
          "the context commit does not write its lanes' rings through a table after its parameters");
  static_cast<void>(backend.submitCommandAsync(commit.dispatches()).wait());
  for (uint32_t lane = 0; lane < kCommitLanes; ++lane)
    check(laneKeys[lane], laneValues[lane],
          static_cast<const uint16_t *>(laneKv.contents()) +
              uint64_t{lane} * kRows * kRowWidth,
          static_cast<const float *>(laneCos.contents()) +
              uint64_t{lane} * kRopeRows * kHeadDim / 2,
          static_cast<const float *>(laneSin.contents()) +
              uint64_t{lane} * kRopeRows * kHeadDim / 2,
          std::min(retained[lane], kRows), starts[lane]);

  CommandGraph invalid;
  // The start positions name the lanes: none, or more than a batch, commit
  // nothing.
  const std::array<uint32_t, kLanes + 1> overfull{};
  for (const std::span<const uint32_t> positions :
       {std::span<const uint32_t>(), std::span<const uint32_t>(overfull)})
    rejects(
        [&] {
          DraftAttention::addContextCommit(invalid, laneKv, keyNorm, laneCos,
                                           laneSin, laneRings, retainedRows,
                                           laneRows, positions, stepOf(blocks),
                                           shape);
        },
        "invalid draft batch width",
        "a context commit of no lanes or more than a batch was accepted");
  require(invalid.empty(),
          "invalid draft context write partially encoded a graph");
}

// Lanes whose rows of a step hold different row counts, packed one after
// another among the context rows (5, 8, 1 and 6 rows from rows 0, 5, 13 and
// 14, then 3, 2, 7 and 4, in turn), commit their retained rows (the first 4,
// all 8, the 1, and 9 clamped to 6) as each lane does alone from row 0: the
// same rings, bit for bit. A lane's RoPE rows are its verify block's,
// SPLASH_TARGET_VERIFY_ROWS a lane, whichever rows it holds.
void packedContextCommit(MetalBackend &backend, DraftAttentionShape shape) {
  const uint32_t kRowWidth = shape.qkvSize - shape.attentionSize;
  constexpr uint16_t kUntouched = 0xC2C2;
  const uint64_t ringElements = ringElementsOf(shape);
  Random random(0x7061636bULL + shape.hiddenSize + shape.qkvSize);
  const std::vector<LaneRows> packed = packedRows(tiled(std::array<uint32_t, 8>{5, 8, 1, 6, 3, 2, 7, 4}, kLanes));
  const std::vector<uint32_t> starts = tiled(std::array<uint32_t, 8>{2044, 0, 4101, 300, 6140, 17, 1023, 8190}, kLanes);
  const std::vector<uint32_t> retained =
      tiled(std::array<uint32_t, 8>{0xF, 0xFF, 0x1, 0x1FF, 0x7, 0x3, 0x7F, 0xF}, kLanes);
  const MetalBuffer keyNorm = randomBfloat(backend, kHeadDim, random, "draft key norm");
  const MetalBuffer kv = randomBfloat(backend, rowsEnd(packed) * kRowWidth, random, "draft packed kv");
  const auto table = [&](bool sine) {
    const uint64_t count = uint64_t{kLanes} * kRopeRows * kHeadDim / 2;
    MetalBuffer result = backend.allocateBuffer(count * sizeof(float), BufferStorage::Shared, "draft rope");
    for (uint64_t i = 0; i < count; ++i)
      static_cast<float *>(result.contents())[i] = sine ? std::sin(float(i) * 0.29F) : std::cos(float(i) * 0.29F);
    return result;
  };
  const MetalBuffer ropeCos = table(false), ropeSin = table(true);
  const auto buffer = [&](uint64_t bytes, const void *from) {
    MetalBuffer result = backend.allocateBuffer(bytes, BufferStorage::Shared, "draft packed commit");
    if (from)
      std::memcpy(result.contents(), from, bytes);
    else
      std::fill_n(static_cast<uint16_t *>(result.contents()), bytes / 2, kUntouched);
    return result;
  };
  const auto rings = [&](uint32_t count) {
    std::vector<MetalBuffer> result;
    for (uint32_t lane = 0; lane < count; ++lane) result.push_back(buffer(ringElements * 2, nullptr));
    return result;
  };
  const std::vector<MetalBuffer> keys = rings(kLanes), values = rings(kLanes);
  CommandGraph commit;
  DraftAttention::addContextCommit(commit, kv, keyNorm, ropeCos, ropeSin, laneTable({keys, values}),
                                   buffer(retained.size() * sizeof(uint32_t), retained.data()),
                                   laneRowsBuffer(backend, packed), starts,
                                   stepOf(packed), shape);
  static_cast<void>(backend.submitCommandAsync(commit.dispatches()).wait());
  const uint64_t ropeLaneBytes = uint64_t{kRopeRows} * kHeadDim / 2 * sizeof(float);
  for (uint32_t lane = 0; lane < kLanes; ++lane) {
    const LaneRows block = packed[lane];
    const std::vector<MetalBuffer> laneKeys = rings(1), laneValues = rings(1);
    const std::array<LaneRows, 1> own{{{0, block.rows}}};
    CommandGraph alone;
    DraftAttention::addContextCommit(
        alone,
        buffer(uint64_t{block.rows} * kRowWidth * 2,
               static_cast<const uint16_t *>(kv.contents()) + uint64_t{block.first} * kRowWidth),
        keyNorm, buffer(ropeLaneBytes, static_cast<const uint8_t *>(ropeCos.contents()) + lane * ropeLaneBytes),
        buffer(ropeLaneBytes, static_cast<const uint8_t *>(ropeSin.contents()) + lane * ropeLaneBytes),
        laneTable({laneKeys, laneValues}), buffer(sizeof(uint32_t), &retained[lane]), laneRowsBuffer(backend, own),
        std::span(starts).subspan(lane, 1), stepOf(own), shape);
    static_cast<void>(backend.submitCommandAsync(alone.dispatches()).wait());
    require(std::memcmp(keys[lane].contents(), laneKeys[0].contents(), ringElements * 2) == 0 &&
                std::memcmp(values[lane].contents(), laneValues[0].contents(), ringElements * 2) == 0,
            "packed lane " + std::to_string(lane) + " committed other context rows than alone");
  }
  // Lane 3 committed its six rows, clamped from nine, and lane 0 four of its
  // five: the slot after each lane's last keeps its bits.
  const auto touched = [&](const MetalBuffer &ring, uint32_t position) {
    return static_cast<const uint16_t *>(ring.contents())[uint64_t{position % kWindow} * kHeadDim] != kUntouched;
  };
  require(touched(keys[3], starts[3] + 5) && !touched(keys[3], starts[3] + 6) && touched(keys[0], starts[0] + 3) &&
              !touched(keys[0], starts[0] + 4),
          "packed lanes committed other rows than they retained");

  // A lane that retains a tree's path, rows 0, 2, 5 and 6 of its 8 rows from
  // row 3 of the context rows (the second lane of a step, after a lane of 3
  // rows), commits those rows at its next four positions, the path's i-th
  // with its RoPE row i: the rings of a commit of the four rows alone,
  // gathered from row 0, bit for bit.
  constexpr std::array<uint32_t, 4> path{0, 2, 5, 6};
  const std::array<uint32_t, 2> pathMasks{0b1, 0b1100101};
  const std::array<LaneRows, 2> tree{{{0, 3}, {3, 8}}};
  const std::vector<MetalBuffer> pathKeys = rings(2), pathValues = rings(2);
  CommandGraph followed;
  DraftAttention::addContextCommit(followed, kv, keyNorm, ropeCos, ropeSin, laneTable({pathKeys, pathValues}),
                                   buffer(sizeof(pathMasks), pathMasks.data()), laneRowsBuffer(backend, tree),
                                   std::span(starts).first(2), stepOf(tree), shape);
  static_cast<void>(backend.submitCommandAsync(followed.dispatches()).wait());
  std::vector<uint16_t> gathered(path.size() * kRowWidth);
  for (uint32_t i = 0; i < path.size(); ++i)
    std::memcpy(gathered.data() + uint64_t{i} * kRowWidth,
                static_cast<const uint16_t *>(kv.contents()) + uint64_t{tree[1].first + path[i]} * kRowWidth,
                kRowWidth * 2);
  const uint32_t prefix = (1u << path.size()) - 1;
  const std::vector<MetalBuffer> chainKeys = rings(1), chainValues = rings(1);
  const std::array<LaneRows, 1> contiguous{{{0, uint32_t(path.size())}}};
  CommandGraph chain;
  DraftAttention::addContextCommit(
      chain, buffer(gathered.size() * 2, gathered.data()), keyNorm,
      buffer(ropeLaneBytes, static_cast<const uint8_t *>(ropeCos.contents()) + ropeLaneBytes),
      buffer(ropeLaneBytes, static_cast<const uint8_t *>(ropeSin.contents()) + ropeLaneBytes),
      laneTable({chainKeys, chainValues}), buffer(sizeof(prefix), &prefix), laneRowsBuffer(backend, contiguous),
      std::span(starts).subspan(1, 1), stepOf(contiguous), shape);
  static_cast<void>(backend.submitCommandAsync(chain.dispatches()).wait());
  require(std::memcmp(pathKeys[1].contents(), chainKeys[0].contents(), ringElements * 2) == 0 &&
              std::memcmp(pathValues[1].contents(), chainValues[0].contents(), ringElements * 2) == 0 &&
              touched(pathKeys[1], starts[1] + 3) && !touched(pathKeys[1], starts[1] + 4),
          "a retained path committed other context rows than its own, in order");
}

// The context window's reference for one group of 64 values: the codes and
// the fp16 scale and minimum prefill_draft_context_store writes, and the bf16
// values prefill_draft_context_load reads back from them.
struct WindowGroup final {
  std::array<uint8_t, 32> codes{};
  _Float16 scale = 0, minimum = 0;
  std::array<uint16_t, 64> loaded{};
};

WindowGroup referenceWindowGroup(const uint16_t *values) {
  float low = INFINITY, high = -INFINITY;
  for (uint32_t i = 0; i < 64; ++i) {
    low = std::min(low, bf16ToFloat(values[i]));
    high = std::max(high, bf16ToFloat(values[i]));
  }
  WindowGroup result;
  result.scale = _Float16((high - low) / 15.0F);
  result.minimum = _Float16(low);
  const float scale = float(result.scale), minimum = float(result.minimum);
  for (uint32_t i = 0; i < 64; ++i) {
    const float steps = (bf16ToFloat(values[i]) - minimum) / scale;
    const uint32_t code = scale > 0 ? uint32_t(std::clamp(std::nearbyint(steps), 0.0F, 15.0F)) : 0;
    result.codes[i / 2] |= uint8_t(code << (4 * (i % 2)));
    result.loaded[i] = floatToBf16(std::fma(float(code), scale, minimum));
  }
  return result;
}

// Stores 37 rows that wrap from the ring's last slots to its first, and every
// slot of a second window, and loads them back, all rows and a run inside:
// codes, scales and minimums match the reference byte for byte, the loaded
// rows bit for bit, and slots no store reached keep their bytes. The rows
// hold a constant group (zero scale), a wide one and random ones.
void contextWindow(MetalBackend &backend, uint32_t width) {
  constexpr uint8_t kUntouched = 0xA5;
  const uint32_t groups = width / 64;
  const uint64_t windowBytes = DraftAttention::contextWindowBytes(width);
  require(windowBytes == uint64_t{kWindow} * (width / 2 + groups * 4), "context window bytes");
  Random random(0xc0de1000ULL + width);
  for (const auto [rows, start] : {std::pair{37U, 6130U}, std::pair{kWindow, 0U}}) {
    const MetalBuffer input = randomBfloat(backend, uint64_t{rows} * width, random, "draft context rows");
    auto *values = static_cast<uint16_t *>(input.contents());
    std::fill_n(values, 64, floatToBf16(0.75F));
    for (uint32_t i = 0; i < 64; ++i)
      values[uint64_t{width} + 64 + i] = floatToBf16((float(i) - 31.5F) * 9.375F);
    MetalBuffer window = backend.allocateBuffer(windowBytes, BufferStorage::Shared, "draft context window");
    std::memset(window.contents(), kUntouched, windowBytes);
    MetalBuffer loaded = backend.allocateBuffer(uint64_t{rows} * width * 2, BufferStorage::Shared,
                                                "draft context loaded rows");
    constexpr uint32_t kRunBegin = 5, kRunRows = 16;
    MetalBuffer run = backend.allocateBuffer(uint64_t{kRunRows} * width * 2, BufferStorage::Shared,
                                             "draft context loaded run");
    CommandGraph graph;
    DraftAttention::addWindowStore(graph, input, window, rows, start, width);
    DraftAttention::addWindowLoad(graph, window, loaded, rows, start, width);
    DraftAttention::addWindowLoad(graph, window, run, kRunRows, start + kRunBegin, width);
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());

    const auto *bytes = static_cast<const uint8_t *>(window.contents());
    const auto *scales = reinterpret_cast<const _Float16 *>(bytes + uint64_t{kWindow} * (width / 2));
    const auto *loadedValues = static_cast<const uint16_t *>(loaded.contents());
    const auto *runValues = static_cast<const uint16_t *>(run.contents());
    std::vector<bool> written(kWindow);
    for (uint32_t row = 0; row < rows; ++row) {
      const uint32_t slot = (start + row) % kWindow;
      written[slot] = true;
      for (uint32_t group = 0; group < groups; ++group) {
        const uint64_t offset = uint64_t{row} * width + group * 64;
        const WindowGroup want = referenceWindowGroup(values + offset);
        require(std::equal(want.codes.begin(), want.codes.end(),
                           bytes + uint64_t{slot} * (width / 2) + group * 32),
                "context window codes");
        const _Float16 *scale = scales + (uint64_t{slot} * groups + group) * 2;
        require(std::bit_cast<uint16_t>(scale[0]) == std::bit_cast<uint16_t>(want.scale) &&
                    std::bit_cast<uint16_t>(scale[1]) == std::bit_cast<uint16_t>(want.minimum),
                "context window scale and minimum");
        require(std::equal(want.loaded.begin(), want.loaded.end(), loadedValues + offset),
                "context window loaded rows");
        if (row >= kRunBegin && row < kRunBegin + kRunRows)
          require(std::equal(want.loaded.begin(), want.loaded.end(),
                             runValues + (uint64_t{row - kRunBegin}) * width + group * 64),
                  "context window loaded run");
      }
    }
    for (uint32_t slot = 0; slot < kWindow; ++slot) {
      if (written[slot]) continue;
      const uint8_t *codes = bytes + uint64_t{slot} * (width / 2);
      const auto *groupBytes = reinterpret_cast<const uint8_t *>(scales + uint64_t{slot} * groups * 2);
      require(std::all_of(codes, codes + width / 2, [](uint8_t b) { return b == kUntouched; }) &&
                  std::all_of(groupBytes, groupBytes + groups * 4, [](uint8_t b) { return b == kUntouched; }),
              "a context window store reached a slot outside its rows");
    }
  }
  CommandGraph invalid;
  const MetalBuffer rows = backend.allocateBuffer(uint64_t{kWindow + 1} * width * 2, BufferStorage::Shared, "rows");
  const MetalBuffer window = backend.allocateBuffer(windowBytes, BufferStorage::Shared, "window");
  rejects([&] { DraftAttention::addWindowStore(invalid, rows, window, 0, 0, width); },
          "a context window holds one ring's rows", "an empty context window store was accepted");
  rejects([&] { DraftAttention::addWindowLoad(invalid, window, rows, kWindow + 1, 0, width); },
          "a context window holds one ring's rows", "a load of more rows than a ring was accepted");
  rejects([&] { static_cast<void>(DraftAttention::contextWindowBytes(width + 32)); },
          "draft context rows are whole 64-value groups", "a partial context group was accepted");
  require(invalid.empty(), "an invalid context window transfer encoded a dispatch");
}

// A decode step's window commit of k rows stores the first k rows a lane
// retained of its eight context rows, from row 2 of a step's ten, the path's
// in order, as a store of those rows gathered does, in the slots of their
// positions across the ring's wrap, and leaves every other slot as it was:
// of every chain's first rows, and none, and of a tree's path, rows 0, 2, 5
// and 6, for every k, the whole path (a cycle's commit) and fewer of its rows
// (a capture whose page boundary falls inside the path).
void contextWindowCommit(MetalBackend &backend, uint32_t width) {
  constexpr uint32_t start = kWindow - 4, first = 2, stepRows = first + kRows;
  const uint64_t windowBytes = DraftAttention::contextWindowBytes(width);
  Random random(0xc0de3000ULL + width);
  const MetalBuffer rows = randomBfloat(backend, uint64_t{stepRows} * width, random, "draft context rows");
  const MetalBuffer retained = backend.allocateBuffer(4, BufferStorage::Shared, "draft retained rows");
  const LaneRows lane{first, kRows};
  MetalBuffer laneRows = backend.allocateBuffer(sizeof(LaneRows), BufferStorage::Shared, "draft lane rows");
  std::memcpy(laneRows.contents(), &lane, sizeof(lane));
  const auto allocate = [&](uint64_t bytes, const char *label) {
    MetalBuffer buffer = backend.allocateBuffer(bytes, BufferStorage::Shared, label);
    std::memset(buffer.contents(), 0xA5, bytes);
    return buffer;
  };
  std::vector<uint32_t> paths;
  for (uint32_t count = 0; count <= kRows; ++count)
    paths.push_back((1U << count) - 1);
  paths.push_back(0b1100101);
  const MetalBuffer committed = allocate(windowBytes, "committed window"),
                    stored = allocate(windowBytes, "stored window");
  for (const uint32_t path : paths) {
    *static_cast<uint32_t *>(retained.contents()) = path;
    // The path's rows, gathered in order.
    const uint32_t count = static_cast<uint32_t>(std::popcount(path));
    const MetalBuffer gathered = allocate(std::max<uint64_t>(count, 1) * width * 2, "gathered rows");
    uint32_t at = 0;
    for (uint32_t row = 0; row < kRows; ++row)
      if (path >> row & 1)
        std::memcpy(static_cast<uint16_t *>(gathered.contents()) + uint64_t{at++} * width,
                    static_cast<const uint16_t *>(rows.contents()) + uint64_t{first + row} * width, width * 2);
    for (uint32_t k = 1; k <= kRows; ++k) {
      std::memset(committed.contents(), 0xA5, windowBytes);
      std::memset(stored.contents(), 0xA5, windowBytes);
      const uint32_t kept = std::min(k, count);
      CommandGraph graph;
      DraftAttention::addWindowCommit(graph, rows, committed, retained, laneRows, stepRows, k, start, width);
      if (kept)
        DraftAttention::addWindowStore(graph, gathered, stored, kept, start, width);
      static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
      require(std::memcmp(committed.contents(), stored.contents(), windowBytes) == 0,
              "a window commit of the first " + std::to_string(k) + " of retained rows " + std::to_string(path) +
                  " is not their store");
    }
  }
}

// A state captured at s inside a command over [a, b) starts from the lane's
// window as the command finds it, copied, and stores the command's rows
// [a, s) into it as the lane's window takes them: the slots of its positions
// [s - 2048, s) are, byte for byte, those one store of those rows leaves,
// while the lane's window, which goes on to rows [s, b), has lost the oldest
// once b passes 2048. Before the window fills and once the ring wraps.
void contextWindowCapturedInside(MetalBackend &backend, uint32_t width) {
  const uint64_t windowBytes = DraftAttention::contextWindowBytes(width);
  const uint64_t rowBytes = uint64_t{width} * 2;
  const uint64_t codeBytes = width / 2, groupBytes = width / 64 * 4;
  Random random(0xc0de2000ULL + width);
  for (const auto [a, s, b] : {std::array{1000U, 1500U, 2900U}, std::array{5000U, 5500U, 6900U}}) {
    const MetalBuffer rows = randomBfloat(backend, uint64_t{b} * width, random, "draft context rows");
    const auto store = [&](CommandGraph &graph, uint32_t begin, uint32_t end, const MetalBuffer &window) {
      DraftAttention::addWindowStore(graph, backend.view(rows, begin * rowBytes, (end - begin) * rowBytes),
                                     window, end - begin, begin, width);
    };
    const auto allocate = [&](const char *label) {
      MetalBuffer window = backend.allocateBuffer(windowBytes, BufferStorage::Shared, label);
      std::memset(window.contents(), 0xA5, windowBytes);
      return window;
    };
    const MetalBuffer lane = allocate("lane window"), captured = allocate("captured window"), whole = allocate("whole window");
    CommandGraph earlier;
    store(earlier, a - std::min(a, kWindow), a, lane);
    static_cast<void>(backend.submitCommandAsync(earlier.dispatches()).wait());
    std::memcpy(captured.contents(), lane.contents(), windowBytes);
    const std::vector<uint8_t> before(static_cast<const uint8_t *>(lane.contents()),
                                      static_cast<const uint8_t *>(lane.contents()) + windowBytes);
    CommandGraph command, reference;
    store(command, a, b, lane);
    store(command, a, s, captured);
    store(reference, s - std::min(s, kWindow), s, whole);
    static_cast<void>(backend.submitCommandAsync(command.dispatches()).wait());
    static_cast<void>(backend.submitCommandAsync(reference.dispatches()).wait());
    const auto slot = [&](const void *window, uint64_t position, bool codes) {
      const uint64_t index = position % kWindow;
      return static_cast<const uint8_t *>(window) +
             (codes ? index * codeBytes : kWindow * codeBytes + index * groupBytes);
    };
    uint64_t lost = 0;
    for (uint64_t position = s - std::min(s, kWindow); position < s; ++position)
      for (const bool codes : {true, false}) {
        const uint64_t bytes = codes ? codeBytes : groupBytes;
        require(std::memcmp(slot(captured.contents(), position, codes), slot(whole.contents(), position, codes),
                            bytes) == 0,
                "a captured window's slot is not the one a store of its rows leaves");
        if (position + kWindow < b) {
          require(std::memcmp(slot(captured.contents(), position, codes), slot(before.data(), position, codes),
                              bytes) == 0,
                  "a captured window's overwritten slot is not the lane's before the command");
          lost += std::memcmp(slot(lane.contents(), position, codes), slot(whole.contents(), position, codes),
                              bytes) != 0;
        } else {
          require(std::memcmp(slot(captured.contents(), position, codes), slot(lane.contents(), position, codes),
                              bytes) == 0,
                  "a captured window's slot is not the lane's after the command");
        }
      }
    require(lost != 0, "the lane's window kept the rows its later rows overwrite");
  }
}

// Each buffer the draft phases reach, at its extent and one element short,
// for three lanes of eight rows: the convolution's rows, the lanes' dynamic
// weights and the taps' base weights; the prepare's q|k|v rows, its grouped
// query rows, the current rows' keys and values, the norms and the RoPE rows;
// the attention's query rows, followed by the split partials, and each lane's
// rings; the context writers' key and value rows, norm, RoPE rows, rings and
// the commit's retained rows; the context windows' rows, windows and a window
// commit's retained rows. A lane's RoPE rows are its verify block's, of which
// its draft takes the first kRows.
void bufferExtents(MetalBackend &backend, DraftAttentionShape shape) {
  constexpr uint32_t lanes = 3, contextTokens = 37;
  const auto plan = DraftAttention::plan(shape, lanes, kSplits);
  const uint64_t rows = uint64_t{lanes} * kRows, hidden = rows * shape.hiddenSize * 2;
  const uint64_t queryRows = rows * shape.attentionSize * 2, current = rows * shape.kvHeads * kHeadDim * 2;
  const uint64_t ring = ringElementsOf(shape) * 2, norm = kHeadDim * 2;
  const uint64_t ropeRow = kHeadDim / 2 * 4, contextRow = uint64_t{shape.qkvSize - shape.attentionSize} * 2;
  using Extents = std::initializer_list<splash::test::BufferExtent>;
  using Buffers = std::vector<MetalBuffer>;
  splash::test::requireExtents(backend,
                               Extents{{0, hidden, 2, "draft convolution input"},
                                       {1, rows * shape.dynamicSize * 2, 2, "draft dynamic convolution"},
                                       {2, uint64_t{4} * shape.hiddenSize * 2, 2, "draft convolution weight"},
                                       {3, hidden, 2, "draft convolution residual"},
                                       {4, hidden, 2, "draft convolution output"}},
                               [&](CommandGraph &graph, const Buffers &b) {
                                 DraftAttention::addConvolution(graph, {b[0], b[1], b[2], b[3], b[4]}, plan,
                                                                DraftConvolutionStage::Residual);
                               });
  splash::test::requireExtents(backend,
                               Extents{{0, rows * shape.qkvSize * 2, 2, "draft q/k/v"},
                                       {1, queryRows, 2, "draft grouped queries"},
                                       {2, norm, 2, "draft query norm"},
                                       {3, norm, 2, "draft key norm"},
                                       {4, (uint64_t{lanes - 1} * kRopeRows + kRows) * ropeRow, 4,
                                        "draft RoPE cosine"},
                                       {5, (uint64_t{lanes - 1} * kRopeRows + kRows) * ropeRow, 4,
                                        "draft RoPE sine"},
                                       {6, current, 2, "draft query keys"},
                                       {7, current, 2, "draft query values"}},
                               [&](CommandGraph &graph, const Buffers &b) {
                                 DraftAttention::addPrepare(graph, {b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]},
                                                            plan);
                               });
  // Every lane's key rings, then its value rings, follow the query rows and
  // current keys and values: a table of the plan's lanes.
  const auto rings = [](const Buffers &b, size_t first) {
    return laneTable({std::span(b).subspan(first, lanes), std::span(b).subspan(first + lanes, lanes)});
  };
  std::vector<splash::test::BufferExtent> extents{
      {0, queryRows + uint64_t{lanes} * groupsOf(shape) * kSplits * kPartialBytes, 4, "draft grouped queries"},
      {1, current, 2, "draft query keys"},
      {2, current, 2, "draft query values"}};
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    extents.push_back({3 + lane, ring, 2, "draft key ring"});
    extents.push_back({3 + lanes + lane, ring, 2, "draft value ring"});
  }
  extents.push_back({3 + 2 * lanes, sizeof(DraftAttentionBatchParams), 4, "draft attention lengths"});
  splash::test::requireExtents(backend, extents, [&](CommandGraph &graph, const Buffers &b) {
    DraftAttention::addDecode(graph, {b[0], rings(b, 3), b[1], b[2]}, b[3 + 2 * lanes], plan);
  });
  splash::test::requireExtents(backend,
                               Extents{{0, contextTokens * contextRow, 2, "draft context K/V"},
                                       {1, norm, 2, "draft key norm"},
                                       {2, contextTokens * ropeRow, 4, "draft RoPE cosine"},
                                       {3, contextTokens * ropeRow, 4, "draft RoPE sine"},
                                       {4, ring, 2, "draft key ring"},
                                       {5, ring, 2, "draft value ring"}},
                               [&](CommandGraph &graph, const Buffers &b) {
                                 DraftAttention::addContextPrefill(graph, b[0], b[1], b[2], b[3], b[4], b[5],
                                                                   contextTokens, 6130, shape);
                               });
  extents = {{0, rows * contextRow, 2, "draft context K/V"},
             {1, norm, 2, "draft key norm"},
             {2, (uint64_t{lanes - 1} * kRopeRows + kRows) * ropeRow, 4, "draft RoPE cosine"},
             {3, (uint64_t{lanes - 1} * kRopeRows + kRows) * ropeRow, 4, "draft RoPE sine"},
             {4, uint64_t{lanes} * 4, 4, "draft retained rows"},
             {5, uint64_t{lanes} * sizeof(LaneRows), sizeof(LaneRows), "draft lane rows"}};
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    extents.push_back({6 + lane, ring, 2, "draft key ring"});
    extents.push_back({6 + lanes + lane, ring, 2, "draft value ring"});
  }
  const std::array<uint32_t, lanes> starts{2044, 0, 4101};
  splash::test::requireExtents(backend, extents, [&](CommandGraph &graph, const Buffers &b) {
    DraftAttention::addContextCommit(graph, b[0], b[1], b[2], b[3], rings(b, 6), b[4], b[5], starts,
                                     {lanes, lanes * kRows, kRows}, shape);
  });
  const uint64_t windowBytes = DraftAttention::contextWindowBytes(shape.hiddenSize);
  const uint64_t contextRows = uint64_t{contextTokens} * shape.hiddenSize * 2;
  splash::test::requireExtents(backend,
                               Extents{{0, contextRows, 2, "draft context rows"},
                                       {1, windowBytes, 1, "draft context window"}},
                               [&](CommandGraph &graph, const Buffers &b) {
                                 DraftAttention::addWindowStore(graph, b[0], b[1], contextTokens, 2040,
                                                                shape.hiddenSize);
                               });
  splash::test::requireExtents(backend,
                               Extents{{0, windowBytes, 1, "draft context window"},
                                       {1, contextRows, 2, "draft context rows"}},
                               [&](CommandGraph &graph, const Buffers &b) {
                                 DraftAttention::addWindowLoad(graph, b[0], b[1], contextTokens, 2040,
                                                               shape.hiddenSize);
                               });
  splash::test::requireExtents(backend,
                               Extents{{0, uint64_t{kRows} * shape.hiddenSize * 2, 2, "draft context rows"},
                                       {1, windowBytes, 1, "draft context window"},
                                       {2, 4, 4, "draft retained rows"},
                                       {3, sizeof(LaneRows), sizeof(LaneRows), "draft lane rows"}},
                               [&](CommandGraph &graph, const Buffers &b) {
                                 DraftAttention::addWindowCommit(graph, b[0], b[1], b[2], b[3], kRows, kRows, 2044,
                                                                 shape.hiddenSize);
                               });
}

// Verifies the 24Q/8KV, 16-query-row, 4-tap convolution, and NoPE draft
// kernels (used by TensorFold's NemoChonk DFlash2 drafter) against direct CPU
// references across multi-lane batches and ring wrap boundaries.
void wideBlockAndNope(MetalBackend &backend) {
  constexpr uint32_t qRows = 16, gq = 3, groupRows = gq * qRows, groups = 24 / gq;
  constexpr uint32_t convTaps = 4, lanes = 2;
  const DraftAttentionShape baseShape{3072,
                                      draft_dynamic_width(3072, convTaps),
                                      draft_qkv_width(24, 8),
                                      draft_attention_width(24),
                                      24,
                                      8,
                                      kHeadDim,
                                      false,
                                      SPLASH_RMS_EPSILON,
                                      convTaps,
                                      qRows};
  const auto plan = DraftAttention::plan(baseShape, lanes, kSplits);
  const auto ws = plan.workspace();
  const uint64_t totalRows = uint64_t{lanes} * qRows;
  require(ws.convolutionBytes == totalRows * 3072 * 2 &&
              ws.qkvBytes == totalRows * baseShape.qkvSize * 2 &&
              ws.groupedQueriesBytes ==
                  totalRows * baseShape.attentionSize * 2 +
                      uint64_t{lanes} * groups * kSplits * groupRows * (kHeadDim + 2) * sizeof(float) &&
              ws.queryKeysBytes == totalRows * 8 * kHeadDim * 2 &&
              ws.queryValuesBytes == totalRows * 8 * kHeadDim * 2,
          "24Q/8KV 16-row draft workspace sizing mismatch");

  auto alloc = [&](uint64_t bytes) {
    return backend.allocateBuffer(bytes, BufferStorage::Shared, "wide draft");
  };

  // 1. 4-tap 16-row convolution (Prepare and Residual) against exact CPU arithmetic.
  {
    const auto input = alloc(ws.convolutionBytes);
    const auto dynamic = alloc(totalRows * baseShape.dynamicSize * 2);
    const auto weights = alloc(uint64_t{SPLASH_DRAFT_CONVOLUTION_STAGES} * convTaps * 3072 * 2);
    const auto residual = alloc(ws.convolutionBytes);
    const auto output = alloc(ws.convolutionBytes);
    fillDyadic(input, 7, 23);
    fillDyadic(dynamic, 5, 17);
    fillDyadic(weights, 3, 13);
    fillDyadic(residual, 11, 19);
    const auto *in = static_cast<const uint16_t *>(input.contents());
    const auto *dyn = static_cast<const uint16_t *>(dynamic.contents());
    const auto *base = static_cast<const uint16_t *>(weights.contents());
    const auto *res = static_cast<const uint16_t *>(residual.contents());
    constexpr uint32_t cpg = 16, convGroups = 3072 / cpg;
    for (const auto stage : {DraftConvolutionStage::Prepare, DraftConvolutionStage::Residual}) {
      CommandGraph graph;
      DraftAttention::addConvolution(graph, {input, dynamic, weights, residual, output}, plan, stage);
      static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
      const auto *actual = static_cast<const uint16_t *>(output.contents());
      const uint32_t kind = stage == DraftConvolutionStage::Residual ? 1u : 0u;
      for (uint64_t row = 0; row < totalRows; ++row) {
        const uint32_t localRow = static_cast<uint32_t>(row % qRows);
        for (uint32_t ch = 0; ch < 3072; ++ch) {
          const uint64_t idx = row * 3072 + ch;
          const uint32_t g = ch / cpg;
          float val = bf16ToFloat(in[idx]) *
                      (bf16ToFloat(base[(kind * convTaps) * 3072 + ch]) +
                       bf16ToFloat(dyn[row * baseShape.dynamicSize + (kind * convTaps) * convGroups + g]));
          for (uint32_t tap = 1; tap < convTaps; ++tap) {
            if (localRow >= tap) {
              val += bf16ToFloat(in[(row - tap) * 3072 + ch]) *
                     (bf16ToFloat(base[(kind * convTaps + tap) * 3072 + ch]) +
                      bf16ToFloat(dyn[row * baseShape.dynamicSize + (kind * convTaps + tap) * convGroups + g]));
            }
          }
          if (kind) val += bf16ToFloat(res[idx]);
          require(actual[idx] == floatToBf16(val), "4-tap 16-row draft convolution diverged from CPU reference");
        }
      }
    }
  }

  // 2. 16-row QKV prepare (both RoPE and NoPE) + 24Q/8KV 16-row decode attention (non-causal & causal).
  Random random(0x24081600ULL);
  const auto qkv = randomBfloat(backend, ws.qkvBytes / 2, random, "wide qkv");
  const auto queries = alloc(ws.groupedQueriesBytes);
  const auto queryKeys = alloc(ws.queryKeysBytes);
  const auto queryValues = alloc(ws.queryValuesBytes);
  const auto qNorm = randomBfloat(backend, kHeadDim, random, "wide qnorm");
  const auto kNorm = randomBfloat(backend, kHeadDim, random, "wide knorm");
  const auto ropeCos = alloc(uint64_t{lanes} * kRopeRows * (kHeadDim / 2) * sizeof(float));
  const auto ropeSin = alloc(uint64_t{lanes} * kRopeRows * (kHeadDim / 2) * sizeof(float));
  for (uint64_t i = 0; i < uint64_t{lanes} * kRopeRows * (kHeadDim / 2); ++i) {
    static_cast<float *>(ropeCos.contents())[i] = std::cos(float(i) * 0.013F);
    static_cast<float *>(ropeSin.contents())[i] = std::sin(float(i) * 0.013F);
  }
  const auto *origQkv = static_cast<const uint16_t *>(qkv.contents());
  const auto *qn = static_cast<const uint16_t *>(qNorm.contents());
  const auto *kn = static_cast<const uint16_t *>(kNorm.contents());
  for (const bool useRope : {true, false}) {
    CommandGraph graph;
    DraftAttention::addPrepare(graph, {qkv, queries, qNorm, kNorm, ropeCos, ropeSin, queryKeys, queryValues}, plan,
                               useRope);
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    constexpr uint32_t kPairs = kHeadDim / 2;
    for (uint32_t lane = 0; lane < lanes; ++lane) {
      for (uint32_t row = 0; row < qRows; ++row) {
        const uint16_t *packed = origQkv + (uint64_t{lane} * qRows + row) * baseShape.qkvSize;
        for (uint32_t head = 0; head < 24 + 8; ++head) {
          const bool isQ = head < 24;
          const uint32_t h = isQ ? head : head - 24;
          const uint16_t *src = packed + (isQ ? 0 : baseShape.attentionSize) + h * kHeadDim;
          const uint16_t *nw = isQ ? qn : kn;
          const auto *got = static_cast<const uint16_t *>((isQ ? queries : queryKeys).contents()) +
                            ((uint64_t{lane} * (isQ ? 24 : 8) + h) * qRows + row) * kHeadDim;
          double sq = 0.0;
          for (uint32_t d = 0; d < kHeadDim; ++d) sq += double(bf16ToFloat(src[d])) * bf16ToFloat(src[d]);
          const double inv = 1.0 / std::sqrt(sq / kHeadDim + SPLASH_RMS_EPSILON);
          if (!useRope) {
            for (uint32_t d = 0; d < kHeadDim; ++d) {
              const float want = float(bf16ToFloat(src[d]) * inv * bf16ToFloat(nw[d]));
              require(std::fabs(bf16ToFloat(got[d]) - want) <= 2.0F * ulpBf16(want) + 1e-4F,
                      "16-row NoPE draft prepare diverged from CPU reference");
            }
          } else {
            for (uint32_t d = 0; d < kPairs; ++d) {
              const double a = bf16ToFloat(floatToBf16(float(bf16ToFloat(src[d]) * inv * bf16ToFloat(nw[d]))));
              const double b = bf16ToFloat(floatToBf16(float(bf16ToFloat(src[d + kPairs]) * inv * bf16ToFloat(nw[d + kPairs]))));
              const uint64_t rRow = uint64_t{lane} * kRopeRows + row;
              const double c = static_cast<const float *>(ropeCos.contents())[rRow * kPairs + d];
              const double s = static_cast<const float *>(ropeSin.contents())[rRow * kPairs + d];
              const double rot[2] = {a * c - b * s, b * c + a * s};
              for (uint32_t half = 0; half < 2; ++half)
                require(std::fabs(bf16ToFloat(got[d + half * kPairs]) - rot[half]) <=
                            2.0F * ulpBf16(float(rot[half])) +
                                2.0F * ulpBf16(float(std::max(std::fabs(a), std::fabs(b)))) + 1e-4F,
                        "16-row RoPE draft prepare diverged from CPU reference");
            }
          }
        }
      }
    }
  }

  // 3. 24Q/8KV 16-row decode attention (M = 48) across wrapped ring and multiple splits.
  const uint64_t ringElems = ringElementsOf(baseShape);
  const uint64_t tailElems = uint64_t{128} * kHeadDim;
  std::vector<MetalBuffer> keys(lanes), values(lanes);
  for (uint32_t l = 0; l < lanes; ++l) {
    keys[l] = randomBfloat(backend, ringElems + tailElems, random, "wide keys");
    values[l] = randomBfloat(backend, ringElems + tailElems, random, "wide vals");
    std::fill_n(static_cast<uint16_t *>(keys[l].contents()) + ringElems, tailElems, uint16_t{0x7FC0});
    std::fill_n(static_cast<uint16_t *>(values[l].contents()) + ringElems, tailElems, uint16_t{0x7FC0});
  }
  const std::array<uint32_t, 2> cacheLengths{2049, 137};
  for (const bool causal : {false, true}) {
    DraftAttentionShape s = baseShape;
    s.causal = causal;
    for (const uint32_t splits : {1U, 4U, 7U}) {
      const auto dplan = DraftAttention::plan(s, lanes, splits);
      const MetalBuffer qBuf = randomBfloat(backend, dplan.workspace().groupedQueriesBytes / 2, random, "wide q");
      const std::vector<uint16_t> qIn(static_cast<const uint16_t *>(qBuf.contents()),
                                      static_cast<const uint16_t *>(qBuf.contents()) + totalRows * s.attentionSize);
      const MetalBuffer lenBuf = alloc(sizeof(DraftAttentionBatchParams));
      DraftAttention::writeLengths(lenBuf, cacheLengths, dplan);
      CommandGraph graph;
      DraftAttention::addDecode(graph, {qBuf, laneTable({keys, values}), queryKeys, queryValues}, lenBuf, dplan);
      static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
      const auto *out = static_cast<const uint16_t *>(qBuf.contents());
      for (uint32_t lane = 0; lane < lanes; ++lane) {
        const uint32_t cl = cacheLengths[lane];
        const uint32_t commonStart = cl >= kWindow - 1 ? cl - (kWindow - 1) : 0;
        const uint32_t oldCount = cl - commonStart;
        for (uint32_t group = 0; group < groups; ++group) {
          const uint32_t kvHead = group;
          const uint16_t *kRing = static_cast<const uint16_t *>(keys[lane].contents()) + uint64_t{kvHead} * kWindow * kHeadDim;
          const uint16_t *vRing = static_cast<const uint16_t *>(values[lane].contents()) + uint64_t{kvHead} * kWindow * kHeadDim;
          const uint16_t *qk = static_cast<const uint16_t *>(queryKeys.contents()) + (uint64_t{lane} * 8 + kvHead) * qRows * kHeadDim;
          const uint16_t *qv = static_cast<const uint16_t *>(queryValues.contents()) + (uint64_t{lane} * 8 + kvHead) * kHeadDim * qRows;
          for (uint32_t row = 0; row < groupRows; ++row) {
            const uint32_t prop = row % qRows;
            const uint32_t qPos = cl + prop;
            const uint32_t rowStart = qPos >= kWindow - 1 ? qPos - (kWindow - 1) : 0;
            const uint32_t hiddenPrefix = rowStart - commonStart;
            const uint16_t *qVec = qIn.data() + uint64_t{lane} * qRows * s.attentionSize + uint64_t{group} * groupRows * kHeadDim + uint64_t{row} * kHeadDim;
            std::vector<double> scores(oldCount + qRows, -INFINITY);
            double best = -INFINITY;
            for (uint32_t k = 0; k < oldCount + qRows; ++k) {
              if (k >= oldCount && (!causal || k - oldCount <= prop)) {
                double dot = 0.0;
                for (uint32_t d = 0; d < kHeadDim; ++d) dot += double(bf16ToFloat(qVec[d])) * bf16ToFloat(qk[(k - oldCount) * kHeadDim + d]);
                scores[k] = dot * kScale;
              } else if (k < oldCount && k >= hiddenPrefix) {
                const uint32_t slot = (commonStart + k) % kWindow;
                double dot = 0.0;
                for (uint32_t d = 0; d < kHeadDim; ++d) dot += double(bf16ToFloat(qVec[d])) * bf16ToFloat(kRing[uint64_t{slot} * kHeadDim + d]);
                scores[k] = dot * kScale;
              }
              best = std::max(best, scores[k]);
            }
            double sum = 0.0;
            std::array<double, kHeadDim> acc{};
            for (uint32_t k = 0; k < oldCount + qRows; ++k) {
              if (scores[k] == -INFINITY) continue;
              const double prob = std::exp(scores[k] - best);
              sum += prob;
              for (uint32_t d = 0; d < kHeadDim; ++d) {
                const float v = k >= oldCount ? bf16ToFloat(qv[uint64_t{d} * qRows + (k - oldCount)])
                                              : bf16ToFloat(vRing[uint64_t{d} * kWindow + (commonStart + k) % kWindow]);
                acc[d] += prob * v;
              }
            }
            const uint64_t dstOff = uint64_t{lane} * qRows * s.attentionSize +
                                    (uint64_t{prop} * 24 + group * gq + row / qRows) * kHeadDim;
            for (uint32_t d = 0; d < kHeadDim; ++d) {
              const float actual = bf16ToFloat(out[dstOff + d]);
              const float expected = static_cast<float>(acc[d] / sum);
              require(std::isfinite(actual) && std::fabs(actual - expected) <= 0.02F + 0.02F * std::fabs(expected),
                      "24Q/8KV 16-row draft attention diverged from CPU reference");
            }
          }
        }
      }
    }
  }

  // 4. NoPE context prefill + commit writers (unrotated normalized keys, untouched slots intact).
  {
    constexpr uint32_t kTokens = 19, kStart = 2040;
    constexpr uint16_t kUntouched = 0xC2C2;
    const uint32_t kvWidth = baseShape.qkvSize - baseShape.attentionSize;
    const MetalBuffer kv = randomBfloat(backend, uint64_t{kTokens} * kvWidth, random, "nope ctx kv");
    const MetalBuffer rCos = alloc(uint64_t{kTokens} * (kHeadDim / 2) * sizeof(float));
    const MetalBuffer rSin = alloc(uint64_t{kTokens} * (kHeadDim / 2) * sizeof(float));
    std::memset(rCos.contents(), 0x7F, rCos.sizeBytes()); // Poison RoPE with NaNs to prove NoPE ignores it.
    std::memset(rSin.contents(), 0x7F, rSin.sizeBytes());
    const MetalBuffer kOut = alloc(ringElems * 2), vOut = alloc(ringElems * 2);
    std::fill_n(static_cast<uint16_t *>(kOut.contents()), ringElems, kUntouched);
    std::fill_n(static_cast<uint16_t *>(vOut.contents()), ringElems, kUntouched);
    CommandGraph graph;
    DraftAttention::addContextPrefill(graph, kv, kNorm, rCos, rSin, kOut, vOut, kTokens, kStart, baseShape, false);
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    const auto *kvPtr = static_cast<const uint16_t *>(kv.contents());
    const auto *gotK = static_cast<const uint16_t *>(kOut.contents());
    const auto *gotV = static_cast<const uint16_t *>(vOut.contents());
    for (uint32_t row = 0; row < kTokens; ++row) {
      const uint32_t slot = (kStart + row) % kWindow;
      for (uint32_t h = 0; h < 8; ++h) {
        const uint16_t *kSrc = kvPtr + uint64_t{row} * kvWidth + h * kHeadDim;
        const uint16_t *vSrc = kvPtr + uint64_t{row} * kvWidth + (8 + h) * kHeadDim;
        float sq = 0.0F;
        for (uint32_t d = 0; d < kHeadDim; ++d) sq += bf16ToFloat(kSrc[d]) * bf16ToFloat(kSrc[d]);
        const float inv = 1.0F / std::sqrt(sq / kHeadDim + float(SPLASH_RMS_EPSILON));
        for (uint32_t d = 0; d < kHeadDim; ++d) {
          const float want = bf16ToFloat(kSrc[d]) * inv * bf16ToFloat(kn[d]);
          const float actual = bf16ToFloat(gotK[(uint64_t{h} * kWindow + slot) * kHeadDim + d]);
          require(std::isfinite(actual) && std::fabs(actual - want) <= 0.02F + 0.02F * std::fabs(want),
                  "NoPE context prefill key diverged from unrotated RMSNorm reference");
          require(gotV[(uint64_t{h} * kHeadDim + d) * kWindow + slot] == vSrc[d],
                  "NoPE context prefill value diverged");
        }
      }
    }
    require(gotK[uint64_t{(kStart + kTokens) % kWindow} * kHeadDim] == kUntouched,
            "NoPE context prefill wrote past its rows");
  }
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 2)
      throw std::invalid_argument("usage: draft-attention METALLIB");
    planGeometry();
    MetalBackend backend(argv[1]);
    for (const auto shape : kShapes) {
      hostLengths(backend, shape);
      bufferExtents(backend, shape);
      for (const uint32_t lanes : checkedLanes(kLanes))
        surroundingPhases(backend, shape, lanes);
      contextWriters(backend, shape);
      packedContextCommit(backend, shape);
      contextWindow(backend, shape.hiddenSize);
      contextWindowCapturedInside(backend, shape.hiddenSize);
      contextWindowCommit(backend, shape.hiddenSize);
      for (const uint32_t splits : kSplitCounts) {
        runCase(backend, 1, shape, {0}, splits);
        runCase(backend, 2, shape, {2048, 2047}, splits);
        runCase(backend, 3, shape, {2100, 4094, 6143}, splits);
        runCase(backend, 4, shape, {262137, 4094, 500, 6143}, splits);
        runCase(backend, 4, shape, {512, 513, 1024, 1536}, splits);
        runCase(backend, 4, shape, {2046, 2049, 4095, 4096}, splits);
        runCase(backend, 2, shape, {8191, 262144}, splits);
        runCase(backend, kLanes, shape,
                tiled(std::array<uint32_t, 8>{262137, 4094, 500, 6143, 512, 2049, 0, 8191}, kLanes), splits);
        aheadCase(backend, 1, shape, {0}, {1}, splits);
        aheadCase(backend, 2, shape, {2040, 4090}, {16, 7}, splits);
        aheadCase(backend, 3, shape, {262120, 2047, 9}, {3, 0, 16}, splits);
        aheadCase(backend, kLanes, shape,
                  tiled(std::array<uint32_t, 8>{5000, 0, 2047, 2048, 4094, 300, 8190, 1}, kLanes),
                  tiled(std::array<uint32_t, 8>{1, 2, 3, 4, 5, 6, 7, 16}, kLanes), splits);
      }
    }
    wideBlockAndNope(backend);
    std::cout << "draft_attention_metal_test: PASS\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "draft_attention_metal_test: FAIL: " << error.what() << '\n';
    return 1;
  }
}
