// Times Splash's production attention kernels on one layer of Page32 KV
// across cache lengths, for prefill chunks (2048 rows, or each of --rows), and
// a decode step's lanes (8 rows a lane, or each of --verify-rows up to a lane's
// 16; one and four lanes). Each case builds the same
// store + attention graph the executor encodes, reports the fused GPU time of
// the whole graph and, with each dispatch submitted as its own command, the GPU
// time of each pipeline over the deterministic synthetic history of
// dev/tests/engine/AttentionFixture.hpp. These are kernel timings, not a
// correctness oracle (the attention kernel tests are). The KV sits in extents
// of the size the memory plan picks for the model, or of --extent-pages pages,
// which must hold whole alignment units of every swept shape; the swept layer
// is the second of two so that its region starts past the first one's, and each
// case prints a digest of its output: two builds that fill the same pages must
// print the same digests, whatever their storage.
//
// usage: attention-sweep METALLIB [--histories 0,2048,...] [--rows 2048,...]
//                        [--shapes 27b,35b,122b,fn,q4,flint-window,flint-full,inkling-window,inkling-full,muse-full]
//                        [--lanes 1,4] [--verify-rows 8,16] [--lane-rows 16,6,5,5] [--repeat N]
//                        [--phases both|verify|prefill] [--compare-metallib PATH] [--kv-format int8|bf16|nvfp4|q4_gs32_zpf16]
//                        [--extent-pages N] [--qsa shared|independent|overlapping|pages|indexer]
//                        [--located]
//
// --verify-rows is a step's cap, which the host plans every lane by;
// --lane-rows the rows the lanes hold of it, over again past the list's end,
// as a step's selector hands its rows out on the device: one lane of
// predictable text beside ordinary ones takes 16,3,3,2,2,2,2,2 of a cap of
// 16, which leaves seven of eight second tiles empty. Without it every lane
// fills the cap. Not with --qsa or an inkling shape, whose rows are their
// own.
//
// flint-window and flint-full are Flint's two kinds of layers: 32 query heads
// over 4 KV heads of 128 dimensions with a learned sink per query head, 35
// that attend a window of the 512 keys before each row and 14 that attend
// the whole history (ops::AttentionVariant).
//
// muse-full is one of Muse Glimmer's 13 full-attention layers, with
// unrotated keys, BF16 activations and a choice of INT8, BF16 or
// q4_gs32_zpf16 KV. The windowed layers keep BF16 KV in the last case.
//
// inkling-window and inkling-full are Inkling-2-Mini's relative attention
// (ops::RelativeAttention): 24 query heads over 8 KV heads of 128
// dimensions, a sliding application's window of 1023 keys and a full
// application's whole, position-scaled history. Each case runs the kernels
// the model runs, planned as it plans them: a prefill chunk's store of its K/V
// and its attention, a decode step's attention; its rows' projections, the
// layer's weights and the rows' K/V are synthetic, its history the fixture's.
//
// fn is Qwen3.8-Flash-Next's GQA-12 attention, whose rows attend past 512
// complete blocks of four tokens only to the 512 blocks their QSA bitmap
// names and their own (kernels/shared/block_indexer.metal); its tiles' parts
// attend the union of their rows' blocks, which the graph lists from the
// bitmaps first (ops::PagedAttention::addBlockLists). --qsa makes such
// bitmaps: blocks scattered alike for every row (shared), independently per
// row (independent), independently per row of a set three times a row's alike
// for every row (overlapping, the unions real selections make), or whole
// pages alike for every row (pages). --qsa indexer
// runs the QSA indexer itself before the attention, as a Flash-Next attention
// layer does (model/Qwen4ExpTarget.cpp): its rows' query heads and keys, the
// pooled keys of the blocks they complete, every row's scores of every complete
// block and its bitmap, over random pooled keys of the history, a lane's rows'
// indexer queries sharing most of their direction as consecutive tokens' do;
// a prefill chunk as a prompt sequence (ops::BlockIndexer::addPool,
// addSelect), the verify lanes as a verify step whose lanes are chains on the
// device (addTreeProjectPool, addTreeSelect: each row's own blocks pooled into its
// block key and scored from there).
// q4 is Qwen4-35B-A3B's GQA-8 attention over the same sparse pages, which
// --qsa and --located take as fn's; its kernels alone are compiled for
// NVFP4 pages (--kv-format nvfp4), which every other shape refuses.
// Every case with lists reports their mean entries (the union of a part's
// rows' blocks, which its attention reads). Without --qsa the fn tiles attend
// every block. --located moves each fn verify case's listed blocks of its
// lanes' complete pages to a block cache of their own, at shuffled places,
// and reads them there through their locations (the located split,
// ops::AttentionBlocks::locations), as a request whose K/V spilled reads
// them; the case checks its output bits against the lists alone before the
// move, so its digest is the one a run without --located prints, and a split
// that read a moved block from its page would print another.
//
// The comparison library loads into a MetalBackend of its own, which needs
// residency_kick (kernels/shared/residency.metal) in every library it loads:
// build baselines from a tree that has that kernel.
#include "../tests/engine/ChainRows.hpp"
#include "../tests/engine/AttentionFixture.hpp"
#include "DispatchReplay.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/BlockIndexer.h"
#include "metal/abi/RoPE.h"
#include "ops/BlockIndexer.hpp"
#include "ops/ExecutionPlans.hpp"
#include "ops/LaneRows.hpp"
#include "ops/PagedAttention.hpp"
#include "ops/RelativeAttention.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <iomanip>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace splash;
using namespace splash::ops;

using test::AttentionFixture;
using test::AttentionFixturePlan;
using test::AttentionShape;
using test::HostKvExtents;
using test::moveBlock;

constexpr uint32_t kMaximumLanes = SPLASH_MAXIMUM_BATCH_WIDTH;
constexpr uint32_t kVerifyRows = splash::ops::kNarrowLaneRows;
constexpr uint32_t kPrefillRows = SPLASH_PREFILL_TOKEN_BUDGET;

// The swept attention layer is the second of the extents' two.
constexpr uint32_t kLayer = 1;
// Layer counts for sizing extents. Muse Glimmer's base page holds the 13 full layers.
constexpr uint32_t kModelLayers27b = 16, kModelLayers35b = 10, kModelLayers122b = 12, kModelLayersFn = 12, kModelLayersQ4 = 10,
                   kModelLayersFlint = 49, kModelLayersInkling = 48, kModelLayersMuseFull = 13;
// Qwen3.8-Flash-Next's QSA: the indexer's top_k of 2048 tokens in blocks of 4.
constexpr uint32_t kQsaTopBlocks = 512, kQsaBlockTokens = SPLASH_ATTENTION_BLOCK_TOKENS;
// --qsa overlapping: the blocks a tile's rows choose theirs from, three times
// a row's, which makes unions of about 1,500 blocks, those Flash-Next's
// verify steps make at 126K-252K tokens of real text and code.
constexpr uint32_t kQsaOverlapBlocks = 3 * kQsaTopBlocks;

// The shapes that attend sparsely, through QSA lists where --qsa makes them.
bool isSparse(const std::string &shape) { return shape == "fn" || shape == "q4"; }
bool isFlint(const std::string &shape) { return shape == "flint-window" || shape == "flint-full"; }
bool isInkling(const std::string &shape) { return shape == "inkling-window" || shape == "inkling-full"; }

// An Inkling-2-Mini shape's application: a sliding one's window, or a full
// one's whole history, position-scaled (Inkling2LoopLayout).
RelativeAttentionVariant relativeVariant(const std::string &shape) {
  return {.windowTokens = shape == "inkling-window" ? RelativeAttention::kWindowTokens : 0};
}

AttentionShape shapeOf(const std::string &shape, kv::Format format) {
  if (isInkling(shape))
    return AttentionShape{RelativeAttention::kQueryHeads, RelativeAttention::kKvHeads, RelativeAttention::kHeadDimension,
                          format};
  if (shape == "flint-window") return AttentionShape{32, 4, 128, format, false, {.rotated = true, .windowTokens = 512}};
  if (shape == "flint-full") return AttentionShape{32, 4, 128, format, false, {.rotated = false, .windowTokens = 0}};
  if (shape == "muse-full") return AttentionShape{32, 2, 128, format, false, {.rotated = false}};
  if (shape == "fn") return AttentionShape{24, 2, 256, format, true};
  if (shape == "q4") return AttentionShape{16, 2, 256, format, true};
  if (shape == "122b") return AttentionShape{32, 2, 256, format};
  return shape == "27b" ? AttentionShape{24, 4, 256, format}
                        : AttentionShape{16, 2, 256, format};
}

uint32_t modelLayers(const std::string &shape) {
  return shape == "27b"    ? kModelLayers27b
         : shape == "35b"  ? kModelLayers35b
         : shape == "122b" ? kModelLayers122b
         : shape == "muse-full" ? kModelLayersMuseFull
         : isFlint(shape)  ? kModelLayersFlint
         : isInkling(shape) ? kModelLayersInkling
         : shape == "q4"   ? kModelLayersQ4
                           : kModelLayersFn;
}

std::string modelName(const std::string &shape) {
  return shape == "27b"    ? "qwen3.8-27b"
         : shape == "35b"  ? "qwen3.6-35b-a3b"
         : shape == "122b" ? "qwen3.5-122b-a10b"
         : isFlint(shape) || isInkling(shape) || shape == "muse-full" ? shape
         : shape == "q4"   ? "qwen4-35b-a3b"
                           : "qwen3.8-flash-next";
}

// A 32-bit mix of a block (and a row), uniform enough to scatter selections.
uint32_t mix(uint32_t value) {
  value ^= value >> 16;
  value *= 0x7feb352dU;
  value ^= value >> 15;
  value *= 0x846ca68bU;
  return value ^ (value >> 16);
}

// The QSA bitmaps of a case's rows, words per row: lane l's verify rows from
// row 8 l, a prefill chunk's from row 0. A row with at most kQsaTopBlocks
// complete blocks attends causally; past that to the kQsaTopBlocks of them
// whose mix under `pattern` is least, and to its own block.
// The words of a case's QSA bitmaps per row: a bit per block of its longest
// lane and its tail block.
uint32_t qsaWords(const AttentionFixturePlan &plan) {
  uint32_t visible = 0;
  for (uint32_t lane = 0; lane < plan.lanes; ++lane)
    visible = std::max(visible, plan.histories[lane] + plan.rows);
  return visible / kQsaBlockTokens / 32 + 2;
}

std::vector<uint32_t> qsaBitmaps(const AttentionFixturePlan &plan, const std::string &pattern) {
  const uint32_t words = qsaWords(plan);
  std::vector<uint32_t> bits(uint64_t{plan.lanes} * plan.rows * words, 0u);
  std::vector<std::pair<uint32_t, uint32_t>> keyed;
  for (uint32_t lane = 0; lane < plan.lanes; ++lane)
    for (uint32_t row = 0; row < plan.rows; ++row) {
      uint32_t *out = bits.data() + (uint64_t{lane} * plan.rows + row) * words;
      const auto take = [&](uint32_t block) { out[block / 32] |= 1u << (block % 32); };
      const uint32_t complete = (plan.histories[lane] + row + 1) / kQsaBlockTokens;
      take(complete);
      if (complete <= kQsaTopBlocks) {
        for (uint32_t block = 0; block < complete; ++block) take(block);
        continue;
      }
      // Pages: whole pages alike for every row; shared: blocks alike for
      // every row; independent: blocks of each row's own; overlapping: each
      // row's own of the kQsaOverlapBlocks blocks alike for every row.
      keyed.clear();
      for (uint32_t block = 0; block < complete; ++block)
        keyed.emplace_back(pattern == "pages"         ? mix(block / 8)
                           : pattern == "independent" ? mix(block ^ mix(row + lane * 65536))
                                                      : mix(block),
                           block);
      if (pattern == "overlapping" && keyed.size() > kQsaOverlapBlocks) {
        std::nth_element(keyed.begin(), keyed.begin() + kQsaOverlapBlocks, keyed.end());
        keyed.resize(kQsaOverlapBlocks);
        for (auto &[key, block] : keyed) key = mix(block ^ mix(row + lane * 65536));
      }
      std::nth_element(keyed.begin(), keyed.begin() + kQsaTopBlocks, keyed.end());
      for (uint32_t index = 0; index < kQsaTopBlocks; ++index) take(keyed[index].second);
    }
  return bits;
}

// A prefill chunk of `rows` rows on one lane, or `lanes` lanes of a step of
// `rows` verify rows at most each, which hold `laneRows` of them (--lane-rows),
// all after `history` tokens, with the workspace the runtime's arena holds for
// it: a prompt chunk's, or a decode step's of a lane's tiles at the most splits
// each, but for relative attention's, which relativeCase allocates itself.
AttentionFixturePlan casePlan(AttentionShape shape, bool prefill, uint32_t lanes, uint32_t history,
                              uint32_t extentPages, uint32_t rows, std::span<const uint32_t> laneRows,
                              const ExecutionPlans &plans, bool relative) {
  const kv::Layout layout = test::attentionLayout(shape);
  const uint32_t caseLanes = prefill ? 1 : lanes;
  AttentionFixturePlan::Histories histories{};
  std::fill_n(histories.begin(), caseLanes, history);
  AttentionWorkspace scratch = relative ? AttentionWorkspace{} : plans.sequenceAttentionWorkspace(shape.queryHeads, layout);
  if (!prefill && !relative) scratch = plans.stepAttentionWorkspace(shape.queryHeads, layout, caseLanes);
  std::vector<uint32_t> held;
  if (!prefill)
    for (const uint32_t lane : laneRows) held.push_back(std::min(lane, rows));
  return AttentionFixturePlan::make(shape, caseLanes, rows, histories, scratch, {kLayer + 1, kLayer, extentPages}, held);
}

// The QSA indexer of a case's rows (--qsa indexer): its inputs, as the
// indexer's projections write them, and its scratch, as model/Qwen4Steps
// sizes it. The index of every lane's pages is one extent of random pooled
// keys, lane after lane.
struct QsaIndexer final {
  metal::MetalBuffer index;
  std::vector<metal::MetalBuffer> tables;
  std::vector<metal::MetalBuffer> pending;
  std::vector<uint32_t> firstPositions;
  std::vector<uint32_t> counts;
  uint32_t laneRecords = 0;
  // A prefill chunk's rows score in batches of model/Qwen4Steps.cpp's
  // kPrefillScoreRows, a verify's all at once.
  uint32_t scoreRows = 0;
  metal::MetalBuffer records, query, key, norm, ropeCos, ropeSin, inverseFrequencies, queries, keys, scores;
  // Each lane's rows on the device (a prefill chunk's one sequence), which
  // the projection reads; a verify's tree rows (each lane's chain), and its
  // rows' block keys and row masks.
  metal::MetalBuffer laneRows, tree, blockKeys, rowMasks;
};

// A value in [-1, 1) of `index` under `seed`.
float noise(uint64_t index, uint32_t seed) {
  return float(mix(uint32_t(index) ^ mix(uint32_t(index >> 32) + seed))) * 0x1p-31f - 1.0f;
}

uint16_t bfloat16(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return uint16_t((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

template <class T> metal::MetalBuffer sharedBuffer(metal::MetalBackend &backend, uint64_t count, const char *label) {
  return backend.allocateBuffer(std::max<uint64_t>(count * sizeof(T), 16), metal::BufferStorage::Shared, label);
}

QsaIndexer qsaIndexer(metal::MetalBackend &backend, const AttentionFixturePlan &plan, bool prefill,
                      uint32_t stride) {
  constexpr uint32_t D = BLOCK_INDEXER_DIMENSION, H = BLOCK_INDEXER_HEADS;
  constexpr uint32_t pageBlocks = kv::kPageTokens / kQsaBlockTokens;
  QsaIndexer result;
  const uint32_t lanes = plan.lanes, rows = plan.rows, laneRows = lanes * rows;
  uint64_t pages = 0;
  for (uint32_t lane = 0; lane < lanes; ++lane) pages += plan.pages[lane];
  result.index = backend.allocateBuffer(pages * pageBlocks * D * 2, metal::BufferStorage::Shared,
                                        "attention-sweep-index", metal::BufferReach::Addressed);
  auto *pooled = static_cast<uint16_t *>(result.index.contents());
  for (uint64_t value = 0; value < pages * pageBlocks * D; ++value) pooled[value] = bfloat16(noise(value, 1));
  uint64_t page = 0;
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    metal::MetalBuffer table = sharedBuffer<uint64_t>(backend, plan.pages[lane], "attention-sweep-index-table");
    auto *entries = static_cast<uint64_t *>(table.contents());
    for (uint32_t index = 0; index < plan.pages[lane]; ++index) entries[index] = result.index.gpuAddress() | page++;
    backend.setTableReach(table, std::span(&result.index, 1));
    result.tables.push_back(std::move(table));
    metal::MetalBuffer pending = sharedBuffer<uint16_t>(backend, BLOCK_INDEXER_PENDING * D, "attention-sweep-pending");
    std::memset(pending.contents(), 0, pending.sizeBytes());
    result.pending.push_back(std::move(pending));
    result.firstPositions.push_back(plan.histories[lane]);
  }
  // The blocks each lane's rows complete, each rotated to its first token.
  result.laneRecords = rows / kQsaBlockTokens + 1;
  result.records =
      sharedBuffer<BlockIndexerBlock>(backend, uint64_t{lanes} * result.laneRecords, "attention-sweep-blocks");
  auto *records = static_cast<BlockIndexerBlock *>(result.records.contents());
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    uint32_t count = 0;
    for (uint32_t last = plan.histories[lane]; last < plan.histories[lane] + rows; ++last)
      if (last % kQsaBlockTokens == kQsaBlockTokens - 1) {
        const uint32_t first = last + 1 - kQsaBlockTokens;
        records[lane * result.laneRecords + count++] = {first, {first, first, first}};
      }
    result.counts.push_back(count);
  }
  // A lane's rows' query heads: the lane's own direction and a third as much
  // of the row's.
  result.query = sharedBuffer<float>(backend, uint64_t{laneRows} * H * D, "attention-sweep-indexer-query");
  auto *query = static_cast<float *>(result.query.contents());
  for (uint32_t row = 0; row < laneRows; ++row)
    for (uint32_t value = 0; value < H * D; ++value)
      query[uint64_t{row} * H * D + value] =
          noise(uint64_t{row / rows} * H * D + value, 2) + noise(uint64_t{row} * H * D + value, 3) / 3;
  result.key = sharedBuffer<float>(backend, uint64_t{laneRows} * D, "attention-sweep-indexer-key");
  for (uint64_t value = 0; value < uint64_t{laneRows} * D; ++value)
    static_cast<float *>(result.key.contents())[value] = noise(value, 4);
  result.norm = sharedBuffer<float>(backend, D, "attention-sweep-indexer-norm");
  std::fill_n(static_cast<float *>(result.norm.contents()), D, 1.0f);
  result.inverseFrequencies = sharedBuffer<float>(backend, SPLASH_TARGET_ROPE_PAIRS, "attention-sweep-frequencies");
  auto *frequencies = static_cast<float *>(result.inverseFrequencies.contents());
  for (uint32_t pair = 0; pair < SPLASH_TARGET_ROPE_PAIRS; ++pair)
    frequencies[pair] = std::pow(10'000'000.0f, -float(pair) / SPLASH_TARGET_ROPE_PAIRS);
  result.ropeCos = sharedBuffer<float>(backend, uint64_t{laneRows} * SPLASH_TARGET_ROPE_PAIRS, "attention-sweep-cos");
  result.ropeSin = sharedBuffer<float>(backend, uint64_t{laneRows} * SPLASH_TARGET_ROPE_PAIRS, "attention-sweep-sin");
  for (uint32_t row = 0; row < laneRows; ++row)
    for (uint32_t pair = 0; pair < SPLASH_TARGET_ROPE_PAIRS; ++pair) {
      const float angle = float(plan.histories[row / rows] + row % rows) * frequencies[pair];
      static_cast<float *>(result.ropeCos.contents())[row * SPLASH_TARGET_ROPE_PAIRS + pair] = std::cos(angle);
      static_cast<float *>(result.ropeSin.contents())[row * SPLASH_TARGET_ROPE_PAIRS + pair] = std::sin(angle);
    }
  result.queries = sharedBuffer<uint16_t>(backend, uint64_t{laneRows} * H * D, "attention-sweep-indexer-queries");
  result.keys = sharedBuffer<uint16_t>(backend, uint64_t{laneRows} * D, "attention-sweep-indexer-keys");
  result.scoreRows = prefill ? 256 : laneRows;
  result.scores = backend.allocateBuffer(uint64_t{result.scoreRows} * stride * sizeof(float),
                                         metal::BufferStorage::Private, "attention-sweep-scores");
  result.laneRows = sharedBuffer<ops::LaneRows>(backend, lanes, "attention-sweep-lane-rows");
  for (uint32_t lane = 0; lane < lanes; ++lane)
    static_cast<ops::LaneRows *>(result.laneRows.contents())[lane] = {lane * rows, rows};
  if (prefill) return result;
  result.tree = sharedBuffer<ops::TreeRow>(backend, laneRows, "attention-sweep-tree-rows");
  for (uint32_t row = 0; row < laneRows; ++row)
    static_cast<ops::TreeRow *>(result.tree.contents())[row] = test::chainRow(row % rows);
  result.blockKeys = backend.allocateBuffer(uint64_t{laneRows} * D * 2, metal::BufferStorage::Private,
                                            "attention-sweep-block-keys");
  result.rowMasks = backend.allocateBuffer(uint64_t{laneRows} * 4, metal::BufferStorage::Private,
                                           "attention-sweep-row-masks");
  return result;
}

// A case's QSA bitmaps (qsaBitmaps, or the indexer's) and the block lists its
// tiles attend through, one per part of each lane's tiles; with --located,
// the block cache that its lists' locations name.
struct QsaBlocks final {
  metal::MetalBuffer bitmaps;
  uint32_t words = 0;
  AttentionBlocks blocks;
  uint32_t lists = 0;
  std::optional<QsaIndexer> indexer;
  std::optional<HostKvExtents> cache;
};

// Located lists are read back to place their blocks (locate).
QsaBlocks qsaBlocks(metal::MetalBackend &backend, const AttentionFixturePlan &plan, bool prefill,
                    const std::vector<uint32_t> &bitmaps, uint32_t words, bool indexer, bool located) {
  QsaBlocks result;
  if (!words) return result;
  result.lists = plan.lanes * kv::attentionLists(plan.rows);
  const uint32_t stride = kv::attentionListStride(kQsaTopBlocks);
  result.bitmaps = sharedBuffer<uint32_t>(backend, uint64_t{plan.lanes} * plan.rows * words, "attention-sweep-qsa");
  std::ranges::copy(bitmaps, static_cast<uint32_t *>(result.bitmaps.contents()));
  result.words = words;
  result.blocks = {backend.allocateBuffer(uint64_t{result.lists} * stride * sizeof(uint32_t),
                                          located ? metal::BufferStorage::Shared : metal::BufferStorage::Private,
                                          "attention-sweep-lists"),
                   sharedBuffer<uint32_t>(backend, result.lists, "attention-sweep-counts"), stride, 0};
  if (indexer) result.indexer = qsaIndexer(backend, plan, prefill, words * 32);
  return result;
}

// --located: each listed block of the lanes' complete pages moves from the
// fixture's pool to a block cache of the pool's layout and extents, at a
// shuffled place (moveBlock), where the attention reads it through its
// location; a block of the page its rows write stays SPLASH_ATTENTION_PAGED.
// A block that more than one of a lane's lists holds (its tiles' parts) moves
// once and every such list reads it there, as the hot block cache places a
// block once a resolve (model::KvBlockCache::resolve): a second move would
// copy the complement the first left in the pool.
// The lists are those the case's graph made last, which it makes again alike.
void locate(metal::MetalBackend &backend, AttentionFixture &fixture, QsaBlocks &qsa) {
  constexpr uint32_t pageBlocks = kv::kPageTokens / kQsaBlockTokens;
  const AttentionFixturePlan &plan = fixture.plan();
  const uint32_t stride = qsa.blocks.stride, extentPages = plan.geometry.extentPages;
  const uint32_t laneLists = kv::attentionLists(plan.rows);
  const auto *lists = static_cast<const uint32_t *>(qsa.blocks.lists.contents());
  const auto *counts = static_cast<const uint32_t *>(qsa.blocks.counts.contents());
  const uint32_t pages = (std::accumulate(counts, counts + qsa.lists, 0U) + pageBlocks - 1) / pageBlocks;
  qsa.cache.emplace(backend, plan.poolLayout(), extentPages, (pages + extentPages - 1) / extentPages);
  std::vector<uint32_t> cachePages(qsa.cache->pageCount()), slots(qsa.cache->pageCount() * pageBlocks);
  std::iota(cachePages.begin(), cachePages.end(), 0U);
  std::iota(slots.begin(), slots.end(), 0U);
  std::shuffle(slots.begin(), slots.end(), std::mt19937(1));
  qsa.blocks.locationPages = sharedBuffer<SplashKvPage>(backend, cachePages.size(), "attention-sweep-cache-pages");
  qsa.cache->writeTable(cachePages, qsa.blocks.locationPages);
  qsa.blocks.locations = sharedBuffer<uint32_t>(backend, uint64_t{qsa.lists} * stride, "attention-sweep-locations");
  auto *locations = static_cast<uint32_t *>(qsa.blocks.locations.contents());
  uint32_t placed = 0;
  // Each moved block's location, by lane and block.
  std::map<std::pair<uint32_t, uint32_t>, uint32_t> moved;
  for (uint32_t list = 0; list < qsa.lists; ++list)
    for (uint32_t entry = 0, lane = list / laneLists; entry < counts[list]; ++entry) {
      const uint32_t block = lists[uint64_t{list} * stride + entry] >> SPLASH_ATTENTION_BLOCK_ROW_BITS;
      uint32_t &location = locations[uint64_t{list} * stride + entry];
      if ((block / pageBlocks + 1) * kv::kPageTokens > plan.histories[lane]) {
        location = SPLASH_ATTENTION_PAGED;
        continue;
      }
      const auto [place, first] = moved.try_emplace({lane, block}, 0U);
      if (first) {
        place->second = slots[placed++];
        moveBlock(plan.poolLayout(), plan.geometry.layer, fixture.pool(), fixture.page(lane, block * kQsaBlockTokens),
                  block % pageBlocks, *qsa.cache, place->second / pageBlocks, place->second % pageBlocks);
      }
      location = place->second;
    }
}

// The mean entries of a case's lists, as its last run left them.
double listEntries(const QsaBlocks &qsa) {
  if (!qsa.words) return 0.0;
  const auto *counts = static_cast<const uint32_t *>(qsa.blocks.counts.contents());
  return std::accumulate(counts, counts + qsa.lists, 0.0) / qsa.lists;
}

// The store and attention graph the runtime encodes for a case, after its
// block lists when it has QSA bitmaps, and the indexer that selects them
// with --qsa indexer, or after the device's list of a decode step's splits,
// which a step of many layers takes once.
metal::CommandGraph caseGraph(const AttentionFixture &fixture, const QsaBlocks &qsa, const ExecutionPlans &plans,
                              StepKind step) {
  const AttentionFixturePlan &plan = fixture.plan();
  metal::CommandGraph graph;
  if (const QsaIndexer *indexer = qsa.indexer ? &*qsa.indexer : nullptr) {
    if (indexer->tree) {
      const ops::IndexerTreeRows rows{indexer->laneRows,
                                      indexer->tree,
                                      plan.lanes * plan.rows,
                                      plan.rows,
                                      indexer->firstPositions,
                                      {ops::laneTable({indexer->tables}), 0},
                                      kQsaTopBlocks,
                                      qsa.words,
                                      qsa.words * 32};
      BlockIndexer::addTreeProjectPool(graph, indexer->query, indexer->key, {indexer->norm, true}, indexer->ropeCos,
                                       indexer->ropeSin, indexer->queries,
                                       {indexer->records, indexer->counts, indexer->laneRecords, indexer->keys,
                                        ops::laneTable({indexer->pending}), 0},
                                       indexer->blockKeys, {indexer->norm, true}, indexer->inverseFrequencies, 1.0F,
                                       rows);
      BlockIndexer::addTreeSelect(graph, indexer->queries, indexer->blockKeys, indexer->scores, qsa.bitmaps,
                                  indexer->rowMasks, rows);
    } else {
      BlockIndexer::addProject(graph, indexer->query, indexer->key, {indexer->norm, true}, indexer->ropeCos,
                               indexer->ropeSin, indexer->queries, indexer->keys, indexer->laneRows,
                               {plan.lanes, plan.lanes * plan.rows, plan.rows});
      const ops::IndexerSequence sequence{plan.rows, indexer->firstPositions[0], indexer->tables[0], 0,
                                          kQsaTopBlocks, qsa.words, qsa.words * 32};
      BlockIndexer::addPool(graph, {indexer->records, indexer->counts[0], indexer->keys, indexer->pending[0]},
                            {indexer->norm, true}, indexer->inverseFrequencies, 1.0F, sequence);
      BlockIndexer::addSelect(graph, indexer->queries, indexer->scores, indexer->scoreRows, qsa.bitmaps, sequence);
    }
  }
  if (qsa.words) {
    std::vector<BlockListRows> sequences;
    for (uint32_t lane = 0; lane < plan.lanes; ++lane)
      sequences.push_back({lane, plan.rows, plan.histories[lane], lane * kv::attentionLists(plan.rows)});
    PagedAttention::addBlockLists(graph, qsa.bitmaps, qsa.words, sequences, fixture.rows(), qsa.blocks);
  }
  const ops::AttentionPlan attention = fixture.attentionPlan(plans, step);
  fixture.addStepSplits(graph, attention);
  fixture.addGraph(graph, attention, qsa.blocks);
  return graph;
}

// Both cache payloads of every lane's history and rows, including any
// scales: what the page loop reads, of which a sparse selection reads
// its blocks only.
uint64_t historyBytes(const AttentionFixturePlan &plan) {
  uint64_t tokens = 0;
  for (uint32_t lane = 0; lane < plan.lanes; ++lane)
    tokens += uint64_t{plan.histories[lane]} + plan.rows;
  return tokens * (plan.layout().bytesPerLayerPage() / kv::kPageTokens);
}

std::span<const uint8_t> outputBytes(const AttentionFixture &fixture) {
  const metal::MetalBuffer output = fixture.buffer(AttentionFixture::Tensor::Output);
  return {static_cast<const uint8_t *>(output.contents()), output.sizeBytes()};
}

// FNV-1a of an attention output.
uint64_t outputDigest(std::span<const uint8_t> bytes) {
  uint64_t digest = 0xcbf29ce484222325ULL;
  for (const uint8_t byte : bytes)
    digest = (digest ^ byte) * 0x100000001b3ULL;
  return digest;
}
uint64_t outputDigest(const AttentionFixture &fixture) { return outputDigest(outputBytes(fixture)); }

// What Inkling-2-Mini's relative attention reads besides the fixture's
// pages: its rows' projection rows (queries, gates, relative states, sinks)
// and convolved K/V rows, the layer's weights, the prepare's staging, the
// workspace and counters, and the rows it writes.
struct RelativeCase final {
  RelativeAttentionRows rows;
  RelativeAttentionWeights weights;
  RelativeAttentionWorkspace workspace;
  metal::MetalBuffer output;
  metal::CommandGraph graph;

  [[nodiscard]] std::span<const uint8_t> outputBytes() const {
    return {static_cast<const uint8_t *>(output.contents()), output.sizeBytes()};
  }
};

template <class T> T *contents(const metal::MetalBuffer &buffer) { return static_cast<T *>(buffer.contents()); }

// bf16 values of `count` elements of a buffer under `seed`, times `scale`.
void fillNoise(const metal::MetalBuffer &buffer, uint64_t count, uint32_t seed, float scale) {
  for (uint64_t index = 0; index < count; ++index) contents<uint16_t>(buffer)[index] = bfloat16(scale * noise(index, seed));
}

// A relative attention case over a fixture's pages, planned and encoded as
// Inkling2LoopTarget plans and encodes a layer: a prompt chunk's store and
// attention over the runtime's sequence workspace, or a decode step's
// attention over its lanes' workspace.
RelativeCase relativeCase(metal::MetalBackend &backend, const AttentionFixture &fixture, bool prefill,
                          RelativeAttentionVariant variant, const ExecutionPlans &plans) {
  const AttentionFixturePlan &plan = fixture.plan();
  const kv::Layout layout = plan.layout();
  const uint64_t rows = uint64_t{plan.lanes} * plan.rows;
  const uint64_t kvElements = rows * RelativeAttention::kKvHeads * RelativeAttention::kHeadDimension;
  const auto chunks = fixture.sequences();
  const std::span<const kv::ChunkedPrefillParams> sequences = std::span(chunks).first(plan.lanes);
  RelativeCase result;
  result.rows = {sharedBuffer<uint16_t>(backend, rows * RelativeAttention::kProjectionStride, "inkling-projection"),
                 sharedBuffer<uint16_t>(backend, kvElements, "inkling-keys"),
                 sharedBuffer<uint16_t>(backend, kvElements, "inkling-values")};
  // Queries, gates and relative states of unit scale, sinks at zero, the
  // padding columns zero.
  std::memset(result.rows.projection.contents(), 0, result.rows.projection.sizeBytes());
  for (uint64_t row = 0; row < rows; ++row)
    for (uint64_t column = 0; column < RelativeAttention::kProjectionWidth - RelativeAttention::kQueryHeads; ++column)
      contents<uint16_t>(result.rows.projection)[row * RelativeAttention::kProjectionStride + column] =
          bfloat16(noise(row * RelativeAttention::kProjectionWidth + column, 5));
  fillNoise(result.rows.keys, kvElements, 6, 1.0f);
  fillNoise(result.rows.values, kvElements, 7, 1.0f);
  constexpr uint32_t states = SPLASH_RELATIVE_ATTENTION_STATES;
  result.weights = {sharedBuffer<float>(backend, RelativeAttention::kQueryHeads * RelativeAttention::kHeadDimension,
                                        "inkling-query-scale"),
                    sharedBuffer<float>(backend, RelativeAttention::kQueryHeads * states, "inkling-relative-scale"),
                    {sharedBuffer<uint16_t>(backend, RelativeAttention::kBiasTableValues, "inkling-bias"), false}};
  std::fill_n(contents<float>(result.weights.queryScale), RelativeAttention::kQueryHeads * RelativeAttention::kHeadDimension,
              1.0f);
  std::fill_n(contents<float>(result.weights.relativeScale), RelativeAttention::kQueryHeads * states, 1.0f);
  // A bias of bf16 values, as Inkling-2-Mini's are.
  std::vector<float> bias(uint64_t{SPLASH_RELATIVE_ATTENTION_EXTENT} * states);
  for (uint32_t index = 0; index < bias.size(); ++index)
    bias[index] = std::bit_cast<float>(uint32_t{bfloat16(0.5f * noise(index, 8))} << 16);
  result.weights.bias.low = RelativeAttention::writeBiasTable(
      bias, {contents<uint16_t>(result.weights.bias.table), RelativeAttention::kBiasTableValues});
  result.output = sharedBuffer<uint16_t>(
      backend, rows * RelativeAttention::kQueryHeads * RelativeAttention::kHeadDimension, "inkling-output");
  const AttentionWorkspace capacity = prefill ? RelativeAttention::sequenceWorkspace(layout)
                                              : RelativeAttention::stepWorkspace(layout, plan.lanes);
  const RelativeAttentionPlan attention =
      RelativeAttention::plan(sequences, layout, plans.calibration().attention, Int8Activations::On, capacity, variant,
                              prefill ? StepKind::Prefill : StepKind::Decode);
  const AttentionWorkspace workspace = attention.workspace();
  result.workspace = {backend.allocateBuffer(workspace.partialsBytes, metal::BufferStorage::Private, "inkling-partials"),
                      backend.allocateBuffer(workspace.statisticsBytes, metal::BufferStorage::Private,
                                             "inkling-statistics"),
                      sharedBuffer<uint32_t>(backend, RelativeAttention::kCountersBytes / sizeof(uint32_t),
                                             "inkling-counters")};
  std::memset(result.workspace.counters.contents(), 0, result.workspace.counters.sizeBytes());
  const SplashKvLayer layer = fixture.pool().layer(plan.geometry.layer);
  const std::vector<AttentionHistory> histories(plan.lanes, {layer});
  if (attention.storesApart())
    RelativeAttention::addStore(result.graph, result.rows, layer, fixture.pageTables(), sequences, fixture.rows(), layout);
  (void)RelativeAttention::addAttention(result.graph, attention, result.rows, result.weights, result.workspace,
                                        sequences, fixture.pageTables(), histories, fixture.rows(),
                                        {result.rows.projection, result.output});
  return result;
}

struct Case final {
  double fusedMilliseconds = 0.0;
  std::map<std::string, double> pipelineMilliseconds;
  uint64_t kvBytes = 0;
  uint64_t outputDigest = 0;
  double listEntries = 0.0;
  // Each lane's splits a tile, or a part of one (paged attention's alone).
  std::vector<uint32_t> splits;
};

double median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  return values[values.size() / 2];
}

// warmupSeconds of GPU time on every variant come first: the first case of
// a run also brings an idle GPU up to its clocks. A located case (a verify
// with lists) runs on the lists alone first, then moves its blocks (locate)
// and must give the same output reading them through their locations.
std::vector<Case> measure(std::span<metal::MetalBackend *> backends,
                          const AttentionFixturePlan &plan, bool prefill, uint32_t repeat,
                          double warmupSeconds, const std::string &qsa, bool located, const ExecutionPlans &plans,
                          std::optional<RelativeAttentionVariant> relative = std::nullopt) {
  std::vector<std::unique_ptr<AttentionFixture>> fixtures;
  std::vector<QsaBlocks> blocks;
  std::vector<metal::CommandGraph> graphs;
  std::vector<RelativeCase> relatives;
  std::vector<std::vector<std::byte>> stagedQueries(backends.size());
  // An INT8-query graph consumes its input staging. Restore it outside GPU
  // timing before every replay, including per-pipeline measurements.
  const auto restoreQueries = [&](size_t i) {
    if (!stagedQueries[i].empty())
      std::memcpy(fixtures[i]->buffer(AttentionFixturePlan::Tensor::Queries).contents(),
                  stagedQueries[i].data(), stagedQueries[i].size());
  };
  // A relative case's output is its own rows, a paged one's the fixture's.
  const auto output = [&](size_t i) { return relative ? relatives[i].outputBytes() : outputBytes(*fixtures[i]); };
  std::vector<Case> results(backends.size());
  const StepKind step = prefill ? StepKind::Prefill : StepKind::Decode;
  // The indexer writes its own bitmaps.
  const uint32_t words = qsa.empty() ? 0 : qsaWords(plan);
  const std::vector<uint32_t> bitmaps =
      qsa.empty() || qsa == "indexer" ? std::vector<uint32_t>{} : qsaBitmaps(plan, qsa);
  for (size_t i = 0; i < backends.size(); ++i) {
    fixtures.push_back(
        std::make_unique<AttentionFixture>(*backends[i], plan, "attention-sweep-fixture"));
    fixtures.back()->fill();
    if (!relative && fixtures.back()->attentionPlan(plans, step).int8Queries()) {
      const auto queries = fixtures.back()->buffer(AttentionFixturePlan::Tensor::Queries);
      const auto *begin = static_cast<const std::byte *>(queries.contents());
      stagedQueries[i].assign(begin, begin + queries.sizeBytes());
    }
    blocks.push_back(qsaBlocks(*backends[i], plan, prefill, bitmaps, words, qsa == "indexer", located));
    if (relative) {
      relatives.push_back(relativeCase(*backends[i], *fixtures.back(), prefill, *relative, plans));
      graphs.push_back(std::move(relatives.back().graph));
    } else {
      graphs.push_back(caseGraph(*fixtures.back(), blocks.back(), plans, step));
    }
    if (located) {
      restoreQueries(i);
      (void)backends[i]->submitCommandAsync(graphs.back().dispatches()).wait();
      const uint64_t paged = outputDigest(*fixtures.back());
      locate(*backends[i], *fixtures.back(), blocks.back());
      graphs.back() = caseGraph(*fixtures.back(), blocks.back(), plans, step);
      restoreQueries(i);
      (void)backends[i]->submitCommandAsync(graphs.back().dispatches()).wait();
      if (outputDigest(*fixtures.back()) != paged)
        throw std::runtime_error("the located verify split changed attention output bits");
    }
    results[i].kvBytes = historyBytes(plan);
    restoreQueries(i);
    (void)backends[i]->submitCommandAsync(graphs.back().dispatches()).wait();
    results[i].outputDigest = outputDigest(output(i));
  }
  // Warm every variant, then alternate order to limit clock/thermal drift.
  double warmup = 0.0;
  while (warmup < warmupSeconds)
    for (size_t i = 0; i < backends.size(); ++i) {
      restoreQueries(i);
      warmup += backends[i]->submitCommandAsync(graphs[i].dispatches()).wait().gpuSeconds;
    }
  for (size_t i = 1; i < fixtures.size(); ++i)
    if (!std::ranges::equal(output(0), output(i)))
      throw std::runtime_error("comparison metallib changed attention output bits");
  for (size_t i = 0; i < fixtures.size(); ++i) {
    if (outputDigest(output(i)) != results[i].outputDigest)
      throw std::runtime_error("attention warmup replay changed output bits");
    results[i].listEntries = listEntries(blocks[i]);
    if (!relative) results[i].splits = fixtures[i]->laneSplits(fixtures[i]->attentionPlan(plans, step));
  }
  std::vector<std::vector<double>> fused(backends.size());
  std::vector<std::map<std::string, std::vector<double>>> perPipeline(backends.size());
  for (uint32_t round = 0; round < repeat; ++round)
    for (size_t offset = 0; offset < backends.size(); ++offset) {
      const size_t i = (round + offset) % backends.size();
      restoreQueries(i);
      fused[i].push_back(backends[i]->submitCommandAsync(graphs[i].dispatches()).wait().gpuSeconds * 1000.0);
    }
  // Hash once per phase, outside the timing loops: hashing a large output
  // between samples would leave the GPU idle and change its clock behavior.
  for (size_t i = 0; i < backends.size(); ++i)
    if (outputDigest(output(i)) != results[i].outputDigest)
      throw std::runtime_error("attention graph replay changed output bits");
  for (uint64_t round = 0; round <= repeat; ++round)
    for (size_t offset = 0; offset < backends.size(); ++offset) {
      const size_t i = (round + offset) % backends.size();
      restoreQueries(i);
      const auto run =
          benchmark::replayDispatches(*backends[i], graphs[i].dispatches());
      if (round)
        for (const auto &[name, seconds] : run)
          perPipeline[i][name].push_back(seconds * 1000.0);
    }
  for (size_t i = 0; i < backends.size(); ++i) {
    if (outputDigest(output(i)) != results[i].outputDigest)
      throw std::runtime_error("attention dispatch replay changed output bits");
    results[i].fusedMilliseconds = median(fused[i]);
    for (auto &[name, samples] : perPipeline[i])
      results[i].pipelineMilliseconds[name] = median(samples);
  }
  return results;
}

uint32_t parseCount(std::string_view text, uint32_t minimum, uint32_t maximum,
                    std::string_view option) {
  uint32_t value = 0;
  const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
  if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() ||
      value < minimum || value > maximum)
    throw std::invalid_argument(std::string(option) + " requires integers from " +
                                std::to_string(minimum) + " to " + std::to_string(maximum));
  return value;
}

std::vector<uint32_t> parseList(const std::string &text, uint32_t minimum,
                                uint32_t maximum, std::string_view option) {
  std::vector<uint32_t> values;
  size_t start = 0;
  while (start <= text.size()) {
    const size_t comma = text.find(',', start);
    const std::string item = text.substr(start, comma == std::string::npos ? std::string::npos
                                                                            : comma - start);
    values.push_back(parseCount(item, minimum, maximum, option));
    if (comma == std::string::npos) break;
    start = comma + 1;
  }
  return values;
}

std::string hex(uint64_t value) {
  std::ostringstream out;
  out << std::hex << std::setw(16) << std::setfill('0') << value;
  return out.str();
}

std::string json(const Case &item, const std::string &shape, uint32_t history,
                 const std::string &kind, uint32_t lanes, uint32_t rows, size_t variant,
                 const std::string &qsa, bool located) {
  std::string splits;
  for (const uint32_t lane : item.splits) splits += (splits.empty() ? "" : ",") + std::to_string(lane);
  std::string out = "{\"variant\":" + std::to_string(variant) + ",\"shape\":\"" + shape + "\",\"qsa\":\"" + qsa +
                    "\",\"located\":" + (located ? "true" : "false") +
                    ",\"history\":" + std::to_string(history) +
                    ",\"kind\":\"" + kind + "\",\"lanes\":" + std::to_string(lanes) +
                    ",\"rows\":" + std::to_string(rows) +
                    ",\"fused_ms\":" + std::to_string(item.fusedMilliseconds) +
                    ",\"kv_bytes\":" + std::to_string(item.kvBytes) +
                    ",\"list_entries\":" + std::to_string(item.listEntries) + ",\"splits\":[" + splits + "]" +
                    ",\"output_digest\":\"" + hex(item.outputDigest) + "\",\"pipelines\":{";
  bool first = true;
  for (const auto &[name, milliseconds] : item.pipelineMilliseconds) {
    out += (first ? "" : ",") + std::string("\"") + name + "\":" + std::to_string(milliseconds);
    first = false;
  }
  return out + "}}";
}

} // namespace

int main(int argc, const char *argv[]) {
  try {
    if (argc < 2) {
      std::cerr << "usage: attention-sweep METALLIB [--histories LIST] [--rows LIST] "
                   "[--shapes 27b,35b,122b,fn,q4,flint-window,flint-full,inkling-window,inkling-full,muse-full] "
                   "[--lanes LIST] [--verify-rows LIST] [--lane-rows LIST] [--repeat N] [--phases both|verify|prefill] "
                   "[--compare-metallib PATH] [--kv-format int8|bf16|nvfp4|q4_gs32_zpf16] "
                   "[--extent-pages N] [--qsa shared|independent|overlapping|pages|indexer] "
                   "[--located]\n";
      return 64;
    }
    std::vector<uint32_t> histories{0, 2048, 8192, 16384, 32768, 65536, 131072};
    std::vector<uint32_t> lanes{1, 4};
    std::vector<uint32_t> prefillRows{kPrefillRows}, verifyRows{kVerifyRows}, laneRows;
    std::vector<std::string> shapes{"27b", "35b"};
    uint32_t repeat = 5;
    // Zero: the largest extent the memory plan picks for the model's K/V
    // pages (Flash-Next's without its index regions, which no case reads).
    uint32_t extentPages = 0;
    kv::Format format = kv::Format::Int8;
    std::string comparisonLibrary, phases = "both", qsa;
    bool located = false;
    for (int index = 2; index < argc; ++index) {
      const std::string option(argv[index]);
      if (option == "--located") {
        located = true;
        continue;
      }
      if (index + 1 >= argc)
        throw std::invalid_argument(option + " requires a value");
      const std::string value(argv[++index]);
      if (option == "--histories")
        histories = parseList(value, 0, kv::kMaximumPhysicalTokens - kPrefillRows, option);
      else if (option == "--lanes")
        lanes = parseList(value, 1, kMaximumLanes, option);
      else if (option == "--rows")
        prefillRows = parseList(value, 1, kPrefillRows, option);
      else if (option == "--verify-rows")
        verifyRows = parseList(value, 1, SPLASH_TARGET_VERIFY_ROWS, option);
      else if (option == "--lane-rows")
        laneRows = parseList(value, 1, SPLASH_TARGET_VERIFY_ROWS, option);
      else if (option == "--repeat")
        repeat = parseCount(value, 1, std::numeric_limits<uint32_t>::max(), option);
      else if (option == "--extent-pages")
        extentPages = parseCount(value, 1, SPLASH_KV_PAGE_INDEX_MASK, option);
      else if (option == "--kv-format") {
        const std::optional<kv::Format> parsed = kv::parseFormat(value);
        if (!parsed) throw std::invalid_argument("--kv-format takes " + kv::formatChoices());
        format = *parsed;
      }
      else if (option == "--compare-metallib") comparisonLibrary = value;
      else if (option == "--qsa") {
        qsa = value;
        if (qsa != "shared" && qsa != "independent" && qsa != "overlapping" && qsa != "pages" && qsa != "indexer")
          throw std::invalid_argument("--qsa takes shared, independent, overlapping, pages or indexer");
      }
      else if (option == "--phases") {
        phases = value;
        if (phases != "both" && phases != "verify" && phases != "prefill")
          throw std::invalid_argument("--phases takes both, verify or prefill");
      }
      else if (option == "--shapes") {
        shapes.clear();
        size_t start = 0;
        while (start <= value.size()) {
          const size_t comma = value.find(',', start);
          const std::string shape =
              value.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
          if (shape != "27b" && shape != "35b" && shape != "122b" && !isSparse(shape) && !isFlint(shape) &&
              !isInkling(shape) && shape != "muse-full")
            throw std::invalid_argument(
                "--shapes takes 27b, 35b, 122b, fn, q4, flint-window, flint-full, inkling-window, inkling-full or muse-full");
          shapes.push_back(shape);
          if (comma == std::string::npos) break;
          start = comma + 1;
        }
      } else throw std::invalid_argument("unknown option " + option);
    }
    if (!qsa.empty() && std::ranges::none_of(shapes, isSparse))
      throw std::invalid_argument("--qsa needs --shapes with fn or q4");
    if (located && qsa.empty())
      throw std::invalid_argument("--located needs --qsa");
    // The indexer's rows and relative attention's are their cases' own.
    if (!laneRows.empty() && (!qsa.empty() || std::ranges::any_of(shapes, isInkling)))
      throw std::invalid_argument("--lane-rows takes neither --qsa nor an inkling shape");
    for (const std::string &shape : shapes) {
      const kv::Layout layout = test::attentionLayout(shapeOf(shape, format));
      if (!layout.valid() || (format == kv::Format::Q4 && shape != "muse-full") ||
          (format == kv::Format::Nvfp4 && shape != "q4"))
        throw std::invalid_argument(shape + " does not take --kv-format " + std::string(kv::formatName(format)));
      if (extentPages % layout.extentAlignmentPages())
        throw std::invalid_argument("--extent-pages " + std::to_string(extentPages) +
                                    " does not hold whole alignment units of " + shape +
                                    " " + std::string(kv::formatName(format)));
    }
    metal::MetalBackend backend(argv[1]);
    std::unique_ptr<metal::MetalBackend> comparison;
    std::vector<metal::MetalBackend *> backends{&backend};
    if (!comparisonLibrary.empty()) {
      comparison = std::make_unique<metal::MetalBackend>(comparisonLibrary);
      backends.push_back(comparison.get());
    }
    std::cerr << "device " << backend.capabilities().deviceName << ", one attention layer, "
              << "Page32 " << kv::formatName(format) << " KV, median of " << repeat << " fused graphs (ms)\n";
    double warmupSeconds = 1.5;
    std::cout << "{\"device\":\"" << backend.capabilities().deviceName << "\",\"kv_format\":\"" << kv::formatName(format) << "\",\"cases\":[";
    bool firstCase = true;
    for (const std::string &shape : shapes) {
      const AttentionShape geometry = shapeOf(shape, format);
      const std::string name = modelName(shape);
      const ExecutionPlans plans(backend.capabilities(), shape == "muse-full" ? Int8Activations::Off : Int8Activations::On);
      const uint32_t shapeExtentPages =
          extentPages ? extentPages : test::attentionLayout(geometry, modelLayers(shape)).maximumExtentPages();
      // Only the sparse shapes' kernels attend through lists.
      const std::string shapeQsa = isSparse(shape) ? qsa : std::string();
      std::cerr << "\n" << name << "  (" << geometry.queryHeads << " query heads, "
                << geometry.kvHeads << " KV heads, d=" << geometry.headDimension
                << ", extents of " << shapeExtentPages << " pages"
                << (shapeQsa.empty() ? "" : ", QSA " + shapeQsa) << ")\n";
      for (uint32_t history : histories) {
        auto report = [&](bool prefill, uint32_t lane, uint32_t rows) {
          // Only a verify with lists reads its blocks through locations.
          const bool caseLocated = located && !prefill && !shapeQsa.empty();
          const auto cases =
              measure(backends, casePlan(geometry, prefill, lane, history, shapeExtentPages, rows, laneRows, plans, isInkling(shape)),
                      prefill, repeat, warmupSeconds, shapeQsa, caseLocated, plans,
                      isInkling(shape) ? std::optional(relativeVariant(shape)) : std::nullopt);
          warmupSeconds = 0.1;
          for (size_t i = 0; i < cases.size(); ++i) {
            std::cout << (firstCase ? "" : ",")
                      << json(cases[i], name, history, prefill ? "prefill" : "verify", lane, rows, i,
                              shapeQsa, caseLocated);
            firstCase = false;
            std::cerr << history << " " << (prefill ? "prefill" : "verify")
                      << " lanes=" << lane << " rows=" << rows << " variant=" << i << " fused="
                      << cases[i].fusedMilliseconds << " ms digest="
                      << hex(cases[i].outputDigest);
            if (cases[i].listEntries) std::cerr << " list_entries=" << cases[i].listEntries;
            if (caseLocated) std::cerr << " located";
            std::cerr << "\n";
          }
        };
        if (phases != "verify") for (uint32_t rows : prefillRows) report(true, 1, rows);
        if (phases != "prefill")
          for (uint32_t lane : lanes)
            for (uint32_t rows : verifyRows) report(false, lane, rows);
      }
    }
    std::cout << "]}\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "attention-sweep: " << error.what() << '\n';
    return 70;
  }
}
