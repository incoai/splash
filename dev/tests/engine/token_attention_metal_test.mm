#include "HostKvExtents.hpp"
#include "LinearInputReference.hpp"
#include "LinearNumerics.hpp"
#include "TestBuffers.hpp"
#include "TestChecks.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "ops/TokenAttention.hpp"
#include "ops/TokenIndexer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

// The token index and the attention over its lists, through the production encoders against fp64.

namespace {

using namespace splash;
using test::HostKvExtents;
using test::bf16ToFloat;
using test::floatToBf16;
using test::require;
using test::ulpBf16;

constexpr uint32_t kHeads = TOKEN_ATTENTION_QUERY_HEADS, kDimension = TOKEN_ATTENTION_HEAD_DIMENSION;
constexpr uint32_t kIndexHeads = TOKEN_INDEXER_HEADS, kIndexDimension = TOKEN_INDEXER_DIMENSION;
constexpr uint32_t kProjected = TOKEN_INDEXER_PROJECTED, kPageTokens = kv::kPageTokens;
constexpr uint32_t kLayers = 2, kLayer = 1, kHidden = 64;
constexpr ops::TokenAttentionShape kAttention{kHeads, 2048};
constexpr ops::TokenIndexerShape kIndexer{kHidden, kIndexHeads, 2048};

float unit(uint64_t seed) {
  seed += 0x9e3779b97f4a7c15ULL;
  seed = (seed ^ (seed >> 30)) * 0xbf58476d1ce4e5b9ULL;
  seed = (seed ^ (seed >> 27)) * 0x94d049bb133111ebULL;
  seed ^= seed >> 31;
  return float(seed >> 40) / float(1U << 23) - 1.0f;
}
float value(uint32_t kind, uint32_t lane, uint32_t token, uint32_t column) {
  return unit(((uint64_t{kind} * 8 + lane) * (1 << 21) + token) * 8192 + column);
}
// Any codes, or small ones for scores that are exact and tie, where Misleads with those of the sampled tokens far from
// the others'.
enum class Index : uint8_t { Any, Ties, Misleads };
int8_t indexCode(Index index, uint32_t kind, uint32_t lane, uint32_t token, uint32_t column) {
  return int8_t(std::lround((index == Index::Any ? 127.0f : 1.4f) * value(kind, lane, token, column)));
}
float indexScale(Index index, uint32_t lane, uint32_t token) {
  if (index == Index::Any) return 0.02f + 0.01f * value(3, lane, token, 0);
  const bool sampled = token % kPageTokens == token / kPageTokens * 0x9e3779b9U >> 27;
  return (0.5f + 0.5f * float(token % 3 == 1)) * (index == Index::Misleads && sampled ? 64.0f : 1.0f);
}

template <class T> T *contents(const metal::MetalBuffer &buffer) { return static_cast<T *>(buffer.contents()); }
metal::MetalBuffer filled(metal::MetalBackend &backend, uint64_t bytes, int byte = 0xff) {
  metal::MetalBuffer buffer = test::sharedBuffer(backend, bytes);
  std::memset(buffer.contents(), byte, bytes);
  return buffer;
}
void submit(metal::MetalBackend &backend, const metal::CommandGraph &graph) {
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
}

kv::Layout layoutOf(kv::Format format) {
  return {.attentionLayers = kLayers,
          .kvHeads = 1,
          .headDimension = kDimension,
          .format = format,
          .indexDimension = kIndexDimension,
          .valuesTokenMajor = true,
          .reads = kv::Reads::SelectedTokens,
          .indexTokens = 1};
}

// Each lane's tokens before its rows. A long history repeats kDistinct pages; the slots after it hold NaNs.
struct Lanes final {
  static constexpr uint32_t kDistinct = 400;
  kv::Layout layout;
  Index kind;
  std::vector<uint32_t> histories;
  HostKvExtents pool;
  std::vector<std::vector<uint32_t>> pages;
  ops::LaneTable tables, indexTables;

  [[nodiscard]] uint32_t page(uint32_t lane, uint32_t slot) const { return pages[lane][slot / kPageTokens]; }
  [[nodiscard]] ops::TokenIndex index() const { return {indexTables, uint32_t(pool.indexOffset(kLayer))}; }
  template <class T> [[nodiscard]] T *kv(uint32_t tensor, uint32_t lane, uint32_t slot) const {
    return pool.row<T>(kLayer, tensor, page(lane, slot), 0, slot % kPageTokens);
  }
  [[nodiscard]] int8_t *indexKey(uint32_t lane, uint32_t slot) const {
    return reinterpret_cast<int8_t *>(pool.indexSpans(page(lane, slot))[kLayer].data()) +
           slot % kPageTokens * kIndexDimension;
  }
  [[nodiscard]] float &keyScale(uint32_t lane, uint32_t slot) const {
    return reinterpret_cast<float *>(indexKey(lane, slot / kPageTokens * kPageTokens) +
                                     kPageTokens * kIndexDimension)[slot % kPageTokens];
  }
  [[nodiscard]] double stored(uint32_t tensor, uint32_t lane, uint32_t slot, uint32_t dimension) const {
    return layout.format == kv::Format::BFloat16
               ? double(bf16ToFloat(kv<uint16_t>(tensor, lane, slot)[dimension]))
               : double(kv<int8_t>(tensor, lane, slot)[dimension]) * *kv<float>(tensor + 1, lane, slot);
  }
};

Lanes makeLanes(metal::MetalBackend &backend, kv::Format format, Index kind, std::vector<uint32_t> histories,
                uint32_t rows) {
  const kv::Layout layout = layoutOf(format);
  std::vector<std::vector<uint32_t>> pages;
  uint32_t count = 0;
  for (const uint32_t history : histories) {
    const uint32_t shared = history / kPageTokens, all = kv::pagesOf(history + rows);
    const uint32_t distinct = std::min(shared, Lanes::kDistinct);
    pages.emplace_back(all);
    for (uint32_t page = 0; page < all; ++page)
      pages.back()[page] = count + (page < shared ? page % distinct : distinct + page - shared);
    count += distinct + all - shared;
  }
  // The fewest pages that align the index's plane, times three.
  const HostKvExtents::Geometry geometry{96, count / 96 + 2};
  const std::vector<uint32_t> ids = HostKvExtents::mixedPages(geometry, count, count);
  Lanes lanes{.layout = layout,
              .kind = kind,
              .histories = histories,
              .pool = HostKvExtents(backend, layout, geometry.extentPages, geometry.extents),
              .pages = {},
              .tables = {},
              .indexTables = {}};
  std::vector<metal::MetalBuffer> tables, indexTables;
  for (std::vector<uint32_t> &own : pages) {
    for (uint32_t &page : own) page = ids[page];
    tables.push_back(filled(backend, own.size() * sizeof(SplashKvPage)));
    indexTables.push_back(filled(backend, own.size() * sizeof(SplashKvPage)));
    lanes.pool.writeTable(own, tables.back());
    lanes.pool.writeIndexTable(own, indexTables.back().contents());
    lanes.pool.reachThrough(indexTables.back());
  }
  lanes.pages = std::move(pages);
  lanes.tables = ops::laneTable({tables});
  lanes.indexTables = ops::laneTable({indexTables});
  const bool quantized = format == kv::Format::Int8;
  for (uint32_t lane = 0; lane < histories.size(); ++lane)
    for (uint32_t slot = 0; slot < lanes.pages[lane].size() * kPageTokens; ++slot) {
      const bool held = slot < histories[lane];
      const uint32_t page = slot / kPageTokens;
      if (page >= Lanes::kDistinct && page < histories[lane] / kPageTokens) continue;
      for (uint32_t d = 0; d < kIndexDimension; ++d) lanes.indexKey(lane, slot)[d] = indexCode(kind, 0, lane, slot, d);
      lanes.keyScale(lane, slot) = held ? indexScale(kind, lane, slot) : std::nanf("");
      for (const uint32_t tensor : {SPLASH_KV_KEYS, SPLASH_KV_VALUES}) {
        for (uint32_t d = 0; d < kDimension; ++d) {
          const float real = value(1 + tensor, lane, slot, d);
          if (quantized) lanes.kv<int8_t>(tensor, lane, slot)[d] = int8_t(std::lround(127 * real));
          else lanes.kv<uint16_t>(tensor, lane, slot)[d] = held ? floatToBf16(2 * real) : 0x7fc0;
        }
        // Every ninth value is zero, and scales span three powers of ten.
        const float scale = tensor == SPLASH_KV_VALUES && slot % 9 == 4 ? 0.0f : 0.02f * std::pow(0.1f, slot % 4);
        if (quantized) *lanes.kv<float>(tensor + 1, lane, slot) = held ? scale : std::nanf("");
      }
    }
  return lanes;
}

// A step's rows, lane after lane; `parents` make each lane's a tree, none a prompt's chain.
struct Step final {
  uint32_t bound;
  std::vector<uint32_t> laneRows;
  std::vector<kv::ChunkedPrefillParams> sequences;
  ops::AttentionRows rows;
  ops::TokenIndexerRows index;
  metal::MetalBuffer packed, hidden, positions;

  [[nodiscard]] std::span<const uint32_t> list(uint32_t row) const {
    return {contents<uint32_t>(positions) + uint64_t{row} * kIndexer.selected, kIndexer.selected};
  }
  [[nodiscard]] float *weights(uint32_t row) const {
    return contents<float>(index.projected) + row * kProjected + kIndexDimension;
  }
  [[nodiscard]] int8_t *query(uint32_t row, uint32_t head) const {
    return reinterpret_cast<int8_t *>(contents<float>(index.projected) + row * kProjected) + head * kIndexDimension;
  }
  [[nodiscard]] uint32_t at(uint32_t lane, uint32_t row) const {
    return contents<SplashLaneRows>(rows.layout)[lane].first + row;
  }
  // The slots a row sees, in order.
  [[nodiscard]] std::vector<uint32_t> seen(const Lanes &lanes, uint32_t lane, uint32_t row) const {
    const uint32_t history = lanes.histories[lane];
    std::vector<uint32_t> slots(rows.tree ? history : history + row + 1);
    std::iota(slots.begin(), slots.end(), 0U);
    if (rows.tree)
      for (uint32_t rest = contents<SplashTreeRow>(rows.tree)[at(lane, row)].ancestors; rest; rest &= rest - 1)
        slots.push_back(history + uint32_t(std::countr_zero(rest)));
    return slots;
  }
};

// Row r of lane l takes the values of row `source`[l] + r.
Step makeStep(metal::MetalBackend &backend, const Lanes &lanes, std::vector<uint32_t> laneRows,
              const std::vector<uint32_t> &parents, std::vector<uint32_t> source = {}) {
  const auto count = uint32_t(laneRows.size()), total = std::accumulate(laneRows.begin(), laneRows.end(), 0U);
  source.resize(count);
  Step step{.bound = *std::ranges::max_element(laneRows),
            .laneRows = laneRows,
            .sequences = {},
            .rows = {filled(backend, count * sizeof(SplashLaneRows)), total},
            .index = {filled(backend, 2 * total * kHidden), filled(backend, 4 * total * kIndexHeads * kIndexDimension),
                      filled(backend, 4 * ops::TokenIndexer::projectedRows(total) * kProjected),
                      filled(backend, total * sizeof(TokenIndexScores))},
            .packed = filled(backend, 2 * total * kAttention.packedWidth()),
            .hidden = filled(backend, 2 * total * kAttention.outputWidth()),
            .positions = filled(backend, 4 * total * kAttention.selected)};
  if (!parents.empty()) step.rows.tree = filled(backend, total * sizeof(SplashTreeRow));
  uint32_t at = 0;
  for (uint32_t lane = 0; lane < count; ++lane) {
    step.sequences.push_back(
        ops::PagedAttention::chunkParams(lanes.histories[lane], step.bound, uint32_t(lanes.pages[lane].size())));
    contents<SplashLaneRows>(step.rows.layout)[lane] = {at, laneRows[lane]};
    for (uint32_t row = 0; row < laneRows[lane]; ++row, ++at) {
      const uint32_t own = source[lane] + row;
      if (step.rows.tree) {
        auto *tree = contents<SplashTreeRow>(step.rows.tree) + at - row;
        tree[row] = {1U, SPLASH_TREE_ROOT, 0};
        if (const uint32_t on = parents[row]; row)
          tree[row] = {tree[on].ancestors | 1U << row, uint16_t(on), uint16_t(tree[on].depth + 1)};
      }
      for (uint32_t c = 0; c < kIndexHeads * kIndexDimension; ++c)
        step.query(at, 0)[c] = indexCode(lanes.kind, 4, lane, own, c);
      for (uint32_t c = 0; c < kIndexHeads; ++c) {
        const float weight = value(5, lane, own, c);
        step.weights(at)[c] = lanes.kind == Index::Any ? 0x1p-14f * weight : 0.5f * std::round(3 * weight);
      }
      const uint32_t slot = lanes.histories[lane] + row;
      for (uint32_t c = 0; c < kIndexDimension; ++c)
        lanes.indexKey(lane, slot)[c] = indexCode(lanes.kind, 6, lane, own, c);
      lanes.keyScale(lane, slot) = indexScale(lanes.kind, lane, own);
      for (uint32_t c = 0; c < kAttention.packedWidth(); ++c)
        contents<uint16_t>(step.packed)[at * kAttention.packedWidth() + c] = floatToBf16(2 * value(7, lane, own, c));
    }
  }
  return step;
}

ops::PreparedInput run(metal::MetalBackend &backend, const Lanes &lanes, const Step &step,
                       ops::MatmulLanes tile = ops::MatmulLanes::Pairs,
                       ops::LinearInput input = ops::LinearInput::Plain, ops::LinearScratch scratch = {}) {
  const auto kind = step.rows.tree ? ops::StepKind::Decode : ops::StepKind::Prefill;
  const SplashKvLayer layer = lanes.pool.layer(kLayer);
  const ops::AttentionWorkspace workspace = ops::TokenAttention::stepWorkspace(kAttention, step.rows.rows);
  metal::CommandGraph graph;
  ops::TokenIndexer::addSelect(graph, step.index, lanes.index(), step.positions, step.sequences, step.rows, kIndexer);
  ops::TokenAttention::addStore(graph, step.packed, layer, lanes.tables, step.sequences, step.rows, kAttention,
                                lanes.layout);
  const ops::PreparedInput prepared = ops::TokenAttention::add(
      graph,
      {step.packed, step.hidden, filled(backend, workspace.partialsBytes), filled(backend, workspace.statisticsBytes),
       step.positions, scratch, input},
      layer, lanes.tables, step.sequences, step.rows, kAttention, lanes.layout, kind, tile);
  submit(backend, graph);
  return prepared;
}

// The slots a row attends: those of its highest scores, of equal ones the earliest.
std::vector<uint32_t> selected(const Lanes &lanes, const Step &step, uint32_t lane, uint32_t row) {
  std::vector<uint32_t> slots = step.seen(lanes, lane, row);
  if (slots.size() <= kIndexer.selected) return slots;
  const uint32_t at = step.at(lane, row);
  std::vector<std::pair<double, uint32_t>> ranked;
  std::vector<double> known(lanes.pool.pageCount() * kPageTokens, NAN);
  for (uint32_t i = 0; i < slots.size(); ++i) {
    double &score = known[lanes.page(lane, slots[i]) * kPageTokens + slots[i] % kPageTokens];
    if (std::isnan(score)) {
      score = 0;
      const int8_t *key = lanes.indexKey(lane, slots[i]);
      for (uint32_t h = 0; h < kIndexHeads; ++h)
        score += step.weights(at)[h] * lanes.keyScale(lane, slots[i]) *
                 std::max(0, std::inner_product(key, key + kIndexDimension, step.query(at, h), 0));
    }
    ranked.emplace_back(-score, i);
  }
  std::nth_element(ranked.begin(), ranked.begin() + kIndexer.selected - 1, ranked.end());
  std::vector<uint32_t> places;
  for (uint32_t i = 0; i < kIndexer.selected; ++i) places.push_back(ranked[i].second);
  std::ranges::sort(places);
  for (uint32_t &place : places) place = slots[place];
  return places;
}

// Returns the largest error of the row's outputs, in parts of the weighted magnitudes they add up.
double checkRow(const Lanes &lanes, const Step &step, uint32_t lane, uint32_t row, const std::string &what) {
  const uint32_t at = step.at(lane, row);
  const std::string where = what + ", lane " + std::to_string(lane) + " row " + std::to_string(row);
  const uint32_t own = lanes.histories[lane] + row;
  const uint16_t *packed = contents<uint16_t>(step.packed) + at * kAttention.packedWidth();
  for (uint32_t d = 0; d < 2 * kDimension; ++d) {
    const uint32_t tensor = d < kDimension ? SPLASH_KV_KEYS : SPLASH_KV_VALUES;
    const double code = lanes.layout.format == kv::Format::Int8 ? *lanes.kv<float>(tensor + 1, lane, own) : 0.0;
    require(std::fabs(lanes.stored(tensor, lane, own, d % kDimension) - bf16ToFloat(packed[kHeads * kDimension + d])) <=
                0.501 * code,
            where + ": its K/V is stored wrong");
  }
  const std::vector<uint32_t> slots = selected(lanes, step, lane, row);
  if (step.seen(lanes, lane, row).size() > kIndexer.selected)
    require(std::ranges::equal(slots, step.list(at)), where + ": other tokens are selected");
  double worst = 0;
  std::vector<double> values(slots.size() * kDimension), keys(values.size()), weights(slots.size());
  for (size_t i = 0; i < slots.size(); ++i)
    for (uint32_t d = 0; d < kDimension; ++d) {
      keys[i * kDimension + d] = lanes.stored(SPLASH_KV_KEYS, lane, slots[i], d);
      values[i * kDimension + d] = lanes.stored(SPLASH_KV_VALUES, lane, slots[i], d);
    }
  for (uint32_t head = 0; head < kHeads; ++head) {
    const uint16_t *query = packed + head * kDimension;
    double largest = -INFINITY, sum = 0;
    for (size_t i = 0; i < slots.size(); ++i) {
      weights[i] = 0;
      for (uint32_t d = 0; d < kDimension; ++d)
        weights[i] += double(bf16ToFloat(query[d])) * keys[i * kDimension + d] / 16;
      largest = std::max(largest, weights[i]);
    }
    for (double &weight : weights) sum += weight = std::exp(weight - largest);
    for (uint32_t d = 0; d < kDimension; ++d) {
      double expected = 0, mass = 0;
      for (size_t i = 0; i < slots.size(); ++i) {
        expected += weights[i] / sum * values[i * kDimension + d];
        mass += weights[i] / sum * std::fabs(values[i * kDimension + d]);
      }
      const double actual = bf16ToFloat(contents<uint16_t>(step.hidden)[(at * kHeads + head) * kDimension + d]);
      const double error = std::max(std::fabs(actual - expected) - 0.51 * ulpBf16(float(expected)), 0.0);
      worst = std::max(worst, error / std::max(mass, 1e-30));
      require(error <= 0x1p-9 * mass, where + ": head " + std::to_string(head) + " gives " + std::to_string(actual) +
                                          ", fp64 " + std::to_string(expected));
    }
  }
  return worst;
}

const std::vector<uint32_t> kParents{0, 0, 1, 2, 1, 0, 5, 3, 7, 6, 8, 10, 4, 9, 11, 14};

void check(metal::MetalBackend &backend, kv::Format format, std::vector<uint32_t> histories,
           const std::vector<uint32_t> &laneRows, bool prompt, Index kind = Index::Ties) {
  const std::string what = std::string(kv::formatName(format)) + (prompt ? " prompt after " : " step after ") +
                           std::to_string(histories.front());
  const uint32_t bound = *std::ranges::max_element(laneRows);
  const Lanes lanes = makeLanes(backend, format, kind, std::move(histories), bound);
  const Step step = makeStep(backend, lanes, laneRows, prompt ? std::vector<uint32_t>{} : kParents);
  double worst = 0;
  // Every GPU runs Apple9's tile, only the later ones the other.
  for (const ops::MatmulLanes tile : {ops::MatmulLanes::Pairs, ops::MatmulLanes::Quads}) {
    if (tile == ops::MatmulLanes::Quads &&
        (!prompt || ops::KernelCalibration::of(backend.capabilities()).matmulLanes != tile))
      continue;
    run(backend, lanes, step, tile);
    for (uint32_t lane = 0; lane < laneRows.size(); ++lane)
      for (uint32_t back = 0; back < laneRows[lane]; back += prompt ? 41 : kind == Index::Misleads ? 1 : 5)
        worst = std::max(worst, checkRow(lanes, step, lane, laneRows[lane] - 1 - back, what));
  }
  if (kind == Index::Misleads) {
    const std::span scores(contents<TokenIndexScores>(step.index.scores), step.rows.rows);
    require(std::ranges::any_of(scores, [](const auto &row) { return row.passed < kIndexer.selected; }) &&
                std::ranges::any_of(scores, [](const auto &row) { return row.passed > TOKEN_INDEXER_CANDIDATES; }),
            what + ": no row finds too few tokens past its bound, or none too many");
  }
  std::cout << what << ": largest error " << worst << " PASS\n";
}

// A path's last row in a tree, and alone or before others once the rows before it are committed: the same tokens and
// the same bits. A prompt's row differs by its softmax's rounding.
void checkAlone(metal::MetalBackend &backend, kv::Format format, std::vector<uint32_t> histories) {
  const auto count = uint32_t(histories.size());
  Lanes lanes = makeLanes(backend, format, Index::Any, histories, 16);
  const Step tree = makeStep(backend, lanes, std::vector<uint32_t>(count, 16), kParents);
  run(backend, lanes, tree);
  std::vector<uint32_t> rows, paths;
  for (uint32_t lane = 0; lane < count; ++lane) rows.push_back(15 - 3 * lane);
  const metal::MetalBuffer masks = filled(backend, count * sizeof(uint32_t));
  for (uint32_t lane = 0; lane < count; ++lane) {
    paths.push_back(contents<SplashTreeRow>(tree.rows.tree)[tree.at(lane, rows[lane])].ancestors);
    contents<uint32_t>(masks)[lane] = paths[lane] & ~(1U << rows[lane]);
    lanes.histories[lane] += uint32_t(std::popcount(paths[lane])) - 1;
  }
  metal::CommandGraph graph;
  ops::TokenAttention::addPathCommit(graph, lanes.layout, kLayers, lanes.pool.extentPages(), lanes.tables, histories,
                                     16, masks);
  ops::TokenIndexer::addCommit(graph, lanes.indexTables, uint32_t(lanes.pool.indexOffset(1)), kLayers, histories,
                               masks);
  submit(backend, graph);
  for (uint32_t lane = 0; lane < count; ++lane) {
    uint32_t slot = histories[lane];
    for (uint32_t rest = contents<uint32_t>(masks)[lane]; rest; rest &= rest - 1, ++slot) {
      const auto row = uint32_t(std::countr_zero(rest));
      bool moved = lanes.keyScale(lane, slot) == indexScale(Index::Any, lane, row);
      for (uint32_t d = 0; d < kIndexDimension; ++d)
        moved = moved && lanes.indexKey(lane, slot)[d] == indexCode(Index::Any, 6, lane, row, d);
      require(moved, "an accepted row's index key is not at its depth's slot");
    }
  }
  const auto same = [&](const Step &step, bool bits, const std::string &what) {
    for (uint32_t lane = 0; lane < count; ++lane) {
      const uint32_t from = tree.at(lane, rows[lane]), to = step.at(lane, 0), first = histories[lane];
      const auto moved = [&](uint32_t slot) {
        return slot < first ? slot : first + uint32_t(std::popcount(paths[lane] & ((1U << (slot - first)) - 1)));
      };
      if (lanes.histories[lane] >= kIndexer.selected)
        require(std::ranges::equal(tree.list(from), step.list(to), {}, moved), what + ": other tokens");
      constexpr uint32_t width = kAttention.outputWidth();
      const std::span expected(contents<uint16_t>(tree.hidden) + from * width, width),
          actual(contents<uint16_t>(step.hidden) + to * width, width);
      require(std::ranges::equal(expected, actual,
                                 [&](uint16_t a, uint16_t b) {
                                   return bits ? a == b : std::fabs(bf16ToFloat(a) - bf16ToFloat(b)) <= 0x1p-7;
                                 }),
              what + ": other values");
    }
  };
  for (const uint32_t more : {0U, 4U}) {
    const Step alone = makeStep(backend, lanes, std::vector<uint32_t>(count, 1 + more), kParents, rows);
    run(backend, lanes, alone);
    same(alone, true, "a row alone, with " + std::to_string(more) + " others");
  }
  const Step prompt = makeStep(backend, lanes, std::vector<uint32_t>(count, 1), {}, rows);
  run(backend, lanes, prompt);
  same(prompt, false, "a prompt's row");
  std::cout << kv::formatName(format) << " rows alone and in trees after " << histories.front() << " PASS\n";
}

// A lane's Table16 is its rows'.
void checkTable(metal::MetalBackend &backend) {
  const Lanes lanes = makeLanes(backend, kv::Format::Int8, Index::Any, {40, 2500}, 9);
  const Step step = makeStep(backend, lanes, {3, 9}, kParents);
  const uint32_t rows = step.rows.rows, width = kAttention.outputWidth(), tiles = ops::tableTiles(rows);
  const uint64_t tableBytes = ops::tableBytes(width, uint64_t{tiles} * GGUF_TABLE16_ROWS),
                 sumsBytes = ops::tableSumsBytes(ops::LinearInput::Table16, width, rows);
  const ops::LinearScratch written{filled(backend, tableBytes, 0), filled(backend, sumsBytes, 0), {}, {}},
      expected{filled(backend, tableBytes, 0), filled(backend, sumsBytes, 0), {}, {}};
  const metal::MetalBuffer padded = filled(backend, uint64_t{tiles} * GGUF_TABLE16_ROWS * width * 2, 0);
  const ops::PreparedInput prepared = run(backend, lanes, step, {}, ops::LinearInput::Table16, written);
  require(prepared.layout == ops::LinearInput::Table16, "a decode step describes another input than it writes");
  std::memcpy(padded.contents(), step.hidden.contents(), uint64_t{rows} * width * 2);
  metal::CommandGraph graph;
  test::addReferencePreparation(graph, ops::LinearInput::Table16, padded, expected.input, expected.sums, width, tiles);
  submit(backend, graph);
  const auto *sums = contents<float>(written.sums);
  require(!std::memcmp(written.input.contents(), expected.input.contents(), tableBytes) &&
              std::equal(sums, sums + sumsBytes / 4, contents<float>(expected.sums)),
          "a decode step's table is not its rows'");
  std::cout << "Table16 PASS\n";
}

// The projection's queries, stored keys and head weights.
void checkProject(metal::MetalBackend &backend) {
  constexpr uint32_t kQuery = kIndexHeads * kIndexDimension;
  const Lanes lanes = makeLanes(backend, kv::Format::Int8, Index::Any, {2047, 5}, 3);
  const Step step = makeStep(backend, lanes, {3, 2}, {});
  const auto weight = [&](uint32_t kind, uint32_t outputs) {
    const metal::MetalBuffer buffer = filled(backend, 4 * outputs * kHidden);
    for (uint32_t i = 0; i < outputs * kHidden; ++i) contents<float>(buffer)[i] = value(kind, 0, 0, i);
    return ops::QuantizedSegment::floats(outputs, kHidden, buffer);
  };
  const auto norm = [&](uint32_t kind, uint32_t width) {
    ops::LayerNormWeights weights{filled(backend, 2 * width), filled(backend, 2 * width)};
    for (uint32_t i = 0; i < width; ++i) {
      contents<uint16_t>(weights.weight)[i] = floatToBf16(1 + 0.5f * value(kind, 0, 0, i));
      contents<uint16_t>(weights.bias)[i] = floatToBf16(0.25f * value(kind, 0, 1, i));
    }
    return weights;
  };
  const ops::TokenIndexerWeights weights{norm(8, kHidden), norm(9, kIndexDimension), weight(10, kQuery),
                                         weight(11, kIndexDimension), weight(12, kIndexHeads)};
  const metal::MetalBuffer input = filled(backend, 2 * step.rows.rows * kHidden);
  for (uint32_t i = 0; i < step.rows.rows * kHidden; ++i)
    contents<uint16_t>(input)[i] = floatToBf16(3 * value(13, 0, 0, i));
  metal::CommandGraph graph;
  ops::TokenIndexer::addProject(graph, input, weights, step.index, lanes.index(), step.sequences, step.rows, kIndexer,
                                {});
  submit(backend, graph);
  const auto normed = [](std::vector<double> x, const ops::LayerNormWeights &by) {
    const double mean = std::accumulate(x.begin(), x.end(), 0.0) / double(x.size());
    double variance = 0;
    for (const double v : x) variance += (v - mean) * (v - mean) / double(x.size());
    for (size_t i = 0; i < x.size(); ++i)
      x[i] = (x[i] - mean) / std::sqrt(variance + 1e-6) * bf16ToFloat(contents<uint16_t>(by.weight)[i]) +
             bf16ToFloat(contents<uint16_t>(by.bias)[i]);
    return x;
  };
  const auto product = [](const ops::QuantizedSegment &matrix, const std::vector<double> &x) {
    std::vector<double> y(matrix.outputSize);
    for (uint32_t n = 0; n < matrix.outputSize; ++n)
      for (uint32_t k = 0; k < kHidden; ++k) y[n] += double(contents<float>(matrix.plane0)[n * kHidden + k]) * x[k];
    return y;
  };
  const auto near = [](std::span<const double> expected, auto actual, double most, const std::string &what) {
    for (size_t i = 0; i < expected.size(); ++i)
      require(std::fabs(actual(i) - expected[i]) <= most,
              what + " " + std::to_string(actual(i)) + ", fp64 " + std::to_string(expected[i]));
  };
  for (uint32_t lane = 0; lane < 2; ++lane)
    for (uint32_t row = 0; row < step.laneRows[lane]; ++row) {
      const uint32_t at = step.at(lane, row);
      std::vector<double> x(kHidden);
      for (uint32_t k = 0; k < kHidden; ++k) x[k] = bf16ToFloat(contents<uint16_t>(input)[at * kHidden + k]);
      const uint32_t slot = lanes.histories[lane] + row;
      near(normed(product(weights.key, x), weights.keyNorm),
           [&](size_t i) { return lanes.indexKey(lane, slot)[i] * lanes.keyScale(lane, slot); },
           0.51 * lanes.keyScale(lane, slot), "an index key");
      // The heads times their weights, over the sum of the weights' magnitudes that scores are in.
      std::vector<double> heads = product(weights.query, normed(x, weights.queryNorm));
      const std::vector<double> mixed = product(weights.headWeights, x);
      double unit = 0, largest[kIndexHeads] = {};
      for (uint32_t i = 0; i < kQuery; ++i)
        largest[i / kIndexDimension] = std::max(largest[i / kIndexDimension], std::fabs(heads[i]));
      for (uint32_t h = 0; h < kIndexHeads; ++h) unit += std::fabs(mixed[h]) * largest[h] / 127 * 4096;
      for (uint32_t i = 0; i < kQuery; ++i) heads[i] *= mixed[i / kIndexDimension] / unit;
      near(heads, [&](size_t i) { return step.query(at, 0)[i] * step.weights(at)[i / kIndexDimension]; }, 1.0 / 4096,
           "a weighted query");
    }
  std::cout << "projection PASS\n";
}

} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "usage: token-attention METALLIB");
    metal::MetalBackend backend(argv[1]);
    checkProject(backend);
    checkTable(backend);
    for (const kv::Format format : {kv::Format::Int8, kv::Format::BFloat16}) {
      // The rows of a step reach over a part's end and over the selected count; two lanes differ in length and rows.
      for (const uint32_t history : {0U, 126U, 2040U, 2047U, 2048U, 40'000U})
        check(backend, format, {history, 2045}, {16, 7}, false);
      check(backend, format, {131'072}, {1}, false);
      check(backend, format, {1'048'000, 3}, {8, 2}, false);
      check(backend, format, {1900, 2049}, {300, 90}, true);
      check(backend, format, {40'000}, {71}, true);
      // Scores that lie as close as fp32 tells apart, every one ranked and those past a bound.
      for (const uint32_t history : {5'000U, 20'000U}) check(backend, format, {history}, {300}, true, Index::Any);
      check(backend, format, {12'500}, {16}, false, Index::Misleads);
      for (const uint32_t history : {100U, 2044U, 20'000U}) checkAlone(backend, format, {history, 2100});
    }
    std::cout << "token attention PASS\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "token attention FAIL: " << error.what() << "\n";
    return 1;
  }
}
