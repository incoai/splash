// The draft selector's top 16, edges, trees and verify rows against CPU references: draft-selector METALLIB.
#include "ChainRows.hpp"
#include "LinearNumerics.hpp"
#include "NoiseReference.hpp"
#include "TestBuffers.hpp"
#include "TestChecks.hpp"
#include "TestLanes.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/Sampling.h"
#include "ops/DraftSelector.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using splash::metal::BufferStorage;
using splash::metal::CommandGraph;
using splash::metal::MetalBackend;
using splash::metal::MetalBuffer;
using namespace splash::ops;
using splash::test::bf16ToFloat;
using splash::test::chainRow;
using splash::test::floatToBf16;

#ifndef DRAFT_SELECTOR_POSITIONS
#define DRAFT_SELECTOR_POSITIONS SPLASH_DRAFT_PROPOSAL_TOKENS
#endif
constexpr uint32_t kPositions = DRAFT_SELECTOR_POSITIONS;
// The reference walks every path, too many of 15 positions past two children.
constexpr uint32_t childrenOf(uint32_t tree) { return kPositions > 7 ? 1 + tree % 2 : 2 + tree % 3; }
constexpr uint32_t kCandidates = SPLASH_DRAFT_CANDIDATES;
constexpr uint32_t kRank = SPLASH_DRAFT_SELECTOR_RANK;
constexpr uint32_t kLanes = SPLASH_MAXIMUM_BATCH_WIDTH;
constexpr uint32_t kBlock = SPLASH_TARGET_VERIFY_ROWS;
constexpr uint32_t kStride = SPLASH_LONGEST_VERIFY_ROWS;  // the rows between two lanes' trees
constexpr uint32_t kChain = SPLASH_TREE_CHAIN_TOKENS;
constexpr uint32_t kAgreements = SPLASH_TREE_AGREEMENTS;
constexpr uint32_t kChildren = SPLASH_TREE_CHILDREN;
constexpr uint32_t kMostShards = SPLASH_DRAFT_SAMPLING_MOST_SHARDS;
constexpr std::array<uint32_t, 5> kShardCounts{2, 4, 8, 16, kMostShards};
constexpr uint32_t kShards = 8;

using splash::test::checkedLanes;
using splash::test::rejects;
using splash::test::require;
using splash::test::requireExtent;

uint32_t lanesOf(uint32_t trial) {
  static const std::vector<uint32_t> counts = checkedLanes(kLanes);
  return counts[trial % counts.size()];
}

class Random final {
public:
  explicit Random(uint64_t seed) : state_(seed) {}
  float unit() {
    return static_cast<float>(next() & 0xFFFFFF) / 8388608.0F - 1.0F;
  }
  uint32_t next() {
    state_ = state_ * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<uint32_t>(state_ >> 33);
  }

private:
  uint64_t state_;
};

MetalBuffer allocate(MetalBackend &backend, uint64_t bytes) {
  MetalBuffer buffer =
      backend.allocateBuffer(bytes, BufferStorage::Shared, "draft selector");
  std::memset(buffer.contents(), 0, bytes);
  return buffer;
}

MetalBuffer randomBfloat(MetalBackend &backend, uint64_t count, Random &random,
                         float scale) {
  MetalBuffer buffer = allocate(backend, count * sizeof(uint16_t));
  auto *values = static_cast<uint16_t *>(buffer.contents());
  for (uint64_t index = 0; index < count; ++index)
    values[index] = floatToBf16(random.unit() * scale);
  return buffer;
}

// Spikes as a model's logits, uniform noise, ties with -inf runs, and ten finite tokens with -inf filled by id.
enum class Pattern : uint8_t { Peaked, Uniform, Ties, Sparse };

void fillRow(float *row, uint32_t vocabulary, Pattern pattern,
             Random &random) {
  for (uint32_t token = 0; token < vocabulary; ++token) {
    float value = 0.0F;
    switch (pattern) {
    case Pattern::Peaked:
      value = -8.0F + 3.0F * random.unit() * random.unit();
      break;
    case Pattern::Uniform:
      value = 4.0F * random.unit();
      break;
    case Pattern::Ties:
      value = random.next() % 11 == 0
                  ? -INFINITY
                  : static_cast<float>(int(random.next() % 7)) - 3.0F;
      break;
    case Pattern::Sparse:
      value = -INFINITY;
      break;
    }
    row[token] = value;
  }
  if (pattern == Pattern::Peaked) {
    for (uint32_t spike = 0; spike < 40; ++spike)
      row[random.next() % vocabulary] = 4.0F + 6.0F * random.unit();
  }
  if (pattern == Pattern::Sparse) {
    for (uint32_t finite = 0; finite < 10; ++finite)
      row[random.next() % vocabulary] = random.unit();
  }
}

// Value descending, id ascending on ties.
std::vector<uint32_t> referenceTop16(const float *row, uint32_t vocabulary) {
  std::vector<uint32_t> order(vocabulary);
  std::iota(order.begin(), order.end(), 0U);
  const auto beats = [&](uint32_t a, uint32_t b) {
    return row[a] > row[b] || (row[a] == row[b] && a < b);
  };
  const size_t keep = std::min<size_t>(kCandidates, vocabulary);
  std::partial_sort(order.begin(), order.begin() + keep, order.end(), beats);
  order.resize(keep);
  return order;
}

// Each lane's tree lies at lane x kStride.
struct Fixture final {
  uint32_t vocabulary = 0;
  uint32_t lanes = 0;
  DraftVocabulary subset{};
  // The subset's columns and a padded head's rows past them.
  uint32_t stride = 0;
  uint32_t shards = kShards;
  // Where the logits lie; none for one block of every lane.
  std::optional<DraftLogits> layout{};
  MetalBuffer logits;
  DraftSelectorBuffers buffers;
  DraftCodebooks codebooks;

  [[nodiscard]] const float *logitRow(uint32_t lane, uint32_t position) const {
    return static_cast<const float *>(logits.contents()) +
           (uint64_t{lane} * kPositions + position) * stride;
  }
  [[nodiscard]] const uint32_t *candidates(uint32_t lane) const {
    return static_cast<const uint32_t *>(buffers.candidates.contents()) +
           uint64_t{lane} * kPositions * kCandidates;
  }
  [[nodiscard]] const float *unary(uint32_t lane) const {
    return static_cast<const float *>(buffers.unary.contents()) + uint64_t{lane} * kPositions * kCandidates;
  }
  // The edge table draft_select_edges leaves behind room for the most shards' partials.
  [[nodiscard]] const float *edges(uint32_t lane, uint32_t position, uint32_t predecessor) const {
    return static_cast<const float *>(buffers.partialValues.contents()) +
           uint64_t{lanes} * kPositions * kMostShards * kCandidates +
           ((uint64_t{lane} * kPositions + position) * kCandidates + predecessor) * kCandidates;
  }
  [[nodiscard]] const uint32_t *tokens() const { return static_cast<const uint32_t *>(buffers.treeTokens.contents()); }
  [[nodiscard]] const TreeRow *tree() const { return static_cast<const TreeRow *>(buffers.trees.contents()); }
  [[nodiscard]] const float *scores() const { return static_cast<const float *>(buffers.treeScores.contents()); }
  [[nodiscard]] const float *caps() const { return static_cast<const float *>(buffers.treeCaps.contents()); }
  [[nodiscard]] uint32_t rowCount(uint32_t lane) const {
    return static_cast<const uint32_t *>(buffers.treeSizes.contents())[lane];
  }
  [[nodiscard]] uint32_t *chainTokens(uint32_t lane) const {
    return static_cast<uint32_t *>(buffers.chainTokens.contents()) + uint64_t{lane} * kChain;
  }
  [[nodiscard]] float *chainRates(uint32_t lane) const {
    return static_cast<float *>(buffers.chainRates.contents()) + uint64_t{lane} * kChain * kAgreements;
  }
};

// A larger `edgeScale` lets an edge move a candidate more; `pad` columns at +infinity must never be read.
Fixture makeFixture(MetalBackend &backend, uint32_t vocabulary, uint32_t lanes, Random &random,
                    std::span<const Pattern> patterns, float edgeScale, DraftVocabulary subset = {},
                    uint32_t pad = 0) {
  Fixture f;
  f.vocabulary = vocabulary;
  f.lanes = lanes;
  f.subset = subset;
  const uint32_t rows = lanes * kPositions, columns = subset.columns(vocabulary);
  f.stride = columns + pad;
  const auto workspace = DraftSelector::workspace(lanes * kPositions);
  f.logits = allocate(backend, uint64_t{rows} * f.stride * sizeof(float));
  auto *logitRows = static_cast<float *>(f.logits.contents());
  for (uint32_t row = 0; row < rows; ++row) {
    fillRow(logitRows + uint64_t{row} * f.stride, columns,
            patterns[(row / kPositions + row % kPositions + 1) % patterns.size()], random);
    std::fill_n(logitRows + uint64_t{row} * f.stride + columns, pad, INFINITY);
  }
  f.buffers = {f.logits,
               allocate(backend, workspace.partialIdsBytes),
               allocate(backend, workspace.partialValuesBytes),
               allocate(backend, workspace.candidatesBytes),
               allocate(backend, workspace.unaryBytes),
               randomBfloat(backend, uint64_t{rows} * kRank, random, edgeScale),
               allocate(backend, uint64_t{lanes} * kChain * sizeof(uint32_t)),
               allocate(backend, uint64_t{lanes} * kChain * kAgreements * sizeof(float)),
               allocate(backend, uint64_t{lanes} * kStride * sizeof(uint32_t)),
               allocate(backend, uint64_t{lanes} * kStride * sizeof(TreeRow)),
               allocate(backend, uint64_t{lanes} * kStride * 2 * sizeof(float)),
               allocate(backend, uint64_t{lanes} * sizeof(uint32_t)),
               allocate(backend, uint64_t{lanes} * kStride * sizeof(float)),
               allocate(backend, uint64_t{lanes} * kStride * sizeof(uint32_t)),
               allocate(backend, uint64_t{lanes} * kStride * sizeof(TreeRow)),
               allocate(backend, uint64_t{lanes} * sizeof(LaneRows))};
  f.codebooks = {randomBfloat(backend, uint64_t{vocabulary} * kRank, random, edgeScale),
                 randomBfloat(backend, uint64_t{vocabulary} * kRank, random, edgeScale)};
  return f;
}


void run(MetalBackend &backend, const DraftSelector &selector, const Fixture &f, std::span<const DraftTreeLane> lanes,
         float softcap = 0.0F) {
  CommandGraph graph;
  selector.add(graph, f.buffers, f.codebooks, f.layout ? *f.layout : DraftLogits::of(f.subset, f.vocabulary, f.stride, f.lanes),
               lanes, f.shards, softcap, kPositions);
  require(graph.dispatches().size() == 3, "draft selector dispatch count changed");
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
}

// A lane's candidates as the selector scores them after each predecessor, the lower index first among equals.
struct Lattice final {
  std::array<std::array<uint32_t, kCandidates>, kPositions> ids{};
  std::array<std::array<std::array<double, kCandidates>, kCandidates>, kPositions> score{};
  std::array<std::array<std::array<double, kCandidates>, kCandidates>, kPositions> q{};
  std::array<std::array<std::array<uint32_t, kCandidates>, kCandidates>, kPositions> ranked{};
};

Lattice latticeOf(const Fixture &f, uint32_t lane, float softcap = 0.0F, const DraftTreeLane &tree = {}) {
  Lattice l;
  for (uint32_t position = 0; position < kPositions; ++position) {
    std::copy_n(f.candidates(lane) + position * kCandidates, kCandidates, l.ids[position].begin());
    for (uint32_t predecessor = 0; predecessor < (position ? kCandidates : 1); ++predecessor) {
      auto &score = l.score[position][predecessor];
      for (uint32_t i = 0; i < kCandidates; ++i) {
        const float sum = f.unary(lane)[position * kCandidates + i] + f.edges(lane, position, predecessor)[i];
        score[i] = softcap > 0.0F && sum > -INFINITY ? softcap * std::tanh(sum / softcap) : sum;
        if (tree.temperature > 0.0F)
          score[i] = score[i] / tree.temperature -
                     0.5 * std::log(splash::test::noiseExponential(tree.noise, position, l.ids[position][i]));
      }
      const double best = *std::max_element(score.begin(), score.end());
      double mass = 0.0;
      for (const double value : score)
        mass += std::exp(value - best);
      for (uint32_t i = 0; i < kCandidates; ++i)
        l.q[position][predecessor][i] = std::exp(score[i] - best) / mass;
      auto &ranked = l.ranked[position][predecessor];
      std::iota(ranked.begin(), ranked.end(), 0U);
      std::stable_sort(ranked.begin(), ranked.end(), [&](uint32_t a, uint32_t b) { return score[a] > score[b]; });
    }
  }
  return l;
}

double estimate(const DraftCalibration &calibration, double q, uint32_t position) {
  q = std::clamp(q, 1.0e-6, 1.0 - 1.0e-6);
  return 1.0 / (1.0 + std::exp(-(calibration.slope * std::log(q / (1.0 - q)) + calibration.intercepts[std::min<size_t>(position, calibration.intercepts.size() - 1)])));
}

struct Chain final {
  std::vector<uint32_t> tokens;
  std::vector<std::array<float, kAgreements>> rates;
};

uint32_t agreement(const Lattice &l, uint32_t token, uint32_t depth) {
  if (depth >= kPositions)
    return 3;
  if (token == l.ids[depth][0])
    return 0;
  return std::find(l.ids[depth].begin(), l.ids[depth].end(), token) != l.ids[depth].end() ? 1 : 2;
}

// q is -1 for a row a host chain token made.
struct Node final {
  std::vector<uint32_t> path;
  uint32_t parent = 0;
  double q = 1.0;
  double estimate = 1.0;
  // What the parent's chain child and earlier children left of 1.
  double cap = 1.0;
};

// None when scores lie too close for float sums to order, and the caller draws other data.
std::optional<std::vector<Node>> referenceTree(const Lattice &l, const DraftTreeLane &lane, const Chain &chain,
                                               const StopTokens &stops = {}) {
  struct Entry final {
    std::vector<uint32_t> path;
    double score;
    bool chain;
    double cap = 1.0;
  };
  std::vector<Entry> entries;
  std::set<std::vector<uint32_t>> ambiguous;
  std::function<void(std::vector<uint32_t> &, uint32_t, uint32_t, double)> expand =
      [&](std::vector<uint32_t> &path, uint32_t position, uint32_t predecessor, double score) {
        const auto &q = l.q[position][predecessor];
        const auto &ranked = l.ranked[position][predecessor];
        for (uint32_t i = 0; lane.temperature > 0.0F && i < lane.children; ++i)
          if (l.score[position][predecessor][ranked[i]] - l.score[position][predecessor][ranked[i + 1]] < 1e-4)
            ambiguous.insert(path);
        // The chain's next token counts first; a draft child of that token is it, and takes the more of its own
        // estimate and the rate.
        const bool chained = position < lane.chain && std::equal(path.begin(), path.end(), chain.tokens.begin());
        const double rate = chained ? chain.rates[position][agreement(l, chain.tokens[position], position)] : 0.0;
        double left = 1.0 - rate, reserved = rate;
        for (uint32_t child = 0; child < lane.children; ++child) {
          const uint32_t index = ranked[child];
          if (!(q[index] > 0.0))
            break;
          const uint32_t token = l.ids[position][index];
          const bool joinsChain = chained && token == chain.tokens[position];
          const double cap = joinsChain ? left + reserved : left;
          path.push_back(token);
          const double own = std::min(estimate(lane.calibration, q[index], position), cap);
          entries.push_back({path, score * own, false, cap});
          left = joinsChain ? cap - std::max(own, reserved) : left - own;
          reserved = joinsChain ? 0.0 : reserved;
          if (position + 1 < lane.depth && position + 1 < kPositions)
            expand(path, position + 1, index, score * own);
          path.pop_back();
        }
      };
  std::vector<uint32_t> path;
  if (lane.depth > 0)
    expand(path, 0, 0, 1.0);
  double score = 1.0;
  for (uint32_t depth = 0; depth < lane.chain && depth < lane.depth; ++depth) {
    score *= chain.rates[depth][agreement(l, chain.tokens[depth], depth)];
    entries.push_back({std::vector<uint32_t>(chain.tokens.begin(), chain.tokens.begin() + depth + 1), score, true});
  }
  std::stable_sort(entries.begin(), entries.end(), [](const Entry &a, const Entry &b) { return a.score > b.score; });

  std::vector<Node> rows{Node{}};
  std::map<std::vector<uint32_t>, uint32_t> made{{{}, 0}};
  for (size_t index = 0; index < entries.size() && rows.size() < std::min(kBlock, lane.depth + 1); ++index) {
    const Entry &entry = entries[index];
    // Float sums decide between paths this close, but a row's own children of one estimate go by rank.
    if (index + 1 < entries.size()) {
      const Entry &after = entries[index + 1];
      const bool siblings = after.path.size() == entry.path.size() &&
                            std::equal(entry.path.begin(), entry.path.end() - 1, after.path.begin());
      if (after.path != entry.path && after.score >= entry.score * (1.0 - 1e-4) &&
          !(siblings && after.score == entry.score))
        return std::nullopt;
    }
    const uint32_t position = static_cast<uint32_t>(entry.path.size()) - 1;
    if (std::ranges::any_of(entry.path, [&](uint32_t token) { return stops.contains(token); }))
      continue;
    const auto candidate = [&](uint32_t at, uint32_t token) -> int {
      if (at >= kPositions)
        return -1;
      const auto found = std::find(l.ids[at].begin(), l.ids[at].end(), token);
      return found == l.ids[at].end() ? -1 : int(found - l.ids[at].begin());
    };
    const auto drafted = [&] {
      const int own = candidate(position, entry.path.back());
      const int predecessor = position ? candidate(position - 1, entry.path[position - 1]) : 0;
      return l.q[position][predecessor][own];
    };
    if (const auto found = made.find(entry.path); found != made.end()) {
      Node &row = rows[found->second];
      // A draft step that joins a host chain's row gives it its probability.
      if (!entry.chain && row.q < 0.0) {
        row.q = drafted();
        row.cap = entry.cap;
      }
      continue;
    }
    Node node;
    node.path = entry.path;
    node.parent = made.at(std::vector<uint32_t>(entry.path.begin(), entry.path.end() - 1));
    node.estimate = entry.score;
    node.q = entry.chain ? -1.0 : drafted();
    node.cap = entry.chain ? 1.0 : entry.cap;
    made.emplace(entry.path, static_cast<uint32_t>(rows.size()));
    rows.push_back(node);
  }
  for (const Node &node : rows)
    if (ambiguous.contains(node.path))
      return std::nullopt;
  return rows;
}

// The target selects one token after a row, so its children's estimates sum to at most its own.
void requireChildrenWithinParents(const Fixture &f, uint32_t lane, const std::string &label) {
  const uint32_t first = lane * kStride, rows = f.rowCount(lane);
  std::vector<double> children(rows, 0.0);
  for (uint32_t row = 1; row < rows; ++row)
    children[f.tree()[first + row].parent] += f.scores()[2 * (first + row) + 1];
  for (uint32_t row = 0; row < rows; ++row) {
    const double own = f.scores()[2 * (first + row) + 1];
    require(children[row] <= own * (1.0 + 1e-5),
            label + ": row " + std::to_string(row) + "'s children are estimated " + std::to_string(children[row]) +
                " together, past its " + std::to_string(own));
  }
}

void requireTree(const Fixture &f, uint32_t lane, uint32_t anchor, const std::vector<Node> &rows,
                 const std::string &label) {
  const uint32_t first = lane * kStride;
  require(f.rowCount(lane) == rows.size(), label + ": the tree holds " + std::to_string(f.rowCount(lane)) +
                                               " rows, not " + std::to_string(rows.size()));
  std::vector<uint32_t> ancestors(rows.size());
  for (uint32_t row = 0; row < rows.size(); ++row) {
    const Node &node = rows[row];
    const TreeRow &got = f.tree()[first + row];
    ancestors[row] = (row ? ancestors[node.parent] : 0U) | (1U << row);
    const uint32_t token = row ? node.path.back() : anchor;
    require(f.tokens()[first + row] == token && got.parent == (row ? node.parent : SPLASH_TREE_ROOT) &&
                got.depth == node.path.size() && got.ancestors == ancestors[row],
            label + ": row " + std::to_string(row) + " differs from the reference's");
    const float q = f.scores()[2 * (first + row)], e = f.scores()[2 * (first + row) + 1];
    require(row == 0 || (node.q < 0.0 ? q == -1.0F : std::fabs(q - node.q) <= 1e-4 * node.q + 1e-7),
            label + ": row " + std::to_string(row) + "'s draft probability " + std::to_string(q) + " is not " +
                std::to_string(node.q));
    require(std::fabs(e - node.estimate) <= 1e-4 * node.estimate,
            label + ": row " + std::to_string(row) + "'s estimate " + std::to_string(e) + " is not " +
                std::to_string(node.estimate));
    require(std::fabs(f.caps()[first + row] - node.cap) <= 1e-5,
            label + ": row " + std::to_string(row) + "'s cap " + std::to_string(f.caps()[first + row]) + " is not " +
                std::to_string(node.cap));
  }
  requireChildrenWithinParents(f, lane, label);
}

uint32_t tokenOf(DraftVocabulary tokens, uint32_t column) {
  return column < tokens.leading || tokens == DraftVocabulary{} ? column : column - tokens.leading + tokens.trailing;
}

// A tree of one child a row and no chain is the likeliest walk, the lowest index first among equal scores.
void chainCase(MetalBackend &backend, uint32_t vocabulary, uint32_t lanes, uint32_t shards, DraftVocabulary tokens = {},
               uint32_t pad = 0) {
  Random random(0x5e1ec7 + uint64_t{vocabulary} * 8 + lanes * 2 + uint64_t{tokens.leading} * 16 + shards * 64);
  const uint32_t columns = tokens.columns(vocabulary);
  const std::array patterns{Pattern::Peaked, Pattern::Uniform, Pattern::Ties, Pattern::Sparse};
  Fixture f = makeFixture(backend, vocabulary, lanes, random, patterns, 0.1F, tokens, pad);
  f.shards = shards;
  const DraftSelector selector(vocabulary);
  std::vector<DraftTreeLane> trees;
  for (uint32_t lane = 0; lane < lanes; ++lane)
    trees.push_back({random.next() % vocabulary, kBlock - 1, 0, 1});
  run(backend, selector, f, trees);

  const auto *hidden = static_cast<const uint16_t *>(f.buffers.selectorHidden.contents());
  const auto *predecessors = static_cast<const uint16_t *>(f.codebooks.predecessor.contents());
  const auto *successors = static_cast<const uint16_t *>(f.codebooks.successor.contents());
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    uint32_t predecessorToken = trees[lane].anchor, predecessor = 0;
    const uint32_t first = lane * kStride;
    require(f.rowCount(lane) == std::min(kBlock, kPositions + 1), "a chain does not hold every position");
    for (uint32_t position = 0; position < kPositions; ++position) {
      const float *row = f.logitRow(lane, position);
      const auto expected = referenceTop16(row, columns);
      for (uint32_t rank = 0; rank < kCandidates; ++rank) {
        const uint32_t id = f.candidates(lane)[position * kCandidates + rank];
        const float value = f.unary(lane)[position * kCandidates + rank];
        if (rank < expected.size())
          require(id == tokenOf(tokens, expected[rank]) && value == row[expected[rank]],
                  "draft top-16 candidates differ from the exact sorted order of their tokens");
        else
          require(id == 0xFFFFFFFFU && value == -INFINITY, "draft top-16 padding lost the empty sentinel");
      }
      for (uint32_t rank = 0; rank < kCandidates; ++rank) {
        const uint32_t candidate = std::min(f.candidates(lane)[position * kCandidates + rank], vocabulary - 1);
        double edge = 0.0;
        for (uint32_t dim = 0; dim < kRank; ++dim)
          edge += double(bf16ToFloat(predecessors[uint64_t{predecessorToken} * kRank + dim])) *
                  bf16ToFloat(hidden[(uint64_t{lane} * kPositions + position) * kRank + dim]) *
                  bf16ToFloat(successors[uint64_t{candidate} * kRank + dim]);
        require(std::fabs(f.edges(lane, position, predecessor)[rank] - edge) < 1e-5,
                "a draft edge differs from its codebook product");
      }
      float scores[kCandidates];
      for (uint32_t i = 0; i < kCandidates; ++i)
        scores[i] = f.unary(lane)[position * kCandidates + i] + f.edges(lane, position, predecessor)[i];
      uint32_t selected = 0;
      for (uint32_t i = 1; i < kCandidates; ++i)
        if (scores[i] > scores[selected])
          selected = i;
      const uint32_t row1 = position + 1;
      if (row1 >= kBlock)
        break;
      const uint32_t token = f.candidates(lane)[position * kCandidates + selected];
      require(f.tokens()[first + row1] == token && f.tree()[first + row1].parent == row1 - 1 &&
                  f.tree()[first + row1].depth == row1,
              "a tree of one child a row is not the chain walk's");
      const float best = *std::max_element(scores, scores + kCandidates);
      double mass = 0.0;
      for (const float score : scores)
        mass += std::exp(double(score) - best);
      require(std::fabs(f.scores()[2 * (first + row1)] - 1.0 / mass) < 1e-4,
              "a chain row's draft probability is not its position's confidence");
      predecessorToken = token;
      predecessor = selected;
    }
  }
}

// Chains copy the draft's likeliest path, turn to other candidates or unheld tokens, and run past its positions.
void treesMatchTheReference(MetalBackend &backend, float softcap) {
  constexpr uint32_t vocabulary = 1003;
  const std::array patterns{Pattern::Peaked};
  const size_t counts = checkedLanes(kLanes).size();
  uint32_t checked = 0, drawn = 0;
  for (uint32_t trial = 0; checked < 48 || trial < counts; ++trial) {
    require(trial < 400, "the reference found too few unambiguous trees");
    Random random(0x74726565 + trial);
    const uint32_t lanes = lanesOf(trial);
    const Fixture f = makeFixture(backend, vocabulary, lanes, random, patterns, 0.4F);
    const DraftSelector selector(vocabulary);
    DraftCalibration calibrated;
    calibrated.slope = 0.7F;
    for (uint32_t position = 0; position < calibrated.intercepts.size(); ++position)
      calibrated.intercepts[position] = -0.15F * float(position);
    std::vector<DraftTreeLane> trees;
    std::vector<Chain> chains(lanes);
    for (uint32_t lane = 0; lane < lanes; ++lane) {
      const uint32_t children = childrenOf(trial + lane);
      const uint32_t depth = (trial + lane) % 4 == 3 ? 2 + (trial + lane) % 3 : kBlock - 1;
      const uint32_t chain = (trial + lane) % 3 == 0 ? 0 : 1 + random.next() % (kBlock - 1);
      const float temperature = std::array{0.0F, 0.7F, 1.0F}[(trial / 2 + lane) % 3];
      trees.push_back({random.next() % vocabulary, depth, chain, children,
                       (trial + lane) % 2 ? calibrated : DraftCalibration{}, temperature,
                       uint64_t{random.next()} << 32 | random.next()});
      chains[lane].tokens.resize(kChain);
      chains[lane].rates.resize(kChain);
      for (uint32_t d = 0; d < kChain; ++d) {
        chains[lane].tokens[d] = random.next() % vocabulary;
        for (float &rate : chains[lane].rates[d])
          rate = 0.05F + 0.95F * 0.5F * (random.unit() + 1.0F);
      }
    }
    // A first run gives the lattices the chains copy from.
    run(backend, selector, f, trees, softcap);
    for (uint32_t lane = 0; lane < lanes; ++lane) {
      const Lattice l = latticeOf(f, lane, softcap, trees[lane]);
      // The likeliest path for `copied` tokens, its second candidate once, then random tokens.
      const uint32_t copied = random.next() % 4;
      uint32_t predecessor = 0;
      for (uint32_t d = 0; d < copied && d < kPositions; ++d) {
        const uint32_t index = l.ranked[d][predecessor][0];
        chains[lane].tokens[d] = l.ids[d][index];
        predecessor = index;
      }
      if (copied < kPositions)
        chains[lane].tokens[copied] = l.ids[copied][l.ranked[copied][predecessor][1]];
      std::copy(chains[lane].tokens.begin(), chains[lane].tokens.end(), f.chainTokens(lane));
      for (uint32_t d = 0; d < kChain; ++d)
        std::copy(chains[lane].rates[d].begin(), chains[lane].rates[d].end(), f.chainRates(lane) + d * kAgreements);
    }
    run(backend, selector, f, trees, softcap);
    for (uint32_t lane = 0; lane < lanes; ++lane) {
      ++drawn;
      const auto reference = referenceTree(latticeOf(f, lane, softcap, trees[lane]), trees[lane], chains[lane]);
      if (!reference)
        continue;
      ++checked;
      requireTree(f, lane, trees[lane].anchor, *reference,
                  "tree trial " + std::to_string(trial) + " lane " + std::to_string(lane) + " softcap " +
                      std::to_string(softcap));
    }
  }
  require(checked * 4 >= drawn * 3, "most trees were too ambiguous to check");
}

// No tree takes a stop token's row or grows under one.
void stopTokensEndTrees(MetalBackend &backend) {
  constexpr uint32_t vocabulary = 1003;
  const std::array patterns{Pattern::Peaked};
  uint32_t checked = 0;
  for (uint32_t trial = 0; checked < 24; ++trial) {
    require(trial < 200, "the reference found too few unambiguous trees with stop tokens");
    Random random(0x73746f70 + trial);
    const uint32_t lanes = lanesOf(trial);
    const Fixture f = makeFixture(backend, vocabulary, lanes, random, patterns, 0.4F);
    std::vector<DraftTreeLane> trees;
    std::vector<Chain> chains(lanes);
    for (uint32_t lane = 0; lane < lanes; ++lane) {
      const float temperature = (trial + lane) % 2 ? 0.8F : 0.0F;
      const uint32_t chain = (trial + lane) % 4 < 2 ? 3 : 0;
      trees.push_back({random.next() % vocabulary, kBlock - 1, chain, childrenOf(trial + lane), DraftCalibration{},
                       temperature, uint64_t{random.next()} << 32 | random.next()});
      chains[lane].tokens.resize(kChain);
      chains[lane].rates.resize(kChain);
      for (uint32_t d = 0; d < kChain; ++d) {
        chains[lane].tokens[d] = random.next() % vocabulary;
        chains[lane].rates[d].fill(0.6F);
      }
      std::copy(chains[lane].tokens.begin(), chains[lane].tokens.end(), f.chainTokens(lane));
      for (uint32_t d = 0; d < kChain; ++d)
        std::copy(chains[lane].rates[d].begin(), chains[lane].rates[d].end(), f.chainRates(lane) + d * kAgreements);
    }
    run(backend, DraftSelector(vocabulary), f, trees);
    // A first child of the anchor, a deeper row and a chain token.
    const StopTokens stops{f.tokens()[1], f.tokens()[std::min(3U, f.rowCount(0) - 1)], chains[lanes - 1].tokens[1]};
    // A cycle's anchor is no stop token: the runtime emits a stop anchor without a cycle.
    if (std::ranges::any_of(trees, [&](const DraftTreeLane &tree) { return stops.contains(tree.anchor); }))
      continue;
    run(backend, DraftSelector(vocabulary, stops), f, trees);
    for (uint32_t lane = 0; lane < lanes; ++lane) {
      const uint32_t first = lane * kStride;
      for (uint32_t row = 1; row < f.rowCount(lane); ++row)
        require(!stops.contains(f.tokens()[first + row]), "a tree held a stop token's row");
      const auto reference = referenceTree(latticeOf(f, lane, 0.0F, trees[lane]), trees[lane], chains[lane], stops);
      if (!reference)
        continue;
      ++checked;
      requireTree(f, lane, trees[lane].anchor, *reference,
                  "stop trial " + std::to_string(trial) + " lane " + std::to_string(lane));
    }
  }
}

// A row that is not finite gives no row past its depth.
void nonFiniteRowDrawsNothing(MetalBackend &backend) {
  constexpr uint32_t vocabulary = 1003, kNonFinite = 1;
  Random random(0x6e616e72);
  const std::array patterns{Pattern::Peaked};
  const Fixture f = makeFixture(backend, vocabulary, 1, random, patterns, 0.4F);
  std::fill_n(static_cast<float *>(f.logits.contents()) + uint64_t{kNonFinite} * vocabulary, vocabulary,
              std::numeric_limits<float>::quiet_NaN());
  std::fill_n(static_cast<uint16_t *>(f.buffers.selectorHidden.contents()) + uint64_t{kNonFinite} * kRank, kRank,
              uint16_t{0x7fc0});
  const DraftSelector selector(vocabulary);
  run(backend, selector, f, std::array{DraftTreeLane{7, kBlock - 1, 0, kChildren, DraftCalibration{}, 0.7F, 0x5eed}});
  bool none = f.rowCount(0) > 1;
  for (uint32_t row = 0; row < f.rowCount(0); ++row)
    none = none && f.tree()[row].depth <= kNonFinite;
  require(none, "a sampled lane took a child of a proposal row that is not finite");
}

// At temperature 0.01 q^(1/T) underflows fp32 for every candidate below 0.4.
void lowTemperatureDraws(MetalBackend &backend) {
  constexpr uint32_t vocabulary = 1003;
  Random random(0x636f6c64);
  const std::array patterns{Pattern::Peaked};
  const Fixture f = makeFixture(backend, vocabulary, kLanes, random, patterns, 0.0F);
  auto *logits = static_cast<float *>(f.logits.contents());
  for (uint32_t lane = 0; lane < kLanes; ++lane)
    for (uint32_t row = 0; row < kPositions; ++row) {
      float *values = logits + (uint64_t{lane} * kPositions + row) * vocabulary;
      std::fill(values, values + vocabulary, -8.0F);
      for (uint32_t i = 0; i < kCandidates; ++i)
        values[(37 * (lane + 1) + 61 * i) % vocabulary] = i == 0 && lane % 2 ? 7.0F : 5.0F;
    }
  const DraftSelector selector(vocabulary);
  std::vector<DraftTreeLane> trees;
  for (uint32_t lane = 0; lane < kLanes; ++lane)
    trees.push_back({7, kBlock - 1, 0, childrenOf(5), DraftCalibration{}, 0.01F, splash::test::noiseHash(lane + 1)});
  run(backend, selector, f, trees);
  for (uint32_t lane = 0; lane < kLanes; ++lane) {
    require(f.rowCount(lane) > 1, "a sampled lane at temperature 0.01 took no child");
    for (uint32_t row = 1; row < f.rowCount(lane); ++row)
      require(f.scores()[2 * (lane * kStride + row)] > 0.0F && f.scores()[2 * (lane * kStride + row)] <= 1.0F,
              "a row at temperature 0.01 has no probability");
    if (const auto reference = referenceTree(latticeOf(f, lane, 0.0F, trees[lane]), trees[lane], {}))
      requireTree(f, lane, 7, *reference, "temperature 0.01 lane " + std::to_string(lane));
  }
}

// A chain the target selects whatever its logits (a thinking end) takes the first rows in order.
void forcedChain(MetalBackend &backend) {
  constexpr uint32_t vocabulary = 1003;
  Random random(0x666f7263);
  const std::array patterns{Pattern::Peaked};
  const Fixture f = makeFixture(backend, vocabulary, 2, random, patterns, 0.1F);
  const DraftSelector selector(vocabulary);
  const std::array<uint32_t, 3> end{vocabulary - 6, vocabulary - 7, vocabulary - 3};
  for (uint32_t lane = 0; lane < 2; ++lane) {
    std::copy(end.begin(), end.end(), f.chainTokens(lane));
    std::fill_n(f.chainRates(lane), end.size() * kAgreements, 1.0F);
  }
  const std::array trees{DraftTreeLane{5, kBlock - 1, 3, 0}, DraftTreeLane{9, 2, 3, 0}};
  run(backend, selector, f, trees);
  for (uint32_t lane = 0; lane < 2; ++lane) {
    const uint32_t made = std::min(3U, trees[lane].depth) + 1;
    std::vector<Node> rows{Node{}};
    for (uint32_t d = 0; d + 1 < made; ++d)
      rows.push_back({std::vector<uint32_t>(end.begin(), end.begin() + d + 1), d, -1.0, 1.0});
    requireTree(f, lane, trees[lane].anchor, rows, "forced chain lane " + std::to_string(lane));
  }
}

// A chain's row takes the probability of the draft step that joins it.
void chainRowsTheDraftJoins(MetalBackend &backend) {
  constexpr uint32_t vocabulary = 1003;
  constexpr float kRate = 0.995F;
  constexpr uint32_t kChained = SPLASH_DRAFT_PROPOSAL_TOKENS;
  const std::array patterns{Pattern::Peaked};
  uint32_t checked = 0;
  for (uint32_t trial = 0; checked < 8; ++trial) {
    require(trial < 64, "the reference found too few unambiguous joined chains");
    Random random(0x6a6f696e + trial);
    const Fixture f = makeFixture(backend, vocabulary, 2, random, patterns, 0.4F);
    const DraftSelector selector(vocabulary);
    std::array trees{DraftTreeLane{random.next() % vocabulary, kBlock - 1, kChained, 2},
                     DraftTreeLane{random.next() % vocabulary, kBlock - 1, kChained, 2}};
    run(backend, selector, f, trees);
    std::array<Chain, 2> chains;
    bool chainFirst = true;
    for (uint32_t lane = 0; lane < 2; ++lane) {
      const Lattice l = latticeOf(f, lane);
      // The first draft step's estimate is its q, so the chain's first row comes first below its rate.
      chainFirst = chainFirst && l.q[0][0][l.ranked[0][0][0]] < kRate - 0.002;
      uint32_t predecessor = 0;
      for (uint32_t d = 0; d < kChained; ++d) {
        const uint32_t index = l.ranked[d][predecessor][0];
        chains[lane].tokens.push_back(l.ids[d][index]);
        chains[lane].rates.push_back({kRate, kRate, kRate, kRate});
        predecessor = index;
      }
      std::copy(chains[lane].tokens.begin(), chains[lane].tokens.end(), f.chainTokens(lane));
      std::fill_n(f.chainRates(lane), kChained * kAgreements, kRate);
    }
    if (!chainFirst)
      continue;
    run(backend, selector, f, trees);
    std::array<std::optional<std::vector<Node>>, 2> references;
    for (uint32_t lane = 0; lane < 2; ++lane)
      references[lane] = referenceTree(latticeOf(f, lane), trees[lane], chains[lane]);
    if (!references[0] || !references[1])
      continue;
    ++checked;
    for (uint32_t lane = 0; lane < 2; ++lane)
      requireTree(f, lane, trees[lane].anchor, *references[lane],
                  "joined chain trial " + std::to_string(trial) + " lane " + std::to_string(lane));
    for (uint32_t lane = 0; lane < 2; ++lane) {
      const float joined = f.scores()[2 * (lane * kStride + 1)];
      require(f.tokens()[lane * kStride + 1] == chains[lane].tokens[0] && joined > 0.0F && joined <= 1.0F,
              "a chain's row the draft joined did not take its draft probability");
    }
  }
}

// Slope 0 estimates every candidate at 0.3, so four children are capped at 1, 0.7, 0.4 and 0.1.
void siblingsShareTheirParent(MetalBackend &backend) {
  constexpr uint32_t vocabulary = 1003;
  Random random(0x73686172);
  const std::array patterns{Pattern::Uniform};
  const Fixture f = makeFixture(backend, vocabulary, 1, random, patterns, 0.1F);
  const DraftSelector selector(vocabulary);
  DraftCalibration flat;
  flat.slope = 0.0F;
  flat.intercepts.fill(std::log(0.3F / 0.7F));
  run(backend, selector, f, std::array{DraftTreeLane{7, kChildren, 0, kChildren, flat}});
  require(f.rowCount(0) == kChildren + 1, "the anchor did not take its children");
  double left = 1.0;
  for (uint32_t row = 1; row <= kChildren; ++row) {
    const double want = std::min(0.3, left);
    require(std::fabs(f.scores()[2 * row + 1] - want) <= 1e-5 && std::fabs(f.caps()[row] - left) <= 1e-5,
            "child " + std::to_string(row) + " is estimated at " + std::to_string(f.scores()[2 * row + 1]) +
                " of cap " + std::to_string(f.caps()[row]) + ", not " + std::to_string(want) + " of " +
                std::to_string(left));
    left -= want;
  }
}

// A chain child at 0.97 leaves its row's draft children 0.03 together, a draft's candidate or not.
void chainCountsAgainstItsSiblings(MetalBackend &backend) {
  constexpr uint32_t vocabulary = 1003;
  constexpr float kRate = 0.97F;
  Random random(0x63686169);
  const std::array patterns{Pattern::Uniform};
  const Fixture f = makeFixture(backend, vocabulary, 2, random, patterns, 0.1F);
  const DraftSelector selector(vocabulary);
  DraftCalibration flat;
  flat.slope = 0.0F;
  flat.intercepts.fill(std::log(0.01F / 0.99F));
  flat.intercepts[0] = std::log(0.3F / 0.7F);
  const std::array trees{DraftTreeLane{7, 3, 1, kChildren, flat}, DraftTreeLane{9, 3, 1, kChildren, flat}};
  run(backend, selector, f, trees);
  std::array<uint32_t, 2> chain{};
  std::array<uint32_t, 2> beside{};
  for (uint32_t lane = 0; lane < 2; ++lane) {
    const Lattice l = latticeOf(f, lane);
    const auto &ranked = l.ranked[0][0];
    if (lane == 0) {
      chain[lane] = l.ids[0][ranked[0]];
      beside[lane] = l.ids[0][ranked[1]];
    } else {
      while (std::ranges::find(l.ids[0], chain[lane]) != l.ids[0].end())
        ++chain[lane];
      beside[lane] = l.ids[0][ranked[0]];
    }
    *f.chainTokens(lane) = chain[lane];
    std::fill_n(f.chainRates(lane), kAgreements, kRate);
  }
  run(backend, selector, f, trees);
  const double left = 1.0 - double(kRate);
  for (uint32_t lane = 0; lane < 2; ++lane) {
    const std::string label = "chain beside its siblings, lane " + std::to_string(lane);
    const uint32_t first = lane * kStride;
    const auto estimate = [&](uint32_t row) { return double(f.scores()[2 * (first + row) + 1]); };
    require(f.rowCount(lane) == 4, label + ": the tree holds " + std::to_string(f.rowCount(lane)) + " rows, not 4");
    require(f.tokens()[first + 1] == chain[lane] && std::fabs(estimate(1) - kRate) <= 1e-6 &&
                f.caps()[first + 1] == 1.0F,
            label + ": the chain's row is not row 1 at its rate, capped at 1");
    require(lane == 0 ? f.scores()[2 * (first + 1)] >= 0.0F : f.scores()[2 * (first + 1)] == -1.0F,
            label + ": the chain's row is joined by the draft's likeliest step only where it is that token");
    require(f.tokens()[first + 2] == beside[lane] && f.tree()[first + 2].parent == 0 &&
                std::fabs(estimate(2) - left) <= 1e-6 && std::fabs(f.caps()[first + 2] - left) <= 1e-6,
            label + ": the draft row beside the chain is estimated " + std::to_string(estimate(2)) + " of cap " +
                std::to_string(f.caps()[first + 2]) + ", not what the chain left, " + std::to_string(left));
    require(f.tree()[first + 3].parent != 0, label + ": a third child of the anchor outranked the draft's next step");
    requireChildrenWithinParents(f, lane, label);
  }
}

struct DrawnTree final {
  std::vector<uint32_t> tokens;
  std::vector<uint32_t> parents;
  std::vector<float> estimates;
};

DrawnTree drawTree(Random &random, uint32_t rows, uint32_t anchor) {
  DrawnTree t;
  t.tokens.push_back(anchor);
  t.parents.push_back(SPLASH_TREE_ROOT);
  t.estimates.push_back(1.0F);
  for (uint32_t row = 1; row < rows; ++row) {
    t.tokens.push_back(100 + random.next() % 900);
    t.parents.push_back(random.next() % row);
    // An exact 1 or 0 now and then.
    const uint32_t kind = random.next() % 10;
    const float below = t.estimates.back();
    const float estimate = kind == 0 ? below : kind == 1 ? 0.0F : below * 0.5F * (random.unit() + 1.0F);
    t.estimates.push_back(std::min(estimate, t.estimates[t.parents.back()]));
  }
  return t;
}

// A knapsack apart from the rule's order: best[n] holds the most expected tokens the lanes so far take in n rows.
double bestAssignment(const std::vector<DrawnTree> &trees, uint32_t rows, uint32_t cap, float floor) {
  constexpr double kNone = -std::numeric_limits<double>::infinity();
  std::vector<double> best(rows + 1, kNone);
  best[0] = 0.0;
  for (const DrawnTree &t : trees) {
    const uint32_t longest = std::min<uint32_t>(cap, static_cast<uint32_t>(t.tokens.size()));
    std::vector<double> next(rows + 1, kNone);
    double expected = 0.0;
    for (uint32_t kept = 1; kept <= longest && (kept == 1 || t.estimates[kept - 1] >= floor); ++kept) {
      expected += kept == 1 ? 1.0 : t.estimates[kept - 1];
      for (uint32_t taken = 0; taken + kept <= rows; ++taken)
        next[taken + kept] = std::max(next[taken + kept], best[taken] + expected);
    }
    best = std::move(next);
  }
  return *std::max_element(best.begin(), best.end());
}

// By estimate, the earlier lane's and then its earlier row first among equal ones, to the first below `floor`.
std::vector<uint32_t> ruleAssignment(const std::vector<DrawnTree> &trees, uint32_t rows, uint32_t cap, float floor) {
  const uint32_t lanes = static_cast<uint32_t>(trees.size());
  std::vector<std::pair<float, uint32_t>> order;
  for (uint32_t lane = 0; lane < lanes; ++lane)
    for (uint32_t row = 1; row < trees[lane].estimates.size(); ++row)
      order.emplace_back(trees[lane].estimates[row], lane);
  std::stable_sort(order.begin(), order.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
  std::vector<uint32_t> taken(lanes, 1U);
  uint32_t total = lanes;
  for (const auto &entry : order) {
    if (total == rows || entry.first < floor)
      break;
    if (taken[entry.second] == cap)
      continue;
    ++taken[entry.second];
    ++total;
  }
  return taken;
}

// The buffers draft_verify_rows reads and writes, for a step of `rows` rows.
DraftSelectorBuffers verifyBuffers(MetalBackend &backend, uint32_t lanes, uint32_t rows) {
  DraftSelectorBuffers b{};
  b.treeTokens = allocate(backend, uint64_t{lanes} * kStride * 4);
  b.trees = allocate(backend, uint64_t{lanes} * kStride * sizeof(TreeRow));
  b.treeScores = allocate(backend, uint64_t{lanes} * kStride * 8);
  b.treeSizes = allocate(backend, uint64_t{lanes} * 4);
  b.inputTokens = allocate(backend, uint64_t{rows} * 4);
  b.treeRows = allocate(backend, uint64_t{rows} * sizeof(TreeRow));
  b.laneRows = allocate(backend, uint64_t{lanes} * sizeof(LaneRows));
  b.blockRows = {allocate(backend, sizeof(LaneRows)), allocate(backend, sizeof(LaneRows))};
  return b;
}

// Row `row` of a lane's tree as the selector leaves it.
void writeTreeRow(const DraftSelectorBuffers &b, uint32_t lane, uint32_t row, uint32_t token, TreeRow place,
                  float estimate) {
  const uint32_t at = lane * kStride + row;
  static_cast<uint32_t *>(b.treeTokens.contents())[at] = token;
  static_cast<TreeRow *>(b.trees.contents())[at] = place;
  static_cast<float *>(b.treeScores.contents())[2 * at] = float(row) * 0.01F;
  static_cast<float *>(b.treeScores.contents())[2 * at + 1] = estimate;
}

// draft_verify_rows on the GPU; returns each lane's rows of the step.
const LaneRows *layOut(MetalBackend &backend, const DraftSelectorBuffers &b, StepRows step, float floor = 0.0F) {
  CommandGraph graph;
  DraftSelector::addVerifyRows(graph, b, step, floor);
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  return static_cast<const LaneRows *>(b.laneRows.contents());
}

// Each lane holds the first rows its tree took, as the rule says, and no assignment expects more tokens.
void verifyRowsLayout(MetalBackend &backend) {
  Random random(0xb0d9e7);
  uint32_t short_ = 0, floored = 0;
  for (uint32_t trial = 0; trial < 600; ++trial) {
    const uint32_t lanes = lanesOf(trial);
    const uint32_t cap = 1 + random.next() % kBlock;
    const uint32_t rows = lanes + random.next() % (lanes * cap - lanes + 1);
    std::vector<DrawnTree> trees;
    const DraftSelectorBuffers b = verifyBuffers(backend, lanes, rows);
    for (uint32_t lane = 0; lane < lanes; ++lane) {
      const uint32_t size = 1 + random.next() % kBlock;
      trees.push_back(drawTree(random, size, 7 + lane));
      static_cast<uint32_t *>(b.treeSizes.contents())[lane] = size;
      std::vector<uint32_t> depth(size), ancestors(size);
      for (uint32_t row = 0; row < size; ++row) {
        const uint32_t parent = trees[lane].parents[row];
        depth[row] = row ? depth[parent] + 1 : 0;
        ancestors[row] = (row ? ancestors[parent] : 0U) | (1U << row);
        writeTreeRow(b, lane, row, trees[lane].tokens[row],
                     {ancestors[row], static_cast<uint16_t>(parent), static_cast<uint16_t>(depth[row])},
                     row ? trees[lane].estimates[row] : 0.0F);
      }
    }
    // A GPU flushes a floor below the least normal float to none, so a zero estimate's next float is that one.
    const DrawnTree &some = trees[random.next() % lanes];
    const float estimate = some.estimates[random.next() % some.estimates.size()];
    const uint32_t kind = random.next() % 6;
    const float floor = kind < 2    ? 0.0F
                        : kind == 2 ? estimate
                        : kind == 3 ? std::nextafter(std::max(estimate, std::numeric_limits<float>::min()), 2.0F)
                        : kind == 4 ? 0.5F * (random.unit() + 1.0F)
                                    : 1.5F;
    // A row holds 0xBAD, no tree's token, until the layout writes it.
    std::fill_n(static_cast<uint32_t *>(b.inputTokens.contents()), rows, 0xBADu);
    const LaneRows *laneRows = layOut(backend, b, {lanes, rows, cap}, floor);
    const std::string label = "verify rows trial " + std::to_string(trial) + ", floor " + std::to_string(floor);

    const std::vector<uint32_t> rule = ruleAssignment(trees, rows, cap, floor);
    floored += rule != ruleAssignment(trees, rows, cap, 0.0F);
    double expected = 0.0;
    uint32_t first = 0;
    for (uint32_t lane = 0; lane < lanes; ++lane) {
      require(laneRows[lane].first == first && laneRows[lane].rows == rule[lane],
              label + ": lane " + std::to_string(lane) + " holds rows " + std::to_string(laneRows[lane].first) +
                  " to " + std::to_string(laneRows[lane].first + laneRows[lane].rows) + ", not the " +
                  std::to_string(rule[lane]) + " it took from row " + std::to_string(first));
      require(rule[lane] <= std::min<uint32_t>(cap, trees[lane].tokens.size()),
              label + ": a lane's rows left its tree or its cap");
      for (uint32_t row = 0; row < rule[lane]; ++row)
        expected += row ? trees[lane].estimates[row] : 1.0;
      first += laneRows[lane].rows;
    }
    require(first <= rows, label + ": the lanes hold more rows than the step");
    const double best = bestAssignment(trees, rows, cap, floor);
    require(expected >= best * (1.0 - 1e-6), label + ": draft_verify_rows chose " + std::to_string(expected) +
                                                 " expected tokens where " + std::to_string(best) + " were possible");
    // The step's rows past the lanes' are of no lane.
    short_ += first < rows;
    for (uint32_t slot = first; slot < rows; ++slot)
      require(static_cast<const uint32_t *>(b.inputTokens.contents())[slot] == trees[0].tokens[0],
              label + ": row " + std::to_string(slot) + " of no lane is not lane 0's anchor");

    // Each lane's rows in preorder.
    for (uint32_t lane = 0; lane < lanes; ++lane) {
      const DrawnTree &t = trees[lane];
      const uint32_t kept = rule[lane];
      std::vector<uint32_t> order;
      std::function<void(uint32_t)> visit = [&](uint32_t row) {
        order.push_back(row);
        for (uint32_t child = row + 1; child < kept; ++child)
          if (t.parents[child] == row)
            visit(child);
      };
      visit(0);
      std::vector<uint32_t> placed(kept), depth(kept), ancestors(kept);
      for (uint32_t at = 0; at < kept; ++at)
        placed[order[at]] = at;
      for (uint32_t at = 0; at < kept; ++at) {
        const uint32_t row = order[at];
        const uint32_t parent = at ? placed[t.parents[row]] : SPLASH_TREE_ROOT;
        depth[at] = at ? depth[parent] + 1 : 0;
        ancestors[at] = (at ? ancestors[parent] : 0U) | (1U << at);
        const uint32_t slot = laneRows[lane].first + at;
        const TreeRow &got = static_cast<const TreeRow *>(b.treeRows.contents())[slot];
        require(static_cast<const uint32_t *>(b.inputTokens.contents())[slot] == t.tokens[row] &&
                    got.parent == parent && got.depth == depth[at] && got.ancestors == ancestors[at],
                label + ": lane " + std::to_string(lane) + "'s row " + std::to_string(at) +
                    " is not its tree's in preorder");
      }
    }
  }
  // The trials must cover steps with spare rows and floors that leave rows out.
  require(short_ >= 100, "only " + std::to_string(short_) + " of 600 trials left rows of no lane");
  require(floored >= 100, "the floor left rows out of only " + std::to_string(floored) + " of 600 trials");
}

// A floor takes the rows at it, the next float over it does not, and one over every estimate leaves the anchors, whose
// estimates are not read.
void verifyRowsFloor(MetalBackend &backend) {
  constexpr uint32_t lanes = 2, cap = 8, rows = lanes * cap;
  const std::array<std::vector<float>, lanes> estimates{
      {{0.0F, 0.9F, 0.5F, 0.5F, 0.25F, 0.1F}, {0.0F, 0.5F, 0.3F, 0.0F}}};
  const DraftSelectorBuffers b = verifyBuffers(backend, lanes, rows);
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    static_cast<uint32_t *>(b.treeSizes.contents())[lane] = static_cast<uint32_t>(estimates[lane].size());
    for (uint32_t row = 0; row < estimates[lane].size(); ++row)
      writeTreeRow(b, lane, row, 100 * (lane + 1) + row, chainRow(row), estimates[lane][row]);
  }
  struct Case final {
    float floor;
    std::array<uint32_t, lanes> held;
  };
  for (const Case &c : {Case{0.0F, {6, 4}}, Case{0.5F, {4, 2}}, Case{std::nextafter(0.5F, 1.0F), {2, 1}},
                        Case{1.5F, {1, 1}}}) {
    std::fill_n(static_cast<uint32_t *>(b.inputTokens.contents()), rows, 0xBADu);
    std::fill_n(static_cast<TreeRow *>(b.treeRows.contents()), rows, chainRow(5));
    const LaneRows *laneRows = layOut(backend, b, {lanes, rows, cap}, c.floor);
    const auto *tree = static_cast<const TreeRow *>(b.treeRows.contents());
    const auto *tokens = static_cast<const uint32_t *>(b.inputTokens.contents());
    const std::string label = "verify rows at a floor of " + std::to_string(c.floor) + ": ";
    uint32_t first = 0;
    for (uint32_t lane = 0; lane < lanes; ++lane) {
      const uint32_t held = laneRows[lane].rows;
      require(held >= 1 && laneRows[lane].first == first && tokens[first] == 100 * (lane + 1),
              label + "lane " + std::to_string(lane) + " does not hold its anchor after the lanes before it");
      require(held == c.held[lane],
              label + "lane " + std::to_string(lane) + " took " + std::to_string(held) + " rows, not " +
                  std::to_string(c.held[lane]) +
                  (held > c.held[lane] ? ": rows under the floor" : ": it left out rows at the floor or above it"));
      for (uint32_t row = 0; row < held; ++row)
        require(tokens[first + row] == 100 * (lane + 1) + row,
                label + "a lane's rows are not the first of its chain");
      first += held;
    }
    for (uint32_t slot = first; slot < rows; ++slot)
      require(tokens[slot] == 100 && !tree[slot].ancestors && tree[slot].parent == SPLASH_TREE_ROOT &&
                  !tree[slot].depth,
              label + "row " + std::to_string(slot) + " of no lane is not lane 0's anchor without a path or a parent");
  }
}

// A step's rows go to the likeliest rows of every lane's tree, up to the cap.
void verifyRowsAcrossLanes(MetalBackend &backend) {
  constexpr uint32_t lanes = 2, rows = 12, cap = 8;
  const DraftSelectorBuffers b = verifyBuffers(backend, lanes, rows);
  // Lane 0's chain stays likely, lane 1's falls off at once.
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    const uint32_t size = std::min(kBlock, 8U);
    static_cast<uint32_t *>(b.treeSizes.contents())[lane] = size;
    float estimate = 1.0F;
    for (uint32_t row = 0; row < size; ++row, estimate *= lane ? 0.3F : 0.95F)
      writeTreeRow(b, lane, row, 100 * (lane + 1) + row, chainRow(row), estimate);
  }
  const LaneRows *laneRows = layOut(backend, b, {lanes, rows, cap});
  // Lane 0 to the cap, lane 1's anchor and its 3 likeliest, packed in lane order.
  require(laneRows[0].first == 0 && laneRows[0].rows == cap && laneRows[1].first == cap &&
              laneRows[1].rows == rows - cap,
          "the step's rows did not go to the likeliest rows across lanes, packed in lane order");
}

// A lone lane's step past a block also lays its rows out as two blocks, the second empty where the first holds them all.
void verifyRowsOfTwoBlocks(MetalBackend &backend) {
  for (const uint32_t size : {5U, kBlock, kBlock + 1, kStride}) {
    const DraftSelectorBuffers b = verifyBuffers(backend, 1, kStride);
    *static_cast<uint32_t *>(b.treeSizes.contents()) = size;
    for (uint32_t row = 0; row < size; ++row) writeTreeRow(b, 0, row, 100 + row, chainRow(row), 1.0F);
    const LaneRows *lane = layOut(backend, b, {1, kStride, kStride});
    const auto *first = static_cast<const LaneRows *>(b.blockRows[0].contents());
    const auto *second = static_cast<const LaneRows *>(b.blockRows[1].contents());
    const uint32_t held = std::min(size, kBlock);
    require(lane->first == 0 && lane->rows == size && first->first == 0 && first->rows == held &&
                second->first == held && second->rows == size - held,
            "a chain of " + std::to_string(size) + " rows was not split into its two blocks");
    for (uint32_t row = 0; row < size; ++row)
      require(static_cast<const uint32_t *>(b.inputTokens.contents())[row] == 100 + row,
              "a chain of two blocks is out of order");
  }
}

// Lanes of a narrower subset, the subset and the whole vocabulary compute what each does alone; ties between blocks go
// to the lower token.
void lanesOfTheirOwnVocabularies(MetalBackend &backend) {
  constexpr uint32_t vocabulary = 248320;
  constexpr std::array<DraftVocabulary, 3> vocabularies{{{95744, 248000}, {148288, 248000}, {}}};
  const std::array patterns{Pattern::Peaked, Pattern::Ties, Pattern::Uniform, Pattern::Sparse};
  for (const uint32_t lanes : {3U, 8U, uint32_t{SPLASH_MAXIMUM_BATCH_WIDTH}})
    for (const uint32_t shards : {2U, kShards, kMostShards}) {
      // A batch's lanes, 0.9 GB of logits, at one shard count.
      if (lanes == SPLASH_MAXIMUM_BATCH_WIDTH && shards != kShards) continue;
      Random random(0x766f63 + lanes * 64 + shards);
      Fixture f = makeFixture(backend, vocabulary, lanes, random, patterns, 0.1F);
      f.shards = shards;
      // Lane l proposes from vocabulary (l + 1) % 3.
      const MetalBuffer rows = f.logits, hidden = f.buffers.selectorHidden;
      const auto *full = static_cast<const float *>(rows.contents());
      std::vector<uint32_t> order;
      std::array<uint32_t, 3> holding{};
      for (uint32_t v = 3; v-- > 0;) {
        for (uint32_t lane = 0; lane < lanes; ++lane)
          if ((lane + 1) % 3 == v) order.push_back(lane);
        holding[v] = uint32_t(order.size());
      }
      DraftLogits layout;
      f.logits = f.buffers.logits = allocate(backend, uint64_t{lanes} * kPositions * vocabulary * sizeof(float));
      f.buffers.selectorHidden = allocate(backend, hidden.sizeBytes());
      auto *blocks = static_cast<float *>(f.logits.contents());
      std::fill_n(blocks, uint64_t{lanes} * kPositions * vocabulary, INFINITY);
      uint64_t first = 0;
      for (uint32_t v = 0; v < 3; ++v) {
        const auto added = v ? vocabularies[v].rowsPast(vocabularies[v - 1]) : vocabularies[0].rows(vocabulary);
        const uint32_t stride = added[0].count + added[1].count;
        layout.add(added, stride, holding[v], first);
        for (uint32_t place = 0; place < holding[v]; ++place)
          for (uint32_t position = 0; position < kPositions; ++position) {
            const float *row = full + (uint64_t{order[place]} * kPositions + position) * vocabulary;
            float *to = blocks + first + (uint64_t{place} * kPositions + position) * stride;
            for (const Projection::RowRange range : added) to = std::copy_n(row + range.first, range.count, to);
          }
        first += uint64_t{holding[v]} * kPositions * stride;
      }
      for (uint32_t place = 0; place < lanes; ++place) {
        layout.places[order[place]] = uint8_t(place);
        std::copy_n(static_cast<const uint16_t *>(hidden.contents()) + uint64_t{order[place]} * kPositions * kRank,
                    uint64_t{kPositions} * kRank,
                    static_cast<uint16_t *>(f.buffers.selectorHidden.contents()) + uint64_t{place} * kPositions * kRank);
      }
      f.layout = layout;
      const DraftSelector selector(vocabulary);
      std::vector<DraftTreeLane> trees;
      for (uint32_t lane = 0; lane < lanes; ++lane)
        trees.push_back({17 * lane + 3, kBlock - 1, 0, kChildren, DraftCalibration{}, lane % 2 ? 0.8F : 0.0F,
                         splash::test::noiseHash(lane + 1)});
      run(backend, selector, f, trees);
      for (uint32_t lane = 0; lane < lanes; ++lane) {
        const DraftVocabulary own = vocabularies[(lane + 1) % 3];
        Fixture alone = makeFixture(backend, vocabulary, 1, random, patterns, 0.1F, own);
        alone.shards = shards;
        alone.codebooks = f.codebooks;
        for (uint32_t position = 0; position < kPositions; ++position) {
          const float *row = full + (uint64_t{lane} * kPositions + position) * vocabulary;
          float *to = static_cast<float *>(alone.logits.contents()) + uint64_t{position} * alone.stride;
          for (const Projection::RowRange range : own.rows(vocabulary)) to = std::copy_n(row + range.first, range.count, to);
        }
        std::copy_n(static_cast<const uint16_t *>(hidden.contents()) + uint64_t{lane} * kPositions * kRank,
                    uint64_t{kPositions} * kRank, static_cast<uint16_t *>(alone.buffers.selectorHidden.contents()));
        run(backend, selector, alone, std::span(trees).subspan(lane, 1));
        const std::string label = "lane " + std::to_string(lane) + " of " + std::to_string(lanes) + " at " +
                                  std::to_string(shards) + " shards: ";
        constexpr uint32_t ranked = kPositions * kCandidates;
        for (uint32_t i = 0; i < ranked; ++i)
          require(own.holds(f.candidates(lane)[i]) || f.candidates(lane)[i] == SPLASH_NO_TOKEN,
                  label + "a candidate outside its vocabulary");
        require(std::equal(f.candidates(lane), f.candidates(lane) + ranked, alone.candidates(0)) &&
                    !std::memcmp(f.unary(lane), alone.unary(0), ranked * sizeof(float)),
                label + "its candidates are not those it takes alone");
        require(!std::memcmp(f.edges(lane, 1, 0), alone.edges(0, 1, 0),
                             uint64_t{kPositions - 1} * kCandidates * kCandidates * sizeof(float)),
                label + "its edges are not those it takes alone");
        const uint32_t at = lane * kStride, size = f.rowCount(lane);
        require(size == alone.rowCount(0) && std::equal(f.tokens() + at, f.tokens() + at + size, alone.tokens()) &&
                    !std::memcmp(f.scores() + 2 * at, alone.scores(), 2 * size * sizeof(float)),
                label + "its tree is not the one it grows alone");
      }
    }
}

// Each buffer the selector and the verify rows reach, at its extent and one element short.
void bufferExtents(MetalBackend &backend) {
  constexpr uint32_t vocabulary = 1003, lanes = 3;
  Random random(0x657874);
  const std::array patterns{Pattern::Peaked};
  const Fixture f = makeFixture(backend, vocabulary, lanes, random, patterns, 0.1F);
  const DraftSelector selector(vocabulary);
  const std::array trees{DraftTreeLane{1, 3, 0, 2}, DraftTreeLane{2, kBlock - 1, 2, 1},
                         DraftTreeLane{3, kBlock - 1, 0, 4}};
  const DraftLogits whole = DraftLogits::of({}, vocabulary, vocabulary, lanes);
  const uint64_t candidates = uint64_t{lanes} * kPositions * kCandidates;
  const uint64_t rows = uint64_t{lanes} * kStride;
  for (const auto &[member, bytes, element, what] :
       std::initializer_list<std::tuple<MetalBuffer DraftSelectorBuffers::*, uint64_t, uint64_t, const char *>>{
           {&DraftSelectorBuffers::logits, uint64_t{lanes} * kPositions * vocabulary * 4, 4, "draft logits"},
           {&DraftSelectorBuffers::partialIds, candidates * kMostShards * 4, 4, "draft selector partial id"},
           {&DraftSelectorBuffers::partialValues, candidates * (kMostShards + kCandidates) * 4, 4,
            "draft selector partial value"},
           {&DraftSelectorBuffers::candidates, candidates * 4, 4, "draft candidate"},
           {&DraftSelectorBuffers::unary, candidates * 4, 4, "draft candidate score"},
           {&DraftSelectorBuffers::selectorHidden, uint64_t{lanes} * kPositions * kRank * 2, 2, "draft selector hidden"},
           {&DraftSelectorBuffers::chainTokens, uint64_t{lanes} * kChain * 4, 4, "draft tree chain token"},
           {&DraftSelectorBuffers::chainRates, uint64_t{lanes} * kChain * kAgreements * 4, 4, "draft tree chain rate"},
           {&DraftSelectorBuffers::treeTokens, rows * 4, 4, "draft tree token"},
           {&DraftSelectorBuffers::trees, rows * sizeof(TreeRow), sizeof(TreeRow), "draft tree row"},
           {&DraftSelectorBuffers::treeScores, rows * 8, 4, "draft tree score"},
           {&DraftSelectorBuffers::treeSizes, uint64_t{lanes} * 4, 4, "draft tree size"},
           {&DraftSelectorBuffers::treeCaps, rows * 4, 4, "draft tree cap"}})
    requireExtent(backend, f.buffers.*member, bytes, element, what, [&](CommandGraph &graph, const MetalBuffer &buffer) {
      DraftSelectorBuffers changed = f.buffers;
      changed.*member = buffer;
      selector.add(graph, changed, f.codebooks, whole, trees, kShards, 0.0F, kPositions);
    });
  // Over a subset, a logits row holds its columns.
  constexpr DraftVocabulary subset{512, 960};
  requireExtent(backend, f.buffers.logits, uint64_t{lanes} * kPositions * subset.columns(vocabulary) * 4, 4, "draft logits",
                [&](CommandGraph &graph, const MetalBuffer &buffer) {
                  DraftSelectorBuffers changed = f.buffers;
                  changed.logits = buffer;
                  selector.add(graph, changed, f.codebooks,
                               DraftLogits::of(subset, vocabulary, subset.columns(vocabulary), lanes), trees, kShards, 0.0F,
                               kPositions);
                });
  for (const auto &[member, what] :
       {std::pair{&DraftCodebooks::predecessor, "draft predecessor codebook"},
        std::pair{&DraftCodebooks::successor, "draft successor codebook"}})
    requireExtent(backend, f.codebooks.*member, uint64_t{vocabulary} * kRank * 2, 2, what,
                  [&](CommandGraph &graph, const MetalBuffer &buffer) {
                    DraftCodebooks changed = f.codebooks;
                    changed.*member = buffer;
                    selector.add(graph, f.buffers, changed, whole, trees, kShards, 0.0F, kPositions);
                  });
  const StepRows step{lanes, 2 * lanes + 1, 3};
  for (const auto &[member, bytes, element, what] :
       std::initializer_list<std::tuple<MetalBuffer DraftSelectorBuffers::*, uint64_t, uint64_t, const char *>>{
           {&DraftSelectorBuffers::treeTokens, rows * 4, 4, "draft tree token"},
           {&DraftSelectorBuffers::trees, rows * sizeof(TreeRow), sizeof(TreeRow), "draft tree row"},
           {&DraftSelectorBuffers::treeScores, rows * 8, 4, "draft tree score"},
           {&DraftSelectorBuffers::treeSizes, uint64_t{lanes} * 4, 4, "draft tree size"},
           {&DraftSelectorBuffers::inputTokens, uint64_t{step.rows} * 4, 4, "verify input token"},
           {&DraftSelectorBuffers::treeRows, uint64_t{step.rows} * sizeof(TreeRow), sizeof(TreeRow),
            "verify tree row"},
           {&DraftSelectorBuffers::laneRows, uint64_t{lanes} * sizeof(LaneRows), sizeof(LaneRows), "verify lane rows"}})
    requireExtent(backend, f.buffers.*member, bytes, element, what, [&](CommandGraph &graph, const MetalBuffer &buffer) {
      DraftSelectorBuffers changed = f.buffers;
      changed.*member = buffer;
      DraftSelector::addVerifyRows(graph, changed, step);
    });
}

// The power of two nearest the rows' share of the resident threadgroups, from 2 to the most.
void shardLaw() {
  // 80 resident threadgroups: 11.4 a row is past 8 sqrt(2), 2.9 past 2 sqrt(2).
  require(DraftSelector::shards(1, 20, 16) == 16 && DraftSelector::shards(4, 20, 16) == 4 &&
              DraftSelector::shards(8, 20, 16) == 2,
          "the shard law missed a 20-core GPU's shares");
  // 5.7 a row is past 4 sqrt(2), 5.6 is short of it.
  require(DraftSelector::shards(1, 10, 16) == 8 && DraftSelector::shards(1, 39, 4) == 4,
          "the shard law missed the nearest power of two");
  require(DraftSelector::shards(1, 80, 16) == kMostShards && DraftSelector::shards(8, 1, 1) == 2,
          "the shard law left its bounds");
  rejects([] { static_cast<void>(DraftSelector::shards(0, 20, 16)); }, "invalid draft selector batch",
          "a law of no lanes was accepted");
  rejects([] { static_cast<void>(DraftSelector::shards(kLanes + 1, 20, 16)); }, "invalid draft selector batch",
          "a law of more lanes than a batch was accepted");
  rejects([] { static_cast<void>(DraftSelector::shards(1, 0, 16)); },
          "a draft selector's shards are of a GPU's cores", "a law of no cores was accepted");
}

void invalidRequests(MetalBackend &backend) {
  rejects([] { DraftSelector(0); }, "invalid draft selector vocabulary",
          "a selector over no vocabulary was accepted");
  constexpr uint32_t vocabulary = 1024;
  Random random(0x696e76);
  const std::array patterns{Pattern::Peaked};
  const Fixture f = makeFixture(backend, vocabulary, 2, random, patterns, 0.1F);
  const DraftSelector selector(vocabulary);
  CommandGraph graph;
  const auto add = [&](std::span<const DraftTreeLane> lanes) {
    selector.add(graph, f.buffers, f.codebooks, DraftLogits::of({}, vocabulary, vocabulary, uint32_t(lanes.size())), lanes,
                 kShards);
  };
  rejects([&] { add({}); }, "invalid draft selector batch", "a selection of no lane was accepted");
  const std::array<DraftTreeLane, kLanes + 1> tooMany{};
  rejects([&] { add(tooMany); }, "invalid draft selector batch", "a selection of more lanes than a batch was accepted");
  // Tokens past the vocabulary, and a trailing part before the leading one's end.
  for (const DraftVocabulary tokens : {DraftVocabulary{0, 1025}, DraftVocabulary{600, 500}})
    rejects([&] { static_cast<void>(DraftLogits::of(tokens, vocabulary, vocabulary, 1)); },
            "a draft's tokens lie in its vocabulary", "a draft vocabulary that is no part of one was accepted");
  const std::array pair{DraftTreeLane{1, 3, 0, 1}, DraftTreeLane{2, 3, 0, 1}};
  const auto laid = [&](const DraftLogits &logits) { selector.add(graph, f.buffers, f.codebooks, logits, pair, kShards); };
  rejects([&] { laid(DraftLogits::of({}, vocabulary + 64, vocabulary + 64, 2)); },
          "a draft's tokens lie in its vocabulary", "logits of tokens past the selector's vocabulary were accepted");
  // No logits, or not of every lane.
  rejects([&] { laid(DraftLogits::of({0, 1024}, vocabulary, vocabulary, 2)); }, "a draft's first logits hold every lane",
          "a selection of no tokens was accepted");
  rejects([&] { laid(DraftLogits::of({}, vocabulary, vocabulary, 1)); }, "a draft's first logits hold every lane",
          "a selection whose first logits leave a lane out was accepted");
  // Rows narrower than the tokens' columns, a later block of more lanes or none, and lanes that share a place.
  rejects([&] { laid(DraftLogits::of({}, vocabulary, vocabulary - 1, 2)); },
          "a draft's logits rows hold its tokens' columns", "logits rows narrower than the tokens were accepted");
  for (const uint32_t later : {0U, 2U}) {
    DraftLogits blocks = DraftLogits::of({64, 512}, vocabulary, 576, 2);
    blocks.runs[1].lanes = 1;
    blocks.add(std::array{Projection::RowRange{64, 448}}, 448, later, 0);
    rejects([&] { laid(blocks); }, "a draft's later logits hold no more lanes",
            "a block of more lanes than the one before it, or of none, was accepted");
  }
  DraftLogits shared = DraftLogits::of({}, vocabulary, vocabulary, 2);
  shared.places[1] = 0;
  rejects([&] { laid(shared); }, "a draft's lanes each have a place of their own", "two lanes at one place were accepted");
  rejects([&] {
    DraftLogits blocks;
    for (uint32_t block = 0; block <= SPLASH_DRAFT_TOKEN_RUNS; ++block)
      blocks.add(std::array{Projection::RowRange{64 * block, 64}}, 64, 2, 0);
  }, "a draft's logits hold at most SPLASH_DRAFT_TOKEN_RUNS runs", "more runs than the kernels take were accepted");
  for (const uint32_t bad : {0U, 1U, 3U, 12U, 2 * kMostShards})
    rejects([&] {
      selector.add(graph, f.buffers, f.codebooks, DraftLogits::of({}, vocabulary, vocabulary, 2), pair, bad);
    },
            "a draft selector's rows take a power of two of shards, 2 to its most",
            "an impossible shard count was accepted");
  // A tree deeper than its rows, a chain past them and more children than the kernel ranks.
  for (const DraftTreeLane &bad : {DraftTreeLane{1, kBlock, 0, 1}, DraftTreeLane{1, 3, kBlock, 1},
                                   DraftTreeLane{1, 3, 0, SPLASH_TREE_CHILDREN + 1}})
    rejects([&] { add(std::array{bad}); }, "invalid draft tree lane", "an impossible tree lane was accepted");
  DraftCalibration slope, intercept;
  slope.slope = NAN;
  intercept.intercepts[3] = INFINITY;
  for (const DraftCalibration &bad : {slope, intercept})
    rejects([&] { add(std::array{DraftTreeLane{1, 3, 0, 1}, DraftTreeLane{1, 3, 0, 1, bad}}); },
            "invalid draft tree calibration", "an invalid calibration was accepted");
  // No lane, or past a batch; no cap, or past a block; fewer rows than anchors, or more than the caps hold.
  for (const StepRows &bad : {StepRows{0, 1, 1}, StepRows{kLanes + 1, kLanes + 1, 1}, StepRows{2, 4, 0}, StepRows{2, 4, kStride + 1},
                              StepRows{2, 1, 2}, StepRows{2, 5, 2}})
    rejects([&] { DraftSelector::addVerifyRows(graph, f.buffers, bad); }, "invalid decode step rows",
            "impossible step rows were encoded");
  require(graph.empty(), "an invalid draft selector request encoded a graph");
  for (const float bad : {NAN, -0.25F, INFINITY})
    rejects([&] { DraftSelector::addVerifyRows(graph, f.buffers, StepRows{2, 2 * kBlock, kBlock}, bad); },
            "invalid verify rows floor", "an impossible floor was encoded");
  require(graph.empty(), "an invalid floor encoded a graph");
  CommandGraph encoded;
  DraftSelector::addVerifyRows(encoded, f.buffers, StepRows{2, 2 * kBlock, kBlock}, 0.25F);
  require(!encoded.empty(), "valid verify rows were not encoded");
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 2)
      throw std::invalid_argument("usage: draft-selector METALLIB");
    MetalBackend backend(argv[1]);
    invalidRequests(backend);
    bufferExtents(backend);
    shardLaw();
    for (const uint32_t lanes : checkedLanes(kLanes))
      chainCase(backend, 248320, lanes, kShards);
    // Many chunks a shard, fewer columns than a shard's threads, and an odd count.
    for (const uint32_t shards : kShardCounts)
      for (const uint32_t vocabulary : {270005U, 1003U, 249U})
        for (const uint32_t lanes : {1U, 3U, kLanes})
          chainCase(backend, vocabulary, lanes, shards);
    // The Qwen families' subsets, one that misaligns the vectors, and either part alone.
    for (const uint32_t shards : {2U, kMostShards})
      for (const auto &[vocabulary, tokens] :
           {std::pair{248320U, DraftVocabulary{148288, 248000}}, std::pair{1003U, DraftVocabulary{512, 960}},
            std::pair{1003U, DraftVocabulary{517, 1003}}, std::pair{1003U, DraftVocabulary{0, 389}}})
        for (const uint32_t lanes : {1U, kLanes})
          chainCase(backend, vocabulary, lanes, shards, tokens);
    // A padded head's columns past the tokens hold +infinity and are never read.
    for (const uint32_t shards : {2U, kMostShards})
      for (const auto &[vocabulary, pad] : {std::pair{200058U, 6U}, std::pair{1003U, 21U}})
        for (const uint32_t lanes : {1U, kLanes})
          chainCase(backend, vocabulary, lanes, shards, {}, pad);
    lanesOfTheirOwnVocabularies(backend);
    treesMatchTheReference(backend, 0.0F);
    treesMatchTheReference(backend, 30.0F);
    stopTokensEndTrees(backend);
    nonFiniteRowDrawsNothing(backend);
    lowTemperatureDraws(backend);
    forcedChain(backend);
    chainRowsTheDraftJoins(backend);
    siblingsShareTheirParent(backend);
    chainCountsAgainstItsSiblings(backend);
    verifyRowsLayout(backend);
    verifyRowsFloor(backend);
    verifyRowsAcrossLanes(backend);
    verifyRowsOfTwoBlocks(backend);
    std::cout << "draft_selector_metal_test: PASS\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "draft_selector_metal_test: FAIL: " << error.what() << '\n';
    return 1;
  }
}
