// Target sampling against a direct CPU reference: penalties, exclusions, selections, thinking cutoffs and acceptance.
// Data within float rounding of a cut or of a draw's second best fail as ambiguous instead of passing by chance.
#include "ChainRows.hpp"
#include "NoiseReference.hpp"
#include "PenaltyReference.hpp"
#include "TestBuffers.hpp"
#include "TestChecks.hpp"
#include "TestLanes.hpp"
#include "metal/MetalBackend.hpp"
#include "ops/DraftSelector.hpp"
#include "ops/Embedding.hpp"
#include "ops/LaneRows.hpp"
#include "ops/Sampling.hpp"

#import <Foundation/Foundation.h>

#include "metal/abi/Sampling.h"

#include <algorithm>
#include <bit>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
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

// target-sampling-16 builds lanes of a verify block's 16 rows.
#ifndef TARGET_SAMPLING_LANE_ROWS
#define TARGET_SAMPLING_LANE_ROWS splash::ops::kNarrowLaneRows
#endif
constexpr uint32_t kRows = TARGET_SAMPLING_LANE_ROWS;
constexpr uint32_t kMaskRows = SPLASH_TARGET_VERIFY_ROWS + 1;
constexpr uint32_t kBlock = SPLASH_TARGET_VERIFY_ROWS;
constexpr uint32_t kPositions = SPLASH_DRAFT_PROPOSAL_TOKENS;
constexpr uint32_t kLanes = SPLASH_MAXIMUM_BATCH_WIDTH;
constexpr float kFloatMax = std::numeric_limits<float>::max();
// Below every spike of fillRow.
constexpr StopTokens kStopTokens{1, 2};

using splash::test::chainRow;
using splash::test::checkedLanes;
using splash::test::noiseExponential;
using splash::test::penaltyMatches;
using splash::test::referencePenalty;
using splash::test::rejects;
using splash::test::rowsEnd;
using splash::test::require;
using splash::test::tiled;
using splash::test::unselectableLogit;

// Two in the first shard of the vocabulary and two in the last.
StopTokens shardEdgeStopTokens(uint32_t vocabulary) {
  return {1, 2, vocabulary - 2, vocabulary - 1};
}

class Random final {
public:
  explicit Random(uint64_t seed) : state_(seed) {}
  // Uniform in [-1, 1).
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
      backend.allocateBuffer(bytes, BufferStorage::Shared, "target sampling");
  std::memset(buffer.contents(), 0, bytes);
  return buffer;
}

void drawNoise(std::span<SamplingPolicy> policies, Random &random) {
  for (SamplingPolicy &policy : policies)
    policy.noise = uint64_t{random.next()} << 32 | random.next();
}

// Lane l is bit l.
static_assert(kLanes <= 64, "a lane mask holds every lane");

// Every mask of up to four lanes; past them no lane, every lane, each alone, and alternate ones.
std::vector<uint64_t> laneMasks(uint32_t lanes) {
  const uint64_t all = ~uint64_t{0} >> (64 - lanes);
  std::vector<uint64_t> masks;
  if (lanes <= SPLASH_DEFAULT_LANES) {
    for (uint64_t mask = 0; mask <= all; ++mask) masks.push_back(mask);
    return masks;
  }
  masks = {0, all, 0xAAAAAAAAAAAAAAAAULL & all};
  for (uint32_t lane = 0; lane < lanes; ++lane) masks.push_back(uint64_t{1} << lane);
  return masks;
}

// Over every lane, as test::tiled repeats a pattern.
constexpr uint64_t tiledMask(uint8_t eight) { return eight * 0x0101010101010101ULL; }

// Each lane's kRows rows at lane x kRows.
std::vector<LaneRows> blocks(size_t lanes) {
  std::vector<LaneRows> result;
  for (uint32_t lane = 0; lane < lanes; ++lane)
    result.push_back({lane * kRows, kRows});
  return result;
}

StepRows blockStep(size_t lanes) {
  const auto count = static_cast<uint32_t>(lanes);
  return {count, count * kRows, kRows};
}

// Writes the lanes' rows to `buffers` as a proposer does; the step ends with the last lane's.
StepRows layOut(const SamplingBuffers &buffers, std::span<const LaneRows> rows) {
  auto *laneRows = static_cast<LaneRows *>(buffers.laneRows.contents());
  uint32_t most = 0;
  for (uint32_t lane = 0; lane < rows.size(); ++lane) {
    laneRows[lane] = rows[lane];
    most = std::max(most, rows[lane].rows);
  }
  const auto lanes = static_cast<uint32_t>(rows.size()), end = static_cast<uint32_t>(rowsEnd(rows));
  return {lanes, end, most > kNarrowLaneRows ? SPLASH_TARGET_VERIFY_ROWS : verifyLaneCap(end, lanes)};
}

// Row `offset` of each lane's block of `stride`.
std::vector<uint32_t> initialRows(size_t lanes, uint32_t offset, uint32_t stride = kRows) {
  std::vector<uint32_t> result;
  for (uint32_t lane = 0; lane < lanes; ++lane)
    result.push_back(lane * stride + offset);
  return result;
}

void writeChains(const MetalBuffer &tree, std::span<const LaneRows> lanes) {
  auto *rows = static_cast<TreeRow *>(tree.contents());
  for (const LaneRows &lane : lanes)
    for (uint32_t row = 0; row < lane.rows; ++row)
      rows[lane.first + row] = chainRow(row);
}

MetalBuffer chainTree(MetalBackend &backend, std::span<const LaneRows> lanes) {
  MetalBuffer buffer = allocate(backend, rowsEnd(lanes) * sizeof(TreeRow));
  writeChains(buffer, lanes);
  return buffer;
}

struct Batch final {
  SamplingBuffers buffers;
  uint32_t vocabulary = 0;
  uint32_t rows = 0;

  [[nodiscard]] float *logits() const {
    return static_cast<float *>(buffers.logits.contents());
  }
  [[nodiscard]] float *row(uint32_t index) const {
    return logits() + uint64_t{index} * vocabulary;
  }
  [[nodiscard]] const uint32_t *outputTokens() const {
    return static_cast<const uint32_t *>(buffers.outputTokens.contents());
  }
  [[nodiscard]] uint32_t *inputTokens() const {
    return static_cast<uint32_t *>(buffers.inputTokens.contents());
  }
  [[nodiscard]] uint32_t *masks() const {
    return static_cast<uint32_t *>(buffers.constraintMasks.contents());
  }
  [[nodiscard]] const TargetVocabularyRow &record(uint32_t index) const {
    return static_cast<const TargetVocabularyRow *>(
        buffers.vocabularyRows.contents())[index];
  }
  [[nodiscard]] uint32_t maskWords() const { return (vocabulary + 31) / 32; }
  // Outputs a missing dispatch would leave behind cannot pass as results.
  void poison() const {
    for (const auto &buffer :
         {buffers.partialMasses, buffers.vocabularyRows, buffers.argmaxValues,
          buffers.argmaxIndices, buffers.outputTokens})
      std::memset(buffer.contents(), 0xA5, buffer.sizeBytes());
  }
};

Batch makeBatch(MetalBackend &backend, uint32_t vocabulary, uint32_t lanes) {
  const uint32_t rows = lanes * kRows;
  const auto space = Sampling::workspace(rows);
  return {SamplingBuffers{
              allocate(backend, uint64_t{rows} * vocabulary * sizeof(float)),
              allocate(backend, space.partialMassesBytes),
              allocate(backend, space.vocabularyRowsBytes),
              allocate(backend,
                       uint64_t{lanes} * kMaskRows * ((vocabulary + 31) / 32) * 4),
              allocate(backend, uint64_t{rows} * sizeof(uint32_t)),
              allocate(backend, space.argmaxValuesBytes),
              allocate(backend, space.argmaxIndicesBytes),
              allocate(backend, uint64_t{rows} * sizeof(uint32_t)),
              chainTree(backend, blocks(lanes)),
              allocate(backend, uint64_t{lanes} * sizeof(LaneRows)),
              allocate(backend, uint64_t{lanes} * kBlock * sizeof(uint32_t))},
          vocabulary, rows};
}

// One command over each policy's block of kRows verify rows, and over a first token from each policy's row.
void runVerify(MetalBackend &backend, const Sampling &sampling, std::span<const SamplingPolicy> policies,
               const Batch &batch, const StopTokens &stops, const PenaltyTable &penalties = {}) {
  CommandGraph graph;
  sampling.addVerify(graph, policies, batch.buffers, layOut(batch.buffers, blocks(policies.size())), stops, penalties);
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
}
void runInitial(MetalBackend &backend, const Sampling &sampling, std::span<const SamplingPolicy> policies,
                const Batch &batch, std::span<const uint32_t> rows, const StopTokens &stops,
                const PenaltyTable &penalties = {}) {
  CommandGraph graph;
  sampling.addInitial(graph, policies, batch.buffers, rows, stops, penalties);
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
}

// `best` far above every other token.
void fillBest(const Batch &batch, uint32_t row, uint32_t best) {
  float *values = batch.row(row);
  for (uint32_t token = 0; token < batch.vocabulary; ++token)
    values[token] = -4.0F + float(token % 7) * 0.01F;
  values[best] = 8.0F;
}

// Low noise with forty distinct spikes, all above the stop tokens.
void fillRow(float *row, uint32_t vocabulary, Random &random) {
  for (uint32_t token = 0; token < vocabulary; ++token)
    row[token] = -8.0F + 3.0F * random.unit() * random.unit();
  for (uint32_t spike = 0; spike < 40; ++spike) {
    const uint32_t token = 3 + random.next() % (vocabulary - 3);
    row[token] = 1.0F + 0.25F * float(spike) + 0.1F * random.unit();
  }
}

// The tokens a row may select: its mask row's, less the stop tokens its lane excludes.
struct Admission final {
  const uint32_t *mask = nullptr;
  bool excludesStop = false;
  StopTokens stops = kStopTokens;

  [[nodiscard]] bool operator()(uint32_t token) const {
    if (mask && !(mask[token / 32] & (1U << (token % 32))))
      return false;
    return !excludesStop || !stops.contains(token);
  }
};

// Selectable admitted tokens, value descending, id ascending.
std::vector<uint32_t> referenceBest(const float *row, uint32_t vocabulary,
                                    uint32_t count, Admission admits = {}) {
  std::vector<uint32_t> order;
  for (uint32_t token = 0; token < vocabulary; ++token)
    if (admits(token) && !unselectableLogit(row[token]))
      order.push_back(token);
  const auto beats = [&](uint32_t a, uint32_t b) {
    return row[a] > row[b] || (row[a] == row[b] && a < b);
  };
  const size_t keep = std::min<size_t>(count, order.size());
  std::partial_sort(order.begin(), order.begin() + keep, order.end(), beats);
  order.resize(keep);
  return order;
}

// SPLASH_NO_TOKEN when no admitted logit is selectable.
uint32_t referenceArgmax(const float *row, uint32_t vocabulary,
                         Admission admits = {}) {
  const std::vector<uint32_t> best = referenceBest(row, vocabulary, 1, admits);
  return best.empty() ? SPLASH_NO_TOKEN : best.front();
}

// How close, relative to the top-k mass, a top_p cut may lie to a preceding mass before float sums decide the token.
constexpr double kTopPMargin = 1e-5;
// How close, relative to the larger of the cut and the row's maximum, a logit may lie to the min_p cut.
constexpr double kMinPMargin = 1e-5;

// The admitted tokens by logit, cut by min_p, then top_k, then top_p of the mass kept so far; margin is the distance of
// the top_p target from the nearest preceding mass. Tokens within a margin of a cut are ambiguous.
struct Distribution final {
  std::vector<uint32_t> order;
  float maximum = 0.0F;
  double mass = 0.0;
  double margin = 1.0;
  double ambiguousMass = 0.0;
  std::vector<double> probabilities;
  // Of the tokens it keeps and the ambiguous ones.
  std::vector<double> weights;
  std::vector<bool> ambiguous;

  [[nodiscard]] double probability(uint32_t token) const {
    return token < probabilities.size() ? probabilities[token] : 0.0;
  }
};

Distribution referenceDistribution(const float *row, uint32_t vocabulary,
                                   const SamplingPolicy &policy,
                                   Admission admits = {}) {
  Distribution result;
  std::vector<uint32_t> &order = result.order;
  for (uint32_t token = 0; token < vocabulary; ++token)
    if (admits(token))
      order.push_back(token);
  std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
    return row[a] > row[b] || (row[a] == row[b] && a < b);
  });
  result.maximum = row[order.front()];
  const double maximum = result.maximum;
  const auto weight = [&](uint32_t token) {
    return std::exp((double(row[token]) - maximum) / policy.temperature);
  };
  result.ambiguous.assign(vocabulary, false);
  result.weights.assign(vocabulary, 0.0);
  if (policy.minP > 0.0F) {
    const double cut =
        maximum + double(policy.temperature) * std::log(double(policy.minP));
    const double tolerance =
        kMinPMargin * std::max({1.0, std::fabs(cut), std::fabs(maximum)});
    size_t kept = 0;
    for (size_t rank = 0;
         rank < order.size() && row[order[rank]] >= cut - tolerance; ++rank) {
      if (row[order[rank]] >= cut)
        kept = rank + 1;
      // The heaviest token and its ties always stay.
      if (std::fabs(row[order[rank]] - cut) <= tolerance &&
          row[order[rank]] != result.maximum &&
          (!policy.topK || rank < policy.topK)) {
        result.ambiguous[order[rank]] = true;
        result.weights[order[rank]] = weight(order[rank]);
        result.ambiguousMass += result.weights[order[rank]];
      }
    }
    order.resize(kept);
  }
  if (policy.topK && policy.topK < order.size())
    order.resize(policy.topK);
  double topMass = 0.0;
  for (const uint32_t token : order)
    topMass += weight(token);
  if (policy.topP < 1.0F) {
    // The tokens min_p may keep or drop move the mass top_p measures against.
    const double slack = kTopPMargin + result.ambiguousMass / topMass;
    const double target = double(policy.topP) * topMass;
    size_t kept = order.size();
    double before = 0.0;
    for (size_t rank = 0; rank < order.size(); ++rank) {
      const double distance = std::fabs(before - target) / topMass;
      result.margin = std::min(result.margin, distance);
      if (distance <= slack) {
        result.ambiguous[order[rank]] = true;
        result.weights[order[rank]] = weight(order[rank]);
        result.ambiguousMass += result.weights[order[rank]];
      }
      if (before > target && kept == order.size())
        kept = rank;
      if (before > target * (1.0 + slack) + slack * topMass)
        break;
      before += weight(order[rank]);
    }
    order.resize(kept);
  }
  result.probabilities.assign(vocabulary, 0.0);
  for (const uint32_t token : order)
    result.mass += result.weights[token] = weight(token);
  for (const uint32_t token : order)
    result.probabilities[token] = weight(token) / result.mass;
  result.ambiguousMass /= result.mass;
  return result;
}

// The token of the largest weight over its noise at `depth`, within the GPU's float rounding; an ambiguous one may lead
// or not.
void requireDraw(uint32_t token, const Distribution &target, uint64_t noise, uint32_t depth,
                 const std::string &label) {
  require(token < target.weights.size() && target.weights[token] > 0.0,
          label + ": drew token " + std::to_string(token) + ", which has no weight");
  const double drawn = target.weights[token] / noiseExponential(noise, depth, token);
  for (const uint32_t other : target.order)
    require(target.ambiguous[other] ||
                target.weights[other] / noiseExponential(noise, depth, other) <= drawn * (1.0 + 1e-4),
            label + ": drew token " + std::to_string(token) + ", behind token " + std::to_string(other));
}

void requireMaximum(const TargetVocabularyRow &record,
                    const Distribution &target, const std::string &label) {
  require(record.maximum == target.maximum,
          label + ": the scan's largest logit differs");
}

void requireSampledRow(const Batch &batch, uint32_t index, uint64_t noise,
                       const Distribution &target, const std::string &label) {
  requireMaximum(batch.record(index), target, label);
  requireDraw(batch.outputTokens()[index], target, noise, index % kRows, label);
}

// A selection writes the first token after a prompt at its row.
void requireInitialDraw(const Batch &batch, uint32_t row, uint64_t noise,
                        const Distribution &target, const std::string &label) {
  requireMaximum(batch.record(row), target, label);
  requireDraw(batch.outputTokens()[row], target, noise, 0, label);
}

std::span<uint32_t> tableRow(const MetalBuffer &table, uint32_t vocabulary,
                             uint32_t row) {
  return {static_cast<uint32_t *>(table.contents()) + uint64_t{row} * vocabulary,
          vocabulary};
}

// Each row with its own words: prompt bits, small counts, and a few at the 2^20-token output limit.
MetalBuffer penaltyTable(MetalBackend &backend, uint32_t vocabulary) {
  MetalBuffer table = allocate(backend, uint64_t{kLanes} * vocabulary * 4);
  for (uint32_t slot = 0; slot < kLanes; ++slot) {
    Random random(0x7461626c65 + slot);
    std::span<uint32_t> words = tableRow(table, vocabulary, slot);
    for (uint32_t token = 0; token < vocabulary; ++token) {
      const uint32_t draw = random.next() % 64;
      uint32_t word = draw < 8 + 6 * slot ? SPLASH_PENALTY_PROMPT_BIT : 0U;
      if (draw % 3 == 0)
        word += 1 + draw % (slot + 3);
      if (draw == 63 && token % 7 == 0)
        word = (word & SPLASH_PENALTY_PROMPT_BIT) + (1U << 20);
      words[token] = word;
    }
  }
  return table;
}

// How often the token is among the lane's verify input rows 1..r.
uint32_t draftedCount(const uint32_t *inputs, uint32_t row, uint32_t token) {
  uint32_t count = 0;
  for (uint32_t input = 1; input <= row; ++input)
    count += inputs[input] == token ? 1U : 0U;
  return count;
}

// Penalized from the lane's words, or bitwise unchanged.
void requirePenalizedRows(const Batch &batch, const std::vector<float> &original,
                          uint32_t lane, uint32_t first, uint32_t rows,
                          std::span<const uint32_t> words,
                          const SamplingPenalties &penalties, bool verify,
                          const std::string &label) {
  const uint32_t vocabulary = batch.vocabulary;
  const float *logits = batch.logits();
  const uint32_t *inputs = batch.inputTokens() + uint64_t{lane} * kRows;
  for (uint32_t row = first; row < first + rows; ++row) {
    const uint64_t origin = (uint64_t{lane} * kRows + row) * vocabulary;
    for (uint32_t token = 0; token < vocabulary; ++token) {
      const float before = original[origin + token];
      const float after = logits[origin + token];
      const uint32_t word = words.empty() ? 0U : words[token];
      const uint32_t count = (word & SPLASH_PENALTY_COUNT_MASK) +
                             (verify ? draftedCount(inputs, row, token) : 0U);
      const bool prompt = (word & SPLASH_PENALTY_PROMPT_BIT) != 0;
      const bool matches = penalties.active()
                               ? penaltyMatches(after, before, count, prompt, penalties)
                               : std::memcmp(&after, &before, sizeof(float)) == 0;
      if (!matches)
        throw std::runtime_error(label + ": row " + std::to_string(row) + " token " +
                                 std::to_string(token) + " wrote " + std::to_string(after) +
                                 " for " + std::to_string(before));
    }
  }
}

// Not the lane indices: plan lanes do not follow state lanes.
constexpr std::array<std::array<uint32_t, 4>, 4> kTableRows{{{3}, {2, 0}, {1, 3, 0}, {2, 0, 3, 1}}};

std::vector<uint32_t> tableRows(uint32_t lanes) {
  std::vector<uint32_t> rows;
  for (uint32_t lane = 0; lane < lanes; ++lane)
    rows.push_back(kTableRows[std::min(lanes, 4u) - 1][lane % 4] + lane / 4 * 4);
  return rows;
}

// Every penalty; presence alone; none, without stop tokens; and a repetition below 1, which raises repeated tokens.
const std::array<SamplingPolicy, 4> kMixedPolicies{
    SamplingPolicy{32, 0.8F, 0.95F, false, false, {1.3F, 0.5F, 0.25F}},
    SamplingPolicy{1, 0.0F, 1.0F, true, false, {1.0F, 1.5F, 0.0F}},
    SamplingPolicy{20, 1.2F, 0.9F, false, true, {}},
    SamplingPolicy{1, 0.0F, 1.0F, false, false, {0.8F, -2.0F, 2.0F}}};

// With greedy lanes only the batch runs the argmax kernels alone.
void penalties(MetalBackend &backend, uint32_t vocabulary, uint32_t lanes,
               bool argmaxPath, uint32_t &changedSelections) {
  Random random(0x70656e + uint64_t{vocabulary} * 8 + lanes * 2 + argmaxPath);
  Sampling sampling(vocabulary);
  const Batch batch = makeBatch(backend, vocabulary, lanes);
  const MetalBuffer table = penaltyTable(backend, vocabulary);
  for (uint32_t row = 0; row < batch.rows; ++row) {
    fillRow(batch.row(row), vocabulary, random);
    // A stop token leads every other row, so that excluding it matters.
    if (row % 2)
      batch.row(row)[kStopTokens.ids[0]] = 13.0F;
  }
  for (uint32_t index = 0; index < lanes * kMaskRows * batch.maskWords();
       ++index)
    batch.masks()[index] = 0xB6DB6DB6U ^ index;
  std::vector<SamplingPolicy> policies;
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    SamplingPolicy policy = kMixedPolicies[lane % 4];
    if (argmaxPath)
      policy = {1, 0.0F, 1.0F, false, false,
                kMixedPolicies[lane % 4 == 2 ? 0 : lane % 4].penalties};
    policies.push_back(policy);
    // The draft repeats a token among the row's best, so that its counts move selections.
    const std::vector<uint32_t> best =
        referenceBest(batch.row(lane * kRows), vocabulary, 10);
    const std::array<uint32_t, kRows> inputs{
        best[9], best[0], best[1], best[0], best[2], best[3], best[1], best[4]};
    std::copy(inputs.begin(), inputs.end(),
              batch.inputTokens() + uint64_t{lane} * kRows);
  }
  drawNoise(policies, random);
  const std::vector<uint32_t> rows = tableRows(lanes);
  const std::vector<float> original(batch.logits(),
                                    batch.logits() + uint64_t{batch.rows} * vocabulary);
  const std::string label = std::string(argmaxPath ? "argmax" : "mixed") +
                            " penalties B" + std::to_string(lanes) +
                            " vocabulary " + std::to_string(vocabulary);
  const auto words = [&](uint32_t lane) {
    return tableRow(table, vocabulary, rows[lane]);
  };

  batch.poison();
  runVerify(backend, sampling, policies, batch, kStopTokens, {table, rows});
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    requirePenalizedRows(batch, original, lane, 0, kRows, words(lane),
                         policies[lane].penalties, true, label + " verify");
    for (uint32_t row = lane * kRows; row < (lane + 1) * kRows; ++row) {
      const SamplingPolicy &policy = policies[lane];
      const Admission admits{
          policy.constrained
              ? batch.masks() + (uint64_t{lane} * kMaskRows + row % kRows + 1) *
                                    batch.maskWords()
              : nullptr,
          policy.excludesStopTokens};
      if (policy.samples()) {
        requireSampledRow(batch, row, policy.noise,
                          referenceDistribution(batch.row(row), vocabulary,
                                                policy, admits),
                          label + " verify row " + std::to_string(row));
        continue;
      }
      const uint32_t token = batch.outputTokens()[row];
      require(token == referenceArgmax(batch.row(row), vocabulary, admits),
              label + ": a greedy verify row lost its penalized argmax");
      const float *unpenalized = original.data() + uint64_t{row} * vocabulary;
      changedSelections +=
          token != referenceArgmax(unpenalized, vocabulary, admits) ? 1U : 0U;
    }
  }

  // Row = lane, as Runtime::submitInitialSelection writes them, and a row at an offset into blocks of kRows.
  for (const auto &[stride, offset] : {std::pair{1U, 0U}, std::pair{kRows, 5U}}) {
    const std::vector<uint32_t> selectedRows = initialRows(policies.size(), offset, stride);
    std::copy(original.begin(), original.end(), batch.logits());
    batch.poison();
    runInitial(backend, sampling, policies, batch, selectedRows, kStopTokens, {table, rows});
    const std::string layout = " at lane x " + std::to_string(stride) + " + " + std::to_string(offset);
    for (uint32_t row = 0; row < lanes * kRows; ++row)
      if (std::ranges::find(selectedRows, row) == selectedRows.end())
        requirePenalizedRows(batch, original, 0, row, 1, {}, {}, false, label + " initial" + layout + ", unselected row");
    for (uint32_t lane = 0; lane < lanes; ++lane) {
      const SamplingPolicy &policy = policies[lane];
      const std::string lanePrefix = label + " initial lane " + std::to_string(lane) + layout;
      const uint32_t row = selectedRows[lane];
      requirePenalizedRows(batch, original, 0, row, 1, words(lane), policy.penalties, false, lanePrefix);
      const float *selected = batch.row(row);
      const Admission admits{
          policy.constrained
              ? batch.masks() + uint64_t{lane} * kMaskRows * batch.maskWords()
              : nullptr,
          policy.excludesStopTokens};
      if (policy.samples())
        requireInitialDraw(batch, row, policy.noise, referenceDistribution(selected, vocabulary, policy, admits),
                           lanePrefix);
      else
        require(batch.outputTokens()[row] == referenceArgmax(selected, vocabulary, admits),
                lanePrefix + ": the initial token lost its penalized argmax");
    }
  }
}

AcceptanceBuffers acceptanceBuffers(MetalBackend &backend, const Batch &batch, uint32_t lanes) {
  return {batch.buffers.inputTokens, batch.buffers.treeRows, batch.buffers.outputTokens,
          allocate(backend, lanes * sizeof(uint32_t)), allocate(backend, lanes * sizeof(uint32_t)),
          allocate(backend, lanes * sizeof(uint32_t)), batch.buffers.laneRows};
}

// None where the second best or an ambiguous token lies within float rounding of the draw.
std::optional<uint32_t> referenceDraw(const Distribution &target, uint64_t noise, uint32_t depth) {
  uint32_t best = 0;
  double first = 0.0, second = 0.0;
  for (uint32_t token = 0; token < target.weights.size(); ++token) {
    if (!(target.weights[token] > 0.0))
      continue;
    const double score = target.weights[token] / noiseExponential(noise, depth, token);
    if (score > first) {
      second = std::exchange(first, score);
      best = token;
    } else {
      second = std::max(second, score);
    }
  }
  return second <= first * (1.0 - 1e-3) && !target.ambiguous[best] ? std::optional(best) : std::nullopt;
}

// Every verify row has nearly the same logits, so that only its draft tokens' counts move its selection: row r must
// select what a sequential decode would, and acceptance must stop at the first wrong draft.
void speculativeExactness(MetalBackend &backend, uint32_t samplingMask) {
  constexpr uint32_t vocabulary = 1003;
  constexpr uint32_t lanes = 2;
  constexpr std::array<uint32_t, lanes> kSlots{3, 1};
  // Lane 1 drafts every token right and takes the bonus row.
  constexpr std::array<uint32_t, lanes> kWrongAt{3, kPositions};
  const std::array<SamplingPenalties, lanes> penalties{
      SamplingPenalties{1.2F, 2.0F, 2.0F}, SamplingPenalties{1.0F, 1.5F, 0.0F}};
  Random random(0x73706563 + samplingMask);
  Sampling sampling(vocabulary);
  const Batch batch = makeBatch(backend, vocabulary, lanes);
  const MetalBuffer table = penaltyTable(backend, vocabulary);
  const AcceptanceBuffers acceptance = acceptanceBuffers(backend, batch, lanes);

  std::vector<SamplingPolicy> policies;
  std::array<std::array<uint32_t, kRows>, lanes> expectedOutput{};
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    const bool sampled = (samplingMask >> lane) & 1U;
    policies.push_back({sampled ? 32U : 1U, sampled ? 0.9F : 0.0F, 0.9F, false,
                        false, penalties[lane]});
    std::span<const uint32_t> words = tableRow(table, vocabulary, kSlots[lane]);
    std::vector<uint32_t> counts(vocabulary);
    for (uint32_t token = 0; token < vocabulary; ++token)
      counts[token] = words[token] & SPLASH_PENALTY_COUNT_MASK;
    uint32_t *inputs = batch.inputTokens() + lane * kRows;
    policies[lane].noise = uint64_t{random.next()} << 32 | random.next();
    inputs[0] = 5 + lane;
    std::vector<float> base(vocabulary);
    fillRow(base.data(), vocabulary, random);
    for (uint32_t row = 0; row < kRows; ++row) {
      float *logits = batch.row(lane * kRows + row);
      for (uint32_t token = 0; token < vocabulary; ++token)
        logits[token] = base[token] + 0.01F * random.unit();
      // What a sequential decode selects from at this position.
      std::vector<float> penalized(logits, logits + vocabulary);
      for (uint32_t token = 0; token < vocabulary; ++token)
        penalized[token] = referencePenalty(
            logits[token], counts[token],
            (words[token] & SPLASH_PENALTY_PROMPT_BIT) != 0, penalties[lane]);
      const std::vector<uint32_t> order =
          referenceBest(penalized.data(), vocabulary, 8);
      require(penalized[order[0]] - penalized[order[1]] > 1e-4F,
              "test data is ambiguous at a greedy selection");
      uint32_t selection = order[0];
      if (sampled) {
        const auto drawn = referenceDraw(referenceDistribution(penalized.data(), vocabulary, policies[lane]),
                                         policies[lane].noise, row);
        require(drawn.has_value(), "test data is ambiguous at a draw");
        selection = *drawn;
      }
      // The selection until the wrong position, then a candidate near the eighth best.
      const uint32_t draft = row < kWrongAt[lane] ? selection : order[7] == selection ? order[6] : order[7];
      if (row <= kWrongAt[lane])
        expectedOutput[lane][row] = selection;
      if (row == kPositions)
        break;
      inputs[row + 1] = draft;
      ++counts[draft];
    }
  }

  batch.poison();
  CommandGraph graph;
  sampling.addVerify(graph, policies, batch.buffers, layOut(batch.buffers, blocks(policies.size())),
                     kStopTokens, {table, kSlots});
  const std::array<uint32_t, lanes> maximumRetained{kRows, kRows};
  sampling.addAcceptance(graph, acceptance, blockStep(policies.size()), maximumRetained, kStopTokens);
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  const auto *retained =
      static_cast<const uint32_t *>(acceptance.retainedCounts.contents());
  const auto *acceptedCounts =
      static_cast<const uint32_t *>(acceptance.acceptedCounts.contents());
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    const std::string label = "speculative lane " + std::to_string(lane) +
                              " sampling mask " + std::to_string(samplingMask);
    const uint32_t accepted = kWrongAt[lane];
    require(acceptedCounts[lane] == accepted && retained[lane] == accepted + 1,
            label + ": accepted " + std::to_string(acceptedCounts[lane]) +
                " draft tokens, not " + std::to_string(accepted));
    for (uint32_t position = 0; position <= accepted; ++position)
      require(batch.outputTokens()[lane * kRows + position] ==
                  expectedOutput[lane][position],
              label + ": output differs from a sequential decode");
  }
}

// Strict lanes (ThinkingEnds) retain nothing past a selection of close or alsoEnds, and exclude the stop tokens. Lanes
// 0 and 1 select close at row 2, lanes 2 and 3 alsoEnds at row 1; lanes 0 and 2 are strict.
void strictThinkingEnds(MetalBackend &backend) {
  constexpr uint32_t vocabulary = 1003, lanes = 4, close = 900, alsoEnds = 901;
  static_assert(kRows >= 4, "the lanes end their thinking inside their rows");
  Sampling sampling(vocabulary);
  const Batch batch = makeBatch(backend, vocabulary, lanes);
  const AcceptanceBuffers acceptance = acceptanceBuffers(backend, batch, lanes);
  std::array<SamplingPolicy, lanes> policies{};
  const std::array<ThinkingEnds, lanes> ends{
      {{close, alsoEnds}, {}, {close, alsoEnds}, {}}};
  const std::array<uint32_t, lanes> endRow{2, 2, 1, 1}, endToken{close, close, alsoEnds, alsoEnds};
  std::array<std::array<uint32_t, kRows>, lanes> chosen{};
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    policies[lane].excludesStopTokens = ends[lane].close != SPLASH_NO_TOKEN;
    batch.inputTokens()[lane * kRows] = 7 + lane;
    for (uint32_t row = 0; row < kRows; ++row) {
      float *logits = batch.row(lane * kRows + row);
      std::fill_n(logits, vocabulary, 0.0F);
      chosen[lane][row] = row == endRow[lane] ? endToken[lane] : 10 + row;
      logits[chosen[lane][row]] = 10.0F;
      // The strict lanes' first rows prefer a stop token.
      if (row == 0 && policies[lane].excludesStopTokens)
        logits[kStopTokens.ids[0]] = 20.0F;
      if (row + 1 < kRows)
        batch.inputTokens()[lane * kRows + row + 1] = chosen[lane][row];
    }
  }
  batch.poison();
  CommandGraph graph;
  sampling.addVerify(graph, policies, batch.buffers, layOut(batch.buffers, blocks(lanes)), kStopTokens, {});
  const std::array<uint32_t, lanes> maximumRetained{kRows, kRows, kRows, kRows};
  sampling.addAcceptance(graph, acceptance, blockStep(lanes), maximumRetained, kStopTokens, ends);
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  const auto *retained = static_cast<const uint32_t *>(acceptance.retainedCounts.contents());
  const auto *accepted = static_cast<const uint32_t *>(acceptance.acceptedCounts.contents());
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    const bool strict = ends[lane].close != SPLASH_NO_TOKEN;
    const uint32_t kept = strict ? endRow[lane] + 1 : kRows;
    const std::string label = "lane " + std::to_string(lane);
    // A cut path's every retained token is a proposal it accepted.
    require(retained[lane] == kept && accepted[lane] == (strict ? kept : kRows - 1),
            label + ": retained " + std::to_string(retained[lane]) + " rows and accepted " +
                std::to_string(accepted[lane]) + ", not " + std::to_string(kept));
    for (uint32_t row = 0; row < kept; ++row)
      require(batch.outputTokens()[lane * kRows + row] == chosen[lane][row],
              label + ": row " + std::to_string(row) + " selected another token");
  }
}

// Penalties that saturate tie at one float limit: greedy takes the lowest id, and draws are even among the lowest ids
// top-k keeps.
void extremes(MetalBackend &backend) {
  constexpr uint32_t vocabulary = 1003;
  constexpr uint32_t kSaturated = 50;
  constexpr uint32_t kTopK = 20;
  Sampling sampling(vocabulary);
  const Batch batch = makeBatch(backend, vocabulary, 1);
  const MetalBuffer table = allocate(backend, uint64_t{kLanes} * vocabulary * 4);
  const std::span<uint32_t> words = tableRow(table, vocabulary, 2);
  const std::array<uint32_t, 1> rows{2};
  // Large enough to overflow, or negative for the mask case.
  std::vector<uint32_t> saturating;
  for (uint32_t index = 0; index < kSaturated; ++index)
    saturating.push_back(100 + 7 * (kSaturated - 1 - index));
  std::sort(saturating.begin(), saturating.end());
  struct Case final {
    float repetition;
    float saturatingLogit;
    bool masked;
  };
  for (const Case c : {Case{1e-37F, 45.0F, false},
                       Case{std::ldexp(1.0F, -149), 45.0F, false},
                       Case{1e38F, -6.0F, true}}) {
    float *row = batch.logits();
    for (uint32_t token = 0; token < vocabulary; ++token) {
      row[token] = -3.0F + float(token % 17) * 0.1F;
      words[token] = token % 5 == 0 ? SPLASH_PENALTY_PROMPT_BIT : 0U;
    }
    for (const uint32_t token : saturating) {
      row[token] = c.saturatingLogit + float(token % 3);
      words[token] = SPLASH_PENALTY_PROMPT_BIT;
    }
    // The mask leaves only the saturating tokens.
    std::fill(batch.masks(), batch.masks() + batch.maskWords(), 0U);
    for (const uint32_t token : saturating)
      batch.masks()[token / 32] |= 1U << (token % 32);
    const std::vector<float> original(row, row + kRows * vocabulary);
    // The saturated tokens top-k keeps weigh the same; nothing else weighs.
    Distribution kept;
    kept.weights.assign(vocabulary, 0.0);
    kept.ambiguous.assign(vocabulary, false);
    for (uint32_t index = 0; index < kTopK; ++index) {
      kept.order.push_back(saturating[index]);
      kept.weights[saturating[index]] = 1.0;
    }
    for (const float temperature : {0.0F, 1.0F}) {
      for (const uint64_t noise : {1U, 2U, 3U}) {
        std::copy(original.begin(), original.end(), row);
        batch.poison();
        SamplingPolicy policy{temperature > 0.0F ? kTopK : 1U,
                                    temperature,
                                    1.0F,
                                    c.masked,
                                    false,
                                    {c.repetition, 0.0F, 0.0F}};
        policy.noise = noise;
        runInitial(backend, sampling, {&policy, 1}, batch, initialRows(1, 0), kStopTokens, {table, rows});
        const std::string label =
            "repetition " + std::to_string(c.repetition) + " temperature " +
            std::to_string(temperature) + " noise " + std::to_string(noise);
        const float limit = c.saturatingLogit > 0.0F ? kFloatMax : -kFloatMax;
        for (const uint32_t token : saturating)
          require(row[token] == limit,
                  label + ": a penalized logit did not saturate");
        for (uint32_t token = 0; token < vocabulary; ++token)
          require(std::isfinite(row[token]),
                  label + ": a penalized logit is not finite");
        const uint32_t token = batch.outputTokens()[0];
        if (temperature == 0.0F) {
          require(token == saturating.front(),
                  label + ": greedy did not take the lowest saturated id");
          continue;
        }
        require(batch.record(0).maximum == limit,
                label + ": the saturated candidates' maximum differs");
        requireDraw(token, kept, noise, 0, label);
      }
    }
  }
}

// Each buffer the selections, penalties and acceptance reach is refused one element short; it holds the rows up to the
// last lane that reads it (metal/abi/Sampling.h).
void bufferExtents(MetalBackend &backend) {
  constexpr uint32_t vocabulary = 1003, lanes = 3;
  const Sampling sampling(vocabulary);
  const Batch batch = makeBatch(backend, vocabulary, lanes);
  const MetalBuffer table = penaltyTable(backend, vocabulary);
  const uint64_t logitsRow = uint64_t{vocabulary} * 4, maskRow = uint64_t{batch.maskWords()} * 4;
  const SamplingPenalties penalized{1.0F, 1.5F, 0.0F};
  const SamplingPolicy greedy{}, sampled{32, 0.8F, 0.95F};
  SamplingPolicy constrainedSampled = sampled, constrainedGreedy = greedy, penalizedGreedy = greedy;
  constrainedSampled.constrained = constrainedGreedy.constrained = true;
  constrainedGreedy.penalties = penalizedGreedy.penalties = penalized;
  struct Extent final {
    MetalBuffer SamplingBuffers::*member;
    uint64_t bytes;
    uint64_t element;
    const char *what;
  };
  const auto requireExtents = [&](std::initializer_list<Extent> extents, const auto &encode) {
    for (const Extent &extent : extents)
      splash::test::requireExtent(backend, batch.buffers.*extent.member, extent.bytes, extent.element, extent.what,
                                  [&](CommandGraph &graph, const MetalBuffer &buffer) {
                                    SamplingBuffers changed = batch.buffers;
                                    changed.*extent.member = buffer;
                                    encode(graph, changed);
                                  });
  };
  // The workspaces of `rows` selected rows.
  const auto workspace = [](uint64_t rows) {
    return std::array<uint64_t, 4>{rows * SPLASH_TARGET_SAMPLING_SHARDS * 4,
                                   rows * SPLASH_TARGET_SAMPLING_SHARDS * 4,
                                   rows * sizeof(TargetSamplingRowScratch),
                                   rows * sizeof(TargetVocabularyRow)};
  };

  {
    const std::array policies{sampled, constrainedGreedy, greedy};
    const std::array<uint32_t, lanes> tableRows{0, 2, 0};
    const auto encode = [&](CommandGraph &graph, const SamplingBuffers &buffers, const MetalBuffer &words) {
      sampling.addInitial(graph, policies, buffers, initialRows(policies.size(), 3), kStopTokens, {words, tableRows});
    };
    // Up to row 3 of the last lane's block, and the constrained lane's mask row.
    const auto rows = workspace(2 * kRows + 3 + 1);
    requireExtents({{&SamplingBuffers::logits, (2 * kRows + 3 + 1) * logitsRow, 4, "sampling logits"},
                    {&SamplingBuffers::constraintMasks, (kMaskRows + 1) * maskRow, 4, "constraint mask"},
                    {&SamplingBuffers::outputTokens, (2 * kRows + 3 + 1) * 4, 4, "sampled token"},
                    {&SamplingBuffers::argmaxValues, rows[0], 4, "argmax value"},
                    {&SamplingBuffers::argmaxIndices, rows[1], 4, "argmax index"},
                    {&SamplingBuffers::partialMasses, rows[2], sizeof(TargetSamplingRowScratch), "sampling mass"},
                    {&SamplingBuffers::vocabularyRows, rows[3], sizeof(TargetVocabularyRow),
                     "sampling vocabulary row"},
                    {&SamplingBuffers::laneRows, lanes * sizeof(LaneRows), sizeof(LaneRows), "sampling lane rows"},
                    {&SamplingBuffers::treeRows, (2 * kRows + 3 + 1) * sizeof(TreeRow), sizeof(TreeRow),
                     "verify tree row"}},
                   [&](CommandGraph &graph, const SamplingBuffers &buffers) { encode(graph, buffers, table); });
    splash::test::requireExtent(backend, table, 3 * logitsRow, 4, "penalty table",
                                [&](CommandGraph &graph, const MetalBuffer &words) {
                                  encode(graph, batch.buffers, words);
                                });
  }
  {
    const std::array policies{greedy, constrainedSampled, penalizedGreedy};
    const std::array<uint32_t, lanes> tableRows{0, 0, 1};
    const auto encode = [&](CommandGraph &graph, const SamplingBuffers &buffers, const MetalBuffer &words) {
      sampling.addVerify(graph, policies, buffers, blockStep(lanes), kStopTokens, {words, tableRows});
    };
    // Every row of the step, with the mask, verify input and tree rows its penalties read.
    const auto rows = workspace(3 * kRows);
    requireExtents(
        {{&SamplingBuffers::logits, 3 * kRows * logitsRow, 4, "sampling logits"},
         {&SamplingBuffers::constraintMasks, (kMaskRows + 1 + kRows) * maskRow, 4, "constraint mask"},
         {&SamplingBuffers::outputTokens, lanes * kRows * 4, 4, "sampled token"},
         {&SamplingBuffers::argmaxValues, rows[0], 4, "argmax value"},
         {&SamplingBuffers::argmaxIndices, rows[1], 4, "argmax index"},
         {&SamplingBuffers::partialMasses, rows[2], sizeof(TargetSamplingRowScratch), "sampling mass"},
         {&SamplingBuffers::vocabularyRows, rows[3], sizeof(TargetVocabularyRow), "sampling vocabulary row"},
         {&SamplingBuffers::inputTokens, lanes * kRows * 4, 4, "verify input token"},
         {&SamplingBuffers::treeRows, lanes * kRows * sizeof(TreeRow), sizeof(TreeRow), "verify tree row"},
         {&SamplingBuffers::laneRows, lanes * sizeof(LaneRows), sizeof(LaneRows), "sampling lane rows"}},
        [&](CommandGraph &graph, const SamplingBuffers &buffers) { encode(graph, buffers, table); });
    splash::test::requireExtent(backend, table, 2 * logitsRow, 4, "penalty table",
                                [&](CommandGraph &graph, const MetalBuffer &words) {
                                  encode(graph, batch.buffers, words);
                                });
  }

  const AcceptanceBuffers acceptance = acceptanceBuffers(backend, batch, lanes);
  const std::array<uint32_t, lanes> retained{kRows, kRows, 5};
  for (const auto &[member, bytes, element, what] :
       std::initializer_list<std::tuple<MetalBuffer AcceptanceBuffers::*, uint64_t, uint64_t, const char *>>{
           {&AcceptanceBuffers::inputTokens, lanes * kRows * 4, 4, "verify input token"},
           {&AcceptanceBuffers::treeRows, lanes * kRows * sizeof(TreeRow), sizeof(TreeRow), "verify tree row"},
           {&AcceptanceBuffers::outputTokens, lanes * kRows * 4, 4, "target token"},
           {&AcceptanceBuffers::retainedCounts, lanes * 4, 4, "retained count"},
           {&AcceptanceBuffers::acceptedCounts, lanes * 4, 4, "accepted count"},
           {&AcceptanceBuffers::retainedRows, lanes * 4, 4, "retained rows"},
           {&AcceptanceBuffers::laneRows, lanes * sizeof(LaneRows), sizeof(LaneRows), "lane rows"}})
    splash::test::requireExtent(backend, acceptance.*member, bytes, element, what,
                                [&](CommandGraph &graph, const MetalBuffer &buffer) {
                                  AcceptanceBuffers changed = acceptance;
                                  changed.*member = buffer;
                                  sampling.addAcceptance(graph, changed, blockStep(lanes), retained, kStopTokens);
                                });
}

// A penalized lane needs a table row inside the table; a refused request encodes nothing.
void invalidPenalties(MetalBackend &backend) {
  constexpr uint32_t vocabulary = 1003;
  Sampling sampling(vocabulary);
  const Batch batch = makeBatch(backend, vocabulary, 1);
  const MetalBuffer table = penaltyTable(backend, vocabulary);
  const SamplingPolicy penalized{1, 0.0F, 1.0F, false, false,
                                 {1.0F, 1.0F, 0.0F}};
  const std::array<uint32_t, 1> outside{kLanes};
  CommandGraph graph;
  rejects([&] {
    sampling.addVerify(graph, {&penalized, 1}, batch.buffers, layOut(batch.buffers, blocks(1)), kStopTokens, {});
  }, "penalized lane has no penalty table row",
          "penalties without a table were accepted");
  rejects([&] {
    sampling.addVerify(graph, {&penalized, 1}, batch.buffers, layOut(batch.buffers, blocks(1)), kStopTokens,
                       {table, outside});
  }, "penalty table buffer holds",
          "a table row outside the table was accepted");
  rejects([&] {
    sampling.addInitial(graph, {&penalized, 1}, batch.buffers, initialRows(1, 0), kStopTokens,
                        {table, outside});
  }, "penalty table buffer holds",
          "an initial table row outside the table was accepted");
  require(graph.empty(), "a refused penalty request encoded a dispatch");
  // Unpenalized lanes need no table row.
  const SamplingPolicy greedy{1, 0.0F, 1.0F, false};
  sampling.addVerify(graph, {&greedy, 1}, batch.buffers, layOut(batch.buffers, blocks(1)), kStopTokens, {});
  require(!graph.empty(), "an unpenalized batch encoded nothing");
}

// Verify input row position + 1 holds it.
void setDraft(const Batch &batch, uint32_t lane, uint32_t position, uint32_t draft) {
  batch.inputTokens()[lane * kRows + position + 1] = draft;
}

enum class Shape { Peaked, Flat, Graded, Ties };

// Peaked: fillRow. Flat: a mass over the whole vocabulary. Graded: 300 descending tokens. Tied: seven values, and -inf.
void fillShaped(float *row, uint32_t vocabulary, Shape shape, Random &random) {
  if (shape == Shape::Peaked)
    return fillRow(row, vocabulary, random);
  if (shape == Shape::Ties) {
    for (uint32_t token = 0; token < vocabulary; ++token)
      row[token] = random.next() % 11 == 0
                       ? -INFINITY
                       : float(int(random.next() % 7) - 3);
    return;
  }
  for (uint32_t token = 0; token < vocabulary; ++token)
    row[token] =
        shape == Shape::Flat ? random.unit() : -6.0F + 2.0F * random.unit();
  if (shape == Shape::Graded)
    for (uint32_t rank = 0; rank < 300; ++rank)
      row[3 + (rank * 7919 + 11) % (vocabulary - 3)] =
          4.0F - 0.02F * float(rank) + 0.005F * random.unit();
}

// Top-k of 20, one past what a group ranks, disabled and past the vocabulary, constrained or without stop tokens,
// beside greedy lanes, on every row shape. With minP the sampled lanes cut by min_p first; a greedy lane ignores it.
void sampledRows(MetalBackend &backend, uint32_t vocabulary, uint32_t lanes,
                 bool minP) {
  Random random(0x77696465 + uint64_t{vocabulary} * 8 + lanes +
                (minP ? 64 : 0));
  Sampling sampling(vocabulary);
  const Batch batch = makeBatch(backend, vocabulary, lanes);
  const SamplingPolicy narrow{20, 0.9F, 0.95F, false};
  const SamplingPolicy disabled{0, 1.0F, 0.95F, false};
  const SamplingPolicy fifty{50, 0.8F, 0.9F, true};
  const SamplingPolicy thousand{1000, 1.3F, 1.0F, false, true};
  const SamplingPolicy wide{2000, 1.0F, 0.95F, false};
  const SamplingPolicy beyond{vocabulary + 5, 0.6F, 0.7F, false};
  const SamplingPolicy greedy{1, 0.0F, 1.0F, false};
  const SamplingPolicy maskedGreedy{1, 0.0F, 1.0F, true};
  const SamplingPolicy stoplessGreedy{1, 0.0F, 1.0F, false, true};
  const SamplingPolicy floor{0, 1.0F, 1.0F, false, false, {}, 0.05F};
  const SamplingPolicy floorNucleus{50, 0.8F, 0.9F, true, false, {}, 0.2F};
  const SamplingPolicy heaviest{0, 0.9F, 1.0F, false, false, {}, 1.0F};
  const SamplingPolicy floorless{20, 0.9F, 0.95F, false, true, {}, 1e-30F};
  const SamplingPolicy floorGreedy{1, 0.0F, 1.0F, false, false, {}, 0.5F};
  // More lanes repeat the eight's.
  const std::array<std::vector<SamplingPolicy>, 8> batches =
      minP ? std::array<std::vector<SamplingPolicy>, 8>{
                 std::vector{floor}, std::vector{floorNucleus, floorGreedy},
                 std::vector{heaviest, floorless, stoplessGreedy},
                 std::vector{floor, floorNucleus, greedy, heaviest},
                 std::vector{floorless, floor, floorGreedy, floorNucleus, heaviest},
                 std::vector{greedy, floorless, floor, stoplessGreedy, floorNucleus, heaviest},
                 std::vector{floor, floorNucleus, floorGreedy, heaviest, floorless, stoplessGreedy, greedy},
                 std::vector{heaviest, floor, floorNucleus, greedy, floorless, floorGreedy, stoplessGreedy, floor}}
           : std::array<std::vector<SamplingPolicy>, 8>{
                 std::vector{disabled}, std::vector{fifty, maskedGreedy},
                 std::vector{beyond, narrow, stoplessGreedy},
                 std::vector{wide, thousand, greedy, fifty},
                 std::vector{narrow, beyond, maskedGreedy, disabled, wide},
                 std::vector{fifty, wide, stoplessGreedy, thousand, narrow, greedy},
                 std::vector{disabled, narrow, fifty, beyond, maskedGreedy, wide, thousand},
                 std::vector{thousand, greedy, wide, disabled, fifty, stoplessGreedy, beyond, narrow}};
  std::vector<SamplingPolicy> policies = tiled(batches[std::min(lanes, 8u) - 1], lanes);
  drawNoise(policies, random);
  // An unconstrained lane must read none of them.
  for (uint32_t index = 0; index < lanes * kMaskRows * batch.maskWords();
       ++index)
    batch.masks()[index] = 0xB6DB6DB6U ^ index;
  const auto admission = [&](uint32_t lane, uint32_t row) {
    return Admission{policies[lane].constrained
                         ? batch.masks() +
                               (uint64_t{lane} * kMaskRows + row + 1) *
                                   batch.maskWords()
                         : nullptr,
                     policies[lane].excludesStopTokens};
  };
  std::vector<Distribution> references(batch.rows);
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    for (uint32_t row = 0; row < kRows; ++row) {
      const uint32_t index = lane * kRows + row;
      fillShaped(batch.row(index), vocabulary, static_cast<Shape>(row % 3),
                 random);
      // A stop token leads every other row.
      if (row % 2)
        batch.row(index)[kStopTokens.ids[0]] = 13.0F;
      if (policies[lane].samples())
        references[index] =
            referenceDistribution(batch.row(index), vocabulary,
                                  policies[lane], admission(lane, row));
    }
    // None of these draft tokens changes a draw.
    for (uint32_t position = 0; position < kPositions; ++position) {
      const std::vector<uint32_t> &kept = references[lane * kRows + position].order;
      std::vector<uint32_t> drafts;
      if (!kept.empty())
        drafts = {kept.front(), kept[kept.size() / 2]};
      drafts.push_back(3 + random.next() % (vocabulary - 3));
      setDraft(batch, lane, position, drafts[drafts.size() == 3 ? position % 3 : 0]);
    }
    batch.inputTokens()[lane * kRows] = 7;
  }
  const std::string label = std::string(minP ? "min_p" : "sampled") +
                            " rows B" + std::to_string(lanes) + " vocabulary " +
                            std::to_string(vocabulary);

  batch.poison();
  runVerify(backend, sampling, policies, batch, kStopTokens);
  for (uint32_t index = 0; index < batch.rows; ++index) {
    const uint32_t lane = index / kRows;
    const Admission admits = admission(lane, index % kRows);
    const std::string rowLabel = label + " row " + std::to_string(index);
    if (policies[lane].samples())
      requireSampledRow(batch, index, policies[lane].noise, references[index], rowLabel);
    else
      require(batch.outputTokens()[index] ==
                  referenceArgmax(batch.row(index), vocabulary, admits),
              rowLabel + ": a greedy row lost its argmax");
  }

  // A constrained first token reads mask row 0; a distribution that keeps every token searches nothing.
  std::vector<SamplingPolicy> initialPolicies = policies;
  initialPolicies.push_back({0, 1.0F, 1.0F, false});
  for (const SamplingPolicy &policy : initialPolicies) {
    for (const uint32_t offset : {1U, 4U}) {
      batch.poison();
      runInitial(backend, sampling, {&policy, 1}, batch, initialRows(1, offset), kStopTokens);
      const Admission admits{policy.constrained ? batch.masks() : nullptr,
                             policy.excludesStopTokens};
      const std::string rowLabel = label + " initial top_k " +
                                   std::to_string(policy.topK) + " min_p " +
                                   std::to_string(policy.minP) + " offset " +
                                   std::to_string(offset);
      if (policy.samples())
        requireInitialDraw(batch, offset, policy.noise,
                           referenceDistribution(batch.row(offset), vocabulary,
                                                 policy, admits),
                           rowLabel);
      else
        require(batch.outputTokens()[offset] ==
                    referenceArgmax(batch.row(offset), vocabulary, admits),
                rowLabel + ": a greedy first token lost its argmax");
    }
  }
}

// A lane's rows select the same bits whatever lanes share its batch.
void mixedVerify(MetalBackend &backend, uint32_t lanes, uint64_t samplingMask) {
  constexpr uint32_t vocabulary = 1003;
  Sampling sampling(vocabulary);
  const Batch batch = makeBatch(backend, vocabulary, lanes);
  batch.poison();
  Random random(9831 + lanes);
  std::vector<SamplingPolicy> policies;
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    policies.push_back(
        {8 + lane, (samplingMask >> lane & 1U) ? 0.7F : 0.0F, 0.9F, false});
    for (uint32_t row = 0; row < kRows; ++row)
      fillShaped(batch.row(lane * kRows + row), vocabulary,
                 row % 2 ? Shape::Ties : Shape::Peaked, random);
  }
  for (uint32_t row = 0; row < batch.rows; ++row)
    batch.inputTokens()[row] = random.next() % vocabulary;
  drawNoise(policies, random);
  const auto stops = shardEdgeStopTokens(vocabulary);
  runVerify(backend, sampling, policies, batch, stops);
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    const Batch single = makeBatch(backend, vocabulary, 1);
    single.poison();
    const auto copy = [&](const MetalBuffer &from, const MetalBuffer &to) {
      std::memcpy(to.contents(),
                  static_cast<const uint8_t *>(from.contents()) +
                      lane * to.sizeBytes(),
                  to.sizeBytes());
    };
    copy(batch.buffers.logits, single.buffers.logits);
    copy(batch.buffers.inputTokens, single.buffers.inputTokens);
    runVerify(backend, sampling, std::span(policies).subspan(lane, 1), single, stops);
    if (policies[lane].samples())
      require(std::memcmp(&batch.record(lane * kRows), &single.record(0),
                          single.buffers.vocabularyRows.sizeBytes()) == 0,
              "mixed verification changed sampled rows");
    require(std::memcmp(batch.outputTokens() + lane * kRows,
                        single.outputTokens(),
                        single.buffers.outputTokens.sizeBytes()) == 0,
            "mixed verification changed a lane's tokens");
  }
}

// Lanes of 5, 6, 1, 6, 3, 2, 7 and 4 rows, packed with three rows of no lane between, select and accept as each does
// alone, and the rows of no lane stay untouched.
void packedLanes(MetalBackend &backend) {
  constexpr uint32_t vocabulary = 1003, lanes = 8;
  const std::array<LaneRows, lanes> packed{{{0, 5}, {5, 6}, {13, 1}, {14, 6}, {20, 3}, {23, 2}, {26, 7}, {33, 4}}};
  const std::array<uint32_t, lanes> tableRows{2, 0, 3, 1, 0, 2, 1, 3}, retainedLimits{5, 8, 1, 4, 3, 1, 6, 4};
  const std::array<uint32_t, 3> end{vocabulary - 6, vocabulary - 7, vocabulary - 3};
  std::array<SamplingPolicy, lanes> policies{
      SamplingPolicy{}, SamplingPolicy{32, 0.8F, 0.95F, true, false, {1.3F, 0.5F, 0.25F}},
      SamplingPolicy{1, 0.0F, 1.0F, false, true},
      SamplingPolicy{0, 1.0F, 0.9F, false, false, {0.8F, 0.0F, 0.0F}, 0.05F},
      SamplingPolicy{},
      SamplingPolicy{16, 0.7F, 0.9F, false, false, {1.1F, 0.0F, 0.0F}},
      SamplingPolicy{1, 0.0F, 1.0F, false, true},
      SamplingPolicy{0, 1.0F, 0.95F}};
  policies[0].thinkingCutoff = ThinkingCutoff{0, end, vocabulary - 5};
  policies[2].thinkingCutoff = ThinkingCutoff{0, end, vocabulary - 5};
  policies[3].thinkingCutoff = ThinkingCutoff{3, end, vocabulary - 5};
  const auto stops = shardEdgeStopTokens(vocabulary);
  Sampling sampling(vocabulary);
  const MetalBuffer table = penaltyTable(backend, vocabulary);
  Random random(0x7061636b);

  struct Run final {
    Batch batch;
    AcceptanceBuffers acceptance;
  };
  const auto makeRun = [&](uint32_t count, std::span<const LaneRows> rows) {
    Batch batch = makeBatch(backend, vocabulary, count);
    batch.buffers.treeRows = chainTree(backend, rows);
    AcceptanceBuffers acceptance = acceptanceBuffers(backend, batch, count);
    return Run{batch, acceptance};
  };
  const auto words = [](const MetalBuffer &buffer) { return static_cast<uint32_t *>(buffer.contents()); };
  const auto run = [&](const Run &r, std::span<const SamplingPolicy> lanePolicies, std::span<const LaneRows> rows,
                       std::span<const uint32_t> laneTableRows, std::span<const uint32_t> limits) {
    r.batch.poison();
    const StepRows step = layOut(r.batch.buffers, rows);
    CommandGraph graph;
    sampling.addVerify(graph, lanePolicies, r.batch.buffers, step, stops, {table, laneTableRows});
    sampling.addAcceptance(graph, r.acceptance, step, limits, stops);
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  };

  Run all = makeRun(lanes, packed);
  for (uint32_t row = 0; row < all.batch.rows; ++row)
    fillShaped(all.batch.row(row), vocabulary, row % 2 ? Shape::Ties : Shape::Peaked, random);
  for (uint32_t index = 0; index < lanes * kMaskRows * all.batch.maskWords(); ++index)
    all.batch.masks()[index] = 0xB6DB6DB6U ^ (index * 2654435761U);
  drawNoise(policies, random);
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    const LaneRows block = packed[lane];
    all.batch.inputTokens()[block.first] = 7 + lane;
    // Each row's best token, but lane 1's third; a cutoff at a lane's first row proposes the end.
    const std::optional<ThinkingCutoff> &cutoff = policies[lane].thinkingCutoff;
    for (uint32_t row = 1; row < block.rows; ++row) {
      const uint32_t best = referenceArgmax(all.batch.row(block.first + row - 1), vocabulary);
      all.batch.inputTokens()[block.first + row] =
          cutoff && row <= cutoff->replacedProposals() ? cutoff->end[row - 1]
          : lane == 1 && row == 3                     ? (best + 1) % vocabulary
                                                      : best;
    }
  }
  const std::vector<float> logits(all.batch.logits(), all.batch.logits() + uint64_t{all.batch.rows} * vocabulary);
  const std::vector<uint32_t> inputs(all.batch.inputTokens(), all.batch.inputTokens() + all.batch.rows);
  run(all, policies, packed, tableRows, retainedLimits);

  for (uint32_t lane = 0; lane < lanes; ++lane) {
    const LaneRows block = packed[lane];
    const std::array<LaneRows, 1> own{{{0, block.rows}}};
    const Run alone = makeRun(1, own);
    std::copy_n(logits.begin() + uint64_t{block.first} * vocabulary, uint64_t{block.rows} * vocabulary,
                alone.batch.logits());
    std::copy_n(all.batch.masks() + uint64_t{lane} * kMaskRows * all.batch.maskWords(),
                kMaskRows * all.batch.maskWords(), alone.batch.masks());
    std::copy_n(inputs.begin() + block.first, block.rows, alone.batch.inputTokens());
    run(alone, std::span(policies).subspan(lane, 1), own, std::span(tableRows).subspan(lane, 1),
        std::span(retainedLimits).subspan(lane, 1));

    const std::string label = "packed lane " + std::to_string(lane);
    const auto same = [](const auto *packedValues, const auto *aloneValues, uint64_t count) {
      return std::memcmp(packedValues, aloneValues, count * sizeof(*packedValues)) == 0;
    };
    require(same(all.batch.row(block.first), alone.batch.logits(), uint64_t{block.rows} * vocabulary),
            label + ": its penalized logits differ from alone");
    require(same(all.batch.outputTokens() + block.first, alone.batch.outputTokens(), block.rows),
            label + ": its tokens differ from alone");
    if (policies[lane].samples())
      require(same(&all.batch.record(block.first), &alone.batch.record(0), block.rows),
              label + ": its sampled records differ from alone");
    require(words(all.acceptance.retainedCounts)[lane] == words(alone.acceptance.retainedCounts)[0] &&
                words(all.acceptance.acceptedCounts)[lane] == words(alone.acceptance.acceptedCounts)[0] &&
                words(all.acceptance.retainedRows)[lane] == words(alone.acceptance.retainedRows)[0],
            label + ": its acceptance differs from alone");
  }
  // Lane 0 accepted the three end tokens it proposed and its next best; the one-row lane checks no proposal.
  require(words(all.acceptance.acceptedCounts)[0] == 4 && words(all.acceptance.acceptedCounts)[2] == 0 &&
              words(all.acceptance.retainedCounts)[2] == 1 && all.batch.outputTokens()[13] == end[0],
          "packed lanes accepted other than their drafts and ends");
  // Rows 11 and 12, of no lane, follow lane 1's penalized and sampled rows.
  for (const uint32_t at : {11U, 12U})
    require(all.batch.outputTokens()[at] == 0xA5A5A5A5U &&
                std::memcmp(all.batch.row(at), logits.data() + uint64_t{at} * vocabulary, vocabulary * 4) == 0,
            "row " + std::to_string(at) + " of no lane was selected or penalized");
}

// No logit below a ranked head's floor counts, though only top-k reach it and rounding decides top-p's last one;
// and which policies rank a head.
void rankedRows(MetalBackend &backend) {
  constexpr uint32_t vocabulary = 1003, lanes = 3, ranks = 20;
  Sampling sampling(vocabulary);
  std::array<SamplingPolicy, lanes> policies{SamplingPolicy{}, SamplingPolicy{ranks, 1.0F, 0.95F},
                                             SamplingPolicy{.topK = ranks, .temperature = 0.8F, .minP = 0.05F}};
  const auto select = [&](uint32_t seed, std::optional<float> below) {
    Batch batch = makeBatch(backend, vocabulary, lanes);
    batch.poison();
    if (below) batch.buffers.ranks = allocate(backend, uint64_t{batch.rows} * sizeof(GgufRankedRow));
    Random random(5519 + seed), other(1);
    for (uint32_t row = 0; row < batch.rows; ++row) {
      fillRow(batch.row(row), vocabulary, random);
      std::vector<float> sorted(batch.row(row), batch.row(row) + vocabulary);
      std::ranges::sort(sorted, std::greater<>());
      if (row == kRows) {
        // The second lane's top-p is the share of its first row's leading tokens.
        const auto mass = [&](uint32_t tokens) {
          float sum = 0.0F;
          for (uint32_t i = 0; i < tokens; ++i) sum += std::exp(sorted[i] - sorted[0]);
          return sum;
        };
        policies[1].topP = mass(4 + seed % 14) / mass(ranks);
      }
      if (!below) continue;
      const float floor = sorted[ranks - 1];
      static_cast<GgufRankedRow *>(batch.buffers.ranks.contents())[row].floor =
          std::bit_cast<uint32_t>(floor) | 0x80000000U;
      for (float &logit : std::span(batch.row(row), vocabulary))
        if (logit < floor) logit = *below * other.unit() + (*below > 0 ? 0.0F : -9.0F);
    }
    drawNoise(policies, random);
    runVerify(backend, sampling, policies, batch, StopTokens{});
    std::vector<uint32_t> selected(batch.outputTokens(), batch.outputTokens() + batch.rows);
    for (uint32_t row = kRows; row < batch.rows; ++row)
      selected.insert(selected.end(), {batch.record(row).end_key, batch.record(row).end_last});
    return selected;
  };
  for (uint32_t seed = 0; seed < 28; ++seed) {
    const std::vector<uint32_t> whole = select(seed, {});
    require(whole == select(seed, 0.9F) && whole == select(seed, -4.0F),
            "a logit below a ranked row's floor counted, or its top-p ends elsewhere");
  }
  const auto of = [](const SamplingPolicy &policy) { return Sampling::ranks({&policy, 1}); };
  require(Sampling::ranks(policies) == ranks && of({}) == 1 && of({.excludesStopTokens = true}) == 1 + SPLASH_STOP_TOKENS &&
              of({.excludedToken = 7}) == 2 && !of({0, 1.0F}) && !of({GGUF_RANKED_TOKENS + 1, 1.0F}) &&
              !of({.constrained = true}) && !of({.penalties = {.presence = 0.5F}}),
          "a selection that reads every logit ranked a head, or one that does not read them did not");
  policies[2] = {0, 1.0F};
  const std::vector<uint32_t> open = select(0, {});
  require(!open[open.size() - 2] && open.back() == ~0U, "a row that keeps every token searched for its last");
}

// Greedy lanes and sampled ones of top-k 1 must select a CPU argmax. The logits differ below the bf16 spacing of their
// values: read rounded, they would tie.
void targetTop1(MetalBackend &backend, uint32_t vocabulary, uint32_t lanes) {
  Sampling sampling(vocabulary);
  const Batch batch = makeBatch(backend, vocabulary, lanes);
  const uint32_t words = batch.maskWords();
  for (uint32_t row = 0; row < batch.rows; ++row)
    for (uint32_t token = 0; token < vocabulary; ++token)
      batch.row(row)[token] = float(int((token * 7 + row * 13) % 23) - 11) +
                              float(token % 3) * 0x1p-12F;
  for (uint32_t row = 0; row < lanes * kMaskRows; ++row)
    for (uint32_t token = 0; token < vocabulary; ++token)
      if ((token + row) % 17 == 0)
        batch.masks()[uint64_t{row} * words + token / 32] |= 1U << (token % 32);
  constexpr uint32_t kUnmasked = ~0U;
  const auto expected = [&](uint32_t row, uint32_t maskRow) {
    float best = -INFINITY;
    uint32_t id = ~0U;
    for (uint32_t token = 0; token < vocabulary; ++token) {
      if (maskRow != kUnmasked &&
          !(batch.masks()[uint64_t{maskRow} * words + token / 32] &
            (1U << (token % 32))))
        continue;
      const float value = batch.row(row)[token];
      if (value > best) {
        best = value;
        id = token;
      }
    }
    return id;
  };
  const uint32_t *tokens = batch.outputTokens();
  const auto stops = shardEdgeStopTokens(vocabulary);
  const SamplingPolicy greedy{1, 0.0F, 1.0F, false};
  for (const uint32_t offset : {0U, 3U, kRows - 1}) {
    for (const float temperature : {0.0F, 0.8F}) {
      batch.poison();
      CommandGraph initial;
      const SamplingPolicy single{1, temperature, 0.5F, true};
      sampling.addInitial(initial, {&single, 1}, batch.buffers, initialRows(1, offset),
                          stops, {});
      static_cast<void>(backend.submitCommandAsync(initial.dispatches()).wait());
      require(tokens[offset] == expected(offset, 0),
              "initial target differs from masked CPU argmax");
    }
    batch.poison();
    runInitial(backend, sampling, {&greedy, 1}, batch, initialRows(1, offset), stops);
    require(tokens[offset] == expected(offset, kUnmasked),
            "initial argmax differs from CPU argmax");
  }
  // Odd verify rows draft their argmax, even ones another token.
  for (uint32_t row = 0; row < batch.rows; ++row) {
    if (row % kRows == kRows - 1)
      continue;
    const uint32_t maskRow = row / kRows * kMaskRows + row % kRows + 1;
    const uint32_t id = expected(row, maskRow);
    batch.inputTokens()[row + 1] = row % 2 ? id : (id + 1) % vocabulary;
  }
  batch.poison();
  std::vector<SamplingPolicy> policies(lanes);
  for (uint32_t lane = 0; lane < lanes; ++lane)
    policies[lane] = {1, lane % 2 ? 0.8F : 0.0F, 0.5F, true};
  runVerify(backend, sampling, policies, batch, stops);
  for (uint32_t row = 0; row < batch.rows; ++row) {
    const uint32_t maskRow = row / kRows * kMaskRows + row % kRows + 1;
    const uint32_t id = expected(row, maskRow);
    if (!policies[row / kRows].samples()) {
      require(tokens[row] == id,
              "batched target differs from masked CPU argmax");
      continue;
    }
    require(tokens[row] == id,
            "a sampled top-1 row drew other than its masked CPU argmax");
  }
  batch.poison();
  runVerify(backend, sampling, std::vector<SamplingPolicy>(lanes, greedy), batch, stops);
  for (uint32_t row = 0; row < batch.rows; ++row)
    require(tokens[row] == expected(row, kUnmasked),
            "batched argmax differs from CPU argmax");
}

// Four stop tokens lead every row: a lane that excludes them selects the row's next best, first token and verify rows,
// and rejects one its draft proposes; a lane that keeps them ends at it.
void excludedStopTokens(MetalBackend &backend, uint32_t vocabulary) {
  const auto stops = shardEdgeStopTokens(vocabulary);
  Sampling sampling(vocabulary);
  const Batch batch = makeBatch(backend, vocabulary, kLanes);
  const auto best = [&](uint32_t row) {
    return 5 + row * 7919 % (vocabulary - 8);
  };
  for (uint32_t row = 0; row < batch.rows; ++row) {
    fillBest(batch, row, best(row));
    float *values = batch.row(row);
    for (uint32_t place = 0; place < SPLASH_STOP_TOKENS; ++place)
      values[stops.ids[place]] = place + 1 == SPLASH_STOP_TOKENS ? 12.0F : 10.5F;
  }
  const uint32_t *tokens = batch.outputTokens();
  const uint32_t leading = stops.ids[SPLASH_STOP_TOKENS - 1];
  const auto stop = [&](uint32_t token) { return stops.contains(token); };

  for (const bool excludes : {false, true}) {
    for (const float temperature : {0.0F, 0.8F}) {
      for (const uint64_t noise : {1U, 2U, 3U}) {
        batch.poison();
        CommandGraph initial;
        SamplingPolicy policy{32, temperature, 1.0F, false, excludes};
        policy.noise = noise;
        sampling.addInitial(initial, {&policy, 1}, batch.buffers, initialRows(1, kRows - 1),
                            stops, {});
        static_cast<void>(backend.submitCommandAsync(initial.dispatches()).wait());
        const uint32_t token = tokens[kRows - 1];
        if (excludes)
          require(token == best(kRows - 1) ||
                      (temperature > 0.0F && token < vocabulary && !stop(token)),
                  "an excluding lane selected a stop token after prefill");
        else
          require(stop(token), "the initial sample skipped the stop tokens");
      }
    }
  }

  // Drafts propose the leading stop token, which a lane that keeps it selects or draws at row 0 by this noise.
  const AcceptanceBuffers acceptance = acceptanceBuffers(backend, batch, kLanes);
  for (uint32_t lane = 0; lane < kLanes; ++lane)
    batch.inputTokens()[lane * kRows + 1] = leading;
  std::array<uint32_t, kLanes> maximumRetained;
  maximumRetained.fill(kRows);
  for (const uint32_t lanes : checkedLanes(kLanes)) {
    for (const uint64_t excludeMask : laneMasks(lanes)) {
      for (const uint64_t samplingMask : {tiledMask(0), tiledMask(0x55), tiledMask(0xFF)}) {
        std::vector<SamplingPolicy> policies;
        for (uint32_t lane = 0; lane < lanes; ++lane)
          policies.push_back({32, (samplingMask >> lane & 1U) ? 0.8F : 0.0F,
                              1.0F, false, (excludeMask >> lane & 1U) != 0});
        for (SamplingPolicy &policy : policies) policy.noise = 11;
        batch.poison();
        runVerify(backend, sampling, policies, batch, stops);
        // Only an excluding lane's distribution leaves out the stop token drafted at row 0.
        for (uint32_t row = 0; row < lanes * kRows; ++row) {
          const SamplingPolicy &policy = policies[row / kRows];
          if (!policy.samples()) {
            require(tokens[row] ==
                        (policy.excludesStopTokens ? best(row) : leading),
                    "a greedy verify row mishandled the stop tokens");
            continue;
          }
          require(row % kRows != 0 || (tokens[row] == leading) != policy.excludesStopTokens,
                  "a verify distribution mishandled the stop tokens");
          require(!policy.excludesStopTokens ||
                      (tokens[row] < vocabulary && !stop(tokens[row])),
                  "an excluding verify row drew a stop token");
        }
        CommandGraph accept;
        sampling.addAcceptance(accept, acceptance, blockStep(policies.size()),
                               std::span(maximumRetained).first(lanes), stops);
        static_cast<void>(backend.submitCommandAsync(accept.dispatches()).wait());
        const auto *retained =
            static_cast<const uint32_t *>(acceptance.retainedCounts.contents());
        for (uint32_t lane = 0; lane < lanes; ++lane) {
          const uint32_t *output = tokens + lane * kRows;
          if (!policies[lane].excludesStopTokens) {
            require(retained[lane] == 1 && output[0] == leading,
                    "the target did not accept the drafted stop token");
            continue;
          }
          require(retained[lane] >= 1 && retained[lane] <= kRows,
                  "an excluding lane retained no token");
          for (uint32_t index = 0; index < retained[lane]; ++index)
            require(output[index] < vocabulary && !stop(output[index]),
                    "an excluding lane accepted a stop token");
        }
      }
    }
  }

  // Token 0 follows the two: a padding of zeros, not SPLASH_NO_TOKEN, would skip it.
  const StopTokens two{leading, stops.ids[SPLASH_STOP_TOKENS - 2]};
  for (uint32_t row = 0; row < batch.rows; ++row) {
    float *values = batch.row(row);
    for (uint32_t place = 0; place + 2 < SPLASH_STOP_TOKENS; ++place) values[stops.ids[place]] = -4.0F;
    values[0] = 10.0F;
  }
  const std::vector<SamplingPolicy> greedy(kLanes, {32, 0.0F, 1.0F, false, true});
  batch.poison();
  runVerify(backend, sampling, greedy, batch, two);
  for (uint32_t row = 0; row < batch.rows; ++row)
    require(tokens[row] == 0, "the padding of two stop tokens excluded another token");
}

ptrdiff_t exclusions(const CommandGraph &graph) {
  return std::ranges::count(graph.dispatches(), std::string("decode_sample_exclude"),
                            &splash::metal::ComputeDispatch::pipelineName);
}

// SamplingPolicy::excludedToken is never selected; it leads every row, and a row whose mask admits it alone selects the
// sentinel. The exclusion rewrites the logits, so each selection's rows are filled again.
void excludedTokens(MetalBackend &backend, uint32_t vocabulary) {
  const auto stops = shardEdgeStopTokens(vocabulary);
  Sampling sampling(vocabulary);
  const Batch batch = makeBatch(backend, vocabulary, kLanes);
  const uint32_t excluded = vocabulary - 7;
  const auto best = [&](uint32_t row) { return 5 + row * 7919 % (vocabulary - 16); };
  const auto fill = [&] {
    for (uint32_t row = 0; row < batch.rows; ++row) {
      fillBest(batch, row, best(row));
      batch.row(row)[excluded] = 12.0F;
    }
  };
  const uint32_t *tokens = batch.outputTokens();

  for (const bool excludes : {false, true}) {
    for (const float temperature : {0.0F, 0.8F}) {
      for (const uint64_t noise : {1U, 2U, 3U}) {
        fill();
        batch.poison();
        SamplingPolicy policy{32, temperature};
        policy.noise = noise;
        if (excludes)
          policy.excludedToken = excluded;
        CommandGraph initial;
        sampling.addInitial(initial, {&policy, 1}, batch.buffers, initialRows(1, kRows - 1), stops, {});
        require(exclusions(initial) == (excludes ? 1 : 0), "the first token's exclusion dispatch is wrong");
        static_cast<void>(backend.submitCommandAsync(initial.dispatches()).wait());
        const uint32_t token = tokens[kRows - 1];
        if (excludes)
          require(temperature > 0.0F ? token < vocabulary && token != excluded : token == best(kRows - 1),
                  "an excluding lane selected its excluded token after prefill");
        else if (temperature == 0.0F)
          require(token == excluded, "a greedy lane that keeps the leading token skipped it after prefill");
      }
    }
  }

  for (const uint32_t lanes : checkedLanes(kLanes)) {
    for (const uint64_t excludeMask : laneMasks(lanes)) {
      for (const uint64_t samplingMask : {tiledMask(0), tiledMask(0x55), tiledMask(0xFF)}) {
        std::vector<SamplingPolicy> policies;
        for (uint32_t lane = 0; lane < lanes; ++lane) {
          SamplingPolicy &policy = policies.emplace_back();
          policy.topK = 32;
          policy.temperature = (samplingMask >> lane & 1U) ? 0.8F : 0.0F;
          if (excludeMask >> lane & 1U)
            policy.excludedToken = excluded;
        }
        fill();
        batch.poison();
        CommandGraph verify;
        sampling.addVerify(verify, policies, batch.buffers, layOut(batch.buffers, blocks(policies.size())), stops, {});
        require(exclusions(verify) == (excludeMask ? 1 : 0), "a verify's exclusion dispatch is wrong");
        static_cast<void>(backend.submitCommandAsync(verify.dispatches()).wait());
        for (uint32_t row = 0; row < lanes * kRows; ++row) {
          const SamplingPolicy &policy = policies[row / kRows];
          const bool excluding = policy.excludedToken != SPLASH_NO_TOKEN;
          if (!policy.samples())
            require(tokens[row] == (excluding ? best(row) : excluded),
                    "a greedy verify row mishandled the excluded token");
          else
            require(!excluding || (tokens[row] < vocabulary && tokens[row] != excluded),
                    "an excluding verify row drew its excluded token");
        }
      }
    }
  }

  // Excluded in every row, or after a token every row's context ends with.
  const std::array<uint32_t, 1> before{vocabulary - 19};
  std::fill(batch.inputTokens(), batch.inputTokens() + kRows, before[0]);
  for (uint32_t row = 0; row < kMaskRows; ++row)
    batch.masks()[row * batch.maskWords() + excluded / 32] = 1U << (excluded % 32);
  for (const float temperature : {0.0F, 0.8F}) {
    for (const bool after : {false, true}) {
      SamplingPolicy policy{32, temperature, 1.0F, true};
      policy.excludedToken = excluded;
      if (after) {
        policy.excludedAfter = before;
        policy.excludedAfterRead = 2;
      }
      fill();
      batch.poison();
      runInitial(backend, sampling, {&policy, 1}, batch, initialRows(1, kRows - 1), stops);
      require(tokens[kRows - 1] == SPLASH_NO_TOKEN,
              "a first token whose mask admits only its excluded token is " + std::to_string(tokens[kRows - 1]));
      fill();
      batch.poison();
      runVerify(backend, sampling, {&policy, 1}, batch, stops);
      for (uint32_t row = 0; row < kRows; ++row)
        require(tokens[row] == SPLASH_NO_TOKEN,
                "verify row " + std::to_string(row) + " whose mask admits only its excluded token selected " +
                    std::to_string(tokens[row]));
    }
  }
}

// SamplingPolicy::excludedAfter excludes a token in exactly the rows whose context ends with those tokens: every length
// of them, every part of it that the lane's own tokens hold, and paths of a tree that complete it or do not.
void excludedAfterHeaders(MetalBackend &backend, uint32_t vocabulary) {
  const auto stops = shardEdgeStopTokens(vocabulary);
  Sampling sampling(vocabulary);
  const Batch batch = makeBatch(backend, vocabulary, kLanes);
  const uint32_t excluded = vocabulary - 7, other = vocabulary - 20;
  // No row's best is one of them.
  std::array<uint32_t, SPLASH_EXCLUSION_CONTEXT_TOKENS> before{};
  for (uint32_t at = 0; at < before.size(); ++at)
    before[at] = vocabulary - 19 + at;
  const auto best = [&](uint32_t row) { return 5 + row * 7919 % (vocabulary - 32); };
  // `read`: how many of the tokens before it the lane's own tokens end with.
  enum class Kind { After, SampledAfter, Every, None };
  struct LaneCase final {
    Kind kind;
    uint32_t length;
    uint32_t read;
  };
  std::vector<std::pair<uint32_t, uint32_t>> starts;
  for (uint32_t length = 1; length <= SPLASH_EXCLUSION_CONTEXT_TOKENS; ++length)
    for (uint32_t read = 0; read <= length; ++read)
      starts.emplace_back(length, read);
  // Another token, then the first `read`.
  const auto laneTokens = [&](const LaneCase &lane) {
    std::vector<uint32_t> tokens{other};
    tokens.insert(tokens.end(), before.begin(), before.begin() + lane.read);
    return tokens;
  };
  // A comb: rows 1, 3, 5, ... are a chain, each even row a leaf beside the chain's next row. The chain goes on with the
  // tokens before; every other leaf holds the chain's token.
  std::array<uint32_t, kRows> parents{}, depths{}, ancestors{1};
  for (uint32_t row = 1; row < kRows; ++row) {
    parents[row] = row == 1 ? 0 : (row % 2 ? row - 2 : row - 1);
    depths[row] = depths[parents[row]] + 1;
    ancestors[row] = ancestors[parents[row]] | (1U << row);
  }
  const auto rowToken = [&](const LaneCase &lane, uint32_t row) {
    return row % 2 || row % 4 == 2 ? before[(lane.read + depths[row] - 1) % lane.length] : other;
  };
  const auto layOutTree = [&](std::span<const LaneCase> lanes) {
    auto *tree = static_cast<TreeRow *>(batch.buffers.treeRows.contents());
    for (uint32_t lane = 0; lane < lanes.size(); ++lane) {
      const LaneCase &laneCase = lanes[lane];
      uint32_t *inputs = batch.inputTokens() + lane * kRows;
      inputs[0] = laneTokens(laneCase).back();
      for (uint32_t row = 0; row < kRows; ++row) {
        tree[lane * kRows + row] = {ancestors[row], static_cast<uint16_t>(row ? parents[row] : SPLASH_TREE_ROOT),
                                    static_cast<uint16_t>(depths[row])};
        if (row)
          inputs[row] = rowToken(laneCase, row);
      }
    }
  };
  const auto policiesOf = [&](std::span<const LaneCase> lanes, std::vector<uint32_t> &reads) {
    std::vector<SamplingPolicy> policies;
    reads.assign(lanes.size(), 0);
    for (uint32_t lane = 0; lane < lanes.size(); ++lane) {
      const LaneCase &laneCase = lanes[lane];
      SamplingPolicy &policy = policies.emplace_back();
      policy.topK = 32;
      policy.temperature = laneCase.kind == Kind::SampledAfter ? 0.8F : 0.0F;
      if (laneCase.kind == Kind::None)
        continue;
      policy.excludedToken = excluded;
      if (laneCase.kind == Kind::Every)
        continue;
      const std::vector<uint32_t> tokens = laneTokens(laneCase);
      for (uint32_t length = 0; length <= laneCase.length; ++length)
        if (length <= tokens.size() && std::equal(before.begin(), before.begin() + length, tokens.end() - length))
          reads[lane] |= 1U << length;
      policy.excludedAfter = std::span(before).first(laneCase.length);
      policy.excludedAfterRead = reads[lane];
    }
    return policies;
  };
  // From the whole context; a first token's row has no path.
  const auto expected = [&](const LaneCase &laneCase, uint32_t row, bool first) {
    if (laneCase.kind == Kind::Every || laneCase.kind == Kind::None)
      return laneCase.kind == Kind::Every;
    std::vector<uint32_t> context = laneTokens(laneCase);
    if (!first)
      for (uint32_t walk = ancestors[row] & ~1U; walk; walk &= walk - 1)
        context.push_back(rowToken(laneCase, static_cast<uint32_t>(std::countr_zero(walk))));
    return context.size() >= laneCase.length &&
           std::equal(before.begin(), before.begin() + laneCase.length, context.end() - laneCase.length);
  };
  const auto fill = [&](size_t lanes) {
    for (uint32_t row = 0; row < lanes * kRows; ++row) {
      fillBest(batch, row, best(row));
      batch.row(row)[excluded] = 12.0F;
    }
  };
  const auto check = [&](std::span<const LaneCase> lanes, uint32_t row, uint32_t lane, bool first,
                         const std::string &where) {
    const uint32_t token = batch.outputTokens()[row];
    const bool excludes = expected(lanes[lane], row % kRows, first);
    if (lanes[lane].kind == Kind::SampledAfter)
      require(!excludes || (token < vocabulary && token != excluded), where + ": an excluding row drew its token");
    else
      require(token == (excludes ? best(row) : excluded),
              where + ": row " + std::to_string(row % kRows) + " of lane " + std::to_string(lane) +
                  (excludes ? " selected its excluded token" : " skipped a token it does not exclude"));
  };
  const auto run = [&](std::span<const LaneCase> lanes, const std::string &where) {
    std::vector<uint32_t> reads;
    const std::vector<SamplingPolicy> policies = policiesOf(lanes, reads);
    const bool excludes = std::ranges::any_of(lanes, [](const LaneCase &lane) { return lane.kind != Kind::None; });
    // The first token after a prompt, at each lane's last row.
    layOutTree(lanes);
    fill(lanes.size());
    batch.poison();
    CommandGraph initial;
    sampling.addInitial(initial, policies, batch.buffers, initialRows(lanes.size(), kRows - 1), stops, {});
    require(exclusions(initial) == (excludes ? 1 : 0),
            where + ": the first token's exclusion dispatch is wrong");
    static_cast<void>(backend.submitCommandAsync(initial.dispatches()).wait());
    for (uint32_t lane = 0; lane < lanes.size(); ++lane)
      check(lanes, lane * kRows + kRows - 1, lane, true, where + ", first token");
    layOutTree(lanes);
    fill(lanes.size());
    batch.poison();
    CommandGraph verify;
    sampling.addVerify(verify, policies, batch.buffers, layOut(batch.buffers, blocks(lanes.size())), stops, {});
    require(exclusions(verify) == (excludes ? 1 : 0),
            where + ": a verify's exclusion dispatch is wrong");
    static_cast<void>(backend.submitCommandAsync(verify.dispatches()).wait());
    for (uint32_t row = 0; row < lanes.size() * kRows; ++row)
      check(lanes, row, row / kRows, false, where + ", verify");
  };

  for (const auto &[length, read] : starts) {
    const std::array<LaneCase, 4> lanes{LaneCase{Kind::After, length, read}, LaneCase{Kind::SampledAfter, length, read},
                                        LaneCase{Kind::Every, 1, 0}, LaneCase{Kind::None, 1, 0}};
    run(lanes, "length " + std::to_string(length) + " read " + std::to_string(read));
  }
  for (const uint32_t count : checkedLanes(kLanes)) {
    std::vector<LaneCase> lanes;
    for (uint32_t lane = 0; lane < count; ++lane) {
      const auto [length, read] = starts[(lane * 7) % starts.size()];
      lanes.push_back({static_cast<Kind>(lane % 4), length, read});
    }
    run(lanes, std::to_string(count) + " lanes");
  }
}

// SamplingPolicy::thinkingCutoff: from its row on a lane selects the end's tokens, unless a draft before it ended
// thinking. At row 0 the lane proposes them itself; a constrained lane may wait for a mask that admits the first.
void thinkingCutoffs(MetalBackend &backend, uint32_t vocabulary) {
  const auto stops = shardEdgeStopTokens(vocabulary);
  const uint32_t close = vocabulary - 3, alsoEnds = vocabulary - 5;
  // Of one token, fewer than a verify's rows and more than a verify block's; no row prefers their other tokens.
  std::vector<std::vector<uint32_t>> ends;
  for (const uint32_t length : {1U, 3U, SPLASH_TARGET_VERIFY_ROWS + 3}) {
    std::vector<uint32_t> &end = ends.emplace_back();
    for (uint32_t index = 0; index + 1 < length; ++index)
      end.push_back(vocabulary - 6 - index % 5);
    end.push_back(close);
  }
  Sampling sampling(vocabulary);
  const Batch batch = makeBatch(backend, vocabulary, kLanes);
  const auto best = [&](uint32_t row) { return 5 + row * 7919 % (vocabulary - 16); };
  const uint32_t *tokens = batch.outputTokens();
  const auto dispatches = [](const CommandGraph &graph, const char *pipeline) {
    return std::ranges::count(graph.dispatches(), std::string(pipeline),
                              &splash::metal::ComputeDispatch::pipelineName);
  };
  const auto cutoffDispatches = [&](const CommandGraph &graph) {
    return dispatches(graph, "decode_sample_thinking_cutoff");
  };

  for (const std::vector<uint32_t> &end : ends) {
    for (const float temperature : {0.0F, 0.8F}) {
      for (const uint32_t row : {0U, 1U}) {
        fillBest(batch, kRows - 1, best(kRows - 1));
        batch.poison();
        SamplingPolicy policy{32, temperature};
        policy.thinkingCutoff = ThinkingCutoff{row, end, alsoEnds};
        CommandGraph initial;
        sampling.addInitial(initial, {&policy, 1}, batch.buffers, initialRows(1, kRows - 1), stops, {});
        require(cutoffDispatches(initial) == (row == 0 ? 1 : 0), "the first token's cutoff dispatch is wrong");
        static_cast<void>(backend.submitCommandAsync(initial.dispatches()).wait());
        require(tokens[kRows - 1] == (row == 0 ? end[0] : best(kRows - 1)), "the first token missed its cutoff");
      }
    }
  }
  // A lane that waits for its mask selects the end only where its first mask row admits it.
  uint32_t *masks = batch.masks();
  const uint32_t words = batch.maskWords();
  const auto refuse = [&](uint32_t lane, uint32_t row, uint32_t token) {
    masks[(uint64_t{lane} * kMaskRows + row) * words + token / 32] &= ~(1U << token % 32);
  };
  for (const std::vector<uint32_t> &end : ends) {
    for (const float temperature : {0.0F, 0.8F}) {
      for (const bool admitted : {false, true}) {
        fillBest(batch, kRows - 1, best(kRows - 1));
        std::fill_n(masks, words, ~0U);
        if (!admitted)
          refuse(0, 0, end[0]);
        batch.poison();
        SamplingPolicy policy{32, temperature, 1.0F, true};
        policy.thinkingCutoff = ThinkingCutoff{0, end, alsoEnds, true};
        runInitial(backend, sampling, {&policy, 1}, batch, initialRows(1, kRows - 1), stops);
        require(tokens[kRows - 1] == (admitted ? end[0] : best(kRows - 1)),
                "a first token's end did not wait for its mask");
      }
    }
  }

  // The first tokens left their trees' roots; the verifies below take each lane's block as a chain.
  writeChains(batch.buffers.treeRows, blocks(kLanes));
  const AcceptanceBuffers acceptance = acceptanceBuffers(backend, batch, kLanes);
  // A sixteen-row lane drafts past the draft's positions, as the selector's chains do.
  constexpr uint32_t kDrafts = kRows - 1;
  const auto draft = [&](uint32_t lane, uint32_t position, uint32_t token) {
    batch.inputTokens()[lane * kRows + position + 1] = token;
  };
  // Its first replacedProposals() rows after the anchor hold the end's tokens.
  const auto proposeEnds = [&](std::span<const SamplingPolicy> policies) {
    for (uint32_t lane = 0; lane < policies.size(); ++lane)
      if (const auto &cutoff = policies[lane].thinkingCutoff)
        for (uint32_t row = 1; row < kRows && row <= cutoff->replacedProposals(); ++row)
          batch.inputTokens()[lane * kRows + row] = cutoff->end[row - 1];
  };
  std::array<uint32_t, kLanes> maximumRetained;
  maximumRetained.fill(kRows);
  // Up to the first draft that is not its row's token, and that row's token.
  const auto retainedRows = [](std::span<const uint32_t> drafts, std::span<const uint32_t> rows) {
    const auto mismatch = std::ranges::mismatch(drafts, rows.first(kDrafts));
    return mismatch.in1 == drafts.end() ? kRows : uint32_t(mismatch.in1 - drafts.begin()) + 1;
  };
  const auto verifyLanes = [&](CommandGraph &verify, std::span<const SamplingPolicy> policies,
                               const std::array<std::array<uint32_t, kRows>, kLanes> &expected,
                               const std::array<std::array<uint32_t, kDrafts>, kLanes> &drafts) {
    sampling.addVerify(verify, policies, batch.buffers, layOut(batch.buffers, blocks(policies.size())), stops, {});
    require(cutoffDispatches(verify) == 1, "a verify with cutoffs dispatched them other than once");
    sampling.addAcceptance(verify, acceptance, blockStep(policies.size()), maximumRetained, stops);
    static_cast<void>(backend.submitCommandAsync(verify.dispatches()).wait());
    const auto *retained = static_cast<const uint32_t *>(acceptance.retainedCounts.contents());
    for (uint32_t lane = 0; lane < kLanes; ++lane) {
      require(retained[lane] == retainedRows(drafts[lane], expected[lane]),
              "a lane retained the wrong tokens at its cutoff");
      for (uint32_t row = 0; row < retained[lane]; ++row)
        require(tokens[lane * kRows + row] == expected[lane][row], "a lane's tokens missed its thinking cutoff");
    }
  };

  enum class Draft { Best, EndsBefore, AlsoEndsBefore, DraftsFirst, DraftsAll };
  for (const std::vector<uint32_t> &end : ends) {
    for (const uint64_t samplingMask : {tiledMask(0), tiledMask(0b0101), tiledMask(0b1111)}) {
      for (const Draft kind :
           {Draft::Best, Draft::EndsBefore, Draft::AlsoEndsBefore, Draft::DraftsFirst, Draft::DraftsAll}) {
        // Lane l's cutoff is at row cuts[l]; kRows cuts nothing.
        for (const std::vector<uint32_t> &cuts : {tiled(std::array<uint32_t, 8>{0, 3, 6, 7}, kLanes),
                                                  tiled(std::array<uint32_t, 8>{kRows, 2, 5, 1}, kLanes)}) {
          std::vector<SamplingPolicy> policies;
          std::array<std::array<uint32_t, kRows>, kLanes> expected{};
          std::array<std::array<uint32_t, kDrafts>, kLanes> drafts{};
          for (uint32_t lane = 0; lane < kLanes; ++lane) {
            SamplingPolicy policy{32, (samplingMask >> lane & 1U) ? 0.8F : 0.0F};
            const uint32_t cut = cuts[lane];
            policy.thinkingCutoff = ThinkingCutoff{cut, end, alsoEnds};
            policies.push_back(policy);
            for (uint32_t row = 0; row < kRows; ++row) {
              fillBest(batch, lane * kRows + row, best(lane * kRows + row));
              expected[lane][row] = best(lane * kRows + row);
              if (row < kDrafts)
                drafts[lane][row] = best(lane * kRows + row);
            }
            // Thinking that a draft token ended before the cutoff leaves every row its own selection.
            if ((kind == Draft::EndsBefore || kind == Draft::AlsoEndsBefore) && cut >= 2 && cut < kRows) {
              const uint32_t at = cut - 2, ending = kind == Draft::EndsBefore ? close : alsoEnds;
              fillBest(batch, lane * kRows + at, ending);
              expected[lane][at] = drafts[lane][at] = ending;
            } else {
              for (uint32_t index = 0; index < end.size() && cut + index < kRows; ++index) {
                expected[lane][cut + index] = end[index];
                const bool drafted = kind == Draft::DraftsAll || (kind == Draft::DraftsFirst && index == 0);
                if (drafted && cut + index < kDrafts)
                  drafts[lane][cut + index] = end[index];
              }
            }
            for (uint32_t position = 0; position < kDrafts; ++position)
              draft(lane, position, drafts[lane][position]);
          }
          batch.poison();
          CommandGraph verify;
          verifyLanes(verify, policies, expected, drafts);
        }
      }
    }
  }

  // The masks of row cuts[l] and the next waits[l] - 1 refuse the end's first token: they keep their own selections,
  // and a draft among them that ends thinking leaves every row its own. Such an end proposes nothing.
  enum class Waiting { Best, DraftsFirst, EndsWhileWaiting };
  using PerLane = std::array<uint32_t, 8>;
  for (const std::vector<uint32_t> &end : ends) {
    for (const uint64_t samplingMask : {tiledMask(0), tiledMask(0b0101), tiledMask(0b1111)}) {
      for (const Waiting kind : {Waiting::Best, Waiting::DraftsFirst, Waiting::EndsWhileWaiting}) {
        for (const auto &[cuts, waits] :
             {std::pair{tiled(PerLane{0, 3, 6, 2}, kLanes), tiled(PerLane{1, 2, 1, 3}, kLanes)},
              std::pair{tiled(PerLane{0, 1, 5, 7}, kLanes), tiled(PerLane{kRows, 0, 3, 1}, kLanes)}}) {
          std::vector<SamplingPolicy> policies;
          std::array<std::array<uint32_t, kRows>, kLanes> expected{};
          std::array<std::array<uint32_t, kDrafts>, kLanes> drafts{};
          std::fill_n(masks, uint64_t{kLanes} * kMaskRows * words, ~0U);
          for (uint32_t lane = 0; lane < kLanes; ++lane) {
            SamplingPolicy policy{32, (samplingMask >> lane & 1U) ? 0.8F : 0.0F, 1.0F, true};
            policy.thinkingCutoff = ThinkingCutoff{cuts[lane], end, alsoEnds, true};
            policies.push_back(policy);
            for (uint32_t row = 0; row < kRows; ++row) {
              fillBest(batch, lane * kRows + row, best(lane * kRows + row));
              expected[lane][row] = best(lane * kRows + row);
              if (row < kDrafts)
                drafts[lane][row] = best(lane * kRows + row);
            }
            // Verify row r reads mask row r + 1.
            const uint32_t start = std::min(cuts[lane] + waits[lane], kRows);
            for (uint32_t row = cuts[lane]; row < start; ++row)
              refuse(lane, row + 1, end[0]);
            if (kind == Waiting::EndsWhileWaiting && end.size() > 1 && cuts[lane] < start && start <= kDrafts) {
              const uint32_t at = start - 1;
              fillBest(batch, lane * kRows + at, close);
              expected[lane][at] = drafts[lane][at] = close;
            } else {
              for (uint32_t index = 0; index < end.size() && start + index < kRows; ++index)
                expected[lane][start + index] = end[index];
              if (kind == Waiting::DraftsFirst && start < kDrafts)
                drafts[lane][start] = end[0];
            }
            for (uint32_t position = 0; position < kDrafts; ++position)
              draft(lane, position, drafts[lane][position]);
          }
          for (const SamplingPolicy &policy : policies)
            require(!policy.thinkingCutoff->replacedProposals(), "an end that waits for its mask proposed tokens");
          batch.poison();
          CommandGraph verify;
          verifyLanes(verify, policies, expected, drafts);
        }
      }
    }
  }

  // Lane 0 has more end tokens left than rows, lane 1 three, lane 3 the close alone; lane 2's end starts at row 2.
  const std::vector<uint32_t> &end = ends.back();
  const std::span<const uint32_t> whole(end);
  const std::vector<ThinkingCutoff> started =
      tiled(std::array<ThinkingCutoff, 8>{
                ThinkingCutoff{0, whole, alsoEnds}, ThinkingCutoff{0, whole.last(3), alsoEnds},
                ThinkingCutoff{2, whole, alsoEnds}, ThinkingCutoff{0, whole.last(1), alsoEnds},
                ThinkingCutoff{0, whole.last(2), alsoEnds}, ThinkingCutoff{0, whole, alsoEnds},
                ThinkingCutoff{2, whole, alsoEnds}, ThinkingCutoff{0, whole.last(3), alsoEnds}},
            kLanes);
  for (const uint64_t samplingMask : {tiledMask(0), tiledMask(0b0101), tiledMask(0b1111)}) {
    std::vector<SamplingPolicy> policies;
    std::array<std::array<uint32_t, kRows>, kLanes> expected{};
    std::array<std::array<uint32_t, kDrafts>, kLanes> drafts{};
    for (uint32_t lane = 0; lane < kLanes; ++lane) {
      SamplingPolicy policy{32, (samplingMask >> lane & 1U) ? 0.8F : 0.0F};
      policy.thinkingCutoff = started[lane];
      policies.push_back(policy);
      batch.inputTokens()[lane * kRows] = 3 + lane;
      for (uint32_t row = 0; row < kRows; ++row) {
        fillBest(batch, lane * kRows + row, best(lane * kRows + row));
        expected[lane][row] = best(lane * kRows + row);
        if (row < kDrafts) {
          draft(lane, row, best(lane * kRows + row));
          drafts[lane][row] = best(lane * kRows + row);
        }
      }
      const ThinkingCutoff &cutoff = started[lane];
      for (uint32_t index = 0; index < cutoff.end.size() && cutoff.row + index < kRows; ++index) {
        expected[lane][cutoff.row + index] = cutoff.end[index];
        if (index < cutoff.replacedProposals())
          drafts[lane][index] = cutoff.end[index];
      }
    }
    proposeEnds(policies);
    batch.poison();
    CommandGraph verify;
    verifyLanes(verify, policies, expected, drafts);
  }

  // Of constrained lanes at row 0, only those whose ends do not wait propose them.
  const std::vector<ThinkingCutoff> drafting =
      tiled(std::array<ThinkingCutoff, 8>{
                ThinkingCutoff{0, whole, alsoEnds, true}, ThinkingCutoff{0, whole.last(3), alsoEnds},
                ThinkingCutoff{0, whole, alsoEnds}, ThinkingCutoff{0, whole.last(1), alsoEnds, true},
                ThinkingCutoff{0, whole, alsoEnds, true}, ThinkingCutoff{0, whole.last(3), alsoEnds},
                ThinkingCutoff{0, whole, alsoEnds}, ThinkingCutoff{0, whole.last(1), alsoEnds, true}},
            kLanes);
  const std::vector<uint32_t> replaced =
      tiled(std::array<uint32_t, 8>{0, 3, SPLASH_TREE_CHAIN_TOKENS, 0, 0, 3, SPLASH_TREE_CHAIN_TOKENS, 0}, kLanes);
  for (uint32_t lane = 0; lane < kLanes; ++lane)
    require(drafting[lane].replacedProposals() == replaced[lane], "an end counted the wrong replaced proposals");

  // A row without a selectable logit keeps its sentinel, so that the lane still fails.
  constexpr uint32_t kSentinel = 0xFFFFFFFFU;
  const std::vector<uint32_t> nonFinite =
      tiled(std::array<uint32_t, 8>{0, 2, 5, kRows - 1, 1, 3, 6, kRows - 2}, kLanes);
  for (const uint64_t samplingMask : {tiledMask(0), tiledMask(0b0101), tiledMask(0b1111)}) {
    std::vector<SamplingPolicy> policies;
    for (uint32_t lane = 0; lane < kLanes; ++lane) {
      SamplingPolicy policy{32, (samplingMask >> lane & 1U) ? 0.8F : 0.0F};
      policy.thinkingCutoff = ThinkingCutoff{0, whole, alsoEnds};
      policies.push_back(policy);
      for (uint32_t row = 0; row < kRows; ++row) {
        fillBest(batch, lane * kRows + row, best(lane * kRows + row));
        if (row < kDrafts)
          draft(lane, row, best(lane * kRows + row));
      }
      float *values = batch.row(lane * kRows + nonFinite[lane]);
      std::fill(values, values + vocabulary, std::numeric_limits<float>::quiet_NaN());
    }
    proposeEnds(policies);
    batch.poison();
    CommandGraph verify;
    sampling.addVerify(verify, policies, batch.buffers, layOut(batch.buffers, blocks(policies.size())), stops, {});
    sampling.addAcceptance(verify, acceptance, blockStep(policies.size()), maximumRetained, stops);
    static_cast<void>(backend.submitCommandAsync(verify.dispatches()).wait());
    const auto *retained = static_cast<const uint32_t *>(acceptance.retainedCounts.contents());
    for (uint32_t lane = 0; lane < kLanes; ++lane) {
      const uint32_t bad = nonFinite[lane];
      require(retained[lane] == bad + 1 && tokens[lane * kRows + bad] == kSentinel &&
                  std::ranges::equal(std::span(tokens + lane * kRows, bad), whole.first(bad)),
              "a row with no selectable logit took its end token");
    }
  }

  SamplingPolicy none{32, 0.0F};
  none.thinkingCutoff = ThinkingCutoff{kRows, end, alsoEnds};
  const std::array<SamplingPolicy, 2> uncut{none, SamplingPolicy{}};
  CommandGraph graph;
  sampling.addVerify(graph, uncut, batch.buffers, layOut(batch.buffers, blocks(uncut.size())), stops, {});
  require(cutoffDispatches(graph) == 0, "a verify without a cutoff in its rows dispatched one");

  // Only a constrained lane has masks to wait for, and the end's first token must be inside the vocabulary.
  SamplingPolicy unconstrained{32, 0.0F};
  unconstrained.thinkingCutoff = ThinkingCutoff{0, end, alsoEnds, true};
  const std::array<uint32_t, 2> outside{vocabulary, close};
  SamplingPolicy outsideStart{32, 0.0F, 1.0F, true};
  outsideStart.thinkingCutoff = ThinkingCutoff{0, outside, alsoEnds, true};
  for (const auto &[policy, refusal] :
       {std::pair{unconstrained, "unconstrained lane's thinking end waits"},
        std::pair{outsideStart, "waits for a mask starts outside the vocabulary"}}) {
    rejects(
        [&] {
          CommandGraph refused;
          sampling.addVerify(refused, {&policy, 1}, batch.buffers, layOut(batch.buffers, blocks(1)), stops, {});
        },
        refusal, "a thinking end waited for a mask it cannot read");
  }
}

// More tokens tie where top_k or top_p cuts than a group orders in threadgroup memory, and fewer: the lowest ids stay.
void ties(MetalBackend &backend) {
  constexpr uint32_t vocabulary = 248320;
  Sampling sampling(vocabulary);
  const Batch batch = makeBatch(backend, vocabulary, 1);
  const MetalBuffer table = allocate(backend, uint64_t{kLanes} * vocabulary * 4);
  const std::array<uint32_t, 1> tableRows{1};
  struct Case final {
    const char *name;
    uint32_t tied;
    uint32_t above;
    SamplingPolicy policy;
  };
  // Every tie holds a positive logit whose repetition 1e-37 saturates.
  for (Case c :
       {Case{"top_k within 3000 ties", 3000, 10, {1510, 1.0F, 1.0F, false}},
        Case{"top_k within 600 ties", 600, 10, {310, 0.7F, 1.0F, false}},
        Case{"top_k then top_p within 3000 ties",
             3000,
             10,
             {1510, 2.0F, 0.9F, false}},
        Case{"top_p within 3000 ties", 3000, 0, {0, 1.0F, 0.4999F, false}},
        Case{"top_p within 3000 saturated ties",
             3000,
             0,
             {0, 1.0F, 0.9001F, false, false, {1e-37F, 0.0F, 0.0F}}}}) {
    Random random(0x74696573 + c.tied + c.policy.topK);
    const bool saturated = c.policy.penalties.active();
    std::vector<uint32_t> tied;
    for (uint32_t index = 0; index < c.tied; ++index)
      tied.push_back(40 + index * 79);
    std::span<uint32_t> words = tableRow(table, vocabulary, tableRows[0]);
    std::fill(words.begin(), words.end(), 0U);
    for (uint32_t row = 0; row < kRows; ++row) {
      float *logits = batch.row(row);
      for (uint32_t token = 0; token < vocabulary; ++token)
        logits[token] = -12.0F + random.unit();
      for (const uint32_t token : tied) {
        logits[token] = saturated ? 45.0F + float(token % 5) : 2.0F;
        words[token] = saturated ? SPLASH_PENALTY_PROMPT_BIT : 0U;
      }
      for (uint32_t index = 0; index < c.above; ++index)
        logits[5 + index * 13] = 5.0F + float(index);
    }
    // As the kernels see them, saturated.
    std::vector<float> expected(batch.row(0), batch.row(0) + vocabulary);
    if (saturated)
      for (const uint32_t token : tied)
        expected[token] = kFloatMax;
    const Distribution target =
        referenceDistribution(expected.data(), vocabulary, c.policy);
    require(target.margin > kTopPMargin, std::string(c.name) +
                                             ": test data is ambiguous");
    const uint32_t kept = static_cast<uint32_t>(target.order.size()) - c.above;
    require(kept > 0 && kept < c.tied,
            std::string(c.name) + ": the cut is not within the ties");
    for (uint32_t position = 0; position < kPositions; ++position) {
      const uint32_t draft = position % 2 ? tied[kept] : tied[kept - 1];
      setDraft(batch, 0, position, draft);
    }
    drawNoise({&c.policy, 1}, random);
    batch.poison();
    runVerify(backend, sampling, {&c.policy, 1}, batch, kStopTokens, {table, tableRows});
    for (uint32_t row = 0; row < kRows; ++row)
      requireSampledRow(batch, row, c.policy.noise, target,
                        std::string(c.name) + " row " + std::to_string(row));
  }
}

void onlyTheMostLikelyIsGreedy() {
  require(SamplingPolicy{0, 0.8F}.samples() && !SamplingPolicy{}.samples() &&
              !SamplingPolicy{1, 0.8F}.samples() &&
              !SamplingPolicy{.temperature = 0.8F, .minP = 1.0F}.samples(),
          "a policy that keeps one token sampled");
}

// One token weighs 1, ten 0.3, twenty 0.1, a hundred 0.01 at temperature 1. min_p keeps whole classes, top_k and top_p
// cut within what it kept, and the cut follows the temperature.
void minPCuts(MetalBackend &backend) {
  constexpr uint32_t vocabulary = 4096;
  Sampling sampling(vocabulary);
  const Batch batch = makeBatch(backend, vocabulary, 1);
  struct Class final {
    uint32_t first;
    uint32_t count;
    float weight;
  };
  constexpr std::array<Class, 4> classes{
      Class{5, 1, 1.0F}, Class{100, 10, 0.3F}, Class{200, 20, 0.1F},
      Class{300, 100, 0.01F}};
  Random random(0x6d696e70);
  for (uint32_t row = 0; row < kRows; ++row) {
    float *logits = batch.row(row);
    std::fill(logits, logits + vocabulary, -1000.0F);
    for (const Class &c : classes)
      for (uint32_t index = 0; index < c.count; ++index)
        logits[c.first + index] = std::log(c.weight);
  }
  batch.inputTokens()[0] = 7;
  struct Case final {
    const char *name;
    SamplingPolicy policy;
    // And a token of the last class it keeps and one of the first it drops.
    uint32_t kept;
    uint32_t last;
    uint32_t dropped;
  };
  for (Case c :
       {Case{"min_p 0.2", {0, 1.0F, 1.0F, false, false, {}, 0.2F}, 11, 109,
             200},
        Case{"min_p 0.05", {0, 1.0F, 1.0F, false, false, {}, 0.05F}, 31, 219,
             300},
        Case{"min_p 0.31 drops a whole tie",
             {0, 1.0F, 1.0F, false, false, {}, 0.31F}, 1, 5, 109},
        Case{"min_p 0.05 at temperature 0.5",
             {0, 0.5F, 1.0F, false, false, {}, 0.05F}, 11, 109, 200},
        Case{"min_p 0.2 then top_k 5",
             {5, 1.0F, 1.0F, false, false, {}, 0.2F}, 5, 103, 104},
        Case{"min_p 0.05 then top_p 0.5 of what it kept",
             {0, 1.0F, 0.5F, false, false, {}, 0.05F}, 8, 106, 107}}) {
    const Distribution target =
        referenceDistribution(batch.row(0), vocabulary, c.policy);
    require(target.order.size() == c.kept && target.ambiguousMass == 0.0 &&
                target.probability(c.last) > 0.0 &&
                target.probability(c.dropped) == 0.0,
            std::string(c.name) + ": the reference keeps " +
                std::to_string(target.order.size()) + " tokens");
    for (uint32_t position = 0; position < kPositions; ++position) {
      const uint32_t draft = position % 2 ? c.dropped : c.last;
      setDraft(batch, 0, position, draft);
    }
    drawNoise({&c.policy, 1}, random);
    batch.poison();
    runVerify(backend, sampling, {&c.policy, 1}, batch, kStopTokens);
    for (uint32_t row = 0; row < kRows; ++row)
      requireSampledRow(batch, row, c.policy.noise, target,
                        std::string(c.name) + " row " + std::to_string(row));
  }
}

// The draft proposes each position's draw until a lane's wrong one; acceptance keeps the right tokens, then that
// position's draw, or the bonus token.
void speculativeWholeVocabulary(MetalBackend &backend) {
  constexpr uint32_t vocabulary = 5003;
  constexpr uint32_t lanes = 4;
  constexpr std::array<uint32_t, lanes> kWrongAt{2, kPositions, 4, 6};
  Random random(0x77686f6c);
  Sampling sampling(vocabulary);
  const Batch batch = makeBatch(backend, vocabulary, lanes);
  std::vector<SamplingPolicy> policies{
      {0, 1.0F, 1.0F, false},
      {2000, 0.8F, 0.97F, false},
      {20, 0.9F, 0.9F, false},
      {0, 1.0F, 1.0F, false, false, {}, 0.02F}};
  drawNoise(policies, random);
  const AcceptanceBuffers acceptance = acceptanceBuffers(backend, batch, lanes);
  std::array<std::array<uint32_t, kRows>, lanes> expectedOutput{};
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    uint32_t *inputs = batch.inputTokens() + lane * kRows;
    inputs[0] = 9;
    for (uint32_t row = 0; row < kRows; ++row) {
      // A row whose draw is ambiguous is filled again.
      std::optional<uint32_t> drawn;
      Distribution target;
      for (uint32_t attempt = 0; !drawn; ++attempt) {
        require(attempt < 100, "test data is ambiguous at every draw");
        fillShaped(batch.row(lane * kRows + row), vocabulary, row % 2 ? Shape::Flat : Shape::Graded, random);
        target = referenceDistribution(batch.row(lane * kRows + row), vocabulary, policies[lane]);
        drawn = referenceDraw(target, policies[lane].noise, row);
      }
      if (row <= kWrongAt[lane])
        expectedOutput[lane][row] = *drawn;
      const uint32_t draft = row != kWrongAt[lane] ? *drawn : target.order[target.order[0] == *drawn];
      if (row < kPositions)
        inputs[row + 1] = draft;
    }
  }
  batch.poison();
  CommandGraph graph;
  sampling.addVerify(graph, policies, batch.buffers, layOut(batch.buffers, blocks(policies.size())), kStopTokens, {});
  const std::array<uint32_t, lanes> maximumRetained{kRows, kRows, kRows, kRows};
  sampling.addAcceptance(graph, acceptance, blockStep(policies.size()), maximumRetained, kStopTokens);
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  const auto *acceptedCounts =
      static_cast<const uint32_t *>(acceptance.acceptedCounts.contents());
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    const std::string label = "acceptance lane " + std::to_string(lane);
    require(acceptedCounts[lane] == kWrongAt[lane],
            label + ": accepted " + std::to_string(acceptedCounts[lane]) +
                " draft tokens, not " + std::to_string(kWrongAt[lane]));
    for (uint32_t position = 0; position <= kWrongAt[lane]; ++position)
      require(batch.outputTokens()[lane * kRows + position] ==
                  expectedOutput[lane][position],
              label + ": output " + std::to_string(position) +
                  " differs from a sequential decode");
  }
}

// How many ordinary searches one that ends far below the maximum or in a saturated tail may take: a sound one takes
// up to about twelve, one that splits by the temperature alone hundreds of passes.
constexpr double kExtremeSearchBound = 24.0;
void extremeSearches(MetalBackend &backend) {
  constexpr uint32_t vocabulary = 248320;
  Sampling sampling(vocabulary);
  const Batch batch = makeBatch(backend, vocabulary, 1);
  const MetalBuffer table = allocate(backend, uint64_t{kLanes} * vocabulary * 4);
  const std::array<uint32_t, 1> tableRows{2};
  // fillRow's negative bulk, which repetition scales into the tail, and some spikes.
  std::span<uint32_t> words = tableRow(table, vocabulary, tableRows[0]);
  for (uint32_t token = 0; token < vocabulary; token += 4)
    words[token] = SPLASH_PENALTY_PROMPT_BIT;
  Random random(0x65787472);
  for (uint32_t row = 0; row < kRows; ++row)
    fillRow(batch.row(row), vocabulary, random);
  for (uint32_t position = 0; position < kPositions; ++position) {
    const uint32_t draft = 3 + random.next() % (vocabulary - 3);
    setDraft(batch, 0, position, draft);
  }
  batch.inputTokens()[0] = 7;
  const std::vector<float> original(batch.logits(),
                                    batch.logits() + batch.rows * vocabulary);
  // The fastest of a few, each on fresh logits.
  const auto run = [&](const SamplingPolicy &policy) {
    double fastest = std::numeric_limits<double>::infinity();
    for (uint32_t attempt = 0; attempt < 3; ++attempt) {
      std::copy(original.begin(), original.end(), batch.logits());
      batch.poison();
      CommandGraph verify;
      sampling.addVerify(verify, {&policy, 1}, batch.buffers, layOut(batch.buffers, blocks(1)),
                         kStopTokens, {table, tableRows});
      fastest = std::min(
          fastest, backend.submitCommandAsync(verify.dispatches()).wait().gpuSeconds);
    }
    return fastest;
  };
  const double ordinary = run({1000, 1.0F, 1.0F, false});
  // The default request and a common non-thinking one.
  for (const SamplingPolicy &policy : {SamplingPolicy{20, 1.0F, 0.95F, false},
                                       SamplingPolicy{20, 0.7F, 0.8F, false}})
    std::cout << "sampling search top_k 20 temperature " << policy.temperature
              << " top_p " << policy.topP << ": " << run(policy) * 1e3
              << " ms, ordinary " << ordinary * 1e3 << " ms\n";
  constexpr uint32_t kTail = vocabulary - 2000;
  struct Case final {
    const char *name;
    SamplingPolicy policy;
  };
  for (const Case &c :
       {Case{"top_k 1000 at temperature 1e-6", {1000, 1e-6F, 1.0F, false}},
        Case{"top_k in a tail saturated by repetition 1e38",
             {kTail, 1.0F, 1.0F, false, false, {1e38F, 0.0F, 0.0F}}},
        Case{"top_k in a tail spread by repetition 1e6",
             {kTail, 1.0F, 1.0F, false, false, {1e6F, 0.0F, 0.0F}}},
        Case{"top_k in a saturated tail at temperature 1e-5",
             {kTail, 1e-5F, 1.0F, false, false, {1e38F, 0.0F, 0.0F}}}}) {
    const double seconds = run(c.policy);
    std::cout << "extreme search " << c.name << ": " << seconds * 1e3
              << " ms, ordinary " << ordinary * 1e3 << " ms\n";
    for (uint32_t row = 0; row < kRows; ++row)
      requireSampledRow(batch, row, c.policy.noise,
                        referenceDistribution(batch.row(row), vocabulary,
                                              c.policy),
                        std::string(c.name) + " row " + std::to_string(row));
    require(seconds <= kExtremeSearchBound * ordinary,
            std::string(c.name) + ": the search took " +
                std::to_string(seconds / ordinary) + " times an ordinary one");
  }
}

// Rows of NaN or -inf select 0xFFFFFFFF, which acceptance retains and the runtime reports as the request's own failure.
void nonFiniteRowsSelectTheSentinel(MetalBackend &backend) {
  constexpr uint32_t vocabulary = 1003;
  constexpr uint32_t kSentinel = 0xFFFFFFFFU;
  Sampling sampling(vocabulary);
  const Batch batch = makeBatch(backend, vocabulary, 1);
  const AcceptanceBuffers acceptance = acceptanceBuffers(backend, batch, 1);
  Random random(0x6e616e);
  for (uint32_t position = 0; position < kPositions; ++position)
    setDraft(batch, 0, position, 3 + random.next() % (vocabulary - 3));
  batch.inputTokens()[0] = 7;
  // Repetition must not make its logit selectable.
  const std::array<uint32_t, 1> penaltyRows{0};
  const PenaltyTable penalties{
      allocate(backend, uint64_t{vocabulary} * sizeof(uint32_t)), penaltyRows};
  std::memset(penalties.words.contents(), 0, penalties.words.sizeBytes());
  static_cast<uint32_t *>(penalties.words.contents())[29] = SPLASH_PENALTY_PROMPT_BIT;
  for (SamplingPolicy policy : {SamplingPolicy{1, 0.0F, 1.0F, false},
                                SamplingPolicy{20, 1.0F, 0.9F, false}}) {
    for (const float logit : {std::numeric_limits<float>::quiet_NaN(),
                              -std::numeric_limits<float>::infinity()}) {
      for (const float repetition : {1.0F, 1.1F}) {
        policy.penalties.repetition = repetition;
        const std::string label =
            std::string(policy.samples() ? "sampled" : "greedy") +
            (std::isnan(logit) ? ", NaN" : ", -inf") +
            (policy.penalties.active() ? ", penalized" : "");
        std::fill(batch.logits(), batch.logits() + batch.rows * vocabulary, logit);
        batch.poison();
        runInitial(backend, sampling, {&policy, 1}, batch, initialRows(1, 0), kStopTokens, penalties);
        require(batch.outputTokens()[0] == kSentinel,
                label + ": a first token from a row with no selectable logit is " +
                    std::to_string(batch.outputTokens()[0]));
        batch.poison();
        runVerify(backend, sampling, {&policy, 1}, batch, kStopTokens, penalties);
        for (uint32_t row = 0; row < kRows; ++row) {
          require(batch.outputTokens()[row] == kSentinel,
                  label + ": verify row " + std::to_string(row) +
                      " with no selectable logit selected " +
                      std::to_string(batch.outputTokens()[row]));
          require(penaltyMatches(batch.row(row)[29], logit, 0, true,
                                 policy.penalties),
                  label + ": a penalty rewrote row " + std::to_string(row) +
                      "'s unselectable logit");
        }
        CommandGraph accept;
        const std::array<uint32_t, 1> maximumRetained{kRows};
        sampling.addAcceptance(accept, acceptance, blockStep(1), maximumRetained, kStopTokens);
        static_cast<void>(backend.submitCommandAsync(accept.dispatches()).wait());
        const uint32_t retained =
            *static_cast<const uint32_t *>(acceptance.retainedCounts.contents());
        require(retained >= 1 && retained <= kRows &&
                    batch.outputTokens()[retained - 1] == kSentinel,
                label + ": acceptance did not retain the sentinel as its anchor");
      }
    }
  }
}

// Vocabularies and row offsets around argmax_shard's slices: a maximum on a random token and on both sides of a slice
// edge, among NaN, -inf and ties of -0 with +0.
void argmaxSlices(MetalBackend &backend) {
  // NaN, and then logits in ascending order.
  constexpr std::array<float, 8> kAscending{
      std::numeric_limits<float>::quiet_NaN(), -INFINITY, -kFloatMax, -1.5F,
      -0.0F, 0.0F, 1.0F, INFINITY};
  constexpr uint32_t kShards = SPLASH_TARGET_SAMPLING_SHARDS;
  const std::array<SamplingPolicy, 4> policies{
      SamplingPolicy{1, 0.0F, 1.0F, false, false}, SamplingPolicy{1, 0.0F, 1.0F, true, false},
      SamplingPolicy{1, 0.0F, 1.0F, false, true}, SamplingPolicy{1, 0.0F, 1.0F, true, true}};
  std::vector<uint32_t> vocabularies(17);
  std::iota(vocabularies.begin(), vocabularies.end(), 1U);
  vocabularies.insert(vocabularies.end(), {63U, 64U, 65U, 66U, 67U, 68U, 1003U});
  for (const uint32_t vocabulary : vocabularies) {
    Random random(0x736c696365 + vocabulary);
    Sampling sampling(vocabulary);
    const Batch batch = makeBatch(backend, vocabulary, policies.size());
    const uint32_t slice = ((vocabulary + kShards - 1) / kShards + 3) & ~3U;
    const StopTokens stops{random.next() % vocabulary, (slice - 1) % vocabulary,
                           slice % vocabulary, vocabulary - 1};
    for (uint32_t row = 0; row < batch.rows; ++row) {
      const uint32_t top = 1 + row % (kAscending.size() - 1);
      const uint32_t edge = (1 + row % (kShards - 1)) * slice;
      float *logits = batch.row(row);
      for (uint32_t token = 0; token < vocabulary; ++token)
        logits[token] = kAscending[random.next() % top];
      for (const uint32_t token :
           {random.next() % vocabulary, (edge - 1) % vocabulary, edge % vocabulary})
        logits[token] = kAscending[top];
    }
    for (uint32_t word = 0; word < policies.size() * kMaskRows * batch.maskWords(); ++word)
      batch.masks()[word] = random.next();
    const auto check = [&](uint32_t row, uint32_t lane, uint32_t maskRow, const std::string &label) {
      const Admission admits{
          policies[lane].constrained
              ? batch.masks() + (uint64_t{lane} * kMaskRows + maskRow) * batch.maskWords()
              : nullptr,
          policies[lane].excludesStopTokens, stops};
      require(batch.outputTokens()[row] == referenceArgmax(batch.row(row), vocabulary, admits),
              label + " row " + std::to_string(row) + " of vocabulary " +
                  std::to_string(vocabulary) + " lost its argmax");
    };

    batch.poison();
    runVerify(backend, sampling, policies, batch, stops);
    for (uint32_t row = 0; row < batch.rows; ++row)
      check(row, row / kRows, row % kRows + 1, "verify");
    for (uint32_t offset = 0; offset < kRows; ++offset) {
      const std::vector<uint32_t> rows = initialRows(policies.size(), offset);
      batch.poison();
      runInitial(backend, sampling, policies, batch, rows, stops);
      for (uint32_t lane = 0; lane < policies.size(); ++lane)
        check(rows[lane], lane, 0, "initial");
    }
  }
}

// Rows of a tree count and cut by their own paths. Rows 1 and 2 follow the anchor, 3 and 4 row 1, 5 row 2, 6 and 7
// row 5; tokens repeat across branches, and row 2 holds the close of thinking.
void treeSelections(MetalBackend &backend) {
  constexpr uint32_t vocabulary = 1003;
  const uint32_t close = vocabulary - 3, alsoEnds = vocabulary - 5;
  const std::array<uint32_t, 2> end{vocabulary - 6, close};
  constexpr std::array<uint32_t, kRows> parents{0, 0, 0, 1, 1, 2, 5, 5};
  Sampling sampling(vocabulary);
  const Batch batch = makeBatch(backend, vocabulary, 2);
  auto *tree = static_cast<TreeRow *>(batch.buffers.treeRows.contents());
  Random random(0x70617468);
  std::array<uint32_t, kRows> depth{}, ancestors{};
  for (uint32_t lane = 0; lane < 2; ++lane)
    for (uint32_t row = 0; row < kRows; ++row) {
      depth[row] = row ? depth[parents[row]] + 1 : 0;
      ancestors[row] = (row ? ancestors[parents[row]] : 0U) | (1U << row);
      tree[lane * kRows + row] = {ancestors[row], static_cast<uint16_t>(row ? parents[row] : SPLASH_TREE_ROOT),
                                  static_cast<uint16_t>(depth[row])};
    }
  const MetalBuffer table = penaltyTable(backend, vocabulary);
  const std::array<uint32_t, 2> tableRows{1, 2};
  const SamplingPenalties penalties{1.3F, 0.7F, 0.4F};
  std::vector<SamplingPolicy> policies{SamplingPolicy{1, 0.0F, 1.0F, false, false, penalties},
                                       SamplingPolicy{32, 0.8F, 0.95F, false, false, penalties}};
  for (uint32_t row = 0; row < batch.rows; ++row)
    fillRow(batch.row(row), vocabulary, random);
  // Rows 3 and 5 hold the token of row 1, on two branches; row 6 that of row 5 below it.
  for (uint32_t lane = 0; lane < 2; ++lane) {
    uint32_t *inputs = batch.inputTokens() + lane * kRows;
    const std::vector<uint32_t> best = referenceBest(batch.row(lane * kRows), vocabulary, 8);
    const std::array<uint32_t, kRows> tokens{7, best[0], close, best[1], best[2], best[0], best[0], best[3]};
    std::copy(tokens.begin(), tokens.end(), inputs);
  }
  const std::vector<float> original(batch.logits(), batch.logits() + uint64_t{batch.rows} * vocabulary);
  batch.poison();
  runVerify(backend, sampling, policies, batch, kStopTokens, {table, tableRows});
  for (uint32_t lane = 0; lane < 2; ++lane) {
    const uint32_t *inputs = batch.inputTokens() + lane * kRows;
    const std::span<uint32_t> words = tableRow(table, vocabulary, tableRows[lane]);
    for (uint32_t row = 0; row < kRows; ++row)
      for (uint32_t token = 0; token < vocabulary; ++token) {
        uint32_t count = words[token] & SPLASH_PENALTY_COUNT_MASK;
        for (uint32_t path = ancestors[row] & ~1U; path; path &= path - 1)
          count += inputs[std::countr_zero(path)] == token ? 1U : 0U;
        const uint64_t at = (uint64_t{lane} * kRows + row) * vocabulary + token;
        require(penaltyMatches(batch.logits()[at], original[at], count, (words[token] & SPLASH_PENALTY_PROMPT_BIT) != 0,
                               penalties),
                "tree row " + std::to_string(row) + " counted other draft tokens than its path's");
      }
  }

  // Rows 3 and 4 take end[0] at depth 2; row 2's subtree, whose thinking ended, keeps its own selections.
  for (SamplingPolicy &policy : policies)
    policy.thinkingCutoff = ThinkingCutoff{2, end, alsoEnds};
  std::copy(original.begin(), original.end(), batch.logits());
  batch.poison();
  runVerify(backend, sampling, policies, batch, kStopTokens, {table, tableRows});
  const std::vector<uint32_t> selected(batch.outputTokens(), batch.outputTokens() + batch.rows);
  for (uint32_t lane = 0; lane < 2; ++lane)
    for (const uint32_t row : {3U, 4U})
      require(selected[lane * kRows + row] == end[0], "a row of the cut's depth did not take the end");
  std::copy(original.begin(), original.end(), batch.logits());
  batch.poison();
  CommandGraph uncut;
  for (SamplingPolicy &policy : policies)
    policy.thinkingCutoff.reset();
  sampling.addVerify(uncut, policies, batch.buffers, layOut(batch.buffers, blocks(2)), kStopTokens, {table, tableRows});
  static_cast<void>(backend.submitCommandAsync(uncut.dispatches()).wait());
  for (uint32_t lane = 0; lane < 2; ++lane)
    for (const uint32_t row : {0U, 1U, 2U, 5U, 6U, 7U})
      require(selected[lane * kRows + row] == batch.outputTokens()[lane * kRows + row],
              "a row above the cut's depth or below a closed path took the end");

  // Each path cuts at its own first row whose mask admits the end: below row 1 at rows 3 and 4, and at row 2 itself,
  // which here holds no close.
  uint32_t *masks = batch.masks();
  const uint32_t words = batch.maskWords();
  std::fill_n(masks, uint64_t{2} * kMaskRows * words, ~0U);
  for (uint32_t lane = 0; lane < 2; ++lane) {
    // Verify row r reads mask row r + 1.
    masks[(uint64_t{lane} * kMaskRows + 2) * words + end[0] / 32] &= ~(1U << end[0] % 32);
    batch.inputTokens()[lane * kRows + 2] = 11;
  }
  const auto select = [&] {
    std::copy(original.begin(), original.end(), batch.logits());
    batch.poison();
    runVerify(backend, sampling, policies, batch, kStopTokens, {table, tableRows});
    return std::vector<uint32_t>(batch.outputTokens(), batch.outputTokens() + batch.rows);
  };
  for (SamplingPolicy &policy : policies)
    policy.constrained = true;
  const std::vector<uint32_t> own = select();
  for (SamplingPolicy &policy : policies)
    policy.thinkingCutoff = ThinkingCutoff{1, end, alsoEnds, true};
  const std::vector<uint32_t> waited = select();
  // -1 for the row's own selection.
  constexpr std::array<int, 8> takes{-1, -1, 0, 0, 0, 1, -1, -1};
  for (uint32_t lane = 0; lane < 2; ++lane)
    for (uint32_t row = 0; row < takes.size(); ++row)
      require(waited[lane * kRows + row] == (takes[row] < 0 ? own[lane * kRows + row] : end[takes[row]]),
              "tree row " + std::to_string(row) + "'s waiting end did not start on its own path");
}

// A chi-square within five standard deviations over the outcomes expected five times or more, the others pooled.
void requireDistribution(const std::vector<uint32_t> &counts, const std::vector<double> &probabilities,
                         const std::string &label) {
  const double total = std::accumulate(counts.begin(), counts.end(), 0.0);
  double chi = 0.0, pooledSeen = 0.0, pooledExpected = 0.0;
  uint32_t bins = 0;
  for (uint32_t outcome = 0; outcome < counts.size(); ++outcome) {
    const double want = probabilities[outcome] * total;
    require(probabilities[outcome] > 0.0 || counts[outcome] == 0,
            label + ": drew outcome " + std::to_string(outcome) + ", which the target never draws");
    if (want < 5.0) {
      pooledSeen += counts[outcome];
      pooledExpected += want;
      continue;
    }
    chi += (counts[outcome] - want) * (counts[outcome] - want) / want;
    ++bins;
  }
  if (pooledExpected >= 5.0) {
    chi += (pooledSeen - pooledExpected) * (pooledSeen - pooledExpected) / pooledExpected;
    ++bins;
  }
  const double freedom = bins - 1.0;
  require(bins >= 2 && chi < freedom + 5.0 * std::sqrt(2.0 * freedom),
          label + ": chi-square " + std::to_string(chi) + " over " + std::to_string(freedom) + " degrees of freedom");
}

// Exercises parallel gather fast paths (rank and bitonic sort) and every fallback path against the CPU reference.
void parallelGatherSampling(MetalBackend &backend) {
  constexpr uint32_t vocabulary = 248320;
  Sampling sampling(vocabulary);
  const Batch batch = makeBatch(backend, vocabulary, 1);
  enum class Pattern { Peaked, FlatEntropy, BitonicPureTopP, NegativeTail, HugeTail, TopTiesOverflow };
  struct Case final {
    const char *name;
    Pattern pattern;
    SamplingPolicy policy;
    bool expectFastPath;
  };
  const std::array cases{
      Case{"peaked fast path", Pattern::Peaked, {20, 0.6F, 0.95F, false, false, {}, 0.02F}, true},
      Case{"flat entropy fast path", Pattern::FlatEntropy, {20, 0.6F, 0.95F, false, false, {}, 0.02F}, true},
      Case{"pure top-p bitonic fast path", Pattern::BitonicPureTopP, {0, 0.6F, 0.95F, false}, true},
      Case{"no min-p fast path", Pattern::Peaked, {20, 0.6F, 0.95F, false}, true},
      Case{"negative tail fallback", Pattern::NegativeTail, {20, 0.6F, 0.95F, false, false, {}, 0.02F}, false},
      Case{"huge tail fallback", Pattern::HugeTail, {20, 0.6F, 0.95F, false, false, {}, 0.02F}, false},
      Case{"top-k > 1024 fallback", Pattern::Peaked, {1500, 0.6F, 0.95F, false}, false},
      Case{"pure temperature fallback", Pattern::Peaked, {0, 0.8F, 1.0F, false}, false},
      Case{"top ties > 1024 fallback", Pattern::TopTiesOverflow, {20, 0.6F, 0.95F, false, false, {}, 0.02F}, false},
  };
  Random random(0x706172616CULL);
  for (Case c : cases) {
    for (uint32_t row = 0; row < kRows; ++row) {
      float *logits = batch.row(row);
      if (c.pattern == Pattern::Peaked || c.pattern == Pattern::BitonicPureTopP) {
        for (uint32_t token = 0; token < vocabulary; ++token)
          logits[token] = -4.0F + 2.5F * random.unit();
        const float peak = 16.0F + 2.0F * random.unit();
        const uint32_t spikes = c.pattern == Pattern::BitonicPureTopP ? 220U : 48U;
        const float step = c.pattern == Pattern::BitonicPureTopP ? 0.015F : 0.03F;
        for (uint32_t s = 0; s < spikes; ++s)
          logits[3 + (s * 997U + row * 17U) % (vocabulary - 3)] = peak - step * float(s);
      } else if (c.pattern == Pattern::FlatEntropy) {
        for (uint32_t token = 0; token < vocabulary; ++token)
          logits[token] = 10.0F + 1.8F * random.unit();
        for (uint32_t s = 0; s < 32; ++s)
          logits[3 + (s * 1009U + row * 31U) % (vocabulary - 3)] = 14.2F - 0.07F * float(s);
      } else if (c.pattern == Pattern::NegativeTail) {
        for (uint32_t token = 0; token < vocabulary; ++token)
          logits[token] = -64.0F + 3.0F * random.unit();
        for (uint32_t s = 0; s < 24; ++s)
          logits[3 + s * 37U] = -52.0F - 0.1F * float(s);
      } else if (c.pattern == Pattern::HugeTail) {
        for (uint32_t token = 0; token < vocabulary; ++token)
          logits[token] = 500.0F + 3.0F * random.unit();
        for (uint32_t s = 0; s < 24; ++s)
          logits[3 + s * 37U] = 516.0F - 0.1F * float(s);
      } else {
        for (uint32_t token = 0; token < vocabulary; ++token)
          logits[token] = -5.0F + random.unit();
        for (uint32_t s = 0; s < 1500; ++s)
          logits[3 + s * 53U] = 9.0F;
      }
    }
    drawNoise({&c.policy, 1}, random);
    batch.poison();
    runVerify(backend, sampling, {&c.policy, 1}, batch, kStopTokens);
    const std::vector<uint32_t> firstTokens(batch.outputTokens(), batch.outputTokens() + kRows);
    const std::vector<TargetVocabularyRow> firstRecords(&batch.record(0), &batch.record(0) + kRows);
    const auto *scratch = static_cast<const TargetSamplingRowScratch *>(batch.buffers.partialMasses.contents());
    for (uint32_t row = 0; row < kRows; ++row) {
      const bool tookFast = scratch[row].state.fallback == 0U &&
                            scratch[row].state.direct_token != SPLASH_SAMPLE_FALLBACK_TOKEN;
      require(tookFast == c.expectFastPath,
              std::string(c.name) + " row " + std::to_string(row) + ": unexpected fast/fallback path");
      if (c.pattern == Pattern::BitonicPureTopP)
        require(scratch[row].gathered_count > 64U,
                std::string(c.name) + " row " + std::to_string(row) + ": expected bitonic gather > 64");
      const Distribution target = referenceDistribution(batch.row(row), vocabulary, c.policy);
      requireSampledRow(batch, row, c.policy.noise, target,
                        std::string(c.name) + " row " + std::to_string(row));
    }
    // Repeat on a fresh poison to confirm bit-identical determinism.
    batch.poison();
    runVerify(backend, sampling, {&c.policy, 1}, batch, kStopTokens);
    require(std::memcmp(firstTokens.data(), batch.outputTokens(), firstTokens.size() * sizeof(uint32_t)) == 0 &&
                std::memcmp(firstRecords.data(), &batch.record(0),
                            firstRecords.size() * sizeof(TargetVocabularyRow)) == 0,
            std::string(c.name) + ": repeated run differed");
  }
}

// Of one row, draws over seeds and positions follow its distribution, and so do pairs of neighbours, which are
// independent.
void drawsFollowTheTarget(MetalBackend &backend) {
  constexpr uint32_t vocabulary = 1003, kRuns = 200, kDraws = kRuns * kLanes * kRows;
  Sampling sampling(vocabulary);
  const Batch batch = makeBatch(backend, vocabulary, kLanes);
  Random random(0x64726177);
  for (const auto &[shape, policy] : {std::pair{Shape::Flat, SamplingPolicy{0, 1.0F}},
                                      std::pair{Shape::Graded, SamplingPolicy{0, 1.5F, 0.9F}},
                                      std::pair{Shape::Peaked, SamplingPolicy{20, 1.0F, 0.95F}},
                                      std::pair{Shape::Peaked, SamplingPolicy{0, 2.0F, 1.0F, false, false, {}, 0.1F}}}) {
    std::vector<float> row(vocabulary);
    fillShaped(row.data(), vocabulary, shape, random);
    const Distribution target = referenceDistribution(row.data(), vocabulary, policy);
    require(target.ambiguousMass == 0.0, "the test's row is ambiguous");
    for (uint32_t index = 0; index < batch.rows; ++index)
      std::copy(row.begin(), row.end(), batch.row(index));
    std::vector<uint32_t> draws;
    for (uint32_t run = 0; run < kRuns; ++run) {
      std::vector<SamplingPolicy> policies(kLanes, policy);
      for (uint32_t lane = 0; lane < kLanes; ++lane)
        policies[lane].noise = samplingNoise(run * kLanes + lane, 100);
      batch.poison();
      runVerify(backend, sampling, policies, batch, kStopTokens);
      draws.insert(draws.end(), batch.outputTokens(), batch.outputTokens() + batch.rows);
    }
    const std::string label = "draws at temperature " + std::to_string(policy.temperature);
    std::vector<uint32_t> counts(vocabulary);
    for (const uint32_t token : draws) {
      require(token < vocabulary, label + ": a row drew no token");
      ++counts[token];
    }
    requireDistribution(counts, target.probabilities, label);
    // The pairs of the eight likeliest tokens, the others as one.
    constexpr uint32_t kClasses = 9;
    std::array<double, kClasses> classes{};
    const auto classOf = [&](uint32_t token) {
      const auto end = target.order.begin() + std::min<size_t>(kClasses - 1, target.order.size());
      return static_cast<uint32_t>(std::min<ptrdiff_t>(std::find(target.order.begin(), end, token) - target.order.begin(),
                                                       kClasses - 1));
    };
    for (uint32_t token = 0; token < vocabulary; ++token)
      classes[classOf(token)] += target.probabilities[token];
    std::vector<double> pairs;
    for (const double first : classes)
      for (const double second : classes)
        pairs.push_back(first * second);
    for (const auto &[apart, name] : {std::pair{1U, "positions"}, std::pair{kRows, "seeds"}}) {
      std::vector<uint32_t> seen(pairs.size());
      // Each draw is in one pair.
      for (uint32_t draw = 0; draw + apart < kDraws; ++draw)
        if (draw / apart % 2 == 0)
          ++seen[classOf(draws[draw]) * kClasses + classOf(draws[draw + apart])];
      requireDistribution(seen, pairs, label + ", pairs of " + name);
    }
  }
}

// Speculative cycles, end to end on the device, retain what a sequential decode of the same noise draws, and those
// tokens follow the target. The draft favors unlikely tokens, so that cycles stop at the anchor and past it.
void cyclesFollowTheTarget(MetalBackend &backend, const SamplingPolicy &policy, float floor) {
  constexpr uint32_t vocabulary = 1003, kRuns = 400, kTreeRows = 3, kRank = SPLASH_DRAFT_SELECTOR_RANK;
  Sampling sampling(vocabulary);
  const DraftSelector selector(vocabulary);
  const Batch batch = makeBatch(backend, vocabulary, kLanes);
  Random random(0x63796373);
  // One row after each token the anchor may select and one below them all.
  std::vector<float> anchor(vocabulary), leaf(vocabulary);
  fillRow(anchor.data(), vocabulary, random);
  fillRow(leaf.data(), vocabulary, random);
  const Distribution root = referenceDistribution(anchor.data(), vocabulary, policy);
  std::map<uint32_t, std::pair<std::vector<float>, Distribution>> after;
  for (const uint32_t token : root.order) {
    std::vector<float> logits(vocabulary);
    fillRow(logits.data(), vocabulary, random);
    Distribution target = referenceDistribution(logits.data(), vocabulary, policy);
    require(root.ambiguousMass == 0.0 && target.ambiguousMass == 0.0, "the test's targets are ambiguous");
    after.emplace(token, std::pair{std::move(logits), std::move(target)});
  }
  // Six likely tokens and noise at each of two positions.
  const auto workspace = DraftSelector::workspace(kLanes * kPositions);
  DraftSelectorBuffers trees{};
  trees.logits = allocate(backend, uint64_t{kLanes} * kPositions * vocabulary * sizeof(float));
  trees.partialIds = allocate(backend, workspace.partialIdsBytes);
  trees.partialValues = allocate(backend, workspace.partialValuesBytes);
  trees.candidates = allocate(backend, workspace.candidatesBytes);
  trees.unary = allocate(backend, workspace.unaryBytes);
  trees.selectorHidden = allocate(backend, uint64_t{kLanes} * kPositions * kRank * 2);
  trees.chainTokens = allocate(backend, uint64_t{kLanes} * SPLASH_TREE_CHAIN_TOKENS * sizeof(uint32_t));
  trees.chainRates =
      allocate(backend, uint64_t{kLanes} * SPLASH_TREE_CHAIN_TOKENS * SPLASH_TREE_AGREEMENTS * sizeof(float));
  trees.treeTokens = allocate(backend, uint64_t{kLanes} * kBlock * sizeof(uint32_t));
  trees.trees = allocate(backend, uint64_t{kLanes} * kBlock * sizeof(TreeRow));
  trees.treeScores = allocate(backend, uint64_t{kLanes} * kBlock * 2 * sizeof(float));
  trees.treeSizes = allocate(backend, uint64_t{kLanes} * sizeof(uint32_t));
  trees.treeCaps = allocate(backend, uint64_t{kLanes} * kBlock * sizeof(float));
  trees.inputTokens = batch.buffers.inputTokens;
  trees.treeRows = batch.buffers.treeRows;
  trees.laneRows = batch.buffers.laneRows;
  const DraftCodebooks codebooks{allocate(backend, uint64_t{vocabulary} * kRank * 2),
                                 allocate(backend, uint64_t{vocabulary} * kRank * 2)};
  auto *draft = static_cast<float *>(trees.logits.contents());
  const std::vector<uint32_t> likely = referenceBest(anchor.data(), vocabulary, 6),
                              next = referenceBest(after.begin()->second.first.data(), vocabulary, 6);
  for (uint32_t row = 0; row < kLanes * kPositions; ++row) {
    float *logits = draft + uint64_t{row} * vocabulary;
    for (uint32_t token = 0; token < vocabulary; ++token)
      logits[token] = -8.0F + 0.5F * float((token * 7919 + row % kPositions) % 101) / 101.0F;
    for (uint32_t i = 0; i < 6; ++i)
      logits[(row % kPositions ? next : likely)[i]] = std::log(1.0F + float(i));
  }
  const StepRows step{kLanes, kLanes * kTreeRows, kNarrowLaneRows};
  std::array<uint32_t, kLanes> limits;
  limits.fill(2);
  const AcceptanceBuffers acceptance = acceptanceBuffers(backend, batch, kLanes);
  const auto *laneRows = static_cast<const LaneRows *>(batch.buffers.laneRows.contents());
  const auto *tree = static_cast<const TreeRow *>(batch.buffers.treeRows.contents());
  std::vector<uint32_t> firsts(vocabulary);
  std::map<uint32_t, std::vector<uint32_t>> seconds;
  uint32_t walked = 0;
  for (uint32_t run = 0; run < kRuns; ++run) {
    std::vector<SamplingPolicy> policies(kLanes, policy);
    std::vector<DraftTreeLane> lanes;
    for (uint32_t lane = 0; lane < kLanes; ++lane) {
      policies[lane].noise = samplingNoise(run * kLanes + lane, 17);
      lanes.push_back({7, kPositions, 0, 3, DraftCalibration{}, policy.temperature, policies[lane].noise});
    }
    CommandGraph layout;
    selector.add(layout, trees, codebooks, DraftLogits::of({}, vocabulary, vocabulary, kLanes), lanes,
                 SPLASH_DRAFT_SAMPLING_MOST_SHARDS);
    DraftSelector::addVerifyRows(layout, trees, step, floor);
    static_cast<void>(backend.submitCommandAsync(layout.dispatches()).wait());
    // A token its target never selects leads nowhere.
    for (uint32_t lane = 0; lane < kLanes; ++lane)
      for (uint32_t row = laneRows[lane].first; row < laneRows[lane].first + laneRows[lane].rows; ++row) {
        const auto found = tree[row].depth == 1 ? after.find(batch.inputTokens()[row]) : after.end();
        const std::vector<float> &logits = tree[row].depth == 0  ? anchor
                                           : found != after.end() ? found->second.first
                                                                  : leaf;
        std::copy(logits.begin(), logits.end(), batch.row(row));
      }
    batch.poison();
    CommandGraph cycle;
    sampling.addVerify(cycle, policies, batch.buffers, step, kStopTokens, {});
    sampling.addAcceptance(cycle, acceptance, step, limits, kStopTokens);
    static_cast<void>(backend.submitCommandAsync(cycle.dispatches()).wait());
    std::vector<std::vector<uint32_t>> kept;
    for (uint32_t lane = 0; lane < kLanes; ++lane) {
      const uint32_t *first = batch.outputTokens() + laneRows[lane].first;
      kept.emplace_back(first, first + static_cast<const uint32_t *>(acceptance.retainedCounts.contents())[lane]);
      walked += kept.back().size() - 1;
    }
    // The sequential decode, its rows laid over the cycle's.
    std::vector<uint32_t> drawn(kLanes);
    for (uint32_t position = 0; position < 2; ++position) {
      for (uint32_t lane = 0; lane < kLanes; ++lane) {
        const std::vector<float> &logits = position ? after.at(drawn[lane]).first : anchor;
        std::copy(logits.begin(), logits.end(), batch.row(lane));
      }
      batch.poison();
      runInitial(backend, sampling, policies, batch, initialRows(kLanes, 0, 1), kStopTokens);
      for (uint32_t lane = 0; lane < kLanes; ++lane) {
        const uint32_t token = batch.outputTokens()[lane];
        require(kept[lane].size() <= position || kept[lane][position] == token,
                "a cycle retained another token than a sequential decode draws");
        if (position)
          ++seconds.try_emplace(drawn[lane], vocabulary).first->second[token];
        else
          ++firsts[token];
        drawn[lane] = token;
        policies[lane].noise = samplingNoise(run * kLanes + lane, 18);
      }
    }
  }
  require(walked > kRuns * kLanes / 10 && walked < kRuns * kLanes * 9 / 10,
          std::to_string(walked) + " of " + std::to_string(kRuns * kLanes) + " cycles retained a second token");
  requireDistribution(firsts, root.probabilities, "the requests' first tokens");
  uint32_t followed = 0;
  for (const auto &[token, counts] : seconds)
    if (std::accumulate(counts.begin(), counts.end(), 0U) >= 300) {
      requireDistribution(counts, after.at(token).second.probabilities,
                          "the requests' tokens after token " + std::to_string(token));
      ++followed;
    }
  require(followed >= 3, "too few first tokens were drawn to check those after them");
}

// Prompt bits only when repetition reads them, counts of every selected token, and no token outside the vocabulary.
void penaltyWords() {
  std::vector<uint32_t> words(8, 0xDEADBEEFU);
  // A prompt of 1, 3, 3, 7, then the generated 3, 5, 5, 0.
  const std::vector<uint32_t> history{1, 3, 3, 7, 3, 5, 5, 0};
  Sampling::rebuildPenaltyWords(words, history, 4, std::nullopt, true);
  constexpr uint32_t kPrompt = SPLASH_PENALTY_PROMPT_BIT;
  require(words == std::vector<uint32_t>{1, kPrompt, 0, kPrompt + 1, 0, 2, 0,
                                         kPrompt},
          "penalty words with prompt bits differ");
  Sampling::rebuildPenaltyWords(words, history, 4, 6, true);
  require(words == std::vector<uint32_t>{1, kPrompt, 0, kPrompt + 1, 0, 2, 1,
                                         kPrompt},
          "penalty words with a pending token differ");
  Sampling::rebuildPenaltyWords(words, history, 4, std::nullopt, false);
  require(words == std::vector<uint32_t>{1, 0, 0, 1, 0, 2, 0, 0},
          "penalty words without prompt bits differ");
  const std::vector<uint32_t> step{5, 6};
  Sampling::countPenaltyTokens(words, step);
  require(words == std::vector<uint32_t>{1, 0, 0, 1, 0, 3, 1, 0},
          "counted penalty words differ");
  const std::vector<uint32_t> before = words;
  const std::vector<uint32_t> outside{2, 8};
  constexpr const char *kOutside = "penalty token is outside the vocabulary";
  rejects([&] { Sampling::countPenaltyTokens(words, outside); }, kOutside,
          "a counted token outside the vocabulary was accepted");
  rejects([&] {
    Sampling::rebuildPenaltyWords(words, outside, 0, std::nullopt, true);
  }, kOutside, "a prompt token outside the vocabulary was accepted");
  rejects([&] {
    Sampling::rebuildPenaltyWords(words, outside, 1, std::nullopt, false);
  }, kOutside, "a generated token outside the vocabulary was accepted");
  rejects([&] { Sampling::rebuildPenaltyWords(words, step, 0, 8, false); },
          kOutside, "a pending token outside the vocabulary was accepted");
  rejects([&] {
    Sampling::rebuildPenaltyWords(words, step, 2, std::nullopt, false);
  }, "request history holds no prompt",
          "a history without a prompt was accepted");
  require(words == before, "a refused token changed the penalty words");
}

// Wherever a request is suspended, the words a resume rebuilds from its history and pending anchor equal those counted
// step by step.
void penaltyLifecycle() {
  constexpr uint32_t vocabulary = 97;
  constexpr uint32_t kStop = 96;
  for (const bool markPrompt : {false, true}) {
    for (const bool constrained : {false, true}) {
      for (uint32_t seed = 0; seed < 8; ++seed) {
        Random random(0x6c696665 + seed * 4 + constrained * 2 + markPrompt);
        std::vector<uint32_t> prompt(40);
        for (uint32_t &token : prompt)
          token = random.next() % (vocabulary - 1);
        // The runtime's words, emitted count and anchor; the engine's history, which resume passes as the new prompt.
        std::vector<uint32_t> words(vocabulary);
        std::vector<uint32_t> history = prompt;
        uint32_t generated = 0;
        std::optional<uint32_t> pending;
        Sampling::rebuildPenaltyWords(words, prompt, 0, std::nullopt,
                                      markPrompt);
        const auto commit = [&](std::span<const uint32_t> tokens) {
          Sampling::countPenaltyTokens(words, tokens);
          pending = tokens.back();
        };
        const auto emit = [&](std::span<const uint32_t> tokens) {
          history.insert(history.end(), tokens.begin(), tokens.end());
          generated += static_cast<uint32_t>(tokens.size());
        };
        const auto resume = [&](const char *stage) {
          std::vector<uint32_t> rebuilt(vocabulary, 0xA5A5A5A5U);
          Sampling::rebuildPenaltyWords(rebuilt, history, generated, pending,
                                        markPrompt);
          require(rebuilt == words,
                  std::string("resumed penalty words differ ") + stage);
          words = std::move(rebuilt);
        };
        resume("during the prompt");
        if (constrained)
          resume("while the first token waits for its mask");
        const uint32_t first = random.next() % (vocabulary - 1);
        commit({&first, 1});
        resume("with the first token pending");
        for (uint32_t cycle = 0; cycle < 9 && *pending != kStop; ++cycle) {
          const uint32_t retained = 1 + random.next() % kRows;
          std::vector<uint32_t> tokens(retained);
          for (uint32_t &token : tokens)
            token = random.next() % vocabulary;
          // Acceptance cuts the retained tokens after the first stop token.
          const auto stop = std::find(tokens.begin(), tokens.end(), kStop);
          if (stop != tokens.end())
            tokens.erase(stop + 1, tokens.end());
          std::vector<uint32_t> output{*pending};
          output.insert(output.end(), tokens.begin(), tokens.end() - 1);
          emit(output);
          commit(tokens);
          resume("mid-generation");
          resume("during the replay");
        }
        // The terminal anchor was counted when selected.
        emit({&*pending, 1});
        pending.reset();
        resume("after the terminal anchor");
      }
    }
  }
}

} // namespace

int main(int argc, char **argv) {
  std::string stage = "setup";
  try {
    if (argc != 2)
      throw std::invalid_argument("usage: target-sampling METALLIB");
    stage = "penalty words";
    penaltyWords();
    stage = "penalty lifecycle";
    penaltyLifecycle();
    stage = "policies that keep one token";
    onlyTheMostLikelyIsGreedy();
    MetalBackend backend(argv[1]);
    stage = "invalid penalties";
    invalidPenalties(backend);
    stage = "buffer extents";
    bufferExtents(backend);
    stage = "extreme penalties";
    extremes(backend);
    for (const uint32_t samplingMask : {0U, 1U, 2U, 3U}) {
      stage = "speculative exactness, sampling mask " +
              std::to_string(samplingMask);
      speculativeExactness(backend, samplingMask);
    }
    stage = "non-finite rows";
    nonFiniteRowsSelectTheSentinel(backend);
    stage = "argmax slices";
    argmaxSlices(backend);
    stage = "ties";
    ties(backend);
    stage = "min_p cuts";
    minPCuts(backend);
    stage = "speculative acceptance over broad distributions";
    speculativeWholeVocabulary(backend);
    stage = "extreme searches";
    extremeSearches(backend);
    stage = "ranked rows";
    rankedRows(backend);
    stage = "packed lanes of mixed row counts";
    packedLanes(backend);
    stage = "the end of strict thinking";
    strictThinkingEnds(backend);
    stage = "tree selections";
    treeSelections(backend);
    stage = "parallel gather sampling";
    parallelGatherSampling(backend);
    stage = "draws from the target";
    drawsFollowTheTarget(backend);
    for (const auto &[policy, floor] : {std::pair{SamplingPolicy{20, 1.0F, 0.95F}, 0.0F},
                                        std::pair{SamplingPolicy{20, 0.7F, 0.95F}, 0.0F},
                                        std::pair{SamplingPolicy{0, 1.3F, 1.0F, false, false, {}, 0.02F}, 0.2F}}) {
      stage = "speculative cycles at temperature " + std::to_string(policy.temperature);
      cyclesFollowTheTarget(backend, policy, floor);
    }
    for (const uint32_t vocabulary : {1003U, 248320U}) {
      uint32_t changedSelections = 0;
      for (const uint32_t lanes : checkedLanes(kLanes)) {
        const std::string batch = " B" + std::to_string(lanes) +
                                  ", vocabulary " + std::to_string(vocabulary);
        stage = "mixed penalties" + batch;
        penalties(backend, vocabulary, lanes, false, changedSelections);
        stage = "argmax penalties" + batch;
        penalties(backend, vocabulary, lanes, true, changedSelections);
        stage = "sampled rows" + batch;
        sampledRows(backend, vocabulary, lanes, false);
        stage = "min_p rows" + batch;
        sampledRows(backend, vocabulary, lanes, true);
        stage = "top-1 rows" + batch;
        targetTop1(backend, vocabulary, lanes);
      }
      require(changedSelections > 0,
              "the penalties changed no greedy selection");
      stage = "excluded stop tokens, vocabulary " + std::to_string(vocabulary);
      excludedStopTokens(backend, vocabulary);
      stage = "excluded tokens, vocabulary " + std::to_string(vocabulary);
      excludedTokens(backend, vocabulary);
      stage = "excluded tokens after headers, vocabulary " + std::to_string(vocabulary);
      excludedAfterHeaders(backend, vocabulary);
      stage = "thinking cutoffs, vocabulary " + std::to_string(vocabulary);
      thinkingCutoffs(backend, vocabulary);
    }
    for (const uint32_t lanes : checkedLanes(kLanes)) {
      for (const uint64_t mask : laneMasks(lanes)) {
        stage = "mixed verify B" + std::to_string(lanes) + ", sampling mask " +
                std::to_string(mask);
        mixedVerify(backend, lanes, mask);
      }
    }
    std::cout << "target_sampling_metal_test: PASS\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "target_sampling_metal_test: FAIL (" << stage
              << "): " << error.what() << '\n';
    return 1;
  }
}
