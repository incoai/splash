#include "ops/Sampling.hpp"

#include "metal/abi/Gguf.h"
#include "metal/abi/Sampling.h"
#include "ops/BufferExtent.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>

namespace splash::ops {
namespace {

constexpr uint32_t kMaximumLanes = SPLASH_MAXIMUM_BATCH_WIDTH;
constexpr uint32_t kTargetShards = SPLASH_TARGET_SAMPLING_SHARDS;
constexpr uint32_t kVocabularyThreads = SPLASH_TARGET_VOCABULARY_THREADS;

// A topK of 0 or past the vocabulary keeps every token.
uint32_t effectiveTopK(const SamplingPolicy &policy,
                       uint32_t vocabulary) noexcept {
  return policy.topK && policy.topK < vocabulary ? policy.topK : vocabulary;
}
constexpr uint32_t kPenaltyThreads = 256;

void requireVocabulary(std::span<const uint32_t> tokens, size_t vocabulary) {
  if (std::any_of(tokens.begin(), tokens.end(),
                  [&](uint32_t token) { return token >= vocabulary; }))
    throw std::invalid_argument("penalty token is outside the vocabulary");
}

struct ThinkingCutoffs final {
  ThinkingCutoffParams params{};
  std::array<uint32_t, kMaximumLanes * SPLASH_TARGET_VERIFY_ROWS> tokens{};
  bool cuts = false;
};

ThinkingCutoffs thinkingCutoffs(std::span<const SamplingPolicy> policies, uint32_t vocabulary, uint32_t laneCap,
                                uint32_t maskRow) {
  ThinkingCutoffs cutoffs;
  ThinkingCutoffParams &params = cutoffs.params;
  params.vocabulary = vocabulary;
  params.mask_words = (vocabulary + 31) / 32;
  params.mask_row = maskRow;
  for (uint32_t lane = 0; lane < policies.size(); ++lane) {
    const SamplingPolicy &policy = policies[lane];
    const std::optional<ThinkingCutoff> &cutoff = policy.thinkingCutoff;
    params.row[lane] = cutoff ? cutoff->row : laneCap;
    if (params.row[lane] >= laneCap)
      continue;
    if (cutoff->end.empty())
      throw std::invalid_argument("a thinking cutoff has no end");
    if (cutoff->waitsForMask) {
      if (!policy.constrained)
        throw std::invalid_argument("an unconstrained lane's thinking end waits for a mask");
      if (cutoff->end.front() >= vocabulary)
        throw std::invalid_argument("a thinking end that waits for a mask starts outside the vocabulary");
      params.waits[lane] = 1;
    }
    params.count[lane] = static_cast<uint32_t>(std::min<size_t>(cutoff->end.size(), laneCap - cutoff->row));
    std::copy_n(cutoff->end.begin(), params.count[lane], &cutoffs.tokens[lane * SPLASH_TARGET_VERIFY_ROWS]);
    params.close[lane] = cutoff->end.back();
    params.also_ends[lane] = cutoff->alsoEnds;
    cutoffs.cuts = true;
  }
  return cutoffs;
}

// Bit 0 stands for the empty start, with which every context ends.
ExcludedTokenParams excludedTokens(std::span<const SamplingPolicy> policies, uint32_t vocabulary) {
  ExcludedTokenParams params{};
  params.vocabulary = vocabulary;
  for (uint32_t lane = 0; lane < policies.size(); ++lane) {
    const SamplingPolicy &policy = policies[lane];
    if (policy.excludedAfter.size() > SPLASH_EXCLUSION_CONTEXT_TOKENS)
      throw std::invalid_argument("an excluded token follows more tokens than its limit");
    params.token[lane] = policy.excludedToken;
    params.length[lane] = static_cast<uint32_t>(policy.excludedAfter.size());
    params.read[lane] = policy.excludedAfterRead | 1U;
    std::ranges::copy(policy.excludedAfter, params.after[lane]);
  }
  return params;
}

} // namespace

SamplingWorkspace Sampling::workspace(uint32_t rows) {
  if (!rows)
    throw std::invalid_argument("invalid sampling workspace row count");
  const uint64_t shards = uint64_t{rows} * kTargetShards;
  return {shards * sizeof(float),
          shards * sizeof(uint32_t),
          uint64_t{rows} * sizeof(TargetSamplingRowScratch),
          uint64_t{rows} * sizeof(TargetVocabularyRow)};
}

uint32_t Sampling::ranks(std::span<const SamplingPolicy> policies) noexcept {
  uint32_t most = 0;
  for (const SamplingPolicy &policy : policies) {
    if (policy.constrained || policy.penalties.active() || (policy.samples() && !policy.topK)) return 0;
    // Tokens the lane excludes may take the ranks above those it selects from.
    const uint64_t ranks = uint64_t{policy.samples() ? policy.topK : 1} +
                           (policy.excludesStopTokens ? SPLASH_STOP_TOKENS : 0) + (policy.excludedToken != SPLASH_NO_TOKEN);
    if (ranks > GGUF_RANKED_TOKENS) return 0;
    most = std::max(most, static_cast<uint32_t>(ranks));
  }
  return most;
}

void Sampling::rebuildPenaltyWords(std::span<uint32_t> words,
                                   std::span<const uint32_t> history,
                                   uint64_t generatedTokens,
                                   std::optional<uint32_t> pendingToken,
                                   bool markPrompt) {
  if (history.size() <= generatedTokens)
    throw std::logic_error("request history holds no prompt");
  const std::span<const uint32_t> prompt =
      history.first(history.size() - generatedTokens);
  requireVocabulary(history, words.size());
  if (pendingToken)
    requireVocabulary({&*pendingToken, 1}, words.size());
  std::fill(words.begin(), words.end(), 0U);
  if (markPrompt) {
    for (const uint32_t token : prompt)
      words[token] |= SPLASH_PENALTY_PROMPT_BIT;
  }
  for (const uint32_t token : history.subspan(prompt.size()))
    ++words[token];
  if (pendingToken)
    ++words[*pendingToken];
}

// Counts stay far below the prompt bit: a request selects at most one token per position of its context.
void Sampling::countPenaltyTokens(std::span<uint32_t> words,
                                  std::span<const uint32_t> selected) {
  requireVocabulary(selected, words.size());
  for (const uint32_t token : selected)
    ++words[token];
}

Sampling::Sampling(uint32_t vocabulary)
    : vocabulary_(vocabulary), maskWords_((vocabulary + 31) / 32) {
  if (!vocabulary)
    throw std::invalid_argument("invalid sampling geometry");
}

SamplingPenaltyParams Sampling::penaltyParams(std::span<const SamplingPolicy> policies,
                                              const SamplingBuffers &buffers, const PenaltyTable &table,
                                              const TargetRows &rows) const {
  SamplingPenaltyParams params{};
  params.vocabulary = vocabulary_;
  const uint64_t rowBytes = uint64_t{vocabulary_} * sizeof(uint32_t);
  for (uint32_t lane = 0; lane < policies.size(); ++lane) {
    const SamplingPenalties &penalties = policies[lane].penalties;
    if (!penalties.active())
      continue;
    // The kernel indexes the whole table by this row.
    if (lane >= table.rows.size())
      throw std::invalid_argument("penalized lane has no penalty table row");
    requireBytes(table.words, (uint64_t{table.rows[lane]} + 1) * rowBytes, "penalty table");
    const uint32_t entry = params.entries++;
    params.lane[entry] = lane;
    params.table_row[entry] = table.rows[lane];
    params.repetition[entry] = penalties.repetition;
    // 1 / 2^-149 overflows; the saturated inverse keeps the product finite.
    params.repetition_inverse[entry] = std::min(
        1.0F / penalties.repetition, std::numeric_limits<float>::max());
    params.presence[entry] = penalties.presence;
    params.frequency[entry] = penalties.frequency;
  }
  if (params.entries) {
    requireBytes(buffers.treeRows, rows.end * sizeof(TreeRow), "verify tree row");
    if (rows.laneCap > 1)
      requireBytes(buffers.inputTokens, rows.end * sizeof(uint32_t), "verify input token");
  }
  return params;
}

void Sampling::addPenalties(metal::CommandGraph &graph, const SamplingBuffers &buffers, const PenaltyTable &table,
                            const SamplingPenaltyParams &params) const {
  if (!params.entries)
    return;
  graph.add("decode_sample_penalize",
            {buffers.logits, table.words, buffers.inputTokens, buffers.treeRows, buffers.laneRows},
            params, {(vocabulary_ + kPenaltyThreads - 1) / kPenaltyThreads, params.entries, 1},
            {kPenaltyThreads, 1, 1});
}

void Sampling::addInitial(metal::CommandGraph &graph,
                          std::span<const SamplingPolicy> policies,
                          SamplingBuffers buffers, std::span<const uint32_t> rows,
                          const StopTokens &stopTokens,
                          const PenaltyTable &penalties) const {
  if (policies.empty() || policies.size() > kMaximumLanes || rows.size() != policies.size())
    throw std::invalid_argument("invalid sampling batch width");
  const uint32_t lanes = static_cast<uint32_t>(rows.size());
  SampleFirstRowsParams first{};
  uint64_t end = 0;
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    first.row[lane] = rows[lane];
    end = std::max(end, uint64_t{rows[lane]} + 1);
  }
  const TargetRows selected{end, 1, 0};
  const TargetSamplingParams params = selection(policies, buffers, selected, stopTokens);
  const SamplingPenaltyParams penalized = penaltyParams(policies, buffers, penalties, selected);
  requireBytes(buffers.treeRows, end * sizeof(TreeRow), "verify tree row");
  graph.add("decode_sample_first_rows", {buffers.laneRows, buffers.treeRows}, first, {lanes, 1, 1}, {1, 1, 1});
  addPenalties(graph, buffers, penalties, penalized);
  addSelection(graph, params, policies, buffers, selected);
}

void Sampling::addVerify(metal::CommandGraph &graph,
                         std::span<const SamplingPolicy> policies,
                         SamplingBuffers buffers, const StepRows &step,
                         const StopTokens &stopTokens,
                         const PenaltyTable &penalties) const {
  requireStepRows(step);
  if (policies.size() != step.lanes)
    throw std::invalid_argument("invalid sampling batch width");
  // Verify row r of a lane reads mask row r + 1.
  const TargetRows selected{step.rows, step.laneCap, 1};
  const TargetSamplingParams params = selection(policies, buffers, selected, stopTokens);
  addPenalties(graph, buffers, penalties, penaltyParams(policies, buffers, penalties, selected));
  addSelection(graph, params, policies, buffers, selected);
}

TargetSamplingParams Sampling::selection(std::span<const SamplingPolicy> policies,
                                         const SamplingBuffers &buffers, const TargetRows &rows,
                                         const StopTokens &stopTokens) const {
  TargetSamplingParams params{};
  params.vocabulary = vocabulary_;
  params.mask_words = maskWords_;
  params.mask_row = rows.maskRow;
  params.ranked = buffers.ranks ? 1 : 0;
  std::ranges::copy(stopTokens.ids, params.stop_tokens);
  // The rows the kernels reach in each buffer, up to the last.
  const uint32_t lanes = static_cast<uint32_t>(policies.size());
  bool sampled = false;
  uint64_t maskEnd = 0;
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    const SamplingPolicy &policy = policies[lane];
    if (policy.samples()) {
      params.top_k[lane] = effectiveTopK(policy, vocabulary_);
      params.temperature[lane] = policy.temperature;
      params.top_p[lane] = policy.topP;
      params.min_p[lane] = policy.minP;
      params.noise[lane][0] = static_cast<uint32_t>(policy.noise);
      params.noise[lane][1] = static_cast<uint32_t>(policy.noise >> 32);
      params.flags[lane] |= SPLASH_LANE_SAMPLES;
      sampled = true;
    }
    if (policy.constrained) {
      params.flags[lane] |= SPLASH_LANE_CONSTRAINED;
      const uint64_t maskRows = uint64_t{lane} * (SPLASH_TARGET_VERIFY_ROWS + 1) + rows.maskRow + rows.laneCap;
      maskEnd = maskRows * maskWords_;
    }
    if (policy.excludesStopTokens)
      params.flags[lane] |= SPLASH_LANE_EXCLUDES_STOP;
  }
  const uint64_t end = rows.end;
  const SamplingWorkspace space = workspace(static_cast<uint32_t>(end));
  requireBytes(buffers.logits, end * vocabulary_ * sizeof(float), "sampling logits");
  requireBytes(buffers.constraintMasks, maskEnd * sizeof(uint32_t), "constraint mask");
  requireBytes(buffers.outputTokens, end * sizeof(uint32_t), "sampled token");
  requireBytes(buffers.laneRows, uint64_t{lanes} * sizeof(LaneRows), "sampling lane rows");
  requireBytes(buffers.argmaxValues, space.argmaxValuesBytes, "argmax value");
  requireBytes(buffers.argmaxIndices, space.argmaxIndicesBytes, "argmax index");
  if (params.ranked) {
    if (!ranks(policies)) throw std::invalid_argument("a selection from a ranked head takes the greatest logits alone");
    requireBytes(buffers.ranks, end * sizeof(GgufRankedRow), "ranked row");
  }
  if (sampled) {
    requireBytes(buffers.partialMasses, space.partialMassesBytes, "sampling mass");
    requireBytes(buffers.vocabularyRows, space.vocabularyRowsBytes, "sampling vocabulary row");
    requireBytes(buffers.treeRows, end * sizeof(TreeRow), "verify tree row");
  }
  return params;
}

void Sampling::addSelection(metal::CommandGraph &graph, const TargetSamplingParams &params,
                            std::span<const SamplingPolicy> policies, const SamplingBuffers &buffers,
                            const TargetRows &rows) const {
  const uint32_t lanes = static_cast<uint32_t>(policies.size());
  // An exclusion runs before any kernel selects.
  if (std::ranges::any_of(policies, [](const SamplingPolicy &p) { return p.excludedToken != SPLASH_NO_TOKEN; })) {
    if (rows.laneCap > 1)
      requireBytes(buffers.inputTokens, rows.end * sizeof(uint32_t), "verify input token");
    requireBytes(buffers.treeRows, rows.end * sizeof(TreeRow), "verify tree row");
    graph.add("decode_sample_exclude", {buffers.logits, buffers.laneRows, buffers.inputTokens, buffers.treeRows},
              excludedTokens(policies, vocabulary_), {lanes, 1, 1}, {1, 1, 1});
  }
  // Each kernel runs over every lane; its groups past a lane's rows, and a draw's of a greedy lane, return at once.
  const uint32_t most = rows.laneCap;
  const metal::MetalBuffer &partialMasses = buffers.partialMasses ? buffers.partialMasses : buffers.laneRows;
  if (std::ranges::any_of(policies, &SamplingPolicy::samples)) {
    const metal::MetalBuffer &ranks = buffers.ranks ? buffers.ranks : buffers.laneRows;
    graph.add("decode_sample_mass_sharded",
              {buffers.logits, buffers.constraintMasks, buffers.partialMasses, buffers.laneRows, ranks}, params,
              {most * kTargetShards, lanes, 1});
    graph.add("decode_sample_gather_sharded",
              {buffers.logits, buffers.constraintMasks, buffers.partialMasses, buffers.laneRows, ranks}, params,
              {most * kTargetShards, lanes, 1});
    graph.add("decode_sample_finalize_draw",
              {buffers.logits, buffers.partialMasses, buffers.vocabularyRows, buffers.laneRows, buffers.treeRows,
               ranks},
              params, {most, lanes, 1}, {kVocabularyThreads, 1, 1});
    graph.add("decode_sample_vocabulary_search",
              {buffers.logits, buffers.constraintMasks, buffers.partialMasses, buffers.vocabularyRows,
               buffers.laneRows, ranks},
              params, {most, lanes, 1}, {kVocabularyThreads, 1, 1});
  }
  graph.add("decode_sample_argmax_sharded",
            {buffers.logits, buffers.constraintMasks, buffers.vocabularyRows, buffers.argmaxValues,
             buffers.argmaxIndices, buffers.laneRows, buffers.treeRows, partialMasses},
            params, {most * kTargetShards, lanes, 1});
  graph.add("decode_sample_argmax_reduce",
            {buffers.argmaxValues, buffers.argmaxIndices, buffers.outputTokens, buffers.laneRows}, {most, lanes, 1},
            {32, 1, 1});
  const ThinkingCutoffs cutoffs = thinkingCutoffs(policies, vocabulary_, rows.laneCap, params.mask_row);
  if (!cutoffs.cuts)
    return;
  if (rows.laneCap > 1) {
    requireBytes(buffers.inputTokens, rows.end * sizeof(uint32_t), "verify input token");
    requireBytes(buffers.treeRows, rows.end * sizeof(TreeRow), "verify tree row");
  }
  const uint64_t endBytes = uint64_t{lanes} * SPLASH_TARGET_VERIFY_ROWS * sizeof(uint32_t);
  requireBytes(buffers.cutoffTokens, endBytes, "thinking cutoff token");
  void *ends = buffers.cutoffTokens.contents();
  if (!ends)
    throw std::invalid_argument("thinking cutoff tokens are not visible to the host");
  std::memcpy(ends, cutoffs.tokens.data(), endBytes);
  graph.add("decode_sample_thinking_cutoff",
            {buffers.inputTokens, buffers.constraintMasks, buffers.treeRows, buffers.outputTokens, buffers.laneRows,
             buffers.cutoffTokens},
            cutoffs.params, {lanes, 1, 1}, {1, 1, 1});
}

void Sampling::addAcceptance(metal::CommandGraph &graph, AcceptanceBuffers buffers, const StepRows &step,
                             std::span<const uint32_t> maximumRetained, const StopTokens &stopTokens,
                             std::span<const ThinkingEnds> thinkingEnds) const {
  requireStepRows(step);
  if (maximumRetained.size() != step.lanes || (!thinkingEnds.empty() && thinkingEnds.size() != step.lanes))
    throw std::invalid_argument("invalid DFlash acceptance batch");
  const uint32_t lanes = step.lanes;
  AcceptBatchParams params{};
  std::ranges::copy(stopTokens.ids, params.stop_tokens);
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    if (!maximumRetained[lane] || maximumRetained[lane] > step.laneCap)
      throw std::invalid_argument("invalid DFlash retention limit");
    params.remaining[lane] = maximumRetained[lane];
    const ThinkingEnds ends = thinkingEnds.empty() ? ThinkingEnds{} : thinkingEnds[lane];
    params.thinking_close[lane] = ends.close;
    params.thinking_also_ends[lane] = ends.alsoEnds;
  }
  const uint64_t end = step.rows;
  requireBytes(buffers.inputTokens, end * sizeof(uint32_t), "verify input token");
  requireBytes(buffers.treeRows, end * sizeof(TreeRow), "verify tree row");
  requireBytes(buffers.outputTokens, end * sizeof(uint32_t), "target token");
  requireBytes(buffers.retainedCounts, lanes * sizeof(uint32_t), "retained count");
  requireBytes(buffers.acceptedCounts, lanes * sizeof(uint32_t), "accepted count");
  requireBytes(buffers.retainedRows, lanes * sizeof(uint32_t), "retained rows");
  requireBytes(buffers.laneRows, lanes * sizeof(LaneRows), "lane rows");
  graph.add("decode_accept_tree",
            {buffers.inputTokens, buffers.treeRows, buffers.outputTokens, buffers.retainedCounts,
             buffers.acceptedCounts, buffers.retainedRows, buffers.laneRows},
            params, {lanes, 1, 1}, {1, 1, 1});
}

} // namespace splash::ops
