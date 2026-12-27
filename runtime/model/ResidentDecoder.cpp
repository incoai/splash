#include "model/ResidentDecoder.hpp"

#include "AwakeClock.hpp"
#include "metal/abi/LatentExperts.h"
#include "metal/abi/SparseSelect.h"

#include <algorithm>
#include <array>
#include <bitset>
#include <cmath>
#include <deque>
#include <random>
#include <span>

namespace splash::model {
namespace {

constexpr uint32_t kRows = 4096;
constexpr uint32_t kStreamedRows = 4096;
constexpr uint32_t kEnd = 2, kTools = 5, kCall = 9, kArgs = 32, kThink = 34, kEndThink = 35;
constexpr uint32_t kText = NemoChonk::firstTextToken;
constexpr uint32_t kLookupMatch = 6;
static_assert(RowCosts::kBlockRows == 1 + NemoChonk::maxExternalProposals);
static_assert(RowCosts::kDepths == 1 + NemoChonk::predictionDepth);

uint32_t prefillChunkRows(uint32_t context, bool streamedExperts) noexcept {
  return std::clamp(context, 32u, streamedExperts ? kStreamedRows : kRows);
}

uint32_t prefillGroupChunks(uint32_t context, bool streamedExperts) noexcept {
  if (!streamedExperts) return 1u;
  const uint32_t chunk = prefillChunkRows(context, true);
  return std::max<uint32_t>(
      1u, std::min<uint32_t>(NemoChonk::streamedPrefillGroupChunks, (context + chunk - 1u) / chunk));
}

uint32_t prefillCommandRows(uint32_t context, bool streamedExperts) noexcept {
  const uint32_t chunk = prefillChunkRows(context, streamedExperts);
  const uint32_t groups = prefillGroupChunks(context, streamedExperts);
  return std::max(chunk, std::min<uint32_t>(context, chunk * groups));
}

class Step final : public ModelBatchTicket {
public:
  struct Stage final {
    std::function<metal::CommandTicket(metal::CommandCompletion)> start;
    std::function<void(std::vector<ModelStepResult> &)> complete;
  };

  explicit Step(size_t count, ModelTelemetry &metrics, std::function<void()> completion = {})
      : telemetry(metrics), results(count), wake(std::move(completion)) {}

  void startNextStage() {
    if (stages.empty()) return;
    Stage next = std::move(stages.front());
    stages.pop_front();
    activeComplete = std::move(next.complete);
    auto notifier = stages.empty() ? std::move(wake) : wake;
    command = next.start(std::move(notifier));
  }

  void advance() override {
    while (command && command->ready() && !stages.empty()) {
      extraGpuSeconds += command->wait().gpuSeconds;
      command.reset();
      if (activeComplete) {
        auto fn = std::move(activeComplete);
        activeComplete = {};
        fn(results);
      }
      startNextStage();
    }
  }

  bool ready() const noexcept override { return stages.empty() && (!command || command->ready()); }

  std::vector<ModelStepResult> wait() override {
    while (!stages.empty()) {
      if (command) {
        extraGpuSeconds += command->wait().gpuSeconds;
        command.reset();
      }
      if (activeComplete) {
        auto fn = std::move(activeComplete);
        activeComplete = {};
        fn(results);
      }
      startNextStage();
    }
    const bool hadCommand = hadAnyCommand || command.has_value();
    const double gpu = extraGpuSeconds + (command ? command->wait().gpuSeconds : 0);
    command.reset();
    if (activeComplete) {
      auto fn = std::move(activeComplete);
      activeComplete = {};
      fn(results);
    }
    if (finish) finish(results);
    timing.wallMilliseconds = awakeMilliseconds() - started;
    uint64_t consumed = 0;
    for (const auto &r : results) consumed += r.consumedPromptTokens;
    if (consumed) {
      telemetry.targetPrefillRows += consumed;
      telemetry.totalPrefillGpuSeconds += telemetry.lastPrefillGpuSeconds = gpu;
      telemetry.totalPrefillWallSeconds += telemetry.lastPrefillWallSeconds = timing.wallMilliseconds / 1000;
    } else if (hadCommand) {
      telemetry.totalDecodeGpuSeconds += telemetry.lastDecodeGpuSeconds = gpu;
      telemetry.totalDecodeWallSeconds += telemetry.lastDecodeWallSeconds = timing.wallMilliseconds / 1000;
    }
    return std::move(results);
  }
  CommandSample sample() const noexcept override { return timing; }

  ModelTelemetry &telemetry;
  double started = awakeMilliseconds();
  double extraGpuSeconds = 0;
  bool hadAnyCommand = false;
  CommandSample timing;
  std::vector<ModelStepResult> results;
  std::function<void()> wake;
  std::deque<Stage> stages;
  std::function<void(std::vector<ModelStepResult> &)> activeComplete;
  std::function<void(std::vector<ModelStepResult> &)> finish;
  // Declared last so dropping an unconsumed ticket waits for Metal before
  // releasing stage closures, captured slots, or results.
  std::optional<metal::CommandTicket> command;
};

struct NemoStateSlot final {
  NemoStateSlot(uint64_t size, std::shared_ptr<std::atomic<uint32_t>> counter)
      : bytes(size), live(std::move(counter)) {
    live->fetch_add(1, std::memory_order_relaxed);
  }
  ~NemoStateSlot() { live->fetch_sub(1, std::memory_order_relaxed); }
  NemoStateSlot(const NemoStateSlot &) = delete;
  NemoStateSlot &operator=(const NemoStateSlot &) = delete;

  std::vector<uint8_t> bytes;
  std::shared_ptr<std::atomic<uint32_t>> live;
};

class NemoStateReservation final : public StateReservation {
public:
  explicit NemoStateReservation(std::shared_ptr<NemoStateSlot> s) : slot(std::move(s)) {}
  std::shared_ptr<NemoStateSlot> slot;
};

class NemoCompositeState final : public CompositeState {
public:
  explicit NemoCompositeState(std::shared_ptr<NemoStateSlot> s) : slot(std::move(s)) {}
  [[nodiscard]] uint64_t bytes() const noexcept override { return slot->bytes.size(); }
  [[nodiscard]] uint64_t residentBytes() const noexcept override { return slot->bytes.size(); }
  std::shared_ptr<NemoStateSlot> slot;
};

} // namespace

struct ResidentDecoder::Sequence final {
  explicit Sequence(const ModelRequest &request)
      : sampling(request.sampling), random(sampling.seed), constrained(request.constraint == ConstraintMode::TokenMask),
        ignoreEos(request.flags & RequestIgnoreEndOfSequence),
        tools(std::ranges::find(request.prompt, kTools) != request.prompt.end()),
        thinking(!request.prompt.empty() && request.prompt.back() == kThink),
        scoreTokens(request.scoreTokens.begin(), request.scoreTokens.end()) {
    if (request.thinkingBudget) budget = *request.thinkingBudget;
  }

  SamplingParameters sampling;
  std::mt19937_64 random;
  bool constrained, ignoreEos, tools, thinking;
  std::optional<ThinkingBudget> budget;
  uint32_t prefill = 0, limit = 0, generated = 0;
  DraftAcceptance<NemoChonk::predictionDepth> mtp;
  double dflashAccNum = 3.5;
  double dflashAccDen = 5.0;
  uint32_t draftCooldown = 0;
  LookupIndex lookup;
  std::vector<uint32_t> mask, scoreTokens;
  std::unordered_map<uint32_t, uint32_t> counts;
  std::optional<uint32_t> pendingToken;
  std::optional<uint32_t> lane;

  bool hasPenalties() const {
    return sampling.presencePenalty || sampling.frequencyPenalty || sampling.repetitionPenalty != 1;
  }

  // Only the first draw may open a block. It runs on the host before
  // any draft rows, so the GPU always sees the post-opening mask.
  bool canOpenThinking() const {
    return !generated && !thinking && budget && budget->tokens && budget->start.size() == 1 &&
           budget->start.front() == kThink;
  }

  uint32_t allowMask() const {
    uint32_t m = TEXT_ALLOW_MASKED;
    if (!ignoreEos) m |= TEXT_ALLOW_END;
    if (thinking) m |= TEXT_ALLOW_END_THINK;
    if (tools && !thinking) m |= TEXT_ALLOW_CALL | TEXT_ALLOW_ARGS;
    return m;
  }

  bool budgetNear(uint32_t lookahead = 0) const {
    return thinking && budget && generated + lookahead >= budget->tokens;
  }

  bool stopsThinking(uint32_t token) const {
    return thinking && (token == kEndThink || (budget && (token == budget->end.back() || token == budget->alsoEnds)));
  }

  bool predicts(uint32_t lookahead = NemoChonk::predictionDepth + 1) const {
    if (constrained || limit <= 1) return false;
    if (budgetNear(lookahead)) return false;
    if (!sampling.temperature) return true;
    return !hasPenalties();
  }

  // Past the sparse key limit, each target step also pays for selection.
  bool longContext() const { return prefill + generated > SPARSE_KEYS; }

  // The proposals an external DFlash2 draft makes this cycle; the built-in
  // predictor's depth comes from the cost line (ResidentDecoder::submit).
  uint32_t externalProposals(uint32_t activeLanes, bool streamedExperts) {
    if (limit <= generated) return 0;
    const uint32_t remaining = limit - generated;
    if (!predicts(2u) || activeLanes >= 4) return 0;
    uint32_t maxCap = activeLanes == 1 ? NemoChonk::maxExternalProposals : (activeLanes == 2 ? 3u : 1u);
    maxCap = std::min(maxCap, remaining);
    if (thinking && budget) {
      if (generated + 2 >= budget->tokens) return 0;
      maxCap = std::min(maxCap, budget->tokens - generated - 2);
    }
    if (!maxCap) return 0;
    if (draftCooldown > 0) {
      --draftCooldown;
      if (draftCooldown > 0) return 0;
      // Probe after cooldown so drafting recovers when output becomes predictable.
      dflashAccNum = std::max(dflashAccNum, 0.48 * dflashAccDen);
      return std::min<uint32_t>(2u, maxCap);
    }
    const double p = std::clamp(dflashAccNum / std::max(dflashAccDen, 1e-6), 0.05, 0.95);
    const double singleMs = activeLanes == 1 ? (longContext() ? 18.0 : 14.0) : (activeLanes == 2 ? 21.5 : 29.5);
    const double baseMs = singleMs + (streamedExperts ? 4.3 : 3.8);
    const double rowMs = activeLanes == 1 ? (streamedExperts ? 3.8 : 2.4) : (activeLanes == 2 ? 4.0 : 4.8);
    uint32_t bestK = longContext() ? 1u : 0u;
    double bestRate = longContext() ? 0.0 : (1.0 / singleMs);
    double expected = 1.0, pPow = 1.0;
    for (uint32_t k = 1; k <= maxCap; ++k) {
      pPow *= p;
      expected += pPow;
      const double rate = expected / (baseMs + rowMs * k);
      if (rate > bestRate) {
        bestRate = rate;
        bestK = k;
      }
    }
    if (!bestK) draftCooldown = 6u;
    return bestK;
  }

  bool usesGpuVerifyArgmax(uint32_t lookahead = NemoChonk::predictionDepth + 1) const {
    return !sampling.temperature && !constrained && !hasPenalties() && !budgetNear(lookahead);
  }

  bool usesGpuLogitFilter(uint32_t lookahead = NemoChonk::predictionDepth + 1) const {
    return sampling.temperature > 0.0f && !constrained && !hasPenalties() && !budgetNear(lookahead);
  }

  void accept(uint32_t token, ModelStepResult &result) {
    if (token == kThink && canOpenThinking()) {
      // The cutoff uses output positions, but the opening spends no budget.
      thinking = true;
      if (budget->tokens < limit) ++budget->tokens;
    } else if (stopsThinking(token)) {
      thinking = false;
    }
    if (hasPenalties()) ++counts[token];
    result.outputTokens.push_back(token);
    lookup.append(std::span<const uint32_t>(&token, 1));
    ++generated;
  }

  struct DistEntry {
    uint32_t id;
    double prob;
  };

  bool tokenAllowed(uint32_t id) const {
    if (id < kText && !(id == kEnd && !ignoreEos) && !(id == kEndThink && thinking) &&
        !(id == kThink && canOpenThinking()) && !(tools && !thinking && (id == kCall || id == kArgs)))
      return false;
    return !constrained || (mask[id / 32] & (1u << (id % 32)));
  }

  double adjustedScore(uint32_t id, float raw) const {
    double score = raw;
    if (!std::isfinite(score)) throw std::runtime_error("nonfinite target logits");
    if (!counts.empty()) {
      if (auto it = counts.find(id); it != counts.end()) {
        score = score > 0 ? score / sampling.repetitionPenalty : score * sampling.repetitionPenalty;
        score -= sampling.presencePenalty + it->second * sampling.frequencyPenalty;
      }
    }
    return score;
  }

  // Build normalized sparse target distribution after temperature, topK, minP, topP.
  std::vector<DistEntry> targetDistribution(std::span<const float> logits) const {
    const auto &p = sampling;
    double bestScore = -INFINITY;
    uint32_t bestId = 0;
    for (uint32_t id = 0; id < logits.size(); ++id) {
      if (!tokenAllowed(id)) continue;
      const double score = adjustedScore(id, logits[id]);
      if (score > bestScore) {
        bestScore = score;
        bestId = id;
      }
    }
    if (!std::isfinite(bestScore)) return {};
    const double cutoff = bestScore + p.temperature * std::log(std::max<double>(p.minP, 1e-8));
    std::vector<DistEntry> candidates;
    candidates.reserve(256);
    for (uint32_t id = 0; id < logits.size(); ++id) {
      if (!tokenAllowed(id)) continue;
      const double score = adjustedScore(id, logits[id]);
      if (score >= cutoff) candidates.push_back({id, score});
    }
    if (candidates.empty()) candidates.push_back({bestId, bestScore});
    auto higher = [](DistEntry a, DistEntry b) { return a.prob == b.prob ? a.id < b.id : a.prob > b.prob; };
    if (p.topK && p.topK < candidates.size()) {
      std::partial_sort(candidates.begin(), candidates.begin() + p.topK, candidates.end(), higher);
      candidates.resize(p.topK);
    } else {
      std::sort(candidates.begin(), candidates.end(), higher);
    }
    double total = 0;
    std::vector<DistEntry> dist;
    dist.reserve(candidates.size());
    for (const auto &c : candidates) {
      const double weight = std::exp((c.prob - bestScore) / p.temperature);
      if (weight >= p.minP) {
        total += weight;
        dist.push_back({c.id, weight});
      }
    }
    if (dist.empty()) return {{bestId, 1.0}};
    double kept = 0;
    size_t keepCount = 0;
    const double topCutoff = total * p.topP;
    for (size_t i = 0; i < dist.size(); ++i) {
      kept += dist[i].prob;
      keepCount = i + 1;
      if (kept >= topCutoff) break;
    }
    dist.resize(keepCount);
    const double inv = 1.0 / kept;
    for (auto &e : dist) e.prob *= inv;
    return dist;
  }

  // Fast target distribution using GPU-filtered candidates (falls back to full
  // CPU scan if the candidate buffer overflowed).
  std::vector<DistEntry> targetDistributionFast(const std::optional<NemoFilteredLogits> &filtered,
                                                std::span<const float> fallbackLogits) const {
    if (!filtered || filtered->overflow) return targetDistribution(fallbackLogits);
    if (filtered->nonfinite) throw std::runtime_error("nonfinite target logits");
    const double bestScore = filtered->maxVal;
    if (!std::isfinite(bestScore)) return {};
    const auto &p = sampling;
    std::vector<DistEntry> candidates;
    candidates.reserve(filtered->candidates.size());
    for (const auto &c : filtered->candidates) candidates.push_back({c.id, double(c.score)});
    if (candidates.empty()) return targetDistribution(fallbackLogits);
    auto higher = [](DistEntry a, DistEntry b) { return a.prob == b.prob ? a.id < b.id : a.prob > b.prob; };
    if (p.topK && p.topK < candidates.size()) {
      std::partial_sort(candidates.begin(), candidates.begin() + p.topK, candidates.end(), higher);
      candidates.resize(p.topK);
    } else {
      std::sort(candidates.begin(), candidates.end(), higher);
    }
    double total = 0;
    std::vector<DistEntry> dist;
    dist.reserve(candidates.size());
    for (const auto &c : candidates) {
      const double weight = std::exp((c.prob - bestScore) / p.temperature);
      if (weight >= p.minP) {
        total += weight;
        dist.push_back({c.id, weight});
      }
    }
    if (dist.empty()) return {{candidates.front().id, 1.0}};
    double kept = 0;
    size_t keepCount = 0;
    const double topCutoff = total * p.topP;
    for (size_t i = 0; i < dist.size(); ++i) {
      kept += dist[i].prob;
      keepCount = i + 1;
      if (kept >= topCutoff) break;
    }
    dist.resize(keepCount);
    const double inv = 1.0 / kept;
    for (auto &e : dist) e.prob *= inv;
    return dist;
  }

  std::optional<uint32_t> sampleFast(const std::optional<NemoFilteredLogits> &filtered,
                                     std::span<const float> fallbackLogits) {
    auto dist = targetDistributionFast(filtered, fallbackLogits);
    if (dist.empty()) return std::nullopt;
    return drawFrom(dist);
  }

  uint32_t drawFrom(std::span<const DistEntry> dist) {
    double draw = std::generate_canonical<double, 53>(random);
    double acc = 0;
    for (const auto &e : dist) {
      acc += e.prob;
      if (draw <= acc) return e.id;
    }
    return dist.back().id;
  }

  std::optional<uint32_t> sample(std::span<const float> logits) {
    if (thinking && budget && generated >= budget->tokens) {
      const auto token = budget->end.at(generated - budget->tokens);
      return tokenAllowed(token) ? std::optional{token} : std::nullopt;
    }
    if (!sampling.temperature) {
      double bestScore = -INFINITY;
      uint32_t bestId = 0;
      for (uint32_t id = 0; id < logits.size(); ++id) {
        if (!tokenAllowed(id)) continue;
        const double score = adjustedScore(id, logits[id]);
        if (score > bestScore) {
          bestScore = score;
          bestId = id;
        }
      }
      if (!std::isfinite(bestScore)) return std::nullopt;
      return bestId;
    }
    auto dist = targetDistribution(logits);
    if (dist.empty()) return std::nullopt;
    return drawFrom(dist);
  }

  // Exact lossless speculative rejection sampling against any sparse proposal distribution.
  struct VerifySampledResult {
    bool accepted = false;
    std::optional<uint32_t> token;
  };

  VerifySampledResult verifySparseSampled(std::span<const float> targetLogits,
                                          const std::optional<NemoFilteredLogits> &targetFiltered,
                                          const NemoProposalDist &draft) {
    const auto pDist = targetFiltered ? targetDistributionFast(targetFiltered, targetLogits)
                                      : targetDistribution(targetLogits);
    if (pDist.empty()) return {false, std::nullopt};
    auto qProb = [&](uint32_t id) -> double {
      for (size_t i = 0; i < draft.candidates.size(); ++i)
        if (draft.candidates[i] == id) return std::max<double>(0.0, draft.probs[i]);
      return 0.0;
    };
    double pProp = 0.0;
    for (const auto &e : pDist) {
      if (e.id == draft.token) {
        pProp = e.prob;
        break;
      }
    }
    const double qProp = qProb(draft.token);
    const double u = std::generate_canonical<double, 53>(random);
    if (qProp > 0.0 && u * qProp <= pProp) return {true, draft.token};
    std::vector<DistEntry> residual;
    residual.reserve(pDist.size());
    double rTotal = 0.0;
    for (const auto &e : pDist) {
      const double diff = e.prob - qProb(e.id);
      if (diff > 0.0) {
        rTotal += diff;
        residual.push_back({e.id, diff});
      }
    }
    if (rTotal > 0.0) {
      const double inv = 1.0 / rTotal;
      for (auto &e : residual) e.prob *= inv;
      return {false, drawFrom(residual)};
    }
    return {false, drawFrom(pDist)};
  }

  VerifySampledResult verifyLookupSampled(std::span<const float> targetLogits, uint32_t proposal,
                                   const std::optional<NemoFilteredLogits> &targetFiltered) {
    const auto pDist = targetFiltered ? targetDistributionFast(targetFiltered, targetLogits)
                                      : targetDistribution(targetLogits);
    if (pDist.empty()) return {false, std::nullopt};
    double pProp = 0.0;
    for (const auto &e : pDist) {
      if (e.id == proposal) {
        pProp = e.prob;
        break;
      }
    }
    const double u = std::generate_canonical<double, 53>(random);
    if (u <= pProp) return {true, proposal};
    std::vector<DistEntry> residual;
    residual.reserve(pDist.size());
    double rTotal = 0.0;
    for (const auto &e : pDist) {
      if (e.id == proposal) continue;
      rTotal += e.prob;
      residual.push_back(e);
    }
    if (rTotal > 0.0) {
      const double inv = 1.0 / rTotal;
      for (auto &e : residual) e.prob *= inv;
      return {false, drawFrom(residual)};
    }
    return {false, drawFrom(pDist)};
  }
};

uint64_t ResidentDecoder::requiredBytes(uint32_t context, uint32_t lanes, NemoLayout layout,
                                        uint64_t expertMemoryBytes, bool externalDraft, uint32_t imagePatches) {
  return NemoChonk::requiredBytes(context, lanes, layout, expertMemoryBytes, externalDraft, imagePatches);
}

uint32_t ResidentDecoder::workspaceRows(uint32_t context, uint32_t lanes, bool streamedExperts) noexcept {
  // Decode steps skip the engine's commandRows check, so a short context's
  // prefill chunk would not bound them.
  return std::max(prefillChunkRows(context, streamedExperts), lanes * NemoChonk::maxDecodeRowsPerLane);
}

ResidentDecoder::ResidentDecoder(metal::MetalBackend &backend, const std::filesystem::path &directory, uint32_t context,
                                 uint32_t imagePatches, uint32_t lanes, bool quantizeTrunk,
                                 NemoExpertStreaming expertStreaming,
                                 std::optional<std::filesystem::path> draftDirectory,
                                 metal::AllocationAdmission admit, bool int8Activations)
    : lanes_(lanes),
      commandRows_(prefillCommandRows(context, expertStreaming.memoryBytes != 0)),
      decodeCapacity_(workspaceRows(context, lanes, expertStreaming.memoryBytes != 0)),
      pages_(NemoChonk::poolPageCount(context, lanes)),
      maxCachedStates_(std::max<uint32_t>(8u, lanes * 2u)),
      liveStates_(std::make_shared<std::atomic<uint32_t>>(0)),
      admit_(std::move(admit)),
      model_(backend, directory, context, decodeCapacity_, imagePatches, lanes, quantizeTrunk, expertStreaming,
             std::move(draftDirectory), prefillGroupChunks(context, expertStreaming.memoryBytes != 0), int8Activations),
      rowCosts_(lanes, model_.hasExternalDraft()),
      laneOwner_(lanes) {
  telemetry_.visionArenaBytes = model_.visionArenaBytes();
}

ResidentDecoder::~ResidentDecoder() = default;

uint64_t ResidentDecoder::bytesPerPage(kv::PageForm form) const noexcept {
  return form == kv::PageForm::Full ? model_.kvPageBytes() : 0;
}

metal::AllocationResult ResidentDecoder::allocateExtent(uint32_t extent, kv::PageForm form) {
  if (extent || allocated_ || form != kv::PageForm::Full) throw std::logic_error("invalid target extent");
  if (model_.kvHistoryReleased()) {
    try {
      model_.restoreKvHistory(admit_);
    } catch (const metal::MetalAllocationError &error) {
      return error.failure();
    }
  }
  allocated_ = true;
  return {};
}

void ResidentDecoder::releaseExtent(uint32_t extent) {
  if (extent || !allocated_) throw std::logic_error("invalid target extent");
  model_.releaseKvHistory();
  allocated_ = false;
}

void ResidentDecoder::copyPages(std::span<const kv::PageCopy> copies) {
  if (!allocated_) throw std::logic_error("copy of a released target page");
  for (const auto &copy : copies) model_.copyPage(copy.from, copy.to);
}

void ResidentDecoder::clearPages(std::span<const uint32_t> pages) {
  if (!allocated_) throw std::logic_error("clear of a released target page");
  for (const auto page : pages) model_.clearPage(page);
}

CommandLimits ResidentDecoder::commandLimits() const noexcept {
  return {.commandRows = commandRows_,
          .lanes = lanes_,
          .streamsWeights = model_.streamsExperts(),
          .residentRows = commandRows_};
}

StateAdmission ResidentDecoder::begin(const ModelRequest &request) {
  const auto freeIt = std::ranges::find_if(laneOwner_, [](const auto &owner) { return !owner.has_value(); });
  if (freeIt == laneOwner_.end()) return {.lane = {}, .failure = StateFailure::ConcurrencyLimit};
  sequences_.emplace(request.id, std::make_unique<Sequence>(request));
  return resume(request);
}

void ResidentDecoder::suspend(uint64_t id) {
  auto it = sequences_.find(id);
  if (it == sequences_.end() || !it->second->lane || laneOwner_[*it->second->lane] != id)
    throw std::logic_error("unknown resident sequence");
  const uint32_t lane = *it->second->lane;
  model_.dropImages(lane);
  laneOwner_[lane].reset();
  it->second->lane.reset();
}

StateAdmission ResidentDecoder::resume(const ModelRequest &request) {
  auto &sequence = *sequences_.at(request.id);
  if (sequence.lane) throw std::logic_error("resident sequence already holds a lane");
  const auto freeIt = std::ranges::find_if(laneOwner_, [](const auto &owner) { return !owner.has_value(); });
  if (freeIt == laneOwner_.end()) return {.lane = {}, .failure = StateFailure::ConcurrencyLimit};
  const uint32_t lane = static_cast<uint32_t>(freeIt - laneOwner_.begin());
  sequence.prefill = static_cast<uint32_t>(request.prompt.size());
  sequence.limit = request.maxNewTokens;
  sequence.pendingToken.reset();
  sequence.draftCooldown = 0;
  sequence.dflashAccNum = 3.5;
  sequence.dflashAccDen = 5.0;
  sequence.lookup = LookupIndex();
  sequence.lookup.append(request.prompt);
  // Always keep predictor KV and prevReadout current when a predictor is
  // loaded so cached prefixes can be restored regardless of decoding mode.
  model_.reset(model_.hasPredictor(), lane);
  model_.prepareImages(request, lane);
  laneOwner_[lane] = request.id;
  sequence.lane = lane;
  return {.lane = lane};
}

void ResidentDecoder::end(uint64_t id) {
  if (auto it = sequences_.find(id); it != sequences_.end()) {
    if (it->second->lane) {
      const uint32_t lane = *it->second->lane;
      model_.dropImages(lane);
      laneOwner_[lane].reset();
    }
    sequences_.erase(it);
  }
}

std::unique_ptr<StateRestore> ResidentDecoder::beginRestore(uint64_t id, uint32_t boundary,
                                                            std::shared_ptr<const CompositeState> state, bool,
                                                            std::function<void()>) {
  auto it = sequences_.find(id);
  const auto *nemo = dynamic_cast<const NemoCompositeState *>(state.get());
  if (it == sequences_.end() || !it->second->lane || laneOwner_[*it->second->lane] != id || !nemo ||
      boundary > it->second->lookup.tokens().size())
    throw std::logic_error("invalid resident composite state restore");
  model_.restoreState(*it->second->lane, it->second->lookup.tokens().first(boundary), nemo->slot->bytes,
                      model_.hasPredictor());
  return {};
}

std::shared_ptr<StateReservation> ResidentDecoder::reserveState(uint64_t id, uint32_t,
                                                                metal::AllocationFailure &refusal) {
  auto it = sequences_.find(id);
  if (it == sequences_.end() || !it->second->lane || laneOwner_[*it->second->lane] != id)
    throw std::logic_error("unknown resident sequence");
  if (liveStates_->load(std::memory_order_relaxed) >= maxCachedStates_) {
    refusal = metal::AllocationFailure::EngineBudget;
    return {};
  }
  return std::make_shared<NemoStateReservation>(
      std::make_shared<NemoStateSlot>(model_.snapshotBytes(), liveStates_));
}

std::shared_ptr<const CompositeState> ResidentDecoder::snapshot(uint64_t id) {
  auto it = sequences_.find(id);
  if (it == sequences_.end() || !it->second->lane || laneOwner_[*it->second->lane] != id)
    throw std::logic_error("unknown resident sequence");
  if (liveStates_->load(std::memory_order_relaxed) >= maxCachedStates_) return {};
  auto slot = std::make_shared<NemoStateSlot>(model_.snapshotBytes(), liveStates_);
  model_.captureState(*it->second->lane, slot->bytes);
  return std::make_shared<NemoCompositeState>(std::move(slot));
}

std::optional<std::string> ResidentDecoder::provideMask(uint64_t id, std::span<const uint32_t> words,
                                                        std::span<const uint32_t>) {
  auto it = sequences_.find(id);
  if (it == sequences_.end() || !it->second->lane || !it->second->constrained ||
      words.size() != NemoChonk::vocabulary / 32)
    return "invalid mask for one target row";
  it->second->mask.assign(words.begin(), words.end());
  return {};
}

std::unique_ptr<ModelBatchTicket> ResidentDecoder::submit(const BatchPlan &plan, std::span<const ModelBatchItem> items,
                                                           std::function<void()> completion) {
  if (items.empty() || items.size() > lanes_) throw std::logic_error("invalid resident batch width");
  // One bit a lane: a 32-bit mask wraps at lane 32 on arm64.
  std::bitset<maximumLanes> seenLanes;
  for (const auto &item : items) {
    auto it = sequences_.find(item.requestId);
    if (it == sequences_.end() || !it->second->lane || laneOwner_[*it->second->lane] != item.requestId ||
        *it->second->lane >= maximumLanes || seenLanes.test(*it->second->lane) ||
        item.logicalPosition != model_.length(*it->second->lane))
      throw std::logic_error("unexpected target sequence position");
    seenLanes.set(*it->second->lane);
  }
  auto step = std::make_unique<Step>(items.size(), telemetry_, completion);
  for (size_t i = 0; i < items.size(); ++i) step->results[i].requestId = items[i].requestId;

  if (plan.kind == WorkKind::Prefill) {
    struct StageLane {
      size_t resultIndex;
      uint64_t requestId;
      uint32_t lane;
      std::vector<uint32_t> tokens;
      std::vector<uint32_t> pages;
      bool last;
      std::shared_ptr<NemoStateSlot> captureSlot;
    };
    std::vector<PrefillLane> workLanes;
    workLanes.reserve(items.size());
    std::vector<uint32_t> cursor(items.size(), 0);
    std::vector<size_t> capIdx(items.size(), 0);
    for (size_t i = 0; i < items.size(); ++i) {
      const auto &item = items[i];
      auto &s = *sequences_.at(item.requestId);
      const uint32_t lane = *s.lane;
      step->results[i].consumedPromptTokens = item.tokenCount;
      step->results[i].capturedStates.reserve(item.stateCaptures.size());
      workLanes.push_back({model_.length(lane), item.tokenCount});
    }
    step->timing.work = prefillWork(workLanes);

    for (const auto &item : items) {
      const uint32_t lane = *sequences_.at(item.requestId)->lane;
      const uint32_t images = model_.stagedImages(lane, item.logicalPosition + item.tokenCount);
      for (uint32_t i = 0; i < images; ++i) {
        auto began = std::make_shared<double>(0.0);
        step->stages.push_back(Step::Stage{
            .start =
                [this, lane, began](metal::CommandCompletion stageCompletion) {
                  *began = awakeMilliseconds();
                  return model_.encodeImage(lane, std::move(stageCompletion));
                },
            .complete =
                [this, lane, began, raw = step.get()](std::vector<ModelStepResult> &) {
                  model_.finishImage(lane);
                  ++telemetry_.imageEncodes;
                  raw->timing.imageEncodeMilliseconds += awakeMilliseconds() - *began;
                },
        });
      }
    }

    auto enqueueStage = [&](std::vector<StageLane> lanesInStage, bool finalStage) {
      auto sharedLanes = std::make_shared<std::vector<StageLane>>(std::move(lanesInStage));
      step->stages.push_back(Step::Stage{
          .start =
              [this, sharedLanes](metal::CommandCompletion stageCompletion) {
                std::vector<NemoChonk::LaneSubmit> batch;
                batch.reserve(sharedLanes->size());
                for (const auto &entry : *sharedLanes) {
                  batch.push_back({entry.lane, entry.tokens, entry.last, entry.pages, 0u, {}});
                }
                return model_.submitBatch(batch, std::move(stageCompletion), NemoChonk::Phase::Prefill);
              },
          .complete =
              [this, sharedLanes, finalStage](std::vector<ModelStepResult> &results) {
                for (auto &entry : *sharedLanes) {
                  model_.finishStep(entry.lane);
                  auto &r = results[entry.resultIndex];
                  if (entry.captureSlot) {
                    model_.captureState(entry.lane, entry.captureSlot->bytes);
                    r.capturedStates.push_back(std::make_shared<NemoCompositeState>(std::move(entry.captureSlot)));
                  }
                  if (finalStage && entry.last) {
                    auto &s = *sequences_.at(entry.requestId);
                    if (!s.scoreTokens.empty()) {
                      const auto rowLogits = model_.logits(entry.lane);
                      for (auto token : s.scoreTokens) r.scoreLogits.push_back(rowLogits[token]);
                      r.finished = true;
                    }
                  }
                }
              },
      });
    };

    // Enqueue any mid-command state capture boundaries as async stages so the
    // native event loop stays responsive to status probes throughout long
    // streamed prefill commands.
    for (;;) {
      std::vector<StageLane> subLanes;
      for (size_t i = 0; i < items.size(); ++i) {
        const auto &item = items[i];
        const uint32_t endPos = item.logicalPosition + item.tokenCount;
        if (capIdx[i] >= item.stateCaptures.size() || item.stateCaptures[capIdx[i]].tokens >= endPos) continue;
        const auto &cap = item.stateCaptures[capIdx[i]];
        const uint32_t targetOff = cap.tokens - item.logicalPosition;
        if (targetOff <= cursor[i]) throw std::logic_error("unordered prefill state capture boundary");
        const auto *res = dynamic_cast<const NemoStateReservation *>(cap.reservation.get());
        if (!res) throw std::logic_error("invalid resident state reservation");
        const uint32_t lane = *sequences_.at(item.requestId)->lane;
        const auto slice = item.inputTokens.subspan(cursor[i], targetOff - cursor[i]);
        subLanes.push_back({i, item.requestId, lane, std::vector<uint32_t>(slice.begin(), slice.end()),
                            std::vector<uint32_t>(item.pageTable.begin(), item.pageTable.end()), false, res->slot});
        cursor[i] = targetOff;
        ++capIdx[i];
      }
      if (subLanes.empty()) break;
      enqueueStage(std::move(subLanes), false);
    }

    std::vector<StageLane> finalLanes;
    finalLanes.reserve(items.size());
    for (size_t i = 0; i < items.size(); ++i) {
      const auto &item = items[i];
      auto &s = *sequences_.at(item.requestId);
      const uint32_t lane = *s.lane;
      const uint32_t remaining = item.tokenCount - cursor[i];
      const bool last = item.logicalPosition + item.tokenCount == s.prefill;
      std::shared_ptr<NemoStateSlot> endSlot;
      if (capIdx[i] < item.stateCaptures.size()) {
        const auto &cap = item.stateCaptures[capIdx[i]];
        if (cap.tokens != item.logicalPosition + item.tokenCount || capIdx[i] + 1 != item.stateCaptures.size())
          throw std::logic_error("unexpected trailing prefill state capture");
        const auto *res = dynamic_cast<const NemoStateReservation *>(cap.reservation.get());
        if (!res) throw std::logic_error("invalid resident state reservation");
        endSlot = res->slot;
      }
      const auto slice = item.inputTokens.subspan(cursor[i], remaining);
      finalLanes.push_back({i, item.requestId, lane, std::vector<uint32_t>(slice.begin(), slice.end()),
                            std::vector<uint32_t>(item.pageTable.begin(), item.pageTable.end()), last,
                            std::move(endSlot)});
      if (last && s.scoreTokens.empty() && s.constrained && s.mask.empty())
        step->results[i].nextDecodeStage = DecodeStage::ApplyInitialMask;
    }
    enqueueStage(std::move(finalLanes), true);
    step->hadAnyCommand = true;
    step->startNextStage();
    return step;
  }

  struct ContinuingLane {
    size_t itemIndex;
    uint64_t requestId;
    uint32_t lane;
  };
  struct DecodeEntry {
    size_t resultIndex;
    uint64_t requestId;
    uint32_t lane;
    uint32_t count;
    bool gpuArgmax;
    bool gpuFilter;
    bool sampled;
    uint32_t matchLength;
    bool isDFlash;
  };
  std::vector<ContinuingLane> continuing;
  continuing.reserve(items.size());
  for (size_t i = 0; i < items.size(); ++i) {
    const auto &item = items[i];
    auto &s = *sequences_.at(item.requestId);
    const uint32_t lane = *s.lane;
    auto &result = step->results[i];
    if (s.constrained && s.mask.empty()) throw std::logic_error("target decode without a mask");
    std::optional<uint32_t> token;
    if (s.pendingToken) {
      token = *s.pendingToken;
      s.pendingToken.reset();
    } else {
      token = s.sample(model_.logits(lane));
    }
    s.mask.clear();
    if (!token) {
      result.failure = "no token satisfies the output constraint";
    } else if (*token == kEnd) {
      result.finished = true;
    } else {
      s.accept(*token, result);
      if (s.generated == s.limit) {
        result.outputTokensWithoutKv = 1;
      } else {
        continuing.push_back({i, item.requestId, lane});
        if (s.constrained) result.nextDecodeStage = DecodeStage::ApplyInitialMask;
      }
    }
  }
  const uint32_t activeLanes = static_cast<uint32_t>(continuing.size());
  const bool externalDraft = model_.hasExternalDraft();
  bool constrained = false;
  std::vector<RowCosts::Options> options(activeLanes);
  std::vector<std::array<uint32_t, RowCosts::kBlockRows>> lookupTokens(activeLanes);
  for (uint32_t i = 0; i < activeLanes; ++i) {
    const auto &c = continuing[i];
    const auto &item = items[c.itemIndex];
    auto &s = *sequences_.at(c.requestId);
    constrained |= s.constrained;
    const uint32_t usedNow = model_.length(c.lane);
    const uint32_t pageCap =
        std::min<uint32_t>(static_cast<uint32_t>(item.pageTable.size()) * kv::kPageTokens, model_.context());
    if (pageCap <= usedNow + 1 || s.limit <= s.generated) continue;
    const uint32_t room = std::min(pageCap - usedNow - 1, s.limit - s.generated);
    auto &draft = options[i].draft;
    if (externalDraft) {
      const uint32_t cap = std::min(room, s.externalProposals(activeLanes, model_.streamsExperts()));
      for (uint32_t j = 0; j < cap; ++j) draft.append(s.dflashAccNum / s.dflashAccDen);
    } else if (model_.hasPredictor() && s.predicts()) {
      const uint32_t cap = std::min(room, NemoChonk::predictionDepth);
      for (uint32_t j = 0; j < cap; ++j) draft.append(s.mtp.conditional(j));
    }
    const uint32_t length = s.lookup.match().length;
    if (length < kLookupMatch || !s.predicts(RowCosts::kBlockRows) || s.hasPenalties()) continue;
    auto &lookup = options[i].lookup;
    lookupTokens[i][0] = step->results[c.itemIndex].outputTokens.front();
    for (const auto token : s.lookup.proposals(std::min(room, NemoChonk::maxExternalProposals))) {
      if (token == kEnd || s.stopsThinking(token) || !s.tokenAllowed(token)) break;
      lookupTokens[i][1 + lookup.count] = token;
      lookup.append(lookupAcceptance_.rate(s.sampling.temperature > 0, length, lookup.count, LookupAgreement::Unknown));
    }
  }
  const auto choice = rowCosts_.choose(options, decodeCapacity_, constrained, plan.cycleBoundMilliseconds);
  std::vector<NemoChonk::LaneSubmit> batch;
  std::vector<DecodeEntry> active;
  batch.reserve(activeLanes);
  active.reserve(activeLanes);
  for (uint32_t i = 0; i < activeLanes; ++i) {
    const auto &c = continuing[i];
    const auto &item = items[c.itemIndex];
    auto &s = *sequences_.at(c.requestId);
    const auto [totalProps, lookup] = choice.picks[i];
    const uint32_t count = lookup ? 0u : totalProps;
    const uint32_t extCount = lookup ? totalProps : 0u;
    std::span<const uint32_t> submitTokens = step->results[c.itemIndex].outputTokens;
    if (lookup) submitTokens = std::span(lookupTokens[i]).first(1u + extCount);
    const uint32_t lookahead = totalProps + 1;
    const bool gpuArgmax = s.usesGpuVerifyArgmax(lookahead);
    const bool gpuFilter = s.usesGpuLogitFilter(lookahead);
    NemoChonk::DraftOptions draftOptions{};
    const bool sampled = totalProps > 0 && s.sampling.temperature > 0.0;
    if (gpuArgmax || gpuFilter || sampled) draftOptions.allowMask = s.allowMask();
    if (gpuFilter || sampled) draftOptions.invTemperature = static_cast<float>(1.0 / s.sampling.temperature);
    if (gpuFilter) {
      draftOptions.filterCutoffOffset =
          static_cast<float>(s.sampling.temperature * std::log(std::max<double>(s.sampling.minP, 1e-8)));
      draftOptions.gpuFilterLogits = true;
    }
    if (sampled && !lookup) {
      draftOptions.seed = s.random();
      draftOptions.minP = s.sampling.minP;
    }
    batch.push_back({c.lane, submitTokens, true, item.pageTable, count, draftOptions, extCount});
    active.push_back({c.itemIndex, c.requestId, c.lane, totalProps, gpuArgmax, gpuFilter, sampled,
                      lookup ? s.lookup.match().length : 0u, externalDraft && count > 0});
  }
  if (!batch.empty()) {
    step->command = model_.submitBatch(batch, std::move(completion), NemoChonk::Phase::Decode);
    step->finish = [this, active = std::move(active), choice, constrained,
                    started = step->started](std::vector<ModelStepResult> &results) {
      const auto lanes = static_cast<uint32_t>(active.size());
      uint32_t tokens = lanes;
      bool failed = false;
      for (const auto &e : active) {
        auto &s = *sequences_.at(e.requestId);
        auto &r = results[e.resultIndex];
        if (!e.count) {
          if (e.gpuArgmax) {
            model_.finishStep(e.lane, false);
            const uint32_t next = model_.verifiedArgmax(0, e.lane);
            if (next == UINT32_MAX) r.failure = "no finite verification token";
            else s.pendingToken = next;
          } else if (e.gpuFilter) {
            const auto next = s.sampleFast(model_.verifiedFiltered(0, e.lane), model_.verifiedLogits(0, e.lane));
            if (!next) r.failure = "no token satisfies the output constraint";
            else s.pendingToken = *next;
            model_.finishStep(e.lane, false);
          } else {
            model_.finishStep(e.lane, true);
          }
          failed |= !r.failure.empty();
          continue;
        }
        const uint32_t verifyLimit = e.isDFlash ? model_.dflashProposalCount(e.lane) : e.count;
        r.draftedTokens = verifyLimit;
        bool copyBonusLogits = true;
        if (e.gpuArgmax) {
          copyBonusLogits = false;
          uint32_t j = 0;
          for (; j < verifyLimit; ++j) {
            const uint32_t next = model_.verifiedArgmax(j, e.lane);
            if (next == UINT32_MAX) {
              r.failure = "no finite verification token";
              break;
            }
            if (next == kEnd) {
              r.finished = true;
              break;
            }
            // Stop speculation at </think> so the next step runs with the
            // updated non-thinking allowMask (disabling </think>, enabling tools).
            const uint32_t propToken = model_.proposal(j, e.lane);
            if (s.stopsThinking(next) || next != propToken) {
              s.pendingToken = next;
              break;
            }
            s.accept(next, r);
            ++r.acceptedDraftTokens;
          }
          if (j == verifyLimit) {
            const uint32_t bonus = model_.verifiedArgmax(verifyLimit, e.lane);
            if (bonus == UINT32_MAX) r.failure = "no finite verification token";
            else s.pendingToken = bonus;
          }
        } else if (e.sampled) {
          uint32_t j = 0;
          for (; j < verifyLimit; ++j) {
            const auto ver =
                e.matchLength
                    ? s.verifyLookupSampled(model_.verifiedLogits(j, e.lane), model_.proposal(j, e.lane),
                                            model_.verifiedFiltered(j, e.lane))
                    : s.verifySparseSampled(model_.verifiedLogits(j, e.lane), model_.verifiedFiltered(j, e.lane),
                                            model_.proposalDist(j, e.lane));
            if (!ver.token) {
              r.failure = "no finite verification token";
              break;
            }
            if (!ver.accepted) {
              s.pendingToken = *ver.token;
              copyBonusLogits = false;
              break;
            }
            if (*ver.token == kEnd) {
              r.finished = true;
              copyBonusLogits = false;
              break;
            }
            if (s.stopsThinking(*ver.token)) {
              s.pendingToken = *ver.token;
              copyBonusLogits = false;
              break;
            }
            s.accept(*ver.token, r);
            ++r.acceptedDraftTokens;
          }
          if (j == verifyLimit && e.gpuFilter) {
            const auto bonus = s.sampleFast(model_.verifiedFiltered(verifyLimit, e.lane),
                                            model_.verifiedLogits(verifyLimit, e.lane));
            if (!bonus) r.failure = "no finite verification token";
            else s.pendingToken = *bonus;
            copyBonusLogits = false;
          }
        } else {
          for (uint32_t j = 0; j < verifyLimit; ++j) {
            const auto next = s.sample(model_.verifiedLogits(j, e.lane));
            if (!next) {
              r.failure = "no finite verification token";
              break;
            }
            if (*next == kEnd) {
              r.finished = true;
              break;
            }
            if (*next != model_.proposal(j, e.lane)) break;
            s.accept(*next, r);
            ++r.acceptedDraftTokens;
          }
        }
        if (r.failure.empty() && !r.finished) {
          const uint32_t kept = r.acceptedDraftTokens;
          if (e.matchLength) {
            std::array<LookupAgreement, NemoChonk::maxExternalProposals> agreement;
            agreement.fill(LookupAgreement::Unknown);
            lookupAcceptance_.observe(e.sampled, e.matchLength, std::span(agreement).first(verifyLimit), kept);
          } else if (e.isDFlash && verifyLimit) {
            s.dflashAccNum = 0.85 * s.dflashAccNum + kept;
            s.dflashAccDen = 0.85 * s.dflashAccDen + std::min(verifyLimit, kept + 1);
          } else if (!e.isDFlash) {
            s.mtp.observe(verifyLimit, kept);
          }
        }
        model_.commit(r.acceptedDraftTokens, e.lane, copyBonusLogits);
        tokens += r.acceptedDraftTokens;
        failed |= !r.failure.empty();
      }
      if (!failed) {
        const double ms = awakeMilliseconds() - started;
        rowCosts_.observe(lanes, constrained, choice, tokens, ms);
        if (choice.milliseconds > 0.0 && lanes <= telemetry_.stepResidualMilliseconds.size()) {
          auto &residual = telemetry_.stepResidualMilliseconds[lanes - 1];
          const double error = ms - choice.milliseconds;
          residual = residual ? *residual + 0.25 * (error - *residual) : error;
        }
      }
    };
  }
  return step;
}

} // namespace splash::model
