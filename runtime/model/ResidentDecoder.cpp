#include "model/ResidentDecoder.hpp"

#include "AwakeClock.hpp"
#include "metal/abi/LatentExperts.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>

namespace splash::model {
namespace {

constexpr uint32_t kRows = 4096;
constexpr uint32_t kEnd = 2, kTools = 5, kCall = 9, kArgs = 32, kThink = 34, kEndThink = 35, kText = 1000;

class Step final : public ModelBatchTicket {
public:
  Step(uint64_t requestId, ModelTelemetry &metrics) : telemetry(metrics) { result.requestId = requestId; }
  bool ready() const noexcept override { return !command || command->ready(); }
  std::vector<ModelStepResult> wait() override {
    const double gpu = command ? command->wait().gpuSeconds : 0;
    if (finish) finish(result);
    timing.wallMilliseconds = awakeMilliseconds() - started;
    if (result.consumedPromptTokens) {
      telemetry.targetPrefillRows += result.consumedPromptTokens;
      telemetry.totalPrefillGpuSeconds += telemetry.lastPrefillGpuSeconds = gpu;
      telemetry.totalPrefillWallSeconds += telemetry.lastPrefillWallSeconds = timing.wallMilliseconds / 1000;
    } else {
      telemetry.totalDecodeGpuSeconds += telemetry.lastDecodeGpuSeconds = gpu;
      telemetry.totalDecodeWallSeconds += telemetry.lastDecodeWallSeconds = timing.wallMilliseconds / 1000;
    }
    return {std::move(result)};
  }
  CommandSample sample() const noexcept override { return timing; }

  ModelTelemetry &telemetry;
  double started = awakeMilliseconds();
  CommandSample timing;
  std::optional<metal::CommandTicket> command;
  ModelStepResult result;
  std::function<void(ModelStepResult &)> finish;
};

} // namespace

struct ResidentDecoder::Sequence final {
  explicit Sequence(const ModelRequest &request)
      : sampling(request.sampling), random(sampling.seed), constrained(request.constraint == ConstraintMode::TokenMask),
        ignoreEos(request.flags & RequestIgnoreEndOfSequence),
        tools(std::ranges::find(request.prompt, kTools) != request.prompt.end()),
        thinking(!request.prompt.empty() && request.prompt.back() == kThink),
        images(!request.images.empty()), scoreTokens(request.scoreTokens.begin(), request.scoreTokens.end()) {
    if (request.thinkingBudget) budget = *request.thinkingBudget;
  }

  SamplingParameters sampling;
  std::mt19937_64 random;
  bool constrained, ignoreEos, tools, thinking, images;
  std::optional<ThinkingBudget> budget;
  uint32_t prefill = 0, limit = 0, generated = 0;
  std::vector<uint32_t> mask, scoreTokens;
  std::unordered_map<uint32_t, uint32_t> counts;
  std::optional<uint32_t> pendingToken;

  bool hasPenalties() const {
    return sampling.presencePenalty || sampling.frequencyPenalty || sampling.repetitionPenalty != 1;
  }

  uint32_t allowMask() const {
    uint32_t m = TEXT_ALLOW_MASKED;
    if (!ignoreEos) m |= TEXT_ALLOW_END;
    if (thinking) m |= TEXT_ALLOW_END_THINK;
    if (tools && !thinking) m |= TEXT_ALLOW_CALL | TEXT_ALLOW_ARGS;
    return m;
  }

  bool predicts() const {
    if (constrained || images || limit <= 1) return false;
    if (!sampling.temperature) return true;
    return !hasPenalties() && !budget;
  }

  bool usesGpuVerifyArgmax() const {
    return !sampling.temperature && !constrained && !hasPenalties() && !budget && !thinking;
  }

  void accept(uint32_t token, ModelStepResult &result) {
    if (token == kEndThink || (thinking && budget && (token == budget->end.back() || token == budget->alsoEnds)))
      thinking = false;
    if (hasPenalties()) ++counts[token];
    result.outputTokens.push_back(token);
    ++generated;
  }

  struct DistEntry {
    uint32_t id;
    double prob;
  };

  bool tokenAllowed(uint32_t id) const {
    if (id < kText && !(id == kEnd && !ignoreEos) && !(id == kEndThink && thinking) &&
        !(tools && !thinking && (id == kCall || id == kArgs)))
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

  // Exact speculative rejection sampling against softmax(draftLogits / T) over draftMask.
  struct VerifySampledResult {
    bool accepted = false;
    std::optional<uint32_t> token;
  };

  VerifySampledResult verifySampled(std::span<const float> targetLogits, std::span<const float> draftLogits,
                                    uint32_t proposal, uint32_t draftMask) {
    auto pDist = targetDistribution(targetLogits);
    if (pDist.empty()) return {false, std::nullopt};
    if (proposal >= draftLogits.size()) return {false, drawFrom(pDist)};
    const double temp = sampling.temperature;
    auto draftAllowed = [&](uint32_t id) {
      if (id >= kText || (draftMask & TEXT_ALLOW_ALL)) return true;
      if (id == kEnd) return (draftMask & TEXT_ALLOW_END) != 0;
      if (id == kEndThink) return (draftMask & TEXT_ALLOW_END_THINK) != 0;
      if (id == kCall) return (draftMask & TEXT_ALLOW_CALL) != 0;
      if (id == kArgs) return (draftMask & TEXT_ALLOW_ARGS) != 0;
      return false;
    };
    double qBest = -INFINITY;
    for (uint32_t id = 0; id < draftLogits.size(); ++id) {
      if (!draftAllowed(id)) continue;
      const double v = draftLogits[id];
      if (std::isfinite(v) && v > qBest) qBest = v;
    }
    if (!std::isfinite(qBest)) return {false, drawFrom(pDist)};
    const double qCutoff = qBest - 18.5 * temp;
    double qTotal = 0;
    for (uint32_t id = 0; id < draftLogits.size(); ++id) {
      if (!draftAllowed(id)) continue;
      const double v = draftLogits[id];
      if (v >= qCutoff) qTotal += std::exp((v - qBest) / temp);
    }
    if (!(qTotal > 0.0)) return {false, drawFrom(pDist)};
    auto qProb = [&](uint32_t id) -> double {
      if (!draftAllowed(id)) return 0.0;
      const double v = draftLogits[id];
      if (!std::isfinite(v) || v < qCutoff) return 0.0;
      return std::exp((v - qBest) / temp) / qTotal;
    };
    double pProp = 0.0;
    for (const auto &e : pDist) {
      if (e.id == proposal) {
        pProp = e.prob;
        break;
      }
    }
    const double qProp = qProb(proposal);
    const double u = std::generate_canonical<double, 53>(random);
    if (qProp > 0.0 && u * qProp <= pProp) return {true, proposal};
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
};

uint64_t ResidentDecoder::requiredBytes(uint32_t context) {
  // Upper bound for this fixed layout: the four shards, draft shadow head,
  // command scratch and recurrent state, and the layer-major page store.
  return (62ULL << 30) + NemoChonk::pageCount(context) * NemoChonk::pageBytes();
}

ResidentDecoder::ResidentDecoder(metal::MetalBackend &backend, const std::filesystem::path &directory, uint32_t context,
                                 uint32_t imagePatches)
    : pages_(NemoChonk::pageCount(context)), model_(backend, directory, context, kRows, imagePatches) {
  telemetry_.visionArenaBytes = model_.visionArenaBytes();
}

ResidentDecoder::~ResidentDecoder() = default;

uint64_t ResidentDecoder::bytesPerPage(kv::PageForm form) const noexcept {
  return form == kv::PageForm::Full ? NemoChonk::pageBytes() : 0;
}

metal::AllocationResult ResidentDecoder::allocateExtent(uint32_t extent, kv::PageForm form) {
  if (extent || allocated_ || form != kv::PageForm::Full) throw std::logic_error("invalid target extent");
  allocated_ = true;
  return {};
}

void ResidentDecoder::releaseExtent(uint32_t extent) {
  if (extent || !allocated_) throw std::logic_error("invalid target extent");
  allocated_ = false;
}

void ResidentDecoder::copyPages(std::span<const kv::PageCopy> copies) {
  if (!allocated_ || weightMemory().released()) throw std::logic_error("copy of a released target page");
  for (const auto &copy : copies) model_.copyPage(copy.from, copy.to);
}

void ResidentDecoder::clearPages(std::span<const uint32_t> pages) {
  if (!allocated_ || weightMemory().released()) throw std::logic_error("clear of a released target page");
  for (const auto page : pages) model_.clearPage(page);
}

CommandLimits ResidentDecoder::commandLimits() const noexcept {
  return {.commandRows = kRows, .lanes = 1};
}

StateAdmission ResidentDecoder::begin(const ModelRequest &request) {
  if (active_) return {.lane = {}, .failure = StateFailure::ConcurrencyLimit};
  sequences_.emplace(request.id, std::make_unique<Sequence>(request));
  return resume(request);
}

void ResidentDecoder::suspend(uint64_t id) {
  if (active_ != id) throw std::logic_error("unknown resident sequence");
  active_.reset();
}

StateAdmission ResidentDecoder::resume(const ModelRequest &request) {
  if (active_) return {.lane = {}, .failure = StateFailure::ConcurrencyLimit};
  auto &sequence = *sequences_.at(request.id);
  sequence.prefill = static_cast<uint32_t>(request.prompt.size());
  sequence.limit = request.maxNewTokens;
  sequence.pendingToken.reset();
  model_.reset(sequence.predicts());
  model_.prepareImages(request);
  telemetry_.imageEncodes += request.images.size();
  active_ = request.id;
  return {.lane = 0};
}

void ResidentDecoder::end(uint64_t id) {
  if (active_ == id) {
    model_.dropImages();
    active_.reset();
  }
  sequences_.erase(id);
}

std::unique_ptr<StateRestore> ResidentDecoder::beginRestore(uint64_t, uint32_t, std::shared_ptr<const CompositeState>,
                                                            bool, std::function<void()>) {
  throw std::logic_error("a resident recurrent state cannot be restored from KV alone");
}

std::optional<std::string> ResidentDecoder::provideMask(uint64_t id, std::span<const uint32_t> words,
                                                        std::span<const uint32_t>) {
  if (active_ != id || !sequences_.at(id)->constrained || words.size() != NemoChonk::vocabulary / 32)
    return "invalid mask for one target row";
  sequences_.at(id)->mask.assign(words.begin(), words.end());
  return {};
}

std::unique_ptr<ModelBatchTicket> ResidentDecoder::submit(const BatchPlan &plan, std::span<const ModelBatchItem> items,
                                                           std::function<void()> completion) {
  if (items.size() != 1 || active_ != items.front().requestId || items.front().logicalPosition != model_.length())
    throw std::logic_error("unexpected target sequence position");
  const auto &item = items.front();
  auto &s = *sequences_.at(item.requestId);
  auto step = std::make_unique<Step>(item.requestId, telemetry_);
  auto &result = step->result;
  if (plan.kind == WorkKind::Prefill) {
    result.consumedPromptTokens = item.tokenCount;
    const bool last = model_.length() + item.tokenCount == s.prefill;
    const PrefillLane lane{model_.length(), item.tokenCount};
    step->timing.work = prefillWork({&lane, 1}, 0, 1);
    step->command = model_.submit(item.inputTokens, last, item.pageTable, std::move(completion));
    if (last && !s.scoreTokens.empty()) {
      step->finish = [this, &s](ModelStepResult &r) {
        for (auto token : s.scoreTokens) r.scoreLogits.push_back(model_.logits()[token]);
        r.finished = true;
      };
    } else if (last && s.constrained && s.mask.empty()) result.nextDecodeStage = DecodeStage::ApplyInitialMask;
    return step;
  }
  if (s.constrained && s.mask.empty()) throw std::logic_error("target decode without a mask");
  std::optional<uint32_t> token;
  if (s.pendingToken) {
    token = *s.pendingToken;
    s.pendingToken.reset();
  } else {
    token = s.sample(model_.logits());
  }
  s.mask.clear();
  if (!token) result.failure = "no token satisfies the output constraint";
  else if (*token == kEnd) result.finished = true;
  else {
    s.accept(*token, result);
    if (s.generated == s.limit) result.outputTokensWithoutKv = 1;
    else {
      const auto count = s.predicts() ? std::min(NemoChonk::predictionDepth, s.limit - s.generated) : 0u;
      NemoChonk::DraftOptions draftOptions{};
      const bool gpuArgmax = count > 0 && s.usesGpuVerifyArgmax();
      const bool sampledMtp = count > 0 && s.sampling.temperature > 0.0;
      if (gpuArgmax) {
        draftOptions.allowMask = s.allowMask();
      } else if (sampledMtp) {
        draftOptions.allowMask = s.allowMask();
        draftOptions.invTemperature = static_cast<float>(1.0 / s.sampling.temperature);
        draftOptions.seed = s.random();
      }
      step->command = model_.submit(result.outputTokens, true, item.pageTable, std::move(completion), count, draftOptions);
      if (count) {
        const uint32_t draftMask = draftOptions.allowMask;
        step->finish = [this, &s, count, gpuArgmax, sampledMtp, draftMask](ModelStepResult &r) {
          r.draftedTokens = count;
          if (gpuArgmax) {
            uint32_t j = 0;
            for (; j < count; ++j) {
              const uint32_t next = model_.verifiedArgmax(j);
              if (next == UINT32_MAX) {
                r.failure = "no finite verification token";
                break;
              }
              if (next == kEnd) {
                r.finished = true;
                break;
              }
              if (next != model_.proposal(j)) {
                s.pendingToken = next;
                break;
              }
              s.accept(next, r);
              ++r.acceptedDraftTokens;
            }
            if (j == count) {
              const uint32_t bonus = model_.verifiedArgmax(count);
              if (bonus == UINT32_MAX) r.failure = "no finite verification token";
              else s.pendingToken = bonus;
            }
          } else if (sampledMtp) {
            for (uint32_t j = 0; j < count; ++j) {
              const auto ver = s.verifySampled(model_.verifiedLogits(j), model_.draftLogits(j), model_.proposal(j), draftMask);
              if (!ver.token) {
                r.failure = "no finite verification token";
                break;
              }
              if (!ver.accepted) {
                s.pendingToken = *ver.token;
                break;
              }
              if (*ver.token == kEnd) {
                r.finished = true;
                break;
              }
              s.accept(*ver.token, r);
              ++r.acceptedDraftTokens;
            }
          } else {
            for (uint32_t j = 0; j < count; ++j) {
              const auto next = s.sample(model_.verifiedLogits(j));
              if (!next) {
                r.failure = "no finite verification token";
                break;
              }
              if (*next == kEnd) {
                r.finished = true;
                break;
              }
              if (*next != model_.proposal(j)) break;
              s.accept(*next, r);
              ++r.acceptedDraftTokens;
            }
          }
          model_.commit(r.acceptedDraftTokens);
        };
      }
      if (s.constrained) result.nextDecodeStage = DecodeStage::ApplyInitialMask;
    }
  }
  return step;
}

} // namespace splash::model
