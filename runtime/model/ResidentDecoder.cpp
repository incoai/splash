#include "model/ResidentDecoder.hpp"

#include "AwakeClock.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>

namespace splash::model {
namespace {

constexpr uint32_t kRows = 256;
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

  bool predicts() const {
    return !sampling.temperature && !constrained && !images && limit > 1;
  }

  void accept(uint32_t token, ModelStepResult &result) {
    if (token == kEndThink || (thinking && budget && (token == budget->end.back() || token == budget->alsoEnds)))
      thinking = false;
    if (sampling.presencePenalty || sampling.frequencyPenalty || sampling.repetitionPenalty != 1)
      ++counts[token];
    result.outputTokens.push_back(token);
    ++generated;
  }

  std::optional<uint32_t> sample(std::span<const float> logits) {
    auto allowed = [&](uint32_t id) {
      return !constrained || (mask[id / 32] & (1u << (id % 32)));
    };
    if (thinking && budget && generated >= budget->tokens) {
      const auto token = budget->end.at(generated - budget->tokens);
      return allowed(token) ? std::optional{token} : std::nullopt;
    }
    const auto &p = sampling;
    struct Candidate { uint32_t id; double score; };
    std::vector<Candidate> candidates;
    if (p.temperature) candidates.reserve(logits.size());
    Candidate best{0, -INFINITY};
    for (uint32_t id = 0; id < logits.size(); ++id) {
      if (id < kText && !(id == kEnd && !ignoreEos) && !(id == kEndThink && thinking) &&
          !(tools && !thinking && (id == kCall || id == kArgs))) continue;
      if (!allowed(id)) continue;
      double score = logits[id];
      if (!std::isfinite(score)) throw std::runtime_error("nonfinite target logits");
      if (auto it = counts.find(id); it != counts.end()) {
        score = score > 0 ? score / p.repetitionPenalty : score * p.repetitionPenalty;
        score -= p.presencePenalty + it->second * p.frequencyPenalty;
      }
      if (score > best.score) best = {id, score};
      if (p.temperature) candidates.push_back({id, score});
    }
    if (!std::isfinite(best.score)) return std::nullopt;
    if (!p.temperature) return best.id;
    auto higher = [](Candidate a, Candidate b) {
      return a.score == b.score ? a.id < b.id : a.score > b.score;
    };
    if (p.topK && p.topK < candidates.size()) {
      std::partial_sort(candidates.begin(), candidates.begin() + p.topK, candidates.end(), higher);
      candidates.resize(p.topK);
    } else std::sort(candidates.begin(), candidates.end(), higher);
    double total = 0;
    for (auto &token : candidates) {
      const double weight = std::exp((token.score - best.score) / p.temperature);
      if (weight >= p.minP) total += weight;
      token.score = total;
    }
    const auto last = std::lower_bound(candidates.begin(), candidates.end(), total * p.topP,
                                       [](Candidate token, double value) { return token.score < value; });
    const double draw = std::generate_canonical<double, 53>(random) * last->score;
    return std::upper_bound(candidates.begin(), last, draw,
                            [](double value, Candidate token) { return value < token.score; })->id;
  }
};

uint64_t ResidentDecoder::requiredBytes(uint32_t context) {
  // Upper bound for this fixed layout: the four shards, two GiB for
  // command scratch and recurrent state, and the layer-major page store.
  return (61ULL << 30) + NemoChonk::pageCount(context) * NemoChonk::pageBytes();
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
  const auto token = s.sample(model_.logits());
  s.mask.clear();
  if (!token) result.failure = "no token satisfies the output constraint";
  else if (*token == kEnd) result.finished = true;
  else {
    s.accept(*token, result);
    if (s.generated == s.limit) result.outputTokensWithoutKv = 1;
    else {
      const auto count = s.predicts() ? std::min(NemoChonk::predictionDepth, s.limit - s.generated) : 0u;
      step->command = model_.submit(result.outputTokens, true, item.pageTable, std::move(completion), count);
      if (count) {
        step->finish = [this, &s, count](ModelStepResult &r) {
          r.draftedTokens = count;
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
          model_.commit(r.acceptedDraftTokens);
        };
      }
      if (s.constrained) result.nextDecodeStage = DecodeStage::ApplyInitialMask;
    }
  }
  return step;
}

} // namespace splash::model
