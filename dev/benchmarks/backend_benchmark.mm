#include "engine/Engine.hpp"
#include "engine/Bootstrap.hpp"
#include "engine/Json.hpp"
#include "engine/RuntimeResources.hpp"
#include "model/Runtime.hpp"
#include "../tools/LoadOptions.hpp"
#include "Supervision.hpp"
#include "PrefillWork.hpp"
#include "TranscriptPrompts.hpp"

#include <CommonCrypto/CommonDigest.h>

#include <algorithm>
#include <iterator>
#include <array>
#include <charconv>
#include <chrono>
#include <thread>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <vector>

#ifndef SPLASH_BUILD_ID
#error "backend_benchmark requires the production SPLASH_BUILD_ID"
#endif

using namespace splash;
using namespace splash::engine;
using splash::benchmark::expectedDraftContextRows;

namespace {

using Clock = std::chrono::steady_clock;

double milliseconds(Clock::time_point value) {
  return std::chrono::duration<double, std::milli>(value.time_since_epoch())
      .count();
}

struct Observation final {
  std::string cacheStatus;
  uint32_t matchedTokens = 0;
  std::vector<uint32_t> outputTokens;
  std::optional<Clock::time_point> firstToken;
  bool completed = false;
  std::string failure;
  // A score-only request's logits at its score tokens.
  std::vector<float> optionLogits;
  SpeculativeCounts speculation;
};

struct BatchObservation final {
  WorkKind kind = WorkKind::Decode;
  uint32_t width = 0;
  uint32_t inputTokens = 0;
  uint32_t outputTokens = 0;
  uint32_t draftedTokens = 0;
  uint32_t acceptedDraftTokens = 0;
};

class Events final : public EngineEventSink {
public:
  void batchCompleted(WorkKind kind, uint32_t width, uint32_t inputTokens,
                      uint32_t outputTokens,
                      uint32_t draftedTokens, uint32_t acceptedDraftTokens,
                      double, double) override {
    lastBatch_ = {kind, width, inputTokens, outputTokens, draftedTokens,
                  acceptedDraftTokens};
    ++batchSequence_;
  }

  void started(uint64_t requestId, const engine::StartFound &found,
               uint32_t) override {
    const uint32_t matchedTokens = found.matchedPromptTokens;
    Observation &value = observations_[requestId];
    value.cacheStatus = matchedTokens ? "prefix_hit" : "miss";
    value.matchedTokens = matchedTokens;
  }

  void tokens(uint64_t requestId, std::span<const uint32_t> values) override {
    Observation &value = observations_[requestId];
    if (!value.firstToken)
      value.firstToken = Clock::now();
    value.outputTokens.insert(value.outputTokens.end(), values.begin(),
                              values.end());
  }

  void maskRequested(const ModelMaskRequest &) override {
    throw std::logic_error("unconstrained benchmark requested a token mask");
  }

  void pixelsRequested(uint64_t, std::span<const uint32_t>) override {
    throw std::logic_error("text benchmark requested an image's pixels");
  }

  void completed(uint64_t requestId, EngineFinishReason, bool, uint32_t,
                 uint32_t, uint32_t, std::span<const float> optionLogits,
                 const SpeculativeCounts &counts) override {
    Observation &value = observations_[requestId];
    value.completed = true;
    value.speculation = counts;
    value.optionLogits.assign(optionLogits.begin(), optionLogits.end());
  }

  void failed(uint64_t requestId, LaneOutcome outcome, std::string message,
              uint32_t, CapacityShortfall) override {
    observations_[requestId].failure =
        std::string(laneOutcomeWire(outcome).code) + ":" + message;
  }

  [[nodiscard]] const Observation &get(uint64_t requestId) const {
    auto found = observations_.find(requestId);
    if (found == observations_.end())
      throw std::logic_error("request produced no events");
    return found->second;
  }

  // A completed score-only request's logits, which no longer stay here.
  [[nodiscard]] std::vector<float> takeOptionLogits(uint64_t requestId) {
    auto found = observations_.find(requestId);
    if (found != observations_.end() && !found->second.failure.empty())
      throw std::runtime_error("score request " + std::to_string(requestId) +
                               " failed: " + found->second.failure);
    if (found == observations_.end() || !found->second.completed)
      throw std::runtime_error("score request " + std::to_string(requestId) +
                               " did not complete");
    return std::move(found->second.optionLogits);
  }

  [[nodiscard]] uint64_t batchSequence() const noexcept {
    return batchSequence_;
  }

  [[nodiscard]] const BatchObservation &lastBatch() const noexcept {
    return lastBatch_;
  }

private:
  std::unordered_map<uint64_t, Observation> observations_;
  BatchObservation lastBatch_;
  uint64_t batchSequence_ = 0;
};

struct Measurement final {
  std::string scenario;
  uint32_t sample = 0;
  uint32_t promptTokens = 0;
  std::string cacheStatus;
  uint32_t matchedTokens = 0;
  double wallMilliseconds = 0.0;
  double ttftMilliseconds = 0.0;
  double prefillGpuMilliseconds = 0.0;
  double decodeGpuMilliseconds = 0.0;
  uint64_t targetPrefillRows = 0;
  uint64_t draftContextRows = 0;
  uint64_t draftContextRowsAvoided = 0;
  uint64_t draftStateRestoreSkipped = 0;
  uint64_t junctionMaterializations = 0;
  std::vector<uint32_t> outputTokens;
  std::optional<bool> coldOutputMatch;
  SpeculativeCounts speculation;
};

struct DecodeThroughputMeasurement final {
  uint32_t width = 0;
  uint32_t sample = 0;
  uint32_t outputTokens = 0;
  uint64_t decodeOutputTokens = 0;
  uint64_t decodeBatches = 0;
  uint64_t draftedTokens = 0;
  uint64_t acceptedDraftTokens = 0;
  double requestWallMilliseconds = 0.0;
  double prefillWallMilliseconds = 0.0;
  double prefillGpuMilliseconds = 0.0;
  double decodeWallMilliseconds = 0.0;
  double decodeGpuMilliseconds = 0.0;
  double aggregateRequestWallTokensPerSecond = 0.0;
  double aggregateDecodeWallTokensPerSecond = 0.0;
  double aggregateGpuTokensPerSecond = 0.0;
  double outputTokensPerLaneBatch = 0.0;
  double draftAcceptanceRate = 0.0;
  std::vector<uint32_t> firstLaneOutputTokens;
};

uint64_t tokenSequenceHash(std::span<const uint32_t> tokens) noexcept {
  uint64_t hash = 1469598103934665603ULL;
  for (uint32_t token : tokens) {
    for (uint32_t shift = 0; shift != 32; shift += 8) {
      hash ^= static_cast<uint8_t>(token >> shift);
      hash *= 1099511628211ULL;
    }
  }
  return hash;
}

// JSONL is intentional: every flushed line is independently readable, so a
// crash during a long 128K run preserves all completed samples.
class ProgressJournal final {
public:
  ProgressJournal(const std::filesystem::path &path, uint32_t samples)
      : output_(path, std::ios::out | std::ios::trunc) {
    if (!output_)
      throw std::runtime_error("cannot open benchmark progress journal");
    output_ << std::setprecision(10)
            << "{\"event\":\"started\",\"build_id\":\""
            << SPLASH_BUILD_ID << "\",\"samples_requested\":" << samples
            << "}\n";
    flush();
  }

  void identity(std::string_view value) {
    output_ << "{\"event\":\"identity\",\"identity\":" << value << "}\n";
    flush();
  }

  void begin(std::string_view phase, std::string_view scenario, uint32_t sample,
             uint32_t promptTokens = 0, uint32_t width = 0,
             std::optional<uint64_t> inputTokenHash = std::nullopt) {
    output_ << "{\"event\":\"begin\",\"phase\":\"" << phase
            << "\",\"scenario\":\"" << scenario << "\",\"sample\":"
            << sample << ",\"prompt_tokens\":" << promptTokens
            << ",\"width\":" << width;
    if (inputTokenHash)
      output_ << ",\"input_token_hash\":\"" << *inputTokenHash << '"';
    output_ << "}\n";
    flush();
    std::cerr << "backend-benchmark: start phase=" << phase
              << " scenario=" << scenario << " sample=" << sample
              << " prompt_tokens=" << promptTokens << " width=" << width
              << '\n';
  }

  void complete(std::string_view kind, std::string_view scenario,
                uint32_t sample, uint32_t promptTokens, uint32_t width,
                double wallMilliseconds, double gpuMilliseconds,
                double ttftMilliseconds, std::string_view cacheStatus = {},
                uint32_t matchedTokens = 0, uint64_t targetRows = 0,
                uint64_t draftRows = 0,
                std::optional<uint64_t> decodeBatches = std::nullopt,
                std::optional<uint64_t> draftedTokens = std::nullopt,
                std::optional<uint64_t> acceptedDraftTokens = std::nullopt,
                std::optional<uint64_t> inputTokenHash = std::nullopt,
                std::span<const uint32_t> outputTokens = {},
                std::span<const uint32_t> prefillBatchRows = {}) {
    output_ << "{\"event\":\"complete\",\"kind\":\"" << kind
            << "\",\"scenario\":\"" << scenario << "\",\"sample\":"
            << sample << ",\"prompt_tokens\":" << promptTokens
            << ",\"width\":" << width << ",\"wall_ms\":"
            << wallMilliseconds << ",\"gpu_ms\":" << gpuMilliseconds
            << ",\"ttft_ms\":" << ttftMilliseconds
            << ",\"cache_status\":\"" << cacheStatus
            << "\",\"matched_tokens\":" << matchedTokens
            << ",\"target_prefill_rows\":" << targetRows
            << ",\"draft_context_rows\":" << draftRows;
    if (decodeBatches)
      output_ << ",\"decode_batches\":" << *decodeBatches;
    if (draftedTokens)
      output_ << ",\"drafted_tokens\":" << *draftedTokens;
    if (acceptedDraftTokens)
      output_ << ",\"accepted_draft_tokens\":" << *acceptedDraftTokens;
    if (inputTokenHash) {
      output_ << ",\"input_token_hash\":\"" << *inputTokenHash
              << "\",\"output_token_hash\":\"" << tokenSequenceHash(outputTokens)
              << "\",\"output_tokens\":[";
      for (size_t index = 0; index < outputTokens.size(); ++index) {
        if (index)
          output_ << ',';
        output_ << outputTokens[index];
      }
      output_ << "],\"prefill_batch_rows\":[";
      for (size_t index = 0; index < prefillBatchRows.size(); ++index) {
        if (index)
          output_ << ',';
        output_ << prefillBatchRows[index];
      }
      output_ << ']';
    }
    output_ << "}\n";
    flush();
    std::cerr << "backend-benchmark: done kind=" << kind
              << " scenario=" << scenario << " sample=" << sample
              << " wall_ms=" << wallMilliseconds
              << " gpu_ms=" << gpuMilliseconds
              << " ttft_ms=" << ttftMilliseconds << '\n';
  }

  void finish(size_t failureCount) {
    output_ << "{\"event\":\"finished\",\"result\":\""
            << (failureCount ? "fail" : "pass")
            << "\",\"performance_failure_count\":" << failureCount
            << "}\n";
    flush();
  }

  void fail() noexcept {
    try {
      output_ << "{\"event\":\"finished\",\"result\":\"fail\"}\n";
      flush();
    } catch (...) {
    }
  }

private:
  void flush() {
    output_.flush();
    if (!output_)
      throw std::runtime_error("cannot write benchmark progress journal");
  }

  std::ofstream output_;
};

class Driver final {
public:
  Driver(engine::Engine &engine, Events &events)
      : engine_(engine), events_(events) {
    // A failing scenario destroys Driver before Engine drains its outstanding
    // command. The completion callback must keep its own wake state alive.
    engine_.setCompletionNotifier([wake = wake_] {
      {
        std::lock_guard lock(wake->mutex);
        wake->notified = true;
      }
      wake->condition.notify_one();
    });
  }

  void untilIdle(
      const std::function<void(const BatchObservation &)> &observer =
          {}) {
    const auto deadline = Clock::now() + std::chrono::hours(2);
    uint64_t observedBatchSequence = events_.batchSequence();
    while (!drained()) {
      if (engine_.tick(milliseconds(Clock::now()))) {
        const uint64_t sequence = events_.batchSequence();
        if (sequence != observedBatchSequence) {
          if (sequence != observedBatchSequence + 1)
            throw std::logic_error("benchmark skipped a completed batch");
          observedBatchSequence = sequence;
          if (observer)
            observer(events_.lastBatch());
        }
        continue;
      }
      if (Clock::now() >= deadline)
        throw std::runtime_error("backend benchmark timed out");
      auto wakeup = deadline;
      if (auto next = engine_.nextWakeupMilliseconds()) {
        wakeup = std::min(wakeup, Clock::time_point{
            std::chrono::duration_cast<Clock::duration>(
                std::chrono::duration<double, std::milli>(*next))});
      }
      std::unique_lock lock(wake_->mutex);
      wake_->condition.wait_until(lock, wakeup, [this] {
        if (!wake_->notified)
          return false;
        wake_->notified = false;
        return true;
      });
    }
  }

private:
  struct WakeState final {
    std::mutex mutex;
    std::condition_variable condition;
    bool notified = false;
  };

  // Every submitted request has ended and no command is in flight.
  [[nodiscard]] bool drained() const {
    const engine::EngineSnapshot counts = engine_.snapshot();
    return counts.submitted ==
               counts.completed + counts.cancelled + counts.timedOut + counts.failed &&
           !engine_.commandInFlight();
  }

  engine::Engine &engine_;
  Events &events_;
  std::shared_ptr<WakeState> wake_ = std::make_shared<WakeState>();
};

// The ids random prompts draw from, from 100: 200,000 of them, or the
// model's vocabulary past 100 where it holds fewer (main sets it), so that
// a vocabulary of 200,100 or more draws the same tokens whatever its size.
uint32_t randomTokenIds = 200000;

std::vector<uint32_t> prompt(uint32_t length, uint64_t salt) {
  std::vector<uint32_t> result(length);
  uint64_t state = salt ^ 0x9e3779b97f4a7c15ULL;
  for (uint32_t &token : result) {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    token = 100 + static_cast<uint32_t>((state >> 17) % randomTokenIds);
  }
  return result;
}

// The chat requests the decode, context, transcripts and logits scenarios
// send: the decode throughput prompt, which asks for counting, and the
// transcripts' requests (TranscriptPrompts.hpp), each one user message with
// thinking off in the model's chat template. The built-in ones are Qwen's
// tokens; --prompts gives a model's own, which backend_regression renders
// with its tokenizer and chat template (dev/benchmarks/chat_prompts.py).
struct BenchmarkPrompts final {
  std::vector<uint32_t> decode;
  std::vector<std::vector<uint32_t>> transcripts;
  // built-in, file, or random: random tokens of the built-in ones' lengths,
  // for a model whose vocabulary lacks Qwen's tokens and no --prompts.
  std::string_view source;
};

// The digest of the built-in decode throughput prompt's tokens as
// little-endian uint32s, as the report gives a prompt's.
constexpr std::string_view kDecodeThroughputPromptSha256 =
    "8c9bac848ac2e727f235beda84f06bac1a9320cc7a014d72da24263d07a3d982";

std::string tokensSha256(std::span<const uint32_t> tokens) {
  std::vector<uint8_t> bytes;
  bytes.reserve(tokens.size() * 4);
  for (const uint32_t token : tokens)
    for (uint32_t shift = 0; shift != 32; shift += 8)
      bytes.push_back(static_cast<uint8_t>(token >> shift));
  unsigned char digest[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256(bytes.data(), static_cast<CC_LONG>(bytes.size()), digest);
  std::ostringstream hex;
  for (const unsigned char byte : digest)
    hex << std::hex << std::setw(2) << std::setfill('0') << static_cast<unsigned>(byte);
  return hex.str();
}

std::vector<std::vector<uint32_t>> readNumberLines(const std::filesystem::path &path);

// The prompts of a run on a model of `vocabularySize` tokens: those of
// --prompts, a file of the decode prompt's tokens on its first line and
// each transcript request's on the next six; else the built-in ones, which
// a model without Qwen's tokens replaces by random ones of their lengths.
BenchmarkPrompts benchmarkPrompts(const std::optional<std::filesystem::path> &path, uint32_t vocabularySize) {
  BenchmarkPrompts prompts;
  if (path) {
    std::vector<std::vector<uint32_t>> lines = readNumberLines(*path);
    if (lines.size() != 1 + benchmark::kTranscriptPrompts.size() ||
        std::any_of(lines.begin(), lines.end(), [](const auto &line) { return line.empty(); }))
      throw std::invalid_argument("--prompts takes 7 lines of tokens: the decode prompt and the 6 transcript requests");
    for (const std::vector<uint32_t> &line : lines)
      for (const uint32_t token : line)
        if (token >= vocabularySize)
          throw std::invalid_argument("--prompts token " + std::to_string(token) +
                                      " lies outside the model's vocabulary of " +
                                      std::to_string(vocabularySize) + " tokens");
    prompts.decode = std::move(lines.front());
    prompts.transcripts.assign(std::make_move_iterator(lines.begin() + 1), std::make_move_iterator(lines.end()));
    prompts.source = "file";
    return prompts;
  }
  prompts.decode.assign(std::begin(benchmark::kDecodeThroughputPrompt), std::end(benchmark::kDecodeThroughputPrompt));
  for (const std::span<const uint32_t> request : benchmark::kTranscriptPrompts)
    prompts.transcripts.emplace_back(request.begin(), request.end());
  prompts.source = "built-in";
  const auto inVocabulary = [&](std::span<const uint32_t> tokens) {
    return std::all_of(tokens.begin(), tokens.end(), [&](uint32_t token) { return token < vocabularySize; });
  };
  if (inVocabulary(prompts.decode) && std::all_of(prompts.transcripts.begin(), prompts.transcripts.end(),
                                                  [&](const auto &request) { return inVocabulary(request); }))
    return prompts;
  std::cerr << "backend-benchmark: the built-in chat prompts are Qwen's tokens, outside this model's vocabulary of "
            << vocabularySize << " tokens; the decode, context, transcripts and logits scenarios send random tokens "
               "of their lengths instead (--prompts, as backend_regression passes, sends the model's own)\n";
  prompts.decode = prompt(static_cast<uint32_t>(prompts.decode.size()), 0x4445434f4445ULL);
  for (uint32_t index = 0; index < prompts.transcripts.size(); ++index)
    prompts.transcripts[index] =
        prompt(static_cast<uint32_t>(prompts.transcripts[index].size()), uint64_t{index} << 32 | 0x43484154ULL);
  prompts.source = "random";
  return prompts;
}

// What each lookup of a cache check found, for its failure: under host
// memory pressure the engine evicts the cached prefixes the checks reuse.
std::string lookups(
    std::initializer_list<std::reference_wrapper<const Measurement>> requests,
    uint32_t expectedTokens) {
  std::string found;
  for (const Measurement &request : requests)
    found += request.scenario + "=" + request.cacheStatus + "/" +
             std::to_string(request.matchedTokens) + " ";
  return found + "(expected a " + std::to_string(expectedTokens) +
         "-token hit)";
}

Measurement runRequest(engine::Engine &engine, Driver &driver,
                       model::RuntimeModel &executor, Events &events,
                       ProgressJournal *progress, uint64_t requestId,
                       std::string scenario, uint32_t sample,
                       std::vector<uint32_t> tokens,
                       uint32_t maxNewTokens = 1) {
  const uint32_t promptTokens = static_cast<uint32_t>(tokens.size());
  const uint64_t inputTokenHash = tokenSequenceHash(tokens);
  if (progress)
    progress->begin("prefill", scenario, sample, promptTokens, 0, inputTokenHash);
  EngineRequest request;
  request.id = requestId;
  request.prompt = std::move(tokens);
  request.maxNewTokens = maxNewTokens;
  request.sampling.temperature = 0.0F;
  request.sampling.topP = 1.0F;
  request.deadlineMilliseconds =
      milliseconds(Clock::now() + std::chrono::hours(2));

  const model::ModelTelemetry before = executor.telemetry();
  const engine::EngineSnapshot engineBefore = engine.snapshot();
  std::vector<uint32_t> prefillBatchRows;
  prefillBatchRows.reserve(
      promptTokens / model::ExecutionLimits::prefillTokenBudget + 3);
  const auto began = Clock::now();
  engine.submit(std::move(request));
  driver.untilIdle([&](const BatchObservation &batch) {
    if (batch.kind == WorkKind::Prefill)
      prefillBatchRows.push_back(batch.inputTokens);
  });
  const auto ended = Clock::now();
  const model::ModelTelemetry after = executor.telemetry();
  const engine::EngineSnapshot engineAfter = engine.snapshot();
  const Observation &observed = events.get(requestId);
  if (!observed.completed || !observed.failure.empty()) {
    throw std::runtime_error("request failed: " + observed.failure);
  }

  Measurement result;
  result.scenario = std::move(scenario);
  result.sample = sample;
  result.promptTokens = promptTokens;
  result.cacheStatus = observed.cacheStatus;
  result.matchedTokens = observed.matchedTokens;
  result.wallMilliseconds = milliseconds(ended) - milliseconds(began);
  result.ttftMilliseconds =
      observed.firstToken
          ? milliseconds(*observed.firstToken) - milliseconds(began)
          : result.wallMilliseconds;
  result.prefillGpuMilliseconds =
      (after.totalPrefillGpuSeconds - before.totalPrefillGpuSeconds) * 1000.0;
  result.decodeGpuMilliseconds =
      (after.totalDecodeGpuSeconds - before.totalDecodeGpuSeconds) * 1000.0;
  result.targetPrefillRows = after.targetPrefillRows - before.targetPrefillRows;
  result.draftContextRows =
      after.draftContextRowsActive + after.draftContextRowsMaterialization -
      before.draftContextRowsActive - before.draftContextRowsMaterialization;
  result.draftContextRowsAvoided =
      after.draftContextRowsAvoided - before.draftContextRowsAvoided;
  result.draftStateRestoreSkipped =
      after.draftStateRestoreSkipped - before.draftStateRestoreSkipped;
  result.junctionMaterializations = engineAfter.junctionMaterializations -
                                    engineBefore.junctionMaterializations;
  result.outputTokens = observed.outputTokens;
  result.speculation = observed.speculation;
  if (progress) {
    progress->complete(
        "request", result.scenario, result.sample, result.promptTokens, 0,
        result.wallMilliseconds,
        result.prefillGpuMilliseconds + result.decodeGpuMilliseconds,
        result.ttftMilliseconds, result.cacheStatus, result.matchedTokens,
        result.targetPrefillRows, result.draftContextRows,
        std::nullopt, std::nullopt, std::nullopt, inputTokenHash,
        result.outputTokens, prefillBatchRows);
  }
  return result;
}

// In-service work's claim of the cache (MemoryLedger::free) for `need`:
// whether it took something.
bool claimCache(engine::Cache &resources, const engine::Need &need) {
  engine::MemoryLedger ledger;
  ledger.addSource(resources);
  const engine::ClaimId claim =
      ledger.open({.cls = engine::ClaimClass::InService, .reach = engine::ReclaimClass::InUse});
  const engine::FreeResult freed = ledger.free(claim, need, 0, engine::MemoryPressure::Normal);
  ledger.close(claim);
  return freed.gave();
}

// Claims of an extent's bytes until none takes anything: every unpinned
// entry goes and the extents leave.
void evictAllCache(engine::Cache &resources) {
  while (claimCache(resources, {.bytes = 1})) {
  }
  static_cast<void>(resources.releaseEmptyExtents(false));
  const engine::CacheSnapshot snapshot = resources.snapshot();
  if (snapshot.stateCache.entries || snapshot.pool.pagesPrefix)
    throw std::logic_error("native benchmark cache did not drain");
}

// Evicts every cached state, one at a time, and leaves the KV graph intact.
void evictAllCompositeState(engine::Cache &resources) {
  while (resources.snapshot().stateCache.entries) {
    if (!claimCache(resources, {.stateBuffers = 1}))
      throw std::logic_error("native benchmark state cache made no progress");
  }
}

// `width` lanes of one prompt decoded together: under --verify-rows all
// their outputs agree, every lane verifying every row of a draft's block;
// under auto the step their measured costs choose may give them other rows,
// whose rounding may part them.
DecodeThroughputMeasurement
runDecodeThroughput(engine::Engine &engine, Driver &driver,
                    model::RuntimeModel &executor, Events &events,
                    ProgressJournal *progress, uint64_t &requestId,
                    uint32_t width, uint32_t sample,
                    std::span<const uint32_t> tokens, model::VerifyRows verifyRows) {
  if (!width || width > model::ExecutionLimits::maximumBatchWidth) {
    throw std::invalid_argument("invalid decode throughput width");
  }
  if (progress)
    progress->begin("decode_throughput", "decode", sample, tokens.size(), width);

  // The lanes share one prompt. The first request to reach a Page32 boundary
  // publishes the composite state there and splits its prefill around it, so
  // it would start decoding one command after the deduplicated lanes. Warm
  // the prefix with a one-token request; every lane then resumes from the
  // published prefix in a single ragged prefill and decodes in lockstep.
  {
    EngineRequest warm;
    warm.id = requestId++;
    warm.prompt.assign(tokens.begin(), tokens.end());
    warm.maxNewTokens = 1;
    warm.sampling.temperature = 0.0F;
    warm.sampling.topP = 1.0F;
    warm.deadlineMilliseconds =
        milliseconds(Clock::now() + std::chrono::hours(2));
    engine.submit(std::move(warm));
    driver.untilIdle();
    const Observation &observed = events.get(requestId - 1);
    if (!observed.completed || !observed.failure.empty()) {
      throw std::runtime_error("decode throughput warm-up failed: " +
                               observed.failure);
    }
  }

  const model::ModelTelemetry telemetryBefore =
      executor.telemetry();
  const engine::SchedulerSnapshot schedulerBefore = engine.snapshot().scheduler;
  std::vector<uint64_t> requestIds;
  requestIds.reserve(width);
  uint64_t decodeBatches = 0;
  uint64_t decodeOutputTokens = 0;
  uint64_t draftedTokens = 0;
  uint64_t acceptedDraftTokens = 0;
  const auto began = Clock::now();
  for (uint32_t lane = 0; lane < width; ++lane) {
    EngineRequest request;
    request.id = requestId++;
    request.prompt.assign(tokens.begin(), tokens.end());
    request.maxNewTokens = 64;
    request.sampling.temperature = 0.0F;
    request.sampling.topP = 1.0F;
    request.deadlineMilliseconds =
        milliseconds(began + std::chrono::hours(2));
    requestIds.push_back(request.id);
    engine.submit(std::move(request));
  }
  driver.untilIdle([&](const BatchObservation &batch) {
    if (batch.kind != WorkKind::Decode)
      return;
    if (batch.width != width) {
      throw std::runtime_error(
          "decode throughput batch used the wrong physical width");
    }
    ++decodeBatches;
    decodeOutputTokens += batch.outputTokens;
    draftedTokens += batch.draftedTokens;
    acceptedDraftTokens += batch.acceptedDraftTokens;
  });
  const auto ended = Clock::now();
  const model::ModelTelemetry telemetryAfter = executor.telemetry();
  const engine::SchedulerSnapshot schedulerAfter = engine.snapshot().scheduler;

  uint32_t completedTokens = 0;
  const Observation *reference = nullptr;
  for (uint64_t id : requestIds) {
    const Observation &observed = events.get(id);
    if (!observed.completed || !observed.failure.empty() ||
        observed.outputTokens.size() != 64) {
      throw std::runtime_error(
          "decode throughput request did not produce exactly 64 tokens");
    }
    if (verifyRows == model::VerifyRows::All && reference && reference->outputTokens != observed.outputTokens) {
      throw std::runtime_error("decode throughput lanes diverged");
    }
    reference = &observed;
    completedTokens += static_cast<uint32_t>(observed.outputTokens.size());
  }

  for (uint32_t candidate = 1;
       candidate <= model::ExecutionLimits::maximumBatchWidth; ++candidate) {
    const uint64_t delta =
        schedulerAfter.decodeBatchesByWidth[candidate - 1] -
        schedulerBefore.decodeBatchesByWidth[candidate - 1];
    if ((candidate == width && !delta) || (candidate != width && delta)) {
      throw std::runtime_error(
          "decode throughput request used a different physical batch width");
    }
  }

  DecodeThroughputMeasurement result;
  result.width = width;
  result.sample = sample;
  result.outputTokens = completedTokens;
  result.decodeOutputTokens = decodeOutputTokens;
  result.decodeBatches = decodeBatches;
  result.draftedTokens = draftedTokens;
  result.acceptedDraftTokens = acceptedDraftTokens;
  result.requestWallMilliseconds = milliseconds(ended) - milliseconds(began);
  result.prefillWallMilliseconds =
      (telemetryAfter.totalPrefillWallSeconds -
       telemetryBefore.totalPrefillWallSeconds) *
      1000.0;
  result.prefillGpuMilliseconds =
      (telemetryAfter.totalPrefillGpuSeconds -
       telemetryBefore.totalPrefillGpuSeconds) *
      1000.0;
  result.decodeWallMilliseconds =
      (telemetryAfter.totalDecodeWallSeconds -
       telemetryBefore.totalDecodeWallSeconds) *
      1000.0;
  result.decodeGpuMilliseconds =
      (telemetryAfter.totalDecodeGpuSeconds -
       telemetryBefore.totalDecodeGpuSeconds) *
      1000.0;
  if (!(result.requestWallMilliseconds > 0.0) ||
      !(result.prefillWallMilliseconds > 0.0) ||
      !(result.prefillGpuMilliseconds > 0.0) ||
      !(result.decodeWallMilliseconds > 0.0) ||
      !(result.decodeGpuMilliseconds > 0.0)) {
    throw std::runtime_error("decode throughput timing is not positive");
  }
  result.aggregateRequestWallTokensPerSecond =
      static_cast<double>(completedTokens) * 1000.0 /
      result.requestWallMilliseconds;
  result.aggregateDecodeWallTokensPerSecond =
      static_cast<double>(decodeOutputTokens) * 1000.0 /
      result.decodeWallMilliseconds;
  result.aggregateGpuTokensPerSecond =
      static_cast<double>(decodeOutputTokens) * 1000.0 /
      result.decodeGpuMilliseconds;
  if (!result.decodeBatches || !decodeOutputTokens ||
      decodeOutputTokens > completedTokens) {
    throw std::runtime_error("decode throughput work accounting is invalid");
  }
  // A cycle counts the proposals each lane verified: at most a verify
  // block's rows past its anchor, fewer once the lane's output budget leaves
  // less than its block to retain.
  if (draftedTokens > uint64_t{width} * decodeBatches *
                          (model::ExecutionLimits::targetVerifyRows - 1) ||
      acceptedDraftTokens > draftedTokens) {
    throw std::runtime_error("decode throughput DFlash accounting is invalid");
  }
  result.outputTokensPerLaneBatch =
      static_cast<double>(decodeOutputTokens) /
      static_cast<double>(width * result.decodeBatches);
  result.draftAcceptanceRate =
      result.draftedTokens
          ? static_cast<double>(result.acceptedDraftTokens) /
                static_cast<double>(result.draftedTokens)
          : 0.0;
  result.firstLaneOutputTokens = reference->outputTokens;
  if (progress) {
    progress->complete("decode_throughput", "B" + std::to_string(width),
                       sample, tokens.size(), width,
                       result.requestWallMilliseconds,
                       result.prefillGpuMilliseconds +
                           result.decodeGpuMilliseconds,
                       0.0, {}, 0, 0, 0,
                       result.decodeBatches, result.draftedTokens,
                       result.acceptedDraftTokens);
  }
  return result;
}

void emitMeasurement(const Measurement &value, bool first) {
  if (!first)
    std::cout << ',';
  std::cout << "{\"scenario\":\"" << value.scenario
            << "\",\"sample\":" << value.sample
            << ",\"prompt_tokens\":" << value.promptTokens
            << ",\"target_prefill_rows\":" << value.targetPrefillRows
            << ",\"cache_status\":\"" << value.cacheStatus
            << "\",\"matched_tokens\":" << value.matchedTokens
            << ",\"wall_ms\":" << value.wallMilliseconds
            << ",\"ttft_ms\":" << value.ttftMilliseconds
            << ",\"prefill_gpu_ms\":" << value.prefillGpuMilliseconds
            << ",\"decode_gpu_ms\":" << value.decodeGpuMilliseconds
            << ",\"draft_context_rows\":" << value.draftContextRows
            << ",\"draft_context_rows_avoided\":"
            << value.draftContextRowsAvoided
            << ",\"draft_state_restore_skipped\":"
            << value.draftStateRestoreSkipped
            << ",\"junction_materializations\":"
            << value.junctionMaterializations
            << ",\"drafted_tokens\":" << value.speculation.draftedTokens
            << ",\"accepted_draft_tokens\":" << value.speculation.acceptedDraftTokens
            << ",\"speculative_cycles\":" << value.speculation.cycles
            << ",\"output_tokens\":[";
  for (size_t index = 0; index < value.outputTokens.size(); ++index) {
    if (index)
      std::cout << ',';
    std::cout << value.outputTokens[index];
  }
  std::cout << ']';
  if (value.coldOutputMatch)
    std::cout << ",\"cold_output_match\":"
              << (*value.coldOutputMatch ? "true" : "false");
  std::cout << '}';
}

uint32_t parseSamples(std::string_view value) {
  uint64_t parsed = 0;
  for (char character : value) {
    if (character < '0' || character > '9')
      throw std::invalid_argument("samples must be a positive integer");
    parsed = parsed * 10 + static_cast<uint64_t>(character - '0');
    if (parsed > 100)
      throw std::invalid_argument("samples must not exceed 100");
  }
  if (!parsed)
    throw std::invalid_argument("samples must be a positive integer");
  return static_cast<uint32_t>(parsed);
}

// A context limit, as serve's --max-context: a positive token count.
uint32_t parseMaxContext(std::string_view value) {
  uint32_t tokens = 0;
  const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), tokens);
  if (error != std::errc{} || end != value.data() + value.size() || !tokens)
    throw std::invalid_argument("--max-context takes a positive token count");
  return tokens;
}

// The lanes a start runs, as serve's --max-concurrent-requests: 1 to the
// batch width.
uint32_t parseLanes(std::string_view value) {
  uint32_t lanes = 0;
  const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), lanes);
  if (error != std::errc{} || end != value.data() + value.size() || !lanes ||
      lanes > model::ExecutionLimits::maximumBatchWidth)
    throw std::invalid_argument("--lanes takes an integer in [1, " +
                                std::to_string(model::ExecutionLimits::maximumBatchWidth) + "]");
  return lanes;
}

// --activations, as serve's: whether activations may round to int8
// where an int8-activation path takes them.
ops::Int8Activations parseInt8Activations(std::string_view value) {
  if (value != "auto" && value != "bf16") throw std::invalid_argument("--activations requires auto or bf16");
  return value == "auto" ? ops::Int8Activations::On : ops::Int8Activations::Off;
}

// --weights, as serve's: whether the target's 16-bit projections load as
// Q8_0 or as their files store them.
model::gguf::Float16Weights parseWeights(std::string_view value) {
  if (value != "auto" && value != "original") throw std::invalid_argument("--weights requires original or auto");
  return value == "auto" ? model::gguf::Float16Weights::Q8_0 : model::gguf::Float16Weights::Published;
}

// --ane-ffn-minimum-rows: the least rows of a chunk the prefill FFN's Neural
// Engine split takes, a positive count.
uint32_t parseAneFfnMinimumRows(std::string_view value) {
  uint32_t rows = 0;
  const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), rows);
  if (error != std::errc{} || end != value.data() + value.size() || !rows)
    throw std::invalid_argument("--ane-ffn-minimum-rows takes a positive row count");
  return rows;
}

// --context-lengths: the context and exact scenarios' lengths, ascending
// token counts separated by commas.
std::vector<uint32_t> parseContextLengths(std::string_view value) {
  std::vector<uint32_t> lengths;
  for (;;) {
    const size_t comma = value.find(',');
    const std::string_view length = value.substr(0, comma);
    uint32_t parsed = 0;
    const auto [end, error] = std::from_chars(length.data(), length.data() + length.size(), parsed);
    if (error != std::errc{} || end != length.data() + length.size() || !parsed ||
        (!lengths.empty() && parsed <= lengths.back()))
      throw std::invalid_argument("--context-lengths takes ascending token counts");
    lengths.push_back(parsed);
    if (comma == std::string_view::npos) return lengths;
    value.remove_prefix(comma + 1);
  }
}

// --short-idle: the seconds the short scenario leaves the engine idle before
// each prompt, at most an hour.
double parseShortIdle(std::string_view value) {
  double seconds = 0.0;
  const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), seconds);
  if (error != std::errc{} || end != value.data() + value.size() || !(seconds >= 0.0 && seconds <= 3600.0))
    throw std::invalid_argument("--short-idle takes seconds from 0 to 3600");
  return seconds;
}

// --ane-ffn-share: the prefill FFN's Neural Engine share, in [0, 1).
double parseAneFfnShare(std::string_view value) {
  double share = 0.0;
  const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), share);
  if (error != std::errc{} || end != value.data() + value.size() || !(share >= 0.0 && share < 1.0))
    throw std::invalid_argument("--ane-ffn-share takes a share in [0, 1)");
  return share;
}

double median(std::vector<double> values) {
  if (values.empty())
    throw std::invalid_argument("cannot take the median of no samples");
  std::sort(values.begin(), values.end());
  const size_t middle = values.size() / 2;
  return values.size() & 1 ? values[middle]
                           : (values[middle - 1] + values[middle]) / 2.0;
}

// The lane-steps a second of each sample at one width: its lanes times its
// decode steps over their wall time.
std::vector<double> decodeLaneStepRates(
    std::span<const DecodeThroughputMeasurement> measurements,
    uint32_t width) {
  std::vector<double> values;
  for (const DecodeThroughputMeasurement &measurement : measurements) {
    if (measurement.width == width)
      values.push_back(static_cast<double>(measurement.width) *
                       static_cast<double>(measurement.decodeBatches) * 1000.0 /
                       measurement.decodeWallMilliseconds);
  }
  if (values.empty())
    throw std::invalid_argument("no decode throughput samples at this width");
  return values;
}

// The scenarios one run measures: decode, partial and context by default, or
// the comma-separated set --scenario names. exact measures the context
// lengths as repeated restores instead, so it excludes context.
struct BenchmarkScenarios final {
  bool decode = true;
  bool partial = true;
  // The short scenario; short is a keyword.
  bool shortPrompts = false;
  bool transcripts = false;
  bool context = true;
  bool exact = false;
  bool logits = false;
  bool resume = false;
};

BenchmarkScenarios parseScenarios(std::string_view value) {
  BenchmarkScenarios selected{false, false, false, false, false, false, false, false};
  for (;;) {
    const size_t comma = value.find(',');
    const std::string_view name = value.substr(0, comma);
    bool *scenario = name == "decode"        ? &selected.decode
                     : name == "partial"     ? &selected.partial
                     : name == "short"       ? &selected.shortPrompts
                     : name == "transcripts" ? &selected.transcripts
                     : name == "context"     ? &selected.context
                     : name == "exact"       ? &selected.exact
                     : name == "logits"      ? &selected.logits
                     : name == "resume"      ? &selected.resume
                                             : nullptr;
    if (!scenario)
      throw std::invalid_argument("unknown benchmark scenario");
    if (*scenario)
      throw std::invalid_argument("benchmark scenario named twice");
    *scenario = true;
    if (comma == std::string_view::npos)
      break;
    value.remove_prefix(comma + 1);
  }
  if (selected.context && selected.exact)
    throw std::invalid_argument("exact and context scenarios exclude each other");
  return selected;
}

// The logits scenario's dump (dev/benchmarks/logit_compare.py compares two):
// sequences.txt, one token sequence per line; records.txt, one scored prefix
// per line, its sequence's index and its length; and logits.f32, the
// vocabulary's fp32 logits after each record's prefix in record order, as
// numpy's tofile writes them (little-endian).
struct LogitDump final {
  std::vector<std::vector<uint32_t>> sequences;
  std::vector<std::pair<uint32_t, uint32_t>> records;
};

// The lines of a dump's text file, each its whitespace-separated numbers.
std::vector<std::vector<uint32_t>> readNumberLines(const std::filesystem::path &path) {
  std::ifstream input(path);
  if (!input)
    throw std::runtime_error("cannot read " + path.string());
  std::vector<std::vector<uint32_t>> lines;
  for (std::string line; std::getline(input, line);) {
    std::vector<uint32_t> &numbers = lines.emplace_back();
    for (std::string_view rest(line); !rest.empty();) {
      const size_t start = rest.find_first_not_of(" \t\n\v\f\r");
      if (start == std::string_view::npos)
        break;
      rest.remove_prefix(start);
      uint32_t number = 0;
      const auto [end, error] = std::from_chars(rest.data(), rest.data() + rest.size(), number);
      if (error != std::errc{})
        throw std::runtime_error("malformed line in " + path.string());
      numbers.push_back(number);
      rest.remove_prefix(end - rest.data());
    }
  }
  return lines;
}

// The sequences and records of an earlier dump, whose prefixes a run scores
// again (--logits-from), each a proper, nonempty prefix of its sequence.
LogitDump readLogitDump(const std::filesystem::path &directory) {
  LogitDump dump{readNumberLines(directory / "sequences.txt"), {}};
  for (const std::vector<uint32_t> &record : readNumberLines(directory / "records.txt")) {
    if (record.size() < 2 || record[0] >= dump.sequences.size() || !record[1] ||
        record[1] >= dump.sequences[record[0]].size())
      throw std::runtime_error("a logits record names no proper prefix of its sequences");
    dump.records.emplace_back(record[0], record[1]);
  }
  return dump;
}

void writeLogitDump(const std::filesystem::path &directory, const LogitDump &dump) {
  std::ofstream sequences(directory / "sequences.txt"), records(directory / "records.txt");
  for (const std::vector<uint32_t> &sequence : dump.sequences) {
    for (size_t index = 0; index < sequence.size(); ++index)
      sequences << (index ? " " : "") << sequence[index];
    sequences << '\n';
  }
  for (const auto &[sequence, prefix] : dump.records)
    records << sequence << ' ' << prefix << '\n';
  if (!sequences || !records)
    throw std::runtime_error("cannot write the logits dump in " + directory.string());
}

} // namespace

int main(int argc, char **argv) {
  std::unique_ptr<ProgressJournal> progress;
  try {
    if (argc < 3) {
      std::cerr << "usage: backend-benchmark METALLIB MODEL_ROOT "
                   "[--samples COUNT] [--progress PATH] "
                   "[--scenario NAME[,NAME...]] [--ane-ffn-share SHARE "
                   "[--ane-ffn-minimum-rows ROWS]] [--ane-calibration again] [--max-context TOKENS] "
                   "[--max-memory SIZE] [--activations auto|bf16] [--weights original|auto] [--verify-rows all|auto] [--lanes LANES] "
                   "[--logits DIR [--logits-from DIR] [--logits-width LANES] [--logits-cache evict|keep]] "
                   "[--context-lengths TOKENS[,TOKENS...]] [--short-idle SECONDS] [--prompts PATH]\n"
                   "  NAME: decode, partial, short, transcripts, context, exact, logits or resume "
                   "(default: decode,partial,context)\n"
                   "  SHARE: the prefill FFN's Neural Engine share in [0, 1) "
                   "to run instead of calibrating one (0: GPU alone)\n"
                   "  --ane-calibration again: calibrate the split again instead of taking "
                   "this Mac's record, as serve's --recalibrate-ane\n"
                   "  ROWS: the least rows of a chunk that share takes "
                   "(default: 512)\n"
                   "  TOKENS: the context the engine serves, as serve's "
                   "--max-context, with YaRN past the model's native window "
                   "(default: what memory holds)\n"
                   "  SIZE: the most memory the engine takes, as serve's --max-memory, in bytes "
                   "or with a K, M or G suffix of 1024, 1024^2 or 1024^3 (default: auto)\n"
                   "  --activations: as serve's (default: the model's)\n"
                   "  --weights: as serve's (default: auto)\n"
                   "  --verify-rows: as serve's (default: all, so that the times measure the "
                   "backend and outputs repeat, where the verify budget's rows follow the "
                   "cycles before them)\n"
                   "  --lanes: the lanes the start runs, as serve's --max-concurrent-requests "
                   "(default: " << model::ExecutionLimits::defaultLanes << ")\n"
                   "  DIR: the logits scenario's dump, and the earlier dump whose "
                   "prefixes it scores (default: its own greedy transcripts')\n"
                   "  LANES: the score requests the logits scenario runs at once "
                   "(default: 1)\n"
                   "  --logits-cache: keep leaves the cache between score requests, so that "
                   "a prefix that extends an earlier one resumes from its KV as a "
                   "conversation's next turn does (default: evict, each cold)\n"
                   "  TOKENS: the context and exact scenarios' lengths, ascending "
                   "(default: 2048,10000,50000,128000)\n"
                   "  SECONDS: how long the short scenario leaves the engine idle before each "
                   "prompt (default: 0)\n"
                   "  PATH: the chat requests' tokens in the model's chat template, the decode prompt's "
                   "on the first line and the 6 transcript requests' on the next, as backend_regression "
                   "writes them (default: the built-in Qwen ones, or random tokens of their lengths for "
                   "a model without Qwen's tokens)\n";
      return 2;
    }
    uint32_t samples = 1;
    double shortIdleSeconds = 0.0;
    BenchmarkScenarios selected;
    std::optional<std::filesystem::path> progressPath;
    std::optional<double> aneFfnShare;
    std::optional<uint32_t> aneFfnMinimumRows;
    bool recalibrateAne = false;
    std::vector<uint32_t> contextLengths{2048, 10000, 50000, 128000};
    uint32_t maxContext = 0;
    uint64_t maxMemory = 0;
    std::optional<ops::Int8Activations> int8Activations;
    model::gguf::Float16Weights weights = model::gguf::Float16Weights::Q8_0;
    model::VerifyRows verifyRows = model::VerifyRows::All;
    std::optional<std::filesystem::path> logitsDirectory, logitsFrom, promptsPath;
    uint32_t logitsWidth = 1;
    uint32_t startLanes = model::ExecutionLimits::defaultLanes;
    bool logitsKeepCache = false;
    bool logitsOptions = false;
    for (int index = 3; index < argc; index += 2) {
      if (index + 1 >= argc)
        throw std::invalid_argument("benchmark option requires a value");
      const std::string_view option(argv[index]);
      if (option == "--samples") {
        samples = parseSamples(argv[index + 1]);
      } else if (option == "--progress") {
        progressPath = std::filesystem::path(argv[index + 1]);
      } else if (option == "--scenario") {
        selected = parseScenarios(argv[index + 1]);
      } else if (option == "--ane-ffn-share") {
        aneFfnShare = parseAneFfnShare(argv[index + 1]);
      } else if (option == "--ane-calibration") {
        if (std::string_view(argv[index + 1]) != "again")
          throw std::invalid_argument("--ane-calibration takes again");
        recalibrateAne = true;
      } else if (option == "--ane-ffn-minimum-rows") {
        aneFfnMinimumRows = parseAneFfnMinimumRows(argv[index + 1]);
      } else if (option == "--max-context") {
        maxContext = parseMaxContext(argv[index + 1]);
      } else if (option == "--max-memory") {
        maxMemory = tools::parseBytes(argv[index + 1]);
        if (!maxMemory)
          throw std::invalid_argument("--max-memory takes a size such as 24G");
      } else if (option == "--activations") {
        int8Activations = parseInt8Activations(argv[index + 1]);
      } else if (option == "--weights") {
        weights = parseWeights(argv[index + 1]);
      } else if (option == "--verify-rows") {
        const std::string_view value(argv[index + 1]);
        if (value != "all" && value != "auto")
          throw std::invalid_argument("--verify-rows takes all or auto");
        verifyRows = value == "all" ? model::VerifyRows::All : model::VerifyRows::Auto;
      } else if (option == "--lanes") {
        startLanes = parseLanes(argv[index + 1]);
      } else if (option == "--context-lengths") {
        contextLengths = parseContextLengths(argv[index + 1]);
      } else if (option == "--short-idle") {
        shortIdleSeconds = parseShortIdle(argv[index + 1]);
      } else if (option == "--prompts") {
        promptsPath = std::filesystem::path(argv[index + 1]);
      } else if (option == "--logits") {
        logitsDirectory = std::filesystem::path(argv[index + 1]);
      } else if (option == "--logits-from") {
        logitsFrom = std::filesystem::path(argv[index + 1]);
        logitsOptions = true;
      } else if (option == "--logits-width") {
        logitsWidth = parseSamples(argv[index + 1]);
        logitsOptions = true;
        if (logitsWidth > model::ExecutionLimits::maximumBatchWidth)
          throw std::invalid_argument("--logits-width exceeds the batch width");
      } else if (option == "--logits-cache") {
        const std::string_view value(argv[index + 1]);
        if (value != "evict" && value != "keep")
          throw std::invalid_argument("--logits-cache takes evict or keep");
        logitsKeepCache = value == "keep";
        logitsOptions = true;
      } else {
        throw std::invalid_argument("unknown benchmark option");
      }
    }
    if (selected.logits != logitsDirectory.has_value())
      throw std::invalid_argument("the logits scenario and --logits go together");
    if (logitsOptions && !logitsDirectory)
      throw std::invalid_argument("--logits-from, --logits-width and --logits-cache need --logits");
    // A new output directory need not exist yet.
    std::error_code pathError;
    if (logitsFrom && std::filesystem::equivalent(*logitsFrom, *logitsDirectory, pathError))
      throw std::invalid_argument("--logits and --logits-from must name different directories");
    if (progressPath)
      progress = std::make_unique<ProgressJournal>(*progressPath, samples);

    engine::RuntimeBootstrapConfig bootstrapConfig;
    auto &config = bootstrapConfig.resources;
    config.metallibPath = std::filesystem::path(argv[1]);
    config.modelRoot = std::filesystem::path(argv[2]);
    config.model = model::servedFor(model::inspectModelRoot(config.modelRoot), maxContext);
    config.buildId = SPLASH_BUILD_ID;
    config.maximumMemoryBytes = maxMemory;
    config.aneFfn = engine::AneFfnSetting::fromGiven(aneFfnShare, aneFfnMinimumRows);
    config.aneFfn.recalibrate = recalibrateAne;
    config.int8Activations = int8Activations;
    config.weights = weights;
    config.verifyRows = verifyRows;
    config.lanes = startLanes;
    bootstrapConfig.nativeLoop.engine.maxContext = maxContext;
    const std::string modelRoot = config.modelRoot.string();
    const auto &capabilities = config.model.capabilities;
    randomTokenIds = std::min<uint32_t>(randomTokenIds, capabilities.vocabularySize - 100);
    const BenchmarkPrompts prompts = benchmarkPrompts(promptsPath, capabilities.vocabularySize);
    if (prompts.source == "built-in" && tokensSha256(prompts.decode) != kDecodeThroughputPromptSha256)
      throw std::logic_error("the built-in decode throughput prompt changed");
    const std::span<const uint32_t> decodeThroughputPrompt = prompts.decode;
    // Complete production warmup and memory audit before measuring. A start
    // refused memory the host or Metal may give back, as while the previous
    // engine's memory settles, retries as serve's does (main.mm): within the
    // same window, opened at its first such refusal.
    std::unique_ptr<engine::ServingRuntime> bootstrap;
    engine::StartupRetryWindow recovery(supervision::kStartRetryWindow);
    std::optional<AwakeClock::time_point> firstRefusal;
    while (!bootstrap) {
      try {
        bootstrap = engine::ServingRuntime::start(
            bootstrapConfig, [](std::span<const uint8_t>) {}, [] { return 0.0; });
      } catch (const engine::RuntimeBootstrapError &error) {
        const auto now = AwakeClock::now();
        const auto retryUntil = recovery.retryUntil(error.report(), now);
        if (!retryUntil)
          throw;
        if (!firstRefusal) {
          std::cerr << "backend-benchmark: waiting for host memory to settle "
                       "before loading the model\n";
          firstRefusal = now;
        }
        std::this_thread::sleep_until(
            std::min(now + engine::kStartupMemoryRecoveryPoll, *retryUntil));
      }
    }
    // How long the start waited for memory (0 without a refusal), which the
    // report records: a wait near the window says the window is short.
    const double startWaitMilliseconds =
        firstRefusal ? std::chrono::duration<double, std::milli>(AwakeClock::now() - *firstRefusal).count()
                     : 0.0;
    bootstrap->announceReady();
    if (!bootstrap->nativeLoop().engineHealthy() ||
        bootstrap->nativeLoop().commandInFlight())
      throw std::runtime_error("benchmark production bootstrap did not finish idle and ready");
    // Non-owning borrows. This scope never feeds or ticks the bootstrap loop;
    // its Engine stays empty. The later benchmark Engine is the sole request
    // driver and is destroyed before the bootstrap owner/model/shared cache.
    auto *resources = &bootstrap->resources();
    // The Neural Engine split startup calibrated, or the one given.
    const double ranAneFfnShare = resources->aneFfnShare();
    const uint32_t ranAneFfnMinimumRows = resources->aneFfnMinimumRows();
    auto *executor = &bootstrap->modelRuntime();
    const auto &cacheIdentity = resources->cacheIdentity();
    json::Writer writer;
    writer.object([&] {
      writer.field("model_root", modelRoot)
          .field("loaded_model_layout_sha256", cacheIdentity.modelLayoutSha256)
          .field("device", resources->backend().capabilities().deviceName);
    });
    const std::string identity = writer.str();
    if (progress)
      progress->identity(identity);

    // The lanes this start runs (RuntimeResourcesConfig::lanes): every width
    // below warms, decodes and is reported.
    const uint32_t lanes = resources->memoryPlan().breakdown().maximumBatchWidth;
    if (logitsWidth > lanes)
      throw std::invalid_argument("--logits-width exceeds the lanes this start runs");

    // These warmups run after serving began, and widths past one each add a lane.
    // They are lanes alone in service, which the engine passes through the
    // host's margins allocation by allocation once nothing in place meets
    // one; a warmup retries none, so like a start's warmup they run inside a
    // Floor claim: only the engine's limit and macOS's critical pressure
    // refuse what they allocate. Like a start's warmup too, they hold the KV
    // runway they run on: all its pages, named, so that the hold allocates
    // again the extents of it the start's audit released, as the Neural
    // Engine split's set-up after that audit does (requireWarmup). The audit
    // keeps one empty extent, and a windowed layout's runway, a block's
    // pages times the warmup's blocks, takes more than one.
    MemoryGovernor &governor = resources->memoryGovernor();
    const ClaimId warmups = governor.ledger().open({.cls = ClaimClass::Floor});
    std::optional<MemoryGovernor::Scope> warmupScope(std::in_place, governor, warmups);
    std::optional<engine::KvPool::RunwayHold> runway(std::in_place, resources->kvPool(),
                                                     resources->kvPool().runwayPages());
    if (progress)
      progress->begin("warmup", "prefill_2048", 0,
                      model::ExecutionLimits::prefillTokenBudget);
    const model::WarmupStepResult prefillWarmup =
        executor->warmupPrefill(model::ExecutionLimits::prefillTokenBudget);
    const double prefillWarmupGpuMilliseconds =
        executor->telemetry().lastPrefillGpuSeconds * 1000.0;
    if (progress) {
      progress->complete("prefill_warmup", "prefill_2048", 0,
                         model::ExecutionLimits::prefillTokenBudget, 0,
                         prefillWarmup.wallSeconds * 1000.0,
                         prefillWarmupGpuMilliseconds, 0.0);
    }
    // As a start's: the widths whose step costs it measures warm, and the
    // others' cycles' pipelines are created with no step run (Bootstrap).
    const std::vector<uint32_t> warmedWidths = model::ExecutionLimits::measuredLanes(lanes);
    std::vector<double> decodeWarmupWall;
    std::vector<double> decodeWarmupGpu;
    std::vector<std::string> performanceFailures;
    for (uint32_t width = 1; width <= lanes; ++width) {
      if (!std::ranges::binary_search(warmedWidths, width)) {
        static_cast<void>(executor->prepareDecodeBatch(width));
        continue;
      }
      decodeWarmupWall.push_back(executor->warmupDecodeBatch(width).wallSeconds * 1000.0);
      decodeWarmupGpu.push_back(executor->telemetry().lastDecodeGpuSeconds * 1000.0);
    }
    runway.reset();
    warmupScope.reset();
    governor.ledger().close(warmups);

    Events events;
    engine::EngineConfig engineConfig;
    engineConfig.maxContext = bootstrap->nativeLoop().statusSnapshot().maximumContextTokens;
    engineConfig.vocabularySize = capabilities.vocabularySize;
    engine::connectToGovernor(engineConfig, resources->memoryGovernor());
    engine::Engine engine(engineConfig, resources->cache(),
                                  *executor, events);
    Driver driver(engine, events);

    // All four widths receive the same production-token payload. Different
    // batch kernels may round differently; report their actual output hashes
    // and acceptance counts rather than require a batch-invariant transcript.
    // Historical throughput is intentionally not embedded here: frequency
    // state changes it materially even on one Mac.
    // This executable characterizes one source identity and checks internal
    // invariants; a source-regression claim requires a separately captured
    // baseline report and an explicit comparison outside this process.
    std::vector<DecodeThroughputMeasurement> decodeThroughput;
    decodeThroughput.reserve(size_t{lanes} * samples);
    uint64_t requestId = 1;
    if (selected.decode) {
      for (uint32_t sample = 0; sample < samples; ++sample) {
        for (uint32_t offset = 0; offset < lanes; ++offset) {
          const uint32_t width = 1 + (sample + offset) % lanes;
          evictAllCache(resources->cache());
          decodeThroughput.push_back(runDecodeThroughput(
              engine, driver, *executor, events, progress.get(), requestId,
              width, sample, decodeThroughputPrompt, config.verifyRows));
        }
      }
      // A wider batch must not lose aggregate throughput: it may not step its
      // lanes more slowly, in lane-steps a second (its lanes times its decode
      // steps over their wall time). Its tokens a second also follow how many
      // of its drafts are accepted, which moves with its transcript, and the
      // widths' transcripts may differ (above): Qwen4-35B-A3B's UD-Q4_K_M on a
      // 16-core M5 Pro accepts 35% of its drafts at widths 3 and 4 against 47%
      // at width 2, so its B3 decoded 5% fewer tokens a second than its B2
      // while stepping its lanes 20% faster. A dense model can fill the GPU by
      // width 3, leaving B3 within B2's noise, so the gate fails only when
      // every B3 sample falls below every B2 sample; how far widths scale is
      // for a comparison with a baseline build.
      const std::vector<double> b2 = decodeLaneStepRates(decodeThroughput, 2);
      const std::vector<double> b3 = decodeLaneStepRates(decodeThroughput, 3);
      if (*std::max_element(b3.begin(), b3.end()) <
          *std::min_element(b2.begin(), b2.end())) {
        performanceFailures.push_back(
            "B3 decode lane-steps a second fell below B2's");
      }
      // Nor may a B3 step take longer than a B1 step and a B2 step, which
      // would decode the three lanes sooner apart. Every width is timed over
      // its own run of steps here. A warmup command is not comparable across
      // widths: it follows one setup prefill per lane, so where sustained
      // load lowers the GPU clock (an M3 Max in Low Power Mode) a wider one
      // runs at a lower clock.
      const auto stepGpuMilliseconds = [&](uint32_t width) {
        std::vector<double> values;
        for (const DecodeThroughputMeasurement &measurement : decodeThroughput) {
          if (measurement.width == width)
            values.push_back(measurement.decodeGpuMilliseconds /
                             static_cast<double>(measurement.decodeBatches));
        }
        return median(std::move(values));
      };
      if (stepGpuMilliseconds(3) >
          stepGpuMilliseconds(1) + stepGpuMilliseconds(2)) {
        performanceFailures.push_back(
            "a B3 decode step takes longer than a B1 step and a B2 step");
      }
    }

    const std::vector<uint32_t> &lengths = contextLengths;
    // The rolling request, a length's longest, appends this many tokens.
    constexpr uint32_t rollingSuffixTokens = 256;
    std::vector<Measurement> measurements;
    // Lengths the memory plan cannot hold, on a Mac with less memory.
    std::vector<uint32_t> skippedLengths;
    for (uint32_t length : selected.context || selected.exact
                               ? std::span<const uint32_t>{lengths}
                               : std::span<const uint32_t>{}) {
      // Every request generates at least one token beyond its prompt.
      if (length + (selected.exact ? 0 : rollingSuffixTokens) >=
          engineConfig.maxContext) {
        skippedLengths.push_back(length);
        continue;
      }
      // Repeat short contexts for timing; run the costly 50K/128K cases once.
      const uint32_t lengthSamples =
          !selected.exact && length <= 10000 ? samples : 1;
      for (uint32_t sample = 0; sample < lengthSamples; ++sample) {
        evictAllCache(resources->cache());
        // Every cache prompt ends with the chat-formatted decode prompt so the
        // answer request below produces a real multi-block greedy answer.
        std::vector<uint32_t> cold = prompt(
            length - static_cast<uint32_t>(decodeThroughputPrompt.size()),
            uint64_t{length} << 32 | sample);
        cold.insert(cold.end(), decodeThroughputPrompt.begin(),
                    decodeThroughputPrompt.end());
        Measurement coldResult =
            runRequest(engine, driver, *executor, events, progress.get(),
                       requestId++, "cold", sample, cold);
        Measurement exactResult =
            runRequest(engine, driver, *executor, events, progress.get(),
                       requestId++, "exact", sample, cold);
        const uint32_t expectedBoundary =
            ((length - 1) / kv::kPageTokens) *
            kv::kPageTokens;
        if (coldResult.cacheStatus != "miss" ||
            exactResult.cacheStatus != "prefix_hit" ||
            exactResult.matchedTokens != expectedBoundary) {
          throw std::runtime_error("cold/exact cache oracle failed: " +
                                   lookups({coldResult, exactResult},
                                           expectedBoundary));
        }
        // Cache reuse changes chunking and reduction order. Output agreement
        // is diagnostic; the runtime/Metal oracles validate state and numerics.
        exactResult.coldOutputMatch = coldResult.outputTokens == exactResult.outputTokens;
        if (selected.exact) {
          // Retain one cold seed and every hit, including the first. Repeated
          // long-context restore timing must not require repeated cold prefill.
          for (uint32_t hit = 0; hit < samples; ++hit) {
            if (hit)
              exactResult = runRequest(engine, driver, *executor, events,
                                       progress.get(), requestId++, "exact", hit, cold);
            if (exactResult.cacheStatus != "prefix_hit" ||
                exactResult.matchedTokens != expectedBoundary ||
                exactResult.targetPrefillRows != length - expectedBoundary)
              throw std::runtime_error("repeated exact cache oracle failed: " +
                                       lookups({exactResult}, expectedBoundary));
            exactResult.coldOutputMatch = coldResult.outputTokens == exactResult.outputTokens;
            if (exactResult.ttftMilliseconds * 2 >= coldResult.ttftMilliseconds)
              performanceFailures.push_back("repeated exact TTFT did not improve twofold");
            measurements.push_back(std::move(exactResult));
          }
          measurements.push_back(std::move(coldResult));
          continue;
        }
        // An agent turn appends the previous answer and a new message. The
        // continuation must reuse the prompt; its actual restoration boundary
        // and agreement with a cold evaluation are reported separately.
        constexpr uint32_t answerTokens = 96;
        Measurement answerResult = runRequest(
            engine, driver, *executor, events, progress.get(), requestId++,
            "answer", sample, cold, answerTokens);
        std::vector<uint32_t> continuation = cold;
        continuation.insert(continuation.end(),
                            answerResult.outputTokens.begin(),
                            answerResult.outputTokens.end());
        std::vector<uint32_t> turn =
            prompt(64, (uint64_t{length} << 32 | sample) ^ 0x5a5a5a5aULL);
        continuation.insert(continuation.end(), turn.begin(), turn.end());
        Measurement continuationResult =
            runRequest(engine, driver, *executor, events, progress.get(),
                       requestId++, "continuation", sample, continuation);
        if (answerResult.cacheStatus != "prefix_hit" ||
            answerResult.outputTokens.size() <=
                kv::kPageTokens) {
          throw std::runtime_error(
              "answer did not reuse its prompt or stopped after " +
              std::to_string(answerResult.outputTokens.size()) + " tokens");
        }
        std::vector<uint32_t> rolling = cold;
        std::vector<uint32_t> suffix =
            prompt(rollingSuffixTokens,
                   (uint64_t{length} << 32 | sample) ^ 0xa5a5a5a5ULL);
        rolling.insert(rolling.end(), suffix.begin(), suffix.end());
        Measurement rollingResult =
            runRequest(engine, driver, *executor, events, progress.get(),
                       requestId++, "rolling", sample, std::move(rolling));
        evictAllCache(resources->cache());
        std::vector<uint32_t> rollingReference = cold;
        rollingReference.insert(rollingReference.end(), suffix.begin(),
                                suffix.end());
        Measurement rollingCold = runRequest(
            engine, driver, *executor, events, progress.get(), requestId++,
            "rolling_cold", sample, std::move(rollingReference));
        if (rollingResult.cacheStatus != "prefix_hit" ||
            rollingCold.cacheStatus != "miss" ||
            rollingResult.matchedTokens != expectedBoundary) {
          throw std::runtime_error("rolling cache oracle failed: " +
                                   lookups({rollingResult, rollingCold},
                                           expectedBoundary));
        }
        rollingResult.coldOutputMatch = rollingResult.outputTokens == rollingCold.outputTokens;
        evictAllCache(resources->cache());
        Measurement continuationCold = runRequest(
            engine, driver, *executor, events, progress.get(), requestId++,
            "continuation_cold", sample, std::move(continuation));
        if (continuationResult.cacheStatus != "prefix_hit" ||
            continuationCold.cacheStatus != "miss") {
          throw std::runtime_error(
              "continuation cache status oracle failed: hit=" +
              continuationResult.cacheStatus +
              " cold=" + continuationCold.cacheStatus);
        }
        continuationResult.coldOutputMatch =
            continuationResult.outputTokens == continuationCold.outputTokens;
        if (coldResult.draftContextRows != expectedDraftContextRows(
                length, engine::kPrefillCheckpointTokens)) {
          throw std::runtime_error(
              "cold prefill performed unnecessary draft-context work");
        }
        if (exactResult.ttftMilliseconds * 2.0 >=
            coldResult.ttftMilliseconds) {
          performanceFailures.push_back(
              std::to_string(length) + "-token exact sample " +
              std::to_string(sample) +
              " did not improve TTFT by at least two times");
        }
        measurements.push_back(std::move(coldResult));
        measurements.push_back(std::move(exactResult));
        measurements.push_back(std::move(rollingResult));
        measurements.push_back(std::move(rollingCold));
        measurements.push_back(std::move(answerResult));
        measurements.push_back(std::move(continuationResult));
        measurements.push_back(std::move(continuationCold));
      }
    }

    // A 4K suffix rebuilds the windows required by its recovery boundaries.
    // Compare against the same prompt evaluated cold, then recreate its 10K
    // prefix so the second evaluation is a real partial state-backed hit.
    if (selected.partial) {
      std::vector<uint32_t> partialBase = prompt(10000, 0x5041525449414cULL);
      std::vector<uint32_t> partialPrompt = partialBase;
      std::vector<uint32_t> partialSuffix = prompt(4096, 0x535546464958ULL);
      partialPrompt.insert(partialPrompt.end(), partialSuffix.begin(),
                           partialSuffix.end());
      for (uint32_t sample = 0; sample < samples; ++sample) {
        evictAllCache(resources->cache());
        Measurement partialCold =
            runRequest(engine, driver, *executor, events, progress.get(),
                       requestId++, "partial_4k_cold", sample, partialPrompt);
        evictAllCache(resources->cache());
        Measurement partialSeed =
            runRequest(engine, driver, *executor, events, progress.get(),
                       requestId++, "partial_4k_seed", sample, partialBase);
        Measurement partialHit =
            runRequest(engine, driver, *executor, events, progress.get(),
                       requestId++, "partial_4k_hit", sample, partialPrompt);
        const uint32_t partialBoundary =
            ((partialBase.size() - 1) / kv::kPageTokens) *
            kv::kPageTokens;
        const uint64_t expectedPartialRows = expectedDraftContextRows(
            partialPrompt.size(), engine::kPrefillCheckpointTokens,
            partialBoundary);
        if (partialSeed.cacheStatus != "miss" ||
            partialHit.cacheStatus != "prefix_hit" ||
            partialHit.matchedTokens != partialBoundary ||
            partialHit.draftStateRestoreSkipped != 1 ||
            partialHit.draftContextRows != expectedPartialRows) {
          throw std::runtime_error(
              "4K partial-hit draft-window oracle failed: seed_status=" +
              partialSeed.cacheStatus + " hit_status=" +
              partialHit.cacheStatus +
              " matched=" + std::to_string(partialHit.matchedTokens) +
              " expected_matched=" + std::to_string(partialBoundary) +
              " restore_skipped=" +
              std::to_string(partialHit.draftStateRestoreSkipped) +
              " draft_rows=" + std::to_string(partialHit.draftContextRows) +
              " expected_draft_rows=" +
              std::to_string(expectedPartialRows));
        }
        partialHit.coldOutputMatch = partialCold.outputTokens == partialHit.outputTokens;
        measurements.push_back(std::move(partialCold));
        measurements.push_back(std::move(partialSeed));
        measurements.push_back(std::move(partialHit));
      }
    }

    // Resumes of a cached prefix that re-read a few rows, as a conversation's
    // next turn does from the replay state of the turn before: a seed of a
    // page and one token keeps its state at the page boundary, so a prompt of
    // the seed and `suffix` more tokens re-reads suffix + 1 rows over the
    // context of that boundary, 2K and 32K. Each context is seeded once; a
    // resume's own states lie past the seed's last token, where the next
    // resume's tokens differ.
    if (selected.resume) {
      constexpr std::array<uint32_t, 2> resumeContexts{2048, 32768};
      constexpr std::array<uint32_t, 8> resumeSuffixes{4, 19, 31, 32, 35, 47, 55, 63};
      for (const uint32_t context : resumeContexts) {
        // The longest resume, and the token it generates, past what the
        // memory plan holds on a Mac with less memory.
        if (context + 1 + resumeSuffixes.back() + 1 >= engineConfig.maxContext) {
          skippedLengths.push_back(context);
          continue;
        }
        const std::vector<uint32_t> seed = prompt(context + 1, uint64_t{context} << 32 | 0x524553554dULL);
        evictAllCache(resources->cache());
        const Measurement seeded = runRequest(engine, driver, *executor, events, progress.get(), requestId++,
                                              "resume_seed_" + std::to_string(context), 0, seed);
        if (seeded.cacheStatus != "miss")
          throw std::runtime_error("resume seed was not a cold miss: " + seeded.cacheStatus);
        for (uint32_t sample = 0; sample < samples; ++sample)
          for (const uint32_t suffix : resumeSuffixes) {
            std::vector<uint32_t> tokens = seed;
            const std::vector<uint32_t> more =
                prompt(suffix, (uint64_t{suffix} << 40) ^ (uint64_t{sample} << 32) ^ context ^ 0x5355464658ULL);
            tokens.insert(tokens.end(), more.begin(), more.end());
            Measurement result = runRequest(engine, driver, *executor, events, progress.get(), requestId++,
                                            "resume_" + std::to_string(context) + "_r" + std::to_string(suffix + 1),
                                            sample, std::move(tokens));
            if (result.cacheStatus != "prefix_hit" || result.matchedTokens != context)
              throw std::runtime_error("resume of " + std::to_string(suffix + 1) + " rows matched " +
                                       std::to_string(result.matchedTokens) + " tokens: " + result.cacheStatus);
            measurements.push_back(std::move(result));
          }
      }
    }

    // Cold prefills of one chunk of these rows, around where the prefill
    // FFN's Neural Engine split starts and where its program's functions step
    // (ops::AneFfn): a prompt of these tokens runs as one chunk, which
    // captures its replay point, the last 32-token page boundary before its
    // last token, inside it. Each prompt is unique and runs on an empty
    // cache.
    if (selected.shortPrompts) {
      constexpr std::array<uint32_t, 8> shortRows{480, 512, 544, 640, 672, 1024, 1536, 2016};
      for (uint32_t sample = 0; sample < samples; ++sample) {
        for (uint32_t rows : shortRows) {
          evictAllCache(resources->cache());
          std::this_thread::sleep_for(std::chrono::duration<double>(shortIdleSeconds));
          Measurement result = runRequest(
              engine, driver, *executor, events, progress.get(), requestId++, "short", sample,
              prompt(rows, (uint64_t{rows} << 32 | sample) ^ 0x53484f5254ULL));
          if (result.cacheStatus != "miss")
            throw std::runtime_error("short prompt of a " + std::to_string(rows) +
                                     "-row chunk was not a cold miss: " + result.cacheStatus);
          measurements.push_back(std::move(result));
        }
      }
    }

    // Greedy answers of 512 tokens to real requests (TranscriptPrompts.hpp),
    // alone and after long contexts of random tokens, each on an empty cache.
    // Their output tokens, unlike the other scenarios' counting or single
    // tokens after random ones, move with any change in the target's
    // arithmetic; backend_regression holds them identical between builds.
    if (selected.transcripts) {
      // Each case: a request and the random context tokens before it.
      constexpr std::array<std::pair<uint32_t, uint32_t>, 8> transcriptCases{
          {{0, 0}, {1, 0}, {2, 0}, {3, 0}, {4, 0}, {5, 0}, {0, 8192}, {3, 16384}}};
      for (uint32_t sample = 0; sample < samples; ++sample) {
        for (uint32_t index = 0; index < transcriptCases.size(); ++index) {
          const auto [request, context] = transcriptCases[index];
          std::vector<uint32_t> tokens = prompt(context, uint64_t{index} << 32 | 0x5452414e53ULL);
          const std::span<const uint32_t> question = prompts.transcripts[request];
          tokens.insert(tokens.end(), question.begin(), question.end());
          evictAllCache(resources->cache());
          Measurement result =
              runRequest(engine, driver, *executor, events, progress.get(), requestId++,
                         "transcript_" + std::to_string(index), sample, std::move(tokens), 512);
          if (result.cacheStatus != "miss")
            throw std::runtime_error("transcript request " + std::to_string(index) +
                                     " was not a cold miss: " + result.cacheStatus);
          measurements.push_back(std::move(result));
        }
      }
    }

    // The logits of the model's tokens after prefixes of greedy transcripts of
    // the real requests (TranscriptPrompts.hpp), 256 answer tokens each, 16
    // prefixes into each answer, or after the prefixes an earlier dump
    // scored: score-only requests whose score tokens are those tokens, each
    // cold (or after the earlier ones' KV, --logits-cache keep), logitsWidth
    // at once so that they prefill beside each other.
    if (selected.logits) {
      constexpr uint32_t kAnswerTokens = 256, kPrefixes = 16;
      LogitDump dump;
      if (logitsFrom) {
        dump = readLogitDump(*logitsFrom);
      } else {
        for (const std::span<const uint32_t> question : prompts.transcripts) {
          evictAllCache(resources->cache());
          const Measurement answer =
              runRequest(engine, driver, *executor, events, progress.get(), requestId++, "logits_answer", 0,
                         std::vector<uint32_t>(question.begin(), question.end()), kAnswerTokens);
          std::vector<uint32_t> &sequence = dump.sequences.emplace_back(question.begin(), question.end());
          sequence.insert(sequence.end(), answer.outputTokens.begin(), answer.outputTokens.end());
        }
        // Prefix by prefix across the sequences, so a group of score requests
        // holds as many sequences.
        for (uint32_t prefix = 0; prefix < kPrefixes; ++prefix)
          for (uint32_t sequence = 0; sequence < dump.sequences.size(); ++sequence) {
            const uint32_t question = static_cast<uint32_t>(prompts.transcripts[sequence].size());
            const uint32_t answered = static_cast<uint32_t>(dump.sequences[sequence].size()) - question;
            if (answered)
              dump.records.emplace_back(sequence, question + prefix * answered / kPrefixes);
          }
      }
      std::filesystem::create_directories(*logitsDirectory);
      writeLogitDump(*logitsDirectory, dump);
      // The model's tokens, not every row of its head: a head padded past its
      // tokens (Inkling 2's) sets the rows past them to -inf (logit_finish),
      // and the engine fails a score request whose logit is not finite.
      const uint32_t scoreColumns = std::visit(
          [](const auto &layout) { return layout.tokens(); }, config.model.target);
      std::vector<uint32_t> vocabulary(scoreColumns);
      std::iota(vocabulary.begin(), vocabulary.end(), 0u);
      std::ofstream logits(*logitsDirectory / "logits.f32", std::ios::binary | std::ios::trunc);
      for (size_t first = 0; first < dump.records.size(); first += logitsWidth) {
        const size_t count = std::min<size_t>(logitsWidth, dump.records.size() - first);
        if (!first || !logitsKeepCache)
          evictAllCache(resources->cache());
        for (size_t offset = 0; offset < count; ++offset) {
          const auto [sequence, prefix] = dump.records[first + offset];
          EngineRequest request;
          request.id = requestId + offset;
          request.prompt.assign(dump.sequences[sequence].begin(), dump.sequences[sequence].begin() + prefix);
          request.maxNewTokens = 0;
          request.scoreTokens = vocabulary;
          request.deadlineMilliseconds = milliseconds(Clock::now() + std::chrono::hours(2));
          engine.submit(std::move(request));
        }
        driver.untilIdle();
        for (size_t offset = 0; offset < count; ++offset) {
          if (logitsKeepCache)
            std::cerr << "backend-benchmark: logits record " << first + offset << " resumed from "
                      << events.get(requestId + offset).matchedTokens << " cached tokens\n";
          const std::vector<float> row = events.takeOptionLogits(requestId + offset);
          if (row.size() != vocabulary.size())
            throw std::runtime_error("a score request returned no row of the vocabulary");
          logits.write(reinterpret_cast<const char *>(row.data()),
                       static_cast<std::streamsize>(row.size() * sizeof(float)));
        }
        requestId += count;
      }
      if (!logits.flush())
        throw std::runtime_error("cannot write " + (*logitsDirectory / "logits.f32").string());
      std::cerr << "backend-benchmark: " << dump.records.size() << " logits rows in "
                << logitsDirectory->string() << '\n';
    }

    // A request lazily materializes a KV junction where its match ends past
    // its state at a branch point: another branch goes on below and holds a
    // state there, and the junction lies a draft window or more past the
    // state the request resumes from. Two prompts share a 7K prefix and then
    // diverge. State eviction deliberately leaves the Page32 graph intact.
    if (selected.context) {
      evictAllCache(resources->cache());
      const std::vector<uint32_t> lazyShared = prompt(7168, 0x4c415a594b56ULL);
      const auto lazyBranch = [&](uint64_t salt) {
        std::vector<uint32_t> branch = lazyShared;
        const std::vector<uint32_t> tail = prompt(2048, salt);
        branch.insert(branch.end(), tail.begin(), tail.end());
        return branch;
      };
      const std::vector<uint32_t> lazyPrompt = lazyBranch(0x4c415a5941ULL);
      Measurement lazySeed =
          runRequest(engine, driver, *executor, events, progress.get(),
                     requestId++, "lazy_seed", 0, lazyPrompt);
      evictAllCompositeState(resources->cache());
      // The repeat's match ends where its own chain does, so it plans no
      // junction: it replays the prompt and rebuilds its replay point, which
      // the next repeat restores.
      Measurement lazyChainEnd =
          runRequest(engine, driver, *executor, events, progress.get(),
                     requestId++, "lazy_chain_end", 0, lazyPrompt);
      Measurement lazyRepeat =
          runRequest(engine, driver, *executor, events, progress.get(),
                     requestId++, "lazy_repeat", 0, lazyPrompt);
      const uint32_t lazyReplayBoundary =
          ((lazyPrompt.size() - 1) / kv::kPageTokens) * kv::kPageTokens;
      if (lazySeed.cacheStatus != "miss" ||
          lazyChainEnd.cacheStatus != "miss" ||
          lazyChainEnd.junctionMaterializations != 0 ||
          lazyRepeat.matchedTokens != lazyReplayBoundary ||
          lazyRepeat.junctionMaterializations != 0) {
        throw std::runtime_error(
            "chain-end KV junction oracle failed: junctions=" +
            std::to_string(lazyChainEnd.junctionMaterializations) + "," +
            std::to_string(lazyRepeat.junctionMaterializations) + " " +
            lookups({lazySeed, lazyChainEnd, lazyRepeat}, lazyReplayBoundary));
      }
      // The other branch's match ends at the shared prefix, above the first
      // branch's replay point: it materializes the junction there, and a
      // third branch off the prefix restores from it.
      Measurement lazyMaterialize =
          runRequest(engine, driver, *executor, events, progress.get(),
                     requestId++, "lazy_materialize", 0,
                     lazyBranch(0x4c415a5942ULL));
      Measurement lazyReuse =
          runRequest(engine, driver, *executor, events, progress.get(),
                     requestId++, "lazy_reuse", 0, lazyBranch(0x4c415a5943ULL));
      const auto lazyBranchPoint = static_cast<uint32_t>(lazyShared.size());
      if (lazyMaterialize.junctionMaterializations != 1 ||
          lazyReuse.matchedTokens != lazyBranchPoint ||
          lazyReuse.junctionMaterializations != 0) {
        throw std::runtime_error(
            "branch KV junction oracle failed: junctions=" +
            std::to_string(lazyMaterialize.junctionMaterializations) + "," +
            std::to_string(lazyReuse.junctionMaterializations) + " " +
            lookups({lazyMaterialize, lazyReuse}, lazyBranchPoint));
      }
      lazyChainEnd.coldOutputMatch = lazySeed.outputTokens == lazyChainEnd.outputTokens;
      lazyRepeat.coldOutputMatch = lazySeed.outputTokens == lazyRepeat.outputTokens;
      measurements.push_back(std::move(lazySeed));
      measurements.push_back(std::move(lazyChainEnd));
      measurements.push_back(std::move(lazyRepeat));
      measurements.push_back(std::move(lazyMaterialize));
      measurements.push_back(std::move(lazyReuse));
    }

    // Shortest form that reads back as the same share.
    std::array<char, 32> share{};
    const auto written = std::to_chars(share.data(), share.data() + share.size(), ranAneFfnShare);
    std::cout << "{\"schema_version\":2,\"build_id\":\"" << SPLASH_BUILD_ID
              << "\",\"identity\":" << identity
              << ",\"ane_ffn_share\":" << std::string_view(share.data(), written.ptr - share.data())
              << ",\"ane_ffn_minimum_rows\":" << ranAneFfnMinimumRows
              << ",\"geometry\":{\"prefill_rows\":"
              << model::ExecutionLimits::prefillTokenBudget
              << ",\"verify_rows\":" << model::ExecutionLimits::draftQueryRows
              << ",\"batch_width\":" << lanes
              << ",\"kv_block_tokens\":"
              << kv::kPageTokens
              << "},\"start_wait_ms\":" << startWaitMilliseconds
              << ",\"warmup\":{\"prefill_2048_wall_ms\":"
              << prefillWarmup.wallSeconds * 1000.0
              << ",\"prefill_2048_gpu_ms\":"
              << prefillWarmupGpuMilliseconds
              << ",\"decode_widths\":[";
    for (size_t index = 0; index < warmedWidths.size(); ++index)
      std::cout << (index ? "," : "") << warmedWidths[index];
    std::cout << "],\"decode_wall_ms\":[";
    for (size_t index = 0; index < decodeWarmupWall.size(); ++index) {
      if (index)
        std::cout << ',';
      std::cout << decodeWarmupWall[index];
    }
    std::cout << "],\"decode_gpu_ms\":[";
    for (size_t index = 0; index < decodeWarmupGpu.size(); ++index) {
      if (index)
        std::cout << ',';
      std::cout << decodeWarmupGpu[index];
    }
    std::cout << "]},\"decode_throughput\":{\"prompt_tokens\":"
              << decodeThroughputPrompt.size()
              << ",\"prompt_sha256\":\"" << tokensSha256(decodeThroughputPrompt)
              << "\",\"prompt_source\":\"" << prompts.source
              << "\",\"output_tokens_per_lane\":64,\"samples\":[";
    for (size_t index = 0; index < decodeThroughput.size(); ++index) {
      if (index)
        std::cout << ',';
      const DecodeThroughputMeasurement &value = decodeThroughput[index];
      std::cout << "{\"width\":" << value.width
                << ",\"sample\":" << value.sample
                << ",\"output_tokens\":" << value.outputTokens
                << ",\"decode_output_tokens\":" << value.decodeOutputTokens
                << ",\"decode_batches\":" << value.decodeBatches
                << ",\"drafted_tokens\":" << value.draftedTokens
                << ",\"accepted_draft_tokens\":"
                << value.acceptedDraftTokens
                << ",\"output_tokens_per_lane_batch\":"
                << value.outputTokensPerLaneBatch
                << ",\"draft_acceptance_rate\":"
                << value.draftAcceptanceRate
                << ",\"output_token_hash\":\""
                << tokenSequenceHash(value.firstLaneOutputTokens) << '"'
                << ",\"request_wall_ms\":"
                << value.requestWallMilliseconds
                << ",\"prefill_wall_ms\":"
                << value.prefillWallMilliseconds
                << ",\"prefill_gpu_ms\":"
                << value.prefillGpuMilliseconds
                << ",\"decode_wall_ms\":" << value.decodeWallMilliseconds
                << ",\"decode_gpu_ms\":"
                << value.decodeGpuMilliseconds
                << ",\"aggregate_request_wall_tokens_per_second\":"
                << value.aggregateRequestWallTokensPerSecond
                << ",\"aggregate_decode_wall_tokens_per_second\":"
                << value.aggregateDecodeWallTokensPerSecond
                << ",\"aggregate_gpu_tokens_per_second\":"
                << value.aggregateGpuTokensPerSecond << '}';
    }
    // The context the engine served, the automatic one whatever split the
    // round ran (engine::AneFfnOutcome::context) unless --max-context gave
    // it, and the one its memory plan holds without the Neural Engine split,
    // and its elastic state/KV budget and the split's.
    const engine::EngineMemoryBreakdown &plan = resources->memoryPlan().breakdown();
    std::cout << "]},\"max_context_tokens\":" << engineConfig.maxContext
              << ",\"no_ane_context_tokens\":" << resources->aneFfnOutcome().contextWithout
              << ",\"dynamic_budget_bytes\":" << plan.dynamicBudgetBytes
              << ",\"ane_ffn_bytes\":" << plan.aneFfnBytes
              << ",\"skipped_context_lengths\":[";
    for (size_t index = 0; index < skippedLengths.size(); ++index)
      std::cout << (index ? "," : "") << skippedLengths[index];
    std::cout << "],\"measurements\":[";
    for (size_t index = 0; index < measurements.size(); ++index)
      emitMeasurement(measurements[index], index == 0);
    const engine::EngineSnapshot snapshot = engine.snapshot();
    std::cout << "],\"performance_pass\":"
              << (performanceFailures.empty() ? "true" : "false")
              << ",\"performance_failures\":[";
    for (size_t index = 0; index < performanceFailures.size(); ++index) {
      if (index)
        std::cout << ',';
      std::cout << '"' << performanceFailures[index] << '"';
    }
    std::cout << "],\"final\":{\"cache_hits\":" << snapshot.cacheHits
              << ",\"cold_misses\":" << snapshot.coldMisses
              << ",\"reused_tokens\":" << snapshot.reusedTokens
              << ",\"kv_pages_cache\":" << snapshot.resources.pool.pagesPrefix
              << ",\"state_entries\":" << snapshot.resources.stateCache.entries
              << "}}\n";
    if (progress)
      progress->finish(performanceFailures.size());
    return performanceFailures.empty() ? 0 : 1;
  } catch (const std::exception &error) {
    if (progress)
      progress->fail();
    std::cerr << "backend-benchmark: " << error.what() << '\n';
    return 1;
  }
}
