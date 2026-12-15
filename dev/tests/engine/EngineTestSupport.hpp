#pragma once

// What the engine tests of several areas share: the event sink they read,
// requests, the loops that tick an engine, and their common fixtures.

#include "GovernedHost.hpp"
#include "TestCache.hpp"
#include "TestChecks.hpp"
#include "TestEngine.hpp"
#include "TestExecutor.hpp"
#include "TestKvPool.hpp"
#include "TestKvTier.hpp"
#include "engine/Engine.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace splash::test {

class Events final : public engine::EngineEventSink {
public:
  void batchCompleted(WorkKind kind, uint32_t, uint32_t, uint32_t,
                      uint32_t drafted, uint32_t accepted, double,
                      double cycleMilliseconds) override {
    cycles.emplace_back(kind, cycleMilliseconds);
    draftedTokens += drafted;
    acceptedDraftTokens += accepted;
  }
  void started(uint64_t requestId, const engine::StartFound &found, uint32_t) override {
    startIds.push_back(requestId);
    starts.push_back(found.matchedPromptTokens);
    startsFound.push_back(found);
  }
  void promptProgress(uint64_t id, uint32_t processed) override {
    progress[id].push_back(processed);
  }
  void promptLogprobs(uint64_t id, uint32_t startPosition,
                      std::span<const TokenLogprob> logprobs) override {
    for (uint32_t i = 0; i < logprobs.size(); ++i)
      promptLogprobPositions[id].push_back(startPosition + i);
  }
  void tokens(uint64_t id, std::span<const uint32_t> values,
              std::span<const TokenLogprob> logprobs = {}) override {
    emitted += values.size();
    if (clock)
      tokenTimes[id].push_back(clock());
    auto &transcript = outputs[id];
    transcript.insert(transcript.end(), values.begin(), values.end());
    if (!logprobs.empty()) {
      auto &recorded = outputLogprobs[id];
      recorded.insert(recorded.end(), logprobs.begin(), logprobs.end());
    }
  }
  void firstTokenParts(uint64_t id, const engine::TtftParts &parts) override { ttftParts[id] = parts; }
  void maskRequested(const ModelMaskRequest &request) override {
    maskRequests.emplace_back(request.requestId, request.simulationTokens);
  }
  void pixelsRequested(uint64_t id, std::span<const uint32_t> spans) override {
    pixelRequests.emplace_back(id, std::vector<uint32_t>(spans.begin(), spans.end()));
  }
  void completed(uint64_t id, engine::EngineFinishReason reason, bool bounded, uint32_t prompt,
                 uint32_t completion, uint32_t deduplicated,
                 std::span<const float>, const engine::SpeculativeCounts &speculation) override {
    ++completedCount;
    reasons[id] = reason;
    if (bounded)
      boundedIds.push_back(id);
    usage[id] = {prompt, completion};
    deduplicatedTokens[id] = deduplicated;
    speculativeCounts[id] = speculation;
  }
  void failed(uint64_t, engine::LaneOutcome outcome, std::string message,
              uint32_t retryAfterSeconds, engine::CapacityShortfall capacity) override {
    ++failedCount;
    if (outcome == engine::LaneOutcome::CapacityExhausted)
      ++capacityExhaustedCount;
    const engine::LaneOutcomeWire wire = engine::laneOutcomeWire(outcome);
    failures.emplace_back(wire.code);
    failureDetails.emplace_back(std::move(message), wire.retryable);
    retryAfters.push_back(retryAfterSeconds);
    capacities.push_back(capacity);
  }

  // With a clock, the time of each request's token events.
  std::function<double()> clock;
  std::unordered_map<uint64_t, std::vector<double>> tokenTimes;
  // What held each request before its first token (the rest left out).
  std::unordered_map<uint64_t, engine::TtftParts> ttftParts;
  std::unordered_map<uint64_t, std::vector<uint32_t>> progress;
  std::unordered_map<uint64_t, std::vector<uint32_t>> promptLogprobPositions;
  // The matched prompt tokens of each start, zero for a cold one.
  std::vector<uint32_t> starts;
  // What each start found in the cache, in order.
  std::vector<engine::StartFound> startsFound;
  std::vector<uint64_t> startIds;
  std::unordered_map<uint64_t, std::vector<uint32_t>> outputs;
  std::unordered_map<uint64_t, std::vector<TokenLogprob>> outputLogprobs;
  std::unordered_map<uint64_t, std::pair<uint32_t, uint32_t>> usage;
  std::unordered_map<uint64_t, engine::EngineFinishReason> reasons;
  // The requests that ended at a bound of the engine's own.
  std::vector<uint64_t> boundedIds;
  std::unordered_map<uint64_t, uint32_t> deduplicatedTokens;
  std::unordered_map<uint64_t, engine::SpeculativeCounts> speculativeCounts;
  std::vector<std::string> failures;
  std::vector<std::pair<std::string, bool>> failureDetails;
  // When each failure said a retry may succeed, in seconds.
  std::vector<uint32_t> retryAfters;
  // What each failure that cannot fit even alone lacked, and what fits.
  std::vector<engine::CapacityShortfall> capacities;
  uint32_t emitted = 0;
  uint32_t completedCount = 0;
  uint32_t failedCount = 0;
  uint32_t capacityExhaustedCount = 0;
  std::vector<std::pair<uint64_t, std::vector<uint32_t>>> maskRequests;
  // Each request's asks for its images' pixels, by span index.
  std::vector<std::pair<uint64_t, std::vector<uint32_t>>> pixelRequests;
  // Each completed command's kind and engine cycle.
  std::vector<std::pair<WorkKind, double>> cycles;
  // The draft tokens of every completed command, as /status sums them.
  uint32_t draftedTokens = 0;
  uint32_t acceptedDraftTokens = 0;
};

// Every submitted request has ended and no command is in flight.
inline bool idle(const engine::Engine &engine) {
  const engine::EngineSnapshot counts = engine.snapshot();
  return counts.submitted ==
             counts.completed + counts.cancelled + counts.timedOut + counts.failed &&
         !engine.commandInFlight();
}

inline engine::EngineRequest request(uint64_t id, const std::vector<uint32_t> &prompt) {
  engine::EngineRequest result;
  result.id = id;
  result.prompt = prompt;
  result.maxNewTokens = 1;
  result.deadlineMilliseconds = 10000;
  return result;
}

// Every engine test holds the engine to PageStorage's rule: no extent is
// released while a command is in flight.
inline void guardReleases(test::TestKvStorage &storage, const engine::Engine &engine) {
  storage.commandInFlight = [&engine] { return engine.commandInFlight(); };
}

// Ticks until every prompt (65 tokens of its request id) has published a
// state, then holds a lookup on each, which keeps its state resident.
inline std::vector<engine::CacheLookup> runUntilStatesHeld(engine::Engine &engine, engine::Cache &cache,
                                                           std::initializer_list<uint64_t> ids) {
  for (double now = 1; now < 100 && cache.snapshot().stateCache.entries < ids.size(); ++now)
    static_cast<void>(engine.tick(now));
  require(cache.snapshot().stateCache.entries == ids.size(), "the prompts did not publish states");
  std::vector<engine::CacheLookup> held;
  for (uint64_t id : ids)
    held.push_back(cache.lookup(std::vector<uint32_t>(65, static_cast<uint32_t>(id)), {}));
  return held;
}

// The block of the state `length` tokens into `tokens`, or 0: the state a
// prompt that goes on past it resumes from, if one resumes there.
inline uint64_t stateAt(engine::Cache &cache, const std::vector<uint32_t> &tokens, uint32_t length) {
  std::vector<uint32_t> probe(tokens.begin(), tokens.begin() + length);
  probe.push_back(9);
  const engine::CacheLookup lookup = cache.lookup(probe, {});
  return lookup.resumeBoundary() == length ? lookup.state->kvBlock() : 0;
}

inline void runUntilIdle(engine::Engine &engine) {
  for (uint32_t step = 0; step < 32 && !idle(engine); ++step) {
    static_cast<void>(engine.tick(step + 1));
  }
  require(idle(engine), "engine did not reach idle");
}

// Ticks on from `now` until done() holds.
inline void tickUntil(engine::Engine &engine, double &now, const std::function<bool()> &done,
                      const char *message) {
  for (uint32_t step = 0; step < 1000 && !done(); ++step)
    static_cast<void>(engine.tick(now++));
  require(done(), message);
}

// The states a request's prefill steps captured, as (boundary, end of the
// step) pairs.
inline std::vector<std::pair<uint32_t, uint64_t>> capturedStates(const Executor &executor,
                                                                 uint64_t requestId) {
  std::vector<std::pair<uint32_t, uint64_t>> result;
  for (const Executor::Capture &capture : executor.captures)
    if (capture.requestId == requestId)
      result.emplace_back(capture.tokens, capture.end);
  return result;
}

inline engine::EngineRequest constrainedRequest(uint64_t id, double deadline = 10'000.0) {
  engine::EngineRequest value = request(id, {1});
  value.maxNewTokens = 2;
  value.constraint = ConstraintMode::TokenMask;
  value.deadlineMilliseconds = deadline;
  return value;
}

// A Spilling fixture's storage: its pages and the bytes of a Full and an
// Index page; and the pages of a prefill group, two of which a Spill lane
// keeps Full beside its dense history and window (SpillGeometry).
struct SpillPages final {
  uint32_t count = 256;
  uint64_t fullBytes = 100, indexBytes = 10;
  uint32_t groupPages = 4;
};

// An engine whose requests may spill (EngineConfig::spill): Full pages of 100
// bytes and Index pages of 10 unless `pages` says, four to an extent unless
// `extent` says, the Index runway allocated; a tier of 100-byte slots whose
// quota, active KV's limit included, holds `slots`; a dense history and a
// window of a page each. With `always` every request spills, its pages
// moving to the index form as their copies land; otherwise placement
// decides, a Spill request's pages staying Full until a claim releases them,
// and a request that cannot spill starting Resident within
// `residentTokens` (by default those of `residentKvBytes`). Decode runs to
// each request's output limit. A governed fixture's KV extents and the
// model's state buffers allocate through its GovernedHost, whose limit
// limit() sets.
struct Spilling {
  // The pages of an extent, of a type of its own for a call to name.
  struct Extent final {
    uint32_t pages;
  };
  struct Governed final {};
  using Pages = SpillPages;
  // `shape` sets what one of the model's prefill commands may hold
  // (Executor::groupRows, passes), which the engine takes as it is built;
  // `resourceWait` is the engine's resource wait limit, and
  // `residentTokensBeside` the KV the memory plan holds a lone request beside
  // its images (EngineConfig::residentTokensBeside), none checking none.
  explicit Spilling(uint32_t slots, bool always = true, uint64_t residentKvBytes = 100'000,
                    uint32_t residentTokens = 0, Extent extent = {4}, const std::function<void(Executor &)> &shape = {},
                    const GovernorLimits &limits = {}, bool governed = false, Pages pages = {},
                    double resourceWait = engine::kResourceWaitTimeoutMilliseconds,
                    std::function<uint64_t(uint64_t)> residentTokensBeside = {})
      : storage(pages.count, pages.fullBytes, extent.pages, pages.indexBytes),
        budget(std::make_shared<model::DiskBudget>(uint64_t{slots} * 100, [this] { return now; })),
        cache(pool, &tier, budget, engine::CacheSpillPolicy{1, 1, always}),
        host(limits),
        engine((shape ? shape(model) : void(),
                config(always,
                       residentTokens ? residentTokens
                                      : static_cast<uint32_t>(residentKvBytes / 100 * engine::KvCache::pageTokens),
                       host, pages, resourceWait, std::move(residentTokensBeside))),
               cache, model, events) {
    tier.budget = budget;
    tier.transferLimit = 1024;
    {
      // A governed runway is the start's, under its Floor claim.
      std::optional<ClaimScope> start;
      if (governed) {
        host.through(storage);
        host.bookStates(model);
        start.emplace(host.governor, engine::ClaimClass::Floor);
      }
      require(static_cast<bool>(pool.fillRunway(kv::PageForm::Index)), "the Index runway was not allocated");
    }
    guardReleases(storage, engine);
    model.decodeFinishes = false;
  }

  // A governed fixture, its governor's limit kGovernedLimitBytes.
  explicit Spilling(Governed, uint32_t slots, bool always = true, Extent extent = {4},
                    const std::function<void(Executor &)> &shape = {})
      : Spilling(slots, always, 100'000, 0, extent, shape, {.limitBytes = kGovernedLimitBytes}, true) {}
  static constexpr uint64_t kGovernedLimitBytes = 1ULL << 20;

  static engine::EngineConfig config(bool always, uint32_t residentTokens, GovernedHost &host, Pages pages = {},
                                     double resourceWait = engine::kResourceWaitTimeoutMilliseconds,
                                     std::function<uint64_t(uint64_t)> residentTokensBeside = {}) {
    engine::EngineConfig result = host.connect({.resourceWaitTimeoutMilliseconds = resourceWait});
    result.spill = {.capable = true,
                    .always = always,
                    .denseTokens = engine::KvCache::pageTokens,
                    .geometry = geometry(residentTokens, pages)};
    result.residentTokensBeside = std::move(residentTokensBeside);
    return result;
  }
  static engine::SpillGeometry geometry(uint32_t residentTokens, Pages pages = {}) {
    return {.fullPageBytes = pages.fullBytes,
            .indexPageBytes = pages.indexBytes,
            .slotBytes = 100,
            .residentTokens = residentTokens,
            .densePages = 1,
            .windowPages = 1,
            .groupPages = pages.groupPages};
  }
  // A request whose prompt is `pages` whole pages of `token` and one token
  // more, which may generate `output` tokens.
  static engine::EngineRequest prompt(uint64_t id, uint32_t token, uint32_t pages, uint32_t output) {
    engine::EngineRequest result =
        request(id, std::vector<uint32_t>(pages * engine::KvCache::pageTokens + 1, token));
    result.maxNewTokens = output;
    return result;
  }
  // Ticks on, landing the tier's transfers after each tick, until done().
  void runUntil(const std::function<bool()> &done, const char *message) {
    for (uint32_t step = 0; step < 2000 && !done(); ++step) {
      static_cast<void>(engine.tick(now++));
      tier.complete();
    }
    require(done(), message);
  }
  void runUntilIdle() {
    runUntil([&] { return idle(engine); }, "the requests did not end");
  }
  // An ungoverned fixture's Spill lane, whose reads take no memory, grows at
  // the memory wall, the pool holding no more Full extents than it does now,
  // until its growth has released some of its pages whose copies landed in
  // place: it then holds Index pages, and the wall goes.
  void releaseAtTheWall(uint64_t id) {
    const auto wall = static_cast<uint32_t>(storage.allocatedBytes() / storage.bytesPerPage(kv::PageForm::Full));
    const uint32_t budget = std::exchange(storage.budgetPages, wall);
    runUntil([&] { return cache.holdsIndexPages(id); }, "the lane released none of its pages at the wall");
    storage.budgetPages = budget;
  }
  // A governed fixture's engine may hold `bytes` in all: other memory
  // (FakeMemory's holder "limit") takes the rest of its governor's limit.
  void limit(uint64_t bytes) {
    const uint64_t held = host.memory.held("limit");
    const uint64_t wanted = kGovernedLimitBytes - std::min(bytes, kGovernedLimitBytes);
    if (wanted > held)
      host.memory.hold("limit", wanted - held);
    else
      host.memory.release("limit", held - wanted);
  }
  // What a governed fixture's engine holds: all FakeMemory counts but that;
  // and the room its limit leaves.
  [[nodiscard]] uint64_t held() const { return host.memory.total() - host.memory.held("limit"); }
  [[nodiscard]] uint64_t room() const { return kGovernedLimitBytes - std::min(kGovernedLimitBytes, host.memory.total()); }
  // The slots the quota of active KV keeps for commitments now.
  [[nodiscard]] uint64_t committedSlots() const { return budget->committedBytes() / 100; }
  void allowSpillWrites(bool allowed) {
    tier.writeLimits[static_cast<size_t>(engine::WriteClass::Spill)] = allowed ? 32 : 0;
  }

  test::TestKvStorage storage;
  engine::KvPool pool{storage, 0};
  test::TestKvTier tier;
  std::shared_ptr<model::DiskBudget> budget;
  engine::Cache cache;
  Executor model;
  Events events;
  // The host as the governor sees it: ample until a test pauses it.
  GovernedHost host;
  engine::Engine engine;
  double now = 1;
};

// Caches `count` one-page blocks, each under a state written to disk: their
// pages stay resident, and evicting one starts a demotion whose page comes
// back when the copy lands.
inline void cacheBlocksUnderDiskStates(engine::Cache &cache, uint32_t count) {
  auto transfer = std::make_shared<OffloadControl>();
  transfer->ready = true;
  for (uint64_t id = 900; id < 900 + count; ++id) {
    std::vector<uint32_t> prompt(32, static_cast<uint32_t>(id));
    cache.beginRequest(id);
    require(cache.ensureTokens(id, 32).granted(), "fixture KV failed");
    const auto block = test::publishBlocks(cache, id, prompt, 32);
    cache.publishCompositeState(block, std::make_shared<OffloadState>(transfer), false);
    cache.endRequest(id);
    require(stateStep(cache).gave() && cache.pollTransfers(), "state was not demoted");
  }
}

// States reach the disk tier by demotion only: the fixture publishes a RAM
// state and reclaims it while nothing else is in RAM.
inline void demoteState(engine::Cache &cache, uint64_t block) {
  auto transfer = std::make_shared<OffloadControl>();
  transfer->ready = true;
  cache.publishCompositeState(block, std::make_shared<OffloadState>(transfer), false);
  require(stateStep(cache).gave() && cache.pollTransfers() &&
              cache.snapshot().stateCache.bytes == 0,
          "fixture state did not move to disk");
}

} // namespace splash::test
