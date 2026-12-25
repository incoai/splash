// The idle release waits for the restore points to reach the SSD cache, in a
// persistent or a temporary tier, so the drain of a released engine takes
// only units whose copies landed and the next turn reads its prefix back; a
// release request still frees the weights at once.

#include "EngineHarness.hpp"
#include "EngineTestSupport.hpp"
#include "TestChecks.hpp"
#include "TestEngine.hpp"
#include "TestKvTier.hpp"
#include "TestRegistry.hpp"
#include "TestWriteBudget.hpp"
#include "engine/Engine.hpp"
#include "engine/WriteBehind.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <numeric>
#include <vector>

using namespace splash;
using namespace splash::engine;
using splash::test::require;
using splash::test::Weights;

namespace {

using splash::test::HarnessOptions;
using splash::test::TierOptions;
using splash::test::idle;

// Drives ticks, moving the clock a millisecond between them, as the memory
// rules tests do after a release: a restore takes one image a tick, and a
// tick at the same instant that changes nothing would trip the harness's
// spin check.
template <typename Harness>
void driveUntilIdle(Harness &harness) {
  for (uint32_t step = 0; step < 20'000 && !idle(harness.engine); ++step) {
    static_cast<void>(harness.tick());
    harness.advanceTo(harness.now() + 1.0);
    if (harness.tier)
      harness.tier->complete();
  }
  require(idle(harness.engine), "the request did not finish");
}

constexpr uint32_t kPromptTokens = 2100;
constexpr double kIdleReleaseMilliseconds = 1000.0;
// A transfer lands a page a second, so a point's copy is in flight for
// seconds, longer than the idle release's wait.
constexpr double kSlowBytesPerMillisecond = 1.0;

std::vector<uint32_t> promptOf(uint32_t tokens, uint32_t base = 10'000) {
  std::vector<uint32_t> prompt(tokens);
  std::iota(prompt.begin(), prompt.end(), base);
  return prompt;
}

// An engine with weights on an idle release and a slow tier, its first
// request done and the idle period begun, so that the next releaseIdleWeights
// is due. The request's end published a restore point, which the slow tier
// has not copied yet.
template <bool persistent>
struct ReleasedFixture {
  Weights weights;
  test::EngineHarness harness;

  explicit ReleasedFixture(double idleReleaseMilliseconds = kIdleReleaseMilliseconds)
      : harness([&] {
          HarnessOptions options{.pages = 256};
          options.engine.weights = WeightResidencyConfig{
              .weights = &weights,
              .admit = [](uint64_t, const std::function<void()> &allocate) -> metal::AllocationResult {
                allocate();
                return {};
              },
              .idleReleaseMilliseconds = idleReleaseMilliseconds};
          options.tier = TierOptions{.capacity = 256, .transferLimit = 4,
                                     .bytesPerMillisecond = kSlowBytesPerMillisecond, .persistent = persistent};
          return std::move(options);
        }()) {
    harness.model.keptTier = std::make_shared<test::OffloadControl>();
    harness.model.keptTier->ready = true;
    EngineRequest first = harness.request(1, promptOf(kPromptTokens));
    first.maxNewTokens = 4;
    first.deadlineMilliseconds = 1e9;
    harness.engine.submit(std::move(first));
    harness.runUntilIdle();
    static_cast<void>(harness.tick());
    harness.advanceTo(harness.now() + kIdleReleaseMilliseconds);
    static_cast<void>(harness.tick());
    require(harness.engine.snapshot().writeBehind.waiting > 0,
            "the first request did not publish a restore point");
  }

  // Asks for the idle release, landing transfers between asks, until it
  // releases or `attempts` asks pass.
  bool releaseUntil(uint32_t attempts = 32) {
    for (uint32_t attempt = 0; attempt < attempts; ++attempt) {
      if (harness.engine.releaseIdleWeights(harness.now()))
        return true;
      harness.advanceTo(harness.now() + 5000.0);
      static_cast<void>(harness.tick());
      if (harness.tier)
        harness.tier->complete();
    }
    return false;
  }
};

// A due idle release keeps the weights held while a restore point's copy is
// in flight, in a temporary tier (whose copies a clean stop never writes) and
// in a persistent one, and releases once the copy lands.
template <bool persistent>
void testIdleReleaseWaitsForTheCopy() {
  ReleasedFixture<persistent> fixture;
  require(!fixture.harness.engine.releaseIdleWeights(fixture.harness.now()) &&
              !fixture.weights.released(),
          "the idle release released the weights while a restore point's copy was in flight");
  require(fixture.releaseUntil() && fixture.weights.released(),
          "the idle release did not release the weights once the copy landed");
}

void testIdleReleaseWaitsForTheTemporaryCopy() { testIdleReleaseWaitsForTheCopy<false>(); }
void testIdleReleaseWaitsForThePersistentCopy() { testIdleReleaseWaitsForTheCopy<true>(); }

// After the eventual release the next turn reads its prefix back, from the
// SSD cache's copy, instead of prefilling it again.
void testPrefixReuseAfterTheEventualRelease() {
  ReleasedFixture<true> fixture;
  require(fixture.releaseUntil() && fixture.weights.released(),
          "the idle release did not release the weights");
  std::vector<uint32_t> next = promptOf(kPromptTokens);
  next.push_back(999'999);
  EngineRequest turn = fixture.harness.request(2, next);
  turn.maxNewTokens = 4;
  turn.deadlineMilliseconds = 1e9;
  fixture.harness.engine.submit(std::move(turn));
  driveUntilIdle(fixture.harness);
  require(fixture.harness.events.startsFound.size() == 2 &&
              fixture.harness.events.startsFound.back().prefixTokens > 0 &&
              fixture.harness.events.startsFound.back().matchedPromptTokens > 0,
          "the turn after the release did not read its prefix back");
}

// A request that arrives while the flush is pending runs on the held weights;
// the release stays deferred until it is idle again.
void testARequestDuringThePendingFlush() {
  ReleasedFixture<false> fixture;
  require(!fixture.harness.engine.releaseIdleWeights(fixture.harness.now()) &&
              !fixture.weights.released(),
          "the idle release released the weights while a restore point's copy was in flight");
  std::vector<uint32_t> next = promptOf(kPromptTokens);
  next.push_back(999'999);
  EngineRequest turn = fixture.harness.request(2, next);
  turn.maxNewTokens = 4;
  turn.deadlineMilliseconds = 1e9;
  fixture.harness.engine.submit(std::move(turn));
  fixture.harness.runUntilIdle();
  require(!fixture.weights.released() && fixture.harness.events.completedCount == 2,
          "the request during the pending flush did not finish on the held weights");
  fixture.harness.advanceTo(fixture.harness.now() + kIdleReleaseMilliseconds);
  static_cast<void>(fixture.harness.tick());
  require(fixture.releaseUntil() && fixture.weights.released(),
          "the idle release did not release the weights once the engine was idle again");
}

// A release request with the idle release off frees the weights at once,
// without waiting for a restore point's copy: only the idle release waits.
void testExplicitReleaseWithIdleReleaseOff() {
  ReleasedFixture<false> fixture(1e18);
  require(fixture.harness.engine.snapshot().writeBehind.waiting > 0,
          "the first request did not publish a restore point");
  require(fixture.harness.engine.releaseWeights() && fixture.weights.released(),
          "a release request did not free the weights at once with the idle release off");
}

// With the write budget spent the tier takes no writes, so the idle release
// goes at once and drops the waiting points, as documented.
void testIdleReleaseGoesAtOnceWithASpentWriteBudget() {
  test::WriteBudget budget;
  Weights weights;
  HarnessOptions options{.pages = 256};
  options.engine.weights = WeightResidencyConfig{
      .weights = &weights,
      .admit = [](uint64_t, const std::function<void()> &allocate) -> metal::AllocationResult {
        allocate();
        return {};
      },
      .idleReleaseMilliseconds = kIdleReleaseMilliseconds};
  options.tier = TierOptions{.capacity = 256, .transferLimit = 4,
                             .bytesPerMillisecond = kSlowBytesPerMillisecond, .persistent = true};
  options.writeBudget = budget.budget;
  test::EngineHarness harness(std::move(options));
  if (harness.tier)
    harness.tier->budget = budget.budget;
  harness.model.keptTier = std::make_shared<test::OffloadControl>();
  harness.model.keptTier->ready = true;
  EngineRequest first = harness.request(1, promptOf(kPromptTokens));
  first.maxNewTokens = 4;
  first.deadlineMilliseconds = 1e9;
  harness.engine.submit(std::move(first));
  harness.runUntilIdle();
  static_cast<void>(harness.tick());
  budget.spend();
  harness.advanceTo(harness.now() + kIdleReleaseMilliseconds);
  static_cast<void>(harness.tick());
  require(harness.engine.snapshot().writeBehind.waiting > 0,
          "the first request did not publish a restore point");
  require(harness.engine.releaseIdleWeights(harness.now()) && weights.released(),
          "the idle release did not go at once with the write budget spent");
}

} // namespace

std::span<const test::TestCase> releaseCacheTests() {
  static constexpr test::TestCase kTests[] = {
      {"testIdleReleaseWaitsForTheTemporaryCopy", testIdleReleaseWaitsForTheTemporaryCopy},
      {"testIdleReleaseWaitsForThePersistentCopy", testIdleReleaseWaitsForThePersistentCopy},
      {"testPrefixReuseAfterTheEventualRelease", testPrefixReuseAfterTheEventualRelease},
      {"testARequestDuringThePendingFlush", testARequestDuringThePendingFlush},
      {"testExplicitReleaseWithIdleReleaseOff", testExplicitReleaseWithIdleReleaseOff},
      {"testIdleReleaseGoesAtOnceWithASpentWriteBudget", testIdleReleaseGoesAtOnceWithASpentWriteBudget},
  };
  return kTests;
}
