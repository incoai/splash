#include "EngineHarness.hpp"
#include "EngineTestSupport.hpp"
#include "GovernedHost.hpp"
#include "MemoryPasses.hpp"
#include "TestCache.hpp"
#include "TestChecks.hpp"
#include "TestEngine.hpp"
#include "TestExecutor.hpp"
#include "TestKvPool.hpp"
#include "TestKvTier.hpp"
#include "TestRegistry.hpp"
#include "TestWriteBudget.hpp"
#include "engine/Engine.hpp"

#include <algorithm>
#include <ranges>
#include <array>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <utility>

using namespace splash;
using namespace splash::engine;
using namespace splash::test;

namespace {

constexpr std::string_view testArea = "disk";

// With no cache slot a state goes straight to disk, one write at a time, and the next lane restores it; a rolling
// checkpoint goes to disk the same way.
TEST(StateWithoutACacheSlotGoesToDisk) {
  test::BareEngine bare(1024);
  auto &[storage, pool, cache, executor, events, engine] = bare;
  executor.deniedReservations = 1000;
  executor.stateTier = std::make_shared<OffloadControl>();
  executor.decodeFinishes = false;
  const std::vector<uint32_t> first(65, 1);
  engine.submit(request(1, first, {.output = 4}));
  double now = 1;
  tickUntil(engine, now, "the first lane did not publish its state",
            [&] { return engine.snapshot().diskStatePublications == 1; });
  auto counters = engine.snapshot();
  auto states = cache.snapshot().stateCache;
  require(executor.diskSnapshots == 1 && counters.replayStatePublications == 1 && counters.diskStatePublications == 1 &&
              counters.replayStatePublicationFailures == 0 && counters.recycledStatePublications == 0 &&
              states.entries == 1 && states.bytes == 0 && states.diskBytes == 64 && states.offloads == 1,
          "the state did not go straight to disk");
  // The write is still in flight: the next boundary finds the staging buffer busy and is not retried.
  engine.submit(request(2, std::vector<uint32_t>(65, 2)));
  tickUntil(engine, now, "the second lane did not reach its boundary",
            [&] { return engine.snapshot().replayStatePublicationFailures == 1; });
  require(events.completedCount == 0, "the first lane ended before the second boundary");
  runUntilIdle(engine);
  counters = engine.snapshot();
  require(executor.diskSnapshots == 1 && counters.diskStatePublications == 1 &&
              counters.replayStatePublicationFailures == 1 && events.completedCount == 2 && events.failedCount == 0,
          "a second write started beside the one in flight");
  executor.stateTier->ready = true;
  static_cast<void>(engine.tick(1000));
  states = cache.snapshot().stateCache;
  require(states.entries == 1 && states.diskBytes == 64 && states.offloadFailures == 0, "the write did not land");
  // The prefix comes back from disk.
  engine.submit(request(3, first));
  static_cast<void>(engine.tick(1001));
  require(executor.diskReads == 1 && executor.prefillRows == 130, "the disk state was not read");
  executor.restoreControl->ready = true;
  runUntilIdle(engine);
  require(executor.restored == 64 && executor.prefillRows == 131 && events.starts.back() == 64 &&
              events.failedCount == 0,
          "the prefix was not restored from the disk state");
  // A rolling checkpoint denied a cache slot goes to disk and stays there beside the replay state of the same prompt.
  bare.serve(request(4, std::vector<uint32_t>(2 * kPrefillCheckpointTokens + 1, 4)));
  counters = engine.snapshot();
  require(counters.checkpointPublications == 1 && counters.checkpointPublicationFailures == 0 &&
              counters.diskStatePublications == 3 && executor.diskSnapshots == 3 &&
              counters.resources.stateCache.checkpointEntries == 1 &&
              counters.resources.stateCache.checkpointRetirements == 0 && events.completedCount == 4 &&
              events.failedCount == 0,
          "the checkpoint did not go to disk and stay there");
}

// A state already on disk at the same block is deduplicated, not written again.
TEST(StateAlreadyOnDiskIsDeduplicated) {
  test::BareEngine bare(512);
  auto &[storage, pool, cache, executor, events, engine] = bare;
  executor.deniedReservations = 1000;
  executor.stateTier = OffloadControl::landing();
  const std::vector<uint32_t> prompt(5001, 7);
  engine.submit(request(1, prompt, {.priority = RequestPriority::Background}));
  static_cast<void>(engine.tick(0));
  bare.serve(request(2, prompt, {.priority = RequestPriority::Foreground}));
  require(events.completedCount == 2 && events.failedCount == 0 && executor.prefillRows == 2 * prompt.size(),
          "both lanes did not compute the prompt");
  const auto counters = engine.snapshot();
  require(executor.diskSnapshots == 1 && counters.diskStatePublications == 1 && counters.replayStatePublications == 1 &&
              counters.deduplicatedStatePublications == 1,
          "a state already on disk was counted as written");
}

// An engine that keeps no state in RAM, its prompt run to `position`, past its first checkpoint, which went to the SSD.
struct DiskCheckpoint {
  DiskCheckpoint(const std::vector<uint32_t> &prompt, RequestTerms terms = {}, uint32_t position = 6144,
                 uint32_t lanes = kDefaultLanes)
      : bare(512, lanes) {
    auto &[storage, pool, cache, executor, events, engine] = bare;
    executor.deniedReservations = 1000;
    executor.stateTier = OffloadControl::landing();
    executor.restoreControl->promotionDenied = true;
    engine.submit(request(1, prompt, terms));
    double now = 1;
    tickUntil(engine, now, "the prompt did not reach its position", [&] {
      return !engine.commandInFlight() && executor.requests.contains(1) && executor.requests.at(1).position == position;
    });
    const EngineSnapshot counters = engine.snapshot();
    require(counters.checkpointPublications == 1 && counters.diskStatePublications == 1 &&
                counters.resources.stateCache.checkpointEntries == 1 && counters.resources.stateCache.bytes == 0,
            "the checkpoint did not go to disk");
  }
  // Another lane's state write holds the tier until `failed`.
  void refuseStates(const std::function<bool()> &failed) {
    bare.model.stateTier->ready = false;
    bare.engine.submit(request(2, std::vector<uint32_t>(65, 66)));
    double now = 1000;
    tickUntil(bare.engine, now, "the state was not refused beside the other lane's write", failed);
  }
  // A later request restores the checkpoint from the SSD.
  void resume(const std::vector<uint32_t> &prompt) {
    bare.engine.submit(request(3, prompt));
    static_cast<void>(bare.engine.tick(2000));
    require(bare.model.diskReads == 1, "the disk checkpoint was not read");
    bare.model.restoreControl->ready = true;
    runUntilIdle(bare.engine);
    require(bare.events.starts.back() == kPrefillCheckpointTokens && bare.model.restored == kPrefillCheckpointTokens &&
                bare.events.failedCount == 0,
            "the request did not resume from the checkpoint on disk");
  }
  test::BareEngine bare;
};

// A long prefill's disk checkpoint outlives its cancelled request: a branch restores and keeps it.
TEST(CancelledPrefillRecoversFromItsDiskCheckpoint) {
  const std::vector<uint32_t> donor(2 * kPrefillCheckpointTokens + 1, 61);
  DiskCheckpoint checkpoint(donor, {}, 6144, 1);
  auto &[storage, pool, cache, executor, events, engine] = checkpoint.bare;
  engine.cancel(1, 0.0);
  runUntilIdle(engine);
  require(engine.snapshot().cancelled == 1 && cache.snapshot().stateCache.checkpointEntries == 1,
          "cancellation removed the disk checkpoint");
  std::vector<uint32_t> branch(donor.begin(), donor.begin() + 6145);
  branch.back() = 62;
  checkpoint.resume(branch);
  const EngineSnapshot counters = engine.snapshot();
  require(executor.prefillRows == 6144 + 2049 && counters.completed == 1 &&
              counters.resources.stateCache.checkpointEntries == 1 &&
              counters.resources.stateCache.checkpointRetirements == 0,
          "the branch did not resume from the disk checkpoint and keep it");
}

// A final state refused beside another lane's write leaves the disk checkpoint, and the next turn resumes from it,
// whether the request was cancelled or completed.
TEST(FailedFinalStateKeepsTheDiskCheckpoint) {
  for (const bool cancel : {true, false}) {
    const std::vector<uint32_t> prompt(2 * kPrefillCheckpointTokens + 1, 65);
    DiskCheckpoint checkpoint(prompt, {.output = 64});
    auto &[storage, pool, cache, executor, events, engine] = checkpoint.bare;
    checkpoint.refuseStates([&] { return engine.snapshot().replayStatePublicationFailures != 0; });
    EngineSnapshot counters = engine.snapshot();
    require(counters.replayStatePublications == 1 && counters.replayStatePublicationFailures == 1 &&
                counters.diskStatePublications == 2 && executor.diskSnapshots == 2 && events.failedCount == 0,
            "the final state was not refused beside the other lane's write");
    require(counters.resources.stateCache.checkpointEntries == 1 &&
                counters.resources.stateCache.checkpointRetirements == 0,
            "the final boundary retired the checkpoint it could not replace");
    if (cancel)
      engine.cancel(1, 0.0);
    executor.stateTier->ready = true;
    runUntilIdle(engine);
    require(engine.snapshot().completed == (cancel ? 1U : 2U) && cache.snapshot().stateCache.checkpointEntries == 1,
            "the request's end removed the checkpoint its final state did not replace");
    checkpoint.resume(prompt);
    counters = engine.snapshot();
    require(counters.cancelled == (cancel ? 1U : 0U) && counters.completed == (cancel ? 2U : 3U) &&
                counters.resources.stateCache.checkpointEntries == 1 &&
                counters.resources.stateCache.checkpointRetirements == 0,
            "the next turn did not keep the disk checkpoint");
  }
}

// A disk checkpoint stays the recovery point until its successor is published; a retry resumes from it.
TEST(DiskCheckpointStaysUntilItsSuccessorIsPublished) {
  // Checkpoints at 4096 and 8192, the replay point at 12288.
  const std::vector<uint32_t> prompt(3 * kPrefillCheckpointTokens + 1, 67);
  DiskCheckpoint checkpoint(prompt);
  auto &[storage, pool, cache, executor, events, engine] = checkpoint.bare;
  checkpoint.refuseStates([&] { return engine.snapshot().checkpointPublicationFailures != 0; });
  const EngineSnapshot counters = engine.snapshot();
  require(counters.checkpointPublicationFailures == 1 && counters.diskStatePublications == 2 &&
              counters.checkpointPublications == 1 && events.failedCount == 0,
          "the next checkpoint was not refused beside the other lane's write");
  require(counters.resources.stateCache.checkpointEntries == 1 &&
              counters.resources.stateCache.checkpointRetirements == 0 &&
              cache.probe(prompt, {}).cachedTokens() == kPrefillCheckpointTokens,
          "a checkpoint that was not published retired the one on disk");
  engine.cancel(1, 0.0);
  executor.stateTier->ready = true;
  runUntilIdle(engine);
  checkpoint.resume(prompt);
}

// No checkpoint is planned within a prefill chunk of the replay boundary; one a chunk or more away is published, in RAM
// or on disk, beside the replay state. The tail checkpoint, planned when none is, is dropped where RAM is denied.
TEST(NoCheckpointWithinAChunkOfTheReplayBoundary) {
  const uint32_t chunk = model::ExecutionLimits::prefillTokenBudget;
  for (bool denyRam : {false, true}) {
    for (uint32_t remaining : {32u, chunk - 32, chunk}) {
      test::BareEngine bare(512);
      auto &[storage, pool, cache, executor, events, engine] = bare;
      executor.deniedReservations = denyRam ? 1000 : 0;
      executor.stateTier = OffloadControl::landing();
      const std::vector<uint32_t> prompt(kPrefillCheckpointTokens + remaining + 1, 71);
      bare.serve(request(1, prompt));
      const auto counters = engine.snapshot();
      const std::vector<uint32_t> atCheckpoint(kPrefillCheckpointTokens + 1, 71);
      const uint64_t kept = denyRam ? remaining >= chunk : 1;
      require((cache.probe(atCheckpoint, {}).cachedTokens() == kPrefillCheckpointTokens) == (remaining >= chunk) &&
                  counters.checkpointPublications == kept && counters.checkpointPublicationFailures == 0 &&
                  counters.replayStatePublications == 1 && counters.replayStatePublicationFailures == 0 &&
                  executor.diskSnapshots == (denyRam ? 1 + kept : 0) &&
                  counters.resources.stateCache.entries == 1 + kept &&
                  counters.resources.stateCache.checkpointEntries == kept && events.completedCount == 1 &&
                  events.failedCount == 0,
              "a checkpoint within a chunk of the replay boundary was planned or the final state was lost");
      executor.restoreControl->ready = true;
      bare.serve(request(2, prompt));
      require(events.starts.back() == prompt.size() - 1 && events.completedCount == 2 && events.failedCount == 0,
              "skipping a checkpoint lost the final reusable prefix");
    }
  }
}

// A lane cancelled past a skipped near-final checkpoint resumes from its tail checkpoint in RAM, or on disk, where that
// one is dropped, from the checkpoint before it.
TEST(SkippedCheckpointKeepsPreviousRecoveryPoint) {
  for (bool disk : {false, true}) {
    test::BareEngine bare(512, 1);
    auto &[storage, pool, cache, executor, events, engine] = bare;
    executor.deniedReservations = disk ? 1000 : 0;
    executor.tierStates();
    executor.restoreControl->promotionDenied = disk;
    // Checkpoints at 4096 and the tail's at 7968, the replay point at 8224.
    const std::vector<uint32_t> prompt(2 * kPrefillCheckpointTokens + 33, 73);
    const uint32_t tail = 2 * kPrefillCheckpointTokens + 32 - kTrimmedTailTokens;
    const uint64_t kept = disk ? 1 : 2;
    engine.submit(request(1, prompt));
    for (uint32_t step = 0; step < 128; ++step) {
      static_cast<void>(engine.tick(step + 1));
      if (!engine.commandInFlight() && executor.requests.at(1).position == 2 * kPrefillCheckpointTokens)
        break;
    }
    const auto before = engine.snapshot();
    require(!engine.commandInFlight() && executor.requests.at(1).position == 2 * kPrefillCheckpointTokens &&
                std::none_of(executor.plans.at(1).boundaries.begin(), executor.plans.at(1).boundaries.end(),
                             [](const DraftBoundaryPlan &boundary) {
                               return boundary.boundary == 2 * kPrefillCheckpointTokens;
                             }) &&
                before.checkpointPublications == kept && before.checkpointPublicationFailures == 0 &&
                before.resources.stateCache.checkpointEntries == kept &&
                before.resources.stateCache.checkpointRetirements == 0 && before.captureCuts == 0 &&
                executor.diskSnapshots == (disk ? 1 : 0),
            "a near-final checkpoint was planned or replaced its predecessor");
    engine.cancel(1, 0.0);
    runUntilIdle(engine);
    bare.serve(request(2, prompt));
    require(events.starts.back() == (disk ? kPrefillCheckpointTokens : tail) && engine.snapshot().cancelled == 1 &&
                engine.snapshot().completed == 1 && events.failedCount == 0 &&
                cache.snapshot().stateCache.checkpointEntries == kept,
            "cancellation after a skipped checkpoint lost the earlier recovery point");
  }
}

// A lone lane whose growth needs a cached state written out waits for the write in flight, also under host pressure,
// rather than fail or yield, and runs on the freed pages.
TEST(GrowthWaitsForTheStateWriteInFlight) {
  for (bool paused : {false, true}) {
    test::GovernedHost host;
    host.pause(paused);
    test::BareEngine bare(16, kDefaultLanes, host.connect({.maxContext = 102400}));
    auto &[storage, pool, cache, executor, events, engine] = bare;
    // A write in flight from a lane still running: its block is no leaf to evict.
    auto writing = std::make_shared<OffloadControl>();
    cache.beginRequest(999);
    require(cache.ensureTokens(999, 64).granted(), "fixture KV failed");
    const auto held = test::publishBlocks(cache, 999, std::vector<uint32_t>(64, 12), 64);
    require(cache.publishStateToDisk(
                held, [&](std::function<void()>) { return std::make_unique<OffloadTicket>(writing); }, false),
            "fixture write did not start");
    // A cached state in RAM whose eviction must wait for that write.
    auto cached = std::make_shared<OffloadControl>();
    cache.beginRequest(998);
    require(cache.ensureTokens(998, 64).granted(), "fixture KV failed");
    const auto cachedBlock = test::publishBlocks(cache, 998, std::vector<uint32_t>(64, 13), 64);
    cache.publishCompositeState(cachedBlock, std::make_shared<OffloadState>(cached), false);
    cache.endRequest(998);
    // Every further page needs an extent the budget, or the host, refuses.
    storage.allocationFailure =
        paused ? metal::AllocationFailure::HostPressure : metal::AllocationFailure::EngineBudget;
    storage.growthBlocked = true;
    engine.submit(request(1, std::vector<uint32_t>(33, 17)));
    static_cast<void>(engine.tick(1));
    static_cast<void>(engine.tick(2));
    require(events.failedCount == 0 && executor.prefillRows == 0 && executor.suspensions == 0,
            "the lane failed or yielded while the tier was busy");
    writing->ready = true;
    static_cast<void>(engine.tick(3));
    require(cache.snapshot().stateCache.offloads == 2 && cache.snapshot().stateCache.bytes == 0 && cached->released,
            "the cached state was not written once the staging buffer was free");
    cached->ready = true;
    for (uint32_t step = 4; step < 20 && !idle(engine); ++step)
      static_cast<void>(engine.tick(step));
    require(events.completedCount == 1 && events.failedCount == 0 && executor.suspensions == 0 &&
                executor.prefillRows == 33,
            "the lane did not run on the pages the written state gave up");
  }
}

// A lane waiting for pages always leaves a bounded wakeup, so a missed transfer wake cannot stall it.
TEST(WaitingLaneAlwaysNamesAWakeup) {
  test::TestKvTier tier;
  test::BareEngine bare(12, kDefaultLanes, {.maxContext = 102400}, &tier);
  auto &[storage, pool, cache, executor, events, engine] = bare;
  storage.budgetPages = 8;
  tier.transferLimit = 8;
  cacheBlocksUnderDiskStates(cache, 6);
  engine.submit(request(1, std::vector<uint32_t>(97, 7)));
  static_cast<void>(engine.tick(1));
  require(tier.demotions == 1 && executor.prefillRows == 0, "the lane did not wait for a page");
  const auto wakeup = engine.nextWakeupMilliseconds();
  require(wakeup.has_value() && *wakeup <= 1.0 + 100.0, "a waiting lane left the engine without a bounded wakeup");
  // The wait ends on its own once the pages are back.
  for (uint32_t step = 2; step < 40 && !idle(engine); ++step) {
    tier.complete();
    static_cast<void>(engine.tick(step));
  }
  require(idle(engine) && events.outputs.contains(1) && events.failedCount == 0, "the lane never ran");
}

// Lanes waiting for pages leave the tick to lanes that need none, a decode or a restored prefill.
TEST(WaitingPlanDoesNotIdleRunnableLanes) {
  const auto runWithTransfers = [](engine::Engine &engine, test::TestKvTier &tier, double &now,
                                   const std::function<bool()> &done) {
    for (uint32_t step = 0; step < 200 && !done(); ++step) {
      tier.complete();
      static_cast<void>(engine.tick(now++));
    }
    require(done(), "the waiting lane did not run once its pages landed");
  };
  {
    test::TestKvTier tier;
    test::BareEngine bare(12, kDefaultLanes, {.maxContext = 102400}, &tier);
    auto &[storage, pool, cache, executor, events, engine] = bare;
    storage.budgetPages = 8;
    tier.transferLimit = 8;
    executor.decodeFinishes = false;
    cacheBlocksUnderDiskStates(cache, 6);
    // A stream decodes within its one page, beside a prefill short of two.
    engine.submit(request(2, std::vector<uint32_t>(1, 5), {.output = 1000}));
    double now = 1;
    tickUntil(engine, now, "the stream did not decode", [&] { return events.outputs.contains(2); });
    engine.submit(request(1, std::vector<uint32_t>(97, 7)));
    const uint64_t decodes = engine.snapshot().scheduler.decodeBatches;
    tickUntil(engine, now, "the prefill did not wait for pages", [&] { return tier.demotions > 0; });
    require(engine.commandInFlight() && engine.snapshot().scheduler.decodeBatches == decodes + 1 &&
                executor.prefillRows == 1,
            "the stream idled while a prefill waited for its pages");
    runWithTransfers(engine, tier, now, [&] { return events.outputs.contains(1); });
    engine.cancel(2, 0.0);
    tickUntilIdle(engine, now);
    require(events.failedCount == 0 && executor.prefillRows == 98, "the lanes did not finish their prompts");
  }
  {
    test::TestKvTier tier;
    test::BareEngine bare(72, kDefaultLanes, {.maxContext = 102400}, &tier);
    auto &[storage, pool, cache, executor, events, engine] = bare;
    storage.budgetPages = 8;
    tier.transferLimit = 8;
    cacheBlocksUnderDiskStates(cache, 6);
    // A prompt that goes on from the first block by 8 tokens restores that block's state from disk; it takes the page
    // its 8 rows need as it starts, so its prefill needs none.
    std::vector<uint32_t> continuing(KvCache::pageTokens, 900);
    continuing.resize(KvCache::pageTokens + 8, 7);
    engine.submit(request(1, continuing));
    double now = 1;
    static_cast<void>(engine.tick(now++));
    // A short prompt takes the last of eight pages, and its first decode needs one more, which a demotion frees.
    engine.submit(request(2, std::vector<uint32_t>(30, 8)));
    tickUntil(engine, now, "the decode did not wait for a page", [&] { return tier.demotions > 0; });
    require(executor.diskReads == 1 && executor.prefillRows == 30 && pool.freePageCount() == 0 &&
                !engine.commandInFlight() && !events.outputs.contains(2),
            "fixture pages are off");
    // Once the read has landed, the restored prompt's rows run while the decode waits for its page.
    executor.restoreControl->ready = true;
    const uint64_t prefills = engine.snapshot().scheduler.prefillBatches;
    tickUntil(engine, now, "the restored prompt did not run",
              [&] { return engine.snapshot().scheduler.prefillBatches != prefills; });
    require(engine.commandInFlight() && engine.snapshot().scheduler.prefillBatches == prefills + 1 &&
                executor.prefillRows == 38 && !events.outputs.contains(2),
            "the restored prompt idled while a decode waited for its page");
    runWithTransfers(engine, tier, now, [&] { return idle(engine); });
    require(events.completedCount == 2 && events.failedCount == 0 && executor.prefillRows == 38,
            "the lanes did not finish");
  }
}

// Memory runs short once: a claim demotes the leaf a written state needs, and it lands. A temporary tier's copies ahead
// follow the memory's demand for a while after (MemoryGovernor::copyDemand).
void runShortOfMemory(engine::Cache &cache, test::TestKvTier &tier, engine::MemoryGovernor &governor) {
  cacheBlocksUnderDiskStates(cache, 1);
  engine::MemoryLedger &ledger = governor.ledger();
  const engine::ClaimId claim = ledger.open({});
  const engine::FreeResult freed = ledger.free(claim, {.pages = 1}, 0, MemoryPressure::Normal);
  ledger.close(claim);
  require(freed.outcome == engine::FreeOutcome::Pending && governor.copyDemand(),
          "the written state's leaf was not demoted as a unit that lands later");
  tier.complete();
  require(cache.pollTransfers() && !cache.snapshot().pool.pagesPrefix, "the demotion did not land");
}

// Ticks the lane ahead through its long prompt, landing the tier's transfers, until done().
void tickBesideALaneAhead(engine::Engine &engine, test::TestKvTier &tier, double &now,
                          const std::function<bool()> &done) {
  for (uint32_t step = 0; step < 64 && !done(); ++step) {
    tier.complete();
    static_cast<void>(engine.tick(++now));
  }
}

// A replay point is copied behind its request: a persistent tier's after its delay, a temporary tier's only on the
// memory's demand; a clean stop writes only a persistent tier's.
TEST(ReplayPointsAreWrittenBehind) {
  struct Fixture final {
    Fixture(bool persistent, bool shortOfMemory)
        : tier(persistent), cache(pool, &tier, test::ampleDiskBudget()),
          config(test::engineConfig({.maxContext = 102400})), engine(config, cache, executor, events) {
      tier.hold(128, 64);
      executor.keptTier = OffloadControl::landing();
      guardReleases(storage, engine);
      if (shortOfMemory)
        runShortOfMemory(cache, tier, *config.governor);
      writes = tier.demotions;
      diskBytes = cache.snapshot().stateCache.diskBytes;
      engine.submit(request(1, std::vector<uint32_t>(2060, 7)));
      tickUntil(engine, now, "the request did not finish", [this] { return idle(engine); });
    }
    // The chain's 64 pages and the state, written while they stay in RAM.
    [[nodiscard]] bool durableInRam() const {
      const CacheSnapshot resources = cache.snapshot();
      return engine.snapshot().writeBehind.durable == 1 && tier.demotions == writes + 64 &&
             resources.kvTier.copies == 64 && resources.pool.pagesPrefix >= 64 && resources.stateCache.bytes >= 64 &&
             resources.stateCache.diskBytes == diskBytes + 64;
    }
    test::TestKvStorage storage{1024, 4096, 4};
    KvPool pool{storage, 0};
    test::TestKvTier tier;
    engine::Cache cache;
    Executor executor;
    Events events;
    EngineConfig config;
    engine::Engine engine;
    double now = 1;
    // What the tier held before the request.
    uint32_t writes = 0;
    uint64_t diskBytes = 0;
  };
  {
    // A persistent tier copies a point kMinimumTokens deep at once, a quarter of the tier's writes at a time.
    Fixture fixture(true, false);
    require(fixture.tier.demotions == fixture.writes + 16,
            "the replay point's copies did not start at once, a few at a time");
    double now = fixture.now;
    for (uint32_t step = 0; step < 16 && !fixture.durableInRam(); ++step) {
      fixture.tier.complete();
      static_cast<void>(fixture.engine.tick(++now));
    }
    require(fixture.durableInRam(), "the replay point did not become durable in RAM");
  }
  {
    Fixture fixture(false, true);
    require(fixture.engine.snapshot().writeBehind.waiting == 1 && !fixture.engine.nextWakeupMilliseconds(),
            "a temporary tier's point waited for a time while nothing asked for copies");
    static_cast<void>(fixture.engine.tick(fixture.now + 2 * WriteBehind::kDelayMilliseconds));
    require(fixture.tier.demotions == fixture.writes && fixture.engine.snapshot().writeBehind.waiting == 1,
            "a temporary tier wrote a point ahead while no lane asked for memory");
    double now = fixture.now + 2 * WriteBehind::kDelayMilliseconds;
    fixture.engine.submit(request(2, std::vector<uint32_t>(16384, 9), {.deadline = 1e9}));
    for (uint32_t step = 0; step < 8 && fixture.tier.demotions == fixture.writes; ++step)
      static_cast<void>(fixture.engine.tick(++now));
    require(fixture.tier.demotions == fixture.writes + 16,
            "the replay point's copies did not start a few at a time once the lane ahead asked for memory");
    tickBesideALaneAhead(fixture.engine, fixture.tier, now, [&] { return fixture.durableInRam(); });
    require(fixture.durableInRam(), "the replay point did not become durable in RAM on the memory's demand");
    fixture.engine.cancel(2, 0.0);
    tickUntilIdle(fixture.engine, now);
  }
  {
    Fixture fixture(true, false);
    require(!fixture.engine.flushRestorePoints() && fixture.tier.demotions == 16,
            "a clean stop did not write the point that had not waited");
    bool flushed = false;
    for (uint32_t step = 0; step < 16 && !flushed; ++step) {
      fixture.tier.complete();
      flushed = fixture.engine.flushRestorePoints();
    }
    require(flushed && fixture.durableInRam(), "a clean stop did not leave the point durable");
  }
  {
    Fixture fixture(false, false);
    static_cast<void>(fixture.engine.tick(fixture.now + 2 * WriteBehind::kDelayMilliseconds));
    require(fixture.engine.snapshot().writeBehind.waiting == 1 && !fixture.tier.demotions &&
                !fixture.engine.nextWakeupMilliseconds(),
            "a temporary tier wrote a point ahead while memory had not run short");
    require(fixture.engine.flushRestorePoints() && !fixture.tier.demotions,
            "a clean stop wrote a temporary tier's point");
  }
}

// A turn whose reply's state is kept still leaves its prompt's replay point to the persistent tier: a next prompt that
// does not render the reply back resumes there after a restart.
TEST(ReplyStateLeavesTheReplayPointWrittenBehind) {
  test::TestKvTier tier(true);
  EngineConfig config = test::engineConfig({.maxContext = 102400});
  test::BareEngine bare(1024, kDefaultLanes, config, &tier);
  auto &[storage, pool, cache, executor, events, engine] = bare;
  tier.hold(512, 64);
  executor.keptTier = OffloadControl::landing();
  executor.decodeFinishes = false;
  // A 2060-token prompt whose replay point is at 2048 and a 100-token reply, whose last whole page ends at 2144.
  EngineRequest turn = request(1, std::vector<uint32_t>(2060, 7), {.output = 100});
  turn.generationPromptTokens = 7;
  engine.submit(std::move(turn));
  double now = 1;
  tickUntilIdle(engine, now);
  now += 2 * WriteBehind::kDelayMilliseconds;
  for (uint32_t step = 0; step < 64 && engine.snapshot().writeBehind.waiting; ++step) {
    tier.complete();
    static_cast<void>(engine.tick(++now));
  }
  const WriteBehindSnapshot behind = engine.snapshot().writeBehind;
  require(!behind.waiting && behind.durable >= 1, "the turn's points were not written behind");
  require(behind.unneeded == 0,
          "the persistent tier skipped the prompt's replay point as superseded by the reply's state");
}

// A temporary tier copies a point once its request ends, a persistent one while it runs; once copied, a reclaim frees
// the conversation at once, writing nothing.
TEST(FinishedConversationsLeaveAtOnce) {
  for (const bool persistent : {false, true}) {
    test::TestKvTier tier(persistent);
    const EngineConfig config = test::engineConfig({.maxContext = 102400});
    test::BareEngine bare(1024, kDefaultLanes, config, &tier);
    auto &[storage, pool, cache, executor, events, engine] = bare;
    tier.hold(128, 64);
    executor.keptTier = OffloadControl::landing();
    executor.decodeFinishes = false;
    runShortOfMemory(cache, tier, *config.governor);
    const CacheSnapshot before = cache.snapshot();
    const uint32_t writes = tier.demotions;
    engine.submit(request(1, std::vector<uint32_t>(2060, 7), {.output = 10'000, .deadline = 1e9}));
    double now = 1;
    tickUntil(engine, now, "the request did not decode", [&] { return events.outputs.contains(1); });
    now += WriteBehind::kDelayMilliseconds;
    for (uint32_t step = 0; step < 4; ++step)
      static_cast<void>(engine.tick(now++));
    require(engine.snapshot().writeBehind.waiting == 1 && !events.completedCount &&
                tier.demotions == writes + (persistent ? 16u : 0u),
            persistent ? "a persistent tier did not write a point in use"
                       : "a temporary tier wrote a point its running request holds");
    engine.cancel(1, 0.0);
    tickUntilIdle(engine, now);
    if (!persistent) {
      engine.submit(request(2, std::vector<uint32_t>(16384, 9), {.deadline = 1e9}));
    }
    tickBesideALaneAhead(engine, tier, now, [&] { return engine.snapshot().writeBehind.durable == 1; });
    const CacheSnapshot copied = cache.snapshot();
    require(engine.snapshot().writeBehind.durable == 1 && tier.demotions == writes + 64 && copied.kvTier.copies == 64 &&
                copied.stateCache.diskBytes == before.stateCache.diskBytes + 64,
            "the finished conversation's point was not copied behind it");
    if (!persistent) {
      engine.cancel(2, 0.0);
      tickUntilIdle(engine, now);
      continue;
    }
    const bool reclaimed = test::releaseStep(cache, ReclaimClass::Ordinary).gave();
    while (test::releaseStep(cache, ReclaimClass::Ordinary).gave()) {
    }
    const CacheSnapshot left = cache.snapshot();
    require(reclaimed && !cache.transfersInFlight() && tier.demotions == writes + 64 &&
                left.kvTier.demotions == before.kvTier.demotions && !left.pool.pagesPrefix && !left.stateCache.bytes &&
                left.stateCache.diskBytes == before.stateCache.diskBytes + 64 &&
                left.kvTier.diskBlocks == before.kvTier.diskBlocks + 64,
            "a reclaim of the finished conversation wrote it or waited for a write");
  }
}

// Conversation 9 finished, its point due at `due` and held back until allowCopies(): a persistent tier copies a point
// at once (WriteBehind), but no share of Persist writes is left. `leaves` cached blocks under states on the SSD are
// what a refusal demotes.
struct DuePoint {
  explicit DuePoint(uint32_t leaves = 1, const std::vector<uint32_t> &onDisk = {}) {
    auto &[storage, pool, cache, executor, events, engine] = bare;
    tier.hold(256, 64);
    executor.keptTier = OffloadControl::landing();
    if (!onDisk.empty()) {
      cacheOnDisk(cache, tier, onDisk);
      require(test::releaseStep(cache).gave() && storage.allocatedPages() == 0,
              "the prefix did not move to disk whole");
    }
    cacheBlocksUnderDiskStates(cache, leaves);
    written = tier.demotions;
    tier.writeLimits[1] = 0;
    engine.submit(request(9, std::vector<uint32_t>(2060, 9)));
    tickUntilIdle(engine, now);
    due = now + WriteBehind::kDelayMilliseconds;
    require(engine.snapshot().writeBehind.waiting == 1 && tier.demotions == written,
            "the finished conversation's point was copied while held back");
    executor.decodeFinishes = false;
  }
  void lane(uint64_t id, uint32_t tokens, RequestPriority priority = RequestPriority::Normal, uint32_t output = 1000) {
    bare.engine.submit(request(id, std::vector<uint32_t>(tokens, static_cast<uint32_t>(id)),
                               {.output = output, .deadline = 1e9, .priority = priority}));
    prompts[id] = tokens;
  }
  void until(const char *message, const std::function<bool()> &done) { tickUntil(bare.engine, now, message, done); }
  // The lane's next decode command needs a page more.
  [[nodiscard]] bool needsPage(uint64_t id) {
    return prompts.at(id) + bare.events.outputs[id].size() + model::ExecutionLimits::targetVerifyRows >
           uint64_t{bare.cache.pageTable(id).pages.size()} * KvCache::pageTokens;
  }
  // The KV grows no more and no page is free, or it grows again.
  void full(bool now) {
    bare.storage.growthBlocked = now;
    if (now)
      held = bare.pool.acquirePages(bare.pool.freePageCount()).pages;
    else
      for (const uint32_t page : std::exchange(held, {}))
        bare.pool.releasePage(page, false);
  }
  // Lane 1, beside lane 2, is refused the page its next command needs while the leaf's demotion is in flight.
  void refuseLaneAPage() {
    until("lane 1 did not come to need a page that lane 2 does not",
          [&] { return !bare.engine.commandInFlight() && needsPage(1) && !needsPage(2); });
    require(now < due, "the point fell due before lane 1 needed its page");
    full(true);
    static_cast<void>(bare.engine.tick(now++));
    require(bare.engine.commandInFlight() && tier.demotions == written + 1,
            "lane 1 was not refused its page beside lane 2 while the leaf's demotion is in flight");
  }
  // The point's copies may be written, and it is due.
  void allowCopies() {
    tier.writeLimits[1] = 16;
    static_cast<void>(bare.engine.tick(due));
    now = due + 1;
  }
  void finish() {
    bare.model.decodeFinishes = true;
    tickUntilIdle(bare.engine, now);
    require(bare.events.failedCount == 0, "a lane failed");
  }

  test::TestKvTier tier{true};
  test::BareEngine bare{1024, kDefaultLanes, {.maxContext = 102400}, &tier};
  double now = 1, due = 0;
  uint32_t written = 0;
  std::unordered_map<uint64_t, uint32_t> prompts;
  std::vector<uint32_t> held;
};

// Copies ahead start nothing while a lane refused beside others waits for memory on its way back, also during a
// recovery, and go on once it has its page.
TEST(CopiesAheadWaitForALaneRefusedBesideOthers) {
  for (const bool recovering : {false, true}) {
    DuePoint point;
    auto &[storage, pool, cache, executor, events, engine] = point.bare;
    point.lane(1, 87);
    point.lane(2, 65);
    if (recovering) {
      point.lane(3, 9);
      point.lane(4, 9);
    }
    point.until("the lanes did not decode",
                [&] { return events.outputs.contains(1) && events.outputs.contains(recovering ? 4 : 2); });
    if (recovering) {
      point.lane(5, 9, RequestPriority::Foreground, 2);
      point.until("the Foreground arrival suspended no Normal lane",
                  [&] { return engine.snapshot().prioritySuspensions != 0; });
      executor.resumeDenied = true;
      point.until("the arrival did not finish, or the suspended lane did not try to resume",
                  [&] { return events.usage.contains(5) && executor.resumeAttempts != 0; });
      require(engine.snapshot().prioritySuspensions == 1 && !executor.requests.at(4).resident,
              "the arrival did not suspend lane 4, or it resumed");
    }
    point.refuseLaneAPage();
    require(executor.suspensions == recovering, "the refused lane yielded");
    const uint32_t demotions = point.tier.demotions;
    point.allowCopies();
    const std::optional<double> wakeup = engine.nextWakeupMilliseconds();
    require(point.tier.demotions == demotions && engine.snapshot().writeBehind.waiting == 1 &&
                (recovering || !wakeup || *wakeup > point.due),
            "the point was copied, or woke the engine, while a lane beside others waited for memory");
    const size_t decoded = events.outputs[1].size();
    point.tier.complete();
    point.until("the point was not copied", [&] { return point.tier.demotions != demotions; });
    require(events.outputs[1].size() > decoded, "the point was copied before the lane had its page");
    point.full(false);
    executor.resumeDenied = false;
    point.finish();
  }
}

// Copies ahead wait for memory on its way back to a refused lane no longer than the resource wait's limit: once the
// demotion lands past it, a due point's copy starts before the lane decodes.
TEST(CopiesAheadWaitNoLongerThanTheWaitsLimit) {
  DuePoint point;
  auto &[storage, pool, cache, executor, events, engine] = point.bare;
  point.lane(1, 87);
  point.lane(2, 65);
  point.until("the lanes did not decode", [&] { return events.outputs.contains(1) && events.outputs.contains(2); });
  point.refuseLaneAPage();
  const double limit = point.now - 1 + kResourceWaitTimeoutMilliseconds;
  const uint32_t demotions = point.tier.demotions;
  const size_t decoded = events.outputs[1].size();
  point.allowCopies();
  static_cast<void>(engine.tick(limit - 1));
  require(point.tier.demotions == demotions, "the point was copied while the demotion was in flight");
  // The demotion lands past the limit.
  point.tier.complete();
  static_cast<void>(engine.tick(limit + 1));
  require(point.tier.demotions > demotions && events.outputs[1].size() == decoded,
          "the point waited past the limit of a wait for memory on its way back");
  point.full(false);
  point.now = limit + 2;
  point.finish();
}

// A refused lane below the priority the scheduler plans holds no copy ahead back.
TEST(CopiesAheadDoNotWaitForALaneBelowThePriorityThatRuns) {
  DuePoint point;
  auto &[storage, pool, cache, executor, events, engine] = point.bare;
  point.lane(1, 87);
  point.until("the Normal lane did not decode", [&] { return events.outputs.contains(1); });
  point.until("the Normal lane did not come to need a page",
              [&] { return !engine.commandInFlight() && point.needsPage(1); });
  point.full(true);
  static_cast<void>(engine.tick(point.now++));
  require(point.tier.demotions == 1 && !engine.commandInFlight(),
          "the Normal lane was not refused alone while the leaf's demotion is in flight");
  point.full(false);
  point.lane(2, 9, RequestPriority::Foreground);
  point.tier.complete();
  const size_t decoded = events.outputs[1].size();
  point.until("the Foreground request did not decode", [&] { return events.outputs[2].size() >= 2; });
  require(point.now < point.due && events.outputs[1].size() == decoded && point.tier.demotions == 1,
          "the Normal lane decoded beside the Foreground request, or the point was copied early");
  point.allowCopies();
  require(point.tier.demotions > 1, "the point waited for a lane of a priority the scheduler does not plan");
  point.finish();
}

// A refusal after progress restarts the lane's wait limit, also while lanes beside it run.
TEST(ARefusalAfterProgressRestartsTheWaitLimit) {
  constexpr double kLimit = 400;
  test::TestKvTier tier;
  test::BareEngine bare(64, 2, {.maxContext = 102400, .resourceWaitTimeoutMilliseconds = kLimit}, &tier);
  auto &[storage, pool, cache, executor, events, engine] = bare;
  tier.transferLimit = 8;
  executor.decodeFinishes = false;
  // The leaf a refusal demotes, under a state on the SSD, and a later prefix whose state is on the SSD too.
  cacheBlocksUnderDiskStates(cache, 1);
  const std::vector<uint32_t> prefix(65, 2);
  cacheUnderDiskState(cache, prefix);
  executor.restoreControl->ready = true;
  engine.submit(request(1, std::vector<uint32_t>(87, 1), {.output = 1000, .deadline = 1e9}));
  double now = 1;
  tickUntil(engine, now, "the lane did not decode", [&] { return events.outputs.contains(1); });
  const auto needsPage = [&] {
    return 87 + events.outputs[1].size() + model::ExecutionLimits::targetVerifyRows >
           uint64_t{cache.pageTable(1).pages.size()} * KvCache::pageTokens;
  };
  tickUntil(engine, now, "the lane did not come to need a page",
            [&] { return !engine.commandInFlight() && needsPage(); });
  storage.growthBlocked = true;
  std::vector<uint32_t> held = pool.acquirePages(pool.freePageCount()).pages;
  const double refused = now;
  static_cast<void>(engine.tick(now));
  require(tier.demotions == 1 && !engine.commandInFlight(), "the lane was not refused alone beside a demotion");
  // A later request restores that prefix into a page growth gives it and runs beside the lane within it: it yields
  // before the lane, so it takes no page past it while the lane waits for the demotion.
  engine.submit(request(2, prefix, {.output = 1000, .deadline = 1e9}));
  const double step = kLimit / 8;
  now += step;
  storage.growthBlocked = false;
  static_cast<void>(engine.tick(now));
  storage.growthBlocked = true;
  const std::vector<uint32_t> spare = pool.acquirePages(pool.freePageCount()).pages;
  held.insert(held.end(), spare.begin(), spare.end());
  tickUntil(engine, now, "the later request did not run beside the waiting lane",
            [&] { return events.outputs.contains(2) && engine.commandInFlight(); });
  // The demotion lands halfway through the limit, and the page it frees goes elsewhere.
  tier.complete();
  const double landed = refused + kLimit / 2;
  now = std::max(now, landed);
  static_cast<void>(engine.tick(now));
  const std::vector<uint32_t> taken = pool.acquirePages(pool.freePageCount()).pages;
  held.insert(held.end(), taken.begin(), taken.end());
  for (; now < landed + kLimit + 2 * step && !events.failedCount; now += step) {
    static_cast<void>(engine.tick(now));
    require(!events.failedCount || now >= landed + kLimit, "the lane ended before its restarted limit");
  }
  require(events.failures == std::vector<std::string>{"resource_timeout"} && now >= landed + kLimit &&
              now > refused + kLimit + step,
          "the lane refused beside a running one after progress did not end at its restarted limit");
  for (const uint32_t page : held)
    pool.releasePage(page, false);
  storage.growthBlocked = false;
  engine.cancel(2, 0.0);
  tickUntilIdle(engine, now);
}

// A suspended request held behind another's refusal during a recovery holds no copy ahead back.
TEST(CopiesAheadDoNotWaitForARequestHeldBehindARefusal) {
  test::TestKvTier tier(true);
  test::BareEngine bare(256, kDefaultLanes, {.maxContext = 102400}, &tier);
  auto &[storage, pool, cache, executor, events, engine] = bare;
  tier.hold(512, 64);
  executor.keptTier = OffloadControl::landing();
  executor.decodeFinishes = false;
  executor.beginGrowthBlocked = [&] { return executor.lastBeginId == 6; };
  // The leaf whose demotion the resume waits for, under a state on the SSD.
  cacheBlocksUnderDiskStates(cache, 1);
  const auto lane = [&](uint64_t id, uint32_t tokens, RequestPriority priority, uint32_t output = 1000) {
    engine.submit(request(id, std::vector<uint32_t>(tokens, static_cast<uint32_t>(id)),
                          {.output = output, .deadline = 1e9, .priority = priority}));
  };
  // A Normal lane, then three Foreground ones, the first with a point not yet due; an arrival suspends the Normal one.
  lane(4, 5, RequestPriority::Normal);
  double now = 1;
  tickUntil(engine, now, "the Normal lane did not decode", [&] { return events.outputs.contains(4); });
  // A persistent tier copies the point at once (WriteBehind), but no share of Persist writes is left until `due`.
  tier.writeLimits[1] = 0;
  lane(1, 2060, RequestPriority::Foreground);
  lane(2, 9, RequestPriority::Foreground);
  lane(3, 9, RequestPriority::Foreground);
  tickUntil(engine, now, "the Foreground lanes did not decode",
            [&] { return events.outputs.contains(1) && events.outputs.contains(3); });
  const std::optional<double> due = now + WriteBehind::kDelayMilliseconds;
  require(engine.snapshot().writeBehind.waiting == 1, "the first lane's point was copied while held back");
  lane(5, 9, RequestPriority::Foreground, 2);
  tickUntil(engine, now, "the arrival did not finish",
            [&] { return events.usage.contains(5) && !engine.commandInFlight(); });
  require(engine.snapshot().prioritySuspensions == 1 && !executor.requests.at(4).resident,
          "the arrival did not suspend the Normal lane");
  // Its resume waits for the leaf's demotion it started, and a Foreground request arrives, which recovery tries first.
  storage.growthBlocked = true;
  const std::vector<uint32_t> held = pool.acquirePages(pool.freePageCount()).pages;
  tickUntil(engine, now, "the resume did not wait for the leaf's demotion",
            [&] { return tier.inFlight() && !engine.commandInFlight(); });
  for (const uint32_t page : held)
    pool.releasePage(page, false);
  storage.growthBlocked = false;
  lane(6, 9, RequestPriority::Foreground);
  // The writes land; the Foreground request is refused with nothing on its way back, the resume held behind it.
  for (uint32_t step = 0; step < 32; ++step) {
    tier.complete();
    static_cast<void>(engine.tick(now++));
  }
  require(now < *due && !tier.inFlight() && !executor.requests.at(4).resident && !events.starts.empty() &&
              events.startIds.back() != 6 && engine.resourceWaitSnapshot(now).heldBehindRefusal == 1,
          "the resume was not held behind the Foreground request's refusal");
  const uint32_t demotions = tier.demotions;
  tier.writeLimits[1] = 16;
  static_cast<void>(engine.tick(*due));
  require(tier.demotions > demotions, "the point waited for a request held behind a refusal");
  executor.beginGrowthBlocked = {};
  executor.decodeFinishes = true;
  now = *due + 1;
  tickUntilIdle(engine, now);
}

// With the tier unwritable and nothing in flight, a lane short of pages is answered, not parked.
TEST(NothingInFlightIsNotPending) {
  test::TestKvTier tier;
  test::BareEngine bare(12, kDefaultLanes, {.maxContext = 102400}, &tier);
  auto &[storage, pool, cache, executor, events, engine] = bare;
  storage.budgetPages = 8;
  tier.writableFile = false;
  auto transfer = std::make_shared<OffloadControl>();
  transfer->ready = true;
  for (uint64_t id = 900; id < 908; ++id) {
    std::vector<uint32_t> prompt(32, static_cast<uint32_t>(id));
    cache.beginRequest(id);
    if (!cache.ensureTokens(id, 32).granted()) {
      cache.endRequest(id);
      break;
    }
    cache.publishCommittedBlocks(id, prompt, 32, {});
    cache.endRequest(id);
  }
  bare.serve(request(1, std::vector<uint32_t>(97, 7)));
  require(events.outputs.contains(1) && events.failedCount == 0 && tier.demotions == 0 && executor.prefillRows == 97,
          "the lane did not run on leaves the unwritable tier had to drop");
}

// One pass demotes as many leaves as the shortfall needs, and the lane waits for all without demoting more.
TEST(PageShortfallDemotesInBulk) {
  test::TestKvTier tier;
  test::BareEngine bare(16, kDefaultLanes, {.maxContext = 102400}, &tier);
  auto &[storage, pool, cache, executor, events, engine] = bare;
  tier.hold(8, 8);
  cacheBlocksUnderDiskStates(cache, 6);
  // Two pages are free, no other extent is allocated, and the budget admits nothing more. The KV up to the replay
  // boundary, 160 tokens, falls three pages short.
  require(pool.freePageCount() == 2 && pool.snapshot().pagesAllocated == 8, "fixture storage geometry changed");
  storage.growthBlocked = true;
  engine.submit(request(1, std::vector<uint32_t>(161, 7)));
  static_cast<void>(engine.tick(1));
  require(tier.demotions == 3 && executor.prefillRows == 0 && executor.suspensions == 0 && events.failedCount == 0,
          "a shortfall of three pages did not start three demotions in one pass");
  static_cast<void>(engine.tick(2));
  require(tier.demotions == 3, "waiting demoted more");
  for (uint32_t step = 3; step < 40 && !idle(engine); ++step) {
    tier.complete();
    static_cast<void>(engine.tick(step));
  }
  require(idle(engine) && events.outputs.contains(1) && executor.prefillRows == 161 && executor.suspensions == 0 &&
              events.failedCount == 0 && tier.demotions == 4 && cache.snapshot().kvTier.diskBlocks == 4,
          "the lane did not run on the pages the demotions gave back");
}

// KV growth refused at the limit takes a cached state, whose write frees its buffers before it lands.
TEST(KvGrowthProceedsThroughDemotion) {
  test::GovernedHost host;
  test::BareEngine bare({128, State().bytes() / 4}, kDefaultLanes, host.connect({.maxContext = 102400}));
  auto &[storage, pool, cache, executor, events, engine] = bare;
  host.bookStates(executor);
  auto transfer = std::make_shared<OffloadControl>();
  cache.beginRequest(999);
  require(cache.ensureTokens(999, 32).granted(), "offload fixture KV failed");
  const auto block = test::publishBlocks(cache, 999, std::vector<uint32_t>(32, 12), 32);
  // The cached state's buffers are the model's, booked as its states.
  host.memory.hold("states", State().bytes());
  executor.heldStateBytes += State().bytes();
  cache.publishCompositeState(block, std::make_shared<OffloadState>(transfer, executor.evictedStateBytes), false);
  cache.endRequest(999);
  {
    auto lookup = cache.lookup(std::vector<uint32_t>(33, 12), {});
    cache.recordLookup(lookup);
  }
  host.leaveRoom(0);
  storage.growthAllowed = [&](uint32_t) {
    if (transfer->released)
      return true;
    storage.allocationFailure = host.reserve(State().bytes()).failure;
    return false;
  };
  bare.serve(request(1, std::vector<uint32_t>(256, 17)));
  // The demoted state's RAM served KV growth before its write finished.
  require(transfer->released && !transfer->ready && executor.prefillRows == 256 && executor.suspensions == 0 &&
              events.failedCount == 0,
          "KV growth waited for the write or replayed the lane");
  require(cache.snapshot().stateCache.diskBytes == 64, "demoted state lost its disk copy");
  transfer->ready = true;
  static_cast<void>(engine.tick(1000));
  const auto stats = cache.snapshot().stateCache;
  require(stats.offloads == 1 && stats.offloadFailures == 0 && stats.diskBytes == 64,
          "completed write was not consumed");
}

// A request a recovery leaves untried holds no copy ahead back.
TEST(CopiesAheadDoNotWaitForARequestARecoveryLeavesUntried) {
  // The Normal request's prefix, its state and KV on the SSD alone.
  const std::vector<uint32_t> prefix(65, 17);
  DuePoint point(3, prefix);
  auto &[storage, pool, cache, executor, events, engine] = point.bare;
  for (const uint64_t id : {1, 2, 3})
    point.lane(id, 9);
  point.until("the Normal lanes did not decode",
              [&] { return events.outputs.contains(3) && !engine.commandInFlight(); });
  point.full(true);
  engine.submit(request(4, prefix, {.output = 1000, .deadline = 1e9}));
  static_cast<void>(engine.tick(point.now++));
  require(point.tier.demotions > point.written && cache.transfersInFlight() &&
              engine.resourceWaitSnapshot(point.now).memory == 1 && !executor.requests.contains(4),
          "the Normal request was not refused its pages while the leaves' demotions are in flight");
  point.full(false);
  point.lane(5, 9, RequestPriority::Foreground);
  point.until("the first Foreground arrival did not take the last lane", [&] { return executor.requests.contains(5); });
  point.lane(6, 9, RequestPriority::Foreground);
  point.until("the second Foreground arrival suspended no Normal lane",
              [&] { return engine.snapshot().prioritySuspensions != 0; });
  require(engine.snapshot().prioritySuspensions == 1 && cache.transfersInFlight() && !executor.requests.contains(4),
          "the second Foreground arrival suspended more than a lane, or the demotions landed meanwhile");
  point.tier.complete();
  point.until("the second Foreground arrival did not decode", [&] { return events.outputs[6].size() >= 2; });
  const uint32_t demotions = point.tier.demotions;
  require(point.now < point.due && !cache.transfersInFlight() && !executor.requests.contains(4),
          "the demotions did not land, or the Normal request started, before the point's time");
  point.allowCopies();
  require(point.tier.demotions > demotions, "the point waited for a request the recovery leaves untried");
  executor.decodeFinishes = true;
  executor.restoreControl->ready = true;
  for (uint32_t step = 0; step < 1000 && !idle(engine); ++step) {
    point.tier.complete();
    static_cast<void>(engine.tick(point.now++));
  }
  require(idle(engine) && events.failedCount == 0, "a request failed, or the engine did not reach idle");
}

// A prompt refused what nothing returns, beside a lane waiting for a page on its way back, takes none of it and yields
// its lane; the page pays the waiting lane first, not a start arriving then.
TEST(ABatchRefusalOfNothingOnItsWayBackHoldsNoOne) {
  test::TestKvTier tier;
  const EngineConfig config = test::engineConfig({.maxContext = 102400});
  test::BareEngine bare({256, 4096, 1}, kDefaultLanes, config, &tier);
  auto &[storage, pool, cache, executor, events, engine] = bare;
  tier.transferLimit = 8;
  executor.decodeFinishes = false;
  // A cached block whose page frees once its copy is written, and a later prefix whose state is on disk.
  cacheBlocksUnderDiskStates(cache, 1);
  const std::vector<uint32_t> prefix(65, 17);
  cacheUnderDiskState(cache, prefix);
  const auto prompt = [](uint64_t id, std::vector<uint32_t> tokens) {
    EngineRequest result = request(id, tokens, {.output = 1000, .deadline = 1e9});
    return result;
  };
  const auto pages = [&](uint64_t id) { return cache.pageTable(id).pages.size(); };
  const auto outputs = [&](uint64_t id) { return events.outputs.contains(id) ? events.outputs.at(id).size() : 0; };
  // Whether a claim holds room for memory on its way back.
  const auto waiting = [&] { return config.governor->ledger().claimWaiting(); };
  // The lane beside it holds four pages; the waiting lane holds two, which its verify block outgrows first.
  engine.submit(prompt(1, std::vector<uint32_t>(97, 1)));
  engine.submit(prompt(2, std::vector<uint32_t>(42, 2)));
  double now = 1;
  tickUntil(engine, now, "the lanes did not decode", [&] { return outputs(1) && outputs(2); });
  // Memory holds what the lanes and the cache have now. Ticks are 150 ms apart, so the waiting lane retries at each.
  storage.budgetPages = storage.allocatedPages();
  for (uint32_t step = 0; step < 100 && !tier.demotions; ++step)
    static_cast<void>(engine.tick(now += 150));
  require(tier.demotions == 1 && pages(2) == 2 && waiting(),
          "the lane did not wait on its claim for a page on its way back");
  engine.submit(prompt(3, std::vector<uint32_t>(4097, 3)));
  for (uint32_t step = 0; step < 4; ++step)
    static_cast<void>(engine.tick(now += 150));
  require(!executor.requests.at(3).resident && engine.snapshot().resourceSuspensions == 1 && pages(2) == 2 && waiting(),
          "the prompt refused what nothing returns took the page held for the waiting lane, waited, or did not yield "
          "its lane");
  // The page lands as the start arrives.
  std::vector<uint32_t> restoring = prefix;
  restoring.insert(restoring.end(), 30, 4);
  engine.submit(prompt(4, restoring));
  tier.complete();
  static_cast<void>(engine.tick(now += 150));
  require(pages(2) == 3 && !waiting() && !executor.requests.contains(4) && engine.snapshot().resourceSuspensions == 1,
          "the landed page did not pay the lane that waited for it first");
  executor.decodeFinishes = true;
  executor.restoreControl->ready = true;
  storage.budgetPages = std::numeric_limits<uint32_t>::max();
  tickUntilIdle(engine, now);
  require(events.failedCount == 0 && events.completedCount == 4, "the requests did not complete");
}

// /status counts every request that waits for memory, also one refused memory that nothing returns.
TEST(AStartRefusedMemoryNothingReturnsIsAWaitingClaim) {
  const EngineConfig config = test::engineConfig({.maxContext = 102400});
  test::BareEngine bare({256, 4096, 1}, kDefaultLanes, config);
  auto &[storage, pool, cache, executor, events, engine] = bare;
  executor.decodeFinishes = false;
  const auto prompt = [](uint64_t id, uint32_t tokens) {
    EngineRequest result = request(id, std::vector<uint32_t>(tokens, uint32_t(id)), {.output = 1000, .deadline = 1e9});
    return result;
  };
  engine.submit(prompt(1, 97));
  double now = 1;
  tickUntil(engine, now, "the lane did not decode", [&] { return events.outputs.contains(1); });
  storage.budgetPages = storage.allocatedPages();
  engine.submit(prompt(2, 4097));
  for (uint32_t step = 0; step < 8; ++step) {
    static_cast<void>(engine.tick(now += 150));
    static_cast<void>(config.governor->controlPass(now));
  }
  const engine::MemoryClaimsSnapshot claims = config.governor->snapshot().claims;
  require(engine.resourceWaitSnapshot(now).memory == 1 && !config.governor->ledger().claimWaiting(),
          "the start did not wait for memory nothing returns");
  require(claims.waiting == 1 && claims.oldestMilliseconds >= 900.0,
          "a start waiting for memory nothing returns was not a waiting claim: " + std::to_string(claims.waiting) +
              " waiting, the oldest " + std::to_string(claims.oldestMilliseconds) + " ms");
  storage.budgetPages = std::numeric_limits<uint32_t>::max();
  engine.cancel(1, 0.0);
  tickUntil(engine, now, "the start did not run once memory came back", [&] { return events.outputs.contains(2); });
  require(config.governor->snapshot().claims.waiting == 0, "a claim that runs still waits");
  engine.cancel(2, 0.0);
  tickUntilIdle(engine, now);
}

// A disk restore holds its lane until the read lands, and completion, cancellation, expiry, a failed read or a read at
// the deadline each end without leaks or output.
TEST(AsyncRestoreLifecycle) {
  for (int outcome = 0; outcome < 5; ++outcome) {
    test::BareEngine bare(128, kDefaultLanes, {.maxContext = 102400});
    auto &[storage, pool, cache, executor, events, engine] = bare;
    std::vector<uint32_t> prompt(65, 17);
    cacheUnderDiskState(cache, prompt);
    engine.submit(request(1, prompt));
    static_cast<void>(engine.tick(1));
    require(executor.diskReads == 1 && executor.prefillRows == 0 && events.starts.empty(),
            "disk restore ran before IO completion");
    require(cache.snapshot().stateCache.pinned == 1 && executor.requests.contains(1),
            "restore did not retain admitted state and KV");
    // A separate lane can run while this restore is pending.
    engine.submit(request(2, std::vector<uint32_t>(3, 99)));
    for (int tick = 2; tick < 8; ++tick)
      static_cast<void>(engine.tick(tick));
    require(events.outputs.contains(2), "restore blocked independent model work");
    if (outcome == 1)
      engine.cancel(1, 0.0);
    if (outcome == 2) {
      // Expired, it keeps its waiting phase until the read drains.
      static_cast<void>(engine.tick(10001));
      const auto &active = engine.snapshot().activeRequests;
      require(active.size() == 1 && active.front().id == 1 && active.front().phase != engine::Phase::Failed &&
                  events.failures.empty(),
              "an expired restore failed before its read drained");
    }
    if (outcome == 3)
      executor.restoreControl->success = false;
    require(executor.requests.contains(1), "cancellation reused IO destination before drain");
    executor.restoreControl->ready = true;
    // The read lands at the tick the deadline passes: the request ends without starting on it.
    if (outcome == 4)
      static_cast<void>(engine.tick(10001));
    runUntilIdle(engine);
    require(cache.snapshot().stateCache.pinned == 0 && cache.snapshot().activeRequests == 0 &&
                executor.requests.empty(),
            "restore leaked active resources");
    if (outcome == 0)
      require(executor.restored == 64 && executor.prefillRows == 4, "disk hit recomputed prefix");
    else if (outcome == 3)
      require(executor.restored == 0 && executor.prefillRows == 68 && executor.diskReads == 1,
              "failed read did not fall back once to cold prefill");
    else
      require(executor.restored == 0 && !events.outputs.contains(1), "cancelled or expired restore emitted output");
    if (outcome == 2 || outcome == 4)
      require(events.failures == std::vector<std::string>{"deadline_exceeded"} &&
                  events.failureDetails.front().first == "request deadline exceeded" &&
                  std::ranges::find(events.startIds, 1) == events.startIds.end(),
              "an expired restore lost its outcome or message, or started");
  }
}

// A stopped lane that restores its state from disk waits for the read to drain, then finishes as Stop.
TEST(StopWhileRestoringFinishesAfterTheRestore) {
  test::BareEngine bare(512, kDefaultLanes, {.maxContext = 102400});
  auto &[storage, pool, cache, executor, events, engine] = bare;
  executor.decodeFinishes = false;
  // The prompt's state stays on disk only, no copy in memory, so the lane's resumption reads it again.
  executor.deniedReservations = std::numeric_limits<uint32_t>::max();
  executor.restoreControl->ready = true;
  executor.restoreControl->promotionDenied = true;
  const std::vector<uint32_t> prompt(65, 17);
  cacheUnderDiskState(cache, prompt);
  // Lane 1, with the least work, yields its lane to a Foreground arrival once all the lanes are full.
  for (uint64_t id = 1; id <= 4; ++id) {
    engine.submit(request(id, id == 1 ? prompt : std::vector<uint32_t>(129, id), {.output = 1000}));
  }
  double now = 1;
  tickUntil(engine, now, "the lanes did not decode", [&] {
    return std::ranges::all_of(std::array<uint64_t, 4>{1, 2, 3, 4},
                               [&](uint64_t id) { return !events.outputs[id].empty(); });
  });
  // Once the arrival finishes, lane 1 resumes into a restore that is held: the second read of the only state on disk.
  executor.restoreControl = std::make_shared<RestoreControl>();
  executor.restoreControl->promotionDenied = true;
  engine.submit(request(5, std::vector<uint32_t>(9, 5), {.priority = RequestPriority::Foreground}));
  tickUntil(engine, now, "the suspended lane did not resume into a disk restore",
            [&] { return events.usage.contains(5) && executor.diskReads == 2; });
  require(engine.snapshot().prioritySuspensions == 1 && !events.reasons.contains(1),
          "the arrival did not suspend the lane");

  engine.stop(1);
  static_cast<void>(engine.tick(now++));
  require(!events.reasons.contains(1) && executor.restoreControl->cancelled,
          "a stop while restoring finished before the restore drained");
  executor.restoreControl->ready = true;
  tickUntil(engine, now, "the stopped request did not end", [&] { return events.reasons.contains(1); });
  for (uint64_t id = 2; id <= 4; ++id)
    engine.cancel(id, 0.0);
  tickUntilIdle(engine, now);

  const EngineSnapshot counts = engine.snapshot();
  require(events.reasons.at(1) == EngineFinishReason::Stop && counts.completed == 2 && counts.cancelled == 3 &&
              counts.failed == 0,
          "a stop while restoring did not finish as Stop after the restore");
}

// A disk hit refused memory drops its pin, then finds the state again and reads it only once it holds its lane.
TEST(DiskHitWithNoActiveMemory) {
  test::BareEngine bare(128, kDefaultLanes, {.maxContext = 102400});
  auto &[storage, pool, cache, executor, events, engine] = bare;
  std::vector<uint32_t> prompt(65, 17);
  cacheUnderDiskState(cache, prompt);
  executor.restoreControl->ready = true;
  std::vector<uint32_t> activations;
  executor.beginObserver = [&] {
    require(!executor.diskReads, "the disk was read before the request held its lane");
    activations.push_back(executor.lastRestoredTokens);
  };
  executor.beginAllocationFailure = metal::AllocationFailure::EngineBudget;
  executor.beginGrowthBlocked = [&] { return executor.lastRestoredTokens != 0; };
  bare.serve(request(1, prompt));
  require(activations == std::vector<uint32_t>{64, 0} && executor.diskReads == 1 && executor.restored == 64 &&
              executor.prefillRows == 1 && events.failedCount == 0 && events.completedCount == 1,
          "disk hit bypassed admission or deadlocked on its own pin");
}

// A prefix hit on disk again and again is promoted to memory: the disk is read once.
TEST(RepeatedDiskHitPromotesToMemory) {
  test::BareEngine bare(128, kDefaultLanes, {.maxContext = 102400});
  auto &[storage, pool, cache, executor, events, engine] = bare;
  std::vector<uint32_t> prompt(65, 17);
  cacheUnderDiskState(cache, prompt);
  executor.restoreControl->ready = true;
  for (uint64_t id = 1; id <= 4; ++id) {
    bare.serve(request(id, prompt));
  }
  require(executor.diskReads == 1 && cache.snapshot().stateCache.promotions == 1 &&
              cache.snapshot().lookup.stateDiskHits == 1 && events.failedCount == 0,
          "hot restored prefix continued to read from disk");
  // Each start says where its state was, the first's on disk, the later ones' in RAM, each as deep as its KV match.
  require(events.startsFound.size() == 4 && events.startsFound[0].stateSource == engine::StateSource::Disk &&
              std::ranges::all_of(
                  events.startsFound | std::views::drop(1),
                  [](const engine::StartFound &found) { return found.stateSource == engine::StateSource::Memory; }) &&
              std::ranges::all_of(events.startsFound,
                                  [](const engine::StartFound &found) {
                                    return found.matchedPromptTokens == 64 && found.prefixTokens == 64 &&
                                           !found.lostState;
                                  }),
          "a start did not say where its state was");
}

// A failed disk read falls back to the next match, a shallower state in RAM, not a cold start.
TEST(FailedDiskRestoreKeepsShallowerState) {
  test::BareEngine bare(128, kDefaultLanes, {.maxContext = 102400});
  auto &[storage, pool, cache, executor, events, engine] = bare;
  std::vector<uint32_t> prompt(65, 17);
  cache.beginRequest(999);
  require(cache.ensureTokens(999, 64).granted(), "fixture KV failed");
  cache.publishCommittedBlocks(999, prompt, 64, {});
  demoteState(cache, cache.blockAt(999, 64));
  cache.publishCompositeState(cache.blockAt(999, 32), std::make_shared<State>(), false);
  cache.endRequest(999);
  executor.restoreControl->ready = true;
  executor.restoreControl->success = false;
  bare.serve(request(1, prompt));
  require(executor.diskReads == 1 && events.failedCount == 0 && executor.restored == 32 && executor.prefillRows == 33,
          "failed disk restore discarded the shallower RAM state");
}

// Each start says why its reuse stopped, with that end's tokens, and /status counts starts by it: KV without a state,
// nothing matched, the prefix's end, and an SSD read that failed.
TEST(StartsSayWhyTheirReuseStopped) {
  test::BareEngine bare(128, kDefaultLanes, {.maxContext = 102400});
  auto &[storage, pool, cache, executor, events, engine] = bare;
  const std::vector<uint32_t> stateless(65, 5);
  const std::vector<uint32_t> fresh(65, 1);
  const std::vector<uint32_t> unread(65, 17);
  cache.beginRequest(999);
  require(cache.ensureTokens(999, 64).granted(), "fixture KV failed");
  cache.publishCommittedBlocks(999, unread, 64, {});
  demoteState(cache, cache.blockAt(999, 64));
  cache.publishCompositeState(cache.blockAt(999, 32), std::make_shared<State>(), false);
  cache.endRequest(999);
  cache.beginRequest(998);
  require(cache.ensureTokens(998, 64).granted(), "fixture KV failed");
  cache.publishCommittedBlocks(998, stateless, 64, {});
  cache.publishCompositeState(cache.blockAt(998, 32), std::make_shared<State>(), false);
  cache.endRequest(998);
  executor.restoreControl->ready = true;
  executor.restoreControl->success = false;
  uint64_t id = 0;
  for (const auto *prompt : {&stateless, &fresh, &fresh, &unread}) {
    bare.serve(request(++id, *prompt));
  }
  using engine::ReuseEnd;
  const std::vector<std::pair<ReuseEnd, uint32_t>> expected{{ReuseEnd::KvWithoutState, 32},
                                                            {ReuseEnd::NothingMatched, 0},
                                                            {ReuseEnd::PrefixEnd, 64},
                                                            {ReuseEnd::DiskReadFailed, 64}};
  std::vector<std::pair<ReuseEnd, uint32_t>> ends;
  for (const engine::StartFound &found : events.startsFound)
    ends.emplace_back(found.reuseEnd, found.reuseEndTokens);
  require(events.failedCount == 0 && ends == expected && events.starts == std::vector<uint32_t>{32, 0, 64, 32},
          "a start did not say why its reuse stopped");
  const engine::EngineSnapshot snapshot = engine.snapshot();
  require(snapshot.reuseEnds == std::array<uint64_t, engine::kReuseEnds>{1, 1, 1, 1} &&
              snapshot.promptTokens == 4 * 65 && snapshot.reusedTokens == 128 && snapshot.reusedDiskTokens == 0,
          "/status did not count the starts by why their reuse stopped beside the prompts' tokens");
}

// A prefix whose state and KV are on disk comes back, state and pages, before the lane runs.
TEST(DiskKvPrefixIsRestoredBeforeTheLaneRuns) {
  test::TestKvTier tier;
  test::BareEngine bare(128, kDefaultLanes, {.maxContext = 102400}, &tier);
  auto &[storage, pool, cache, executor, events, engine] = bare;
  std::vector<uint32_t> prompt(65, 17);
  auto transfer = std::make_shared<OffloadControl>();
  transfer->ready = true;
  cache.beginRequest(999);
  require(cache.ensureTokens(999, 64).granted(), "fixture KV failed");
  const auto block = test::publishBlocks(cache, 999, prompt, 64);
  cache.publishCompositeState(block, std::make_shared<OffloadState>(transfer), false);
  cache.endRequest(999);
  require(test::evictStep(cache).stateBuffers && cache.pollTransfers(), "state was not demoted");
  for (uint32_t written = 1; written <= 2; ++written) {
    require(test::evictStep(cache).gave() && tier.demotions == written, "KV block was not written");
    tier.complete();
    require(cache.pollTransfers(), "written block did not land");
  }
  require(cache.snapshot().pool.pagesPrefix == 0 && cache.snapshot().kvTier.diskBlocks == 2,
          "prefix did not move to disk whole");

  engine.submit(request(1, prompt));
  static_cast<void>(engine.tick(1));
  require(executor.diskReads == 1 && tier.restores == 2 && executor.prefillRows == 0 && events.starts.empty(),
          "lane ran before its pages came back");
  // The state read lands first; the lane still waits for its pages.
  executor.restoreControl->ready = true;
  static_cast<void>(engine.tick(2));
  static_cast<void>(engine.tick(3));
  require(executor.prefillRows == 0 && events.starts.empty(), "lane ran with pages still on the way");
  tier.complete();
  runUntilIdle(engine);
  require(executor.restored == 64 && executor.prefillRows == 1 && events.starts.size() == 1 && events.starts[0] == 64 &&
              events.failedCount == 0,
          "restored prefix was not used");
  const auto stats = cache.snapshot();
  require(stats.kvTier.restores == 2 && stats.pool.pagesPrefix == 2 && stats.kvTier.diskBlocks == 2,
          "restore accounting is off");
  // Every token it reused came back from the SSD.
  require(engine.snapshot().reusedTokens == 64 && engine.snapshot().reusedDiskTokens == 64 &&
              engine.snapshot().promptTokens == 65,
          "the tokens the SSD restored were not counted");
}

// Siblings wait for a producer restoring their prefix: one read, and one prefill of the shared span.
TEST(SharedPrefillWaitsForARestoringProducer) {
  test::BareEngine bare(128, kDefaultLanes, {.maxContext = 102400});
  auto &[storage, pool, cache, executor, events, engine] = bare;
  // 64 tokens whose state is on disk, 128 more both share, 34 of their own.
  std::vector<uint32_t> prompt = test::tokensFrom(1, 226);
  cacheUnderDiskState(cache, std::span(prompt).first(64));
  executor.restoreControl->ready = false;
  engine.submit(request(1, prompt));
  std::fill(prompt.begin() + 192, prompt.end(), 7);
  engine.submit(request(2, prompt));
  static_cast<void>(engine.tick(1));
  require(executor.diskReads == 1 && engine.snapshot().scheduler.waitingPrefix == 1,
          "the sibling did not wait for the restoring producer");
  executor.restoreControl->ready = true;
  runUntilIdle(engine);
  require(executor.diskReads == 1 && events.starts.back() == 192 && executor.prefillRows == (192 - 64) + 2 * 34 &&
              events.completedCount == 2,
          "the sibling read the state again or prefilled the shared span");
}

// A cancelled restoring producer publishes nothing; its waiting sibling starts at once and restores the prefix itself.
TEST(CancelledRestoringProducerReleasesItsWaiter) {
  test::BareEngine bare(128, kDefaultLanes, {.maxContext = 102400});
  auto &[storage, pool, cache, executor, events, engine] = bare;
  std::vector<uint32_t> prompt = test::tokensFrom(1, 226);
  cacheUnderDiskState(cache, std::span(prompt).first(64));
  const std::shared_ptr<RestoreControl> producerRead = executor.restoreControl;
  engine.submit(request(1, prompt));
  std::fill(prompt.begin() + 192, prompt.end(), 7);
  engine.submit(request(2, prompt));
  static_cast<void>(engine.tick(1));
  require(executor.diskReads == 1 && engine.snapshot().scheduler.waitingPrefix == 1,
          "the sibling did not wait for the restoring producer");
  engine.cancel(1, 0.0);
  executor.restoreControl = std::make_shared<RestoreControl>();
  static_cast<void>(engine.tick(2));
  require(executor.diskReads == 2 && engine.resourceWaitSnapshot(2).restoring == 2 && executor.requests.contains(1),
          "the sibling waited for a cancelled producer's read to drain");
  producerRead->ready = true;
  executor.restoreControl->ready = true;
  runUntilIdle(engine);
  require(events.starts.back() == 64 && engine.snapshot().cancelled == 1 && events.completedCount == 2,
          "the sibling did not restore the prefix itself");
}

// A restoring start holds back only a later prompt it would still lead; one its first command ends runs meanwhile.
TEST(ALaterPromptWaitsForARestoringPromptThatLeadsIt) {
  constexpr uint32_t chunk = model::ExecutionLimits::prefillTokenBudget;
  // The rows the restoring prompt has past the 64 tokens on disk, the later prompt's, and whether the later one runs
  // during the read: beside 3000, 5200 rows leave 3152 after a command.
  for (const auto &[restoring, later, meanwhile] :
       {std::tuple{640u, 1500u, true}, {3000u, 3100u, true}, {3000u, 5200u, false}}) {
    test::BareEngine bare(512, kDefaultLanes, {.maxContext = 102400});
    auto &[storage, pool, cache, executor, events, engine] = bare;
    std::vector<uint32_t> prompt = test::tokensFrom(1, 64 + restoring);
    cacheUnderDiskState(cache, std::span(prompt).first(64));
    executor.restoreControl->ready = false;
    engine.submit(request(1, prompt));
    std::vector<uint32_t> second = test::tokensFrom(1u << 20, later);
    engine.submit(request(2, second));
    double now = 1;
    for (; now <= 6; ++now)
      static_cast<void>(engine.tick(now));
    const std::string sizes = std::to_string(later) + " rows beside " + std::to_string(restoring) + " restoring";
    if (meanwhile)
      require(executor.diskReads == 1 && executor.restored == 0 && events.startIds == std::vector<uint64_t>{2} &&
                  executor.prefillChunks.contains(2),
              "a later prompt of " + sizes + " did not run while the read was in flight");
    else
      require(executor.diskReads == 1 && events.startIds.empty(),
              "a later prompt of " + sizes + " started while a prompt that leads it restored its prefix");
    executor.restoreControl->ready = true;
    // Whether the later prompt started while the restored one had more than its last command left.
    bool early = false;
    tickUntil(engine, now, "the later prompt did not start", [&] {
      if (std::ranges::count(events.startIds, 2u) == 0)
        return false;
      for (const ActiveRequestSnapshot &active : engine.snapshot().activeRequests)
        early = early || (active.id == 1 && active.phase == Phase::Prefill &&
                          active.promptTokens - active.promptProcessed > chunk);
      return true;
    });
    runUntilIdle(engine);
    require((meanwhile || (!early && events.startIds.front() == 1)) && events.completedCount == 2 &&
                events.failedCount == 0,
            "a later prompt of " + sizes + " started before the restored one's last command, which it waited for");
  }
}

// The prefix of 64 tokens on the SSD, its two blocks and its state, nothing of it in memory.
void prefixOnDisk(engine::Cache &cache, test::TestKvStorage &storage, test::TestKvTier &tier,
                  const std::vector<uint32_t> &prompt) {
  cacheOnDisk(cache, tier, prompt);
  require(test::releaseStep(cache).gave() && storage.allocatedPages() == 0 && cache.snapshot().kvTier.diskBlocks == 2,
          "the prefix did not move to disk whole");
}

// Two queued restores whose chains together exceed memory: the first takes the memory the second's chain held, and the
// second restores its chain from the SSD once the first is done. Neither times out or starts cold.
TEST(TwoQueuedRestoresBeyondMemoryBothResume) {
  constexpr double kLimit = 400;
  test::TestKvTier tier;
  test::BareEngine bare(128, kDefaultLanes, {.maxContext = 102400, .resourceWaitTimeoutMilliseconds = kLimit}, &tier);
  auto &[storage, pool, cache, executor, events, engine] = bare;
  executor.restoreControl->ready = true;
  const std::vector<uint32_t> first(65, 17), second(65, 23);
  prefixOnDisk(cache, storage, tier, first);
  cacheUnderDiskState(cache, second, 998);
  require(storage.allocatedPages() > 0 && cache.snapshot().kvTier.diskBlocks == 2,
          "the second chain is not in memory beside the first on the SSD");
  // One extent: the second's chain and a free page or two, short of the first's restore and its page.
  storage.budgetPages = 4;
  engine.submit(request(1, first));
  engine.submit(request(2, second));
  double now = 1;
  for (; now < 10 * kLimit && !idle(engine); ++now) {
    static_cast<void>(engine.tick(now));
    tier.complete();
  }
  require(idle(engine) && events.completedCount == 2 && events.failedCount == 0,
          "a queued restore timed out or failed");
  for (const uint64_t id : {1, 2}) {
    const auto at = std::ranges::find(events.startIds, id);
    require(at != events.startIds.end(), "a request did not start");
    const size_t index = static_cast<size_t>(at - events.startIds.begin());
    require(events.starts.at(index) == 64 && !events.startsFound.at(index).lostState,
            "a queued restore started without its prefix");
  }
}

// A restore refused at one moment, alone and with nothing in flight, waits and retries as a queued start does, and
// resumes from its prefix once memory comes.
TEST(ARestoreRefusedForAMomentWaitsAndResumes) {
  test::TestKvTier tier;
  test::BareEngine bare(128, kDefaultLanes, {.maxContext = 102400}, &tier);
  auto &[storage, pool, cache, executor, events, engine] = bare;
  executor.restoreControl->ready = true;
  const std::vector<uint32_t> prompt(65, 17);
  prefixOnDisk(cache, storage, tier, prompt);
  // No page until its second attempt.
  storage.growthBlocked = true;
  executor.beginObserver = [&] { storage.growthBlocked = executor.beginAttempts < 2; };
  engine.submit(request(1, prompt));
  static_cast<void>(engine.tick(1));
  require(events.starts.empty() && engine.resourceWaitSnapshot(1).memory == 1, "the refused restore did not wait");
  double now = 2;
  tickUntil(engine, now, "engine did not reach idle", [&] {
    tier.complete();
    return idle(engine);
  });
  require(events.starts.size() == 1 && events.starts[0] == 64 && !events.startsFound[0].lostState &&
              executor.beginAttempts == 2 && tier.restores == 2 && executor.prefillRows == 1 &&
              events.completedCount == 1 && events.failedCount == 0,
          "a restore refused for a moment gave its prefix up");
}

// A start whose restore is in flight when a later allocation of its attempt is refused waits for the reads, and its
// next attempt resumes from its prefix.
TEST(AStartWaitsWhileARestoreIsInFlight) {
  test::TestKvTier tier;
  test::BareEngine bare({128, 4096, 1}, kDefaultLanes, {.maxContext = 102400}, &tier);
  auto &[storage, pool, cache, executor, events, engine] = bare;
  const std::vector<uint32_t> prompt(65, 17);
  cacheOnDisk(cache, tier, prompt);
  static_cast<void>(cache.releaseEmptyExtents(false));
  require(storage.allocatedPages() == 0 && cache.snapshot().kvTier.diskBlocks == 2,
          "the prefix did not move to disk whole");
  // Memory holds the prefix's two pages and not the page of its first work, until the second attempt.
  executor.restoreControl->ready = true;
  storage.budgetPages = 2;
  executor.beginObserver = [&] { storage.budgetPages = executor.beginAttempts < 2 ? 2 : 3; };
  engine.submit(request(1, prompt));
  static_cast<void>(engine.tick(1));
  require(events.starts.empty() && tier.inFlight() == 2 && engine.resourceWaitSnapshot(1).memory == 1,
          "the start refused its first work's page did not wait with its restore in flight");
  double now = 2;
  tickUntil(engine, now, "the request did not start", [&] {
    tier.complete();
    return !events.starts.empty();
  });
  require(events.starts[0] == 64 && !events.startsFound[0].lostState,
          "a start gave up the prefix its restore in flight was reading");
  tickUntilIdle(engine, now);
  require(events.completedCount == 1 && executor.prefillRows == 1 && tier.restores == 2,
          "the request did not finish from its restored prefix");
}

// A restore refused pages suspends a lower-priority lane only when nothing is on its way back.
TEST(RefusedPrefixRestorePreemptsLowerResident) {
  for (const bool written : {false, true}) {
    test::TestKvStorage storage(64, 4096, 1);
    KvPool pool(storage, 0);
    test::TestKvTier tier;
    engine::Cache cache(pool, written ? &tier : nullptr, written ? test::ampleDiskBudget() : nullptr);
    Executor executor;
    executor.decodeFinishes = false;
    Events events;
    engine::Engine engine(test::engineConfig({.maxContext = 102400}), cache, executor, events);
    guardReleases(storage, engine);
    // The prefix's state is on disk and its two pages in memory. Beside it, another state on disk keeps the page of its
    // block, which a reclaim writes before it frees it.
    const std::vector<uint32_t> prompt(65, 17);
    cacheUnderDiskState(cache, prompt);
    if (written) {
      cacheUnderDiskState(cache, std::vector<uint32_t>(33, 5), 998);
    }
    // The Background lane's three pages fill the engine's limit.
    storage.budgetPages = storage.allocatedPages() + 3;
    engine.submit(request(1, std::vector<uint32_t>(65, 1), {.output = 1000, .priority = RequestPriority::Background}));
    double now = 1;
    tickUntil(engine, now, "the Background lane did not decode", [&] { return events.outputs.contains(1); });
    // Its state read from disk, the request needs a page beyond its prefix.
    engine.submit(request(2, prompt));
    tickUntil(engine, now, "the request did not try to start", [&] { return executor.beginAttempts == 2; });
    if (written) {
      require(tier.demotions == 1 && engine.snapshot().prioritySuspensions == 0 && executor.requests.at(1).resident,
              "a lane yielded memory on its way back");
      tier.complete();
    } else {
      require(engine.snapshot().prioritySuspensions == 1 && !executor.requests.at(1).resident,
              "the refused restore did not suspend the lower lane");
    }
    tickUntil(engine, now, "the request was not admitted into its restore", [&] { return executor.diskReads == 1; });
    require(executor.beginAttempts == 3, "the request did not start at its next attempt");
    executor.restoreControl->ready = true;
    tickUntil(engine, now, "the restored request did not start", [&] { return events.startIds.back() == 2; });
    require(events.starts.back() == 64 && engine.snapshot().prioritySuspensions == (written ? 0U : 1U),
            "the request did not start from its restored prefix");
    for (uint64_t id : {1, 2})
      engine.cancel(id, 0.0);
    tickUntilIdle(engine, now);
    require(events.failedCount == 0, "a request failed");
  }
}

// A request reading its prefix from disk counts as restoring, not as waiting for memory.
TEST(RestoringRequestIsNotWaitingForMemory) {
  bool hostRefuses = true;
  test::BareEngine bare(128, kDefaultLanes, {.maxContext = 102400});
  auto &[storage, pool, cache, executor, events, engine] = bare;
  executor.beginAllocationFailure = metal::AllocationFailure::HostPressure;
  executor.beginGrowthBlocked = [&] { return hostRefuses; };
  const std::vector<uint32_t> prompt(65, 17);
  cacheUnderDiskState(cache, prompt);
  engine.submit(request(1, prompt));
  static_cast<void>(engine.tick(1));
  require(engine.resourceWaitSnapshot(1).memory == 1, "the host's refusal did not wait for memory");
  hostRefuses = false;
  double now = 101;
  static_cast<void>(engine.tick(now));
  const auto restoring = engine.resourceWaitSnapshot(now);
  require(executor.diskReads == 1 && restoring.restoring == 1 && restoring.memory == 0,
          "a request reading its prefix from disk was counted as waiting for memory");
  executor.restoreControl->ready = true;
  tickUntilIdle(engine, now);
  require(events.completedCount == 1 && executor.restored == 64 && engine.resourceWaitSnapshot(now).restoring == 0,
          "the restored request did not finish");
}

// A cancelled disk prefix restore stops its queued reads and keeps the disk pages for a retry.
TEST(CancelledDiskPrefixStopsQueuedReads) {
  test::TestKvTier tier;
  test::BareEngine bare(128, kDefaultLanes, {.maxContext = 102400}, &tier);
  auto &[storage, pool, cache, executor, events, engine] = bare;
  tier.transferLimit = 1;
  const std::vector<uint32_t> prompt(129, 17);
  cache.beginRequest(999);
  require(cache.ensureTokens(999, 128).granted(), "fixture KV failed");
  const auto block = test::publishBlocks(cache, 999, prompt, 128);
  demoteState(cache, block);
  cache.endRequest(999);
  for (int page = 0; page < 4; ++page) {
    require(test::evictStep(cache).gave(), "fixture KV did not demote");
    tier.complete();
    static_cast<void>(cache.pollTransfers());
  }
  engine.submit(request(1, prompt));
  static_cast<void>(engine.tick(1));
  require(tier.restores == 1 && executor.diskReads == 1, "restore did not start within the tier's limit");
  engine.cancel(1, 0.0);
  executor.restoreControl->ready = true;
  static_cast<void>(engine.tick(2));
  for (int tick = 3; tick < 16; ++tick) {
    tier.complete();
    static_cast<void>(engine.tick(tick));
  }
  const auto stats = cache.snapshot();
  require(tier.restores == 1 && !tier.inFlight() && idle(engine) && stats.stateCache.pinned == 0 &&
              stats.activeRequests == 0 && executor.requests.empty() && !events.outputs.contains(1),
          "cancelled prefix read unused pages or retained active resources");
  require(stats.kvTier.diskBlocks == 4 && stats.pool.pagesPrefix == 1, "cancellation destroyed reusable disk pages");
  executor.restoreControl = std::make_shared<RestoreControl>();
  executor.restoreControl->ready = true;
  engine.submit(request(2, prompt));
  for (int tick = 16; tick < 64; ++tick) {
    tier.complete();
    static_cast<void>(engine.tick(tick));
  }
  require(tier.restores == 4 && executor.restored == 128 && events.outputs.contains(2) && events.failedCount == 0 &&
              cache.snapshot().activeRequests == 0,
          "retry did not reuse the cancelled request's disk prefix");
}

// A start refused pages on their way back keeps its claim waiting for the wait limit and no longer.
TEST(APendingRefusalHoldsItsClaimForTheWaitLimit) {
  test::TestKvTier tier;
  const EngineConfig config = test::engineConfig({.maxContext = 102400});
  test::BareEngine bare(16, kDefaultLanes, config, &tier);
  auto &[storage, pool, cache, executor, events, engine] = bare;
  tier.hold(8, 8);
  cacheBlocksUnderDiskStates(cache, 6);
  storage.growthBlocked = true;
  engine.submit(request(1, std::vector<uint32_t>(161, 7), {.deadline = 1e9}));
  static_cast<void>(engine.tick(1));
  require(tier.demotions == 3 && config.governor->ledger().claimWaiting(),
          "the start refused pages on their way back did not wait on its claim");
  // The demotions never land.
  static_cast<void>(engine.tick(1 + kResourceWaitTimeoutMilliseconds - 1000));
  require(config.governor->ledger().claimWaiting() && events.failedCount == 0,
          "the claim stopped waiting before the wait limit from its first pending refusal");
  static_cast<void>(engine.tick(1 + kResourceWaitTimeoutMilliseconds + 500));
  require(!config.governor->ledger().claimWaiting(), "the claim held its room past the wait limit");
}

// A retry past the wait limit holds no room again, though another lane's end renewed its deadline.
TEST(ARetryPastTheWaitLimitHoldsNothing) {
  test::TestKvTier tier;
  const EngineConfig config = test::engineConfig({.maxContext = 102400});
  test::BareEngine bare(16, kDefaultLanes, config, &tier);
  auto &[storage, pool, cache, executor, events, engine] = bare;
  tier.hold(8, 8);
  cacheBlocksUnderDiskStates(cache, 6);
  storage.growthBlocked = true;
  engine.submit(request(1, std::vector<uint32_t>(161, 7), {.deadline = 1e9}));
  static_cast<void>(engine.tick(1));
  require(tier.demotions == 3 && config.governor->ledger().claimWaiting(),
          "the lane refused pages on their way back did not wait on its claim");
  // The demotions never land; another lane that starts and ends renews the waiting lane's deadline.
  engine.submit(request(2, std::vector<uint32_t>(1, 3), {.deadline = 1e9}));
  static_cast<void>(engine.tick(29'000));
  engine.cancel(2, 0.0);
  static_cast<void>(engine.tick(29'001));
  static_cast<void>(engine.tick(29'002));
  static_cast<void>(engine.tick(1 + kResourceWaitTimeoutMilliseconds + 500));
  require(events.failedCount == 0 && !config.governor->ledger().claimWaiting(),
          "a retry past the wait limit from the first pending refusal held its room again");
}

// A start queued for scheduling between refusals keeps its first refusal's time, which bounds its claim.
TEST(AStartQueuedBetweenRefusalsHoldsFromTheFirst) {
  test::TestKvTier tier;
  const EngineConfig config = test::engineConfig({.maxContext = 102400});
  test::BareEngine bare(32, kDefaultLanes, config, &tier);
  auto &[storage, pool, cache, executor, events, engine] = bare;
  tier.hold(16, 8);
  // The chain to restore is on disk, cached blocks need demotions to go, and no page or extent is left.
  const std::vector<uint32_t> prompt(129, 17);
  cacheUnderDiskState(cache, prompt);
  for (int page = 0; page < 4; ++page) {
    require(test::evictStep(cache).gave(), "fixture KV did not demote");
    tier.complete();
    static_cast<void>(cache.pollTransfers());
  }
  cacheBlocksUnderDiskStates(cache, 6);
  storage.growthBlocked = true;
  const KvPageAcquisition held = pool.acquirePages(pool.freePageCount());
  engine.submit(request(1, prompt, {.deadline = 1e9}));
  static_cast<void>(engine.tick(1));
  require(held.granted() && tier.demotions != 0 && config.governor->ledger().claimWaiting() &&
              !engine.snapshot().activeRequests.empty() &&
              engine.snapshot().activeRequests.front().phase == Phase::WaitingResources,
          "the start was not refused the pages of its chain while demotions are in flight");
  // A Foreground lane starts, and the start waits for scheduling below it until it ends; then it is refused again.
  engine.submit(request(2, std::vector<uint32_t>(1, 3), {.deadline = 1e9, .priority = RequestPriority::Foreground}));
  static_cast<void>(engine.tick(2));
  static_cast<void>(engine.tick(4'999));
  engine.cancel(2, 0.0);
  static_cast<void>(engine.tick(5'000));
  static_cast<void>(engine.tick(1 + kResourceWaitTimeoutMilliseconds + 500));
  require(events.failedCount == 0 && !config.governor->ledger().claimWaiting(),
          "a start queued between pending refusals held its room past the wait limit from its first");
}

// A burst of completions has every point copied as it falls due, and delays no decode command.
TEST(ACompletionBurstIsCopiedWithoutDelayingDecode) {
  test::EngineHarness harness(
      {.pages = 256,
       .tier = test::TierOptions{.capacity = 256, .transferLimit = 4, .bytesPerMillisecond = 1.0, .persistent = true},
       .memory = test::FakeMemory::Config{},
       .timing = &test::kM6FlashNextQ2});
  harness.model.keptTier = OffloadControl::landing();
  harness.model.decodeFinishes = false;
  EngineRequest decoding = harness.request(1, std::vector<uint32_t>(65, 1));
  decoding.maxNewTokens = 100'000;
  decoding.deadlineMilliseconds = 1e9;
  harness.engine.submit(std::move(decoding));
  // A prompt too short to be copied behind, cached with its replay point at 1024; the burst's prompts go on from it
  // past 2048 tokens, so that each point falls due as it is published.
  std::vector<uint32_t> shared = test::tokensFrom(10'000, 1036);
  EngineRequest first = harness.request(2, shared);
  first.deadlineMilliseconds = 1e9;
  harness.engine.submit(std::move(first));
  harness.runUntil("the first prompt did not finish", [&] { return harness.events.usage.contains(2); });
  for (uint32_t id = 3; id <= 5; ++id) {
    std::vector<uint32_t> prompt(shared.begin(), shared.begin() + 1024);
    for (uint32_t token = 0; token < 1084; ++token)
      prompt.push_back(id * 1000 + token);
    EngineRequest ending = harness.request(id, prompt);
    ending.maxNewTokens = 4;
    ending.deadlineMilliseconds = 1e9;
    harness.engine.submit(std::move(ending));
  }
  harness.runUntil("the burst's points were not all copied behind it", [&] {
    return harness.events.completedCount == 4 && harness.engine.snapshot().writeBehind.durable == 3;
  });
  const std::vector<test::EngineHarness::Command> &commands = harness.commands();
  for (size_t index = 1; index < commands.size(); ++index)
    require(commands[index].startMilliseconds ==
                commands[index - 1].startMilliseconds + commands[index - 1].wallMilliseconds,
            "a command waited after the one before it ended");
  require(!harness.events.usage.contains(1) && harness.events.failedCount == 0,
          "the decoding lane did not decode throughout");
  harness.engine.cancel(1, 0.0);
  harness.runUntilIdle();
}

// The SSD cache's state staging: one state's buffer, held while the tier's write budget admits writes.
class BudgetedStaging final : public model::ElasticPool {
public:
  BudgetedStaging(test::FakeMemory &memory, std::shared_ptr<const model::DiskBudget> budget)
      : memory_(memory), budget_(std::move(budget)) {
    memory_.hold("staging", kBytes);
  }
  [[nodiscard]] model::PoolState state() const override {
    const bool takes = budget_->admits();
    return {.name = "state_staging",
            .floorBytes = held && takes ? kBytes : 0,
            .currentBytes = held ? kBytes : 0,
            .capBytes = takes ? kBytes : 0,
            .releaseUnitBytes = held && !takes ? kBytes : 0,
            .growUnitBytes = takes && !held ? kBytes : 0,
            .rebuildOnly = true};
  }
  [[nodiscard]] uint64_t release(uint64_t bytes) override {
    if (!bytes || !state().releaseUnitBytes)
      return 0;
    memory_.release("staging", kBytes);
    held = false;
    return kBytes;
  }
  [[nodiscard]] metal::AllocationResult grow(const metal::AllocationAdmission &admit) override {
    if (!state().growUnitBytes)
      return {};
    const metal::AllocationResult result = memory_.allocate(admit, "staging", kBytes);
    held = static_cast<bool>(result);
    return result;
  }

  static constexpr uint64_t kBytes = 64; // a fake state's (test::State)
  bool held = true;

private:
  test::FakeMemory &memory_;
  std::shared_ptr<const model::DiskBudget> budget_;
};

// Once the write budget is spent the state staging goes back and the engine keeps the states it keeps with no tier;
// when the budget reopens the staging comes back, its room taken by use.
TEST(ASpentWriteBudgetCostsStateMemoryNothing) {
  const auto keptStates = [](bool tiered, uint32_t untiered) {
    test::GovernedHost host;
    test::TestKvStorage storage(1024, 16, 4);
    KvPool pool(storage, 0);
    test::WriteBudget writes;
    test::TestKvTier tier;
    engine::Cache cache(pool, tiered ? &tier : nullptr, tiered ? writes.budget : nullptr);
    Executor executor;
    host.bookStates(executor);
    std::optional<BudgetedStaging> staging;
    MemoryLedger &ledger = host.governor.ledger();
    ledger.addAccount("states", [&executor] { return executor.heldStateBytes; });
    if (tiered)
      ledger.addPool(staging.emplace(host.memory, writes.budget));
    Events events;
    engine::Engine engine(host.connect({}), cache, executor, events);
    guardReleases(storage, engine);
    double now = 1;
    const auto turn = [&](uint64_t id, uint32_t tokens, uint32_t word) {
      engine.submit(request(id, std::vector<uint32_t>(tokens, word), {.deadline = 1e9}));
      tickUntilIdle(engine, now);
    };
    turn(1, 65, 1);
    turn(2, 65, 2);
    require(cache.snapshot().stateCache.entries == 2 && engine.snapshot().replayStatePublicationFailures == 0,
            "fixture: the conversations' first turns did not keep their states");
    if (tiered)
      writes.spend();
    // The limit leaves one state's room beside the engine's memory without the staging.
    host.leaveRoom(tiered ? 0 : BudgetedStaging::kBytes);
    static_cast<void>(host.governor.controlPass(now));
    turn(3, 129, 1);
    const uint32_t kept = cache.snapshot().stateCache.entries;
    require(engine.snapshot().replayStatePublicationFailures == 0 && events.completedCount == 3,
            std::string("a turn's state capture fell short ") +
                (tiered ? "while the write budget was spent" : "with no tier") + ": " +
                std::to_string(engine.snapshot().replayStatePublicationFailures) + " short, " + std::to_string(kept) +
                " states kept");
    if (!tiered)
      return kept;
    require(kept == untiered, "a spent write budget kept " + std::to_string(kept) + " states where no tier keeps " +
                                  std::to_string(untiered));
    // The budget reopens. Growth takes the staging back by use, the state used longest ago, and the cache takes writes
    // again: the second conversation's next turn starts over, the first resumes from its newest point.
    writes.refill();
    now += 1000.0 * kRegrowQuietSeconds;
    static_cast<void>(host.governor.controlPass(now));
    require(staging->held && cache.takesCacheWrites(), "the staging did not come back once the budget reopened");
    turn(4, 65, 2);
    turn(5, 129, 1);
    require(events.starts.size() == 5 && events.starts[3] == 0 && events.starts[4] == 128 && events.failedCount == 0,
            "taking the staging back took other than the state used longest ago: turns resumed at " +
                std::to_string(events.starts.size() > 3 ? events.starts[3] : 0) + " and " +
                std::to_string(events.starts.size() > 4 ? events.starts[4] : 0));
    return kept;
  };
  static_cast<void>(keptStates(true, keptStates(false, 0)));
}

// The state at a prompt's head is queued behind its request beside its replay point, though the conversation went on
// from it; a persistent tier copies both.
TEST(KeptHeadsAreWrittenBehind) {
  for (const bool persistent : {true, false}) {
    test::TestKvTier tier(persistent);
    const EngineConfig config = test::engineConfig({.maxContext = 102400});
    test::BareEngine bare(1024, kDefaultLanes, config, &tier);
    auto &[storage, pool, cache, executor, events, engine] = bare;
    tier.hold(512, 64);
    executor.keptTier = OffloadControl::landing();
    EngineRequest headed = request(1, std::vector<uint32_t>(6000, 7));
    headed.headTokens = 3000;
    engine.submit(std::move(headed));
    double now = 1;
    tickUntilIdle(engine, now);
    require(engine.snapshot().writeBehind.waiting == 2, "the head was not queued beside the replay point");
    if (!persistent)
      continue;
    now += WriteBehind::kDelayMilliseconds;
    tickBesideALaneAhead(engine, tier, now, [&] { return engine.snapshot().writeBehind.durable == 2; });
    require(engine.snapshot().writeBehind.durable == 2 && !engine.snapshot().writeBehind.unneeded,
            "the head was not written behind its request");
  }
}

// The block of the state `length` tokens into `tokens`, or 0.
uint64_t stateAtDepth(engine::Cache &cache, const std::vector<uint32_t> &tokens, uint32_t length) {
  std::vector<uint32_t> probe(tokens.begin(), tokens.begin() + length);
  probe.push_back(9);
  const engine::CacheLookup lookup = cache.lookup(probe, {});
  return lookup.resumeBoundary() == length ? lookup.state->kvBlock() : 0;
}

// The checkpoint a head's state keeps below it is a checkpoint still: a persistent tier copies the head alone. The
// replay point, less than WriteBehind::kMinimumTokens deeper, waits for a clean stop.
TEST(AHeadsKeptCheckpointIsNotWrittenBehind) {
  test::TestKvTier tier(true);
  const EngineConfig config = test::engineConfig({.maxContext = 102400});
  test::BareEngine bare(1024, kDefaultLanes, config, &tier);
  auto &[storage, pool, cache, executor, events, engine] = bare;
  tier.hold(1024, 64);
  executor.keptTier = OffloadControl::landing();
  const std::vector<uint32_t> prompt(14000, 7);
  EngineRequest headed = request(1, prompt);
  headed.headTokens = 13000;
  engine.submit(std::move(headed));
  double now = 1;
  tickUntilIdle(engine, now);
  const uint32_t head = 13000 / engine::KvCache::pageTokens * engine::KvCache::pageTokens;
  uint32_t kept = 0;
  for (uint32_t depth = head - engine::KvCache::pageTokens; depth > 0 && !kept; depth -= engine::KvCache::pageTokens)
    if (stateAtDepth(cache, prompt, depth))
      kept = depth;
  require(kept != 0 && cache.checkpointState(stateAtDepth(cache, prompt, kept)),
          "fixture: the head's state kept no checkpoint below it");
  tickBesideALaneAhead(engine, tier, now, [&] { return engine.snapshot().writeBehind.durable == 1; });
  const StateCacheSnapshot states = cache.snapshot().stateCache;
  require(engine.snapshot().writeBehind.durable == 1 && engine.snapshot().writeBehind.waiting == 1 &&
              states.diskBytes == 64,
          "write-behind did not copy the head alone, with the replay point waiting (" +
              std::to_string(states.diskBytes) + " bytes on disk)");
  require(cache.stateResident(stateAtDepth(cache, prompt, kept)) && states.checkpointEntries == 1,
          "the head's kept checkpoint left RAM");
}

// While the SSD takes writes, a tail checkpoint refused RAM ends its command to go there from the lane. It is dropped
// while the one state write is in flight, which refuses another, and where the SSD takes no more.
TEST(TailRefusedRamGoesToTheDiskThatTakesItNow) {
  enum class Disk { Free, Writing, Stopped };
  for (const Disk disk : {Disk::Free, Disk::Writing, Disk::Stopped}) {
    test::TestKvTier tier(true);
    test::BareEngine bare(1024, kDefaultLanes, {}, &tier);
    auto &[storage, pool, cache, executor, events, engine] = bare;
    executor.deniedReservations = 1000;
    executor.stateTier = disk == Disk::Writing ? std::make_shared<OffloadControl>() : OffloadControl::landing();
    tier.writableFile = disk != Disk::Stopped;
    bare.serve(request(1, std::vector<uint32_t>(65, 1)));
    require(engine.snapshot().diskStatePublications == 1 && cache.stateWriting() == (disk == Disk::Writing),
            "fixture: the first state's write did not start, or did not stay in flight");
    const uint64_t cuts = engine.snapshot().captureCuts;
    // Its tail checkpoint at 7936 lies inside the command [6144, 8192), its other states at commands' ends.
    const std::vector<uint32_t> prompt(2 * kPrefillCheckpointTokens + 1, 2);
    bare.serve(request(2, prompt));
    const uint32_t tail = 2 * kPrefillCheckpointTokens - kTrimmedTailTokens;
    const bool taken = disk == Disk::Free;
    require((stateAtDepth(cache, prompt, tail) != 0) == taken && (engine.snapshot().captureCuts != cuts) == taken &&
                executor.prefillChunks.at(2) == (taken ? 6U : 5U) && events.completedCount == 2 &&
                events.failedCount == 0,
            "a tail did not go to the disk that takes it, or ended its command for one that does not");
  }
}

// The tail checkpoint and the rolling one it keeps are checkpoints like any: a persistent tier copies the replay point
// alone, and both stay in RAM.
TEST(TailAndItsKeptCheckpointAreNotWrittenBehind) {
  test::TestKvTier tier(true);
  test::BareEngine bare(1024, kDefaultLanes, test::engineConfig({.maxContext = 102400}), &tier);
  auto &[storage, pool, cache, executor, events, engine] = bare;
  tier.hold(512, 64);
  executor.keptTier = OffloadControl::landing();
  // Its checkpoint lands at 4096, its tail's at 8736, its replay point at 8992.
  const std::vector<uint32_t> prompt = test::tokensFrom(1, 9000);
  engine.submit(request(1, prompt));
  double now = 1;
  tickUntilIdle(engine, now);
  tickBesideALaneAhead(engine, tier, now, [&] { return engine.snapshot().writeBehind.durable == 1; });
  const StateCacheSnapshot states = cache.snapshot().stateCache;
  require(engine.snapshot().writeBehind.durable == 1 && engine.snapshot().writeBehind.waiting == 0 &&
              states.diskBytes == 64,
          "write-behind did not copy the replay point alone (" + std::to_string(states.diskBytes) + " bytes on disk)");
  require(cache.stateResident(stateAtDepth(cache, prompt, 4096)) &&
              cache.stateResident(stateAtDepth(cache, prompt, 8736)) && states.checkpointEntries == 2,
          "the tail or its kept checkpoint left RAM");
}

// A reclaim writes the prompt's last checkpoint and drops the tail beside it, as history within the spacing of a copy.
TEST(AReclaimDropsATailBesideItsCheckpointUnwritten) {
  test::EngineHarness h({.pages = 1024, .lanes = 1});
  h.model.offloadTier = OffloadControl::landing();
  h.model.restoreControl->ready = true;
  // Its checkpoint lands at 4096, its tail's at 8736, its replay point at 8992.
  const std::vector<uint32_t> prompt = test::tokensFrom(1, 9000);
  h.serve(request(1, prompt));
  require(stateAtDepth(h.cache, prompt, 8736) != 0, "fixture: the prompt kept no tail checkpoint");
  while (test::releaseStep(h.cache, ReclaimClass::Ordinary).gave())
    h.runUntilIdle();
  require(stateAtDepth(h.cache, prompt, 4096) != 0 && stateAtDepth(h.cache, prompt, 8736) == 0 &&
              h.cache.snapshot().stateCache.offloads == 1,
          "a reclaim wrote the tail, or dropped the checkpoint below it");
}

} // namespace
