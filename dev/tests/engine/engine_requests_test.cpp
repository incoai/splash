#include "EngineHarness.hpp"
#include "EngineTestSupport.hpp"
#include "TestCache.hpp"
#include "TestChecks.hpp"
#include "TestEngine.hpp"
#include "TestExecutor.hpp"
#include "TestKvPool.hpp"
#include "TestRegistry.hpp"
#include "TestStderr.hpp"
#include "engine/Engine.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <utility>

using namespace splash;
using namespace splash::engine;
using splash::test::constrainedRequest;
using splash::test::Events;
using splash::test::GovernedHost;
using splash::test::Executor;
using splash::test::guardReleases;
using splash::test::idle;
using splash::test::OffloadControl;
using splash::test::request;

namespace {

using splash::test::rejects;
using splash::test::require;

// The harness ticked at a test's instant: its clock moves there first and
// never back (a test written for 0 ticks at the harness's start).
bool tickAt(test::EngineHarness &h, double now) {
  if (now > h.now())
    h.advanceTo(now);
  return h.tick();
}

// Ticks on from `now` until done() holds, as the harness runs
// (EngineHarness::runUntil); `now` follows its clock.
void tickUntil(test::EngineHarness &h, double &now, const std::function<bool()> &done, const char *message) {
  if (now > h.now())
    h.advanceTo(now);
  h.runUntil(done, message, 1000);
  now = h.now() + 1;
}

void testConcurrentColdPrefixesComputeOnce() {
  test::EngineHarness h({.pages = 64});
  Executor &model = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  for (uint32_t id = 1; id <= 4; ++id) {
    std::vector<uint32_t> prompt(193, 7);
    std::fill(prompt.begin() + 160, prompt.end(), id + 10);
    engine.submit(request(id, prompt));
  }
  static_cast<void>(tickAt(h, 0));
  require(model.requests.size() == 1,
          "shared cold prefix allocated redundant lanes");
  h.runUntilIdle();
  require(model.prefillRows == 160 + 4 * 33 && model.restored == 3 * 160,
          "concurrent cold requests recomputed their shared prefix");
  require(events.completedCount == 4 && events.failedCount == 0 &&
              events.emitted == 4,
          "shared prefill lost independent completions");
}

// A cold request whose first blocks match cached ones computes them, then
// reads the cached blocks' pages in its later commands: it reports those
// tokens when it completes, though it restored nothing.
void testColdRequestReportsTheBlocksItReadFromTheCache() {
  test::EngineHarness h({.pages = 64});
  engine::Cache &cache = h.cache;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  std::vector<uint32_t> first(100);
  std::iota(first.begin(), first.end(), 1);
  engine.submit(request(1, first));
  h.runUntilIdle();
  // Two full blocks in common and no state where the prompts part.
  std::vector<uint32_t> second = first;
  std::fill(second.begin() + 2 * KvCache::pageTokens + 5, second.end(), 7);
  require(cache.lookup(second, {}).kvBoundary == 2 * KvCache::pageTokens &&
              cache.lookup(second, {}).resumeBoundary() == 0,
          "fixture did not share KV without a state");
  engine.submit(request(2, second));
  h.runUntilIdle();
  require(events.starts == std::vector<uint32_t>{0, 0} && events.completedCount == 2,
          "the second request did not start cold");
  require(events.deduplicatedTokens.at(1) == 0 &&
              events.deduplicatedTokens.at(2) == 2 * KvCache::pageTokens &&
              engine.snapshot().deduplicatedKvTokens == 2 * KvCache::pageTokens,
          "a cold request did not report the cached blocks it read");
}

// The initial mask can itself end a request. It selects from the saved
// prompt row without reading the pages swapped in after prefill.
void testInitialMaskDefersCountingSwappedPagesUntilDecode() {
  test::EngineHarness h({.pages = 64});
  std::vector<uint32_t> prompt(100, 7);
  h.engine.submit(request(1, prompt));
  h.runUntilIdle();
  auto next = constrainedRequest(2);
  std::fill(prompt.begin() + 69, prompt.end(), 9);
  next.prompt = prompt;
  h.engine.submit(std::move(next));
  h.runUntil([&] { return h.events.maskRequests.size() == 1; }, "missing initial mask");
  const std::array<uint32_t, 1> mask{1};
  h.engine.provideMask(2, mask, {});
  require(h.tick() && h.engine.commandInFlight() && !h.engine.snapshot().deduplicatedKvTokens,
          "initial selection counted pages before reading them");
  h.runUntil([&] { return h.events.maskRequests.size() == 2; }, "missing verify mask");
  h.engine.provideMask(2, mask, {});
  h.runUntilIdle();
  require(h.events.deduplicatedTokens.at(2) == 2 * KvCache::pageTokens &&
              h.engine.snapshot().deduplicatedKvTokens == 2 * KvCache::pageTokens,
          "the first forward did not count the swapped pages exactly once");
}

// Requests of different cache salts share nothing: concurrent ones each
// compute their prefix instead of waiting for another's state, and a later
// one restores only a state of its own salt and swaps no other salt's
// block in.
void testCacheSaltsShareNothing() {
  test::EngineHarness h({.pages = 64});
  Executor &model = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  const auto salted = [](uint64_t id, const std::vector<uint32_t> &prompt, uint64_t salt) {
    EngineRequest value = request(id, prompt);
    value.cacheSalt = {salt, 0};
    return value;
  };
  for (uint32_t id = 1; id <= 4; ++id) {
    std::vector<uint32_t> prompt(193, 7);
    std::fill(prompt.begin() + 160, prompt.end(), id + 10);
    engine.submit(salted(id, prompt, id));
  }
  static_cast<void>(tickAt(h, 0));
  require(model.requests.size() == 4, "requests of different salts waited for another's prefix");
  h.runUntilIdle();
  require(model.prefillRows == 4 * 193 && model.restored == 0 && events.completedCount == 4,
          "concurrent requests of different salts shared a prefix");
  const uint32_t computed = model.prefillRows;
  std::vector<uint32_t> prompt(193, 7);
  std::fill(prompt.begin() + 160, prompt.end(), 30);
  engine.submit(salted(5, prompt, 99));
  h.runUntilIdle();
  require(events.starts.back() == 0 && events.deduplicatedTokens.at(5) == 0 &&
              model.prefillRows - computed == 193,
          "a request read another salt's cached blocks");
  engine.submit(salted(6, prompt, 99));
  h.runUntilIdle();
  require(events.starts.back() > 0, "a request missed its own salt's cached prefix");
}

// A request whose last command fills blocks found cached never reads their
// pages, so it reports none of them.
void testBlocksFoundCachedAfterTheLastCommandAreNotReported() {
  test::EngineHarness h({.pages = 64});
  engine::Cache &cache = h.cache;
  Executor &model = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  std::vector<uint32_t> first(100);
  std::iota(first.begin(), first.end(), 1);
  engine.submit(request(1, first));
  h.runUntilIdle();
  // A generation prompt that starts in the first block leaves the second
  // request no state boundary, and its prompt's command selects its only
  // token: that command is its last.
  const std::vector<uint32_t> second(first.begin(), first.begin() + 70);
  EngineRequest last = request(2, second);
  last.generationPromptTokens = 40;
  require(cache.lookup(second, {}).kvBoundary == 2 * KvCache::pageTokens &&
              cache.lookup(second, {}).resumeBoundary() == 0,
          "fixture did not share KV without a state");
  model.prefillAnchor = true;
  engine.submit(std::move(last));
  h.runUntilIdle();
  require(events.starts == std::vector<uint32_t>{0, 0} && events.completedCount == 2 &&
              model.prefillChunks.at(2) == 1 && events.outputs.at(2) == std::vector<uint32_t>{42},
          "the second request did not end with the command of its prompt");
  require(events.deduplicatedTokens.at(2) == 0 && engine.snapshot().deduplicatedKvTokens == 0,
          "a request reported cached blocks no command of it read");
}

// The engine refuses a thinking budget the target could not end, as the
// protocol does: one without end tokens, and one with an end token before the
// last that would end thinking itself.
void testUnusableThinkingBudgetIsRefused() {
  test::EngineHarness h({.pages = 16, .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
  engine::Engine &engine = h.engine;
  EngineRequest empty = request(1, std::vector<uint32_t>(8, 7));
  empty.thinkingBudget = ThinkingBudget{4, {}, 9};
  rejects([&] { engine.submit(std::move(empty)); }, "needs end tokens",
          "a thinking budget without end tokens was accepted");
  EngineRequest early = request(2, std::vector<uint32_t>(8, 7));
  early.thinkingBudget = ThinkingBudget{4, {11, 12, 11}, 9};
  rejects([&] { engine.submit(std::move(early)); }, "only the last thinking end token",
          "a thinking budget whose end closes thinking early was accepted");
  EngineRequest usable = request(3, std::vector<uint32_t>(8, 7));
  usable.thinkingBudget = ThinkingBudget{4, {12, 11}, 9};
  engine.submit(std::move(usable));
}

void testSharedPrefillRebuildsTheMissingJunctionOnce() {
  test::EngineHarness h({.pages = 512});
  engine::Cache &cache = h.cache;
  Executor &model = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  engine.submit(request(1, std::vector<uint32_t>(6530, 7)));
  h.runUntilIdle();
  std::vector<uint32_t> branch(6575, 7);
  std::fill(branch.begin() + 6517, branch.end(), 8);
  {
    // The prompt kept its last checkpoint, at 4096; the branch point has KV
    // and no state.
    auto hit = cache.lookup(branch, {});
    require(hit.kvBoundary == 6496 && hit.resumeBoundary() == 4096,
            "fixture did not recreate an internal branch past the kept checkpoint");
  }
  const uint32_t before = model.prefillRows;
  for (uint32_t id = 2; id <= 5; ++id) {
    std::fill(branch.begin() + 6517, branch.end(), id + 10);
    engine.submit(request(id, branch));
  }
  h.runUntilIdle();
  require(model.prefillRows - before == (6496 - 4096) + 4 * (6575 - 6496) &&
              model.restored == 4096 + 3 * 6496 && events.completedCount == 5,
          "concurrent internal branches each rebuilt the missing GDN state");
}

void testSharedPrefillReleasesDifferentJunctionsIndependently() {
  test::EngineHarness h({.pages = 64});
  Executor &model = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  engine.submit(request(1, std::vector<uint32_t>(193, 7)));
  for (uint32_t id = 2; id <= 3; ++id) {
    std::vector<uint32_t> branch(193, 7);
    std::fill(branch.begin() + (id == 2 ? 96 : 160), branch.end(), id + 10);
    engine.submit(request(id, branch));
  }
  static_cast<void>(tickAt(h, 0));
  static_cast<void>(tickAt(h, 1));
  static_cast<void>(tickAt(h, 2));
  require(model.requests.size() == 2 && events.startIds.back() == 2,
          "a ready junction waited for the producer's longer shared prefix");
  h.runUntilIdle();
  require(model.prefillRows == 193 + 97 + 33 && events.completedCount == 3,
          "different shared boundaries were not restored independently");
}

void testSharedPrefillEvictedPublicationFallsBack() {
  test::EngineHarness h({.pages = 64});
  engine::Cache &cache = h.cache;
  Executor &model = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  engine.submit(request(1, std::vector<uint32_t>(193, 7)));
  engine.submit(request(2, std::vector<uint32_t>(193, 7)));
  static_cast<void>(tickAt(h, 0));
  static_cast<void>(tickAt(h, 1));
  // The producer's replay point is in use, so pressure takes it, not an
  // ordinary publication.
  while (test::releaseStep(cache).gave()) {
  }
  require(cache.snapshot().stateCache.entries == 0,
          "published shared prefix was pinned against pressure reclamation");
  h.runUntilIdle();
  require(events.completedCount == 2 && model.prefillRows == 386 &&
              cache.snapshot().activeRequests == 0,
          "evicted shared publication stranded its waiter");
}

void testSharedPrefillProducerFailureReleasesWaiters() {
  for (bool cancelled : {false, true}) {
    test::EngineHarness h({.pages = 64});
    engine::Cache &cache = h.cache;
    Executor &model = h.model;
    Events &events = h.events;
    engine::Engine &engine = h.engine;
    engine.submit(request(1, std::vector<uint32_t>(193, 7)));
    engine.submit(request(2, std::vector<uint32_t>(193, 7)));
    static_cast<void>(tickAt(h, 0));
    require(engine.snapshot().scheduler.waitingPrefix == 1 &&
                engine.resourceWaitSnapshot(0).memory == 0 &&
                model.requests.size() == 1,
            "shared prefill waiter was admitted before its prefix was ready");
    if (cancelled)
      engine.cancel(1, 0.0);
    else
      engine.failRequest(1, LaneOutcome::InvalidMask, "producer failed");
    h.runUntilIdle();
    require(events.outputs[2] == std::vector<uint32_t>{42} &&
                cache.snapshot().activeRequests == 0 && model.requests.empty(),
            "failed prefix producer stranded a waiter or leaked resources");
  }
}

// Two waiters share more with one another than with the first producer.
// Its cancellation leaves one to publish the longer prefix for the other.
void testSharedPrefillWaiterChangesProducer() {
  test::EngineHarness h({.pages = 1024,
                         .engine = {.prefillCheckpointTokens = 32768},
                         .shape = test::commandShape(2048)});
  std::vector<uint32_t> prompt(8193, 7);
  h.engine.submit(request(1, prompt));
  std::fill(prompt.begin() + 4096, prompt.end(), 8);
  h.engine.submit(request(2, prompt));
  std::fill(prompt.begin() + 7168, prompt.end(), 9);
  h.engine.submit(request(3, prompt));
  h.runUntil([&] { return h.engine.snapshot().scheduler.waitingPrefix == 2; },
             "the siblings did not wait for the first producer");
  h.engine.cancel(1, h.now());
  h.runUntilIdle();
  require(h.engine.snapshot().completed == 2 && h.engine.snapshot().cancelled == 1 && h.model.restored == 7168,
          "the surviving waiter did not follow the replacement producer's longer prefix");
}

void testSharedPrefillWaiterCancellationAndDeadline() {
  for (bool cancelled : {false, true}) {
    test::EngineHarness h({.pages = 64});
    Executor &model = h.model;
    Events &events = h.events;
    engine::Engine &engine = h.engine;
    engine.submit(request(1, std::vector<uint32_t>(193, 7)));
    auto waiter = request(2, std::vector<uint32_t>(193, 7));
    // Alive at the first tick, past its deadline at the next.
    waiter.deadlineMilliseconds = h.now() + 1;
    engine.submit(std::move(waiter));
    static_cast<void>(tickAt(h, 0));
    if (cancelled)
      engine.cancel(2, 0.0);
    // Its deadline passes while it waits for the prefix.
    h.advanceTo(h.now() + 1);
    h.runUntilIdle();
    require(model.beginAttempts == 1 && events.outputs[2].empty() &&
                events.outputs[1] == std::vector<uint32_t>{42} &&
                engine.snapshot().scheduler.waitingPrefix == 0,
            "expired prefix waiter allocated a lane or interrupted its producer");
    require(!cancelled || events.usage.at(2) == std::pair<uint32_t, uint32_t>{193, 0},
            "a request cancelled before it started reported other usage");
  }
}

void testSharedPrefillFailedPublicationFallsBack() {
  test::EngineHarness h({.pages = 64});
  engine::Cache &cache = h.cache;
  Executor &model = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  model.deniedReservations = 100;
  for (uint32_t id = 1; id <= 4; ++id)
    engine.submit(request(id, std::vector<uint32_t>(193, 7)));
  h.runUntilIdle();
  require(events.completedCount == 4 && events.failedCount == 0 &&
              model.prefillRows == 4 * 193 && cache.snapshot().activeRequests == 0,
          "a missing prefix state stranded dependent requests");
}

void testSharedPrefillDoesNotBlockUnrelatedWork() {
  for (bool images : {false, true}) {
    test::EngineHarness h({.pages = 64});
    Executor &model = h.model;
    Events &events = h.events;
    engine::Engine &engine = h.engine;
    for (uint32_t id = 1; id <= 4; ++id) {
      auto value = request(id, std::vector<uint32_t>(193, images ? 7 : id));
      if (images) {
        value.images = {{0, 16, 8, 8, id, id}};
        value.imagePixels.assign(value.images.front().pixelBytes(splash::ops::kImagePatchPixels), 1);
      }
      engine.submit(std::move(value));
    }
    static_cast<void>(tickAt(h, 0));
    require(model.requests.size() == 4 &&
                engine.snapshot().scheduler.waitingPrefix == 0,
            "unrelated token or image prefixes were serialized");
    h.runUntilIdle();
    require(model.prefillRows == 4 * 193 && events.completedCount == 4,
            "unrelated work incorrectly reused a shared state");
  }
}

void testSharedPrefillHonorsPriorityAndLateArrival() {
  for (bool foreground : {false, true}) {
    test::EngineHarness h({.pages = 512});
    Executor &model = h.model;
    Events &events = h.events;
    engine::Engine &engine = h.engine;
    auto producer = request(1, std::vector<uint32_t>(5001, 7));
    producer.priority = RequestPriority::Background;
    engine.submit(std::move(producer));
    static_cast<void>(tickAt(h, 0));
    auto waiter = request(2, std::vector<uint32_t>(5001, 7));
    waiter.priority = foreground ? RequestPriority::Foreground
                                : RequestPriority::Background;
    engine.submit(std::move(waiter));
    static_cast<void>(tickAt(h, 1));
    static_cast<void>(tickAt(h, 2));
    require(model.requests.size() == (foreground ? 2u : 1u),
            "prefix admission ignored priority or a late arrival");
    h.runUntilIdle();
    require(events.completedCount == 2 && events.failedCount == 0,
            "late prefix waiter did not finish");
    if (!foreground)
      require(model.prefillRows == 5010 && model.restored == 4992,
              "late arrival missed the producer's planned replay point");
  }
}

// The first 2048 rows are already in flight when the sibling arrives.
// A 4272-token prompt has no intermediate checkpoint. A shared boundary
// can still be captured if its whole draft window lies ahead.
void testLateSharedPrefixBeforeFirstCheckpoint() {
  const std::array<std::pair<uint32_t, bool>, 4> cases{
      {{4064, false}, {4096, false}, {4224, false}, {4224, true}}};
  for (const auto &[shared, denied] : cases) {
    test::EngineHarness h({.pages = 4096, .window = CacheWindowPolicy{64, 10}});
    if (denied)
      h.model.denyReservationAt = shared;
    std::vector<uint32_t> prompt(4272, 7);
    h.engine.submit(request(1, prompt));
    require(h.tick() && h.engine.commandInFlight() && h.model.prefillRows == 2048,
            "the producer's first chunk did not start");
    std::fill(prompt.begin() + shared, prompt.end(), 8);
    h.engine.submit(request(2, prompt));
    h.runUntilIdle();
    const uint32_t reused = shared >= 4096 && !denied ? shared : 0;
    require(h.events.completedCount == 2 && h.events.failedCount == 0 &&
                h.model.restored == reused && h.model.prefillRows == 2 * prompt.size() - reused,
            "a late sibling recomputed an available prefix or restored an incomplete draft window");
  }
}

// Late siblings sharing the producer's prompt up to 5984 extend its plan once
// its command ends at its checkpoint at 4096, refused or not, where its draft
// state is complete.
void testLateSharedPrefillExtendsTheProducerPlan() {
  for (bool denyCheckpoint : {false, true}) {
    test::EngineHarness h({.pages = 512});
    Executor &model = h.model;
    Events &events = h.events;
    engine::Engine &engine = h.engine;
    if (denyCheckpoint)
      model.denyReservationAt = 4096;
    engine.submit(request(1, std::vector<uint32_t>(6601, 7)));
    static_cast<void>(tickAt(h, 0));
    for (uint32_t id = 2; id <= 4; ++id) {
      std::vector<uint32_t> branch(6601, 7);
      std::fill(branch.begin() + 6000, branch.end(), id + 10);
      engine.submit(request(id, branch));
    }
    h.runUntilIdle();
    require(events.completedCount == 4 && events.failedCount == 0 &&
                model.prefillRows == 6601 + 3 * (6601 - 5984) &&
                model.restored == 3 * 5984,
            "late siblings recomputed the prefix after the producer's checkpoint");
  }
}

// A late sibling gets a new boundary only where a whole draft window can still be
// captured for it: past the producer's command end (7232) or a boundary planned
// before it (6976), not at 5600; sharing a planned checkpoint (8192) makes that
// one a junction. (The producer resumes off the chunk grid, at 1056.)
void testLateSiblingBoundaryNeedsAWholeDraftWindow() {
  test::EngineHarness h({.pages = 2048});
  engine::Cache &resources = h.cache;
  Executor &executor = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  std::vector<uint32_t> prompt(12001);
  std::iota(prompt.begin(), prompt.end(), 1);
  const auto branch = [&](uint32_t shared, uint32_t first) {
    std::vector<uint32_t> result(prompt.begin(), prompt.begin() + shared);
    result.resize(shared + 200);
    std::iota(result.begin() + shared, result.end(), first);
    return result;
  };
  // Its replay point is where the producer resumes, and another
  // conversation's KV goes on with the prompt to 6400, where the producer
  // plans a junction; that conversation's checkpoint at 4096 is evicted.
  engine.submit(request(1, std::vector<uint32_t>(prompt.begin(), prompt.begin() + 1057)));
  h.runUntilIdle();
  engine.submit(request(2, branch(6400, 900'000)));
  h.runUntilIdle();
  require(test::evictStep(resources).gave() &&
              resources.snapshot().stateCache.checkpointEntries == 0,
          "the other conversation's checkpoint was not evicted");
  engine.submit(request(3, prompt));
  double now = 1;
  tickUntil(h, now,
            [&] {
              return !engine.commandInFlight() && executor.requests.contains(3) &&
                     executor.requests.at(3).position == 3104;
            },
            "the producer did not run its first command");
  executor.holdPrefillUntil = std::make_shared<std::atomic<bool>>(false);
  static_cast<void>(tickAt(h, now++));
  require(engine.commandInFlight() && executor.requests.at(3).position == 5152,
          "the producer's command did not pass its checkpoint");
  const std::array<std::pair<uint64_t, uint32_t>, 4> siblings{
      {{4, 5600}, {5, 6976}, {6, 7232}, {7, 8192}}};
  for (const auto &[id, shared] : siblings)
    engine.submit(request(id, branch(shared, 1'000'000 * static_cast<uint32_t>(id))));
  // The command's completion plans the siblings' boundaries.
  *executor.holdPrefillUntil = true;
  static_cast<void>(tickAt(h, now++));
  const auto &boundaries = executor.plans.at(3).boundaries;
  const auto planned = [&](uint32_t tokens) {
    return std::any_of(boundaries.begin(), boundaries.end(),
                       [&](const DraftBoundaryPlan &boundary) {
                         return boundary.boundary == tokens;
                       });
  };
  require(!engine.commandInFlight() && !planned(5600) && planned(6400) && planned(6976) &&
              planned(7232) && planned(8192),
          "late siblings' boundaries ignored the draft window");
  tickUntil(h, now, [&] { return idle(engine); }, "the requests did not finish");
  const auto start = [&](uint64_t id) {
    const auto found = std::find(events.startIds.begin(), events.startIds.end(), id);
    return events.starts.at(static_cast<size_t>(found - events.startIds.begin()));
  };
  require(start(3) == 1056 && start(4) == 4096 && start(5) == 6976 && start(6) == 7232 &&
              start(7) == 8192,
          "a late sibling did not resume from the producer's state it shares");
  const auto counters = engine.snapshot();
  require(counters.checkpointPublications == 2 && events.completedCount == 7 &&
              events.failedCount == 0 &&
              resources.lookup(branch(8192, 2'000'000), {}).resumeBoundary() == 8192,
          "the checkpoint a late sibling shares was not published as a junction");
}

// A late sibling sharing the producer's prompt up to its planned checkpoint
// (6144) or past it (6784) gets that checkpoint, or a junction after it, as its
// junction; the producer's next command ends there, and a junction past the
// checkpoint takes its place, so the command does not capture the checkpoint.
void testLateSiblingJunctionAtOrPastAPlannedCheckpoint() {
  for (const uint32_t shared : {6144u, 6784u}) {
    test::EngineHarness h({.pages = 2048, .engine = {.prefillCheckpointTokens = 2048}});
    engine::Cache &resources = h.cache;
    Executor &executor = h.model;
    Events &events = h.events;
    engine::Engine &engine = h.engine;
    std::vector<uint32_t> prompt(12001);
    std::iota(prompt.begin(), prompt.end(), 1);
    const auto branch = [&](uint32_t first) {
      std::vector<uint32_t> result(prompt.begin(), prompt.begin() + shared);
      result.resize(shared + 200);
      std::iota(result.begin() + shared, result.end(), first);
      return result;
    };
    engine.submit(request(1, std::vector<uint32_t>(prompt.begin(), prompt.begin() + 1057)));
    h.runUntilIdle();
    engine.submit(request(2, prompt));
    double now = 1;
    tickUntil(h, now,
              [&] {
                return !engine.commandInFlight() && executor.requests.contains(2) &&
                       executor.requests.at(2).position == 3104;
              },
              "the producer did not run its first command");
    executor.holdPrefillUntil = std::make_shared<std::atomic<bool>>(false);
    static_cast<void>(tickAt(h, now++));
    require(engine.commandInFlight() && executor.requests.at(2).position == 5152,
            "the producer's command did not pass its checkpoint");
    engine.submit(request(3, branch(1'000'000)));
    *executor.holdPrefillUntil = true;
    tickUntil(h, now, [&] { return idle(engine); }, "the requests did not finish");
    const auto captured = [&](uint32_t tokens) {
      return std::count_if(executor.captures.begin(), executor.captures.end(),
                           [&](const Executor::Capture &capture) {
                             return capture.requestId == 2 && capture.tokens == tokens;
                           });
    };
    require(captured(6144) == (shared == 6144 ? 1 : 0) && captured(shared) == 1,
            "the producer captured a checkpoint its junction retires at once");
    const auto counters = engine.snapshot();
    require(events.completedCount == 3 && events.failedCount == 0 &&
                events.starts.back() == shared && counters.captureCuts == 1 &&
                counters.junctionMaterializations == 1 && counters.checkpointPublications == 2 &&
                counters.checkpointPublicationFailures == 0 &&
                resources.lookup(branch(2'000'000), {}).resumeBoundary() == shared,
            "the sibling did not resume from the producer's junction after one command");
  }
}

// A sibling's shared boundary on one of the producer's checkpoints makes that
// checkpoint a state the sibling resumes from: it is published as a junction
// and outlives the producer's later progress instead of rolling with it.
void testSharedJunctionAtACheckpointIsReusable() {
  test::EngineHarness h({.pages = 512});
  engine::Cache &resources = h.cache;
  Executor &executor = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  // The producer checkpoints at 4096; the sibling shares its first 4100
  // tokens.
  std::vector<uint32_t> prompt(8193);
  std::iota(prompt.begin(), prompt.end(), 1);
  auto producer = request(1, prompt);
  // Admitted first, it plans the sibling's junction on its own checkpoint.
  producer.priority = RequestPriority::Foreground;
  engine.submit(std::move(producer));
  std::vector<uint32_t> sibling(prompt.begin(), prompt.begin() + 4100);
  sibling.resize(4200, 0);
  engine.submit(request(2, sibling));
  h.runUntilIdle();
  const auto counters = engine.snapshot();
  require(events.starts.at(1) == 4096 &&
              executor.restored == 4096,
          "the sibling did not resume from the producer's shared boundary");
  require(counters.junctionMaterializations == 1 && counters.checkpointPublications == 0 &&
              counters.resources.stateCache.checkpointRetirements == 0 &&
              counters.resources.stateCache.checkpointEntries == 0,
          "the shared boundary was published as a rolling checkpoint");
  std::vector<uint32_t> next(prompt.begin(), prompt.begin() + 4100);
  next.resize(4140, 1);
  require(resources.lookup(next, {}).resumeBoundary() == 4096,
          "the producer's later progress retired the shared junction");
}

void testSharedPrefillCapacityFailureDoesNotDeadlock() {
  test::EngineHarness h({.pages = 8});
  h.storage.budgetPages = 4;
  engine::Cache &cache = h.cache;
  Executor &model = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  for (uint32_t id = 1; id <= 4; ++id)
    engine.submit(request(id, std::vector<uint32_t>(193, 7)));
  for (uint32_t step = 0; step < 64 && !idle(engine); ++step)
    static_cast<void>(tickAt(h, step * 1000));
  require(idle(engine) && cache.snapshot().activeRequests == 0 &&
              model.requests.empty() && events.emitted == 0,
          "capacity failure stranded a shared prefix producer or waiter");
  engine.submit(request(5, std::vector<uint32_t>(33, 9)));
  h.runUntilIdle();
  require(events.outputs[5] == std::vector<uint32_t>{42},
          "capacity failure prevented subsequent service");
}

// A request that fails in an admission pass, naming its lane at its start,
// stays listed until the pass ends; a sibling admitted after it in the same
// pass plans no junction for it.
void testSiblingFailedInTheAdmissionPassGetsNoJunction() {
  test::EngineHarness h({.pages = 64});
  Executor &executor = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  // 64 shared tokens, then 33 of each one's own.
  std::vector<uint32_t> prompt(97);
  std::iota(prompt.begin(), prompt.end(), 1);
  // Alone, the first cannot get its state: it fails at once.
  executor.deniedBegins = 1;
  engine.submit(request(1, prompt));
  std::fill(prompt.begin() + 64, prompt.end(), 7);
  engine.submit(request(2, prompt));
  static_cast<void>(tickAt(h, 1));
  require(events.capacityExhaustedCount == 1 && events.startIds == std::vector<uint64_t>{2},
          "the two requests were not admitted in one pass");
  const std::string &message = events.failureDetails.front().first;
  require(message.starts_with("could not allocate request state: ") &&
              message.find("; the request, a Resident lane of 97 tokens at its start, ") != std::string::npos,
          "the request alone without its state did not fail naming its lane at its start: " + message);
  h.runUntilIdle();
  const auto &boundaries = executor.plans.at(2).boundaries;
  require(std::none_of(boundaries.begin(), boundaries.end(),
                       [](const DraftBoundaryPlan &boundary) {
                         return boundary.boundary == 64;
                       }) &&
              engine.snapshot().junctionMaterializations == 0 && events.completedCount == 1,
          "a sibling planned a junction for a request that failed before it");
}

// A cold request publishes its replay state; once that state is gone, the
// next request over the same prompt rebuilds it where the KV still matches,
// as a replay state, and the one after resumes from it.
void testColdPublishesReplayStateAndRebuildsALostOne() {
  test::EngineHarness h({.pages = 32, .engine = {.maxContext = 102400}});
  engine::Cache &resources = h.cache;
  Executor &executor = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  require(engine.snapshot().maximumContextTokens == 102400,
          "snapshot lost the configured context limit");
  std::vector<uint32_t> prompt(65);
  for (uint32_t i = 0; i < prompt.size(); ++i)
    prompt[i] = i + 1;

  engine.submit(request(1, prompt));
  h.runUntilIdle();
  require(executor.prefillRows == 65 && executor.reservations == 1 &&
              engine.snapshot().replayStatePublications == 1,
          "cold request did not retain its latest Page32 replay state");
  require(events.starts.size() == 1 && events.starts[0] == 0,
          "cold request reported a cache hit");

  require(test::stateStep(resources, ReclaimClass::InUse).gave(),
          "test could not remove the latest replay state");
  engine.submit(request(2, prompt));
  h.runUntilIdle();
  require(executor.restored == 0 && executor.prefillRows == 130 &&
              executor.reservations == 2 &&
              engine.snapshot().replayStatePublications == 2 &&
              engine.snapshot().junctionMaterializations == 0,
          "second request did not rebuild the lost replay state");
  require(events.starts.size() == 2 &&
              events.starts[1] == 0,
          "KV-only replay was reported as a state hit");

  engine.submit(request(3, prompt));
  h.runUntilIdle();
  require(executor.restored == 64 && executor.prefillRows == 131,
          "cache hit did not replay exactly one real input token");
  require(events.starts.size() == 3 && events.starts[2] == 64,
          "state-backed hit accounting is wrong");
  require(events.completedCount == 3 && events.failedCount == 0 &&
              events.emitted == 3,
          "request lifecycle did not complete cleanly");
}

void testConcurrentDuplicateStateIsCapturedOnce() {
  test::EngineHarness h({.pages = 32});
  Executor &executor = h.model;
  engine::Engine &engine = h.engine;
  std::vector<uint32_t> prompt(65);
  for (uint32_t index = 0; index < prompt.size(); ++index)
    prompt[index] = index + 1;

  engine.submit(request(101, prompt));
  engine.submit(request(102, prompt));
  h.runUntilIdle();

  // The second request restores the first publication without reserving a
  // redundant lane or capturing the same state again.
  const auto snapshot = engine.snapshot();
  require(executor.reservationAttempts == 1 && executor.reservations == 1,
          "duplicate state publication captured the state twice");
  require(snapshot.resources.stateCache.entries == 1 &&
              snapshot.resources.stateCache.publications == 1 &&
              snapshot.cacheHits == 1 && executor.prefillRows == 66 &&
              snapshot.replayStatePublications == 1 &&
              snapshot.replayStatePublicationFailures == 0,
          "duplicate state publication was not reused and accounted");
}

// A prompt's replay state is its last whole page before its generation
// prompt, or before its last token when that is unknown.
void testReplayStateEndsBeforeTheGenerationPrompt() {
  test::EngineHarness h({.pages = 32});
  engine::Cache &resources = h.cache;
  Executor &executor = h.model;
  engine::Engine &engine = h.engine;
  struct Case {
    uint32_t tokens;
    uint32_t generationPromptTokens;
    uint32_t replayBoundary;
  };
  uint64_t id = 0;
  for (const Case &test : {Case{97, 0, 96}, Case{97, 7, 64}, Case{103, 7, 96},
                           Case{33, 7, 0}}) {
    std::vector<uint32_t> prompt(test.tokens);
    std::iota(prompt.begin(), prompt.end(), static_cast<uint32_t>(++id * 1000));
    EngineRequest value = request(id, prompt);
    value.generationPromptTokens = test.generationPromptTokens;
    engine.submit(std::move(value));
    h.runUntilIdle();
    require(resources.lookup(prompt, {}).resumeBoundary() == test.replayBoundary,
            "the replay state did not end before the generation prompt");
  }
  require(executor.reservations == 3,
          "a generation prompt within the first page left a replay state");
}

// A next turn that renders the generation prompt differently diverges inside
// it (at N-4, as Qwen3.6 without reasoning does). Only a replay state before
// the generation prompt serves it.
void testFollowUpResumesBeforeTheGenerationPrompt() {
  const auto followUp = [](uint32_t generationPromptTokens) {
    test::EngineHarness h({.pages = 32});
    Executor &executor = h.model;
    Events &events = h.events;
    engine::Engine &engine = h.engine;
    std::vector<uint32_t> prompt(97);
    std::iota(prompt.begin(), prompt.end(), 1);
    EngineRequest turn = request(1, prompt);
    turn.generationPromptTokens = generationPromptTokens;
    engine.submit(std::move(turn));
    h.runUntilIdle();
    prompt.resize(93);
    prompt.resize(133, 500);
    engine.submit(request(2, prompt));
    h.runUntilIdle();
    return std::pair{executor.plans.at(1), events.starts.at(1)};
  };
  const auto [plan, start] = followUp(7);
  require(plan.boundaries.size() == 2 && plan.boundaries[0].boundary == 64 &&
              plan.boundaries[1].boundary == 97,
          "the replay state was not planned before the generation prompt");
  require(start == 64,
          "the follow-up did not resume before the generation prompt");
  require(followUp(0).second == 0,
          "a replay state past the divergence served the follow-up");
}

// A conversation's turn: its prompt, the last 7 tokens of it the generation
// prompt, and an output limit, which the test model's decode, emitting
// token 42, reaches.
EngineRequest conversationTurn(uint64_t id, const std::vector<uint32_t> &prompt, uint32_t output) {
  EngineRequest turn = request(id, prompt);
  turn.generationPromptTokens = 7;
  turn.maxNewTokens = output;
  return turn;
}

// The prompt of the turn after one of `prompt` that generated `output`
// tokens, which continues it exactly: those tokens, the line feed after
// their end, and 40 tokens of its own.
std::vector<uint32_t> nextTurn(std::vector<uint32_t> prompt, uint32_t output) {
  prompt.resize(prompt.size() + output, 42);
  prompt.push_back(198);
  prompt.resize(prompt.size() + 40, 500);
  return prompt;
}

// The boundaries of the states the request's decode cycles captured, and
// the tokens each cycle stored, past the prompt's.
std::vector<std::pair<uint32_t, uint64_t>> decodeCaptures(const Executor &executor,
                                                          uint64_t id, uint32_t prompt) {
  std::vector<std::pair<uint32_t, uint64_t>> captured;
  for (const Executor::Capture &capture : executor.captures)
    if (capture.requestId == id && capture.end > prompt)
      captured.emplace_back(capture.tokens, capture.end);
  return captured;
}

// The states a claim takes up to what is in use, writing what needs a write:
// a Start's, which takes the resume point too.
void reclaimUpToInUse(engine::Cache &cache) {
  static_cast<void>(test::takeStates(cache, {.cls = ClaimClass::Start}));
}

// A request keeps its reply's state at the last whole page of the tokens its
// KV holds, which its decode captured where it crossed that page: a
// checkpoint beside the prompt's replay point, which its conversation's next
// turn resumes from. On a model that captures no state in decode, the next
// turn resumes at the prompt's replay point, and decode captures nothing.
void testReplyStateResumesTheNextTurn() {
  const auto nextStart = [](bool decodeStateCaptures) {
    test::EngineHarness h({.pages = 32});
    engine::Cache &resources = h.cache;
    Executor &executor = h.model;
    Events &events = h.events;
    engine::Engine &engine = h.engine;
    executor.decodeFinishes = false;
    executor.decodeStateCaptures = decodeStateCaptures;
    double now = 1;
    // 97 prompt tokens and 70 of output, one a cycle: their last whole page
    // ends at 160.
    std::vector<uint32_t> prompt(97);
    std::iota(prompt.begin(), prompt.end(), 1);
    engine.submit(conversationTurn(1, prompt, 70));
    tickUntil(h, now, [&] { return idle(engine); }, "the turn did not complete");
    const bool kept = decodeStateCaptures;
    using Captures = std::vector<std::pair<uint32_t, uint64_t>>;
    require(decodeCaptures(executor, 1, 97) ==
                (kept ? Captures{{128, 128}, {160, 160}} : Captures{}),
            "decode did not capture the state of each page it crossed, and only then");
    const StateCacheSnapshot cached = resources.snapshot().stateCache;
    require(cached.entries == (kept ? 2U : 1U) && cached.checkpointEntries == (kept ? 1U : 0U),
            "the reply's state was not a checkpoint beside the replay point");
    engine.submit(conversationTurn(2, nextTurn(prompt, 70), 1));
    tickUntil(h, now, [&] { return idle(engine); }, "the next turn did not complete");
    return events.starts.at(1);
  };
  require(nextStart(true) == 160, "the next turn did not resume where the reply's KV ends");
  require(nextStart(false) == 64, "a model that captures no state in decode kept a reply's");
}

// A cycle that retains several tokens captures the state of the page they
// cross, never one past the tokens whose KV it stores, and the next turn
// resumes at the reply's last whole page.
void testReplyStatesFollowSpeculativeCycles() {
  test::EngineHarness h({.pages = 32});
  Executor &executor = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  executor.decodeFinishes = false;
  // Each cycle accepts six of seven drafted tokens: seven tokens a cycle.
  executor.speculativeCounts = {{1, {7, 6}}};
  double now = 1;
  std::vector<uint32_t> prompt(97);
  std::iota(prompt.begin(), prompt.end(), 1);
  engine.submit(conversationTurn(1, prompt, 105));
  tickUntil(h, now, [&] { return idle(engine); }, "the turn did not complete");
  // The cycles from 125, 153 and 188 cross 128, 160 and 192.
  require(decodeCaptures(executor, 1, 97) ==
              std::vector<std::pair<uint32_t, uint64_t>>{{128, 132}, {160, 160}, {192, 195}},
          "a speculative cycle did not capture the page it crossed");
  engine.submit(conversationTurn(2, nextTurn(prompt, 105), 1));
  tickUntil(h, now, [&] { return idle(engine); }, "the next turn did not complete");
  require(events.starts.at(1) == 192, "the next turn did not resume at the reply's last page");
}

// A reply whose states hold no bytes keeps each page's, so a next turn that
// renders it back only in part (75 of 150 tokens, to 172) resumes at the last
// page it shares (160). States with bytes roll as before: the reply keeps its
// last, past where the next turn leaves it, which resumes at the prompt's
// replay point (64).
void testLengthReplyStatesResumeWhereTheReplyIsLeft() {
  const auto nextStart = [](bool lengthStates) {
    test::EngineHarness h({.pages = 64});
    h.model.decodeFinishes = false;
    h.model.lengthStates = lengthStates;
    double now = 1;
    std::vector<uint32_t> prompt(97);
    std::iota(prompt.begin(), prompt.end(), 1);
    h.engine.submit(conversationTurn(1, prompt, 150));
    tickUntil(h, now, [&] { return idle(h.engine); }, "the turn did not complete");
    const StateCacheSnapshot cached = h.cache.snapshot().stateCache;
    require(cached.checkpointEntries == (lengthStates ? 4U : 1U),
            "the reply did not keep each page's state of no bytes, and only those");
    h.engine.submit(conversationTurn(2, nextTurn(prompt, 75), 1));
    tickUntil(h, now, [&] { return idle(h.engine); }, "the next turn did not complete");
    require(h.model.restored == h.events.starts.at(1), "the next turn's start and its model's restore disagree");
    return h.events.starts.at(1);
  };
  require(nextStart(true) == 160, "the next turn did not resume at the last page it shares with the reply");
  require(nextStart(false) == 64, "a reply's states with bytes did not roll");
}

// A reply of 30 pages whose states hold no bytes (97 tokens and 960, states
// at 128 to 1056) keeps its last 4 (Engine::kReplyTailStates), at 960 to
// 1056. A next turn that renders it back 63 tokens short of its end (to 994)
// resumes at the last page it shares (992), and the tail's other states but
// the reply's last retire. Of 17 replies of 5 pages, the tails of 16 stay
// (Engine::kReplyTails): each reply's last state and 48 of the 51 states
// behind them, where without the bound 68 stayed.
void testAReplyKeepsATailOfItsStatesOfNoBytes() {
  // The next turn's start where it renders `rendered` of the reply's 960
  // tokens back, and the checkpoints cached after it.
  const auto nextStart = [](uint32_t rendered) {
    test::EngineHarness h({.pages = 96});
    h.model.decodeFinishes = false;
    h.model.lengthStates = true;
    double now = 1;
    std::vector<uint32_t> prompt(97);
    std::iota(prompt.begin(), prompt.end(), 1);
    h.engine.submit(conversationTurn(1, prompt, 960));
    // More ticks than tickUntil gives a turn.
    for (uint32_t step = 0; step < 4000 && !idle(h.engine); ++step)
      static_cast<void>(h.engine.tick(now++));
    require(idle(h.engine), "the turn did not complete");
    require(h.cache.snapshot().stateCache.checkpointEntries == 4,
            "a reply of 30 pages did not keep 4 states of no bytes");
    h.engine.submit(conversationTurn(2, nextTurn(prompt, rendered), 1));
    tickUntil(h, now, [&] { return idle(h.engine); }, "the next turn did not complete");
    require(h.model.restored == h.events.starts.at(1), "the next turn's start and its model's restore disagree");
    return std::pair{h.events.starts.at(1), h.cache.snapshot().stateCache.checkpointEntries};
  };
  // The 4 kept are the last: 1056, 1024, 992 and 960, and none at 928.
  require(nextStart(960).first == 1056 && nextStart(897).first == 992 && nextStart(865).first == 960,
          "the next turn did not resume at the last page it shares with the reply's tail");
  require(nextStart(833).first == 64, "a reply kept a state of no bytes before its tail");
  require(nextStart(897).second <= 2, "the states of a reply's tail did not retire once a turn went on from it");
  test::EngineHarness h({.pages = 512});
  h.model.decodeFinishes = false;
  h.model.lengthStates = true;
  double now = 1;
  for (uint32_t conversation = 0; conversation < 17; ++conversation) {
    std::vector<uint32_t> prompt(97);
    std::iota(prompt.begin(), prompt.end(), 1000 * conversation + 1);
    h.engine.submit(conversationTurn(conversation + 1, prompt, 160));
    tickUntil(h, now, [&] { return idle(h.engine); }, "a turn did not complete");
  }
  const uint64_t kept = h.cache.snapshot().stateCache.checkpointEntries;
  require(kept == 17 + 48, "17 replies of 5 pages kept " + std::to_string(kept) + " states of no bytes");
}

// --log-reuse-divergence on: a prompt that differs from a cached one in one
// token (at 100, of its fourth page) logs that token, the cached block's ids
// and the prompt's from there, and the KV end the start reports (96).
void testReuseDivergenceIsLogged() {
  test::HarnessOptions options{.pages = 64};
  options.engine.logReuseDivergence = true;
  test::EngineHarness h(options);
  double now = 1;
  std::vector<uint32_t> prompt(200);
  std::iota(prompt.begin(), prompt.end(), 1);
  h.engine.submit(conversationTurn(1, prompt, 1));
  tickUntil(h, now, [&] { return idle(h.engine); }, "the first request did not complete");
  prompt[100] = 9999;
  const std::string log = test::capturedStderr([&] {
    h.engine.submit(conversationTurn(2, prompt, 1));
    tickUntil(h, now, [&] { return idle(h.engine); }, "the second request did not complete");
  });
  const engine::StartFound &found = h.events.startsFound.at(1);
  const std::string expected = "Reuse divergence · request 2 · cached " + std::to_string(found.matchedPromptTokens) +
                               " · KV 96 · page 3 · token 100 · cached ids 101 102 103 104 105 106 107 108 · "
                               "prompt ids 9999 102 103 104 105 106 107 108";
  require(log.find(expected) != std::string::npos, "the divergence was not logged as expected: " + log);
  // The start's own report: its KV ends at 96, past the state it resumed
  // from by the tokens it reports.
  require(found.prefixTokens == 96 && found.reuseEnd == ReuseEnd::KvWithoutState &&
              found.matchedPromptTokens + found.reuseEndTokens == 96,
          "the start reported another end of its reuse than the log (KV " + std::to_string(found.prefixTokens) +
              ", resumed " + std::to_string(found.matchedPromptTokens) + ", end " +
              std::to_string(static_cast<int>(found.reuseEnd)) + " by " + std::to_string(found.reuseEndTokens) + ")");
}

// Three longer lanes fill the others, so a Foreground arrival takes the
// fourth's.
void fillOtherLanes(engine::Engine &engine) {
  for (uint64_t id = 11; id <= 13; ++id) {
    EngineRequest filler = request(id, std::vector<uint32_t>(300, static_cast<uint32_t>(id)));
    filler.maxNewTokens = 3000;
    engine.submit(std::move(filler));
  }
}

// The request's decode captured the state at `tokens` in a cycle that stored
// exactly those tokens.
bool capturedAt(const Executor &executor, uint64_t id, uint32_t tokens) {
  return std::ranges::any_of(executor.captures, [&](const Executor::Capture &capture) {
    return capture.requestId == id && capture.tokens == tokens && capture.end == tokens;
  });
}

// Request 1 replies to the 60 tokens of `prompt`, whose replay point is at
// 32, with 80 tokens, one a cycle, beside three longer lanes: once the cycle
// that captures 128 has stored exactly 128 tokens, request 5 arrives at
// Foreground priority to take its lane.
void preemptReplyAtItsPage(test::EngineHarness &h, double &now, const std::vector<uint32_t> &prompt) {
  fillOtherLanes(h.engine);
  h.engine.submit(conversationTurn(1, prompt, 80));
  tickUntil(h, now, [&] { return capturedAt(h.model, 1, 128); },
            "decode did not capture the page its KV ended at");
  EngineRequest arriving = request(5, std::vector<uint32_t>(9, 5));
  arriving.priority = RequestPriority::Foreground;
  h.engine.submit(std::move(arriving));
}

// A lane preempted right after the cycle that captured the page its KV ends
// at resumes from a state below it, as a resume keeps a token to replay,
// and its replay publishes a checkpoint below that page. The page's state
// is still the reply's deepest, which the next turn resumes from.
void testPreemptedReplyKeepsItsDeepestState() {
  test::EngineHarness h({.pages = 512});
  Executor &executor = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  executor.decodeFinishes = false;
  double now = 1;
  std::vector<uint32_t> prompt(60);
  std::iota(prompt.begin(), prompt.end(), 1);
  preemptReplyAtItsPage(h, now, prompt);
  tickUntil(h, now, [&] { return events.usage.contains(1); }, "the turn did not complete");
  require(executor.suspensions == 1 && executor.restored == 32,
          "the lane did not resume from below the page its KV ended at");
  engine.submit(conversationTurn(2, nextTurn(prompt, 80), 1));
  tickUntil(h, now, [&] { return events.usage.contains(2); }, "the next turn did not complete");
  for (uint64_t id = 11; id <= 13; ++id)
    engine.cancel(id, 0.0);
  tickUntil(h, now, [&] { return idle(engine); }, "the fillers did not end");
  require(events.starts.back() == 128, "the next turn did not resume at the reply's deepest state");
}

// A preempted reply's checkpoint, which its lane's resume restores from if
// memory holds it, is as opportunistic as a running one's: reclaim drops it
// rather than writing it to the SSD tier.
void testPreemptedReplyCheckpointIsDropped() {
  test::EngineHarness h({.pages = 512});
  Executor &executor = h.model;
  engine::Engine &engine = h.engine;
  executor.decodeFinishes = false;
  executor.offloadTier = std::make_shared<OffloadControl>();
  executor.offloadTier->ready = true;
  double now = 1;
  std::vector<uint32_t> prompt(60);
  std::iota(prompt.begin(), prompt.end(), 1);
  preemptReplyAtItsPage(h, now, prompt);
  tickUntil(h, now, [&] { return executor.suspensions == 1 && !engine.commandInFlight(); },
            "the arrival did not take the reply's lane");
  require(h.cache.snapshot().stateCache.checkpointEntries > 0, "the preempted reply kept no checkpoint");
  reclaimUpToInUse(h.cache);
  const StateCacheSnapshot cached = h.cache.snapshot().stateCache;
  require(cached.offloads == 0 && cached.checkpointEntries == 0,
          "reclaim wrote a preempted reply's checkpoint rather than dropping it");
  for (const uint64_t id : {1, 5, 11, 12, 13})
    engine.cancel(id, 0.0);
  tickUntil(h, now, [&] { return idle(engine); }, "the requests did not end");
}

// A lane suspended with a reply WriteBehind::kMinimumTokens past its prompt's replay point keeps its newest reply
// state (Cache::keepReply), whatever its client: a reclaim meanwhile writes it, once, rather than drop it, and the
// lane resumes from it, not from its prompt's replay point (32), which would replay its whole reply. A shorter
// reply's state is dropped (testPreemptedReplyCheckpointIsDropped). The suspension comes mid-page, as a resume
// replays a token at least: a state at the page the lane's KV ends at serves its next turn, not its resume.
void testALongPreemptedReplyKeepsItsNewestState() {
  test::EngineHarness h({.pages = 512});
  Executor &executor = h.model;
  engine::Engine &engine = h.engine;
  executor.decodeFinishes = false;
  executor.offloadTier = std::make_shared<OffloadControl>();
  executor.offloadTier->ready = true;
  executor.restoreControl->ready = true;
  std::vector<uint32_t> prompt(60);
  std::iota(prompt.begin(), prompt.end(), 1);
  fillOtherLanes(engine);
  engine.submit(conversationTurn(1, prompt, 2400));
  h.runUntil([&] { return capturedAt(executor, 1, 2112) && h.events.outputs[1].size() >= 2112 - 60 + 10; },
             "decode did not pass its page at 2112", 100'000);
  EngineRequest arriving = request(5, std::vector<uint32_t>(9, 5));
  arriving.priority = RequestPriority::Foreground;
  engine.submit(std::move(arriving));
  h.runUntil([&] { return executor.suspensions == 1 && !engine.commandInFlight(); },
             "the arrival did not take the reply's lane", 100'000);
  reclaimUpToInUse(h.cache);
  const StateCacheSnapshot cached = h.cache.snapshot().stateCache;
  require(cached.offloads == 1, "reclaim did not write a long preempted reply's newest state once (" +
                                    std::to_string(cached.offloads) + " writes)");
  engine.cancel(5, 0.0);
  h.runUntil([&] { return executor.restored != 0; }, "the reply did not resume", 100'000);
  require(executor.restored >= 2080, "the reply resumed at " + std::to_string(executor.restored) +
                                         ", not at its newest state");
  for (const uint64_t id : {1, 11, 12, 13})
    engine.cancel(id, 0.0);
  h.runUntil([&] { return idle(engine); }, "the requests did not end", 100'000);
}

// A running reply's checkpoint that reclaim takes is dropped rather than
// written to the SSD tier, as the lane's next one replaces it a page on.
void testRunningReplyCheckpointIsDropped() {
  test::EngineHarness h({.pages = 512});
  Executor &executor = h.model;
  engine::Engine &engine = h.engine;
  executor.decodeFinishes = false;
  executor.offloadTier = std::make_shared<OffloadControl>();
  executor.offloadTier->ready = true;
  double now = 1;
  std::vector<uint32_t> prompt(60);
  std::iota(prompt.begin(), prompt.end(), 1);
  engine.submit(conversationTurn(1, prompt, 1000));
  tickUntil(h, now, [&] { return capturedAt(executor, 1, 128) && !engine.commandInFlight(); },
            "decode did not capture the reply's page");
  reclaimUpToInUse(h.cache);
  const StateCacheSnapshot cached = h.cache.snapshot().stateCache;
  require(cached.offloads == 0 && cached.checkpointEvictions == 1,
          "reclaim wrote a running reply's checkpoint rather than dropping it");
  engine.cancel(1, 0.0);
  tickUntil(h, now, [&] { return idle(engine); }, "the reply did not end");
}

// A reply that is cancelled or fails keeps its last rolling checkpoint,
// opportunistic as any reply's, beside its prompt's replay point: a next
// prompt that renders back the tokens up to it resumes there.
void testEndedReplyKeepsItsLastCheckpoint() {
  for (const bool fails : {false, true}) {
    test::EngineHarness h({.pages = 32});
    Executor &executor = h.model;
    Events &events = h.events;
    engine::Engine &engine = h.engine;
    executor.decodeFinishes = false;
    double now = 1;
    std::vector<uint32_t> prompt(97);
    std::iota(prompt.begin(), prompt.end(), 1);
    engine.submit(conversationTurn(1, prompt, 1000));
    tickUntil(h, now, [&] { return events.outputs[1].size() >= 70; },
              "the reply did not cross its pages");
    if (fails) {
      executor.poisonRequest = 1;
      executor.poisonToken = 0xFFFFFFFFU;
    } else {
      engine.cancel(1, 0.0);
    }
    tickUntil(h, now, [&] { return idle(engine); }, "the reply did not end");
    require(events.failedCount == (fails ? 1U : 0U) && events.completedCount == (fails ? 0U : 1U),
            "the reply did not end as it should");
    const StateCacheSnapshot cached = h.cache.snapshot().stateCache;
    require(cached.entries == 2 && cached.checkpointEntries == 1,
            "the ended reply did not keep its last checkpoint beside the replay point");
    const auto emitted = static_cast<uint32_t>(events.outputs[1].size());
    const uint32_t last = decodeCaptures(executor, 1, 97).back().first;
    engine.submit(conversationTurn(2, nextTurn(prompt, emitted), 1));
    tickUntil(h, now, [&] { return idle(engine); }, "the next turn did not complete");
    require(events.starts.back() == last, "the next turn did not resume at the ended reply's last checkpoint");
  }
}

// A conversation whose prompt starts with a head of 3,000 tokens, a system prompt and tools the server marks
// (headTokens), keeps an ordinary state at the head's end: a second conversation sharing the head, the first to
// follow, resumes at the head's last whole page. A head shorter than a draft window keeps one too (#874): a small
// harness's system prompt and tools can lie under one, and it would otherwise never resume past the head. A
// prompt without a head keeps none: the second conversation starts from 0.
void testASecondConversationResumesAtASharedHead() {
  for (const uint32_t headTokens : {3000U, 1024U, 512U, 0U}) {
    test::EngineHarness h({.pages = 1024});
    Events &events = h.events;
    engine::Engine &engine = h.engine;
    double now = 1;
    const auto conversation = [&](uint64_t id, uint32_t seed) {
      std::vector<uint32_t> prompt(3000);
      std::iota(prompt.begin(), prompt.end(), 1);
      prompt.resize(prompt.size() + 1500, seed);
      EngineRequest result = conversationTurn(id, prompt, 8);
      result.headTokens = headTokens;
      return result;
    };
    engine.submit(conversation(1, 20'000));
    tickUntil(h, now, [&] { return idle(engine); }, "the first conversation did not complete");
    engine.submit(conversation(2, 30'000));
    tickUntil(h, now, [&] { return idle(engine); }, "the second conversation did not complete");
    const uint32_t head = headTokens / KvCache::pageTokens * KvCache::pageTokens;
    require(events.starts.back() == head, "head " + std::to_string(headTokens) +
                                              ": the second conversation resumed from " +
                                              std::to_string(events.starts.back()) + ", not " + std::to_string(head));
  }
}

// #874's table: a head of 1,510 tokens (its state at 1,504) and first messages that put the first conversation's
// prompt at 1,524 to 1,635 tokens, its replay point at 1,504 to 1,600. Whatever the first message's length, a second
// conversation of 1,533 tokens sharing only the head resumes at the head; before #876 it did only where the replay
// point fell on the head's last page (prompts of 1,524 and 1,540).
void testASecondConversationResumesAtAShortHeadWhateverTheFirstMessage() {
  constexpr uint32_t kHead = 1510;
  for (const uint32_t first : {1524U, 1540U, 1551U, 1575U, 1635U}) {
    test::EngineHarness h({.pages = 1024});
    Events &events = h.events;
    engine::Engine &engine = h.engine;
    double now = 1;
    const auto conversation = [&](uint64_t id, uint32_t tokens, uint32_t seed) {
      std::vector<uint32_t> prompt(kHead);
      std::iota(prompt.begin(), prompt.end(), 1);
      prompt.resize(tokens, seed);
      EngineRequest result = conversationTurn(id, prompt, 16);
      result.headTokens = kHead;
      return result;
    };
    engine.submit(conversation(1, first, 20'000));
    tickUntil(h, now, [&] { return idle(engine); }, "the first conversation did not complete");
    engine.submit(conversation(2, 1533, 30'000));
    tickUntil(h, now, [&] { return idle(engine); }, "the second conversation did not complete");
    constexpr uint32_t head = kHead / KvCache::pageTokens * KvCache::pageTokens;
    require(events.starts.back() == head, "a first prompt of " + std::to_string(first) +
                                              ": the second conversation resumed from " +
                                              std::to_string(events.starts.back()) + ", not " + std::to_string(head));
  }
}

// A conversation's head often ends in text of its own, as an agent's system prompt ends in its environment block (its
// working directory, its git status). A second conversation whose prompt first differs inside the first's last head
// page shares no state there: heads of 3,010 tokens, whose state is at 3,008, and first differences at 2,980 and 2,995.
// The head's state keeps the lane's last prefill checkpoint below it cached, at 2,048, one more cached state beside the
// head's and the replay point's, and the second conversation resumes there instead of at 0. One whose head's state lies
// below its first difference (2,990 tokens, the state at 2,976) resumes at the head. With decode captures and without.
void testAConversationWhoseHeadEndsDifferentlyResumesBelowIt() {
  constexpr uint32_t kCheckpoint = 2048;
  for (const bool captures : {false, true})
    for (const auto &[headTokens, differs] :
         std::initializer_list<std::pair<uint32_t, uint32_t>>{{3010, 2980}, {3010, 2995}, {2990, 2980}}) {
      test::EngineHarness h({.pages = 1024, .engine = {.prefillCheckpointTokens = kCheckpoint}});
      h.model.decodeStateCaptures = captures;
      h.model.decodeFinishes = false;
      const auto conversation = [&](uint64_t id, uint32_t session, uint32_t output) {
        std::vector<uint32_t> prompt(headTokens + 1500);
        std::iota(prompt.begin(), prompt.end(), 1);
        // The session's own tokens from its first difference on, the head's end among them.
        for (uint32_t index = differs; index < prompt.size(); ++index)
          prompt[index] = session + index;
        EngineRequest result = conversationTurn(id, prompt, output);
        result.headTokens = headTokens;
        return result;
      };
      const std::string variant = "head " + std::to_string(headTokens) + ", first difference at " +
                                  std::to_string(differs) + (captures ? ", decode captures" : ", no decode captures");
      h.engine.submit(conversation(1, 100'000, 150));
      h.runUntil([&] { return idle(h.engine); }, "the first conversation did not complete");
      const StateCacheSnapshot cached = h.cache.snapshot().stateCache;
      h.engine.submit(conversation(2, 200'000, 8));
      h.runUntil([&] { return idle(h.engine); }, "the second conversation did not complete");
      const uint32_t head = headTokens / KvCache::pageTokens * KvCache::pageTokens;
      const uint32_t resumed = head <= differs ? head : kCheckpoint;
      require(h.events.starts.back() == resumed, variant + ": the second conversation resumed from " +
                                                     std::to_string(h.events.starts.back()) + ", not " +
                                                     std::to_string(resumed));
      // Without reply states, the first conversation left the checkpoint, the head's state and the replay point.
      require(captures || (cached.entries == 3 && cached.checkpointEntries == 1),
              variant + ": the head's state did not keep the checkpoint below it beside the replay point");
    }
}

// A new agent session in another directory: the same tools, one long block, and the same system prompt but for its
// environment block at the end (the working directory, the git status), from 300 tokens before the head's end, below
// the head's state. It resumes at the last checkpoint the first session's head state kept below it, instead of 0: at
// most the checkpoints' spacing below the head's state (4,096 tokens), or 6,144 where the first session's prompt ends
// within a prefill chunk (2,048 tokens) of the checkpoint past that one, which then is not planned. A later session in
// the first directory resumes at the head's state. Heads and first messages of Claude Code's sizes (27,584 and 2,236
// tokens) and smaller ones (13,000 and 2,000; 8,500 and 1,500, whose prompt ends too close to a checkpoint at 8,192).
void testANewSessionInAnotherDirectoryResumesBelowItsHead() {
  struct Session final {
    uint32_t head = 0;
    uint32_t message = 0;
    uint32_t checkpoint = 0;
  };
  for (const Session &sizes : {Session{27'584, 2'236, 24'576}, Session{13'000, 2'000, 12'288},
                               Session{8'500, 1'500, 4'096}}) {
    test::EngineHarness h({.pages = 2048});
    // A session's first request: the tools and the system prompt, whose last 300 tokens are its directory's, and a
    // first message of its own.
    const auto session = [&](uint64_t id, uint32_t directory, uint32_t message) {
      std::vector<uint32_t> prompt(sizes.head + sizes.message);
      std::iota(prompt.begin(), prompt.end(), 1);
      for (uint32_t index = sizes.head - 300; index < sizes.head; ++index)
        prompt[index] = directory + index;
      for (uint32_t index = sizes.head; index < prompt.size(); ++index)
        prompt[index] = message + index;
      EngineRequest result = conversationTurn(id, prompt, 8);
      result.headTokens = sizes.head;
      return result;
    };
    const std::string variant = "head " + std::to_string(sizes.head) + ": ";
    h.engine.submit(session(1, 100'000, 200'000));
    h.runUntil([&] { return idle(h.engine); }, "the first session did not complete");
    h.engine.submit(session(2, 300'000, 400'000));
    h.runUntil([&] { return idle(h.engine); }, "the session in another directory did not complete");
    require(h.events.starts.back() == sizes.checkpoint,
            variant + "the session in another directory resumed from " + std::to_string(h.events.starts.back()) +
                ", not the kept checkpoint's " + std::to_string(sizes.checkpoint));
    h.engine.submit(session(3, 100'000, 500'000));
    h.runUntil([&] { return idle(h.engine); }, "the later session in the first directory did not complete");
    const uint32_t head = sizes.head / KvCache::pageTokens * KvCache::pageTokens;
    require(h.events.starts.back() == head, variant + "the later session in the first directory resumed from " +
                                                std::to_string(h.events.starts.back()) + ", not its head's " +
                                                std::to_string(head));
  }
}

// A command that reaches a checkpoint and then the head's end captures both, since the head's state keeps the
// checkpoint, where it passes a checkpoint on its way to a junction. A conversation resumed at a state of 1,024 tokens
// prefills from there, its command from 3,072 reaching the checkpoint at 4,096 and the head's state at 4,512, and the
// next conversation, whose head first differs at 4,500, resumes at that checkpoint.
void testACommandCapturesTheCheckpointBeforeTheHead() {
  constexpr uint32_t kHead = 4530;
  test::EngineHarness h({.pages = 1024});
  const auto conversation = [&](uint64_t id, uint32_t differs, uint32_t session) {
    std::vector<uint32_t> prompt(kHead + 2500);
    std::iota(prompt.begin(), prompt.end(), 1);
    for (uint32_t index = differs; index < prompt.size(); ++index)
      prompt[index] = session + index;
    EngineRequest result = conversationTurn(id, prompt, 8);
    result.headTokens = kHead;
    return result;
  };
  // A request of the prompt's first 1,031 tokens keeps its replay point at 1,024.
  const EngineRequest first = conversation(1, kHead, 20'000);
  h.engine.submit(conversationTurn(1, std::vector<uint32_t>(first.prompt.begin(), first.prompt.begin() + 1031), 1));
  h.runUntil([&] { return idle(h.engine); }, "the opening request did not complete");
  h.engine.submit(conversation(2, kHead, 20'000));
  h.runUntil([&] { return idle(h.engine); }, "the first conversation did not complete");
  require(h.events.starts.back() == 1024, "the first conversation did not resume at 1,024");
  const uint32_t checkpoint = engine::kPrefillCheckpointTokens;
  require(checkpoint == 4096 && 3072 + model::ExecutionLimits::prefillTokenBudget > kHead,
          "the checkpoint and the head's end do not lie in one command");
  h.engine.submit(conversation(3, 4500, 30'000));
  h.runUntil([&] { return idle(h.engine); }, "the second conversation did not complete");
  require(h.events.starts.back() == checkpoint, "the conversation whose head differs resumed from " +
                                                    std::to_string(h.events.starts.back()) +
                                                    ", not the checkpoint's " + std::to_string(checkpoint));
}

// The agent run whose next conversation missed its head (Claude Code on Inkling-2-Mini): a conversation's first turn
// prefills a head of 3,010 tokens and the rest of its prompt while a short side request decodes beside it, its later
// turns render each reply back, one reply of 1,095 tokens, and then come a conversation sharing the whole head and one
// whose head first differs inside its last page. The first resumes at the head's last whole page, the second at the
// checkpoint the head's state kept below it. With decode captures (reply states) and without, with the KV cache's room
// for every turn and with fewer pages.
void testConversationsAfterRepliesResumeAtTheHeadOrBelowIt() {
  constexpr uint32_t kHead = 3010;
  constexpr uint32_t kCheckpoint = 2048;
  for (const bool captures : {false, true})
    for (const uint32_t pages : {1024U, 420U}) {
      test::EngineHarness h({.pages = pages, .engine = {.prefillCheckpointTokens = kCheckpoint}});
      h.model.decodeStateCaptures = captures;
      h.model.decodeFinishes = false;
      Events &events = h.events;
      engine::Engine &engine = h.engine;
      // A conversation's first turn, its tokens its own from `differs` on.
      const auto conversation = [&](uint64_t id, uint32_t differs, uint32_t session, uint32_t output) {
        std::vector<uint32_t> prompt(kHead + 1500);
        std::iota(prompt.begin(), prompt.end(), 1);
        for (uint32_t index = differs; index < prompt.size(); ++index)
          prompt[index] = session + index;
        EngineRequest result = conversationTurn(id, prompt, output);
        result.headTokens = kHead;
        return result;
      };
      const std::string variant =
          std::to_string(pages) + " pages" + (captures ? ", decode captures" : ", no decode captures");
      engine.submit(conversationTurn(1, std::vector<uint32_t>(100, 7), 230));
      EngineRequest turn = conversation(2, kHead, 20'000, 150);
      engine.submit(turn);
      h.runUntil([&] { return idle(engine); }, "the first turn and the side request did not complete");
      require(events.outputs[1].size() == 230 && events.outputs[2].size() == 150,
              variant + ": the side request or the first turn ended early");
      uint64_t id = 3;
      for (const uint32_t output : {63U, 1095U, 45U, 135U}) {
        turn = conversationTurn(id, nextTurn(turn.prompt, static_cast<uint32_t>(events.outputs[id - 1].size())),
                                output);
        turn.headTokens = kHead;
        engine.submit(turn);
        h.runUntil([&] { return idle(engine); }, "a later turn did not complete");
        ++id;
      }
      engine.submit(conversation(id, kHead, 30'000, 8));
      h.runUntil([&] { return idle(engine); }, "the conversation sharing the head did not complete");
      const uint32_t head = kHead / KvCache::pageTokens * KvCache::pageTokens;
      require(events.starts.back() == head, variant + ": the conversation sharing the head resumed from " +
                                                std::to_string(events.starts.back()) + ", not its head's " +
                                                std::to_string(head));
      engine.submit(conversation(id + 1, 2995, 40'000, 8));
      h.runUntil([&] { return idle(engine); }, "the conversation whose head differs did not complete");
      require(events.starts.back() == kCheckpoint, variant + ": the conversation whose head differs resumed from " +
                                                       std::to_string(events.starts.back()) + ", not the checkpoint's " +
                                                       std::to_string(kCheckpoint));
    }
}

// A finished request's KV holds part of the budget, so a later request's KV
// meets the wall as it grows, where each wall test's budget puts it; captured
// states are OffloadStates from then on, which reclaim may write to the SSD
// tier.
void fillToTheWall(test::EngineHarness &h, double &now) {
  std::vector<uint32_t> filler(640);
  std::iota(filler.begin(), filler.end(), 5000);
  h.engine.submit(request(1, filler));
  tickUntil(h, now, [&] { return idle(h.engine); }, "the filler did not complete");
  h.model.offloadTier = std::make_shared<OffloadControl>();
  h.model.offloadTier->ready = true;
  h.model.decodeFinishes = false;
}

// At the memory wall the pages a reply's KV grows by come from what frees
// for nothing, the filler's cached KV and its state, and the reply's rolling
// checkpoints, which the next page's capture replaces: none is written to
// the SSD tier, and the next turn resumes at the reply's last page.
void testReplyCheckpointsAreNotWrittenAtTheWall() {
  test::EngineHarness h({.pages = 64, .extentPages = 1});
  h.storage.budgetPages = 26;
  Executor &executor = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  double now = 1;
  fillToTheWall(h, now);
  std::vector<uint32_t> prompt(97);
  std::iota(prompt.begin(), prompt.end(), 1);
  engine.submit(conversationTurn(2, prompt, 400));
  tickUntil(h, now, [&] { return idle(engine); }, "the turn did not complete");
  require(decodeCaptures(executor, 2, 97).size() == 12, "decode did not capture each page it crossed");
  const StateCacheSnapshot cached = h.cache.snapshot().stateCache;
  require(cached.offloads == 0, "reclaim wrote a reply's rolling checkpoint to the SSD tier");
  require(cached.evictions > 0, "the reply's KV never reached the wall");
  engine.submit(conversationTurn(3, nextTurn(prompt, 400), 1));
  tickUntil(h, now, [&] { return idle(engine); }, "the next turn did not complete");
  require(events.starts.back() == 480, "the next turn did not resume at the reply's last page");
}

// A completed reply's state stays opportunistic unless its request resumed
// through a reply's: an unrelated request's growth at the wall drops it
// rather than writing it to the SSD tier.
void testCompletedReplyStateIsDroppedAtTheWall() {
  test::EngineHarness h({.pages = 64, .extentPages = 1});
  h.storage.budgetPages = 26;
  engine::Engine &engine = h.engine;
  double now = 1;
  fillToTheWall(h, now);
  std::vector<uint32_t> prompt(97);
  std::iota(prompt.begin(), prompt.end(), 1);
  engine.submit(conversationTurn(2, prompt, 400));
  tickUntil(h, now, [&] { return idle(engine); }, "the turn did not complete");
  require(h.cache.snapshot().stateCache.offloads == 0,
          "reclaim wrote a reply's rolling checkpoint to the SSD tier");
  const StateCacheSnapshot ended = h.cache.snapshot().stateCache;
  std::vector<uint32_t> other(400);
  std::iota(other.begin(), other.end(), 9000);
  engine.submit(request(3, other));
  tickUntil(h, now, [&] { return idle(engine); }, "the other request did not complete");
  const StateCacheSnapshot cached = h.cache.snapshot().stateCache;
  require(cached.offloads == ended.offloads && cached.checkpointEvictions == ended.checkpointEvictions + 1,
          "reclaim wrote a reply's state no request resumed from rather than dropping it");
}

// A reply's last state is kept as an ordinary state, written by a reclaim
// rather than dropped, once its request's prompt rendered an earlier reply
// back, whatever the reply's length. Turns of 2,100 tokens each, every one
// rendering the reply before it back unless it says otherwise, with a
// reclaim of every state after some. Turn 1's reply, which no prompt
// rendered back yet, is opportunistic: a reclaim drops it, and turn 2
// resumes from its prompt's replay point at 64. Turn 2 rendered it back,
// whether it resumed from it at 2,176 or its match only reached its blocks,
// so it keeps its own, which turn 3 resumes from at 4,320 after a reclaim,
// restored from the SSD tier; so does turn 3, for turn 4 at 6,464. A turn 2
// that renders turn 1's reply otherwise leaves its own opportunistic: after
// a reclaim turn 3 resumes from its replay point at 2,208. Turns of 70
// tokens keep theirs too: after turn 2 resumed at 160, turn 3 resumes after
// a reclaim at turn 2's last page, 256.
void testRepliesAreKeptOnceAConversationRendersThemBack() {
  const auto starts = [](uint32_t output, std::vector<bool> reclaimAfter, bool otherwise = false) {
    test::EngineHarness h({.pages = 512});
    Executor &executor = h.model;
    engine::Engine &engine = h.engine;
    executor.decodeFinishes = false;
    executor.offloadTier = std::make_shared<OffloadControl>();
    executor.offloadTier->ready = true;
    executor.restoreControl->ready = true;
    double now = 1;
    std::vector<uint32_t> prompt(97);
    std::iota(prompt.begin(), prompt.end(), 1);
    reclaimAfter.push_back(false);
    for (uint64_t turn = 1; turn <= reclaimAfter.size(); ++turn) {
      // Seven tokens a cycle, six of seven drafted accepted.
      executor.speculativeCounts[turn] = {7, 6};
      engine.submit(conversationTurn(turn, prompt, output));
      tickUntil(h, now, [&] { return idle(engine); }, "the turn did not complete");
      if (reclaimAfter[turn - 1])
        reclaimUpToInUse(h.cache);
      const size_t reply = prompt.size();
      prompt = nextTurn(prompt, output);
      if (otherwise && turn == 1)
        std::fill_n(prompt.begin() + static_cast<std::ptrdiff_t>(reply), output, 43);
    }
    return h.events.starts;
  };
  using Starts = std::vector<uint32_t>;
  require(starts(2100, {true}) == Starts{0, 64}, "a reclaim wrote a reply's state no prompt rendered back");
  require(starts(2100, {false, true}) == Starts{0, 2176, 4320},
          "a reclaim dropped the reply's state of a turn that resumed through a reply's");
  require(starts(2100, {true, true}) == Starts{0, 64, 4320},
          "a reclaim dropped the reply's state of a turn whose match reached a reply's blocks");
  require(starts(2100, {false, false, true}) == Starts{0, 2176, 4320, 6464},
          "a reclaim dropped the reply's state of a turn that resumed through a kept one");
  require(starts(2100, {false, true}, true) == Starts{0, 64, 2208},
          "a reclaim wrote the reply's state of a turn that rendered the reply before it otherwise");
  require(starts(70, {false, true}) == Starts{0, 160, 256},
          "a reclaim dropped the state of a short reply its conversation renders back");
}

// A harness at the memory wall: the governor's limit leaves room, KV pages of 16 bytes and states of 64, that the
// replay points of 20 earlier conversations fill, so that no state's buffers come free but those a claim takes.
struct AtTheWall final {
  // Without an SSD tier, a reclaim drops an ordinary state rather than write it.
  explicit AtTheWall(bool tier = true) {
    if (tier) {
      h.model.offloadTier = std::make_shared<OffloadControl>();
      h.model.offloadTier->ready = true;
    }
    h.model.restoreControl->ready = true;
    h.model.decodeFinishes = false;
    for (uint64_t id = 100; id < 120; ++id)
      static_cast<void>(converse(id, std::vector<uint32_t>(72, static_cast<uint32_t>(900 + id)), 1));
    require(h.governor->snapshot().headroomBytes < 64, "fixture: the room still holds a state");
  }
  // Request `id`, `prompt` and a reply of `output` tokens to its end, at its output limit or by a stop token;
  // returns the prompt and the reply.
  std::vector<uint32_t> converse(uint64_t id, std::vector<uint32_t> prompt, uint32_t output, bool stops = false) {
    EngineRequest turn = conversationTurn(id, prompt, stops ? 30'000 : output);
    turn.deadlineMilliseconds = 1e9;
    h.engine.submit(std::move(turn));
    if (stops) {
      h.runUntil([&] { return h.events.outputs[id].size() + 1 >= output; }, "the reply did not reach its end");
      h.model.decodeFinishes = true;
    }
    h.runUntil([&] { return h.events.usage.contains(id); }, "the turn did not complete");
    h.model.decodeFinishes = false;
    prompt.resize(prompt.size() + output, 42);
    return prompt;
  }

  test::EngineHarness h{{.pages = 1024, .pageBytes = 16, .extentPages = 4, .memory = test::FakeMemory::Config{},
                         .limits = {.limitBytes = 1280}}};
};

// `count` tokens from `first` on.
std::vector<uint32_t> tokensFrom(uint32_t first, uint32_t count = 60) {
  std::vector<uint32_t> tokens(count);
  std::iota(tokens.begin(), tokens.end(), first);
  return tokens;
}

// At the memory wall no room frees for a reply's capture in one attempt. A conversation's first reply, which nothing
// yet shows its client renders back, takes what frees at once for it, but not its lane's recovery point, and ends
// with its last page's state, opportunistic still: at 352 for a reply that ends at its output limit (360), at 320 for
// one that ends by a stop token (350) after its last capture reserved for 352. Its next turn, rendering the reply
// back at once, resumes there.
void testAFirstReplyCapturesAtTheWall() {
  struct Reply final {
    uint32_t output = 300;
    bool stops = false;
    uint32_t last = 352;
  };
  for (const Reply reply : {Reply{}, Reply{.output = 290, .stops = true, .last = 320}}) {
    AtTheWall wall;
    test::EngineHarness &h = wall.h;
    const std::vector<uint32_t> tokens = wall.converse(1, tokensFrom(1), reply.output, reply.stops);
    const std::string label = std::to_string(reply.output) + "-token reply" + (reply.stops ? " ended by a stop" : "");
    const uint64_t state = test::stateAt(h.cache, tokens, reply.last);
    require(state, label + ": the reply took no state at its last page");
    require(static_cast<bool>(h.cache.checkpointState(state)), label + ": a first reply's state ended ordinary");
    static_cast<void>(wall.converse(2, nextTurn(tokensFrom(1), reply.output), 1));
    require(h.events.starts.back() == reply.last, label + ": the next turn resumed at " +
                                                      std::to_string(h.events.starts.back()));
  }
}

// A reply's capture at the wall counts what its takes free, with an SSD tier and without one, where a reclaim drops
// an ordinary state rather than write it: no count that covers its claim frees less than it counted.
void testACapturesCountAtTheWallIsWhatItsTakesFree() {
  for (const bool tier : {true, false}) {
    AtTheWall wall(tier);
    test::EngineHarness &h = wall.h;
    const engine::MemoryLedger::CountChecks before = h.governor->snapshot().countChecks;
    static_cast<void>(wall.converse(1, tokensFrom(1), 300));
    const engine::MemoryLedger::CountChecks after = h.governor->snapshot().countChecks;
    require(after.overcountedRuns == before.overcountedRuns,
            std::string(tier ? "with" : "without") + " an SSD tier: of " +
                std::to_string(after.coveredRuns - before.coveredRuns) + " counts that covered their claim, " +
                std::to_string(after.overcountedRuns - before.overcountedRuns) + " freed less than they counted");
  }
}

// A reply's capture refused at a page claims again at the next: its captures for every page but its last (352) are
// refused, and the next turn, rendering the reply back, still resumes at 352.
void testARefusedCaptureClaimsAgainAtTheNextPage() {
  test::EngineHarness h({.pages = 64, .pageBytes = 16, .memory = test::FakeMemory::Config{},
                         .limits = {.limitBytes = 1 << 20}});
  h.model.decodeFinishes = false;
  const auto held = [&] { return static_cast<uint32_t>(60 + h.events.outputs[1].size()); };
  const auto page = [&] { return (held() / engine::KvCache::pageTokens + 1) * engine::KvCache::pageTokens; };
  h.model.reservationRoom = [&] { return page() == 352; };
  h.engine.submit(conversationTurn(1, tokensFrom(1), 300));
  h.runUntil([&] { return h.events.usage.contains(1); }, "the reply did not complete");
  h.model.reservationRoom = nullptr;
  h.engine.submit(conversationTurn(2, nextTurn(tokensFrom(1), 300), 1));
  h.runUntil([&] { return h.events.usage.contains(2); }, "the next turn did not complete");
  require(h.events.starts.back() == 352, "after refused captures the next turn resumed at " +
                                             std::to_string(h.events.starts.back()) + ", not at the reply's last page");
}

// Two replies at the memory wall, decoding side by side, take what frees at once for their captures but not each
// other's recovery point: each next turn, rendering its reply back, resumes at that reply's last page (352).
void testTwoRepliesAtTheWallKeepEachOthersStates() {
  AtTheWall wall;
  test::EngineHarness &h = wall.h;
  for (const uint32_t first : {1U, 701U}) {
    EngineRequest turn = conversationTurn(first, tokensFrom(first), 300);
    turn.deadlineMilliseconds = 1e9;
    h.engine.submit(std::move(turn));
  }
  h.runUntil([&] { return h.events.usage.contains(1) && h.events.usage.contains(701); }, "the replies did not complete");
  for (const uint32_t first : {1U, 701U}) {
    static_cast<void>(wall.converse(first + 1, nextTurn(tokensFrom(first), 300), 1));
    require(h.events.starts.back() == 352, "a reply's next turn resumed at " + std::to_string(h.events.starts.back()));
  }
}

// A reply that captured no state still shows that its conversation renders replies back: turn 1's decode captures
// none, and turn 2, whose prompt renders turn 1's reply back, ends with its own reply's last state (256) ordinary.
// A turn 2 that renders turn 1's reply otherwise leaves it an opportunistic checkpoint.
void testAReplyWithNoStateShowsItsConversationRendersRepliesBack() {
  for (const bool renderedBack : {true, false}) {
    test::EngineHarness h({.pages = 64});
    h.model.decodeFinishes = false;
    h.model.decodeStateCaptures = false;
    h.engine.submit(conversationTurn(1, tokensFrom(1), 90));
    h.runUntilIdle();
    h.model.decodeStateCaptures = true;
    std::vector<uint32_t> prompt = nextTurn(tokensFrom(1), 90);
    if (!renderedBack)
      std::fill_n(prompt.begin() + 60, 90, 43);
    h.engine.submit(conversationTurn(2, prompt, 90));
    h.runUntilIdle();
    prompt.resize(prompt.size() + 90, 42);
    const uint64_t reply = test::stateAt(h.cache, prompt, 256);
    require(reply, "turn 2's reply kept no state at its last page");
    require(static_cast<bool>(h.cache.checkpointState(reply)) != renderedBack,
            renderedBack ? "a reply rendering back one that captured no state ended as a checkpoint"
                         : "a reply rendering the one before it otherwise ended as an ordinary state");
  }
}

// A block shared by a prompt and its reply shows nothing: a client that renders each reply otherwise past its first
// two tokens, which share the prompt's last block (30 prompt tokens and 2 of the reply, as a think opener a template
// renders into history too), is never judged to render replies back. Over six turns each reply's last state stays an
// opportunistic checkpoint, while a client that renders its 90-token replies back whole ends each from turn 2 on as
// an ordinary state.
void testABlockSharedWithThePromptShowsNoReplyRenderedBack() {
  for (const bool whole : {false, true}) {
    test::EngineHarness h({.pages = 512});
    h.model.decodeFinishes = false;
    std::vector<uint32_t> prompt = tokensFrom(1, 62);
    for (uint64_t turn = 1; turn <= 6; ++turn) {
      h.engine.submit(conversationTurn(turn, prompt, 90));
      h.runUntilIdle();
      std::vector<uint32_t> tokens = prompt;
      tokens.resize(prompt.size() + 90, 42);
      const uint32_t last = static_cast<uint32_t>(tokens.size()) / 32 * 32;
      const uint64_t reply = test::stateAt(h.cache, tokens, last);
      require(reply, "turn " + std::to_string(turn) + "'s reply kept no state at its last page");
      require(static_cast<bool>(h.cache.checkpointState(reply)) == (!whole || turn == 1),
              std::string(whole ? "rendered back whole: " : "rendered otherwise past a shared block: ") + "turn " +
                  std::to_string(turn) + "'s reply state ended " +
                  (h.cache.checkpointState(reply) ? "opportunistic" : "ordinary"));
      if (!whole)
        std::fill(tokens.begin() + static_cast<std::ptrdiff_t>(prompt.size()) + 2, tokens.end(), 43);
      // The next prompt: the reply as the client renders it, then its own tokens up to 30 past a block.
      tokens.resize(tokens.size() + (62 - tokens.size() % 32) % 32 + (tokens.size() % 32 > 30 ? 32 : 0), 500);
      prompt = std::move(tokens);
    }
  }
}

// One server, two clients at the memory wall: conversation A renders its replies back, conversation B, served after
// it, renders them otherwise, and each is judged by its own chain. A's second reply ends as an ordinary state, which
// its third turn resumes from (at 672) after B and four more conversations took room; B's second reply stays an
// opportunistic checkpoint.
void testClientsThatRenderRepliesBackAndOthersAreJudgedApart() {
  AtTheWall wall;
  test::EngineHarness &h = wall.h;
  static_cast<void>(wall.converse(1, tokensFrom(1), 300));
  const std::vector<uint32_t> a = wall.converse(2, nextTurn(tokensFrom(1), 300), 300);
  const uint64_t aState = test::stateAt(h.cache, a, 672);
  require(aState && !h.cache.checkpointState(aState), "A's reply, which renders replies back, did not end ordinary");
  static_cast<void>(wall.converse(3, tokensFrom(701), 300));
  std::vector<uint32_t> otherwise = nextTurn(tokensFrom(701), 300);
  std::fill_n(otherwise.begin() + 60, 300, 43);
  const std::vector<uint32_t> b = wall.converse(4, otherwise, 300);
  const uint64_t bState = test::stateAt(h.cache, b, 672);
  require(bState && h.cache.checkpointState(bState), "B's reply, rendered otherwise, did not stay a checkpoint");
  for (uint64_t id = 200; id < 204; ++id)
    static_cast<void>(wall.converse(id, std::vector<uint32_t>(72, static_cast<uint32_t>(id)), 1));
  static_cast<void>(wall.converse(5, nextTurn(std::vector<uint32_t>(a.begin(), a.begin() + 401), 300), 1));
  require(h.events.starts.back() == 672,
          "A's next turn resumed at " + std::to_string(h.events.starts.back()) + ", not after its reply");
}

// A conversation that renders its replies back, then asks for its last turn
// again (a regenerate, or a retry after a stop), with no SSD tier: memory holds the replay points of 20 idle
// conversations, and six more arrive between the turn and its repeat. The repeat's prompt is the turn's own, so it
// resumes at that prompt's replay point (384), the newest state its conversation has for it.
void testARepeatedTurnResumesAtItsReplayPointAtTheWall() {
  test::EngineHarness h{{.pages = 1024, .pageBytes = 16, .extentPages = 4, .memory = test::FakeMemory::Config{},
                         .limits = {.limitBytes = 1280}}};
  h.model.restoreControl->ready = true;
  h.model.decodeFinishes = false;
  const auto converse = [&](uint64_t id, const std::vector<uint32_t> &prompt, uint32_t output) {
    EngineRequest turn = conversationTurn(id, prompt, output);
    turn.deadlineMilliseconds = 1e9;
    h.engine.submit(std::move(turn));
    h.runUntil([&] { return h.events.usage.contains(id); }, "a turn did not complete");
  };
  for (uint64_t id = 100; id < 120; ++id)
    converse(id, std::vector<uint32_t>(72, static_cast<uint32_t>(900 + id)), 1);
  std::vector<uint32_t> first(60);
  std::iota(first.begin(), first.end(), 1);
  converse(1, first, 300);
  const std::vector<uint32_t> second = nextTurn(first, 300);
  converse(2, second, 300);
  require(h.events.starts.back() == 352 || h.events.starts.back() == 32,
          "fixture: turn 2 resumed at " + std::to_string(h.events.starts.back()));
  for (uint64_t id = 200; id < 206; ++id)
    converse(id, std::vector<uint32_t>(72, static_cast<uint32_t>(id)), 1);
  converse(3, second, 1);
  require(h.events.starts.back() == 384, "the repeated turn resumed at " + std::to_string(h.events.starts.back()) +
                                             ", not at its prompt's replay point (384)");
}

// What a reply's last state is, by how far the reply went, in
// a conversation that renders replies back. Turn 1 is 60 tokens and a 90-token reply; turn 2's prompt renders it
// back and is 191 tokens long, so the block 160..191 holds 31 of its tokens and the reply's first one, and the
// reply's first whole block is 192..223. A reply's last state is ordinary only past 192: one that ends inside the
// shared block's successor without filling it (1 token, ending on the boundary; 20 tokens) leaves its state at 192
// a checkpoint; one that fills a block whole (33 tokens, ending on the boundary; 90 tokens) ends ordinary.
void testAReplysLastStateIsOrdinaryOnlyPastTheBlockItSharesWithItsPrompt() {
  std::string failures;
  for (const uint32_t output : {1U, 20U, 33U, 90U}) {
    test::EngineHarness h({.pages = 64});
    h.model.decodeFinishes = false;
    h.engine.submit(conversationTurn(1, tokensFrom(1), 90));
    h.runUntilIdle();
    std::vector<uint32_t> tokens = nextTurn(tokensFrom(1), 90);
    h.engine.submit(conversationTurn(2, tokens, output));
    h.runUntilIdle();
    tokens.resize(tokens.size() + output, 42);
    uint32_t last = 0;
    for (uint32_t boundary = 192; boundary <= tokens.size(); boundary += engine::KvCache::pageTokens)
      if (test::stateAt(h.cache, tokens, boundary))
        last = boundary;
    if (!last) {
      failures += "a " + std::to_string(output) + "-token reply left no state at or past 192; ";
      continue;
    }
    const bool ordinary = !h.cache.checkpointState(test::stateAt(h.cache, tokens, last));
    if (ordinary != (last > 192))
      failures += "a " + std::to_string(output) + "-token reply's last state, at " + std::to_string(last) + ", ended " +
                  (ordinary ? "ordinary" : "a checkpoint") + "; ";
  }
  require(failures.empty(), failures);
}

// The agent shape at the memory wall with no SSD tier. A
// conversation renders its replies back; its second turn's reply is a short one (20 tokens, a tool call), whose
// last state sits at the end of the block it shares with the prompt (416). The same prompt asked again, after six
// other conversations took room, resumes at its replay point (384).
void testARepeatedTurnAfterAShortReplyResumesAtItsReplayPoint() {
  AtTheWall wall(false);
  test::EngineHarness &h = wall.h;
  static_cast<void>(wall.converse(1, tokensFrom(1), 300));
  const std::vector<uint32_t> second = nextTurn(tokensFrom(1), 300);
  static_cast<void>(wall.converse(2, second, 20));
  for (uint64_t id = 200; id < 206; ++id)
    static_cast<void>(wall.converse(id, std::vector<uint32_t>(72, static_cast<uint32_t>(id)), 1));
  static_cast<void>(wall.converse(3, second, 1));
  require(h.events.starts.back() == 384, "after a short reply the repeated turn resumed at " +
                                             std::to_string(h.events.starts.back()) +
                                             ", not at its prompt's replay point (384)");
}

// The other direction. The second turn's reply is long (300
// tokens, its last state at 672, ordinary) and the third prompt renders it otherwise from its first token: it
// resumes at the second prompt's replay point (384), which the unrendered reply's end kept; and a short reply then
// a long one rendered back resume in turn at the long one's last page.
void testALongReplyRenderedOtherwiseLeavesItsReplayPoint() {
  AtTheWall wall(false);
  test::EngineHarness &h = wall.h;
  static_cast<void>(wall.converse(1, tokensFrom(1), 300));
  const std::vector<uint32_t> second = nextTurn(tokensFrom(1), 300);
  static_cast<void>(wall.converse(2, second, 300));
  for (uint64_t id = 200; id < 206; ++id)
    static_cast<void>(wall.converse(id, std::vector<uint32_t>(72, static_cast<uint32_t>(id)), 1));
  std::vector<uint32_t> third = nextTurn(second, 300);
  std::fill_n(third.begin() + static_cast<std::ptrdiff_t>(second.size()), 300, 43);
  static_cast<void>(wall.converse(3, third, 20));
  require(h.events.starts.back() == 384, "a prompt that renders a long reply otherwise resumed at " +
                                             std::to_string(h.events.starts.back()) +
                                             ", not at the replay point before that reply (384)");
  // A short reply (20 tokens) rendered back, then a long one (300), then its follow-up.
  const std::vector<uint32_t> fourth = nextTurn(third, 20);
  const std::vector<uint32_t> long_ = wall.converse(4, fourth, 300);
  const uint32_t fourthStart = h.events.starts.back();
  const uint32_t replay = static_cast<uint32_t>((third.size() - 7) / 32 * 32);
  require(fourthStart >= replay, "after a short reply the next turn resumed at " + std::to_string(fourthStart) +
                                     ", before the replay point of the turn before it (" + std::to_string(replay) + ")");
  static_cast<void>(wall.converse(5, nextTurn(fourth, 300), 1));
  const uint32_t lastPage = static_cast<uint32_t>(long_.size() / 32 * 32);
  require(h.events.starts.back() == lastPage, "the turn after a long reply rendered back resumed at " +
                                                  std::to_string(h.events.starts.back()) + ", not at its last page (" +
                                                  std::to_string(lastPage) + ")");
}

// A long reply whose later captures were refused. Turn 2's
// reply is 90 tokens, two blocks whole, but only its capture for 192, the end of the block it shares with the
// prompt, finds room. Its last state is then the one at 192, which is no reply's end past the shared block however
// long the reply was: it stays a checkpoint, and the same prompt asked again still resumes at its replay point.
void testALongRepliesLastStateOnTheSharedBlockIsNoOrdinaryState() {
  test::EngineHarness h({.pages = 64});
  h.model.decodeFinishes = false;
  h.engine.submit(conversationTurn(1, tokensFrom(1), 90));
  h.runUntilIdle();
  std::vector<uint32_t> tokens = nextTurn(tokensFrom(1), 90);
  const size_t prompt = tokens.size();
  h.model.reservationRoom = [&] {
    return (prompt + h.events.outputs[2].size()) / engine::KvCache::pageTokens * engine::KvCache::pageTokens +
               engine::KvCache::pageTokens == 192;
  };
  h.engine.submit(conversationTurn(2, tokens, 90));
  h.runUntilIdle();
  h.model.reservationRoom = nullptr;
  tokens.resize(tokens.size() + 90, 42);
  require(prompt == 191 && test::stateAt(h.cache, tokens, 192) && !test::stateAt(h.cache, tokens, 224) &&
              !test::stateAt(h.cache, tokens, 256),
          "fixture: the reply's only capture is not the one at 192");
  require(static_cast<bool>(h.cache.checkpointState(test::stateAt(h.cache, tokens, 192))),
          "a 90-token reply whose last state lies at the end of the block it shares with its prompt (192) ended "
          "ordinary");
}

// A 2,000-token reply at the memory wall, decoding seven tokens a cycle, whose KV grows into room that the filler's
// cached KV frees at once: its last capture (1,984) is its lane's recovery point, which no growth of the lane takes
// while other cache frees at once, so the reply ends holding it (2,008 tokens) and the next turn, rendering the
// reply back, resumes there rather than at the prompt's replay point (64).
void testALongReplyKeepsItsEndStateAtTheWall() {
  test::EngineHarness h({.pages = 256, .extentPages = 1});
  h.storage.budgetPages = 80;
  double now = 1;
  fillToTheWall(h, now);
  std::vector<uint32_t> prompt(97);
  std::iota(prompt.begin(), prompt.end(), 1);
  h.model.speculativeCounts[2] = {7, 6};
  h.engine.submit(conversationTurn(2, prompt, 1911));
  h.runUntil([&] { return idle(h.engine); }, "the reply did not complete");
  require(h.events.usage.at(2).second == 1911 && h.cache.snapshot().stateCache.evictions > 0,
          "fixture: the reply did not complete at the wall");
  h.engine.submit(conversationTurn(3, nextTurn(prompt, 1911), 1));
  h.runUntil([&] { return idle(h.engine); }, "the next turn did not complete");
  require(h.events.starts.back() == 1984, "the next turn resumed at " + std::to_string(h.events.starts.back()) +
                                              ", not at the long reply's last page");
}

// A lone lane at the memory wall whose only room is its own recovery point keeps decoding: a 1,911-token reply under
// a limit that holds its KV only once its rolling checkpoint goes completes its whole output, with no failure and no
// suspension, its growth taking the checkpoint rather than waiting.
void testALoneLaneWhoseCheckpointIsTheOnlyRoomDecodesOn() {
  test::EngineHarness h({.pages = 1024, .pageBytes = 16, .extentPages = 4, .memory = test::FakeMemory::Config{},
                         .limits = {.limitBytes = 1100}});
  h.model.offloadTier = std::make_shared<OffloadControl>();
  h.model.offloadTier->ready = true;
  h.model.decodeFinishes = false;
  h.model.speculativeCounts[2] = {7, 6};
  std::vector<uint32_t> prompt(97);
  std::iota(prompt.begin(), prompt.end(), 1);
  EngineRequest turn = conversationTurn(2, prompt, 1911);
  turn.deadlineMilliseconds = 1e9;
  h.engine.submit(std::move(turn));
  h.runUntil([&] { return idle(h.engine); }, "the reply did not end");
  require(h.cache.snapshot().stateCache.checkpointEvictions > 0, "fixture: the lane's checkpoint was not its room");
  require(h.events.failures.empty() && h.engine.snapshot().resourceSuspensions == 0 &&
              h.events.usage.count(2) && h.events.usage.at(2).second == 1911,
          "a lone lane whose only room was its checkpoint did not decode its whole reply");
}

// A capture at a page that holds a checkpoint already reuses it as it is: a
// retry of turn 2 of a conversation whose replies are kept (2,100 tokens
// each, rendered back) reaches turn 2's kept state at 4,320 again, and a
// reclaim while the retry runs writes it rather than dropping it as a
// running reply's, so turn 3 still resumes there, restored from the SSD
// tier, and not from turn 2's replay point at 2,208.
void testReplyCaptureReusesACheckpointAsItIs() {
  test::EngineHarness h({.pages = 512});
  Executor &executor = h.model;
  engine::Engine &engine = h.engine;
  executor.decodeFinishes = false;
  executor.offloadTier = std::make_shared<OffloadControl>();
  executor.offloadTier->ready = true;
  executor.restoreControl->ready = true;
  double now = 1;
  std::vector<uint32_t> first(97);
  std::iota(first.begin(), first.end(), 1);
  const std::vector<uint32_t> second = nextTurn(first, 2100);
  const auto turn = [&](uint64_t id, const std::vector<uint32_t> &prompt) {
    executor.speculativeCounts[id] = {7, 6};
    engine.submit(conversationTurn(id, prompt, 2100));
  };
  for (const auto &[id, prompt] : {std::pair{uint64_t{1}, first}, std::pair{uint64_t{2}, second}}) {
    turn(id, prompt);
    tickUntil(h, now, [&] { return idle(engine); }, "the turn did not complete");
  }
  turn(3, second);
  tickUntil(h, now, [&] {
    return !engine.commandInFlight() && std::ranges::any_of(executor.captures, [](const Executor::Capture &capture) {
      return capture.requestId == 3 && capture.tokens == 4320;
    });
  }, "the retry did not reach turn 2's kept state");
  reclaimUpToInUse(h.cache);
  tickUntil(h, now, [&] { return idle(engine); }, "the retry did not complete");
  turn(4, nextTurn(second, 2100));
  tickUntil(h, now, [&] { return idle(engine); }, "turn 3 did not complete");
  require(h.events.starts.back() == 4320,
          "a reclaim dropped a kept reply's state that a capture reused as a running reply's");
}

// A capture at a page that holds an opportunistic reply's state reuses it as
// it is: after an identical retry of a turn whose reply no prompt rendered
// back (2,100 tokens), which reaches the turn's last state at 2,176 again, a
// reclaim drops that state as it does after the turn alone, and writes no
// more to the SSD tier.
void testRetryLeavesAnOpportunisticReplyOpportunistic() {
  const auto reclaimed = [](uint64_t turns) {
    test::EngineHarness h({.pages = 512});
    Executor &executor = h.model;
    engine::Engine &engine = h.engine;
    executor.decodeFinishes = false;
    executor.offloadTier = std::make_shared<OffloadControl>();
    executor.offloadTier->ready = true;
    double now = 1;
    std::vector<uint32_t> prompt(97);
    std::iota(prompt.begin(), prompt.end(), 1);
    for (uint64_t id = 1; id <= turns; ++id) {
      executor.speculativeCounts[id] = {7, 6};
      engine.submit(conversationTurn(id, prompt, 2100));
      tickUntil(h, now, [&] { return idle(engine); }, "the turn did not complete");
    }
    require(std::ranges::any_of(executor.captures,
                                [&](const Executor::Capture &capture) {
                                  return capture.requestId == turns && capture.tokens == 2176;
                                }),
            "a turn did not reach its reply's last page");
    reclaimUpToInUse(h.cache);
    return h.cache.snapshot().stateCache;
  };
  const StateCacheSnapshot alone = reclaimed(1), retried = reclaimed(2);
  require(alone.checkpointEvictions == 1 && retried.checkpointEvictions == alone.checkpointEvictions &&
              retried.checkpointEntries == alone.checkpointEntries && retried.offloads == alone.offloads,
          "a retry's capture made an opportunistic reply's state one a reclaim keeps and writes");
}

// A reply cancelled at the wall leaves its last checkpoint opportunistic, as
// a completed one does: reclaim drops it rather than writing it.
void testEndedReplyCheckpointIsDroppedAtTheWall() {
  test::EngineHarness h({.pages = 64, .extentPages = 1});
  h.storage.budgetPages = 26;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  double now = 1;
  fillToTheWall(h, now);
  std::vector<uint32_t> prompt(97);
  std::iota(prompt.begin(), prompt.end(), 1);
  engine.submit(conversationTurn(2, prompt, 1000));
  tickUntil(h, now, [&] { return events.outputs[2].size() >= 200; },
            "the reply did not cross its pages");
  engine.cancel(2, 0.0);
  tickUntil(h, now, [&] { return idle(engine); }, "the reply did not end");
  const StateCacheSnapshot ended = h.cache.snapshot().stateCache;
  require(ended.checkpointEntries == 1, "the cancelled reply left no checkpoint");
  reclaimUpToInUse(h.cache);
  const StateCacheSnapshot cached = h.cache.snapshot().stateCache;
  require(cached.checkpointEvictions == ended.checkpointEvictions + 1 && cached.checkpointEntries == 0,
          "reclaim wrote an ended reply's checkpoint rather than dropping it");
}

// Only the checkpoints decode captures are dropped at the wall: the one the
// prefill of a reply's long prompt captured, which the prompt's own growth
// reclaims while its lane holds it, is written to the SSD tier, and a request
// that shares the prompt past it resumes there.
void testPrefillCheckpointIsWrittenAtTheWall() {
  test::EngineHarness h({.pages = 256, .extentPages = 1, .engine = {.prefillCheckpointTokens = 2048}});
  h.storage.budgetPages = 170;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  h.model.restoreControl->ready = true;
  double now = 1;
  fillToTheWall(h, now);
  std::vector<uint32_t> prompt(5000);
  std::iota(prompt.begin(), prompt.end(), 1);
  engine.submit(conversationTurn(2, prompt, 1));
  tickUntil(h, now, [&] { return idle(engine); }, "the turn did not complete");
  std::vector<uint32_t> shared(prompt.begin(), prompt.begin() + 4500);
  shared.resize(4700, 9);
  engine.submit(request(3, shared));
  tickUntil(h, now, [&] { return idle(engine); }, "the sharing request did not complete");
  require(events.starts.back() == 2048,
          "reclaim dropped a prefill checkpoint rather than writing it");
}

// An identical retry, in sequence or concurrently, resumes from the replay
// state and publishes no second state inside the generation prompt.
void testRetryPublishesNoStateInsideTheGenerationPrompt() {
  for (bool concurrent : {false, true}) {
    test::EngineHarness h({.pages = 32});
    Executor &executor = h.model;
    Events &events = h.events;
    engine::Engine &engine = h.engine;
    std::vector<uint32_t> prompt(97);
    std::iota(prompt.begin(), prompt.end(), 1);
    for (uint64_t id : {1, 2}) {
      EngineRequest value = request(id, prompt);
      value.generationPromptTokens = 7;
      engine.submit(std::move(value));
      if (!concurrent)
        h.runUntilIdle();
    }
    h.runUntilIdle();
    const auto snapshot = engine.snapshot();
    require(executor.reservationAttempts == 1 &&
                snapshot.junctionMaterializations == 0 &&
                snapshot.resources.stateCache.entries == 1 &&
                events.starts.at(1) == 64,
            "a retry published a state inside the generation prompt");
  }
}

// A shared junction serves the waiter's next turn too, so it also ends before
// the waiter's generation prompt.
void testSharedJunctionEndsBeforeTheGenerationPrompt() {
  test::EngineHarness h({.pages = 64});
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  std::vector<uint32_t> prompt(200);
  std::iota(prompt.begin(), prompt.end(), 1);
  EngineRequest producer = request(1, prompt);
  // Admitted first, it plans the junction for the waiter's whole prompt.
  producer.priority = RequestPriority::Foreground;
  producer.generationPromptTokens = 7;
  engine.submit(std::move(producer));
  prompt.resize(97);
  EngineRequest waiter = request(2, prompt);
  waiter.generationPromptTokens = 7;
  engine.submit(std::move(waiter));
  h.runUntilIdle();
  prompt.resize(93);
  prompt.resize(133, 500);
  engine.submit(request(3, prompt));
  h.runUntilIdle();
  require(events.starts.size() == 3 && events.starts[1] == 64 &&
              events.starts[2] == 64,
          "the shared junction was not the waiter's reusable state");
}

void testImageSpansKeyPrefixIdentity() {
  test::EngineHarness h({.pages = 32});
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  // Image runs render as one placeholder id, so two prompts with different
  // images are token-identical; only the span digests differ.
  std::vector<uint32_t> prompt(65, 248056);
  auto withImage = [&](uint64_t id, uint64_t digest) {
    EngineRequest result = request(id, prompt);
    result.images = {{8, 16, 8, 8, digest, digest ^ 0xabcdULL}};
    result.imagePixels.assign(result.images[0].pixelBytes(splash::ops::kImagePatchPixels), 1);
    return result;
  };

  engine.submit(withImage(1, 0x1111));
  h.runUntilIdle();
  require(events.starts.size() == 1 && events.starts[0] == 0,
          "image producer unexpectedly hit the cache");
  engine.submit(withImage(2, 0x2222));
  h.runUntilIdle();
  require(events.starts.size() == 2 && events.starts[1] == 0,
          "a different image falsely matched the cached prefix");
  engine.submit(withImage(3, 0x1111));
  h.runUntilIdle();
  require(events.starts.size() == 3 && events.starts[2] == 64,
          "an identical image did not reuse the cached prefix");
  engine.submit(request(4, prompt));
  h.runUntilIdle();
  require(events.starts.size() == 4 && events.starts[3] == 0,
          "a text-only prompt matched an image-keyed prefix");
  require(events.completedCount == 4 && events.failedCount == 0,
          "image request lifecycle did not complete cleanly");
}

// A request can wait first for the only lane, then for the pixels it
// needs. Only its request deadline wakes the loop while it waits for input.
void testWaitingForPixelsEndsTheLaneRetry() {
  for (const bool cancel : {false, true}) {
    test::EngineHarness h({.pages = 128, .shape = [](Executor &m) { m.lanes = 1; }});
    auto text = h.request(1, std::vector<uint32_t>(65, 11));
    text.maxNewTokens = 12;
    h.engine.submit(std::move(text));
    static_cast<void>(h.tick());
    auto image = h.request(2, std::vector<uint32_t>(65, 248056));
    const double deadline = image.deadlineMilliseconds;
    image.images = {{8, 16, 8, 8, 0x1111, 0x2222}};
    image.images[0].pixelsOmitted = true;
    const uint64_t bytes = image.images[0].pixelBytes(ops::kImagePatchPixels);
    h.engine.submit(std::move(image));
    h.runUntil([&] { return h.events.completedCount == 1; }, "the first request did not finish");
    require(h.events.pixelRequests.empty(), "the image did not wait for the lane");
    static_cast<void>(h.tick());
    require(h.events.pixelRequests.size() == 1, "the queued request did not ask for its pixels");
    for (const double elapsed : {1., kResourceRetryBackoffMilliseconds}) {
      h.advanceTo(h.now() + elapsed);
      require(!h.tick() && h.engine.nextWakeupMilliseconds() == deadline,
              "an obsolete lane retry woke a request waiting for pixels");
    }
    if (cancel)
      h.engine.cancel(2, h.now());
    h.engine.providePixels(2, 0, std::vector<uint8_t>(bytes, 1));
    h.runUntilIdle();
    require(h.events.pixelRequests.size() == 1 && h.engine.snapshot().completed == (cancel ? 1u : 2u) &&
                h.engine.snapshot().cancelled == (cancel ? 1u : 0u),
            "a pixel frame woke the wrong request");
  }
}

// A higher priority request can take the lane once its pixels arrive.
void testAnImageWaitsForPixelsBeforePreempting() {
  test::EngineHarness h({.pages = 128, .shape = [](Executor &m) { m.lanes = 1; }});
  h.model.decodeFinishes = false;
  auto text = h.request(1, std::vector<uint32_t>(65, 11));
  text.priority = RequestPriority::Background;
  text.maxNewTokens = 16;
  h.engine.submit(std::move(text));
  h.runUntil([&] { return h.events.outputs.contains(1); }, "background decode never began");
  auto image = h.request(2, std::vector<uint32_t>(65, 248056));
  image.priority = RequestPriority::Foreground;
  image.images = {{8, 16, 8, 8, 0x1111, 0x2222}};
  image.images[0].pixelsOmitted = true;
  const uint64_t bytes = image.images[0].pixelBytes(ops::kImagePatchPixels);
  h.engine.submit(std::move(image));
  h.runUntil([&] { return !h.events.pixelRequests.empty(); }, "the image never requested its pixels");
  const auto sent = h.events.outputs.at(1).size();
  h.runUntil([&] { return h.events.outputs.at(1).size() > sent; }, "the pixel wait blocked the resident");
  require(!h.engine.snapshot().prioritySuspensions, "a request without pixels preempted the resident");
  h.engine.providePixels(2, 0, std::vector<uint8_t>(bytes, 1));
  h.runUntilIdle();
  require(h.engine.snapshot().prioritySuspensions == 1 && h.events.completedCount == 2 &&
              h.events.outputs.at(1).size() == 16,
          "the ready image did not run before the background reply finished");
}

// A request holds none of an image's pixels until the engine asks for them:
// one whose restored prefix holds the image reads none and starts from it.
// Where the cache holds no such prefix, under another salt or after another
// prompt, the engine asks once for the pixels of the images past what it
// restores, before it takes a lane or a page, and starts once they are there;
// those that come before it asks spare it the ask. Pixels of another size, or
// of a span the request does not have, fail it (invalid_image_pixels); those
// of a request that ended are let go.
void testTheEngineAsksForTheImagePixelsItsStartNeeds() {
  test::EngineHarness h({.pages = 32});
  Events &events = h.events;
  Executor &model = h.model;
  engine::Engine &engine = h.engine;
  const std::vector<uint32_t> prompt(65, 248056);
  const ImageSpan image{8, 16, 8, 8, 0x1111, 0x2222};
  const std::vector<uint8_t> pixels(image.pixelBytes(splash::ops::kImagePatchPixels), 1);
  auto withImage = [&](uint64_t id, bool held, const std::vector<uint32_t> &tokens) {
    EngineRequest result = h.request(id, tokens);
    result.images = {image};
    result.images[0].pixelsOmitted = !held;
    if (held)
      result.imagePixels = pixels;
    return result;
  };
  // The engine asks for request `id`'s image, once, and waits holding nothing.
  const auto asks = [&](uint64_t id, const char *what) {
    for (uint32_t tick = 0; tick < 4; ++tick)
      static_cast<void>(h.tick());
    require(events.pixelRequests == std::vector<std::pair<uint64_t, std::vector<uint32_t>>>{{id, {0}}} &&
                model.requests.empty() && engine.snapshot().resources.pool.pagesActive == 0 &&
                !engine.commandInFlight() && events.failures.empty(),
            what);
    events.pixelRequests.clear();
  };

  engine.submit(withImage(1, true, prompt));
  h.runUntilIdle();
  require(events.completedCount == 1 && events.starts[0] == 0 && events.pixelRequests.empty(),
          "the image's first request did not run cold on the pixels it held");
  // It needs none.
  engine.submit(withImage(2, false, prompt));
  h.runUntilIdle();
  require(events.completedCount == 2 && events.starts[1] == 64 && model.lastRestoredTokens == 64 &&
              events.pixelRequests.empty(),
          "a request without the pixels of a cached image did not start from its prefix");

  EngineRequest salted = withImage(3, false, prompt);
  salted.cacheSalt = {7, 0};
  engine.submit(std::move(salted));
  asks(3, "another salt's request did not ask for the image's pixels before it started");
  engine.providePixels(3, 0, pixels);
  h.runUntilIdle();
  require(events.completedCount == 3 && events.starts[2] == 0 && events.failures.empty(),
          "the request did not start once its image's pixels were there");

  std::vector<uint32_t> other = prompt;
  other[0] = 7;
  engine.submit(withImage(4, false, other));
  asks(4, "another prompt's request did not ask for the image's pixels before it started");
  engine.providePixels(4, 0, std::vector<uint8_t>(pixels.size() - 1, 1));
  h.runUntilIdle();
  require(events.failures == std::vector<std::string>{"invalid_image_pixels"} && model.requests.empty() && idle(engine),
          "pixels not of the image's size did not fail the request");
  events.failures.clear();
  engine.providePixels(4, 0, pixels);
  engine.submit(withImage(5, false, other));
  asks(5, "a request did not ask for the image's pixels again");
  engine.providePixels(5, 1, pixels);
  h.runUntilIdle();
  require(events.failures == std::vector<std::string>{"invalid_image_pixels"} && events.completedCount == 3,
          "pixels of a span the request does not have did not fail it");
  engine.submit(withImage(6, false, other));
  engine.providePixels(6, 0, pixels);
  h.runUntilIdle();
  require(events.completedCount == 4 && events.pixelRequests.empty(),
          "pixels that came before the engine asked for them did not spare it the ask");
  const engine::EngineSnapshot counted = engine.snapshot();
  require(counted.submitted == 6 && counted.completed == 4 && counted.failed == 2 && counted.pixelsRequested == 3,
          "the engine did not count the images whose pixels it asked for");
}

// Charge a whole transfer before asking, including duplicate images, and
// leave foreground starts independent of a slow background sender.
void testPixelStagingBoundsPendingStarts() {
  const ImageSpan image{8, 16, 8, 8, 0x1111, 0x2222};
  const uint64_t bytes = image.pixelBytes(ops::kImagePatchPixels);
  test::EngineHarness h({.engine = {.pixelStagingBytes = 2 * bytes}});
  auto &engine = h.engine;
  auto &events = h.events;
  const auto submit = [&](uint32_t id, uint32_t count, RequestPriority priority) {
    auto value = h.request(id, std::vector<uint32_t>(97, id));
    value.priority = priority;
    for (uint32_t i = 0; i < count; ++i) {
      auto &span = value.images.emplace_back(image);
      span.offset += i * 32;
      span.pixelsOmitted = true;
    }
    engine.submit(std::move(value));
    static_cast<void>(h.tick());
  };
  const std::vector<uint8_t> pixels(bytes, 1);
  submit(1, 3, RequestPriority::Normal);
  require(events.failures == std::vector<std::string>{"limit_exceeded"} && !events.failureDetails.back().second &&
              events.pixelRequests.empty(),
          "an oversized cold start requested pixels or invited a retry");
  submit(2, 2, RequestPriority::Background);
  engine.providePixels(2, 1, pixels);
  submit(3, 1, RequestPriority::Normal);
  require(events.pixelRequests.size() == 1 && events.failures.size() == 2 &&
              events.failures.back() == "image_staging_busy" && events.failureDetails.back().second,
          "a partial transfer did not reserve all its pixels or refused a retry");
  submit(4, 2, RequestPriority::Foreground);
  require(events.pixelRequests.size() == 2 && events.pixelRequests.back().first == 4,
          "a slow background sender held up a foreground start");
  engine.providePixels(4, 0, pixels);
  engine.providePixels(4, 1, pixels);
  h.runUntil([&] { return events.outputs.contains(4); }, "foreground did not finish beside a partial transfer");
  engine.cancel(2, h.now());
  engine.providePixels(2, 0, pixels);
  submit(5, 2, RequestPriority::Normal);
  require(events.pixelRequests.size() == 3 && events.pixelRequests.back().first == 5,
          "cancellation left the image budget occupied");
  engine.providePixels(5, 0, {});
  submit(6, 2, RequestPriority::Normal);
  require(events.pixelRequests.size() == 4 && events.pixelRequests.back().first == 6,
          "a failed transfer did not release the image budget");
  engine.providePixels(6, 1, pixels);
  engine.providePixels(6, 0, pixels);
  h.runUntilIdle();
  require(engine.snapshot().completed == 2 && engine.snapshot().cancelled == 1 && events.failures.size() == 3 &&
              events.failures.back() == "invalid_image_pixels",
          "a retry after the partial transfer did not finish");
}

// A start stages all of its images' pixels at once, a video's groups too:
// with the staging of a tower that takes video (pixelStagingFor), the
// engine asks for a 5-minute 720p video's 300 groups of two 48 x 84-patch
// frames, 1,422,489,600 bytes; with a tower's that takes none, 256 MiB,
// it refuses them.
void testVideoTowerStagesAWholeVideo() {
  constexpr uint64_t video = 600ULL * 256 * 56 * 56 * 3;
  for (const uint32_t videoPool : {2U, 0U}) {
    test::EngineHarness h({.engine = {.imagePatchPixels = 14,
                                      .pixelStagingBytes = engine::pixelStagingFor(videoPool, video)}});
    auto value = h.request(1, std::vector<uint32_t>(301, 7));
    uint64_t bytes = 0;
    for (uint32_t group = 0; group < 300; ++group) {
      // Its pixels alone count here; a token a group keeps the prompt short.
      ImageSpan span{group, 1, 48, 84, group + 1, 0x2222};
      span.frames = 2;
      span.pool = 2;
      span.pixelsOmitted = true;
      bytes += span.pixelBytes(14);
      value.images.push_back(span);
    }
    require(bytes == 1'422'489'600, "the video's groups are not its pixels");
    h.engine.submit(std::move(value));
    static_cast<void>(h.tick());
    if (videoPool)
      require(h.events.failures.empty() && h.events.pixelRequests.size() == 1 &&
                  h.events.pixelRequests.front().second.size() == 300,
              "a tower that takes video did not ask for a whole video's groups");
    else
      require(h.events.failures == std::vector<std::string>{"limit_exceeded"} && h.events.pixelRequests.empty(),
              "a tower that takes no video staged more than 256 MiB");
  }
}

// Pixels that come in any order take their images' places: the start holds each image's in span order.
void testAskedPixelsTakeTheirImagesPlaces() {
  test::EngineHarness h({.pages = 32});
  EngineRequest value = h.request(1, std::vector<uint32_t>(65, 248056));
  value.images = {{8, 16, 8, 8, 0x1111, 0x2222}, {40, 16, 8, 8, 0x3333, 0x4444}};
  for (ImageSpan &span : value.images)
    span.pixelsOmitted = true;
  const uint64_t bytes = value.images[0].pixelBytes(splash::ops::kImagePatchPixels);
  h.engine.submit(std::move(value));
  for (uint32_t tick = 0; tick < 4; ++tick)
    static_cast<void>(h.tick());
  require(h.events.pixelRequests == std::vector<std::pair<uint64_t, std::vector<uint32_t>>>{{1, {0, 1}}},
          "the start did not ask for both images' pixels at once");
  h.engine.providePixels(1, 1, std::vector<uint8_t>(bytes, 2));
  for (uint32_t tick = 0; tick < 4; ++tick)
    static_cast<void>(h.tick());
  require(h.model.beginAttempts == 0, "the start began with one of the two images it asked for");
  h.engine.providePixels(1, 0, std::vector<uint8_t>(bytes, 1));
  h.runUntilIdle();
  std::vector<uint8_t> expected(bytes, 1);
  expected.resize(2 * bytes, 2);
  require(h.events.completedCount == 1 && h.model.lastImagePixels == expected,
          "the start did not hold its images' pixels in span order");
}

// A prompt's state its capture never got, refused for memory, leaves a request without the pixels of an image in
// that prompt no prefix to restore: it asks for them before it claims anything, the memory ledger holds no claim of
// it and the memory, the pages and the lane it never took stay as they were until they are there.
void testACutCaptureLeavesAnOmittedImageItsPixelsToAskFor() {
  test::EngineHarness h({.pages = 64, .pageBytes = 16, .memory = test::FakeMemory::Config{},
                         .limits = {.limitBytes = 1 << 20}});
  h.model.reservationRoom = [] { return false; };
  EngineRequest first = h.request(1, std::vector<uint32_t>(65, 248056));
  first.images = {{8, 16, 8, 8, 0x1111, 0x2222}};
  first.imagePixels.assign(first.images[0].pixelBytes(splash::ops::kImagePatchPixels), 1);
  EngineRequest second = first;
  second.id = 2;
  second.images[0].pixelsOmitted = true;
  const std::vector<uint8_t> pixels = std::exchange(second.imagePixels, {});
  h.engine.submit(std::move(first));
  h.runUntilIdle();
  require(h.events.completedCount == 1 && h.engine.snapshot().resources.stateCache.entries == 0,
          "the prompt's state was captured");
  const uint64_t held = h.memory->total();
  const uint32_t pages = h.engine.snapshot().resources.pool.pagesAllocated;
  h.engine.submit(std::move(second));
  for (uint32_t tick = 0; tick < 4; ++tick)
    static_cast<void>(h.tick());
  require(h.events.pixelRequests == std::vector<std::pair<uint64_t, std::vector<uint32_t>>>{{2, {0}}} &&
              h.model.requests.empty() && h.governor->ledger().claims().empty() && h.memory->total() == held &&
              h.engine.snapshot().resources.pool.pagesAllocated == pages &&
              h.engine.snapshot().resources.pool.pagesActive == 0,
          "a request without its image's pixels took memory where no prefix held the image");
  h.engine.providePixels(2, 0, pixels);
  h.runUntilIdle();
  require(h.events.completedCount == 2 && h.events.failures.empty() && h.events.starts.back() == 0,
          "the request did not run once its image's pixels were there");
}

// A request without an image's pixels that comes while another prefills the
// prefix it shares waits for it, as one with them does, and starts from it:
// whether a request carries an image's pixels is not where their prefixes
// differ.
void testAWaiterWithoutAnImagesPixelsStartsFromTheSharedPrefix() {
  ImageSpan a{40, 16, 8, 8, 0x1111, 0x2222};
  const ImageSpan b{200, 16, 8, 8, 0x3333, 0x4444};
  const ImageSpan c{200, 16, 8, 8, 0x5555, 0x6666};
  test::EngineHarness h({.pages = 64});
  Executor &model = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  EngineRequest producer = request(1, std::vector<uint32_t>(289, 248056));
  producer.images = {a, b};
  producer.imagePixels.assign(2 * a.pixelBytes(splash::ops::kImagePatchPixels), 1);
  EngineRequest waiter = request(2, std::vector<uint32_t>(289, 248056));
  a.pixelsOmitted = true;
  waiter.images = {a, c};
  waiter.imagePixels.assign(c.pixelBytes(splash::ops::kImagePatchPixels), 1);
  engine.submit(std::move(producer));
  engine.submit(std::move(waiter));
  static_cast<void>(tickAt(h, 0));
  require(model.requests.size() == 1 && engine.snapshot().scheduler.waitingPrefix == 1,
          "the request without the image's pixels did not wait for the shared prefix");
  h.runUntilIdle();
  require(events.starts.size() == 2 && events.starts[1] == 192 && events.completedCount == 2 &&
              events.failedCount == 0,
          "the request without the image's pixels did not start from the shared prefix");
}

// Two token-identical prompts share their prefix up to the block that holds
// the start of the first image on which they differ: the later one waits for
// the junction there and resumes from it.
void testSharedPrefillBoundaryStopsAtTheFirstDifferentImage() {
  const ImageSpan a{40, 16, 8, 8, 0x1111, 0x2222};
  const ImageSpan b{200, 16, 8, 8, 0x3333, 0x4444};
  const ImageSpan c{200, 16, 8, 8, 0x5555, 0x6666};
  ImageSpan otherA = a;
  otherA.digestLo ^= 1;
  struct Shape {
    std::vector<ImageSpan> producer;
    std::vector<ImageSpan> waiter;
    uint32_t shared = 0;
  };
  for (const Shape &shape : {Shape{{a, b}, {a, c}, 192}, Shape{{a}, {otherA}, 32}}) {
    test::EngineHarness h({.pages = 64});
    Executor &model = h.model;
    Events &events = h.events;
    engine::Engine &engine = h.engine;
    const auto withImages = [](uint64_t id, const std::vector<ImageSpan> &images) {
      EngineRequest result = request(id, std::vector<uint32_t>(289, 248056));
      result.images = images;
      for (const ImageSpan &image : images)
        result.imagePixels.resize(result.imagePixels.size() + image.pixelBytes(splash::ops::kImagePatchPixels), 1);
      return result;
    };
    engine.submit(withImages(1, shape.producer));
    engine.submit(withImages(2, shape.waiter));
    static_cast<void>(tickAt(h, 0));
    require(model.requests.size() == 1 && engine.snapshot().scheduler.waitingPrefix == 1,
            "the later request did not wait for the shared prefix");
    h.runUntilIdle();
    require(events.starts.size() == 2 &&
                events.starts[1] == shape.shared &&
                model.prefillRows == 289 + 289 - shape.shared && events.completedCount == 2,
            "the shared prefix did not end at the block of the first different image");
  }
}

// One prefill chunk that every caller's prompt shares, then 65 tokens of
// `token`: the replay state lands at 2112. A prompt branching off a cached
// one at the end of the chunk plans a junction there, a draft window past
// the start.
std::vector<uint32_t> branchPrompt(uint32_t token) {
  std::vector<uint32_t> prompt(model::ExecutionLimits::prefillTokenBudget);
  std::iota(prompt.begin(), prompt.end(), 1);
  prompt.resize(prompt.size() + 65, token);
  return prompt;
}

// A request branching off a cached conversation that goes on to a state of
// its own publishes the junction at the branch point, then its own latest
// replay state.
void testOneRequestPublishesJunctionAndLatestReplayState() {
  test::EngineHarness h({.pages = 256, .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
  Executor &executor = h.model;
  engine::Engine &engine = h.engine;

  engine.submit(request(5, branchPrompt(777)));
  h.runUntilIdle();
  engine.submit(request(6, branchPrompt(888)));
  h.runUntilIdle();

  const DraftContextPlan &plan = executor.plans.at(6);
  const auto snapshot = engine.snapshot();
  require(plan.boundaries.size() == 3 && plan.boundaries[0].boundary == 2048 &&
              plan.boundaries[1].boundary == 2112 &&
              plan.boundaries[2].boundary == 2113,
          "junction, latest replay state, and active end were not ordered");
  require(executor.reservations == 3 && snapshot.junctionMaterializations == 1 &&
              snapshot.replayStatePublications == 2 &&
              snapshot.resources.stateCache.entries == 3,
          "one request did not retain both sparse composite states");
}

// A junction costs a cached state, its capture and a draft window of
// draft context, so it is planned only where it saves a later request at
// least a draft window of prefill: at a branch point that far past the state
// the request resumes from.
void testLazyJunctionNeedsADraftWindowOfGain() {
  test::EngineHarness h({.pages = 256, .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
  Executor &executor = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  std::vector<uint32_t> shared(2112);
  std::iota(shared.begin(), shared.end(), 1);
  // The shared prefix, then 161 tokens of the conversation's own from
  // `first` on: its replay state lands at 2272.
  const auto conversation = [&](uint32_t first) {
    std::vector<uint32_t> prompt = shared;
    prompt.resize(shared.size() + 161);
    std::iota(prompt.begin() + shared.size(), prompt.end(), first);
    return prompt;
  };
  const std::vector<uint32_t> cached = conversation(10'000);
  engine.submit(request(1, cached));
  h.runUntilIdle();
  engine.submit(request(2, conversation(20'000)));
  h.runUntilIdle();
  require(engine.snapshot().junctionMaterializations == 1,
          "a branch off the cached conversation did not publish its junction");
  const uint32_t restored = executor.restored;
  engine.submit(request(3, conversation(30'000)));
  h.runUntilIdle();
  require(executor.restored == restored + 2112 &&
              events.starts.back() == 2112,
          "a third branch did not resume from the junction");
  // This one follows the cached conversation 96 tokens past the junction,
  // where that one goes on to its state, and then branches.
  std::vector<uint32_t> follower = cached;
  std::iota(follower.begin() + shared.size() + 96, follower.end(), 40'000);
  engine.submit(request(4, follower));
  h.runUntilIdle();
  const auto &boundaries = executor.plans.at(4).boundaries;
  require(events.starts.back() == 2112 &&
              std::none_of(boundaries.begin(), boundaries.end(),
                           [](const DraftBoundaryPlan &boundary) {
                             return boundary.boundary == 2112 + 96;
                           }) &&
              engine.snapshot().junctionMaterializations == 1,
          "a branch point 96 tokens past the resumed state planned a junction");
}

// Buffers refused for the latest replay state come from recycling the least
// recently used cached state, which is an older unrelated state, not the
// junction state this same request published one command earlier.
void testLatestReplayDenialRecyclesOlderStateNotTheJunction() {
  GovernedHost host;
  test::EngineHarness h({.pages = 256,
                         .engine = host.connect({}),
                         .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
  engine::Cache &resources = h.cache;
  Executor &executor = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;

  engine.submit(request(70, std::vector<uint32_t>(65, 7000)));
  h.runUntilIdle();
  engine.submit(request(7, branchPrompt(777)));
  h.runUntilIdle();
  const auto older = resources.snapshot();
  require(older.stateCache.entries == 2 && older.stateCache.evictions == 0,
          "older unrelated state was not left in the cache");

  engine.submit(request(8, branchPrompt(888)));
  require(tickAt(h, 1) && tickAt(h, 2),
          "request did not publish its junction state");
  require(engine.snapshot().junctionMaterializations == 1 &&
              resources.snapshot().stateCache.entries == 3,
          "lazy junction was not materialized in the first command");
  // The pages this request held for the cached prefix are free; while the
  // engine may not grow, the replay state's buffers take none of them and
  // recycle a state.
  host.pause(true);
  executor.deniedReservations = 1;
  h.runUntilIdle();
  host.pause(false);

  const DraftContextPlan &plan = executor.plans.at(8);
  const auto snapshot = engine.snapshot();
  require(plan.boundaries.size() == 3 && plan.boundaries[0].boundary == 2048 &&
              plan.boundaries[1].boundary == 2112 &&
              plan.boundaries[2].boundary == 2113,
          "the plan did not keep its boundaries");
  require(executor.deniedReservations == 0 &&
              snapshot.recycledStatePublications == 1 &&
              snapshot.replayStatePublications == 3 &&
              snapshot.replayStatePublicationFailures == 0 &&
              snapshot.resources.stateCache.evictions == 1 &&
              snapshot.resources.stateCache.entries == 3,
          "latest-state denial did not recycle exactly one older state");

  // The junction state survived the recycle: another branch resumes from
  // it, while the recycled prompt is back to KV without a state and
  // publishes its replay state again.
  const uint32_t restored = executor.restored;
  engine.submit(request(9, branchPrompt(999)));
  h.runUntilIdle();
  require(executor.restored == restored + 2048 &&
              events.starts.back() == 2048,
          "latest-state denial discarded the independent junction state");
  engine.submit(request(71, std::vector<uint32_t>(65, 7000)));
  h.runUntilIdle();
  require(events.starts.back() == 0 &&
              engine.snapshot().replayStatePublications == 5 &&
              engine.snapshot().junctionMaterializations == 1,
          "recycled state was not the older unrelated one");
}

void testCancellationAfterJunctionDiscardsLaterState() {
  test::EngineHarness h({.pages = 256, .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
  Executor &executor = h.model;
  engine::Engine &engine = h.engine;

  engine.submit(request(9, branchPrompt(777)));
  h.runUntilIdle();
  engine.submit(request(10, branchPrompt(999)));
  require(tickAt(h, 1) && tickAt(h, 2),
          "request did not publish its first sparse state");
  const auto published = engine.snapshot();
  require(published.resources.stateCache.entries == 2 &&
              published.junctionMaterializations == 1 &&
              executor.reservationAttempts == 2,
          "junction publication did not land in the first command");
  engine.cancel(10, 0.0);
  h.runUntilIdle();
  // The 2112 boundary is dropped with the lane: no reservation, no failure
  // counted, and the junction state stays cached.
  const auto cancelled = engine.snapshot();
  require(executor.reservationAttempts == 2 &&
              cancelled.resources.stateCache.entries == 2 &&
              cancelled.resources.stateCache.publications == 2 &&
              cancelled.replayStatePublications == 1 &&
              cancelled.replayStatePublicationFailures == 0 &&
              cancelled.cancelled == 1 && executor.requests.empty() &&
              cancelled.resources.activeRequests == 0,
          "cancellation leaked or removed the wrong sparse state");
}

// A shared prefill's junction is an ordinary publication: with no cached
// state to recycle, it makes room from another conversation's cached KV, an
// extent at a time, and the sibling resumes from it rather than recompute
// the shared prefix.
void testSharedJunctionPublishesFromCachedKv() {
  GovernedHost host;
  test::EngineHarness h({.pages = 64, .engine = host.connect({})});
  test::TestKvStorage &storage = h.storage;
  engine::Cache &resources = h.cache;
  Executor &executor = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  // Another conversation's KV, with no state, fills two whole extents.
  resources.beginRequest(900);
  require(resources.ensureTokens(900, 256).granted(), "the other conversation got no pages");
  resources.publishCommittedBlocks(900, std::vector<uint32_t>(257, 6), 256, {});
  resources.endRequest(900);
  // A state's buffers need memory that only a released extent gives: until
  // one is released, each asks the engine's limit for one state's buffers,
  // which it leaves no room for.
  const uint32_t releases = storage.releasedExtents;
  executor.reservationRoom = [&] {
    return storage.releasedExtents > releases || static_cast<bool>(host.reserve(64));
  };
  host.leaveRoom(0);
  for (uint32_t id = 1; id <= 2; ++id) {
    std::vector<uint32_t> prompt(193, 7);
    std::fill(prompt.begin() + 160, prompt.end(), id + 10);
    engine.submit(request(id, prompt));
  }
  h.runUntilIdle();
  const auto snapshot = engine.snapshot();
  require(snapshot.junctionMaterializations == 1 &&
              snapshot.junctionMaterializationFailures == 0 && storage.releasedExtents > releases &&
              executor.restored == 160 && executor.prefillRows == 193 + 33 && events.completedCount == 2,
          "the shared junction did not make room from cached KV");
}

// Ticks the harness at 1 to 6 ms: the constrained request's initial mask,
// its first token, then its first cycle's overlapped verify.
void advanceToOverlappedVerify(test::EngineHarness &h, uint64_t requestId) {
  Executor &executor = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  require(tickAt(h, 1) && tickAt(h, 2), "constrained request did not reach its initial mask");
  require(events.maskRequests.size() == 1 &&
              events.maskRequests[0].first == requestId &&
              events.maskRequests[0].second.empty(),
          "initial constrained mask request is malformed");
  const std::array<uint32_t, 1> initialMask{1};
  engine.provideMask(requestId, initialMask, {});
  // Its first token is selected, then its first cycle drafts.
  require(tickAt(h, 3) && tickAt(h, 4) && tickAt(h, 5) && tickAt(h, 6),
          "constrained request did not launch overlapped verification");
  require(engine.commandInFlight() && executor.overlap &&
              events.maskRequests.size() == 2 &&
              events.maskRequests[1].first == requestId &&
              events.maskRequests[1].second.size() == 8,
          "target forward did not retain its batch while requesting a mask");
}

// Once its first token is selected, a constrained lane decodes in the command
// of an unconstrained lane of its priority. The command asks for the
// constrained lane's verify mask alone, a mask response for the other lane
// does not reach the model, and the one mask completes the command for both.
void testConstrainedLaneSharesDecodeCommand() {
  test::EngineHarness h({.pages = 8, .shape = [](Executor &shape) { shape.maximumLanes = 2; }});
  Executor &executor = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  executor.decodeFinishes = false;

  engine.submit(constrainedRequest(1, 100'000));
  EngineRequest unconstrained = request(2, {2});
  unconstrained.maxNewTokens = 100;
  unconstrained.deadlineMilliseconds = 100'000;
  engine.submit(std::move(unconstrained));
  double now = 1;
  tickUntil(h, now, [&] { return events.maskRequests.size() == 1; },
            "the constrained prompt did not ask for its first mask");
  const std::array<uint32_t, 1> mask{1};
  engine.provideMask(1, mask, {});
  tickUntil(h, now, [&] { return events.maskRequests.size() == 2; },
            "the constrained lane's first cycle did not ask for its verify mask");
  require(engine.commandInFlight() && executor.overlap && executor.overlap->requestId == 1 &&
              events.maskRequests[1].first == 1,
          "the shared command did not wait for the constrained lane's mask");
  const uint32_t provided = executor.providedMasks;
  const size_t unconstrainedTokens = events.outputs[2].size();
  engine.provideMask(2, mask, {});
  require(executor.providedMasks == provided && events.failedCount == 0,
          "a mask for the lane that asked for none reached the model");
  engine.provideMask(1, mask, {});
  require(tickAt(h, now++) && !engine.commandInFlight() && events.outputs[1] == std::vector<uint32_t>{42} &&
              events.outputs[2].size() > unconstrainedTokens &&
              engine.snapshot().scheduler.decodeBatchesByWidth[1] != 0,
          "the constrained lane's mask did not complete the command for both lanes");
  for (const uint64_t id : {1, 2})
    engine.cancel(id, 0.0);
  tickUntil(h, now, [&] { return idle(engine); }, "engine did not reach idle");
  require(events.failedCount == 0, "a lane failed");
}

// A command's engine cycle runs from the previous command's retirement while
// the engine stays busy, so it covers the host work between commands, and
// from the command's plan after a tick that found nothing to do.
void testDecodeCycleCoversHostWork() {
  test::EngineHarness h({.pages = 8, .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
  Executor &executor = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  executor.decodeFinishes = false;

  EngineRequest greedy = request(1, {1});
  greedy.maxNewTokens = 2;
  engine.submit(std::move(greedy));
  // Each command is planned 5 ms after the previous one retires and
  // retires 10 ms after its plan.
  for (double now : {10.0, 20.0, 25.0, 35.0, 40.0, 50.0})
    require(tickAt(h, now), "the greedy request stalled");
  using Cycles = std::vector<std::pair<WorkKind, double>>;
  require(events.completedCount == 1 &&
              events.cycles == Cycles{{WorkKind::Prefill, 10.0},
                                      {WorkKind::Decode, 15.0},
                                      {WorkKind::Decode, 15.0}},
          "back-to-back commands were not timed from retirement to retirement");
  require(!tickAt(h, 60.0), "a finished request kept the engine busy");

  engine.submit(constrainedRequest(2));
  require(tickAt(h, 100.0) && tickAt(h, 110.0) &&
              events.maskRequests.size() == 1 && !tickAt(h, 130.0),
          "a lane waiting for its first mask kept the engine busy");
  const std::array<uint32_t, 1> mask{1};
  engine.provideMask(2, mask, {});
  require(tickAt(h, 140.0) && tickAt(h, 150.0) &&
              events.cycles.back() == std::pair{WorkKind::Decode, 10.0},
          "a decode planned after an idle tick was not timed from its plan");
}

// A constrained prompt asks for its first mask when its prefill completes
// and takes no decode slot until the mask arrives; its first token is then
// selected by a plan of its own, and drafting starts with the next.
void testConstrainedPrefillRequestsMaskWithoutDecodeSlot() {
  test::EngineHarness h({.pages = 8, .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
  Executor &executor = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;

  engine.submit(constrainedRequest(1));
  require(tickAt(h, 1) && tickAt(h, 2) &&
              events.maskRequests.size() == 1 &&
              events.maskRequests[0].first == 1 &&
              events.maskRequests[0].second.empty(),
          "the prefill completion did not ask for the first mask");
  require(events.cycles == std::vector<std::pair<WorkKind, double>>{
                               {WorkKind::Prefill, 1.0}},
          "the first mask cost a command");
  for (double now = 3; now < 10; ++now)
    require(!tickAt(h, now) && !engine.commandInFlight(),
            "a decode plan ran before the first mask arrived");
  const std::array<uint32_t, 1> mask{1};
  engine.provideMask(1, mask, {});
  require(tickAt(h, 10) && tickAt(h, 11) && events.emitted == 0 &&
              events.cycles.back().first == WorkKind::Decode &&
              !executor.overlap,
          "the first token's selection drafted or emitted a token");
  require(tickAt(h, 12) && executor.overlap && engine.commandInFlight(),
          "the first draft did not follow the selection");
}

void testConstraintMaskWaitHonorsCancelAndDeadline() {
  {
    test::EngineHarness h({.pages = 8, .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
    Executor &executor = h.model;
    Events &events = h.events;
    engine::Engine &engine = h.engine;
    engine.submit(constrainedRequest(201));
    advanceToOverlappedVerify(h, 201);
    engine.cancel(201, 0.0);
    const std::array<uint32_t, 1> lateMask{1};
    engine.provideMask(201, lateMask, {});
    engine.failRequest(201, LaneOutcome::InvalidMask, "late mask");
    require(executor.overlap->abandoned && tickAt(h, 7) && idle(engine) &&
                events.completedCount == 1 && events.failedCount == 0 &&
                events.emitted == 0,
            "cancelled mask wait left an active scheduler batch");
  }

  {
    test::EngineHarness h({.pages = 8, .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
    Executor &executor = h.model;
    Events &events = h.events;
    engine::Engine &engine = h.engine;
    engine.submit(constrainedRequest(202, 100.0));
    advanceToOverlappedVerify(h, 202);
    require(tickAt(h, 100.0) && executor.overlap->abandoned &&
                idle(engine) && events.failedCount == 1,
            "deadline did not terminate an in-flight host mask wait");
  }
}

// A verify mask the server leaves unanswered fails its request alone once
// the limit passes: the command commits without the mask, a mask that comes
// after the limit is ignored, and the lane goes to the request waiting for
// it.
void testUnansweredVerifyMaskFailsOnlyItsRequest() {
  test::EngineHarness h({.pages = 8, .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
  Executor &executor = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  engine.submit(constrainedRequest(203, 100'000.0));
  // The verify mask is requested at tick 6.
  advanceToOverlappedVerify(h, 203);
  engine.submit(request(204, {2}));
  static_cast<void>(tickAt(h, 5005.0));
  require(engine.commandInFlight() && !executor.overlap->abandoned &&
              events.failedCount == 0,
          "a verify mask wait ended before its limit");
  // The command still runs after the limit, so a late mask finds the
  // request in flight.
  executor.overlap->held = true;
  require(tickAt(h, 5006.0) && engine.commandInFlight() &&
              executor.overlap->abandoned && events.failedCount == 0,
          "an unanswered verify mask wait did not end at its limit");
  const std::array<uint32_t, 1> lateMask{1};
  engine.provideMask(203, lateMask, {});
  require(!executor.overlap->provided,
          "a verify mask that came after the limit reached the model");
  executor.overlap->held = false;
  require(tickAt(h, 5007.0) && !engine.commandInFlight() &&
              events.failures == std::vector<std::string>{"mask_timeout"} &&
              events.failureDetails.front().second && events.emitted == 0 &&
              events.completedCount == 0,
          "an unanswered verify mask did not fail its request as retryable");
  require(tickAt(h, 5008.0) && events.startIds.back() == 204,
          "the timed-out request's lane did not go to the waiting request");
  h.runUntilIdle();
  require(events.completedCount == 1 && events.failedCount == 1,
          "the waiting request did not complete after the mask timeout");
}

// An initial mask the server leaves unanswered fails its request when the
// limit passes, which the engine's next wakeup names; an answered mask
// clears the limit.
void testUnansweredInitialMaskFails() {
  for (const bool answered : {false, true}) {
    test::EngineHarness h({.pages = 8, .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
    Executor &executor = h.model;
    Events &events = h.events;
    engine::Engine &engine = h.engine;
    engine.submit(constrainedRequest(205, 100'000.0));
    require(tickAt(h, 1) && tickAt(h, 2) &&
                events.maskRequests.size() == 1,
            "constrained request did not reach its initial mask");
    require(engine.nextWakeupMilliseconds() == 5002.0,
            "the initial mask wait did not schedule its limit");
    if (answered) {
      const std::array<uint32_t, 1> initialMask{1};
      engine.provideMask(205, initialMask, {});
      require(engine.nextWakeupMilliseconds() == 100'000.0 &&
                  tickAt(h, 5002.0) && events.failedCount == 0,
              "an answered initial mask kept its limit");
      continue;
    }
    static_cast<void>(tickAt(h, 5001.0));
    require(events.failedCount == 0, "an initial mask wait ended early");
    require(tickAt(h, 5002.0) &&
                events.failures == std::vector<std::string>{"mask_timeout"} &&
                events.failureDetails.front().second &&
                executor.requests.empty() && idle(engine),
            "an unanswered initial mask did not fail its request");
  }
}

void testDecodeNearContextCeilingCoversVerifyRows() {
  test::EngineHarness h(
      {.pages = 8, .engine = {.maxContext = 64}, .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
  Executor &executor = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  executor.decodeFinishes = false;

  // prompt + max_tokens fill a context that is a whole number of pages; the
  // last decode cycles store verify rows past the logical ceiling.
  EngineRequest value = request(10, std::vector<uint32_t>(57, 10));
  value.maxNewTokens = 7;
  engine.submit(value);
  h.runUntilIdle();
  require(events.completedCount == 1 && events.failedCount == 0 &&
              events.emitted == 7,
          "decode at the context ceiling lost its verify-row page coverage");
}

void testExpiredMaskWaitFinalizesWhileAnotherCommandRuns() {
  test::EngineHarness h({.pages = 8, .shape = [](Executor &shape) { shape.maximumLanes = 2; }});
  Executor &executor = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;

  engine.submit(constrainedRequest(300, 100.0));
  require(tickAt(h, 1) && tickAt(h, 2),
          "constrained request did not reach its initial mask wait");
  require(events.maskRequests.size() == 1, "initial mask was not requested");

  executor.holdDecodeUntil = std::make_shared<std::atomic<bool>>(false);
  engine.submit(request(301, {2}));
  require(tickAt(h, 5) && tickAt(h, 6) && tickAt(h, 7) &&
              engine.commandInFlight(),
          "peer decode command was not held in flight");

  // The waiting request expires while the peer command is still running. It
  // must be finalized now; its late mask then finds no live request.
  require(tickAt(h, 150.0) && events.failedCount == 1 &&
              engine.commandInFlight(),
          "expired mask wait was not finalized behind an in-flight command");
  *executor.holdDecodeUntil = true;
  for (double now = 151.0; now < 160.0 && !idle(engine); ++now)
    static_cast<void>(tickAt(h, now));
  require(idle(engine) && events.completedCount == 1 &&
              events.failedCount == 1,
          "peer request did not complete after the expired wait was removed");
}

void testOrdinaryInFlightDeadlineDrainsWithoutPublishingOrOutput() {
  for (WorkKind heldKind : {WorkKind::Prefill, WorkKind::Decode}) {
    test::EngineHarness h({.pages = 8, .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
    engine::Cache &resources = h.cache;
    Executor &executor = h.model;
    Events &events = h.events;
    engine::Engine &engine = h.engine;
    auto released = std::make_shared<std::atomic<bool>>(false);
    if (heldKind == WorkKind::Prefill)
      executor.holdPrefillUntil = released;
    else
      executor.holdDecodeUntil = released;
    auto value = request(310, std::vector<uint32_t>(65, 310));
    value.deadlineMilliseconds = 100;
    engine.submit(std::move(value));
    // One command prefills the prompt, capturing its replay point at 64.
    const uint32_t launchTick = heldKind == WorkKind::Prefill ? 1 : 3;
    for (uint32_t tick = 1; tick <= launchTick; ++tick)
      require(tickAt(h, tick), "request did not launch the held command");
    require(engine.commandInFlight(), "test command did not remain in flight");
    const auto before = resources.snapshot();
    require(tickAt(h, 100) && engine.commandInFlight() &&
                executor.requests.size() == 1 && events.failedCount == 0 &&
                resources.snapshot().pool.pagesActive == before.pool.pagesActive,
            "ordinary deadline released resources owned by in-flight Metal");
    require(engine.nextWakeupMilliseconds() == 1100.0 && !tickAt(h, 101),
            "expired in-flight request lost its bounded health wakeup");
    engine.cancel(310, 0.0); // A later cancel must not replace the deadline failure.
    *released = true;
    // A held prefill expires with the state it captured, which goes back to
    // the pool; a held decode follows the prefill that published it.
    require(tickAt(h, 102) && idle(engine) && events.failedCount == 1 &&
                events.failures.front() == "deadline_exceeded" &&
                events.failureDetails.front().first ==
                    "request deadline exceeded" &&
                events.completedCount == 0 && events.emitted == 0 &&
                executor.captures.size() == 1 && executor.requests.empty(),
            "expired ordinary command emitted output or lost its deadline");
    const auto after = resources.snapshot();
    require(after.stateCache.publications == before.stateCache.publications &&
                after.pool.pagesPrefix == before.pool.pagesPrefix &&
                after.pool.pagesActive == 0 && after.activeRequests == 0,
            "expired ordinary command published cache state or leaked resources");
  }
}

void testStalledSuspensionFailsWithCapacity() {
  test::EngineHarness h({.pages = 8, .shape = [](Executor &shape) { shape.maximumLanes = 2; }});
  test::TestKvStorage &storage = h.storage;
  Executor &executor = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  executor.kvGrowthBlocked = &storage.growthBlocked;
  executor.unblockGrowthOnSuspend = false;

  storage.growthBlocked = true;
  engine.submit(request(60, {60}));
  engine.submit(request(61, {61}));
  require(tickAt(h, 1.0) && tickAt(h, 2.0) && executor.suspensions == 1 &&
              events.capacityExhaustedCount == 1,
          "preemption did not identify that the remaining singleton cannot fit");

  // Nothing completes between suspension and retry, so suspending again would
  // only rotate the same two lanes forever: the suspended lane fails at its
  // resume.
  for (double now = 102.0; now < 140.0 && !idle(engine); ++now)
    static_cast<void>(tickAt(h, now));
  require(idle(engine) && events.capacityExhaustedCount == 2 &&
              engine.snapshot().resourceSuspensions == 1 &&
              engine.snapshot().resourceResumptions == 0 && executor.prefillRows == 0,
          "stalled suspension did not converge to a capacity failure");
  const std::string &message = events.failureDetails.back().first;
  require(message.find(", a Resident lane of ") != std::string::npos &&
              message.find(" tokens at its resume, ") != std::string::npos,
          "the suspended lane did not fail naming its lane at its resume: " + message);
}

void testTerminalAnchorWithoutKvIsNotCached() {
  for (uint32_t withoutKv : {1U, 0U}) {
    test::EngineHarness h({.pages = 8, .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
    engine::Cache &resources = h.cache;
    Executor &executor = h.model;
    Events &events = h.events;
    engine::Engine &engine = h.engine;
    executor.decodeTokensWithoutKv = withoutKv;

    // 31 prompt tokens plus the emitted token complete one Page32 block only
    // when that token has a stored KV row.
    engine.submit(request(70, std::vector<uint32_t>(31, 70)));
    h.runUntilIdle();
    require(events.completedCount == 1 && events.emitted == 1,
            "terminal anchor request did not complete");
    require(resources.snapshot().pool.pagesPrefix == (withoutKv ? 0U : 1U),
            "token without a KV row changed the cached block count");
  }
}

// A request that no command serves for 10 s while work of a higher priority
// runs is scheduled one priority up, again after each 10 s more, until a
// command commits its rows or a decode step for it (Scheduler::promoteStarved).
// The engine below ticks every 100 ms and its commands end at the tick after
// they start, so a request waits at most 10 s and a step: the tick that
// promotes it, the command in flight then and its own, 400 ms here. Its
// requests' prompts, 40 tokens unless a test gives another, send their first
// token from their prefill, and they decode without end, each decode step
// sending a token past those sent.
constexpr double kStarvation = 10'000.0;
constexpr double kStarvationStep = 400.0;

struct Starving final {
  // `lanes`: the lanes the engine runs.
  explicit Starving(uint32_t lanes = model::ExecutionLimits::defaultLanes)
      : h({.pages = 512, .shape = [lanes](Executor &shape) { shape.maximumLanes = shape.lanes = lanes; }}) {
    h.model.decodeFinishes = false;
    h.model.firstTokens = true;
    h.model.decodeTokens = 2;
  }
  // A constrained request selects each token under a mask the test answers.
  double submit(uint64_t id, RequestPriority priority, uint32_t output = 1'000'000, bool constrained = false,
                uint32_t prompt = 40) {
    auto value = request(id, std::vector<uint32_t>(prompt, static_cast<uint32_t>(id)));
    value.priority = priority;
    value.maxNewTokens = output;
    value.deadlineMilliseconds = 1e9;
    if (constrained)
      value.constraint = ConstraintMode::TokenMask;
    h.engine.submit(std::move(value));
    return h.now();
  }
  // Ticks for `milliseconds` or until done(), the clock 100 ms on after each.
  void runFor(double milliseconds, const std::function<bool()> &done = [] { return false; }) {
    for (const double end = h.now() + milliseconds; h.now() < end && !done();) {
      static_cast<void>(h.tick());
      h.advanceTo(h.now() + 100.0);
    }
  }
  // When the request's tokens went out: its prefill's first one, then each
  // decode step's.
  [[nodiscard]] std::vector<double> &progress(uint64_t id) { return h.events.tokenTimes[id]; }
  // The longest the request went without progress from `since` to now.
  [[nodiscard]] double longestWait(uint64_t id, double since) {
    double longest = 0.0;
    for (const double at : progress(id))
      if (at > since) {
        longest = std::max(longest, at - since);
        since = at;
      }
    return std::max(longest, h.now() - since);
  }

  test::EngineHarness h;
};

// A Normal request beside a Foreground lane that decodes without end, the
// issue's steady attended traffic with lanes free: strict priority never
// started it. It waits while it has not starved, then starts once it has
// starved 10 s, and from then on makes progress at least every 10 s and a
// step, a command a promotion, while the Foreground lane goes on decoding.
void testNormalStarvationUnderForegroundIsBounded() {
  Starving s;
  s.submit(1, RequestPriority::Foreground);
  s.runFor(1'000.0, [&] { return !s.progress(1).empty(); });
  const double arrived = s.submit(2, RequestPriority::Normal);
  s.runFor(45'000.0);
  const std::vector<double> &progress = s.progress(2);
  require(!progress.empty(), "the Normal request made no progress in 45 s beside a Foreground lane");
  require(progress.front() - arrived >= kStarvation,
          "the Normal request ran beside the Foreground lane after " +
              std::to_string((progress.front() - arrived) / 1000.0) + " s, before it had starved 10 s");
  const double longest = s.longestWait(2, arrived);
  require(longest <= kStarvation + kStarvationStep && progress.size() >= 4,
          "the Normal request went " + std::to_string(longest / 1000.0) + " s without progress beside a " +
              "Foreground lane, past 10 s and a step, and made progress " + std::to_string(progress.size()) +
              " times in 45 s");
  require(s.h.longestDecodeGap(1) <= 2 * kStarvationStep,
          "the Foreground lane waited " + std::to_string(s.h.longestDecodeGap(1)) + " ms for a starved request");
}

// A Background request that makes progress is not promoted: one that has
// decoded for 12 s waits while a short Normal request runs, and a Background
// request that arrives beside it starts at once. Promoted 10 s after its
// arrival, as 1.7.2 to 1.7.4 did, it decoded beside the Normal request and
// held the later Background request back for 10 s, as long background tasks
// held each new one.
void testAProgressingRequestIsNotPromoted() {
  Starving s;
  s.submit(1, RequestPriority::Background);
  s.runFor(12'000.0);
  require(s.progress(1).size() > 30, "the Background request did not decode alone");
  s.submit(2, RequestPriority::Normal, 8);
  s.runFor(5'000.0, [&] { return s.h.events.usage.contains(2); });
  require(s.h.events.usage.contains(2), "the short Normal request did not end");
  const double normalFrom = s.progress(2).front(), normalTo = s.progress(2).back();
  require(std::ranges::none_of(s.progress(1), [&](double at) { return at > normalFrom && at <= normalTo; }),
          "the Background request that made progress was promoted: it decoded beside the Normal request");
  s.runFor(1'000.0);
  const double arrived = s.submit(3, RequestPriority::Background);
  s.runFor(5'000.0, [&] { return !s.progress(3).empty(); });
  require(!s.progress(3).empty() && s.progress(3).front() - arrived <= kStarvationStep,
          "a Background request waited " + std::to_string((s.h.now() - arrived) / 1000.0) +
              " s to start beside a Background request that makes progress");
  require(s.longestWait(1, normalTo) <= kStarvationStep,
          "the Background requests did not decode together once the Normal request ended");
}

// A Background request beside a Foreground lane that decodes without end:
// promoted once to Normal it still waits, so it is promoted again, to
// Foreground, after 10 s more, and makes progress at least every 20 s and a
// step. Promoted once, as 1.7.2 to 1.7.4 did, it never ran.
void testAStarvedBackgroundRequestIsPromoted() {
  Starving s;
  s.submit(1, RequestPriority::Foreground);
  s.runFor(1'000.0, [&] { return !s.progress(1).empty(); });
  const double arrived = s.submit(2, RequestPriority::Background);
  s.runFor(50'000.0);
  const std::vector<double> &progress = s.progress(2);
  require(!progress.empty(), "the Background request made no progress in 50 s beside a Foreground lane");
  require(progress.front() - arrived >= 2 * kStarvation,
          "the Background request ran beside the Foreground lane after " +
              std::to_string((progress.front() - arrived) / 1000.0) + " s, before it had starved 20 s");
  const double longest = s.longestWait(2, arrived);
  require(longest <= 2 * kStarvation + kStarvationStep && progress.size() >= 2,
          "the Background request went " + std::to_string(longest / 1000.0) + " s without progress beside a " +
              "Foreground lane, past 20 s and a step, and made progress " + std::to_string(progress.size()) +
              " times in 50 s");
}

// A Background request behind a Normal lane that decodes without end starts
// once it has starved 10 s. Starved 10 s again it is scheduled as Normal, and
// still yields its lane as Background: a Normal start refused memory then
// suspends it, not the Normal lane, and runs.
void testAStarvedRequestYieldsItsLaneAsItsOwnPriority() {
  Starving s;
  s.submit(1, RequestPriority::Normal);
  s.runFor(1'000.0, [&] { return !s.progress(1).empty(); });
  const double arrived = s.submit(2, RequestPriority::Background);
  s.runFor(9'000.0, [&] { return !s.progress(2).empty(); });
  require(s.progress(2).empty(), "the Background request ran beside the Normal lane before it starved 10 s");
  s.runFor(2'000.0, [&] { return !s.progress(2).empty(); });
  require(!s.progress(2).empty() && s.progress(2).front() - arrived <= kStarvation + kStarvationStep,
          "the Background request did not start once it had starved 10 s");
  const double served = s.progress(2).front();
  s.runFor(served + kStarvation - s.h.now());
  require(s.progress(2).size() == 1, "the Background request ran beside the Normal lane before it starved again");
  Executor &executor = s.h.model;
  executor.beginGrowthBlocked = [&] { return executor.lastBeginId == 3 && executor.requests.at(2).resident; };
  s.submit(3, RequestPriority::Normal);
  s.runFor(1'000.0, [&] { return !s.progress(3).empty() && !executor.resumedPrompts.empty(); });
  require(!s.progress(3).empty() && s.h.engine.snapshot().prioritySuspensions == 1 &&
              executor.resumedPrompts.size() == 1 && executor.resumedPrompts.front().front() == 2,
          "a Normal start refused memory did not suspend the starved Background lane to run");
  for (const uint64_t id : {1, 2, 3})
    s.h.engine.cancel(id, 0.0);
  s.h.runUntilIdle();
}

// A request starves only while work of a higher priority than the one it is
// scheduled at runs: a Normal start refused memory for 12 s beside a Normal
// lane waited among equals. Memory frees as a Foreground request arrives, and
// the start waits behind the Foreground work until it has starved 10 s behind
// it. Its clock ran from its first tick on rc/1.7.5, so the first tick of the
// Foreground work promoted it and it started beside that work at once.
void testAWaitAmongEqualsIsNotStarvation() {
  Starving s;
  Executor &executor = s.h.model;
  bool refused = true;
  executor.beginGrowthBlocked = [&] { return refused && executor.lastBeginId == 2; };
  s.submit(1, RequestPriority::Normal);
  s.runFor(1'000.0, [&] { return !s.progress(1).empty(); });
  s.submit(2, RequestPriority::Normal);
  s.runFor(12'000.0);
  require(s.progress(2).empty() && s.h.engine.resourceWaitSnapshot(s.h.now()).memory == 1,
          "the Normal start did not wait for memory beside the Normal lane");
  refused = false;
  const double arrived = s.submit(3, RequestPriority::Foreground);
  s.runFor(kStarvation + 2 * kStarvationStep, [&] { return !s.progress(2).empty(); });
  require(!s.progress(2).empty(), "the Normal start did not start once it had starved 10 s behind Foreground work");
  require(s.progress(2).front() - arrived >= kStarvation,
          "the Normal start that had waited 12 s among equals started " +
              std::to_string((s.progress(2).front() - arrived) / 1000.0) +
              " s after a Foreground request arrived, before it had starved 10 s behind its work");
}

// Work above a starved request is in service while it waits for its token
// mask too: a Normal request waits for the one lane behind constrained
// Foreground requests, each of which waits 1 s for the mask of its first
// token, the next arriving as one ends. Counting those waits, and losing
// nothing in the tick between two requests, it is promoted once it has
// starved 10 s and starts as the request holding the lane ends. A count that
// ran only while Foreground work prefilled or decoded, begun again at every
// tick without it, never reached 10 s here, and the request never started.
void testAStarvedRequestCountsTheMaskWaitsAboveIt() {
  constexpr double kMaskWait = 1'000.0;
  Starving s(1);
  Events &events = s.h.events;
  uint64_t next = 10;
  s.submit(next, RequestPriority::Foreground, 2, true);
  const double arrived = s.submit(1, RequestPriority::Normal);
  // Each request's first mask is answered 1 s after it asks, its later ones
  // at once.
  const std::array<uint32_t, 1> mask{1};
  std::vector<std::pair<double, uint64_t>> due;
  size_t asked = 0;
  double longest = 0.0, started = arrived;
  for (const double end = arrived + 30'000.0; s.h.now() < end && s.progress(1).empty();) {
    static_cast<void>(s.h.tick());
    for (; asked < events.maskRequests.size(); ++asked)
      due.emplace_back(s.h.now() + (events.maskRequests[asked].second.empty() ? kMaskWait : 0.0),
                       events.maskRequests[asked].first);
    std::erase_if(due, [&](const std::pair<double, uint64_t> &answer) {
      if (answer.first > s.h.now())
        return false;
      s.h.engine.provideMask(answer.second, mask, {});
      return true;
    });
    if (events.usage.contains(next)) {
      longest = std::max(longest, s.h.now() - started);
      started = s.submit(++next, RequestPriority::Foreground, 2, true);
    }
    s.h.advanceTo(s.h.now() + 100.0);
  }
  require(!s.progress(1).empty(), "the Normal request did not start in 30 s behind constrained Foreground requests");
  // It starts within 10 s, the tick after each request that ended, the
  // request holding the lane and its own start.
  const double waited = s.progress(1).front() - arrived;
  require(waited >= kStarvation && waited <= kStarvation + 100.0 * double(next - 10) + longest + kStarvationStep &&
              next > 12,
          "the Normal request behind constrained Foreground requests of up to " + std::to_string(longest) +
              " ms started after " + std::to_string(waited / 1000.0) +
              " s, not once it had starved 10 s and the request holding the lane ended");
}

// The tick between two requests above a starved one, which finds none of
// them in service, costs it nothing: a Normal lane beside Foreground
// requests of 4 s each, the next arriving as one ends, decodes again once it
// has starved 10 s and a step. A count begun again at each such tick never
// reached 10 s here, and the lane never decoded again.
void testBackToBackRequestsAboveStillPromoteAStarvedOne() {
  Starving s;
  s.submit(1, RequestPriority::Normal);
  s.runFor(1'000.0, [&] { return !s.progress(1).empty(); });
  uint64_t next = 10;
  const double from = s.submit(next, RequestPriority::Foreground, 40);
  const size_t decoded = s.progress(1).size();
  for (const double end = from + 30'000.0; s.h.now() < end && s.progress(1).size() == decoded;) {
    static_cast<void>(s.h.tick());
    if (s.h.events.usage.contains(next))
      s.submit(++next, RequestPriority::Foreground, 40);
    s.h.advanceTo(s.h.now() + 100.0);
  }
  require(s.progress(1).size() > decoded, "the Normal lane did not decode in 30 s beside back-to-back Foreground "
                                          "requests");
  // It decodes within 10 s, the tick after each request that ended and a
  // step.
  const double waited = s.progress(1)[decoded] - from;
  require(waited >= kStarvation && waited <= kStarvation + 100.0 * double(next - 10) + kStarvationStep && next > 11,
          "the Normal lane beside back-to-back Foreground requests decoded again after " +
              std::to_string(waited / 1000.0) + " s, not once it had starved 10 s and a step");
}

// While every lane is resident, a start that waits for a lane takes one from
// a resident below its own priority if there is one, whatever starts a
// promotion orders before it. Beside a Foreground lane and three Normal ones
// a Background start promoted to Foreground waits for a lane, with none below
// its own priority to take, and a Foreground start behind it takes a Normal
// lane in its first pass, its prompt of 40 tokens, which joins the promoted
// start's command, or of 540, too long to join it in the 512 rows G holds
// beside the Foreground decode before any command was timed. On rc/1.7.5
// only the first start that waited for a lane sought one, and the
// Foreground start waited for a lane to end. On 1.7.5 one of 600 tokens did:
// the promoted start led the plan, which left it waiting for scheduling.
void testAStartBehindAPromotedOneTakesALaneBelowIt() {
  for (const uint32_t prompt : {40u, 540u}) {
    Starving s;
    for (uint64_t id = 2; id <= 4; ++id)
      s.submit(id, RequestPriority::Normal);
    s.runFor(1'000.0, [&] { return !s.progress(2).empty() && !s.progress(3).empty() && !s.progress(4).empty(); });
    s.submit(1, RequestPriority::Foreground);
    s.runFor(1'000.0, [&] { return !s.progress(1).empty(); });
    s.submit(5, RequestPriority::Background);
    s.runFor(2 * kStarvation + kStarvationStep);
    require(s.progress(5).empty() && s.h.engine.resourceWaitSnapshot(s.h.now()).concurrency == 1 &&
                s.h.engine.snapshot().prioritySuspensions == 0,
            "the Background start promoted to Foreground did not wait for a lane");
    const double arrived = s.submit(6, RequestPriority::Foreground, 1'000'000, false, prompt);
    s.runFor(kStarvationStep, [&] { return !s.progress(6).empty(); });
    const std::vector<uint64_t> &suspended = s.h.model.suspendedIds;
    require(!s.progress(6).empty() && suspended.size() == 1 && suspended.front() != 1 && s.progress(5).empty(),
            "a Foreground start of " + std::to_string(prompt) +
                " tokens behind a promoted Background start waiting for a lane did not take a Normal lane at "
                "once: " +
                (s.progress(6).empty() ? "no progress in " + std::to_string(s.h.now() - arrived) + " ms"
                                       : std::to_string(suspended.size()) + " lanes suspended"));
  }
}

// A start refused memory holds back only the starts after it whose own
// priority is not above its own: a Background start promoted to Foreground
// beside a Foreground lane and refused memory leaves a Foreground start behind
// it to start at once. On rc/1.7.5 it held back every start after it, here for
// as long as it stood refused, its wait's limit restarting while the
// Foreground lane worked.
void testARefusedPromotedStartHoldsBackNoStartAboveIt() {
  Starving s;
  Executor &executor = s.h.model;
  executor.beginGrowthBlocked = [&] { return executor.lastBeginId == 2; };
  s.submit(1, RequestPriority::Foreground);
  s.runFor(1'000.0, [&] { return !s.progress(1).empty(); });
  s.submit(2, RequestPriority::Background);
  s.runFor(2 * kStarvation + kStarvationStep);
  require(s.progress(2).empty() && s.h.engine.resourceWaitSnapshot(s.h.now()).memory == 1,
          "the Background start promoted to Foreground was not refused memory");
  const double arrived = s.submit(3, RequestPriority::Foreground);
  s.runFor(1'000.0, [&] { return !s.progress(3).empty(); });
  require(!s.progress(3).empty() && s.progress(3).front() - arrived <= kStarvationStep && s.progress(2).empty(),
          "a Foreground start waited behind a promoted Background start refused memory: " +
              (s.progress(3).empty() ? std::string("no progress in 1 s")
                                     : "its first token after " + std::to_string(s.progress(3).front() - arrived) +
                                           " ms"));
}

// An unconstrained request's first token reaches the client when the prefill
// selects it, before the first decode cycle that commits it; that cycle's
// event leaves it out, and the usage counts what the client got, also when the
// request is cancelled before that cycle.
void testFirstTokenIsSentAtPrefill() {
  for (const bool cancel : {false, true}) {
    test::EngineHarness h({.pages = 8, .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
    Executor &executor = h.model;
    Events &events = h.events;
    engine::Engine &engine = h.engine;
    executor.firstTokens = true;
    executor.decodeFinishes = false;
    executor.decodeTokens = 4;
    executor.holdDecodeUntil = std::make_shared<std::atomic<bool>>(false);

    EngineRequest value = request(91, std::vector<uint32_t>(40, 91));
    value.maxNewTokens = 12;
    engine.submit(std::move(value));
    // The first cycle is held in flight: the client has the first token.
    double now = 1;
    tickUntil(h, now, [&] { return !events.outputs[91].empty() && engine.commandInFlight(); },
              "the first cycle did not start after the prompt");
    require(events.outputs[91] == std::vector<uint32_t>{42},
            "the first token did not reach the client before the first cycle");
    if (cancel)
      engine.cancel(91, 0.0);
    *executor.holdDecodeUntil = true;
    tickUntil(h, now, [&] { return idle(engine); }, "the request did not end");
    const uint32_t expected = cancel ? 1 : 12;
    require(events.completedCount == 1 && events.outputs[91].size() == expected &&
                events.usage[91] == std::pair<uint32_t, uint32_t>{40, expected},
            cancel ? "a cancelled request's usage left out the first token it was sent"
                   : "the stream and the usage disagree on the tokens sent");
  }
}

// A request suspended after its first token was sent and before its first
// decode cycle keeps that token pending: it resumes with its prompt alone, and
// the cycle that commits the token does not send it again. /status counts the
// token meanwhile.
void testFirstTokenSentBeforeASuspensionIsNotSentAgain() {
  test::EngineHarness h({.pages = 512});
  Executor &executor = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  executor.firstTokens = true;
  executor.decodeFinishes = false;
  executor.decodeTokens = 4;
  // A Normal start is refused memory while the Background lane is resident,
  // which suspends that lane for it.
  executor.beginGrowthBlocked = [&] {
    return executor.lastBeginId == 2 && executor.requests.at(1).resident;
  };

  const std::vector<uint32_t> prompt(40, 1);
  auto background = request(1, prompt);
  background.priority = RequestPriority::Background;
  background.maxNewTokens = 12;
  engine.submit(std::move(background));
  double now = 1;
  tickUntil(h, now, [&] { return events.outputs.contains(1); },
            "the first token was not sent at the prefill");
  auto normal = request(2, std::vector<uint32_t>(9, 2));
  normal.maxNewTokens = 4;
  engine.submit(std::move(normal));
  tickUntil(h, now, [&] { return !executor.requests.at(1).resident; },
            "the Background lane was not suspended");
  const EngineSnapshot suspended = engine.snapshot();
  require(events.outputs.at(1) == std::vector<uint32_t>{42} &&
              suspended.activeRequests.front().id == 1 &&
              suspended.activeRequests.front().generatedTokens == 1,
          "the suspended lane did not keep the first token it was sent");
  tickUntil(h, now, [&] { return idle(engine); }, "the requests did not end");
  require(executor.resumedPrompts == std::vector<std::vector<uint32_t>>{prompt} &&
              events.completedCount == 2 && events.failedCount == 0 &&
              events.outputs.at(1) == std::vector<uint32_t>(12, 42) &&
              events.usage.at(1) == std::pair<uint32_t, uint32_t>{40, 12},
          "the resumed lane replayed its first token or sent it again");
}

// A lane suspended in its decode takes new pages past the chain it restores
// when it resumes, which its replay writes in chunks that may end inside any
// of them: they all come cleared, so rows not yet written read zero whoever
// held them before.
void testResumedLaneClearsThePagesPastItsRestoredChain() {
  test::EngineHarness h({.pages = 512});
  test::TestKvStorage &storage = h.storage;
  engine::Cache &resources = h.cache;
  Executor &executor = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  executor.firstTokens = true;
  executor.decodeFinishes = false;
  executor.decodeTokens = 4;
  // Its decode captures no state (Model::capturesInDecode): the lane resumes
  // from its prompt's replay point, below the pages it decoded into.
  executor.decodeStateCaptures = false;
  executor.beginGrowthBlocked = [&] {
    return executor.lastBeginId == 2 && executor.requests.at(1).resident;
  };

  auto background = request(1, std::vector<uint32_t>(40, 1));
  background.priority = RequestPriority::Background;
  background.maxNewTokens = 80;
  engine.submit(std::move(background));
  double now = 1;
  tickUntil(h, now,
            [&] { return events.outputs.contains(1) && events.outputs.at(1).size() >= 41; },
            "the lane did not decode");
  auto normal = request(2, std::vector<uint32_t>(9, 2));
  normal.maxNewTokens = 4;
  engine.submit(std::move(normal));
  tickUntil(h, now, [&] { return !executor.requests.at(1).resident; },
            "the Background lane was not suspended");
  const size_t cleared = storage.cleared.size();
  tickUntil(h, now, [&] { return executor.requests.at(1).resident; },
            "the Background lane did not resume");
  const auto replayEnd = static_cast<uint32_t>(executor.resumedPrompts.at(0).size());
  const PageTableState table = resources.pageTable(1);
  const std::vector<uint32_t> pages(table.pages.begin(), table.pages.end());
  const uint32_t restored = executor.lastRestoredTokens / KvCache::pageTokens;
  require(replayEnd % KvCache::pageTokens && replayEnd / KvCache::pageTokens < pages.size() &&
              restored + 1 < pages.size() && restored <= replayEnd / KvCache::pageTokens,
          "fixture did not take pages past its restored chain");
  for (size_t page = restored; page < pages.size(); ++page)
    require(std::find(storage.cleared.begin() + cleared, storage.cleared.end(), pages[page]) !=
                storage.cleared.end(),
            "a page past the resumed lane's restored chain was not cleared");
  tickUntil(h, now, [&] { return idle(engine); }, "the requests did not end");
  require(events.completedCount == 2 && events.failedCount == 0,
          "the resumed lane did not complete");
}

// A lane suspended after it published a block past its latest state replays
// that block when it resumes and finds it cached: its own, not counted as KV
// another command computed.
void testReplayFindsItsOwnBlocks() {
  test::EngineHarness h({.pages = 512});
  Executor &executor = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  executor.firstTokens = true;
  executor.decodeFinishes = false;
  executor.decodeTokens = 4;
  // Its decode captures no state (Model::capturesInDecode), so its latest
  // state stays at its first block.
  executor.decodeStateCaptures = false;
  executor.beginGrowthBlocked = [&] {
    return executor.lastBeginId == 2 && executor.requests.at(1).resident;
  };

  const std::vector<uint32_t> prompt(40, 1);
  auto background = request(1, prompt);
  background.priority = RequestPriority::Background;
  background.maxNewTokens = 40;
  engine.submit(std::move(background));
  double now = 1;
  // Its KV reaches past the second block; its latest state is at the first.
  tickUntil(h, now,
            [&] { return events.outputs.contains(1) && events.outputs.at(1).size() >= 28; },
            "the lane did not decode past its second block");
  auto normal = request(2, std::vector<uint32_t>(9, 2));
  normal.maxNewTokens = 4;
  engine.submit(std::move(normal));
  tickUntil(h, now, [&] { return !executor.requests.at(1).resident; },
            "the Background lane was not suspended");
  tickUntil(h, now, [&] { return idle(engine); }, "the requests did not end");
  require(executor.lastRestoredTokens == KvCache::pageTokens &&
              executor.resumedPrompts.size() == 1 &&
              executor.resumedPrompts.front().size() > 2 * KvCache::pageTokens,
          "the lane did not replay its second block");
  require(events.completedCount == 2 && events.failedCount == 0 &&
              events.usage.at(1) == std::pair<uint32_t, uint32_t>{40, 40},
          "the resumed lane did not complete");
  require(events.deduplicatedTokens.at(1) == 0 && engine.snapshot().deduplicatedKvTokens == 0,
          "a replay counted the request's own block as another's");
}

// A lane suspended in its prefill resumes from a state another request
// cached past the blocks it published: it reads the KV of the blocks it
// restores there, which the other request computed, and counts it though it
// started cold.
void checkResumePastItsBlocks(uint32_t firstRows) {
  test::EngineHarness h({.pages = 1024, .shape = test::commandShape(firstRows)});
  Executor &executor = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  executor.beginGrowthBlocked = [&] {
    return executor.lastBeginId == 2 && executor.requests.at(1).resident;
  };

  std::vector<uint32_t> prompt(8000);
  std::iota(prompt.begin(), prompt.end(), 1);
  auto background = request(1, prompt);
  background.priority = RequestPriority::Background;
  engine.submit(std::move(background));
  double now = 1;
  tickUntil(h, now,
            [&] { return !engine.commandInFlight() && executor.prefillRows == firstRows; },
            "the lane did not prefill its first chunk");
  // A Normal request of the same prompt suspends the lane, which resumes
  // only once that request has computed the prompt and completed.
  executor.resumeDenied = true;
  engine.submit(request(2, prompt));
  tickUntil(h, now, [&] { return events.usage.contains(2); },
            "the Normal request did not complete");
  executor.resumeDenied = false;
  tickUntil(h, now, [&] { return idle(engine); }, "the lane did not complete");
  const uint32_t replayPoint = (8000 - 1) / KvCache::pageTokens * KvCache::pageTokens;
  require(executor.suspensions == 1 && executor.resumptions == 1 &&
              executor.lastRestoredTokens == replayPoint &&
              events.starts == std::vector<uint32_t>{0, 0} && events.completedCount == 2 &&
              events.failedCount == 0,
          "the lane did not resume from the Normal request's replay point");
  // The Normal request read only whole pages of the first chunk. The lane read the blocks
  // the Normal request computed past it: those it restored, and the last
  // one, which it computed and then found cached.
  const uint32_t published = firstRows / KvCache::pageTokens * KvCache::pageTokens;
  require(events.deduplicatedTokens.at(2) == published &&
              events.deduplicatedTokens.at(1) == prompt.size() - published &&
              engine.snapshot().deduplicatedKvTokens == prompt.size(),
          "a resume did not count the blocks another request computed");
}

void testResumePastItsBlocksCountsAnotherRequestsKv() {
  checkResumePastItsBlocks(2048);
  checkResumePastItsBlocks(2040);
}

void testPrefillCanCompleteTheRequest() {
  for (bool stop : {false, true}) {
    test::EngineHarness h({.pages = 8, .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
    Executor &executor = h.model;
    Events &events = h.events;
    engine::Engine &engine = h.engine;
    executor.prefillAnchor = stop;

    EngineRequest value = request(90, std::vector<uint32_t>(40, 90));
    value.maxNewTokens = stop ? 8 : 1;
    engine.submit(std::move(value));
    h.runUntilIdle();
    require(events.completedCount == 1 && events.emitted == 1 &&
                events.failedCount == 0,
            "request finished by prefill did not complete cleanly");
    require(engine.snapshot().scheduler.decodeBatchesByWidth[0] == 0,
            "request finished by prefill was decoded");
  }
}

void testOutOfVocabularyOutputFailsLaneOnly() {
  test::EngineHarness h({.pages = 64, .engine = {.vocabularySize = 1000}});
  Executor &model = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  // The sampling kernels leave 0xffffffff when a logit row is entirely
  // non-finite; the engine must fail that lane before the sentinel reaches
  // the token history while the peer request completes normally.
  model.poisonRequest = 1;
  model.poisonToken = 0xFFFFFFFFU;
  engine.submit(request(1, {7, 7, 7}));
  engine.submit(request(2, {7, 7, 7}));
  h.runUntilIdle();
  require(events.failedCount == 1,
          "out-of-vocabulary model output did not fail the lane");
  require(events.failures.size() == 1 &&
              events.failures[0] == "model_result_invalid",
          "out-of-vocabulary failure carried the wrong code");
  require(events.completedCount == 1,
          "poisoned lane took down the rest of the batch");
  require(events.outputs[1].empty() &&
              events.outputs[2] == std::vector<uint32_t>{42},
          "out-of-vocabulary token reached the event sink");
  require(events.usage.count(2) == 1,
          "clean peer request did not complete");
}

// A damaged state is one way to a result that is not finite: a request whose
// first step from the state it restored is not finite takes the state out of
// the cache, and the next request with the prompt computes it again. The KV
// blocks below it and what the step published before stay.
void testNonFiniteFirstStepAfterARestoreInvalidatesTheState() {
  test::EngineHarness h({.pages = 32});
  engine::Cache &cache = h.cache;
  Executor &model = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  std::vector<uint32_t> prompt(129);
  std::iota(prompt.begin(), prompt.end(), 1u);

  // A first turn publishes the state at the prompt's second page.
  engine.submit(request(1, std::vector<uint32_t>(prompt.begin(), prompt.begin() + 65)));
  h.runUntilIdle();
  model.nonFinitePrefills = {2};
  engine.submit(request(2, prompt));
  h.runUntilIdle();
  require(events.starts == std::vector<uint32_t>{0, 64} &&
              events.failures == std::vector<std::string>{"model_result_invalid"},
          "the request did not resume from the state and fail its first step");
  const CacheLookup lookup = cache.lookup(prompt, {});
  require(lookup.kvBoundary == 64 && !lookup.state &&
              cache.snapshot().stateCache.invalidations == 1,
          "the state the failed step computed from stayed, or the blocks below it went");

  model.nonFinitePrefills.clear();
  engine.submit(request(3, prompt));
  h.runUntilIdle();
  require(events.starts.back() == 0 && events.completedCount == 2,
          "the next request resumed from the state a failed step computed from");
}

// A step from the restored state that was finite proves it: a later step
// that is not finite leaves it, and the next request resumes from it.
void testNonFiniteLaterStepKeepsTheRestoredState() {
  test::EngineHarness h({.pages = 32, .engine = {.vocabularySize = 1000}});
  engine::Cache &cache = h.cache;
  Executor &model = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  std::vector<uint32_t> prompt(129);
  std::iota(prompt.begin(), prompt.end(), 1u);

  engine.submit(request(1, std::vector<uint32_t>(prompt.begin(), prompt.begin() + 65)));
  h.runUntilIdle();
  // Its prompt's steps from the state succeed; its first decode fails.
  model.poisonRequest = 2;
  model.poisonToken = 0xFFFFFFFFU;
  engine.submit(request(2, prompt));
  h.runUntilIdle();
  require(events.starts == std::vector<uint32_t>{0, 64} &&
              events.failures == std::vector<std::string>{"model_result_invalid"},
          "the request did not resume from the state and fail in its decode");
  require(cache.lookup(prompt, {}).resumeBoundary() == 128 &&
              cache.snapshot().stateCache.invalidations == 0,
          "a failure after a finite step from the state took a state out of the cache");
}

// A result that is not finite can drain after a cancellation has already
// ended its request: the cancellation stands as the end, and the state the
// failed step computed from goes all the same.
void testNonFiniteStepAfterCancellationInvalidatesTheState() {
  test::EngineHarness h({.pages = 32});
  engine::Cache &cache = h.cache;
  Executor &model = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  std::vector<uint32_t> prompt(129);
  std::iota(prompt.begin(), prompt.end(), 1u);

  engine.submit(request(1, std::vector<uint32_t>(prompt.begin(), prompt.begin() + 65)));
  h.runUntilIdle();
  model.nonFinitePrefills = {2};
  model.holdPrefillUntil = std::make_shared<std::atomic<bool>>(false);
  engine.submit(request(2, prompt));
  for (double now = 1; now < 100 && !engine.commandInFlight(); ++now)
    static_cast<void>(tickAt(h, now));
  require(engine.commandInFlight(), "the resumed request did not launch its held prefill");
  engine.cancel(2, 0.0);
  *model.holdPrefillUntil = true;
  h.runUntilIdle();
  require(engine.snapshot().cancelled == 1 && events.failedCount == 0,
          "the cancellation did not stand as the request's end");
  require(!cache.lookup(prompt, {}).state && cache.snapshot().stateCache.invalidations == 1,
          "a cancelled request's step that was not finite left the state it computed from");
}

// The engine refuses a config the bootstrap has not completed (no context
// window, vocabulary or governor) or whose decode share is negative or not finite.
void testInvalidConfigIsRefused() {
  test::TestKvStorage storage(1024, 4096, 4);
  KvPool pool(storage, 0);
  engine::Cache resources(pool, nullptr, nullptr);
  Executor executor(1);
  Events events;
  const auto refused = [&](const auto &change, std::string_view error) {
    EngineConfig config = test::engineConfig();
    change(config);
    rejects([&] { engine::Engine(config, resources, executor, events); }, error,
            "an invalid engine config was accepted");
  };
  refused([](EngineConfig &config) { config.maxContext = 0; },
          "context and vocabulary sizes must be positive");
  refused([](EngineConfig &config) { config.vocabularySize = 0; },
          "context and vocabulary sizes must be positive");
  refused([](EngineConfig &config) { config.governor = nullptr; }, "the engine needs its memory governor");
  refused([](EngineConfig &config) { config.spill.capable = true; },
          "a target that can spill needs its page and slot sizes");
  for (const double share : {-0.5, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    refused([share](EngineConfig &config) { config.scheduling.decodeShare = share; },
            "decode share must be nonnegative and finite");
}

void testSpeculativeCountsStayWithEachConcurrentRequest() {
  test::EngineHarness h({.pages = 128});
  Executor &executor = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  executor.decodeFinishes = false;
  executor.speculativeCounts = {{1, {7, 2}}, {2, {7, 6}}};
  auto prose = request(1, std::vector<uint32_t>(65, 11));
  prose.maxNewTokens = 6;
  auto arithmetic = request(2, std::vector<uint32_t>(65, 12));
  arithmetic.maxNewTokens = 21;
  engine.submit(std::move(prose));
  engine.submit(std::move(arithmetic));
  h.runUntilIdle();
  require(events.speculativeCounts.at(1) == SpeculativeCounts{14, 4, 2} &&
              events.speculativeCounts.at(2) == SpeculativeCounts{21, 18, 3} &&
              events.draftedTokens == 14 + 21 &&
              events.acceptedDraftTokens == 4 + 18 &&
              events.outputs.at(1).size() == 6 && events.outputs.at(2).size() == 21,
          "concurrent requests mixed or dropped their speculative counts");
  auto score = request(3, std::vector<uint32_t>(65, 13));
  score.maxNewTokens = 0;
  score.scoreTokens = {1, 2};
  engine.submit(std::move(score));
  h.runUntilIdle();
  require(events.speculativeCounts.at(3) == SpeculativeCounts{},
          "score-only request inherited speculative generation activity");
}

void testImpossibleSpeculativeCountsFailOnlyTheirOwnLane() {
  test::EngineHarness h({.pages = 128});
  Executor &executor = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  executor.speculativeCounts = {{1, {7, 9}}, {2, {7, 1}}};
  engine.submit(request(1, std::vector<uint32_t>(65, 11)));
  auto healthy = request(2, std::vector<uint32_t>(65, 12));
  healthy.maxNewTokens = 2;
  engine.submit(std::move(healthy));
  h.runUntilIdle();
  require(events.failedCount == 1 && events.completedCount == 1 &&
              !events.speculativeCounts.contains(1) &&
              events.speculativeCounts.at(2) == SpeculativeCounts{7, 1, 1},
          "invalid speculative counts poisoned another request's completion");
}

// A client stop finishes a request that has output as Stop, counted
// completed; one that has generated nothing yet is cancelled; a repeated or
// unknown id is ignored.
void testStopFinishesARequestAsStopped() {
  test::EngineHarness h;
  h.model.decodeFinishes = false;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  EngineRequest generating = h.request(1, std::vector<uint32_t>(40, 3));
  generating.maxNewTokens = 64;
  engine.submit(generating);
  h.runUntil([&] { return !events.outputs[1].empty(); }, "the request produced no output", 1000);

  engine.stop(1);
  engine.submit(h.request(2, std::vector<uint32_t>(40, 5)));
  engine.stop(2);
  h.runUntilIdle(1000);

  require(events.reasons.at(1) == EngineFinishReason::Stop &&
              events.usage.at(1).second < generating.maxNewTokens,
          "a stopped request did not finish early as Stop");
  require(events.reasons.at(2) == EngineFinishReason::Cancelled,
          "a request stopped before any output was not cancelled");
  const EngineSnapshot counts = engine.snapshot();
  require(counts.completed == 1 && counts.cancelled == 1 && counts.failed == 0,
          "a stopped request was not counted completed");

  engine.stop(1);
  engine.stop(999);

  const EngineSnapshot after = engine.snapshot();
  require(events.completedCount == 2 && events.failedCount == 0 && after.completed == 1 &&
              after.cancelled == 1 && after.failed == 0,
          "a stop of a finished or unknown id was not ignored");
}

// A stop of a lane inside the in-flight command waits for the command to
// drain, then finishes as Stop without emitting that command's output.
void testStopInFlightFinishesAfterTheCommand() {
  test::EngineHarness h;
  h.model.decodeFinishes = false;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  EngineRequest generating = h.request(1, std::vector<uint32_t>(40, 3));
  generating.maxNewTokens = 64;
  engine.submit(generating);
  h.runUntil([&] { return !events.outputs[1].empty(); }, "the request produced no output", 1000);
  h.model.holdDecodeUntil = std::make_shared<std::atomic<bool>>(false);
  h.runUntil([&] { return engine.commandInFlight(); }, "the request did not launch a held decode", 1000);
  const size_t emittedBefore = events.outputs.at(1).size();

  engine.stop(1);
  static_cast<void>(h.tick());
  require(engine.commandInFlight() && events.completedCount == 0,
          "an in-flight stop finished before its command drained");
  *h.model.holdDecodeUntil = true;
  h.runUntilIdle(1000);

  const EngineSnapshot counts = engine.snapshot();
  require(events.reasons.at(1) == EngineFinishReason::Stop && counts.completed == 1 &&
              counts.cancelled == 0 && events.outputs.at(1).size() == emittedBefore,
          "an in-flight stop did not finish as Stop after its command");
}

} // namespace

std::span<const test::TestCase> requestsTests() {
  static constexpr test::TestCase kTests[] = {
      {"testAnImageWaitsForPixelsBeforePreempting", testAnImageWaitsForPixelsBeforePreempting},
      {"testWaitingForPixelsEndsTheLaneRetry", testWaitingForPixelsEndsTheLaneRetry},
      {"testSpeculativeCountsStayWithEachConcurrentRequest", testSpeculativeCountsStayWithEachConcurrentRequest},
      {"testImpossibleSpeculativeCountsFailOnlyTheirOwnLane", testImpossibleSpeculativeCountsFailOnlyTheirOwnLane},
      {"testUnusableThinkingBudgetIsRefused", testUnusableThinkingBudgetIsRefused},
      {"testConcurrentColdPrefixesComputeOnce", testConcurrentColdPrefixesComputeOnce},
      {"testColdRequestReportsTheBlocksItReadFromTheCache", testColdRequestReportsTheBlocksItReadFromTheCache},
      {"testBlocksFoundCachedAfterTheLastCommandAreNotReported",
       testBlocksFoundCachedAfterTheLastCommandAreNotReported},
      {"testInitialMaskDefersCountingSwappedPagesUntilDecode",
       testInitialMaskDefersCountingSwappedPagesUntilDecode},
      {"testCacheSaltsShareNothing", testCacheSaltsShareNothing},
      {"testSharedPrefillRebuildsTheMissingJunctionOnce", testSharedPrefillRebuildsTheMissingJunctionOnce},
      {"testSharedPrefillReleasesDifferentJunctionsIndependently",
       testSharedPrefillReleasesDifferentJunctionsIndependently},
      {"testSharedPrefillEvictedPublicationFallsBack", testSharedPrefillEvictedPublicationFallsBack},
      {"testSharedPrefillProducerFailureReleasesWaiters", testSharedPrefillProducerFailureReleasesWaiters},
      {"testSharedPrefillWaiterChangesProducer", testSharedPrefillWaiterChangesProducer},
      {"testSharedPrefillWaiterCancellationAndDeadline", testSharedPrefillWaiterCancellationAndDeadline},
      {"testSharedPrefillFailedPublicationFallsBack", testSharedPrefillFailedPublicationFallsBack},
      {"testSharedPrefillDoesNotBlockUnrelatedWork", testSharedPrefillDoesNotBlockUnrelatedWork},
      {"testSharedPrefillHonorsPriorityAndLateArrival", testSharedPrefillHonorsPriorityAndLateArrival},
      {"testLateSharedPrefixBeforeFirstCheckpoint", testLateSharedPrefixBeforeFirstCheckpoint},
      {"testLateSharedPrefillExtendsTheProducerPlan", testLateSharedPrefillExtendsTheProducerPlan},
      {"testLateSiblingBoundaryNeedsAWholeDraftWindow", testLateSiblingBoundaryNeedsAWholeDraftWindow},
      {"testLateSiblingJunctionAtOrPastAPlannedCheckpoint", testLateSiblingJunctionAtOrPastAPlannedCheckpoint},
      {"testSharedJunctionAtACheckpointIsReusable", testSharedJunctionAtACheckpointIsReusable},
      {"testSharedPrefillCapacityFailureDoesNotDeadlock", testSharedPrefillCapacityFailureDoesNotDeadlock},
      {"testSiblingFailedInTheAdmissionPassGetsNoJunction", testSiblingFailedInTheAdmissionPassGetsNoJunction},
      {"testInvalidConfigIsRefused", testInvalidConfigIsRefused},
      {"testColdPublishesReplayStateAndRebuildsALostOne", testColdPublishesReplayStateAndRebuildsALostOne},
      {"testConcurrentDuplicateStateIsCapturedOnce", testConcurrentDuplicateStateIsCapturedOnce},
      {"testReplayStateEndsBeforeTheGenerationPrompt", testReplayStateEndsBeforeTheGenerationPrompt},
      {"testFollowUpResumesBeforeTheGenerationPrompt", testFollowUpResumesBeforeTheGenerationPrompt},
      {"testReplyStateResumesTheNextTurn", testReplyStateResumesTheNextTurn},
      {"testReplyStatesFollowSpeculativeCycles", testReplyStatesFollowSpeculativeCycles},
      {"testLengthReplyStatesResumeWhereTheReplyIsLeft", testLengthReplyStatesResumeWhereTheReplyIsLeft},
      {"testAReplyKeepsATailOfItsStatesOfNoBytes", testAReplyKeepsATailOfItsStatesOfNoBytes},
      {"testReuseDivergenceIsLogged", testReuseDivergenceIsLogged},
      {"testPreemptedReplyKeepsItsDeepestState", testPreemptedReplyKeepsItsDeepestState},
      {"testPreemptedReplyCheckpointIsDropped", testPreemptedReplyCheckpointIsDropped},
      {"testALongPreemptedReplyKeepsItsNewestState", testALongPreemptedReplyKeepsItsNewestState},
      {"testRunningReplyCheckpointIsDropped", testRunningReplyCheckpointIsDropped},
      {"testEndedReplyKeepsItsLastCheckpoint", testEndedReplyKeepsItsLastCheckpoint},
      {"testASecondConversationResumesAtASharedHead", testASecondConversationResumesAtASharedHead},
      {"testASecondConversationResumesAtAShortHeadWhateverTheFirstMessage",
       testASecondConversationResumesAtAShortHeadWhateverTheFirstMessage},
      {"testAConversationWhoseHeadEndsDifferentlyResumesBelowIt",
       testAConversationWhoseHeadEndsDifferentlyResumesBelowIt},
      {"testANewSessionInAnotherDirectoryResumesBelowItsHead", testANewSessionInAnotherDirectoryResumesBelowItsHead},
      {"testACommandCapturesTheCheckpointBeforeTheHead", testACommandCapturesTheCheckpointBeforeTheHead},
      {"testConversationsAfterRepliesResumeAtTheHeadOrBelowIt", testConversationsAfterRepliesResumeAtTheHeadOrBelowIt},
      {"testReplyCheckpointsAreNotWrittenAtTheWall", testReplyCheckpointsAreNotWrittenAtTheWall},
      {"testCompletedReplyStateIsDroppedAtTheWall", testCompletedReplyStateIsDroppedAtTheWall},
      {"testRepliesAreKeptOnceAConversationRendersThemBack", testRepliesAreKeptOnceAConversationRendersThemBack},
      {"testALongReplyKeepsItsEndStateAtTheWall", testALongReplyKeepsItsEndStateAtTheWall},
      {"testALoneLaneWhoseCheckpointIsTheOnlyRoomDecodesOn", testALoneLaneWhoseCheckpointIsTheOnlyRoomDecodesOn},
      {"testAFirstReplyCapturesAtTheWall", testAFirstReplyCapturesAtTheWall},
      {"testARefusedCaptureClaimsAgainAtTheNextPage", testARefusedCaptureClaimsAgainAtTheNextPage},
      {"testACapturesCountAtTheWallIsWhatItsTakesFree", testACapturesCountAtTheWallIsWhatItsTakesFree},
      {"testTwoRepliesAtTheWallKeepEachOthersStates", testTwoRepliesAtTheWallKeepEachOthersStates},
      {"testABlockSharedWithThePromptShowsNoReplyRenderedBack", testABlockSharedWithThePromptShowsNoReplyRenderedBack},
      {"testAReplyWithNoStateShowsItsConversationRendersRepliesBack",
       testAReplyWithNoStateShowsItsConversationRendersRepliesBack},
      {"testClientsThatRenderRepliesBackAndOthersAreJudgedApart",
       testClientsThatRenderRepliesBackAndOthersAreJudgedApart},
      {"testARepeatedTurnResumesAtItsReplayPointAtTheWall", testARepeatedTurnResumesAtItsReplayPointAtTheWall},
      {"testAReplysLastStateIsOrdinaryOnlyPastTheBlockItSharesWithItsPrompt",
       testAReplysLastStateIsOrdinaryOnlyPastTheBlockItSharesWithItsPrompt},
      {"testARepeatedTurnAfterAShortReplyResumesAtItsReplayPoint",
       testARepeatedTurnAfterAShortReplyResumesAtItsReplayPoint},
      {"testALongReplyRenderedOtherwiseLeavesItsReplayPoint", testALongReplyRenderedOtherwiseLeavesItsReplayPoint},
      {"testALongRepliesLastStateOnTheSharedBlockIsNoOrdinaryState",
       testALongRepliesLastStateOnTheSharedBlockIsNoOrdinaryState},
      {"testReplyCaptureReusesACheckpointAsItIs", testReplyCaptureReusesACheckpointAsItIs},
      {"testRetryLeavesAnOpportunisticReplyOpportunistic", testRetryLeavesAnOpportunisticReplyOpportunistic},
      {"testEndedReplyCheckpointIsDroppedAtTheWall", testEndedReplyCheckpointIsDroppedAtTheWall},
      {"testPrefillCheckpointIsWrittenAtTheWall", testPrefillCheckpointIsWrittenAtTheWall},
      {"testRetryPublishesNoStateInsideTheGenerationPrompt", testRetryPublishesNoStateInsideTheGenerationPrompt},
      {"testSharedJunctionEndsBeforeTheGenerationPrompt", testSharedJunctionEndsBeforeTheGenerationPrompt},
      {"testImageSpansKeyPrefixIdentity", testImageSpansKeyPrefixIdentity},
      {"testTheEngineAsksForTheImagePixelsItsStartNeeds", testTheEngineAsksForTheImagePixelsItsStartNeeds},
      {"testPixelStagingBoundsPendingStarts", testPixelStagingBoundsPendingStarts},
      {"testVideoTowerStagesAWholeVideo", testVideoTowerStagesAWholeVideo},
      {"testAskedPixelsTakeTheirImagesPlaces", testAskedPixelsTakeTheirImagesPlaces},
      {"testACutCaptureLeavesAnOmittedImageItsPixelsToAskFor", testACutCaptureLeavesAnOmittedImageItsPixelsToAskFor},
      {"testAWaiterWithoutAnImagesPixelsStartsFromTheSharedPrefix",
       testAWaiterWithoutAnImagesPixelsStartsFromTheSharedPrefix},
      {"testSharedPrefillBoundaryStopsAtTheFirstDifferentImage",
       testSharedPrefillBoundaryStopsAtTheFirstDifferentImage},
      {"testOneRequestPublishesJunctionAndLatestReplayState", testOneRequestPublishesJunctionAndLatestReplayState},
      {"testLazyJunctionNeedsADraftWindowOfGain", testLazyJunctionNeedsADraftWindowOfGain},
      {"testLatestReplayDenialRecyclesOlderStateNotTheJunction",
       testLatestReplayDenialRecyclesOlderStateNotTheJunction},
      {"testCancellationAfterJunctionDiscardsLaterState", testCancellationAfterJunctionDiscardsLaterState},
      {"testSharedJunctionPublishesFromCachedKv", testSharedJunctionPublishesFromCachedKv},
      {"testConstrainedLaneSharesDecodeCommand", testConstrainedLaneSharesDecodeCommand},
      {"testConstraintMaskWaitHonorsCancelAndDeadline", testConstraintMaskWaitHonorsCancelAndDeadline},
      {"testUnansweredVerifyMaskFailsOnlyItsRequest", testUnansweredVerifyMaskFailsOnlyItsRequest},
      {"testUnansweredInitialMaskFails", testUnansweredInitialMaskFails},
      {"testDecodeCycleCoversHostWork", testDecodeCycleCoversHostWork},
      {"testConstrainedPrefillRequestsMaskWithoutDecodeSlot", testConstrainedPrefillRequestsMaskWithoutDecodeSlot},
      {"testDecodeNearContextCeilingCoversVerifyRows", testDecodeNearContextCeilingCoversVerifyRows},
      {"testExpiredMaskWaitFinalizesWhileAnotherCommandRuns", testExpiredMaskWaitFinalizesWhileAnotherCommandRuns},
      {"testOrdinaryInFlightDeadlineDrainsWithoutPublishingOrOutput",
       testOrdinaryInFlightDeadlineDrainsWithoutPublishingOrOutput},
      {"testStalledSuspensionFailsWithCapacity", testStalledSuspensionFailsWithCapacity},
      {"testTerminalAnchorWithoutKvIsNotCached", testTerminalAnchorWithoutKvIsNotCached},
      {"testPrefillCanCompleteTheRequest", testPrefillCanCompleteTheRequest},
      {"testFirstTokenIsSentAtPrefill", testFirstTokenIsSentAtPrefill},
      {"testNormalStarvationUnderForegroundIsBounded", testNormalStarvationUnderForegroundIsBounded},
      {"testAProgressingRequestIsNotPromoted", testAProgressingRequestIsNotPromoted},
      {"testAStarvedBackgroundRequestIsPromoted", testAStarvedBackgroundRequestIsPromoted},
      {"testAStarvedRequestYieldsItsLaneAsItsOwnPriority", testAStarvedRequestYieldsItsLaneAsItsOwnPriority},
      {"testAWaitAmongEqualsIsNotStarvation", testAWaitAmongEqualsIsNotStarvation},
      {"testAStarvedRequestCountsTheMaskWaitsAboveIt", testAStarvedRequestCountsTheMaskWaitsAboveIt},
      {"testBackToBackRequestsAboveStillPromoteAStarvedOne", testBackToBackRequestsAboveStillPromoteAStarvedOne},
      {"testAStartBehindAPromotedOneTakesALaneBelowIt", testAStartBehindAPromotedOneTakesALaneBelowIt},
      {"testARefusedPromotedStartHoldsBackNoStartAboveIt", testARefusedPromotedStartHoldsBackNoStartAboveIt},
      {"testFirstTokenSentBeforeASuspensionIsNotSentAgain", testFirstTokenSentBeforeASuspensionIsNotSentAgain},
      {"testResumedLaneClearsThePagesPastItsRestoredChain", testResumedLaneClearsThePagesPastItsRestoredChain},
      {"testReplayFindsItsOwnBlocks", testReplayFindsItsOwnBlocks},
      {"testResumePastItsBlocksCountsAnotherRequestsKv", testResumePastItsBlocksCountsAnotherRequestsKv},
      {"testOutOfVocabularyOutputFailsLaneOnly", testOutOfVocabularyOutputFailsLaneOnly},
      {"testNonFiniteFirstStepAfterARestoreInvalidatesTheState",
       testNonFiniteFirstStepAfterARestoreInvalidatesTheState},
      {"testNonFiniteLaterStepKeepsTheRestoredState", testNonFiniteLaterStepKeepsTheRestoredState},
      {"testNonFiniteStepAfterCancellationInvalidatesTheState", testNonFiniteStepAfterCancellationInvalidatesTheState},
      {"testStopFinishesARequestAsStopped", testStopFinishesARequestAsStopped},
      {"testStopInFlightFinishesAfterTheCommand", testStopInFlightFinishesAfterTheCommand},
  };
  return kTests;
}
