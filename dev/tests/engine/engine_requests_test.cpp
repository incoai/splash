#include "EngineHarness.hpp"
#include "EngineTestSupport.hpp"
#include "TestCache.hpp"
#include "TestChecks.hpp"
#include "TestEngine.hpp"
#include "TestExecutor.hpp"
#include "TestKvPool.hpp"
#include "TestRegistry.hpp"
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
using namespace splash::test;

namespace {

constexpr std::string_view testArea = "requests";

TEST(ConcurrentColdPrefixesComputeOnce) {
  test::EngineHarness h({.pages = 64});
  auto [cache, model, events, engine] = h.parts();
  for (uint32_t id = 1; id <= 4; ++id) {
    std::vector<uint32_t> prompt(193, 7);
    std::fill(prompt.begin() + 160, prompt.end(), id + 10);
    engine.submit(request(id, prompt));
  }
  static_cast<void>(h.tickAt(0));
  require(model.requests.size() == 1, "shared cold prefix allocated redundant lanes");
  h.runUntilIdle();
  require(model.prefillRows == 160 + 4 * 33 && model.restored == 3 * 160,
          "concurrent cold requests recomputed their shared prefix");
  require(events.completedCount == 4 && events.failedCount == 0 && events.emitted == 4,
          "shared prefill lost independent completions");
}

// A cold request reports the tokens of the cached blocks its later commands read, though it restored nothing.
TEST(ColdRequestReportsTheBlocksItReadFromTheCache) {
  test::EngineHarness h({.pages = 64});
  auto [cache, model, events, engine] = h.parts();
  std::vector<uint32_t> first = test::tokensFrom(1, 100);
  h.serve(request(1, first));
  // Two full blocks in common and no state where the prompts part.
  std::vector<uint32_t> second = first;
  std::fill(second.begin() + 2 * KvCache::pageTokens + 5, second.end(), 7);
  require(cache.lookup(second, {}).kvBoundary == 2 * KvCache::pageTokens &&
              cache.lookup(second, {}).resumeBoundary() == 0,
          "fixture did not share KV without a state");
  h.serve(request(2, second));
  require(events.starts == std::vector<uint32_t>{0, 0} && events.completedCount == 2,
          "the second request did not start cold");
  require(events.deduplicatedTokens.at(1) == 0 && events.deduplicatedTokens.at(2) == 2 * KvCache::pageTokens &&
              engine.snapshot().deduplicatedKvTokens == 2 * KvCache::pageTokens,
          "a cold request did not report the cached blocks it read");
}

// The initial mask can itself end a request: it selects from the saved prompt row and reads no page swapped since.
TEST(InitialMaskDefersCountingSwappedPagesUntilDecode) {
  test::EngineHarness h({.pages = 64});
  std::vector<uint32_t> prompt(100, 7);
  h.serve(request(1, prompt));
  auto next = constrainedRequest(2);
  std::fill(prompt.begin() + 69, prompt.end(), 9);
  next.prompt = prompt;
  h.engine.submit(std::move(next));
  h.runUntil("missing initial mask", [&] { return h.events.maskRequests.size() == 1; });
  const std::array<uint32_t, 1> mask{1};
  h.engine.provideMask(2, mask, {});
  require(h.tick() && h.engine.commandInFlight() && !h.engine.snapshot().deduplicatedKvTokens,
          "initial selection counted pages before reading them");
  h.runUntil("missing verify mask", [&] { return h.events.maskRequests.size() == 2; });
  h.engine.provideMask(2, mask, {});
  h.runUntilIdle();
  require(h.events.deduplicatedTokens.at(2) == 2 * KvCache::pageTokens &&
              h.engine.snapshot().deduplicatedKvTokens == 2 * KvCache::pageTokens,
          "the first forward did not count the swapped pages exactly once");
}

// Requests of different cache salts neither wait for, restore nor read each other's prefixes.
TEST(CacheSaltsShareNothing) {
  test::EngineHarness h({.pages = 64});
  auto [cache, model, events, engine] = h.parts();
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
  static_cast<void>(h.tickAt(0));
  require(model.requests.size() == 4, "requests of different salts waited for another's prefix");
  h.runUntilIdle();
  require(model.prefillRows == 4 * 193 && model.restored == 0 && events.completedCount == 4,
          "concurrent requests of different salts shared a prefix");
  const uint32_t computed = model.prefillRows;
  std::vector<uint32_t> prompt(193, 7);
  std::fill(prompt.begin() + 160, prompt.end(), 30);
  h.serve(salted(5, prompt, 99));
  require(events.starts.back() == 0 && events.deduplicatedTokens.at(5) == 0 && model.prefillRows - computed == 193,
          "a request read another salt's cached blocks");
  h.serve(salted(6, prompt, 99));
  require(events.starts.back() > 0, "a request missed its own salt's cached prefix");
}

// A request whose last command fills blocks found cached never reads their pages, so it reports none of them.
TEST(BlocksFoundCachedAfterTheLastCommandAreNotReported) {
  test::EngineHarness h({.pages = 64});
  auto [cache, model, events, engine] = h.parts();
  std::vector<uint32_t> first = test::tokensFrom(1, 100);
  h.serve(request(1, first));
  // The generation prompt starts in the first block, so the second request has no state boundary, and its prompt's
  // command, its last, selects its only token.
  const std::vector<uint32_t> second(first.begin(), first.begin() + 70);
  EngineRequest last = request(2, second);
  last.generationPromptTokens = 40;
  require(cache.lookup(second, {}).kvBoundary == 2 * KvCache::pageTokens &&
              cache.lookup(second, {}).resumeBoundary() == 0,
          "fixture did not share KV without a state");
  model.prefillAnchor = true;
  h.serve(std::move(last));
  require(events.starts == std::vector<uint32_t>{0, 0} && events.completedCount == 2 &&
              model.prefillChunks.at(2) == 1 && events.outputs.at(2) == std::vector<uint32_t>{42},
          "the second request did not end with the command of its prompt");
  require(events.deduplicatedTokens.at(2) == 0 && engine.snapshot().deduplicatedKvTokens == 0,
          "a request reported cached blocks no command of it read");
}

// A thinking budget the target could not end is refused, as the protocol does: one without end tokens, and one with an
// end token before the last that would end thinking itself.
TEST(UnusableThinkingBudgetIsRefused) {
  test::EngineHarness h({.pages = 16, .lanes = 1});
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

TEST(SharedPrefillRebuildsTheMissingJunctionOnce) {
  test::EngineHarness h({.pages = 512});
  auto [cache, model, events, engine] = h.parts();
  h.serve(request(1, std::vector<uint32_t>(6530, 7)));
  std::vector<uint32_t> branch(6575, 7);
  std::fill(branch.begin() + 6517, branch.end(), 8);
  {
    // The prompt kept its last checkpoint, at 4096; the branch point has KV and no state.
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
  require(model.prefillRows - before == (6496 - 4096) + 4 * (6575 - 6496) && model.restored == 4096 + 3 * 6496 &&
              events.completedCount == 5,
          "concurrent internal branches each rebuilt the missing GDN state");
}

TEST(SharedPrefillReleasesDifferentJunctionsIndependently) {
  test::EngineHarness h({.pages = 64});
  auto [cache, model, events, engine] = h.parts();
  engine.submit(request(1, std::vector<uint32_t>(193, 7)));
  for (uint32_t id = 2; id <= 3; ++id) {
    std::vector<uint32_t> branch(193, 7);
    std::fill(branch.begin() + (id == 2 ? 96 : 160), branch.end(), id + 10);
    engine.submit(request(id, branch));
  }
  static_cast<void>(h.tickAt(0));
  static_cast<void>(h.tickAt(1));
  static_cast<void>(h.tickAt(2));
  require(model.requests.size() == 2 && events.startIds.back() == 2,
          "a ready junction waited for the producer's longer shared prefix");
  h.runUntilIdle();
  require(model.prefillRows == 193 + 97 + 33 && events.completedCount == 3,
          "different shared boundaries were not restored independently");
}

TEST(SharedPrefillEvictedPublicationFallsBack) {
  test::EngineHarness h({.pages = 64});
  auto [cache, model, events, engine] = h.parts();
  engine.submit(request(1, std::vector<uint32_t>(193, 7)));
  engine.submit(request(2, std::vector<uint32_t>(193, 7)));
  static_cast<void>(h.tickAt(0));
  static_cast<void>(h.tickAt(1));
  // The producer's replay point is in use, so pressure takes it, not an ordinary publication.
  while (test::releaseStep(cache).gave()) {
  }
  require(cache.snapshot().stateCache.entries == 0, "published shared prefix was pinned against pressure reclamation");
  h.runUntilIdle();
  require(events.completedCount == 2 && model.prefillRows == 386 && cache.snapshot().activeRequests == 0,
          "evicted shared publication stranded its waiter");
}

TEST(SharedPrefillProducerFailureReleasesWaiters) {
  for (bool cancelled : {false, true}) {
    test::EngineHarness h({.pages = 64});
    auto [cache, model, events, engine] = h.parts();
    engine.submit(request(1, std::vector<uint32_t>(193, 7)));
    engine.submit(request(2, std::vector<uint32_t>(193, 7)));
    static_cast<void>(h.tickAt(0));
    require(engine.snapshot().scheduler.waitingPrefix == 1 && engine.resourceWaitSnapshot(0).memory == 0 &&
                model.requests.size() == 1,
            "shared prefill waiter was admitted before its prefix was ready");
    if (cancelled)
      engine.cancel(1, 0.0);
    else
      engine.failRequest(1, LaneOutcome::InvalidMask, "producer failed");
    h.runUntilIdle();
    require(events.outputs[2] == std::vector<uint32_t>{42} && cache.snapshot().activeRequests == 0 &&
                model.requests.empty(),
            "failed prefix producer stranded a waiter or leaked resources");
  }
}

// Two waiters share more with one another than with the first producer, whose cancellation leaves one to publish it.
TEST(SharedPrefillWaiterChangesProducer) {
  test::EngineHarness h(
      {.pages = 1024, .engine = {.prefillCheckpointTokens = 32768}, .shape = test::commandShape(2048)});
  std::vector<uint32_t> prompt(8193, 7);
  h.engine.submit(request(1, prompt));
  std::fill(prompt.begin() + 4096, prompt.end(), 8);
  h.engine.submit(request(2, prompt));
  std::fill(prompt.begin() + 7168, prompt.end(), 9);
  h.engine.submit(request(3, prompt));
  h.runUntil("the siblings did not wait for the first producer",
             [&] { return h.engine.snapshot().scheduler.waitingPrefix == 2; });
  h.engine.cancel(1, h.now());
  h.runUntilIdle();
  require(h.engine.snapshot().completed == 2 && h.engine.snapshot().cancelled == 1 && h.model.restored == 7168,
          "the surviving waiter did not follow the replacement producer's longer prefix");
}

TEST(SharedPrefillWaiterCancellationAndDeadline) {
  for (bool cancelled : {false, true}) {
    test::EngineHarness h({.pages = 64});
    auto [cache, model, events, engine] = h.parts();
    engine.submit(request(1, std::vector<uint32_t>(193, 7)));
    auto waiter = request(2, std::vector<uint32_t>(193, 7));
    // Alive at the first tick, past its deadline at the next.
    waiter.deadlineMilliseconds = h.now() + 1;
    engine.submit(std::move(waiter));
    static_cast<void>(h.tickAt(0));
    if (cancelled)
      engine.cancel(2, 0.0);
    // Its deadline passes while it waits for the prefix.
    h.advanceTo(h.now() + 1);
    h.runUntilIdle();
    require(model.beginAttempts == 1 && events.outputs[2].empty() && events.outputs[1] == std::vector<uint32_t>{42} &&
                engine.snapshot().scheduler.waitingPrefix == 0,
            "expired prefix waiter allocated a lane or interrupted its producer");
    require(!cancelled || events.usage.at(2) == std::pair<uint32_t, uint32_t>{193, 0},
            "a request cancelled before it started reported other usage");
  }
}

TEST(SharedPrefillFailedPublicationFallsBack) {
  test::EngineHarness h({.pages = 64});
  auto [cache, model, events, engine] = h.parts();
  model.deniedReservations = 100;
  for (uint32_t id = 1; id <= 4; ++id)
    engine.submit(request(id, std::vector<uint32_t>(193, 7)));
  h.runUntilIdle();
  require(events.completedCount == 4 && events.failedCount == 0 && model.prefillRows == 4 * 193 &&
              cache.snapshot().activeRequests == 0,
          "a missing prefix state stranded dependent requests");
}

TEST(SharedPrefillDoesNotBlockUnrelatedWork) {
  for (bool images : {false, true}) {
    test::EngineHarness h({.pages = 64});
    auto [cache, model, events, engine] = h.parts();
    for (uint32_t id = 1; id <= 4; ++id) {
      auto value = request(id, std::vector<uint32_t>(193, images ? 7 : id));
      if (images) {
        value.images = {{0, 16, 8, 8, id, id}};
        value.imagePixels.assign(value.images.front().pixelBytes(splash::ops::kImagePatchPixels), 1);
      }
      engine.submit(std::move(value));
    }
    static_cast<void>(h.tickAt(0));
    require(model.requests.size() == 4 && engine.snapshot().scheduler.waitingPrefix == 0,
            "unrelated token or image prefixes were serialized");
    h.runUntilIdle();
    require(model.prefillRows == 4 * 193 && events.completedCount == 4,
            "unrelated work incorrectly reused a shared state");
  }
}

TEST(SharedPrefillHonorsPriorityAndLateArrival) {
  for (bool foreground : {false, true}) {
    test::EngineHarness h({.pages = 512});
    auto [cache, model, events, engine] = h.parts();
    engine.submit(request(1, std::vector<uint32_t>(5001, 7), {.priority = RequestPriority::Background}));
    static_cast<void>(h.tickAt(0));
    engine.submit(request(2, std::vector<uint32_t>(5001, 7),
                          {.priority = foreground ? RequestPriority::Foreground : RequestPriority::Background}));
    static_cast<void>(h.tickAt(1));
    static_cast<void>(h.tickAt(2));
    require(model.requests.size() == (foreground ? 2u : 1u), "prefix admission ignored priority or a late arrival");
    h.runUntilIdle();
    require(events.completedCount == 2 && events.failedCount == 0, "late prefix waiter did not finish");
    if (!foreground)
      require(model.prefillRows == 5010 && model.restored == 4992,
              "late arrival missed the producer's planned replay point");
  }
}

// The first 2048 rows are in flight; a shared boundary is captured where its whole draft window lies ahead.
TEST(LateSharedPrefixBeforeFirstCheckpoint) {
  const std::array<std::pair<uint32_t, bool>, 4> cases{{{4064, false}, {4096, false}, {4224, false}, {4224, true}}};
  for (const auto &[shared, denied] : cases) {
    test::EngineHarness h({.pages = 4096, .window = CacheWindowPolicy{64, 10}});
    if (denied)
      h.model.denyReservationAt = shared;
    std::vector<uint32_t> prompt(4272, 7);
    h.engine.submit(request(1, prompt));
    require(h.tick() && h.engine.commandInFlight() && h.model.prefillRows == 2048,
            "the producer's first chunk did not start");
    std::fill(prompt.begin() + shared, prompt.end(), 8);
    h.serve(request(2, prompt));
    const uint32_t reused = shared >= 4096 && !denied ? shared : 0;
    require(h.events.completedCount == 2 && h.events.failedCount == 0 && h.model.restored == reused &&
                h.model.prefillRows == 2 * prompt.size() - reused,
            "a late sibling recomputed an available prefix or restored an incomplete draft window");
  }
}

// Late siblings extend the producer's plan once its command ends at a checkpoint, refused or not.
TEST(LateSharedPrefillExtendsTheProducerPlan) {
  for (bool denyCheckpoint : {false, true}) {
    test::EngineHarness h({.pages = 512});
    auto [cache, model, events, engine] = h.parts();
    if (denyCheckpoint)
      model.denyReservationAt = 4096;
    engine.submit(request(1, std::vector<uint32_t>(6601, 7)));
    static_cast<void>(h.tickAt(0));
    for (uint32_t id = 2; id <= 4; ++id) {
      std::vector<uint32_t> branch(6601, 7);
      std::fill(branch.begin() + 6000, branch.end(), id + 10);
      engine.submit(request(id, branch));
    }
    h.runUntilIdle();
    require(events.completedCount == 4 && events.failedCount == 0 && model.prefillRows == 6601 + 3 * (6601 - 5984) &&
                model.restored == 3 * 5984,
            "late siblings recomputed the prefix after the producer's checkpoint");
  }
}

// A late sibling gets a new boundary only where a whole draft window can still be captured for it; sharing a planned
// checkpoint makes that one a junction.
TEST(LateSiblingBoundaryNeedsAWholeDraftWindow) {
  test::EngineHarness h({.pages = 2048});
  auto [resources, executor, events, engine] = h.parts();
  std::vector<uint32_t> prompt = test::tokensFrom(1, 12001);
  const auto branch = [&](uint32_t shared, uint32_t first) {
    std::vector<uint32_t> result(prompt.begin(), prompt.begin() + shared);
    result.resize(shared + 200);
    std::iota(result.begin() + shared, result.end(), first);
    return result;
  };
  // The producer resumes at its replay point; another conversation's KV goes on to 6400, where the producer plans a
  // junction, and that one's checkpoint at 4096 is evicted.
  h.serve(request(1, std::vector<uint32_t>(prompt.begin(), prompt.begin() + 1057)));
  h.serve(request(2, branch(6400, 900'000)));
  require(test::evictStep(resources).gave() && resources.snapshot().stateCache.checkpointEntries == 0,
          "the other conversation's checkpoint was not evicted");
  engine.submit(request(3, prompt));
  double now = 1;
  h.tickUntil(now, "the producer did not run its first command", [&] {
    return !engine.commandInFlight() && executor.requests.contains(3) && executor.requests.at(3).position == 3104;
  });
  executor.holdPrefillUntil = std::make_shared<std::atomic<bool>>(false);
  static_cast<void>(h.tickAt(now++));
  require(engine.commandInFlight() && executor.requests.at(3).position == 5152,
          "the producer's command did not pass its checkpoint");
  const std::array<std::pair<uint64_t, uint32_t>, 4> siblings{{{4, 5600}, {5, 6976}, {6, 7232}, {7, 8192}}};
  for (const auto &[id, shared] : siblings)
    engine.submit(request(id, branch(shared, 1'000'000 * static_cast<uint32_t>(id))));
  // The command's completion plans the siblings' boundaries.
  *executor.holdPrefillUntil = true;
  static_cast<void>(h.tickAt(now++));
  const auto &boundaries = executor.plans.at(3).boundaries;
  const auto planned = [&](uint32_t tokens) {
    return std::any_of(boundaries.begin(), boundaries.end(),
                       [&](const DraftBoundaryPlan &boundary) { return boundary.boundary == tokens; });
  };
  require(!engine.commandInFlight() && !planned(5600) && planned(6400) && planned(6976) && planned(7232) &&
              planned(8192),
          "late siblings' boundaries ignored the draft window");
  h.tickUntilIdle(now);
  const auto start = [&](uint64_t id) {
    const auto found = std::find(events.startIds.begin(), events.startIds.end(), id);
    return events.starts.at(static_cast<size_t>(found - events.startIds.begin()));
  };
  require(start(3) == 1056 && start(4) == 4096 && start(5) == 6976 && start(6) == 7232 && start(7) == 8192,
          "a late sibling did not resume from the producer's state it shares");
  const auto counters = engine.snapshot();
  require(counters.checkpointPublications == 2 && events.completedCount == 7 && events.failedCount == 0 &&
              resources.lookup(branch(8192, 2'000'000), {}).resumeBoundary() == 8192,
          "the checkpoint a late sibling shares was not published as a junction");
}

// A late sibling sharing the prompt up to a checkpoint or past it gets that or a junction in its place.
TEST(LateSiblingJunctionAtOrPastAPlannedCheckpoint) {
  for (const uint32_t shared : {6144u, 6784u}) {
    test::EngineHarness h({.pages = 2048, .engine = {.prefillCheckpointTokens = 2048}});
    auto [resources, executor, events, engine] = h.parts();
    std::vector<uint32_t> prompt = test::tokensFrom(1, 12001);
    const auto branch = [&](uint32_t first) {
      std::vector<uint32_t> result(prompt.begin(), prompt.begin() + shared);
      result.resize(shared + 200);
      std::iota(result.begin() + shared, result.end(), first);
      return result;
    };
    h.serve(request(1, std::vector<uint32_t>(prompt.begin(), prompt.begin() + 1057)));
    engine.submit(request(2, prompt));
    double now = 1;
    h.tickUntil(now, "the producer did not run its first command", [&] {
      return !engine.commandInFlight() && executor.requests.contains(2) && executor.requests.at(2).position == 3104;
    });
    executor.holdPrefillUntil = std::make_shared<std::atomic<bool>>(false);
    static_cast<void>(h.tickAt(now++));
    require(engine.commandInFlight() && executor.requests.at(2).position == 5152,
            "the producer's command did not pass its checkpoint");
    engine.submit(request(3, branch(1'000'000)));
    *executor.holdPrefillUntil = true;
    h.tickUntilIdle(now);
    const auto captured = [&](uint32_t tokens) {
      return std::count_if(executor.captures.begin(), executor.captures.end(), [&](const Executor::Capture &capture) {
        return capture.requestId == 2 && capture.tokens == tokens;
      });
    };
    require(captured(6144) == (shared == 6144 ? 1 : 0) && captured(shared) == 1,
            "the producer captured a checkpoint its junction retires at once");
    const auto counters = engine.snapshot();
    require(events.completedCount == 3 && events.failedCount == 0 && events.starts.back() == shared &&
                counters.captureCuts == 1 && counters.junctionMaterializations == 1 &&
                counters.checkpointPublications == 2 && counters.checkpointPublicationFailures == 0 &&
                resources.lookup(branch(2'000'000), {}).resumeBoundary() == shared,
            "the sibling did not resume from the producer's junction after one command");
  }
}

// A sibling's boundary on a checkpoint is published as a junction and outlives the producer's progress.
TEST(SharedJunctionAtACheckpointIsReusable) {
  test::EngineHarness h({.pages = 512});
  auto [resources, executor, events, engine] = h.parts();
  // The producer checkpoints at 4096; the sibling shares its first 4100 tokens.
  std::vector<uint32_t> prompt = test::tokensFrom(1, 8193);
  auto producer = request(1, prompt);
  // Admitted first, it plans the sibling's junction on its own checkpoint.
  producer.priority = RequestPriority::Foreground;
  engine.submit(std::move(producer));
  std::vector<uint32_t> sibling(prompt.begin(), prompt.begin() + 4100);
  sibling.resize(4200, 0);
  h.serve(request(2, sibling));
  const auto counters = engine.snapshot();
  require(events.starts.at(1) == 4096 && executor.restored == 4096,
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

TEST(SharedPrefillCapacityFailureDoesNotDeadlock) {
  test::EngineHarness h({.pages = 8});
  h.storage.budgetPages = 4;
  auto [cache, model, events, engine] = h.parts();
  for (uint32_t id = 1; id <= 4; ++id)
    engine.submit(request(id, std::vector<uint32_t>(193, 7)));
  for (uint32_t step = 0; step < 64 && !idle(engine); ++step)
    static_cast<void>(h.tickAt(step * 1000));
  require(idle(engine) && cache.snapshot().activeRequests == 0 && model.requests.empty() && events.emitted == 0,
          "capacity failure stranded a shared prefix producer or waiter");
  h.serve(request(5, std::vector<uint32_t>(33, 9)));
  require(events.outputs[5] == std::vector<uint32_t>{42}, "capacity failure prevented subsequent service");
}

// A request that failed stays listed until the admission pass ends; a sibling after it plans no junction for it.
TEST(SiblingFailedInTheAdmissionPassGetsNoJunction) {
  test::EngineHarness h({.pages = 64});
  auto [cache, executor, events, engine] = h.parts();
  // 64 shared tokens, then 33 of each one's own.
  std::vector<uint32_t> prompt = test::tokensFrom(1, 97);
  // Alone, the first cannot get its state: it fails at once.
  executor.deniedBegins = 1;
  engine.submit(request(1, prompt));
  std::fill(prompt.begin() + 64, prompt.end(), 7);
  engine.submit(request(2, prompt));
  static_cast<void>(h.tickAt(1));
  require(events.capacityExhaustedCount == 1 && events.startIds == std::vector<uint64_t>{2},
          "the two requests were not admitted in one pass");
  const std::string &message = events.failureDetails.front().first;
  require(message.starts_with("could not allocate request state: ") &&
              message.find("; the request, a Resident lane of 97 tokens at its start, ") != std::string::npos,
          "the request alone without its state did not fail naming its lane at its start: " + message);
  h.runUntilIdle();
  const auto &boundaries = executor.plans.at(2).boundaries;
  require(std::none_of(boundaries.begin(), boundaries.end(),
                       [](const DraftBoundaryPlan &boundary) { return boundary.boundary == 64; }) &&
              engine.snapshot().junctionMaterializations == 0 && events.completedCount == 1,
          "a sibling planned a junction for a request that failed before it");
}

// A cold request publishes its replay state; once lost, the next one rebuilds it and the one after resumes from it.
TEST(ColdPublishesReplayStateAndRebuildsALostOne) {
  test::EngineHarness h({.pages = 32, .engine = {.maxContext = 102400}});
  auto [resources, executor, events, engine] = h.parts();
  require(engine.snapshot().maximumContextTokens == 102400, "snapshot lost the configured context limit");
  std::vector<uint32_t> prompt(65);
  for (uint32_t i = 0; i < prompt.size(); ++i)
    prompt[i] = i + 1;

  h.serve(request(1, prompt));
  require(executor.prefillRows == 65 && executor.reservations == 1 && engine.snapshot().replayStatePublications == 1,
          "cold request did not retain its latest Page32 replay state");
  require(events.starts.size() == 1 && events.starts[0] == 0, "cold request reported a cache hit");

  require(test::stateStep(resources, ReclaimClass::InUse).gave(), "test could not remove the latest replay state");
  h.serve(request(2, prompt));
  require(executor.restored == 0 && executor.prefillRows == 130 && executor.reservations == 2 &&
              engine.snapshot().replayStatePublications == 2 && engine.snapshot().junctionMaterializations == 0,
          "second request did not rebuild the lost replay state");
  require(events.starts.size() == 2 && events.starts[1] == 0, "KV-only replay was reported as a state hit");

  h.serve(request(3, prompt));
  require(executor.restored == 64 && executor.prefillRows == 131,
          "cache hit did not replay exactly one real input token");
  require(events.starts.size() == 3 && events.starts[2] == 64, "state-backed hit accounting is wrong");
  require(events.completedCount == 3 && events.failedCount == 0 && events.emitted == 3,
          "request lifecycle did not complete cleanly");
}

TEST(ConcurrentDuplicateStateIsCapturedOnce) {
  test::EngineHarness h({.pages = 32});
  auto [cache, executor, events, engine] = h.parts();
  std::vector<uint32_t> prompt(65);
  for (uint32_t index = 0; index < prompt.size(); ++index)
    prompt[index] = index + 1;

  h.serve(request(101, prompt), request(102, prompt));

  // The second request restores the first publication, with no redundant lane or capture.
  const auto snapshot = engine.snapshot();
  require(executor.reservationAttempts == 1 && executor.reservations == 1,
          "duplicate state publication captured the state twice");
  require(snapshot.resources.stateCache.entries == 1 && snapshot.resources.stateCache.publications == 1 &&
              snapshot.cacheHits == 1 && executor.prefillRows == 66 && snapshot.replayStatePublications == 1 &&
              snapshot.replayStatePublicationFailures == 0,
          "duplicate state publication was not reused and accounted");
}

// A prompt's replay state is its last whole page before its generation prompt or, if unknown, its last token.
TEST(ReplayStateEndsBeforeTheGenerationPrompt) {
  test::EngineHarness h({.pages = 32});
  auto [resources, executor, events, engine] = h.parts();
  struct Case {
    uint32_t tokens;
    uint32_t generationPromptTokens;
    uint32_t replayBoundary;
  };
  uint64_t id = 0;
  for (const Case &test : {Case{97, 0, 96}, Case{97, 7, 64}, Case{103, 7, 96}, Case{33, 7, 0}}) {
    std::vector<uint32_t> prompt = test::tokensFrom(static_cast<uint32_t>(++id * 1000), test.tokens);
    EngineRequest value = request(id, prompt);
    value.generationPromptTokens = test.generationPromptTokens;
    h.serve(std::move(value));
    require(resources.lookup(prompt, {}).resumeBoundary() == test.replayBoundary,
            "the replay state did not end before the generation prompt");
  }
  require(executor.reservations == 3, "a generation prompt within the first page left a replay state");
}

// A next turn that renders the generation prompt differently resumes only from a replay state before it.
TEST(FollowUpResumesBeforeTheGenerationPrompt) {
  const auto followUp = [](uint32_t generationPromptTokens) {
    test::EngineHarness h({.pages = 32});
    auto [cache, executor, events, engine] = h.parts();
    std::vector<uint32_t> prompt = test::tokensFrom(1, 97);
    EngineRequest turn = request(1, prompt);
    turn.generationPromptTokens = generationPromptTokens;
    h.serve(std::move(turn));
    prompt.resize(93);
    prompt.resize(133, 500);
    h.serve(request(2, prompt));
    return std::pair{executor.plans.at(1), events.starts.at(1)};
  };
  const auto [plan, start] = followUp(7);
  require(plan.boundaries.size() == 2 && plan.boundaries[0].boundary == 64 && plan.boundaries[1].boundary == 97,
          "the replay state was not planned before the generation prompt");
  require(start == 64, "the follow-up did not resume before the generation prompt");
  require(followUp(0).second == 0, "a replay state past the divergence served the follow-up");
}

// A turn whose prompt ends in a generation prompt of 7 tokens; the test model decodes token 42 to the output limit.
EngineRequest conversationTurn(uint64_t id, const std::vector<uint32_t> &prompt, uint32_t output) {
  EngineRequest turn = request(id, prompt, {.output = output});
  turn.generationPromptTokens = 7;
  return turn;
}

// The next turn's prompt: `prompt`, its `output` generated tokens, a line feed and 40 tokens of its own.
std::vector<uint32_t> nextTurn(std::vector<uint32_t> prompt, uint32_t output) {
  prompt.resize(prompt.size() + output, 42);
  prompt.push_back(198);
  prompt.resize(prompt.size() + 40, 500);
  return prompt;
}

// The states the request's decode cycles captured and the tokens each stored, past the prompt's.
std::vector<std::pair<uint32_t, uint64_t>> decodeCaptures(const Executor &executor, uint64_t id, uint32_t prompt) {
  std::vector<std::pair<uint32_t, uint64_t>> captured;
  for (const Executor::Capture &capture : executor.captures)
    if (capture.requestId == id && capture.end > prompt)
      captured.emplace_back(capture.tokens, capture.end);
  return captured;
}

// The states a Start's claim takes up to what is in use, the resume point too, writing what needs a write.
void reclaimUpToInUse(engine::Cache &cache) { static_cast<void>(test::takeStates(cache, {.cls = ClaimClass::Start})); }

// A reply's state at the last whole page of its KV is a checkpoint beside the prompt's replay point, from which the
// next turn resumes; without decode captures the next turn resumes at the replay point.
TEST(ReplyStateResumesTheNextTurn) {
  const auto nextStart = [](bool decodeStateCaptures) {
    test::EngineHarness h({.pages = 32});
    auto [resources, executor, events, engine] = h.parts();
    executor.decodeFinishes = false;
    executor.decodeStateCaptures = decodeStateCaptures;
    double now = 1;
    // 97 prompt tokens and 70 of output, one a cycle: their last whole page ends at 160.
    std::vector<uint32_t> prompt = test::tokensFrom(1, 97);
    engine.submit(conversationTurn(1, prompt, 70));
    h.tickUntilIdle(now);
    const bool kept = decodeStateCaptures;
    using Captures = std::vector<std::pair<uint32_t, uint64_t>>;
    require(decodeCaptures(executor, 1, 97) == (kept ? Captures{{128, 128}, {160, 160}} : Captures{}),
            "decode did not capture the state of each page it crossed, and only then");
    const StateCacheSnapshot cached = resources.snapshot().stateCache;
    require(cached.entries == (kept ? 2U : 1U) && cached.checkpointEntries == (kept ? 1U : 0U),
            "the reply's state was not a checkpoint beside the replay point");
    engine.submit(conversationTurn(2, nextTurn(prompt, 70), 1));
    h.tickUntilIdle(now);
    return events.starts.at(1);
  };
  require(nextStart(true) == 160, "the next turn did not resume where the reply's KV ends");
  require(nextStart(false) == 64, "a model that captures no state in decode kept a reply's");
}

// A cycle that retains several tokens captures the state of the page they cross, within the KV it stores.
TEST(ReplyStatesFollowSpeculativeCycles) {
  test::EngineHarness h({.pages = 32});
  auto [cache, executor, events, engine] = h.parts();
  executor.decodeFinishes = false;
  // Each cycle accepts six of seven drafted tokens: seven tokens a cycle.
  executor.speculativeCounts = {{1, {7, 6}}};
  double now = 1;
  std::vector<uint32_t> prompt = test::tokensFrom(1, 97);
  engine.submit(conversationTurn(1, prompt, 105));
  h.tickUntilIdle(now);
  // The cycles from 125, 153 and 188 cross 128, 160 and 192.
  require(decodeCaptures(executor, 1, 97) ==
              std::vector<std::pair<uint32_t, uint64_t>>{{128, 132}, {160, 160}, {192, 195}},
          "a speculative cycle did not capture the page it crossed");
  engine.submit(conversationTurn(2, nextTurn(prompt, 105), 1));
  h.tickUntilIdle(now);
  require(events.starts.at(1) == 192, "the next turn did not resume at the reply's last page");
}

// Three longer lanes fill the others, so a Foreground arrival takes the fourth's.
void fillOtherLanes(engine::Engine &engine) {
  for (uint64_t id = 11; id <= 13; ++id) {
    engine.submit(request(id, std::vector<uint32_t>(300, static_cast<uint32_t>(id)), {.output = 3000}));
  }
}

// The request's decode captured the state at `tokens` in a cycle that stored exactly those tokens.
bool capturedAt(const Executor &executor, uint64_t id, uint32_t tokens) {
  return std::ranges::any_of(executor.captures, [&](const Executor::Capture &capture) {
    return capture.requestId == id && capture.tokens == tokens && capture.end == tokens;
  });
}

// Request 1 replies to `prompt` one token a cycle beside three longer lanes; once it stored exactly 128 tokens and
// captured there, request 5 arrives at Foreground priority to take its lane.
void preemptReplyAtItsPage(test::EngineHarness &h, double &now, const std::vector<uint32_t> &prompt) {
  fillOtherLanes(h.engine);
  h.engine.submit(conversationTurn(1, prompt, 80));
  h.tickUntil(now, "decode did not capture the page its KV ended at", [&] { return capturedAt(h.model, 1, 128); });
  h.engine.submit(request(5, std::vector<uint32_t>(9, 5), {.priority = RequestPriority::Foreground}));
}

// A lane preempted right after it captured the page its KV ends at resumes from a state below it, as a resume keeps a
// token to replay; the page's state is still what the next turn resumes from.
TEST(PreemptedReplyKeepsItsDeepestState) {
  test::EngineHarness h({.pages = 512});
  auto [cache, executor, events, engine] = h.parts();
  executor.decodeFinishes = false;
  double now = 1;
  std::vector<uint32_t> prompt = test::tokensFrom(1, 60);
  preemptReplyAtItsPage(h, now, prompt);
  h.tickUntil(now, "the turn did not complete", [&] { return events.usage.contains(1); });
  require(executor.suspensions == 1 && executor.restored == 32,
          "the lane did not resume from below the page its KV ended at");
  engine.submit(conversationTurn(2, nextTurn(prompt, 80), 1));
  h.tickUntil(now, "the next turn did not complete", [&] { return events.usage.contains(2); });
  for (uint64_t id = 11; id <= 13; ++id)
    engine.cancel(id, 0.0);
  h.tickUntilIdle(now);
  require(events.starts.back() == 128, "the next turn did not resume at the reply's deepest state");
}

// A preempted reply's checkpoint is as opportunistic as a running one's: reclaim drops it rather than write it.
TEST(PreemptedReplyCheckpointIsDropped) {
  test::EngineHarness h({.pages = 512});
  auto [cache, executor, events, engine] = h.parts();
  executor.decodeFinishes = false;
  executor.offloadTier = OffloadControl::landing();
  double now = 1;
  std::vector<uint32_t> prompt = test::tokensFrom(1, 60);
  preemptReplyAtItsPage(h, now, prompt);
  h.tickUntil(now, "the arrival did not take the reply's lane",
              [&] { return executor.suspensions == 1 && !engine.commandInFlight(); });
  require(h.cache.snapshot().stateCache.checkpointEntries > 0, "the preempted reply kept no checkpoint");
  reclaimUpToInUse(h.cache);
  const StateCacheSnapshot cached = h.cache.snapshot().stateCache;
  require(cached.offloads == 0 && cached.checkpointEntries == 0,
          "reclaim wrote a preempted reply's checkpoint rather than dropping it");
  for (const uint64_t id : {1, 5, 11, 12, 13})
    engine.cancel(id, 0.0);
  h.tickUntilIdle(now);
}

// A lane suspended with a reply WriteBehind::kMinimumTokens past its replay point keeps its newest reply state: a
// reclaim writes it, once, and the lane, suspended mid-page, resumes from it.
TEST(ALongPreemptedReplyKeepsItsNewestState) {
  test::EngineHarness h({.pages = 512});
  auto [cache, executor, events, engine] = h.parts();
  executor.decodeFinishes = false;
  executor.offloadTier = OffloadControl::landing();
  executor.restoreControl->ready = true;
  std::vector<uint32_t> prompt = test::tokensFrom(1, 60);
  fillOtherLanes(engine);
  engine.submit(conversationTurn(1, prompt, 2400));
  h.runUntil(
      "decode did not pass its page at 2112",
      [&] { return capturedAt(executor, 1, 2112) && h.events.outputs[1].size() >= 2112 - 60 + 10; }, 100'000);
  engine.submit(request(5, std::vector<uint32_t>(9, 5), {.priority = RequestPriority::Foreground}));
  h.runUntil(
      "the arrival did not take the reply's lane",
      [&] { return executor.suspensions == 1 && !engine.commandInFlight(); }, 100'000);
  reclaimUpToInUse(h.cache);
  const StateCacheSnapshot cached = h.cache.snapshot().stateCache;
  require(cached.offloads == 1, "reclaim did not write a long preempted reply's newest state once (" +
                                    std::to_string(cached.offloads) + " writes)");
  engine.cancel(5, 0.0);
  h.runUntil("the reply did not resume", [&] { return executor.restored != 0; }, 100'000);
  require(executor.restored >= 2080,
          "the reply resumed at " + std::to_string(executor.restored) + ", not at its newest state");
  for (const uint64_t id : {1, 11, 12, 13})
    engine.cancel(id, 0.0);
  h.runUntil("the requests did not end", [&] { return idle(engine); }, 100'000);
}

// A running reply's checkpoint that reclaim takes is dropped, not written: the lane's next replaces it a page on.
TEST(RunningReplyCheckpointIsDropped) {
  test::EngineHarness h({.pages = 512});
  auto [cache, executor, events, engine] = h.parts();
  executor.decodeFinishes = false;
  executor.offloadTier = OffloadControl::landing();
  double now = 1;
  std::vector<uint32_t> prompt = test::tokensFrom(1, 60);
  engine.submit(conversationTurn(1, prompt, 1000));
  h.tickUntil(now, "decode did not capture the reply's page",
              [&] { return capturedAt(executor, 1, 128) && !engine.commandInFlight(); });
  reclaimUpToInUse(h.cache);
  const StateCacheSnapshot cached = h.cache.snapshot().stateCache;
  require(cached.offloads == 0 && cached.checkpointEvictions == 1,
          "reclaim wrote a running reply's checkpoint rather than dropping it");
  engine.cancel(1, 0.0);
  h.tickUntilIdle(now);
}

// A cancelled or failed reply keeps its last rolling checkpoint for a prompt that renders it back.
TEST(EndedReplyKeepsItsLastCheckpoint) {
  for (const bool fails : {false, true}) {
    test::EngineHarness h({.pages = 32});
    auto [cache, executor, events, engine] = h.parts();
    executor.decodeFinishes = false;
    double now = 1;
    std::vector<uint32_t> prompt = test::tokensFrom(1, 97);
    engine.submit(conversationTurn(1, prompt, 1000));
    h.tickUntil(now, "the reply did not cross its pages", [&] { return events.outputs[1].size() >= 70; });
    if (fails) {
      executor.poisonRequest = 1;
      executor.poisonToken = 0xFFFFFFFFU;
    } else {
      engine.cancel(1, 0.0);
    }
    h.tickUntilIdle(now);
    require(events.failedCount == (fails ? 1U : 0U) && events.completedCount == (fails ? 0U : 1U),
            "the reply did not end as it should");
    const StateCacheSnapshot cached = h.cache.snapshot().stateCache;
    require(cached.entries == 2 && cached.checkpointEntries == 1,
            "the ended reply did not keep its last checkpoint beside the replay point");
    const auto emitted = static_cast<uint32_t>(events.outputs[1].size());
    const uint32_t last = decodeCaptures(executor, 1, 97).back().first;
    engine.submit(conversationTurn(2, nextTurn(prompt, emitted), 1));
    h.tickUntilIdle(now);
    require(events.starts.back() == last, "the next turn did not resume at the ended reply's last checkpoint");
  }
}

// A conversation's first turn of `tokens` tokens, `head` of them its head, and its tokens its own from `differs` on.
EngineRequest headed(uint64_t id, uint32_t head, uint32_t tokens, uint32_t differs, uint32_t session,
                     uint32_t output = 8) {
  std::vector<uint32_t> prompt = test::tokensFrom(1, tokens);
  for (uint32_t index = differs; index < tokens; ++index)
    prompt[index] = session + index;
  EngineRequest result = conversationTurn(id, prompt, output);
  result.headTokens = head;
  return result;
}
constexpr uint32_t wholePages(uint32_t tokens) { return tokens / KvCache::pageTokens * KvCache::pageTokens; }

void requireResumed(const test::EngineHarness &h, uint32_t at, const std::string &what) {
  require(h.events.starts.back() == at,
          what + " resumed from " + std::to_string(h.events.starts.back()) + ", not " + std::to_string(at));
}

// A head (headTokens), a short one too, keeps an ordinary state at its last whole page, from which a second
// conversation resumes, wherever the first one's replay point fell. A prompt without a head keeps none.
TEST(ASecondConversationResumesAtASharedHead) {
  struct Case final {
    uint32_t head, shared, first, second;
  };
  for (const auto &[head, shared, first, second] :
       {Case{3000, 3000, 4500, 4500}, Case{1024, 3000, 4500, 4500}, Case{512, 3000, 4500, 4500},
        Case{0, 3000, 4500, 4500}, Case{1510, 1510, 1524, 1533}, Case{1510, 1510, 1540, 1533},
        Case{1510, 1510, 1551, 1533}, Case{1510, 1510, 1575, 1533}, Case{1510, 1510, 1635, 1533}}) {
    test::EngineHarness h({.pages = 1024});
    h.serve(headed(1, head, first, shared, 20'000, 16));
    h.serve(headed(2, head, second, shared, 30'000, 16));
    requireResumed(h, wholePages(head),
                   "head " + std::to_string(head) + ", a first prompt of " + std::to_string(first) +
                       ": the second conversation");
  }
}

// A second conversation whose prompt first differs inside the head's last page resumes at the checkpoint that the
// head's state keeps below it; one that differs past the head's state resumes there. With decode captures and without.
TEST(AConversationWhoseHeadEndsDifferentlyResumesBelowIt) {
  constexpr uint32_t kCheckpoint = 2048;
  for (const bool captures : {false, true})
    for (const auto &[head, differs] :
         std::initializer_list<std::pair<uint32_t, uint32_t>>{{3010, 2980}, {3010, 2995}, {2990, 2980}}) {
      test::EngineHarness h({.pages = 1024, .engine = {.prefillCheckpointTokens = kCheckpoint}});
      h.model.decodeStateCaptures = captures;
      h.model.decodeFinishes = false;
      const std::string variant = "head " + std::to_string(head) + ", first difference at " + std::to_string(differs) +
                                  (captures ? ", decode captures" : ", no decode captures");
      h.serve(headed(1, head, head + 1500, differs, 100'000, 150));
      const StateCacheSnapshot cached = h.cache.snapshot().stateCache;
      h.serve(headed(2, head, head + 1500, differs, 200'000));
      requireResumed(h, wholePages(head) <= differs ? wholePages(head) : kCheckpoint,
                     variant + ": the second conversation");
      // Without reply states, the first conversation left the checkpoint, the head's state and the replay point.
      require(captures || (cached.entries == 3 && cached.checkpointEntries == 1),
              variant + ": the head's state did not keep the checkpoint below it beside the replay point");
    }
}

// A session whose head differs in its last 300 tokens resumes at the last checkpoint the first session's head state
// kept below it, and a later one with the same head at the head's state.
TEST(ANewSessionInAnotherDirectoryResumesBelowItsHead) {
  struct Session final {
    uint32_t head, message, checkpoint;
  };
  for (const auto &[head, message, checkpoint] :
       {Session{27'584, 2'236, 24'576}, Session{13'000, 2'000, 12'288}, Session{8'500, 1'500, 4'096}}) {
    test::EngineHarness h({.pages = 2048});
    // The tools and the system prompt, whose last 300 tokens are its directory's, and a first message of its own.
    const auto session = [&](uint64_t id, uint32_t directory, uint32_t own) {
      EngineRequest result = headed(id, head, head + message, head, own);
      for (uint32_t index = head - 300; index < head; ++index)
        result.prompt[index] = directory + index;
      return result;
    };
    const std::string variant = "head " + std::to_string(head);
    h.serve(session(1, 100'000, 200'000));
    h.serve(session(2, 300'000, 400'000));
    requireResumed(h, checkpoint, variant + ": the session in another directory");
    h.serve(session(3, 100'000, 500'000));
    requireResumed(h, wholePages(head), variant + ": the later session in the first directory");
  }
}

// A command that reaches a checkpoint and then the head's end captures both, as the head's state keeps the checkpoint.
TEST(ACommandCapturesTheCheckpointBeforeTheHead) {
  constexpr uint32_t kHead = 4530;
  test::EngineHarness h({.pages = 1024});
  // A request of the prompt's first 1,031 tokens keeps its replay point at 1,024.
  h.serve(conversationTurn(1, test::tokensFrom(1, 1031), 1));
  h.serve(headed(2, kHead, kHead + 2500, kHead, 20'000));
  requireResumed(h, 1024, "the first conversation");
  constexpr uint32_t checkpoint = engine::kPrefillCheckpointTokens;
  static_assert(checkpoint == 4096 && 3072 + model::ExecutionLimits::prefillTokenBudget > kHead,
                "the checkpoint and the head's end do not lie in one command");
  h.serve(headed(3, kHead, kHead + 2500, 4500, 30'000));
  requireResumed(h, checkpoint, "the conversation whose head differs");
}

// After a conversation of several turns beside a side request, one sharing the whole head resumes at its last whole
// page, and one that differs inside that page at the checkpoint below it, whatever memory holds.
TEST(ConversationsAfterRepliesResumeAtTheHeadOrBelowIt) {
  constexpr uint32_t kHead = 3010, kCheckpoint = 2048;
  for (const bool captures : {false, true})
    for (const uint32_t pages : {1024U, 420U}) {
      test::EngineHarness h({.pages = pages, .engine = {.prefillCheckpointTokens = kCheckpoint}});
      h.model.decodeStateCaptures = captures;
      h.model.decodeFinishes = false;
      auto [cache, model, events, engine] = h.parts();
      const std::string variant =
          std::to_string(pages) + " pages" + (captures ? ", decode captures" : ", no decode captures");
      EngineRequest turn = headed(2, kHead, kHead + 1500, kHead, 20'000, 150);
      h.serve(conversationTurn(1, std::vector<uint32_t>(100, 7), 230), turn);
      require(events.outputs[1].size() == 230 && events.outputs[2].size() == 150,
              variant + ": the side request or the first turn ended early");
      uint64_t id = 3;
      for (const uint32_t output : {63U, 1095U, 45U, 135U}) {
        turn =
            conversationTurn(id, nextTurn(turn.prompt, static_cast<uint32_t>(events.outputs[id - 1].size())), output);
        turn.headTokens = kHead;
        h.serve(turn);
        ++id;
      }
      h.serve(headed(id, kHead, kHead + 1500, kHead, 30'000));
      requireResumed(h, wholePages(kHead), variant + ": the conversation sharing the head");
      h.serve(headed(id + 1, kHead, kHead + 1500, 2995, 40'000));
      requireResumed(h, kCheckpoint, variant + ": the conversation whose head differs");
    }
}

// A finished request's KV holds part of the budget, so a later one meets the wall; states are OffloadStates now.
void fillToTheWall(test::EngineHarness &h, double &now) {
  std::vector<uint32_t> filler = test::tokensFrom(5000, 640);
  h.engine.submit(request(1, filler));
  h.tickUntilIdle(now);
  h.model.offloadTier = OffloadControl::landing();
  h.model.decodeFinishes = false;
}

// At the wall a reply grows by what frees for nothing, writing none of its checkpoints; the next turn resumes from it.
TEST(ReplyCheckpointsAreNotWrittenAtTheWall) {
  test::EngineHarness h({.pages = 64, .extentPages = 1});
  h.storage.budgetPages = 26;
  auto [cache, executor, events, engine] = h.parts();
  double now = 1;
  fillToTheWall(h, now);
  std::vector<uint32_t> prompt = test::tokensFrom(1, 97);
  engine.submit(conversationTurn(2, prompt, 400));
  h.tickUntilIdle(now);
  require(decodeCaptures(executor, 2, 97).size() == 12, "decode did not capture each page it crossed");
  const StateCacheSnapshot cached = h.cache.snapshot().stateCache;
  require(cached.offloads == 0, "reclaim wrote a reply's rolling checkpoint to the SSD tier");
  require(cached.evictions > 0, "the reply's KV never reached the wall");
  engine.submit(conversationTurn(3, nextTurn(prompt, 400), 1));
  h.tickUntilIdle(now);
  require(events.starts.back() == 480, "the next turn did not resume at the reply's last page");
}

// Growth at the wall drops a completed reply's state unless its request resumed through a reply's.
TEST(CompletedReplyStateIsDroppedAtTheWall) {
  test::EngineHarness h({.pages = 64, .extentPages = 1});
  h.storage.budgetPages = 26;
  engine::Engine &engine = h.engine;
  double now = 1;
  fillToTheWall(h, now);
  std::vector<uint32_t> prompt = test::tokensFrom(1, 97);
  engine.submit(conversationTurn(2, prompt, 400));
  h.tickUntilIdle(now);
  require(h.cache.snapshot().stateCache.offloads == 0, "reclaim wrote a reply's rolling checkpoint to the SSD tier");
  const StateCacheSnapshot ended = h.cache.snapshot().stateCache;
  std::vector<uint32_t> other = test::tokensFrom(9000, 400);
  engine.submit(request(3, other));
  h.tickUntilIdle(now);
  const StateCacheSnapshot cached = h.cache.snapshot().stateCache;
  require(cached.offloads == ended.offloads && cached.checkpointEvictions == ended.checkpointEvictions + 1,
          "reclaim wrote a reply's state no request resumed from rather than dropping it");
}

// A reply's last state is ordinary once its request's prompt rendered an earlier reply back, whatever the reply's
// length; a turn that renders the reply otherwise leaves its own opportunistic.
TEST(RepliesAreKeptOnceAConversationRendersThemBack) {
  const auto starts = [](uint32_t output, std::vector<bool> reclaimAfter, bool otherwise = false) {
    test::EngineHarness h({.pages = 512});
    auto [cache, executor, events, engine] = h.parts();
    executor.decodeFinishes = false;
    executor.offloadTier = OffloadControl::landing();
    executor.restoreControl->ready = true;
    double now = 1;
    std::vector<uint32_t> prompt = test::tokensFrom(1, 97);
    reclaimAfter.push_back(false);
    for (uint64_t turn = 1; turn <= reclaimAfter.size(); ++turn) {
      // Seven tokens a cycle, six of seven drafted accepted.
      executor.speculativeCounts[turn] = {7, 6};
      engine.submit(conversationTurn(turn, prompt, output));
      h.tickUntilIdle(now);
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
      h.model.offloadTier = OffloadControl::landing();
    }
    h.model.restoreControl->ready = true;
    h.model.decodeFinishes = false;
    for (uint64_t id = 100; id < 120; ++id)
      static_cast<void>(converse(id, std::vector<uint32_t>(72, static_cast<uint32_t>(900 + id)), 1));
    require(h.governor->snapshot().headroomBytes < 64, "fixture: the room still holds a state");
  }
  // Request `id` of `prompt` to its end, by its limit or a stop token; returns the prompt and the reply.
  std::vector<uint32_t> converse(uint64_t id, std::vector<uint32_t> prompt, uint32_t output, bool stops = false) {
    EngineRequest turn = conversationTurn(id, prompt, stops ? 30'000 : output);
    turn.deadlineMilliseconds = 1e9;
    h.engine.submit(std::move(turn));
    if (stops) {
      h.runUntil("the reply did not reach its end", [&] { return h.events.outputs[id].size() + 1 >= output; });
      h.model.decodeFinishes = true;
    }
    h.runUntil("the turn did not complete", [&] { return h.events.usage.contains(id); });
    h.model.decodeFinishes = false;
    prompt.resize(prompt.size() + output, 42);
    return prompt;
  }

  test::EngineHarness h{{.pages = 1024,
                         .pageBytes = 16,
                         .extentPages = 4,
                         .memory = test::FakeMemory::Config{},
                         .limits = {.limitBytes = 1280}}};
};

// `count` tokens from `first` on.
std::vector<uint32_t> tokensFrom(uint32_t first, uint32_t count = 60) {
  std::vector<uint32_t> tokens = test::tokensFrom(first, count);
  return tokens;
}

// At the wall a conversation's first reply takes what frees at once for its captures, but not its lane's recovery
// point, and ends with its last page's state, still opportunistic. Its next turn resumes there.
TEST(AFirstReplyCapturesAtTheWall) {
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
    require(h.events.starts.back() == reply.last,
            label + ": the next turn resumed at " + std::to_string(h.events.starts.back()));
  }
}

// A reply's capture at the wall counts what its takes free, with an SSD tier and without one, where a reclaim drops an
// ordinary state rather than write it: no count that covers its claim frees less than it counted.
TEST(ACapturesCountAtTheWallIsWhatItsTakesFree) {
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
TEST(ARefusedCaptureClaimsAgainAtTheNextPage) {
  test::EngineHarness h(
      {.pages = 64, .pageBytes = 16, .memory = test::FakeMemory::Config{}, .limits = {.limitBytes = 1 << 20}});
  h.model.decodeFinishes = false;
  const auto held = [&] { return static_cast<uint32_t>(60 + h.events.outputs[1].size()); };
  const auto page = [&] { return (held() / engine::KvCache::pageTokens + 1) * engine::KvCache::pageTokens; };
  h.model.reservationRoom = [&] { return page() == 352; };
  h.engine.submit(conversationTurn(1, tokensFrom(1), 300));
  h.runUntil("the reply did not complete", [&] { return h.events.usage.contains(1); });
  h.model.reservationRoom = nullptr;
  h.engine.submit(conversationTurn(2, nextTurn(tokensFrom(1), 300), 1));
  h.runUntil("the next turn did not complete", [&] { return h.events.usage.contains(2); });
  require(h.events.starts.back() == 352, "after refused captures the next turn resumed at " +
                                             std::to_string(h.events.starts.back()) + ", not at the reply's last page");
}

// Two replies at the memory wall, decoding side by side, take what frees at once for their captures but not each
// other's recovery point: each next turn, rendering its reply back, resumes at that reply's last page (352).
TEST(TwoRepliesAtTheWallKeepEachOthersStates) {
  AtTheWall wall;
  test::EngineHarness &h = wall.h;
  for (const uint32_t first : {1U, 701U}) {
    EngineRequest turn = conversationTurn(first, tokensFrom(first), 300);
    turn.deadlineMilliseconds = 1e9;
    h.engine.submit(std::move(turn));
  }
  h.runUntil("the replies did not complete",
             [&] { return h.events.usage.contains(1) && h.events.usage.contains(701); });
  for (const uint32_t first : {1U, 701U}) {
    static_cast<void>(wall.converse(first + 1, nextTurn(tokensFrom(first), 300), 1));
    require(h.events.starts.back() == 352, "a reply's next turn resumed at " + std::to_string(h.events.starts.back()));
  }
}

// A reply that captured no state still shows that its conversation renders replies back.
TEST(AReplyWithNoStateShowsItsConversationRendersRepliesBack) {
  for (const bool renderedBack : {true, false}) {
    test::EngineHarness h({.pages = 64});
    h.model.decodeFinishes = false;
    h.model.decodeStateCaptures = false;
    h.serve(conversationTurn(1, tokensFrom(1), 90));
    h.model.decodeStateCaptures = true;
    std::vector<uint32_t> prompt = nextTurn(tokensFrom(1), 90);
    if (!renderedBack)
      std::fill_n(prompt.begin() + 60, 90, 43);
    h.serve(conversationTurn(2, prompt, 90));
    prompt.resize(prompt.size() + 90, 42);
    const uint64_t reply = test::stateAt(h.cache, prompt, 256);
    require(reply, "turn 2's reply kept no state at its last page");
    require(static_cast<bool>(h.cache.checkpointState(reply)) != renderedBack,
            renderedBack ? "a reply rendering back one that captured no state ended as a checkpoint"
                         : "a reply rendering the one before it otherwise ended as an ordinary state");
  }
}

// A block shared by a prompt and its reply does not show that the client renders replies back.
TEST(ABlockSharedWithThePromptShowsNoReplyRenderedBack) {
  for (const bool whole : {false, true}) {
    test::EngineHarness h({.pages = 512});
    h.model.decodeFinishes = false;
    std::vector<uint32_t> prompt = tokensFrom(1, 62);
    for (uint64_t turn = 1; turn <= 6; ++turn) {
      h.serve(conversationTurn(turn, prompt, 90));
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

// Two clients at the wall are judged each by its own chain: the reply of the one that renders replies back ends as an
// ordinary state, the other's as a checkpoint.
TEST(ClientsThatRenderRepliesBackAndOthersAreJudgedApart) {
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

// A turn asked again at the wall, with no SSD tier, resumes at its replay point after others took room.
TEST(ARepeatedTurnResumesAtItsReplayPointAtTheWall) {
  test::EngineHarness h{{.pages = 1024,
                         .pageBytes = 16,
                         .extentPages = 4,
                         .memory = test::FakeMemory::Config{},
                         .limits = {.limitBytes = 1280}}};
  h.model.restoreControl->ready = true;
  h.model.decodeFinishes = false;
  const auto converse = [&](uint64_t id, const std::vector<uint32_t> &prompt, uint32_t output) {
    EngineRequest turn = conversationTurn(id, prompt, output);
    turn.deadlineMilliseconds = 1e9;
    h.engine.submit(std::move(turn));
    h.runUntil("a turn did not complete", [&] { return h.events.usage.contains(id); });
  };
  for (uint64_t id = 100; id < 120; ++id)
    converse(id, std::vector<uint32_t>(72, static_cast<uint32_t>(900 + id)), 1);
  std::vector<uint32_t> first = test::tokensFrom(1, 60);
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

// In a conversation that renders replies back, a reply's last state is ordinary only past the block it shares with its
// prompt, and only once the reply fills a block of its own.
TEST(AReplysLastStateIsOrdinaryOnlyPastTheBlockItSharesWithItsPrompt) {
  std::string failures;
  for (const uint32_t output : {1U, 20U, 33U, 90U}) {
    test::EngineHarness h({.pages = 64});
    h.model.decodeFinishes = false;
    h.serve(conversationTurn(1, tokensFrom(1), 90));
    std::vector<uint32_t> tokens = nextTurn(tokensFrom(1), 90);
    h.serve(conversationTurn(2, tokens, output));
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

// A short reply's last state sits in the block it shares with the prompt: the turn resumes at its replay point.
TEST(ARepeatedTurnAfterAShortReplyResumesAtItsReplayPoint) {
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

// A third prompt that renders a long reply otherwise resumes at the second prompt's replay point, which the reply's end
// kept; a short and then a long reply rendered back resume at the long one's last page.
TEST(ALongReplyRenderedOtherwiseLeavesItsReplayPoint) {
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
                                     ", before the replay point of the turn before it (" + std::to_string(replay) +
                                     ")");
  static_cast<void>(wall.converse(5, nextTurn(fourth, 300), 1));
  const uint32_t lastPage = static_cast<uint32_t>(long_.size() / 32 * 32);
  require(h.events.starts.back() == lastPage, "the turn after a long reply rendered back resumed at " +
                                                  std::to_string(h.events.starts.back()) + ", not at its last page (" +
                                                  std::to_string(lastPage) + ")");
}

// A long reply whose captures past the shared block were refused leaves its last state a checkpoint, and the prompt
// asked again resumes at its replay point.
TEST(ALongRepliesLastStateOnTheSharedBlockIsNoOrdinaryState) {
  test::EngineHarness h({.pages = 64});
  h.model.decodeFinishes = false;
  h.serve(conversationTurn(1, tokensFrom(1), 90));
  std::vector<uint32_t> tokens = nextTurn(tokensFrom(1), 90);
  const size_t prompt = tokens.size();
  h.model.reservationRoom = [&] {
    return (prompt + h.events.outputs[2].size()) / engine::KvCache::pageTokens * engine::KvCache::pageTokens +
               engine::KvCache::pageTokens ==
           192;
  };
  h.serve(conversationTurn(2, tokens, 90));
  h.model.reservationRoom = nullptr;
  tokens.resize(tokens.size() + 90, 42);
  require(prompt == 191 && test::stateAt(h.cache, tokens, 192) && !test::stateAt(h.cache, tokens, 224) &&
              !test::stateAt(h.cache, tokens, 256),
          "fixture: the reply's only capture is not the one at 192");
  require(
      static_cast<bool>(h.cache.checkpointState(test::stateAt(h.cache, tokens, 192))),
      "a 90-token reply whose last state lies at the end of the block it shares with its prompt (192) ended ordinary");
}

// A long reply at the wall ends holding its lane's recovery point, which no growth of the lane takes while other cache
// frees at once, and the next turn resumes there.
TEST(ALongReplyKeepsItsEndStateAtTheWall) {
  test::EngineHarness h({.pages = 256, .extentPages = 1});
  h.storage.budgetPages = 80;
  double now = 1;
  fillToTheWall(h, now);
  std::vector<uint32_t> prompt = test::tokensFrom(1, 97);
  h.model.speculativeCounts[2] = {7, 6};
  h.serve(conversationTurn(2, prompt, 1911));
  require(h.events.usage.at(2).second == 1911 && h.cache.snapshot().stateCache.evictions > 0,
          "fixture: the reply did not complete at the wall");
  h.serve(conversationTurn(3, nextTurn(prompt, 1911), 1));
  require(h.events.starts.back() == 1984,
          "the next turn resumed at " + std::to_string(h.events.starts.back()) + ", not at the long reply's last page");
}

// A lone lane at the wall whose only room is its own recovery point takes it and decodes on.
TEST(ALoneLaneWhoseCheckpointIsTheOnlyRoomDecodesOn) {
  test::EngineHarness h({.pages = 1024,
                         .pageBytes = 16,
                         .extentPages = 4,
                         .memory = test::FakeMemory::Config{},
                         .limits = {.limitBytes = 1100}});
  h.model.offloadTier = OffloadControl::landing();
  h.model.decodeFinishes = false;
  h.model.speculativeCounts[2] = {7, 6};
  std::vector<uint32_t> prompt = test::tokensFrom(1, 97);
  EngineRequest turn = conversationTurn(2, prompt, 1911);
  turn.deadlineMilliseconds = 1e9;
  h.serve(std::move(turn));
  require(h.cache.snapshot().stateCache.checkpointEvictions > 0, "fixture: the lane's checkpoint was not its room");
  require(h.events.failures.empty() && h.engine.snapshot().resourceSuspensions == 0 && h.events.usage.count(2) &&
              h.events.usage.at(2).second == 1911,
          "a lone lane whose only room was its checkpoint did not decode its whole reply");
}

// A capture at a page that holds a kept reply state reuses it: a retry leaves it kept, and a reclaim writes it.
TEST(ReplyCaptureReusesACheckpointAsItIs) {
  test::EngineHarness h({.pages = 512});
  auto [cache, executor, events, engine] = h.parts();
  executor.decodeFinishes = false;
  executor.offloadTier = OffloadControl::landing();
  executor.restoreControl->ready = true;
  double now = 1;
  std::vector<uint32_t> first = test::tokensFrom(1, 97);
  const std::vector<uint32_t> second = nextTurn(first, 2100);
  const auto turn = [&](uint64_t id, const std::vector<uint32_t> &prompt) {
    executor.speculativeCounts[id] = {7, 6};
    engine.submit(conversationTurn(id, prompt, 2100));
  };
  for (const auto &[id, prompt] : {std::pair{uint64_t{1}, first}, std::pair{uint64_t{2}, second}}) {
    turn(id, prompt);
    h.tickUntilIdle(now);
  }
  turn(3, second);
  h.tickUntil(now, "the retry did not reach turn 2's kept state", [&] {
    return !engine.commandInFlight() && std::ranges::any_of(executor.captures, [](const Executor::Capture &capture) {
      return capture.requestId == 3 && capture.tokens == 4320;
    });
  });
  reclaimUpToInUse(h.cache);
  h.tickUntilIdle(now);
  turn(4, nextTurn(second, 2100));
  h.tickUntilIdle(now);
  require(h.events.starts.back() == 4320,
          "a reclaim dropped a kept reply's state that a capture reused as a running reply's");
}

// A capture at a page that holds an opportunistic reply's state leaves it opportunistic.
TEST(RetryLeavesAnOpportunisticReplyOpportunistic) {
  const auto reclaimed = [](uint64_t turns) {
    test::EngineHarness h({.pages = 512});
    auto [cache, executor, events, engine] = h.parts();
    executor.decodeFinishes = false;
    executor.offloadTier = OffloadControl::landing();
    double now = 1;
    std::vector<uint32_t> prompt = test::tokensFrom(1, 97);
    for (uint64_t id = 1; id <= turns; ++id) {
      executor.speculativeCounts[id] = {7, 6};
      engine.submit(conversationTurn(id, prompt, 2100));
      h.tickUntilIdle(now);
    }
    require(std::ranges::any_of(
                executor.captures,
                [&](const Executor::Capture &capture) { return capture.requestId == turns && capture.tokens == 2176; }),
            "a turn did not reach its reply's last page");
    reclaimUpToInUse(h.cache);
    return h.cache.snapshot().stateCache;
  };
  const StateCacheSnapshot alone = reclaimed(1), retried = reclaimed(2);
  require(alone.checkpointEvictions == 1 && retried.checkpointEvictions == alone.checkpointEvictions &&
              retried.checkpointEntries == alone.checkpointEntries && retried.offloads == alone.offloads,
          "a retry's capture made an opportunistic reply's state one a reclaim keeps and writes");
}

// A reply cancelled at the wall leaves its last checkpoint opportunistic: reclaim drops it unwritten.
TEST(EndedReplyCheckpointIsDroppedAtTheWall) {
  test::EngineHarness h({.pages = 64, .extentPages = 1});
  h.storage.budgetPages = 26;
  auto [cache, model, events, engine] = h.parts();
  double now = 1;
  fillToTheWall(h, now);
  std::vector<uint32_t> prompt = test::tokensFrom(1, 97);
  engine.submit(conversationTurn(2, prompt, 1000));
  h.tickUntil(now, "the reply did not cross its pages", [&] { return events.outputs[2].size() >= 200; });
  engine.cancel(2, 0.0);
  h.tickUntilIdle(now);
  const StateCacheSnapshot ended = h.cache.snapshot().stateCache;
  require(ended.checkpointEntries == 1, "the cancelled reply left no checkpoint");
  reclaimUpToInUse(h.cache);
  const StateCacheSnapshot cached = h.cache.snapshot().stateCache;
  require(cached.checkpointEvictions == ended.checkpointEvictions + 1 && cached.checkpointEntries == 0,
          "reclaim wrote an ended reply's checkpoint rather than dropping it");
}

// A prefill's checkpoint is written at the wall, unlike decode's, and a request sharing the prompt resumes there.
TEST(PrefillCheckpointIsWrittenAtTheWall) {
  test::EngineHarness h({.pages = 256, .extentPages = 1, .engine = {.prefillCheckpointTokens = 2048}});
  h.storage.budgetPages = 170;
  auto [cache, model, events, engine] = h.parts();
  h.model.restoreControl->ready = true;
  double now = 1;
  fillToTheWall(h, now);
  std::vector<uint32_t> prompt = test::tokensFrom(1, 5000);
  engine.submit(conversationTurn(2, prompt, 1));
  h.tickUntilIdle(now);
  std::vector<uint32_t> shared(prompt.begin(), prompt.begin() + 4500);
  shared.resize(4700, 9);
  engine.submit(request(3, shared));
  h.tickUntilIdle(now);
  require(events.starts.back() == 2048, "reclaim dropped a prefill checkpoint rather than writing it");
}

// An identical retry resumes from the replay state and publishes no second one inside the generation prompt.
TEST(RetryPublishesNoStateInsideTheGenerationPrompt) {
  for (bool concurrent : {false, true}) {
    test::EngineHarness h({.pages = 32});
    auto [cache, executor, events, engine] = h.parts();
    std::vector<uint32_t> prompt = test::tokensFrom(1, 97);
    for (uint64_t id : {1, 2}) {
      EngineRequest value = request(id, prompt);
      value.generationPromptTokens = 7;
      engine.submit(std::move(value));
      if (!concurrent)
        h.runUntilIdle();
    }
    h.runUntilIdle();
    const auto snapshot = engine.snapshot();
    require(executor.reservationAttempts == 1 && snapshot.junctionMaterializations == 0 &&
                snapshot.resources.stateCache.entries == 1 && events.starts.at(1) == 64,
            "a retry published a state inside the generation prompt");
  }
}

// A shared junction serves the waiter's next turn too, so it also ends before the waiter's generation prompt.
TEST(SharedJunctionEndsBeforeTheGenerationPrompt) {
  test::EngineHarness h({.pages = 64});
  auto [cache, model, events, engine] = h.parts();
  std::vector<uint32_t> prompt = test::tokensFrom(1, 200);
  EngineRequest producer = request(1, prompt);
  // Admitted first, it plans the junction for the waiter's whole prompt.
  producer.priority = RequestPriority::Foreground;
  producer.generationPromptTokens = 7;
  engine.submit(std::move(producer));
  prompt.resize(97);
  EngineRequest waiter = request(2, prompt);
  waiter.generationPromptTokens = 7;
  h.serve(std::move(waiter));
  prompt.resize(93);
  prompt.resize(133, 500);
  h.serve(request(3, prompt));
  require(events.starts.size() == 3 && events.starts[1] == 64 && events.starts[2] == 64,
          "the shared junction was not the waiter's reusable state");
}

TEST(ImageSpansKeyPrefixIdentity) {
  test::EngineHarness h({.pages = 32});
  auto [cache, model, events, engine] = h.parts();
  // Image runs render as one placeholder id: prompts with different images differ in the span digests alone.
  std::vector<uint32_t> prompt(65, 248056);
  const auto pictured = [&](uint64_t id, uint64_t digest) {
    return withImage(request(id, prompt), {8, 16, 8, 8, digest, digest ^ 0xabcdULL});
  };

  h.serve(pictured(1, 0x1111));
  require(events.starts.size() == 1 && events.starts[0] == 0, "image producer unexpectedly hit the cache");
  h.serve(pictured(2, 0x2222));
  require(events.starts.size() == 2 && events.starts[1] == 0, "a different image falsely matched the cached prefix");
  h.serve(pictured(3, 0x1111));
  require(events.starts.size() == 3 && events.starts[2] == 64, "an identical image did not reuse the cached prefix");
  h.serve(request(4, prompt));
  require(events.starts.size() == 4 && events.starts[3] == 0, "a text-only prompt matched an image-keyed prefix");
  require(events.completedCount == 4 && events.failedCount == 0, "image request lifecycle did not complete cleanly");
}

// A request waits first for the only lane, then for its pixels, for which only its deadline wakes the loop.
TEST(WaitingForPixelsEndsTheLaneRetry) {
  for (const bool cancel : {false, true}) {
    test::EngineHarness h({.pages = 128, .shape = [](Executor &m) { m.lanes = 1; }});
    auto text = h.request(1, std::vector<uint32_t>(65, 11));
    text.maxNewTokens = 12;
    h.engine.submit(std::move(text));
    static_cast<void>(h.tick());
    auto image = withImage(h.request(2, std::vector<uint32_t>(65, 248056)), kImage, true);
    const double deadline = image.deadlineMilliseconds;
    h.engine.submit(std::move(image));
    h.runUntil("the first request did not finish", [&] { return h.events.completedCount == 1; });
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
    h.engine.providePixels(2, 0, kPixels);
    h.runUntilIdle();
    require(h.events.pixelRequests.size() == 1 && h.engine.snapshot().completed == (cancel ? 1u : 2u) &&
                h.engine.snapshot().cancelled == (cancel ? 1u : 0u),
            "a pixel frame woke the wrong request");
  }
}

// A higher priority request can take the lane once its pixels arrive.
TEST(AnImageWaitsForPixelsBeforePreempting) {
  test::EngineHarness h({.pages = 128, .shape = [](Executor &m) { m.lanes = 1; }});
  h.model.decodeFinishes = false;
  auto text = h.request(1, std::vector<uint32_t>(65, 11));
  text.priority = RequestPriority::Background;
  text.maxNewTokens = 16;
  h.engine.submit(std::move(text));
  h.runUntil("background decode never began", [&] { return h.events.outputs.contains(1); });
  auto image = withImage(h.request(2, std::vector<uint32_t>(65, 248056)), kImage, true);
  image.priority = RequestPriority::Foreground;
  h.engine.submit(std::move(image));
  h.runUntil("the image never requested its pixels", [&] { return !h.events.pixelRequests.empty(); });
  const auto sent = h.events.outputs.at(1).size();
  h.runUntil("the pixel wait blocked the resident", [&] { return h.events.outputs.at(1).size() > sent; });
  require(!h.engine.snapshot().prioritySuspensions, "a request without pixels preempted the resident");
  h.engine.providePixels(2, 0, kPixels);
  h.runUntilIdle();
  require(h.engine.snapshot().prioritySuspensions == 1 && h.events.completedCount == 2 &&
              h.events.outputs.at(1).size() == 16,
          "the ready image did not run before the background reply finished");
}

// The engine asks once for the pixels of the images past what a request restores, before it takes a lane or a page.
// Pixels of another size or span fail the request; those of one that ended are let go.
TEST(TheEngineAsksForTheImagePixelsItsStartNeeds) {
  test::EngineHarness h({.pages = 32});
  auto [cache, model, events, engine] = h.parts();
  const std::vector<uint32_t> prompt(65, 248056);
  const auto pictured = [&](uint64_t id, bool held, const std::vector<uint32_t> &tokens) {
    return withImage(h.request(id, tokens), kImage, !held);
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

  h.serve(pictured(1, true, prompt));
  require(events.completedCount == 1 && events.starts[0] == 0 && events.pixelRequests.empty(),
          "the image's first request did not run cold on the pixels it held");
  // It needs none.
  h.serve(pictured(2, false, prompt));
  require(events.completedCount == 2 && events.starts[1] == 64 && model.lastRestoredTokens == 64 &&
              events.pixelRequests.empty(),
          "a request without the pixels of a cached image did not start from its prefix");

  EngineRequest salted = pictured(3, false, prompt);
  salted.cacheSalt = {7, 0};
  engine.submit(std::move(salted));
  asks(3, "another salt's request did not ask for the image's pixels before it started");
  engine.providePixels(3, 0, kPixels);
  h.runUntilIdle();
  require(events.completedCount == 3 && events.starts[2] == 0 && events.failures.empty(),
          "the request did not start once its image's pixels were there");

  std::vector<uint32_t> other = prompt;
  other[0] = 7;
  engine.submit(pictured(4, false, other));
  asks(4, "another prompt's request did not ask for the image's pixels before it started");
  engine.providePixels(4, 0, std::vector<uint8_t>(kPixels.size() - 1, 1));
  h.runUntilIdle();
  require(events.failures == std::vector<std::string>{"invalid_image_pixels"} && model.requests.empty() && idle(engine),
          "pixels not of the image's size did not fail the request");
  events.failures.clear();
  engine.providePixels(4, 0, kPixels);
  engine.submit(pictured(5, false, other));
  asks(5, "a request did not ask for the image's pixels again");
  engine.providePixels(5, 1, kPixels);
  h.runUntilIdle();
  require(events.failures == std::vector<std::string>{"invalid_image_pixels"} && events.completedCount == 3,
          "pixels of a span the request does not have did not fail it");
  engine.submit(pictured(6, false, other));
  engine.providePixels(6, 0, kPixels);
  h.runUntilIdle();
  require(events.completedCount == 4 && events.pixelRequests.empty(),
          "pixels that came before the engine asked for them did not spare it the ask");
  const engine::EngineSnapshot counted = engine.snapshot();
  require(counted.submitted == 6 && counted.completed == 4 && counted.failed == 2 && counted.pixelsRequested == 3,
          "the engine did not count the images whose pixels it asked for");

  // A start that finds the vision tower unreadable fails at once and alone; the next image tries it again.
  model.decodeFinishes = false;
  EngineRequest text = h.request(7, {7, 7, 7});
  text.maxNewTokens = 40;
  engine.submit(std::move(text));
  h.runUntil("the text did not start", [&] { return events.outputs.contains(7); });
  other[0] = 8;
  model.visionUnreadable = true;
  engine.submit(pictured(8, true, other));
  h.runUntil("an image waited for a tower that cannot be read", [&] { return events.failedCount == 3; });
  require(events.failures.back() == "vision_unreadable" && !events.failureDetails.back().second &&
              events.completedCount == 4,
          "an unreadable tower did not fail its image before the text ended, or invited a retry");
  model.visionUnreadable = false;
  h.serve(pictured(9, true, other));
  require(events.completedCount == 6 && events.outputs.at(7).size() == 40,
          "the text beside an unreadable tower, or the image after it, did not finish");
}

// A whole transfer is charged before asking, duplicates too, and a slow background sender holds up no foreground.
TEST(PixelStagingBoundsPendingStarts) {
  const std::vector<uint8_t> &pixels = kPixels;
  test::EngineHarness h({.engine = {.pixelStagingBytes = 2 * pixels.size()}});
  auto &engine = h.engine;
  auto &events = h.events;
  const auto submit = [&](uint32_t id, uint32_t count, RequestPriority priority) {
    auto value = h.request(id, std::vector<uint32_t>(97, id));
    value.priority = priority;
    for (uint32_t i = 0; i < count; ++i) {
      auto &span = value.images.emplace_back(kImage);
      span.offset += i * 32;
      span.pixelsOmitted = true;
    }
    engine.submit(std::move(value));
    static_cast<void>(h.tick());
  };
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
  h.runUntil("foreground did not finish beside a partial transfer", [&] { return events.outputs.contains(4); });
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

// The engine asks for all of a video's groups at once; with a tower that takes no video it refuses them.
TEST(VideoTowerStagesAWholeVideo) {
  constexpr uint64_t video = 600ULL * 256 * 56 * 56 * 3;
  for (const uint32_t videoPool : {2U, 0U}) {
    test::EngineHarness h(
        {.engine = {.imagePatchPixels = 14, .pixelStagingBytes = engine::pixelStagingFor(videoPool, video)}});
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
TEST(AskedPixelsTakeTheirImagesPlaces) {
  for (const uint32_t early : {0U, 1U}) {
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
    // Image i's pixels hold i + 1.
    const auto provide = [&](uint32_t image) {
      h.engine.providePixels(1, image, std::vector<uint8_t>(bytes, uint8_t(image + 1)));
    };
    provide(early);
    for (uint32_t tick = 0; tick < 4; ++tick)
      static_cast<void>(h.tick());
    require(h.model.beginAttempts == 0, "the start began with one of the two images it asked for");
    provide(1 - early);
    h.runUntilIdle();
    std::vector<uint8_t> expected(bytes, 1);
    expected.resize(2 * bytes, 2);
    require(h.events.completedCount == 1 && h.model.lastImagePixels == expected,
            "the start did not hold its images' pixels in span order where image " + std::to_string(early) +
                "'s came first");
  }
}

// A request whose prefix holds an image but no state asks for its pixels before it takes any memory.
TEST(ACutCaptureLeavesAnOmittedImageItsPixelsToAskFor) {
  test::EngineHarness h(
      {.pages = 64, .pageBytes = 16, .memory = test::FakeMemory::Config{}, .limits = {.limitBytes = 1 << 20}});
  h.model.reservationRoom = [] { return false; };
  const std::vector<uint32_t> prompt(65, 248056);
  h.serve(withImage(h.request(1, prompt), kImage));
  require(h.events.completedCount == 1 && h.engine.snapshot().resources.stateCache.entries == 0,
          "the prompt's state was captured");
  const uint64_t held = h.memory->total();
  const uint32_t pages = h.engine.snapshot().resources.pool.pagesAllocated;
  h.engine.submit(withImage(h.request(2, prompt), kImage, true));
  for (uint32_t tick = 0; tick < 4; ++tick)
    static_cast<void>(h.tick());
  require(h.events.pixelRequests == std::vector<std::pair<uint64_t, std::vector<uint32_t>>>{{2, {0}}} &&
              h.model.requests.empty() && h.governor->ledger().claims().empty() && h.memory->total() == held &&
              h.engine.snapshot().resources.pool.pagesAllocated == pages &&
              h.engine.snapshot().resources.pool.pagesActive == 0,
          "a request without its image's pixels took memory where no prefix held the image");
  h.engine.providePixels(2, 0, kPixels);
  h.runUntilIdle();
  require(h.events.completedCount == 2 && h.events.failures.empty() && h.events.starts.back() == 0,
          "the request did not run once its image's pixels were there");
}

// A request without an image's pixels waits for another's prefill of the prefix they share, as one with them does.
TEST(AWaiterWithoutAnImagesPixelsStartsFromTheSharedPrefix) {
  ImageSpan a{40, 16, 8, 8, 0x1111, 0x2222};
  const ImageSpan b{200, 16, 8, 8, 0x3333, 0x4444};
  const ImageSpan c{200, 16, 8, 8, 0x5555, 0x6666};
  test::EngineHarness h({.pages = 64});
  auto [cache, model, events, engine] = h.parts();
  EngineRequest producer = request(1, std::vector<uint32_t>(289, 248056));
  producer.images = {a, b};
  producer.imagePixels.assign(2 * a.pixelBytes(splash::ops::kImagePatchPixels), 1);
  EngineRequest waiter = request(2, std::vector<uint32_t>(289, 248056));
  a.pixelsOmitted = true;
  waiter.images = {a, c};
  waiter.imagePixels.assign(c.pixelBytes(splash::ops::kImagePatchPixels), 1);
  engine.submit(std::move(producer));
  engine.submit(std::move(waiter));
  static_cast<void>(h.tickAt(0));
  require(model.requests.size() == 1 && engine.snapshot().scheduler.waitingPrefix == 1,
          "the request without the image's pixels did not wait for the shared prefix");
  h.runUntilIdle();
  require(events.starts.size() == 2 && events.starts[1] == 192 && events.completedCount == 2 && events.failedCount == 0,
          "the request without the image's pixels did not start from the shared prefix");
}

// Token-identical prompts share their prefix up to the block where the first image that differs starts.
TEST(SharedPrefillBoundaryStopsAtTheFirstDifferentImage) {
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
    auto [cache, model, events, engine] = h.parts();
    const auto withImages = [](uint64_t id, const std::vector<ImageSpan> &images) {
      EngineRequest result = request(id, std::vector<uint32_t>(289, 248056));
      result.images = images;
      for (const ImageSpan &image : images)
        result.imagePixels.resize(result.imagePixels.size() + image.pixelBytes(splash::ops::kImagePatchPixels), 1);
      return result;
    };
    engine.submit(withImages(1, shape.producer));
    engine.submit(withImages(2, shape.waiter));
    static_cast<void>(h.tickAt(0));
    require(model.requests.size() == 1 && engine.snapshot().scheduler.waitingPrefix == 1,
            "the later request did not wait for the shared prefix");
    h.runUntilIdle();
    require(events.starts.size() == 2 && events.starts[1] == shape.shared &&
                model.prefillRows == 289 + 289 - shape.shared && events.completedCount == 2,
            "the shared prefix did not end at the block of the first different image");
  }
}

// One prefill chunk that every caller's prompt shares, then 65 tokens of `token`, whose replay state lands at 2112.
std::vector<uint32_t> branchPrompt(uint32_t token) {
  std::vector<uint32_t> prompt = test::tokensFrom(1, model::ExecutionLimits::prefillTokenBudget);
  prompt.resize(prompt.size() + 65, token);
  return prompt;
}

// A request branching off a cached conversation publishes the junction at the branch point, then its own replay state.
TEST(OneRequestPublishesJunctionAndLatestReplayState) {
  test::EngineHarness h({.pages = 256, .lanes = 1});
  Executor &executor = h.model;
  engine::Engine &engine = h.engine;

  engine.submit(request(5, branchPrompt(777)));
  h.runUntilIdle();
  engine.submit(request(6, branchPrompt(888)));
  h.runUntilIdle();

  const DraftContextPlan &plan = executor.plans.at(6);
  const auto snapshot = engine.snapshot();
  require(plan.boundaries.size() == 3 && plan.boundaries[0].boundary == 2048 && plan.boundaries[1].boundary == 2112 &&
              plan.boundaries[2].boundary == 2113,
          "junction, latest replay state, and active end were not ordered");
  require(executor.reservations == 3 && snapshot.junctionMaterializations == 1 &&
              snapshot.replayStatePublications == 2 && snapshot.resources.stateCache.entries == 3,
          "one request did not retain both sparse composite states");
}

// A junction is planned only where it saves a later request at least a draft window of prefill.
TEST(LazyJunctionNeedsADraftWindowOfGain) {
  test::EngineHarness h({.pages = 256, .lanes = 1});
  auto [cache, executor, events, engine] = h.parts();
  std::vector<uint32_t> shared = test::tokensFrom(1, 2112);
  // The shared prefix, then 161 tokens of the conversation's own from `first` on: its replay state lands at 2272.
  const auto conversation = [&](uint32_t first) {
    std::vector<uint32_t> prompt = shared;
    prompt.resize(shared.size() + 161);
    std::iota(prompt.begin() + shared.size(), prompt.end(), first);
    return prompt;
  };
  const std::vector<uint32_t> cached = conversation(10'000);
  h.serve(request(1, cached));
  h.serve(request(2, conversation(20'000)));
  require(engine.snapshot().junctionMaterializations == 1,
          "a branch off the cached conversation did not publish its junction");
  const uint32_t restored = executor.restored;
  h.serve(request(3, conversation(30'000)));
  require(executor.restored == restored + 2112 && events.starts.back() == 2112,
          "a third branch did not resume from the junction");
  // This one branches 96 tokens past the junction, where the cached one goes on to its state.
  std::vector<uint32_t> follower = cached;
  std::iota(follower.begin() + shared.size() + 96, follower.end(), 40'000);
  h.serve(request(4, follower));
  const auto &boundaries = executor.plans.at(4).boundaries;
  require(events.starts.back() == 2112 &&
              std::none_of(boundaries.begin(), boundaries.end(),
                           [](const DraftBoundaryPlan &boundary) { return boundary.boundary == 2112 + 96; }) &&
              engine.snapshot().junctionMaterializations == 1,
          "a branch point 96 tokens past the resumed state planned a junction");
}

// Buffers refused for the replay state come from the least recently used state, not the junction just published.
TEST(LatestReplayDenialRecyclesOlderStateNotTheJunction) {
  GovernedHost host;
  test::EngineHarness h({.pages = 256, .engine = host.connect({}), .lanes = 1});
  auto [resources, executor, events, engine] = h.parts();

  h.serve(request(70, std::vector<uint32_t>(65, 7000)));
  h.serve(request(7, branchPrompt(777)));
  const auto older = resources.snapshot();
  require(older.stateCache.entries == 2 && older.stateCache.evictions == 0,
          "older unrelated state was not left in the cache");

  engine.submit(request(8, branchPrompt(888)));
  require(h.tickAt(1) && h.tickAt(2), "request did not publish its junction state");
  require(engine.snapshot().junctionMaterializations == 1 && resources.snapshot().stateCache.entries == 3,
          "lazy junction was not materialized in the first command");
  // While the engine may not grow, the replay state's buffers recycle a state and take none of the free pages.
  host.pause(true);
  executor.deniedReservations = 1;
  h.runUntilIdle();
  host.pause(false);

  const DraftContextPlan &plan = executor.plans.at(8);
  const auto snapshot = engine.snapshot();
  require(plan.boundaries.size() == 3 && plan.boundaries[0].boundary == 2048 && plan.boundaries[1].boundary == 2112 &&
              plan.boundaries[2].boundary == 2113,
          "the plan did not keep its boundaries");
  require(executor.deniedReservations == 0 && snapshot.recycledStatePublications == 1 &&
              snapshot.replayStatePublications == 3 && snapshot.replayStatePublicationFailures == 0 &&
              snapshot.resources.stateCache.evictions == 1 && snapshot.resources.stateCache.entries == 3,
          "latest-state denial did not recycle exactly one older state");

  // Another branch resumes from the junction, while the recycled prompt publishes its replay state again.
  const uint32_t restored = executor.restored;
  h.serve(request(9, branchPrompt(999)));
  require(executor.restored == restored + 2048 && events.starts.back() == 2048,
          "latest-state denial discarded the independent junction state");
  h.serve(request(71, std::vector<uint32_t>(65, 7000)));
  require(events.starts.back() == 0 && engine.snapshot().replayStatePublications == 5 &&
              engine.snapshot().junctionMaterializations == 1,
          "recycled state was not the older unrelated one");
}

TEST(CancellationAfterJunctionDiscardsLaterState) {
  test::EngineHarness h({.pages = 256, .lanes = 1});
  Executor &executor = h.model;
  engine::Engine &engine = h.engine;

  engine.submit(request(9, branchPrompt(777)));
  h.runUntilIdle();
  engine.submit(request(10, branchPrompt(999)));
  require(h.tickAt(1) && h.tickAt(2), "request did not publish its first sparse state");
  const auto published = engine.snapshot();
  require(published.resources.stateCache.entries == 2 && published.junctionMaterializations == 1 &&
              executor.reservationAttempts == 2,
          "junction publication did not land in the first command");
  engine.cancel(10, 0.0);
  h.runUntilIdle();
  // The 2112 boundary goes with the lane, uncounted, and the junction state stays cached.
  const auto cancelled = engine.snapshot();
  require(executor.reservationAttempts == 2 && cancelled.resources.stateCache.entries == 2 &&
              cancelled.resources.stateCache.publications == 2 && cancelled.replayStatePublications == 1 &&
              cancelled.replayStatePublicationFailures == 0 && cancelled.cancelled == 1 && executor.requests.empty() &&
              cancelled.resources.activeRequests == 0,
          "cancellation leaked or removed the wrong sparse state");
}

// With no cached state to recycle, a shared prefill's junction makes room from another conversation's cached KV.
TEST(SharedJunctionPublishesFromCachedKv) {
  GovernedHost host;
  test::EngineHarness h({.pages = 64, .engine = host.connect({})});
  test::TestKvStorage &storage = h.storage;
  auto [resources, executor, events, engine] = h.parts();
  // Another conversation's KV, with no state, fills two whole extents.
  resources.beginRequest(900);
  require(resources.ensureTokens(900, 256).granted(), "the other conversation got no pages");
  resources.publishCommittedBlocks(900, std::vector<uint32_t>(257, 6), 256, {});
  resources.endRequest(900);
  // Only a released extent gives memory for a state's buffers: until one is, each attempt asks for one state's buffers,
  // which the limit leaves no room for.
  const uint32_t releases = storage.releasedExtents;
  executor.reservationRoom = [&] { return storage.releasedExtents > releases || static_cast<bool>(host.reserve(64)); };
  host.leaveRoom(0);
  for (uint32_t id = 1; id <= 2; ++id) {
    std::vector<uint32_t> prompt(193, 7);
    std::fill(prompt.begin() + 160, prompt.end(), id + 10);
    engine.submit(request(id, prompt));
  }
  h.runUntilIdle();
  const auto snapshot = engine.snapshot();
  require(snapshot.junctionMaterializations == 1 && snapshot.junctionMaterializationFailures == 0 &&
              storage.releasedExtents > releases && executor.restored == 160 && executor.prefillRows == 193 + 33 &&
              events.completedCount == 2,
          "the shared junction did not make room from cached KV");
}

// Ticks at 1 to 6 ms: the initial mask, the first token, then the first cycle's overlapped verify.
void advanceToOverlappedVerify(test::EngineHarness &h, uint64_t requestId) {
  auto [cache, executor, events, engine] = h.parts();
  require(h.tickAt(1) && h.tickAt(2), "constrained request did not reach its initial mask");
  require(events.maskRequests.size() == 1 && events.maskRequests[0].first == requestId &&
              events.maskRequests[0].second.empty(),
          "initial constrained mask request is malformed");
  const std::array<uint32_t, 1> initialMask{1};
  engine.provideMask(requestId, initialMask, {});
  // Its first token is selected, then its first cycle drafts.
  require(h.tickAt(3) && h.tickAt(4) && h.tickAt(5) && h.tickAt(6),
          "constrained request did not launch overlapped verification");
  require(engine.commandInFlight() && executor.overlap && events.maskRequests.size() == 2 &&
              events.maskRequests[1].first == requestId && events.maskRequests[1].second.size() == 8,
          "target forward did not retain its batch while requesting a mask");
}

// Past its first token a constrained lane decodes in an unconstrained one's command, which asks for its mask alone.
TEST(ConstrainedLaneSharesDecodeCommand) {
  test::EngineHarness h({.pages = 8, .lanes = 2});
  auto [cache, executor, events, engine] = h.parts();
  executor.decodeFinishes = false;

  engine.submit(constrainedRequest(1, 100'000));
  engine.submit(request(2, {2}, {.output = 100, .deadline = 100'000}));
  double now = 1;
  h.tickUntil(now, "the constrained prompt did not ask for its first mask",
              [&] { return events.maskRequests.size() == 1; });
  const std::array<uint32_t, 1> mask{1};
  engine.provideMask(1, mask, {});
  h.tickUntil(now, "the constrained lane's first cycle did not ask for its verify mask",
              [&] { return events.maskRequests.size() == 2; });
  require(engine.commandInFlight() && executor.overlap && executor.overlap->requestId == 1 &&
              events.maskRequests[1].first == 1,
          "the shared command did not wait for the constrained lane's mask");
  const uint32_t provided = executor.providedMasks;
  const size_t unconstrainedTokens = events.outputs[2].size();
  engine.provideMask(2, mask, {});
  require(executor.providedMasks == provided && events.failedCount == 0,
          "a mask for the lane that asked for none reached the model");
  engine.provideMask(1, mask, {});
  require(h.tickAt(now++) && !engine.commandInFlight() && events.outputs[1] == std::vector<uint32_t>{42} &&
              events.outputs[2].size() > unconstrainedTokens &&
              engine.snapshot().scheduler.decodeBatchesByWidth[1] != 0,
          "the constrained lane's mask did not complete the command for both lanes");
  for (const uint64_t id : {1, 2})
    engine.cancel(id, 0.0);
  h.tickUntilIdle(now);
  require(events.failedCount == 0, "a lane failed");
}

// A command's engine cycle runs from the previous command's retirement while the engine stays busy, and from its plan
// after a tick that found nothing to do.
TEST(DecodeCycleCoversHostWork) {
  test::EngineHarness h({.pages = 8, .lanes = 1});
  auto [cache, executor, events, engine] = h.parts();
  executor.decodeFinishes = false;

  engine.submit(request(1, {1}, {.output = 2}));
  // Each command is planned 5 ms after the previous one retires and retires 10 ms after its plan.
  for (double now : {10.0, 20.0, 25.0, 35.0, 40.0, 50.0})
    require(h.tickAt(now), "the greedy request stalled");
  using Cycles = std::vector<std::pair<WorkKind, double>>;
  require(events.completedCount == 1 &&
              events.cycles == Cycles{{WorkKind::Prefill, 10.0}, {WorkKind::Decode, 15.0}, {WorkKind::Decode, 15.0}},
          "back-to-back commands were not timed from retirement to retirement");
  require(!h.tickAt(60.0), "a finished request kept the engine busy");

  engine.submit(constrainedRequest(2));
  require(h.tickAt(100.0) && h.tickAt(110.0) && events.maskRequests.size() == 1 && !h.tickAt(130.0),
          "a lane waiting for its first mask kept the engine busy");
  const std::array<uint32_t, 1> mask{1};
  engine.provideMask(2, mask, {});
  require(h.tickAt(140.0) && h.tickAt(150.0) && events.cycles.back() == std::pair{WorkKind::Decode, 10.0},
          "a decode planned after an idle tick was not timed from its plan");
}

// A constrained prompt asks for its first mask when its prefill completes and takes no decode slot until it arrives; a
// plan of its own then selects its first token.
TEST(ConstrainedPrefillRequestsMaskWithoutDecodeSlot) {
  test::EngineHarness h({.pages = 8, .lanes = 1});
  auto [cache, executor, events, engine] = h.parts();

  engine.submit(constrainedRequest(1));
  require(h.tickAt(1) && h.tickAt(2) && events.maskRequests.size() == 1 && events.maskRequests[0].first == 1 &&
              events.maskRequests[0].second.empty(),
          "the prefill completion did not ask for the first mask");
  require(events.cycles == std::vector<std::pair<WorkKind, double>>{{WorkKind::Prefill, 1.0}},
          "the first mask cost a command");
  for (double now = 3; now < 10; ++now)
    require(!h.tickAt(now) && !engine.commandInFlight(), "a decode plan ran before the first mask arrived");
  const std::array<uint32_t, 1> mask{1};
  engine.provideMask(1, mask, {});
  require(h.tickAt(10) && h.tickAt(11) && events.emitted == 0 && events.cycles.back().first == WorkKind::Decode &&
              !executor.overlap,
          "the first token's selection drafted or emitted a token");
  require(h.tickAt(12) && executor.overlap && engine.commandInFlight(), "the first draft did not follow the selection");
}

TEST(ConstraintMaskWaitHonorsCancelAndDeadline) {
  {
    test::EngineHarness h({.pages = 8, .lanes = 1});
    auto [cache, executor, events, engine] = h.parts();
    engine.submit(constrainedRequest(201));
    advanceToOverlappedVerify(h, 201);
    engine.cancel(201, 0.0);
    const std::array<uint32_t, 1> lateMask{1};
    engine.provideMask(201, lateMask, {});
    engine.failRequest(201, LaneOutcome::InvalidMask, "late mask");
    require(executor.overlap->abandoned && h.tickAt(7) && idle(engine) && events.completedCount == 1 &&
                events.failedCount == 0 && events.emitted == 0,
            "cancelled mask wait left an active scheduler batch");
  }

  {
    test::EngineHarness h({.pages = 8, .lanes = 1});
    auto [cache, executor, events, engine] = h.parts();
    engine.submit(constrainedRequest(202, 100.0));
    advanceToOverlappedVerify(h, 202);
    require(h.tickAt(100.0) && executor.overlap->abandoned && idle(engine) && events.failedCount == 1,
            "deadline did not terminate an in-flight host mask wait");
  }
}

// A verify mask left unanswered fails its request alone once the limit passes; a mask that comes later is ignored, and
// the lane goes to the request waiting for it.
TEST(UnansweredVerifyMaskFailsOnlyItsRequest) {
  test::EngineHarness h({.pages = 8, .lanes = 1});
  auto [cache, executor, events, engine] = h.parts();
  engine.submit(constrainedRequest(203, 100'000.0));
  // The verify mask is requested at tick 6.
  advanceToOverlappedVerify(h, 203);
  engine.submit(request(204, {2}));
  static_cast<void>(h.tickAt(5005.0));
  require(engine.commandInFlight() && !executor.overlap->abandoned && events.failedCount == 0,
          "a verify mask wait ended before its limit");
  // The command still runs after the limit, so a late mask finds the request in flight.
  executor.overlap->held = true;
  require(h.tickAt(5006.0) && engine.commandInFlight() && executor.overlap->abandoned && events.failedCount == 0,
          "an unanswered verify mask wait did not end at its limit");
  const std::array<uint32_t, 1> lateMask{1};
  engine.provideMask(203, lateMask, {});
  require(!executor.overlap->provided, "a verify mask that came after the limit reached the model");
  executor.overlap->held = false;
  require(h.tickAt(5007.0) && !engine.commandInFlight() &&
              events.failures == std::vector<std::string>{"mask_timeout"} && events.failureDetails.front().second &&
              events.emitted == 0 && events.completedCount == 0,
          "an unanswered verify mask did not fail its request as retryable");
  require(h.tickAt(5008.0) && events.startIds.back() == 204,
          "the timed-out request's lane did not go to the waiting request");
  h.runUntilIdle();
  require(events.completedCount == 1 && events.failedCount == 1,
          "the waiting request did not complete after the mask timeout");
}

// An initial mask left unanswered fails its request at the limit, which the next wakeup names.
TEST(UnansweredInitialMaskFails) {
  for (const bool answered : {false, true}) {
    test::EngineHarness h({.pages = 8, .lanes = 1});
    auto [cache, executor, events, engine] = h.parts();
    engine.submit(constrainedRequest(205, 100'000.0));
    require(h.tickAt(1) && h.tickAt(2) && events.maskRequests.size() == 1,
            "constrained request did not reach its initial mask");
    require(engine.nextWakeupMilliseconds() == 5002.0, "the initial mask wait did not schedule its limit");
    if (answered) {
      const std::array<uint32_t, 1> initialMask{1};
      engine.provideMask(205, initialMask, {});
      require(engine.nextWakeupMilliseconds() == 100'000.0 && h.tickAt(5002.0) && events.failedCount == 0,
              "an answered initial mask kept its limit");
      continue;
    }
    static_cast<void>(h.tickAt(5001.0));
    require(events.failedCount == 0, "an initial mask wait ended early");
    require(h.tickAt(5002.0) && events.failures == std::vector<std::string>{"mask_timeout"} &&
                events.failureDetails.front().second && executor.requests.empty() && idle(engine),
            "an unanswered initial mask did not fail its request");
  }
}

TEST(DecodeNearContextCeilingCoversVerifyRows) {
  test::EngineHarness h({.pages = 8, .engine = {.maxContext = 64}, .lanes = 1});
  auto [cache, executor, events, engine] = h.parts();
  executor.decodeFinishes = false;

  // prompt + max_tokens fill a context of whole pages; the last cycles store verify rows past the logical ceiling.
  h.serve(request(10, std::vector<uint32_t>(57, 10), {.output = 7}));
  require(events.completedCount == 1 && events.failedCount == 0 && events.emitted == 7,
          "decode at the context ceiling lost its verify-row page coverage");
}

TEST(ExpiredMaskWaitFinalizesWhileAnotherCommandRuns) {
  test::EngineHarness h({.pages = 8, .lanes = 2});
  auto [cache, executor, events, engine] = h.parts();

  engine.submit(constrainedRequest(300, 100.0));
  require(h.tickAt(1) && h.tickAt(2), "constrained request did not reach its initial mask wait");
  require(events.maskRequests.size() == 1, "initial mask was not requested");

  executor.holdDecodeUntil = std::make_shared<std::atomic<bool>>(false);
  engine.submit(request(301, {2}));
  require(h.tickAt(5) && h.tickAt(6) && h.tickAt(7) && engine.commandInFlight(),
          "peer decode command was not held in flight");

  // The waiting request expires while the peer's command runs and is finalized now; its late mask finds none.
  require(h.tickAt(150.0) && events.failedCount == 1 && engine.commandInFlight(),
          "expired mask wait was not finalized behind an in-flight command");
  *executor.holdDecodeUntil = true;
  for (double now = 151.0; now < 160.0 && !idle(engine); ++now)
    static_cast<void>(h.tickAt(now));
  require(idle(engine) && events.completedCount == 1 && events.failedCount == 1,
          "peer request did not complete after the expired wait was removed");
}

TEST(OrdinaryInFlightDeadlineDrainsWithoutPublishingOrOutput) {
  for (WorkKind heldKind : {WorkKind::Prefill, WorkKind::Decode}) {
    test::EngineHarness h({.pages = 8, .lanes = 1});
    auto [resources, executor, events, engine] = h.parts();
    auto released = std::make_shared<std::atomic<bool>>(false);
    if (heldKind == WorkKind::Prefill)
      executor.holdPrefillUntil = released;
    else
      executor.holdDecodeUntil = released;
    engine.submit(request(310, std::vector<uint32_t>(65, 310), {.deadline = 100}));
    // One command prefills the prompt, capturing its replay point at 64.
    const uint32_t launchTick = heldKind == WorkKind::Prefill ? 1 : 3;
    for (uint32_t tick = 1; tick <= launchTick; ++tick)
      require(h.tickAt(tick), "request did not launch the held command");
    require(engine.commandInFlight(), "test command did not remain in flight");
    const auto before = resources.snapshot();
    require(h.tickAt(100) && engine.commandInFlight() && executor.requests.size() == 1 && events.failedCount == 0 &&
                resources.snapshot().pool.pagesActive == before.pool.pagesActive,
            "ordinary deadline released resources owned by in-flight Metal");
    require(engine.nextWakeupMilliseconds() == 1100.0 && !h.tickAt(101),
            "expired in-flight request lost its bounded health wakeup");
    engine.cancel(310, 0.0); // A later cancel must not replace the deadline failure.
    *released = true;
    // A held prefill expires with the state it captured; a held decode follows the prefill that published it.
    require(h.tickAt(102) && idle(engine) && events.failedCount == 1 &&
                events.failures.front() == "deadline_exceeded" &&
                events.failureDetails.front().first == "request deadline exceeded" && events.completedCount == 0 &&
                events.emitted == 0 && executor.captures.size() == 1 && executor.requests.empty(),
            "expired ordinary command emitted output or lost its deadline");
    const auto after = resources.snapshot();
    require(after.stateCache.publications == before.stateCache.publications &&
                after.pool.pagesPrefix == before.pool.pagesPrefix && after.pool.pagesActive == 0 &&
                after.activeRequests == 0,
            "expired ordinary command published cache state or leaked resources");
  }
}

TEST(StalledSuspensionFailsWithCapacity) {
  test::EngineHarness h({.pages = 8, .lanes = 2});
  test::TestKvStorage &storage = h.storage;
  auto [cache, executor, events, engine] = h.parts();
  executor.kvGrowthBlocked = &storage.growthBlocked;
  executor.unblockGrowthOnSuspend = false;

  storage.growthBlocked = true;
  engine.submit(request(60, {60}));
  engine.submit(request(61, {61}));
  require(h.tickAt(1.0) && h.tickAt(2.0) && executor.suspensions == 1 && events.capacityExhaustedCount == 1,
          "preemption did not identify that the remaining singleton cannot fit");

  // Nothing completes between suspension and retry, so the suspended lane fails at its resume, not in rotation.
  for (double now = 102.0; now < 140.0 && !idle(engine); ++now)
    static_cast<void>(h.tickAt(now));
  require(idle(engine) && events.capacityExhaustedCount == 2 && engine.snapshot().resourceSuspensions == 1 &&
              engine.snapshot().resourceResumptions == 0 && executor.prefillRows == 0,
          "stalled suspension did not converge to a capacity failure");
  const std::string &message = events.failureDetails.back().first;
  require(message.find(", a Resident lane of ") != std::string::npos &&
              message.find(" tokens at its resume, ") != std::string::npos,
          "the suspended lane did not fail naming its lane at its resume: " + message);
}

TEST(TerminalAnchorWithoutKvIsNotCached) {
  for (uint32_t withoutKv : {1U, 0U}) {
    test::EngineHarness h({.pages = 8, .lanes = 1});
    auto [resources, executor, events, engine] = h.parts();
    executor.decodeTokensWithoutKv = withoutKv;

    // 31 prompt tokens plus the emitted token complete one Page32 block only when that token has a stored KV row.
    h.serve(request(70, std::vector<uint32_t>(31, 70)));
    require(events.completedCount == 1 && events.emitted == 1, "terminal anchor request did not complete");
    require(resources.snapshot().pool.pagesPrefix == (withoutKv ? 0U : 1U),
            "token without a KV row changed the cached block count");
  }
}

// The starvation tests tick every 100 ms, a command ending at the tick after it starts, so a request waits at most 10 s
// and a step: the tick that promotes it, the command in flight and its own.
constexpr double kStarvation = 10'000.0;
constexpr double kStarvationStep = 400.0;

// A Starving's harness options: `lanes` lanes, and with
// `starvationMilliseconds` above zero a scheduler that promotes on that
// interval instead of the engine's default (HarnessOptions.engine).
test::HarnessOptions starvingHarness(uint32_t lanes, double starvationMilliseconds) {
  test::HarnessOptions options{
      .pages = 512,
      .shape = [lanes](Executor &shape) { shape.maximumLanes = shape.lanes = lanes; }};
  if (starvationMilliseconds > 0.0)
    options.engine.scheduling.starvationMilliseconds = starvationMilliseconds;
  return options;
}

struct Starving final {
  // `lanes`: the lanes the engine runs; `starvationMilliseconds`, above zero,
  // the interval the config gives the scheduler in place of its default.
  explicit Starving(uint32_t lanes = model::ExecutionLimits::defaultLanes,
                    double starvationMilliseconds = 0.0)
      : h(starvingHarness(lanes, starvationMilliseconds)) {
    h.model.decodeFinishes = false;
    h.model.firstTokens = true;
    h.model.decodeTokens = 2;
  }
  // A constrained request selects each token under a mask the test answers.
  double submit(uint64_t id, RequestPriority priority, uint32_t output = 1'000'000, bool constrained = false,
                uint32_t prompt = 40) {
    auto value = request(id, std::vector<uint32_t>(prompt, static_cast<uint32_t>(id)),
                         {.output = output, .deadline = 1e9, .priority = priority});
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
  // When the request's tokens went out: its prefill's first one, then each decode step's.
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

// Beside an endless Foreground lane a Normal request starts once it starved 10 s, then progresses every 10 s.
TEST(NormalStarvationUnderForegroundIsBounded) {
  Starving s;
  s.submit(1, RequestPriority::Foreground);
  s.runFor(1'000.0, [&] { return !s.progress(1).empty(); });
  const double arrived = s.submit(2, RequestPriority::Normal);
  s.runFor(45'000.0);
  const std::vector<double> &progress = s.progress(2);
  require(!progress.empty(), "the Normal request made no progress in 45 s beside a Foreground lane");
  require(progress.front() - arrived >= kStarvation, "the Normal request ran beside the Foreground lane after " +
                                                         std::to_string((progress.front() - arrived) / 1000.0) +
                                                         " s, before it had starved 10 s");
  const double longest = s.longestWait(2, arrived);
  require(longest <= kStarvation + kStarvationStep && progress.size() >= 4,
          "the Normal request went " + std::to_string(longest / 1000.0) + " s without progress beside a " +
              "Foreground lane, past 10 s and a step, and made progress " + std::to_string(progress.size()) +
              " times in 45 s");
  require(s.h.longestDecodeGap(1) <= 2 * kStarvationStep,
          "the Foreground lane waited " + std::to_string(s.h.longestDecodeGap(1)) + " ms for a starved request");
}

// A Background request that makes progress is not promoted, and one that arrives beside it starts at once.
TEST(AProgressingRequestIsNotPromoted) {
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

// Beside an endless Foreground lane a Background request is promoted twice and progresses every 20 s.
TEST(AStarvedBackgroundRequestIsPromoted) {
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

// A promoted Background request still yields its lane as Background, before the Normal one.
TEST(AStarvedRequestYieldsItsLaneAsItsOwnPriority) {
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
  executor.refuseBeside(3, 2);
  s.submit(3, RequestPriority::Normal);
  s.runFor(1'000.0, [&] { return !s.progress(3).empty() && !executor.resumedPrompts.empty(); });
  require(!s.progress(3).empty() && s.h.engine.snapshot().prioritySuspensions == 1 &&
              executor.resumedPrompts.size() == 1 && executor.resumedPrompts.front().front() == 2,
          "a Normal start refused memory did not suspend the starved Background lane to run");
  for (const uint64_t id : {1, 2, 3})
    s.h.engine.cancel(id, 0.0);
  s.h.runUntilIdle();
}

// A request starves only while work above the priority it is scheduled at runs: a wait among equals does not count.
TEST(AWaitAmongEqualsIsNotStarvation) {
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

// Work above a starved request counts while it waits for its mask, and the tick between two loses nothing.
TEST(AStarvedRequestCountsTheMaskWaitsAboveIt) {
  constexpr double kMaskWait = 1'000.0;
  Starving s(1);
  Events &events = s.h.events;
  uint64_t next = 10;
  s.submit(next, RequestPriority::Foreground, 2, true);
  const double arrived = s.submit(1, RequestPriority::Normal);
  // Each request's first mask is answered 1 s after it asks, its later ones at once.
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
  // It starts within 10 s, the tick after each request that ended, the request holding the lane and its own start.
  const double waited = s.progress(1).front() - arrived;
  require(waited >= kStarvation && waited <= kStarvation + 100.0 * double(next - 10) + longest + kStarvationStep &&
              next > 12,
          "the Normal request behind constrained Foreground requests of up to " + std::to_string(longest) +
              " ms started after " + std::to_string(waited / 1000.0) +
              " s, not once it had starved 10 s and the request holding the lane ended");
}

// The tick between two requests above a starved one, which finds none of them in service, costs it nothing.
TEST(BackToBackRequestsAboveStillPromoteAStarvedOne) {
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
  require(s.progress(1).size() > decoded,
          "the Normal lane did not decode in 30 s beside back-to-back Foreground requests");
  // It decodes within 10 s, the tick after each request that ended and a step.
  const double waited = s.progress(1)[decoded] - from;
  require(waited >= kStarvation && waited <= kStarvation + 100.0 * double(next - 10) + kStarvationStep && next > 11,
          "the Normal lane beside back-to-back Foreground requests decoded again after " +
              std::to_string(waited / 1000.0) + " s, not once it had starved 10 s and a step");
}

// A start takes a lane from a resident below its own priority, whatever promoted start is ordered before it and whether
// its prompt joins that one's command or not.
TEST(AStartBehindAPromotedOneTakesALaneBelowIt) {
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
                " tokens behind a promoted Background start waiting for a lane did not take a Normal lane at once: " +
                (s.progress(6).empty() ? "no progress in " + std::to_string(s.h.now() - arrived) + " ms"
                                       : std::to_string(suspended.size()) + " lanes suspended"));
  }
}

// A promoted start refused memory holds back only later starts whose own priority is not above its own.
TEST(ARefusedPromotedStartHoldsBackNoStartAboveIt) {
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
              (s.progress(3).empty()
                   ? std::string("no progress in 1 s")
                   : "its first token after " + std::to_string(s.progress(3).front() - arrived) + " ms"));
}

// An unconstrained request's first token is sent when the prefill selects it: the cycle that commits it leaves it out,
// and the usage counts it, also when the request is cancelled before that cycle.
TEST(FirstTokenIsSentAtPrefill) {
  for (const bool cancel : {false, true}) {
    test::EngineHarness h({.pages = 8, .lanes = 1});
    auto [cache, executor, events, engine] = h.parts();
    executor.firstTokens = true;
    executor.decodeFinishes = false;
    executor.decodeTokens = 4;
    executor.holdDecodeUntil = std::make_shared<std::atomic<bool>>(false);

    engine.submit(request(91, std::vector<uint32_t>(40, 91), {.output = 12}));
    // The first cycle is held in flight: the client has the first token.
    double now = 1;
    h.tickUntil(now, "the first cycle did not start after the prompt",
                [&] { return !events.outputs[91].empty() && engine.commandInFlight(); });
    require(events.outputs[91] == std::vector<uint32_t>{42},
            "the first token did not reach the client before the first cycle");
    if (cancel)
      engine.cancel(91, 0.0);
    *executor.holdDecodeUntil = true;
    h.tickUntilIdle(now);
    const uint32_t expected = cancel ? 1 : 12;
    require(events.completedCount == 1 && events.outputs[91].size() == expected &&
                events.usage[91] == std::pair<uint32_t, uint32_t>{40, expected},
            cancel ? "a cancelled request's usage left out the first token it was sent"
                   : "the stream and the usage disagree on the tokens sent");
  }
}

// A Background lane of a 40-token prompt that decodes four tokens a step, its first sent at the prefill, and `decoded`
// tokens in gives way to a Normal start that memory refuses beside it. Its decode captures no state
// (Model::capturesInDecode): it resumes from its prompt's replay point, below the pages it decoded into. Returns the
// time.
double displaceDecoder(test::EngineHarness &h, uint32_t output, size_t decoded) {
  auto [cache, executor, events, engine] = h.parts();
  executor.firstTokens = true;
  executor.decodeFinishes = false;
  executor.decodeTokens = 4;
  executor.decodeStateCaptures = false;
  executor.refuseBeside(2, 1);
  double now = 1;
  engine.submit(request(1, std::vector<uint32_t>(40, 1), {.output = output, .priority = RequestPriority::Background}));
  h.tickUntil(now, "the lane did not decode",
              [&] { return h.events.outputs.contains(1) && h.events.outputs.at(1).size() >= decoded; });
  engine.submit(request(2, std::vector<uint32_t>(9, 2), {.output = 4}));
  h.tickUntil(now, "the Background lane was not suspended", [&] { return !h.model.requests.at(1).resident; });
  return now;
}

// A request suspended between its first token's event and its first decode cycle does not send it again.
TEST(FirstTokenSentBeforeASuspensionIsNotSentAgain) {
  test::EngineHarness h({.pages = 512});
  auto [cache, executor, events, engine] = h.parts();
  double now = displaceDecoder(h, 12, 1);
  const EngineSnapshot suspended = engine.snapshot();
  require(events.outputs.at(1) == std::vector<uint32_t>{42} && suspended.activeRequests.front().id == 1 &&
              suspended.activeRequests.front().generatedTokens == 1,
          "the suspended lane did not keep the first token it was sent");
  h.tickUntilIdle(now);
  require(executor.resumedPrompts == std::vector<std::vector<uint32_t>>{std::vector<uint32_t>(40, 1)} &&
              events.completedCount == 2 && events.failedCount == 0 &&
              events.outputs.at(1) == std::vector<uint32_t>(12, 42) &&
              events.usage.at(1) == std::pair<uint32_t, uint32_t>{40, 12},
          "the resumed lane replayed its first token or sent it again");
}

// The new pages of a resumed lane all come cleared, as its replay's chunks may end inside any of them.
TEST(ResumedLaneClearsThePagesPastItsRestoredChain) {
  test::EngineHarness h({.pages = 512});
  auto [resources, executor, events, engine] = h.parts();
  double now = displaceDecoder(h, 80, 41);
  const std::vector<uint32_t> &all = h.storage.cleared;
  const size_t cleared = all.size();
  h.tickUntil(now, "the Background lane did not resume", [&] { return executor.requests.at(1).resident; });
  const auto replayEnd = static_cast<uint32_t>(executor.resumedPrompts.at(0).size());
  const std::span<const uint32_t> pages = resources.pageTable(1).pages;
  const uint32_t restored = executor.lastRestoredTokens / KvCache::pageTokens;
  require(replayEnd % KvCache::pageTokens && replayEnd / KvCache::pageTokens < pages.size() &&
              restored + 1 < pages.size() && restored <= replayEnd / KvCache::pageTokens,
          "fixture did not take pages past its restored chain");
  for (const uint32_t page : pages.subspan(restored))
    require(std::find(all.begin() + cleared, all.end(), page) != all.end(),
            "a page past the resumed lane's restored chain was not cleared");
  h.tickUntilIdle(now);
  require(events.completedCount == 2 && events.failedCount == 0, "the resumed lane did not complete");
}

// A block that a lane published past its latest state and then replays is its own, not counted as deduplicated.
TEST(ReplayFindsItsOwnBlocks) {
  test::EngineHarness h({.pages = 512});
  auto [cache, executor, events, engine] = h.parts();
  // Its KV reaches past the second block; its latest state is at the first.
  double now = displaceDecoder(h, 40, 28);
  h.tickUntilIdle(now);
  require(executor.lastRestoredTokens == KvCache::pageTokens && executor.resumedPrompts.size() == 1 &&
              executor.resumedPrompts.front().size() > 2 * KvCache::pageTokens,
          "the lane did not replay its second block");
  require(events.completedCount == 2 && events.failedCount == 0 &&
              events.usage.at(1) == std::pair<uint32_t, uint32_t>{40, 40},
          "the resumed lane did not complete");
  require(events.deduplicatedTokens.at(1) == 0 && engine.snapshot().deduplicatedKvTokens == 0,
          "a replay counted the request's own block as another's");
}

// A lane suspended in prefill counts the blocks it restores past those it published, though it started cold.
void checkResumePastItsBlocks(uint32_t firstRows) {
  test::EngineHarness h({.pages = 1024, .shape = test::commandShape(firstRows)});
  auto [cache, executor, events, engine] = h.parts();
  executor.refuseBeside(2, 1);

  std::vector<uint32_t> prompt = test::tokensFrom(1, 8000);
  engine.submit(request(1, prompt, {.priority = RequestPriority::Background}));
  double now = 1;
  h.tickUntil(now, "the lane did not prefill its first chunk",
              [&] { return !engine.commandInFlight() && executor.prefillRows == firstRows; });
  // A Normal request of the same prompt suspends the lane, which resumes once that one has completed.
  executor.resumeDenied = true;
  engine.submit(request(2, prompt));
  h.tickUntil(now, "the Normal request did not complete", [&] { return events.usage.contains(2); });
  executor.resumeDenied = false;
  h.tickUntilIdle(now);
  const uint32_t replayPoint = (8000 - 1) / KvCache::pageTokens * KvCache::pageTokens;
  require(executor.suspensions == 1 && executor.resumptions == 1 && executor.lastRestoredTokens == replayPoint &&
              events.starts == std::vector<uint32_t>{0, 0} && events.completedCount == 2 && events.failedCount == 0,
          "the lane did not resume from the Normal request's replay point");
  // The blocks past those it published count: those restored, and the last, computed and then found cached.
  const uint32_t published = firstRows / KvCache::pageTokens * KvCache::pageTokens;
  require(events.deduplicatedTokens.at(2) == published &&
              events.deduplicatedTokens.at(1) == prompt.size() - published &&
              engine.snapshot().deduplicatedKvTokens == prompt.size(),
          "a resume did not count the blocks another request computed");
}

TEST(ResumePastItsBlocksCountsAnotherRequestsKv) {
  checkResumePastItsBlocks(2048);
  checkResumePastItsBlocks(2040);
}

TEST(PrefillCanCompleteTheRequest) {
  for (bool stop : {false, true}) {
    test::EngineHarness h({.pages = 8, .lanes = 1});
    auto [cache, executor, events, engine] = h.parts();
    executor.prefillAnchor = stop;

    h.serve(request(90, std::vector<uint32_t>(40, 90), {.output = stop ? 8U : 1U}));
    require(events.completedCount == 1 && events.emitted == 1 && events.failedCount == 0,
            "request finished by prefill did not complete cleanly");
    require(engine.snapshot().scheduler.decodeBatchesByWidth[0] == 0, "request finished by prefill was decoded");
  }
}

TEST(OutOfVocabularyOutputFailsLaneOnly) {
  test::EngineHarness h({.pages = 64, .engine = {.vocabularySize = 1000}});
  auto [cache, model, events, engine] = h.parts();
  // The sampling kernels leave 0xffffffff for a wholly non-finite logit row; that lane fails and its peer completes.
  model.poisonRequest = 1;
  model.poisonToken = 0xFFFFFFFFU;
  h.serve(request(1, {7, 7, 7}), request(2, {7, 7, 7}));
  require(events.failedCount == 1, "out-of-vocabulary model output did not fail the lane");
  require(events.failures.size() == 1 && events.failures[0] == "model_result_invalid",
          "out-of-vocabulary failure carried the wrong code");
  require(events.completedCount == 1, "poisoned lane took down the rest of the batch");
  require(events.outputs[1].empty() && events.outputs[2] == std::vector<uint32_t>{42},
          "out-of-vocabulary token reached the event sink");
  require(events.usage.count(2) == 1, "clean peer request did not complete");
}

// A request whose first step from a restored state is not finite takes the state out of the cache, also where the
// request was cancelled meanwhile; the KV blocks below it stay, and the next request computes the state again.
TEST(NonFiniteFirstStepAfterARestoreInvalidatesTheState) {
  for (const bool cancelled : {false, true}) {
    test::EngineHarness h({.pages = 32});
    auto [cache, model, events, engine] = h.parts();
    const std::vector<uint32_t> prompt = test::tokensFrom(1, 129);
    // A first turn publishes the state at the prompt's second page.
    h.serve(request(1, test::tokensFrom(1, 65)));
    model.nonFinitePrefills = {2};
    model.holdPrefillUntil = std::make_shared<std::atomic<bool>>(!cancelled);
    engine.submit(request(2, prompt));
    if (cancelled) {
      h.runUntil("the resumed request did not launch its held prefill", [&] { return engine.commandInFlight(); });
      engine.cancel(2, 0.0);
      *model.holdPrefillUntil = true;
    }
    h.runUntilIdle();
    require(events.starts == std::vector<uint32_t>{0, 64} && engine.snapshot().cancelled == cancelled &&
                events.failures == std::vector<std::string>(cancelled ? 0 : 1, "model_result_invalid"),
            "the request did not resume from the state and fail its first step, or its cancellation did not stand");
    const CacheLookup lookup = cache.lookup(prompt, {});
    require(lookup.kvBoundary == 64 && !lookup.state && cache.snapshot().stateCache.invalidations == 1,
            "the state the failed step computed from stayed, or the blocks below it went");

    model.nonFinitePrefills.clear();
    h.serve(request(3, prompt));
    require(events.starts.back() == 0 && events.completedCount == 2u + cancelled,
            "the next request resumed from the state a failed step computed from");
  }
}

// A finite step proves the restored state: a later one that is not finite leaves it for the next request.
TEST(NonFiniteLaterStepKeepsTheRestoredState) {
  test::EngineHarness h({.pages = 32, .engine = {.vocabularySize = 1000}});
  auto [cache, model, events, engine] = h.parts();
  std::vector<uint32_t> prompt = test::tokensFrom(1u, 129);

  h.serve(request(1, std::vector<uint32_t>(prompt.begin(), prompt.begin() + 65)));
  // Its prompt's steps from the state succeed; its first decode fails.
  model.poisonRequest = 2;
  model.poisonToken = 0xFFFFFFFFU;
  h.serve(request(2, prompt));
  require(events.starts == std::vector<uint32_t>{0, 64} &&
              events.failures == std::vector<std::string>{"model_result_invalid"},
          "the request did not resume from the state and fail in its decode");
  require(cache.lookup(prompt, {}).resumeBoundary() == 128 && cache.snapshot().stateCache.invalidations == 0,
          "a failure after a finite step from the state took a state out of the cache");
}

// The interval the config gives the scheduler is the one that promotes: a
// Normal request beside a Foreground lane that decodes without end runs once
// it has starved the configured span, not the engine's default 10 s, and it
// keeps running on that interval while the Foreground lane goes on decoding
// (SchedulerConfig::starvationMilliseconds, through HarnessOptions.engine).
// The run lasts past the default 10 s, so "before the default" is a real
// bound, not one the run's length grants for free.
TEST(TheConfiguredStarvationIntervalPromotes) {
  Starving s(model::ExecutionLimits::defaultLanes, 1'000.0);
  s.submit(1, RequestPriority::Foreground);
  s.runFor(1'000.0, [&] { return !s.progress(1).empty(); });
  const double arrived = s.submit(2, RequestPriority::Normal);
  s.runFor(12'000.0);
  const std::vector<double> &progress = s.progress(2);
  require(!progress.empty(), "the Normal request made no progress in 12 s beside a Foreground lane");
  require(progress.front() - arrived >= 1'000.0,
          "the Normal request ran beside the Foreground lane after " +
              std::to_string((progress.front() - arrived) / 1000.0) +
              " s, before it had starved the configured 1 s");
  require(progress.front() - arrived < 10'000.0,
          "the Normal request ran only after the engine's default 10 s, not the configured 1 s");
  // It runs again on the configured interval, and the Foreground lane it
  // runs beside goes on decoding: no degradation, no hang.
  require(progress.size() >= 4 && s.longestWait(2, arrived) <= 1'000.0 + kStarvationStep,
          "the Normal request went " + std::to_string(s.longestWait(2, arrived) / 1000.0) +
              " s without progress beside a Foreground lane, past the configured 1 s and a step, and made "
              "progress " +
              std::to_string(progress.size()) + " times in 12 s");
  require(s.h.longestDecodeGap(1) <= 2 * kStarvationStep,
          "the Foreground lane waited " + std::to_string(s.h.longestDecodeGap(1)) + " ms for a starved request");
}

// The engine refuses a config the bootstrap has not completed (no context window, vocabulary or governor) or whose
// decode share is negative or not finite.
TEST(InvalidConfigIsRefused) {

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
  refused([](EngineConfig &config) { config.maxContext = 0; }, "context and vocabulary sizes must be positive");
  refused([](EngineConfig &config) { config.vocabularySize = 0; }, "context and vocabulary sizes must be positive");
  refused([](EngineConfig &config) { config.governor = nullptr; }, "the engine needs its memory governor");
  refused([](EngineConfig &config) { config.spill.capable = true; },
          "a target that can spill needs its page and slot sizes");
  for (const double share : {-0.5, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    refused([share](EngineConfig &config) { config.scheduling.decodeShare = share; },
            "decode share must be nonnegative and finite");
  for (const double interval : {0.0, -1'000.0, std::numeric_limits<double>::infinity(),
                                -std::numeric_limits<double>::infinity(),
                                std::numeric_limits<double>::quiet_NaN()})
    refused([interval](EngineConfig &config) { config.scheduling.starvationMilliseconds = interval; },
            "the starvation interval must be positive and finite");
}

TEST(SpeculativeCountsStayWithEachConcurrentRequest) {
  test::EngineHarness h({.pages = 128});
  auto [cache, executor, events, engine] = h.parts();
  executor.decodeFinishes = false;
  executor.speculativeCounts = {{1, {7, 2}}, {2, {7, 6}}};
  auto prose = request(1, std::vector<uint32_t>(65, 11), {.output = 6});
  auto arithmetic = request(2, std::vector<uint32_t>(65, 12), {.output = 21});
  h.serve(std::move(prose), std::move(arithmetic));
  require(events.speculativeCounts.at(1) == SpeculativeCounts{14, 4, 2} &&
              events.speculativeCounts.at(2) == SpeculativeCounts{21, 18, 3} && events.draftedTokens == 14 + 21 &&
              events.acceptedDraftTokens == 4 + 18 && events.outputs.at(1).size() == 6 &&
              events.outputs.at(2).size() == 21,
          "concurrent requests mixed or dropped their speculative counts");
  auto score = request(3, std::vector<uint32_t>(65, 13), {.output = 0});
  score.scoreTokens = {1, 2};
  h.serve(std::move(score));
  require(events.speculativeCounts.at(3) == SpeculativeCounts{},
          "score-only request inherited speculative generation activity");
}

TEST(ImpossibleSpeculativeCountsFailOnlyTheirOwnLane) {
  test::EngineHarness h({.pages = 128});
  auto [cache, executor, events, engine] = h.parts();
  executor.speculativeCounts = {{1, {7, 9}}, {2, {7, 1}}};
  h.serve(request(1, std::vector<uint32_t>(65, 11)), request(2, std::vector<uint32_t>(65, 12), {.output = 2}));
  require(events.failedCount == 1 && events.completedCount == 1 && !events.speculativeCounts.contains(1) &&
              events.speculativeCounts.at(2) == SpeculativeCounts{7, 1, 1},
          "invalid speculative counts poisoned another request's completion");
}

// A client stop finishes a request that has output and cancels one that has none; unknown ids are ignored.
TEST(StopFinishesARequestAsStopped) {
  test::EngineHarness h;
  h.model.decodeFinishes = false;
  auto [cache, model, events, engine] = h.parts();
  EngineRequest generating = h.request(1, std::vector<uint32_t>(40, 3));
  generating.maxNewTokens = 64;
  engine.submit(generating);
  h.runUntil("the request produced no output", [&] { return !events.outputs[1].empty(); }, 1000);

  engine.stop(1);
  engine.submit(h.request(2, std::vector<uint32_t>(40, 5)));
  engine.stop(2);
  h.runUntilIdle(1000);

  require(events.reasons.at(1) == EngineFinishReason::Stop && events.usage.at(1).second < generating.maxNewTokens,
          "a stopped request did not finish early as Stop");
  require(events.reasons.at(2) == EngineFinishReason::Cancelled,
          "a request stopped before any output was not cancelled");
  const EngineSnapshot counts = engine.snapshot();
  require(counts.completed == 1 && counts.cancelled == 1 && counts.failed == 0,
          "a stopped request was not counted completed");

  engine.stop(1);
  engine.stop(999);

  const EngineSnapshot after = engine.snapshot();
  require(events.completedCount == 2 && events.failedCount == 0 && after.completed == 1 && after.cancelled == 1 &&
              after.failed == 0,
          "a stop of a finished or unknown id was not ignored");
}

// A stop inside the in-flight command waits for it to drain, then ends as Stop without that command's output.
TEST(StopInFlightFinishesAfterTheCommand) {
  test::EngineHarness h;
  h.model.decodeFinishes = false;
  auto [cache, model, events, engine] = h.parts();
  EngineRequest generating = h.request(1, std::vector<uint32_t>(40, 3));
  generating.maxNewTokens = 64;
  engine.submit(generating);
  h.runUntil("the request produced no output", [&] { return !events.outputs[1].empty(); }, 1000);
  h.model.holdDecodeUntil = std::make_shared<std::atomic<bool>>(false);
  h.runUntil("the request did not launch a held decode", [&] { return engine.commandInFlight(); }, 1000);
  const size_t emittedBefore = events.outputs.at(1).size();

  engine.stop(1);
  static_cast<void>(h.tick());
  require(engine.commandInFlight() && events.completedCount == 0,
          "an in-flight stop finished before its command drained");
  *h.model.holdDecodeUntil = true;
  h.runUntilIdle(1000);

  const EngineSnapshot counts = engine.snapshot();
  require(events.reasons.at(1) == EngineFinishReason::Stop && counts.completed == 1 && counts.cancelled == 0 &&
              events.outputs.at(1).size() == emittedBefore,
          "an in-flight stop did not finish as Stop after its command");
}

// The starts that wait behind a command are read ahead once each, one a tick, within the model's room.
TEST(StartsBehindACommandReadAhead) {
  struct Reads final : model::PromptReads {
    std::vector<std::pair<size_t, uint32_t>> started;
    uint64_t tokensAhead() const override { return 51; }
    void start(std::span<const uint32_t> prompt, uint32_t from) override { started.push_back({prompt.size(), from}); }
    double milliseconds(std::span<const uint32_t>, uint32_t) override { return 0.0; }
  } reads;
  test::EngineHarness h({.pages = 64});
  h.serve(h.request(1, std::vector<uint32_t>(193, 3)));
  h.model.reads = &reads;
  h.model.holdPrefillUntil = std::make_shared<std::atomic<bool>>(false);
  h.engine.submit(h.request(2, std::vector<uint32_t>(60, 4)));
  h.runUntil("the request did not launch a held prefill", [&] { return h.engine.commandInFlight(); });
  h.engine.submit(h.request(3, std::vector<uint32_t>(50, 5)));
  h.engine.submit(h.request(4, std::vector<uint32_t>(193, 3)));
  h.engine.submit(h.request(5, std::vector<uint32_t>(40, 6)));
  for (size_t tick = 1; tick <= 4; ++tick)
    require(h.engine.tick(h.now()) == (tick < 3) && reads.started.size() == std::min<size_t>(tick, 2),
            "a tick read for other than one start");
  require(reads.started == std::vector<std::pair<size_t, uint32_t>>{{50, 0}, {193, 192}},
          "the starts behind a command were not read ahead once each");
  *h.model.holdPrefillUntil = true;
  h.runUntilIdle();
}

} // namespace
