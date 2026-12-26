// The memory ledger's rules as the engine applies them: who a claim may take memory from, what a waiting claim
// holds, and what is no claim at all.

#include "EngineHarness.hpp"
#include "EngineTestSupport.hpp"
#include "FakeElasticPool.hpp"
#include "GovernedHost.hpp"
#include "LandingUnit.hpp"
#include "MemoryPasses.hpp"
#include "TestChecks.hpp"
#include "TestEngine.hpp"
#include "TestExecutor.hpp"
#include "TestKvPool.hpp"
#include "TestRegistry.hpp"
#include "TestWriteBudget.hpp"
#include "engine/Engine.hpp"
#include "engine/WriteBehind.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

using namespace splash;
using namespace splash::engine;
using splash::test::Events;
using splash::test::Executor;
using splash::test::HarnessOptions;
using splash::test::guardReleases;
using splash::test::idle;
using splash::test::LandingUnit;
using splash::test::request;
using splash::test::runUntilIdle;
using splash::test::Spilling;

namespace {

using splash::test::require;

// Whether the engine lists the request with its KV in `mode`.
bool listedAs(const Engine &engine, uint64_t id, KvMode mode) {
  for (const ActiveRequestSnapshot &active : engine.snapshot().activeRequests)
    if (active.id == id)
      return active.kvMode == mode;
  return false;
}

// Its two tokens each wait for a mask, so once its prompt ran it is in service while lower priorities run.
EngineRequest maskedForeground(uint64_t id, std::vector<uint32_t> prompt) {
  EngineRequest result = request(id, prompt);
  result.priority = RequestPriority::Foreground;
  result.constraint = ConstraintMode::TokenMask;
  result.maxNewTokens = 2;
  result.deadlineMilliseconds = 1e9;
  return result;
}

// Answers every mask the request asks for until it ends.
void answerMasks(Events &events, Engine &engine, uint64_t id, const std::function<void()> &tick) {
  const std::array<uint32_t, 1> mask{1};
  size_t answered = 0;
  for (uint32_t step = 0; step < 2000 && !events.usage.contains(id); ++step) {
    for (; answered < events.maskRequests.size(); ++answered)
      if (events.maskRequests[answered].first == id)
        engine.provideMask(id, mask, {});
    tick();
  }
  require(events.usage.contains(id), "the masked request did not finish");
}

// A claim takes nothing a higher-priority lane needs: no conversion of that lane and no pool unit while it serves;
// the lower lane gives way itself.
void testALowerPriorityClaimTakesNothingAHigherPriorityLaneNeeds() {
  {
    // Four units above the store's floor and eight KV extents. The Background lane's twentieth page would take a ninth.
    constexpr uint64_t kUnit = 16 * 4096;
    test::EngineHarness harness(
        {.pages = 128, .memory = test::FakeMemory::Config{}, .limits = {.limitBytes = 5 * kUnit + 32 * 4096 + 4096}});
    test::FakeElasticPool experts("experts", *harness.memory, kUnit, 1, 5, 8, 5);
    harness.model.experts = &experts;
    static_cast<void>(harness.governor->ledger().addPool(experts));
    harness.model.decodeFinishes = false;
    EngineRequest background = harness.request(1, std::vector<uint32_t>(400, 1));
    background.priority = RequestPriority::Background;
    background.maxNewTokens = 400;
    background.deadlineMilliseconds = 1e9;
    harness.engine.submit(std::move(background));
    harness.runUntil([&] { return harness.events.outputs.contains(1); }, "the Background lane did not decode");
    harness.engine.submit(maskedForeground(2, std::vector<uint32_t>(400, 2)));
    harness.runUntil([&] { return harness.engine.snapshot().resourceSuspensions != 0 || experts.shrinks != 0; },
                     "the Background lane's growth was not refused beside the waiting Foreground lane");
    require(experts.shrinks == 0 && !harness.events.outputs.contains(2) && harness.events.maskRequests.size() == 1,
            "a Background lane's growth took a unit of the expert store beside a Foreground lane in service: "
            "store units " + std::to_string(experts.units()));
    answerMasks(harness.events, harness.engine, 2, [&] {
      if (!harness.tick())
        harness.advanceTo(harness.now() + 1.0);
    });
    harness.runUntilIdle();
    require(harness.events.completedCount == 2 && harness.events.failedCount == 0 &&
                harness.events.outputs[1].size() == 400 && experts.shrinks == 0,
            "the Background request did not finish in the room the Foreground one left: completed " +
                std::to_string(harness.events.completedCount) + ", failed " + std::to_string(harness.events.failedCount) +
                ", outputs " + std::to_string(harness.events.outputs[1].size()) + ", store shrinks " +
                std::to_string(experts.shrinks) +
                (harness.events.failureDetails.empty() ? "" : " (" + harness.events.failureDetails.front().first + ")"));
  }
  {
    // No extent is allocated past what the two lanes hold.
    Spilling spill(1024, false);
    EngineRequest background = request(1, std::vector<uint32_t>(64, 1));
    background.priority = RequestPriority::Background;
    background.maxNewTokens = 400;
    background.deadlineMilliseconds = 1e9;
    spill.engine.submit(std::move(background));
    spill.runUntil([&] { return spill.events.outputs.contains(1); }, "the Background lane did not decode");
    spill.engine.submit(maskedForeground(2, std::vector<uint32_t>(680, 2)));
    spill.runUntil([&] { return spill.events.maskRequests.size() == 1; },
                   "the Foreground lane did not wait for its mask");
    require(listedAs(spill.engine, 2, KvMode::Resident), "the Foreground lane is not Resident");
    spill.storage.budgetPages = static_cast<uint32_t>(spill.storage.allocatedBytes() / 100);
    spill.runUntil(
        [&] {
          return spill.engine.snapshot().resourceSuspensions != 0 || listedAs(spill.engine, 1, KvMode::Spill) ||
                 listedAs(spill.engine, 2, KvMode::Spill);
        },
        "the Background lane's growth was not refused beside the waiting Foreground lane");
    require(listedAs(spill.engine, 2, KvMode::Resident) && spill.events.failedCount == 0,
            "a Background lane's growth converted the Foreground lane beside it to Spill");
    spill.storage.budgetPages = std::numeric_limits<uint32_t>::max();
    answerMasks(spill.events, spill.engine, 2, [&] {
      static_cast<void>(spill.engine.tick(spill.now++));
      spill.tier.complete();
    });
    spill.runUntilIdle();
    require(spill.events.completedCount == 2 && spill.events.failedCount == 0,
            "the Background request did not finish after the Foreground one");
  }
}

// Prompts that run in passes; KV and states come from FakeMemory under a governor of `limitBytes`.
struct PassesUnderALimit {
  explicit PassesUnderALimit(uint64_t limitBytes, uint32_t pages = 512)
      : host({.limitBytes = limitBytes}), storage(pages, 16, 4) {
    model.memory = &host.memory;
    model.admission = host.governor.allocationAdmission();
    model.decodeFinishes = false;
    guardReleases(storage, engine);
    model.time(test::passingTarget());
    model.commandTimes = [this](const BatchPlan &plan, std::span<const ModelBatchItem>) {
      if (plan.kind == WorkKind::Prefill)
        prefills.emplace_back(plan.items.front().requestId, plan.pass);
      return test::CommandTimes{};
    };
  }
  void submit(uint64_t id, uint32_t tokens, RequestPriority priority) {
    EngineRequest value = request(id, std::vector<uint32_t>(tokens, static_cast<uint32_t>(id)));
    value.priority = priority;
    value.deadlineMilliseconds = 1e9;
    engine.submit(std::move(value));
  }
  void runUntil(const std::function<bool()> &done, const char *message) {
    test::tickUntil(engine, now, done, message);
  }

  test::GovernedHost host;
  test::TestKvStorage storage;
  KvPool pool{(host.through(storage), storage), 0};
  engine::Cache cache{pool, nullptr, nullptr};
  Executor model;
  bool shaped = (test::commandShape(4 * model::ExecutionLimits::prefillTokenBudget, 6, true)(model), true);
  Events events;
  engine::Engine engine{host.connect({}), cache, model, events};
  std::vector<std::pair<uint64_t, uint32_t>> prefills;
  double now = 1;
};

// The Index pages a Spill lane's landed copies move into are claimed at that lane's priority, so beside a
// higher-priority lane they take no pool unit.
void testASpillLanesIndexPagesAreClaimedAtItsPriority() {
  Spilling spill(1024);
  std::vector<RequestPriority> claimed;
  spill.storage.growthAllowed = [&](uint32_t) {
    for (const auto &[_, state] : spill.host.governor.ledger().claims())
      if (!state.spec.requestId && state.spec.cls == ClaimClass::InService &&
          state.spec.timing == NeedTiming::Immediate)
        claimed.push_back(state.spec.priority);
    return true;
  };
  EngineRequest background = Spilling::prompt(1, 1, 20, 8);
  background.priority = RequestPriority::Background;
  spill.engine.submit(std::move(background));
  spill.runUntilIdle();
  require(spill.events.completedCount == 1 && spill.cache.spillSnapshot().spilledPages != 0,
          "the Background Spill prompt did not run and spill");
  require(!claimed.empty() && std::ranges::all_of(claimed, [](RequestPriority priority) {
            return priority == RequestPriority::Background;
          }),
          "the Index pages of a Background Spill lane were claimed at another priority: " +
              std::to_string(std::ranges::count(claimed, RequestPriority::Foreground)) + " of " +
              std::to_string(claimed.size()) + " allocations at Foreground");
}

// A prompt whose work supersedes the command between its passes takes that command's state buffers rather than
// suspend a lane; a lane of it that ended meanwhile is settled after the take.
void testSupersedingClaimTakesThePassCommand() {
  for (const bool ended : {false, true}) {
    // The Background prompts hold three extents and two replay points; without the latter the Foreground start fits.
    PassesUnderALimit passes(352);
    passes.submit(1, 129, RequestPriority::Background);
    passes.submit(2, 129, RequestPriority::Background);
    passes.runUntil([&] { return !passes.prefills.empty() && !passes.engine.commandInFlight(); },
                    "the Background prompts did not run a pass");
    require(passes.prefills.back().second == 0 && passes.model.heldStateBytes == 128,
            "the Background prompts' command did not hold its states between passes");
    if (ended)
      passes.engine.cancel(2, 0.0);
    passes.submit(3, 129, RequestPriority::Foreground);
    passes.runUntil([&] { return passes.events.usage.contains(3); }, "the Foreground prompt did not finish");
    passes.runUntil([&] { return idle(passes.engine); }, "the requests did not end");
    const EngineSnapshot counts = passes.engine.snapshot();
    require(counts.resourceSuspensions == 0 && counts.prioritySuspensions == 0 && counts.cancelled == ended &&
                passes.events.completedCount == 3 && passes.events.failedCount == 0,
            std::string("a superseding prompt did not take the memory of the command between its passes") +
                (ended ? " with a lane that ended between them" : "") + ": suspensions " +
                std::to_string(counts.resourceSuspensions) + "+" + std::to_string(counts.prioritySuspensions) +
                ", cancelled " + std::to_string(counts.cancelled) + ", completed " +
                std::to_string(passes.events.completedCount) + ", failed " +
                std::to_string(passes.events.failedCount));
  }
}

void testALaneOfACommandTakenOutsidePreparationEndsAtTheNextTick() {
  PassesUnderALimit passes(uint64_t{1} << 30);
  passes.submit(1, 129, RequestPriority::Background);
  passes.submit(2, 129, RequestPriority::Background);
  passes.runUntil([&] { return !passes.prefills.empty() && !passes.engine.commandInFlight(); },
                  "the Background prompts did not run a pass");
  require(passes.prefills.back().second == 0 && passes.model.heldStateBytes == 128,
          "the Background prompts' command is not between its passes");
  passes.engine.cancel(2, 0.0);
  require(!passes.events.usage.contains(2), "the lane cancelled between passes ended before its command did");
  const uint64_t abandoned = passes.engine.snapshot().scheduler.abandonedPassCommands;
  const size_t lanePages = passes.cache.pageTable(2).pages.size();
  const uint32_t freePages = passes.pool.freePageCount(kv::PageForm::Full);
  MemoryLedger &ledger = passes.host.governor.ledger();
  const ClaimId claim = ledger.open({.cls = ClaimClass::InService, .supersedes = true});
  const FreeResult freed = passes.host.governor.free(claim, {.stateBuffers = 2});
  ledger.close(claim);
  require(freed.outcome == FreeOutcome::Met &&
              passes.engine.snapshot().scheduler.abandonedPassCommands == abandoned + 1,
          "the claim did not take the command between its passes");
  require(!passes.events.usage.contains(2), "the claim's take ended the lane inside the ledger's free");
  static_cast<void>(passes.engine.tick(passes.now++));
  const auto holdsClaim = [&](uint64_t id) {
    return std::ranges::any_of(ledger.claims(), [&](const auto &entry) { return entry.second.spec.requestId == id; });
  };
  require(passes.events.usage.contains(2) && passes.engine.snapshot().cancelled == 1 && !holdsClaim(2) &&
              lanePages != 0 && passes.pool.freePageCount(kv::PageForm::Full) >= freePages + lanePages,
          "the lane cancelled in the command a claim took did not end at the next tick with its claim and KV");
  passes.runUntil([&] { return idle(passes.engine); }, "the requests did not end");
  const EngineSnapshot counts = passes.engine.snapshot();
  require(counts.cancelled == 1 && passes.events.completedCount == 2 && passes.events.failedCount == 0 &&
              counts.scheduler.abandonedPassCommands == abandoned + 1,
          "the cancelled lane did not end exactly once beside the other prompt's completion: cancelled " +
              std::to_string(counts.cancelled) + ", completed " + std::to_string(passes.events.completedCount) +
              ", abandoned " + std::to_string(counts.scheduler.abandonedPassCommands - abandoned));
}

// A lane cancelled between its command's passes ends at once though a higher-priority decode holds the command off;
// the command gives way whole to the decode.
void testACancelBetweenPassesEndsBesideAHigherPrioritysDecode() {
  PassesUnderALimit passes(uint64_t{1} << 30);
  EngineRequest foreground = request(3, std::vector<uint32_t>(64, 3));
  foreground.priority = RequestPriority::Foreground;
  foreground.constraint = ConstraintMode::TokenMask;
  foreground.maxNewTokens = 1000;
  foreground.deadlineMilliseconds = 1e9;
  passes.engine.submit(std::move(foreground));
  passes.runUntil([&] { return !passes.events.maskRequests.empty(); },
                  "the Foreground lane did not ask for its first mask");
  passes.submit(1, 129, RequestPriority::Background);
  passes.submit(2, 129, RequestPriority::Background);
  passes.runUntil(
      [&] {
        return std::ranges::any_of(passes.prefills, [](const auto &prefill) { return prefill.first != 3; }) &&
               !passes.engine.commandInFlight();
      },
      "the Background prompts did not run a pass");
  require(passes.prefills.back().second == 0 && passes.prefills.back().first != 3,
          "the Background prompts' command is not between its passes");
  const std::array<uint32_t, 1> mask{1};
  size_t answered = 0;
  const auto answer = [&] {
    for (; answered < passes.events.maskRequests.size(); ++answered)
      if (passes.events.maskRequests[answered].first == 3)
        passes.engine.provideMask(3, mask, {});
  };
  answer();
  passes.engine.cancel(2, 0.0);
  for (uint32_t step = 0; step < 50 && !passes.events.usage.contains(2); ++step) {
    answer();
    static_cast<void>(passes.engine.tick(passes.now++));
  }
  require(passes.events.usage.contains(2) && !passes.events.usage.contains(3),
          "the cancelled lane did not end while the Foreground lane decoded");
}

// Beside a decode of the command's own priority, a lane cancelled between passes ends at the command's last pass
// and the other lanes keep the passes they ran.
void testACancelBetweenPassesBesideItsOwnPrioritysDecodeKeepsThePasses() {
  PassesUnderALimit passes(uint64_t{1} << 30);
  // Each prefill pass's lanes, pass and passes.
  struct Pass final {
    std::vector<uint64_t> lanes;
    uint32_t pass = 0;
    uint32_t passes = 0;
  };
  std::vector<Pass> ran;
  passes.model.commandTimes = [&](const BatchPlan &plan, std::span<const ModelBatchItem>) {
    if (plan.kind == WorkKind::Prefill) {
      passes.prefills.emplace_back(plan.items.front().requestId, plan.pass);
      Pass &unit = ran.emplace_back(Pass{.pass = plan.pass, .passes = plan.passes});
      for (const BatchItem &item : plan.items)
        unit.lanes.push_back(item.requestId);
    }
    return test::CommandTimes{};
  };
  const auto holds = [](const Pass &unit, uint64_t id) {
    return std::ranges::find(unit.lanes, id) != unit.lanes.end();
  };
  const auto passesOf = [&](uint64_t id) {
    std::string result;
    for (const Pass &unit : ran)
      if (holds(unit, id))
        result += (result.empty() ? "" : ",") + std::to_string(unit.pass);
    return result;
  };
  EngineRequest decoder = request(3, std::vector<uint32_t>(64, 3));
  decoder.maxNewTokens = 1000;
  decoder.deadlineMilliseconds = 1e9;
  passes.engine.submit(std::move(decoder));
  passes.runUntil([&] { return passes.events.outputs.contains(3); }, "the Normal lane did not decode");
  passes.submit(1, 129, RequestPriority::Normal);
  passes.submit(2, 129, RequestPriority::Normal);
  passes.runUntil(
      [&] {
        return std::ranges::any_of(ran, [&](const Pass &unit) { return !holds(unit, 3); }) &&
               !passes.engine.commandInFlight();
      },
      "the Normal prompts did not run a pass");
  require(ran.back().pass == 0 && ran.back().passes > 1 && holds(ran.back(), 1) && holds(ran.back(), 2),
          "the Normal prompts do not share a command between its passes");
  const uint32_t commandPasses = ran.back().passes;
  passes.engine.cancel(2, 0.0);
  for (uint32_t step = 0; step < 200 && !passes.events.usage.contains(2); ++step)
    static_cast<void>(passes.engine.tick(passes.now++));
  const Pass ending = ran.back();
  const uint64_t abandonedAtEnd = passes.engine.snapshot().scheduler.abandonedPassCommands;
  passes.runUntil([&] { return passes.events.outputs.contains(1); }, "the prompt left did not decode");
  std::string expected;
  for (uint32_t pass = 0; pass < commandPasses; ++pass)
    expected += (pass ? "," : "") + std::to_string(pass);
  require(passes.events.usage.contains(2) && passes.events.outputs.contains(3) && abandonedAtEnd == 0 &&
              ending.pass + 1 == commandPasses && holds(ending, 2) && passesOf(1) == expected &&
              passes.engine.snapshot().scheduler.abandonedPassCommands == 0,
          "a lane cancelled between the passes beside a decode of its command's priority did not end at the "
          "command's last pass, its other lane keeping its passes: abandoned commands " +
              std::to_string(passes.engine.snapshot().scheduler.abandonedPassCommands) +
              ", the cancelled lane ended after pass " + std::to_string(ending.pass) + " of " +
              std::to_string(ending.passes) + (holds(ending, 2) ? " holding it" : " without it") +
              ", the other lane ran passes " + passesOf(1) + " (expected " + expected + ")");
}

// A start the host refused beside a resident lane is freed for by the host's passes, from a rebuild-only pool and
// never the expert store, and then runs.
void testAHostRefusedStartIsFreedForByThePass() {
  test::EngineHarness harness({.pages = 64, .memory = test::FakeMemory::Config{}});
  test::FakeElasticPool pool("vision_arena", *harness.memory, 64 * 1024, 1, 3, 4, 3);
  pool.rebuildOnly = true;
  static_cast<void>(harness.governor->ledger().addPool(pool));
  harness.model.laneFootprintBytes = 64 * 1024;
  harness.engine.submit(harness.request(1, std::vector<uint32_t>(513, 1)));
  harness.runUntilIdle();
  harness.engine.submit(maskedForeground(2, std::vector<uint32_t>(64, 2)));
  harness.runUntil([&] { return harness.events.maskRequests.size() == 1; },
                   "the Foreground lane did not wait for its mask");
  test::FakeMemory &memory = *harness.memory;
  memory.setHost(memory.hostBytes() - memory.total() - test::GovernorLimits{}.hostSpareReserveBytes -
                     kHostMarginBytes - 48 * 1024,
                 MemoryPressure::Normal);
  harness.engine.submit(harness.request(3, std::vector<uint32_t>(64, 3)));
  double pass = harness.now();
  for (const double end = harness.now() + 3000.0; harness.now() < end && !harness.events.outputs.contains(3);) {
    if (harness.now() >= pass) {
      static_cast<void>(harness.governor->controlPass(harness.now()));
      pass += 500.0;
    }
    if (!harness.tick())
      harness.advanceTo(harness.now() + 1.0);
  }
  const MemoryGovernorSnapshot governor = harness.governor->snapshot();
  require(harness.events.outputs.contains(3),
          "a start the host refused beside a resident lane was never freed for by the host's passes: begins " +
              std::to_string(harness.model.beginAttempts) + ", host headroom " +
              std::to_string(governor.hostHeadroomBytes) + ", waiting claims " +
              std::to_string(governor.claims.waiting) + ", states " + std::to_string(memory.held("states")) +
              ", kv " + std::to_string(memory.held("kv")) + ", host refused " +
              std::to_string(harness.governor->ledger().hostRefusedWaitingBytes()));
}

// Written to the SSD cache first, or, with no tier, dropped and prefilled again.
void testAStartTakesAQueuedChainItsRequestRestoresLater() {
  for (const bool tiered : {true, false}) {
    test::TestKvStorage storage(64, 4096, 4);
    KvPool pool(storage, 0);
    test::TestKvTier tier;
    tier.capacity = 256;
    tier.transferLimit = 8;
    engine::Cache cache(pool, tiered ? &tier : nullptr, tiered ? test::ampleDiskBudget() : nullptr);
    Executor executor;
    if (tiered) {
      executor.keptTier = std::make_shared<test::OffloadControl>();
      executor.keptTier->ready = true;
    }
    Events events;
    engine::Engine engine(test::engineConfig(), cache, executor, events);
    guardReleases(storage, engine);
    double now = 1;
    // Ticks, with the control pass's landings between commands: they mark the chains queued requests restore
    // (Cache::setWantedChains).
    const auto step = [&] {
      if (!engine.commandInFlight())
        engine.collectLandings(now);
      static_cast<void>(engine.tick(now++));
      tier.complete();
      if (executor.restoreControl)
        executor.restoreControl->ready = true;
    };
    const auto run = [&](const std::function<bool()> &done, const char *what) {
      for (int each = 0; each < 20'000 && !done(); ++each)
        step();
      require(done(), what);
    };
    // The chain the queued request restores: 32 pages, its replay point at 512.
    const std::vector<uint32_t> chain(513, 5);
    engine.submit(request(10, chain));
    run([&] { return idle(engine); }, "the chain's request did not finish");
    // The lane in service, resident while it waits for its mask; then the pool's limit at what it holds.
    engine.submit(maskedForeground(1, std::vector<uint32_t>(64, 1)));
    run([&] { return events.maskRequests.size() == 1; }, "the lane did not wait for its mask");
    // A newer resume point, a page, which a start took before: the chain is the queued request's alone.
    engine.submit(request(11, std::vector<uint32_t>(17, 7)));
    run([&] { return events.usage.contains(11); }, "the newer resume point's request did not finish");
    storage.budgetPages = static_cast<uint32_t>(storage.allocatedBytes() / 4096);
    // A start the limit holds only without the chain, and the request whose chain it is, queued below the
    // Foreground lanes.
    EngineRequest start = request(3, std::vector<uint32_t>(129, 3));
    start.priority = RequestPriority::Foreground;
    start.deadlineMilliseconds = 1e9;
    engine.submit(std::move(start));
    std::vector<uint32_t> next = chain;
    next.push_back(6);
    EngineRequest queued = request(2, next);
    queued.priority = RequestPriority::Background;
    queued.deadlineMilliseconds = 1e9;
    engine.submit(std::move(queued));
    for (int each = 0; each < 5'000 && !events.outputs.contains(3); ++each)
      step();
    require(events.outputs.contains(3) && !events.usage.contains(1) && executor.suspensions == 0,
            std::string(tiered ? "with" : "without") +
                " the SSD cache, a start beside a lane in service did not take a queued chain, or took the lane's KV");
    require(!tiered || !tier.writes.empty(), "the chain was not written to the SSD cache before it went");
    // The lane ends and the limit lifts: the queued request starts.
    storage.budgetPages = std::numeric_limits<uint32_t>::max();
    engine.cancel(1, 0.0);
    run([&] { return idle(engine); }, "the requests did not finish");
    const auto at = std::ranges::find(events.startIds, 2);
    require(at != events.startIds.end() &&
                events.starts[static_cast<size_t>(at - events.startIds.begin())] == (tiered ? 512u : 0u),
            std::string("the queued request ") +
                (tiered ? "did not restore its chain from the SSD cache" : "did not prefill its dropped chain again"));
  }
}

// Nothing else in memory gives the host room, and the start begins while the lane is in service.
void testAHostRefusedStartBesideALaneTakesAQueuedChain() {
  for (const bool tiered : {true, false}) {
    HarnessOptions options{.pages = 256, .memory = test::FakeMemory::Config{}};
    if (tiered)
      options.tier = test::TierOptions{.capacity = 256, .transferLimit = 8};
    test::EngineHarness harness(std::move(options));
    harness.model.laneFootprintBytes = 64 * 1024;
    if (tiered) {
      harness.model.keptTier = std::make_shared<test::OffloadControl>();
      harness.model.keptTier->ready = true;
    }
    // Ticks, with the control pass's landings between commands, which mark the chains queued requests restore
    // (Cache::setWantedChains), and its host pass every 500 ms.
    double pass = harness.now();
    const auto step = [&] {
      if (!harness.engine.commandInFlight())
        harness.engine.collectLandings(harness.now());
      if (harness.now() >= pass) {
        static_cast<void>(harness.governor->controlPass(harness.now()));
        pass = harness.now() + 500.0;
      }
      if (!harness.tick())
        harness.advanceTo(harness.now() + 1.0);
      if (harness.tier)
        harness.tier->complete();
      harness.model.restoreControl->ready = true;
    };
    // The chain the queued request restores, its replay point at 1,024, and the lane in service, resident while it
    // waits for its mask.
    const std::vector<uint32_t> chain(1025, 5);
    harness.engine.submit(harness.request(10, chain));
    harness.runUntilIdle();
    harness.engine.submit(maskedForeground(1, std::vector<uint32_t>(64, 1)));
    harness.runUntil([&] { return harness.events.maskRequests.size() == 1; }, "the lane did not wait for its mask");
    // The host's other memory leaves it 48 KiB past its margin, less than the start needs: the start it refuses, and
    // the request whose chain it is, queued below it.
    test::FakeMemory &memory = *harness.memory;
    const uint64_t other = memory.hostBytes() - memory.total() - test::GovernorLimits{}.hostSpareReserveBytes;
    memory.setHost(other - kHostMarginBytes - 48 * 1024, MemoryPressure::Normal);
    EngineRequest start = harness.request(3, std::vector<uint32_t>(129, 3));
    start.priority = RequestPriority::Foreground;
    start.deadlineMilliseconds = 1e9;
    harness.engine.submit(std::move(start));
    std::vector<uint32_t> next = chain;
    next.push_back(6);
    EngineRequest queued = harness.request(2, next);
    queued.priority = RequestPriority::Background;
    queued.deadlineMilliseconds = 1e9;
    harness.engine.submit(std::move(queued));
    bool refused = false;
    for (const double end = harness.now() + 3000.0; harness.now() < end && !harness.events.outputs.contains(3);) {
      step();
      refused = refused || harness.governor->ledger().hostRefusedWaitingBytes() != 0;
    }
    require(refused, "the host did not refuse the start");
    const MemoryGovernorSnapshot governor = harness.governor->snapshot();
    require(harness.events.outputs.contains(3) && !harness.events.usage.contains(1) && harness.model.suspensions == 0,
            std::string(tiered ? "with" : "without") +
                " the SSD cache, a start the host refused beside a lane in service was not met by its passes taking a "
                "queued chain: host headroom " +
                std::to_string(governor.hostHeadroomBytes) + ", waiting claims " +
                std::to_string(governor.claims.waiting) + ", kv " + std::to_string(memory.held("kv")) +
                ", host refused " + std::to_string(harness.governor->ledger().hostRefusedWaitingBytes()));
    require(!tiered || !harness.tier->writes.empty(), "the chain was not written to the SSD cache before it went");
    const uint32_t restores = harness.tier ? harness.tier->restores : 0;
    // The lane ends and the host's other memory leaves: the queued request starts.
    memory.setHost(other - 4 * kHostMarginBytes, MemoryPressure::Normal);
    harness.engine.cancel(1, 0.0);
    for (int each = 0; each < 20'000 && !idle(harness.engine); ++each)
      step();
    require(idle(harness.engine), "the requests did not finish");
    const auto at = std::ranges::find(harness.events.startIds, 2);
    require(at != harness.events.startIds.end() &&
                harness.events.starts[static_cast<size_t>(at - harness.events.startIds.begin())] ==
                    (tiered ? 1024u : 0u) &&
                (!tiered || harness.tier->restores > restores),
            std::string("the queued request ") +
                (tiered ? "did not restore its chain from the SSD cache" : "did not prefill its dropped chain again"));
  }
}

// Only a waiting start that the host refused, or critical pressure, lets the pass take it.
void testAHostPassForItsMarginAloneKeepsCertainReuse() {
  for (const bool tiered : {true, false}) {
    HarnessOptions options{.pages = 256, .memory = test::FakeMemory::Config{},
                           .shape = [](Executor &shape) { shape.maximumLanes = 1; }};
    if (tiered)
      options.tier = test::TierOptions{.capacity = 256, .transferLimit = 8};
    test::EngineHarness harness(std::move(options));
    harness.model.laneFootprintBytes = 64 * 1024;
    if (tiered) {
      harness.model.keptTier = std::make_shared<test::OffloadControl>();
      harness.model.keptTier->ready = true;
    }
    double pass = harness.now();
    bool refused = false;
    const auto step = [&] {
      if (!harness.engine.commandInFlight())
        harness.engine.collectLandings(harness.now());
      if (harness.now() >= pass) {
        static_cast<void>(harness.governor->controlPass(harness.now()));
        pass = harness.now() + 500.0;
      }
      if (!harness.tick())
        harness.advanceTo(harness.now() + 1.0);
      if (harness.tier)
        harness.tier->complete();
      harness.model.restoreControl->ready = true;
      refused = refused || harness.governor->ledger().hostRefusedWaitingBytes() != 0;
    };
    // The chain a queued request restores, its replay point at 1,024; the lane in service holds the model's one
    // lane, which the queued request waits for, not memory.
    const std::vector<uint32_t> chain(1025, 5);
    harness.engine.submit(harness.request(10, chain));
    harness.runUntilIdle();
    harness.engine.submit(maskedForeground(1, std::vector<uint32_t>(64, 1)));
    harness.runUntil([&] { return harness.events.maskRequests.size() == 1; }, "the lane did not wait for its mask");
    std::vector<uint32_t> next = chain;
    next.push_back(6);
    EngineRequest queued = harness.request(2, next);
    queued.deadlineMilliseconds = 1e9;
    harness.engine.submit(std::move(queued));
    // Other applications leave the host 1 MiB short of its margin.
    test::FakeMemory &memory = *harness.memory;
    const uint64_t other = memory.hostBytes() - memory.total() - test::GovernorLimits{}.hostSpareReserveBytes;
    memory.setHost(other - kHostMarginBytes + (1ULL << 20), MemoryPressure::Normal);
    for (const double end = harness.now() + 3000.0; harness.now() < end;)
      step();
    require(!refused, "the host refused a start");
    // The lane ends and the host's other memory leaves: the queued request starts.
    memory.setHost(other - 4 * kHostMarginBytes, MemoryPressure::Normal);
    harness.engine.cancel(1, 0.0);
    for (int each = 0; each < 20'000 && !idle(harness.engine); ++each)
      step();
    require(idle(harness.engine), "the requests did not finish");
    const auto at = std::ranges::find(harness.events.startIds, 2);
    const uint32_t start =
        at == harness.events.startIds.end() ? 0 : harness.events.starts[static_cast<size_t>(at - harness.events.startIds.begin())];
    require(start == 1024 && (!tiered || (harness.tier->writes.empty() && harness.tier->restores == 0)),
            std::string(tiered ? "with" : "without") +
                " the SSD cache, the host's pass for its margin alone took a queued chain: its request started at " +
                std::to_string(start) + ", writes " + std::to_string(harness.tier ? harness.tier->writes.size() : 0) +
                ", restores " + std::to_string(harness.tier ? harness.tier->restores : 0));
  }
}

// Certain reuse too, as fast as its writes land; the next turn restores it from the SSD cache, or prefills again.
void testAReleasedEngineGivesBackItsCache() {
  for (const bool tiered : {true, false}) {
    test::Weights weights;
    HarnessOptions options{.pages = 256, .extentPages = 16, .memory = test::FakeMemory::Config{}};
    options.engine.weights = WeightResidencyConfig{
        .weights = &weights, .admit = [](uint64_t, const std::function<void()> &allocate) -> metal::AllocationResult {
          allocate();
          return {};
        }};
    if (tiered)
      options.tier = test::TierOptions{.capacity = 256, .transferLimit = 8};
    test::EngineHarness harness(std::move(options));
    harness.model.laneFootprintBytes = 64 * 1024;
    if (tiered) {
      harness.model.keptTier = std::make_shared<test::OffloadControl>();
      harness.model.keptTier->ready = true;
    }
    // The control pass as the transport runs it, at a command-free point (MemoryControl::run): twice a second, and
    // at each wake while the last asked to go on.
    bool control = false, lands = false;
    double sampled = 0.0;
    const auto step = [&] {
      if (harness.now() >= sampled + 500.0) {
        control = true;
        sampled = harness.now();
      }
      if (control && !harness.engine.commandInFlight()) {
        harness.engine.collectLandings(harness.now());
        control = harness.governor->controlPass(harness.now());
      }
      // A tick that writes back a part of the weights changes nothing the harness's progress check reads: the
      // clock moves after every tick.
      static_cast<void>(harness.tick());
      harness.advanceTo(harness.now() + 1.0);
      // Every other wake finds nothing landed.
      if (harness.tier && (lands = !lands))
        harness.tier->complete();
      harness.model.restoreControl->ready = true;
    };
    test::FakeMemory &memory = *harness.memory;
    const std::vector<uint32_t> chain(1025, 5);
    harness.engine.submit(harness.request(1, chain));
    harness.runUntilIdle();
    for (const double end = harness.now() + 3000.0; harness.now() < end;)
      step();
    const uint32_t kept = harness.pool.snapshot().pagesPrefix;
    const uint64_t keptKv = memory.held("kv");
    require(kept != 0 && (!tiered || harness.tier->writes.empty()),
            "with its weights held, the idle engine's passes did not keep its cache in RAM: " +
                std::to_string(kept) + " pages cached");
    require(harness.engine.releaseWeights(), "the idle engine's weights were not released");
    for (const double end = harness.now() + kHostSettleMilliseconds; harness.now() < end;)
      step();
    // What stays is no cache: the empty extent the next request starts from, and the model's pooled lane buffers.
    const KvPoolSnapshot pool = harness.pool.snapshot();
    require(pool.pagesPrefix == 0 && memory.held("kv") <= 16 * 4096 && (!tiered || !harness.tier->writes.empty()),
            std::string(tiered ? "with" : "without") + " the SSD cache, the released engine kept its cache: " +
                std::to_string(pool.pagesPrefix) + " cached pages, kv " + std::to_string(memory.held("kv")) + " of " +
                std::to_string(keptKv) + " bytes, writes " +
                std::to_string(harness.tier ? harness.tier->writes.size() : 0));
    std::vector<uint32_t> next = chain;
    next.push_back(6);
    harness.engine.submit(harness.request(2, next));
    for (int each = 0; each < 20'000 && !idle(harness.engine); ++each)
      step();
    require(idle(harness.engine) && !weights.released(), "the next turn did not finish on restored weights");
    const auto at = std::ranges::find(harness.events.startIds, 2);
    const uint32_t start =
        at == harness.events.startIds.end() ? 0 : harness.events.starts[static_cast<size_t>(at - harness.events.startIds.begin())];
    require(start == (tiered ? 1024u : 0u) && (!tiered || harness.tier->restores != 0),
            std::string(tiered ? "with" : "without") + " the SSD cache, the next turn started at " +
                std::to_string(start) + ", restores " + std::to_string(harness.tier ? harness.tier->restores : 0));
  }
}

// A request that has not started ranks by the work its start restores: a cold start neither outranks a lane in
// prefill of its priority nor holds room that lane waits for.
void testAStartRanksByTheWorkItHolds() {
  test::EngineHarness harness({.pages = 256, .memory = test::FakeMemory::Config{}});
  EngineRequest lane = request(1, std::vector<uint32_t>(4000, 1));
  lane.deadlineMilliseconds = 1e9;
  harness.engine.submit(std::move(lane));
  harness.runUntil(
      [&] {
        const EngineSnapshot counts = harness.engine.snapshot();
        return !counts.activeRequests.empty() && counts.activeRequests.front().promptProcessed != 0 &&
               !harness.engine.commandInFlight();
      },
      "the long prompt did not run its first command");
  const auto rank = [&](uint64_t id) -> std::optional<ClaimRank> {
    for (const auto &[_, state] : harness.governor->ledger().claims())
      if (state.spec.requestId == id)
        return state.spec.rank;
    return std::nullopt;
  };
  std::optional<ClaimRank> started;
  harness.model.beginObserver = [&] {
    if (harness.model.lastBeginId == 2 && !started)
      started = rank(2);
  };
  EngineRequest start = request(2, std::vector<uint32_t>(3000, 2));
  start.deadlineMilliseconds = 1e9;
  harness.engine.submit(std::move(start));
  harness.runUntil([&] { return started.has_value(); }, "the start was never attempted");
  require(started->completedTokens == 0,
          "a cold start's claim counted " + std::to_string(started->completedTokens) +
              " tokens of its prompt as completed work");
}

// Three pages free; evicting a block starts a demotion whose page comes back with tier.complete().
struct LandingPages {
  LandingPages() {
    storage.budgetPages = 8;
    tier.transferLimit = 8;
    model.decodeFinishes = false;
    guardReleases(storage, engine);
    test::cacheBlocksUnderDiskStates(cache, 5);
    require(pool.freePageCount() == 3 && tier.demotions == 0, "the fixture's pages are off");
  }
  // A decoding lane of two pages whose fourth page waits for a demotion,
  // its claim holding the page that lands.
  void waitingDecoder(uint64_t id) {
    EngineRequest waiter = request(id, std::vector<uint32_t>(64, static_cast<uint32_t>(id)));
    waiter.maxNewTokens = 64;
    waiter.deadlineMilliseconds = 1e9;
    engine.submit(std::move(waiter));
    test::tickUntil(engine, now, [&] { return tier.demotions != 0 && !engine.commandInFlight(); },
                    "the decoding lane's growth did not wait for a demotion");
    require(pool.freePageCount() == 0 && governor().ledger().claimWaiting() && events.outputs[id].size() < 64,
            "the decoding lane does not wait on its claim for the page landing");
  }
  [[nodiscard]] MemoryGovernor &governor() const { return *config.governor; }
  // The KV pages the request holds, none before its lane begins.
  [[nodiscard]] size_t pages(uint64_t id) const {
    for (const ActiveRequestSnapshot &active : engine.snapshot().activeRequests)
      if (active.id == id && active.phase != Phase::Queued && active.phase != Phase::WaitingResources)
        return cache.pageTable(id).pages.size();
    return 0;
  }
  // Whether the request is listed as waiting for resources (suspended).
  [[nodiscard]] bool suspended(uint64_t id) const {
    for (const ActiveRequestSnapshot &active : engine.snapshot().activeRequests)
      if (active.id == id)
        return active.phase == Phase::WaitingResources;
    return false;
  }

  test::TestKvStorage storage{16, 4096, 4};
  KvPool pool{storage, 0};
  test::TestKvTier tier;
  engine::Cache cache{pool, &tier, test::ampleDiskBudget()};
  Executor model;
  Events events;
  const EngineConfig config = test::engineConfig({.maxContext = 102400});
  engine::Engine engine{config, cache, model, events};
  double now = 1;
};

// Memory on its way to a waiting claim lands for it: a claim ranked below cannot take it while it waits, one ranked
// above can, so prefills cannot starve waiting decoders.
void testLandingPaysItsOwnerFirst() {
  {
    // Arriving while the decoder waits for its landing, the prefill takes none of it.
    LandingPages landing;
    landing.waitingDecoder(1);
    landing.engine.submit(request(2, std::vector<uint32_t>(31, 2)));
    bool decoderSuspended = false;
    for (uint32_t step = 0; step < 400 && !idle(landing.engine); ++step) {
      static_cast<void>(landing.engine.tick(landing.now++));
      landing.tier.complete();
      decoderSuspended = decoderSuspended || landing.suspended(1);
      require(landing.pages(2) == 0 || landing.pages(1) >= 4 || landing.pool.freePageCount() != 0,
              "a prefill ranked below the waiting decoder took the page that landed for it");
    }
    require(idle(landing.engine) && !decoderSuspended && landing.events.failedCount == 0 &&
                landing.events.outputs[1].size() == 64 && landing.events.usage.contains(2),
            "the waiting decoder gave way to a prefill ranked below it, or the requests did not end");
  }
  {
    // A Foreground prompt ranks above a Normal decoder that waits: the room
    // the decoder's claim holds does not hold it back, and it runs first.
    LandingPages landing;
    landing.waitingDecoder(1);
    const size_t decoded = landing.events.outputs[1].size();
    EngineRequest foreground = request(2, std::vector<uint32_t>(31, 2));
    foreground.priority = RequestPriority::Foreground;
    foreground.deadlineMilliseconds = 1e9;
    landing.engine.submit(std::move(foreground));
    for (uint32_t step = 0; step < 400 && !landing.events.usage.contains(2); ++step) {
      static_cast<void>(landing.engine.tick(landing.now++));
      landing.tier.complete();
    }
    require(landing.events.usage.contains(2) && landing.events.outputs[1].size() == decoded,
            "a Foreground prompt waited behind the room a Normal decoder's claim holds");
    for (uint32_t step = 0; step < 400 && !idle(landing.engine); ++step) {
      static_cast<void>(landing.engine.tick(landing.now++));
      landing.tier.complete();
    }
    require(idle(landing.engine) && landing.events.failedCount == 0 && landing.events.outputs[1].size() == 64,
            "the decoder did not finish after the Foreground prompt");
  }
}

// A start that waits for the SSD cache's quota is no memory claim: nothing holds room for it, and the expert store
// regrows after the quiet period.
void testQuotaWaitIsNotAMemoryClaim() {
  Spilling spill(10);
  test::FakeElasticPool experts("experts", spill.host.memory, 4096, 1, 4, 8, 3);
  spill.model.experts = &experts;
  static_cast<void>(spill.host.governor.ledger().addPool(experts));
  // The first request commits 8 of the 10 slots; the second needs 4 for its
  // prompt and a page of output, and waits for them.
  spill.engine.submit(Spilling::prompt(1, 1, 2, 191));
  spill.runUntil([&] { return spill.events.outputs.contains(1); }, "the first request did not decode");
  spill.engine.submit(Spilling::prompt(2, 2, 3, 200));
  spill.runUntil([&] { return spill.engine.resourceWaitSnapshot(spill.now).diskQuota == 1; },
                 "the second request did not wait for the quota");
  for (int step = 0; step < 8; ++step) {
    static_cast<void>(spill.engine.tick(spill.now++));
    spill.tier.complete();
    const MemoryGovernorSnapshot memory = spill.host.governor.snapshot();
    require(spill.engine.resourceWaitSnapshot(spill.now).diskQuota == 1 &&
                !spill.host.governor.ledger().claimWaiting() && memory.claims.waiting == 0,
            "a start waiting for the SSD cache's quota waits for memory");
    if (!spill.engine.commandInFlight())
      static_cast<void>(spill.host.governor.controlPass(spill.now));
  }
  static_cast<void>(spill.host.governor.controlPass(spill.now + 1000.0 * kRegrowQuietSeconds));
  require(experts.shrinks == 0 && experts.units() == 4,
          "the expert store did not grow back while only the quota kept a start waiting: units " +
              std::to_string(experts.units()));
  spill.runUntilIdle();
  require(spill.events.completedCount == 2 && spill.events.failedCount == 0,
          "the start did not run once the quota it waited for came back");
}

// A state on disk at `prompt`'s 64 tokens, over KV in memory, as a start that adopts a persistent cache builds it.
void cacheDiskState(test::EngineHarness &harness, const std::vector<uint32_t> &prompt) {
  const test::ClaimScope start(*harness.governor, ClaimClass::Floor);
  harness.cache.beginRequest(999);
  require(harness.cache.ensureTokens(999, 64).granted(), "the disk state's KV was not allocated");
  test::demoteState(harness.cache, test::publishBlocks(harness.cache, 999, prompt, 64));
  harness.cache.endRequest(999);
}

// A state restored from disk takes its RAM copy in an Optional claim of its request, between commands, so the next
// request on the prompt reads no disk.
void testARestoredStateIsPromotedInAClaim() {
  const std::vector<uint32_t> prompt(65, 17);
  {
    test::EngineHarness harness({.memory = test::FakeMemory::Config{}});
    cacheDiskState(harness, prompt);
    harness.model.restoreControl->ready = true;
    harness.engine.submit(harness.request(1, prompt));
    harness.runUntilIdle();
    harness.engine.submit(harness.request(2, prompt));
    harness.runUntilIdle();
    const StateCacheSnapshot states = harness.cache.snapshot().stateCache;
    require(harness.model.diskReads == 1 && states.promotions == 1 && harness.model.heldStateBytes == 64 &&
                harness.events.completedCount == 2 && harness.events.failedCount == 0,
            "a restored state was not promoted into memory its claim was admitted: disk reads " +
                std::to_string(harness.model.diskReads) + ", promotions " + std::to_string(states.promotions) +
                ", state bytes " + std::to_string(harness.model.heldStateBytes));
  }
  {
    test::EngineHarness harness({.memory = test::FakeMemory::Config{}});
    cacheDiskState(harness, prompt);
    const std::shared_ptr<std::atomic<bool>> release = harness.model.holdCommands();
    harness.engine.submit(harness.request(1, prompt));
    harness.engine.submit(harness.request(2, std::vector<uint32_t>(31, 2)));
    harness.runUntil([&] { return harness.engine.commandInFlight() && harness.model.diskReads == 1; },
                     "the restore did not start beside a command in flight", 100);
    harness.memory->hold("limit", harness.governor->snapshot().headroomBytes - 32);
    harness.model.restoreControl->ready = true;
    static_cast<void>(harness.tick());
    const StateCacheSnapshot landed = harness.cache.snapshot().stateCache;
    require(harness.engine.commandInFlight() && landed.promotions == 0 && landed.promotionsSkipped == 0,
            "a restore that landed beside a command in flight gave up its copy before the command ended");
    harness.memory->release("limit", harness.memory->held("limit"));
    *release = true;
    harness.runUntilIdle();
    const StateCacheSnapshot states = harness.cache.snapshot().stateCache;
    require(harness.events.completedCount == 2 && harness.events.failedCount == 0 && states.promotions == 1 &&
                states.promotionsSkipped == 0,
            "a restore that landed beside a command in flight was not promoted once the command ended");
  }
}

// The prompt's claim leads by its arrival (ClaimRank::queued), yet the streams take an idle conversation's pages.
void testStreamsGrowBesideAWaitingPromptSentBeforeThem() {
  test::EngineHarness harness({.memory = test::FakeMemory::Config{}, .timing = &test::kM6FlashNextQ2});
  constexpr uint32_t page = KvCache::pageTokens;
  constexpr std::array<uint64_t, 2> streams{2, 3};
  // The idle conversation.
  harness.engine.submit(harness.request(1, std::vector<uint32_t>(8 * page + 1, 7)));
  harness.runUntilIdle();
  harness.model.decodeFinishes = false;
  // Each prompt fills its first extent, so that its next token grows its KV.
  for (const uint64_t id : streams) {
    EngineRequest stream = harness.request(id, std::vector<uint32_t>(4 * page, static_cast<uint32_t>(id)));
    stream.maxNewTokens = 4 * page;
    stream.deadlineMilliseconds = 1e12;
    harness.engine.submit(std::move(stream));
  }
  const auto outputs = [&](uint64_t id) {
    const auto found = harness.events.outputs.find(id);
    return found == harness.events.outputs.end() ? size_t{0} : found->second.size();
  };
  harness.runUntil(
      [&] { return outputs(streams[0]) && outputs(streams[1]) && !harness.engine.commandInFlight(); },
      "the streams did not decode");
  // The prompt's claim, of the streams' priority, waits for a landing it alone takes (the cached chain is set aside
  // meanwhile); the landing then leaves, so nothing lands for the streams, and the claim holds its need.
  MemoryLedger &ledger = harness.governor->ledger();
  const uint64_t pageBytes = harness.cache.bytesPerPage(kv::PageForm::Full);
  LandingUnit landing(64 * pageBytes);
  ledger.removeSource(harness.cache);
  ledger.addSource(landing);
  ClaimSpec spec{.rank = {.priority = static_cast<uint8_t>(RequestPriority::Background) -
                                      static_cast<uint8_t>(RequestPriority::Normal),
                          .queued = 1},
                 .kvGrowth = true,
                 .priority = RequestPriority::Normal};
  const ClaimId prompt = ledger.open(spec);
  require(ledger.free(prompt, {.bytes = 64 * pageBytes}, 0, MemoryPressure::Normal).outcome == FreeOutcome::Pending &&
              ledger.claim(prompt).waiting,
          "the prompt's claim did not wait for the landing");
  ledger.removeSource(landing);
  ledger.addSource(harness.cache);
  harness.memory->hold("limit", harness.governor->snapshot().headroomBytes - 32);
  const std::array<size_t, 2> decoded{outputs(streams[0]), outputs(streams[1])};
  const auto grew = [&](size_t index) { return outputs(streams[index]) >= decoded[index] + 2 * page; };
  size_t seen = decoded[0] + decoded[1];
  double last = harness.now();
  harness.runUntil(
      [&] {
        if (const size_t now = outputs(streams[0]) + outputs(streams[1]); now != seen) {
          seen = now;
          last = harness.now();
        }
        return (grew(0) && grew(1)) || harness.now() > last + 2'000.0 ||
               harness.engine.snapshot().resourceSuspensions;
      },
      "the streams neither decoded two pages more, stopped for 2 s nor were suspended");
  const uint64_t suspensions = harness.engine.snapshot().resourceSuspensions;
  require(grew(0) && grew(1) && suspensions == 0 && ledger.claim(prompt).waiting,
          "beside the room the prompt's claim holds, the streams decoded " +
              std::to_string(outputs(streams[0]) - decoded[0]) + " and " +
              std::to_string(outputs(streams[1]) - decoded[1]) + " tokens and stopped " +
              std::to_string((harness.now() - last) / 1000.0) + " s, with " + std::to_string(suspensions) +
              " suspensions");
  ledger.close(prompt);
  harness.memory->release("limit", harness.memory->held("limit"));
  harness.runUntilIdle();
  require(harness.events.completedCount == 3 && harness.events.failedCount == 0, "the streams did not finish");
}

// A lane below a waiting claim, refused an extent by the host, takes in place the pages it lacks beyond those held
// for the claim, and keeps its lane.
void testALaneBelowAWaitingClaimTakesWhatItLacksBeyondTheHeldPages() {
  test::EngineHarness harness({.memory = test::FakeMemory::Config{}});
  constexpr uint32_t page = KvCache::pageTokens;
  harness.engine.submit(harness.request(1, std::vector<uint32_t>(8 * page + 1, 7)));
  harness.runUntilIdle();
  harness.model.decodeFinishes = false;
  EngineRequest lane = harness.request(2, std::vector<uint32_t>(page + 1, 3));
  lane.maxNewTokens = 4 * page;
  harness.engine.submit(std::move(lane));
  harness.runUntil([&] { return harness.events.outputs.contains(2) && !harness.engine.commandInFlight(); },
                   "the lane did not decode");
  // The claim takes the landing alone: the cached chain, which costs
  // nothing at the harness's rates, is set aside meanwhile.
  MemoryLedger &ledger = harness.governor->ledger();
  LandingUnit landing(8 * harness.cache.bytesPerPage(kv::PageForm::Full));
  ledger.removeSource(harness.cache);
  ledger.addSource(landing);
  const ClaimId waiter = ledger.open({.cls = ClaimClass::InService, .rank = {.priority = 2}});
  const ClaimId below = ledger.open({.cls = ClaimClass::InService, .rank = {.priority = 1}});
  require(ledger.free(waiter, {.bytes = 8 * harness.cache.bytesPerPage(kv::PageForm::Full)}, 0, MemoryPressure::Normal)
                  .outcome == FreeOutcome::Pending &&
              ledger.claim(waiter).waiting && ledger.heldPages(below, 0)[0] == 8,
          "the Foreground claim did not wait for 8 pages' bytes");
  ledger.close(below);
  ledger.removeSource(landing);
  ledger.addSource(harness.cache);
  harness.memory->setHost(harness.memory->hostBytes() - (2ULL << 30) - kHostMarginBytes / 2, MemoryPressure::Normal);
  harness.runUntil(
      [&] {
        return harness.events.outputs.at(2).size() >= 2 * page || harness.engine.snapshot().resourceSuspensions;
      },
      "the lane neither decoded past its next page nor was suspended");
  const uint64_t suspensions = harness.engine.snapshot().resourceSuspensions;
  const uint32_t free = harness.pool.freePageCount(kv::PageForm::Full);
  require(suspensions == 0 && free >= 8,
          "a lane below a waiting claim refused an extent by the host did not take what it lacked beyond the held "
          "pages, or took them: " +
              std::to_string(suspensions) + " suspensions, " + std::to_string(free) + " free pages");
  ledger.close(waiter);
  harness.memory->setHost(test::FakeMemory::Config{}.otherBytes, MemoryPressure::Normal);
  harness.runUntilIdle();
  require(harness.events.completedCount == 2 && harness.events.failedCount == 0, "the lane did not finish");
}

// A command that captures a checkpoint and the prompt's replay point reserves both in the replay point's claim, and
// takes the checkpoint's buffers only when refused.
void testAReplayPointBesideACheckpointIsReservedInAClaim() {
  PassesUnderALimit passes(1ULL << 30);
  passes.submit(1, 6145, RequestPriority::Normal);
  passes.runUntil([&] { return idle(passes.engine); }, "the prompt did not finish");
  const EngineSnapshot counts = passes.engine.snapshot();
  require(test::capturedStates(passes.model, 1) ==
                  std::vector<std::pair<uint32_t, uint64_t>>{{4096, 6145}, {6144, 6145}} &&
              counts.checkpointPublications == 1 && counts.replayStatePublications == 1 &&
              passes.model.heldStateBytes == 128 && passes.events.usage.contains(1) &&
              passes.events.failedCount == 0,
          "the command did not capture the checkpoint and the replay point in buffers of their own: "
          "checkpoints " + std::to_string(counts.checkpointPublications) + ", replay points " +
              std::to_string(counts.replayStatePublications) + ", state bytes " +
              std::to_string(passes.model.heldStateBytes));
}

// Engines on one governor offer a shared cache to the ledger once, and an engine that ended leaves nothing of its
// own.
void testEnginesOnOneGovernorOfferTheCacheOnce() {
  test::GovernedHost host;
  test::TestKvStorage storage{64, 100, 4};
  KvPool pool{storage, 0};
  engine::Cache cache{pool, nullptr, nullptr};
  Executor model;
  Events events;
  // A cached chain of two extents, one of which the host's claim may take.
  const std::vector<uint32_t> prompt(8 * KvCache::pageTokens, 9);
  cache.beginRequest(900);
  require(cache.ensureTokens(900, prompt.size()).granted(), "the cached chain's KV was not allocated");
  static_cast<void>(test::publishBlocks(cache, 900, prompt, static_cast<uint32_t>(prompt.size())));
  cache.endRequest(900);
  const ClaimSpec spec{.cls = ClaimClass::Host};
  const auto found = [&] { return host.governor.available(spec, {.bytes = std::numeric_limits<uint64_t>::max()}); };
  engine::Engine first{host.connect({}), cache, model, events};
  const uint64_t once = found();
  require(once != 0, "the cache offered the host nothing");
  {
    engine::Engine second{host.connect({}), cache, model, events};
    require(found() == once, "a second engine over the cache made its units count twice: " + std::to_string(found()) +
                                 " bytes for " + std::to_string(once));
  }
  require(found() == once, "an engine that ended left what it registered with the ledger");
}

// A request's TTFT splits into the commands that held it, each interval once by precedence; the parts are what
// those commands ran and never exceed the TTFT.
void testTtftPartsSumToTtft() {
  test::EngineHarness harness({.pages = 256, .timing = &test::kM6FlashNextQ2});
  harness.model.decodeFinishes = false;
  EngineRequest decoder = harness.request(1, std::vector<uint32_t>(40, 1));
  decoder.maxNewTokens = 64;
  decoder.deadlineMilliseconds = 1e9;
  harness.engine.submit(std::move(decoder));
  harness.runUntil([&] { return harness.events.outputs.contains(1); }, "the decoder did not decode");
  const double arrived = harness.now();
  for (const uint64_t id : {2, 3}) {
    EngineRequest prompt = harness.request(id, std::vector<uint32_t>(3000, static_cast<uint32_t>(id)));
    prompt.maxNewTokens = 2;
    prompt.deadlineMilliseconds = 1e9;
    harness.engine.submit(std::move(prompt));
  }
  harness.runUntil([&] { return harness.events.tokenTimes.contains(2) && harness.events.tokenTimes.contains(3); },
                   "the prompts did not answer");
  for (const uint64_t id : {2, 3}) {
    const double first = harness.events.tokenTimes.at(id).front();
    TtftParts expected{};
    for (const test::EngineHarness::Command &command : harness.commands()) {
      const double from = std::max(command.startMilliseconds, arrived);
      const double to = std::min(command.startMilliseconds + command.wallMilliseconds, first);
      if (to <= from)
        continue;
      const bool own = std::ranges::find(command.lanes, id) != command.lanes.end();
      const TtftPart part = command.kind == WorkKind::Decode ? TtftPart::Decode
                            : own                            ? TtftPart::OwnPrefill
                                                             : TtftPart::OtherPrefill;
      expected[static_cast<size_t>(part)] += to - from;
    }
    const TtftParts &parts = harness.events.ttftParts.at(id);
    double counted = 0.0;
    for (size_t part = 0; part < kTtftParts; ++part) {
      require(std::abs(parts[part] - expected[part]) < 1e-6,
              "request " + std::to_string(id) + "'s TTFT part " + std::to_string(part) + " was " +
                  std::to_string(parts[part]) + " ms, not the " + std::to_string(expected[part]) +
                  " ms its commands ran");
      counted += parts[part];
    }
    require(parts[static_cast<size_t>(TtftPart::OwnPrefill)] > 0.0 &&
                parts[static_cast<size_t>(TtftPart::Decode)] > 0.0 && counted <= first - arrived + 1e-6,
            "the TTFT parts did not cover the commands that held the prompt within its TTFT");
  }
}

// Two prompts whose claims wait for `landing`: the first runs a command, then the second, of fewer rows than the first
// has left, leads, its plans leaving the first out.
struct LeftOutLane final {
  test::EngineHarness harness{{.pages = 256, .memory = test::FakeMemory::Config{}, .timing = &test::kM6FlashNextQ2}};
  MemoryLedger &ledger = harness.governor->ledger();
  LandingUnit landing{1ULL << 30};

  LeftOutLane() {
    EngineRequest first = harness.request(1, std::vector<uint32_t>(5048, 1));
    first.maxNewTokens = 2;
    first.deadlineMilliseconds = 1e9;
    harness.engine.submit(std::move(first));
    harness.runUntil([&] { return harness.commands().size() == 1 && !harness.engine.commandInFlight(); },
                     "the first prompt did not run its first command");
    harness.model.beginObserver = [this] {
      harness.memory->hold("limit", harness.governor->snapshot().headroomBytes - 32);
      ledger.addSource(landing);
    };
    EngineRequest second = harness.request(2, std::vector<uint32_t>(2900, 2));
    second.maxNewTokens = 2;
    second.deadlineMilliseconds = 1e9;
    harness.engine.submit(std::move(second));
    harness.runUntil([&] { return waiting(1) && waiting(2); }, "the claims did not wait for the landing");
  }
  ~LeftOutLane() { ledger.removeSource(landing); }
  LeftOutLane(const LeftOutLane &) = delete;
  LeftOutLane &operator=(const LeftOutLane &) = delete;

  [[nodiscard]] bool waiting(uint64_t id) const {
    return std::ranges::any_of(ledger.claims(), [&](const auto &entry) {
      return entry.second.spec.requestId == id && entry.second.waiting;
    });
  }
};

// A lane a prefill command leaves out while it is ready to retry waits for that command, not on its claim: its claim
// holds no room the command's lanes must take for it, and its TTFT counts the command as another's prefill.
void testALaneAPlanLeavesOutWaitsForItsCommandNotOnItsClaim() {
  LeftOutLane lanes;
  test::EngineHarness &harness = lanes.harness;
  bool heldWhileLeftOut = false;
  harness.model.submitObserver = [&] { heldWhileLeftOut = heldWhileLeftOut || lanes.waiting(1); };
  harness.memory->release("limit", harness.memory->held("limit"));
  lanes.landing.landed = true;
  const size_t before = harness.commands().size();
  harness.runUntil([&] { return harness.events.tokenTimes.contains(1); }, "the first prompt did not answer");
  harness.model.submitObserver = nullptr;
  const test::EngineHarness::Command &leftOut = harness.commands().at(before);
  require(leftOut.lanes == std::vector<uint64_t>{2}, "the second prompt's command did not leave the first out");
  const TtftParts &parts = harness.events.ttftParts.at(1);
  require(!heldWhileLeftOut && parts[static_cast<size_t>(TtftPart::OtherPrefill)] >= leftOut.wallMilliseconds &&
              parts[static_cast<size_t>(TtftPart::ClaimWait)] < leftOut.wallMilliseconds,
          "a lane the command left out waited on its claim: claim wait " +
              std::to_string(parts[static_cast<size_t>(TtftPart::ClaimWait)]) + " ms, other prefill " +
              std::to_string(parts[static_cast<size_t>(TtftPart::OtherPrefill)]) + " ms, the command " +
              std::to_string(leftOut.wallMilliseconds) + " ms");
  harness.runUntilIdle();
  require(harness.events.completedCount == 2 && harness.events.failedCount == 0, "the prompts did not finish");
}

// A lane each retry's plan leaves out before it retries it in turn holds room for the resource wait's limit from its
// first refusal that waited, not from its latest.
void testALeftOutLaneHoldsRoomForTheLimitFromItsFirstWait() {
  LeftOutLane lanes;
  test::EngineHarness &harness = lanes.harness;
  const double waited = harness.now();
  double lastHeld = waited;
  harness.runUntil(
      [&] {
        if (lanes.waiting(1))
          lastHeld = harness.now();
        return harness.now() >= waited + 2 * kResourceWaitTimeoutMilliseconds || harness.events.failedCount == 2;
      },
      "the waits did not end", 10'000'000);
  require(lastHeld < waited + kResourceWaitTimeoutMilliseconds + kResourceRetryBackoffMilliseconds,
          "the left-out lane's claim held room " + std::to_string(lastHeld - waited) + " ms after it first waited");
}

// A lane alone in service grows into the pooled buffers a lane starts from once nothing else meets its KV: the memory
// plan gives one lane the whole context beside its own state, not beside a second lane's.
void testALoneLaneGrowsIntoThePooledLaneBuffers() {
  constexpr uint64_t kPageBytes = 4096, kLane = 64 * 1024;
  constexpr uint32_t kPages = 256;
  test::EngineHarness harness(
      {.pages = kPages, .memory = test::FakeMemory::Config{}, .limits = {.limitBytes = kLane + kPages * kPageBytes}});
  harness.model.laneFootprintBytes = kLane;
  // Request 1 runs beside request 2's first command and ends, leaving its
  // lane's buffers in the pool; request 2's KV then needs them.
  bool beside = false;
  harness.model.beginObserver = [&] {
    beside = beside || (harness.model.lastBeginId == 2 && harness.model.requests.contains(1));
  };
  for (const auto &[id, tokens] : {std::pair<uint64_t, uint32_t>{1, 40}, {2, 7800}}) {
    EngineRequest value = harness.request(id, std::vector<uint32_t>(tokens, static_cast<uint32_t>(id)));
    value.deadlineMilliseconds = 1e9;
    harness.engine.submit(std::move(value));
  }
  harness.runUntilIdle();
  require(beside, "request 2 did not start beside request 1");
  require(harness.events.completedCount == 2 && harness.events.failedCount == 0,
          "a lone lane whose context fits beside its own state failed: " +
              std::to_string(harness.events.failedCount) + " failed, " +
              std::to_string(harness.model.pooledLaneBytes) + " bytes of a lane's buffers kept in the pool");
}

// Until it held no request for WriteBehind::kDelayMilliseconds; then all but those the next lane starts from go.
void testAnIdleEnginesPoolKeepsTheNextLanesBuffers() {
  constexpr uint64_t kLane = 64 * 1024;
  constexpr uint32_t kLanes = 4;
  test::EngineHarness harness({.pages = 256, .memory = test::FakeMemory::Config{}});
  Executor &model = harness.model;
  model.laneFootprintBytes = kLane;
  // Commands of 500 ms on the harness's clock, each request decoding to its length.
  model.clock = [&] { return harness.now(); };
  model.commandTimes = [](const BatchPlan &, std::span<const ModelBatchItem>) {
    return test::CommandTimes{.wallMilliseconds = 500.0};
  };
  model.decodeFinishes = false;
  const test::FakeMemory &memory = *harness.memory;
  // The control pass at every command-free point, and twice a second while nothing is due, as the transport runs
  // it (MemoryControl::run).
  const auto serveUntil = [&](const auto &done) {
    while (!done()) {
      if (!harness.engine.commandInFlight()) {
        harness.engine.collectLandings(harness.now());
        static_cast<void>(harness.governor->controlPass(harness.now()));
      }
      if (!harness.tick())
        harness.advanceTo(harness.now() + 500.0);
    }
  };
  const auto serveFor = [&](double milliseconds) {
    const double end = harness.now() + milliseconds;
    serveUntil([&] { return harness.now() >= end; });
  };
  const auto pooled = [&] { return model.pooledLaneBytes + model.reclaimableIdleStateBytes; };
  const auto describe = [&] {
    return std::to_string(pooled()) + " bytes pooled of " + std::to_string(memory.held("states")) +
           " state bytes held, " + std::to_string(harness.events.completedCount) + " completed, " +
           std::to_string(harness.events.failedCount) + " failed";
  };
  uint64_t id = 0;
  // `count` requests of 64 tokens of their ids, each decoding `tokens` within a minute.
  const auto submit = [&](uint32_t count, uint32_t tokens) {
    for (uint32_t request = 0; request < count; ++request) {
      ++id;
      EngineRequest value = harness.request(id, std::vector<uint32_t>(64, static_cast<uint32_t>(id)));
      value.maxNewTokens = tokens;
      value.deadlineMilliseconds = harness.now() + 60'000.0;
      harness.engine.submit(std::move(value));
    }
  };
  const auto completed = [&](uint64_t requests) {
    return harness.events.completedCount == requests && harness.events.failedCount == 0;
  };
  for (int turn = 0; turn < 5; ++turn) {
    submit(kLanes, 1);
    serveFor(8000.0);
    require(idle(harness.engine) && completed(id) && pooled() == kLanes * kLane,
            "turns 8 s apart did not start from the pooled buffers of the turns before: " + describe() +
                " after turn " + std::to_string(turn + 1));
  }
  // A request decodes on past 10 s from when the engine last held none, and three turns end beside it: the passes
  // keep their lanes' buffers.
  submit(1, 64);
  for (int turn = 0; turn < 3; ++turn) {
    submit(kLanes - 1, 1);
    serveUntil([&] { return harness.events.completedCount + harness.events.failedCount == id - 1; });
    serveFor(2000.0);
    require(completed(id - 1) && pooled() == (kLanes - 1) * kLane,
            "a pass gave back the pooled buffers of turns that ended beside a request in service: " + describe() +
                " after turn " + std::to_string(turn + 1));
  }
  serveUntil([&] { return idle(harness.engine); });
  serveFor(9500.0);
  require(completed(id) && pooled() == kLanes * kLane,
          "9.5 s without a request gave back pooled buffers: " + describe());
  // The lanes' buffers beyond one, and those of the states the cache let go of.
  const uint64_t idleBytes = (kLanes - 1) * kLane + *model.evictedStateBytes;
  const uint64_t held = memory.held("states");
  serveFor(1000.0);
  require(pooled() == kLane && memory.held("states") == held - idleBytes,
          "10 s without a request did not leave the pool with the buffers the next lane starts from alone: " +
              describe() + ", " + std::to_string(idleBytes) + " bytes idle before");
  submit(kLanes, 1);
  serveUntil([&] { return idle(harness.engine); });
  require(completed(id) && pooled() == kLanes * kLane,
          "the turns after the pool gave back its buffers did not allocate their own: " + describe());
}

// Every extent is allocated and the budget not reached.
void testTheRequestAfterAWholeContextLaneTakesItsCachedPages() {
  constexpr uint64_t kPageBytes = 4096, kLane = 64 * 1024;
  constexpr uint32_t kPages = 256, kExtentPages = 32;
  test::EngineHarness harness({.pages = kPages,
                               .extentPages = kExtentPages,
                               .engine = {.maxContext = kPages * kv::kPageTokens - 7},
                               .memory = test::FakeMemory::Config{},
                               .limits = {.limitBytes = kLane + kPages * kPageBytes}});
  harness.model.laneFootprintBytes = kLane;
  uint64_t completed = 0;
  for (const auto &[id, tokens] : {std::pair<uint64_t, uint32_t>{1, 8100}, {2, 2000}}) {
    EngineRequest value = harness.request(id, std::vector<uint32_t>(tokens, static_cast<uint32_t>(id)));
    value.deadlineMilliseconds = 1e12;
    harness.engine.submit(std::move(value));
    harness.runUntilIdle();
    require(harness.events.completedCount == ++completed && harness.events.failedCount == 0,
            "request " + std::to_string(id) + " did not complete: " + std::to_string(harness.events.failedCount) +
                " failed");
  }
}

// Eight requests near the whole context that share a prefix arrive at once under the budget of one lane and the
// whole KV: each fits alone, so each completes, whatever extent and lane sizes and prefix.
void testRequestsNearTheWholeContextOnASharedPrefixAllComplete() {
  constexpr uint64_t kPageBytes = 4096;
  constexpr uint32_t kPages = 256;
  struct Shape final {
    uint32_t extentPages;
    uint64_t laneBytes;
    uint32_t prefix;
  };
  for (const Shape shape : {Shape{32, 64 * 1024, 1024}, Shape{32, 300 * 1024, 2048}, Shape{4, 96 * 1024, 0},
                            Shape{32, 0, 1024}}) {
    test::EngineHarness harness({.pages = kPages,
                                 .extentPages = shape.extentPages,
                                 .engine = {.maxContext = kPages * kv::kPageTokens - 7},
                                 .memory = test::FakeMemory::Config{},
                                 .limits = {.limitBytes = shape.laneBytes + kPages * kPageBytes}});
    harness.model.laneFootprintBytes = shape.laneBytes;
    uint64_t id = 1;
    for (const uint32_t tokens : {7800U, 3000U, 6000U, 8100U, 2000U, 7000U, 5000U, 7900U}) {
      std::vector<uint32_t> prompt(tokens, 7);
      for (uint32_t index = shape.prefix; index < tokens; ++index)
        prompt[index] = static_cast<uint32_t>(1000 + id * 13 + index % 11);
      EngineRequest value = harness.request(id++, std::move(prompt));
      value.deadlineMilliseconds = 1e12;
      harness.engine.submit(std::move(value));
    }
    harness.runUntilIdle();
    require(harness.events.completedCount == 8 && harness.events.failedCount == 0,
            "of eight requests that each fit alone (extents of " + std::to_string(shape.extentPages) +
                " pages, a lane of " + std::to_string(shape.laneBytes) + " bytes, a prefix of " +
                std::to_string(shape.prefix) + " tokens), " + std::to_string(harness.events.failedCount) +
                " failed");
  }
}

// Its take reports bytes it does not free, so a count finds room that the attempt then does not.
class PhantomRoom final : public VictimSource {
public:
  PhantomRoom(uint64_t target, uint64_t bytes) : target(target), bytes_(bytes) {}
  [[nodiscard]] std::string_view name() const noexcept override { return "phantom"; }
  [[nodiscard]] std::optional<Victim> peek(const VictimQuery &query, const Victim *after) const override {
    if (!armed || after || query.requestId != target)
      return std::nullopt;
    return Victim{.key = 1, .bytes = bytes_, .sized = false};
  }
  FreeResult take(const VictimQuery &, const Victim &) override {
    armed = false;
    ++taken;
    return {FreeOutcome::Met, bytes_};
  }
  uint64_t target;
  bool armed = false;
  uint32_t taken = 0;

private:
  uint64_t bytes_;
};

// The limit of the wait tests: 512 pages of 4 KiB and a page for the states, 16,384 tokens of KV.
constexpr uint64_t kWaitLimitBytes = 513 * 4096;

// A harness of 1,024 pages under kWaitLimitBytes whose decodes go on to their output limit, its commands taking an
// M6's times if `timed`.
std::unique_ptr<test::EngineHarness> waitHarness(bool timed = false) {
  auto harness = std::make_unique<test::EngineHarness>(HarnessOptions{.pages = 1024,
                                                                      .memory = test::FakeMemory::Config{},
                                                                      .limits = {.limitBytes = kWaitLimitBytes},
                                                                      .timing = timed ? &test::kM6FlashNextQ2 : nullptr});
  harness->model.decodeFinishes = false;
  return harness;
}

// A request of `tokens` tokens of `value`, then `suffix` tokens of value + 1000, for `output` tokens, with no deadline
// of its own.
EngineRequest waitRequest(uint64_t id, uint32_t tokens, uint32_t value, uint32_t output, uint32_t suffix = 0) {
  std::vector<uint32_t> prompt(tokens, value);
  for (uint32_t index = 0; index < suffix; ++index)
    prompt.push_back(value + 1000 + index);
  EngineRequest result = request(id, prompt);
  result.maxNewTokens = output;
  result.deadlineMilliseconds = 1e12;
  return result;
}

// One command tick and a settled second between host samples.
void settledTick(test::EngineHarness &h) {
  if (!h.engine.commandInFlight()) {
    h.engine.collectLandings(h.now());
    static_cast<void>(h.governor->controlPass(h.now()));
  }
  static_cast<void>(h.tick());
  h.advanceTo(h.now() + kHostSettleMilliseconds);
}

// Even if an earlier start took a state it probed this tick.
void testAStartPaysForThePrefixItActuallyRestoresAndWholeExtents() {
  enum class Case { WholeExtents, Shared, Restored };
  for (const Case test : {Case::WholeExtents, Case::Shared, Case::Restored}) {
    const bool shared = test == Case::Shared;
    const bool restored = test == Case::Restored;
    const uint32_t extent = test == Case::WholeExtents ? 16 : 4;
    test::EngineHarness h({.pages = 4096, .pageBytes = 16, .extentPages = extent, .memory = test::FakeMemory::Config{},
                           .limits = {.limitBytes = 32768}});
    h.model.restoreControl->ready = true;
    h.model.decodeFinishes = false;
    h.model.laneFootprintBytes = restored ? 192 : shared ? 448 : 64;
    h.model.statesLacked = [] { return std::nullopt; };
    const auto submit = [&](uint64_t id, uint32_t tokens, uint32_t first, uint32_t output) {
      EngineRequest req = waitRequest(id, tokens, first, output);
      std::iota(req.prompt.begin(), req.prompt.end(), first);
      req.generationPromptTokens = 7;
      h.engine.submit(std::move(req));
    };
    for (uint32_t i = 0; i < (shared ? 2u : 1u); ++i) {
      submit(100 + i, restored ? 768 : shared ? 4096 : 1024, 100000 + i * 10000, 1);
      h.runUntilIdle();
    }
    submit(1, 60, 1, 240);
    if (restored) {
      h.runUntil([&] { return h.events.outputs.contains(1); }, "the first lane did not start");
      submit(99, 60, 99900, 4);
      h.runUntil([&] { return h.events.usage.contains(99); }, "the second lane did not finish");
      require(!h.model.startStateBytes(), "the pool did not keep the second lane");
    }
    h.runUntil([&] { return h.events.outputs[1].size() >= 25; }, "the first lane did not decode");
    test::FakeMemory &memory = *h.memory;
    const uint64_t before = memory.total();
    const size_t mark = memory.changes().size();
    memory.setHost(memory.otherBytes(), MemoryPressure::Warning);
    h.governor->setPressure(MemoryPressure::Warning);
    if (restored) {
      // Its state and KV through the first verification are already
      // there. It can restore the old conversation before the host takes it.
      submit(2, 768, 100000, 48);
      submit(3, 768, 100000, 48);
      settledTick(h);
      settledTick(h);
      require(h.model.requests.contains(2) && h.model.requests.at(2).resident, "a pooled restore did not start");
      memory.setHost(memory.otherBytes(), MemoryPressure::Critical);
      h.governor->setPressure(MemoryPressure::Critical);
    } else if (shared) {
      submit(2, 4096, 100000, 32);
      submit(3, 4096, 110000, 32);
      submit(4, 4096, 100000, 32);
    } else {
      submit(2, 940, 20000, 4);
    }
    for (int tick = 0; tick < 128; ++tick)
      settledTick(h);
    for (size_t i = mark; i < memory.changes().size(); ++i)
      require(memory.changes()[i].totalAfter <= before, "the start left an unfunded prefill");
    require(h.events.outputs.at(1).size() > 25, "the starts stopped the lane in service");
    memory.setHost(memory.otherBytes(), MemoryPressure::Normal);
    h.governor->setPressure(MemoryPressure::Normal);
    h.runUntilIdle();
    require(!h.events.failedCount && h.events.outputs.at(1).size() == 240, "the first lane did not finish");
    if (restored)
      require(h.engine.snapshot().resourceSuspensions <= 1, "a pooled restore repeatedly yielded under pressure");
    for (uint64_t id = 2; id <= (restored ? 3u : shared ? 4u : 2u); ++id)
      require(h.events.outputs.at(id).size() == (restored ? 48u : shared ? 32u : 4u),
              "a waiting prompt did not finish");
  }
}

// The next request reuses the ended lane's buffers, but must not grow past the host as if in service.
void testAPooledLaneNeedsItsOwnKvWhileTheHostIsShort() {
  // A cached checkpoint on an unrelated prompt must not block reclaim
  // for the running lane's reply and leave the next lane waiting.
  enum class Case { Short, NeedsGrowth, UnrelatedCheckpoint };
  for (const auto scenario : {Case::Short, Case::NeedsGrowth, Case::UnrelatedCheckpoint}) {
    const bool fits = scenario == Case::Short;
    const bool unrelated = scenario == Case::UnrelatedCheckpoint;
    test::EngineHarness h({.pages = 4096, .pageBytes = 16, .extentPages = 16, .memory = test::FakeMemory::Config{},
                           .limits = {.limitBytes = 32768}, .shape = [](Executor &m) { m.maximumLanes = m.lanes = 2; }});
    h.model.restoreControl->ready = true;
    h.model.decodeFinishes = false;
    h.model.laneFootprintBytes = 384;
    h.model.statesLacked = [] { return std::nullopt; };
    h.engine.submit(waitRequest(100, unrelated ? 8199 : 2304, 10, 1));
    h.runUntilIdle();
    if (unrelated)
      require(h.cache.snapshot().stateCache.checkpointEntries == 1, "the unrelated checkpoint is missing");
    h.engine.submit(waitRequest(1, unrelated ? 47 : 60, 1, 240));
    h.runUntil([&] { return h.events.outputs.contains(1); }, "the first lane did not start");
    h.engine.submit(waitRequest(99, 32, 99, 4));
    h.runUntil([&] { return h.events.outputs[99].size() >= 2 && !h.engine.commandInFlight(); },
               "the second lane did not decode");
    auto &memory = *h.memory;
    const uint64_t before = memory.total();
    const uint64_t other = memory.otherBytes();
    const uint64_t debt = unrelated ? 512 : 1024;
    memory.setHost(memory.hostBytes() - test::GovernorLimits{}.hostSpareReserveBytes - kHostMarginBytes - before + debt,
                   MemoryPressure::Warning);
    h.governor->setPressure(MemoryPressure::Warning);
    const double deadline = h.now() + kHostSettleMilliseconds;
    const auto advance = [&] {
      if (!h.engine.commandInFlight()) {
        h.engine.collectLandings(h.now());
        static_cast<void>(h.governor->controlPass(h.now()));
      }
      static_cast<void>(h.tick());
      h.advanceTo(h.now() + 20);
    };
    while (!h.events.usage.contains(99) && h.now() < deadline)
      advance();
    if (!unrelated)
      require(memory.total() < before, "the host did not reclaim memory before settling");
    require(!h.model.startStateBytes() && h.now() < deadline,
            "fixture did not leave a pooled lane during the host's settling interval");
    const uint64_t held = memory.total();
    const size_t mark = memory.changes().size(), progress = h.events.outputs.at(1).size();
    h.engine.submit(waitRequest(2, fits ? 16 : 3113, 10, fits ? 1 : 31));
    while (h.now() < deadline)
      advance();
    require(h.events.outputs.at(1).size() > progress, "the pooled request stopped in-service work");
    require(h.events.outputs.contains(2) == (fits || unrelated), "the host deficit blocked in-place work or admitted growth");
    for (size_t i = mark; i < memory.changes().size(); ++i)
      require(memory.changes()[i].totalAfter <= held, "a pooled start enlarged the host deficit");
    memory.setHost(other, MemoryPressure::Normal);
    h.governor->setPressure(MemoryPressure::Normal);
    h.runUntilIdle();
    require(!h.events.failedCount && h.events.outputs.at(1).size() == 240 &&
                h.events.outputs.at(2).size() == (fits ? 1u : 31u),
            "a lane did not finish after the host recovered");
  }
}

// A second request under macOS's warning pays the host's deficit and its own lane with one chunk of the expert store,
// though the host's counters show the release late.
void testAStartPaysALaggingHostWithOneStoreChunk() {
  for (const double lag : {0.0, 900.0}) {
    test::EngineHarness h({.pages = 4096, .pageBytes = 16, .extentPages = 8,
                           .memory = test::FakeMemory::Config{.readingLagMilliseconds = lag},
                           .limits = {.limitBytes = 8 * 32768}, .shape = [](Executor &m) { m.maximumLanes = m.lanes = 2; }});
    test::FakeElasticPool experts("experts", *h.memory, 4096, 2, 14, 14, 14);
    h.model.experts = &experts;
    static_cast<void>(h.governor->ledger().addPool(experts));
    h.model.restoreControl->ready = true;
    h.model.decodeFinishes = false;
    h.model.laneFootprintBytes = 640;
    h.model.statesLacked = [] { return std::nullopt; };
    h.engine.submit(waitRequest(1, 60, 1, 4000));
    h.runUntil([&] { return h.events.outputs.contains(1); }, "the first lane did not start");
    h.advanceTo(h.now() + 2 * kHostSettleMilliseconds);
    const uint64_t reserve = test::GovernorLimits{}.hostSpareReserveBytes + kHostMarginBytes;
    h.memory->setHost(h.memory->hostBytes() - reserve - h.memory->total() + 512, MemoryPressure::Warning);
    h.governor->setPressure(MemoryPressure::Warning);
    h.engine.submit(waitRequest(2, 60, 5000, 8));
    for (const double end = h.now() + 3 * kHostSettleMilliseconds; h.now() < end; h.advanceTo(h.now() + 10)) {
      if (!h.engine.commandInFlight()) {
        h.engine.collectLandings(h.now());
        static_cast<void>(h.governor->controlPass(h.now()));
      }
      static_cast<void>(h.tick());
    }
    require(h.events.outputs.contains(2) && experts.units() == 13,
            "host readings " + std::to_string(lag) + " ms late left " + std::to_string(experts.units()) +
                " of 14 store chunks" + (h.events.outputs.contains(2) ? "" : ", the start waiting"));
  }
}

void testAnExchangeStillPricesPooledStartsAcrossAPreemption() {
  test::EngineHarness h({.pages = 4096, .pageBytes = 16, .extentPages = 8, .memory = test::FakeMemory::Config{},
                         .limits = {.limitBytes = 32768}, .shape = [](Executor &m) { m.maximumLanes = m.lanes = 2; }});
  h.model.restoreControl->ready = true;
  h.model.decodeFinishes = false;
  h.model.laneFootprintBytes = 320;
  h.model.statesLacked = [] { return std::nullopt; };
  for (uint32_t i = 0; i < 3; ++i) {
    h.engine.submit(waitRequest(100 + i, 1056, 10 + i, 1));
    h.runUntilIdle();
  }
  auto first = waitRequest(1, 60, 1, 240);
  first.priority = RequestPriority::Background;
  h.engine.submit(std::move(first));
  h.runUntil([&] { return h.events.outputs[1].size() >= 2; }, "the first lane did not decode");
  test::FakeMemory &memory = *h.memory;
  const uint64_t before = memory.total();
  const size_t mark = memory.changes().size();
  memory.setHost(memory.otherBytes(), MemoryPressure::Warning);
  h.governor->setPressure(MemoryPressure::Warning);
  for (uint32_t id = 2; id <= 4; ++id) {
    auto req = waitRequest(id, 2070, id, 48);
    std::fill_n(req.prompt.begin(), 1056, 10);
    h.engine.submit(std::move(req));
  }
  for (int tick = 0; tick < 196; ++tick)
    settledTick(h);
  require(h.engine.snapshot().prioritySuspensions == 1, "the initial lane did not yield once");
  for (size_t i = mark; i < memory.changes().size(); ++i)
    require(memory.changes()[i].totalAfter <= before, "a preemption let the next start grow past the exchange");
  memory.setHost(memory.otherBytes(), MemoryPressure::Normal);
  h.governor->setPressure(MemoryPressure::Normal);
  h.runUntilIdle();
  require(!h.events.failedCount && h.events.outputs.at(1).size() == 240, "the initial lane lost progress");
  for (uint64_t id = 2; id <= 4; ++id)
    require(h.events.outputs.at(id).size() == 48, "the higher priority prompts did not finish");
}

// A waiting prompt needs more than the cold cache can pay. Optional
// reply captures must not turn that cache into a lane before it fits.
void testReplyCapturesDoNotStartAPromptTheCacheCannotPayFor() {
  test::EngineHarness h({.pages = 4096, .pageBytes = 16, .extentPages = 1, .memory = test::FakeMemory::Config{},
                         .limits = {.limitBytes = 32768}});
  h.model.decodeFinishes = false;
  h.model.laneFootprintBytes = 640;
  h.model.statesLacked = [] { return std::nullopt; };
  h.engine.submit(waitRequest(100, 1536, 10, 1));
  h.runUntilIdle();
  h.engine.submit(waitRequest(1, 60, 1, 240));
  h.runUntil([&] { return h.events.outputs.contains(1); }, "the first lane did not start");
  auto &memory = *h.memory;
  const uint64_t before = memory.total();
  const size_t mark = memory.changes().size();
  memory.setHost(memory.otherBytes(), MemoryPressure::Warning);
  h.governor->setPressure(MemoryPressure::Warning);
  h.engine.submit(waitRequest(2, 2400, 2, 4));
  for (int i = 0; i < 128; ++i)
    settledTick(h);
  for (size_t i = mark; i < memory.changes().size(); ++i)
    require(memory.changes()[i].totalAfter <= before, "a reply capture left a prompt's KV unpaid");
  require(h.events.outputs.at(1).size() > 1 && !h.events.outputs.contains(2), "the wrong lane decoded");
  memory.setHost(memory.otherBytes(), MemoryPressure::Normal);
  h.governor->setPressure(MemoryPressure::Normal);
  h.runUntilIdle();
  require(!h.events.failedCount && h.events.outputs.at(1).size() == 240 && h.events.outputs.at(2).size() == 4,
          "a waiting prompt did not finish after host recovery");
}

// Cancellation returns the funded lane to the pool. Whether the
// cancelled requests have already been swept makes no difference.
void testPooledStartsAfterAnExchangeSurviveCancellation() {
  for (const bool swept : {false, true}) {
    test::EngineHarness h({.pages = 4096, .pageBytes = 16, .extentPages = 8, .memory = test::FakeMemory::Config{},
                           .limits = {.limitBytes = 32768}});
    h.model.restoreControl->ready = true;
    h.model.decodeFinishes = false;
    h.model.laneFootprintBytes = 640;
    h.model.statesLacked = [] { return std::nullopt; };
    h.engine.submit(waitRequest(100, 3968, 10, 1));
    h.runUntilIdle();
    h.engine.submit(waitRequest(1, 60, 1, 240));
    h.runUntil([&] { return h.events.outputs.contains(1); }, "the first lane did not start");
    auto &memory = *h.memory;
    memory.setHost(memory.otherBytes(), MemoryPressure::Warning);
    h.governor->setPressure(MemoryPressure::Warning);
    h.engine.submit(waitRequest(2, 60, 10, 48));
    h.runUntil([&] { return h.model.requests.contains(2) && !h.engine.commandInFlight(); },
               "the exchange did not start the second lane");
    h.engine.cancel(1, h.now());
    h.engine.cancel(2, h.now());
    if (swept)
      settledTick(h);
    h.engine.submit(waitRequest(3, 60, 3, 120));
    h.engine.submit(waitRequest(4, 4096, 4, 32));
    const uint64_t before = memory.total();
    const size_t mark = memory.changes().size();
    for (int i = 0; i < 21; ++i)
      settledTick(h);
    for (size_t i = mark; i < memory.changes().size(); ++i)
      require(memory.changes()[i].totalAfter <= before, "cancellation lost the price of the next start");
    require(h.events.outputs.contains(3) && !h.model.requests.contains(4), "the wrong pooled lane started");
    memory.setHost(memory.otherBytes(), MemoryPressure::Normal);
    h.governor->setPressure(MemoryPressure::Normal);
    h.runUntilIdle();
    require(!h.events.failedCount && h.events.outputs.at(4).size() == 32, "host recovery did not resume the start");
  }
}

// No cached state holds a lane's ring, yet four requests decode together.
void testAStartUnderWarningUsesOnlyMemoryItCanReclaimNow() {
  enum class Source { Cold, Empty, Pinned, Returned };
  for (const Source source : {Source::Cold, Source::Empty, Source::Pinned, Source::Returned}) {
    // A funded start returns its buffers before the next one asks.
    // Reusing those buffers must not leave its next prompt unpaid.
    const bool returned = source == Source::Returned;
    test::EngineHarness h({.pages = 4096, .pageBytes = 16, .extentPages = 4, .memory = test::FakeMemory::Config{},
                           .limits = {.limitBytes = 32768}});
    h.model.decodeFinishes = false;
    h.model.laneFootprintBytes = 512;
    h.model.statesLacked = [] { return std::nullopt; };
    std::optional<CacheLookup> reader;
    if (source != Source::Empty) {
      const auto old = waitRequest(10, returned ? 2176 : 8193, 10, 1);
      h.engine.submit(old);
      h.runUntilIdle();
      if (source == Source::Pinned) {
        reader = h.cache.lookup(old.prompt, {});
        require(reader->resumeBoundary() == 8192, "the old conversation has no reader");
      }
    }
    h.engine.submit(waitRequest(1, 60, 1, 240));
    h.runUntil([&] { return h.events.outputs.contains(1); }, "the first lane did not decode");
    test::FakeMemory &memory = *h.memory;
    const uint64_t before = memory.total();
    const size_t mark = memory.changes().size();
    memory.setHost(memory.otherBytes(), MemoryPressure::Warning);
    h.governor->setPressure(MemoryPressure::Warning);
    for (uint64_t id = 2; id <= 4; ++id)
      h.engine.submit(waitRequest(id, returned ? 1024 : 60, static_cast<uint32_t>(id), 32));
    for (int tick = 0; tick < (returned ? 128 : 30); ++tick)
      settledTick(h);
    for (uint64_t id = 2; id <= 4; ++id)
      require(h.events.outputs.contains(id) == (source == Source::Cold || (returned && id == 2)),
              "the warning blocked a funded lane or admitted an unfunded one");
    for (size_t i = mark; i < memory.changes().size(); ++i)
      require(memory.changes()[i].totalAfter <= before, "a start grew past the memory it released");
    reader.reset();
    memory.setHost(memory.otherBytes(), MemoryPressure::Normal);
    h.governor->setPressure(MemoryPressure::Normal);
    h.runUntilIdle();
    require(!h.events.failedCount && h.events.outputs.at(1).size() == 240, "the first request lost its progress");
    for (uint64_t id = 2; id <= 4; ++id)
      require(h.events.outputs.at(id).size() == 32, "a start waiting out a warning did not finish");
  }
}

// Each start of a burst sets its KV aside before the next one asks, so the cache need not hold that KV twice: it pays
// for four of six starts, not three. What an earlier pass set aside does not count, as its lanes may have grown since.
void testABurstUnderWarningPaysForEachLanesKvOnce() {
  for (const bool together : {true, false}) {
    test::EngineHarness h({.pages = 4096, .pageBytes = 16, .extentPages = 4, .memory = test::FakeMemory::Config{},
                           .limits = {.limitBytes = 1 << 20},
                           .shape = [](Executor &m) { m.maximumLanes = m.lanes = 16; }});
    h.model.decodeFinishes = false;
    h.model.laneFootprintBytes = 512;
    h.model.statesLacked = [] { return std::nullopt; };
    h.engine.submit(waitRequest(100, 10241, 10, 1));
    h.runUntilIdle();
    h.engine.submit(waitRequest(1, 60, 1, 4000));
    h.runUntil([&] { return h.events.outputs.contains(1); }, "the first lane did not start");
    test::FakeMemory &memory = *h.memory;
    const uint64_t before = memory.total();
    const size_t mark = memory.changes().size(), decoded = h.events.outputs.at(1).size();
    memory.setHost(memory.otherBytes(), MemoryPressure::Warning);
    h.governor->setPressure(MemoryPressure::Warning);
    for (uint64_t id = 2; id <= 7; ++id) {
      if (id == 5 && !together)
        settledTick(h);
      h.engine.submit(waitRequest(id, 60, static_cast<uint32_t>(1000 * id), 240));
    }
    for (int tick = 0; tick < 40; ++tick)
      settledTick(h);
    for (uint64_t id = 2; id <= 7; ++id) {
      const bool ran = h.events.outputs.contains(id);
      require(ran == (id <= (together ? 5U : 4U)),
              "start " + std::to_string(id) + (together ? " of one pass" : " of two passes") +
                  (ran ? " ran on KV that nothing paid for" : " paid for its peers' KV again"));
    }
    require(h.events.outputs.at(1).size() > decoded, "the burst held up the lane in service");
    for (size_t i = mark; i < memory.changes().size(); ++i)
      require(memory.changes()[i].totalAfter <= before, "a burst grew past the memory it released");
    memory.setHost(memory.otherBytes(), MemoryPressure::Normal);
    h.governor->setPressure(MemoryPressure::Normal);
    h.runUntilIdle();
    require(!h.events.failedCount && h.events.outputs.at(1).size() == 4000, "the first request lost its progress");
    for (uint64_t id = 2; id <= 7; ++id)
      require(h.events.outputs.at(id).size() == 240, "a start of the burst did not finish after the warning");
  }
}

// A start that reads its history back from the SSD takes that KV at once, which the host refuses a start. Let in on
// what its pass set aside, it would lose its lane again, and the cache would have paid 1104 bytes for nothing.
void testAStartThatReadsItsKvBackCountsNothingSetAside() {
  test::EngineHarness h({.pages = 4096, .pageBytes = 16, .extentPages = 1,
                         .tier = test::TierOptions{.capacity = 1024, .transferLimit = 1024, .bytesPerMillisecond = 1000,
                                                   .persistent = true},
                         .memory = test::FakeMemory::Config{}, .limits = {.limitBytes = 1 << 20},
                         .shape = [](Executor &m) { m.maximumLanes = m.lanes = 16; }});
  h.model.decodeFinishes = false;
  h.model.restoreControl->ready = true;
  h.model.laneFootprintBytes = 512;
  h.model.statesLacked = [] { return std::nullopt; };
  h.model.offloadTier = std::make_shared<test::OffloadControl>();
  h.model.offloadTier->ready = true;
  test::FakeMemory &memory = *h.memory;
  const auto setLevel = [&](MemoryPressure level) {
    memory.setHost(memory.otherBytes(), level);
    h.governor->setPressure(level);
  };
  // A finished conversation, its KV copied to the SSD.
  const auto finish = [&](uint32_t id, uint32_t tokens) {
    const EngineRequest old = waitRequest(id, tokens, id, 1);
    h.engine.submit(old);
    h.runUntilIdle();
    const auto hit = h.cache.probe(old.prompt, {});
    const std::vector<uint64_t> chain(hit.restoredChain().begin(), hit.restoredChain().end());
    PersistStatus copied = PersistStatus::Started;
    for (int step = 0; step < 32 && copied != PersistStatus::Durable; ++step) {
      copied = h.cache.persist(chain.back());
      h.tier->complete();
      static_cast<void>(h.cache.pollTransfers());
    }
    require(copied == PersistStatus::Durable, "a conversation's copy did not land");
    return chain;
  };
  const std::vector<uint64_t> read = finish(100, 577);
  setLevel(MemoryPressure::Critical);
  for (int tick = 0; tick < 8; ++tick)
    settledTick(h);
  setLevel(MemoryPressure::Normal);
  require(!h.cache.residentChainPages(read), "the first conversation's KV stayed in memory");
  finish(200, 5441);
  h.engine.submit(waitRequest(1, 60, 1, 40));
  h.runUntil([&] { return h.events.outputs.contains(1); }, "the first lane did not start");
  setLevel(MemoryPressure::Warning);
  const uint32_t ends = h.model.ends;
  h.engine.submit(waitRequest(2, 60, 2, 240));
  h.engine.submit(waitRequest(3, 60, 3, 240));
  h.engine.submit(waitRequest(4, 577, 100, 240, 200));
  settledTick(h);
  require(h.model.requests.at(2).resident && h.model.requests.at(3).resident,
          "the cache did not pay for two new prompts");
  require(h.model.ends == ends, "a start paid for with memory it could not take lost its lane");
  setLevel(MemoryPressure::Normal);
  h.runUntilIdle();
  require(!h.events.failedCount && h.events.outputs.at(4).size() == 240, "the start did not finish after the warning");
}

void prepareWindowedStarts(test::EngineHarness &h, uint32_t histories) {
  h.model.decodeFinishes = false;
  h.model.laneFootprintBytes = 512;
  h.model.statesLacked = [] { return std::nullopt; };
  for (uint32_t id = 10; id < 10 + histories; ++id) {
    h.engine.submit(waitRequest(id, 513, id, 1));
    h.runUntilIdle();
  }
}

// Each needs 21 base pages, but never 21 window units at once.
void testColdStartsKeepHistoryAsWindowsAdvance() {
  test::EngineHarness h({.pages = 1024, .pageBytes = 16, .extentPages = 16, .memory = test::FakeMemory::Config{},
                         .limits = {.limitBytes = 32768}, .shape = test::commandShape(256),
                         .window = CacheWindowPolicy{4, 5}});
  prepareWindowedStarts(h, 24);
  auto &memory = *h.memory;
  const uint64_t before = memory.total();
  const size_t mark = memory.changes().size();
  memory.setHost(memory.otherBytes(), MemoryPressure::Warning);
  h.governor->setPressure(MemoryPressure::Warning);
  for (uint32_t id = 1; id <= 4; ++id)
    h.engine.submit(waitRequest(id, 60, id, 576));
  h.runUntilIdle();
  require(!h.events.failedCount && h.engine.snapshot().scheduler.decodeBatchesByWidth[3] > 0,
          "four cold lanes did not decode together under warning");
  for (uint32_t id = 1; id <= 4; ++id)
    require(h.events.outputs.at(id).size() == 576, "a cold request lost progress");
  for (size_t i = mark; i < memory.changes().size(); ++i)
    require(memory.changes()[i].totalAfter <= before, "a cold start grew past the memory it released");
  // Keep at least two conversations' worth, without prescribing which ones.
  uint32_t kept = 0;
  for (uint32_t id = 10; id < 34; ++id)
    kept += h.cache.probe(std::vector<uint32_t>(513, id), {}).cachedTokens();
  require(kept >= 2 * 512, "prepaying expired window units evicted too much history");
}

// A pooled lane fits alone. Beside its peer the free pages cover the
// rolling window but not both full projections, so admission must wait.
void testAWindowDiscountDoesNotMakeAPooledStartFit() {
  test::EngineHarness h({.pages = 1024, .pageBytes = 16, .extentPages = 128, .memory = test::FakeMemory::Config{},
                         .limits = {.limitBytes = 32768}, .shape = test::commandShape(256),
                         .window = CacheWindowPolicy{4, 5}});
  prepareWindowedStarts(h, 0);
  h.engine.submit(waitRequest(1, 16, 1, 128));
  h.engine.submit(waitRequest(99, 16, 99, 4));
  h.runUntil([&] { return h.events.usage.contains(99) && !h.engine.commandInFlight(); }, "no lane returned");
  require(!h.model.startStateBytes(), "the next start did not have a pooled lane");
  const size_t progress = h.events.outputs.at(1).size();
  auto &memory = *h.memory;
  memory.setHost(memory.otherBytes(), MemoryPressure::Warning);
  h.governor->setPressure(MemoryPressure::Warning);
  h.engine.submit(waitRequest(2, 16, 2, 544));
  for (int i = 0; i < 10; ++i)
    settledTick(h);
  require(h.events.outputs.at(1).size() > progress && !h.model.requests.contains(2),
          "a discounted window bypassed admission or stalled its peer");
  memory.setHost(memory.otherBytes(), MemoryPressure::Normal);
  h.governor->setPressure(MemoryPressure::Normal);
  h.runUntilIdle();
  require(!h.events.failedCount && h.events.outputs.at(1).size() == 128 && h.events.outputs.at(2).size() == 544,
          "the lanes did not finish after the warning");
}

// A temporary tier's spent budget can refill after admission, while an
// outstanding copy still holds pages the growing window cannot reclaim.
void testAWindowedStartPaysForGrowthBesideAPendingWrite() {
  test::WriteBudget budget;
  test::EngineHarness h({.pages = 1024, .pageBytes = 16, .extentPages = 64,
                         .tier = test::TierOptions{.capacity = 256, .transferLimit = 1},
                         .memory = test::FakeMemory::Config{}, .limits = {.limitBytes = 32768},
                         .shape = test::commandShape(128), .window = CacheWindowPolicy{4, 5},
                         .writeBudget = budget.budget});
  h.tier->budget = budget.budget;
  h.model.offloadTier = std::make_shared<test::OffloadControl>();
  h.model.offloadTier->ready = true;
  prepareWindowedStarts(h, 16);
  h.engine.submit(waitRequest(1, 60, 1, 256));
  h.runUntil([&] { return h.events.outputs.contains(1); }, "the first lane did not decode");
  const auto hit = h.cache.probe(std::vector<uint32_t>(513, 10), {});
  require(hit.cachedTokens() == 512 && h.cache.persist(hit.restoredChain().back()) == PersistStatus::Started,
          "the cold copy did not start");
  budget.spend();
  require(h.cache.kvTierWritable() && !h.cache.takesCacheWrites(), "the write budget was not spent");
  auto &memory = *h.memory;
  const uint64_t before = memory.total();
  const size_t mark = memory.changes().size();
  memory.setHost(memory.otherBytes(), MemoryPressure::Warning);
  h.governor->setPressure(MemoryPressure::Warning);
  h.engine.submit(waitRequest(2, 60, 2, 256));
  h.runUntil([&] { return h.model.requests.contains(2); }, "the second lane did not start");
  budget.refill();
  require(h.cache.takesCacheWrites() && h.tier->inFlight(), "the budget did not refill during the write");
  h.runUntilIdle();
  h.tier->complete();
  static_cast<void>(h.cache.pollTransfers());
  require(!h.events.failedCount && h.events.outputs.at(1).size() == 256 && h.events.outputs.at(2).size() == 256,
          "the two lanes did not finish under warning");
  for (size_t i = mark; i < memory.changes().size(); ++i)
    require(memory.changes()[i].totalAfter <= before, "a window grew past the exchange after the budget refilled");
}

// A lone lane in exactly the pages its plan prices: the units of its own points on the SSD leave beside its base pages.
void testALoneWindowedLaneReachesItsPlanBesideTheTier() {
  constexpr uint32_t total = 20'000, unit = 3, window = 64, chunk = 2048 / 32;
  constexpr uint64_t pages = kv::pagesOf(total + 32) + unit * (window + chunk + 1);
  for (const uint32_t reply : {40u, 6000u}) {
    test::EngineHarness h({.pages = 2048, .pageBytes = 1000, .extentPages = 1,
                           .tier = test::TierOptions{.capacity = 4096, .transferLimit = 64, .bytesPerMillisecond = 200},
                           .memory = test::FakeMemory::Config{}, .limits = {.limitBytes = pages * 1000 + 6 * 64},
                           .timing = &test::kDense27B, .shape = [](auto &model) { model.maximumLanes = model.lanes = 1; },
                           .window = CacheWindowPolicy{window, unit}});
    h.model.decodeFinishes = false;
    h.model.decodeTokens = 4;
    h.model.offloadTier = std::make_shared<test::OffloadControl>();
    h.model.offloadTier->ready = true;
    h.engine.submit(waitRequest(1, total - reply, 1, reply));
    h.runUntilIdle();
    require(!h.events.failedCount && h.events.outputs.at(1).size() == reply && h.tier->demotions,
            "a lane alone failed within its plan beside a tier that takes writes");
  }
}

// A temporary tier has the base of every cold block, but no window parts.
// The short points are below WriteBehind's threshold, so copy them directly.
enum class WindowStart { Hit, Cancel, BetweenPasses };

void startsBesideUnwrittenWindows(WindowStart scenario) {
  test::EngineHarness h({.pages = 512, .pageBytes = 16, .extentPages = 16,
                         .tier = test::TierOptions{.capacity = 256, .transferLimit = 16, .bytesPerMillisecond = 100},
                         .memory = test::FakeMemory::Config{}, .limits = {.limitBytes = 16384},
                         .window = CacheWindowPolicy{4, 5}});
  h.model.decodeFinishes = false;
  h.model.restoreControl->ready = true;
  // Even all twelve 64-byte checkpoints together cannot supply a lane.
  h.model.laneFootprintBytes = 1024;
  h.model.statesLacked = [] { return std::nullopt; };
  h.model.offloadTier = std::make_shared<test::OffloadControl>();
  h.model.offloadTier->ready = true;
  for (uint32_t id = 10; id < 22; ++id) {
    const auto old = waitRequest(id, 513, id, 1);
    h.engine.submit(old);
    h.runUntilIdle();
    const auto hit = h.cache.probe(old.prompt, {});
    require(hit.cachedTokens() == 512, "the cold conversation has no checkpoint");
    const uint64_t point = hit.restoredChain().back();
    require(h.cache.persist(point) == PersistStatus::Started, "the cold copy did not start");
    h.tier->complete();
    static_cast<void>(h.cache.pollTransfers());
    require(h.cache.persist(point) == PersistStatus::Durable, "the cold copy did not land");
  }
  // One unrelated reader must survive the exchange. Lane 2 will use a different prefix.
  const std::vector<uint32_t> held(513, 21);
  std::optional<CacheLookup> reader = h.cache.lookup(held, {});
  require(reader->resumeBoundary() == 512, "the reader did not find its checkpoint");
  h.engine.submit(waitRequest(1, 60, 1, 128));
  h.runUntil([&] { return h.events.outputs.contains(1); }, "the first lane did not decode");
  require(h.tier->writes.size() == 12 * 16 && std::ranges::all_of(h.tier->writes, [](const auto &write) {
            return write.parts == kv::componentBit(kv::Component::Base);
          }), "the temporary tier did not start with the base parts alone");
  require(h.engine.snapshot().resources.pool.pagesFree < 64 && h.model.startStateBytes() == 1024,
          "the next lane should need memory beside a nearly full cache");

  auto &memory = *h.memory;
  const uint64_t before = memory.total();
  const size_t mark = memory.changes().size();
  memory.setHost(memory.otherBytes(), MemoryPressure::Warning);
  h.governor->setPressure(MemoryPressure::Warning);
  if (scenario == WindowStart::BetweenPasses) {
    // Two requests arrive after the last host pass. The first must not
    // spend the second's restore chain before the next pass sees it.
    h.engine.collectLandings(h.now());
    static_cast<void>(h.governor->controlPass(h.now()));
    h.engine.submit(waitRequest(2, 60, 2, 64));
    h.engine.submit(waitRequest(3, 513, 10, 64, 256));
    for (int tick = 0; tick < 32; ++tick) {
      h.tick();
      h.advanceTo(h.now() + 5);
    }
    const auto first = std::ranges::find(h.events.startIds, 2);
    const auto second = std::ranges::find(h.events.startIds, 3);
    require(first < second && second != h.events.startIds.end() &&
                h.events.starts.at(static_cast<size_t>(second - h.events.startIds.begin())) == 512,
            "an exchange spent a queued start's recovery point between host passes");
    memory.setHost(memory.otherBytes(), MemoryPressure::Normal);
    h.governor->setPressure(MemoryPressure::Normal);
    h.runUntilIdle();
    require(!h.events.failedCount && h.governor->ledger().claims().empty(), "the queued starts did not drain");
    return;
  }
  const bool cancel = scenario == WindowStart::Cancel;
  h.engine.submit(waitRequest(2, 513, 11, 64));
  if (cancel) {
    // Return the funded lane before its first token. The next start can take
    // its buffers from the pool, but still needs room for its own prompt.
    for (int tick = 0; tick < 30 && h.events.startIds.back() != 2; ++tick)
      settledTick(h);
    require(h.events.startIds.back() == 2, "the funded lane did not start");
    require(!h.events.outputs.contains(2), "the funded lane emitted a token before cancellation");
    h.engine.cancel(2, h.now());
  }
  const uint32_t last = cancel ? 5 : 4;
  for (uint32_t id = 3; id <= last; ++id)
    h.engine.submit(waitRequest(id, 60, id, 64));
  for (int tick = 0; tick < 60; ++tick)
    settledTick(h);
  require(h.engine.snapshot().scheduler.decodeBatchesByWidth[3] > 0, "the four lanes never decoded together");
  const auto at = std::ranges::find(h.events.startIds, 2);
  require(at != h.events.startIds.end() &&
              h.events.startsFound[static_cast<size_t>(at - h.events.startIds.begin())].prefixTokens == 512,
          "the exchange lost the queued prefix");
  require(h.cache.probe(held, {}).cachedTokens() == 512, "the exchange evicted a reader's prefix");
  reader.reset();
  for (size_t i = mark; i < memory.changes().size(); ++i)
    require(memory.changes()[i].totalAfter <= before, "a start spent memory before it was released");

  memory.setHost(memory.otherBytes(), MemoryPressure::Normal);
  h.governor->setPressure(MemoryPressure::Normal);
  h.runUntilIdle();
  require(!h.events.failedCount && h.governor->ledger().claims().empty(), "the starts did not drain");
  require(h.engine.snapshot().cancelled == (cancel ? 1u : 0u) && h.events.outputs.at(1).size() == 128,
          "the first request or its cancelled peer did not drain");
  for (uint32_t id = cancel ? 3 : 2; id <= last; ++id)
    require(h.events.outputs.at(id).size() == 64, "a lane lost progress under warning");
}

// Their states are on the SSD and their newest KV only in memory. A start the host refuses has that KV written and
// waits for it, so that every next turn still finds its whole prefix.
void startsBesideConversationsBetweenTurns(bool persistent) {
  test::EngineHarness h({.pages = 512, .pageBytes = 16, .extentPages = 16,
                         .tier = test::TierOptions{.capacity = 1024, .transferLimit = 16, .bytesPerMillisecond = 100,
                                                   .persistent = persistent},
                         .memory = test::FakeMemory::Config{}, .limits = {.limitBytes = 16384}});
  h.model.decodeFinishes = false;
  h.model.restoreControl->ready = true;
  // The twelve conversations' KV, 3072 bytes, pays for three lanes and their prompts.
  h.model.laneFootprintBytes = 512;
  h.model.statesLacked = [] { return std::nullopt; };
  h.model.offloadTier = std::make_shared<test::OffloadControl>();
  h.model.offloadTier->ready = true;
  std::vector<EngineRequest> old;
  for (uint32_t id = 10; id < 22; ++id) {
    old.push_back(waitRequest(id, 513, id, 1));
    h.engine.submit(old.back());
    h.runUntilIdle();
  }
  // Their states leave RAM through their writes, as other lanes' reply
  // captures take them; their KV stays, with no copy.
  for (int step = 0; step < 64 && h.cache.snapshot().stateCache.bytes; ++step) {
    static_cast<void>(test::stateStep(h.cache));
    static_cast<void>(h.cache.pollTransfers());
  }
  const auto found = [&] {
    return std::ranges::all_of(old, [&](const EngineRequest &each) {
      return h.cache.probe(each.prompt, {}).cachedTokens() == 512;
    });
  };
  require(!h.cache.snapshot().stateCache.bytes && found() && h.tier->writes.empty(),
          "the conversations did not rest with their states on the SSD and their KV in memory alone");
  h.engine.submit(waitRequest(1, 60, 1, 128));
  h.runUntil([&] { return h.events.outputs.contains(1); }, "the first lane did not decode");
  auto &memory = *h.memory;
  const uint64_t before = memory.total();
  const size_t mark = memory.changes().size();
  memory.setHost(memory.otherBytes(), MemoryPressure::Warning);
  h.governor->setPressure(MemoryPressure::Warning);
  for (uint32_t id = 2; id <= 4; ++id)
    h.engine.submit(waitRequest(id, 60, id, 64));
  for (int tick = 0; tick < 60; ++tick)
    settledTick(h);
  require(h.engine.snapshot().scheduler.decodeBatchesByWidth[3] > 0,
          "the four lanes never decoded together: " + std::to_string(h.events.startIds.size() - old.size()) +
              " of 4 started, with " + std::to_string(h.tier->writes.size()) + " KV writes");
  require(found(), "a start's exchange dropped the KV of a conversation between two turns");
  require(!h.tier->writes.empty(), "the starts were paid without a write of the conversations' KV");
  for (size_t i = mark; i < memory.changes().size(); ++i)
    require(memory.changes()[i].totalAfter <= before, "a start spent memory before it was released");
  memory.setHost(memory.otherBytes(), MemoryPressure::Normal);
  h.governor->setPressure(MemoryPressure::Normal);
  h.runUntilIdle();
  require(!h.events.failedCount && found(), "a request failed, or a conversation lost its prefix after the warning");
  // Alone under the warning a request is in service, not a start beside a
  // lane: it exchanges nothing and passes the host.
  memory.setHost(memory.otherBytes(), MemoryPressure::Warning);
  h.governor->setPressure(MemoryPressure::Warning);
  h.engine.submit(waitRequest(5, 60, 5, 8));
  h.runUntilIdle();
  require(!h.events.failedCount && h.events.outputs.at(5).size() == 8 && found(),
          "a request alone under the warning did not run, or cost a conversation its prefix");
}

void testAnExchangeWritesTheKvOfConversationsBetweenTurns() { startsBesideConversationsBetweenTurns(false); }

void testAnExchangeWritesTheKvOfConversationsBetweenTurnsOfAPersistentCache() {
  startsBesideConversationsBetweenTurns(true);
}

bool live(const Engine &engine, uint64_t id) {
  return std::ranges::any_of(engine.snapshot().activeRequests,
                             [&](const ActiveRequestSnapshot &active) { return active.id == id; });
}

// The times each request's running lane yielded its memory to others: suspended in prefill or decode, not a resume
// whose attempt was refused and gave its lane back.
class Yields final {
public:
  explicit Yields(test::EngineHarness &harness) {
    harness.model.laneReleased = [this, &harness] {
      if (harness.model.suspendedIds.size() == seen_)
        return;
      seen_ = harness.model.suspendedIds.size();
      const uint64_t id = harness.model.suspendedIds.back();
      for (const ActiveRequestSnapshot &active : harness.engine.snapshot().activeRequests)
        if (active.id == id && (active.phase == Phase::Prefill || active.phase == Phase::Decode ||
                                active.phase == Phase::WaitingMask))
          ++counts_[id];
    };
  }
  [[nodiscard]] uint32_t of(uint64_t id) const {
    const auto found = counts_.find(id);
    return found == counts_.end() ? 0 : found->second;
  }

private:
  size_t seen_ = 0;
  std::map<uint64_t, uint32_t> counts_;
};

// Alone, its count meets its need while its attempt is refused again: it waits, takes the other conversation's prefix
// and is served before the turns behind it.
void testAGoBackShortBesideAConversationWaitsAndIsServed() {
  auto owned = waitHarness();
  test::EngineHarness &harness = *owned;
  const Yields yields(harness);
  constexpr uint64_t kGoBack = 100;
  PhantomRoom phantom(kGoBack, 64 * 4096);
  harness.governor->ledger().addSource(phantom);
  // Conversation 0's first turn: 8,000 tokens, cached once it ends.
  harness.engine.submit(waitRequest(1, 8000, 5, 8));
  harness.runUntilIdle();
  harness.engine.submit(waitRequest(kGoBack, 10000, 9, 4));
  // Its turns 2 to 9, each sent once the one before has ended, each 40 tokens past the one before.
  uint64_t turn = 1;
  bool armedOnce = false;
  const auto feed = [&] {
    if (turn < 9 && !live(harness.engine, turn) && std::ranges::count(harness.events.startIds, kGoBack)) {
      ++turn;
      harness.engine.submit(waitRequest(turn, 8000, 5, 8, static_cast<uint32_t>(turn) * 40));
    }
    if (!armedOnce && yields.of(kGoBack)) {
      armedOnce = true;
      phantom.armed = true;
    }
  };
  harness.runUntil(
      [&] {
        feed();
        return turn == 9 && idle(harness.engine);
      },
      "the requests did not end");
  const std::string message = harness.events.failureDetails.empty() ? "" : harness.events.failureDetails.front().first;
  require(armedOnce && phantom.taken == 1,
          "the go-back never yielded and resumed alone with a count met in error: suspensions " +
              std::to_string(yields.of(kGoBack)) + ", phantom taken " +
              std::to_string(phantom.taken) + ", failed " + std::to_string(harness.events.failedCount) + " (" +
              message + ")");
  require(harness.events.failedCount == 0 && harness.events.usage.contains(kGoBack) &&
              harness.events.completedCount == 10,
          "a go-back that fits alone was failed after its count met in error: " +
              std::to_string(harness.events.failedCount) + " failed (" + message + ")");
  require(yields.of(kGoBack) == 1,
          "the go-back yielded " + std::to_string(yields.of(kGoBack)) +
              " times: after it waited it yielded to turns sent after it");
}

// It yields once, to the lane that decodes; once it waited, it leads by its arrival.
void testARequestThatWaitedYieldsToNoneSentAfterIt() {
  auto owned = waitHarness();
  test::EngineHarness &harness = *owned;
  const Yields yields(harness);
  harness.engine.submit(waitRequest(1, 8000, 5, 600));
  harness.runUntil([&] { return harness.events.outputs[1].size() >= 8; }, "the reply did not decode");
  harness.engine.submit(waitRequest(2, 12000, 9, 64));
  bool later = false;
  harness.runUntil(
      [&] {
        const auto prompt = harness.model.requests.find(2);
        if (!later && !live(harness.engine, 1) && yields.of(2) == 1 &&
            prompt != harness.model.requests.end() && prompt->second.resident) {
          later = true;
          harness.engine.submit(waitRequest(3, 8000, 5, 600, 100));
        }
        return later && idle(harness.engine);
      },
      "the requests did not end");
  require(harness.events.failedCount == 0 && harness.events.completedCount == 3,
          std::to_string(harness.events.failedCount) + " of three requests that each fit alone failed");
  require(yields.of(2) == 1 && yields.of(3) >= 1,
          "the prompt that waited yielded " + std::to_string(yields.of(2)) +
              " times, the turn sent after it " + std::to_string(yields.of(3)));
}

// Runs the requests submitted to their ends, arming `phantom` for the one left alone once another has ended: its
// next count meets its need in error once. True when it was armed.
bool runArmingTheOneLeftAlone(test::EngineHarness &harness, PhantomRoom &phantom) {
  bool armed = false;
  harness.runUntil(
      [&] {
        const std::vector<ActiveRequestSnapshot> active = harness.engine.snapshot().activeRequests;
        if (!armed && harness.events.completedCount && active.size() == 1) {
          armed = true;
          phantom.target = active.front().id;
          phantom.armed = true;
        }
        return idle(harness.engine);
      },
      "the requests did not end");
  return armed;
}

// Though the waiting one's count, once alone, meets its need in error once.
void testTwoRequestsThatDoNotFitTogetherBothComplete() {
  for (const bool longFirst : {true, false}) {
    auto owned = waitHarness();
    test::EngineHarness &harness = *owned;
    const Yields yields(harness);
    PhantomRoom phantom(0, 64 * 4096);
    harness.governor->ledger().addSource(phantom);
    harness.engine.submit(waitRequest(1, longFirst ? 10000 : 7000, 5, 16));
    harness.engine.submit(waitRequest(2, longFirst ? 7000 : 10000, 9, 16));
    const bool armed = runArmingTheOneLeftAlone(harness, phantom);
    const std::string order = longFirst ? "the longer first" : "the shorter first";
    require(armed && phantom.taken == 1, order + ": the request left alone counted no need");
    require(harness.events.failedCount == 0 && harness.events.completedCount == 2,
            order + ": " + std::to_string(harness.events.failedCount) + " of two requests that each fit alone failed" +
                (harness.events.failureDetails.empty() ? "" : " (" + harness.events.failureDetails.front().first + ")"));
    require(yields.of(1) <= 1 && yields.of(2) <= 1,
            order + ": a request yielded more than once");
  }
}

// Three requests of which no two fit together: all are served, the last left alone though its count meets its need
// in error once, and none yields twice.
void testThreeRequestsOfWhichNoTwoFitAllComplete() {
  auto owned = waitHarness();
  test::EngineHarness &harness = *owned;
  const Yields yields(harness);
  PhantomRoom phantom(0, 64 * 4096);
  harness.governor->ledger().addSource(phantom);
  for (uint64_t id = 1; id <= 3; ++id)
    harness.engine.submit(waitRequest(id, 9000, static_cast<uint32_t>(id * 10), 64));
  const bool armed = runArmingTheOneLeftAlone(harness, phantom);
  require(armed && phantom.taken == 1, "the request left alone counted no need");
  require(harness.events.failedCount == 0 && harness.events.completedCount == 3,
          std::to_string(harness.events.failedCount) + " of three requests that each fit alone failed" +
              (harness.events.failureDetails.empty() ? "" : " (" + harness.events.failureDetails.front().first + ")"));
  for (uint64_t id = 1; id <= 3; ++id)
    require(yields.of(id) <= 1,
            "request " + std::to_string(id) + " yielded " + std::to_string(yields.of(id)) +
                " times");
}

// The message says that every cached prefix was evicted only where the cache holds none.
void testARequestThatCannotFitAloneFailsAtOnceWithATrueMessage() {
  for (const bool held : {false, true}) {
    auto owned = waitHarness();
    test::EngineHarness &harness = *owned;
    harness.engine.submit(waitRequest(1, 8000, 5, 8));
    harness.runUntilIdle();
    std::vector<CacheLookup> lease;
    if (held)
      lease.push_back(harness.cache.lookup(std::vector<uint32_t>(8000, 5), {}));
    const double submitted = harness.now();
    harness.engine.submit(waitRequest(2, 17000, 9, 8));
    harness.runUntilIdle();
    const std::string what = held ? "with the prefix held: " : "with nothing held: ";
    require(harness.events.failures == std::vector<std::string>{"capacity_exhausted"},
            what + "a request of 532 pages under a limit of 512 did not fail with capacity_exhausted");
    require(harness.now() - submitted < kResourceWaitTimeoutMilliseconds,
            what + "a request that cannot fit alone waited " + std::to_string(harness.now() - submitted) +
                " ms to fail");
    const std::string &message = harness.events.failureDetails.front().first;
    const CapacityShortfall capacity = harness.events.capacities.front();
    require(capacity.limit == CapacityLimit::Memory && capacity.fitsTokens > 0 &&
                capacity.fitsTokens < std::min(17000U, 512U * KvCache::pageTokens),
            what + "the failure does not say the prompt tokens memory holds it: " +
                std::to_string(capacity.fitsTokens));
    if (held) {
      // The pages that stay are the held prefix's 250, or as many as its chain keeps of them.
      const std::string before = ", even after every cached prefix its claim may take was evicted and any store of "
                                 "streamed experts shrank to its floor (cached_prefix_pages=";
      const std::string after = " stay in memory, which it could not take: its own restored prefix, or prefixes "
                                "held for a lookup or not offered to it)";
      const size_t at = message.find(before);
      const size_t end = message.rfind(after);
      const uint64_t stay = at == std::string::npos || end == std::string::npos || end <= at + before.size()
                                ? 0
                                : std::stoull(message.substr(at + before.size(), end - at - before.size()));
      require(stay > 0 && stay <= 250 && message.ends_with(after),
              what + "the failure's message does not name the cached pages that stay: " + message);
    } else {
      require(message.ends_with(", even after every cached prefix was evicted and any store of streamed experts "
                                "shrank to its floor"),
              what + "the failure's message does not say every cached prefix was evicted: " + message);
    }
    lease.clear();
    // The first turn's conversation again: what it finds of its prefix is what the failed request left of it.
    harness.engine.submit(waitRequest(3, 8000, 5, 8, 40));
    harness.runUntilIdle();
    require((harness.events.starts.back() == 0) == !held,
            what + "the conversation's next turn found " + std::to_string(harness.events.starts.back()) +
                " tokens of its prefix");
  }
}

// It says how many prompt tokens fit beside its images; a smaller image is served.
void testAnImageThatCannotFitIsRefusedBeforeItTakesAnything() {
  HarnessOptions options{.pages = 64};
  // The plan's lone request holds 1,000 tokens beside 4 KiB of images, 100 beside more.
  options.engine.residentTokensBeside = [](uint64_t bytes) { return bytes > 4096 ? uint64_t{100} : 1000; };
  test::EngineHarness harness(std::move(options));
  harness.engine.submit(waitRequest(1, 300, 5, 8));
  harness.runUntilIdle();
  const auto withImage = [&](uint64_t id, uint32_t tokens) {
    EngineRequest value = waitRequest(id, tokens, 7, 8);
    value.images = {{0, 16, 8, 8, id, id}};
    value.imagePixels.assign(value.images.front().pixelBytes(splash::ops::kImagePatchPixels), 1);
    return value;
  };
  harness.model.imageBytes = 600 * 1024;
  const double submitted = harness.now();
  harness.engine.submit(withImage(2, 300));
  harness.runUntilIdle();
  require(harness.events.failures == std::vector<std::string>{"capacity_exhausted"},
          "an image whose vision memory and prompt do not fit alone did not fail with capacity_exhausted");
  require(harness.now() == submitted && !harness.model.requests.contains(2),
          "the image that cannot fit began a lane before it was refused");
  const std::string &message = harness.events.failureDetails.front().first;
  require(message.find("holds the KV of 100 tokens, fewer than the 300 of its tokens that take KV beside them") !=
                  std::string::npos &&
              harness.events.capacities.front() == CapacityShortfall{CapacityLimit::ImageMemory, 99},
          "the image's refusal does not name what fits beside its images: " + message);
  // The conversation cached before it lost nothing.
  harness.engine.submit(waitRequest(3, 300, 5, 8, 40));
  harness.runUntilIdle();
  require(harness.events.starts.back() > 0, "the image's refusal evicted the cached conversation");
  harness.model.imageBytes = 1024;
  harness.engine.submit(withImage(4, 300));
  harness.runUntilIdle();
  require(harness.events.failedCount == 1 && harness.events.completedCount == 3,
          "an image that fits beside its prompt was not served");
}

// The image's memory is reclaimable once its last rows are written, so a prompt that starts with it is served.
void testAPromptTakesKvBesideItsImagesOnlyThroughTheirCommand() {
  HarnessOptions options{.pages = 256};
  // The plan's lone request holds 10,000 tokens beside 4 KiB of images, 3,000 beside more.
  options.engine.residentTokensBeside = [](uint64_t bytes) { return bytes > 4096 ? uint64_t{3000} : 10'000; };
  test::EngineHarness harness(std::move(options));
  harness.model.imageBytes = 600 * 1024;
  const auto withImage = [&](uint64_t id, uint32_t at) {
    EngineRequest value = waitRequest(id, 4000, 7 + static_cast<uint32_t>(id), 8);
    value.images = {{at, 16, 8, 8, id, id}};
    value.imagePixels.assign(value.images.front().pixelBytes(splash::ops::kImagePatchPixels), 1);
    return value;
  };
  harness.engine.submit(withImage(1, 0));
  harness.runUntilIdle();
  require(harness.events.failedCount == 0 && harness.events.completedCount == 1,
          "a prompt of 4,000 tokens whose image comes first was not served beside 3,000 tokens' room past its image");
  harness.engine.submit(withImage(2, 3984));
  harness.runUntilIdle();
  require(harness.events.failures == std::vector<std::string>{"capacity_exhausted"} &&
              !harness.model.requests.contains(2) &&
              harness.events.capacities.front() == CapacityShortfall{CapacityLimit::ImageMemory, 2999},
          "a prompt of 4,000 tokens whose image comes last was not refused before it took anything");
}

// Alone at the limit, a prompt goes on in the rows that fit only where its images' memory is still to come back.
void testALonePromptAtTheLimitTakesFewerRowsForItsImages() {
  constexpr uint64_t kPage = 4096, kImages = 80 * kPage;
  for (const bool images : {true, false}) {
    test::EngineHarness harness({.pages = 256, .memory = test::FakeMemory::Config{},
                                 .limits = {.limitBytes = 140 * kPage}});
    harness.memory->hold("images", kImages);
    EngineRequest value = waitRequest(1, 4000, 7, 8);
    if (images) {
      value.images = {{0, 16, 8, 8, 1, 1}};
      value.imagePixels.assign(value.images.front().pixelBytes(splash::ops::kImagePatchPixels), 1);
    }
    harness.engine.submit(std::move(value));
    harness.runUntil([&] { return harness.model.prefillRows || harness.events.failedCount; }, "no command ran");
    harness.memory->release("images", kImages);
    harness.runUntilIdle();
    require(harness.events.completedCount == images && bool(harness.model.prefillRows) == images,
            images ? "a prompt whose first command did not fit whole beside its images was refused"
                   : "a prompt that nothing gives memory back ran a shorter command");
  }
}

// With resource_timeout, not capacity_exhausted: memory did not become available.
void testALoneRetryOnACountThatNeverHoldsEndsAtTheResourceWait() {
  auto owned = waitHarness();
  test::EngineHarness &harness = *owned;
  PhantomRoom phantom(2, 64 * 4096);
  harness.governor->ledger().addSource(phantom);
  harness.engine.submit(waitRequest(1, 8000, 5, 8));
  harness.runUntilIdle();
  harness.engine.submit(waitRequest(2, 10000, 9, 8));
  const double submitted = harness.now();
  // Armed again before every tick: each count meets the need in error.
  harness.runUntil(
      [&] {
        phantom.armed = true;
        return idle(harness.engine);
      },
      "the lone request did not end");
  require(harness.events.failures == std::vector<std::string>{"resource_timeout"} &&
              harness.events.failureDetails.front().first.starts_with(
                  "memory did not become available within the resource wait limit") &&
              phantom.taken > 2,
          "a lone request refused at each try after a met count did not retry until the resource wait: " +
              std::to_string(phantom.taken) + " counts, " +
              (harness.events.failures.empty() ? std::string("no failure") : harness.events.failures.front()));
  // Its tries are paced by the resource backoff, not run back to back: one count a backoff, 300 in the 30 s.
  require(phantom.taken <= kResourceWaitTimeoutMilliseconds / kResourceRetryBackoffMilliseconds + 2,
          "a lone request refused at each try counted " + std::to_string(phantom.taken) +
              " times in the resource wait: its tries were not paced by the backoff");
  const double waited = harness.now() - submitted;
  require(waited >= kResourceWaitTimeoutMilliseconds &&
              waited <= kResourceWaitTimeoutMilliseconds + 2 * kResourceRetryBackoffMilliseconds,
          "the retries ended after " + std::to_string(waited) + " ms, not at the resource wait's limit");
}

// A request waiting behind another for memory ends at its client's deadline, as deadline_exceeded, and the request
// ahead of it is served.
void testAWaitEndsAtTheClientsDeadline() {
  auto owned = waitHarness(true);
  test::EngineHarness &harness = *owned;
  harness.engine.submit(waitRequest(1, 10000, 5, 600));
  harness.runUntil([&] { return harness.events.outputs[1].size() >= 8; }, "the first request did not decode");
  EngineRequest waiting = waitRequest(2, 10000, 9, 16);
  waiting.deadlineMilliseconds = harness.now() + 2000.0;
  harness.engine.submit(std::move(waiting));
  harness.runUntilIdle();
  require(harness.events.failures == std::vector<std::string>{"deadline_exceeded"} &&
              harness.events.usage.contains(1) && harness.events.outputs[1].size() == 600,
          "a request waiting for memory did not end at its deadline beside the request ahead of it");
}

// One conversation whose turns grow toward the limit runs under it as with memory to spare: the same commands at
// the same times, nothing suspended, nothing waited for.
void testALoneConversationRunsAsWithMemoryToSpare() {
  const auto run = [](bool limited) {
    auto harness = std::make_unique<test::EngineHarness>(
        HarnessOptions{.pages = 1024,
                       .memory = test::FakeMemory::Config{},
                       .limits = {.limitBytes = limited ? kWaitLimitBytes : test::GovernorLimits{}.limitBytes},
                       .timing = &test::kM6FlashNextQ2});
    harness->model.decodeFinishes = false;
    for (uint32_t turn = 1; turn <= 4; ++turn) {
      harness->engine.submit(waitRequest(turn, 4000 * turn - 200, 5, 64));
      harness->runUntilIdle();
    }
    return harness;
  };
  const auto limited = run(true);
  const auto spare = run(false);
  const auto shape = [](const test::EngineHarness &harness) {
    std::vector<std::tuple<WorkKind, std::vector<uint32_t>, double>> commands;
    for (const test::EngineHarness::Command &command : harness.commands())
      commands.emplace_back(command.kind, command.rows, command.startMilliseconds);
    return commands;
  };
  require(limited->events.failedCount == 0 && limited->events.completedCount == 4 && limited->model.suspensions == 0,
          "a lone conversation under the limit failed or yielded");
  require(shape(*limited) == shape(*spare),
          "a lone conversation under the limit ran other commands, or at other times, than with memory to spare: " +
              std::to_string(limited->commands().size()) + " commands against " +
              std::to_string(spare->commands().size()));
}

// Refused again, it waits again, its age kept from the first refusal.
void testADeclinedRefusalHoldsNoClaimRoom() {
  for (const bool pastLimit : {false, true}) {
    LandingUnit landing{1ULL << 30};
    landing.landed = true;
    test::EngineHarness harness({.pages = 4096, .memory = test::FakeMemory::Config{}});
    MemoryLedger &ledger = harness.governor->ledger();
    ledger.addSource(landing);
    harness.model.laneFootprintBytes = 64 << 10;
    // Each start of request 2 finds memory short of its state until the
    // landing lands.
    bool refuses = true;
    harness.model.beginObserver = [&] {
      if (refuses && harness.model.lastBeginId == 2 && !harness.memory->held("limit")) {
        harness.memory->hold("limit", harness.governor->snapshot().headroomBytes - 32);
        landing.landed = false;
      }
    };
    const auto land = [&] {
      harness.memory->release("limit", harness.memory->held("limit"));
      landing.landed = true;
    };
    const auto waiting = [&] {
      return std::ranges::any_of(ledger.claims(), [](const auto &entry) {
        return entry.second.spec.requestId == 2 && entry.second.waiting;
      });
    };
    const auto submit = [&](uint64_t id, uint32_t tokens) {
      EngineRequest value = harness.request(id, std::vector<uint32_t>(tokens, static_cast<uint32_t>(id)));
      value.deadlineMilliseconds = 1e9;
      harness.engine.submit(std::move(value));
    };
    // Request 1 finds no free lane at its first attempt, so request 2,
    // submitted after it, is tried alone.
    harness.model.maximumLanes = 0;
    submit(1, 8193);
    static_cast<void>(harness.tick());
    harness.model.maximumLanes = model::ExecutionLimits::defaultLanes;
    submit(2, 16385);
    static_cast<void>(harness.tick());
    require(waiting() && harness.engine.resourceWaitSnapshot(harness.now()).memory == 1,
            "the start was not refused memory that lands later");
    const double refused = harness.now();
    land();
    // Request 1 starts at its retry and leads request 2.
    harness.runUntil([&] { return harness.model.requests.contains(1); }, "the first request did not start");
    require(!waiting() && harness.engine.resourceWaitSnapshot(harness.now()).memory == 0,
            "a start the scheduler declined held room on its claim");
    if (pastLimit)
      harness.advanceTo(refused + kResourceWaitTimeoutMilliseconds);
    // Request 1's last command wants request 2 again, which is refused again.
    harness.runUntil([&] { return harness.engine.resourceWaitSnapshot(harness.now()).memory == 1; },
                     "the declined start was not tried again");
    require(waiting() == !pastLimit &&
                harness.engine.resourceWaitSnapshot(harness.now()).oldestWaitMilliseconds >= harness.now() - refused,
            pastLimit ? "a declined start's claim held room again past the limit from its first wait"
                      : "a declined start's claim did not wait again once wanted, or its wait's age restarted");
    refuses = false;
    land();
    harness.runUntilIdle();
    require(harness.events.completedCount == 2 && harness.events.failedCount == 0, "the prompts did not finish");
  }
}

// The time a start waits for the host to admit it counts as its claim's wait, not as the decode commands' that ran
// beside it.
void testAHostRefusedStartWaitsOnItsClaim() {
  test::EngineHarness harness({.pages = 256, .memory = test::FakeMemory::Config{}, .timing = &test::kM6FlashNextQ2});
  harness.model.decodeFinishes = false;
  harness.model.laneFootprintBytes = 64 << 10;
  EngineRequest decoder = harness.request(1, std::vector<uint32_t>(40, 1));
  decoder.maxNewTokens = 100'000;
  decoder.deadlineMilliseconds = 1e9;
  harness.engine.submit(std::move(decoder));
  harness.runUntil([&] { return harness.events.outputs.contains(1); }, "the decoder did not decode");
  const test::GovernorLimits limits;
  const uint64_t other = harness.memory->hostBytes() - limits.hostSpareReserveBytes - harness.memory->total();
  harness.memory->setHost(other - kHostMarginBytes + (1ULL << 20), MemoryPressure::Normal);
  const double arrived = harness.now();
  EngineRequest prompt = harness.request(2, std::vector<uint32_t>(300, 2));
  prompt.deadlineMilliseconds = 1e9;
  harness.engine.submit(std::move(prompt));
  harness.runUntil([&] { return harness.now() >= arrived + 2000.0; }, "the clock did not move");
  require(!harness.events.tokenTimes.contains(2), "the host admitted a start short of its margin");
  harness.memory->setHost(other - 4 * kHostMarginBytes, MemoryPressure::Normal);
  const double released = harness.now();
  harness.runUntil([&] { return harness.events.tokenTimes.contains(2); }, "the prompt did not answer");
  const TtftParts &parts = harness.events.ttftParts.at(2);
  require(parts[static_cast<size_t>(TtftPart::ClaimWait)] > 0.5 * (released - arrived),
          "a start the host refused waited " + std::to_string(released - arrived) + " ms, of which " +
              std::to_string(parts[static_cast<size_t>(TtftPart::ClaimWait)]) + " ms counted as its claim's wait and " +
              std::to_string(parts[static_cast<size_t>(TtftPart::Decode)]) + " ms as decode commands'");
}

// A start beside a decoding lane gives back an idle rebuild-only arena it does not hold, but not the expert store
// the decode reads.
void testAStartReleasesAnIdleArenaBesideADecodingLane() {
  constexpr uint64_t kExtent = 4 * 4096, kState = 64 * 1024, kChunk = 64 * 1024, kArena = 256 * 1024;
  test::EngineHarness harness(
      {.pages = 64,
       .memory = test::FakeMemory::Config{},
       .limits = {.limitBytes = 3 * kChunk + kArena + kState + 2 * kExtent + kExtent}});
  // Three units, one its floor, of the four that would hold every expert.
  test::FakeElasticPool experts("experts", *harness.memory, kChunk, 1, 3, 4, 3);
  test::FakeElasticPool arena("vision_arena", *harness.memory, kArena, 0, 1, 1, 1);
  arena.rebuildOnly = true;
  static_cast<void>(harness.governor->ledger().addPool(experts));
  static_cast<void>(harness.governor->ledger().addPool(arena));
  harness.model.laneFootprintBytes = kState;
  harness.model.decodeFinishes = false;
  EngineRequest text = harness.request(1, std::vector<uint32_t>(40, 1));
  text.maxNewTokens = 30;
  text.deadlineMilliseconds = 1e9;
  harness.engine.submit(std::move(text));
  harness.runUntil([&] { return harness.events.outputs.contains(1); }, "the text request did not decode");
  EngineRequest second = harness.request(2, std::vector<uint32_t>(16, 2));
  second.deadlineMilliseconds = 1e9;
  harness.engine.submit(std::move(second));
  harness.runUntil([&] { return harness.events.outputs.contains(2); }, "the second request did not answer");
  require(!harness.events.usage.contains(1) && arena.shrinks == 1,
          "the second request started once the text request's decode ended (" +
              std::to_string(harness.events.outputs[1].size()) + " of its 30 tokens), not by giving back the "
              "idle arena (" + std::to_string(arena.shrinks) + " units)");
  require(experts.shrinks == 0, "a start took a unit of the store");
  harness.runUntilIdle();
  require(harness.events.completedCount == 2 && harness.events.failedCount == 0 && experts.shrinks == 0,
          "the text request did not finish beside the second request");
}

// An image start beside a decode keeps the encoder arena its image fits and gives back the idle embedding rows; the
// expert store keeps its units.
void testAnImageStartKeepsItsArenaAndGivesBackIdleRows() {
  constexpr uint64_t kExtent = 4 * 4096, kState = 64 * 1024, kChunk = 64 * 1024, kCache = 256 * 1024;
  test::EngineHarness harness(
      {.pages = 64,
       .memory = test::FakeMemory::Config{},
       .limits = {.limitBytes = 3 * kChunk + 2 * kCache + kState + 2 * kExtent + kExtent}});
  test::FakeElasticPool experts("experts", *harness.memory, kChunk, 1, 3, 4, 3);
  test::FakeElasticPool arena("vision_arena", *harness.memory, kCache, 0, 1, 1, 1);
  test::FakeElasticPool rows("embeddings", *harness.memory, kCache, 0, 1, 1, 1);
  arena.rebuildOnly = rows.rebuildOnly = true;
  static_cast<void>(harness.governor->ledger().addPool(experts));
  static_cast<void>(harness.governor->ledger().addPool(arena));
  static_cast<void>(harness.governor->ledger().addPool(rows));
  harness.model.laneFootprintBytes = kState;
  harness.model.decodeFinishes = false;
  // The image request's activation holds the arena from its first attempt.
  harness.model.beginObserver = [&] {
    if (harness.model.lastBeginId == 2) arena.hold(1);
  };
  EngineRequest text = harness.request(1, std::vector<uint32_t>(40, 1));
  text.maxNewTokens = 30;
  text.deadlineMilliseconds = 1e9;
  harness.engine.submit(std::move(text));
  harness.runUntil([&] { return harness.events.outputs.contains(1); }, "the text request did not decode");
  EngineRequest image = harness.request(2, std::vector<uint32_t>(16, 2));
  image.deadlineMilliseconds = 1e9;
  harness.engine.submit(std::move(image));
  harness.runUntil([&] { return harness.events.outputs.contains(2); }, "the image request did not answer");
  require(!harness.events.usage.contains(1) && rows.shrinks == 1,
          "the image request started once the text request's decode ended (" +
              std::to_string(harness.events.outputs[1].size()) + " of its 30 tokens), not by giving back the "
              "embedding rows nothing holds (" + std::to_string(rows.shrinks) + " units)");
  require(arena.shrinks == 0 && experts.shrinks == 0, "a start took the arena its image holds or a unit of the store");
  harness.runUntilIdle();
  require(harness.events.completedCount == 2 && harness.events.failedCount == 0 && experts.shrinks == 0,
          "the text request did not finish beside the image request");
}

// A decode gap past the scheduler's bound counts once, under the first cause that held in it; a gap within the
// bound counts nowhere.
void testADecodeGapNamesItsCause() {
  test::EngineHarness harness({.pages = 1024, .timing = &test::kM6FlashNextQ2});
  harness.model.decodeFinishes = false;
  EngineRequest decoder = harness.request(1, std::vector<uint32_t>(40, 1));
  decoder.maxNewTokens = 4000;
  decoder.deadlineMilliseconds = 1e9;
  harness.engine.submit(std::move(decoder));
  harness.runUntil([&] { return harness.events.outputs[1].size() > 8; }, "the decoder did not decode");
  const auto causes = [&] { return harness.engine.snapshot().decodeGapCauses; };
  require(causes().gaps == std::array<uint64_t, kGapCauses>{} &&
              causes().milliseconds == std::array<double, kGapCauses>{},
          "a decode gap within the bound counted under a cause");
  EngineRequest prompt = harness.request(2, std::vector<uint32_t>(16384, 2));
  prompt.maxNewTokens = 1;
  prompt.deadlineMilliseconds = 1e9;
  harness.engine.submit(std::move(prompt));
  harness.runUntil([&] { return harness.events.tokenTimes.contains(2); }, "the prompt did not answer");
  const DecodeGapCausesSnapshot counted = causes();
  const auto at = [](GapCause cause) { return static_cast<size_t>(cause); };
  const double target = harness.engine.snapshot().scheduler.decodeGapTargetMilliseconds;
  require(counted.gaps[at(GapCause::PrefillUnit)] > 0 &&
              counted.milliseconds[at(GapCause::PrefillUnit)] > target * counted.gaps[at(GapCause::PrefillUnit)] &&
              counted.prefillMilliseconds > 0.0,
          "the decode gaps the prompt's prefill units made past the bound did not count under a prefill unit: " +
              std::to_string(counted.gaps[at(GapCause::PrefillUnit)]) + " gaps");
  for (const GapCause cause : {GapCause::ClaimWait, GapCause::SsdRead, GapCause::PoolRelease, GapCause::Replan,
                               GapCause::Other})
    require(!counted.gaps[at(cause)], "a decode gap counted under a cause that did not hold in it");
}

// A decode gap ended by a command that reads experts the store missed counts as an SSD wait, for every lane of the
// command.
void testADecodeGapOnExpertReadsIsAnSsdWait() {
  test::EngineHarness harness({.pages = 1024, .memory = test::FakeMemory::Config{}, .timing = &test::kM6FlashNextQ2});
  test::FakeElasticPool experts("experts", *harness.memory, 1ULL << 20, 1, 1, 32, 1);
  harness.model.experts = &experts;
  harness.model.time(test::kM6FlashNextQ2);
  harness.model.decodeFinishes = false;
  for (uint64_t id = 1; id <= 4; ++id) {
    EngineRequest decoder = harness.request(id, std::vector<uint32_t>(40, static_cast<uint32_t>(id)));
    decoder.maxNewTokens = 64;
    decoder.deadlineMilliseconds = 1e9;
    harness.engine.submit(std::move(decoder));
  }
  harness.runUntilIdle();
  const EngineSnapshot snapshot = harness.engine.snapshot();
  const DecodeGapCausesSnapshot &counted = snapshot.decodeGapCauses;
  const auto at = [](GapCause cause) { return static_cast<size_t>(cause); };
  const double bound = snapshot.scheduler.decodeGapTargetMilliseconds;
  require(harness.longestDecodeGap() > bound && snapshot.scheduler.decodeBatchesByWidth[3] > 1,
          "four lanes did not decode in commands longer than the bound, " + std::to_string(bound) + " ms");
  require(counted.gaps[at(GapCause::SsdRead)] > 0 && !counted.gaps[at(GapCause::Other)] &&
              !counted.gaps[at(GapCause::Replan)] && !counted.gaps[at(GapCause::PoolRelease)],
          "decode gaps past the bound that commands reading missed experts ended counted " +
              std::to_string(counted.gaps[at(GapCause::SsdRead)]) + " times as an SSD wait, " +
              std::to_string(counted.gaps[at(GapCause::PoolRelease)]) + " as a pool release, " +
              std::to_string(counted.gaps[at(GapCause::Replan)]) + " as a replan and " +
              std::to_string(counted.gaps[at(GapCause::Other)]) + " under no cause");
}

// However long the command took.
void testADecodeGapIsAnSsdWaitOnlyWhenItsHotBlocksMissed() {
  for (const bool missed : {false, true}) {
    test::EngineHarness harness({.pages = 1024, .timing = &test::kM6FlashNextQ2});
    harness.model.decodeFinishes = false;
    const double bound = harness.engine.snapshot().scheduler.decodeGapTargetMilliseconds;
    harness.model.commandTimes = [&](const BatchPlan &plan, std::span<const ModelBatchItem>) {
      test::CommandTimes times;
      if (plan.kind == WorkKind::Decode) {
        times.wallMilliseconds = 2.0 * bound;
        times.sample.work.spilledKvReadBytes = missed ? 1ULL << 20 : 0;
      }
      return times;
    };
    EngineRequest decoder = harness.request(1, std::vector<uint32_t>(40, 1));
    decoder.maxNewTokens = 4000;
    decoder.deadlineMilliseconds = 1e9;
    harness.engine.submit(std::move(decoder));
    harness.runUntil([&] { return harness.events.tokenTimes[1].size() > 8; }, "the decoder did not decode");
    const DecodeGapCausesSnapshot counted = harness.engine.snapshot().decodeGapCauses;
    const auto at = [](GapCause cause) { return static_cast<size_t>(cause); };
    const uint64_t gaps = std::accumulate(counted.gaps.begin(), counted.gaps.end(), uint64_t{0});
    require(harness.longestDecodeGap() > bound && gaps > 0 &&
                counted.gaps[at(missed ? GapCause::SsdRead : GapCause::Other)] == gaps,
            std::string("decode gaps past the bound whose commands read ") + (missed ? "missed" : "no") +
                " hot blocks counted " + std::to_string(counted.gaps[at(GapCause::SsdRead)]) +
                " times as an SSD wait and " + std::to_string(counted.gaps[at(GapCause::Other)]) +
                " under no cause, of " + std::to_string(gaps));
  }
}

// Copies ahead for a pool's regrowth stay within about the unit the try lacked (one 16-page batch past it at most),
// and stop once the store is at its cap.
void testCopiesAheadForRegrowthStayWithinAUnit() {
  constexpr uint64_t pageBytes = 4096;
  constexpr uint32_t unitPages = 64;
  for (const bool atCap : {false, true}) {
    test::TestKvStorage storage(1024, pageBytes, 4);
    KvPool pool(storage, 0);
    test::TestKvTier tier(false);
    tier.transferLimit = 256;
    tier.capacity = 1024;
    engine::Cache cache(pool, &tier, test::ampleDiskBudget());
    Executor executor;
    executor.keptTier = std::make_shared<test::OffloadControl>();
    executor.keptTier->ready = true;
    Events events;
    test::GovernedHost host;
    engine::Engine engine{host.connect({.maxContext = 102400}), cache, executor, events};
    guardReleases(storage, engine);
    test::FakeElasticPool experts("experts", host.memory, unitPages * pageBytes, 1, 2, 3, atCap ? 2 : 1);
    static_cast<void>(host.governor.ledger().addPool(experts));
    double now = 1;
    for (uint64_t id = 1; id <= 4; ++id) {
      engine.submit(request(id, std::vector<uint32_t>(2060, static_cast<uint32_t>(id))));
      test::tickUntil(engine, now, [&] { return idle(engine); }, "a conversation did not finish");
    }
    require(!tier.demotions, "a temporary tier copied before anything asked for copies");
    host.leaveRoom(0);
    now += 2 * WriteBehind::kDelayMilliseconds;
    static_cast<void>(host.governor.controlPass(1000.0 * (kRegrowQuietSeconds + 1.0)));
    require(experts.units() == (atCap ? 2u : 1u) &&
                host.governor.ledger().growthLackBytes() == (atCap ? 0 : unitPages * pageBytes),
            "the regrowth try did not lack its unit from uncopied cache");
    // An Immediate claim reached uncopied cache: copies ahead pay
    // (MemoryLedger::copyDemand), the lanes asking for none.
    MemoryLedger &ledger = host.governor.ledger();
    const ClaimId reached = ledger.open({.cls = ClaimClass::Optional, .requestId = 1, .timing = NeedTiming::Immediate});
    static_cast<void>(ledger.free(reached, {.pages = 1}, 0, MemoryPressure::Normal));
    ledger.close(reached);
    require(host.governor.copyDemand() && !tier.demotions, "no claim reached uncopied cache");
    for (uint32_t step = 0; step < 32; ++step) {
      tier.complete();
      static_cast<void>(cache.pollTransfers());
      static_cast<void>(engine.tick(++now));
    }
    if (atCap)
      require(!tier.demotions, "write-behind copied ahead with the store at its cap");
    else
      require(tier.demotions >= unitPages && tier.demotions <= unitPages + 16,
              "write-behind copied " + std::to_string(tier.demotions) + " pages ahead for a " +
                  std::to_string(unitPages) + "-page unit");
  }
}

} // namespace

std::span<const test::TestCase> rulesTests() {
  static constexpr test::TestCase kTests[] = {
      {"testAStartPaysForThePrefixItActuallyRestoresAndWholeExtents",
       testAStartPaysForThePrefixItActuallyRestoresAndWholeExtents},
      {"testAPooledLaneNeedsItsOwnKvWhileTheHostIsShort", testAPooledLaneNeedsItsOwnKvWhileTheHostIsShort},
      {"testAStartPaysALaggingHostWithOneStoreChunk", testAStartPaysALaggingHostWithOneStoreChunk},
      {"testAnExchangeStillPricesPooledStartsAcrossAPreemption",
       testAnExchangeStillPricesPooledStartsAcrossAPreemption},
      {"testReplyCapturesDoNotStartAPromptTheCacheCannotPayFor",
       testReplyCapturesDoNotStartAPromptTheCacheCannotPayFor},
      {"testPooledStartsAfterAnExchangeSurviveCancellation",
       testPooledStartsAfterAnExchangeSurviveCancellation},
      {"testAStartUnderWarningUsesOnlyMemoryItCanReclaimNow", testAStartUnderWarningUsesOnlyMemoryItCanReclaimNow},
      {"testABurstUnderWarningPaysForEachLanesKvOnce", testABurstUnderWarningPaysForEachLanesKvOnce},
      {"testAStartThatReadsItsKvBackCountsNothingSetAside", testAStartThatReadsItsKvBackCountsNothingSetAside},
      {"testColdStartsKeepHistoryAsWindowsAdvance", testColdStartsKeepHistoryAsWindowsAdvance},
      {"testAWindowDiscountDoesNotMakeAPooledStartFit", testAWindowDiscountDoesNotMakeAPooledStartFit},
      {"testAWindowedStartPaysForGrowthBesideAPendingWrite", testAWindowedStartPaysForGrowthBesideAPendingWrite},
      {"testALoneWindowedLaneReachesItsPlanBesideTheTier", testALoneWindowedLaneReachesItsPlanBesideTheTier},
      {"testMissingWindowCopiesDoNotStrandStartsUnderWarning",
       [] { startsBesideUnwrittenWindows(WindowStart::Hit); }},
      {"testPooledStartAfterCancellationBesideUnwrittenWindows",
       [] { startsBesideUnwrittenWindows(WindowStart::Cancel); }},
      {"testAnExchangeWritesTheKvOfConversationsBetweenTurns", testAnExchangeWritesTheKvOfConversationsBetweenTurns},
      {"testAnExchangeWritesTheKvOfConversationsBetweenTurnsOfAPersistentCache",
       testAnExchangeWritesTheKvOfConversationsBetweenTurnsOfAPersistentCache},
      {"testAnExchangeLeavesAQueuedStartsChainBetweenHostPasses",
       [] { startsBesideUnwrittenWindows(WindowStart::BetweenPasses); }},
      {"testALowerPriorityClaimTakesNothingAHigherPriorityLaneNeeds",
       testALowerPriorityClaimTakesNothingAHigherPriorityLaneNeeds},
      {"testASpillLanesIndexPagesAreClaimedAtItsPriority", testASpillLanesIndexPagesAreClaimedAtItsPriority},
      {"testSupersedingClaimTakesThePassCommand", testSupersedingClaimTakesThePassCommand},
      {"testALaneOfACommandTakenOutsidePreparationEndsAtTheNextTick",
       testALaneOfACommandTakenOutsidePreparationEndsAtTheNextTick},
      {"testLandingPaysItsOwnerFirst", testLandingPaysItsOwnerFirst},
      {"testQuotaWaitIsNotAMemoryClaim", testQuotaWaitIsNotAMemoryClaim},
      {"testStreamsGrowBesideAWaitingPromptSentBeforeThem", testStreamsGrowBesideAWaitingPromptSentBeforeThem},
      {"testALaneBelowAWaitingClaimTakesWhatItLacksBeyondTheHeldPages",
       testALaneBelowAWaitingClaimTakesWhatItLacksBeyondTheHeldPages},
      {"testARestoredStateIsPromotedInAClaim", testARestoredStateIsPromotedInAClaim},
      {"testAReplayPointBesideACheckpointIsReservedInAClaim", testAReplayPointBesideACheckpointIsReservedInAClaim},
      {"testEnginesOnOneGovernorOfferTheCacheOnce", testEnginesOnOneGovernorOfferTheCacheOnce},
      {"testTtftPartsSumToTtft", testTtftPartsSumToTtft},
      {"testAHostRefusedStartWaitsOnItsClaim", testAHostRefusedStartWaitsOnItsClaim},
      {"testAStartReleasesAnIdleArenaBesideADecodingLane", testAStartReleasesAnIdleArenaBesideADecodingLane},
      {"testAnImageStartKeepsItsArenaAndGivesBackIdleRows", testAnImageStartKeepsItsArenaAndGivesBackIdleRows},
      {"testADecodeGapNamesItsCause", testADecodeGapNamesItsCause},
      {"testADecodeGapOnExpertReadsIsAnSsdWait", testADecodeGapOnExpertReadsIsAnSsdWait},
      {"testADecodeGapIsAnSsdWaitOnlyWhenItsHotBlocksMissed", testADecodeGapIsAnSsdWaitOnlyWhenItsHotBlocksMissed},
      {"testACancelBetweenPassesEndsBesideAHigherPrioritysDecode",
       testACancelBetweenPassesEndsBesideAHigherPrioritysDecode},
      {"testACancelBetweenPassesBesideItsOwnPrioritysDecodeKeepsThePasses",
       testACancelBetweenPassesBesideItsOwnPrioritysDecodeKeepsThePasses},
      {"testAHostRefusedStartIsFreedForByThePass", testAHostRefusedStartIsFreedForByThePass},
      {"testAStartTakesAQueuedChainItsRequestRestoresLater", testAStartTakesAQueuedChainItsRequestRestoresLater},
      {"testAHostRefusedStartBesideALaneTakesAQueuedChain", testAHostRefusedStartBesideALaneTakesAQueuedChain},
      {"testAHostPassForItsMarginAloneKeepsCertainReuse", testAHostPassForItsMarginAloneKeepsCertainReuse},
      {"testAReleasedEngineGivesBackItsCache", testAReleasedEngineGivesBackItsCache},
      {"testAStartRanksByTheWorkItHolds", testAStartRanksByTheWorkItHolds},
      {"testCopiesAheadForRegrowthStayWithinAUnit", testCopiesAheadForRegrowthStayWithinAUnit},
      {"testALaneAPlanLeavesOutWaitsForItsCommandNotOnItsClaim",
       testALaneAPlanLeavesOutWaitsForItsCommandNotOnItsClaim},
      {"testALeftOutLaneHoldsRoomForTheLimitFromItsFirstWait", testALeftOutLaneHoldsRoomForTheLimitFromItsFirstWait},
      {"testADeclinedRefusalHoldsNoClaimRoom", testADeclinedRefusalHoldsNoClaimRoom},
      {"testALoneLaneGrowsIntoThePooledLaneBuffers", testALoneLaneGrowsIntoThePooledLaneBuffers},
      {"testAnIdleEnginesPoolKeepsTheNextLanesBuffers", testAnIdleEnginesPoolKeepsTheNextLanesBuffers},
      {"testTheRequestAfterAWholeContextLaneTakesItsCachedPages",
       testTheRequestAfterAWholeContextLaneTakesItsCachedPages},
      {"testRequestsNearTheWholeContextOnASharedPrefixAllComplete",
       testRequestsNearTheWholeContextOnASharedPrefixAllComplete},
      {"testAGoBackShortBesideAConversationWaitsAndIsServed", testAGoBackShortBesideAConversationWaitsAndIsServed},
      {"testARequestThatWaitedYieldsToNoneSentAfterIt", testARequestThatWaitedYieldsToNoneSentAfterIt},
      {"testTwoRequestsThatDoNotFitTogetherBothComplete", testTwoRequestsThatDoNotFitTogetherBothComplete},
      {"testThreeRequestsOfWhichNoTwoFitAllComplete", testThreeRequestsOfWhichNoTwoFitAllComplete},
      {"testARequestThatCannotFitAloneFailsAtOnceWithATrueMessage",
       testARequestThatCannotFitAloneFailsAtOnceWithATrueMessage},
      {"testAnImageThatCannotFitIsRefusedBeforeItTakesAnything",
       testAnImageThatCannotFitIsRefusedBeforeItTakesAnything},
      {"testAPromptTakesKvBesideItsImagesOnlyThroughTheirCommand",
       testAPromptTakesKvBesideItsImagesOnlyThroughTheirCommand},
      {"testALonePromptAtTheLimitTakesFewerRowsForItsImages", testALonePromptAtTheLimitTakesFewerRowsForItsImages},
      {"testALoneRetryOnACountThatNeverHoldsEndsAtTheResourceWait",
       testALoneRetryOnACountThatNeverHoldsEndsAtTheResourceWait},
      {"testAWaitEndsAtTheClientsDeadline", testAWaitEndsAtTheClientsDeadline},
      {"testALoneConversationRunsAsWithMemoryToSpare", testALoneConversationRunsAsWithMemoryToSpare},
  };
  return kTests;
}
