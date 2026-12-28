#include "EngineTestSupport.hpp"
#include "FakeElasticPool.hpp"
#include "MemoryPasses.hpp"
#include "TestChecks.hpp"
#include "TestEngine.hpp"
#include "TestExecutor.hpp"
#include "TestKvPool.hpp"
#include "TestKvTier.hpp"
#include "TestRegistry.hpp"
#include "TestWriteBudget.hpp"
#include "engine/Engine.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

using namespace splash;
using namespace splash::engine;
using namespace splash::test;

namespace {

constexpr std::string_view testArea = "spill";

// A start that must spill while the SSD cache takes no writes fails naming that cache, not --max-memory.
TEST(AClosedTierRefusesAStartPastTheResidentContext) {
  test::TestKvStorage storage(64, 4096, 4);
  KvPool pool(storage, 0);
  test::TestKvTier tier;
  tier.writableFile = false;
  engine::Cache cache(pool, &tier, nullptr);
  Executor model;
  Events events;
  EngineConfig config = test::engineConfig();
  config.spill = {.capable = true,
                  .always = true,
                  .denseTokens = 2048,
                  .geometry = {.fullPageBytes = 423'936,
                               .indexPageBytes = 24'576,
                               .slotBytes = 425'984,
                               .residentTokens = 64,
                               .densePages = 64,
                               .windowPages = 64,
                               .groupPages = 256}};
  engine::Engine engine(config, cache, model, events);
  guardReleases(storage, engine);
  engine.submit(request(1, std::vector<uint32_t>(100, 3)));
  runUntilIdle(engine);
  require(events.failures == std::vector<std::string>{"capacity_exhausted"} &&
              engine.snapshot().spill.refusedClosed == 1 &&
              events.failureDetails.front().first.find("SSD cache") != std::string::npos &&
              events.failureDetails.front().first.find("--max-memory") == std::string::npos,
          "a request past the resident context did not fail naming the closed SSD cache");
}

void submit(Spilling &spill, uint64_t id, std::vector<uint32_t> prompt, uint32_t output) {
  spill.engine.submit(request(id, std::move(prompt), {.output = output, .deadline = 1e9}));
}

// A request starts Resident where its projection (output clipped at 4,096 tokens) fits the room beside the lanes'
// growth, even past the resident context, Spill where it does not; dense history never spills.
TEST(AdmissionSpillsWhatMemoryCannotHold) {
  // Memory holds 200 pages, the resident context 100.
  Spilling spill(1024, false, 100 * 100, 0, {4}, {}, {.limitBytes = 200 * 100});
  // Its output clipped at 4,096 tokens, it projects 137 pages, which memory holds.
  spill.decode(Spilling::prompt(1, 1, 8, 32'768));
  // Four pages and 4,096 tokens project 133 pages more, which it does not.
  spill.engine.submit(Spilling::prompt(2, 2, 4, 4'096));
  spill.runUntil("the second request did not start", [&] { return spill.events.startIds.size() == 2; });
  // Half a page of prompt and 8 tokens of output stay within the dense history's page.
  spill.engine.submit(request(3, std::vector<uint32_t>(16, 3), {.output = 8}));
  spill.runUntil("the third request did not start", [&] { return spill.events.startIds.size() == 3; });
  std::vector<KvMode> modes;
  for (const ActiveRequestSnapshot &active : spill.engine.snapshot().activeRequests)
    modes.push_back(active.kvMode);
  const SpillRequestsSnapshot counts = spill.counts();
  require(modes == std::vector<KvMode>{KvMode::Resident, KvMode::Spill, KvMode::Resident} && counts.resident == 2 &&
              counts.spill == 1,
          "admission did not keep in memory exactly the requests whose projection memory holds");
  spill.cancel({1, 2});
  require(spill.committedSlots() == 0, "a request kept its commitment");
}

// A Spill start commits a slot for each projected page without a copy, and each page draws its slot as written.
TEST(SpillCommitmentCoversTheChainWithoutCopies) {
  Spilling spill(64);
  // The first turn's pages are written nowhere: the tier takes no writes of Spill requests' pages.
  spill.allowSpillWrites(false);
  spill.serve(Spilling::prompt(1, 1, 4, 1));
  require(spill.tier.writes.empty() && spill.committedSlots() == 0,
          "the first turn wrote copies or kept its commitment");
  spill.allowSpillWrites(true);
  // The second turn restores four pages and a state and projects two pages more: six, none with a copy.
  spill.engine.submit(Spilling::prompt(2, 1, 6, 1));
  spill.runUntil("the second turn did not start", [&] { return spill.events.startIds.size() == 2; });
  require(spill.events.starts.back() == 4 * KvCache::pageTokens && spill.committedSlots() == 6,
          "the commitment left out the restored pages that have no copy");
  spill.runUntilIdle();
  require(spill.events.completedCount == 2 && spill.tier.writes.size() == 6 &&
              std::ranges::all_of(
                  spill.tier.draws,
                  [](model::DiskBudget::Draw draw) { return draw == model::DiskBudget::Draw::Commitment; }) &&
              spill.committedSlots() == 0 && spill.counts().spill == 2,
          "the restored and new pages were not written on the commitment");
}

// A quota short of the lane's whole history refuses the conversion, and the lane fails as Resident in decode.
TEST(ConversionCommitsTheHistoryWithoutCopies) {
  for (const uint32_t slots : {5U, 8U}) {
    Spilling spill(slots, false);
    // Two Full extents beside the Index runway, and one Index extent more.
    spill.storage.budgetPages = 9;
    // Seven pages of prompt and 40 tokens reach a ninth page past 248; the projection is then eight, none copied.
    spill.serve(Spilling::prompt(1, 1, 7, 40));
    const SpillRequestsSnapshot counts = spill.counts();
    if (slots == 5) {
      require(counts.converted == 0 && spill.tier.writes.empty() &&
                  spill.events.failures == std::vector<std::string>{"capacity_exhausted"},
              "a conversion the quota could not hold with the history went ahead");
      const std::string &message = spill.events.failureDetails.front().first;
      require(message.find(", a Resident lane of ") != std::string::npos &&
                  message.find(" tokens in decode, ") != std::string::npos &&
                  message.find("SSD cache") == std::string::npos,
              "the lane the quota refused did not fail naming its mode and phase alone: " + message);
    } else {
      require(counts.converted == 1 && counts.resident == 1 && spill.events.completedCount == 1 &&
                  spill.events.usage.at(1).second == 40 && spill.tier.writes.size() == 8 &&
                  spill.storage.allocatedBytes() <= 900,
              "the converted lane did not wait for its spilled pages and grow into them");
    }
    require(spill.committedSlots() == 0, "the lane kept its commitment");
  }
}

// A converting lane whose restored history has copies spills those pages at once, in the conversion's own take rather
// than at the claim's next retry, which would cost it a command, and decodes its whole output.
TEST(AConversionWithCopiesRunsInTheCommandItConvertsFor) {
  // The room beside the lanes holds 20 pages, as does the resident context.
  Spilling spill(400, false, 2'000, 0, {4}, {}, {.limitBytes = 2'000});
  // Ten pages and 4,096 tokens do not fit: the first turn spills, written through, and is cancelled as it decodes.
  spill.decode(Spilling::prompt(1, 1, 10, 4'096));
  spill.run(50);
  spill.cancel({1});
  require(spill.counts().spill == 1 && spill.tier.writes.size() >= 10,
          "the first turn did not spill its prompt's pages");
  // The second turn starts Resident on the first's whole chain, with its copies, and meets the 14-page wall in decode.
  spill.storage.budgetPages = 14;
  spill.engine.submit(Spilling::prompt(2, 1, 10, 120));
  // Checked after each tick, the one in which the lane converted.
  std::optional<bool> ran;
  spill.runUntil("the lane did not convert at the wall", [&] {
    if (spill.counts().converted == 1)
      ran = spill.engine.commandInFlight();
    return ran.has_value();
  });
  require(*ran, "the lane that converted did not run in the command it converted for");
  spill.runUntilIdle();
  require(spill.counts().converted == 1 && spill.counts().lengthEnds == 0 && spill.decoded(2, 120) &&
              spill.committedSlots() == 0,
          "the lane whose history had copies did not spill them when it converted");
}

// Decoder 1 converts at the wall owing copies that never land, so prompt 2's next unit waits up to the 10 ms its last
// took (Scheduler::waitsUntil). Returns the time of the tick that converted it.
double convertBesideAPrompt(Spilling &spill) {
  // Each decode step commits a page of tokens, so each after the first needs a page more.
  spill.model.decodeTokens = KvCache::pageTokens;
  spill.model.commandTimes = [](const BatchPlan &, std::span<const ModelBatchItem>) {
    return test::CommandTimes{.wallMilliseconds = 10.0};
  };
  EngineRequest decoder =
      request(1, std::vector<uint32_t>(7 * KvCache::pageTokens + 25, 1), {.output = 4'000, .deadline = 1e9});
  EngineRequest prompt = request(2, std::vector<uint32_t>(512 + 12 * 2048, 2), {.deadline = 1e9});
  spill.engine.submit(std::move(decoder));
  spill.engine.submit(std::move(prompt));
  // The wall stands once a unit of the prompt is in flight, its pages allocated, and no Full page is free.
  double converted = 0.0;
  uint64_t units = 0;
  for (uint32_t step = 0; step < 200 && !spill.counts().converted; ++step) {
    converted = spill.now;
    static_cast<void>(spill.engine.tick(spill.now++));
    const uint64_t planned = spill.engine.snapshot().scheduler.prefillBatches;
    if (planned > units && planned >= 2 && spill.engine.commandInFlight() &&
        !spill.pool.freePageCount(kv::PageForm::Full))
      spill.storage.budgetPages =
          static_cast<uint32_t>(spill.storage.allocatedBytes() / spill.storage.bytesPerPage(kv::PageForm::Full));
    units = planned;
  }
  const std::optional<double> wakeup = spill.engine.nextWakeupMilliseconds();
  require(spill.counts().converted == 1 && !spill.engine.commandInFlight() && wakeup && *wakeup > converted &&
              *wakeup <= converted + 10.0,
          "the prompt's next unit did not wait, for at most the 10 ms its last one took, for the decoder that "
          "converted owing its copies");
  return converted;
}

// Else the idle engine would ask for a wakeup in the past, and its loop would poll without blocking.
TEST(AUnitsWaitEndsWithItsLanes) {
  Spilling spill(400, false, 1'000'000, 0, {4}, {}, {}, false, {.count = 2048});
  static_cast<void>(convertBesideAPrompt(spill));
  spill.engine.cancel(1, 0.0);
  spill.engine.cancel(2, 0.0);
  static_cast<void>(spill.engine.tick(spill.now));
  std::optional<double> wakeup = spill.engine.nextWakeupMilliseconds();
  require(!wakeup || *wakeup > spill.now, "the wait's end outlived its lanes: the engine asks to be woken at once");
  spill.runUntilIdle();
  spill.run(50);
  wakeup = spill.engine.nextWakeupMilliseconds();
  require(idle(spill.engine) && !wakeup, "an idle engine asks to be woken at " + std::to_string(wakeup.value_or(0.0)) +
                                             " ms, now " + std::to_string(spill.now));
}

// The unit cannot run either: while it waits for the copies the engine must ask for no wakeup in the past.
TEST(AUnitsWaitRunsOutWithoutACommand) {
  Spilling spill(400, false, 1'000'000, 0, {4}, {}, {}, false, {.count = 2048});
  static_cast<void>(convertBesideAPrompt(spill));
  uint32_t idleTicks = 0, past = 0;
  for (uint32_t step = 0; step < 200; ++step) {
    const bool progressed = spill.engine.tick(spill.now);
    const std::optional<double> wakeup = spill.engine.nextWakeupMilliseconds();
    const bool nothing = !progressed && !spill.engine.commandInFlight();
    idleTicks += nothing;
    past += nothing && wakeup && *wakeup <= spill.now;
    spill.now += 1.0;
  }
  require(idleTicks > 50 && !past, "after " + std::to_string(past) + " of " + std::to_string(idleTicks) +
                                       " ticks that did nothing the engine asked to be woken at a time already past");
  // The wall goes and the copies land: the decoder goes on.
  spill.storage.budgetPages = 4'096;
  spill.engine.cancel(2, 0.0);
  spill.runUntil("the decoder did not go on once its copies landed",
                 [&] { return spill.events.outputs[1].size() >= 400; });
  spill.cancel({1});
}

// A Normal prompt refused at the wall gets a retry time that passes while Foreground work holds it off. While that work
// waits for copies (Scheduler::waitsUntil), the past time must not wake the engine at once.
TEST(ALaneFreeToRunKeepsNoRetryTime) {
  Spilling spill(100'000, true, 1'000'000, 0, {4}, {}, {}, false, {.count = 8192});
  spill.model.decodeTokens = KvCache::pageTokens;
  spill.model.commandTimes = [](const BatchPlan &, std::span<const ModelBatchItem>) {
    return test::CommandTimes{.wallMilliseconds = 10.0};
  };
  const auto submit = [&](uint64_t id, uint32_t tokens, uint32_t output, RequestPriority priority) {
    spill.engine.submit(request(id, std::vector<uint32_t>(tokens, static_cast<uint32_t>(id)),
                                {.output = output, .deadline = 1e9, .priority = priority}));
  };
  const auto fullPages = [&] {
    return static_cast<uint32_t>(spill.storage.allocatedBytes() / spill.storage.bytesPerPage(kv::PageForm::Full));
  };
  const auto processed = [&](uint64_t id) {
    for (const ActiveRequestSnapshot &active : spill.engine.snapshot().activeRequests)
      if (active.id == id)
        return active.promptProcessed;
    return 0u;
  };
  // The Normal prompt's first unit runs and leaves the wall; its second meets it and takes a retry time.
  submit(3, 512 + 12 * 2048, 8, RequestPriority::Normal);
  for (uint32_t step = 0; step < 10 && !spill.engine.commandInFlight(); ++step)
    static_cast<void>(spill.engine.tick(spill.now++));
  spill.storage.budgetPages = fullPages();
  for (uint32_t step = 0; step < 10 && (spill.engine.tick(spill.now) || spill.engine.commandInFlight()); ++step)
    spill.now += 1.0;
  const double retry = spill.now + kResourceRetryBackoffMilliseconds;
  require(processed(3) == 2048 && spill.engine.nextWakeupMilliseconds() == retry,
          "the Normal prompt's second unit took no retry time at the wall");
  // Room again for the Foreground decoder and prompt; past the Normal lane's retry, the wall stands again once a unit
  // of the prompt is in flight and no Full page is free.
  spill.storage.budgetPages = 8192;
  submit(1, 7 * KvCache::pageTokens + 25, 4'000, RequestPriority::Foreground);
  submit(2, 512 + 40 * 2048, 8, RequestPriority::Foreground);
  uint64_t units = spill.engine.snapshot().scheduler.prefillBatches;
  bool walled = false;
  uint32_t idleTicks = 0, past = 0;
  for (uint32_t step = 0; step < 300; ++step) {
    const bool progressed = spill.engine.tick(spill.now);
    const uint64_t planned = spill.engine.snapshot().scheduler.prefillBatches;
    if (!walled && spill.now > retry && planned > units && spill.engine.commandInFlight() &&
        spill.events.outputs.contains(1) && !spill.pool.freePageCount(kv::PageForm::Full)) {
      spill.storage.budgetPages = fullPages();
      walled = true;
    }
    units = planned;
    const std::optional<double> wakeup = spill.engine.nextWakeupMilliseconds();
    const bool nothing = !progressed && !spill.engine.commandInFlight();
    idleTicks += walled && nothing;
    past += nothing && wakeup && *wakeup <= spill.now;
    spill.now += 1.0;
  }
  require(walled && idleTicks > 50 && processed(3) == 2048,
          "the Foreground lanes did not meet the wall, or the Normal lane ran");
  require(!past, "after " + std::to_string(past) +
                     " ticks that did nothing the engine asked to be woken at a time already past");
  spill.storage.budgetPages = 8192;
  spill.cancel({1, 2, 3});
}

// The prompt's TTFT shows all of its unit's wait for the decoder whose memory lands (TtftPart::UnitWait).
TEST(AUnitsWaitCountsInItsPromptsTtft) {
  Spilling spill(400, false, 1'000'000, 0, {4}, {}, {}, false, {.count = 2048});
  const double converted = convertBesideAPrompt(spill);
  const double waitEnd = *spill.engine.nextWakeupMilliseconds();
  for (; spill.now <= waitEnd; spill.now += 1.0)
    static_cast<void>(spill.engine.tick(spill.now));
  spill.storage.budgetPages = 4'096;
  spill.runUntil("the prompt did not answer once the wall went", [&] { return !spill.events.outputs[2].empty(); });
  const double counted = spill.events.ttftParts.at(2)[static_cast<size_t>(TtftPart::UnitWait)];
  require(counted >= waitEnd - converted, "the prompt's TTFT counted " + std::to_string(counted) +
                                              " ms of its unit's " + std::to_string(waitEnd - converted) +
                                              " ms wait for the decoder");
  spill.cancel({1, 2});
}

// A start that memory refuses while lane 1 is resident: it suspends the lane, whose resume is denied, and runs alone.
void displaceLane(Spilling &spill, EngineRequest start) {
  spill.model.beginGrowthBlocked = [&spill] {
    return spill.model.lastBeginId == 2 && spill.model.requests.at(1).resident;
  };
  spill.model.resumeDenied = true;
  spill.engine.submit(std::move(start));
  spill.runUntil("the Normal request did not run", [&] { return spill.events.completedCount == 1; });
  require(spill.model.suspensions == 1, "the start did not suspend the lane");
}

// The displaced lane may resume; both requests end.
void resumeLane(Spilling &spill) {
  spill.model.resumeDenied = false;
  spill.runUntilIdle();
}

// A quota short of its projection bounds the resume, and the end at that bound counts as the converted lane's.
TEST(AConvertedLaneResumesUnderTheSpillRules) {
  for (const bool quotaHolds : {true, false}) {
    Spilling spill(16, false);
    // Two Full extents beside the Index runway, and one Index extent more.
    spill.storage.budgetPages = 9;
    // Seven pages of prompt and 100 tokens of output: the lane meets the wall past its eighth page and converts.
    spill.engine.submit(Spilling::prompt(1, 1, 7, {.output = 100, .priority = RequestPriority::Background}));
    spill.runUntil("the lane did not convert at the wall",
                   [&] { return spill.counts().converted == 1 && spill.events.outputs[1].size() >= 10; });
    // A Normal start is refused memory while the lane is resident, which suspends it.
    displaceLane(spill, Spilling::prompt(2, 2, 1, 1));
    // The seven pages its conversion copied, which the quota counts again, and two slots hold 288 tokens, 63 of output.
    if (!quotaHolds)
      spill.budget->setActiveLimitBytes((7 + 2) * 100);
    spill.model.resumeDenied = false;
    spill.runUntil("the converted lane did not resume", [&] { return spill.model.resumptions == 1; });
    const KvMode resumed = spill.engine.snapshot().activeRequests.front().kvMode;
    spill.runUntilIdle();
    const SpillRequestsSnapshot counts = spill.counts();
    const uint32_t output = quotaHolds ? 100 : 63;
    require(resumed == KvMode::Spill && spill.events.completedCount == 2 && spill.decoded(1, output) &&
                spill.model.outputLimits.at(1) == output,
            quotaHolds ? "a converted lane did not resume Spill with its whole output"
                       : "a converted lane's resume was not bounded to what the quota holds");
    require(counts.converted == 1 && counts.convertedLengthEnds == counts.lengthEnds &&
                counts.convertedBounded == counts.bounded && counts.bounded == (quotaHolds ? 0U : 1U) &&
                counts.lengthEnds == counts.bounded,
            "the converted lane's bounded resume or its end at the bound was not counted, as a bound and as the "
            "converted lane's");
    require(spill.committedSlots() == 0, "the lane kept its commitment");
  }
}

// Though the host takes no start, for which landed moves would else keep an empty Full extent as the runway.
TEST(AConvertedLanesMovesReleaseTheExtentsTheyEmpty) {
  Spilling spill(1024);
  const auto freeFullPages = [&] {
    const KvPoolSnapshot pool = spill.pool.snapshot();
    return pool.pagesFree - pool.index.pagesFree;
  };
  // Seven pages start Resident while the SSD cache takes no writes and convert at the wall of their extents.
  spill.tier.writableFile = false;
  spill.decode(Spilling::prompt(1, 1, 7, 400));
  spill.tier.writableFile = true;
  spill.storage.budgetPages = static_cast<uint32_t>(spill.storage.allocatedBytes() / 100);
  spill.runUntil("the lane did not convert", [&] { return spill.counts().converted == 1; });
  spill.host.pause(true);
  spill.storage.budgetPages = 256;
  // All its pages but the dense history and the window spill.
  spill.runUntil("the converted lane's pages did not spill",
                 [&] { return spill.cache.spillSnapshot().spilledPages >= 5 && !spill.engine.commandInFlight(); });
  require(freeFullPages() < spill.pool.extentPages(),
          "the converted lane's moves kept a Full extent they emptied at the wall");
  spill.runUntilIdle();
  require(spill.events.completedCount == 1 && spill.events.failedCount == 0 &&
              spill.engine.snapshot().resourceSuspensions == 0,
          "the converted lane failed or yielded");
}

// The KV mode of the request's lane, Resident before it has one.
KvMode kvMode(const Spilling &spill, uint64_t id) {
  for (const ActiveRequestSnapshot &active : spill.engine.snapshot().activeRequests)
    if (active.id == id)
      return active.kvMode;
  return KvMode::Resident;
}

void giveBack(Spilling &spill, const KvPageAcquisition &held) {
  for (const uint32_t page : held.pages)
    spill.pool.releasePage(page, false);
}

// Flash-Next's proportions: extents of 256 pages, a hot block floor of 390 MiB, a dense history and a tail window of a
// page each. The page ids cover every extent of Index pages the limit could hold, so that memory alone limits the pool.
struct FlashNextLanes {
  static constexpr Spilling::Pages kPages{.count = 65'536, .fullBytes = 423'936, .indexBytes = 24'576};
  Spilling spill;
  explicit FlashNextLanes(bool governed = false)
      : spill{16'384, false, 0, 200'000, Spilling::Extent{256}, {}, {}, governed, kPages} {
    spill.model.spilledReadFloorBytes = 390ULL << 20;
  }
  // No Full extent more: the bytes held, in whole Full pages.
  void wall() { spill.storage.budgetPages = static_cast<uint32_t>(spill.storage.allocatedBytes() / kPages.fullBytes); }
  // The lane's next command needs a page more.
  [[nodiscard]] bool needsPage(uint64_t id, uint32_t promptPages) {
    const uint64_t tokens = promptPages * KvCache::pageTokens + 1 + spill.events.outputs[id].size() +
                            model::ExecutionLimits::targetVerifyRows;
    return tokens > uint64_t{spill.cache.pageTable(id).pages.size()} * KvCache::pageTokens;
  }
  // Runs until lane 1, of a 64K prompt, decodes and one of the lanes needs a page alone, lane 2's prompt of `pages`
  // pages; then the wall, and no free Full page. Returns the pages it holds back.
  [[nodiscard]] KvPageAcquisition wallAsOneNeedsAPage(bool longLane, uint32_t pages) {
    spill.runUntil("one lane did not come to need a page alone", [&] {
      return !spill.engine.commandInFlight() && spill.events.outputs.contains(1) && needsPage(1, 2'046) == longLane &&
             needsPage(2, pages) != longLane;
    });
    require(kvMode(spill, 1) == KvMode::Resident && kvMode(spill, 2) == KvMode::Resident,
            "the lanes did not start Resident");
    wall();
    KvPageAcquisition held = spill.pool.acquirePages(spill.pool.freePageCount());
    require(held.granted(), "the free pages were not held back");
    return held;
  }
};

// What moving two extents of a lane's pages to the Index form frees.
constexpr uint64_t kTwoExtents = 2 * 256 * (FlashNextLanes::kPages.fullBytes - FlashNextLanes::kPages.indexBytes);

// FlashNextLanes under the governor's 40 GiB limit, with a history staging of 36,864 B a page.
struct FlashNextGoverned {
  // The room a Spill start finds: its first command's extent and state, not its Resident KV's extents.
  static constexpr uint64_t kStartRoomBytes = 300ULL << 20;
  explicit FlashNextGoverned(const std::function<void(Executor &)> &shape = {},
                             const Spilling::Pages &pages = FlashNextLanes::kPages)
      : spill{16'384, false, 0, 200'000, Spilling::Extent{256}, shape, {}, true, pages} {
    spill.model.spilledReadFloorBytes = 390ULL << 20;
    spill.model.stagingPageBytes = 36'864;
  }
  // Starts `request` Spill (Engine::placement): the room it finds holds its first command but not its Resident KV, and
  // the limit leaves the engine ample room again once it has its lane.
  void startSpill(EngineRequest request) {
    const uint64_t id = request.id;
    spill.host.leaveRoom(kStartRoomBytes);
    spill.engine.submit(std::move(request));
    spill.runUntil("the start did not start", [&] { return std::ranges::count(spill.events.startIds, id) != 0; });
    spill.host.leaveRoom(std::nullopt);
    require(kvMode(spill, id) == KvMode::Spill, "the start was not placed Spill");
  }
  // The memory wall: the engine holds what it does now and no more (GovernedHost::leaveRoom).
  void wall() { spill.host.leaveRoom(0); }
  // Ticks until the lane has decoded `tokens` tokens, between commands.
  void decode(uint64_t id, size_t tokens) {
    spill.runUntil("the lane did not decode",
                   [&] { return spill.events.outputs[id].size() >= tokens && !spill.engine.commandInFlight(); });
  }

  Spilling spill;
};

// A lone 64K lane at the engine's limit converts itself, its pages freeing more than the hot block floor.
TEST(ALongDecodingLaneConvertsItselfAtTheWall) {
  FlashNextGoverned lanes;
  Spilling &spill = lanes.spill;
  // 2,047 pages: one page's room left in its eighth extent.
  spill.decode(Spilling::prompt(1, 1, 2'046, 200));
  require(kvMode(spill, 1) == KvMode::Resident, "the lane did not start Resident");
  lanes.wall();
  spill.runUntilIdle();
  const SpillRequestsSnapshot counts = spill.counts();
  require(spill.events.completedCount == 1 && spill.decoded(1, 200), "the lane did not decode its whole output");
  require(counts.converted == 1 && spill.cache.spillSnapshot().spilledPages > 0,
          "the lane did not convert itself at the wall");
}

// Between its prefill commands, once its pages free more than the hot block floor and its growth.
TEST(APrefillingLaneConvertsItselfAtTheWall) {
  struct Run final {
    uint64_t converted = 0, spilledPages = 0;
    std::vector<std::string> failures;
    std::vector<uint32_t> output;
  };
  const auto run = [](bool walled) {
    FlashNextGoverned lanes;
    Spilling &spill = lanes.spill;
    spill.engine.submit(Spilling::prompt(1, 1, 2'046, 200));
    // 1,792 pages: seven whole extents.
    spill.runUntil("the prompt did not prefill 56K tokens", [&] {
      return spill.model.prefillChunks[1] != 0 && spill.cache.pageTable(1).pages.size() >= 1'792 &&
             !spill.engine.commandInFlight();
    });
    require(kvMode(spill, 1) == KvMode::Resident, "the prompt did not start Resident");
    if (walled) {
      lanes.wall();
      spill.runUntil("the prompt did not convert itself", [&] { return kvMode(spill, 1) == KvMode::Spill; });
      require(!spill.events.outputs.contains(1), "the prompt converted only once it decoded");
    }
    spill.runUntilIdle();
    return Run{.converted = spill.counts().converted,
               .spilledPages = spill.cache.spillSnapshot().spilledPages,
               .failures = spill.events.failures,
               .output = spill.events.outputs[1]};
  };
  const Run roomy = run(false), walled = run(true);
  require(roomy.converted == 0 && roomy.failures.empty() && roomy.output.size() == 200,
          "the prompt without the limit did not decode its output Resident");
  require(walled.converted == 1 && walled.spilledPages > 0 && walled.failures.empty(),
          "a prefilling lane at the limit did not convert itself and complete");
  require(walled.output == roomy.output, "the converted lane decoded another output");
}

// With no free Index page to land its copies in, the 64K lane does not convert and writes nothing.
TEST(ALaneConvertsOnlyWithAnIndexRunway) {
  FlashNextLanes lanes;
  Spilling &spill = lanes.spill;
  spill.decode(Spilling::prompt(1, 1, 2'046, 200));
  require(spill.pool.reclaimEmptyExtents(false, 1, kv::PageForm::Index) != 0 &&
              !spill.pool.freePageCount(kv::PageForm::Index),
          "the Index runway was not released");
  lanes.wall();
  spill.runUntilIdle();
  require(spill.counts().converted == 0 && spill.tier.writes.empty(),
          "a lane converted with no Index page to land its copies in");
}

// A growth only the host refuses never converts: the host exemption grows the lane Resident.
TEST(AGrowthTheHostRefusesDoesNotConvert) {
  FlashNextLanes lanes(true);
  Spilling &spill = lanes.spill;
  spill.decode(Spilling::prompt(1, 1, 2'046, 200));
  spill.host.setPressure(MemoryPressure::Warning);
  spill.runUntilIdle();
  require(spill.counts().converted == 0 && spill.decoded(1, 200),
          "a growth the host refused converted its lane, or the lane did not decode");
}

// Beside another lane the 64K lane converts itself rather than yield; a short lane's growth converts no other.
TEST(ALongLaneConvertsItselfBesideAnother) {
  for (const bool longLane : {true, false}) {
    FlashNextLanes lanes;
    Spilling &spill = lanes.spill;
    if (!longLane)
      spill.model.spilledReadFloorBytes = 0;
    spill.engine.submit(Spilling::prompt(1, 1, 2'046, 400));
    spill.engine.submit(Spilling::prompt(2, 2, 1, 600));
    const KvPageAcquisition held = lanes.wallAsOneNeedsAPage(longLane, 1);
    if (longLane) {
      spill.runUntil("the long lane did not convert itself", [&] { return kvMode(spill, 1) == KvMode::Spill; });
    } else {
      static_cast<void>(spill.engine.tick(spill.now++));
      require(kvMode(spill, 1) == KvMode::Resident, "a lane's growth converted another lane");
      spill.storage.budgetPages = FlashNextLanes::kPages.count;
    }
    giveBack(spill, held);
    spill.runUntilIdle();
    require((!longLane || (spill.counts().converted == 1 && !spill.engine.snapshot().resourceSuspensions)) &&
                spill.decoded(1, 400) && spill.decoded(2, 600),
            "a lane that could convert itself yielded, or a lane did not decode its whole output");
  }
}

// Pages a Resident lane shares count for no conversion: a 40K shared prefix blocks it, a 4K one does not.
TEST(ASharedPrefixCountsForNoConversion) {
  for (const uint32_t shared : {1'250U, 125U}) {
    FlashNextLanes lanes;
    Spilling &spill = lanes.spill;
    spill.decode(Spilling::prompt(2, 1, shared, 600));
    std::vector<uint32_t> prompt(shared * KvCache::pageTokens, 1);
    prompt.resize(2'046 * KvCache::pageTokens + 1, 3);
    spill.engine.submit(request(1, std::move(prompt), {.output = 400}));
    const KvPageAcquisition held = lanes.wallAsOneNeedsAPage(true, shared);
    require(spill.cache.pageTable(1).pages.front() == spill.cache.pageTable(2).pages.front(),
            "the lanes did not share their prefix's pages");
    spill.run(1);
    const bool converts = shared == 125;
    require((kvMode(spill, 1) == KvMode::Spill) == converts && spill.counts().converted == (converts ? 1U : 0U),
            converts ? "a lane whose own suffix passes the gate did not convert"
                     : "a lane converted on pages a Resident lane shares");
    giveBack(spill, held);
    spill.storage.budgetPages = FlashNextLanes::kPages.count;
    spill.runUntilIdle();
    require(spill.events.completedCount == 2 && spill.events.failures.empty(), "the lanes did not complete");
  }
}

// Its pages free less than the hot block floor. Alone at the wall it fails as on a target that cannot spill.
TEST(AShortLaneDoesNotConvert) {
  for (const bool prefilling : {true, false}) {
    FlashNextLanes lanes;
    Spilling &spill = lanes.spill;
    if (prefilling) {
      // A 64K prompt that starts Resident while no writes are taken and meets the wall before 32K tokens.
      spill.tier.writableFile = false;
      spill.storage.budgetPages = 1'024;
      spill.engine.submit(Spilling::prompt(1, 1, 2'046, 200));
      spill.runUntil("the prompt did not start", [&] { return spill.model.prefillChunks[1] >= 1; });
      spill.tier.writableFile = true;
    } else {
      // 1,023 pages: one page's room left in its fourth extent.
      spill.decode(Spilling::prompt(1, 1, 1'022, 200));
      lanes.wall();
    }
    spill.runUntilIdle();
    require(spill.counts().converted == 0 && spill.cache.spillSnapshot().spilledPages == 0,
            std::string("a short ") + (prefilling ? "prefilling" : "decoding") + " lane converted to Spill");
    require(spill.events.failures == std::vector<std::string>{"capacity_exhausted"},
            "the lone lane did not fail at the wall");
    const std::string &message = spill.events.failureDetails.front().first;
    require(message.find(", a Resident lane of ") != std::string::npos &&
                message.find(prefilling ? " tokens in prefill, " : " tokens in decode, ") != std::string::npos &&
                message.find("SSD cache") == std::string::npos,
            "the lone lane's failure did not name its mode and phase alone: " + message);
  }
}

// It also names the Metal memory outside the engine's buffers, and not the SSD cache, which holds none of its KV.
TEST(ALoneResidentWallNamesItsModeAndPhase) {
  const test::GovernorLimits limits;
  Spilling spill{16'384, false, 0, 200'000, Spilling::Extent{256}, {}, limits, true, FlashNextLanes::kPages};
  // A 64K prompt that starts Resident, as while the SSD cache takes no writes.
  spill.tier.writableFile = false;
  spill.engine.submit(Spilling::prompt(1, 1, 2'046, 200));
  spill.runUntil("the prompt did not start", [&] { return spill.model.prefillChunks[1] >= 1; });
  spill.tier.writableFile = true;
  // Memory outside the engine's buffers takes the room the limit leaves.
  const uint64_t untracked = limits.limitBytes - std::min(limits.limitBytes, spill.host.memory.total());
  spill.host.memory.holdUntracked(untracked);
  spill.runUntilIdle();
  require(spill.events.failures == std::vector<std::string>{"capacity_exhausted"},
          "the lone prefill did not fail at the limit");
  const std::string &message = spill.events.failureDetails.front().first;
  require(message.find("; the request, a Resident lane of 65473 tokens in prefill, ") != std::string::npos &&
              message.find(" beside device_untracked_bytes=" + std::to_string(untracked) + " of Metal memory") !=
                  std::string::npos &&
              message.find("SSD cache") == std::string::npos,
          "the lone prefill's failure did not name its lane and the memory outside the engine's buffers alone: " +
              message);
}

// A lane whose spill would free about 101 MiB past the hot block floor, short of the 103.5 MiB extent its growth lacks,
// does not convert; a store unit meets the extent and it decodes Resident.
TEST(ALaneFreeingLessThanItsNeedDoesNotConvert) {
  FlashNextLanes lanes(true);
  Spilling &spill = lanes.spill;
  test::FakeElasticPool experts("experts", spill.host.memory, 128ULL << 20, 0, 1, 1, 1);
  static_cast<void>(spill.host.governor.ledger().addPool(experts));
  // 1,279 pages: one page's room left in its fifth extent.
  spill.decode(Spilling::prompt(1, 1, 1'278, 200));
  spill.host.leaveRoom(0);
  spill.runUntilIdle();
  require(spill.counts().converted == 0 && experts.shrinks == 1,
          "a lane whose spill freed less than the floor and its need converted");
  require(spill.decoded(1, 200), "the lane did not decode its whole output");
}

// The pooled buffers the next lane starts from (Executor::pooledLaneBytes), `bytes` of them, which only KV in service
// takes: a lane's start takes none of them.
void poolTheNextLanesBuffers(Spilling &spill, uint64_t bytes) {
  spill.host.memory.hold("states", bytes);
  spill.model.heldStateBytes += bytes;
  spill.model.pooledLaneBytes += bytes;
}

// The limit leaves `room` past what memory holds, `pooled` of it as the next lane's buffers, and the SSD cache holds
// `slots` pages, for a prompt of 2,046 pages.
struct ShortOfBoth {
  explicit ShortOfBoth(uint64_t room, uint64_t pooled = 0, uint32_t slots = 1'000)
      : spill{slots, false, 0, 200'000, Spilling::Extent{256}, {}, {}, true, FlashNextLanes::kPages} {
    if (pooled)
      poolTheNextLanesBuffers(spill, pooled);
    spill.host.leaveRoom(room);
  }
  Spilling spill;
};

// Its room short of the projection, the tier closed, or the daily write budget overdrawn by another writer.
enum class Unspillable : uint8_t { Quota, Closed, WriteBudget };
constexpr std::array kUnspillable{Unspillable::Quota, Unspillable::Closed, Unspillable::WriteBudget};
void cannotSpill(Spilling &spill, Unspillable way) {
  if (way == Unspillable::Closed)
    spill.tier.writableFile = false;
  if (way == Unspillable::WriteBudget) {
    spill.budget->setWriteBudget(2 * kHostPageBytes);
    test::spendWriteBudget(spill.budget);
  }
}
std::string unspillable(Unspillable way) {
  return way == Unspillable::Quota    ? " for a short quota"
         : way == Unspillable::Closed ? " while the tier took no writes"
                                      : " while the write budget was spent";
}
std::string failureDetail(const Events &events) {
  return events.failureDetails.empty() ? std::string() : ": " + events.failureDetails.front().first;
}

// The lane, the Metal memory outside the engine's buffers, and the bytes its least start needs beside those there are.
bool namesTheMemoryShortfall(const std::string &message) {
  const uint64_t extents = 8 * 256 * FlashNextLanes::kPages.fullBytes;
  const std::string lane = "; the request, a Resident lane of 65473 tokens at its start, does not fit in the memory "
                           "this server may use beside device_untracked_bytes=";
  const std::string needs = ": it needs memory_needed_bytes=", has = ", where memory_available_bytes=";
  const size_t at = message.find(needs), there = message.find(has);
  if (message.find(lane) == std::string::npos || at == std::string::npos || there == std::string::npos)
    return false;
  const uint64_t needed = std::stoull(message.substr(at + needs.size()));
  return needed >= extents && needed < extents + FlashNextLanes::kPages.fullBytes &&
         std::stoull(message.substr(there + has.size())) < needed;
}

// Rather than fail partway through its prefill. Two that cannot fit even alone also say that fewer prompt tokens do.
TEST(ALoneStartMemoryCannotHoldIsRefusedAtItsStart) {
  for (const Unspillable way : kUnspillable) {
    ShortOfBoth both(400ULL << 20);
    Spilling &spill = both.spill;
    cannotSpill(spill, way);
    spill.serve(Spilling::prompt(1, 1, 2'046, 200));
    const std::string message = spill.events.failureDetails.empty() ? "" : spill.events.failureDetails.front().first;
    const std::string code = way == Unspillable::Quota    ? "kv_disk_quota"
                             : way == Unspillable::Closed ? "capacity_exhausted"
                                                          : "kv_write_budget";
    const CapacityLimit limit = way == Unspillable::Quota    ? CapacityLimit::DiskQuota
                                : way == Unspillable::Closed ? CapacityLimit::ClosedDisk
                                                             : CapacityLimit::None;
    const CapacityShortfall capacity =
        spill.events.capacities.empty() ? CapacityShortfall{} : spill.events.capacities.front();
    require(spill.events.failures == std::vector<std::string>{code} && spill.model.prefillChunks[1] == 0 &&
                spill.events.retryAfters == std::vector<uint32_t>{way == Unspillable::WriteBudget ? 21'600U : 0U} &&
                namesTheMemoryShortfall(message) && capacity.limit == limit &&
                capacity.fitsTokens < (limit == CapacityLimit::None ? 1U : 65'473U),
            "a start alone that neither memory nor the SSD cache holds was not refused at its start naming both" +
                unspillable(way) + failureDetail(spill.events));
  }
}

// Eight Full extents hold 2,048 of the 2,056 pages it projects: it ends with Length after 48 of its 300 tokens.
TEST(ALoneStartTakesMemorysBound) {
  for (const Unspillable way : kUnspillable) {
    ShortOfBoth both(900ULL << 20);
    Spilling &spill = both.spill;
    cannotSpill(spill, way);
    spill.serve(Spilling::prompt(1, 1, 2'046, 300));
    const SpillRequestsSnapshot counts = spill.counts();
    require(spill.events.completedCount == 1 && spill.events.failures.empty() && counts.resident == 1 &&
                counts.spill == 0 && counts.bounded == 1 && counts.lengthEnds == 1 &&
                spill.model.outputLimits.at(1) == 48 && spill.events.usage.at(1).second == 48 &&
                spill.events.boundedIds == std::vector<uint64_t>{1},
            "a start alone whose prompt memory holds did not start Resident and end at memory's bound" +
                unspillable(way) + failureDetail(spill.events));
  }
}

// That bound holds through a suspension: a Resident resume meets no admission that sets it again, and without it the
// lane would run into the wall past what it has streamed and fail there.
TEST(AResumeKeepsMemorysBound) {
  ShortOfBoth both(900ULL << 20);
  Spilling &spill = both.spill;
  cannotSpill(spill, Unspillable::Closed);
  spill.decode(Spilling::prompt(1, 1, 2'046, {.output = 300, .priority = RequestPriority::Background}), 10);
  require(spill.model.outputLimits.at(1) == 48, "the request did not start under memory's bound");
  // A Normal start is refused memory while it is resident, which suspends it.
  spill.model.refuseBeside(2, 1);
  spill.model.resumeDenied = true;
  spill.engine.submit(Spilling::prompt(2, 2, 1, 1));
  spill.runUntil("the Normal request did not run beside the suspended one",
                 [&] { return spill.model.suspensions == 1 && spill.events.completedCount == 1; });
  resumeLane(spill);
  require(spill.model.resumptions == 1 && spill.events.completedCount == 2 && spill.events.failures.empty() &&
              spill.model.outputLimits.at(1) == 48 && spill.events.usage.at(1).second == 48 &&
              spill.events.boundedIds == std::vector<uint64_t>{1},
          "a resume lost the bound memory set at its start: limit " + std::to_string(spill.model.outputLimits.at(1)) +
              failureDetail(spill.events));
}

// They cover what memory lacks: its claim in service takes them, where a start's would keep them.
TEST(ALoneStartCountsTheNextLanesBuffers) {
  ShortOfBoth both(400ULL << 20, 768ULL << 20);
  Spilling &spill = both.spill;
  spill.serve(Spilling::prompt(1, 1, 2'046, 200));
  require(spill.events.completedCount == 1 && spill.decoded(1, 200) && spill.model.pooledLaneBytes == 0,
          "a start alone that the next lane's buffers hold did not take them and decode: " +
              failureDetail(spill.events));
}

// 2,050 slots hold the prompt's 2,047 pages and 127 of its 300 output tokens, so it starts Spill under that bound.
TEST(ALoneStartMemoryCannotHoldTakesTheQuotasBound) {
  ShortOfBoth both(400ULL << 20, 0, 2'050);
  Spilling &spill = both.spill;
  spill.serve(Spilling::prompt(1, 1, 2'046, 300));
  const SpillRequestsSnapshot counts = spill.counts();
  require(spill.events.completedCount == 1 && spill.events.failures.empty() && counts.spill == 1 &&
              counts.resident == 0 && spill.model.outputLimits.at(1) == 127 && spill.events.usage.at(1).second == 127 &&
              spill.events.boundedIds == std::vector<uint64_t>{1},
          "a start alone that memory does not hold did not start Spill under the quota's bound: " +
              failureDetail(spill.events));
}

// The claim counts what the plan counts: KV in whole extents and the lane buffers the pool lacks, but no state its
// prefill captures. From the exact room of the resident bound (ContextBounds::resident) to an extent less a byte more.
TEST(ALoneStartWithinTheResidentContextStarts) {
  constexpr uint64_t extent = 256 * FlashNextLanes::kPages.fullBytes, lane = 276'496'384;
  for (const uint64_t slack : {uint64_t{0}, extent / 2, extent - 1})
    for (const Unspillable way : kUnspillable) {
      Spilling spill{1'000, false, 0, 65'521, Spilling::Extent{256}, {}, {}, true, FlashNextLanes::kPages};
      spill.model.laneFootprintBytes = lane;
      spill.host.memory.hold("states", lane);
      spill.model.heldStateBytes = lane;
      spill.model.pooledLaneBytes = lane;
      spill.host.leaveRoom(8 * extent + slack);
      cannotSpill(spill, way);
      spill.serve(request(1, std::vector<uint32_t>(65'489, 1), {.output = 32}));
      const SpillRequestsSnapshot counts = spill.counts();
      require(spill.events.completedCount == 1 && spill.events.failures.empty() && counts.resident == 1 &&
                  counts.spill == 0 && spill.events.usage.at(1).second == 32 && spill.events.boundedIds.empty(),
              "a start alone at the resident context in room for its extents and " + std::to_string(slack) +
                  " B did not start Resident and decode its output" + unspillable(way) + failureDetail(spill.events));
    }
}

// It never prefills beside that lane.
TEST(AStartMemoryCannotHoldBesideALaneWaitsForIt) {
  for (const Unspillable way : kUnspillable) {
    ShortOfBoth both(1'200ULL << 20);
    Spilling &spill = both.spill;
    cannotSpill(spill, way);
    spill.decode(Spilling::prompt(1, 1, 1'000, 100));
    spill.engine.submit(Spilling::prompt(2, 2, 2'046, 50));
    bool beside = false;
    spill.runUntil("the requests did not end", [&] {
      beside = beside || (spill.events.completedCount == 0 && spill.model.prefillChunks[2] > 0);
      return idle(spill.engine);
    });
    require(!beside && spill.events.completedCount == 2 && spill.decoded(2, 50),
            "a start memory could not hold beside a lane prefilled beside it, or did not decode after it" +
                unspillable(way) + failureDetail(spill.events));
  }
}

// Refused at its start, never prefilled.
TEST(AStartMemoryNeverHoldsIsDecidedOnceTheLaneEnds) {
  ShortOfBoth both(800ULL << 20);
  Spilling &spill = both.spill;
  spill.tier.writableFile = false;
  spill.decode(Spilling::prompt(1, 1, 1'000, 100));
  spill.engine.submit(Spilling::prompt(2, 2, 2'046, 50));
  spill.runUntil("the start was not refused", [&] { return spill.events.failedCount != 0; });
  require(spill.events.completedCount == 1 && spill.events.usage.at(1).second == 100 &&
              spill.events.failures == std::vector<std::string>{"capacity_exhausted"} &&
              spill.model.prefillChunks[2] == 0 && namesTheMemoryShortfall(spill.events.failureDetails.front().first),
          "a start memory does not hold even alone was not refused at its start once the lane beside it ended" +
              failureDetail(spill.events));
  spill.runUntilIdle();
}

// Beside a lane of a lower priority, the same start makes that lane yield, as a start refused memory does, and prefills
// only once it has; it decodes, and the lane decodes its output once it resumes.
TEST(AStartMemoryCannotHoldBesideALowerLaneMakesItYield) {
  for (const RequestPriority arrival : {RequestPriority::Normal, RequestPriority::Foreground}) {
    ShortOfBoth both(1'200ULL << 20);
    Spilling &spill = both.spill;
    spill.decode(Spilling::prompt(1, 1, 1'000, {.output = 100, .priority = RequestPriority::Background}));
    spill.engine.submit(Spilling::prompt(2, 2, 2'046, {.output = 50, .priority = arrival}));
    bool beside = false;
    size_t decodedBefore = 0;
    spill.runUntil("the requests did not end", [&] {
      beside = beside || (spill.engine.snapshot().prioritySuspensions == 0 && spill.model.prefillChunks[2] > 0);
      if (!spill.events.outputs.contains(2))
        decodedBefore = spill.events.outputs.at(1).size();
      return idle(spill.engine);
    });
    require(!beside && spill.engine.snapshot().prioritySuspensions == 1 && decodedBefore <= 2 &&
                spill.events.completedCount == 2 && spill.decoded(2, 50) && spill.decoded(1, 100),
            "a start memory could not hold prefilled beside a lower priority's lane before that lane yielded to it, or "
            "the two did not decode");
  }
}

// Suspending the Background lanes would bring the start no closer to running.
TEST(AStartWaitingForALaneOfItsPriorityLeavesLowerLanesRunning) {
  ShortOfBoth both(1'200ULL << 20);
  Spilling &spill = both.spill;
  const auto submit = [&](uint64_t id, uint32_t pages, uint32_t output, RequestPriority priority) {
    spill.engine.submit(
        Spilling::prompt(id, static_cast<uint32_t>(id), pages, {.output = output, .priority = priority}));
  };
  submit(2, 100, 300, RequestPriority::Background);
  submit(3, 100, 300, RequestPriority::Background);
  spill.runUntil("the Background lanes did not decode",
                 [&] { return spill.events.outputs.contains(2) && spill.events.outputs.contains(3); });
  submit(1, 1'000, 100, RequestPriority::Foreground);
  spill.runUntil("the Foreground lane did not decode", [&] { return spill.events.outputs.contains(1); });
  submit(4, 2'046, 50, RequestPriority::Foreground);
  // While the Foreground lane is in service: the lanes suspended, and the start's prefill chunks.
  uint64_t suspended = 0;
  uint32_t chunks = 0;
  spill.runUntil("the requests did not end", [&] {
    if (!spill.events.usage.contains(1)) {
      const EngineSnapshot snapshot = spill.engine.snapshot();
      suspended = snapshot.prioritySuspensions + snapshot.resourceSuspensions;
      chunks = spill.model.prefillChunks[4];
    }
    return idle(spill.engine);
  });
  require(suspended == 0 && chunks == 0 && spill.events.completedCount == 4 && spill.decoded(4, 50) &&
              spill.events.usage.at(2).second == 300 && spill.events.usage.at(3).second == 300,
          "beside a lane of its priority, a start that waits for it suspended " + std::to_string(suspended) +
              " lanes and ran " + std::to_string(chunks) + " prefill chunks, or the requests did not decode" +
              failureDetail(spill.events));
}

// Lane demand counts the hot block floor a prefilling Spill lane waits for, and none once it holds it.
TEST(LaneDemandCountsTheHotFloorALaneWaitsFor) {
  Spilling spill(Spilling::Governed{}, 1024, true);
  spill.model.spilledReadFloorBytes = 50'000;
  spill.engine.submit(Spilling::prompt(1, 1, 40, 64));
  uint64_t waiting = 0;
  spill.runUntil("the Spill lane did not take its floor", [&] {
    if (!spill.events.outputs.contains(1))
      waiting = std::max(waiting, spill.host.governor.ledger().laneDemandBytes());
    return spill.model.spilledReadFloors.contains(1) && !spill.engine.commandInFlight();
  });
  static_cast<void>(spill.engine.tick(spill.now++));
  require(waiting >= 50'000, "the floor a Spill lane in prefill waits for was not counted");
  require(spill.host.governor.ledger().laneDemandBytes() < 50'000, "a floor the lane holds was counted");
  spill.runUntilIdle();
  require(spill.events.failedCount == 0, "the lane failed");
}

// A start refused memory waits without converting, then starts in the mode its attempt placed, counted once.
TEST(AStartRefusedMemoryCountsNoConversion) {
  Spilling spill(64, false);
  spill.model.deniedReservations = 1000;
  spill.model.tierStates();
  // The first turn's state goes to the disk: the second restores it.
  spill.serve(Spilling::prompt(1, 1, 4, 1));
  spill.model.deniedReservations = 0;
  // A resident lane decodes within its last page.
  spill.decode(Spilling::prompt(3, 3, 3, 30));
  // The second turn's restore is refused memory for 2 s.
  spill.storage.growthBlocked = true;
  spill.engine.submit(Spilling::prompt(2, 1, 6, 1));
  for (int step = 0; step < 20; ++step) {
    spill.now += 100;
    static_cast<void>(spill.engine.tick(spill.now));
  }
  require(spill.events.startIds.size() == 2 && spill.tier.writes.empty() && spill.counts().converted == 0,
          "a start refused memory converted, or counted a conversion");
  // Once memory grows again it starts Resident, its attempt's mode.
  spill.storage.growthBlocked = false;
  spill.runUntilIdle();
  const SpillRequestsSnapshot counts = spill.counts();
  require(spill.events.completedCount == 3 && counts.converted == 0 && counts.spill == 0 && counts.resident == 3,
          "a start was not counted once, by the mode it started in");
}

// A Spill start short of quota is bounded to what it holds, waits for other commitments behind a later arrival that
// leads it, or is refused (kv_disk_quota) when the quota cannot hold it alone.
TEST(ShortQuotaBoundsWaitsOrRefusesASpillStart) {
  {
    // 3 pages of prompt and 200 tokens of output project 9 pages: 5 hold the prompt and 63 tokens.
    Spilling spill(5);
    spill.serve(Spilling::prompt(1, 1, 3, 200));
    const SpillRequestsSnapshot counts = spill.counts();
    require(spill.events.completedCount == 1 && spill.events.usage.at(1).second == 63 &&
                spill.model.outputLimits.at(1) == 63 && counts.bounded == 1 && counts.lengthEnds == 1 &&
                spill.events.boundedIds == std::vector<uint64_t>{1} && spill.tier.writes.size() == 5 &&
                spill.committedSlots() == 0,
            "a start the quota holds with a page of output was not bounded to it");
  }
  {
    Spilling spill(10);
    // The first request commits 8 of the 10 slots.
    spill.decode(Spilling::prompt(1, 1, 2, 191));
    // The second waits for 4 pages; the third, with one page of prompt, leads it and fits in the 2 left.
    spill.engine.submit(Spilling::prompt(2, 2, 3, 200));
    spill.runUntil("the second request did not wait for the quota", [&] { return spill.waits().diskQuota == 1; });
    spill.engine.submit(Spilling::prompt(3, 3, 1, 31));
    spill.run(5);
    const ResourceWaitSnapshot waits = spill.waits();
    require(spill.events.startIds == std::vector<uint64_t>{1, 3} && waits.diskQuota == 1 && waits.memory == 0 &&
                waits.heldBehindRefusal == 0,
            "a start waiting for the quota held back a later arrival that leads it");
    spill.runUntilIdle();
    require(spill.events.startIds == std::vector<uint64_t>{1, 3, 2} && spill.events.completedCount == 3 &&
                spill.events.usage.at(2).second == 200 && spill.events.usage.at(3).second == 31 &&
                spill.events.boundedIds.empty() && spill.committedSlots() == 0,
            "the waiting start did not run once the quota it waited for came back, or ended bounded");
  }
  {
    Spilling spill(3);
    spill.serve(Spilling::prompt(1, 1, 3, 200));
    require(spill.events.failures == std::vector<std::string>{"kv_disk_quota"} &&
                !spill.events.failureDetails.front().second &&
                spill.events.failureDetails.front().first.find("--max-cache-disk") != std::string::npos &&
                spill.counts().refusedQuota == 1 && spill.committedSlots() == 0,
            "a start the quota cannot hold even alone was not refused naming it");
  }
  {
    // The quota holds it, and the volume, which other files filled since, does not.
    Spilling spill(20);
    spill.budget->setActiveLimitBytes(3 * 100);
    spill.serve(Spilling::prompt(1, 1, 3, 200));
    require(spill.events.failures == std::vector<std::string>{"kv_disk_quota"} &&
                spill.events.capacities ==
                    std::vector<CapacityShortfall>{{CapacityLimit::DiskSpace, 3 * KvCache::pageTokens - 1}},
            "a start the volume alone cannot hold was not refused naming its free space" + failureDetail(spill.events));
  }
}

// A Resident start it leads, whose chain has no unheld copies, starts beside it (competesForQuota).
TEST(AQuotaWaitHoldsBackOnlyStartsCompetingForIt) {
  // The room beside the lanes holds 20 pages: a projection past it spills, one within a page stays Resident.
  Spilling spill(10, false, 0, KvCache::pageTokens, {4}, {}, {.limitBytes = 20 * 100});
  const auto submit = [&](uint64_t id, uint32_t tokens, uint32_t output) {
    spill.engine.submit(request(id, std::vector<uint32_t>(tokens, static_cast<uint32_t>(id)), {.output = output}));
  };
  const auto mode = [&](uint64_t id) {
    for (const ActiveRequestSnapshot &active : spill.engine.snapshot().activeRequests)
      if (active.id == id)
        return std::optional<KvMode>(active.kvMode);
    return std::optional<KvMode>();
  };
  // The first request commits the whole quota, bounded to it; the second, refused its page, waits.
  submit(1, 33, 4000);
  spill.runUntil("the first request did not decode", [&] { return spill.events.outputs.contains(1); });
  submit(2, 8, 4000);
  spill.runUntil("the second request did not wait for the quota", [&] { return spill.waits().diskQuota == 1; });
  // Both led by the second, the third Resident and the fourth Spill.
  std::vector<uint64_t> tried;
  spill.model.beginObserver = [&] { tried.push_back(spill.model.lastBeginId); };
  submit(3, 12, 1);
  submit(4, 12, 4000);
  spill.run(5);
  const ResourceWaitSnapshot waits = spill.waits();
  require(mode(1) == KvMode::Spill && mode(2) == KvMode::Spill && std::ranges::find(tried, 3) != tried.end() &&
              std::ranges::find(tried, 4) == tried.end() && waits.diskQuota == 1 && waits.heldBehindRefusal == 1,
          "a start waiting for the quota held back a Resident start, or let a Spill start be tried");
  spill.runUntilIdle();
  const auto started = [&](uint64_t id) {
    return std::ranges::find(spill.events.startIds, id) - spill.events.startIds.begin();
  };
  require(spill.events.completedCount == 4 && spill.events.failedCount == 0 && started(3) < started(2) &&
              started(2) < started(4) && spill.committedSlots() == 0,
          "the starts did not run in the order the quota wait allows");
}

// While a higher priority keeps it waiting, it holds back only the starts it leads that compete for the quota.
TEST(ADeclinedQuotaRefusalKeepsItsScope) {
  // As in AQuotaWaitHoldsBackOnlyStartsCompetingForIt: the first request commits the whole quota and the second waits
  // for it.
  Spilling spill(10, false, 0, KvCache::pageTokens, {4}, {}, {.limitBytes = 20 * 100});
  const auto submit = [&](uint64_t id, uint32_t tokens, uint32_t output,
                          RequestPriority priority = RequestPriority::Normal) {
    spill.engine.submit(request(id, std::vector<uint32_t>(tokens, static_cast<uint32_t>(id)),
                                {.output = output, .priority = priority}));
  };
  submit(1, 33, 4000);
  spill.runUntil("the first request did not decode", [&] { return spill.events.outputs.contains(1); });
  submit(2, 8, 4000);
  spill.runUntil("the second request did not wait for the quota", [&] { return spill.waits().diskQuota == 1; });
  // A higher priority runs; the second, the third (Resident) and the fourth (Spill) wait for scheduling.
  submit(5, 12, 400, RequestPriority::Foreground);
  spill.runUntil("the higher priority did not decode", [&] { return spill.events.outputs.contains(5); });
  submit(3, 12, 1);
  submit(4, 12, 4000);
  spill.run(2);
  // The higher priority and the first end in the same pass: the second's retry gets the quota.
  std::vector<uint64_t> tried;
  spill.model.beginObserver = [&] { tried.push_back(spill.model.lastBeginId); };
  spill.engine.cancel(5, 0.0);
  spill.engine.cancel(1, 0.0);
  spill.runUntil("nothing started once the higher priority ended", [&] { return !tried.empty(); });
  require(tried == std::vector<uint64_t>{2, 3} && spill.events.failedCount == 0,
          "a declined quota refusal held back a Resident start, or let a Spill start be tried");
}

// The limit of 5 s lies inside the 10 s after which the quota's holder is promoted (Scheduler::promoteStarved).
TEST(AResidentStartDoesNotHoldAQuotaWaitOpen) {
  // As in AQuotaWaitHoldsBackOnlyStartsCompetingForIt: the first request commits the whole quota and the second waits
  // for it.
  constexpr double kLimit = 5'000.0;
  Spilling spill(10, false, 0, KvCache::pageTokens, {4}, {}, {.limitBytes = 20 * 100}, false, {}, kLimit);
  const auto submit = [&](uint64_t id, uint32_t tokens, uint32_t output, RequestPriority priority) {
    spill.engine.submit(request(id, std::vector<uint32_t>(tokens, static_cast<uint32_t>(id)),
                                {.output = output, .deadline = 1e9, .priority = priority}));
  };
  // A second apart: the second's backoff is over at every pass, so its retries are refused beside the others.
  const auto run = [&](const char *message, const std::function<bool()> &done) {
    for (uint32_t step = 0; step < 1000 && !done(); ++step) {
      static_cast<void>(spill.engine.tick(spill.now += 1000));
      spill.tier.complete();
    }
    require(done(), message);
  };
  // The quota's holder runs below the others' priority: it does not run while they do.
  submit(1, 33, 4000, RequestPriority::Normal);
  run("the first request did not decode", [&] { return spill.events.outputs.contains(1); });
  submit(2, 8, 4000, RequestPriority::Foreground);
  run("the second request did not wait for the quota", [&] { return spill.waits().diskQuota == 1; });
  // A shorter Resident prompt leads the waiting one and starts beside it; it decodes for twice the wait's limit.
  submit(3, 1, KvCache::pageTokens - 1, RequestPriority::Foreground);
  run("the Resident start did not decode", [&] { return spill.events.outputs.contains(3); });
  const double startedAt = spill.now;
  const size_t held = spill.events.outputs.at(1).size();
  run("neither the wait nor the Resident start ended",
      [&] { return spill.events.failedCount != 0 || spill.events.usage.contains(3); });
  require(spill.events.failures == std::vector<std::string>{"resource_timeout"} &&
              spill.events.failureDetails.back().first.find("SSD cache's room for active KV") != std::string::npos &&
              spill.events.failureDetails.back().second,
          "a wait for the quota outlived its limit while a Resident start admitted beside it worked");
  require(spill.now <= startedAt + kLimit && !spill.events.usage.contains(3) &&
              spill.events.outputs.at(1).size() == held,
          "the wait did not expire at its limit, or the quota's holder ran meanwhile");
  spill.cancel({1, 3});
  require(spill.committedSlots() == 0, "the quota was not returned");
}

// The quota counts the copies of a restored chain as active KV, whoever holds them.
TEST(ALaneHoldingCopiesHoldsAQuotaWaitOpen) {
  Spilling spill(12, false, 2'000, 0, {4}, {}, {.limitBytes = 2'000});
  const auto mode = [&](uint64_t id) {
    for (const ActiveRequestSnapshot &active : spill.engine.snapshot().activeRequests)
      if (active.id == id)
        return std::optional<KvMode>(active.kvMode);
    return std::optional<KvMode>();
  };
  // The first request spills its 10 pages, whose copies stay cached.
  spill.serve(Spilling::prompt(1, 1, 10, 4'096));
  // The Resident one leads and holds 10 of the 12 slots of active KV, so the Spill start is refused the quota.
  EngineRequest spilling = Spilling::prompt(2, 2, 4, {.output = 4'000, .deadline = 1e9});
  EngineRequest resident = Spilling::prompt(3, 1, 10, {.output = 60, .deadline = 1e9});
  spill.engine.submit(std::move(spilling));
  spill.engine.submit(std::move(resident));
  const double submittedAt = spill.now;
  std::optional<double> residentEnded;
  bool waited = false;
  for (uint32_t step = 0; step < 1000 && !spill.events.outputs.contains(2) && !spill.events.failedCount; ++step) {
    static_cast<void>(spill.engine.tick(spill.now += 1000));
    spill.tier.complete();
    // Each lane counts the copies it holds as they land and leave.
    spill.cache.checkInvariants();
    if (mode(3) && spill.waits().diskQuota == 1) {
      waited = true;
      require(mode(3) == KvMode::Resident && spill.cache.spillSnapshot().heldBytes >= 1'000,
              "the Spill start did not wait beside a Resident lane holding its chain's copies");
    }
    if (!residentEnded && spill.events.usage.contains(3))
      residentEnded = spill.now;
  }
  require(waited && spill.events.failedCount == 0 && spill.events.outputs.contains(2) && residentEnded &&
              *residentEnded > submittedAt + kResourceWaitTimeoutMilliseconds,
          "a quota wait expired while a lane holding copies of active KV worked");
  require(spill.events.startIds == std::vector<uint64_t>{1, 3, 2} && mode(2) == KvMode::Spill,
          "the Spill start did not run once the lane holding the copies ended");
  spill.cancel({2});
  require(spill.committedSlots() == 0, "the quota was not returned");
}

// It would take the quota those copies count as; one whose chain has no copies starts beside the refusal.
TEST(AQuotaRefusalHoldsBackAStartRestoringUnheldCopies) {
  // Active KV may take 12 of the 48 slots: cached copies keep the rest.
  Spilling spill(48, false, 2'000, 0, {4}, {}, {.limitBytes = 2'000});
  spill.budget->setActiveLimitBytes(12 * 100);
  // Only Spill requests write copies: a Resident turn's chain stays without.
  spill.tier.writeLimits[static_cast<size_t>(WriteClass::Persist)] = 0;
  spill.tier.writeLimits[static_cast<size_t>(WriteClass::Reclaim)] = 0;
  const auto continued = [](std::vector<uint32_t> tokens, uint32_t token) {
    tokens.insert(tokens.end(), KvCache::pageTokens, token);
    return tokens;
  };
  const auto started = [&](uint64_t id) {
    return std::ranges::find(spill.events.startIds, id) - spill.events.startIds.begin();
  };
  // A Spill turn leaves its chain cached with copies, a Resident one its chain without.
  const std::vector<uint32_t> spilled(10 * KvCache::pageTokens + 1, 1);
  const std::vector<uint32_t> resident(2 * KvCache::pageTokens + 1, 6);
  submit(spill, 1, spilled, 4'096);
  spill.runUntilIdle();
  submit(spill, 6, resident, 1);
  spill.runUntilIdle();
  require(spill.cache.probe(spilled, {}).cachedTokens() >= 10 * KvCache::pageTokens &&
              spill.cache.probe(resident, {}).cachedTokens() && spill.cache.spillSnapshot().heldBytes == 0,
          "the turns' chains were not cached");
  // A Spill lane commits the whole quota; a Spill start of one token waits for it, and leads every later start.
  submit(spill, 4, std::vector<uint32_t>(KvCache::pageTokens + 1, 4), 4'000);
  spill.runUntil("the Spill lane did not decode", [&] { return spill.events.outputs.contains(4); });
  submit(spill, 2, {2}, 700);
  spill.runUntil("the Spill start did not wait for the quota", [&] { return spill.waits().diskQuota == 1; });
  // Two Resident starts continue the turns' chains: the first would hold the cached copies of its chain as active KV.
  submit(spill, 3, continued(spilled, 3), 1);
  submit(spill, 5, continued(resident, 5), 1);
  for (int step = 0; step < 5; ++step) {
    static_cast<void>(spill.engine.tick(spill.now++));
    spill.tier.complete();
    spill.cache.checkInvariants();
  }
  const ResourceWaitSnapshot waits = spill.waits();
  require(started(5) < started(2) && started(3) == std::ssize(spill.events.startIds) && waits.diskQuota == 1 &&
              waits.heldBehindRefusal == 1,
          "a quota refusal did not hold back the start restoring unheld copies alone");
  // The quota grows: the Spill start starts, then the one it held back.
  spill.budget->setActiveLimitBytes(48 * 100);
  spill.runUntil("the start held back did not start", [&] { return started(3) < std::ssize(spill.events.startIds); });
  spill.cache.checkInvariants();
  require(started(2) < started(3) && spill.events.failedCount == 0,
          "the start held back did not start after the Spill start");
  spill.cancel({4, 2});
  require(spill.events.failedCount == 0 && spill.committedSlots() == 0, "the quota was not returned");
}

// The quota counts a held copy once, however many lanes hold its block.
TEST(AStartRestoringHeldCopiesStartsBesideAQuotaRefusal) {
  Spilling spill(12, false, 2'000, 0, {4}, {}, {.limitBytes = 2'000});
  const auto started = [&](uint64_t id) {
    return std::ranges::find(spill.events.startIds, id) != spill.events.startIds.end();
  };
  // A Spill turn leaves its chain cached with copies; a Resident lane holds 10 of active KV's 12 slots on it.
  const std::vector<uint32_t> spilled(10 * KvCache::pageTokens + 1, 1);
  submit(spill, 1, spilled, 4'096);
  spill.runUntilIdle();
  submit(spill, 3, spilled, 300);
  spill.runUntil("the Resident lane did not decode", [&] { return spill.events.outputs.contains(3); });
  require(spill.cache.spillSnapshot().heldBytes == 1'000, "the Resident lane did not hold its chain's copies");
  // A Spill start is refused the quota and leads every later start.
  submit(spill, 2, std::vector<uint32_t>(4 * KvCache::pageTokens + 1, 2), 4'000);
  spill.runUntil("the Spill start did not wait for the quota", [&] { return spill.waits().diskQuota == 1; });
  // A Resident start restores the same chain, and more of its own.
  std::vector<uint32_t> continued = spilled;
  continued.insert(continued.end(), 5 * KvCache::pageTokens, 4);
  submit(spill, 4, std::move(continued), 1);
  for (int step = 0; step < 5 && !started(4); ++step) {
    static_cast<void>(spill.engine.tick(spill.now++));
    spill.tier.complete();
    spill.cache.checkInvariants();
  }
  const ResourceWaitSnapshot waits = spill.waits();
  require(started(4) && !started(2) && waits.diskQuota == 1 && !waits.heldBehindRefusal &&
              spill.cache.spillSnapshot().heldBytes == 1'000,
          "a quota refusal held back a start whose chain's copies lanes hold already");
  spill.cancel({2, 3});
  require(spill.events.failedCount == 0 && spill.committedSlots() == 0, "the quota was not returned");
}

// It starts only with room for them and its commitment, its output bounded to that, and revokes no commitment.
TEST(ASpillStartCountsTheCopiesItRestores) {
  // Active KV may take 12 of the 48 slots: cached copies keep the rest.
  Spilling spill(48, false, 2'000, 0, {4}, {}, {.limitBytes = 2'000});
  spill.budget->setActiveLimitBytes(12 * 100);
  // A Spill turn leaves its chain cached with 10 copies or more, which no request holds.
  const std::vector<uint32_t> spilled(10 * KvCache::pageTokens + 1, 1);
  submit(spill, 1, spilled, 4'096);
  spill.runUntilIdle();
  require(spill.cache.probe(spilled, {}).cachedTokens() >= 10 * KvCache::pageTokens &&
              spill.cache.spillSnapshot().heldBytes == 0,
          "the turn's chain was not cached");
  // A Spill start continues it: its 10 copies and its commitment share the 12 slots.
  std::vector<uint32_t> continued = spilled;
  continued.insert(continued.end(), KvCache::pageTokens, 2);
  submit(spill, 2, std::move(continued), 4'000);
  spill.runUntil("the Spill start did not end", [&] {
    const KvSpillSnapshot snapshot = spill.cache.spillSnapshot();
    require(snapshot.heldBytes + snapshot.committedBytes <= snapshot.activeLimitBytes && !snapshot.revokedCommitments,
            "active KV passed its limit as the Spill start held the copies it restored");
    return idle(spill.engine);
  });
  require(spill.events.failedCount == 0 && spill.events.completedCount == 2 && spill.events.outputs.contains(2) &&
              spill.committedSlots() == 0,
          "the Spill start did not run within the quota");
}

// The cache may take the chain that a backing-off start's probe found.
TEST(AQuotaRefusalReadsOnlyTheChainAStartKeeps) {
  Spilling spill(10, false, 0, KvCache::pageTokens, {4}, {}, {.limitBytes = 20 * 100});
  // No cached copy is written: a cached chain stays without copies.
  spill.tier.writeLimits[static_cast<size_t>(WriteClass::Persist)] = 0;
  spill.tier.writeLimits[static_cast<size_t>(WriteClass::Reclaim)] = 0;
  const std::vector<uint32_t> turn(KvCache::pageTokens + 1, 50);
  // An earlier turn ends; its chain stays cached.
  submit(spill, 5, turn, 1);
  spill.runUntil("the earlier turn did not end", [&] { return spill.events.usage.contains(5); });
  require(spill.cache.probe(turn, {}).cachedTokens() != 0, "the earlier turn's chain was not cached");
  // The first request commits the whole quota; the second waits for it.
  submit(spill, 1, std::vector<uint32_t>(KvCache::pageTokens + 1, 1), 4'000);
  spill.runUntil("the first request did not decode", [&] { return spill.events.outputs.contains(1); });
  submit(spill, 2, {2}, 4'000);
  spill.runUntil("the second request did not wait for the quota", [&] { return spill.waits().diskQuota == 1; });
  // The earlier turn sent again: the host refuses its start memory.
  spill.model.beginAllocationFailure = metal::AllocationFailure::HostPressure;
  spill.model.beginGrowthBlocked = [&] { return spill.model.lastBeginId == 3; };
  submit(spill, 3, turn, 1);
  spill.runUntil("the resend was not refused memory", [&] { return spill.waits().memory == 1; });
  // Reclaims take the chain its probe found.
  for (int step = 0; step < 40 && spill.cache.lookup(turn, {}).kvBoundary; ++step) {
    static_cast<void>(test::evictStep(spill.cache));
    static_cast<void>(test::stateStep(spill.cache));
  }
  require(!spill.cache.lookup(turn, {}).kvBoundary, "the chain was not taken");
  for (int step = 0; step < 5; ++step)
    static_cast<void>(spill.engine.tick(spill.now++));
  const ResourceWaitSnapshot waits = spill.waits();
  require(waits.memory == 1 && waits.diskQuota == 1 && spill.events.failedCount == 0,
          "the starts did not wait on beside a chain the cache took");
  spill.model.beginGrowthBlocked = {};
  spill.cancel({1, 2, 3});
  require(spill.committedSlots() == 0, "the quota was not returned");
}

// The host's pass at critical pressure takes the chain that its probe found, and Engine::residentRoom follows that
// chain up from the state: a block the cache no longer has must not throw out of the tick.
TEST(APlacementCountsOnlyTheChainAStartKeeps) {
  Spilling spill(64, false, 0, 64 * KvCache::pageTokens);
  const std::vector<uint32_t> turn(16 * KvCache::pageTokens + 1, 50);
  // An earlier turn ends; its chain stays cached.
  submit(spill, 5, turn, 1);
  spill.runUntil("the earlier turn did not end", [&] { return spill.events.usage.contains(5); });
  require(spill.cache.probe(turn, {}).cachedTokens() != 0, "the earlier turn's chain was not cached");
  // The earlier turn sent again: the host refuses its start memory.
  spill.model.beginAllocationFailure = metal::AllocationFailure::HostPressure;
  spill.model.beginGrowthBlocked = [&] { return spill.model.lastBeginId == 3; };
  submit(spill, 3, turn, 1);
  spill.runUntil("the resend was not refused memory", [&] { return spill.waits().memory == 1; });
  // It first brings the probe up to date (Engine::collectLandings), then takes the state and the blocks, leaf first.
  spill.host.setPressure(MemoryPressure::Critical);
  spill.engine.collectLandings(spill.now);
  static_cast<void>(spill.host.governor.controlPass(spill.now));
  require(!spill.cache.lookup(turn, {}).kvBoundary, "the host's pass did not take the chain");
  spill.host.leaveRoom(0);
  for (int step = 0; step < 5; ++step)
    static_cast<void>(spill.engine.tick(spill.now++));
  require(spill.waits().memory == 1 && spill.events.failedCount == 0,
          "the start did not wait on beside a chain the cache took");
  // Memory back, it starts without the chain and completes.
  spill.host.leaveRoom(std::nullopt);
  spill.host.setPressure(MemoryPressure::Normal);
  spill.model.beginGrowthBlocked = {};
  spill.runUntilIdle();
  require(spill.events.completedCount == 2 && spill.events.failedCount == 0,
          "the start did not complete once memory came back");
}

// With the next lane's pooled buffers counted; where memory does not hold it, it is refused at its start.
TEST(AStartThatCannotSpillStartsResidentWhereMemoryHoldsIt) {
  for (const bool closed : {true, false})
    for (const bool buffers : {true, false}) {
      Spilling spill(8, false, 0, 50 * KvCache::pageTokens, {4}, {}, {.limitBytes = Spilling::kGovernedLimitBytes},
                     true);
      spill.tier.writableFile = !closed;
      // The room holds 20 pages, so placement spills; the resident context is 50, the next lane's pooled buffers 60.
      if (buffers)
        poolTheNextLanesBuffers(spill, 60 * 100);
      spill.limit(spill.held() + 20 * 100);
      // 40 pages of prompt and 64 tokens of output project 43 pages; the 8 slots of the quota cannot hold them.
      spill.serve(Spilling::prompt(1, 1, 40, 64));
      const SpillRequestsSnapshot counts = spill.counts();
      const std::string when = std::string(closed ? " while the tier took no writes" : " for a short quota");
      if (buffers)
        require(spill.events.completedCount == 1 && spill.events.usage.at(1).second == 64 && counts.resident == 1 &&
                    counts.spill == 0 && counts.refusedClosed == 0 && counts.refusedQuota == 0 &&
                    spill.model.pooledLaneBytes == 0,
                "a start the next lane's buffers hold was refused, or did not take them," + when);
      else
        require(spill.events.failures == std::vector<std::string>{closed ? "capacity_exhausted" : "kv_disk_quota"} &&
                    (closed ? counts.refusedClosed : counts.refusedQuota) == 1 && spill.model.prefillChunks[1] == 0,
                "a start memory did not hold started" + when);
    }
}

// Placed in memory it would be refused at its start. A second one waits for the quota; with the tier closed it is
// refused before it begins, and without its image the KV alone places it.
TEST(AnImageThatCannotFitBesideItsKvSpills) {
  // The plan's lone request holds the KV of 1,000 tokens beside the images' 600 KiB, 3,200 beside nothing.
  const auto beside = [](uint64_t bytes) { return bytes ? uint64_t{1'000} : uint64_t{3'200}; };
  // A prompt of 40 pages and a token, its 8 tokens of output projecting 41 pages, which memory holds.
  const auto prompt = [](uint64_t id, bool image) {
    EngineRequest value = Spilling::prompt(id, static_cast<uint32_t>(id), 40, 8);
    return image ? withImage(std::move(value), {0, 16, 8, 8, id, id}) : value;
  };
  for (const bool closed : {false, true})
    for (const bool always : {false, true}) {
      // Memory holds 200 pages, the resident context 100, and the quota 60: one start's 40, not two.
      Spilling spill(60, always, 100 * 100, 0, {4}, {}, {.limitBytes = 200 * 100}, false, {},
                     kResourceWaitTimeoutMilliseconds, beside);
      spill.tier.writableFile = !closed;
      spill.model.imageBytes = 600 * 1024;
      const std::string when =
          std::string(always ? " under --kv-spill always" : "") + (closed ? " while the tier took no writes" : "");
      spill.engine.submit(prompt(1, true));
      if (!closed) {
        spill.engine.submit(prompt(3, true));
        spill.runUntil("an image start short of the quota did not wait for it",
                       [&] { return spill.waits().diskQuota == 1; });
      }
      spill.runUntilIdle();
      if (closed)
        require(spill.events.failures == std::vector<std::string>{"capacity_exhausted"} &&
                    spill.events.capacities.front() == CapacityShortfall{CapacityLimit::ImageMemory, 999} &&
                    !spill.model.requests.contains(1),
                "an image start in memory whose images do not fit beside its KV was not refused before it began" +
                    when + failureDetail(spill.events));
      else
        require(spill.events.completedCount == 2 && spill.events.failures.empty() && spill.counts().spill == 2,
                "image starts whose images do not fit beside their KV in memory did not spill and complete" + when +
                    failureDetail(spill.events));
      spill.serve(prompt(2, false));
      const SpillRequestsSnapshot counts = spill.counts();
      require(spill.events.usage.contains(2) && counts.resident == (always && !closed ? 0 : 1),
              "the prompt without its image did not start as its KV alone places it" + when);
    }
}

// A Spill start the write budget cannot cover is refused with a Retry-After of when it will.
TEST(WriteBudgetRefusalSaysWhenToRetry) {
  // Every start spills, and none fits in memory alone.
  Spilling spill(64, true, 100'000, KvCache::pageTokens);
  // 1,600 bytes a day, 400 at once: four slots.
  spill.budget->setWriteBudget(1'600);
  // The first request commits the eight pages of its projection and writes none of them.
  spill.allowSpillWrites(false);
  spill.decode(Spilling::prompt(1, 1, 2, 191));
  require(spill.committedSlots() == 8, "the first request did not commit its projection");
  // The budget covers the 800 bytes committed once it refilled 400 more, a quarter of a day's: in 6 hours.
  spill.engine.submit(Spilling::prompt(2, 2, 1, 31));
  spill.runUntil("the second request was not refused", [&] { return spill.events.failedCount == 1; });
  require(spill.events.failures == std::vector<std::string>{"kv_write_budget"} &&
              spill.events.failureDetails.front().second && spill.events.retryAfters == std::vector<uint32_t>{21'600} &&
              spill.counts().refusedWriteBudget == 1,
          "the write budget's refusal did not say when a retry may succeed");
  spill.cancel({1});
  require(spill.committedSlots() == 0, "the first request kept its commitment");
}

// A Spill prompt whose history holds Index pages runs as prefill groups; a Resident one as chunks.
TEST(PrefillGroupsFollowIndexPages) {
  for (const bool spills : {false, true}) {
    Spilling spill(256, spills, 100'000, 0, {4}, test::commandShape(4 * model::ExecutionLimits::prefillTokenBudget));
    spill.model.time(test::heavyHistoryTarget());
    // 128 pages and a token: three chunks, or fewer commands with groups.
    spill.serve(Spilling::prompt(1, 1, 128, 1));
    require(spill.events.completedCount == 1 &&
                (spills ? spill.model.prefillChunks.at(1) < 3u : spill.model.prefillChunks.at(1) == 3u),
            spills ? "a Spill request's prompt did not run as prefill groups"
                   : "a Resident request's prompt ran as a prefill group");
  }
}

// The Resident lane shares the Spill request's prefix but no state on it, so the blocks its first chunk computes take
// that request's Index pages (KvCache::insert), and the rest of its prompt runs as prefill groups.
void startResidentBesideSpilledPrefix(Spilling &spill, uint32_t output) {
  spill.model.time(test::heavyHistoryTarget());
  // Eight pages, four more of its own and a token: its pages but its dense and window pages spill.
  std::vector<uint32_t> prompt(8 * KvCache::pageTokens, 1);
  prompt.resize(prompt.size() + 4 * KvCache::pageTokens + 1, 9);
  spill.engine.submit(request(1, prompt, {.output = 4'096}));
  spill.runUntil("the Spill request's pages did not spill",
                 [&] { return spill.cache.spillSnapshot().spilledPages == 10 && !spill.engine.commandInFlight(); });
  // The spilled eight pages, then 120 and a token: three chunks. It starts Resident as the SSD cache takes no writes.
  prompt.resize(8 * KvCache::pageTokens);
  prompt.resize(prompt.size() + 120 * KvCache::pageTokens + 1, 2);
  EngineRequest continuing = request(2, std::move(prompt), {.output = output});
  spill.tier.writableFile = false;
  spill.engine.submit(std::move(continuing));
  spill.runUntil("the Resident request did not start", [&] { return spill.events.startIds.size() == 2; });
  spill.tier.writableFile = true;
}

TEST(ALaneThatTakesSpilledBlocksAsItPrefillsRunsPrefillGroups) {
  Spilling spill(1024, true, 100'000, 0, {4}, test::commandShape(4 * model::ExecutionLimits::prefillTokenBudget));
  startResidentBesideSpilledPrefix(spill, 1);
  spill.runUntil("the Resident request did not run", [&] { return spill.events.usage.contains(2); });
  const SpillRequestsSnapshot counts = spill.counts();
  // The two chunks left run as one group.
  require(counts.resident == 1 && counts.spill == 1 && spill.events.starts.back() == 0 &&
              spill.model.prefillChunks.at(2) == 2,
          "a Resident lane that took spilled blocks as it prefilled ran the rest a chunk a command");
  spill.cancel({1});
}

// Where the reads of the shared Index pages, a prefill's or a decode's, cost more than the Full pages they save.
TEST(AResidentWriterKeepsItsPagesBesideASpilledPrefix) {
  for (const bool decode : {false, true}) {
    Spilling spill(1024, true, 100'000, 0, {4}, test::commandShape(4 * model::ExecutionLimits::prefillTokenBudget));
    (decode ? spill.model.spilledReadFloorBytes : spill.model.stagingPageBytes) = 8 * spill.pool.bytesPerPage();
    startResidentBesideSpilledPrefix(spill, 2);
    spill.runUntil("the Resident request completed no chunk",
                   [&] { return spill.model.prefillChunks[2] && !spill.engine.commandInFlight(); });
    require(spill.cache.holdsIndexPages(1) && !spill.cache.holdsIndexPages(2),
            "sharing a spilled prefix made the Resident writer take on history reads");
    // The last prompt command needs no staging, so its lane then shares the seven Index pages beside the dense one.
    spill.runUntil("the Resident request did not run", [&] { return spill.events.usage.contains(2); });
    require(spill.events.deduplicatedTokens.at(2) == (decode ? 1 : 8) * KvCache::pageTokens,
            "the Resident request did not count the tokens of the pages it shares");
    spill.cancel({1});
  }
}

// Full extents a spill empties are released but for a runway while a prompt grows or the host holds growth back.
TEST(SpilledFullExtentsLeaveOnceNoPromptGrows) {
  for (const bool paused : {false, true}) {
    Spilling spill(1024);
    const auto emptyFullExtents = [&] {
      const KvPoolSnapshot pool = spill.pool.snapshot();
      return (pool.reclaimableBytes - pool.index.reclaimableBytes) /
             (uint64_t{spill.pool.extentPages()} * spill.pool.bytesPerPage());
    };
    // 70 pages and a token: prefill commands after the first's pages spilled, then 64 tokens of output.
    spill.host.pause(paused);
    spill.engine.submit(Spilling::prompt(1, 1, 70, 64));
    uint64_t prompting = 0;
    spill.runUntil("the request did not decode", [&] {
      if (spill.events.outputs.contains(1))
        return true;
      prompting = std::max(prompting, emptyFullExtents());
      return false;
    });
    // All its pages but the dense history and the window: 68.
    spill.runUntil("the prompt's pages did not spill", [&] { return spill.cache.spillSnapshot().spilledPages >= 68; });
    require(spill.model.prefillChunks.at(1) >= 2 && prompting <= 1 && emptyFullExtents() == (paused ? 1u : 0u),
            paused ? "the Full extents spills emptied did not keep the runway while the host held growth back"
                   : "the Full extents spills emptied stayed, or the runway went while the prompt grew");
    spill.host.pause(false);
    spill.runUntilIdle();
  }
}

// Under the host's pause landed pages still move to Index pages, so a prompt that fits only spilled completes.
TEST(SpillMovesThroughTheHostPause) {
  Spilling spill(Spilling::Governed{}, 1024);
  // The governor's host refuses growth unless a request in service needs it, then the engine's limit: 90 Full pages.
  spill.limit(90 * 100);
  spill.host.pause(true);
  // As Full pages, the prompt's 121 outgrow the limit.
  spill.serve(Spilling::prompt(1, 1, 120, 8));
  require(spill.events.failedCount == 0 && spill.events.completedCount == 1 && spill.events.usage.at(1).second == 8,
          "a Spill prompt kept its landed pages Full under the host's pause until the engine's limit");
}

// A governed Spill lane in Flash-Next's proportions that decodes with its kPages pages past the dense history and the
// window, three extents of them, not yet copied: their copies land once a test allows spill writes.
struct LandingLane {
  static constexpr uint32_t kPages = 3 * 256;
  LandingLane() {
    spill.allowSpillWrites(false);
    spill.decode(Spilling::prompt(1, 1, kPages + 2, 4'096));
  }
  [[nodiscard]] uint64_t fullBytes() const {
    const KvPoolSnapshot pool = spill.pool.snapshot();
    return pool.allocatedBytes - pool.index.allocatedBytes;
  }
  Spilling spill{4'096, true, 100'000, 0, Spilling::Extent{256}, {}, {}, true, FlashNextLanes::kPages};
};

// Past the limit too: the extents each runway's moves empty pay for the next Index extent (MemoryGovernor::Scope).
TEST(LandedPagesSpillAtCriticalPressure) {
  for (const bool overLimit : {false, true}) {
    LandingLane lane;
    Spilling &spill = lane.spill;
    const uint64_t full = lane.fullBytes();
    // Over the limit by all the lane's Full extents hold, the charge stays over it once three are released.
    if (overLimit) {
      const uint64_t limit = test::GovernorLimits{}.limitBytes;
      spill.host.memory.holdUntracked(limit - std::min(limit, spill.host.memory.total()) + full);
    }
    spill.host.setPressure(MemoryPressure::Critical);
    spill.allowSpillWrites(true);
    const std::string where = overLimit ? ", the charge over the engine's limit" : "";
    const std::string stayed =
        "under critical pressure the landed pages stayed Full once the Index runway was used" + where;
    spill.runUntil(stayed.c_str(), [&] { return spill.cache.spillSnapshot().spilledPages >= LandingLane::kPages; });
    require(
        lane.fullBytes() + LandingLane::kPages * FlashNextLanes::kPages.fullBytes <= full &&
            spill.pool.freePageCount(kv::PageForm::Index) >= spill.pool.extentPages() &&
            spill.events.failures.empty() && spill.engine.snapshot().resourceSuspensions == 0,
        "the moves kept the Full extents they emptied or left the Index runway short, or the lane failed or yielded" +
            where);
  }
}

// A refill the driver denies keeps what the moves released: the allocation's next attempt, once the ledger has freed
// what costs nothing, pays for it with those bytes under critical pressure, and the moves go on past the runway.
TEST(ADriverDeniedRefillKeepsWhatTheMovesReleased) {
  LandingLane lane;
  Spilling &spill = lane.spill;
  // The next lane's pooled buffers, taken at once under critical pressure: the denied refill tries again.
  poolTheNextLanesBuffers(spill, 64ULL << 20);
  // The driver denies the first refill of an Index runway the moves used up.
  bool denied = false;
  spill.storage.driverDenies = [&](kv::PageForm form) {
    return form == kv::PageForm::Index && !spill.pool.freePageCount(kv::PageForm::Index) &&
           !std::exchange(denied, true);
  };
  spill.host.setPressure(MemoryPressure::Critical);
  // Every copy lands at once, so the first moves use the whole runway.
  spill.tier.writeLimits[static_cast<size_t>(WriteClass::Spill)] = 1024;
  spill.runUntil("a refill the driver denied lost what the moves had released: the landed pages stayed Full",
                 [&] { return spill.cache.spillSnapshot().spilledPages >= LandingLane::kPages; });
  require(denied && spill.events.failures.empty() && spill.engine.snapshot().resourceSuspensions == 0,
          "the driver denied no refill, or the lane failed or yielded");
}

// Writes in flight hold a page in each, so nothing pays for a refill until they land.
TEST(MovesThatEmptyNoFullExtentWaitAtCriticalPressure) {
  LandingLane lane;
  Spilling &spill = lane.spill;
  // Past the dense history, the first page of the lane in each extent.
  std::set<uint32_t> held, extents;
  const std::span<const uint32_t> pages = spill.cache.pageTable(1).pages;
  for (size_t index = 1; index + 1 < pages.size(); ++index)
    if (extents.insert(pages[index] / spill.pool.extentPages()).second)
      held.insert(pages[index]);
  // Ticks on, landing every transfer but the writes of the held pages.
  const auto runUntil = [&](const char *message, const std::function<bool()> &done) {
    for (uint32_t step = 0; step < 2000 && !done(); ++step) {
      static_cast<void>(spill.engine.tick(spill.now++));
      size_t write = 0;
      for (const auto &transfer : spill.tier.transfers) {
        const bool heldWrite = transfer->write && held.contains(spill.tier.writes[write++].page);
        if (!transfer->finished && transfer->submitted && !heldWrite)
          transfer->ready = true;
      }
    }
    require(done(), message);
  };
  spill.host.setPressure(MemoryPressure::Critical);
  // Every write starts at once, the held pages' among them.
  spill.tier.writeLimits[static_cast<size_t>(WriteClass::Spill)] = 1024;
  runUntil("the landed pages did not take the Index runway",
           [&] { return spill.cache.spillSnapshot().spilledPages >= spill.pool.extentPages(); });
  // A hundred ticks on, the moves still wait.
  const double waited = spill.now + 100;
  runUntil("the engine stopped ticking", [&] { return spill.now >= waited; });
  require(spill.cache.spillSnapshot().spilledPages == spill.pool.extentPages() && extents.size() == 4,
          "the moves went past the Index runway with no Full extent emptied to pay for it: " +
              std::to_string(spill.cache.spillSnapshot().spilledPages) + " spilled, extents " +
              std::to_string(extents.size()));
  held.clear();
  runUntil("once the writes in flight landed, the landed pages stayed Full under critical pressure",
           [&] { return spill.cache.spillSnapshot().spilledPages >= LandingLane::kPages; });
  require(spill.events.failures.empty() && spill.engine.snapshot().resourceSuspensions == 0,
          "the lane failed or yielded while its moves waited");
}

// Only extents its moves release pay for the next Index one (Engine::landedExtents). Refused KV, it yields.
TEST(ASpillingPromptKeepsNoFullExtentAtCriticalPressure) {
  Spilling spill{4'096, true, 100'000, 0, Spilling::Extent{256}, {}, {}, true, FlashNextLanes::kPages};
  const uint64_t extent = uint64_t{spill.pool.extentPages()} * FlashNextLanes::kPages.fullBytes;
  const auto emptyFullExtents = [&] {
    const KvPoolSnapshot pool = spill.pool.snapshot();
    return (pool.reclaimableBytes - pool.index.reclaimableBytes) / extent;
  };
  // A 64K prompt prefills three extents with no copies.
  spill.allowSpillWrites(false);
  spill.engine.submit(Spilling::prompt(1, 1, 2'046, 8));
  spill.runUntil("the prompt did not prefill three extents", [&] {
    return spill.model.prefillChunks[1] && spill.cache.pageTable(1).pages.size() >= LandingLane::kPages;
  });
  spill.host.setPressure(MemoryPressure::Critical);
  // Until it yields, the empty Full extents its moves leave.
  uint64_t kept = 0;
  const auto yielded = [&] {
    if (spill.engine.snapshot().resourceSuspensions)
      return true;
    kept = std::max(kept, emptyFullExtents());
    return false;
  };
  // Its copies land at once, and then no more: its KV outgrows its Full pages, which critical pressure grows by none.
  spill.tier.writeLimits[static_cast<size_t>(WriteClass::Spill)] = 1024;
  spill.runUntil("the prompt's landed pages did not take the Index runway",
                 [&] { return yielded() || spill.cache.spillSnapshot().spilledPages > spill.pool.extentPages(); });
  const uint32_t moved = spill.cache.spillSnapshot().spilledPages;
  spill.allowSpillWrites(false);
  spill.runUntil("the prompt did not yield under critical pressure", yielded);
  spill.host.setPressure(MemoryPressure::Normal);
  spill.allowSpillWrites(true);
  spill.runUntilIdle();
  require(moved > spill.pool.extentPages() && kept == 0,
          "under critical pressure the prompt's landed pages stayed Full once the Index runway was used, or its moves "
          "kept a Full extent they emptied: " +
              std::to_string(moved) + " moved, " + std::to_string(kept) + " kept");
  require(spill.events.completedCount == 1 && spill.events.failures.empty(),
          "the prompt that yielded under critical pressure failed or did not complete");
}

// Each gives its memory back, and free pages let it resume. Refused again in its replay, the first waits in service,
// trying again at the wait's pace, and ends at its limit although the second resumes beside it and yields, which starts
// a drain each time. The second then ends so alone.
TEST(PromptsTheHostKeepsRefusingEndAtTheirWaitLimit) {
  constexpr double kLimit = 500.0;
  // A command's 64 pages leave 16 of an extent free, from which a resume takes one.
  constexpr Spilling::Pages kPages{.count = 819 * 80, .fullBytes = 423'936, .indexBytes = 24'576};
  Spilling spill{4'096, true, 100'000, 0, Spilling::Extent{80}, {}, {}, true, kPages, kLimit};
  spill.allowSpillWrites(false);
  // The second is shorter, so that it takes a lane beside the first.
  for (const auto &[id, pages] : {std::pair{1u, 2'046u}, {2u, 600u}}) {
    spill.engine.submit(Spilling::prompt(id, id, pages, 8));
    spill.runUntil("a prompt did not prefill", [&] { return spill.model.prefillChunks[id] != 0; });
  }
  spill.host.setPressure(MemoryPressure::Critical);
  double asleep = 0.0;
  for (; !idle(spill.engine) && spill.now < 5'000.0; ++spill.now)
    if (!spill.engine.tick(spill.now) && !spill.engine.commandInFlight())
      asleep = std::max(asleep, spill.engine.nextWakeupMilliseconds().value_or(1e9) - spill.now);
  const EngineSnapshot counts = spill.engine.snapshot();
  require(spill.events.failures == std::vector<std::string>(2, "resource_timeout") && counts.resourceReplayTokens &&
              spill.now <= 2 * kLimit + 100 && asleep <= kResourceRetryBackoffMilliseconds,
          "prompts that critical pressure kept from working did not replay, end at their wait limits one after the "
          "other, or try again in time: " +
              std::to_string(spill.events.failures.size()) + " ended by " + std::to_string(spill.now) + " ms, " +
              std::to_string(counts.resourceSuspensions) + " suspensions, " +
              std::to_string(counts.resourceReplayTokens) + " tokens replayed, asleep " + std::to_string(asleep));
}

// A suspended Spill request returns its commitment and commits again on resume; a short quota bounds the resumed
// output, and each attempt bounds it afresh.
TEST(SpillResumeCommitsAgain) {
  for (const bool roomLater : {false, true}) {
    Spilling spill(20);
    spill.allowSpillWrites(false);
    spill.decode(Spilling::prompt(1, 1, 2, {.output = 100, .priority = RequestPriority::Background}), 10);
    displaceLane(spill, Spilling::prompt(2, 2, 1, 1));
    require(spill.committedSlots() == 0, "the suspended request kept its commitment");
    // Its projection is 5 pages, none copied; 4 hold its history and a page of output, 63 tokens in all.
    spill.allowSpillWrites(true);
    spill.budget->setActiveLimitBytes(4 * 100);
    if (roomLater) {
      const uint32_t attempts = spill.model.resumeAttempts;
      spill.runUntil("the request did not try to resume", [&] { return spill.model.resumeAttempts > attempts; });
      require(spill.model.outputLimits.at(1) == 63, "the refused resume was not bounded");
      spill.budget->setActiveLimitBytes(20 * 100);
    }
    spill.model.resumeDenied = false;
    spill.runUntil("the request did not resume", [&] { return spill.model.resumptions == 1; });
    require(spill.committedSlots() == (roomLater ? 5 : 4),
            "the resumed request did not commit for what it still projects");
    spill.runUntilIdle();
    const uint32_t output = roomLater ? 100 : 63;
    require(spill.events.completedCount == 2 && spill.decoded(1, output) && spill.model.outputLimits.at(1) == output &&
                spill.committedSlots() == 0,
            roomLater ? "a bound of a resume that did not start outlived it"
                      : "the resumed request was not bounded to what the quota holds");
  }
}

// A request bounded at its start and bounded again on resume counts as one bounded request.
TEST(ABoundAtStartAndResumeCountsOnce) {
  // 2 pages of prompt and 200 tokens of output project 9 pages: 5 hold the prompt and 95 tokens.
  Spilling spill(20);
  spill.budget->setActiveLimitBytes(5 * 100);
  spill.allowSpillWrites(false);
  spill.decode(Spilling::prompt(1, 1, 2, {.output = 200, .priority = RequestPriority::Background}), 10);
  require(spill.model.outputLimits.at(1) == 95, "the start was not bounded");
  // Room for a Normal start, which is refused memory while the request is resident and so suspends it.
  spill.budget->setActiveLimitBytes(20 * 100);
  displaceLane(spill, Spilling::prompt(2, 2, 1, 1));
  spill.budget->setActiveLimitBytes(5 * 100);
  resumeLane(spill);
  const SpillRequestsSnapshot counts = spill.counts();
  require(spill.model.resumptions == 1 && spill.events.usage.at(1).second == 95 &&
              spill.model.outputLimits.at(1) == 95 && spill.events.boundedIds == std::vector<uint64_t>{1},
          "the resume was not bounded again");
  require(counts.bounded == 1 && counts.lengthEnds == 1 && counts.convertedBounded == 0,
          "a request bounded at its start and on resume was not counted once");
}

// A Spill request suspended before the tier closed resumes and completes: the closure refuses only new Spill starts.
TEST(SpillResumeOnAClosedTier) {
  Spilling spill(20);
  // Its prompt's second and third pages spill.
  spill.decode(Spilling::prompt(1, 1, 4, {.output = 100, .priority = RequestPriority::Background}), 10);
  displaceLane(spill, Spilling::prompt(2, 2, 1, 1));
  require(spill.cache.spillSnapshot().spilledPages != 0, "the request was not suspended with spilled pages");
  spill.tier.writableFile = false;
  resumeLane(spill);
  require(spill.events.failedCount == 0 && spill.events.completedCount == 2 && spill.model.resumptions == 1 &&
              spill.events.usage.at(1).second == 100 && spill.committedSlots() == 0,
          "a Spill request suspended before the tier closed did not resume");
}

// A resume's quota bound leaves output past its anchor: none left ends it at its length, one page bounds it there.
TEST(SpillResumeBoundLeavesOutputPastItsAnchor) {
  for (const uint32_t slots : {3U, 4U}) {
    Spilling spill(20);
    spill.allowSpillWrites(false);
    spill.engine.submit(Spilling::prompt(1, 1, 2, {.output = 100, .priority = RequestPriority::Background}));
    // 65 tokens of prompt and 30 of output end a token short of the third page, which the anchor ends.
    spill.runUntil("the request did not decode", [&] { return spill.events.outputs[1].size() == 30; });
    displaceLane(spill, Spilling::prompt(2, 2, 1, 1));
    spill.budget->setActiveLimitBytes(uint64_t{slots} * 100);
    resumeLane(spill);
    const bool ends = slots == 3;
    require(spill.model.suspensions == 1 && spill.model.resumptions == (ends ? 0u : 1u) &&
                spill.events.completedCount == 2 && spill.decoded(1, (ends ? 30u : 63u)) &&
                spill.events.boundedIds == std::vector<uint64_t>{1} && spill.counts().lengthEnds == 1 &&
                spill.committedSlots() == 0,
            ends ? "a resume whose quota held no output past its anchor did not end at its length"
                 : "a resume was not bounded to the output past its anchor that the quota holds");
  }
}

// Suspended in its prompt a Spill request holds no anchor: its prompt's pages bound it to one token.
TEST(SpillResumeInItsPromptHoldsNoAnchor) {
  Spilling spill(20, true, 100'000, 0, {4}, test::commandShape(KvCache::pageTokens));
  spill.allowSpillWrites(false);
  // 95 tokens of prompt end a token short of the third page, and each prefill command takes a page of them.
  spill.engine.submit(request(1, std::vector<uint32_t>(3 * KvCache::pageTokens - 1, 1),
                              {.output = 100, .priority = RequestPriority::Background}));
  spill.runUntil("the prompt did not start", [&] { return spill.model.prefillChunks[1] == 1; });
  displaceLane(spill, Spilling::prompt(2, 2, 1, 1));
  require(spill.engine.snapshot().activeRequests.front().promptProcessed < 3 * KvCache::pageTokens - 1,
          "the request was not suspended in its prompt");
  spill.budget->setActiveLimitBytes(3 * 100);
  resumeLane(spill);
  require(spill.model.resumptions == 1 && spill.model.outputLimits.at(1) == 1 && spill.events.completedCount == 2 &&
              spill.decoded(1, 1) && spill.events.boundedIds == std::vector<uint64_t>{1} && spill.committedSlots() == 0,
          "a resume in its prompt was not bounded to the token its prompt's pages leave");
}

// Ending at its length would answer with nothing, which the server takes for a broken engine.
TEST(ASpillResumeWithNoOutputIsRefusedOutOfQuota) {
  for (const bool score : {false, true}) {
    Spilling spill(20, true, 100'000, 0, {4}, test::commandShape(KvCache::pageTokens));
    spill.allowSpillWrites(false);
    // Three pages of prompt, and each prefill command takes a page of them.
    EngineRequest background =
        request(1, std::vector<uint32_t>(3 * KvCache::pageTokens - 1, 1), {.output = score ? 0U : 100U});
    if (score)
      background.scoreTokens = {1, 2};
    background.priority = RequestPriority::Background;
    spill.engine.submit(std::move(background));
    spill.runUntil("the prompt did not start", [&] { return spill.model.prefillChunks[1] == 1; });
    displaceLane(spill, Spilling::prompt(2, 2, 1, 1));
    spill.budget->setActiveLimitBytes(100);
    resumeLane(spill);
    require(spill.model.resumptions == 0 && spill.events.completedCount == 1 &&
                spill.events.failures == std::vector<std::string>{"kv_disk_quota"} && spill.counts().lengthEnds == 0 &&
                spill.committedSlots() == 0,
            std::string(score ? "a score" : "a prompt") +
                " that the quota could no longer hold at its resume was not refused: " +
                std::to_string(spill.counts().lengthEnds) + " length ends" + failureDetail(spill.events));
  }
}

// A replay takes its Full pages a command at a time, so one larger than memory completes.
TEST(SpillResumeTakesItsReplaysPagesAsItRuns) {
  Spilling spill(1024);
  // 100 Full pages hold a command's 64 beside the spilled history's Index pages, not the replay's 125.
  spill.storage.budgetPages = 100;
  spill.model.decodeTokens = 8;
  spill.decode(Spilling::prompt(1, 1, 4, {.output = 4'096, .priority = RequestPriority::Background}), 3'840);
  // A Normal start is refused memory while it is resident, which suspends it.
  spill.model.refuseBeside(2, 1);
  spill.serve(Spilling::prompt(2, 2, 1, 1));
  require(spill.model.suspensions == 1 && spill.model.resumptions == 1 && spill.events.failedCount == 0 &&
              spill.events.completedCount == 2 && spill.events.usage.at(1).second == 4'096,
          "a Spill request whose replay memory holds only a command at a time as Full pages did not resume");
}

// While a Resident resume waits the pools do not grow into its room: no store take-back, no conversion.
TEST(AWaitingResumeFindsTheMemoryItsKvHeldFree) {
  Spilling spill(Spilling::Governed{}, 1024, false);
  test::FakeElasticPool experts("experts", spill.host.memory, 1'000, 0, 16, 16, 0);
  static_cast<void>(spill.host.governor.ledger().addPool(experts));
  // The limit holds a request's projection with 4,096 tokens of output, 261 Full pages, beside the Index runway.
  spill.limit(270 * 100);
  spill.model.decodeTokens = 8;
  spill.engine.submit(Spilling::prompt(1, 1, 4, {.output = 4'096, .priority = RequestPriority::Background}));
  // 2,400 tokens of output: 80 pages, all Full.
  spill.runUntil("the request did not decode", [&] { return spill.events.outputs[1].size() >= 2'400; });
  // A Normal start is refused memory while it is resident, which suspends it, and its resume is refused until the store
  // has grown.
  displaceLane(spill, Spilling::prompt(2, 2, 1, 1));
  // A critical pass releases what the cache held; the control pass leaves the room to the waiting resume.
  static_cast<void>(test::criticalPass(spill.host.governor));
  static_cast<void>(spill.host.governor.controlPass(spill.now));
  require(experts.units() == 0,
          "the store grew " + std::to_string(experts.units()) + " units into the room a waiting resume waits for");
  const uint64_t shrinks = experts.shrinks;
  resumeLane(spill);
  const SpillRequestsSnapshot counts = spill.counts();
  require(counts.resident == 2 && counts.converted == 0 && spill.events.failedCount == 0 &&
              spill.events.completedCount == 2 && spill.decoded(1, 4'096) && spill.model.resumptions == 1 &&
              experts.shrinks == shrinks,
          "a Resident request's resume did not run on the room it waited for without a take back");
}

// Decode leaves out a lane refused its hot block floor, which waits rather than fails.
TEST(DecodeLeavesOutALaneRefusedItsHotFloor) {
  Spilling spill(64);
  spill.model.refusedSpilledReads = {2};
  spill.engine.submit(Spilling::prompt(1, 1, 5, 20));
  spill.engine.submit(Spilling::prompt(2, 2, 5, 20));
  spill.runUntil("the lane given its floor did not finish", [&] { return spill.events.usage.contains(1); });
  require(spill.cache.holdsIndexPages(2) && !spill.events.outputs.contains(2) && spill.events.failedCount == 0,
          "a lane refused its hot floor decoded or failed beside a lane that ran");
  spill.model.refusedSpilledReads.clear();
  spill.runUntilIdle();
  require(spill.events.completedCount == 2 && spill.events.usage.at(2).second == 20,
          "the lane refused its hot floor did not run once it had it");
}

// A Spill lane refused its floor beside a decoding lane takes the prefill lane's memory, and does not wait for
// write-throughs that free no extent.
TEST(ARefusedDecodeTakesThePrefillLanesMemory) {
  for (const bool writesInFlight : {false, true}) {
    // With writes in flight, extents of 64 pages, which the requests share.
    Spilling spill(1024, true, 100'000, 0, Spilling::Extent{writesInFlight ? 64u : 4u});
    // Lane 3's floor fits only while the prompt's lane is not resident.
    spill.model.spilledReadsRoom = [&](uint64_t id) {
      const auto prompt = spill.model.requests.find(2);
      return id != 3 || prompt == spill.model.requests.end() || !prompt->second.resident;
    };
    // Prefill takes 3 ms a row: beside a decoding lane, a command is cut to the floor of 512 rows.
    spill.model.time(test::threeMillisecondRows());
    // Every transfer lands but the writes of the prompt's own pages. No restore runs, so writes and transfers pair up.
    std::unordered_set<uint32_t> promptPages;
    const auto run = [&](const char *message, const std::function<bool()> &done) {
      for (uint32_t step = 0; step < 2000 && !done(); ++step) {
        static_cast<void>(spill.engine.tick(spill.now++));
        const auto prompt = spill.model.requests.find(2);
        if (writesInFlight && prompt != spill.model.requests.end() && prompt->second.resident)
          for (const uint32_t page : spill.cache.pageTable(2).pages)
            promptPages.insert(page);
        for (size_t index = 0; index < spill.tier.writes.size(); ++index)
          spill.tier.transfers.at(index)->ready = !promptPages.contains(spill.tier.writes[index].page);
      }
      require(done(), message);
    };
    spill.engine.submit(Spilling::prompt(1, 1, 5, 200));
    run("the decoding lane did not start", [&] { return spill.events.outputs.contains(1); });
    // In commands of 512 rows; the next request arrives after its first, while the prompt's lane holds its pages.
    spill.engine.submit(Spilling::prompt(2, 2, 40, 1));
    run("the prompt did not run", [&] { return spill.model.prefillChunks[2] >= 1; });
    spill.engine.submit(Spilling::prompt(3, 3, 5, 8));
    run("no request decoded or ended", [&] {
      return spill.events.outputs.contains(3) || spill.events.usage.contains(1) || spill.events.usage.contains(2);
    });
    require(spill.events.outputs.contains(3) && !spill.events.usage.contains(1) && !spill.events.usage.contains(2) &&
                spill.engine.snapshot().resourceSuspensions == 1,
            writesInFlight ? "a lane refused its hot floor waited for writes that return no memory"
                           : "a lane refused its hot floor waited for the decoding lane or the prompt to end");
    spill.runUntilIdle();
    require(spill.events.completedCount == 3 && spill.events.failedCount == 0 && spill.events.usage.at(3).second == 8,
            "the lanes did not all complete once the prompt had yielded");
  }
}

// A refused floor evicts no KV that cannot empty an extent, and asks again only once memory came back.
TEST(RefusedModelMemoryTakesWhatGivesMemoryBack) {
  // Extents of 64 pages, which the requests share.
  Spilling spill(1024, true, 100'000, 0, Spilling::Extent{64});
  // An earlier conversation leaves its spilled chain cached, its pages holding their index.
  const std::vector<uint32_t> earlier(40 * KvCache::pageTokens + 1, 1);
  spill.serve(request(1, earlier));
  const uint32_t indexPages = spill.cache.spillSnapshot().spilledPages;
  require(spill.cache.lookup(earlier, {}).kvBoundary == 40 * KvCache::pageTokens && indexPages != 0,
          "the earlier conversation did not leave its spilled chain cached");
  // A lane decodes beside one refused its floor.
  uint32_t attempts = 0;
  bool room = false;
  spill.model.spilledReadsRoom = [&](uint64_t id) {
    attempts += id == 3;
    return id != 3 || room;
  };
  spill.engine.submit(Spilling::prompt(2, 2, 5, 200));
  spill.engine.submit(Spilling::prompt(3, 3, 5, 8));
  spill.runUntil("the lane did not ask for its floor", [&] { return attempts != 0; });
  require(attempts <= 4 && spill.cache.spillSnapshot().spilledPages >= indexPages,
          "a refused floor evicted Index pages, asking for it again after each");
  room = true;
  spill.runUntilIdle();
  require(spill.events.completedCount == 3 && spill.events.failedCount == 0,
          "the lane refused its floor did not run once it had it");
}

// A lone Spill lane refused its floor waits while an ended neighbour's chain is written out leaf by leaf.
TEST(ALoneLaneWaitsForTheChainANeighbourLeft) {
  for (const bool restored : {true, false}) {
    // The quota holds the Spill lane's commitment but not the neighbour's, which stays Resident.
    Spilling spill(Spilling::Governed{}, 128, true, Spilling::Extent{16});
    spill.model.statesOnlyOnDisk();
    // An earlier turn leaves its chain spilled, its copies written through.
    if (restored) {
      spill.serve(Spilling::prompt(1, 1, 40, 1));
    }
    // It starts Resident as the SSD cache takes no writes, on that chain or on none, and runs eight pages past it.
    spill.tier.writableFile = false;
    spill.decode(Spilling::prompt(2, 1, 48, 10000));
    spill.tier.writableFile = true;
    // The Spill lane's floor of three extents finds room for one: it fits once two have left memory.
    bool asked = false;
    spill.model.spilledReadsRoom = [&](uint64_t id) {
      if (id != 3 || spill.model.spilledReadFloors.contains(id))
        return true;
      if (!std::exchange(asked, true))
        spill.limit(spill.held() + 16 * 100);
      return static_cast<bool>(spill.host.reserve(3 * 16 * 100));
    };
    spill.engine.submit(Spilling::prompt(3, 3, 20, 8));
    spill.runUntil("the Spill lane did not ask for its floor", [&] { return asked; });
    // The neighbour finishes, or is cancelled.
    if (restored)
      spill.model.decodeFinishes = true;
    else
      spill.engine.cancel(2, 0.0);
    spill.runUntilIdle();
    require(spill.events.failedCount == 0 && spill.events.outputs.contains(3),
            restored ? "a lone lane refused its floor failed while a finished neighbour's chain was written"
                     : "a lone lane refused its floor failed while a cancelled neighbour's chain was written");
    require(std::ranges::count_if(
                spill.tier.writes,
                [](const test::TestKvTier::Write &write) { return write.write == WriteClass::Reclaim; }) > 1,
            "the neighbour's chain left memory without writes one after another");
  }
}

// Memory on its way back to a lane waiting for its floor is not taken by a prompt ranked below it; a command between
// its passes goes on, and no new one starts.
TEST(AWaitingFloorKeepsTheMemoryOnItsWayBack) {
  for (const uint32_t passes : {1u, 4u}) {
    // The quota holds the Spill lane's commitment but not the prompt's, which stays Resident.
    Spilling spill(Spilling::Governed{}, 128, true, Spilling::Extent{16},
                   test::commandShape(model::ExecutionLimits::prefillTokenBudget, passes, passes > 1));
    spill.model.statesOnlyOnDisk();
    std::vector<std::pair<uint32_t, uint32_t>> promptPasses;
    spill.model.commandTimes = [&](const BatchPlan &plan, std::span<const ModelBatchItem>) {
      if (plan.kind == WorkKind::Prefill && plan.items.front().requestId == 3)
        promptPasses.emplace_back(plan.pass, plan.passes);
      return test::CommandTimes{};
    };
    spill.model.time(test::passingTarget());
    // While no writes are taken an earlier turn leaves its chain without copies, and the prompt starts Resident.
    spill.tier.writableFile = false;
    spill.serve(Spilling::prompt(1, 1, 48, 1));
    spill.engine.submit(Spilling::prompt(3, 3, 120, 4096));
    spill.runUntil("the prompt did not run", [&] { return spill.model.prefillChunks[3] != 0; });
    spill.tier.writableFile = true;
    // From its second decode command on, the Spill lane's floor of three extents fits once two extents have left.
    uint32_t asks = 0;
    bool limited = false;
    size_t refused = 0;
    spill.model.spilledReadsRoom = [&](uint64_t id) {
      if (id != 2 || ++asks == 1)
        return true;
      if (!std::exchange(limited, true)) {
        spill.limit(spill.held() + 16 * 100);
        refused = promptPasses.size();
      }
      return static_cast<bool>(spill.host.reserve(3 * 16 * 100));
    };
    spill.engine.submit(Spilling::prompt(2, 2, 20, 8));
    spill.runUntil("neither the Spill lane nor the prompt decoded", [&] {
      return (spill.events.outputs.contains(2) && spill.events.outputs.at(2).size() > 1) ||
             spill.events.outputs.contains(3);
    });
    require(limited && spill.counts().converted == 0, "the fixture's floor or quota is off");
    require(spill.events.outputs.contains(2) && !spill.events.outputs.contains(3),
            "a prompt that yields before a lane waiting for its floor took the memory on its way back");
    const auto waited = std::span(promptPasses).subspan(refused);
    if (passes > 1)
      require(std::ranges::any_of(waited, [](const auto &each) { return each.first != 0; }) &&
                  std::ranges::none_of(waited, [](const auto &each) { return each.first == 0; }),
              "a prompt between its command's passes stopped, or started a command, while a lane it yields before "
              "waited for its floor");
    spill.limit(Spilling::kGovernedLimitBytes);
    spill.model.decodeFinishes = true;
    spill.runUntilIdle();
    require(spill.events.failedCount == 0 && spill.events.completedCount == 3, "the lanes did not all complete");
  }
}

// Of two Spill lanes short of floors, the one that yields first leaves the memory to the waiter, and a tick that runs
// nothing leaves a wakeup that is not yet due.
TEST(AHeldSpillLaneLeavesTheFloorToTheWaiter) {
  for (const bool holdsFloor : {false, true}) {
    Spilling spill(Spilling::Governed{}, 1024, true, Spilling::Extent{16});
    spill.model.statesOnlyOnDisk();
    const auto prompt = [](uint64_t id, uint32_t token, uint32_t pages) {
      EngineRequest result = Spilling::prompt(id, token, pages, {.output = 400, .deadline = 1e9});
      return result;
    };
    spill.tier.writableFile = false;
    spill.serve(prompt(1, 1, 48));
    spill.tier.writableFile = true;
    // The first floor refused needs two extents back, the second one more.
    constexpr uint64_t floorBytes = 16 * 100;
    spill.model.memory = &spill.host.memory;
    spill.model.admission = spill.host.governor.allocationAdmission();
    spill.model.spilledReadFloorBytes = floorBytes;
    bool budget = false;
    uint32_t refusals = 0;
    spill.model.spilledReadsRoom = [&](uint64_t id) {
      if (spill.model.spilledReadFloors.contains(id))
        return true;
      if (!budget) {
        if (holdsFloor && id == 2)
          return true;
        budget = true;
        spill.limit(spill.held() - floorBytes);
      }
      const bool fits = static_cast<bool>(spill.host.reserve(floorBytes));
      refusals += !fits;
      return fits;
    };
    // The lane with less history is submitted, and so planned, first. Both decode, their pages' writes in flight.
    spill.engine.submit(prompt(2, 2, 4));
    spill.engine.submit(prompt(3, 3, 6));
    for (uint32_t step = 0; step < 100 && !(spill.events.outputs.contains(2) && spill.events.outputs.contains(3));
         ++step)
      static_cast<void>(spill.engine.tick(spill.now += 50));
    require(spill.events.outputs.contains(2) && spill.events.outputs.contains(3) && !budget,
            "the lanes did not decode before their pages spilled");
    std::optional<double> shortFloor;
    std::optional<double> longFloor;
    size_t shortOutputs = 0;
    std::optional<size_t> shortOutputsAtRefusal;
    for (uint32_t step = 0; step < 4000 && !(shortFloor && longFloor); ++step) {
      const bool ran = spill.engine.tick(spill.now += 50);
      if (!ran && !spill.engine.commandInFlight()) {
        const std::optional<double> wakeup = spill.engine.nextWakeupMilliseconds();
        require(!wakeup || *wakeup > spill.now, "a tick that ran nothing left the loop a wakeup that was due");
      }
      // Writes land every eighth tick.
      if (step % 8 == 0)
        spill.tier.complete();
      // From the refusal that follows the first, a write is on its way.
      if (refusals > 1 && !shortOutputsAtRefusal)
        shortOutputsAtRefusal = spill.events.outputs.at(2).size();
      if (!shortFloor && spill.model.spilledReadFloors.contains(2))
        shortFloor = spill.now;
      if (!longFloor && spill.model.spilledReadFloors.contains(3)) {
        longFloor = spill.now;
        shortOutputs = spill.events.outputs.at(2).size() - shortOutputsAtRefusal.value_or(0);
      }
    }
    require(budget && shortFloor && longFloor && spill.events.failedCount == 0,
            "the lanes did not both get their floors");
    if (!holdsFloor) {
      require(*longFloor < *shortFloor,
              "a Spill lane that yields before one waiting for its floor took the memory on its way back");
    } else {
      require(shortOutputs > 1, "a lane that holds its floor did not decode while another waited");
    }
    spill.model.decodeFinishes = true;
    spill.runUntilIdle();
    require(spill.events.failedCount == 0 && spill.events.completedCount == 3, "the lanes did not all complete");
  }
}

// A start refused memory on its way back holds no lane: a Resident prompt beside it goes on.
TEST(AWaitingStartHoldsNoLane) {
  Spilling spill(Spilling::Governed{}, 128, true, Spilling::Extent{16});
  spill.model.statesOnlyOnDisk();
  spill.tier.writableFile = false;
  spill.serve(Spilling::prompt(1, 1, 48, 1));
  spill.engine.submit(Spilling::prompt(3, 3, 120, 4096));
  spill.runUntil("the prompt did not run", [&] { return spill.model.prefillChunks[3] != 0; });
  spill.tier.writableFile = true;
  // One demotion at a time, so that the start still waits for the chain's memory when the prompt's next command runs.
  spill.tier.writeLimits[static_cast<size_t>(WriteClass::Reclaim)] = 1;
  // The start's state of three extents finds room for one: it fits once two have left memory.
  bool limit = false;
  spill.model.beginGrowthBlocked = [&] {
    if (spill.model.lastBeginId != 2)
      return false;
    if (!std::exchange(limit, true))
      spill.limit(spill.held() + 16 * 100);
    spill.model.beginAllocationFailure = spill.host.reserve(3 * 16 * 100).failure;
    return spill.model.beginAllocationFailure != metal::AllocationFailure::None;
  };
  const size_t pages = spill.cache.pageTable(3).pages.size();
  const auto started = [&] {
    const auto found = spill.model.requests.find(2);
    return found != spill.model.requests.end() && found->second.resident;
  };
  spill.engine.submit(Spilling::prompt(2, 2, 20, 8));
  spill.runUntil("neither the start nor the prompt went on",
                 [&] { return started() || spill.cache.pageTable(3).pages.size() > pages; });
  require(limit && !started() && spill.cache.pageTable(3).pages.size() > pages,
          "a start waiting for memory on its way back held a resident prompt");
  spill.limit(Spilling::kGovernedLimitBytes);
  spill.model.decodeFinishes = true;
  spill.runUntilIdle();
  require(spill.events.failedCount == 0 && spill.events.completedCount == 3, "the requests did not all complete");
}

// A lane held for a waiting floor ends its command at the state boundary its pages reach.
TEST(AHeldLaneEndsItsCommandAtItsCapacity) {
  Spilling spill(Spilling::Governed{}, 1024, true, Spilling::Extent{16}, test::commandShape(498));
  spill.model.statesOnlyOnDisk();
  const auto prompt = [](uint64_t id, uint32_t token, uint32_t tokens) {
    EngineRequest result = request(id, std::vector<uint32_t>(tokens, token), {.output = 400, .deadline = 1e9});
    return result;
  };
  // An earlier turn leaves its chain without copies, its state on the SSD; later turns' states have buffers.
  spill.tier.writableFile = false;
  spill.serve(prompt(1, 1, 48 * KvCache::pageTokens + 1));
  spill.tier.writableFile = true;
  spill.model.deniedReservations = 0;
  const auto processed = [&](uint64_t id) {
    for (const ActiveRequestSnapshot &active : spill.engine.snapshot().activeRequests)
      if (active.id == id)
        return active.promptProcessed;
    return 0u;
  };
  // The Spill lane's floor finds no room at the engine's limit from its first refusal until the limit goes.
  bool limited = false;
  spill.model.spilledReadsRoom = [&](uint64_t id) {
    if (id != 2)
      return true;
    if (!std::exchange(limited, true))
      spill.limit(spill.held());
    return static_cast<bool>(spill.host.reserve(16 * 100));
  };
  // The Spill lane decodes, its pages' writes in flight.
  spill.engine.submit(prompt(2, 2, 4 * KvCache::pageTokens + 1));
  for (uint32_t step = 0; step < 100 && !spill.events.outputs.contains(2); ++step)
    static_cast<void>(spill.engine.tick(spill.now += 50));
  require(spill.events.outputs.contains(2) && !spill.cache.holdsIndexPages(2),
          "the Spill lane did not decode before its pages spilled");
  // A prompt starts Resident: its first command runs its 498 rows down to an attention tile's end, 496, inside the page
  // that ends at its replay point, 512.
  spill.tier.writableFile = false;
  spill.engine.submit(prompt(4, 4, 524));
  for (uint32_t step = 0; step < 100 && processed(4) == 0; ++step)
    static_cast<void>(spill.engine.tick(spill.now += 50));
  spill.tier.writableFile = true;
  require(processed(4) == 496 && spill.cache.pageTable(4).pages.size() == 16,
          "the long prompt's first command did not end inside its replay point's page");
  // The Spill lane's pages spill; from its next decode command it waits for its floor while a cached leaf's write,
  // which does not land, is in flight.
  spill.tier.complete();
  for (uint32_t step = 0; step < 100 && processed(4) == 496; ++step) {
    static_cast<void>(spill.engine.tick(spill.now += 50));
    for (const auto &transfer : spill.tier.transfers)
      if (transfer->submitted && transfer->write != WriteClass::Reclaim)
        transfer->ready = true;
  }
  require(spill.cache.holdsIndexPages(2) && spill.events.outputs.at(2).size() == 1,
          "the Spill lane did not wait for its floor");
  require(processed(4) == 512 && spill.cache.pageTable(4).pages.size() == 16,
          "a held lane's command took KV pages past its capacity");
  spill.limit(Spilling::kGovernedLimitBytes);
  spill.model.decodeFinishes = true;
  spill.runUntilIdle();
  require(spill.events.failedCount == 0 && spill.events.completedCount == 3, "the requests did not complete");
}

// An arrival held back for a waiting floor leaves a running command its passes, also when the command's lane is
// cancelled between them.
TEST(AJoinerHeldBackLeavesACommandItsPasses) {
  for (const bool cancelled : {false, true}) {
    Spilling spill(Spilling::Governed{}, 1024, true, Spilling::Extent{16},
                   test::commandShape(4 * model::ExecutionLimits::prefillTokenBudget, 4, true));
    spill.model.statesOnlyOnDisk();
    std::vector<std::tuple<uint64_t, uint32_t, uint32_t>> prefills;
    spill.model.commandTimes = [&](const BatchPlan &plan, std::span<const ModelBatchItem> items) {
      if (plan.kind == WorkKind::Prefill)
        for (const ModelBatchItem &item : items)
          prefills.emplace_back(item.requestId, plan.pass, plan.passes);
      return plan.kind == WorkKind::Decode ? test::CommandTimes{.wallMilliseconds = 100.0}
                                           : test::CommandTimes{4900.0 / plan.passes, 3400.0 / plan.passes};
    };
    const auto prompt = [](uint64_t id, uint32_t token, uint32_t tokens) {
      EngineRequest result = request(id, std::vector<uint32_t>(tokens, token), {.output = 400, .deadline = 1e9});
      return result;
    };
    spill.tier.writableFile = false;
    spill.serve(prompt(1, 1, 48 * KvCache::pageTokens + 1));
    spill.tier.writableFile = true;
    spill.model.deniedReservations = 0;
    // The Spill lane's floor of three extents finds no room until the limit goes: at most an extent comes back.
    bool limited = false;
    spill.model.spilledReadsRoom = [&](uint64_t id) {
      if (id != 2)
        return true;
      if (!std::exchange(limited, true))
        spill.limit(spill.held());
      return static_cast<bool>(spill.host.reserve(3 * 16 * 100));
    };
    spill.engine.submit(prompt(2, 2, 4 * KvCache::pageTokens + 1));
    for (uint32_t step = 0; step < 100 && !spill.events.outputs.contains(2); ++step)
      static_cast<void>(spill.engine.tick(spill.now += 50));
    require(spill.events.outputs.contains(2) && !spill.cache.holdsIndexPages(2),
            "the Spill lane did not decode before its pages spilled");
    // A short prompt starts Resident and runs its command's first pass.
    spill.model.time(test::passingTarget());
    spill.tier.writableFile = false;
    spill.engine.submit(prompt(3, 3, 60));
    const auto passesOf = [&](uint64_t id, uint32_t pass) {
      return std::ranges::count_if(
          prefills, [&](const auto &each) { return std::get<0>(each) == id && std::get<1>(each) == pass; });
    };
    for (uint32_t step = 0; step < 100 && !passesOf(3, 0); ++step)
      static_cast<void>(spill.engine.tick(spill.now += 50));
    require(std::get<2>(prefills.back()) == 4, "the prompt's command did not run in passes");
    spill.tier.writableFile = true;
    // The Spill lane's pages spill; from its next decode command it waits for its floor while a cached leaf's write,
    // which does not land, is in flight.
    spill.tier.complete();
    const size_t outputs = spill.events.outputs.at(2).size();
    spill.engine.submit(prompt(4, 4, 300));
    const auto step = [&] {
      static_cast<void>(spill.engine.tick(spill.now += 50));
      for (const auto &transfer : spill.tier.transfers)
        if (transfer->submitted && transfer->write != WriteClass::Reclaim)
          transfer->ready = true;
    };
    for (uint32_t tick = 0; tick < 200 && !passesOf(3, 1) && passesOf(3, 0) < 2; ++tick)
      step();
    require(passesOf(3, 0) == 1 && passesOf(3, 1) == 1,
            "a command beside a held-back arrival did not keep its passes: its first ran " +
                std::to_string(passesOf(3, 0)) + " times");
    if (cancelled) {
      step();
      spill.engine.cancel(3, 0.0);
      require(spill.engine.snapshot().cancelled == 1, "a command's only lane cancelled between its passes stayed");
      for (uint32_t tick = 0; tick < 8; ++tick)
        step();
    } else {
      for (uint32_t tick = 0; tick < 200 && !passesOf(3, 3); ++tick)
        step();
      require(passesOf(3, 0) == 1 && passesOf(3, 3) == 1,
              "a command beside a held-back arrival did not run its passes to its last without it");
    }
    require(spill.cache.holdsIndexPages(2) && spill.events.outputs.at(2).size() == outputs,
            "the Spill lane did not wait for its floor");
    require(!passesOf(4, 0), "an arrival took pages while a lane it yields before waited for its floor");
    spill.limit(Spilling::kGovernedLimitBytes);
    spill.model.decodeFinishes = true;
    spill.runUntilIdle();
    const EngineSnapshot counts = spill.engine.snapshot();
    require(passesOf(4, 0) != 0 && counts.resourceSuspensions == 0 && counts.failed == 0 &&
                counts.cancelled == cancelled && spill.events.completedCount == 4,
            "the arrival did not run once the lane had its floor, or a lane yielded");
  }
}

// A wait for memory that never lands holds the lanes ranked below it for the wait limit, no longer.
TEST(AWaitThatNeverLandsHoldsLanesUpToItsLimit) {
  Spilling spill(Spilling::Governed{}, 128, true, Spilling::Extent{16});
  spill.model.statesOnlyOnDisk();
  // Prefill takes 3 ms a row: beside a decoding lane, a command is cut.
  spill.model.time(test::threeMillisecondRows());
  // No request reaches its deadline here.
  const auto prompt = [](uint64_t id, uint32_t token, uint32_t pages, uint32_t output) {
    EngineRequest result = Spilling::prompt(id, token, pages, {.output = output, .deadline = 1e9});
    return result;
  };
  spill.tier.writableFile = false;
  spill.serve(prompt(1, 1, 40, 1));
  spill.engine.submit(prompt(4, 4, 24, 100'000));
  spill.runUntil("the decoding lane did not start", [&] { return spill.events.outputs.contains(4); });
  // 1,288 rows beside the 128 a unit leaves spare it a command, and pages remain to take once the lane is refused.
  spill.engine.submit(prompt(3, 3, 184, 4096));
  spill.runUntil("the prompt did not run", [&] { return spill.model.prefillChunks[3] != 0; });
  spill.tier.writableFile = true;
  // The floor of six extents finds room for five, and only the cached chain's writes, which never land, would give the
  // sixth. Their landings cover its lack with an extent to spare for the decoding lane, which ranks above it.
  uint32_t asks = 0;
  std::optional<double> refusedAt;
  spill.model.spilledReadsRoom = [&](uint64_t id) {
    if (id != 2 || ++asks == 1)
      return true;
    if (!refusedAt) {
      spill.limit(spill.held() + 5 * 16 * 100);
      refusedAt = spill.now;
    }
    return static_cast<bool>(spill.host.reserve(6 * 16 * 100));
  };
  // Ticks 50 ms apart, landing every transfer but those writes.
  const auto run = [&](const char *message, const std::function<bool()> &done) {
    for (uint32_t step = 0; step < 4000 && !done(); ++step) {
      static_cast<void>(spill.engine.tick(spill.now += 50));
      for (const auto &transfer : spill.tier.transfers)
        if (transfer->submitted && transfer->write != WriteClass::Reclaim)
          transfer->ready = true;
    }
    require(done(), message);
  };
  spill.engine.submit(prompt(2, 2, 20, 8));
  run("the Spill lane was not refused its floor", [&] { return refusedAt.has_value(); });
  const double wait = kResourceWaitTimeoutMilliseconds;
  const auto held = [&] { return spill.cache.pageTable(3).pages.size(); };
  const size_t pages = held();
  run("time did not pass", [&] { return spill.now >= *refusedAt + wait - 100 || held() != pages; });
  require(held() == pages && spill.events.outputs.at(2).size() == 1 && spill.events.failedCount == 0,
          "the prompt grew, or the Spill lane decoded or failed, within the wait's limit");
  run("a wait that never landed held the prompt past its limit", [&] { return held() != pages; });
  require(spill.now <= *refusedAt + wait + 1000 && spill.events.outputs.at(2).size() == 1 &&
              spill.events.failedCount == 0,
          "the prompt grew late, or only once the Spill lane's wait had ended");
  spill.tier.complete();
  spill.limit(Spilling::kGovernedLimitBytes);
  spill.model.decodeFinishes = true;
  spill.runUntilIdle();
  require(spill.events.failedCount == 0 && spill.events.completedCount == 4, "the lanes did not all complete");
}

// A lone Spill lane refused its floor waits for the copies it owes rather than fail: with landings the governor
// collects, behind its dense history's copy, and at a wall short of an Index extent.
TEST(ALoneSpillLaneWaitsForItsOwnCopies) {
  struct Case final {
    uint32_t writes;
    bool governorCollects;
    bool wall;
    const char *message;
  };
  for (const Case &each :
       {Case{4, false, false, "a lone Spill lane failed while its own copies were freeing its memory"},
        Case{4, true, false, "a lone Spill lane failed once the governor's pass collected its copies"},
        Case{1, false, false, "a lone Spill lane failed while its dense history's copy was written"},
        Case{4, false, true, "a lone Spill lane failed at a wall the Index runway could not refill at"}}) {
    // Extents of 16 pages. Every state goes straight to the SSD.
    Spilling spill(Spilling::Governed{}, 1024, true, Spilling::Extent{16});
    spill.model.statesOnlyOnDisk();
    // The tier writes a few of the lane's pages at a time, and lands none of them before the lane decodes.
    spill.tier.writeLimits[static_cast<size_t>(WriteClass::Spill)] = each.writes;
    bool land = false;
    const auto run = [&](const char *message, const std::function<bool()> &done) {
      for (uint32_t step = 0; step < 4000 && !done(); ++step) {
        static_cast<void>(spill.engine.tick(spill.now++));
        if (!land)
          continue;
        spill.tier.complete();
        if (each.governorCollects && !spill.engine.commandInFlight())
          spill.engine.collectLandings(spill.now);
      }
      require(done(), message);
    };
    // Its floor of two extents finds no room at first: it fits once two have left memory.
    bool asked = false;
    spill.model.spilledReadsRoom = [&](uint64_t id) {
      if (spill.model.spilledReadFloors.contains(id))
        return true;
      if (!std::exchange(asked, true))
        spill.limit(spill.held());
      return static_cast<bool>(spill.host.reserve(2 * 16 * 100));
    };
    spill.engine.submit(Spilling::prompt(1, 1, 60, 64));
    run("the lane did not decode", [&] { return spill.events.outputs.contains(1); });
    require(!asked && !spill.cache.holdsIndexPages(1), "a page spilled before its copy landed");
    // At the wall, the memory left beside its Full extents and the Index runway holds less than another Index extent.
    if (each.wall)
      spill.limit(spill.held() + 16 * 10 / 2);
    land = true;
    run("the requests did not end", [&] { return idle(spill.engine); });
    require(asked && spill.events.failedCount == 0 && spill.events.usage.at(1).second == 64, each.message);
  }
}

// A turn that restores a chain without all its copies, refused staging, writes that chain and waits.
TEST(ALaneRefusedBeforeItsFirstCommandWritesItsChain) {
  // The staging of 60 pages of history is more than an extent's bytes.
  Spilling spill(Spilling::Governed{}, 1024, true, Spilling::Extent{16});
  spill.model.memory = &spill.host.memory;
  spill.model.admission = spill.host.governor.allocationAdmission();
  spill.model.stagingPageBytes = 30;
  spill.model.statesOnlyOnDisk();
  spill.tier.writeLimits[static_cast<size_t>(WriteClass::Spill)] = 4;
  // The first turn ends after its first token, its copies owed no more, and the writes it started land.
  spill.serve(Spilling::prompt(1, 1, 60, 1));
  spill.run(5);
  require(spill.cache.spillSnapshot().writeThroughInFlight == 0, "the first turn's writes were still in flight");
  // The next turn's staging finds no room: it fits once an extent has left memory.
  spill.limit(spill.held());
  spill.engine.submit(Spilling::prompt(2, 1, 60, 64));
  for (uint32_t step = 0; step < 4000 && !idle(spill.engine); ++step) {
    static_cast<void>(spill.engine.tick(spill.now++));
    spill.tier.complete();
  }
  require(idle(spill.engine), "the requests did not end");
  require(spill.events.failedCount == 0 && spill.events.usage.at(2).second == 64,
          "a lone lane refused its staging failed while the chain it restored was written");
}

// A page whose copy has not landed holds back no page after it from spilling.
TEST(APageWaitingForItsCopyHoldsBackNoneAfterIt) {
  Spilling spill(1024);
  spill.engine.submit(Spilling::prompt(1, 1, 12, 64));
  // Every write lands but that of the lane's first page past its dense history.
  std::optional<uint32_t> held;
  for (uint32_t step = 0; step < 2000; ++step) {
    static_cast<void>(spill.engine.tick(spill.now++));
    const auto lane = spill.model.requests.find(1);
    if (!held && lane != spill.model.requests.end() && lane->second.resident &&
        spill.cache.pageTable(1).pages.size() > 1)
      held = spill.cache.pageTable(1).pages[1];
    for (size_t index = 0; index < spill.tier.writes.size(); ++index)
      if (spill.tier.transfers.at(index)->submitted && spill.tier.writes[index].page != held)
        spill.tier.transfers.at(index)->ready = true;
    if (spill.events.outputs.contains(1) && spill.cache.spillSnapshot().spilledPages >= 9)
      break;
  }
  require(held && spill.pool.form(*held) == kv::PageForm::Full && spill.cache.spillSnapshot().spilledPages >= 9,
          "a page whose copy had not landed held back the pages after it");
  spill.engine.cancel(1, 0.0);
  for (uint32_t step = 0; step < 2000 && !idle(spill.engine); ++step) {
    static_cast<void>(spill.engine.tick(spill.now++));
    spill.tier.complete();
  }
  require(idle(spill.engine), "the lane did not end");
}

// A Spill lane keeps the pages whose copies landed Full while memory lasts: it writes every page through, yet holds no
// Index page and reads nothing back, taking neither history staging nor a hot block floor.
TEST(ASpillLaneKeepsLandedPagesWhileMemoryLasts) {
  FlashNextGoverned lanes;
  Spilling &spill = lanes.spill;
  lanes.startSpill(Spilling::prompt(1, 1, 2'046, 200));
  uint32_t index = 0;
  bool reads = false;
  spill.runUntil("the lane did not end", [&] {
    if (spill.events.usage.contains(1))
      return true;
    index = std::max(index, spill.cache.indexPages(1));
    reads = reads || spill.model.spilledReadFloors.contains(1) || spill.model.historyStaging.contains(1);
    return false;
  });
  require(spill.decoded(1, 200) && spill.cache.spillSnapshot().writeThroughPages >= 2'046,
          "the Spill lane did not write its pages through and decode its whole output");
  require(index == 0 && !reads, "a Spill lane with memory to spare moved " + std::to_string(index) +
                                    " pages to the index form, or took memory to read them back");
}

// In whole extents: its growth's extent and its history's staging through the next command, 512 pages. No claim waits.
TEST(ASpillLaneAtTheWallReleasesOnlyWhatItLacks) {
  FlashNextGoverned lanes;
  Spilling &spill = lanes.spill;
  lanes.startSpill(Spilling::prompt(1, 1, 2'046, 8));
  spill.runUntil("the prompt did not reach its 1,024th page",
                 [&] { return spill.cache.pageTable(1).pages.size() >= 1'024 && !spill.engine.commandInFlight(); });
  lanes.wall();
  uint32_t released = 0;
  bool waited = false;
  spill.runUntil("the lane at the wall released none of its pages", [&] {
    waited = waited || spill.host.governor.snapshot().claims.waiting != 0;
    released = spill.cache.indexPages(1);
    return released && !spill.engine.commandInFlight();
  });
  require(
      released == 512 && !waited && spill.model.historyStaging.contains(1),
      "the lane at the wall released " + std::to_string(released) +
          " pages, not the 512 of the two extents its growth and staging lack, waited, or read without its staging");
  spill.host.leaveRoom(std::nullopt);
  spill.runUntilIdle();
  require(spill.decoded(1, 8), "the lane did not complete");
}

// It releases its own landed pages for the KV past a command's checkpoint, wherever the wall falls.
TEST(ASpillLaneAtTheWallCutsNoCommand) {
  constexpr uint64_t extentBytes = uint64_t{256} * FlashNextLanes::kPages.fullBytes;
  struct Run final {
    std::vector<uint32_t> output;
    std::vector<std::string> failures;
    uint64_t cuts = 0, released = 0;
  };
  // The wall from `wallPage` on with `room` left, until the prompt is prefilled.
  const auto run = [](uint32_t wallPage, std::optional<uint64_t> room) {
    FlashNextGoverned lanes(test::commandShape(4 * model::ExecutionLimits::prefillTokenBudget, 6, true));
    Spilling &spill = lanes.spill;
    lanes.startSpill(Spilling::prompt(1, 1, 2'046, 8));
    const auto prefilled = [&](uint32_t pages) {
      return spill.events.usage.contains(1) || !spill.events.failures.empty() ||
             (spill.cache.pageTable(1).pages.size() >= pages && !spill.engine.commandInFlight());
    };
    spill.runUntil("the prompt did not reach the wall's page", [&] { return prefilled(wallPage); });
    Run result;
    if (room) {
      spill.host.leaveRoom(*room);
      const uint64_t cuts = spill.engine.snapshot().captureCuts;
      const uint64_t released = spill.cache.spillSnapshot().releasedPages;
      spill.runUntil("the prompt did not prefill at the wall", [&] { return prefilled(2'046); });
      result.cuts = spill.engine.snapshot().captureCuts - cuts;
      result.released = spill.cache.spillSnapshot().releasedPages - released;
      spill.host.leaveRoom(std::nullopt);
    }
    spill.runUntilIdle();
    result.output = spill.events.outputs[1];
    result.failures = spill.events.failures;
    return result;
  };
  const Run roomy = run(1'024, std::nullopt);
  std::string failures;
  for (const uint32_t wallPage : {1'024u, 1'280u})
    for (uint64_t quarters = 0; quarters <= 8; ++quarters) {
      const Run walled = run(wallPage, quarters * extentBytes / 4);
      if (!walled.failures.empty() || walled.output != roomy.output || !walled.released || walled.cuts)
        failures += "; from page " + std::to_string(wallPage) + " with " + std::to_string(quarters) +
                    "/4 extent left: " + std::to_string(walled.failures.size()) + " failures, " +
                    std::to_string(walled.released) + " pages released, " + std::to_string(walled.cuts) + " cuts" +
                    (walled.output == roomy.output ? "" : ", another output");
    }
  require(failures.empty(),
          "a lane at the wall failed, released nothing, decoded another output or cut a command" + failures);
}

// The lane has no Index page yet, so after the release its command is planned again to stage its history.
TEST(TheKvPastACheckpointMakesALanesFirstRelease) {
  struct Run final {
    std::vector<uint32_t> output;
    std::vector<std::string> failures;
    uint64_t cuts = 0, replans = 0;
    bool released = false;
  };
  const auto run = [](bool walled) {
    FlashNextGoverned lanes(test::commandShape(3 * model::ExecutionLimits::prefillTokenBudget, 6, true));
    Spilling &spill = lanes.spill;
    lanes.startSpill(Spilling::prompt(1, 1, 2'046, 8));
    // Past 1,024 pages, the first boundary whose extent leaves 128 to 255 Full pages free: the next command's rows up
    // to its checkpoint fit, the KV past it needs an extent more.
    spill.runUntil("no boundary left part of an extent free", [&] {
      const uint32_t free = spill.pool.freePageCount(kv::PageForm::Full);
      return spill.cache.pageTable(1).pages.size() >= 1'024 && !spill.engine.commandInFlight() && free >= 128 &&
             free < 256;
    });
    require(!spill.cache.holdsIndexPages(1), "the lane released its pages before the wall");
    Run result;
    if (walled) {
      const engine::EngineSnapshot before = spill.engine.snapshot();
      lanes.wall();
      spill.runUntil("the prompt did not prefill at the wall", [&] {
        return !spill.events.failures.empty() ||
               (spill.cache.pageTable(1).pages.size() >= 2'046 && !spill.engine.commandInFlight());
      });
      const engine::EngineSnapshot after = spill.engine.snapshot();
      result.cuts = after.captureCuts - before.captureCuts;
      result.replans = after.replans - before.replans;
      result.released = spill.events.failures.empty() && spill.cache.holdsIndexPages(1);
      spill.host.leaveRoom(std::nullopt);
    }
    spill.runUntilIdle();
    result.output = spill.events.outputs[1];
    result.failures = spill.events.failures;
    return result;
  };
  const Run roomy = run(false), walled = run(true);
  require(walled.failures.empty() && walled.output == roomy.output && walled.released,
          "the lane at the wall failed, decoded another output or released nothing");
  require(walled.cuts == 0 && walled.replans > 0,
          "the KV past the checkpoint cut " + std::to_string(walled.cuts) +
              " commands, or no command was planned again for the lane's first release");
}

// Counted in whole extents of its own pages alone, the longer lane's release would fall short of its hot block floor
// beside free pages that compaction joins with it (Cache::releaseCount).
TEST(TwoLanesThatDivergeFromOnePrefixCompleteWhereEachDoesAlone) {
  // From an idle engine with `megabytes` of room, lane 1, 1,534 pages of one context and 512 of its own, and lane 2,
  // the context (or as many pages of its own, `distinct`) and 256 more: the failures.
  const auto failures = [](uint64_t megabytes, bool first, bool second, bool distinct) {
    FlashNextGoverned lanes(test::commandShape(4 * model::ExecutionLimits::prefillTokenBudget, 6, true));
    Spilling &spill = lanes.spill;
    spill.host.leaveRoom(megabytes * 1'000'000);
    const auto branch = [&](uint64_t id, uint32_t own, uint32_t token) {
      EngineRequest request = Spilling::prompt(id, distinct && id == 2 ? 2 : 1, 1'534, 8);
      request.prompt.insert(request.prompt.end(), own * KvCache::pageTokens, token);
      return request;
    };
    if (first)
      spill.engine.submit(branch(1, 512, 5));
    if (second)
      spill.engine.submit(branch(2, 256, 6));
    spill.runUntilIdle();
    std::string found;
    for (const auto &[message, retryable] : spill.events.failureDetails)
      found += ": " + message.substr(0, 100);
    return found;
  };
  std::string failed;
  const auto check = [&](const char *lanes, uint64_t megabytes, bool first, bool second, bool distinct) {
    if (const std::string found = failures(megabytes, first, second, distinct); !found.empty())
      failed += "; " + std::string(lanes) + " at " + std::to_string(megabytes) + " MB" + found;
  };
  check("lane 2 alone", 625, false, true, false);
  for (const uint64_t megabytes : {650, 675}) {
    check("lane 1 alone", megabytes, true, false, false);
    check("lane 2 alone", megabytes, false, true, false);
  }
  check("two lanes of their own contexts", 650, true, true, true);
  for (const uint64_t megabytes : {650, 675, 700, 725})
    check("two lanes on one context", megabytes, true, true, false);
  require(failed.empty(), "lanes failed at limits where each lane completes alone" + failed);
}

// The second, alone at last, takes cached pages and its own release though its count is short (ClaimSpec::lone).
TEST(TwoDistinctSpillPromptsAtTheWallCompleteWhereEachDoesAlone) {
  Spilling::Pages pages = FlashNextLanes::kPages;
  pages.groupPages = 4 * model::ExecutionLimits::prefillTokenBudget / KvCache::pageTokens;
  // The failures from an idle engine with `megabytes` of room: of a 2,740-page prompt (`first`) and of a prompt of
  // `second` pages (none: no such prompt) submitted while the first's first command runs.
  const auto failures = [&](uint64_t megabytes, bool first, uint32_t second) {
    FlashNextGoverned lanes(test::commandShape(4 * model::ExecutionLimits::prefillTokenBudget, 6, true), pages);
    Spilling &spill = lanes.spill;
    spill.host.leaveRoom(megabytes * 1'000'000);
    if (first) {
      spill.engine.submit(Spilling::prompt(1, 1, 2'740, 8));
      spill.runUntil("the first prompt did not start", [&] { return spill.engine.commandInFlight(); });
    }
    if (second)
      spill.engine.submit(Spilling::prompt(2, 2, second, 8));
    spill.runUntilIdle();
    std::string found;
    for (const auto &[message, retryable] : spill.events.failureDetails)
      found += ": " + message.substr(0, 100);
    return found;
  };
  std::string failed;
  const auto check = [&](const char *lanes, uint64_t megabytes, bool first, uint32_t second) {
    if (const std::string found = failures(megabytes, first, second); !found.empty())
      failed += "; " + std::string(lanes) + " at " + std::to_string(megabytes) + " MB" + found;
  };
  for (const uint64_t megabytes : {690, 700, 710, 720}) {
    check("the first alone", megabytes, true, 0);
    check("the second alone", megabytes, false, 2'483);
    check("the second one page longer", megabytes, true, 2'484);
    check("the pair", megabytes, true, 2'483);
  }
  require(failed.empty(), "two Spill prompts failed at limits where each completes alone" + failed);
}

// Its counts fall short of what the takes free together, and a lone claim takes them all the same (ClaimSpec::lone).
TEST(ALaneAloneOnTheChainAnotherLeftCompletesWhereItDoesFromIdle) {
  Spilling::Pages pages = FlashNextLanes::kPages;
  pages.groupPages = 4 * model::ExecutionLimits::prefillTokenBudget / KvCache::pageTokens;
  const auto branch = [](uint64_t id, uint32_t own) {
    EngineRequest request = Spilling::prompt(id, 1, 2'241, 8);
    request.prompt.insert(request.prompt.end(), own * KvCache::pageTokens, static_cast<uint32_t>(id + 1));
    return request;
  };
  // Lane 2's failures from an idle engine with `megabytes` of room, after lane 1 alone (`first`) or not.
  const auto failures = [&](uint64_t megabytes, bool first) {
    FlashNextGoverned lanes(test::commandShape(4 * model::ExecutionLimits::prefillTokenBudget, 6, true), pages);
    Spilling &spill = lanes.spill;
    spill.host.leaveRoom(megabytes * 1'000'000);
    if (first) {
      spill.serve(branch(1, 501));
    }
    const size_t before = spill.events.failureDetails.size();
    spill.serve(branch(2, 251));
    std::string found;
    for (size_t index = before; index < spill.events.failureDetails.size(); ++index)
      found += ": " + spill.events.failureDetails[index].first.substr(0, 100);
    return found;
  };
  std::string failed;
  for (const uint64_t megabytes : {580, 590, 600})
    for (const bool first : {false, true})
      if (const std::string found = failures(megabytes, first); !found.empty())
        failed += "; lane 2 " + std::string(first ? "after lane 1" : "alone") + " at " + std::to_string(megabytes) +
                  " MB" + found;
  require(failed.empty(), "a lane failed alone at limits where it completes from an idle engine" + failed);
}

// It waits only while its writes are in flight: where they never land, to the resource wait's limit; where they fail,
// not at all. The prompt completes from 590 MB.
TEST(ALoneLaneFailsOnlyPastWhatItHoldsAlone) {
  Spilling::Pages pages = FlashNextLanes::kPages;
  pages.groupPages = 4 * model::ExecutionLimits::prefillTokenBudget / KvCache::pageTokens;
  enum class Copies : uint8_t { Land, Stall, Fail };
  // The lane's failures from an idle engine with `megabytes` of room, the copies it writes once it decodes landing,
  // never landing, or failing, ticking 100 ms at a time for up to two resource waits within its own deadline.
  const auto failures = [&](uint64_t megabytes, Copies copies) {
    FlashNextGoverned lanes(test::commandShape(4 * model::ExecutionLimits::prefillTokenBudget, 6, true), pages);
    Spilling &spill = lanes.spill;
    spill.host.leaveRoom(megabytes * 1'000'000);
    spill.engine.submit(
        Spilling::prompt(1, 1, 2'740, {.output = 8, .deadline = 3 * engine::kResourceWaitTimeoutMilliseconds}));
    if (copies == Copies::Land) {
      spill.runUntilIdle();
      return spill.events.failures;
    }
    spill.runUntil("the lane did not decode",
                   [&] { return spill.engine.snapshot().activeRequests.front().phase == Phase::Decode; });
    for (const double end = spill.now + 2 * engine::kResourceWaitTimeoutMilliseconds;
         spill.now < end && !idle(spill.engine); spill.now += 100) {
      static_cast<void>(spill.engine.tick(spill.now));
      if (copies == Copies::Fail && spill.tier.inFlight()) {
        spill.tier.fail(WriteClass::Spill);
        spill.tier.writableFile = false;
      }
    }
    require(idle(spill.engine), "the lane's wait for its copies did not end");
    return spill.events.failures;
  };
  const auto check = [&](const char *what, uint64_t megabytes, Copies copies,
                         const std::vector<std::string> &expected) {
    const std::vector<std::string> found = failures(megabytes, copies);
    std::string codes;
    for (const std::string &code : found)
      codes += " " + code;
    require(found == expected, "a lone lane " + std::string(what) + " at " + std::to_string(megabytes) +
                                   " MB ended with failures:" + (codes.empty() ? " none" : codes));
  };
  check("alone", 590, Copies::Land, {});
  check("alone", 580, Copies::Land, {"capacity_exhausted"});
  check("whose copies never land", 580, Copies::Stall, {"resource_timeout"});
  check("whose copies fail", 580, Copies::Fail, {"capacity_exhausted"});
}

// The wall falls at lane 1's 1,024th page with up to four extents left. Started as a Spill start, lane 2 holds that
// start's room meanwhile, so the two need that much more left at the wall.
TEST(TwoLanesOnOnePromptAtTheWallNeedNoMoreThanTheLongerAlone) {
  constexpr uint64_t extentBytes = uint64_t{256} * FlashNextLanes::kPages.fullBytes;
  struct Run final {
    uint64_t memory = 0; // the room at the wall as from an idle engine
    bool completed = false;
  };
  // Lane 1, 2,046 pages, and lane 2 (`two`), its first 1,534, started as a Spill start (`started`) or submitted; the
  // wall from lane 1's 1,024th page with `quarters` of an extent left.
  const auto run = [](uint64_t quarters, bool two, bool started) {
    FlashNextGoverned lanes(test::commandShape(4 * model::ExecutionLimits::prefillTokenBudget, 6, true));
    Spilling &spill = lanes.spill;
    const uint64_t idle = spill.host.governor.snapshot().headroomBytes;
    lanes.startSpill(Spilling::prompt(1, 1, 2'046, 8));
    if (two && started)
      lanes.startSpill(Spilling::prompt(2, 1, 1'534, 8));
    else if (two)
      spill.engine.submit(Spilling::prompt(2, 1, 1'534, 8));
    const auto processed = [&] {
      for (const ActiveRequestSnapshot &active : spill.engine.snapshot().activeRequests)
        if (active.id == 1)
          return active.promptProcessed;
      return uint32_t{0};
    };
    spill.runUntil("lane 1 did not reach its 1,024th page",
                   [&] { return processed() >= 1'024 * KvCache::pageTokens && !spill.engine.commandInFlight(); });
    const uint64_t wall = spill.host.governor.snapshot().headroomBytes;
    spill.host.leaveRoom(quarters * extentBytes / 4);
    spill.runUntil("the lanes did not end at the wall", [&] {
      return !spill.events.failures.empty() ||
             (spill.events.usage.contains(1) && (!two || spill.events.usage.contains(2)));
    });
    const Run result{.memory = quarters * extentBytes / 4 + idle - wall, .completed = spill.events.failures.empty()};
    spill.host.leaveRoom(std::nullopt);
    spill.runUntilIdle();
    return result;
  };
  uint64_t alone = std::numeric_limits<uint64_t>::max();
  for (uint64_t quarters = 0; quarters <= 16; ++quarters)
    if (const Run each = run(quarters, false, false); each.completed)
      alone = std::min(alone, each.memory);
  require(alone != std::numeric_limits<uint64_t>::max(), "lane 1 alone did not complete with four extents left");
  std::string failed;
  for (const bool started : {false, true})
    for (uint64_t quarters = 0; quarters <= 16; ++quarters)
      if (const Run pair = run(quarters, true, started); pair.memory >= alone && !pair.completed)
        failed += "; " + std::string(started ? "started" : "submitted") + " with " + std::to_string(quarters) +
                  "/4 extent left, " + std::to_string(pair.memory) + " B";
  require(failed.empty(), "two lanes on one prompt failed at the wall with the memory lane 1 alone completes with (" +
                              std::to_string(alone) + " B)" + failed);
}

// The release frees the floor beside what its growth lacks. A Background start refused at that wall takes none of it.
TEST(TheFirstReleaseFundsTheLanesReads) {
  FlashNextGoverned lanes;
  Spilling &spill = lanes.spill;
  // 2,047 pages: one page's room left in its eighth extent.
  lanes.startSpill(Spilling::prompt(1, 1, 2'046, 400));
  lanes.decode(1, 10);
  require(!spill.cache.holdsIndexPages(1) && !spill.model.spilledReadFloors.contains(1),
          "a decoding Spill lane held Index pages or its hot block floor before any release");
  lanes.wall();
  spill.engine.submit(Spilling::prompt(2, 2, 1, {.output = 4, .priority = RequestPriority::Background}));
  bool floor = false;
  spill.runUntil("the decoding lane released none of its pages", [&] {
    if (!spill.cache.holdsIndexPages(1))
      return false;
    floor = spill.model.spilledReadFloors.contains(1);
    return true;
  });
  require(floor && !spill.events.startIds.empty() && std::ranges::count(spill.events.startIds, 2) == 0,
          "the release's prepare did not reserve the lane's floor, or the Background start took memory it freed");
  spill.host.leaveRoom(std::nullopt);
  spill.runUntilIdle();
  require(spill.decoded(1, 400) && spill.engine.snapshot().resourceSuspensions == 0,
          "the lanes did not complete, or one yielded");
}

// A start at the memory wall releases the landed pages of a lane of its own priority rather than wait for it to end: a
// 2K Normal prompt starts beside a Normal Spill lane in decode, which yields nothing and decodes on.
TEST(AStartReleasesALaneOfItsPriority) {
  FlashNextGoverned lanes;
  Spilling &spill = lanes.spill;
  // 2,047 pages: one page's room left in its eighth extent, the 16 tokens of output within it.
  lanes.startSpill(Spilling::prompt(1, 1, 2'046, 16));
  lanes.decode(1, 4);
  require(!spill.cache.holdsIndexPages(1), "the decoding lane held Index pages before the wall");
  lanes.wall();
  spill.engine.submit(Spilling::prompt(2, 2, 64, 4));
  spill.runUntil("the start did not start", [&] { return std::ranges::count(spill.events.startIds, 2) != 0; });
  require(
      spill.cache.holdsIndexPages(1) && !spill.events.usage.contains(1) &&
          spill.engine.snapshot().resourceSuspensions == 0,
      "the start did not release the lane's pages, waited for the lane of its priority to end, or the lane yielded");
  spill.host.leaveRoom(std::nullopt);
  spill.runUntilIdle();
  require(spill.events.failures.empty() && spill.events.completedCount == 2, "the requests did not complete");
}

// A start never releases the pages of a lane of a higher priority: a Normal prompt at the wall waits for a Foreground
// Spill lane to end, the lane's pages left Full.
TEST(AStartNeverReleasesAHigherPriorityLane) {
  FlashNextGoverned lanes;
  Spilling &spill = lanes.spill;
  // 2,047 pages: one page's room left in its eighth extent, the 16 tokens of output within it.
  EngineRequest foreground = Spilling::prompt(1, 1, 2'046, {.output = 16, .priority = RequestPriority::Foreground});
  lanes.startSpill(std::move(foreground));
  lanes.decode(1, 4);
  lanes.wall();
  spill.engine.submit(Spilling::prompt(2, 2, 64, 4));
  bool released = false;
  spill.runUntil("the Foreground lane did not end", [&] {
    if (spill.events.usage.contains(1))
      return true;
    released = released || spill.cache.holdsIndexPages(1);
    return false;
  });
  require(!released && std::ranges::count(spill.events.startIds, 2) == 0,
          "the Foreground lane's pages left memory before it ended, or the Normal start started first");
  spill.host.leaveRoom(std::nullopt);
  spill.runUntilIdle();
  require(spill.events.failures.empty() && spill.events.completedCount == 2, "the requests did not complete");
}

// The host refuses every allocation: unless its pass's release pays the floor, a lane that needed nothing would stop.
TEST(ACriticalPassPaysForTheFirstReadsOfALaneItReleases) {
  FlashNextGoverned lanes;
  Spilling &spill = lanes.spill;
  lanes.startSpill(Spilling::prompt(1, 1, 3'070, 1'000));
  lanes.decode(1, 10);
  require(!spill.cache.holdsIndexPages(1) && !spill.model.spilledReadFloors.contains(1),
          "the lane held Index pages or its floor before any release");
  spill.host.setPressure(MemoryPressure::Critical);
  static_cast<void>(test::hostPass(spill.host.governor, 4 * kTwoExtents, true));
  require(spill.cache.holdsIndexPages(1), "the host's pass released none of the lane's pages");
  require(spill.model.spilledReadFloors.contains(1), "the release left the lane without its floor");
  // As far as the pages it has hold; a new page would need memory critical pressure refuses.
  lanes.decode(1, spill.events.outputs[1].size() + 32);
  require(spill.engine.snapshot().resourceSuspensions == 0, "the lane yielded under critical pressure");
  spill.host.setPressure(MemoryPressure::Normal);
  spill.host.leaveRoom(std::nullopt);
  spill.runUntilIdle();
  require(spill.events.failures.empty() && spill.events.completedCount == 1, "the lane did not complete");
}

// A request alone at the wall waits for the copies a finished Spill lane left in flight, which free the lane's pages as
// they land: refused then, it would be told to shrink its context, where a retry a moment later succeeds.
TEST(ALoneRequestWaitsForTheCopiesAFinishedSpillLaneLeft) {
  FlashNextGoverned lanes;
  Spilling &spill = lanes.spill;
  spill.tier.writeLimits[static_cast<size_t>(WriteClass::Spill)] = 32;
  bool land = false;
  const auto run = [&](const char *message, const std::function<bool()> &done) {
    for (uint32_t step = 0; step < 6000 && !done(); ++step) {
      static_cast<void>(spill.engine.tick(spill.now++));
      if (land)
        spill.tier.complete();
    }
    require(done(), message);
  };
  spill.host.leaveRoom(FlashNextGoverned::kStartRoomBytes);
  spill.engine.submit(Spilling::prompt(1, 1, 3'070, 1));
  run("the lane did not start", [&] { return std::ranges::count(spill.events.startIds, uint64_t{1}) != 0; });
  spill.host.leaveRoom(std::nullopt);
  require(kvMode(spill, 1) == KvMode::Spill, "the lane was not placed Spill");
  run("the lane did not finish", [&] { return spill.events.completedCount == 1; });
  require(spill.tier.inFlight() != 0, "no copy of the lane's was in flight as it finished");
  require(spill.cache.transfersInFlight(), "the finished lane's copies in flight counted as nothing on its way back");
  lanes.wall();
  spill.engine.submit(Spilling::prompt(2, 2, 3'070, 4));
  for (uint32_t step = 0; step < 300; ++step)
    static_cast<void>(spill.engine.tick(spill.now++));
  require(spill.events.failures.empty(), "a lone request failed while a finished lane's copies were in flight");
  land = true;
  spill.host.leaveRoom(std::nullopt);
  run("the request did not end", [&] { return spill.events.completedCount == 2 || !spill.events.failures.empty(); });
  require(spill.events.failures.empty(), "the request failed once the copies landed");
}

// A decoding Spill lane with Index pages, its hot block floor and five extents of landed pages, beside an expert store
// of `chunks` chunks over a floor of two.
struct CriticalLane {
  explicit CriticalLane(uint32_t chunks = 2)
      : experts{"experts", spill.host.memory, 1ULL << 30, 2, chunks, chunks, chunks} {
    static_cast<void>(spill.host.governor.ledger().addPool(experts));
    lanes.startSpill(Spilling::prompt(1, 1, 3'070, 1'000));
    lanes.decode(1, 10);
    lanes.wall();
    spill.runUntil("the lane did not release its pages at the wall", [&] {
      return spill.cache.holdsIndexPages(1) && spill.model.spilledReadFloors.contains(1) &&
             !spill.engine.commandInFlight();
    });
    spill.host.setPressure(MemoryPressure::Critical);
  }
  // The pressure and the wall go, and the lane decodes its whole output.
  void finish() {
    spill.host.setPressure(MemoryPressure::Normal);
    spill.host.leaveRoom(std::nullopt);
    spill.runUntilIdle();
    require(spill.decoded(1, 1'000), "the lane did not complete");
  }
  FlashNextGoverned lanes;
  Spilling &spill = lanes.spill;
  test::FakeElasticPool experts;
};

// And before the expert store, which gives nothing to a pass that the lane's release covers.
TEST(CriticalReleasesCleanPagesBeforeAnyLaneYields) {
  CriticalLane critical(3);
  Spilling &spill = critical.spill;
  const uint32_t before = spill.cache.indexPages(1);
  const FreeResult freed = test::hostPass(spill.host.governor, kTwoExtents, true);
  require(freed.nowBytes >= kTwoExtents && spill.cache.indexPages(1) > before && critical.experts.shrinks == 0,
          "the host's pass under critical pressure freed " + std::to_string(freed.nowBytes) + " B, released " +
              std::to_string(spill.cache.indexPages(1) - before) + " of the lane's pages and took " +
              std::to_string(critical.experts.shrinks) + " store chunks");
  critical.lanes.decode(1, spill.events.outputs[1].size() + 64);
  require(spill.engine.snapshot().resourceSuspensions == 0, "the lane yielded under critical pressure");
  critical.finish();
}

// The lowest-ranked lane's first; at normal pressure the same deficit leaves them Full.
TEST(AWarningDeficitReleasesALanesLandedPages) {
  for (const MemoryPressure pressure : {MemoryPressure::Normal, MemoryPressure::Warning}) {
    FlashNextGoverned lanes;
    Spilling &spill = lanes.spill;
    lanes.startSpill(Spilling::prompt(1, 1, 3'070, 1'000));
    spill.runUntil("the lane's copies did not land", [&] {
      const KvSpillSnapshot written = spill.cache.spillSnapshot();
      return spill.events.outputs[1].size() >= 10 && written.writeThroughPages >= 3'000 &&
             written.writeThroughInFlight == 0 && !spill.engine.commandInFlight();
    });
    const auto fullBytes = [&] {
      const KvPoolSnapshot pool = spill.pool.snapshot();
      return pool.allocatedBytes - pool.index.allocatedBytes;
    };
    const uint64_t full = fullBytes();
    // Other applications leave the host half its margin: a deficit.
    spill.host.pause(true);
    spill.host.setPressure(pressure);
    static_cast<void>(spill.host.governor.controlPass(spill.now));
    const uint64_t released = spill.cache.spillSnapshot().releasedPages;
    const uint64_t extent = 256 * FlashNextLanes::kPages.fullBytes;
    const bool warning = pressure == MemoryPressure::Warning;
    require(warning ? released >= 2 * 256 && fullBytes() + 2 * extent <= full
                    : released == 0 && !spill.cache.holdsIndexPages(1) && fullBytes() == full,
            std::string(warning ? "under warning pressure" : "at normal pressure") +
                " the host's deficit pass released " + std::to_string(released) +
                " of the lane's pages and took its Full extents from " + std::to_string(full) + " B to " +
                std::to_string(fullBytes()) + " B");
    spill.host.setPressure(MemoryPressure::Normal);
    spill.host.pause(false);
    spill.runUntilIdle();
    require(spill.decoded(1, 1'000) && spill.engine.snapshot().resourceSuspensions == 0,
            "the lane did not complete without a yield after the host's pass" + failureDetail(spill.events));
  }
}

// Each runway's emptied extent pays for the next Index extent past the limit, as past the host (MemoryGovernor::Scope).
TEST(ACriticalPassReleasesPastTheEnginesLimit) {
  CriticalLane critical;
  Spilling &spill = critical.spill;
  const uint64_t extent = 256 * FlashNextLanes::kPages.fullBytes;
  spill.host.memory.holdUntracked(spill.host.governor.snapshot().headroomBytes + extent + extent / 2);
  const uint32_t before = spill.cache.indexPages(1);
  const FreeResult freed = test::hostPass(spill.host.governor, kTwoExtents, true);
  const uint32_t released = spill.cache.indexPages(1) - before;
  require(freed.nowBytes >= kTwoExtents && released >= 2 * 256 &&
              spill.pool.freePageCount(kv::PageForm::Index) >= spill.pool.extentPages(),
          "over the engine's limit the host's pass freed " + std::to_string(freed.nowBytes) + " B, released " +
              std::to_string(released) + " of the lane's pages and left " +
              std::to_string(spill.pool.freePageCount(kv::PageForm::Index)) + " free Index pages");
  spill.host.memory.holdUntracked(0);
  critical.finish();
}

// The driver denies the refill after the first runway: neither an overcounted take nor a short release (CountChecks).
TEST(ARefillTheDriverDeniesIsNoOvercount) {
  CriticalLane critical;
  Spilling &spill = critical.spill;
  bool denied = false;
  spill.storage.driverDenies = [&](kv::PageForm form) {
    return form == kv::PageForm::Index && !std::exchange(denied, true);
  };
  const uint32_t before = spill.cache.indexPages(1);
  const FreeResult freed = test::hostPass(spill.host.governor, kTwoExtents, true);
  const uint32_t released = spill.cache.indexPages(1) - before;
  const MemoryLedger::CountChecks checks = spill.host.governor.snapshot().countChecks;
  require(denied && freed.nowBytes < kTwoExtents && released == 256 && checks.coveredRuns != 0 &&
              checks.overcountedRuns == 0 && checks.shortReleases == 0,
          "a pass whose refill the driver denied released " + std::to_string(released) + " pages, freed " +
              std::to_string(freed.nowBytes) + " B and counted " + std::to_string(checks.overcountedRuns) +
              " overcounted takes and " + std::to_string(checks.shortReleases) + " short releases");
  spill.storage.driverDenies = {};
  critical.finish();
}

// Into free Index pages; the growth takes the Full pages that this frees.
TEST(AHostRefusedGrowthReleasesItsOwnLane) {
  CriticalLane critical;
  Spilling &spill = critical.spill;
  // No free Full page: the growth asks for an extent.
  const KvPageAcquisition held = spill.pool.acquirePages(spill.pool.freePageCount());
  const uint32_t before = spill.cache.indexPages(1);
  critical.lanes.decode(1, spill.events.outputs[1].size() + 64);
  require(
      held.granted() && spill.engine.snapshot().resourceSuspensions == 0 && spill.cache.indexPages(1) > before,
      "a growth the host refused under critical pressure did not release its own lane's pages, or the lane yielded");
  giveBack(spill, held);
  critical.finish();
}

// Only the bytes a release frees refill it at critical pressure, so the lane releases an extent more than its growth
// takes, and the host's next pass can still release two.
TEST(AReleaseInPlaceKeepsTheIndexRunway) {
  CriticalLane critical;
  Spilling &spill = critical.spill;
  // No free Full page: the growth asks for an extent.
  const KvPageAcquisition held = spill.pool.acquirePages(spill.pool.freePageCount());
  critical.lanes.decode(1, spill.events.outputs[1].size() + 64);
  const uint32_t before = spill.cache.indexPages(1);
  const FreeResult freed = test::hostPass(spill.host.governor, kTwoExtents, true);
  const uint32_t runway = spill.pool.freePageCount(kv::PageForm::Index);
  require(held.granted() && spill.engine.snapshot().resourceSuspensions == 0 && freed.nowBytes >= kTwoExtents &&
              spill.cache.indexPages(1) >= before + 512 && runway >= spill.pool.extentPages() &&
              critical.experts.shrinks == 0,
          "after a release in place under critical pressure the host's pass freed " + std::to_string(freed.nowBytes) +
              " B, released " + std::to_string(spill.cache.indexPages(1) - before) + " of the lane's pages, took " +
              std::to_string(critical.experts.shrinks) + " store chunks and left " + std::to_string(runway) +
              " free Index pages");
  giveBack(spill, held);
  critical.finish();
}

// The room may hold no Index extent for a refill. A Background lane's 162 landed pages are too few for an extent more,
// so a Normal lane's growth releases its own; the host's pass then still empties two extents (Cache::releaseCount).
TEST(AReleaseInPlaceKeepsTheRunwayTheRoomCannotRefill) {
  FlashNextGoverned lanes;
  Spilling &spill = lanes.spill;
  EngineRequest background = Spilling::prompt(3, 3, 1'700, {.output = 400, .priority = RequestPriority::Background});
  lanes.startSpill(std::move(background));
  lanes.decode(3, 4);
  lanes.startSpill(Spilling::prompt(1, 1, 3'070, 600));
  lanes.decode(1, 64);
  require(!spill.cache.holdsIndexPages(1) && !spill.cache.holdsIndexPages(3),
          "a lane held Index pages before the wall");
  // At each wall no Full page is free: the first releases the Background lane's pages for the Normal lane's growth.
  lanes.wall();
  const KvPageAcquisition first = spill.pool.acquirePages(spill.pool.freePageCount());
  spill.runUntil("the Background lane released none of its pages at the first wall",
                 [&] { return spill.cache.holdsIndexPages(3) && !spill.engine.commandInFlight(); });
  lanes.wall();
  const KvPageAcquisition second = spill.pool.acquirePages(spill.pool.freePageCount());
  const uint32_t backgroundIndex = spill.cache.indexPages(3), normalIndex = spill.cache.indexPages(1);
  lanes.decode(1, spill.events.outputs[1].size() + 64);
  require(spill.cache.indexPages(3) == backgroundIndex && spill.cache.indexPages(1) > normalIndex,
          "at the second wall the Normal lane's growth moved " +
              std::to_string(spill.cache.indexPages(3) - backgroundIndex) + " of the Background lane's pages and " +
              std::to_string(spill.cache.indexPages(1) - normalIndex) + " of its own");
  const uint32_t runway = spill.pool.freePageCount(kv::PageForm::Index);
  spill.host.setPressure(MemoryPressure::Critical);
  const uint32_t before = spill.cache.indexPages(1), backgroundBefore = spill.cache.indexPages(3);
  const uint32_t fullExtents = spill.pool.allocatedExtents(kv::PageForm::Full);
  const FreeResult freed = test::hostPass(spill.host.governor, kTwoExtents, true);
  const uint32_t emptied = fullExtents - spill.pool.allocatedExtents(kv::PageForm::Full);
  require(first.granted() && second.granted() && runway >= spill.pool.extentPages() && freed.nowBytes >= kTwoExtents &&
              emptied >= 2,
          "after growths at a wall with no room the runway held " + std::to_string(runway) +
              " free Index pages, and the host's pass under critical pressure freed " + std::to_string(freed.nowBytes) +
              " B, released " + std::to_string(spill.cache.indexPages(1) - before) +
              " of the Normal lane's pages and " + std::to_string(spill.cache.indexPages(3) - backgroundBefore) +
              " of the Background lane's, and emptied " + std::to_string(emptied) + " Full extents");
  giveBack(spill, first);
  giveBack(spill, second);
  spill.host.setPressure(MemoryPressure::Normal);
  spill.host.leaveRoom(std::nullopt);
  spill.runUntilIdle();
  require(spill.events.failures.empty() && spill.events.completedCount == 2, "the lanes did not complete");
}

// A release of one extent for bytes would free less than its Full extent lacks and leave too few pages to move.
TEST(AGrowthTakesItsPageInPlaceBeforeAReleaseForBytes) {
  FlashNextGoverned lanes;
  Spilling &spill = lanes.spill;
  lanes.startSpill(Spilling::prompt(1, 1, 2'000, 600));
  lanes.decode(1, 64);
  require(!spill.cache.holdsIndexPages(1), "the lane held Index pages before the wall");
  // At each wall no Full page is free: the first releases the lane's pages for its growth and floor.
  lanes.wall();
  const KvPageAcquisition first = spill.pool.acquirePages(spill.pool.freePageCount());
  spill.runUntil("the lane released none of its pages at the first wall",
                 [&] { return spill.cache.holdsIndexPages(1) && !spill.engine.commandInFlight(); });
  lanes.wall();
  const KvPageAcquisition second = spill.pool.acquirePages(spill.pool.freePageCount());
  const uint32_t before = spill.cache.indexPages(1);
  const size_t decoded = spill.events.outputs[1].size() + 64;
  uint32_t released = 0;
  spill.runUntil("the lane neither decoded nor ended", [&] {
    if (spill.events.usage.contains(1))
      return true;
    released = spill.cache.indexPages(1) - before;
    return spill.events.outputs[1].size() >= decoded && !spill.engine.commandInFlight();
  });
  require(first.granted() && second.granted() && !spill.events.usage.contains(1) && released < 512,
          "the lane at the second wall released " + std::to_string(released) + " pages, or ended after " +
              std::to_string(spill.events.outputs[1].size()) + " tokens");
  giveBack(spill, first);
  giveBack(spill, second);
  spill.host.leaveRoom(std::nullopt);
  spill.runUntilIdle();
  require(spill.decoded(1, 600), "the lane did not complete");
}

// Its command reads the history as the first pass cut it.
TEST(NoReleaseOfALaneBetweenItsPasses) {
  FlashNextGoverned lanes(test::commandShape(4 * model::ExecutionLimits::prefillTokenBudget, 6, true));
  Spilling &spill = lanes.spill;
  std::vector<std::pair<uint32_t, uint32_t>> passes;
  spill.model.commandTimes = [&](const BatchPlan &plan, std::span<const ModelBatchItem>) {
    if (plan.kind == WorkKind::Prefill)
      passes.emplace_back(plan.pass, plan.passes);
    return test::CommandTimes{};
  };
  const auto between = [&] { return !passes.empty() && passes.back().first + 1 < passes.back().second; };
  lanes.startSpill(Spilling::prompt(1, 1, 2'046, 8));
  spill.runUntil("the prompt did not reach its 1,024th page between a command's passes", [&] {
    return spill.cache.pageTable(1).pages.size() >= 1'024 && between() && !spill.engine.commandInFlight();
  });
  lanes.wall();
  spill.engine.submit(Spilling::prompt(2, 2, 64, 4));
  bool released = false;
  spill.runUntil("the command did not reach its last pass", [&] {
    released = released || (between() && spill.cache.holdsIndexPages(1));
    return !between();
  });
  require(!released, "a lane gained Index pages between its command's passes");
  spill.host.leaveRoom(std::nullopt);
  spill.runUntilIdle();
  require(spill.events.failures.empty() && spill.events.completedCount == 2, "the requests did not complete");
}

// A release moves a page only where its claim may take it from every lane that holds it.
TEST(NoReleaseOfAPageALaneBetweenItsPassesHolds) {
  FlashNextGoverned lanes(test::commandShape(4 * model::ExecutionLimits::prefillTokenBudget, 6, true));
  Spilling &spill = lanes.spill;
  std::vector<std::pair<uint32_t, uint32_t>> passes;
  spill.model.commandTimes = [&](const BatchPlan &plan, std::span<const ModelBatchItem>) {
    if (plan.kind == WorkKind::Prefill)
      passes.emplace_back(plan.pass, plan.passes);
    return test::CommandTimes{};
  };
  const auto between = [&] { return !passes.empty() && passes.back().first + 1 < passes.back().second; };
  lanes.startSpill(Spilling::prompt(1, 1, 2'046, 4'096));
  lanes.decode(1, 4);
  // Lane 2's prompt is lane 1's and 2,048 pages more: it holds lane 1's pages and prefills the rest in passes. Lane 1
  // then decodes sixteen tokens a step, its verify block's most, so its growth meets the wall within two steps.
  lanes.startSpill(Spilling::prompt(2, 1, 4'094, 8));
  spill.model.decodeTokens = model::ExecutionLimits::targetVerifyRows;
  spill.runUntil("lane 2's prompt did not come between a command's passes",
                 [&] { return between() && !spill.engine.commandInFlight(); });
  require(!spill.cache.holdsIndexPages(1) && !spill.cache.holdsIndexPages(2),
          "a lane held Index pages before the wall");
  lanes.wall();
  const KvPageAcquisition held = spill.pool.acquirePages(spill.pool.freePageCount());
  spill.engine.submit(Spilling::prompt(3, 3, 64, 8));
  // The command goes on to its last pass, or lane 2 yields, which gives it up.
  const auto inCommand = [&] { return between() && spill.model.requests.at(2).resident; };
  bool released = false;
  spill.runUntil("the command did not reach its last pass", [&] {
    released = released || (inCommand() && spill.cache.holdsIndexPages(2));
    return !inCommand();
  });
  require(held.granted() && !released, "a page a lane between its command's passes holds left memory");
  giveBack(spill, held);
  spill.host.leaveRoom(std::nullopt);
  spill.runUntilIdle();
  require(spill.events.failures.empty() && spill.events.completedCount == 3, "the requests did not complete");
}

// Four extents of landed pages free the hot block floor alone, so it ends with Length rather than fail for its reads.
TEST(ALoneLaneWhoseReleaseCannotPayItsReadsEndsAtItsLength) {
  FlashNextGoverned lanes;
  Spilling &spill = lanes.spill;
  // 1,023 pages and a token: 1,021 pages past the dense history and window, under four extents.
  lanes.startSpill(Spilling::prompt(1, 1, 1'023, 4'096));
  lanes.decode(1, 64);
  lanes.wall();
  // No free Full page: the growth asks for an extent.
  const KvPageAcquisition held = spill.pool.acquirePages(spill.pool.freePageCount());
  spill.runUntilIdle();
  require(held.granted() && spill.events.failures.empty() && spill.events.usage.contains(1) &&
              spill.counts().lengthEnds == 1,
          "a lone Spill lane whose release could not pay for its reads did not end with Length at the wall: " +
              (spill.events.failures.empty() ? std::string("no failure") : spill.events.failureDetails.front().first) +
              ", " + std::to_string(spill.counts().lengthEnds) + " length ends");
  giveBack(spill, held);
}

// Guard: a lone Spill lane at the wall whose copies are still being written waits for them, then releases them, and
// prefills on with no resource_timeout and no failure.
TEST(ALoneLaneWaitsForItsLastWritesThenReleasesThem) {
  FlashNextGoverned lanes;
  Spilling &spill = lanes.spill;
  spill.allowSpillWrites(false);
  lanes.startSpill(Spilling::prompt(1, 1, 2'046, 8));
  spill.runUntil("the prompt did not reach its 1,024th page",
                 [&] { return spill.cache.pageTable(1).pages.size() >= 1'024 && !spill.engine.commandInFlight(); });
  lanes.wall();
  spill.allowSpillWrites(true);
  bool waited = false;
  spill.runUntil("the lane released none of its pages once their copies landed", [&] {
    waited = waited || spill.host.governor.snapshot().claims.waiting != 0;
    return spill.cache.holdsIndexPages(1);
  });
  require(waited, "the lane at the wall did not wait for its copies in flight");
  spill.host.leaveRoom(std::nullopt);
  spill.runUntilIdle();
  require(spill.decoded(1, 8), "the lone lane failed at the wall while its copies were landing");
}

// The release frees the floor beside what its claim lacks, and the lane's next prepare reserves it.
TEST(AReleaseLeavesNoLaneWithoutItsFloor) {
  FlashNextGoverned lanes;
  Spilling &spill = lanes.spill;
  // 2,047 pages: one page's room left in its eighth extent, the 16 tokens of output within it.
  EngineRequest background = Spilling::prompt(1, 1, 2'046, {.output = 16, .priority = RequestPriority::Background});
  lanes.startSpill(std::move(background));
  lanes.decode(1, 4);
  require(!spill.cache.holdsIndexPages(1) && !spill.model.spilledReadFloors.contains(1),
          "a decoding Spill lane no claim released held Index pages or a hot block floor");
  // A Normal start at the wall releases the lane's pages.
  lanes.wall();
  spill.engine.submit(Spilling::prompt(2, 2, 64, 600));
  spill.runUntil("no claim released the Spill lane's pages", [&] { return spill.cache.holdsIndexPages(1); });
  const size_t decoded = spill.events.outputs[1].size();
  lanes.decode(1, decoded + 1);
  require(spill.model.spilledReadFloors.contains(1), "a lane whose pages a release took decoded without its floor");
  spill.host.leaveRoom(std::nullopt);
  spill.runUntilIdle();
  require(spill.events.failures.empty() && spill.events.completedCount == 2 &&
              spill.engine.snapshot().resourceSuspensions == 0,
          "the lanes did not complete after the release, or one yielded");
}

// Two Spill lanes that hold no Index page read no spilled history: they prefill together as Resident lanes do, the
// longer one's 193 rows past its whole commands beside the shorter.
TEST(TwoSpillLanesWithoutIndexPagesPrefillTogether) {
  // Flash-Next's pages, and an engine's limit short of one extent: every start spills.
  Spilling spill{
      16'384, false, 0, 200'000, Spilling::Extent{256}, {}, {.limitBytes = 50ULL << 20}, false, FlashNextLanes::kPages};
  std::vector<std::vector<uint64_t>> prefills;
  spill.model.commandTimes = [&](const BatchPlan &plan, std::span<const ModelBatchItem>) {
    if (plan.kind == WorkKind::Prefill) {
      std::vector<uint64_t> lanes;
      for (const BatchItem &item : plan.items)
        lanes.push_back(item.requestId);
      prefills.push_back(std::move(lanes));
    }
    return test::CommandTimes{};
  };
  spill.serve(Spilling::prompt(1, 1, 15, 4), Spilling::prompt(2, 2, 70, 4));
  require(spill.events.completedCount == 2 && spill.counts().spill == 2 &&
              std::ranges::any_of(prefills, [](const std::vector<uint64_t> &lanes) { return lanes.size() == 2; }),
          "two Spill lanes that hold no Index page prefilled apart");
}

// Not again as the lane's to release: its pages past the chain then lack four extents, so it starts Spill.
TEST(AStartOnALanesConversationCountsItsChainOnce) {
  FlashNextGoverned lanes;
  Spilling &spill = lanes.spill;
  lanes.startSpill(Spilling::prompt(1, 1, 2'046, 400));
  lanes.decode(1, 4);
  spill.host.leaveRoom(200'000'000);
  spill.engine.submit(Spilling::prompt(2, 1, 3'046, 8));
  spill.runUntil("the start did not start", [&] { return std::ranges::count(spill.events.startIds, 2) != 0; });
  require(kvMode(spill, 2) == KvMode::Spill,
          "a start counted the chain it restores as its own and as the lane's to release, and started Resident");
  spill.runUntilIdle();
  require(spill.events.failures.empty() && spill.events.completedCount == 2 &&
              spill.engine.snapshot().resourceSuspensions == 0,
          "the requests did not complete, or one yielded");
}

// Its own claims at the wall release the lane's other pages, none of that chain.
TEST(AResidentStartOnALanesPrefixRestoresItWhole) {
  FlashNextGoverned lanes;
  Spilling &spill = lanes.spill;
  // A lane's start allocates 200 MB of state buffers beside those the pool keeps.
  spill.model.laneFootprintBytes = 200'000'000;
  // Request 10 leaves a 1,500-page chain cached; lane 1 restores it and prefills 3,500 pages more.
  spill.serve(Spilling::prompt(10, 1, 1'500, 1));
  lanes.startSpill(Spilling::prompt(1, 1, 5'000, 400));
  lanes.decode(1, 4);
  require(!spill.cache.holdsIndexPages(1), "the decoding lane held Index pages before the wall");
  lanes.wall();
  // Request 10's prompt again: its chain is lane 1's first 1,500 pages.
  spill.engine.submit(Spilling::prompt(2, 1, 1'500, 8));
  spill.runUntil("the start did not start", [&] { return std::ranges::count(spill.events.startIds, 2) != 0; });
  require(kvMode(spill, 2) == KvMode::Resident && spill.cache.holdsIndexPages(1),
          "the start was not placed Resident, or released none of the lane's pages");
  require(!spill.cache.holdsIndexPages(2),
          "a Resident start's claims released the chain its count held, which it restored with " +
              std::to_string(spill.cache.indexPages(2)) + " Index pages");
  spill.host.leaveRoom(std::nullopt);
  spill.runUntilIdle();
  require(spill.events.failures.empty() && spill.events.completedCount == 3 &&
              spill.engine.snapshot().resourceSuspensions == 0,
          "the requests did not complete, or one yielded");
}

// The shared prefix goes for the start's growth and staging and for the decoding lane's hot block floor.
TEST(AReleaseOfASharedPrefixFundsEveryLanesReads) {
  FlashNextGoverned lanes;
  Spilling &spill = lanes.spill;
  lanes.startSpill(Spilling::prompt(1, 1, 2'046, 400));
  lanes.decode(1, 4);
  require(!spill.cache.holdsIndexPages(1), "the decoding lane held Index pages before any release");
  spill.host.leaveRoom(50'000'000);
  spill.engine.submit(Spilling::prompt(2, 1, 3'046, 8));
  spill.runUntil("no release gave the decoding lane Index pages",
                 [&] { return spill.cache.holdsIndexPages(1) && !spill.engine.commandInFlight(); });
  const uint64_t headroom = spill.host.governor.snapshot().headroomBytes;
  require(spill.model.spilledReadFloors.contains(1) || headroom >= spill.model.spilledReadFloorBytes,
          "a release of a shared prefix left the decoding lane " + std::to_string(headroom) +
              " B for its 390 MiB hot block floor");
  spill.host.leaveRoom(std::nullopt);
  spill.runUntilIdle();
  require(spill.events.failures.empty() && spill.events.completedCount == 2 &&
              spill.engine.snapshot().resourceSuspensions == 0,
          "the requests did not complete, or one yielded");
}

// The two lanes give what the longer one's release frees, so a start that cannot spill waits for the shorter to end.
TEST(ACountOfReleasesCountsASharedPageOnce) {
  FlashNextGoverned lanes;
  Spilling &spill = lanes.spill;
  lanes.startSpill(Spilling::prompt(1, 1, 3'000, 400));
  lanes.decode(1, 4);
  lanes.startSpill(Spilling::prompt(2, 1, 4'000, 400));
  lanes.decode(2, 4);
  require(!spill.cache.holdsIndexPages(1) && !spill.cache.holdsIndexPages(2),
          "a lane held Index pages before the wall");
  spill.tier.writableFile = false;
  lanes.wall();
  spill.engine.submit(Spilling::prompt(3, 3, 2'300, 8));
  bool beside = false;
  spill.runUntil("the requests did not end", [&] {
    beside = beside || (std::ranges::count(spill.events.startIds, 3) != 0 && !spill.events.usage.contains(1));
    return idle(spill.engine);
  });
  require(!beside && spill.events.failures.empty() && spill.events.completedCount == 3 &&
              spill.engine.snapshot().resourceSuspensions == 0,
          "a start that cannot spill started beside two lanes on one conversation, or a request failed or yielded (" +
              std::to_string(spill.engine.snapshot().resourceSuspensions) + " yields)");
}

// Landed pages of the shorter lane join shared pages that the later lane's unit counted.
TEST(ACountOfReleasesFallsByAtMostAnExtentAsCopiesLand) {
  FlashNextGoverned lanes;
  Spilling &spill = lanes.spill;
  // Request 10 leaves the prefix cached; each lane restores it and prefills pages of its own.
  spill.serve(Spilling::prompt(10, 1, 2'433, 1));
  const auto branch = [](uint64_t id, uint32_t pages) {
    EngineRequest result = Spilling::prompt(id, 1, 2'433, 4'000);
    result.prompt.insert(result.prompt.end(), pages * KvCache::pageTokens, static_cast<uint32_t>(id + 1));
    return result;
  };
  lanes.startSpill(branch(2, 897));
  spill.runUntil("the longer lane's copies did not land", [&] {
    return spill.events.outputs[2].size() >= 4 && !spill.cache.owesCopies(2) && spill.tier.inFlight() == 0 &&
           !spill.engine.commandInFlight();
  });
  require(!spill.cache.holdsIndexPages(2), "the longer lane held Index pages before any release");
  lanes.startSpill(branch(1, 769));
  // The shorter lane prefills its own pages, none of their copies landing.
  for (uint32_t step = 0; step < 4'000 && (spill.events.outputs[1].empty() || spill.engine.commandInFlight()); ++step)
    static_cast<void>(spill.engine.tick(spill.now++));
  require(!spill.cache.holdsIndexPages(1) && spill.tier.inFlight() != 0,
          "the shorter lane held Index pages, or its copies landed, before the wall");
  const ClaimSpec start{.cls = ClaimClass::Start, .priority = RequestPriority::Normal};
  lanes.wall();
  const uint64_t landing = spill.host.governor.available(start, {.bytes = 20ULL << 30});
  spill.host.leaveRoom(std::nullopt);
  spill.runUntil("the shorter lane's copies did not land", [&] {
    return !spill.cache.owesCopies(1) && spill.tier.inFlight() == 0 && !spill.engine.commandInFlight();
  });
  lanes.wall();
  const uint64_t landed = spill.host.governor.available(start, {.bytes = 20ULL << 30});
  const uint64_t extent =
      uint64_t{spill.pool.extentPages()} * (FlashNextLanes::kPages.fullBytes - FlashNextLanes::kPages.indexBytes);
  require(spill.cache.spillSnapshot().releases == 0 && landed + extent >= landing,
          "the count of releases fell from " + std::to_string(landing) + " B to " + std::to_string(landed) +
              " B as copies landed, by more than an extent of pages, or a claim took some");
}

// The SSD cache where it took no copy of the pages; else that even a release down to its floor falls short.
TEST(ALoneSpillWallNamesWhyItsKvGaveNoMoreMemory) {
  for (const bool written : {true, false}) {
    FlashNextGoverned lanes;
    Spilling &spill = lanes.spill;
    spill.allowSpillWrites(written);
    lanes.startSpill(Spilling::prompt(1, 1, 2'046, 8));
    spill.runUntil("the prompt did not reach its 1,024th page",
                   [&] { return spill.cache.pageTable(1).pages.size() >= 1'024 && !spill.engine.commandInFlight(); });
    const uint64_t untracked = spill.host.governor.snapshot().headroomBytes + (1ULL << 30);
    spill.host.memory.holdUntracked(untracked);
    spill.runUntilIdle();
    require(spill.events.failures == std::vector<std::string>{"capacity_exhausted"},
            "the lone Spill prefill did not fail at the limit");
    const std::string &message = spill.events.failureDetails.front().first;
    const std::string_view named =
        written ? "even with its KV released down to its floor" : "the SSD cache took no more of its KV";
    const std::string_view other = written ? "SSD cache" : "down to its floor";
    require(message.find(", a Spill lane of ") != std::string::npos &&
                message.find(" tokens in prefill, ") != std::string::npos && message.find(named) != std::string::npos &&
                message.find(other) == std::string::npos &&
                message.find("device_untracked_bytes=" + std::to_string(untracked)) != std::string::npos,
            std::string("a lone Spill prefill whose copies ") + (written ? "landed" : "the tier did not take") +
                " did not fail naming its lane, \"" + std::string(named) +
                "\" alone and the memory outside the engine's buffers: " + message);
  }
}

// Decoding, with Length at its bound; prefilling, it fails and says that the SSD cache took no more.
TEST(LoneSpillLaneEndsAtTheWall) {
  for (const bool decoding : {true, false}) {
    Spilling spill(64);
    // Two Full extents beside the Index runway: eight Full pages.
    spill.storage.budgetPages = 9;
    spill.allowSpillWrites(false);
    spill.serve(Spilling::prompt(1, 1, decoding ? 4 : 10, 200));
    if (decoding) {
      const uint32_t output = spill.events.usage.contains(1) ? spill.events.usage.at(1).second : 0;
      require(spill.events.failedCount == 0 && output > 0 &&
                  4 * KvCache::pageTokens + 1 + output <= 8 * KvCache::pageTokens && spill.counts().lengthEnds == 1 &&
                  spill.events.boundedIds == std::vector<uint64_t>{1},
              "a lone Spill lane at the wall did not end with Length at its bound");
    } else {
      require(spill.events.failures == std::vector<std::string>{"capacity_exhausted"},
              "a lone Spill prefill at the wall did not fail");
      const std::string &message = spill.events.failureDetails.front().first;
      require(message.find("; the request, a Spill lane of 321 tokens in prefill, ") != std::string::npos &&
                  message.find("; the SSD cache took no more of its KV)") != std::string::npos,
              "a lone Spill prefill at the wall did not fail naming its lane and what refused its copies: " + message);
    }
    require(spill.committedSlots() == 0, "the lane kept its commitment");
  }
}

// A floor only the host refuses is taken as memory a request in service needs, and the lane decodes.
TEST(LaneDecodesThroughHostRefusedHotFloor) {
  Spilling spill(64);
  spill.model.spilledReadsRefusal = metal::AllocationFailure::HostPressure;
  spill.model.spilledReadsRoom = [&](uint64_t) { return static_cast<bool>(spill.host.reserve(100)); };
  spill.host.pause(true);
  spill.serve(Spilling::prompt(1, 1, 5, 20));
  require(spill.events.completedCount == 1 && spill.events.failedCount == 0 && spill.events.usage.at(1).second == 20,
          "the lane did not decode through the host's refusal of its hot floor");
}

// Unreadable KV fails only its lane (kv_unreadable) before it emits, and its copy leaves the lookup.
TEST(UnreadableKvEndsOnlyItsLane) {
  Spilling spill(64);
  // A first request leaves the state at 128 tokens that the failing lane restores.
  spill.decode(Spilling::prompt(30, 3, 4, 2));
  const uint64_t unreadable = spill.cache.blockAt(30, 2 * KvCache::pageTokens);
  spill.runUntilIdle();
  const uint64_t invalidations = spill.cache.snapshot().stateCache.invalidations;
  // The failing lane's first step after its restore reads the block, and cannot.
  spill.model.unreadableBlocks[3] = {unreadable};
  for (uint64_t id = 1; id <= 4; ++id)
    spill.engine.submit(Spilling::prompt(id, static_cast<uint32_t>(id), id == 3 ? 6 : 4, 4));
  spill.runUntilIdle();
  require(spill.events.failures == std::vector<std::string>{"kv_unreadable"} &&
              spill.events.failureDetails.front().second && spill.events.completedCount == 4 &&
              !spill.events.outputs.contains(3) &&
              std::ranges::all_of(std::array<uint64_t, 3>{1, 2, 4},
                                  [&](uint64_t id) { return spill.events.usage.at(id).second == 4; }),
          "unreadable KV failed other lanes, or its own lane emitted its step");
  require(spill.cache.snapshot().stateCache.invalidations == invalidations,
          "the state the failing lane restored was taken for the failure");
  const std::vector<uint32_t> prompt(6 * KvCache::pageTokens + 1, 3);
  require(spill.cache.lookup(prompt, {}).kvBoundary == KvCache::pageTokens && spill.committedSlots() == 0,
          "a lookup still matched the block whose copy could not be read");
}

// A failed restore returns the start's commitment, and it runs later from the prefix that remains.
TEST(FailedRestoreReturnsTheCommitment) {
  Spilling spill(64);
  // The first request's state at 128 tokens goes to the disk tier: no cache slot takes it.
  spill.model.deniedReservations = 1000;
  spill.model.stateTier = OffloadControl::landing();
  spill.serve(Spilling::prompt(1, 1, 4, 1));
  require(spill.engine.snapshot().diskStatePublications == 1, "fixture did not write the replay state to disk");
  spill.engine.submit(Spilling::prompt(2, 1, 6, 1));
  spill.runUntil("the start did not restore its state", [&] { return spill.model.diskReads == 1; });
  require(spill.committedSlots() > 0, "the start did not commit before its restore");
  // The read fails; the start's next attempt waits for the host.
  bool hostRefuses = true;
  spill.model.beginAllocationFailure = metal::AllocationFailure::HostPressure;
  spill.model.beginGrowthBlocked = [&] { return hostRefuses; };
  spill.model.restoreControl->ready = true;
  spill.model.restoreControl->success = false;
  static_cast<void>(spill.engine.tick(spill.now++));
  require(spill.committedSlots() == 0 && spill.events.startIds.size() == 1, "the failed restore kept its commitment");
  hostRefuses = false;
  spill.runUntilIdle();
  require(spill.events.completedCount == 2 && spill.events.starts.back() == 0 && spill.committedSlots() == 0,
          "the start did not run from the prefix that remained");
}

// No extent empties. The lane's landed copies free pages that a short prompt takes and later leaves cached.
TEST(ALaneTakesCachedPagesInPlace) {
  for (const uint64_t room : {0, 50, 100}) {
    Spilling spill(Spilling::Governed{}, 1024, true, Spilling::Extent{4}, test::commandShape(KvCache::pageTokens));
    spill.limit(spill.held() + 1'100);
    spill.engine.submit(Spilling::prompt(2, 2, 12, {.output = 200, .deadline = 1e9}));
    // Its copies stay in flight until the prompt arrives.
    for (int tick = 0; tick < 27; ++tick)
      static_cast<void>(spill.engine.tick(spill.now++));
    spill.limit(spill.held() + room);
    spill.engine.submit(Spilling::prompt(1, 1, 3, 1));
    spill.model.decodeFinishes = true;
    spill.runUntilIdle();
    require(spill.events.failedCount == 0 && spill.events.completedCount == 2,
            "beside a prompt, in room for " + std::to_string(room) +
                " B, a lane failed while cached pages fit its next page");
  }
}

// With no Spill lane in service a refused Index runway refill is asked only in the control pass.
TEST(WithNoSpillLaneTheRunwayRefillsInTheControlPass) {
  Spilling spill(1024, false);
  require(spill.pool.reclaimEmptyExtents(false, 1, kv::PageForm::Index) &&
              !spill.pool.allocatedExtents(kv::PageForm::Index),
          "fixture: the Index runway stayed");
  uint32_t refills = 0;
  spill.storage.growthAllowed = [&](uint32_t) {
    for (const auto &[_, state] : spill.host.governor.ledger().claims())
      if (!state.spec.requestId && state.spec.cls == ClaimClass::Optional &&
          state.spec.timing == NeedTiming::Immediate) {
        ++refills;
        return false;
      }
    return true;
  };
  spill.serve(Spilling::prompt(1, 1, 3, 16));
  const SpillRequestsSnapshot counts = spill.counts();
  require(spill.events.completedCount == 1 && counts.resident == 1 && counts.spill == 0,
          "fixture: the request did not run Resident");
  require(!refills, "with no Spill lane in service the refused Index runway refill was asked " +
                        std::to_string(refills) + " times in ticks and commands");
}

// A disk-only chain restored into Full and Index pages at the wall keeps the free pages its refused attempt took, and
// the start runs from its cached prefix.
TEST(ARestoreOfTwoFormsKeepsTheFreePagesItTakes) {
  Spilling spill(Spilling::Governed{}, 1024, true, Spilling::Extent{16});
  spill.model.statesOnlyOnDisk();
  // The first turn's chain is written through, its state on the SSD; a critical pass leaves the chain on disk alone.
  spill.serve(Spilling::prompt(1, 1, 40, 1));
  static_cast<void>(test::criticalPass(spill.host.governor));
  // An idle chain that fills two Full extents, no copy of which the SSD cache took: no Full page is free.
  spill.tier.writableFile = false;
  spill.serve(request(3, std::vector<uint32_t>(32 * KvCache::pageTokens, 3), {.output = 1}));
  spill.tier.writableFile = true;
  static_cast<void>(spill.pool.reclaimEmptyExtents(false, std::numeric_limits<uint32_t>::max(), kv::PageForm::Full));
  require(!spill.pool.freePageCount(kv::PageForm::Full) && spill.pool.allocatedExtents(kv::PageForm::Full) == 2,
          "fixture: " + std::to_string(spill.pool.freePageCount(kv::PageForm::Full)) + " free Full pages in " +
              std::to_string(spill.pool.allocatedExtents(kv::PageForm::Full)) + " extents");
  // Room for the Full extent the restore's dense history takes and half an Index extent beyond the Index pages free.
  spill.limit(spill.held() + 1600 + 80);
  const uint64_t idle = spill.held();
  spill.serve(Spilling::prompt(2, 1, 40, 1));
  const auto start = std::ranges::find(spill.events.startIds, 2u);
  const uint32_t matched =
      start == spill.events.startIds.end() ? 0 : spill.events.starts[start - spill.events.startIds.begin()];
  require(spill.events.failedCount == 0 && matched == 40 * KvCache::pageTokens,
          "a start whose chain restores in two forms at the wall did not run from its cached prefix: matched " +
              std::to_string(matched) + " tokens, " + std::to_string(spill.events.failedCount) +
              " failures, idle memory " + std::to_string(idle) + " B");
}

// A Spill prompt preempted past its first checkpoint resumes from its durable prefix, its copies a tick late.
TEST(PreemptedSpillPrefillResumesFromItsDurablePrefix) {
  Spilling spill(Spilling::Governed{}, 1024, true, Spilling::Extent{4}, test::commandShape(KvCache::pageTokens));
  spill.model.memory = &spill.host.memory;
  spill.model.admission = spill.host.governor.allocationAdmission();
  // Each lane's state takes buffers of its own from the governor.
  spill.model.laneFootprintBytes = 1000;
  // Copies started before the tick before this one land now.
  size_t landing = 0;
  const auto tick = [&] {
    for (size_t index = 0; index < landing; ++index)
      if (!spill.tier.transfers[index]->finished && spill.tier.transfers[index]->submitted)
        spill.tier.transfers[index]->ready = true;
    landing = spill.tier.transfers.size();
    static_cast<void>(spill.engine.tick(spill.now++));
  };
  const auto runUntil = [&](const char *message, const std::function<bool()> &done) {
    for (uint32_t step = 0; step < 4000 && !done(); ++step)
      tick();
    require(done(), message);
  };
  spill.engine.submit(Spilling::prompt(1, 1, 200, {.output = 4, .priority = RequestPriority::Background}));
  runUntil("the prompt did not run 130 commands",
           [&] { return spill.model.prefillChunks[1] == 130 && !spill.engine.commandInFlight(); });
  // Room for the Foreground request's states but not for its lane's: that comes only from the prompt, which yields it.
  spill.limit(spill.held() + 200);
  spill.engine.submit(Spilling::prompt(2, 2, 1, {.output = 1, .priority = RequestPriority::Foreground}));
  runUntil("the Foreground request did not run", [&] { return spill.events.usage.contains(2); });
  require(spill.model.suspensions == 1, "the prompt was not suspended for the Foreground start");
  const uint64_t restored = spill.model.restored;
  const uint32_t commands = spill.model.prefillChunks[1];
  spill.limit(Spilling::kGovernedLimitBytes);
  runUntil("the requests did not end", [&] { return idle(spill.engine); });
  require(spill.model.resumptions == 1 && spill.model.restored - restored >= 4096,
          "the preempted prompt did not resume from its durable prefix: it restored " +
              std::to_string(spill.model.restored - restored) + " tokens (resume asked " +
              std::to_string(spill.model.lastRestoredTokens) + "), and ran " +
              std::to_string(spill.model.prefillChunks[1] - commands) + " more prefill commands");
  require(spill.events.failedCount == 0 && spill.events.completedCount == 2 && spill.events.usage.at(1).second == 4,
          "a request failed");
}

// Placement counts no expert store unit: 17 Full pages in 1,000 bytes of room spill beside a 2,000-byte unit.
TEST(PlacementCountsNoExpertStore) {
  Spilling governed(Spilling::Governed{}, 1024, false);
  test::FakeElasticPool experts("experts", governed.host.memory, 2'000, 0, 1, 1, 1);
  static_cast<void>(governed.host.governor.ledger().addPool(experts));
  governed.limit(governed.held() + 1'000);
  governed.serve(Spilling::prompt(1, 1, 16, 1));
  const SpillRequestsSnapshot placed = governed.counts();
  require(placed.resident == 0 && placed.spill == 1 && governed.events.failedCount == 0,
          "a prompt whose Resident KV only the expert store made room for started Resident");
}

// A prompt whose Spill footprint is no smaller than its Resident one starts Resident.
TEST(PlacementNeverSpillsWhenSpillTakesMore) {
  // Resident KV holds 2 pages; the request projects 6, all of which a Spill lane keeps Full.
  Spilling spill(1024, false, 2 * 100);
  spill.serve(Spilling::prompt(1, 1, 5, 1));
  const SpillRequestsSnapshot counts = spill.counts();
  require(counts.resident == 1 && counts.spill == 0 && spill.events.failedCount == 0,
          "a prompt whose Spill footprint is no smaller than its Resident one spilled");
}

// A start may take those extents, so placement prices the floor in full.
TEST(PlacementCountsTheHotFloorIdleExtentsWouldHold) {
  struct Case final {
    uint64_t floor, stale;
    bool spills;
  };
  for (const Case &each : {Case{0, 0, true}, Case{1'000, 0, false}, Case{1'000, 1'000, false}}) {
    Spilling spill(Spilling::Governed{}, 1024, false);
    spill.model.spilledReadFloorBytes = each.floor;
    spill.model.staleHotBytes = each.stale;
    spill.limit(spill.held() + 1'500);
    // Ten pages of prompt and ten of output.
    spill.engine.submit(Spilling::prompt(1, 1, 9, 10 * KvCache::pageTokens));
    spill.runUntil("the prompt did not start",
                   [&] { return std::ranges::find(spill.events.startIds, 1) != spill.events.startIds.end(); });
    const SpillRequestsSnapshot placed = spill.counts();
    spill.limit(Spilling::kGovernedLimitBytes);
    spill.runUntilIdle();
    const std::string name =
        "a " + std::to_string(each.floor) + "-byte hot floor beside " + std::to_string(each.stale) + " idle bytes";
    require(spill.events.failedCount == 0 && spill.events.completedCount == 1, "the prompt with " + name + " failed");
    require(placed.spill == (each.spills ? 1U : 0U) && placed.resident == (each.spills ? 0U : 1U),
            "the prompt with " + name + (each.spills ? " started Resident" : " spilled"));
  }
}

// An admission that changes the ledger places the next candidate again: of two that fit one at a time one spills.
TEST(AnAdmissionPlacesTheNextCandidateAgain) {
  Spilling spill(Spilling::Governed{}, 1024, false);
  spill.limit(spill.held() + 2'500);
  spill.engine.submit(Spilling::prompt(1, 1, 16, 1));
  spill.engine.submit(Spilling::prompt(2, 2, 16, 1));
  spill.runUntil("the prompts did not start", [&] {
    const SpillRequestsSnapshot started = spill.counts();
    return started.resident + started.spill == 2;
  });
  spill.limit(Spilling::kGovernedLimitBytes);
  spill.runUntilIdle();
  const SpillRequestsSnapshot counts = spill.counts();
  require(counts.resident == 1 && counts.spill == 1 && spill.events.failedCount == 0,
          "a candidate started on a placement made before another start took its lane: " +
              std::to_string(counts.resident) + " Resident, " + std::to_string(counts.spill) + " Spill");
}

// Placement counts the idle state buffers a start frees: 17 Full pages fit 1,500 bytes of room beside 1,000 idle bytes.
TEST(PlacementCountsIdleStateBuffers) {
  Spilling spill(Spilling::Governed{}, 1024, false);
  spill.host.memory.hold("states", 1'000);
  spill.model.heldStateBytes += 1'000;
  spill.model.reclaimableIdleStateBytes = 1'000;
  spill.limit(spill.held() + 1'500);
  spill.engine.submit(Spilling::prompt(1, 1, 16, 1));
  spill.runUntil("the prompt did not start", [&] {
    const SpillRequestsSnapshot started = spill.counts();
    return started.resident + started.spill == 1;
  });
  spill.limit(Spilling::kGovernedLimitBytes);
  spill.runUntilIdle();
  const SpillRequestsSnapshot counts = spill.counts();
  require(counts.resident == 1 && counts.spill == 0 && spill.events.failedCount == 0,
          "a prompt the room held beside the idle state buffers spilled");
}

// Their states are on the SSD and their KV only in memory, too short for the copy ahead. The starts the host refuses
// have it written and wait, so that every next turn finds its whole prefix.
TEST(AnExchangeWritesTheKvOfConversationsBetweenTurnsWhereRequestsMaySpill) {
  Spilling spill{
      4'096, false,         0, 32'000, Spilling::Extent{16}, {}, {.limitBytes = Spilling::kGovernedLimitBytes},
      true,  {.count = 512}};
  spill.model.restoreControl->ready = true;
  // The twelve conversations' KV, 19,200 bytes, pays for three lanes, their prompts and the first lane's growth.
  spill.model.laneFootprintBytes = 3'200;
  spill.model.statesLacked = uncounted;
  spill.model.offloadTier = OffloadControl::landing();
  std::vector<EngineRequest> old;
  for (uint32_t id = 10; id < 22; ++id) {
    old.push_back(Spilling::prompt(id, id, 16, 1));
    spill.serve(old.back());
  }
  // Their states leave RAM through their writes; their KV stays, with no copy.
  for (int step = 0; step < 64 && spill.cache.snapshot().stateCache.bytes; ++step) {
    static_cast<void>(test::stateStep(spill.cache));
    static_cast<void>(spill.cache.pollTransfers());
  }
  const auto found = [&] {
    return std::ranges::all_of(old, [&](const EngineRequest &each) {
      return spill.cache.probe(each.prompt, {}).cachedTokens() == 16 * KvCache::pageTokens;
    });
  };
  require(!spill.cache.snapshot().stateCache.bytes && found() && spill.tier.writes.empty(),
          "the conversations did not rest with their states on the SSD and their KV in memory alone");
  spill.decode(Spilling::prompt(1, 1, 1, 600));
  spill.host.setPressure(MemoryPressure::Warning);
  for (uint32_t id = 2; id <= 4; ++id)
    spill.engine.submit(Spilling::prompt(id, id, 1, 200));
  const auto together = [&] { return spill.engine.snapshot().scheduler.decodeBatchesByWidth[3] > 0; };
  for (int tick = 0; tick < 1'000 && !together(); ++tick) {
    static_cast<void>(spill.engine.tick(spill.now++));
    spill.tier.complete();
  }
  const SpillRequestsSnapshot placed = spill.counts();
  require(together(),
          "the four lanes never decoded together: " + std::to_string(spill.events.startIds.size() - old.size()) +
              " of 4 started, with " + std::to_string(spill.tier.writes.size()) + " KV writes");
  require(placed.spill == 0 && placed.converted == 0, "a start spilled or converted where its exchange could pay");
  require(found(), "a start's exchange dropped the KV of a conversation between two turns");
  require(!spill.tier.writes.empty(), "the starts were paid without a write of the conversations' KV");
  spill.host.setPressure(MemoryPressure::Normal);
  spill.runUntilIdle();
  require(spill.events.failedCount == 0 && spill.events.completedCount == 16 && found(),
          "a request failed, or a conversation lost its prefix after the warning");
}

// Each decides a case of its own in a room of 15.5 extents.
TEST(PlacementCountsWholeExtentsAndTheLanesStates) {
  constexpr uint64_t extent = 256 * FlashNextLanes::kPages.fullBytes;
  constexpr uint64_t laneStates = 118'751'232;
  struct Case final {
    uint32_t pages;
    uint64_t states;
    bool spills;
  };
  // 15 whole extents beside the states; 15.25 extents of pages without them; 14 and the states.
  for (const Case &each : {Case{3'839, laneStates, true}, Case{3'903, 0, true}, Case{3'583, laneStates, false}}) {
    Spilling spill{
        16'384, false, 0, 200'000, Spilling::Extent{256}, {}, {.limitBytes = 4ULL << 30}, true, FlashNextLanes::kPages};
    spill.model.laneFootprintBytes = each.states;
    spill.host.memory.hold("limit", (4ULL << 30) - spill.held() - 31 * extent / 2);
    spill.engine.submit(Spilling::prompt(1, 1, each.pages, 1));
    spill.runUntil("the prompt did not start",
                   [&] { return std::ranges::find(spill.events.startIds, 1) != spill.events.startIds.end(); });
    const SpillRequestsSnapshot placed = spill.counts();
    spill.model.decodeFinishes = true;
    spill.runUntilIdle();
    const std::string name =
        std::to_string(each.pages) + " pages beside " + std::to_string(each.states) + " B of states";
    require(spill.events.failedCount == 0 && spill.events.completedCount == 1, "a prompt of " + name + " failed");
    require(placed.spill == (each.spills ? 1U : 0U) && placed.resident == (each.spills ? 0U : 1U),
            "a prompt of " + name + (each.spills ? " started Resident" : " spilled"));
  }
}

// The states a claim evicts refill the lane's buffers that the start took before any of them frees memory.
TEST(PlacementCountsTheLanesBuffersAStartTakesFromThePool) {
  constexpr uint64_t lane = 128, state = 64, shortRoom = 1'100;
  for (const uint64_t room : {shortRoom, shortRoom + lane}) {
    Spilling spill(Spilling::Governed{}, 1024, false, Spilling::Extent{4}, test::commandShape(KvCache::pageTokens));
    spill.model.laneFootprintBytes = lane;
    spill.model.decodeFinishes = true;
    for (uint32_t each = 2; each < 5; ++each) {
      spill.serve(Spilling::prompt(each, each, 3, 1));
    }
    require(spill.model.pooledLaneBytes == lane && spill.host.memory.held("states") == lane + 3 * state,
            "the conversations did not leave a lane's buffers and three states");
    spill.limit(spill.held() + room);
    spill.engine.submit(Spilling::prompt(1, 1, 20, 1));
    spill.runUntil("the prompt did not start",
                   [&] { return std::ranges::find(spill.events.startIds, 1) != spill.events.startIds.end(); });
    const SpillRequestsSnapshot placed = spill.counts();
    spill.runUntilIdle();
    const std::string name = "the prompt in room for " + std::to_string(room) + " B";
    require(spill.events.failedCount == 0 && spill.events.completedCount == 4, name + " failed");
    require(placed.spill == (room == shortRoom ? 1U : 0U),
            name + (room == shortRoom ? " started Resident" : " spilled"));
  }
}

// The start takes the lane's buffers its last turn left and evicts no state; only idle buffers beyond those are room.
TEST(PlacementCountsANextTurnsStartAtWhatItAllocates) {
  constexpr uint64_t lane = 128, state = 64;
  for (const uint64_t idle : {uint64_t{0}, lane})
    for (const bool fits : {false, true}) {
      Spilling spill(Spilling::Governed{}, 1024, false, Spilling::Extent{4}, test::commandShape(KvCache::pageTokens));
      spill.model.laneFootprintBytes = lane;
      spill.model.decodeFinishes = true;
      spill.serve(Spilling::prompt(2, 2, 3, 1));
      require(spill.model.pooledLaneBytes == lane && spill.host.memory.held("states") == lane + state,
              "the first turn did not leave a lane's buffers and its state");
      spill.host.memory.hold("states", idle);
      spill.model.heldStateBytes += idle;
      spill.model.reclaimableIdleStateBytes = idle;
      spill.limit(spill.held() + 20 * spill.pool.bytesPerPage() - (fits ? 0 : state));
      spill.engine.submit(Spilling::prompt(1, 2, 20, 1));
      spill.runUntil("the next turn did not start",
                     [&] { return std::ranges::find(spill.events.startIds, 1) != spill.events.startIds.end(); });
      const SpillRequestsSnapshot placed = spill.counts();
      spill.runUntilIdle();
      const std::string name =
          std::string(fits ? "the next turn in room for its pages" : "the next turn short of room for its pages") +
          (idle ? " beside idle buffers" : "");
      require(spill.events.failedCount == 0 && spill.events.completedCount == 2, name + " failed");
      require(placed.spill == (fits ? 0U : 1U), name + (fits ? " spilled" : " started Resident"));
    }
}

// In whole extents past the free pages, as the claims of both take them.
TEST(PlacementCountsTheLanesGrowthInTheSameExtents) {
  constexpr uint64_t shortRoom = 4'600;
  for (const uint64_t room : {shortRoom, uint64_t{4'800}}) {
    Spilling spill(Spilling::Governed{}, 1024, false);
    spill.model.time(test::passingTarget());
    spill.engine.submit(Spilling::prompt(3, 3, 7, {.output = 200, .deadline = 1e9}));
    spill.runUntil("the lane did not decode",
                   [&] { return spill.events.outputs.contains(3) && !spill.engine.commandInFlight(); });
    require(spill.pool.freePageCount(kv::PageForm::Full) == 0, "the lane left free pages");
    spill.limit(spill.held() + room);
    spill.engine.submit(Spilling::prompt(1, 1, 39, 1));
    spill.runUntil("the prompt did not start", [&] {
      const SpillRequestsSnapshot started = spill.counts();
      return started.resident + started.spill == 2;
    });
    const SpillRequestsSnapshot placed = spill.counts();
    spill.limit(Spilling::kGovernedLimitBytes);
    spill.model.decodeFinishes = true;
    spill.runUntilIdle();
    require(spill.events.failedCount == 0, "a request failed");
    require(room == shortRoom ? placed.spill == 1 : placed.resident == 2,
            "beside a lane's growth, a prompt in room for " + std::to_string(room) + " B " +
                (room == shortRoom ? "started Resident" : "spilled"));
  }
}

// Placement needs only the KV its restored chain does not hold in memory, and counts that chain as no room: a cached
// follow-up starts Resident, uncached or past the room it spills.
TEST(PlacementCountsTheChainItRestoresInMemory) {
  for (const bool cached : {true, false}) {
    Spilling spill(1024, false, 60 * 100, 0, {4}, {}, {.limitBytes = Spilling::kGovernedLimitBytes}, true);
    if (cached) {
      spill.serve(Spilling::prompt(1, 1, 32, 1));
    }
    spill.limit(spill.held() + 26 * 100);
    spill.engine.submit(Spilling::prompt(2, 1, 36, 1));
    spill.runUntil("the turn did not start",
                   [&] { return std::ranges::find(spill.events.startIds, 2) != spill.events.startIds.end(); });
    const SpillRequestsSnapshot counts = spill.counts();
    if (cached)
      require(counts.resident == 2 && counts.spill == 0 && spill.events.starts.back() == 32 * KvCache::pageTokens,
              "a follow-up turn spilled though the chain it restored held its first 32 pages in memory");
    else
      require(counts.resident == 0 && counts.spill == 1,
              "a prompt with nothing cached started Resident beside room for less than its projection");
    spill.cancel({2});
  }
  {
    Spilling spill(1024, false, 60 * 100, 0, {4}, {}, {.limitBytes = Spilling::kGovernedLimitBytes}, true);
    auto states = std::make_shared<OffloadControl>();
    states->ready = true;
    spill.model.offloadTier = states;
    spill.serve(Spilling::prompt(1, 1, 32, 1));
    const EngineRequest turn = Spilling::prompt(2, 1, 56, 1);
    const CacheProbe probe = spill.cache.probe(turn.prompt, {});
    require(probe.restoredChain().size() == 32, "the follow-up turn did not find its first 32 pages cached");
    const uint64_t point = probe.restoredChain().back();
    PersistStatus written = spill.cache.persist(point);
    for (int step = 0; step < 8 && written != PersistStatus::Durable; ++step) {
      spill.tier.complete();
      static_cast<void>(spill.cache.pollTransfers());
      written = spill.cache.persist(point);
    }
    require(written == PersistStatus::Durable, "the chain's point was not written ahead");
    spill.limit(spill.held() + 20 * 100);
    spill.engine.submit(turn);
    spill.runUntil("the turn did not start",
                   [&] { return std::ranges::find(spill.events.startIds, 2) != spill.events.startIds.end(); });
    const SpillRequestsSnapshot counts = spill.counts();
    require(counts.resident == 1 && counts.spill == 1 && counts.converted == 0,
            "a follow-up turn started Resident on the room its own chain's copies would free");
    spill.cancel({2});
  }
}

// Engine::reserveReads forwards prefill total rows so short spilled continuations can reserve the hot block cache.
TEST(ShortSpilledContinuationPassesPrefillRowsToReserveSpilledReads) {
  Spilling spill(256, true);
  // Turn 1 spills 16 pages (512 tokens) to the tier.
  spill.serve(Spilling::prompt(1, 1, 16, 1));
  spill.model.spilledReadNeeds.clear();
  // Turn 2 continues turn 1 with 12 new tokens (short continuation <= 64 rows).
  std::vector<uint32_t> shortTurn(16 * KvCache::pageTokens + 12, 1);
  spill.serve(request(2, std::move(shortTurn), {.output = 2, .deadline = 1e9}));
  bool sawShortPrefill = false, sawDecode = false;
  for (const auto &[id, need] : spill.model.spilledReadNeeds) {
    if (id != 2) continue;
    if (need.kind == WorkKind::Prefill && need.rows == 12) sawShortPrefill = true;
    if (need.kind == WorkKind::Decode && need.rows == 0) sawDecode = true;
  }
  require(sawShortPrefill && sawDecode,
          "short spilled continuation did not forward prefill row count (12) and decode row count (0)");
  spill.model.spilledReadNeeds.clear();
  // Turn 3 continues turn 1 with 96 new tokens (> 64 rows, long prefill).
  std::vector<uint32_t> longTurn(16 * KvCache::pageTokens + 96, 1);
  spill.serve(request(3, std::move(longTurn), {.output = 1, .deadline = 1e9}));
  const bool sawLongPrefill = std::ranges::any_of(spill.model.spilledReadNeeds, [](const auto &entry) {
    return entry.first == 3 && entry.second.kind == WorkKind::Prefill && entry.second.rows == 96;
  });
  require(sawLongPrefill, "long spilled continuation did not forward prefill row count (96)");
}

} // namespace
