// The scheduler (engine::Scheduler): its phases, decode commands and debt,
// and the prefill rules: grouping, passes sized from the last command's
// time, cuts from the commands' cost line, the per-layer pair bound, the
// units by what sized them, joins, order and aging, a
// higher priority abandoning a command between its passes, and a starved
// lane's promotion through its command's passes. Prefill targets are the
// fakes' fitted profiles (TimingProfile.cpp).

#include "TestChecks.hpp"
#include "TestRegistry.hpp"
#include "TimingProfile.hpp"
#include "engine/Scheduler.hpp"
#include "metal/abi/ExecutionGeometry.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace splash;
using namespace splash::engine;

namespace {

using test::rejects;
using test::require;

constexpr uint32_t kChunk = model::ExecutionLimits::prefillTokenBudget;
constexpr uint32_t kPageTokens = SPLASH_TARGET_KV_BLOCK_TOKENS;
// A command cuts a prompt after whole attention tiles of its rows, or at its
// end (Scheduler.cpp's kTileRows).
constexpr uint32_t kTileRows = SPLASH_ATTENTION_TILE_ROWS;
constexpr double kGap = 500.0;
constexpr double kDecodeShare = SchedulerConfig{}.decodeShare;
// The time later arrivals' turns, a prefill command of a request's priority
// and the decode cycles before it, take from it before it is overdue
// (Scheduler::overdueAfter): for each other lane of a full batch, of a runtime
// of `lanes` lanes, seven at most (Scheduler::kOvertakeLanes), a unit of `gap`
// and the decode it owes, or where longer, up to two minutes, what the `rest`
// of its own prompt takes to prefill.
constexpr double overdueAfter(uint32_t lanes = model::ExecutionLimits::defaultLanes, double decodeShare = 0.0,
                              double gap = kGap, double rest = 0.0) {
  const uint32_t others = std::min(lanes, Scheduler::kOvertakeLanes) - 1;
  return std::max(others * gap * (1.0 + decodeShare),
                  std::min(others * rest, Scheduler::kMostOvertakenMilliseconds));
}
// A G no prompt of these tests takes as long as to prefill, where a test
// counts the turns before one is overdue: its unit, then, is what they count.
constexpr double kLongGap = 60'000.0;

uint32_t wholeTiles(uint32_t rows) { return (rows + kTileRows - 1) / kTileRows * kTileRows; }

model::CommandLimits limits(uint32_t commandRows = kChunk, uint32_t passes = 1, uint32_t indexPageLanes = 1,
                            uint64_t attentionPairs = std::numeric_limits<uint64_t>::max(),
                            uint32_t lanes = model::ExecutionLimits::defaultLanes) {
  return {.commandRows = commandRows,
          .layers = passes,
          .maximumPasses = passes,
          .lanesPastChunk = 1,
          .lanes = lanes,
          .indexPageLanes = indexPageLanes,
          .attentionPairs = attentionPairs};
}

// The limits the target reports: whether its experts stream, and its Neural
// Engine split's least rows, are the profile's.
model::CommandLimits reported(const test::TimingProfile &profile, model::CommandLimits commandLimits) {
  commandLimits.streamsWeights = test::streamsExperts(profile);
  commandLimits.minimumUnitRows = profile.splitRows ? profile.splitRows : 1u;
  return commandLimits;
}

RequestSpec request(uint64_t id, uint32_t prompt, RequestPriority priority = RequestPriority::Normal) {
  return {id, priority, prompt};
}

// The turnarounds u the pass tests run at (TimingProfile.cpp: the profiles'
// 60 ms is the middle one).
constexpr std::array<double, 3> kTurnarounds{5.0, 60.0, 150.0};

test::TimingProfile withTurnaround(const test::TimingProfile &profile, double turnaround) {
  test::TimingProfile result = profile;
  result.turnaroundMilliseconds = turnaround;
  return result;
}

std::vector<test::TimingProfile> atEveryTurnaround(std::initializer_list<const test::TimingProfile *> profiles) {
  std::vector<test::TimingProfile> result;
  for (const test::TimingProfile *profile : profiles)
    for (const double turnaround : kTurnarounds)
      result.push_back(withTurnaround(*profile, turnaround));
  return result;
}

// The profile with its Neural Engine split off (--disable-ane): every row
// at the GPU alone's time.
test::TimingProfile withoutSplit(const test::TimingProfile &profile) {
  test::TimingProfile result = profile;
  result.splitRows = 0;
  return result;
}

std::string at(const test::TimingProfile &profile) {
  return std::string(profile.name) + " at u " + std::to_string(int(profile.turnaroundMilliseconds)) + " ms";
}

// A target, its scheduler and what the engine gives the scheduler: the
// lanes' shapes, the lanes left out, the command between its passes, which
// run() keeps as the engine's PassCommand does, for admission the starts
// restoring their prefix, and for planning the starts admission left waiting
// with a lane free for them or a lower priority's to take. Commands take the
// profile's time on a clock.
class Sim {
public:
  explicit Sim(const test::TimingProfile &profile, model::CommandLimits commandLimits = limits(),
               double decodeShare = kDecodeShare, std::function<double()> residentShare = {}, double gap = kGap)
      : work(profile, std::move(residentShare)), commandLimits(reported(profile, commandLimits)),
        scheduler({.decodeShare = decodeShare, .decodeGapMilliseconds = gap}, this->commandLimits, work) {}

  test::TimedWork work;
  model::CommandLimits commandLimits;
  Scheduler scheduler;
  std::vector<LaneShape> shapes;
  std::vector<uint64_t> excluded;
  std::optional<PassProgress> passes;
  std::vector<PrefillAdmission> restoring, waiting;
  // The lanes left out that wait for memory on its way back.
  std::vector<uint64_t> landing;
  double now = 0.0;

  [[nodiscard]] PlanInputs in() const {
    return {excluded, shapes, passes ? &*passes : nullptr, restoring, waiting, landing, now};
  }
  [[nodiscard]] std::optional<BatchPlan> next() const { return scheduler.next(in()); }
  [[nodiscard]] BatchPlan plan() const {
    const std::optional<BatchPlan> result = next();
    require(result.has_value(), "the scheduler planned nothing");
    return *result;
  }
  // A resident prefill lane at `position` with `remaining` rows to go, and a
  // decoding lane.
  void lane(uint64_t id, uint32_t position, uint32_t remaining, RequestPriority priority = RequestPriority::Normal) {
    scheduler.submit(request(id, position + remaining, priority));
    scheduler.resourcesReady(id, position);
  }
  void decoder(uint64_t id, RequestPriority priority = RequestPriority::Normal) {
    scheduler.submit(request(id, 1, priority));
    scheduler.resourcesReady(id, 1);
  }
  void shape(uint64_t id, uint32_t indexPages, bool gainsIndexPages = false) {
    std::erase_if(shapes, [id](const LaneShape &shape) { return shape.requestId == id; });
    shapes.push_back({.requestId = id, .indexPages = indexPages, .gainsIndexPages = gainsIndexPages});
  }
  [[nodiscard]] std::vector<model::PrefillLane> lanes(std::span<const BatchItem> items) const {
    std::vector<model::PrefillLane> result;
    for (const BatchItem &item : items) {
      const auto found = std::ranges::find(shapes, item.requestId, &LaneShape::requestId);
      result.push_back({item.promptOffset, item.tokenCount, found == shapes.end() ? 0 : found->indexPages});
    }
    return result;
  }
  // Runs `plan` as the engine does, its time the profile's (times `scale`,
  // its sample as `sampled` leaves it): a prefill's lanes consume their rows
  // at its last pass, a decode's commit eight tokens each.
  double run(const BatchPlan &plan, double scale = 1.0) {
    // A plan that supersedes the command between its passes abandons it
    // first (Engine::tick).
    if (scheduler.abandonsPasses(plan, in()))
      abandon(true);
    scheduler.commit(plan, in());
    if (plan.kind == WorkKind::Prefill && plan.passes > 1 && !plan.pass)
      passes = PassProgress{.plan = plan, .priority = scheduler.priority(plan.items.front().requestId)};
    test::CommandTimes times;
    std::vector<StepResult> results;
    const bool last = plan.pass + 1 == plan.passes;
    if (plan.kind == WorkKind::Prefill) {
      times = work.times(lanes(plan.items), plan.layer, plan.passes - plan.pass);
      for (const BatchItem &item : plan.items)
        results.push_back({item.requestId, last ? item.tokenCount : 0, false, DecodeStage::Regular});
    } else {
      times = test::decodeTimes(work.profile(), plan.width(), plan.width() * 8, work.residentShare(), 0);
      for (const BatchItem &item : plan.items)
        results.push_back({item.requestId, 0, false, DecodeStage::Regular, 8});
    }
    times.wallMilliseconds *= scale;
    model::CommandSample sample = test::sampleOf(times);
    if (sampled)
      sampled(sample, plan);
    now += times.wallMilliseconds;
    scheduler.complete(plan, results, sample, now);
    if (plan.kind == WorkKind::Prefill && passes) {
      if (last) {
        passes.reset();
      } else {
        passes->plan = scheduler.nextPass(passes->plan);
      }
    }
    return times.wallMilliseconds;
  }
  double step(double scale = 1.0) { return run(plan(), scale); }
  std::function<void(model::CommandSample &, const BatchPlan &)> sampled;
  // Abandons the command between its passes, as PassCommand::yield does.
  void abandon(bool superseded = false) {
    scheduler.abandoned(*passes, superseded);
    passes.reset();
  }
};

// A dense 27B target of one chunk a command.
class DenseSim final : public Sim {
public:
  explicit DenseSim(double decodeShare = 0.0, uint32_t lanes = model::ExecutionLimits::defaultLanes,
                    double gap = kGap)
      : Sim(test::kDense27B, limits(kChunk, 1, 1, std::numeric_limits<uint64_t>::max(), lanes), decodeShare, {},
            gap) {}
};

// The time a contended unit is cut to where `plan` starts: G, or where longer
// the time the floor's rows (Scheduler::kFloorRows), at most the `left` of the
// leader's prompt, take there. A unit takes at most a tenth past it.
double unitTime(const Sim &sim, const BatchPlan &plan, uint32_t left = std::numeric_limits<uint32_t>::max()) {
  const model::PrefillLane floor{.position = plan.items[0].promptOffset,
                                 .rows = std::min(Scheduler::kFloorRows, left)};
  return std::max(kGap, sim.work.times({&floor, 1}, 0, 1).wallMilliseconds);
}

uint32_t rowsOf(const BatchPlan &plan) {
  uint32_t rows = 0;
  for (const BatchItem &item : plan.items)
    rows += item.tokenCount;
  return rows;
}

void completeDecode(Sim &sim, bool finished = false) {
  const BatchPlan plan = sim.plan();
  require(plan.kind == WorkKind::Decode, "expected a decode command");
  sim.scheduler.commit(plan, sim.in());
  std::vector<StepResult> results;
  for (const BatchItem &item : plan.items)
    results.push_back({item.requestId, 0, finished, DecodeStage::Regular, 1});
  sim.scheduler.complete(plan, results, {.wallMilliseconds = 50.0}, sim.now);
}

// Commits a prefill unit and completes it in `sample`'s time, its lanes
// consuming their rows at its last pass.
void completePrefill(Sim &sim, const BatchPlan &plan, const model::CommandSample &sample = {}) {
  require(plan.kind == WorkKind::Prefill, "expected a prefill command");
  sim.scheduler.commit(plan, sim.in());
  std::vector<StepResult> results;
  for (const BatchItem &item : plan.items)
    results.push_back(
        {item.requestId, plan.pass + 1 == plan.passes ? item.tokenCount : 0, false, DecodeStage::Regular});
  sim.scheduler.complete(plan, results, sample, sim.now);
}

// Rounds that measure turns' commands: an 8K prefix, then a 300-row turn on
// it alone and two together, each leaving at its first token.
void measureTurns(Sim &sim) {
  struct Round final {
    uint32_t position, rows, turns;
  };
  uint64_t id = 1000;
  for (const Round round : {Round{0, 8192, 1}, Round{8192, 300, 1}, Round{8192, 300, 2}}) {
    std::vector<uint64_t> waiting;
    for (uint32_t turn = 0; turn < round.turns; ++turn) {
      sim.lane(id, round.position, round.rows);
      waiting.push_back(id++);
    }
    while (!waiting.empty()) {
      sim.step();
      std::erase_if(waiting, [&](uint64_t lane) {
        if (sim.scheduler.phase(lane) == Phase::Prefill)
          return false;
        sim.scheduler.cancel(lane);
        sim.scheduler.remove(lane);
        return true;
      });
    }
  }
}

// Lane 1 decodes beside lane 2's long prompt: a decode command, then a
// prefill unit of 500 ms, which owes decode its share of that.
void runContendedPrefill(Sim &sim) {
  sim.decoder(1);
  sim.lane(2, 0, 20'000);
  completeDecode(sim);
  const BatchPlan prefill = sim.plan();
  require(prefill.kind == WorkKind::Prefill && prefill.items[0].requestId == 2,
          "the long prompt did not follow the first decode command");
  completePrefill(sim, prefill, {.wallMilliseconds = 500.0});
}

// Prefills a constrained request's prompt, whose end waits for the mask of
// its first token.
void awaitFirstMask(Sim &sim, uint64_t id) {
  BatchPlan prompt = sim.plan();
  require(prompt.kind == WorkKind::Prefill && prompt.width() == 1 && prompt.items[0].requestId == id,
          "expected the constrained prompt");
  while (prompt.pass + 1 < prompt.passes) {
    sim.run(prompt);
    prompt = sim.plan();
  }
  sim.scheduler.commit(prompt, sim.in());
  const std::array result{StepResult{id, prompt.items[0].tokenCount, false, DecodeStage::ApplyInitialMask}};
  sim.scheduler.complete(prompt, result, {}, sim.now);
  sim.passes.reset();
  require(sim.scheduler.phase(id) == Phase::WaitingMask, "a constrained prompt did not wait for its first mask");
}

// --- Phases, decode and debt -------------------------------------------------------------------------------

// A decode command of the ready lanes, whose cycle nothing bounds where no
// prefill waits.
void testRealDecodeWidths() {
  for (uint32_t width = 1; width <= 4; ++width) {
    DenseSim sim;
    for (uint32_t lane = 0; lane < width; ++lane)
      sim.decoder(lane + 1);
    const BatchPlan plan = sim.plan();
    require(plan.kind == WorkKind::Decode && plan.width() == width && rowsOf(plan) == 0 &&
                std::isinf(plan.cycleBoundMilliseconds),
            "ready decode width was delayed or rewritten, or its cycle bounded with no prefill waiting");
    sim.run(plan);
    require(sim.scheduler.snapshot().decodeBatchesByWidth[width - 1] == 1,
            "decode width counter did not record the real command");
  }
}

void testRejectedCommitCountsNothing() {
  DenseSim sim;
  sim.decoder(1);
  sim.decoder(2);
  const BatchPlan stale = sim.plan();
  sim.scheduler.cancel(2);
  rejects([&] { static_cast<void>(sim.scheduler.commit(stale, sim.in())); },
          "batch no longer matches scheduler state", "a commit of a cancelled request's batch was accepted");
  require(sim.scheduler.snapshot().decodeBatches == 0, "rejected commit incremented decode counters");
  completeDecode(sim);
  require(sim.scheduler.snapshot().decodeBatches == 1, "the remaining request's decode was not counted");
}

// A decode takes the runtime's lanes, two, the default's four or the most,
// and the next takes the requests the last left out first. The lanes run on a
// profile that measured decode up to the most lanes (the 27B's ends at four).
void testDecodeLanesRotate() {
  for (const uint32_t lanes : {2U, model::ExecutionLimits::defaultLanes, model::ExecutionLimits::maximumBatchWidth}) {
    Sim sim(test::k48GQwen4, limits(kChunk, 1, 1, std::numeric_limits<uint64_t>::max(), lanes), 0.0);
    for (uint64_t id = 1; id <= lanes + 2; ++id)
      sim.decoder(id);
    const BatchPlan first = sim.plan();
    require(first.kind == WorkKind::Decode && first.width() == lanes,
            "the first decode did not take the runtime's " + std::to_string(lanes) + " lanes");
    sim.run(first);
    const BatchPlan second = sim.plan();
    require(second.width() == lanes && second.items[0].requestId == lanes + 1 &&
                second.items[1].requestId == lanes + 2,
            "decode did not prioritize lanes omitted by the previous batch");
  }
}

void testMaskAfterEachToken() {
  DenseSim sim;
  sim.lane(1, 0, 1);
  awaitFirstMask(sim, 1);
  for (uint32_t token = 0; token < 3; ++token) {
    require(sim.scheduler.phase(1) == Phase::WaitingMask, "decoded before the next mask arrived");
    sim.scheduler.maskReady(1);
    const auto plan = sim.plan();
    require(plan.decodeStage == DecodeStage::ApplyInitialMask, "lost a one-row selection mask");
    sim.scheduler.commit(plan, sim.in());
    const bool last = token == 2;
    const auto stage = last ? DecodeStage::Regular : DecodeStage::ApplyInitialMask;
    const std::array selected{StepResult{1, 0, last, stage, 1}};
    sim.scheduler.complete(plan, selected, {}, sim.now);
  }
  require(sim.scheduler.phase(1) == Phase::Completed, "final mask left the lane waiting");
}

void testMaskStagesNeverMix() {
  DenseSim sim;
  sim.lane(1, 0, 1);
  sim.lane(2, 0, 1);
  const BatchPlan prompts = sim.plan();
  require(prompts.kind == WorkKind::Prefill && prompts.width() == 2, "constrained prompts did not form one prefill");
  sim.scheduler.commit(prompts, sim.in());
  const std::array promptResults{StepResult{1, 1, false, DecodeStage::ApplyInitialMask},
                                 StepResult{2, 1, false, DecodeStage::ApplyInitialMask}};
  sim.scheduler.complete(prompts, promptResults, {}, sim.now);
  sim.scheduler.maskReady(1);
  const BatchPlan initial = sim.plan();
  require(initial.width() == 1 && initial.items[0].requestId == 1 &&
              initial.decodeStage == DecodeStage::ApplyInitialMask,
          "a ready first mask did not get its selection plan");
  sim.scheduler.commit(initial, sim.in());
  const std::array selected{StepResult{1, 0, false, DecodeStage::Regular}};
  sim.scheduler.complete(initial, selected, {}, sim.now);
  sim.scheduler.maskReady(2);
  const BatchPlan other = sim.plan();
  require(other.width() == 1 && other.items[0].requestId == 2 && other.decodeStage == DecodeStage::ApplyInitialMask,
          "a first token's selection mixed with a drafting lane");
}

void testPrefillAndDecodeAlternateWithoutStarvation() {
  DenseSim sim;
  sim.decoder(1);
  sim.lane(2, 0, 10'000);
  require(sim.plan().kind == WorkKind::Decode, "decode did not retain the first ready command");
  completeDecode(sim);
  const BatchPlan prefill = sim.plan();
  require(prefill.kind == WorkKind::Prefill && prefill.items[0].requestId == 2,
          "continuous decode starved a newly admitted prefill");
  sim.run(prefill);
  require(sim.plan().kind == WorkKind::Decode, "prefill did not yield the next command back to decode");
}

// Lane 1 decodes beside lane 2's long prompt: one decode command, then one
// prefill unit of 500 ms owes half of it at a share of 0.5.
void testDecodeRepaysItsShareOfContendedPrefill() {
  for (const double share : {0.0, 0.5}) {
    DenseSim sim(share);
    sim.decoder(1);
    sim.lane(2, 0, 20'000);
    completeDecode(sim);
    const BatchPlan prefill = sim.plan();
    sim.scheduler.commit(prefill, sim.in());
    std::vector<StepResult> results;
    for (const BatchItem &item : prefill.items)
      results.push_back({item.requestId, prefill.pass + 1 == prefill.passes ? item.tokenCount : 0, false,
                         DecodeStage::Regular});
    sim.scheduler.complete(prefill, results, {.wallMilliseconds = 500.0}, sim.now);
    for (uint32_t step = 0; step < (share > 0.0 ? 5u : 1u); ++step)
      completeDecode(sim);
    require(sim.plan().kind == WorkKind::Prefill, "decode did not return the next command once its share was repaid");
  }
}

// Lanes left out of a plan are not planned; a prefill owes nothing to the
// decoders it was planned without.
void testExcludedLanesAreNotPlanned() {
  DenseSim sim(0.5);
  sim.decoder(1);
  sim.decoder(2);
  sim.lane(3, 0, 20'000);
  sim.excluded = {1};
  const BatchPlan decode = sim.plan();
  require(decode.kind == WorkKind::Decode && decode.width() == 1 && decode.items[0].requestId == 2,
          "a decode plan included a lane left out of it");
  sim.excluded = {1, 2};
  const BatchPlan prefill = sim.plan();
  require(prefill.kind == WorkKind::Prefill && prefill.items[0].requestId == 3,
          "the prefill did not run while every decoder was left out");
  sim.run(prefill);
  sim.excluded.clear();
  completeDecode(sim);
  require(sim.plan().kind == WorkKind::Prefill, "a prefill owed decode time to decoders it was planned without");
}

// Decoder 1 beside prompt 2 after a unit of the prompt that took `unit` ms and ended at `end`, which owes the decoder
// decode time: the decoder's memory is on its way back from then, as a lane's copies are after its conversion to
// Spill.
void awaitMemoryAfterAUnit(Sim &sim, double unit, double end) {
  sim.decoder(1);
  sim.lane(2, 0, 200'000);
  completeDecode(sim);
  sim.now = end;
  completePrefill(sim, sim.plan(), {.wallMilliseconds = unit});
  sim.excluded = sim.landing = {1};
}

// A decoder left out as its memory lands is owed its share as one that decodes: after a unit, which owes it half its
// time, the next unit waits for it until the unit has ended for as long as it took, so that the decoder runs once the
// memory lands within that time, past the debt too, and the unit runs at the end of that time whatever the memory
// takes, at the very time the scheduler gives, the engine's wakeup (472.1 ms past 741,483.8 s as past 1 s). The time
// waited works the debt off: after the decoder's one command the unit runs. A decoder that decoded since the unit
// holds nothing.
void testADecoderWhoseMemoryLandsHoldsTheNextUnitForAUnit() {
  {
    DenseSim sim(0.5);
    awaitMemoryAfterAUnit(sim, 500.0, 1'000.0);
    require(!sim.next() && sim.scheduler.waitsUntil(sim.in()) == 1'500.0,
            "the next unit did not wait for the decoder whose memory lands, for the time the last unit took");
    sim.now = 1'400.0;
    require(!sim.next() && sim.scheduler.waitsUntil(sim.in()) == 1'500.0,
            "the next unit ran once its debt had passed, before the time the last unit took");
    sim.excluded.clear();
    sim.landing.clear();
    require(!sim.scheduler.waitsUntil(sim.in()), "a unit waits for a decoder that can run");
    const BatchPlan decode = sim.plan();
    require(decode.kind == WorkKind::Decode && decode.items[0].requestId == 1,
            "the decoder whose memory landed past the debt, within the last unit's time, did not run first");
    // The engine reports the 400 ms the unit waited: of the 250 ms owed nothing is left for a second decode command.
    sim.scheduler.waited(400.0);
    completeDecode(sim);
    require(sim.plan().kind == WorkKind::Prefill, "the time the unit waited did not work the prefill's debt off");
  }
  {
    DenseSim sim(0.5);
    awaitMemoryAfterAUnit(sim, 472.1, 741'483'800.0);
    const std::optional<double> end = sim.scheduler.waitsUntil(sim.in());
    require(!sim.next() && end == 741'483'800.0 + 472.1, "the next unit did not wait for the decoder whose memory lands");
    sim.now = *end - 1.0;
    require(!sim.next(), "the next unit ran before the last unit's time had passed");
    sim.now = *end;
    require(sim.plan().kind == WorkKind::Prefill && !sim.scheduler.waitsUntil(sim.in()),
            "the next unit waited past the last unit's time, at its wakeup, for memory that had not landed");
  }
  {
    DenseSim sim(0.5);
    awaitMemoryAfterAUnit(sim, 500.0, 1'000.0);
    sim.excluded.clear();
    sim.landing.clear();
    completeDecode(sim);
    sim.excluded = sim.landing = {1};
    require(sim.plan().kind == WorkKind::Prefill && !sim.scheduler.waitsUntil(sim.in()),
            "a decoder that decoded since the last unit held the next one");
  }
}

// The wait ends with its reason, and nothing has to end it: the scheduler gives no time to wake at once no unit
// waits. With both lanes gone during the wait, as cancelled, none; with the wait run out and its unit left out in
// turn, as refused its memory at the wall, none, the decoder's memory still on its way. Before, the wait's end
// stayed, in the past, until a command committed: the engine's loop polled with no timeout, an idle engine's for as
// long as it stayed idle.
void testAUnitsWaitEndsWithItsReason() {
  {
    DenseSim sim(0.5);
    awaitMemoryAfterAUnit(sim, 500.0, 1'000.0);
    require(!sim.next() && sim.scheduler.waitsUntil(sim.in()) == 1'500.0, "the next unit did not wait");
    for (const uint64_t id : {1, 2}) {
      sim.scheduler.cancel(id);
      sim.scheduler.remove(id);
    }
    sim.excluded.clear();
    sim.landing.clear();
    sim.now = 1'100.0;
    require(!sim.next() && !sim.scheduler.waitsUntil(sim.in()), "a wait outlived the lanes it was for");
  }
  {
    DenseSim sim(0.5);
    awaitMemoryAfterAUnit(sim, 500.0, 1'000.0);
    sim.now = 1'500.0;
    require(sim.plan().kind == WorkKind::Prefill, "the unit did not run at the wait's end");
    // Refused its memory, the unit's lane is left out too.
    sim.excluded = sim.landing = {1, 2};
    require(!sim.next() && !sim.scheduler.waitsUntil(sim.in()), "a wait that ran out is still given, in the past");
    sim.now = 4'000.0;
    require(!sim.next() && !sim.scheduler.waitsUntil(sim.in()), "a wait that ran out is still given, in the past");
  }
}

// The wait lasts one unit's time for a prefill unit, whatever commits meanwhile. Two decoders whose memory lands in
// turn do not start it again: with the second's landed 100 ms in, decoding 50 ms and waiting again, the unit runs
// 500 ms after the last one ended, not 650. With a decode share of 3, a unit owing three times its time, a decoder
// whose memory does not land holds each next unit that unit's time and no longer, until the 1,500 ms owed are waited
// off: three units. A unit that ran while the decoder, which had decoded, was left out owes it nothing more, and is
// the unit in its gap: the next one waits from that unit's end. And the wait is no longer than the decode gap
// target, the time a unit beside a decoder is cut for: after a decoder's own prompt's last command, whole and
// uncontended at 5,000 ms for its 2,048 rows, the next prompt's first unit, the floor's 512 rows where that
// command's time a row puts 200 within G, waits 500 ms.
void testAUnitsWaitLastsOneUnitsTime() {
  {
    DenseSim sim(0.5);
    sim.decoder(3);
    awaitMemoryAfterAUnit(sim, 500.0, 1'000.0);
    sim.excluded = sim.landing = {1, 3};
    require(!sim.next() && sim.scheduler.waitsUntil(sim.in()) == 1'500.0, "the next unit did not wait");
    sim.now = 1'100.0;
    sim.scheduler.waited(100.0);
    sim.excluded = sim.landing = {1};
    const BatchPlan decode = sim.plan();
    require(decode.kind == WorkKind::Decode && decode.items.size() == 1 && decode.items[0].requestId == 3,
            "the decoder whose memory landed did not run");
    sim.scheduler.commit(decode, sim.in());
    sim.now = 1'150.0;
    sim.scheduler.complete(decode, std::vector<StepResult>{{3, 0, false, DecodeStage::Regular, 1}},
                           {.wallMilliseconds = 50.0}, sim.now);
    sim.excluded = sim.landing = {1, 3};
    require(!sim.next() && sim.scheduler.waitsUntil(sim.in()) == 1'500.0,
            "a command between began the unit's wait again, or ended it");
    sim.now = 1'500.0;
    require(sim.plan().kind == WorkKind::Prefill, "the unit waited past one unit's time");
  }
  {
    DenseSim sim(3.0);
    awaitMemoryAfterAUnit(sim, 500.0, 1'000.0);
    uint32_t waits = 0;
    for (uint32_t unit = 0; unit < 6; ++unit) {
      if (const std::optional<double> until = sim.scheduler.waitsUntil(sim.in())) {
        require(!sim.next() && *until == sim.now + 500.0, "a unit that waits was planned, or waits another time");
        sim.scheduler.waited(*until - sim.now);
        sim.now = *until;
        ++waits;
      }
      const BatchPlan plan = sim.plan();
      sim.now += 500.0;
      completePrefill(sim, plan, {.wallMilliseconds = 500.0});
    }
    require(waits == 3, "a decoder whose memory does not land held " + std::to_string(waits) +
                            " units, not the three whose 1,500 ms its share of 3 owes it");
  }
  {
    DenseSim sim(0.5);
    sim.decoder(1);
    sim.lane(2, 0, 200'000);
    completeDecode(sim);
    sim.now = 1'000.0;
    completePrefill(sim, sim.plan(), {.wallMilliseconds = 500.0});
    completeDecode(sim);
    sim.excluded = sim.landing = {1};
    const BatchPlan unit = sim.plan();
    require(unit.kind == WorkKind::Prefill && !sim.scheduler.waitsUntil(sim.in()),
            "a decoder that decoded since the last unit held the next one");
    sim.now = 1'600.0;
    completePrefill(sim, unit, {.wallMilliseconds = 500.0});
    require(!sim.next() && sim.scheduler.waitsUntil(sim.in()) == 2'100.0,
            "the unit after one that ran in the decoder's gap did not wait from that unit's end");
  }
  {
    DenseSim sim(0.5);
    sim.lane(1, 0, 2'048);
    sim.now = 5'000.0;
    completePrefill(sim, sim.plan(), {.wallMilliseconds = 5'000.0});
    require(sim.scheduler.phase(1) == Phase::Decode, "the prompt did not end in its command");
    sim.lane(2, 0, 20'000);
    sim.excluded = sim.landing = {1};
    require(!sim.next() && sim.scheduler.waitsUntil(sim.in()) == 5'000.0 + kGap,
            "the next prompt's first unit waits as long as the whole command that ended the decoder's prompt took");
    sim.now = 5'000.0 + kGap;
    const BatchPlan unit = sim.plan();
    require(unit.kind == WorkKind::Prefill && rowsOf(unit) == Scheduler::kFloorRows,
            "the unit beside the decoder was not cut to the floor");
  }
}

void testPriorityPrecedesWorkKindAlternation() {
  DenseSim sim;
  sim.decoder(1, RequestPriority::Background);
  sim.lane(2, 0, 100, RequestPriority::Foreground);
  const BatchPlan plan = sim.plan();
  require(plan.kind == WorkKind::Prefill && plan.items[0].requestId == 2,
          "work-kind alternation overrode request priority");
}

void testPrefillCommandContainsOnePriorityTier() {
  DenseSim sim;
  sim.lane(1, 0, 100, RequestPriority::Foreground);
  sim.lane(2, 0, 100, RequestPriority::Background);
  const BatchPlan plan = sim.plan();
  require(plan.width() == 1 && plan.items[0].requestId == 1, "a prefill command mixed priority tiers");
}

// The tier admission can select is set by the lanes that prefill or decode,
// not by those waiting for a mask or for admission.
void testHighestRunnablePriority() {
  DenseSim sim;
  require(!sim.scheduler.highestRunnablePriority(), "an idle scheduler had a runnable tier");
  sim.lane(1, 0, 1, RequestPriority::Foreground);
  awaitFirstMask(sim, 1);
  sim.decoder(2, RequestPriority::Background);
  sim.lane(3, 0, 100);
  sim.scheduler.submit(request(4, 100, RequestPriority::Foreground));
  require(sim.scheduler.highestRunnablePriority() == RequestPriority::Normal,
          "a mask wait or a queued request set the runnable tier");
}

void testResourceSuspensionReplaysFromCache() {
  DenseSim sim;
  sim.lane(1, 0, 4096);
  sim.step();
  sim.scheduler.suspendForResources(1);
  require(sim.scheduler.phase(1) == Phase::WaitingResources && sim.scheduler.suspended(1),
          "resident prefill did not enter resource wait");
  sim.scheduler.resumeFromResources(1, 32, 4096);
  const BatchPlan resumed = sim.plan();
  require(resumed.kind == WorkKind::Prefill && resumed.items[0].promptOffset == 32,
          "resource resume did not start from its acquired cache boundary");
}

// Admission starts only the candidates the next command serves.
void testAdmissionStartsTheLanesOfTheNextCommand() {
  DenseSim sim;
  sim.lane(1, 0, 41'000);
  sim.scheduler.submit(request(2, 38'000));
  sim.scheduler.submit(request(3, 30'000));
  const std::array queued{PrefillAdmission{2, 0}, PrefillAdmission{3, 0}};
  require(sim.scheduler.prefillAdmissionOrder(queued, sim.in()) == std::vector<uint64_t>{3},
          "admission did not start the candidate the next command leads with");
}

// Admission starts at most a full batch: of eight measured turns that share a
// command, the first four.
void testAdmissionStartsAtMostAFullBatch() {
  Sim sim(test::kM6FlashNextQ2, limits(8192, 48));
  measureTurns(sim);
  std::vector<PrefillAdmission> turns;
  for (uint64_t id = 1; id <= 8; ++id) {
    sim.scheduler.submit(request(id, 8192 + 300));
    turns.push_back({id, 8192});
  }
  require(sim.scheduler.prefillAdmissionOrder(turns, sim.in()) == std::vector<uint64_t>({1, 2, 3, 4}),
          "admission of short prompts lost their sharing or exceeded the real width");
}

// Admission ranks candidates against every decoder: a higher priority's
// decode holds a lower priority's prompts back until it leaves.
void testAdmissionWaitsForAHigherPrioritysDecode() {
  DenseSim sim;
  std::vector<PrefillAdmission> candidates;
  for (uint64_t id = 1; id <= 2; ++id) {
    sim.scheduler.submit(request(id, 65));
    candidates.push_back({id, 0});
  }
  require(!sim.scheduler.prefillAdmissionOrder(candidates, sim.in()).empty(), "admission started nothing");
  sim.decoder(5, RequestPriority::Foreground);
  require(sim.scheduler.prefillAdmissionOrder(candidates, sim.in()).empty(),
          "a lower priority's prefill started ahead of a runnable Foreground decode");
  sim.scheduler.cancel(5);
  require(!sim.scheduler.prefillAdmissionOrder(candidates, sim.in()).empty(),
          "prefill admission did not resume after the Foreground decode left");
}

// Two constrained prompts wait for their first masks; their first tokens'
// selections share a plan of their stage, and once selected they decode with
// the other lanes.
void testMaskedLanesShareDecode() {
  for (const bool selected : {false, true}) {
    DenseSim sim;
    sim.lane(1, 0, 1);
    sim.lane(2, 0, 1);
    const BatchPlan prompts = sim.plan();
    sim.scheduler.commit(prompts, sim.in());
    const std::array promptResults{StepResult{1, 1, false, DecodeStage::ApplyInitialMask},
                                   StepResult{2, 1, false, DecodeStage::ApplyInitialMask}};
    sim.scheduler.complete(prompts, promptResults, {}, sim.now);
    sim.scheduler.maskReady(1);
    sim.scheduler.maskReady(2);
    if (!selected) {
      const BatchPlan selection = sim.plan();
      require(selection.kind == WorkKind::Decode && selection.width() == 2 &&
                  selection.decodeStage == DecodeStage::ApplyInitialMask,
              "first-token selections of one priority did not share a plan");
      continue;
    }
    completeDecode(sim);
    sim.decoder(3);
    sim.decoder(4);
    const BatchPlan plan = sim.plan();
    require(plan.kind == WorkKind::Decode && plan.width() == 4 && plan.decodeStage == DecodeStage::Regular,
            "lanes that waited for their first masks decoded apart from the others");
  }
}

// A prefill beside a lane waiting for its mask owes decode nothing: the lane
// could not have decoded meanwhile.
void testMaskWaitAccruesNoDecodeDebt() {
  DenseSim sim(0.5);
  sim.lane(1, 0, 1);
  awaitFirstMask(sim, 1);
  sim.lane(2, 0, 20'000);
  for (uint32_t command = 0; command < 3; ++command)
    completePrefill(sim, sim.plan(), {.wallMilliseconds = 500.0});
  sim.scheduler.maskReady(1);
  completeDecode(sim);
  require(sim.plan().kind == WorkKind::Prefill, "prefill beside a lane waiting for its mask banked decode debt");
}

// Debt is owed only to lanes that decode: once the last leaves, by its
// decode command's end or a cancel, a later decoder starts without it.
void testDecodeDebtLeavesWithTheLastDecoder() {
  for (const bool finished : {true, false}) {
    DenseSim sim(0.5);
    runContendedPrefill(sim);
    completeDecode(sim, finished);
    if (!finished)
      sim.scheduler.cancel(1);
    sim.decoder(3);
    require(sim.plan().kind == WorkKind::Prefill, "a later decoder inherited debt owed to one that left");
  }
}

// A decode cycle takes no step predicted past G (BatchPlan::
// cycleBoundMilliseconds) while a prefill of its priority waits, whether the
// alternation or the debt runs it, at the default G and at half of it;
// beside a lower priority's prefill alone it takes the rows its costs choose.
void testADecodeCycleIsBoundedBesideItsPrioritysPrefill() {
  for (const double gap : {kGap, kGap / 2}) {
    DenseSim sim(0.5, model::ExecutionLimits::defaultLanes, gap);
    sim.decoder(1);
    sim.lane(4, 0, 20'000, RequestPriority::Background);
    BatchPlan plan = sim.plan();
    require(plan.kind == WorkKind::Decode && std::isinf(plan.cycleBoundMilliseconds),
            "a lower priority's prefill bounded a decode cycle");
    sim.lane(2, 0, 20'000);
    plan = sim.plan();
    require(plan.kind == WorkKind::Decode && plan.cycleBoundMilliseconds == gap,
            "a decode cycle beside its priority's prefill was not bounded by G");
    completeDecode(sim);
    completePrefill(sim, sim.plan(), {.wallMilliseconds = 500.0});
    plan = sim.plan();
    require(plan.kind == WorkKind::Decode && plan.cycleBoundMilliseconds == gap,
            "a decode cycle working off its priority's debt was not bounded by G");
  }
}

void testHigherPriorityPrefillPrecedesDecodeDebt() {
  DenseSim sim(0.5);
  runContendedPrefill(sim);
  sim.lane(3, 0, 20'000, RequestPriority::Foreground);
  const BatchPlan plan = sim.plan();
  require(plan.kind == WorkKind::Prefill && plan.items[0].requestId == 3,
          "decode debt overrode a higher-priority prefill");
}

void testDecodeCommandContainsOnePriorityTier() {
  DenseSim sim;
  sim.decoder(1, RequestPriority::Foreground);
  sim.decoder(2, RequestPriority::Background);
  const BatchPlan plan = sim.plan();
  require(plan.kind == WorkKind::Decode && plan.width() == 1 && plan.items[0].requestId == 1,
          "a decode command mixed priority tiers");
  completeDecode(sim, true);
  const BatchPlan background = sim.plan();
  require(background.kind == WorkKind::Decode && background.width() == 1 && background.items[0].requestId == 2,
          "background decode did not run after foreground completion");
}

// A request suspended while it holds its first mask replays its history and
// selects its first token under that mask, without asking for another.
void testReplayKeepsHeldInitialMask() {
  DenseSim sim;
  sim.lane(2, 0, 1);
  awaitFirstMask(sim, 2);
  sim.scheduler.maskReady(2);
  sim.scheduler.suspendForResources(2);
  sim.scheduler.resumeFromResources(2, 32, 40);
  const BatchPlan replay = sim.plan();
  require(replay.kind == WorkKind::Prefill && replay.items[0].promptOffset == 32 && replay.items[0].tokenCount == 8,
          "decode resume did not replay its committed token history");
  completePrefill(sim, replay);
  require(sim.scheduler.phase(2) == Phase::Decode, "the replay waited for a second first mask");
  const BatchPlan continuation = sim.plan();
  require(continuation.kind == WorkKind::Decode && continuation.decodeStage == DecodeStage::ApplyInitialMask,
          "the replay dropped the held first mask's selection");
}

// A lane waiting for its mask, of the prefill's priority or a higher one,
// bounds the prefill beside it as a decoder does; a lower one does not. A
// mask that arrives during the unit gets the next command; cancelled, the
// lane leaves the prefill unbounded.
void testWaitingMaskBoundsPeerPrefill() {
  for (const RequestPriority priority :
       {RequestPriority::Foreground, RequestPriority::Normal, RequestPriority::Background}) {
    DenseSim sim;
    sim.lane(1, 0, 1, priority);
    awaitFirstMask(sim, 1);
    sim.lane(2, 0, 20'000);
    const BatchPlan prefill = sim.plan();
    const bool bounded = priority <= RequestPriority::Normal;
    require(prefill.kind == WorkKind::Prefill && prefill.items[0].requestId == 2 &&
                (prefill.items[0].tokenCount < kChunk) == bounded,
            "a mask wait lost prefill latency protection or priority ordering");
    sim.scheduler.maskReady(1);
    completePrefill(sim, prefill);
    if (bounded) {
      const BatchPlan decode = sim.plan();
      require(decode.kind == WorkKind::Decode && decode.items[0].requestId == 1,
              "a ready mask did not resume after a bounded prefill");
    }
    sim.scheduler.cancel(1);
    require(sim.plan().items[0].tokenCount == kChunk, "a cancelled mask request kept the prefill bounded");
  }
}

// --- Contention --------------------------------------------------------------------------------------------

// Uncontended work runs whole; beside a decoder of its priority it is
// bounded, and once the decoder ends it runs whole again.
void testOnlyContendedUnitsAreBounded() {
  DenseSim sim;
  sim.lane(1, 0, 20'000);
  require(sim.plan().items[0].tokenCount == kChunk, "uncontended work lost its rows");
  sim.step();
  sim.decoder(2);
  completeDecode(sim);
  const BatchPlan contended = sim.plan();
  require(contended.kind == WorkKind::Prefill && contended.passes == 1 && contended.items[0].tokenCount < kChunk &&
              contended.items[0].tokenCount >= Scheduler::kMinimumPrefillRows,
          "a contended dense unit was not cut");
  sim.run(contended);
  completeDecode(sim, true);
  require(sim.plan().items[0].tokenCount == kChunk, "prefill did not run whole again once its peer ended");
}

// The commands a prefill cost line fits, as (depth, rows), and their
// attention pairs over 16 layers.
using Command = std::pair<uint64_t, uint64_t>;
uint64_t pairsOf(const Command &command) { return 16 * command.second * (command.first + command.second / 2); }

// A line of 40 ms, 0.4 ms a row and 2e-6 ms a pair, the commands it prices.
constexpr PrefillCost::Line kLine{.fixed = 40.0, .row = 0.4, .pair = 2e-6};

PrefillCost costOf(std::span<const Command> commands) {
  PrefillCost cost;
  for (const Command &command : commands)
    cost.observe(command.second, pairsOf(command), kLine.at(command.second, pairsOf(command)));
  return cost;
}

// PrefillCost: none before a command; one command's time a row; commands of
// rows from 128 to 2048 through a 64K prompt the line that priced them; and
// 64 commands of 512 rows through a 32K prompt, which leave the fixed part to
// the prior, the line through their mean at no fixed part, which prices them.
void testAPrefillCostFitsItsCommandsLine() {
  require(!PrefillCost{}.line(), "a cost line without a command priced one");
  const Command one{0, 512};
  const PrefillCost::Line alone = *costOf({&one, 1}).line();
  require(std::abs(alone.fixed) < 1e-6 && alone.pair * pairsOf(one) < 1e-6 &&
              std::abs(alone.row * 512 - kLine.at(512, pairsOf(one))) < 1e-6,
          "one command fitted a fixed part of " + std::to_string(alone.fixed) + " ms");
  std::vector<Command> varied, even;
  for (uint64_t depth = 0, index = 0; depth < 65'536; depth += varied.back().second, ++index)
    varied.push_back({depth, std::array{128U, 512U, 2048U, 256U, 1024U}[index % 5]});
  for (uint64_t depth = 0; depth < 32'768; depth += 512)
    even.push_back({depth, 512});
  const PrefillCost::Line fitted = *costOf(varied).line();
  require(std::abs(fitted.fixed - kLine.fixed) < 0.4 && std::abs(fitted.row / kLine.row - 1.0) < 0.01 &&
              std::abs(fitted.pair / kLine.pair - 1.0) < 0.01,
          "varied commands fitted " + std::to_string(fitted.fixed) + " ms, " + std::to_string(fitted.row) +
              " a row and " + std::to_string(fitted.pair) + " a pair");
  const PrefillCost::Line through = *costOf(even).line();
  require(std::abs(through.fixed) < 1e-3, "commands of one row count fitted a fixed part of " +
                                              std::to_string(through.fixed) + " ms");
  for (const Command &command : even)
    require(std::abs(through.at(512, pairsOf(command)) / kLine.at(512, pairsOf(command)) - 1.0) < 1e-3,
            "the line through commands of one row count mispriced one at " + std::to_string(command.first));
}

// A command that stalled, ten times its price, counts as one that took twice
// it, its price above the commands' mean.
void testAPrefillCostCountsAStallAtTwiceItsPrice() {
  std::vector<Command> commands;
  for (uint64_t depth = 0, index = 0; depth < 32'768; depth += commands.back().second, ++index)
    commands.push_back({depth, std::array{128U, 512U, 2048U}[index % 3]});
  PrefillCost stalled = costOf(commands), doubled = stalled;
  const Command last{32'768, 2048};
  const double price = stalled.line()->at(last.second, pairsOf(last));
  stalled.observe(last.second, pairsOf(last), 10.0 * price);
  doubled.observe(last.second, pairsOf(last), 2.0 * price);
  const PrefillCost::Line a = *stalled.line(), b = *doubled.line();
  require(a.fixed == b.fixed && a.row == b.row && a.pair == b.pair,
          "a stall moved the line past a command at twice its price");
}

// Dense and resident-expert commands never run in passes. Contended, a unit
// holds the floor's 512 rows before any command ran (Scheduler::kFloorRows),
// then the most whole tiles its commands' cost line puts within G, never fewer
// than the floor's. Past the first three units every unit but the prompt's
// last takes half of its time to a tenth past it: G on the Studio's Flash-Next
// with every expert resident, whose G holds 1,344 rows, and what the floor's
// rows take where the unit starts on the M6's dense 27B, whose G holds some
// 120, 1.66 s at the prompt's start and 2.26 s at 40K.
void testContendedCutsApproachG() {
  for (const test::TimingProfile *profile : {&test::kDense27B, &test::kStoreLessSpillFlashNext}) {
    Sim sim(*profile, limits(kChunk, profile->layers), 0.5);
    const std::string of = std::string(profile->name) + ": ";
    sim.decoder(1);
    sim.lane(2, 0, 40'000);
    uint32_t units = 0;
    while (sim.scheduler.phase(2) == Phase::Prefill) {
      const BatchPlan plan = sim.plan();
      if (plan.kind != WorkKind::Prefill) {
        sim.run(plan);
        continue;
      }
      const uint32_t rows = plan.items[0].tokenCount, left = 40'000 - sim.scheduler.promptProcessed(2);
      require(plan.passes == 1, of + "a contended unit ran in passes");
      require(units || rows == Scheduler::kFloorRows,
              of + "the first contended unit ran " + std::to_string(rows) + " rows");
      const double time = unitTime(sim, plan, left), wall = sim.run(plan);
      ++units;
      require(rows >= std::min(Scheduler::kFloorRows, left) && wall <= Scheduler::kWholeRest * time &&
                  (units <= 3 || rows == left || wall >= 0.5 * time),
              of + "unit " + std::to_string(units) + " of " + std::to_string(rows) + " rows took " +
                  std::to_string(wall) + " ms");
    }
  }
}

// A cut sizes a deep lane by the pairs its layers reach: on Flint, whose rows
// cost only their pairs, after units measured near the start, where G holds a
// whole chunk, a lane at 32K runs its first contended unit within a tenth past
// G, in more rows than the floor's and fewer than the chunk a cut blind to its
// depth would take, and a lane at 64K, where G holds fewer rows than the
// floor, in the floor's 512, which take 594 ms there.
void testACutFollowsItsLanesDepth() {
  for (const uint32_t depth : {32'768u, 65'536u}) {
    Sim sim(test::kFlint, limits(kChunk, test::kFlint.layers));
    sim.decoder(1);
    sim.lane(2, 0, 40'000);
    while (sim.scheduler.promptProcessed(2) < 8192)
      sim.step();
    sim.scheduler.cancel(2);
    sim.scheduler.remove(2);
    sim.lane(3, depth, 20'000);
    BatchPlan plan = sim.plan();
    for (uint32_t decodes = 0; decodes < 100 && plan.kind == WorkKind::Decode; ++decodes) {
      sim.run(plan);
      plan = sim.plan();
    }
    require(plan.kind == WorkKind::Prefill && plan.items[0].requestId == 3, "the deep lane did not lead a unit");
    const uint32_t rows = plan.items[0].tokenCount;
    const double time = unitTime(sim, plan), wall = sim.run(plan);
    require(wall <= Scheduler::kWholeRest * time &&
                (depth == 65'536 ? rows == Scheduler::kFloorRows && time > kGap
                                 : rows > Scheduler::kFloorRows && rows < kChunk && time == kGap),
            "the first unit at " + std::to_string(depth) + " ran " + std::to_string(rows) + " rows in " +
                std::to_string(wall) + " ms");
  }
}

// A 48 GB M5 Pro's 27B beside a decoder (k48G27B) with its Neural Engine
// split off, whose G holds some 300 rows: every unit a prompt leads holds the
// floor's 512 rows, or the rest of its prompt, and takes at most a tenth past
// what those rows take where it starts, 0.86 s at a 16K prompt's start and
// 1.03 s at 20K. The 16K prompt runs in 32 such units, where with the split
// its units hold the split's 520 (testA48GUnitsTakeTheSplit). An agent's turn
// of 518 rows at 20K runs whole, within a tenth past the floor's time there,
// one of 700 as 512 and 188, and one of 1,033 as 512 and 521.
void testA48GUnitsHoldTheFloorWithoutItsSplit() {
  const test::TimingProfile gpu = withoutSplit(test::k48G27B);
  Sim sim(gpu, limits(kChunk, gpu.layers));
  sim.decoder(1);
  sim.lane(2, 0, 16'384);
  const std::array turns{518u, 700u, 1033u};
  const std::array<std::vector<uint32_t>, 3> expected{
      std::vector<uint32_t>{518}, std::vector<uint32_t>{512, 188}, std::vector<uint32_t>{512, 521}};
  uint64_t turn = 10;
  std::vector<uint32_t> ran, units;
  sim.lane(turn, 20'480, turns[0]);
  while (sim.scheduler.phase(2) == Phase::Prefill) {
    const BatchPlan plan = sim.plan();
    const bool prefill = plan.kind == WorkKind::Prefill;
    const double time = prefill ? unitTime(sim, plan) : 0.0, wall = sim.run(plan);
    if (prefill)
      (plan.items[0].requestId == turn ? ran : units).push_back(plan.items[0].tokenCount);
    if (sim.scheduler.phase(turn) != Phase::Prefill) {
      const size_t which = (turn - 10) % turns.size();
      require(ran == expected[which], "a turn of " + std::to_string(turns[which]) + " rows ran in " +
                                          std::to_string(ran.size()) + " units, the first of " +
                                          std::to_string(ran.front()) + " rows");
      ran.clear();
      sim.scheduler.cancel(turn);
      sim.scheduler.remove(turn);
      ++turn;
      sim.lane(turn, 20'480, turns[(turn - 10) % turns.size()]);
    }
    require(!prefill || wall <= Scheduler::kWholeRest * time,
            "a unit of " + std::to_string(rowsOf(plan)) + " rows took " + std::to_string(wall) + " ms");
  }
  require(units == std::vector<uint32_t>(32, Scheduler::kFloorRows),
          "the 16K prompt ran " + std::to_string(units.size()) + " units, " +
              std::to_string(std::ranges::count(units, Scheduler::kFloorRows)) + " of the floor's rows");
}

// The 48 GB M5 Pro's 27B beside a decoder with its split, from 517 rows: no
// command a prompt leads holds fewer of its rows than that but the prompt's
// last, so that the split takes them as it takes its chunks. A 16K prompt's
// units hold the 520 rows of whole tiles from 517, its last the 784 that
// would have left 264, and agent turns of 518-1033 rows at 20K run whole,
// in 0.9-1.8 s.
void testA48GUnitsTakeTheSplit() {
  Sim sim(test::k48G27B, limits(kChunk, test::k48G27B.layers));
  sim.decoder(1);
  sim.lane(2, 0, 16'384);
  // Turn n's rows.
  const auto turnRows = [](uint64_t turn) { return std::array{518u, 700u, 1033u}[turn % 3]; };
  uint64_t turn = 10;
  sim.lane(turn, 20'480, turnRows(turn));
  std::vector<uint32_t> units;
  while (sim.scheduler.phase(2) == Phase::Prefill) {
    const BatchPlan plan = sim.plan();
    const uint32_t rows = plan.kind == WorkKind::Prefill ? plan.items[0].tokenCount : 0;
    const uint64_t leader = plan.items[0].requestId;
    const double wall = sim.run(plan);
    if (sim.scheduler.phase(turn) != Phase::Prefill) {
      sim.scheduler.cancel(turn);
      sim.scheduler.remove(turn);
      ++turn;
      sim.lane(turn, 20'480, turnRows(turn));
    }
    if (rows && leader == 2)
      units.push_back(rows);
    else
      require(!rows || rows == turnRows(leader), "a turn of " + std::to_string(turnRows(leader)) + " rows ran " +
                                                     std::to_string(rows) + " of them in " + std::to_string(wall) +
                                                     " ms");
  }
  std::vector<uint32_t> expected(30, 520);
  expected.push_back(784);
  require(units == expected, "the 16K prompt ran " + std::to_string(units.size()) + " units, " +
                                 std::to_string(std::ranges::count(units, 520u)) + " of 520 rows");
}

// The M6's 35B beside a decoder (kM635B), a 300-row chat at the start of
// its history arriving as each one leaves: a 16K prompt's units past its
// first three take most of G, where a cut sized from the last command
// alone, a chat's, as if attention were all its cost, would hold the
// prompt at a 512-row floor.
void testADeepPromptsUnitsTakeAboutG() {
  Sim sim(test::kM635B, limits(kChunk, test::kM635B.layers));
  sim.decoder(1);
  sim.lane(2, 0, 16'384);
  uint64_t chat = 10;
  sim.lane(chat, 0, 300);
  for (uint32_t units = 0; sim.scheduler.phase(2) == Phase::Prefill;) {
    const BatchPlan plan = sim.plan();
    const uint32_t left = 16'384 - sim.scheduler.promptProcessed(2);
    const double wall = sim.run(plan);
    if (sim.scheduler.phase(chat) != Phase::Prefill) {
      sim.scheduler.cancel(chat);
      sim.scheduler.remove(chat);
      sim.lane(++chat, 0, 300);
    }
    if (plan.kind != WorkKind::Prefill || plan.items[0].requestId != 2)
      continue;
    ++units;
    require(wall <= Scheduler::kWholeRest * unitTime(sim, plan) &&
                (units <= 3 || left <= 2 * plan.items[0].tokenCount || wall >= 0.8 * kGap),
            "the prompt's unit " + std::to_string(units) + " of " + std::to_string(rowsOf(plan)) + " rows took " +
                std::to_string(wall) + " ms");
  }
}

// Runs prompts of 2048, 600 and 300 rows alone, a command each, so that the
// cost line has measured a prompt's start.
void measure(Sim &sim) {
  for (const uint32_t rows : {2048u, 600u, 300u}) {
    sim.lane(rows, 0, rows);
    sim.step();
    sim.scheduler.cancel(rows);
    sim.scheduler.remove(rows);
  }
}

// A paused split leaves even a full chunk on the GPU. The two prices
// survive the pause, including its last GPU command before a probe.
void testSplitPauseUsesGpuPrice() {
  test::TimingProfile profile = test::k48G27B;
  profile.splitRows = 1024;
  profile.turnaroundMilliseconds = profile.megapairMilliseconds = 0;
  profile.splitRowMilliseconds = 0.4;
  profile.rowMilliseconds = 1;
  Sim sim(profile);
  measure(sim);
  sim.decoder(1);
  const auto nextRows = [&] {
    sim.lane(2, 0, 4096);
    while (sim.plan().kind == WorkKind::Decode)
      completeDecode(sim);
    return rowsOf(sim.plan());
  };
  const auto remove = [&] {
    sim.scheduler.cancel(2);
    sim.scheduler.remove(2);
  };
  const uint32_t before = nextRows();
  require(before >= profile.splitRows, "the split's price did not fit its minimum");
  remove();
  auto paused = sim.commandLimits;
  paused.minimumUnitRows = 1;
  sim.scheduler.setLimits(paused);
  require(nextRows() == Scheduler::kFloorRows, "a paused split still sized GPU work at the split's price");
  sim.step();
  remove();
  sim.scheduler.setLimits(sim.commandLimits);
  require(nextRows() == before, "the pause's GPU command changed the split's price");
}

// A contended rest the line puts within a tenth past the unit's time, G or
// where longer the floor's rows', runs whole, one past that which two units
// within G hold in two even halves of whole tiles, neither below the floor: on
// the 48 GB M5 Pro's 27B with its split off, measured, G holds 296 rows of a
// prompt's start and the floor's 512 take 857 ms, so rests of 320, 400 and
// 560 run whole, and one of 700 as the floor's 512 and then 188. With its
// split no half holds fewer than its 517 rows, and a rest a unit of the 520
// from them would leave fewer runs with it: rests of 400 and 1000 run whole,
// one of 1100 as 520 and 580, and one of 1600 as 520, 520 and 560. Where G
// holds more than the split's least rows (1.0 ms a row, 0.8 with the split,
// no pair's cost: G holds 608 rows), a rest of 1100 runs in halves of 552 and
// 548, one of 1500 as a cut of 608 and the 892 it would leave, one of 1700 as
// 608 and then 552 and 540, and one of 1000, whose halves and whose cut's
// rest would hold fewer than 517 rows, whole. Where G holds as many without
// the split (0.8 ms a row), a rest of 1100 runs in the same halves, and one
// of 800, whose halves of 400 would hold fewer rows than the floor, as a cut
// of 608 and the 192 left.
void testARestRunsInTwoEvenHalves() {
  const auto rests = [](const std::string &of, const test::TimingProfile &profile,
                        std::initializer_list<std::pair<uint32_t, std::vector<uint32_t>>> cases) {
    Sim sim(profile);
    measure(sim);
    sim.decoder(1);
    for (const auto &[rest, units] : cases) {
      sim.lane(2, 0, rest);
      std::vector<uint32_t> ran;
      while (sim.scheduler.phase(2) == Phase::Prefill) {
        const BatchPlan plan = sim.plan();
        if (plan.kind == WorkKind::Prefill)
          ran.push_back(plan.items[0].tokenCount);
        sim.run(plan);
      }
      require(ran == units, of + ", a rest of " + std::to_string(rest) + " rows ran in " +
                                std::to_string(ran.size()) + " units, the first of " + std::to_string(ran.front()) +
                                " rows");
      sim.scheduler.cancel(2);
      sim.scheduler.remove(2);
    }
  };
  rests("without the split", withoutSplit(test::k48G27B),
        {{320, {320}}, {400, {400}}, {560, {560}}, {700, {512, 188}}});
  rests("with the split", test::k48G27B,
        {{400, {400}}, {1000, {1000}}, {1100, {520, 580}}, {1600, {520, 520, 560}}});
  test::TimingProfile faster = test::k48G27B;
  faster.rowMilliseconds = 1.0;
  faster.splitRowMilliseconds = 0.8;
  faster.megapairMilliseconds = 0.0;
  rests("where G holds more than the split's least rows", faster,
        {{1100, {552, 548}}, {1500, {608, 892}}, {1700, {608, 552, 540}}, {1000, {1000}}});
  faster = withoutSplit(faster);
  faster.rowMilliseconds = 0.8;
  rests("where G holds more than the floor's rows without the split", faster,
        {{1100, {552, 548}}, {800, {608, 192}}});
}

// G sizes contended units (--decode-gap) down to the floor: on the 48 GB M5 Pro's 27B with its split off,
// measured, a 4K prompt beside a decoder starts with a unit of 1192 rows at G 2,000 ms and of 592 at 1,000 ms, and
// with the floor's 512 at 500 ms and at 250 ms alike, where G holds 296 and 144; each of its units takes at most a
// tenth past its time, G or where longer the floor's rows'.
void testAGapSizesUnitsDownToTheFloor() {
  const test::TimingProfile gpu = withoutSplit(test::k48G27B);
  std::vector<uint32_t> first;
  for (const double gap : {4 * kGap, 2 * kGap, kGap, kGap / 2}) {
    Sim sim(gpu, limits(), 0.5, {}, gap);
    measure(sim);
    sim.decoder(1);
    sim.lane(2, 0, 4096);
    const size_t before = first.size();
    while (sim.scheduler.phase(2) == Phase::Prefill) {
      const BatchPlan plan = sim.plan();
      const double time = plan.kind == WorkKind::Prefill ? std::max(gap, unitTime(sim, plan)) : gap;
      const double wall = sim.run(plan);
      if (plan.kind != WorkKind::Prefill)
        continue;
      if (first.size() == before)
        first.push_back(plan.items[0].tokenCount);
      require(wall <= Scheduler::kWholeRest * time, "at G " + std::to_string(gap) + " ms a unit of " +
                                                        std::to_string(plan.items[0].tokenCount) + " rows took " +
                                                        std::to_string(wall) + " ms");
    }
  }
  require(first == std::vector<uint32_t>{1192, 592, Scheduler::kFloorRows, Scheduler::kFloorRows},
          "the first units held " + std::to_string(first[0]) + ", " + std::to_string(first[1]) + ", " +
              std::to_string(first[2]) + " and " + std::to_string(first[3]) + " rows");
}

// Where the floor's rows take longer than G, a rest is judged against their time, not G: on the M6's dense 27B,
// measured, whose floor's 512 rows take 1.66 s at a prompt's start, prompts of 520 and 560 rows beside a decoder
// run whole, within a tenth past that, where judged against G they ran as the floor's rows and a command of 8 or
// 48; one of 640 runs as 512 and 128, one of 1,040 as 512 and 528, and one of 1,200 as 512, 512 and 176. Over
// every prompt of 520 to 1,536 rows there, a tile apart, no command holds fewer than 56 rows.
void testARestIsJudgedByItsUnitsTime() {
  Sim sim(test::kDense27B);
  measure(sim);
  sim.decoder(1);
  const auto unitsOf = [&](uint32_t rows) {
    sim.lane(2, 0, rows);
    std::vector<uint32_t> ran;
    while (sim.scheduler.phase(2) == Phase::Prefill) {
      const BatchPlan plan = sim.plan();
      if (plan.kind == WorkKind::Prefill)
        ran.push_back(plan.items[0].tokenCount);
      sim.run(plan);
    }
    sim.scheduler.cancel(2);
    sim.scheduler.remove(2);
    return ran;
  };
  for (const auto &[rows, units] : std::initializer_list<std::pair<uint32_t, std::vector<uint32_t>>>{
           {520, {520}}, {560, {560}}, {640, {512, 128}}, {1040, {512, 528}}, {1200, {512, 512, 176}}}) {
    const std::vector<uint32_t> ran = unitsOf(rows);
    require(ran == units, "a prompt of " + std::to_string(rows) + " rows ran in " + std::to_string(ran.size()) +
                              " units, the last of " + std::to_string(ran.back()) + " rows");
  }
  uint32_t fewest = std::numeric_limits<uint32_t>::max(), of = 0;
  for (uint32_t rows = 520; rows <= 1536; rows += kTileRows) {
    const std::vector<uint32_t> ran = unitsOf(rows);
    if (const uint32_t least = *std::ranges::min_element(ran); least < fewest) {
      fewest = least;
      of = rows;
    }
  }
  require(fewest >= 56, "a prompt of " + std::to_string(of) + " rows ran a command of " + std::to_string(fewest) +
                            " rows");
}

// The units by what sized them, on the 48 GB 27B with its split off, whose G
// holds some 300 rows: two chunks alone, uncontended; beside the lane they
// decode for, 900 rows as the floor's 512 and then, the prompt overdue once
// 8-row turns' rests and the decode between them took overdueAfter(), its
// rest; a lane at a million tokens' depth at the floor; on the M6's 35B,
// whose G holds more rows than the floor, a 4K prompt's first unit as a cut
// and a rest of 1,600 rows as its two halves; and a streamed group's passes.
void testUnitsCountByWhatSizedThem() {
  const test::TimingProfile gpu = withoutSplit(test::k48G27B);
  Sim sim(gpu);
  const auto of = [&](UnitCause cause) { return sim.scheduler.snapshot().units[static_cast<size_t>(cause)]; };
  sim.lane(1, 0, 4096);
  while (sim.scheduler.phase(1) == Phase::Prefill)
    sim.step();
  sim.lane(2, 0, 900);
  while (sim.scheduler.phase(2) == Phase::Prefill && !of(UnitCause::Floor).milliseconds.count)
    sim.step();
  uint32_t turns = 0;
  for (double took = 0.0; took < overdueAfter(model::ExecutionLimits::defaultLanes, kDecodeShare); ++turns) {
    const uint64_t id = 10 + turns;
    sim.lane(id, 0, 8);
    while (sim.scheduler.phase(id) == Phase::Prefill)
      took += sim.step();
    sim.scheduler.cancel(id);
    sim.scheduler.remove(id);
  }
  while (sim.scheduler.phase(2) == Phase::Prefill)
    sim.step();
  sim.lane(3, 1u << 20, 2000);
  while (sim.scheduler.promptProcessed(3) == 1u << 20)
    sim.step();
  require(of(UnitCause::Uncontended).milliseconds.count == 2 && of(UnitCause::Uncontended).rows == 4096,
          "two chunks alone did not count as uncontended units");
  require(!of(UnitCause::Cut).milliseconds.count && of(UnitCause::Rest).milliseconds.count == 1 + turns &&
              of(UnitCause::Rest).rows == 900 - Scheduler::kFloorRows + 8 * turns &&
              of(UnitCause::Rest).lanes == 1 + turns && of(UnitCause::Rest).overdueLeaders == 1,
          "900 rows beside a decoder did not count as a unit at the floor and a rest");
  require(of(UnitCause::Floor).milliseconds.count == 2 && of(UnitCause::Floor).rows == 2 * Scheduler::kFloorRows,
          "a lane at a million tokens' depth did not run at the floor");
  Sim faster(test::kM635B);
  const auto fasterOf = [&](UnitCause cause) {
    return faster.scheduler.snapshot().units[static_cast<size_t>(cause)];
  };
  measure(faster);
  faster.decoder(1);
  faster.lane(2, 0, 4096);
  while (!faster.scheduler.promptProcessed(2))
    faster.step();
  require(fasterOf(UnitCause::Cut).milliseconds.count == 1 && fasterOf(UnitCause::Cut).rows > Scheduler::kFloorRows,
          "a unit of the rows G holds, more than the floor's, did not count as a cut");
  faster.scheduler.cancel(2);
  faster.scheduler.remove(2);
  faster.lane(3, 0, 1600);
  while (faster.scheduler.phase(3) == Phase::Prefill)
    faster.step();
  require(fasterOf(UnitCause::Rest).milliseconds.count == 2 && fasterOf(UnitCause::Rest).rows == 1600,
          "a rest in two halves did not count as two rests");
  Sim streamed(test::kM6FlashNextQ2, limits(8192, test::kM6FlashNextQ2.layers));
  streamed.lane(1, 0, 300);
  uint32_t passes = 0;
  for (; streamed.scheduler.phase(1) == Phase::Prefill; ++passes)
    streamed.step();
  require(streamed.scheduler.snapshot().units[static_cast<size_t>(UnitCause::GroupPass)].milliseconds.count == passes,
          "a streamed group's passes did not count as group passes");
}

// A group sizes its passes by its rows and pairs over the command it was
// sized from: after a 300-row turn or an 8192-row group near the start, an
// 8192-row group at 128K on the 35B at 18G runs every pass within G (at the
// first command's time a layer, unscaled, a pass would hold several of its
// attention layers).
void testADeeperGroupRunsMorePasses() {
  for (const uint32_t rows : {300u, 8192u}) {
    Sim sim(test::k35BStudio18G, limits(8192, test::k35BStudio18G.layers));
    sim.lane(1, 0, rows);
    for (sim.run(sim.plan()); sim.passes;)
      sim.run(sim.passes->plan);
    sim.scheduler.cancel(1);
    sim.scheduler.remove(1);
    sim.lane(2, 131072, 8192);
    const BatchPlan group = sim.plan();
    double longest = sim.run(group);
    while (sim.passes)
      longest = std::max(longest, sim.run(sim.passes->plan));
    require(group.items[0].tokenCount == 8192 && longest <= kGap,
            "a deep group after " + std::to_string(rows) + " rows ran " +
                std::to_string(group.items[0].tokenCount) + " rows from " + std::to_string(group.passes) +
                " passes, the longest " + std::to_string(longest) + " ms");
  }
}

// A group runs in about its time over G passes: the first command after
// start, measured by nothing, and a 2039-row turn after a 292-row one, 7x
// the rows and on Flash-Next's dense attention about 49x a layer's pairs,
// both of which begin a layer a pass. Once a pass of a command ran an
// attention layer, its other passes are sized from its own.
void testAGroupRunsItsTimeOverGPasses() {
  Sim sim(test::kM6FlashNextQ2, limits(8192, test::kM6FlashNextQ2.layers));
  const auto runTurn = [&sim](uint64_t id, uint32_t rows) {
    sim.lane(id, 0, rows);
    const BatchPlan first = sim.plan();
    require(first.items[0].tokenCount == rows, "a turn did not run in one command");
    uint32_t passes = 1;
    double milliseconds = sim.run(first);
    for (; sim.passes; ++passes)
      milliseconds += sim.run(sim.passes->plan);
    sim.scheduler.cancel(id);
    sim.scheduler.remove(id);
    // Its time over G, and the first pass, sized before its own time.
    const double expected = std::ceil(milliseconds / kGap) + 1.0;
    require(passes <= 2.0 * expected, std::to_string(rows) + " rows ran in " + std::to_string(passes) + " passes of " +
                                          std::to_string(milliseconds) + " ms in all");
  };
  runTurn(1, 292);
  runTurn(2, 2039);
}

// No lane joins a contended unit past G: beside a decoder, once commands
// measured the line, a 200-row turn leads with all its rows, a 300-row one
// joins it, and a prompt of 1500, which would take the unit past G, waits.
void testJoinersStayWithinACutUnit() {
  Sim sim(test::kStoreLessSpillFlashNext, limits(kChunk, test::kStoreLessSpillFlashNext.layers));
  sim.lane(1, 0, 4096);
  while (sim.scheduler.phase(1) == Phase::Prefill)
    sim.step();
  sim.lane(2, 0, 300);
  sim.lane(3, 0, 200);
  sim.lane(4, 0, 1500);
  BatchPlan plan = sim.plan();
  while (plan.kind == WorkKind::Decode) {
    sim.run(plan);
    plan = sim.plan();
  }
  require(plan.items == std::vector<BatchItem>{{3, 200, 0}, {2, 300, 0}} && sim.run(plan) <= kGap,
          "a contended unit held " + std::to_string(rowsOf(plan)) + " rows of " + std::to_string(plan.width()) +
              " lanes");
}

// A lower priority's decode does not bound a prefill; one of its priority
// does.
void testALowerPrioritysDecodeDoesNotBoundAPrefill() {
  DenseSim sim;
  sim.lane(1, 0, 20'000, RequestPriority::Foreground);
  sim.decoder(2, RequestPriority::Background);
  require(sim.plan().items[0].tokenCount == kChunk, "lower-priority work bounded a Foreground prefill");
  sim.decoder(3, RequestPriority::Foreground);
  completeDecode(sim);
  require(sim.plan().items[0].tokenCount < kChunk, "a Foreground decoder left its priority's prefill unbounded");
}

// Neither lanes waiting for admission or memory nor lanes that only prefill
// bound a prefill: nothing of theirs waits for its units.
void testWaitingOrPrefillingPeersDoNotBoundAPrefill() {
  DenseSim sim;
  sim.lane(1, 0, 20'000);
  sim.scheduler.submit(request(2, 20'000));
  sim.scheduler.waitForResources(2);
  sim.scheduler.submit(request(3, 20'000));
  require(sim.plan().items[0].tokenCount == kChunk, "queued or resource-blocked work bounded a resident prefill");
  for (uint64_t id = 4; id <= 6; ++id)
    sim.lane(id, 0, 20'000);
  const BatchPlan plan = sim.plan();
  require(plan.width() == 1 && plan.items[0].requestId == 1 && plan.items[0].tokenCount == kChunk &&
              plan.passes == 1,
          "lanes that only prefill bounded their leader");
}

// contended_prefill_ms counts the units planning bounded, those committed
// while a lane of their priority decoded: none of a lone prompt's, its last
// among them, which leaves its lane decoding, and one beside that decoder (a
// prompt of 100 rows, one unit within the bound).
void testContendedPrefillCountsTheUnitsPlanningBounds() {
  DenseSim sim;
  sim.lane(1, 0, 3000);
  while (sim.scheduler.phase(1) == Phase::Prefill)
    sim.step();
  require(sim.scheduler.snapshot().contendedPrefill.count == 0,
          "a lone prompt's units counted as contended, its last ending beside its own decode");
  sim.lane(2, 0, 100);
  while (sim.scheduler.phase(2) == Phase::Prefill)
    sim.step();
  require(sim.scheduler.snapshot().contendedPrefill.count == 1,
          "a unit beside a decoder of its priority was not counted once");
}

// contended_prefill_ms' quantiles are the units' own times to within a
// millisecond, never above the longest: 17 units of 510 ms and 3 of 600 ms sit
// either side of the log-2 microsecond edge at 524.288 ms, where reading a
// bucket's upper edge put p95 at 1048.576 ms.
void testContendedPrefillQuantilesAreTheUnitsTimes() {
  DenseSim sim;
  sim.decoder(1);
  sim.lane(2, 0, 200'000);
  for (uint32_t unit = 0; unit < 20; ++unit) {
    while (sim.plan().kind == WorkKind::Decode)
      completeDecode(sim);
    completePrefill(sim, sim.plan(), {.wallMilliseconds = unit < 17 ? 510.0 : 600.0});
  }
  const model::LatencyStats units = sim.scheduler.snapshot().contendedPrefill;
  require(units.count == 20 && units.maximumMilliseconds == 600.0 && units.p50Milliseconds >= 510.0 &&
              units.p50Milliseconds <= 511.0 && units.p95Milliseconds == 600.0 && units.p99Milliseconds == 600.0,
          "contended units of 510 and 600 ms read p50 " + std::to_string(units.p50Milliseconds) + ", p95 " +
              std::to_string(units.p95Milliseconds) + ", p99 " + std::to_string(units.p99Milliseconds) +
              ", max " + std::to_string(units.maximumMilliseconds) + " over " + std::to_string(units.count));
}

// Units past contended_prefill_ms' millisecond buckets (4.094 s) read as the
// longest.
void testContendedPrefillPastItsBucketsReadsTheLongest() {
  DenseSim sim;
  sim.decoder(1);
  sim.lane(2, 0, 200'000);
  for (const double wall : {1.0, 4500.0, 6000.0}) {
    while (sim.plan().kind == WorkKind::Decode)
      completeDecode(sim);
    completePrefill(sim, sim.plan(), {.wallMilliseconds = wall});
  }
  const model::LatencyStats units = sim.scheduler.snapshot().contendedPrefill;
  require(units.count == 3 && units.p50Milliseconds == 6000.0 && units.p95Milliseconds == 6000.0 &&
              units.maximumMilliseconds == 6000.0,
          "contended units of 1, 4500 and 6000 ms read p50 " + std::to_string(units.p50Milliseconds) + ", p95 " +
              std::to_string(units.p95Milliseconds) + ", max " + std::to_string(units.maximumMilliseconds));
}

// A ready peer of its priority, with no decoder, does not bound a lane that
// streams its history: the Spill lane leads a group's rows beside a long
// Resident prompt as it does alone.
void testAReadyPeerDoesNotBoundAStreamingLeader() {
  Sim sim(test::kM6FlashNextQ2, limits(8192, 48));
  sim.lane(1, 45056, 40'000);
  sim.shape(1, 45056 / kPageTokens, true);
  const BatchPlan alone = sim.plan();
  sim.lane(2, 0, 200'000);
  const BatchPlan beside = sim.plan();
  require(beside.items[0].requestId == 1 && beside.items[0].tokenCount == alone.items[0].tokenCount &&
              beside.items[0].tokenCount == 8192,
          "a streaming leader beside a ready peer ran " + std::to_string(beside.items[0].tokenCount) +
              " rows, alone " + std::to_string(alone.items[0].tokenCount));
}

// A command sizes the next group from its rows' time alone: one whose time
// is not positive or not finite, whose completion added work, or that was
// abandoned between its passes sizes nothing, and an image encode ahead of
// its first pass adds nothing to it.
void testUntimedUnitsSizeNothing() {
  using Sampled = std::function<void(model::CommandSample &, const BatchPlan &)>;
  // The passes of the group after a 300-row turn whose samples `sampled`
  // changes, or that a Foreground turn abandons after its first pass.
  const auto nextPasses = [](const Sampled &sampled, bool abandoned = false) {
    Sim sim(test::kM6FlashNextQ2, limits(8192, 48));
    sim.sampled = sampled;
    sim.lane(1, 8192, 300, RequestPriority::Background);
    const BatchPlan plan = sim.plan();
    require(plan.passes == 48, "a group before any command was measured was not planned in a pass a layer");
    sim.run(plan);
    if (!abandoned) {
      while (sim.passes)
        sim.run(sim.passes->plan);
      sim.scheduler.cancel(1);
      sim.scheduler.remove(1);
    }
    sim.sampled = nullptr;
    sim.lane(2, 8192, 300, abandoned ? RequestPriority::Foreground : RequestPriority::Background);
    return sim.plan().passes;
  };
  const uint32_t timed = nextPasses({});
  require(timed < 48, "a timed command left the next group every pass");
  for (const double wall : {0.0, -1.0, std::numeric_limits<double>::quiet_NaN(),
                            std::numeric_limits<double>::infinity()})
    require(nextPasses([wall](model::CommandSample &sample, const BatchPlan &) { sample.wallMilliseconds = wall; }) ==
                48,
            "a command of " + std::to_string(wall) + " ms sized the next group");
  require(nextPasses([](model::CommandSample &sample, const BatchPlan &) { sample.representative = false; }) == 48,
          "a command whose completion added work sized the next group");
  require(nextPasses({}, true) == 48, "a command abandoned after its first pass sized the next group");
  const uint32_t encoded = nextPasses([](model::CommandSample &sample, const BatchPlan &plan) {
    if (!plan.pass) {
      sample.wallMilliseconds += 5000.0;
      sample.imageEncodeMilliseconds = 5000.0;
    }
  });
  require(encoded == timed, "an image encode ahead of a command left the next group " + std::to_string(encoded) +
                                " passes, without it " + std::to_string(timed));
}

// One lane of a command may run past a chunk (model::CommandLimits::
// lanesPastChunk), and a command holds at most the model's command rows of
// its chunks (model::ChunkFill), whatever its lanes' depths and lengths.
void testACommandHoldsOneLanePastAChunk() {
  for (const uint32_t depth : {0u, 70'000u, 150'000u, 300'000u})
    for (const uint32_t remaining : {300u, 3000u, 9000u, 20'000u})
      for (const uint32_t peer : {0u, 100'000u})
        for (const uint32_t shortest : {1000u, remaining + 1000}) {
          Sim sim(test::kM6FlashNextQ2, limits(8192, 48));
          sim.lane(1, depth, remaining);
          sim.lane(2, peer, shortest);
          sim.lane(3, peer, remaining + 2000);
          sim.lane(4, 0, remaining + 3000);
          const BatchPlan plan = sim.plan();
          model::ChunkFill fill;
          for (const BatchItem &item : plan.items)
            fill.add(item.tokenCount);
          require(fill.lanesPastChunk <= 1 && fill.rows <= 8192,
                  "a command held " + std::to_string(fill.lanesPastChunk) + " lanes past a chunk or " +
                      std::to_string(fill.rows) + " rows of its chunks");
        }
}

// --- Groups, the bound, passes -----------------------------------------------------------------------------

// A dense prompt alone runs whole: nothing waits for its units.
void testALoneDenseCommandRunsWhole() {
  Sim sim(test::kDense27B, limits(kChunk, test::kDense27B.layers));
  sim.lane(1, 0, 4096);
  const BatchPlan plan = sim.plan();
  require(plan.items[0].tokenCount == kChunk && plan.passes == 1, "a lone dense command did not run whole");
}

// A lone streamed request: a long prompt takes a group of the model's command
// rows, and a turn runs in passes each within G once a command was measured.
void testALoneStreamedRequestRunsPassesWithinG() {
  for (const test::TimingProfile &profile : atEveryTurnaround({&test::kM6FlashNextQ2})) {
    Sim sim(profile, limits(8192, 48));
    sim.lane(1, 0, 20'000);
    require(sim.plan().items[0].tokenCount == 8192, at(profile) + ": a lone long prompt did not take a group");
    for (sim.run(sim.plan()); sim.passes;)
      sim.run(sim.passes->plan);
    sim.scheduler.cancel(1);
    sim.scheduler.remove(1);
    sim.lane(2, 8192, 300);
    const BatchPlan turn = sim.plan();
    double longest = 0.0;
    for (longest = sim.run(turn); sim.passes;)
      longest = std::max(longest, sim.run(sim.passes->plan));
    require(turn.items[0].tokenCount == 300 && turn.passes > 1 && longest <= kGap,
            at(profile) + ": a lone turn ran in " + std::to_string(turn.passes) + " passes, the longest " +
                std::to_string(longest) + " ms");
    // A turn of the same shape, sized from that one, splits no finer than G
    // needs: each of its passes takes at least G/2.
    sim.scheduler.cancel(2);
    sim.scheduler.remove(2);
    sim.lane(3, 8192, 300);
    const BatchPlan again = sim.plan();
    double shortest = 0.0;
    for (shortest = sim.run(again); sim.passes;)
      shortest = std::min(shortest, sim.run(sim.passes->plan));
    require(shortest >= kGap / 2, at(profile) + ": the next turn ran in " + std::to_string(again.passes) +
                                      " passes, the shortest " + std::to_string(shortest) + " ms");
  }
}

// The pair bound is a row rule: one attention layer's pairs stay within the
// cap only by fewer rows (8192 rows fit only to 61,183, so a lane at 70,000
// halves to 4096); a block-sparse layer's rows keep the command's.
void testThePairBoundIsPerLayerAndOnlyRowsMeetIt() {
  {
    Sim sim(test::kDense27B, limits(kChunk, test::kDense27B.layers, 1,
                                    model::denseAttentionPairs(131072 - kChunk, kChunk)));
    sim.lane(1, 131072 + 8192, 20'000);
    require(sim.plan().items[0].tokenCount == kChunk / 2, "a dense lane past its window did not halve once");
  }
  {
    test::TimingProfile full = test::kM6FlashNextQ2;
    full.reach = {};
    Sim sim(full, limits(8192, 19, 1, model::denseAttentionPairs(61183, 8192)));
    sim.lane(1, 70000, 20'000);
    require(sim.plan().items[0].tokenCount == 4096, "passes kept rows the per-layer pair bound refuses");
  }
  for (const uint32_t position : {0u, 131072u, 1u << 20}) {
    Sim sim(test::kM6FlashNextQ2, limits(8192, 48, 1, model::denseAttentionPairs(262144 - kChunk, kChunk)));
    sim.lane(1, position, 20'000);
    require(sim.plan().items[0].tokenCount == 8192, "a block-sparse lane lost rows to the pair bound");
  }
}

// Every contended unit past the first commands takes at most G and its
// work's growth since the command it was sized from.
void testEveryContendedUnitWithinItsBound() {
  for (const test::TimingProfile &tuned :
       atEveryTurnaround({&test::kM6FlashNextQ2, &test::kStudio18GFlashNextQ2})) {
    const test::TimingProfile *profile = &tuned;
    Sim sim(*profile, limits(8192, profile->layers));
    sim.decoder(1);
    sim.lane(2, 0, 120'000);
    uint32_t units = 0;
    double longest = 0.0;
    while (sim.scheduler.phase(2) == Phase::Prefill && units < 400) {
      const BatchPlan plan = sim.plan();
      const double wall = sim.run(plan);
      // A unit of one layer can be no shorter.
      if (plan.kind == WorkKind::Prefill && ++units > 40 && plan.passes < profile->layers)
        longest = std::max(longest, wall / kGap);
    }
    require(longest <= 1.0, at(*profile) + ": a contended unit took " + std::to_string(longest) + " G");
  }
}

// A contended Spill lane leads commands of its group's rows, bounded by
// passes, never cut.
void testAContendedSpillLaneKeepsItsGroupRows() {
  for (const test::TimingProfile *profile : {&test::kM6FlashNextQ2, &test::kStudio18GFlashNextQ2}) {
    Sim sim(*profile, limits(8192, 48));
    sim.decoder(1);
    sim.decoder(2);
    sim.lane(3, 45056, 40'000);
    sim.shape(3, 45056 / kPageTokens, true);
    for (uint32_t command = 0; command < 30 && sim.scheduler.phase(3) == Phase::Prefill; ++command) {
      const BatchPlan plan = sim.plan();
      if (plan.kind == WorkKind::Prefill && !plan.pass) {
        const uint32_t remaining = 85056 - plan.items[0].promptOffset;
        require(plan.items[0].tokenCount == std::min(remaining, 8192u),
                std::string(profile->name) + ": a contended Spill lane lost its group's rows");
      }
      sim.run(plan);
    }
  }
}

// Beside a Spill lane streaming its history, a decoder's gaps between its
// decode commands stay within a unit's bound and one decode command, at
// every turnaround.
void testDecodeGapsBesideAStreamingLaneStayWithinTheBound() {
  for (const test::TimingProfile *base : {&test::kM6FlashNextQ2, &test::kStudio18GFlashNextQ2}) {
    for (const double turnaround : kTurnarounds) {
      const test::TimingProfile profile = withTurnaround(*base, turnaround);
      Sim sim(profile, limits(8192, profile.layers));
      sim.decoder(1);
      sim.lane(2, 45056, 80'000);
      sim.shape(2, 45056 / kPageTokens, true);
      std::optional<double> lastDecode;
      uint32_t units = 0;
      double worst = 0.0, oneLayer = 0.0;
      while (sim.scheduler.phase(2) == Phase::Prefill && units < 800) {
        const BatchPlan plan = sim.plan();
        const double wall = sim.run(plan);
        if (plan.kind == WorkKind::Prefill) {
          // A unit of one layer can be no shorter.
          if (plan.passes == profile.layers)
            oneLayer = std::max(oneLayer, wall / kGap);
          ++units;
          continue;
        }
        if (lastDecode && units > 40)
          worst = std::max(worst, (sim.now - *lastDecode - wall) / kGap);
        lastDecode = sim.now;
      }
      require(units > 40 && worst <= std::max(1.0, oneLayer),
              at(profile) + ": a decode gap beside a streaming lane reached " + std::to_string(worst) + " G");
    }
  }
}

// The TTFT simulation on the M6's profile: agent turns of 300 rows at 8K,
// arriving at `arrivals` after three rounds of as many turns together have
// sized their passes; each turn's first token ends its prompt (no admission
// here), after which it leaves, as what it waited for is what this measures.
// Returns each turn's TTFT, and in `first` the first plan.
std::vector<double> runTurns(std::span<const double> arrivals, std::optional<BatchPlan> *first = nullptr) {
  Sim sim(test::kM6FlashNextQ2, limits(8192, 48));
  for (uint64_t round = 0, id = 100; round < 3; ++round) {
    const uint64_t from = id;
    for (; id < from + arrivals.size(); ++id)
      sim.lane(id, 8192, 300);
    while (sim.scheduler.phase(from) == Phase::Prefill)
      sim.step();
    for (uint64_t lane = from; lane < id; ++lane) {
      sim.scheduler.cancel(lane);
      sim.scheduler.remove(lane);
    }
  }
  sim.now = 0.0;
  std::vector<double> ttft(arrivals.size(), -1.0);
  size_t arrived = 0, done = 0;
  while (done < arrivals.size()) {
    for (; arrived < arrivals.size() && arrivals[arrived] <= sim.now; ++arrived)
      sim.lane(arrived + 1, 8192, 300);
    const std::optional<BatchPlan> plan = sim.next();
    if (!plan) {
      sim.now = arrivals[arrived];
      continue;
    }
    if (first && !*first)
      *first = plan;
    sim.run(*plan);
    for (size_t index = 0; index < arrived; ++index)
      if (ttft[index] < 0.0 && sim.scheduler.phase(index + 1) != Phase::Prefill) {
        ttft[index] = sim.now - arrivals[index];
        sim.scheduler.cancel(index + 1);
        sim.scheduler.remove(index + 1);
        ++done;
      }
  }
  return ttft;
}

// Turns together (N = 1, 2, 4) share one command, the worst TTFT within 1.25
// times that command; turns apart wait at most for the command in flight and
// one command of all of them.
void testTurnsTtftAloneTogetherAndApart() {
  const test::TimingProfile &profile = test::kM6FlashNextQ2;
  test::TimedWork work(profile);
  const auto whole = [&](uint32_t turns) {
    std::vector<model::PrefillLane> lanes(turns, model::PrefillLane{8192, 300, 0});
    return work.times(lanes, 0, 1).wallMilliseconds;
  };
  const std::array lone{0.0};
  const double own = runTurns(lone)[0];
  for (const uint32_t count : {1u, 2u, 4u}) {
    const std::vector<double> together(count, 0.0);
    std::optional<BatchPlan> first;
    const std::vector<double> ttft = runTurns(together, &first);
    require(first && first->width() == count, std::to_string(count) + " turns together did not share a command");
    require(*std::ranges::max_element(ttft) <= 1.25 * whole(count),
            std::to_string(count) + " turns together: worst TTFT " +
                std::to_string(*std::ranges::max_element(ttft)) + " ms against their command's " +
                std::to_string(whole(count)) + " ms");
  }
  const std::array split{0.0, 1030.0};
  const std::vector<double> ttft = runTurns(split);
  require(ttft[1] <= (own - split[1]) + own + 1e-6 && ttft[0] + ttft[1] <= own + (own - split[1]) + own + 1e-6,
          "turns 1.03 s apart took " + std::to_string(ttft[0]) + " and " + std::to_string(ttft[1]) +
              " ms, past the rest of the first's command and their own, " + std::to_string(own) + " ms each");
  for (const uint32_t count : {2u, 4u})
    for (const double gap : {500.0, 1000.0, 1500.0}) {
      std::vector<double> arrivals;
      for (uint32_t index = 0; index < count; ++index)
        arrivals.push_back(index * gap);
      const std::vector<double> apart = runTurns(arrivals);
      for (size_t index = 0; index < apart.size(); ++index)
        require(apart[index] <= 1.25 * (own + whole(count)),
                std::to_string(count) + " turns " + std::to_string(int(gap)) + " ms apart: turn " +
                    std::to_string(index + 1) + " took " + std::to_string(apart[index]) + " ms");
    }
}

// --- Joins --------------------------------------------------------------------------------------------------

// A command cuts a prompt where an attention tile's rows end, but at its
// end: a long lane's 851 sparing rows join as 856, and every later command
// of it starts on a tile, so a score's bits do not follow the requests
// that shared its commands (a sparse tile walks its rows' blocks together).
void testCutsEndOnAnAttentionTile() {
  Sim sim(test::kM6FlashNextQ2, limits(8192, 48));
  sim.lane(1, 8192, 300);
  sim.lane(2, 0, 8192 + 851);
  const BatchPlan plan = sim.plan();
  require(plan.width() == 2 && plan.items[1].requestId == 2 && plan.items[1].tokenCount == 856,
          "a lane's 851 sparing rows did not join as 856: " + std::to_string(plan.width()) + " lanes, " +
              std::to_string(plan.items.back().tokenCount) + " rows last");
  while (sim.scheduler.phase(2) == Phase::Prefill) {
    const BatchPlan next = sim.plan();
    for (const BatchItem &item : next.items)
      require(item.requestId != 2 || item.promptOffset % kTileRows == 0,
              "a command started the lane at " + std::to_string(item.promptOffset));
    sim.run(next);
  }
}

// A chunk ends after the whole tiles of a lane's rows that run past it, as a
// command's end cuts a prompt (model::chunkPartRows), and the rows it leaves
// empty count against the command's: behind a turn's last 300 rows a long
// lane's 2000 sparing rows join, 1744 of them in the first chunk, whose last
// 4 rows stay empty; behind a prompt of 25 rows a peer's 8167 that finish it
// would hold the command's 8192 rows but for the first chunk's 7 empty ones,
// and wait, where behind 24 rows 8168 join.
void testAChunkEndsAfterALanesWholeTiles() {
  Sim sim(test::kM6FlashNextQ2, limits(8192, 48));
  sim.lane(1, 8192, 300);
  sim.lane(2, 0, 8192 + 2000);
  require(sim.plan().items == std::vector<BatchItem>{{1, 300, 8192}, {2, 2000, 0}},
          "a long lane's sparing rows past the chunk did not join a turn");
  for (const uint32_t first : {25u, 24u}) {
    Sim peers(test::kM6FlashNextQ2, limits(8192, 48));
    peers.lane(1, 0, first);
    peers.lane(2, 0, 8192 - first);
    const BatchPlan plan = peers.plan();
    require(plan.width() == (first % kTileRows ? 1u : 2u),
            "behind a prompt of " + std::to_string(first) + " rows a peer of the command's rest planned " +
                std::to_string(plan.width()) + " lanes");
  }
}

// A long lane's sparing rows are those past its whole commands of the
// model's command rows, however evenly its own commands would split them:
// 8192 + 300 rows alone run as 6144 and 2348, 16384 + 116 as 6144, 6144 and
// 4212, and 300 or 116 rows spare it a command beside a turn.
void testALongLaneSparesACommandWithTheRowsPastItsWholeCommands() {
  for (const uint32_t sparing : {300u, 116u}) {
    const uint32_t remaining = (sparing == 300 ? 8192 : 16384) + sparing;
    Sim sim(test::kM6FlashNextQ2, limits(8192, 48));
    sim.lane(1, 8192, 300);
    sim.lane(2, 0, remaining);
    const BatchPlan plan = sim.plan();
    require(plan.width() == 2 && plan.items[0].requestId == 1 && plan.items[1].tokenCount == wholeTiles(sparing),
            "a lane of " + std::to_string(remaining) + " rows did not join a turn with its " +
                std::to_string(sparing) + " sparing rows: " + std::to_string(plan.width()) + " lanes, " +
                std::to_string(plan.items.back().tokenCount) + " rows last");
  }
}

// A cached turn should not carry several chunks for a prompt that will
// still be waiting. The older prompt still leads once it is overdue: after two
// minutes of such turns, the most a prompt waits out, as a line of 24-row
// commands alone, some 3 s each, would price its own prefill at half an hour.
void testATurnDoesNotWaitForAPartialGroup() {
  Sim sim(test::kM6FlashNextQ2, limits(8192, 48));
  sim.lane(1, 0, 8192 + 7000);
  double took = 0.0;
  for (uint64_t id = 10; took < Scheduler::kMostOvertakenMilliseconds; ++id) {
    sim.lane(id, 32768, 24);
    require(sim.plan().items == std::vector<BatchItem>{{id, 24, 32768}}, "a turn took on a partial group");
    while (sim.scheduler.phase(id) == Phase::Prefill)
      took += sim.step();
    sim.scheduler.cancel(id);
  }
  sim.lane(1000, 0, 24);
  require(sim.plan().items.front() == BatchItem{1, 8192, 0}, "the older group did not lead once overdue");
}

// Keep the shared weight reads where both prompts finish, the first on a tile
// or off one, or a capture boundary leaves the leader short of its first
// token anyway.
void testFinishingPeersAndACutStillShareAGroup() {
  for (auto [first, second] : {std::pair{24u, 7000u}, std::pair{25u, 7000u}, std::pair{kChunk, kChunk + 1}}) {
    Sim sim(test::kM6FlashNextQ2, limits(8192, 48));
    sim.lane(1, 0, first);
    sim.lane(2, 0, second);
    require(sim.plan().items == std::vector<BatchItem>{{1, first, 0}, {2, second, 0}},
            "two finishing prompts did not share their weight reads");
  }
  Sim cut(test::kM6FlashNextQ2, limits(8192, 48));
  cut.lane(1, 0, 1024);
  cut.lane(2, 0, 8192 + 7000);
  cut.shapes.push_back({.requestId = 1, .rowCap = 512});
  require(cut.plan().items == std::vector<BatchItem>{{1, 512, 0}, {2, 7000, 0}},
          "a leader cut before its prompt's end held back a joiner");
}

// A lane that streams its history shares a command: a Spill lane's last
// rows join a short turn's command, which runs in passes.
void testAStreamingLaneSharesACommand() {
  Sim sim(test::kM6FlashNextQ2, limits(8192, 48));
  sim.lane(1, 8192, 300);
  sim.lane(2, 45056, 200);
  sim.shape(2, 45056 / kPageTokens);
  const BatchPlan plan = sim.plan();
  require(plan.items == std::vector<BatchItem>{{2, 200, 45056}, {1, 300, 8192}},
          "a lane with Index pages did not share a turn's command");
  require(plan.passes > 1, "the shared command did not run in passes");
}

// One lane whose history holds or may gain Index pages per command: a lane
// that may gain them does not join a command in passes beside one that holds
// them, and is counted; in one pass it may.
void testTwoSpillLanesNeverShareAMultiPassCommand() {
  Sim sim(test::kM6FlashNextQ2, limits(8192, 48));
  sim.decoder(9);
  sim.lane(1, 45056, 300);
  sim.shape(1, 45056 / kPageTokens);
  sim.lane(2, 45056, 200);
  sim.shape(2, 0, true);
  BatchPlan plan = sim.plan();
  while (plan.kind != WorkKind::Prefill) {
    sim.run(plan);
    plan = sim.plan();
  }
  require(plan.passes > 1 && plan.width() == 1, "two lanes with Index pages shared a command in passes");
  sim.run(plan);
  require(sim.scheduler.snapshot().indexPageConflicts == 1, "the lane left out for Index pages was not counted");
}

// Commit counts what next() planned, not a plan made again without the lanes
// prepare refused: the refused lane 3 would lead and leave no conflict.
void testTheCountersAreThoseOfThePlanCommitted() {
  Sim sim(test::kM6FlashNextQ2, limits(8192, 48));
  sim.decoder(9);
  sim.lane(1, 45056, 300);
  sim.shape(1, 45056 / kPageTokens);
  sim.lane(2, 45056, 200);
  sim.shape(2, 0, true);
  sim.lane(3, 8192, 100);
  completeDecode(sim);
  sim.excluded = {3};
  const BatchPlan plan = sim.plan();
  require(plan.kind == WorkKind::Prefill && plan.items[0].requestId != 3 && plan.width() == 1,
          "the plan without the refused lane did not leave a lane out for Index pages");
  sim.excluded.clear();
  sim.run(plan);
  require(sim.scheduler.snapshot().indexPageConflicts == 1,
          "the committed plan's Index-page conflict was not counted");
}

// --- Order and aging ----------------------------------------------------------------------------------------

// The fewest remaining rows lead: 11K, 13K, 35K whatever their order.
void testFewestRemainingRowsLead() {
  DenseSim sim;
  sim.lane(1, 0, 35'000);
  sim.lane(2, 0, 13'000);
  sim.lane(3, 0, 11'000);
  require(sim.plan().items[0].requestId == 3, "the fewest remaining rows did not lead");
}

// Of two near-equal long Spill prompts, the older, started alone, prefills to
// its end, its last command's passes included, before the younger is
// admitted: the younger is never overtaken. The shorter starts when both
// wait, the younger here. The older waits out a younger prompt of 71K, whose
// prefill took less from it than three times its own, and starts as that ends,
// so that one long prompt runs to its first token and not a share of each; a
// younger one of 131K, until its commands took overdueAfter(), two minutes
// here: it starts overdue, and from then on leads the long-prompt share of
// their prefill time, less a command, until the younger's prompt ends.
void testNearEqualLongPromptsAgeByTime() {
  Sim alone(test::kM6FlashNextQ2, limits(8192, 48));
  alone.lane(1, 0, 71'254);
  alone.shapes.push_back({.requestId = 1, .spill = true});
  alone.step();
  require(alone.passes.has_value(), "the older prompt's first command did not run in passes");
  alone.scheduler.submit(request(2, 71'220));
  const std::array younger{PrefillAdmission{2, 0}};
  while (alone.scheduler.phase(1) == Phase::Prefill) {
    require(alone.scheduler.prefillAdmissionOrder(younger, alone.in()).empty(),
            "the younger prompt was admitted while the older prefilled, at " +
                std::to_string(alone.scheduler.promptProcessed(1)) + " of its rows" +
                (alone.passes ? " and a pass of its command" : ""));
    alone.step();
  }
  require(alone.scheduler.prefillAdmissionOrder(younger, alone.in()) == std::vector<uint64_t>{2},
          "the younger prompt did not start once the older's prompt ended");
  // Both wait, and the younger, the shorter, starts.
  const std::array both{PrefillAdmission{1, 0}, PrefillAdmission{2, 0}};
  const std::array older{PrefillAdmission{1, 0}};
  const auto start = [&](Sim &sim, uint32_t prompt) {
    sim.scheduler.submit(request(1, prompt + 34));
    sim.scheduler.submit(request(2, prompt));
    require(sim.scheduler.prefillAdmissionOrder(both, sim.in()) == std::vector<uint64_t>{2},
            "admission did not start the shorter of two near-equal prompts");
    sim.scheduler.resourcesReady(2, 0);
    sim.shapes.push_back({.requestId = 2, .spill = true});
  };
  Sim whole(test::kM6FlashNextQ2, limits(8192, 48));
  start(whole, 71'220);
  while (whole.scheduler.phase(2) == Phase::Prefill) {
    require(whole.scheduler.prefillAdmissionOrder(older, whole.in()).empty(),
            "the older prompt was admitted at " + std::to_string(whole.scheduler.promptProcessed(2)) +
                " of the younger's rows, " + std::to_string(whole.now) + " ms in");
    whole.step();
  }
  require(whole.scheduler.prefillAdmissionOrder(older, whole.in()) == std::vector<uint64_t>{1},
          "the older prompt did not start once the younger's prompt ended");
  Sim sim(test::kM6FlashNextQ2, limits(8192, 48));
  start(sim, 131'220);
  // The younger's commands' time, a command's once its last pass ran.
  constexpr double kOverdue = Scheduler::kMostOvertakenMilliseconds;
  double took = 0.0, command = 0.0;
  while (sim.scheduler.prefillAdmissionOrder(older, sim.in()).empty()) {
    require(took < kOverdue, "the older prompt was not admitted once overdue");
    const BatchPlan plan = sim.plan();
    command = (plan.pass ? command : 0.0) + sim.run(plan);
    took += plan.pass + 1 == plan.passes ? command : 0.0;
  }
  require(took >= kOverdue, "the older prompt was admitted after " + std::to_string(took) +
                                " ms of the younger's commands, before it was overdue");
  sim.scheduler.resourcesReady(1, 0);
  sim.shapes.push_back({.requestId = 1, .spill = true});
  while (sim.passes)
    sim.step();
  require(sim.plan().items[0].requestId == 1, "the overdue older prompt did not lead the next command");
  double prefill = 0.0, led = 0.0, longest = 0.0;
  while (sim.scheduler.phase(2) == Phase::Prefill) {
    const BatchPlan plan = sim.plan();
    const double wall = sim.run(plan);
    if (plan.kind != WorkKind::Prefill)
      continue;
    command = (plan.pass ? command : 0.0) + wall;
    longest = std::max(longest, command);
    prefill += wall;
    led += plan.items[0].requestId == 1 ? wall : 0.0;
  }
  require(led >= SchedulerConfig{}.longPromptShare * prefill - longest && led < prefill,
          "the older prompt led " + std::to_string(led) + " ms of the two prompts' " + std::to_string(prefill) +
              " ms of prefill until the younger's prompt ended");
}

// A queued prompt starts only when the next command serves it and leaves it
// waiting for no other prompt: the command ends its prompt, it leads, it is
// overdue, or every lane before it ends its prompt there and none is a Spill
// lane (two Spill lanes prefill together only as the later one leads). So the
// 57,664 prompt stays queued though its 320 rows past its whole commands fit
// beside the Spill lane's last command.
void testALongPromptStartsOnlyToLead() {
  const auto spill = [](Sim &sim, uint64_t id) { sim.shapes.push_back({.requestId = id, .spill = true}); };
  const auto round = [&](Sim &sim, uint32_t second, uint32_t third) {
    sim.lane(3, 0, 59'043);
    while (sim.scheduler.phase(3) == Phase::Prefill)
      sim.step();
    sim.lane(1, 0, second);
    spill(sim, 1);
    sim.scheduler.submit(request(2, third));
    const std::array later{PrefillAdmission{2, 0}};
    while (sim.scheduler.phase(1) == Phase::Prefill) {
      require(sim.scheduler.prefillAdmissionOrder(later, sim.in()).empty(),
              "the third prompt, " + std::to_string(third) + " tokens, started to join the second's command at " +
                  std::to_string(sim.scheduler.promptProcessed(1)) + " of its rows");
      sim.step();
    }
    require(sim.scheduler.prefillAdmissionOrder(later, sim.in()) == std::vector<uint64_t>{2},
            "the third prompt, " + std::to_string(third) + " tokens, did not start once it led");
  };
  Sim fits(test::kStudio18GFlashNextQ2, limits(8192, 48));
  round(fits, 57'644, 57'664);
  Sim sim(test::kStudio18GFlashNextQ2, limits(8192, 48));
  round(sim, 59'020, 59'054);
  sim.scheduler.cancel(2);
  sim.scheduler.remove(2);
  sim.lane(4, 0, 6144);
  sim.scheduler.submit(request(5, 3 * 8192 + 1710));
  const std::array next{PrefillAdmission{5, 0}};
  require(sim.scheduler.prefillAdmissionOrder(next, sim.in()) == std::vector<uint64_t>{5},
          "a prompt that leads once the command ends the Resident one ahead of it did not start beside it");
  spill(sim, 4);
  require(sim.scheduler.prefillAdmissionOrder(next, sim.in()).empty(),
          "a prompt that leads once the command ends the Spill one ahead of it started beside it");
  Sim chunk(test::kStudio18GFlashNextQ2, limits(8192, 48));
  chunk.lane(1, 0, 1000);
  chunk.scheduler.submit(request(2, 1048));
  const std::array whole{PrefillAdmission{2, 0}};
  require(chunk.scheduler.prefillAdmissionOrder(whole, chunk.in()) == std::vector<uint64_t>{2},
          "a prompt the next command ends did not start beside its leader");
}

// A start restoring its prefix from the SSD cache runs in no command before
// its read lands, and holds back only a prompt that it would then lead: beside
// 3000 rows to go, a prompt of 3100, left 1052 by its first command, starts;
// one of 5200, left 3152, stays queued.
void testARestoringStartHoldsBackWhatItWouldLead() {
  // Whether a cold prompt of `prompt` rows starts beside a start of
  // `priority` restoring to `cached` with `restoring` rows to go.
  const auto starts = [](Sim &sim, uint32_t cached, uint32_t restoring, uint32_t prompt,
                         RequestPriority priority = RequestPriority::Normal) {
    sim.scheduler.submit(request(1, cached + restoring, priority));
    sim.restoring.push_back({1, cached});
    sim.scheduler.submit(request(2, prompt));
    const std::array candidate{PrefillAdmission{2, 0}};
    return sim.scheduler.prefillAdmissionOrder(candidate, sim.in()) == std::vector<uint64_t>{2};
  };
  for (const auto &[restoring, prompt, priority, expected] :
       {std::tuple{640u, 1500u, RequestPriority::Normal, true},
        {3000u, 3100u, RequestPriority::Normal, true},
        {3000u, 5200u, RequestPriority::Normal, false},
        {162u, 226u, RequestPriority::Foreground, true},
        {162u, 3100u, RequestPriority::Foreground, false}}) {
    DenseSim sim;
    require(starts(sim, 64, restoring, prompt, priority) == expected,
            "a prompt of " + std::to_string(prompt) + " rows " + (expected ? "did not start" : "started") +
                " beside a start of priority " + std::to_string(static_cast<int>(priority)) + " restoring with " +
                std::to_string(restoring) + " rows to go");
  }
  Sim pair(test::kStudio18GFlashNextQ2, limits(8192, 48));
  pair.shapes.push_back({.requestId = 1});
  require(!starts(pair, 56'644, 1000, 57'664), "the second of the near-equal pair started beside the first's restore");
}

// A long lane under a stream of short arrivals of its priority waits behind
// them until their commands took overdueAfter() from it, at four lanes three
// times its own prefill, then leads the long-prompt share of the prefill time:
// its prompt ends within its own time over that share, the wait, and an
// arrival's command for each of its own and one more.
void testAgingBoundsALongLaneUnderArrivals() {
  DenseSim sim;
  sim.lane(1, 0, 6 * kChunk);
  double cost = 0.0;
  for (uint32_t command = 0; command < 6; ++command) {
    const std::array item{BatchItem{1, kChunk, command * kChunk}};
    cost += sim.work.times(sim.lanes(item), 0, 1).wallMilliseconds;
  }
  // A shorter prompt arrives as each one before it ends.
  uint64_t arrival = 0;
  double longest = 0.0;
  while (sim.scheduler.phase(1) == Phase::Prefill && arrival < 1000) {
    if (!arrival || sim.scheduler.phase(arrival) != Phase::Prefill) {
      if (arrival) {
        sim.scheduler.cancel(arrival);
        sim.scheduler.remove(arrival);
      }
      sim.lane(arrival = arrival ? arrival + 1 : 100, 0, 1500);
    }
    longest = std::max(longest, sim.step());
  }
  require(sim.scheduler.phase(1) != Phase::Prefill &&
              sim.now <= cost / SchedulerConfig{}.longPromptShare +
                             overdueAfter(model::ExecutionLimits::defaultLanes, 0.0, kGap, cost) + 7 * longest,
          "the long lane's prompt ended after " + std::to_string(sim.now) + " ms, past its " + std::to_string(cost) +
              " ms over the long-prompt share");
}

// A prompt waits for later arrivals by its own length: beside 300-row prompts,
// each its own command, one at a time, the next as the last one ends, it leads
// once they took from it, at four lanes, three times what it takes to prefill
// itself, and seven times at eight, which 64 count as: one of 1,900 rows after
// 17 and 41 s, where units of G alone led it after 1.5 and 3.5 s, two and four
// of their commands, and one of three chunks after a minute at four; that one
// at 64, and one of eight chunks at either, after two minutes, the most a
// prompt waits out. 1,900 rows past a history of 56K take half as long again
// as at a prompt's start, and wait as much longer.
void testAPromptWaitsByItsOwnLength() {
  for (const uint32_t lanes : {model::ExecutionLimits::defaultLanes, model::ExecutionLimits::maximumBatchWidth})
    for (const auto &[position, rows] :
         {std::pair{0u, 1900u}, {28 * kChunk, 1900u}, {0u, 3 * kChunk}, {0u, 8 * kChunk}}) {
      DenseSim sim(0.0, lanes);
      measureTurns(sim);
      double own = 0.0;
      for (uint32_t at = 0; at < rows; at += kChunk) {
        const std::array part{BatchItem{1, std::min(kChunk, rows - at), position + at}};
        own += sim.work.times(sim.lanes(part), 0, 1).wallMilliseconds;
      }
      sim.lane(1, position, rows);
      double took = 0.0;
      for (uint64_t id = 10; took < 300'000.0; ++id) {
        sim.lane(id, 0, 300);
        const BatchPlan plan = sim.plan();
        if (plan.items.front().requestId == 1)
          break;
        took += sim.run(plan);
        sim.scheduler.cancel(id);
        sim.scheduler.remove(id);
      }
      const double overdue = overdueAfter(lanes, 0.0, kGap, own);
      require(took >= 0.9 * overdue && took <= 1.1 * overdue,
              "at " + std::to_string(lanes) + " lanes a prompt of " + std::to_string(rows) + " rows at " +
                  std::to_string(position) + " led after " + std::to_string(took) +
                  " ms of later arrivals' commands, not some " + std::to_string(overdue));
    }
}

// A prompt's wait is priced by commands of its own kind. On a target whose
// experts are resident, a lane whose history has Index pages runs in groups
// that read it, and the others run whole: at two lanes, behind 300-row
// arrivals, a prompt of 10,000 rows waits out its own five commands' time,
// whatever the groups that ran last took, and one of 20,000 past 44K of history
// its three groups' time, each with one fixed part.
void testAPromptWaitsByItsOwnCommandsCost() {
  constexpr uint32_t kHistory = 22 * kChunk, kGroupRows = 8192;
  const model::CommandLimits two = limits(kGroupRows, 48, 1, std::numeric_limits<uint64_t>::max(), 2);
  const auto lane = [](Sim &sim, uint64_t id, uint32_t position, uint32_t rows) {
    sim.lane(id, position, rows);
    if (position)
      sim.shape(id, position / kPageTokens);
  };
  // Whole commands first, then as many groups: a line that took both would
  // weigh the groups more.
  const auto measure = [&](Sim &sim) {
    uint64_t id = 1000;
    for (const uint32_t position : {0u, kHistory})
      for (uint32_t round = 0; round < 4; ++round)
        for (const uint32_t rows : {300u, position ? kGroupRows : kChunk, 1000u}) {
          lane(sim, ++id, position, rows);
          while (sim.scheduler.phase(id) == Phase::Prefill)
            sim.step();
          sim.scheduler.cancel(id);
          sim.scheduler.remove(id);
        }
  };
  for (const auto &[position, rows] : {std::pair{0u, 10'000u}, {kHistory, 20'000u}}) {
    Sim alone(test::kStoreLessSpillFlashNext, two, 0.0);
    measure(alone);
    lane(alone, 1, position, rows);
    const double start = alone.now;
    while (alone.scheduler.phase(1) == Phase::Prefill)
      alone.step();
    const double own = alone.now - start;
    Sim sim(test::kStoreLessSpillFlashNext, two, 0.0);
    measure(sim);
    lane(sim, 1, position, rows);
    double took = 0.0;
    for (uint64_t id = 10; took < 300'000.0; ++id) {
      sim.lane(id, 0, 300);
      const BatchPlan plan = sim.plan();
      if (plan.items.front().requestId == 1)
        break;
      took += sim.run(plan);
      sim.scheduler.cancel(id);
      sim.scheduler.remove(id);
    }
    require(took >= 0.9 * own && took <= 1.1 * own,
            "a prompt of " + std::to_string(rows) + " rows at " + std::to_string(position) + " led after " +
                std::to_string(took) + " ms of later arrivals' commands, its own taking " + std::to_string(own));
  }
}

// A prompt waiting for a lane is overtaken as a lane is: once commands that
// end later arrivals' short prompts, a few hundred rows each, took a full
// batch's other lanes' units of G from it, seven at most
// (Scheduler::kOvertakeLanes), here of a G its own prefill stays within, the
// 14K prompt, whose rows past its whole chunks do not fit beside them, is
// overdue and starts, ahead of the next short arrival, and leads the next
// command; served, it is no longer, and the short arrival leads. At two, four
// and eight lanes, at 32 and 64 lanes, which wait out seven units as eight do,
// and with commands whose completion added work, as a Neural Engine FFN run
// again does, whose time prices no later command and still ages the prompt; one
// whose time is not finite or is below none ages it not at all, and the timed
// commands that follow make it overdue as before.
void testAWaitingPromptIsOverdueAfterAFullBatchsUnits() {
  for (const auto &[lanes, representative] :
       {std::pair{2U, true}, std::pair{model::ExecutionLimits::defaultLanes, true}, std::pair{8U, true},
        std::pair{32U, true}, std::pair{model::ExecutionLimits::maximumBatchWidth, true},
        std::pair{model::ExecutionLimits::defaultLanes, false}}) {
    DenseSim sim(0.0, lanes, kLongGap);
    sim.sampled = [representative](model::CommandSample &sample, const BatchPlan &) {
      sample.representative = representative;
    };
    sim.scheduler.submit(request(1, 6 * kChunk + 1900));
    const std::array waiting{PrefillAdmission{1, 0}};
    double took = 0.0;
    for (uint64_t id = 10; took < overdueAfter(lanes, 0.0, kLongGap); ++id) {
      sim.lane(id, 0, 300);
      require(sim.scheduler.prefillAdmissionOrder(waiting, sim.in()).empty(),
              "the waiting prompt started after " + std::to_string(took) + " ms of later arrivals' commands");
      took += sim.step();
      require(sim.scheduler.phase(id) == Phase::Decode, "a short arrival did not end its prompt in one command");
      sim.scheduler.cancel(id);
      sim.scheduler.remove(id);
    }
    sim.scheduler.submit(request(20, 300));
    const std::array both{PrefillAdmission{1, 0}, PrefillAdmission{20, 0}};
    require(sim.scheduler.prefillAdmissionOrder(both, sim.in()).front() == 1,
            "the waiting prompt did not start ahead of a short arrival once overdue");
    sim.scheduler.resourcesReady(1, 0);
    sim.scheduler.resourcesReady(20, 0);
    const BatchPlan first = sim.plan();
    require(first.items == std::vector<BatchItem>{{1, kChunk, 0}}, "the overdue prompt did not lead the next command");
    sim.run(first);
    require(sim.plan().items[0].requestId == 20, "served, the prompt stayed overdue");
  }
  constexpr double kOverdue = overdueAfter(model::ExecutionLimits::defaultLanes, 0.0, kLongGap);
  for (const double wall : {-kOverdue, std::numeric_limits<double>::quiet_NaN()}) {
    DenseSim sim(0.0, model::ExecutionLimits::defaultLanes, kLongGap);
    sim.scheduler.submit(request(1, 6 * kChunk + 1900));
    uint64_t id = 10;
    // Runs later arrivals' commands until they took overdueAfter(), and
    // whether the waiting prompt then starts ahead of the next short arrival.
    const auto overdue = [&] {
      for (double took = 0.0; took < kOverdue; ++id) {
        sim.lane(id, 0, 300);
        took += sim.step();
        sim.scheduler.cancel(id);
        sim.scheduler.remove(id);
      }
      sim.scheduler.submit(request(id, 300));
      const std::array both{PrefillAdmission{1, 0}, PrefillAdmission{id, 0}};
      const bool leads = sim.scheduler.prefillAdmissionOrder(both, sim.in()).front() == 1;
      sim.scheduler.cancel(id);
      sim.scheduler.remove(id++);
      return leads;
    };
    sim.sampled = [wall](model::CommandSample &sample, const BatchPlan &) { sample.wallMilliseconds = wall; };
    require(!overdue(), "commands of " + std::to_string(wall) + " ms made the waiting prompt overdue");
    sim.sampled = nullptr;
    require(overdue(), "after commands of " + std::to_string(wall) +
                           " ms, timed ones left the waiting prompt short of overdue");
  }
}

// A join pays back its rows' share of its command's time, not the wait: a
// prompt that later arrivals' 360-row commands passed over while it waited for
// a lane, short of overdueAfter(), takes a lane and joins the next with the 128
// rows past its whole chunks, which pays back 128 of the command's 488 rows'
// time. It is overdue and leads once the commands that pass it over then took
// the rest: two at eight lanes, past the one after which its wait, nothing paid
// back, would have been overdue, where a join that started its count again left
// it behind as many as before. G is one its own prefill stays within.
void testAJoinPaysBackItsRowsShareOfTheWait() {
  constexpr uint32_t kLanes = 8;
  constexpr double kOverdue = overdueAfter(kLanes, 0.0, kLongGap);
  DenseSim sim(0.0, kLanes, kLongGap);
  sim.scheduler.submit(request(1, 4 * kChunk + 128));
  uint64_t id = 10;
  // The next later arrival's 360 rows and the plan that serves them, and its
  // run, which ends them.
  const auto arrival = [&] {
    sim.lane(id, 0, 360);
    return sim.plan();
  };
  const auto run = [&](const BatchPlan &plan) {
    const double wall = sim.run(plan);
    require(sim.scheduler.phase(id) == Phase::Decode, "a later arrival did not end its prompt in one command");
    sim.scheduler.cancel(id);
    sim.scheduler.remove(id++);
    return wall;
  };
  double waited = run(arrival());
  const double turn = waited;
  while (waited + turn < kOverdue)
    waited += run(arrival());
  sim.scheduler.resourcesReady(1, 0);
  const BatchPlan joined = arrival();
  require(joined.items == std::vector<BatchItem>{{id, 360, 0}, {1, 128, 0}},
          "the prompt did not join a later arrival's command with the 128 rows past its whole chunks");
  // The commands that pass it over until its wait, nothing paid back, is
  // overdue: its join's share keeps it behind the next too.
  const auto unpaid = static_cast<uint32_t>(std::ceil((kOverdue - waited) / turn));
  waited -= run(joined) * 128 / rowsOf(joined);
  require(waited + unpaid * turn < kOverdue,
          "the join's share does not keep the prompt behind a command its whole wait would lead");
  uint32_t passedOver = 0;
  for (BatchPlan plan = arrival(); plan.items.front().requestId != 1; plan = arrival(), ++passedOver) {
    require(waited < kOverdue, "the prompt did not lead once its wait less its join's share was overdue");
    waited += run(plan);
  }
  require(waited >= kOverdue && passedOver > unpaid && passedOver < kLanes - 1,
          "the prompt led after " + std::to_string(passedOver) + " commands passed it over past its join, at " +
              std::to_string(waited) + " of " + std::to_string(kOverdue) + " ms");
}

// A turn is a prefill command and the decode cycles before it. Beside eight
// decoding lanes of 64, a 327-row prompt that memory refuses a lane waits out,
// for each later arrival's 100-row prompt that takes one, four cycles and that
// prompt's command: it leads admission once it waited overdueAfter(), of which
// the commands are less than a quarter. Cycles that ended before it was sent,
// and those before an earlier arrival's command, take nothing from it.
void testATurnCountsTheDecodeBeforeIt() {
  constexpr uint32_t kLanes = model::ExecutionLimits::maximumBatchWidth;
  constexpr double kOverdue = overdueAfter(kLanes, kDecodeShare);
  Sim sim(test::kM635B, limits(kChunk, 1, 1, std::numeric_limits<uint64_t>::max(), kLanes));
  for (uint64_t id = 1; id <= 8; ++id)
    sim.decoder(id);
  const auto decode = [&] {
    const BatchPlan plan = sim.plan();
    require(plan.kind == WorkKind::Decode, "a prompt without a lane ran");
    sim.run(plan);
  };
  // Starts the prompt and runs it to its end: its commands' time.
  const auto serve = [&](uint64_t id) {
    sim.scheduler.resourcesReady(id, 0);
    double commands = 0.0;
    while (sim.scheduler.phase(id) == Phase::Prefill) {
      const BatchPlan plan = sim.plan();
      const double wall = sim.run(plan);
      commands += plan.kind == WorkKind::Prefill ? wall : 0.0;
    }
    sim.scheduler.cancel(id);
    sim.scheduler.remove(id);
    return commands;
  };
  sim.scheduler.submit(request(20, 100));
  while (sim.now < kOverdue)
    decode();
  sim.scheduler.submit(request(21, 327));
  sim.scheduler.waitForResources(21);
  while (sim.now < 2 * kOverdue)
    decode();
  serve(20);
  const double from = sim.now;
  double commands = 0.0;
  for (uint64_t id = 30;; ++id) {
    sim.scheduler.submit(request(id, 100));
    const std::array both{PrefillAdmission{21, 0}, PrefillAdmission{id, 0}};
    const bool leads = sim.scheduler.prefillAdmissionOrder(both, sim.in()).front() == 21;
    const double waited = sim.now - from;
    require(leads == (waited >= kOverdue), "after " + std::to_string(waited) + " ms of later arrivals' turns, of " +
                                               std::to_string(kOverdue) + " ms, the waiting prompt " +
                                               (leads ? "led" : "did not lead"));
    if (leads)
      break;
    for (uint32_t cycle = 0; cycle < 4; ++cycle)
      decode();
    commands += serve(id);
  }
  require(commands < kOverdue / 4, "the later arrivals' commands took " + std::to_string(commands) + " ms");
}

// A turn holds the decode cycles of its priority alone, as it holds its
// priority's commands: a later arrival's command after Normal cycles of
// overdueAfter() makes a waiting Normal prompt overdue, and after as many
// Foreground cycles, which it waited out below them, it does not.
void testATurnCountsItsPrioritysDecodeAlone() {
  constexpr double kOverdue = overdueAfter(model::ExecutionLimits::defaultLanes, kDecodeShare);
  for (const RequestPriority priority : {RequestPriority::Normal, RequestPriority::Foreground}) {
    Sim sim(test::kM635B);
    sim.decoder(1, priority);
    sim.scheduler.submit(request(2, 327));
    while (sim.now < kOverdue)
      sim.step();
    sim.scheduler.cancel(1);
    sim.lane(3, 0, 100);
    while (sim.scheduler.phase(3) == Phase::Prefill)
      sim.step();
    sim.scheduler.submit(request(4, 100));
    const std::array both{PrefillAdmission{2, 0}, PrefillAdmission{4, 0}};
    require((sim.scheduler.prefillAdmissionOrder(both, sim.in()).front() == 2) ==
                (priority == RequestPriority::Normal),
            "cycles of priority " + std::to_string(static_cast<int>(priority)) +
                " before a Normal command did not count by their priority");
  }
}

// A promotion starts a prompt's wait behind later arrivals over, the decode it
// waited out before it too: a Normal prompt that Normal cycles kept waiting
// for overdueAfter(), then promoted as a Foreground lane starved it, is not
// overdue among Foreground prompts after one later arrival's command.
void testAPromotionStartsTheWaitOver() {
  Sim sim(test::kM635B);
  sim.decoder(1);
  sim.scheduler.submit(request(2, 327));
  while (sim.now < overdueAfter(model::ExecutionLimits::defaultLanes, kDecodeShare))
    sim.step();
  sim.scheduler.cancel(1);
  sim.decoder(3, RequestPriority::Foreground);
  sim.scheduler.promoteStarved(0.0, nullptr);
  sim.scheduler.promoteStarved(10'000.0, nullptr);
  require(sim.scheduler.priority(2) == RequestPriority::Foreground, "10 s of starvation did not promote the prompt");
  sim.scheduler.cancel(3);
  sim.lane(4, 0, 100, RequestPriority::Foreground);
  while (sim.scheduler.phase(4) == Phase::Prefill)
    sim.step();
  sim.scheduler.submit(request(5, 100, RequestPriority::Foreground));
  const std::array both{PrefillAdmission{2, 0}, PrefillAdmission{5, 0}};
  require(sim.scheduler.prefillAdmissionOrder(both, sim.in()).front() == 5,
          "the promoted prompt led its new priority by the decode it waited out below it");
}

// A promoted prompt waits out units of G alone among its new priority,
// whatever its length, as its promotion buys one command and each starts the
// wait over: a Normal prompt of eight chunks beside Foreground prompts of 300
// rows, one at a time, the next as the last ends, leads each of its commands
// within the 10 s that promote it, those units, or where longer the time its
// last command takes the long-prompt share of, and two commands of theirs. By
// its own length each would wait up to two minutes of them.
void testAPromotedPromptWaitsOutUnitsOfGAlone() {
  DenseSim sim;
  measureTurns(sim);
  sim.lane(1, 0, 8 * kChunk);
  sim.scheduler.promoteStarved(sim.now, nullptr);
  constexpr double kShare = SchedulerConfig{}.longPromptShare;
  double last = sim.now, theirs = 0.0, own = 0.0;
  uint32_t commands = 0;
  for (uint64_t id = 10; sim.scheduler.phase(1) == Phase::Prefill; ++id) {
    sim.lane(id, 0, 300, RequestPriority::Foreground);
    sim.scheduler.promoteStarved(sim.now, nullptr);
    const BatchPlan plan = sim.plan();
    const double wall = sim.run(plan);
    if (plan.items.front().requestId == 1) {
      const double waited = sim.now - wall - last;
      require(waited <= std::max(10'000.0 + overdueAfter(), own * (1.0 - kShare) / kShare) + 2 * theirs,
              "command " + std::to_string(commands + 1) + " of the promoted prompt waited " + std::to_string(waited) +
                  " ms behind Foreground prompts");
      last = sim.now;
      own = wall;
      ++commands;
    } else {
      theirs = std::max(theirs, wall);
    }
    sim.scheduler.cancel(id);
    sim.scheduler.remove(id);
  }
  require(commands == 8, "the prompt of eight chunks ran in " + std::to_string(commands) + " commands");
}

// Runs the decode cycles before the next prefill command, and plans that.
BatchPlan nextPrefill(Sim &sim) {
  BatchPlan plan = sim.plan();
  for (; plan.kind == WorkKind::Decode; plan = sim.plan())
    sim.run(plan);
  return plan;
}

// A command that serves a prompt pays back its rows' share of its turn, the
// decode before it too: beside four decoding lanes, a prompt of a chunk and
// 128 rows that later arrivals' 100-row turns passed over for half of
// overdueAfter() waits out a quarter of it in decode, takes a lane and joins
// the next arrival's command with the 128 rows past its chunk, 128 of 228. It
// leads once the turns that pass it over then took the rest. G is one its own
// prefill stays within.
void testAJoinPaysBackItsShareOfTheDecodeToo() {
  constexpr uint32_t kLanes = 8;
  constexpr double kOverdue = overdueAfter(kLanes, kDecodeShare, 2 * kGap);
  Sim sim(test::kM635B, limits(kChunk, 1, 1, std::numeric_limits<uint64_t>::max(), kLanes), kDecodeShare, {},
          2 * kGap);
  for (uint64_t id = 1; id <= 4; ++id)
    sim.decoder(id);
  sim.scheduler.submit(request(5, kChunk + 128));
  uint64_t id = 10;
  double waited = 0.0, from = sim.now;
  const auto beside = [&] {
    sim.lane(id, 0, 100);
    return nextPrefill(sim);
  };
  // Runs a later arrival's command: its turn's time.
  const auto run = [&](const BatchPlan &plan) {
    sim.run(plan);
    sim.scheduler.cancel(id);
    sim.scheduler.remove(id++);
    return sim.now - std::exchange(from, sim.now);
  };
  while (waited < kOverdue / 2)
    waited += run(beside());
  while (sim.now - from < kOverdue / 4)
    sim.step();
  sim.scheduler.resourcesReady(5, 0);
  const BatchPlan joined = beside();
  require(joined.items == std::vector<BatchItem>{{id, 100, 0}, {5, 128, 0}},
          "the prompt did not join a later arrival's command with the 128 rows past its chunk");
  waited -= run(joined) * 128 / rowsOf(joined);
  for (BatchPlan plan = beside(); plan.items.front().requestId != 5; plan = beside()) {
    require(waited < kOverdue, "the prompt did not lead once its wait less its join's share was overdue");
    waited += run(plan);
  }
  require(waited >= kOverdue,
          "the prompt led at " + std::to_string(waited) + " of " + std::to_string(kOverdue) + " ms");
}

// One 1500-row prompt at a time, the next as the one before it ends: the next
// prefill command's leader and its time.
std::pair<uint64_t, double> stepBesideArrivals(Sim &sim, uint64_t &arrival) {
  if (sim.scheduler.phase(arrival) != Phase::Prefill) {
    sim.scheduler.cancel(arrival);
    sim.scheduler.remove(arrival);
    sim.lane(++arrival, 0, 1500);
  }
  const BatchPlan plan = nextPrefill(sim);
  return {plan.items.front().requestId, sim.run(plan)};
}

// Time no long prompt took is not kept for later: after a minute of 1500-row
// prompts alone, a long prompt beside more of them leads, from its first
// command, the long-prompt share of the prefill time to its prompt's end,
// within a command, and above it its last too, which a command of its own
// ends, not that minute's share too, nor that of the time it waited to be
// overdue. At two lanes, where a count of one command in a row led it every
// other command.
void testTimeNoLongPromptTookIsNotKept() {
  DenseSim sim(0.0, 2);
  uint64_t arrival = 100;
  sim.lane(arrival, 0, 1500);
  while (sim.now < 60'000.0)
    stepBesideArrivals(sim, arrival);
  sim.lane(1, 0, 8 * kChunk);
  double prefill = 0.0, led = 0.0, longest = 0.0;
  while (sim.scheduler.phase(1) == Phase::Prefill && sim.now < 600'000.0) {
    const auto [leader, wall] = stepBesideArrivals(sim, arrival);
    if (!led && leader != 1)
      continue;
    prefill += wall;
    led += leader == 1 ? wall : 0.0;
    longest = std::max(longest, wall);
  }
  const double share = SchedulerConfig{}.longPromptShare * prefill;
  require(sim.scheduler.phase(1) != Phase::Prefill && led <= share + 2 * longest && led >= share - longest,
          "after a minute without a long prompt, one led " + std::to_string(led) + " ms of " +
              std::to_string(prefill) + " ms of prefill to its prompt's end");
}

// However many long prompts wait, they share the long-prompt share: two beside
// 1500-row prompts arriving one at a time lead together, from the first of them
// to lead, that share of the
// prefill time to both their prompts' ends, within a command, and above it a
// command each too, their last, which a command of its own ends, the older to
// its prompt's end first, where each one's count of commands led it every
// fourth. Commands whose completion added work, whose time prices no later
// command, add their share as others do.
void testLongPromptsShareTheLongPromptShare() {
  for (const bool representative : {true, false}) {
    DenseSim sim;
    sim.sampled = [representative](model::CommandSample &sample, const BatchPlan &) {
      sample.representative = representative;
    };
    sim.lane(1, 0, 6 * kChunk);
    sim.lane(2, 0, 6 * kChunk);
    uint64_t arrival = 100;
    sim.lane(arrival, 0, 1500);
    const auto prefilling = [&](uint64_t id) { return sim.scheduler.phase(id) == Phase::Prefill; };
    double prefill = 0.0, led = 0.0, longest = 0.0;
    while ((prefilling(1) || prefilling(2)) && sim.now < 900'000.0) {
      const auto [leader, wall] = stepBesideArrivals(sim, arrival);
      require(leader != 2 || !prefilling(1), "the younger long prompt led before the older's prompt ended");
      if (!led && leader > 2)
        continue;
      prefill += wall;
      led += leader <= 2 ? wall : 0.0;
      longest = std::max(longest, wall);
      for (const uint64_t id : {1u, 2u})
        if (sim.scheduler.phase(id) == Phase::Decode)
          sim.scheduler.cancel(id);
    }
    const double share = SchedulerConfig{}.longPromptShare * prefill;
    require(!prefilling(1) && !prefilling(2) && led <= share + 3 * longest && led >= share - longest,
            "two long prompts led " + std::to_string(led) + " ms of " + std::to_string(prefill) +
                " ms of prefill to their prompts' ends");
  }
}

// The long-prompt share holds long prompts alone, by the rows they have left:
// with it spent by an overdue long prompt's command, a 1900-row prompt, or a
// long one at its last chunk, either of which a command of its own ends, is
// overdue once later arrivals' 300-row commands took overdueAfter() from it,
// at two lanes its own prefill's time, and leads, ahead of them and of the
// older long prompt, which they passed over as long.
void testAShortPromptIsOverdueWhateverTheShare() {
  for (const auto &[position, rows] : {std::pair{0u, 1900u}, std::pair{5 * kChunk, kChunk}}) {
    const std::string prompt = position ? "the long prompt at its last chunk" : "the 1900-row prompt";
    DenseSim sim(0.0, 2);
    sim.lane(1, 0, 6 * kChunk);
    uint64_t id = 10;
    const auto end = [&] {
      require(sim.scheduler.phase(id) == Phase::Decode, "a later arrival did not end its prompt in one command");
      sim.scheduler.cancel(id);
      sim.scheduler.remove(id++);
    };
    sim.lane(id, 0, 300);
    for (BatchPlan plan = sim.plan(); plan.items.front().requestId != 1; plan = sim.plan()) {
      sim.run(plan);
      end();
      sim.lane(id, 0, 300);
    }
    sim.step();
    sim.step();
    end();
    sim.lane(2, position, rows);
    const std::array part{BatchItem{2, rows, position}};
    const double own = sim.work.times(sim.lanes(part), 0, 1).wallMilliseconds;
    double took = 0.0;
    uint64_t leader = 0;
    for (;; end()) {
      sim.lane(id, 0, 300);
      const BatchPlan plan = sim.plan();
      leader = plan.items.front().requestId;
      if (leader != id)
        break;
      took += sim.run(plan);
    }
    const double overdue = overdueAfter(2, 0.0, kGap, own);
    require(leader == 2 && took >= 0.8 * overdue && took <= 1.2 * overdue,
            "lane " + std::to_string(leader) + " led after " + std::to_string(took) +
                " ms of later arrivals' commands, not " + prompt + " after some " + std::to_string(overdue) +
                ", the long-prompt share spent");
  }
}

// The time the long-prompt share lost to overdue long prompts (long_prompt_ms).
double longPromptTaken(const Sim &sim) {
  double result = 0.0;
  for (const SchedulerSnapshot::Units &units : sim.scheduler.snapshot().units)
    result += units.longPromptMilliseconds;
  return result;
}

// Decode cycles count toward a long prompt's wait and add nothing to the
// long-prompt share, a share of prefill time: beside a decoding lane, a
// 6-chunk prompt among 1500-row arrivals takes from it, from the first unit it
// took until a command of its own would end it, at most that share of the
// prefill time and a unit, and less by three at most.
void testDecodeAddsNothingToTheLongPromptShare() {
  DenseSim sim(kDecodeShare);
  sim.decoder(2);
  uint64_t arrival = 100;
  sim.lane(1, 0, 6 * kChunk);
  sim.lane(arrival, 0, 1500);
  double prefill = 0.0, longest = 0.0;
  while (sim.scheduler.promptProcessed(1) < 5 * kChunk && sim.now < 900'000.0) {
    const double wall = stepBesideArrivals(sim, arrival).second;
    prefill = longPromptTaken(sim) > 0.0 ? prefill + wall : 0.0;
    longest = std::max(longest, wall);
  }
  const double share = SchedulerConfig{}.longPromptShare * prefill, taken = longPromptTaken(sim);
  require(taken <= share + longest && taken >= share - 3 * longest,
          "beside a decoding lane a long prompt took " + std::to_string(taken) + " ms of " +
              std::to_string(prefill) + " ms of prefill, " + std::to_string(sim.now) + " ms with the decode");
}

// An overdue long prompt that leads alone takes nothing from the long-prompt
// share: a 6-chunk prompt that later arrivals' 300-row commands made overdue
// leads its next chunk with no other lane, which pays that chunk's time back,
// and once their commands took as long from it again it leads beside the next
// arrival, which that chunk's time, taken from the share, would have kept
// ahead nearly twice as long. G is one its own prefill stays within.
void testAnOverdueLongPromptAloneTakesNoShare() {
  DenseSim sim(0.0, model::ExecutionLimits::defaultLanes, kLongGap);
  sim.lane(1, 0, 6 * kChunk);
  uint64_t id = 10;
  // Runs later arrivals' commands until they took `most`, or the long prompt
  // would lead: their time.
  const auto passOver = [&](double most) {
    double took = 0.0;
    while (took < most) {
      sim.lane(id, 0, 300);
      const BatchPlan plan = sim.plan();
      const bool passed = plan.items == std::vector<BatchItem>{{id, 300, 0}};
      if (passed)
        took += sim.run(plan);
      sim.scheduler.cancel(id);
      sim.scheduler.remove(id++);
      if (!passed)
        break;
    }
    return took;
  };
  constexpr double kOverdue = overdueAfter(model::ExecutionLimits::defaultLanes, 0.0, kLongGap);
  require(passOver(kOverdue) >= kOverdue, "the long prompt led before it was overdue");
  const BatchPlan alone = sim.plan();
  require(alone.items == std::vector<BatchItem>{{1, kChunk, 0}}, "the long prompt did not lead its chunk alone");
  const double chunk = sim.run(alone);
  require(sim.scheduler.snapshot().units[static_cast<size_t>(UnitCause::Uncontended)].overdueLeaders == 1 &&
              longPromptTaken(sim) == 0.0,
          "the overdue long prompt took " + std::to_string(longPromptTaken(sim)) +
              " ms from the long-prompt share leading alone");
  constexpr double kShare = SchedulerConfig{}.longPromptShare;
  const double again = passOver(kOverdue);
  require(again >= 0.7 * chunk && again <= 1.3 * chunk && again < chunk * (1.0 - kShare) / kShare,
          "the long prompt led again after " + std::to_string(again) + " ms of later arrivals' commands, its chunk's " +
              std::to_string(chunk) + " ms paid back");
}

// A start admission left waiting with a lane free for it is passed over as a
// ready lane is: a 6-chunk prompt that later arrivals' 300-row commands passed
// over while it waited for a lane, for overdueAfter() and two of its chunks'
// time, leads its first chunk ahead of a 300-row start that admission leaves
// waiting, which takes that chunk from the long-prompt share: its wait would
// have it overdue still, but admission starts the 300 rows next. G is one its
// own prefill stays within.
void testAnOverdueLongPromptTakesTheShareFromAWaitingStart() {
  constexpr double kOverdue = overdueAfter(model::ExecutionLimits::defaultLanes, 0.0, kLongGap);
  DenseSim sim(0.0, model::ExecutionLimits::defaultLanes, kLongGap);
  sim.scheduler.submit(request(1, 6 * kChunk));
  uint64_t id = 10;
  const double chunk = sim.work.times(std::vector<model::PrefillLane>{{0, kChunk, 0}}, 0, 1).wallMilliseconds;
  for (double took = 0.0; took < kOverdue + 2 * chunk; sim.scheduler.remove(id++)) {
    sim.lane(id, 0, 300);
    took += sim.step();
    sim.scheduler.cancel(id);
  }
  sim.scheduler.resourcesReady(1, 0);
  sim.scheduler.submit(request(id, 300));
  const std::array start{PrefillAdmission{id, 0}};
  require(sim.scheduler.prefillAdmissionOrder(start, sim.in()).empty(),
          "the 300-row start was admitted ahead of the overdue long prompt");
  sim.waiting.assign(start.begin(), start.end());
  const BatchPlan first = sim.plan();
  require(first.items == std::vector<BatchItem>{{1, kChunk, 0}}, "the overdue long prompt did not lead its chunk");
  sim.run(first);
  require(longPromptTaken(sim) > 0.0 && sim.scheduler.prefillAdmissionOrder(start, sim.in()) == std::vector{id},
          "the long prompt's chunk ahead of a waiting start took " + std::to_string(longPromptTaken(sim)) +
              " ms from the long-prompt share, or the start was not admitted next");
}

// At one lane, where a prompt holds the only lane, an overdue long prompt
// takes nothing from the long-prompt share, and prompts start in arrival
// order: after a long prompt of two or four chunks and 100 rows, alone, an
// older long prompt starts ahead of a later 300-row one, where the share its
// units took held it behind 5 and 12 of them.
void testOneLaneStartsPromptsInArrivalOrder() {
  for (const uint32_t first : {2 * kChunk + 100, 4 * kChunk + 100}) {
    DenseSim sim(0.0, 1);
    sim.lane(1, 0, first);
    sim.scheduler.submit(request(2, 3 * kChunk));
    sim.scheduler.submit(request(3, 300));
    while (sim.scheduler.phase(1) == Phase::Prefill)
      sim.step();
    sim.scheduler.cancel(1);
    sim.scheduler.remove(1);
    const std::array both{PrefillAdmission{2, 0}, PrefillAdmission{3, 0}};
    require(longPromptTaken(sim) == 0.0 &&
                sim.scheduler.prefillAdmissionOrder(both, sim.in()) == std::vector<uint64_t>{2},
            "at one lane, after a prompt of " + std::to_string(first) +
                " rows alone, the older long prompt did not start ahead of a later short one");
  }
}

// Equal prompts are served oldest first, the oldest leading to its prompt's
// end.
void testEqualPromptsFinishInArrivalOrder() {
  DenseSim sim;
  for (uint64_t id = 1; id <= 3; ++id)
    sim.lane(id, 0, 5000);
  for (uint32_t command = 0; command < 3; ++command) {
    const BatchPlan plan = sim.plan();
    require(plan.items[0].requestId == 1 &&
                plan.items[0].tokenCount == std::min(kChunk, 5000 - command * kChunk),
            "equal prompts were not served oldest first");
    sim.run(plan);
  }
  require(sim.scheduler.phase(1) == Phase::Decode, "the oldest prompt did not end in three commands");
  sim.scheduler.cancel(1);
  require(sim.plan().items[0].requestId == 2, "the next oldest equal prompt did not lead once the oldest's ended");
}

// A later short prompt leads an earlier long one.
void testShortArrivalPrecedesLongColdPrompt() {
  DenseSim sim;
  sim.lane(1, 0, 3000);
  sim.lane(2, 0, 700);
  const BatchPlan plan = sim.plan();
  require(plan.items[0].requestId == 2 && plan.items[0].tokenCount == 700,
          "a later short prompt waited behind an earlier long one");
}

// A higher priority's commands do not age a lower one: once they end, a
// later shorter lane of its priority still leads.
void testHigherTierCommandsDoNotAgeALowerTier() {
  DenseSim sim;
  sim.lane(1, 0, 4096, RequestPriority::Background);
  for (uint64_t id = 10; id < 30; ++id) {
    sim.lane(id, 0, 1500, RequestPriority::Foreground);
    while (sim.scheduler.phase(id) == Phase::Prefill)
      sim.step();
    sim.scheduler.cancel(id);
    sim.scheduler.remove(id);
  }
  sim.lane(2, 0, 1000, RequestPriority::Background);
  require(sim.plan().items[0].requestId == 2, "a higher priority's commands aged a lower lane");
}

// --- A command between its passes ----------------------------------------------------------------------------

// A same-priority arrival neither cuts nor drops the rows a command between its
// passes started: it leads the next plan, with the long lane's remaining rows,
// once the command ends, early or late in its passes.
void testASameTierArrivalLeavesTheRowsACommandStarted() {
  for (const double elapsed : {1000.0, 3000.0}) {
    {
      Sim sim(test::kM6FlashNextQ2, limits(8192, 48));
      sim.lane(1, 0, 9500);
      const BatchPlan command = sim.plan();
      require(command.width() == 1 && command.items[0].tokenCount == 6144 && command.passes > 2,
              "the long prompt did not lead a command of 6144 rows in passes");
      double ran = sim.run(command);
      while (sim.passes && ran < elapsed)
        ran += sim.run(sim.passes->plan);
      require(sim.passes.has_value(), "the command ended before W");
      const std::string after = "after W " + std::to_string(ran) + " ms: ";
      sim.lane(2, 8192, 300);
      const BatchPlan fresh = [&] {
        const PassProgress kept = *sim.passes;
        sim.passes.reset();
        const BatchPlan result = sim.plan();
        sim.passes = kept;
        return result;
      }();
      require(fresh.items == std::vector<BatchItem>{{2, 300, 8192}, {1, 1312, 0}},
              after + "the turn did not lead a plan with the long lane's sparing rows");
      require(!sim.scheduler.abandonsPasses(sim.plan(), sim.in()), after + "the turn superseded the command");
      while (sim.passes)
        sim.step();
      const BatchPlan next = sim.plan();
      require(next.kind == WorkKind::Prefill && std::ranges::count(next.items, 2u, &BatchItem::requestId) == 1 &&
                  sim.scheduler.snapshot().abandonedPassCommands == 0,
              after + "the turn did not run in the command after the long lane's");
    }
  }
}

// Admission plans the next command without a lane that ended between its
// command's passes, as planning does: a prompt that joins the live lane
// starts, though the ended lane, overdue, would lead with rows that leave it
// no room.
void testAdmissionPlansWithoutALaneThatEnded() {
  Sim sim(test::kM6FlashNextQ2, limits(8192, 48));
  sim.lane(1, 0, 8000);
  sim.lane(2, 20'000, 192);
  const BatchPlan command = sim.plan();
  require(command.width() == 2 && command.passes > 1, "two lanes did not share a command in passes");
  sim.run(command);
  sim.shapes.push_back({.requestId = 1, .ended = true});
  sim.scheduler.submit(request(3, 300));
  const std::array candidate{PrefillAdmission{3, 0}};
  require(sim.scheduler.prefillAdmissionOrder(candidate, sim.in()) == std::vector<uint64_t>{3},
          "admission planned the next command with the lane that ended");
}

// A command between its passes holds its lanes to its last pass: a pass
// before the last consumes no rows. It is not abandoned while a pass of it
// runs; abandoned, it leaves its lanes their rows, which they run again
// from a first pass, a lane suspended meanwhile too once it resumes.
void testCommandBetweenPassesHoldsItsLanes() {
  Sim sim(test::kM6FlashNextQ2, limits(8192, 48));
  sim.lane(1, 20'000, 300);
  sim.lane(2, 20'000, 300);
  const BatchPlan first = sim.plan();
  require(first.width() == 2 && first.passes > 1, "two turns did not share a command in passes");
  sim.scheduler.commit(first, sim.in());
  PassProgress progress{.plan = first};
  test::rejects([&] { sim.scheduler.abandoned(progress, false); }, "cannot be abandoned",
                "a command was abandoned while a pass of it ran");
  const std::array results{StepResult{1, 0, false, DecodeStage::Regular},
                           StepResult{2, 0, false, DecodeStage::Regular}};
  sim.scheduler.complete(first, results, {.wallMilliseconds = 500.0}, sim.now);
  require(sim.scheduler.phase(1) == Phase::Prefill && sim.scheduler.promptProcessed(1) == 20'000,
          "a pass before a command's last consumed its rows");
  sim.scheduler.abandoned(progress, false);
  BatchPlan plan = sim.plan();
  require(plan.pass == 0 && plan.passes == first.passes && plan.items == first.items,
          "an abandoned command's lanes did not run its rows again from a first pass");
  sim.run(plan);
  sim.abandon();
  sim.scheduler.suspendForResources(1);
  sim.scheduler.resumeFromResources(1, 20'000, 20'300);
  plan = sim.plan();
  require(plan.pass == 0 && plan.items == first.items,
          "a lane suspended between its command's passes did not run its rows again with the others");
}

// prefill_rows counts a command's rows once, with its first pass: not again
// when its lanes rerun them after it was abandoned, but again when a resumed
// lane replays rows that ran before its suspension.
void testAnAbandonedCommandsRowsCountOnce() {
  Sim sim(test::kM6FlashNextQ2, limits(8192, 48));
  sim.lane(1, 0, 3 * 8192);
  sim.run(sim.plan());
  require(sim.passes.has_value(), "the long command did not run in passes");
  sim.lane(2, 8192, 300, RequestPriority::Foreground);
  require(sim.scheduler.abandonsPasses(sim.plan(), sim.in()), "the turn did not supersede the long command");
  // The turn ends with its prompt, as its higher priority's decode would
  // keep the long prompt waiting.
  while (sim.scheduler.phase(1) == Phase::Prefill || sim.scheduler.phase(2) == Phase::Prefill) {
    sim.step();
    if (sim.scheduler.phase(2) == Phase::Decode)
      sim.scheduler.finish(2);
  }
  const SchedulerSnapshot counts = sim.scheduler.snapshot();
  require(counts.abandonedPassCommands > 0 && counts.prefillRows == 3 * 8192 + 300,
          std::to_string(counts.prefillRows) + " rows counted for the prompts' " + std::to_string(3 * 8192 + 300) +
              " after " + std::to_string(counts.abandonedPassCommands) + " abandoned commands");
  sim.lane(3, 0, 8192);
  BatchPlan plan = sim.plan();
  while (plan.kind != WorkKind::Prefill) {
    sim.run(plan);
    plan = sim.plan();
  }
  sim.run(plan);
  require(sim.passes.has_value(), "the contended command did not run in passes");
  const uint64_t counted = sim.scheduler.snapshot().prefillRows;
  sim.abandon();
  sim.scheduler.suspendForResources(3);
  sim.scheduler.resumeFromResources(3, 0, 8192);
  while (sim.scheduler.phase(3) == Phase::Prefill)
    sim.step();
  require(sim.scheduler.snapshot().prefillRows == counted,
          "a lane suspended in its first command's passes counted " +
              std::to_string(sim.scheduler.snapshot().prefillRows - counted) +
              " of its 8192 rows again once it resumed, which never ran before");
  // A lane whose first command ended, suspended between the passes of its
  // second, resumes from its prompt's start: the first command's rows count
  // again, the second's not.
  sim.lane(4, 0, 2 * 8192);
  plan = sim.plan();
  while (plan.kind != WorkKind::Prefill || !sim.scheduler.promptProcessed(4)) {
    sim.run(plan);
    plan = sim.plan();
  }
  require(plan.width() == 1 && plan.items[0].requestId == 4 && plan.passes > 1,
          "the second command did not run in passes");
  const uint32_t ran = sim.scheduler.promptProcessed(4);
  const uint32_t reached = plan.items[0].promptOffset + plan.items[0].tokenCount;
  sim.run(plan);
  const uint64_t before = sim.scheduler.snapshot().prefillRows;
  sim.abandon();
  sim.scheduler.suspendForResources(4);
  sim.scheduler.resumeFromResources(4, 0, 2 * 8192);
  while (sim.scheduler.phase(4) == Phase::Prefill)
    sim.step();
  const uint64_t replayed = sim.scheduler.snapshot().prefillRows - before;
  require(replayed == ran + (2 * 8192 - reached),
          "a replay from the prompt's start counted " + std::to_string(replayed) + " rows, not the " +
              std::to_string(ran) + " that ran before its suspension and the " + std::to_string(2 * 8192 - reached) +
              " no command counted");
  // The same suspension resumed past the rows counted, where the cache
  // holds the prompt's blocks another request published: the replay's rows
  // all count, none of them counted before.
  sim.lane(5, 0, 3 * 8192);
  plan = sim.plan();
  while (plan.kind != WorkKind::Prefill || !sim.scheduler.promptProcessed(5)) {
    sim.run(plan);
    plan = sim.plan();
  }
  require(plan.width() == 1 && plan.items[0].requestId == 5 && plan.passes > 1,
          "the second command did not run in passes");
  const uint32_t resumed = plan.items[0].promptOffset + plan.items[0].tokenCount + 2048;
  sim.run(plan);
  const uint64_t past = sim.scheduler.snapshot().prefillRows;
  sim.abandon();
  sim.scheduler.suspendForResources(5);
  sim.scheduler.resumeFromResources(5, resumed, 3 * 8192);
  while (sim.scheduler.phase(5) == Phase::Prefill)
    sim.step();
  require(sim.scheduler.snapshot().prefillRows - past == 3 * 8192 - resumed,
          "a replay from " + std::to_string(resumed) + ", past the rows counted, counted " +
              std::to_string(sim.scheduler.snapshot().prefillRows - past) + " of the " +
              std::to_string(3 * 8192 - resumed) + " rows no command counted");
  // A lane admitted on a cached prefix and suspended before its first
  // command replays from the prompt's start: every row of the replay ran
  // in no command of its own, so all count.
  sim.lane(6, 4096, 8192);
  const uint64_t admitted = sim.scheduler.snapshot().prefillRows;
  sim.scheduler.suspendForResources(6);
  sim.scheduler.resumeFromResources(6, 0, 4096 + 8192);
  while (sim.scheduler.phase(6) == Phase::Prefill)
    sim.step();
  require(sim.scheduler.snapshot().prefillRows - admitted == 4096 + 8192,
          "a lane admitted at 4096 and suspended before its first command counted " +
              std::to_string(sim.scheduler.snapshot().prefillRows - admitted) + " of the " +
              std::to_string(4096 + 8192) + " rows its replay ran");
}

// A higher priority's decode runs between a command's passes without abandoning
// it; a higher priority's prompt supersedes the command, cannot commit beside
// it, and runs once it is abandoned, the lanes rerunning from a first pass.
void testPassesYieldToAHigherPriority() {
  Sim sim(test::kM6FlashNextQ2, limits(8192, 48));
  sim.lane(3, 0, 100, RequestPriority::Foreground);
  awaitFirstMask(sim, 3);
  sim.lane(1, 20'000, 300, RequestPriority::Background);
  sim.lane(2, 20'000, 300, RequestPriority::Background);
  const BatchPlan first = sim.plan();
  require(first.width() == 2 && first.pass == 0 && first.passes > 1,
          "two Background prompts did not share a command in passes");
  sim.run(first);
  sim.scheduler.maskReady(3);
  BatchPlan plan = sim.plan();
  require(plan.kind == WorkKind::Decode && plan.items[0].requestId == 3 &&
              !sim.scheduler.abandonsPasses(plan, sim.in()),
          "a higher priority's decode waited for a command between its passes, or abandoned it");
  completeDecode(sim, true);
  plan = sim.plan();
  require(plan.kind == WorkKind::Prefill && plan.pass == 1 && plan.items == first.items,
          "a command did not go on with its next pass after a higher priority's decode");
  sim.lane(5, 0, 100, RequestPriority::Foreground);
  plan = sim.plan();
  require(plan.kind == WorkKind::Prefill && plan.items[0].requestId == 5 && plan.width() == 1 &&
              sim.scheduler.abandonsPasses(plan, sim.in()),
          "a higher priority's prompt waited for a command between its passes");
  test::rejects([&] { static_cast<void>(sim.scheduler.commit(plan, sim.in())); }, "batch no longer matches",
                "a higher priority's prompt committed beside a command between its passes");
  sim.abandon();
  require(!sim.scheduler.abandonsPasses(plan, sim.in()), "an abandoned command stayed between its passes");
  while (sim.scheduler.phase(5) == Phase::Prefill)
    sim.step();
  completeDecode(sim, true);
  plan = sim.plan();
  require(plan.kind == WorkKind::Prefill && plan.pass == 0 && plan.items == first.items,
          "an abandoned command's lanes did not run its rows again from a first pass");
}

// A lane that no command served for 10 s while a higher priority decoded is
// scheduled at that priority (promoteStarved) until a command commits its
// rows or a decode step for it. Its command in passes keeps that priority to
// its last pass, so a prompt of that priority waits for its end. Back at its
// own priority after its first pass, the command would be abandoned for that
// prompt and run its passes again from the first at its next promotion.
void testAPromotedCommandKeepsItsPriorityThroughItsPasses() {
  {
    Sim joined(test::kM6FlashNextQ2, limits(8192, 48));
    joined.lane(1, 0, kChunk / 2, RequestPriority::Foreground);
    joined.lane(2, 0, 3 * kChunk + kChunk / 4);
    joined.scheduler.promoteStarved(0, nullptr);
    joined.scheduler.promoteStarved(10'001.0, nullptr);
    const auto plan = joined.plan();
    require(plan.width() == 1 && plan.items.front().requestId == 1,
            "a promoted joiner held a short prompt behind a multi-chunk group");
  }
  Sim sim(test::kM6FlashNextQ2, limits(8192, 48));
  sim.decoder(1, RequestPriority::Foreground);
  sim.lane(2, 0, 4096);
  // A tick: the promotions, then the next command.
  const auto tick = [&] {
    sim.scheduler.promoteStarved(sim.now, sim.in().passes);
    return sim.step();
  };
  while (sim.now < 10'000.0) {
    sim.scheduler.promoteStarved(sim.now, sim.in().passes);
    require(sim.plan().kind == WorkKind::Decode, "the Normal lane ran before it had starved 10 s");
    sim.step();
  }
  while (!sim.passes)
    tick();
  require(sim.passes->plan.items.front().requestId == 2 && sim.scheduler.priority(2) == RequestPriority::Foreground,
          "the starved lane's command did not start in passes at the Foreground decoder's priority");
  sim.lane(3, 0, 100, RequestPriority::Foreground);
  while (sim.scheduler.promptProcessed(2) == 0) {
    require(sim.scheduler.priority(2) == RequestPriority::Foreground,
            "a pass before its command's last returned the lane to its own priority");
    tick();
  }
  require(sim.scheduler.snapshot().abandonedPassCommands == 0 && sim.scheduler.phase(3) == Phase::Prefill &&
              sim.scheduler.priority(2) == RequestPriority::Normal,
          "a prompt of the priority the lane was promoted to abandoned its command, or the lane kept its "
          "promotion past its rows");
}

// A promotion runs at most a chunk while a request of a higher own priority
// waits to prefill behind it; beside a Foreground decoder alone it runs the
// group an unpromoted turn runs. A group interrupted between passes retries
// at the same rows: fewer would take nearly as many passes.
void testPromotionBoundsLongGroups() {
  for (const bool waiting : {false, true}) {
    for (const auto &[rows, interrupted] :
         {std::pair{kChunk, false}, {kChunk + 1, false}, {8 * kChunk, false}, {8 * kChunk, true}}) {
      Sim sim(test::kM6FlashNextQ2, limits(8192, 48));
      sim.lane(1, 0, rows);
      const uint32_t ordinary = sim.plan().items.front().tokenCount;
      if (rows > kChunk)
        require(ordinary > kChunk, "the unpromoted lane did not use a group");
      if (interrupted) {
        sim.step();
        require(sim.passes && !sim.scheduler.promptProcessed(1), "the first pass committed rows");
        sim.abandon();
      }
      sim.decoder(2, RequestPriority::Foreground);
      sim.scheduler.promoteStarved(sim.now, nullptr);
      sim.now += 10'001.0;
      sim.scheduler.promoteStarved(sim.now, nullptr);
      sim.excluded = {2};
      if (waiting)
        sim.scheduler.submit(request(3, 24, RequestPriority::Foreground));
      const auto plan = sim.plan();
      const auto count = plan.items.front().tokenCount;
      require(sim.scheduler.priority(1) == RequestPriority::Foreground && plan.passes > 1 &&
                  count == (waiting ? std::min(rows, kChunk) : ordinary),
              "a promotion did not bound its command beside a waiting Foreground prompt, or bounded it alone");
      while (!sim.scheduler.promptProcessed(1))
        sim.step();
      require(sim.scheduler.promptProcessed(1) == count && sim.scheduler.priority(1) == RequestPriority::Normal,
              "the promotion lasted past its first committed command");
      if (rows == 8 * kChunk)
        require(sim.plan().items.front().tokenCount > kChunk, "ordinary prefill stayed cut after the promotion");
    }
  }
}

// A command its lanes' promotion carries on beside a higher priority's
// decode keeps the priority it was planned at: a prompt of that higher
// priority still abandons it, as before the promotion. The lane keeps its
// promotion, and a prompt of that priority waits for the command it starts
// at it.
void testAPromotionBetweenPassesYieldsToAHigherPriority() {
  Sim sim(test::kM6FlashNextQ2, limits(8192, 48));
  const auto tick = [&] { sim.scheduler.promoteStarved(sim.now, sim.in().passes); };
  sim.lane(1, 0, 8192);
  sim.decoder(2, RequestPriority::Foreground);
  tick();
  sim.now += 9'999.0;
  tick();
  completeDecode(sim, true);
  const BatchPlan first = sim.plan();
  require(first.items.front().requestId == 1 && first.passes > 1 &&
              sim.scheduler.priority(1) == RequestPriority::Normal,
          "the Normal prompt did not start a command in passes at its own priority");
  sim.run(first);
  tick();
  require(sim.scheduler.priority(1) == RequestPriority::Normal, "the lane was promoted before it starved 10 s");
  sim.decoder(3, RequestPriority::Foreground);
  tick();
  sim.now += 1.0;
  tick();
  while (sim.plan().kind == WorkKind::Decode)
    sim.step();
  require(sim.scheduler.priority(1) == RequestPriority::Foreground && sim.plan().pass == 1 &&
              sim.plan().items == first.items,
          "the promoted command did not go on from its next pass beside the Foreground decoder");
  sim.lane(4, 0, 24, RequestPriority::Foreground);
  const BatchPlan prompt = sim.plan();
  require(prompt.items.front().requestId == 4 && sim.scheduler.abandonsPasses(prompt, sim.in()),
          "a Foreground prompt waited for the passes of a command promoted after it was planned");
  sim.run(prompt);
  while (sim.scheduler.phase(4) == Phase::Prefill)
    sim.step();
  sim.scheduler.finish(4);
  while (sim.plan().kind == WorkKind::Decode)
    sim.step();
  const BatchPlan again = sim.plan();
  require(again.items.front().requestId == 1 && !again.pass && sim.scheduler.priority(1) == RequestPriority::Foreground,
          "the lane did not keep its promotion for its next command");
  sim.run(again);
  sim.lane(5, 0, 24, RequestPriority::Foreground);
  while (sim.plan().kind == WorkKind::Decode)
    sim.step();
  require(sim.passes && !sim.scheduler.yieldsTo(5, sim.in()) && sim.plan().items == again.items,
          "a prompt of the priority a command was planned at abandoned it");
}

// A pass before the last commits no rows. A prompt one millisecond short
// of promotion keeps that wait, whether a higher priority takes its work
// away or decodes between its passes beside a newer prompt in its command.
void testAFirstPassDoesNotEndStarvation() {
  for (bool preempt : {false, true}) {
    Sim sim(test::kM6FlashNextQ2, limits(8192, 48));
    const auto tick = [&] { sim.scheduler.promoteStarved(sim.now, sim.in().passes); };
    sim.lane(1, 0, 7000);
    sim.decoder(2, RequestPriority::Foreground);
    tick();
    sim.now += 9999;
    tick();
    completeDecode(sim, true);
    sim.lane(3, 0, 24);
    const BatchPlan first = sim.plan();
    require(first.width() == 2 && first.items.front().requestId == 3 && first.passes > 1,
            "the newer prompt did not lead a shared command in passes");
    require(sim.run(first) > 1, "the first pass did not take a millisecond");
    tick();
    require(sim.scheduler.priority(1) == RequestPriority::Normal, "a pass counted as lost before preemption");
    if (preempt) {
      sim.lane(4, 0, 24, RequestPriority::Foreground);
      require(sim.scheduler.abandonsPasses(sim.plan(), sim.in()), "the Foreground prompt did not preempt");
      // No extra time behind the preempting prompt, just the lost pass.
      sim.step(0.0);
      tick();
      require(sim.scheduler.priority(1) == RequestPriority::Foreground &&
                  sim.scheduler.priority(3) == RequestPriority::Normal,
              "the preempted prompts did not keep their own waits plus the work lost");
    } else {
      sim.decoder(4, RequestPriority::Foreground);
      tick();
      sim.now += 1;
      tick();
      completeDecode(sim, true);
      require(sim.scheduler.priority(1) == RequestPriority::Foreground &&
                  sim.scheduler.priority(3) == RequestPriority::Foreground && sim.plan().pass == 1,
              "a member promoted alone could abandon its own command");
    }
  }
}

void testResidentPrefillChunk() {
  test::TimedWork work(test::kDense27B);
  const auto chunks = [&](uint32_t commandRows, uint32_t residentRows) {
    Scheduler sched({}, {.commandRows = commandRows, .residentRows = residentRows}, work);
    sched.submit({.id = 1, .priority = RequestPriority::Normal, .prefillTokens = 10000});
    sched.resourcesReady(1, 0);
    std::vector<uint32_t> result;
    while (sched.phase(1) == Phase::Prefill) {
      const auto plan = sched.next({});
      require(plan && plan->kind == WorkKind::Prefill && plan->items.size() == 1, "expected single-lane prefill");
      const uint32_t rows = plan->items[0].tokenCount;
      result.push_back(rows);
      sched.commit(*plan, {});
      const StepResult step{1, rows, false, DecodeStage::Regular};
      sched.complete(*plan, {&step, 1}, {.wallMilliseconds = 1.0}, double(result.size()));
    }
    return result;
  };
  require(chunks(4096, 4096) == std::vector<uint32_t>{4096, 4096, 1808}, "resident chunk or tail");
  require(chunks(2048, 4096) == chunks(4096, 2048), "resident chunk exceeded command capacity");
}

constexpr test::TestCase kTests[] = {
    {"testResidentPrefillChunk", testResidentPrefillChunk},
    {"testRealDecodeWidths", testRealDecodeWidths},
    {"testRejectedCommitCountsNothing", testRejectedCommitCountsNothing},
    {"testDecodeLanesRotate", testDecodeLanesRotate},
    {"testMaskAfterEachToken", testMaskAfterEachToken},
    {"testMaskStagesNeverMix", testMaskStagesNeverMix},
    {"testPrefillAndDecodeAlternateWithoutStarvation", testPrefillAndDecodeAlternateWithoutStarvation},
    {"testDecodeRepaysItsShareOfContendedPrefill", testDecodeRepaysItsShareOfContendedPrefill},
    {"testExcludedLanesAreNotPlanned", testExcludedLanesAreNotPlanned},
    {"testADecoderWhoseMemoryLandsHoldsTheNextUnitForAUnit", testADecoderWhoseMemoryLandsHoldsTheNextUnitForAUnit},
    {"testAUnitsWaitEndsWithItsReason", testAUnitsWaitEndsWithItsReason},
    {"testAUnitsWaitLastsOneUnitsTime", testAUnitsWaitLastsOneUnitsTime},
    {"testPriorityPrecedesWorkKindAlternation", testPriorityPrecedesWorkKindAlternation},
    {"testPrefillCommandContainsOnePriorityTier", testPrefillCommandContainsOnePriorityTier},
    {"testHighestRunnablePriority", testHighestRunnablePriority},
    {"testResourceSuspensionReplaysFromCache", testResourceSuspensionReplaysFromCache},
    {"testAdmissionStartsTheLanesOfTheNextCommand", testAdmissionStartsTheLanesOfTheNextCommand},
    {"testAdmissionStartsAtMostAFullBatch", testAdmissionStartsAtMostAFullBatch},
    {"testAdmissionWaitsForAHigherPrioritysDecode", testAdmissionWaitsForAHigherPrioritysDecode},
    {"testMaskedLanesShareDecode", testMaskedLanesShareDecode},
    {"testMaskWaitAccruesNoDecodeDebt", testMaskWaitAccruesNoDecodeDebt},
    {"testDecodeDebtLeavesWithTheLastDecoder", testDecodeDebtLeavesWithTheLastDecoder},
    {"testADecodeCycleIsBoundedBesideItsPrioritysPrefill", testADecodeCycleIsBoundedBesideItsPrioritysPrefill},
    {"testHigherPriorityPrefillPrecedesDecodeDebt", testHigherPriorityPrefillPrecedesDecodeDebt},
    {"testDecodeCommandContainsOnePriorityTier", testDecodeCommandContainsOnePriorityTier},
    {"testReplayKeepsHeldInitialMask", testReplayKeepsHeldInitialMask},
    {"testWaitingMaskBoundsPeerPrefill", testWaitingMaskBoundsPeerPrefill},
    {"testOnlyContendedUnitsAreBounded", testOnlyContendedUnitsAreBounded},
    {"testAPrefillCostFitsItsCommandsLine", testAPrefillCostFitsItsCommandsLine},
    {"testAPrefillCostCountsAStallAtTwiceItsPrice", testAPrefillCostCountsAStallAtTwiceItsPrice},
    {"testContendedCutsApproachG", testContendedCutsApproachG},
    {"testACutFollowsItsLanesDepth", testACutFollowsItsLanesDepth},
    {"testA48GUnitsHoldTheFloorWithoutItsSplit", testA48GUnitsHoldTheFloorWithoutItsSplit},
    {"testA48GUnitsTakeTheSplit", testA48GUnitsTakeTheSplit},
    {"testADeepPromptsUnitsTakeAboutG", testADeepPromptsUnitsTakeAboutG},
    {"testSplitPauseUsesGpuPrice", testSplitPauseUsesGpuPrice},
    {"testARestRunsInTwoEvenHalves", testARestRunsInTwoEvenHalves},
    {"testAGapSizesUnitsDownToTheFloor", testAGapSizesUnitsDownToTheFloor},
    {"testARestIsJudgedByItsUnitsTime", testARestIsJudgedByItsUnitsTime},
    {"testUnitsCountByWhatSizedThem", testUnitsCountByWhatSizedThem},
    {"testADeeperGroupRunsMorePasses", testADeeperGroupRunsMorePasses},
    {"testAGroupRunsItsTimeOverGPasses", testAGroupRunsItsTimeOverGPasses},
    {"testJoinersStayWithinACutUnit", testJoinersStayWithinACutUnit},
    {"testALowerPrioritysDecodeDoesNotBoundAPrefill", testALowerPrioritysDecodeDoesNotBoundAPrefill},
    {"testWaitingOrPrefillingPeersDoNotBoundAPrefill", testWaitingOrPrefillingPeersDoNotBoundAPrefill},
    {"testContendedPrefillCountsTheUnitsPlanningBounds", testContendedPrefillCountsTheUnitsPlanningBounds},
    {"testContendedPrefillQuantilesAreTheUnitsTimes", testContendedPrefillQuantilesAreTheUnitsTimes},
    {"testContendedPrefillPastItsBucketsReadsTheLongest", testContendedPrefillPastItsBucketsReadsTheLongest},
    {"testAReadyPeerDoesNotBoundAStreamingLeader", testAReadyPeerDoesNotBoundAStreamingLeader},
    {"testUntimedUnitsSizeNothing", testUntimedUnitsSizeNothing},
    {"testACommandHoldsOneLanePastAChunk", testACommandHoldsOneLanePastAChunk},
    {"testALoneDenseCommandRunsWhole", testALoneDenseCommandRunsWhole},
    {"testALoneStreamedRequestRunsPassesWithinG", testALoneStreamedRequestRunsPassesWithinG},
    {"testThePairBoundIsPerLayerAndOnlyRowsMeetIt", testThePairBoundIsPerLayerAndOnlyRowsMeetIt},
    {"testEveryContendedUnitWithinItsBound", testEveryContendedUnitWithinItsBound},
    {"testAContendedSpillLaneKeepsItsGroupRows", testAContendedSpillLaneKeepsItsGroupRows},
    {"testDecodeGapsBesideAStreamingLaneStayWithinTheBound", testDecodeGapsBesideAStreamingLaneStayWithinTheBound},
    {"testTurnsTtftAloneTogetherAndApart", testTurnsTtftAloneTogetherAndApart},
    {"testALongLaneSparesACommandWithTheRowsPastItsWholeCommands",
     testALongLaneSparesACommandWithTheRowsPastItsWholeCommands},
    {"testCutsEndOnAnAttentionTile", testCutsEndOnAnAttentionTile},
    {"testAChunkEndsAfterALanesWholeTiles", testAChunkEndsAfterALanesWholeTiles},
    {"testATurnDoesNotWaitForAPartialGroup", testATurnDoesNotWaitForAPartialGroup},
    {"testFinishingPeersAndACutStillShareAGroup", testFinishingPeersAndACutStillShareAGroup},
    {"testAStreamingLaneSharesACommand", testAStreamingLaneSharesACommand},
    {"testTwoSpillLanesNeverShareAMultiPassCommand", testTwoSpillLanesNeverShareAMultiPassCommand},
    {"testTheCountersAreThoseOfThePlanCommitted", testTheCountersAreThoseOfThePlanCommitted},
    {"testFewestRemainingRowsLead", testFewestRemainingRowsLead},
    {"testNearEqualLongPromptsAgeByTime", testNearEqualLongPromptsAgeByTime},
    {"testALongPromptStartsOnlyToLead", testALongPromptStartsOnlyToLead},
    {"testARestoringStartHoldsBackWhatItWouldLead", testARestoringStartHoldsBackWhatItWouldLead},
    {"testAgingBoundsALongLaneUnderArrivals", testAgingBoundsALongLaneUnderArrivals},
    {"testAPromptWaitsByItsOwnLength", testAPromptWaitsByItsOwnLength},
    {"testAPromptWaitsByItsOwnCommandsCost", testAPromptWaitsByItsOwnCommandsCost},
    {"testAWaitingPromptIsOverdueAfterAFullBatchsUnits", testAWaitingPromptIsOverdueAfterAFullBatchsUnits},
    {"testAJoinPaysBackItsRowsShareOfTheWait", testAJoinPaysBackItsRowsShareOfTheWait},
    {"testATurnCountsTheDecodeBeforeIt", testATurnCountsTheDecodeBeforeIt},
    {"testATurnCountsItsPrioritysDecodeAlone", testATurnCountsItsPrioritysDecodeAlone},
    {"testAPromotionStartsTheWaitOver", testAPromotionStartsTheWaitOver},
    {"testAPromotedPromptWaitsOutUnitsOfGAlone", testAPromotedPromptWaitsOutUnitsOfGAlone},
    {"testAJoinPaysBackItsShareOfTheDecodeToo", testAJoinPaysBackItsShareOfTheDecodeToo},
    {"testTimeNoLongPromptTookIsNotKept", testTimeNoLongPromptTookIsNotKept},
    {"testLongPromptsShareTheLongPromptShare", testLongPromptsShareTheLongPromptShare},
    {"testDecodeAddsNothingToTheLongPromptShare", testDecodeAddsNothingToTheLongPromptShare},
    {"testAShortPromptIsOverdueWhateverTheShare", testAShortPromptIsOverdueWhateverTheShare},
    {"testAnOverdueLongPromptAloneTakesNoShare", testAnOverdueLongPromptAloneTakesNoShare},
    {"testAnOverdueLongPromptTakesTheShareFromAWaitingStart", testAnOverdueLongPromptTakesTheShareFromAWaitingStart},
    {"testOneLaneStartsPromptsInArrivalOrder", testOneLaneStartsPromptsInArrivalOrder},
    {"testEqualPromptsFinishInArrivalOrder", testEqualPromptsFinishInArrivalOrder},
    {"testShortArrivalPrecedesLongColdPrompt", testShortArrivalPrecedesLongColdPrompt},
    {"testHigherTierCommandsDoNotAgeALowerTier", testHigherTierCommandsDoNotAgeALowerTier},
    {"testASameTierArrivalLeavesTheRowsACommandStarted", testASameTierArrivalLeavesTheRowsACommandStarted},
    {"testAdmissionPlansWithoutALaneThatEnded", testAdmissionPlansWithoutALaneThatEnded},
    {"testCommandBetweenPassesHoldsItsLanes", testCommandBetweenPassesHoldsItsLanes},
    {"testAnAbandonedCommandsRowsCountOnce", testAnAbandonedCommandsRowsCountOnce},
    {"testPassesYieldToAHigherPriority", testPassesYieldToAHigherPriority},
    {"testAFirstPassDoesNotEndStarvation", testAFirstPassDoesNotEndStarvation},
    {"testPromotionBoundsLongGroups", testPromotionBoundsLongGroups},
    {"testAPromotionBetweenPassesYieldsToAHigherPriority", testAPromotionBetweenPassesYieldsToAHigherPriority},
    {"testAPromotedCommandKeepsItsPriorityThroughItsPasses", testAPromotedCommandKeepsItsPriorityThroughItsPasses},
};

} // namespace

int main(int argc, char **argv) {
  const test::TestGroup groups[] = {{"scheduler", kTests}};
  return test::runTests("ragged-scheduler", groups, argc, argv);
}
