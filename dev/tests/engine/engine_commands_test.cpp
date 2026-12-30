#include "EngineHarness.hpp"
#include "EngineTestSupport.hpp"
#include "MemoryPasses.hpp"
#include "TestChecks.hpp"
#include "TestEngine.hpp"
#include "TestExecutor.hpp"
#include "TestKvPool.hpp"
#include "TestRegistry.hpp"
#include "TimingProfile.hpp"
#include "engine/Engine.hpp"
#include "engine/PassCommand.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace splash;
using namespace splash::engine;
using splash::test::Events;
using splash::test::Executor;
using splash::test::guardReleases;
using splash::test::idle;
using splash::test::request;
using splash::test::runUntilIdle;
using splash::test::Spilling;
using splash::test::tickUntil;

namespace {

using splash::test::require;

// A command in three passes over lanes 1 and 2, the lanes in `ended` ended,
// on a scheduler that counts the commands given up.
class PassesOfTwo final {
public:
  PassesOfTwo() {
    for (const uint64_t id : {1, 2})
      scheduler.submit({.id = id, .prefillTokens = 1});
    BatchPlan first{.kind = WorkKind::Prefill, .items = {{.requestId = 1}, {.requestId = 2}}};
    first.passes = 3;
    std::vector<ModelBatchItem> items(2);
    items[0].requestId = 1;
    items[1].requestId = 2;
    command.start(first, std::move(items), {{}, {}});
  }
  // The plan of its next pass.
  [[nodiscard]] BatchPlan next() const { return command.progress()->plan; }
  [[nodiscard]] uint64_t abandoned() const { return scheduler.snapshot().abandonedPassCommands; }

  struct NoWork final : model::PrefillWorkSource {
    [[nodiscard]] model::CommandWork prefillWork(std::span<const model::PrefillLane>) const override {
      return {};
    }
  } work;
  Scheduler scheduler{{}, {.commandRows = 2048, .layers = 3}, work};
  std::set<uint64_t> ended;
  PassCommand command{scheduler, [this](uint64_t id) { return ended.contains(id); }};
};

using Released = std::vector<uint64_t>;

// A lane that ends while another goes on stays in the command, through its passes, until the command is given up.
void testAPassCommandReleasesAnEndedLaneOnlyWhenGivenUp() {
  PassesOfTwo passes;
  passes.ended = {2};
  const Released atEnd = passes.command.laneEnded(2, false);
  const Released atPass = passes.command.passCompleted(passes.next());
  require(atEnd.empty() && atPass.empty() && passes.command.holds(2) && passes.abandoned() == 0,
          "a lane that ended beside one that goes on left its command before the command was given up");
  require(passes.command.yield() == Released{2} && !passes.command.active() && passes.abandoned() == 1,
          "the command given up did not release its lane that ended, alone");
}

// With no pass in flight, the end of its last lane gives the command up at once with every lane.
void testAPassCommandWhoseLanesAllEndedIsGivenUp() {
  PassesOfTwo passes;
  passes.ended = {1};
  const Released first = passes.command.laneEnded(1, false);
  passes.ended = {1, 2};
  require(first.empty() && passes.command.laneEnded(2, false) == Released{1, 2} && !passes.command.active() &&
              passes.abandoned() == 1,
          "the command whose lanes all ended between its passes was not given up with them");
}

// A lane that ends while a pass of its command runs waits for that pass: its completion gives the command up.
void testALaneEndingWithAPassInFlightWaitsForThePass() {
  PassesOfTwo passes;
  passes.ended = {1, 2};
  require(passes.command.laneEnded(2, true).empty() && passes.command.active() && passes.abandoned() == 0,
          "the command was given up while a pass of it was in flight");
  require(passes.command.passCompleted(passes.next()) == Released{1, 2} && !passes.command.active() &&
              passes.abandoned() == 1,
          "the pass's completion did not give up the command whose lanes all ended");
}

// The last pass ends the command and gives up nothing: the lanes that ended end with its results.
void testTheLastPassReleasesNoLane() {
  PassesOfTwo passes;
  for (uint32_t pass = 1; pass < 3; ++pass)
    require(passes.command.passCompleted(passes.next()).empty() && passes.next().pass == pass,
            "a pass did not move the command to its next");
  passes.ended = {1, 2};
  require(passes.command.laneEnded(1, true).empty() && passes.command.passCompleted(passes.next()).empty() &&
              !passes.command.active() && passes.abandoned() == 0,
          "the last pass released lanes or gave its command up");
}

// Yielding without a command gives nothing up.
void testYieldingNoPassCommandDoesNothing() {
  PassesOfTwo passes;
  static_cast<void>(passes.command.yield());
  require(passes.command.yield().empty() && passes.abandoned() == 1,
          "yielding no command gave something up");
}

// A prompt with images runs prefill groups as a text prompt does: an image
// anywhere in a conversation leaves its long prompts' commands groups.
void testImagePromptsRunPrefillGroups() {
  for (bool images : {false, true}) {
    test::TestKvStorage storage(512, 4096, 4);
    KvPool pool(storage, 0);
    engine::Cache cache(pool, nullptr, nullptr);
    Executor model;
    model.groupRows = 4 * model::ExecutionLimits::prefillTokenBudget;
    model.streamedExperts = true;
    Events events;
    engine::Engine engine(test::engineConfig(), cache, model, events);
    guardReleases(storage, engine);
    model.time(test::passingTarget());
    auto value = request(1, std::vector<uint32_t>(8193, 7));
    if (images) {
      value.images = {{4000, 16, 8, 8, 1, 1}};
      value.imagePixels.assign(value.images.front().pixelBytes(splash::ops::kImagePatchPixels), 1);
    }
    engine.submit(std::move(value));
    runUntilIdle(engine);
    require(events.completedCount == 1 && model.prefillChunks.at(1) == 2,
            images ? "a prompt with an image did not run prefill groups"
                   : "a text prompt did not run prefill groups");
  }
}

// A ticket of several commands runs each on the engine's wakes (advance()), the second only once the first has
// completed.
void testTicketAdvancesOnTheEngineWakes() {
  test::TestKvStorage storage(64, 4096, 4);
  KvPool pool(storage, 0);
  engine::Cache cache(pool, nullptr, nullptr);
  Executor model;
  model.stagePrefillUntil = std::make_shared<std::atomic<bool>>(false);
  Events events;
  engine::Engine engine(test::engineConfig(), cache, model, events);
  guardReleases(storage, engine);
  engine.submit(request(1, std::vector<uint32_t>(100, 7)));
  double now = 1;
  for (uint32_t tick = 0; tick < 8; ++tick)
    static_cast<void>(engine.tick(now++));
  require(engine.commandInFlight() && events.completedCount == 0,
          "a prefill command of two ran its second before its first completed");
  *model.stagePrefillUntil = true;
  tickUntil(engine, now, [&] { return idle(engine); },
            "a prefill command of two did not run its second on the engine's wakes");
  require(events.completedCount == 1 && events.failedCount == 0,
          "a prefill command of two did not complete its request");
}

// A long prompt's commands run in passes with a decoding lane's steps between them, each pass with its own page table,
// and only the last commits the rows; a cancel between passes ends the request at once.
void testPrefillPassesInterleaveDecodeAndEndAtACancel() {
  for (const bool cancel : {false, true}) {
    test::TestKvStorage storage(512, 4096, 4);
    KvPool pool(storage, 0);
    engine::Cache cache(pool, nullptr, nullptr);
    Executor model;
    model.groupRows = 4 * model::ExecutionLimits::prefillTokenBudget;
    model.streamedExperts = true;
    model.passes = 48;
    model.decodeFinishes = false;
    // Each command in order: its kind, first lane, pass and passes.
    struct Command final {
      WorkKind kind;
      uint64_t requestId;
      uint32_t pass, passes, rows;
    };
    std::vector<Command> commands;
    model.commandTimes = [&](const BatchPlan &plan, std::span<const ModelBatchItem>) {
      commands.push_back({plan.kind, plan.items.front().requestId, plan.pass, plan.passes,
                          plan.items.front().tokenCount});
      return plan.kind == WorkKind::Decode ? test::CommandTimes{.wallMilliseconds = 100.0}
                                           : test::CommandTimes{500.0, 300.0};
    };
    Events events;
    engine::Engine engine(test::engineConfig({.scheduling = {.decodeShare = 0.5}}), cache, model, events);
    guardReleases(storage, engine);
    model.time(test::passingTarget());
    EngineRequest decoding = request(1, std::vector<uint32_t>(100, 3));
    decoding.maxNewTokens = 10'000;
    engine.submit(std::move(decoding));
    double now = 1;
    tickUntil(engine, now, [&] { return events.outputs.contains(1); }, "the short request did not decode");
    // Two groups, each in the passes that bound it beside the decoding lane.
    engine.submit(request(2, std::vector<uint32_t>(8193, 7)));
    const auto prefill = [](const Command &command) {
      return command.kind == WorkKind::Prefill && command.requestId == 2;
    };
    const auto passes = [&] { return std::ranges::count_if(commands, prefill); };
    if (cancel) {
      tickUntil(engine, now, [&] { return passes() == 3 && !engine.commandInFlight(); },
                "the long prompt did not run three passes");
      engine.cancel(2, 0.0);
      require(engine.snapshot().cancelled == 1, "a cancel between passes did not end the request at once");
      const size_t ran = commands.size();
      for (uint32_t step = 0; step < 8; ++step) static_cast<void>(engine.tick(now++));
      require(passes() == 3 && commands.size() > ran && !model.prefillChunks.contains(2),
              "a cancelled command's passes ran on, or the decoding lane stopped");
    } else {
      tickUntil(engine, now, [&] { return events.outputs.contains(2); }, "the long prompt did not end");
      require(model.prefillChunks.at(2) == 2 && model.prefillRows == 100 + 8193,
              "a command in passes committed its rows other than once, with its last pass");
    }
    std::vector<Command> prefills;
    for (size_t index = 0; index < commands.size(); ++index) {
      const Command &command = commands[index];
      if (!prefill(command)) continue;
      // The command it is a pass of: its first, or once that ended its second.
      const bool second = !prefills.empty() && prefills.front().passes <= prefills.size();
      const uint32_t pass = static_cast<uint32_t>(second ? prefills.size() - prefills.front().passes : prefills.size());
      prefills.push_back(command);
      const Command &first = prefills[second ? prefills.front().passes : 0];
      require(command.passes > 1 && command.rows == first.rows && command.pass == pass &&
                  command.passes == first.passes,
              "a long prompt's command did not run its rows in its passes in order");
      require(!command.pass || (commands[index - 1].kind == WorkKind::Decode && commands[index - 1].requestId == 1),
              "the decoding lane did not step between two passes");
    }
    engine.cancel(1, 0.0);
    if (!cancel) engine.cancel(2, 0.0);
    runUntilIdle(engine);
  }
}

// An engine on a streamed target whose commands may run in six passes, recording them. A command takes 3.4 s of expert
// reads plus 1.5 s a chunk, or with targetTimes the target's own; a decode 100 ms.
struct PassingEngine {
  struct Command final {
    WorkKind kind;
    std::vector<uint64_t> lanes;
    uint32_t pass, passes;
    // The states each lane's item captures.
    std::vector<size_t> captures;
  };
  explicit PassingEngine(bool governed = false)
      : engine(governed ? host.connect({.scheduling = {.decodeShare = 0.5}})
                        : test::engineConfig({.scheduling = {.decodeShare = 0.5}}),
               cache, model, events) {
    model.decodeFinishes = false;
    model.commandTimes = [this](const BatchPlan &plan, std::span<const ModelBatchItem> items) {
      Command command{plan.kind, {}, plan.pass, plan.passes, {}};
      std::vector<model::PrefillLane> lanes;
      for (const ModelBatchItem &item : items) {
        command.lanes.push_back(item.requestId);
        command.captures.push_back(item.stateCaptures.size());
        lanes.push_back({static_cast<uint32_t>(item.logicalPosition), item.tokenCount});
      }
      commands.push_back(std::move(command));
      if (plan.kind == WorkKind::Decode)
        return test::CommandTimes{.wallMilliseconds = 100.0};
      if (targetTimes)
        return test::CommandTimes{.wallMilliseconds =
                                      model.timing->times(lanes, plan.layer, plan.passes - plan.pass).wallMilliseconds};
      uint32_t rows = 0;
      for (const model::PrefillLane &lane : lanes)
        rows += lane.rows;
      return test::CommandTimes{(3400.0 + rows * 1500.0 / 2048) / plan.passes, 3400.0 / plan.passes};
    };
    guardReleases(storage, engine);
    model.time(test::passingTarget());
  }
  // A request of `tokens` prompt tokens of its id, of `priority`.
  void submit(uint64_t id, uint32_t tokens, RequestPriority priority = RequestPriority::Normal) {
    EngineRequest value = request(id, std::vector<uint32_t>(tokens, static_cast<uint32_t>(id)));
    value.priority = priority;
    engine.submit(std::move(value));
  }
  // The prefill commands run so far, a pass each.
  [[nodiscard]] size_t prefills() const {
    return std::ranges::count_if(commands, [](const Command &command) { return command.kind == WorkKind::Prefill; });
  }
  void tickUntil(const std::function<bool()> &done, const char *message) {
    ::tickUntil(engine, now, done, message);
  }

  // Background prompts 1 to `count` of 300 tokens run the first pass of the command they share.
  void runFirstPass(uint64_t count) {
    for (uint64_t id = 1; id <= count; ++id)
      submit(id, 300, RequestPriority::Background);
    tickUntil([&] { return prefills() == 1 && !engine.commandInFlight(); },
              "the Background prompts did not run a pass");
  }

  test::TestKvStorage storage{512, 4096, 4};
  KvPool pool{storage, 0};
  engine::Cache cache{pool, nullptr, nullptr};
  Executor model;
  // What a command may hold, which the engine takes as it is built.
  bool shaped = (test::commandShape(4 * model::ExecutionLimits::prefillTokenBudget, 6, true)(model), true);
  Events events;
  test::GovernedHost host;
  engine::Engine engine;
  std::vector<Command> commands;
  bool targetTimes = false;
  double now = 1;
};

// Short prompts that arrive together share one command in passes. A lane cancelled between passes rides to the last and
// publishes nothing; a command whose every lane is cancelled ends at once, or after its pass in flight.
void testShortPromptsShareACommandInPasses() {
  for (const auto [cancelled, inFlight] : {std::pair{0u, false}, {1u, false}, {3u, false}, {3u, true}}) {
    PassingEngine passing;
    for (uint64_t id = 1; id <= 3; ++id)
      passing.submit(id, 300);
    if (cancelled) {
      passing.tickUntil([&] { return passing.prefills() == 2 && passing.engine.commandInFlight() == inFlight; },
                        "the short prompts did not run two passes");
      for (uint64_t id = 1; id <= cancelled; ++id)
        passing.engine.cancel(id, 0.0);
      require(passing.engine.snapshot().cancelled == (cancelled == 3 && !inFlight ? 3u : 0u),
              cancelled == 3 && !inFlight ? "a command whose lanes were all cancelled went on"
                                          : "a lane cancelled during its command's passes left the command");
    }
    passing.tickUntil([&] { return idle(passing.engine); }, "the short prompts did not end");
    require(passing.prefills() == (cancelled == 3 ? 2u : 6u) &&
                std::ranges::all_of(passing.commands,
                                    [](const PassingEngine::Command &command) {
                                      return command.kind != WorkKind::Prefill ||
                                             (command.lanes == std::vector<uint64_t>{1, 2, 3} &&
                                              command.passes == 6 &&
                                              command.captures == std::vector<size_t>{1, 1, 1});
                                    }),
            "short prompts did not share one command in passes, each pass with every lane's capture");
    const EngineSnapshot counts = passing.engine.snapshot();
    require(counts.cancelled == cancelled && passing.events.completedCount == 3 &&
                counts.replayStatePublications == 3 - cancelled,
            "a lane cancelled between its command's passes committed, or a lane that ran did not");
  }
}

// The SSD's time for a prompt's table rows reaches the plans: a first pass that may wait for them, however short, sizes
// none after it.
void testAPromptsTableReadsReachItsPlans() {
  struct Reads final : model::PromptReads {
    uint64_t tokensAhead() const override { return 0; }
    void start(std::span<const uint32_t>, uint32_t) override {}
    double milliseconds(std::span<const uint32_t>, uint32_t) override { return 400.0; }
  } reads;
  for (const bool reading : {false, true}) {
    PassingEngine passing;
    passing.model.reads = reading ? &reads : nullptr;
    uint32_t prefills = 0;
    passing.model.commandTimes = [&](const BatchPlan &plan, std::span<const ModelBatchItem>) {
      prefills += plan.kind == WorkKind::Prefill;
      return test::CommandTimes{.wallMilliseconds = 1.0};
    };
    passing.submit(1, 2 * model::ExecutionLimits::prefillTokenBudget);
    passing.tickUntil([&] { return idle(passing.engine); }, "the prompt did not end");
    require((prefills > 2) == reading, "a command's rest forgot its table reads, or its layers' time");
  }
}

// A Foreground request that arrives between a command's passes starts at once, and its prompt runs before the next
// pass; the command's lanes then run their rows again from a first pass.
void testAHigherPriorityIsNotHeldBehindPasses() {
  PassingEngine passing;
  passing.runFirstPass(2);
  passing.submit(3, 100, RequestPriority::Foreground);
  const size_t arrived = passing.commands.size();
  passing.tickUntil([&] { return passing.events.usage.contains(3); }, "the Foreground request did not end");
  require(passing.events.startIds.back() == 3 && passing.commands.at(arrived).lanes == std::vector<uint64_t>{3},
          "a higher priority's start waited for a command between its passes");
  passing.tickUntil([&] { return idle(passing.engine); }, "the Background requests did not end");
  const auto rerun = std::ranges::find_if(passing.commands.begin() + static_cast<std::ptrdiff_t>(arrived),
                                          passing.commands.end(), [](const PassingEngine::Command &command) {
                                            return command.lanes == std::vector<uint64_t>{1, 2};
                                          });
  require(rerun != passing.commands.end() && rerun->pass == 0 && passing.events.completedCount == 3 &&
              passing.events.failedCount == 0,
          "an abandoned command's lanes did not run their rows again from a first pass");
}

// A higher priority's arrival gives up a command with cancelled lanes, which end with it, and the live lane runs its
// rows again.
void testLanesCancelledBetweenPassesHoldNoArrivalBack() {
  PassingEngine passing;
  passing.runFirstPass(3);
  const PassingEngine::Command first = passing.commands.back();
  require(first.kind == WorkKind::Prefill && first.lanes == std::vector<uint64_t>{1, 2, 3} && first.passes >= 4,
          "the Background prompts did not share a command in passes");
  passing.tickUntil([&] { return passing.prefills() == first.passes / 2 && !passing.engine.commandInFlight(); },
                    "the Background prompts did not run half their passes");
  for (uint64_t id = 2; id <= 3; ++id)
    passing.engine.cancel(id, 0.0);
  passing.submit(4, 100, RequestPriority::Foreground);
  const size_t arrived = passing.commands.size();
  passing.tickUntil([&] { return passing.events.usage.contains(4); }, "the Foreground request did not end");
  require(passing.commands.at(arrived).lanes == std::vector<uint64_t>{4},
          "a higher priority's arrival waited for a command whose other lanes were cancelled halfway through its " +
              std::to_string(first.passes) + " passes");
  passing.tickUntil([&] { return idle(passing.engine); }, "the requests did not end");
  const EngineSnapshot counts = passing.engine.snapshot();
  require(counts.completed == 2 && counts.cancelled == 2 && passing.events.failedCount == 0,
          "the requests did not end as two completed and two cancelled");
}

// A lane suspended between its command's passes abandons the command, whose lanes then run again from a first pass. A
// lane cancelled there gives the arrival its lane instead, and none is suspended.
void testALaneSuspendedBetweenPassesAbandonsItsCommand() {
  for (const bool cancelled : {false, true}) {
    PassingEngine passing;
    // The Foreground start, of a higher priority, abandons the command (Scheduler::yieldsTo).
    passing.targetTimes = true;
    for (uint64_t id = 1; id <= 4; ++id)
      passing.submit(id, 300, RequestPriority::Background);
    const auto lanes = [](const PassingEngine::Command &command, std::vector<uint64_t> ids) {
      return command.kind == WorkKind::Prefill && command.lanes == ids;
    };
    passing.tickUntil(
        [&] {
          return std::ranges::count_if(passing.commands, [&](const PassingEngine::Command &command) {
                   return lanes(command, {1, 2, 3, 4});
                 }) == 1 &&
                 !passing.engine.commandInFlight();
        },
        "the Background prompts did not run a pass of their command");
    if (cancelled) {
      passing.engine.cancel(4, 0.0);
      require(passing.engine.snapshot().cancelled == 0, "a lane cancelled between its command's passes left it");
    }
    passing.submit(5, 100, RequestPriority::Foreground);
    passing.tickUntil([&] { return idle(passing.engine); }, "the requests did not end");
    std::vector<PassingEngine::Command> prefills;
    for (const PassingEngine::Command &command : passing.commands)
      if (command.kind == WorkKind::Prefill)
        prefills.push_back(command);
    // The lanes that run again: the command's, the suspended one resumed.
    const std::vector<uint64_t> resumed = cancelled ? std::vector<uint64_t>{1, 2, 3} : std::vector<uint64_t>{1, 2, 3, 4};
    // The first prefill after the arrival's passes.
    const auto rerun = std::find_if(prefills.begin() + 1, prefills.end(),
                                    [&](const PassingEngine::Command &command) { return !lanes(command, {5}); });
    require(passing.engine.snapshot().prioritySuspensions == !cancelled &&
                passing.engine.snapshot().cancelled == cancelled && prefills.size() > 2 &&
                lanes(prefills[1], {5}) && prefills[1].pass == 0 && rerun != prefills.end() &&
                rerun->lanes == resumed && rerun->pass == 0 &&
                std::ranges::count_if(prefills, [&](const PassingEngine::Command &command) {
                  return lanes(command, resumed) && command.pass;
                }) == 5 &&
                passing.events.completedCount == 5 && passing.events.failedCount == 0,
            "a command whose lane was suspended between its passes ran on, the arrival did not run next, or its "
            "lanes did not run again");
  }
}

// A stop that reaches a lane between its command's passes ends it with that command, as Stop, and emits nothing more.
// Only a resumed lane that replays its tokens has output there.
void testAStopBetweenPassesFinishesAsStop() {
  PassingEngine passing;
  // Lane 1, with the shortest prompt the least work, yields its lane to a Foreground arrival.
  for (uint64_t id = 1; id <= 4; ++id) {
    EngineRequest lane = request(id, std::vector<uint32_t>(id == 1 ? 100 : 300, static_cast<uint32_t>(id)));
    lane.priority = RequestPriority::Background;
    lane.maxNewTokens = 1000;
    passing.engine.submit(std::move(lane));
  }
  passing.tickUntil(
      [&] {
        return std::ranges::all_of(std::array<uint64_t, 4>{1, 2, 3, 4},
                                   [&](uint64_t id) { return !passing.events.outputs[id].empty(); });
      },
      "the Background lanes did not decode");
  passing.submit(5, 100, RequestPriority::Foreground);
  const size_t arrived = passing.commands.size();
  const auto replayBetweenPasses = [&] {
    if (passing.engine.commandInFlight() || passing.commands.size() == arrived)
      return false;
    const PassingEngine::Command &last = passing.commands.back();
    return last.kind == WorkKind::Prefill && last.lanes == std::vector<uint64_t>{1} && last.pass + 1 < last.passes;
  };
  passing.tickUntil([&] { return passing.events.usage.contains(5) && replayBetweenPasses(); },
                    "the suspended lane did not resume into a replay in passes");
  require(passing.engine.snapshot().prioritySuspensions == 1, "the arrival did not suspend the lane");
  const size_t emitted = passing.events.outputs.at(1).size();

  passing.engine.stop(1);
  passing.tickUntil([&] { return passing.events.reasons.contains(1); }, "the stopped lane did not end");
  for (uint64_t id = 2; id <= 4; ++id)
    passing.engine.cancel(id, 0.0);
  passing.tickUntil([&] { return idle(passing.engine); }, "the requests did not end");
  const EngineSnapshot counts = passing.engine.snapshot();
  require(passing.events.reasons.at(1) == EngineFinishReason::Stop && passing.events.outputs.at(1).size() == emitted &&
              counts.completed == 2 && counts.cancelled == 3 && counts.failed == 0,
          "a stop between a replay's passes did not finish as Stop with nothing more emitted");
}

// A start that takes a lower resident's lane starts in the tick that takes it.
void testAStartThatTakesALaneRunsTheNextCommand() {
  PassingEngine passing;
  for (uint64_t id = 1; id <= 4; ++id) {
    EngineRequest lane = request(id, std::vector<uint32_t>(300, static_cast<uint32_t>(id)));
    lane.priority = RequestPriority::Background;
    lane.maxNewTokens = 100'000;
    lane.deadlineMilliseconds = 1e9;
    passing.engine.submit(std::move(lane));
  }
  passing.tickUntil(
      [&] {
        return passing.engine.commandInFlight() &&
               std::ranges::all_of(std::array<uint64_t, 4>{1, 2, 3, 4},
                                   [&](uint64_t id) { return !passing.events.outputs[id].empty(); });
      },
      "the Background lanes did not decode");
  // The command in flight is the last recorded.
  const size_t arrived = passing.commands.size();
  passing.submit(5, 100, RequestPriority::Foreground);
  passing.tickUntil([&] { return passing.commands.size() > arrived; }, "no command followed the one in flight");
  const PassingEngine::Command &next = passing.commands[arrived];
  require(passing.engine.snapshot().prioritySuspensions == 1 && next.kind == WorkKind::Prefill &&
              next.lanes == std::vector<uint64_t>{5},
          "the command after a Foreground arrival under four Background lanes was not its prompt's");
  passing.tickUntil([&] { return passing.events.usage.contains(5); }, "the Foreground request did not end");
  for (uint64_t id = 1; id <= 4; ++id)
    passing.engine.cancel(id, 0.0);
  passing.tickUntil([&] { return idle(passing.engine); }, "the requests did not end");
  const EngineSnapshot counts = passing.engine.snapshot();
  require(counts.completed == 1 && counts.cancelled == 4 && passing.events.failedCount == 0,
          "the requests did not end as one completed and four cancelled");
}

// A higher-priority prompt refused its KV takes the memory of the Background command between its passes before any lane
// yields.
void testAHigherPriorityTakesWhatACommandBetweenPassesHolds() {
  PassingEngine passing(true);
  passing.host.bookStates(passing.model);
  // While growth is blocked an extent asks for one state's buffers, which the limit leaves no room for, and the buffers
  // going back unblock it.
  bool blocked = false;
  passing.model.kvGrowthBlocked = &blocked;
  passing.storage.growthAllowed = [&](uint32_t) {
    return !blocked || static_cast<bool>(passing.host.reserve(64));
  };
  passing.runFirstPass(2);
  blocked = true;
  passing.host.leaveRoom(0);
  passing.submit(3, 100, RequestPriority::Foreground);
  const size_t arrived = passing.commands.size();
  passing.tickUntil([&] { return idle(passing.engine); }, "the requests did not end");
  const auto rerun = std::ranges::find_if(passing.commands.begin() + static_cast<std::ptrdiff_t>(arrived),
                                          passing.commands.end(), [](const PassingEngine::Command &command) {
                                            return command.lanes == std::vector<uint64_t>{1, 2};
                                          });
  const EngineSnapshot counts = passing.engine.snapshot();
  require(counts.resourceSuspensions == 0 && counts.prioritySuspensions == 0 &&
              passing.model.reclaimedIdleStateBytes != 0 &&
              passing.commands.at(arrived).lanes == std::vector<uint64_t>{3} && rerun != passing.commands.end() &&
              rerun->pass == 0 && passing.events.completedCount == 3 && passing.events.failedCount == 0,
          "a higher priority's refused KV suspended a lane of a command between its passes");
}

// A target whose split takes several steps a command (CommandLimits::loneRows)
// runs a lone prompt in long commands, each with at most the captured rows the
// draft's memory holds: none is cut where the checkpoints lie a command apart,
// and one a head's state shortens ends where that memory is full. A warm-up's
// commands keep to a chunk.
void testALonePromptsLongCommandsHoldTheirCaptures() {
  constexpr uint32_t kChunk = model::ExecutionLimits::prefillTokenBudget, kLong = 3 * kChunk;
  const auto commandsOf = [&](uint32_t tokens, uint32_t apart, uint32_t head, uint32_t output) {
    std::vector<uint32_t> rows;
    test::EngineHarness h({.pages = 2048,
                           .engine = {.maxContext = 40'000, .prefillCheckpointTokens = apart},
                           .shape = [&](Executor &model) { model.loneRows = kLong; }});
    h.model.commandTimes = [&](const BatchPlan &plan, std::span<const ModelBatchItem> items) {
      if (plan.kind == WorkKind::Prefill) rows.push_back(items.front().tokenCount);
      return test::CommandTimes{10.0, 5.0};
    };
    EngineRequest prompt = request(1, std::vector<uint32_t>(tokens, 7));
    prompt.maxNewTokens = output;
    prompt.headTokens = head;
    h.engine.submit(std::move(prompt));
    runUntilIdle(h.engine);
    require(h.events.completedCount == 1 && std::accumulate(rows.begin(), rows.end(), 0u) == tokens,
            "a prompt of long commands did not run each row once");
    return rows;
  };
  using Rows = std::vector<uint32_t>;
  // The last two share their rows evenly, and the last captures the page past the replay point too.
  require(commandsOf(32'768, kLong, 0, 8) == Rows{kLong, kLong, kLong, kLong, 2 * kChunk, 2 * kChunk},
          "a lone prompt's long commands were cut though their checkpoints lie a command apart");
  require(commandsOf(6000, kLong, 0, 8) == Rows{6000}, "a prompt of less than a command did not run as one");
  require(commandsOf(32'768, 4096, 0, 8).size() > 6, "checkpoints two windows apart cut no command");
  // The head's window ends at 2,900 and the first checkpoint's begins at 4,096: a page of it fits.
  require(commandsOf(32'768, kLong, 2900, 8).front() == 4096 + 32, "the first command captures the head's window and more");
  for (const uint32_t rows : commandsOf(20'000, kLong, 0, 1))
    require(rows <= kChunk, "a warm-up ran a command of " + std::to_string(rows) + " rows");
}

// Each later pass runs every lane's page table cut anew: a memory-control pass between passes that moves a page is
// followed.
void testLaterPassesFollowEveryLanesMovedPages() {
  test::TestKvStorage storage(16, 4096, 4);
  KvPool pool(storage, 0);
  engine::Cache cache(pool, nullptr, nullptr);
  Executor model;
  model.kv = &storage;
  model.groupRows = 4 * model::ExecutionLimits::prefillTokenBudget;
  model.streamedExperts = true;
  model.passes = 6;
  std::vector<std::pair<std::vector<uint64_t>, uint32_t>> prefills;
  model.commandTimes = [&](const BatchPlan &plan, std::span<const ModelBatchItem> items) {
    std::vector<uint64_t> lanes;
    uint32_t rows = 0;
    for (const ModelBatchItem &item : items) {
      lanes.push_back(item.requestId);
      rows += item.tokenCount;
    }
    if (plan.kind == WorkKind::Prefill)
      prefills.emplace_back(std::move(lanes), plan.pass);
    return test::CommandTimes{(3400.0 + rows * 1500.0 / 2048) / plan.passes, 3400.0 / plan.passes};
  };
  Events events;
  const EngineConfig config = test::engineConfig();
  engine::Engine engine(config, cache, model, events);
  guardReleases(storage, engine);
  model.time(test::passingTarget());
  double now = 1;
  engine.submit(request(1, std::vector<uint32_t>(65, 1)));
  tickUntil(engine, now, [&] { return idle(engine); }, "the first prompt did not end");
  prefills.clear();
  for (const auto &[id, tokens] : {std::pair{uint64_t{2}, 129u}, {uint64_t{3}, 50u}}) {
    EngineRequest prompt = request(id, std::vector<uint32_t>(tokens, static_cast<uint32_t>(id)));
    prompt.maxNewTokens = 2;
    engine.submit(std::move(prompt));
  }
  tickUntil(engine, now, [&] { return prefills.size() == 1 && !engine.commandInFlight(); },
            "the two prompts did not run a pass of their command");
  require(prefills.back() == std::pair{std::vector<uint64_t>{3, 2}, 0u}, "the two prompts did not share a command");
  const uint64_t revision = cache.pageTable(2).revision;
  static_cast<void>(test::criticalPass(*config.governor));
  const CacheSnapshot reclaimed = cache.snapshot();
  require(reclaimed.pool.extentCompactions == 1 && reclaimed.pool.extentReleases == 1 &&
              cache.pageTable(2).revision > revision,
          "the memory-control pass did not move the second lane's page");
  tickUntil(engine, now, [&] { return idle(engine); }, "the two prompts did not end");
  require(events.completedCount == 3 && events.failedCount == 0,
          "a later pass did not follow a lane's moved page");
}

// A higher-priority start beside a Background command between its passes, refused its state, takes memory from the lane
// that yields first, whose suspension gives the command up.
void testAHigherPriorityStartBesideACommandBetweenPassesIsAStart() {
  PassingEngine passing(true);
  passing.runFirstPass(2);
  // Until state buffers come back, its state asks the engine's limit for one state's, which it leaves no room for.
  passing.model.beginGrowthBlocked = [&] {
    return passing.model.lastBeginId == 3 && *passing.model.evictedStateBytes == 0 &&
           !passing.host.reserve(64);
  };
  passing.host.leaveRoom(0);
  passing.submit(3, 100, RequestPriority::Foreground);
  passing.tickUntil([&] { return idle(passing.engine); }, "the requests did not end");
  const EngineSnapshot counts = passing.engine.snapshot();
  require(counts.prioritySuspensions == 1 && counts.resourceSuspensions == 0 &&
              passing.events.completedCount == 3 && passing.events.failedCount == 0,
          "a higher priority's refused start took the command between its passes, or a lane yielded for memory");
}

// A lane that ends at its deadline during its command's passes ends once.
void testALaneThatExpiredBetweenPassesEndsOnce() {
  PassingEngine passing;
  passing.submit(1, 300);
  EngineRequest expiring = request(2, std::vector<uint32_t>(300, 2));
  expiring.deadlineMilliseconds = 5000;
  passing.engine.submit(std::move(expiring));
  passing.tickUntil([&] { return passing.prefills() == 1 && !passing.engine.commandInFlight(); },
                    "the prompts did not run a pass of their command");
  const auto hold = std::make_shared<std::atomic<bool>>(false);
  passing.model.holdPrefillUntil = hold;
  passing.tickUntil([&] { return passing.engine.commandInFlight(); }, "the command's next pass did not start");
  passing.now = 5000;
  require(passing.engine.tick(passing.now++) && !passing.engine.tick(passing.now++),
          "a lane that ended during its command's passes kept the engine busy");
  *hold = true;
  passing.model.holdPrefillUntil.reset();
  passing.tickUntil([&] { return idle(passing.engine); }, "the requests did not end");
  require(passing.events.failedCount == 1 && passing.events.completedCount == 1,
          "the expired lane did not fail once, or the other did not complete");
}

// The lane that yields is chosen after the ladder: a superseding prompt refused its KV gives up the command between
// passes, which ends its cancelled lane, and then suspends the live one.
void testTheLaneThatYieldsIsChosenAfterTheLadder() {
  PassingEngine passing;
  passing.runFirstPass(2);
  passing.engine.cancel(2, 0.0);
  passing.storage.growthBlocked = true;
  passing.submit(3, 3000, RequestPriority::Foreground);
  passing.tickUntil([&] { return passing.engine.snapshot().resourceSuspensions == 1; },
                    "the Foreground prompt's refused KV did not suspend the live Background lane");
  require(passing.engine.snapshot().cancelled == 1, "the cancelled lane did not end with its command");
  passing.storage.growthBlocked = false;
  passing.tickUntil([&] { return idle(passing.engine); }, "the requests did not end");
  const EngineSnapshot counts = passing.engine.snapshot();
  require(counts.cancelled == 1 && counts.completed == 2 && counts.failed == 0,
          "a lane the ladder ended was chosen to yield");
}

// A lane that ended between its command's passes never yields: refused memory gives the command up instead, which ends
// that lane and reruns the live one.
void testALaneThatEndedBetweenPassesIsNotSuspended() {
  for (const uint64_t ending : {uint64_t{3}, uint64_t{2}}) {
    for (const bool cancelled : {true, false}) {
      PassingEngine passing;
      passing.model.decodeTokens = 8;
      EngineRequest decoding = request(1, std::vector<uint32_t>(100, 1));
      decoding.maxNewTokens = 400;
      passing.engine.submit(std::move(decoding));
      passing.tickUntil([&] { return passing.events.outputs.contains(1); }, "the decoding lane did not decode");
      for (const uint64_t id : {uint64_t{2}, uint64_t{3}}) {
        EngineRequest prompt = request(id, std::vector<uint32_t>(300, static_cast<uint32_t>(id)));
        if (id == ending)
          prompt.deadlineMilliseconds = 5000;
        passing.engine.submit(std::move(prompt));
      }
      const size_t submitted = passing.commands.size();
      const size_t prefills = passing.prefills();
      // A decoding step runs between the passes.
      passing.tickUntil(
          [&] { return passing.prefills() == prefills + 1 && passing.commands.back().kind == WorkKind::Decode; },
          "the prompts did not run a pass of their command");
      const auto pass = std::ranges::find_if(passing.commands.begin() + static_cast<std::ptrdiff_t>(submitted),
                                             passing.commands.end(), [](const PassingEngine::Command &command) {
                                               return command.kind == WorkKind::Prefill;
                                             });
      require(pass->lanes == std::vector<uint64_t>{2, 3} && pass->passes > 1,
              "the prompts did not share a command in passes");
      if (cancelled) {
        passing.engine.cancel(ending, 0.0);
      } else {
        passing.now = 5000;
        static_cast<void>(passing.engine.tick(passing.now++));
      }
      const EngineSnapshot before = passing.engine.snapshot();
      require(before.cancelled + before.timedOut + before.failed == 0,
              "a lane that ended between its command's passes left it");
      passing.storage.growthBlocked = true;
      const size_t ended = passing.commands.size();
      passing.tickUntil(
          [&] {
            const EngineSnapshot counts = passing.engine.snapshot();
            return counts.cancelled + counts.timedOut == 1 || counts.resourceSuspensions;
          },
          "the lane that ended did not end");
      passing.storage.growthBlocked = false;
      passing.tickUntil([&] { return idle(passing.engine); }, "the requests did not end");
      // The command never runs its last pass: it is given up, and the live lane's rows run again from a first pass.
      const auto lanes = [&](std::vector<uint64_t> ids) {
        return std::ranges::find_if(passing.commands.begin() + static_cast<std::ptrdiff_t>(ended),
                                    passing.commands.end(), [&](const PassingEngine::Command &command) {
                                      return command.kind == WorkKind::Prefill && command.lanes == ids &&
                                             (ids.size() == 1 || command.pass + 1 == command.passes);
                                    });
      };
      const auto rerun = lanes({ending == 3 ? uint64_t{2} : uint64_t{3}});
      const EngineSnapshot counts = passing.engine.snapshot();
      require(counts.resourceSuspensions == 0 && counts.prioritySuspensions == 0 &&
                  counts.cancelled == cancelled && counts.timedOut == !cancelled && counts.failed == 0 &&
                  counts.completed == 2 &&
                  lanes({2, 3}) == passing.commands.end() && rerun != passing.commands.end() && rerun->pass == 0,
              "a lane that ended between its command's passes was suspended, or the command not given up");
    }
  }
}

// A lane of a command in passes ends at its deadline as it does at a cancel: at once between the passes, and after a
// pass in flight.
void testADeadlineEndsALaneOfACommandInPasses() {
  enum class When { BetweenPasses, InAPass };
  for (const When when : {When::BetweenPasses, When::InAPass}) {
    PassingEngine passing;
    if (when == When::BetweenPasses) {
      EngineRequest decoding = request(1, std::vector<uint32_t>(100, 1));
      decoding.maxNewTokens = 10'000;
      decoding.deadlineMilliseconds = 1e9;
      passing.engine.submit(std::move(decoding));
      passing.tickUntil([&] { return passing.events.outputs.contains(1); }, "the decoding lane did not decode");
    }
    EngineRequest expiring = request(2, std::vector<uint32_t>(8193, 2));
    expiring.deadlineMilliseconds = 5000;
    passing.engine.submit(std::move(expiring));
    const auto expiringPasses = [&] {
      return std::ranges::count_if(passing.commands, [](const PassingEngine::Command &command) {
        return command.kind == WorkKind::Prefill && std::ranges::count(command.lanes, 2u);
      });
    };
    passing.tickUntil(
        [&] {
          return expiringPasses() == 1 + (when == When::InAPass) && passing.engine.commandInFlight() &&
                 (when != When::BetweenPasses || passing.commands.back().kind == WorkKind::Decode);
        },
        "the expiring prompt did not run its passes");
    passing.now = 5000;
    static_cast<void>(passing.engine.tick(passing.now++));
    const std::optional<double> wakeup = passing.engine.nextWakeupMilliseconds();
    require(passing.events.failedCount == 1 && (!wakeup || *wakeup >= passing.now),
            "a lane whose deadline passed during its command's passes did not end there");
    if (when == When::BetweenPasses)
      passing.engine.cancel(1, 0.0);
    passing.tickUntil([&] { return idle(passing.engine); }, "the requests did not end");
    require(expiringPasses() == 1 + (when == When::InAPass) && passing.events.failedCount == 1,
            "a lane whose deadline passed during its command's passes was run again");
  }
}

// During recovery admission waits for no command's passes either: a suspended lane resumes between them, and its replay
// runs once the Normal prompt's command has run its last.
void testRecoveryAdmitsBetweenPasses() {
  PassingEngine passing;
  passing.model.beginGrowthBlocked = [&] {
    return passing.model.lastBeginId == 2 && passing.model.requests.at(1).resident;
  };
  EngineRequest background = request(1, std::vector<uint32_t>(65, 1));
  background.priority = RequestPriority::Background;
  background.maxNewTokens = 1000;
  passing.engine.submit(std::move(background));
  passing.tickUntil([&] { return passing.events.outputs.contains(1); }, "the Background lane did not decode");
  passing.submit(2, 300);
  const auto normal = [](const PassingEngine::Command &command) {
    return command.kind == WorkKind::Prefill && command.lanes == std::vector<uint64_t>{2};
  };
  passing.tickUntil([&] { return std::ranges::count_if(passing.commands, normal) == 2 && !passing.engine.commandInFlight(); },
                    "the Normal prompt did not run two passes");
  require(passing.engine.snapshot().prioritySuspensions == 1 && passing.engine.snapshot().resourceResumptions == 1,
          "a suspended request did not resume between a command's passes");
  // The first command of the Normal prompt, and the Background lane's replay after it, if it ran.
  const auto replay = [&] {
    const auto first = std::ranges::find_if(passing.commands, normal);
    return std::pair{first, std::find_if(first, passing.commands.end(), [](const PassingEngine::Command &command) {
                       return command.kind == WorkKind::Prefill && command.lanes == std::vector<uint64_t>{1};
                     })};
  };
  passing.tickUntil([&] { return replay().second != passing.commands.end(); }, "the suspended request did not replay");
  const auto [first, replayed] = replay();
  require(std::count_if(first, replayed, normal) == 6, "a lower priority's replay ran between a command's passes");
  passing.engine.cancel(1, 0.0);
  passing.tickUntil([&] { return idle(passing.engine); }, "engine did not reach idle");
  require(passing.events.failedCount == 0, "a request failed");
}

// A Resident request that continues a Spill request's prefix holds its blocks spilled too, so its prompt runs as
// prefill groups.
void testAResidentLaneHoldingSpilledBlocksRunsPrefillGroups() {
  // Resident KV holds 120 pages, and the engine's limit no more, so a request whose projection does not fit starts
  // Spill.
  Spilling spill(256, false, 120 * 100, 0, {4}, test::commandShape(4 * model::ExecutionLimits::prefillTokenBudget),
                 {.limitBytes = 120 * 100});
  spill.model.time(test::heavyHistoryTarget());
  // 136 projected pages: it spills, and decodes below the next request's priority, its pages released at the wall.
  EngineRequest spilling = Spilling::prompt(1, 1, 8, 4'096);
  spilling.priority = RequestPriority::Background;
  spill.engine.submit(std::move(spilling));
  spill.runUntil([&] { return spill.events.outputs[1].size() >= 10; },
                 "the Spill request did not decode");
  spill.releaseAtTheWall(1);
  // Its eight pages, then 64 pages and a token, two chunks or a group: 73
  // pages in all with its output, which memory holds.
  std::vector<uint32_t> prompt(8 * KvCache::pageTokens, 1);
  prompt.resize(prompt.size() + 64 * KvCache::pageTokens + 1, 2);
  EngineRequest continuing = request(2, std::move(prompt));
  continuing.maxNewTokens = 1;
  spill.engine.submit(std::move(continuing));
  spill.runUntil([&] { return spill.events.usage.contains(2); },
                 "the Resident request did not run");
  const SpillRequestsSnapshot counts = spill.engine.snapshot().spill;
  require(counts.spill == 1 && counts.resident == 1 &&
              spill.events.starts.back() == 8 * KvCache::pageTokens &&
              spill.model.prefillChunks.at(2) == 1,
          "a Resident request holding spilled blocks ran its prompt a chunk a command");
  spill.engine.cancel(1, 0.0);
  spill.runUntilIdle();
}

// The rule for lanes that ended holds for refused spilled-KV reads too, a decoding lane's hot block cache and a
// prompt's staging: the command is given up, and only a live lane yields.
void testASpilledReadsRefusalFollowsTheRuleForLanesThatEnded() {
  struct Lanes final {
    std::vector<uint64_t> ids;
    uint32_t pass, passes;
  };
  const auto setUp = [](Spilling &spill, std::vector<Lanes> &prefills) {
    spill.model.commandTimes = [&prefills](const BatchPlan &plan, std::span<const ModelBatchItem> items) {
      if (plan.kind == WorkKind::Decode)
        return test::CommandTimes{.wallMilliseconds = 100.0};
      Lanes command{{}, plan.pass, plan.passes};
      uint32_t rows = 0;
      for (const ModelBatchItem &item : items) {
        command.ids.push_back(item.requestId);
        rows += item.tokenCount;
      }
      prefills.push_back(std::move(command));
      return test::CommandTimes{(3400.0 + rows * 1500.0 / 2048) / plan.passes, 3400.0 / plan.passes};
    };
    spill.model.time(test::passingTarget());
  };
  const auto sharing = [](const Spilling &spill, const std::vector<Lanes> &prefills) {
    return !prefills.empty() && prefills.back().ids.size() == 2 && prefills.back().pass + 1 < prefills.back().passes &&
           !spill.engine.commandInFlight();
  };
  {
    // The engine's limit holds 200 pages of Resident KV: the first request
    // projects 209 and starts Spill (Engine::placement).
    Spilling spill(1024, false, 200 * 100, 0, {4}, test::commandShape(4 * model::ExecutionLimits::prefillTokenBudget, 6, true),
                   {.limitBytes = 200 * 100});
    std::vector<Lanes> prefills;
    setUp(spill, prefills);
    spill.engine.submit(Spilling::prompt(1, 1, 80, 4096));
    spill.runUntil([&] { return spill.events.outputs.contains(1); }, "the Spill lane did not decode");
    spill.releaseAtTheWall(1);
    spill.engine.submit(Spilling::prompt(2, 2, 9, 1));
    spill.engine.submit(Spilling::prompt(3, 3, 9, 1));
    spill.runUntil([&] { return sharing(spill, prefills); }, "the two prompts did not share a command in passes");
    spill.engine.cancel(3, 0.0);
    require(spill.engine.snapshot().cancelled == 0, "the cancelled lane left its command");
    spill.model.refusedSpilledReads = {1};
    spill.runUntil([&] { return spill.engine.snapshot().cancelled == 1; }, "the cancelled lane did not end");
    spill.model.refusedSpilledReads.clear();
    require(spill.engine.snapshot().resourceSuspensions == 0, "a lane yielded beside one that gave its command up");
    spill.engine.cancel(1, 0.0);
    spill.runUntilIdle();
    require(spill.events.completedCount == 3 && spill.events.failedCount == 0, "the requests did not end");
  }
  {
    Spilling spill(1024, true, 100'000, 0, Spilling::Extent{64}, test::commandShape(4 * model::ExecutionLimits::prefillTokenBudget, 6, true));
    std::vector<Lanes> prefills;
    setUp(spill, prefills);
    const std::vector<uint32_t> earlier(40 * KvCache::pageTokens + 1, 7);
    spill.engine.submit(request(1, earlier));
    spill.runUntilIdle();
    for (uint64_t id = 2; id <= 3; ++id) {
      EngineRequest background = request(id, std::vector<uint32_t>(300, static_cast<uint32_t>(id)));
      background.priority = RequestPriority::Background;
      spill.engine.submit(std::move(background));
    }
    spill.runUntil([&] { return sharing(spill, prefills); }, "the Background prompts did not share a command in passes");
    spill.engine.cancel(3, 0.0);
    spill.model.refusedStaging = {4};
    std::vector<uint32_t> prompt = earlier;
    prompt.insert(prompt.end(), 300, 9);
    EngineRequest foreground = request(4, prompt);
    foreground.priority = RequestPriority::Foreground;
    spill.engine.submit(std::move(foreground));
    spill.runUntil([&] { return spill.engine.snapshot().resourceSuspensions == 1; },
                   "the refused prompt did not take its memory from the live lane");
    require(spill.engine.snapshot().cancelled == 1, "the cancelled lane did not end with its command");
    spill.model.refusedStaging.clear();
    spill.runUntilIdle();
    const EngineSnapshot counts = spill.engine.snapshot();
    require(counts.cancelled == 1 && spill.events.failedCount == 0 && spill.events.completedCount == 4,
            "the requests did not end once each");
  }
}

// On a target that can spill, a superseding prompt refused its KV takes the command between its passes first: that
// costs its claim nothing.
void testASupersedingPromptTakesACommandsMemoryBeforeSpilling() {
  Spilling spill(64, false, 100'000, 0, {4}, test::commandShape(4 * model::ExecutionLimits::prefillTokenBudget, 6, true));
  spill.host.bookStates(spill.model);
  std::vector<std::pair<uint64_t, uint32_t>> prefills;
  spill.model.commandTimes = [&](const BatchPlan &plan, std::span<const ModelBatchItem>) {
    if (plan.kind == WorkKind::Prefill)
      prefills.emplace_back(plan.items.front().requestId, plan.pass);
    return test::CommandTimes{};
  };
  // Once the prompt has started Resident, an extent asks for one state's buffers, which the limit leaves no room for,
  // until buffers go back.
  bool blocked = false;
  spill.model.kvGrowthBlocked = &blocked;
  spill.storage.growthAllowed = [&](uint32_t) {
    if (blocked)
      return static_cast<bool>(spill.host.reserve(64));
    spill.host.leaveRoom(std::nullopt);
    return true;
  };
  spill.model.beginObserver = [&] {
    if (spill.model.lastBeginId == 3) {
      blocked = true;
      spill.host.leaveRoom(0);
    }
  };
  spill.model.time(test::passingTarget());
  for (uint64_t id = 1; id <= 2; ++id) {
    EngineRequest background = Spilling::prompt(id, static_cast<uint32_t>(id), 4, 1);
    background.priority = RequestPriority::Background;
    spill.engine.submit(std::move(background));
  }
  spill.runUntil([&] { return !prefills.empty() && !spill.engine.commandInFlight(); },
                 "the Background prompts did not run a pass");
  EngineRequest foreground = Spilling::prompt(3, 3, 4, 1);
  foreground.priority = RequestPriority::Foreground;
  spill.engine.submit(std::move(foreground));
  spill.runUntilIdle();
  const EngineSnapshot counts = spill.engine.snapshot();
  require(counts.spill.spill == 0 && counts.resourceSuspensions == 0 &&
              spill.model.reclaimedIdleStateBytes != 0 && spill.events.completedCount == 3 &&
              spill.events.failedCount == 0,
          "a superseding prompt did not take the memory of the command between its passes");
}

// A lane that ended between its command's passes is no part of a start's projection, which would make the start Spill.
void testAnEndedLaneLeavesAStartResident() {
  Spilling spill(64, false, 3000, 0, {4}, test::commandShape(4 * model::ExecutionLimits::prefillTokenBudget, 6, true));
  std::vector<std::pair<uint64_t, uint32_t>> prefills;
  spill.model.commandTimes = [&](const BatchPlan &plan, std::span<const ModelBatchItem>) {
    if (plan.kind == WorkKind::Prefill)
      prefills.emplace_back(plan.items.front().requestId, plan.pass);
    return test::CommandTimes{};
  };
  spill.model.time(test::passingTarget());
  spill.engine.submit(Spilling::prompt(1, 1, 20, 1));
  spill.engine.submit(Spilling::prompt(2, 2, 2, 1));
  spill.runUntil([&] { return !prefills.empty() && !spill.engine.commandInFlight(); },
                 "the prompts did not run a pass of their command");
  require(spill.engine.snapshot().spill.spill == 0 && prefills.back() == std::pair{2UL, 0U},
          "the prompts did not share a command");
  spill.engine.cancel(1, 0.0);
  spill.engine.submit(Spilling::prompt(3, 3, 6, 1));
  spill.runUntilIdle();
  require(spill.engine.snapshot().spill.spill == 0 && spill.events.failedCount == 0 &&
              spill.events.completedCount == 3,
          "a start counted a lane that had ended between its command's passes");
}

// Short turns that arrive during a long streamed prompt's first group finish together at the next command, and the long
// lane keeps its groups.
void testShortTurnsBetweenStreamedGroups() {
  constexpr uint32_t group = 4 * model::ExecutionLimits::prefillTokenBudget;
  const auto &profile = test::kM6FlashNextQ2;
  test::EngineHarness harness({.pages = 2048,
                               .engine = {.maxContext = 131072},
                               .timing = &profile,
                               .shape = test::commandShape(group, profile.layers, true)});
  harness.model.firstTokens = true;
  auto submit = [&](uint64_t id, uint32_t rows) {
    auto prompt = harness.request(id, std::vector<uint32_t>(rows, id));
    prompt.deadlineMilliseconds = 120'000;
    harness.engine.submit(std::move(prompt));
  };
  submit(1, 3 * group - 512);
  harness.runUntil([&] { return !harness.commands().empty(); }, "no first group");
  submit(2, 64);
  submit(3, 300);
  submit(4, 24);
  harness.runUntilIdle();
  const auto &events = harness.events;
  require(events.completedCount == 4 && harness.model.prefillRows == 3 * group - 512 + 64 + 300 + 24,
          "the mixed prompts did not finish with each row run once");
  const auto &times = events.tokenTimes;
  require(times.at(4).front() == times.at(2).front() && times.at(2).front() == times.at(3).front() &&
              times.at(3).front() < times.at(1).front(),
          "the turns did not answer together before the long prompt");
  std::vector<std::vector<uint32_t>> groups;
  for (const auto &command : harness.commands())
    if (command.kind == WorkKind::Prefill && !command.pass)
      groups.push_back(command.rows);
  require(groups == std::vector<std::vector<uint32_t>>{{group}, {24, 64, 300}, {group}, {group - 512}},
          "a group of the long prompt delayed the short turns or was split");
}

// A lane joins a command with the rows that spare it a command of its own, never to fill the leader's chunk.
void testALaneJoinsWithTheRowsThatSpareItACommand() {
  test::TestKvStorage storage(512, 4096, 4);
  KvPool pool(storage, 0);
  engine::Cache cache(pool, nullptr, nullptr);
  Executor model;
  // Each prefill command's rows, by lane in submission order.
  std::vector<std::vector<uint32_t>> commands;
  model.commandTimes = [&](const BatchPlan &plan, std::span<const ModelBatchItem>) {
    if (plan.kind == WorkKind::Prefill) {
      std::vector<uint32_t> rows(2);
      for (const BatchItem &item : plan.items)
        rows.at(item.requestId - 1) = item.tokenCount;
      commands.push_back(std::move(rows));
    }
    return test::CommandTimes{};
  };
  Events events;
  engine::Engine engine(test::engineConfig({.maxContext = 102400}), cache, model, events);
  guardReleases(storage, engine);
  engine.submit(request(1, std::vector<uint32_t>(2060, 7)));
  engine.submit(request(2, std::vector<uint32_t>(30, 8)));
  runUntilIdle(engine);
  require(events.completedCount == 2 &&
              commands == std::vector<std::vector<uint32_t>>{{16, 30}, {2044, 0}},
          "a lane joined a command with more rows than spare it a command of its own");
}

// Two overdue long prompts lead together at most the long-prompt share of the prefill time and a command, the older
// first.
void testOverdueLongPromptsLeadTheEnginesShare() {
  constexpr double kShare = 0.2;
  test::EngineHarness harness(
      {.pages = 2048, .engine = {.scheduling = {.longPromptShare = kShare}}, .timing = &test::kDense27B});
  harness.model.firstTokens = true;
  const auto submit = [&](uint64_t id, uint32_t tokens) {
    EngineRequest value = harness.request(id, std::vector<uint32_t>(tokens, static_cast<uint32_t>(id)));
    value.deadlineMilliseconds = 3'600'000.0;
    harness.engine.submit(std::move(value));
  };
  submit(1, 3 * model::ExecutionLimits::prefillTokenBudget);
  submit(2, 3 * model::ExecutionLimits::prefillTokenBudget);
  std::array<uint64_t, 2> clients{100, 200};
  for (const uint64_t id : clients)
    submit(id, 1500);
  const auto answered = [&](uint64_t id) { return harness.events.tokenTimes.contains(id); };
  harness.runUntil(
      [&] {
        for (uint64_t &id : clients)
          if (answered(id))
            submit(++id, 1500);
        return answered(1) && answered(2);
      },
      "the long prompts did not answer");
  double prefill = 0.0, longest = 0.0, led = 0.0;
  for (const test::EngineHarness::Command &command : harness.commands())
    if (command.kind == WorkKind::Prefill) {
      prefill += command.wallMilliseconds;
      longest = std::max(longest, command.wallMilliseconds);
    }
  const SchedulerSnapshot scheduler = harness.engine.snapshot().scheduler;
  for (const SchedulerSnapshot::Units &units : scheduler.units)
    led += units.longPromptMilliseconds;
  require(led > 0.0 && led <= kShare * prefill + longest &&
              harness.events.tokenTimes.at(1).front() < harness.events.tokenTimes.at(2).front(),
          "the long prompts led " + std::to_string(led) + " ms of " + std::to_string(prefill) +
              " ms of prefill, or the younger answered first");
}

// A start that would take a lower priority's lane is passed over as one with a lane free for it is, so an overdue long
// prompt's unit ahead of it comes from the long-prompt share.
void testAnOverdueLongPromptTakesTheShareFromAPreemptingStart() {
  test::EngineHarness harness({.pages = 2048, .timing = &test::kDense27B});
  harness.model.firstTokens = true;
  harness.model.decodeFinishes = false;
  const auto submit = [&](uint64_t id, uint32_t tokens, RequestPriority priority, uint32_t output = 4096) {
    EngineRequest value = harness.request(id, std::vector<uint32_t>(tokens, static_cast<uint32_t>(id)));
    value.priority = priority;
    value.maxNewTokens = output;
    value.deadlineMilliseconds = 3'600'000.0;
    harness.engine.submit(std::move(value));
  };
  submit(1, 300, RequestPriority::Background);
  harness.runUntil([&] { return harness.events.outputs.contains(1); }, "the Background lane did not decode");
  submit(2, 3 * model::ExecutionLimits::prefillTokenBudget, RequestPriority::Normal);
  submit(3, 400, RequestPriority::Normal);
  // One at a time in the third lane, each answered by a token.
  for (const uint64_t id : {10u, 11u, 12u, 13u})
    submit(id, 6000, RequestPriority::Normal, 1);
  harness.runUntil([&] { return std::ranges::count(harness.events.startIds, 2u) != 0; },
                   "the long prompt did not start");
  const size_t before = harness.commands().size();
  submit(5, 300, RequestPriority::Normal);
  std::vector<test::EngineHarness::Command> prefills;
  harness.runUntil(
      [&] {
        prefills.clear();
        for (size_t index = before; index < harness.commands().size(); ++index)
          if (harness.commands()[index].kind == WorkKind::Prefill)
            prefills.push_back(harness.commands()[index]);
        return prefills.size() == 2;
      },
      "the start did not lead a prefill command");
  double led = 0.0;
  for (const SchedulerSnapshot::Units &units : harness.engine.snapshot().scheduler.units)
    led += units.longPromptMilliseconds;
  require(prefills[0].lanes == std::vector<uint64_t>{2} && std::abs(led - prefills[0].wallMilliseconds) < 1e-6 &&
              prefills[1].lanes.front() == 5 && harness.engine.snapshot().prioritySuspensions == 1 &&
              !harness.model.requests.at(1).resident,
          "the long prompt's unit ahead of the preempting start took " + std::to_string(led) + " ms of its " +
              std::to_string(prefills[0].wallMilliseconds) + " from the long-prompt share, or request " +
              std::to_string(prefills[1].lanes.front()) + " led the next prefill command, or the Background " +
              "lane was not suspended for the start");
}

// At one lane prompts start in arrival order: a long prompt takes nothing from the long-prompt share beside the starts
// that wait for its lane.
void testOneLaneStartsPromptsInArrivalOrder() {
  test::EngineHarness harness(
      {.pages = 2048, .timing = &test::kDense27B, .shape = [](test::Executor &model) {
         model.lanes = model.maximumLanes = 1;
       }});
  harness.model.firstTokens = true;
  const auto submit = [&](uint64_t id, uint32_t tokens) {
    EngineRequest value = harness.request(id, std::vector<uint32_t>(tokens, static_cast<uint32_t>(id)));
    value.deadlineMilliseconds = 3'600'000.0;
    harness.engine.submit(std::move(value));
  };
  constexpr uint32_t kChunk = model::ExecutionLimits::prefillTokenBudget;
  submit(1, 4 * kChunk + 100);
  harness.runUntil([&] { return !harness.events.startIds.empty(); }, "the first prompt did not start");
  submit(2, 2 * kChunk + 100);
  submit(3, 300);
  submit(4, 3 * kChunk);
  submit(5, 300);
  harness.runUntil([&] { return harness.events.tokenTimes.contains(5); }, "the waiting prompts did not answer");
  require(harness.events.startIds == std::vector<uint64_t>{1, 2, 3, 4, 5},
          "at one lane the prompts did not start in arrival order");
  double led = 0.0;
  for (const SchedulerSnapshot::Units &units : harness.engine.snapshot().scheduler.units)
    led += units.longPromptMilliseconds;
  require(led == 0.0, "at one lane the long prompts took " + std::to_string(led) + " ms from the long-prompt share");
}

// A prefill command of each lane's rows as the model ran it.
using RanRows = std::vector<std::vector<std::pair<uint64_t, uint32_t>>>;

void recordPrefills(Executor &model, RanRows &commands) {
  model.commandTimes = [out = &commands](const BatchPlan &plan, std::span<const ModelBatchItem> items) {
    if (plan.kind == WorkKind::Prefill && !plan.pass) {
      std::vector<std::pair<uint64_t, uint32_t>> rows;
      for (size_t index = 0; index < plan.items.size(); ++index) {
        require(items[index].requestId == plan.items[index].requestId &&
                    items[index].tokenCount == plan.items[index].tokenCount,
                "a command reached the model other than as planned");
        rows.emplace_back(plan.items[index].requestId, plan.items[index].tokenCount);
      }
      out->push_back(std::move(rows));
    }
    return test::CommandTimes{};
  };
}

void testOptionalGrowthKeepsRecoveryThroughCancellation() {
  test::EngineHarness h({.pages = 2048,
                         .extentPages = 256,
                         .memory = test::FakeMemory::Config{},
                         .timing = &test::kM635B,
                         .shape = test::commandShape(8192, 1, true)});
  auto submit = [&](uint64_t id, uint32_t rows, uint32_t token) {
    auto r = h.request(id, std::vector<uint32_t>(rows, token));
    r.deadlineMilliseconds = 1e9;
    h.engine.submit(std::move(r));
  };
  submit(1, 2017, 7);
  h.runUntilIdle();
  const auto start = h.commands().size();
  // Budget two extents and three snapshots. A different warm prefix
  // forces reclaim when the second command asks for its optional tail.
  h.model.reservationObserver = [&] {
    if (h.memory->held("limit"))
      return;
    const auto need = 512 * 4096 - h.storage.allocatedBytes() + 3 * 64 + 32;
    h.memory->hold("limit", h.governor->snapshot().headroomBytes - need);
  };
  submit(2, 15968, 1);
  h.runUntil([&] { return h.commands().size() == start + 2 && h.engine.commandInFlight(); },
             "the second command did not launch");
  require(h.commands().back().rows.front() == 7776, "the second command was cut");
  h.engine.cancel(2, h.now());
  h.runUntilIdle();
  h.model.reservationObserver = nullptr;
  h.memory->release("limit", h.memory->held("limit"));
  submit(3, 15968, 1);
  h.runUntilIdle();
  require(h.events.starts.back() == 8192 && h.events.failedCount == 0,
          "optional growth evicted the last recoverable checkpoint before cancellation");
}

// A capture refused at a boundary inside a lane's command cuts the command there, and the next goes on from it.
void testACaptureCutReplansWithARowCap() {
  test::TestKvStorage storage(512, 4096, 4);
  KvPool pool(storage, 0);
  engine::Cache cache(pool, nullptr, nullptr);
  Executor model;
  test::commandShape(4 * model::ExecutionLimits::prefillTokenBudget, 1, true)(model);
  RanRows commands;
  recordPrefills(model, commands);
  model.denyReservationAt = engine::kPrefillCheckpointTokens;
  Events events;
  engine::Engine engine(test::engineConfig({.maxContext = 102400}), cache, model, events);
  guardReleases(storage, engine);
  model.time(test::passingTarget());
  engine.submit(request(1, std::vector<uint32_t>(7000, 7)));
  runUntilIdle(engine);
  const EngineSnapshot counts = engine.snapshot();
  require(events.completedCount == 1 && !commands.empty() &&
              commands.front() == std::vector<std::pair<uint64_t, uint32_t>>{{1, engine::kPrefillCheckpointTokens}},
          "the command did not end at the boundary whose capture was refused");
  require(counts.captureCuts == 1 && counts.replans >= 1,
          "the capture cut was not planned again with the lane's rows capped");
  require(commands.size() >= 2 && commands[1].front() == std::pair<uint64_t, uint32_t>{1, 7000 - 4096},
          "the next command did not go on from the boundary");
}

// A capture cut's row cap holds for its tick only: the next tick plans the lane's command uncut and admits no prompt
// that command cannot hold.
void testARowCapEndsWithItsTick() {
  test::TestKvStorage storage(2048, 4096, 4);
  KvPool pool(storage, 0);
  engine::Cache cache(pool, nullptr, nullptr);
  Executor model;
  test::commandShape(4 * model::ExecutionLimits::prefillTokenBudget, 1, true)(model);
  RanRows commands;
  recordPrefills(model, commands);
  model.denyReservationAt = engine::kPrefillCheckpointTokens;
  Events events;
  engine::Engine engine(test::engineConfig({.maxContext = 102400}), cache, model, events);
  guardReleases(storage, engine);
  model.time(test::kM6FlashNextQ2);
  engine.submit(request(1, std::vector<uint32_t>(18'096, 7)));
  double now = 1;
  static_cast<void>(engine.tick(now++));
  require(commands == RanRows{{{1, engine::kPrefillCheckpointTokens}}} && engine.snapshot().captureCuts == 1,
          "the prompt's first group did not end at the boundary whose capture was refused");
  engine.submit(request(2, std::vector<uint32_t>(24'600, 8)));
  tickUntil(engine, now, [&] { return commands.size() == 2; }, "the prompt's next command did not run");
  require(commands[1] == std::vector<std::pair<uint64_t, uint32_t>>{{1, 8192}} &&
              events.startIds == std::vector<uint64_t>{1},
          "admission started a prompt the next command did not serve, planned beside the cut command's rows");
  tickUntil(engine, now, [&] { return idle(engine); }, "the prompts did not end");
  require(events.completedCount == 2 && events.failedCount == 0, "the prompts did not complete");
}

// A lane refused its KV leaves the plan, the others keeping what they were granted, and runs once memory frees.
void testAPartialAdmissionReplansWithoutTheDeniedLane() {
  test::TestKvStorage storage(512, 4096, 4);
  storage.budgetPages = 52;
  KvPool pool(storage, 0);
  engine::Cache cache(pool, nullptr, nullptr);
  Executor model;
  RanRows commands;
  recordPrefills(model, commands);
  Events events;
  engine::Engine engine(test::engineConfig({.maxContext = 102400}), cache, model, events);
  guardReleases(storage, engine);
  engine.submit(request(1, std::vector<uint32_t>(300, 7)));
  engine.submit(request(2, std::vector<uint32_t>(1500, 8)));
  static_cast<void>(engine.tick(1));
  require(commands.size() == 1 && commands.front() == std::vector<std::pair<uint64_t, uint32_t>>{{1, 300}} &&
              engine.snapshot().replans >= 1,
          "the plan was not made again without the lane refused its KV");
  runUntilIdle(engine);
  require(events.completedCount == 2 && events.failedCount == 0 && model.prefillChunks.at(1) == 1 &&
              model.prefillRows == 1800,
          "the lanes did not each run their rows once");
}

// A tick plans again at most once a lane for refusals, once a lane per boundary its command may cross and once for a
// command between its passes it takes.
void testReplansPerTickAreBounded() {
  constexpr uint32_t groupRows = 4 * model::ExecutionLimits::prefillTokenBudget;
  constexpr std::array<uint32_t, 4> prompts{300, 7000, 9500, 13'000};
  constexpr uint64_t most = prompts.size() * (1 + groupRows / engine::kPrefillCheckpointTokens + 1) + 1;
  uint64_t replanned = 0;
  for (uint32_t seed = 1; seed <= 20; ++seed) {
    std::mt19937 random(seed);
    test::TestKvStorage storage(2048, 4096, 4);
    KvPool pool(storage, 0);
    engine::Cache cache(pool, nullptr, nullptr);
    Executor model;
    test::commandShape(groupRows, 1, true)(model);
    model.reservationRoom = [&] { return random() % 3 != 0; };
    Events events;
    engine::Engine engine(test::engineConfig({.maxContext = 102400}), cache, model, events);
    guardReleases(storage, engine);
    model.time(test::passingTarget());
    for (uint64_t id = 1; id <= prompts.size(); ++id)
      engine.submit(request(id, std::vector<uint32_t>(prompts[id - 1], static_cast<uint32_t>(id))));
    double now = 1;
    for (uint32_t step = 0; step < 2000 && !idle(engine); ++step) {
      const uint64_t before = engine.snapshot().replans;
      static_cast<void>(engine.tick(now++));
      const uint64_t replans = engine.snapshot().replans - before;
      replanned += replans;
      require(replans <= most, "seed " + std::to_string(seed) + ": a tick planned again " +
                                   std::to_string(replans) + " times");
    }
    require(idle(engine) && events.completedCount == prompts.size(),
            "seed " + std::to_string(seed) + ": the prompts did not end");
  }
  require(replanned > 0, "no refusal sent a plan back");
}

// The rows a request has left to prefill: none once its prompt ended.
uint32_t rowsLeft(const engine::Engine &engine, uint64_t id) {
  const EngineSnapshot counts = engine.snapshot();
  const auto found = std::ranges::find(counts.activeRequests, id, &ActiveRequestSnapshot::id);
  return found != counts.activeRequests.end() && found->phase == Phase::Prefill
             ? found->promptTokens - found->promptProcessed
             : 0;
}

// With every lane resident, a higher-priority start suspends a lower lane only once it leads or ends in the next
// command, in ordinary admission and in recovery.
void testAPreemptingStartWaitsUntilItLeads() {
  constexpr uint32_t chunk = model::ExecutionLimits::prefillTokenBudget;
  // The Normal decoders resident, the second prompt's tokens, whether it is submitted once the first ran a command, the
  // lanes suspended before the first's last, and whether the second leads as it arrives.
  for (const auto &[normals, second, afterCommand, suspended, leads] :
       {std::tuple{3u, 3 * chunk + 400, false, 0u, false},
        {4u, 3 * chunk + 400, false, 1u, false},
        {4u, 2 * chunk + 4, true, 2u, true}}) {
    test::TestKvStorage storage(1024, 4096, 4);
    KvPool pool(storage, 0);
    engine::Cache cache(pool, nullptr, nullptr);
    Executor executor;
    executor.decodeFinishes = false;
    Events events;
    engine::Engine engine(test::engineConfig({.maxContext = 102400}), cache, executor, events);
    guardReleases(storage, engine);
    const auto submit = [&](uint64_t id, uint32_t tokens, RequestPriority priority, uint32_t output) {
      EngineRequest value = request(id, std::vector<uint32_t>(tokens, static_cast<uint32_t>(id)));
      value.priority = priority;
      value.maxNewTokens = output;
      value.deadlineMilliseconds = 1e9;
      engine.submit(std::move(value));
    };
    double now = 1;
    for (uint64_t id = 1; id <= normals; ++id)
      submit(id, 300, RequestPriority::Normal, 100'000);
    tickUntil(engine, now, [&] { return engine.snapshot().scheduler.decoding == normals; },
              "the Normal requests did not decode");
    submit(5, 3 * chunk + 100, RequestPriority::Foreground, 1);
    tickUntil(engine, now, [&] { return std::ranges::count(events.startIds, 5u) == 1; },
              "the first Foreground prompt did not start");
    if (afterCommand)
      tickUntil(engine, now, [&] { return rowsLeft(engine, 5) == 2 * chunk + 100; },
                "the first Foreground prompt did not run a command");
    const uint32_t firstLeft = rowsLeft(engine, 5);
    submit(6, second, RequestPriority::Foreground, 1);
    std::string early;
    tickUntil(
        engine, now,
        [&] {
          const EngineSnapshot counts = engine.snapshot();
          const bool started = std::ranges::count(events.startIds, 6u) != 0;
          if (early.empty() &&
              ((rowsLeft(engine, 5) > chunk && ((started && !leads) || counts.prioritySuspensions > suspended)) ||
               (!started && counts.resourceResumptions)))
            early = std::to_string(counts.prioritySuspensions) + " lanes suspended, " +
                    std::to_string(counts.resourceResumptions) + " resumed, the second " +
                    (started ? "started" : "not started");
          return started;
        },
        "the second Foreground prompt did not start");
    require(early.empty(), "before the first Foreground prompt's last command, of " + std::to_string(second) +
                               " tokens beside " + std::to_string(normals) + " Normal lanes: " + early);
    require(!leads || (rowsLeft(engine, 5) == firstLeft && engine.snapshot().prioritySuspensions == suspended),
            "a second Foreground prompt that leads did not start with the lane it took: the first had " +
                std::to_string(rowsLeft(engine, 5)) + " of its " + std::to_string(firstLeft) + " rows left");
  }
}

// Foreground prompts that arrive together are judged together, in ordinary admission and in recovery: the longer
// suspends no lane until the shorter's last command.
void testPreemptingStartsAreJudgedTogether() {
  test::TestKvStorage storage(1024, 4096, 4);
  KvPool pool(storage, 0);
  engine::Cache cache(pool, nullptr, nullptr);
  Executor executor;
  executor.decodeFinishes = false;
  Events events;
  engine::Engine engine(test::engineConfig({.maxContext = 102400}), cache, executor, events);
  guardReleases(storage, engine);
  const auto submit = [&](uint64_t id, uint32_t tokens, RequestPriority priority, uint32_t output) {
    EngineRequest value = request(id, std::vector<uint32_t>(tokens, static_cast<uint32_t>(id)));
    value.priority = priority;
    value.maxNewTokens = output;
    value.deadlineMilliseconds = 1e9;
    engine.submit(std::move(value));
  };
  double now = 1;
  for (uint64_t id = 1; id <= 4; ++id)
    submit(id, 300, RequestPriority::Normal, 100'000);
  tickUntil(engine, now, [&] { return engine.snapshot().scheduler.decoding == 4; },
            "the Normal requests did not decode");
  constexpr uint32_t chunk = model::ExecutionLimits::prefillTokenBudget;
  submit(5, 4 * chunk + 400, RequestPriority::Foreground, 1);
  submit(6, 2 * chunk + 100, RequestPriority::Foreground, 1);
  std::string early;
  tickUntil(
      engine, now,
      [&] {
        const EngineSnapshot counts = engine.snapshot();
        const bool started = std::ranges::count(events.startIds, 5u) != 0;
        if (early.empty() && (std::ranges::count(events.startIds, 6u) == 0 || rowsLeft(engine, 6) > chunk) &&
            (started || counts.prioritySuspensions > 1))
          early = std::to_string(counts.prioritySuspensions) + " lanes suspended, the longer " +
                  (started ? "started" : "not started");
        return started;
      },
      "the longer Foreground prompt did not start");
  require(early.empty(), "before the shorter Foreground prompt's last command: " + early);
}

// Under --kv-spill always, two prompts tried together are judged as the Spill lanes they would start as.
void testSpillPromptsTriedTogetherPrefillApart() {
  Spilling spill(1024);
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
  spill.engine.submit(Spilling::prompt(1, 1, 15, 4));
  spill.engine.submit(Spilling::prompt(2, 2, 70, 4));
  spill.runUntilIdle();
  require(spill.events.completedCount == 2 && spill.events.failedCount == 0 &&
              std::ranges::none_of(prefills, [](const std::vector<uint64_t> &lanes) { return lanes.size() > 1; }),
          "two Spill prompts tried together prefilled together, the later one behind");
}

// An engine whose commands take the paced times below, at a GPU share of `percent` where given, serving one request
// and, once it decodes, a second beside it.
constexpr double kPacedPrefillMilliseconds = 40.0, kPacedDecodeMilliseconds = 10.0;
// Engine.cpp's kGpuSharePauseMilliseconds: the least pause.
constexpr double kPacedLeastPauseMilliseconds = 50.0;
struct PacedHarness final {
  explicit PacedHarness(std::optional<uint32_t> percent) {
    harness.model.decodeFinishes = false;
    harness.model.commandTimes = [](const BatchPlan &plan, std::span<const ModelBatchItem>) {
      return test::CommandTimes{.wallMilliseconds = plan.kind == WorkKind::Prefill ? kPacedPrefillMilliseconds
                                                                                    : kPacedDecodeMilliseconds};
    };
    if (percent)
      harness.engine.setGpuShare(*percent, harness.now());
    submit(1);
    harness.runUntil([&] { return harness.commands().size() >= 4; }, "the first request did not decode");
    submit(2);
    harness.runUntil([&] { return harness.commands().size() >= 16; }, "the requests did not decode together");
  }
  void submit(uint64_t id) {
    EngineRequest decoder = harness.request(id, std::vector<uint32_t>(40, uint32_t(id)));
    decoder.maxNewTokens = 4000;
    decoder.deadlineMilliseconds = 1e9;
    harness.engine.submit(std::move(decoder));
  }
  // The time between the end of command `index - 1` and the start of command `index`.
  [[nodiscard]] double gapBefore(size_t index) const {
    const auto &before = harness.commands()[index - 1];
    return harness.commands()[index].startMilliseconds - (before.startMilliseconds + before.wallMilliseconds);
  }
  // Runs until a command retired and the pause after it holds the next.
  void runUntilPaused() {
    harness.runUntil(
        [&] {
          const std::optional<double> wakeup = harness.engine.nextWakeupMilliseconds();
          return !harness.engine.commandInFlight() && wakeup && *wakeup > harness.now() && *wakeup < 1e8;
        },
        "no pause held a command back");
  }

  test::EngineHarness harness{{.pages = 1024, .timing = &test::kM6FlashNextQ2}};
};

// Below a whole share each command owes a pause of its own time times 100 / share - 1. The next command waits once they
// owe the least pause; pauses do not compound, and neither the cost samples nor the cycles hold one.
void testAGpuShareOwesEachCommandsOwnTime() {
  PacedHarness paced(50);
  const auto &commands = paced.harness.commands();
  require(std::ranges::any_of(commands, [](const auto &command) { return command.lanes.size() == 2; }) &&
              std::ranges::count_if(commands, [](const auto &command) { return command.kind == WorkKind::Prefill; }) ==
                  2,
          "the requests did not prefill apart and decode together");
  double busy = 0.0, paused = 0.0, owed = 0.0, busyToLastPause = 0.0;
  size_t pauses = 0;
  for (size_t index = 1; index < commands.size(); ++index) {
    busy += commands[index - 1].wallMilliseconds;
    owed += commands[index - 1].wallMilliseconds;
    const double gap = paced.gapBefore(index);
    if (owed < kPacedLeastPauseMilliseconds) {
      require(gap == 0.0, "command " + std::to_string(index) + " waited " + std::to_string(gap) +
                              " ms, its commands owing less than the least pause");
      continue;
    }
    require(std::abs(gap - owed) < 1e-9, "command " + std::to_string(index) + " waited " + std::to_string(gap) +
                                             " ms where the commands before it owed " + std::to_string(owed));
    paused += gap;
    owed = 0.0;
    busyToLastPause = busy;
    ++pauses;
  }
  require(pauses >= 4 && std::abs(busyToLastPause / (busyToLastPause + paused) - 0.5) < 1e-9,
          "the GPU did not work 50% of the time");
  require(std::abs(paced.harness.engine.snapshot().pausedMilliseconds - paused) < 1e-9 &&
              paced.harness.engine.snapshot().gpuSharePercent == 50,
          "the pauses' time or the share was reported otherwise");
  const std::vector<std::pair<WorkKind, double>> &cycles = paced.harness.events.cycles;
  for (size_t index = 0; index < cycles.size(); ++index)
    require(cycles[index].second == commands[index].wallMilliseconds,
            "the engine's time for command " + std::to_string(index) + " held its pause");
}

// A pause the loop ends late shortens the next one by its lateness, at most a whole least pause.
void testALatePauseLeavesItsLatenessAsCredit() {
  for (const double late : {7.0, 400.0}) {
    PacedHarness paced(50);
    test::EngineHarness &harness = paced.harness;
    paced.runUntilPaused();
    harness.advanceTo(*harness.engine.nextWakeupMilliseconds() + late);
    const size_t resumed = harness.commands().size();
    paced.runUntilPaused();
    const auto &commands = harness.commands();
    double owed = 0.0;
    for (size_t index = resumed; index < commands.size(); ++index)
      owed += commands[index].wallMilliseconds;
    const double credit = std::min(late, kPacedLeastPauseMilliseconds);
    require(std::abs(*harness.engine.nextWakeupMilliseconds() - harness.now() - (owed - credit)) < 1e-9,
            "a pause " + std::to_string(late) + " ms late was not followed by one " + std::to_string(credit) +
                " ms shorter");
  }
}

// An engine with nothing to do pays what its commands owed as it idles, and idleness earns no credit. Before that it
// reads what its model has left to.
void testAnIdleEnginePaysWhatItsCommandsOwed() {
  test::EngineHarness harness{{.pages = 1024, .timing = &test::kM6FlashNextQ2}};
  harness.model.idleReads = 2;
  require(harness.engine.tick(0.0) && harness.engine.tick(0.0) && !harness.engine.tick(0.0),
          "an idle engine left its model's reads");
  harness.model.commandTimes = [](const BatchPlan &, std::span<const ModelBatchItem>) {
    return test::CommandTimes{.wallMilliseconds = kPacedPrefillMilliseconds};
  };
  harness.engine.setGpuShare(75, harness.now());
  const auto &commands = harness.commands();
  // Serves request `id`, ticks once with nothing to do, as the native loop does, and returns its first command's index.
  const auto serve = [&](uint64_t id) {
    const size_t first = commands.size();
    harness.engine.submit(harness.request(id, std::vector<uint32_t>(40, uint32_t(id))));
    harness.runUntil(
        [&] { return harness.events.completedCount == id && !harness.engine.commandInFlight(); },
        "the request did not complete");
    require(!harness.tick(), "an engine with nothing to do made progress");
    double owed = 0.0;
    for (size_t index = first; index < commands.size(); ++index)
      owed += commands[index].wallMilliseconds / 3.0;
    require(owed < kPacedLeastPauseMilliseconds && commands.size() > first,
            "a one-token request's commands owed a whole pause");
    return first;
  };
  const auto retiredBefore = [&](size_t index) {
    return commands[index - 1].startMilliseconds + commands[index - 1].wallMilliseconds;
  };
  const auto owedBefore = [&](size_t from, size_t to) {
    double owed = 0.0;
    for (size_t index = from; index < to; ++index)
      owed += commands[index].wallMilliseconds / 3.0;
    return owed;
  };
  const size_t first = serve(1);
  const size_t second = serve(2);
  require(std::abs(commands[second].startMilliseconds - (retiredBefore(second) + owedBefore(first, second))) < 1e-9,
          "a request that came as the engine idled did not wait for what its commands owed");
  harness.advanceTo(harness.now() + 500.0);
  const double later = harness.now();
  const size_t third = serve(3);
  require(commands[third].startMilliseconds == later, "a request that came after the debt was paid waited");
  const std::optional<double> wakeup = harness.engine.nextWakeupMilliseconds();
  require(wakeup && std::abs(*wakeup - harness.now() - owedBefore(third, commands.size())) < 1e-9,
          "idleness left credit: the pause after the third request was not all its commands owed");
}

// At a whole share, as before any is set, nothing waits: each command starts
// as the one before it ends, and no pause is counted.
void testAWholeGpuShareNeverWaits() {
  for (const std::optional<uint32_t> percent : {std::optional<uint32_t>(), std::optional<uint32_t>(100)}) {
    PacedHarness paced(percent);
    for (size_t index = 1; index < paced.harness.commands().size(); ++index)
      require(paced.gapBefore(index) == 0.0, "a command waited at a whole share");
    require(paced.harness.engine.snapshot().pausedMilliseconds == 0.0 &&
                paced.harness.engine.snapshot().gpuSharePercent == 100,
            "a pause was counted at a whole share");
  }
}

// A change of the share ends the pause in effect and counts the time it held; the same share again changes nothing. A
// share outside 50 to 100 percent is refused.
void testAGpuShareChangeEndsThePause() {
  PacedHarness paced(50);
  test::EngineHarness &harness = paced.harness;
  paced.runUntilPaused();
  const size_t retired = harness.commands().size();
  const double until = *harness.engine.nextWakeupMilliseconds();
  harness.engine.setGpuShare(50, harness.now());
  require(harness.engine.nextWakeupMilliseconds() == until && !harness.tick() && harness.commands().size() == retired,
          "the share in effect set again ended its pause");
  const double paused = harness.engine.snapshot().pausedMilliseconds;
  harness.advanceTo(harness.now() + 3.0);
  harness.engine.setGpuShare(100, harness.now());
  require(harness.engine.snapshot().pausedMilliseconds == paused + 3.0,
          "the pause a change ended was not counted until the change");
  require(harness.tick() && harness.commands().size() == retired + 1 &&
              harness.commands().back().startMilliseconds == harness.now(),
          "the next command waited out the pause a share before the change set");
  for (const uint32_t percent : {49U, 10U, 101U, 0U})
    test::rejects([&] { harness.engine.setGpuShare(percent, harness.now()); },
                  "the GPU share must be from 50 to 100 percent", "a GPU share outside 50 to 100 percent was taken");
}

// The draft's proposal weights, in four images, and the prefill split's buffers, as an engine that holds one of them at
// a time sees them (EngineConfig::turns).
struct TurnParts final {
  static constexpr uint32_t kImages = 4;
  uint32_t images = kImages, refusals = 0;
  // Until when the Neural Engine still runs what the split gave up on.
  double busyUntil = 0.0;
  bool lent = false, split = false;
  std::function<double()> now;
  [[nodiscard]] MemoryTurnsConfig config() {
    MemoryTurnsConfig turns;
    turns.lendProposals = [this] {
      lent = true;
      images = 0;
    };
    turns.restoreProposals = [this](const metal::AllocationAdmission &) {
      require(!split, "a proposal weight was written while the split has its memory");
      if (refusals) {
        --refusals;
        throw metal::MetalAllocationError("refused", metal::AllocationFailure::EngineBudget);
      }
      if (images < kImages) {
        ++images;
        return false;
      }
      lent = false;
      return true;
    };
    turns.proposalsLent = [this] { return lent; };
    // Without ready-made copies, as where the disk has no room for them.
    turns.readsBeside = [] { return false; };
    turns.proposalsReading = [] { return false; };
    turns.parkSplit = [this] {
      if (now() < busyUntil) return false;
      split = false;
      return true;
    };
    turns.unparkSplit = [this] {
      require(!images, "the split took memory the proposals still had");
      return split = true;
    };
    turns.splitParked = [this] { return !split; };
    turns.splitServes = [] { return true; };
    turns.admit = [](uint64_t, const std::function<void()> &allocate) -> metal::AllocationResult {
      allocate();
      return {};
    };
    turns.leastTokens = 600;
    return turns;
  }
};

// A request of `tokens` equal tokens for `reply` more, without a deadline the fakes' time would reach.
EngineRequest turnRequest(uint64_t id, uint32_t tokens, uint32_t reply) {
  EngineRequest result = request(id, std::vector<uint32_t>(tokens, uint32_t(id) + 6));
  result.maxNewTokens = reply;
  result.deadlineMilliseconds = 1e9;
  return result;
}

// Runs `harness` until it is idle and its loop would sleep, and requires of each command what it takes in memory: a
// decode every proposal weight, a prefill the split's buffers where `split` says so of its first lane.
void runTurns(test::EngineHarness &harness, const TurnParts &parts, const std::function<bool(uint64_t)> &split) {
  size_t seen = harness.commands().size();
  for (uint32_t step = 0; step < 4000; ++step) {
    const bool progressed = harness.tick();
    for (; seen < harness.commands().size(); ++seen) {
      const test::EngineHarness::Command &command = harness.commands()[seen];
      if (command.kind == WorkKind::Decode)
        require(!parts.lent && parts.images == TurnParts::kImages, "a decode ran without the draft's proposal weights");
      else
        require(parts.split == split(command.lanes.front()), "a prompt's chunk ran in the other turn");
    }
    if (progressed) continue;
    if (idle(harness.engine) && !parts.lent) return;
    harness.sleep();
  }
  require(false, "the engine did not become idle with the draft's weights in memory");
}

void testTurnsInMemoryFollowTheLanes() {
  TurnParts parts;
  test::HarnessOptions options{.pages = 1024, .timing = &test::kDense27B};
  options.engine.turns = parts.config();
  options.turnState = [&parts] { return uint64_t{parts.images} << 2 | uint64_t{parts.lent} << 1 | uint64_t{parts.split}; };
  test::EngineHarness harness(std::move(options));
  harness.model.decodeFinishes = false;  // a reply runs to its limit
  parts.now = [&harness] { return harness.now(); };
  // A long prompt's chunks run with the split, and its reply's decodes, once every weight is back, without.
  harness.engine.submit(turnRequest(1, 3000, 6));
  runTurns(harness, parts, [](uint64_t) { return true; });
  require(harness.events.completedCount == 1 && harness.engine.memoryTurns() == 2 && !parts.lent,
          "a long prompt and its reply did not take a turn each");
  // A short prompt changes nothing.
  harness.engine.submit(turnRequest(2, 300, 3));
  runTurns(harness, parts, [](uint64_t) { return false; });
  require(harness.engine.memoryTurns() == 2, "a short prompt changed the turn");
  // A long prompt beside a lane that decodes runs without the split until that lane ends.
  harness.engine.submit(turnRequest(3, 300, 40));
  harness.runUntil([&] { return harness.events.tokenTimes[3].size() > 2; }, "the first lane did not decode");
  harness.engine.submit(turnRequest(4, 1200, 1));
  const uint64_t before = harness.engine.memoryTurns();
  harness.runUntil([&] { return harness.events.completedCount == 3; }, "neither lane beside the other ended");
  require(harness.engine.memoryTurns() == before, "the turn changed beside a decoding lane");
  runTurns(harness, parts, [&](uint64_t) { return parts.split; });
  // A prompt whose request ends with its first token leaves the proposals back.
  harness.engine.submit(turnRequest(5, 2000, 1));
  runTurns(harness, parts, [](uint64_t) { return true; });
  require(!parts.lent && parts.images == TurnParts::kImages && !parts.split, "an idle engine kept the split's turn");
  // So does one cancelled before its last chunk, which no decode follows.
  harness.engine.submit(turnRequest(6, 6000, 4));
  const size_t commands = harness.commands().size();
  harness.runUntil([&] { return harness.commands().size() > commands; }, "a long prompt did not start");
  require(parts.split, "a long prompt's first chunk ran without the split");
  harness.engine.cancel(6, 0.0);
  runTurns(harness, parts, [](uint64_t) { return true; });
  require(!parts.lent && parts.images == TurnParts::kImages && !parts.split, "a cancelled prompt kept the split's turn");
  // What counts is what a prompt has left past the cache: here the first request's, and some hundred tokens more.
  const uint64_t cached = harness.engine.memoryTurns();
  EngineRequest again = turnRequest(7, 3200, 3);
  std::ranges::fill(again.prompt, uint32_t{1 + 6});
  harness.engine.submit(std::move(again));
  runTurns(harness, parts, [](uint64_t) { return false; });
  require(harness.engine.memoryTurns() == cached, "a prompt mostly in the cache changed the turn");
}

// A prompt is worth a turn by all its rows, wherever its replay point lies: one command reads them, the point's state
// captured inside it. The point is the last page's start before the prompt's last token, up to 32 rows before the end.
void testATurnCountsEveryRowOfAPrompt() {
  TurnParts parts;
  test::HarnessOptions options{.pages = 1024, .timing = &test::kDense27B};
  options.engine.turns = parts.config();
  options.turnState = [&parts] { return uint64_t{parts.images} << 2 | uint64_t{parts.lent} << 1 | uint64_t{parts.split}; };
  test::EngineHarness harness(std::move(options));
  harness.model.decodeFinishes = false;  // a reply runs to its limit
  parts.now = [&harness] { return harness.now(); };
  uint64_t id = 0;
  for (const uint32_t tokens : {598U, 599U, 600U, 601U, 608U, 609U, 631U, 640U, 641U}) {
    const size_t before = harness.commands().size();
    harness.engine.submit(turnRequest(++id, tokens, 3));
    runTurns(harness, parts, [&](uint64_t) { return tokens >= 600; });
    const auto prefills = std::ranges::count_if(harness.commands().begin() + before, harness.commands().end(),
                                                [](const auto &command) { return command.kind == WorkKind::Prefill; });
    require(prefills == 1, "a short prompt was read in more than one command");
  }
}

// The proposals refused memory: the decode waits, tried again at a time to come, and goes on once they are back; refused
// past the wait's limit, its request fails, and the next one runs.
void testADecodeWaitsForItsTurnInMemory() {
  TurnParts parts;
  test::HarnessOptions options{.pages = 1024, .timing = &test::kDense27B};
  options.engine.turns = parts.config();
  options.turnState = [&parts] { return uint64_t{parts.images} << 2 | uint64_t{parts.lent} << 1 | uint64_t{parts.split}; };
  options.engine.resourceWaitTimeoutMilliseconds = 400.0;
  test::EngineHarness harness(std::move(options));
  harness.model.decodeFinishes = false;  // a reply runs to its limit
  parts.now = [&harness] { return harness.now(); };
  parts.refusals = 5;
  harness.engine.submit(turnRequest(1, 2000, 4));
  runTurns(harness, parts, [](uint64_t) { return true; });
  require(!parts.refusals && harness.events.completedCount == 1 && !harness.events.failedCount,
          "a decode did not wait for the draft's weights");
  parts.refusals = 1'000'000;
  harness.engine.submit(turnRequest(2, 2000, 4));
  harness.runUntil([&] { return harness.events.failedCount == 1; }, "a decode waited past the limit", 2000);
  parts.refusals = 0;
  harness.engine.submit(turnRequest(3, 2000, 4));
  runTurns(harness, parts, [&](uint64_t) { return parts.split; });
  require(harness.events.completedCount == 2, "the engine did not go on after a refused turn");
}

// A cancelled prompt leaves no request, and its split the proposals' memory for a tick or more: weights are not released
// before the proposals are the weights' again, for the split's surfaces lie over the pages a release gives back.
void weightsAreNotReleasedWhileLent(bool atRequest) {
  struct Weights final : model::WeightMemory {
    const TurnParts &parts;
    bool gone = false;
    explicit Weights(const TurnParts &turns) : parts(turns) {}
    [[nodiscard]] bool released() const noexcept override { return gone; }
    void release() override {
      require(!parts.lent && !parts.split, "weights were released under the split");
      gone = true;
    }
    [[nodiscard]] bool restore(const metal::AllocationAdmission &) override { return !(gone = false); }
    [[nodiscard]] bool writing() const noexcept override { return false; }
    void setCompletionNotifier(std::function<void()>) override {}
  };
  TurnParts parts;
  Weights weights(parts);
  test::HarnessOptions options{.pages = 1024, .timing = &test::kDense27B};
  options.engine.turns = parts.config();
  options.turnState = [&parts] { return uint64_t{parts.images} << 2 | uint64_t{parts.lent} << 1 | uint64_t{parts.split}; };
  options.engine.weights = WeightResidencyConfig{
      .weights = &weights, .admit = [](uint64_t, const std::function<void()> &allocate) -> metal::AllocationResult {
        allocate();
        return {};
      },
      .idleReleaseMilliseconds = 1e-3};
  test::EngineHarness harness(std::move(options));
  parts.now = [&harness] { return harness.now(); };
  harness.engine.submit(turnRequest(1, 6000, 4));
  harness.runUntil([&] { return !harness.commands().empty(); }, "a long prompt did not start");
  harness.engine.cancel(1, 0.0);
  uint32_t refused = 0;
  for (uint32_t step = 0; step < 4000 && !weights.gone; ++step) {
    const bool lent = parts.lent, wasIdle = idle(harness.engine);
    const bool released = atRequest ? harness.engine.releaseWeights()
                                    : harness.engine.releaseIdleWeights(harness.now() + 1.0);
    require(!released || (!lent && wasIdle), "weights were released while lent");
    refused += wasIdle && lent;
    if (!released && !harness.tick()) harness.sleep();
  }
  require(weights.gone && refused, "the weights were not released once back, or never asked for while lent");
}

void testWeightsAreNotReleasedWhileLent() {
  for (const bool atRequest : {true, false}) weightsAreNotReleasedWhileLent(atRequest);
}

// A split that stopped with an evaluation outstanding keeps the proposals' memory until that ends, which its reply waits
// for; one that does not end in time fails the engine, for nothing may write there again.
void testAReplyWaitsForTheNeuralEngineToEnd() {
  TurnParts parts;
  test::HarnessOptions options{.pages = 1024, .timing = &test::kDense27B};
  options.engine.turns = parts.config();
  options.turnState = [&parts] { return uint64_t{parts.images} << 2 | uint64_t{parts.lent} << 1 | uint64_t{parts.split}; };
  test::EngineHarness harness(std::move(options));
  harness.model.decodeFinishes = false;  // a reply runs to its limit
  parts.now = [&harness] { return harness.now(); };
  parts.busyUntil = 6000.0;
  harness.engine.submit(turnRequest(1, 2000, 4));
  runTurns(harness, parts, [](uint64_t) { return true; });
  require(harness.events.completedCount == 1 && harness.now() >= parts.busyUntil, "a reply did not wait for the evaluation");
  parts.busyUntil = 1e12;
  harness.engine.submit(turnRequest(2, 2000, 4));
  const double start = harness.now();
  test::rejects([&] { runTurns(harness, parts, [](uint64_t) { return true; }); }, "did not end what it runs",
                "a reply waited for an evaluation without end");
  require(harness.now() - start < 40'000.0 && parts.split, "the wait's limit came late");
}

} // namespace

std::span<const test::TestCase> commandsTests() {
  static constexpr test::TestCase kTests[] = {
      {"testImagePromptsRunPrefillGroups", testImagePromptsRunPrefillGroups},
      {"testAPassCommandReleasesAnEndedLaneOnlyWhenGivenUp", testAPassCommandReleasesAnEndedLaneOnlyWhenGivenUp},
      {"testAPassCommandWhoseLanesAllEndedIsGivenUp", testAPassCommandWhoseLanesAllEndedIsGivenUp},
      {"testALaneEndingWithAPassInFlightWaitsForThePass", testALaneEndingWithAPassInFlightWaitsForThePass},
      {"testTheLastPassReleasesNoLane", testTheLastPassReleasesNoLane},
      {"testYieldingNoPassCommandDoesNothing", testYieldingNoPassCommandDoesNothing},
      {"testTicketAdvancesOnTheEngineWakes", testTicketAdvancesOnTheEngineWakes},
      {"testPrefillPassesInterleaveDecodeAndEndAtACancel", testPrefillPassesInterleaveDecodeAndEndAtACancel},
      {"testShortPromptsShareACommandInPasses", testShortPromptsShareACommandInPasses},
      {"testAPromptsTableReadsReachItsPlans", testAPromptsTableReadsReachItsPlans},
      {"testAHigherPriorityIsNotHeldBehindPasses", testAHigherPriorityIsNotHeldBehindPasses},
      {"testLanesCancelledBetweenPassesHoldNoArrivalBack", testLanesCancelledBetweenPassesHoldNoArrivalBack},
      {"testALaneSuspendedBetweenPassesAbandonsItsCommand", testALaneSuspendedBetweenPassesAbandonsItsCommand},
      {"testAStopBetweenPassesFinishesAsStop", testAStopBetweenPassesFinishesAsStop},
      {"testAStartThatTakesALaneRunsTheNextCommand", testAStartThatTakesALaneRunsTheNextCommand},
      {"testAHigherPriorityTakesWhatACommandBetweenPassesHolds",
       testAHigherPriorityTakesWhatACommandBetweenPassesHolds},
      {"testAHigherPriorityStartBesideACommandBetweenPassesIsAStart",
       testAHigherPriorityStartBesideACommandBetweenPassesIsAStart},
      {"testALaneThatExpiredBetweenPassesEndsOnce", testALaneThatExpiredBetweenPassesEndsOnce},
      {"testTheLaneThatYieldsIsChosenAfterTheLadder", testTheLaneThatYieldsIsChosenAfterTheLadder},
      {"testALaneThatEndedBetweenPassesIsNotSuspended", testALaneThatEndedBetweenPassesIsNotSuspended},
      {"testLaterPassesFollowEveryLanesMovedPages", testLaterPassesFollowEveryLanesMovedPages},
    {"testALonePromptsLongCommandsHoldTheirCaptures", testALonePromptsLongCommandsHoldTheirCaptures},
      {"testADeadlineEndsALaneOfACommandInPasses", testADeadlineEndsALaneOfACommandInPasses},
      {"testRecoveryAdmitsBetweenPasses", testRecoveryAdmitsBetweenPasses},
      {"testAResidentLaneHoldingSpilledBlocksRunsPrefillGroups",
       testAResidentLaneHoldingSpilledBlocksRunsPrefillGroups},
      {"testASpilledReadsRefusalFollowsTheRuleForLanesThatEnded",
       testASpilledReadsRefusalFollowsTheRuleForLanesThatEnded},
      {"testASupersedingPromptTakesACommandsMemoryBeforeSpilling",
       testASupersedingPromptTakesACommandsMemoryBeforeSpilling},
      {"testAnEndedLaneLeavesAStartResident", testAnEndedLaneLeavesAStartResident},
      {"testShortTurnsBetweenStreamedGroups", testShortTurnsBetweenStreamedGroups},
      {"testALaneJoinsWithTheRowsThatSpareItACommand", testALaneJoinsWithTheRowsThatSpareItACommand},
      {"testOverdueLongPromptsLeadTheEnginesShare", testOverdueLongPromptsLeadTheEnginesShare},
      {"testAnOverdueLongPromptTakesTheShareFromAPreemptingStart",
       testAnOverdueLongPromptTakesTheShareFromAPreemptingStart},
      {"testOneLaneStartsPromptsInArrivalOrder", testOneLaneStartsPromptsInArrivalOrder},
      {"testOptionalGrowthKeepsRecoveryThroughCancellation", testOptionalGrowthKeepsRecoveryThroughCancellation},
      {"testACaptureCutReplansWithARowCap", testACaptureCutReplansWithARowCap},
      {"testARowCapEndsWithItsTick", testARowCapEndsWithItsTick},
      {"testAPartialAdmissionReplansWithoutTheDeniedLane", testAPartialAdmissionReplansWithoutTheDeniedLane},
      {"testReplansPerTickAreBounded", testReplansPerTickAreBounded},
      {"testAPreemptingStartWaitsUntilItLeads", testAPreemptingStartWaitsUntilItLeads},
      {"testPreemptingStartsAreJudgedTogether", testPreemptingStartsAreJudgedTogether},
      {"testSpillPromptsTriedTogetherPrefillApart", testSpillPromptsTriedTogetherPrefillApart},
      {"testAGpuShareOwesEachCommandsOwnTime", testAGpuShareOwesEachCommandsOwnTime},
      {"testALatePauseLeavesItsLatenessAsCredit", testALatePauseLeavesItsLatenessAsCredit},
      {"testAnIdleEnginePaysWhatItsCommandsOwed", testAnIdleEnginePaysWhatItsCommandsOwed},
      {"testAWholeGpuShareNeverWaits", testAWholeGpuShareNeverWaits},
      {"testAGpuShareChangeEndsThePause", testAGpuShareChangeEndsThePause},
      {"testTurnsInMemoryFollowTheLanes", testTurnsInMemoryFollowTheLanes},
      {"testATurnCountsEveryRowOfAPrompt", testATurnCountsEveryRowOfAPrompt},
      {"testADecodeWaitsForItsTurnInMemory", testADecodeWaitsForItsTurnInMemory},
      {"testAReplyWaitsForTheNeuralEngineToEnd", testAReplyWaitsForTheNeuralEngineToEnd},
      {"testWeightsAreNotReleasedWhileLent", testWeightsAreNotReleasedWhileLent},
  };
  return kTests;
}
