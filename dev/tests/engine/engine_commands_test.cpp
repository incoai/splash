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
using namespace splash::test;

namespace {

constexpr std::string_view testArea = "commands";

// A command in three passes over lanes 1 and 2, those in `ended` ended; the scheduler counts what is given up.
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
    [[nodiscard]] model::CommandWork prefillWork(std::span<const model::PrefillLane>) const override { return {}; }
  } work;
  Scheduler scheduler{{}, {.commandRows = 2048, .layers = 3}, work};
  std::set<uint64_t> ended;
  PassCommand command{scheduler, [this](uint64_t id) { return ended.contains(id); }};
};

using Released = std::vector<uint64_t>;

// A lane that ends while another goes on stays in the command, through its passes, until the command is given up.
TEST(APassCommandReleasesAnEndedLaneOnlyWhenGivenUp) {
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
TEST(APassCommandWhoseLanesAllEndedIsGivenUp) {
  PassesOfTwo passes;
  passes.ended = {1};
  const Released first = passes.command.laneEnded(1, false);
  passes.ended = {1, 2};
  require(first.empty() && passes.command.laneEnded(2, false) == Released{1, 2} && !passes.command.active() &&
              passes.abandoned() == 1,
          "the command whose lanes all ended between its passes was not given up with them");
}

// A lane that ends while a pass of its command runs waits for that pass: its completion gives the command up.
TEST(ALaneEndingWithAPassInFlightWaitsForThePass) {
  PassesOfTwo passes;
  passes.ended = {1, 2};
  require(passes.command.laneEnded(2, true).empty() && passes.command.active() && passes.abandoned() == 0,
          "the command was given up while a pass of it was in flight");
  require(passes.command.passCompleted(passes.next()) == Released{1, 2} && !passes.command.active() &&
              passes.abandoned() == 1,
          "the pass's completion did not give up the command whose lanes all ended");
}

// The last pass ends the command and gives up nothing: the lanes that ended end with its results.
TEST(TheLastPassReleasesNoLane) {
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
TEST(YieldingNoPassCommandDoesNothing) {
  PassesOfTwo passes;
  static_cast<void>(passes.command.yield());
  require(passes.command.yield().empty() && passes.abandoned() == 1, "yielding no command gave something up");
}

// A prompt with images runs prefill groups as a text prompt does.
TEST(ImagePromptsRunPrefillGroups) {
  for (bool images : {false, true}) {
    test::BareEngine bare(512);
    auto &[storage, pool, cache, model, events, engine] = bare;
    model.groupRows = 4 * model::ExecutionLimits::prefillTokenBudget;
    model.streamedExperts = true;
    model.time(test::passingTarget());
    auto value = request(1, std::vector<uint32_t>(8193, 7));
    if (images) {
      value.images = {{4000, 16, 8, 8, 1, 1}};
      value.imagePixels.assign(value.images.front().pixelBytes(splash::ops::kImagePatchPixels), 1);
    }
    bare.serve(std::move(value));
    require(events.completedCount == 1 && model.prefillChunks.at(1) == 2,
            images ? "a prompt with an image did not run prefill groups" : "a text prompt did not run prefill groups");
  }
}

// A ticket's commands run on the engine's wakes (advance()), the second only once the first has completed.
TEST(TicketAdvancesOnTheEngineWakes) {
  test::BareEngine bare(64);
  auto &[storage, pool, cache, model, events, engine] = bare;
  model.stagePrefillUntil = std::make_shared<std::atomic<bool>>(false);
  engine.submit(request(1, std::vector<uint32_t>(100, 7)));
  double now = 1;
  for (uint32_t tick = 0; tick < 8; ++tick)
    static_cast<void>(engine.tick(now++));
  require(engine.commandInFlight() && events.completedCount == 0,
          "a prefill command of two ran its second before its first completed");
  *model.stagePrefillUntil = true;
  tickUntilIdle(engine, now);
  require(events.completedCount == 1 && events.failedCount == 0,
          "a prefill command of two did not complete its request");
}

// A prompt's image units run before its rows with a decoding lane's steps between them; a cancel among them ends the
// request at once.
TEST(ImageUnitsInterleaveDecodeAndEndAtACancel) {
  for (const bool cancel : {false, true}) {
    test::BareEngine bare(64, kDefaultLanes, {.scheduling = {.decodeShare = 0.5}});
    auto &[storage, pool, cache, model, events, engine] = bare;
    model.decodeFinishes = false;
    // Each command in order: the decoding lane's (d), an image unit (i) or the prompt's rows (p).
    std::string commands;
    model.commandTimes = [&](const BatchPlan &plan, std::span<const ModelBatchItem>) {
      commands += plan.kind == WorkKind::Decode ? 'd' : plan.images ? 'i' : 'p';
      return test::CommandTimes{.wallMilliseconds = plan.kind == WorkKind::Decode ? 150.0 : 250.0};
    };
    engine.submit(request(1, std::vector<uint32_t>(100, 3), {.output = 10'000}));
    double now = 1;
    tickUntil(engine, now, "the short request did not decode", [&] { return events.outputs.contains(1); });
    model.imageUnits[2] = 3;
    commands.clear();
    engine.submit(request(2, std::vector<uint32_t>(300, 7)));
    if (cancel) {
      tickUntil(engine, now, "the prompt's images did not run two units",
                [&] { return model.imageUnits[2] == 1 && !engine.commandInFlight(); });
      engine.cancel(2, 0.0);
      require(engine.snapshot().cancelled == 1 && !model.prefillChunks.contains(2),
              "a cancel between image units did not end the request at once");
    } else {
      tickUntil(engine, now, "the prompt with images did not end", [&] { return model.prefillChunks.contains(2); });
      const size_t first = commands.find('i');
      const std::string ran = commands.substr(first, commands.find('p') + 1 - first);
      require(ran == "idididp",
              "image units ran " + ran + ", not each followed by the decoding lane and then the rows");
      require(model.prefillRows == 100 + 300, "a prompt's rows ran other than once after its images");
    }
    engine.cancel(1, 0.0);
    if (!cancel) engine.cancel(2, 0.0);
    runUntilIdle(engine);
  }
}

// A request that ends during its image unit leaves before the next admission, so that one it held back starts without
// another event.
TEST(AStartFollowsARequestEndedDuringItsImageUnit) {
  const std::vector<uint32_t> prompt(300, 7);
  for (const RequestPriority priority : {RequestPriority::Foreground, RequestPriority::Background}) {
    test::EngineHarness h;
    h.model.imageUnits[1] = 3;
    h.engine.submit(h.request(1, prompt));
    h.runUntil("no image unit ran", [&] { return h.engine.commandInFlight(); });
    h.engine.cancel(1, h.now());
    EngineRequest second = h.request(2, prompt);
    second.priority = priority;
    h.engine.submit(std::move(second));
    h.runUntilIdle();
    require(h.events.outputs.contains(2), "a start stood behind a request that had ended");
  }
}

// A prompt that arrives while another one's image is encoded runs between two of its units, whether or not a lane
// decodes and its rows fit beside the other's; one with an image of its own, though shorter, waits for the image's last
// unit.
TEST(PromptsRunBetweenImageUnits) {
  for (const auto &[decodes, tokens] : {std::pair{false, 300}, {true, 300}, {false, 3'000}, {true, 3'000}}) {
    test::BareEngine bare(256, kDefaultLanes, {.scheduling = {.decodeShare = 0.5}});
    auto &[storage, pool, cache, model, events, engine] = bare;
    model.decodeFinishes = false;
    // Each prefill unit in order: an image unit (i), or the first of the lanes whose rows ran.
    std::string units;
    model.commandTimes = [&](const BatchPlan &plan, std::span<const ModelBatchItem>) {
      if (plan.kind == WorkKind::Prefill)
        units += (plan.images ? " i" : " ") + std::to_string(plan.items.front().requestId);
      return test::CommandTimes{.wallMilliseconds = 100.0};
    };
    double now = 1;
    if (decodes) {
      engine.submit(request(1, std::vector<uint32_t>(100, 3), {.output = 10'000}));
      tickUntil(engine, now, "the short request did not decode", [&] { return events.outputs.contains(1); });
    }
    model.imageUnits = {{2, 4}, {4, 1}};
    units.clear();
    engine.submit(request(2, std::vector<uint32_t>(tokens, 7)));
    tickUntil(engine, now, "no image unit ran", [&] { return model.imageUnits[2] == 3; });
    engine.submit(request(3, std::vector<uint32_t>(50, 8)));
    engine.submit(request(4, std::vector<uint32_t>(20, 9)));
    tickUntil(engine, now, "the prompts with images did not end", [&] { return model.prefillChunks.contains(4); });
    const std::string_view order = tokens == 300 ? " i2 3 i2 i2 i2 2 i4 4" : " i2 3 i2 i2 i2 i4 4";
    require(units == order, "prompts beside images ran in the order" + units);
    for (const uint64_t id : {1, 2, 3, 4})
      if (id > 1 || decodes) engine.cancel(id, 0.0);
    runUntilIdle(engine);
  }
}

// However many prompts wait, those that run between an image's units take as much time as the units do, to within one
// command: here one of 1,900 tokens takes longer than six units.
TEST(PromptsAndImageUnitsShareTheTime) {
  constexpr double kUnit = 500.0, kPrompt = 1'900 * 1.7;
  test::BareEngine bare(1024);
  auto &[storage, pool, cache, model, events, engine] = bare;
  double units = 0.0, prompts = 0.0;
  model.commandTimes = [&](const BatchPlan &plan, std::span<const ModelBatchItem>) {
    if (plan.kind == WorkKind::Prefill && model.encodesImage(1))
      (plan.images ? units : prompts) += plan.images ? kUnit : kPrompt;
    return test::CommandTimes{.wallMilliseconds = plan.images ? kUnit : kPrompt};
  };
  model.imageUnits[1] = 20;
  engine.submit(request(1, std::vector<uint32_t>(600, 7)));
  for (uint32_t id = 2; id < 30; ++id) engine.submit(request(id, std::vector<uint32_t>(1'900, id)));
  tickUntilIdle(engine, 1.0);
  require(std::abs(prompts - units) <= kPrompt, "prompts took " + std::to_string(prompts) + " ms between " +
                                                    std::to_string(units) + " ms of an image's units");
}

// A prompt with an image starts only once one encoded in part has ended, as a larger one would make that begin anew,
// unless its priority is higher.
TEST(AnImageStartsAfterTheOneEncodedInPart) {
  for (const RequestPriority priority : {RequestPriority::Normal, RequestPriority::Foreground}) {
    test::BareEngine bare(256);
    auto &[storage, pool, cache, model, events, engine] = bare;
    double now = 1;
    model.imageUnits = {{1, 3}};
    engine.submit(request(1, std::vector<uint32_t>(300, 7), {.priority = RequestPriority::Normal}));
    tickUntil(engine, now, "no image unit ran", [&] { return model.imageUnits[1] == 2; });
    auto value = request(2, std::vector<uint32_t>(40, 8), {.priority = priority});
    value.images = {{8, 16, 8, 8, 1, 1}};
    value.imagePixels.assign(value.images.front().pixelBytes(splash::ops::kImagePatchPixels), 1);
    engine.submit(std::move(value));
    uint32_t left = 0;
    tickUntil(engine, now, "the later image did not start", [&] {
      const bool started = model.requests.contains(2);
      if (!started) left = model.imageUnits[1];
      return started;
    });
    require(left == (priority == RequestPriority::Normal ? 0u : 2u),
            "an image started with " + std::to_string(left) + " units left of the one encoded in part");
    runUntilIdle(engine);
  }
}

// A prompt under way waits for the image of a later one that leads it, of a higher priority or shorter, as it waits for
// its rows.
TEST(APromptWaitsForEveryImageUnitOfOneThatLeadsIt) {
  for (const RequestPriority priority : {RequestPriority::Background, RequestPriority::Foreground}) {
    test::BareEngine bare(2048);
    auto &[storage, pool, cache, model, events, engine] = bare;
    std::string units;
    model.commandTimes = [&](const BatchPlan &plan, std::span<const ModelBatchItem>) {
      if (plan.kind == WorkKind::Prefill)
        units += (plan.images ? " i" : " ") + std::to_string(plan.items.front().requestId);
      return test::CommandTimes{.wallMilliseconds = 100.0};
    };
    double now = 1;
    engine.submit(request(1, std::vector<uint32_t>(20'000, 8), {.priority = priority}));
    tickUntil(engine, now, "the first prompt did not start", [&] { return !units.empty(); });
    model.imageUnits = {{2, 3}};
    engine.submit(request(2, std::vector<uint32_t>(300, 7), {.priority = RequestPriority::Foreground}));
    tickUntil(engine, now, "the prompt with an image did not end", [&] { return model.prefillChunks.contains(2); });
    require(units == " 1 i2 i2 i2 2", "a prompt that another leads ran among its image units:" + units);
    for (const uint64_t id : {1, 2}) engine.cancel(id, 0.0);
    runUntilIdle(engine);
  }
}

// A long prompt's commands run in passes with a decoding lane's steps between them, each pass with its own page table,
// and only the last commits the rows; a cancel between passes ends the request at once.
TEST(PrefillPassesInterleaveDecodeAndEndAtACancel) {
  for (const bool cancel : {false, true}) {
    // Each command in order: its kind, first lane, pass and passes.
    struct Command final {
      WorkKind kind;
      uint64_t requestId;
      uint32_t pass, passes, rows;
    };
    std::vector<Command> commands;
    test::BareEngine bare(512, kDefaultLanes, {.scheduling = {.decodeShare = 0.5}});
    auto &[storage, pool, cache, model, events, engine] = bare;
    model.groupRows = 4 * model::ExecutionLimits::prefillTokenBudget;
    model.streamedExperts = true;
    model.passes = 48;
    model.decodeFinishes = false;
    model.commandTimes = [&](const BatchPlan &plan, std::span<const ModelBatchItem>) {
      commands.push_back(
          {plan.kind, plan.items.front().requestId, plan.pass, plan.passes, plan.items.front().tokenCount});
      return plan.kind == WorkKind::Decode ? test::CommandTimes{.wallMilliseconds = 100.0}
                                           : test::CommandTimes{500.0, 300.0};
    };
    model.time(test::passingTarget());
    engine.submit(request(1, std::vector<uint32_t>(100, 3), {.output = 10'000}));
    double now = 1;
    tickUntil(engine, now, "the short request did not decode", [&] { return events.outputs.contains(1); });
    // Two groups, each in the passes that bound it beside the decoding lane.
    engine.submit(request(2, std::vector<uint32_t>(8193, 7)));
    const auto prefill = [](const Command &command) {
      return command.kind == WorkKind::Prefill && command.requestId == 2;
    };
    const auto passes = [&] { return std::ranges::count_if(commands, prefill); };
    if (cancel) {
      tickUntil(engine, now, "the long prompt did not run three passes",
                [&] { return passes() == 3 && !engine.commandInFlight(); });
      engine.cancel(2, 0.0);
      require(engine.snapshot().cancelled == 1, "a cancel between passes did not end the request at once");
      const size_t ran = commands.size();
      for (uint32_t step = 0; step < 8; ++step)
        static_cast<void>(engine.tick(now++));
      require(passes() == 3 && commands.size() > ran && !model.prefillChunks.contains(2),
              "a cancelled command's passes ran on, or the decoding lane stopped");
    } else {
      tickUntil(engine, now, "the long prompt did not end", [&] { return events.outputs.contains(2); });
      require(model.prefillChunks.at(2) == 2 && model.prefillRows == 100 + 8193,
              "a command in passes committed its rows other than once, with its last pass");
    }
    std::vector<Command> prefills;
    for (size_t index = 0; index < commands.size(); ++index) {
      const Command &command = commands[index];
      if (!prefill(command))
        continue;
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
    if (!cancel)
      engine.cancel(2, 0.0);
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
    engine.submit(request(id, std::vector<uint32_t>(tokens, static_cast<uint32_t>(id)), {.priority = priority}));
  }
  // The prefill commands run so far, a pass each.
  [[nodiscard]] size_t prefills() const {
    return std::ranges::count_if(commands, [](const Command &command) { return command.kind == WorkKind::Prefill; });
  }
  void tickUntil(const char *message, const std::function<bool()> &done) {
    test::tickUntil(engine, now, message, done);
  }
  void tickUntilIdle() { test::tickUntilIdle(engine, now); }

  // Background prompts 1 to `count` of 300 tokens run the first pass of the command they share.
  void runFirstPass(uint64_t count) {
    for (uint64_t id = 1; id <= count; ++id)
      submit(id, 300, RequestPriority::Background);
    tickUntil("the Background prompts did not run a pass",
              [&] { return prefills() == 1 && !engine.commandInFlight(); });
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
TEST(ShortPromptsShareACommandInPasses) {
  for (const auto [cancelled, inFlight] : {std::pair{0u, false}, {1u, false}, {3u, false}, {3u, true}}) {
    PassingEngine passing;
    for (uint64_t id = 1; id <= 3; ++id)
      passing.submit(id, 300);
    if (cancelled) {
      passing.tickUntil("the short prompts did not run two passes",
                        [&] { return passing.prefills() == 2 && passing.engine.commandInFlight() == inFlight; });
      for (uint64_t id = 1; id <= cancelled; ++id)
        passing.engine.cancel(id, 0.0);
      require(passing.engine.snapshot().cancelled == (cancelled == 3 && !inFlight ? 3u : 0u),
              cancelled == 3 && !inFlight ? "a command whose lanes were all cancelled went on"
                                          : "a lane cancelled during its command's passes left the command");
    }
    passing.tickUntilIdle();
    require(passing.prefills() == (cancelled == 3 ? 2u : 6u) &&
                std::ranges::all_of(passing.commands,
                                    [](const PassingEngine::Command &command) {
                                      return command.kind != WorkKind::Prefill ||
                                             (command.lanes == std::vector<uint64_t>{1, 2, 3} && command.passes == 6 &&
                                              command.captures == std::vector<size_t>{1, 1, 1});
                                    }),
            "short prompts did not share one command in passes, each pass with every lane's capture");
    const EngineSnapshot counts = passing.engine.snapshot();
    require(counts.cancelled == cancelled && passing.events.completedCount == 3 &&
                counts.replayStatePublications == 3 - cancelled,
            "a lane cancelled between its command's passes committed, or a lane that ran did not");
  }
}

// The SSD's time for a prompt's table rows sizes its plans: a first pass that may wait sizes none after it.
TEST(APromptsTableReadsReachItsPlans) {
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
    passing.tickUntilIdle();
    require((prefills > 2) == reading, "a command's rest forgot its table reads, or its layers' time");
  }
}

// A Foreground request that arrives between a command's passes starts at once, and its prompt runs before the next
// pass; the command's lanes then run their rows again from a first pass.
TEST(AHigherPriorityIsNotHeldBehindPasses) {
  PassingEngine passing;
  passing.runFirstPass(2);
  passing.submit(3, 100, RequestPriority::Foreground);
  const size_t arrived = passing.commands.size();
  passing.tickUntil("the Foreground request did not end", [&] { return passing.events.usage.contains(3); });
  require(passing.events.startIds.back() == 3 && passing.commands.at(arrived).lanes == std::vector<uint64_t>{3},
          "a higher priority's start waited for a command between its passes");
  passing.tickUntilIdle();
  const auto rerun = std::ranges::find_if(
      passing.commands.begin() + static_cast<std::ptrdiff_t>(arrived), passing.commands.end(),
      [](const PassingEngine::Command &command) { return command.lanes == std::vector<uint64_t>{1, 2}; });
  require(rerun != passing.commands.end() && rerun->pass == 0 && passing.events.completedCount == 3 &&
              passing.events.failedCount == 0,
          "an abandoned command's lanes did not run their rows again from a first pass");
}

// A higher priority's arrival gives up a command with cancelled lanes, and the live lane reruns its rows.
TEST(LanesCancelledBetweenPassesHoldNoArrivalBack) {
  PassingEngine passing;
  passing.runFirstPass(3);
  const PassingEngine::Command first = passing.commands.back();
  require(first.kind == WorkKind::Prefill && first.lanes == std::vector<uint64_t>{1, 2, 3} && first.passes >= 4,
          "the Background prompts did not share a command in passes");
  passing.tickUntil("the Background prompts did not run half their passes",
                    [&] { return passing.prefills() == first.passes / 2 && !passing.engine.commandInFlight(); });
  for (uint64_t id = 2; id <= 3; ++id)
    passing.engine.cancel(id, 0.0);
  passing.submit(4, 100, RequestPriority::Foreground);
  const size_t arrived = passing.commands.size();
  passing.tickUntil("the Foreground request did not end", [&] { return passing.events.usage.contains(4); });
  require(passing.commands.at(arrived).lanes == std::vector<uint64_t>{4},
          "a higher priority's arrival waited for a command whose other lanes were cancelled halfway through its " +
              std::to_string(first.passes) + " passes");
  passing.tickUntilIdle();
  const EngineSnapshot counts = passing.engine.snapshot();
  require(counts.completed == 2 && counts.cancelled == 2 && passing.events.failedCount == 0,
          "the requests did not end as two completed and two cancelled");
}

// A lane suspended between its command's passes abandons the command, whose lanes then run again from a first pass. A
// lane cancelled there gives the arrival its lane instead, and none is suspended.
TEST(ALaneSuspendedBetweenPassesAbandonsItsCommand) {
  for (const bool cancelled : {false, true}) {
    PassingEngine passing;
    // The Foreground start, of a higher priority, abandons the command (Scheduler::yieldsTo).
    passing.targetTimes = true;
    for (uint64_t id = 1; id <= 4; ++id)
      passing.submit(id, 300, RequestPriority::Background);
    const auto lanes = [](const PassingEngine::Command &command, std::vector<uint64_t> ids) {
      return command.kind == WorkKind::Prefill && command.lanes == ids;
    };
    passing.tickUntil("the Background prompts did not run a pass of their command", [&] {
      return std::ranges::count_if(
                 passing.commands,
                 [&](const PassingEngine::Command &command) { return lanes(command, {1, 2, 3, 4}); }) == 1 &&
             !passing.engine.commandInFlight();
    });
    if (cancelled) {
      passing.engine.cancel(4, 0.0);
      require(passing.engine.snapshot().cancelled == 0, "a lane cancelled between its command's passes left it");
    }
    passing.submit(5, 100, RequestPriority::Foreground);
    passing.tickUntilIdle();
    std::vector<PassingEngine::Command> prefills;
    for (const PassingEngine::Command &command : passing.commands)
      if (command.kind == WorkKind::Prefill)
        prefills.push_back(command);
    // The lanes that run again: the command's, the suspended one resumed.
    const std::vector<uint64_t> resumed =
        cancelled ? std::vector<uint64_t>{1, 2, 3} : std::vector<uint64_t>{1, 2, 3, 4};
    // The first prefill after the arrival's passes.
    const auto rerun = std::find_if(prefills.begin() + 1, prefills.end(),
                                    [&](const PassingEngine::Command &command) { return !lanes(command, {5}); });
    require(passing.engine.snapshot().prioritySuspensions == !cancelled &&
                passing.engine.snapshot().cancelled == cancelled && prefills.size() > 2 && lanes(prefills[1], {5}) &&
                prefills[1].pass == 0 && rerun != prefills.end() && rerun->lanes == resumed && rerun->pass == 0 &&
                std::ranges::count_if(prefills,
                                      [&](const PassingEngine::Command &command) {
                                        return lanes(command, resumed) && command.pass;
                                      }) == 5 &&
                passing.events.completedCount == 5 && passing.events.failedCount == 0,
            "a command whose lane was suspended between its passes ran on, the arrival did not run next, or its lanes "
            "did not run again");
  }
}

// A stop that reaches a lane between its command's passes ends it with that command, as Stop, and emits nothing more.
// Only a resumed lane that replays its tokens has output there.
TEST(AStopBetweenPassesFinishesAsStop) {
  PassingEngine passing;
  // Lane 1, with the shortest prompt the least work, yields its lane to a Foreground arrival.
  for (uint64_t id = 1; id <= 4; ++id) {
    passing.engine.submit(request(id, std::vector<uint32_t>(id == 1 ? 100 : 300, static_cast<uint32_t>(id)),
                                  {.output = 1000, .priority = RequestPriority::Background}));
  }
  passing.tickUntil("the Background lanes did not decode", [&] {
    return std::ranges::all_of(std::array<uint64_t, 4>{1, 2, 3, 4},
                               [&](uint64_t id) { return !passing.events.outputs[id].empty(); });
  });
  passing.submit(5, 100, RequestPriority::Foreground);
  const size_t arrived = passing.commands.size();
  const auto replayBetweenPasses = [&] {
    if (passing.engine.commandInFlight() || passing.commands.size() == arrived)
      return false;
    const PassingEngine::Command &last = passing.commands.back();
    return last.kind == WorkKind::Prefill && last.lanes == std::vector<uint64_t>{1} && last.pass + 1 < last.passes;
  };
  passing.tickUntil("the suspended lane did not resume into a replay in passes",
                    [&] { return passing.events.usage.contains(5) && replayBetweenPasses(); });
  require(passing.engine.snapshot().prioritySuspensions == 1, "the arrival did not suspend the lane");
  const size_t emitted = passing.events.outputs.at(1).size();

  passing.engine.stop(1);
  passing.tickUntil("the stopped lane did not end", [&] { return passing.events.reasons.contains(1); });
  for (uint64_t id = 2; id <= 4; ++id)
    passing.engine.cancel(id, 0.0);
  passing.tickUntilIdle();
  const EngineSnapshot counts = passing.engine.snapshot();
  require(passing.events.reasons.at(1) == EngineFinishReason::Stop && passing.events.outputs.at(1).size() == emitted &&
              counts.completed == 2 && counts.cancelled == 3 && counts.failed == 0,
          "a stop between a replay's passes did not finish as Stop with nothing more emitted");
}

// A start that takes a lower resident's lane starts in the tick that takes it.
TEST(AStartThatTakesALaneRunsTheNextCommand) {
  PassingEngine passing;
  for (uint64_t id = 1; id <= 4; ++id) {
    passing.engine.submit(request(id, std::vector<uint32_t>(300, static_cast<uint32_t>(id)),
                                  {.output = 100'000, .deadline = 1e9, .priority = RequestPriority::Background}));
  }
  passing.tickUntil("the Background lanes did not decode", [&] {
    return passing.engine.commandInFlight() &&
           std::ranges::all_of(std::array<uint64_t, 4>{1, 2, 3, 4},
                               [&](uint64_t id) { return !passing.events.outputs[id].empty(); });
  });
  // The command in flight is the last recorded.
  const size_t arrived = passing.commands.size();
  passing.submit(5, 100, RequestPriority::Foreground);
  passing.tickUntil("no command followed the one in flight", [&] { return passing.commands.size() > arrived; });
  const PassingEngine::Command &next = passing.commands[arrived];
  require(passing.engine.snapshot().prioritySuspensions == 1 && next.kind == WorkKind::Prefill &&
              next.lanes == std::vector<uint64_t>{5},
          "the command after a Foreground arrival under four Background lanes was not its prompt's");
  passing.tickUntil("the Foreground request did not end", [&] { return passing.events.usage.contains(5); });
  for (uint64_t id = 1; id <= 4; ++id)
    passing.engine.cancel(id, 0.0);
  passing.tickUntilIdle();
  const EngineSnapshot counts = passing.engine.snapshot();
  require(counts.completed == 1 && counts.cancelled == 4 && passing.events.failedCount == 0,
          "the requests did not end as one completed and four cancelled");
}

// A higher-priority prompt refused its KV takes a Background command's memory before any lane yields.
TEST(AHigherPriorityTakesWhatACommandBetweenPassesHolds) {
  PassingEngine passing(true);
  passing.host.bookStates(passing.model);
  // While growth is blocked an extent asks for one state's buffers, which only buffers going back make room for.
  bool blocked = false;
  passing.model.kvGrowthBlocked = &blocked;
  passing.storage.growthAllowed = [&](uint32_t) { return !blocked || static_cast<bool>(passing.host.reserve(64)); };
  passing.runFirstPass(2);
  blocked = true;
  passing.host.leaveRoom(0);
  passing.submit(3, 100, RequestPriority::Foreground);
  const size_t arrived = passing.commands.size();
  passing.tickUntilIdle();
  const auto rerun = std::ranges::find_if(
      passing.commands.begin() + static_cast<std::ptrdiff_t>(arrived), passing.commands.end(),
      [](const PassingEngine::Command &command) { return command.lanes == std::vector<uint64_t>{1, 2}; });
  const EngineSnapshot counts = passing.engine.snapshot();
  require(counts.resourceSuspensions == 0 && counts.prioritySuspensions == 0 &&
              passing.model.reclaimedIdleStateBytes != 0 &&
              passing.commands.at(arrived).lanes == std::vector<uint64_t>{3} && rerun != passing.commands.end() &&
              rerun->pass == 0 && passing.events.completedCount == 3 && passing.events.failedCount == 0,
          "a higher priority's refused KV suspended a lane of a command between its passes");
}

// Each later pass runs every lane's page table cut anew, following a page moved between passes.
TEST(LaterPassesFollowEveryLanesMovedPages) {
  std::vector<std::pair<std::vector<uint64_t>, uint32_t>> prefills;
  const EngineConfig config = test::engineConfig();
  test::BareEngine bare(16, kDefaultLanes, config);
  auto &[storage, pool, cache, model, events, engine] = bare;
  model.kv = &storage;
  model.groupRows = 4 * model::ExecutionLimits::prefillTokenBudget;
  model.streamedExperts = true;
  model.passes = 6;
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
  model.time(test::passingTarget());
  double now = 1;
  engine.submit(request(1, std::vector<uint32_t>(65, 1)));
  tickUntilIdle(engine, now);
  prefills.clear();
  for (const auto &[id, tokens] : {std::pair{uint64_t{2}, 129u}, {uint64_t{3}, 50u}}) {
    engine.submit(request(id, std::vector<uint32_t>(tokens, static_cast<uint32_t>(id)), {.output = 2}));
  }
  tickUntil(engine, now, "the two prompts did not run a pass of their command",
            [&] { return prefills.size() == 1 && !engine.commandInFlight(); });
  require(prefills.back() == std::pair{std::vector<uint64_t>{3, 2}, 0u}, "the two prompts did not share a command");
  const uint64_t revision = cache.pageTable(2).revision;
  static_cast<void>(test::criticalPass(*config.governor));
  const CacheSnapshot reclaimed = cache.snapshot();
  require(reclaimed.pool.extentCompactions == 1 && reclaimed.pool.extentReleases == 1 &&
              cache.pageTable(2).revision > revision,
          "the memory-control pass did not move the second lane's page");
  tickUntilIdle(engine, now);
  require(events.completedCount == 3 && events.failedCount == 0, "a later pass did not follow a lane's moved page");
}

// A higher-priority start beside a Background command between its passes, refused its state, takes memory from the lane
// that yields first, whose suspension gives the command up.
TEST(AHigherPriorityStartBesideACommandBetweenPassesIsAStart) {
  PassingEngine passing(true);
  passing.runFirstPass(2);
  // Until state buffers come back, its state asks the engine's limit for one state's, which it leaves no room for.
  passing.model.beginGrowthBlocked = [&] {
    return passing.model.lastBeginId == 3 && *passing.model.evictedStateBytes == 0 && !passing.host.reserve(64);
  };
  passing.host.leaveRoom(0);
  passing.submit(3, 100, RequestPriority::Foreground);
  passing.tickUntilIdle();
  const EngineSnapshot counts = passing.engine.snapshot();
  require(counts.prioritySuspensions == 1 && counts.resourceSuspensions == 0 && passing.events.completedCount == 3 &&
              passing.events.failedCount == 0,
          "a higher priority's refused start took the command between its passes, or a lane yielded for memory");
}

// A lane that ends at its deadline during its command's passes ends once.
TEST(ALaneThatExpiredBetweenPassesEndsOnce) {
  PassingEngine passing;
  passing.submit(1, 300);
  passing.engine.submit(request(2, std::vector<uint32_t>(300, 2), {.deadline = 5000}));
  passing.tickUntil("the prompts did not run a pass of their command",
                    [&] { return passing.prefills() == 1 && !passing.engine.commandInFlight(); });
  const auto hold = std::make_shared<std::atomic<bool>>(false);
  passing.model.holdPrefillUntil = hold;
  passing.tickUntil("the command's next pass did not start", [&] { return passing.engine.commandInFlight(); });
  passing.now = 5000;
  require(passing.engine.tick(passing.now++) && !passing.engine.tick(passing.now++),
          "a lane that ended during its command's passes kept the engine busy");
  *hold = true;
  passing.model.holdPrefillUntil.reset();
  passing.tickUntilIdle();
  require(passing.events.failedCount == 1 && passing.events.completedCount == 1,
          "the expired lane did not fail once, or the other did not complete");
}

// The lane that yields is chosen after the ladder: a superseding prompt refused its KV gives up the command between
// passes, which ends its cancelled lane, and then suspends the live one.
TEST(TheLaneThatYieldsIsChosenAfterTheLadder) {
  PassingEngine passing;
  passing.runFirstPass(2);
  passing.engine.cancel(2, 0.0);
  passing.storage.growthBlocked = true;
  passing.submit(3, 3000, RequestPriority::Foreground);
  passing.tickUntil("the Foreground prompt's refused KV did not suspend the live Background lane",
                    [&] { return passing.engine.snapshot().resourceSuspensions == 1; });
  require(passing.engine.snapshot().cancelled == 1, "the cancelled lane did not end with its command");
  passing.storage.growthBlocked = false;
  passing.tickUntilIdle();
  const EngineSnapshot counts = passing.engine.snapshot();
  require(counts.cancelled == 1 && counts.completed == 2 && counts.failed == 0,
          "a lane the ladder ended was chosen to yield");
}

// A lane that ended between passes never yields: refused memory gives the command up, rerunning the live one.
TEST(ALaneThatEndedBetweenPassesIsNotSuspended) {
  for (const uint64_t ending : {uint64_t{3}, uint64_t{2}}) {
    for (const bool cancelled : {true, false}) {
      PassingEngine passing;
      passing.model.decodeTokens = 8;
      passing.engine.submit(request(1, std::vector<uint32_t>(100, 1), {.output = 400}));
      passing.tickUntil("the decoding lane did not decode", [&] { return passing.events.outputs.contains(1); });
      for (const uint64_t id : {uint64_t{2}, uint64_t{3}}) {
        EngineRequest prompt = request(id, std::vector<uint32_t>(300, static_cast<uint32_t>(id)));
        if (id == ending)
          prompt.deadlineMilliseconds = 5000;
        passing.engine.submit(std::move(prompt));
      }
      const size_t submitted = passing.commands.size();
      const size_t prefills = passing.prefills();
      // A decoding step runs between the passes.
      passing.tickUntil("the prompts did not run a pass of their command", [&] {
        return passing.prefills() == prefills + 1 && passing.commands.back().kind == WorkKind::Decode;
      });
      const auto pass = std::ranges::find_if(
          passing.commands.begin() + static_cast<std::ptrdiff_t>(submitted), passing.commands.end(),
          [](const PassingEngine::Command &command) { return command.kind == WorkKind::Prefill; });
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
      passing.tickUntil("the lane that ended did not end", [&] {
        const EngineSnapshot counts = passing.engine.snapshot();
        return counts.cancelled + counts.timedOut == 1 || counts.resourceSuspensions;
      });
      passing.storage.growthBlocked = false;
      passing.tickUntilIdle();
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
      require(counts.resourceSuspensions == 0 && counts.prioritySuspensions == 0 && counts.cancelled == cancelled &&
                  counts.timedOut == !cancelled && counts.failed == 0 && counts.completed == 2 &&
                  lanes({2, 3}) == passing.commands.end() && rerun != passing.commands.end() && rerun->pass == 0,
              "a lane that ended between its command's passes was suspended, or the command not given up");
    }
  }
}

// A lane of a command in passes ends at its deadline as at a cancel: between passes or after the one in flight.
TEST(ADeadlineEndsALaneOfACommandInPasses) {
  enum class When { BetweenPasses, InAPass };
  for (const When when : {When::BetweenPasses, When::InAPass}) {
    PassingEngine passing;
    if (when == When::BetweenPasses) {
      passing.engine.submit(request(1, std::vector<uint32_t>(100, 1), {.output = 10'000, .deadline = 1e9}));
      passing.tickUntil("the decoding lane did not decode", [&] { return passing.events.outputs.contains(1); });
    }
    passing.engine.submit(request(2, std::vector<uint32_t>(8193, 2), {.deadline = 5000}));
    const auto expiringPasses = [&] {
      return std::ranges::count_if(passing.commands, [](const PassingEngine::Command &command) {
        return command.kind == WorkKind::Prefill && std::ranges::count(command.lanes, 2u);
      });
    };
    passing.tickUntil("the expiring prompt did not run its passes", [&] {
      return expiringPasses() == 1 + (when == When::InAPass) && passing.engine.commandInFlight() &&
             (when != When::BetweenPasses || passing.commands.back().kind == WorkKind::Decode);
    });
    passing.now = 5000;
    static_cast<void>(passing.engine.tick(passing.now++));
    const std::optional<double> wakeup = passing.engine.nextWakeupMilliseconds();
    require(passing.events.failedCount == 1 && (!wakeup || *wakeup >= passing.now),
            "a lane whose deadline passed during its command's passes did not end there");
    if (when == When::BetweenPasses)
      passing.engine.cancel(1, 0.0);
    passing.tickUntilIdle();
    require(expiringPasses() == 1 + (when == When::InAPass) && passing.events.failedCount == 1,
            "a lane whose deadline passed during its command's passes was run again");
  }
}

// During recovery admission waits for no command's passes either: a suspended lane resumes between them, and its replay
// runs once the Normal prompt's command has run its last.
TEST(RecoveryAdmitsBetweenPasses) {
  PassingEngine passing;
  passing.model.refuseBeside(2, 1);
  passing.engine.submit(
      request(1, std::vector<uint32_t>(65, 1), {.output = 1000, .priority = RequestPriority::Background}));
  passing.tickUntil("the Background lane did not decode", [&] { return passing.events.outputs.contains(1); });
  passing.submit(2, 300);
  const auto normal = [](const PassingEngine::Command &command) {
    return command.kind == WorkKind::Prefill && command.lanes == std::vector<uint64_t>{2};
  };
  passing.tickUntil("the Normal prompt did not run two passes", [&] {
    return std::ranges::count_if(passing.commands, normal) == 2 && !passing.engine.commandInFlight();
  });
  require(passing.engine.snapshot().prioritySuspensions == 1 && passing.engine.snapshot().resourceResumptions == 1,
          "a suspended request did not resume between a command's passes");
  // The first command of the Normal prompt, and the Background lane's replay after it, if it ran.
  const auto replay = [&] {
    const auto first = std::ranges::find_if(passing.commands, normal);
    return std::pair{first, std::find_if(first, passing.commands.end(), [](const PassingEngine::Command &command) {
                       return command.kind == WorkKind::Prefill && command.lanes == std::vector<uint64_t>{1};
                     })};
  };
  passing.tickUntil("the suspended request did not replay", [&] { return replay().second != passing.commands.end(); });
  const auto [first, replayed] = replay();
  require(std::count_if(first, replayed, normal) == 6, "a lower priority's replay ran between a command's passes");
  passing.engine.cancel(1, 0.0);
  passing.tickUntilIdle();
  require(passing.events.failedCount == 0, "a request failed");
}

// A Resident request that continues a spilled prefix holds its blocks spilled, so it runs as prefill groups.
TEST(AResidentLaneHoldingSpilledBlocksRunsPrefillGroups) {
  // Resident KV holds 120 pages, as does the limit: a request whose projection does not fit starts Spill.
  Spilling spill(256, false, 120 * 100, 0, {4}, test::commandShape(4 * model::ExecutionLimits::prefillTokenBudget),
                 {.limitBytes = 120 * 100});
  spill.model.time(test::heavyHistoryTarget());
  // 136 projected pages: it spills, and decodes below the next request's priority, its pages released at the wall.
  spill.decode(Spilling::prompt(1, 1, 8, {.output = 4'096, .priority = RequestPriority::Background}), 10);
  spill.releaseAtTheWall(1);
  // Its eight pages, 64 more and a token, two chunks or a group: 73 pages with its output, which memory holds.
  std::vector<uint32_t> prompt(8 * KvCache::pageTokens, 1);
  prompt.resize(prompt.size() + 64 * KvCache::pageTokens + 1, 2);
  spill.engine.submit(request(2, std::move(prompt), {.output = 1}));
  spill.runUntil("the Resident request did not run", [&] { return spill.events.usage.contains(2); });
  const SpillRequestsSnapshot counts = spill.counts();
  require(counts.spill == 1 && counts.resident == 1 && spill.events.starts.back() == 8 * KvCache::pageTokens &&
              spill.model.prefillChunks.at(2) == 1,
          "a Resident request holding spilled blocks ran its prompt a chunk a command");
  spill.engine.cancel(1, 0.0);
  spill.runUntilIdle();
}

// The rule for lanes that ended holds for refused spilled-KV reads too, a decoding lane's hot block cache and a
// prompt's staging: the command is given up, and only a live lane yields.
TEST(ASpilledReadsRefusalFollowsTheRuleForLanesThatEnded) {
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
    // The limit holds 200 pages of Resident KV: the first request projects 209 and starts Spill (Engine::placement).
    Spilling spill(1024, false, 200 * 100, 0, {4},
                   test::commandShape(4 * model::ExecutionLimits::prefillTokenBudget, 6, true),
                   {.limitBytes = 200 * 100});
    std::vector<Lanes> prefills;
    setUp(spill, prefills);
    spill.decode(Spilling::prompt(1, 1, 80, 4096));
    spill.releaseAtTheWall(1);
    spill.engine.submit(Spilling::prompt(2, 2, 9, 1));
    spill.engine.submit(Spilling::prompt(3, 3, 9, 1));
    spill.runUntil("the two prompts did not share a command in passes", [&] { return sharing(spill, prefills); });
    spill.engine.cancel(3, 0.0);
    require(spill.engine.snapshot().cancelled == 0, "the cancelled lane left its command");
    spill.model.refusedSpilledReads = {1};
    spill.runUntil("the cancelled lane did not end", [&] { return spill.engine.snapshot().cancelled == 1; });
    spill.model.refusedSpilledReads.clear();
    require(spill.engine.snapshot().resourceSuspensions == 0, "a lane yielded beside one that gave its command up");
    spill.engine.cancel(1, 0.0);
    spill.runUntilIdle();
    require(spill.events.completedCount == 3 && spill.events.failedCount == 0, "the requests did not end");
  }
  {
    Spilling spill(1024, true, 100'000, 0, Spilling::Extent{64},
                   test::commandShape(4 * model::ExecutionLimits::prefillTokenBudget, 6, true));
    std::vector<Lanes> prefills;
    setUp(spill, prefills);
    const std::vector<uint32_t> earlier(40 * KvCache::pageTokens + 1, 7);
    spill.serve(request(1, earlier));
    for (uint64_t id = 2; id <= 3; ++id) {
      spill.engine.submit(request(id, std::vector<uint32_t>(300, static_cast<uint32_t>(id)),
                                  {.priority = RequestPriority::Background}));
    }
    spill.runUntil("the Background prompts did not share a command in passes",
                   [&] { return sharing(spill, prefills); });
    spill.engine.cancel(3, 0.0);
    spill.model.refusedStaging = {4};
    std::vector<uint32_t> prompt = earlier;
    prompt.insert(prompt.end(), 300, 9);
    spill.engine.submit(request(4, prompt, {.priority = RequestPriority::Foreground}));
    spill.runUntil("the refused prompt did not take its memory from the live lane",
                   [&] { return spill.engine.snapshot().resourceSuspensions == 1; });
    require(spill.engine.snapshot().cancelled == 1, "the cancelled lane did not end with its command");
    spill.model.refusedStaging.clear();
    spill.runUntilIdle();
    const EngineSnapshot counts = spill.engine.snapshot();
    require(counts.cancelled == 1 && spill.events.failedCount == 0 && spill.events.completedCount == 4,
            "the requests did not end once each");
  }
}

// A superseding prompt refused its KV takes the command between passes before it spills: that costs nothing.
TEST(ASupersedingPromptTakesACommandsMemoryBeforeSpilling) {
  Spilling spill(64, false, 100'000, 0, {4},
                 test::commandShape(4 * model::ExecutionLimits::prefillTokenBudget, 6, true));
  spill.host.bookStates(spill.model);
  std::vector<std::pair<uint64_t, uint32_t>> prefills;
  spill.model.commandTimes = [&](const BatchPlan &plan, std::span<const ModelBatchItem>) {
    if (plan.kind == WorkKind::Prefill)
      prefills.emplace_back(plan.items.front().requestId, plan.pass);
    return test::CommandTimes{};
  };
  // Once the prompt is Resident an extent asks for one state's buffers, which only buffers going back make room for.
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
    spill.engine.submit(
        Spilling::prompt(id, static_cast<uint32_t>(id), 4, {.output = 1, .priority = RequestPriority::Background}));
  }
  spill.runUntil("the Background prompts did not run a pass",
                 [&] { return !prefills.empty() && !spill.engine.commandInFlight(); });
  spill.serve(Spilling::prompt(3, 3, 4, {.output = 1, .priority = RequestPriority::Foreground}));
  const EngineSnapshot counts = spill.engine.snapshot();
  require(counts.spill.spill == 0 && counts.resourceSuspensions == 0 && spill.model.reclaimedIdleStateBytes != 0 &&
              spill.events.completedCount == 3 && spill.events.failedCount == 0,
          "a superseding prompt did not take the memory of the command between its passes");
}

// A lane that ended between its command's passes is no part of a start's projection, which would make the start Spill.
TEST(AnEndedLaneLeavesAStartResident) {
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
  spill.runUntil("the prompts did not run a pass of their command",
                 [&] { return !prefills.empty() && !spill.engine.commandInFlight(); });
  require(spill.counts().spill == 0 && prefills.back() == std::pair{2UL, 0U}, "the prompts did not share a command");
  spill.engine.cancel(1, 0.0);
  spill.serve(Spilling::prompt(3, 3, 6, 1));
  require(spill.counts().spill == 0 && spill.events.failedCount == 0 && spill.events.completedCount == 3,
          "a start counted a lane that had ended between its command's passes");
}

// Short turns that arrive during a streamed prompt's group finish at the next command, and it keeps its groups.
TEST(ShortTurnsBetweenStreamedGroups) {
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
  harness.runUntil("no first group", [&] { return !harness.commands().empty(); });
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
TEST(ALaneJoinsWithTheRowsThatSpareItACommand) {
  // Each prefill command's rows, by lane in submission order.
  std::vector<std::vector<uint32_t>> commands;
  test::BareEngine bare(512, kDefaultLanes, {.maxContext = 102400});
  auto &[storage, pool, cache, model, events, engine] = bare;
  model.commandTimes = [&](const BatchPlan &plan, std::span<const ModelBatchItem>) {
    if (plan.kind == WorkKind::Prefill) {
      std::vector<uint32_t> rows(2);
      for (const BatchItem &item : plan.items)
        rows.at(item.requestId - 1) = item.tokenCount;
      commands.push_back(std::move(rows));
    }
    return test::CommandTimes{};
  };
  bare.serve(request(1, std::vector<uint32_t>(2060, 7)), request(2, std::vector<uint32_t>(30, 8)));
  require(events.completedCount == 2 && commands == std::vector<std::vector<uint32_t>>{{16, 30}, {2044, 0}},
          "a lane joined a command with more rows than spare it a command of its own");
}

// Two overdue long prompts lead at most the long-prompt share of the prefill time and a command, older first.
TEST(OverdueLongPromptsLeadTheEnginesShare) {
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
  harness.runUntil("the long prompts did not answer", [&] {
    for (uint64_t &id : clients)
      if (answered(id))
        submit(++id, 1500);
    return answered(1) && answered(2);
  });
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
TEST(AnOverdueLongPromptTakesTheShareFromAPreemptingStart) {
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
  harness.runUntil("the Background lane did not decode", [&] { return harness.events.outputs.contains(1); });
  submit(2, 3 * model::ExecutionLimits::prefillTokenBudget, RequestPriority::Normal);
  submit(3, 400, RequestPriority::Normal);
  // One at a time in the third lane, each answered by a token.
  for (const uint64_t id : {10u, 11u, 12u, 13u})
    submit(id, 6000, RequestPriority::Normal, 1);
  harness.runUntil("the long prompt did not start",
                   [&] { return std::ranges::count(harness.events.startIds, 2u) != 0; });
  const size_t before = harness.commands().size();
  submit(5, 300, RequestPriority::Normal);
  std::vector<test::EngineHarness::Command> prefills;
  harness.runUntil("the start did not lead a prefill command", [&] {
    prefills.clear();
    for (size_t index = before; index < harness.commands().size(); ++index)
      if (harness.commands()[index].kind == WorkKind::Prefill)
        prefills.push_back(harness.commands()[index]);
    return prefills.size() == 2;
  });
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

// At one lane prompts start in arrival order: a long one takes nothing from the long-prompt share.
TEST(OneLaneStartsPromptsInArrivalOrder) {
  test::EngineHarness harness({.pages = 2048, .timing = &test::kDense27B, .shape = [](test::Executor &model) {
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
  harness.runUntil("the first prompt did not start", [&] { return !harness.events.startIds.empty(); });
  submit(2, 2 * kChunk + 100);
  submit(3, 300);
  submit(4, 3 * kChunk);
  submit(5, 300);
  harness.runUntil("the waiting prompts did not answer", [&] { return harness.events.tokenTimes.contains(5); });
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

TEST(OptionalGrowthKeepsRecoveryThroughCancellation) {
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
  // A budget of two extents and three snapshots; the second command's optional tail forces a reclaim.
  h.model.reservationObserver = [&] {
    if (h.memory->held("limit"))
      return;
    const auto need = 512 * 4096 - h.storage.allocatedBytes() + 3 * 64 + 32;
    h.memory->hold("limit", h.governor->snapshot().headroomBytes - need);
  };
  submit(2, 15968, 1);
  h.runUntil("the second command did not launch",
             [&] { return h.commands().size() == start + 2 && h.engine.commandInFlight(); });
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

TEST(ActivatedAdapterCutsAtLastInvocation) {
  test::TestKvStorage storage(512, 4096, 4);
  KvPool pool(storage, 0);
  engine::Cache cache(pool, nullptr, nullptr);
  Executor model;
  test::commandShape(4 * model::ExecutionLimits::prefillTokenBudget, 1, true)(model);
  RanRows commands;
  recordPrefills(model, commands);
  Events events;
  auto config = test::engineConfig({.maxContext = 102400});
  config.defaultAdapterInvocationTokens = std::vector<uint32_t>{8, 9};
  engine::Engine engine(config, cache, model, events);
  guardReleases(storage, engine);
  model.time(test::passingTarget());
  std::vector<uint32_t> prompt(100, 7);
  prompt[10] = prompt[70] = 8;
  prompt[11] = prompt[71] = 9;
  engine.submit(request(1, prompt));
  runUntilIdle(engine);
  uint32_t offset = 0;
  for (const auto &command : commands)
    for (const auto &[id, rows] : command) {
      require(id == 1 && !(offset < 70 && offset + rows > 70),
              "a prefill command crossed the last invocation");
      offset += rows;
    }
  require(offset == 100 && events.completedCount == 1 && commands.size() > 1,
          "activated prompt did not complete in separate commands");
}

// A capture refused at a boundary inside a lane's command cuts the command there, and the next goes on from it.
TEST(ACaptureCutReplansWithARowCap) {
  RanRows commands;
  test::BareEngine bare(512, kDefaultLanes, {.maxContext = 102400});
  auto &[storage, pool, cache, model, events, engine] = bare;
  test::commandShape(4 * model::ExecutionLimits::prefillTokenBudget, 1, true)(model);
  recordPrefills(model, commands);
  model.denyReservationAt = engine::kPrefillCheckpointTokens;
  model.time(test::passingTarget());
  bare.serve(request(1, std::vector<uint32_t>(7000, 7)));
  const EngineSnapshot counts = engine.snapshot();
  require(events.completedCount == 1 && !commands.empty() &&
              commands.front() == std::vector<std::pair<uint64_t, uint32_t>>{{1, engine::kPrefillCheckpointTokens}},
          "the command did not end at the boundary whose capture was refused");
  require(counts.captureCuts == 1 && counts.replans >= 1,
          "the capture cut was not planned again with the lane's rows capped");
  require(commands.size() >= 2 && commands[1].front() == std::pair<uint64_t, uint32_t>{1, 7000 - 4096},
          "the next command did not go on from the boundary");
}

// A capture cut's row cap holds for its tick only: the next plans the lane's command uncut.
TEST(ARowCapEndsWithItsTick) {
  RanRows commands;
  test::BareEngine bare(2048, kDefaultLanes, {.maxContext = 102400});
  auto &[storage, pool, cache, model, events, engine] = bare;
  test::commandShape(4 * model::ExecutionLimits::prefillTokenBudget, 1, true)(model);
  recordPrefills(model, commands);
  model.denyReservationAt = engine::kPrefillCheckpointTokens;
  model.time(test::kM6FlashNextQ2);
  engine.submit(request(1, std::vector<uint32_t>(18'096, 7)));
  double now = 1;
  static_cast<void>(engine.tick(now++));
  require(commands == RanRows{{{1, engine::kPrefillCheckpointTokens}}} && engine.snapshot().captureCuts == 1,
          "the prompt's first group did not end at the boundary whose capture was refused");
  engine.submit(request(2, std::vector<uint32_t>(24'600, 8)));
  tickUntil(engine, now, "the prompt's next command did not run", [&] { return commands.size() == 2; });
  require(commands[1] == std::vector<std::pair<uint64_t, uint32_t>>{{1, 8192}} &&
              events.startIds == std::vector<uint64_t>{1},
          "admission started a prompt the next command did not serve, planned beside the cut command's rows");
  tickUntilIdle(engine, now);
  require(events.completedCount == 2 && events.failedCount == 0, "the prompts did not complete");
}

// A lane refused its KV leaves the plan, the others keeping what they were granted, and runs once memory frees.
TEST(APartialAdmissionReplansWithoutTheDeniedLane) {
  RanRows commands;
  test::BareEngine bare(512, kDefaultLanes, {.maxContext = 102400});
  auto &[storage, pool, cache, model, events, engine] = bare;
  storage.budgetPages = 52;
  recordPrefills(model, commands);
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
TEST(ReplansPerTickAreBounded) {
  constexpr uint32_t groupRows = 4 * model::ExecutionLimits::prefillTokenBudget;
  constexpr std::array<uint32_t, 4> prompts{300, 7000, 9500, 13'000};
  constexpr uint64_t most = prompts.size() * (1 + groupRows / engine::kPrefillCheckpointTokens + 1) + 1;
  uint64_t replanned = 0;
  for (uint32_t seed = 1; seed <= 20; ++seed) {
    std::mt19937 random(seed);
    test::BareEngine bare(2048, kDefaultLanes, {.maxContext = 102400});
    auto &[storage, pool, cache, model, events, engine] = bare;
    test::commandShape(groupRows, 1, true)(model);
    model.reservationRoom = [&] { return random() % 3 != 0; };
    model.time(test::passingTarget());
    for (uint64_t id = 1; id <= prompts.size(); ++id)
      engine.submit(request(id, std::vector<uint32_t>(prompts[id - 1], static_cast<uint32_t>(id))));
    double now = 1;
    for (uint32_t step = 0; step < 2000 && !idle(engine); ++step) {
      const uint64_t before = engine.snapshot().replans;
      static_cast<void>(engine.tick(now++));
      const uint64_t replans = engine.snapshot().replans - before;
      replanned += replans;
      require(replans <= most,
              "seed " + std::to_string(seed) + ": a tick planned again " + std::to_string(replans) + " times");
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
TEST(APreemptingStartWaitsUntilItLeads) {
  constexpr uint32_t chunk = model::ExecutionLimits::prefillTokenBudget;
  // The Normal decoders resident, the second prompt's tokens, whether it is submitted once the first ran a command, the
  // lanes suspended before the first's last, and whether the second leads as it arrives.
  for (const auto &[normals, second, afterCommand, suspended, leads] :
       {std::tuple{3u, 3 * chunk + 400, false, 0u, false},
        {4u, 3 * chunk + 400, false, 1u, false},
        {4u, 2 * chunk + 4, true, 2u, true}}) {
    test::BareEngine bare(1024, kDefaultLanes, {.maxContext = 102400});
    auto &[storage, pool, cache, executor, events, engine] = bare;
    executor.decodeFinishes = false;
    const auto submit = [&](uint64_t id, uint32_t tokens, RequestPriority priority, uint32_t output) {
      engine.submit(request(id, std::vector<uint32_t>(tokens, static_cast<uint32_t>(id)),
                            {.output = output, .deadline = 1e9, .priority = priority}));
    };
    double now = 1;
    for (uint64_t id = 1; id <= normals; ++id)
      submit(id, 300, RequestPriority::Normal, 100'000);
    tickUntil(engine, now, "the Normal requests did not decode",
              [&] { return engine.snapshot().scheduler.decoding == normals; });
    submit(5, 3 * chunk + 100, RequestPriority::Foreground, 1);
    tickUntil(engine, now, "the first Foreground prompt did not start",
              [&] { return std::ranges::count(events.startIds, 5u) == 1; });
    if (afterCommand)
      tickUntil(engine, now, "the first Foreground prompt did not run a command",
                [&] { return rowsLeft(engine, 5) == 2 * chunk + 100; });
    const uint32_t firstLeft = rowsLeft(engine, 5);
    submit(6, second, RequestPriority::Foreground, 1);
    std::string early;
    tickUntil(engine, now, "the second Foreground prompt did not start", [&] {
      const EngineSnapshot counts = engine.snapshot();
      const bool started = std::ranges::count(events.startIds, 6u) != 0;
      if (early.empty() &&
          ((rowsLeft(engine, 5) > chunk && ((started && !leads) || counts.prioritySuspensions > suspended)) ||
           (!started && counts.resourceResumptions)))
        early = std::to_string(counts.prioritySuspensions) + " lanes suspended, " +
                std::to_string(counts.resourceResumptions) + " resumed, the second " +
                (started ? "started" : "not started");
      return started;
    });
    require(early.empty(), "before the first Foreground prompt's last command, of " + std::to_string(second) +
                               " tokens beside " + std::to_string(normals) + " Normal lanes: " + early);
    require(!leads || (rowsLeft(engine, 5) == firstLeft && engine.snapshot().prioritySuspensions == suspended),
            "a second Foreground prompt that leads did not start with the lane it took: the first had " +
                std::to_string(rowsLeft(engine, 5)) + " of its " + std::to_string(firstLeft) + " rows left");
  }
}

// Foreground prompts that arrive together are judged together, in ordinary admission and in recovery: the longer
// suspends no lane until the shorter's last command.
TEST(PreemptingStartsAreJudgedTogether) {
  test::BareEngine bare(1024, kDefaultLanes, {.maxContext = 102400});
  auto &[storage, pool, cache, executor, events, engine] = bare;
  executor.decodeFinishes = false;
  const auto submit = [&](uint64_t id, uint32_t tokens, RequestPriority priority, uint32_t output) {
    engine.submit(request(id, std::vector<uint32_t>(tokens, static_cast<uint32_t>(id)),
                          {.output = output, .deadline = 1e9, .priority = priority}));
  };
  double now = 1;
  for (uint64_t id = 1; id <= 4; ++id)
    submit(id, 300, RequestPriority::Normal, 100'000);
  tickUntil(engine, now, "the Normal requests did not decode",
            [&] { return engine.snapshot().scheduler.decoding == 4; });
  constexpr uint32_t chunk = model::ExecutionLimits::prefillTokenBudget;
  submit(5, 4 * chunk + 400, RequestPriority::Foreground, 1);
  submit(6, 2 * chunk + 100, RequestPriority::Foreground, 1);
  std::string early;
  tickUntil(engine, now, "the longer Foreground prompt did not start", [&] {
    const EngineSnapshot counts = engine.snapshot();
    const bool started = std::ranges::count(events.startIds, 5u) != 0;
    if (early.empty() && (std::ranges::count(events.startIds, 6u) == 0 || rowsLeft(engine, 6) > chunk) &&
        (started || counts.prioritySuspensions > 1))
      early = std::to_string(counts.prioritySuspensions) + " lanes suspended, the longer " +
              (started ? "started" : "not started");
    return started;
  });
  require(early.empty(), "before the shorter Foreground prompt's last command: " + early);
}

// Under --kv-spill always, two prompts tried together are judged as the Spill lanes they would start as.
TEST(SpillPromptsTriedTogetherPrefillApart) {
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
  spill.serve(Spilling::prompt(1, 1, 15, 4), Spilling::prompt(2, 2, 70, 4));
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
    harness.runUntil("the first request did not decode", [&] { return harness.commands().size() >= 4; });
    submit(2);
    harness.runUntil("the requests did not decode together", [&] { return harness.commands().size() >= 16; });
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
    harness.runUntil("no pause held a command back", [&] {
      const std::optional<double> wakeup = harness.engine.nextWakeupMilliseconds();
      return !harness.engine.commandInFlight() && wakeup && *wakeup > harness.now() && *wakeup < 1e8;
    });
  }

  test::EngineHarness harness{{.pages = 1024, .timing = &test::kM6FlashNextQ2}};
};

// Below a whole share each command owes a pause of its own time times 100 / share - 1. The next command waits once they
// owe the least pause; pauses do not compound, and neither the cost samples nor the cycles hold one.
TEST(AGpuShareOwesEachCommandsOwnTime) {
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
TEST(ALatePauseLeavesItsLatenessAsCredit) {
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

// An idle engine pays what its commands owed and earns no credit; before that it reads what its model has left.
TEST(AnIdleEnginePaysWhatItsCommandsOwed) {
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
    harness.runUntil("the request did not complete",
                     [&] { return harness.events.completedCount == id && !harness.engine.commandInFlight(); });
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

// At a whole share, as before any is set, each command starts as the one before it ends, with no pause.
TEST(AWholeGpuShareNeverWaits) {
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
TEST(AGpuShareChangeEndsThePause) {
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

} // namespace
