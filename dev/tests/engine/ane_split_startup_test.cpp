// What a start and its finish make of the Neural Engine split (engine/AneSplitStartup.cpp) on a model the test plays.

#include "Supervision.hpp"
#include "TestChecks.hpp"
#include "TestModel.hpp"
#include "TestRegistry.hpp"
#include "TestStderr.hpp"
#include "ane/Program.hpp"
#include "engine/AneSplitStartup.hpp"
#include "engine/Bootstrap.hpp"
#include "metal/MetalBackend.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

constexpr std::string_view testArea = "ane-split-startup";

using namespace splash;
using namespace splash::engine;
using Kind = AneSplitOutcome::Kind;
using splash::ops::AneFfn;
using splash::ops::ane_ffn::Calibration;
using splash::ops::ane_ffn::ChunkTimings;
using splash::ops::ane_ffn::Timing;
using splash::ops::ane_ffn::Timings;
using splash::test::rejects;
using splash::test::require;

constexpr std::string_view kSettingUp =
    "Setting up the Neural Engine FFN split (splash serve --disable-ane keeps the FFN on the GPU).";
// What the log says once the Neural Engine refused a split twice in a row.
constexpr std::string_view kLeft =
    "starts leave the GPU alone until Splash, macOS or the model changes, or until a start with splash serve "
    "--recalibrate-ane, or the app's Recalibrate Neural Engine setting, calibrates the split again";

DeviceCapabilities device() {
  DeviceCapabilities result;
  result.deviceName = "test";
  result.appleGpuFamily = 9;
  result.macosMajor = 26;
  result.macosMinor = 4;
  result.physicalMemoryBytes = 16 * kGiB;
  result.recommendedMaxWorkingSetBytes = 12 * kGiB;
  result.maxBufferLengthBytes = 8 * kGiB;
  result.maxThreadgroupMemoryBytes = 32 * 1024;
  result.maxThreadgroupWidth = 1024;
  result.hasUnifiedMemory = true;
  return result;
}

// 4 GiB of weights, `bytes` set aside for the split.
EngineMemoryPlanResult planMemory(uint64_t bytes) {
  ModelMemoryProfile profile = test::modelMemoryProfile(2 * kGiB, kGiB, kGiB);
  profile.footprint.aneFfnBytes = bytes;
  return evaluateEngineMemoryPlan(device(), profile, 0);
}
uint32_t contextWith(uint64_t bytes) {
  const EngineMemoryPlanResult result = planMemory(bytes);
  return result.plan ? result.plan->maximumContextTokens() : 0;
}

std::string grouped(uint32_t tokens) {
  std::string digits = std::to_string(tokens);
  for (size_t at = digits.size(); at > 3; at -= 3) digits.insert(at - 3, ",");
  return digits;
}

bool near(double value, double expected) { return std::abs(value - expected) < 1e-9; }

// The mixer beside the record's own GPU alone, for a prefill whose mixer beside time()'s is `mixer`.
double remembered(double mixer) { return 18.990 + mixer - 20.0; }

// An M5 Max's timings: 8 units of one step; two steps gain only beside a mixer of more than about 2 ms.
Timings measured() { return {{14.0 / 34, 11.699, 23.484}, {27.0 / 34, 5.033, 44.683}, 18.990, 70.0}; }
// Two steps beside a mixer of 10 ms choose 13 units.
Timings pipelined() {
  Timings timings = measured();
  timings.highHalf = 22.3415;
  return timings;
}
// These choose 6 units and, refitted on a full chunk of 13.84 ms, 7.
Timings refitting(double highHalf = 70.0) {
  return {{14.0 / 34, 9.9673, 23.929}, {27.0 / 34, 4.7526, 46.034}, 15.834, highHalf};
}
// These choose 15 units.
Timings m5Pro() { return {{14.0 / 34, 24.244, 26.277}, {27.0 / 34, 10.147, 45.679}, 38.829, 22.8395}; }
// These choose 26 units of one step, and 33 of two beside a mixer of 30 ms.
Timings m6() { return {{14.0 / 34, 40.527, 45.481}, {27.0 / 34, 17.917, 31.079}, 64.007, 15.0}; }

// One-step functions of `top` rows down to 512, at 0.8 of the GPU alone but for `top` and function 640, whose chunks
// split from 553 rows.
ChunkTimings timedChunks(double most, uint32_t top = AneFfn::kMaximumRows) {
  const auto gpu = [](uint32_t rows) { return 5.0 + (rows - 512) * 15.0 / 1536; };
  ChunkTimings chunks;
  chunks.gpu = {{{512, gpu(512)}, {2048, gpu(2048)}}};
  for (uint32_t rows = top; rows >= 512; rows -= 128)
    chunks.functions.push_back({rows == 512 ? 512 : rows - 127, rows,
                                rows == top ? most : rows == 640 ? 5.5 : 0.8 * gpu(rows)});
  return chunks;
}

AneFfnPrepared preparedSplit(bool timed, double most, uint32_t top = AneFfn::kMaximumRows) {
  AneFfnPrepared prepared;
  if (timed) prepared.chunks = timedChunks(most, top);
  prepared.verified = {0.025, 100.0};
  return prepared;
}
// Seven units split chunks from 603 rows, not six's 553.
AneFfnPrepared sevenSplitsLess(AneFfn::Shares shares, bool timed) {
  AneFfnPrepared prepared = preparedSplit(timed, shares.oneStep == 6 ? 13.84 : 13.55);
  if (timed && shares.oneStep == 7) prepared.chunks.functions[11].split = 6.0;
  return prepared;
}

struct Preparation {
  uint32_t oneStep = 0, twoSteps = 0, oneStepRows = 0, twoStepRows = 0;
  bool timed = false;
  bool operator==(const Preparation &) const = default;
};
std::string text(const std::vector<Preparation> &preparations) {
  std::string result;
  for (const Preparation &preparation : preparations)
    result += "{" + std::to_string(preparation.oneStep) + ", " + std::to_string(preparation.twoSteps) + ", " +
              std::to_string(preparation.oneStepRows) + ", " + std::to_string(preparation.twoStepRows) +
              (preparation.timed ? ", timed} " : ", untimed} ");
  return result;
}

// A dense model of `units` units and `layers` FFN layers: what it returns, and what the start and its finish asked.
struct Fake {
  bool dense = true;
  std::string unsupported;
  std::optional<std::string> unavailable;
  uint64_t unitBytes = 128 * kMiB;
  uint32_t units = 34, layers = 64;
  double mixer = 2.0;
  std::function<Timings()> time = measured;
  // The full chunk on the GPU alone, as timedChunks() has it.
  double alone = 20.0;
  // The full chunk at the units calibration first chooses.
  std::function<double(uint32_t)> timeAt = [](uint32_t) { return 15.5; };
  // One share's program holds functions to 2048 rows, both shares' to 1024.
  std::function<AneFfnPrepared(AneFfn::Shares, bool)> prepare = [](AneFfn::Shares shares, bool timed) {
    AneFfnPrepared prepared;
    if (timed) prepared.chunks = shares.twoSteps ? timedChunks(8.0, AneFfn::kTwoStepRows) : timedChunks(15.5);
    prepared.verified = {0.025, 100.0};
    return prepared;
  };
  // This Mac's calibration as the model keeps it, and what the start recalled and remembered.
  std::optional<Calibration> stored, remembered;
  std::optional<uint32_t> recalled, rememberedMost, timedMost;
  // Whether the cache directory takes writes.
  bool keeps = true;
  bool healthy = true;
  // What the start called, and with which units.
  uint32_t asked = 0, timings = 0;
  std::vector<uint32_t> timedUnits;
  std::optional<std::pair<uint32_t, bool>> prepared;
  std::vector<uint32_t> preparedUnits;
  std::vector<Preparation> preparations;

  [[nodiscard]] uint64_t bytes(uint32_t aneUnits) const { return aneUnits * unitBytes; }
  // The largest split that leaves half of the GPU alone's context, and the context its plan holds.
  [[nodiscard]] uint32_t largestUnits() const {
    for (uint32_t aneUnits = 33; aneUnits > 0; --aneUnits)
      if (2 * contextWith(bytes(aneUnits)) >= contextWith(0)) return aneUnits;
    return 0;
  }
  [[nodiscard]] uint32_t largestSplitContext() const { return contextWith(bytes(largestUnits())); }

  AneFfnModel model() {
    AneFfnModel result;
    result.dense = dense;
    result.unsupported = unsupported;
    result.unavailable = [this] {
      ++asked;
      return unavailable;
    };
    result.units = units;
    result.layers = layers;
    result.plannedBytes = [this](uint32_t aneUnits) { return bytes(aneUnits); };
    result.time = [this](uint32_t most) {
      ++timings;
      timedMost = most;
      Timings timed = time();
      // finishAneFfn takes the mixer from the prefill.
      timed.mixer = 0.0;
      return timed;
    };
    result.timeAlone = [this] { return alone; };
    result.timeAt = [this](uint32_t aneUnits) {
      timedUnits.push_back(aneUnits);
      return Timing{aneUnits / 34.0, 0.0, timeAt(aneUnits), time().gpuAlone};
    };
    result.prepare = [this](AneFfn::Shares shares, AneFfn::Rows rows, bool timeChunks) {
      prepared = {shares.oneStep, timeChunks};
      preparedUnits.push_back(shares.oneStep);
      preparations.push_back({shares.oneStep, shares.twoSteps, rows.oneStep, rows.twoSteps, timeChunks});
      return prepare(shares, timeChunks);
    };
    result.recall = [this](uint32_t maxAneUnits) {
      recalled = maxAneUnits;
      return stored;
    };
    result.remember = [this](uint32_t maxAneUnits, const Calibration &calibration) {
      if (!keeps) return false;
      rememberedMost = maxAneUnits;
      stored = remembered = calibration;
      return true;
    };
    result.healthy = [this] { return healthy; };
    return result;
  }
};

// Chooses 6 units, and 7 once refitted on their full chunk.
Fake refitted() {
  Fake fake;
  fake.time = [] { return refitting(); };
  fake.timeAt = [](uint32_t) { return 13.84; };
  return fake;
}

// A full chunk's prefill on the GPU alone: each layer the FFN as the recalled calibration, or else time(), has it, and
// the mixer.
double prefillMilliseconds(Fake &fake, const AneSplitStart &start) {
  if (start.calibration && start.calibration->aneUnits)
    return (start.calibration->gpu[1].milliseconds + fake.mixer) * fake.layers;
  try {
    return (fake.time().gpuAlone + fake.mixer) * fake.layers;
  } catch (const std::exception &) {
    return 0.0;
  }
}

struct Started {
  AneSplitStart start;
  std::string log;
};
Started start(Fake &fake, AneSplitSetting setting = {}, RequestedContext context = {},
              std::function<bool()> cancelled = {}) {
  Started result;
  result.log = test::capturedStderr(
      [&] { result.start = startAneFfn(fake.model(), setting, context, planMemory, cancelled); });
  return result;
}

struct Finished {
  AneSplitFinished finished;
  std::string log;
};
Finished finish(Fake &fake, const Started &started, double prefill, std::function<bool()> cancelled = {}) {
  Finished result;
  result.log = test::capturedStderr(
      [&] { result.finished = finishAneFfn(fake.model(), started.start, prefill, cancelled); });
  return result;
}

// A start, and its finish where the start left the split pending.
struct Ran {
  Started started;
  std::optional<Finished> finished;
  std::string log;
  [[nodiscard]] const AneSplitOutcome &outcome() const {
    return finished ? finished->finished.outcome : started.start.outcome;
  }
  [[nodiscard]] bool split() const {
    return finished ? finished->finished.split != nullptr : started.start.split != nullptr;
  }
};
Ran run(Fake &fake, AneSplitSetting setting = {}, RequestedContext context = {},
        std::function<bool()> cancelled = {}) {
  Ran result;
  result.started = start(fake, setting, context, cancelled);
  result.log = result.started.log;
  if (result.started.start.outcome.kind == Kind::Pending) {
    result.finished = finish(fake, result.started, prefillMilliseconds(fake, result.started.start), cancelled);
    result.log += result.finished->log;
  }
  return result;
}

bool has(const std::string &log, std::string_view text) { return log.find(text) != std::string::npos; }
// Whether `log` is one line that holds `text`.
bool line(const std::string &log, std::string_view text) {
  return has(log, text) && log.find('\n') == log.size() - 1;
}
bool settingUpFirst(const std::string &log) { return log.find(kSettingUp) < log.find('\n'); }
bool nothingStarted(const Fake &fake, const Started &started) {
  return !fake.timings && !fake.prepared && !fake.recalled && !fake.remembered && !started.start.split &&
         !started.start.plan && !has(started.log, kSettingUp);
}
// Whether the start only recalled and adopted the plan of `maxAneUnits`.
bool pending(const Fake &fake, const Started &started, uint32_t maxAneUnits) {
  const AneSplitStart &start = started.start;
  return start.outcome.kind == Kind::Pending && !fake.timings && !fake.prepared && !fake.remembered &&
         fake.recalled == maxAneUnits && started.log.empty() && !start.split && start.maxAneUnits == maxAneUnits &&
         start.plan && start.plan->breakdown().aneFfnBytes == fake.bytes(maxAneUnits) &&
         start.outcome.context == start.plan->maximumContextTokens() &&
         start.outcome.context == contextWith(fake.bytes(maxAneUnits)) &&
         start.outcome.contextWithout == contextWith(0);
}

// --disable-ane says so only where the split could run.
TEST(Off) {
  Fake fake;
  Started started = start(fake, {.enabled = false});
  require(started.start.outcome.kind == Kind::Off && nothingStarted(fake, started) && !fake.asked &&
              started.start.outcome.context == contextWith(0) &&
              started.start.outcome.contextWithout == contextWith(0) &&
              line(started.log, "The GPU runs the prefill FFN alone, as given."),
          "--disable-ane was not taken as given");
  fake.unsupported = "ANE FFN split needs unrotated quantized projections";
  started = start(fake, {.enabled = false});
  require(started.start.outcome.kind == Kind::Off && started.log.empty(),
          "--disable-ane was logged for a model the split does not take");
}

// No dense FFN layers: no line. Layers the split does not take, or no private interface: the reason.
TEST(Unsupported) {
  Fake fake;
  fake.dense = false;
  Started started = start(fake);
  require(started.start.outcome.kind == Kind::Unsupported && nothingStarted(fake, started) && started.log.empty() &&
              started.start.outcome.context == contextWith(0),
          "a MoE model was logged");
  fake = {};
  fake.unsupported = "ANE FFN split needs unrotated quantized projections";
  started = start(fake);
  require(started.start.outcome.kind == Kind::Unsupported && nothingStarted(fake, started) && !fake.asked &&
              started.start.outcome.context == contextWith(0) &&
              line(started.log, "The GPU runs the prefill FFN alone: " + fake.unsupported + "."),
          "a dense model the split does not take did not say why");
  // Two units take a given share alone.
  fake = {};
  fake.units = 2;
  started = start(fake);
  require(started.start.outcome.kind == Kind::Unsupported && nothingStarted(fake, started) &&
              start(fake, {.given = AneSplitSetting::Given{0.5}}).start.outcome.kind == Kind::Split,
          "a model of too few units to calibrate was left to set up, or refused a given share");
  fake = {};
  fake.unavailable = "AppleNeuralEngine lacks _ANEClient";
  started = start(fake);
  require(started.start.outcome.kind == Kind::Unsupported && nothingStarted(fake, started) && fake.asked == 1 &&
              started.start.outcome.context == contextWith(0) &&
              line(started.log, "The GPU runs the prefill FFN alone: AppleNeuralEngine lacks _ANEClient."),
          "a Mac without the Neural Engine's interface did not say so: " + started.log);
}

// A --max-context no split leaves warns with the most any split leaves; one the GPU alone does not hold fails the
// start.
TEST(RefusedContext) {
  Fake fake;
  const uint32_t without = contextWith(0), most = contextWith(fake.bytes(2));
  require(most < without, "the split's memory does not come out of the KV cache");
  Started started = start(fake, {}, {most + 1});
  require(started.start.outcome.kind == Kind::Refused && started.start.outcome.context == most &&
              started.start.outcome.contextWithout == without && nothingStarted(fake, started),
          "a context no split leaves did not refuse the split");
  require(line(started.log, "Warning · Neural Engine FFN split off: --max-context " + std::to_string(most + 1) +
                                " cannot be held with it, and any split leaves at most ") &&
              has(started.log, "; pass --max-context " + std::to_string(most) +
                                   " or less to run it, or --disable-ane, which also silences this line."),
          "the refusal did not warn with the way out: " + started.log);
  started = start(fake, {}, {without + 1});
  require(started.start.outcome.kind == Kind::Refused && nothingStarted(fake, started) && started.log.empty(),
          "a context the GPU alone does not hold was warned of");
  // A given share is refused on its own units.
  const uint32_t given = contextWith(fake.bytes(7));
  started = start(fake, {.given = AneSplitSetting::Given{0.2}}, {given + 1});
  require(started.start.outcome.kind == Kind::Refused && started.start.outcome.context == given &&
              has(started.log, ", and the given share leaves at most "),
          "a given share was not refused on its own units: " + started.log);
}

// A split half of whose units leave less than half of the GPU alone's context is refused before anything is timed.
TEST(RefusedAutomatic) {
  Fake fake;
  while (2 * contextWith(fake.bytes(17)) >= contextWith(0)) fake.unitBytes += 8 * kMiB;
  require(2 * contextWith(fake.bytes(16)) >= contextWith(0), "16 units do not leave half of the context");
  Started started = start(fake);
  require(started.start.outcome.kind == Kind::Refused && started.start.outcome.context == contextWith(0) &&
              nothingStarted(fake, started) &&
              line(started.log, "Warning · Neural Engine FFN split off: it leaves less than half of the context; "
                                "--disable-ane silences this line."),
          "a split that leaves less than half of the context was not refused: " + started.log);
  // A given share only has to leave some.
  const AneSplitSetting given{.given = AneSplitSetting::Given{0.05}};
  require(start(fake, given).start.outcome.kind == Kind::Split, "a given share that leaves some context was refused");
  fake = {};
  fake.unitBytes = 16 * kGiB;
  started = start(fake, given);
  require(started.start.outcome.kind == Kind::Refused && has(started.log, "it leaves no memory for context"),
          "a given share that leaves no context was not refused: " + started.log);
  // Of three units two are the least, as calibration times two shares.
  fake = {};
  fake.units = 3;
  while (2 * contextWith(fake.bytes(2)) >= contextWith(0)) fake.unitBytes += 8 * kMiB;
  require(2 * contextWith(fake.bytes(1)) >= contextWith(0) && start(fake).start.outcome.kind == Kind::Refused,
          "a split of one unit, which cannot be calibrated, was left to set up");
}

// A plan's other memory can refuse a split that it would hold without.
TEST(RefusalIsArithmetic) {
  Fake fake;
  const auto beside = [](uint64_t other) { return [other](uint64_t bytes) { return planMemory(bytes + other); }; };
  const uint32_t least = contextWith(fake.bytes(2)), lessBeside = contextWith(fake.bytes(2) + kGiB);
  require(!aneFfnRefused(fake.model(), {}, least, planMemory) &&
              aneFfnRefused(fake.model(), {}, least + 1, planMemory) && lessBeside < least &&
              aneFfnRefused(fake.model(), {}, least, beside(kGiB)) &&
              !aneFfnRefused(fake.model(), {}, lessBeside, beside(kGiB)),
          "the refusal of a context did not follow what the least split leaves");
  const AneSplitSetting given{.given = AneSplitSetting::Given{0.2}};
  const uint32_t givenLeaves = contextWith(fake.bytes(7));
  require(!aneFfnRefused(fake.model(), given, givenLeaves, planMemory) &&
              aneFfnRefused(fake.model(), given, givenLeaves + 1, planMemory),
          "a given share was not refused on its own units");
  // Half of the units that leave half of the context, but less beside a GiB more.
  uint64_t holds = 0, less = 16 * kGiB;
  while (less - holds > kMiB) {
    const uint64_t middle = holds + (less - holds) / 2;
    (2 * contextWith(middle) >= contextWith(0) ? holds : less) = middle;
  }
  fake.unitBytes = holds / 17;
  require(!aneFfnRefused(fake.model(), {}, 0, planMemory) && aneFfnRefused(fake.model(), {}, 0, beside(kGiB)),
          "a split that leaves less than half of the context beside other memory was not refused, or one that leaves "
          "half was");
  require(!fake.timings && !fake.prepared && !fake.recalled && !fake.remembered,
          "weighing the refusal set something up");
  Fake moe, unsupported, unavailable;
  moe.dense = false;
  unsupported.unsupported = "ANE FFN split needs unrotated quantized projections";
  unavailable.unavailable = "AppleNeuralEngine lacks _ANEClient";
  require(!aneFfnRefused(fake.model(), {.enabled = false}, 0, beside(16 * kGiB)) &&
              !aneFfnRefused(moe.model(), {}, 0, beside(16 * kGiB)) &&
              !aneFfnRefused(unsupported.model(), {}, 0, beside(16 * kGiB)) &&
              !aneFfnRefused(unavailable.model(), {}, 0, beside(16 * kGiB)),
          "a split that does not run was refused");
}

// A start that may split only decides: it leaves the split pending with the plan of the largest split.
TEST(Pending) {
  const std::array<ChunkTimings::Gpu, 2> gpu{{{512, 5.0}, {2048, 20.0}}};
  Fake fake;
  const uint32_t most = fake.largestUnits();
  require(most > 13 && fake.largestSplitContext() < contextWith(fake.bytes(13)),
          "the largest split holds no less context than a calibrated one");
  Started started = start(fake);
  require(pending(fake, started, most) && !started.start.calibration && !started.start.requested.tokens &&
              started.start.outcome.context == fake.largestSplitContext() &&
              started.start.outcome.reason == "set up once the engine has prefilled a full chunk",
          "a start that may split did more than decide: " + started.log);
  for (const Calibration &record :
       {Calibration{9, 700, gpu}, Calibration{9, 700, gpu, 0, 13, 2.0}, Calibration{.refusals = 1}}) {
    fake = {};
    fake.stored = record;
    started = start(fake);
    require(pending(fake, started, most) && started.start.calibration &&
                started.start.calibration->text() == record.text() &&
                started.start.outcome.context == fake.largestSplitContext(),
            "a start that recalled " + record.text() + " did not leave it pending at the largest split's context");
  }
  // With --max-context: the most units whose plan holds it.
  fake = {};
  const uint32_t context = contextWith(fake.bytes(5));
  started = start(fake, {}, {context});
  require(pending(fake, started, 5) && started.start.requested.tokens == context && !started.start.requested.relaunch &&
              started.start.plan->maximumContextTokens() >= context,
          "a start given --max-context did not leave the split of the units it holds pending");
  fake = {};
  started = start(fake, {}, {context, true});
  require(pending(fake, started, 5) && started.start.requested.tokens == context && started.start.requested.relaunch,
          "a relaunch's start did not carry the context it was asked to leave");
}

TEST(FinishingAStartNotPendingThrows) {
  struct Case {
    std::string name;
    Fake fake;
    AneSplitSetting setting;
    RequestedContext context;
  };
  std::vector<Case> cases(5);
  cases[0].name = "--disable-ane";
  cases[0].setting = {.enabled = false};
  cases[1].name = "a MoE model";
  cases[1].fake.dense = false;
  cases[2].name = "a refused context";
  cases[2].context = {contextWith(0) - 1};
  cases[3].name = "a given split";
  cases[3].setting = {.given = AneSplitSetting::Given{0.2}};
  cases[4].name = "a record of two refusals";
  cases[4].fake.stored = Calibration{.refusals = Calibration::kRefusals};
  for (Case &test : cases) {
    const Started started = start(test.fake, test.setting, test.context);
    const size_t preparations = test.fake.preparations.size();
    require(started.start.outcome.kind != Kind::Pending, test.name + " left the split pending");
    rejects([&] { static_cast<void>(finish(test.fake, started, prefillMilliseconds(test.fake, started.start))); },
            "was not left to set up", "the finish of " + test.name + " went on");
    require(!test.fake.timings && test.fake.preparations.size() == preparations,
            "the finish of " + test.name + " timed or prepared a split");
  }
}

// The start adopts the largest split's plan; its finish calibrates, remembers and logs the context served.
TEST(AutomaticContext) {
  Fake fake;
  const Ran ran = run(fake);
  const AneSplitOutcome &outcome = ran.outcome();
  const uint32_t most = fake.largestUnits();
  require(outcome.kind == Kind::Split && fake.timings == 1 && fake.prepared == std::pair(8u, true) &&
              fake.preparations == std::vector<Preparation>{{8, 0, 512, 0, true}} && fake.remembered &&
              fake.remembered->aneUnits == 8 && fake.remembered->minimumRows == 553 &&
              !fake.remembered->twoStepUnits && fake.remembered->gpu[1].milliseconds == 20.0 &&
              fake.recalled == most && fake.rememberedMost == most,
          "the split of 8 units was not prepared and remembered: " + text(fake.preparations));
  const AneSplitStart &start = ran.started.start;
  require(start.plan && start.plan->breakdown().aneFfnBytes == fake.bytes(most) &&
              start.plan->maximumContextTokens() == contextWith(fake.bytes(most)) &&
              outcome.context == contextWith(fake.bytes(most)) && outcome.context < contextWith(0) &&
              outcome.contextWithout == contextWith(0),
          "the plan of the largest split was not adopted at the automatic context");
  const std::string &log = ran.finished->log;
  const size_t split = log.find("Neural Engine FFN split at share 0.24 for chunks of 553 rows or more: 15.5 ms per "
                                "2048-row FFN layer against 20.0 on the GPU alone, 2.5% from the GPU alone on the "
                                "Neural Engine's part (calibrated in ");
  require(ran.started.log.empty() && settingUpFirst(log) && split != std::string::npos &&
              !has(log, "two steps") &&
              has(log, "; context " + grouped(outcome.context) + " tokens (" + grouped(contextWith(0)) +
                           " with --disable-ane)."),
          "the split was not set up and logged with both contexts: " + ran.log);
}

// The context is the largest split's, whatever the start or its finish makes of the split.
TEST(DeterministicContext) {
  const auto noGain = [] {
    Timings timings = measured();
    timings.gpuAlone = 14.0;
    return timings;
  };
  const auto slowChunks = [](AneFfn::Shares, bool) { return preparedSplit(true, 21.0); };
  const auto fails = [](AneFfn::Shares, bool) -> AneFfnPrepared { throw std::runtime_error("an evaluation failed"); };
  const Calibration nine{9, 700, {{{512, 5.0}, {2048, 20.0}}}};
  const uint32_t most = Fake{}.largestSplitContext();
  require(most && most < contextWith(Fake{}.bytes(1)), "the largest split holds no less context");
  struct Case {
    Fake fake;
    AneSplitSetting setting;
  };
  std::vector<Case> cases(9);
  cases[1].fake.stored = nine;
  cases[2].fake.time = noGain;
  cases[3].fake.prepare = slowChunks;
  cases[4].fake.time = []() -> Timings { throw std::runtime_error("calibration timings are not usable"); };
  cases[5].fake.prepare = fails;
  cases[6].setting = {.given = AneSplitSetting::Given{0.2}};
  cases[7].fake.stored = nine;
  cases[7].fake.prepare = fails;
  cases[8].fake.stored = Calibration{.refusals = Calibration::kRefusals};
  const auto split = [](uint32_t aneUnits) { return contextWith(Fake{}.bytes(aneUnits)); };
  const std::array<std::pair<Kind, uint32_t>, 9> expected{{{Kind::Split, most},
                                                            {Kind::Split, most},
                                                            {Kind::NoGain, most},
                                                            {Kind::NoGain, most},
                                                            {Kind::Unavailable, most},
                                                            {Kind::Unavailable, most},
                                                            {Kind::Split, split(7)},
                                                            {Kind::Unavailable, most},
                                                            {Kind::Unavailable, contextWith(0)}}};
  for (size_t index = 0; index < cases.size(); ++index) {
    Case &test = cases[index];
    const auto &[kind, context] = expected[index];
    const Ran ran = run(test.fake, test.setting);
    const AneSplitOutcome &outcome = ran.outcome();
    const AneSplitStart &start = ran.started.start;
    const bool named = has(ran.log, "; context " + grouped(context) + " tokens (" + grouped(contextWith(0)) +
                                        " with --disable-ane)");
    require(outcome.kind == kind && outcome.context == context && outcome.contextWithout == contextWith(0) &&
                start.outcome.context == context && (!start.plan || start.plan->maximumContextTokens() == context) &&
                start.plan.has_value() == (context != contextWith(0)) && named == (context != contextWith(0)),
            "start " + std::to_string(index) + " did not serve the largest split's context: " + ran.log);
  }
  // The start after a calibration that found no gain calibrates again, at the largest split's context.
  Fake &found = cases[2].fake;
  const Ran after = run(found);
  require(after.outcome().kind == Kind::NoGain && after.finished && found.timings == 2 && !found.remembered &&
              after.outcome().context == most && after.started.start.plan,
          "the start after a calibration of no gain did not calibrate again at the split's context: " + after.log);
  Fake fake;
  const uint32_t first = run(fake).outcome().context;
  const Ran again = run(fake);
  require(fake.prepared == std::pair(8u, false) && again.outcome().context == first,
          "a start that took the remembered calibration served another context");
  // The log does not name a context that was asked for.
  fake = {};
  const Ran ran = run(fake, {}, {4096});
  require(ran.outcome().kind == Kind::Split && ran.started.start.plan->maximumContextTokens() >= 4096 &&
              !has(ran.log, "with --disable-ane"),
          "a start given --max-context named the automatic context");
}

// The split takes at most the units whose plan holds --max-context.
TEST(ExplicitContext) {
  Fake fake;
  const uint32_t context = contextWith(fake.bytes(5));
  const Ran ran = run(fake, {}, {context});
  require(ran.outcome().kind == Kind::Split && fake.prepared == std::pair(5u, true) && fake.remembered &&
              fake.remembered->aneUnits == 5 && fake.recalled == 5u && fake.rememberedMost == 5u &&
              fake.timedMost == 5u && ran.started.start.plan &&
              ran.started.start.plan->maximumContextTokens() >= context &&
              !has(ran.log, "with --disable-ane"),
          "the split took more units than the plan holds with the context asked for");
}

// A relaunch holds the context the server's first engine served, its split at most the units whose plan holds that.
TEST(RelaunchContext) {
  const auto relaunch = [](uint32_t context) { return RequestedContext{.tokens = context, .relaunch = true}; };
  const auto mostHolding = [](uint32_t context) {
    uint32_t aneUnits = 33;
    while (aneUnits && contextWith(Fake{}.bytes(aneUnits)) < context) --aneUnits;
    return aneUnits;
  };
  const auto relaunched = [](const Ran &ran, uint32_t context) {
    return ran.outcome().kind == Kind::Split && ran.started.start.plan &&
           ran.started.start.plan->maximumContextTokens() >= context && !has(ran.log, "with --disable-ane") &&
           !has(ran.log, "--max-context");
  };
  // A calibration made anew chooses 15 units at the first engine's context.
  Fake fake;
  const uint32_t first = run(fake).outcome().context;
  fake = {};
  fake.time = m5Pro;
  Fake automatic = fake;
  require(first == fake.largestSplitContext() && run(automatic).outcome().context == first &&
              automatic.remembered && automatic.remembered->aneUnits == 15,
          "a calibration made anew changed the automatic context");
  Ran ran = run(fake, {}, relaunch(first));
  require(relaunched(ran, first) && fake.timings == 1 && fake.recalled == mostHolding(first) &&
              ran.started.start.maxAneUnits == mostHolding(first) && fake.prepared &&
              fake.prepared->first <= mostHolding(first) && fake.rememberedMost == mostHolding(first),
          "a relaunch did not hold the first engine's context: " + ran.log);
  // The first engine's calibration failed, at the same context.
  fake = {};
  fake.time = []() -> Timings { throw std::runtime_error("calibration timings are not usable"); };
  const uint32_t failed = run(fake).outcome().context;
  fake = {};
  require(failed == fake.largestSplitContext(), "a calibration that failed changed the automatic context");
  ran = run(fake, {}, relaunch(failed));
  require(relaunched(ran, failed) && fake.prepared == std::pair(8u, true),
          "a relaunch did not hold the first engine's context after its calibration failed: " + ran.log);
  // The first engine served the GPU alone's context, which no split leaves.
  fake = {};
  const uint32_t without = contextWith(0);
  Started started = start(fake, {}, relaunch(without));
  const std::string reason = "the first engine's context of " + grouped(without) + " tokens cannot be held with it";
  require(started.start.outcome.kind == Kind::Refused && started.start.outcome.reason == reason &&
              started.start.outcome.contextWithout == without && nothingStarted(fake, started) &&
              line(started.log, "Neural Engine FFN split off: " + reason + ".") && !has(started.log, "Warning"),
          "a relaunch's context no split leaves did not leave the GPU alone with a plain line: " + started.log);
  started = start(fake, {}, relaunch(without + 1));
  require(started.start.outcome.kind == Kind::Refused && nothingStarted(fake, started) && started.log.empty() &&
              started.start.outcome.reason == "the GPU alone does not hold the first engine's context of " +
                                                  grouped(without + 1) + " tokens either",
          "a relaunch's context the GPU alone does not hold was logged: " + started.log);
}

// A failure leaves the GPU alone and nothing remembered; cancellation or a backend that stopped serving ends the
// finish.
TEST(Failures) {
  Fake fake;
  fake.time = []() -> Timings { throw std::runtime_error("calibration timings are not usable"); };
  Ran ran = run(fake);
  require(ran.outcome().kind == Kind::Unavailable && ran.finished && !ran.split() && ran.started.start.plan &&
              ran.started.start.plan->breakdown().aneFfnBytes == fake.bytes(fake.largestUnits()) && !fake.prepared &&
              !fake.remembered,
          "a timing that failed did not leave the GPU alone");
  require(has(ran.log, "Warning · Neural Engine FFN split unavailable (calibration timings are not usable); the "
                       "GPU runs the prefill FFN alone; context ") &&
              has(ran.log, " with --disable-ane). --disable-ane silences this line."),
          "a timing that failed did not warn: " + ran.log);
  fake = {};
  fake.prepare = [](AneFfn::Shares, bool) -> AneFfnPrepared {
    throw metal::MetalAllocationError("Metal buffer allocation failed");
  };
  ran = run(fake);
  require(ran.outcome().kind == Kind::Unavailable && !ran.split() && !fake.remembered &&
              has(ran.log, "unavailable (Metal buffer allocation failed)"),
          "a split whose memory Metal refused was not unavailable: " + ran.log);
  // Chunks that were not timed are not read.
  fake.prepare = [](AneFfn::Shares, bool) { return AneFfnPrepared{}; };
  ran = run(fake);
  require(ran.outcome().kind == Kind::Unavailable && !ran.split() && !fake.remembered &&
              has(ran.log, "unavailable (the split's chunks were not timed)"),
          "a split of no chunks timed was not unavailable: " + ran.log);

  bool cancelled = false;
  fake.prepare = [&](AneFfn::Shares, bool) -> AneFfnPrepared {
    cancelled = true;
    throw std::runtime_error("the Metal command was not submitted");
  };
  rejects([&] { static_cast<void>(run(fake, {}, {}, [&] { return cancelled; })); }, "not submitted",
          "a cancelled finish went on");
  fake.prepare = [](AneFfn::Shares, bool) -> AneFfnPrepared { throw ane::Interrupted("the wait was interrupted"); };
  rejects([&] { static_cast<void>(run(fake)); }, "interrupted", "an interrupted wait went on");
  fake.prepare = [&](AneFfn::Shares, bool) -> AneFfnPrepared {
    fake.healthy = false;
    throw std::runtime_error("the backend stopped serving");
  };
  rejects([&] { static_cast<void>(run(fake)); }, "stopped serving", "a finish went on on a backend that stopped");
}

// A command that ran out of GPU memory is CommandMemory at any step, which no start retries; any other failed command
// is Internal.
TEST(ACommandOutOfMemoryIsCommandMemory) {
  using FailureKind = protocol::StartFailureKind;
  for (const bool setup : {false, true}) {
    for (const bool outOfMemory : {true, false}) {
      Fake fake;
      // A failed command stops the backend serving.
      const auto failed = [&] {
        fake.healthy = false;
        return metal::MetalBackendError("Metal command 2 failed: Insufficient Memory", outOfMemory);
      };
      if (setup)
        fake.prepare = [&](AneFfn::Shares, bool) -> AneFfnPrepared { throw failed(); };
      else
        fake.time = [&]() -> Timings { throw failed(); };
      const std::string what = std::string(setup ? "setup" : "calibration") + "'s command that failed " +
                               (outOfMemory ? "for want of GPU memory" : "otherwise");
      try {
        static_cast<void>(run(fake));
        throw std::runtime_error("a start went on after its split's " + what);
      } catch (const metal::MetalBackendError &error) {
        const RuntimeBootstrapReport report =
            RuntimeBootstrapError(RuntimeResourcesError(RuntimeResourceStage::StorageAllocation, error, "budget"))
                .report();
        const FailureKind kind = startFailedEvent(report).kind;
        require(kind == (outOfMemory ? FailureKind::CommandMemory : FailureKind::Internal) &&
                    report.resourceStage == RuntimeResourceStage::StorageAllocation &&
                    report.message == (outOfMemory ? startMemoryRefusal("Metal command 2 failed: Insufficient Memory")
                                                   : "Metal command 2 failed: Insufficient Memory") &&
                    report.budgetDescription == "budget",
                "a start whose split's " + what + " failed as kind " +
                    std::to_string(static_cast<int>(kind)));
        StartupRetryWindow window(supervision::kStartRetryWindow);
        require(!window.retryUntil(report, StartupRetryWindow::Clock::now()),
                "a start whose split's " + what + " was retried in-process");
      }
    }
  }
  for (const bool outOfMemory : {true, false}) {
    const RuntimeBootstrapReport report =
        RuntimeBootstrapError(RuntimeResourcesError(RuntimeResourceStage::ModelLoading,
                                                    metal::MetalBackendError("Metal command 1 failed", outOfMemory)))
            .report();
    require(startFailedEvent(report).kind == (outOfMemory ? FailureKind::CommandMemory : FailureKind::Internal),
            std::string("a load whose command failed ") + (outOfMemory ? "for want of GPU memory" : "otherwise") +
                " was not classed by it");
  }
  const RuntimeBootstrapReport refused =
      RuntimeBootstrapError(RuntimeResourcesError(RuntimeResourceStage::ModelLoading,
                                                  "the target's safetensors header is truncated"))
          .report();
  require(startFailedEvent(refused).kind == FailureKind::Model, "a load the loader refused was not Model");
}

// No gain remembers nothing: one start beside other work must not decide for every later one.
TEST(NoGain) {
  Fake fake;
  fake.time = [] {
    Timings timings = measured();
    timings.gpuAlone = 14.5;
    return timings;
  };
  Ran ran = run(fake);
  require(ran.outcome().kind == Kind::NoGain && !fake.prepared && !fake.remembered && !ran.split() &&
              has(ran.log, "The GPU runs the prefill FFN alone: no Neural Engine split beats its 14.5 ms per "
                           "2048-row FFN layer by enough (calibrated in ") &&
              has(ran.log, "; the next start calibrates again)"),
          "a share predicted to gain too little split, or was remembered: " + ran.log);
  ran = run(fake);
  require(ran.outcome().kind == Kind::NoGain && ran.finished && fake.timings == 2 && !fake.remembered &&
              ran.outcome().context == fake.largestSplitContext() && ran.started.start.plan,
          "the start after a calibration of no gain did not calibrate again at the plan's context: " + ran.log);
  fake = {};
  fake.prepare = [](AneFfn::Shares, bool) { return preparedSplit(true, 21.0); };
  ran = run(fake);
  require(ran.outcome().kind == Kind::NoGain && fake.preparedUnits == std::vector{8u} && !fake.remembered &&
              !ran.split() &&
              has(ran.log, "no chunk of the Neural Engine split beats it by enough, 21.0 ms per 2048-row FFN "
                           "layer against 20.0 on the GPU alone (calibrated in "),
          "a split of no chunk that gains split: " + ran.log);
}

// The mixer is the prefill's milliseconds a layer less the GPU alone's FFN layer, and none where that is less.
TEST(TheMixerComesFromThePrefill) {
  Fake fake;
  Started started = start(fake);
  Finished finished = finish(fake, started, (18.990 + 10.0) * 64);
  require(finished.finished.outcome.kind == Kind::Split &&
              fake.preparations == std::vector<Preparation>{{8, 4, 512, 1024, true}} && fake.remembered &&
              fake.remembered->aneUnits == 8 && fake.remembered->twoStepUnits == 4 &&
              near(fake.remembered->mixer, remembered(10.0)) &&
              has(finished.log, "Neural Engine FFN split at share 0.24 for chunks of 553 rows or more and 0.12 in two "
                                "steps from 1024 rows: 8.0 ms per 1024-row FFN layer against 10.0 on the GPU alone; "
                                "two steps ") &&
              has(finished.log, " ms per 2048-row layer by the fit against 29.0, 2.5% from the GPU alone"),
          "a prefill of a 10 ms mixer did not take two steps: " + text(fake.preparations) + finished.log);
  fake = {};
  started = start(fake);
  finished = finish(fake, started, (18.990 + 2.0) * 64);
  require(finished.finished.outcome.kind == Kind::Split &&
              fake.preparations == std::vector<Preparation>{{8, 0, 512, 0, true}} && fake.remembered &&
              !fake.remembered->twoStepUnits && near(fake.remembered->mixer, remembered(2.0)) &&
              !has(finished.log, "two steps"),
          "a prefill of a 2 ms mixer took two steps: " + text(fake.preparations) + finished.log);
  fake = {};
  fake.layers = 32;
  started = start(fake);
  finished = finish(fake, started, (18.990 + 2.0) * 64);
  require(finished.finished.outcome.kind == Kind::Split && fake.remembered && fake.remembered->twoStepUnits &&
              near(fake.remembered->mixer, remembered(2 * (18.990 + 2.0) - 18.990)),
          "the prefill was not taken over the model's layers: " + text(fake.preparations));
  // A mixer of none still prices two steps by their half step.
  fake = {};
  started = start(fake);
  finished = finish(fake, started, 18.990 * 64 / 2);
  require(finished.finished.outcome.kind == Kind::Split &&
              fake.preparations == std::vector<Preparation>{{8, 0, 512, 0, true}} && fake.remembered &&
              fake.remembered->mixer == 0.0 && !fake.remembered->twoStepUnits,
          "a prefill shorter than its FFN layers was a mixer of less than none, or priced two steps as one: " +
              text(fake.preparations) + finished.log);
}

// Two steps take every command from AneFfn::kTwoStepRows, whatever one step's least rows.
TEST(TwoStepsFromFixedRows) {
  require(Fake{}.largestUnits() >= 13, "the plan does not hold the 13 units two steps choose");
  Fake fake;
  fake.time = pipelined;
  fake.mixer = 10.0;
  Ran ran = run(fake);
  require(ran.outcome().kind == Kind::Split &&
              fake.preparations == std::vector<Preparation>{{8, 13, 512, 1024, true}} && fake.remembered &&
              fake.remembered->aneUnits == 8 && fake.remembered->minimumRows == 553 &&
              fake.remembered->twoStepUnits == 13 && near(fake.remembered->mixer, remembered(10.0)) &&
              fake.remembered->gpu[0].rows == 512 && fake.remembered->gpu[1].rows == 2048 &&
              has(ran.log, "at share 0.24 for chunks of 553 rows or more and 0.38 in two steps from 1024 rows: "),
          "two steps were not prepared and remembered from 1024 rows: " + text(fake.preparations) + ran.log);
  fake.preparations.clear();
  ran = run(fake);
  require(ran.outcome().kind == Kind::Split && fake.timings == 1 &&
              fake.preparations == std::vector<Preparation>{{8, 13, 553, 1024, false}} &&
              has(ran.log, "at share 0.24 for chunks of 553 rows or more and 0.38 in two steps from 1024 rows, 2.5% "
                           "from the GPU alone on the Neural Engine's part (set up as calibrated before"),
          "a start did not set up the remembered two steps: " + text(fake.preparations) + ran.log);
  fake = {};
  fake.time = pipelined;
  fake.mixer = 10.0;
  fake.prepare = [](AneFfn::Shares shares, bool timed) {
    AneFfnPrepared prepared;
    if (timed) {
      prepared.chunks = timedChunks(8.0, shares.twoSteps ? AneFfn::kTwoStepRows : AneFfn::kMaximumRows);
      for (ChunkTimings::Function &function : prepared.chunks.functions)
        if (function.rows <= 896) function.split = 2.0 * function.split;
    }
    return prepared;
  };
  ran = run(fake);
  require(ran.outcome().kind == Kind::Split && fake.remembered && fake.remembered->minimumRows == 897 &&
              fake.remembered->twoStepUnits == 13 &&
              has(ran.log, "for chunks of 897 rows or more and 0.38 in two steps from 1024 rows"),
          "one step's least rows of 897 moved two steps' rows: " + ran.log);
  fake.preparations.clear();
  ran = run(fake);
  require(ran.outcome().kind == Kind::Split &&
              fake.preparations == std::vector<Preparation>{{8, 13, 897, 1024, false}},
          "a start did not set up two steps from 1024 rows beside one step from 897: " + text(fake.preparations));
}

// Two steps run only where the Neural Engine holds a command's evaluations in flight (AneFfn::fits): 64 layers, not 65.
TEST(TwoStepsOnlyWhereTheyFit) {
  for (const uint32_t layers : {64u, 65u}) {
    Fake fake;
    fake.layers = layers;
    fake.mixer = 10.0;
    const Ran ran = run(fake);
    const bool two = layers == 64;
    require(ran.outcome().kind == Kind::Split &&
                fake.preparations ==
                    std::vector<Preparation>{two ? Preparation{8, 4, 512, 1024, true} : Preparation{8, 0, 512, 0, true}} &&
                fake.remembered && fake.remembered->twoStepUnits == (two ? 4u : 0u) &&
                near(fake.remembered->mixer, remembered(10.0)) && has(ran.log, "two steps") == two,
            "a model of " + std::to_string(layers) + " layers took two steps " + (two ? "nowhere" : "") + ": " +
                text(fake.preparations) + ran.log);
  }
  Fake fake;
  fake.layers = 65;
  fake.mixer = 10.0;
  fake.prepare = [](AneFfn::Shares, bool timed) {
    AneFfnPrepared prepared;
    if (timed) {
      prepared.chunks = timedChunks(15.5);
      // 1.02 of the GPU alone's 10.742 ms at 1,100 rows is 10.957.
      prepared.chunks.functions[7].split = 10.952;
    }
    return prepared;
  };
  const Ran ran = run(fake);
  require(ran.outcome().kind == Kind::Split && fake.remembered && fake.remembered->minimumRows == 1100 &&
              !fake.remembered->twoStepUnits && has(ran.log, "for chunks of 1100 rows or more: "),
          "one step without two did not take chunks from 1100 rows: " + ran.log);
}

// Each kind of command stands on its own: two steps serve alone where no one-step chunk splits, and are remembered so.
TEST(TwoStepsStandAlone) {
  // Within 1.02 of the GPU alone's 10.0 ms at 1,024 rows, not at 1,023.
  const auto from1024 = [](AneFfn::Shares shares, bool timed) {
    AneFfnPrepared prepared;
    if (!timed) return prepared;
    if (shares.twoSteps) {
      prepared.chunks = timedChunks(10.195, AneFfn::kTwoStepRows);
    } else {
      prepared.chunks = timedChunks(15.5);
      prepared.chunks.functions[8].split = 10.195;
    }
    return prepared;
  };
  const auto splitsNone = [](AneFfn::Shares, bool timed) { return preparedSplit(timed, 11.0, AneFfn::kTwoStepRows); };
  for (const bool none : {false, true}) {
    Fake fake;
    fake.mixer = 10.0;
    if (none) fake.prepare = splitsNone;
    else
      fake.prepare = [&](AneFfn::Shares shares, bool timed) {
        AneFfnPrepared prepared = from1024(shares, timed);
        prepared.verified = {0.025, 100.0};
        return prepared;
      };
    const std::string form = none ? "none of whose one-step chunks splits" : "whose one step splits from 1024 rows";
    Ran ran = run(fake);
    require(ran.outcome().kind == Kind::Split &&
                fake.preparations == std::vector<Preparation>{{8, 4, 512, 1024, true}} && fake.remembered &&
                fake.remembered->aneUnits == 8 && !fake.remembered->minimumRows &&
                fake.remembered->twoStepUnits == 4 && near(fake.remembered->mixer, remembered(10.0)) &&
                has(ran.log, std::string("Neural Engine FFN split at share 0.12 in two steps from 1024 rows: ") +
                                 (none ? "11.0" : "10.2") + " ms per 1024-row FFN layer against 10.0 on the GPU "
                                                            "alone; two steps "),
            "a split of both shares " + form + " did not serve two steps alone: " + text(fake.preparations) + ran.log);
    fake.preparations.clear();
    ran = run(fake);
    require(ran.outcome().kind == Kind::Split && fake.timings == 1 &&
                fake.preparations == std::vector<Preparation>{{8, 4, 0, 1024, false}} &&
                has(ran.log, "Neural Engine FFN split at share 0.12 in two steps from 1024 rows, 2.5% from the GPU "
                             "alone on the Neural Engine's part (set up as calibrated before"),
            "a start did not set up the remembered two steps alone: " + text(fake.preparations) + ran.log);
    fake.mixer = 5.0;
    ran = run(fake);
    require(fake.timings == 2 && has(ran.log, "taken on a busier Mac (its mixer 10.0 ms, 6.0 now); the start "
                                              "calibrates it again."),
            "a busier record of two steps alone was not calibrated again: " + ran.log);
  }
  // Where one step's fit chooses no units, two steps' name the program.
  {
    Fake fake;
    fake.mixer = 10.0;
    fake.time = [] { return Timings{{14.0 / 34, 14.0, 23.484}, {27.0 / 34, 5.033, 56.0}, 18.990, 12.0}; };
    fake.prepare = splitsNone;
    const Ran ran = run(fake);
    require(ran.outcome().kind == Kind::Split && fake.preparations.size() == 1 &&
                fake.preparations.front().oneStep == fake.preparations.front().twoSteps && fake.remembered &&
                fake.remembered->aneUnits == fake.preparations.front().twoSteps && !fake.remembered->minimumRows &&
                fake.remembered->twoStepUnits == fake.preparations.front().twoSteps &&
                has(ran.log, " in two steps from 1024 rows: 11.0 ms per 1024-row FFN layer"),
            "a split whose one-step fit chose no units did not serve two steps alone: " + text(fake.preparations) +
                ran.log);
  }
  Fake fake;
  fake.prepare = splitsNone;
  Ran ran = run(fake);
  require(ran.outcome().kind == Kind::NoGain && !fake.remembered &&
              has(ran.log, "The GPU runs the prefill FFN alone: no chunk of the Neural Engine split beats it by "
                           "enough, 11.0 ms per 1024-row FFN layer against 10.0 on the GPU alone (calibrated in "),
          "a split that gains in neither kind split: " + ran.log);
  fake = {};
  fake.layers = 65;
  fake.mixer = 10.0;
  fake.prepare = from1024;
  ran = run(fake);
  require(ran.outcome().kind == Kind::Split && fake.remembered && fake.remembered->minimumRows == 1024 &&
              !fake.remembered->twoStepUnits && has(ran.log, "for chunks of 1024 rows or more: "),
          "a split of one share did not take chunks from 1024 rows: " + ran.log);
}

// The chosen units' full chunk, timed on the fit's layers, refits the bandwidth; the refitted split serves where it
// takes no chunk longer.
TEST(RefitMovesTheChoice) {
  Fake fake = refitted();
  fake.prepare = [](AneFfn::Shares shares, bool timed) {
    return preparedSplit(timed, shares.oneStep == 6 ? 13.84 : 13.55);
  };
  Ran ran = run(fake);
  require(ran.outcome().kind == Kind::Split && fake.timings == 1 && fake.timedUnits == std::vector{6u} &&
              fake.preparations == std::vector<Preparation>{{6, 0, 512, 0, true}, {7, 0, 512, 0, true}} &&
              fake.remembered && fake.remembered->aneUnits == 7 && fake.remembered->minimumRows == 553 &&
              has(ran.log, "Neural Engine FFN split at share 0.21 for chunks of 553 rows or more: 13.6 ms per "
                           "2048-row FFN layer against 20.0 on the GPU alone"),
          "the refitted choice of 7 units did not serve: " + text(fake.preparations) + ran.log);
  // Seven units split chunks from 603 rows, not six's 553, so six serve, prepared again.
  fake = refitted();
  fake.prepare = sevenSplitsLess;
  ran = run(fake);
  require(ran.outcome().kind == Kind::Split &&
              fake.preparations ==
                  std::vector<Preparation>{{6, 0, 512, 0, true}, {7, 0, 512, 0, true}, {6, 0, 512, 0, false}} &&
              fake.prepared == std::pair(6u, false) && fake.remembered && fake.remembered->aneUnits == 6 &&
              fake.remembered->minimumRows == 553 &&
              has(ran.log, "Neural Engine FFN split at share 0.18 for chunks of 553 rows or more: 13.8 ms per "
                           "2048-row FFN layer against 20.0 on the GPU alone"),
          "a refitted choice that took chunks longer served: " + text(fake.preparations) + ran.log);
  fake.preparedUnits.clear();
  fake.stored.reset();
  fake.time = measured;
  fake.timeAt = [](uint32_t) { return 15.5; };
  ran = run(fake);
  require(ran.outcome().kind == Kind::Split && fake.preparedUnits == std::vector{8u} && fake.remembered &&
              fake.remembered->aneUnits == 8,
          "a choice its refitted model keeps was prepared again");
  // The first layers' chunks would choose 7 where the fit's layers keep 6, and the other way about.
  for (const bool fitLayersMove : {false, true}) {
    fake = {};
    fake.time = [] { return refitting(); };
    fake.timeAt = [=](uint32_t) { return fitLayersMove ? 13.84 : 13.19; };
    fake.prepare = [=](AneFfn::Shares shares, bool timed) {
      return preparedSplit(timed, shares.oneStep == 6 ? (fitLayersMove ? 13.19 : 13.84) : 13.0);
    };
    ran = run(fake);
    require(ran.outcome().kind == Kind::Split &&
                fake.preparedUnits == (fitLayersMove ? std::vector{6u, 7u} : std::vector{6u}) && fake.remembered &&
                fake.remembered->aneUnits == (fitLayersMove ? 7u : 6u),
            "the first layers' chunks, not the split timed on the fit's layers, refitted the choice: " + ran.log);
  }
  // A refit whose split cannot be timed leaves the first units.
  fake = {};
  fake.time = [] { return refitting(); };
  fake.timeAt = [](uint32_t) -> double { throw std::runtime_error("the Neural Engine refused the program"); };
  fake.prepare = [](AneFfn::Shares, bool timed) { return preparedSplit(timed, 13.84); };
  ran = run(fake);
  require(ran.outcome().kind == Kind::Split && fake.preparedUnits == std::vector{6u} && fake.remembered &&
              fake.remembered->aneUnits == 6 &&
              has(ran.log, "refitted share was not found (the Neural Engine refused the program); its first "
                           "share serves"),
          "a refit whose split could not be timed did not leave the first units to serve: " + ran.log);
}

// The refit moves one step's units in the one program of both shares.
TEST(TheRefitKeepsBothShares) {
  for (const bool slower : {false, true}) {
    Fake fake;
    fake.time = [] { return refitting(23.017); };
    fake.mixer = 10.0;
    fake.timeAt = [](uint32_t) { return 13.84; };
    fake.prepare = [=](AneFfn::Shares shares, bool timed) {
      AneFfnPrepared prepared;
      if (timed) {
        prepared.chunks = timedChunks(shares.oneStep == 6 ? 8.0 : 7.9, AneFfn::kTwoStepRows);
        // Splits chunks from 603 rows, not 553.
        if (slower && shares.oneStep == 7) prepared.chunks.functions[3].split = 6.0;
      }
      prepared.verified = {0.025, 100.0};
      return prepared;
    };
    const Ran ran = run(fake);
    std::vector<Preparation> expected{{6, 11, 512, 1024, true}, {7, 11, 512, 1024, true}};
    if (slower) expected.push_back({6, 11, 512, 1024, false});
    require(ran.outcome().kind == Kind::Split && fake.preparations == expected && fake.remembered &&
                fake.remembered->aneUnits == (slower ? 6u : 7u) && fake.remembered->twoStepUnits == 11 &&
                fake.remembered->minimumRows == 553 &&
                has(ran.log, std::string("at share ") + (slower ? "0.18" : "0.21") +
                                 " for chunks of 553 rows or more and 0.32 in two steps from 1024 rows: "),
            std::string("the refit's ") + (slower ? "first split" : "candidate") +
                " was not prepared at both shares: " + text(fake.preparations) + ran.log);
  }
}

// A refitted split that cannot be prepared leaves the first, prepared again; a stopped backend or a cancel ends the
// finish.
TEST(ARefittedSplitThatFailsKeepsTheFirst) {
  Fake fake = refitted();
  fake.prepare = [](AneFfn::Shares shares, bool timed) {
    if (shares.oneStep == 7) throw std::runtime_error("the Neural Engine refused the program of 7 units");
    return preparedSplit(timed, 13.84);
  };
  const Ran ran = run(fake);
  require(ran.outcome().kind == Kind::Split &&
              fake.preparations ==
                  std::vector<Preparation>{{6, 0, 512, 0, true}, {7, 0, 512, 0, true}, {6, 0, 512, 0, false}} &&
              fake.prepared == std::pair(6u, false) && fake.remembered && fake.remembered->aneUnits == 6 &&
              fake.remembered->minimumRows == 553 &&
              has(ran.log, "refitted share was not prepared (the Neural Engine refused the program of 7 units); "
                           "its first share serves") &&
              has(ran.log, "Neural Engine FFN split at share 0.18 for chunks of 553 rows or more: 13.8 ms per "
                           "2048-row FFN layer against 20.0 on the GPU alone"),
          "a refitted split that failed to prepare did not leave the first to serve: " + ran.log);
  fake = refitted();
  fake.prepare = [&](AneFfn::Shares shares, bool timed) {
    if (shares.oneStep == 7) {
      fake.healthy = false;
      throw std::runtime_error("the backend stopped serving");
    }
    return preparedSplit(timed, 13.84);
  };
  rejects([&] { static_cast<void>(run(fake)); }, "stopped serving",
          "a finish went on past a refitted split's failure on a backend that stopped");
  fake = refitted();
  bool cancelled = false;
  fake.prepare = [&](AneFfn::Shares shares, bool timed) {
    if (shares.oneStep == 7) {
      cancelled = true;
      throw std::runtime_error("ANE program was not submitted");
    }
    return preparedSplit(timed, 13.84);
  };
  rejects([&] { static_cast<void>(run(fake, {}, {}, [&] { return cancelled; })); }, "not submitted",
          "a cancelled finish went on past a refitted split's failure");
}

// A first split that does not prepare again leaves the GPU alone to this start, and its calibration to the next.
TEST(AFirstSplitThatDoesNotPrepareAgainIsRemembered) {
  Fake fake = refitted();
  uint32_t preparedSix = 0;
  fake.prepare = [&](AneFfn::Shares shares, bool timed) {
    if (shares.oneStep == 6 && ++preparedSix == 2)
      throw std::runtime_error("the Neural Engine refused the program of 6 units");
    return sevenSplitsLess(shares, timed);
  };
  Ran ran = run(fake);
  require(ran.outcome().kind == Kind::Unavailable && !ran.split() && fake.preparedUnits == std::vector{6u, 7u, 6u} &&
              fake.remembered && fake.remembered->aneUnits == 6 && fake.remembered->minimumRows == 553 &&
              ran.outcome().context == fake.largestSplitContext() &&
              has(ran.log, "its calibrated share's split was not prepared again: the Neural Engine refused the "
                           "program of 6 units; the next start sets it up as calibrated"),
          "a first split that did not prepare again left nothing remembered: " + ran.log);
  ran = run(fake);
  require(ran.outcome().kind == Kind::Split && fake.timings == 1 && fake.prepared == std::pair(6u, false) &&
              has(ran.log, "set up as calibrated before"),
          "the next start did not set up the remembered first units: " + ran.log);
}

// The second refusal in a row leaves the GPU alone until the calibration's key changes; the log says what the next
// start does.
TEST(ARefusedSplitIsNotCalibratedInALoop) {
  const auto refusedUntimed = [](AneFfn::Shares shares, bool timed) {
    if (!timed)
      throw ane::Refused("ANE load failed: the Neural Engine refused the program of " +
                         std::to_string(shares.oneStep) + " units");
    return sevenSplitsLess(shares, true);
  };
  Fake fake = refitted();
  fake.prepare = refusedUntimed;
  Ran ran = run(fake);
  require(ran.outcome().kind == Kind::Unavailable && fake.stored && fake.stored->aneUnits == 6 &&
              fake.stored->refusals == 1 &&
              has(ran.log, "refused the program of 6 units; the next start sets it up as calibrated"),
          "a calibration whose first split was refused again was not kept with the refusal: " + ran.log);
  ran = run(fake);
  require(ran.outcome().kind == Kind::Unavailable && fake.stored && !fake.stored->aneUnits &&
              fake.stored->refusals == 2 && has(ran.log, std::string("refused the program of 6 units; ") + kLeft.data()),
          "a split refused twice did not leave the GPU alone: " + ran.log);
  for (int later = 0; later < 2; ++later) {
    fake.preparedUnits.clear();
    ran = run(fake);
    require(ran.outcome().kind == Kind::Unavailable && !ran.finished && fake.timings == 1 &&
                fake.preparedUnits.empty() && ran.outcome().context == contextWith(0) &&
                has(ran.log, std::string("the Neural Engine refused its split twice in a row; ") + kLeft.data()),
            "a start after a split refused twice calibrated or set a split up: " + ran.log);
  }

  fake = {};
  fake.prepare = [](AneFfn::Shares, bool) -> AneFfnPrepared { throw ane::Refused("ANE load failed"); };
  ran = run(fake);
  require(ran.outcome().kind == Kind::Unavailable && fake.stored && fake.stored->refusals == 1 &&
              has(ran.log, "ANE load failed; the next start calibrates again"),
          "a split refused while it was calibrated was not counted: " + ran.log);
  ran = run(fake);
  ran = run(fake);
  require(fake.timings == 2 && fake.stored && fake.stored->refusals == 2 &&
              has(ran.log, std::string("the Neural Engine refused its split twice in a row; ") + kLeft.data()),
          "a split refused each time it was calibrated was calibrated more than twice: " + ran.log);

  fake = {};
  fake.time = []() -> Timings { throw ane::Refused("ANE FFN split of 2048 rows failed (an evaluation failed)"); };
  for (const uint32_t refusals : {1u, 2u}) {
    ran = run(fake);
    require(ran.outcome().kind == Kind::Unavailable && fake.timings == refusals && fake.stored &&
                fake.stored->refusals == refusals,
            "a refusal in calibration's timings was not counted: " + ran.log);
  }
  ran = run(fake);
  require(ran.outcome().kind == Kind::Unavailable && !ran.finished && fake.timings == 2 &&
              ran.outcome().context == contextWith(0) && has(ran.log, kLeft),
          "a split refused in calibration's timings twice in a row did not leave the GPU alone: " + ran.log);
}

// A split that serves clears the refusals its record counts.
TEST(RefusalsCountInARow) {
  const std::array<ChunkTimings::Gpu, 2> gpu{{{512, 5.0}, {2048, 20.0}}};
  Fake fake;
  fake.stored = Calibration{9, 700, gpu};
  fake.prepare = [](AneFfn::Shares shares, bool timed) -> AneFfnPrepared {
    if (shares.oneStep == 9) throw ane::Refused("ANE compilation failed");
    return Fake{}.prepare(shares, timed);
  };
  fake.keeps = false;
  Ran ran = run(fake);
  require(ran.outcome().kind == Kind::Unavailable && fake.stored && fake.stored->aneUnits == 9 &&
              has(ran.log, "ANE compilation failed; the next start sets it up as calibrated"),
          "a refusal that could not be remembered said the next start would not set the split up: " + ran.log);
  fake.keeps = true;
  ran = run(fake);
  require(ran.outcome().kind == Kind::Unavailable && fake.stored && !fake.stored->aneUnits &&
              fake.stored->refusals == 1 && has(ran.log, "ANE compilation failed; the next start calibrates again"),
          "a remembered split refused once was not left to calibrate again: " + ran.log);
  ran = run(fake);
  require(ran.outcome().kind == Kind::Split && fake.timings == 1 && fake.stored && fake.stored->aneUnits == 8 &&
              !fake.stored->refusals,
          "a split calibrated again after a refusal kept the refusal while it served: " + ran.log);
  fake.prepare = [](AneFfn::Shares, bool) -> AneFfnPrepared { throw ane::Refused("ANE load failed"); };
  ran = run(fake);
  require(ran.outcome().kind == Kind::Unavailable && fake.stored && !fake.stored->aneUnits &&
              fake.stored->refusals == 1 && has(ran.log, "ANE load failed; the next start calibrates again"),
          "a refusal after a split that served did not leave the next start to calibrate: " + ran.log);
  ran = run(fake);
  require(ran.outcome().kind == Kind::Unavailable && fake.timings == 2 && fake.stored && fake.stored->refusals == 2 &&
              has(ran.log, std::string("ANE load failed; ") + kLeft.data()),
          "a split refused twice in a row after one that served did not leave the GPU alone: " + ran.log);

  fake = {};
  fake.stored = Calibration{6, 553, gpu, 1};
  ran = run(fake);
  require(ran.outcome().kind == Kind::Split && !fake.timings && fake.remembered && fake.remembered->aneUnits == 6 &&
              fake.remembered->minimumRows == 553 && !fake.remembered->refusals,
          "a remembered split kept with a refusal kept it while it served: " + ran.log);
  fake.prepare = [](AneFfn::Shares, bool) -> AneFfnPrepared { throw ane::Refused("ANE load failed"); };
  ran = run(fake);
  require(ran.outcome().kind == Kind::Unavailable && fake.stored && !fake.stored->aneUnits &&
              fake.stored->refusals == 1 && has(ran.log, "ANE load failed; the next start calibrates again"),
          "a refusal after a remembered split that served did not leave the next start to calibrate: " + ran.log);
}

// A failure other than a refusal, as an arena refused under memory pressure, keeps the calibration.
TEST(AFailureThatIsNotARefusalKeepsTheCalibration) {
  const std::array<ChunkTimings::Gpu, 2> gpu{{{512, 5.0}, {2048, 20.0}}};
  Fake fake;
  fake.stored = Calibration{9, 700, gpu};
  fake.prepare = [](AneFfn::Shares, bool) -> AneFfnPrepared {
    throw metal::MetalAllocationError("the prefill arena was not allocated", metal::AllocationFailure::DriverRejected);
  };
  Ran ran = run(fake);
  require(ran.outcome().kind == Kind::Unavailable && !ran.split() && fake.stored && fake.stored->aneUnits == 9 &&
              fake.stored->minimumRows == 700 && !fake.stored->refusals &&
              has(ran.log, "its remembered share's split was not prepared: the prefill arena was not allocated; "
                           "the next start sets it up as calibrated"),
          "a remembered split that failed for another reason than a refusal lost its calibration: " + ran.log);
  fake.prepare = Fake{}.prepare;
  ran = run(fake);
  require(ran.outcome().kind == Kind::Split && !fake.timings && fake.prepared == std::pair(9u, false),
          "the start after a failure that was not a refusal did not set the calibration up: " + ran.log);
}

// A remembered split is prepared untimed; a record the plan or the rows do not hold is calibrated again.
TEST(Remembered) {
  const std::array<ChunkTimings::Gpu, 2> gpu{{{512, 5.0}, {2048, 20.0}}};
  Fake fake;
  fake.stored = Calibration{9, 700, gpu};
  const Started started = start(fake);
  require(started.start.outcome.kind == Kind::Pending && !fake.prepared && !fake.timings && started.log.empty(),
          "a start set the remembered split up before its runtime's prefill: " + started.log);
  const Finished finished = finish(fake, started, prefillMilliseconds(fake, started.start));
  require(finished.finished.outcome.kind == Kind::Split && !fake.timings &&
              fake.preparations == std::vector<Preparation>{{9, 0, 700, 0, false}} && !fake.remembered &&
              fake.recalled && settingUpFirst(finished.log) &&
              has(finished.log, "Neural Engine FFN split at share 0.26 for chunks of 700 rows or more, 2.5% from the "
                                "GPU alone on the Neural Engine's part (set up as calibrated before"),
          "the remembered calibration was not taken: " + finished.log);
  // Of both kinds, and at the edges of the rows a record may hold.
  for (const Calibration &record : {Calibration{9, 700, gpu, 0, 4, 2.0}, Calibration{9, 1023, gpu, 0, 4, 2.0},
                                    Calibration{9, AneFfn::kMaximumRows, gpu}}) {
    fake = {};
    fake.stored = record;
    const Ran ran = run(fake);
    require(ran.outcome().kind == Kind::Split && !fake.timings && !fake.remembered &&
                fake.preparations ==
                    std::vector<Preparation>{{9, record.twoStepUnits, record.minimumRows,
                                              record.twoStepUnits ? AneFfn::kTwoStepRows : 0, false}} &&
                has(ran.log, "for chunks of " + std::to_string(record.minimumRows) + " rows or more" +
                                 (record.twoStepUnits ? " and 0.12 in two steps from 1024 rows, " : ", ")),
            "the remembered calibration " + record.text() + " was not taken: " + text(fake.preparations) + ran.log);
  }
  fake = {};
  fake.stored = Calibration{9, 0, gpu, 0, 4, 2.0};
  Ran alone = run(fake);
  require(alone.outcome().kind == Kind::Split && !fake.timings && !fake.remembered &&
              fake.preparations == std::vector<Preparation>{{9, 4, 0, AneFfn::kTwoStepRows, false}} &&
              has(alone.log, "at share 0.12 in two steps from 1024 rows, 2.5% from the GPU alone"),
          "the remembered two steps alone were not taken: " + text(fake.preparations) + alone.log);
  fake = {};
  fake.stored = Calibration{.refusals = Calibration::kRefusals};
  Ran ran = run(fake);
  require(ran.outcome().kind == Kind::Unavailable && !ran.finished && !fake.timings && !fake.prepared &&
              !fake.remembered && !ran.started.start.plan &&
              has(ran.log, std::string("the Neural Engine refused its split twice in a row; ") + kLeft.data()),
          "a remembered calibration of no split did not leave the GPU alone: " + ran.log);
  for (const Calibration &unusable :
       {Calibration{34, 700, gpu}, Calibration{9, AneFfn::kMinimumRows - 1, gpu},
        Calibration{9, AneFfn::kMaximumRows + 1, gpu}, Calibration{9, AneFfn::kTwoStepRows, gpu, 0, 4, 2.0},
        Calibration{4, 700, gpu, 0, 34, 2.0}, Calibration{9, 0, gpu}}) {
    fake = {};
    fake.stored = unusable;
    const Started pending = start(fake);
    require(pending.start.outcome.kind == Kind::Pending && !pending.start.calibration,
            "a start carried the unusable calibration " + unusable.text());
    const Finished calibrated = finish(fake, pending, prefillMilliseconds(fake, pending.start));
    require(calibrated.finished.outcome.kind == Kind::Split && fake.timings == 1 &&
                fake.prepared == std::pair(8u, true) && fake.remembered && fake.remembered->aneUnits == 8,
            "the remembered calibration " + unusable.text() + " was taken");
  }
}

// A given share is set up by the start, untimed, and neither recalled nor remembered.
TEST(GivenShare) {
  Fake fake;
  Started started = start(fake, {.given = AneSplitSetting::Given{0.2}});
  require(started.start.outcome.kind == Kind::Split && !fake.timings && fake.prepared == std::pair(7u, false) &&
              fake.preparations == std::vector<Preparation>{{7, 7, 512, 1024, false}} && !fake.recalled &&
              !fake.remembered && started.start.plan && started.start.plan->breakdown().aneFfnBytes == fake.bytes(7) &&
              settingUpFirst(started.log) &&
              has(started.log, "Neural Engine FFN split at the given share 0.21 for chunks of 512 rows or more and "
                               "0.21 in two steps from 1024 rows, 2.5% from the GPU alone on the Neural Engine's part"),
          "the given share did not run as given: " + text(fake.preparations) + started.log);
  // Two steps from 1,024 rows whatever the given least rows.
  for (const uint32_t rows : {512u, 832u, 1023u}) {
    fake.preparations.clear();
    started = start(fake, {.given = AneSplitSetting::Given{0.2, rows}});
    require(started.start.outcome.kind == Kind::Split &&
                fake.preparations == std::vector<Preparation>{{7, 7, rows, 1024, false}} &&
                has(started.log, "at the given share 0.21 for chunks of " + std::to_string(rows) +
                                     " rows or more and 0.21 in two steps from 1024 rows,"),
            "the given least chunk did not run as given: " + text(fake.preparations) + started.log);
  }
  for (const AneSplitSetting::Given given :
       {AneSplitSetting::Given{0.0}, AneSplitSetting::Given{1.0}, AneSplitSetting::Given{0.2, AneFfn::kMinimumRows - 1},
        AneSplitSetting::Given{0.2, AneFfn::kTwoStepRows}})
    rejects([&] { static_cast<void>(start(fake, {.given = given})); }, "ANE FFN",
            "a given split of share " + std::to_string(given.share) + " from " + std::to_string(given.minimumRows) +
                " rows ran");
  // 65 layers run one step alone.
  fake = {};
  fake.layers = 65;
  for (const uint32_t rows : {512u, 1024u, AneFfn::kMaximumRows}) {
    fake.preparations.clear();
    started = start(fake, {.given = AneSplitSetting::Given{0.2, rows}});
    require(started.start.outcome.kind == Kind::Split &&
                fake.preparations == std::vector<Preparation>{{7, 0, rows, 0, false}} &&
                has(started.log, "at the given share 0.21 for chunks of " + std::to_string(rows) + " rows or more, ") &&
                !has(started.log, "two steps"),
            "a given split of a model two steps do not fit took them: " + text(fake.preparations) + started.log);
  }
  for (const uint32_t rows : {AneFfn::kMinimumRows - 1, AneFfn::kMaximumRows + 1})
    rejects([&] { static_cast<void>(start(fake, {.given = AneSplitSetting::Given{0.2, rows}})); },
            "ANE FFN split has no function of " + std::to_string(rows) + " rows",
            "a given split of a model two steps do not fit ran from " + std::to_string(rows) + " rows");
  // None calibrates, 0 runs the GPU alone, and least rows need a share.
  const AneSplitSetting calibrated = AneSplitSetting::fromGiven(std::nullopt, std::nullopt),
                      off = AneSplitSetting::fromGiven(0.0, 832), given = AneSplitSetting::fromGiven(0.3, 832);
  require(calibrated.enabled && !calibrated.given && !off.enabled && given.enabled && given.given &&
              given.given->share == 0.3 && given.given->minimumRows == 832 &&
              AneSplitSetting::fromGiven(0.3, std::nullopt).given->minimumRows == AneFfn::kMinimumRows,
          "a dev tool's options did not give their setting");
  rejects([] { static_cast<void>(AneSplitSetting::fromGiven(std::nullopt, 832)); }, "without a share",
          "least rows without a share were taken");
}

// A calibration whose mixer reads more than a tenth longer than this start's was taken on a busier Mac, and is taken
// again.
TEST(ABusierCalibrationIsTakenAgain) {
  const Calibration underLoad{13, 1798, {{{512, 9.5659375}, {2048, 36.9545938}}}, 0, 0, 23.8388789, 36.9545938};
  const auto prefill = [&](const Fake &fake, double mixer) { return (underLoad.gpu[1].milliseconds + mixer) * fake.layers; };
  const auto recalled = [&](double mixer) {
    struct Result {
      Fake fake;
      Started started;
      Finished finished;
    };
    auto result = std::make_unique<Result>();
    result->fake.stored = underLoad;
    result->fake.alone = underLoad.alone;
    result->started = start(result->fake);
    require(pending(result->fake, result->started, result->fake.largestUnits()) && result->started.start.calibration &&
                result->started.start.calibration->minimumRows == 1798,
            "a start that recalled a calibration did not leave it to the finish");
    result->finished = finish(result->fake, result->started, prefill(result->fake, mixer));
    return result;
  };
  // Idle, the mixer reads 19.33 ms beside the record's 36.95.
  const auto idle = recalled(36.9225625 + 19.3630671 - underLoad.gpu[1].milliseconds);
  require(has(idle->finished.log, "The Neural Engine FFN split's calibration was taken on a busier Mac (its mixer 23.8 "
                                  "ms, 19.3 now); the start calibrates it again.") &&
              idle->fake.timings == 1 && idle->fake.remembered && idle->fake.remembered->minimumRows != 1798 &&
              idle->finished.finished.outcome.kind == Kind::Split && has(idle->finished.log, "(calibrated in"),
          "a calibration taken on a busier Mac was not calibrated again: " + idle->finished.log);
  // A tenth of 21.7 is within; of 21.6 past.
  const auto within = recalled(21.7), past = recalled(21.6);
  require(!within->fake.timings && !within->fake.remembered &&
              within->fake.preparations == std::vector<Preparation>{{13, 0, 1798, 0, false}} &&
              has(within->finished.log, "set up as calibrated before, its FFN on the GPU alone 37.0 ms, 37.0 now, its "
                                        "mixer 23.8 ms, 21.7 now") &&
              past->fake.timings == 1 && has(past->finished.log, "busier Mac"),
          "a calibration within a tenth of the start's mixer was not set up, or one past it was");
  // The record's mixer is beside its own GPU alone, or the same prefill would calibrate again at every start.
  Fake same;
  const double samePrefill = (18.990 + 2.0) * same.layers;
  Started first = start(same);
  static_cast<void>(finish(same, first, samePrefill));
  Started second = start(same);
  Finished again = finish(same, second, samePrefill);
  require(same.timings == 1 && again.finished.outcome.kind == Kind::Split &&
              has(again.log, "its mixer 2.0 ms, 2.0 now"),
          "a start whose prefill read as its calibration's calibrated again: " + again.log);
  // A busier start sets the quiet calibration up.
  const auto busier = recalled(30.0);
  require(!busier->fake.timings && !busier->fake.remembered && busier->finished.finished.outcome.kind == Kind::Split &&
              has(busier->finished.log, "its mixer 23.8 ms, 30.0 now"),
          "a busier start dropped a quiet calibration: " + busier->finished.log);
}

// Load on a calibration's FFN that spared its prefill shortens the mixer in between, so a start reads the FFN again,
// and what the check takes the Neural Engine (issue 1531).
TEST(ACalibrationTimedBesideLoadIsTakenAgain) {
  struct Load {
    const char *what;
    double prefill, low, high, chunks, evaluations;
    const char *reading;
  };
  const auto loaded = [](Fake &fake, const Load &load) {
    fake.time = [load] {
      Timings timings = measured();
      timings.low.alone = load.low * 20.0;
      timings.high.alone = timings.gpuAlone = load.high * 20.0;
      return timings;
    };
    fake.alone = load.chunks * 20.0;
    fake.prepare = [load](AneFfn::Shares, bool timed) {
      AneFfnPrepared prepared = preparedSplit(timed, 15.5);
      for (ChunkTimings::Gpu &gpu : prepared.chunks.gpu) gpu.milliseconds *= load.chunks;
      prepared.verified.milliseconds *= load.evaluations;
      return prepared;
    };
  };
  const Load quiet{"none", 1.0, 1.0, 1.0, 1.0, 1.0, ""};
  const auto start = [&](Fake &fake, const Load &load) {
    loaded(fake, load);
    fake.timings = 0;
    fake.remembered.reset();
    return finish(fake, ::start(fake), load.prefill * (20.0 + 10.0) * fake.layers);
  };
  const Load loads[] = {
      {"on the GPU once it had prefilled", 1.0, 1.3, 1.3, 1.3, 1.0, "its FFN on the GPU alone 26.0 ms, 20.0 now"},
      {"while the low share was timed", 1.0, 1.3, 1.0, 1.0, 1.0, "its FFN on the GPU alone 26.0 ms, 20.0 now"},
      {"while the high share was timed", 1.0, 1.0, 1.3, 1.0, 1.0, "its FFN on the GPU alone 26.0 ms, 20.0 now"},
      {"on the GPU all along", 1.3, 1.3, 1.3, 1.3, 1.0, "its mixer 13.0 ms, 10.0 now"},
      {"while it prefilled", 1.3, 1.0, 1.0, 1.0, 1.0, "its mixer 19.0 ms, 10.0 now"},
      {"on the Neural Engine", 1.0, 1.0, 1.0, 1.0, 1.3, "its check on the Neural Engine 130.0 ms, 100.0 now"},
  };
  for (const Load &load : loads) {
    const std::string what = std::string("load ") + load.what + ": ";
    Fake fake;
    static_cast<void>(start(fake, load));
    require(fake.timings == 1 && fake.stored, what + "the first start did not calibrate");
    const Finished next = start(fake, quiet);
    require(fake.timings == 1 && next.finished.outcome.kind == Kind::Split && has(next.log, "(calibrated in") &&
                has(next.log, std::string("calibration was taken on a busier Mac (") + load.reading +
                                  "); the start calibrates it again."),
            what + "a quiet start kept the record: " + next.log);
    // The quiet record stays, also through a start beside the load.
    const Finished again = start(fake, quiet);
    require(!fake.timings && !fake.remembered && again.finished.outcome.kind == Kind::Split,
            what + "a quiet start did not keep a quiet record: " + again.log);
    const Finished beside = start(fake, load);
    require(!fake.timings && !fake.remembered && beside.finished.outcome.kind == Kind::Split,
            what + "a start beside it dropped a quiet record: " + beside.log);
  }
  // The GPU of a warm M6 takes a tenth longer than that of a cool one, for the prefill and the FFN alike.
  {
    Fake cool;
    cool.stored = Calibration{9, 512, {{{512, 11.217}, {2048, 44.041}}}, 0, 13, 19.088, 51.413, 100.0};
    cool.alone = 45.931;
    const Finished kept = finish(cool, ::start(cool), 57.44 * cool.layers);
    require(!cool.timings && !cool.remembered && kept.finished.outcome.kind == Kind::Split,
            "a start on a cooler Mac dropped a quiet record: " + kept.log);
  }
  // The timings of a quiet Mac spread within a tenth.
  Fake fake;
  static_cast<void>(start(fake, quiet));
  const Finished spread = start(fake, {"", 0.92, 0.92, 0.92, 0.92, 0.92, ""});
  require(!fake.timings && spread.finished.outcome.kind == Kind::Split,
          "a record within a tenth of the start's timings was dropped: " + spread.log);
}

// --recalibrate-ane reads no record, and counts refusals from none.
TEST(Recalibrate) {
  for (const Calibration &record :
       {Calibration{9, 700, {{{512, 5.0}, {2048, 20.0}}}}, Calibration{.refusals = Calibration::kRefusals}}) {
    Fake fake;
    fake.stored = record;
    const Ran ran = run(fake, {.recalibrate = true});
    require(!fake.recalled && !ran.started.start.calibration && ran.outcome().kind == Kind::Split &&
                fake.timings == 1 && fake.preparations == std::vector<Preparation>{{8, 0, 512, 0, true}} &&
                fake.stored && fake.stored->aneUnits == 8 && fake.stored->minimumRows == 553 &&
                !fake.stored->refusals && has(ran.log, "(calibrated in "),
            "a start told to calibrate again took the record " + record.text() + ": " + ran.log);
  }
}

// A Neural Engine whose compiler takes no function of more than AneFfn::kMostAneChannels.
void limitCompiler(Fake &fake) {
  const auto refuses = [](uint32_t aneUnits) { return aneUnits * 512 > AneFfn::kMostAneChannels; };
  fake.prepare = [refuses, prepare = fake.prepare](AneFfn::Shares shares, bool timed) {
    if (refuses(shares.most())) throw ane::Refused("ANE compilation failed: CompilationFailure");
    return prepare(shares, timed);
  };
  fake.timeAt = [refuses, timeAt = fake.timeAt](uint32_t aneUnits) {
    if (refuses(aneUnits)) throw ane::Refused("ANE compilation failed: CompilationFailure");
    return timeAt(aneUnits);
  };
}

constexpr std::string_view kLimited =
    "The Neural Engine refused the FFN split's functions of more than 16,384 channels; the split takes 32 of its 34 "
    "units at most.";

// 32 of 34 units of 512 channels, and all but one of fewer.
TEST(LimitedUnits) {
  require(AneFfn::limitedUnits(34) == 32 && AneFfn::kMostAneChannels == 32 * 512 && AneFfn::limitedUnits(33) == 32 &&
              AneFfn::limitedUnits(32) == 31 && AneFfn::limitedUnits(2) == 1 && AneFfn::limitedUnits(100) == 32,
          "the units within the limit");
}

// A split past the limit that is refused is prepared at the most units within it, and counts no refusal.
TEST(ASplitPastTheLimitTakesTheUnitsWithin) {
  const auto mac = [](bool limited) {
    Fake fake;
    fake.unitBytes = 16 * kMiB;
    fake.time = m6;
    fake.mixer = 30.0;
    if (limited) limitCompiler(fake);
    return fake;
  };
  Fake m6Mac = mac(false);
  require(m6Mac.largestUnits() == 33, "the plan does not hold 33 units");
  Ran ran = run(m6Mac);
  require(ran.outcome().kind == Kind::Split &&
              m6Mac.preparations == std::vector<Preparation>{{26, 33, 512, 1024, true}} && m6Mac.remembered &&
              m6Mac.remembered->aneUnits == 26 && m6Mac.remembered->twoStepUnits == 33 && !has(ran.log, "refused") &&
              has(ran.log, "at share 0.76 for chunks of 553 rows or more and 0.97 in two steps from 1024 rows: "),
          "the M6 did not serve the 33 units of two steps its timings choose: " + text(m6Mac.preparations) + ran.log);
  Fake limited = mac(true);
  ran = run(limited);
  const Preparation served = limited.preparations.back();
  require(ran.outcome().kind == Kind::Split &&
              limited.preparations ==
                  std::vector<Preparation>{{26, 33, 512, 1024, true}, {26, 32, 512, 1024, true}} &&
              limited.remembered && limited.remembered->aneUnits == 26 && limited.remembered->twoStepUnits == 32 &&
              !limited.remembered->refusals && has(ran.log, kLimited) &&
              ran.log.find(kLimited) == ran.log.rfind(kLimited) &&
              has(ran.log, "at share 0.76 for chunks of 553 rows or more and 0.94 in two steps from 1024 rows: "),
          "a split refused past the limit did not serve the units within it: " + text(limited.preparations) + ran.log);
  // A later start as quiet as the record.
  limited.preparations.clear();
  limited.mixer = limited.remembered->mixer;
  limited.alone = limited.remembered->alone;
  ran = run(limited);
  require(ran.outcome().kind == Kind::Split && limited.timings == 1 &&
              limited.preparations == std::vector<Preparation>{{26, 32, 553, 1024, false}} && !has(ran.log, "refused"),
          "the start after it did not prepare the remembered units within the limit: " + text(limited.preparations) +
              ran.log);
  for (const Preparation &preparation : {served, limited.preparations.back()})
    require(std::max(preparation.oneStep, preparation.twoSteps) * 512 <= AneFfn::kMostAneChannels,
            "a split served functions of more channels than every Mac compiles");
  // The split within the limit refused too, and one refused within it from the first.
  for (const bool past : {true, false}) {
    Fake refusing = mac(true);
    refusing.prepare = [](AneFfn::Shares shares, bool) -> AneFfnPrepared {
      throw ane::Refused("ANE compilation failed: the program of " + std::to_string(shares.twoSteps) + " units");
    };
    if (!past) refusing.time = [] { return Timings{m6().low, m6().high, m6().gpuAlone, 35.0}; };
    ran = run(refusing);
    const uint32_t two = refusing.preparations.empty() ? 0 : refusing.preparations.front().twoSteps;
    require(ran.outcome().kind == Kind::Unavailable && refusing.stored && !refusing.stored->aneUnits &&
                refusing.stored->refusals == 1 && has(ran.log, "the next start calibrates again") &&
                (past ? refusing.preparations ==
                            std::vector<Preparation>{{26, 33, 512, 1024, true}, {26, 32, 512, 1024, true}} &&
                            has(ran.log, kLimited)
                      : refusing.preparations.size() == 1 && two <= 32 && !has(ran.log, kLimited)),
            "a split refused within the limit did not count as a refusal: " + text(refusing.preparations) + ran.log);
  }
}

// Here the refit's full chunk is past the limit.
TEST(ARefitPastTheLimitTakesTheUnitsWithin) {
  for (const bool limited : {false, true}) {
    Fake fake;
    fake.unitBytes = 16 * kMiB;
    fake.layers = 65;
    fake.time = [] { return Timings{{14.0 / 34, 30.0, 31.0}, {27.0 / 34, 20.0, 8.0}, 40.0, 70.0}; };
    if (limited) limitCompiler(fake);
    const Ran ran = run(fake);
    const uint32_t units = limited ? 32 : 33;
    require(ran.outcome().kind == Kind::Split &&
                fake.timedUnits == (limited ? std::vector<uint32_t>{33, 32} : std::vector<uint32_t>{33}) &&
                fake.preparations == std::vector<Preparation>{{units, 0, 512, 0, true}} && fake.remembered &&
                fake.remembered->aneUnits == units && !fake.remembered->refusals &&
                has(ran.log, kLimited) == limited && ran.log.find(kLimited) == ran.log.rfind(kLimited),
            std::string("a one-step choice of 33 units was not served at ") + std::to_string(units) + ": " +
                text(fake.preparations) + ran.log);
  }
}

// The plan is that of 33 units either way.
TEST(AGivenSharePastTheLimitTakesTheUnitsWithin) {
  for (const bool limited : {false, true}) {
    Fake fake;
    fake.unitBytes = 16 * kMiB;
    if (limited) limitCompiler(fake);
    const Started started = start(fake, {.given = AneSplitSetting::Given{0.99}});
    const std::vector<Preparation> expected =
        limited ? std::vector<Preparation>{{33, 33, 512, 1024, false}, {32, 32, 512, 1024, false}}
                : std::vector<Preparation>{{33, 33, 512, 1024, false}};
    const std::string share = limited ? "0.94" : "0.97";
    require(started.start.outcome.kind == Kind::Split && fake.preparations == expected && started.start.plan &&
                started.start.plan->breakdown().aneFfnBytes == fake.bytes(33) &&
                has(started.log, kLimited) == limited &&
                has(started.log, "at the given share " + share + " for chunks of 512 rows or more and " + share +
                                     " in two steps from 1024 rows"),
            "a given share of 33 units did not run within the limit: " + text(fake.preparations) + started.log);
  }
}

// A limit changes nothing for a split within it, and past it only the units, over four Macs' timings and two steps'
// prices.
TEST(SharesWithinTheLimitAreUnchanged) {
  uint32_t within = 0, past = 0;
  for (const auto &timed : {measured, pipelined, m5Pro, m6})
    for (const double highHalf : {10.0, 15.0, 22.3415, 35.0, 70.0})
      for (const double mixer : {2.0, 10.0, 30.0}) {
        const auto mac = [&](bool limited) {
          Fake fake;
          fake.unitBytes = 16 * kMiB;
          fake.time = [timed, highHalf] {
            Timings timings = timed();
            timings.highHalf = highHalf;
            return timings;
          };
          fake.mixer = mixer;
          if (limited) limitCompiler(fake);
          return fake;
        };
        Fake compiles = mac(false), refuses = mac(true);
        const Ran all = run(compiles), some = run(refuses);
        const std::string at = "highHalf " + std::to_string(highHalf) + ", mixer " + std::to_string(mixer) + ": ";
        require(all.outcome().kind == Kind::Split && some.outcome().kind == Kind::Split && compiles.remembered &&
                    refuses.remembered && !refuses.remembered->refusals,
                "a calibration did not serve: " + at + all.log + some.log);
        const uint32_t one = compiles.remembered->aneUnits, two = compiles.remembered->twoStepUnits;
        if (std::max(one, two) <= 32) {
          ++within;
          require(refuses.preparations == compiles.preparations &&
                      refuses.remembered->text() == compiles.remembered->text() && !has(some.log, "refused"),
                  "a split within the limit changed: " + at + text(compiles.preparations) + text(refuses.preparations));
        } else {
          ++past;
          require(refuses.remembered->aneUnits == std::min(one, 32u) &&
                      refuses.remembered->twoStepUnits == std::min(two, 32u) && has(some.log, kLimited),
                  "a split past the limit did not take the units within it: " + at + text(refuses.preparations));
        }
      }
  require(within >= 40 && past >= 5, "the timings did not reach both sides of the limit: " + std::to_string(within) +
                                          " within, " + std::to_string(past) + " past");
}

// A target whose mixers' split the test plays: `alone` and `with` give a command's milliseconds by its rows.
struct FakeMixers {
  uint32_t layers = 40;
  std::string unsupported;
  std::optional<std::string> unavailable;
  uint64_t bytes = 128 * kMiB;
  std::function<double(uint32_t)> alone = [](uint32_t rows) { return rows / 32.0; };
  std::function<double(uint32_t)> with = [](uint32_t rows) { return rows / 40.0; };
  // With the outputs too; unset for a split that takes none.
  std::function<double(uint32_t)> both;
  std::function<AneMixersPrepared()> prepare = [] { return AneMixersPrepared{nullptr, 0.0012}; };
  // The error a part's own check finds.
  double partError = 0.0012;
  // With a part of the inputs' columns; unset for a split whose time the share does not change.
  std::function<double(uint32_t, double)> shared;
  double share = 1.0;
  std::vector<double> given;
  std::vector<uint32_t> trials;
  std::optional<Calibration> stored;
  bool keeps = true, healthy = true;
  uint32_t prepared = 0;
  // The commands timed, in order.
  std::vector<std::pair<uint32_t, AneMixersForm>> timed;

  AneMixersModel model() {
    AneMixersModel result;
    result.layers = layers;
    result.unsupported = unsupported;
    result.unavailable = [this] { return unavailable; };
    result.plannedBytes = bytes;
    result.prepare = [this](double part, bool outputs) {
      ++prepared;
      share = part;
      AneMixersPrepared made = prepare();
      made.outputs = outputs && both;
      return made;
    };
    result.time = [this](uint32_t rows, uint32_t, ops::AneMixers *, AneMixersForm form) {
      timed.push_back({rows, form});
      return form == AneMixersForm::Alone    ? alone(rows)
             : form == AneMixersForm::Outputs ? both(rows)
             : shared                         ? shared(rows, share)
                                              : with(rows);
    };
    result.give = [this](ops::AneMixers *, double part, uint32_t trial) {
      given.push_back(share = part);
      trials.push_back(trial);
      return trial ? 0.0 : partError;
    };
    result.recall = [this] { return stored; };
    result.remember = [this](const Calibration &calibration) {
      if (keeps) stored = calibration;
      return keeps;
    };
    result.healthy = [this] { return healthy; };
    return result;
  }
};
struct MixersRun {
  AneSplitStart start;
  AneSplitFinished finished;
  std::string log;
};
MixersRun run(FakeMixers &fake, double prefill = 40 * 16.0, AneSplitSetting setting = {}, RequestedContext context = {},
              const std::function<EngineMemoryPlanResult(uint64_t)> &plan = planMemory) {
  MixersRun result;
  fake.timed.clear();
  fake.given.clear();
  fake.trials.clear();
  fake.share = 1.0;
  fake.prepared = 0;
  result.log = test::capturedStderr([&] {
    result.start = startAneMixers(fake.model(), setting, context, plan);
    if (result.start.outcome.kind == Kind::Pending)
      result.finished = finishAneMixers(fake.model(), result.start, prefill, {});
    else
      result.finished.outcome = result.start.outcome;
  });
  return result;
}

// The least rows are the last half that still saves 5%; the record serves the next start without a timing.
TEST(MixersCalibrate) {
  FakeMixers fake;
  // 20% faster to 1,024 rows, no faster below.
  fake.with = [](uint32_t rows) { return rows / (rows >= 1024 ? 40.0 : 32.0); };
  const MixersRun first = run(fake);
  require(first.finished.outcome.kind == Kind::Split, "a split that gains does not serve: " + first.log);
  require(first.finished.outcome.reason.starts_with("for commands of 1024 rows or more: 20.5 ms per 4096-row layer "
                                                    "against 25.6 on the GPU alone, 0.12% from the GPU's projections"),
          "the start says " + first.finished.outcome.reason);
  require(fake.stored && fake.stored->minimumRows == 1024 && fake.stored->gpu[0].rows == 512 &&
              fake.stored->gpu[1].rows == 4096 && near(fake.stored->gpu[1].milliseconds, 25.6) &&
              near(fake.stored->mixer, 16.0),
          "another calibration was kept");
  require(first.start.plan && first.start.outcome.context == contextWith(fake.bytes), "the plan lacks the split");
  const MixersRun second = run(fake);
  require(second.finished.outcome.kind == Kind::Split && fake.timed.size() == 1 && fake.prepared == 1,
          "a remembered calibration was timed again");
  // A full chunk's layer 25% quicker than when it was taken: the Mac was busier then.
  const MixersRun quieter = run(fake, 40 * 12.0);
  require(quieter.finished.outcome.kind == Kind::Split && !fake.timed.empty() &&
              quieter.log.find("was taken on a busier Mac (16.0 ms a full chunk's layer, 12.0 now)") !=
                  std::string::npos,
          "a busier Mac's calibration served: " + quieter.log);
  static_cast<void>(run(fake, 40 * 12.0, {.recalibrate = true}));
  require(!fake.timed.empty(), "--recalibrate-ane took the calibration this Mac kept");
}

// Each size takes the form that is quicker there: the outputs too from the least rows from which they always win, and
// where they never do, no command longer than two chunks.
TEST(MixersOutputs) {
  FakeMixers fake;
  // Short commands lose what the third chunk costs them: they win from 3,600 rows on.
  fake.both = [](uint32_t rows) { return rows / 48.0 + 10.0; };
  const MixersRun longer = run(fake);
  require(longer.finished.outcome.kind == Kind::Split && fake.stored->minimumRows == 512 &&
              fake.stored->outputRows == 4096 && fake.stored->gpu[1].rows == 4096,
          "the outputs from other rows than 4,096: " + longer.log);
  require(longer.finished.outcome.reason.starts_with(
              "for commands of 512 rows or more, with their outputs from 4096: 19.1 ms per 4096-row layer against "
              "25.6 on the GPU alone"),
          "the start says " + longer.finished.outcome.reason);
  static_cast<void>(run(fake));
  require(fake.timed == std::vector<std::pair<uint32_t, AneMixersForm>>{{8192, AneMixersForm::Outputs}},
          "a remembered start ran other commands than its longest");
  // Quicker than the inputs alone at 4,096 rows as timed, but not once these serve: one of the few layers timed leaves
  // its inputs to the GPU, and one of all 40 then.
  fake.stored.reset();
  fake.both = [](uint32_t rows) { return rows / 48.0 + 15.0; };
  const MixersRun close = run(fake);
  require(fake.stored && fake.stored->outputRows == 4097, "the timed layers' own inputs counted: " + close.log);
  // From 7,200 rows on: every command that two chunks do not hold takes them, and none that two do.
  fake.stored.reset();
  fake.both = [](uint32_t rows) { return rows / 48.0 + 20.0; };
  const MixersRun longest = run(fake);
  require(longest.finished.outcome.kind == Kind::Split && fake.stored->minimumRows == 512 &&
              fake.stored->outputRows == 4097 && fake.stored->gpu[1].rows == 8192,
          "the outputs do not serve past two chunks alone: " + longest.log);
  // The first command of a size, whose surfaces nothing touched before, may take far longer.
  fake.stored.reset();
  std::vector<uint32_t> ran;
  fake.both = [&](uint32_t rows) {
    const bool cold = std::ranges::find(ran, rows) == ran.end();
    ran.push_back(rows);
    return (rows / 48.0 + 20.0) * (cold ? 1.5 : 1.0);
  };
  static_cast<void>(run(fake));
  require(fake.stored->outputRows == 4097, "a first slow command lost the outputs");
  // A Mac that slows down as it is timed favors neither.
  fake.stored.reset();
  double slower = 1.0;
  fake.alone = [&](uint32_t rows) { return rows / 32.0 * (slower += 0.01); };
  fake.with = [&](uint32_t rows) { return rows / 40.0 * (slower += 0.01); };
  fake.both = [&](uint32_t rows) { return rows / 41.0 * (slower += 0.01); };
  static_cast<void>(run(fake));
  require(fake.stored && fake.stored->minimumRows == 512, "a Mac that slows down lost its split");
  fake = {};
  for (const double rate : {32.0, 34.0}) {
    fake.stored.reset();
    fake.both = [rate](uint32_t rows) { return rows / rate; };
    const MixersRun inputs = run(fake);
    require(inputs.finished.outcome.kind == Kind::Split && fake.stored->minimumRows == 512 && !fake.stored->outputRows,
            "the inputs alone do not serve where the outputs lose: " + inputs.log);
  }
}

// A Neural Engine too slow for whole inputs takes the share at which neither side waits, and one with time left is
// never timed at a part.
TEST(MixersShare) {
  FakeMixers fake;
  // The GPU saves a fifth of its time with whole inputs; the Neural Engine needs 0.3 of it and 0.9 for them.
  fake.shared = [](uint32_t rows, double share) { return rows / 32.0 * std::max(1.0 - 0.2 * share, 0.3 + 0.9 * share); };
  const double best = 0.7 / 1.1;
  const MixersRun first = run(fake);
  require(first.finished.outcome.kind == Kind::Split && near(fake.stored->share, best) && near(fake.share, best) &&
              fake.stored->minimumRows == 512 && !fake.stored->outputRows,
          "another share than 0.636 serves: " + std::to_string(fake.stored ? fake.stored->share : 0.0) + first.log);
  require(first.finished.outcome.reason.starts_with(
              "for commands of 512 rows or more, with 63.6% of their inputs' columns: 22.3 ms per 4096-row layer"),
          "the start says " + first.finished.outcome.reason);
  require(std::ranges::count(fake.trials, 0u) == 1 && !fake.trials.back(), "a build for a trial serves");
  require(fake.given.size() <= 6, "the start tried " + std::to_string(fake.given.size()) + " shares");
  static_cast<void>(run(fake));
  require(fake.timed.size() == 1 && fake.prepared == 1 && fake.given.empty() && near(fake.share, best),
          "a remembered start builds more than its share");
  // Two timings of five that something else slows down move no share.
  fake.stored.reset();
  uint32_t timing = 0;
  fake.shared = [&timing](uint32_t rows, double share) {
    const double slowed = share < 1.0 && timing++ % 5 < 2 ? 1.05 : 1.0;
    return slowed * rows / 32.0 * std::max(1.0 - 0.2 * share, 0.3 + 0.9 * share);
  };
  const MixersRun noisy = run(fake);
  require(fake.stored && near(fake.stored->share, best),
          "slowed timings move the share to " + std::to_string(fake.stored ? fake.stored->share : 0.0) + noisy.log);
  // Nor do two of five of any form and share, of the whole inputs' too, that take half as long again.
  fake.stored.reset();
  std::vector<std::pair<double, uint32_t>> ran;
  fake.shared = [&ran](uint32_t rows, double share) {
    auto of = std::ranges::find(ran, rows + share, &std::pair<double, uint32_t>::first);
    if (of == ran.end()) of = ran.insert(of, {rows + share, 0});
    const double slowed = of->second++ % 6 == 1 || of->second % 6 == 4 ? 1.5 : 1.0;
    return slowed * rows / 32.0 * std::max(1.0 - 0.2 * share, 0.3 + 0.9 * share);
  };
  const MixersRun jumpy = run(fake);
  require(fake.stored && near(fake.stored->share, best),
          "a slow timing of the whole inputs moves the share to " +
              std::to_string(fake.stored ? fake.stored->share : 0.0) + jumpy.log);
  // Outputs that lose to the GPU alone leave the search on, even where whole inputs lose more.
  fake = {};
  fake.shared = [](uint32_t rows, double share) { return rows / 32.0 * std::max(1.0 - 0.2 * share, 0.6 + 0.9 * share); };
  fake.both = [](uint32_t rows) { return rows / 32.0 * 1.3; };
  const MixersRun lost = run(fake);
  require(fake.stored && near(fake.stored->share, 0.4 / 1.1),
          "outputs quicker than whole inputs alone end the search: " + lost.log);
  fake = {};
  // The best share may be less than half, whether half a job gains there or not.
  for (const double waits : {0.55, 0.7}) {
    fake.stored.reset();
    fake.shared = [waits](uint32_t rows, double share) {
      return rows / 32.0 * std::max(1.0 - 0.3 * share, waits + 0.8 * share);
    };
    const MixersRun below = run(fake);
    const double lines = (1.0 - waits) / 1.1;
    require(fake.stored && fake.shared(4096, fake.stored->share) < 1.01 * fake.shared(4096, lines),
            "another share than " + std::to_string(lines) + " serves: " +
                std::to_string(fake.stored ? fake.stored->share : 0.0) + below.log);
  }
  // Two kinds of layers, of which one starts to wait from a smaller share on.
  fake.stored.reset();
  fake.shared = [](uint32_t rows, double share) {
    return rows / 64.0 * (std::max(1.0 - 0.2 * share, 0.3 + 0.9 * share) + std::max(1.0 - 0.3 * share, 0.6 * share));
  };
  static_cast<void>(run(fake));
  double quickest = 1.0e9;
  for (double share = 0.5; share <= 1.0; share += 0.01) quickest = std::min(quickest, fake.shared(4096, share));
  require(fake.stored && fake.shared(4096, fake.stored->share) < 1.01 * quickest,
          "bent lines lead over 1% from the quickest share");
  // Whole inputs in time: with the outputs quicker, no other share is timed, and without outputs none is quicker.
  fake.stored.reset();
  fake.shared = [](uint32_t rows, double share) { return rows / 32.0 * (1.0 - 0.2 * share); };
  static_cast<void>(run(fake));
  require(fake.stored->share == 1.0 && fake.share == 1.0, "a part serves where the whole is quicker");
  fake.stored.reset();
  fake.both = [](uint32_t rows) { return rows / 48.0; };
  static_cast<void>(run(fake));
  require(fake.stored->share == 1.0 && fake.given.empty(), "a Neural Engine with time left was timed at a part");
  // Half of the inputs already cost time.
  fake = {};
  fake.shared = [](uint32_t rows, double share) { return rows / 32.0 * (1.0 + share); };
  const MixersRun none = run(fake);
  require(none.finished.outcome.kind == Kind::NoGain, "a split that only loses serves: " + none.log);
}

// What serves is checked itself: a part's error is its own programs'.
// Whole inputs stay where another share gains less than the timings vary.
TEST(MixersWholeInputsWithinTheirSpread) {
  FakeMixers fake;
  uint32_t timing = 0;
  fake.shared = [&timing](uint32_t rows, double share) {
    return rows / 32.0 * (share < 1.0 ? 0.795 : 0.8) * (1.0 + 0.01 * (timing++ % 3));
  };
  static_cast<void>(run(fake));
  require(fake.stored && fake.stored->share == 1.0, "a share 0.6% quicker beside timings that vary by 1% serves");
}

TEST(MixersShareChecked) {
  FakeMixers fake;
  fake.partError = 0.0034;
  fake.shared = [](uint32_t rows, double share) { return rows / 32.0 * std::max(1.0 - 0.2 * share, 0.3 + 0.9 * share); };
  const MixersRun part = run(fake);
  require(part.finished.outcome.reason.find("0.34% from the GPU's projections") != std::string::npos,
          "the start gives the error of programs that do not serve: " + part.finished.outcome.reason);
}

// Of the timed layers one saves nothing, and of the target's one of many: a target of 40 layers that saves 5.2% saves
// 4.3% in the five timed.
TEST(MixersGainOfEveryLayer) {
  for (const auto &[saved, serves] : {std::pair{0.043, true}, {0.040, false}}) {
    FakeMixers fake;
    fake.with = [saved](uint32_t rows) { return rows / 32.0 * (1.0 - saved); };
    const MixersRun result = run(fake);
    require((result.finished.outcome.kind == Kind::Split) == serves,
            "five layers that save " + std::to_string(100.0 * saved) + "%: " + result.log);
  }
}

// A share given, as each round of a benchmark gives it, serves from the rows given beside it: untimed, whatever this Mac
// kept, and keeping nothing.
TEST(MixersGiven) {
  FakeMixers fake;
  fake.stored = ops::ane_ffn::Calibration{.refusals = ops::ane_ffn::Calibration::kRefusals};
  const MixersRun given = run(fake, 640.0, AneSplitSetting::fromGiven(1.0, 1024));
  require(given.finished.outcome.kind == Kind::Split && fake.timed.empty() && fake.prepared == 1 &&
              fake.stored->refusals == ops::ane_ffn::Calibration::kRefusals &&
              given.finished.outcome.reason == "for commands of 1024 rows or more, as given: 0.12% from the GPU's projections",
          "a given split: " + given.log);
  require(run(fake, 640.0, AneSplitSetting::fromGiven(0.0, {})).start.outcome.kind == Kind::Off,
          "a given share of 0 set up a split");
}

// Two starts in a row without a gain, or refused, leave the GPU alone with its whole context; a gain clears the first.
TEST(MixersWithoutAGain) {
  FakeMixers fake;
  fake.with = [](uint32_t rows) { return rows / 33.0; };
  const MixersRun first = run(fake);
  require(first.finished.outcome.kind == Kind::NoGain && !first.finished.split && fake.stored &&
              fake.stored->refusals == 1 && first.log.find("the next start calibrates again") != std::string::npos,
          "a first start without a gain: " + first.log);
  fake.with = [](uint32_t rows) { return rows / 40.0; };
  require(run(fake).finished.outcome.kind == Kind::Split && fake.stored->refusals == 0, "a gain kept the miss before it");
  fake.stored.reset();
  fake.with = [](uint32_t rows) { return rows / 33.0; };
  static_cast<void>(run(fake));
  fake.prepare = []() -> AneMixersPrepared { throw ane::Refused("it does not compile"); };
  const MixersRun second = run(fake);
  require(second.finished.outcome.kind == Kind::Unavailable && fake.stored->refusals == 2 &&
              second.log.find(kLeft) != std::string::npos,
          "a second miss: " + second.log);
  const MixersRun third = run(fake);
  require(third.start.outcome.kind == Kind::NoGain && !third.start.plan && !fake.prepared &&
              third.start.outcome.context == contextWith(0) && third.log.find("Warning") == std::string::npos,
          "a third start set the split up again, or warned: " + third.log);
}

// A failure that is no refusal leaves the GPU alone and counts nothing.
TEST(MixersThatFail) {
  FakeMixers fake;
  fake.prepare = []() -> AneMixersPrepared { throw std::runtime_error("the service did not answer"); };
  const MixersRun failed = run(fake);
  require(failed.finished.outcome.kind == Kind::Unavailable && !fake.stored, "a failure was counted: " + failed.log);
}

// The split comes out of the K/V, not out of the context asked for or the requests that run at once.
TEST(MixersBesideTheContext) {
  FakeMixers fake;
  fake.bytes = kGiB;
  const uint32_t all = contextWith(0);
  const MixersRun asked = run(fake, 640.0, {}, {.tokens = all});
  require(asked.start.outcome.kind == Kind::Refused && !asked.start.plan &&
              asked.start.outcome.reason == "the plan with it does not hold the context asked for",
          "a split took the context asked for: " + asked.log);
  const uint32_t left = contextWith(fake.bytes);
  require(asked.start.outcome.context == left &&
              asked.log.find("pass --max-context " + std::to_string(left) + " or less to run it") != std::string::npos,
          "the start advises another context than the split leaves: " + asked.log);
  require(run(fake, 640.0, {}, {.tokens = contextWith(fake.bytes)}).finished.outcome.kind == Kind::Split,
          "a split beside the context asked for was refused");
  fake.bytes = 64 * kGiB;
  require(run(fake).start.outcome.kind == Kind::Refused, "a split no plan holds was set up");
}

// What takes no split says why, and a target without one says nothing.
TEST(MixersNotTaken) {
  FakeMixers fake;
  fake.unsupported = "its experts stream";
  const MixersRun unsupported = run(fake);
  require(unsupported.start.outcome.kind == Kind::Unsupported &&
              unsupported.log.find("The GPU runs the prefill's mixers alone: its experts stream.") != std::string::npos,
          "an unsupported target: " + unsupported.log);
  fake.unsupported.clear();
  const MixersRun off = run(fake, 640.0, {.enabled = false});
  require(off.start.outcome.kind == Kind::Off && !off.start.plan, "--disable-ane set a split up: " + off.log);
  fake.unavailable = "no interface";
  require(run(fake).start.outcome.kind == Kind::Unsupported, "a Mac without the interface set a split up");
  fake.layers = 0;
  require(run(fake).log.empty(), "a target without mixers to split logs one");
}

} // namespace

int main(int argc, char **argv) { return splash::test::runTests("ane-split-startup", argc, argv); }
