// Integration scenarios: the native loop and its engine on the fakes, at a
// Mac's fitted timing profile and memory. CPU only; every input is fixed, so
// a run repeats itself exactly.

#include "EngineHarness.hpp"
#include "FakeElasticPool.hpp"
#include "FakeMemory.hpp"
#include "LandingUnit.hpp"
#include "LoopFixture.hpp"
#include "ProtocolPeer.hpp"
#include "TestChecks.hpp"
#include "TestMetalMemory.hpp"
#include "TestRegistry.hpp"
#include "TimingProfile.hpp"
#include "engine/Engine.hpp"
#include "engine/MemoryGovernor.hpp"
#include "engine/MemoryLedger.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <random>
#include <ranges>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

using namespace splash;

namespace {

using test::require;

constexpr uint64_t kSlotBytes = 1'382'400;  // a Flash-Next expert as the store streams it
constexpr uint32_t kTokensPerCommand = 8;   // DFlash2 commits 7.93-7.98 tokens a lane command (TimingProfile.cpp)
// A contended rest within this many of a unit's time runs whole
// (Scheduler.cpp).
constexpr double kWholeRest = 1.1;

// --- The machine ----------------------------------------------------------------------------------------------

// The expert store as a pool of whole chunks (FakeElasticPool).
struct Store final {
  uint64_t unitBytes = 0;
  uint32_t floor = 0, cap = 0, whole = 0;
};

struct Machine final {
  const char *name = "";
  const test::TimingProfile *profile = nullptr;
  // The governor's limit, the reserves it leaves untracked, and what the
  // runtime holds beside the KV, the states and the store: fixed_runtime_bytes
  // less those reserves and the store at its cap.
  uint64_t limitBytes = 0, untrackedBytes = 0, fixedBytes = 0;
  // The Mac's memory, what other applications held at the run's first sample
  // (physical less allocated less spare), and the host reserves.
  uint64_t hostBytes = 0, otherBytes = 0, hostReserveBytes = 0, hostSpareReserveBytes = 0;
  uint64_t pageBytes = 0, indexPageBytes = 0;
  uint32_t extentPages = 256;
  // A lane's state buffers: lane_state_bytes, one lane's.
  uint64_t laneStateBytes = 0;
  // A decoding Spill lane's floor of the hot block cache.
  uint64_t laneHotFloorBytes = 0;
  Store store;
  engine::SpillGeometry spill;
  // A prefill command's rows, in up to a pass a layer.
  uint32_t commandRows = model::ExecutionLimits::prefillTokenBudget;
};

// Flash-Next Q2_0 on the Studio (36 GB) at --max-memory 18G. Round the
// reported cap of 6679 slots to whole chunks. A spill-capable plan gives
// each lane all of lane_state_bytes and keeps the store at its cap
// (expertFloorShare).
const Machine kStudio18G{
    .name = "studio-18g",
    .profile = &test::kStudio18GFlashNextQ2,
    .limitBytes = 19'327'352'832,
    .untrackedBytes = 805'306'368,
    .fixedBytes = 17'048'316'698 - 805'306'368 - 7ULL * 954 * kSlotBytes,
    .hostBytes = 38'654'705'664,
    .otherBytes = 38'654'705'664 - 16'091'482'912 - 12'678'086'656,
    .hostReserveBytes = 2'147'483'648,
    .hostSpareReserveBytes = 2'705'829'392,
    .pageBytes = 423'936,
    .indexPageBytes = 24'576,
    .laneStateBytes = 276'496'384,
    .laneHotFloorBytes = 408'944'640,
    .store = {.unitBytes = 954 * kSlotBytes, .floor = 7, .cap = 7, .whole = 26},
    .spill = {.fullPageBytes = 423'936,
              .indexPageBytes = 24'576,
              .slotBytes = 100,  // the test tier's slots (TestKvTier::slotBytes), as its quota counts them
              .residentTokens = 147'449,
              .densePages = 64,
              .windowPages = 64,
              .groupPages = 256},
    .commandRows = 8192,
};

// Preserve the historical conversion and release schedules, including
// their decode gap bounds, with lighter lanes and a reclaimable chunk.
const Machine kStudio18GLegacy = [] {
  Machine machine = kStudio18G;
  machine.name = "studio-18g-legacy";
  machine.laneStateBytes /= 4;
  --machine.store.floor;
  return machine;
}();

// Qwen3.6-35B-A3B at --max-memory 18G on the Studio, streaming its experts
// without HiSparse: no Index pages, no Spill, the store's floor 10 of its 12
// chunks (0.85 of the cap, whole chunks).
const Machine k35BStudio18G{
    .name = "studio-18g-35b",
    .profile = &test::k35BStudio18G,
    .limitBytes = 19'327'352'832,
    .untrackedBytes = 805'306'368,
    .fixedBytes = 18'378'746'256 - 805'306'368 - 12ULL * 560 * 1'911'603,
    .hostBytes = 38'654'705'664,
    .otherBytes = 38'654'705'664 - 16'091'482'912 - 12'678'086'656,
    .hostReserveBytes = 2'147'483'648,
    .hostSpareReserveBytes = 2'705'829'392,
    .pageBytes = 332'800,
    .laneStateBytes = 181'469'184,
    .store = {.unitBytes = 560 * 1'911'603, .floor = 10, .cap = 12, .whole = 18},
    .commandRows = 8192,
};

std::string at(const Machine &machine) { return std::string(machine.name) + ": "; }

// A scenario's numbers, beside its verdict.
void note(const std::string &line) { std::printf("engine-sim: %s\n", line.c_str()); }

// --- Requests -----------------------------------------------------------------------------------------------

// A prompt of `tokens` tokens no other prompt shares a block of.
std::vector<uint32_t> prompt(uint64_t seed, uint32_t tokens) {
  std::vector<uint32_t> result(tokens);
  for (uint32_t index = 0; index < tokens; ++index)
    result[index] = static_cast<uint32_t>(seed << 20 | index);
  return result;
}

protocol::RequestFrame frame(uint64_t id, std::vector<uint32_t> tokens, uint32_t output,
                             engine::RequestPriority priority = engine::RequestPriority::Normal) {
  protocol::RequestFrame result;
  result.requestId = id;
  result.priority = priority;
  result.constraint = ConstraintMode::None;
  // An hour, on the fixture's unix clock (1 s).
  result.absoluteDeadlineUnixMicros = 1'000'000 + 3'600'000'000ULL;
  result.remainingDeadlineMicros = 3'600'000'000ULL;
  result.logicalMaxOutputTokens = output;
  result.promptTokens = std::move(tokens);
  return result;
}

// Three workers' prompts: `first` tokens first and `step` more a round, the
// workers a few tokens apart; every fourth round resends the previous
// conversation and 8 tokens more. Output: `output` tokens. By default 59,043,
// 12,200 and 1504, whole commands.
struct ChurnPrompts final {
  uint32_t first = 59'043, step = 12'200;
  std::array<int32_t, 3> offsets{-23, 11, 0};
  uint32_t output = 1504;
  [[nodiscard]] uint32_t tokens(uint32_t worker, uint32_t round) const {
    return static_cast<uint32_t>(int64_t{first} + int64_t{step} * (round - 1) + offsets[worker]);
  }
};

// --- A loop on the fakes at a machine's memory ----------------------------------------------------------------

// The native loop (LoopFixture) at `machine`'s memory and profile: FakeMemory
// holding the fixed runtime, the governor at the machine's limit and host,
// the store as a FakeElasticPool, the KV tier and spill plan, and the
// accounts and pools a start books.
struct Serving final {
  explicit Serving(const Machine &machine, std::vector<test::HostEvent> script = {})
      : machine(machine),
        fixture(config(machine), shape(machine), {}, metal::kResidencyKeepAliveSeconds, options(machine, script)) {
    // The fixture's weights stand for part of the fixed runtime.
    const uint64_t weights = fixture.memory->held("weights");
    require(machine.fixedBytes >= weights, at(machine) + "the fixed runtime is less than the fixture's weights");
    fixture.memory->hold("runtime", machine.fixedBytes - weights);
    experts.emplace("experts", *fixture.memory, machine.store.unitBytes, machine.store.floor, machine.store.cap,
                    machine.store.whole, machine.store.cap);
    test::Executor &model = fixture.executor;
    model.experts = &*experts;
    model.decodeTokens = kTokensPerCommand;
    model.decodeFinishes = false;
    model.firstTokens = true;
    model.laneFootprintBytes = machine.laneStateBytes;
    model.spilledReadFloorBytes = machine.laneHotFloorBytes;
    // The history staging of the floor's 8192 pages, 281,149,440 B.
    model.stagingPageBytes = 281'149'440 / 8192;
    engine::MemoryLedger &ledger = fixture.governor->ledger();
    static_cast<void>(ledger.addAccount("kv", [this] { return fixture.memory->held("kv"); }));
    static_cast<void>(ledger.addAccount("states", [this] { return fixture.memory->held("states"); }));
    static_cast<void>(ledger.addPool(*experts));
    model.commandTimed = [this](const BatchPlan &, const test::CommandTimes &times) {
      lastCommandEnd = fixture.monotonic + times.wallMilliseconds;
    };
  }

  static engine::NativeLoopConfig config(const Machine &machine) {
    engine::NativeLoopConfig result;
    result.engine.maxContext = 262'144;
    result.engine.spill = {.capable = machine.spill.fullPageBytes != 0,
                           .denseTokens = machine.spill.densePages * engine::KvCache::pageTokens,
                           .geometry = machine.spill};
    return result;
  }
  // Pages for the whole limit, in the machine's extents.
  static test::PoolShape shape(const Machine &machine) {
    const auto extents = static_cast<uint32_t>(machine.limitBytes / machine.pageBytes / machine.extentPages + 1);
    return {.pages = extents * machine.extentPages,
            .extentPages = machine.extentPages,
            .runwayPages = 0,
            .pageBytes = machine.pageBytes,
            .indexPageBytes = machine.indexPageBytes};
  }
  static test::LoopOptions options(const Machine &machine, std::vector<test::HostEvent> script) {
    test::LoopOptions result{
        .memory = test::FakeMemory::Config{.hostBytes = machine.hostBytes,
                                           .otherBytes = machine.otherBytes,
                                           .script = std::move(script)},
        .limits = {.limitBytes = machine.limitBytes,
                   .hostReserveBytes = machine.hostReserveBytes,
                   .hostSpareReserveBytes = machine.hostSpareReserveBytes,
                   .untrackedReserveBytes = machine.untrackedBytes},
        .timing = machine.profile,
        .shape = [rows = machine.commandRows, profile = machine.profile](test::Executor &model) {
          model.groupRows = rows;
          model.passes = profile->layers;
          model.streamedExperts = test::streamsExperts(*profile);
        }};
    // A quota past any churn's KV; 64 transfers of a page each in flight land
    // at the profile's SSD rate together (TestKvTier's slots are 100 bytes).
    result.tier = test::TierOptions{.capacity = 4'000'000,
                                    .transferLimit = 64,
                                    .bytesPerMillisecond = 100.0 * machine.profile->weightBytesPerMillisecond /
                                                           (64.0 * double(machine.pageBytes))};
    if (machine.spill.fullPageBytes)
      result.cacheSpill = engine::CacheSpillPolicy{machine.spill.densePages, machine.spill.windowPages};
    return result;
  }

  // Sends a request now.
  void submit(uint64_t id, std::vector<uint32_t> tokens, uint32_t output,
              engine::RequestPriority priority = engine::RequestPriority::Normal) {
    requestedOutput[id] = output;
    require(fixture.loop.receive(protocol::peer::serialize(frame(id, std::move(tokens), output, priority))),
            "a request frame was refused");
  }
  [[nodiscard]] bool active(uint64_t id) const { return requestedOutput.contains(id) && !ended.contains(id); }
  // Reads each request's output and end since the last step.
  void drain() {
    if (fixture.output.empty())
      return;
    for (const protocol::EngineEvent &event : reader.feed(fixture.output)) {
      if (const auto *tokens = std::get_if<protocol::TokensEvent>(&event)) {
        uint32_t &offset = emitted[tokens->requestId];
        require(offset == tokens->sequenceOffset, "a request skipped or repeated an output offset");
        offset += static_cast<uint32_t>(tokens->tokens.size());
      } else if (const auto *done = std::get_if<protocol::DoneEvent>(&event)) {
        require(emitted[done->requestId] == done->completionTokens, "a request ended with the wrong output count");
        ended.insert(done->requestId);
        endings[done->requestId] = {done->completionTokens, done->reason};
      } else if (const auto *error = std::get_if<protocol::ErrorEvent>(&event)) {
        ended.insert(error->requestId);
        errors.push_back(std::to_string(error->requestId) + " " + error->code + ": " + error->message);
      }
    }
    fixture.output.clear();
  }
  void checkCompleted() const {
    require(errors.empty(), errors.empty() ? "" : errors.front());
    for (const auto &[id, output] : requestedOutput)
      require(endings.contains(id) && endings.at(id) == std::pair{output, engine::EngineFinishReason::Length},
              at(machine) + "request " + std::to_string(id) + " did not finish its output");
    require(fixture.governor->ledger().claims().empty(), at(machine) + "a memory claim survived the requests");
  }
  // Requests are in flight, yet no command has run for a resource wait since
  // `since` or the last command's end, and no claim waits that the engine
  // would still fail in time.
  [[nodiscard]] bool stalled(double since) const {
    since = std::max(since, lastCommandEnd);
    if (fixture.loop.commandInFlight() || fixture.monotonic - since <= engine::kResourceWaitTimeoutMilliseconds ||
        std::ranges::none_of(requestedOutput, [&](const auto &request) { return active(request.first); }))
      return false;
    const engine::MemoryClaimsSnapshot claims = memory().claims;
    return !claims.waiting || claims.oldestMilliseconds > engine::kResourceWaitTimeoutMilliseconds;
  }
  // Ticks until done(), observing each step, failing with `what` once the
  // clock passes `until` or the loop stalls.
  void run(const std::function<bool()> &done, const std::function<void()> &observe, std::string_view what,
           std::optional<double> until = std::nullopt) {
    const double since = fixture.monotonic;
    fixture.run(
        [&] {
          drain();
          if (observe)
            observe();
          return done() || (until && fixture.monotonic >= *until) || stalled(since);
        },
        "the loop did not move", std::numeric_limits<uint32_t>::max());
    require(done(), at(machine) + std::string(what) + " at " + std::to_string(fixture.monotonic / 1000.0) + " s" +
                        holders());
  }
  // What FakeMemory holds by holder, and the requests' phases, for a
  // failure's message.
  [[nodiscard]] std::string holders() const {
    std::string result = " (MiB held:";
    for (const char *holder : {"runtime", "experts", "kv", "states", "spilled_reads", "weights"})
      result += std::string(" ") + holder + " " + std::to_string(fixture.memory->held(holder) >> 20);
    const engine::MemoryGovernorSnapshot governor = memory();
    result += "; charged " + std::to_string(governor.chargedBytes >> 20) + " of " +
              std::to_string(governor.limitBytes >> 20) + "; requests:";
    for (const engine::ActiveRequestSnapshot &request : fixture.loop.statusSnapshot().activeRequests)
      result += " " + std::to_string(request.id) + ":" + std::to_string(int(request.phase)) + "/" +
                std::to_string(int(request.kvMode)) + "/" + std::to_string(request.promptProcessed) + "of" +
                std::to_string(request.promptTokens);
    return result + ")";
  }
  [[nodiscard]] engine::MemoryGovernorSnapshot memory() const { return fixture.governor->snapshot(); }
  [[nodiscard]] double now() const noexcept { return fixture.monotonic; }

  const Machine &machine;
  test::LoopFixture fixture;
  std::optional<test::FakeElasticPool> experts;
  double lastCommandEnd = 0.0;
  std::map<uint64_t, uint32_t> requestedOutput;
  std::set<uint64_t> ended;
  std::map<uint64_t, uint32_t> emitted;
  // How each request that completed ended: its output and finish reason.
  std::map<uint64_t, std::pair<uint32_t, engine::EngineFinishReason>> endings;
  std::vector<std::string> errors;
  protocol::peer::EventReader reader;
};

// Three closed-loop workers sending `prompts`, arriving in `order` 0.6 s
// apart, until `endMilliseconds`; each step observed.
struct Churn final {
  Churn(Serving &serving, std::array<uint32_t, 3> order, const ChurnPrompts &prompts)
      : serving(serving), prompts(prompts) {
    for (uint32_t rank = 0; rank < 3; ++rank)
      next[order[rank]] = serving.now() + 600.0 * rank;
  }
  void run(double endMilliseconds, const std::function<void()> &observe) {
    while (serving.now() < endMilliseconds) {
      for (uint32_t worker = 0; worker < 3; ++worker) {
        if (inFlight[worker] && !serving.active(*inFlight[worker])) {
          finished.push_back(*inFlight[worker]);
          inFlight[worker].reset();
          next[worker] = serving.now();
        }
        if (!inFlight[worker] && next[worker] <= serving.now()) {
          const uint32_t round = ++rounds[worker];
          const uint64_t id = 100 * (worker + 1) + round;
          std::vector<uint32_t> tokens;
          if (round % 4 == 0 && !last[worker].empty()) {
            tokens = last[worker];
            const std::vector<uint32_t> again = prompt(9000 + id, 8);
            tokens.insert(tokens.end(), again.begin(), again.end());
          } else {
            tokens = prompt(id, prompts.tokens(worker, round));
            last[worker] = tokens;
          }
          serving.submit(id, std::move(tokens), prompts.output);
          inFlight[worker] = id;
        }
      }
      const double nextArrival = std::min({next[0], next[1], next[2]});
      serving.run(
          [&] {
            if (serving.now() >= endMilliseconds)
              return true;
            for (uint32_t worker = 0; worker < 3; ++worker)
              if ((inFlight[worker] && !serving.active(*inFlight[worker])) ||
                  (!inFlight[worker] && next[worker] <= serving.now()))
                return true;
            return !inFlight[0] && !inFlight[1] && !inFlight[2] && serving.now() >= nextArrival;
          },
          observe, "the churn did not move", endMilliseconds);
      require(serving.errors.empty(), at(serving.machine) + "a churn request failed: " +
                                          (serving.errors.empty() ? std::string() : serving.errors.front()) +
                                          serving.holders());
    }
  }

  Serving &serving;
  ChurnPrompts prompts;
  std::array<double, 3> next{};
  std::array<uint32_t, 3> rounds{};
  std::array<std::optional<uint64_t>, 3> inFlight{};
  std::array<std::vector<uint32_t>, 3> last{};
  std::vector<uint64_t> finished;
};

// One decode command of `decoders` lanes at the experts' `share`,
// `spillLanes` of them reading spilled K/V.
double decodeCommand(const test::TimingProfile &profile, uint32_t decoders, double share, uint32_t spillLanes) {
  return test::decodeTimes(profile, decoders, decoders * model::ExecutionLimits::draftQueryRows, share, spillLanes)
      .wallMilliseconds;
}

// --- Scenarios -----------------------------------------------------------------------------------------------

// What one churn through the host episode found: its checks' failures, and
// its requests and longest decode gap against the run's bound.
struct ChurnEpisode final {
  std::string failures;
  size_t finished = 0;
  double longestGap = 0.0, gapLimit = 0.0;
  // The longest wait for memory /status reported (claims.oldest_ms).
  double longestWait = 0.0;
};

constexpr double kWarningStart = 300'000.0, kWarningEnd = 420'000.0, kRelease = 600'000.0, kChurnEnd = 900'000.0;

// Other applications leave the host a store chunk short of its spare
// reserve: warned from 300 to 420 s, given back at 600 s.
std::vector<test::HostEvent> hostEpisode(const Machine &machine) {
  const uint64_t started = machine.fixedBytes + uint64_t{machine.store.cap} * machine.store.unitBytes;
  const uint64_t episodeOther = machine.hostBytes - started - machine.hostSpareReserveBytes + machine.store.unitBytes;
  return {{kWarningStart, episodeOther, engine::MemoryPressure::Warning},
          {kWarningEnd, episodeOther, engine::MemoryPressure::Normal},
          {kRelease, machine.otherBytes, engine::MemoryPressure::Normal}};
}

// A 15-minute churn of `prompts` through a host episode short of critical
// pressure.
ChurnEpisode churnThroughAHostEpisode(const ChurnPrompts &prompts) {
  const Machine &machine = kStudio18GLegacy;
  constexpr double episodeEnd = kRelease + 60'000.0;
  Serving serving(machine, hostEpisode(machine));
  Churn churn(serving, {2, 0, 1}, prompts);
  uint64_t last = serving.experts->state().currentBytes;
  int direction = 0;
  std::map<int, uint32_t> turnsByLevel;  // per level of the host: 1 warning, 2 short, 3 the minute after
  bool episodeShrank = false;
  double oldestClaim = 0.0, oldestWait = 0.0;
  churn.run(kChurnEnd, [&] {
    const double now = serving.now();
    const uint64_t current = serving.experts->state().currentBytes;
    if (current != last) {
      const int moved = current > last ? 1 : -1;
      episodeShrank |= moved < 0 && now >= kWarningStart && now < kRelease;
      if (now >= kWarningStart && now < episodeEnd && direction && moved != direction)
        ++turnsByLevel[now < kWarningEnd ? 1 : now < kRelease ? 2 : 3];
      direction = moved;
      last = current;
    }
    // Two numbers. Asserted: the hold, a claim's room held for memory on its
    // way back, which the resource wait limit bounds at 30 s. Recorded, not
    // asserted: the wait /status reports (claims.oldest_ms), any request's
    // wait for memory. A request that waited is served in arrival order
    // behind the work sent before it (ClaimRank::queued), as long as that
    // work runs, and the limit restarts while it progresses: a start the
    // host refused waited 33.7 s. The serving benchmark's G9 reports it and
    // bounds at 30 s only the part with nothing ahead making progress
    // (admission.stalled_wait_ms).
    for (const auto &[_, claim] : serving.fixture.governor->ledger().claims())
      if (claim.waiting)
        oldestClaim = std::max(oldestClaim, now - 1000.0 * claim.waitingSinceSeconds);
    oldestWait = std::max(oldestWait, serving.memory().claims.oldestMilliseconds);
  });
  const engine::EngineSnapshot counts = serving.fixture.loop.statusSnapshot();
  ChurnEpisode result{.finished = churn.finished.size(),
                      .longestGap = serving.fixture.loop.metricsSnapshot().decodeGap.maximumMilliseconds,
                      .gapLimit = counts.scheduler.decodeGapTargetMilliseconds +
                                  decodeCommand(*machine.profile, 3,
                                                double(machine.store.floor) / machine.store.whole, 3),
                      .longestWait = oldestWait};
  const auto check = [&](bool held, const std::string &failure) {
    if (!held)
      result.failures += "; " + failure;
  };
  check(result.finished >= 6, "the churn finished " + std::to_string(result.finished) + " requests in 15 minutes");
  check(result.longestGap <= result.gapLimit, "a decode gap of " + std::to_string(result.longestGap) +
                                                  " ms passed the run's bound and a decode command, " +
                                                  std::to_string(result.gapLimit) + " ms");
  check(oldestClaim < engine::kResourceWaitTimeoutMilliseconds && counts.failed == 0,
        "a claim held room " + std::to_string(oldestClaim) + " ms for memory on its way back, or a request failed");
  for (const auto &[level, turns] : turnsByLevel)
    check(turns <= 1, "the store changed direction " + std::to_string(turns) + " times at one host level (" +
                          std::to_string(level) + ")");
  check(!episodeShrank, "the host's episode took a store unit short of critical pressure");
  return result;
}

// A workload of the churn, for a failure's message and a note.
std::string describe(const ChurnPrompts &prompts) {
  return "a first prompt of " + std::to_string(prompts.first) + " tokens, rounds of " + std::to_string(prompts.step) +
         ", outputs of " + std::to_string(prompts.output);
}

// The churn through the host episode in each of `workloads` keeps the store, turning it at most once a host level,
// with bounded gaps and waits; a failure names every workload that broke a check.
void churnsKeepTheirBounds(std::span<const ChurnPrompts> workloads) {
  const Machine &machine = kStudio18GLegacy;
  std::string failures;
  ChurnEpisode longest;
  ChurnPrompts most;
  // The longest wait for memory /status reported in each workload, recorded.
  std::string waits;
  for (const ChurnPrompts &prompts : workloads) {
    const ChurnEpisode run = churnThroughAHostEpisode(prompts);
    waits += (waits.empty() ? "" : ", ") + std::to_string(static_cast<uint64_t>(run.longestWait));
    if (!run.failures.empty())
      failures += "\n  " + describe(prompts) + run.failures;
    if (run.longestGap > longest.longestGap) {
      longest = run;
      most = prompts;
    }
  }
  require(failures.empty(), at(machine) + "the churn broke its bounds at" + failures);
  note(at(machine) + std::to_string(workloads.size()) + " workloads, the longest decode gap " +
       std::to_string(longest.longestGap) + " ms of " + std::to_string(longest.gapLimit) + " at " + describe(most) +
       ", " + std::to_string(longest.finished) + " requests; the longest waits for memory /status reported, " +
       "workload by workload: " + waits + " ms");
}

// A 15-minute churn through a host episode short of critical pressure keeps
// the store, turning it at most once a host level, with bounded gaps and
// waits, in a workload where a lane converts to Spill owing its copies
// (testChurnKeepsItsBoundsWhereLanesConvert): the cheapest of four under
// ThreadSanitizer, which runs this scenario alone of the churn's, 115 s
// against 117 for the churn's own workload.
void testChurnKeepsTheStoreThroughAHostEpisode() {
  constexpr ChurnPrompts kWorkload{.first = 56'043};
  churnsKeepTheirBounds(std::span(&kWorkload, 1));
}

// The same churn in its own workload, which converts no lane, and in each
// workload around it where 1.6.1 broke the decode gap bound as a lane
// converted to Spill, the decision at the memory wall the bound guards there:
// of the 45 of rounds of 10,700 to 13,700 tokens and the 40 of first prompts
// of 53,043 to 65,043, both with outputs of 904 to 2,404, a lane converts in
// 19 and 1.6.1 broke the bound in 12, at up to 1,069 ms against 838: in the 7
// here whose lane's history had its copies, as the lane sat out the command
// it converted in, and in 5 owing them, the 4 here and the one above, as the
// next pass ran before the copies landed. The other 7 take the same two paths
// within the bound and are left out, 36 s of this scenario's 98.
// What the bound guards here now is the wait of the prefill's next unit for a
// decoder whose memory lands (Scheduler::waitsUntil): without it the 5 owing
// their copies break the bound again, at 1,063 to 1,069 ms. The wait covers
// the 7 whose history had its copies too: they pass, at the same longest
// gaps, without the conversion's release of its landed pages
// (Engine::EngineVictims::take), by which the lane runs in the command it
// converts for. That release is engine's to guard
// (testAConversionWithCopiesRunsInTheCommandItConvertsFor), as the wait's end
// with its lanes and its time is (testAUnitsWaitEndsWithItsLanes,
// testAUnitsWaitRunsOutWithoutACommand).
void testChurnKeepsItsBoundsWhereLanesConvert() {
  constexpr std::array<ChurnPrompts, 12> kWorkloads{{{},
                                                     {.step = 11'200, .output = 1504},
                                                     {.step = 11'600, .output = 1504},
                                                     {.step = 11'900, .output = 1504},
                                                     {.step = 12'500, .output = 1204},
                                                     {.step = 13'200, .output = 1904},
                                                     {.first = 53'043, .output = 1204},
                                                     {.first = 54'543, .output = 1204},
                                                     {.first = 57'543, .output = 1204},
                                                     {.first = 57'543, .output = 1504},
                                                     {.first = 63'543, .output = 1204},
                                                     {.first = 65'043, .output = 1904}}};
  churnsKeepTheirBounds(kWorkloads);
}

// With full states and no reclaimable expert chunk, a decoder can yield
// during this churn. Its gap includes suspension and replay. Record that
// gap separately from the bound for uninterrupted decoding above.
void testSpillChurnResumesSuspendedLanes() {
  const Machine &machine = kStudio18G;
  constexpr ChurnPrompts prompts{.step = 13'200, .output = 1904};
  Serving serving(machine, hostEpisode(machine));
  Churn churn(serving, {2, 0, 1}, prompts);
  const auto &suspended = serving.fixture.executor.suspendedIds;
  size_t seen = 0;
  bool decoderYielded = false;
  churn.run(kChurnEnd, [&] {
    for (; seen < suspended.size(); ++seen)
      decoderYielded |= serving.emitted.contains(suspended[seen]);
  });
  require(decoderYielded, at(machine) + "no decoder yielded during the churn");
  require(std::ranges::all_of(churn.rounds, [](uint32_t round) { return round >= 3; }),
          at(machine) + "a worker did not finish two rounds in 15 minutes");
  // A lane may still be suspended at the cutoff. Stop arrivals and
  // drain all three workers, including the last partially emitted replies.
  serving.run([&] { return serving.ended.size() == serving.requestedOutput.size(); }, {},
              "the churn did not drain", 2 * kChurnEnd);
  serving.checkCompleted();
  const engine::EngineSnapshot counts = serving.fixture.loop.statusSnapshot();
  require(counts.resourceResumptions == counts.resourceSuspensions,
          at(machine) + "a suspended request did not resume");
  note(at(machine) + std::to_string(counts.completed) + " requests, " + std::to_string(counts.resourceResumptions) +
       " resumptions, " + std::to_string(counts.resourceReplayTokens) + " replayed tokens, longest decode gap " +
       std::to_string(serving.fixture.loop.metricsSnapshot().decodeGap.maximumMilliseconds) + " ms");
}

// The engine harness running `profile`'s commands on its clock, a pass a
// layer, the first token at the prompt's end; with `memory`, under a
// governor over FakeMemory.
struct TimedHarness final {
  explicit TimedHarness(const test::TimingProfile &profile, std::optional<test::FakeMemory::Config> memory = {})
      : harness({.pages = 8192,
                 .engine = {.maxContext = 262'144},
                 .memory = std::move(memory),
                 .timing = &profile,
                 .shape = [&profile](test::Executor &model) {
                   model.groupRows = model::ExecutionLimits::prefillTokenBudget;
                   model.passes = profile.layers;
                   model.streamedExperts = test::streamsExperts(profile);
                   model.splitRows = profile.splitRows;
                 }}) {
    harness.model.decodeTokens = kTokensPerCommand;
    harness.model.decodeFinishes = false;
    harness.model.firstTokens = true;
    harness.model.time(profile);
  }
  void submit(uint64_t id, std::vector<uint32_t> tokens, uint32_t output) {
    engine::EngineRequest request = harness.request(id, std::move(tokens));
    request.maxNewTokens = output;
    request.deadlineMilliseconds = harness.now() + 3'600'000.0;
    submitted[id] = harness.now();
    harness.engine.submit(std::move(request));
  }
  [[nodiscard]] std::optional<double> ttft(uint64_t id) const {
    const auto found = harness.events.tokenTimes.find(id);
    if (found == harness.events.tokenTimes.end() || found->second.empty())
      return std::nullopt;
    return found->second.front() - submitted.at(id);
  }

  test::EngineHarness harness;
  std::map<uint64_t, double> submitted;
};

// The 27B's 64K prompt beside two decoders: past its first three units each
// takes at most a tenth past a unit's time, a decoder's gap holds one unit and
// a decode command, and the prompt slows by what its units pay of the
// profile's 132 ms a command (kDense27B). Beside a longer prompt that waits,
// and in its last chunk, a unit's time is eight times those, which pay that
// part an eighth of it, and it prefills 13% slower than alone; with none
// waiting it is G until then, and it prefills a third slower.
constexpr double kLongPromptSlowdown = 1.15, kLoneLongPromptSlowdown = 1.4;
void testLongPromptBesideTwoDecoders() {
  const test::TimingProfile &profile = test::kDense27B;
  // The prompt's prefill time, its decode share taken out.
  const auto prefillOf = [&](bool decoders, bool waits) {
    TimedHarness served(profile);
    if (decoders) {
      served.submit(1, prompt(1, 1024), 60'000);
      served.submit(2, prompt(2, 1024), 60'000);
      served.harness.runUntil([&] { return served.ttft(1) && served.ttft(2); }, "the decoders did not start");
    }
    const size_t first = served.harness.commands().size();
    served.submit(3, prompt(3, 65'536), kTokensPerCommand);
    if (waits)
      served.submit(4, prompt(4, 70'000), kTokensPerCommand);
    served.harness.runUntil([&] { return served.ttft(3).has_value(); }, "the long prompt did not prefill");
    const double gap = served.harness.engine.snapshot().scheduler.decodeGapTargetMilliseconds;
    const double longer = std::max(gap, (profile.turnaroundMilliseconds + profile.chunkMilliseconds) /
                                            engine::EngineConfig{}.prefillFixedShare);
    double decode = 0.0, longest = 0.0;
    uint32_t units = 0, left = 65'536;
    for (size_t index = first; index < served.harness.commands().size(); ++index) {
      const test::EngineHarness::Command &command = served.harness.commands()[index];
      if (command.kind == WorkKind::Decode) {
        decode += command.wallMilliseconds;
        continue;
      }
      longest = std::max(longest, command.wallMilliseconds);
      ++units;
      const double unit = waits || left <= model::ExecutionLimits::prefillTokenBudget ? longer : gap;
      left -= command.rows.front();
      require(!decoders || units <= 3 || command.wallMilliseconds <= kWholeRest * unit,
              "unit " + std::to_string(units) + " of the long prompt took " +
                  std::to_string(command.wallMilliseconds) + " ms");
    }
    if (decoders)
      for (const uint64_t decoder : {1u, 2u})
        require(served.harness.longestDecodeGap(decoder) <= longest + decodeCommand(profile, 2, 1.0, 0) + 1e-6,
                "a decoder's gap beside the long prompt, " + std::to_string(served.harness.longestDecodeGap(decoder)) +
                    " ms, held more than its longest unit, " + std::to_string(longest) + " ms, and a decode command");
    return *served.ttft(3) - decode;
  };
  const double alone = prefillOf(false, false);
  for (const auto &[waits, slowdown] : {std::pair{true, kLongPromptSlowdown}, {false, kLoneLongPromptSlowdown}}) {
    const double opposed = prefillOf(true, waits);
    const std::string beside = waits ? " beside two decoders and a waiting prompt" : " beside two decoders";
    require(opposed <= slowdown * alone, "the long prompt's prefill" + beside + " took " + std::to_string(opposed) +
                                             " ms of its own against " + std::to_string(alone) + " ms alone");
    note("the 27B's 64K prompt prefilled in " + std::to_string(opposed) + " ms of its own" + beside + ", " +
         std::to_string(alone) + " ms alone");
  }
}

// --- The serving benchmark's load scenario -------------------------------------------------------------------

// The scenario's mixed traffic (dev/benchmarks/serving/clients.py), by a
// client's index: agents whose sessions of 32 turns each send the
// conversation so far, replies included, and some 1,005 tokens more, after a
// 1,280-token guide every agent shares and 44 tokens of their own; chats of
// four turns, some 290 tokens and then 286 more a turn; and 16K cold prompts,
// 256 tokens out. A client sends its next request an exponential wait of
// half a second on average after its last ended, the first ones spread over
// 10 s, until the level's time is up, and finishes the one in flight. The 5%
// of requests a client gives up on are left out.
enum class LoadRole : uint8_t { Agent, Chat, Cold, Short, Burst };
constexpr std::array kLoadMix{LoadRole::Agent, LoadRole::Chat, LoadRole::Cold, LoadRole::Agent, LoadRole::Chat};
// Beside it speed.py's traffic: clients that send its 16 coding prompts in
// turn, at once and then each as its last one ends, every prompt new to the
// cache. A prompt's tokens and its reply's mean, at most 512, at 64 clients
// on the 48 GB M5 Pro (2026-12-16). Their first requests, which lanes that
// all start together keep waiting whatever the order, count apart (Burst).
constexpr std::array kShortMix{LoadRole::Short};
constexpr std::array<std::pair<uint32_t, uint32_t>, 16> kShortPrompts{
    {{203, 482}, {168, 279}, {86, 261},  {141, 389}, {252, 462}, {168, 505}, {326, 511}, {333, 452},
     {208, 341}, {104, 503}, {321, 400}, {154, 370}, {260, 445}, {215, 447}, {166, 430}, {322, 496}}};

// A Mac of the load scenario's 1.8.2 baseline (2026-12-15) on its fakes, or of
// the short prompts' run: its profile, the rows a command in passes holds,
// what its model's turns took there: the tokens a lane's decode command
// committed (output over lane commands at eight clients) and an agent's and a
// chat's mean reply; the lanes the server ran (--max-concurrent-requests); and
// its clients' traffic.
struct LoadMac final {
  const char *name = "";
  const test::TimingProfile *profile = nullptr;
  uint32_t groupRows = model::ExecutionLimits::prefillTokenBudget;
  uint32_t decodeTokens = 0, agentReply = 0, chatReply = 0;
  uint32_t lanes = 8;
  std::span<const LoadRole> mix = kLoadMix;
};
const std::array<LoadMac, 5> kLoadMacs{{
    {.name = "48g", .profile = &test::k48G27B, .decodeTokens = 5, .agentReply = 130, .chatReply = 43},
    {.name = "m6", .profile = &test::kM635B, .decodeTokens = 4, .agentReply = 121, .chatReply = 43},
    {.name = "studio",
     .profile = &test::kStudioQwen4,
     .groupRows = 8192,
     .decodeTokens = 4,
     .agentReply = 71,
     .chatReply = 58},
    {.name = "48g-qwen4", .profile = &test::k48GQwen4, .decodeTokens = 5, .lanes = 64, .mix = kShortMix},
    {.name = "48g-24",
     .profile = &test::k48G27BLoad,
     .decodeTokens = 5,
     .agentReply = 130,
     .chatReply = 43,
     .lanes = 24},
}};

// Token arrivals of a stream this close are one event, as the benchmark
// counts its gaps.
constexpr double kEventMilliseconds = 8.65;
// A level's cache holds every conversation and cold prompt it sends.
constexpr uint32_t kLoadPages = 32'768;

// What a level measured: each role's first tokens from their sends, each
// request's time per output token after its first, the gaps between a
// stream's token events, the time to its last token, the output, the prefill
// commands' rows and time and the cold prompts' of them, those below the
// Neural Engine split's least rows that did not end their leader's prompt, the
// decode commands' time, and the scheduler's counts.
struct LoadLevel final {
  std::array<std::vector<double>, 5> firstTokens;
  std::vector<double> perToken, gaps;
  double milliseconds = 0.0;
  uint64_t outputTokens = 0, prefillRows = 0, coldRows = 0, shortCommands = 0, captureCuts = 0;
  double prefillMilliseconds = 0.0, coldMilliseconds = 0.0, decodeMilliseconds = 0.0;
  engine::SchedulerSnapshot scheduler;
  double longestGap = 0.0;
};

// The time of the units overdue long prompts led.
double longPrompts(const LoadLevel &level) {
  double result = 0.0;
  for (const engine::SchedulerSnapshot::Units &units : level.scheduler.units)
    result += units.longPromptMilliseconds;
  return result;
}

// The value at quantile `q` of `values`, nearest rank; none of no values.
double quantile(std::vector<double> values, double q) {
  if (values.empty())
    return 0.0;
  std::ranges::sort(values);
  const auto rank = static_cast<size_t>(std::ceil(q * double(values.size())));
  return values[std::clamp<size_t>(rank, 1, values.size()) - 1];
}
double mean(const std::vector<double> &values) {
  return values.empty() ? 0.0 : std::accumulate(values.begin(), values.end(), 0.0) / double(values.size());
}

// The first-token and per-token times of a level's report: the p50, p95, p99,
// the longest and the mean of `values`.
std::string spread(const std::vector<double> &values, double unit) {
  std::string result;
  for (const double q : {0.5, 0.95, 0.99, 1.0})
    result += std::to_string(quantile(values, q) / unit) + "/";
  return result + std::to_string(mean(values) / unit);
}

// `clients` clients of `mac`'s traffic for `milliseconds`, `seed` their
// random waits' and the first of the short prompts they send, overdue long
// prompts leading `longPromptShare` of prefill time. Where memory holds only
// `held` of the server's lanes, a start past them is refused it until one ends.
LoadLevel replayLoad(const LoadMac &mac, uint32_t clients, uint32_t held, uint32_t seed, double milliseconds,
                     double longPromptShare) {
  test::EngineHarness harness({.pages = kLoadPages,
                               .engine = {.maxContext = 262'144, .longPromptShare = longPromptShare},
                               .timing = mac.profile,
                               .shape = [&mac](test::Executor &model) {
                                 model.groupRows = mac.groupRows;
                                 model.passes = mac.profile->layers;
                                 model.streamedExperts = test::streamsExperts(*mac.profile);
                                 model.splitRows = mac.profile->splitRows;
                                 model.lanes = model.maximumLanes = mac.lanes;
                               }});
  harness.model.decodeTokens = mac.decodeTokens;
  harness.model.decodeFinishes = false;
  harness.model.firstTokens = true;
  if (held < mac.lanes)
    harness.model.beginGrowthBlocked = [&] {
      return std::ranges::count_if(harness.model.requests, [](const auto &entry) { return entry.second.resident; }) >=
             std::ptrdiff_t{held};
    };
  struct Client final {
    LoadRole role = LoadRole::Agent;
    std::mt19937 random;
    // The session's turn, the conversation its next turn sends on, and the
    // prompt of the request in flight.
    uint32_t turn = 0;
    std::vector<uint32_t> conversation, sent;
    std::optional<uint64_t> waiting;
    double sendAt = 0.0;
  };
  std::vector<Client> all;
  const double start = harness.now(), end = start + milliseconds;
  for (uint32_t index = 0; index < clients; ++index) {
    const LoadRole role = mac.mix[index % mac.mix.size()];
    all.push_back({.role = role,
                   .random = std::mt19937(1000 * seed + index),
                   .sendAt = start + (role == LoadRole::Short ? 0.0 : 10'000.0 * index / clients)});
  }
  // A prompt's parts no other request sent: the guide is the first.
  uint32_t parts = 1;
  const std::vector<uint32_t> guide = prompt(parts, 1280);
  std::map<uint64_t, std::pair<LoadRole, double>> sends;
  const auto send = [&](Client &client) {
    std::vector<uint32_t> tokens = client.turn ? client.conversation
                                   : client.role == LoadRole::Agent ? guide
                                                                    : std::vector<uint32_t>{};
    const uint64_t id = sends.size() + 1;
    const auto &[shortPrompt, shortReply] = kShortPrompts[(seed + id - 1) % kShortPrompts.size()];
    const uint32_t fresh = client.role == LoadRole::Short   ? shortPrompt
                           : client.role == LoadRole::Cold  ? 16'400
                           : client.role == LoadRole::Chat  ? (client.turn ? 286 : 290)
                                                            : (client.turn ? 1005 : 44);
    const std::vector<uint32_t> part = prompt(++parts, fresh);
    tokens.insert(tokens.end(), part.begin(), part.end());
    sends[id] = {client.role == LoadRole::Short && id <= clients ? LoadRole::Burst : client.role, client.sendAt};
    client.sent = tokens;
    engine::EngineRequest request = harness.request(id, std::move(tokens));
    request.maxNewTokens = client.role == LoadRole::Short  ? shortReply
                           : client.role == LoadRole::Cold ? 256
                           : client.role == LoadRole::Chat ? mac.chatReply
                                                           : mac.agentReply;
    request.deadlineMilliseconds = harness.now() + 3'600'000.0;
    harness.engine.submit(std::move(request));
    client.waiting = id;
  };
  harness.runUntil(
      [&] {
        for (Client &client : all) {
          if (client.waiting && harness.events.usage.contains(*client.waiting)) {
            const std::vector<uint32_t> &reply = harness.events.outputs[*client.waiting];
            client.conversation = std::move(client.sent);
            client.conversation.insert(client.conversation.end(), reply.begin(), reply.end());
            const uint32_t turns = client.role == LoadRole::Agent ? 32 : client.role == LoadRole::Chat ? 4 : 1;
            client.turn = (client.turn + 1) % turns;
            client.waiting.reset();
            client.sendAt = harness.now();
            if (client.role != LoadRole::Short)
              client.sendAt += 500.0 * std::exponential_distribution<double>()(client.random);
          }
          if (!client.waiting && client.sendAt < end && client.sendAt <= harness.now())
            send(client);
        }
        return harness.now() >= end && std::ranges::none_of(all, [](const Client &c) { return c.waiting.has_value(); });
      },
      "the load did not move", std::numeric_limits<uint32_t>::max());
  const engine::EngineSnapshot snapshot = harness.engine.snapshot();
  LoadLevel result{
      .captureCuts = snapshot.captureCuts, .scheduler = snapshot.scheduler, .longestGap = harness.longestDecodeGap()};
  for (const auto &[id, sent] : sends) {
    const std::vector<double> &times = harness.events.tokenTimes.at(id);
    result.firstTokens[static_cast<size_t>(sent.first)].push_back(times.front() - sent.second);
    double event = times.front();
    for (const double time : times)
      if (time - event >= kEventMilliseconds) {
        result.gaps.push_back(time - event);
        event = time;
      }
    const size_t output = harness.events.outputs.at(id).size();
    result.outputTokens += output;
    result.perToken.push_back((times.back() - times.front()) / double(output - 1));
    result.milliseconds = std::max(result.milliseconds, times.back() - start);
  }
  // Each lane's last prefill command.
  const std::vector<test::EngineHarness::Command> &commands = harness.commands();
  std::map<uint64_t, size_t> last;
  for (size_t index = 0; index < commands.size(); ++index)
    if (commands[index].kind == WorkKind::Prefill)
      for (const uint64_t lane : commands[index].lanes)
        last[lane] = index;
  for (size_t index = 0; index < commands.size(); ++index) {
    const test::EngineHarness::Command &command = commands[index];
    if (command.kind == WorkKind::Decode) {
      result.decodeMilliseconds += command.wallMilliseconds;
      continue;
    }
    uint32_t rows = 0, cold = 0;
    for (size_t lane = 0; lane < command.lanes.size(); ++lane) {
      rows += command.rows[lane];
      cold += sends.at(command.lanes[lane]).first == LoadRole::Cold ? command.rows[lane] : 0;
    }
    result.shortCommands += rows < mac.profile->splitRows && last[command.lanes.front()] != index;
    result.prefillMilliseconds += command.wallMilliseconds;
    result.coldMilliseconds += rows ? command.wallMilliseconds * cold / rows : 0.0;
    if (!command.pass) {
      result.prefillRows += rows;
      result.coldRows += cold;
    }
  }
  return result;
}

// A level's numbers: each role's first tokens in seconds and the requests'
// times per output token in ms (spread), the event gaps' p99 and longest in
// ms, output tokens a second over the time clients sent in and to the last
// token, and the cold prompts' and the overdue long prompts' share of prefill.
std::string numbers(const LoadLevel &level, double milliseconds) {
  std::string result;
  const char *roles[] = {"agent", "chat", "cold", "short", "burst"};
  std::vector<double> all;
  for (size_t role = 0; role < level.firstTokens.size(); ++role) {
    const std::vector<double> &of = level.firstTokens[role];
    if (of.empty())
      continue;
    all.insert(all.end(), of.begin(), of.end());
    result += std::string(roles[role]) + " " + std::to_string(of.size()) + " TTFT " + spread(of, 1000.0) + " s; ";
  }
  return result + "all TTFT " + spread(all, 1000.0) + " s; per token " + spread(level.perToken, 1.0) +
         " ms; gaps p99 " + std::to_string(quantile(level.gaps, 0.99)) + " max " +
         std::to_string(level.longestGap) + " ms; " +
         std::to_string(1000.0 * double(level.outputTokens) / milliseconds) + " tok/s, " +
         std::to_string(1000.0 * double(level.outputTokens) / level.milliseconds) + " to the last token; prefill " +
         std::to_string(level.prefillRows) + " rows in " + std::to_string(level.prefillMilliseconds / 1000.0) +
         " s, the cold prompts' " + std::to_string(100.0 * double(level.coldRows) / double(level.prefillRows)) +
         "% of the rows and " + std::to_string(100.0 * level.coldMilliseconds / level.prefillMilliseconds) +
         "% of the time, overdue long prompts " +
         std::to_string(100.0 * longPrompts(level) / level.prefillMilliseconds) + "% of it; decode " +
         std::to_string(level.decodeMilliseconds / 1000.0) + " s";
}

// The load scenario on a Mac's fakes: each cause's contended units take G and
// a tenth at their p99, or on the 48 GB Mac, whose Neural Engine split takes
// commands from 517 rows, every prefill command holds that many rows but one
// that ends its leader's prompt, and no more of the others than the engine cut
// at the state a waiting request starts from or whose capture it refused
// (captureCuts), counted, not each matched to its cut; a lane's decode gap
// holds one unit and a decode command; and the units overdue long prompts led
// take at most the long-prompt share of prefill time and one unit. 64
// clients' short prompts, where memory holds kHeldLanes of the 64 lanes, wait
// for a lane, not for prefill: their order shares the wait out and does not
// change its mean, what arrival order would have each wait. Past their first
// requests their first tokens come at a p99 of at most the time after which
// a passed-over prompt is overdue and kMeanWaits of that mean. Four clients on
// the 48 GB Mac at 24 lanes, two agents, a chat and long prompts, give the chat
// 95% of its first tokens within kChatMilliseconds, as 1.8.2 did on the Mac
// within 5.8 s: a long prompt leads a chat only once as many times its own
// prefill kept it waiting as a batch has other lanes (Scheduler::overdueAfter);
// led after a few units of G they came within 7.1 s. By default four clients
// for five minutes on the 48 GB Mac, at eight lanes and at 24, and the M6, and
// the short prompts; SPLASH_SIM_LOAD replays other levels for the benchmark's
// 15 minutes, as Mac:clients, or Mac:clients:lanes where memory holds fewer
// than the server's, and a comma between them (48g:8, m6:16, 48g-qwen4:64:54),
// and notes each, at the long-prompt share SPLASH_SIM_LOAD_SHARE sets, the
// engine's by default, and the clients' waits SPLASH_SIM_LOAD_SEED draws.
constexpr uint32_t kHeldLanes = 54;
constexpr double kMeanWaits = 2.25, kChatMilliseconds = 6'000.0;
void testALoadMixBoundsItsUnits() {
  const char *share = std::getenv("SPLASH_SIM_LOAD_SHARE"), *seeded = std::getenv("SPLASH_SIM_LOAD_SEED");
  const double longPromptShare = share ? std::stod(share) : engine::EngineConfig{}.longPromptShare;
  const uint32_t seed = seeded ? static_cast<uint32_t>(std::stoul(seeded)) : 0;
  struct Level final {
    const LoadMac *mac = nullptr;
    uint32_t clients = 0, held = 0;
    double milliseconds = 0.0;
    // The most the chats' first tokens take at their p95.
    double chatMilliseconds = std::numeric_limits<double>::infinity();
  };
  std::vector<Level> levels{{&kLoadMacs[0], 4, kLoadMacs[0].lanes, 300'000.0},
                            {&kLoadMacs[1], 4, kLoadMacs[1].lanes, 300'000.0},
                            {&kLoadMacs[3], 64, kHeldLanes, 300'000.0},
                            {&kLoadMacs[4], 4, kLoadMacs[4].lanes, 300'000.0, kChatMilliseconds}};
  if (const char *named = std::getenv("SPLASH_SIM_LOAD")) {
    levels.clear();
    for (const auto part : std::views::split(std::string_view(named), ',')) {
      const std::string level(part.begin(), part.end());
      const size_t colon = level.find(':'), second = level.find(':', colon + 1);
      const auto mac =
          std::ranges::find(kLoadMacs, level.substr(0, colon), [](const LoadMac &m) { return std::string(m.name); });
      require(colon != std::string::npos && mac != kLoadMacs.end(), "SPLASH_SIM_LOAD names no Mac at " + level);
      const auto number = [&](size_t at) { return static_cast<uint32_t>(std::stoul(level.substr(at + 1))); };
      levels.push_back({&*mac, number(colon), second == std::string::npos ? mac->lanes : number(second), 900'000.0});
    }
  }
  for (const auto &[mac, clients, held, milliseconds, chatMilliseconds] : levels) {
    const LoadLevel level = replayLoad(*mac, clients, held, seed, milliseconds, longPromptShare);
    const std::string name = std::string(mac->name) + " at " + std::to_string(clients) + " clients, " +
                             std::to_string(held) + " lanes, long-prompt share " + std::to_string(longPromptShare);
    std::string units;
    for (const engine::SchedulerSnapshot::Units &of : level.scheduler.units)
      units += std::to_string(of.milliseconds.count) + " of " +
               std::to_string(of.milliseconds.count ? of.rows / of.milliseconds.count : 0) + " rows, p99 " +
               std::to_string(of.milliseconds.p99Milliseconds) + " ms, max " +
               std::to_string(of.milliseconds.maximumMilliseconds) + "; ";
    note(name + ": " + numbers(level, milliseconds) + "; units uncontended, cut, at the floor, rests and passes: " +
         units);
    const auto of = [&](engine::UnitCause cause) {
      return level.scheduler.units[static_cast<size_t>(cause)].milliseconds;
    };
    const double gap = level.scheduler.decodeGapTargetMilliseconds;
    for (const engine::UnitCause cause : {engine::UnitCause::Cut, engine::UnitCause::Floor, engine::UnitCause::Rest})
      require(mac->profile->splitRows || of(cause).p99Milliseconds <= kWholeRest * gap,
              name + ": contended units of a cause took " + std::to_string(of(cause).p99Milliseconds) +
                  " ms at their p99");
    require(level.shortCommands <= level.captureCuts,
            name + ": " + std::to_string(level.shortCommands) +
                " prefill commands below the split's least rows did not end their leader's prompt, past the " +
                std::to_string(level.captureCuts) + " cut at a state");
    // A lane's gap holds a contended unit and a decode command of any width.
    double contended = 0.0, decode = 0.0;
    for (const engine::UnitCause cause :
         {engine::UnitCause::Cut, engine::UnitCause::Floor, engine::UnitCause::Rest, engine::UnitCause::GroupPass})
      contended = std::max(contended, of(cause).maximumMilliseconds);
    for (uint32_t width = 1; width <= std::min(clients, held); ++width)
      decode = std::max(decode, decodeCommand(*mac->profile, width, 1.0, 0));
    require(level.longestGap <= contended + decode + 1e-6,
            name + ": a decode gap of " + std::to_string(level.longestGap) + " ms held more than its longest unit, " +
                std::to_string(contended) + " ms, and a decode command");
    const double longest = std::max(contended, of(engine::UnitCause::Uncontended).maximumMilliseconds);
    require(longPrompts(level) <= longPromptShare * level.prefillMilliseconds + longest,
            name + ": overdue long prompts led " + std::to_string(longPrompts(level)) + " ms of " +
                std::to_string(level.prefillMilliseconds) + " ms of prefill");
    const std::vector<double> &shorts = level.firstTokens[static_cast<size_t>(LoadRole::Short)];
    const double overdue = (engine::Scheduler::kOvertakeLanes - 1) * gap * (1.0 + engine::EngineConfig{}.decodeShare);
    require(quantile(shorts, 0.99) <= overdue + kMeanWaits * mean(shorts),
            name + ": the short prompts' first tokens came at a p99 of " + std::to_string(quantile(shorts, 0.99)) +
                " ms and a mean of " + std::to_string(mean(shorts)) + " ms");
    const double chats = quantile(level.firstTokens[static_cast<size_t>(LoadRole::Chat)], 0.95);
    require(chats <= chatMilliseconds,
            name + ": the chats' first tokens came at a p95 of " + std::to_string(chats) + " ms");
  }
}

// Steady attended traffic: a Foreground lane decodes without end and a
// Foreground prompt of 1,024 tokens, 32 of output, arrives every 8 s. Beside
// it a Normal and a Background request of 1,024-token prompts, which strict
// priority never started with lanes free, make progress at least every 10 s
// and 20 s (Scheduler::promoteStarved) and two commands: the one under way as
// a span ends, whole where it runs in passes with the decodes between them,
// and the first of its own. What each promotion costs the Foreground work,
// its decode and its prompts' first tokens against the same traffic alone, is
// noted.
struct Attended final {
  size_t foregroundTokens = 0;
  // The longest command, a command in passes from its first pass to its last.
  double longestFirstToken = 0.0, longestCommand = 0.0;
  std::vector<double> normal, background;
  size_t normalDispatches = 0, backgroundDispatches = 0;
};
Attended attendedTraffic(const test::TimingProfile &profile, bool starved, double span = 120'000.0) {
  TimedHarness served(profile);
  test::EngineHarness &harness = served.harness;
  const auto submit = [&](uint64_t id, uint32_t output, engine::RequestPriority priority) {
    engine::EngineRequest request = harness.request(id, prompt(id, 1024));
    request.maxNewTokens = output;
    request.priority = priority;
    request.returnProgress = id == 2 || id == 3;
    request.deadlineMilliseconds = harness.now() + 3'600'000.0;
    served.submitted[id] = harness.now();
    harness.engine.submit(std::move(request));
  };
  submit(1, 100'000, engine::RequestPriority::Foreground);
  harness.runUntil([&] { return served.ttft(1).has_value(); }, "the Foreground lane did not start");
  const double from = harness.now();
  const size_t decoded = harness.events.outputs[1].size();
  if (starved) {
    submit(2, 100'000, engine::RequestPriority::Normal);
    submit(3, 100'000, engine::RequestPriority::Background);
  }
  Attended result;
  // A discarded pass and a replay of rows already seen earn no progress.
  // Observe the committed prompt position and emitted tokens on each tick.
  result.normal = result.background = {from};
  std::array<uint32_t, 2> rows{};
  std::array<size_t, 2> tokens{};
  const auto until = [&](double end) {
    harness.runUntil(
        [&] {
          if (starved)
            for (uint64_t id : {2u, 3u}) {
              const auto &reported = harness.events.progress[id];
              const uint32_t processed = reported.empty() ? 0 : reported.back();
              const size_t generated = harness.events.outputs[id].size();
              if (processed > rows[id - 2] || generated > tokens[id - 2]) {
                (id == 2 ? result.normal : result.background).push_back(harness.now());
                rows[id - 2] = std::max(rows[id - 2], processed);
                tokens[id - 2] = generated;
              }
            }
          return harness.now() >= end;
        },
        "the traffic did not move");
  };
  uint64_t next = 10;
  for (double arrival = from; arrival < from + span; arrival += 8'000.0) {
    until(arrival);
    submit(next++, 32, engine::RequestPriority::Foreground);
  }
  until(from + span);
  result.foregroundTokens = harness.events.outputs[1].size() - decoded;
  for (uint64_t id = 10; id < next; ++id)
    if (const std::optional<double> ttft = served.ttft(id))
      result.longestFirstToken = std::max(result.longestFirstToken, *ttft);
  // Keep dispatch counts to distinguish a request that never ran from
  // one whose work was repeatedly discarded.
  double commandStart = 0.0, commandEnd = 0.0;
  for (const test::EngineHarness::Command &command : harness.commands()) {
    const double end = command.startMilliseconds + command.wallMilliseconds;
    result.longestCommand = std::max(result.longestCommand, command.wallMilliseconds);
    if (command.kind == WorkKind::Prefill) {
      if (!command.pass)
        commandStart = command.startMilliseconds;
      commandEnd = end;
      result.longestCommand = std::max(result.longestCommand, commandEnd - commandStart);
    }
    result.normalDispatches += std::ranges::count(command.lanes, uint64_t{2});
    result.backgroundDispatches += std::ranges::count(command.lanes, uint64_t{3});
  }
  result.normal.push_back(harness.now());
  result.background.push_back(harness.now());
  return result;
}

double longestWait(const std::vector<double> &progress) {
  double longest = 0.0;
  for (size_t index = 1; index < progress.size(); ++index)
    longest = std::max(longest, progress[index] - progress[index - 1]);
  return longest;
}

void testStarvedRequestsProgressBesideAttendedTraffic() {
  for (const test::TimingProfile *profile :
       {&test::kDense27B, &test::kFlint, &test::kStudio36FlashNextQ2, &test::kM6FlashNextQ2, &test::k35BStudio18G}) {
    const Attended alone = attendedTraffic(*profile, false), beside = attendedTraffic(*profile, true);
    const double step = 2 * beside.longestCommand;
    const double normal = longestWait(beside.normal), background = longestWait(beside.background);
    require(normal <= 10'000.0 + step && background <= 20'000.0 + step,
            std::string(profile->name) + ": Normal " + std::to_string(beside.normal.size() - 2) + " advances in " +
                std::to_string(beside.normalDispatches) + " dispatches, Background " +
                std::to_string(beside.background.size() - 2) + " in " +
                std::to_string(beside.backgroundDispatches) + "; the Normal request waited " + std::to_string(normal) +
                " ms for progress and the Background one " + std::to_string(background) +
                " ms beside steady Foreground traffic, past 10 and 20 s and two commands of " +
                std::to_string(beside.longestCommand) + " ms");
    note(std::string(profile->name) + ": beside steady Foreground traffic a Normal request made progress " +
         std::to_string(beside.normal.size() - 2) + " times in 120 s, at most " + std::to_string(normal) +
         " ms apart, a Background one " + std::to_string(beside.background.size() - 2) + " times, " +
         std::to_string(background) + " ms; the Foreground lane decoded " + std::to_string(beside.foregroundTokens) +
         " tokens against " + std::to_string(alone.foregroundTokens) + " alone, its prompts' longest first token " +
         std::to_string(beside.longestFirstToken) + " ms against " + std::to_string(alone.longestFirstToken));
  }
}

// Three Normal decoders leave a Background prompt one lane. Once it
// starts at Normal, another Normal start should wait through its passes
// as it would with a free lane. A real memory refusal still takes it.
void testLanePressureWhileAPromotedCommandRuns() {
  enum class Cause { Lane, Memory, Cancel };
  for (const Cause cause : {Cause::Lane, Cause::Memory, Cause::Cancel}) {
    TimedHarness served(test::kM6FlashNextQ2);
    test::EngineHarness &h = served.harness;
    const uint64_t decoders = cause == Cause::Memory ? 2 : 3;
    for (uint64_t id = 1; id <= decoders; ++id)
      served.submit(id, prompt(id, 40), 100'000);
    h.runUntil([&] { return served.ttft(decoders).has_value(); }, "the decoders did not start");
    h.model.prefillAnchor = true;
    engine::EngineRequest lower = h.request(4, prompt(4, 2048));
    lower.priority = engine::RequestPriority::Background;
    lower.deadlineMilliseconds = h.now() + 120'000.0;
    lower.maxNewTokens = 1;
    h.engine.submit(std::move(lower));
    h.runUntil(
        [&] {
          const auto &command = h.commands().back();
          return command.kind == WorkKind::Prefill && command.lanes == std::vector<uint64_t>{4};
        },
        "the Background prompt did not start");
    require(h.engine.snapshot().activeRequests.back().scheduledPriority == engine::RequestPriority::Normal,
            "the Background prompt did not run at Normal");
    if (cause == Cause::Memory)
      h.model.beginGrowthBlocked = [&] { return h.model.lastBeginId == 5 && h.model.requests.at(4).resident; };
    if (cause == Cause::Cancel)
      h.engine.cancel(4, h.now());
    served.submit(5, prompt(5, 24), 1);
    h.runUntil([&] { return served.ttft(5).has_value(); }, "the new prompt did not finish");
    const engine::EngineSnapshot counts = h.engine.snapshot();
    require(counts.prioritySuspensions == (cause == Cause::Memory) && counts.cancelled == (cause == Cause::Cancel) &&
                h.events.tokenTimes.contains(4) == (cause == Cause::Lane),
            "a start discarded work it should wait behind, or a cancelled or displaced lane blocked the start");
    for (uint64_t id = 1; id <= decoders; ++id)
      h.engine.cancel(id, h.now());
    h.runUntilIdle();
    require(!h.engine.snapshot().failed && !h.engine.snapshot().timedOut, "the test did not drain cleanly");
  }
}

// Three decoders leave one lane for a long prompt. Foreground turns
// arrive during its passes. Each must answer, and the long prompt must
// finish beside the decoders once the arrivals stop.
void testInterruptedPrefillRecoversWithAllLanesBusy() {
  TimedHarness served(test::kM6FlashNextQ2);
  auto &h = served.harness;
  h.model.decodeTokens = 1;
  for (uint64_t id : {1, 2, 3})
    served.submit(id, prompt(id, 40), 100'000);
  h.runUntil([&] { return served.ttft(1) && served.ttft(2) && served.ttft(3); }, "the decoders did not start");
  served.submit(4, prompt(4, 16'384), 1);
  for (uint64_t id : {5, 6, 7}) {
    h.runUntil([&] {
      const auto &command = h.commands().back();
      return command.kind == WorkKind::Prefill && command.pass && command.lanes.front() == 4;
    }, "the long prompt did not resume its passes");
    auto turn = h.request(id, prompt(id, 24));
    turn.priority = engine::RequestPriority::Foreground;
    turn.deadlineMilliseconds = h.now() + 120'000.0;
    h.engine.submit(std::move(turn));
    h.runUntil([&] { return h.events.usage.contains(id); }, "a Foreground request stalled");
    require(h.events.outputs.at(id).size() == 1, "a Foreground reply was lost or repeated");
  }
  h.runUntil([&] { return h.events.usage.contains(4); }, "the interrupted prompt did not finish");
  const auto counts = h.engine.snapshot();
  require(counts.prioritySuspensions && counts.scheduler.abandonedPassCommands && !counts.resourceSuspensions,
          "lane pressure did not interrupt the prefill");
  require(h.events.outputs.at(4).size() == 1 && !counts.failed && !counts.timedOut,
          "the resumed prompt failed or repeated its output");
  for (uint64_t id : {1, 2, 3}) {
    require(!h.events.usage.contains(id) && h.events.outputs.at(id).size() > 1,
            "a decoder stalled or had to finish before the prompt could resume");
    h.engine.cancel(id, h.now());
  }
  h.runUntilIdle();
}

// A suspended decoder loses all checkpoints, ages to Foreground, then
// begins rebuilding 64K tokens. A new Foreground start may wait for
// that command but must not wait for a second group of old rows.
void testPromotionDoesNotProtectAnEntireReplay() {
  using Priority = engine::RequestPriority;
  TimedHarness served(test::kM6FlashNextQ2);
  auto &h = served.harness;
  const auto submit = [&](uint64_t id, uint32_t rows, Priority priority) {
    auto request = h.request(id, prompt(id, rows));
    request.priority = priority;
    request.maxNewTokens = 100'000;
    request.deadlineMilliseconds = h.now() + 3'600'000.0;
    h.engine.submit(std::move(request));
  };
  submit(1, 65'536, Priority::Background);
  h.runUntil([&] { return h.events.outputs[1].size() >= kTokensPerCommand; }, "the long lane did not decode");
  for (uint64_t id : {2, 3, 4})
    submit(id, 24, id == 2 ? Priority::Normal : Priority::Foreground);
  h.runUntil([&] { return !h.events.outputs[2].empty() && !h.events.outputs[3].empty() && !h.events.outputs[4].empty(); },
             "the other lanes did not fill");
  submit(5, 24, Priority::Foreground);
  h.runUntil([&] { return !h.model.requests.at(1).resident && !h.engine.commandInFlight(); },
             "the long lane did not suspend");
  require(test::takeStates(h.cache, {.cls = engine::ClaimClass::InService, .reach = engine::ReclaimClass::InUse}),
          "no checkpoints to reclaim");
  const double afterPromotion = h.now() + 22'000.0;
  h.runUntil([&] { return h.now() >= afterPromotion; }, "the waiting lane did not age");
  h.engine.cancel(5, h.now());
  const auto replay = [](const test::EngineHarness::Command &c) {
    return c.kind == WorkKind::Prefill && !c.pass && std::ranges::count(c.lanes, uint64_t{1});
  };
  h.runUntil([&] { return replay(h.commands().back()); }, "the long lane did not replay");
  const auto snapshot = h.engine.snapshot();
  const auto lane = std::ranges::find_if(snapshot.activeRequests, [](const auto &r) { return r.id == 1; });
  require(lane != snapshot.activeRequests.end() && !lane->promptProcessed &&
              lane->scheduledPriority == Priority::Foreground,
          "the lane did not start a promoted replay from zero");
  const auto first = h.commands().size() - 1;
  submit(6, 24, Priority::Foreground);
  h.runUntil([&] { return !h.events.outputs[6].empty(); }, "the new Foreground prompt did not answer");
  require(std::ranges::count_if(std::span(h.commands()).subspan(first), replay) == 1,
          "the new Foreground prompt waited for another group of old rows");
  for (uint64_t id : {1, 2, 3, 4, 6})
    h.engine.cancel(id, h.now());
  h.runUntilIdle();
}

// Three simultaneous requests with the 35B's state write-behind. By
// default the first 60K prefill takes a store chunk as the 40K decodes.
std::vector<std::vector<uint32_t>> burst(Serving &serving, const std::function<void()> &observe,
                                         std::array<uint32_t, 3> sizes = {40'000, 60'000, 60'000},
                                         uint32_t output = 512) {
  serving.fixture.executor.keptTier = std::make_shared<test::OffloadControl>();
  serving.fixture.executor.keptTier->ready = true;
  std::vector<std::vector<uint32_t>> prompts;
  for (const uint32_t tokens : sizes) {
    const uint64_t id = prompts.size() + 1;
    prompts.push_back(prompt(id, tokens));
    serving.submit(id, prompts.back(), output);
  }
  serving.run([&] { return serving.ended.size() == 3; }, observe, "the burst did not end");
  serving.checkCompleted();
  return prompts;
}

// The block each prompt's resume point sits on, none without one. A probe leaves the LRU as it is.
std::vector<std::optional<uint64_t>> resumeBlocks(Serving &serving,
                                                  const std::vector<std::vector<uint32_t>> &prompts) {
  std::vector<std::optional<uint64_t>> result;
  for (const std::vector<uint32_t> &tokens : prompts) {
    const engine::CacheProbe probe = serving.fixture.cache.probe(tokens, {});
    const std::span<const uint64_t> chain = probe.restoredChain();
    result.push_back(chain.empty() ? std::nullopt : std::optional<uint64_t>(chain.back()));
  }
  return result;
}

// A second lane's state no longer fits beside a 60K prompt. The other
// two requests wait while their predecessors decode, then use the freed
// memory in turn. Resend the first prompt after both have displaced it.
void testLongBurstQueuesThenRestoresTheOldestPrompt() {
  const Machine &machine = k35BStudio18G;
  Serving serving(machine);
  std::set<uint64_t> waited;
  const auto observe = [&] {
    const engine::EngineSnapshot counts = serving.fixture.loop.statusSnapshot();
    const engine::SchedulerSnapshot &schedule = counts.scheduler;
    require(schedule.prefilling + schedule.decoding <= 1 && serving.experts->units() == machine.store.cap,
            at(machine) + "the long burst overlapped lanes or took a store chunk");
    if (schedule.decoding && schedule.waitingResources)
      for (const auto &request : counts.activeRequests)
        if (request.phase == engine::Phase::WaitingResources)
          waited.insert(request.id);
  };
  const auto prompts = burst(serving, observe, {60'000, 60'000, 60'000}, 2'000);
  require(waited.size() == 2, at(machine) + "expected two requests to wait beside a decoder");
  // Only the final page needs recomputing. Check the rows the executor
  // actually processed against the cache probe before the resend.
  const auto &oldest = prompts.front();
  const uint32_t cached = serving.fixture.cache.probe(oldest, {}).cachedTokens();
  test::Executor &model = serving.fixture.executor;
  const uint32_t reads = model.diskReads, rows = model.prefillRows;
  model.restoreControl->ready = true;
  serving.submit(4, oldest, kTokensPerCommand);
  serving.run([&] { return !serving.active(4); }, {}, "the oldest prompt did not finish on resend");
  serving.checkCompleted();
  require(model.diskReads > reads && oldest.size() - cached <= engine::KvCache::pageTokens &&
              model.prefillRows - rows == oldest.size() - cached,
          at(machine) + "the oldest prompt did not resume from its disk state at the cached boundary");
  note(at(machine) + "three 60K prompts finished 2,000 tokens each, the first restored " +
       std::to_string(cached) + " tokens on resend");
}

// The 35B (store floor 0.85 of its cap) after a burst of a 40K and two 60K prompts that took a store chunk: the
// chunk comes back no sooner than a quiet period after the burst took it and within a minute of the
// last request's end, from cache that frees now (copied or dead cache, and the one state the idle
// staging buffer writes): no demotion starts for it, the newest conversation's resume point stays in
// RAM, and the copies written ahead while idle stay within the chunk.
void testRegrowthAfterABurstTakesOnlyCacheThatFreesNow() {
  const Machine &machine = k35BStudio18G;
  Serving serving(machine);
  std::vector<std::pair<double, uint32_t>> moves;
  const auto observe = [&] {
    if (const uint32_t units = serving.experts->units(); moves.empty() ? units != machine.store.cap
                                                                        : units != moves.back().second)
      moves.emplace_back(serving.now(), units);
  };
  const std::vector<std::vector<uint32_t>> prompts = burst(serving, observe);
  require(moves.size() == 1 && moves.front().second == machine.store.cap - 1,
          at(machine) + "the burst did not take exactly one store chunk");
  const double taken = moves.front().first, ended = serving.now();
  const std::optional<uint64_t> newest = resumeBlocks(serving, prompts).back();
  require(newest && serving.fixture.cache.stateResident(*newest),
          at(machine) + "the burst did not leave its newest conversation a resume point in RAM");
  const engine::CacheSnapshot idle = serving.fixture.cache.snapshot();
  serving.run([&] { return serving.now() >= ended + 90'000.0; }, observe, "the idle time did not pass");
  const engine::CacheSnapshot regrown = serving.fixture.cache.snapshot();
  const double copiedBytes = double(regrown.kvTier.copies - idle.kvTier.copies) * double(machine.pageBytes);
  require(moves.size() == 2 && moves.back().second == machine.store.cap &&
              moves.back().first >= taken + 1000.0 * engine::kRegrowQuietSeconds &&
              moves.back().first <= ended + 60'000.0,
          at(machine) + "the store did not regrow its chunk between a quiet period after the burst took it and " +
              "a minute after the last request");
  require(serving.fixture.cache.stateResident(*newest) && regrown.kvTier.demotions == idle.kvTier.demotions &&
              copiedBytes <= double(machine.store.unitBytes),
          at(machine) + "regrowth took the newest resume point, demoted cache to take it, or copied more than " +
              "a chunk ahead");
  note(at(machine) + "the burst took a chunk at " + std::to_string(taken / 1000.0) + " s, the last request ended at " +
       std::to_string(ended / 1000.0) + " s, the chunk came back at " + std::to_string(moves.back().first / 1000.0) +
       " s after " + std::to_string(copiedBytes / double(1 << 20)) + " MiB of copies while idle");
}

// Critical pressure after the same burst, macOS's level sampled every half second for 6 s: each settled
// second takes about the margin, cache that frees now before the store's chunk above its floor, never
// the store below its floor, and the newest resume point stays in RAM while older cache covers the
// margin.
void testCriticalTakesTheMarginASecondAndKeepsTheResumePoint() {
  const Machine &machine = k35BStudio18G;
  constexpr double critical = 44'000.0, normal = 50'000.0;
  std::vector<test::HostEvent> script;
  for (double at = critical; at < normal; at += 500.0)
    script.push_back({at, machine.otherBytes, engine::MemoryPressure::Critical});
  script.push_back({normal, machine.otherBytes, engine::MemoryPressure::Normal});
  Serving serving(machine, std::move(script));
  const std::vector<std::vector<uint32_t>> prompts = burst(serving, {});
  const auto held = [&] {
    return serving.fixture.memory->held("kv") + serving.fixture.memory->held("states") +
           uint64_t{serving.experts->units()} * machine.store.unitBytes;
  };
  const std::optional<uint64_t> newest = resumeBlocks(serving, prompts).back();
  require(serving.now() < critical && serving.experts->units() == machine.store.floor + 1 && newest &&
              serving.fixture.cache.stateResident(*newest),
          at(machine) + "the burst did not leave a store chunk above the floor and a resume point in RAM");
  // What each critical pass took, of the cache, the states and the store,
  // and whether the newest resume point stayed in RAM.
  struct Pass final {
    double at = 0.0;
    uint64_t bytes = 0;
    uint32_t units = 0;
    bool resumePoint = false;
  };
  std::vector<Pass> passes;
  uint64_t last = held();
  uint32_t lowest = serving.experts->units();
  serving.run([&] { return serving.now() >= normal + 5'000.0; }, [&] {
    lowest = std::min(lowest, serving.experts->units());
    if (const uint64_t now = held(); now < last) {
      passes.push_back(
          {serving.now(), last - now, serving.experts->units(), serving.fixture.cache.stateResident(*newest)});
      last = now;
    }
  }, "the critical episode did not pass");
  require(passes.size() >= 2 && std::ranges::all_of(passes, [&](const Pass &pass) {
            return pass.at >= critical && pass.at < normal && pass.bytes < 2 * engine::kHostMarginBytes;
          }) && passes[0].bytes >= engine::kHostMarginBytes &&
              passes[1].at - passes[0].at >= engine::kHostSettleMilliseconds,
          at(machine) + "a critical pass took more or less than about the margin, or two ran within a settled second");
  require(passes[0].units == machine.store.floor + 1 && lowest == machine.store.floor,
          at(machine) + "critical pressure took the store before the cache that frees now, or below its floor");
  require(passes[0].resumePoint,
          at(machine) + "critical pressure took the newest resume point while older cache covered the margin");
  std::string taken;
  for (const Pass &pass : passes)
    taken += " " + std::to_string(pass.bytes >> 20) + " MiB at " + std::to_string(pass.at / 1000.0) + " s" +
             (pass.resumePoint ? "" : ", the resume point with it") + ";";
  note(at(machine) + "critical passes took" + taken);
}

// A younger short prompt, as a resend's uncached rows, starts beside a
// running prefill that leads an older, longer prompt refused memory: the
// refusal holds back only the starts the scheduler wants after it, and the
// refused prompt's claim holds no room while the scheduler does not want it.
void testAResendStartsBesideARefusedLongerPrompt() {
  test::LandingUnit landing{1ULL << 30};
  TimedHarness served(test::kDense27B, test::FakeMemory::Config{});
  test::EngineHarness &harness = served.harness;
  engine::MemoryLedger &ledger = harness.governor->ledger();
  harness.model.laneFootprintBytes = 64 << 10;
  const auto waiting = [&](uint64_t id) {
    return std::ranges::any_of(ledger.claims(), [&](const auto &entry) {
      return entry.second.spec.requestId == id && entry.second.waiting;
    });
  };
  const auto phase = [&](uint64_t id) {
    for (const engine::ActiveRequestSnapshot &active : harness.engine.snapshot().activeRequests)
      if (active.id == id)
        return active.phase;
    return engine::Phase::Completed;
  };
  // P (30K) finds no free lane at its first attempt, so R (45K), which
  // arrived after it, is tried alone and refused memory that lands later.
  harness.model.maximumLanes = 0;
  served.submit(1, prompt(1, 30'000), kTokensPerCommand);
  static_cast<void>(harness.tick());
  harness.model.maximumLanes = model::ExecutionLimits::defaultLanes;
  harness.memory->hold("limit", harness.governor->snapshot().headroomBytes - 32);
  ledger.addSource(landing);
  served.submit(2, prompt(2, 45'000), kTokensPerCommand);
  static_cast<void>(harness.tick());
  require(waiting(2) && !harness.model.requests.contains(1) && !harness.model.requests.contains(2),
          "the longer prompt was not refused memory that lands later");
  harness.memory->release("limit", harness.memory->held("limit"));
  landing.landed = true;
  harness.runUntil([&] { return harness.model.requests.contains(1); }, "P did not start at its retry");
  // S (1.5K) arrives while P prefills.
  served.submit(3, prompt(3, 1536), kTokensPerCommand);
  bool heldRoom = false;
  harness.runUntil(
      [&] {
        heldRoom = heldRoom || (waiting(2) && phase(2) != engine::Phase::WaitingResources);
        return test::idle(harness.engine);
      },
      "the prompts did not finish");
  const auto first = [&](uint64_t id) { return harness.events.tokenTimes.at(id).front(); };
  require(first(3) < first(1),
          "the younger short prompt waited for P's prefill behind the refused one: its first token at " +
              std::to_string(first(3) / 1000.0) + " s, P's at " + std::to_string(first(1) / 1000.0) + " s");
  require(!heldRoom, "the refused prompt's claim held room while the scheduler did not want it");
  require(first(2) > first(1) && harness.events.completedCount == 3 && harness.events.failedCount == 0,
          "the refused prompt did not start after P, or a prompt failed");
  note("the 27B's 1.5K prompt answered " + std::to_string(*served.ttft(3) / 1000.0) +
       " s after it arrived beside P's 30K prefill and a refused 45K prompt; P answered at " +
       std::to_string(*served.ttft(1) / 1000.0) + " s");
}

// The 35B on the Studio: eight closed-loop workers resend their ~8.6K-token
// conversations, cached but for their last rows, while a 38,133-token prompt
// nothing caches waits. Each command that serves the resends runs a few
// hundred rows, yet the cold prompt waits behind prefill commands that serve
// later arrivals only until they and the decode before each took, for each of a
// full batch's other lanes, what its own prompt takes to prefill in commands
// of a chunk, each with its fixed part, within the fifth its cost line may
// misprice that by, and then behind at most one of each other lane's as it
// waits for one to free, which it takes and leads.
void testAColdPromptStartsOnceOverdueAmidCachedResends() {
  constexpr uint32_t kWorkers = 8, kOutput = 64, kOtherLanes = model::ExecutionLimits::defaultLanes - 1;
  constexpr uint32_t kColdRows = 38'133, kCommandRows = model::ExecutionLimits::prefillTokenBudget;
  const test::TimedWork work35B(test::k35BStudio18G);
  double own = 0.0;
  for (uint32_t at = 0; at < kColdRows; at += kCommandRows) {
    const model::PrefillLane command{at, std::min(kCommandRows, kColdRows - at)};
    own += work35B.times({&command, 1}, 0, 1).wallMilliseconds;
  }
  const double overdue = kOtherLanes * own;
  TimedHarness served(test::k35BStudio18G);
  test::EngineHarness &harness = served.harness;
  uint64_t nextId = 1;
  std::array<std::vector<uint32_t>, kWorkers> conversation;
  std::array<uint64_t, kWorkers> inFlight{};
  std::array<uint32_t, kWorkers> rounds{};
  const auto send = [&](uint32_t worker) {
    const uint64_t id = nextId++;
    const std::vector<uint32_t> turn = prompt(id, conversation[worker].empty() ? 8600 + 60 * worker : 8);
    conversation[worker].insert(conversation[worker].end(), turn.begin(), turn.end());
    served.submit(id, conversation[worker], kOutput);
    inFlight[worker] = id;
    ++rounds[worker];
  };
  // Runs the workers, each sending its next turn as its last one ends, until
  // `until`.
  const auto work = [&](const std::function<bool()> &until, std::string_view what) {
    const auto ended = [&](uint32_t worker) { return harness.events.usage.contains(inFlight[worker]); };
    while (!until()) {
      harness.runUntil(
          [&] { return until() || std::ranges::any_of(std::views::iota(0u, kWorkers), ended); }, what);
      for (uint32_t worker = 0; worker < kWorkers; ++worker)
        if (ended(worker))
          send(worker);
    }
  };
  for (uint32_t worker = 0; worker < kWorkers; ++worker)
    send(worker);
  work([&] { return std::ranges::all_of(rounds, [](uint32_t round) { return round >= 3; }); },
       "the workers did not finish their first turns");
  const uint64_t cold = nextId++;
  const size_t from = harness.commands().size();
  const double arrived = harness.now();
  served.submit(cold, prompt(cold, kColdRows), kTokensPerCommand);
  // From its arrival to its first prefill command, the time of the commands'
  // passes that served later arrivals and the decode before each, and those of
  // the commands that began once that time made it overdue.
  double took = 0.0, decoded = 0.0;
  uint32_t late = 0, cachedResends = 0;
  size_t seen = from;
  bool led = false;
  const auto first = [&] {
    for (; !led && seen < harness.commands().size(); ++seen) {
      const test::EngineHarness::Command &command = harness.commands()[seen];
      if (command.kind != WorkKind::Prefill) {
        decoded += command.wallMilliseconds;
        continue;
      }
      const double turn = command.wallMilliseconds + std::exchange(decoded, 0.0);
      led = std::ranges::count(command.lanes, cold) != 0;
      if (led || std::ranges::none_of(command.lanes, [&](uint64_t id) { return id > cold; }))
        continue;
      late += !command.pass && took >= 1.2 * overdue;
      took += turn;
    }
    return led || harness.now() >= arrived + 300'000.0;
  };
  work(first, "the workers and the cold prompt did not move");
  for (size_t index = 0; index < harness.events.startIds.size(); ++index)
    cachedResends += harness.events.startIds[index] > cold && harness.events.starts[index] >= 8000;
  require(cachedResends != 0, "the workers' resends did not start from their cached conversations");
  require(led && took >= 0.8 * overdue && late <= kOtherLanes,
          "the cold 38,133-token prompt " +
              (led ? "led after " + std::to_string((harness.now() - arrived) / 1000.0) + " s"
                   : std::string("had not led in 300 s")) +
              ", behind " + std::to_string(took) + " ms of later arrivals' commands and the decode before them, " +
              std::to_string(late) + " of them begun once it was overdue");
  note("the 35B's cold 38,133-token prompt led " + std::to_string((harness.now() - arrived) / 1000.0) +
       " s after it arrived, behind " + std::to_string(took) + " ms of commands, and the decode before them, of " +
       std::to_string(cachedResends) + " cached resends, " + std::to_string(late) +
       " of them begun once it was overdue");
}

// Two 16K cold prompts beside two clients whose 1,500-token prompts each
// follow the client's last reply of 43 tokens, on the 48 GB Mac's fakes: to
// both cold prompts' first tokens, the units overdue long prompts led take
// together at most the long-prompt share of the prefill time and a unit, not a
// share each, and the older answers first.
void testTwoColdPromptsShareTheLongPromptShare() {
  TimedHarness served(test::k48G27B);
  test::EngineHarness &harness = served.harness;
  served.submit(1, prompt(1, 16'400), 1);
  served.submit(2, prompt(2, 16'400), 1);
  std::array<uint64_t, 2> clients{100, 200};
  for (const uint64_t id : clients)
    served.submit(id, prompt(id, 1500), 43);
  harness.runUntil(
      [&] {
        for (uint64_t &id : clients)
          if (harness.events.usage.contains(id)) {
            ++id;
            served.submit(id, prompt(id, 1500), 43);
          }
        return served.ttft(1) && served.ttft(2);
      },
      "the cold prompts did not answer");
  // The prefill time and its longest command, the time of the commands a cold
  // prompt led while long, more than a chunk short of its end, and a client's
  // prompt waited for its first token, and the time /status counts overdue
  // long prompts took from the long-prompt share.
  double prefill = 0.0, longest = 0.0, ahead = 0.0, taken = 0.0;
  std::map<uint64_t, uint32_t> done;
  for (const test::EngineHarness::Command &command : harness.commands()) {
    if (command.kind != WorkKind::Prefill)
      continue;
    prefill += command.wallMilliseconds;
    longest = std::max(longest, command.wallMilliseconds);
    const auto waits = [&](const auto &sent) {
      const auto &[id, at] = sent;
      const std::optional<double> first = served.ttft(id);
      return id >= 100 && at <= command.startMilliseconds && (!first || at + *first > command.startMilliseconds) &&
             std::ranges::count(command.lanes, id) == 0;
    };
    const uint64_t leader = command.lanes.front();
    if (leader <= 2 && 16'400 - done[leader] > model::ExecutionLimits::prefillTokenBudget &&
        std::ranges::any_of(served.submitted, waits))
      ahead += command.wallMilliseconds;
    for (size_t lane = 0; lane < command.lanes.size(); ++lane)
      done[command.lanes[lane]] += command.rows[lane];
  }
  for (const engine::SchedulerSnapshot::Units &units : harness.engine.snapshot().scheduler.units)
    taken += units.longPromptMilliseconds;
  const double share = engine::EngineConfig{}.longPromptShare;
  require(std::max(ahead, taken) <= share * prefill + longest && *served.ttft(1) < *served.ttft(2),
          "the cold prompts led " + std::to_string(ahead) + " ms of " + std::to_string(prefill) +
              " ms of prefill, long, ahead of a waiting prompt, " + std::to_string(taken) +
              " ms taken from the long-prompt share, or the younger answered first");
  note("the 27B's two cold 16K prompts answered at " + std::to_string(*served.ttft(1) / 1000.0) + " and " +
       std::to_string(*served.ttft(2) / 1000.0) + " s beside two clients' 1.5K prompts, leading " +
       std::to_string(100.0 * ahead / prefill) + "% of the prefill time, long, ahead of a waiting prompt, " +
       std::to_string(100.0 * taken / prefill) + "% taken from the long-prompt share");
}

// Guard: random schedules of four requests on the Studio at 1 GiB less than 18G: prompts of 80K to 110K tokens, which
// memory holds only in part, as a conversation tree (each of the later three, in half the cases, an earlier one's
// conversation up to a random page of it and 2,000 to 20,000 tokens of its own), outputs of 64 to 1,504 tokens, each
// priority, arrivals within 2 s, and three seconds of macOS's critical pressure between the first minute and the
// third; then a short Normal turn on the first conversation's opening pages, 10 to 60 s after it arrived, which
// placement may start Resident on a Spill lane's prefix. Spill lanes keep their pages Full, so the lanes' growth and
// reads, the starts and the host's critical passes release the pages whose copies landed, between commands. Nothing
// breaks an engine rule (std::logic_error), the cache's invariants hold after every step, no claim's count of what it
// takes covered its need where its takes then did not (MemoryLedger::CountChecks), no lane yields outside the
// critical pressure and the 5 s after it where none yields at twice the limit but one a promotion runs beside a higher
// priority or one of its priority it ranks above (Scheduler::promoteStarved), and each request ends as it does where
// the limit and the host hold every request, at twice the limit: with the same output and finish reason (the fake
// model's tokens do not depend on the K/V it reads). SPLASH_SIM_RELEASE_SEEDS runs more seeds than the four.
void testRandomSchedulesWithReleasesEndAsWithoutThem() {
  Machine tight = kStudio18GLegacy;
  tight.name = "studio-17g";
  tight.limitBytes -= 1ULL << 30;
  Machine ample = kStudio18GLegacy;
  ample.name = "studio-ample";
  ample.limitBytes *= 2;
  ample.hostBytes *= 2;
  uint64_t releases = 0, promotedTotal = 0, tightReplayed = 0, ampleReplayed = 0;
  const char *seeds = std::getenv("SPLASH_SIM_RELEASE_SEEDS");
  const uint32_t count = seeds ? static_cast<uint32_t>(std::stoul(seeds)) : 4;
  for (uint32_t seed = 1; seed <= count; ++seed) {
    std::mt19937 random(seed);
    const auto pick = [&](uint32_t first, uint32_t last) {
      return std::uniform_int_distribution<uint32_t>(first, last)(random);
    };
    struct Arrival final {
      double at = 0.0;
      uint64_t id = 0;
      std::vector<uint32_t> tokens;
      uint32_t output = 0;
      engine::RequestPriority priority = engine::RequestPriority::Normal;
    };
    std::vector<Arrival> schedule;
    for (uint64_t id = 1; id <= 4; ++id) {
      Arrival arrival{.at = double(pick(0, 20)) * 100.0,
                      .id = id,
                      .tokens = prompt(1'000 * seed + id, pick(80'000, 110'000)),
                      .output = 8 * pick(8, 188),
                      .priority = static_cast<engine::RequestPriority>(pick(0, 2))};
      if (id > 1 && pick(0, 1)) {
        const Arrival &parent = schedule[pick(0, static_cast<uint32_t>(id) - 2)];
        const uint32_t pages = pick(1, static_cast<uint32_t>(parent.tokens.size() / engine::KvCache::pageTokens));
        arrival.at = std::max(arrival.at, parent.at);
        std::vector<uint32_t> tokens(parent.tokens.begin(),
                                     parent.tokens.begin() + pages * engine::KvCache::pageTokens);
        const std::vector<uint32_t> more = prompt(9'000 + 10 * seed + id, pick(2'000, 20'000));
        tokens.insert(tokens.end(), more.begin(), more.end());
        arrival.tokens = std::move(tokens);
      }
      schedule.push_back(std::move(arrival));
    }
    Arrival turn{.at = schedule.front().at + double(pick(10, 60)) * 1'000.0, .id = 5, .output = 64};
    turn.tokens.assign(schedule.front().tokens.begin(),
                       schedule.front().tokens.begin() + pick(32, 256) * engine::KvCache::pageTokens);
    const std::vector<uint32_t> question = prompt(9'500 + seed, 1'000);
    turn.tokens.insert(turn.tokens.end(), question.begin(), question.end());
    schedule.push_back(std::move(turn));
    std::ranges::sort(schedule, {}, &Arrival::at);
    const double critical = double(pick(60, 180)) * 1'000.0;
    const std::vector<test::HostEvent> script{
        {critical, tight.otherBytes, engine::MemoryPressure::Critical},
        {critical + 3'000.0, tight.otherBytes, engine::MemoryPressure::Normal}};
    // A run's yields outside the critical pressure and the 5 s after it, the calm ones and those of promoted
    // lanes or lanes of their priority, and the tokens it replayed after yields (resource_replay_tokens).
    size_t calmYields = 0, promotedYields = 0;
    uint64_t replayed = 0;
    const auto run = [&](const Machine &machine) {
      Serving serving(machine, &machine == &tight ? script : std::vector<test::HostEvent>{});
      size_t next = 0, yields = 0;
      calmYields = promotedYields = 0;
      const auto observe = [&] {
        if (!serving.fixture.loop.commandInFlight())
          serving.fixture.cache.checkInvariants();
        const std::vector<uint64_t> &suspended = serving.fixture.executor.suspendedIds;
        if (suspended.size() != yields && (serving.now() < critical || serving.now() > critical + 8'000.0)) {
          // A request promoted to run beside a higher priority (Scheduler::promoteStarved) holds memory that,
          // as memory runs short, it or a lane of its own priority it ranks above yields as that priority
          // (Engine::laneToYield): a yield is calm unless a lane of its priority, it or one in service, is
          // promoted.
          const std::vector<engine::ActiveRequestSnapshot> requests =
              serving.fixture.loop.statusSnapshot().activeRequests;
          for (size_t index = yields; index < suspended.size(); ++index) {
            const auto lane = std::ranges::find(requests, suspended[index], &engine::ActiveRequestSnapshot::id);
            const auto promoted = [&](const engine::ActiveRequestSnapshot &other) {
              return other.priority == lane->priority && other.scheduledPriority < other.priority &&
                     (other.id == lane->id || other.phase == engine::Phase::Prefill ||
                      other.phase == engine::Phase::Decode || other.phase == engine::Phase::WaitingMask);
            };
            ++(lane != requests.end() && std::ranges::any_of(requests, promoted) ? promotedYields : calmYields);
          }
        }
        yields = suspended.size();
      };
      while (serving.ended.size() < schedule.size()) {
        for (; next < schedule.size() && schedule[next].at <= serving.now(); ++next)
          serving.submit(schedule[next].id, schedule[next].tokens, schedule[next].output, schedule[next].priority);
        const double arrival = next < schedule.size() ? schedule[next].at : std::numeric_limits<double>::infinity();
        const size_t ended = serving.ended.size();
        serving.run([&] { return serving.ended.size() != ended || serving.now() >= arrival; }, observe,
                    "the schedule did not move", 1'800'000.0);
        require(serving.now() < 1'800'000.0, at(machine) + "seed " + std::to_string(seed) +
                                                  ": the requests did not end within 30 minutes");
      }
      require(serving.errors.empty(), at(machine) + "seed " + std::to_string(seed) + ": a request failed: " +
                                          (serving.errors.empty() ? std::string() : serving.errors.front()));
      const engine::MemoryLedger::CountChecks checks = serving.fixture.governor->snapshot().countChecks;
      require(checks.overcountedRuns == 0,
              at(machine) + "seed " + std::to_string(seed) + ": " + std::to_string(checks.overcountedRuns) + " of " +
                  std::to_string(checks.coveredRuns) + " claims whose count covered their need took less");
      releases += serving.fixture.cache.spillSnapshot().releases;
      replayed = serving.fixture.loop.statusSnapshot().resourceReplayTokens;
      return serving.endings;
    };
    const auto ends = run(tight);
    const size_t tightYields = calmYields;
    promotedTotal += promotedYields;
    tightReplayed += replayed;
    require(ends == run(ample), "seed " + std::to_string(seed) +
                                    ": a request ended otherwise than where the limit and the host hold them all");
    require(calmYields != 0 || tightYields == 0,
            "seed " + std::to_string(seed) + ": " + std::to_string(tightYields) +
                " lanes yielded at the tight limit outside the critical pressure, none at twice the limit");
    ampleReplayed += replayed;
  }
  require(releases != 0, "no schedule released a lane's pages");
  note("random schedules with " + std::to_string(releases) + " releases ended as where nothing was short; at the " +
       "tight limit " + std::to_string(promotedTotal) + " yields of promoted lanes or lanes of their priority " +
       "outside the critical pressure, and " + std::to_string(tightReplayed) + " tokens replayed after yields " +
       "against " + std::to_string(ampleReplayed) + " at twice the limit");
}

} // namespace

std::span<const test::TestCase> simTests() {
  static constexpr test::TestCase kTests[] = {
      {"testLongPromptBesideTwoDecoders", testLongPromptBesideTwoDecoders},
      {"testALoadMixBoundsItsUnits", testALoadMixBoundsItsUnits},
      {"testStarvedRequestsProgressBesideAttendedTraffic", testStarvedRequestsProgressBesideAttendedTraffic},
      {"testLanePressureWhileAPromotedCommandRuns", testLanePressureWhileAPromotedCommandRuns},
      {"testInterruptedPrefillRecoversWithAllLanesBusy", testInterruptedPrefillRecoversWithAllLanesBusy},
      {"testPromotionDoesNotProtectAnEntireReplay", testPromotionDoesNotProtectAnEntireReplay},
      {"testChurnKeepsTheStoreThroughAHostEpisode", testChurnKeepsTheStoreThroughAHostEpisode},
      {"testChurnKeepsItsBoundsWhereLanesConvert", testChurnKeepsItsBoundsWhereLanesConvert},
      {"testSpillChurnResumesSuspendedLanes", testSpillChurnResumesSuspendedLanes},
      {"testLongBurstQueuesThenRestoresTheOldestPrompt", testLongBurstQueuesThenRestoresTheOldestPrompt},
      {"testRegrowthAfterABurstTakesOnlyCacheThatFreesNow", testRegrowthAfterABurstTakesOnlyCacheThatFreesNow},
      {"testCriticalTakesTheMarginASecondAndKeepsTheResumePoint",
       testCriticalTakesTheMarginASecondAndKeepsTheResumePoint},
      {"testAResendStartsBesideARefusedLongerPrompt", testAResendStartsBesideARefusedLongerPrompt},
      {"testAColdPromptStartsOnceOverdueAmidCachedResends",
       testAColdPromptStartsOnceOverdueAmidCachedResends},
      {"testTwoColdPromptsShareTheLongPromptShare", testTwoColdPromptsShareTheLongPromptShare},
      {"testRandomSchedulesWithReleasesEndAsWithoutThem", testRandomSchedulesWithReleasesEndAsWithoutThem},
  };
  return kTests;
}

int main(int argc, char **argv) {
  const test::TestGroup groups[] = {{"sim", simTests()}};
  return test::runTests("engine-sim", groups, argc, argv, [] { test::metalStatistics() = {}; });
}
