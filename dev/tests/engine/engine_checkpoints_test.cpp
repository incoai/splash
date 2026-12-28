#include "EngineHarness.hpp"
#include "EngineTestSupport.hpp"
#include "TestCache.hpp"
#include "TestChecks.hpp"
#include "TestEngine.hpp"
#include "TestExecutor.hpp"
#include "TestKvPool.hpp"
#include "TestRegistry.hpp"
#include "benchmarks/PrefillWork.hpp"
#include "engine/Engine.hpp"
#include "engine/MemoryPlan.hpp"

#include <algorithm>
#include <functional>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <utility>

using namespace splash;
using namespace splash::engine;
using benchmark::draftContextRows;
using splash::test::capturedStates;
using splash::test::Events;
using splash::test::GovernedHost;
using splash::test::Executor;
using splash::test::guardReleases;
using splash::test::idle;
using splash::test::OffloadControl;
using splash::test::request;
using splash::test::State;

namespace {

using splash::test::require;

// The harness ticked at a test's instant: its clock moves there first and
// never back (a test written for 0 ticks at the harness's start).
bool tickAt(test::EngineHarness &h, double now) {
  if (now > h.now())
    h.advanceTo(now);
  return h.tick();
}

// Ticks on from `now` until done() holds, as the harness runs (EngineHarness::runUntil); `now` follows its clock.
void tickUntil(test::EngineHarness &h, double &now, const std::function<bool()> &done, const char *message) {
  if (now > h.now())
    h.advanceTo(now);
  h.runUntil(done, message, 1000);
  now = h.now() + 1;
}

// Ticks as the harness runs until the engine has published `publications` checkpoints.
void runUntilCheckpoint(test::EngineHarness &h, uint64_t publications) {
  h.runUntil([&] { return h.engine.snapshot().checkpointPublications >= publications; },
             "engine did not publish the expected checkpoint");
}

// Losing a checkpoint costs only the work since the nearest earlier point. A waiting request's prefix is not idle, nor
// is any while another request is in the engine, which the wanted chains may not name yet.
void testRecoveryCostUsesOnlyUncoveredPages() {
  enum class Case { Cold, Nearby, Wanted, Contended };
  for (const auto which : {Case::Cold, Case::Nearby, Case::Wanted, Case::Contended}) {
    test::EngineHarness h({.pages = 64, .extentPages = 32});
    auto &cache = h.cache;
    const auto add = [&](uint64_t id, uint32_t pages, bool checkpoint) {
      cache.beginRequest(id);
      const std::vector<uint32_t> tokens(pages * KvCache::pageTokens, static_cast<uint32_t>(id));
      require(cache.ensureTokens(id, tokens.size()).granted(), "fixture could not allocate KV");
      const auto block = test::publishBlocks(cache, id, tokens, static_cast<uint32_t>(tokens.size()));
      cache.publishCompositeState(block, std::make_shared<State>(), checkpoint, id);
      if (!checkpoint)
        cache.endRequest(id);
      return block;
    };
    const auto cold = add(1, 2, false);
    add(2, 2, false);  // The newest ordinary point stays available.
    const auto point = add(3, 8, true);
    if (which == Case::Nearby)
      cache.publishCompositeState(cache.blockAt(3, 7 * KvCache::pageTokens), std::make_shared<State>(), false, 3);
    const auto waiting = cache.probe(std::vector<uint32_t>(65, 1), {});
    if (which == Case::Wanted)
      cache.setWantedChains({waiting.restoredChain()});
    const ClaimSpec claim{.cls = ClaimClass::InService,
                          .contended = which == Case::Contended,
                          .requestId = 3,
                          .reach = ReclaimClass::InUse};
    require(test::freeFromCache(cache, claim, {.bytes = 1, .stateBuffers = 1}).gave(), "no state released");
    const bool keep = which == Case::Cold;
    require(cache.stateResident(point) == keep && cache.stateResident(cold) != keep,
            "a state was chosen by its full depth, or a waiting prefix or one beside another request was traded");
    cache.setWantedChains({});
    cache.endRequest(3);
    cache.checkInvariants();
  }
}

// A 15,975-token prompt beside eight idle 513-token conversations, one lane
// and room for its KV but not its checkpoints too.
struct PromptGrowth final {
  explicit PromptGrowth(uint32_t chunks = 1)
      : h({.pages = 2048, .pageBytes = 1, .extentPages = 64, .memory = test::FakeMemory::Config{},
           .limits = {.limitBytes = 1408}, .shape = [chunks](Executor &e) {
             e.maximumLanes = 1;
             e.passes = chunks;
             e.groupRows = chunks * model::ExecutionLimits::prefillTokenBudget;
             e.streamedExperts = chunks > 1;
           }}) {
    h.model.laneFootprintBytes = 256;
    h.model.decodeFinishes = false;
    h.model.firstTokens = true;
    for (uint32_t id = 1; id <= 8; ++id) {
      submit(id, std::vector<uint32_t>(513, id), 1);
      h.runUntilIdle();
    }
  }
  void submit(uint64_t id, std::vector<uint32_t> text, uint32_t output) {
    auto turn = h.request(id, std::move(text));
    turn.generationPromptTokens = 7;
    turn.maxNewTokens = output;
    h.engine.submit(std::move(turn));
  }
  test::EngineHarness h;
  const std::vector<uint32_t> prompt = std::vector<uint32_t>(15975, 9);
};

// A state of the last 32 reply tokens must not displace 12K of prefill, whatever passes the last command took: the
// oldest cold point pays for it, but an arrival during that command keeps its own point.
void testPromptGrowthKeepsProgressWithoutTakingAWaitingPrefix() {
  for (const auto &[waiting, chunks] : {std::pair{false, 1u}, {true, 1u}, {false, 2u}}) {
    PromptGrowth growth(chunks);
    test::EngineHarness &h = growth.h;
    std::vector<uint32_t> prompt = growth.prompt;
    const auto start = h.model.prefillRows;
    growth.submit(9, prompt, 35);
    if (waiting) {
      h.runUntil([&] { return h.engine.commandInFlight() && h.model.prefillRows >= start + 15968; },
                 "the replay command was not submitted");
      growth.submit(10, std::vector<uint32_t>(513, 5), 1);
      h.runUntil([&] {
        if (!h.engine.commandInFlight()) {
          h.engine.collectLandings(h.now());
          static_cast<void>(h.governor->controlPass(h.now()));
        }
        return idle(h.engine);
      }, "the waiting request stalled");
      require(h.events.starts.back() == 480, "a replay state displaced a just-arrived request's prefix");
    } else {
      h.runUntilIdle();
      growth.submit(11, prompt, 35);
      h.runUntilIdle();
      require(h.events.starts.back() == 15968, "the replay state was not retained");
      std::fill(prompt.end() - 64, prompt.end(), 10);
      growth.submit(12, prompt, 1);
      h.runUntilIdle();
      require(h.events.starts.back() == 12288, "an edited prompt lost its intermediate state");
    }
    require(h.events.failedCount == 0 && h.memory->peak() <= 1408, "the memory limit was not respected");
  }
}

// The replay point's claim takes a cheaper idle state for it first; where the ledger waits for a landing instead, the
// lane's checkpoint gives its buffers.
void testAReplayPointWaitingForALandingTakesTheCheckpoint() {
  PromptGrowth growth;
  test::EngineHarness &h = growth.h;
  // A state's buffers landing while the replay command's completion publishes its replay point, a tick the harness's
  // checks do not follow.
  bool landing = false;
  h.governor->ledger().setReturning(
      [&] {
        Returning all = h.cache.returning();
        all.landingBytes += landing ? State().bytes() : 0;
        return all;
      },
      [&](std::span<const uint64_t> ids) { return h.cache.returningFor(ids); });
  const auto start = h.model.prefillRows;
  growth.submit(9, growth.prompt, 35);
  h.runUntil([&] { return h.engine.commandInFlight() && h.model.prefillRows >= start + 15968; },
             "the replay command was not submitted");
  landing = true;
  static_cast<void>(h.engine.tick(h.now()));
  landing = false;
  require(!h.engine.commandInFlight(), "the replay command did not complete");
  h.runUntilIdle();
  require(h.engine.snapshot().replayStatePublicationFailures == 0,
          "the replay point waited for a landing and was lost");
  growth.submit(11, growth.prompt, 1);
  h.runUntilIdle();
  require(h.events.starts.back() == 15968 && h.events.failedCount == 0 && h.memory->peak() <= 1408,
          "the repeat did not resume from the replay point");
}

// At the memory limit the first reply page competes with the only state
// before a prompt edit. A continuation already has the preceding page.
void testFirstReplyPageLeavesRoomForPromptEdits() {
  for (const bool spare : {false, true}) {
    for (const uint32_t output : {35u, 96u}) {
      // Four unrelated states, a checkpoint and the prompt state, a 256-byte
      // lane and 272 bytes of KV. With room for one more state, keep both.
      const uint64_t limit = 256 + 272 + (6 + spare) * State().bytes();
      test::EngineHarness h({.pages = 512, .pageBytes = 1, .extentPages = 16,
                             .memory = test::FakeMemory::Config{}, .limits = {.limitBytes = limit}});
      h.model.laneFootprintBytes = 256;
      h.model.decodeFinishes = false;
      h.model.firstTokens = true;
      for (uint32_t id = 1; id <= 4; ++id) {
        h.engine.submit(h.request(id, std::vector<uint32_t>(65, id)));
        h.runUntilIdle();
      }
      // The first 25 output tokens finish the page shared with the prompt.
      std::vector<uint32_t> prompt(8199, 9);
      for (uint32_t id : {5u, 6u}) {
        auto turn = h.request(id, prompt);
        turn.generationPromptTokens = 7;
        turn.maxNewTokens = output;
        h.engine.submit(std::move(turn));
        h.runUntilIdle();
      }
      require(h.events.starts.back() == 8192, "the repeat lost the prompt state");
      auto reply = prompt;
      reply.insert(reply.end(), output, 42);
      reply.push_back(10);
      const uint32_t next = output == 96 ? 8288 : spare ? 8224 : 8192;
      require(h.cache.lookup(reply, {}).resumeBoundary() >= next,
              "a reply failed to use available space or to advance beyond its first page");
      if (output == 35) {
        std::fill(prompt.end() - 64, prompt.end(), 11);
        h.engine.submit(h.request(7, prompt));
        h.runUntilIdle();
        require(h.events.startsFound.back().prefixTokens == 8128 && h.events.starts.back() == 4096,
                "the first reply page displaced the last checkpoint before a prompt edit");
      }
      require(!h.events.failedCount && h.memory->peak() <= limit, "a turn failed or exceeded its budget");
    }
  }
}

constexpr uint32_t kCallTag = 77, kCallMark = 78;

// A reply of `output` tokens to `prompt` that writes each token of `written` at its place. A call opens with kCallTag
// and, unless the tag is the mark, is one from kCallMark on; `named` tells the engine so.
std::vector<uint32_t> replyWithCalls(test::EngineHarness &h, uint64_t id, const std::vector<uint32_t> &prompt,
                                     uint32_t output, const std::vector<std::pair<uint32_t, uint32_t>> &written,
                                     bool named, uint32_t mark = kCallTag) {
  EngineRequest turn = h.request(id, prompt);
  turn.generationPromptTokens = 7;
  turn.maxNewTokens = output;
  turn.deadlineMilliseconds = 1e9;
  if (named) {
    turn.callOpening.tag = kCallTag;
    turn.callOpening.mark.back() = mark;
  }
  h.engine.submit(std::move(turn));
  h.model.poisonRequest = id;
  const std::vector<uint32_t> &reply = h.events.outputs[id];
  for (const auto [at, token] : written) {
    h.runUntil([&] { return reply.size() == at; }, "the reply did not reach its call");
    h.model.poisonToken = token;
    h.runUntil([&] { return reply.size() > at; }, "the reply did not open its call");
    h.model.poisonToken.reset();
  }
  h.runUntilIdle();
  std::vector<uint32_t> held = prompt;
  held.insert(held.end(), reply.begin(), reply.end());
  return held;
}

// A next prompt that writes a reply's first call otherwise, from its tag on or past it, resumes from the last page before
// it; one that holds the reply as it came resumes from its end and drops that state. A message without a call keeps none.
void testAReplyWhoseCallChangesResumesBeforeIt() {
  constexpr uint32_t kPrompt = 97;
  for (const uint32_t header : {0U, 12U})
    for (uint32_t call = 90; call < 90 + KvCache::pageTokens; ++call)
      for (const bool named : {true, false}) {
        test::EngineHarness h({.pages = 64});
        h.model.decodeFinishes = false;
        const uint32_t mark = header ? kCallMark : kCallTag;
        const auto reply = [&](uint64_t id, const std::vector<uint32_t> &prompt, uint32_t output, bool calls) {
          std::vector<std::pair<uint32_t, uint32_t>> written;
          if (header)
            written = {{40, kCallTag}};
          if (calls && header)
            written.insert(written.end(), {{call, kCallTag}, {call + header, mark}, {call + 40, kCallTag}});
          else if (calls)
            written = {{call, mark}, {call + 40, mark}};
          return replyWithCalls(h, id, prompt, output, written, named, mark);
        };
        const std::vector<uint32_t> held = reply(1, std::vector<uint32_t>(kPrompt, 9), 214, true);
        require(h.cache.snapshot().stateCache.checkpointEntries == 1U + named, "a reply kept other states than wanted");
        std::vector<uint32_t> next = held;
        if (call % 2) {
          next[kPrompt + call + call / 2 % 2] = 5;
          const uint32_t before = (kPrompt + call) / KvCache::pageTokens * KvCache::pageTokens;
          replyWithCalls(h, 2, next, 1, {}, named);
          require(h.events.starts.back() == (named ? before : 64),
                  "a call changed at " + std::to_string(call) + " resumed elsewhere than before it");
        } else {
          replyWithCalls(h, 2, next, 1, {}, named);
          next[kPrompt + call + 1] = 5;
          require(h.events.starts.back() == 288 && h.cache.lookup(next, {}).resumeBoundary() == 64,
                  "a turn past the reply's call kept the state before it");
        }
        const uint64_t states = h.cache.snapshot().stateCache.checkpointEntries;
        reply(3, std::vector<uint32_t>(kPrompt, 8), 214, false);
        require(h.cache.snapshot().stateCache.checkpointEntries == states + 1, "a reply without a call kept a state");
      }
}

// Conversations that send a reply back as it came or leave it out, at a memory limit that holds few states: the state
// before a call takes no other's place, also once the host refuses growth.
void testTheStateBeforeACallCostsNoOther() {
  const auto history = [](uint32_t seed, bool named) {
    std::mt19937 random(seed);
    const uint64_t limit = 160 + (4 + seed % 8) * State().bytes();
    test::EngineHarness h({.pages = 512, .pageBytes = 1, .extentPages = 16,
                           .memory = test::FakeMemory::Config{}, .limits = {.limitBytes = limit}});
    h.model.decodeFinishes = false;
    std::vector<std::vector<uint32_t>> talks;
    for (uint32_t talk = 1; talk <= 3; ++talk)
      talks.emplace_back(40 + random() % 400, 100 * talk);
    for (uint64_t id = 1; id <= 24; ++id) {
      if (id == 24)
        h.governor->setPressure(MemoryPressure::Warning);
      std::vector<uint32_t> &talk = talks[random() % talks.size()];
      const size_t asked = talk.size();
      const uint32_t output = 40 + random() % 200, call = 1 + random() % (output - 1);
      std::vector<std::pair<uint32_t, uint32_t>> written;
      if (random() % 4)
        written = {{call, kCallTag}};
      talk = replyWithCalls(h, id, talk, output, written, named);
      if (random() % 4 == 0)
        talk.resize(asked);
      talk.resize(talk.size() + 1 + random() % 60, 1000 + static_cast<uint32_t>(id));
    }
    require(!h.events.failedCount && h.memory->peak() <= limit, "a turn failed or exceeded its budget");
    std::vector<uint32_t> next;
    for (const std::vector<uint32_t> &talk : talks)
      next.push_back(h.cache.lookup(talk, {}).resumeBoundary());
    return std::pair{h.events.starts, next};
  };
  for (const uint32_t seed : {7, 35, 93, 257, 616}) {
    const auto [starts, next] = history(seed, true);
    const auto [plainStarts, plainNext] = history(seed, false);
    require(std::ranges::equal(starts, plainStarts, std::greater_equal{}) &&
                std::ranges::equal(next, plainNext, std::greater_equal{}),
            "seed " + std::to_string(seed) + ": the state before a call took another's place");
  }
}

// A reclaim for the host takes the state before a running reply's call, and no other conversation's.
void testTheHostTakesTheStateBeforeACallFirst() {
  test::EngineHarness h({.pages = 64, .memory = test::FakeMemory::Config{}});
  h.model.decodeFinishes = false;
  const std::vector<uint32_t> idle = replyWithCalls(h, 1, std::vector<uint32_t>(97, 8), 70, {}, true);
  EngineRequest turn = h.request(2, std::vector<uint32_t>(97, 9));
  turn.maxNewTokens = 200;
  turn.callOpening = {kCallTag, {kAnyToken, kAnyToken, kAnyToken, kCallTag}};
  h.engine.submit(std::move(turn));
  h.model.poisonRequest = 2;
  for (const auto [at, token] : {std::pair{40U, 42U}, {41U, kCallTag}, {80U, 42U}}) {
    h.model.poisonToken = token;
    h.runUntil([&] { return h.events.outputs[2].size() == at; }, "the reply did not go on past its call");
  }
  const auto states = [&] { return h.cache.snapshot().stateCache.entries; };
  const uint64_t before = states();
  MemoryLedger &ledger = h.governor->ledger();
  const ClaimId host = ledger.open({.cls = ClaimClass::Host});
  // Idle buffers go first.
  while (states() == before)
    require(ledger.free(host, {.bytes = State().bytes()}, 0, MemoryPressure::Warning).gave(), "the host took nothing");
  ledger.close(host);
  require(states() == before - 1 && h.cache.lookup(idle, {}).resumeBoundary() == 160,
          "the host took another conversation's state");
}

// A stream opens its call between the passes of a prompt whose replay point was refused buffers: the state kept before
// the call goes, not the prompt's checkpoint.
void testAReplayPointTakesTheStateBeforeACallFirst() {
  test::EngineHarness h({.pages = 1024, .shape = test::commandShape(2048, 6, true)});
  h.model.maximumLanes = 2;
  h.model.decodeFinishes = false;
  h.model.decodeTokens = 8;
  // The stream's next states take the idle conversations'.
  for (uint32_t id = 3; id < 7; ++id)
    replyWithCalls(h, id, std::vector<uint32_t>(97, 10 + id), 80, {}, false);
  EngineRequest stream = h.request(1, std::vector<uint32_t>(97, 9));
  stream.maxNewTokens = 4096;
  stream.callOpening = {kCallTag, {kAnyToken, kAnyToken, kAnyToken, kCallTag}};
  h.engine.submit(std::move(stream));
  h.runUntil([&] { return h.events.outputs[1].size() >= 64; }, "the stream did not start");
  h.engine.submit(h.request(2, std::vector<uint32_t>(6201, 8)));
  h.runUntil([&] { return h.model.requests.contains(2) && h.model.requests.at(2).position == 6144; },
             "the prompt did not reach its last page");
  uint64_t &pooled = *h.model.evictedStateBytes = 0;
  h.model.reservationRoom = [&] { return pooled >= State().bytes() && (pooled -= State().bytes(), true); };
  h.model.poisonRequest = 1;
  h.model.poisonToken = kCallTag;
  h.runUntil([&, held = h.events.outputs[1].size()] { return h.events.outputs[1].size() > held; }, "no call opened");
  h.model.poisonToken.reset();
  h.runUntil([&] { return h.events.outputs.contains(2); }, "the prompt did not end");
  std::vector<uint32_t> other(5000, 8);
  other.push_back(7);
  require(h.model.snapshots == 1 && h.cache.lookup(other, {}).resumeBoundary() == 4096,
          "a replay point took its prompt's checkpoint beside a state kept before a call");
}

// The state before a call goes once the next turn went on past it, also where only the SSD holds it, as after a
// suspension whose promotion was refused.
void testTheNextTurnDropsAStateBeforeACallOnTheDisk() {
  test::EngineHarness h({.pages = 1024, .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
  h.model.decodeFinishes = false;
  h.model.keptTier = std::make_shared<OffloadControl>(OffloadControl{.ready = true});
  h.model.restoreControl->ready = h.model.restoreControl->promotionDenied = true;
  h.model.beginAllocationFailure = metal::AllocationFailure::HostPressure;
  h.model.beginGrowthBlocked = [&] { return h.model.lastBeginId == 2 && h.model.requests.at(1).resident; };
  EngineRequest turn = h.request(1, std::vector<uint32_t>(97, 9));
  turn.priority = RequestPriority::Background;
  turn.maxNewTokens = 2300;
  turn.deadlineMilliseconds = 1e12;
  turn.callOpening = {kCallTag, {kAnyToken, kAnyToken, kAnyToken, kCallTag}};
  h.engine.submit(std::move(turn));
  const std::vector<uint32_t> &reply = h.events.outputs[1];
  h.runUntil([&] { return reply.size() >= 2160; }, "the reply did not start");
  h.engine.submit(h.request(2, std::vector<uint32_t>(65, 2)));
  h.runUntil([&] { return h.model.suspensions == 1; }, "the reply was not suspended");
  static_cast<void>(test::stateStep(h.cache));
  static_cast<void>(h.cache.pollTransfers());
  h.model.poisonRequest = 1;
  h.model.poisonToken = kCallTag;
  h.runUntil([&, held = reply.size()] { return reply.size() > held; }, "the reply did not go on");
  h.model.poisonToken.reset();
  h.runUntilIdle();
  const auto checkpoints = [&] { return h.cache.snapshot().stateCache.checkpointEntries; };
  const uint32_t before = checkpoints();
  std::vector<uint32_t> next(97, 9);
  next.insert(next.end(), reply.begin(), reply.end());
  next.push_back(5);
  EngineRequest later = h.request(3, next);
  later.maxNewTokens = 1;
  later.deadlineMilliseconds = 1e12;
  h.engine.submit(std::move(later));
  h.runUntilIdle();
  // The other became the state the turn went on from.
  require(before == 2 && !checkpoints(), "the SSD kept a state before a call past the next turn");
}

// The host refuses growth from the start or after one token, with cold KV or without: the reply takes no KV just to
// create a state, and the lane finishes either way.
void testReplyCaptureUnderPressure() {
  enum class Source { None, Cold, MidReply, Debt };
  for (Source source : {Source::None, Source::Cold, Source::MidReply, Source::Debt}) {
    test::EngineHarness h({.pages = 512, .pageBytes = 16, .extentPages = 4,
                           .memory = test::FakeMemory::Config{}, .limits = {.limitBytes = 32768}});
    auto &memory = *h.memory;
    h.model.decodeFinishes = false;
    h.model.firstTokens = true;
    h.model.laneFootprintBytes = 512;
    h.model.lendPrefill = source == Source::MidReply || source == Source::Cold;
    if (source == Source::Cold) {
      h.engine.submit(h.request(1, std::vector<uint32_t>(4000, 7)));
      h.runUntilIdle();
    }
    const auto pressure = [&] {
      const auto other = source == Source::Debt ? memory.hostBytes() - memory.total() -
                                                     test::GovernorLimits{}.hostSpareReserveBytes - kHostMarginBytes / 2
                                                 : test::FakeMemory::Config{}.otherBytes;
      memory.setHost(other, MemoryPressure::Warning);
      h.governor->setPressure(MemoryPressure::Warning);
    };
    const bool before = source == Source::Cold || source == Source::None;
    const auto initial = memory.total();
    const auto mark = memory.changes().size();
    if (before)
      pressure();
    std::vector<uint32_t> prompt(60, 3);
    auto turn = h.request(2, prompt);
    turn.generationPromptTokens = 7;
    turn.maxNewTokens = before ? 301 : 42;
    turn.deadlineMilliseconds = 1e9;
    h.model.speculativeCounts[2] = {7, 6};
    h.engine.submit(turn);
    if (!before) {
      h.runUntil([&] { return h.events.outputs.contains(2); }, "the reply never started");
      pressure();
    }
    for (int i = 0; i < 500 && !h.events.usage.contains(2); ++i) {
      if (!h.engine.commandInFlight()) {
        h.engine.collectLandings(h.now());
        static_cast<void>(h.governor->controlPass(h.now()));
      }
      static_cast<void>(h.tick());
      h.advanceTo(h.now() + kHostSettleMilliseconds);
    }
    require(h.events.usage.contains(2) && h.events.outputs.at(2).size() == turn.maxNewTokens,
            "pressure cut the reply short");
    if (source == Source::Cold)
      for (size_t i = mark; i < memory.changes().size(); ++i)
        require(memory.changes()[i].totalAfter <= initial, "the reply borrowed more than it returned");
    memory.setHost(test::FakeMemory::Config{}.otherBytes, MemoryPressure::Normal);
    h.governor->setPressure(MemoryPressure::Normal);
    prompt.resize(prompt.size() + turn.maxNewTokens, 42);
    prompt.push_back(5);
    h.engine.submit(h.request(3, prompt));
    h.runUntilIdle();
    const uint32_t expected = source == Source::Cold ? 352 : source == Source::MidReply ? 96 : 32;
    require(h.events.starts.back() == expected, "unexpected reply resume boundary under pressure");
  }
}

// The prefill workspace never becomes a cache entry. Only a successful
// lane can trade released memory for an independent, page-aligned copy.
void testBorrowedReplyHandoff() {
  enum class End { Complete, Anchor, Cancel, Critical, Queued, Interleaved };
  for (End end : {End::Complete, End::Anchor, End::Cancel, End::Critical, End::Queued, End::Interleaved}) {
    test::EngineHarness h({.pages = 128, .pageBytes = 16, .extentPages = 4,
                           .memory = test::FakeMemory::Config{}, .limits = {.limitBytes = 4096}});
    h.model.laneFootprintBytes = 512;
    h.model.lendPrefill = true;
    h.model.decodeFinishes = false;
    h.memory->setHost(h.memory->hostBytes() - test::GovernorLimits{}.hostSpareReserveBytes -
                          kHostMarginBytes / 2, MemoryPressure::Warning);
    h.governor->setPressure(MemoryPressure::Warning);
    std::vector<uint32_t> prompt(60, 3);
    auto turn = h.request(1, prompt);
    turn.generationPromptTokens = 7;
    turn.maxNewTokens = 68;
    h.engine.submit(turn);
    h.runUntil([&] { return h.events.outputs[1].size() == 67 && !h.engine.commandInFlight(); },
               "the reply did not reach its last row");
    require(h.model.stagedReply(1) == 96 && !h.engine.snapshot().checkpointPublications,
            "an incomplete page replaced the last complete page or became visible early");
    if (end == End::Anchor)
      h.model.decodeTokensWithoutKv = 1;
    if (end == End::Critical) {
      h.memory->setHost(test::FakeMemory::Config{}.otherBytes, MemoryPressure::Critical);
      h.governor->setPressure(MemoryPressure::Critical);
    }
    if (end == End::Cancel) {
      static_cast<void>(h.tick());
      h.engine.cancel(1, h.now());
    }
    if (end == End::Queued) {
      // The last command already holds a capture, but the next request
      // needs its lane. Transferring even one cell would make it grow.
      static_cast<void>(h.tick());
      require(h.engine.commandInFlight(), "the last decode was not in flight");
      h.engine.submit(h.request(2, std::vector<uint32_t>(128, 8)));
      h.runUntil([&] { return h.events.usage.contains(1); }, "the first reply never completed");
      require(!h.engine.snapshot().checkpointPublications && !h.model.stagedReply(1),
              "an optional reply consumed the next request's lane");
      continue;
    }
    const uint64_t before = h.memory->total();
    const size_t mark = h.memory->changes().size();
    h.runUntilIdle();
    require(!h.model.stagedReply(1), "a temporary capture outlived its lane");
    for (size_t i = mark; i < h.memory->changes().size(); ++i)
      require(h.memory->changes()[i].totalAfter <= before, "the handoff grew past the lane's charge");
    h.memory->setHost(test::FakeMemory::Config{}.otherBytes, MemoryPressure::Normal);
    h.governor->setPressure(MemoryPressure::Normal);
    if (end == End::Interleaved) {
      h.engine.submit(h.request(2, std::vector<uint32_t>(128, 8)));
      h.runUntilIdle();
    }
    prompt.resize(128, 42);
    prompt.push_back(5);
    h.engine.submit(h.request(3, prompt));
    h.runUntilIdle();
    const uint32_t expected = end == End::Cancel || end == End::Critical ? 32 : end == End::Anchor ? 96 : 128;
    require(h.events.starts.back() == expected, "the copied state had the wrong last committed row");
  }
}

// A first-turn client may render the whole reply, change it, or never return: its checkpoint stays only while idle with
// enough headroom, and the prompt survives an edit.
void testIdleReplyYieldsToTheNextRequestAndToReclaim() {
  enum class Next { Matches, Edited, LongIdle, Critical, Released, Other, Normal, Tiered, Persistent, Full, Known, Short, Invalid };
  for (Next next : {Next::Matches, Next::Edited, Next::LongIdle, Next::Critical,
                    Next::Released, Next::Other, Next::Normal, Next::Tiered, Next::Persistent, Next::Full,
                    Next::Known, Next::Short, Next::Invalid}) {
    test::Weights weights;
    test::HarnessOptions options{.pages = 1024, .pageBytes = 16, .extentPages = 4,
                                  .memory = test::FakeMemory::Config{}, .limits = {.limitBytes = 32768}};
    if (next == Next::Released)
      options.engine.weights = WeightResidencyConfig{
          .weights = &weights, .admit = [](uint64_t, const std::function<void()> &allocate) -> metal::AllocationResult {
            allocate();
            return {};
          }};
    if (next == Next::Tiered || next == Next::Persistent || next == Next::Full)
      options.tier = test::TierOptions{.capacity = next == Next::Full ? 0U : 1024U, .transferLimit = 8,
                                       .persistent = next != Next::Tiered};
    test::EngineHarness h(std::move(options));
    // In these cases pressure starts after a normal capture.
    const bool normal = next == Next::Normal || next == Next::Persistent || next == Next::Known;
    h.model.lendPrefill = !normal;
    h.model.laneFootprintBytes = 512;
    h.model.decodeFinishes = false;
    h.model.speculativeCounts[1] = {5, 4};
    auto &memory = *h.memory;
    const auto debt = [&](MemoryPressure pressure) {
      memory.setHost(memory.hostBytes() - memory.total() - test::GovernorLimits{}.hostSpareReserveBytes -
                         kHostMarginBytes / 2, pressure);
      h.governor->setPressure(pressure);
    };
    if (!normal)
      debt(MemoryPressure::Warning);
    const auto pass = [&] {
      h.engine.collectLandings(h.now());
      static_cast<void>(h.governor->controlPass(h.now()));
      h.advanceTo(h.now() + kHostSettleMilliseconds);
      if (h.tier)
        h.tier->complete();
    };
    std::vector<uint32_t> prompt(16060, 4);
    auto turn = h.request(1, prompt);
    turn.generationPromptTokens = 7;
    turn.maxNewTokens = 300;
    h.engine.submit(turn);
    h.runUntilIdle();
    prompt.resize(16360, 42);
    prompt.push_back(6);
    if (next == Next::Known) {
      // A client returning the first reply makes its second reply ordinary. It can still edit it.
      prompt.resize(16701, 9);
      auto second = h.request(2, prompt);
      second.generationPromptTokens = 7;
      second.maxNewTokens = turn.maxNewTokens;
      h.model.speculativeCounts[2] = {5, 4};
      h.engine.submit(second);
      h.runUntilIdle();
      // Only one state is extra. The reply already needs every page of the prompt.
      h.governor->setPressure(MemoryPressure::Warning);
      for (int i = 0; i < 5; ++i) {
        memory.setHost(memory.hostBytes() - memory.total() - test::GovernorLimits{}.hostSpareReserveBytes -
                           State().bytes(), MemoryPressure::Warning);
        pass();
      }
      prompt.resize(17001, 42);
      prompt.push_back(8);
      require(h.cache.probe(prompt, {}).cachedTokens() == 16992, "an edit displaced the ordinary reply");
      std::fill(prompt.begin() + 16701, prompt.end(), 99);
      h.engine.submit(h.request(3, prompt));
      h.runUntilIdle();
      require(h.events.starts.back() == 16672, "an ordinary reply displaced its prompt before an edit");
      continue;
    }
    if (normal)
      debt(MemoryPressure::Warning);
    require(h.cache.probe(prompt, {}).cachedTokens() == 16352, "no sealed state at the reply's last page");
    for (int i = 0; i < 5; ++i)
      pass();
    const auto after = h.cache.probe(prompt, {});
    require(after.cachedTokens() == 16352, "host passes took an imminent continuation");
    const uint64_t reply = after.restoredChain().back();
    require(h.cache.checkpointState(reply) && h.cache.stateResident(reply) && !h.cache.stillTakenBack(reply),
            "preferring the idle reply promoted it or sent it to write-behind");
    if (next == Next::Invalid) {
      const auto block = h.cache.probe(prompt, {}).restoredChain().back();
      const auto point = h.cache.idleAlternative(after.restoredChain()[16032 / KvCache::pageTokens - 1], block);
      auto reader = h.cache.pinState(block);
      require(reader && point && h.cache.wantIdleReply(*point), "the last complete reply was not wanted");
      h.cache.invalidateState(block);
      require(h.cache.stateResident(block) && !h.cache.wantIdleReply(*point),
              "the previous reader kept an invalid reply wanted");
      pass();
      reader.reset();
      require(h.cache.probe(prompt, {}).cachedTokens() == 16032, "invalidating a reply lost its prompt");
      h.cache.publishCompositeState(block, std::make_shared<State>(), true);
      require(!h.cache.wantIdleReply(*point), "an older publication kept its replacement wanted");
      continue;
    }
    if (next == Next::Critical)
      debt(MemoryPressure::Critical);
    if (next == Next::Released) {
      require(h.engine.releaseWeights(), "weights were not released");
      memory.setHost(test::FakeMemory::Config{}.otherBytes, MemoryPressure::Normal);
      h.governor->setPressure(MemoryPressure::Normal);
    }
    if (next == Next::LongIdle)
      h.advanceTo(h.now() + 60000.0);
    if (next == Next::Short || h.tier) {
      // Ten pages at 16 B round up to three extents of 4 pages. A
      // cached state costs 64 B. Keep it at 256 B, yield at 255 B.
      const auto outside = memory.hostBytes() - memory.total() - test::GovernorLimits{}.hostSpareReserveBytes;
      memory.setHost(outside - 256, MemoryPressure::Warning);
      pass();
      require(h.cache.probe(prompt, {}).cachedTokens() == 16352, "the exact idle budget was refused");
      memory.setHost(outside - 255, MemoryPressure::Warning);
    }
    if (next == Next::Other)
      h.engine.submit(h.request(2, std::vector<uint32_t>(60, 9)));
    if (next == Next::Edited)
      std::fill(prompt.begin() + 16060, prompt.end(), 43);
    if (next == Next::Matches || next == Next::Edited)
      h.engine.submit(h.request(2, prompt));
    for (int i = 0; i < 3; ++i)
      pass();
    if (next == Next::Critical || next == Next::Released)
      require(!h.cache.probe(prompt, {}).cachedTokens(), "a dormant or critical engine retained its reply");
    else if (next == Next::LongIdle)
      require(h.cache.probe(prompt, {}).cachedTokens() == 16352, "elapsed time alone evicted a paid reply");
    else if (next == Next::Other || next == Next::Short || h.tier)
      require(h.cache.probe(prompt, {}).cachedTokens() == 16032, "a reply outlived its idle budget");
    if (next == Next::Matches || next == Next::Edited) {
      memory.setHost(test::FakeMemory::Config{}.otherBytes, MemoryPressure::Normal);
      h.governor->setPressure(MemoryPressure::Normal);
      h.runUntilIdle();
      require(h.events.starts.back() == (next == Next::Edited ? 16032 : 16352),
              "the continuation did not resume at its deepest matching point");
    }
  }
}

// A 16 GiB host under warning pressure keeps both prompt and idle reply in RAM while spare memory stays above the
// proportional spare reserve, and yields the idle reply back to one slot below it.
void testSmallHostWarningKeepsPromptAndReplyInRam() {
  constexpr uint64_t physical = 16 * kGiB;
  const uint64_t reserve = EngineMemoryPolicy::hostAvailableReserveBytes(physical);
  const uint64_t spareReserve = EngineMemoryPolicy::hostSpareReserveBytes(physical);
  constexpr uint64_t spareAbove = 14 * kGiB / 10;
  constexpr uint64_t spareBelow = 11 * kGiB / 10;
  enum class FollowUp { Continue, Edit, DropBelowReserve };
  for (const FollowUp mode : {FollowUp::Continue, FollowUp::Edit, FollowUp::DropBelowReserve}) {
    test::EngineHarness h({.pages = 1024,
                           .pageBytes = 16,
                           .extentPages = 4,
                           .tier = test::TierOptions{.capacity = 1024, .transferLimit = 8, .persistent = true},
                           .memory = test::FakeMemory::Config{.hostBytes = physical, .otherBytes = 0},
                           .limits = {.limitBytes = 32768,
                                      .hostReserveBytes = reserve,
                                      .hostSpareReserveBytes = spareReserve}});
    h.model.lendPrefill = true;
    h.model.laneFootprintBytes = 512;
    h.model.decodeFinishes = false;
    h.model.speculativeCounts[1] = {5, 4};
    auto &memory = *h.memory;
    const auto setSpare = [&](uint64_t spareBytes) {
      memory.setHost(memory.hostBytes() - memory.total() - spareBytes, MemoryPressure::Warning);
      h.governor->setPressure(MemoryPressure::Warning);
    };
    const auto pass = [&] {
      h.engine.collectLandings(h.now());
      static_cast<void>(h.governor->controlPass(h.now()));
      h.advanceTo(h.now() + kHostSettleMilliseconds);
      h.tier->complete();
    };
    setSpare(spareAbove);
    std::vector<uint32_t> prompt(16060, 4);
    auto turn = h.request(1, prompt);
    turn.generationPromptTokens = 7;
    turn.maxNewTokens = 300;
    h.engine.submit(turn);
    h.runUntilIdle();
    prompt.resize(16360, 42);
    prompt.push_back(6);
    const auto before = h.cache.probe(prompt, {});
    require(before.cachedTokens() == 16352, "no sealed state at the reply's last page");
    const uint64_t promptBlock = before.restoredChain()[16032 / KvCache::pageTokens - 1];
    const uint64_t replyBlock = before.restoredChain().back();
    for (int i = 0; i < 5; ++i)
      pass();
    require(h.cache.stateResident(promptBlock) && h.cache.stateResident(replyBlock) &&
                h.cache.snapshot().stateCache.entries == 2,
            "16 GiB warning headroom did not keep both prompt and reply in RAM");
    if (mode == FollowUp::DropBelowReserve) {
      setSpare(spareBelow);
      for (int i = 0; i < 3; ++i)
        pass();
      require(h.cache.stateResident(promptBlock) && !h.cache.stateResident(replyBlock) &&
                  h.cache.snapshot().stateCache.entries == 1 && h.cache.probe(prompt, {}).cachedTokens() == 16032,
              "spare memory below the spare reserve did not yield the idle reply back to one slot");
      continue;
    }
    if (mode == FollowUp::Edit)
      std::fill(prompt.begin() + 16060, prompt.end(), 43);
    h.engine.submit(h.request(2, prompt));
    for (int i = 0; i < 3; ++i)
      pass();
    memory.setHost(0, MemoryPressure::Normal);
    h.governor->setPressure(MemoryPressure::Normal);
    h.runUntilIdle();
    const uint32_t expected = mode == FollowUp::Edit ? 16032 : 16352;
    require(h.events.starts.back() == expected &&
                h.events.startsFound.back().stateSource == StateSource::Memory &&
                h.cache.snapshot().lookup.stateDiskHits == 0 && h.model.diskReads == 0 && h.tier->restores == 0,
            "follow-up did not resume from RAM without disk restores");
  }
}

void testConcurrentProgressRetainsAtMostOnePointPerLane() {
  test::EngineHarness h({.pages = 2048, .shape = [](Executor &shape) { shape.maximumLanes = 2; }});
  engine::Cache &resources = h.cache;
  Executor &executor = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  const std::vector<uint32_t> prompt(25001, 20);
  engine.submit(request(410, prompt));
  engine.submit(request(411, prompt));
  uint32_t maximumEntries = 0;
  for (uint32_t step = 0; step < 128 && !idle(engine); ++step) {
    static_cast<void>(tickAt(h, step + 1));
    maximumEntries =
        std::max(maximumEntries, resources.snapshot().stateCache.entries);
  }
  // 24576 lies within one prefill chunk of the replay boundary at 24992; the
  // last checkpoint, at 20480, stays beside the replay state.
  const uint32_t checkpoints = 5;
  require(idle(engine) && events.completedCount == 2 &&
              engine.snapshot().checkpointPublications >= checkpoints &&
              engine.snapshot().checkpointPublications <= 2 * checkpoints &&
              engine.snapshot().cacheHits == 1 &&
              executor.prefillRows == prompt.size() * 2 - 24992 &&
              maximumEntries <= 2 &&
              resources.snapshot().stateCache.entries == 2 &&
              resources.snapshot().stateCache.checkpointEntries == 1,
          "concurrent prompts accumulated progress states beyond their active lanes");
}

void testSharedCheckpointSurvivesPeerRollingReplacement() {
  test::EngineHarness h({.pages = 2048, .shape = [](Executor &shape) { shape.maximumLanes = 2; }});
  engine::Cache &resources = h.cache;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  std::vector<uint32_t> original(25001, 20);
  auto background = request(412, original);
  background.priority = RequestPriority::Background;
  engine.submit(std::move(background));
  runUntilCheckpoint(h, 1);
  std::vector<uint32_t> branch = original;
  std::fill(branch.begin() + kPrefillCheckpointTokens, branch.end(), 21);
  auto foreground = request(413, branch);
  foreground.priority = RequestPriority::Foreground;
  engine.submit(std::move(foreground));
  runUntilCheckpoint(h, 2);
  require(resources.lookup(original, {}).resumeBoundary() == kPrefillCheckpointTokens,
          "rolling a shared checkpoint retired the paused peer's recovery point");
  engine.cancel(412, 0.0);
  engine.cancel(413, 0.0);
  h.runUntilIdle();
  require(events.failedCount == 0, "shared checkpoint cancellation failed");
}

void testRepeatedRetriesRollTheRestoredCheckpoint() {
  test::EngineHarness h({.pages = 2048, .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
  engine::Cache &resources = h.cache;
  Executor &executor = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  const std::vector<uint32_t> prompt(40001, 31);
  for (uint32_t attempt = 0; attempt < 3; ++attempt) {
    engine.submit(request(500 + attempt, prompt));
    runUntilCheckpoint(h, attempt + 1);
    require(events.starts.back() == attempt * kPrefillCheckpointTokens &&
                resources.snapshot().stateCache.entries == 1 &&
                resources.snapshot().stateCache.checkpointEntries == 1,
            "retry promoted or accumulated intermediate checkpoints");
    engine.cancel(500 + attempt, 0.0);
    h.runUntilIdle();
  }
  engine.submit(request(503, prompt));
  h.runUntilIdle();
  // Of its checkpoints only the last, at 36864, stays beside its replay state.
  require(events.starts.back() == 3 * kPrefillCheckpointTokens &&
              executor.prefillRows == prompt.size() &&
              resources.snapshot().stateCache.entries == 2 &&
              resources.snapshot().stateCache.checkpointEntries == 1 &&
              resources.lookup(std::vector<uint32_t>(36865, 31), {}).resumeBoundary() == 36864,
          "successful retry recomputed or retained superseded recovery states");
}

void testRetryCancelledBeforeNextCheckpointKeepsItsSource() {
  test::EngineHarness h({.pages = 1024, .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
  engine::Cache &resources = h.cache;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  const std::vector<uint32_t> prompt(25001, 32);
  engine.submit(request(510, prompt));
  runUntilCheckpoint(h, 1);
  engine.cancel(510, 0.0);
  h.runUntilIdle();
  for (uint32_t id : {511U, 512U}) {
    engine.submit(request(id, prompt));
    require(tickAt(h, 1) && engine.commandInFlight() &&
                events.starts.back() == kPrefillCheckpointTokens,
            "retry did not restore the previous progress point");
    engine.cancel(id, 0.0);
    h.runUntilIdle();
    require(resources.lookup(prompt, {}).resumeBoundary() ==
                    kPrefillCheckpointTokens &&
                resources.snapshot().stateCache.checkpointEntries == 1,
            "cancelled retry lost or promoted its unchanged recovery point");
  }
}

// A restored endpoint becomes ordinary where it is, on disk too when no
// cache slot takes its RAM copy, and its loss is then a lost state.
void testRestoredCheckpointAtReplayEndBecomesOrdinary() {
  for (bool disk : {false, true}) {
    for (uint32_t suffix : {1U, 31U}) {
      test::EngineHarness h({.pages = 1024, .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
      engine::Cache &resources = h.cache;
      Executor &executor = h.model;
      Events &events = h.events;
      engine::Engine &engine = h.engine;
      // The test counts every state's buffers taken; a decode that captures
      // states takes those of the page the 4127-token prompt's output reaches.
      executor.decodeStateCaptures = false;
      if (disk) {
        executor.deniedReservations = 1000;
        executor.stateTier = std::make_shared<OffloadControl>();
        executor.stateTier->ready = true;
        executor.restoreControl->ready = true;
        executor.restoreControl->promotionDenied = true;
      }
      const std::vector<uint32_t> prompt(25001, 33);
      engine.submit(request(520, prompt));
      runUntilCheckpoint(h, 1);
      engine.cancel(520, 0.0);
      h.runUntilIdle();
      const uint32_t taken = executor.reservations + executor.diskSnapshots;
      std::vector<uint32_t> shorter(
          prompt.begin(), prompt.begin() + kPrefillCheckpointTokens + suffix);
      engine.submit(request(521, shorter));
      h.runUntilIdle();
      const auto states = resources.snapshot().stateCache;
      require(events.starts.back() == kPrefillCheckpointTokens &&
                  executor.reservations + executor.diskSnapshots == taken &&
                  engine.snapshot().deduplicatedStatePublications == 1 &&
                  states.entries == 1 && states.checkpointEntries == 0 &&
                  states.promotionsSkipped == (disk ? 1 : 0) &&
                  resources.lookup(shorter, {}).resumeBoundary() ==
                      kPrefillCheckpointTokens,
              "restored replay endpoint was copied or retired as temporary");
      auto held = resources.lookup(shorter, {});
      const uint64_t block = held.state->kvBlock();
      const CompositeState *copy = held.state->state().get();
      held = {};
      resources.discardState(block, copy);
      require(resources.lookup(shorter, {}).lostState,
              "the loss of a restored replay endpoint was not a lost state");
    }
  }
}

void testRetryRetiresCheckpointAtDeeperJunction() {
  test::EngineHarness h({.pages = 2048,
                         .engine = {.prefillCheckpointTokens = 8192},
                         .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
  engine::Cache &resources = h.cache;
  Executor &executor = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  const std::vector<uint32_t> prompt(30001, 34);
  engine.submit(request(530, prompt));
  runUntilCheckpoint(h, 2);
  require(tickAt(h, 50) && tickAt(h, 51) && !engine.commandInFlight() &&
              executor.requests.at(530).position == 18432,
          "fixture did not commit past the last recovery point");
  engine.cancel(530, 0.0);
  h.runUntilIdle();
  // Another conversation leaves the prompt at 18432 and goes on to a state
  // of its own, so the retry's matched KV ends at a branch point.
  std::vector<uint32_t> branch(prompt.begin(), prompt.begin() + 18432);
  branch.resize(18432 + KvCache::pageTokens, 35);
  resources.beginRequest(999);
  require(resources.ensureTokens(999, branch.size()).granted(), "branch fixture KV failed");
  resources.publishCompositeState(
      test::publishBlocks(resources, 999, branch, static_cast<uint32_t>(branch.size())),
      std::make_shared<State>(), false);
  resources.endRequest(999);
  engine.submit(request(531, prompt));
  require(tickAt(h, 1) && tickAt(h, 2) &&
              events.starts.back() == 16384 &&
              engine.snapshot().junctionMaterializations == 1 &&
              resources.snapshot().stateCache.entries == 2 &&
              resources.snapshot().stateCache.checkpointEntries == 0,
          "retry kept an earlier recovery point after publishing its junction");
  // Past the junction it checkpoints at 24576, the last before its replay boundary, which stays.
  h.runUntilIdle();
  require(resources.snapshot().stateCache.entries == 4 &&
              resources.snapshot().stateCache.checkpointEntries == 1,
          "retry did not retain its junction, its replay state and its last checkpoint");
}

void testPinnedCheckpointSkipsReplacementButNotOrdinaryState() {
  test::EngineHarness h({.pages = 1024, .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
  engine::Cache &resources = h.cache;
  Executor &executor = h.model;
  engine::Engine &engine = h.engine;
  const std::vector<uint32_t> prompt(18001, 35);
  engine.submit(request(540, prompt));
  runUntilCheckpoint(h, 1);
  auto pinned = resources.lookup(prompt, {});
  require(pinned.resumeBoundary() == kPrefillCheckpointTokens,
          "fixture did not pin its checkpoint");
  h.runUntilIdle();
  // The pinned checkpoint cannot retire, so the captures at 8192 and 12288 go back unpublished. 16384 lies within one
  // prefill chunk of the replay boundary at 17984.
  require(engine.snapshot().checkpointPublications == 1 &&
              engine.snapshot().checkpointPublicationFailures == 2 &&
              executor.reservationAttempts == 4 && executor.captures.size() == 4 &&
              resources.snapshot().stateCache.entries == 2 &&
              resources.snapshot().stateCache.checkpointEntries == 1 &&
              resources.lookup(prompt, {}).resumeBoundary() == 17984,
          "pinned recovery point was overwritten or blocked ordinary publication");
  pinned = {};
  require(test::stateStep(resources).gave() &&
              resources.snapshot().stateCache.checkpointEntries == 0 &&
              resources.lookup(prompt, {}).resumeBoundary() == 17984,
          "released recovery pin did not rejoin the lower-priority queue");
}

// A checkpoint whose predecessor a restore pins takes buffers only from the pool or an admission: refused them, it
// recycles no other lane's checkpoint, and its command ends there.
void testPinnedPredecessorTakesNoRoomFromOtherStates() {
  test::EngineHarness h({.pages = 2048, .shape = [](Executor &shape) { shape.maximumLanes = 2; }});
  engine::Cache &resources = h.cache;
  Executor &executor = h.model;
  engine::Engine &engine = h.engine;
  // A cancelled prefill leaves its checkpoint at 4096 cached.
  const std::vector<uint32_t> other(25001, 41);
  engine.submit(request(1, other));
  runUntilCheckpoint(h, 1);
  engine.cancel(1, 0.0);
  h.runUntilIdle();
  const std::vector<uint32_t> prompt(18001, 42);
  engine.submit(request(2, prompt));
  runUntilCheckpoint(h, 2);
  auto pinned = resources.lookup(prompt, {});
  require(pinned.resumeBoundary() == kPrefillCheckpointTokens &&
              resources.lookup(other, {}).resumeBoundary() == kPrefillCheckpointTokens,
          "fixture did not pin its checkpoint beside the other one");
  // Memory is full: buffers come only from states the cache lets go.
  *executor.evictedStateBytes = 0;
  executor.reservationRoom = [&] {
    if (*executor.evictedStateBytes < 64)
      return false;
    *executor.evictedStateBytes -= 64;
    return true;
  };
  double now = 1000;
  tickUntil(h, now, [&] { return engine.snapshot().checkpointPublicationFailures == 2; },
            "the checkpoints after the pinned one did not fail");
  const auto counters = engine.snapshot();
  require(counters.checkpointPublications == 2 &&
              counters.resources.stateCache.checkpointEvictions == 0 &&
              resources.lookup(other, {}).resumeBoundary() == kPrefillCheckpointTokens,
          "a checkpoint that could not be published recycled another lane's");
  pinned = {};
  engine.cancel(2, 0.0);
  h.runUntilIdle();
}

// A checkpoint whose predecessor a reader pins takes no room before its command: unpinned meanwhile, it takes the
// predecessor's buffers after it; still pinned, it is not published.
void testPinnedPredecessorReleasedDuringTheCommand() {
  test::EngineHarness h({.pages = 1024, .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
  engine::Cache &resources = h.cache;
  Executor &executor = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  bool memoryFull = false;
  executor.reservationRoom = [&] {
    if (*executor.evictedStateBytes >= 64) {
      *executor.evictedStateBytes -= 64;
      return true;
    }
    return !memoryFull;
  };
  // Checkpoints at 4096 and 8192: the command [6144, 8192) ends at the second.
  const std::vector<uint32_t> prompt(3 * kPrefillCheckpointTokens + 1, 43);
  engine.submit(request(1, prompt));
  double now = 1;
  tickUntil(h, now,
            [&] {
              return executor.requests.contains(1) &&
                     executor.requests.at(1).position == 6144 && !engine.commandInFlight();
            },
            "the request did not reach the command before its next checkpoint");
  CacheLookup pinned = resources.lookup(prompt, {});
  require(pinned.resumeBoundary() == kPrefillCheckpointTokens,
          "fixture did not pin the lane's checkpoint");
  // Memory is full: buffers come only from a state the cache lets go.
  memoryFull = true;
  *executor.evictedStateBytes = 0;
  executor.holdPrefillUntil = std::make_shared<std::atomic<bool>>(false);
  require(tickAt(h, now++) && engine.commandInFlight() &&
              executor.requests.at(1).position == 2 * kPrefillCheckpointTokens,
          "the command did not run to the next checkpoint");
  pinned = {};
  *executor.holdPrefillUntil = true;
  tickUntil(h, now, [&] { return !engine.commandInFlight(); },
            "the command did not complete");
  const auto counters = engine.snapshot();
  require(counters.checkpointPublications == 2 && counters.checkpointPublicationFailures == 0 &&
              executor.snapshots == 1 &&
              counters.resources.stateCache.checkpointRetirements == 1 &&
              counters.resources.stateCache.evictions == 0 &&
              resources.probe(prompt, {}).cachedTokens() == 2 * kPrefillCheckpointTokens,
          "the checkpoint was not taken in its predecessor's buffers once the pin went");
  executor.holdPrefillUntil.reset();
  memoryFull = false;
  tickUntil(h, now, [&] { return idle(engine); }, "the request did not finish");
  require(events.completedCount == 1 && events.failedCount == 0, "the request failed");
}

void testFailedReplacementContinuesWithoutRecoveryPoint() {
  test::EngineHarness h({.pages = 1024, .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
  engine::Cache &resources = h.cache;
  Executor &executor = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  const std::vector<uint32_t> prompt(25001, 36);
  engine.submit(request(550, prompt));
  runUntilCheckpoint(h, 1);
  executor.denyReservationAt = 2 * kPrefillCheckpointTokens;
  for (uint32_t step = 0; step < 32 &&
       !engine.snapshot().checkpointPublicationFailures; ++step)
    static_cast<void>(tickAt(h, step + 1));
  require(engine.snapshot().checkpointPublicationFailures == 1 &&
              resources.snapshot().stateCache.entries == 0 &&
              events.failedCount == 0,
          "denied replacement kept the retired checkpoint or failed inference");
  // The checkpoints from 12288 on land; the last, at 20480, stays.
  h.runUntilIdle();
  require(events.completedCount == 1 && executor.prefillRows == prompt.size() &&
              resources.snapshot().stateCache.entries == 2 &&
              resources.snapshot().stateCache.checkpointEntries == 1,
          "inference did not recover from a skipped checkpoint publication");
}

void testRollingHandleCannotRetirePromotedState() {
  test::EngineHarness h({.pages = 1024, .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
  engine::Cache &resources = h.cache;
  engine::Engine &engine = h.engine;
  const std::vector<uint32_t> prompt(25001, 37);
  engine.submit(request(560, prompt));
  runUntilCheckpoint(h, 1);
  {
    auto existing = resources.lookup(prompt, {});
    require(resources.reuseCompositeState(existing.state->kvBlock(), false),
            "shared ordinary boundary could not reuse its checkpoint");
  }
  h.runUntilIdle();
  const std::vector<uint32_t> prefix(
      prompt.begin(), prompt.begin() + kPrefillCheckpointTokens + 1);
  // Beside the promoted state: the replay state and the last checkpoint.
  require(resources.snapshot().stateCache.entries == 3 &&
              resources.snapshot().stateCache.checkpointEntries == 1 &&
              resources.lookup(prefix, {}).resumeBoundary() ==
                  kPrefillCheckpointTokens,
          "old rolling handle deleted a state promoted by another request");
}

// With room for it, the next checkpoint takes buffers of its own before its command, and the lane's checkpoint retires
// once it is published.
void testCheckpointRetiresOnceItsSuccessorIsPublished() {
  test::EngineHarness h({.pages = 1024, .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
  engine::Cache &resources = h.cache;
  Executor &executor = h.model;
  engine::Engine &engine = h.engine;
  engine.submit(request(430, std::vector<uint32_t>(25001, 23)));
  runUntilCheckpoint(h, 1);
  executor.reservationObserver = [&] {
    require(resources.snapshot().stateCache.checkpointEntries == 1 &&
                resources.snapshot().stateCache.checkpointRetirements == 0,
            "the next checkpoint's buffers retired the lane's checkpoint before its command");
  };
  runUntilCheckpoint(h, 2);
  require(capturedStates(executor, 430) ==
                  std::vector<std::pair<uint32_t, uint64_t>>{{4096, 4096}, {8192, 8192}} &&
              executor.snapshots == 0 && engine.snapshot().captureCuts == 0,
          "the next checkpoint was not captured in its command");
  require(resources.snapshot().stateCache.entries == 1 &&
              resources.snapshot().stateCache.evictions == 0 &&
              resources.snapshot().stateCache.checkpointRetirements == 1 &&
              engine.snapshot().checkpointPublicationFailures == 0,
          "the lane's checkpoint did not retire once the next one was published");
  engine.cancel(430, 0.0);
  h.runUntilIdle();
}

// A command that captures the lane's next checkpoint and is cancelled, expires or fails publishes nothing and leaves
// the lane its checkpoint, even with memory full; a retry resumes there.
void testInterruptedCommandKeepsTheLanesCheckpoint() {
  enum class End { Cancelled, Expired, Failed };
  for (const bool full : {false, true}) {
    for (const End end : {End::Cancelled, End::Expired, End::Failed}) {
      test::EngineHarness h({.pages = 1024, .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
      engine::Cache &resources = h.cache;
      Executor &executor = h.model;
      Events &events = h.events;
      engine::Engine &engine = h.engine;
      bool memoryFull = false;
      executor.reservationRoom = [&] {
        if (*executor.evictedStateBytes >= 64) {
          *executor.evictedStateBytes -= 64;
          return true;
        }
        return !memoryFull;
      };
      // Checkpoints at 4096, 8192 and 12288: the command [6144, 8192) captures the one at 8192.
      const std::vector<uint32_t> prompt(18001, 24);
      auto first = request(1, prompt);
      first.deadlineMilliseconds = 1'000;
      engine.submit(std::move(first));
      double now = 1;
      tickUntil(h, now,
                [&] {
                  return executor.requests.contains(1) &&
                         executor.requests.at(1).position == 6144 && !engine.commandInFlight();
                },
                "the request did not reach the command before its next checkpoint");
      memoryFull = full;
      if (full)
        *executor.evictedStateBytes = 0;
      executor.holdPrefillUntil = std::make_shared<std::atomic<bool>>(false);
      if (end == End::Failed)
        executor.nonFinitePrefills.insert(1);
      require(tickAt(h, now++) && engine.commandInFlight() &&
                  engine.snapshot().checkpointPublications == 1 &&
                  resources.snapshot().stateCache.checkpointEntries == 1,
              "the command took the lane's checkpoint before it ran");
      if (end == End::Cancelled)
        engine.cancel(1, 0.0);
      if (end == End::Expired)
        static_cast<void>(tickAt(h, now = 1'000));
      *executor.holdPrefillUntil = true;
      tickUntil(h, now, [&] { return idle(engine); }, "the request did not end");
      require(end == End::Cancelled
                  ? engine.snapshot().cancelled == 1
                  : events.failures == std::vector<std::string>{end == End::Expired
                                                                    ? "deadline_exceeded"
                                                                    : "model_result_invalid"},
              "the request did not end as its command did");
      require(engine.snapshot().checkpointPublications == 1 &&
                  resources.snapshot().stateCache.checkpointRetirements == 0 &&
                  resources.snapshot().stateCache.evictions == 0 &&
                  resources.lookup(prompt, {}).resumeBoundary() == 4096,
              "an interrupted command cost the lane its checkpoint");
      executor.holdPrefillUntil.reset();
      executor.nonFinitePrefills.clear();
      const uint32_t completed = events.completedCount;
      engine.submit(request(2, prompt));
      tickUntil(h, now, [&] { return idle(engine); }, "the retry did not finish");
      require(events.starts.back() == 4096 && events.completedCount == completed + 1,
              "the retry did not resume from the lane's checkpoint");
    }
  }
}

// With memory full, a state refused buffers before its command takes the lane's checkpoint's after it, and no other
// state goes; a cancel there leaves the checkpoint.
void testRefusedStateTakesTheCheckpointAfterItsCommand() {
  enum class Kind { Junction, Checkpoint, ReplayPoint };
  for (const Kind kind : {Kind::Junction, Kind::Checkpoint, Kind::ReplayPoint}) {
    for (const bool cancelled : {false, true}) {
      test::EngineHarness h({.pages = 1024, .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
      engine::Cache &resources = h.cache;
      Executor &executor = h.model;
      Events &events = h.events;
      engine::Engine &engine = h.engine;
      bool memoryFull = false;
      executor.reservationRoom = [&] {
        if (*executor.evictedStateBytes >= 64) {
          *executor.evictedStateBytes -= 64;
          return true;
        }
        return !memoryFull;
      };
      // States a reclaim could take: another conversation's checkpoint, the one the prompt resumes from at 64 and, for
      // the junction, the one of the conversation that leaves the prompt at 6016.
      const std::vector<uint32_t> other(25001, 41);
      engine.submit(request(1, other));
      runUntilCheckpoint(h, 1);
      engine.cancel(1, 0.0);
      h.runUntilIdle();
      // The prompt's commands end at 2112, 4160, 6208 and 8256: the checkpoint at 4096 lies in the second, and the
      // junction at 6016, the checkpoint at 8192 or the replay point at 6976 in the next.
      const uint32_t length =
          kind == Kind::Junction ? 8001 : kind == Kind::Checkpoint ? 12001 : 7001;
      const uint32_t boundary =
          kind == Kind::Junction ? 6016 : kind == Kind::Checkpoint ? 8192 : 6976;
      const uint32_t start = kind == Kind::Junction ? 4160 : 6208;
      std::vector<uint32_t> prompt(length);
      std::iota(prompt.begin(), prompt.end(), 1);
      const std::vector<uint32_t> resumed(prompt.begin(), prompt.begin() + 65);
      engine.submit(request(2, resumed));
      h.runUntilIdle();
      std::vector<uint32_t> branch(prompt.begin(), prompt.begin() + 6016);
      branch.resize(6016 + KvCache::pageTokens, 0);
      if (kind == Kind::Junction) {
        resources.beginRequest(999);
        require(resources.ensureTokens(999, branch.size()).granted(),
                "junction fixture could not allocate its KV prefix");
        resources.publishCompositeState(
            test::publishBlocks(resources, 999, branch, static_cast<uint32_t>(branch.size())),
            std::make_shared<State>(), false);
        resources.endRequest(999);
      }
      engine.submit(request(3, prompt));
      double now = 100;
      tickUntil(h, now,
                [&] {
                  return executor.requests.contains(3) &&
                         executor.requests.at(3).position == start &&
                         !engine.commandInFlight();
                },
                "the prompt did not reach the command of its state");
      require(events.starts.back() == 64 &&
                  capturedStates(executor, 3) ==
                      std::vector<std::pair<uint32_t, uint64_t>>{{4096, 4160}} &&
                  resources.probe(prompt, {}).cachedTokens() == 4096,
              "fixture did not leave the lane its checkpoint at 4096");
      // Memory fills: the idle buffers in the pool went back to the host.
      memoryFull = true;
      *executor.evictedStateBytes = 0;
      if (cancelled)
        executor.holdPrefillUntil = std::make_shared<std::atomic<bool>>(false);
      require(tickAt(h, now++) && executor.requests.at(3).position == boundary &&
                  engine.snapshot().captureCuts == 1 &&
                  capturedStates(executor, 3).size() == 1 &&
                  resources.snapshot().stateCache.checkpointRetirements == 0 &&
                  resources.probe(prompt, {}).cachedTokens() == 4096,
              "the refused state did not end its command, or took the lane's checkpoint");
      std::vector<uint32_t> pastBranch = branch;
      pastBranch.push_back(0);
      const auto cached = [&] {
        return resources.probe(other, {}).cachedTokens() == 4096 &&
               resources.probe(resumed, {}).cachedTokens() == 64 &&
               (kind != Kind::Junction ||
                resources.probe(pastBranch, {}).cachedTokens() == branch.size()) &&
               resources.snapshot().stateCache.evictions == 0;
      };
      if (cancelled) {
        engine.cancel(3, 0.0);
        *executor.holdPrefillUntil = true;
        tickUntil(h, now, [&] { return idle(engine); }, "the request did not end");
        require(executor.snapshots == 0 &&
                    resources.snapshot().stateCache.checkpointRetirements == 0 &&
                    resources.probe(prompt, {}).cachedTokens() == 4096 && cached(),
                "a cancelled command cost the lane its checkpoint or another state");
        continue;
      }
      tickUntil(h, now, [&] { return !engine.commandInFlight(); },
                "the command did not complete");
      require(executor.snapshots == 1 &&
                  resources.snapshot().stateCache.checkpointRetirements == 1 &&
                  resources.probe(prompt, {}).cachedTokens() == boundary && cached(),
              "the state was not taken in the lane's checkpoint's buffers after its command");
      const auto counters = engine.snapshot();
      require((kind == Kind::Junction ? counters.junctionMaterializations
               : kind == Kind::Checkpoint ? counters.checkpointPublications - 2
                                          : counters.replayStatePublications - 1) == 1 &&
                  counters.recycledStatePublications == 0,
              "the state was not published");
      memoryFull = false;
      tickUntil(h, now, [&] { return idle(engine); }, "the request did not finish");
      // Reported complete: the cancelled conversation and both prompts.
      require(events.completedCount == 3 && events.failedCount == 0, "a request failed");
    }
  }
}

// A checkpoint that a reclaim still writes in place gives its lane's next state no buffers, so it stays.
void testACheckpointBeingWrittenStaysWithItsLane() {
  test::EngineHarness h({.pages = 1024, .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
  h.model.offloadTier = std::make_shared<OffloadControl>(OffloadControl{.staging = false});
  bool memoryFull = false;
  h.model.reservationRoom = [&] { return !memoryFull; };
  const std::vector<uint32_t> prompt(7001, 8);
  h.engine.submit(h.request(1, prompt));
  h.runUntil([&] { return h.model.requests.contains(1) && h.model.requests.at(1).position == 6144 &&
                          !h.engine.commandInFlight(); },
             "the prompt did not reach its last command");
  memoryFull = true;
  h.runUntil([&] { return h.engine.commandInFlight(); }, "the last command did not start");
  static_cast<void>(test::stateStep(h.cache));
  h.runUntilIdle();
  require(h.model.snapshots == 0 && h.cache.snapshot().stateCache.checkpointRetirements == 0 &&
              h.cache.probe(prompt, {}).cachedTokens() == 4096,
          "a lane lost a checkpoint whose write kept its buffers");
}

// Publishing a junction, an ordinary state, retires the lane's earlier progress point, so the replay state finds no
// checkpoint of the lane's to keep.
void testJunctionRetiresEarlierProgressPoint() {
  test::EngineHarness h({.pages = 1024, .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
  engine::Cache &resources = h.cache;
  engine::Engine &engine = h.engine;
  const std::vector<uint32_t> prompt(20001, 29);
  // Another conversation leaves the prompt at 18432, where the request plans a junction, past its checkpoint at 16384.
  std::vector<uint32_t> branch(prompt.begin(), prompt.begin() + 18432);
  branch.resize(18432 + KvCache::pageTokens, 30);
  resources.beginRequest(470);
  require(resources.ensureTokens(470, branch.size()).granted(),
          "junction fixture could not allocate its KV prefix");
  resources.publishCompositeState(
      test::publishBlocks(resources, 470, branch, static_cast<uint32_t>(branch.size())),
      std::make_shared<State>(), false);
  resources.endRequest(470);
  engine.submit(request(471, prompt));
  double now = 1;
  tickUntil(h, now, [&] { return engine.snapshot().junctionMaterializations == 1; },
            "the request did not publish its junction");
  require(engine.snapshot().checkpointPublications == 4 &&
              resources.snapshot().stateCache.checkpointEntries == 0 &&
              resources.snapshot().stateCache.entries == 2,
          "the junction left a superseded progress checkpoint resident");
  h.runUntilIdle();
  require(resources.snapshot().stateCache.entries == 3 &&
              resources.lookup(prompt, {}).resumeBoundary() == 20000,
          "the request did not publish its replay state after the junction");
}

// Of conversations sharing a long system prompt the second resumes from the first's kept last checkpoint and pins a
// junction where they part, which retires that checkpoint; the third resumes at the junction.
void testSecondConversationResumesFromTheLastCheckpoint() {
  test::EngineHarness h({.pages = 1024, .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
  engine::Cache &resources = h.cache;
  Executor &executor = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  // A 12000-token system prompt, then 201 tokens of the conversation's own:
  // checkpoints at 4096 and 8192, the replay state at 12192.
  std::vector<uint32_t> system(12000);
  std::iota(system.begin(), system.end(), 1);
  const auto conversation = [&](uint32_t first) {
    std::vector<uint32_t> prompt = system;
    prompt.resize(system.size() + 201);
    std::iota(prompt.begin() + system.size(), prompt.end(), first);
    return prompt;
  };
  engine.submit(request(1, conversation(100'000)));
  h.runUntilIdle();
  auto counters = engine.snapshot();
  require(counters.checkpointPublications == 2 &&
              counters.resources.stateCache.checkpointRetirements == 1 &&
              counters.resources.stateCache.checkpointEntries == 1 &&
              counters.resources.stateCache.checkpointBytes == 64 &&
              counters.resources.stateCache.entries == 2,
          "the first conversation did not keep its last checkpoint");
  // Only the last stays: a prompt that leaves the system prompt before 8192 finds no state.
  std::vector<uint32_t> early(system.begin(), system.begin() + 6000);
  early.resize(6100, 7);
  require(resources.probe(early, {}).cachedTokens() == 0,
          "a checkpoint outlived the one that replaced it");

  const uint32_t computed = executor.prefillRows;
  engine.submit(request(2, conversation(200'000)));
  h.runUntilIdle();
  counters = engine.snapshot();
  require(events.starts.back() == 8192 && executor.restored == 8192 &&
              executor.prefillRows - computed == 12201 - 8192 &&
              counters.junctionMaterializations == 1,
          "the second conversation did not resume from the kept checkpoint");
  require(counters.resources.stateCache.checkpointEntries == 0 &&
              counters.resources.stateCache.checkpointRetirements == 2 &&
              counters.resources.stateCache.entries == 3,
          "the junction did not retire the checkpoint it supersedes");

  const uint32_t restored = executor.restored;
  engine.submit(request(3, conversation(300'000)));
  h.runUntilIdle();
  require(events.starts.back() == 12000 && executor.restored == restored + 12000 &&
              events.completedCount == 3 && events.failedCount == 0,
          "the third conversation did not resume from the junction");
}

// A prompt that shares less than one checkpoint interval with a cached one finds no checkpoint below where they part,
// and one shorter than an interval plans none.
void testShortSharedPrefixFindsAndKeepsNoCheckpoint() {
  test::EngineHarness h({.pages = 1024, .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  // Checkpoints at 4096 and 8192; the one at 8192 stays.
  std::vector<uint32_t> cached(12201);
  std::iota(cached.begin(), cached.end(), 1);
  engine.submit(request(1, cached));
  h.runUntilIdle();
  std::vector<uint32_t> shorter(cached.begin(), cached.begin() + 3000);
  shorter.resize(4001, 7);
  engine.submit(request(2, shorter));
  h.runUntilIdle();
  const auto counters = engine.snapshot();
  require(events.starts.back() == 0 && counters.checkpointPublications == 2 &&
              counters.resources.stateCache.checkpointEntries == 1 &&
              events.completedCount == 2 && events.failedCount == 0,
          "a short prompt resumed from or kept a checkpoint");
}

// The checkpoint a prompt keeps is as disposable as any: reclaim, and a later publication that finds no room, take it
// before an ordinary state.
void testKeptCheckpointGoesFirstUnderPressure() {
  GovernedHost host;
  test::EngineHarness h({.pages = 1024,
                         .engine = host.connect({}),
                         .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
  engine::Cache &resources = h.cache;
  Executor &executor = h.model;
  engine::Engine &engine = h.engine;
  const std::vector<uint32_t> hot(65, 27);
  engine.submit(request(1, hot));
  h.runUntilIdle();
  // Each keeps its checkpoint at 8192 beside its replay state at 12192.
  const auto keep = [&](uint64_t id, uint32_t token) {
    const std::vector<uint32_t> prompt(12201, token);
    engine.submit(request(id, prompt));
    h.runUntilIdle();
    require(resources.snapshot().stateCache.checkpointEntries == 1,
            "the prompt did not keep its last checkpoint");
    return prompt;
  };
  const std::vector<uint32_t> first = keep(2, 28);
  require(test::evictStep(resources).gave() &&
              resources.snapshot().stateCache.checkpointEvictions == 1 &&
              resources.snapshot().stateCache.entries == 2 &&
              resources.lookup(hot, {}).resumeBoundary() == 64 &&
              resources.lookup(first, {}).resumeBoundary() == 12192,
          "reclaim took an ordinary state before the kept checkpoint");

  const std::vector<uint32_t> second = keep(3, 29);
  // While the engine may not grow, a state's buffers take no free pages: the
  // next replay point, refused them once, recycles a state.
  host.pause(true);
  executor.deniedReservations = 1;
  const std::vector<uint32_t> next(65, 30);
  engine.submit(request(4, next));
  h.runUntilIdle();
  const auto counters = engine.snapshot();
  require(counters.recycledStatePublications == 1 &&
              counters.replayStatePublicationFailures == 0 &&
              counters.resources.stateCache.checkpointEvictions == 2 &&
              counters.resources.stateCache.checkpointEntries == 0 &&
              counters.resources.stateCache.entries == 4 &&
              resources.lookup(hot, {}).resumeBoundary() == 64 &&
              resources.lookup(first, {}).resumeBoundary() == 12192 &&
              resources.lookup(second, {}).resumeBoundary() == 12192 &&
              resources.lookup(next, {}).resumeBoundary() == 64,
          "a publication without room took an ordinary state before the kept checkpoint");
}

// A checkpoint that is two lanes' recovery point retires with the first's progress only once the second's replay point
// is published.
void testSharedCheckpointSurvivesPeerReplayPoint() {
  for (const bool refused : {false, true}) {
    test::EngineHarness h({.pages = 2048, .shape = [](Executor &shape) { shape.maximumLanes = 2; }});
    engine::Cache &resources = h.cache;
    Executor &executor = h.model;
    Events &events = h.events;
    engine::Engine &engine = h.engine;
    executor.decodeFinishes = false;
    // Checkpoints at 4096 and 8192, the replay state at 12192.
    std::vector<uint32_t> first(12201);
    std::iota(first.begin(), first.end(), 1);
    engine.submit(request(1, first));
    runUntilCheckpoint(h, 1);
    // The second follows the first to 6000, where the first plans no state past 4096, so it does not wait for the
    // first.
    std::vector<uint32_t> second(first.begin(), first.begin() + 6000);
    second.resize(6201, 0);
    EngineRequest decoding = request(2, second);
    decoding.maxNewTokens = 1000;
    // A lookup holds the shared checkpoint while the second's replay point
    // is refused, so that the refusal cannot recycle it.
    std::optional<CacheLookup> held;
    if (refused) {
      held = resources.lookup(first, {});
      executor.denyReservationAt = 6176;
    }
    engine.submit(std::move(decoding));
    double now = 200;
    tickUntil(h, now,
              [&] {
                const auto counters = engine.snapshot();
                return counters.replayStatePublications +
                           counters.replayStatePublicationFailures ==
                       1;
              },
              "the second lane did not reach its replay point");
    require(events.starts.back() == 4096 &&
                engine.snapshot().replayStatePublicationFailures == (refused ? 1U : 0U) &&
                engine.snapshot().checkpointPublications == 1 &&
                resources.probe(first, {}).cachedTokens() == 4096,
            "the second lane's replay point retired the first lane's recovery point");
    held.reset();
    executor.denyReservationAt.reset();
    tickUntil(h, now, [&] { return engine.snapshot().checkpointPublications == 2; },
              "the first lane did not reach its next checkpoint");
    // Refused, the second lane still resumes from the shared checkpoint; otherwise its replay point serves it.
    require(resources.probe(second, {}).cachedTokens() == (refused ? 4096U : 6176U) &&
                resources.snapshot().stateCache.checkpointEntries == (refused ? 2U : 1U),
            "the first lane's next checkpoint retired the second lane's recovery point");
    executor.decodeFinishes = true;
    tickUntil(h, now, [&] { return idle(engine); }, "the lanes did not finish");
    const auto counters = engine.snapshot();
    require(events.completedCount == 2 && events.failedCount == 0 &&
                counters.resources.activeRequests == 0 &&
                counters.resources.stateCache.pinned == 0 &&
                counters.resources.stateCache.inUse == 0 &&
                counters.resources.stateCache.entries == 3 &&
                counters.resources.stateCache.checkpointEntries == (refused ? 2U : 1U) &&
                resources.probe(first, {}).cachedTokens() == 12192,
            "the lanes did not both finish, or left something behind");
  }
}

// With memory full, a replay point refused buffers of its own takes its lane's
// checkpoint's, not the other lane's older checkpoint; with room, both stay.
void testReplayPointWithoutRoomTakesItsOwnCheckpoint() {
  for (const bool full : {true, false}) {
    GovernedHost host;
    test::EngineHarness h({.pages = 4096,
                           .engine = host.connect({}),
                           .shape = [](Executor &shape) { shape.maximumLanes = 2; }});
    engine::Cache &resources = h.cache;
    Executor &executor = h.model;
    engine::Engine &engine = h.engine;
    bool memoryFull = false;
    executor.reservationRoom = [&] {
      if (*executor.evictedStateBytes >= 64) {
        *executor.evictedStateBytes -= 64;
        return true;
      }
      return !memoryFull;
    };
    // Checkpoints at 4096 and 8192, the replay state at 12192; the other
    // prompt checkpoints every 4096 tokens until it ends.
    std::vector<uint32_t> prompt(12201);
    std::iota(prompt.begin(), prompt.end(), 1'000'000);
    std::vector<uint32_t> other(40001);
    std::iota(other.begin(), other.end(), 1);
    // Leaves the prompt past its checkpoint at 8192.
    std::vector<uint32_t> branch(prompt.begin(), prompt.begin() + 9000);
    branch.resize(9100, 7);
    engine.submit(request(2, other));
    double now = 1;
    tickUntil(h, now, [&] { return engine.snapshot().checkpointPublications == 1; },
              "the other lane did not publish its first checkpoint");
    engine.submit(request(1, prompt));
    // Its commands up to the replay point capture no other state.
    tickUntil(h, now, [&] { return resources.probe(branch, {}).cachedTokens() == 8192; },
              "the lane did not publish its checkpoint at 8192");
    require(resources.probe(other, {}).cachedTokens() == 4096,
            "fixture did not leave each lane its checkpoint");
    host.pause(true);
    memoryFull = full;
    // Memory fills: the idle buffers the retired checkpoint at 4096 left in the pool went back to the host.
    if (full)
      *executor.evictedStateBytes = 0;
    tickUntil(h, now,
              [&] {
                const auto counters = engine.snapshot();
                return counters.replayStatePublications +
                           counters.replayStatePublicationFailures ==
                       1;
              },
              "the lane did not reach its replay point");
    require(engine.snapshot().replayStatePublications == 1 &&
                resources.snapshot().stateCache.checkpointEvictions == 0 &&
                resources.probe(prompt, {}).cachedTokens() == 12192 &&
                resources.probe(other, {}).cachedTokens() == 4096,
            "the replay point took the other lane's recovery point");
    require(resources.probe(branch, {}).cachedTokens() == (full ? 0U : 8192U),
            full ? "a replay point refused room kept its checkpoint"
                 : "a replay point with room retired its checkpoint");
    engine.cancel(2, 0.0);
    tickUntil(h, now, [&] { return idle(engine); }, "the lanes did not end");
  }
}

// The cache loses the deepest state on the prompt's chain.
void dropDeepestState(engine::Cache &cache, const std::vector<uint32_t> &prompt) {
  CacheLookup lookup = cache.lookup(prompt, {});
  require(lookup.state.has_value(), "the prompt's chain holds no state");
  const uint64_t block = lookup.state->kvBlock();
  lookup = {};
  cache.invalidateState(block);
}

// A Background lane decodes `history` tokens past its prompt, loses its lane to a Normal request and its replay point
// to a reclaim, and so resumes from the checkpoint before it.
void suspendWithoutTheReplayPoint(test::EngineHarness &h, double &now, const std::vector<uint32_t> &prompt,
                                  uint32_t history) {
  Executor &executor = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  // Its decode captures no state (Model::capturesInDecode), so the deepest state it holds is its replay point.
  executor.decodeStateCaptures = false;
  executor.beginAllocationFailure = metal::AllocationFailure::HostPressure;
  executor.beginGrowthBlocked = [&executor] {
    return executor.lastBeginId == 2 && executor.requests.at(1).resident;
  };
  auto background = request(1, prompt);
  background.priority = RequestPriority::Background;
  background.maxNewTokens = 10'000;
  engine.submit(std::move(background));
  tickUntil(h, now, [&] { return events.outputs[1].size() == history; }, "the lane did not decode its history");
  engine.submit(request(2, std::vector<uint32_t>(65, 2)));
  tickUntil(h, now, [&] { return executor.suspensions == 1; }, "the Normal request did not take the lane");
  dropDeepestState(h.cache, prompt);
}

// A resumed lane's command that captures its replay point and the end of its history past it keeps the checkpoint it
// resumed from cached beside both.
void testStatePastTheReplayPointKeepsTheCheckpoint() {
  test::EngineHarness h({.pages = 1024, .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
  engine::Cache &resources = h.cache;
  Executor &executor = h.model;
  engine::Engine &engine = h.engine;
  executor.decodeFinishes = false;
  // Checkpoints at 4096 and 8192, the replay point at 12192, the history's end at 12256: the lane resumes from 8192,
  // and its command [10240, 12265) captures both.
  std::vector<uint32_t> prompt(12201);
  std::iota(prompt.begin(), prompt.end(), 1);
  double now = 1;
  suspendWithoutTheReplayPoint(h, now, prompt, 64);
  tickUntil(h, now,
            [&] { return executor.prefillChunks.at(1) == 8 && !engine.commandInFlight(); },
            "the resumed lane did not reach its history's end");
  std::vector<uint32_t> branch(prompt.begin(), prompt.begin() + 9000);
  branch.resize(9100, 0);
  require(executor.restored == 8192 &&
              capturedStates(executor, 1) == std::vector<std::pair<uint32_t, uint64_t>>{
                                                 {4096, 4096},
                                                 {8192, 8192},
                                                 {12192, 12201},
                                                 {12192, 12265},
                                                 {12256, 12265}} &&
              engine.snapshot().checkpointPublications == 3,
          "the resumed lane did not capture its replay point and its history's end");
  require(resources.probe(branch, {}).cachedTokens() == 8192 &&
              resources.snapshot().stateCache.checkpointEntries == 2,
          "a state past the replay point retired the checkpoint the replay point keeps");
  executor.decodeFinishes = true;
  tickUntil(h, now, [&] { return idle(engine); }, "the lane did not finish");
}

// Refused buffers of its own, the prompt's replay point takes the checkpoint before it rather than another
// conversation's state, also when its own command captures that checkpoint.
void testReplayPointWithoutRoomTakesTheCheckpointItsCommandCaptures() {
  GovernedHost host;
  test::EngineHarness h({.pages = 1024,
                         .engine = host.connect({.prefillCheckpointTokens = 3072}),
                         .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
  engine::Cache &resources = h.cache;
  Executor &executor = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  executor.decodeFinishes = false;
  executor.decodeTokens = 8;
  bool memoryFull = false;
  executor.reservationRoom = [&] {
    if (*executor.evictedStateBytes >= 64) {
      *executor.evictedStateBytes -= 64;
      return true;
    }
    return !memoryFull;
  };
  // A checkpoint at 3072, the replay point at 6656, the history's end at 8256: the lane resumes from 3072, and its
  // command [5120, 7168) captures its checkpoint at 6144 and the replay point.
  std::vector<uint32_t> prompt(6657);
  std::iota(prompt.begin(), prompt.end(), 1);
  double now = 1;
  suspendWithoutTheReplayPoint(h, now, prompt, 1600);
  tickUntil(h, now, [&] { return events.usage.contains(2); },
            "the Normal request did not finish");
  // A state's buffers come only from a state the cache lets go. One state's are idle in the pool, and the checkpoint
  // takes them.
  host.pause(true);
  memoryFull = true;
  *executor.evictedStateBytes = 64;
  const uint64_t evictions = resources.snapshot().stateCache.evictions;
  tickUntil(h, now,
            [&] { return executor.prefillChunks.at(1) == 6 && !engine.commandInFlight(); },
            "the resumed lane did not reach its replay point");
  const auto counters = engine.snapshot();
  require(executor.restored == 3072 &&
              capturedStates(executor, 1).back() == std::pair<uint32_t, uint64_t>{6656, 7168} &&
              counters.replayStatePublications == 3 && counters.checkpointPublications == 1 &&
              counters.resources.stateCache.evictions == evictions &&
              resources.probe(std::vector<uint32_t>(65, 2), {}).cachedTokens() == 64 &&
              resources.probe(prompt, {}).cachedTokens() == 6656,
          "the replay point refused room recycled another conversation's state");
  host.pause(false);
  memoryFull = false;
  executor.decodeFinishes = true;
  tickUntil(h, now, [&] { return idle(engine); }, "the lane did not finish");
  require(events.completedCount == 2 && events.failedCount == 0, "a request failed");
}

void testShortSuffixContinuesCheckpointDraftState() {
  test::EngineHarness h({.pages = 1024, .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
  Executor &executor = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  const std::vector<uint32_t> prompt(18001, 30);
  engine.submit(request(480, prompt));
  runUntilCheckpoint(h, 1);
  engine.cancel(480, 0.0);
  h.runUntilIdle();
  std::vector<uint32_t> shorter(
      prompt.begin(), prompt.begin() + kPrefillCheckpointTokens + 209);
  engine.submit(request(481, shorter));
  h.runUntilIdle();
  require(events.starts.back() == kPrefillCheckpointTokens &&
              executor.restoredDraft &&
              draftContextRows(executor.plans.at(481)) == 209 &&
              executor.plans.at(481).restoresDraftState,
          "short checkpoint suffix discarded or rebuilt its restored draft window");
}

void testDefaultCheckpointRestoresLatestCommittedPrefix() {
  test::EngineHarness h({.pages = 2048, .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
  engine::Cache &resources = h.cache;
  Executor &executor = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  const std::vector<uint32_t> donor(32769, 61);
  engine.submit(request(600, donor));
  for (uint32_t step = 0; step < 128; ++step) {
    static_cast<void>(tickAt(h, step + 1));
    if (!engine.commandInFlight() &&
        executor.requests.at(600).position == 22528)
      break;
  }
  const auto committed = engine.snapshot();
  require(!engine.commandInFlight() && executor.prefillRows == 22528 &&
              executor.requests.at(600).position == 22528 &&
              committed.resources.pool.pagesPrefix == 22528 / KvCache::pageTokens,
          "fixture did not commit 22528 prompt tokens before cancellation");
  require(committed.checkpointPublications == 5 &&
              committed.checkpointPublicationFailures == 0 &&
              committed.resources.stateCache.entries == 1 &&
              committed.resources.stateCache.checkpointEntries == 1 &&
              committed.resources.stateCache.checkpointRetirements == 4,
          "default checkpoints accumulated or lost temporary states");
  {
    const auto lookup = resources.lookup(donor, {});
    require(lookup.kvBoundary == 22528 && lookup.resumeBoundary() == 20480,
            "completed KV tail did not retain its preceding 4K checkpoint");
  }
  engine.cancel(600, 0.0);
  h.runUntilIdle();
  require(engine.snapshot().cancelled == 1 &&
              resources.snapshot().stateCache.checkpointEntries == 1,
          "cancellation removed its completed recovery point");

  std::vector<uint32_t> branch(donor.begin(), donor.begin() + 22529);
  branch.back() = 62;
  engine.submit(request(601, branch));
  h.runUntilIdle();
  const auto finished = engine.snapshot();
  require(events.startIds.back() == 601 &&
              events.starts.back() == 20480 &&
              executor.prefillRows - 22528 == 2049 &&
              finished.completed == 1 && finished.cancelled == 1 &&
              events.failedCount == 0,
          "branch replayed before its latest checkpoint or failed completion");
  // The checkpoint the branch resumed from is its prompt's last: it stays beside the replay state.
  require(finished.checkpointPublications == 5 &&
              finished.replayStatePublications == 1 &&
              finished.resources.stateCache.entries == 2 &&
              finished.resources.stateCache.checkpointEntries == 1 &&
              finished.resources.stateCache.checkpointRetirements == 4 &&
              resources.lookup(branch, {}).resumeBoundary() == 22528,
          "branch completion did not keep its last checkpoint beside its replay state");
}

// No checkpoint is planned within one prefill chunk of where a request resumes or of its replay boundary.
void testCheckpointsSkipNearResumeAndReplayBoundaries() {
  test::EngineHarness h({.pages = 1024, .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
  Executor &executor = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  const auto checkpointPlanned = [&](uint64_t id) {
    const auto &boundaries = executor.plans.at(id).boundaries;
    return std::any_of(boundaries.begin(), boundaries.end(),
                       [](const DraftBoundaryPlan &boundary) {
                         return boundary.boundary == kPrefillCheckpointTokens;
                       });
  };
  std::vector<uint32_t> prompt(3009);
  std::iota(prompt.begin(), prompt.end(), 1);
  EngineRequest first = request(1, prompt);
  // Its replay point lands at 2976, before the generation prompt.
  first.generationPromptTokens = 7;
  engine.submit(std::move(first));
  h.runUntilIdle();
  const uint32_t reservations = executor.reservations;
  prompt.resize(3002);
  prompt.resize(4201, 500);
  engine.submit(request(2, prompt));
  h.runUntilIdle();
  require(events.starts.back() == 2976 &&
              !checkpointPlanned(2) && engine.snapshot().checkpointPublications == 0 &&
              executor.reservations == reservations + 1,
          "a follow-up checkpointed within a chunk of its resume point or replay boundary");

  std::vector<uint32_t> resumed(4065);
  std::iota(resumed.begin(), resumed.end(), 10'000);
  engine.submit(request(3, resumed));
  h.runUntilIdle();
  resumed.resize(8193, 600);
  engine.submit(request(4, resumed));
  h.runUntilIdle();
  require(events.starts.back() == 4064 &&
              !checkpointPlanned(4) && engine.snapshot().checkpointPublications == 0,
          "a request checkpointed within a chunk of the state it resumed from");
}

// A third request waits for the second's 960-token state. The joiner reserved 30 full blocks but starts after the cut
// with 40 tokens, so its second block needs a clean tail.
void testReplannedPrefillClearsItsNewTail() {
  test::EngineHarness h({.pages = 512, .timing = &test::kDense27B, .window = CacheWindowPolicy{64, 10}});
  std::ranges::fill(h.storage.content, 0xffff);
  h.engine.submit(h.request(1, std::vector<uint32_t>(65, 1)));
  h.engine.submit(h.request(2, std::vector<uint32_t>(1000, 2)));
  std::vector<uint32_t> waiting(1030, 3);
  std::fill_n(waiting.begin(), 960, 2);
  h.engine.submit(h.request(3, std::move(waiting)));
  require(h.tick() && h.engine.snapshot().captureCuts == 1 && h.commands().size() == 1 &&
              h.commands().front().lanes == std::vector<uint64_t>{1, 2} &&
              h.commands().front().rows == std::vector<uint32_t>{65, 40},
          "the waiting request did not shorten the joiner's first command");
  const auto table = h.cache.pageTable(2);
  const auto check = [&](std::span<const uint32_t> pages) {
    require(pages.size() == 30 && h.storage.content.at(pages[0]) == 0xffff &&
                h.storage.content.at(pages[1]) == 0 && h.storage.content.at(pages[2]) == 0xffff,
            "a shortened prefill left a dirty tail or cleared a whole block");
  };
  check(table.pages);
  for (const auto &window : table.windows) check(window);
  require(table.windows.size() == 10 && h.storage.cleared.size() == 22,
          "the two tails were not each cleared exactly once");
  h.runUntilIdle();
  require(h.events.failedCount == 0 && !h.events.starts.empty() && h.events.starts.back() == 960,
          "the waiting request lost its shared prefix");
}

} // namespace

std::span<const test::TestCase> checkpointsTests() {
  static constexpr test::TestCase kTests[] = {
      {"testReplannedPrefillClearsItsNewTail", testReplannedPrefillClearsItsNewTail},
      {"testPromptGrowthKeepsProgressWithoutTakingAWaitingPrefix",
       testPromptGrowthKeepsProgressWithoutTakingAWaitingPrefix},
      {"testRecoveryCostUsesOnlyUncoveredPages",
       testRecoveryCostUsesOnlyUncoveredPages},
      {"testAReplayPointWaitingForALandingTakesTheCheckpoint",
       testAReplayPointWaitingForALandingTakesTheCheckpoint},
      {"testIdleReplyYieldsToTheNextRequestAndToReclaim", testIdleReplyYieldsToTheNextRequestAndToReclaim},
      {"testSmallHostWarningKeepsPromptAndReplyInRam", testSmallHostWarningKeepsPromptAndReplyInRam},
      {"testBorrowedReplyHandoff", testBorrowedReplyHandoff},
      {"testFirstReplyPageLeavesRoomForPromptEdits", testFirstReplyPageLeavesRoomForPromptEdits},
      {"testAReplyWhoseCallChangesResumesBeforeIt", testAReplyWhoseCallChangesResumesBeforeIt},
      {"testTheStateBeforeACallCostsNoOther", testTheStateBeforeACallCostsNoOther},
      {"testTheHostTakesTheStateBeforeACallFirst", testTheHostTakesTheStateBeforeACallFirst},
      {"testAReplayPointTakesTheStateBeforeACallFirst", testAReplayPointTakesTheStateBeforeACallFirst},
      {"testTheNextTurnDropsAStateBeforeACallOnTheDisk", testTheNextTurnDropsAStateBeforeACallOnTheDisk},
      {"testReplyCaptureUnderPressure", testReplyCaptureUnderPressure},
      {"testConcurrentProgressRetainsAtMostOnePointPerLane", testConcurrentProgressRetainsAtMostOnePointPerLane},
      {"testSharedCheckpointSurvivesPeerRollingReplacement", testSharedCheckpointSurvivesPeerRollingReplacement},
      {"testRepeatedRetriesRollTheRestoredCheckpoint", testRepeatedRetriesRollTheRestoredCheckpoint},
      {"testRetryCancelledBeforeNextCheckpointKeepsItsSource", testRetryCancelledBeforeNextCheckpointKeepsItsSource},
      {"testRestoredCheckpointAtReplayEndBecomesOrdinary", testRestoredCheckpointAtReplayEndBecomesOrdinary},
      {"testRetryRetiresCheckpointAtDeeperJunction", testRetryRetiresCheckpointAtDeeperJunction},
      {"testPinnedCheckpointSkipsReplacementButNotOrdinaryState",
       testPinnedCheckpointSkipsReplacementButNotOrdinaryState},
      {"testPinnedPredecessorTakesNoRoomFromOtherStates", testPinnedPredecessorTakesNoRoomFromOtherStates},
      {"testPinnedPredecessorReleasedDuringTheCommand", testPinnedPredecessorReleasedDuringTheCommand},
      {"testFailedReplacementContinuesWithoutRecoveryPoint", testFailedReplacementContinuesWithoutRecoveryPoint},
      {"testRollingHandleCannotRetirePromotedState", testRollingHandleCannotRetirePromotedState},
      {"testCheckpointRetiresOnceItsSuccessorIsPublished", testCheckpointRetiresOnceItsSuccessorIsPublished},
      {"testInterruptedCommandKeepsTheLanesCheckpoint", testInterruptedCommandKeepsTheLanesCheckpoint},
      {"testRefusedStateTakesTheCheckpointAfterItsCommand", testRefusedStateTakesTheCheckpointAfterItsCommand},
      {"testACheckpointBeingWrittenStaysWithItsLane", testACheckpointBeingWrittenStaysWithItsLane},
      {"testJunctionRetiresEarlierProgressPoint", testJunctionRetiresEarlierProgressPoint},
      {"testSecondConversationResumesFromTheLastCheckpoint", testSecondConversationResumesFromTheLastCheckpoint},
      {"testShortSharedPrefixFindsAndKeepsNoCheckpoint", testShortSharedPrefixFindsAndKeepsNoCheckpoint},
      {"testKeptCheckpointGoesFirstUnderPressure", testKeptCheckpointGoesFirstUnderPressure},
      {"testSharedCheckpointSurvivesPeerReplayPoint", testSharedCheckpointSurvivesPeerReplayPoint},
      {"testReplayPointWithoutRoomTakesItsOwnCheckpoint", testReplayPointWithoutRoomTakesItsOwnCheckpoint},
      {"testStatePastTheReplayPointKeepsTheCheckpoint", testStatePastTheReplayPointKeepsTheCheckpoint},
      {"testReplayPointWithoutRoomTakesTheCheckpointItsCommandCaptures",
       testReplayPointWithoutRoomTakesTheCheckpointItsCommandCaptures},
      {"testShortSuffixContinuesCheckpointDraftState", testShortSuffixContinuesCheckpointDraftState},
      {"testDefaultCheckpointRestoresLatestCommittedPrefix", testDefaultCheckpointRestoresLatestCommittedPrefix},
      {"testCheckpointsSkipNearResumeAndReplayBoundaries", testCheckpointsSkipNearResumeAndReplayBoundaries},
  };
  return kTests;
}
