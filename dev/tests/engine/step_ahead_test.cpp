// The decode cycle a cycle foresees (model::StepAhead). A cycle of one row of
// one lane whose commands hang on nothing else foresees the next one, one
// position on, with a token less left, whatever its token; one whose request
// may end with it, by its limit, foresees none. What the engine then plans is
// that cycle only while no command went since, and as long as every part of it
// is as foreseen: its request, its state lane, its position, its rows and
// their floor, the tokens left, no draft, mask, budget, spilled page or
// captured state, and above all its token, the one the cycle before selected
// on the GPU. So each way a reply ends or turns, played on a model of the
// engine's own order of cycles, a stop token, the limit, a cancelled request,
// a selection that is no token, a suspension, a lookup chain, a second lane
// and a prefill between, takes up no opening that is not its own, and a reply
// that goes on takes up every one.
#include "TestChecks.hpp"
#include "model/StepAhead.hpp"

#include <cstdint>
#include <functional>
#include <iostream>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>

using splash::model::PlannedCycle;
using splash::model::StepAhead;
using splash::test::require;

namespace {

constexpr uint32_t kStop = 1;

PlannedCycle cycleAt(uint64_t position, uint32_t anchor, uint32_t remaining) {
  return {.lanes = 1,
          .request = 7,
          .stateLane = 0,
          .position = position,
          .anchor = anchor,
          .selects = position + 1,
          .step = {.lanes = 1, .rows = 1, .laneCap = 8},
          .floor = 0.25F,
          .remaining = remaining,
          .plain = true};
}

void testForesight() {
  const PlannedCycle now = cycleAt(100, 42, 10);
  const std::optional<PlannedCycle> next = StepAhead::foresee(now);
  require(next && next->position == 101 && next->selects == 102 && next->remaining == 9 && next->request == 7 &&
              !next->anchor && next->step.rows == 1 && next->step.laneCap == 8 && next->floor == 0.25F &&
              next->single(),
          "a single row foresees the next position, whose token has the noise after its own, with a token less left");
  // With two tokens left the cycle emits its anchor and its selection, the
  // last (Runtime's emitTerminalAnchor), and no cycle follows.
  require(StepAhead::foresee(cycleAt(100, 42, 3)).has_value(), "three tokens left are two cycles");
  require(!StepAhead::foresee(cycleAt(100, 42, 2)) && !StepAhead::foresee(cycleAt(100, 42, 1)),
          "a cycle that ends its output foresees none");
  const auto foreseesNone = [&](const std::string &what, const std::function<void(PlannedCycle &)> &change) {
    PlannedCycle other = now;
    change(other);
    require(!StepAhead::foresee(other), "a cycle foresees none with " + what);
  };
  foreseesNone("two rows", [](PlannedCycle &c) { c.step.rows = 2; });
  foreseesNone("two lanes", [](PlannedCycle &c) { c.lanes = 2, c.step.lanes = 2, c.step.rows = 2; });
  foreseesNone("what else its commands hang on", [](PlannedCycle &c) { c.plain = false; });
}

void testRecognition() {
  const PlannedCycle now = cycleAt(100, 42, 10);
  const StepAhead ahead{55, *StepAhead::foresee(now)};
  PlannedCycle next = cycleAt(101, 77, 9);
  require(ahead.is(next, 55, 77), "the next cycle on the selected token is the one foreseen");
  require(!ahead.is(next, 56, 77), "another command went since");
  require(!ahead.is(next, 0, 77), "no tail is in flight");
  require(!StepAhead{}.is(next, 0, 77), "nothing was foreseen and no tail is in flight");
  require(!ahead.is(next, 55, 78), "the opening read another token");
  const auto differs = [&](const std::string &what, const std::function<void(PlannedCycle &)> &change) {
    PlannedCycle other = next;
    change(other);
    require(!ahead.is(other, 55, other.anchor), "a cycle is another one with " + what);
  };
  differs("another request", [](PlannedCycle &c) { c.request = 8; });
  differs("another state lane", [](PlannedCycle &c) { c.stateLane = 1; });
  differs("another position", [](PlannedCycle &c) { c.position = 100; });
  differs("another token's noise", [](PlannedCycle &c) { c.selects = 101; });
  differs("a draft's rows", [](PlannedCycle &c) { c.step.rows = 2; });
  differs("another cap", [](PlannedCycle &c) { c.step.laneCap = 4; });
  differs("another floor", [](PlannedCycle &c) { c.floor = 0.5F; });
  differs("another output limit", [](PlannedCycle &c) { c.remaining = 8; });
  differs("a second lane", [](PlannedCycle &c) { c.lanes = 2, c.step.lanes = 2, c.step.rows = 2; });
  differs("a mask, a budget, a chain, a spilled page or a capture", [](PlannedCycle &c) { c.plain = false; });
}

// A model of the backend and the engine: a tail follows the submission it was
// committed behind until the next command continues or settles it, and a cycle
// is planned from what the host read.
struct Backend {
  uint64_t submissions = 0, tail = 0; // the submission the tail in flight follows
  uint32_t selected = 0;              // the token the last cycle left on the GPU
  uint32_t opened = 0, wasted = 0;

  void other() { submissions++, settle(); } // a command that continues nothing
  void settle() {
    if (tail) ++wasted;
    tail = 0;
  }
};

struct Reply {
  uint32_t limit = 20;
  uint32_t stopAt = 0;      // the selection that is the stop token
  uint32_t invalidAt = 0;   // the selection that is no token
  uint32_t cancelAfter = 0; // cycles
  uint32_t suspendAt = 0;   // the cycle before which its lane goes and comes back
  uint32_t draftAt = 0;     // the cycle that verifies a chain of one token
  uint32_t shortAt = 0;     // the cycle whose pages do not reach the next one's rows
};

struct Played {
  uint32_t cycles = 0, continued = 0, foreseen = 0;
};

// Plays a reply as Runtime::decodeAsync and the engine do, and checks that
// every opening a cycle takes up was run on that cycle's own token, position
// and request.
Played play(Backend &backend, std::optional<StepAhead> &ahead, uint64_t request, const Reply &reply,
            std::mt19937 &random) {
  Played played;
  // What the opening in flight really read, its request, position and token, and the position by whose noise the rest
  // kept for it draws.
  struct Opening {
    uint64_t request = 0, position = 0, selects = 0;
  };
  static Opening opening;
  backend.other(); // its prefill
  uint64_t position = 64;
  uint32_t generated = 0, selection = 0, anchor = 100 + static_cast<uint32_t>(random() % 1000);
  while (true) {
    if (reply.suspendAt && played.cycles == reply.suspendAt) {
      ahead.reset();
      backend.settle(); // releaseLane
      backend.other();  // the prefill that computes its history again
    }
    const uint32_t remaining = reply.limit - generated;
    require(remaining >= 2 && anchor != kStop, "the engine decodes no reply that ended");
    const bool drafts = reply.draftAt && played.cycles == reply.draftAt;
    PlannedCycle cycle = cycleAt(position, anchor, remaining);
    cycle.request = request;
    if (drafts) cycle.step.rows = 2, cycle.plain = false;
    const std::optional<StepAhead> before = std::exchange(ahead, std::nullopt);
    if (before && before->is(cycle, backend.tail, backend.selected)) {
      require(opening.request == request && opening.position == position && backend.selected == anchor,
              "a cycle took up an opening that ran on another one's inputs");
      require(opening.selects == position + 1, "a cycle that was encoded ahead drew by another token's noise");
      backend.tail = 0;
      ++backend.opened, ++played.continued;
    } else {
      backend.settle();
    }
    ++backend.submissions, ++played.cycles;
    const uint32_t rows = drafts ? 2 : 1;
    // Its selection, on the GPU, which its tail's opening then reads.
    selection += rows;
    const bool stops = reply.stopAt && selection >= reply.stopAt;
    const bool invalid = reply.invalidAt && selection >= reply.invalidAt;
    backend.selected = stops ? kStop : invalid ? UINT32_MAX : 100 + static_cast<uint32_t>(random() % 1000);
    if (const auto next = StepAhead::foresee(cycle); next && !(reply.shortAt && played.cycles == reply.shortAt)) {
      backend.tail = backend.submissions, opening = {request, next->position, next->selects};
      ahead = StepAhead{backend.tail, *next};
      ++played.foreseen;
    }
    // The host takes the results.
    if (invalid) break;
    generated += rows, position += rows, anchor = backend.selected;
    if (stops || generated + 1 >= reply.limit || (reply.cancelAfter && played.cycles == reply.cancelAfter)) break;
  }
  ahead.reset();
  backend.settle(); // releaseLane, as the request ends
  require(!backend.tail, "no opening outlives its request");
  return played;
}

void testEndings() {
  std::mt19937 random(3);
  Backend backend;
  std::optional<StepAhead> ahead;
  uint64_t request = 1;
  // How many cycles a reply takes and how many of them continue the one
  // before: all but the first of a reply that goes on, and one less for each
  // turn it takes.
  const auto check = [&](const std::string &what, const Reply &reply, uint32_t cycles, uint32_t continued,
                         uint32_t wasted) {
    const uint32_t before = backend.wasted;
    const Played played = play(backend, ahead, request++, reply, random);
    require(played.cycles == cycles && played.continued == continued && backend.wasted - before == wasted,
            what + ": " + std::to_string(played.cycles) + " cycles, " + std::to_string(played.continued) +
                " continued, " + std::to_string(backend.wasted - before) + " openings for nothing");
  };
  check("a reply to its limit", {.limit = 20}, 19, 18, 0);
  check("a reply of two tokens", {.limit = 2}, 1, 0, 0);
  check("a reply of three tokens", {.limit = 3}, 2, 1, 0);
  check("a stop token", {.limit = 20, .stopAt = 5}, 5, 4, 1);
  check("a stop token at once", {.limit = 20, .stopAt = 1}, 1, 0, 1);
  check("a stop token as the last but one", {.limit = 20, .stopAt = 18}, 18, 17, 1);
  check("a stop token as the last", {.limit = 20, .stopAt = 19}, 19, 18, 0);
  check("a selection that is no token", {.limit = 20, .invalidAt = 6}, 6, 5, 1);
  check("a cancelled request", {.limit = 20, .cancelAfter = 7}, 7, 6, 1);
  check("a request cancelled at once", {.limit = 20, .cancelAfter = 1}, 1, 0, 1);
  check("a suspension", {.limit = 20, .suspendAt = 4}, 19, 17, 1);
  // The cycle of the chain runs whole, and foresees none.
  check("a lookup chain", {.limit = 20, .draftAt = 4}, 18, 15, 1);
  // The pages the next cycle's rows reach come with it: it runs whole.
  check("pages that end", {.limit = 20, .shortAt = 6}, 19, 17, 0);
  // Any mix of them.
  for (uint32_t round = 0; round < 4000; ++round) {
    const auto one = [&](uint32_t n) { return random() % n == 0; };
    const auto pick = [&](uint32_t from, uint32_t count) { return from + static_cast<uint32_t>(random() % count); };
    Reply reply;
    reply.limit = pick(2, 40);
    if (one(3)) reply.stopAt = pick(1, 40);
    if (one(5)) reply.invalidAt = pick(1, 40);
    if (one(3)) reply.cancelAfter = pick(1, 40);
    if (one(3)) reply.suspendAt = pick(1, 40);
    if (one(3)) reply.draftAt = pick(1, 40);
    if (one(3)) reply.shortAt = pick(1, 40);
    if (reply.draftAt && reply.limit < reply.draftAt + 4) reply.draftAt = 0;
    const Played played = play(backend, ahead, request++, reply, random);
    require(played.continued <= played.foreseen && played.cycles >= 1, "a reply took up more openings than it foresaw");
  }
  // A command between two cycles, such as another request's prefill, waits
  // for the opening, and the next cycle does not take it for its own.
  const PlannedCycle now = cycleAt(100, 42, 10);
  backend.tail = ++backend.submissions, backend.selected = 77;
  const StepAhead before{backend.tail, *StepAhead::foresee(now)};
  backend.other();
  require(!before.is(cycleAt(101, 77, 9), backend.tail, backend.selected),
      "a prefill between two cycles left the opening to the second");
}

} // namespace

int main() try {
  testForesight();
  testRecognition();
  testEndings();
  std::cout << "step ahead: ok\n";
  return 0;
} catch (const std::exception &error) {
  std::cerr << "step ahead: " << error.what() << "\n";
  return 1;
}
