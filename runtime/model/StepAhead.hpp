#pragma once

// The decode cycle a cycle foresees (Runtime::decodeAsync): one row of the same lane, whose token the cycle before it
// selects on the GPU. The GPU runs its opening layers (QwenTarget::openVerifyAhead) as the tail of that cycle's
// command, on the token and the state that cycle leaves, and the backend keeps the rest of its command encoded
// (MetalBackend::submitKeptAsync), while the host takes the cycle's results. What decides is here, apart from the
// runtime: which cycle a cycle foresees, and whether the one the engine then plans is it.
//
// The opening writes the step's scratch alone, and nothing of the rest runs before the host has seen the token and
// planned that very cycle. So where the output ends first (a stop token, its limit, a cancelled request, a token of no
// finite logit), or the next cycle is another one (a lookup chain's, another request's, the same request's after a
// suspension), the opening ran for nothing and is waited for, and the next cycle runs whole, as without it.

#include "ops/LaneRows.hpp"

#include <cstdint>
#include <optional>

namespace splash::model {

// A decode cycle as the runtime plans it, as far as its commands depend on it: its lanes and, of its first, the
// request, its state lane, its position, its token there and the one it selects; its rows and their floor.
struct PlannedCycle final {
  uint32_t lanes = 0;
  uint64_t request = 0;
  uint32_t stateLane = 0;
  uint64_t position = 0;
  uint32_t anchor = 0;
  // The position in the request's text of the token its first row selects, by which its noise is drawn
  // (ops::samplingNoise).
  uint64_t selects = 0;
  ops::StepRows step{};
  float floor = 0.0F;
  // The tokens its request may still select, its anchor's output among them.
  uint32_t remaining = 0;
  // Whether its commands depend on nothing else that a cycle changes: not on a grammar's masks, a thinking budget, a
  // host chain, spilled K/V or a state it captures.
  bool plain = false;

  // One row of one lane, which retains its anchor and selects one token.
  [[nodiscard]] bool single() const noexcept { return lanes == 1 && step.lanes == 1 && step.rows == 1 && plain; }
};

struct StepAhead final {
  // The submission its opening follows (MetalBackend::tailFollows).
  uint64_t follows = 0;
  // The cycle, but for its anchor, which the cycle before it selects.
  PlannedCycle next;

  // The cycle `cycle` foresees: none unless it is a single row whose request has output left for another cycle. The
  // cycle emits its anchor, and the token it selects where that is the last (Runtime's emitTerminalAnchor), so the next
  // one runs with at least two tokens left.
  [[nodiscard]] static std::optional<PlannedCycle> foresee(const PlannedCycle &cycle) noexcept {
    if (!cycle.single() || cycle.remaining < 3) return std::nullopt;
    PlannedCycle next = cycle;
    ++next.position;
    ++next.selects;
    --next.remaining;
    next.anchor = 0;
    return next;
  }

  // Whether `cycle` is the one foreseen: no command went since the one its opening follows (`tailFollows`), and its
  // anchor is `selected`, the token that opening read.
  [[nodiscard]] bool is(const PlannedCycle &cycle, uint64_t tailFollows, uint32_t selected) const noexcept {
    return follows && tailFollows == follows && cycle.single() && cycle.request == next.request &&
           cycle.stateLane == next.stateLane && cycle.position == next.position && cycle.anchor == selected &&
           cycle.selects == next.selects && cycle.step.laneCap == next.step.laneCap && cycle.floor == next.floor &&
           cycle.remaining == next.remaining;
  }
};

} // namespace splash::model
