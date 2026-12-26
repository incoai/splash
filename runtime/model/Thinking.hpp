#pragma once

// A request's thinking under its thinking budget (ModelRequest::thinkingBudget).
#include "metal/abi/Sampling.h"
#include "model/Model.hpp"
#include "ops/Sampling.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace splash::model {

// Counts the end's and the opening's tokens the output selected so far.
struct Thinking final {
  ThinkingBudget budget;
  uint32_t endSelected = 0;
  bool open = true;
  uint32_t startSelected = 0;
};

[[nodiscard]] inline bool tokensEndWith(std::span<const uint32_t> read, std::optional<uint32_t> pending,
                                        std::span<const uint32_t> selected,
                                        std::span<const uint32_t> tail) noexcept {
  size_t left = tail.size();
  const auto endsWith = [&](std::span<const uint32_t> part) {
    const size_t shared = std::min(left, part.size());
    left -= shared;
    return std::equal(part.end() - static_cast<std::ptrdiff_t>(shared), part.end(),
                      tail.begin() + static_cast<std::ptrdiff_t>(left));
  };
  return endsWith(selected) && (!pending || endsWith({&*pending, 1})) && endsWith(read) && !left;
}

// A prompt that ends with the opening (a header: all of it) opened the block its output starts in.
[[nodiscard]] inline std::optional<Thinking> startThinking(const ThinkingBudget *budget, uint32_t flags,
                                                           std::span<const uint32_t> prompt) {
  if (!budget)
    return std::nullopt;
  const std::vector<uint32_t> &start = budget->start;
  const bool header = (flags & RequestThinkingHeader) != 0;
  return Thinking{*budget, 0,
                  start.empty() || (header ? tokensEndWith(prompt, std::nullopt, {}, start)
                                           : prompt.back() == start.back())};
}

// A grammar admits the end of thinking only where the thinking text may end, such as between whole
// characters; until then the request thinks past its budget.
[[nodiscard]] inline bool thinkingEndWaits(const Thinking &thinking, ConstraintMode constraint) noexcept {
  return constraint == ConstraintMode::TokenMask && !thinking.endSelected;
}

// Commits a step's selected tokens, in order; `read` and `pending` came before them. A block that
// closes leaves its unspent thinking tokens to the next.
inline void commitThinking(std::optional<Thinking> &thinking, uint32_t flags, ConstraintMode constraint,
                           std::span<const uint32_t> read, std::optional<uint32_t> pending,
                           std::span<const uint32_t> selected) {
  const bool returns = (flags & RequestThinkingReturns) != 0;
  const bool header = (flags & RequestThinkingHeader) != 0;
  for (size_t at = 0; at < selected.size() && thinking; ++at) {
    const uint32_t token = selected[at];
    ThinkingBudget &budget = thinking->budget;
    if (!thinking->open && returns) {
      thinking->open = header ? tokensEndWith(read, pending, selected.first(at + 1), budget.start)
                              : token == budget.start.back();
    } else if (!thinking->open && token == budget.start[thinking->startSelected]) {
      thinking->open = ++thinking->startSelected == budget.start.size();
    } else if (!thinking->open) {
      thinking.reset();
    } else if (token == budget.end.back() || token == budget.alsoEnds) {
      if (returns) {
        thinking->open = false;
        thinking->endSelected = 0;
      } else {
        thinking.reset();
      }
    } else if (budget.tokens) {
      --budget.tokens;
    } else if (token == budget.end[thinking->endSelected]) {
      ++thinking->endSelected;
    } else if (!thinkingEndWaits(*thinking, constraint)) {
      throw std::logic_error("thinking went past its budget");
    }
  }
}

// Sets `policy`'s thinking cutoff and excluded token: with n thinking tokens left, row n of the
// selection starts the budget's end.
inline void thinkingPolicy(ops::SamplingPolicy &policy, const std::optional<Thinking> &thinking, uint32_t flags,
                           ConstraintMode constraint, std::span<const uint32_t> read,
                           std::optional<uint32_t> pending) noexcept {
  if (!thinking)
    return;
  const ThinkingBudget &budget = thinking->budget;
  if (thinking->open) {
    policy.thinkingCutoff = ops::ThinkingCutoff{budget.tokens, std::span(budget.end).subspan(thinking->endSelected),
                                                budget.alsoEnds, thinkingEndWaits(*thinking, constraint)};
  } else if (!budget.tokens && !(flags & RequestThinkingHeader)) {
    policy.excludedToken = budget.start.back();
  } else if (!budget.tokens) {
    const size_t recipient = budget.start.size() - 2;
    policy.excludedToken = budget.start[recipient];
    policy.excludedAfter = std::span(budget.start).first(recipient);
    for (size_t length = 0; length <= recipient; ++length)
      if (tokensEndWith(read, pending, {}, policy.excludedAfter.first(length)))
        policy.excludedAfterRead |= 1U << length;
  }
}

// A strictly thinking request selects no stop token while it thinks. Acceptance stops at the tokens
// of thinkingEnds, also where the model opens its thinking itself.
[[nodiscard]] inline bool thinksStrictly(const std::optional<Thinking> &thinking, uint32_t flags) noexcept {
  return (flags & RequestStrictThinking) != 0 && thinking && thinking->open;
}
[[nodiscard]] inline ops::ThinkingEnds thinkingEnds(const std::optional<Thinking> &thinking, uint32_t flags) noexcept {
  if (!thinking || (thinking->budget.start.empty() && !thinksStrictly(thinking, flags)))
    return {};
  const ThinkingBudget &budget = thinking->budget;
  if (!thinking->open)
    return {budget.start.back(), SPLASH_NO_TOKEN};
  return {budget.end.back(), budget.alsoEnds};
}

} // namespace splash::model
