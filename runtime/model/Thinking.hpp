#pragma once

// A request's thinking under its thinking budget (ModelRequest::thinkingBudget):
// where it stands after each token the request selects, and what that budget
// does to the request's next selection and to its acceptance. Runtime keeps
// one a request (Runtime.cpp Request::thinking).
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

// While the request thinks under a budget, that budget with the thinking
// tokens it may still select and, once they ran out, the tokens of its end it
// selected; none once thinking ended. A budget whose model opens its thinking
// itself (ThinkingBudget::start) is open from a block's opening to its close,
// and while it waits for the block its output begins with, holds the
// opening's tokens the output selected; one whose model opens its thinking
// again after text (RequestThinkingReturns) stays for the whole output.
struct Thinking final {
  ThinkingBudget budget;
  uint32_t endSelected = 0;
  bool open = true;
  uint32_t startSelected = 0;
};

// Whether a request's tokens, its prompt's then its output's, end with
// `tail`: those it has read, then its pending anchor where it has one, then
// the selections of a step up to the one at hand.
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

// The thinking a request starts with, none without a budget. A prompt that
// ends with the opening opened the block its output starts in: with its last
// token, or where the opening is a header (RequestThinkingHeader), with all
// of it.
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

// A constrained request's grammar admits the end of its thinking only where
// the thinking text may end, such as between whole characters. Until the end
// starts, it waits for a row whose mask admits its first token, and the
// request thinks past its budget meanwhile: a few tokens, such as the rest of
// a character the budget's last token began. The end's other tokens are
// text, which the grammar admits after its first.
[[nodiscard]] inline bool thinkingEndWaits(const Thinking &thinking, ConstraintMode constraint) noexcept {
  return constraint == ConstraintMode::TokenMask && !thinking.endSelected;
}

// Commits a step's selected tokens, in order, to the request's thinking: the
// tokens `read` and `pending` came before them. Each token counts against the
// thinking budget until one ends thinking, and once the budget ran out, it is
// the end's next token, or while the end waits (thinkingEndWaits), a
// thinking token past the budget; the cutoff (thinkingPolicy) never lets
// thinking run past it otherwise. A budget whose model opens its thinking
// itself counts the tokens inside its block alone: it opens where the output
// begins with the opening and ends with the block, and an output that begins
// otherwise does not think under it. Where the model opens its thinking again
// after text, a block opens wherever the output selects the opening's last
// token, or where the opening is a header (RequestThinkingHeader), wherever
// the request's tokens come to end with all of it, which the prompt may have
// begun; it closes where thinking ends, either the last token of its
// selections (thinkingEnds), and leaves the thinking tokens it did not spend
// to the next.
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

// A selection's rows select the request's next tokens in order, so with n
// thinking tokens left, its row n starts the budget's end, and once none are
// left, its row 0 goes on with the end's tokens not yet selected; an end that
// waits (thinkingEndWaits) starts at the first of those rows whose mask admits
// it. Outside a block of a model that opens its thinking itself, nothing is
// cut, and once no thinking token is left, no row selects the opening's last
// token; where the opening is a header (RequestThinkingHeader), no row whose
// context, the request's tokens `read` and `pending` and then its path's,
// ends with the header up to its recipient, the token before its last, selects
// that recipient, so that the model writes to another. Sets `policy`'s
// thinking cutoff and excluded token.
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

// A strictly thinking request selects no stop token while its thinking is
// open (RequestStrictThinking), and its acceptance retains no row past a
// token that ends it (thinkingEnds). So does a request whose model opens its
// thinking itself, which retains none past the opening's last token either,
// so that each of its cycles starts in or out of a block, as its cutoff and
// its excluded token (thinkingPolicy) read it.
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
