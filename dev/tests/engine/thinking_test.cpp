// A request's thinking under its budget (model::Thinking and its rules). With
// no RequestThinkingHeader, every state and every rule's answer after each
// token is as before the flag (Runtime.cpp's rules then, copied below): for
// Flint's shape (an opening of one token, its thinking not returning),
// Inkling 2's (two tokens, RequestThinkingReturns) and one of one token that
// returns, with a strict or a lax request, constrained or not, budgets of 0 to
// 2 thinking tokens, ends of one and two tokens, a close that alsoEnds or
// another token that does, after every prompt of two of the opening's tokens
// and another, along every output of up to five tokens the release's rules
// admit, committed a token a step and in one step. With the flag, the opening
// is a header: a block opens where the request's tokens, prompt and output
// read as one, come to end with the whole header, however a step's
// selections split them, and once no thinking token is left, only rows whose
// context ends with the header's tokens before its recipient exclude that
// recipient; on hand-made streams, on every request's tokens and draft path
// of a few tokens, and on every output of up to five tokens against a spec
// that reads the tokens from their start.
#include "TestChecks.hpp"
#include "engine/Protocol.hpp"
#include "metal/abi/Sampling.h"
#include "model/Model.hpp"
#include "model/Thinking.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

// A spent header budget's rows exclude its recipient after the header's
// tokens before it, the start less its recipient and close: the most the
// protocol takes (kMaximumThinkingStartTokens) must fit the sampling kernel's
// context (SPLASH_EXCLUSION_CONTEXT_TOKENS, ops::SamplingPolicy::excludedAfter).
static_assert(splash::protocol::kMaximumThinkingStartTokens - 2 <= SPLASH_EXCLUSION_CONTEXT_TOKENS);

namespace {

using splash::ConstraintMode;
using splash::RequestStrictThinking;
using splash::RequestThinkingHeader;
using splash::RequestThinkingReturns;
using splash::ThinkingBudget;
using splash::model::Thinking;
using splash::ops::SamplingPolicy;
using splash::ops::ThinkingCutoff;
using splash::ops::ThinkingEnds;
using splash::test::require;

// The rules before the flag, as Runtime.cpp held them.
namespace release {

struct Request final {
  ConstraintMode constraint = ConstraintMode::None;
  uint32_t flags = 0;
  struct Thinking final {
    ThinkingBudget budget;
    uint32_t endSelected = 0;
    bool open = true;
    uint32_t startSelected = 0;
  };
  std::optional<Thinking> thinking;
};

void begin(Request &entry, const ThinkingBudget *thinkingBudget, std::span<const uint32_t> prompt) {
  if (thinkingBudget) {
    const std::vector<uint32_t> &start = thinkingBudget->start;
    entry.thinking = Request::Thinking{*thinkingBudget, 0, start.empty() || prompt.back() == start.back()};
  }
}

bool thinkingEndWaits(const Request &entry) noexcept {
  return entry.constraint == ConstraintMode::TokenMask && !entry.thinking->endSelected;
}

bool thinksStrictly(const Request &entry) noexcept {
  return (entry.flags & RequestStrictThinking) != 0 && entry.thinking && entry.thinking->open;
}

// samplingPolicy's thinking cutoff and excluded token.
std::pair<std::optional<ThinkingCutoff>, uint32_t> samplingPolicy(const Request &entry) noexcept {
  std::optional<ThinkingCutoff> cutoff;
  uint32_t excludedToken = SPLASH_NO_TOKEN;
  if (entry.thinking) {
    const ThinkingBudget &budget = entry.thinking->budget;
    if (entry.thinking->open)
      cutoff = ThinkingCutoff{budget.tokens, std::span(budget.end).subspan(entry.thinking->endSelected),
                              budget.alsoEnds, thinkingEndWaits(entry)};
    else if (!budget.tokens)
      excludedToken = budget.start.back();
  }
  return {cutoff, excludedToken};
}

ThinkingEnds thinkingEnds(const Request &entry) noexcept {
  if (!entry.thinking || (entry.thinking->budget.start.empty() && !thinksStrictly(entry)))
    return {};
  const ThinkingBudget &budget = entry.thinking->budget;
  if (!entry.thinking->open)
    return {budget.start.back(), SPLASH_NO_TOKEN};
  return {budget.end.back(), budget.alsoEnds};
}

// commitSelected's thinking.
void commitSelected(Request &entry, std::span<const uint32_t> tokens) {
  for (const uint32_t token : tokens) {
    if (!entry.thinking)
      break;
    Request::Thinking &thinking = *entry.thinking;
    ThinkingBudget &budget = thinking.budget;
    const bool returns = (entry.flags & RequestThinkingReturns) != 0;
    if (!thinking.open && returns) {
      thinking.open = token == budget.start.back();
    } else if (!thinking.open && token == budget.start[thinking.startSelected]) {
      thinking.open = ++thinking.startSelected == budget.start.size();
    } else if (!thinking.open) {
      entry.thinking.reset();
    } else if (token == budget.end.back() || token == budget.alsoEnds) {
      if (returns) {
        thinking.open = false;
        thinking.endSelected = 0;
      } else {
        entry.thinking.reset();
      }
    } else if (budget.tokens) {
      --budget.tokens;
    } else if (token == budget.end[thinking.endSelected]) {
      ++thinking.endSelected;
    } else if (!thinkingEndWaits(entry)) {
      throw std::logic_error("thinking went past its budget");
    }
  }
}

} // namespace release

// The tokens of the streams: an opening's first and last, a close, a token
// that also ends thinking, the first of a two-token end, and another.
constexpr uint32_t kOpen = 1, kKind = 2, kClose = 3, kAlso = 4, kEndFirst = 5, kOther = 6;
constexpr std::array<uint32_t, 6> kAlphabet{kOpen, kKind, kClose, kAlso, kEndFirst, kOther};

// A request's thinking and the tokens it read, as the runtime holds them.
struct Request final {
  uint32_t flags = 0;
  ConstraintMode constraint = ConstraintMode::None;
  std::optional<Thinking> thinking;
  std::vector<uint32_t> read;
  std::optional<uint32_t> pending;

  // Commits a step's selections, as Runtime::commitSelected does.
  void commit(std::span<const uint32_t> selected) {
    splash::model::commitThinking(thinking, flags, constraint, read, pending, selected);
    if (pending)
      read.push_back(*pending);
    read.insert(read.end(), selected.begin(), selected.end() - 1);
    pending = selected.back();
  }
  [[nodiscard]] SamplingPolicy policy() const {
    SamplingPolicy policy;
    splash::model::thinkingPolicy(policy, thinking, flags, constraint, read, pending);
    return policy;
  }
};

bool sameCutoff(const std::optional<ThinkingCutoff> &left, const std::optional<ThinkingCutoff> &right) {
  return left.has_value() == right.has_value() &&
         (!left || (left->row == right->row && std::ranges::equal(left->end, right->end) &&
                    left->alsoEnds == right->alsoEnds && left->waitsForMask == right->waitsForMask));
}

bool sameThinking(const std::optional<release::Request::Thinking> &left, const std::optional<Thinking> &right) {
  return left.has_value() == right.has_value() &&
         (!left || (left->budget == right->budget && left->endSelected == right->endSelected &&
                    left->open == right->open && left->startSelected == right->startSelected));
}

// Every rule's answer equals the release's.
void requireReleaseRules(const release::Request &old, const Request &now, const std::string &where) {
  require(sameThinking(old.thinking, now.thinking), where + ": the thinking state differs from the release's");
  const auto [cutoff, excluded] = release::samplingPolicy(old);
  const SamplingPolicy policy = now.policy();
  require(sameCutoff(cutoff, policy.thinkingCutoff), where + ": the cutoff differs from the release's");
  require(excluded == policy.excludedToken && policy.excludedAfter.empty(),
          where + ": the excluded token differs from the release's");
  const ThinkingEnds before = release::thinkingEnds(old), after = splash::model::thinkingEnds(now.thinking, now.flags);
  require(before.close == after.close && before.alsoEnds == after.alsoEnds,
          where + ": the acceptance's thinking ends differ from the release's");
  require(release::thinksStrictly(old) == splash::model::thinksStrictly(now.thinking, now.flags),
          where + ": strict thinking differs from the release's");
}

// The tokens the release's rules admit next: the end's next where the cutoff
// takes it at once, else every token but the excluded one.
std::vector<uint32_t> admitted(const release::Request &old) {
  const auto [cutoff, excluded] = release::samplingPolicy(old);
  if (cutoff && cutoff->row == 0 && !cutoff->waitsForMask)
    return {cutoff->end.front()};
  std::vector<uint32_t> tokens;
  for (const uint32_t token : kAlphabet)
    if (token != excluded)
      tokens.push_back(token);
  return tokens;
}

std::string named(std::span<const uint32_t> tokens) {
  std::string text;
  for (const uint32_t token : tokens)
    text += std::to_string(token);
  return text;
}

void matchesTheRelease() {
  struct Shape final {
    std::vector<uint32_t> start;
    uint32_t flags;
  };
  const std::array<Shape, 3> shapes{Shape{{kKind}, 0}, Shape{{kOpen, kKind}, RequestThinkingReturns},
                                    Shape{{kKind}, RequestThinkingReturns}};
  const std::array<std::vector<uint32_t>, 2> ends{std::vector<uint32_t>{kClose}, {kEndFirst, kClose}};
  uint64_t checked = 0;
  for (const Shape &shape : shapes)
    for (const std::vector<uint32_t> &end : ends)
      for (const uint32_t alsoEnds : {kClose, kAlso})
        for (uint32_t tokens = 0; tokens <= 2; ++tokens)
          for (const bool strict : {false, true})
            for (const ConstraintMode constraint : {ConstraintMode::None, ConstraintMode::TokenMask})
              for (const uint32_t first : {kOpen, kKind, kOther})
                for (const uint32_t last : {kOpen, kKind, kOther}) {
                  const ThinkingBudget budget{tokens, end, alsoEnds, shape.start};
                  const std::array<uint32_t, 2> prompt{first, last};
                  const uint32_t flags = shape.flags | (strict ? RequestStrictThinking : 0U);
                  release::Request old{constraint, flags, std::nullopt};
                  release::begin(old, &budget, prompt);
                  Request now{flags, constraint, splash::model::startThinking(&budget, flags, prompt),
                              {prompt.begin(), prompt.end()}, std::nullopt};
                  const Request initial = now;
                  std::vector<uint32_t> output;
                  // Every admitted output of up to five tokens, depth first,
                  // committed a token a step, and in one step.
                  const std::function<void(const release::Request &, const Request &)> walk =
                      [&](const release::Request &before, const Request &after) {
                        requireReleaseRules(before, after, "after " + named(prompt) + "|" + named(output));
                        if (!output.empty()) {
                          Request once = initial;
                          once.commit(output);
                          require(sameThinking(before.thinking, once.thinking),
                                  "an output committed in one step thinks otherwise than token by token");
                        }
                        ++checked;
                        if (output.size() == 5)
                          return;
                        for (const uint32_t token : admitted(before)) {
                          release::Request releaseNext = before;
                          Request next = after;
                          release::commitSelected(releaseNext, {&token, 1});
                          next.commit({&token, 1});
                          output.push_back(token);
                          walk(releaseNext, next);
                          output.pop_back();
                        }
                      };
                  walk(old, now);
                }
  std::cout << "thinking_matches_the_release=PASS states=" << checked << "\n";
}

// The header's tokens: <|start|>, the role, the recipient's word before it,
// the recipient, the close.
constexpr uint32_t kStart = 10, kRole = 11, kTo = 12, kSelf = 13, kMessage = 14, kUser = 15, kEnd = 16, kText = 17;
const std::vector<uint32_t> kHeader{kStart, kRole, kTo, kSelf, kMessage};

Request headerRequest(uint32_t tokens, std::span<const uint32_t> prompt, ConstraintMode constraint = ConstraintMode::None) {
  const ThinkingBudget budget{tokens, {kEnd}, kEnd, kHeader};
  const uint32_t flags = RequestThinkingReturns | RequestThinkingHeader;
  return {flags, constraint, splash::model::startThinking(&budget, flags, prompt), {prompt.begin(), prompt.end()},
          std::nullopt};
}

// Commits `output` in steps of the given sizes.
void commitIn(Request &request, std::span<const uint32_t> output, std::span<const size_t> steps) {
  size_t at = 0;
  for (const size_t step : steps) {
    request.commit(output.subspan(at, step));
    at += step;
  }
  require(at == output.size(), "a split of the output does not cover it");
}

// Every split of `length` tokens into steps.
std::vector<std::vector<size_t>> splits(size_t length) {
  if (!length)
    return {{}};
  std::vector<std::vector<size_t>> result;
  for (size_t first = 1; first <= length; ++first)
    for (std::vector<size_t> rest : splits(length - first)) {
      rest.insert(rest.begin(), first);
      result.push_back(std::move(rest));
    }
  return result;
}

// The hand-made header cases.
void opensAtWholeHeaders() {
  const std::vector<uint32_t> prompt{kText, kStart, kRole};
  // The prompt begins the header and the output completes it, in any steps.
  const std::vector<uint32_t> rest{kTo, kSelf, kMessage};
  for (const std::vector<size_t> &steps : splits(rest.size())) {
    Request request = headerRequest(2, prompt);
    require(request.thinking && !request.thinking->open, "a prompt that begins a header opened a block");
    commitIn(request, rest, steps);
    require(request.thinking && request.thinking->open && request.thinking->budget.tokens == 2,
            "an output that completes a header its prompt began opened no block");
  }
  // A prompt that holds the whole header opens the block the output starts in.
  const std::vector<uint32_t> opened{kText, kStart, kRole, kTo, kSelf, kMessage};
  require(headerRequest(2, opened).thinking->open, "a prompt that ends with a header opened no block");
  // The close alone, another recipient's header, a header spelled with other
  // tokens and one cut by a token open nothing; the whole header after them
  // does.
  for (const std::vector<uint32_t> &other :
       {std::vector<uint32_t>{kMessage}, {kTo, kUser, kMessage}, {kTo, kText, kSelf, kMessage},
        {kTo, kSelf, kText, kMessage}, {kText, kRole, kTo, kSelf, kMessage}}) {
    for (const std::vector<size_t> &steps : splits(other.size())) {
      Request request = headerRequest(2, prompt);
      commitIn(request, other, steps);
      require(!request.thinking->open, "a header that is not the opening's opened a block: " + named(other));
      const std::array<uint32_t, 5> whole{kStart, kRole, kTo, kSelf, kMessage};
      request.commit(whole);
      require(request.thinking->open, "the whole header after another opened no block");
    }
  }
  // A block closes at its close and keeps its tokens for the next; the next
  // opens at the next whole header.
  Request request = headerRequest(3, prompt);
  const std::vector<uint32_t> blocks{kTo, kSelf, kMessage, kText, kEnd, kStart, kRole, kTo, kUser, kMessage, kText,
                                     kEnd, kStart, kRole, kTo, kSelf, kMessage, kText};
  for (const uint32_t token : blocks)
    request.commit({&token, 1});
  require(request.thinking->open && request.thinking->budget.tokens == 1,
          "a header's block did not keep its unspent tokens for the next");
  std::cout << "thinking_opens_at_whole_headers=PASS\n";
}

// Whether `context` ends with `tail`, read as one sequence.
bool endsWith(std::span<const uint32_t> context, std::span<const uint32_t> tail) {
  return context.size() >= tail.size() && std::ranges::equal(context.last(tail.size()), tail);
}

// What decode_sample_exclude_after decides for a row whose path past its
// anchor holds `path` (metal/abi/Sampling.h ExcludedAfterParams).
bool rowExcludes(const SamplingPolicy &policy, std::span<const uint32_t> path) {
  const size_t length = policy.excludedAfter.size(), held = std::min(path.size(), length);
  const uint32_t read = policy.excludedAfterRead | 1U;
  return (read >> (length - held) & 1U) &&
         std::ranges::equal(path.last(held), policy.excludedAfter.last(held));
}

// Once no thinking token is left, the recipient is excluded exactly where
// the row's context, the request's tokens then its path, ends with the
// header's tokens before it, and nowhere else.
void spentExcludesTheRecipientAfterItsHeader() {
  const std::vector<uint32_t> condition(kHeader.begin(), kHeader.end() - 2);
  const std::array<uint32_t, 5> alphabet{kStart, kRole, kTo, kSelf, kText};
  uint64_t rows = 0;
  // Every request's tokens of up to four past a prompt of one, read and
  // pending, and every path of up to three tokens.
  std::vector<std::vector<uint32_t>> sequences{{}};
  for (size_t length = 1; length <= 4; ++length)
    for (size_t index = sequences.size(); index-- > 0;)
      if (sequences[index].size() == length - 1)
        for (const uint32_t token : alphabet) {
          std::vector<uint32_t> longer = sequences[index];
          longer.push_back(token);
          sequences.push_back(std::move(longer));
        }
  for (const std::vector<uint32_t> &tokens : sequences) {
    for (const bool pending : {false, true}) {
      if (pending && tokens.empty())
        continue;
      Request request = headerRequest(0, std::array<uint32_t, 1>{kText});
      request.read.insert(request.read.end(), tokens.begin(), tokens.end() - (pending ? 1 : 0));
      if (pending)
        request.pending = tokens.back();
      std::vector<uint32_t> context = request.read;
      if (pending)
        context.push_back(*request.pending);
      const SamplingPolicy policy = request.policy();
      require(policy.excludedToken == kSelf && std::ranges::equal(policy.excludedAfter, condition) &&
                  !policy.thinkingCutoff,
              "a spent header budget excludes something other than its recipient after its header");
      for (size_t length = 0; length <= condition.size(); ++length)
        require((policy.excludedAfterRead >> length & 1U) == endsWith(context, std::span(condition).first(length)),
                "a spent header budget's read starts are wrong after " + named(context));
      for (const std::vector<uint32_t> &path : sequences) {
        if (path.size() > 3)
          continue;
        std::vector<uint32_t> whole = context;
        whole.insert(whole.end(), path.begin(), path.end());
        require(rowExcludes(policy, path) == endsWith(whole, condition),
                "a row of path " + named(path) + " after " + named(context) + " mistook its header");
        ++rows;
      }
    }
  }
  // Without the flag the exclusion is the release's: the last token, in every
  // row.
  const ThinkingBudget budget{0, {kEnd}, kEnd, kHeader};
  Request inkling{RequestThinkingReturns, ConstraintMode::None,
                  splash::model::startThinking(&budget, RequestThinkingReturns, std::array<uint32_t, 1>{kText}),
                  {kText}, std::nullopt};
  const SamplingPolicy policy = inkling.policy();
  require(policy.excludedToken == kMessage && policy.excludedAfter.empty(),
          "a spent budget without the header flag excludes other than its opening's last token");
  std::cout << "thinking_spent_header_excludes_its_recipient=PASS rows=" << rows << "\n";
}

// With the flag, every output of up to five tokens: after each step, of any
// split, the block is open where the tokens read from their start say so.
void headersMatchTheirSpec() {
  const std::array<uint32_t, 6> alphabet{kStart, kRole, kTo, kSelf, kMessage, kEnd};
  uint64_t checked = 0;
  for (const std::vector<uint32_t> &prompt : {std::vector<uint32_t>{kText}, {kText, kStart}, {kStart, kRole},
                                              {kStart, kRole, kTo, kSelf, kMessage}}) {
    std::vector<uint32_t> output;
    const std::function<void()> walk = [&] {
      // The spec: the block opens where the whole tokens end with the header
      // and closes at the end token; a budget of 9 never runs out here.
      std::vector<uint32_t> whole = prompt;
      bool open = endsWith(whole, kHeader);
      for (const uint32_t token : output) {
        whole.push_back(token);
        open = open ? token != kEnd : endsWith(whole, kHeader);
      }
      for (const std::vector<size_t> &steps : splits(output.size())) {
        Request request = headerRequest(9, prompt);
        commitIn(request, output, steps);
        require(request.thinking && request.thinking->open == open,
                "a header block's state differs from its spec after " + named(prompt) + "|" + named(output));
        ++checked;
      }
      if (output.size() == 5)
        return;
      for (const uint32_t token : alphabet) {
        output.push_back(token);
        walk();
        output.pop_back();
      }
    };
    walk();
  }
  std::cout << "thinking_headers_match_their_spec=PASS states=" << checked << "\n";
}

} // namespace

int main() {
  try {
    matchesTheRelease();
    opensAtWholeHeaders();
    spentExcludesTheRecipientAfterItsHeader();
    headersMatchTheirSpec();
  } catch (const std::exception &error) {
    std::cerr << "thinking_test: FAIL: " << error.what() << '\n';
    return 1;
  }
  std::cout << "thinking_test: PASS\n";
  return 0;
}
