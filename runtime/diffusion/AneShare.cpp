#include "diffusion/AneShare.hpp"

#include <algorithm>
#include <functional>
#include <limits>
#include <utility>

namespace splash::diffusion {
namespace {

// What takes more than so many times as long is longer by other work or another
// share, not by the clock's noise.
constexpr double kLonger = 1.1;

// Of the counts up to `most`, the one with the least `seconds`, which are to
// fall towards it and rise beyond it.
uint32_t fastestCount(uint32_t most, const std::function<double(uint32_t count)> &seconds) {
  const auto at = [&](uint32_t count) {
    return count > most ? std::numeric_limits<double>::infinity() : seconds(count);
  };
  // The least is among the near + far - 1 counts from `low` on. Of Fibonacci
  // numbers, one of the two counts compared was one of the last two.
  uint32_t low = 0, near = 1, far = 1;
  while (near + far < most + 2) near = std::exchange(far, near + far);
  while (far > 1) {
    const double nearer = at(low + near - 1), farther = at(low + far - 1);
    if (nearer > farther) low += near;
    near = std::exchange(far, near), near -= far;
  }
  return low;
}

} // namespace

AneShare ShareSearch::next() {
  if (settled_ || given_) return fastest();
  given_ = untimed();
  return given_.value_or(fastest());
}

void ShareSearch::took(const AneShare &share, double seconds) {
  if (share == given_) given_.reset();
  // The Neural Engine may have been off, and took a while to start.
  if (share != AneShare{} && !std::exchange(awake_, true)) return;
  if (settled_) {
    const auto then = seconds_.find(share);  // none of what was kept
    if (then == seconds_.end() || seconds <= kLonger * then->second) return;
    compareAnew();
  }
  // The first is the GPU alone's.
  if (const auto kept = std::exchange(kept_, std::nullopt); kept && kept->alone <= kLonger * seconds) {
    settled_ = true;
    return;
  }
  seconds_[share] = seconds;
  if (untimed()) return;
  if (seconds_.at(first_) > kLonger * seconds_.at(fastest())) return compareAnew();
  settled_ = true;
  // A GPU that comes to take longer by itself, hot or beside other work, does not
  // where a later generation begins, which goes on with what was found before.
  const FoundShare found{fastest(), seconds_.at({})};
  if (!found_ || found.alone <= kLonger * found_->alone) found_ = found;
}

void ShareSearch::compareAnew() {
  first_ = fastest();
  seconds_.clear();
  settled_ = false;
}

AneShare ShareSearch::fastest() const {
  const auto least = std::ranges::min_element(seconds_, {}, [](const auto &timed) { return timed.second; });
  return least == seconds_.end() ? first_ : least->first;
}

std::optional<AneShare> ShareSearch::untimed() const {
  std::optional<AneShare> first;
  // The time of a share. What is compared after the first without one is of no account.
  const auto seconds = [&](const AneShare &share) {
    if (const auto timed = seconds_.find(share); timed != seconds_.end()) return timed->second;
    if (!first) first = share;
    return 0.0;
  };
  for (const AneShare &share : {AneShare{}, first_}) static_cast<void>(seconds(share));
  const auto fastestUpdates = [&](bool attention) {
    return fastestCount(updates_, [&](uint32_t count) {
      return seconds({.updates = count, .attention = attention && count});
    });
  };
  AneShare best{.updates = fastestUpdates(true)};
  const double alone = seconds(best);
  best.attention = best.updates;
  if (!best.updates || alone < seconds(best)) best = {.updates = fastestUpdates(false)};
  fastestCount(heads_, [&](uint32_t count) { return seconds({count, best.updates, best.attention}); });
  return first;
}

} // namespace splash::diffusion
