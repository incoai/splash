#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <utility>

namespace splash::engine {

// Shared monotonic access order for KV blocks and composite states.
class CacheRecency final {
public:
  [[nodiscard]] uint64_t next() {
    if (value_ != std::numeric_limits<uint64_t>::max())
      ++value_;
    sample();
    return value_;
  }
  // Continues after a value an earlier process handed out, for what a
  // persistent tier takes back. What it takes back was last used before this
  // process, at a time not known: valueAgo counts it idle from the start.
  void continueAfter(uint64_t value) noexcept {
    if (value > value_)
      value_ = value;
    adopted_ = std::max(adopted_, value);
  }
  // The seconds the order is measured in: the steady clock, which stands
  // still while the Mac sleeps (tests set their own).
  void setClock(std::function<int64_t()> clock) { clock_ = std::move(clock); }
  // The value the order had `seconds` ago, or 0 while this process is
  // younger: what holds a smaller value was last used longer ago than that.
  // A value is recorded once a minute, so the age is never overstated.
  [[nodiscard]] uint64_t valueAgo(int64_t seconds) const {
    const int64_t before = now() - seconds;
    const auto after = std::ranges::upper_bound(samples_, before, {}, &Sample::seconds);
    return std::max(adopted_, after == samples_.begin() ? 0 : std::prev(after)->value);
  }

private:
  struct Sample final {
    int64_t seconds = 0;
    uint64_t value = 0;
  };
  static constexpr int64_t kSampleSeconds = 60;
  // A year of minutes.
  static constexpr size_t kMaxSamples = 366 * 24 * 60;

  [[nodiscard]] int64_t now() const {
    if (clock_)
      return clock_();
    return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
  }
  void sample() {
    const int64_t seconds = now();
    if (!samples_.empty() && seconds - samples_.back().seconds < kSampleSeconds)
      return;
    samples_.push_back({seconds, value_});
    if (samples_.size() > kMaxSamples)
      samples_.pop_front();
  }

  uint64_t value_ = 0;
  uint64_t adopted_ = 0;
  std::function<int64_t()> clock_;
  std::deque<Sample> samples_;
};

struct CacheEvictionCandidate final {
  uint64_t id = 0;
  uint64_t lastUsed = 0;
};

} // namespace splash::engine
