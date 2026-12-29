#pragma once

#include <cstdint>
#include <deque>
#include <limits>
#include <optional>

namespace splash::engine {

// Shared monotonic access order for KV blocks and composite states.
class CacheRecency final {
public:
  [[nodiscard]] uint64_t next() noexcept {
    if (value_ != std::numeric_limits<uint64_t>::max())
      ++value_;
    return value_;
  }
  [[nodiscard]] uint64_t value() const noexcept { return value_; }
  // Continues after a value an earlier process handed out.
  void continueAfter(uint64_t value) noexcept {
    if (value > value_)
      value_ = value;
  }

private:
  uint64_t value_ = 0;
};

// Maps times to the access order's values, to tell what has been idle for kIdleMilliseconds.
class RecencyTimeline final {
public:
  static constexpr double kIdleMilliseconds = 6 * 3'600'000.0;
  // How far apart the noted values lie: idleness shows at most this much late.
  static constexpr double kNoteMilliseconds = 60'000.0;

  // Notes `recency` at `now` and gives the last value noted at least kIdleMilliseconds ago, if any.
  [[nodiscard]] std::optional<uint64_t> follow(double now, uint64_t recency) {
    if (uses_.empty() || now - uses_.back().at >= kNoteMilliseconds)
      uses_.push_back({now, recency});
    const double idle = now - kIdleMilliseconds;
    while (uses_.size() > 1 && uses_[1].at <= idle)
      uses_.pop_front();
    if (uses_.front().at <= idle)
      return uses_.front().recency;
    return std::nullopt;
  }

private:
  // By time, from the last one noted kIdleMilliseconds ago on.
  struct Use final {
    double at = 0.0;
    uint64_t recency = 0;
  };
  std::deque<Use> uses_;
};

struct CacheEvictionCandidate final {
  uint64_t id = 0;
  uint64_t lastUsed = 0;
};

} // namespace splash::engine
