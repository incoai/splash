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
  // The last value handed out: what holds no larger one was used by now.
  [[nodiscard]] uint64_t value() const noexcept { return value_; }
  // Continues after a value an earlier process handed out, for what a
  // persistent tier takes back.
  void continueAfter(uint64_t value) noexcept {
    if (value > value_)
      value_ = value;
  }

private:
  uint64_t value_ = 0;
};

// The access order's values by the engine's clock, which the order does not
// keep: on a full quota a persistent tier's copies ahead take the room of a
// conversation memory has let go once no request has used it for
// kIdleMilliseconds (Cache::freeDiskSpace), and the cache learns from this
// which of the order's values lie that far back (Cache::idleSince).
class RecencyTimeline final {
public:
  // Most conversations that come back do so sooner. At an hour a quota smaller
  // than memory, which holds little older, gave up so many of them that they
  // cost far more tokens than the points in their room save in a crash.
  static constexpr double kIdleMilliseconds = 6 * 3'600'000.0;
  // How far apart the values it notes lie: none reads older than it is, and
  // a conversation reads idle at most this much later than it became so.
  static constexpr double kNoteMilliseconds = 60'000.0;

  // Notes the order's value `recency` at `now`, unless it noted one less than
  // kNoteMilliseconds before, and gives the last value noted kIdleMilliseconds
  // ago or before: what holds no larger one is idle. None until it noted one
  // that long ago.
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
  // The values noted, by the time, from the last one noted kIdleMilliseconds
  // ago on.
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
