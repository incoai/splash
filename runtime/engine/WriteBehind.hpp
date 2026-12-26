#pragma once

#include "engine/Cache.hpp"
#include "engine/CacheRecency.hpp"

#include <cstdint>
#include <deque>
#include <limits>
#include <vector>

namespace splash::engine {

struct WriteBehindSnapshot final {
  // Points not yet copied, including the one being written.
  uint32_t waiting = 0;
  // Points whose copies are all on disk.
  uint64_t durable = 0;
  // Points gone or superseded before they fell due.
  uint64_t unneeded = 0;
  uint64_t refused = 0;
};

// Copies restore points while still in RAM, one at a time in order, so that a reclaim or a restart can rely on them.
class WriteBehind final {
public:
  // A temporary tier's points wait this long, so that one its conversation soon goes on from costs no write.
  static constexpr double kDelayMilliseconds = 10'000.0;
  // A shorter point is recomputed faster than its state is written.
  static constexpr uint32_t kMinimumTokens = 2048;

  // `spacingTokens` is the stride a persistent tier's points fall due by, at
  // least kMinimumTokens: a wider one writes fewer states and loses up to as
  // much to a crash. Of the points due, `newestFirst` copies the one
  // published last first instead of the oldest.
  explicit WriteBehind(Cache &cache, uint32_t spacingTokens = kMinimumTokens, bool newestFirst = false);
  WriteBehind(const WriteBehind &) = delete;
  WriteBehind &operator=(const WriteBehind &) = delete;

  // `head`: a prompt's head, which a persistent tier copies even once its conversation has gone on.
  void published(uint64_t block, uint32_t tokens, double now, bool head = false);
  // Copies due points, unless a claim waits; a temporary tier only for `demandBytes`. True when one was settled.
  [[nodiscard]] bool run(double now, uint64_t demandBytes, bool claimWaiting);
  // At a clean stop: copies a persistent tier's waiting points; true once none is left, at once for a temporary tier.
  [[nodiscard]] bool flush();
  [[nodiscard]] WriteBehindSnapshot snapshot() const noexcept;

private:
  struct Point final {
    uint64_t block = 0;
    double due = 0.0;
    // The chain's deepest point on disk when last looked up, and the chain it stands on.
    uint64_t base = 0;
    std::vector<uint64_t> chain;
    bool head = false;
  };
  // A persistent tier's point falls due spacingTokens_ past the deepest point a restart would take back.
  [[nodiscard]] bool fallsDue(Point &point) const;
  // Counts a settled point; false while it is still in progress.
  bool settle(PersistStatus status);
  static constexpr double kNever = std::numeric_limits<double>::infinity();

  Cache &cache_;
  uint32_t spacingTokens_;
  bool newestFirst_;
  std::deque<Point> waiting_;
  // Maps the cache's recency order to the engine's clock.
  RecencyTimeline uses_;
  WriteBehindSnapshot counters_;
};

} // namespace splash::engine
