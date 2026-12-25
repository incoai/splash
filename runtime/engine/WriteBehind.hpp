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

  explicit WriteBehind(Cache &cache);
  WriteBehind(const WriteBehind &) = delete;
  WriteBehind &operator=(const WriteBehind &) = delete;

  // `head`: a prompt's head, which a persistent tier copies even once its conversation has gone on.
  void published(uint64_t block, uint32_t tokens, double now, bool head = false);
  // Copies due points, unless a claim waits; a temporary tier only for `demandBytes`. True when one was settled.
  [[nodiscard]] bool run(double now, uint64_t demandBytes, bool claimWaiting);
  // At a clean stop: copies a persistent tier's waiting points; true once none is left, at once for a temporary tier.
  [[nodiscard]] bool flush();
  // At an idle release: copies every waiting point in a persistent or a temporary tier, so that the release's drain takes only units whose copies landed. True once none is left, and at once where the tier takes no more writes, which drops them.
  [[nodiscard]] bool flushForRelease();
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
  // A persistent tier's point falls due kMinimumTokens past the deepest point a restart would take back.
  [[nodiscard]] bool fallsDue(Point &point) const;
  // Counts a settled point; false while it is still in progress.
  bool settle(PersistStatus status);
  // Copies every waiting point, newest first, due or not; true once none is left. A release flush uses it in either tier, a clean stop only in a persistent one.
  bool stepAll(bool forRelease);
  static constexpr double kNever = std::numeric_limits<double>::infinity();

  Cache &cache_;
  std::deque<Point> waiting_;
  // Maps the cache's recency order to the engine's clock.
  RecencyTimeline uses_;
  WriteBehindSnapshot counters_;
};

} // namespace splash::engine
