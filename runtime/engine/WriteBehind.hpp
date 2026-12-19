#pragma once

#include "engine/Cache.hpp"

#include <cstdint>
#include <deque>
#include <limits>
#include <optional>
#include <unordered_set>
#include <vector>

namespace splash::engine {

struct WriteBehindSnapshot final {
  // Points waiting to fall due, for their request to end or for the
  // memory's demand for copies, or the one being written.
  uint32_t waiting = 0;
  // Points whose copies were all on disk when they fell due or once their
  // writes landed.
  uint64_t durable = 0;
  // Points their conversation went on from, or gone, before they fell due.
  uint64_t unneeded = 0;
  // Points the tier could not keep.
  uint64_t refused = 0;
};

// Gives the newest restore points their copies on the disk tier while they
// stay in RAM, ahead of need (Cache::persist): a reclaim then frees their
// memory at once instead of waiting for writes, and a persistent tier's next
// process takes them back. Only an ordinary point published or reused at
// least kMinimumTokens deep is copied: a shorter one recomputes faster than
// its state writes. A temporary tier copies one once it has waited
// kDelayMilliseconds, unless its conversation has gone on from it by then: a
// point newest only briefly, like a tool-loop step, costs no write.
//
// A persistent tier copies points in use or not, by progress rather than by
// quiet, so that a start after a crash loses at most kMinimumTokens: a point
// (a head at once) falls due when kMinimumTokens deeper than its chain's
// deepest point a restart would take back, measured each step, and is
// copied though its conversation goes on; one not due waits for a clean
// stop. A temporary tier's copies serve reclaims alone, so there a point is
// copied only on the memory's demand for copies (run): while claims
// recently reached cache a copy would have let go at once, and only as far
// as the cache's victims that go at once do not cover the claims ahead. A
// point is copied only once its request has ended, since
// until then the request may go on from its chain and reclaims take the
// point last. Without demand nothing is written ahead. Points waiting for
// demand keep their turn while they stay the newest of their conversations:
// a publication drops those that are not (Cache::newestPoint), so demand
// finds no backlog of superseded points.
//
// On a full quota a persistent tier's copies ahead take the room of a
// conversation memory has let go once no request has used it for
// kIdleMilliseconds (Cache::freeDiskSpace): run() follows the cache's recency
// order by the engine's clock and tells the cache how far back that lies. One
// memory still holds keeps its copies: conversations that fit in memory and
// not in the quota would else take each other's room at each return and write
// their chains again.
//
// Points are copied one at a time, in publication order, skipping those
// that wait, and none while a claim waits for memory on its way back: what
// it waits for (a demotion, a restore, the state write) comes first, and a
// copy started as one lands could take the state write from it again. Like
// every cache write they wait while the write budget is spent
// (Cache::takesCacheWrites).
class WriteBehind final {
public:
  // Also how long an idle engine keeps its lanes' pooled state buffers
  // (Engine::collectLandings).
  static constexpr double kDelayMilliseconds = 10'000.0;
  static constexpr uint32_t kMinimumTokens = 2048;
  // Most conversations that come back do so sooner. At an hour a quota smaller
  // than memory, which holds little older, gave up so many of them that they
  // cost far more tokens than the points in their room save in a crash.
  static constexpr double kIdleMilliseconds = 6 * 3'600'000.0;

  explicit WriteBehind(Cache &cache);
  WriteBehind(const WriteBehind &) = delete;
  WriteBehind &operator=(const WriteBehind &) = delete;

  // A point published or reused at this block, `tokens` deep. Nothing while
  // the disk tier takes no writes. A temporary tier uses the demand
  // of the last run. A `head`, the state at a prompt's
  // head (Engine::headBoundary), is copied by a persistent tier while it
  // stays an ordinary state, as new conversations start from it whether or
  // not its own went on.
  void published(uint64_t block, uint32_t tokens, double now, bool head = false);
  // Steps the points that are due and not in use, unless a claim waits for
  // memory on its way back (claimWaiting), which needs the tier's writes and
  // the state write first. A temporary tier copies only while `demandBytes`
  // (none unless a recent claim reached cache a copy would have let go at
  // once, else Engine::copyDemandBytes) exceeds what the cache's victims
  // that go at once, waiting for no write to land (the state the idle
  // staging buffer writes among them), hold, counted as the ledger counts
  // them (an upper bound, VictimSource), plus what the copies ahead in
  // flight, those it started included, free once they land
  // (Cache::copyingAheadBytes). True when a point became durable or was
  // given up; a write it starts wakes the engine when it lands.
  [[nodiscard]] bool run(double now, uint64_t demandBytes, bool claimWaiting);
  // At a clean stop: in a persistent tier, steps every waiting point, the
  // newest first, due or not and in use or not, and refuses those left while
  // the write budget is spent (Cache::takesCacheWrites). True once none is
  // left, and at once in a temporary tier, whose copies go with the process.
  [[nodiscard]] bool flush();
  // When run() next has work no landing write will wake it for: the next
  // point not in use falling due, or when the write budget admits a step it
  // held back. None while copies wait for demand (a claim brings it in an
  // engine step), nor once the last step stopped because a claim waits
  // (its landings wake the engine) or the demand was covered (only a step
  // changes it).
  [[nodiscard]] std::optional<double> nextWakeup() const;
  [[nodiscard]] WriteBehindSnapshot snapshot() const noexcept;

private:
  struct Point final {
    uint64_t block = 0;
    double due = 0.0;
    // A persistent tier's base when last found (fallsDue), and the point's
    // chain, root first, whose blocks' copies the base stands on.
    uint64_t base = 0;
    std::vector<uint64_t> chain;
    bool head = false;
  };
  // A persistent tier's point falls due kMinimumTokens past its chain's
  // deepest point a restart would take back (Cache::deepestTakenBack).
  [[nodiscard]] bool fallsDue(Point &point) const;
  // Counts a step that settled its point; false while it is in progress.
  bool settle(uint64_t block, PersistStatus status);
  // Notes the order's value now, and tells the cache the last one noted
  // kIdleMilliseconds ago or before (Cache::idleSince).
  void followUse(double now);
  static constexpr double kNever = std::numeric_limits<double>::infinity();
  // What the cache's units that go at once, waiting for no write to land
  // (the state the idle staging buffer writes among them), free at most
  // (Cache::peek), plus what the copies ahead in flight free once they
  // land, is less than `demandBytes`.
  [[nodiscard]] bool demanded(uint64_t demandBytes) const;
  // A temporary tier's point whose request has not ended.
  [[nodiscard]] bool inUse(uint64_t block) const noexcept;

  Cache &cache_;
  std::deque<Point> waiting_;
  std::unordered_set<uint64_t> queued_;
  // The order's values by the time they were noted, a minute apart, from the
  // last one noted kIdleMilliseconds ago on: none reads older than it is.
  struct Use final {
    double at = 0.0;
    uint64_t recency = 0;
  };
  std::deque<Use> uses_;
  // Why the last step stopped before the points due: a claim waits, the
  // demand was covered, or the first point due and not in use waits for
  // writes or restores to land, its own or the tier's, or for the write
  // budget.
  enum class Stop : uint8_t { None, ClaimWaiting, Covered, Stalled };
  Stop stopped_ = Stop::None;
  // Always true on a persistent tier, else whether the last run had demand.
  bool copying_;
  WriteBehindSnapshot counters_;
};

} // namespace splash::engine
