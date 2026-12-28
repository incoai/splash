#include "engine/WriteBehind.hpp"

#include "StderrLine.hpp"

#include <algorithm>
#include <utility>

namespace splash::engine {

WriteBehind::WriteBehind(Cache &cache) : cache_(cache) {}

void WriteBehind::published(uint64_t block, uint32_t tokens, double now, bool head) {
  head = head && cache_.persistent();
  if (!cache_.kvTierWritable() || (tokens < kMinimumTokens && !head) ||
      std::ranges::find(waiting_, block, &Point::block) != waiting_.end())
    return;
  Point point{.block = block, .due = now + kDelayMilliseconds, .head = head};
  if (cache_.persistent())
    point.due = head || fallsDue(point) ? now : kNever;
  // Drops the points their conversations no longer resume from.
  std::erase_if(waiting_, [&](const Point &point) {
    if (point.due != kNever ? cache_.keepDuePoint(point.block) : cache_.newestPoint(point.block))
      return false;
    ++counters_.unneeded;
    return true;
  });
  waiting_.push_back(std::move(point));
}

bool WriteBehind::fallsDue(Point &point) const {
  // The chain is walked only once the last base is gone; checking a base is O(1).
  if (!cache_.chainLength(point.block) || cache_.stillTakenBack(point.block))
    return true;
  if (!point.base || !cache_.stillTakenBack(point.base)) {
    if (point.chain.empty())
      point.chain = cache_.chainBlocks(point.block);
    point.base = cache_.deepestTakenBack(point.chain);
  }
  const uint32_t pages = cache_.chainLength(point.block) - (point.base ? cache_.chainLength(point.base) : 0);
  return pages * KvCache::pageTokens >= kMinimumTokens;
}

bool WriteBehind::settle(PersistStatus status) {
  if (status == PersistStatus::Started || status == PersistStatus::Busy)
    return false;
  // A point that landed may be a deeper base for those waiting.
  if (status == PersistStatus::Durable)
    for (Point &point : waiting_)
      point.base = 0;
  ++(status == PersistStatus::Durable    ? counters_.durable
     : status == PersistStatus::Unneeded ? counters_.unneeded
                                         : counters_.refused);
  return true;
}

bool WriteBehind::run(double now, uint64_t demandBytes, bool claimWaiting) {
  if (const std::optional<uint64_t> idle = uses_.follow(now, cache_.recency()))
    cache_.idleSince(*idle);
  if (claimWaiting)
    return false;
  // A copy lost under a state breaks only the bases whose chains hold it.
  for (const uint64_t block : cache_.takeBrokenCopies())
    if (const uint32_t depth = cache_.chainLength(block))
      for (Point &point : waiting_)
        if (point.base && depth <= cache_.chainLength(point.base) && point.chain[depth - 1] == block)
          point.base = 0;
  bool settled = false;
  for (auto point = waiting_.begin(); point != waiting_.end();) {
    // Measured again: its base may have gone, or a point before it started.
    if (cache_.persistent() && !point->head)
      point->due = fallsDue(*point) ? std::min(point->due, now) : kNever;
    // A temporary tier's point waits for its request's end.
    if (point->due > now || (!cache_.persistent() && cache_.stateInUse(point->block))) {
      ++point;
      continue;
    }
    if (!cache_.persistent() && !cache_.needsWriteAhead(demandBytes))
      break;
    if (!settle(cache_.persist(point->block)))
      break;
    point = waiting_.erase(point);
    settled = true;
  }
  return settled;
}

bool WriteBehind::flush() {
  if (!cache_.persistent())
    return true;
  return stepAll(false);
}

bool WriteBehind::flushForRelease() { return stepAll(true); }

bool WriteBehind::stepAll(bool forRelease) {
  // The points a spent write budget holds back are refused together, once no write is left to wait for.
  for (auto point = waiting_.end(); point != waiting_.begin();) {
    const PersistStatus status = cache_.persist((--point)->block);
    if (settle(status))
      point = waiting_.erase(point);
    else if (status == PersistStatus::Started || cache_.takesCacheWrites())
      return false;
  }
  if (!waiting_.empty()) {
    if (cache_.persistent()) {
      if (forRelease)
        logLine("Persistent cache: ", waiting_.size(),
                " restore points not written before the release, as the write budget (--max-cache-disk-writes) is "
                "spent; the release drops them.");
      else
        logLine("Persistent cache: ", waiting_.size(), " restore points not written at the stop, as the write budget "
                "(--max-cache-disk-writes) is spent; the next start takes back what reached the disk before.");
    }
    counters_.refused += waiting_.size();
    waiting_.clear();
  }
  return true;
}

WriteBehindSnapshot WriteBehind::snapshot() const noexcept {
  WriteBehindSnapshot result = counters_;
  result.waiting = static_cast<uint32_t>(waiting_.size());
  return result;
}

} // namespace splash::engine
