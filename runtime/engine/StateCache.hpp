#pragma once

#include "engine/CacheRecency.hpp"
#include "engine/KvCache.hpp"
#include "engine/RecencyOrder.hpp"
#include "model/Model.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

namespace splash::engine {

class StateCache;

struct StateCheckpoint final {
  uint64_t kvBlock = 0;
  uint64_t publication = 0;
  [[nodiscard]] explicit operator bool() const noexcept { return kvBlock != 0; }
  bool operator==(const StateCheckpoint &) const = default;
};

class CompositeStateLease final {
public:
  CompositeStateLease(const CompositeStateLease &) = delete;
  CompositeStateLease &operator=(const CompositeStateLease &) = delete;
  CompositeStateLease(CompositeStateLease &&other) noexcept;
  CompositeStateLease &operator=(CompositeStateLease &&other) noexcept;
  ~CompositeStateLease() noexcept;

  [[nodiscard]] uint64_t kvBlock() const noexcept { return kvBlock_; }
  [[nodiscard]] uint32_t boundary() const noexcept { return boundary_; }
  [[nodiscard]] const std::shared_ptr<const CompositeState> &
  state() const noexcept {
    return state_;
  }

private:
  friend class StateCache;
  CompositeStateLease(StateCache &owner, uint64_t kvBlock, uint32_t boundary,
                      std::shared_ptr<const CompositeState> state) noexcept;
  void reset() noexcept;

  StateCache *owner_ = nullptr;
  uint64_t kvBlock_ = 0;
  uint32_t boundary_ = 0;
  std::shared_ptr<const CompositeState> state_;
};

// Marks a block as in use by an unfinished request, whose conversation resumes from the state there.
class StateUse final {
public:
  StateUse() = default;
  StateUse(const StateUse &) = delete;
  StateUse &operator=(const StateUse &) = delete;
  StateUse(StateUse &&other) noexcept;
  StateUse &operator=(StateUse &&other) noexcept;
  ~StateUse() noexcept;
  [[nodiscard]] uint64_t block() const noexcept { return kvBlock_; }

  void reset() noexcept;

private:
  friend class StateCache;
  StateUse(StateCache &owner, uint64_t kvBlock) noexcept : owner_(&owner), kvBlock_(kvBlock) {}

  StateCache *owner_ = nullptr;
  uint64_t kvBlock_ = 0;
};

struct StateCacheSnapshot {
  uint32_t entries = 0;
  uint32_t pinned = 0;
  uint64_t bytes = 0;
  uint64_t diskBytes = 0;
  uint64_t offloads = 0;
  uint64_t offloadFailures = 0;
  uint64_t invalidations = 0;
  uint64_t promotions = 0;
  // Restores that left no RAM copy behind; the request then runs from the disk copy.
  uint64_t promotionsSkipped = 0;
  uint64_t publications = 0;
  uint64_t evictions = 0;
  // Blocks that unfinished requests resume from, with or without a state, and valid states that left them all the same.
  uint32_t inUse = 0;
  uint64_t inUseEvictions = 0;
  uint32_t checkpointEntries = 0;
  uint64_t checkpointBytes = 0;
  uint64_t checkpointRetirements = 0;
  // By a reclaim; rolling retirements are counted separately.
  uint64_t checkpointEvictions = 0;
  uint64_t offloadBytes = 0;
};

struct StateEviction final {
  bool evicted = false;
  // Not evicted: its RAM copy stays until a write lands, its own in place or the one it must wait for.
  bool pending = false;
};

// The result of one step towards a restore point's copies on disk.
enum class PersistStatus : uint8_t {
  // Every copy it needs is complete on disk.
  Durable,
  // Writes it needs are in flight; it is durable once they land.
  Started,
  // The tier takes no more such writes for now; a later step may succeed.
  Busy,
  // Nothing to keep: the point is gone, or its conversation went on from it.
  Unneeded,
  // The tier cannot keep it: too large, no room, or a file stopped taking writes.
  Refused,
};

// Starts the write of a state from its lane; null when the quota cannot admit it. The argument is the completion hook.
using StateWriter =
    std::function<std::unique_ptr<StateOffload>(std::function<void()>)>;
// Gives up one disk copy for the state at `kvBlock`; false once nothing that the new copy may displace is left.
using DiskRoom = std::function<bool(uint64_t kvBlock, bool inUse, bool ahead, uint64_t pointsBefore)>;

// The recurrent state and draft context at the end of complete KV blocks, immutable and restored together.
class StateCache final {
public:
  // makeRoom gives up disk copies when the quota refuses a state's write.
  StateCache(KvCache &kv, CacheRecency &recency, DiskRoom makeRoom, bool persistent)
      : kv_(kv), recency_(recency), makeRoom_(std::move(makeRoom)), persistent_(persistent) {}
  StateCache(const StateCache &) = delete;
  StateCache &operator=(const StateCache &) = delete;

  // Called when a state write lands, to wake the engine.
  void setCompletionNotifier(std::function<void()> notifier) {
    completion_ = std::move(notifier);
  }

  [[nodiscard]] std::optional<CompositeStateLease>
  acquireDeepest(std::span<const uint64_t> kvChain);

  // Reuses a copy in either tier without pinning it. An ordinary reuse upgrades a checkpoint, never the reverse.
  [[nodiscard]] bool reuseStoredState(uint64_t kvBlock, bool checkpoint);

  // A disk copy of the block stays beside the RAM copy. `units` are window units for the state's tail.
  void publishCompositeState(uint64_t kvBlock, std::shared_ptr<const CompositeState> state,
                             bool checkpoint, const KvCache::TailUnits &units = {});
  // False, publishing nothing, while a write is in flight or the quota is full. Try reuseStoredState first.
  [[nodiscard]] bool publishStateToDisk(uint64_t kvBlock, const StateWriter &write,
                                        bool checkpoint, const KvCache::TailUnits &units = {});
  // The publication number protects a replacement state from stale handles.
  [[nodiscard]] StateCheckpoint checkpointState(uint64_t kvBlock) const noexcept;
  // Ensures that this publication is no longer a disposable checkpoint; false only when it is pinned.
  bool retireCheckpointState(StateCheckpoint checkpoint) noexcept;
  // A reclaim drops an Opportunistic reply unwritten and writes a Kept one, until a reuse or use ends the mark.
  enum class Reply : uint8_t { None, Opportunistic, Kept };
  // A spare one counts as never used, which orders it before every other state; a use ends that.
  void markReply(StateCheckpoint checkpoint, Reply kind, bool spare = false) noexcept;
  [[nodiscard]] bool spare(uint64_t kvBlock) const noexcept {
    return has(kvBlock, [](const Entry &at) { return at.checkpoint && !at.lastUsed; });
  }
  // Pinned: retireCheckpointState refuses it.
  [[nodiscard]] bool checkpointPinned(StateCheckpoint checkpoint) const noexcept {
    return has(checkpoint.kvBlock, [&](const Entry &at) {
      return at.checkpoint && at.publication == checkpoint.publication && at.pins;
    });
  }
  // While the handle lives, this block's state, present or future, and its KV go last. A checkpoint becomes ordinary.
  [[nodiscard]] StateUse useState(uint64_t kvBlock);
  [[nodiscard]] bool inUse(uint64_t kvBlock) const noexcept {
    return uses_.contains(kvBlock);
  }

  [[nodiscard]] bool contains(uint64_t kvBlock) const noexcept {
    return has(kvBlock, [](const Entry &at) { return !at.invalid; });
  }
  // In either tier.
  [[nodiscard]] bool ordinary(uint64_t kvBlock) const noexcept {
    return has(kvBlock, [](const Entry &at) { return !at.invalid && !at.checkpoint; });
  }
  // A prompt's tail checkpoint, which a reclaim writes only as it does history (Cache::keptLeaving).
  void markTail(uint64_t kvBlock) noexcept;
  [[nodiscard]] bool tail(uint64_t kvBlock) const noexcept {
    return has(kvBlock, [](const Entry &at) { return at.tail && at.checkpoint; });
  }
  // A conversation keeps one branch point, an ordinary state that the states published past it record.
  void markBranchPoint(uint64_t kvBlock) noexcept;
  void recordBranchPoint(uint64_t kvBlock, uint64_t branchPoint) noexcept;
  // The block's own branch point, or the one it recorded; 0 for none.
  [[nodiscard]] uint64_t branchPointOf(uint64_t kvBlock) const noexcept;
  // Unless a request pins or uses it.
  void retireBranchPoint(uint64_t kvBlock) noexcept;
  [[nodiscard]] size_t entryCount() const noexcept { return entries_.size(); }
  // 0 without a state.
  [[nodiscard]] uint64_t bytes(uint64_t kvBlock) const noexcept;
  [[nodiscard]] bool stateResident(uint64_t kvBlock) const noexcept {
    return has(kvBlock, [](const Entry &at) { return at.ram != nullptr; });
  }
  // Of a valid RAM copy without a landed disk copy; 0 otherwise.
  [[nodiscard]] uint64_t idlePublication(uint64_t block) const noexcept {
    const auto found = entries_.find(block);
    if (found == entries_.end() || found->second.invalid || !found->second.ram)
      return 0;
    return found->second.disk && !writing(block) ? 0 : found->second.publication;
  }
  // Written or being written.
  [[nodiscard]] bool onDisk(uint64_t kvBlock) const noexcept {
    return has(kvBlock, [](const Entry &at) { return at.disk != nullptr; });
  }
  // Reads the RAM copy in place, which stays until it lands. Only makeRoom gives up other copies for quota.
  [[nodiscard]] PersistStatus persist(uint64_t kvBlock, bool makeRoom);
  // Persistent tier only: labels every disk copy again, with its current recency.
  void relabel() const;
  // The newest unpinned ordinary state in RAM, else the newest such checkpoint; 0 without either.
  [[nodiscard]] uint64_t resumePoint() const noexcept;
  // The oldest unpinned checkpoint in RAM, which a reclaim frees first, or the next after `after`.
  [[nodiscard]] std::optional<CacheEvictionCandidate>
  checkpointCandidate(const std::optional<CacheEvictionCandidate> &after = {}) const noexcept {
    return oldestOf(checkpoints_, after);
  }
  [[nodiscard]] std::optional<CacheEvictionCandidate>
  ordinaryCandidate(const std::optional<CacheEvictionCandidate> &after = {}) const noexcept {
    return oldestOf(ordinary_, after);
  }
  // The same for states in use, which only claims of class InUse take.
  [[nodiscard]] std::optional<CacheEvictionCandidate>
  inUseCandidate(const std::optional<CacheEvictionCandidate> &after = {}) const noexcept {
    return oldestOf(inUse_, after);
  }
  // The newest unpinned state of the class in RAM, or the next older than `before`.
  [[nodiscard]] std::optional<CacheEvictionCandidate>
  newestCandidate(bool checkpoint, const std::optional<CacheEvictionCandidate> &before = {}) const noexcept;
  // Where the state waits: in one of the three RAM orders above, or among the only copies on disk.
  enum class Order : uint8_t { None, Ram, DiskOnly };
  [[nodiscard]] Order orderOf(uint64_t kvBlock) const noexcept;
  // Frees the RAM copy, written first where the tier takes it. Pending until that lands; throws for no candidate.
  [[nodiscard]] StateEviction reclaim(uint64_t kvBlock);
  [[nodiscard]] bool reclaimable(uint64_t kvBlock) const noexcept {
    return has(kvBlock, [](const Entry &at) { return at.ram && !at.pins && !at.invalid; });
  }
  // A lease holds the state, and with it the block.
  [[nodiscard]] bool pinned(uint64_t kvBlock) const noexcept {
    return has(kvBlock, [](const Entry &at) { return at.pins != 0; });
  }
  // Blocks that unfinished requests resume from, and blocks whose state a lease holds.
  [[nodiscard]] std::vector<uint64_t> blocksInUse() const;
  [[nodiscard]] std::vector<uint64_t> pinnedBlocks() const;
  // 0 without a state.
  [[nodiscard]] uint64_t lastUsed(uint64_t kvBlock) const noexcept;
  // It has no disk copy, is no reply that goes unwritten, and the tier takes its write.
  [[nodiscard]] bool reclaimWrites(uint64_t kvBlock) const noexcept {
    return has(kvBlock, [&](const Entry &at) { return writer(at) && tierTakes(*at.ram); });
  }
  // Its write would go through the idle staging buffer, which frees the RAM copy at once.
  [[nodiscard]] bool stages(uint64_t kvBlock) const noexcept {
    return !pending_ && has(kvBlock, [](const Entry &at) { return at.ram && at.ram->canOffload(); });
  }
  // Spans the count or the take of one claim. With `unwritten`, a reclaim writes only through the staging buffer; with
  // `inRoom`, only where that gives up no other copy.
  class ClaimScope final {
  public:
    ClaimScope(const StateCache &states, bool unwritten, bool inRoom) noexcept
        : states_(states), before_(std::exchange(states.stagedOnly_, unwritten)),
          roomBefore_(std::exchange(states.inRoom_, inRoom)) {}
    ~ClaimScope() {
      states_.stagedOnly_ = before_;
      states_.inRoom_ = roomBefore_;
    }
    ClaimScope(const ClaimScope &) = delete;
    ClaimScope &operator=(const ClaimScope &) = delete;

  private:
    const StateCache &states_;
    bool before_;
    bool roomBefore_;
  };
  // Whether the tier would take the write of a RAM copy now; false without a writable one of that class.
  [[nodiscard]] bool takesWrite(bool inUse) const noexcept;
  // The RAM copies a reclaim would take: none of those in `kept`, and states in use only with inUse.
  struct Reclaims final {
    uint32_t now = 0;                 // leave with no write
    uint64_t staged = 0;              // the first the idle staging buffer writes, which frees at once; 0 for none
    uint32_t later = 0;               // free once a write lands
    bool writes = false;              // the tier takes the writes of states not in use
    bool usedWrites = false;          // and those of states in use, with inUse
    std::vector<uint64_t> dropped{};  // of `now`, the writable ones that leave unwritten, as `drops` says where given
  };
  [[nodiscard]] Reclaims reclaims(bool inUse, std::span<const uint64_t> kept,
                                  const std::function<bool(uint64_t)> &drops) const;
  // States that reclaims() has looked at, a measure of its work.
  [[nodiscard]] uint64_t reclaimVisits() const noexcept { return reclaimVisits_; }
  // What the state asks of its KV, as the KV cache should have it; none without a state.
  [[nodiscard]] KvCache::StateMarks marks(uint64_t kvBlock) const noexcept;
  // What reclaim() would do. A write that the quota would refuse counts as evicted.
  [[nodiscard]] StateEviction reclaimOutcome(uint64_t kvBlock) const noexcept;
  // Removes an unpinned state from both tiers.
  void evict(uint64_t kvBlock) noexcept;
  // The oldest unpinned disk copy that is redundant or, without `duplicate`, the only copy of a state not in use.
  [[nodiscard]] std::optional<CacheEvictionCandidate>
  diskCandidate(bool duplicate, const std::optional<CacheEvictionCandidate> &after = {}) const noexcept {
    return oldestOf(duplicate ? duplicates_ : diskOnly_, after);
  }
  [[nodiscard]] std::optional<CacheEvictionCandidate> inUseDiskCandidate() const noexcept {
    return inUseOnDisk_.oldest();
  }
  // Makes its disk copy the newest when a request restores through the block; memory's order does not change.
  void refreshCopy(uint64_t kvBlock) noexcept;
  // Only a copy that a RAM copy makes redundant.
  void dropDisk(uint64_t kvBlock);
  // A read of this copy failed: it leaves once unpinned, a RAM copy stays.
  void discardState(uint64_t kvBlock, const CompositeState *state) noexcept;
  // Whatever the block holds leaves once unpinned.
  void invalidate(uint64_t kvBlock) noexcept;
  // Takes back a disk copy that an earlier process left in a persistent tier.
  void adoptDisk(uint64_t kvBlock, std::shared_ptr<const CompositeState> state, uint64_t lastUsed,
                 bool checkpoint);
  // A restored disk copy that has no RAM copy yet.
  [[nodiscard]] bool promotable(uint64_t kvBlock, const CompositeState *source) const noexcept;
  // The state's tail takes the window units it lacks from `units`.
  void promote(uint64_t kvBlock, const CompositeState *source,
               std::shared_ptr<const CompositeState> state, const KvCache::TailUnits &units = {});
  void promotionSkipped() noexcept { ++promotionsSkipped_; }
  [[nodiscard]] uint64_t writingBlock() const noexcept { return pending_ ? pending_->kvBlock : 0; }
  // The write's RAM or quota returns only when it lands.
  [[nodiscard]] bool writing() const noexcept { return pending_.has_value(); }
  [[nodiscard]] bool writing(uint64_t kvBlock) const noexcept { return pending_ && pending_->kvBlock == kvBlock; }
  // RAM that a reclaim can free once the write ahead of need lands.
  [[nodiscard]] uint64_t persistingBytes() const noexcept {
    return pending_ && pending_->source ? pending_->source->bytes() : 0;
  }
  [[nodiscard]] bool pollOffload();
  [[nodiscard]] StateCacheSnapshot snapshot() const noexcept;

private:
  friend class CompositeStateLease;
  friend class StateUse;

  struct Entry {
    std::shared_ptr<const CompositeState> ram;
    std::shared_ptr<const CompositeState> disk;
    uint32_t pins = 0;
    uint64_t lastUsed = 0; // 0 for a spare
    // The last restore through the state; the later of this and lastUsed orders the disk copies.
    uint64_t copyUsed = 0;
    bool checkpoint = false;
    Reply reply = Reply::None;
    bool tail = false;
    // Whether this is its conversation's branch point, else the block of the one it recorded.
    bool branchPoint = false;
    uint64_t branchParent = 0;
    bool invalid = false;
    uint64_t publication = 0;
    RecencyOrder::Node ramNode;
    RecencyOrder::Node diskNode;
    // In the write order of its class while a reclaim could free it only by a write.
    RecencyOrder::Node writeNode;
  };
  struct PendingOffload {
    uint64_t kvBlock;
    // A RAM copy that the write reads in place. Declared before `transfer`, whose destructor drains the write.
    std::shared_ptr<const CompositeState> source;
    std::unique_ptr<StateOffload> transfer;
  };

  [[nodiscard]] static std::optional<CacheEvictionCandidate>
  oldestOf(const RecencyOrder &order, const std::optional<CacheEvictionCandidate> &after) noexcept {
    return after ? order.next(*after) : order.oldest();
  }
  template <class Holds> [[nodiscard]] bool has(uint64_t kvBlock, const Holds &holds) const noexcept {
    const auto found = entries_.find(kvBlock);
    return found != entries_.end() && holds(found->second);
  }
  // A RAM copy that leaves through a write while the tier takes one. An Opportunistic reply never does.
  [[nodiscard]] static bool writer(const Entry &entry) noexcept {
    return entry.ram && !entry.disk && entry.ram->writable() && entry.reply != Reply::Opportunistic;
  }
  // Through the staging buffer, or in place where the claim allows that.
  [[nodiscard]] bool tierTakes(const CompositeState &ram) const noexcept {
    return stagedOnly_ ? ram.canOffload() : ram.canPersist();
  }
  [[nodiscard]] static const std::shared_ptr<const CompositeState> &
  copy(const Entry &entry) noexcept {
    return entry.ram ? entry.ram : entry.disk;
  }
  [[nodiscard]] Entry &entry(uint64_t kvBlock);
  [[nodiscard]] uint64_t nextPublication();
  [[nodiscard]] Entry &entryFor(uint64_t kvBlock);
  // An ordinary publication upgrades a checkpoint, which rolling retirement would else erase.
  [[nodiscard]] Entry &publicationEntry(uint64_t kvBlock, bool checkpoint);
  // Null without staging or quota. makeRoom_ must leave states in RAM alone: reclaim holds the entry it writes.
  [[nodiscard]] std::unique_ptr<StateOffload> startWrite(uint64_t kvBlock, const StateWriter &write,
                                                         bool makeRoom = true, bool ahead = false,
                                                         const KvCache::TailUnits &units = {});
  // Gives the entry the disk copy that the write carries. `source` is the RAM copy it reads in place, or null.
  void beginWrite(uint64_t kvBlock, Entry &entry, std::unique_ptr<StateOffload> transfer,
                  std::shared_ptr<const CompositeState> source);
  // Persistent tier only.
  void labelDisk(uint64_t kvBlock, const Entry &entry) const;
  [[nodiscard]] StateEviction erase(uint64_t kvBlock, bool retirement) noexcept;
  void release(uint64_t kvBlock) noexcept;
  void unuse(uint64_t kvBlock) noexcept;
  [[nodiscard]] std::optional<CompositeStateLease>
  acquireBlock(uint64_t kvBlock);
  // Updates the entry's orders, and tells the KV cache its marks and the resume point.
  void reindex(uint64_t kvBlock, Entry &entry) noexcept;
  [[nodiscard]] bool candidate(uint64_t kvBlock, const Entry &entry) const noexcept;
  [[nodiscard]] KvCache::StateMarks marks(uint64_t kvBlock, const Entry &entry) const noexcept;
  // Tells the KV cache once the resume point has moved.
  void markResumePoint() noexcept;
  void discardRam(uint64_t kvBlock, Entry &entry) noexcept;
  void discardDisk(uint64_t kvBlock, Entry &entry) noexcept;
  // Upgrades a checkpoint, and labels its disk copy with the new class at once.
  void makeOrdinary(uint64_t kvBlock, Entry &entry);
  [[nodiscard]] bool persisting(uint64_t kvBlock) const noexcept {
    return writing(kvBlock) && pending_->source;
  }

  KvCache &kv_;
  CacheRecency &recency_;
  DiskRoom makeRoom_;
  bool persistent_;
  // Set by ClaimScope while a claim is counted or taken.
  mutable bool stagedOnly_ = false;
  mutable bool inRoom_ = false;
  std::function<void()> completion_;
  std::unordered_map<uint64_t, Entry> entries_;
  RecencyOrder ordinary_;
  RecencyOrder checkpoints_;
  RecencyOrder inUse_;
  // Of each class, the writable RAM copies without a disk copy.
  RecencyOrder ordinaryWrites_;
  RecencyOrder checkpointWrites_;
  RecencyOrder inUseWrites_;
  // The resume point the KV cache was last told of.
  uint64_t resumeMarked_ = 0;
  RecencyOrder duplicates_;
  RecencyOrder diskOnly_;
  RecencyOrder inUseOnDisk_;
  // Unfinished requests per block they resume from. A block may leave before its last user; its ID is never reused.
  std::unordered_map<uint64_t, uint32_t> uses_;
  uint64_t inUseEvictions_ = 0;
  uint64_t promotions_ = 0;
  uint64_t promotionsSkipped_ = 0;
  uint64_t bytes_ = 0;
  uint64_t diskBytes_ = 0;
  uint32_t pinnedEntries_ = 0;
  uint64_t publications_ = 0;
  // Adopted disk entries need identities too, but do not count as publications.
  uint64_t publicationSerial_ = 0;
  mutable uint64_t reclaimVisits_ = 0;
  uint64_t evictions_ = 0;
  uint64_t checkpointEntries_ = 0;
  uint64_t checkpointBytes_ = 0;
  uint64_t checkpointRetirements_ = 0;
  uint64_t checkpointEvictions_ = 0;
  uint64_t offloads_ = 0;
  uint64_t offloadBytes_ = 0;
  uint64_t offloadFailures_ = 0;
  uint64_t invalidations_ = 0;
  // Destroyed before entries_: the ticket's disk copy may still be an entry.
  std::optional<PendingOffload> pending_;
};

} // namespace splash::engine
