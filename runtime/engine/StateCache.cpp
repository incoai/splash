#include "engine/StateCache.hpp"

#include "engine/DiskLabels.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace splash::engine {

CompositeStateLease::CompositeStateLease(
    StateCache &owner, uint64_t kvBlock, uint32_t boundary,
    std::shared_ptr<const CompositeState> state) noexcept
    : owner_(&owner), kvBlock_(kvBlock), boundary_(boundary),
      state_(std::move(state)) {}

CompositeStateLease::CompositeStateLease(CompositeStateLease &&other) noexcept
    : owner_(std::exchange(other.owner_, nullptr)),
      kvBlock_(std::exchange(other.kvBlock_, 0)),
      boundary_(std::exchange(other.boundary_, 0)),
      state_(std::move(other.state_)) {}

CompositeStateLease &
CompositeStateLease::operator=(CompositeStateLease &&other) noexcept {
  if (this == &other)
    return *this;
  reset();
  owner_ = std::exchange(other.owner_, nullptr);
  kvBlock_ = std::exchange(other.kvBlock_, 0);
  boundary_ = std::exchange(other.boundary_, 0);
  state_ = std::move(other.state_);
  return *this;
}

CompositeStateLease::~CompositeStateLease() noexcept { reset(); }

void CompositeStateLease::reset() noexcept {
  if (owner_)
    owner_->release(kvBlock_);
  owner_ = nullptr;
  kvBlock_ = 0;
  boundary_ = 0;
  state_.reset();
}

StateUse::StateUse(StateUse &&other) noexcept
    : owner_(std::exchange(other.owner_, nullptr)),
      kvBlock_(std::exchange(other.kvBlock_, 0)) {}

StateUse &StateUse::operator=(StateUse &&other) noexcept {
  if (this == &other)
    return *this;
  reset();
  owner_ = std::exchange(other.owner_, nullptr);
  kvBlock_ = std::exchange(other.kvBlock_, 0);
  return *this;
}

StateUse::~StateUse() noexcept { reset(); }

void StateUse::reset() noexcept {
  if (owner_)
    owner_->unuse(kvBlock_);
  owner_ = nullptr;
  kvBlock_ = 0;
}

std::optional<CompositeStateLease>
StateCache::acquireDeepest(std::span<const uint64_t> kvChain) {
  for (auto block = kvChain.rbegin(); block != kvChain.rend(); ++block) {
    if (auto lease = acquireBlock(*block))
      return lease;
  }
  return std::nullopt;
}

std::optional<CompositeStateLease> StateCache::acquireBlock(uint64_t kvBlock) {
  auto found = entries_.find(kvBlock);
  if (found == entries_.end() || found->second.invalid)
    return std::nullopt;
  Entry &entry = found->second;
  if (!kv_.contains(kvBlock)) {
    throw std::logic_error("composite state outlived its target KV block");
  }
  if (entry.pins == std::numeric_limits<uint32_t>::max()) {
    throw std::overflow_error("composite state pin count overflowed");
  }
  if (!entry.pins && pinnedEntries_ == std::numeric_limits<uint32_t>::max()) {
    throw std::overflow_error("composite state pinned entry count overflowed");
  }
  kv_.retainActive(kvBlock);
  if (!entry.pins)
    ++pinnedEntries_;
  ++entry.pins;
  reindex(kvBlock, entry);
  const uint32_t boundary = kv_.chainLength(kvBlock) * KvCache::pageTokens;
  return CompositeStateLease(*this, kvBlock, boundary, copy(entry));
}

bool StateCache::reuseCompositeState(uint64_t kvBlock, bool checkpoint) {
  return stateResident(kvBlock) && reuseStoredState(kvBlock, checkpoint);
}

bool StateCache::reuseStoredState(uint64_t kvBlock, bool checkpoint) {
  auto found = entries_.find(kvBlock);
  if (found == entries_.end() || found->second.invalid)
    return false;
  if (!kv_.contains(kvBlock)) {
    throw std::logic_error("composite state outlived its target KV block");
  }
  Entry &entry = found->second;
  // A checkpoint's reuse leaves its reply as it was; makeOrdinary clears an ordinary one's.
  if (!checkpoint)
    makeOrdinary(kvBlock, entry);
  if (!entry.pins)
    entry.lastUsed = recency_.next();
  reindex(kvBlock, entry);
  return true;
}

StateUse StateCache::useState(uint64_t kvBlock) {
  if (!kv_.contains(kvBlock)) {
    throw std::invalid_argument("composite state KV block is unknown");
  }
  uint32_t &uses = uses_[kvBlock];
  if (uses == std::numeric_limits<uint32_t>::max())
    throw std::overflow_error("composite state use count overflowed");
  // Recency is set when the last use ends (unuse): until then the class
  // alone keeps the state.
  if (!uses++) {
    if (auto found = entries_.find(kvBlock); found != entries_.end()) {
      kv_.countStateInUse(kvBlock, true);
      makeOrdinary(kvBlock, found->second);
      reindex(kvBlock, found->second);
    }
  }
  return StateUse(*this, kvBlock);
}

void StateCache::unuse(uint64_t kvBlock) noexcept {
  const auto found = uses_.find(kvBlock);
  if (found == uses_.end())
    std::terminate();
  if (--found->second)
    return;
  uses_.erase(found);
  // The block may have left after its state; a state never outlives it.
  if (auto entry = entries_.find(kvBlock); entry != entries_.end()) {
    kv_.countStateInUse(kvBlock, false);
    // The conversation resumes here next: the point becomes the newest of
    // its class, newer than the finished KV tail endRequest released.
    if (!entry->second.pins)
      entry->second.lastUsed = recency_.next();
    reindex(kvBlock, entry->second);
  }
}

void StateCache::publishCompositeState(uint64_t kvBlock,
                                       std::shared_ptr<const CompositeState> state,
                                       bool checkpoint, const KvCache::TailUnits &units) {
  if (!state) {  // a draftless pure-attention lane's state holds only its lengths
    throw std::invalid_argument("composite state payload is empty");
  }
  if (!state->resident())
    throw std::invalid_argument("published state must be in RAM");
  if (!kv_.contains(kvBlock)) {
    throw std::invalid_argument("composite state KV block is unknown");
  }
  if (publications_ == std::numeric_limits<uint64_t>::max())
    throw std::overflow_error("composite state publication count overflowed");
  const uint64_t stateBytes = state->bytes();
  if (bytes_ > std::numeric_limits<uint64_t>::max() - stateBytes) {
    throw std::overflow_error("composite state byte count overflowed");
  }
  // A valid RAM copy is reused instead; a condemned one is taken over.
  if (contains(kvBlock) && stateResident(kvBlock))
    throw std::logic_error("duplicate composite state key");

  Entry &entry = publicationEntry(kvBlock, checkpoint);
  entry.ram = std::move(state);
  kv_.countRamState(kvBlock, true, units);
  bytes_ += stateBytes;
  if (entry.checkpoint)
    checkpointBytes_ += stateBytes;
  if (!entry.pins)
    entry.lastUsed = recency_.next();
  reindex(kvBlock, entry);
  ++publications_;
}

bool StateCache::publishStateToDisk(uint64_t kvBlock, const StateWriter &write,
                                    bool checkpoint, const KvCache::TailUnits &units) {
  if (!kv_.contains(kvBlock)) {
    throw std::invalid_argument("composite state KV block is unknown");
  }
  if (publications_ == std::numeric_limits<uint64_t>::max())
    throw std::overflow_error("composite state publication count overflowed");
  if (contains(kvBlock))
    throw std::logic_error("a block's state is published once; reuse it through reuseStoredState");
  // A checkpoint replaces older copies like any state: it is the only
  // progress a suspended request keeps once the tier is at its limit.
  std::unique_ptr<StateOffload> transfer = startWrite(kvBlock, write, true, false, units);
  if (!transfer)
    return false;
  Entry &entry = publicationEntry(kvBlock, checkpoint);
  beginWrite(kvBlock, entry, std::move(transfer), nullptr);
  if (!entry.pins)
    entry.lastUsed = recency_.next();
  labelDisk(kvBlock, entry);
  reindex(kvBlock, entry);
  ++publications_;
  return true;
}

StateCheckpoint StateCache::checkpointState(uint64_t kvBlock) const noexcept {
  const auto found = entries_.find(kvBlock);
  if (found == entries_.end() || found->second.invalid || !found->second.checkpoint)
    return {};
  return {kvBlock, found->second.publication};
}

bool StateCache::retireCheckpointState(StateCheckpoint checkpoint) noexcept {
  const auto found = entries_.find(checkpoint.kvBlock);
  if (found == entries_.end() || !found->second.checkpoint ||
      found->second.publication != checkpoint.publication)
    return true;
  return erase(checkpoint.kvBlock, true).evicted;
}

void StateCache::markReply(StateCheckpoint checkpoint) noexcept {
  const auto found = entries_.find(checkpoint.kvBlock);
  if (found == entries_.end() || !found->second.checkpoint || found->second.publication != checkpoint.publication)
    return;
  found->second.reply = Reply::Opportunistic;
  // A reclaim no longer writes it: it leaves its order of writes.
  reindex(checkpoint.kvBlock, found->second);
}

void StateCache::keepReply(StateCheckpoint checkpoint) noexcept {
  const auto found = entries_.find(checkpoint.kvBlock);
  if (found == entries_.end() || found->second.publication != checkpoint.publication ||
      found->second.reply != Reply::Opportunistic)
    return;
  found->second.reply = Reply::Kept;
  reindex(checkpoint.kvBlock, found->second);
}

bool StateCache::checkpointPinned(StateCheckpoint checkpoint) const noexcept {
  const auto found = entries_.find(checkpoint.kvBlock);
  return found != entries_.end() && found->second.checkpoint &&
         found->second.publication == checkpoint.publication && found->second.pins;
}

void StateCache::makeOrdinary(uint64_t kvBlock, Entry &entry) {
  kv_.noteState(kvBlock);
  if (!entry.checkpoint)
    return;
  --checkpointEntries_;
  checkpointBytes_ -= entry.ram ? entry.ram->bytes() : 0;
  entry.checkpoint = false;
  entry.reply = Reply::None;
  // A crash before the next clean stop must not leave it a checkpoint the
  // next process retires.
  if (entry.disk && !entry.invalid)
    labelDisk(kvBlock, entry);
}

bool StateCache::contains(uint64_t kvBlock) const noexcept {
  const auto found = entries_.find(kvBlock);
  return found != entries_.end() && !found->second.invalid;
}

uint64_t StateCache::resumePoint() const noexcept {
  // Speculative protection keeps the newest ordinary publication, such as
  // the point of a request that just finished, and a checkpoint only without
  // one: checkpoints can survive cancellation but remain disposable. A state
  // in use needs no such protection: only a claim that reaches InUse takes
  // it (ReclaimClass), after everything else.
  std::optional<CacheEvictionCandidate> newest = ordinary_.newest();
  if (!newest)
    newest = checkpoints_.newest();
  return newest ? newest->id : 0;
}

bool StateCache::ordinary(uint64_t kvBlock) const noexcept {
  const auto found = entries_.find(kvBlock);
  return found != entries_.end() && !found->second.invalid && !found->second.checkpoint;
}

uint64_t StateCache::bytes(uint64_t kvBlock) const noexcept {
  const auto found = entries_.find(kvBlock);
  if (found == entries_.end())
    return 0;
  const auto &state = copy(found->second);
  return state ? state->bytes() : 0;
}

bool StateCache::stateResident(uint64_t kvBlock) const noexcept {
  const auto found = entries_.find(kvBlock);
  return found != entries_.end() && found->second.ram != nullptr;
}

bool StateCache::onDisk(uint64_t kvBlock) const noexcept {
  const auto found = entries_.find(kvBlock);
  return found != entries_.end() && found->second.disk != nullptr;
}

PersistStatus StateCache::persist(uint64_t kvBlock, bool makeRoom) {
  const auto found = entries_.find(kvBlock);
  if (found == entries_.end() || found->second.invalid)
    return PersistStatus::Unneeded;
  Entry &entry = found->second;
  if (entry.disk)
    return writing(kvBlock) ? PersistStatus::Started : PersistStatus::Durable;
  if (pending_)
    return PersistStatus::Busy;
  // The cache asked the write budget first (Cache::persist): a file that
  // takes no write now keeps nothing more.
  if (!entry.ram->canPersist())
    return PersistStatus::Refused;
  std::shared_ptr<const CompositeState> source = entry.ram;
  std::unique_ptr<StateOffload> transfer =
      startWrite(kvBlock, [&source](std::function<void()> done) {
        return source->persist(std::move(done));
      }, makeRoom, true);
  if (!transfer)
    return PersistStatus::Refused;
  beginWrite(kvBlock, entry, std::move(transfer), std::move(source));
  labelDisk(kvBlock, entry);
  reindex(kvBlock, entry);
  return PersistStatus::Started;
}

void StateCache::relabel() const {
  for (const auto &[kvBlock, entry] : entries_)
    if (entry.disk && !entry.invalid)
      labelDisk(kvBlock, entry);
}

std::optional<CacheEvictionCandidate>
StateCache::oldestOf(const RecencyOrder &order, const std::optional<CacheEvictionCandidate> &after) noexcept {
  return after ? order.next(*after) : order.oldest();
}

std::optional<CacheEvictionCandidate>
StateCache::checkpointCandidate(const std::optional<CacheEvictionCandidate> &after) const noexcept {
  return oldestOf(checkpoints_, after);
}

std::optional<CacheEvictionCandidate>
StateCache::ordinaryCandidate(const std::optional<CacheEvictionCandidate> &after) const noexcept {
  return oldestOf(ordinary_, after);
}

std::optional<CacheEvictionCandidate>
StateCache::inUseCandidate(const std::optional<CacheEvictionCandidate> &after) const noexcept {
  return oldestOf(inUse_, after);
}

std::optional<CacheEvictionCandidate>
StateCache::newestCandidate(bool checkpoint, const std::optional<CacheEvictionCandidate> &before) const noexcept {
  const RecencyOrder &order = checkpoint ? checkpoints_ : ordinary_;
  return before ? order.previous(*before) : order.newest();
}

StateCache::Order StateCache::orderOf(uint64_t kvBlock) const noexcept {
  const auto found = entries_.find(kvBlock);
  if (found == entries_.end() || inUse(kvBlock))
    return Order::None;
  const Entry &target = found->second;
  if (candidate(kvBlock, target))
    return Order::Ram;
  return target.disk && !target.ram && !writing(kvBlock) && !target.pins && !target.invalid ? Order::DiskOnly
                                                                                            : Order::None;
}

std::optional<CacheEvictionCandidate>
StateCache::diskCandidate(bool duplicate, const std::optional<CacheEvictionCandidate> &after) const noexcept {
  return oldestOf(duplicate ? duplicates_ : diskOnly_, after);
}

void StateCache::refreshCopy(uint64_t kvBlock) noexcept {
  const auto found = entries_.find(kvBlock);
  if (found == entries_.end() || !found->second.disk)
    return;
  Entry &target = found->second;
  target.copyUsed = recency_.next();
  // Its place in the order of disk copies, the only one that reads it.
  if (!writing(kvBlock) && !target.pins && !target.invalid) {
    RecencyOrder &order = target.ram && target.ram->bytes() ? duplicates_ : inUse(kvBlock) ? inUseOnDisk_ : diskOnly_;
    RecencyOrder::unlink(target.diskNode);
    order.link(target.diskNode, target.copyUsed, kvBlock);
  }
}

std::optional<CacheEvictionCandidate> StateCache::inUseDiskCandidate() const noexcept {
  return inUseOnDisk_.oldest();
}

StateEviction StateCache::reclaim(uint64_t kvBlock) {
  auto found = entries_.find(kvBlock);
  if (found == entries_.end() || found->second.pins || !found->second.ram)
    throw std::logic_error("state eviction candidate became pinned");
  Entry &entry = found->second;
  // A write in flight reads this RAM copy: it frees nothing until it lands.
  if (persisting(kvBlock))
    return {false, true};
  // One write at a time, of a class the tier takes now.
  const bool writable = reclaimWrites(kvBlock);
  if (writable && pending_)
    return {false, true};
  if (writable) {
    if (auto transfer = startWrite(kvBlock, [state = entry.ram](std::function<void()> done) {
          return state->offload(std::move(done));
        })) {
      beginWrite(kvBlock, entry, std::move(transfer), nullptr);
      labelDisk(kvBlock, entry);
    }
  }
  if (!entry.disk)
    return erase(kvBlock, false);
  // A write reads its own copy, so the RAM copy is free at once.
  discardRam(kvBlock, entry);
  reindex(kvBlock, entry);
  return {true};
}

bool StateCache::reclaimable(uint64_t kvBlock) const noexcept {
  const auto found = entries_.find(kvBlock);
  return found != entries_.end() && found->second.ram && !found->second.pins && !found->second.invalid;
}

bool StateCache::pinned(uint64_t kvBlock) const noexcept {
  const auto found = entries_.find(kvBlock);
  return found != entries_.end() && found->second.pins;
}

std::vector<uint64_t> StateCache::blocksInUse() const {
  std::vector<uint64_t> blocks;
  blocks.reserve(uses_.size());
  for (const auto &[block, _] : uses_)
    blocks.push_back(block);
  return blocks;
}

std::vector<uint64_t> StateCache::pinnedBlocks() const {
  std::vector<uint64_t> blocks;
  if (!pinnedEntries_)
    return blocks;
  for (const auto &[block, entry] : entries_)
    if (entry.pins)
      blocks.push_back(block);
  return blocks;
}

uint64_t StateCache::lastUsed(uint64_t kvBlock) const noexcept {
  const auto found = entries_.find(kvBlock);
  return found == entries_.end() ? 0 : found->second.lastUsed;
}

bool StateCache::reclaimWrites(uint64_t kvBlock) const noexcept {
  const auto found = entries_.find(kvBlock);
  return found != entries_.end() && writer(found->second) && found->second.ram->canOffload();
}

bool StateCache::takesWrite(bool inUse) const noexcept {
  std::optional<CacheEvictionCandidate> oldest = inUse ? inUseWrites_.oldest() : checkpointWrites_.oldest();
  if (!oldest && !inUse)
    oldest = ordinaryWrites_.oldest();
  const auto found = oldest ? entries_.find(oldest->id) : entries_.end();
  return found != entries_.end() && found->second.ram->canOffload();
}

StateCache::Reclaims StateCache::reclaims(bool inUse, std::span<const uint64_t> kept) const {
  Reclaims result{.writes = takesWrite(false), .usedWrites = inUse && takesWrite(true)};
  std::vector<uint64_t> keeps(kept.begin(), kept.end());
  std::ranges::sort(keeps);
  keeps.erase(std::ranges::unique(keeps).begin(), keeps.end());
  auto candidates = static_cast<uint32_t>(checkpoints_.size() + ordinary_.size() + (inUse ? inUse_.size() : 0));
  auto writers = static_cast<uint32_t>((result.writes ? checkpointWrites_.size() + ordinaryWrites_.size() : 0) +
                                       (result.usedWrites ? inUseWrites_.size() : 0));
  for (const uint64_t kvBlock : keeps) {
    ++reclaimVisits_;
    const auto found = entries_.find(kvBlock);
    if (found == entries_.end() || !candidate(kvBlock, found->second) || this->inUse(kvBlock))
      continue;
    --candidates;
    writers -= result.writes && writer(found->second) ? 1 : 0;
  }
  // The walk's order: checkpoints, ordinary states, states in use.
  if (!pending_ && writers) {
    for (const RecencyOrder *order : {&checkpointWrites_, &ordinaryWrites_, &inUseWrites_}) {
      if (order == &inUseWrites_ ? !result.usedWrites : !result.writes)
        continue;
      for (auto state = order->oldest(); state && !result.staged; state = order->next(*state)) {
        ++reclaimVisits_;
        if (order == &inUseWrites_ || !std::ranges::binary_search(keeps, state->id))
          result.staged = state->id;
      }
      if (result.staged)
        break;
    }
  }
  result.now = candidates - writers;
  result.later = writers - (result.staged ? 1 : 0);
  return result;
}

KvCache::StateMarks StateCache::marks(uint64_t kvBlock) const noexcept {
  const auto found = entries_.find(kvBlock);
  return found == entries_.end() ? KvCache::StateMarks{} : marks(kvBlock, found->second);
}

bool StateCache::candidate(uint64_t kvBlock, const Entry &target) const noexcept {
  return !target.pins && !target.invalid && target.ram && !persisting(kvBlock);
}

KvCache::StateMarks StateCache::marks(uint64_t kvBlock, const Entry &target) const noexcept {
  using Keep = KvCache::Keep;
  const bool used = target.pins || (inUse(kvBlock) && !target.invalid);
  // A RAM copy a reclaim may take without a disk copy leaves through a write
  // where the tier can take one, and else with no copy: in neither case
  // does it need its KV as it is.
  const bool leaves = candidate(kvBlock, target) && !target.disk;
  KvCache::Keeps keeps = used ? KvCache::keepBit(Keep::Used) : 0;
  if (leaves && writer(target))
    keeps |= KvCache::keepBit(used ? Keep::UsedWriter : Keep::Writer);
  return {.keeps = keeps, .needed = !leaves, .candidate = candidate(kvBlock, target)};
}

void StateCache::markResumePoint() noexcept {
  const uint64_t point = resumePoint();
  if (point != resumeMarked_)
    kv_.moveResumePoint(std::exchange(resumeMarked_, point), point);
}

StateEviction StateCache::reclaimOutcome(uint64_t kvBlock) const noexcept {
  // As reclaim() decides it.
  if (persisting(kvBlock) || (reclaimWrites(kvBlock) && pending_))
    return {false, true};
  return {true};
}

void StateCache::evict(uint64_t kvBlock) noexcept {
  static_cast<void>(erase(kvBlock, false));
}

void StateCache::dropDisk(uint64_t kvBlock) {
  Entry &target = entry(kvBlock);
  if (!target.ram || !target.disk)
    throw std::logic_error("only a redundant disk copy is dropped");
  if (writing(kvBlock))
    throw std::logic_error("a disk copy being written cannot be dropped");
  discardDisk(kvBlock, target);
  reindex(kvBlock, target);
}

void StateCache::discardState(uint64_t kvBlock, const CompositeState *state) noexcept {
  auto found = entries_.find(kvBlock);
  if (found == entries_.end() || found->second.invalid)
    return;
  Entry &target = found->second;
  if (target.ram && target.disk.get() == state) {
    // The RAM copy stands; only the copy that failed to read leaves.
    discardDisk(kvBlock, target);
    ++invalidations_;
    reindex(kvBlock, target);
    return;
  }
  if (copy(target).get() != state)
    return;
  target.invalid = true;
  ++invalidations_;
  reindex(kvBlock, target);
  evict(kvBlock);
}

void StateCache::invalidate(uint64_t kvBlock) noexcept {
  const auto found = entries_.find(kvBlock);
  if (found != entries_.end())
    discardState(kvBlock, copy(found->second).get());
}

void StateCache::adoptDisk(uint64_t kvBlock, std::shared_ptr<const CompositeState> state,
                           uint64_t lastUsed, bool checkpoint) {
  if (!state || state->resident())
    throw std::invalid_argument("an adopted composite state is a disk copy");
  if (!kv_.contains(kvBlock) || entries_.contains(kvBlock))
    throw std::invalid_argument("adopted composite state has no block of its own");
  Entry &entry = entryFor(kvBlock);
  if (checkpoint) {
    entry.checkpoint = true;
    ++checkpointEntries_;
  } else {
    kv_.noteState(kvBlock);
  }
  entry.disk = std::move(state);
  diskBytes_ += entry.disk->bytes();
  kv_.countDiskState(kvBlock, true);
  entry.lastUsed = lastUsed;
  reindex(kvBlock, entry);
}

bool StateCache::promotable(uint64_t kvBlock, const CompositeState *source) const noexcept {
  const auto found = entries_.find(kvBlock);
  return found != entries_.end() && !found->second.invalid && !found->second.ram &&
         found->second.disk.get() == source;
}

void StateCache::promote(uint64_t kvBlock, const CompositeState *source,
                         std::shared_ptr<const CompositeState> state, const KvCache::TailUnits &units) {
  if (!promotable(kvBlock, source))
    return;
  if (!state || state->bytes() != source->bytes() || !state->resident())
    throw std::invalid_argument("invalid promoted state");
  if (state->bytes() > std::numeric_limits<uint64_t>::max() - bytes_)
    throw std::overflow_error("promoted state byte count overflowed");
  Entry &target = entry(kvBlock);
  target.ram = std::move(state);
  kv_.countRamState(kvBlock, true, units);
  bytes_ += target.ram->bytes();
  if (target.checkpoint)
    checkpointBytes_ += target.ram->bytes();
  reindex(kvBlock, target);
  ++promotions_;
}

bool StateCache::pollOffload() {
  if (!pending_ || !pending_->transfer->ready())
    return false;
  PendingOffload done = std::move(*pending_);
  pending_.reset();
  const bool written = done.transfer->finish();
  // A failure counts even when its entry left or changed meanwhile.
  if (!written)
    ++offloadFailures_;
  auto found = entries_.find(done.kvBlock);
  if (found == entries_.end())
    return true;
  Entry &target = found->second;
  if (target.disk == done.transfer->state()) {
    if (!written)
      discardDisk(done.kvBlock, target);
    if (!target.ram && !target.disk) {
      // Nothing is left of the state; a pinned reader releases it, and a
      // publication meanwhile takes the entry over.
      target.invalid = true;
      reindex(done.kvBlock, target);
      evict(done.kvBlock);
      return true;
    }
  }
  reindex(done.kvBlock, target);
  return true;
}

StateEviction StateCache::erase(uint64_t kvBlock, bool retirement) noexcept {
  auto found = entries_.find(kvBlock);
  if (found == entries_.end() || found->second.pins)
    return {};
  Entry &target = found->second;
  const uint64_t reclaimed = target.ram ? target.ram->bytes() : 0;
  const bool disk = target.disk != nullptr;
  bytes_ -= reclaimed;
  if (disk)
    diskBytes_ -= target.disk->bytes();
  if (target.checkpoint) {
    --checkpointEntries_;
    checkpointBytes_ -= reclaimed;
    if (!retirement)
      ++checkpointEvictions_;
  }
  // A copy that failed is not the protection giving way.
  if (!target.invalid && inUse(kvBlock))
    ++inUseEvictions_;
  RecencyOrder::unlink(target.ramNode);
  RecencyOrder::unlink(target.diskNode);
  RecencyOrder::unlink(target.writeNode);
  const bool ram = target.ram != nullptr;
  entries_.erase(found);
  kv_.setStateMarks(kvBlock, {}, false);
  kv_.historyChanged(kvBlock, KvCache::Change::State);
  markResumePoint();
  if (ram)
    kv_.countRamState(kvBlock, false);
  kv_.countState(kvBlock, false, inUse(kvBlock));
  if (disk)
    kv_.countDiskState(kvBlock, false);
  if (retirement)
    ++checkpointRetirements_;
  else
    ++evictions_;
  return {true};
}

StateCacheSnapshot StateCache::snapshot() const noexcept {
  StateCacheSnapshot result;
  result.entries = static_cast<uint32_t>(std::min<uint64_t>(
      entries_.size(), std::numeric_limits<uint32_t>::max()));
  result.pinned = pinnedEntries_;
  result.bytes = bytes_;
  result.diskBytes = diskBytes_;
  result.offloads = offloads_;
  result.offloadBytes = offloadBytes_;
  result.offloadFailures = offloadFailures_;
  result.invalidations = invalidations_;
  result.promotions = promotions_;
  result.promotionsSkipped = promotionsSkipped_;
  result.publications = publications_;
  result.evictions = evictions_;
  result.inUse = static_cast<uint32_t>(
      std::min<uint64_t>(uses_.size(), std::numeric_limits<uint32_t>::max()));
  result.inUseEvictions = inUseEvictions_;
  result.checkpointEntries = static_cast<uint32_t>(std::min<uint64_t>(
      checkpointEntries_, std::numeric_limits<uint32_t>::max()));
  result.checkpointBytes = checkpointBytes_;
  result.checkpointRetirements = checkpointRetirements_;
  result.checkpointEvictions = checkpointEvictions_;
  return result;
}

void StateCache::release(uint64_t kvBlock) noexcept {
  auto found = entries_.find(kvBlock);
  if (found == entries_.end() || !found->second.pins)
    std::terminate();
  Entry &target = found->second;
  --target.pins;
  if (!target.pins) {
    if (!pinnedEntries_)
      std::terminate();
    --pinnedEntries_;
    target.lastUsed = recency_.next();
    reindex(kvBlock, target);
    if (target.invalid)
      evict(kvBlock);
  }
  kv_.releaseActive(kvBlock);
}

StateCache::Entry &StateCache::entry(uint64_t kvBlock) {
  auto found = entries_.find(kvBlock);
  if (found == entries_.end())
    throw std::out_of_range("unknown composite state");
  return found->second;
}

uint64_t StateCache::nextPublication() {
  if (publicationSerial_ == std::numeric_limits<uint64_t>::max())
    throw std::overflow_error("composite state publication identity overflowed");
  return ++publicationSerial_;
}

StateCache::Entry &StateCache::entryFor(uint64_t kvBlock) {
  auto found = entries_.find(kvBlock);
  if (found != entries_.end())
    return found->second;
  Entry fresh;
  fresh.ramNode = RecencyOrder::allocate();
  fresh.diskNode = RecencyOrder::allocate();
  fresh.writeNode = RecencyOrder::allocate();
  fresh.publication = nextPublication();
  Entry &placed = entries_.emplace(kvBlock, std::move(fresh)).first->second;
  try {
    kv_.countState(kvBlock, true, inUse(kvBlock));
  } catch (...) {
    entries_.erase(kvBlock);
    throw;
  }
  reindex(kvBlock, placed);
  return placed;
}

StateCache::Entry &StateCache::publicationEntry(uint64_t kvBlock, bool checkpoint) {
  const bool fresh = !entries_.contains(kvBlock);
  Entry &entry = entryFor(kvBlock);
  // A condemned entry gives up whatever copies it still holds; its readers
  // keep their own handle to them.
  if (entry.invalid) {
    const uint64_t publication = nextPublication();
    discardRam(kvBlock, entry);
    discardDisk(kvBlock, entry);
    // Readers still pin this entry. Their checkpoint handles must not
    // retire the new publication, nor does it inherit a reply's priority.
    entry.publication = publication;
    entry.reply = Reply::None;
    entry.invalid = false;
  }
  const bool disposable = checkpoint && !inUse(kvBlock);
  if (fresh && disposable) {
    entry.checkpoint = true;
    ++checkpointEntries_;
  }
  if (!disposable)
    makeOrdinary(kvBlock, entry);
  return entry;
}

std::unique_ptr<StateOffload> StateCache::startWrite(uint64_t kvBlock, const StateWriter &write,
                                                     bool makeRoom, bool ahead, const KvCache::TailUnits &units) {
  if (pending_)
    return {};
  // A publication at a used block is in use before its entry exists.
  const bool used = inUse(kvBlock);
  // The copy counts from the first attempt: making room for it gives up
  // none of the KV copies it restores through.
  kv_.countDiskState(kvBlock, true, units);
  std::unique_ptr<StateOffload> transfer = write(completion_);
  // The write is worth its point: an entry's last use, a new publication's
  // now, newer than any point.
  const auto found = entries_.find(kvBlock);
  const uint64_t worth = found != entries_.end() ? found->second.lastUsed : std::numeric_limits<uint64_t>::max();
  while (!transfer && makeRoom && makeRoom_(kvBlock, used, ahead, worth))
    transfer = write(completion_);
  if (!transfer)
    kv_.countDiskState(kvBlock, false);
  return transfer;
}

void StateCache::beginWrite(uint64_t kvBlock, Entry &target,
                            std::unique_ptr<StateOffload> transfer,
                            std::shared_ptr<const CompositeState> source) {
  target.disk = transfer->state();
  diskBytes_ += target.disk->bytes();
  pending_.emplace(PendingOffload{kvBlock, std::move(source), std::move(transfer)});
  ++offloads_;
  offloadBytes_ += target.disk->bytes();
}

void StateCache::labelDisk(uint64_t kvBlock, const Entry &target) const {
  if (!persistent_)
    return;
  target.disk->label(encodeLabel(StateLabel{
      kvBlock, target.lastUsed, kv_.chainLength(kvBlock) * KvCache::pageTokens,
      target.checkpoint ? 1u : 0u}));
}

// RAM copies wait for eviction in one order per class: checkpoints,
// ordinary states, states in use, those a reclaim writes (writer) in an
// order of the class's writes too. Disk copies wait for replacement as
// redundant copies or as the only copy, of a state in use or not: a RAM copy
// of no bytes (a draftless Gemma 4's lengths) costs memory nothing, so its
// disk copy counts as the only one. A pinned
// or invalid entry, a copy being written, or a RAM copy a write reads, is in
// no order.
void StateCache::reindex(uint64_t kvBlock, Entry &target) noexcept {
  RecencyOrder::unlink(target.ramNode);
  RecencyOrder::unlink(target.diskNode);
  RecencyOrder::unlink(target.writeNode);
  const bool used = inUse(kvBlock);
  if (candidate(kvBlock, target)) {
    (used ? inUse_ : target.checkpoint ? checkpoints_ : ordinary_).link(target.ramNode, target.lastUsed, kvBlock);
    if (writer(target))
      (used ? inUseWrites_ : target.checkpoint ? checkpointWrites_ : ordinaryWrites_)
          .link(target.writeNode, target.lastUsed, kvBlock);
  }
  if (target.disk && !writing(kvBlock) && !target.pins && !target.invalid)
    (target.ram && target.ram->bytes() ? duplicates_ : used ? inUseOnDisk_ : diskOnly_)
        .link(target.diskNode, std::max(target.lastUsed, target.copyUsed), kvBlock);
  kv_.setStateMarks(kvBlock, marks(kvBlock, target), target.ram != nullptr);
  // Every change of an entry ends here or in erase(): its class, its
  // copies, its write (Cache::superseded reads them).
  kv_.historyChanged(kvBlock, KvCache::Change::State);
  markResumePoint();
}

void StateCache::discardRam(uint64_t kvBlock, Entry &target) noexcept {
  if (!target.ram)
    return;
  const uint64_t released = target.ram->bytes();
  bytes_ -= released;
  if (target.checkpoint)
    checkpointBytes_ -= released;
  target.ram.reset();
  kv_.countRamState(kvBlock, false);
}

void StateCache::discardDisk(uint64_t kvBlock, Entry &target) noexcept {
  if (!target.disk)
    return;
  diskBytes_ -= target.disk->bytes();
  target.disk.reset();
  kv_.countDiskState(kvBlock, false);
}

} // namespace splash::engine
