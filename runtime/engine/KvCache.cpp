#include "engine/KvCache.hpp"

#include <algorithm>
#include <bit>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace splash::engine {
namespace {

uint64_t mix(uint64_t hash, uint64_t value) noexcept {
  hash ^= value + 0x9e3779b97f4a7c15ULL + (hash << 6) + (hash >> 2);
  return hash;
}

uint64_t indexHash(uint64_t parentHash, std::span<const uint32_t> tokens,
                   BlockIdentity identity) noexcept {
  uint64_t hash = mix(0x6a09e667f3bcc909ULL, parentHash);
  for (uint32_t token : tokens)
    hash = mix(hash, token);
  hash = mix(hash, identity.lo);
  hash = mix(hash, identity.hi);
  return hash;
}

} // namespace

BlockIdentity blockImageIdentity(uint64_t blockBegin, uint32_t blockTokens,
                                 std::span<const ImageSpan> spans) noexcept {
  BlockIdentity identity;
  const uint64_t blockEnd = blockBegin + blockTokens;
  for (const ImageSpan &span : spans) {
    if (span.offset >= blockEnd)
      break;
    if (span.end() <= blockBegin)
      continue;
    // Two independently seeded chains give 128 bits.
    uint64_t lo = identity.lo ? identity.lo : 0x243f6a8885a308d3ULL;
    uint64_t hi = identity.hi ? identity.hi : 0x13198a2e03707344ULL;
    for (uint64_t value :
         {span.digestLo, span.digestHi,
          (uint64_t{span.gridHeight} << 32) | span.gridWidth,
          (uint64_t{span.offset} << 32) | span.tokens, blockBegin}) {
      lo = mix(lo, value);
      hi = mix(hi, ~value);
    }
    // An image's own size, where its grid pads past it, must match how the model's image cache keys it.
    if (const uint64_t content = (uint64_t{span.contentHeight} << 32) | span.contentWidth)
      lo = mix(lo, content), hi = mix(hi, ~content);
    // A video group's frames and pool, where they differ from an image's.
    if (span.frames != 1)
      lo = mix(lo, (uint64_t{span.frames} << 32) | span.pool), hi = mix(hi, ~((uint64_t{span.frames} << 32) | span.pool));
    identity = {lo, hi};
  }
  return identity;
}

BlockIdentity blockIdentity(uint64_t blockBegin, uint32_t blockTokens,
                            std::span<const ImageSpan> spans, CacheSalt salt) noexcept {
  BlockIdentity identity = blockImageIdentity(blockBegin, blockTokens, spans);
  if (blockBegin || salt == CacheSalt{})
    return identity;
  // The seeds must be the image chains'.
  uint64_t lo = identity.lo ? identity.lo : 0x243f6a8885a308d3ULL;
  uint64_t hi = identity.hi ? identity.hi : 0x13198a2e03707344ULL;
  for (uint64_t value : {salt.lo, salt.hi}) {
    lo = mix(lo, value);
    hi = mix(hi, ~value);
  }
  return {lo, hi};
}

KvCache::~KvCache() noexcept {
  pool_.observeActivity({});
  for (const auto &[_, entry] : blocks_) {
    if (entry.page == noPage)
      continue;
    try {
      disown(entry.page, entry.window);
    } catch (...) {
      std::terminate();
    }
  }
}

void KvCache::own(uint32_t page, std::span<const uint32_t> window) {
  if (!window.empty() && window.size() != unitPages_)
    throw std::invalid_argument("a KV cache block's window unit has " + std::to_string(unitPages_) + " pages");
  for (const uint32_t each : window)
    if (each >= pool_.pageCount() || blockOnPage_[each])
      throw std::logic_error("KV cache window page is out of range or holds a block");
  pool_.retainPage(page, true);
  for (const uint32_t each : window)
    pool_.retainPage(each, true);
}

void KvCache::disown(uint32_t page, std::span<const uint32_t> window) {
  pool_.releasePage(page, true);
  for (const uint32_t each : window)
    pool_.releasePage(each, true);
}

std::vector<uint32_t> KvCache::pages(uint64_t blockId) const {
  const Block &entry = block(blockId);
  std::vector<uint32_t> result{entry.page};
  result.insert(result.end(), entry.window.begin(), entry.window.end());
  return result;
}

std::optional<KvCache::BlockMatch>
KvCache::find(uint64_t parentBlock, std::span<const uint32_t> tokens,
              BlockIdentity identity) const {
  if (tokens.size() != pageTokens) {
    return std::nullopt;
  }
  uint64_t parentHash = 0;
  if (parentBlock) {
    const auto parent = blocks_.find(parentBlock);
    if (parent == blocks_.end())
      return std::nullopt;
    parentHash = parent->second.indexHash;
  }
  return find(parentBlock, tokens, identity, parentHash);
}

std::optional<KvCache::BlockMatch>
KvCache::find(uint64_t parentBlock, std::span<const uint32_t> tokens,
              BlockIdentity identity, uint64_t parentIndexHash) const {
  if (tokens.size() != pageTokens) {
    return std::nullopt;
  }
  const uint64_t hash = indexHash(parentIndexHash, tokens, identity);
  const auto [first, last] = index_.equal_range(hash);
  for (auto candidate = first; candidate != last; ++candidate) {
    const Block &entry = block(candidate->second);
    // Hashes filter candidates; equality requires the complete key.
    if (!entry.poisoned && entry.parent == parentBlock && entry.identity == identity &&
        std::equal(entry.tokens.begin(), entry.tokens.end(), tokens.begin())) {
      return BlockMatch{entry.id, entry.page, entry.indexHash};
    }
  }
  return std::nullopt;
}

KvCache::Block &KvCache::insertBlock(uint64_t id, const Block *above, std::span<const uint32_t> tokens,
                                      BlockIdentity identity, uint32_t page) {
  Block entry;
  entry.id = id;
  entry.parent = above ? above->id : 0;
  entry.indexHash = indexHash(above ? above->indexHash : 0, tokens, identity);
  std::copy(tokens.begin(), tokens.end(), entry.tokens.begin());
  entry.identity = identity;
  entry.depth = above ? above->depth + 1 : 1;
  // The writer keeps its window unit: a new block has no tail holders.
  if (page != noPage) own(page, {});
  auto [position, unique] = blocks_.emplace(id, std::move(entry));
  if (!unique)
    throw std::logic_error("duplicate KV cache block id");
  index_.emplace(position->second.indexHash, id);
  return position->second;
}

void KvCache::linkParent(Block &child, Block *above) {
  if (!above) return;
  Block &parent = *above;
  ++parent.children;
  if (child.page != noPage) ++parent.residentChildren;
  if (parent.firstChild)
    block(parent.firstChild).previousSibling = child.id;
  child.nextSibling = std::exchange(parent.firstChild, child.id);
  reindex(parent);
  if (child.page != noPage) historyChanged(child.parent);
}

KvCache::BlockMatch KvCache::insert(uint64_t parentBlock,
                                    std::span<const uint32_t> tokens,
                                    uint32_t physicalPage,
                                    BlockIdentity identity,
                                    std::span<const uint32_t> window) {
  if (tokens.size() != pageTokens) {
    throw std::invalid_argument("KV cache block must contain one full page");
  }
  if (physicalPage >= pool_.pageCount()) {
    throw std::out_of_range("KV cache physical page is out of range");
  }
  // One parent find serves the match below and, on a miss, the checks and
  // links: its hash threads the find without another parent lookup, and
  // the block pointer stays valid across
  // the emplace (unordered_map elements do not move on rehash).
  const auto parentFound = parentBlock ? blocks_.find(parentBlock) : blocks_.end();
  Block *const parentPtr = parentFound != blocks_.end() ? &parentFound->second : nullptr;
  const uint64_t parentHash = parentPtr ? parentPtr->indexHash : 0;
  if (auto existing = find(parentBlock, tokens, identity, parentHash)) {
    BlockMatch result{existing->id, existing->physicalPage, existing->indexHash};
    Block &found = block(existing->id);
    if (existing->physicalPage == noPage) {
      adoptPage(existing->id, physicalPage);
      // A restore point's chain may need that copy, so it stays; the block spills once its own page has one.
      Block &adopted = block(existing->id);
      setForeignCopy(adopted, true);
      reindex(adopted);
      result.physicalPage = physicalPage;
    } else if (found.transfer == Transfer::Filling) {
      // The page is still being filled, so the writer keeps its own copy.
      result.physicalPage = physicalPage;
    } else if (windowPages_) {
      // K/V of two commands can differ in the last bits and a window must not mix them: the block takes the writer's.
      if (found.transfer == Transfer::None)
        upgrade(found, physicalPage, window);
      result.physicalPage = physicalPage;
    }
    return result;
  }
  if (parentBlock && !parentPtr) {
    throw std::invalid_argument("KV cache parent block is unknown");
  }
  if (parentPtr && parentPtr->page == noPage) {
    throw std::logic_error("KV cache parent block has no page");
  }
  if (parentPtr &&
      parentPtr->children == std::numeric_limits<uint32_t>::max()) {
    throw std::overflow_error("KV cache child count overflowed");
  }
  if (!nextBlockId_ || nextBlockId_ == std::numeric_limits<uint64_t>::max()) {
    throw std::overflow_error("KV cache block ids exhausted");
  }
  if (blockOnPage_[physicalPage])
    throw std::logic_error("KV cache page already holds a block");

  Block &placed = insertBlock(nextBlockId_, parentPtr, tokens, identity, physicalPage);
  const uint64_t id = nextBlockId_++;
  placeOnPage(placed, physicalPage);
  linkParent(placed, parentPtr);
  placed.lastUsed = recency_.next();
  reindex(placed);
  ++generation_;
  return {id, physicalPage, placed.indexHash};
}

bool KvCache::adoptDiskBlock(uint64_t blockId, uint64_t parentBlock,
                             std::span<const uint32_t> tokens, BlockIdentity identity,
                             std::shared_ptr<model::KvDiskSlot> slot, uint64_t lastUsed) {
  if (!blockId || blockId == std::numeric_limits<uint64_t>::max() || blocks_.contains(blockId) ||
      tokens.size() != pageTokens || !slot)
    throw std::invalid_argument("invalid adopted KV cache block");
  // One parent find, as in insert(): its hash threads the duplicate check
  // and the new block's own hash.
  const auto parentFound = parentBlock ? blocks_.find(parentBlock) : blocks_.end();
  Block *const parentPtr = parentFound != blocks_.end() ? &parentFound->second : nullptr;
  if (parentBlock && !parentPtr)
    throw std::invalid_argument("adopted KV cache block's parent is unknown");
  if (find(parentBlock, tokens, identity, parentPtr ? parentPtr->indexHash : 0))
    return false;
  if (parentPtr && parentPtr->children == std::numeric_limits<uint32_t>::max())
    throw std::overflow_error("KV cache child count overflowed");
  Block &placed = insertBlock(blockId, parentPtr, tokens, identity);
  placed.lastUsed = lastUsed;
  giveDiskCopy(placed, std::move(slot));
  linkParent(placed, parentPtr);
  nextBlockId_ = std::max(nextBlockId_, blockId + 1);
  reindex(placed);
  ++generation_;
  return true;
}

void KvCache::continueIdsAfter(uint64_t blockId) noexcept {
  if (blockId != std::numeric_limits<uint64_t>::max())
    nextBlockId_ = std::max(nextBlockId_, blockId + 1);
}

KvCache::Key KvCache::key(uint64_t blockId) const {
  const Block &entry = block(blockId);
  return {entry.parent, entry.tokens, entry.identity};
}

std::vector<uint64_t> KvCache::children(uint64_t blockId) const {
  std::vector<uint64_t> result;
  result.reserve(block(blockId).children);
  for (uint64_t child = block(blockId).firstChild; child; child = block(child).nextSibling)
    result.push_back(child);
  return result;
}

void KvCache::retainActive(uint64_t blockId) {
  Block &entry = block(blockId);
  if (entry.activeUsers == std::numeric_limits<uint32_t>::max()) {
    throw std::overflow_error("KV cache active user count overflowed");
  }
  ++entry.activeUsers;
  entry.lastUsed = recency_.next();
  reindex(entry);
}

void KvCache::releaseActive(uint64_t blockId) noexcept {
  auto found = blocks_.find(blockId);
  if (found == blocks_.end() || !found->second.activeUsers)
    std::terminate();
  Block &entry = found->second;
  --entry.activeUsers;
  // A released leaf is the newest; a parent keeps the recency its children pass on.
  if (!entry.activeUsers && !entry.children)
    entry.lastUsed = recency_.next();
  reindex(entry);
  erasePoisonedLeaf(blockId);
}

void KvCache::refreshCopies(std::span<const uint64_t> chain) noexcept {
  for (const uint64_t id : chain) {
    Block &entry = block(id);
    if (!entry.slot)
      continue;
    entry.copyUsed = recency_.next();
    // Only the copy orders' keys moved.
    reindexCopiesOnly(entry);
  }
}

void KvCache::touch(uint64_t blockId) noexcept {
  Block &entry = block(blockId);
  entry.lastUsed = recency_.next();
  // Only recency keys moved, which no reason to keep a block reads.
  reindexOrdersOnly(entry);
}

KvCache::Chain KvCache::chain(uint64_t blockId) const {
  const uint32_t depth = chainLength(blockId);
  Chain result;
  result.blocks.resize(depth);
  result.pages.resize(depth);
  for (uint32_t index = depth; index > 0; --index) {
    const Block &entry = block(blockId);
    result.blocks[index - 1] = entry.id;
    result.pages[index - 1] = entry.page;
    blockId = entry.parent;
  }
  if (blockId)
    throw std::logic_error("KV cache chain exceeds its depth");
  return result;
}

bool KvCache::contains(uint64_t blockId) const noexcept {
  return blocks_.contains(blockId);
}

KvCache::LookupFacts KvCache::lookupFacts(uint64_t blockId) const {
  const Block &entry = block(blockId);
  return {entry.page, entry.heldReply, entry.hadState};
}

bool KvCache::matchable(uint64_t blockId) const noexcept {
  const auto found = blocks_.find(blockId);
  return found != blocks_.end() && !found->second.poisoned;
}

bool KvCache::kvCopied(uint64_t blockId) const {
  const Block &entry = block(blockId);
  return copyHoldsPages(entry) && !entry.foreignCopy;
}

bool KvCache::hasDiskChildren(uint64_t blockId) const {
  const Block &entry = block(blockId);
  return entry.children > entry.residentChildren;
}

template <typename Count>
void KvCache::countAbove(uint64_t blockId, const Count &count) noexcept {
  for (uint64_t above = block(blockId).parent; above;) {
    Block &parent = block(above);
    count(parent);
    above = parent.parent;
  }
}

uint64_t KvCache::previousState(uint64_t id, uint32_t limit) const {
  const Block &point = block(id);
  if (point.previous ? !block(point.previous).statesHere : point.without < limit) {
    uint64_t at = point.parent;
    while (at && !block(at).statesHere && point.depth - block(at).depth < limit) {
      ++reachVisits_;
      at = block(at).parent;
    }
    point.previous = at && block(at).statesHere ? at : 0;
    point.without = at ? limit : std::numeric_limits<uint32_t>::max();
  }
  return point.previous && point.depth - block(point.previous).depth <= limit ? point.previous : 0;
}

void KvCache::countState(uint64_t blockId, bool added, bool inUse) {
  const auto found = blocks_.find(blockId);
  if (found == blocks_.end())
    std::terminate();
  // Reserve before publishing any link, so that nothing throws halfway.
  Block &point = found->second;
  // This block and the nearest states below it must search for their previous state again.
  if (added)
    for (std::vector<uint64_t> below{blockId}; !below.empty();) {
      Block &at = block(below.back());
      below.pop_back();
      at.previous = at.without = 0;
      if (!at.statesHere && at.statesBelow)
        for (const uint64_t child : children(at.id))
          below.push_back(child);
    }
  if (added && unitPages_) {
    uint64_t id = blockId;
    for (uint32_t i = 0; id && i < windowPages_; ++i) {
      Block &unit = block(id);
      if (unit.owners.size() == unit.owners.capacity())
        unit.owners.reserve(2 * unit.owners.size() + 1);
      id = unit.parent;
    }
  }
  if (unitPages_) {
    uint64_t id = blockId;
    for (uint32_t i = 0; id && i < windowPages_; ++i) {
      Block &unit = block(id);
      if (added) {
        unit.owners.push_back(blockId);
        point.tailUnits += unit.countedUnit;
        point.behindUnits += unit.countedBehind;
      } else {
        auto at = std::ranges::find(unit.owners, blockId);
        if (at == unit.owners.end())
          std::terminate();
        *at = unit.owners.back();
        unit.owners.pop_back();
        point.tailUnits -= unit.countedUnit;
        point.behindUnits -= unit.countedBehind;
      }
      id = unit.parent;
    }
  }
  added ? ++point.statesHere : --point.statesHere;
  reindex(point);
  countAbove(blockId, [&](Block &entry) {
    added ? ++entry.statesBelow : --entry.statesBelow;
    // The first or last state below a block, or in use below it, changes its leaf's kind.
    bool kindChanged = entry.statesBelow == (added ? 1u : 0u);
    if (inUse) {
      added ? ++entry.statesInUseBelow : --entry.statesInUseBelow;
      kindChanged = kindChanged || entry.statesInUseBelow == (added ? 1u : 0u);
    }
    // It also decides whether the block's copy is needed.
    if (kindChanged)
      reindex(entry);
  });
}

void KvCache::countRamState(uint64_t blockId, bool added, const TailUnits &units) noexcept {
  countTail(blockId, added, units, Pin::Ram);
}

void KvCache::countDiskState(uint64_t blockId, bool added, const TailUnits &units) noexcept {
  countTail(blockId, added, units, Pin::Disk);
}

void KvCache::countTail(uint64_t blockId, bool added, const TailUnits &units, Pin pin) noexcept {
  // A block that both its RAM and its disk copy pin counts once.
  uint64_t id = blockId;
  for (uint32_t pinned = 0; id && pinned < windowPages_; ++pinned) {
    Block &entry = block(id);
    const bool before = entry.windowPins || entry.copyPins;
    uint32_t &pins = pin == Pin::Ram ? entry.windowPins : entry.copyPins;
    added ? ++pins : --pins;
    pinnedBlocks_ += (entry.windowPins || entry.copyPins) - before;
    reunit(entry, units);
    reindex(entry);
    id = entry.parent;
  }
}

void KvCache::holdTail(uint64_t blockId, bool added, const TailUnits &units) noexcept {
  Block &entry = block(blockId);
  added ? ++entry.tailHolds : --entry.tailHolds;
  countRamState(blockId, added, units);
}

void KvCache::reunit(Block &entry, const TailUnits &units) noexcept {
  if (!unitPages_)
    return;
  const bool needs = needsUnit(entry);
  if (needs && entry.window.empty()) {
    // A poisoned block leaves with what lies below it and needs no unit.
    const auto unit = std::ranges::find(units, entry.id, &TailUnits::value_type::first);
    if (unit == units.end()) {
      if (entry.poisoned)
        return;
      std::terminate();
    }
    try {
      // Every caller of reunit reindexes the block right after.
      takeUnit(entry, unit->second, false);
    } catch (...) {
      std::terminate();
    }
  } else if (!needs && !entry.window.empty() && entry.transfer == Transfer::None) {
    if (deferring_)
      unpinned_.push_back(entry.id);
    else
      giveUnitUp(entry, false);
  }
}

KvCache::DeferredReleases::~DeferredReleases() {
  kv_.deferring_ = false;
  for (const uint64_t id : std::exchange(kv_.unpinned_, {}))
    if (const auto found = kv_.blocks_.find(id); found != kv_.blocks_.end()) {
      Block &entry = found->second;
      if (!needsUnit(entry) && !entry.window.empty() && entry.transfer == Transfer::None)
        kv_.giveUnitUp(entry);
    }
}

void KvCache::takeUnit(Block &entry, std::span<const uint32_t> window, bool reindexAfter) {
  if (entry.page == noPage || !entry.window.empty() || window.size() != unitPages_)
    throw std::logic_error("a block takes a unit only on its page and while it holds none");
  for (const uint32_t each : window) {
    if (each >= pool_.pageCount() || blockOnPage_[each])
      throw std::logic_error("KV cache window page is out of range or holds a block");
    pool_.retainPage(each, true);
    blockOnPage_[each] = entry.id;
  }
  entry.window.assign(window.begin(), window.end());
  // The unit orders' nodes come with the first unit (never inside link()).
  if (!entry.window.empty()) {
    if (!entry.windowNode.allocated())
      entry.windowNode = RecencyOrder::allocate();
  }
  ++windowUnits_;
  // Whether its copy holds its pages depends on what it holds.
  if (reindexAfter)
    reindex(entry);
}

void KvCache::giveUnitUp(Block &entry, bool reindexAfter) noexcept {
  const std::vector<uint32_t> window = std::move(entry.window);
  entry.window.clear();
  --windowUnits_;
  // Lanes hold a unit's pages together, so one page answers for all.
  unitsFreed_ += !pool_.pageActive(window.front());
  for (const uint32_t each : window) {
    blockOnPage_[each] = 0;
    try {
      pool_.releasePage(each, true);
    } catch (...) {
      std::terminate();
    }
  }
  if (reindexAfter)
    reindex(entry);
}

template <typename GoneAt, typename Visit>
void KvCache::freedWalk(uint64_t stateBlock, PinRelease release, GoneAt &&goneAt, Visit &&visit) const {
  uint64_t id = stateBlock;
  for (uint32_t index = 0; id && index < windowPages_; ++index) {
    const Block &entry = block(id);
    auto &&[memory, disk] = goneAt(id);
    const auto needs = [&](uint32_t memoryGone, int32_t diskAdded) {
      return entry.windowPins > memoryGone ||
             (static_cast<int64_t>(entry.copyPins) + diskAdded > 0 && !windowCopied(entry));
    };
    const bool before = needs(memory, disk), inMemory = entry.windowPins > memory;
    memory += release.ram ? 1 : 0;
    disk += (release.written ? 1 : 0) - (release.disk ? 1 : 0);
    const bool idle = !entry.window.empty() && entry.transfer == Transfer::None &&
                      std::ranges::none_of(entry.window, [&](uint32_t page) { return pool_.pageActive(page); });
    // 0: freed now, 1: once written, 2: as a write lands.
    if (idle && before && !needs(memory, disk))
      visit(id, 0);
    else if (idle && inMemory && entry.windowPins <= memory && !entry.activeUsers && !entry.poisoned)
      visit(id, 1);
    else if (!entry.window.empty() && entry.transfer == Transfer::Draining && inMemory &&
             entry.windowPins <= memory && windowCopied(entry))
      visit(id, 2);
    id = entry.parent;
  }
}

KvCache::Freed KvCache::freedBy(uint64_t stateBlock, Gone &gone, PinRelease release) const {
  Freed freed;
  const auto goneAt = [&](uint64_t id) -> Gone::mapped_type & { return gone[id]; };
  freedWalk(stateBlock, release, goneAt, [&](uint64_t id, int which) {
    (which == 0 ? freed.now : which == 1 ? freed.written : freed.landing).push_back(id);
  });
  return freed;
}

KvCache::FreedCounts KvCache::freedCounts(uint64_t stateBlock, PinRelease release, const Gone *gone) const {
  FreedCounts counts;
  const auto goneAt = [&](uint64_t id) { return gone && gone->contains(id) ? gone->at(id) : Gone::mapped_type{}; };
  freedWalk(stateBlock, release, goneAt, [&](uint64_t, int which) {
    (which == 0 ? counts.now : which == 1 ? counts.written : counts.landing)++;
  });
  return counts;
}

void KvCache::countStateInUse(uint64_t blockId, bool added) noexcept {
  countAbove(blockId, [&](Block &entry) {
    added ? ++entry.statesInUseBelow : --entry.statesInUseBelow;
    if (entry.statesInUseBelow == (added ? 1u : 0u))
      placeLeaf(entry);
  });
}

bool KvCache::unitLeaving(const Block &entry) const noexcept {
  if (entry.window.empty() || entry.windowPins || entry.poisoned)
    return false;
  // A write starts only on a unit no lane holds, whoever holds the base page: a published block's K/V is final.
  if (entry.transfer != Transfer::None)
    return entry.transfer == Transfer::Draining && !needsUnit(entry);
  return entry.copyPins && !windowCopied(entry) && !entry.activeUsers &&
         std::ranges::none_of(entry.window, [&](uint32_t page) { return pool_.pageActive(page); });
}

std::optional<CacheEvictionCandidate> KvCache::unwrittenUnitCandidate(uint64_t after) const {
  return after ? unwritten_.next({after, block(after).lastUsed}) : unwritten_.oldest();
}

std::optional<CacheEvictionCandidate> KvCache::unneededWindowCandidate(uint64_t after) const {
  return passing(unneededWindows_, after);
}

void KvCache::partGivenUp(uint64_t blockId) {
  Block &entry = block(blockId);
  if (!entry.slot || !entry.slot->parts())
    throw std::logic_error("a block's copy gave up a part it lacks, or its last");
  noteCopy(entry);
  reunit(entry);
  reindex(entry);
  historyChanged(blockId, Change::Copy);
}

void KvCache::noteReply(uint64_t blockId) {
  block(blockId).heldReply = true;
  historyChanged(blockId);
}

void KvCache::setStateMarks(uint64_t blockId, StateMarks state, bool inRam) noexcept {
  Block &entry = block(blockId);
  if (entry.state == state && entry.stateInRam == inRam)
    return;
  entry.state = state;
  entry.stateInRam = inRam;
  // The leaf's place depends on both marks too.
  placeLeaf(entry);
  rekeep(entry);
}

void KvCache::countWanted(uint64_t blockId, bool added) noexcept {
  const auto found = blocks_.find(blockId);
  if (found == blocks_.end() || (!added && !found->second.wanted))
    std::terminate();
  Block &entry = found->second;
  added ? ++entry.wanted : --entry.wanted;
  if (entry.wanted == (added ? 1u : 0u))
    rekeep(entry);
}

void KvCache::moveResumePoint(uint64_t from, uint64_t to) noexcept {
  if (const auto found = blocks_.find(from); from && found != blocks_.end()) {
    found->second.resumePoint = false;
    rekeep(found->second);
  }
  if (!to)
    return;
  Block &entry = block(to);
  entry.resumePoint = true;
  rekeep(entry);
}

KvCache::Reasons KvCache::reasons(const Block &entry, const std::array<uint32_t, kKeeps> &children,
                                  uint32_t neededChildren) const noexcept {
  const bool resident = entry.page != noPage;
  const bool active = resident && pool_.pageActive(entry.page);
  Reasons result{.here = entry.state.keeps, .needed = entry.state.needed || neededChildren};
  if (resident && (entry.transfer == Transfer::Filling || entry.activeUsers || active ||
                   (entry.poisoned && !entry.residentChildren)))
    result.here |= keepBit(Keep::Busy);
  if (resident && entry.transfer == Transfer::Draining)
    result.here |= keepBit(Keep::Moving);
  if (resident && !copyHoldsPages(entry) && result.needed)
    result.here |= keepBit(Keep::Uncopied);
  if (entry.wanted)
    result.here |= keepBit(Keep::Wanted);
  if (entry.resumePoint)
    result.here |= keepBit(Keep::ResumePoint);
  result.keeps = result.here;
  for (size_t each = 0; each < kKeeps; ++each)
    if (children[each])
      result.keeps |= keepBit(static_cast<Keep>(each));
  // Busy alone keeps the page and its prefix; pageActivity recomputes the other reasons once it goes idle.
  if (active) {
    result.keeps = keepBit(Keep::Busy);
    result.needed = false;
  }
  if (resident) {
    result.counted =
        keepCount(entry.form, !entry.window.empty(), result.keeps, !active && entry.transfer == Transfer::None);
    if (entry.state.candidate)
      result.candidate = result.keeps;
  }
  return result;
}

void KvCache::recount(std::span<uint32_t> counts, uint16_t &counted, uint16_t to) noexcept {
  if (counted == to)
    return;
  if (counted != noCount)
    --counts[counted];
  if (to != noCount)
    ++counts[to];
  counted = to;
}

void KvCache::rekeep(Block &start) noexcept {
  for (Block *entry = &start;;) {
    const auto [here, keeps, needed, counted, candidate] = reasons(*entry, entry->keepChildren, entry->neededChildren);
    entry->keepsHere = here;
    // Counted under its reasons and whether it is idle.
    const auto unwritten = static_cast<uint16_t>(keeps | (entry->transfer == Transfer::None ? 1u << kKeeps : 0u));
    recount(unwrittenCounts_, entry->unwrittenCounted, unitLeaving(*entry) ? unwritten : noCount);
    recount(candidateCounts_, entry->candidateCounted, candidate);
    recount(keepCounts_, entry->counted, counted);
    const Keeps changed = keeps ^ entry->keeps;
    const bool neededChanged = needed != entry->needed;
    entry->keeps = keeps;
    entry->needed = needed;
    if ((!changed && !neededChanged) || !entry->parent)
      return;
    Block &parent = block(entry->parent);
    for (size_t each = 0; each < kKeeps; ++each)
      if (const Keeps bit = keepBit(static_cast<Keep>(each)); changed & bit)
        keeps & bit ? ++parent.keepChildren[each] : --parent.keepChildren[each];
    if (neededChanged)
      needed ? ++parent.neededChildren : --parent.neededChildren;
    entry = &parent;
  }
}

void KvCache::pageActivity(uint32_t page) noexcept {
  if (const uint64_t id = page < blockOnPage_.size() ? blockOnPage_[page] : 0) {
    // A lane lets a block's window pages go before its base page.
    reindex(block(id));
  }
}

void KvCache::forget(Block &entry) noexcept {
  recount(keepCounts_, entry.counted, noCount);
  recount(candidateCounts_, entry.candidateCounted, noCount);
  recount(unwrittenCounts_, entry.unwrittenCounted, noCount);
  if (entry.parent) {
    Block &parent = block(entry.parent);
    for (size_t each = 0; each < kKeeps; ++each)
      if (entry.keeps & keepBit(static_cast<Keep>(each)))
        --parent.keepChildren[each];
    if (entry.needed)
      --parent.neededChildren;
  }
  entry.keeps = 0;
  entry.needed = false;
}

KvCache::PageReach KvCache::pageReach(const ReachQuery &query) const {
  PageReach reach = countReach(query);
  if (checkReaches_) {
    const PageReach rule = reachByRule(query);
    if (reach != rule) {
      const auto forms = [](const std::array<uint32_t, kv::kPageForms> &pages) {
        return std::to_string(pages[0]) + "/" + std::to_string(pages[1]);
      };
      throw std::logic_error("a reach's counts differ from its rule: now " + forms(reach.now) + " vs " +
                             forms(rule.now) + ", written " + forms(reach.written) + " vs " + forms(rule.written) +
                             ", reachable " + forms(reach.reachable) + " vs " + forms(rule.reachable) +
                             ", candidates " + std::to_string(reach.candidates) + " vs " +
                             std::to_string(rule.candidates));
    }
  }
  return reach;
}

KvCache::PageReach KvCache::reachByRule(const ReachQuery &query) const {
  const auto &[mask, kept, unwaited, dropped, written, released, toWrite, staged, unitsKept, writable] = query;
  const std::unordered_set<uint64_t> keptUnits(unitsKept.begin(), unitsKept.end());
  constexpr Keeps busy = keepBit(Keep::Busy);
  const Keeps stays = static_cast<Keeps>(busy | (mask & kChainKeeps));
  const auto on = [&](std::span<const uint64_t> chains, uint64_t id) {
    for (const uint64_t last : chains)
      for (uint64_t at = last; at; at = block(at).parent)
        if (at == id)
          return true;
    return false;
  };
  // The reasons at each block and below it once the states `out` left RAM.
  const auto keepsWithout = [&](const std::unordered_set<uint64_t> &out) {
    std::unordered_map<uint64_t, Keeps> keeps;
    for (const auto &[id, entry] : blocks_) {
      Keeps here = entry.keepsHere;
      if (out.contains(id))
        here &= entry.transfer == Transfer::Draining ? ~(kLeavingKeeps & ~keepBit(Keep::Moving)) : ~kLeavingKeeps;
      for (uint64_t at = id; at; at = block(at).parent) {
        if (block(at).page != noPage && pool_.pageActive(block(at).page))
          here &= ~kChainKeeps;
        if (!(here & ~keeps[at]))
          break;
        keeps[at] |= here;
      }
    }
    return keeps;
  };
  std::unordered_set<uint64_t> out(dropped.begin(), dropped.end());
  std::unordered_map<uint64_t, Keeps> left = keepsWithout(out);
  // Once written, a state needs its chain on the SSD: a block without a copy stays.
  std::unordered_set<uint64_t> writtenChain;
  if (written) {
    out.insert(written);
    std::unordered_map<uint64_t, Keeps> after = keepsWithout(out);
    bool uncopied = false;
    for (uint64_t id = written; id; id = block(id).parent) {
      const Block &entry = block(id);
      uncopied = uncopied || !copyHoldsPages(entry);
      const Keeps keeps = static_cast<Keeps>(after[id] | (uncopied ? keepBit(Keep::Uncopied) : 0));
      if (entry.page == noPage || (keeps & mask) || on(kept, id) || on(unwaited, id))
        break;
      writtenChain.insert(id);
    }
  }
  const std::unordered_set<uint64_t> releasing(released.begin(), released.end()),
      writing(toWrite.begin(), toWrite.end()), staging(staged.begin(), staged.end());
  PageReach reach;
  for (const auto &[id, entry] : blocks_) {
    if (entry.page == noPage)
      continue;
    const auto form = static_cast<size_t>(entry.form);
    const bool idle = !pool_.pageActive(entry.page) && entry.transfer == Transfer::None;
    const bool keptChain = on(kept, id), aboveWrite = on(unwaited, id);
    const bool now = !(left[id] & mask) && !keptChain && !aboveWrite;
    const bool reachable = !(entry.keeps & (idle ? stays : busy)) && !(keptChain && idle) && !aboveWrite;
    const bool inWritten = writtenChain.contains(id);
    // Its unit frees with its page, or now with the walk's releases, or once a reclaim writes its window part.
    const uint32_t unit = entry.window.empty() ? 0 : unitPages_;
    const bool unitNow = releasing.contains(id);
    const bool unitWritten = (unitLeaving(entry) && (entry.transfer != Transfer::None ||
                                                     (writable && !(entry.keeps & stays & ~busy) && !keptUnits.contains(id)))) ||
                             writing.contains(id);
    const bool unitStaged = staging.contains(id);
    reach.now[form] += (now ? 1 : 0) + (now || unitNow ? unit : 0);
    reach.written[form] += (inWritten ? 1 : 0) + ((inWritten || unitStaged) && !now && !unitNow ? unit : 0);
    reach.reachable[form] += (reachable ? 1 : 0) + (reachable || unitNow || unitWritten || unitStaged ? unit : 0);
    reach.candidates += now && entry.state.candidate ? 1 : 0;
    if (now && (entry.keeps & mask))
      reach.freed.insert(id);
  }
  return reach;
}

KvCache::PageReach KvCache::countReach(const ReachQuery &query) const {
  const auto &[mask, kept, unwaited, dropped, written, released, toWrite, staged, unitsKept, writable] = query;
  const std::unordered_set<uint64_t> keptUnits(unitsKept.begin(), unitsKept.end());
  // Whether the block's unit leaves by the write of its window part, now under way or still to start.
  const auto leaving = [&](const Block &entry) {
    return unitLeaving(entry) && (entry.transfer != Transfer::None ||
                                  (writable && !(entry.keeps & mask & kChainKeeps) && !keptUnits.contains(entry.id)));
  };
  constexpr Keeps busy = keepBit(Keep::Busy);
  const Keeps chains = mask & kChainKeeps;
  // A page that a write drains frees as the write lands, whatever keeps it.
  const Keeps stays = static_cast<Keeps>(busy | chains);
  const auto reaches = [&](Keeps keeps, bool idle) { return !(keeps & (idle ? stays : busy)); };
  const auto pagesOf = [&](const Block &entry) { return 1 + (entry.window.empty() ? 0 : unitPages_); };
  PageReach reach;
  for (unsigned keeps = 0; keeps < (1u << kKeeps); ++keeps) {
    for (const kv::PageForm form : kv::kAllPageForms)
      for (const bool unit : {false, true})
        for (const bool idle : {false, true}) {
          const uint32_t pages = keepCounts_[keepCount(form, unit, static_cast<Keeps>(keeps), idle)] *
                                 (1 + (unit ? unitPages_ : 0));
          if (!(keeps & mask))
            reach.now[static_cast<size_t>(form)] += pages;
          if (reaches(static_cast<Keeps>(keeps), idle))
            reach.reachable[static_cast<size_t>(form)] += pages;
        }
    if (!(keeps & mask))
      reach.candidates += candidateCounts_[keeps];
    // Units that leave although no reclaim reaches their base pages.
    if (writable && (keeps & busy) && !(keeps & chains))
      reach.reachable[static_cast<size_t>(kv::PageForm::Full)] += unwrittenCounts_[keeps | 1u << kKeeps] * unitPages_;
    if (!reaches(static_cast<Keeps>(keeps), false))
      reach.reachable[static_cast<size_t>(kv::PageForm::Full)] += unwrittenCounts_[keeps] * unitPages_;
  }
  // Takes out of reach what `kept` keeps and what lies above a write no reclaim waits for, each block once.
  if (reachGeneration_ > std::numeric_limits<uint32_t>::max() - 8) {
    for (auto &[_, entry] : blocks_)
      entry.reachPassed = entry.reachOut = entry.reachNow = entry.reachWritten = 0;
    reachGeneration_ = 4;
  }
  const uint32_t passedMark = reachGeneration_, outMark = reachGeneration_ + 1, nowMark = reachGeneration_ + 2,
                 writtenMark = reachGeneration_ + 3;
  reachGeneration_ += 4;
  const auto cut = [&](uint64_t id, bool keptChain) {
    while (id) {
      ++reachVisits_;
      const Block &entry = block(id);
      entry.reachPassed = passedMark;
      if (entry.page != noPage) {
        const bool idle = !pool_.pageActive(entry.page) && entry.transfer == Transfer::None;
        if (entry.keeps & (keptChain ? stays : busy))
          break;
        const auto form = static_cast<size_t>(entry.form);
        if (reaches(entry.keeps, idle) && (!keptChain || idle) && entry.reachOut != outMark) {
          entry.reachOut = outMark;
          reach.reachable[form] -= leaving(entry) ? 1 : pagesOf(entry);
        }
        if (!(entry.keeps & mask) && entry.reachNow != nowMark) {
          entry.reachNow = nowMark;
          reach.now[form] -= pagesOf(entry);
          reach.candidates -= entry.state.candidate ? 1 : 0;
        }
      }
      id = entry.parent;
    }
  };
  for (const uint64_t state : kept)
    cut(state, true);
  for (const uint64_t moving : unwaited)
    cut(moving, false);
  // For a block that several states may leave: how many holders of each reason went, and which reasons are gone.
  struct Left final {
    std::array<uint32_t, kKeeps> went{};
    Keeps gone = 0;
  };
  std::unordered_map<uint64_t, Left> left;
  // A state's own reason leaves its chain as far as nothing else there gives it; `each` gets a block and what is left.
  const auto leave = [&](uint64_t state, const auto &each) {
    const Block *entry = &block(state);
    const Keeps reason = entry->state.keeps & kLeavingKeeps;
    if (!(reason & mask))
      throw std::logic_error("a state a reach takes gives its walk no reason to leave a page");
    const auto kind = static_cast<size_t>(std::countr_zero(reason));
    for (; entry->keeps & reason; entry = &block(entry->parent)) {
      ++reachVisits_;
      Keeps keeps = entry->keeps & ~reason;
      const uint32_t holders = entry->keepChildren[kind] + (entry->state.keeps & reason ? 1u : 0u) +
                               (reason == keepBit(Keep::Moving) && entry->transfer == Transfer::Draining ? 1u : 0u);
      if (holders > 1 || (keeps & kLeavingKeeps)) {
        Left &at = left[entry->id];
        if (++at.went[kind] < holders)
          return;
        keeps &= ~(at.gone |= reason);
      }
      if (!each(*entry, keeps) || !entry->parent)
        return;
    }
  };
  for (const uint64_t state : dropped)
    leave(state, [&](const Block &entry, Keeps keeps) {
      if (entry.page != noPage && !(keeps & mask) && entry.reachPassed != passedMark) {
        reach.freed.insert(entry.id);
        reach.now[static_cast<size_t>(entry.form)] += pagesOf(entry);
        reach.candidates += entry.state.candidate ? 1 : 0;
      }
      return true;
    });
  // Once written, a state needs its chain on the SSD: a block without a copy stays.
  bool uncopied = false;
  if (written)
    leave(written, [&](const Block &entry, Keeps keeps) {
      uncopied = uncopied || !copyHoldsPages(entry);
      if (entry.page == noPage || (keeps & mask) || (uncopied && (mask & keepBit(Keep::Uncopied))) ||
          entry.reachPassed == passedMark)
        return false;
      reach.written[static_cast<size_t>(entry.form)] += pagesOf(entry);
      if (entry.reachWritten == writtenMark)
        return false;
      entry.reachWritten = writtenMark;
      return true;
    });
  // Units that the walk's releases free, though their blocks go later or never. A unit counts once in reach: with its
  // block, as one that leaves by a write, or here.
  const auto reachUnit = [&](uint64_t id) -> const Block & {
    ++reachVisits_;
    const Block &entry = block(id);
    if (entry.page == noPage || entry.window.empty())
      throw std::logic_error("a block whose unit a release frees holds none");
    const bool idle = !pool_.pageActive(entry.page) && entry.transfer == Transfer::None;
    if ((!reaches(entry.keeps, idle) || entry.reachOut == outMark) && !leaving(entry))
      reach.reachable[static_cast<size_t>(entry.form)] += unitPages_;
    return entry;
  };
  const auto freesNow = [&](const Block &entry) {
    return reach.freed.contains(entry.id) || (!(entry.keeps & mask) && entry.reachNow != nowMark);
  };
  for (const uint64_t id : released) {
    const Block &entry = reachUnit(id);
    const auto form = static_cast<size_t>(entry.form);
    reach.now[form] += freesNow(entry) ? 0 : unitPages_;
    reach.written[form] -= entry.reachWritten == writtenMark ? unitPages_ : 0;
  }
  for (const uint64_t id : staged)
    if (const Block &entry = reachUnit(id); !freesNow(entry) && entry.reachWritten != writtenMark)
      reach.written[static_cast<size_t>(entry.form)] += unitPages_;
  for (const uint64_t id : toWrite)
    reachUnit(id);
  // Take out the unwritten units counted above whose points the walk keeps.
  for (const uint64_t id : keptUnits) {
    ++reachVisits_;
    const Block &entry = block(id);
    if (!writable || !unwrittenUnit(entry) || (entry.keeps & mask & kChainKeeps))
      continue;
    if (entry.keeps & busy)
      reach.reachable[static_cast<size_t>(entry.form)] -= unitPages_;
  }
  return reach;
}

std::array<uint32_t, kv::kPageForms> KvCache::keptPages(Keeps chains) const {
  std::array<uint32_t, kv::kPageForms> pages{};
  for (const kv::PageForm form : kv::kAllPageForms)
    for (unsigned keeps = 0; keeps < (1u << kKeeps); ++keeps)
      if (keeps & chains)
        for (const bool unit : {false, true})
          pages[static_cast<size_t>(form)] +=
              keepCounts_[keepCount(form, unit, static_cast<Keeps>(keeps), true)] * (1 + (unit ? unitPages_ : 0));
  return pages;
}

bool KvCache::residentLeaf(uint64_t blockId) const {
  const Block &entry = block(blockId);
  return entry.page != noPage && !entry.residentChildren && !entry.activeUsers &&
         !entry.held && !entry.poisoned;
}

bool KvCache::leafOnceChildrenLeave(uint64_t blockId) const {
  const Block &entry = block(blockId);
  return entry.page != noPage && !entry.activeUsers && !entry.held && !entry.poisoned;
}

void KvCache::setTransfer(uint64_t blockId, Transfer transfer) {
  Block &entry = block(blockId);
  if ((entry.transfer == Transfer::None) == (transfer == Transfer::None))
    throw std::logic_error("KV cache block transfer state did not change");
  entry.transfer = transfer;
  // A copy lands as its transfer ends.
  historyChanged(blockId, Change::Copy);
  // A unit that a transfer moved goes now if the block no longer needs it.
  if (transfer == Transfer::None)
    reunit(entry);
  reindex(entry);
}

void KvCache::holdPage(uint32_t page) {
  const bool first = !pool_.pageActive(page);
  pool_.retainPage(page, false);
  if (const uint64_t id = blockOnPage_[page]; spill_ && first && id)
    setHeld(block(id), true);
}

void KvCache::unholdPage(uint32_t page) {
  pool_.releasePage(page, false);
  const uint64_t id = blockOnPage_[page];
  if (!spill_ || !id || pool_.pageActive(page))
    return;
  setHeld(block(id), false);
  erasePoisonedLeaf(id);
}

void KvCache::setHeld(Block &entry, bool held, bool reindexAfter) noexcept {
  if (entry.held == held)
    return;
  entry.held = held;
  if (!entry.foreignCopy)
    held ? heldCopyBytes_ += entry.copyBytes : heldCopyBytes_ -= entry.copyBytes;
  if (reindexAfter)
    reindex(entry);
}

void KvCache::setSlot(uint64_t blockId, std::shared_ptr<model::KvDiskSlot> slot) {
  Block &entry = block(blockId);
  if (!slot && entry.page == noPage)
    throw std::logic_error("a disk-only KV cache block is erased, not stripped");
  if (!slot && entry.form == kv::PageForm::Index)
    throw std::logic_error("a spilled KV cache block's copy holds its only K/V");
  giveDiskCopy(entry, std::move(slot));
  reindex(entry);
}

void KvCache::giveDiskCopy(Block &entry, std::shared_ptr<model::KvDiskSlot> slot) {
  // The copy orders' nodes come with the block's first copy, allocated here
  // (this path is not noexcept) rather than at insert, and never inside
  // link(). The window order's node comes too when the layout has a window
  // part: an adopted disk block can wait there (its copy's window part
  // landed, no unit in memory) without ever taking a unit.
  if (slot) {
    if (!entry.diskNode.allocated())
      entry.diskNode = RecencyOrder::allocate();
    if (!entry.unneededNode.allocated())
      entry.unneededNode = RecencyOrder::allocate();
    if (unitPages_ && !entry.windowNode.allocated())
      entry.windowNode = RecencyOrder::allocate();
  }
  setForeignCopy(entry, false);
  const bool changed = static_cast<bool>(entry.slot) != static_cast<bool>(slot);
  if (changed)
    slot ? ++diskBlocks_ : --diskBlocks_;
  if (slot && slot != entry.slot)
    rewrites_ += std::exchange(entry.copied, true);
  entry.slot = std::move(slot);
  noteCopy(entry);
  historyChanged(entry.id, Change::Copy);
  if (changed && copyChanged_)
    copyChanged_(entry.id, entry.depth, entry.page, static_cast<bool>(entry.slot));
}

void KvCache::noteCopy(Block &entry) noexcept {
  const uint64_t before = std::exchange(entry.copyBytes, entry.slot ? entry.slot->bytes() : 0);
  entry.copyParts = entry.slot ? entry.slot->parts() : 0;
  diskBytes_ = diskBytes_ - before + entry.copyBytes;
  if (entry.held && !entry.foreignCopy)
    heldCopyBytes_ = heldCopyBytes_ - before + entry.copyBytes;
}

void KvCache::setForeignCopy(Block &entry, bool foreign) noexcept {
  if (entry.foreignCopy == foreign)
    return;
  entry.foreignCopy = foreign;
  historyChanged(entry.id, Change::Copy);
  if (!entry.slot)
    return;
  // Only a copy of what the page holds counts as active K/V.
  if (entry.held)
    foreign ? heldCopyBytes_ -= entry.copyBytes : heldCopyBytes_ += entry.copyBytes;
  if (copyChanged_)
    copyChanged_(entry.id, entry.depth, entry.page, !foreign);
}

void KvCache::placeOnPage(Block &entry, uint32_t page, std::span<const uint32_t> window) {
  if (entry.page != noPage) {
    blockOnPage_[entry.page] = 0;
    for (const uint32_t each : entry.window)
      blockOnPage_[each] = 0;
    if (entry.form == kv::PageForm::Index)
      --indexBlocks_;
    // Every caller reindexes the block before it returns.
    setHeld(entry, false, false);
  }
  windowUnits_ -= entry.window.empty() ? 0 : 1;
  windowUnits_ += window.empty() ? 0 : 1;
  if (entry.page != page)
    historyChanged(entry.id);
  entry.page = page;
  entry.window.assign(window.begin(), window.end());
  // The unit orders' nodes come with the first unit placed here, as in
  // takeUnit (placeOnPage is not noexcept, link() still never allocates).
  if (!entry.window.empty()) {
    if (!entry.windowNode.allocated())
      entry.windowNode = RecencyOrder::allocate();
  }
  entry.form = kv::PageForm::Full;
  if (page == noPage)
    return;
  blockOnPage_[page] = entry.id;
  for (const uint32_t each : window)
    blockOnPage_[each] = entry.id;
  entry.form = pool_.form(page);
  if (entry.form == kv::PageForm::Index)
    ++indexBlocks_;
  // Every caller reindexes the block before it returns.
  setHeld(entry, spill_ && pool_.pageActive(page), false);
}

void KvCache::upgrade(Block &entry, uint32_t page, std::span<const uint32_t> window) {
  if (blockOnPage_[page])
    throw std::logic_error("KV cache page already holds a block");
  const uint32_t previous = entry.page;
  const std::vector<uint32_t> previousWindow = entry.window;
  // The block takes the writer's unit only in place of its own; without one the writer keeps its unit.
  const std::span<const uint32_t> unit = previousWindow.empty() ? std::span<const uint32_t>{} : window;
  own(page, unit);
  // Its copy holds what another command computed.
  if (entry.slot)
    setForeignCopy(entry, true);
  placeOnPage(entry, page, unit);
  reindex(entry);
  disown(previous, previousWindow);
  ++upgrades_;
}

void KvCache::followPages(const KvPageMoves &moves) noexcept {
  // Destinations were free, so no block is on one. References and marks moved with the pages.
  for (const kv::PageCopy &move : moves.moved) {
    const uint64_t id = std::exchange(blockOnPage_[move.from], 0);
    if (!id)
      continue;
    Block &entry = block(id);
    blockOnPage_[move.to] = id;
    // A window page moves on its own.
    if (const auto at = std::ranges::find(entry.window, move.from); at != entry.window.end()) {
      *at = move.to;
      reindex(entry);
      continue;
    }
    entry.page = move.to;
    historyChanged(id);
    const kv::PageForm form = pool_.form(move.to);
    indexBlocks_ += form == kv::PageForm::Index;
    indexBlocks_ -= entry.form == kv::PageForm::Index;
    entry.form = form;
    reindex(entry);
  }
}

bool KvCache::abandonRestore(uint64_t blockId) {
  Block &entry = block(blockId);
  if (entry.transfer != Transfer::Filling || entry.residentChildren || entry.activeUsers ||
      entry.held)
    return false;
  setTransfer(blockId, Transfer::None);
  dropPage(blockId);
  return true;
}

void KvCache::dropPage(uint64_t blockId) {
  Block &entry = block(blockId);
  if (entry.page == noPage || !copyHoldsPages(entry))
    throw std::logic_error("KV cache block has no page to drop or no disk copy of what it holds");
  if (entry.residentChildren || entry.activeUsers || entry.held)
    throw std::logic_error("KV cache block is still in use");
  const uint32_t page = entry.page;
  const std::vector<uint32_t> window = entry.window;
  placeOnPage(entry, noPage);
  // Its copy holds its only K/V now, whoever computed it.
  setForeignCopy(entry, false);
  reindex(entry);
  if (entry.parent) {
    Block &parent = block(entry.parent);
    --parent.residentChildren;
    inherit(parent, entry.lastUsed);
  }
  disown(page, window);
}

// It was used no later than the child and must not jump ahead of colder chains.
void KvCache::inherit(Block &parent, uint64_t lastUsed) noexcept {
  const bool leaf = parent.page != noPage ? !parent.residentChildren : !parent.children;
  if (leaf && !parent.activeUsers)
    parent.lastUsed = std::max(parent.lastUsed, lastUsed);
  reindex(parent);
}

void KvCache::adoptPage(uint64_t blockId, uint32_t page, std::span<const uint32_t> window) {
  Block &entry = block(blockId);
  if (entry.page != noPage)
    throw std::logic_error("KV cache block already has a page");
  if (page >= pool_.pageCount())
    throw std::out_of_range("KV cache physical page is out of range");
  if (entry.parent && block(entry.parent).page == noPage)
    throw std::logic_error("KV cache parent block has no page");
  if (blockOnPage_[page])
    throw std::logic_error("KV cache page already holds a block");
  own(page, window);
  placeOnPage(entry, page, window);
  reindex(entry);
  if (entry.parent) {
    Block &parent = block(entry.parent);
    ++parent.residentChildren;
    reindex(parent);
  }
}

void KvCache::poison(uint64_t blockId) {
  Block &entry = block(blockId);
  entry.poisoned = true;
  // Holders and spilled blocks still read their copy, which leaves with the block. Any other goes now.
  ++generation_;
  if (!entry.held && (entry.page == noPage || entry.form != kv::PageForm::Index))
    giveDiskCopy(entry, nullptr);
  reindex(entry);
  erasePoisonedLeaf(blockId);
}

std::optional<CacheEvictionCandidate> KvCache::leafCandidate(const LeafWalk &walk, uint64_t after) const {
  uint32_t orders = walk.dead ? 1u << leafOrder({.dead = true}) : 0;
  for (const bool inRam : {false, true})
    for (const bool copied : {false, true})
      if (!walk.dead && (!inRam || walk.withStateInRam) && (inRam || copied || !walk.copiedOnly))
        orders |= 1u << leafOrder({.inUse = walk.inUse, .stateInRam = inRam, .copied = copied});
  const std::optional<CacheEvictionCandidate> last =
      after ? std::optional(CacheEvictionCandidate{after, block(after).lastUsed}) : std::nullopt;
  std::optional<CacheEvictionCandidate> oldest;
  for (size_t order = 0; order < kLeafOrders; ++order) {
    if (!(orders & 1u << order))
      continue;
    const RecencyOrder &leaves = leaves_[order];
    const std::optional<CacheEvictionCandidate> candidate = last ? leaves.next(*last) : leaves.oldest();
    if (candidate &&
        (!oldest || std::pair{candidate->lastUsed, candidate->id} < std::pair{oldest->lastUsed, oldest->id}))
      oldest = candidate;
  }
  leafVisits_ += oldest ? 1 : 0;
  return oldest;
}

std::optional<CacheEvictionCandidate>
KvCache::diskCandidate(bool duplicate, uint64_t after) const {
  return passing(duplicate ? duplicates_ : diskLeaves_, after, duplicate);
}

std::optional<CacheEvictionCandidate> KvCache::passing(const RecencyOrder &order, uint64_t after, bool copies) const {
  std::optional<CacheEvictionCandidate> next = order.oldest();
  if (after) {
    // An order of copies ranks by the later of a block's use and its chain's refresh.
    const Block &entry = block(after);
    next = order.next({after, copies ? std::max(entry.lastUsed, entry.copyUsed) : entry.lastUsed});
  }
  return next && next->id == passOver_ ? order.next(*next) : next;
}

std::vector<uint64_t> KvCache::subtree(uint64_t blockId) const {
  std::vector<uint64_t> order;
  std::vector<std::pair<uint64_t, bool>> pending{{blockId, false}};
  while (!pending.empty()) {
    const auto [id, expanded] = pending.back();
    pending.pop_back();
    if (expanded) {
      if (id != blockId)
        order.push_back(id);
      continue;
    }
    const Block &entry = block(id);
    if (id != blockId && (entry.transfer != Transfer::None || entry.activeUsers || entry.held))
      return {};
    pending.push_back({id, true});
    for (uint64_t child = entry.firstChild; child; child = block(child).nextSibling)
      pending.push_back({child, false});
  }
  return order;
}

void KvCache::erase(uint64_t blockId) {
  Block &candidate = block(blockId);
  if (candidate.children || candidate.activeUsers || candidate.held ||
      candidate.transfer != Transfer::None) {
    throw std::logic_error("cannot evict a referenced KV cache block");
  }
  const uint64_t parentId = candidate.parent;
  const uint64_t previous = candidate.previousSibling;
  const uint64_t next = candidate.nextSibling;
  const uint64_t hash = candidate.indexHash;
  const uint32_t page = candidate.page;
  // Safe to move: nothing reads the block's window again.
  const std::vector<uint32_t> window = std::move(candidate.window);
  const uint64_t lastUsed = candidate.lastUsed;
  const bool disk = candidate.slot != nullptr;
  const bool spilled = page != noPage && candidate.form == kv::PageForm::Index;
  const auto [first, last] = index_.equal_range(hash);
  auto indexed = std::find_if(
      first, last, [&](const auto &value) { return value.second == blockId; });
  if (indexed == last)
    throw std::logic_error("KV cache index is incomplete");
  RecencyOrder::unlink(candidate.ramNode);
  RecencyOrder::unlink(candidate.diskNode);
  RecencyOrder::unlink(candidate.unneededNode);
  RecencyOrder::unlink(candidate.windowNode);
  forget(candidate);
  if (disk)
    diskBytes_ -= candidate.copyBytes;
  index_.erase(indexed);
  blocks_.erase(blockId);
  ++generation_;
  historyChanged(blockId);
  if (parentId)
    historyChanged(parentId);
  if (page != noPage)
    blockOnPage_[page] = 0;
  for (const uint32_t each : window)
    blockOnPage_[each] = 0;
  if (disk)
    --diskBlocks_;
  if (spilled)
    --indexBlocks_;
  if (parentId) {
    Block &parent = block(parentId);
    if (!parent.children)
      throw std::logic_error("KV child count underflowed");
    --parent.children;
    (previous ? block(previous).nextSibling : parent.firstChild) = next;
    if (next)
      block(next).previousSibling = previous;
    if (page != noPage)
      --parent.residentChildren;
    inherit(parent, lastUsed);
    erasePoisonedLeaf(parentId);
  }
  if (page != noPage)
    disown(page, window);
}

KvCache::Block &KvCache::block(uint64_t blockId) {
  return const_cast<Block &>(std::as_const(*this).block(blockId));
}

const KvCache::Block &KvCache::block(uint64_t blockId) const {
  auto found = blocks_.find(blockId);
  if (found == blocks_.end())
    throw std::out_of_range("unknown KV cache block");
  return found->second;
}

// In no order while in use, in transfer or poisoned, but for another command's K/V, which active K/V never reads.
KvCache::Orders KvCache::orders(const Block &entry) const noexcept {
  if (entry.transfer != Transfer::None || entry.poisoned)
    return {};
  const bool used = entry.activeUsers || entry.held;
  const bool paged = entry.page != noPage;
  const bool holdsKv = paged && entry.form != kv::PageForm::Index;
  Orders result;
  if (paged && !entry.residentChildren && !used)
    result.leaf = leafOrder(leafKind(entry));
  result.unwritten = unwrittenUnit(entry);
  result.unneededWindow = windowCopied(entry) && !entry.copyPins && !used;
  if (!entry.slot || (used && !entry.foreignCopy))
    return result;
  // A copy is not redundant where it holds the only window K/V that a point on the SSD needs.
  result.duplicate = holdsKv && !(entry.copyPins && entry.window.empty() && windowCopied(entry));
  result.diskLeaf = !holdsKv && !entry.children;
  result.unneeded = holdsKv ? !entry.statesHere && !entry.statesBelow : !entry.statesHere && !entry.children;
  return result;
}

// Only a lease keeps an entry without a valid state, and then its block is in use and no leaf.
KvCache::LeafKind KvCache::leafKind(const Block &entry) const noexcept {
  if (!entry.statesHere && !entry.statesBelow)
    return {.dead = true};
  return {.inUse = (entry.state.keeps & keepBit(Keep::Used)) || entry.statesInUseBelow,
          .stateInRam = entry.stateInRam,
          .copied = copyHoldsPages(entry)};
}

void KvCache::placeLeaf(Block &entry) noexcept {
  placeLeaf(entry, orders(entry));
}

void KvCache::placeLeaf(Block &entry, const Orders &placed) noexcept {
  RecencyOrder::unlink(entry.ramNode);
  if (placed.leaf)
    leaves_[*placed.leaf].link(entry.ramNode, entry.lastUsed, entry.id);
}

void KvCache::linkCopyOrders(Block &entry, const Orders &placed) noexcept {
  RecencyOrder::unlink(entry.diskNode);
  RecencyOrder::unlink(entry.unneededNode);
  const uint64_t copyUsed = std::max(entry.lastUsed, entry.copyUsed);
  if (placed.duplicate)
    duplicates_.link(entry.diskNode, copyUsed, entry.id);
  else if (placed.diskLeaf)
    diskLeaves_.link(entry.diskNode, entry.lastUsed, entry.id);
  if (placed.unneeded)
    unneeded_.link(entry.unneededNode, copyUsed, entry.id);
}

void KvCache::linkUnitOrders(Block &entry, const Orders &placed) noexcept {
  RecencyOrder::unlink(entry.windowNode);
  if (placed.unwritten)
    unwritten_.link(entry.windowNode, entry.lastUsed, entry.id);
  else if (placed.unneededWindow)
    unneededWindows_.link(entry.windowNode, entry.lastUsed, entry.id);
}

void KvCache::reindex(Block &entry) noexcept {
  const bool unit = !entry.window.empty();
  const bool behind = unit && pool_.pageActive(entry.page);
  if (unit != entry.countedUnit || behind != entry.countedBehind) {
    for (const uint64_t id : entry.owners) {
      Block &point = block(id);
      point.tailUnits += int(unit) - int(entry.countedUnit);
      point.behindUnits += int(behind) - int(entry.countedBehind);
    }
    entry.countedUnit = unit;
    entry.countedBehind = behind;
  }
  reindexOrdersOnly(entry);
  rekeep(entry);
}

void KvCache::reindexOrdersOnly(Block &entry) noexcept {
  const Orders placed = orders(entry);
  placeLeaf(entry, placed);
  linkCopyOrders(entry, placed);
  linkUnitOrders(entry, placed);
}

void KvCache::reindexCopiesOnly(Block &entry) noexcept {
  linkCopyOrders(entry, orders(entry));
}

void KvCache::checkInvariants(const std::function<bool(uint64_t blockId)> &stateOnDisk,
                              const std::function<Marks(uint64_t blockId)> &marks,
                              const std::function<LeafKind(uint64_t blockId)> &walkKind) const {
  const auto check = [](bool holds, const char *what) {
    if (!holds)
      throw std::logic_error(std::string("KV cache invariant broken: ") + what);
  };
  uint32_t disk = 0, spilled = 0;
  uint64_t diskBytes = 0, heldCopyBytes = 0;
  std::unordered_map<uint64_t, std::pair<uint32_t, uint32_t>> children;
  for (const auto &[id, entry] : blocks_) {
    check(entry.id == id, "a block's id");
    disk += entry.slot != nullptr;
    diskBytes += entry.copyBytes;
    heldCopyBytes += entry.held && !entry.foreignCopy ? entry.copyBytes : 0;
    check(entry.copyBytes == (entry.slot ? entry.slot->bytes() : 0) &&
              entry.copyParts == (entry.slot ? entry.slot->parts() : 0),
          "a block knows what its copy takes and holds");
    check(!entry.slot || entry.transfer != Transfer::None || entry.slot->landed(entry.copyParts),
          "a copy no transfer moves has landed");
    // So that a copy the quota gives up returns its slot at once.
    check(!entry.slot || entry.held || entry.transfer != Transfer::None || entry.slot.use_count() == 1,
          "a copy no request holds and no transfer moves has no reader");
    if (entry.parent) {
      const auto parent = blocks_.find(entry.parent);
      check(parent != blocks_.end(), "a block's parent is in the graph");
      check(parent->second.depth + 1 == entry.depth, "a block's depth");
      check(entry.page == noPage || parent->second.page != noPage,
            "a block with a page has a parent with one");
      auto &[all, resident] = children[entry.parent];
      ++all;
      resident += entry.page != noPage;
    }
    check(!entry.foreignCopy || (entry.slot && entry.page != noPage && entry.form != kv::PageForm::Index),
          "a copy of another command's K/V sits beside a page that holds its K/V");
    if (entry.page == noPage) {
      check(entry.window.empty(), "a disk-only block holds no window unit");
      // A point on the SSD reads such a block's window part from its copy; no point in memory needs the block.
      check(!unitPages_ || !entry.windowPins, "no RAM copy's tail holds a disk-only block");
      check(!unitPages_ || !entry.copyPins || !entry.slot || windowCopied(entry),
            "a disk-only block a disk copy's tail holds has its window part");
      check(entry.slot != nullptr || entry.poisoned, "a disk-only block has a copy");
      check(!entry.held && entry.transfer == Transfer::None,
            "a disk-only block is neither held nor moving");
      continue;
    }
    // So a point's window K/V is always in memory or on the SSD.
    check(!unitPages_ || (entry.window.empty() ? !needsUnit(entry) || entry.poisoned
                                               : needsUnit(entry) || entry.transfer != Transfer::None),
          "a resident block holds its window unit exactly while it needs it or a transfer moves it");
    check(blockOnPage_[entry.page] == id && (entry.window.empty() || entry.window.size() == unitPages_) &&
              std::ranges::all_of(entry.window, [&](uint32_t each) { return blockOnPage_[each] == id; }),
          "the block's pages name it");
    check(entry.form == pool_.form(entry.page), "a block keeps its page's form");
    check(entry.held == (spill_ && pool_.pageActive(entry.page)),
          "a block is held exactly while a request holds its page");
    if (entry.form == kv::PageForm::Index) {
      ++spilled;
      // The copy holds the block's only K/V.
      check(entry.slot != nullptr && entry.transfer != Transfer::Draining,
            "a spilled block has its landed copy");
    }
    check(entry.transfer != Transfer::Draining || entry.slot, "a page being written has its copy");
  }
  for (const auto &[id, entry] : blocks_) {
    const auto counted = children.find(id);
    const auto [all, resident] =
        counted == children.end() ? std::pair<uint32_t, uint32_t>{} : counted->second;
    check(entry.children == all && entry.residentChildren == resident, "a block counts its children");
  }
  for (uint32_t page = 0; page < blockOnPage_.size(); ++page) {
    const uint64_t id = blockOnPage_[page];
    check(!id || (blocks_.contains(id) &&
                  (blocks_.at(id).page == page || std::ranges::find(blocks_.at(id).window, page) !=
                                                       blocks_.at(id).window.end())),
          "a page names the block on it");
  }
  check(disk == diskBlocks_ && spilled == indexBlocks_ && diskBytes == diskBytes_ &&
            heldCopyBytes == heldCopyBytes_,
        "the counts of copies and spilled blocks, and what copies and held copies take of the quota");
  check(!persistent_ || static_cast<bool>(stateOnDisk),
        "a persistent cache's check names the states on disk");
  // Each block counts the RAM tails, publications' holds and disk tails that hold it.
  std::unordered_map<uint64_t, std::pair<uint32_t, uint32_t>> pins;
  for (const auto &[id, entry] : blocks_) {
    if ((!entry.statesHere && !entry.tailHolds) || !windowPages_)
      continue;
    const bool onDisk = stateOnDisk && stateOnDisk(id);
    uint64_t above = id;
    for (uint32_t index = 0; above && index < windowPages_; ++index, above = blocks_.at(above).parent) {
      pins[above].first += (entry.stateInRam ? 1 : 0) + entry.tailHolds;
      pins[above].second += onDisk ? 1 : 0;
    }
  }
  std::erase_if(pins, [](const auto &each) { return !each.second.first && !each.second.second; });
  for (const auto &[id, entry] : blocks_) {
    const auto counted = pins.find(id);
    const auto [memory, disk] = counted == pins.end() ? std::pair<uint32_t, uint32_t>{} : counted->second;
    check(entry.windowPins == memory && (!stateOnDisk || entry.copyPins == disk),
          "a block counts the RAM and disk copies' tails that hold it");
  }
  check(!stateOnDisk || pins.size() == pinnedBlocks_, "the count of blocks a state's tail holds");
  check(static_cast<size_t>(std::ranges::count_if(blocks_, [](const auto &each) { return !each.second.window.empty(); })) ==
            windowUnits_ && !deferring_ && unpinned_.empty(),
        "the count of blocks that hold a unit, and no publication's scope outlives it");
  const auto checkOrder = [&](const RecencyOrder &order, const auto &placed, const char *what, bool copies = false) {
    size_t members = 0;
    for (auto member = order.oldest(); member; member = order.next(*member), ++members) {
      const auto found = blocks_.find(member->id);
      check(found != blocks_.end() &&
                (copies ? std::max(found->second.lastUsed, found->second.copyUsed) : found->second.lastUsed) ==
                    member->lastUsed &&
                placed(orders(found->second)),
            what);
    }
    check(members == static_cast<size_t>(std::ranges::count_if(
                         blocks_, [&](const auto &each) { return placed(orders(each.second)); })),
          what);
  };
  size_t leaves = 0;
  for (size_t order = 0; order < kLeafOrders; ++order)
    for (auto member = leaves_[order].oldest(); member; member = leaves_[order].next(*member), ++leaves) {
      const auto found = blocks_.find(member->id);
      check(found != blocks_.end() && found->second.lastUsed == member->lastUsed &&
                orders(found->second).leaf == order,
            "the order of the resident leaves of a kind");
      check(!walkKind || walkKind(member->id) == leafKind(found->second),
            "a resident leaf's kind is the one a walk takes it as");
    }
  check(leaves == static_cast<size_t>(std::ranges::count_if(
                      blocks_, [&](const auto &each) { return orders(each.second).leaf.has_value(); })),
        "the orders of the resident leaves hold every resident leaf");
  checkOrder(duplicates_, [](const Orders &in) { return in.duplicate; }, "the order of redundant copies", true);
  checkOrder(diskLeaves_, [](const Orders &in) { return in.diskLeaf; }, "the order of only copies");
  checkOrder(unneeded_, [](const Orders &in) { return in.unneeded; }, "the order of copies no state needs", true);
  checkOrder(unwritten_, [](const Orders &in) { return in.unwritten; }, "the order of units held for unwritten parts");
  checkOrder(unneededWindows_, [](const Orders &in) { return in.unneededWindow; },
             "the order of window parts no disk copy needs");
  // Recount each block's reasons to stay by the rule rekeep follows, children before parents.
  std::vector<const Block *> deepestFirst;
  deepestFirst.reserve(blocks_.size());
  for (const auto &[_, entry] : blocks_)
    deepestFirst.push_back(&entry);
  std::ranges::sort(deepestFirst, [](const Block *left, const Block *right) { return left->depth > right->depth; });
  // A block's children with each reason, and those below which a state needs its K/V.
  struct Children final {
    std::array<uint32_t, kKeeps> keeps{};
    uint32_t needed = 0;
  };
  std::unordered_map<uint64_t, Children> withReason;
  std::array<uint32_t, kv::kPageForms << (kKeeps + 2)> counts{};
  std::array<uint32_t, size_t{1} << kKeeps> candidates{};
  std::array<uint32_t, size_t{2} << kKeeps> unwritten{};
  for (const Block *entry : deepestFirst) {
    check(!marks || marks(entry->id) == Marks{.state = entry->state,
                                              .stateInRam = entry->stateInRam,
                                              .wanted = entry->wanted,
                                              .resumePoint = entry->resumePoint},
          "a block's marks: what its state asks of its KV, the waiting chains that end at it, the resume point");
    const Children below = withReason[entry->id];
    check(entry->keepChildren == below.keeps && entry->neededChildren == below.needed,
          "a block counts its children with each reason");
    const auto [here, keeps, needed, counted, candidate] = reasons(*entry, below.keeps, below.needed);
    check(entry->keepsHere == here && entry->keeps == keeps && entry->needed == needed,
          "a block's reasons to stay, at it and below it, and whether a state there needs its KV");
    check(entry->counted == counted, "a block counts under its form, reasons and idleness");
    if (counted != noCount)
      ++counts[counted];
    check(entry->candidateCounted == candidate, "a block with a RAM copy a reclaim may take counts under its reasons");
    if (candidate != noCount)
      ++candidates[candidate];
    const uint16_t leaving = static_cast<uint16_t>(keeps | (entry->transfer == Transfer::None ? 1u << kKeeps : 0u));
    check(entry->unwrittenCounted == (unitLeaving(*entry) ? leaving : noCount),
          "a block whose unit waits for its window part's write counts under its reasons");
    if (unitLeaving(*entry))
      ++unwritten[leaving];
    if (entry->parent) {
      Children &parent = withReason[entry->parent];
      for (size_t each = 0; each < kKeeps; ++each)
        parent.keeps[each] += (keeps & keepBit(static_cast<Keep>(each))) ? 1 : 0;
      parent.needed += needed ? 1 : 0;
    }
  }
  check(counts == keepCounts_, "the counts of resident blocks by form, reasons and idleness");
  check(candidates == candidateCounts_, "the counts of the RAM copies a reclaim may take by their blocks' reasons");
  check(unwritten == unwrittenCounts_, "the counts of the units that wait for their window parts' writes");
}

void KvCache::erasePoisonedLeaf(uint64_t blockId) noexcept {
  const auto found = blocks_.find(blockId);
  if (found == blocks_.end() || !found->second.poisoned ||
      found->second.children || found->second.activeUsers || found->second.held ||
      found->second.transfer != Transfer::None)
    return;
  try {
    erase(blockId);
  } catch (...) {
    std::terminate();
  }
}

} // namespace splash::engine
