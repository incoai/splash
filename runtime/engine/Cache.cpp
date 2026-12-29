#include "engine/Cache.hpp"

#include "AwakeClock.hpp"
#include "engine/DiskLabels.hpp"
#include "engine/MemoryPlan.hpp"
#include "StderrLine.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <tuple>
#include <vector>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace splash::engine {
namespace {

// `images` is sorted and disjoint: a span that ends before one block ends before every later one.
std::span<const ImageSpan> spansFrom(std::span<const ImageSpan> images, uint64_t blockBegin) {
  const auto ended = [&](const ImageSpan &span) { return span.end() <= blockBegin; };
  return {std::partition_point(images.begin(), images.end(), ended), images.end()};
}

// How many more whole extents `pages` additional free pages complete, not counting an empty one the runway keeps.
uint32_t completedExtents(uint32_t free, uint32_t pages, uint32_t extentPages, bool keepRunway) noexcept {
  const uint32_t kept = keepRunway ? 1 : 0;
  const auto beyond = [&](uint32_t count) { return std::max(count / extentPages, kept) - kept; };
  return beyond(free + pages) - beyond(free);
}

} // namespace

Cache::Cache(KvPool &pool, model::KvTier *kvTier, std::shared_ptr<model::DiskBudget> diskBudget,
             std::optional<CacheSpillPolicy> spill, std::optional<CacheWindowPolicy> window)
    : pool_(pool), tier_(kvTier), parts_(kvTier ? kvTier->components() : 0), spill_(spill),
      persistent_(kvTier && kvTier->persistent()),
      window_(window), diskBudget_(std::move(diskBudget)),
      kv_(pool, recency_, spill.has_value(), persistent_, window ? window->windowPages : 0,
          window ? window->unitPages : 0),
      states_(kv_, recency_, [this](uint64_t block, bool inUse, bool ahead, uint64_t pointsBefore) {
                return freeDiskSpace(inUse, false, ahead, {.rank = writeWorth(block).rank, .lastUse = pointsBefore});
              },
              persistent_) {
  if (spill_ && (!tier_ || !diskBudget_))
    throw std::invalid_argument("a cache whose requests spill needs a disk tier and its quota");
  // A spillable slot holds block records of every layer, and a spilled page no layer's K/V.
  if (window_ && (!window_->windowPages || spill_))
    throw std::invalid_argument("a windowed cache keeps a window of pages, and its requests do not spill");
  if (tier_ && parts_ != (kv::componentBit(kv::Component::Base) |
                          (kv_.unitPages() ? kv::componentBit(kv::Component::Window) : 0)))
    throw std::invalid_argument("a KV tier's components are not those of the cache's blocks");
  // Keeps every holder's heldCopies right as copies come and go.
  if (spill_)
    kv_.onCopyChanged([this](uint64_t block, uint32_t depth, uint32_t page, bool copied) {
      for (auto &[_, holder] : requests_)
        if (depth <= holder.cachedBlocks.size() && holder.cachedBlocks[depth - 1] == block &&
            holder.pages[depth - 1] == page)
          copied ? ++holder.heldCopies : --holder.heldCopies;
    });
}

CacheAdoption Cache::adopt(std::vector<PersistedKv> blocks, std::vector<PersistedState> states) {
  if (!persistent_)
    throw std::logic_error("a cache takes back copies only from a persistent tier");
  if (!requests_.empty() || kv_.diskBlocks() || states_.snapshot().entries)
    throw std::logic_error("a cache takes back copies only before anything else is in it");
  CacheAdoption result;
  // By block id. A parent's id is lower than its children's, so id order resolves chains and rules out cycles.
  struct Recorded final {
    KvBlockLabel label;
    size_t index = 0;
    std::optional<size_t> window;
    uint64_t serial = 0;
    // Up to and including the block; zero while its chain is broken.
    uint32_t tokens = 0;
    bool needed = false;
  };
  std::map<uint64_t, Recorded> recorded;
  // Covers dropped records too: a record whose clearing a crash lost must never name a new block or copy.
  uint64_t highestId = 0;
  const bool paired = parts_ != kv::componentBit(kv::Component::Base);
  using PartKey = std::tuple<uint64_t, uint64_t, uint64_t, uint64_t>;
  const auto partKey = [](const KvSlotLabel &label) {
    return PartKey{label.block.id, label.block.identityLo, label.block.identityHi, label.copy};
  };
  std::map<PartKey, size_t> windows;
  std::vector<std::pair<KvSlotLabel, size_t>> bases;
  for (size_t index = 0; index < blocks.size(); ++index) {
    const auto label = decodeKvSlotLabel(blocks[index].label, paired);
    if (label) {
      highestId = std::max(highestId, label->block.id);
      copySerial_ = std::max(copySerial_, label->copy);
    }
    if (!label || !label->block.id || label->block.parent >= label->block.id ||
        !(parts_ & kv::componentBit(blocks[index].part)))
      ++result.dropped;
    else if (blocks[index].part == kv::Component::Base)
      bases.emplace_back(*label, index);
    else if (!windows.emplace(partKey(*label), index).second)
      ++result.dropped;
  }
  // A window part without its base part is what a crash between the two writes leaves: no copy.
  for (const auto &[label, index] : bases) {
    std::optional<size_t> window;
    if (paired) {
      const auto found = windows.find(partKey(label));
      if (found != windows.end()) {
        window = found->second;
        windows.erase(found);
      }
    }
    if (!recorded.emplace(label.block.id, Recorded{label.block, index, window, label.copy}).second)
      ++result.dropped;
  }
  result.dropped += static_cast<uint32_t>(windows.size());
  for (auto &[id, block] : recorded) {
    if (!block.label.parent) {
      block.tokens = KvCache::pageTokens;
    } else if (auto parent = recorded.find(block.label.parent);
               parent != recorded.end() && parent->second.tokens) {
      block.tokens = parent->second.tokens + KvCache::pageTokens;
    }
  }
  // A resume reads the window parts of the state's tail, so a state needs them all.
  const auto tailWhole = [&](std::map<uint64_t, Recorded>::const_iterator block) {
    for (uint32_t index = 0; window_ && block != recorded.end() && index < window_->windowPages;
         ++index, block = recorded.find(block->second.label.parent))
      if (paired && !block->second.window)
        return false;
    return true;
  };
  std::vector<std::pair<StateLabel, size_t>> kept;
  for (size_t index = 0; index < states.size(); ++index) {
    const auto label = decodeLabel<StateLabel>(states[index].label);
    if (label)
      highestId = std::max(highestId, label->block);
    const auto block = label ? recorded.find(label->block) : recorded.end();
    if (block == recorded.end() || !block->second.tokens ||
        block->second.tokens != label->tokens || !tailWhole(block)) {
      ++result.dropped;
      continue;
    }
    kept.emplace_back(*label, index);
    for (auto above = block; above != recorded.end() && !above->second.needed;
         above = recorded.find(above->second.label.parent))
      above->second.needed = true;
  }
  // A refused record drops everything below it too.
  uint64_t lastUsed = 0;
  std::unordered_set<uint64_t> adopted;
  for (auto &[id, block] : recorded) {
    std::shared_ptr<model::KvDiskSlot> slot;
    if (block.needed && (!block.label.parent || adopted.contains(block.label.parent))) {
      try {
        slot = blocks[block.index].adopt(nullptr);
        if (block.window)
          slot = blocks[*block.window].adopt(std::move(slot));
      } catch (const std::invalid_argument &) {
        slot.reset();
      }
    }
    if (!slot || !kv_.adoptDiskBlock(id, block.label.parent, block.label.tokens,
                                     {block.label.identityLo, block.label.identityHi},
                                     std::move(slot), block.label.lastUsed)) {
      ++result.dropped;
      continue;
    }
    kv_.setCopySerial(id, block.serial);
    adopted.insert(id);
    lastUsed = std::max(lastUsed, block.label.lastUsed);
  }
  std::unordered_set<uint64_t> stated;
  for (const auto &[label, index] : kept) {
    std::shared_ptr<const CompositeState> state;
    if (adopted.contains(label.block) && stated.insert(label.block).second) {
      try {
        state = states[index].adopt(label.tokens);
      } catch (const std::invalid_argument &) {
      }
    }
    if (!state) {
      ++result.dropped;
      continue;
    }
    states_.adoptDisk(label.block, std::move(state), label.lastUsed, label.checkpoint != 0);
    lastUsed = std::max(lastUsed, label.lastUsed);
  }
  for (std::optional<CacheEvictionCandidate> part; (part = unneededWindow());) {
    tier_->giveUp(kv_.slot(part->id), kv::componentBit(kv::Component::Window));
    kv_.partGivenUp(part->id);
    ++result.dropped;
  }
  recency_.continueAfter(lastUsed);
  // How long ago they were used is unknown: idle until a request uses them.
  idleSince_ = recency_.value();
  kv_.continueIdsAfter(highestId);
  // The limit may be lower than the earlier process had.
  result.dropped += fitDiskLimit();
  const StateCacheSnapshot held = states_.snapshot();
  result.states = held.entries;
  result.blocks = kv_.diskBlocks();
  result.bytes = held.diskBytes + kv_.diskBytes();
  adoption_ = result;
  return result;
}

void Cache::beginRequest(uint64_t requestId, KvMode mode) {
  if (!requestId)
    throw std::invalid_argument("invalid request id");
  if (mode == KvMode::Spill && !spill_)
    throw std::logic_error("only a cache with a spill policy takes requests that spill");
  auto [entry, inserted] = requests_.emplace(requestId, Request{});
  if (!inserted)
    throw std::invalid_argument("duplicate request id");
  entry->second.windows.resize(kv_.blockPages() - 1);
  entry->second.mode = mode;
  if (mode == KvMode::Spill)
    entry->second.spillOrder = ++spillSequence_;
}

void Cache::endRequest(uint64_t requestId) {
  auto found = requests_.find(requestId);
  if (found == requests_.end())
    return;
  Request &active = found->second;
  // Before the pages: a block nothing holds then may leave with its copy.
  active.sources.reset();
  returnCommitment(active, active.committedPages);
  for (uint32_t page : active.pages)
    kv_.unholdPage(page);
  for (const std::vector<uint32_t> &table : active.windows)
    for (const uint32_t page : table)
      if (page != KvCache::noPage)
        pool_.releasePage(page, false);
  if (!active.cachedBlocks.empty()) {
    kv_.releaseActive(active.cachedBlocks.back());
    kv_.historyChanged(active.cachedBlocks.back());
  }
  if (active.pendingRestores) {
    for (auto &[_, restore] : restores_)
      std::erase(restore.waiters, requestId);
    // A read that has not started and has no waiters left holds no IO.
    std::erase_if(unitReads_, [&](UnitRead &read) {
      std::erase(read.waiters, requestId);
      if (read.transfer || !read.waiters.empty())
        return false;
      for (const uint32_t page : std::span(read.pages).subspan(1))
        pool_.releasePage(page, false);
      return true;
    });
    // Leaf first. A block with a state in RAM keeps its read: such a state needs resident KV.
    for (auto block = active.cachedBlocks.rbegin(); block != active.cachedBlocks.rend(); ++block) {
      const auto restore = restores_.find(*block);
      if (restore != restores_.end() && !restore->second.transfer &&
          restore->second.waiters.empty() && !states_.stateResident(*block) &&
          kv_.matchable(*block) && kv_.abandonRestore(*block))
        restores_.erase(restore);
    }
  }
  requests_.erase(found);
  dropPoisoned();
}

size_t Cache::extendMatch(std::vector<uint64_t> &blocks, std::span<const uint32_t> prompt,
                          PromptIdentity identity) const {
  if (prompt.empty())
    return 0;
  // Leave one real input token to regenerate request-specific anchor logits.
  const size_t maximumBlocks = (prompt.size() - 1) / KvCache::pageTokens;
  blocks.reserve(maximumBlocks);
  size_t hashed = 0;
  // The parent's chained hash threads the match (the four-argument find),
  // saving a parent find per block. A resumed match (blocks already
  // matched, e.g. a refreshed probe) has no hash for its first step, which
  // uses the finding overload once and threads from there.
  std::optional<uint64_t> parentHash = blocks.empty() ? std::optional<uint64_t>{0} : std::nullopt;
  for (size_t index = blocks.size(); index < maximumBlocks; ++index) {
    const size_t begin = index * KvCache::pageTokens;
    const uint64_t parent = blocks.empty() ? 0 : blocks.back();
    identity.images = spansFrom(identity.images, begin);
    ++hashed;
    const BlockIdentity identityOfBlock = blockIdentity(begin, KvCache::pageTokens, identity.images, identity.salt);
    auto match = parentHash ? kv_.find(parent, prompt.subspan(begin, KvCache::pageTokens), identityOfBlock,
                                       *parentHash)
                            : kv_.find(parent, prompt.subspan(begin, KvCache::pageTokens), identityOfBlock);
    if (!match)
      break;
    parentHash = match->indexHash;
    blocks.push_back(match->id);
  }
  return hashed;
}

uint32_t Cache::stateTokens(std::span<const uint64_t> blocks) const {
  for (size_t i = blocks.size(); i > 0; --i) {
    if (states_.contains(blocks[i - 1]))
      return static_cast<uint32_t>(i * KvCache::pageTokens);
  }
  return 0;
}

std::span<const uint64_t> CacheProbe::restoredChain() const noexcept {
  return matchableChain(std::span<const uint64_t>(blocks_).first(cachedTokens_ / KvCache::pageTokens));
}

std::span<const uint64_t> CacheProbe::matchableChain(std::span<const uint64_t> chain) const noexcept {
  // Erasure is leaf first. Only poison can hide a live descendant.
  if (chain.empty() || kvGeneration_ == owner_->kv_.generation() ||
      (owner_->poisoned_.empty() && owner_->kv_.matchable(chain.back())))
    return chain;
  const auto end = std::ranges::find_if(chain, [&](uint64_t block) { return !owner_->kv_.matchable(block); });
  return chain.first(static_cast<size_t>(end - chain.begin()));
}

CacheProbe Cache::probe(std::span<const uint32_t> prompt, PromptIdentity identity) {
  CacheProbe result;
  result.owner_ = this;
  result.kvGeneration_ = kv_.generation();
  lookup_.probeHashedBlocks += extendMatch(result.blocks_, prompt, identity);
  result.cachedTokens_ = stateTokens(result.blocks_);
  return result;
}

void Cache::refresh(CacheProbe &probe, std::span<const uint32_t> prompt,
                    PromptIdentity identity) {
  if (probe.owner_ != this)
    throw std::logic_error("a scheduling probe belongs to another cache");
  if (probe.kvGeneration_ != kv_.generation()) {
    probe.blocks_.resize(probe.matchableChain(probe.blocks_).size());
    lookup_.probeHashedBlocks += extendMatch(probe.blocks_, prompt, identity);
    probe.kvGeneration_ = kv_.generation();
  }
  // States come and go without a new KV generation.
  probe.cachedTokens_ = stateTokens(probe.blocks_);
}

CacheLookup Cache::lookup(std::span<const uint32_t> prompt,
                          PromptIdentity identity,
                          const CacheProbe *probe) {
  CacheLookup result;
  std::vector<uint64_t> fallback;
  std::span<const uint64_t> blocks;
  if (probe && probe->owner_ == this && probe->kvGeneration_ == kv_.generation()) {
    blocks = probe->blocks_;
  } else {
    extendMatch(fallback, prompt, identity);
    blocks = fallback;
  }
  if (!blocks.empty()) {
    // One reverse pass reads lookupFacts per block and collects what the
    // separate scans used to: the deepest resident block, whether any
    // block renders a reply, and the first lost state from the tip (had a
    // state, entry gone). The pass stops once all three are settled: each
    // is monotone in a reverse walk (first resident, first lost, reply OR).
    uint64_t deepestResident = 0, lostAt = 0;
    bool renders = false;
    for (auto block = blocks.rbegin(); block != blocks.rend(); ++block) {
      const KvCache::LookupFacts facts = kv_.lookupFacts(*block);
      if (!deepestResident && facts.page != KvCache::noPage)
        deepestResident = *block;
      renders = renders || facts.heldReply;
      if (!lostAt && facts.hadState && !states_.contains(*block))
        lostAt = *block;
      if (deepestResident && renders && lostAt)
        break;
    }
    // touch changes recency; acquireDeepest below changes pins and active
    // references. Neither changes the facts collected before those calls.
    kv_.touch(blocks.back());
    // A chain with a disk suffix keeps its resident boundary as warm as its
    // tip: a restore adopts the disk blocks below it.
    if (deepestResident && deepestResident != blocks.back())
      kv_.touch(deepestResident);
    result.kvBoundary = static_cast<uint32_t>(blocks.size() * KvCache::pageTokens);
    result.state = states_.acquireDeepest(blocks);
    if (result.kvBoundary > result.resumeBoundary() && kv_.stateBelow(blocks.back()))
      result.junctionBoundary = result.kvBoundary;
    result.rendersReply = renders;
    // The lost state counts only above the acquired one, as the scan that
    // stopped at it did: a pointer walk to whichever comes first from the
    // tip (the acquired block is never lostAt: it has an entry).
    const uint64_t stateBlock = result.state ? result.state->kvBlock() : 0;
    if (lostAt)
      for (auto block = blocks.rbegin(); block != blocks.rend(); ++block) {
        if (*block == stateBlock)
          break;
        if (*block == lostAt) {
          result.lostState = true;
          break;
        }
      }
  }
  return result;
}

void Cache::recordLookup(const CacheLookup &result) {
  lookup_.kvHitTokens += result.kvBoundary;
  if (result.state && !result.state->state()->residentBytes())
    ++lookup_.stateDiskHits;
  if (result.junctionBoundary)
    ++lookup_.lazyJunctions;
  if (result.lostState)
    ++lookup_.lostStateMisses;
}

PageTableState Cache::pageTable(uint64_t requestId) const {
  const Request &active = request(requestId);
  if (active.dirtyFrom)
    return {active.pages, active.windows, active.revision + 1, *active.dirtyFrom};
  return {active.pages, active.windows, active.revision, active.firstChanged};
}

void Cache::leavePassedUnits(Request &active) {
  // The table entry goes absent before its page is released.
  if (window_)
    for (const uint32_t start = windowStart(active); active.windowFrom < start; ++active.windowFrom) {
      for (std::vector<uint32_t> &table : active.windows)
        if (const uint32_t page = std::exchange(table[active.windowFrom], KvCache::noPage); page != KvCache::noPage)
          pool_.releasePage(page, false);
      pagesChanged(active, active.windowFrom);
    }
}

PageTableView Cache::cutPageTable(uint64_t requestId, uint64_t position, uint32_t rows) {
  Request &active = request(requestId);
  leavePassedUnits(active);
  // Only the block a shortened prefill's tail first touches: never one whose beginning an earlier command wrote.
  const uint64_t end = position + rows, block = end / KvCache::pageTokens, tail = end % KvCache::pageTokens;
  if (tail && tail <= rows && block < active.unclearedEnd) {
    pool_.clearPage(active.pages[block]);
    for (const auto &table : active.windows) pool_.clearPage(table[block]);
  }
  if (active.dirtyFrom) {
    ++active.revision;
    active.firstChanged = *active.dirtyFrom;
    active.dirtyFrom.reset();
    active.sources = cutSources(active);
  }
  return {active.pages, active.windows, active.sources, active.revision, active.firstChanged};
}

std::shared_ptr<const model::KvPageSources> Cache::cutSources(const Request &active) const {
  if (!active.indexPages)
    return nullptr;
  using Chunk = model::KvPageSources::Chunk;
  constexpr uint32_t chunkPages = model::KvPageSources::kChunkPages;
  const auto pages = static_cast<uint32_t>(active.pages.size());
  const uint32_t chunks = (pages + chunkPages - 1) / chunkPages;
  // Only whole chunks before the first changed page can be reused.
  const uint32_t kept = active.sources ? std::min(active.firstChanged / chunkPages,
                                                   static_cast<uint32_t>(active.sources->chunks().size()))
                                       : 0;
  std::vector<std::shared_ptr<const Chunk>> result;
  result.reserve(chunks);
  if (kept)
    result.assign(active.sources->chunks().begin(), active.sources->chunks().begin() + kept);
  for (uint32_t chunk = kept; chunk < chunks; ++chunk) {
    auto cut = std::make_shared<Chunk>();
    const uint32_t end = std::min(pages, (chunk + 1) * chunkPages);
    for (uint32_t page = chunk * chunkPages; page < end; ++page) {
      model::KvPageSource &source = cut->pages[page % chunkPages];
      source = sourceOf(active.pages[page]);
      cut->indexPages += source.indexed();
    }
    result.push_back(std::move(cut));
  }
  return std::make_shared<const model::KvPageSources>(std::move(result), pages);
}

model::KvPageSource Cache::sourceOf(uint32_t page) const {
  if (pool_.form(page) != kv::PageForm::Index)
    return {};
  const uint64_t block = kv_.blockOn(page);
  if (!block || !kv_.slot(block))
    throw std::logic_error("a page of the index form holds no spilled block");
  return {block, tier_->copy(kv_.slot(block))};
}

void Cache::pagesChanged(Request &active, uint32_t first) noexcept {
  active.dirtyFrom = std::min(active.dirtyFrom.value_or(first), first);
}

uint32_t Cache::publishCommittedBlocks(uint64_t requestId,
                                       std::span<const uint32_t> exactTokens,
                                       uint32_t committedTokens,
                                       PromptIdentity identity, uint64_t readBytes) {
  Request &active = request(requestId);
  if (committedTokens > exactTokens.size()) {
    throw std::invalid_argument("committed KV exceeds exact token history");
  }
  const uint32_t fullBlocks = committedTokens / KvCache::pageTokens;
  const uint64_t requiredPages = kv::pagesOf(uint64_t{committedTokens});
  if (requiredPages > active.pages.size()) {
    throw std::logic_error("committed KV has no physical request page");
  }
  if (fullBlocks < active.cachedBlocks.size())
    throw std::logic_error("committed KV history moved backwards");
  // The caller drops the count of a call for replayed blocks alone, so deferred pages wait for one that publishes.
  if (fullBlocks == active.cachedBlocks.size())
    return 0;
  uint32_t swappedTokens = 0;
  // Windowed writers always keep their own pages.
  const auto share = [&](uint32_t index, uint32_t page) {
    kv_.holdPage(page);
    kv_.unholdPage(std::exchange(active.pages[index], page));
    pagesChanged(active, index);
    active.indexPages += pool_.form(page) == kv::PageForm::Index;
    swappedTokens += KvCache::pageTokens;
  };
  std::vector<uint32_t> writerWindow;
  auto &indexed = active.deferredIndices;
  while (active.cachedBlocks.size() < fullBlocks) {
    const uint32_t logical = static_cast<uint32_t>(active.cachedBlocks.size());
    const uint64_t parent = logical ? active.cachedBlocks.back() : 0;
    const uint32_t begin = logical * KvCache::pageTokens;
    identity.images = spansFrom(identity.images, begin);
    windowAtInto(active, logical, writerWindow);
    auto inserted =
        kv_.insert(parent, exactTokens.subspan(begin, KvCache::pageTokens), active.pages[logical],
                   blockIdentity(begin, KvCache::pageTokens, identity.images, identity.salt), writerWindow);
    if (inserted.physicalPage != active.pages[logical]) {
      if (readBytes && !active.indexPages && pool_.form(inserted.physicalPage) == kv::PageForm::Index)
        indexed.push_back(logical);
      else
        share(logical, inserted.physicalPage);
    }
    kv_.retainActive(inserted.id);
    if (!active.cachedBlocks.empty())
      kv_.historyChanged(active.cachedBlocks.back());
    active.cachedBlocks.push_back(inserted.id);
    kv_.historyChanged(inserted.id);
    if (spill_)
      active.heldCopies += holdsCopy(active, logical);
    if (parent)
      kv_.releaseActive(parent);
    if (active.mode == KvMode::Spill) {
      if (kv_.kvCopied(inserted.id))
        returnCommitment(active, 1);
      else
        active.owedCopies.push_back(inserted.id);
    }
  }
  // A deferred page stays the writer's own, so a peer may move the cached Index page back to Full meanwhile.
  const auto covered = [&] { return !indexed.empty() && indexed.size() * bytesPerBlock() >= readBytes; };
  if (covered())
    std::erase_if(indexed, [&](uint32_t index) {
      const uint64_t block = active.cachedBlocks[index];
      const uint32_t page = kv_.page(block);
      return !kv_.matchable(block) || page == KvCache::noPage || pool_.form(page) != kv::PageForm::Index ||
             kv_.transfer(block) != KvCache::Transfer::None;
    });
  if (covered()) {
    for (uint32_t index : indexed)
      share(index, kv_.page(active.cachedBlocks[index]));
    active.heldCopies += static_cast<uint32_t>(indexed.size());
    indexed.clear();
  }
  return swappedTokens;
}

uint64_t Cache::blockAt(uint64_t requestId, uint32_t boundary) const {
  if (!boundary || boundary % KvCache::pageTokens) {
    throw std::invalid_argument("state boundary is not a complete KV block");
  }
  const Request &active = request(requestId);
  const size_t index = boundary / KvCache::pageTokens - 1;
  if (index >= active.cachedBlocks.size()) {
    throw std::out_of_range("state boundary KV block is not published");
  }
  return active.cachedBlocks[index];
}

std::optional<KvCache::TailUnits> Cache::tailUnits(uint64_t kvBlock, std::optional<uint64_t> lane) const {
  KvCache::TailUnits units;
  if (!kv_.unitPages())
    return units;
  const auto found = lane ? requests_.find(*lane) : requests_.end();
  // A base page and its unit are written and taken together, so the lane that holds the page holds its unit.
  for (uint64_t block = kvBlock, index = 0; block && index < window_->windowPages;
       ++index, block = kv_.parent(block)) {
    const uint32_t page = kv_.page(block);
    if (page == KvCache::noPage || kv_.holdsUnit(block))
      continue;
    const uint32_t at = kv_.chainLength(block) - 1;
    if (found == requests_.end())
      return std::nullopt;
    const Request &holder = found->second;
    if (at >= holder.cachedBlocks.size() || holder.cachedBlocks[at] != block || holder.pages[at] != page ||
        holder.windows.front()[at] == KvCache::noPage)
      return std::nullopt;
    units.emplace_back(block, windowAt(holder, at));
  }
  return units;
}

Cache::TailHold::TailHold(Cache &cache, uint64_t kvBlock, std::optional<uint64_t> lane) : cache_(cache) {
  const std::optional<KvCache::TailUnits> units = cache.tailUnits(kvBlock, lane);
  if (!units) {
    ++cache.refusedStates_;
    return;
  }
  cache.kv_.holdTail(kvBlock, true, *units);
  block_ = kvBlock;
}

Cache::TailHold::~TailHold() {
  if (block_)
    cache_.kv_.holdTail(block_, false);
}

void Cache::publishCompositeState(uint64_t kvBlock,
                                  std::shared_ptr<const CompositeState> state,
                                  bool checkpoint, std::optional<uint64_t> lane) {
  const std::optional<KvCache::TailUnits> units = tailUnits(kvBlock, lane);
  if (!units)
    throw std::logic_error("a state's tail holds a block without its window unit");
  const KvCache::DeferredReleases scope{kv_};
  states_.publishCompositeState(kvBlock, std::move(state), checkpoint, *units);
}

bool Cache::publishStateToDisk(uint64_t kvBlock, const StateWriter &write, bool checkpoint,
                               std::optional<uint64_t> lane) {
  const std::optional<KvCache::TailUnits> units = tailUnits(kvBlock, lane);
  if (!units)
    throw std::logic_error("a state's tail holds a block without its window unit");
  const KvCache::DeferredReleases scope{kv_};
  return states_.publishStateToDisk(kvBlock, write, checkpoint, *units);
}

TokenAdmission Cache::ensureTokens(uint64_t requestId, uint64_t tokenCount,
                                   uint64_t writtenTokens, std::array<uint32_t, kv::kPageForms> held) {
  Request &active = request(requestId);
  const uint64_t needed64 = kv::pagesOf(tokenCount);
  if (needed64 > std::numeric_limits<uint32_t>::max())
    throw std::invalid_argument("KV target exceeds the page id range");
  const uint32_t needed = static_cast<uint32_t>(needed64);
  const auto previousSize = static_cast<uint32_t>(active.pages.size());
  if (needed <= previousSize)
    return {};
  // Before the new pages, so that two chunks' units are never held at once.
  leavePassedUnits(active);
  std::vector<uint32_t> acquired;
  const uint32_t count = needed - previousSize, kept = held[static_cast<size_t>(kv::PageForm::Full)];
  const uint32_t blockPages = kv_.blockPages();
  const TokenAdmission admission = admitPages(count * blockPages, acquired, kv::PageForm::Full, kept);
  if (!admission.granted())
    return admission;
  const auto full = static_cast<uint32_t>(std::min(writtenTokens, tokenCount) / KvCache::pageTokens);
  if (full > previousSize) active.unclearedEnd = full;
  for (uint32_t index = (std::max(full, previousSize) - previousSize) * blockPages; index < acquired.size(); ++index)
    pool_.clearPage(acquired[index]);
  for (uint32_t block = 0; block < count; ++block) {
    active.pages.push_back(acquired[block * blockPages]);
    for (uint32_t table = 0; table < active.windows.size(); ++table)
      active.windows[table].push_back(acquired[block * blockPages + 1 + table]);
  }
  pagesChanged(active, previousSize);
  return {};
}

void Cache::trimSpillReservation(uint64_t requestId, uint32_t pages) {
  Request &active = request(requestId);
  if (active.mode != KvMode::Spill || pages < active.cachedBlocks.size())
    throw std::logic_error("cannot trim a published page or a non-spilling lane");
  if (pages >= active.pages.size())
    return;
  for (uint32_t page : std::span(active.pages).subspan(pages))
    kv_.unholdPage(page);
  active.pages.resize(pages);
  active.unclearedEnd = std::min(active.unclearedEnd, pages);
  pagesChanged(active, pages);
}

std::vector<uint32_t> Cache::windowAt(const Request &active, uint32_t index) {
  std::vector<uint32_t> window;
  windowAtInto(active, index, window);
  return window;
}

void Cache::windowAtInto(const Request &active, uint32_t index, std::vector<uint32_t> &window) {
  window.clear();
  for (const std::vector<uint32_t> &table : active.windows)
    window.push_back(table[index]);
}

uint32_t Cache::windowStart(const Request &active) const noexcept {
  const auto published = static_cast<uint32_t>(active.cachedBlocks.size());
  return published - std::min(published, window_->windowPages);
}

TokenAdmission Cache::admitPages(uint32_t count, std::vector<uint32_t> &pages,
                                  kv::PageForm form, uint32_t held) {
  KvPageAcquisition acquired = pool_.acquirePages(count, form, held);
  if (!acquired.granted())
    return {TokenAdmissionFailure::Denied, count, pool_.freePageCount(form), acquired.failure, form};
  pages = std::move(acquired.pages);
  return {};
}

Returning Cache::returningOf(std::optional<std::span<const uint64_t>> requestIds) const {
  Returning result;
  std::vector<const Request *> holders;
  if (requestIds)
    for (const uint64_t id : *requestIds)
      if (const auto found = requests_.find(id); found != requests_.end())
        holders.push_back(&found->second);
  const auto own = [&](uint64_t block) {
    if (!requestIds)
      return true;
    const uint32_t index = kv_.chainLength(block) - 1;
    return std::ranges::any_of(holders, [&](const Request *active) {
      return index < active->cachedBlocks.size() && active->cachedBlocks[index] == block &&
             active->pages[index] == kv_.page(block);
    });
  };
  uint32_t spilling = 0;
  const std::unordered_set<uint64_t> freeing = freeingDemotions();
  for (const Write &write : writes_) {
    if (!own(write.block))
      continue;
    // A demotion lands a page only where the page frees with it; every one counts as a transfer.
    if (write.write == model::WriteClass::Reclaim)
      result.landingPages[static_cast<size_t>(pool_.form(kv_.page(write.block)))] +=
          write.unit || freeing.contains(write.block) ? writePages(write) : 0;
    else if (spill_ && spillsOnLanding(write))
      ++spilling;
    else
      continue;
    ++result.transfers;
    result.oldestMilliseconds = std::max(result.oldestMilliseconds, millisecondsSince(write.started));
  }
  result.transfers += !requestIds && states_.writing();
  constexpr auto full = static_cast<size_t>(kv::PageForm::Full);
  result.landingPages[full] += std::min(spilling, pool_.freePageCount(kv::PageForm::Index));
  if (spill_ && spill_->always && writes(model::WriteClass::Spill)) {
    // Requests on one prefix each owe its blocks, so count a block once.
    std::unordered_set<uint64_t> owed;
    for (const auto &[_, holder] : requests_)
      if (holder.mode == KvMode::Spill && (!requestIds || std::ranges::find(holders, &holder) != holders.end()))
        for (const uint64_t block : holder.owedCopies)
          if (kv_.transfer(block) == KvCache::Transfer::None && spillable(block))
            owed.insert(block);
    result.owedPages[full] = static_cast<uint32_t>(owed.size());
  }
  for (const kv::PageForm form : kv::kAllPageForms)
    result.landingBytes += extentsCompleted(form, result.landingPages[static_cast<size_t>(form)]);
  // The owed pages come on top of every landing, so that the free pages are counted once.
  const uint32_t landing = requestIds ? returningOf(std::nullopt).landingPages[full] : result.landingPages[full];
  result.owedBytes = extentsCompleted(kv::PageForm::Full, result.owedPages[full], landing);
  return result;
}

uint32_t Cache::convertiblePages(uint64_t requestId) const {
  if (!spill_)
    return 0;
  const Request &active = request(requestId);
  uint32_t pages = 0;
  for (uint32_t index = 0; index < active.cachedBlocks.size(); ++index) {
    const uint32_t page = active.pages[index];
    const uint64_t block = active.cachedBlocks[index];
    pages += pool_.form(page) == kv::PageForm::Full && kv_.page(block) == page && spillable(block, {}, &active);
  }
  return pages;
}

uint32_t Cache::residentChainPages(std::span<const uint64_t> chain) const {
  uint32_t pages = 0;
  for (const uint64_t block : chain) {
    const uint32_t page = kv_.page(block);
    pages += page != KvCache::noPage && pool_.form(page) != kv::PageForm::Index;
  }
  return pages;
}

Need Cache::growthNeed(uint32_t blocks, uint32_t windowBlocks) const {
  constexpr kv::PageForm full = kv::PageForm::Full;
  const uint32_t pages = static_cast<uint32_t>(kvBlockPages(kv_.unitPages(), blocks, windowBlocks));
  const uint64_t extent = pool_.extentPages();
  const uint32_t free = pool_.freePageCount(full);
  const uint64_t beyond = pages - std::min(pages, free);
  Need need{.bytes = (beyond + extent - 1) / extent * extent * pool_.bytesPerPage(full), .kv = true};
  need.keptPages[static_cast<size_t>(full)] = std::min(pages, free);
  return need;
}

uint64_t Cache::growthPages(uint64_t bytes) const {
  constexpr kv::PageForm full = kv::PageForm::Full;
  const uint64_t extent = pool_.extentPages();
  return (pool_.freePageCount(full) + bytes / (extent * pool_.bytesPerPage(full)) * extent) / kv_.blockPages();
}

bool Cache::freesOnLanding(uint64_t block, const std::unordered_set<uint64_t> &freeing) const {
  return kv_.leafOnceChildrenLeave(block) && !states_.stateResident(block) && !pool_.pageActive(kv_.page(block)) &&
         (kv_.residentLeaf(block) || std::ranges::all_of(kv_.children(block), [&](uint64_t child) {
            return kv_.page(child) == KvCache::noPage || freeing.contains(child);
          }));
}

std::unordered_set<uint64_t> Cache::freeingDemotions() const {
  std::unordered_set<uint64_t> freeing;
  for (const Write &write : writes_)
    if (write.write == model::WriteClass::Reclaim && !write.unit && freesOnLanding(write.block, freeing))
      freeing.insert(write.block);
  return freeing;
}

uint32_t Cache::writePages(const Write &write) const {
  if (write.unit)
    return kv_.unitLeaving(write.block) ? kv_.unitPages() : 0;
  return kv_.pagesHeld(write.block);
}

std::array<uint32_t, kv::kPageForms> Cache::demotedPages() const {
  std::array<uint32_t, kv::kPageForms> pages{};
  const std::unordered_set<uint64_t> freeing = freeingDemotions();
  for (const Write &write : writes_)
    if (write.write == model::WriteClass::Reclaim && (write.unit || freeing.contains(write.block)))
      pages[static_cast<size_t>(pool_.form(kv_.page(write.block)))] += writePages(write);
  return pages;
}

std::array<uint32_t, kv::kPageForms> Cache::demotionPages() const noexcept {
  std::array<uint32_t, kv::kPageForms> pages{};
  for (const Write &write : writes_)
    if (write.write == model::WriteClass::Reclaim && !pool_.pageActive(kv_.page(write.block)))
      pages[static_cast<size_t>(pool_.form(kv_.page(write.block)))] += write.unit ? kv_.unitPages()
                                                                                  : kv_.pagesHeld(write.block);
  return pages;
}

uint64_t Cache::extentsCompleted(kv::PageForm form, uint32_t pages, uint32_t beside) const noexcept {
  const uint32_t extent = pool_.extentPages();
  return uint64_t{completedExtents(pool_.freePageCount(form) + beside, pages, extent, false)} * extent *
         pool_.bytesPerPage(form);
}

Cache::Walk Cache::walkFor(const VictimQuery &query) const {
  using Reuse = TakeRights::CertainReuse;
  using Reserves = TakeRights::Reserves;
  const TakeRights &rights = query.rights;
  const Need &need = query.need;
  Walk walk;
  // The claim's rights become filters here; no block is marked.
  walk.scope.upTo = rights.inUse ? ReclaimClass::InUse : ReclaimClass::Ordinary;
  walk.keepResumePoint = rights.certainReuse == Reuse::None;
  walk.restored = rights.certainReuse == Reuse::All ? nullptr : &wanted_;
  walk.reused = query.kept;
  walk.timing = rights.waitsForWrites ? ReclaimTiming::CanWait : ReclaimTiming::Immediate;
  walk.drops = !rights.waitsForWrites;
  walk.keepRunway = rights.reserves == Reserves::None;
  // A state's buffers cover a need of bytes only once they leave the model's pool.
  walk.statesAreUnits = need.lacksStateBuffers() || (need.bytes && !need.hostRefused);
  if (need.bytes && !need.hostRefused) {
    // The engine's limit refused the bytes: one released extent covers them, whatever pages they were for.
    walk.device = true;
    if (rights.inUse && !query.contended && (need.pages || need.stateBuffers))
      walk.requestId = query.requestId;
    walk.inPlace = need.pages != 0;
    walk.bytes = need.bytes;
    walk.inPlacePages = need.pages;
    walk.refused = Shortfall{pool_.extentPages(), kv::PageForm::Full};
    // Releasing the extent of pages a claim counts on would give bytes for an extent then allocated again.
    const auto some = [](uint32_t each) { return each != 0; };
    if (need.pages || std::ranges::any_of(need.keptPages, some) || std::ranges::any_of(query.movedInto, some)) {
      walk.form = need.form;
      for (const kv::PageForm form : kv::kAllPageForms) {
        const auto each = static_cast<size_t>(form);
        const uint64_t takes =
            uint64_t{form == need.form && need.pages ? pool_.freePageCount(form) : need.keptPages[each]} +
            query.movedInto[each];
        walk.keptPages[each] = static_cast<uint32_t>(std::min<uint64_t>(pool_.freePageCount(form), takes));
      }
    }
  } else if (need.pages) {
    // A page scan takes no state on its own, as none frees a page, except in a windowed layout.
    walk.pages = need.pages;
    walk.form = need.form;
    walk.scope.pagesOnly = need.hostRefused && !kv_.unitPages();
    walk.refused = Shortfall{need.pages, need.form};
  } else if (need.lacksStateBuffers() || need.hostRefused) {
    walk.scope.statesOnly = true;
    walk.refused = Shortfall{};
  }
  return walk;
}

std::optional<Cache::WalkUnit> Cache::nextUnit(const Walk &walk, WalkCursor &cursor, TailScan *tails) const {
  if (checkAnswers_)
    checkKept();
  using Phase = WalkCursor::Phase;
  const WalkScope &scope = walk.scope;
  const auto give = [&](Unit unit, CacheEvictionCandidate candidate) {
    cursor.last = unit;
    cursor.lastCandidate = candidate;
    return WalkUnit{unit, candidate};
  };
  const auto moveOn = [&](Phase next) {
    cursor = WalkCursor{.phase = next};
  };
  for (;; ++searchVisits_) {
    // Advance past the unit given last only now, once the caller has tried it.
    const std::optional<Unit> last = std::exchange(cursor.last, std::nullopt);
    switch (cursor.phase) {
    case Phase::Checkpoints: {
      // Checkpoints no running lane recovers from save the least.
      if (scope.pagesOnly) {
        moveOn(phaseAfter(walk, Phase::Checkpoints));
        continue;
      }
      if (!cursor.started) {
        cursor.state = states_.checkpointCandidate();
        cursor.started = true;
      } else if (last == Unit::Checkpoint) {
        cursor.state = states_.checkpointCandidate(cursor.lastCandidate);
      }
      while (cursor.state && recoveryPoint(cursor.state->id))
        cursor.state = states_.checkpointCandidate(cursor.state);
      if (cursor.state)
        return give(Unit::Checkpoint, *cursor.state);
      moveOn(phaseAfter(walk, Phase::Checkpoints));
      continue;
    }
    case Phase::DeadLeaves:
      // Leaves no state restores through save no prefill and free their page with no IO.
      if (!cursor.started) {
        cursor.leaf = kv_.leafCandidate({.dead = true}, 0);
        cursor.started = true;
      } else if (last == Unit::DeadLeaf) {
        cursor.leaf = kv_.leafCandidate({.dead = true}, cursor.lastCandidate.id);
      }
      if (cursor.leaf)
        return give(Unit::DeadLeaf, *cursor.leaf);
      moveOn(phaseAfter(walk, Phase::DeadLeaves));
      continue;
    case Phase::Tails: {
      if (tails && tails->exhausted && !checkAnswers_) {
        moveOn(phaseAfter(walk, Phase::Tails));
        continue;
      }
      // Judged again at each step: a release changes which later ones free units.
      if (!cursor.started) {
        cursor.started = true;
        cursor.state.reset();
      }
      if (const std::optional<CacheEvictionCandidate> next =
              nextTailRelease(walk, cursor.tails, cursor.state, {}, {}, {},
                              tails ? &tails->pending : nullptr)) {
        if (tails && tails->exhausted)
          throw std::logic_error("a release appeared after an exhausted tail scan");
        cursor.state = *next;
        return give(Unit::Tail, *next);
      }
      if (cursor.tails == TailRelease::History) {
        cursor = WalkCursor{.phase = Phase::Tails, .tails = TailRelease::BehindLanes};
        continue;
      }
      if (tails)
        tails->exhausted = true;
      moveOn(phaseAfter(walk, Phase::Tails));
      continue;
    }
    case Phase::Unwritten:
      // Units held only for points on the SSD leave once their window parts are written.
      if (!walk.writes || walk.timing != ReclaimTiming::CanWait || !takesCacheWrites()) {
        moveOn(phaseAfter(walk, Phase::Unwritten));
        continue;
      }
      if (!cursor.started) {
        cursor.leaf = kv_.unwrittenUnitCandidate(0);
        cursor.started = true;
      } else if (last == Unit::Unwritten) {
        cursor.leaf = kv_.contains(cursor.lastCandidate.id) ? kv_.unwrittenUnitCandidate(cursor.lastCandidate.id)
                                                            : kv_.unwrittenUnitCandidate(0);
      }
      while (cursor.leaf &&
             ((kv_.keeps(cursor.leaf->id) & keptChains(walk, scope.upTo)) || !unitTakes(walk, cursor.leaf->id)))
        cursor.leaf = kv_.unwrittenUnitCandidate(cursor.leaf->id);
      if (cursor.leaf)
        return give(Unit::Unwritten, *cursor.leaf);
      moveOn(phaseAfter(walk, Phase::Unwritten));
      continue;
    case Phase::History:
    case Phase::ByUse:
    case Phase::InUse: {
      const bool inUse = cursor.phase == Phase::InUse, history = cursor.phase == Phase::History;
      if (inUse && scope.upTo == ReclaimClass::Ordinary) {
        moveOn(Phase::Done);
        continue;
      }
      const Unit state = inUse ? Unit::UsedState : Unit::State;
      const Unit leaf = inUse ? Unit::UsedLeaf : Unit::Leaf;
      const Unit leafState = inUse ? Unit::UsedLeafState : Unit::LeafState;
      // Superseded history has a phase of its own; the others go by what their leaving costs, then by recency.
      using Pass = WalkCursor::Pass;
      const bool split = !history;
      const Pass pass = cursor.pass;
      const auto stateAfter = [&](std::optional<CacheEvictionCandidate> after) {
        if (pass == Pass::Recovery) {
          auto checkpoint = states_.checkpointCandidate(after);
          while (checkpoint && !recoveryPoint(checkpoint->id))
            checkpoint = states_.checkpointCandidate(checkpoint);
          return checkpoint;
        }
        const auto next = [&](std::optional<CacheEvictionCandidate> each) {
          return inUse ? states_.inUseCandidate(each) : states_.ordinaryCandidate(each);
        };
        auto state = next(after);
        while (state && (needsFirstWrite(walk, state->id) || (!inUse && !ordinaryTakes(walk, state->id, history)) ||
                         (split && lostOnLeaving(state->id) != (pass == Pass::Lost))))
          state = next(state);
        return state;
      };
      // Leaves a state restores through: lost without a copy or a demotion. writeAhead and nextStepUnit judge alike.
      const bool demotes = takesCacheWrites() && walk.timing == ReclaimTiming::CanWait && !cursor.demotionsHeld;
      const KvCache::LeafWalk leaves{
          .inUse = inUse, .withStateInRam = scope.pagesOnly, .copiedOnly = pass == Pass::NoLoss && !demotes};
      const auto leafFrom = [&](uint64_t after) -> std::optional<CacheEvictionCandidate> {
        if (pass == Pass::Recovery || (pass == Pass::Lost && takesCacheWrites()))
          return std::nullopt;
        std::optional<CacheEvictionCandidate> each = kv_.leafCandidate(leaves, after);
        while (each && pass == Pass::Lost && kv_.copyHoldsPages(each->id))
          each = kv_.leafCandidate(leaves, each->id);
        return each;
      };
      const Unit stateUnit = pass == Pass::Recovery ? Unit::Checkpoint : state;
      if (!cursor.started) {
        // A page scan takes a state only where it sits on the leaf that goes next.
        if (!scope.pagesOnly)
          cursor.state = stateAfter(std::nullopt);
        if (!scope.statesOnly && !history)
          cursor.leaf = leafFrom(0);
        cursor.started = true;
      } else if (last == stateUnit) {
        cursor.state = stateAfter(cursor.lastCandidate);
      } else if (last == leaf || last == leafState) {
        cursor.leaf = leafFrom(cursor.lastCandidate.id);
      }
      if (cursor.restartLeaves) {
        cursor.restartLeaves = false;
        cursor.leaf = scope.statesOnly || history ? std::nullopt : leafFrom(0);
      }
      if (cursor.statesHeld)
        cursor.state.reset();
      // Compares the two heads alone: a state passed over does not hold the checkpoint back.
      if (pass == Pass::Recovery && walk.requestId && cursor.state && last != Unit::State)
        if (auto idle = cheaperIdlePoint(walk.requestId, cursor.state->id))
          return give(Unit::State, *idle);
      if (cursor.state && (!cursor.leaf || cursor.state->lastUsed <= cursor.leaf->lastUsed))
        return give(stateUnit, *cursor.state);
      if (cursor.leaf)
        return give(scope.pagesOnly && states_.stateResident(cursor.leaf->id) ? leafState : leaf, *cursor.leaf);
      // What a unit of the phase waits for holds back the rest of it.
      if (split && pass != Pass::Lost)
        cursor = WalkCursor{.phase = cursor.phase,
                            .pass = pass == Pass::NoLoss && !inUse ? Pass::Recovery : Pass::Lost,
                            .statesHeld = cursor.statesHeld,
                            .demotionsHeld = cursor.demotionsHeld};
      else
        moveOn(phaseAfter(walk, cursor.phase));
      continue;
    }
    case Phase::Done:
      return std::nullopt;
    }
  }
}

std::optional<Cache::WalkUnit> Cache::nextStepUnit(const Walk &walk, WalkCursor &cursor, TailScan *tails) const {
  const MemoScope scope{*this};
  for (std::optional<WalkUnit> unit; (unit = nextUnit(walk, cursor, tails));) {
    ++searchVisits_;
    if (!kept(*unit, walk))
      return unit;
  }
  return std::nullopt;
}

Cache::WalkCursor Cache::cursorAfter(Unit unit, uint64_t block) const {
  using Phase = WalkCursor::Phase;
  const bool known = unit == Unit::Checkpoint || unit == Unit::State || unit == Unit::UsedState;
  if (!known || !states_.contains(block))
    return WalkCursor{.phase = Phase::Done};
  const Phase phase = unit == Unit::State       ? (freeHistory(block) ? Phase::History : Phase::ByUse)
                      : unit == Unit::UsedState ? Phase::InUse
                      : recoveryPoint(block)    ? Phase::ByUse
                                                : Phase::Checkpoints;
  using Pass = WalkCursor::Pass;
  return WalkCursor{.phase = phase,
                    .pass = phase != Phase::ByUse && phase != Phase::InUse ? Pass::NoLoss
                            : unit == Unit::Checkpoint                     ? Pass::Recovery
                            : lostOnLeaving(block)                         ? Pass::Lost
                                                                           : Pass::NoLoss,
                    .started = true,
                    .last = unit,
                    .lastCandidate = {block, states_.lastUsed(block)}};
}

void Cache::holdAfter(const Walk &walk, WalkCursor &cursor, const StateCache::Reclaims &states) const {
  // A state waits for the staging buffer, a write in flight or its own write in place; with none of them none waits.
  if (!states.staged && !states.later && !states_.writing())
    return;
  using Phase = WalkCursor::Phase;
  const auto waits = [&](uint64_t block) {
    return stateReclaim(walk, block, states.staged).when == StateReclaim::When::Later;
  };
  if (cursor.phase == Phase::Checkpoints && cursor.last == Unit::Checkpoint && waits(cursor.lastCandidate.id)) {
    cursor = WalkCursor{.phase = phaseAfter(walk, cursor.phase)};
    return;
  }
  if (cursor.phase != Phase::ByUse && cursor.phase != Phase::InUse)
    return;
  using Pass = WalkCursor::Pass;
  const bool inUse = cursor.phase == Phase::InUse;
  const CacheEvictionCandidate at = cursor.lastCandidate;
  const bool atState = cursor.last == Unit::State || cursor.last == Unit::UsedState;
  for (std::optional<CacheEvictionCandidate> state = inUse ? states_.inUseCandidate() : states_.ordinaryCandidate();
       state; state = inUse ? states_.inUseCandidate(state) : states_.ordinaryCandidate(state)) {
    const Pass pass = lostOnLeaving(state->id) ? Pass::Lost : Pass::NoLoss;
    const bool before =
        pass < cursor.pass ||
        (pass == cursor.pass &&
         (state->lastUsed < at.lastUsed || (state->lastUsed == at.lastUsed && (!atState || state->id <= at.id))));
    if (before && !kept({inUse ? Unit::UsedState : Unit::State, *state}, walk) && (inUse || !freeHistory(state->id)) &&
        waits(state->id)) {
      cursor.statesHeld = true;
      cursor.state.reset();
      return;
    }
  }
}

bool Cache::kept(const WalkUnit &unit, const Walk &walk) const {
  const uint64_t block = unit.candidate.id;
  const bool resumePoint = walk.keepResumePoint && block == states_.resumePoint();
  switch (unit.unit) {
  case Unit::Checkpoint:
  case Unit::State:
    return resumePoint || walk.keepsState(block);
  case Unit::LeafState:
  case Unit::UsedLeafState:
    return resumePoint || walk.keepsBlock(block, kv_.keeps(block));
  case Unit::Tail:
    return resumePoint || walk.keepsState(block);
  case Unit::Leaf:
  case Unit::UsedLeaf:
    return walk.keepsBlock(block, kv_.keeps(block));
  default:
    return false;
  }
}

// A byte step without writes skips an unwritten first point, superseded or not; a page step also prices skipped units.
bool Cache::needsFirstWrite(const Walk &walk, uint64_t id) const {
  return !walk.writes && walk.device && !walk.inPlace && kv_.unitPages() && takesCacheWrites() &&
         states_.reclaimWrites(id) && !kv_.previousState(id, sparseHistoryTokens_ / KvCache::pageTokens);
}

bool Cache::lostOnLeaving(uint64_t block) const {
  return !states_.onDisk(block) && !states_.reclaimWrites(block);
}

// Tests the blocks below `block`, descending only where a state remains.
template <class Predicate>
bool Cache::anyOnStatePath(uint64_t block, const Predicate &matches) const {
  for (std::vector<uint64_t> pending = kv_.children(block); !pending.empty();) {
    const uint64_t at = pending.back();
    pending.pop_back();
    ++searchVisits_;
    if (matches(at))
      return true;
    if (kv_.stateBelow(at))
      for (const uint64_t child : kv_.children(at))
        pending.push_back(child);
  }
  return false;
}

bool Cache::ordinaryTakes(const Walk &walk, uint64_t block, bool history, const std::unordered_set<uint64_t> &released,
                          const KvCache::Gone &gone, const std::unordered_set<uint64_t> &evicted) const {
  // Otherwise a page need would cost a conversation the state it falls back to and gain no page.
  const auto left = gone.find(block);
  const bool serves = walk.statesAreUnits ||
                      kv_.windowPins(block) > (left == gone.end() ? 0 : left->second.first) ||
                      (!walk.scope.statesOnly && kv_.residentLeaf(block));
  const auto keptBelow = [&] {
    return kv_.stateBelow(block) && anyOnStatePath(block, [&](uint64_t at) {
      return states_.stateResident(at) && !released.contains(at);
    });
  };
  return (serves || (!history && !keptBelow())) && freeHistory(block, evicted) == history;
}

bool Cache::freeHistory(uint64_t block, const std::unordered_set<uint64_t> &gone) const {
  return superseded(block, gone) && !releaseMode(block, gone).writes;
}

std::optional<CacheEvictionCandidate> Cache::cheaperIdlePoint(uint64_t requestId, uint64_t point) const {
  const auto first = states_.checkpointCandidate();
  const auto idle = states_.ordinaryCandidate();
  const size_t depth = first && first->id == point ? depthOnChain(requestId, point) : 0;
  if (!depth || !idle || pool_.pageActive(kv_.page(idle->id)) || kv_.stateBelow(idle->id) ||
      kv_.head(idle->id) || !lostOnLeaving(idle->id) ||
      idle->id == states_.resumePoint() || wanted_.holds(idle->id))
    return std::nullopt;
  const size_t cost = kv_.chainLength(idle->id);
  // Losing the idle point costs at most its full prefix; the lane may lose more, even with an earlier point.
  if (depth <= cost || stateTokens(std::span(request(requestId).cachedBlocks).subspan(depth - cost - 1, cost)))
    return std::nullopt;
  return idle;
}

size_t Cache::depthOnChain(uint64_t requestId, uint64_t block) const {
  const auto lane = requests_.find(requestId);
  const size_t depth = kv_.chainLength(block);
  return lane != requests_.end() && depth && depth <= lane->second.cachedBlocks.size() &&
                 lane->second.cachedBlocks[depth - 1] == block
             ? depth
             : 0;
}

bool Cache::holdsSpare() const noexcept {
  const auto first = states_.checkpointCandidate();
  return first && states_.spare(first->id);
}

bool Cache::retireSpare() noexcept {
  return holdsSpare() && states_.retireCheckpointState(states_.checkpointState(states_.checkpointCandidate()->id));
}

void Cache::retireSpares(uint64_t requestId) noexcept {
  if (const auto lane = requests_.find(requestId); lane != requests_.end())
    for (const uint64_t block : lane->second.cachedBlocks)
      if (states_.spare(block))
        states_.retireCheckpointState(states_.checkpointState(block));
}

bool Cache::recoveryPoint(uint64_t block) const {
  // A spare is no lane's way back, though its page may be in use.
  return !states_.spare(block) && pool_.pageActive(kv_.page(block)) && !states_.onDisk(block) &&
         !states_.reclaimWrites(block) && !superseded(block);
}

Cache::WalkCursor::Phase Cache::phaseAfter(const Walk &walk, WalkCursor::Phase phase) const {
  using Phase = WalkCursor::Phase;
  // The order of giving up, shared by the walk and its count.
  constexpr std::array order{Phase::Checkpoints, Phase::DeadLeaves, Phase::History, Phase::Tails,
                             Phase::Unwritten,   Phase::ByUse,      Phase::InUse,   Phase::Done};
  // A walk for states' buffers needs no freed units.
  const auto applies = [&](Phase each) {
    const bool units = each == Phase::Tails || each == Phase::Unwritten;
    return (each != Phase::DeadLeaves && !units) ||
           (!walk.scope.statesOnly && (!units || kv_.unitPages()));
  };
  auto at = std::ranges::find(order, phase);
  if (at == order.end() || *at == Phase::Done)
    return Phase::Done;
  while (!applies(*++at)) {
  }
  return *at;
}

bool Cache::certainReuse(uint64_t block) const {
  return block == states_.resumePoint() || std::ranges::find(wanted_.states(), block) != wanted_.states().end();
}

Cache::StateReclaim Cache::stateReclaim(const Walk &walk, uint64_t block, uint64_t staged,
                                        const std::unordered_set<uint64_t> &gone) const {
  using When = StateReclaim::When;
  const bool evict = releaseMode(block, gone).evict;
  const bool write = states_.reclaimWrites(block) && !evict;
  const bool busy = !states_.stages(block) || (staged && staged != block);
  if (write && (!walk.writes || (walk.timing == ReclaimTiming::Immediate && busy)))
    return {When::PassedOver, true};
  // Must match reclaim(): a write waits unless the staging buffer takes it, an unwritten release for its copy ahead.
  const bool later = write ? busy : evict ? states_.writing(block) : states_.reclaimOutcome(block).pending;
  return {later ? When::Later : When::Now, write || later};
}

std::vector<uint64_t> Cache::keptStates(const Walk &walk) const {
  std::vector<uint64_t> kept;
  if (const uint64_t point = walk.keepResumePoint ? states_.resumePoint() : 0)
    kept.push_back(point);
  for (const RestoredChains *chains : {walk.restored, walk.reused})
    if (chains)
      kept.insert(kept.end(), chains->states().begin(), chains->states().end());
  return kept;
}

KvCache::Keeps Cache::keptChains(const Walk &walk, ReclaimClass upTo) noexcept {
  using Keep = KvCache::Keep;
  KvCache::Keeps chains = 0;
  if (upTo != ReclaimClass::InUse)
    chains |= KvCache::keepBit(Keep::Used);
  if (walk.restored)
    chains |= KvCache::keepBit(Keep::Wanted);
  if (walk.keepResumePoint)
    chains |= KvCache::keepBit(Keep::ResumePoint);
  return chains;
}

StateCache::Reclaims Cache::walkedStates(const Walk &walk, ReclaimClass upTo) const {
  const MemoScope scope{*this};
  std::function<bool(uint64_t)> drops;
  if (walk.drops)
    drops = [&](uint64_t block) { return !keptLeaving(block, {}, true, nullptr); };
  return states_.reclaims(upTo == ReclaimClass::InUse, keptStates(walk), drops);
}

StateEviction Cache::reclaimState(const Walk &walk, uint64_t block) {
  if (stateReclaim(walk, block).when == StateReclaim::When::PassedOver)
    return {};
  return releaseState(block, releaseMode(block).evict);
}

KvCache::PinRelease Cache::pinRelease(uint64_t block, bool evict) const {
  const bool ram = states_.stateResident(block) && !countDemoted(block), disk = states_.onDisk(block);
  if (evict)
    return {.ram = ram, .disk = disk};
  return {.ram = ram, .written = ram && !disk && states_.reclaimWrites(block)};
}

Cache::Worth Cache::writeWorth(uint64_t block, const std::unordered_set<uint64_t> &gone) const {
  return {.rank = static_cast<uint8_t>(!states_.inUse(block) && superseded(block, gone) ? 1 : 2),
          .lastUse = kv_.lastUsed(block)};
}

Cache::ReleaseMode Cache::releaseMode(uint64_t block, const std::unordered_set<uint64_t> &gone,
                                      const uint64_t *below) const {
  if (!states_.stateResident(block) || countDemoted(block))
    return {.evict = true};
  const KvCache::PinRelease release = pinRelease(block, false);
  // Its state's write, or its tail's window parts' after a count's releases before it.
  const KvCache::Gone *const pinsGone = supersededMemo_ ? supersededMemo_->pinsGone : nullptr;
  const bool writes = release.written || kv_.freedCounts(block, release, pinsGone).written != 0;
  if (!keptLeaving(block, gone, writes, below))
    return {.evict = true, .worth = writeWorth(block, gone)};
  return {.evict = false, .writes = writes, .worth = writeWorth(block, gone)};
}

bool Cache::keptLeaving(uint64_t block, const std::unordered_set<uint64_t> &gone, bool writes,
                        const uint64_t *below) const {
  // A landed copy stays. Unused history is written only where sparse history keeps it; it may lack window parts.
  std::optional<bool> lacks;
  const auto lacking = [&] {
    if (!lacks) {
      if (supersededMemo_) {
        const auto [at, added] = supersededMemo_->tailLanded.try_emplace(block);
        if (added)
          at->second = tailLanded(block);
        lacks = !at->second;
      } else {
        lacks = !tailLanded(block);
      }
    }
    return *lacks;
  };
  if (!takesCacheWrites() && lacking())
    return false;
  if (writeWorth(block, gone).rank != 1)
    return true;
  if (!writes && !lacking())
    return true;
  // Queued parts are being written: the point stays until they land, whatever was written below it since.
  if (windowsAhead_.contains(block))
    return true;
  if (!historyWritten(block, gone, below))
    return false;
  // In RAM, its release queues the missing parts.
  return states_.stateResident(block) || !lacking();
}

bool Cache::copyStays(uint64_t block, const std::unordered_set<uint64_t> &gone, const uint64_t *below) const {
  if (states_.stateResident(block) && !countDemoted(block))
    return (states_.onDisk(block) || states_.reclaimWrites(block)) && !releaseMode(block, gone, below).evict;
  // On the SSD alone, all it can lack is its window parts.
  return states_.onDisk(block) && keptLeaving(block, gone, false, below);
}

bool Cache::historyWritten(uint64_t block, const std::unordered_set<uint64_t> &gone, const uint64_t *below) const {
  // A chain's first point is written, then one past the spacing from the nearest copy below it.
  const uint64_t from = below ? *below : copiedBelow(block, gone);
  return !from || uint64_t{kv_.chainLength(block) - kv_.chainLength(from)} * KvCache::pageTokens >
                      sparseHistoryTokens_;
}

uint64_t Cache::copiedBelow(uint64_t block, const std::unordered_set<uint64_t> &gone) const {
  // The memo holds only for the same set of evicted states.
  const bool memo = supersededMemo_ && (gone.empty() ? !supersededMemo_->gone : supersededMemo_->gone == &gone);
  if (memo)
    if (const auto found = supersededMemo_->copied.find(block); found != supersededMemo_->copied.end())
      return found->second;
  // The first survivor within the spacing keeps its copy or defers to its own predecessor.
  uint64_t copied = 0;
  const uint32_t depth = kv_.chainLength(block), spacing = sparseHistoryTokens_ / KvCache::pageTokens;
  const auto previous = [&](uint64_t id) { return kv_.previousState(id, spacing - (depth - kv_.chainLength(id))); };
  for (uint64_t id = previous(block); id; id = previous(id)) {
    ++searchVisits_;
    if (gone.contains(id))
      continue;
    const uint64_t under = copiedBelow(id, gone);
    copied = copyStays(id, gone, &under) ? id : under;
    break;
  }
  if (memo)
    supersededMemo_->copied.emplace(block, copied);
  return copied;
}

StateEviction Cache::releaseState(uint64_t block, bool evict, bool counted) {
  KvCache::Gone gone;
  const size_t freedNow = checkAnswers_ ? kv_.freedBy(block, gone, pinRelease(block, evict)).now.size() : 0;
  const bool ahead = !evict && writeWorth(block).rank == 1 && !tailLanded(block);
  const uint64_t before = kv_.unitsFreed();
  // A write may make the quota give copies up, so what it frees is not counted.
  const bool writes = !evict && states_.reclaimWrites(block);
  StateEviction eviction{.evicted = true};
  if (evict)
    states_.evict(block);
  else
    eviction = states_.reclaim(block);
  // Under test, a release must free exactly what its count names.
  const uint64_t took = kv_.unitsFreed() - before;
  if (!writes && counted && !quotaGaveUpState_)
    unitsReleased_ += took;
  if (checkAnswers_ && !writes && eviction.evicted && took != freedNow)
    throw std::logic_error("a state's release freed " + std::to_string(took) +
                           " window units where its count names " + std::to_string(freedNow));
  if (ahead && eviction.evicted)
    windowsAhead_.insert(block);
  return eviction;
}

void Cache::writeWindowsAhead() {
  const Walk ahead{.scope = {.upTo = ReclaimClass::InUse}};
  // Still retire stale points when full. No slot opens inside this pass.
  bool blocked = reclaimWriteBlocked(ahead);
  for (auto point = windowsAhead_.begin(); point != windowsAhead_.end();) {
    if (!states_.contains(*point) || states_.stateResident(*point) || tailLanded(*point)) {
      point = windowsAhead_.erase(point);
      continue;
    }
    // A unit the tier cannot take ends the point's wait; the tails then take it.
    bool kept = true;
    uint64_t id = *point;
    for (uint32_t index = 0; !blocked && kept && id && index < window_->windowPages;
         ++index, id = kv_.key(id).parent, ++searchVisits_)
      if (kv_.contains(id) && kv_.unwrittenUnit(id)) {
        kept = demoteKv(ahead, id, true) != LeafReclaim::Impossible;
        blocked = reclaimWriteBlocked(ahead);
      }
    point = kept ? std::next(point) : windowsAhead_.erase(point);
  }
}

std::optional<CacheEvictionCandidate> Cache::nextTailRelease(const Walk &walk, TailRelease stage,
                                                             const std::optional<CacheEvictionCandidate> &after,
                                                             const std::unordered_set<uint64_t> &released,
                                                             const std::unordered_set<uint64_t> &evicted,
                                                             const KvCache::Gone &gone, bool *waited) const {
  const bool writes = walk.writes && walk.timing == ReclaimTiming::CanWait;
  // Protect each lane's newest remaining state, including those demoted to disk.
  std::unordered_set<uint64_t> laneKept;
  if (stage == TailRelease::BehindLanes)
    for (const auto &[_, active] : requests_) {
      const std::vector<uint64_t> &chain = active.cachedBlocks;
      const auto holds = [&](uint64_t block) {
        ++searchVisits_;
        return states_.contains(block) && !evicted.contains(block);
      };
      if (const auto newest = std::find_if(chain.rbegin(), chain.rend(), holds); newest != chain.rend())
        laneKept.insert(*newest);
    }
  // Keep the newest remaining ordinary state, else the newest checkpoint.
  uint64_t resumePoint = 0;
  for (const bool checkpoint : {false, true})
    for (auto state = states_.newestCandidate(checkpoint); state && !resumePoint && walk.keepResumePoint;
         state = states_.newestCandidate(checkpoint, state)) {
      ++searchVisits_;
      resumePoint = released.contains(state->id) ? 0 : state->id;
    }
  // A point only on the SSD holds units until their window parts are written; offered where its copy does not stay.
  const bool countDemotes = supersededMemo_ && supersededMemo_->gone == &evicted;
  // All owners of a shared unit are judged against the same snapshot, so both answers are cached.
  std::unordered_map<uint64_t, std::optional<ReleaseMode>> judged;
  const auto candidate = [&](uint64_t id) -> std::optional<ReleaseMode> {
    const auto [at, added] = judged.try_emplace(id);
    if (!added)
      return at->second;
    ++searchVisits_;
    const StateCache::Order order = states_.orderOf(id);
    bool onlyOnDisk = false;
    if (order == StateCache::Order::None)
      return std::nullopt;
    if (stage == TailRelease::History && !superseded(id, evicted))
      return std::nullopt;
    if (order == StateCache::Order::DiskOnly) {
      if (copyStays(id, evicted))
        return std::nullopt;
    } else if (countDemotes && supersededMemo_->demoted.contains(id) && !evicted.contains(id)) {
      onlyOnDisk = !copyStays(id, evicted);
    }
    if ((released.contains(id) && !onlyOnDisk) || laneKept.contains(id) || walk.keepsState(id) ||
        (walk.keepResumePoint && id == resumePoint))
      return std::nullopt;
    const ReleaseMode mode = releaseMode(id, evicted);
    if (!writes && mode.writes)
      return std::nullopt;
    return judged[id] = mode;
  };
  const uint32_t windowPages = window_->windowPages;
  // Idle window pages may leave while their base is active. Only
  // History may also free the units of idle base pages.
  const auto heldBlock = [&](uint64_t block) {
    const std::span<const uint32_t> window = kv_.window(block);
    return window.empty() || kv_.transfer(block) != KvCache::Transfer::None ||
           std::ranges::any_of(window, [&](uint32_t page) { return pool_.pageActive(page); }) ||
           (stage != TailRelease::History && !pool_.pageActive(kv_.page(block)));
  };
  const auto pinsOf = [&](uint64_t id) {
    const std::optional<ReleaseMode> mode = candidate(id);
    if (!mode)
      return std::pair<uint32_t, int32_t>{};
    const KvCache::PinRelease release = pinRelease(id, mode->evict);
    return std::pair<uint32_t, int32_t>{release.ram ? 1 : 0, (release.written ? 1 : 0) - (release.disk ? 1 : 0)};
  };
  const auto freesWith = [&](uint64_t block, uint32_t memory, int32_t disk) {
    const auto left = gone.find(block);
    const auto [goneMemory, goneDisk] = left == gone.end() ? std::pair<uint32_t, int32_t>{} : left->second;
    const int64_t disks = static_cast<int64_t>(kv_.copyPins(block)) + goneDisk;
    const bool copied = kv_.windowCopied(block);
    // A unit nothing needs went with a release before.
    return (memory || (disks > 0 && !copied)) && kv_.windowPins(block) - goneMemory == memory &&
           (writes || disks + disk <= 0 || copied);
  };
  // A shared block fails for all owners together. Under test, each answer is checked against a fresh search.
  std::unordered_set<uint64_t> blocked;
  const auto tailFrees = [&](uint64_t block, bool indexed) {
    for (uint32_t i = 0; block && i < windowPages; ++i, block = kv_.key(block).parent) {
      ++searchVisits_;
      if (heldBlock(block) || (indexed && blocked.contains(block)))
        continue;
      const auto rule = indexed ? std::vector<uint64_t>{} : unitPoints(block);
      const auto owners = indexed ? kv_.tailOwners(block) : std::span<const uint64_t>(rule);
      uint32_t memory = 0;
      int32_t disk = 0;
      searchVisits_ += owners.size();
      for (const uint64_t id : owners) {
        const auto [ram, disks] = pinsOf(id);
        memory += ram;
        disk += disks;
      }
      if (freesWith(block, memory, disk))
        return true;
      if (indexed)
        blocked.insert(block);
    }
    return false;
  };
  auto checkpoint = states_.checkpointCandidate(after);
  // In a byte reclaim without writes the History phase already took every eligible ordinary state.
  // A simulated release or a page-only walk has no such guarantee.
  const bool pastHistory = !countDemotes && stage == TailRelease::History && !walk.writes &&
                           walk.device && !walk.inPlace;
  auto ordinary = pastHistory && !checkAnswers_ ? std::nullopt : states_.ordinaryCandidate(after);
  auto disk = states_.diskCandidate(false, after);
  const auto age = [](const auto &point) { return std::pair{point->lastUsed, point->id}; };
  while (checkpoint || ordinary || disk) {
    auto *oldest = &checkpoint;
    for (auto *each : {&ordinary, &disk})
      if (*each && (!*oldest || age(*each) < age(*oldest)))
        oldest = each;
    const uint64_t id = (*oldest)->id;
    const bool eligible = !(pastHistory && oldest == &ordinary) &&
                          kv_.hasTailUnit(id, stage == TailRelease::BehindLanes);
    const auto mode = eligible ? candidate(id) : std::nullopt;
    const bool gives = mode && tailFrees(id, true);
    if (checkAnswers_) {
      const uint64_t visits = searchVisits_;
      const bool rule = candidate(id) && tailFrees(id, false);
      if (gives != rule)
        throw std::logic_error("a tail's indexed owners disagree with the tree");
      searchVisits_ = visits;
    }
    if (gives) {
      // A point that must wait for a write frees nothing here, but its pins count for the group.
      if (!waited || stepBudget_ || mode->evict || !states_.reclaimOutcome(id).pending)
        return *oldest;
      *waited = true;
    }
    *oldest = oldest == &checkpoint ? states_.checkpointCandidate(checkpoint)
              : oldest == &ordinary ? states_.ordinaryCandidate(ordinary)
                                    : states_.diskCandidate(false, disk);
  }
  return std::nullopt;
}

Cache::ReleasedUnits Cache::releasedUnits(const Walk &walk, ReclaimClass upTo, uint64_t staged,
                                          const std::function<bool(const ReleasedUnits &)> &enough) const {
  ReleasedUnits units;
  if (!kv_.unitPages())
    return units;
  const Walk now = phaseWalk(walk, upTo == ReclaimClass::InUse ? ReclaimPhase::UsedNow : ReclaimPhase::Now);
  KvCache::Gone gone;
  std::unordered_set<uint64_t> released, evicted;
  // Each unit once: a release with no write and a later one may both leave it to a write.
  const auto counted = [&](ReleasedUnits each) {
    each.states = released;
    std::unordered_set<uint64_t> once(each.now.begin(), each.now.end());
    searchVisits_ += each.now.size() + each.written.size();
    std::erase_if(each.written, [&](uint64_t block) { return !once.insert(block).second; });
    return each;
  };
  // Asking costs what was counted so far, so ask only after the 1st, 4th, 16th ... release.
  if (enough && enough(units))
    return units;
  size_t releases = 0, nextAsk = 1;
  bool stop = false;
  // Answers that depend on what this count evicts are reset; the others stay valid for the peek.
  const MemoScope scope{*this};
  SupersededMemo &memo = *supersededMemo_;
  memo.gone = &evicted;
  memo.pinsGone = &gone;
  memo.newlyGone.clear();
  memo.answers.clear();
  memo.walked.clear();
  memo.passed.clear();
  memo.demoted.clear();
  memo.copied.clear();
  struct GoneEnd final {
    SupersededMemo &memo;
    ~GoneEnd() {
      memo.gone = nullptr;
      memo.pinsGone = nullptr;
      memo.copied.clear();
    }
  } const goneEnd{memo};
  const auto release = [&](uint64_t block, bool evict) {
    released.insert(block);
    // On the SSD alone after an earlier release: releasing it again evicts it.
    evict = evict || countDemoted(block);
    const KvCache::Freed freed = kv_.freedBy(block, gone, pinRelease(block, evict));
    // Eviction can change copy spacing arbitrarily far up the tree; demotion preserves it.
    if (evict || !states_.onDisk(block)) {
      if (evicted.insert(block).second)
        memo.newlyGone.push_back(block);
      memo.copied.clear();
    } else if (states_.stateResident(block)) {
      memo.demoted.insert(block);
    }
    units.now.insert(units.now.end(), freed.now.begin(), freed.now.end());
    units.written.insert(units.written.end(), freed.landing.begin(), freed.landing.end());
    // Only a walk that writes and waits can write the units still held for the disk copy.
    if (walk.writes && walk.timing == ReclaimTiming::CanWait && takesCacheWrites())
      units.written.insert(units.written.end(), freed.written.begin(), freed.written.end());
    if (enough && ++releases == nextAsk) {
      nextAsk *= 4;
      stop = enough(counted(units));
    }
  };
  // Must match reclaimState(): the states it takes with no write.
  const auto drops = [&](uint64_t block) {
    const StateReclaim reclaim = stateReclaim(now, block, 0, evicted);
    return reclaim.when == StateReclaim::When::Now && !reclaim.write;
  };
  const auto evicts = [&](uint64_t block) {
    return releaseMode(block, evicted).evict || !states_.onDisk(block);
  };
  const auto leftOver = [&](uint64_t block) { return !released.contains(block); };
  const auto checkpoints = [&] {
    for (auto state = states_.checkpointCandidate(); state && !stop;
         state = states_.checkpointCandidate(state), ++searchVisits_)
      if (leftOver(state->id) && drops(state->id) && !kept({Unit::Checkpoint, *state}, now) &&
          !recoveryPoint(state->id))
        release(state->id, evicts(state->id));
  };
  // In the walk's order: what leaves at no loss before what is lost, recovery points among the lost.
  const auto byUse = [&](bool inUse, bool history) {
    const auto next = [&](std::optional<CacheEvictionCandidate> each) {
      return inUse ? states_.inUseCandidate(each) : states_.ordinaryCandidate(each);
    };
    for (const bool lost : {false, true}) {
      if (lost && history)
        return;
      if (lost && !inUse)
        for (auto state = states_.checkpointCandidate(); state && !stop;
             state = states_.checkpointCandidate(state), ++searchVisits_)
          if (leftOver(state->id) && recoveryPoint(state->id) && drops(state->id) &&
              !kept({Unit::Checkpoint, *state}, now))
            release(state->id, evicts(state->id));
      for (auto state = next(std::nullopt); state && !stop; state = next(state), ++searchVisits_)
        if (leftOver(state->id) && (history || lostOnLeaving(state->id) == lost) && drops(state->id) &&
            !kept({inUse ? Unit::UsedState : Unit::State, *state}, now) &&
            // One that a release before made history is the walk's next.
            (inUse ||
             ordinaryTakes(now, state->id, history || freeHistory(state->id, evicted), released, gone, evicted)))
          release(state->id, evicts(state->id));
    }
  };
  // Each release is judged on those before: it can change what the next frees, or whether it is history.
  const auto stageReleases = [&](const Walk &stepWalk, TailRelease stage, const auto &take) {
    for (std::optional<CacheEvictionCandidate> last; !stop;) {
      last = nextTailRelease(stepWalk, stage, last, released, evicted, gone);
      if (!last)
        return;
      take(last->id);
    }
  };
  using Phase = WalkCursor::Phase;
  for (Phase phase = Phase::Checkpoints; phase != Phase::Done && !stop; phase = phaseAfter(now, phase))
    switch (phase) {
    case Phase::Checkpoints:
      checkpoints();
      break;
    case Phase::History:
    case Phase::ByUse:
      byUse(false, phase == Phase::History);
      break;
    case Phase::InUse:
      if (upTo == ReclaimClass::InUse)
        byUse(true, false);
      break;
    case Phase::Tails:
      for (const TailRelease stage : {TailRelease::History, TailRelease::BehindLanes})
        stageReleases(now, stage, [&](uint64_t block) { release(block, releaseMode(block, evicted).evict); });
      break;
    default:
      break;
    }
  // The phases that write would only free more than the need.
  if (stop)
    return counted(std::move(units));
  units.states = released;
  const auto writes = [&](uint64_t block) {
    released.insert(block);
    const KvCache::Freed freed = kv_.freedBy(block, gone, pinRelease(block, false));
    units.written.insert(units.written.end(), freed.written.begin(), freed.written.end());
    units.written.insert(units.written.end(), freed.landing.begin(), freed.landing.end());
    return freed;
  };
  if (staged && !released.contains(staged))
    units.staged = writes(staged).now;
  // The tails' demotions first, then the states that wait for the staging buffer.
  if (walk.writes && walk.timing == ReclaimTiming::CanWait) {
    const auto later = [&](uint64_t block) {
      const KvCache::Freed freed = writes(block);
      units.written.insert(units.written.end(), freed.now.begin(), freed.now.end());
    };
    const Walk wait = phaseWalk(walk, upTo == ReclaimClass::InUse ? ReclaimPhase::UsedLater : ReclaimPhase::Later);
    stageReleases(wait, TailRelease::BehindLanes, later);
    const auto waits = [&](uint64_t block, Unit unit) {
      return !released.contains(block) && !kept({unit, {block, 0}}, wait) && states_.reclaimWrites(block);
    };
    for (auto state = states_.checkpointCandidate(); state; state = states_.checkpointCandidate(state), ++searchVisits_)
      if (waits(state->id, Unit::Checkpoint))
        later(state->id);
    for (auto state = states_.ordinaryCandidate(); state; state = states_.ordinaryCandidate(state), ++searchVisits_)
      if (waits(state->id, Unit::State))
        later(state->id);
    if (upTo == ReclaimClass::InUse)
      for (auto state = states_.inUseCandidate(); state; state = states_.inUseCandidate(state), ++searchVisits_)
        if (waits(state->id, Unit::UsedState))
          later(state->id);
  }
  // Each unit once, as in `counted`.
  std::unordered_set<uint64_t> once(units.now.begin(), units.now.end());
  std::erase_if(units.written, [&](uint64_t block) { return !once.insert(block).second; });
  return units;
}

std::vector<uint64_t> Cache::unitPoints(uint64_t block) const {
  std::vector<uint64_t> points;
  for (std::vector<std::pair<uint64_t, uint32_t>> pending{{block, 0}}; !pending.empty();) {
    const auto [id, depth] = pending.back();
    pending.pop_back();
    ++searchVisits_;
    if (states_.contains(id))
      points.push_back(id);
    if (depth + 1 < window_->windowPages)
      for (const uint64_t child : kv_.children(id))
        pending.emplace_back(child, depth + 1);
  }
  return points;
}

bool Cache::unitTakes(const Walk &walk, uint64_t block) const {
  return std::ranges::none_of(kv_.tailOwners(block), [&](uint64_t id) {
    return (states_.inUse(id) && walk.scope.upTo != ReclaimClass::InUse) || states_.pinned(id) ||
           kept({Unit::State, {id, 0}}, walk);
  });
}

std::vector<uint64_t> Cache::unitsKept(const Walk &walk) const {
  std::vector<uint64_t> blocks;
  if (!kv_.unitPages() || !takesCacheWrites())
    return blocks;
  // A climb with at least as much window left already covered every remaining ancestor.
  std::vector<uint64_t> points = keptStates(walk);
  std::ranges::copy(states_.pinnedBlocks(), std::back_inserter(points));
  if (walk.scope.upTo != ReclaimClass::InUse)
    std::ranges::copy(states_.blocksInUse(), std::back_inserter(points));
  std::ranges::sort(points);
  std::unordered_map<uint64_t, uint32_t> climbed;
  for (const uint64_t point : points) {
    if (!states_.contains(point) || !kv_.contains(point))
      continue;
    uint64_t block = point;
    for (uint32_t left = window_->windowPages; block && left; --left, block = kv_.key(block).parent) {
      ++searchVisits_;
      uint32_t &most = climbed[block];
      if (most >= left)
        break;
      if (!most && kv_.unwrittenUnit(block))
        blocks.push_back(block);
      most = left;
    }
  }
  std::ranges::sort(blocks);
  if (checkAnswers_) {
    std::vector<uint64_t> rule = unitsKeptByRule(walk);
    std::ranges::sort(rule);
    if (blocks != rule)
      throw std::logic_error("the units a walk keeps differ from its rule: " + std::to_string(blocks.size()) +
                             " against " + std::to_string(rule.size()));
  }
  return blocks;
}

std::vector<uint64_t> Cache::unitsKeptByRule(const Walk &walk) const {
  std::vector<uint64_t> blocks;
  for (auto unit = kv_.unwrittenUnitCandidate(0); unit; unit = kv_.unwrittenUnitCandidate(unit->id))
    if (!unitTakes(walk, unit->id))
      blocks.push_back(unit->id);
  return blocks;
}

bool Cache::dropUnitPoints(const Walk &walk, uint64_t block) {
  if (walk.timing == ReclaimTiming::Immediate || !kv_.unwrittenUnit(block) || !unitTakes(walk, block))
    return false;
  // These points are on the SSD alone, as the unit is unwritten. No count foresees this release.
  for (const uint64_t id : unitPoints(block))
    static_cast<void>(releaseState(id, true, false));
  return !kv_.holdsUnit(block);
}

bool Cache::reclaimWriteBlocked(const Walk &walk) const {
  return tier_ && !tier_->canDemote(model::WriteClass::Reclaim) && takesCacheWrites() && transfersInFlight(walk);
}

Cache::UnitTaken Cache::takeUnit(const Walk &walk, const WalkUnit &unit, ReclaimTiming timing) {
  const uint64_t block = unit.candidate.id;
  switch (unit.unit) {
  case Unit::Checkpoint:
  case Unit::State:
  case Unit::LeafState:
  case Unit::UsedState:
  case Unit::UsedLeafState: {
    const StateEviction eviction = reclaimState(walk, block);
    return {eviction.evicted, eviction.pending};
  }
  case Unit::Tail: {
    // The walk needs the units a demotion leaves held for the SSD now, so write their window parts at once.
    const ReleaseMode mode = releaseMode(block);
    KvCache::Gone gone;
    // An eviction leaves units other points still need to the walk's later units.
    const std::vector<uint64_t> written =
        mode.evict ? std::vector<uint64_t>{} : kv_.freedBy(block, gone, pinRelease(block, false)).written;
    const StateEviction eviction = releaseState(block, mode.evict);
    for (const uint64_t each : written) {
      if (!eviction.evicted || reclaimWriteBlocked(walk))
        break;
      if (kv_.contains(each) && kv_.unwrittenUnit(each))
        static_cast<void>(demoteKv(walk, each, true));
    }
    return {eviction.evicted, eviction.pending && !eviction.evicted};
  }
  case Unit::Unwritten:
  case Unit::DeadLeaf:
  case Unit::Leaf:
  case Unit::UsedLeaf: {
    const bool unwritten = unit.unit == Unit::Unwritten;
    const LeafReclaim taken = unwritten ? demoteKv(walk, block, true) : reclaimKvLeaf(walk, block, timing);
    if (taken == LeafReclaim::Impossible)
      return {unwritten && dropUnitPoints(walk, block), false};
    return {taken == LeafReclaim::Started, taken == LeafReclaim::Pending};
  }
  default:
    return {};
  }
}

bool Cache::returns(const Walk &walk) const noexcept {
  if (walk.refused ? returnsInFlight(walk, *walk.refused) : transfersInFlight(walk))
    return true;
  // Compaction cannot gather an extent's worth of free pages while a write in flight reads a page among them.
  return walk.device && std::ranges::any_of(writes_, [&](const Write &write) {
           return pool_.freePageCount(pool_.form(kv_.page(write.block))) >= pool_.extentPages();
         });
}

namespace {

// A victim's key holds the unit, or the reclaim phase, above the block's id.
constexpr unsigned kUnitShift = 56;

uint64_t unitKey(uint8_t unit, uint64_t block) noexcept { return uint64_t{unit} << kUnitShift | block; }
uint8_t unitOfKey(uint64_t key) noexcept { return static_cast<uint8_t>(key >> kUnitShift); }
uint64_t blockOfKey(uint64_t key) noexcept { return key & ((uint64_t{1} << kUnitShift) - 1); }

} // namespace

engine::Victim Cache::victimOf(const Walk &walk, const WalkUnit &unit, uint64_t staged) const {
  const uint64_t block = unit.candidate.id;
  const StateReclaim reclaim = stateReclaim(walk, block, staged);
  const bool now = reclaim.when == StateReclaim::When::Now;
  const bool inPlace = reclaim.write && !states_.writing() && !states_.stages(block);
  return engine::Victim{.key = unitKey(static_cast<uint8_t>(unit.unit), block),
                        .stateBuffers = now || inPlace ? 1u : 0u,
                        .write = reclaim.write,
                        .later = !now,
                        .cls = unit.unit == Unit::UsedState ? ReclaimClass::InUse : ReclaimClass::Ordinary};
}

uint32_t Cache::landingExtents(const Walk &walk, kv::PageForm form, uint32_t landing) const noexcept {
  const uint32_t free = pool_.freePageCount(form);
  return completedExtents(free - std::min(free, walk.keptPages[static_cast<size_t>(form)]), landing,
                          pool_.extentPages(), walk.keeps(form));
}

uint64_t Cache::landingFill(const Walk &walk) const noexcept {
  if (walk.timing == ReclaimTiming::Immediate || keepsExtents_)
    return 0;
  const std::array<uint32_t, kv::kPageForms> landing = demotedPages();
  uint64_t bytes = 0;
  // A need in place keeps the pages of its form as they land.
  for (const kv::PageForm form : kv::kAllPageForms)
    bytes += walk.inPlace && form == walk.form
                 ? 0
                 : uint64_t{landingExtents(walk, form, landing[static_cast<size_t>(form)])} * pool_.extentPages() *
                       pool_.bytesPerPage(form);
  return bytes;
}

const Cache::ReclaimReach::Amount &Cache::ReclaimReach::of(ReclaimPhase phase) const noexcept {
  switch (phase) {
  case ReclaimPhase::Now:
  case ReclaimPhase::UsedNow:
    return now;
  case ReclaimPhase::Written:
  case ReclaimPhase::UsedWritten:
    return written;
  case ReclaimPhase::Later:
  case ReclaimPhase::UsedLater:
    return later;
  }
  return later;
}

Cache::Walk Cache::phaseWalk(const Walk &walk, ReclaimPhase phase) const {
  using enum ReclaimPhase;
  Walk each = walk;
  if (phase < UsedNow)
    each.scope.upTo = ReclaimClass::Ordinary;
  each.timing = phase == Later || phase == UsedLater ? ReclaimTiming::CanWait : ReclaimTiming::Immediate;
  each.writes = phase != Now && phase != UsedNow;
  return each;
}

Cache::ReclaimReach Cache::reach(const Walk &walk, ReclaimClass upTo, uint64_t coverageBytes) const {
  using Keep = KvCache::Keep;
  const uint32_t extent = pool_.extentPages();
  const bool inUse = upTo == ReclaimClass::InUse;
  const std::vector<uint64_t> kept = keptStates(walk);
  // Of the states that need a write, only the first can use the staging buffer now; the others wait for a write to land.
  const StateCache::Reclaims states = walkedStates(walk, upTo);
  ReclaimReach taken;
  taken.now.states = states.now;
  taken.written.states = states.staged ? 1 : 0;
  taken.later.states = states.later;
  // Blocks that hold a page and its chain above it in place, so that they free later.
  KvCache::Keeps mask = KvCache::keepBit(Keep::Busy) | KvCache::keepBit(Keep::Moving) | keptChains(walk, upTo);
  const bool canDiscard = !takesCacheWrites();
  if (!canDiscard)
    mask |= KvCache::keepBit(Keep::Uncopied);
  if (states.writes)
    mask |= KvCache::keepBit(Keep::Writer);
  if (states.usedWrites)
    mask |= KvCache::keepBit(Keep::UsedWriter);
  const std::span<const uint64_t> reused = walk.reused ? walk.reused->states() : std::span<const uint64_t>{};
  // Writes whose landing frees nothing for this walk: no reclaim reaches a page above them until they land.
  std::vector<uint64_t> unwaited;
  const uint64_t writing = states_.writingBlock();
  if (canDiscard && writing && kv_.contains(writing)) {
    // Copied pages may leave above a disk-only writer; dropDiskSubtree refuses the first uncopied one.
    uint64_t block = writing;
    while (block && (kv_.page(block) == KvCache::noPage || kv_.copyHoldsPages(block))) {
      block = kv_.key(block).parent;
      ++searchVisits_;
    }
    if (block && block != writing)
      unwaited.push_back(block);
  }
  for (const Write &write : writes_)
    if (write.write != model::WriteClass::Reclaim && !copyAheadReturns(write, walk, upTo) &&
        !(spill_ && spillsOnLanding(write)))
      unwaited.push_back(write.block);
  const auto fixed = pagesInTransfer();
  std::array<uint32_t, kv::kPageForms> movable{};
  for (const kv::PageForm form : kv::kAllPageForms)
    movable[static_cast<size_t>(form)] = pool_.emptyExtents(form) + pool_.unfixedExtents(fixed, form);
  const std::vector<uint64_t> unitsKeptHere = unitsKept(phaseWalk(walk, inUse ? ReclaimPhase::UsedLater : ReclaimPhase::Later));
  // Independent of the simulated releases, and covers() asks for a price often: compute them once.
  const std::array<uint32_t, kv::kPageForms> landing = demotedPages();
  const std::unordered_set<uint64_t> already = freeingDemotions();
  const Walk first = phaseWalk(walk, inUse ? ReclaimPhase::UsedNow : ReclaimPhase::Now);
  // For the write-ahead decision the state being written in place is gone: the KV under it frees as it lands.
  std::vector<uint64_t> dropped = states.dropped;
  if (coverageBytes && states_.persistingBytes() && states_.reclaimable(writing))
    dropped.push_back(writing);
  // With nowOnly, only `now` is priced.
  const auto price = [&](const ReleasedUnits &released, bool nowOnly) {
    ReclaimReach counted = taken;
    const KvCache::PageReach pages = kv_.pageReach({.mask = mask,
                                                    .kept = reused,
                                                    .unwaited = unwaited,
                                                    .dropped = dropped,
                                                    .written = states.staged,
                                                    .released = released.now,
                                                    .toWrite = released.written,
                                                    .staged = released.staged,
                                                    .unitsKept = unitsKeptHere,
                                                    .writable = takesCacheWrites()});
    // A page scan takes a state only where it sits on the leaf that goes next.
    if (walk.scope.pagesOnly)
      counted.now.states = std::min(counted.now.states, pages.candidates);
    // The pages landing demotions free, each judged on those started before it, as in freeingDemotions.
    const auto landingOnce = [&](bool stagedGone) {
      std::array<uint32_t, kv::kPageForms> lands = landing;
      if (walk.timing != ReclaimTiming::CanWait)
        return lands;
      std::unordered_set<uint64_t> freeing;
      const auto stateGoes = [&](uint64_t block) {
        return !states_.stateResident(block) || (stagedGone && block == states.staged) ||
               (states_.reclaimable(block) && (inUse || !states_.inUse(block)) &&
                std::ranges::find(kept, block) == kept.end() &&
                stateReclaim(first, block).when == StateReclaim::When::Now);
      };
      // A unit lands once every state in memory whose tail holds it goes.
      const auto unitLands = [&](uint64_t block) {
        if (kv_.unitLeaving(block))
          return false;
        for (const uint64_t id : kv_.tailOwners(block)) {
          ++searchVisits_;
          if (states_.stateResident(id) && !stateGoes(id) && !released.states.contains(id))
            return false;
        }
        return true;
      };
      for (const Write &write : writes_)
        if (write.unit && unitLands(write.block))
          lands[static_cast<size_t>(pool_.form(kv_.page(write.block)))] += kv_.unitPages();
      for (const Write &write : writes_) {
        const uint64_t block = write.block;
        if (write.write == model::WriteClass::Reclaim && !write.unit && already.contains(block)) {
          freeing.insert(block);
          continue;
        }
        if (write.write != model::WriteClass::Reclaim || write.unit ||
            !kv_.leafOnceChildrenLeave(block) ||
            pool_.pageActive(kv_.page(block)) || !stateGoes(block) ||
            !std::ranges::all_of(kv_.children(block), [&](uint64_t child) {
              return kv_.page(child) == KvCache::noPage || freeing.contains(child) || pages.freed.contains(child) ||
                     !(kv_.keeps(child) & mask);
            }))
          continue;
        freeing.insert(block);
        lands[static_cast<size_t>(pool_.form(kv_.page(block)))] += kv_.pagesHeld(block);
      }
      return lands;
    };
    const std::array<uint32_t, kv::kPageForms> landingNow = landingOnce(false);
    const std::array<uint32_t, kv::kPageForms> landingWritten =
        !nowOnly && states.staged ? landingOnce(true) : landingNow;
    // Pages of each form, the free ones included: free now, free once the staged write has started, and in all.
    std::array<uint32_t, kv::kPageForms> now{}, written{}, all{};
    for (const kv::PageForm form : kv::kAllPageForms) {
      const auto index = static_cast<size_t>(form);
      const uint32_t allocated = pool_.allocatedExtents(form) * extent;
      all[index] = std::min(allocated, pool_.freePageCount(form) + pages.reachable[index]);
      now[index] = std::min(all[index], pool_.freePageCount(form) + pages.now[index]);
      written[index] = std::min(all[index], pool_.freePageCount(form) + pages.now[index] + pages.written[index]);
      // Compaction gathers the pages that stay into the fewest extents. A need in place keeps every page of its form.
      if (walk.inPlace && form == walk.form)
        continue;
      const uint64_t extentBytes = uint64_t{extent} * pool_.bytesPerPage(form);
      const auto extents = [&](uint32_t pages) {
        const uint32_t whole = (pages - std::min(pages, walk.keptPages[index])) / extent;
        return whole - std::min(whole, walk.keeps(form) ? 1u : 0u);
      };
      // Until its transfer lands, an extent that holds a pinned page stays.
      const auto atOnce = [&](uint32_t pages) {
        return std::min(extents(pages), movable[index] - std::min(movable[index], walk.keeps(form) ? 1u : 0u));
      };
      // The landing pages' own extents count elsewhere; a walk that can wait gets those they fill with freed pages.
      const uint32_t landed = landingExtents(walk, form, landing[index]);
      const auto through = [&](uint32_t pages, uint32_t lands) -> uint32_t {
        const uint32_t released = atOnce(pages) + landed;
        if (walk.timing != ReclaimTiming::CanWait)
          return released;
        return std::max(released, std::min(completedExtents(0, pages - std::min(pages, walk.keptPages[index]) + lands, extent, walk.keeps(form)),
                                           atOnce(pages) + (lands + extent - 1) / extent));
      };
      const uint32_t throughNow = through(now[index], landingNow[index]);
      counted.now.bytes += (throughNow - std::min(throughNow, landed)) * extentBytes;
      if (!nowOnly) {
        const uint32_t throughWritten = std::max(throughNow, through(written[index], landingWritten[index]));
        counted.written.bytes += (throughWritten - throughNow) * extentBytes;
        counted.later.bytes += (extents(all[index]) - std::min(extents(all[index]), throughWritten)) * extentBytes;
      }
    }
    const auto need = static_cast<size_t>(walk.form);
    const uint32_t pagesNow = now[need], pagesWritten = written[need], pagesAll = all[need];
    const uint32_t free = pool_.freePageCount(walk.form);
    counted.now.pages = pagesNow - std::min(pagesNow, free);
    counted.written.pages = pagesWritten - std::min(pagesWritten, std::max(pagesNow, free));
    counted.later.pages = pagesAll - std::min(pagesAll, std::max(pagesWritten, free) + landing[need]);
    return counted;
  };
  // A take needs a margin for the last step past its target; a write-ahead probe takes nothing.
  const uint64_t stepPages = stepMost(false), stepBytes = stepMost(walk.device);
  const auto covers = [&](const ReleasedUnits &units) {
    if (!walk.device && !walk.pages)
      return false;
    const ReclaimReach::Amount now = price(units, true).now;
    // A device need in place is met by pages of its form, whose extents stay.
    if (walk.device && walk.inPlace)
      return now.pages >= walk.inPlacePages + stepPages;
    if (walk.device)
      return now.bytes >= (coverageBytes ? coverageBytes : walk.bytes + stepBytes);
    return now.pages >= walk.pages + stepPages;
  };
  using Enough = std::function<bool(const ReleasedUnits &)>;
  return price(releasedUnits(walk, upTo, states.staged, countsBounded_ ? Enough{covers} : Enough{}), false);
}

std::optional<engine::Victim> Cache::reclaimUnit(const Walk &walk, ReclaimPhase phase, const ReclaimReach &ordinary,
                                                 const ReclaimReach *inUse) const {
  const bool used = phase >= ReclaimPhase::UsedNow;
  const Walk each = phaseWalk(walk, phase);
  ReclaimReach::Amount unit = ordinary.of(phase);
  if (used) {
    // The staging buffer writes an ordinary state before one in use.
    if (phase == ReclaimPhase::UsedWritten && unit.states)
      return std::nullopt;
    const ReclaimReach::Amount &all = inUse->of(phase);
    unit = {.bytes = all.bytes - std::min(all.bytes, unit.bytes),
            .pages = all.pages - std::min(all.pages, unit.pages),
            .states = all.states - std::min(all.states, unit.states)};
  }
  // Only what the need counts: bytes for the device, pages in place, states where they are units.
  if (!walk.device)
    unit.bytes = 0;
  if (walk.device && !walk.inPlace)
    unit.pages = 0;
  if (!walk.statesAreUnits)
    unit.states = 0;
  if (!unit.bytes && !unit.pages && !unit.states)
    return std::nullopt;
  return engine::Victim{.key = unitKey(static_cast<uint8_t>(Unit::Reclaim), static_cast<uint64_t>(phase)),
                        .bytes = unit.bytes,
                        .pages = unit.pages,
                        .form = walk.form,
                        .stateBuffers = unit.states,
                        .write = each.writes,
                        .later = each.timing == ReclaimTiming::CanWait,
                        .cls = used ? ReclaimClass::InUse : ReclaimClass::Ordinary};
}

std::optional<engine::Victim> Cache::nextForTake(const VictimQuery &query) const {
  // A state that leaves unwritten meets a byte claim: a zero extent budget stops the take after the first reclaim.
  if (kv_.unitPages() && query.need.bytes && !query.need.pages && !query.need.hostRefused) {
    const StateCache::ClaimScope claim{states_, query.rights.unwritten};
    const Walk walk = walkFor(query);
    const uint32_t states = walkedStates(walk, ReclaimClass::Ordinary).now;
    if (states)
      return engine::Victim{.key = unitKey(static_cast<uint8_t>(Unit::Reclaim), static_cast<uint64_t>(ReclaimPhase::Now)),
                            .form = walk.form, .stateBuffers = states};
  }
  return peek(query, nullptr);
}

std::optional<engine::Victim> Cache::peek(const VictimQuery &query, const engine::Victim *after) const {
  const MemoScope scope{*this};
  const StateCache::ClaimScope claim{states_, query.rights.unwritten};
  const Walk walk = walkFor(query);
  const Unit afterUnit = after ? static_cast<Unit>(unitOfKey(after->key)) : Unit{};
  if (walk.device || walk.pages) {
    if (walk.pages && !after && spill_) {
      // Every other form keeps one empty extent as its runway.
      uint64_t bytes = 0;
      for (const kv::PageForm other : kv::kAllPageForms)
        if (const uint32_t count = pool_.emptyExtents(other); other != walk.form && count > 1)
          bytes += uint64_t{count - 1} * pool_.extentPages() * pool_.bytesPerPage(other);
      if (bytes)
        return engine::Victim{.key = unitKey(static_cast<uint8_t>(Unit::Extent), 0), .bytes = bytes};
    }
    auto phase = static_cast<uint8_t>(ReclaimPhase::Now);
    if (after && afterUnit == Unit::Reclaim)
      phase = static_cast<uint8_t>(blockOfKey(after->key) + 1);
    std::optional<ReclaimReach> ordinary, inUse;
    for (; phase <= static_cast<uint8_t>(ReclaimPhase::UsedLater); ++phase) {
      const auto each = static_cast<ReclaimPhase>(phase);
      const bool used = each >= ReclaimPhase::UsedNow;
      if (used && walk.scope.upTo != ReclaimClass::InUse)
        break;
      if (!ordinary)
        ordinary = reach(walk, ReclaimClass::Ordinary);
      if (used && !inUse)
        inUse = reach(walk, ReclaimClass::InUse);
      if (std::optional<engine::Victim> unit = reclaimUnit(walk, each, *ordinary, used ? &*inUse : nullptr))
        return unit;
    }
    return std::nullopt;
  }
  // The staging buffer takes the first state that needs a write.
  const StateCache::Reclaims states = walkedStates(walk, walk.scope.upTo);
  WalkCursor cursor;
  if (after) {
    cursor = cursorAfter(afterUnit, blockOfKey(after->key));
    holdAfter(walk, cursor, states);
  }
  if (const std::optional<WalkUnit> unit = nextStepUnit(walk, cursor))
    return victimOf(walk, *unit, states.staged);
  return std::nullopt;
}

FreeResult Cache::reclaimStep(const Walk &walk, ReclaimPhase phase) {
  const bool written = phase == ReclaimPhase::Written || phase == ReclaimPhase::UsedWritten;
  const Walk each = phaseWalk(walk, phase);
  const auto form = static_cast<size_t>(walk.form);
  const auto landingPages = [&] {
    return each.timing == ReclaimTiming::CanWait ? demotedPages()[form] : 0u;
  };
  const auto pages = [&] { return pool_.freePageCount(walk.form) + landingPages(); };
  const uint32_t landing = landingPages();
  const uint32_t pagesBefore = pages();
  const uint64_t fillBefore = walk.device ? landingFill(walk) : 0;
  const ReclaimResult reclaimed =
      written       ? recycleState(each)
      : walk.device ? takeReclaim(each, demotionPages(), fillBefore)
                    : evictOne(each);
  if (!reclaimed.madeProgress && !reclaimed.evictedKv)
    return {reclaimed.pending ? FreeOutcome::Pending : FreeOutcome::Short};
  const uint32_t pagesAfter = pages();
  const uint64_t fillAfter = walk.device ? landingFill(walk) : 0;
  return {.outcome = fillAfter > fillBefore || landingPages() > landing ? FreeOutcome::Pending : FreeOutcome::Met,
          .nowBytes = reclaimed.reclaimedBytes,
          .laterBytes = fillAfter - std::min(fillAfter, fillBefore),
          .pages = pagesAfter - std::min(pagesAfter, pagesBefore),
          .stateBuffers = reclaimed.evictedState ? 1u : 0u};
}

uint64_t Cache::unitMost(const WalkUnit &unit) const {
  // Used only in the first phase, whose takes write nothing: no unit lands and no copy is given up for room.
  const uint64_t block = unit.candidate.id;
  const uint32_t unitPages = kv_.unitPages();
  const uint64_t own = kv_.pagesHeld(block);
  if (unit.unit == Unit::DeadLeaf || unit.unit == Unit::Leaf || unit.unit == Unit::UsedLeaf)
    return own;
  uint64_t units = 0;
  if (unitPages)
    for (const bool evict : {false, true}) {
      const KvCache::FreedCounts freed = kv_.freedCounts(block, pinRelease(block, evict));
      units = std::max<uint64_t>(units, freed.now + freed.written + freed.landing);
    }
  return units * unitPages + (kv_.residentLeaf(block) ? own : 0);
}

uint64_t Cache::stepMost(bool device) const {
  // A leaf with its unit, or a state's tail of units; a device need adds the extents they fill and empty.
  const uint64_t pages = 1 + (window_ ? uint64_t{window_->windowPages + 1} * kv_.unitPages() : 0);
  if (!device)
    return pages;
  const uint64_t extent = pool_.extentPages();
  uint64_t pageBytes = 0;
  for (const kv::PageForm form : kv::kAllPageForms)
    pageBytes = std::max<uint64_t>(pageBytes, pool_.bytesPerPage(form));
  return ((pages + extent - 1) / extent + 2) * extent * pageBytes;
}

FreeResult Cache::take(const VictimQuery &query, const engine::Victim &victim) {
  quotaGaveUpState_ = false;
  // A walk resumes only within the take that walked before it.
  struct ResumeEnd final {
    std::optional<WalkResume> &resume;
    ~ResumeEnd() { resume.reset(); }
  } const resumeEnd{resume_};
  const StateCache::ClaimScope claim{states_, query.rights.unwritten};
  const Walk walk = walkFor(query);
  const uint64_t block = blockOfKey(victim.key);
  const auto met = [](uint64_t nowBytes = 0) { return FreeResult{FreeOutcome::Met, nowBytes}; };
  switch (static_cast<Unit>(unitOfKey(victim.key))) {
  case Unit::Extent:
    if (const uint64_t released = releaseOtherForms(walk.form))
      return met(released);
    return {};
  case Unit::Reclaim: {
    // While the claim lacks something, the unit's count holds and the ledger would choose the same unit again.
    const auto phase = static_cast<ReclaimPhase>(block);
    const bool bytes = walk.device && !walk.inPlace;
    const uint64_t lacking = bytes ? query.lackingBytes : query.lackingPages;
    const uint64_t counted = bytes ? victim.bytes : victim.pages;
    // The count bounds one step: later steps by pages get what is left as budget, the others keep a step's margin.
    const uint64_t most = stepMost(bytes);
    const bool budgeted = phase == ReclaimPhase::Now && !bytes;
    struct BudgetEnd final {
      std::optional<uint64_t> &budget;
      bool &keeps;
      ~BudgetEnd() {
        budget.reset();
        keeps = false;
      }
    } const budgetEnd{stepBudget_, keepsExtents_};
    const auto extentsElsewhere = [&] {
      uint32_t extents = 0;
      for (const kv::PageForm other : kv::kAllPageForms)
        extents += other != walk.form && spill_ && walk.pages ? pool_.emptyExtents(other) : 0;
      return extents;
    };
    const auto goesOn = [&](const FreeResult &step) {
      return step.gave() && countsBounded_ && phase != ReclaimPhase::Written && phase != ReclaimPhase::UsedWritten &&
             (phase == ReclaimPhase::Now || !step.stateBuffers) &&
             !(step.stateBuffers && (query.need.lacksStateBuffers() || bytes));
    };
    const uint32_t extentsBefore = extentsElsewhere();
    // A state that leaves gives its bytes through the model's pool.
    const uint64_t statesBefore = states_.snapshot().bytes;
    const auto freedBytes = [&](const FreeResult &so) {
      return so.nowBytes + so.laterBytes + statesBefore - states_.snapshot().bytes;
    };
    // Landings are settled once for the whole take: a later step may complete again an extent an earlier one cancelled.
    const uint64_t fillStart = walk.device ? landingFill(walk) : 0;
    const auto credited = [&] { return walk.device && query.rights.waitsForLandings ? returning().landingBytes : 0; };
    const uint64_t creditedStart = credited();
    FreeResult taken = reclaimStep(walk, phase);
    if (checkAnswers_)
      checkKept();
    for (FreeResult step = taken; goesOn(step);) {
      const uint64_t freed = bytes ? taken.nowBytes + taken.laterBytes : taken.pages;
      if (freed >= lacking || (budgeted ? freed >= counted : freed + most > counted) ||
          extentsElsewhere() > extentsBefore ||
          (walk.inPlace && query.lackingBytes && freedBytes(taken) >= query.lackingBytes))
        break;
      if (budgeted)
        stepBudget_ = counted - freed;
      // In place, later steps release no extent: the count did not bound the bytes of other forms.
      keepsExtents_ = budgeted && walk.inPlace;
      step = reclaimStep(walk, phase);
      keepsExtents_ = false;
      if (checkAnswers_)
        checkKept();
      if (!step.gave())
        break;
      taken.outcome = step.outcome == FreeOutcome::Pending ? FreeOutcome::Pending : taken.outcome;
      taken.nowBytes += step.nowBytes;
      taken.laterBytes += step.laterBytes;
      taken.pages += step.pages;
      taken.stateBuffers += step.stateBuffers;
    }
    if (walk.device && taken.gave()) {
      // A release can cancel a landing: net it only as far as the claim or the ledger was credited for it.
      const uint64_t fillEnd = landingFill(walk), creditedEnd = credited();
      const uint64_t cancelled =
          std::min(fillStart - std::min(fillStart, fillEnd),
                   query.landingCredited + (creditedStart - std::min(creditedStart, creditedEnd)));
      const uint64_t filled = taken.nowBytes + (fillEnd - std::min(fillEnd, fillStart));
      const uint64_t gave = filled - std::min(filled, cancelled);
      const uint64_t now = std::min(taken.nowBytes, gave);
      taken.outcome = gave > now ? FreeOutcome::Pending : taken.outcome;
      taken.nowBytes = now;
      taken.laterBytes = gave - now;
      taken.nettedBytes = filled - gave;
      taken.nettedCredited = std::min(filled - gave, query.landingCredited);
    }
    return taken;
  }
  case Unit::Checkpoint:
  case Unit::State:
  case Unit::UsedState:
    break;
  default:
    return {};
  }
  if (!states_.reclaimable(block))
    return {};
  const UnitTaken taken = takeUnit(walk, {static_cast<Unit>(unitOfKey(victim.key)), {block, 0}}, walk.timing);
  if (taken.taken)
    return {.outcome = FreeOutcome::Met, .stateBuffers = 1};
  return {taken.pending ? FreeOutcome::Pending : FreeOutcome::Short};
}

void Cache::demoteChainsAbove(const Walk &walk, size_t firstWrite, const std::function<bool()> &enough) {
  if (walk.timing == ReclaimTiming::Immediate)
    return;
  std::unordered_set<uint64_t> freeing = freeingDemotions();
  const size_t started = writes_.size();
  for (size_t index = firstWrite; index < started; ++index) {
    if (writes_[index].write != model::WriteClass::Reclaim || !freeing.contains(writes_[index].block))
      continue;
    for (uint64_t above = kv_.key(writes_[index].block).parent; above; above = kv_.key(above).parent, ++searchVisits_) {
      if (!kv_.contains(above) || kv_.transfer(above) != KvCache::Transfer::None || kv_.copyHoldsPages(above) ||
          !kvNeededByState(above) || walk.keepsBlock(above, kv_.keeps(above)) ||
          (walk.scope.upTo == ReclaimClass::Ordinary && kvNeededByStateInUse(above)) ||
          !freesOnLanding(above, freeing))
        break;
      // Making room may have taken the block's unit, and its write with it.
      if (enough() || demoteKv(walk, above) != LeafReclaim::Started ||
          kv_.transfer(above) != KvCache::Transfer::Draining)
        return;
      freeing.insert(above);
    }
  }
}

void Cache::writeAhead(const VictimQuery &query) {
  if (!tier_ || !takesCacheWrites())
    return;
  Walk walk = walkFor(query);
  // The claim itself waits for no write; this walk starts the writes it lacks.
  walk.timing = ReclaimTiming::CanWait;
  // The start retries after a landing. Avoid a fruitless leaf search.
  if (reclaimWriteBlocked(walk))
    return;
  const auto landing = [&] {
    const std::array<uint32_t, kv::kPageForms> pages = demotedPages();
    uint64_t bytes = 0;
    for (const kv::PageForm form : kv::kAllPageForms)
      bytes += uint64_t{pages[static_cast<size_t>(form)]} * pool_.bytesPerPage(form);
    return bytes;
  };
  const auto enough = [&] { return landing() >= query.lackingBytes; };
  // Must stay the same class of leaves that nextUnit and nextStepUnit test.
  const KvCache::LeafWalk leaves{};
  for (std::optional<CacheEvictionCandidate> leaf = kv_.leafCandidate(leaves, 0); leaf && !enough();) {
    const uint64_t block = leaf->id;
    if (!kv_.copyHoldsPages(block) && kvNeededByState(block) && !kept({Unit::Leaf, *leaf}, walk)) {
      const size_t first = writes_.size();
      // Either its write waits for the tier, or it went without a copy: the start counts again.
      if (reclaimKvLeaf(walk, block, ReclaimTiming::CanWait) != LeafReclaim::Started || !kv_.contains(block))
        break;
      demoteChainsAbove(walk, first, enough);
    }
    leaf = kv_.leafCandidate(leaves, block);
  }
}

std::optional<Cache::IdleReply> Cache::idleAlternative(uint64_t prompt, uint64_t reply) const {
  // Reclaim already spares the resume point. Keep one alternative for a continuation or an edit.
  const auto resume = states_.resumePoint();
  if (!prompt || (resume != prompt && resume != reply) || !states_.ordinary(resume))
    return {};
  const auto block = resume == prompt ? reply : prompt;
  const auto publication = states_.idlePublication(block);
  if (!publication)
    return {};
  // Only the reply adds base pages. Either point adds at most the unshared part of its window.
  const uint32_t gap = (stateDepth(reply) - stateDepth(prompt)) / KvCache::pageTokens;
  const uint64_t window = window_ ? uint64_t{std::min(gap, window_->windowPages)} * window_->unitPages : 0;
  const uint64_t pages = (block == reply ? gap : 0) + window;
  const uint64_t rounded = (pages + extentPages() - 1) / extentPages() * extentPages();
  return IdleReply{block, publication, states_.bytes(block) + rounded * bytesPerPage(kv::PageForm::Full)};
}

bool Cache::wantIdleReply(IdleReply point) {
  const auto block = point.block;
  if (!point.publication || states_.idlePublication(block) != point.publication || !poisoned_.empty())
    return false;
  // A block's ancestors never change and wanted_ holds only block ids, so repeat idle passes need no chain walk.
  const auto ends = wanted_.states();
  if (ends.size() != 1 || ends.front() != block)
    setWantedChains({chainBlocks(block)});
  return true;
}

void Cache::setWantedChains(std::vector<std::span<const uint64_t>> chains) {
  // A chain is the unique ancestor path of its last block, so the wanted
  // set -- its blocks and the countWanted calls below -- is a function of
  // the lasts multiset alone. When it is unchanged (the usual case on the
  // ~500 ms control pass), rebuild and recount nothing. states() keeps its
  // previous order then; its readers are order-insensitive (keptStates
  // collects then sorts, certainReuse searches, checkInvariants counts).
  {
    const auto current = wanted_.states();
    size_t count = 0;
    bool sameOrder = true;
    for (const auto chain : chains)
      if (!chain.empty()) {
        sameOrder = sameOrder && count < current.size() && chain.back() == current[count];
        ++count;
      }
    if (count == current.size()) {
      if (sameOrder)
        return;
      bool same;
      // Small waiting queues also change often. Their bounded multiset
      // comparison needs no allocation or sorting on the rebuild path;
      // matching order above is the usual unchanged-queue case.
      constexpr size_t kSmallTips = 16;
      if (count <= kSmallTips) {
        same = std::ranges::all_of(chains, [&](const auto chain) {
          return chain.empty() ||
                 std::ranges::count(current, chain.back()) ==
                     std::ranges::count_if(chains, [&](const auto other) {
                       return !other.empty() && other.back() == chain.back();
                     });
        });
      } else {
        std::vector<uint64_t> lasts;
        lasts.reserve(count);
        for (const auto chain : chains)
          if (!chain.empty())
            lasts.push_back(chain.back());
        std::vector<uint64_t> previous(current.begin(), current.end());
        std::ranges::sort(lasts);
        std::ranges::sort(previous);
        same = lasts == previous;
      }
      if (same)
        return;
    }
  }
  RestoredChains wanted;
  for (const std::span<const uint64_t> chain : chains)
    wanted.add(chain);
  // Count the new chains before dropping the old, so that a chain that stays changes nothing.
  for (const uint64_t last : wanted.states())
    if (kv_.contains(last))
      kv_.countWanted(last, true);
  for (const uint64_t last : wanted_.states())
    if (kv_.contains(last))
      kv_.countWanted(last, false);
  wanted_ = std::move(wanted);
}

// Memory returns only as whole extents: free pages go first, then one victim at a time.

uint64_t Cache::releaseEmptyExtents(bool keepRunway) {
  return pool_.reclaimEmptyExtents(keepRunway, std::numeric_limits<uint32_t>::max());
}

Cache::ReclaimResult Cache::evictOne(const Walk &walk, std::optional<std::array<bool, kv::kPageForms>> reach) {
  bool waited = false;
  if (const std::optional<Victim> victim = takeOldest(walk, reach, waited))
    return {.madeProgress = true, .evictedState = !victim->kv};
  // Transfers land only in pollTransfers(), so what was in flight during the pass still is.
  return {.pending = waited || returns(walk)};
}

std::optional<Cache::Victim> Cache::takeOldest(const Walk &walk,
                                               std::optional<std::array<bool, kv::kPageForms>> reach, bool &waited) {
  using Phase = WalkCursor::Phase;
  WalkCursor cursor;
  TailScan tails;
  // Only if no earlier state can change priority. The leaves start over, as the parent may have become one.
  const auto passedOver = [&](const WalkUnit &each) {
    const bool state = each.unit == Unit::Checkpoint || each.unit == Unit::State || each.unit == Unit::LeafState ||
                       each.unit == Unit::UsedState || each.unit == Unit::UsedLeafState;
    return state && !walk.writes && states_.reclaimWrites(each.candidate.id);
  };
  const auto parentChanged = [&](uint64_t parent) {
    return parent && kv_.contains(parent) &&
           (states_.contains(parent) || (kv_.residentLeaf(parent) && !kvNeededByState(parent)));
  };
  if (resume_ && resume_->reach == reach && resume_->states == states_.entryCount() && resume_->disk == diskCalls_ &&
      !parentChanged(resume_->parent)) {
    tails = resume_->tails;
    cursor = resume_->cursor;
    cursor.last.reset();
    cursor.restartLeaves = true;
    if (checkAnswers_) {
      WalkCursor head, resumed = cursor;
      const auto firstTaken = [&](WalkCursor &from, TailScan scan) {
        std::optional<WalkUnit> each = nextStepUnit(walk, from, &scan);
        while (each && passedOver(*each))
          each = nextStepUnit(walk, from, &scan);
        return each;
      };
      const std::optional<WalkUnit> first = firstTaken(head, {}), next = firstTaken(resumed, tails);
      if (first.has_value() != next.has_value() ||
          (first && (first->unit != next->unit || first->candidate.id != next->candidate.id)))
        throw std::logic_error("a take's walk resumed at a unit other than a walk from the head gives");
    }
  }
  resume_.reset();
  const uint64_t disk = diskCalls_;
  const size_t writes = writes_.size(), states = states_.entryCount();
  uint32_t given = 0;
  while (const std::optional<WalkUnit> unit = nextStepUnit(walk, cursor, &tails)) {
    ++searchVisits_;
    const Phase phase = cursor.phase;
    given += passedOver(*unit) ? 0 : 1;
    const bool leaf = unit->unit == Unit::DeadLeaf || unit->unit == Unit::Leaf || unit->unit == Unit::UsedLeaf;
    if (leaf && reach && !leadsToReach(unit->candidate.id, *reach))
      continue;
    const uint64_t parent = kv_.key(unit->candidate.id).parent;
    const bool held = cursor.demotionsHeld || cursor.statesHeld;
    const WalkCursor at = cursor;
    // A unit that could free more than is left of the budget ends the step: the ledger counts again.
    const uint64_t most = stepBudget_ ? unitMost(*unit) : 0;
    if (stepBudget_ && most > *stepBudget_)
      return std::nullopt;
    // A release of a point on the SSD alone frees KV, no buffer.
    const bool buffers = !leaf && states_.stateResident(unit->candidate.id);
    const UnitTaken taken =
        takeUnit(walk, *unit, cursor.demotionsHeld ? ReclaimTiming::Immediate : walk.timing);
    if (taken.taken) {
      if (stepBudget_)
        *stepBudget_ -= most;
      if (leaf && !held && !tails.pending && given == 1 && states == states_.entryCount() && disk == diskCalls_ &&
          (phase == Phase::ByUse || phase == Phase::InUse))
        resume_ = WalkResume{reach, at, parent, states, disk};
      // The take can only have removed choices, unless quota work, a state change or a persistent copy came with it.
      else if (tails.exhausted && !persistent_ && walk.device && !walk.inPlace && takesCacheWrites() &&
               (leaf || unit->unit == Unit::Unwritten) && kv_.contains(unit->candidate.id) &&
               !kv_.windowPins(unit->candidate.id) && states == states_.entryCount() &&
               diskCalls_ - disk == writes_.size() - writes) {
        WalkCursor restart;
        if (unit->unit == Unit::Unwritten && given == 1 && !tails.pending)
          restart.phase = Phase::Unwritten;
        resume_ = WalkResume{reach, restart, 0, states, diskCalls_, tails};
      }
      return Victim{!buffers};
    }
    if (!taken.pending)
      continue;
    waited = true;
    switch (unit->unit) {
    case Unit::Checkpoint:
      // A checkpoint that waits ends its phase only; a recovery point holds back the newer states of its phase.
      if (phase == Phase::Checkpoints) {
        cursor = WalkCursor{.phase = phaseAfter(walk, cursor.phase)};
        break;
      }
      [[fallthrough]];
    case Unit::State:
    case Unit::UsedState:
      // The quota's work for that write may have taken the leaf the walk stood at.
      cursor.statesHeld = true;
      cursor.state.reset();
      cursor.restartLeaves = true;
      break;
    case Unit::Leaf:
    case Unit::UsedLeaf:
      // The tier takes no demotion until a transfer lands; leaves that free their page now still go.
      cursor.demotionsHeld = true;
      break;
    case Unit::Unwritten:
      // Nothing lands within a take, so a tier without room refuses every later unit too.
      if (!tier_->canDemote(model::WriteClass::Reclaim))
        cursor = WalkCursor{.phase = phaseAfter(walk, cursor.phase)};
      break;
    default:
      break;
    }
  }
  waited |= tails.pending;
  return std::nullopt;
}

uint64_t Cache::releaseOtherForms(kv::PageForm form) {
  if (!spill_)
    return 0;
  const uint32_t all = std::numeric_limits<uint32_t>::max();
  uint64_t released = 0;
  for (const kv::PageForm other : kv::kAllPageForms)
    if (other != form)
      released += pool_.reclaimEmptyExtents(true, all, other);
  if (!released && form == kv::PageForm::Index && compactExtent(kv::PageForm::Full))
    released = pool_.reclaimEmptyExtents(true, all, kv::PageForm::Full);
  return released;
}

Cache::ReclaimResult Cache::takeReclaim(const Walk &walk, const std::array<uint32_t, kv::kPageForms> &demotions,
                                      uint64_t fillBefore) {
  // Free pages first. An extent that only refills the runway gives nothing yet; the next one does.
  for (ReclaimResult released; (released = releaseExtent(walk)).madeProgress;)
    if (released.reclaimedBytes)
      return released;
  // Then victims, until an extent is released, landing pages fill one, a need in place gains a page, or a state goes.
  bool evictedKv = false;
  // A state frees the window units only it held, and those may fill whole extents.
  const auto outcome = [&](ReclaimResult result) {
    result.evictedKv = evictedKv;
    if (result.evictedState)
      for (ReclaimResult released; (released = releaseExtent(walk)).madeProgress;)
        result.reclaimedBytes += released.reclaimedBytes;
    return result;
  };
  const auto index = static_cast<size_t>(walk.form);
  const auto inPlacePages = [&] {
    return pool_.freePageCount(walk.form) + (walk.timing == ReclaimTiming::CanWait ? demotedPages()[index] : 0);
  };
  const uint32_t inPlaceBefore = inPlacePages();
  const auto enough = [&] {
    return landingFill(walk) > fillBefore || (walk.inPlace && inPlacePages() > inPlaceBefore);
  };
  for (;; ++searchVisits_) {
    const std::array<bool, kv::kPageForms> reach = formsInReach(walk, demotions);
    if (std::ranges::none_of(reach, std::identity{}))
      break;
    const size_t writes = writes_.size();
    const ReclaimResult evicted = evictOne(walk, reach);
    if (!evicted.madeProgress || evicted.evictedState)
      return outcome(evicted);
    evictedKv = true;
    demoteChainsAbove(walk, writes, enough);
    if (const ReclaimResult released = releaseExtent(walk); released.reclaimedBytes)
      return outcome(released);
    if (enough())
      return outcome({.madeProgress = true});
  }
  // No form in reach: only states can go.
  return outcome(evictOne(walk, std::array<bool, kv::kPageForms>{}));
}

uint32_t Cache::reusablePages(ReclaimClass upTo, kv::PageForm form) const {
  const uint32_t unheld = pool_.reusablePages(form);
  if (upTo == ReclaimClass::InUse)
    return unheld;
  return unheld - kv_.keptPages(KvCache::keepBit(KvCache::Keep::Used))[static_cast<size_t>(form)];
}

Cache::ReclaimResult Cache::recycleState(const Walk &walk) {
  // The count and the take must name the same staged state.
  if (const uint64_t staged = walkedStates(walk, walk.scope.upTo).staged; staged && states_.reclaimable(staged)) {
    const StateEviction eviction = reclaimState(walk, staged);
    if (eviction.evicted || eviction.pending)
      return {.madeProgress = eviction.evicted, .pending = eviction.pending, .evictedState = eviction.evicted};
  }
  return {.pending = returns(walk)};
}

Cache::LeafReclaim Cache::reclaimKvLeaf(const Walk &walk, uint64_t block, ReclaimTiming timing) {
  // No state in RAM sits on the leaf; one on disk stays as long as the leaf has a copy.
  if (kv_.copyHoldsPages(block)) {
    kv_.dropPage(block);
    return LeafReclaim::Started;
  }
  // A take never stops at a leaf it can neither write nor drop: it goes with the disk subtree that needs it.
  if (kvNeededByState(block)) {
    if (timing == ReclaimTiming::Immediate && takesCacheWrites())
      return LeafReclaim::Impossible;
    const LeafReclaim demotion = demoteKv(walk, block);
    if (demotion != LeafReclaim::Impossible)
      return demotion;
  }
  if (kv_.hasDiskChildren(block) && !dropDiskSubtree(block))
    return LeafReclaim::Impossible;
  if (states_.contains(block))
    static_cast<void>(releaseState(block, true));
  kv_.erase(block);
  return LeafReclaim::Started;
}

bool Cache::dropDiskSubtree(uint64_t block) {
  // A state's write in flight pins only its own block.
  const std::vector<uint64_t> subtree = kv_.subtree(block);
  if (subtree.empty() || std::ranges::any_of(subtree, [&](uint64_t below) { return states_.writing(below); }))
    return false;
  dropSubtree(subtree, true);
  return true;
}

void Cache::dropSubtree(std::span<const uint64_t> subtree, bool counted) {
  for (const uint64_t below : subtree) {
    if (states_.contains(below))
      static_cast<void>(releaseState(below, true, counted));
    // A poisoned block below may have left with its last child.
    if (kv_.contains(below))
      kv_.erase(below);
  }
}

void Cache::dropPoisoned() {
  std::erase_if(poisoned_, [&](uint64_t block) {
    if (!kv_.contains(block))
      return true;
    dropSubtree(kv_.subtree(block), false);
    kv_.erasePoisonedLeaf(block);
    return !kv_.contains(block);
  });
}

bool Cache::leadsToReach(uint64_t block, const std::array<bool, kv::kPageForms> &reach) const {
  for (; block; block = kv_.key(block).parent, ++searchVisits_)
    if (reach[static_cast<size_t>(pool_.form(kv_.page(block)))])
      return true;
  return false;
}

std::array<bool, kv::kPageForms> Cache::formsInReach(const Walk &walk,
                                                    const std::array<uint32_t, kv::kPageForms> &demoting) const {
  std::array<bool, kv::kPageForms> reach{};
  for (const kv::PageForm form : kv::kAllPageForms) {
    const auto index = static_cast<size_t>(form);
    const uint32_t reusable = reusablePages(walk.scope.upTo, form);
    reach[index] = walk.reaches(form, reusable, demoting[index], pool_.extentPages()) ||
                   (walk.inPlace && form == walk.form &&
                    reusable > pool_.freePageCount(form) + demotionPages()[index]);
  }
  return reach;
}

Cache::ReclaimResult Cache::releaseExtent(const Walk &walk) {
  if (keepsExtents_)
    return {};
  constexpr std::array kForms = kv::kAllPageForms;
  // A need in place takes the pages it frees; an extent released would only be allocated again.
  const auto releases = [&](kv::PageForm form) {
    return !(walk.inPlace && form == walk.form) && walk.releases(form, pool_.freePageCount(form), pool_.extentPages());
  };
  for (const kv::PageForm form : kForms)
    if (releases(form))
      if (const uint64_t bytes = pool_.reclaimEmptyExtents(walk.keeps(form), 1, form))
        return {true, bytes};
  for (const kv::PageForm form : kForms)
    if (releases(form) && compactExtent(form))
      return {true, pool_.reclaimEmptyExtents(walk.keeps(form), 1, form)};
  return {};
}

bool Cache::compactExtent(std::optional<kv::PageForm> form) {
  const auto start = AwakeClock::now();
  const KvPageMoves moves = pool_.compactExtent(pagesInTransfer(), form);
  if (moves.empty())
    return false;
  followMoves(moves);
  extentCompactMaxMilliseconds_ =
      std::max(extentCompactMaxMilliseconds_, millisecondsSince(start));
  return true;
}

std::vector<uint32_t> Cache::pagesInTransfer() const {
  std::vector<uint32_t> pages;
  pages.reserve((writes_.size() + restores_.size()) * kv_.blockPages());
  // Built in place to avoid a vector per block.
  for (const Write &write : writes_) {
    pages.push_back(kv_.page(write.block));
    for (const uint32_t page : kv_.window(write.block))
      pages.push_back(page);
  }
  for (const auto &[block, _] : restores_) {
    pages.push_back(kv_.page(block));
    for (const uint32_t page : kv_.window(block))
      pages.push_back(page);
  }
  // A window read holds the unit; the base page is the waiting request's and may go when it cancels.
  for (const UnitRead &read : unitReads_) {
    const auto held = std::span(read.pages).subspan(read.waiters.empty() ? 1 : 0);
    pages.insert(pages.end(), held.begin(), held.end());
  }
  return pages;
}

void Cache::followMoves(const KvPageMoves &moves) {
  kv_.followPages(moves);
  // The moves stamped by generation: each table entry probes the stamp
  // array in O(1) instead of binary-searching the moves (the absent
  // sentinel in window tables is out of range and never stamped).
  if (moveStamp_.size() < pool_.pageCount()) {
    moveDest_.assign(pool_.pageCount(), 0);
    moveStamp_.assign(pool_.pageCount(), 0);
    moveGeneration_ = 0;
  }
  if (++moveGeneration_ == 0) {
    std::ranges::fill(moveStamp_, 0);
    moveGeneration_ = 1;
  }
  for (const kv::PageCopy &move : moves.moved)
    if (move.from < moveStamp_.size()) {
      moveStamp_[move.from] = moveGeneration_;
      moveDest_[move.from] = move.to;
    }
  const auto follow = [&](uint32_t page) {
    return page < moveStamp_.size() && moveStamp_[page] == moveGeneration_ ? moveDest_[page] : page;
  };
  for (auto &[_, active] : requests_) {
    const size_t pages = active.pages.size();
    size_t first = pages;
    for (size_t index = 0; index < pages; ++index) {
      uint32_t &page = active.pages[index];
      const uint32_t destination = follow(page);
      if (destination == page)
        continue;
      active.indexPages += pool_.form(destination) == kv::PageForm::Index;
      active.indexPages -= pool_.form(page) == kv::PageForm::Index;
      page = destination;
      first = std::min(first, index);
    }
    for (std::vector<uint32_t> &table : active.windows)
      for (size_t index = 0; index < table.size(); ++index)
        if (const uint32_t destination = follow(table[index]); destination != table[index]) {
          table[index] = destination;
          first = std::min(first, index);
        }
    if (first < pages)
      pagesChanged(active, static_cast<uint32_t>(first));
  }
}

bool Cache::transfersInFlight() const noexcept {
  return transfersInFlight(Walk{.scope = {.upTo = ReclaimClass::InUse}});
}

bool Cache::unitsLanding() const noexcept {
  return std::ranges::any_of(writes_, [&](const Write &write) { return kv_.unitLeaving(write.block); });
}

bool Cache::transfersInFlight(const Walk &walk) const noexcept {
  return !restores_.empty() || !unitReads_.empty() || writes(model::WriteClass::Reclaim) || copyAheadReturns(walk) ||
         states_.writing() || spillingWrites() || unitsLanding();
}

bool Cache::returnsInFlight(const Walk &walk, const Shortfall &shortfall) const noexcept {
  if (!restores_.empty() || !unitReads_.empty() || writes(model::WriteClass::Reclaim) || copyAheadReturns(walk) ||
      states_.writing() || unitsLanding())
    return true;
  // Without a demotion in flight, only written-through pages that will spill come back.
  const uint32_t freed = pendingPages(shortfall.form);
  return freed && shortfall.pages &&
         pool_.freePageCount(shortfall.form) + freed >= shortfall.pages;
}

uint32_t Cache::pendingPages(kv::PageForm form) const noexcept {
  // Only a Full page waits for its copy; an Index page's block already has one.
  if (form != kv::PageForm::Full)
    return 0;
  uint32_t pages = spillingWrites();
  for (const Write &write : writes_)
    pages += write.write == model::WriteClass::Reclaim ? (write.unit ? kv_.unitPages() : kv_.pagesHeld(write.block)) : 0;
  return pages;
}

bool Cache::needsWriteAhead(uint64_t demandBytes) const {
  const uint64_t copying = copyingAheadBytes();
  if (copying >= demandBytes)
    return false;
  const MemoScope scope{*this};
  const auto walk = walkFor({.need = {.bytes = demandBytes}});
  const uint64_t remaining = demandBytes - copying;
  const auto count = reach(walk, ReclaimClass::Ordinary, remaining);
  return count.now.bytes + count.written.bytes < remaining;
}

uint64_t Cache::copyingAheadBytes() const noexcept {
  uint64_t bytes = states_.persistingBytes();
  for (const Write &write : writes_)
    if (write.write == model::WriteClass::Persist)
      bytes += pool_.bytesPerPage(pool_.form(kv_.page(write.block))) * kv_.pagesHeld(write.block);
  return bytes;
}

uint32_t Cache::writes(model::WriteClass write) const noexcept {
  return writeCounts_[static_cast<size_t>(write)];
}

bool Cache::copyAheadReturns(const Write &write, const Walk &walk, ReclaimClass upTo) const noexcept {
  const KvCache::Keeps stays = KvCache::keepBit(KvCache::Keep::Busy) | keptChains(walk, upTo);
  return write.write != model::WriteClass::Reclaim && !(kv_.keeps(write.block) & stays) &&
         !(walk.reused && walk.reused->holds(write.block));
}

bool Cache::copyAheadReturns(const Walk &walk) const noexcept {
  return std::ranges::any_of(writes_,
                             [&](const Write &each) { return copyAheadReturns(each, walk, walk.scope.upTo); });
}

uint32_t Cache::spillingWrites() const noexcept {
  // Each spilling page needs a free Index page to take its index.
  if (!spill_)
    return 0;
  const auto spilling = std::ranges::count_if(writes_, [&](const Write &write) { return spillsOnLanding(write); });
  return std::min(static_cast<uint32_t>(spilling), pool_.freePageCount(kv::PageForm::Index));
}

bool Cache::spillsOnLanding(const Write &write) const {
  // pendingPages counts every demotion already.
  return spill_->always && write.write != model::WriteClass::Reclaim && spillable(write.block);
}

uint64_t Cache::spillRoom() const noexcept {
  if (!spill_)
    return 0;
  const uint64_t active = heldSlotBytes() + diskBudget_->committedBytes();
  const uint64_t limit = diskBudget_->activeLimitBytes();
  return limit > active ? limit - active : 0;
}

bool Cache::commitSpill(uint64_t requestId, uint32_t pages, const ChainCopies &copies) {
  Request &active = request(requestId);
  if (active.mode != KvMode::Spill)
    throw std::logic_error("only a Spill request commits quota");
  if (!commit(active, pages, copies.unheld))
    return false;
  active.committedCopies = copies.copied;
  return true;
}

bool Cache::convertToSpill(uint64_t requestId, uint32_t pages) {
  Request &active = request(requestId);
  if (!spill_ || active.mode == KvMode::Spill || spillGate() != SpillGate::Open ||
      !commit(active, pages))
    return false;
  active.mode = KvMode::Spill;
  active.spillOrder = ++spillSequence_;
  oweCopies(active, active.cachedBlocks);
  static_cast<void>(writeThrough());
  return true;
}

bool Cache::takesQuota(uint64_t block) const { return kv_.kvCopied(block) && !kv_.held(block); }

bool Cache::holdsCopy(const Request &active, uint32_t index) const {
  const uint64_t block = active.cachedBlocks[index];
  return kv_.page(block) == active.pages[index] && kv_.kvCopied(block);
}

bool Cache::restoreTakesQuota(std::span<const uint64_t> chain) const {
  if (!spill_)
    return false;
  for (const uint64_t block : chain)
    if (takesQuota(block))
      return true;
  return false;
}

bool Cache::holdsActiveKvQuota(uint64_t requestId) const {
  const auto found = requests_.find(requestId);
  return found != requests_.end() && (found->second.committedPages || found->second.heldCopies);
}

Cache::ChainCopies Cache::chainCopies(uint64_t block) const {
  ChainCopies copies{};
  if (!block)
    return copies;
  for (const uint64_t id : kv_.chain(block).blocks) {
    copies.copied += kv_.kvCopied(id);
    copies.unheld += takesQuota(id);
  }
  return copies;
}

uint32_t Cache::diskOnlyTokens(uint64_t block) const {
  if (!block)
    return 0;
  const KvCache::Chain chain = kv_.chain(block);
  return static_cast<uint32_t>(std::ranges::count_if(chain.pages, [&](uint32_t page) {
           return page == KvCache::noPage || pool_.form(page) == kv::PageForm::Index;
         })) * KvCache::pageTokens;
}

bool Cache::commit(Request &active, uint32_t pages, uint32_t unheld) {
  if ((pages || unheld) && !diskBudget_->commit(uint64_t{pages} * spillSlotBytes(),
                                    heldSlotBytes() + uint64_t{unheld} * spillSlotBytes()))
    return false;
  active.committedPages += pages;
  return true;
}

void Cache::recommit(Request &active) {
  if (!commit(active, 1))
    ++spilled_.revokedCommitments;
}

void Cache::returnCommitment(Request &active, uint32_t pages) noexcept {
  pages = std::min(pages, active.committedPages);
  if (!pages)
    return;
  active.committedPages -= pages;
  diskBudget_->uncommit(uint64_t{pages} * spillSlotBytes());
}

void Cache::oweCopies(Request &active, std::span<const uint64_t> blocks) {
  for (uint64_t block : blocks)
    if (!kv_.kvCopied(block))
      active.owedCopies.push_back(block);
}

uint32_t Cache::writeThrough() {
  uint32_t started = 0;
  if (!spill_ || !kvTierWritable())
    return started;
  // A write found the volume full: wait until there is room for another slot.
  if (writeThroughPaused_) {
    if (heldSlotBytes() + spillSlotBytes() > diskBudget_->activeLimitBytes())
      return started;
    writeThroughPaused_ = false;
  }
  // The requests that began to spill first write first.
  std::vector<Request *> spilling;
  for (auto &[_, active] : requests_)
    if (active.mode == KvMode::Spill && !active.owedCopies.empty())
      spilling.push_back(&active);
  std::sort(spilling.begin(), spilling.end(),
            [](const Request *left, const Request *right) { return left->spillOrder < right->spillOrder; });
  for (Request *active : spilling)
    if (!writeThrough(*active, started))
      break;
  return started;
}

bool Cache::writeThrough(Request &active, uint32_t &started) {
  while (!active.owedCopies.empty()) {
    const uint64_t block = active.owedCopies.front();
    // It got a copy meanwhile, or its restore failed and its page holds nothing to write.
    if (kv_.kvCopied(block) || !kv_.matchable(block)) {
      active.owedCopies.pop_front();
      returnCommitment(active, 1);
      continue;
    }
    if (!tier_->canDemote(model::WriteClass::Spill))
      return false;
    // Past its commitment a page commits its own slot. Without room it stays Full, and the others still write.
    if (!active.committedPages && !commit(active, 1))
      return true;
    // Never gives up the only copy of a state in use. No slot means no room for any request.
    std::shared_ptr<model::KvDiskSlot> slot =
        acquireDiskSlot(parts_, model::DiskBudget::Draw::Commitment, false);
    if (!slot)
      return false;
    --active.committedPages;
    // The file stopped taking writes: the slot went back, so commit it again.
    if (!startKvWrite(block, std::move(slot), parts_, false, model::WriteClass::Spill)) {
      recommit(active);
      return false;
    }
    active.owedCopies.pop_front();
    ++started;
  }
  return true;
}

bool Cache::spillable(uint64_t block, const ReleaseRule &rule, const Request *converts) const {
  const uint32_t index = kv_.chainLength(block) - 1;
  if (index < spill_->densePages || (index < rule.kept.size() && rule.kept[index] == block))
    return false;
  bool held = false;
  for (const auto &[id, holder] : requests_) {
    if (holder.cachedBlocks.size() <= index || holder.cachedBlocks[index] != block)
      continue;
    if ((holder.mode != KvMode::Spill && &holder != converts) ||
        index + spill_->windowPages >= holder.cachedBlocks.size() || (rule.takesFrom && !rule.takesFrom(id)))
      return false;
    held = true;
  }
  return held;
}

TokenAdmission Cache::spillWritten(SpilledExtents extents) {
  if (!spill_)
    return {};
  return moveLandedPages([this] { return spill_->always ? landedPages() : std::vector<uint32_t>{}; }, extents);
}

void Cache::forReleasable(const Request &active, const ReleaseRule &rule, const ReleaseCount &count,
                          const std::function<bool(uint32_t, uint64_t, bool)> &each) const {
  if (!spill_ || active.mode != KvMode::Spill)
    return;
  // An owed copy lands only while Spill writes are under way; with none in flight something holds them back.
  const bool writing = writes(model::WriteClass::Spill) != 0;
  for (uint32_t index = 0; index < active.cachedBlocks.size(); ++index) {
    const uint32_t page = active.pages[index];
    const uint64_t block = active.cachedBlocks[index];
    if (pool_.form(page) != kv::PageForm::Full || kv_.page(block) != page || count.blocks.contains(block) ||
        !spillable(block, rule))
      continue;
    const KvCache::Transfer transfer = kv_.transfer(block);
    const bool clean = kv_.kvCopied(block) && transfer == KvCache::Transfer::None;
    if (!clean && transfer != KvCache::Transfer::Draining && !(writing && transfer == KvCache::Transfer::None))
      continue;
    if (!each(index, block, clean))
      return;
  }
}

std::vector<uint64_t> Cache::holdersAt(uint32_t index, uint64_t block) const {
  std::vector<uint64_t> holders;
  for (const auto &[id, holder] : requests_)
    if (holder.cachedBlocks.size() > index && holder.cachedBlocks[index] == block)
      holders.push_back(id);
  return holders;
}

Cache::ReleasablePages Cache::releasablePages(uint64_t requestId, const ReleaseRule &rule,
                                              const ReleaseCount &count) const {
  ReleasablePages result;
  forReleasable(request(requestId), rule, count, [&](uint32_t index, uint64_t block, bool clean) {
    if (!result.clean && !result.landing)
      for (const uint64_t holder : holdersAt(index, block))
        if (!count.holders.contains(holder))
          result.holders.push_back(holder);
    ++(clean ? result.clean : result.landing);
    return true;
  });
  return result;
}

void Cache::countRelease(uint64_t requestId, const ReleaseMoves &moves, bool landing, const ReleaseRule &rule,
                         ReleaseCount &count) const {
  uint32_t counted = 0;
  forReleasable(request(requestId), rule, count, [&](uint32_t index, uint64_t block, bool clean) {
    if (counted == moves.pages)
      return false;
    if (!clean && !landing)
      return true;
    if (!counted++)
      for (const uint64_t holder : holdersAt(index, block))
        count.holders.insert(holder);
    count.blocks.insert(block);
    return true;
  });
  count.beside += moves.pages;
  count.extents += moves.extents;
}

ReleaseCount Cache::releaseCount(const VictimQuery &query) const {
  constexpr kv::PageForm full = kv::PageForm::Full;
  if (!spill_ || spill_->always)
    return {};
  const uint32_t extent = pool_.extentPages();
  const uint32_t empty = pool_.emptyExtents(full) * extent;
  // A cache reclaim can empty these before the first lane releases; both draw on the same unfixed extents.
  const uint32_t reusable = pool_.reusablePages(full) - empty;
  if (reusable >= extent)
    return {.extents = reusable / extent};
  const uint32_t free = pool_.freePageCount(full) - empty;
  return {.beside = free - std::min(free, walkFor(query).keptPages[static_cast<size_t>(full)])};
}

Cache::ReleaseMoves Cache::releaseMoves(uint32_t pages, bool landing, const ReleaseCount &count) const {
  const uint32_t extent = pool_.extentPages();
  uint32_t extents = completedExtents(count.beside, pages, extent, false);
  if (!landing) {
    const uint32_t unpinned = pool_.unfixedExtents(pagesInTransfer(), kv::PageForm::Full);
    extents = std::min(extents, unpinned - std::min(unpinned, count.extents));
  }
  const uint32_t moves = std::min(pages, extents * extent);
  const uint32_t firstRunway = std::min(moves, pool_.freePageCount(kv::PageForm::Index));
  if (!moves || firstRunway + pool_.freePageCount(kv::PageForm::Full) < extent)
    return {};
  return {.pages = moves, .extents = extents};
}

uint32_t Cache::inPlaceIndexPages(uint32_t pages) const noexcept {
  const uint64_t besideRunway = uint64_t{pages} + pool_.extentPages();
  return pages && pool_.freePageCount(kv::PageForm::Index) >= besideRunway ? static_cast<uint32_t>(besideRunway) : 0;
}

uint32_t Cache::inPlaceMoves(uint32_t pages, uint32_t clean) const {
  const uint32_t extent = pool_.extentPages();
  if (!pages || pages > clean)
    return 0;
  if (inPlaceIndexPages(pages))
    return pages;
  return clean - pages >= extent && releaseMoves(extent, false).pages ? pages + extent : 0;
}

uint32_t Cache::releasePages(uint64_t requestId, uint32_t pages, bool inPlace, const ReleaseRule &rule,
                             uint32_t beside) {
  const Request &active = request(requestId);
  if (!spill_ || active.mode != KvMode::Spill || !pages)
    return 0;
  // Any page past whole extents would free nothing and cost the lane a later read of its block.
  const auto found =
      static_cast<uint32_t>(landedPages(active, pages + (inPlace ? pool_.extentPages() : 0), rule).size());
  const uint32_t wanted =
      inPlace ? inPlaceMoves(pages, found) : releaseMoves(found, false, {.beside = beside}).pages;
  if (!wanted)
    return 0;
  const uint32_t claimed = inPlace ? pool_.freePageCount(kv::PageForm::Full) + pages : 0;
  const uint64_t moves = spilled_.spillMoves;
  const uint64_t before = pool_.allocatedBytes();
  static_cast<void>(moveLandedPages(
      [&] { return landedPages(active, wanted - static_cast<uint32_t>(spilled_.spillMoves - moves), rule); },
      inPlace && wanted == pages ? std::nullopt : std::optional(SpilledExtents::Released), claimed));
  const auto moved = static_cast<uint32_t>(spilled_.spillMoves - moves);
  // A release counts only if it freed what it was for.
  if (moved && (inPlace || pool_.allocatedBytes() < before)) {
    ++spilled_.releases;
    spilled_.releasedPages += moved;
  }
  return moved;
}

std::vector<uint32_t> Cache::landedPages() const {
  std::vector<uint32_t> pages;
  for (const auto &[_, active] : requests_) {
    const std::vector<uint32_t> landed = landedPages(active, std::numeric_limits<uint32_t>::max(), {});
    pages.insert(pages.end(), landed.begin(), landed.end());
  }
  // Requests on one prefix list its pages once each.
  std::sort(pages.begin(), pages.end());
  pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
  return pages;
}

std::vector<uint32_t> Cache::landedPages(const Request &active, uint32_t most, const ReleaseRule &rule) const {
  std::vector<uint32_t> pages;
  if (most)
    forReleasable(active, rule, {}, [&](uint32_t index, uint64_t, bool clean) {
      if (clean)
        pages.push_back(active.pages[index]);
      return pages.size() < most;
    });
  return pages;
}

TokenAdmission Cache::moveLandedPages(const std::function<std::vector<uint32_t>()> &landed,
                                      std::optional<SpilledExtents> extents, uint32_t claimed) {
  // A runway at a time, as the extents each round empties pay for the next; gathering moves the rest.
  for (std::vector<uint32_t> pages = landed();; pages = landed()) {
    const size_t count = std::min<size_t>(pages.size(), pool_.freePageCount(kv::PageForm::Index));
    if (count) {
      followMoves(pool_.movePages(std::span<const uint32_t>(pages).first(count), kv::PageForm::Index).moves);
      spilled_.spillMoves += count;
    }
    if (!extents)
      return {};
    if (!pages.empty()) {
      if (*extents == SpilledExtents::Released)
        while (compactExtent(kv::PageForm::Full)) {
        }
      // The pages that wait free theirs too.
      const uint64_t freeing = uint64_t{pool_.freePageCount(kv::PageForm::Full)} + pages.size() - count;
      const auto past = static_cast<uint32_t>(freeing > claimed ? (freeing - claimed) / pool_.extentPages() : 0);
      static_cast<void>(
          pool_.reclaimEmptyExtents(*extents == SpilledExtents::KeepRunway, past, kv::PageForm::Full));
    }
    const bool waiting = count < pages.size();
    const uint32_t free = pool_.freePageCount(kv::PageForm::Index);
    if (!waiting && free >= pool_.extentPages())
      return {};
    if (const metal::AllocationResult runway = pool_.fillRunway(kv::PageForm::Index); !runway)
      return {TokenAdmissionFailure::Denied,
              waiting ? static_cast<uint32_t>(pages.size() - count) : pool_.extentPages() - free, free,
              runway.failure, kv::PageForm::Index};
  }
}

bool Cache::owesCopies(uint64_t requestId) const { return !request(requestId).owedCopies.empty(); }

bool Cache::takesCopies(uint64_t requestId) const {
  return !owesCopies(requestId) && !writeThroughPaused_ && tier_->canDemote(model::WriteClass::Spill);
}

uint32_t Cache::indexPages(uint64_t requestId) const { return request(requestId).indexPages; }

bool Cache::holdsIndexPages(uint64_t requestId) const { return indexPages(requestId) != 0; }

bool Cache::restoresIndexPages(std::span<const uint64_t> chain) const {
  if (!spill_)
    return false;
  for (uint32_t position = 0; position < chain.size(); ++position) {
    const uint32_t page = kv_.page(chain[position]);
    if (page == KvCache::noPage ? position >= spill_->densePages : pool_.form(page) == kv::PageForm::Index)
      return true;
  }
  return false;
}

void Cache::poisonCopy(uint64_t block) {
  // Every lane and layer that could not read it reports it.
  if (!kv_.matchable(block))
    return;
  // Nothing below the block matches any more.
  states_.invalidate(block);
  kv_.poison(block);
  poisoned_.push_back(block);
  dropPoisoned();
}

KvSpillSnapshot Cache::spillSnapshot() const {
  KvSpillSnapshot result = spilled_;
  result.spilledPages = kv_.indexBlocks();
  result.writeThroughInFlight = writes(model::WriteClass::Spill);
  result.writeThroughPaused = writeThroughPaused_;
  result.rewrites = kv_.rewrites();
  result.restore = restoreLatency_.snapshot();
  if (spill_) {
    result.spilledBytes = uint64_t{result.spilledPages} * spillSlotBytes();
    result.activeLimitBytes = diskBudget_->activeLimitBytes();
    result.heldBytes = heldSlotBytes();
    result.committedBytes = diskBudget_->committedBytes();
  }
  return result;
}

void Cache::checkKept() const {
  // A stale answer would release a state a conversation still resumes from.
  dropKept();
  static const std::unordered_set<uint64_t> none;
  for (const auto &[block, answer] : history_)
    if (supersededNow(block, none) != answer)
      throw std::logic_error("cache invariant broken: the kept answer of history at block " +
                             std::to_string(block) + " is " + (answer ? "superseded" : "not superseded") +
                             " where a search finds it otherwise");
}

void Cache::checkInvariants() const {
  const auto check = [](bool holds, const char *what) {
    if (!holds)
      throw std::logic_error(std::string("cache invariant broken: ") + what);
  };
  checkKept();
  std::unordered_map<uint64_t, uint32_t> wanted;
  for (const uint64_t last : wanted_.states())
    ++wanted[last];
  const uint64_t point = states_.resumePoint();
  kv_.checkInvariants([this](uint64_t block) { return states_.onDisk(block); },
                      [&](uint64_t block) {
                        check(!states_.stateResident(block) || kv_.page(block) != KvCache::noPage,
                              "a state in RAM sits on a block with a page");
                        const auto chains = wanted.find(block);
                        return KvCache::Marks{.state = states_.marks(block),
                                              .stateInRam = states_.stateResident(block),
                                              .wanted = chains == wanted.end() ? 0 : chains->second,
                                              .resumePoint = block == point};
                      },
                      [this](uint64_t block) {
                        const bool needed = kvNeededByState(block);
                        return KvCache::LeafKind{.dead = !needed,
                                                 .inUse = needed && kvNeededByStateInUse(block),
                                                 .stateInRam = needed && states_.stateResident(block),
                                                 .copied = needed && kv_.copyHoldsPages(block)};
                      });
  uint64_t committed = 0;
  for (const auto &[_, active] : requests_) {
    check(active.cachedBlocks.size() <= active.pages.size(),
          "a request has a page for each of its blocks");
    check(active.windows.size() + 1 == kv_.blockPages() &&
              std::ranges::all_of(active.windows,
                                  [&](const std::vector<uint32_t> &table) { return table.size() == active.pages.size(); }),
          "a request has a window table per page of a block's window unit");
    check(active.windowFrom <= active.pages.size(), "a request's window starts within its pages");
    for (uint32_t index = 0; index < active.pages.size(); ++index)
      for (uint32_t table = 0; table < active.windows.size(); ++table) {
        const uint32_t page = active.windows[table][index];
        if (index < active.windowFrom) {
          check(page == KvCache::noPage, "a request holds no unit of a block its window passed");
          continue;
        }
        check(page != KvCache::noPage && pool_.pageActive(page),
              "a request holds the window unit of each block its window reads");
      }
    uint32_t indexPages = 0;
    for (uint32_t index = 0; index < active.pages.size(); ++index) {
      const uint32_t page = active.pages[index];
      check(pool_.pageActive(page), "a request holds its pages");
      if (pool_.form(page) != kv::PageForm::Index)
        continue;
      ++indexPages;
      check(index < active.cachedBlocks.size() && kv_.blockOn(page) == active.cachedBlocks[index],
            "an Index page holds the request's own block");
      check(!spill_ || index >= spill_->densePages, "no page of the dense history holds only its index");
    }
    for (uint32_t index : active.deferredIndices)
      check(index < active.cachedBlocks.size() && pool_.form(active.pages[index]) == kv::PageForm::Full,
            "a deferred Index page has a Full writer page");
    check(indexPages == active.indexPages, "a request counts its Index pages");
    if (!active.dirtyFrom && active.revision) {
      const model::KvPageSources *sources = active.sources.get();
      check((sources != nullptr) == (indexPages != 0),
            "a cut has sources exactly when a page is Index");
      for (uint32_t page = 0; sources && page < active.pages.size(); ++page)
        check((*sources)[page].block == sourceOf(active.pages[page]).block,
              "a cut's source names its page's block");
    }
    check(active.mode == KvMode::Spill || (!active.committedPages && active.owedCopies.empty()),
          "only a Spill request commits quota or owes copies");
    if (active.mode == KvMode::Spill) {
      const std::unordered_set<uint64_t> owed(active.owedCopies.begin(), active.owedCopies.end());
      for (uint32_t index = 0; index < active.cachedBlocks.size(); ++index) {
        const uint64_t block = active.cachedBlocks[index];
        check(kv_.page(block) != active.pages[index] || kv_.kvCopied(block) || owed.contains(block),
              "a Spill request owes the copy of each block on its pages without one");
      }
    }
    committed += active.committedPages;
    if (spill_) {
      uint32_t heldCopies = 0;
      for (uint32_t index = 0; index < active.cachedBlocks.size(); ++index)
        heldCopies += holdsCopy(active, index);
      check(heldCopies == active.heldCopies, "a request counts the blocks on its pages with a copy");
    }
  }
  if (spill_)
    check(committed * spillSlotBytes() == diskBudget_->committedBytes(),
          "the commitments are the requests'");
  for (const Write &write : writes_)
    check(kv_.transfer(write.block) == KvCache::Transfer::Draining, "a page being written is Draining");
  for (const auto &[block, _] : restores_)
    check(kv_.transfer(block) == KvCache::Transfer::Filling, "a page being restored is Filling");
}

TokenAdmission Cache::restoreRequest(uint64_t requestId, const CacheLookup &lookup,
                                     std::array<uint32_t, kv::kPageForms> held, uint64_t workEnd) {
  Request &active = request(requestId);
  if (!active.pages.empty() || !active.cachedBlocks.empty()) {
    throw std::logic_error("restore target already owns KV pages");
  }
  if (!lookup.state)
    return {};
  KvCache::Chain chain = kv_.chain(lookup.state->kvBlock());
  const bool spills = active.mode == KvMode::Spill;
  const uint32_t densePages = spill_ ? spill_->densePages : 0;
  // Past the dense history a block returns as its index, a spilled one whole only if nobody else reads its page.
  const auto restoredForm = [&](uint32_t position) {
    return spills && position >= densePages ? kv::PageForm::Index : kv::PageForm::Full;
  };
  // The lane's window reads only the units of the resumed state's tail.
  const auto restoredBlocks = static_cast<uint32_t>(chain.blocks.size());
  const uint32_t windowFrom = window_ ? restoredBlocks - std::min(restoredBlocks, window_->windowPages) : 0;
  // Nothing may free a unit counted here until the request holds it.
  std::array<uint32_t, kv::kPageForms> restored{};
  std::array<std::vector<uint32_t>, kv::kPageForms> taken;
  std::vector<uint32_t> unspilled;
  bool readsWindow = false;
  for (uint32_t position = 0; position < chain.blocks.size(); ++position) {
    const uint32_t page = chain.pages[position];
    const uint64_t block = chain.blocks[position];
    const auto window = position >= windowFrom && !kv_.holdsUnit(block) ? kv_.unitPages() : 0;
    restored[static_cast<size_t>(restoredForm(position))] += (page == KvCache::noPage ? 1u : 0u) + window;
    readsWindow |= window != 0;
    if (page != KvCache::noPage && !spills && pool_.form(page) == kv::PageForm::Index && !kv_.held(block) &&
        kv_.transfer(block) == KvCache::Transfer::None)
      unspilled.push_back(page);
  }
  if (std::ranges::any_of(restored, [](uint32_t pages) { return pages != 0; }) && !tier_)
    throw std::logic_error("disk-only KV block without a disk tier");
  // Room for the lane's first work too: refusing it would drop the restored window units.
  const auto withWork = [&](uint32_t pages) {
    if (!readsWindow || !workEnd)
      return pages;
    const uint64_t blocks = (workEnd - 1) / KvCache::pageTokens + 1;
    if (blocks <= restoredBlocks)
      return pages;
    constexpr uint32_t limit = std::numeric_limits<uint32_t>::max();
    const uint64_t extra = blocks - restoredBlocks;
    return extra > (limit - pages) / kv_.blockPages()
               ? limit : pages + static_cast<uint32_t>(extra) * kv_.blockPages();
  };
  auto &full = held[static_cast<size_t>(kv::PageForm::Full)];
  full = withWork(full);
  // All or nothing. The refusal names the pages the retry needs, so that making room for it does not release them.
  const auto refused = [&](TokenAdmission admission) {
    for (const std::vector<uint32_t> &pages : taken)
      for (uint32_t page : pages)
        pool_.releasePage(page, false);
    for (size_t each = 0; each < restored.size(); ++each) {
      const uint64_t takes = restored[each] + (each == static_cast<size_t>(kv::PageForm::Full) ? unspilled.size() : 0);
      if (takes)
        admission.keptPages[each] = static_cast<uint32_t>(
            std::min<uint64_t>(takes + held[each], std::numeric_limits<uint32_t>::max()));
    }
    return admission;
  };
  for (const kv::PageForm form : kv::kAllPageForms) {
    const auto each = static_cast<size_t>(form);
    if (!restored[each])
      continue;
    if (TokenAdmission admission = admitPages(restored[each], taken[each], form, held[each]);
        !admission.granted()) {
      if (form == kv::PageForm::Full)
        admission.additionalPages = withWork(admission.additionalPages);
      return refused(admission);
    }
  }
  if (!unspilled.empty()) {
    const KvPageMoveResult moved =
        pool_.movePages(unspilled, kv::PageForm::Full, held[static_cast<size_t>(kv::PageForm::Full)]);
    if (!moved.granted())
      return refused({TokenAdmissionFailure::Denied, static_cast<uint32_t>(unspilled.size()),
                      pool_.freePageCount(), moved.failure});
    followMoves(moved.moves);
    spilled_.unspills += unspilled.size();
  }
  kv_.refreshCopies(chain.blocks);
  // Keep the state copies in the same order of use as the KV copies.
  for (const uint64_t block : chain.blocks)
    states_.refreshCopy(block);
  kv_.retainActive(chain.blocks.back());
  active.windowFrom = windowFrom;
  std::array<size_t, kv::kPageForms> next{};
  for (uint32_t position = 0; position < chain.blocks.size(); ++position) {
    const uint64_t block = chain.blocks[position];
    uint32_t &page = chain.pages[position];
    const auto form = static_cast<size_t>(restoredForm(position));
    if (page == KvCache::noPage) {
      // Root first, so every restored block finds its parent resident. The
      // admission's reference is the request's.
      page = taken[form][next[form]++];
      const size_t unit = position >= windowFrom ? kv_.unitPages() : 0;
      kv_.adoptPage(block, page, std::span(taken[form]).subspan(next[form], unit));
      next[form] += unit;
      startRestore(block);
    } else {
      // A spilled block moved back to a Full page is restored whole.
      const bool moved = kv_.page(block) != page;
      page = kv_.page(block);
      kv_.holdPage(page);
      if (position >= active.windowFrom)
        for (const uint32_t each : kv_.window(block))
          pool_.retainPage(each, false);
      if (moved)
        startRestore(block);
    }
    const bool reads = position >= active.windowFrom;
    // The unit is only on the SSD: read it into the lane's own pages.
    std::vector<uint32_t> window(kv_.window(block).begin(), kv_.window(block).end());
    if (reads && kv_.unitPages() && window.empty()) {
      window.assign(taken[form].begin() + static_cast<std::ptrdiff_t>(next[form]),
                    taken[form].begin() + static_cast<std::ptrdiff_t>(next[form] + kv_.unitPages()));
      next[form] += kv_.unitPages();
      startUnitRead(block, window, requestId);
      ++active.pendingRestores;
    }
    for (uint32_t table = 0; table < active.windows.size(); ++table)
      active.windows[table].push_back(reads ? window[table] : KvCache::noPage);
    active.indexPages += pool_.form(page) == kv::PageForm::Index;
    if (auto restore = restores_.find(block); restore != restores_.end()) {
      restore->second.waiters.push_back(requestId);
      ++active.pendingRestores;
    }
  }
  active.pages = std::move(chain.pages);
  active.cachedBlocks = std::move(chain.blocks);
  kv_.historyChanged(active.cachedBlocks.back());
  if (spill_)
    for (uint32_t index = 0; index < active.cachedBlocks.size(); ++index)
      active.heldCopies += holdsCopy(active, index);
  pagesChanged(active, 0);
  // Return the commitment for copies a reclaim wrote since the request committed.
  if (spills) {
    const auto copied = static_cast<uint32_t>(
        std::ranges::count_if(active.cachedBlocks, [&](uint64_t block) { return kv_.kvCopied(block); }));
    if (copied > active.committedCopies)
      returnCommitment(active, copied - active.committedCopies);
    oweCopies(active, active.cachedBlocks);
  }
  if (tier_)
    tier_->submitRestores();
  return {};
}

KvRestoreStatus Cache::kvRestoreStatus(uint64_t requestId) const {
  const Request &active = request(requestId);
  if (active.restoreFailed)
    return KvRestoreStatus::Failed;
  return active.pendingRestores ? KvRestoreStatus::Pending : KvRestoreStatus::None;
}

void Cache::startUnitRead(uint64_t block, std::span<const uint32_t> pages, uint64_t requestId) {
  if (!kv_.windowCopied(block))
    throw std::logic_error("a tail block holds its window K/V neither in memory nor on the SSD");
  UnitRead read{block, {kv_.page(block)}, nullptr, {requestId}};
  read.pages.insert(read.pages.end(), pages.begin(), pages.end());
  // Keep the window pages until the transfer lands, even after cancellation.
  for (const uint32_t page : pages)
    pool_.retainPage(page, false);
  if (tier_->canRestore())
    read.transfer = tier_->restore(kv_.slot(block), kv::componentBit(kv::Component::Window), read.pages,
                                   completionNotifier_);
  unitReads_.push_back(std::move(read));
}

void Cache::startRestore(uint64_t block) {
  kv_.setTransfer(block, KvCache::Transfer::Filling);
  Restore &restore = restores_[block];
  restore.started = AwakeClock::now();
  if (tier_->canRestore())
    restore.transfer =
        tier_->restore(kv_.slot(block), kv_.heldParts(block) & parts_, kv_.pages(block), completionNotifier_);
}

void Cache::promoteState(const CacheLookup &lookup,
                         const std::function<std::shared_ptr<const CompositeState>()> &copy,
                         std::optional<uint64_t> lane) {
  if (!lookup.state) return;
  const auto block = lookup.state->kvBlock();
  const auto *source = lookup.state->state().get();
  if (!states_.promotable(block, source)) return;
  // copy() may reclaim states and their units, so ask for the units again after it.
  auto state = tailUnits(block, lane) ? copy() : nullptr;
  const std::optional<KvCache::TailUnits> units =
      state && states_.promotable(block, source) ? tailUnits(block, lane) : std::nullopt;
  if (!units) {
    states_.promotionSkipped();
    return;
  }
  const KvCache::DeferredReleases scope{kv_};
  states_.promote(block, source, std::move(state), *units);
}

Cache::LeafReclaim Cache::demoteKv(const Walk &walk, uint64_t block, bool unit) {
  if (!takesCacheWrites() || (unit && (walk.timing == ReclaimTiming::Immediate || !walk.writes)))
    return LeafReclaim::Impossible;
  // Wait only for a transfer that returns something to the walk; otherwise the leaf goes without a copy.
  const auto room = [&] { return transfersInFlight(walk) ? LeafReclaim::Pending : LeafReclaim::Impossible; };
  // Do not discard a disk copy for a transfer that cannot start yet.
  if (!tier_->canDemote(model::WriteClass::Reclaim)) {
    ++kvTier_.demotionsRefused;
    return room();
  }
  const auto [parts, into] = copyParts(block);
  const kv::Components held = kv_.heldParts(block);
  const KvCache::PassOver ownCopy{kv_, block};
  // A unit only history needs is written at the worth of history.
  Worth worth{.lastUse = kv_.lastUsed(block)};
  if (unit && std::ranges::all_of(kv_.tailOwners(block), [&](uint64_t id) { return writeWorth(id).rank == 1; }))
    worth.rank = 1;
  std::shared_ptr<model::KvDiskSlot> slot =
      acquireDiskSlot(parts, model::DiskBudget::Draw::Cache, kvNeededByStateInUse(block), false, into, worth);
  // Making room may have taken the states the write was for, and the block's unit with them.
  const bool unitGone = kv_.heldParts(block) != held;
  const bool needed = unit ? kv_.copyPins(block) && !kv_.windowPins(block) : kvNeededByState(block);
  if (!needed || unitGone) {
    giveSlotBack(slot, parts, into != nullptr);
    return unitGone && (unit || needed) ? LeafReclaim::Started : LeafReclaim::Impossible;
  }
  if (!slot && quotaRefused_) {
    ++kvTier_.demotionsRefused;
    return LeafReclaim::Impossible;
  }
  if (!slot)
    return room();
  if (!startKvWrite(block, std::move(slot), parts, into != nullptr, model::WriteClass::Reclaim, unit)) {
    ++kvTier_.demotionsRefused;
    return room();
  }
  return LeafReclaim::Started;
}

void Cache::giveSlotBack(const std::shared_ptr<model::KvDiskSlot> &slot, kv::Components parts, bool into) {
  // A new copy's slot goes back as its last holder lets it go.
  if (slot && into)
    tier_->giveUp(slot, parts);
}

bool Cache::startKvWrite(uint64_t block, std::shared_ptr<model::KvDiskSlot> slot, kv::Components parts, bool into,
                         model::WriteClass write, bool unit) {
  ++diskCalls_;
  auto transfer = tier_->demote(kv_.pages(block), slot, parts, write, completionNotifier_);
  if (!transfer) {
    giveSlotBack(slot, parts, into);
    return false;
  }
  labelKv(block, slot, parts);
  kv_.setSlot(block, std::move(slot));
  kv_.setTransfer(block, KvCache::Transfer::Draining);
  writes_.push_back({block, write, std::move(transfer), parts, AwakeClock::now(), unit});
  ++writeCounts_[static_cast<size_t>(write)];
  return true;
}

Cache::CopyParts Cache::copyParts(uint64_t block, kv::Components want) const {
  const kv::Components held = kv_.heldParts(block) & parts_ & want;
  const std::shared_ptr<model::KvDiskSlot> slot = kv_.slot(block);
  // Parts can only join the block's own copy; beside another one, write them all anew.
  if (slot && kv_.ownCopy(block))
    return {static_cast<kv::Components>(held & ~slot->parts()), slot};
  return {held, nullptr};
}

void Cache::labelKv(uint64_t block, const std::shared_ptr<model::KvDiskSlot> &slot, kv::Components parts) {
  if (!persistent_)
    return;
  // All parts of a copy carry one serial, also a part added later.
  if (parts & kv::componentBit(kv::Component::Base))
    kv_.setCopySerial(block, ++copySerial_);
  const KvCache::Key key = kv_.key(block);
  KvSlotLabel label{{block, key.parent, kv_.lastUsed(block), key.identity.lo, key.identity.hi, {}},
                    kv_.copySerial(block)};
  std::copy(key.tokens.begin(), key.tokens.end(), label.block.tokens.begin());
  tier_->label(slot, parts, encodeKvSlotLabel(label, parts_ != kv::componentBit(kv::Component::Base)));
}

std::shared_ptr<model::KvDiskSlot> Cache::acquireDiskSlot(kv::Components parts, model::DiskBudget::Draw draw, bool inUse,
                                                   bool ahead, const std::shared_ptr<model::KvDiskSlot> &into, Worth worth) {
  quotaRefused_ = false;
  // Making room is no use while the limit cannot hold the slot.
  if (diskBudget_ &&
      (draw == model::DiskBudget::Draw::Commitment ? diskBudget_->activeLimitBytes()
                                                   : diskBudget_->limitBytes()) < tier_->slotBytes(parts))
    return {};
  // A request's KV comes before any cached copy, so it may even take the chain of a state in RAM.
  const bool committed = draw == model::DiskBudget::Draw::Commitment;
  for (;;) {
    if (auto slot = tier_->acquireSlot(parts, draw, into)) {
      quotaFullAhead_ = quotaFullAhead_ && !ahead;
      return slot;
    }
    if (!freeDiskSpace(inUse, committed, ahead, committed ? Worth{} : worth) &&
        !(committed && evictStateOnDiskLeaf()))
      return {};
  }
}

bool Cache::evictStateOnDiskLeaf() {
  for (auto leaf = kv_.diskCandidate(false); leaf; leaf = kv_.diskCandidate(false, leaf->id)) {
    if (states_.stateResident(leaf->id) && !kvNeededByStateInUse(leaf->id)) {
      static_cast<void>(releaseState(leaf->id, true, false));
      return true;
    }
  }
  return false;
}

bool Cache::freeDiskSpace(bool inUse, bool active, bool ahead, Worth worth) {
  ++diskCalls_;
  const auto [next, refused] = nextDiskReplacement(inUse, active, ahead, worth);
  quotaRefused_ = refused;
  // Warn once each time the quota turns out full for copies written ahead.
  if (!next && ahead && !std::exchange(quotaFullAhead_, true))
    logLine("Persistent cache: the SSD cache is full, and no conversation it alone holds has been unused for ",
            RecencyTimeline::kIdleMilliseconds / 3'600'000.0,
            " hours; new restore points of the conversations in memory are not written until it has room, and a crash "
            "loses what lies past each one's last point on the SSD (a larger --max-cache-disk gives room).");
  if (!next)
    return false;
  const uint64_t id = next->at.id;
  ++kvTier_.quotaGivenUp[static_cast<size_t>(next->kind)];
  switch (next->kind) {
  case DiskVictim::WindowPart:
    if (kv_.slot(id)->parts() == kv::componentBit(kv::Component::Window)) {
      kv_.setSlot(id, nullptr);
    } else {
      tier_->giveUp(kv_.slot(id), kv::componentBit(kv::Component::Window));
      kv_.partGivenUp(id);
    }
    break;
  case DiskVictim::KvCopy:
    // A copy beside a full page is redundant; a spilled or disk-only leaf's copy is its only K/V.
    if (const uint32_t page = kv_.page(id); page != KvCache::noPage && pool_.form(page) != kv::PageForm::Index) {
      // A persistent tier takes back no point below a missing copy, so history above it may count again.
      const bool underState = copyUnderState(id);
      quotaGaveUpState_ = quotaGaveUpState_ || underState;
      if (underState)
        brokenCopies_.push_back(id);
      kv_.setSlot(id, nullptr);
      if (copiesGivenUp_.insert(id).second && copiesGivenUp_.size() > 2 * uint64_t{pool_.pageCount()})
        std::erase_if(copiesGivenUp_, [&](uint64_t block) { return !kv_.contains(block); });
    } else
      kv_.erase(id);
    break;
  case DiskVictim::StateCopy:
  case DiskVictim::StateOnly:
  case DiskVictim::StateInUse:
    quotaGaveUpState_ = true;
    if (states_.stateResident(id))
      states_.dropDisk(id);
    else
      static_cast<void>(releaseState(id, true, false));
    break;
  }
  return true;
}

template <typename Next> std::optional<CacheEvictionCandidate> Cache::unread(const Next &next) const {
  std::optional<CacheEvictionCandidate> copy = next(0);
  while (copy && std::ranges::any_of(unitReads_, [&](const UnitRead &read) { return read.block == copy->id; }))
    copy = next(copy->id);
  return copy;
}

Cache::DiskChoice Cache::nextDiskReplacement(bool inUse, bool active, bool ahead, Worth worth) const {
  const auto pick = [](DiskVictim kind, const std::optional<CacheEvictionCandidate> &at) {
    return at ? std::optional<DiskReplacement>(DiskReplacement{kind, *at}) : std::nullopt;
  };
  // Rank 0: copies nothing needs.
  if (const std::optional<CacheEvictionCandidate> part = unneededWindow())
    return {pick(DiskVictim::WindowPart, part)};
  if (const auto unneeded = unneededCopy())
    return {pick(DiskVictim::KvCopy, unneeded)};
  // History (rank 1) and points (rank 2) whose only copy is on the SSD, sparing what a request restores from.
  std::optional<CacheEvictionCandidate> history, point;
  for (auto each = states_.diskCandidate(false); each && !history; each = states_.diskCandidate(false, each)) {
    ++searchVisits_;
    if (!active && certainReuse(each->id))
      continue;
    if (diskHistory(each->id))
      history = each;
    else if (!point)
      point = each;
  }
  // Rank 1, oldest first. A copy ahead takes no other copy, and a write of rank 1 only what was used before it.
  const bool forHistory = worth.rank < 2;
  std::optional<DiskReplacement> next;
  const auto consider = [&](DiskVictim kind, const std::optional<CacheEvictionCandidate> &at) {
    if (at && (!forHistory || at->lastUsed < worth.lastUse) && (!next || at->lastUsed < next->at.lastUsed))
      next = DiskReplacement{kind, *at};
  };
  consider(DiskVictim::StateOnly, history);
  if (!ahead) {
    consider(DiskVictim::StateCopy, states_.diskCandidate(true));
    consider(DiskVictim::KvCopy, unread([&](uint64_t after) { return kv_.diskCandidate(true, after); }));
  }
  // A copy ahead may take one thing of rank 2: a point idle since idleSince_.
  const bool idle = point && point->lastUsed <= idleSince_ && point->lastUsed < worth.lastUse;
  if (ahead && !next && idle)
    return {pick(DiskVictim::StateOnly, point)};
  if (next || ahead)
    return {next};
  if (forHistory)
    return {.refused = true};
  // Rank 2: the point used longest ago, only for a write of one used later.
  if (point)
    return point->lastUsed < worth.lastUse ? DiskChoice{pick(DiskVictim::StateOnly, point)}
                                           : DiskChoice{.refused = true};
  // Rank 3, only for a copy in use.
  return {pick(DiskVictim::StateInUse, inUse ? states_.inUseDiskCandidate() : std::nullopt)};
}

bool Cache::diskHistory(uint64_t block) const {
  return superseded(block) && anyOnStatePath(block, [&](uint64_t at) { return states_.onDisk(at); });
}

std::optional<CacheEvictionCandidate> Cache::unneededCopy() const {
  return unread([&](uint64_t after) { return kv_.unneededCopy(after); });
}

std::optional<CacheEvictionCandidate> Cache::unneededWindow() const {
  return unread([&](uint64_t after) { return kv_.unneededWindowCandidate(after); });
}

uint32_t Cache::fitDiskLimit() {
  if (!diskBudget_)
    return 0;
  // Active KV first: revoke commitments, the newest Spill request's first. The request runs on with what it has.
  while (diskBudget_->committedBytes() &&
         heldSlotBytes() + diskBudget_->committedBytes() > diskBudget_->activeLimitBytes()) {
    Request *newest = nullptr;
    for (auto &[_, active] : requests_)
      if (active.committedPages && (!newest || active.spillOrder > newest->spillOrder))
        newest = &active;
    if (!newest)
      throw std::logic_error("quota is committed to no request");
    returnCommitment(*newest, newest->committedPages);
    ++spilled_.revokedCommitments;
  }
  // Then cached copies, within what active KV leaves of the limit.
  const auto cachedPastLimit = [&] {
    const uint64_t held = heldSlotBytes(), used = diskBudget_->usedBytes();
    const uint64_t active = held + diskBudget_->committedBytes(), limit = diskBudget_->limitBytes();
    return used - std::min(used, held) > (limit > active ? limit - active : 0);
  };
  uint32_t dropped = 0;
  while (cachedPastLimit() && freeDiskSpace(false, false))
    ++dropped;
  return dropped;
}

void Cache::keepDiskLimit() {
  if (diskMeasure_)
    diskMeasure_();
  static_cast<void>(fitDiskLimit());
}

bool Cache::pollTransfers() {
  bool progressed = states_.pollOffload();
  if (tier_ && pollTierTransfers())
    progressed = true;
  if (window_ && !windowsAhead_.empty())
    writeWindowsAhead();
  if (tier_ && progressed)
    dropPoisoned();
  // Only after the writes that landed or failed are collected, so that no failed one counts as held.
  if (diskMeasure_ && diskFullReportWaits_())
    keepDiskLimit();
  return progressed;
}

void Cache::endRead(uint64_t block, std::span<const uint64_t> waiters, bool restored) {
  for (const uint64_t requestId : waiters) {
    const auto waiter = requests_.find(requestId);
    if (waiter == requests_.end())
      continue;
    --waiter->second.pendingRestores;
    if (!restored)
      waiter->second.restoreFailed = true;
  }
  // The poisoned block leaves with its last user, and what lies below it with it.
  if (!restored && kv_.matchable(block)) {
    states_.invalidate(block);
    kv_.poison(block);
    poisoned_.push_back(block);
  }
}

bool Cache::pollTierTransfers() {
  bool progressed = false;
  tier_->poll();
  // Start in block order and stop at the first refusal, so that started restores stay a prefix of each chain.
  bool refused = false;
  for (auto entry = restores_.begin(); entry != restores_.end();) {
    auto &[block, restore] = *entry;
    // Another lane's failed read poisoned the block before this one started, and may have taken its copy.
    const bool lost = !restore.transfer && !kv_.matchable(block);
    if (!restore.transfer && !refused && !lost) {
      if (tier_->canRestore())
        restore.transfer =
            tier_->restore(kv_.slot(block), kv_.heldParts(block) & parts_, kv_.pages(block), completionNotifier_);
      refused = !restore.transfer;
    }
    if (!lost && (!restore.transfer || !restore.transfer->ready())) {
      ++entry;
      continue;
    }
    const bool restored = !lost && restore.transfer->finish();
    kv_.setTransfer(block, KvCache::Transfer::None);
    if (restored) {
      ++kvTier_.restores;
      ++(pool_.form(kv_.page(block)) == kv::PageForm::Index ? spilled_.indexRestores
                                                             : spilled_.wholeRestores);
      restoreLatency_.add(static_cast<uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(AwakeClock::now() - restore.started)
              .count()));
    } else if (!lost) {
      ++kvTier_.restoreFailures;
    }
    endRead(block, restore.waiters, restored);
    entry = restores_.erase(entry);
    progressed = true;
  }
  // The same for the reads of window parts.
  for (auto read = unitReads_.begin(); read != unitReads_.end();) {
    const bool lost = !read->transfer && !kv_.matchable(read->block);
    if (!read->transfer && !refused && !lost) {
      if (tier_->canRestore())
        read->transfer = tier_->restore(kv_.slot(read->block), kv::componentBit(kv::Component::Window), read->pages,
                                        completionNotifier_);
      refused = !read->transfer;
    }
    if (!lost && (!read->transfer || !read->transfer->ready())) {
      ++read;
      continue;
    }
    const bool restored = !lost && read->transfer->finish();
    if (!lost)
      ++(restored ? kvTier_.restores : kvTier_.restoreFailures);
    for (const uint32_t page : std::span(read->pages).subspan(1))
      pool_.releasePage(page, false);
    endRead(read->block, read->waiters, restored);
    read = unitReads_.erase(read);
    progressed = true;
  }
  tier_->submitRestores();
  // It lands after its children's demotions, so that its page frees too. Built only when such a write is ready.
  const std::unordered_set<uint64_t> freeing =
      std::ranges::any_of(writes_, [](const Write &each) {
        return each.write == model::WriteClass::Reclaim && !each.unit && each.transfer->ready();
      })
          ? freeingDemotions()
          : std::unordered_set<uint64_t>{};
  for (auto entry = writes_.begin(); entry != writes_.end();) {
    if (!entry->transfer->ready() || (freeing.contains(entry->block) && !kv_.residentLeaf(entry->block))) {
      ++entry;
      continue;
    }
    const uint64_t block = entry->block;
    const model::WriteClass write = entry->write;
    const bool unit = entry->unit;
    const kv::Components parts = entry->parts;
    const bool written = entry->transfer->finish();
    --writeCounts_[static_cast<size_t>(write)];
    entry = writes_.erase(entry);
    // Before the transfer ends, so that a unit waiting for its window part stays. Parts landed earlier stay.
    if (const std::shared_ptr<model::KvDiskSlot> slot = kv_.slot(block); !written && slot) {
      if ((parts & kv::componentBit(kv::Component::Base)) && copyUnderState(block))
        brokenCopies_.push_back(block);
      if (slot->parts() & ~parts) {
        tier_->giveUp(slot, parts);
        kv_.partGivenUp(block);
      } else {
        kv_.setSlot(block, nullptr);
      }
    }
    kv_.setTransfer(block, KvCache::Transfer::None);
    progressed = true;
    if (const std::shared_ptr<model::KvDiskSlot> slot = kv_.slot(block); written && slot && write != model::WriteClass::Spill) {
      uint64_t bytes = 0;
      for (const kv::Component part : kv::kAllComponents)
        bytes += parts & kv::componentBit(part) ? slot->bytes(part) : 0;
      (write == model::WriteClass::Reclaim ? kvTier_.demotedBytes : kvTier_.copiedBytes) += bytes;
      kvTier_.windowPartBytes += parts & kv::componentBit(kv::Component::Window) ? slot->bytes(kv::Component::Window) : 0;
      if (copiesGivenUp_.erase(block)) {
        ++kvTier_.rewrites;
        kvTier_.rewrittenBytes += bytes;
      }
    }
    // Every Spill request that took the failed copy as landed owes it again, first, and commits a slot for it.
    if (!written) {
      const uint32_t index = kv_.chainLength(block) - 1;
      for (auto &[_, holder] : requests_) {
        if (holder.mode != KvMode::Spill || index >= holder.cachedBlocks.size() ||
            holder.cachedBlocks[index] != block || holder.pages[index] != kv_.page(block) ||
            std::ranges::find(holder.owedCopies, block) != holder.owedCopies.end())
          continue;
        recommit(holder);
        holder.owedCopies.push_front(block);
      }
    }
    switch (write) {
    case model::WriteClass::Reclaim:
      ++(written ? kvTier_.demotions : kvTier_.demotionFailures);
      // A page a request or a state in RAM still uses stays; its copy makes the next reclaim free.
      if (written && !unit && kv_.residentLeaf(block) && !states_.stateResident(block))
        kv_.dropPage(block);
      break;
    case model::WriteClass::Persist:
      ++(written ? kvTier_.copies : kvTier_.copyFailures);
      break;
    case model::WriteClass::Spill:
      if (written) {
        ++spilled_.writeThroughPages;
        spilled_.writeThroughBytes += spillSlotBytes();
        break;
      }
      ++spilled_.writeThroughFailures;
      // A full volume pauses write-through; a file that stopped taking writes ends it for good.
      writeThroughPaused_ = kvTierWritable();
      break;
    }
  }
  return progressed;
}

PersistStatus Cache::persist(uint64_t block) {
  // Copies land over many calls, so each call goes on from the first block not landed yet.
  const auto settled = [this](PersistStatus status) {
    if (status != PersistStatus::Started && status != PersistStatus::Busy && persisting_.block) {
      kv_.historyChanged(persisting_.block);
      persisting_ = {};
    }
    return status;
  };
  if (persistent_ ? !ordinaryPoint(block) : !newestPoint(block))
    return settled(PersistStatus::Unneeded);
  if (!kvTierWritable())
    return settled(PersistStatus::Refused);
  // The state's own write may have spent the budget.
  if (!takesCacheWrites() && !states_.onDisk(block))
    return settled(PersistStatus::Busy);
  if (persisting_.block != block) {
    if (persisting_.block && kv_.contains(persisting_.block))
      kv_.historyChanged(persisting_.block);
    kv_.historyChanged(block);
    persisting_ = {block, kv_.chain(block).blocks, 0, 0};
    for (size_t index = 0; index < persisting_.blocks.size(); ++index)
      persisting_.bytes += copyBytes(persisting_.blocks[index], pointParts(index, persisting_.blocks.size()));
  }
  // Waiting for room would hold back the points after this one.
  if (!pointFits(persisting_))
    return settled(PersistStatus::Refused);
  // Restores, demotions and write-through are needed now and go first.
  const bool yields =
      !restores_.empty() || !unitReads_.empty() || writes(model::WriteClass::Reclaim) || writes(model::WriteClass::Spill);
  if (yields && !states_.onDisk(block))
    return settled(PersistStatus::Busy);
  // The state goes last, so that a point refused for room leaves no useless state copy behind.
  bool inFlight = false;
  const std::vector<uint64_t> &blocks = persisting_.blocks;
  // A temporary tier may give up a copy below the frontier meanwhile, so a
  // call that finds nothing in flight walks the whole chain once more.
  for (size_t from = persisting_.landed;; from = 0) {
    for (size_t index = from; index < blocks.size(); ++index) {
      const uint64_t id = blocks[index];
      const kv::Components want = pointParts(index, blocks.size()), needed = kv_.heldParts(id) & parts_ & want;
      if (kv_.slot(id) && (kv_.slot(id)->parts() & needed) == needed) {
        if (kv_.transfer(id) != KvCache::Transfer::None)
          inFlight = true;
        else if (index == persisting_.landed)
          ++persisting_.landed;
        continue;
      }
      persisting_.landed = std::min(persisting_.landed, index);
      // A block whose restore failed holds nothing to write.
      if (!kv_.matchable(id))
        return settled(PersistStatus::Unneeded);
      if (yields || !tier_->canDemote(model::WriteClass::Persist) || !takesCacheWrites())
        return settled(inFlight ? PersistStatus::Started : PersistStatus::Busy);
      if (kv_.transfer(id) != KvCache::Transfer::None) {
        inFlight = true;
        continue;
      }
      const auto [parts, into] = copyParts(id, want);
      // The state's age: a cancelled lookup leaves the block younger, and the point would take its own state's room.
      std::shared_ptr<model::KvDiskSlot> slot =
          persistent_ ? acquireDiskSlot(parts, model::DiskBudget::Draw::Cache, false, true, into,
                                        {.lastUse = states_.lastUsed(block)})
                      : tier_->acquireSlot(parts, model::DiskBudget::Draw::Cache, into);
      if (!slot)
        return settled(PersistStatus::Refused);
      // Making room may have taken the point itself, and with it the window unit the write would read.
      if (!states_.contains(block)) {
        giveSlotBack(slot, parts, into != nullptr);
        return settled(PersistStatus::Unneeded);
      }
      if (!startKvWrite(id, std::move(slot), parts, into != nullptr, model::WriteClass::Persist))
        return settled(inFlight ? PersistStatus::Started : PersistStatus::Busy);
      // Mark the copy as used now, or a demotion could take the first copies of the point being written.
      kv_.refreshCopies({&id, 1});
      inFlight = true;
    }
    if (inFlight || !from)
      break;
  }
  // Submitting the last KV page can spend the budget shared with the state.
  if (inFlight && !takesCacheWrites())
    return settled(PersistStatus::Started);
  const PersistStatus state = states_.persist(block, persistent_);
  return settled(inFlight && state == PersistStatus::Durable ? PersistStatus::Started : state);
}

uint64_t Cache::deepestTakenBack(std::span<const uint64_t> blocks) const {
  uint64_t deepest = 0;
  bool whole = true;
  for (size_t index = 0; index + 1 < blocks.size(); ++index) {
    const uint64_t id = blocks[index];
    ++searchVisits_;
    whole = whole && kv_.slot(id) != nullptr;
    // Beyond the first missing copy only the point persist() is writing can count.
    if (!whole && !persisting_.block)
      break;
    if ((whole && states_.onDisk(id)) || id == persisting_.block)
      deepest = id;
  }
  return deepest;
}

bool Cache::copyLanded(uint64_t block, bool state) const {
  const std::shared_ptr<model::KvDiskSlot> slot = kv_.slot(block);
  return state ? states_.onDisk(block) && !states_.writing(block)
               : slot && slot->presence(kv::Component::Base) == model::KvDiskSlot::Presence::Landed &&
                     kv_.transfer(block) == KvCache::Transfer::None;
}

bool Cache::pointLanded(uint64_t block) const {
  return copyLanded(block, true) && tailLanded(block) && chainLanded(block);
}

bool Cache::chainLanded(uint64_t block) const {
  if (!supersededMemo_) {
    for (uint64_t id = block; id; id = kv_.key(id).parent, ++searchVisits_)
      if (!copyLanded(id, false))
        return false;
    return true;
  }
  std::unordered_map<uint64_t, bool> &known = supersededMemo_->chainLanded;
  std::vector<uint64_t> path;
  bool landed = true;
  for (uint64_t id = block; id; id = kv_.key(id).parent, ++searchVisits_) {
    if (const auto found = known.find(id); found != known.end()) {
      landed = found->second;
      break;
    }
    path.push_back(id);
  }
  for (auto id = path.rbegin(); id != path.rend(); ++id)
    known[*id] = landed = landed && copyLanded(*id, false);
  return landed;
}

bool Cache::tailLanded(uint64_t block) const {
  if (!kv_.unitPages())
    return true;
  uint64_t id = block;
  for (uint32_t index = 0; id && index < window_->windowPages; ++index, id = kv_.key(id).parent, ++searchVisits_) {
    const std::shared_ptr<model::KvDiskSlot> slot = kv_.slot(id);
    if (!slot || slot->presence(kv::Component::Window) != model::KvDiskSlot::Presence::Landed)
      return false;
  }
  return true;
}

bool Cache::newestPoint(uint64_t block) const {
  return ordinaryPoint(block) && !superseded(block);
}

void Cache::followGone(SupersededMemo &memo, const std::unordered_set<uint64_t> &gone) const {
  if (memo.newlyGone.empty())
    return;
  const auto takeBack = [&](uint64_t id) {
    if (!states_.contains(id))
      return;
    memo.passed.insert(id);
    memo.answers.erase(id);
  };
  for (const uint64_t each : memo.newlyGone) {
    ++searchVisits_;
    if (!kv_.contains(each))
      continue;
    takeBack(each);
    SupersededMemo::Walked walk;
    // Go on to the second state that stops searches: the first one's answer reads the states below it.
    uint32_t stops = 0;
    for (uint64_t above = kv_.key(each).parent; above; ++searchVisits_) {
      // Reuse the walk of a state evicted earlier. Even states already gone lose their answers.
      if (const auto before = memo.walked.find(above); before != memo.walked.end()) {
        takeBack(above);
        walk.passed.push_back(above);
        for (const uint64_t state : before->second.passed) {
          takeBack(state);
          walk.passed.push_back(state);
        }
        // A stop skipped by this saved path may itself be gone now.
        above = before->second.stop;
        continue;
      }
      takeBack(above);
      if (states_.contains(above))
        walk.passed.push_back(above);
      if (stopsSearch(above, gone) && ++stops >= 2) {
        walk.stop = above;
        break;
      }
      above = kv_.key(above).parent;
    }
    memo.walked.emplace(each, std::move(walk));
  }
  memo.newlyGone.clear();
}

bool Cache::superseded(uint64_t block, const std::unordered_set<uint64_t> &gone) const {
  if (unrenderedReply(block, gone)) {
    // Sibling replies can change this answer outside a walk, so keep it only for this snapshot.
    if (!supersededMemo_ || !gone.empty())
      return supersededNow(block, gone);
    const auto [at, added] = supersededMemo_->answers.try_emplace(block);
    if (added)
      at->second = supersededNow(block, gone);
    return at->second;
  }
  if (gone.empty())
    return keptHistory(block);
  SupersededMemo *const memo = supersededMemo_;
  if (!memo || memo->gone != &gone)
    return supersededNow(block, gone);
  // Only the states followGone() passed can have a different answer.
  followGone(*memo, gone);
  bool answer = false;
  if (!memo->passed.contains(block))
    answer = keptHistory(block);
  else if (const auto found = memo->answers.find(block); found != memo->answers.end())
    answer = found->second;
  else
    answer = memo->answers[block] = supersededNow(block, gone);
  if (checkAnswers_ && answer != supersededNow(block, gone))
    throw std::logic_error("cache invariant broken: a count's answer of history at block " + std::to_string(block) +
                           " is not the one a search finds against its evictions");
  return answer;
}

bool Cache::unrenderedReply(uint64_t block, const std::unordered_set<uint64_t> &gone) const {
  return kv_.heldReply(block) && !stateBelow(block, gone) &&
         std::ranges::none_of(requests_, [&, depth = kv_.chainLength(block)](const auto &entry) {
           const std::vector<uint64_t> &chain = entry.second.cachedBlocks;
           return chain.size() >= depth && chain[depth - 1] == block;
         });
}

bool Cache::keptHistory(uint64_t block) const {
  dropKept();
  ++searchVisits_;
  if (const auto found = history_.find(block); found != history_.end())
    return found->second;
  static const std::unordered_set<uint64_t> none;
  const bool answer = supersededNow(block, none);
  history_.emplace(block, answer);
  return answer;
}

void Cache::dropKept() const {
  using Change = KvCache::Change;
  if (kv_.historyUnchanged())
    return;
  bool overflow = false;
  const std::vector<KvCache::HistoryChange> changes = kv_.takeHistoryChanges(overflow);
  if (overflow) {
    history_.clear();
    return;
  }
  if (history_.empty())
    return;
  searchVisits_ += changes.size();
  for (const auto &[block, change] : changes)
    if (!kv_.contains(block))
      history_.erase(block);
  static const std::unordered_set<uint64_t> none;
  // A change at a block affects only the answers from it up to the first state above that ends every search
  // through it. Any change to what a search reads must record a HistoryChange at its block or below.
  std::vector<uint64_t> starts;
  for (const auto &[block, change] : changes) {
    if (!kv_.contains(block) || (change == Change::Copy && !persistent_))
      continue;
    starts.push_back(block);
    if (change != Change::Copy || !window_)
      continue;
    // A copy's change also reaches the states below whose tails hold the block.
    for (const uint64_t point : unitPoints(block))
      if (point != block)
        starts.push_back(point);
  }
  const MemoScope scope{*this};
  std::unordered_set<uint64_t> through;
  // The first stopping state's answer reads the states below it, so go on to the second.
  for (const uint64_t start : starts) {
    uint32_t stops = 0;
    for (uint64_t id = start; id; id = kv_.key(id).parent) {
      ++searchVisits_;
      if (!stops && through.contains(id))
        break;
      history_.erase(id);
      if (id != start && stopsSearch(id, none) && ++stops == 2)
        break;
      if (!stops)
        through.insert(id);
    }
  }
}

bool Cache::stateBelow(uint64_t block, const std::unordered_set<uint64_t> &gone) const {
  const uint32_t all = kv_.statesBelow(block);
  if (all > gone.size())
    return true;
  // Walk only paths leading to a state until one survives.
  return all && anyOnStatePath(block, [&](uint64_t at) { return states_.contains(at) && !gone.contains(at); });
}

bool Cache::stopsSearch(uint64_t block, const std::unordered_set<uint64_t> &gone) const {
  return states_.ordinary(block) && !gone.contains(block) && !kv_.heldReply(block) &&
         (!persistent_ || pointLanded(block));
}

bool Cache::supersededNow(uint64_t block, const std::unordered_set<uint64_t> &gone) const {
  const auto ends = [&](uint64_t id) {
    searchVisits_ += requests_.size();
    return std::ranges::any_of(requests_, [&](const auto &entry) {
      return !entry.second.cachedBlocks.empty() && entry.second.cachedBlocks.back() == id;
    });
  };
  // An unrendered reply is history once another prompt left it; a sibling reply does not count.
  const auto unrendered = [&](uint64_t id) { return unrenderedReply(id, gone); };
  const auto leftBehind = [&](uint64_t id) {
    for (uint64_t child = id, at = kv_.key(id).parent; at; at = kv_.key(child = at).parent) {
      const uint32_t shared = kv_.replyStart(child);
      if (!shared && !kv_.heldReply(child))
        break;
      const std::span<const uint32_t> prompt = kv_.key(child).tokens.first(shared);
      for (const uint64_t other : kv_.children(at))
        if (other != child && !kv_.heldReply(other) &&
            ((states_.contains(other) && !gone.contains(other)) || stateBelow(other, gone)) &&
            std::ranges::equal(kv_.key(other).tokens.first(shared), prompt))
          return true;
      if (shared || (states_.contains(at) && !gone.contains(at)))
        break;
    }
    return false;
  };
  if (unrendered(block))
    return leftBehind(block);
  // An ordinary state lies below, or a running chain passes. A last point alone may be a side question, retry or edit.
  const auto wentOn = [&](uint64_t id) {
    if (kv_.head(id))
      return true;
    const uint32_t depth = kv_.chainLength(id);
    if (!states_.inUse(id) && std::ranges::any_of(requests_, [&](const auto &entry) {
          const std::vector<uint64_t> &chain = entry.second.cachedBlocks;
          return chain.size() >= depth && chain[depth - 1] == id;
        }))
      return true;
    return anyOnStatePath(id, [&](uint64_t at) {
      return states_.ordinary(at) && !gone.contains(at) && !unrendered(at);
    });
  };
  // In a persistent tier only a point a restart also takes back supersedes: a crash then costs a stride at most.
  const bool takenBack = persistent_ && stillTakenBack(block);
  // The block's own chain has landed, so only the parts from here down to it need a check.
  const auto supersedes = [&](uint64_t id) {
    if (!takenBack)
      return true;
    if (!copyLanded(id, true) || !tailLanded(id))
      return false;
    for (uint64_t at = id; at && at != block; at = kv_.key(at).parent, ++searchVisits_)
      if (!copyLanded(at, false))
        return false;
    return true;
  };
  // One conversation alone went on below; a head needs a deeper head. Depth first, so a second one ends the search.
  struct Node final {
    uint64_t id;
    uint64_t child;     // the next one below it to look at, 0 past the last
    bool stays = false; // a state not in `gone` remains below it
    bool busy = false;  // a request works on a branch below it without one
  };
  const auto firstBelow = [&](uint64_t id) { return kv_.stateBelow(id) ? kv_.firstChild(id) : 0; };
  uint32_t nearest = 0;
  bool head = false;
  std::vector<Node> path{{block, firstBelow(block)}};
  for (;; ++searchVisits_) {
    Node &at = path.back();
    if (!at.child) {
      const Node done = at;
      path.pop_back();
      if (done.stays && (done.busy || ends(done.id)))
        return false;
      if (path.empty())
        return nearest == 1 && (head || !kv_.head(block));
      const uint32_t page = kv_.page(done.id);
      path.back().stays |= done.stays;
      path.back().busy |= !done.stays && (ends(done.id) || (page != KvCache::noPage && pool_.pageActive(page)));
      continue;
    }
    const uint64_t id = std::exchange(at.child, kv_.nextSibling(at.child));
    const bool remains = states_.contains(id) && !gone.contains(id), point = remains && states_.ordinary(id);
    at.stays |= remains;
    if (point && unrendered(id)) {
      if (!leftBehind(id))
        return false;
    } else if (!point || !supersedes(id)) {
      path.push_back({id, firstBelow(id)});
    } else if (kv_.head(block) || wentOn(id)) {
      // Below a head every conversation counts, also one that has not gone on yet.
      if (++nearest > 1)
        return false;
      head = kv_.head(id);
    } else if (states_.inUse(id)) {
      return false;
    }
  }
}

uint64_t Cache::copyBytes(uint64_t block, kv::Components want) const {
  const std::shared_ptr<model::KvDiskSlot> slot = kv_.slot(block);
  if (kv_.page(block) == KvCache::noPage)
    return slot ? slot->bytes() : 0;
  const auto [parts, into] = copyParts(block, want);
  return (into ? slot->bytes() : 0) + (parts ? tier_->slotBytes(parts) : 0);
}

kv::Components Cache::pointParts(size_t index, size_t blocks) const noexcept {
  const bool tail = window_ && index + window_->windowPages >= blocks;
  return static_cast<kv::Components>(kv::componentBit(kv::Component::Base) |
                                     (persistent_ && tail ? kv::componentBit(kv::Component::Window) : 0));
}

bool Cache::pointFits(const PersistCursor &point) const {
  if (!diskBudget_)
    return true;
  const uint64_t limit = diskBudget_->limitBytes();
  if (persistent_)
    return point.bytes + states_.bytes(point.block) <= limit;
  uint64_t lacking = states_.onDisk(point.block) ? 0 : states_.bytes(point.block);
  // A temporary tier's point needs only base parts, and every copy has its base part.
  for (const uint64_t id : point.blocks)
    lacking += kv_.slot(id) ? 0 : tier_->slotBytes(kv::componentBit(kv::Component::Base));
  const uint64_t taken = diskBudget_->usedBytes() + diskBudget_->committedBytes();
  return taken <= limit && lacking <= limit - taken;
}

CacheSnapshot Cache::snapshot() const {
  KvTierSnapshot tier = kvTier_;
  tier.pendingPages = pendingPages(kv::PageForm::Full);
  tier.diskBlocks = kv_.diskBlocks();
  if (diskBudget_) {
    tier.capacityBytes = diskBudget_->capacityBytes();
    tier.limitBytes = diskBudget_->limitBytes();
    tier.usedBytes = diskBudget_->usedBytes();
    tier.fileBytes = diskBudget_->fileBytes();
    tier.volumeAvailableBytes = diskBudget_->volumeAvailableBytes();
    tier.writesGated = diskBudget_->writesStopped() ? DiskWritesGate::Closed
                       : !diskBudget_->admits()     ? DiskWritesGate::Budget
                                                    : DiskWritesGate::No;
    tier.writeBudgetBytes =
        static_cast<uint64_t>(std::max<int64_t>(0, diskBudget_->writeBudgetBytes()));
    tier.writesDeferredMicroseconds = diskBudget_->writesDeferredMicroseconds();
    tier.readBytes = diskBudget_->readBytes();
    tier.writtenBytes = diskBudget_->writtenBytes();
    tier.writeRate = diskBudget_->writeRate();
  }
  tier.diskBytes = kv_.diskBytes();
  std::optional<KvWindowSnapshot> window;
  if (window_)
    window = KvWindowSnapshot{.windowPages = window_->windowPages,
                              .pinnedBlocks = kv_.pinnedBlocks(),
                              .windowUnits = kv_.windowUnits(),
                              .upgrades = kv_.upgrades(),
                              .refusedStates = refusedStates_};
  return {pool_.snapshot(),
          states_.snapshot(),
          tier,
          lookup_,
          static_cast<uint32_t>(requests_.size()),
          extentCompactMaxMilliseconds_,
          persistent_,
          adoption_,
          window};
}

Cache::Request &Cache::request(uint64_t requestId) {
  return const_cast<Request &>(std::as_const(*this).request(requestId));
}

const Cache::Request &Cache::request(uint64_t requestId) const {
  auto found = requests_.find(requestId);
  if (found == requests_.end())
    throw std::out_of_range("unknown request");
  return found->second;
}

} // namespace splash::engine
