#pragma once

#include "AwakeClock.hpp"
#include "engine/KvCache.hpp"
#include "engine/KvPool.hpp"
#include "engine/KvTier.hpp"
#include "engine/MemoryLedger.hpp"
#include "engine/ReclaimClass.hpp"
#include "engine/StateCache.hpp"
#include "engine/Types.hpp"
#include "model/LatencyHistogram.hpp"
#include "model/Model.hpp"
#include "model/SlotFile.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace splash::engine {

// What a prompt's KV blocks are cached under beside its tokens.
struct PromptIdentity final {
  std::span<const ImageSpan> images;
  CacheSalt salt;
};

struct CacheLookup final {
  uint32_t kvBoundary = 0;
  std::optional<CompositeStateLease> state;
  // Where the matched KV ends if another branch goes on from there and holds a state; else zero.
  uint32_t junctionBoundary = 0;
  // A matched block past the state once held a state that both tiers have lost.
  bool lostState = false;
  // The prompt renders an earlier reply back, at least up to a matched block.
  bool rendersReply = false;

  [[nodiscard]] uint32_t resumeBoundary() const noexcept {
    return state ? state->boundary() : 0;
  }
};

class Cache;

// A scheduling probe of one prompt; refresh() and lookup() must get the identity it was made from.
class CacheProbe final {
public:
  [[nodiscard]] uint32_t cachedTokens() const noexcept { return cachedTokens_; }
  // None without a state. Read the chain only here: a reclaim may have taken blocks since the probe was made.
  [[nodiscard]] std::span<const uint64_t> restoredChain() const noexcept;

private:
  friend class Cache;

  [[nodiscard]] std::span<const uint64_t> matchableChain(std::span<const uint64_t> chain) const noexcept;
  std::vector<uint64_t> blocks_;
  const Cache *owner_ = nullptr;
  uint64_t kvGeneration_ = 0;
  uint32_t cachedTokens_ = 0;
};

struct CacheLookupSnapshot final {
  uint64_t probeHashedBlocks = 0;
  uint64_t kvHitTokens = 0;
  uint64_t stateDiskHits = 0;
  // Lookups that matched KV past their state up to a branch point.
  uint64_t lazyJunctions = 0;
  uint64_t lostStateMisses = 0;
};

// What holds the disk tier's writes back: nothing, a spent write budget, or a file that takes no more writes.
enum class DiskWritesGate : uint8_t { No, Budget, Closed };

struct KvTierSnapshot final {
  // The quota KV pages and states share, what the volume leaves of it, its use, and the files' size on disk.
  uint64_t capacityBytes = 0;
  uint64_t limitBytes = 0;
  uint64_t usedBytes = 0;
  uint64_t fileBytes = 0;
  // As of when the limit was last set.
  uint64_t volumeAvailableBytes = 0;
  DiskWritesGate writesGated = DiskWritesGate::No;
  // Zero once overdrawn, and also when no write budget is set.
  uint64_t writeBudgetBytes = 0;
  // How long writes were held back for reads a step waited for.
  uint64_t writesDeferredMicroseconds = 0;
  uint64_t readBytes = 0;
  uint64_t writtenBytes = 0;
  model::DiskBudget::WriteRate writeRate;
  uint64_t demotions = 0;
  uint64_t demotionFailures = 0;
  uint64_t demotionsRefused = 0;
  uint64_t restores = 0;
  uint64_t restoreFailures = 0;
  // KV pages written ahead of need, while they stay in RAM.
  uint64_t copies = 0;
  uint64_t copyFailures = 0;
  uint32_t pendingPages = 0;
  uint32_t diskBlocks = 0;
  uint64_t diskBytes = 0;
  std::string offReason;
  uint64_t plainDeletedBytes = 0;
  // Rewrites: pages written again after their copy was given up while they stayed in RAM.
  uint64_t demotedBytes = 0;
  uint64_t copiedBytes = 0;
  uint64_t windowPartBytes = 0;
  uint64_t rewrites = 0;
  uint64_t rewrittenBytes = 0;
  // By Cache::DiskVictim: window parts, KV copies, state copies, only copies of states, and of states in use.
  std::array<uint64_t, 5> quotaGivenUp{};
};

// What a start took back from a persistent tier.
struct CacheAdoption final {
  uint32_t states = 0;
  uint32_t blocks = 0;
  uint64_t bytes = 0;
  // Records left behind as damaged, incomplete or without a state, and copies given up for the quota.
  uint32_t dropped = 0;
};

struct KvSpillSnapshot final {
  uint32_t spilledPages = 0;
  uint64_t spilledBytes = 0;
  uint64_t writeThroughPages = 0;
  uint64_t writeThroughBytes = 0;
  uint32_t writeThroughInFlight = 0;
  uint64_t writeThroughFailures = 0;
  bool writeThroughPaused = false;
  uint64_t spillMoves = 0;
  uint64_t unspills = 0;
  uint64_t releases = 0;
  uint64_t releasedPages = 0;
  uint64_t rewrites = 0;
  uint64_t indexRestores = 0;
  uint64_t wholeRestores = 0;
  model::LatencyStats restore;
  uint64_t activeLimitBytes = 0;
  uint64_t heldBytes = 0;
  uint64_t committedBytes = 0;
  uint64_t revokedCommitments = 0;
};

// The counters of /status kv.window, for a layout with a sliding window.
struct KvWindowSnapshot final {
  uint32_t windowPages = 0;
  uint32_t pinnedBlocks = 0;
  uint32_t windowUnits = 0;
  uint64_t upgrades = 0;
  uint64_t refusedStates = 0;
};

struct CacheSnapshot final {
  KvPoolSnapshot pool;
  StateCacheSnapshot stateCache;
  KvTierSnapshot kvTier;
  CacheLookupSnapshot lookup;
  uint32_t activeRequests = 0;
  double extentCompactMaxMilliseconds = 0.0;
  bool persistent = false;
  CacheAdoption adoption;
  std::optional<KvWindowSnapshot> window;
};

// Whether an admission of pages was refused; the memory ledger decides what the request then waits for.
enum class TokenAdmissionFailure : uint8_t {
  None,
  // The pool could not grow; allocationFailure says why.
  Denied,
};

struct TokenAdmission final {
  TokenAdmissionFailure failure = TokenAdmissionFailure::None;
  uint32_t additionalPages = 0;
  uint32_t availablePages = 0;
  metal::AllocationFailure allocationFailure = metal::AllocationFailure::None;
  kv::PageForm form = kv::PageForm::Full;
  // The free pages of each form this attempt counts on, which a reclaim made for it must leave free.
  std::array<uint32_t, kv::kPageForms> keptPages{};

  [[nodiscard]] bool granted() const noexcept {
    return failure == TokenAdmissionFailure::None;
  }
};

// A page is kv::kAbsentPage in a window table where the window no longer reaches it.
struct PageTableView final {
  std::span<const uint32_t> pages;
  std::span<const std::vector<uint32_t>> windows;
  // Where each page reads its K/V; null while every page holds its own.
  std::shared_ptr<const model::KvPageSources> sources;
  uint64_t revision = 0;
  uint32_t firstChanged = 0;
};

// A request's page list as it is now, for the engine and tests; a command must read a PageTableView.
struct PageTableState final {
  std::span<const uint32_t> pages;
  std::span<const std::vector<uint32_t>> windows;
  uint64_t revision = 0;
  uint32_t firstChanged = 0;
};

// The pages kept Full for each request that spills: its first `densePages`, and the last `windowPages` committed.
struct CacheSpillPolicy final {
  uint32_t densePages = 0;
  uint32_t windowPages = 0;
  // Validation only: pages move to the index form as soon as their copies land, not when a claim needs memory.
  bool always = false;
};

// The blocks of a state's tail, which a resume reads through its window, and each one's window unit in pages.
struct CacheWindowPolicy final {
  uint32_t windowPages = 0;
  uint32_t unitPages = 0;
};

// Whether a request may start to spill now, or what holds it back.
enum class SpillGate : uint8_t { Open, TierClosed, WriteBudget };

// The Full extents a spill leaves empty: all but one are freed, or, after compaction, all.
enum class SpilledExtents : uint8_t { KeepRunway, Released };

// An Immediate claim passes over what frees only once a disk write lands.
enum class ReclaimTiming : uint8_t { CanWait, Immediate };

// The chains that waiting requests will restore: the KV of every block, and the state at each chain's last.
class RestoredChains final {
public:
  void add(std::span<const uint64_t> chain) {
    if (chain.empty())
      return;
    blocks_.insert(chain.begin(), chain.end());
    states_.push_back(chain.back());
  }
  [[nodiscard]] bool holds(uint64_t block) const { return blocks_.contains(block); }
  [[nodiscard]] std::span<const uint64_t> states() const noexcept { return states_; }

private:
  std::unordered_set<uint64_t> blocks_;
  std::vector<uint64_t> states_;
};

// Only pages whose every holder `takesFrom` accepts, and none at a position of `kept`, a Resident start's chain.
struct ReleaseRule final {
  std::function<bool(uint64_t holder)> takesFrom;
  std::span<const uint64_t> kept;
};

// What requests share counts once. `extents`: the Full ones emptied, `beside`: the free Full pages next to them.
struct ReleaseCount final {
  std::unordered_set<uint64_t> blocks;
  std::unordered_set<uint64_t> holders;
  uint32_t extents = 0;
  uint32_t beside = 0;
};

enum class KvRestoreStatus : uint8_t { None, Pending, Failed };

// A slot an earlier process left. A KV slot is one part of a copy: pass the copy with the others as `into`.
struct PersistedKv final {
  std::vector<std::byte> label;
  std::function<std::shared_ptr<KvDiskSlot>(std::shared_ptr<KvDiskSlot> into)> adopt;
  kv::Component part = kv::Component::Base;
};
struct PersistedState final {
  std::vector<std::byte> label;
  std::function<std::shared_ptr<const CompositeState>(uint32_t tokens)> adopt;
};

// What a write is worth in the SSD's replacement order: rank 1 is history no request uses, rank 2 the rest.
struct DiskWorth final {
  uint8_t rank = 2;
  uint64_t lastUse = std::numeric_limits<uint64_t>::max();
};

// A state in RAM always sits on a block whose page is in RAM: take the state before the page.
class Cache final : public VictimSource {
public:
  // `diskBudget` also serves the states' file, so it may be set without a tier.
  Cache(KvPool &pool, KvTier *kvTier, std::shared_ptr<model::DiskBudget> diskBudget,
        std::optional<CacheSpillPolicy> spill = std::nullopt,
        std::optional<CacheWindowPolicy> window = std::nullopt);
  Cache(const Cache &) = delete;
  Cache &operator=(const Cache &) = delete;

  [[nodiscard]] bool persistent() const noexcept { return persistent_; }
  // False once a file stopped taking writes; its copies stay readable.
  [[nodiscard]] bool kvTierWritable() const noexcept { return tier_ && tier_->writable(); }
  // False also while the write budget is spent; Spill requests' writes ignore that budget.
  [[nodiscard]] bool takesCacheWrites() const noexcept {
    return kvTierWritable() && (!diskBudget_ || diskBudget_->admits());
  }
  // Before the first request. Takes back each state whose chain is whole, then gives up copies past the disk limit.
  [[nodiscard]] CacheAdoption adopt(std::vector<PersistedKv> blocks,
                                    std::vector<PersistedState> states);
  // One step; call until it settles. The state goes last, so a refused point leaves no state copy without its KV.
  [[nodiscard]] PersistStatus persist(uint64_t block);
  // The point persist() is copying must stay due, so that persist() can settle it.
  [[nodiscard]] bool keepDuePoint(uint64_t block) const {
    return block == persisting_.block || (persistent_ ? ordinaryPoint(block) : newestPoint(block));
  }
  // The deepest point above a root-first chain's tip that a restart would take back once writes land; 0 for none.
  [[nodiscard]] uint64_t deepestTakenBack(std::span<const uint64_t> blocks) const;
  // Whether the block's copy, or with `state` its state's, is on disk.
  [[nodiscard]] bool copyLanded(uint64_t block, bool state) const;
  // Whether a restart could resume here: the state, its chain's base parts and its tail's window parts are on disk.
  [[nodiscard]] bool pointLanded(uint64_t block) const;
  [[nodiscard]] bool tailLanded(uint64_t block) const;
  // Checks only the point's own copies; a copy lost above it is reported by takeBrokenCopies().
  [[nodiscard]] bool stillTakenBack(uint64_t block) const {
    return block == persisting_.block || (kv_.contains(block) && kv_.ownCopy(block) && states_.onDisk(block));
  }
  // The blocks that lost their copy while a state lay at or below them, since the last call, oldest first.
  [[nodiscard]] std::vector<uint64_t> takeBrokenCopies() noexcept { return std::exchange(brokenCopies_, {}); }
  // A point only the SSD holds and no request used after idleSince() may lose its room to a new copy.
  [[nodiscard]] uint64_t recency() const noexcept { return recency_.value(); }
  void idleSince(uint64_t recency) noexcept { idleSince_ = recency; }
  // Root first; empty once the block is gone.
  [[nodiscard]] std::vector<uint64_t> chainBlocks(uint64_t block) const {
    return kv_.contains(block) ? kv_.chain(block).blocks : std::vector<uint64_t>{};
  }
  // In pages; 0 once the block is gone.
  [[nodiscard]] uint32_t chainLength(uint64_t block) const {
    return kv_.contains(block) ? kv_.chainLength(block) : 0;
  }
  // Whether a conversation still resumes from this block: it holds an ordinary state nothing superseded.
  [[nodiscard]] bool newestPoint(uint64_t block) const;
  // The RAM a reclaim can free at once after the copies in flight land.
  [[nodiscard]] uint64_t copyingAheadBytes() const noexcept;
  // Whether what frees now and what the copies in flight will free leaves demand uncovered.
  [[nodiscard]] bool needsWriteAhead(uint64_t demandBytes) const;
  // At a clean stop. Drops the KV copies no state needs, until `end`, and labels each state with its recency.
  void closePersistentTier(AwakeClock::time_point end = AwakeClock::time_point::max()) {
    while (AwakeClock::now() < end && (unneededCopy() || unneededWindow()))
      static_cast<void>(freeDiskSpace(false, false));
    states_.relabel();
  }
  // Callbacks into the volume's space monitor; unset without a disk tier.
  void setDiskMeasure(std::function<void()> measure, std::function<bool()> fullReportWaits) {
    diskMeasure_ = std::move(measure);
    diskFullReportWaits_ = std::move(fullReportWaits);
  }
  void setDiskOff(std::string reason) { kvTier_.offReason = std::move(reason); }
  void setPlainDeleted(uint64_t bytes) noexcept { kvTier_.plainDeletedBytes = bytes; }
  // Gives up copies while over the volume's limit, never one in transfer or the only copy of a state in use.
  void keepDiskLimit();
  // When a request may start to spill again, on the budget's clock; empty if it may now or there is no budget.
  [[nodiscard]] std::optional<double> spillWritesAdmittedAt() const noexcept {
    return diskBudget_ ? diskBudget_->admitsSpillAt(diskBudget_->committedBytes()) : std::nullopt;
  }
  void setCompletionNotifier(std::function<void()> notifier) {
    states_.setCompletionNotifier(notifier);
    completionNotifier_ = std::move(notifier);
  }
  // Consumes finished transfers and starts the restores that waited for room.
  [[nodiscard]] bool pollTransfers();
  void discardState(uint64_t block, const CompositeState *state) {
    states_.discardState(block, state);
  }
  // The state matches nothing any more and leaves once nothing uses it.
  void invalidateState(uint64_t block) noexcept { states_.invalidate(block); }
  // endRequest returns what remains of the request's spill commitment.
  void beginRequest(uint64_t requestId, KvMode mode = KvMode::Resident);
  void endRequest(uint64_t requestId);

  [[nodiscard]] SpillGate spillGate() const noexcept {
    if (!kvTierWritable())
      return SpillGate::TierClosed;
    if (diskBudget_ && !diskBudget_->admitsSpill(diskBudget_->committedBytes()))
      return SpillGate::WriteBudget;
    return SpillGate::Open;
  }
  // In bytes: the volume's quota for active KV, the configured one, and what is left without giving up a copy.
  [[nodiscard]] uint64_t spillLimit() const noexcept {
    return spill_ ? diskBudget_->activeLimitBytes() : 0;
  }
  [[nodiscard]] uint64_t spillQuota() const noexcept { return spill_ ? diskBudget_->capacityBytes() : 0; }
  [[nodiscard]] uint64_t spillRoom() const noexcept;
  // The chain's blocks with a copy, landed or being written, and those no request holds, which the quota would count.
  struct ChainCopies final {
    uint32_t copied;
    uint32_t unheld;
  };
  [[nodiscard]] ChainCopies chainCopies(uint64_t block) const;
  // The tokens a restore of the chain ending here must read from disk.
  [[nodiscard]] uint32_t diskOnlyTokens(uint64_t block) const;
  // Beside the unheld copies its restore will hold; false, reserving nothing, when they do not fit.
  [[nodiscard]] bool commitSpill(uint64_t requestId, uint32_t pages, const ChainCopies &copies = {});
  // For a Resident request whose growth was denied. Allocates nothing; false, changing nothing, when it cannot help.
  [[nodiscard]] bool convertToSpill(uint64_t requestId, uint32_t pages);
  // Whether a start that restores `chain` would use some of the active KV quota.
  [[nodiscard]] bool restoreTakesQuota(std::span<const uint64_t> chain) const;
  // By the request's own count, so it includes copies it shares with other requests.
  [[nodiscard]] bool holdsActiveKvQuota(uint64_t requestId) const;
  // Starts writing Spill requests' pages that have no copy, as far as the tier admits; returns the writes started.
  uint32_t writeThrough();
  // Between commands: refills the Index runway for the next spill.
  [[nodiscard]] TokenAdmission spillWritten(SpilledExtents extents);
  // Free pages beside the lanes' own count only if the cache's reclaims for `query` cannot empty an extent.
  [[nodiscard]] ReleaseCount releaseCount(const VictimQuery &query) const;
  // Oldest first, beyond those `count` holds. Clean: copied, landing: being copied; `holders` would hold Index pages.
  struct ReleasablePages final {
    uint32_t clean = 0;
    uint32_t landing = 0;
    std::vector<uint64_t> holders;
  };
  [[nodiscard]] ReleasablePages releasablePages(uint64_t requestId, const ReleaseRule &rule,
                                                const ReleaseCount &count = {}) const;
  // What a release for bytes should move and the Full extents it empties; with `landing`, once transfers have landed.
  struct ReleaseMoves final {
    uint32_t pages = 0;
    uint32_t extents = 0;
  };
  [[nodiscard]] ReleaseMoves releaseMoves(uint32_t pages, bool landing, const ReleaseCount &count = {}) const;
  // Adds a release of the request's oldest releasable pages to `count`.
  void countRelease(uint64_t requestId, const ReleaseMoves &moves, bool landing, const ReleaseRule &rule,
                    ReleaseCount &count) const;
  // What a release of `pages` Full pages in place would use, runway included; none if short. Reclaims must leave them.
  [[nodiscard]] uint32_t inPlaceIndexPages(uint32_t pages) const noexcept;
  // Zero where no extent of free Index pages would remain for the next release.
  [[nodiscard]] uint32_t inPlaceMoves(uint32_t pages, uint32_t clean) const;
  // Between commands: moves the oldest clean pages; for bytes whole extents leave, `inPlace` the Full pages stay.
  uint32_t releasePages(uint64_t requestId, uint32_t pages, bool inPlace, const ReleaseRule &rule,
                        uint32_t beside = 0);
  // Whether a Spill request has pages whose copies no write has started yet.
  [[nodiscard]] bool owesCopies(uint64_t requestId) const;
  // Whether the SSD cache takes the copies of the Spill request's pages. Call once writeThrough() starts none.
  [[nodiscard]] bool takesCopies(uint64_t requestId) const;
  [[nodiscard]] uint32_t pendingPages(kv::PageForm form) const noexcept;
  [[nodiscard]] uint64_t allocatedBytes() const noexcept { return pool_.allocatedBytes(); }
  [[nodiscard]] uint64_t bytesPerPage(kv::PageForm form) const noexcept { return pool_.bytesPerPage(form); }
  [[nodiscard]] uint32_t extentPages() const noexcept { return pool_.extentPages(); }
  // Of a block with its window unit.
  [[nodiscard]] uint64_t bytesPerBlock() const noexcept {
    return pool_.bytesPerPage(kv::PageForm::Full) * kv_.blockPages();
  }
  // The pages that could move to the index form if this Resident request converted to Spill.
  [[nodiscard]] uint32_t convertiblePages(uint64_t requestId) const;
  [[nodiscard]] uint32_t freePages(kv::PageForm form) const noexcept { return pool_.freePageCount(form); }
  // The blocks of `chain` a start can use in place; an Index page is not one, as a Resident start moves it.
  [[nodiscard]] uint32_t residentChainPages(std::span<const uint64_t> chain) const;
  // At most `windowBlocks` of the blocks with a window unit: free pages first, then whole extents, as ensureTokens.
  [[nodiscard]] Need growthNeed(uint32_t blocks, uint32_t windowBlocks = std::numeric_limits<uint32_t>::max()) const;
  [[nodiscard]] const std::optional<CacheWindowPolicy> &windowPolicy() const noexcept { return window_; }
  // The most blocks whose growthNeed fits in `bytes`.
  [[nodiscard]] uint64_t growthPages(uint64_t bytes) const;
  // The request's pages whose K/V only the disk holds.
  [[nodiscard]] uint32_t indexPages(uint64_t requestId) const;
  [[nodiscard]] bool holdsIndexPages(uint64_t requestId) const;
  // Whether a Spill start that restores `chain` would hold Index pages.
  [[nodiscard]] bool restoresIndexPages(std::span<const uint64_t> chain) const;
  // Call when the block's copy could not be read: the block matches nothing any more.
  void poisonCopy(uint64_t block);

  // Scheduling probe only: does not pin, touch recency, or count a hit.
  [[nodiscard]] CacheProbe
  probe(std::span<const uint32_t> prompt, PromptIdentity identity);
  void refresh(CacheProbe &probe, std::span<const uint32_t> prompt,
               PromptIdentity identity);

  // Pin the prefix before evicting. Not counted, so that retries add no samples: call recordLookup once.
  [[nodiscard]] CacheLookup lookup(
      std::span<const uint32_t> prompt,
      PromptIdentity identity,
      const CacheProbe *probe = nullptr);
  void recordLookup(const CacheLookup &lookup);
  // `copy` is called only if the state has none in RAM and may return null; `lane` supplies the units its tail lacks.
  void promoteState(const CacheLookup &lookup,
                    const std::function<std::shared_ptr<const CompositeState>()> &copy,
                    std::optional<uint64_t> lane = std::nullopt);
  // Wait for kvRestoreStatus(). `held` pages stay free. Spill takes disk-only blocks as Index pages, Resident whole.
  [[nodiscard]] TokenAdmission restoreRequest(uint64_t requestId,
                                              const CacheLookup &lookup,
                                              std::array<uint32_t, kv::kPageForms> held = {},
                                              uint64_t workEnd = 0);
  [[nodiscard]] KvRestoreStatus kvRestoreStatus(uint64_t requestId) const;

  // Leaves `held` pages free. An unfilled page is cleared: attention multiplies unused rows by zero, which keeps a NaN.
  [[nodiscard]] TokenAdmission
  ensureTokens(uint64_t requestId, uint64_t tokenCount,
               uint64_t writtenTokens = std::numeric_limits<uint64_t>::max(),
               std::array<uint32_t, kv::kPageForms> held = {});
  // Gives back unwritten pages past `pages`, after a Spill prefill was shortened.
  void trimSpillReservation(uint64_t requestId, uint32_t pages);
  [[nodiscard]] PageTableState pageTable(uint64_t requestId) const;
  // Cut once per command. A prefill's range on its first pass, so that a block it now ends in is cleared.
  [[nodiscard]] PageTableView cutPageTable(uint64_t requestId, uint64_t position = 0, uint32_t rows = 0);

  // After the command: returns the tokens switched to cached pages. Index pages are shared once they save `readBytes`.
  uint32_t publishCommittedBlocks(uint64_t requestId,
                                  std::span<const uint32_t> exactTokens,
                                  uint32_t committedTokens,
                                  PromptIdentity identity, uint64_t readBytes = 0);
  [[nodiscard]] uint64_t blockAt(uint64_t requestId, uint32_t boundary) const;
  // False when the state has no copy in RAM: the caller then publishes the one it holds.
  [[nodiscard]] bool reuseCompositeState(uint64_t kvBlock, bool checkpoint) {
    return stateResident(kvBlock) && reuseStoredState(kvBlock, checkpoint);
  }
  // The same for a copy in RAM or on disk.
  [[nodiscard]] bool reuseStoredState(uint64_t kvBlock, bool checkpoint = false) {
    return states_.reuseStoredState(kvBlock, checkpoint);
  }
  // False when the tail lacks a unit `lane` cannot give. Hold it before retiring a checkpoint or making room.
  class TailHold final {
  public:
    TailHold(Cache &cache, uint64_t kvBlock, std::optional<uint64_t> lane);
    ~TailHold();
    TailHold(const TailHold &) = delete;
    TailHold &operator=(const TailHold &) = delete;
    [[nodiscard]] explicit operator bool() const noexcept { return block_ != 0; }

  private:
    Cache &cache_;
    uint64_t block_ = 0;
  };
  void publishCompositeState(uint64_t kvBlock,
                             std::shared_ptr<const CompositeState> state,
                             bool checkpoint, std::optional<uint64_t> lane = std::nullopt);
  // False, publishing nothing, when the tier cannot take it. Try reuseStoredState first.
  [[nodiscard]] bool publishStateToDisk(uint64_t kvBlock, const StateWriter &write,
                                        bool checkpoint, std::optional<uint64_t> lane = std::nullopt);
  // The state at this block, published or not yet, is in use while the handle lives.
  [[nodiscard]] StateUse useState(uint64_t kvBlock) { return states_.useState(kvBlock); }
  // Writes of a state in use ignore the disk's write budget.
  [[nodiscard]] bool stateInUse(uint64_t kvBlock) const noexcept { return states_.inUse(kvBlock); }
  void noteHead(uint64_t kvBlock) { kv_.noteHead(kvBlock); }
  [[nodiscard]] uint32_t stateDepth(uint64_t kvBlock) const { return kv_.chainLength(kvBlock) * KvCache::pageTokens; }
  // Whether the next checkpoint a reclaim would take lies on this request's chain, before its prompt's end.
  [[nodiscard]] bool checkpointBeforePrompt(uint64_t requestId, uint32_t prompt) const {
    const auto point = states_.checkpointCandidate();
    const size_t depth = point ? depthOnChain(requestId, point->id) : 0;
    return depth && depth < prompt / KvCache::pageTokens;
  }
  [[nodiscard]] std::optional<CompositeStateLease> pinState(uint64_t block) { return states_.acquireDeepest({&block, 1}); }
  [[nodiscard]] StateCheckpoint checkpointState(uint64_t kvBlock) const noexcept {
    return states_.checkpointState(kvBlock);
  }
  [[nodiscard]] bool stateResident(uint64_t kvBlock) const noexcept { return states_.stateResident(kvBlock); }
  [[nodiscard]] bool stateWriting(uint64_t kvBlock) const noexcept { return states_.writing(kvBlock); }
  // The oldest idle point, if losing it costs less than losing `point`, a checkpoint on this request's own chain.
  [[nodiscard]] std::optional<CacheEvictionCandidate> cheaperIdlePoint(uint64_t requestId, uint64_t point) const;
  // False only while this publication is pinned.
  bool retireCheckpointState(StateCheckpoint checkpoint) noexcept { return states_.retireCheckpointState(checkpoint); }
  // Offloads a disposable checkpoint as a disk-only ordinary milestone when spaced and staging is idle; else false.
  [[nodiscard]] bool offloadCheckpoint(StateCheckpoint checkpoint);
  // Whether `kvBlock` is spaced past any earlier ordinary state to save an SSD milestone.
  [[nodiscard]] bool savesMilestone(uint64_t kvBlock) const;
  // Token depth of the deepest ordinary state within one milestone spacing of the request's committed tip, else 0.
  [[nodiscard]] uint32_t lastMilestoneTokens(uint64_t requestId) const;
  // Marks the request's published blocks from its `first` on as its reply's.
  void noteReply(uint64_t requestId, uint32_t first) {
    for (const std::vector<uint64_t> &chain = request(requestId).cachedBlocks; first < chain.size(); ++first)
      kv_.noteReply(chain[first]);
  }
  // Marks the block in which the request's reply starts after the last tokens of its prompt, once published.
  void noteReplyStart(uint64_t requestId, uint32_t promptTokens) {
    const std::vector<uint64_t> &chain = request(requestId).cachedBlocks;
    if (const uint32_t at = promptTokens / KvCache::pageTokens; promptTokens % KvCache::pageTokens && at < chain.size())
      kv_.noteReplyStart(chain[at], promptTokens % KvCache::pageTokens);
  }
  void markReply(StateCheckpoint checkpoint, StateCache::Reply kind, bool spare = false) noexcept {
    states_.markReply(checkpoint, kind, spare);
  }
  // Whether RAM holds a spare, which goes before any other state.
  [[nodiscard]] bool holdsSpare() const noexcept;
  // Drops one of them; whether there was one.
  bool retireSpare() noexcept;
  // Drops the spares of the request's chain, in either tier.
  void retireSpares(uint64_t requestId) noexcept;
  [[nodiscard]] bool checkpointPinned(StateCheckpoint checkpoint) const noexcept {
    return states_.checkpointPinned(checkpoint);
  }

  // At most about this many tokens are recomputed when a conversation goes back to an earlier turn.
  static constexpr uint32_t kSparseHistoryTokens = 8192;
  // The least spacing allowed: closer, a claim waits on a write for nearly every history point it reaches.
  static constexpr uint32_t kSparseHistoryFloorTokens = 4096;
  void sparseHistory(uint32_t tokens) noexcept { sparseHistoryTokens_ = tokens; }
  // Twice the sparse history spacing, at least 16,384 tokens.
  [[nodiscard]] uint32_t milestoneSpacingTokens() const noexcept {
    return static_cast<uint32_t>(std::clamp<uint64_t>(
        2 * uint64_t{sparseHistoryTokens_}, 8 * model::ExecutionLimits::draftContextTokens,
        std::numeric_limits<uint32_t>::max()));
  }

  // Cheapest loss first, then what frees without a write. take() settles what lands once for all its steps.
  [[nodiscard]] std::string_view name() const noexcept override { return "cache"; }
  [[nodiscard]] std::optional<engine::Victim> nextForTake(const VictimQuery &query) const override;
  [[nodiscard]] std::optional<engine::Victim> peek(const VictimQuery &query,
                                                   const engine::Victim *after) const override;
  FreeResult take(const VictimQuery &query, const engine::Victim &victim) override;
  // Oldest first, until they cover VictimQuery::lackingBytes or the tier takes no more.
  void writeAhead(const VictimQuery &query) override;
  // What transfers in flight (landing) and Spill copies still to write (owed) will free; bytes are whole extents.
  [[nodiscard]] Returning returning() const { return returningOf(std::nullopt); }
  // The part of it that is these requests' own pages.
  [[nodiscard]] Returning returningFor(std::span<const uint64_t> requestIds) const { return returningOf(requestIds); }
  // The pages, by form, that demotions in flight free as they land.
  [[nodiscard]] std::array<uint32_t, kv::kPageForms> demotedPages() const;
  // Reclaims spare the chains that waiting requests will restore, until the next call replaces them.
  void setWantedChains(std::vector<std::span<const uint64_t>> chains);
  // The alternative to the newest ordinary state; it holds no lease on either.
  struct IdleReply { uint64_t block, publication, bytes; };
  [[nodiscard]] std::optional<IdleReply> idleAlternative(uint64_t prompt, uint64_t reply) const;
  [[nodiscard]] bool wantIdleReply(IdleReply point);

  // Returns the bytes released; keepRunway keeps one empty extent.
  [[nodiscard]] uint64_t releaseEmptyExtents(bool keepRunway);
  // Whether memory or quota will return by itself, with a completion that wakes the engine.
  [[nodiscard]] bool transfersInFlight() const noexcept;
  // Whether any write is in flight, also one whose page frees only by a later release.
  [[nodiscard]] bool writesInFlight() const noexcept { return !writes_.empty() || states_.writing(); }
  // The most pages of the form that evictions up to the class could leave free.
  [[nodiscard]] uint32_t reusablePages(ReclaimClass upTo, kv::PageForm form = kv::PageForm::Full) const;
  [[nodiscard]] CacheSnapshot snapshot() const;
  // A measure of work: what chain walks, pricing and eviction visited.
  [[nodiscard]] uint64_t reachVisits() const noexcept {
    return kv_.reachVisits() + states_.reclaimVisits() + searchVisits_;
  }
  // Tests: off, a count covers all its walk reaches instead of stopping at the need, and a take is one step.
  void boundCounts(bool bounded) noexcept { countsBounded_ = bounded; }
  // Tests: every kept, counted or indexed answer is compared with its rule; std::logic_error where they differ.
  void checkAnswers() noexcept {
    checkAnswers_ = true;
    kv_.checkReaches();
  }
  [[nodiscard]] uint64_t leafVisits() const noexcept { return kv_.leafVisits(); }
  [[nodiscard]] KvSpillSnapshot spillSnapshot() const;
  [[nodiscard]] uint64_t spillMoves() const noexcept { return spilled_.spillMoves; }
  // Tests, between commands only: throws std::logic_error on a broken invariant.
  void checkInvariants() const;
  // Tests: window units freed by releases that no reclaim count foresaw.
  [[nodiscard]] uint64_t unitsFreedElsewhere() const noexcept { return kv_.unitsFreed() - unitsReleased_; }

private:
  friend class CacheProbe;
  // Matches on from blocks.back(), from the root when empty, and appends each block found; returns the pages hashed.
  size_t extendMatch(std::vector<uint64_t> &blocks, std::span<const uint32_t> prompt,
                     PromptIdentity identity) const;
  // The tokens up to the deepest of these blocks that holds a state.
  [[nodiscard]] uint32_t stateTokens(std::span<const uint64_t> blocks) const;

  struct Request final {
    // By logical page: the base pages, and one table per window page.
    std::vector<uint32_t> pages;
    std::vector<std::vector<uint32_t>> windows;
    // Window entries before this logical page are absent.
    uint32_t windowFrom = 0;
    // End of the last reservation that left whole blocks uncleared.
    uint32_t unclearedEnd = 0;
    std::vector<uint64_t> cachedBlocks;
    KvMode mode = KvMode::Resident;
    // The last cut page list, and the first page changed since.
    uint64_t revision = 0;
    uint32_t firstChanged = 0;
    std::optional<uint32_t> dirtyFrom;
    std::shared_ptr<const model::KvPageSources> sources;
    // Logical pages kept Full although a matching Index page exists, until sharing those pays for the reads.
    std::vector<uint32_t> deferredIndices;
    uint32_t indexPages = 0;
    // For a Spill request: the disk slots its commitment holds.
    uint32_t committedPages = 0;
    // The copies on its restored chain that the commitment already counted.
    uint32_t committedCopies = 0;
    // The blocks it holds that have a copy; other holders of a block count its copy too, the quota counts it once.
    uint32_t heldCopies = 0;
    // Commitments are revoked from the newest order first.
    uint64_t spillOrder = 0;
    // The blocks whose copy it still owes, those whose write failed first.
    std::deque<uint64_t> owedCopies;
    uint32_t pendingRestores = 0;
    bool restoreFailed = false;
  };
  static void pagesChanged(Request &active, uint32_t first) noexcept;
  [[nodiscard]] static std::vector<uint32_t> windowAt(const Request &active, uint32_t index);
  // Clears and refills the caller's buffer, so that a loop allocates once.
  static void windowAtInto(const Request &active, uint32_t index, std::vector<uint32_t> &window);
  // The first logical page whose window a command of the request can still read.
  [[nodiscard]] uint32_t windowStart(const Request &active) const noexcept;
  void leavePassedUnits(Request &active);
  // The units the blocks of a state's tail lack, taken from the publishing lane; none if it lacks one of them.
  [[nodiscard]] std::optional<KvCache::TailUnits> tailUnits(uint64_t kvBlock, std::optional<uint64_t> lane) const;
  // A page being written to the tier. With `unit`, a reclaim writes only the window part and frees only the unit.
  struct Write final {
    uint64_t block = 0;
    WriteClass write = WriteClass::Reclaim;
    std::unique_ptr<KvTransfer> transfer;
    kv::Components parts = 0;
    AwakeClock::time_point started = AwakeClock::now();
    bool unit = false;
  };
  // A read of a block's window part into a lane's own pages; the first of `pages` only identifies the block.
  struct UnitRead final {
    uint64_t block = 0;
    std::vector<uint32_t> pages;
    std::unique_ptr<KvTransfer> transfer;
    std::vector<uint64_t> waiters;
  };
  struct Restore final {
    // Null until the tier has room for it.
    std::unique_ptr<KvTransfer> transfer;
    std::vector<uint64_t> waiters;
    AwakeClock::time_point started;
  };

  [[nodiscard]] Request &request(uint64_t requestId);
  [[nodiscard]] const Request &request(uint64_t requestId) const;
  // Pending, here and below, only while transfersInFlight(), or a caller would wait for ever.
  enum class LeafReclaim : uint8_t {
    Started,
    Pending,
    // reclaimKvLeaf: passed over for now; demoteKv: cannot be written, may go without a copy.
    Impossible,
  };

  struct ReclaimResult final {
    bool madeProgress = false;
    // Of the KV extents released.
    uint64_t reclaimedBytes = 0;
    // Nothing went, but a transfer in flight holds what is needed: retry when it lands.
    bool pending = false;
    // Frees nothing by itself: the state's buffers return to the model's pool, which gives them back to the host.
    bool evictedState = false;
    // Set only by a memory reclaim that evicted KV; memory returns only with an extent it empties.
    bool evictedKv = false;
  };
  // What one reclaim step gave up: a leaf's or a unit's KV, or else a state's RAM copy.
  struct Victim final {
    bool kv = false;
  };

  // In Victim::key above the block's id. LeafState goes before its leaf, Tail for its units, Unwritten has no copy.
  enum class Unit : uint8_t {
    Extent = 1,
    Reclaim,
    Checkpoint,
    DeadLeaf,
    State,
    Leaf,
    LeafState,
    UsedState,
    UsedLeaf,
    UsedLeafState,
    Tail,
    Unwritten,
  };
  // In this order: superseded history, then points behind the running lanes, except each lane's newest.
  enum class TailRelease : uint8_t { History, BehindLanes };
  // pagesOnly: leaves and the states on them; statesOnly: to free a state's buffers.
  struct WalkScope final {
    ReclaimClass upTo = ReclaimClass::Ordinary;
    bool pagesOnly = false;
    bool statesOnly = false;
  };
  struct TailScan final {
    bool exhausted = false;
    bool pending = false;
  };
  struct WalkCursor final {
    enum class Phase : uint8_t { Checkpoints, DeadLeaves, History, Tails, Unwritten, ByUse, InUse, Done };
    Phase phase = Phase::Checkpoints;
    // First what has or gets a copy, then the running lanes' recovery points, then what is lost for good.
    enum class Pass : uint8_t { NoLoss, Recovery, Lost };
    Pass pass = Pass::NoLoss;
    TailRelease tails = TailRelease::History;
    bool started = false;
    // An older state or demotion waits for a transfer, so newer ones that need a write must wait behind it.
    bool statesHeld = false;
    bool demotionsHeld = false;
    // A resumed walk starts its phase's leaves over.
    bool restartLeaves = false;
    std::optional<CacheEvictionCandidate> state;
    std::optional<CacheEvictionCandidate> leaf;
    std::optional<Unit> last;
    CacheEvictionCandidate lastCandidate{};
  };
  struct WalkUnit final {
    Unit unit = Unit::Checkpoint;
    CacheEvictionCandidate candidate{};
  };
  // For memory, an extent's worth of Full pages; zero for a state's buffers when the host refuses growth.
  struct Shortfall final {
    uint32_t pages = 0;
    kv::PageForm form = kv::PageForm::Full;
  };
  // What a walk may take, and for which need: device bytes, pages of a form in place, or state buffers.
  struct Walk final {
    WalkScope scope;
    ReclaimTiming timing = ReclaimTiming::CanWait;
    // False: only what frees without starting a write.
    bool writes = true;
    bool keepResumePoint = false;
    // The chains it spares: those waiting requests restore, and the one a start's placement reuses.
    const RestoredChains *restored = nullptr;
    const RestoredChains *reused = nullptr;
    // What a transfer in flight must cover for a step without progress to be pending; without it, any transfer will do.
    std::optional<Shortfall> refused;
    bool keepRunway = false;
    uint64_t requestId = 0;
    bool device = false;
    // A device need that lacks pages too: KV may go for pages in place, not only for whole extents.
    bool inPlace = false;
    bool statesAreUnits = false;
    uint32_t pages = 0;
    // A device need's bytes and pages in place; a count may stop once it covers them.
    uint64_t bytes = 0;
    uint32_t inPlacePages = 0;
    kv::PageForm form = kv::PageForm::Full;
    // Free pages of each form that the claim will use; extents are released only past them.
    std::array<uint32_t, kv::kPageForms> keptPages{};
    // Its claim waits for no write.
    bool drops = false;
    [[nodiscard]] bool keepsState(uint64_t block) const {
      const auto in = [&](const RestoredChains *chains) {
        return chains && std::ranges::find(chains->states(), block) != chains->states().end();
      };
      return in(restored) || in(reused);
    }
    // `keeps` is the KV cache's own count of the reasons; a waiting chain whose last block left gives none.
    [[nodiscard]] bool keepsBlock(uint64_t block, KvCache::Keeps keeps) const {
      return (restored && (keeps & KvCache::keepBit(KvCache::Keep::Wanted))) || (reused && reused->holds(block));
    }
    // Whether one empty extent of the form stays; the Index runway always does.
    [[nodiscard]] bool keeps(kv::PageForm form) const noexcept {
      return keepRunway || form == kv::PageForm::Index;
    }
    // Whether an extent of the form may leave memory.
    [[nodiscard]] bool releases(kv::PageForm each, uint32_t freePages, uint32_t extentPages) const noexcept {
      return freePages >= keptPages[static_cast<size_t>(each)] + extentPages;
    }
    // Whether evicting KV of the form can still empty an extent beyond the runway it keeps.
    [[nodiscard]] bool reaches(kv::PageForm each, uint32_t reusable, uint32_t demoting,
                               uint32_t extentPages) const noexcept {
      return uint64_t{demoting} + uint64_t{extentPages} * (keeps(each) ? 2 : 1) <= reusable;
    }
  };
  [[nodiscard]] Walk walkFor(const VictimQuery &query) const;
  // Moves the cursor on to the walk's next unit; changes nothing in the cache.
  [[nodiscard]] std::optional<WalkUnit> nextUnit(const Walk &walk, WalkCursor &cursor, TailScan *tails) const;
  // The same, past the units the walk keeps.
  [[nodiscard]] std::optional<WalkUnit> nextStepUnit(const Walk &walk, WalkCursor &cursor, TailScan *tails = nullptr) const;
  // For a walk over states alone: a cursor past this unit, at the walk's end when the unit is gone.
  [[nodiscard]] WalkCursor cursorAfter(Unit unit, uint64_t block) const;
  // Gives a counting walk the held-back flags a taking walk would have set by the units before the cursor.
  void holdAfter(const Walk &walk, WalkCursor &cursor, const StateCache::Reclaims &states) const;
  [[nodiscard]] bool kept(const WalkUnit &unit, const Walk &walk) const;
  // The state is the resume point or a waiting request will restore it.
  [[nodiscard]] bool certainReuse(uint64_t block) const;
  // Whether the state is superseded and can leave RAM without a write.
  [[nodiscard]] bool freeHistory(uint64_t block, const std::unordered_set<uint64_t> &gone = {}) const;
  // Only where no kept copy lies below within the history spacing. `below`, if given, is copiedBelow()'s answer.
  [[nodiscard]] bool historyWritten(uint64_t block, const std::unordered_set<uint64_t> &gone = {},
                                    const uint64_t *below = nullptr) const;
  // Whether the point's SSD copy stays as it leaves RAM; the answer is the same before and after its release.
  [[nodiscard]] bool copyStays(uint64_t block, const std::unordered_set<uint64_t> &gone = {},
                               const uint64_t *below = nullptr) const;
  // Whether a point whose leaving `writes` keeps its copy. A copy that is already whole always stays.
  [[nodiscard]] bool keptLeaving(uint64_t block, const std::unordered_set<uint64_t> &gone, bool writes,
                                 const uint64_t *below) const;

  [[nodiscard]] bool needsFirstWrite(const Walk &walk, uint64_t id) const;
  // The SSD holds no copy and the release would write none.
  [[nodiscard]] bool lostOnLeaving(uint64_t block) const;
  // Whether History, or else Ordinary, takes it, past a count's RAM copies (`released`), pins (`gone`) and `evicted`.
  [[nodiscard]] bool ordinaryTakes(const Walk &walk, uint64_t block, bool history,
                                   const std::unordered_set<uint64_t> &released = {},
                                   const KvCache::Gone &gone = {},
                                   const std::unordered_set<uint64_t> &evicted = {}) const;
  // A running lane's newest checkpoint, if a reclaim would lose it: it goes after what has a copy, before other losses.
  [[nodiscard]] bool recoveryPoint(uint64_t block) const;
  // 0 where the request's chain does not hold the block.
  [[nodiscard]] size_t depthOnChain(uint64_t requestId, uint64_t block) const;
  [[nodiscard]] WalkCursor::Phase phaseAfter(const Walk &walk, WalkCursor::Phase phase) const;
  using Worth = DiskWorth;
  [[nodiscard]] Worth writeWorth(uint64_t block, const std::unordered_set<uint64_t> &gone = {}) const;
  // Evicted with its copy or demoted; whether that writes, and at what worth. `gone`: states a count released before.
  struct ReleaseMode final {
    bool evict = false;
    bool writes = false;
    Worth worth;
  };
  [[nodiscard]] ReleaseMode releaseMode(uint64_t block, const std::unordered_set<uint64_t> &gone = {},
                                        const uint64_t *below = nullptr) const;
  [[nodiscard]] KvCache::PinRelease pinRelease(uint64_t block, bool evict) const;
  // Past `after`, sharing a window unit this stage can release, after the releases a count made before.
  [[nodiscard]] std::optional<CacheEvictionCandidate>
  nextTailRelease(const Walk &walk, TailRelease stage, const std::optional<CacheEvictionCandidate> &after,
                  const std::unordered_set<uint64_t> &released, const std::unordered_set<uint64_t> &evicted,
                  const KvCache::Gone &gone, bool *waited = nullptr) const;
  // By when their units go: at once, as the `staged` write starts, as later writes start or land. `states`: at once.
  struct ReleasedUnits final {
    std::vector<uint64_t> now;
    std::unordered_set<uint64_t> states;
    std::vector<uint64_t> staged;
    std::vector<uint64_t> written;
  };
  // Simulates the releases in the walk's order until `enough` accepts them, or to the end.
  [[nodiscard]] ReleasedUnits releasedUnits(const Walk &walk, ReclaimClass upTo, uint64_t staged,
                                            const std::function<bool(const ReleasedUnits &)> &enough = {}) const;
  // Every state the cache gives up must leave through here; counted = false for a release no reclaim count foresaw.
  [[nodiscard]] StateEviction releaseState(uint64_t block, bool evict, bool counted = true);
  // The tier's write share is full and a transfer will free it; with a spent budget a walk gives up copies instead.
  [[nodiscard]] bool reclaimWriteBlocked(const Walk &walk) const;
  // Gives up the disk-only points that need this unwritten unit, and so the unit; false if the walk may not take it.
  [[nodiscard]] bool dropUnitPoints(const Walk &walk, uint64_t block);
  // Children before parents.
  [[nodiscard]] std::vector<uint64_t> unitPoints(uint64_t block) const;
  [[nodiscard]] bool unitTakes(const Walk &walk, uint64_t block) const;
  [[nodiscard]] std::vector<uint64_t> unitsKept(const Walk &walk) const;
  [[nodiscard]] std::vector<uint64_t> unitsKeptByRule(const Walk &walk) const;
  // Passed over, freed now or once a write lands. A count names in `staged` the one state the staging buffer takes.
  struct StateReclaim final {
    enum class When : uint8_t { PassedOver, Now, Later };
    When when = When::Now;
    bool write = false;
  };
  [[nodiscard]] StateReclaim stateReclaim(const Walk &walk, uint64_t block, uint64_t staged = 0,
                                          const std::unordered_set<uint64_t> &gone = {}) const;
  // The states, beside those in use, that the walk passes over.
  [[nodiscard]] std::vector<uint64_t> keptStates(const Walk &walk) const;
  // The reasons for which a walk of the class spares chains. Does not cover Walk::reused.
  [[nodiscard]] static KvCache::Keeps keptChains(const Walk &walk, ReclaimClass upTo) noexcept;
  // The states in RAM the walk takes, by how they leave; `staged` is 0 when none can use the staging buffer.
  [[nodiscard]] StateCache::Reclaims walkedStates(const Walk &walk, ReclaimClass upTo) const;
  // What peek() reports for a state; what the walk passes over, or what waits for a write in flight, frees nothing yet.
  [[nodiscard]] engine::Victim victimOf(const Walk &walk, const WalkUnit &unit, uint64_t staged) const;
  // What frees with no write, by the staging buffer at once, and as writes land; then the same for what is in use.
  enum class ReclaimPhase : uint8_t { Now, Written, Later, UsedNow, UsedWritten, UsedLater };
  // Upper bounds; no landing counts twice. Bytes are whole extents and the buffers states return to the pool.
  struct ReclaimReach final {
    struct Amount final {
      uint64_t bytes = 0;
      uint32_t pages = 0;
      uint32_t states = 0;
    };
    Amount now;
    Amount written;
    Amount later;
    [[nodiscard]] const Amount &of(ReclaimPhase phase) const noexcept;
  };
  // With a positive coverageBytes, only the write-ahead decision is valid.
  [[nodiscard]] ReclaimReach reach(const Walk &walk, ReclaimClass upTo, uint64_t coverageBytes = 0) const;
  // One reclaim of the phase; the caller settles what lands.
  [[nodiscard]] FreeResult reclaimStep(const Walk &walk, ReclaimPhase phase);
  // The most one reclaim frees: bytes for a device need, else pages.
  [[nodiscard]] uint64_t stepMost(bool device) const;
  // The most pages, window units included, that taking the unit frees now.
  [[nodiscard]] uint64_t unitMost(const WalkUnit &unit) const;
  [[nodiscard]] Walk phaseWalk(const Walk &walk, ReclaimPhase phase) const;
  // None if it frees nothing. For a phase of what is in use, what `inUse` holds beyond `ordinary`.
  [[nodiscard]] std::optional<engine::Victim> reclaimUnit(const Walk &walk, ReclaimPhase phase,
                                                          const ReclaimReach &ordinary,
                                                          const ReclaimReach *inUse) const;
  // From writes_[firstWrite] on up each chain while the parent's page frees as it lands, until `enough` or no room.
  void demoteChainsAbove(const Walk &walk, size_t firstWrite, const std::function<bool()> &enough);
  // Frees the state's RAM copy, unless the walk passes it over.
  [[nodiscard]] StateEviction reclaimState(const Walk &walk, uint64_t block);
  // The unit went, waits for a transfer in flight, or (neither) stays.
  struct UnitTaken final {
    bool taken = false;
    bool pending = false;
  };
  [[nodiscard]] UnitTaken takeUnit(const Walk &walk, const WalkUnit &unit, ReclaimTiming timing);
  [[nodiscard]] bool returns(const Walk &walk) const noexcept;

  // Takes free pages, leaving `held`; Denied when the pool has too few.
  [[nodiscard]] TokenAdmission admitPages(uint32_t count, std::vector<uint32_t> &pages, kv::PageForm form,
                                          uint32_t held);
  // Whether transfers in flight can cover the walk's shortfall once they land.
  [[nodiscard]] bool returnsInFlight(const Walk &walk, const Shortfall &shortfall) const noexcept;
  // Only the transfers that return something to this walk.
  [[nodiscard]] bool transfersInFlight(const Walk &walk) const noexcept;
  // Whether a write in flight frees a window unit as it lands.
  [[nodiscard]] bool unitsLanding() const noexcept;
  // A copy written ahead frees nothing as it lands; true if this walk's reclaims would then take its block.
  [[nodiscard]] bool copyAheadReturns(const Write &write, const Walk &walk, ReclaimClass upTo) const noexcept;
  [[nodiscard]] bool copyAheadReturns(const Walk &walk) const noexcept;
  // Takes the walk's first unit that goes. `reach`, by form, limits leaves to those that can lead to an empty extent.
  [[nodiscard]] ReclaimResult evictOne(const Walk &walk,
                                       std::optional<std::array<bool, kv::kPageForms>> reach = std::nullopt);
  // The first unit that goes, or none. Sets `waited` when a unit waits for a transfer in flight.
  [[nodiscard]] std::optional<Victim> takeOldest(const Walk &walk,
                                                 std::optional<std::array<bool, kv::kPageForms>> reach, bool &waited);
  // Writes the state the walk's count staged through the idle staging buffer.
  [[nodiscard]] ReclaimResult recycleState(const Walk &walk);
  // Free pages, then leaves, else a state. `demotions` and `fillBefore` were landing when the take began.
  [[nodiscard]] ReclaimResult takeReclaim(const Walk &walk, const std::array<uint32_t, kv::kPageForms> &demotions,
                                          uint64_t fillBefore);
  // Through its disk copy, by a demotion if a state needs it, else by erasing it with the disk copies below.
  [[nodiscard]] LeafReclaim reclaimKvLeaf(const Walk &walk, uint64_t block, ReclaimTiming timing);
  [[nodiscard]] LeafReclaim demoteKv(const Walk &walk, uint64_t block, bool unit = false);
  // Writes the parts into `slot`, which with `into` is the block's present copy; on false they were given back.
  [[nodiscard]] bool startKvWrite(uint64_t block, std::shared_ptr<KvDiskSlot> slot, kv::Components parts, bool into,
                                  WriteClass write, bool unit = false);
  // Must be called for parts acquired and not written, else the copy counts them as taken for ever.
  void giveSlotBack(const std::shared_ptr<KvDiskSlot> &slot, kv::Components parts, bool into);
  // A state restores through its own block and every block above it.
  [[nodiscard]] bool kvNeededByState(uint64_t block) const {
    return states_.contains(block) || kv_.stateBelow(block);
  }
  [[nodiscard]] bool kvNeededByStateInUse(uint64_t block) const {
    return (states_.inUse(block) && states_.contains(block)) || kv_.stateInUseBelow(block);
  }
  // With their states; false, erasing nothing, while one of them is active, in transfer or being written.
  [[nodiscard]] bool dropDiskSubtree(uint64_t block);
  // Pass the blocks children first.
  void dropSubtree(std::span<const uint64_t> subtree, bool counted);
  // Erases what lies below blocks whose read failed, once nothing uses or transfers it.
  void dropPoisoned();
  // Writes the window parts of the points sparse history keeps, and lets go of a point that is done or refused.
  void writeWindowsAhead();
  [[nodiscard]] bool pollTierTransfers();
  // Wakes the requests waiting for the read; a block that could not be read is given up.
  void endRead(uint64_t block, std::span<const uint64_t> waiters, bool restored);
  // Null when the quota has no room and nothing worth less can give way. With `into`, the parts join that copy.
  [[nodiscard]] std::shared_ptr<KvDiskSlot> acquireDiskSlot(kv::Components parts, model::DiskBudget::Draw draw,
                                                            bool inUse, bool ahead = false,
                                                            const std::shared_ptr<KvDiskSlot> &into = {},
                                                            Worth worth = {});
  // By nextDiskReplacement's ranks, then age, among what is worth less than the write; false when none is left.
  [[nodiscard]] bool freeDiskSpace(bool inUse, bool active, bool ahead = false, Worth worth = {});
  enum class DiskVictim : uint8_t { WindowPart, KvCopy, StateCopy, StateOnly, StateInUse };
  static_assert(static_cast<size_t>(DiskVictim::StateInUse) + 1 == std::tuple_size_v<decltype(KvTierSnapshot::quotaGivenUp)>);
  struct DiskReplacement final {
    DiskVictim kind;
    CacheEvictionCandidate at;
  };
  // `refused`: points are left, but none worth less than the write.
  struct DiskChoice final {
    std::optional<DiskReplacement> next;
    bool refused = false;
  };
  [[nodiscard]] DiskChoice nextDiskReplacement(bool inUse, bool active, bool ahead = false, Worth worth = {}) const;
  // Superseded by a deeper state that has an SSD copy itself.
  [[nodiscard]] bool diskHistory(uint64_t block) const;
  // A persistent tier's copy that a restart may need to restore a state at or below the block.
  [[nodiscard]] bool copyUnderState(uint64_t block) const {
    return persistent_ && kvNeededByState(block);
  }
  // The first copy that no lane reads a window part from, of those `next` gives, each after the block named to it.
  template <typename Next> [[nodiscard]] std::optional<CacheEvictionCandidate> unread(const Next &next) const;
  // The oldest such copy that no state needs, and the oldest window part that no state's disk copy needs.
  [[nodiscard]] std::optional<CacheEvictionCandidate> unneededCopy() const;
  [[nodiscard]] std::optional<CacheEvictionCandidate> unneededWindow() const;
  // Evicts from RAM the oldest idle state on a disk leaf, so that the chain's copies can go; false when there is none.
  [[nodiscard]] bool evictStateOnDiskLeaf();
  // Revokes spill commitments, newest first, then gives up idle copies; returns how many copies went.
  uint32_t fitDiskLimit();
  void labelKv(uint64_t block, const std::shared_ptr<KvDiskSlot> &slot, kv::Components parts);
  // The parts a write of the block still needs, and the present copy they join; without `into` they start a new copy.
  static constexpr kv::Components kAnyParts = 0xff;
  struct CopyParts final {
    kv::Components parts = 0;
    std::shared_ptr<KvDiskSlot> into;
  };
  [[nodiscard]] CopyParts copyParts(uint64_t block, kv::Components want = kAnyParts) const;
  template <class Predicate>
  [[nodiscard]] bool anyOnStatePath(uint64_t block, const Predicate &matches) const;
  // No conversation resumes there: one deeper branch supersedes it and no running request needs it.
  [[nodiscard]] bool superseded(uint64_t block, const std::unordered_set<uint64_t> &gone = {}) const;
  [[nodiscard]] bool ordinaryPoint(uint64_t block) const {
    return kv_.contains(block) && states_.ordinary(block);
  }
  // The quota bytes a copy of the block takes once it has the wanted parts.
  [[nodiscard]] uint64_t copyBytes(uint64_t block, kv::Components want = kAnyParts) const;
  // Of the block at `index` in its chain: the base part, on a persistent tier the tail's window parts too.
  [[nodiscard]] kv::Components pointParts(size_t index, size_t blocks) const noexcept;
  // The point persist() is copying: its chain, the blocks landed and the chain's quota bytes, long to walk again.
  struct PersistCursor final {
    uint64_t block = 0;
    std::vector<uint64_t> blocks;
    size_t landed = 0;
    uint64_t bytes = 0;
  };
  // A persistent tier may replace older points for it, a temporary tier gives up no copy.
  [[nodiscard]] bool pointFits(const PersistCursor &point) const;
  void startRestore(uint64_t block);
  // Reads into `pages`, the waiting request's own window unit.
  void startUnitRead(uint64_t block, std::span<const uint32_t> pages, uint64_t requestId);
  // By form, whether evicting the walk's KV may still empty an extent, or give a page the need takes in place.
  [[nodiscard]] std::array<bool, kv::kPageForms> formsInReach(
      const Walk &walk, const std::array<uint32_t, kv::kPageForms> &demoting) const;
  // Whether evicting the leaf frees a page of a form in `reach`, its own or one of a block above it.
  [[nodiscard]] bool leadsToReach(uint64_t block, const std::array<bool, kv::kPageForms> &reach) const;
  // The extents that `landing` more pages complete, beyond the pages and the runway the walk keeps.
  [[nodiscard]] uint32_t landingExtents(const Walk &walk, kv::PageForm form, uint32_t landing) const noexcept;
  // In bytes, of the extents the demotions in flight complete; zero for a walk that cannot wait.
  [[nodiscard]] uint64_t landingFill(const Walk &walk) const noexcept;
  // Beyond their runways; for Index pages it may compact a Full extent empty. Returns the bytes released.
  uint64_t releaseOtherForms(kv::PageForm form);
  // Compacts if none is empty. Progress with zero bytes: the extent became the runway.
  [[nodiscard]] ReclaimResult releaseExtent(const Walk &walk);
  // Empties one extent by moving its pages; pages in transfer stay. False when the free pages cover no extent.
  [[nodiscard]] bool compactExtent(std::optional<kv::PageForm> form = std::nullopt);
  [[nodiscard]] std::vector<uint32_t> pagesInTransfer() const;
  void followMoves(const KvPageMoves &moves);
  // Null while the request has no Index page.
  [[nodiscard]] std::shared_ptr<const model::KvPageSources>
  cutSources(const Request &active) const;

  // A page a request commits quota for is written whole, so it takes a slot with every part.
  [[nodiscard]] uint64_t spillSlotBytes() const { return tier_->slotBytes(parts_); }
  [[nodiscard]] uint64_t heldSlotBytes() const noexcept { return kv_.heldCopyBytes(); }
  // Locks quota for `pages` slots beside `unheld` copies soon held; false, committing nothing, if they do not fit.
  [[nodiscard]] bool commit(Request &active, uint32_t pages, uint32_t unheld = 0);
  // The copy does not count against the quota yet, as no request holds it.
  [[nodiscard]] bool takesQuota(uint64_t block) const;
  // Whether the request holds this block of its chain on the block's own page, and the block has a copy.
  [[nodiscard]] bool holdsCopy(const Request &active, uint32_t index) const;
  // Call when a drawn slot came back unwritten: commits it again, or counts the commitment revoked.
  void recommit(Request &active);
  void returnCommitment(Request &active, uint32_t pages) noexcept;
  void oweCopies(Request &active, std::span<const uint64_t> blocks);
  // False when no request can write any more; true when only this request has no room left.
  [[nodiscard]] bool writeThrough(Request &active, uint32_t &started);
  // Whether the block's page may move to the index form: past the dense pages, allowed by `rule`, and held, by requests
  // that all spill and whose windows have passed it. `converts`: this holder counts as one that spills.
  [[nodiscard]] bool spillable(uint64_t block, const ReleaseRule &rule = {}, const Request *converts = nullptr) const;
  [[nodiscard]] uint32_t writes(WriteClass write) const noexcept;
  // The most pages a reclaim write frees as it lands.
  [[nodiscard]] uint32_t writePages(const Write &write) const;
  // Pages in flight that move to the index form as their copies land.
  [[nodiscard]] uint32_t spillingWrites() const noexcept;
  // Only under --kv-spill always; otherwise a page stays Full until a claim releases it.
  [[nodiscard]] bool spillsOnLanding(const Write &write) const;
  // `freeing`: the demotions started before it, which land first and must include its resident children.
  [[nodiscard]] bool freesOnLanding(uint64_t block, const std::unordered_set<uint64_t> &freeing) const;
  // The blocks whose pages the demotions in flight free as they land.
  [[nodiscard]] std::unordered_set<uint64_t> freeingDemotions() const;
  [[nodiscard]] std::array<uint32_t, kv::kPageForms> demotionPages() const noexcept;
  // In bytes: the whole extents `pages` pages complete beside the free pages and `beside` more.
  [[nodiscard]] uint64_t extentsCompleted(kv::PageForm form, uint32_t pages, uint32_t beside = 0) const noexcept;
  // For these requests' own pages, or for everything in flight without them.
  [[nodiscard]] Returning returningOf(std::optional<std::span<const uint64_t>> requestIds) const;
  // The Spill requests' pages that may move to the index form now, each once, in page order.
  [[nodiscard]] std::vector<uint32_t> landedPages() const;
  // The oldest of this request's, at most `most`.
  [[nodiscard]] std::vector<uint32_t> landedPages(const Request &active, uint32_t most, const ReleaseRule &rule) const;
  // Calls `each` for the request's releasable pages, oldest first, until it returns false; `clean`: the copy landed.
  void forReleasable(const Request &active, const ReleaseRule &rule, const ReleaseCount &count,
                     const std::function<bool(uint32_t index, uint64_t block, bool clean)> &each) const;
  [[nodiscard]] std::vector<uint64_t> holdersAt(uint32_t index, uint64_t block) const;
  // Without `extents` only into free Index pages, and nothing leaves memory; `claimed` free Full pages always stay.
  [[nodiscard]] TokenAdmission moveLandedPages(const std::function<std::vector<uint32_t>()> &landed,
                                               std::optional<SpilledExtents> extents, uint32_t claimed = 0);
  // For an Index page.
  [[nodiscard]] model::KvPageSource sourceOf(uint32_t page) const;
  KvPool &pool_;
  KvTier *tier_;
  // The parts a whole copy has: each of the tier's components.
  kv::Components parts_ = 0;
  // Must exceed the serial of every copy an earlier process labelled.
  uint64_t copySerial_ = 0;
  std::optional<CacheSpillPolicy> spill_;
  bool persistent_;
  std::optional<CacheWindowPolicy> window_;
  uint64_t refusedStates_ = 0;
  mutable uint64_t searchVisits_ = 0;
  // For the states in `gone`, within one count, which is quadratic in the cache's size without it.
  struct SupersededMemo final {
    // Where a search for the next state ended, and the states it passed, so that a later search can go on there.
    struct Walked final {
      uint64_t stop = 0;
      std::vector<uint64_t> passed;
    };
    const std::unordered_set<uint64_t> *gone = nullptr;
    const KvCache::Gone *pinsGone = nullptr;
    std::vector<uint64_t> newlyGone;
    std::unordered_map<uint64_t, bool> answers;
    std::unordered_map<uint64_t, Walked> walked;
    // The states gone and those their searches passed; for all others history_ holds the answer.
    std::unordered_set<uint64_t> passed;
    // The states whose RAM copy the count took while their disk copies stay.
    std::unordered_set<uint64_t> demoted;
    // Both stay valid for the whole count.
    std::unordered_map<uint64_t, bool> chainLanded;
    std::unordered_map<uint64_t, bool> tailLanded;
    std::unordered_map<uint64_t, uint64_t> copied;
  };
  [[nodiscard]] bool countDemoted(uint64_t block) const {
    return supersededMemo_ && supersededMemo_->demoted.contains(block);
  }
  // Drops the answers that the states added to `gone` since the last call may have changed.
  void followGone(SupersededMemo &memo, const std::unordered_set<uint64_t> &gone) const;
  // The base part of every block of the chain is on disk.
  [[nodiscard]] bool chainLanded(uint64_t block) const;
  [[nodiscard]] bool stateBelow(uint64_t block, const std::unordered_set<uint64_t> &gone) const;
  // An ordinary state at which every search of superseded() ends; a reply's does not, as its answer reads those below.
  [[nodiscard]] bool stopsSearch(uint64_t block, const std::unordered_set<uint64_t> &gone) const;
  mutable SupersededMemo *supersededMemo_ = nullptr;
  bool countsBounded_ = true;
  bool checkAnswers_ = false;
  void checkKept() const;
  // Where a take may go on after its last step instead of from the head.
  struct WalkResume final {
    std::optional<std::array<bool, kv::kPageForms>> reach;
    WalkCursor cursor;
    uint64_t parent = 0;
    size_t states = 0;
    uint64_t disk = 0;
    TailScan tails{};
  };
  std::optional<WalkResume> resume_;
  // The pages a take may still free within its unit's count.
  std::optional<uint64_t> stepBudget_;
  // Later steps of a device need in place keep the pages they free: no count bounded their bytes.
  bool keepsExtents_ = false;
  // Counts the calls that may change what the SSD holds or start a write.
  uint64_t diskCalls_ = 0;
  // Installs a memo unless one is held already; the cache must not change while it lives.
  struct MemoScope final {
    const Cache &cache;
    SupersededMemo memo;
    bool owns;
    explicit MemoScope(const Cache &owner) : cache(owner), owns(!owner.supersededMemo_) {
      if (owns)
        cache.supersededMemo_ = &memo;
    }
    ~MemoScope() {
      if (owns)
        cache.supersededMemo_ = nullptr;
    }
    MemoScope(const MemoScope &) = delete;
    MemoScope &operator=(const MemoScope &) = delete;
  };
  [[nodiscard]] bool supersededNow(uint64_t block, const std::unordered_set<uint64_t> &gone) const;
  // superseded() with none gone, until dropKept(). An unrendered reply's end is never kept: blocks beside it decide.
  mutable std::unordered_map<uint64_t, bool> history_;
  // The nearest point below the block, within the history spacing, whose copy stays; 0 for none.
  [[nodiscard]] uint64_t copiedBelow(uint64_t block, const std::unordered_set<uint64_t> &gone = {}) const;
  // Deepest ordinary state on `block`'s chain within `limit` pages of `block` (including `block` if `inclusive`).
  [[nodiscard]] uint64_t ordinaryAbove(uint64_t block, uint32_t limit, bool inclusive) const;
  void dropKept() const;
  [[nodiscard]] bool keptHistory(uint64_t block) const;
  // A reply's end that no later prompt has rendered through.
  [[nodiscard]] bool unrenderedReply(uint64_t block, const std::unordered_set<uint64_t> &gone) const;
  uint64_t unitsReleased_ = 0;
  // In this take the quota gave up a state or a copy a state needs. States this turns into history may leave uncounted.
  bool quotaGaveUpState_ = false;
  // Points whose tail's window parts are still to be written; each is kept until they land or the tier refuses one.
  std::unordered_set<uint64_t> windowsAhead_;
  // Milestone checkpoint currently offloading before its successor is published; priced as superseded history.
  uint64_t retiringMilestone_ = 0;
  uint32_t sparseHistoryTokens_ = kSparseHistoryTokens;
  CacheAdoption adoption_;
  std::shared_ptr<model::DiskBudget> diskBudget_;
  // A copy ahead found the quota full, and none has found room since.
  bool quotaFullAhead_ = false;
  // The last write was refused because everything left was worth at least as much.
  bool quotaRefused_ = false;
  // Blocks whose copy went while their page stayed, until written again.
  std::unordered_set<uint64_t> copiesGivenUp_;
  std::vector<uint64_t> brokenCopies_;
  std::function<void()> diskMeasure_;
  std::function<bool()> diskFullReportWaits_;
  CacheRecency recency_;
  uint64_t idleSince_ = 0;
  KvCache kv_;
  StateCache states_;
  std::unordered_map<uint64_t, Request> requests_;
  RestoredChains wanted_;
  std::vector<UnitRead> unitReads_;
  std::vector<Write> writes_;
  // The length of writes_ by class; keep it in step with writes_.
  std::array<uint32_t, 3> writeCounts_{};
  PersistCursor persisting_;
  // Set when a write found the volume full, until the active KV limit has room for another slot.
  bool writeThroughPaused_ = false;
  uint64_t spillSequence_ = 0;
  // Restores start in id order, parents first, so that a cancellation strands no parent.
  std::map<uint64_t, Restore> restores_;
  // Blocks whose read failed, until they have left.
  std::vector<uint64_t> poisoned_;
  KvTierSnapshot kvTier_;
  KvSpillSnapshot spilled_;
  model::LatencyHistogram restoreLatency_;
  CacheLookupSnapshot lookup_;
  double extentCompactMaxMilliseconds_ = 0.0;
  std::function<void()> completionNotifier_;
};

} // namespace splash::engine
