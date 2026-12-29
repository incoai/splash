#pragma once

#include "engine/CacheRecency.hpp"
#include "engine/KvPool.hpp"
#include "model/KvTier.hpp"
#include "engine/RecencyOrder.hpp"
#include "engine/Types.hpp"
#include "model/Model.hpp"
#include "ops/PagedKv.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace splash::engine {

struct BlockIdentity final {
  uint64_t lo = 0;
  uint64_t hi = 0;

  bool operator==(const BlockIdentity &) const = default;
};

// The spans must be sorted by offset and disjoint.
[[nodiscard]] BlockIdentity
blockImageIdentity(uint64_t blockBegin, uint32_t blockTokens,
                   std::span<const ImageSpan> spans) noexcept;
// Beside its parent and tokens. A persistent tier records it: a change needs a new kPersistentCacheFormat.
[[nodiscard]] BlockIdentity blockIdentity(uint64_t blockBegin, uint32_t blockTokens,
                                          std::span<const ImageSpan> spans,
                                          CacheSalt salt) noexcept;

// KV blocks matched through their parents; resident ones form a subtree at the root. Owns one reference a page.
class KvCache final {
public:
  static constexpr uint32_t pageTokens = kv::kPageTokens;
  static constexpr uint32_t noPage = kv::kAbsentPage;

  struct BlockMatch {
    uint64_t id = 0;
    uint32_t physicalPage = noPage;
    uint64_t indexHash = 0;
  };

  // Filling: a restore, whose bytes are not valid until it lands. Draining: a write, whose bytes are final.
  enum class Transfer : uint8_t { None, Filling, Draining };

  // Root first; noPage marks a disk-only block.
  struct Chain final {
    std::vector<uint64_t> blocks;
    std::vector<uint32_t> pages;
  };

  // With `spill`, a request's page holds its block; with a window, a state holds the windowPages blocks up to its own.
  KvCache(KvPool &pool, CacheRecency &recency, bool spill = false, bool persistent = false,
          uint32_t windowPages = 0, uint32_t unitPages = 0)
      : pool_(pool), recency_(recency), spill_(spill), persistent_(persistent), windowPages_(windowPages),
        unitPages_(unitPages), blockOnPage_(pool.pageCount()) {
    blocks_.reserve(pool.pageCount());
    index_.reserve(pool.pageCount());
    pool_.observeActivity([this](uint32_t page) { pageActivity(page); });
  }
  KvCache(const KvCache &) = delete;
  KvCache &operator=(const KvCache &) = delete;
  ~KvCache() noexcept;

  [[nodiscard]] std::optional<BlockMatch> find(uint64_t parentBlock,
                                               std::span<const uint32_t> tokens,
                                               BlockIdentity identity) const;
  // find() with the parent's indexHash supplied (0 when parentBlock is 0):
  // the caller that just matched the parent threads its BlockMatch hash
  // through, saving a hash-map find of the parent per probed block. The
  // hash must be the parent's; a wrong one can miss but cannot return a
  // different key (equality still checks parent, identity and tokens).
  [[nodiscard]] std::optional<BlockMatch> find(uint64_t parentBlock,
                                               std::span<const uint32_t> tokens,
                                               BlockIdentity identity,
                                               uint64_t parentIndexHash) const;
  [[nodiscard]] uint64_t parent(uint64_t blockId) const { return block(blockId).parent; }
  // Returns the existing page unless a restore fills it; a disk-only block, or with a window a still one, the writer's.
  [[nodiscard]] BlockMatch insert(uint64_t parentBlock,
                                  std::span<const uint32_t> tokens,
                                  uint32_t physicalPage,
                                  BlockIdentity identity,
                                  std::span<const uint32_t> window = {});
  // From an earlier process, parents before children. False, taking nothing, when another block has the key.
  [[nodiscard]] bool adoptDiskBlock(uint64_t blockId, uint64_t parentBlock,
                                    std::span<const uint32_t> tokens, BlockIdentity identity,
                                    std::shared_ptr<model::KvDiskSlot> slot, uint64_t lastUsed);
  // New ids follow this one, which an earlier process recorded.
  void continueIdsAfter(uint64_t blockId) noexcept;
  // What a persistent tier records with a block's copy.
  struct Key final {
    uint64_t parent = 0;
    std::span<const uint32_t> tokens;
    BlockIdentity identity;
  };
  [[nodiscard]] Key key(uint64_t blockId) const;
  [[nodiscard]] uint64_t lastUsed(uint64_t blockId) const { return block(blockId).lastUsed; }
  [[nodiscard]] Transfer transfer(uint64_t blockId) const { return block(blockId).transfer; }
  [[nodiscard]] std::vector<uint64_t> children(uint64_t blockId) const;
  // The same one by one, 0 past the last.
  [[nodiscard]] uint64_t firstChild(uint64_t blockId) const { return block(blockId).firstChild; }
  [[nodiscard]] uint64_t nextSibling(uint64_t blockId) const { return block(blockId).nextSibling; }

  void retainActive(uint64_t blockId);
  void releaseActive(uint64_t blockId) noexcept;
  // While a request holds a page, neither quota nor memory reclaim takes its block or the copy of its K/V.
  void holdPage(uint32_t page);
  void unholdPage(uint32_t page);
  [[nodiscard]] bool held(uint64_t blockId) const { return block(blockId).held; }
  // Quota taken by the copies of held blocks' own K/V, each counted once.
  [[nodiscard]] uint64_t heldCopyBytes() const noexcept { return heldCopyBytes_; }
  // Called as a block gains or loses a copy of its own K/V; erasing a block calls nothing.
  using CopyChanged = std::function<void(uint64_t blockId, uint32_t depth, uint32_t page, bool copied)>;
  void onCopyChanged(CopyChanged changed) { copyChanged_ = std::move(changed); }
  void touch(uint64_t blockId) noexcept;
  // Makes the chain's disk copies the newest, root first; memory's order does not change.
  void refreshCopies(std::span<const uint64_t> chain) noexcept;
  // What can outdate Cache's answers: a search of history, a block's state, a copy. Past this many it drops all.
  static constexpr size_t kHistoryChanges = 65536;
  enum class Change : uint8_t { Search, State, Copy };
  struct HistoryChange final {
    uint64_t block;
    Change change;
  };
  void historyChanged(uint64_t blockId, Change change = Change::Search) const noexcept {
    if (historyChanges_.size() < kHistoryChanges)
      historyChanges_.push_back({blockId, change});
    else
      historyOverflow_ = true;
  }
  [[nodiscard]] bool historyUnchanged() const noexcept { return historyChanges_.empty() && !historyOverflow_; }
  // The changes since the last call; `overflow` tells whether some went unrecorded.
  [[nodiscard]] std::vector<HistoryChange> takeHistoryChanges(bool &overflow) const noexcept {
    overflow = std::exchange(historyOverflow_, false);
    return std::exchange(historyChanges_, {});
  }

  [[nodiscard]] Chain chain(uint64_t blockId) const;
  [[nodiscard]] bool contains(uint64_t blockId) const noexcept;
  // In the graph and not poisoned, so that find() can return it.
  [[nodiscard]] bool matchable(uint64_t blockId) const noexcept;
  [[nodiscard]] uint32_t chainLength(uint64_t blockId) const { return block(blockId).depth; }
  [[nodiscard]] uint64_t generation() const noexcept { return generation_; }

  // A block in transfer is neither evicted nor dropped until the transfer is cleared.
  struct LookupFacts final {
    uint32_t page = noPage;
    bool heldReply = false;
    bool hadState = false;
  };
  [[nodiscard]] LookupFacts lookupFacts(uint64_t blockId) const;
  [[nodiscard]] uint32_t page(uint64_t blockId) const { return block(blockId).page; }
  // The pages beside the base page for the window's K/V, all of them or none; pages() puts the base page first.
  [[nodiscard]] std::span<const uint32_t> window(uint64_t blockId) const { return block(blockId).window; }
  [[nodiscard]] std::vector<uint32_t> pages(uint64_t blockId) const;
  [[nodiscard]] uint32_t blockPages() const noexcept { return 1 + unitPages_; }
  [[nodiscard]] uint32_t unitPages() const noexcept { return unitPages_; }
  // 0 for a disk-only block.
  [[nodiscard]] uint32_t pagesHeld(uint64_t blockId) const {
    const Block &entry = block(blockId);
    return entry.page == noPage ? 0 : 1 + static_cast<uint32_t>(entry.window.size());
  }
  [[nodiscard]] bool holdsUnit(uint64_t blockId) const { return !block(blockId).window.empty(); }
  // The block whose base or window page this is; 0 for none.
  [[nodiscard]] uint64_t blockOn(uint32_t page) const { return blockOnPage_.at(page); }
  [[nodiscard]] std::shared_ptr<model::KvDiskSlot> slot(uint64_t blockId) const { return block(blockId).slot; }
  // A copy of the block's own K/V, with a part for each unit it holds; a copy of another command's does not count.
  [[nodiscard]] bool kvCopied(uint64_t blockId) const;
  // The parts its pages hold, and whether its copy, whoever computed it, has them all.
  [[nodiscard]] kv::Components heldParts(uint64_t blockId) const { return heldParts(block(blockId)); }
  [[nodiscard]] bool copyHoldsPages(uint64_t blockId) const { return copyHoldsPages(block(blockId)); }
  // Its copy holds its own K/V, not another command's.
  [[nodiscard]] bool ownCopy(uint64_t blockId) const { return block(blockId).slot && !block(blockId).foreignCopy; }
  // The serial that a persistent tier labels the copy's parts with; a part added later keeps it.
  [[nodiscard]] uint64_t copySerial(uint64_t blockId) const { return block(blockId).copySerial; }
  void setCopySerial(uint64_t blockId, uint64_t serial) { block(blockId).copySerial = serial; }
  [[nodiscard]] bool hasDiskChildren(uint64_t blockId) const;
  // StateCache counts each state in and out: a state restores through the KV of its own block and all blocks above.
  void countState(uint64_t blockId, bool added, bool inUse);
  // The nearest ancestor with a state, at most `limit` blocks above a block that has one, or 0.
  [[nodiscard]] uint64_t previousState(uint64_t id, uint32_t limit) const;
  // The states whose tails hold the block; one with copies in both tiers counts once.
  [[nodiscard]] std::span<const uint64_t> tailOwners(uint64_t id) const { return block(id).owners; }
  [[nodiscard]] bool hasTailUnit(uint64_t id, bool behind) const {
    const Block &entry = block(id);
    return behind ? entry.behindUnits != 0 : entry.tailUnits != 0;
  }
  // A block that comes to need its window unit takes it from `units`; one that no longer does gives it up.
  using TailUnits = std::vector<std::pair<uint64_t, std::vector<uint32_t>>>;
  void countRamState(uint64_t blockId, bool added, const TailUnits &units = {}) noexcept;
  // Until its state is published, so that no unit the state needs goes before.
  void holdTail(uint64_t blockId, bool added, const TailUnits &units = {}) noexcept;
  // Units that lose their last pin stay: making room for a write can unpin a block the new state pins a moment later.
  class DeferredReleases final {
  public:
    explicit DeferredReleases(KvCache &kv) noexcept : kv_(kv) { kv_.deferring_ = true; }
    ~DeferredReleases();
    DeferredReleases(const DeferredReleases &) = delete;
    DeferredReleases &operator=(const DeferredReleases &) = delete;

  private:
    KvCache &kv_;
  };
  // While it lives, disk candidates pass over the block whose copy is being extended: taking it would free nothing.
  class PassOver final {
  public:
    PassOver(KvCache &kv, uint64_t block) noexcept : kv_(kv) { kv_.passOver_ = block; }
    ~PassOver() { kv_.passOver_ = 0; }
    PassOver(const PassOver &) = delete;
    PassOver &operator=(const PassOver &) = delete;

  private:
    KvCache &kv_;
  };
  // The tail's pins that go: its RAM copy's, its disk copy's, or the first through a write, which adds a disk copy's.
  struct PinRelease final {
    bool ram = false;
    bool disk = false;
    bool written = false;
  };
  // Per block, what earlier releases of the sequence did: memory pins taken, and disk pins added less those taken.
  using Gone = std::unordered_map<uint64_t, std::pair<uint32_t, int32_t>>;
  // The tail blocks whose units go now, once their window parts are written, or as a write lands.
  struct Freed final {
    std::vector<uint64_t> now;
    std::vector<uint64_t> written;
    std::vector<uint64_t> landing;
  };
  [[nodiscard]] Freed freedBy(uint64_t stateBlock, Gone &gone, PinRelease release) const;
  // How many of each one more release frees after those of `gone`.
  struct FreedCounts final {
    uint32_t now = 0;
    uint32_t written = 0;
    uint32_t landing = 0;
  };
  [[nodiscard]] FreedCounts freedCounts(uint64_t stateBlock, PinRelease release, const Gone *gone = nullptr) const;
  // Units that went free at once when their last pin left.
  [[nodiscard]] uint64_t unitsFreed() const noexcept { return unitsFreed_; }
  void countStateInUse(uint64_t blockId, bool added) noexcept;
  // StateCache counts a state's disk copy in at the first attempt of its write, and out when it goes.
  void countDiskState(uint64_t blockId, bool added, const TailUnits &units = {}) noexcept;
  // Without a state below, the disk-only blocks below are never read again.
  [[nodiscard]] bool stateBelow(uint64_t blockId) const { return block(blockId).statesBelow > 0; }
  [[nodiscard]] uint32_t statesBelow(uint64_t blockId) const { return block(blockId).statesBelow; }
  [[nodiscard]] bool stateInUseBelow(uint64_t blockId) const { return block(blockId).statesInUseBelow > 0; }
  void noteState(uint64_t blockId) { block(blockId).hadState = true; }
  [[nodiscard]] bool hadState(uint64_t blockId) const { return block(blockId).hadState; }
  // Marks a block that a reply's decode published: a prompt that matches it renders that reply back.
  void noteReply(uint64_t blockId);
  [[nodiscard]] bool heldReply(uint64_t blockId) const { return block(blockId).heldReply; }
  void noteHead(uint64_t blockId) {
    block(blockId).head = true;
    historyChanged(blockId);
  }
  // The block in which a reply starts: a prompt that renders the reply differently parts from it here.
  void noteReplyStart(uint64_t blockId, uint32_t promptTokens) {
    block(blockId).replyStart = static_cast<uint8_t>(promptTokens);
    historyChanged(blockId);
  }
  [[nodiscard]] uint32_t replyStart(uint64_t blockId) const { return block(blockId).replyStart; }
  [[nodiscard]] bool head(uint64_t blockId) const { return block(blockId).head; }
  // The states whose tails hold the block: windowPins counts those with a RAM copy, copyPins those with a disk copy.
  [[nodiscard]] uint32_t windowPins(uint64_t blockId) const { return block(blockId).windowPins; }
  [[nodiscard]] uint32_t copyPins(uint64_t blockId) const { return block(blockId).copyPins; }
  [[nodiscard]] bool windowCopied(uint64_t blockId) const { return windowCopied(block(blockId)); }
  // Only disk states whose window part is not written still hold its unit; a reclaim frees it by writing that part.
  [[nodiscard]] bool unwrittenUnit(uint64_t blockId) const { return unwrittenUnit(block(blockId)); }
  // Its unit leaves as a write lands, or once one is written.
  [[nodiscard]] bool unitLeaving(uint64_t blockId) const { return unitLeaving(block(blockId)); }
  // The oldest such block after `after`, 0 for the first.
  [[nodiscard]] std::optional<CacheEvictionCandidate> unwrittenUnitCandidate(uint64_t after) const;
  // The oldest block whose window part on disk no state needs; a full quota gives that up first.
  [[nodiscard]] std::optional<CacheEvictionCandidate> unneededWindowCandidate(uint64_t after) const;
  // Call it when the tier gave up a part of the block's copy.
  void partGivenUp(uint64_t blockId);
  // Why a page stays during a reclaim, and the blocks above it. A page a request holds passes on Busy alone.
  enum class Keep : uint8_t {
    Busy,        // used, held by a request, being filled, or a poisoned leaf
    Moving,      // a write drains it; a reclaim reaches it once the write lands
    Uncopied,    // a state needs its K/V, which has no copy yet
    Writer,      // the state here has only a RAM copy, which leaves through a write
    UsedWriter,  // the same for a state in use
    Used,        // the state here is in use
    Wanted,      // a chain that a waiting request restores ends here
    ResumePoint
  };
  static constexpr size_t kKeeps = 8;
  using Keeps = uint8_t;
  [[nodiscard]] static constexpr Keeps keepBit(Keep keep) noexcept {
    return static_cast<Keeps>(1u << static_cast<unsigned>(keep));
  }
  // The reasons a reclaim keeps a chain for.
  static constexpr Keeps kChainKeeps =
      static_cast<Keeps>(1u << static_cast<unsigned>(Keep::Used) | 1u << static_cast<unsigned>(Keep::Wanted) |
                         1u << static_cast<unsigned>(Keep::ResumePoint));
  // The reasons that go when the state leaves RAM; a state gives at most one of them.
  static constexpr Keeps kLeavingKeeps = static_cast<Keeps>(
      1u << static_cast<unsigned>(Keep::Moving) | 1u << static_cast<unsigned>(Keep::Writer) |
      1u << static_cast<unsigned>(Keep::UsedWriter));
  // What the state at a block asks of the KV it restores through.
  struct StateMarks final {
    Keeps keeps = 0;
    bool needed = false;    // set but for a reclaimable RAM copy that has no disk copy
    bool candidate = false; // a RAM copy that a reclaim may take
    friend bool operator==(const StateMarks &, const StateMarks &) = default;
  };
  // Called by StateCache as the marks change. `inRam`: the state has a RAM copy, so the block must be resident.
  void setStateMarks(uint64_t blockId, StateMarks state, bool inRam) noexcept;
  // The reasons at or below this block.
  [[nodiscard]] Keeps keeps(uint64_t blockId) const { return block(blockId).keeps; }
  // Called by Cache for each chain that a waiting request restores; blockId is its last block.
  void countWanted(uint64_t blockId, bool added) noexcept;
  // Called by StateCache; 0 for none.
  void moveResumePoint(uint64_t from, uint64_t to) noexcept;
  struct ReachQuery final {
    Keeps mask = 0;                         // the reasons that leave a page in place, Busy among them
    std::span<const uint64_t> kept{};       // the states whose chains stay
    std::span<const uint64_t> unwaited{};   // the writes no reclaim waits for: nothing above one is reached
    std::span<const uint64_t> dropped{};    // the states that leave first, each with its own reason
    uint64_t written = 0;                   // then the state whose write frees its RAM and needs its chain; 0 for none
    std::span<const uint64_t> released{};   // units that free now, whatever keeps their pages
    std::span<const uint64_t> toWrite{};    // units that free once their window parts are written
    std::span<const uint64_t> staged{};     // units that free once `written` left RAM
    std::span<const uint64_t> unitsKept{};  // unwritten units that stay
    bool writable = true;                   // the tier takes writes, by which an unwritten unit leaves
  };
  // Pages by form, a block's unit with its base page.
  struct PageReach final {
    std::array<uint32_t, kv::kPageForms> now{};        // free now
    std::array<uint32_t, kv::kPageForms> written{};    // free too once `written` left RAM
    std::array<uint32_t, kv::kPageForms> reachable{};  // all a reclaim reaches, now or as writes land
    uint32_t candidates = 0;                           // the RAM copies a reclaim may take at the blocks that free now
    std::unordered_set<uint64_t> freed;                // the blocks only `dropped` frees
    friend bool operator==(const PageReach &, const PageReach &) = default;
  };
  [[nodiscard]] PageReach pageReach(const ReachQuery &query) const;
  // Tests: pageReach also counts by its rule, block by block, and throws std::logic_error on a difference.
  void checkReaches() noexcept { checkReaches_ = true; }
  // Pages that no request holds and no transfer moves, on the chains that these reasons keep.
  [[nodiscard]] std::array<uint32_t, kv::kPageForms> keptPages(Keeps chains) const;
  // Blocks that the counts above have visited, a measure of their work.
  [[nodiscard]] uint64_t reachVisits() const noexcept { return reachVisits_; }
  // No resident children, users or holders: its page can go once no transfer moves it.
  [[nodiscard]] bool residentLeaf(uint64_t blockId) const;
  // The same, but for resident children that may still leave.
  [[nodiscard]] bool leafOnceChildrenLeave(uint64_t blockId) const;
  // One transfer at a time; None ends it.
  void setTransfer(uint64_t blockId, Transfer transfer);
  // Null drops the copy, which only a block whose page holds its K/V may do; a disk-only block is erased instead.
  void setSlot(uint64_t blockId, std::shared_ptr<model::KvDiskSlot> slot);
  // Only for a resident leaf that has a disk copy.
  void dropPage(uint64_t blockId);
  // For a disk-only block whose parent is resident; the content follows, by restore or from a writer.
  void adoptPage(uint64_t blockId, uint32_t page, std::span<const uint32_t> window = {});
  // Follows pages that the pool moved, within their form or to another one.
  void followPages(const KvPageMoves &moves) noexcept;
  // Abandons an unsubmitted restore at an unused leaf, keeping its disk copy.
  [[nodiscard]] bool abandonRestore(uint64_t blockId);
  // After a failed restore or read: the block matches nothing any more, and leaves once nothing refers to it.
  void poison(uint64_t blockId);
  // Does nothing unless the block is poisoned and nothing refers to it.
  void erasePoisonedLeaf(uint64_t blockId) noexcept;

  // What restores through a resident leaf, which decides when a reclaim takes it.
  struct LeafKind final {
    bool dead = false;       // no state at it or below; the other flags then mean nothing
    bool inUse = false;      // a state in use is at it or below
    bool stateInRam = false; // the state at the leaf has a RAM copy, which goes before the leaf
    bool copied = false;     // its page can go without a write
    friend bool operator==(const LeafKind &, const LeafKind &) = default;
  };
  // The leaves a walk goes over: the dead ones, or those that a state restores through, in use or not.
  struct LeafWalk final {
    bool dead = false;
    bool inUse = false;
    bool withStateInRam = false;
    bool copiedOnly = false;
  };
  // The oldest of those leaves after `after`, 0 for the first.
  [[nodiscard]] std::optional<CacheEvictionCandidate> leafCandidate(const LeafWalk &walk, uint64_t after) const;
  [[nodiscard]] uint64_t leafVisits() const noexcept { return leafVisits_; }
  // With `duplicate` a resident block's redundant one, else a disk-only leaf's; `after` continues the scan.
  [[nodiscard]] std::optional<CacheEvictionCandidate>
  diskCandidate(bool duplicate, uint64_t after = 0) const;
  // The oldest disk copy that no request reads and no state needs.
  [[nodiscard]] std::optional<CacheEvictionCandidate> unneededCopy(uint64_t after = 0) const {
    return passing(unneeded_, after, true);
  }
  // The blocks below a block, children first; empty when one of them is in transfer or active.
  [[nodiscard]] std::vector<uint64_t> subtree(uint64_t blockId) const;
  // Only for a block without children, users, holders or transfer. The caller first removes any state at it.
  void erase(uint64_t blockId);

  [[nodiscard]] uint32_t diskBlocks() const noexcept { return diskBlocks_; }
  [[nodiscard]] uint64_t diskBytes() const noexcept { return diskBytes_; }
  // Spilled blocks, whose page holds only their index.
  [[nodiscard]] uint32_t indexBlocks() const noexcept { return indexBlocks_; }
  [[nodiscard]] uint64_t rewrites() const noexcept { return rewrites_; }
  [[nodiscard]] uint64_t upgrades() const noexcept { return upgrades_; }
  // Blocks that a state's tail holds, and those that hold a window unit.
  [[nodiscard]] uint32_t pinnedBlocks() const noexcept { return pinnedBlocks_; }
  [[nodiscard]] uint32_t windowUnits() const noexcept { return windowUnits_; }
  // What the cache was told of a block.
  struct Marks final {
    StateMarks state;
    bool stateInRam = false;
    uint32_t wanted = 0;
    bool resumePoint = false;
    friend bool operator==(const Marks &, const Marks &) = default;
  };
  // Tests, between commands. The callbacks give a block's expected disk state, marks and leaf kind.
  void checkInvariants(const std::function<bool(uint64_t blockId)> &stateOnDisk = {},
                       const std::function<Marks(uint64_t blockId)> &marks = {},
                       const std::function<LeafKind(uint64_t blockId)> &walkKind = {}) const;

private:
  static constexpr uint16_t noCount = std::numeric_limits<uint16_t>::max();
  struct Block {
    uint64_t id = 0;
    uint64_t parent = 0;
    // Links, so that insert and erase take constant time and subtree() never scans the whole cache.
    uint64_t firstChild = 0;
    uint64_t previousSibling = 0;
    uint64_t nextSibling = 0;
    uint64_t indexHash = 0;
    std::array<uint32_t, pageTokens> tokens{};
    BlockIdentity identity;
    uint32_t page = noPage;
    std::vector<uint32_t> window;
    std::shared_ptr<model::KvDiskSlot> slot;
    // Of its copy, as noteCopy() last found them: the quota it takes and the parts it has.
    uint64_t copyBytes = 0;
    kv::Components copyParts = 0;
    uint64_t copySerial = 0;
    uint32_t children = 0;
    uint32_t residentChildren = 0;
    uint32_t statesHere = 0;
    mutable uint64_t previous = 0;
    mutable uint32_t without = 0;  // with `previous` 0, how many blocks above are known to have none
    uint32_t statesBelow = 0;
    uint32_t statesInUseBelow = 0;
    uint32_t activeUsers = 0;
    uint32_t depth = 0;
    uint64_t lastUsed = 0;
    // The last use through a request's chain, which orders the disk copies; lastUsed orders memory.
    uint64_t copyUsed = 0;
    Transfer transfer = Transfer::None;
    // The page's form, kept here so that reindex reads no pool state.
    kv::PageForm form = kv::PageForm::Full;
    bool held = false;
    bool copied = false;
    // Its copy holds K/V from another command than its page.
    bool foreignCopy = false;
    bool poisoned = false;
    bool hadState = false;
    bool heldReply = false;
    bool head = false;
    uint8_t replyStart = 0;
    // The states with a RAM copy (or a publication's hold), and those with a disk copy, whose tails hold the block.
    uint32_t windowPins = 0;
    uint32_t copyPins = 0;
    // Publications that hold the tail of a state at this block.
    uint32_t tailHolds = 0;
    std::vector<uint64_t> owners;
    // At a state's block: its tail's units, those on pages in use, and whether its own counts for its owners.
    uint32_t tailUnits = 0, behindUnits = 0;
    bool countedUnit = false, countedBehind = false;
    // In leaves_ while a resident leaf.
    RecencyOrder::Node ramNode = RecencyOrder::allocate();
    mutable uint32_t reachPassed = 0, reachOut = 0, reachNow = 0, reachWritten = 0;
    RecencyOrder::Node diskNode;
    RecencyOrder::Node unneededNode;
    // In one of two orders: a window part cannot wait for its write and be on disk already.
    RecencyOrder::Node windowNode;
    // Input and results of reasons(). The child counts stay current while the page is held, so a release needs no scan.
    StateMarks state;
    // Not a reason to stay: it places a resident leaf.
    bool stateInRam = false;
    uint32_t wanted = 0;
    bool resumePoint = false;
    Keeps keepsHere = 0;
    Keeps keeps = 0;
    bool needed = false;
    uint32_t neededChildren = 0;
    std::array<uint32_t, kKeeps> keepChildren{};
    uint16_t counted = noCount;
    // Index into candidateCounts_; noCount for none.
    uint16_t candidateCounted = noCount;
    // Index into unwrittenCounts_; noCount for none.
    uint16_t unwrittenCounted = noCount;
  };
  [[nodiscard]] static constexpr uint16_t keepCount(kv::PageForm form, bool unit, Keeps keeps, bool idle) noexcept {
    return static_cast<uint16_t>((static_cast<unsigned>(form) << (kKeeps + 2)) | (unit ? 1u << (kKeeps + 1) : 0u) |
                                 (unsigned{keeps} << 1) | (idle ? 1u : 0u));
  }
  // The reasons at the block, those passed to its parent, and its indices into the counts.
  struct Reasons final {
    Keeps here = 0;
    Keeps keeps = 0;
    bool needed = false;
    uint16_t counted = noCount;
    uint16_t candidate = noCount;
  };
  [[nodiscard]] Reasons reasons(const Block &entry, const std::array<uint32_t, kKeeps> &children,
                                uint32_t neededChildren) const noexcept;
  // Adds the release to the pins `goneAt` gives of each block; `visit` gets each freed one: 0 now, 1 written, 2 lands.
  template <typename GoneAt, typename Visit>
  void freedWalk(uint64_t stateBlock, PinRelease release, GoneAt &&goneAt, Visit &&visit) const;

  struct Orders final {
    std::optional<size_t> leaf;
    bool duplicate = false;
    bool diskLeaf = false;
    bool unneeded = false;
    bool unwritten = false;
    bool unneededWindow = false;
  };

  [[nodiscard]] Block &insertBlock(uint64_t id, const Block *above, std::span<const uint32_t> tokens,
                                   BlockIdentity identity, uint32_t page = noPage);
  void linkParent(Block &child, Block *above);
  [[nodiscard]] Block &block(uint64_t blockId);
  [[nodiscard]] const Block &block(uint64_t blockId) const;
  // One order for the dead leaves, and one per combination of the other flags.
  static constexpr size_t kLeafOrders = 9;
  [[nodiscard]] static constexpr size_t leafOrder(const LeafKind &kind) noexcept {
    return kind.dead ? 0
                     : 1 + (size_t{kind.inUse} << 2 | size_t{kind.stateInRam} << 1 | size_t{kind.copied});
  }
  [[nodiscard]] LeafKind leafKind(const Block &entry) const noexcept;
  [[nodiscard]] kv::Components heldParts(const Block &entry) const noexcept {
    return static_cast<kv::Components>(kv::componentBit(kv::Component::Base) |
                                       (entry.window.empty() ? 0 : kv::componentBit(kv::Component::Window)));
  }
  [[nodiscard]] bool copyHoldsPages(const Block &entry) const noexcept {
    return (entry.copyParts & heldParts(entry)) == heldParts(entry);
  }
  [[nodiscard]] static bool windowCopied(const Block &entry) noexcept {
    return entry.copyParts & kv::componentBit(kv::Component::Window);
  }
  // A RAM copy's tail holds the block, or a disk copy's does and the window part is not on disk.
  [[nodiscard]] static bool needsUnit(const Block &entry) noexcept {
    return entry.page != noPage && (entry.windowPins || (entry.copyPins && !windowCopied(entry)));
  }
  [[nodiscard]] bool unwrittenUnit(const Block &entry) const noexcept {
    return unitLeaving(entry) && entry.transfer == Transfer::None;
  }
  // An unwritten unit, or one that a write moves and that nothing needs once it lands.
  [[nodiscard]] bool unitLeaving(const Block &entry) const noexcept;
  // Takes the unit from `units` where the block comes to need one, or gives up one that it no longer needs.
  void reunit(Block &entry, const TailUnits &units = {}) noexcept;
  enum class Pin : uint8_t { Ram, Disk };
  void countTail(uint64_t blockId, bool added, const TailUnits &units, Pin pin) noexcept;
  [[nodiscard]] Orders orders(const Block &entry) const noexcept;
  void reindex(Block &entry) noexcept;
  // After touch(): only recency changed, so no reason to stay can have.
  void reindexOrdersOnly(Block &entry) noexcept;
  // After refreshCopies(): only the two orders keyed by copyUsed can change.
  void reindexCopiesOnly(Block &entry) noexcept;
  void placeLeaf(Block &entry) noexcept;
  void placeLeaf(Block &entry, const Orders &placed) noexcept;
  void linkCopyOrders(Block &entry, const Orders &placed) noexcept;
  void linkUnitOrders(Block &entry, const Orders &placed) noexcept;
  void giveDiskCopy(Block &entry, std::shared_ptr<model::KvDiskSlot> slot);
  // Call when the copy changed, so that the block's orders and reasons ask no slot.
  void noteCopy(Block &entry) noexcept;
  // The caller reindexes the block.
  void setForeignCopy(Block &entry, bool foreign) noexcept;
  // The pages keep their form and holders; noPage takes the block off its pages.
  void placeOnPage(Block &entry, uint32_t page, std::span<const uint32_t> window = {});
  // Pass reindexAfter = false only where the caller reindexes the block immediately afterwards.
  void takeUnit(Block &entry, std::span<const uint32_t> window, bool reindexAfter = true);
  void giveUnitUp(Block &entry, bool reindexAfter = true) noexcept;
  // Takes the pages of a writer that computed the block again.
  void upgrade(Block &entry, uint32_t page, std::span<const uint32_t> window);
  // The cache's one reference to each of a block's pages.
  void own(uint32_t page, std::span<const uint32_t> window);
  void disown(uint32_t page, std::span<const uint32_t> window);
  // Pass reindexAfter = false only where the caller reindexes the block immediately afterwards.
  void setHeld(Block &entry, bool held, bool reindexAfter = true) noexcept;
  void inherit(Block &parent, uint64_t lastUsed) noexcept;
  // Applies `count` to every block above this one.
  template <typename Count>
  void countAbove(uint64_t blockId, const Count &count) noexcept;
  // Updates the block's reasons and those above it as far as they change; forget() first for a block that leaves.
  void rekeep(Block &entry) noexcept;
  void forget(Block &entry) noexcept;
  // `counted` is the block's present index; noCount is none.
  static void recount(std::span<uint32_t> counts, uint16_t &counted, uint16_t to) noexcept;
  void pageActivity(uint32_t page) noexcept;

  KvPool &pool_;
  CacheRecency &recency_;
  const bool spill_;
  const bool persistent_;
  const uint32_t windowPages_;
  const uint32_t unitPages_;
  std::unordered_map<uint64_t, Block> blocks_;
  // The resident block that owns each page, 0 for none; a writer may hold a private page for the same block.
  std::vector<uint64_t> blockOnPage_;
  std::unordered_multimap<uint64_t, uint64_t> index_;
  uint64_t nextBlockId_ = 1;
  // Bumped by every insert, erase and poison: unchanged, an earlier probe's match still holds.
  uint64_t generation_ = 1;
  std::array<RecencyOrder, kLeafOrders> leaves_;
  RecencyOrder duplicates_;
  RecencyOrder diskLeaves_;
  RecencyOrder unneeded_;
  uint32_t diskBlocks_ = 0;
  uint64_t diskBytes_ = 0;
  uint32_t indexBlocks_ = 0;
  uint64_t heldCopyBytes_ = 0;
  CopyChanged copyChanged_;
  uint64_t rewrites_ = 0;
  uint64_t upgrades_ = 0;
  uint32_t pinnedBlocks_ = 0;
  uint32_t windowUnits_ = 0;
  uint64_t unitsFreed_ = 0;
  // While deferring, the blocks whose units may have to go at the end.
  bool deferring_ = false;
  std::vector<uint64_t> unpinned_;
  uint64_t passOver_ = 0;
  [[nodiscard]] std::optional<CacheEvictionCandidate> passing(const RecencyOrder &order, uint64_t after = 0,
                                                              bool copies = false) const;
  // Resident blocks by form, unit, reasons and idleness.
  std::array<uint32_t, kv::kPageForms << (kKeeps + 2)> keepCounts_{};
  // Blocks with a RAM copy that a reclaim may take, by their reasons.
  std::array<uint32_t, size_t{1} << kKeeps> candidateCounts_{};
  // Blocks whose unit is leaving, by their reasons.
  std::array<uint32_t, size_t{2} << kKeeps> unwrittenCounts_{};
  RecencyOrder unwritten_;
  RecencyOrder unneededWindows_;
  mutable uint32_t reachGeneration_ = 4;
  mutable uint64_t reachVisits_ = 0;
  bool checkReaches_ = false;
  mutable std::vector<HistoryChange> historyChanges_;
  mutable bool historyOverflow_ = false;
  // pageReach from the kept counts, and by its rule block by block.
  [[nodiscard]] PageReach countReach(const ReachQuery &query) const;
  [[nodiscard]] PageReach reachByRule(const ReachQuery &query) const;
  mutable uint64_t leafVisits_ = 0;
};

} // namespace splash::engine
