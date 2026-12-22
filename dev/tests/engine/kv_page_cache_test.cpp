#include "TestChecks.hpp"
#include "engine/KvCache.hpp"
#include "TestKvPool.hpp"

#include <array>
#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <random>
#include <unordered_map>
#include <vector>

using namespace splash;
using namespace splash::engine;

namespace {

using splash::test::rejects;
using splash::test::require;

std::array<uint32_t, KvCache::pageTokens> page(uint32_t token) {
  std::array<uint32_t, KvCache::pageTokens> result{};
  result.fill(token);
  return result;
}

void testImageIdentityKeysBlocks() {
  test::TestKvStorage storage(8, 100, 1);
  KvPool pool(storage, 8);
  CacheRecency recency;
  KvCache cache(pool, recency);
  auto acquired = pool.acquirePages(2);
  require(acquired.granted() && acquired.pages.size() == 2,
          "test pages were not acquired");

  // Two images with the same grid and placeholder tokens differ only by
  // content digest; text-only lookups carry the zero identity.
  const ImageSpan red{8, 16, 8, 8, 0x1111, 0x2222};
  const ImageSpan blue{8, 16, 8, 8, 0x3333, 0x4444};
  const std::array<ImageSpan, 1> redSpans{red};
  const std::array<ImageSpan, 1> blueSpans{blue};
  require(blockImageIdentity(0, 32, {}) == BlockIdentity{},
          "text-only block identity must be zero");
  require(blockImageIdentity(32, 32, redSpans) == BlockIdentity{},
          "a block after the image must not carry image identity");
  const BlockIdentity redIdentity = blockImageIdentity(0, 32, redSpans);
  const BlockIdentity blueIdentity = blockImageIdentity(0, 32, blueSpans);
  require(redIdentity != BlockIdentity{} && redIdentity != blueIdentity,
          "image identity does not depend on the content digest");
  const ImageSpan redLater{40, 16, 8, 8, 0x1111, 0x2222};
  const std::array<ImageSpan, 1> laterSpans{redLater};
  require(blockImageIdentity(32, 32, laterSpans) != redIdentity,
          "image identity ignores the block's alignment inside the image");
  // Of sorted spans, only those that overlap the block make its identity:
  // not those that end before it, nor those that start after it.
  const ImageSpan first{0, 8, 4, 8, 0x5555, 0x6666};
  const std::array<ImageSpan, 3> threeSpans{first, blue, redLater};
  const std::array<ImageSpan, 1> firstSpan{first};
  require(blockImageIdentity(32, 32, threeSpans) == blockImageIdentity(32, 32, laterSpans) &&
              blockImageIdentity(0, 8, threeSpans) == blockImageIdentity(0, 8, firstSpan),
          "a span outside the block changed its identity");

  // A span of the whole grid (no own size: Qwen's) keeps the identity 1.7.2
  // gave it, which persistent caches key their blocks by; an image's own
  // size, where its grid pads past it (Inkling 2's), keys its blocks too, as
  // the image cache keys it: its height and its width each, here inside the
  // 160 pixels of the grid's eight 20-pixel patches.
  require(redIdentity == BlockIdentity{0xc60913e5f84283c3ULL, 0x56e7824f2a3d7489ULL},
          "a span of the whole grid changed its identity");
  const auto ofSize = [](uint32_t height, uint32_t width) {
    return blockImageIdentity(0, 32, std::array<ImageSpan, 1>{ImageSpan{8, 16, 8, 8, 0x1111, 0x2222, height, width}});
  };
  require(ofSize(150, 140) != redIdentity, "image identity ignores the image's own size");
  require(ofSize(150, 140) != ofSize(150, 130), "image identity ignores the image's own width");
  require(ofSize(150, 140) != ofSize(145, 140), "image identity ignores the image's own height");

  const auto tokens = page(248056);
  auto redBlock = cache.insert(0, tokens, acquired.pages[0], redIdentity);
  require(!cache.find(0, tokens, {}), "text-only lookup matched an image block");
  require(!cache.find(0, tokens, blueIdentity),
          "a different image matched a token-identical block");
  auto found = cache.find(0, tokens, redIdentity);
  require(found && found->id == redBlock.id,
          "identical image content did not match its block");
  auto blueBlock = cache.insert(0, tokens, acquired.pages[1], blueIdentity);
  require(blueBlock.id != redBlock.id,
          "token-identical blocks with different images were merged");
  for (uint32_t physical : acquired.pages) pool.releasePage(physical, false);
  std::cout << "KV image identity ok\n";
}

// A persistent tier's recorded block identities must match a later process's lookups; a change to
// blockIdentity bumps kPersistentCacheFormat and pins the new values here.
void testBlockIdentitiesArePinned() {
  const CacheSalt salt{0x0123456789abcdefULL, 0xfedcba9876543210ULL};
  // Two images in the first block, the second through the third.
  const std::array<ImageSpan, 2> images{
      ImageSpan{8, 16, 8, 8, 0x1111222233334444ULL, 0x5555666677778888ULL},
      ImageSpan{24, 72, 12, 24, 0x99990000aaaabbbbULL, 0xccccddddeeeeffffULL}};
  require(blockIdentity(0, 32, {}, salt) ==
                  BlockIdentity{0x7ebd72de8d5302c4ULL, 0xfc6aad21c68d9802ULL} &&
              blockIdentity(0, 32, images, {}) ==
                  BlockIdentity{0x9979f264297f2e0dULL, 0x2a53365bb9c20351ULL} &&
              blockIdentity(32, 32, images, {}) ==
                  BlockIdentity{0xbb5b6de52eeab8baULL, 0xfa8765be1d4ad307ULL} &&
              blockIdentity(64, 32, images, {}) ==
                  BlockIdentity{0xbb5b6de52eeab89aULL, 0xfa8765be1d4ad327ULL} &&
              blockIdentity(0, 32, images, salt) ==
                  BlockIdentity{0xa23cc0b0f9bab89dULL, 0x386a63737598e476ULL} &&
              blockIdentity(32, 32, images, salt) == blockIdentity(32, 32, images, {}),
          "block identities changed: persisted salted and image chains would match "
          "nothing; bump kPersistentCacheFormat and pin the new values");
  std::cout << "KV block identities pinned ok\n";
}

void testExactChainedBlocksAndPhysicalOwnership() {
  test::TestKvStorage storage(8, 100, 1);
  KvPool pool(storage, 8);
  CacheRecency recency;
  KvCache cache(pool, recency);
  auto acquired = pool.acquirePages(4);
  require(acquired.granted() && acquired.pages.size() == 4,
          "test pages were not acquired");

  const auto rootTokens = page(11);
  const auto leftTokens = page(12);
  const auto rightTokens = page(13);
  const auto otherTokens = page(14);
  auto root = cache.insert(0, rootTokens, acquired.pages[0], {});
  auto left = cache.insert(root.id, leftTokens, acquired.pages[1], {});
  auto right = cache.insert(root.id, rightTokens, acquired.pages[2], {});
  auto other = cache.insert(0, otherTokens, acquired.pages[3], {});
  require(pool.snapshot().pagesPrefix == 4,
          "page cache did not retain four physical blocks");

  for (uint32_t physical : acquired.pages) pool.releasePage(physical, false);
  require(pool.snapshot().pagesPrefix == 4 &&
              pool.snapshot().pagesActive == 0,
          "page cache ownership was not isolated from active requests");

  auto foundLeft = cache.find(root.id, leftTokens, {});
  auto wrongTokens = leftTokens;
  wrongTokens.back() ^= 1;
  require(foundLeft && foundLeft->id == left.id &&
              foundLeft->physicalPage == acquired.pages[1] &&
              !cache.find(root.id, wrongTokens, {}),
          "page lookup trusted a hash collision");
  // The hash carried by a match is the next probe's parent hash. Even
  // when a supplied hash selects another parent's bucket, the full key
  // must still reject it: hashes never establish identity by themselves.
  const auto threadedRoot = cache.find(0, rootTokens, {}, 0);
  const auto threadedLeft = cache.find(root.id, leftTokens, {}, root.indexHash);
  require(threadedRoot && threadedRoot->indexHash == root.indexHash &&
              threadedLeft && threadedLeft->id == left.id && threadedLeft->indexHash == left.indexHash &&
              !cache.find(other.id, leftTokens, {}, root.indexHash) &&
              !cache.find(root.id, wrongTokens, {}, root.indexHash) &&
              !cache.find(root.id, leftTokens, {1, 2}, root.indexHash),
          "threaded parent hashes changed exact block matching");
  const KvCache::Chain chain = cache.chain(left.id);
  require(chain.blocks == std::vector<uint64_t>{root.id, left.id} &&
              chain.pages == std::vector<uint32_t>{acquired.pages[0],
                                                   acquired.pages[1]} &&
              cache.chainLength(left.id) == 2,
          "page cache did not reconstruct the exact parent chain");

  auto duplicate = cache.insert(root.id, leftTokens, acquired.pages[1], {});
  require(duplicate.id == left.id && duplicate.indexHash == left.indexHash &&
              duplicate.physicalPage == acquired.pages[1] &&
              pool.snapshot().pagesPrefix == 4,
          "exact duplicate created a second KV block");

  rejects([&] { cache.erase(root.id); }, "cannot evict a referenced KV cache block",
          "parent block was evicted before children");
  cache.retainActive(left.id);
  require(cache.evictionCandidate(0).value().id == right.id &&
              cache.evictionCandidate(right.id).value().id == other.id &&
              !cache.evictionCandidate(other.id),
          "active page block remained evictable");
  cache.releaseActive(left.id);
  require(cache.evictionCandidate(0).value().id == right.id &&
              cache.evictionCandidate(right.id).value().id == other.id &&
              cache.evictionCandidate(other.id).value().id == left.id &&
              !cache.evictionCandidate(left.id),
          "leaf eviction did not follow deterministic LRU order");
  cache.touch(right.id);
  require(cache.evictionCandidate(0).value().id == other.id &&
              cache.evictionCandidate(other.id).value().id == left.id &&
              cache.evictionCandidate(left.id).value().id == right.id &&
              !cache.evictionCandidate(right.id),
          "touch did not refresh the matched leaf without walking its chain");

  cache.erase(right.id);
  cache.erase(left.id);
  cache.erase(root.id);
  cache.erase(other.id);
  require(pool.snapshot().pagesPrefix == 0 && pool.freePageCount() == pool.pageCount(),
          "page cache erase leaked physical references");
}

void testErasedLeafParentInheritsRecency() {
  test::TestKvStorage storage(8, 100, 1);
  KvPool pool(storage, 8);
  CacheRecency recency;
  KvCache cache(pool, recency);
  auto acquired = pool.acquirePages(4);
  require(acquired.granted() && acquired.pages.size() == 4,
          "test pages were not acquired");

  // Chain A is inserted first and never touched again; chain B is newer.
  const auto a0Tokens = page(21);
  const auto a1Tokens = page(22);
  const auto b0Tokens = page(23);
  const auto b1Tokens = page(24);
  auto a0 = cache.insert(0, a0Tokens, acquired.pages[0], {});
  auto a1 = cache.insert(a0.id, a1Tokens, acquired.pages[1], {});
  auto b0 = cache.insert(0, b0Tokens, acquired.pages[2], {});
  auto b1 = cache.insert(b0.id, b1Tokens, acquired.pages[3], {});
  for (uint32_t physical : acquired.pages) pool.releasePage(physical, false);
  require(cache.evictionCandidate(0).value().id == a1.id &&
              cache.evictionCandidate(a1.id).value().id == b1.id,
          "leaf order did not start with the cold chain");

  // Erasing A's leaf exposes A's root, which is still colder than B's leaf.
  cache.erase(a1.id);
  require(cache.evictionCandidate(0).value().id == a0.id &&
              cache.evictionCandidate(a0.id).value().id == b1.id &&
              !cache.evictionCandidate(b1.id),
          "exposed parent jumped ahead of a warmer chain");
  cache.erase(a0.id);
  cache.erase(b1.id);
  require(cache.evictionCandidate(0).value().id == b0.id &&
              !cache.evictionCandidate(b0.id),
          "last exposed parent was not the sole candidate");
  cache.erase(b0.id);
  require(pool.snapshot().pagesPrefix == 0 &&
              pool.freePageCount() == pool.pageCount(),
          "recency test leaked physical references");
}

void testInputValidation() {
  test::TestKvStorage storage(2, 100, 1);
  KvPool pool(storage, 2);
  CacheRecency recency;
  KvCache cache(pool, recency);
  auto acquired = pool.acquirePages(1);
  require(acquired.granted(), "validation page was not acquired");
  const std::array<uint32_t, 1> shortTokens{1};
  rejects(
      [&] {
        static_cast<void>(
            cache.insert(0, shortTokens, acquired.pages[0], {}));
      },
      "KV cache block must contain one full page",
      "partial token page was accepted");
  rejects(
      [&] {
        static_cast<void>(
            cache.insert(999, page(2), acquired.pages[0], {}));
      },
      "KV cache parent block is unknown",
      "nonresident parent was accepted");
  pool.releasePage(acquired.pages[0], false);
  // The pool tells one cache of its pages' activity: a second cache on it
  // would leave the first's counts behind.
  CacheRecency otherRecency;
  rejects([&] { KvCache second(pool, otherRecency); }, "already has its observer",
          "a second KV cache on one pool was accepted");
}

void testCandidateOrderThroughChurn() {
  constexpr uint32_t count = 256;
  test::TestKvStorage storage(count, 100, 1);
  KvPool pool(storage, count);
  CacheRecency recency;
  KvCache cache(pool, recency);
  auto acquired = pool.acquirePages(count);
  require(acquired.granted(), "churn test pages were not acquired");
  struct Reference {
    uint64_t parent = 0;
    uint64_t lastUsed = 0;
    uint32_t children = 0;
    uint32_t activeUsers = 0;
    bool resident = true;
  };
  std::array<Reference, count + 1> entries{};
  uint64_t clock = 0;
  std::mt19937 random(571);
  for (uint32_t index = 0; index < count; ++index) {
    const uint64_t parent = index % 3 ? 1 + random() % index : 0;
    const auto inserted = cache.insert(parent, page(index + 1),
                                       acquired.pages[index], {});
    require(inserted.id == index + 1, "unexpected test block identity");
    entries[inserted.id] = {parent, ++clock};
    if (parent) ++entries[parent].children;
    pool.releasePage(acquired.pages[index], false);
  }
  auto checkOrder = [&] {
    std::vector<std::pair<uint64_t, uint64_t>> expected;
    for (uint64_t id = 1; id <= count; ++id) {
      const auto &entry = entries[id];
      if (entry.resident && !entry.activeUsers && !entry.children)
        expected.emplace_back(entry.lastUsed, id);
    }
    std::sort(expected.begin(), expected.end());
    auto candidate = cache.evictionCandidate(0);
    for (const auto &[lastUsed, id] : expected) {
      require(candidate && candidate->id == id &&
                  candidate->lastUsed == lastUsed,
              "candidate index disagrees with exact reference recency");
      candidate = cache.evictionCandidate(id);
    }
    require(!candidate, "candidate index retained a pinned/non-leaf block");
  };
  for (uint32_t step = 0; step < 8192; ++step) {
    const uint64_t id = 1 + random() % count;
    auto &entry = entries[id];
    if (!entry.resident) continue;
    switch (random() % 3) {
    case 0:
      cache.touch(id);
      entry.lastUsed = ++clock;
      break;
    case 1:
      if (!entry.activeUsers) {
        cache.retainActive(id);
        ++entry.activeUsers;
        entry.lastUsed = ++clock;
      } else {
        cache.releaseActive(id);
        --entry.activeUsers;
        if (!entry.children) entry.lastUsed = ++clock;
      }
      break;
    case 2:
      if (entry.activeUsers || entry.children) break;
      cache.erase(id);
      entry.resident = false;
      if (entry.parent) {
        auto &parent = entries[entry.parent];
        --parent.children;
        if (!parent.children && !parent.activeUsers)
          parent.lastUsed = std::max(parent.lastUsed, entry.lastUsed);
      }
      break;
    }
    checkOrder();
  }
  for (uint64_t id = 1; id <= count; ++id) {
    if (entries[id].resident && entries[id].activeUsers)
      cache.releaseActive(id);
  }
  while (auto candidate = cache.evictionCandidate(0)) cache.erase(candidate->id);
  require(pool.snapshot().pagesPrefix == 0 && pool.freePageCount() == count,
          "candidate churn leaked a block or physical reference");
}

// On random trees grown by inserts and shrunk by leaf erasures, subtree() returns every block below
// a block, each before its parent, or nothing while one of them is in use.
void testSubtreeThroughChurn() {
  constexpr uint32_t steps = 1000;
  test::TestKvStorage storage(steps, 100, 1);
  KvPool pool(storage, steps);
  CacheRecency recency;
  KvCache cache(pool, recency);
  struct Reference {
    uint64_t parent = 0;
    bool live = false;
    bool used = false;
  };
  std::vector<Reference> blocks(steps + 1);
  uint64_t inserted = 0;
  std::mt19937 random(907);
  for (uint32_t step = 0; step < steps; ++step) {
    const uint64_t pick = inserted ? 1 + random() % inserted : 0;
    const bool live = pick && blocks[pick].live;
    switch (random() % 5) {
    case 0:
    case 1: {
      // A resident block owns its page, so each block takes the next one;
      // only the shape of the tree matters here.
      const uint64_t parent = live ? pick : 0;
      const auto result =
          cache.insert(parent, page(step + 1), static_cast<uint32_t>(inserted), {});
      require(result.id == ++inserted, "unexpected test block identity");
      blocks[result.id] = {parent, true};
      break;
    }
    case 2:
    case 3:
      if (live && !blocks[pick].used &&
          std::none_of(blocks.begin(), blocks.end(), [&](const Reference &other) {
            return other.live && other.parent == pick;
          })) {
        cache.erase(pick);
        blocks[pick].live = false;
      }
      break;
    case 4:
      if (!live) break;
      if (blocks[pick].used)
        cache.releaseActive(pick);
      else
        cache.retainActive(pick);
      blocks[pick].used = !blocks[pick].used;
      break;
    }
    std::vector<std::vector<uint64_t>> below(inserted + 1);
    std::vector<bool> busy(inserted + 1);
    for (uint64_t id = 1; id <= inserted; ++id) {
      if (!blocks[id].live) continue;
      for (uint64_t above = blocks[id].parent; above; above = blocks[above].parent) {
        below[above].push_back(id);
        busy[above] = busy[above] || blocks[id].used;
      }
    }
    for (uint64_t id = 1; id <= inserted; ++id) {
      if (!blocks[id].live) continue;
      const std::vector<uint64_t> order = cache.subtree(id);
      for (auto at = order.begin(); at != order.end(); ++at)
        require(blocks[*at].parent == id ||
                    std::find(at + 1, order.end(), blocks[*at].parent) != order.end(),
                "subtree listed a block before one of its children");
      std::vector<uint64_t> sorted = order;
      std::sort(sorted.begin(), sorted.end());
      require(busy[id] ? order.empty() : sorted == below[id],
              "subtree disagrees with the reference tree");
    }
  }
  for (uint64_t id = 1; id <= inserted; ++id)
    if (blocks[id].live && blocks[id].used) cache.releaseActive(id);
  while (auto candidate = cache.evictionCandidate(0)) cache.erase(candidate->id);
  require(pool.snapshot().pagesPrefix == 0 && pool.freePageCount() == pool.pageCount(),
          "subtree churn leaked a block or a page reference");
}

// A copy of a base part alone that takes 100 of the quota, landed.
struct FakeSlot final : model::KvDiskSlot {
  uint64_t bytes() const noexcept override { return 100; }
  uint64_t bytes(kv::Component part) const noexcept override { return part == kv::Component::Base ? 100 : 0; }
  Presence presence(kv::Component part) const noexcept override {
    return part == kv::Component::Base ? Presence::Landed : Presence::None;
  }
};

// A window waits for its write, leaves the order during the transfer and,
// after a successful write and the last pin, becomes a redundant disk copy.
void testWindowWriteOrders() {
  struct WindowSlot final : model::KvDiskSlot {
    uint64_t bytes() const noexcept override { return 200; }
    uint64_t bytes(kv::Component part) const noexcept override { return presence(part) == Presence::None ? 0 : 100; }
    Presence presence(kv::Component part) const noexcept override {
      return part == kv::Component::Base || part == kv::Component::Window ? Presence::Landed : Presence::None;
    }
  };
  test::TestKvStorage storage(8, 100, 1);
  KvPool pool(storage, 4);
  CacheRecency recency;
  KvCache cache(pool, recency, false, true, 1, 1);
  const auto pages = pool.acquirePages(2);
  require(pages.granted(), "test pages were not acquired");
  const uint64_t id = cache.insert(0, page(42), pages.pages[0], {}).id;
  cache.setSlot(id, std::make_shared<FakeSlot>());
  cache.countState(id, true, false);
  cache.countDiskState(id, true, {{id, {pages.pages[1]}}});
  for (uint32_t p : pages.pages) pool.releasePage(p, false);
  bool onDisk = true;
  const auto check = [&](bool unwritten, bool redundant) {
    cache.checkInvariants([&](uint64_t block) { return onDisk && block == id; });
    const auto write = cache.unwrittenUnitCandidate(0);
    const auto drop = cache.unneededWindowCandidate(0);
    require(bool(write) == unwritten && (!write || write->id == id) &&
                bool(drop) == redundant && (!drop || drop->id == id),
            "the window is in the wrong order");
  };
  check(true, false);
  cache.setTransfer(id, KvCache::Transfer::Draining);
  check(false, false);
  cache.setTransfer(id, KvCache::Transfer::None);
  check(true, false);
  cache.setTransfer(id, KvCache::Transfer::Draining);
  cache.setSlot(id, std::make_shared<WindowSlot>());
  cache.setTransfer(id, KvCache::Transfer::None);
  check(false, false);
  cache.countDiskState(id, false);
  cache.countState(id, false, false);
  onDisk = false;
  check(false, true);
  cache.setSlot(id, std::make_shared<FakeSlot>());
  check(false, false);
}

// An active page already holds its prefix. Changes at and below it
// must survive until its last holder lets go, in either release order.
void testActivePageRestoresTheLatestReasons() {
  using Keep = KvCache::Keep;
  constexpr auto busy = KvCache::keepBit(Keep::Busy), writer = KvCache::keepBit(Keep::Writer),
                 uncopied = KvCache::keepBit(Keep::Uncopied);
  for (const bool rootFirst : {false, true}) {
    test::TestKvStorage storage(3, 100, 1);
    KvPool pool(storage, 3);
    CacheRecency recency;
    KvCache cache(pool, recency);
    cache.checkReaches(true);
    const auto acquired = pool.acquirePages(3);
    require(acquired.granted(), "test pages were not acquired");
    const auto &pages = acquired.pages;
    const auto root = cache.insert(0, page(1), pages[0], {}).id;
    const auto branch = cache.insert(root, page(2), pages[1], {}).id;
    const auto leaf = cache.insert(branch, page(3), pages[2], {}).id;
    cache.unholdPage(pages[2]);
    cache.holdPage(pages[1]);
    if (rootFirst)
      cache.unholdPage(pages[0]);
    cache.setStateMarks(branch, {.needed = true}, true);
    cache.setStateMarks(leaf, {.keeps = writer, .candidate = true}, true);
    cache.unholdPage(pages[1]);
    const auto reach = [&] {
      cache.checkInvariants();
      return cache.pageReach(busy | writer | uncopied, {}, {}, leaf);
    };
    require(cache.keeps(root) == busy && cache.keeps(branch) == busy && reach().reachable[0] == 1,
            "an active page propagated temporary state marks or let its prefix go");
    // Drop the local pin while the branch is active. The child's writer
    // and the missing copy on the branch still hold the prefix after it.
    cache.setStateMarks(branch, {}, false);
    cache.setSlot(leaf, std::make_shared<FakeSlot>());
    require(reach().written[0] == 1, "a write reached through a held page");
    cache.unholdPage(pages[1]);
    if (!rootFirst)
      cache.unholdPage(pages[0]);
    require(cache.keeps(root) == writer && !reach().now[0] && reach().written[0] == 1,
            "a child's writer was lost when its parent became idle");
    cache.holdPage(pages[0]);
    cache.setStateMarks(leaf, {.needed = true}, true);
    cache.unholdPage(pages[0]);
    require(cache.keeps(root) == uncopied && cache.keeps(branch) == uncopied,
            "a needed chain was not restored on release");
    cache.setStateMarks(leaf, {}, false);
    require(cache.pageReach(busy | writer | uncopied, {}, {}, 0).now[0] == 3,
            "the retired state left a permanent keep on an idle prefix");
    cache.checkInvariants();
  }
}

// On random trees, as blocks, states, holders, transfers, waiting chains and the resume point change, the counts the
// cache keeps give what its rule names (pageReach): for a walk's reasons `mask`, a resident block frees now unless
// one of the reasons sits at it or below it (it or a resident block below is used, has a page a request holds, a
// restore fills or a write drains, or lacks a copy below a state that needs its KV; a state, a waiting chain's end
// or the resume point below it has a reason `mask` names), or it is on the chain of a `kept` state or above a write
// no reclaim waits for (`unwaited`); the written state's chain frees once that state has left RAM and needs its KV;
// a block is reachable at all unless it or one below is used, held or filled, it is above a write no reclaim waits
// for, or, idle, it has a chain reason `mask` names at it or below or is on a kept chain; and the RAM copies a
// reclaim may take count at the blocks that free now. Every step checks the counts against a recount
// (checkInvariants).
void testPageReachFollowsItsRule() {
  using Keep = KvCache::Keep;
  constexpr uint32_t count = 48;
  test::TestKvStorage storage(count, 100, 1);
  KvPool pool(storage, count);
  CacheRecency recency;
  KvCache cache(pool, recency);
  struct Reference {
    uint64_t parent = 0;
    uint32_t page = KvCache::noPage;
    bool live = false;
    bool used = false;    // retainActive
    bool held = false;    // a request holds its page
    bool moving = false;  // in transfer: a write drains it (copied) or a restore fills it
    bool copied = false;  // has a disk copy
    bool state = false;   // a state sits at it
    KvCache::Keeps keeps = 0;
    bool needed = false;
    bool candidate = false;  // a RAM copy a reclaim may take
    bool ram = false;        // the state has a RAM copy
    uint32_t wanted = 0;
  };
  std::vector<Reference> blocks(1);
  uint64_t resumePoint = 0;
  std::mt19937 random(733);
  const auto pick = [&](uint64_t last) { return random() % (last + 1); };
  const auto resident = [&](uint64_t id) { return blocks[id].live && blocks[id].page != KvCache::noPage; };
  const auto hasChild = [&](uint64_t id, bool residentOnly) {
    for (uint64_t other = 1; other < blocks.size(); ++other)
      if (blocks[other].live && blocks[other].parent == id && (!residentOnly || resident(other)))
        return true;
    return false;
  };
  const auto atOrBelow = [&](uint64_t id, uint64_t above) {
    for (; id; id = blocks[id].parent)
      if (id == above)
        return true;
    return false;
  };
  const auto bit = [](Keep keep) { return KvCache::keepBit(keep); };
  uint32_t checks = 0, freeing = 0, written = 0, reachable = 0;
  for (uint32_t step = 0; step < 6000; ++step) {
    const uint64_t id = blocks.size() > 1 ? 1 + pick(blocks.size() - 2) : 0;
    Reference *entry = id && blocks[id].live ? &blocks[id] : nullptr;
    // A use, a held page or a transfer ends whenever drawn and starts a
    // third of the time, so that most blocks have none.
    const bool flip = !pick(2);
    switch (pick(9)) {
    case 0:
    case 1: {
      // Each resident block owns a page.
      if (std::ranges::count_if(blocks, [](const Reference &at) { return at.live && at.page != KvCache::noPage; }) ==
          count)
        break;
      const uint64_t parent = entry && resident(id) && pick(3) ? id : 0;
      auto acquired = pool.acquirePages(1);
      const auto inserted = cache.insert(parent, page(static_cast<uint32_t>(blocks.size())), acquired.pages[0], {});
      pool.releasePage(acquired.pages[0], false);
      require(inserted.id == blocks.size(), "unexpected test block identity");
      blocks.push_back({.parent = parent, .page = acquired.pages[0], .live = true});
      break;
    }
    case 2:
      if (entry && !entry->used && !entry->held && !entry->moving && !entry->state && !entry->wanted &&
          id != resumePoint && !hasChild(id, false)) {
        cache.erase(id);
        entry->live = false;
      }
      break;
    case 3:
      if (entry && (entry->used || flip)) {
        entry->used ? cache.releaseActive(id) : cache.retainActive(id);
        entry->used = !entry->used;
      }
      break;
    case 4:
      if (entry && resident(id) && (entry->held || flip)) {
        entry->held ? pool.releasePage(entry->page, false) : pool.retainPage(entry->page, false);
        entry->held = !entry->held;
      }
      break;
    case 5:
      // A write reads a page with its copy; a restore fills one without.
      if (entry && resident(id) && (entry->moving || flip)) {
        cache.setTransfer(id, entry->moving  ? KvCache::Transfer::None
                              : entry->copied ? KvCache::Transfer::Draining
                                              : KvCache::Transfer::Filling);
        entry->moving = !entry->moving;
      }
      break;
    case 6:
      if (!entry || !resident(id) || entry->moving)
        break;
      // A RAM copy and the resume point sit on a page.
      if (entry->copied && !entry->used && !entry->held && !hasChild(id, true) &&
          !(entry->keeps & (bit(Keep::Writer) | bit(Keep::UsedWriter))) && id != resumePoint && pick(1)) {
        cache.dropPage(id);
        entry->page = KvCache::noPage;
      } else {
        cache.setSlot(id, entry->copied ? nullptr : std::make_shared<FakeSlot>());
        entry->copied = !entry->copied;
      }
      break;
    case 7:
      // A state comes or goes, or changes what it asks of its KV: a RAM
      // copy that leaves only through a write (sitting on a page), in use or
      // not, or one that needs its KV, in use or not.
      if (entry && (!entry->state || pick(1))) {
        entry->state = !entry->state || pick(1);
        const bool use = pick(1);
        const bool writer = entry->state && resident(id) && pick(1);
        entry->keeps = !entry->state ? 0
                       : writer      ? static_cast<KvCache::Keeps>(bit(use ? Keep::UsedWriter : Keep::Writer) |
                                                              (use ? bit(Keep::Used) : 0))
                                     : static_cast<KvCache::Keeps>(use ? bit(Keep::Used) : 0);
        entry->needed = entry->state && !writer;
        entry->candidate = entry->state && resident(id) && (writer || pick(1));
        entry->ram = entry->candidate || (entry->state && pick(1));
        cache.setStateMarks(id, {.keeps = entry->keeps, .needed = entry->needed, .candidate = entry->candidate},
                            entry->ram);
      }
      break;
    case 8:
      if (entry && (entry->wanted || flip)) {
        const bool added = !entry->wanted || pick(1);
        cache.countWanted(id, added);
        added ? ++entry->wanted : --entry->wanted;
      }
      break;
    case 9:
      if (entry || flip) {
        const uint64_t to = entry && entry->state && resident(id) ? id : 0;
        cache.moveResumePoint(resumePoint, to);
        resumePoint = to;
      }
      break;
    }
    cache.checkInvariants();
    // A walk: its reasons, some states it keeps, and the state it writes.
    KvCache::Keeps mask = bit(Keep::Busy);
    for (const Keep keep : {Keep::Moving, Keep::Uncopied, Keep::Writer, Keep::UsedWriter, Keep::Used, Keep::Wanted,
                            Keep::ResumePoint})
      if (pick(1))
        mask |= bit(keep);
    std::vector<uint64_t> keptStates;
    std::vector<uint64_t> writers;
    std::vector<uint64_t> unwaited;
    for (uint64_t block = 1; block < blocks.size(); ++block) {
      if (!blocks[block].live)
        continue;
      if (!pick(15))
        keptStates.push_back(block);
      if (resident(block) && blocks[block].moving && blocks[block].copied && pick(1))
        unwaited.push_back(block);
      if (blocks[block].keeps & mask & (bit(Keep::Writer) | bit(Keep::UsedWriter)))
        writers.push_back(block);
    }
    const uint64_t stateWritten = !writers.empty() && pick(1) ? writers[pick(writers.size() - 1)] : 0;
    // The rule, block by block, with the written state as it is or once it
    // has left RAM.
    const auto filled = [&](const Reference &at) { return at.moving && !at.copied; };
    const auto drained = [&](const Reference &at) { return at.moving && at.copied; };
    const auto staysHere = [&](uint64_t block, bool afterWrite) {
      const Reference &at = blocks[block];
      if (at.used || at.held || filled(at) || (drained(at) && (mask & bit(Keep::Moving))))
        return true;
      bool needed = false;
      for (uint64_t below = 1; below < blocks.size(); ++below) {
        const Reference &state = blocks[below];
        if (!state.live || !atOrBelow(below, block))
          continue;
        // Once written, a state no longer waits for its write; one in use
        // stays in use.
        const bool gone = afterWrite && below == stateWritten;
        const KvCache::Keeps keeps = static_cast<KvCache::Keeps>(
            (gone ? state.keeps & ~(bit(Keep::Writer) | bit(Keep::UsedWriter)) : state.keeps) |
            (state.wanted ? bit(Keep::Wanted) : 0) | (below == resumePoint ? bit(Keep::ResumePoint) : 0));
        if (keeps & mask)
          return true;
        needed = needed || (state.state && (state.needed || gone));
      }
      return (mask & bit(Keep::Uncopied)) && !at.copied && needed;
    };
    const auto cut = [&](uint64_t block) {
      for (const uint64_t state : keptStates)
        if (atOrBelow(state, block))
          return true;
      for (const uint64_t write : unwaited)
        if (atOrBelow(write, block))
          return true;
      return false;
    };
    const auto frees = [&](uint64_t block, bool afterWrite) {
      if (!resident(block) || cut(block))
        return false;
      for (uint64_t below = 1; below < blocks.size(); ++below)
        if (resident(below) && atOrBelow(below, block) && staysHere(below, afterWrite))
          return false;
      return true;
    };
    // Reachable: nothing at or below it used, held or filled; and for an
    // idle page, which no write drains, not on a kept chain and no chain
    // reason `mask` names there. Above a write no reclaim waits for, none.
    const KvCache::Keeps chains = mask & KvCache::kChainKeeps;
    const auto reaches = [&](uint64_t block) {
      if (!resident(block))
        return false;
      for (const uint64_t write : unwaited)
        if (atOrBelow(write, block))
          return false;
      const bool idle = !blocks[block].held && !blocks[block].moving;
      if (idle)
        for (const uint64_t state : keptStates)
          if (atOrBelow(state, block))
            return false;
      for (uint64_t below = 1; below < blocks.size(); ++below) {
        const Reference &at = blocks[below];
        if (!at.live || !atOrBelow(below, block))
          continue;
        if (resident(below) && (at.used || at.held || filled(at)))
          return false;
        const KvCache::Keeps keeps = static_cast<KvCache::Keeps>(
            at.keeps | (at.wanted ? bit(Keep::Wanted) : 0) | (below == resumePoint ? bit(Keep::ResumePoint) : 0));
        if (idle && (keeps & chains))
          return false;
      }
      return true;
    };
    uint32_t expectedNow = 0, expectedWritten = 0, expectedReachable = 0, expectedCandidates = 0;
    for (uint64_t block = 1; block < blocks.size(); ++block) {
      const bool now = frees(block, false);
      expectedNow += now;
      expectedWritten += !now && stateWritten && frees(block, true);
      expectedReachable += reaches(block);
      expectedCandidates += now && blocks[block].candidate;
    }
    const KvCache::PageReach reach = cache.pageReach(mask, keptStates, unwaited, stateWritten);
    require(reach.now == std::array<uint32_t, kv::kPageForms>{expectedNow, 0} &&
                reach.written == std::array<uint32_t, kv::kPageForms>{expectedWritten, 0} &&
                reach.reachable == std::array<uint32_t, kv::kPageForms>{expectedReachable, 0} &&
                reach.candidates == expectedCandidates,
            "pageReach counted " + std::to_string(reach.now[0]) + " now, " + std::to_string(reach.written[0]) +
                " written and " + std::to_string(reach.reachable[0]) + " reachable pages and " +
                std::to_string(reach.candidates) + " RAM copies, the rule " + std::to_string(expectedNow) + ", " +
                std::to_string(expectedWritten) + ", " + std::to_string(expectedReachable) + " and " +
                std::to_string(expectedCandidates) + " at step " + std::to_string(step));
    ++checks;
    freeing += expectedNow;
    written += expectedWritten;
    reachable += expectedReachable;
  }
  require(freeing > checks && written && reachable > freeing, "the random trees rarely had a page each count names");
  for (uint64_t block = 1; block < blocks.size(); ++block) {
    Reference &entry = blocks[block];
    if (!entry.live)
      continue;
    if (entry.used)
      cache.releaseActive(block);
    if (entry.held)
      pool.releasePage(entry.page, false);
    if (entry.moving)
      cache.setTransfer(block, KvCache::Transfer::None);
  }
  std::cout << "pageReach follows its rule: " << checks << " counts\n";
}

// A resident block gains a disk copy, gives up its page, and takes a page
// back; the orders and the parent follow each step.
void testDiskTierTransitions() {
  test::TestKvStorage storage(8, 100, 1);
  KvPool pool(storage, 8);
  CacheRecency recency;
  KvCache cache(pool, recency);
  auto acquired = pool.acquirePages(4);
  require(acquired.granted(), "test pages were not acquired");
  const auto rootTokens = page(21);
  const auto leafTokens = page(22);
  auto root = cache.insert(0, rootTokens, acquired.pages[0], {});
  auto leaf = cache.insert(root.id, leafTokens, acquired.pages[1], {});
  pool.releasePage(acquired.pages[0], false);
  pool.releasePage(acquired.pages[1], false);
  require(cache.evictionCandidate(0).value().id == leaf.id &&
              !cache.diskCandidate(true) && !cache.diskCandidate(false),
          "fresh blocks hold disk copies");
  rejects([&] { cache.dropPage(leaf.id); }, "KV cache block has no page to drop or no disk copy",
          "a block without a disk copy dropped its page");

  // A copy of a resident block is redundant; the block stays a RAM leaf.
  cache.setSlot(leaf.id, std::make_shared<FakeSlot>());
  require(cache.diskCandidate(true).value().id == leaf.id &&
              !cache.diskCandidate(false) &&
              cache.evictionCandidate(0).value().id == leaf.id &&
              pool.snapshot().pagesPrefix == 2 && cache.diskBlocks() == 1,
          "a resident block with a disk copy is not a duplicate");
  cache.setSlot(leaf.id, nullptr);
  require(!cache.diskCandidate(true) && cache.diskBlocks() == 0,
          "a resident block could not drop its copy");
  cache.setSlot(leaf.id, std::make_shared<FakeSlot>());

  // Dropping the page leaves a disk-only leaf. The parent is the RAM leaf
  // now, no newer than the child was.
  cache.touch(leaf.id);
  const uint64_t leafUsed = cache.evictionCandidate(0).value().lastUsed;
  const uint32_t freePages = pool.freePageCount();
  cache.dropPage(leaf.id);
  require(pool.freePageCount() == freePages + 1 && pool.snapshot().pagesPrefix == 1 &&
              cache.diskBlocks() == 1 && cache.page(leaf.id) == KvCache::noPage,
          "dropped page did not return to the pool");
  require(cache.evictionCandidate(0).value().id == root.id &&
              cache.evictionCandidate(0).value().lastUsed == leafUsed &&
              !cache.evictionCandidate(root.id) && cache.hasDiskChildren(root.id),
          "parent did not become the RAM leaf with the child's recency");
  require(cache.diskCandidate(false).value().id == leaf.id && !cache.diskCandidate(true),
          "disk-only leaf is not replaceable");
  auto found = cache.find(root.id, leafTokens, {});
  require(found && found->id == leaf.id && found->physicalPage == KvCache::noPage &&
              cache.chain(leaf.id).pages ==
                  std::vector<uint32_t>{acquired.pages[0], KvCache::noPage},
          "disk-only block did not match through the chain");
  rejects([&] { cache.setSlot(leaf.id, nullptr); },
          "a disk-only KV cache block is erased, not stripped",
          "a disk-only block was stripped instead of erased");
  rejects([&] { cache.erase(root.id); }, "cannot evict a referenced KV cache block",
          "a parent with a disk child was erased");

  // A user protects a disk copy; a transfer hides the block from every order.
  cache.retainActive(leaf.id);
  require(!cache.diskCandidate(false), "a used disk block stayed replaceable");
  cache.releaseActive(leaf.id);
  require(cache.diskCandidate(false).value().id == leaf.id, "released disk block left the order");
  cache.setTransfer(leaf.id, KvCache::Transfer::Filling);
  require(!cache.diskCandidate(false), "a block in transfer stayed replaceable");
  rejects([&] { cache.setTransfer(leaf.id, KvCache::Transfer::Draining); },
          "KV cache block transfer state did not change",
          "a block in transfer started another");
  rejects([&] { cache.erase(leaf.id); }, "cannot evict a referenced KV cache block",
          "a block in transfer was erased");

  // Adopting a page makes the block resident again while its content is on
  // the way; a writer that recomputes it meanwhile keeps its own page.
  cache.adoptPage(leaf.id, acquired.pages[2]);
  const uint32_t adoptedFreePages = pool.freePageCount();
  pool.releasePage(acquired.pages[2], false);
  require(cache.page(leaf.id) == acquired.pages[2] && !cache.evictionCandidate(0) &&
              pool.snapshot().pagesPrefix == 2 && pool.freePageCount() == adoptedFreePages,
          "adopted page was not retained by the block");
  auto writer = cache.insert(root.id, leafTokens, acquired.pages[3], {});
  require(writer.id == leaf.id && writer.physicalPage == acquired.pages[3],
          "a writer was switched to a page still being filled");
  pool.releasePage(acquired.pages[3], false);
  cache.setTransfer(leaf.id, KvCache::Transfer::None);
  require(cache.evictionCandidate(0).value().id == leaf.id &&
              cache.diskCandidate(true).value().id == leaf.id,
          "restored block did not rejoin the orders");
  rejects([&] { cache.adoptPage(leaf.id, acquired.pages[3]); }, "KV cache block already has a page",
          "a resident block adopted a second page");

  cache.erase(leaf.id);
  cache.erase(root.id);
  require(pool.snapshot().pagesPrefix == 0 && cache.diskBlocks() == 0 &&
              pool.freePageCount() == pool.pageCount(),
          "erasing both tiers leaked a page or a copy");
}

// A disk-only block whose content is published takes the writer's page; a poisoned block matches
// nothing and leaves with its last user, taking a poisoned parent once its subtree is gone.
void testDiskOnlyAdoptionAndPoison() {
  test::TestKvStorage storage(8, 100, 1);
  KvPool pool(storage, 8);
  CacheRecency recency;
  KvCache cache(pool, recency);
  auto acquired = pool.acquirePages(4);
  require(acquired.granted(), "test pages were not acquired");
  const auto rootTokens = page(31);
  const auto leafTokens = page(32);
  auto root = cache.insert(0, rootTokens, acquired.pages[0], {});
  auto leaf = cache.insert(root.id, leafTokens, acquired.pages[1], {});
  pool.releasePage(acquired.pages[0], false);
  pool.releasePage(acquired.pages[1], false);
  cache.setSlot(leaf.id, std::make_shared<FakeSlot>());
  cache.dropPage(leaf.id);

  auto adopted = cache.insert(root.id, leafTokens, acquired.pages[2], {});
  require(adopted.id == leaf.id &&
              adopted.physicalPage == acquired.pages[2] &&
              cache.page(leaf.id) == acquired.pages[2] &&
              cache.diskCandidate(true).value().id == leaf.id,
          "a disk-only block did not adopt the writer's page");
  const uint32_t freePages = pool.freePageCount();
  pool.releasePage(acquired.pages[2], false);
  require(pool.freePageCount() == freePages, "adopted page was not retained");

  // A restore that fails: the block is unmatchable at once, keeps nothing
  // on disk, and a fresh publication of the same content stands beside it.
  cache.dropPage(leaf.id);
  cache.adoptPage(leaf.id, acquired.pages[2]);
  cache.retainActive(leaf.id);
  cache.setTransfer(leaf.id, KvCache::Transfer::Filling);
  cache.setTransfer(leaf.id, KvCache::Transfer::None);
  cache.poison(leaf.id);
  require(!cache.find(root.id, leafTokens, {}) && cache.contains(leaf.id) &&
              cache.diskBlocks() == 0 && !cache.evictionCandidate(0) &&
              !cache.diskCandidate(true) && !cache.diskCandidate(false),
          "poisoned block still matched or waited in an order");
  auto fresh = cache.insert(root.id, leafTokens, acquired.pages[3], {});
  pool.releasePage(acquired.pages[3], false);
  require(fresh.id != leaf.id &&
              cache.find(root.id, leafTokens, {}).value().id == fresh.id,
          "poisoned block blocked republication of its content");
  cache.releaseActive(leaf.id);
  require(!cache.contains(leaf.id) && pool.freePageCount() == freePages + 1 &&
              pool.snapshot().pagesPrefix == 2,
          "poisoned block outlived its last user");

  cache.poison(root.id);
  require(cache.contains(root.id) && !cache.find(0, rootTokens, {}),
          "a poisoned parent left before its child");
  cache.erase(fresh.id);
  require(pool.snapshot().pagesPrefix == 0 && pool.freePageCount() == pool.pageCount(),
          "a poisoned parent outlived its subtree");
}

// A block is matchable while find() can return it; a poisoned block its user still holds stays in
// the graph but is not matchable.
void testMatchableExcludesPoisonedBlocks() {
  test::TestKvStorage storage(8, 100, 1);
  KvPool pool(storage, 8);
  CacheRecency recency;
  KvCache cache(pool, recency);
  auto acquired = pool.acquirePages(2);
  require(acquired.granted(), "test pages were not acquired");
  auto root = cache.insert(0, page(41), acquired.pages[0], {});
  auto leaf = cache.insert(root.id, page(42), acquired.pages[1], {});
  for (uint32_t physical : acquired.pages) pool.releasePage(physical, false);
  require(cache.matchable(root.id) && cache.matchable(leaf.id) &&
              !cache.matchable(leaf.id + 1),
          "a block in the graph was not matchable, or an unknown one was");
  cache.retainActive(leaf.id);
  cache.poison(leaf.id);
  require(cache.contains(leaf.id) && !cache.matchable(leaf.id) && cache.matchable(root.id),
          "a poisoned block stayed matchable");
  cache.releaseActive(leaf.id);
  cache.erase(root.id);
  require(!cache.matchable(leaf.id) && !cache.matchable(root.id),
          "an erased block stayed matchable");
}


// With spilling, a block a request's page reference holds is in no order, so neither RAM reclaim
// nor quota takes it or its copy; without a spill policy nothing is held.
void testRequestsHoldTheirBlocks() {
  for (const bool spill : {true, false}) {
    test::TestKvStorage storage(8, 100, 1, 10);
    KvPool pool(storage, 8);
    CacheRecency recency;
    KvCache cache(pool, recency, spill);
    auto acquired = pool.acquirePages(2);
    require(acquired.granted(), "test pages were not acquired");
    auto root = cache.insert(0, page(51), acquired.pages[0], {});
    auto leaf = cache.insert(root.id, page(52), acquired.pages[1], {});
    cache.setSlot(root.id, std::make_shared<FakeSlot>());
    cache.setSlot(leaf.id, std::make_shared<FakeSlot>());
    require(cache.held(root.id) == spill && cache.held(leaf.id) == spill &&
                cache.heldCopyBytes() == (spill ? 200u : 0u) && cache.diskCandidate(true).has_value() == !spill &&
                cache.evictionCandidate(0).has_value() == !spill,
            "a block a request holds was not held, or held without a spill policy");
    // A second reference keeps the mark when the first goes.
    cache.holdPage(acquired.pages[1]);
    cache.unholdPage(acquired.pages[1]);
    require(cache.held(leaf.id) == spill, "a block lost its mark while a request still held its page");
    cache.unholdPage(acquired.pages[0]);
    cache.unholdPage(acquired.pages[1]);
    require(!cache.held(root.id) && !cache.held(leaf.id) && cache.heldCopyBytes() == 0 &&
                cache.diskCandidate(true).has_value() && cache.evictionCandidate(0).value().id == leaf.id,
            "a block nothing holds did not rejoin the orders");
    cache.holdPage(acquired.pages[1]);
    require(cache.held(leaf.id) == spill && cache.heldCopyBytes() == (spill ? 100u : 0u),
            "a request's new reference did not hold the block");
    if (spill)
      rejects([&] { cache.erase(leaf.id); }, "cannot evict a referenced KV cache block",
              "a held block was erased");
    cache.unholdPage(acquired.pages[1]);
    cache.checkInvariants();
  }
}

// A spilled block keeps its index in RAM and its K/V only in its copy, which quota takes only with
// the block; back on a Full page its copy is redundant again.
void testSpilledBlocksTakeTheirPagesForm() {
  test::TestKvStorage storage(16, 100, 4, 10);
  KvPool pool(storage, 4);
  CacheRecency recency;
  KvCache cache(pool, recency, true);
  auto acquired = pool.acquirePages(2);
  require(acquired.granted(), "test pages were not acquired");
  auto root = cache.insert(0, page(61), acquired.pages[0], {});
  auto leaf = cache.insert(root.id, page(62), acquired.pages[1], {});
  cache.setSlot(leaf.id, std::make_shared<FakeSlot>());
  const KvPageMoveResult spilled = pool.movePages(std::array{acquired.pages[1]}, kv::PageForm::Index);
  require(spilled.granted(), "the leaf's page did not move to the index form");
  cache.followPages(spilled.moves);
  const uint32_t indexPage = cache.page(leaf.id);
  require(pool.form(indexPage) == kv::PageForm::Index && cache.indexBlocks() == 1 && cache.held(leaf.id) &&
              cache.blockOn(indexPage) == leaf.id && cache.blockOn(acquired.pages[1]) == 0,
          "the spilled block did not follow its page to the index form");
  rejects([&] { cache.setSlot(leaf.id, nullptr); }, "copy holds its only K/V",
          "a spilled block gave up its only K/V");
  cache.unholdPage(acquired.pages[0]);
  cache.unholdPage(indexPage);
  require(!cache.diskCandidate(true) && cache.diskCandidate(false).value().id == leaf.id &&
              cache.evictionCandidate(0).value().id == leaf.id,
          "an idle spilled leaf was a redundant copy, or not the only copy or a RAM leaf");
  cache.holdPage(indexPage);
  const KvPageMoveResult restored = pool.movePages(std::array{indexPage}, kv::PageForm::Full);
  require(restored.granted(), "the page did not move back to the Full form");
  cache.followPages(restored.moves);
  cache.unholdPage(cache.page(leaf.id));
  require(cache.indexBlocks() == 0 && cache.diskCandidate(true).value().id == leaf.id &&
              !cache.diskCandidate(false),
          "a block back on a Full page did not hold a redundant copy");
  cache.checkInvariants();
}

// A state with a RAM copy at the block, counted in or out as StateCache
// counts it: its entry, its RAM copy's tail, and its marks.
void countRamState(KvCache &cache, uint64_t block, bool added, const KvCache::TailUnits &units = {}) {
  if (added) {
    cache.countState(block, true, false);
    cache.countRamState(block, true, units);
    cache.setStateMarks(block, {.needed = true}, true);
  } else {
    cache.setStateMarks(block, {}, false);
    cache.countRamState(block, false);
    cache.countState(block, false, false);
  }
}

// With a window of three pages a state's tail counts on the three blocks that end at its block, and a state's
// removal takes its count off what its tail alone held; a block takes the page of a writer that computed it
// again, its copy then one of another command's K/V, unless a write is reading its own.
void testStateTailsCountOnBoundedWindows() {
  test::TestKvStorage storage(32, 100, 4);
  KvPool pool(storage, 4);
  CacheRecency recency;
  KvCache cache(pool, recency, false, false, 3);
  auto acquired = pool.acquirePages(12);
  require(acquired.granted(), "test pages were not acquired");
  std::vector<uint64_t> chain;
  for (uint32_t index = 0; index < 10; ++index)
    chain.push_back(cache.insert(index ? chain.back() : 0, page(100 + index), acquired.pages[index], {}).id);
  countRamState(cache, chain[9], true);
  require(!cache.previousState(chain[9], 3), "a new state had an ancestor before it was published");
  countRamState(cache, chain[7], true);
  require(!cache.previousState(chain[9], 1) && cache.previousState(chain[9], 2) == chain[7],
          "inserting a nearer state left a stale predecessor or crossed the spacing");
  countRamState(cache, chain[8], true);
  require(cache.previousState(chain[9], 2) == chain[8], "an inserted intermediate state was skipped");
  countRamState(cache, chain[8], false);
  require(cache.previousState(chain[9], 2) == chain[7], "a removed state remained a predecessor");
  require(cache.pinnedBlocks() == 5 && cache.tailHeld(chain[5]) && !cache.tailHeld(chain[4]),
          "two states two blocks apart did not count on five blocks");
  countRamState(cache, chain[9], false);
  require(cache.pinnedBlocks() == 3 && !cache.tailHeld(chain[8]) && cache.tailHeld(chain[7]) &&
              cache.tailHeld(chain[5]),
          "a state's removal did not take its count off what its tail alone held");
  cache.checkInvariants();

  // Block 3 has a copy; block 4 is being written.
  cache.setSlot(chain[3], std::make_shared<FakeSlot>());
  cache.setSlot(chain[4], std::make_shared<FakeSlot>());
  cache.setTransfer(chain[4], KvCache::Transfer::Draining);
  const uint32_t before = cache.page(chain[3]);
  require(cache.insert(chain[2], page(103), acquired.pages[10], {}).physicalPage == acquired.pages[10] &&
              cache.page(chain[3]) == acquired.pages[10] && cache.blockOn(before) == 0 && cache.slot(chain[3]) &&
              !cache.kvCopied(chain[3]) && cache.upgrades() == 1,
          "a block did not take the writer's page, or took its copy for one of that page");
  require(cache.insert(chain[3], page(104), acquired.pages[11], {}).physicalPage == acquired.pages[11] &&
              cache.page(chain[4]) != acquired.pages[11] && cache.upgrades() == 1,
          "a block being written took the writer's page");
  cache.setTransfer(chain[4], KvCache::Transfer::None);
  cache.checkInvariants();
}

// A block holds its window unit while a state's tail holds it: with a window of two blocks and units of two pages,
// a new block takes its base page alone; the first pin takes its lane's unit and the last gives it up,
// its pages free once no request holds them; a transfer keeps a unit past its last pin until it ends; a writer
// that computes a block again gives it its unit only where a tail holds it; and freedBy names, release by
// release, the units each frees, a unit two tails share at the second.
void testWindowUnitsLiveWhileATailHoldsThem() {
  test::TestKvStorage storage(64, 100, 4);
  KvPool pool(storage, 4);
  CacheRecency recency;
  KvCache cache(pool, recency, false, false, 2, 2);
  auto acquired = pool.acquirePages(24);
  require(acquired.granted(), "test pages were not acquired");
  const auto unit = [&](uint32_t index) {
    return std::vector<uint32_t>{acquired.pages[8 + 2 * index], acquired.pages[9 + 2 * index]};
  };
  std::vector<uint64_t> chain;
  for (uint32_t index = 0; index < 4; ++index) {
    const std::vector<uint32_t> window = unit(index);
    chain.push_back(cache.insert(index ? chain.back() : 0, page(200 + index), acquired.pages[index], {}, window).id);
  }
  require(cache.windowUnits() == 0 && !cache.holdsUnit(chain[3]), "a new block took its writer's unit");
  // The requests let go of every page; the blocks own their base pages.
  for (const uint32_t each : acquired.pages)
    pool.releasePage(each, false);
  countRamState(cache, chain[3], true, {{chain[2], unit(2)}, {chain[3], unit(3)}});
  require(cache.windowUnits() == 2 && cache.holdsUnit(chain[2]) && cache.holdsUnit(chain[3]) &&
              cache.window(chain[3])[0] == unit(3)[0] && cache.blockOn(unit(2)[1]) == chain[2],
          "a state's tail did not take its lane's units");
  countRamState(cache, chain[2], true, {{chain[1], unit(1)}});
  const auto owners = cache.tailOwners(chain[2]);
  require(owners.size() == 2 && std::ranges::count(owners, chain[2]) == 1 &&
              std::ranges::count(owners, chain[3]) == 1 && !cache.hasTailUnit(chain[2], true),
          "overlapping states did not share one idle unit");
  cache.checkInvariants();
  // Releases in turn: the state at 3 frees block 3's unit; block 2's two
  // tails share, so the second release frees it, with block 1's.
  KvCache::Gone gone;
  require(cache.freedBy(chain[3], gone, {.ram = true}).now == std::vector<uint64_t>{chain[3]} &&
              cache.freedBy(chain[2], gone, {.ram = true}).now == std::vector<uint64_t>{chain[2], chain[1]},
          "freedBy did not name each release's units, the shared one at the second");
  const uint32_t free = pool.freePageCount();
  cache.setSlot(chain[3], std::make_shared<FakeSlot>());
  cache.setTransfer(chain[3], KvCache::Transfer::Draining);
  countRamState(cache, chain[3], false);
  require(cache.tailOwners(chain[3]).empty() && cache.tailOwners(chain[2]).size() == 1 &&
              cache.tailOwners(chain[2]).front() == chain[2] && !cache.hasTailUnit(chain[3], false),
          "the transfer retained a departed owner");
  require(cache.holdsUnit(chain[3]) && pool.freePageCount() == free,
          "a unit a transfer moves went with its last pin");
  cache.setTransfer(chain[3], KvCache::Transfer::None);
  require(!cache.holdsUnit(chain[3]) && pool.freePageCount() == free + 2 && cache.unitsFreed() == 1,
          "the unit did not go free as its transfer ended");
  cache.checkInvariants();
  // A writer computes blocks 2 and 3 again: block 2, which a tail holds,
  // takes its unit; block 3 its base page alone.
  auto writer = pool.acquirePages(6);
  require(writer.granted(), "writer pages were not acquired");
  const std::vector<uint32_t> writerUnit2{writer.pages[2], writer.pages[3]}, writerUnit3{writer.pages[4], writer.pages[5]};
  static_cast<void>(cache.insert(chain[1], page(202), writer.pages[0], {}, writerUnit2));
  static_cast<void>(cache.insert(chain[2], page(203), writer.pages[1], {}, writerUnit3));
  require(cache.hasTailUnit(chain[2], true), "a writer's active base did not update the tail");
  require(cache.window(chain[2])[0] == writerUnit2[0] && !cache.holdsUnit(chain[3]) && cache.upgrades() == 2,
          "a writer gave its unit to a block no tail holds, or kept it from one a tail holds");
  countRamState(cache, chain[2], false);
  require(cache.windowUnits() == 0, "the last state's release kept a unit");
  for (const uint32_t each : writer.pages)
    pool.releasePage(each, false);
  cache.checkInvariants();
}

// A writer moves onto its block's page while a write reads it and keeps its own while a restore
// fills it; an adopted disk-only block's copy of another command's K/V is no active KV.
void testWritersAndTheContentOfABlock() {
  for (const bool spill : {true, false}) {
    test::TestKvStorage storage(8, 100, 1, 10);
    KvPool pool(storage, 8);
    CacheRecency recency;
    KvCache cache(pool, recency, spill);
    auto acquired = pool.acquirePages(4);
    require(acquired.granted(), "test pages were not acquired");
    auto root = cache.insert(0, page(71), acquired.pages[0], {});
    cache.setSlot(root.id, std::make_shared<FakeSlot>());
    cache.setTransfer(root.id, KvCache::Transfer::Draining);
    require(cache.insert(0, page(71), acquired.pages[1], {}).physicalPage == acquired.pages[0],
            "a writer kept its own page beside a page being written");
    cache.setTransfer(root.id, KvCache::Transfer::None);
    cache.setTransfer(root.id, KvCache::Transfer::Filling);
    require(cache.insert(0, page(71), acquired.pages[1], {}).physicalPage == acquired.pages[1],
            "a writer moved onto a page being filled");
    cache.setTransfer(root.id, KvCache::Transfer::None);

    auto leaf = cache.insert(root.id, page(72), acquired.pages[2], {});
    cache.setSlot(leaf.id, std::make_shared<FakeSlot>());
    cache.unholdPage(acquired.pages[2]);
    cache.dropPage(leaf.id);
    const auto adopted = cache.insert(root.id, page(72), acquired.pages[3], {});
    require(adopted.id == leaf.id && adopted.physicalPage == acquired.pages[3] && cache.slot(leaf.id) &&
                !cache.kvCopied(leaf.id) && cache.diskBlocks() == 2,
            "a disk-only block a writer filled gave its copy up, or took it for a copy of the page");
    const auto redundant = cache.diskCandidate(true);
    require(cache.held(leaf.id) == spill && cache.heldCopyBytes() == (spill ? 100u : 0u) && redundant &&
                redundant->id == (spill ? leaf.id : root.id),
            "a copy of another command's K/V beside a held page was active KV, or quota could not take it");
    cache.checkInvariants();
    cache.unholdPage(acquired.pages[3]);
    cache.dropPage(leaf.id);
    require(cache.kvCopied(leaf.id), "the copy of a block without its page did not hold its K/V");
    const auto writer = pool.acquirePages(1);
    require(writer.granted() && cache.insert(root.id, page(72), writer.pages[0], {}).id == leaf.id &&
                !cache.kvCopied(leaf.id),
            "a disk-only block a writer filled again took its copy for one of the page");
    cache.setSlot(leaf.id, std::make_shared<FakeSlot>());
    require(cache.kvCopied(leaf.id) && cache.rewrites() == 1 && cache.heldCopyBytes() == (spill ? 200u : 0u),
            "a copy of the page did not replace the copy of another command's K/V as active KV");
    for (const uint32_t held : {acquired.pages[0], acquired.pages[1], writer.pages[0]})
      cache.unholdPage(held);
    cache.checkInvariants();
  }
}

// A copy leaves with its block once the last request holding it lets go; a reader that outlives
// them, as a command's cut does, keeps the slot until it lets go.
void testCopiesLeaveWithTheirBlocks() {
  test::TestKvStorage storage(8, 100, 1, 10);
  KvPool pool(storage, 8);
  CacheRecency recency;
  KvCache cache(pool, recency, true);
  auto acquired = pool.acquirePages(2);
  require(acquired.granted(), "test pages were not acquired");
  auto root = cache.insert(0, page(81), acquired.pages[0], {});
  auto leaf = cache.insert(root.id, page(82), acquired.pages[1], {});
  cache.setSlot(leaf.id, std::make_shared<FakeSlot>());
  cache.poison(leaf.id);
  require(cache.contains(leaf.id) && cache.slot(leaf.id) && cache.diskBlocks() == 1,
          "a held poisoned block lost its copy");
  cache.unholdPage(acquired.pages[1]);
  require(!cache.contains(leaf.id) && cache.diskBlocks() == 0,
          "a poisoned block outlived the last request that held it");

  cache.setSlot(root.id, std::make_shared<FakeSlot>());
  cache.setSlot(root.id, nullptr);
  cache.setSlot(root.id, std::make_shared<FakeSlot>());
  require(cache.rewrites() == 1, "a block written again after its copy went was not counted");
  std::shared_ptr<model::KvDiskSlot> reader = cache.slot(root.id);
  const std::weak_ptr<model::KvDiskSlot> slot = reader;
  cache.checkInvariants();
  cache.unholdPage(acquired.pages[0]);
  rejects([&] { cache.checkInvariants(); }, "has no reader",
          "a copy whose block nothing holds kept a reader unnoticed");
  cache.erase(root.id);
  require(!cache.contains(root.id) && cache.diskBlocks() == 0 && !slot.expired(),
          "a block whose copy a reader holds did not leave, or took the copy from the reader");
  reader.reset();
  require(slot.expired(), "the copy outlived its last reader");
  cache.checkInvariants();
}
} // namespace

int main() {
  try {
    testExactChainedBlocksAndPhysicalOwnership();
    testImageIdentityKeysBlocks();
    testBlockIdentitiesArePinned();
    testErasedLeafParentInheritsRecency();
    testInputValidation();
    testCandidateOrderThroughChurn();
    testSubtreeThroughChurn();
    testDiskTierTransitions();
    testActivePageRestoresTheLatestReasons();
    testPageReachFollowsItsRule();
    testDiskOnlyAdoptionAndPoison();
    testMatchableExcludesPoisonedBlocks();
    testRequestsHoldTheirBlocks();
    testSpilledBlocksTakeTheirPagesForm();
    testStateTailsCountOnBoundedWindows();
    testWindowUnitsLiveWhileATailHoldsThem();
    testWindowWriteOrders();
    testWritersAndTheContentOfABlock();
    testCopiesLeaveWithTheirBlocks();
    std::cout << "KV page cache tests passed\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "KV page cache test failed: " << error.what() << '\n';
    return 1;
  }
}
