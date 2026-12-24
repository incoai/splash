#include "Checked.hpp"
#include "MemoryPasses.hpp"
#include "TestCache.hpp"
#include "TestChecks.hpp"
#include "TestKvPool.hpp"
#include "TestKvTier.hpp"
#include "TestWriteBudget.hpp"
#include "engine/Cache.hpp"
#include "model/Model.hpp"
#include "model/SlotFile.hpp"

#include <algorithm>
#include <chrono>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace splash;
using namespace splash::engine;

namespace {

using splash::test::rejects;
using splash::test::require;

class TestState final : public CompositeState {
public:
  explicit TestState(uint64_t byteCount) : byteCount_(byteCount) {}
  [[nodiscard]] uint64_t bytes() const noexcept override { return byteCount_; }

private:
  uint64_t byteCount_;
};

struct TransferControl {
  bool ready = false;
  bool success = true;
  uint32_t slots = 0;
  uint32_t capacity = 2;
  // The write budget the states' file shares with the KV tier, if any.
  std::shared_ptr<const model::DiskBudget> writeBudget;
  // The states whose RAM copy went: their buffers are back in the model's
  // pool, as a model state's are once its RAM copy goes.
  uint32_t pooled = 0;
  // What the model's pool releases once `states` more buffers return to it
  // (MemoryLedger::setBufferBytes), at 100 bytes a state.
  [[nodiscard]] uint64_t poolBytes(uint32_t states) const noexcept { return uint64_t{pooled + states} * 100; }
};

// A write the tier admits while the quota has a slot; its disk copy holds
// that slot until it is dropped.
std::unique_ptr<StateOffload> writeState(const std::shared_ptr<TransferControl> &control);

class TieredState final : public CompositeState {
public:
  TieredState(std::shared_ptr<TransferControl> control, bool disk = false)
      : control_(std::move(control)), disk_(disk) { if (disk_) ++control_->slots; }
  ~TieredState() override {
    if (disk_)
      --control_->slots;
    else
      ++control_->pooled;
  }
  uint64_t bytes() const noexcept override { return 100; }
  uint64_t residentBytes() const noexcept override { return disk_ ? 0 : bytes(); }
  bool writable() const noexcept override { return !disk_; }
  bool canOffload() const noexcept override {
    return !disk_ && (!control_->writeBudget || control_->writeBudget->admits());
  }
  std::unique_ptr<StateOffload> offload(std::function<void()>) const override {
    return writeState(control_);
  }
  std::unique_ptr<StateOffload> persist(std::function<void()>) const override {
    return writeState(control_);
  }
private:
  std::shared_ptr<TransferControl> control_;
  bool disk_;
};

std::unique_ptr<StateOffload> writeState(const std::shared_ptr<TransferControl> &control) {
  if (control->slots >= control->capacity) return {};
  struct Ticket final : StateOffload {
    std::shared_ptr<TransferControl> control;
    std::shared_ptr<const CompositeState> disk;
    bool ready() const noexcept override { return control->ready; }
    bool finish() override { return control->success; }
    const std::shared_ptr<const CompositeState> &state() const noexcept override {
      return disk;
    }
  };
  auto ticket = std::make_unique<Ticket>();
  ticket->control = control;
  ticket->disk = std::make_shared<TieredState>(control, true);
  return ticket;
}

struct SharedBudget {
  static constexpr uint64_t capacity = 600;
  uint64_t used = 0;

  bool acquire(uint64_t bytes) {
    if (bytes > capacity - used)
      return false;
    used += bytes;
    return true;
  }

  void release(uint64_t bytes) { used -= bytes; }
};

class BudgetState final : public CompositeState {
public:
  explicit BudgetState(SharedBudget &budget) : budget_(budget) {
    require(budget_.acquire(bytes()), "fixture state exceeded shared budget");
  }
  ~BudgetState() override { budget_.release(bytes()); }
  uint64_t bytes() const noexcept override { return 200; }

private:
  SharedBudget &budget_;
};

// What the ledger answers the claim a refused admission makes, the cache its
// only source (test::freeFromCache): the pages it lacks beyond the free ones,
// as the engine asks for them (Engine's inPlace).
FreeResult askLedger(engine::Cache &cache, const TokenAdmission &refused) {
  const uint32_t lacking = refused.additionalPages - std::min(refused.additionalPages, refused.availablePages);
  return test::freeFromCache(cache, test::kInServiceGrowth, {.pages = lacking, .form = refused.form});
}

// An admission made the way the engine makes it, and the ledger's answer to
// its last refusal: Met once the pages fit (or at once), else Pending while
// what lands covers what it lacks, Short when nothing does.
struct Admitted final {
  TokenAdmission admission;
  FreeOutcome ledger = FreeOutcome::Met;
  [[nodiscard]] bool granted() const noexcept { return admission.granted(); }
};

// Admits pages the way the engine does: each refusal asks the ledger for the
// pages it lacks (askLedger), until the pages fit or the ledger answers
// other than Met.
Admitted admitLikeEngine(engine::Cache &cache, const std::function<TokenAdmission()> &attempt) {
  Admitted admitted{attempt()};
  while (!admitted.granted()) {
    admitted.ledger = askLedger(cache, admitted.admission).outcome;
    if (admitted.ledger != FreeOutcome::Met)
      break;
    admitted.admission = attempt();
  }
  return admitted;
}

Admitted admitTokens(engine::Cache &cache, uint64_t requestId, uint64_t tokens) {
  return admitLikeEngine(cache, [&] { return cache.ensureTokens(requestId, tokens); });
}

Admitted admitRestore(engine::Cache &cache, uint64_t requestId,
                            const CacheLookup &lookup) {
  return admitLikeEngine(cache, [&] { return cache.restoreRequest(requestId, lookup); });
}

// A claim for one state's buffers that may take every class; returns the
// bytes of state RAM it let go of.
uint64_t reclaimStateBytes(engine::Cache &cache) {
  const uint64_t before = cache.snapshot().stateCache.bytes;
  require(test::stateStep(cache, ReclaimClass::InUse).gave(), "the claim took no state");
  return before - cache.snapshot().stateCache.bytes;
}

// Claims for an extent's bytes until none takes anything.
void reclaimEverything(engine::Cache &cache) {
  while (test::releaseStep(cache).gave()) {
  }
}

// Four pages, all allocated, and a budget of no more.
struct CacheFixture {
  test::TestKvStorage storage{5, 100, 1};
  KvPool pool{storage, 4};
  engine::Cache cache;
  std::vector<uint32_t> prompt;
  std::vector<uint64_t> blocks;

  // With running, the request that cached the chain stays unfinished, so
  // none of its KV is a victim, as for a request publishing its states.
  explicit CacheFixture(engine::KvTier *tier = nullptr, bool running = false,
                        std::shared_ptr<model::DiskBudget> budget = nullptr)
      : cache(pool, tier, std::move(budget)) {
    storage.budgetPages = 4;
    for (uint32_t block = 0; block < 4; ++block) {
      for (uint32_t row = 0; row < KvCache::pageTokens; ++row)
        prompt.push_back(1000 + block * 100 + row);
    }
    prompt.push_back(9999);
    cache.beginRequest(1);
    require(admitTokens(cache, 1, 128).granted(),
            "fixture KV pages were not acquired");
    cache.publishCommittedBlocks(1, prompt, 128, {});
    for (uint32_t boundary = 32; boundary <= 128; boundary += 32)
      blocks.push_back(cache.blockAt(1, boundary));
    if (!running)
      cache.endRequest(1);
  }

  void publish(uint32_t block, uint64_t bytes = 100) {
    cache.publishCompositeState(blocks.at(block),
                                std::make_shared<TestState>(bytes), false);
  }

  engine::CacheLookup lookup(uint32_t tokens) {
    return cache.lookup(std::span<const uint32_t>(prompt).first(tokens), {});
  }
};

// Four one-page prefixes, each cached by a request of its own, on four pages,
// all allocated, and a budget of no more. With continued, each prompt runs
// one token past its page, so a lookup can match the page. A tier's copies
// count against `budget`, if any.
struct Prefixes {
  test::TestKvStorage storage{5, 100, 1};
  KvPool pool{storage, 4};
  engine::Cache cache;
  std::array<std::vector<uint32_t>, 4> prompts;
  std::array<uint64_t, 4> blocks{};

  explicit Prefixes(test::TestKvTier *tier = nullptr, bool continued = true,
                    std::shared_ptr<model::DiskBudget> budget = nullptr)
      : cache(pool, tier, std::move(budget)) {
    storage.budgetPages = 4;
    for (uint32_t i = 0; i < prompts.size(); ++i) {
      prompts[i].assign(KvCache::pageTokens, 1000 + i);
      cache.beginRequest(i + 1);
      require(admitTokens(cache, i + 1, KvCache::pageTokens).granted(), "prefix KV failed");
      blocks[i] = test::publishBlocks(cache, i + 1, prompts[i], KvCache::pageTokens);
      cache.endRequest(i + 1);
      if (continued)
        prompts[i].push_back(9999);
    }
  }
  engine::CacheLookup lookup(uint32_t index) { return cache.lookup(prompts[index], {}); }
};

// Demotes the oldest leaves one at a time, each copy landing before the next
// starts.
void demoteLeaves(engine::Cache &cache, test::TestKvTier &tier, uint32_t leaves) {
  for (uint32_t i = 0; i < leaves; ++i) {
    require(test::evictStep(cache).gave(),
            "KV demotion did not start");
    tier.complete();
    require(cache.pollTransfers(), "KV demotion did not finish");
  }
}

void testSchedulingProbeDoesNotChangeCachePolicy() {
  CacheFixture fixture;
  const auto cachedTokens = [&](std::span<const uint32_t> prompt) {
    return fixture.cache.probe(prompt, {}).cachedTokens();
  };
  require(cachedTokens(fixture.prompt) == 0,
          "KV without recurrent state was counted as reusable work");
  fixture.publish(0);
  fixture.publish(3);
  const auto prefix = std::span<const uint32_t>(fixture.prompt).first(33);
  require(cachedTokens(prefix) == 32 && cachedTokens(fixture.prompt) == 128 &&
              fixture.cache.snapshot().stateCache.pinned == 0 &&
              fixture.cache.snapshot().lookup.kvHitTokens == 0,
          "scheduling probe pinned a lease or counted a cache hit");
  require(test::stateStep(fixture.cache).gave() && cachedTokens(prefix) == 0 &&
              cachedTokens(fixture.prompt) == 128,
          "scheduling probe refreshed the oldest state's eviction order");
}

void testValidAdmissionProbePreservesLookupAndAccounting() {
  CacheFixture fixture;
  fixture.publish(0);
  fixture.publish(2);
  const CacheProbe probe = fixture.cache.probe(fixture.prompt, {});
  const auto before = fixture.cache.snapshot();
  require(probe.cachedTokens() == 96 && before.stateCache.pinned == 0 &&
              before.lookup.kvHitTokens == 0,
          "admission probe changed cache ownership or accounting");
  auto lookup = fixture.cache.lookup(fixture.prompt, {}, &probe);
  require(lookup.kvBoundary == 128 && lookup.resumeBoundary() == 96 &&
              lookup.junctionBoundary == 0,
          "valid admission probe lost the deepest state or KV tail");
  fixture.cache.recordLookup(lookup);
  const auto after = fixture.cache.snapshot();
  require(after.lookup.kvHitTokens == 128 && after.lookup.lazyJunctions == 0 &&
              after.stateCache.pinned == 1,
          "admission probe changed lookup accounting or lease ownership");
}

// A kept probe hashes nothing while the KV graph is unchanged, and after a change only from the
// first block that no longer matches.
void testProbeRefreshFollowsTheGraph() {
  {
    CacheFixture fixture;
    const auto hashed = [&] { return fixture.cache.snapshot().lookup.probeHashedBlocks; };
    fixture.publish(1);
    CacheProbe probe = fixture.cache.probe(fixture.prompt, {});
    require(probe.cachedTokens() == 64 && hashed() == 4, "the probe missed its state");
    fixture.publish(3);
    fixture.cache.refresh(probe, fixture.prompt, {});
    require(probe.cachedTokens() == 128 && hashed() == 4,
            "a refresh missed a new state or hashed an unchanged graph");
  }
  {
    CacheFixture fixture;
    engine::Cache &cache = fixture.cache;
    const auto hashed = [&] { return cache.snapshot().lookup.probeHashedBlocks; };
    fixture.publish(2);
    CacheProbe probe = cache.probe(fixture.prompt, {});
    require(probe.cachedTokens() == 96 &&
                test::evictStep(cache).gave() &&
                cache.snapshot().pool.pagesPrefix == 3,
            "KV eviction fixture did not evict the cached tail");
    cache.refresh(probe, fixture.prompt, {});
    auto probed = cache.lookup(fixture.prompt, {}, &probe);
    auto fresh = cache.lookup(fixture.prompt, {});
    require(probe.cachedTokens() == 96 && hashed() == 5 && probed.kvBoundary == 96 &&
                probed.kvBoundary == fresh.kvBoundary &&
                probed.resumeBoundary() == fresh.resumeBoundary(),
            "a refresh kept an evicted block or re-hashed the blocks that stayed");
    fresh = {};
    // The tail comes back, written by a request that continues the chain.
    cache.beginRequest(2);
    require(admitRestore(cache, 2, probed).granted() && admitTokens(cache, 2, 128).granted(),
            "the tail's page was not acquired");
    probed = {};
    cache.publishCommittedBlocks(2, fixture.prompt, 128, {});
    cache.endRequest(2);
    cache.refresh(probe, fixture.prompt, {});
    require(hashed() == 6 && cache.lookup(fixture.prompt, {}, &probe).kvBoundary == 128,
            "a refresh hashed more than the page that came back");
  }
  {
    // The chain's middle block fails its restore while the block below it
    // comes back: the chain ends above the poisoned block.
    test::TestKvTier tier;
    CacheFixture fixture(&tier);
    engine::Cache &cache = fixture.cache;
    auto control = std::make_shared<TransferControl>();
    control->ready = true;
    cache.publishCompositeState(fixture.blocks[3], std::make_shared<TieredState>(control), false);
    require(test::stateStep(cache).gave() && cache.pollTransfers(),
            "state was not written");
    demoteLeaves(cache, tier, 2);
    CacheProbe probe = cache.probe(fixture.prompt, {});
    require(probe.cachedTokens() == 128, "the probe missed the state on disk");
    tier.transferLimit = 1;
    auto lookup = cache.lookup(fixture.prompt, {});
    cache.beginRequest(2);
    require(admitRestore(cache, 2, lookup).granted() && tier.restores == 1,
            "restore was denied");
    tier.complete(false);
    static_cast<void>(cache.pollTransfers());
    tier.complete();
    require(cache.pollTransfers() && tier.restores == 2 &&
                cache.kvRestoreStatus(2) == KvRestoreStatus::Failed,
            "the failed read was not reported");
    require(probe.restoredChain().size() == 2,
            "a live tip hid its poisoned ancestor from the waiting start");
    const uint64_t before = cache.snapshot().lookup.probeHashedBlocks;
    cache.refresh(probe, fixture.prompt, {});
    require(probe.cachedTokens() == 0 &&
                cache.snapshot().lookup.probeHashedBlocks == before + 1 &&
                cache.lookup(fixture.prompt, {}, &probe).kvBoundary == 64,
            "a refresh matched through a poisoned block");
    lookup = {};
    cache.endRequest(2);
  }
}

void testProbeRechecksStateChanges() {
  CacheFixture fixture;
  fixture.publish(3);
  fixture.publish(2);
  fixture.publish(0);
  const CacheProbe probe = fixture.cache.probe(fixture.prompt, {});
  // The state at the first block is history behind the one at the third, which a request went on from to the
  // deepest, and goes first.
  require(probe.cachedTokens() == 128 && test::stateStep(fixture.cache).gave() &&
              fixture.cache.lookup(fixture.prompt, {}, &probe).resumeBoundary() == 128,
          "state eviction fixture did not remove the superseded state first");
  require(test::stateStep(fixture.cache).gave() && test::stateStep(fixture.cache).gave(),
          "state eviction fixture did not remove the other states");
  auto lookup = fixture.cache.lookup(fixture.prompt, {}, &probe);
  require(lookup.kvBoundary == 128 && lookup.resumeBoundary() == 0,
          "admission probe reused an evicted state");
  lookup.state.reset();

  CacheFixture published;
  const CacheProbe cold = published.cache.probe(published.prompt, {});
  published.publish(2);
  auto newlyPublished = published.cache.lookup(published.prompt, {}, &cold);
  require(cold.cachedTokens() == 0 && newlyPublished.resumeBoundary() == 96,
          "admission probe missed a state published after preview");
}

void testProbeFallsBackWhenKvChanges() {
  CacheFixture fixture;
  fixture.publish(0);
  const CacheProbe probe = fixture.cache.probe(fixture.prompt, {});
  require(
      test::evictStep(fixture.cache).gave() &&
          fixture.cache.snapshot().pool.pagesPrefix == 3,
      "KV eviction fixture did not evict the cached tail");
  auto lookup = fixture.cache.lookup(fixture.prompt, {}, &probe);
  require(lookup.kvBoundary == 96 && lookup.resumeBoundary() == 32,
          "admission probe reused an evicted KV block");

  test::TestKvStorage storage{1, 100, 1};
  KvPool pool{storage, 1};
  engine::Cache cache{pool, nullptr, nullptr};
  std::vector<uint32_t> prompt(33, 77);
  const CacheProbe cold = cache.probe(prompt, {});
  require(cold.cachedTokens() == 0, "cold admission probe found cached work");
  cache.beginRequest(1);
  require(admitTokens(cache, 1, 32).granted(), "new KV page was not acquired");
  const uint64_t block = test::publishBlocks(cache, 1, prompt, 32);
  cache.publishCompositeState(block, std::make_shared<TestState>(100), false);
  cache.endRequest(1);
  auto newlyCached = cache.lookup(prompt, {}, &cold);
  require(newlyCached.kvBoundary == 32 &&
              newlyCached.resumeBoundary() == 32,
          "cold probe hid a prefix published after preview");
}

void testProbeBindsImageIdentity() {
  test::TestKvStorage storage{1, 100, 1};
  KvPool pool{storage, 1};
  engine::Cache cache{pool, nullptr, nullptr};
  std::vector<uint32_t> prompt(33, 77);
  const ImageSpan image{0, 32, 1, 1, 101, 202};
  const std::span<const ImageSpan> images(&image, 1);
  cache.beginRequest(1);
  require(admitTokens(cache, 1, 32).granted(), "image KV page was not acquired");
  const uint64_t block = test::publishBlocks(cache, 1, prompt, 32, {images, {}});
  cache.publishCompositeState(block, std::make_shared<TestState>(100), false);
  cache.endRequest(1);
  const CacheProbe probe = cache.probe(prompt, {images, {}});
  const auto valid = cache.lookup(prompt, {images, {}}, &probe);
  require(valid.kvBoundary == 32 && valid.resumeBoundary() == 32,
          "matching image probe lost its cached prefix");
}

// A cache salt keys the first block: salted and unsalted prompts never match each other.
void testCacheSaltSeparatesPrompts() {
  const CacheSalt red{0x1111, 0x2222}, blue{0x3333, 0x4444};
  require(blockIdentity(0, 32, {}, {}) == BlockIdentity{} &&
              blockIdentity(0, 32, {}, red) != BlockIdentity{} &&
              blockIdentity(0, 32, {}, red) != blockIdentity(0, 32, {}, blue) &&
              blockIdentity(32, 32, {}, red) == BlockIdentity{},
          "a salt did not key the first block alone");
  test::TestKvStorage storage{8, 100, 1};
  KvPool pool{storage, 8};
  engine::Cache cache{pool, nullptr, nullptr};
  std::vector<uint32_t> prompt(65, 77);
  const auto publish = [&](uint64_t id, CacheSalt salt) {
    cache.beginRequest(id);
    require(admitTokens(cache, id, 64).granted(), "KV pages were not acquired");
    const uint64_t block = test::publishBlocks(cache, id, prompt, 64, {{}, salt});
    cache.publishCompositeState(block, std::make_shared<TestState>(100), false);
    cache.endRequest(id);
  };
  const auto cached = [&](CacheSalt salt) {
    return cache.lookup(prompt, {{}, salt}).resumeBoundary();
  };
  // Probes taken before the prompt is cached match it, once refreshed, only
  // under its salt, and a lookup takes the refreshed chain.
  CacheProbe probe = cache.probe(prompt, {{}, red});
  CacheProbe other = cache.probe(prompt, {{}, blue});
  publish(1, red);
  require(cached(red) == 64 && cached(blue) == 0 && cached({}) == 0,
          "a prompt cached under a salt matched another salt or none");
  cache.refresh(probe, prompt, {{}, red});
  cache.refresh(other, prompt, {{}, blue});
  require(probe.cachedTokens() == 64 && other.cachedTokens() == 0 &&
              cache.lookup(prompt, {{}, red}, &probe).resumeBoundary() == 64,
          "a refreshed probe matched across salts or lost its own");
  publish(3, blue);
  publish(2, {});
  require(cached({}) == 64 && cached(red) == 64 && cached(blue) == 64,
          "an unsalted prompt did not part from the salted ones");
}

void testProbeCannotCrossCaches() {
  test::TestKvStorage firstStorage{1, 100, 1};
  test::TestKvStorage secondStorage{1, 100, 1};
  KvPool firstPool{firstStorage, 1};
  KvPool secondPool{secondStorage, 1};
  engine::Cache first{firstPool, nullptr, nullptr};
  engine::Cache second{secondPool, nullptr, nullptr};
  const std::vector<uint32_t> firstPrompt(33, 11);
  const std::vector<uint32_t> secondPrompt(33, 22);
  const auto populate = [](engine::Cache &cache,
                           const std::vector<uint32_t> &prompt) {
    cache.beginRequest(1);
    require(admitTokens(cache, 1, 32).granted(), "KV page was not acquired");
    const uint64_t block = test::publishBlocks(cache, 1, prompt, 32);
    cache.publishCompositeState(block, std::make_shared<TestState>(100), false);
    cache.endRequest(1);
  };
  populate(first, firstPrompt);
  populate(second, secondPrompt);
  CacheProbe probe = first.probe(firstPrompt, {});
  const auto lookup = second.lookup(firstPrompt, {}, &probe);
  require(lookup.kvBoundary == 0 && lookup.resumeBoundary() == 0,
          "a probe from another cache reused a colliding block id");
  rejects([&] { second.refresh(probe, firstPrompt, {}); },
          "a scheduling probe belongs to another cache",
          "a probe from another cache was refreshed");
}

// A cut page table says from which page on it changed since the last cut (append, swap, restore);
// an unchanged list keeps its revision.
void testPageTableReportsWhatChanged() {
  test::TestKvStorage storage{8, 100, 1};
  KvPool pool{storage, 8};
  engine::Cache cache(pool, nullptr, nullptr);
  constexpr uint32_t page = KvCache::pageTokens;
  std::vector<uint32_t> prompt;
  for (uint32_t token = 0; token <= 2 * page; ++token)
    prompt.push_back(1000 + token);
  const auto cut = [&](uint64_t request) { return cache.cutPageTable(request); };

  cache.beginRequest(1);
  require(admitTokens(cache, 1, page).granted() && cache.pageTable(1).revision == 1 &&
              cut(1).revision == 1 && cache.pageTable(1).firstChanged == 0,
          "a request's first page did not start its revision");
  require(admitTokens(cache, 1, 2 * page).granted() && cut(1).revision == 2 &&
              cache.pageTable(1).firstChanged == 1 && cache.pageTable(1).pages.size() == 2,
          "an append did not report the length it grew from");
  require(admitTokens(cache, 1, page + 1).granted(), "held pages were denied");
  require(cache.publishCommittedBlocks(1, prompt, 2 * page, {}) == 0 && cut(1).revision == 2,
          "tokens on held pages or a request's own blocks moved its revision");
  cache.publishCompositeState(cache.blockAt(1, 2 * page), std::make_shared<TestState>(100), false);

  // A second request writes the same blocks into pages of its own, and
  // publishing each swaps it for the cached page and reports its tokens.
  cache.beginRequest(2);
  require(admitTokens(cache, 2, 2 * page).granted() && cut(2).revision == 1,
          "a second request's pages were denied");
  require(cache.publishCommittedBlocks(2, prompt, page, {}) == page && cut(2).revision == 2 &&
              cache.pageTable(2).firstChanged == 0 &&
              cache.pageTable(2).pages[0] == cache.pageTable(1).pages[0],
          "the first swapped block did not report its index or tokens");
  require(cache.publishCommittedBlocks(2, prompt, 2 * page, {}) == page && cut(2).revision == 3 &&
              cache.pageTable(2).firstChanged == 1 &&
              cache.pageTable(2).pages[1] == cache.pageTable(1).pages[1] && cut(1).revision == 2,
          "a swapped block did not report its index or tokens, or moved the writer's revision");
  cache.endRequest(2);
  cache.endRequest(1);

  cache.beginRequest(3);
  require(admitRestore(cache, 3, cache.lookup(prompt, {})).granted() && cut(3).revision == 1 &&
              cache.pageTable(3).firstChanged == 0 && cache.pageTable(3).pages.size() == 2,
          "a restore did not report its whole list");
  require(admitTokens(cache, 3, prompt.size()).granted() && cut(3).revision == 2 &&
              cache.pageTable(3).firstChanged == 2,
          "an append after a restore did not report the restored length");
  cache.endRequest(3);

  // Two changes before a cut: one revision, from the first page either
  // changed, which the view shows before the cut makes it the command's.
  cache.beginRequest(4);
  require(admitTokens(cache, 4, page).granted() && cut(4).revision == 1,
          "a fourth request's page was denied");
  require(admitTokens(cache, 4, 2 * page + 1).granted() &&
              cache.publishCommittedBlocks(4, prompt, page, {}) == page &&
              cache.pageTable(4).revision == 2 && cache.pageTable(4).firstChanged == 0,
          "two changes did not show as the next revision from the first change");
  const PageTableView coalesced = cut(4);
  require(coalesced.revision == 2 && coalesced.firstChanged == 0 && coalesced.pages.size() == 3 &&
              cut(4).revision == 2 && cut(4).firstChanged == 0,
          "two changes before a cut made more than one revision, or a cut without changes made one");
  cache.endRequest(4);
}

// A new page with rows the work does not write comes cleared; pages the work writes in full are not
// cleared.
void testNewPagesTheWorkDoesNotFillComeCleared() {
  test::TestKvStorage storage{16, 4096, 4};
  KvPool pool(storage, 0);
  engine::Cache cache(pool, nullptr, nullptr);
  std::fill(storage.content.begin(), storage.content.end(), 7);
  cache.beginRequest(1);
  require(cache.ensureTokens(1, 64).granted() && storage.cleared.empty(),
          "a target at a page boundary cleared a page");
  require(cache.ensureTokens(1, 70).granted(), "the tail page was not admitted");
  const PageTableState table = cache.pageTable(1);
  require(table.pages.size() == 3 &&
              storage.cleared == std::vector<uint32_t>{table.pages[2]} &&
              storage.content[table.pages[2]] == 0 &&
              storage.content[table.pages[0]] == 7 && storage.content[table.pages[1]] == 7,
          "the new tail page was not cleared, or a page written in full was");
  require(cache.ensureTokens(1, 90).granted() && storage.cleared.size() == 1,
          "a target inside the tail page cleared it again");
  // A resumed lane takes back pages past where its replay ends.
  cache.beginRequest(2);
  require(cache.ensureTokens(2, 160, 70).granted(), "the resumed pages were not admitted");
  const PageTableState resumed = cache.pageTable(2);
  require(resumed.pages.size() == 5 &&
              storage.cleared == std::vector<uint32_t>{table.pages[2], resumed.pages[2],
                                                       resumed.pages[3], resumed.pages[4]} &&
              storage.content[resumed.pages[1]] == 7,
          "a page the replay does not write in full was not cleared, or one it does was");
  cache.endRequest(2);
  cache.endRequest(1);
}

// A new tail block needs its base and every window page cleared, even
// where the reservation ends on a block boundary but the replay stops early.
void testWindowedTailPagesComeCleared() {
  for (const auto format : {kv::Format::Int8, kv::Format::BFloat16, kv::Format::Q4}) {
    const kv::Layout layout{52, 2, 128, format, 0, false, 2047, 0x7777777777777};
    const uint32_t unit = layout.windowUnitPages();
    test::TestKvStorage storage{64, layout.bytesPerModelPage(), 4};
    KvPool pool(storage, 0);
    engine::Cache cache(pool, nullptr, nullptr, std::nullopt, CacheWindowPolicy{layout.windowPages(), unit});
    std::ranges::fill(storage.content, 7);
    cache.beginRequest(1);
    cache.beginRequest(2);
    require(cache.ensureTokens(1, 32).granted() && storage.cleared.empty(), "a full block was cleared");
    require(cache.ensureTokens(1, 48).granted() && cache.ensureTokens(2, 64, 48).granted(),
            "a windowed tail was not admitted");
    require(storage.cleared.size() == 2 * (1 + unit), "a tail was not cleared once per page");
    for (const uint64_t id : {1u, 2u}) {
      const auto table = cache.pageTable(id);
      const auto check = [&](std::span<const uint32_t> pages) {
        require(pages.size() == 2 && storage.content.at(pages[0]) == 7 && storage.content.at(pages[1]) == 0,
                "a full page was cleared or a tail page was left stale");
      };
      check(table.pages);
      require(table.windows.size() == unit, "a tail block lost a window page");
      for (const auto &window : table.windows) check(window);
      cache.endRequest(id);
    }
    // A reservation for two whole blocks can run as several short commands.
    // Clear each newly short block once, preserving every committed prefix.
    storage.cleared.clear();
    cache.beginRequest(3);
    require(cache.ensureTokens(3, 64).granted() && storage.cleared.empty(), "a full reservation was cleared");
    const auto table = cache.cutPageTable(3, 0, 8);
    require(storage.cleared.size() == 1 + unit, "a shortened first block was not cleared");
    storage.content[table.pages.front()] = 9;
    static_cast<void>(cache.cutPageTable(3, 8, 8));
    require(storage.cleared.size() == 1 + unit, "a partially written block was cleared again");
    static_cast<void>(cache.cutPageTable(3, 16, 24));
    require(storage.cleared.size() == 2 * (1 + unit) && storage.content[table.pages.front()] == 9,
            "a later cut lost its prefix or left a stale tail");
    cache.endRequest(3);
  }
}

// Before the next chunk fills a block, the first chunk's attention reads
// the whole block. An attention tile is smaller than a page, and the ANE
// can cut a lane even inside a tile.
void testPrefillSplitClearsOnlyTheNewPartialBlock() {
  for (const uint32_t unit : {0u, 1u, 10u}) {
    test::TestKvStorage storage{64, 4096, 4};
    KvPool pool(storage, 0);
    std::optional<CacheWindowPolicy> window;
    if (unit) window = CacheWindowPolicy{64, unit};
    engine::Cache cache(pool, nullptr, nullptr, std::nullopt, window);
    cache.beginRequest(1);
    require(cache.ensureTokens(1, 96).granted(), "split prefill was not admitted");
    const auto table = cache.cutPageTable(1, 0, 96);
    for (const uint32_t split : {model::chunkPartRows(45, 96), 39u}) {
      std::ranges::fill(storage.content, 7);
      storage.cleared.clear();
      ModelBatchItem part{.tokenCount = split, .pageTable = table.pages, .windowTables = table.windows};
      part.clearSplitTail(storage, 96);
      const auto check = [&](std::span<const uint32_t> pages) {
        require(storage.content[pages[0]] == 7 && !storage.content[pages[1]] && storage.content[pages[2]] == 7,
                "a split prefill cleared the wrong block");
      };
      check(table.pages);
      for (const auto &pages : table.windows) check(pages);
      part.logicalPosition = split;
      part.tokenCount = 8;
      part.clearSplitTail(storage, 96);  // continues a block already written
      part.logicalPosition = 0;
      part.tokenCount = 64;
      part.clearSplitTail(storage, 96);  // ends on a page boundary
      part.tokenCount = split;
      part.clearSplitTail(storage, 48);  // the command's own partial block
      require(storage.cleared.size() == 1 + unit, "a split prefill cleared a block again");
    }
    cache.endRequest(1);
  }
}

void testCacheLookupAndOneTokenReplay() {
  CacheFixture fixture;
  fixture.publish(0);
  fixture.publish(2);

  auto full = fixture.cache.lookup(fixture.prompt, {});
  require(full.kvBoundary == 128 && full.resumeBoundary() == 96 &&
              full.junctionBoundary == 0 && full.state &&
              full.state->kvBlock() == fixture.blocks[2],
          "a lookup did not pair the cached KV prefix with the latest state within it");

  full.state.reset();
  auto exactEdge = fixture.lookup(128);
  require(exactEdge.kvBoundary == 96 && exactEdge.resumeBoundary() == 96 &&
              !exactEdge.junctionBoundary,
          "exact block-edge prompt did not replay one input token");

  auto shortPrompt = fixture.lookup(32);
  require(shortPrompt.kvBoundary == 0 && shortPrompt.resumeBoundary() == 0,
          "single-block prompt illegally became an exact hit");
}

// A prompt that branches off a cached chain asks for a junction at the branch point, and the next
// lookup resumes from it.
void testLazyJunctionMaterialization() {
  CacheFixture fixture;
  fixture.publish(0);
  fixture.publish(3);
  std::vector<uint32_t> branch(fixture.prompt.begin(), fixture.prompt.begin() + 64);
  branch.resize(97, 7);
  {
    auto first = fixture.cache.lookup(branch, {});
    require(first.kvBoundary == 64 && first.resumeBoundary() == 32 &&
                first.junctionBoundary == 64,
            "first branch lookup did not request lazy materialization");
  }
  fixture.publish(1);
  auto second = fixture.cache.lookup(branch, {});
  require(second.resumeBoundary() == 64 && !second.junctionBoundary,
          "second request did not resume from the lazy junction");
}

// A junction is asked for only at a real branch point, not where the chain ends or inside a
// stateless tail.
void testLazyJunctionOnlyAtABranchPoint() {
  CacheFixture fixture;
  fixture.publish(0);
  std::vector<uint32_t> branch(fixture.prompt.begin(), fixture.prompt.begin() + 64);
  branch.resize(97, 7);
  const auto junction = [&](std::span<const uint32_t> prompt) {
    auto lookup = fixture.cache.lookup(prompt, {});
    require(lookup.resumeBoundary() == 32, "the lookup did not resume from the state");
    fixture.cache.recordLookup(lookup);
    return lookup.junctionBoundary;
  };
  const auto lazyJunctions = [&] { return fixture.cache.snapshot().lookup.lazyJunctions; };
  require(junction(fixture.prompt) == 0 && lazyJunctions() == 0,
          "a chain end requested a lazy junction");
  require(junction(branch) == 0 && lazyJunctions() == 0,
          "a dead tail past the state requested a lazy junction");
  fixture.publish(3);
  require(junction(branch) == 64 && lazyJunctions() == 1,
          "a branch point with a state below did not request a lazy junction");
}

void testByteLruAndPins() {
  CacheFixture fixture;
  fixture.publish(0, 150);
  fixture.publish(1, 150);
  auto pinned = fixture.lookup(33);
  require(pinned.state.has_value(), "state pin failed");
  fixture.publish(2, 150);
  // Keep the only KV leaf state-backed so this assertion isolates state LRU;
  // a state-free KV leaf would go first.
  fixture.publish(3, 150);
  require(reclaimStateBytes(fixture.cache) == 150,
          "state LRU did not evict one unpinned entry");
  auto missingMiddle = fixture.lookup(65);
  auto newest = fixture.lookup(97);
  require(missingMiddle.resumeBoundary() == 32 &&
              newest.resumeBoundary() == 96 &&
              fixture.cache.snapshot().stateCache.pinned == 2,
          "state LRU evicted a pinned state or lost pin accounting");
  missingMiddle.state.reset();
  pinned.state.reset();
  newest.state.reset();
  require(reclaimStateBytes(fixture.cache) == 150,
          "released state pins did not restore LRU eligibility");
}

// A newer disposable checkpoint must not displace a warmed ordinary state
// during speculative reclaim.
void testCheckpointDoesNotOutrankTheResumePoint() {
  CacheFixture fixture;
  fixture.publish(0, 100);
  auto warm = fixture.lookup(33);
  require(warm.resumeBoundary() == 32, "the warm prefix did not resume");
  warm.state.reset();
  fixture.cache.publishCompositeState(fixture.blocks.at(2),
                                      std::make_shared<TestState>(100), true);
  // Growth, which keeps the resume point.
  const FreeResult step = test::freeFromCache(
      fixture.cache, {.cls = ClaimClass::Growth, .timing = NeedTiming::Immediate}, {.bytes = 1});
  const auto kept = fixture.cache.snapshot().stateCache;
  require(step.gave() && kept.entries == 1 && kept.checkpointEntries == 0,
          "a disposable checkpoint outranked the resume point");
  require(fixture.lookup(33).resumeBoundary() == 32,
          "the warm conversation lost its resumable prefix");
}

void testKvEvictionInvalidatesStateFirst() {
  CacheFixture fixture;
  fixture.publish(3);
  require(reclaimStateBytes(fixture.cache) == 100,
          "state was not reclaimed before its KV block");
  require(test::releaseStep(fixture.cache).nowBytes == 100 &&
              fixture.cache.lookup(fixture.prompt, {}).kvBoundary == 96,
          "KV leaf eviction did not remove the dependent prefix");

  CacheFixture pinnedFixture;
  pinnedFixture.publish(2);
  auto lease = pinnedFixture.lookup(97);
  require(lease.state.has_value(), "replacement state pin failed");
  reclaimEverything(pinnedFixture.cache);
  require(pinnedFixture.cache.snapshot().pool.pagesPrefix == 3 &&
              pinnedFixture.cache.snapshot().stateCache.entries == 1,
          "pinned composite state did not protect its KV dependency");
}

void testStatePublicationValidation() {
  CacheFixture fixture;
  fixture.publish(0);
  rejects([&] { fixture.publish(0); }, "duplicate composite state key",
          "a state was published twice at one block");
  rejects(
      [&] {
        fixture.cache.publishCompositeState(999, std::make_shared<TestState>(100), false);
      },
      "composite state KV block is unknown", "a state was published without its KV block");
  require(fixture.cache.snapshot().stateCache.entries == 1,
          "invalid state publication changed the cache");
}

void testDuplicateProbePromotesStateWithoutLookupAccounting() {
  CacheFixture fixture;
  fixture.publish(0, 100);
  fixture.publish(1, 200);
  fixture.publish(3, 300);
  const auto before = fixture.cache.snapshot();
  require(fixture.cache.reuseCompositeState(fixture.blocks[0], false),
          "resident publication probe missed an existing state");
  require(!fixture.cache.reuseCompositeState(fixture.blocks[2], false),
          "publication probe found a state that was never published");
  const auto probed = fixture.cache.snapshot();
  require(probed.lookup.kvHitTokens == before.lookup.kvHitTokens &&
              probed.lookup.stateDiskHits == before.lookup.stateDiskHits,
          "publication probe polluted restore hit/miss accounting");
  // A request went on from the state at the second block: the first two are history, the older by use first.
  fixture.publish(2, 250);
  require(reclaimStateBytes(fixture.cache) == 200,
          "publication probe did not promote the existing state in LRU");
}

void testUnifiedRecencyAndReleasedByteAccounting() {
  {
    CacheFixture fixture;
    fixture.publish(0, 150);
    const FreeResult reclaimed = test::releaseStep(fixture.cache);
    require(reclaimed.gave() && reclaimed.nowBytes == 100 &&
                fixture.cache.snapshot().pool.pagesPrefix == 3 &&
                fixture.cache.snapshot().stateCache.entries == 1,
            "global cache order did not select the older state-free KV leaf");
  }

  {
    // With the only leaf state-backed, the state is selected. Its eviction
    // releases nothing by itself: its buffers return to the model's pool.
    CacheFixture fixture;
    fixture.publish(3, 150);
    const FreeResult reclaimed = test::releaseStep(fixture.cache);
    require(reclaimed.gave() && reclaimed.stateBuffers && reclaimed.nowBytes == 0 &&
                fixture.cache.snapshot().stateCache.entries == 0 &&
                fixture.cache.snapshot().stateCache.bytes == 0 &&
                fixture.cache.snapshot().pool.pagesPrefix == 4,
            "the state was not evicted, or its eviction counted as released");
  }
}

// A finished request's decode tail past its state is dead KV and goes before the state.
void testFinishedRequestLeavesTailKvBeforeItsState() {
  test::TestKvStorage storage{4, 100, 1};
  KvPool pool{storage, 4};
  engine::Cache cache{pool, nullptr, nullptr};
  std::vector<uint32_t> prompt;
  for (uint32_t token = 0; token < 129; ++token)
    prompt.push_back(5000 + token);

  cache.beginRequest(1);
  require(admitTokens(cache, 1, 64).granted(),
          "prefix pages were not acquired");
  cache.publishCommittedBlocks(1, prompt, 64, {});
  const uint64_t stateBlock = cache.blockAt(1, 64);
  cache.publishCompositeState(stateBlock, std::make_shared<TestState>(100), false);
  require(admitTokens(cache, 1, 128).granted(), "tail pages were not acquired");
  cache.publishCommittedBlocks(1, prompt, 128, {});
  cache.endRequest(1);
  require(cache.snapshot().pool.pagesPrefix == 4 &&
              cache.snapshot().stateCache.entries == 1,
          "tail-before-state fixture geometry changed");

  for (uint32_t remaining : {3U, 2U}) {
    const FreeResult reclaimed = test::evictStep(cache);
    require(reclaimed.gave() && reclaimed.nowBytes == 0 &&
                cache.snapshot().pool.pagesPrefix == remaining &&
                cache.snapshot().stateCache.entries == 1,
            "finished request's state was evicted before its KV tail");
  }
  require(cache.lookup(prompt, {}).resumeBoundary() == 64,
          "state did not survive the eviction of the decode tail");
  const FreeResult state =
      test::evictStep(cache);
  require(state.gave() && state.stateBuffers &&
              cache.snapshot().stateCache.entries == 0 &&
              cache.snapshot().pool.pagesPrefix == 2,
          "state was not evicted once its block became the oldest leaf");
  const FreeResult leaf =
      test::evictStep(cache);
  require(leaf.gave() && cache.snapshot().pool.pagesPrefix == 1,
          "state block was not evictable after its state left");
}

void testCheckpointLookupProbeDoesNotPromote() {
  CacheFixture fixture;
  const uint64_t block = fixture.blocks[0];
  fixture.cache.publishCompositeState(block, std::make_shared<TestState>(100),
                                      true);
  const StateCheckpoint checkpoint = fixture.cache.checkpointState(block);
  {
    auto probe = fixture.lookup(33);
    require(probe.resumeBoundary() == 32 &&
                !fixture.cache.retireCheckpointState(checkpoint),
            "admission probe did not pin the candidate checkpoint");
  }
  require(fixture.cache.retireCheckpointState(checkpoint) &&
              fixture.cache.snapshot().stateCache.entries == 0,
          "unconsumed admission probe permanently promoted a checkpoint");
}

void testCheckpointRetirementRespectsUseAndPublicationIdentity() {
  CacheFixture fixture;
  const uint64_t block = fixture.blocks[1];
  const auto publish = [&] {
    fixture.cache.publishCompositeState(block, std::make_shared<TestState>(100),
                                        true);
    return fixture.cache.checkpointState(block);
  };
  const StateCheckpoint first = publish();
  require(fixture.cache.reuseCompositeState(block, true),
          "concurrent progress publication did not deduplicate");
  require(fixture.cache.retireCheckpointState(first) &&
              fixture.cache.snapshot().stateCache.entries == 0,
          "duplicate progress alone made a checkpoint permanent");

  const StateCheckpoint replacement = publish();
  require(fixture.cache.retireCheckpointState(first) &&
              fixture.cache.snapshot().stateCache.entries == 1 &&
              replacement.publication != first.publication,
          "stale checkpoint retirement removed a later publication");
  {
    auto lookup = fixture.lookup(65);
    require(lookup.resumeBoundary() == 64, "checkpoint could not be restored");
    fixture.cache.beginRequest(2);
    require(admitRestore(fixture.cache, 2, lookup).granted(), "restore pages were denied");
    fixture.cache.endRequest(2);
    require(!fixture.cache.retireCheckpointState(replacement) &&
                fixture.cache.snapshot().stateCache.entries == 1,
            "retirement removed a pinned restore checkpoint");
  }
  require(fixture.cache.retireCheckpointState(replacement) &&
              fixture.cache.snapshot().stateCache.entries == 0,
          "restoration made a checkpoint ineligible for rolling retirement");

  const StateCheckpoint shared = publish();
  require(fixture.cache.reuseCompositeState(block, false),
          "junction could not reuse a checkpoint");
  require(fixture.cache.retireCheckpointState(shared) &&
              fixture.cache.retireCheckpointState({}) &&
              fixture.cache.snapshot().stateCache.entries == 1,
          "junction publication did not preserve its checkpoint");
  const auto snapshot = fixture.cache.snapshot().stateCache;
  require(snapshot.checkpointEntries == 0 && snapshot.checkpointBytes == 0 &&
              snapshot.evictions == 0 && snapshot.checkpointEvictions == 0 &&
              snapshot.checkpointRetirements == 2,
          "retirement or upgrade corrupted checkpoint accounting");
}

void testRestoredCheckpointsKeepTheirEvictionPriority() {
  CacheFixture fixture;
  fixture.publish(0, 150);
  fixture.publish(3, 400);
  fixture.cache.publishCompositeState(fixture.blocks[1],
                                      std::make_shared<TestState>(200), true);
  fixture.cache.publishCompositeState(fixture.blocks[2],
                                      std::make_shared<TestState>(300), true);
  {
    auto lookup = fixture.lookup(65);
    fixture.cache.beginRequest(2);
    require(admitRestore(fixture.cache, 2, lookup).granted(), "restore pages were denied");
    fixture.cache.endRequest(2);
  }

  require(test::stateStep(fixture.cache).gave() &&
              !fixture.cache.checkpointState(fixture.blocks[2]) &&
              fixture.cache.checkpointState(fixture.blocks[1]),
          "restore did not refresh recency within checkpoint LRU");
  require(test::stateStep(fixture.cache).gave() &&
              !fixture.cache.checkpointState(fixture.blocks[1]) &&
              fixture.lookup(33).resumeBoundary() == 32 &&
              fixture.cache.snapshot().stateCache.entries == 2,
          "recently restored checkpoint displaced an ordinary state");
  const auto snapshot = fixture.cache.snapshot().stateCache;
  require(snapshot.checkpointEntries == 0 && snapshot.checkpointBytes == 0 &&
              snapshot.checkpointEvictions == 2 &&
              snapshot.checkpointRetirements == 0,
          "pressure eviction was counted as rolling retirement");
}

void testCheckpointReclaimPrecedesOlderKv() {
  CacheFixture fixture;
  fixture.publish(0, 150);
  fixture.cache.publishCompositeState(fixture.blocks[2],
                                      std::make_shared<TestState>(200), true);
  require(reclaimStateBytes(fixture.cache) == 200 &&
              fixture.cache.snapshot().pool.pagesPrefix == 4 &&
              fixture.lookup(33).resumeBoundary() == 32,
          "checkpoint reclaim displaced older ordinary state or KV");
  require(test::releaseStep(fixture.cache).nowBytes == 100 &&
              fixture.cache.snapshot().pool.pagesPrefix == 3,
          "ordinary state and KV lost their shared LRU order");
}

void testCheckpointPinsAndBoundaryUpgrade() {
  CacheFixture fixture;
  fixture.publish(0, 100);
  fixture.publish(3, 400);
  fixture.cache.publishCompositeState(fixture.blocks[1],
                                      std::make_shared<TestState>(200), true);
  fixture.cache.publishCompositeState(fixture.blocks[2],
                                      std::make_shared<TestState>(300), true);
  const auto checkpoint = fixture.cache.checkpointState(fixture.blocks[1]);
  auto first = fixture.lookup(65);
  auto second = fixture.lookup(97);
  require(test::stateStep(fixture.cache).gave() &&
              fixture.lookup(33).resumeBoundary() == 0 &&
              fixture.cache.snapshot().stateCache.checkpointEntries == 2 &&
              fixture.cache.snapshot().stateCache.checkpointBytes == 500,
          "global reclaim evicted pinned checkpoint state");

  require(fixture.cache.reuseCompositeState(fixture.blocks[1], false) &&
              fixture.cache.retireCheckpointState(checkpoint),
          "pinned ordinary boundary could not upgrade its checkpoint");
  first.state.reset();
  second.state.reset();
  require(test::stateStep(fixture.cache).gave() &&
              fixture.lookup(97).resumeBoundary() == 64 &&
              fixture.cache.snapshot().stateCache.checkpointEntries == 0,
          "pinned boundary upgrade corrupted the eviction queues");
  require(fixture.cache.reuseCompositeState(fixture.blocks[1], true) &&
              !fixture.cache.checkpointState(fixture.blocks[1]),
          "optional publication downgraded an ordinary boundary");
  // Ordinary now, it joins the ordinary states in their order of use. The chain's newest state below it is a
  // finished request's last point, which supersedes nothing (it may be a side question's), so neither is history:
  // the one used first goes first, the newest, and the upgraded one stays.
  require(test::stateStep(fixture.cache).gave() &&
              fixture.cache.lookup(fixture.prompt, {}).resumeBoundary() == 64 &&
              fixture.lookup(65).resumeBoundary() == 64,
          "upgraded checkpoint did not join the ordinary states in their order of use");
}

void testCheckpointPressurePreservesHotPrefix() {
  SharedBudget budget;
  test::TestKvStorage storage(4, 100, 1);
  storage.growthAllowed = [&](uint32_t) { return budget.acquire(100); };
  storage.released = [&] { budget.release(100); };
  KvPool pool(storage, 0);
  engine::Cache cache(pool, nullptr, nullptr);
  const std::vector<uint32_t> hot(33, 11);
  const std::vector<uint32_t> cold(65, 22);
  cache.beginRequest(1);
  require(admitTokens(cache, 1, 32).granted(), "hot KV admission failed");
  const uint64_t hotBlock = test::publishBlocks(cache, 1, hot, 32);
  cache.publishCompositeState(hotBlock, std::make_shared<BudgetState>(budget), false);
  cache.endRequest(1);
  {
    auto lookup = cache.lookup(hot, {});
    require(lookup.resumeBoundary() == 32, "hot prefix did not restore");
    cache.beginRequest(2);
    require(admitRestore(cache, 2, lookup).granted(), "restore pages were denied");
    cache.endRequest(2);
  }

  cache.beginRequest(3);
  require(admitTokens(cache, 3, 32).granted(), "cold KV admission failed");
  const uint64_t coldBlock = test::publishBlocks(cache, 3, cold, 32);
  cache.publishCompositeState(coldBlock, std::make_shared<BudgetState>(budget),
                              true);
  require(budget.used == SharedBudget::capacity,
          "checkpoint did not fill the shared allocation budget");
  const TokenAdmission denied = cache.ensureTokens(3, 64);
  require(denied.failure == TokenAdmissionFailure::Denied,
          "necessary KV growth was not denied by the shared budget");
  const auto reclaimed = test::evictStep(cache);
  require(reclaimed.gave() && reclaimed.stateBuffers &&
              cache.ensureTokens(3, 64).granted() &&
              cache.lookup(hot, {}).resumeBoundary() == 32 &&
              cache.lookup(cold, {}).resumeBoundary() == 0 && budget.used == 500,
          "successful checkpoint allocation later displaced the hot prefix");
  cache.endRequest(3);
}

} // namespace

void recordUse(CacheFixture &fixture, uint32_t tokens) {
  auto lookup = fixture.lookup(tokens);
  fixture.cache.recordLookup(lookup);
}

void publishReusable(CacheFixture &fixture, uint64_t block,
                     std::shared_ptr<const CompositeState> state) {
  fixture.cache.publishCompositeState(block, std::move(state), false);
  const auto index = std::find(fixture.blocks.begin(), fixture.blocks.end(), block) - fixture.blocks.begin();
  recordUse(fixture, static_cast<uint32_t>((index + 1) * 32 + 1));
}

void testTieredStateLifecycle() {
  CacheFixture fixture;
  auto control = std::make_shared<TransferControl>();
  publishReusable(fixture, fixture.blocks[3], std::make_shared<TieredState>(control));
  require(reclaimStateBytes(fixture.cache) == 100,
          "demotion did not free the state's RAM at once");
  auto snapshot = fixture.cache.snapshot().stateCache;
  require(snapshot.bytes == 0 && snapshot.diskBytes == 100 && snapshot.entries == 1 &&
              snapshot.offloads == 1 && control->slots == 1,
          "demoted entry did not become its disk copy");
  require(!fixture.cache.pollTransfers(), "unfinished write was consumed early");
  fixture.cache.publishCompositeState(fixture.blocks[1], std::make_shared<TestState>(100), true);
  require(reclaimStateBytes(fixture.cache) == 100,
          "pending write prevented disposable checkpoint reclamation");
  control->ready = true;
  require(fixture.cache.pollTransfers() && !fixture.cache.pollTransfers(),
          "completed write was not consumed exactly once");
  snapshot = fixture.cache.snapshot().stateCache;
  require(snapshot.bytes == 0 && snapshot.diskBytes == 100 && snapshot.entries == 1,
          "completion changed tier occupancy");
  {
    auto lookup = fixture.lookup(129);
    require(lookup.resumeBoundary() == 128 && !lookup.state->state()->residentBytes(),
            "disk state did not retain matching KV identity");
    require(!test::releaseStep(fixture.cache).gave(),
            "pinned restore lost its KV");
  }
  require(
      test::releaseStep(fixture.cache).gave(),
      "disk state permanently protected KV");
  require(fixture.cache.snapshot().stateCache.entries == 0 && control->slots == 0,
          "KV eviction leaked disk state");
}

void testTieredWriteReuseAndFailure() {
  for (bool fail : {false, true}) {
    CacheFixture fixture;
    auto control = std::make_shared<TransferControl>();
    publishReusable(fixture, fixture.blocks[3], std::make_shared<TieredState>(control));
    require(reclaimStateBytes(fixture.cache) == 100,
            "demotion did not free RAM");
    {
      // A hit inside the write window is a disk hit queued behind the write.
      auto lookup = fixture.lookup(129);
      require(lookup.state && !lookup.state->state()->residentBytes(),
              "in-flight copy was not served from disk");
    }
    control->ready = true;
    control->success = !fail;
    require(fixture.cache.pollTransfers(), "write did not finish");
    const auto snapshot = fixture.cache.snapshot().stateCache;
    require(fail ? snapshot.entries == 0 && snapshot.offloadFailures == 1 && control->slots == 0
                 : snapshot.entries == 1 && snapshot.diskBytes == 100 && control->slots == 1,
            "failed or completed write has incorrect lifetime");
  }
}

// A full quota never gives up the only disk copy of a chain a queued request will restore.
void testDiskQuotaKeepsTheOnlyCopyAQueuedRequestRestores() {
  CacheFixture fixture;
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  control->capacity = 1;
  publishReusable(fixture, fixture.blocks[0], std::make_shared<TieredState>(control));
  publishReusable(fixture, fixture.blocks[3], std::make_shared<TieredState>(control));
  require(test::releaseStep(fixture.cache).gave() &&
              fixture.cache.pollTransfers() && control->slots == 1,
          "first write failed");
  const CacheProbe queued = fixture.cache.probe(std::span<const uint32_t>(fixture.prompt).first(33), {});
  fixture.cache.setWantedChains({queued.restoredChain()});
  static_cast<void>(test::releaseStep(fixture.cache));
  static_cast<void>(fixture.cache.pollTransfers());
  require(fixture.lookup(33).resumeBoundary() == 32,
          "the quota gave up the only copy of the chain a queued request restores");
  fixture.cache.setWantedChains({});
}

// A full temporary quota still demotes a needed leaf by replacing its oldest copy, the slot the
// take finds as freeDiskSpace does: the point of the conversation used longest ago, its state and
// then its K/V, which no state needs any more. The conversations are used in turn, each a lookup
// that reads its K/V and then lets its state go, so that each one's K/V and state were used
// after the conversation before it.
void testAFullTemporaryQuotaStillDemotesByReplacingItsOldestCopy() {
  test::TestKvTier tier;
  auto budget = std::make_shared<model::DiskBudget>(2 * tier.slotBytes());
  tier.budget = budget;
  Prefixes prefixes(&tier, true, budget);
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  control->capacity = 8;
  for (const uint64_t block : prefixes.blocks)
    prefixes.cache.publishCompositeState(block, std::make_shared<TieredState>(control), false);
  for (uint32_t index = 0; index < prefixes.blocks.size(); ++index)
    static_cast<void>(prefixes.lookup(index));
  const auto step = [&] {
    const bool progress =
        test::evictStep(prefixes.cache).gave();
    tier.complete();
    static_cast<void>(prefixes.cache.pollTransfers());
    return progress;
  };
  // Two prefixes go to disk, state then leaf; the third's state follows.
  for (int index = 0; index < 5; ++index)
    require(step(), "the cache did not leave RAM");
  const uint64_t demotions = tier.demotions;
  const uint64_t diskBlocks = prefixes.cache.snapshot().kvTier.diskBlocks;
  require(budget->usedBytes() + tier.slotBytes() > budget->limitBytes() && diskBlocks == 2 &&
              !prefixes.cache.stateResident(prefixes.blocks[2]),
          "the quota was not full of two disk-only leaves beside a state on disk");
  const uint32_t freePages = prefixes.pool.freePageCount();
  const FreeResult freed = test::freeFromCache(prefixes.cache, test::kInServiceGrowth, {.pages = 1});
  require(freed.outcome == FreeOutcome::Pending && tier.demotions == demotions + 1 &&
              prefixes.cache.snapshot().kvTier.diskBlocks == diskBlocks,
          "a full quota did not demote the needed leaf by replacing the oldest copy: outcome " +
              std::to_string(static_cast<int>(freed.outcome)) + ", " +
              std::to_string(tier.demotions - demotions) + " demotions");
  tier.complete();
  static_cast<void>(prefixes.cache.pollTransfers());
  require(prefixes.pool.freePageCount() == freePages + 1, "the leaf's page did not free once its copy landed");
}

// Conversations of `blocks` blocks each, a state at the tip, beside a
// temporary tier whose quota holds `slots` K/V copies; the states' file
// holds what TransferControl's capacity says.
struct Conversations {
  static constexpr uint32_t blocks = 4;
  test::TestKvTier tier;
  std::shared_ptr<model::DiskBudget> budget;
  test::TestKvStorage storage{64, 100, 1};
  KvPool pool{storage, 0};
  engine::Cache cache;
  std::shared_ptr<TransferControl> control = std::make_shared<TransferControl>();
  std::vector<std::vector<uint32_t>> chains;
  std::vector<uint64_t> tips;
  uint64_t request = 0;

  explicit Conversations(uint32_t slots)
      : budget(std::make_shared<model::DiskBudget>(slots * test::TestKvTier().slotBytes())),
        cache(pool, (tier.budget = budget, &tier), budget) {
    control->ready = true;
    control->capacity = 64;
  }
  // A new conversation in memory, the newest, with a state at its tip or at
  // every block; returns its index.
  size_t add(uint32_t length = blocks, bool everyBlock = false) {
    const size_t index = chains.size();
    std::vector<uint32_t> &chain = chains.emplace_back(length * KvCache::pageTokens + 1);
    std::iota(chain.begin(), chain.end(), 1000 + 1000 * static_cast<uint32_t>(index));
    cache.beginRequest(++request);
    require(admitTokens(cache, request, length * KvCache::pageTokens).granted(), "a conversation's pages were denied");
    tips.push_back(test::publishBlocks(cache, request, chain, length * KvCache::pageTokens));
    std::vector<uint64_t> points{tips.back()};
    for (uint32_t block = 1; everyBlock && block < length; ++block)
      points.push_back(cache.blockAt(request, block * KvCache::pageTokens));
    cache.endRequest(request);
    for (const uint64_t point : points)
      cache.publishCompositeState(point, std::make_shared<TieredState>(control), false);
    return index;
  }
  // Memory lets go of what it holds, a step at a time, each write landing
  // before the next step.
  void release() {
    for (bool gave = true; gave;) {
      gave = test::evictStep(cache).gave();
      tier.complete();
      static_cast<void>(cache.pollTransfers());
    }
  }
  // The tokens a request for the conversation's next turn finds cached.
  uint64_t resumes(size_t index) { return cache.probe(chains[index], {}).cachedTokens(); }
  // The conversation is used: a lookup reads its chain and lets it go.
  void use(size_t index) { static_cast<void>(cache.lookup(chains[index], {})); }
};

// A full temporary quota and a queued restore, the shape of the 35B's
// three conversations: two conversations in memory let go of everything,
// each a write per block. Their writes take room by use, the conversation
// used longest ago that no request waits for first, then the older of the
// two writers, only as much as they need: the queued conversation, though
// used longer ago still, keeps its state and its whole chain, and the one
// used last keeps everything.
void testAFullTemporaryQuotaGivesWayByUseAndKeepsAQueuedRestore() {
  constexpr uint32_t whole = Conversations::blocks * KvCache::pageTokens;
  Conversations c(3 * Conversations::blocks);
  for (int each = 0; each < 3; ++each) {
    c.add();
    c.release();
  }
  require(c.budget->usedBytes() == c.budget->limitBytes() && c.resumes(0) == whole && c.resumes(1) == whole &&
              c.resumes(2) == whole,
          "the quota was not full of three whole conversations");
  const CacheProbe queued = c.cache.probe(c.chains[0], {});
  c.cache.setWantedChains({queued.restoredChain()});
  const size_t first = c.add(), second = c.add();
  c.use(2);
  c.release();
  require(c.resumes(0) == whole, "the quota gave up the state or chain of the conversation a request waits for");
  require(c.resumes(1) == 0, "the conversation used longest ago that no request waits for did not give way");
  require(c.resumes(2) == whole, "a write took room from a conversation used later than its own");
  require(c.resumes(first) == 0, "the next conversation by use did not give way to a newer one's writes");
  require(c.resumes(second) == whole, "the newer conversation's writes found no room");
  c.cache.setWantedChains({});
}

// Never to a conversation used longer ago: once only newer conversations'
// points are left, a write is refused and its item leaves without a copy.
void testAFullTemporaryQuotaRefusesAWriteOfAConversationUsedLonger() {
  constexpr uint32_t whole = Conversations::blocks * KvCache::pageTokens;
  Conversations c(2 * Conversations::blocks);
  for (int each = 0; each < 2; ++each) {
    c.add();
    c.release();
  }
  const size_t older = c.add();
  c.use(0);
  c.use(1);
  c.release();
  require(c.resumes(0) == whole && c.resumes(1) == whole,
          "a write of a conversation used longer ago took the room of newer ones");
  require(c.resumes(older) == 0, "the conversation used longest ago kept a point the quota could not hold");
}

// A side request from a conversation's tip, whose own state lands on the
// SSD, supersedes nothing on the main branch: at a full quota the tip is
// still a point, the conversation used longest ago gives way before it, and
// the conversation's next turn resumes from it.
void testASideBranchsStateOnTheSsdLeavesTheTipAPoint() {
  constexpr uint32_t whole = Conversations::blocks * KvCache::pageTokens;
  Conversations c(2 * Conversations::blocks + 1);
  c.add();
  c.release();
  const size_t main = c.add();
  std::vector<uint32_t> side(c.chains[main].begin(), c.chains[main].begin() + whole);
  side.insert(side.end(), KvCache::pageTokens + 1, 7777);
  {
    auto lookup = c.cache.lookup(side, {});
    c.cache.beginRequest(++c.request);
    require(admitRestore(c.cache, c.request, lookup).granted() &&
                admitTokens(c.cache, c.request, whole + KvCache::pageTokens).granted(),
            "the side request's pages were denied");
  }
  const uint64_t sideTip = test::publishBlocks(c.cache, c.request, side, whole + KvCache::pageTokens);
  c.cache.endRequest(c.request);
  c.cache.publishCompositeState(sideTip, std::make_shared<TieredState>(c.control), false);
  c.release();
  require(c.budget->usedBytes() == c.budget->limitBytes() && c.resumes(main) == whole &&
              c.cache.probe(side, {}).cachedTokens() == whole + KvCache::pageTokens,
          "the quota did not hold the conversation, its side branch and the one before");
  const size_t newer = c.add();
  c.release();
  require(c.resumes(0) == 0, "the conversation used longest ago did not give way first");
  require(c.resumes(main) == whole, "the side branch's state on the SSD made the tip history");
  require(c.resumes(newer) == whole, "the newer conversation's writes found no room");
}

// A refused write costs one search of the SSD's only copies: memory lets go
// of the K/V of conversations used before every point on the SSD, each
// with its state there already, a write each, each refused. Each further
// conversation costs the walk's steps and one search of the orders.
void testARefusedWriteSearchesTheOrdersOnce() {
  constexpr int held = 24;
  const auto run = [](int older) {
    Conversations c(held * Conversations::blocks);
    for (int each = 0; each < held; ++each) {
      c.add();
      c.release();
    }
    for (int each = 0; each < older; ++each)
      c.add(1);
    while (c.cache.snapshot().stateCache.bytes) {
      require(test::stateStep(c.cache).gave(), "a state of an older conversation was not written");
      static_cast<void>(c.cache.pollTransfers());
    }
    for (int each = 0; each < held; ++each)
      c.use(each);
    const uint64_t refused = c.cache.snapshot().kvTier.demotionsRefused, before = c.cache.reachVisits();
    c.release();
    const uint64_t visits = c.cache.reachVisits() - before;
    require(c.resumes(held) == 0 && c.resumes(0) == Conversations::blocks * KvCache::pageTokens &&
                c.cache.snapshot().kvTier.demotionsRefused - refused == static_cast<uint64_t>(older),
            "the writes of the conversations used longest ago were not refused");
    return visits;
  };
  // One search: the SSD's only copies (the held conversations' states and
  // tips, the older ones' states), each with its history search.
  constexpr uint64_t search = 3 * (2 * held + 16);
  const uint64_t fewer = run(2), more = run(16);
  require(more - fewer <= 14 * search, "a refused write searched the orders more than once: " +
                                             std::to_string(fewer) + " visits for 2 refusals, " +
                                             std::to_string(more) + " for 16");
}

// Conversations taking turns at a quota a little too small for all of them:
// each turn comes back to its previous turn's point; none starts from zero.
void testConversationsTakingTurnsAtAFullTemporaryQuotaResume() {
  constexpr uint32_t whole = Conversations::blocks * KvCache::pageTokens;
  Conversations c(3 * Conversations::blocks);
  for (int each = 0; each < 3; ++each) {
    c.add();
    c.release();
  }
  for (int turn = 0; turn < 9; ++turn) {
    const size_t index = turn % 3;
    require(c.resumes(index) == whole, "turn " + std::to_string(turn) + " found no point of its conversation");
    c.use(index);
    c.release();
  }
}

// A take never stops at a leaf it can neither write nor drop: with the quota
// full of copies it may not give up and no transfer in flight, a leaf whose
// disk subtree needs it goes with that subtree, as with no tier, for a claim
// that can wait. An Immediate claim passes over a leaf that needs a write and
// counts it so: short of its need, it takes nothing.
void testALeafWhoseWriteFindsNoSlotGoesWithItsSubtree() {
  for (const ClaimSpec claim : {test::kInServiceGrowth,
                                ClaimSpec{.cls = ClaimClass::InService, .timing = NeedTiming::Immediate}}) {
    test::TestKvTier tier;
    tier.capacity = 1;
    test::TestKvStorage storage{4, 100, 1};
    KvPool pool{storage, 0};
    engine::Cache cache(pool, &tier, nullptr);
    std::vector<uint32_t> chain(2 * KvCache::pageTokens + 1);
    std::iota(chain.begin(), chain.end(), 1000);
    cache.beginRequest(1);
    require(admitTokens(cache, 1, 2 * KvCache::pageTokens).granted(), "the chain's pages were denied");
    const uint64_t tail = test::publishBlocks(cache, 1, chain, 2 * KvCache::pageTokens);
    cache.endRequest(1);
    auto control = std::make_shared<TransferControl>();
    control->ready = true;
    cache.publishCompositeState(tail, std::make_shared<TieredState>(control), false);
    require(test::stateStep(cache).gave() && cache.pollTransfers() && !cache.stateResident(tail),
            "the chain's state was not written");
    demoteLeaves(cache, tier, 1);
    // The tail's copies are the only ones of the chain a queued request
    // restores: the full quota may give up neither.
    cache.setWantedChains({cache.probe(chain, {}).restoredChain()});
    const std::vector<uint32_t> other(KvCache::pageTokens + 1, 7);
    cache.beginRequest(2);
    require(admitTokens(cache, 2, KvCache::pageTokens).granted(), "the other prefix's page was denied");
    static_cast<void>(test::publishBlocks(cache, 2, other, KvCache::pageTokens));
    cache.endRequest(2);
    cache.beginRequest(3);
    require(admitTokens(cache, 3, uint64_t{pool.freePageCount()} * KvCache::pageTokens).granted() &&
                pool.freePageCount() == 0 && tier.slots == tier.capacity,
            "the fixture did not fill the pool and the quota");
    const uint32_t demotions = tier.demotions;
    const uint32_t cachedPages = cache.snapshot().pool.pagesPrefix;
    const FreeResult freed = test::freeFromCache(cache, claim, {.pages = 2});
    const uint32_t chainTokens = cache.probe(chain, {}).cachedTokens();
    const uint32_t leftPages = cache.snapshot().pool.pagesPrefix;
    const bool canWait = claim.timing == NeedTiming::CanWait;
    require(canWait ? freed.outcome == FreeOutcome::Met && freed.pages == 2 && !chainTokens &&
                          leftPages + 2 == cachedPages
                    : freed.outcome == FreeOutcome::Short && !freed.pages && chainTokens && leftPages == cachedPages,
            "a take stopped at a leaf no slot can take: timing " + std::to_string(static_cast<int>(claim.timing)) +
                ", outcome " + std::to_string(static_cast<int>(freed.outcome)) + ", " +
                std::to_string(freed.pages) + " pages, chain cached " + std::to_string(chainTokens) +
                " tokens, cached pages " + std::to_string(cachedPages) + " -> " + std::to_string(leftPages));
    require(tier.demotions == demotions, "a take wrote a leaf no slot can take");
    cache.setWantedChains({});
    cache.endRequest(3);
    cache.checkInvariants();
  }
}

// A waiting claim starts the demotions of the whole run up an idle chain,
// up to what completes an extent, so it frees once those writes land, not
// one page per landing. The chain fills three extents of four pages and ends in a
// state on disk, so each block needs a copy before its page frees. A parent's
// write that finishes before its child's still lands after it, freeing its
// page.
void testAWaitingClaimDemotesAWholeChainRunAtOnce() {
  test::TestKvTier tier;
  tier.transferLimit = 64;
  auto budget = std::make_shared<model::DiskBudget>(16 * tier.slotBytes());
  tier.budget = budget;
  test::TestKvStorage storage{12, 100, 4};
  KvPool pool{storage, 4};
  engine::Cache cache(pool, &tier, budget);
  std::vector<uint32_t> prompt(12 * KvCache::pageTokens + 1);
  std::iota(prompt.begin(), prompt.end(), 1000);
  cache.beginRequest(1);
  require(admitTokens(cache, 1, 12 * KvCache::pageTokens).granted(), "the chain's pages were denied");
  cache.publishCommittedBlocks(1, prompt, 12 * KvCache::pageTokens, {});
  const uint64_t tail = cache.blockAt(1, 12 * KvCache::pageTokens);
  cache.endRequest(1);
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  cache.publishCompositeState(tail, std::make_shared<TieredState>(control), false);
  require(test::stateStep(cache).gave() && cache.pollTransfers() &&
              !cache.stateResident(tail),
          "the chain's state was not written");
  const uint64_t extent = storage.extentPages() * 100;
  require(pool.freePageCount() == 0 && pool.allocatedBytes() == 3 * extent, "fixture geometry changed");
  const ClaimSpec start{.cls = ClaimClass::Start};
  const uint32_t demotions = tier.demotions;
  const FreeResult waits = test::freeFromCache(cache, start, {.bytes = extent});
  const uint32_t started = tier.demotions - demotions;
  // The parents' writes finish before the tail's, which started first.
  for (size_t index = tier.transfers.size() - started + 1; index < tier.transfers.size(); ++index)
    tier.transfers[index]->ready = true;
  static_cast<void>(cache.pollTransfers());
  const Returning ahead = cache.returning();
  tier.complete();
  static_cast<void>(cache.pollTransfers());
  const uint64_t allocated = pool.allocatedBytes();
  const FreeResult freed = test::freeFromCache(cache, start, {.bytes = extent});
  require(waits.outcome == FreeOutcome::Pending && started >= storage.extentPages() && waits.laterBytes >= extent &&
              ahead.landingBytes >= extent && freed.outcome == FreeOutcome::Met &&
              allocated - pool.allocatedBytes() >= extent,
          "a waiting claim did not free an extent once its writes landed: " + std::to_string(started) +
              " demotions started for " + std::to_string(waits.laterBytes) + " bytes, " +
              std::to_string(ahead.landingBytes) + " landing past the tail, then outcome " +
              std::to_string(static_cast<int>(freed.outcome)) + " with " +
              std::to_string(allocated - pool.allocatedBytes()) + " bytes released");
  cache.checkInvariants();
}

// Certain reuse per claim class: Optional takes the resume point but never a queued chain;
// Growth takes neither; Start and InService take them oldest first.
void testCertainReuseByClass() {
  struct Case final {
    ClaimSpec spec;
    bool met;
    bool keepsQueued;
    bool keepsResumePoint;
  };
  for (const Case &each : {Case{{.cls = ClaimClass::Start}, true, false, true},
                          Case{{.cls = ClaimClass::Optional, .requestId = 1, .timing = NeedTiming::Immediate}, true, true, false},
                          Case{{.cls = ClaimClass::Growth, .timing = NeedTiming::Immediate}, false, true, true},
                          Case{{.cls = ClaimClass::InService}, true, false, true},
                          Case{{.cls = ClaimClass::Host}, false, true, true},
                          Case{{.cls = ClaimClass::Host, .takesReuse = true}, true, false, true}}) {
    Prefixes prefixes;
    for (const uint64_t block : prefixes.blocks)
      prefixes.cache.publishCompositeState(block, std::make_shared<TestState>(100), false);
    const CacheProbe queued = prefixes.cache.probe(prefixes.prompts[0], {});
    prefixes.cache.setWantedChains({queued.restoredChain()});
    const FreeResult freed = test::freeFromCache(prefixes.cache, each.spec, {.pages = 3});
    const bool keptQueued = prefixes.cache.stateResident(prefixes.blocks[0]);
    const bool keptResumePoint = prefixes.cache.stateResident(prefixes.blocks[3]);
    prefixes.cache.setWantedChains({});
    require((freed.outcome == FreeOutcome::Met) == each.met && keptQueued == each.keepsQueued &&
                keptResumePoint == each.keepsResumePoint,
            "a " + std::to_string(static_cast<int>(each.spec.cls)) +
                " claim took the wrong certain reuse: met " + std::to_string(freed.outcome == FreeOutcome::Met) +
                ", queued chain kept " + std::to_string(keptQueued) + ", resume point kept " +
                std::to_string(keptResumePoint));
  }
}

// A rolling checkpoint uses the SSD tier like any state: written, replaced by recency, retired with
// its successor; its leaf is demoted, not dropped.
void testRollingCheckpointsUseTheTier() {
  test::TestKvTier tier;
  CacheFixture fixture(&tier);
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  const StateWriter write = [&](std::function<void()>) { return writeState(control); };
  require(fixture.cache.publishStateToDisk(fixture.blocks[1], write, true) &&
              fixture.cache.pollTransfers(),
          "checkpoint was refused the tier");
  auto stats = fixture.cache.snapshot().stateCache;
  require(stats.checkpointEntries == 1 && stats.checkpointBytes == 0 &&
              stats.diskBytes == 100 && control->slots == 1,
          "disk checkpoint was not accounted as a checkpoint");
  const StateCheckpoint point = fixture.cache.checkpointState(fixture.blocks[1]);
  require(point && fixture.cache.retireCheckpointState(point) && control->slots == 0 &&
              fixture.cache.snapshot().stateCache.entries == 0,
          "retirement left the disk copy behind");
  fixture.cache.publishCompositeState(fixture.blocks[2],
                                      std::make_shared<TieredState>(control), true);
  require(test::stateStep(fixture.cache).gave() && fixture.cache.pollTransfers(),
          "RAM checkpoint was not reclaimed");
  stats = fixture.cache.snapshot().stateCache;
  require(stats.offloads == 2 && stats.bytes == 0 && stats.checkpointEntries == 1 &&
              stats.checkpointBytes == 0 && control->slots == 1,
          "RAM checkpoint was dropped although the quota had room");
  control->capacity = 1;
  fixture.cache.publishCompositeState(fixture.blocks[3],
                                      std::make_shared<TieredState>(control), true);
  require(test::stateStep(fixture.cache).gave() && fixture.cache.pollTransfers() &&
              control->slots == 1 && fixture.cache.snapshot().stateCache.offloads == 3 &&
              fixture.cache.snapshot().stateCache.checkpointEntries == 1 &&
              fixture.cache.checkpointState(fixture.blocks[3]) &&
              !fixture.cache.checkpointState(fixture.blocks[2]),
          "a full quota kept the older checkpoint");
  require(
      test::evictStep(fixture.cache).gave() &&
          tier.demotions == 1 && fixture.cache.snapshot().pool.pagesPrefix == 4,
      "the checkpoint's leaf was dropped instead of demoted");
}

void testDiskPromotionAndInvalidation() {
  CacheFixture fixture;
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  const auto block = fixture.blocks[3];
  publishReusable(fixture, block, std::make_shared<TieredState>(control));
  require(test::releaseStep(fixture.cache).gave() &&
              fixture.cache.pollTransfers(),
          "offload failed");
  auto first = fixture.lookup(129);
  auto peer = fixture.lookup(129);
  auto invalid = first.state->state();
  fixture.cache.discardState(block, invalid.get());
  require(!fixture.lookup(129).state, "invalid disk entry admitted another reader");
  require(fixture.cache.probe(fixture.prompt, {}).cachedTokens() == 0,
          "scheduling probe counted an invalid disk state as reusable work");
  first = {};
  fixture.cache.publishCompositeState(block, std::make_shared<TestState>(100), false);
  fixture.cache.discardState(block, invalid.get());
  peer = {};
  invalid.reset();
  auto replacement = fixture.lookup(129);
  require(replacement.state && replacement.state->state()->residentBytes() == 100 &&
              fixture.cache.snapshot().stateCache.diskBytes == 0 && control->slots == 0,
          "late failed read invalidated a fresh publication or leaked a slot");
}

void testInvalidationDuringOffload() {
  CacheFixture fixture;
  auto control = std::make_shared<TransferControl>();
  auto source = std::make_shared<TieredState>(control);
  publishReusable(fixture, fixture.blocks[3], source);
  require(
      test::releaseStep(fixture.cache).gave(),
      "write not started");
  fixture.cache.discardState(fixture.blocks[3], source.get());
  require(fixture.cache.snapshot().stateCache.entries == 1,
          "a stale handle to the RAM copy discarded the disk copy");
  {
    auto twin = fixture.lookup(129);
    fixture.cache.discardState(fixture.blocks[3], twin.state->state().get());
  }
  control->ready = true;
  require(fixture.cache.pollTransfers() && fixture.cache.snapshot().stateCache.entries == 0 &&
              control->slots == 0, "completed write revived an invalidated disk copy");
}

void testDemotionFreesTheBufferAtOnce() {
  CacheFixture fixture;
  auto control = std::make_shared<TransferControl>();
  publishReusable(fixture, fixture.blocks[0], std::make_shared<TieredState>(control));
  publishReusable(fixture, fixture.blocks[3], std::make_shared<TieredState>(control));
  require(test::stateStep(fixture.cache).gave(),
          "required publication could not recycle a buffer");
  auto snapshot = fixture.cache.snapshot().stateCache;
  require(snapshot.entries == 2 && snapshot.bytes == 100 && snapshot.diskBytes == 100,
          "demotion took a second state or kept the victim's RAM");
  // One write in flight: a second victim, whose write would have to wait,
  // stays.
  require(!test::stateStep(fixture.cache, ReclaimClass::InUse).gave() &&
              fixture.cache.snapshot().stateCache.bytes == 100,
          "a claim dropped a victim whose write would wait");
  control->ready = true;
  require(fixture.cache.pollTransfers() && fixture.lookup(33).resumeBoundary() == 32,
          "cold state was not preserved on disk");
}

class PromotionTicket final : public StateRestore {
public:
  uint32_t copies = 0;
  bool available = true;
  // Copies refused before one succeeds, as while no cache slot is free.
  uint32_t deniedCopies = 0;
  bool ready() const noexcept override { return true; }
  bool finish() override { return true; }
  void cancel() noexcept override {}
  std::shared_ptr<const CompositeState> snapshot() override {
    ++copies;
    if (deniedCopies) {
      --deniedCopies;
      return nullptr;
    }
    return available ? std::make_shared<TestState>(100) : nullptr;
  }
};

void testPromotionIdentityAndDenial() {
  for (bool available : {false, true}) {
    CacheFixture fixture;
    auto control = std::make_shared<TransferControl>();
    control->ready = true;
    publishReusable(fixture, fixture.blocks[3], std::make_shared<TieredState>(control));
    require(test::releaseStep(fixture.cache).gave() &&
                fixture.cache.pollTransfers(),
            "promotion fixture write failed");
    auto first = fixture.lookup(129);
    auto peer = fixture.lookup(129);
    PromotionTicket ticket;
    ticket.available = available;
    fixture.cache.promoteState(first, [&] { return ticket.snapshot(); });
    if (available) fixture.cache.promoteState(peer, [&] { return ticket.snapshot(); });
    auto current = fixture.lookup(129);
    require(current.state && bool(current.state->state()->residentBytes()) == available,
            "denied promotion lost disk fallback or successful promotion remained on disk");
    require(ticket.copies == 1, "concurrent restore copied an already-promoted payload");
    if (available) {
      fixture.cache.discardState(fixture.blocks[3], first.state->state().get());
      require(fixture.lookup(129).state.has_value(), "late read invalidated a promoted payload");
    }
    const auto stats = fixture.cache.snapshot().stateCache;
    require(stats.promotions == (available ? 1 : 0) &&
                stats.promotionsSkipped == (available ? 0 : 1), "promotion accounting failed");
  }
}

// Promotion takes no cache room: a refused copy leaves the restored state on disk and every RAM
// state where it was.
void testPromotionNeverDropsAUniqueState() {
  for (const bool onDisk : {false, true}) {
    CacheFixture fixture;
    auto control = std::make_shared<TransferControl>();
    control->ready = true;
    publishReusable(fixture, fixture.blocks[3], std::make_shared<TieredState>(control));
    require(test::stateStep(fixture.cache).gave() && fixture.cache.pollTransfers(),
            "the state to promote was not written");
    if (onDisk) {
      // Written and published again, the older state has a RAM copy and a
      // disk copy beside it.
      fixture.cache.publishCompositeState(fixture.blocks[1], std::make_shared<TieredState>(control), false);
      require(test::stateStep(fixture.cache).gave() && fixture.cache.pollTransfers(),
              "the older state was not written");
      fixture.cache.publishCompositeState(fixture.blocks[1], std::make_shared<TieredState>(control), false);
    } else {
      fixture.publish(1);
    }
    const auto lookup = fixture.lookup(129);
    PromotionTicket ticket;
    ticket.deniedCopies = 1;
    const uint64_t evictions = fixture.cache.snapshot().stateCache.evictions;
    fixture.cache.promoteState(lookup, [&] { return ticket.snapshot(); });
    const auto stats = fixture.cache.snapshot().stateCache;
    require(ticket.copies == 1 && stats.promotions == 0 && stats.promotionsSkipped == 1 &&
                stats.evictions == evictions && fixture.cache.stateResident(fixture.blocks[1]),
            onDisk ? "a refused promotion took the RAM of a state with a disk copy"
                   : "a refused promotion dropped a state's only copy");
  }
}

// An opportunistic reply's state frees for nothing: of the oldest
// checkpoint, the first claim takes its RAM copy with no write, before that
// of a state the SSD holds; no claim takes the newer checkpoint, history its
// leaving would write, or the resume point. Kept, the reply's state is
// written as any point once it leaves, so the newer checkpoint, history 64
// tokens past it, leaves unwritten (sparse history), first, then that RAM
// copy; the kept reply's state stays.
void testOpportunisticReplyGoesWithoutAWrite() {
  for (const bool kept : {false, true}) {
    CacheFixture fixture;
    auto control = std::make_shared<TransferControl>();
    control->ready = true;
    fixture.cache.publishCompositeState(fixture.blocks[2], std::make_shared<TieredState>(control), false);
    require(test::stateStep(fixture.cache).gave() && fixture.cache.pollTransfers(), "the state was not written");
    fixture.cache.publishCompositeState(fixture.blocks[2], std::make_shared<TieredState>(control), false);
    publishReusable(fixture, fixture.blocks[3], std::make_shared<TieredState>(control));
    fixture.cache.publishCompositeState(fixture.blocks[0], std::make_shared<TieredState>(control), true);
    fixture.cache.markReply(fixture.cache.checkpointState(fixture.blocks[0]));
    if (kept)
      fixture.cache.keepReply(fixture.cache.checkpointState(fixture.blocks[0]));
    fixture.cache.publishCompositeState(fixture.blocks[1], std::make_shared<TieredState>(control), true);
    const uint64_t offloads = fixture.cache.snapshot().stateCache.offloads;
    // A pool's growth by one state's buffers, which keeps the resume point.
    engine::MemoryLedger ledger;
    ledger.addSource(fixture.cache);
    ledger.setBufferBytes([&control](uint32_t states, bool, bool) { return control->poolBytes(states); });
    const auto grow = [&] {
      const engine::ClaimId claim = ledger.open({.cls = ClaimClass::Growth, .timing = NeedTiming::Immediate});
      const FreeResult freed = ledger.free(claim, {.bytes = 100}, 0, MemoryPressure::Normal);
      ledger.close(claim);
      return freed.outcome == FreeOutcome::Met;
    };
    if (kept) {
      require(grow() && fixture.cache.stateResident(fixture.blocks[0]) && !fixture.cache.stateResident(fixture.blocks[1]) &&
                  fixture.cache.stateResident(fixture.blocks[2]),
              "the newer checkpoint, history past a kept reply's state, did not leave unwritten first");
      require(grow() && fixture.cache.stateResident(fixture.blocks[0]) && !fixture.cache.stateResident(fixture.blocks[2]) &&
                  fixture.cache.stateResident(fixture.blocks[3]),
              "a kept reply's state went before a state that frees for nothing");
    } else {
      require(grow() && !fixture.cache.stateResident(fixture.blocks[0]) && fixture.cache.stateResident(fixture.blocks[2]),
              "an opportunistic reply's state did not go first");
      require(grow() && !fixture.cache.stateResident(fixture.blocks[2]) && fixture.cache.stateResident(fixture.blocks[1]) &&
                  fixture.cache.stateResident(fixture.blocks[3]),
              "the second claim did not take the other of the two alone");
    }
    require(fixture.cache.snapshot().stateCache.offloads == offloads, "a claim that frees for nothing wrote a state");
  }
}

// A republication over a disk-only copy gives the state a RAM copy and keeps
// the disk copy: its next eviction from RAM costs no write.
void testRepublicationKeepsTheDiskCopy() {
  CacheFixture fixture;
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  publishReusable(fixture, fixture.blocks[0], std::make_shared<TieredState>(control));
  publishReusable(fixture, fixture.blocks[3], std::make_shared<TieredState>(control));
  require(test::releaseStep(fixture.cache).gave() &&
              fixture.cache.pollTransfers(),
          "state was not demoted");
  require(!fixture.cache.reuseCompositeState(fixture.blocks[0], false),
          "a disk-only copy stood in for a RAM publication");
  fixture.cache.publishCompositeState(fixture.blocks[0], std::make_shared<TieredState>(control), false);
  auto stats = fixture.cache.snapshot().stateCache;
  require(stats.diskBytes == 100 && stats.bytes == 200 && control->slots == 1 &&
              fixture.lookup(33).state->state()->residentBytes() == 100,
          "republication dropped the disk copy or did not add the RAM copy");
  require(fixture.cache.reuseCompositeState(fixture.blocks[0], false), "RAM copy was not reusable");
  // The other state is used; the republished one is the oldest RAM copy and
  // leaves RAM without a second write.
  recordUse(fixture, 129);
  require(test::stateStep(fixture.cache).gave() && !fixture.cache.pollTransfers(),
          "re-eviction of a state with a disk copy wrote it again");
  stats = fixture.cache.snapshot().stateCache;
  require(stats.bytes == 100 && stats.diskBytes == 100 && stats.offloads == 1 &&
              fixture.lookup(33).state && !fixture.lookup(33).state->state()->residentBytes(),
          "the disk copy did not serve after the RAM copy left");
}

// A lookup that finds a block's KV but no state in either tier reports a lost state; disk copies
// and dropped checkpoints are not lost.
void testLostStatesAreCounted() {
  CacheFixture fixture;
  fixture.publish(3);
  require(test::stateStep(fixture.cache).gave(), "state was not dropped");
  {
    auto lookup = fixture.lookup(129);
    require(lookup.kvBoundary == 128 && !lookup.state && lookup.lostState,
            "dropped state was not recognised");
    fixture.cache.recordLookup(lookup);
  }
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  publishReusable(fixture, fixture.blocks[3], std::make_shared<TieredState>(control));
  require(test::stateStep(fixture.cache).gave() && fixture.cache.pollTransfers(),
          "state was not demoted");
  {
    auto hit = fixture.lookup(129);
    require(hit.state && !hit.lostState, "a disk hit was counted as a lost state");
  }
  fixture.cache.publishCompositeState(fixture.blocks[1], std::make_shared<TestState>(100), true);
  require(test::stateStep(fixture.cache).gave(), "checkpoint was not dropped");
  {
    auto shallow = fixture.lookup(65);
    require(!shallow.state && !shallow.lostState, "a dropped checkpoint counted as a lost state");
  }
  require(fixture.cache.snapshot().lookup.lostStateMisses == 1, "lost states were not counted");
}

void testDiskCheckpointRamAccounting() {
  for (bool republish : {false, true}) {
    CacheFixture fixture;
    auto control = std::make_shared<TransferControl>();
    control->ready = true;
    fixture.cache.publishCompositeState(fixture.blocks[3],
                                        std::make_shared<TieredState>(control), true);
    const auto point = fixture.cache.checkpointState(fixture.blocks[3]);
    require(test::stateStep(fixture.cache).gave() && fixture.cache.pollTransfers(),
            "checkpoint demotion failed");
    if (republish) {
      fixture.cache.publishCompositeState(fixture.blocks[3],
                                          std::make_shared<TestState>(100), true);
    } else {
      auto lookup = fixture.lookup(129);
      PromotionTicket ticket;
      fixture.cache.promoteState(lookup, [&] { return ticket.snapshot(); });
    }
    auto stats = fixture.cache.snapshot().stateCache;
    require(stats.checkpointEntries == 1 && stats.checkpointBytes == 100 &&
                stats.bytes == 100 && stats.diskBytes == 100,
            "restored checkpoint RAM was not accounted");
    require(fixture.cache.retireCheckpointState(point), "checkpoint retirement failed");
    stats = fixture.cache.snapshot().stateCache;
    require(stats.checkpointBytes == 0 && stats.bytes == 0 && stats.diskBytes == 0,
            "checkpoint retirement underflowed memory accounting");
  }
}

void testOrdinaryPublicationUpgradesDiskCheckpoint() {
  for (bool onDisk : {false, true}) {
    CacheFixture fixture;
    auto control = std::make_shared<TransferControl>();
    control->ready = true;
    const StateWriter write = [&](std::function<void()>) { return writeState(control); };
    require(fixture.cache.publishStateToDisk(fixture.blocks[3], write, true) &&
                fixture.cache.pollTransfers(), "disk checkpoint publication failed");
    const auto point = fixture.cache.checkpointState(fixture.blocks[3]);
    if (onDisk) {
      require(fixture.cache.reuseStoredState(fixture.blocks[3]),
              "the disk checkpoint was not reused as an ordinary state");
    } else {
      fixture.cache.publishCompositeState(fixture.blocks[3],
                                          std::make_shared<TestState>(100), false);
    }
    require(!fixture.cache.checkpointState(fixture.blocks[3]) &&
                fixture.cache.snapshot().stateCache.checkpointEntries == 0 &&
                fixture.cache.snapshot().stateCache.checkpointBytes == 0 &&
                fixture.cache.retireCheckpointState(point) &&
                fixture.lookup(129).state.has_value(),
            "ordinary publication retained a disposable disk checkpoint lifetime");
    require(control->slots == 1 && fixture.cache.snapshot().stateCache.offloads == 1,
            "upgrading a disk checkpoint rewrote its payload");
  }
}

// A state written straight to disk from its lane: hits during the write are disk hits, one write
// holds the staging buffer, and its leaf is demoted, not dropped.
void testDiskPublicationLifecycle() {
  test::TestKvTier tier;
  CacheFixture fixture(&tier);
  auto control = std::make_shared<TransferControl>();
  const StateWriter write = [&](std::function<void()>) { return writeState(control); };
  require(fixture.cache.publishStateToDisk(fixture.blocks[3], write, false),
          "disk publication was refused");
  auto stats = fixture.cache.snapshot().stateCache;
  require(stats.entries == 1 && stats.bytes == 0 && stats.diskBytes == 100 &&
              stats.offloads == 1 && stats.publications == 1 && control->slots == 1,
          "disk publication did not become a disk copy with its write in flight");
  {
    auto lookup = fixture.lookup(129);
    require(lookup.resumeBoundary() == 128 && lookup.state &&
                !lookup.state->state()->residentBytes() && !lookup.lostState,
            "the state in flight was not served from disk");
  }
  require(!fixture.cache.publishStateToDisk(fixture.blocks[1], write, false) &&
              fixture.cache.snapshot().stateCache.entries == 1 && control->slots == 1,
          "a second write started beside the one in flight");
  require(fixture.cache.reuseStoredState(fixture.blocks[3]) &&
              fixture.cache.snapshot().stateCache.offloads == 1,
          "a block already on disk was written again");
  rejects([&] { static_cast<void>(fixture.cache.publishStateToDisk(fixture.blocks[3], write, false)); },
          "a block's state is published once; reuse it through reuseStoredState",
          "a second disk publication of one block was accepted");
  control->ready = true;
  require(fixture.cache.pollTransfers() && !fixture.cache.pollTransfers(),
          "the write was not consumed exactly once");
  stats = fixture.cache.snapshot().stateCache;
  require(stats.entries == 1 && stats.diskBytes == 100 && stats.offloadFailures == 0,
          "completion changed tier occupancy");
  require(fixture.cache.publishStateToDisk(fixture.blocks[1], write, false) && control->slots == 2,
          "the next publication did not follow the finished write");
  require(
      test::evictStep(fixture.cache).gave() &&
          tier.demotions == 1 && fixture.cache.snapshot().pool.pagesPrefix == 4,
      "the stated leaf was dropped instead of demoted");
}

// A failed write leaves nothing of a state published to disk; the block
// remembers that it had one.
void testDiskPublicationFailure() {
  CacheFixture fixture;
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  control->success = false;
  const StateWriter write = [&](std::function<void()>) { return writeState(control); };
  require(fixture.cache.publishStateToDisk(fixture.blocks[3], write, false) &&
              fixture.cache.pollTransfers(),
          "the failing write did not run");
  const auto stats = fixture.cache.snapshot().stateCache;
  require(stats.entries == 0 && stats.offloadFailures == 1 && stats.diskBytes == 0 &&
              control->slots == 0,
          "a failed write left a disk copy behind");
  auto lookup = fixture.lookup(129);
  require(lookup.kvBoundary == 128 && !lookup.state && lookup.lostState,
          "the lost state was not recognised");
}

// A write that fails under a reader leaves the block nothing; a publication meanwhile takes the
// entry over and outlives the reader.
void testFailedWriteUnderALookup() {
  for (bool onDisk : {false, true}) {
    CacheFixture fixture;
    auto control = std::make_shared<TransferControl>();
    const auto block = fixture.blocks[3];
    publishReusable(fixture, block, std::make_shared<TieredState>(control));
    require(test::stateStep(fixture.cache).gave(), "state was not demoted");
    auto reader = fixture.lookup(129);
    require(reader.state && !reader.state->state()->residentBytes(),
            "the state in flight was not served from disk");
    control->ready = true;
    control->success = false;
    require(fixture.cache.pollTransfers(), "the failing write did not run");
    auto stats = fixture.cache.snapshot().stateCache;
    require(stats.entries == 1 && stats.pinned == 1 && stats.diskBytes == 0 &&
                stats.offloadFailures == 1 && !fixture.lookup(129).state,
            "a failed write under a lookup left a copy behind");
    if (onDisk) {
      control->success = true;
      const StateWriter write = [&](std::function<void()>) { return writeState(control); };
      require(fixture.cache.publishStateToDisk(block, write, false) && fixture.cache.pollTransfers(),
              "the disk publication at the emptied block failed");
    } else {
      fixture.cache.publishCompositeState(block, std::make_shared<TestState>(100), false);
    }
    // The reader's read fails as well; it leaves with its lease.
    fixture.cache.discardState(block, reader.state->state().get());
    reader = {};
    stats = fixture.cache.snapshot().stateCache;
    require(stats.entries == 1 && stats.pinned == 0 && stats.bytes == (onDisk ? 0 : 100) &&
                stats.diskBytes == (onDisk ? 100 : 0) && control->slots == (onDisk ? 1 : 0) &&
                fixture.lookup(129).state,
            "the publication did not take over the emptied entry");
  }
}

// An invalidated state keeps its copies until its readers let go; a publication meanwhile takes the
// entry over.
void testInvalidatedStateUnderALookup() {
  for (bool onDisk : {false, true}) {
    CacheFixture fixture;
    auto control = std::make_shared<TransferControl>();
    control->ready = true;
    const auto block = fixture.blocks[3];
    publishReusable(fixture, block, std::make_shared<TieredState>(control));
    require(test::stateStep(fixture.cache).gave() && fixture.cache.pollTransfers(),
            "state was not written");
    auto first = fixture.lookup(129);
    auto reader = fixture.lookup(129);
    PromotionTicket ticket;
    fixture.cache.promoteState(first, [&] { return ticket.snapshot(); });
    fixture.cache.invalidateState(block);
    first = {};
    auto stats = fixture.cache.snapshot().stateCache;
    require(stats.entries == 1 && stats.pinned == 1 && stats.bytes == 100 && stats.diskBytes == 100 &&
                !fixture.lookup(129).state,
            "the invalidated state did not stay under its reader, or matched a lookup");
    if (onDisk) {
      const StateWriter write = [&](std::function<void()>) { return writeState(control); };
      require(fixture.cache.publishStateToDisk(block, write, false) && fixture.cache.pollTransfers(),
              "the disk publication at the invalidated state failed");
    } else {
      fixture.cache.publishCompositeState(block, std::make_shared<TestState>(100), false);
    }
    reader = {};
    stats = fixture.cache.snapshot().stateCache;
    require(stats.entries == 1 && stats.pinned == 0 && stats.bytes == (onDisk ? 0 : 100) &&
                stats.diskBytes == (onDisk ? 100 : 0) && control->slots == (onDisk ? 1 : 0) &&
                fixture.lookup(129).state,
            "the publication did not take over the invalidated state");
  }
}

// A lookup can keep an invalid entry alive across a new publication at
// the same block. Only the new handle can retire the replacement.
void testCheckpointReplacedUnderALookup() {
  for (bool failedWrite : {false, true}) {
    CacheFixture fixture;
    auto &cache = fixture.cache;
    const auto block = fixture.blocks[1];
    auto control = std::make_shared<TransferControl>();
    if (failedWrite) {
      const StateWriter write = [&](std::function<void()>) { return writeState(control); };
      require(cache.publishStateToDisk(block, write, true), "disk checkpoint was refused");
    } else {
      cache.publishCompositeState(block, std::make_shared<TestState>(100), true);
    }
    const StateCheckpoint previous = cache.checkpointState(block);
    cache.markReply(previous);
    auto reader = fixture.lookup(65);
    require(reader.resumeBoundary() == 64 && !cache.retireCheckpointState(previous), "lookup did not pin its source");
    if (failedWrite) {
      control->ready = true;
      control->success = false;
      require(cache.pollTransfers(), "the failing write did not run");
    } else {
      cache.invalidateState(block);
    }
    require(!cache.checkpointState(block) && !fixture.lookup(65).state, "invalid checkpoint was still visible");
    cache.publishCompositeState(block, std::make_shared<TieredState>(control), true);
    reader = {};
    const StateCheckpoint next = cache.checkpointState(block);
    require(next && next.publication != previous.publication && cache.retireCheckpointState(previous) &&
                fixture.lookup(65).resumeBoundary() == 64,
            "retiring an invalidated checkpoint removed its replacement");
    control->success = true;
    control->ready = true;
    require(test::stateStep(cache).gave() && cache.pollTransfers() && fixture.lookup(65).resumeBoundary() == 64,
            "a replacement inherited the invalidated reply's no-write policy");
    require(cache.retireCheckpointState(next) && !fixture.lookup(65).state, "replacement did not retire");
  }
}

// A restart adopts a disk checkpoint without counting it as newly
// published. Even the first publication after startup needs a new identity.
void testAdoptedCheckpointReplacedUnderALookup() {
  test::TestKvStorage storage(4, 100, 1);
  KvPool pool(storage, 4);
  CacheRecency recency;
  KvCache kv(pool, recency);
  StateCache states(kv, recency, {}, false);
  auto pages = pool.acquirePages(1);
  require(pages.granted(), "fixture KV was refused");
  const std::array<uint32_t, KvCache::pageTokens> tokens{};
  const uint64_t block = kv.insert(0, tokens, pages.pages.front(), {}).id;
  pool.releasePage(pages.pages.front(), false);
  auto control = std::make_shared<TransferControl>();
  states.adoptDisk(block, std::make_shared<TieredState>(control, true), recency.next(), true);
  const StateCheckpoint before = states.checkpointState(block);
  auto reader = states.acquireDeepest(std::span(&block, 1));
  require(before && reader && !states.snapshot().publications, "adoption counted as a publication");
  states.invalidate(block);
  states.publishCompositeState(block, std::make_shared<TestState>(100), true);
  reader.reset();
  const StateCheckpoint after = states.checkpointState(block);
  require(states.retireCheckpointState(before) && states.contains(block) && after.publication != before.publication &&
              states.snapshot().publications == 1 && states.retireCheckpointState(after),
          "the adopted checkpoint retired its replacement");
}

// A failed write is counted even when its entry left before it landed: a retired checkpoint,
// or a condemned state a new publication replaced.
void testFailedWriteIsCountedAfterItsEntryLeft() {
  for (bool replaced : {false, true}) {
    CacheFixture fixture;
    auto control = std::make_shared<TransferControl>();
    const auto block = fixture.blocks[3];
    if (replaced) {
      publishReusable(fixture, block, std::make_shared<TieredState>(control));
      require(test::stateStep(fixture.cache).gave(), "state was not demoted");
      {
        auto reader = fixture.lookup(129);
        fixture.cache.discardState(block, reader.state->state().get());
      }
      fixture.cache.publishCompositeState(block, std::make_shared<TestState>(100), false);
    } else {
      const StateWriter write = [&](std::function<void()>) { return writeState(control); };
      require(fixture.cache.publishStateToDisk(block, write, true) &&
                  fixture.cache.retireCheckpointState(fixture.cache.checkpointState(block)),
              "the checkpoint in flight was not retired");
    }
    control->ready = true;
    control->success = false;
    require(fixture.cache.pollTransfers(), "the failing write did not run");
    const auto stats = fixture.cache.snapshot().stateCache;
    require(stats.offloads == 1 && stats.offloadFailures == 1 &&
                stats.entries == (replaced ? 1 : 0) && control->slots == 0,
            "a failed write went uncounted");
  }
}

// A full quota gives up its oldest copy for a state written from a lane;
// when the disk holds nothing to give, nothing is published.
void testDiskPublicationMakesRoom() {
  CacheFixture fixture;
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  control->capacity = 1;
  publishReusable(fixture, fixture.blocks[1], std::make_shared<TieredState>(control));
  require(test::stateStep(fixture.cache).gave() && fixture.cache.pollTransfers() &&
              control->slots == 1,
          "the older state did not fill the quota");
  const StateWriter write = [&](std::function<void()>) { return writeState(control); };
  require(fixture.cache.publishStateToDisk(fixture.blocks[3], write, false) &&
              fixture.cache.pollTransfers(),
          "the full quota refused the lane's state");
  const auto stats = fixture.cache.snapshot().stateCache;
  require(stats.entries == 1 && stats.offloads == 2 && control->slots == 1 &&
              !fixture.lookup(65).state && fixture.lookup(129).state,
          "the older copy did not make room for the new one");
  control->capacity = 0;
  CacheFixture empty;
  require(!empty.cache.publishStateToDisk(empty.blocks[3], write, false) &&
              empty.cache.snapshot().stateCache.entries == 0 &&
              !empty.lookup(129).lostState,
          "a state was published without a disk copy");
}

// Quota replacement is one order over KV and state copies: redundant copies first, then the oldest
// unique one.
void testDiskReplacementSpansStatesAndKv() {
  test::TestKvTier tier;
  tier.capacity = 1;
  CacheFixture fixture(&tier);
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  control->capacity = 1;
  publishReusable(fixture, fixture.blocks[3], std::make_shared<TieredState>(control));
  require(test::stateStep(fixture.cache).gave() && fixture.cache.pollTransfers(),
          "state was not demoted");
  require(test::evictStep(fixture.cache).gave() && tier.demotions == 1,
          "leaf was not written");
  tier.complete();
  require(fixture.cache.pollTransfers(), "leaf did not land");
  // Both come back: the block and its state hold RAM and disk copies.
  {
    auto lookup = fixture.lookup(129);
    fixture.cache.beginRequest(2);
    require(admitRestore(fixture.cache, 2, lookup).granted(), "restore was denied");
    tier.complete();
    require(fixture.cache.pollTransfers(), "restore did not land");
    PromotionTicket ticket;
    fixture.cache.promoteState(lookup, [&] { return ticket.snapshot(); });
    require(ticket.copies == 1, "state was not promoted");
    lookup = {};
    fixture.cache.endRequest(2);
  }
  auto stats = fixture.cache.snapshot();
  require(stats.kvTier.diskBlocks == 1 && stats.pool.pagesPrefix == 4 &&
              stats.stateCache.bytes == 100 && stats.stateCache.diskBytes == 100,
          "restore did not leave both copies of both");
  // A new state at block 2 needs disk room. The oldest RAM copy leaves RAM
  // for nothing first; then the write gives up the redundant KV copy and,
  // when that is not enough, the state copy that is the only one.
  fixture.cache.publishCompositeState(fixture.blocks[2], std::make_shared<TieredState>(control), false);
  require(test::stateStep(fixture.cache).gave() &&
              fixture.cache.snapshot().stateCache.offloads == 1,
          "the restored state was written again");
  require(test::stateStep(fixture.cache).gave() && fixture.cache.pollTransfers(),
          "new state was not written");
  stats = fixture.cache.snapshot();
  require(stats.stateCache.offloads == 2 && stats.stateCache.entries == 1 && control->slots == 1 &&
              stats.kvTier.diskBlocks == 0 && stats.pool.pagesPrefix == 4 &&
              fixture.lookup(97).state && !fixture.lookup(97).state->state()->residentBytes(),
          "disk replacement did not give up redundant copies before the only ones");
}

// When only the KV tier failed to start, the states' file still draws on the
// disk quota, and the quota and its IO are reported all the same.
void testQuotaWithoutTheKvTier() {
  constexpr uint64_t size = kHostPageBytes;
  auto budget = std::make_shared<model::DiskBudget>(4 * size);
  test::TestKvStorage storage{4, 100, 1};
  KvPool pool{storage, 4};
  engine::Cache cache(pool, nullptr, budget);
  model::SlotFile states(size, budget);
  auto slot = states.acquire(size);
  std::vector<std::byte> source(size, std::byte{1}), restored(size);
  require(slot && states.write(slot, {source}, {})->wait() &&
              states.read(slot, {restored}, {})->wait(),
          "state file IO failed");
  const auto tier = cache.snapshot().kvTier;
  require(tier.capacityBytes == 4 * size && tier.usedBytes == size && tier.readBytes == size &&
              tier.writtenBytes == size && tier.fileBytes == size && tier.diskBlocks == 0 &&
              tier.diskBytes == 0,
          "the disk quota went unreported without the KV tier");
}

// Under random traffic the SSD tier only adds hits: RAM contents match a cache without the tier
// step for step.
void testTierOnlyAddsToTierOff() {
  for (uint32_t seed = 1; seed <= 64; ++seed) {
    Prefixes off, on;
    auto control = std::make_shared<TransferControl>();
    control->ready = true;
    uint32_t random = seed;
    const auto next = [&] { return (random = random * 1664525u + 1013904223u) >> 8; };
    for (int step = 0; step < 48; ++step) {
      const uint32_t index = next() % 4;
      switch (next() % 4) {
      case 0: { // a request reaching this boundary publishes unless RAM has it
        auto a = off.lookup(index);
        auto b = on.lookup(index);
        require(!a.state || (b.state && b.state->state()->residentBytes()),
                "a RAM state without the tier is not resident with it");
        const bool resident = a.state.has_value();
        a = {};
        b = {};
        if (resident) break;
        off.cache.publishCompositeState(off.blocks[index], std::make_shared<TestState>(100), false);
        on.cache.publishCompositeState(on.blocks[index], std::make_shared<TieredState>(control), false);
        break;
      }
      case 1: { // a request uses this prefix
        auto a = off.lookup(index);
        auto b = on.lookup(index);
        require(!a.state || b.state, "a hit without the tier missed with it");
        off.cache.recordLookup(a);
        on.cache.recordLookup(b);
        break;
      }
      default: // memory pressure recycles one buffer on each side
        static_cast<void>(test::stateStep(off.cache));
        static_cast<void>(test::stateStep(on.cache));
        static_cast<void>(on.cache.pollTransfers());
      }
      require(on.cache.snapshot().stateCache.bytes == off.cache.snapshot().stateCache.bytes,
              "RAM occupancy diverged from the cache without the tier");
    }
  }
}

// A demotion must not cost a second state: with room for two states the tier keeps the hit a cache
// without it gets.
// A claim the engine's limit refused for one KV page takes a cached page in
// place, as the count said, though no extent can empty: a lane's request
// holds the rest of the pool. One page is written for it, not the chain.
void testAMemoryClaimForAPageTakesACachedPageInPlace() {
  test::TestKvTier tier;
  tier.transferLimit = 64;
  auto budget = std::make_shared<model::DiskBudget>(16 * tier.slotBytes());
  tier.budget = budget;
  test::TestKvStorage storage{12, 100, 4};
  KvPool pool{storage, 4};
  engine::Cache cache(pool, &tier, budget);
  cache.beginRequest(1);
  require(admitTokens(cache, 1, 10 * KvCache::pageTokens).granted(), "the lane's pages were denied");
  std::vector<uint32_t> prompt(2 * KvCache::pageTokens + 1);
  std::iota(prompt.begin(), prompt.end(), 1000);
  cache.beginRequest(2);
  require(admitTokens(cache, 2, 2 * KvCache::pageTokens).granted(), "the chain's pages were denied");
  cache.publishCommittedBlocks(2, prompt, 2 * KvCache::pageTokens, {});
  const uint64_t tail = cache.blockAt(2, 2 * KvCache::pageTokens);
  cache.endRequest(2);
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  cache.publishCompositeState(tail, std::make_shared<TieredState>(control), false);
  require(test::stateStep(cache).gave() && cache.pollTransfers() && !cache.stateResident(tail),
          "the chain's state was not written");
  require(pool.freePageCount() == 0 && pool.reusablePages() == 2, "fixture geometry changed");
  const uint32_t demotions = tier.demotions;
  const FreeResult freed = test::freeFromCache(cache, test::kInServiceGrowth, {.bytes = 100, .pages = 1});
  require(freed.outcome != FreeOutcome::Short && freed.pages == 1 && tier.demotions - demotions == 1,
          "a memory claim for a page took " + std::to_string(freed.pages) + " pages with " +
              std::to_string(tier.demotions - demotions) + " writes, outcome " +
              std::to_string(static_cast<int>(freed.outcome)));
  cache.checkInvariants();
}

void testDemotionCostsNoSecondState() {
  CacheFixture fixture;
  auto control = std::make_shared<TransferControl>();
  publishReusable(fixture, fixture.blocks[0], std::make_shared<TieredState>(control)); // A, A
  fixture.cache.publishCompositeState(fixture.blocks[3], std::make_shared<TieredState>(control), false); // B
  require(test::stateStep(fixture.cache).gave(),
          "no buffer was recycled for C"); // C needs a buffer
  {
    auto b = fixture.lookup(129);
    require(b.state && b.state->kvBlock() == fixture.blocks[3] && b.state->state()->residentBytes() == 100,
            "the demotion of A evicted B as well");
  }
  control->ready = true;
  require(fixture.cache.pollTransfers() && fixture.lookup(33).state &&
              !fixture.lookup(33).state->state()->residentBytes(),
          "A did not reach the disk tier");
}

void testCancelledRestoreStopsQueuedReads() {
  for (unsigned completed = 0; completed < 4; ++completed) {
    for (unsigned peerBlocks : {0u, 2u, 4u}) {
      test::TestKvTier tier;
      tier.transferLimit = 1;
      CacheFixture fixture(&tier);
      auto control = std::make_shared<TransferControl>();
      control->ready = true;
      if (peerBlocks == 2) {
        fixture.cache.publishCompositeState(fixture.blocks[1],
                                            std::make_shared<TieredState>(control), false);
        require(test::stateStep(fixture.cache).gave() && fixture.cache.pollTransfers(),
                "shared prefix state demotion failed");
      }
      fixture.cache.publishCompositeState(fixture.blocks[3],
                                          std::make_shared<TieredState>(control), false);
      require(test::stateStep(fixture.cache).gave() && fixture.cache.pollTransfers(),
              "state demotion failed");
      demoteLeaves(fixture.cache, tier, 4);
      auto lookup = fixture.lookup(129);
      fixture.cache.beginRequest(2);
      require(admitRestore(fixture.cache, 2, lookup).granted(), "restore was denied");
      if (peerBlocks) {
        auto peerLookup = fixture.lookup(peerBlocks * KvCache::pageTokens + 1);
        fixture.cache.beginRequest(3);
        require(peerLookup.state && admitRestore(fixture.cache, 3, peerLookup).granted(),
                "peer restore was denied");
      }
      for (unsigned i = 0; i < completed; ++i) {
        tier.complete();
        static_cast<void>(fixture.cache.pollTransfers());
        static_cast<void>(fixture.cache.pollTransfers());
      }
      require(tier.restores == completed + 1, "restore window did not advance");
      lookup = {};
      fixture.cache.endRequest(2);
      for (unsigned i = 0; i < 12; ++i) {
        tier.complete();
        static_cast<void>(fixture.cache.pollTransfers());
      }
      require(tier.restores == std::max(peerBlocks, completed + 1),
              "cancelled restore read unused pages or interrupted a shared restore");
      require(tier.inFlight() == 0 && fixture.cache.snapshot().kvTier.diskBlocks == 4 &&
                  fixture.lookup(129).resumeBoundary() == 128,
              "cancellation stranded transfers or discarded the disk prefix");
      if (peerBlocks) {
        require(fixture.cache.kvRestoreStatus(3) == KvRestoreStatus::None,
                "shared restore did not finish");
        fixture.cache.endRequest(3);
      }
      auto retry = fixture.lookup(129);
      fixture.cache.beginRequest(4);
      require(admitRestore(fixture.cache, 4, retry).granted(), "retry restore was denied");
      for (unsigned i = 0; i < 12; ++i) {
        tier.complete();
        static_cast<void>(fixture.cache.pollTransfers());
      }
      require(fixture.cache.kvRestoreStatus(4) == KvRestoreStatus::None && tier.restores == 4,
              "retry failed or reread already restored pages");
      retry = {};
      fixture.cache.endRequest(4);
    }
  }
}

// A leaf whose state went to disk is written, not dropped; its prefix then matches through disk and
// requests wait for the restore.
void testKvDemotionAndRestoreLifecycle() {
  test::TestKvTier tier;
  CacheFixture fixture(&tier);
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  fixture.cache.publishCompositeState(fixture.blocks[3], std::make_shared<TieredState>(control), false);
  // The state goes first and frees its RAM at once; the leaf under it is
  // then worth keeping.
  require(reclaimStateBytes(fixture.cache) == 100 &&
              tier.demotions == 0 && fixture.cache.pollTransfers(),
          "state was not demoted ahead of its leaf");
  const auto step = test::evictStep(fixture.cache);
  require(step.gave() && step.nowBytes == 0 && tier.demotions == 1 &&
              tier.slots == 1 && fixture.pool.freePageCount() == 0,
          "leaf under a disk state was dropped or freed before its copy landed");
  auto stats = fixture.cache.snapshot();
  require(stats.kvTier.pendingPages == 1 && stats.pool.pagesPrefix == 4 &&
              stats.kvTier.diskBlocks == 1,
          "pending demotion was not accounted");
  require(!fixture.cache.pollTransfers() &&
              !test::evictStep(fixture.cache).gave(),
          "the chain was reclaimed past its demoting leaf");
  tier.complete();
  require(fixture.cache.pollTransfers() && fixture.pool.freePageCount() == 1,
          "landed copy did not free the page");
  stats = fixture.cache.snapshot();
  require(stats.kvTier.demotions == 1 && stats.kvTier.pendingPages == 0 &&
              stats.pool.pagesPrefix == 3 && stats.kvTier.diskBlocks == 1 &&
              stats.kvTier.diskBytes == 100 && stats.stateCache.diskBytes == 100,
          "tier accounting after the demotion is off");
  {
    auto lookup = fixture.lookup(129);
    require(lookup.kvBoundary == 128 && lookup.state &&
                lookup.state->kvBlock() == fixture.blocks[3] &&
                !lookup.state->state()->residentBytes(),
            "prefix on disk did not match");
    fixture.cache.beginRequest(2);
    require(admitRestore(fixture.cache, 2, lookup).granted() &&
                fixture.cache.kvRestoreStatus(2) == KvRestoreStatus::Pending &&
                tier.restores == 1 && fixture.pool.freePageCount() == 0 &&
                fixture.cache.pageTable(2).pages.size() == 4,
            "restore did not take a page for the disk-only block");
    // A second request on the same prefix waits for the same restore.
    auto again = fixture.lookup(129);
    fixture.cache.beginRequest(3);
    require(admitRestore(fixture.cache, 3, again).granted() &&
                fixture.cache.kvRestoreStatus(3) == KvRestoreStatus::Pending && tier.restores == 1,
            "a second request started its own restore");
    require(!fixture.cache.pollTransfers(), "restore finished before the tier did");
    tier.complete();
    require(fixture.cache.pollTransfers() &&
                fixture.cache.kvRestoreStatus(2) == KvRestoreStatus::None &&
                fixture.cache.kvRestoreStatus(3) == KvRestoreStatus::None,
            "restore did not complete for both requests");
    fixture.cache.recordLookup(lookup);
    stats = fixture.cache.snapshot();
    require(stats.kvTier.restores == 1,
            "disk KV hit was not counted");
    again = {};
    lookup = {};
    fixture.cache.endRequest(2);
    fixture.cache.endRequest(3);
  }
  // Both tiers hold the block now: its next reclaim costs no write, and the
  // state on disk stays.
  require(test::evictStep(fixture.cache).gave() &&
              tier.demotions == 1 && fixture.pool.freePageCount() == 1 &&
              fixture.cache.snapshot().pool.pagesPrefix == 3 &&
              fixture.cache.snapshot().stateCache.diskBytes == 100,
          "a block with a disk copy was written again or lost its state");
}

// Pressure writes the states it evicts to the SSD cache, which keeps them by its own LRU, but the
// history sparse history leaves: a prompt's last checkpoint, which another conversation with the
// same long system prompt resumes from, is written; the point its conversation went on from, 64
// tokens past that checkpoint's copy (within 8,192), leaves unwritten, and the conversation's
// earlier turn resumes from the checkpoint's copy.
void testEvictedCheckpointsAndSupersededPointsStayOnTheSsd() {
  test::TestKvTier tier;
  CacheFixture fixture(&tier);
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  control->capacity = 4;
  // The system prompt ends at the first block, with its last checkpoint; the
  // conversation's point at the second block is superseded by the one at its
  // third, which a request went on from to its last (a finished request's
  // last point alone supersedes nothing: it may be a side question's).
  fixture.cache.publishCompositeState(fixture.blocks[0], std::make_shared<TieredState>(control), true);
  fixture.cache.publishCompositeState(fixture.blocks[1], std::make_shared<TieredState>(control), false);
  fixture.cache.publishCompositeState(fixture.blocks[2], std::make_shared<TieredState>(control), false);
  fixture.cache.publishCompositeState(fixture.blocks[3], std::make_shared<TieredState>(control), false);
  require(!fixture.cache.newestPoint(fixture.blocks[1]) && fixture.cache.newestPoint(fixture.blocks[3]),
          "the conversation's points are not as the test needs");
  // In-service work takes everything, each write landing before its next
  // step.
  for (uint32_t step = 0; step < 64 && test::releaseStep(fixture.cache).gave(); ++step) {
    tier.complete();
    static_cast<void>(fixture.cache.pollTransfers());
  }
  require(fixture.cache.snapshot().stateCache.offloads == 3 && !fixture.cache.stateResident(fixture.blocks[0]) &&
              !fixture.cache.stateResident(fixture.blocks[1]) && !fixture.cache.stateResident(fixture.blocks[3]) &&
              tier.demotions == 4 && !fixture.pool.allocatedBytes(),
          "pressure did not write every state it evicted but the sparse history, and the KV they restore through");

  // Another conversation with the same system prompt resumes from the
  // checkpoint's disk copy.
  std::vector<uint32_t> other(fixture.prompt.begin(), fixture.prompt.begin() + KvCache::pageTokens);
  other.push_back(4242);
  {
    CacheLookup lookup = fixture.cache.lookup(other, {});
    require(lookup.state && lookup.state->kvBlock() == fixture.blocks[0] && !lookup.state->state()->residentBytes() &&
                lookup.resumeBoundary() == KvCache::pageTokens,
            "a conversation with the same system prompt did not find the checkpoint on the SSD");
    fixture.cache.beginRequest(2);
    require(admitRestore(fixture.cache, 2, lookup).granted() &&
                fixture.cache.kvRestoreStatus(2) == KvRestoreStatus::Pending,
            "the system prompt's KV was not restored");
    tier.complete();
    require(fixture.cache.pollTransfers() && fixture.cache.kvRestoreStatus(2) == KvRestoreStatus::None,
            "the system prompt's restore did not complete");
  }
  fixture.cache.endRequest(2);
  // The conversation's earlier turn resumes from the checkpoint's copy, at
  // most 8,192 tokens back.
  {
    CacheLookup lookup = fixture.lookup(2 * KvCache::pageTokens + 1);
    require(lookup.state && lookup.state->kvBlock() == fixture.blocks[0] && !lookup.state->state()->residentBytes() &&
                lookup.resumeBoundary() == KvCache::pageTokens,
            "the conversation's earlier turn did not resume from the nearest copy below it");
  }
  fixture.cache.checkInvariants();
}

// Sparse history: of a long conversation's history leaving memory, one point in about every 8,192 tokens is written,
// the first of each run. A conversation of twelve turns of 2,048 tokens, a point at each, every one but the newest
// history, leaves memory as claims take its states one at a time, each write landing before the next claim, with an
// SSD cache that takes writes. Each turn's go-back then resumes at most 8,192 tokens below it, from the SSD; the
// points written lie more than 8,192 tokens apart, each written once: the 1st, 6th and 11th turns' of eleven. The
// newest stays. On a dense and a windowed layout alike: a point sparse history keeps on a windowed layout has its
// tail's window parts written as transfers are polled (Cache::writeWindowsAhead), not left to a walk.
void testSparseHistoryWritesAPointEveryEightThousandTokens() {
  constexpr uint32_t kTurn = 2048 / KvCache::pageTokens, kTurns = 12;
  constexpr uint32_t kSpacing = engine::Cache::kSparseHistoryTokens;
  for (const bool windowed : {false, true}) {
    test::TestKvTier tier{false, windowed ? 200u : 0u};
    tier.capacity = 4096;
    test::TestKvStorage storage{4096, 100, 64};
    KvPool pool{storage, 4};
    engine::Cache cache{pool, &tier, nullptr, std::nullopt,
                        windowed ? std::optional(CacheWindowPolicy{32, 2}) : std::nullopt};
    auto control = std::make_shared<TransferControl>();
    control->ready = true;
    control->capacity = 64;
    std::vector<uint32_t> prompt(kTurn * kTurns * KvCache::pageTokens + 1);
    std::iota(prompt.begin(), prompt.end(), 7000u);
    std::vector<uint64_t> points;
    cache.beginRequest(1);
    require(admitTokens(cache, 1, kTurn * kTurns * KvCache::pageTokens + 1).granted(),
            "fixture: the conversation was refused");
    for (uint32_t turn = 1; turn <= kTurns; ++turn) {
      cache.publishCommittedBlocks(1, prompt, turn * kTurn * KvCache::pageTokens, {});
      points.push_back(cache.blockAt(1, turn * kTurn * KvCache::pageTokens));
      cache.publishCompositeState(points.back(), std::make_shared<TieredState>(control), false, 1);
    }
    cache.endRequest(1);
    const ClaimSpec growth{.cls = ClaimClass::Growth};
    for (int step = 0; step < 64 && std::any_of(points.begin(), points.end() - 1, [&](uint64_t point) {
                         return cache.stateResident(point);
                       });
         ++step) {
      static_cast<void>(test::freeFromCache(cache, growth, {.stateBuffers = 1}));
      tier.complete();
      static_cast<void>(cache.pollTransfers());
    }
    const std::string layout = windowed ? "windowed: " : "dense: ";
    require(std::none_of(points.begin(), points.end() - 1, [&](uint64_t point) { return cache.stateResident(point); }) &&
                cache.stateResident(points.back()),
            layout + "the history did not leave memory, or the newest point did");
    uint32_t written = 0, last = 0;
    for (uint32_t turn = 1; turn < kTurns; ++turn) {
      const uint32_t at = turn * kTurn * KvCache::pageTokens;
      const uint32_t resumed = cache.lookup(std::span<const uint32_t>(prompt).first(at + 1), {}).resumeBoundary();
      require(resumed <= at && at - resumed <= kSpacing,
              layout + "turn " + std::to_string(turn) + "'s go-back resumed at token " + std::to_string(resumed) +
                  " of " + std::to_string(at));
      if (resumed != at)
        continue;
      require(!last || at - last > kSpacing, layout + "two written points lie " + std::to_string(at - last) +
                                                 " tokens apart, within sparse history's spacing");
      last = at;
      ++written;
    }
    require(written == 3 && control->slots == 3 && cache.snapshot().stateCache.offloads == 3,
            layout + std::to_string(written) + " history points are on the SSD, " +
                std::to_string(cache.snapshot().stateCache.offloads) + " writes made");
    cache.checkInvariants();
  }
}

// A write sparse history makes for a history point has the worth of history: at a full quota it takes no point's
// only copy. An idle conversation's newest point fills the state copies' room with its only copy; a second
// conversation's oldest point, history behind the two a request went on to, with no copy within 8,192 tokens below
// it, is written only as far as the quota takes that worth, so it leaves memory unwritten, and the idle point's copy
// stays.
void testAHistoryWriteTakesNoPointsOnlyCopy() {
  test::TestKvTier tier;
  CacheFixture fixture(&tier);
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  control->capacity = 1;
  const auto conversation = [&](uint64_t id, uint32_t first, uint32_t pages) {
    std::vector<uint32_t> tokens(pages * KvCache::pageTokens + 1);
    std::iota(tokens.begin(), tokens.end(), first);
    fixture.cache.beginRequest(id);
    require(admitTokens(fixture.cache, id, pages * KvCache::pageTokens).granted(), "fixture: a conversation was refused");
    std::vector<uint64_t> points;
    for (uint32_t page = 1; page <= pages; ++page) {
      fixture.cache.publishCommittedBlocks(id, tokens, page * KvCache::pageTokens, {});
      points.push_back(fixture.cache.blockAt(id, page * KvCache::pageTokens));
      fixture.cache.publishCompositeState(points.back(), std::make_shared<TieredState>(control), false);
    }
    fixture.cache.endRequest(id);
    return std::pair{tokens, points};
  };
  const auto [idle, idlePoints] = conversation(10, 50'000, 1);
  require(test::stateStep(fixture.cache).gave() && fixture.cache.pollTransfers() &&
              !fixture.cache.stateResident(idlePoints[0]) && control->slots == 1,
          "fixture: the idle conversation's point was not written");
  const auto [busy, busyPoints] = conversation(11, 90'000, 3);
  require(test::freeFromCache(fixture.cache, {.cls = ClaimClass::Growth}, {.stateBuffers = 1}).gave() &&
              !fixture.cache.stateResident(busyPoints[0]) && fixture.cache.stateResident(busyPoints[2]),
          "the claim did not take the history point");
  static_cast<void>(fixture.cache.pollTransfers());
  require(control->slots == 1 &&
              fixture.cache.lookup(idle, {}).resumeBoundary() == KvCache::pageTokens &&
              fixture.cache.lookup(std::span<const uint32_t>(busy).first(KvCache::pageTokens + 1), {})
                      .resumeBoundary() == 0,
          "a history write displaced an idle conversation's newest point's only copy");
  fixture.cache.checkInvariants();
}

// Leaves nothing depends on are dropped, never written; a parent whose child
// went to disk is written when its turn comes, so the chain stays whole.
void testTailsDropAndParentsFollowToDisk() {
  test::TestKvTier tier;
  CacheFixture fixture(&tier);
  require(test::evictStep(fixture.cache).gave() &&
              tier.demotions == 0 && fixture.pool.freePageCount() == 1,
          "a tail was written");
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  fixture.cache.publishCompositeState(fixture.blocks[2], std::make_shared<TieredState>(control), false);
  require(reclaimStateBytes(fixture.cache) == 100 &&
              fixture.cache.pollTransfers(),
          "state was not demoted first");
  for (uint32_t written = 1; written <= 3; ++written) {
    require(test::evictStep(fixture.cache).gave() &&
                tier.demotions == written,
            "a block the disk chain depends on was dropped");
    tier.complete();
    require(fixture.cache.pollTransfers() && fixture.pool.freePageCount() == 1 + written,
            "written block did not free its page");
  }
  const auto stats = fixture.cache.snapshot();
  require(stats.pool.pagesPrefix == 0 && stats.kvTier.diskBlocks == 3 && tier.slots == 3 &&
              stats.stateCache.diskBytes == 100,
          "chain did not move to disk whole");
  auto lookup = fixture.lookup(129);
  require(lookup.kvBoundary == 96 && lookup.state,
          "disk chain did not match up to its state");
}

// Once the state a disk child was written for is gone, the parent is not written for that child:
// both go and the page returns.
void testDiskCopiesNoStateNeedsGoWithTheLeaf() {
  {
    test::TestKvTier tier;
    CacheFixture fixture(&tier);
    auto control = std::make_shared<TransferControl>();
    fixture.cache.publishCompositeState(fixture.blocks[3], std::make_shared<TieredState>(control), false);
    require(reclaimStateBytes(fixture.cache) == 100 &&
                test::evictStep(fixture.cache).gave() &&
                tier.demotions == 1,
            "the leaf under a state being written was not written");
    tier.complete();
    control->success = false;
    control->ready = true;
    require(fixture.cache.pollTransfers() && fixture.cache.snapshot().stateCache.entries == 0 &&
                fixture.cache.snapshot().kvTier.diskBlocks == 1,
            "the failed state write left its state, or the leaf did not land");
    fixture.cache.beginRequest(2);
    require(admitTokens(fixture.cache, 2, 64).granted() && tier.demotions == 1 &&
                tier.slots == 0 && fixture.cache.snapshot().kvTier.diskBlocks == 0,
            "a leaf was written for a disk child no state needs");
    fixture.cache.endRequest(2);
  }
  {
    // The quota holds one page, so the parent's demotion replaces the
    // oldest sole copy: the child, and the state on it.
    test::TestKvTier tier;
    tier.capacity = 1;
    CacheFixture fixture(&tier);
    auto control = std::make_shared<TransferControl>();
    control->ready = true;
    fixture.cache.publishCompositeState(fixture.blocks[3], std::make_shared<TieredState>(control), false);
    require(reclaimStateBytes(fixture.cache) == 100 &&
                fixture.cache.pollTransfers() &&
                test::evictStep(fixture.cache).gave() &&
                tier.demotions == 1,
            "leaf was not written");
    tier.complete();
    require(fixture.cache.pollTransfers() && tier.slots == 1, "leaf did not land");
    require(test::evictStep(fixture.cache).gave() &&
                tier.demotions == 1 && tier.slots == 0 && fixture.pool.freePageCount() == 2 &&
                fixture.cache.snapshot().stateCache.entries == 0,
            "a leaf was written after making room took the state it was written for");
  }
}

// A demotion the busy tier refuses keeps its leaf (Pending) while transfers will free room; with
// nothing in flight the leaf goes.
void testRefusedDemotionKeepsTheLeafWhileTransfersLand() {
  test::TestKvTier tier;
  tier.transferLimit = 1;
  CacheFixture fixture(&tier);
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  fixture.cache.publishCompositeState(fixture.blocks[3], std::make_shared<TieredState>(control), false);
  require(reclaimStateBytes(fixture.cache) == 100 &&
              fixture.cache.pollTransfers(),
          "state was not demoted first");
  // One demotion is all the tier takes at a time, and it stays in flight.
  require(test::evictStep(fixture.cache).gave() &&
              tier.demotions == 1 && tier.inFlight() == 1,
          "the first leaf was not written");
  // Its parent is no leaf while the page being written is still resident, so
  // the pass has nothing to give and says so: wait for the transfer.
  const FreeResult busy = test::evictStep(fixture.cache);
  require(!busy.gave() && busy.outcome == FreeOutcome::Pending && tier.demotions == 1 &&
              fixture.cache.snapshot().pool.pagesPrefix == 4,
          "a leaf was dropped or the wait was not reported while the tier was busy");
  fixture.cache.beginRequest(2);
  require(admitTokens(fixture.cache, 2, 32).ledger == FreeOutcome::Pending,
          "a request was failed while a transfer was landing");
  fixture.cache.endRequest(2);
  tier.complete();
  require(fixture.cache.pollTransfers() && tier.inFlight() == 0, "the demotion did not land");
  require(test::evictStep(fixture.cache).gave() && tier.demotions == 2,
          "the leaf was not written once the tier had room");
  tier.complete();
  require(fixture.cache.pollTransfers(), "second leaf did not land");
}

void testUnusableTierDropsTheLeafInstead() {
  test::TestKvTier tier;
  tier.transferLimit = 0;
  CacheFixture fixture(&tier);
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  fixture.cache.publishCompositeState(fixture.blocks[3], std::make_shared<TieredState>(control), false);
  require(reclaimStateBytes(fixture.cache) == 100 &&
              fixture.cache.pollTransfers(),
          "state was not demoted first");
  // Nothing is in flight and nothing ever makes room: waiting would be
  // waiting for nothing, so the leaf and its disk copy go instead.
  require(test::evictStep(fixture.cache).gave() &&
              tier.demotions == 0 && fixture.cache.snapshot().pool.pagesPrefix == 3 &&
              fixture.cache.snapshot().kvTier.demotionsRefused == 1,
          "an unusable tier parked the leaf instead of dropping it");
  fixture.cache.beginRequest(2);
  require(admitTokens(fixture.cache, 2, 32).granted(),
          "a request waited although nothing was in flight");
  fixture.cache.endRequest(2);

  // A leaf a disk subtree depends on stays while that subtree is in use: a
  // lookup holds the state below it. Once the tier takes no writes and the
  // subtree is free, the leaf goes with it, as without a tier, instead of
  // holding its RAM until the server restarts.
  test::TestKvTier second;
  CacheFixture deep(&second);
  deep.cache.publishCompositeState(deep.blocks[3], std::make_shared<TieredState>(control), false);
  require(reclaimStateBytes(deep.cache) == 100 &&
              deep.cache.pollTransfers(),
          "deep state was not demoted");
  require(test::evictStep(deep.cache).gave() && second.demotions == 1,
          "leaf was not written");
  second.complete();
  require(deep.cache.pollTransfers(), "leaf did not land");
  second.writableFile = false;
  {
    auto held = deep.lookup(129);
    require(held.state && !test::evictStep(deep.cache).gave() &&
                deep.cache.snapshot().pool.pagesPrefix == 3 &&
                deep.cache.snapshot().kvTier.diskBlocks == 1,
            "a leaf was dropped under a disk subtree a lookup holds");
  }
  require(test::evictStep(deep.cache).gave() &&
              deep.cache.snapshot().pool.pagesPrefix == 2 &&
              deep.cache.snapshot().kvTier.diskBlocks == 0 &&
              deep.cache.snapshot().stateCache.entries == 0,
          "an unwritable tier kept the leaf and its disk subtree");
  deep.cache.beginRequest(2);
  require(admitTokens(deep.cache, 2, 64).granted(),
          "the dropped leaf's page did not come back");
  deep.cache.endRequest(2);
}

// While the write budget is spent no state is written, in use or not: each goes as without a
// tier. Once the budget has refilled a state is written again.
void testSpentWriteBudgetWritesNoState() {
  test::WriteBudget writes;
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  control->writeBudget = writes.budget;
  writes.spend();
  for (const bool used : {false, true}) {
    test::TestKvTier tier;
    CacheFixture fixture(&tier, false, writes.budget);
    std::optional<StateUse> use;
    if (used)
      use.emplace(fixture.cache.useState(fixture.blocks[3]));
    fixture.cache.publishCompositeState(fixture.blocks[3], std::make_shared<TieredState>(control),
                                        false);
    require(reclaimStateBytes(fixture.cache) == 100 && !fixture.cache.pollTransfers() &&
                control->slots == 0 && !fixture.cache.snapshot().stateCache.entries,
            "a state was written, or kept, while the write budget was spent");
  }
  writes.refill();
  test::TestKvTier tier;
  CacheFixture fixture(&tier, false, writes.budget);
  fixture.cache.publishCompositeState(fixture.blocks[3], std::make_shared<TieredState>(control),
                                      false);
  require(reclaimStateBytes(fixture.cache) == 100 && fixture.cache.pollTransfers() &&
              control->slots == 1,
          "a state was not written once the write budget had refilled");
}

// While the write budget is spent the cache writes no KV either and keeps to memory: a state
// written before keeps its chain only as far as it is on the SSD, so when a leaf it needs leaves
// RAM the state goes with it, as without a tier, and nothing is written.
void testSpentWriteBudgetKeepsToMemory() {
  test::WriteBudget writes;
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  control->writeBudget = writes.budget;
  test::TestKvTier tier;
  tier.capacity = 8;
  CacheFixture fixture(&tier, false, writes.budget);
  fixture.cache.publishCompositeState(fixture.blocks[3], std::make_shared<TieredState>(control),
                                      false);
  require(reclaimStateBytes(fixture.cache) == 100 && fixture.cache.pollTransfers() &&
              control->slots == 1,
          "the state was not written while the budget had room");
  writes.spend();
  const std::optional<double> reopens = writes.budget->admitsAgainAt();
  while (test::evictStep(fixture.cache).gave())
    static_cast<void>(fixture.cache.pollTransfers());
  const CacheSnapshot held = fixture.cache.snapshot();
  require(!tier.demotions && !held.kvTier.diskBlocks && !held.stateCache.entries && control->slots == 0 &&
              !fixture.lookup(129).state.has_value() && held.kvTier.writesGated == DiskWritesGate::Budget,
          "a page was written while the write budget was spent, or the state outlived its chain");
  require(reopens && writes.budget->admitsAgainAt() == reopens,
          "the cache moved the time the write budget admits writes again");
}

// While the write budget is spent the cache keeps to memory as without a
// tier (Cache::takesCacheWrites), so a claim for a state's buffers takes the same state in both: a running lane's
// recovery point before an idle conversation's newest state, which would be lost (Cache::phaseAfter's rule).
void testASpentWriteBudgetOrdersRecoveryPointsAsNoTierDoes() {
  const auto idleStateStays = [](bool tiered) {
    test::WriteBudget writes;
    auto control = std::make_shared<TransferControl>();
    control->ready = true;
    control->writeBudget = writes.budget;
    writes.spend();
    test::TestKvTier tier;
    test::TestKvStorage storage{8, 100, 1};
    KvPool pool{storage, 4};
    engine::Cache cache(pool, tiered ? &tier : nullptr, tiered ? writes.budget : nullptr);
    const auto run = [&](uint64_t id, uint32_t first) {
      std::vector<uint32_t> prompt(2 * KvCache::pageTokens + 1);
      std::iota(prompt.begin(), prompt.end(), first);
      cache.beginRequest(id);
      require(admitTokens(cache, id, 2 * KvCache::pageTokens + 1).granted(), "fixture: KV was refused");
      cache.publishCommittedBlocks(id, prompt, 2 * KvCache::pageTokens, {});
      return cache.blockAt(id, 2 * KvCache::pageTokens);
    };
    const uint64_t idle = run(1, 1000);
    cache.publishCompositeState(idle, std::make_shared<TieredState>(control), false);
    cache.endRequest(1);
    const uint64_t lane = run(2, 5000);
    cache.publishCompositeState(lane, std::make_shared<TieredState>(control), true);
    require(test::freeFromCache(cache, test::kInServiceGrowth, {.stateBuffers = 1}).gave() &&
                cache.snapshot().stateCache.entries == 1 && control->slots == 0,
            "fixture: the claim did not take one state, unwritten");
    const bool stays = cache.stateResident(idle);
    cache.checkInvariants();
    cache.endRequest(2);
    return stays;
  };
  require(idleStateStays(false), "fixture: with no tier the lane's recovery point did not go before the idle state");
  require(idleStateStays(true), "with the write budget spent, a claim took an idle conversation's newest state, lost, "
                                "before the running lane's recovery point; with no tier it takes the recovery point");
}

// A limit that cannot hold one slot makes no room: a leaf a written state
// needs is not written, nothing the tier holds is given up for it, and it
// goes as with no tier, with the copies below it that need it.
void testLimitBelowASlotMakesNoRoom() {
  auto budget = std::make_shared<model::DiskBudget>(uint64_t{1} << 30);
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  test::TestKvTier tier;
  tier.capacity = 8;
  CacheFixture fixture(&tier, false, budget);
  fixture.cache.publishCompositeState(fixture.blocks[3], std::make_shared<TieredState>(control),
                                      false);
  require(reclaimStateBytes(fixture.cache) == 100 && fixture.cache.pollTransfers() &&
              control->slots == 1,
          "the state was not written");
  require(test::evictStep(fixture.cache).gave() &&
              tier.demotions == 1,
          "the deepest page the state needs was not written");
  tier.complete();
  require(fixture.cache.pollTransfers(), "the page did not land");
  budget->setLimitBytes(tier.slotBytes() - 1);
  static_cast<void>(test::evictStep(fixture.cache));
  const CacheSnapshot held = fixture.cache.snapshot();
  require(tier.demotions == 1 && !held.kvTier.diskBlocks && !fixture.lookup(129).state,
          "a limit below a slot wrote a page, or kept a leaf no write can take");
  fixture.cache.checkInvariants();
}

// A leaf with disk-only children whose demotion cannot start, with nothing
// in flight to wait for, goes with those children, as with no tier: it is
// never erased under them, and the request has its pages rather than wait
// for something that will never happen.
void testParentGoesWithItsDiskChildrenWhenNoWriteCanStart() {
  test::TestKvTier tier;
  CacheFixture fixture(&tier, false, test::ampleDiskBudget());
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  fixture.cache.publishCompositeState(fixture.blocks[3], std::make_shared<TieredState>(control), false);
  require(reclaimStateBytes(fixture.cache) == 100 &&
              fixture.cache.pollTransfers() &&
              test::evictStep(fixture.cache).gave() &&
              tier.demotions == 1,
          "leaf was not written");
  tier.complete();
  require(fixture.cache.pollTransfers() && fixture.pool.freePageCount() == 1, "leaf did not land");
  tier.transferLimit = 0;
  fixture.cache.beginRequest(2);
  require(admitTokens(fixture.cache, 2, 64).granted() && tier.demotions == 1 &&
              !fixture.cache.snapshot().kvTier.diskBlocks && !fixture.lookup(129).state,
          "the parent of a disk block stayed with no write to wait for, or went without its subtree");
  fixture.cache.endRequest(2);
  fixture.cache.checkInvariants();
}

// While one state write is in flight, a pressure pass keeps the next state
// in RAM rather than dropping it; the pass after the write takes it.
void testSecondStateWaitsForTheWrite() {
  CacheFixture fixture;
  auto control = std::make_shared<TransferControl>();
  publishReusable(fixture, fixture.blocks[0], std::make_shared<TieredState>(control));
  publishReusable(fixture, fixture.blocks[3], std::make_shared<TieredState>(control));
  require(reclaimStateBytes(fixture.cache) == 100,
          "first state was not written");
  auto stats = fixture.cache.snapshot().stateCache;
  require(stats.entries == 2 && stats.bytes == 100 && stats.diskBytes == 100 && stats.offloads == 1,
          "first write did not free its RAM");
  require(!test::evictStep(fixture.cache).gave(),
          "a state was dropped or a leaf under one was taken while a write was in flight");
  stats = fixture.cache.snapshot().stateCache;
  require(stats.entries == 2 && stats.bytes == 100 && stats.evictions == 0,
          "the waiting state did not stay");
  control->ready = true;
  require(fixture.cache.pollTransfers() &&
              reclaimStateBytes(fixture.cache) == 100,
          "the waiting state was not written after the first landed");
  stats = fixture.cache.snapshot().stateCache;
  require(stats.entries == 2 && stats.bytes == 0 && stats.diskBytes == 200 && stats.offloads == 2 &&
              control->slots == 2,
          "second write did not land beside the first");
}

// A checkpoint whose write waits for the slot holds nothing else back: KV and ordinary states
// behind it go meanwhile.
void testWaitingCheckpointHoldsBackNothingElse() {
  CacheFixture fixture;
  auto control = std::make_shared<TransferControl>();
  fixture.cache.publishCompositeState(fixture.blocks[0], std::make_shared<TieredState>(control), false);
  require(test::stateStep(fixture.cache).gave(), "first state was not written");
  fixture.publish(2);
  fixture.cache.publishCompositeState(fixture.blocks[1], std::make_shared<TieredState>(control),
                                      true);
  // The idle tail is the oldest and needs no transfer; the ordinary state
  // cannot be written and goes next, then the leaf it stood on.
  require(test::evictStep(fixture.cache).gave() &&
              fixture.cache.snapshot().pool.pagesPrefix == 3,
          "the waiting checkpoint held back an idle KV tail");
  require(reclaimStateBytes(fixture.cache) == 100 &&
              fixture.cache.snapshot().stateCache.entries == 2,
          "the waiting checkpoint held back an ordinary state");
  require(test::evictStep(fixture.cache).gave() &&
              fixture.cache.snapshot().pool.pagesPrefix == 2,
          "the waiting checkpoint held back the leaf a state left");
  const FreeResult waiting = test::evictStep(fixture.cache);
  auto stats = fixture.cache.snapshot().stateCache;
  require(!waiting.gave() && (waiting.outcome == FreeOutcome::Pending) && stats.bytes == 100 &&
              stats.checkpointEntries == 1 && stats.checkpointEvictions == 0,
          "the checkpoint did not wait for the write in flight");
  control->ready = true;
  require(fixture.cache.pollTransfers() &&
              reclaimStateBytes(fixture.cache) == 100,
          "the checkpoint was not written after the first landed");
  stats = fixture.cache.snapshot().stateCache;
  require(stats.offloads == 2 && stats.bytes == 0 && stats.checkpointEntries == 1 &&
              control->slots == 2,
          "the checkpoint did not land beside the first write");
}

// A refusal ends the scan: the tier is full for every leaf alike, so one attempt costs one
// refusal, not one per cached block.
void testFullTierStopsTheScan() {
  test::TestKvTier tier;
  Prefixes p(&tier, false, test::ampleDiskBudget());
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  control->capacity = 4;
  for (uint64_t block : p.blocks) {
    p.cache.publishCompositeState(block, std::make_shared<TieredState>(control), false);
    require(test::stateStep(p.cache).gave() && p.cache.pollTransfers(),
            "state was not demoted");
  }
  // One transfer at a time: the first leaf takes it and the request waits for
  // that page rather than evicting more.
  tier.transferLimit = 1;
  p.cache.beginRequest(9);
  require(admitTokens(p.cache, 9, 32).ledger == FreeOutcome::Pending &&
              tier.demotions == 1 && p.cache.snapshot().pool.pagesPrefix == 4,
          "the first leaf was not written, or a leaf was dropped");
  // A larger shortfall meets a tier that the transfer in flight fills. Every
  // leaf would answer the same, so the scan asks once and waits.
  require(admitTokens(p.cache, 9, 64).ledger == FreeOutcome::Pending &&
              p.cache.snapshot().kvTier.demotionsRefused == 1 &&
              p.cache.snapshot().pool.pagesPrefix == 4,
          "a full tier was asked once per leaf, or a leaf was dropped");
  tier.complete();
  require(p.cache.pollTransfers() && admitTokens(p.cache, 9, 32).granted(),
          "the page did not return");
  p.cache.endRequest(9);
}

// Restores in flight return no page: a shortfall they hold every page of is denied, and the
// restored leaf frees its page once its request ends.
void testRestoresInFlightReturnNothingToAShortfall() {
  test::TestKvTier tier;
  CacheFixture fixture(&tier);
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  fixture.cache.publishCompositeState(fixture.blocks[3], std::make_shared<TieredState>(control), false);
  require(reclaimStateBytes(fixture.cache) == 100 &&
              fixture.cache.pollTransfers() &&
              test::evictStep(fixture.cache).gave(),
          "leaf was not written");
  tier.complete();
  require(fixture.cache.pollTransfers() && fixture.pool.freePageCount() == 1, "leaf did not land");
  auto lookup = fixture.lookup(129);
  fixture.cache.beginRequest(2);
  require(admitRestore(fixture.cache, 2, lookup).granted() && fixture.pool.freePageCount() == 0,
          "restore did not take the free page");
  fixture.cache.beginRequest(3);
  require(admitTokens(fixture.cache, 3, 32).ledger == FreeOutcome::Short,
          "a shortfall during a restore waited for what the restore returns");
  tier.complete();
  require(fixture.cache.pollTransfers() &&
              admitTokens(fixture.cache, 3, 32).ledger == FreeOutcome::Short,
          "pages held by an active request were not exhausted");
  lookup = {};
  fixture.cache.endRequest(2);
  require(admitTokens(fixture.cache, 3, 32).granted() && tier.demotions == 1,
          "the restored leaf did not give up its page for nothing");
  fixture.cache.endRequest(3);
}

// Pages already on their way back make a request wait instead of the cache demoting more than it
// needs.
void testPendingPagesGateAllocation() {
  test::TestKvTier tier;
  CacheFixture fixture(&tier, false, test::ampleDiskBudget());
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  fixture.cache.publishCompositeState(fixture.blocks[3], std::make_shared<TieredState>(control), false);
  fixture.cache.beginRequest(2);
  require(admitTokens(fixture.cache, 2, 32).ledger == FreeOutcome::Pending &&
              tier.demotions == 1 && fixture.cache.snapshot().pool.pagesPrefix == 4 &&
              fixture.cache.snapshot().kvTier.pendingPages == 1,
          "allocation evicted past the page on its way back");
  require(admitTokens(fixture.cache, 2, 32).ledger == FreeOutcome::Pending &&
              tier.demotions == 1,
          "a retry before the copy landed demoted more");
  tier.complete();
  require(fixture.cache.pollTransfers() && admitTokens(fixture.cache, 2, 32).granted() &&
              fixture.cache.pageTable(2).pages.size() == 1 &&
              fixture.cache.snapshot().pool.pagesPrefix == 3,
          "pages did not return to the waiting request");
  fixture.cache.endRequest(2);
}

// A failed demotion leaves the block in RAM without a copy; a failed restore removes the block and
// its state once its requests let go.
void testTransferFailures() {
  {
    test::TestKvTier tier;
    CacheFixture fixture(&tier);
    auto control = std::make_shared<TransferControl>();
    control->ready = true;
    fixture.cache.publishCompositeState(fixture.blocks[3], std::make_shared<TieredState>(control), false);
    require(reclaimStateBytes(fixture.cache) == 100 &&
                fixture.cache.pollTransfers() &&
                test::evictStep(fixture.cache).gave() &&
                tier.demotions == 1,
            "no demotion");
    tier.complete(false);
    require(fixture.cache.pollTransfers(), "failed write was not consumed");
    const auto stats = fixture.cache.snapshot();
    require(stats.kvTier.demotionFailures == 1 && stats.kvTier.pendingPages == 0 &&
                stats.pool.pagesPrefix == 4 && stats.kvTier.diskBlocks == 0 && tier.slots == 0 &&
                stats.stateCache.diskBytes == 100,
            "failed write lost the page, kept the slot, or touched the state");
  }
  {
    test::TestKvTier tier;
    CacheFixture fixture(&tier);
    auto control = std::make_shared<TransferControl>();
    control->ready = true;
    fixture.cache.publishCompositeState(fixture.blocks[3], std::make_shared<TieredState>(control), false);
    require(reclaimStateBytes(fixture.cache) == 100 &&
                fixture.cache.pollTransfers() &&
                test::evictStep(fixture.cache).gave() &&
                tier.demotions == 1,
            "no demotion");
    tier.complete();
    require(fixture.cache.pollTransfers() && fixture.pool.freePageCount() == 1, "no disk block");
    auto lookup = fixture.lookup(129);
    fixture.cache.beginRequest(2);
    require(admitRestore(fixture.cache, 2, lookup).granted(), "restore was denied");
    tier.complete(false);
    require(fixture.cache.pollTransfers() &&
                fixture.cache.kvRestoreStatus(2) == KvRestoreStatus::Failed &&
                fixture.cache.snapshot().kvTier.restoreFailures == 1,
            "failed read was not reported to the request");
    lookup = {};
    fixture.cache.endRequest(2);
    const auto stats = fixture.cache.snapshot();
    require(fixture.lookup(129).kvBoundary == 96 && fixture.pool.freePageCount() == 1 &&
                stats.pool.pagesPrefix == 3 && stats.kvTier.diskBlocks == 0 &&
                stats.stateCache.entries == 0 && tier.slots == 0,
            "poisoned block or its state survived its last user");
  }
}

// Nothing below a block whose read failed matches any more; restored and disk blocks below it leave
// once the request lets go.
void testFailedRestoreDropsTheBlocksBelow() {
  test::TestKvStorage storage{9, 100, 1};
  storage.budgetPages = 8;
  KvPool pool{storage, 8};
  test::TestKvTier tier;
  engine::Cache cache{pool, &tier, nullptr};
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  // Two prompts share three blocks and part at the fourth, which holds a
  // state in each.
  std::vector<uint32_t> prompt(129);
  for (uint32_t i = 0; i < prompt.size(); ++i)
    prompt[i] = 1000 + i;
  std::vector<uint32_t> sibling = prompt;
  for (uint32_t i = 96; i < sibling.size(); ++i)
    sibling[i] = 2000 + i;
  for (uint64_t request : {1, 2}) {
    cache.beginRequest(request);
    require(admitTokens(cache, request, 128).granted(), "prefix KV failed");
    const uint64_t last =
        test::publishBlocks(cache, request, request == 1 ? prompt : sibling, 128);
    cache.endRequest(request);
    cache.publishCompositeState(last, std::make_shared<TieredState>(control), false);
    require(test::stateStep(cache).gave() && cache.pollTransfers(),
            "state was not demoted");
  }
  // Both fourth blocks go to disk, then the third block they share.
  demoteLeaves(cache, tier, 3);
  // The shared block's read fails and the fault closes the tier; the read
  // queued behind it still lands.
  tier.transferLimit = 1;
  auto lookup = cache.lookup(prompt, {});
  cache.beginRequest(3);
  require(lookup.state && admitRestore(cache, 3, lookup).granted() && tier.restores == 1,
          "restore was denied");
  tier.complete(false);
  static_cast<void>(cache.pollTransfers());
  tier.writableFile = false;
  tier.complete();
  require(cache.pollTransfers() && tier.restores == 2 &&
              cache.kvRestoreStatus(3) == KvRestoreStatus::Failed,
          "the failed read was not reported");
  lookup = {};
  cache.endRequest(3);
  const auto stats = cache.snapshot();
  require(stats.pool.pagesPrefix == 2 && stats.kvTier.diskBlocks == 0 &&
              stats.stateCache.entries == 0 && tier.slots == 0 && control->slots == 0,
          "the blocks below a failed read or their states outlived the request");
  require(cache.lookup(prompt, {}).kvBoundary == 64, "the surviving prefix did not match");
  cache.beginRequest(4);
  require(admitTokens(cache, 4, 256).granted(),
          "the prefix above a failed read stayed pinned in RAM");
  cache.endRequest(4);
}

// A busy tier gives up no disk copy for a demotion that cannot start yet.
void testBusyTierPreservesDiskVictim() {
  for (const bool restored : {false, true}) {
    test::TestKvStorage storage{4, 100, 1};
    KvPool pool{storage, 4};
    test::TestKvTier tier;
    tier.capacity = 2;
    tier.transferLimit = 1;
    engine::Cache cache{pool, &tier, nullptr};
    auto control = std::make_shared<TransferControl>();
    control->ready = true;
    control->capacity = 4;
    std::array<std::vector<uint32_t>, 4> prompts;
    for (uint32_t i = 0; i < prompts.size(); ++i) {
      prompts[i].assign(KvCache::pageTokens, 1000 + i);
      cache.beginRequest(i + 1);
      require(admitTokens(cache, i + 1, KvCache::pageTokens).granted(), "prefix KV failed");
      auto block = test::publishBlocks(cache, i + 1, prompts[i], KvCache::pageTokens);
      cache.endRequest(i + 1);
      cache.publishCompositeState(block, std::make_shared<TieredState>(control), false);
      require(test::stateStep(cache).gave() && cache.pollTransfers(),
              "state was not demoted");
      prompts[i].push_back(9999);
    }
    require(test::evictStep(cache).gave(), "first demotion failed");
    tier.complete();
    require(cache.pollTransfers(), "first demotion did not finish");
    if (restored) {
      auto lookup = cache.lookup(prompts[0], {});
      cache.beginRequest(9);
      require(admitRestore(cache, 9, lookup).granted(), "disk prefix did not restore");
      tier.complete();
      require(cache.pollTransfers(), "restore did not finish");
      lookup = {};
      cache.endRequest(9);
      // The restored prefix keeps its disk copy: its page goes first, at
      // once, writing nothing.
      require(test::evictStep(cache).gave() && tier.demotions == 1,
              "the restored prefix did not give its page before a write");
    }
    require(test::evictStep(cache).gave() && tier.slots == 2,
            "second demotion did not fill quota");
    // While the tier is busy, a leaf that needs a write stays.
    require(!test::evictStep(cache).gave(), "busy tier did not wait");
    require(tier.slots == 2 && cache.snapshot().kvTier.diskBlocks == 2 &&
                cache.lookup(prompts[0], {}).kvBoundary == KvCache::pageTokens,
            "busy tier discarded a disk prefix without starting a write");
    tier.complete();
    require(cache.pollTransfers() && test::evictStep(cache).gave() &&
                tier.demotions == 3,
            "disk replacement did not resume once the tier had room");
    tier.complete();
    require(cache.pollTransfers(), "resumed demotion did not finish");
  }
}

// A lookup touches the resident boundary of a chain with a disk suffix, so the reclaim for its
// restore takes an older leaf.
void testLookupKeepsADiskChainsResidentBoundaryWarm() {
  test::TestKvStorage storage{4, 100, 1};
  KvPool pool{storage, 4};
  test::TestKvTier tier;
  engine::Cache cache{pool, &tier, nullptr};
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  std::vector<uint32_t> chain(65);
  for (uint32_t i = 0; i < chain.size(); ++i)
    chain[i] = 1000 + i;
  cache.beginRequest(1);
  require(admitTokens(cache, 1, 64).granted(), "chain KV admission failed");
  const uint64_t leaf = test::publishBlocks(cache, 1, chain, 64);
  cache.endRequest(1);
  cache.publishCompositeState(leaf, std::make_shared<TieredState>(control), false);
  require(test::evictStep(cache).gave() && cache.pollTransfers(),
          "the chain's state was not demoted");
  demoteLeaves(cache, tier, 1);
  // The chain is its resident root and its leaf on disk. A newer chain
  // follows.
  const std::vector<uint32_t> newer(33, 7);
  cache.beginRequest(2);
  require(admitTokens(cache, 2, 32).granted(), "newer KV admission failed");
  cache.publishCommittedBlocks(2, newer, 32, {});
  cache.endRequest(2);
  require(pool.freePageCount() == 2 && tier.demotions == 1,
          "fixture geometry changed");

  {
    const auto lookup = cache.lookup(chain, {});
    require(lookup.resumeBoundary() == 64, "the disk chain did not match");
    require(test::evictStep(cache).gave() &&
                pool.freePageCount() == 3 && tier.demotions == 1,
            "the reclaim took the chain's resident boundary");
  }
  require(cache.lookup(newer, {}).kvBoundary == 0 &&
              cache.lookup(chain, {}).resumeBoundary() == 64 &&
              cache.snapshot().kvTier.diskBlocks == 1,
          "the reclaim did not take the older leaf alone");
}

// The reclaim that makes room for a restore never takes the resident block the restore extends.
void testRestoreKeepsTheBlockItExtends() {
  test::TestKvTier tier;
  CacheFixture fixture(&tier, false, test::ampleDiskBudget());
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  fixture.cache.publishCompositeState(fixture.blocks[3], std::make_shared<TieredState>(control), false);
  require(test::evictStep(fixture.cache).gave() &&
              fixture.cache.pollTransfers(),
          "state was not demoted");
  demoteLeaves(fixture.cache, tier, 2);
  require(fixture.pool.freePageCount() == 2, "the last two blocks did not go to disk");
  {
    auto lookup = fixture.lookup(129);
    fixture.cache.beginRequest(2);
    require(admitRestore(fixture.cache, 2, lookup).granted(), "first restore denied");
    tier.complete();
    require(fixture.cache.pollTransfers() &&
                fixture.cache.kvRestoreStatus(2) == KvRestoreStatus::None,
            "first restore did not land");
    lookup = {};
    fixture.cache.endRequest(2);
  }
  // The last block gives up its page again; the one before it keeps a disk
  // copy and has only a disk child.
  require(test::evictStep(fixture.cache).gave() &&
              fixture.pool.freePageCount() == 1,
          "the restored leaf did not drop its page");
  fixture.cache.beginRequest(3);
  require(admitTokens(fixture.cache, 3, 32).granted() && fixture.pool.freePageCount() == 0,
          "another request did not take the free page");
  auto lookup = fixture.lookup(129);
  fixture.cache.beginRequest(4);
  // Making room demotes a leaf: the restore waits for its copy and holds no
  // page meanwhile.
  const Admitted waiting = admitRestore(fixture.cache, 4, lookup);
  require(waiting.ledger == FreeOutcome::Pending &&
              fixture.cache.pageTable(4).pages.empty(),
          "a restore without a page did not wait for the room being made");
  tier.complete();
  require(fixture.cache.pollTransfers(), "the demotion making room did not land");
  fixture.cache.endRequest(3);
  require(admitRestore(fixture.cache, 4, lookup).granted(), "the retried restore was denied");
  const auto table = fixture.cache.pageTable(4);
  require(table.pages.size() == 4 &&
              std::none_of(table.pages.begin(), table.pages.end(),
                           [](uint32_t page) { return page == KvCache::noPage; }),
          "the restored chain lost a page");
  // Its copies land with the demotion queued before them.
  while (tier.inFlight()) {
    tier.complete();
    require(fixture.cache.pollTransfers(), "a transfer did not land");
  }
  require(fixture.cache.kvRestoreStatus(4) == KvRestoreStatus::None,
          "the retried restore did not land");
  lookup = {};
  fixture.cache.endRequest(4);
}

// A state published in RAM while its block's demotion is in flight keeps the
// block's page when the write lands: a state in RAM sits on resident KV.
void testDemotionKeepsThePageUnderANewState() {
  test::TestKvTier tier;
  CacheFixture fixture(&tier);
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  fixture.cache.publishCompositeState(fixture.blocks[3], std::make_shared<TieredState>(control), false);
  require(test::evictStep(fixture.cache).gave() &&
              fixture.cache.pollTransfers(),
          "state was not demoted");
  require(test::evictStep(fixture.cache).gave() && tier.demotions == 1,
          "the leaf's demotion did not start");
  fixture.publish(3);
  require(fixture.cache.snapshot().stateCache.bytes == 100, "the new state is not in RAM");
  tier.complete();
  require(fixture.cache.pollTransfers() && fixture.pool.freePageCount() == 0,
          "the landed demotion dropped the page under a state in RAM");
  auto lookup = fixture.lookup(129);
  require(lookup.kvBoundary == 128 && lookup.state && lookup.state->state()->residentBytes() == 100,
          "the prefix under the new state is not resident");
}

// A state in RAM sits on resident KV, which the counts of what a reclaim frees take for granted
// (KvCache::pageReach): the cache's invariants reject a RAM copy on a block whose page has gone
// to the SSD.
void testAStateInRamSitsOnAPage() {
  test::TestKvTier tier;
  CacheFixture fixture(&tier);
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  fixture.cache.publishCompositeState(fixture.blocks[3], std::make_shared<TieredState>(control), false);
  require(test::evictStep(fixture.cache).gave() && fixture.cache.pollTransfers(), "state was not demoted");
  require(test::evictStep(fixture.cache).gave() && tier.demotions == 1, "the leaf's demotion did not start");
  tier.complete();
  require(fixture.cache.pollTransfers() && !fixture.cache.residentChainPages({&fixture.blocks[3], 1}),
          "the leaf did not leave for the SSD");
  fixture.cache.checkInvariants();
  fixture.publish(3);
  rejects([&] { fixture.cache.checkInvariants(); }, "a state in RAM sits on a block with a page",
          "a state in RAM on a block without a page passed the cache's invariants");
}

// A state published in RAM on a block another request was restoring keeps its page when that
// restorer is cancelled.
void testCancelledRestoreKeepsThePageUnderANewState() {
  test::TestKvStorage storage{8, 100, 1};
  KvPool pool{storage, 8};
  test::TestKvTier tier;
  engine::Cache cache{pool, &tier, nullptr};
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  std::vector<uint32_t> prompt(129);
  for (uint32_t i = 0; i < prompt.size(); ++i)
    prompt[i] = 1000 + i;
  cache.beginRequest(1);
  require(admitTokens(cache, 1, 128).granted(), "prefix KV failed");
  const uint64_t last = test::publishBlocks(cache, 1, prompt, 128);
  const uint64_t third = cache.blockAt(1, 96);
  cache.endRequest(1);
  cache.publishCompositeState(last, std::make_shared<TieredState>(control), false);
  require(test::stateStep(cache).gave() && cache.pollTransfers(),
          "state was not demoted");
  demoteLeaves(cache, tier, 3);
  // The restore reads the second block; the last two wait for their turn.
  tier.transferLimit = 1;
  auto lookup = cache.lookup(prompt, {});
  cache.beginRequest(2);
  require(admitRestore(cache, 2, lookup).granted() && tier.restores == 1,
          "restore was denied");
  cache.beginRequest(3);
  require(admitTokens(cache, 3, 97).granted() &&
              test::publishBlocks(cache, 3, prompt, 96) == third,
          "the prefill did not reach the block being restored");
  cache.publishCompositeState(third, std::make_shared<TieredState>(control), false);
  cache.endRequest(3);
  lookup = {};
  cache.endRequest(2);
  for (int i = 0; i < 2; ++i) {
    tier.complete();
    static_cast<void>(cache.pollTransfers());
  }
  require(tier.restores == 2 && tier.inFlight() == 0 && cache.snapshot().pool.pagesPrefix == 3,
          "the cancelled restore dropped the page under a state in RAM");
  // Room for its write: the state at the tip, used later than it and
  // deeper on its chain, is worth more than it and does not give way.
  control->capacity = control->slots + 1;
  require(reclaimStateBytes(cache) == 100 &&
              cache.pollTransfers(),
          "the state in RAM was not written");
  lookup = cache.lookup(std::span<const uint32_t>(prompt).first(97), {});
  require(lookup.kvBoundary == 96 && lookup.state && lookup.state->kvBlock() == third &&
              !lookup.state->state()->residentBytes(),
          "the written state lost its block");
}

void testLargeSharedDiskRestore() {
  constexpr uint32_t pages = 4096;
  constexpr uint32_t tokens = pages * KvCache::pageTokens;
  test::TestKvStorage storage{pages, 100, 1};
  KvPool pool{storage, pages};
  test::TestKvTier tier;
  tier.capacity = pages;
  tier.transferLimit = 96;
  engine::Cache cache{pool, &tier, nullptr};
  std::vector<uint32_t> prompt(tokens, 17);
  cache.beginRequest(1);
  require(admitTokens(cache, 1, tokens).granted(), "large prefix admission failed");
  const auto boundary = test::publishBlocks(cache, 1, prompt, tokens);
  cache.endRequest(1);
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  cache.publishCompositeState(boundary, std::make_shared<TieredState>(control), false);
  require(test::stateStep(cache).gave() && cache.pollTransfers(),
          "large state demotion failed");
  demoteLeaves(cache, tier, pages);
  require(pool.freePageCount() == pages && tier.demotions == pages,
          "large prefix was not fully on disk");
  prompt.push_back(18);
  auto lookup = cache.lookup(prompt, {});
  require(lookup.resumeBoundary() == tokens,
          "large disk prefix lookup lost its endpoint");
  for (uint64_t id = 2; id <= 5; ++id) {
    cache.beginRequest(id);
    require(admitRestore(cache, id, lookup).granted(), "large shared restore denied");
  }
  require(tier.restores == tier.transferLimit,
          "shared restore exceeded the transfer window");
  lookup = {};
  for (uint64_t id = 2; id < 5; ++id) cache.endRequest(id);
  for (uint32_t i = 0; i < pages && cache.kvRestoreStatus(5) == KvRestoreStatus::Pending; ++i) {
    tier.complete();
    static_cast<void>(cache.pollTransfers());
  }
  require(cache.kvRestoreStatus(5) == KvRestoreStatus::None &&
              tier.restores == pages && tier.inFlight() == 0,
          "large shared restore stalled or reread pages after peer cancellation");
  cache.endRequest(5);
  const auto stats = cache.snapshot();
  require(stats.activeRequests == 0 && stats.stateCache.pinned == 0 &&
              stats.kvTier.pendingPages == 0,
          "large shared restore retained a request, state pin, or transfer");
}

// Restores start root first and stop at the first refusal; each landed transfer starts the next
// block.
void testRefusedRestoresStopAtTheFirstRefusal() {
  constexpr uint32_t pages = 10;
  constexpr uint32_t tokens = pages * KvCache::pageTokens;
  test::TestKvStorage storage{pages, 100, 1};
  KvPool pool{storage, pages};
  test::TestKvTier tier;
  tier.capacity = pages;
  tier.transferLimit = 2;
  engine::Cache cache{pool, &tier, nullptr};
  std::vector<uint32_t> prompt(tokens, 19);
  cache.beginRequest(1);
  require(admitTokens(cache, 1, tokens).granted(), "the disk chain's admission failed");
  const auto boundary = test::publishBlocks(cache, 1, prompt, tokens);
  cache.endRequest(1);
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  cache.publishCompositeState(boundary, std::make_shared<TieredState>(control), false);
  require(test::stateStep(cache).gave() && cache.pollTransfers(),
          "the chain's state demotion failed");
  demoteLeaves(cache, tier, pages);
  prompt.push_back(20);
  auto lookup = cache.lookup(prompt, {});
  cache.beginRequest(2);
  require(admitRestore(cache, 2, lookup).granted() && tier.restoreCalls == 2,
          "the restore asked the tier for more than it takes");
  for (int poll = 0; poll < 3; ++poll)
    static_cast<void>(cache.pollTransfers());
  require(tier.restoreCalls == 2, "polls asked a full tier for every waiting block");
  tier.transfers[tier.transfers.size() - 2]->ready = true;
  static_cast<void>(cache.pollTransfers());
  const std::span<const uint32_t> table = cache.pageTable(2).pages;
  const std::vector<uint32_t> chain(table.begin(), table.end());
  require(tier.restoreCalls == 3 &&
              std::ranges::equal(tier.restoredPages, std::span(chain).first(3)),
          "a landed restore did not start exactly the next block");
  for (uint32_t i = 0; i < pages && cache.kvRestoreStatus(2) == KvRestoreStatus::Pending; ++i) {
    tier.complete();
    static_cast<void>(cache.pollTransfers());
  }
  require(cache.kvRestoreStatus(2) == KvRestoreStatus::None &&
              std::ranges::equal(tier.restoredPages, chain),
          "the chain was not restored root first");
  lookup = {};
  cache.endRequest(2);
}

// Three prompts of three blocks on four-page extents: the first on pages 0
// to 2, the second on pages 3 to 5 and the third on pages 6 to 8, so the
// second and third lie across two extents each. Every page holds a value of
// its own. The first prompt's blocks are plain leaves; the others end in a
// state.
struct ExtentFixture {
  test::TestKvStorage storage;
  KvPool pool{storage, storage.pageCount()};
  engine::Cache cache;
  std::array<std::vector<uint32_t>, 3> prompts;
  // Each prompt's last block.
  std::array<uint64_t, 3> lastBlocks{};

  explicit ExtentFixture(uint32_t pages = 16, KvTier *tier = nullptr)
      : storage(pages, 100, 4), cache(pool, tier, nullptr) {
    for (uint32_t prompt = 0; prompt < 3; ++prompt) {
      for (uint32_t token = 0; token <= 3 * KvCache::pageTokens; ++token)
        prompts[prompt].push_back(1000 * (prompt + 1) + token);
      const uint64_t request = prompt + 1;
      cache.beginRequest(request);
      require(admitTokens(cache, request, 96).granted(),
              "extent fixture KV pages were not acquired");
      const PageTableState table = cache.pageTable(request);
      for (uint32_t block = 0; block < 3; ++block) {
        require(table.pages[block] == 3 * prompt + block,
                "extent fixture pages are not laid out in order");
        storage.content[table.pages[block]] = content(prompt, block);
      }
      lastBlocks[prompt] = test::publishBlocks(cache, request, prompts[prompt], 96);
      if (prompt)
        cache.publishCompositeState(lastBlocks[prompt], std::make_shared<TestState>(100), false);
      cache.endRequest(request);
    }
  }

  static uint64_t content(uint32_t prompt, uint32_t block) {
    return 10 * (prompt + 1) + block;
  }

  // Evicts the first prompt's three leaves, the oldest in the cache.
  void evictFirstPrompt() {
    for (uint32_t leaf = 0; leaf < 3; ++leaf) {
      require(test::evictStep(cache).gave(),
              "the first prompt's leaf was not evicted");
    }
    require(cache.snapshot().pool.pagesPrefix == 6,
            "eviction did not take exactly the first prompt");
  }
};

// A reclaim that releases extents releases an empty extent, then compacts scattered free pages,
// before it evicts anything.
void testCompactionReturnsFreePagesBeforeEvicting() {
  ExtentFixture fixture;
  engine::Cache &cache = fixture.cache;
  auto lookup = cache.lookup(fixture.prompts[1], {});
  cache.beginRequest(4);
  require(lookup.state && admitRestore(cache, 4, lookup).granted(),
          "the second prompt was not restored");
  lookup = {};
  // A command read the list as it was restored.
  const uint64_t revision = cache.cutPageTable(4).revision;
  // Extent 0 keeps the second prompt's first page, extent 1 is full, extent
  // 2 keeps the third prompt's last page, extent 3 is empty.
  fixture.evictFirstPrompt();

  FreeResult step = test::releaseStep(cache);
  require(step.gave() && step.nowBytes == 400 &&
              fixture.storage.copies.empty(),
          "the empty extent was not released as it is");
  step = test::releaseStep(cache);
  require(step.gave() && step.nowBytes == 400 &&
              fixture.storage.copies.size() == 1 &&
              fixture.storage.copies[0].from == 3 && fixture.storage.copies[0].to == 9 &&
              cache.snapshot().pool.pagesPrefix == 6 &&
              cache.snapshot().stateCache.entries == 2 &&
              cache.snapshot().pool.pagesAllocated == 8 &&
              cache.snapshot().pool.extentCompactions == 1,
          "scattered free pages were not returned before an eviction");
  const PageTableState table = cache.pageTable(4);
  require(table.revision == revision + 1 && table.firstChanged == 0 &&
              table.pages[0] == 9 && table.pages[1] == 4 && table.pages[2] == 5 &&
              fixture.storage.content[9] == ExtentFixture::content(1, 0),
          "the request did not follow its moved page at a new table revision");
  cache.endRequest(4);
  lookup = cache.lookup(fixture.prompts[1], {});
  cache.beginRequest(5);
  require(lookup.state && admitRestore(cache, 5, lookup).granted() &&
              cache.pageTable(5).pages[0] == 9,
          "the cached block did not follow its moved page");
  lookup = {};

  // The free pages left cover no extent: the next step evicts.
  step = test::releaseStep(cache);
  require(step.gave() && step.stateBuffers && step.nowBytes == 0 &&
              cache.snapshot().stateCache.entries == 1 &&
              fixture.storage.copies.size() == 1,
          "a step with nothing to gather did not evict");
  cache.endRequest(5);
}

// The extent a step empties stays as the runway a pass keeps when it is the
// only empty one; the step made progress and returned nothing.
void testCompactionLeavesTheRunway() {
  ExtentFixture fixture(12);
  engine::Cache &cache = fixture.cache;
  fixture.evictFirstPrompt();
  // A step of the host's pass, which keeps the runway.
  const FreeResult step = test::takeStep(cache, {.cls = ClaimClass::Host}, {.bytes = 1});
  const KvPoolSnapshot pool = cache.snapshot().pool;
  require(step.gave() && step.nowBytes == 0 &&
              fixture.storage.copies.size() == 1 && pool.pagesAllocated == 12 &&
              pool.reclaimableBytes == 400,
          "the emptied extent did not stay as the runway");
  // A pass with a target keeps one empty extent and returns the others.
  ExtentFixture spare;
  spare.evictFirstPrompt();
  uint64_t released = spare.cache.releaseEmptyExtents(true);
  while (released < 400) {
    const FreeResult next = test::takeStep(spare.cache, {.cls = ClaimClass::Host}, {.bytes = 1});
    require(next.gave(), "the pass made no progress");
    released += next.nowBytes;
  }
  require(released == 400 &&
              spare.storage.copies.size() == 1 &&
              spare.cache.snapshot().pool.pagesAllocated == 12 &&
              spare.cache.snapshot().pool.reclaimableBytes == 400 &&
              spare.cache.snapshot().pool.pagesPrefix == 6,
          "a pass did not keep one runway and return the extent it emptied");
}

// Compaction re-points only the blocks on moved pages, and a block moved twice is found where it
// went last.
void testCompactionFollowsOnlyTheMovedBlocks() {
  test::TestKvTier tier;
  ExtentFixture fixture(16, &tier);
  engine::Cache &cache = fixture.cache;
  KvPool &pool = fixture.pool;
  test::TestKvStorage &storage = fixture.storage;
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  const StateWriter write = [&](std::function<void()>) { return writeState(control); };
  require(cache.publishStateToDisk(fixture.lastBlocks[0], write, false) && cache.pollTransfers(),
          "the first prompt's state was not written");
  {
    // Unfinished requests use the other prompts' states, which go only after
    // the first prompt's leaves.
    const StateUse second = cache.useState(fixture.lastBlocks[1]);
    const StateUse third = cache.useState(fixture.lastBlocks[2]);
    // Extent 0 keeps the first prompt's first block and the second prompt's
    // first block; extent 2 keeps the third prompt's last block alone.
    demoteLeaves(cache, tier, 2);
    require(test::releaseStep(cache).nowBytes == 400 &&
                test::releaseStep(cache).gave() &&
                storage.copies.size() == 1 && storage.copies[0].from == 8 &&
                storage.copies[0].to == 1,
            "the third prompt's leaf did not move into extent 0");
    // The first prompt's first block goes to disk and the second prompt's
    // state and two upper blocks go, so extents 0 and 1 hold two pages each.
    demoteLeaves(cache, tier, 1);
    for (uint32_t victim = 0; victim < 3; ++victim)
      require(test::evictStep(cache).gave(),
              "the second prompt was not evicted");
    require(test::releaseStep(cache).gave() &&
                storage.copies.size() == 3 && storage.copies[1].from == 1 &&
                storage.copies[1].to == 4 && storage.copies[2].from == 3 &&
                storage.copies[2].to == 5 && cache.snapshot().pool.extentCompactions == 2,
            "extent 0 was not emptied into extent 1");
  }

  auto lookup = cache.lookup(fixture.prompts[2], {});
  cache.beginRequest(4);
  require(lookup.state && admitRestore(cache, 4, lookup).granted(),
          "the third prompt was not restored");
  const PageTableState table = cache.pageTable(4);
  require(table.pages[0] == 6 && table.pages[1] == 7 && table.pages[2] == 4,
          "the third prompt's leaf is not where it moved last");
  for (uint32_t block = 0; block < 3; ++block) {
    require(storage.content[table.pages[block]] == ExtentFixture::content(2, block),
            "a block's page does not hold its content");
  }
  lookup = {};
  cache.endRequest(4);
  // The demoted blocks still have no page: a lookup reads all three from
  // disk.
  lookup = cache.lookup(fixture.prompts[0], {});
  cache.beginRequest(5);
  require(lookup.state && admitRestore(cache, 5, lookup).granted(),
          "the first prompt was not restored");
  for (uint32_t i = 0; i < 3 && cache.kvRestoreStatus(5) == KvRestoreStatus::Pending; ++i) {
    tier.complete();
    static_cast<void>(cache.pollTransfers());
  }
  require(cache.kvRestoreStatus(5) == KvRestoreStatus::None && tier.restores == 3,
          "a demoted block was given a page");
  lookup = {};
  cache.endRequest(5);

  // The oldest leaves go: the second prompt's first block, the third
  // prompt's state, then its leaf, which frees the page it moved to last.
  uint32_t freePages = pool.freePageCount();
  require(test::evictStep(cache).gave() &&
              pool.freePageCount() == freePages + 1 &&
              test::evictStep(cache).gave(),
          "the second prompt's moved block did not free its page");
  freePages = pool.freePageCount();
  require(test::evictStep(cache).gave() &&
              pool.freePageCount() == freePages + 1,
          "the twice-moved leaf did not free the page it moved to last");
}

// A page a restore reads into stays where it is: the extent that holds it is
// passed over although it has the fewest pages, and the next one moves.
void testCompactionLeavesAPageBeingRestored() {
  test::TestKvStorage storage{16, 100, 4};
  KvPool pool{storage, 16};
  test::TestKvTier tier;
  engine::Cache cache{pool, &tier, nullptr};
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  const auto prompt = [](uint32_t first, uint32_t blocks) {
    std::vector<uint32_t> tokens(blocks * KvCache::pageTokens + 1);
    for (uint32_t i = 0; i < tokens.size(); ++i)
      tokens[i] = first + i;
    return tokens;
  };
  // One block whose state and page both go to disk.
  const std::vector<uint32_t> onDisk = prompt(1000, 1);
  cache.beginRequest(1);
  require(admitTokens(cache, 1, 32).granted(), "disk prompt KV failed");
  uint64_t last = test::publishBlocks(cache, 1, onDisk, 32);
  cache.endRequest(1);
  cache.publishCompositeState(last, std::make_shared<TieredState>(control), false);
  require(test::stateStep(cache).gave() && cache.pollTransfers(),
          "state was not demoted");
  demoteLeaves(cache, tier, 1);
  // Three plain blocks on pages 0 to 2.
  const std::vector<uint32_t> plain = prompt(2000, 3);
  cache.beginRequest(2);
  require(admitTokens(cache, 2, 96).granted(), "plain prompt KV failed");
  cache.publishCommittedBlocks(2, plain, 96, {});
  cache.endRequest(2);
  // The restore takes extent 0's last page and stays in flight.
  auto lookup = cache.lookup(onDisk, {});
  cache.beginRequest(3);
  require(lookup.state && admitRestore(cache, 3, lookup).granted() &&
              cache.pageTable(3).pages[0] == 3 && tier.restores == 1 &&
              cache.kvRestoreStatus(3) == KvRestoreStatus::Pending,
          "the restore did not start on extent 0's last page");
  // Three blocks on pages 4 to 6 under a state in RAM.
  const std::vector<uint32_t> kept = prompt(3000, 3);
  cache.beginRequest(4);
  require(admitTokens(cache, 4, 96).granted() && cache.pageTable(4).pages[0] == 4,
          "kept prompt KV failed");
  for (uint32_t block = 0; block < 3; ++block)
    storage.content[4 + block] = 40 + block;
  last = test::publishBlocks(cache, 4, kept, 96);
  cache.publishCompositeState(last, std::make_shared<TestState>(100), false);
  cache.endRequest(4);
  // The plain leaves go: extent 0 keeps only the page being read into.
  for (uint32_t leaf = 0; leaf < 3; ++leaf)
    require(test::evictStep(cache).gave(),
            "plain leaf was not evicted");
  require(test::releaseStep(cache).nowBytes == 400 &&
              test::releaseStep(cache).nowBytes == 400 &&
              storage.copies.empty(),
          "the empty extents were not released first");

  const FreeResult step = test::releaseStep(cache);
  require(step.gave() && step.nowBytes == 400 && storage.copies.size() == 3 &&
              storage.copies[0].from == 4 && storage.copies[0].to == 0 &&
              storage.copies[1].from == 5 && storage.copies[1].to == 1 &&
              storage.copies[2].from == 6 && storage.copies[2].to == 2 &&
              cache.pageTable(3).pages[0] == 3,
          "compaction moved a page a restore reads into");
  tier.complete();
  require(cache.pollTransfers() && cache.kvRestoreStatus(3) == KvRestoreStatus::None,
          "the restore did not land on its page");
  lookup = {};
  cache.endRequest(3);
  lookup = cache.lookup(kept, {});
  cache.beginRequest(5);
  require(lookup.state && admitRestore(cache, 5, lookup).granted(), "kept prompt was lost");
  const PageTableState table = cache.pageTable(5);
  require(table.pages[0] == 0 && table.pages[1] == 1 && table.pages[2] == 2 &&
              storage.content[0] == 40 && storage.content[1] == 41 && storage.content[2] == 42,
          "the kept prompt's blocks did not follow their pages");
  lookup = {};
  cache.endRequest(5);
}

// So does a page being written to disk: its extent is passed over, and the
// pages of the chain above it move next to it.
void testCompactionLeavesAPageBeingDemoted() {
  test::TestKvStorage storage{16, 100, 4};
  KvPool pool{storage, 16};
  test::TestKvTier tier;
  engine::Cache cache{pool, &tier, nullptr};
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  // One plain block on page 0, then four blocks on pages 1 to 4 whose state
  // is on disk.
  std::vector<uint32_t> plain(33);
  std::vector<uint32_t> chained(129);
  for (uint32_t i = 0; i < chained.size(); ++i) {
    if (i < plain.size())
      plain[i] = 1000 + i;
    chained[i] = 2000 + i;
  }
  cache.beginRequest(1);
  require(admitTokens(cache, 1, 32).granted(), "plain block KV failed");
  cache.publishCommittedBlocks(1, plain, 32, {});
  cache.endRequest(1);
  cache.beginRequest(2);
  require(admitTokens(cache, 2, 128).granted() && cache.pageTable(2).pages[3] == 4,
          "chain KV failed");
  for (uint32_t block = 0; block < 4; ++block)
    storage.content[1 + block] = 20 + block;
  const uint64_t last = test::publishBlocks(cache, 2, chained, 128);
  cache.endRequest(2);
  cache.publishCompositeState(last, std::make_shared<TieredState>(control), false);
  require(test::stateStep(cache).gave() && cache.pollTransfers(),
          "state was not demoted");
  // The plain block goes, then the chain's leaf starts to be written.
  require(test::evictStep(cache).gave() &&
              test::evictStep(cache).gave() && tier.demotions == 1 &&
              cache.snapshot().pool.pagesPrefix == 4,
          "the chain's leaf did not start its demotion");
  require(test::releaseStep(cache).nowBytes == 400 &&
              test::releaseStep(cache).nowBytes == 400 &&
              storage.copies.empty(),
          "the empty extents were not released first");

  const FreeResult step = test::releaseStep(cache);
  require(step.gave() && step.nowBytes == 400 && storage.copies.size() == 3 &&
              storage.copies[0].from == 1 && storage.copies[0].to == 5 &&
              storage.copies[1].from == 2 && storage.copies[1].to == 6 &&
              storage.copies[2].from == 3 && storage.copies[2].to == 7,
          "compaction moved a page being written to disk");
  tier.complete();
  require(cache.pollTransfers() && cache.snapshot().pool.pagesFree == 1,
          "the demotion did not land and free its page");
  auto lookup = cache.lookup(chained, {});
  cache.beginRequest(3);
  require(lookup.state && admitRestore(cache, 3, lookup).granted(), "chain was lost");
  const PageTableState table = cache.pageTable(3);
  require(table.pages[0] == 5 && table.pages[1] == 6 && table.pages[2] == 7 &&
              table.pages[3] == 4 && storage.content[5] == 20 && storage.content[6] == 21 &&
              storage.content[7] == 22,
          "the chain's blocks did not follow their pages");
  tier.complete();
  static_cast<void>(cache.pollTransfers());
  lookup = {};
  cache.endRequest(3);
}

// Caches a request's chain of whole pages: its prompt, one token past the
// last page, and its blocks, root first. With running the request stays
// unfinished, so its chain stays active, as a running request's does.
std::pair<std::vector<uint32_t>, std::vector<uint64_t>>
cacheChain(engine::Cache &cache, uint64_t id, uint32_t pages, bool running = false) {
  std::vector<uint32_t> prompt(pages * KvCache::pageTokens + 1);
  for (uint32_t row = 0; row < prompt.size(); ++row)
    prompt[row] = static_cast<uint32_t>(1000 * id + row);
  cache.beginRequest(id);
  require(admitTokens(cache, id, pages * KvCache::pageTokens).granted(),
          "fixture pages were not acquired");
  cache.publishCommittedBlocks(id, prompt, pages * KvCache::pageTokens, {});
  std::vector<uint64_t> blocks;
  for (uint32_t page = 1; page <= pages; ++page)
    blocks.push_back(cache.blockAt(id, page * KvCache::pageTokens));
  if (!running)
    cache.endRequest(id);
  return {std::move(prompt), std::move(blocks)};
}

// A state an unfinished request uses goes after every other state and KV
// leaf, newer or not, and still goes once nothing else is left.
void testStateInUseGoesLast() {
  CacheFixture fixture;
  fixture.publish(0);
  StateUse use = fixture.cache.useState(fixture.blocks[0]);
  fixture.publish(1);
  // The lookup makes the chain's leaf and the other state newer.
  require(fixture.lookup(129).resumeBoundary() == 64 &&
              fixture.cache.snapshot().stateCache.inUse == 1,
          "the state was not marked in use");
  while (fixture.cache.snapshot().pool.pagesPrefix > 1) {
    require(
        test::evictStep(fixture.cache).gave() &&
            fixture.cache.stateResident(fixture.blocks[0]),
        "the state in use left before the other state and KV");
  }
  require(fixture.cache.snapshot().stateCache.entries == 1, "the other state survived");
  const FreeResult last =
      test::evictStep(fixture.cache);
  const auto snapshot = fixture.cache.snapshot().stateCache;
  require(last.gave() && snapshot.entries == 0 && snapshot.inUse == 1 &&
              snapshot.inUseEvictions == 1,
          "the last state in use could not be reclaimed");
  use.reset();
  require(fixture.cache.snapshot().stateCache.inUse == 0, "the mark outlived its handle");
}

// The KV a state in use restores through goes with that state, after ordinary states and KV.
void testKvAStateInUseNeedsGoesLast() {
  test::TestKvStorage storage{7, 100, 1};
  storage.budgetPages = 6;
  KvPool pool{storage, 6};
  test::TestKvTier tier;
  engine::Cache cache(pool, &tier, nullptr);
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  const std::vector<uint64_t> used = cacheChain(cache, 1, 2).second;
  StateUse use = cache.useState(used[1]);
  cache.publishCompositeState(used[1], std::make_shared<TieredState>(control), false);
  require(test::stateStep(cache, ReclaimClass::InUse).gave() && cache.pollTransfers() &&
              !cache.stateResident(used[1]),
          "the state in use was not written");
  const std::vector<uint64_t> ordinary = cacheChain(cache, 2, 2).second;
  cache.publishCompositeState(ordinary[1], std::make_shared<TestState>(100), false);
  require(test::evictStep(cache).gave() &&
              !cache.stateResident(ordinary[1]) && tier.demotions == 0,
          "the KV a state in use needs went before an ordinary state");
}

// State-use marks count per block: a mark taken before the publication applies to it, shared
// marks each hold one, and a state published again at a used block is in use again.
void testStateUsesAreCountedPerBlock() {
  CacheFixture fixture(nullptr, true);
  const auto inUse = [&] { return fixture.cache.snapshot().stateCache.inUse; };
  // Whether a state claim of the given reach takes the cache's one state.
  const auto takes = [&](ReclaimClass reach) {
    const ClaimSpec claim{.cls = ClaimClass::InService, .reach = reach};
    return test::takeFirst(fixture.cache, claim, {.stateBuffers = 1}).outcome == FreeOutcome::Met;
  };
  StateUse early = fixture.cache.useState(fixture.blocks[0]);
  fixture.publish(0);
  StateUse shared = fixture.cache.useState(fixture.blocks[0]);
  early.reset();
  require(inUse() == 1 && !takes(ReclaimClass::Ordinary) && fixture.cache.stateResident(fixture.blocks[0]),
          "a mark taken before the publication, or a shared one, was lost");
  require(takes(ReclaimClass::InUse) && !fixture.cache.stateResident(fixture.blocks[0]),
          "a claim that reaches what is in use did not take the state in use");
  fixture.publish(0);
  require(inUse() == 1 && !takes(ReclaimClass::Ordinary), "a state published again at a used block was not in use");
  shared.reset();
  require(inUse() == 0 && takes(ReclaimClass::Ordinary), "a released block stayed in use");
}

// KV above a state is in use only while that state is; afterwards its chain goes by recency again.
void testKvInUseFollowsItsState() {
  test::TestKvStorage storage{7, 100, 1};
  storage.budgetPages = 6;
  KvPool pool{storage, 6};
  engine::Cache cache(pool, nullptr, nullptr);
  const std::vector<uint64_t> used = cacheChain(cache, 1, 2).second;
  cache.publishCompositeState(used[1], std::make_shared<TestState>(100), false);
  StateUse use = cache.useState(used[1]);
  require(test::stateStep(cache, ReclaimClass::InUse).gave() &&
              cache.snapshot().stateCache.entries == 0 &&
              cache.snapshot().stateCache.inUseEvictions == 1,
          "the state in use did not go once nothing else was left");
  use.reset();
  const std::vector<uint64_t> ordinary = cacheChain(cache, 2, 2).second;
  cache.publishCompositeState(ordinary[1], std::make_shared<TestState>(100), false);
  for (uint32_t leaf = 0; leaf < 2; ++leaf)
    require(test::evictStep(cache).gave(),
            "the cache could not be reclaimed");
  require(cache.stateResident(ordinary[1]) && cache.snapshot().pool.pagesPrefix == 2,
          "the KV of a state that left stayed in use");
}

// A finished request refreshes only its replay point; older points on its chain keep their age.
void testEndRequestStampsOnlyTheReplayPoint() {
  CacheFixture fixture(nullptr, true);
  fixture.storage.budgetPages = 5;
  fixture.publish(0);
  const uint64_t other = cacheChain(fixture.cache, 2, 1).second[0];
  fixture.cache.publishCompositeState(other, std::make_shared<TestState>(100), false);
  StateUse use = fixture.cache.useState(fixture.blocks[2]);
  fixture.publish(2);
  fixture.cache.endRequest(1);
  use.reset();
  const auto resident = [&](uint64_t block) { return fixture.cache.stateResident(block); };
  // Each claim for a state's buffers takes the oldest state.
  const auto evictState = [&] {
    require(test::stateStep(fixture.cache).gave(), "the cache could not be reclaimed");
  };
  evictState();
  require(!resident(fixture.blocks[0]) && resident(other) && resident(fixture.blocks[2]),
          "the finished request's older point did not go first");
  evictState();
  require(!resident(other) && resident(fixture.blocks[2]),
          "the replay point went before another conversation's older state");
  evictState();
  require(fixture.cache.snapshot().stateCache.entries == 0, "the replay point did not go last");
}

// The resume point is the newest ordinary publication, never a state in use: growth, which keeps
// it, takes the older ordinary state and its KV and stops there.
void testKeepResumePointKeepsTheNewestOrdinaryPublication() {
  const ClaimSpec growth{.cls = ClaimClass::Growth, .timing = NeedTiming::Immediate};
  const auto shrink = [&](engine::Cache &cache) {
    while (test::freeFromCache(cache, growth, {.pages = 1}).gave()) {
    }
    while (test::freeFromCache(cache, growth, {.stateBuffers = 1}).gave()) {
    }
  };
  CacheFixture fixture;
  fixture.publish(0);
  StateUse running = fixture.cache.useState(fixture.blocks[1]);
  fixture.publish(1);
  fixture.publish(2);
  const auto held = [&](const CacheFixture &each, uint32_t block) {
    return each.cache.stateResident(each.blocks[block]);
  };
  shrink(fixture.cache);
  require(!held(fixture, 0) && held(fixture, 1) && held(fixture, 2),
          "growth took the resume point or the state in use, or left the older ordinary state");
  // A state in use newer than every ordinary one is not the resume point.
  CacheFixture newer;
  newer.publish(0);
  StateUse newest = newer.cache.useState(newer.blocks[2]);
  newer.publish(2);
  shrink(newer.cache);
  require(held(newer, 0) && held(newer, 2), "the resume point was the state in use, not the newest ordinary one");
}

// A state in use is reusable: a checkpoint there becomes ordinary, and one
// published there is ordinary.
void testStatesInUseAreOrdinary() {
  CacheFixture fixture;
  fixture.cache.publishCompositeState(fixture.blocks[1], std::make_shared<TestState>(100), true);
  const StateCheckpoint checkpoint = fixture.cache.checkpointState(fixture.blocks[1]);
  StateUse use = fixture.cache.useState(fixture.blocks[1]);
  require(fixture.cache.retireCheckpointState(checkpoint) &&
              fixture.cache.snapshot().stateCache.entries == 1 &&
              fixture.cache.snapshot().stateCache.checkpointEntries == 0,
          "rolling retirement erased a state in use");
  StateUse later = fixture.cache.useState(fixture.blocks[2]);
  fixture.cache.publishCompositeState(fixture.blocks[2], std::make_shared<TestState>(100), true);
  require(!fixture.cache.checkpointState(fixture.blocks[2]) &&
              fixture.cache.snapshot().stateCache.checkpointEntries == 0,
          "a checkpoint published at a used block stayed disposable");
}

// A can-wait page claim waits only for landings that cover it; a state write returns no page, so it
// takes what is in use at once.
void testInUseGoesWhenWhatLandsReturnsNoPage() {
  CacheFixture fixture;
  auto control = std::make_shared<TransferControl>();
  fixture.cache.publishCompositeState(fixture.blocks[0], std::make_shared<TieredState>(control), false);
  require(test::stateStep(fixture.cache).gave(),
          "the first state was not written");
  // Only the transfer holds this state back: nothing needs to write it.
  StateUse use = fixture.cache.useState(fixture.blocks[1]);
  fixture.publish(1);
  while (test::evictStep(fixture.cache, ReclaimClass::Ordinary).gave()) {
  }
  require(fixture.cache.stateResident(fixture.blocks[1]) && fixture.pool.freePageCount() == 2,
          "the ordinary class did not stop short of the state in use");
  // Two pages are free; the third has to come from the leaf in use.
  fixture.cache.beginRequest(2);
  require(admitTokens(fixture.cache, 2, 96).granted() && !fixture.cache.stateResident(fixture.blocks[1]) &&
              fixture.cache.snapshot().stateCache.inUseEvictions == 1,
          "a request short of pages waited for a transfer that returns no page");
  control->ready = true;
  require(fixture.cache.pollTransfers(), "the state write did not land");
  fixture.cache.endRequest(2);
}

// Quota replacement follows the writer's class: an in-use write gives up in-use copies last; an
// ordinary write never does.
void testDiskReplacementTakesStatesInUseLast() {
  CacheFixture fixture(nullptr, true);
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  // Probes find the copies without refreshing them.
  const auto cached = [&](uint32_t tokens) {
    return fixture.cache.probe(std::span<const uint32_t>(fixture.prompt).first(tokens), {})
        .cachedTokens();
  };
  const auto inUseEvictions = [&] {
    return fixture.cache.snapshot().stateCache.inUseEvictions;
  };
  StateUse oldest = fixture.cache.useState(fixture.blocks[0]);
  fixture.cache.publishCompositeState(fixture.blocks[0], std::make_shared<TieredState>(control), false);
  require(test::stateStep(fixture.cache, ReclaimClass::InUse).gave() && fixture.cache.pollTransfers(),
          "the oldest state in use was not written");
  fixture.cache.publishCompositeState(fixture.blocks[1], std::make_shared<TieredState>(control), false);
  require(test::stateStep(fixture.cache).gave() && fixture.cache.pollTransfers() &&
              control->slots == 2,
          "the ordinary state was not written");
  // The quota is full: a write in use gives up the ordinary copy.
  StateUse older = fixture.cache.useState(fixture.blocks[2]);
  fixture.cache.publishCompositeState(fixture.blocks[2], std::make_shared<TieredState>(control), false);
  require(test::stateStep(fixture.cache, ReclaimClass::InUse).gave() && fixture.cache.pollTransfers() &&
              cached(65) == 32 && cached(97) == 96 && inUseEvictions() == 0,
          "a write in use replaced a copy in use before an ordinary one");
  fixture.cache.publishCompositeState(fixture.blocks[3], std::make_shared<TieredState>(control), false);
  require(test::stateStep(fixture.cache).gave() && cached(129) == 96 &&
              inUseEvictions() == 0,
          "an ordinary write replaced the only copy of a state in use");
  StateUse newer = fixture.cache.useState(fixture.blocks[3]);
  fixture.cache.publishCompositeState(fixture.blocks[3], std::make_shared<TieredState>(control), false);
  require(
      test::stateStep(fixture.cache, ReclaimClass::InUse).gave() &&
          fixture.cache.pollTransfers() && cached(33) == 0 && cached(97) == 96 &&
          cached(129) == 128 && inUseEvictions() == 1,
      "the write of a state in use did not replace the oldest copy in use");
}

// A request short of pages takes the KV leaf a state in use needs after a
// newer leaf nothing in use needs.
void testPageShortageTakesLeavesInUseLast() {
  test::TestKvStorage storage{7, 100, 1};
  storage.budgetPages = 6;
  KvPool pool{storage, 6};
  engine::Cache cache(pool, nullptr, nullptr);
  const auto [usedPrompt, used] = cacheChain(cache, 1, 2);
  // The older chain's leaf holds the state in use.
  StateUse use = cache.useState(used[1]);
  cache.publishCompositeState(used[1], std::make_shared<TestState>(100), false);
  static_cast<void>(cacheChain(cache, 2, 2));
  cache.beginRequest(3);
  require(admitTokens(cache, 3, 96).granted() && cache.lookup(usedPrompt, {}).resumeBoundary() == 64,
          "a request short of pages took the leaf a state in use needs before a newer one");
  cache.endRequest(3);
}

// A quota holding only in-use copies never keeps in RAM the parent a disk-only state in use
// restores through.
void testKvAStateInUseNeedsNeverPinsMemory() {
  test::TestKvTier tier;
  tier.capacity = 1;
  CacheFixture fixture(&tier);
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  StateUse use = fixture.cache.useState(fixture.blocks[3]);
  fixture.cache.publishCompositeState(fixture.blocks[3], std::make_shared<TieredState>(control), false);
  require(test::evictStep(fixture.cache).gave() &&
              fixture.cache.pollTransfers(),
          "the state in use was not written");
  require(test::evictStep(fixture.cache).gave() && tier.demotions == 1,
          "the leaf of the state in use was not written");
  tier.complete();
  require(fixture.cache.pollTransfers() && fixture.pool.freePageCount() == 1,
          "the leaf did not land");
  // Block 2 is a leaf the state in use needs; the quota holds only that
  // state's KV copy.
  require(test::evictStep(fixture.cache).gave() &&
              fixture.cache.snapshot().pool.pagesPrefix == 2 &&
              fixture.cache.snapshot().stateCache.inUseEvictions == 1,
          "the parent a state in use needs stayed in RAM");
}

// An ordinary leaf's write never displaces the copies a state in use needs, even older ones.
void testOrdinaryDemotionKeepsCopiesInUse() {
  test::TestKvStorage storage{7, 100, 1};
  storage.budgetPages = 6;
  KvPool pool{storage, 6};
  test::TestKvTier tier;
  tier.capacity = 3;
  engine::Cache cache(pool, &tier, nullptr);
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  const auto settle = [&](const char *message) {
    require(test::evictStep(cache).gave(), message);
    tier.complete();
    static_cast<void>(cache.pollTransfers());
  };
  // The older chain goes to disk whole: its state in use, then its KV.
  const auto [usedPrompt, used] = cacheChain(cache, 1, 2);
  StateUse use = cache.useState(used[1]);
  cache.publishCompositeState(used[1], std::make_shared<TieredState>(control), false);
  for (uint32_t step = 0; step < 3; ++step)
    settle("the chain in use did not go to disk");
  // The newer chain's tail and its ordinary state follow; the quota is full.
  const auto [ordinaryPrompt, ordinary] = cacheChain(cache, 2, 3);
  cache.publishCompositeState(ordinary[2], std::make_shared<TieredState>(control), false);
  for (uint32_t step = 0; step < 2; ++step)
    settle("the ordinary tail did not go to disk");
  require(tier.slots == 3 && cache.snapshot().pool.pagesPrefix == 2,
          "fixture did not fill the quota");
  // The parent of that tail cannot be written without displacing a copy.
  // While a lookup holds the ordinary state, only copies in use could go.
  {
    const CacheLookup held = cache.lookup(ordinaryPrompt, {});
    require(held.state && !test::evictStep(cache).gave() &&
                cache.snapshot().stateCache.inUseEvictions == 0,
            "an ordinary leaf's write displaced a copy in use");
  }
  require(test::evictStep(cache).gave() &&
              cache.snapshot().pool.pagesPrefix == 1 && tier.slots == 2 &&
              cache.snapshot().stateCache.entries == 1 &&
              cache.snapshot().stateCache.inUseEvictions == 0,
          "an ordinary leaf's write displaced the copies a state in use needs");
  require(cache.probe(usedPrompt, {}).cachedTokens() == 64,
          "the state in use lost the KV it restores through");
}

// Promotion is optional: without a free slot it never takes a state in use
// for one, and the restored state stays on disk.
void testPromotionSkipsForAStateInUse() {
  CacheFixture fixture;
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  publishReusable(fixture, fixture.blocks[3], std::make_shared<TieredState>(control));
  require(test::stateStep(fixture.cache).gave() && fixture.cache.pollTransfers(),
          "state was not demoted");
  StateUse use = fixture.cache.useState(fixture.blocks[1]);
  fixture.publish(1);
  auto lookup = fixture.lookup(129);
  PromotionTicket ticket;
  ticket.available = false;
  fixture.cache.promoteState(lookup, [&] { return ticket.snapshot(); });
  const auto stats = fixture.cache.snapshot().stateCache;
  require(ticket.copies == 1 && stats.promotionsSkipped == 1 && stats.inUseEvictions == 0 &&
              fixture.cache.stateResident(fixture.blocks[1]),
          "promotion took a state in use for its slot");
}

// KV no state restores through saves no prefill: a newer conversation's dead
// tail goes before an older conversation's state.
void testDeadKvGoesBeforeOlderStates() {
  test::TestKvStorage storage{6, 100, 1};
  KvPool pool{storage, 6};
  engine::Cache cache(pool, nullptr, nullptr);
  const std::vector<uint64_t> older = cacheChain(cache, 1, 2).second;
  cache.publishCompositeState(older[1], std::make_shared<TestState>(100), false);
  const std::vector<uint64_t> newer = cacheChain(cache, 2, 3).second;
  cache.publishCompositeState(newer[1], std::make_shared<TestState>(100), false);
  require(test::evictStep(cache).gave() &&
              cache.snapshot().pool.pagesPrefix == 4 && cache.stateResident(older[1]) &&
              cache.stateResident(newer[1]),
          "an older state went before a newer conversation's dead KV");
}

// A demotion the busy tier cannot start keeps only the leaves that need one:
// a leaf with a disk copy still gives its page, before a newer state,
// without asking the busy tier.
void testPendingDemotionLeavesOtherKvOpen() {
  test::TestKvStorage storage{8, 100, 1};
  KvPool pool{storage, 8};
  test::TestKvTier tier;
  tier.transferLimit = 1;
  engine::Cache cache(pool, &tier, nullptr);
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  control->capacity = 3;
  // Three one-page chains whose states only the disk holds: each leaf needs
  // a demotion to go.
  std::vector<std::vector<uint32_t>> prompts;
  for (uint64_t id = 1; id <= 3; ++id) {
    auto [prompt, blocks] = cacheChain(cache, id, 1);
    cache.publishCompositeState(blocks[0], std::make_shared<TieredState>(control), false);
    require(test::stateStep(cache).gave() && cache.pollTransfers(),
            "a state was not written");
    prompts.push_back(std::move(prompt));
  }
  // The oldest leaf is written while a lookup holds it, so it keeps its page
  // beside its new disk copy; the next leaf's demotion stays in flight.
  require(test::evictStep(cache).gave(), "a demotion did not start");
  {
    const CacheLookup held = cache.lookup(prompts[0], {});
    tier.complete();
    require(cache.pollTransfers(), "the demotion did not land");
    require(test::evictStep(cache).gave() && !tier.canDemote(WriteClass::Reclaim),
            "the second demotion did not fill the tier");
  }
  const uint64_t state = cacheChain(cache, 4, 1).second[0];
  cache.publishCompositeState(state, std::make_shared<TestState>(100), false);
  const CacheSnapshot before = cache.snapshot();
  require(test::evictStep(cache).gave(),
          "nothing was reclaimed while a demotion had to wait");
  const CacheSnapshot after = cache.snapshot();
  require(after.pool.pagesPrefix == before.pool.pagesPrefix - 1 &&
              after.kvTier.diskBlocks == before.kvTier.diskBlocks &&
              cache.lookup(prompts[0], {}).kvBoundary == KvCache::pageTokens &&
              cache.stateResident(state) && after.kvTier.demotionsRefused == before.kvTier.demotionsRefused,
          "a demotion that had to wait closed the KV whose page frees at once");
}

// A failed copy of a state in use is not counted as an eviction of a state in use.
void testInUseEvictionsCountChoices() {
  CacheFixture fixture;
  StateUse use = fixture.cache.useState(fixture.blocks[1]);
  fixture.publish(1);
  const auto state = fixture.lookup(65).state->state();
  fixture.cache.discardState(fixture.blocks[1], state.get());
  require(!fixture.lookup(65).state &&
              fixture.cache.snapshot().stateCache.inUseEvictions == 0,
          "a failed copy counted as an eviction of a state in use");
}

// While the host refuses growth only what frees pages goes: KV leaves oldest first, a state only
// with the leaf under it.
void testPageReuseTakesKvBeforeStates() {
  test::TestKvStorage storage{8, 100, 1};
  KvPool pool{storage, 8};
  engine::Cache cache(pool, nullptr, nullptr);
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  // Two chains whose leaves hold states only the disk holds, so neither is
  // dead KV.
  std::vector<std::vector<uint32_t>> prompts;
  std::vector<std::vector<uint64_t>> chains;
  for (uint64_t id = 1; id <= 2; ++id) {
    auto [prompt, blocks] = cacheChain(cache, id, 2);
    cache.publishCompositeState(blocks[1], std::make_shared<TieredState>(control), false);
    require(test::stateStep(cache).gave() && cache.pollTransfers(),
            "a leaf's state was not written");
    prompts.push_back(std::move(prompt));
    chains.push_back(std::move(blocks));
  }
  // An ordinary state and a checkpoint on the interior blocks, older than
  // both leaves, which the lookups refresh.
  const uint64_t ordinary = chains[0][0];
  const uint64_t checkpoint = chains[1][0];
  cache.publishCompositeState(ordinary, std::make_shared<TestState>(100), false);
  cache.publishCompositeState(checkpoint, std::make_shared<TestState>(100), true);
  for (const auto &prompt : prompts)
    static_cast<void>(cache.lookup(prompt, {}));
  // Steps of page scans, a refusal the host refused (pages in place).
  const auto scan = [&](const ClaimSpec &claim) {
    return test::takeStep(cache, claim, {.hostRefused = true, .pages = 1}).gave();
  };
  require(scan(test::kInServiceGrowth) &&
              cache.snapshot().pool.pagesPrefix == 3 && cache.stateResident(ordinary) &&
              cache.stateResident(checkpoint) &&
              cache.snapshot().stateCache.checkpointEvictions == 0,
          "page reuse took a state before a KV leaf");
  // The first chain's interior block is now its oldest leaf, under the
  // ordinary state, the resume point.
  require(scan({.cls = ClaimClass::Growth, .timing = NeedTiming::Immediate}) &&
              cache.stateResident(ordinary) && cache.stateResident(checkpoint) &&
              cache.snapshot().pool.pagesPrefix == 2,
          "page reuse that keeps the resume point did not take the next leaf");
  require(scan(test::kInServiceGrowth) &&
              !cache.stateResident(ordinary) && cache.snapshot().pool.pagesPrefix == 2,
          "page reuse did not take the state on the leaf that goes next");
  require(scan(test::kInServiceGrowth) &&
              cache.snapshot().pool.pagesPrefix == 1 && cache.stateResident(checkpoint),
          "page reuse did not take the leaf its state left");
}

// A page need's eviction leaves the extent it empties allocated for the next request.
void testReplacementKeepsTheExtentItEmpties() {
  test::TestKvStorage storage(8, 4096, 4);
  storage.budgetPages = 4;
  KvPool pool(storage, 0);
  engine::Cache cache(pool, nullptr, nullptr);
  static_cast<void>(cacheChain(cache, 1, 1));

  const auto reclaimed = test::evictStep(cache);
  require(reclaimed.gave() && reclaimed.nowBytes == 0 &&
              cache.snapshot().pool.pagesPrefix == 0 &&
              storage.allocatedPages() == 4 && storage.releasedExtents == 0,
          "replacement released the newly reusable extent");
  cache.beginRequest(2);
  require(cache.ensureTokens(2, 128).granted() &&
              pool.snapshot().extentAllocations == 1 && storage.releasedExtents == 0,
          "replacement allocated the reusable extent again");
  cache.endRequest(2);
  require(cache.releaseEmptyExtents(false) == 4 * 4096 &&
              storage.allocatedPages() == 0 && storage.releasedExtents == 1,
          "releasing the empty extents did not release the reused one");
}

// A cache whose requests may spill, under --kv-spill always: their pages
// move to the index form as their copies land (Cache::spillWritten). Its
// pool's extents hold four pages, 100 bytes a Full page and 10 an Index
// page, one extent of each form allocated from the start (the Index one the
// runway spilling draws on, as the cache's first spill pass allocates it),
// and its tier's slots of 100 bytes draw on a quota of `slots` of them. The
// dense history and the tail window are a page each unless a test says
// otherwise.
struct Spilling {
  explicit Spilling(CacheSpillPolicy policy = {1, 1, true}, uint32_t slots = 64)
      : budget(std::make_shared<model::DiskBudget>(uint64_t{slots} * 100)),
        cache(pool, &tier, budget, policy) {
    tier.budget = budget;
    tier.transferLimit = 1024;
    require(cache.spillWritten(SpilledExtents::KeepRunway).granted() &&
                pool.freePageCount(kv::PageForm::Index) == 4,
            "the cache did not allocate the Index runway");
  }

  // `pages` whole pages of tokens from `first` on, and one token past them.
  static std::vector<uint32_t> prompt(uint32_t first, uint32_t pages) {
    std::vector<uint32_t> tokens(pages * KvCache::pageTokens + 1);
    std::iota(tokens.begin(), tokens.end(), first);
    return tokens;
  }

  // A request in the mode, which commits quota for its pages as a Spill
  // admission does, holds pages for `pages` pages of the prompt and one more
  // token, and publishes them.
  void start(uint64_t id, std::span<const uint32_t> tokens, uint32_t pages,
             KvMode mode = KvMode::Spill) {
    cache.beginRequest(id, mode);
    if (mode == KvMode::Spill)
      require(cache.commitSpill(id, pages), "a Spill request's commitment was refused");
    grow(id, tokens, pages);
  }
  void grow(uint64_t id, std::span<const uint32_t> tokens, uint32_t pages) {
    require(admitTokens(cache, id, pages * KvCache::pageTokens + 1).granted(),
            "a request's pages were denied");
    cache.publishCommittedBlocks(id, tokens, pages * KvCache::pageTokens, {});
  }
  // The block at the request's page.
  [[nodiscard]] uint64_t block(uint64_t id, uint32_t page) {
    return cache.blockAt(id, (page + 1) * KvCache::pageTokens);
  }
  // A state at the block, which reclaim writes to its disk copy.
  void publishState(uint64_t block) {
    auto control = std::make_shared<TransferControl>();
    control->ready = true;
    cache.publishCompositeState(block, std::make_shared<TieredState>(control), false);
  }
  // Everything cached leaves RAM: states for their disk copies, written as
  // they go, and KV for its copies.
  void toDisk() {
    while (cache.snapshot().pool.pagesPrefix) {
      const bool took = test::evictStep(cache).gave();
      const bool landed = cache.pollTransfers();
      require(took || landed, "the cache did not leave RAM");
    }
  }
  // Which of the request's pages read their copies, by page: true for an
  // Index page.
  [[nodiscard]] std::vector<bool> spilled(uint64_t id) {
    std::vector<bool> result;
    for (uint64_t block : test::indexBlocks(cache, id))
      result.push_back(block != 0);
    return result;
  }

  test::TestKvStorage storage{1024, 100, 4, 10};
  KvPool pool{storage, 4};
  test::TestKvTier tier;
  std::shared_ptr<model::DiskBudget> budget;
  engine::Cache cache;
};

// Spill pages past the dense history and window move to the Index form once their copies land; the
// next cut names the copies.
void testSpillMovesLandedPagesToTheIndexForm() {
  Spilling spill;
  const std::vector<uint32_t> prompt = Spilling::prompt(1000, 6);
  spill.start(1, prompt, 6);
  require(spill.budget->committedBytes() == 600 && spill.cache.spillRoom() == 5800,
          "the commitment did not lock the request's quota");
  require(spill.cache.writeThrough() == 6 && spill.tier.writes.size() == 6 &&
              std::ranges::all_of(spill.tier.writes,
                                  [](const auto &write) { return write.write == WriteClass::Spill; }) &&
              std::ranges::all_of(spill.tier.draws,
                                  [](auto draw) { return draw == model::DiskBudget::Draw::Commitment; }) &&
              spill.budget->committedBytes() == 0 && spill.budget->usedBytes() == 600,
          "the published pages were not written through on the request's commitment");
  require(spill.cache.spillWritten(SpilledExtents::KeepRunway).granted() &&
              spill.spilled(1) == std::vector<bool>(7, false),
          "a page spilled before its copy landed");
  spill.tier.complete();
  require(spill.cache.pollTransfers(), "the writes did not land");
  const uint32_t free = spill.pool.freePageCount();
  const uint32_t allocations = spill.storage.allocationAttempts;
  require(spill.cache.spillWritten(SpilledExtents::KeepRunway).granted() &&
              spill.spilled(1) == std::vector<bool>{false, true, true, true, true, false, false} &&
              spill.pool.freePageCount() == free + 4 &&
              spill.pool.freePageCount(kv::PageForm::Index) == 4 &&
              spill.storage.allocationAttempts == allocations + 1,
          "the landed pages past the dense history and the window did not spill into the runway, or it "
          "was not refilled");
  const KvSpillSnapshot spilled = spill.cache.spillSnapshot();
  require(spilled.spilledPages == 4 && spilled.spilledBytes == 400 && spilled.spillMoves == 4 &&
              spilled.writeThroughPages == 6 && spilled.heldBytes == 600 && spilled.committedBytes == 0 &&
              spill.cache.holdsIndexPages(1),
          "spilling did not count what it holds and did");
  std::shared_ptr<const model::KvPageSources> sources = spill.cache.cutPageTable(1).sources;
  require(sources && sources->indexPages() == 4 && (*sources)[1].block == spill.block(1, 1) &&
              (*sources)[1].copy && !(*sources)[5].indexed() && !(*sources)[0].indexed(),
          "the cut did not name the spilled blocks and their copies");
  spill.cache.checkInvariants();
  // The command that read them completed.
  sources.reset();
  spill.cache.endRequest(1);
  require(spill.cache.spillSnapshot().heldBytes == 0 && spill.cache.spillSnapshot().spilledPages == 4,
          "the finished request's spilled chain did not stay cached");
  spill.cache.checkInvariants();
}

// The Full extents a spill empties are released (all, or all but the runway); a spill that moves
// nothing releases nothing.
void testSpilledFullExtentsLeaveMemory() {
  for (const SpilledExtents extents : {SpilledExtents::KeepRunway, SpilledExtents::Released}) {
    Spilling spill;
    const auto emptyFullExtents = [&] {
      const KvPoolSnapshot pool = spill.pool.snapshot();
      return static_cast<uint32_t>((pool.reclaimableBytes - pool.index.reclaimableBytes) /
                                   (spill.pool.extentPages() * spill.pool.bytesPerPage()));
    };
    const auto fullExtents = [&] {
      const KvPoolSnapshot pool = spill.pool.snapshot();
      return (pool.pagesAllocated - pool.index.pagesAllocated) / spill.pool.extentPages();
    };
    // Fourteen pages and the open one fill four Full extents, the runway's
    // first. Pages 1-12 spill: the dense history stays in the first and the
    // tail window in the last, the two between empty; released, the dense
    // history's page moves beside the window's.
    const std::vector<uint32_t> prompt = Spilling::prompt(1000, 14);
    spill.start(1, prompt, 14);
    static_cast<void>(spill.cache.writeThrough());
    spill.tier.complete();
    require(spill.cache.pollTransfers() && !emptyFullExtents(), "the writes did not land, or an extent was empty");
    const bool runway = extents == SpilledExtents::KeepRunway;
    require(spill.cache.spillWritten(extents).granted() && test::indexBlocks(spill.cache, 1)[12] &&
                emptyFullExtents() == runway && fullExtents() == (runway ? 3u : 1u),
            "the Full extents the moves emptied did not go as the caller said");
    // A Resident request's pages, which an idle reclaim drops once it ended,
    // empty extents that a spill moving nothing leaves.
    spill.start(2, Spilling::prompt(5000, 20), 20, KvMode::Resident);
    spill.cache.endRequest(2);
    while (test::evictStep(spill.cache, ReclaimClass::Ordinary).gave()) {
    }
    const uint32_t before = emptyFullExtents();
    require(before > 1 && spill.cache.spillWritten(extents).granted() &&
                emptyFullExtents() == before,
            "a spill that moved nothing released an extent");
    spill.cache.checkInvariants();
    spill.cache.endRequest(1);
  }
}

// At the memory wall spills draw on the Index runway alone; once growth returns, held pages spill
// and the runway refills.
void testSpillAtTheMemoryWall() {
  for (const auto failure :
       {metal::AllocationFailure::EngineBudget, metal::AllocationFailure::HostPressure}) {
    Spilling spill;
    spill.storage.growthBlocked = true;
    spill.storage.allocationFailure = failure;
    const std::vector<uint32_t> prompt = Spilling::prompt(1000, 12);
    const uint32_t allocated = spill.storage.allocatedPages();
    // The Full runway holds three pages and the open one. Each page that
    // spills frees the one the next grows into.
    spill.start(1, prompt, 3);
    require(test::spillRound(spill.cache, spill.tier) == 3, "the pages were not written through");
    for (uint32_t pages = 4; pages <= 6; ++pages) {
      spill.grow(1, prompt, pages);
      require(test::spillRound(spill.cache, spill.tier) == 1, "a page was not written through");
    }
    require(spill.spilled(1) == std::vector<bool>{false, true, true, true, true, false, false} &&
                spill.storage.allocatedPages() == allocated,
            "spilling at the wall allocated, or did not free the pages the request grew into");
    spill.grow(1, prompt, 7);
    static_cast<void>(spill.cache.writeThrough());
    spill.tier.complete();
    static_cast<void>(spill.cache.pollTransfers());
    const TokenAdmission refused = spill.cache.spillWritten(SpilledExtents::KeepRunway);
    require(refused.failure == TokenAdmissionFailure::Denied && refused.form == kv::PageForm::Index &&
                refused.additionalPages == 1 && refused.allocationFailure == failure &&
                !spill.spilled(1)[5],
            "a spill past the runway did not ask for an Index extent, or moved its page anyway");
    spill.storage.growthBlocked = false;
    require(spill.cache.spillWritten(SpilledExtents::KeepRunway).granted() && spill.spilled(1)[5] &&
                spill.pool.freePageCount(kv::PageForm::Index) >= 4,
            "once growth was admitted the page did not spill, or the runway was not refilled");
    spill.storage.growthBlocked = true;
    const uint32_t refilled = spill.storage.allocatedPages();
    for (uint32_t pages = 8; pages <= 11; ++pages) {
      spill.grow(1, prompt, pages);
      static_cast<void>(test::spillRound(spill.cache, spill.tier));
    }
    std::vector<bool> spilled(12, true);
    spilled[0] = spilled[10] = spilled[11] = false;
    require(spill.spilled(1) == spilled && spill.storage.allocatedPages() == refilled,
            "at the wall once more the request did not spill through the refilled runway");
    spill.cache.checkInvariants();
    spill.cache.endRequest(1);
  }
}

// A Full shortfall reaches an idle spilled chain's Full pages; its Index leaves go first, oldest
// first.
void testFullReclaimReachesAnIdleSpilledChain() {
  Spilling spill;
  const std::vector<uint32_t> prompt = Spilling::prompt(1000, 6);
  spill.start(1, prompt, 6);
  static_cast<void>(test::spillRound(spill.cache, spill.tier));
  spill.cache.endRequest(1);
  require(spill.cache.spillSnapshot().spilledPages == 4 && spill.pool.freePageCount() == 6,
          "the idle spilled chain was not set up");
  // Nothing grows: the eight Full pages are all there is.
  spill.storage.growthBlocked = true;
  spill.cache.beginRequest(2);
  require(admitTokens(spill.cache, 2, 8 * KvCache::pageTokens).granted(),
          "the Full shortfall did not reach the idle chain's dense history");
  const CacheSnapshot after = spill.cache.snapshot();
  require(after.kvTier.diskBlocks == 6 && spill.cache.spillSnapshot().spilledPages == 0 &&
              spill.pool.freePageCount(kv::PageForm::Index) == 8 && spill.storage.releasedExtents == 0,
          "the idle chain did not leave RAM for its copies, or a page need released an extent");
  const FreeResult released = test::freeFromCache(
      spill.cache, {.cls = ClaimClass::InService}, {.bytes = 4 * spill.storage.bytesPerPage(kv::PageForm::Index)});
  require(released.outcome == FreeOutcome::Met && spill.storage.releasedExtents == 1 &&
              spill.pool.freePageCount(kv::PageForm::Index) == 4,
          "a need of bytes did not take the emptied Index extent first, or its runway went");
  spill.cache.checkInvariants();
  spill.cache.endRequest(2);
}

// A Full shortfall first releases empty Index extents past the runway.
void testFullShortfallReleasesEmptyIndexExtents() {
  Spilling spill;
  const std::vector<uint32_t> prompt = Spilling::prompt(1000, 10);
  spill.start(1, prompt, 10);
  static_cast<void>(test::spillRound(spill.cache, spill.tier));
  require(spill.cache.spillSnapshot().spilledPages == 8, "two Index extents were not filled");
  spill.cache.endRequest(1);
  // Steps for Index pages, which evict the spilled leaves.
  while (spill.cache.spillSnapshot().spilledPages)
    require(test::takeStep(spill.cache, test::kInServiceGrowth, {.pages = 1, .form = kv::PageForm::Index}).gave(),
            "an idle spilled leaf did not go");
  const uint32_t releasedBefore = spill.storage.releasedExtents;
  const FreeResult released = test::takeFirst(spill.cache, test::kInServiceGrowth, {.pages = 1});
  require(released.outcome == FreeOutcome::Met && released.nowBytes == 80 &&
              spill.storage.releasedExtents - releasedBefore == 2 &&
              spill.pool.freePageCount(kv::PageForm::Index) == 4,
          "a Full shortfall did not release the empty Index extents past the runway first");
}

// Under critical pressure the host's pass takes the empty Full extent the next request would start from, never the
// Index runway: a spill's moves land there without an allocation.
void testCriticalKeepsTheIndexRunway() {
  Spilling spill;
  engine::MemoryLedger ledger;
  ledger.addSource(spill.cache);
  // As the host's pass asks (MemoryGovernor::hostPass): what it finds of
  // all the cache holds, a Full and an Index extent, both empty.
  const ClaimSpec host{.cls = ClaimClass::Host};
  const uint64_t found = ledger.available(host, {.bytes = spill.storage.allocatedBytes()}, 0, MemoryPressure::Critical);
  const engine::ClaimId claim = ledger.open(host);
  const FreeResult freed = ledger.free(claim, {.bytes = found}, 0, MemoryPressure::Critical);
  ledger.close(claim);
  require(freed.nowBytes == 4 * spill.storage.bytesPerPage(kv::PageForm::Full) &&
              !spill.pool.allocatedExtents(kv::PageForm::Full) && spill.pool.freePageCount(kv::PageForm::Index) == 4,
          "under critical pressure the host's pass took the Index runway, or kept the empty Full extent");
}

// An Index shortfall empties only Full extents; moving Index pages frees nothing it can grow by.
void testIndexShortfallCompactsOnlyFullExtents() {
  Spilling spill;
  KvPageAcquisition index = spill.pool.acquirePages(5, kv::PageForm::Index);
  require(index.granted() && spill.pool.freePageCount(kv::PageForm::Index) == 3,
          "the Index pages did not take a second extent");
  for (uint32_t page : std::span(index.pages).first(3))
    spill.pool.releasePage(page, false);
  spill.storage.growthBlocked = true;
  const FreeResult reclaimed =
      test::takeFirst(spill.cache, test::kInServiceGrowth, {.pages = 8, .form = kv::PageForm::Index});
  require(reclaimed.outcome != FreeOutcome::Met && spill.storage.copies.empty() &&
              spill.pool.snapshot().extentCompactions == 0,
          "an Index shortfall compacted an Index extent");
  for (uint32_t page : std::span(index.pages).last(2))
    spill.pool.releasePage(page, false);
}

// A need of bytes and pages takes its pages in place: each take ends once it has a page more there
// (Cache::takeReclaim), which the next keeps with the other free ones, so neither its takes nor its count empty an
// extent of its form. A prefix's eight pages in two extents, none free, give a KV need of an extent's bytes and twelve
// pages eight pages in place and no bytes: short, it takes nothing and the prefix stays. Counted as the two extents
// those pages fill, the bytes were covered, the takes freed the eight pages one at a time, no extent, and the run was
// overcounted.
void testANeedInPlaceEmptiesNoExtentOfItsForm() {
  test::TestKvStorage storage{8, 100, 4};
  KvPool pool{storage, 0};
  engine::Cache cache(pool, nullptr, nullptr);
  cache.beginRequest(1);
  require(cache.ensureTokens(1, 8 * KvCache::pageTokens).granted(), "the prefix's pages were denied");
  cache.publishCommittedBlocks(1, Spilling::prompt(1000, 8), 8 * KvCache::pageTokens, {});
  cache.endRequest(1);
  require(pool.allocatedExtents(kv::PageForm::Full) == 2 && !pool.freePageCount(kv::PageForm::Full),
          "the prefix did not fill two extents");
  MemoryLedger ledger;
  ledger.addSource(cache);
  const ClaimId claim = ledger.open(test::kInServiceGrowth);
  const FreeResult freed = ledger.free(claim, {.bytes = 400, .pages = 12, .kv = true}, 0, MemoryPressure::Normal);
  ledger.close(claim);
  MemoryGovernorSnapshot snapshot;
  ledger.fill(snapshot, 0);
  require(freed.outcome == FreeOutcome::Short && !freed.pages && !pool.freePageCount(kv::PageForm::Full) &&
              !snapshot.countChecks.overcountedRuns,
          "a need of an extent's bytes and twelve pages, of eight pages in place, freed " +
              std::to_string(freed.pages) + " pages, left " +
              std::to_string(pool.freePageCount(kv::PageForm::Full)) + " free, and was overcounted " +
              std::to_string(snapshot.countChecks.overcountedRuns) + " times");
}

// A page need of a form the cache holds none of gets no eviction offered.
void testAPageNeedOfAFormTheCacheHoldsNoneOfCountsNothing() {
  Spilling spill;
  for (uint64_t id = 1; id <= 3; ++id) {
    spill.start(id, Spilling::prompt(1000 * static_cast<uint32_t>(id), 4), 4, KvMode::Resident);
    spill.cache.endRequest(id);
  }
  require(spill.pool.reclaimEmptyExtents(false, 1, kv::PageForm::Index) && !spill.pool.allocatedExtents(kv::PageForm::Index),
          "the Index runway stayed");
  const ClaimSpec refill{.cls = ClaimClass::Optional, .timing = NeedTiming::Immediate};
  const VictimQuery query =
      test::query(refill, {.bytes = 40, .hostRefused = true, .pages = 4, .form = kv::PageForm::Index});
  uint32_t evictions = 0;
  for (std::optional<engine::Victim> victim = spill.cache.peek(query, nullptr); victim;
       victim = spill.cache.peek(query, &*victim))
    evictions += !victim->pages && !victim->bytes;
  require(!evictions, "a page need of a form the cache holds no page of was offered " + std::to_string(evictions) +
                          " units that free none");
  // A Spill request's pages spill into Index extents, and stay cached.
  spill.start(4, Spilling::prompt(5000, 10), 10);
  static_cast<void>(test::spillRound(spill.cache, spill.tier));
  spill.cache.endRequest(4);
  bool freesIndexPages = false;
  for (std::optional<engine::Victim> victim = spill.cache.peek(query, nullptr); victim && !freesIndexPages;
       victim = spill.cache.peek(query, &*victim))
    freesIndexPages = victim->pages != 0 && victim->form == kv::PageForm::Index;
  require(freesIndexPages, "cached Index pages were not offered to a page need of their form");
}

// Idle pages a state in use restores through count against the reusable pages of their own form
// only.
void testReusablePagesCountTheirForm() {
  Spilling spill;
  const std::vector<uint32_t> prompt = Spilling::prompt(1000, 12);
  spill.start(1, prompt, 12);
  while (test::spillRound(spill.cache, spill.tier)) {
  }
  // Memory reclaims until none takes anything: the empty extents go, those
  // compaction empties too.
  while (test::releaseStep(spill.cache).gave()) {
  }
  const uint64_t tip = spill.block(1, 11);
  spill.cache.publishCompositeState(tip, std::make_shared<TestState>(100), false);
  StateUse use = spill.cache.useState(tip);
  spill.cache.endRequest(1);
  const uint32_t full = spill.pool.reusablePages(kv::PageForm::Full);
  const uint32_t index = spill.pool.reusablePages(kv::PageForm::Index);
  require(spill.cache.spillSnapshot().spilledPages == 10 && full < 10 &&
              spill.cache.reusablePages(ReclaimClass::Ordinary) == full - 2 &&
              spill.cache.reusablePages(ReclaimClass::Ordinary, kv::PageForm::Index) == index - 10 &&
              spill.cache.reusablePages(ReclaimClass::InUse, kv::PageForm::Index) == index,
          "the pages a state in use restores through were counted against another form");
}

// Pages written through that will spill count as pending for a Full shortfall, so a covered
// admission waits instead of reclaiming.
void testPendingPagesCountWritesThatSpill() {
  Spilling spill;
  const std::vector<uint32_t> prompt = Spilling::prompt(1000, 6);
  spill.start(1, prompt, 6);
  require(spill.cache.writeThrough() == 6 && spill.cache.pendingPages(kv::PageForm::Full) == 4 &&
              spill.cache.transfersInFlight(),
          "the writes of pages that will spill were not pending");
  // A Resident request on the first three pages keeps two of them Full.
  spill.start(2, prompt, 3, KvMode::Resident);
  require(spill.cache.pendingPages(kv::PageForm::Full) == 2,
          "writes of pages a Resident request holds were pending");
  KvPageAcquisition index = spill.pool.acquirePages(3, kv::PageForm::Index);
  require(index.granted() && spill.cache.pendingPages(kv::PageForm::Full) == 1,
          "more writes were pending than Index pages could take");
  // The pool cannot grow: a page more than the free ones waits for the
  // write that frees one.
  spill.storage.growthBlocked = true;
  spill.cache.beginRequest(3);
  const uint32_t free = spill.pool.freePageCount();
  const TokenAdmission refused = spill.cache.ensureTokens(3, (free + 1) * KvCache::pageTokens);
  require(!refused.granted() && askLedger(spill.cache, refused).outcome == FreeOutcome::Pending,
          "an admission the spilling writes cover did not wait for them");
  for (uint32_t page : index.pages)
    spill.pool.releasePage(page, false);
  spill.cache.endRequest(3);
  spill.cache.endRequest(2);
  spill.tier.complete();
  static_cast<void>(spill.cache.pollTransfers());
  spill.cache.endRequest(1);
}

// Writes of pages that will not spill free nothing, so a reclaim does not wait for them.
void testWritesThatFreeNothingHoldNothingBack() {
  Spilling spill;
  spill.start(1, Spilling::prompt(1000, 2), 2);
  require(spill.cache.writeThrough() == 2 && spill.cache.pendingPages(kv::PageForm::Full) == 0 &&
              !spill.cache.transfersInFlight(),
          "writes that free nothing counted as transfers a reclaim waits for");
  spill.start(2, Spilling::prompt(5000, 1), 1, KvMode::Resident);
  const uint64_t block = spill.block(2, 0);
  StateUse use = spill.cache.useState(block);
  spill.cache.publishCompositeState(block, std::make_shared<TestState>(100), false);
  spill.cache.endRequest(2);
  while (spill.cache.stateResident(block) &&
         test::evictStep(spill.cache).gave()) {
  }
  require(!spill.cache.stateResident(block), "a state in use waited for writes that free nothing");
  spill.tier.complete();
  static_cast<void>(spill.cache.pollTransfers());
  spill.cache.endRequest(1);
}

// A refused allocation waits for spilling writes only for what they and free pages cover; for the
// rest it reclaims.
void testWritesShortOfARefusalHoldNothingBack() {
  Spilling spill;
  spill.start(1, Spilling::prompt(1000, 6), 6);
  spill.start(2, Spilling::prompt(5000, 2), 2, KvMode::Resident);
  const uint64_t block = spill.block(2, 1);
  StateUse use = spill.cache.useState(block);
  spill.cache.publishCompositeState(block, std::make_shared<TestState>(100), false);
  spill.cache.endRequest(2);
  require(spill.cache.writeThrough() == 6 && spill.cache.pendingPages(kv::PageForm::Full) == 4,
          "the writes of pages that will spill were not pending");
  // The pool cannot grow: a page more than the free ones and those the
  // writes free.
  spill.storage.growthBlocked = true;
  spill.cache.beginRequest(3);
  const uint64_t tokens =
      uint64_t{spill.pool.freePageCount() + spill.cache.pendingPages(kv::PageForm::Full) + 1} *
      KvCache::pageTokens;
  // The ledger takes what is in use for the page the writes do not cover,
  // and waits for them for the rest.
  require(admitTokens(spill.cache, 3, tokens).ledger == FreeOutcome::Pending && !spill.cache.stateResident(block),
          "the claim did not take what is in use for the page the writes through do not cover, or did not wait "
          "for them for the rest");
  spill.cache.endRequest(3);
  spill.tier.complete();
  static_cast<void>(spill.cache.pollTransfers());
  spill.cache.endRequest(1);
}

// A memory reclaim still empties and releases an idle chain's extent while a Spill request's writes
// are in flight.
void testMemoryReclaimEmptiesAnExtentBesideWritesThatSpill() {
  Spilling spill;
  // Two Index pages hold other blocks' index: the Index extent is not empty,
  // and of the four writes that will spill, the two the free Index pages
  // can take are pending.
  KvPageAcquisition index = spill.pool.acquirePages(2, kv::PageForm::Index);
  spill.start(1, Spilling::prompt(1000, 6), 6);
  // An idle chain on the second extent's last page and the third's first
  // three, whose fourth is free.
  spill.start(2, Spilling::prompt(5000, 4), 4, KvMode::Resident);
  spill.cache.endRequest(2);
  require(index.granted() && spill.cache.writeThrough() == 6 &&
              spill.cache.pendingPages(kv::PageForm::Full) == 2 && spill.pool.freePageCount() == 1 &&
              spill.cache.reusablePages(ReclaimClass::Ordinary) == 5,
          "fixture geometry changed");
  // A device need of in-service work within Ordinary, its state buffers
  // counted too (Cache::walkFor).
  const FreeResult reclaimed =
      test::takeFirst(spill.cache, {.cls = ClaimClass::InService, .reach = ReclaimClass::Ordinary},
                      {.bytes = 400, .stateBuffers = 1});
  require(reclaimed.nowBytes == 400 && spill.storage.releasedExtents == 1 &&
              spill.cache.pendingPages(kv::PageForm::Full) == 2,
          "the reclaim for memory stopped short of the extent an idle chain empties beside writes "
          "that spill");
  spill.cache.checkInvariants();
  for (uint32_t page : index.pages)
    spill.pool.releasePage(page, false);
  spill.tier.complete();
  static_cast<void>(spill.cache.pollTransfers());
  spill.cache.endRequest(1);
}

// A Resident request denied growth converts to Spill and waits for its pages to spill; tier, budget
// or quota refusal changes nothing.
void testConversionWaitsForItsPagesToSpill() {
  Spilling spill;
  const std::vector<uint32_t> prompt = Spilling::prompt(1000, 9);
  spill.start(1, prompt, 6, KvMode::Resident);
  spill.storage.growthBlocked = true;
  const uint64_t tokens = 9 * KvCache::pageTokens + 1;
  require(spill.cache.ensureTokens(1, tokens).failure == TokenAdmissionFailure::Denied,
          "the fixture's growth was not denied");
  spill.tier.writableFile = false;
  require(!spill.cache.convertToSpill(1, 4) && spill.budget->committedBytes() == 0,
          "a request converted with a closed tier");
  spill.tier.writableFile = true;
  require(!spill.cache.convertToSpill(1, 65) && spill.budget->committedBytes() == 0,
          "a request converted past its quota");
  const uint32_t allocations = spill.storage.allocationAttempts;
  require(spill.cache.convertToSpill(1, 4) && spill.budget->committedBytes() == 0 &&
              spill.tier.writes.size() == 6 && spill.storage.allocationAttempts == allocations,
          "the conversion did not commit and start its writes, or allocated");
  const TokenAdmission converted = spill.cache.ensureTokens(1, tokens);
  require(!converted.granted() && askLedger(spill.cache, converted).outcome == FreeOutcome::Pending,
          "the converted request did not wait for its pages to spill");
  spill.tier.complete();
  static_cast<void>(spill.cache.pollTransfers());
  const TokenAdmission runway = spill.cache.spillWritten(SpilledExtents::KeepRunway);
  require(runway.failure == TokenAdmissionFailure::Denied && runway.form == kv::PageForm::Index &&
              spill.cache.spillSnapshot().spilledPages == 4 && spill.cache.ensureTokens(1, tokens).granted(),
          "the converted request did not grow into the pages its spill freed");
  spill.cache.checkInvariants();
  spill.cache.endRequest(1);
  require(spill.budget->committedBytes() == 0, "the converted request kept its commitment");
}

// The cache refills the runway, so a conversion at the memory wall waits for its writes instead of
// being refused.
void testConversionAtTheWallFindsTheRunway() {
  Spilling spill;
  spill.start(1, Spilling::prompt(1000, 6), 6);
  static_cast<void>(test::spillRound(spill.cache, spill.tier));
  require(spill.cache.spillSnapshot().spilledPages == 4 && spill.pool.freePageCount(kv::PageForm::Index) == 4,
          "the runway the first spill took was not refilled");
  spill.start(2, Spilling::prompt(5000, 5), 4, KvMode::Resident);
  spill.storage.growthBlocked = true;
  const uint64_t tokens = 5 * KvCache::pageTokens + 1;
  require(spill.cache.ensureTokens(2, tokens).failure == TokenAdmissionFailure::Denied,
          "the fixture's growth was not denied");
  require(spill.cache.convertToSpill(2, 5) && spill.cache.pendingPages(kv::PageForm::Full) == 2,
          "the request that converted at the wall did not start the writes of its pages");
  const TokenAdmission converted = spill.cache.ensureTokens(2, tokens);
  require(!converted.granted() && askLedger(spill.cache, converted).outcome == FreeOutcome::Pending,
          "the request that converted at the wall did not wait for its pages to spill");
  spill.tier.complete();
  static_cast<void>(spill.cache.pollTransfers());
  static_cast<void>(spill.cache.spillWritten(SpilledExtents::KeepRunway));
  require(spill.cache.spillSnapshot().spilledPages == 6 && spill.cache.ensureTokens(2, tokens).granted(),
          "the converted request's pages did not spill through the runway");
  spill.cache.checkInvariants();
  spill.cache.endRequest(2);
  spill.cache.endRequest(1);
}

// A Resident request unspills a block only as its only holder with no transfer moving it; a Spill
// holder reads the copies.
void testUnspillOnlyAsTheOnlyHolder() {
  Spilling spill;
  const std::vector<uint32_t> prompt = Spilling::prompt(1000, 6);
  spill.start(1, prompt, 6);
  static_cast<void>(test::spillRound(spill.cache, spill.tier));
  spill.publishState(spill.block(1, 5));
  const std::vector<bool> spilledChain{false, true, true, true, true, false};

  CacheLookup lookup = spill.cache.lookup(prompt, {});
  spill.cache.beginRequest(2);
  require(admitRestore(spill.cache, 2, lookup).granted() && spill.tier.restores == 0 &&
              spill.spilled(2) == spilledChain && spill.cache.holdsIndexPages(2),
          "a Resident request moved blocks another request holds spilled");
  lookup = {};
  spill.cache.endRequest(2);
  spill.cache.endRequest(1);

  lookup = spill.cache.lookup(prompt, {});
  spill.cache.beginRequest(3);
  require(admitRestore(spill.cache, 3, lookup).granted() && spill.tier.restores == 4 &&
              spill.cache.kvRestoreStatus(3) == KvRestoreStatus::Pending &&
              spill.spilled(3) == std::vector<bool>(6, false) && spill.cache.spillSnapshot().unspills == 4,
          "the only holder did not move the spilled blocks back to Full pages and restore them");
  spill.tier.complete();
  static_cast<void>(spill.cache.pollTransfers());
  require(spill.cache.kvRestoreStatus(3) == KvRestoreStatus::None &&
              spill.cache.spillSnapshot().wholeRestores == 4,
          "the whole restores did not land");
  lookup = {};
  spill.cache.endRequest(3);

  spill.toDisk();
  const uint32_t restores = spill.tier.restores;
  lookup = spill.cache.lookup(prompt, {});
  spill.cache.beginRequest(4, KvMode::Spill);
  require(spill.cache.commitSpill(4, 0) && admitRestore(spill.cache, 4, lookup).granted() &&
              spill.tier.restores == restores + 6 &&
              spill.spilled(4) == std::vector<bool>{false, true, true, true, true, true},
          "a Spill request did not restore the chain's index past its dense history");
  CacheLookup matched = spill.cache.lookup(prompt, {});
  spill.cache.beginRequest(5);
  require(admitRestore(spill.cache, 5, matched).granted() && spill.tier.restores == restores + 6 &&
              spill.cache.kvRestoreStatus(5) == KvRestoreStatus::Pending &&
              spill.spilled(5) == spill.spilled(4),
          "a Resident request moved blocks a restore was filling, or did not wait for it");
  spill.tier.complete();
  static_cast<void>(spill.cache.pollTransfers());
  require(spill.cache.kvRestoreStatus(5) == KvRestoreStatus::None &&
              spill.cache.spillSnapshot().indexRestores == 5,
          "the index restores did not land");
  spill.cache.checkInvariants();
  lookup = {};
  matched = {};
  spill.cache.endRequest(5);
  spill.cache.endRequest(4);
}

// An unspill takes free pages only beyond those higher-ranked waiting claims hold.
void testAnUnspillLeavesTheHeldFreePages() {
  Spilling spill;
  const std::vector<uint32_t> prompt = Spilling::prompt(1000, 6);
  spill.start(1, prompt, 6);
  static_cast<void>(test::spillRound(spill.cache, spill.tier));
  spill.publishState(spill.block(1, 5));
  spill.cache.endRequest(1);
  CacheLookup lookup = spill.cache.lookup(prompt, {});
  spill.cache.beginRequest(2);
  const uint32_t free = spill.pool.freePageCount(kv::PageForm::Full);
  spill.storage.growthBlocked = true;
  require(free >= 4 && spill.cache.restoreRequest(2, lookup, {free, 0}).failure == TokenAdmissionFailure::Denied &&
              spill.pool.freePageCount(kv::PageForm::Full) == free && spill.cache.spillSnapshot().unspills == 0,
          "a Resident restore moved spilled blocks onto free pages waiting claims hold");
  spill.storage.growthBlocked = false;
  require(spill.cache.restoreRequest(2, lookup, {}).granted() && spill.cache.spillSnapshot().unspills == 4,
          "the Resident restore did not move the spilled blocks with no page held");
  spill.tier.complete();
  static_cast<void>(spill.cache.pollTransfers());
  spill.cache.checkInvariants();
  lookup = {};
  spill.cache.endRequest(2);
}

// A writer moves onto a block's page while a write reads it, but keeps its own page while a restore
// fills it.
void testWritersMoveOntoPagesBeingWritten() {
  Spilling spill;
  const std::vector<uint32_t> prompt = Spilling::prompt(1000, 3);
  spill.start(1, prompt, 3);
  require(spill.cache.writeThrough() == 3, "the pages were not written through");
  spill.cache.beginRequest(2);
  require(admitTokens(spill.cache, 2, 3 * KvCache::pageTokens + 1).granted(),
          "the writer's pages were denied");
  require(spill.cache.publishCommittedBlocks(2, prompt, 3 * KvCache::pageTokens, {}) ==
                  3 * KvCache::pageTokens &&
              std::ranges::equal(spill.cache.pageTable(2).pages.first(3),
                                 spill.cache.pageTable(1).pages.first(3)),
          "a writer kept its own pages beside blocks being written");
  spill.publishState(spill.block(2, 2));
  spill.cache.endRequest(2);
  spill.tier.complete();
  static_cast<void>(spill.cache.pollTransfers());
  spill.cache.endRequest(1);
  spill.toDisk();
  CacheLookup lookup = spill.cache.lookup(prompt, {});
  spill.cache.beginRequest(3);
  require(admitRestore(spill.cache, 3, lookup).granted() &&
              spill.cache.kvRestoreStatus(3) == KvRestoreStatus::Pending,
          "the chain's restore did not start");
  spill.cache.beginRequest(4);
  require(admitTokens(spill.cache, 4, 3 * KvCache::pageTokens + 1).granted() &&
              spill.cache.publishCommittedBlocks(4, prompt, 3 * KvCache::pageTokens, {}) == 0,
          "a writer moved onto pages a restore was filling");
  spill.tier.complete();
  static_cast<void>(spill.cache.pollTransfers());
  spill.cache.checkInvariants();
  lookup = {};
  spill.cache.endRequest(4);
  spill.cache.endRequest(3);
}

// A block whose restore failed keeps a page of whatever the pool held, and with no request holding
// that page it gives up its copy too. A writer that kept pages of its own beside the blocks a
// restore was filling goes on below them, and nothing writes that page as the block's: a persistent
// tier's next process would take it for the K/V.
void testAFailedRestoresPageIsNeverWritten() {
  for (const bool spills : {false, true}) {
    Spilling spill;
    const std::vector<uint32_t> prompt = Spilling::prompt(1000, 4);
    spill.start(1, prompt, 3);
    require(spill.cache.writeThrough() == 3, "the pages were not written through");
    spill.publishState(spill.block(1, 2));
    spill.tier.complete();
    static_cast<void>(spill.cache.pollTransfers());
    spill.cache.endRequest(1);
    spill.toDisk();
    CacheLookup lookup = spill.cache.lookup(std::span<const uint32_t>(prompt).first(3 * KvCache::pageTokens + 1), {});
    spill.cache.beginRequest(2);
    require(admitRestore(spill.cache, 2, lookup).granted() &&
                spill.cache.kvRestoreStatus(2) == KvRestoreStatus::Pending,
            "the chain's restore did not start");
    spill.start(3, prompt, 3, KvMode::Resident);
    lookup = {};
    spill.cache.endRequest(2);
    spill.tier.complete(false);
    static_cast<void>(spill.cache.pollTransfers());
    require(spill.cache.snapshot().kvTier.restoreFailures == 3, "the reads did not fail");
    spill.grow(3, prompt, 4);
    const uint64_t point = spill.block(3, 3);
    spill.publishState(point);
    const size_t before = spill.tier.writes.size();
    if (spills) {
      require(spill.cache.convertToSpill(3, 4), "the writer did not convert to Spill");
      static_cast<void>(spill.cache.writeThrough());
      require(spill.tier.writes.size() == before + 1, "a Spill request wrote a page whose restore failed");
    } else {
      require(spill.cache.persist(point) == PersistStatus::Unneeded && spill.tier.writes.size() == before,
              "a point's copies wrote a page whose restore failed");
    }
    spill.cache.checkInvariants();
    spill.tier.complete();
    static_cast<void>(spill.cache.pollTransfers());
    spill.cache.endRequest(3);
  }
}

// Quota never gives up a copy a running request reads; its slots return once the command's cut
// goes.
void testQuotaGivesUpOnlyCopiesNothingReads() {
  Spilling spill({1, 1, true}, 64);
  const std::vector<uint32_t> prompt = Spilling::prompt(1000, 5);
  spill.start(1, prompt, 5);
  static_cast<void>(test::spillRound(spill.cache, spill.tier));
  std::optional<PageTableView> command = spill.cache.cutPageTable(1);
  spill.budget->setLimitBytes(0);
  spill.cache.keepDiskLimit();
  require(spill.tier.slots == 5 && spill.cache.spillSnapshot().heldBytes == 500,
          "quota gave up the copies a running request reads");
  spill.cache.checkInvariants();
  spill.cache.endRequest(1);
  do {
    spill.cache.keepDiskLimit();
  } while (test::evictStep(spill.cache, ReclaimClass::Ordinary).gave());
  require(spill.cache.snapshot().kvTier.diskBlocks == 0 && spill.cache.snapshot().pool.pagesPrefix == 0 &&
              spill.tier.slots == 3,
          "quota and reclaim did not give the ended request's blocks up, or the cut lost its copies");
  command.reset();
  require(spill.tier.slots == 0 && spill.budget->usedBytes() == 0,
          "the slots of the copies the cut named did not return once it went");
  spill.cache.checkInvariants();
}

// Quota never gives up the spilled leaf a state in RAM sits on; reclaim drops the state first.
void testQuotaKeepsTheSpilledLeafOfAStateInRam() {
  Spilling spill;
  const std::vector<uint32_t> prompt = Spilling::prompt(1000, 6);
  spill.start(1, prompt, 6);
  static_cast<void>(test::spillRound(spill.cache, spill.tier));
  const uint64_t leaf = spill.block(1, 4);
  auto noRoom = std::make_shared<TransferControl>();
  noRoom->capacity = 0;
  spill.cache.publishCompositeState(leaf, std::make_shared<TieredState>(noRoom), false);
  spill.cache.endRequest(1);
  require(test::evictStep(spill.cache, ReclaimClass::Ordinary).gave() &&
              spill.cache.snapshot().pool.pagesPrefix == 5,
          "the tail below the state did not leave RAM");
  const auto resume = std::span<const uint32_t>(prompt).first(5 * KvCache::pageTokens + 1);
  spill.budget->setLimitBytes(0);
  spill.cache.keepDiskLimit();
  require(spill.tier.slots == 4 && spill.cache.stateResident(leaf) &&
              spill.cache.lookup(resume, {}).resumeBoundary() == 5 * KvCache::pageTokens,
          "quota gave up the spilled leaf of a state in RAM");
  const FreeResult reclaimed = test::stateStep(spill.cache, ReclaimClass::Ordinary);
  require(reclaimed.gave() && !spill.cache.stateResident(leaf) && spill.tier.slots == 4 &&
              spill.cache.lookup(resume, {}).kvBoundary == 5 * KvCache::pageTokens,
          "making room for the state's write gave up its own leaf");
  spill.cache.keepDiskLimit();
  require(spill.tier.slots == 0 && spill.cache.snapshot().pool.pagesPrefix == 1,
          "quota kept the spilled chain once its state was gone");
  spill.cache.checkInvariants();
}

// A committed page's slot comes before any cached copy, the spilled chain of a state in RAM
// included.
void testCommittedPagesTakeTheSpilledChainOfAStateInRam() {
  Spilling spill({1, 1, true}, 6);
  const std::vector<uint32_t> prompt = Spilling::prompt(1000, 6);
  spill.start(1, prompt, 6);
  static_cast<void>(test::spillRound(spill.cache, spill.tier));
  const uint64_t leaf = spill.block(1, 4);
  spill.publishState(leaf);
  spill.cache.endRequest(1);
  require(test::evictStep(spill.cache, ReclaimClass::Ordinary).gave() &&
              spill.cache.snapshot().pool.pagesPrefix == 5 && spill.tier.slots == 6,
          "the tail below the state did not leave RAM");
  const auto resume = std::span<const uint32_t>(prompt).first(5 * KvCache::pageTokens + 1);
  spill.start(2, Spilling::prompt(5000, 2), 2);
  require(spill.cache.writeThrough() == 2 && spill.cache.stateResident(leaf) &&
              spill.cache.lookup(resume, {}).resumeBoundary() == 5 * KvCache::pageTokens,
          "the first pages did not take the copies no state in RAM holds first");
  spill.grow(2, Spilling::prompt(5000, 6), 6);
  require(spill.cache.writeThrough() == 4 && !spill.cache.stateResident(leaf) &&
              spill.tier.slots == 6 && spill.cache.spillSnapshot().heldBytes == 600 &&
              spill.cache.lookup(resume, {}).kvBoundary == KvCache::pageTokens,
          "a committed page did not take the spilled chain of a state in RAM");
  spill.tier.complete();
  static_cast<void>(spill.cache.pollTransfers());
  spill.cache.checkInvariants();
}

// An unreadable copy poisons its block, which leaves at once with those below; the slots return
// with the cut.
void testUnreadableCopyLeavesBeforeTheCommandThatReadIt() {
  for (const bool poisonFirst : {false, true}) {
    for (const uint32_t page : {1u, 4u}) {
      Spilling spill;
      spill.start(1, Spilling::prompt(1000, 6), 6);
      static_cast<void>(test::spillRound(spill.cache, spill.tier));
      std::optional<PageTableView> command = spill.cache.cutPageTable(1);
      const uint64_t unreadable = spill.block(1, page);
      if (poisonFirst)
        spill.cache.poisonCopy(unreadable);
      spill.cache.endRequest(1);
      if (!poisonFirst)
        spill.cache.poisonCopy(unreadable);
      // The spilled pages past it keep their slots until the cut goes.
      require(spill.cache.snapshot().kvTier.diskBlocks == page && spill.tier.slots == 5,
              "the unreadable block and those below it did not leave, or the cut lost its copies");
      command.reset();
      require(spill.tier.slots == page, "the cut's slots did not return once it went");
      spill.cache.checkInvariants();
    }
  }
}

// A commitment locks quota until its pages are written; a lower active limit drops the newest
// commitment first.
void testCommitmentsLockQuotaUntilWritten() {
  Spilling spill({1, 1, true}, 10);
  const std::vector<uint32_t> cached = Spilling::prompt(1000, 4);
  spill.start(1, cached, 4);
  static_cast<void>(test::spillRound(spill.cache, spill.tier));
  spill.cache.endRequest(1);
  require(spill.tier.slots == 4 && spill.budget->committedBytes() == 0, "the cached copies were not set up");

  // A commitment within the room takes no copy; one past it is refused.
  spill.cache.beginRequest(2, KvMode::Spill);
  require(spill.cache.commitSpill(2, 5) && spill.tier.slots == 4 && spill.cache.spillRoom() == 500,
          "a commitment within the room gave a copy up");
  spill.cache.beginRequest(3, KvMode::Spill);
  require(!spill.cache.commitSpill(3, 6) && spill.budget->committedBytes() == 500,
          "a commitment past the room was granted");
  spill.cache.endRequest(3);

  // Pages with a copy return their slots; new ones draw them.
  std::vector<uint32_t> longer = Spilling::prompt(1000, 6);
  spill.grow(2, longer, 6);
  require(spill.budget->committedBytes() == 100 && spill.cache.writeThrough() == 2 &&
              spill.budget->committedBytes() == 0 && spill.budget->usedBytes() == 600,
          "published pages did not return or draw the commitment");
  spill.tier.complete();
  static_cast<void>(spill.cache.pollTransfers());
  spill.cache.endRequest(2);

  // Two requests on one new prefix: the second's pages have copies on
  // their way, and its commitment goes back.
  const std::vector<uint32_t> shared = Spilling::prompt(5000, 2);
  spill.start(4, shared, 2);
  require(spill.cache.writeThrough() == 2, "the first request's pages were not written");
  spill.start(5, shared, 2);
  require(spill.budget->committedBytes() == 0, "two requests on one prefix committed it twice");
  spill.tier.complete();
  static_cast<void>(spill.cache.pollTransfers());

  // A falling active limit revokes the newest commitment first.
  spill.cache.endRequest(5);
  spill.cache.endRequest(4);
  spill.cache.beginRequest(6, KvMode::Spill);
  spill.cache.beginRequest(7, KvMode::Spill);
  require(spill.cache.commitSpill(6, 1) && spill.cache.commitSpill(7, 1), "the commitments were refused");
  spill.budget->setActiveLimitBytes(100);
  spill.cache.keepDiskLimit();
  require(spill.budget->committedBytes() == 100 && spill.cache.spillSnapshot().revokedCommitments == 1,
          "the newest commitment was not revoked first");
  spill.cache.endRequest(6);
  require(spill.budget->committedBytes() == 0, "an ending request kept its commitment");

  // A write that found the volume full pauses write-through.
  spill.budget->setActiveLimitBytes(1000);
  spill.grow(7, Spilling::prompt(9000, 1), 1);
  require(spill.cache.writeThrough() == 1, "the page was not written");
  spill.tier.complete(false);
  static_cast<void>(spill.cache.pollTransfers());
  spill.budget->setActiveLimitBytes(spill.cache.spillSnapshot().heldBytes);
  require(spill.cache.spillSnapshot().writeThroughPaused && spill.cache.writeThrough() == 0,
          "write-through went on after the volume filled");
  spill.budget->setActiveLimitBytes(1000);
  require(spill.cache.writeThrough() == 1 && !spill.cache.spillSnapshot().writeThroughPaused &&
              spill.cache.spillSnapshot().writeThroughFailures == 1,
          "write-through did not resume once the limit had room");
  spill.tier.complete();
  static_cast<void>(spill.cache.pollTransfers());
  spill.cache.checkInvariants();
  spill.cache.endRequest(7);
}

// Write-through resumes after a full volume where the blocks requests hold leave a slot, giving a
// cached copy up.
void testWriteThroughResumesBesideCopiesThatFillTheRoom() {
  // Every page stays Full, so that each cached copy is a redundant one.
  Spilling spill({8, 1, true}, 10);
  spill.start(1, Spilling::prompt(5000, 4), 4);
  require(spill.cache.writeThrough() == 4, "the cached copies were not written");
  spill.tier.complete();
  static_cast<void>(spill.cache.pollTransfers());
  spill.cache.endRequest(1);

  // A request whose three pages have copies commits two more, and the first
  // page past them finds the volume full.
  spill.start(2, Spilling::prompt(1000, 3), 3);
  require(spill.cache.writeThrough() == 3, "the request's pages were not written");
  spill.tier.complete();
  static_cast<void>(spill.cache.pollTransfers());
  require(spill.cache.commitSpill(2, 2), "the request's commitment was refused");
  spill.grow(2, Spilling::prompt(1000, 4), 4);
  require(spill.cache.writeThrough() == 1, "the page was not written");
  spill.tier.complete(false);
  static_cast<void>(spill.cache.pollTransfers());
  require(spill.cache.spillSnapshot().writeThroughPaused, "a full volume did not pause write-through");

  // The volume measured again leaves the size's limits 450 bytes: the
  // commitment goes, and the copies keep within a slot of the limit.
  spill.budget->setLimitBytes(450);
  spill.budget->setActiveLimitBytes(450);
  spill.cache.keepDiskLimit();
  const KvSpillSnapshot measured = spill.cache.spillSnapshot();
  require(measured.committedBytes == 0 && measured.heldBytes == 300 && spill.budget->usedBytes() == 400,
          "the measure did not take the commitment back and cut the copies to the limit");
  require(spill.cache.writeThrough() == 1 && !spill.cache.spillSnapshot().writeThroughPaused &&
              spill.budget->usedBytes() == 400,
          "write-through stayed paused while the blocks requests hold left a slot of room");
  spill.tier.complete();
  static_cast<void>(spill.cache.pollTransfers());
  spill.cache.checkInvariants();
  spill.cache.endRequest(2);
}

// A Spill start commits quota for the pages of the chain it restores that have no copy. A reclaim
// that writes one of them a copy before the restore holds it, as allocate() runs one around the
// restore, leaves that page written: the restore returns its page of the commitment, and the copies
// it holds and its commitment stay within active KV's limit.
void testACopyWrittenBeforeTheRestoreReturnsItsCommitment() {
  Spilling spill;
  const std::vector<uint32_t> prompt = Spilling::prompt(1000, 4);
  spill.start(1, prompt, 4, KvMode::Resident);
  spill.publishState(spill.block(1, 3));
  spill.cache.endRequest(1);
  // The chain's last two blocks leave RAM for copies; the first two stay,
  // without copies.
  for (int step = 0; step < 50 && spill.cache.snapshot().pool.pagesPrefix > 2; ++step) {
    static_cast<void>(test::evictStep(spill.cache));
    spill.tier.complete();
    static_cast<void>(spill.cache.pollTransfers());
  }
  CacheLookup lookup = spill.cache.lookup(prompt, {});
  require(static_cast<bool>(lookup.state), "the chain's state was not found");
  const uint64_t chainEnd = lookup.state->kvBlock();
  const Cache::ChainCopies copies = spill.cache.chainCopies(chainEnd);
  require(copies.copied == 2 && copies.unheld == 2, "the chain did not keep two blocks without copies");
  // The limit holds exactly the start's commitment beside the copies it
  // restores.
  const uint32_t pages = 5 - copies.copied;
  spill.budget->setActiveLimitBytes(uint64_t{pages + copies.unheld} * 100);
  spill.cache.beginRequest(5, KvMode::Spill);
  require(spill.cache.commitSpill(5, pages, copies), "the commitment was refused");
  static_cast<void>(test::evictStep(spill.cache));
  require(spill.cache.chainCopies(chainEnd).copied == 3, "the reclaim did not write a block of the chain");
  require(admitRestore(spill.cache, 5, lookup).granted(), "the restore was refused");
  const auto withinLimit = [&] {
    const KvSpillSnapshot snapshot = spill.cache.spillSnapshot();
    return snapshot.heldBytes == 300 && snapshot.committedBytes == 200 &&
           snapshot.heldBytes + snapshot.committedBytes <= snapshot.activeLimitBytes;
  };
  require(withinLimit(), "the commitment still counted a page whose copy the restore holds");
  spill.tier.complete();
  static_cast<void>(spill.cache.pollTransfers());
  require(withinLimit(), "active KV passed its limit once the restore landed");
  spill.cache.checkInvariants();
  lookup = {};
  spill.cache.endRequest(5);
  require(spill.budget->committedBytes() == 0, "the commitment was not returned");
}

// A writer that computes blocks another request is restoring keeps its own pages beside them
// (KvCache::insert): the copies those blocks are read from are not its to hold, before the restore
// lands, after it, and after the restorer ends.
void testAWriterBesideARestoreHoldsNoCopyOfIt() {
  Spilling spill;
  const std::vector<uint32_t> prompt = Spilling::prompt(1000, 4);
  spill.start(1, prompt, 4);
  require(spill.cache.writeThrough() == 4, "the pages were not written through");
  spill.tier.complete();
  require(spill.cache.pollTransfers(), "the writes did not land");
  spill.publishState(spill.block(1, 3));
  spill.cache.endRequest(1);
  spill.toDisk();
  // The restorer's restore stays in flight.
  spill.cache.beginRequest(2, KvMode::Resident);
  CacheLookup lookup = spill.cache.lookup(prompt, {});
  require(static_cast<bool>(lookup.state) && admitRestore(spill.cache, 2, lookup).granted() &&
              spill.cache.holdsActiveKvQuota(2),
          "the restorer did not hold the chain's copies");
  // The writer computes the chain again beside it.
  spill.cache.beginRequest(3, KvMode::Resident);
  spill.grow(3, prompt, 4);
  require(spill.cache.blockAt(3, 4 * KvCache::pageTokens) == spill.cache.blockAt(2, 4 * KvCache::pageTokens) &&
              !spill.cache.holdsActiveKvQuota(3),
          "a writer beside a restore held the copies it is restored from");
  spill.cache.checkInvariants();
  spill.tier.complete();
  require(spill.cache.pollTransfers() && !spill.cache.holdsActiveKvQuota(3),
          "a writer beside a restore held its copies once it landed");
  spill.cache.checkInvariants();
  lookup = {};
  spill.cache.endRequest(2);
  require(!spill.cache.holdsActiveKvQuota(3), "a writer held the copies once their restorer ended");
  spill.cache.checkInvariants();
  spill.cache.endRequest(3);
}

// A Spill start's commitment leaves room for the copies no request holds on the chain it restores,
// which it holds once it does: a commitment past what the limit leaves beside them is refused, a
// commitment of no page too when the limit cannot hold the copies alone.
void testACommitmentLeavesRoomForTheCopiesItsRestoreHolds() {
  Spilling spill;
  const std::vector<uint32_t> prompt = Spilling::prompt(1000, 4);
  spill.start(1, prompt, 4);
  require(spill.cache.writeThrough() == 4, "the pages were not written through");
  spill.tier.complete();
  require(spill.cache.pollTransfers(), "the writes did not land");
  spill.publishState(spill.block(1, 3));
  spill.cache.endRequest(1);
  const CacheLookup lookup = spill.cache.lookup(prompt, {});
  require(static_cast<bool>(lookup.state), "the chain's state was not found");
  const Cache::ChainCopies copies = spill.cache.chainCopies(lookup.state->kvBlock());
  require(copies.unheld >= 2 && spill.cache.spillSnapshot().heldBytes == 0, "the chain kept no copies unheld");
  spill.budget->setActiveLimitBytes(uint64_t{copies.unheld + 2} * 100);
  spill.cache.beginRequest(5, KvMode::Spill);
  require(!spill.cache.commitSpill(5, 3, copies) && spill.budget->committedBytes() == 0,
          "a commitment took the room of the copies its restore holds");
  require(spill.cache.commitSpill(5, 2, copies) && spill.budget->committedBytes() == 200,
          "a commitment that fits beside the copies was refused");
  spill.cache.endRequest(5);
  spill.budget->setActiveLimitBytes(uint64_t{copies.unheld - 1} * 100);
  spill.cache.beginRequest(6, KvMode::Spill);
  require(!spill.cache.commitSpill(6, 0, copies) && spill.cache.commitSpill(6, 0),
          "a commitment of no page held copies the limit cannot hold");
  spill.cache.endRequest(6);
}

// A start's probe may hold a chain whose first block's read failed since: nothing past that block
// matches any more, and the copies past it take no quota for the start, as a refreshed probe finds.
void testARestoreReadsAChainOnlyAsFarAsItMatches() {
  Spilling spill;
  const std::vector<uint32_t> prompt = Spilling::prompt(1000, 4);
  spill.start(1, prompt, 4);
  require(spill.cache.writeThrough() == 4, "the pages were not written through");
  spill.tier.complete();
  require(spill.cache.pollTransfers(), "the writes did not land");
  spill.publishState(spill.block(1, 3));
  spill.cache.endRequest(1);
  const CacheProbe probe = spill.cache.probe(prompt, {});
  const std::vector<uint64_t> chain(probe.restoredChain().begin(), probe.restoredChain().end());
  require(chain.size() == 4 && spill.cache.restoreTakesQuota(chain), "the chain's copies took no quota");
  // A lookup keeps the chain in the graph while its first block's read
  // fails.
  CacheLookup lookup = spill.cache.lookup(prompt, {});
  spill.cache.poisonCopy(chain.front());
  require(spill.cache.chainCopies(chain.back()).unheld == 3 &&
              !spill.cache.restoreTakesQuota(probe.restoredChain()),
          "a start's chain took quota for copies past a block that no longer matches");
  lookup = {};
}

// A failed write-through recommits its slot and owes the copy again; pages past it spill once it
// lands.
void testFailedWritesKeepTheirCommitment() {
  for (const bool everyWrite : {true, false}) {
    Spilling spill;
    // One write through at a time, for one of them to fail.
    if (!everyWrite)
      spill.tier.writeLimits = {~0u, 16, 1};
    spill.start(1, Spilling::prompt(1000, 6), 6);
    spill.budget->setLimitBytes(0);
    for (int round = 0; spill.cache.writeThrough(); ++round) {
      spill.tier.complete(!(everyWrite ? round == 0 : round == 1));
      static_cast<void>(spill.cache.pollTransfers());
      if (everyWrite && !round)
        require(spill.budget->committedBytes() == 600 && spill.budget->usedBytes() == 0,
                "the failed writes did not give their slots back to the commitment");
    }
    static_cast<void>(spill.cache.spillWritten(SpilledExtents::KeepRunway));
    const KvSpillSnapshot spilled = spill.cache.spillSnapshot();
    require(spilled.writeThroughPages == 6 && spilled.writeThroughFailures == (everyWrite ? 6u : 1u) &&
                spill.budget->committedBytes() == 0 && spilled.spilledPages == 4 &&
                std::ranges::all_of(spill.tier.draws,
                                    [](auto draw) { return draw == model::DiskBudget::Draw::Commitment; }),
            "a failed write's copy was not written again on its commitment, or held the pages past it back");
    spill.cache.checkInvariants();
    spill.cache.endRequest(1);
  }
}

// Spill pages past the commitment commit slots as they are written, within the active limit.
void testPagesPastTheCommitmentCommitTheirSlots() {
  Spilling spill;
  spill.budget->setLimitBytes(0);
  // The first request committed two of the four pages it published, the
  // second all four of its own.
  const std::vector<uint32_t> first = Spilling::prompt(1000, 4);
  spill.cache.beginRequest(1, KvMode::Spill);
  require(spill.cache.commitSpill(1, 2), "the first request's commitment was refused");
  spill.grow(1, first, 4);
  spill.start(2, Spilling::prompt(5000, 4), 4);
  // Active KV may hold the six committed slots and no more.
  spill.budget->setActiveLimitBytes(600);
  require(spill.cache.writeThrough() == 6 && spill.tier.writes.size() == 6 &&
              spill.budget->committedBytes() == 0 && spill.budget->usedBytes() == 600,
          "the first request's pages past its commitment held the second's committed pages back");
  spill.tier.complete();
  static_cast<void>(spill.cache.pollTransfers());
  static_cast<void>(spill.cache.spillWritten(SpilledExtents::KeepRunway));
  require(spill.spilled(1) == std::vector<bool>{false, true, false, false, false} &&
              spill.spilled(2) == std::vector<bool>{false, true, true, false, false},
          "a page without a copy spilled, or one with a copy did not");
  spill.budget->setActiveLimitBytes(6400);
  require(test::spillRound(spill.cache, spill.tier) == 2 &&
              spill.spilled(1) == std::vector<bool>{false, true, true, false, false} &&
              spill.budget->committedBytes() == 0 &&
              std::ranges::all_of(spill.tier.draws,
                                  [](auto draw) { return draw == model::DiskBudget::Draw::Commitment; }),
          "the pages past the commitment were not written on slots committed for them once the active "
          "limit had room");
  spill.cache.checkInvariants();
  spill.cache.endRequest(2);
  spill.cache.endRequest(1);
}

// A conversion whose history already has copies writes none of them again and moves nothing: its claim releases
// those pages at once, into free Index pages without an allocation (Cache::releasePages).
void testAConversionsHistoryWithCopiesIsReleasedAtOnce() {
  Spilling spill;
  const std::vector<uint32_t> prompt = Spilling::prompt(1000, 6);
  spill.start(1, prompt, 6);
  static_cast<void>(test::spillRound(spill.cache, spill.tier));
  spill.publishState(spill.block(1, 5));
  spill.cache.endRequest(1);
  // The only holder of the spilled chain moves it back to Full pages and
  // restores them whole, their copies kept.
  CacheLookup lookup = spill.cache.lookup(prompt, {});
  spill.cache.beginRequest(2);
  require(admitRestore(spill.cache, 2, lookup).granted() && spill.cache.spillSnapshot().unspills == 4,
          "the Resident request did not restore the spilled chain whole");
  spill.tier.complete();
  static_cast<void>(spill.cache.pollTransfers());
  spill.storage.growthBlocked = true;
  const uint32_t held = static_cast<uint32_t>(spill.cache.pageTable(2).pages.size());
  const uint64_t tokens = uint64_t{held + spill.pool.freePageCount() + 1} * KvCache::pageTokens;
  require(spill.cache.ensureTokens(2, tokens).failure == TokenAdmissionFailure::Denied,
          "the fixture's growth was not denied");
  const uint32_t writes = static_cast<uint32_t>(spill.tier.writes.size());
  const uint32_t allocations = spill.storage.allocationAttempts;
  const ReleaseRule every{.takesFrom = [](uint64_t) { return true; }};
  require(spill.cache.convertToSpill(2, 0) && spill.tier.writes.size() == writes &&
              spill.spilled(2) == std::vector<bool>(6, false) && spill.cache.releasablePages(2, every).clean == 4,
          "the conversion wrote its history's pages again, moved them, or left them no release's");
  require(spill.cache.releasePages(2, 4, true, every) == 4 &&
              spill.spilled(2) == std::vector<bool>{false, true, true, true, true, false} &&
              spill.storage.allocationAttempts == allocations && spill.cache.spillSnapshot().releasedPages == 4,
          "a release of the pages whose copies had landed did not move them at once, or allocated");
  require(spill.cache.ensureTokens(2, tokens).granted(),
          "the converted request did not grow into the pages its release freed");
  spill.cache.checkInvariants();
  lookup = {};
  spill.cache.endRequest(2);
}

// A page spills only once every holder spills and holds it past its dense history and window.
void testEveryHolderDecidesWhetherAPageSpills() {
  Spilling spill({2, 2, true});
  const std::vector<uint32_t> prompt = Spilling::prompt(1000, 8);
  spill.start(1, prompt, 8);
  spill.start(2, prompt, 5);
  spill.start(3, prompt, 3, KvMode::Resident);
  static_cast<void>(test::spillRound(spill.cache, spill.tier));
  require(spill.spilled(1) == std::vector<bool>{false, false, false, false, false, true, false, false, false},
          "a page spilled inside the dense history, a window, or beside a Resident holder");
  spill.cache.endRequest(3);
  spill.grow(2, Spilling::prompt(1000, 7), 7);
  static_cast<void>(test::spillRound(spill.cache, spill.tier));
  require(spill.spilled(1) == std::vector<bool>{false, false, true, true, true, true, false, false, false},
          "the pages did not spill once their Resident holder ended and the other's window moved on");
  spill.cache.checkInvariants();
  spill.cache.endRequest(2);
  spill.cache.endRequest(1);
}

// Without quota pressure a block is written once; one whose redundant copy
// quota gave up is written again when a Spill request holds it, and counted.
void testBlocksAreWrittenOnce() {
  Spilling spill;
  const std::vector<uint32_t> prompt = Spilling::prompt(1000, 6);
  spill.start(1, prompt, 6);
  for (int round = 0; round < 3; ++round)
    static_cast<void>(test::spillRound(spill.cache, spill.tier));
  require(spill.tier.writes.size() == 6 && spill.cache.spillSnapshot().rewrites == 0,
          "a block was written more than once");
  spill.cache.endRequest(1);
  spill.budget->setLimitBytes(400);
  spill.cache.keepDiskLimit();
  spill.budget->setLimitBytes(6400);
  spill.start(2, prompt, 6);
  static_cast<void>(test::spillRound(spill.cache, spill.tier));
  require(spill.tier.writes.size() == 8 && spill.cache.spillSnapshot().rewrites == 2,
          "the blocks whose copies went were not written again, or not counted");
  spill.cache.endRequest(2);
}

// A Spill request's owed copies count as returning Full pages while any of its copies is written.
void testOwedCopiesReturnWhileAnyIsWritten() {
  // A dense history of four pages; one write at a time.
  Spilling spill(CacheSpillPolicy{4, 1, true});
  spill.tier.writeLimits[static_cast<size_t>(WriteClass::Spill)] = 1;
  const std::vector<uint32_t> tokens = Spilling::prompt(1, 12);
  spill.start(1, tokens, 12);
  // Whether a claim of in-service work that lacks `pages` of the form beyond
  // the free ones waits for what lands and the copies owed (MemoryLedger::free).
  const auto waits = [&](uint32_t pages, kv::PageForm form = kv::PageForm::Full) {
    return test::freeFromCache(spill.cache, test::kInServiceGrowth, {.pages = pages, .form = form}).outcome ==
           FreeOutcome::Pending;
  };
  require(!waits(1), "a claim waited for copies no write had started");
  require(spill.cache.writeThrough() == 1, "the first copy was not written");
  // Seven of its pages spill once their copies land: past the dense history
  // and before the window. Three Full pages are free, four Index pages.
  require(spill.pool.freePageCount(kv::PageForm::Full) == 3 &&
              spill.pool.freePageCount(kv::PageForm::Index) == 4,
          "the pool did not hold the expected free pages");
  require(waits(7) && !waits(8), "a claim waited other than for the pages the copies owed behind the dense history's give back");
  require(!waits(1, kv::PageForm::Index), "a claim of Index pages waited for owed copies");
  spill.tier.complete();
  static_cast<void>(spill.cache.pollTransfers());
  spill.cache.endRequest(1);
  spill.cache.checkInvariants();
}

// A recomputed chain keeps its old copies; a Spill holder later owes new copies and spills only
// once they land.
void testRecomputedBlocksSpillToCopiesOfTheirPages() {
  Spilling spill;
  const std::vector<uint32_t> prompt = Spilling::prompt(1000, 6);
  spill.start(1, prompt, 6);
  static_cast<void>(test::spillRound(spill.cache, spill.tier));
  spill.publishState(spill.block(1, 5));
  spill.cache.endRequest(1);
  spill.toDisk();
  const size_t written = spill.tier.writes.size();
  spill.start(2, prompt, 6, KvMode::Resident);
  const uint64_t chainEnd = spill.block(2, 5);
  require(spill.tier.writes.size() == written && spill.cache.snapshot().kvTier.diskBlocks == 6 &&
              !spill.cache.chainCopies(chainEnd).copied,
          "a Resident request that computed a chain again wrote it, gave its copies up, or took them "
          "for copies of its pages");
  spill.cache.endRequest(2);
  spill.start(3, prompt, 6);
  require(spill.cache.writeThrough() == 6 && spill.cache.spillWritten(SpilledExtents::KeepRunway).granted() &&
              spill.spilled(3) == std::vector<bool>(7, false),
          "a Spill request did not write copies of its pages, or a page spilled to another's copy");
  spill.tier.complete();
  static_cast<void>(spill.cache.pollTransfers());
  require(spill.cache.spillWritten(SpilledExtents::KeepRunway).granted() &&
              spill.spilled(3) == std::vector<bool>{false, true, true, true, true, false, false} &&
              spill.cache.chainCopies(chainEnd).copied == 6 && spill.cache.spillSnapshot().rewrites == 6 &&
              spill.cache.snapshot().kvTier.diskBlocks == 6,
          "the pages did not spill to the copies that replaced the old ones");
  spill.cache.checkInvariants();
  spill.cache.endRequest(3);
}

// An unreadable copy matches nothing, and leaves with its block once the requests holding it end.
void testUnreadableCopyLeavesWithItsHolders() {
  Spilling spill;
  const std::vector<uint32_t> prompt = Spilling::prompt(1000, 6);
  spill.start(1, prompt, 6);
  static_cast<void>(test::spillRound(spill.cache, spill.tier));
  const uint64_t unreadable = spill.block(1, 2);
  spill.cache.poisonCopy(unreadable);
  spill.cache.poisonCopy(unreadable);
  require(spill.cache.lookup(prompt, {}).kvBoundary == 2 * KvCache::pageTokens &&
              spill.tier.slots == 6 && (*spill.cache.cutPageTable(1).sources)[2].block == unreadable,
          "an unreadable copy still matched, or left while its holder reads it");
  spill.cache.checkInvariants();
  spill.cache.endRequest(1);
  require(spill.tier.slots == 2 && spill.cache.snapshot().kvTier.diskBlocks == 2,
          "the unreadable block and those below it did not leave with their copies");
}

// A poisoned block leaves once nothing refers to it, its own write in flight included.
void testPoisonedBlockLeavesOnceItsWriteLands() {
  test::TestKvTier tier;
  tier.transferLimit = 8;
  CacheFixture fixture(&tier, true);
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  fixture.cache.publishCompositeState(fixture.blocks[3], std::make_shared<TieredState>(control), false);
  require(fixture.cache.persist(fixture.blocks[3]) == PersistStatus::Started && tier.writes.size() == 4,
          "the point's copies did not start");
  fixture.cache.poisonCopy(fixture.blocks[1]);
  fixture.cache.endRequest(1);
  tier.transfers[2]->ready = tier.transfers[3]->ready = true;
  static_cast<void>(fixture.cache.pollTransfers());
  require(fixture.cache.snapshot().pool.pagesPrefix == 2 && !fixture.cache.snapshot().stateCache.entries,
          "the subtree below the poisoned block did not leave once its writes landed");
  tier.complete();
  static_cast<void>(fixture.cache.pollTransfers());
  const CacheSnapshot landed = fixture.cache.snapshot();
  require(landed.pool.pagesPrefix == 1 && landed.kvTier.diskBlocks == 1,
          "the poisoned block did not leave with its page once its write landed");
  fixture.cache.checkInvariants();
}

// A windowed layout's cache, of a window of two pages and a window unit of
// two pages beside each block's base page, over pages of 100 bytes in
// extents of four: requests run the prompt's pages as commands do,
// publishing the blocks they commit, and states land at the blocks they
// name.
struct Windowed final {
  static constexpr uint32_t kWindowPages = 2, kUnitPages = 2, kBlockPages = 1 + kUnitPages;
  test::TestKvStorage storage{192, 100, 4};
  KvPool pool{storage, 4};
  engine::Cache cache;

  explicit Windowed(engine::KvTier *tier = nullptr)
      : cache(pool, tier, nullptr, std::nullopt, CacheWindowPolicy{kWindowPages, kUnitPages}) {}

  // `pages` pages of distinct tokens from `first`, and one token past them.
  static std::vector<uint32_t> prompt(uint32_t first, uint32_t pages) {
    std::vector<uint32_t> tokens(pages * KvCache::pageTokens + 1);
    std::iota(tokens.begin(), tokens.end(), first);
    return tokens;
  }
  // The request's command commits its pages up to `pages`.
  void run(uint64_t id, const std::vector<uint32_t> &tokens, uint32_t pages) {
    require(admitTokens(cache, id, pages * KvCache::pageTokens + 1).granted(), "windowed KV was refused");
    cache.publishCommittedBlocks(id, tokens, pages * KvCache::pageTokens, {});
  }
  // The same a page a command, each cutting the lane's tables first, as a
  // lane runs: its window lets go of the units it passed.
  void step(uint64_t id, const std::vector<uint32_t> &tokens, uint32_t pages) {
    for (uint32_t page = static_cast<uint32_t>(cache.pageTable(id).pages.size() ? cache.pageTable(id).pages.size() : 1);
         page <= pages; ++page) {
      static_cast<void>(cache.cutPageTable(id));
      run(id, tokens, page);
    }
  }
  // A state at the request's block `pages`, which it returns.
  uint64_t publish(uint64_t id, uint32_t pages, bool checkpoint = false) {
    const uint64_t block = cache.blockAt(id, pages * KvCache::pageTokens);
    cache.publishCompositeState(block, std::make_shared<TestState>(100), checkpoint, id);
    return block;
  }
  // Of these states' blocks, those that hold a point a conversation still
  // resumes from (Cache::newestPoint).
  [[nodiscard]] uint32_t newestPoints(std::span<const uint64_t> blocks) const {
    return static_cast<uint32_t>(std::ranges::count_if(blocks, [&](uint64_t block) { return cache.newestPoint(block); }));
  }
};

void testAnEvictedStopNoLongerEndsTheHistorySearch() {
  Windowed w;
  auto &cache = w.cache;
  cache.checkKeptAnswers(true);
  const auto prompt = Windowed::prompt(2000, 14);
  cache.beginRequest(1);
  for (uint32_t page = 2; page <= 14; page += 2) {
    w.step(1, prompt, page);
    w.publish(1, page, page == 8);
  }
  cache.endRequest(1);
  cache.beginRequest(2);
  auto lookup = cache.lookup(std::span(prompt).first(4 * KvCache::pageTokens + 1), {});
  require(lookup.state && admitRestore(cache, 2, lookup).granted(), "the second point did not restore");
  auto use = cache.useState(lookup.state->kvBlock());
  lookup = {};
  // Refresh the first point and queue a request that needs it.
  const auto first = std::span(prompt).first(2 * KvCache::pageTokens + 1);
  static_cast<void>(cache.lookup(first, {}));
  const auto probe = cache.probe(first, {});
  cache.setWantedChains({probe.restoredChain()});
  const ClaimSpec start{.cls = ClaimClass::Start, .requestId = 3, .timing = NeedTiming::Immediate};
  MemoryLedger ledger;
  ledger.addSource(cache);
  // The checkpoint at eight saw stops at six and four. Once six is
  // gone, a walk through eight must also revisit the answer at two.
  constexpr uint64_t need = 2400;
  require(ledger.available(start, {.bytes = need, .afterStart = true}, 0, MemoryPressure::Warning) == need,
          "the windowed history could not supply the start");
  cache.setWantedChains({});
  use.reset();
  cache.endRequest(2);
  cache.checkInvariants();
}

// A publication to the SSD makes room for its write before it pins its tail (KvCache::DeferredReleases): the state
// it gives up for that room leaves the last pin of a block the new state pins a moment later, and the block keeps
// its unit through the publication; the block only the state given up held gives its unit up at the end.
void testARoomMadeForAWriteKeepsTheUnitsTheNewTailPins() {
  test::TestKvTier tier(false, 200);
  tier.capacity = 16;
  Windowed windowed(&tier);
  engine::Cache &cache = windowed.cache;
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  control->capacity = 1;
  const std::vector<uint32_t> prompt = Windowed::prompt(8100, 6);
  cache.beginRequest(1);
  windowed.step(1, prompt, 3);
  cache.publishCompositeState(cache.blockAt(1, 3 * KvCache::pageTokens), std::make_shared<TieredState>(control), false,
                              1);
  require(test::freeFromCache(cache, test::kInServiceGrowth, {.stateBuffers = 1}).outcome == FreeOutcome::Met &&
              control->slots == 1 && cache.pollTransfers() && cache.snapshot().stateCache.bytes == 0 &&
              cache.snapshot().stateCache.diskBytes == 100 && cache.snapshot().window->windowUnits == 2,
          "fixture: the state did not go to the SSD alone, its tail's units held");
  windowed.step(1, prompt, 4);
  const StateWriter write = [&](std::function<void()>) { return writeState(control); };
  require(cache.publishStateToDisk(cache.blockAt(1, 4 * KvCache::pageTokens), write, false, 1),
          "the publication was refused");
  require(cache.snapshot().stateCache.entries == 1 && cache.snapshot().window->windowUnits == 2,
          "the room made for the write took a unit the new tail pins, or kept one nothing holds");
  cache.checkInvariants();
  cache.endRequest(1);
}

// A writer that computes cached blocks again keeps its own pages, which its window reads, and the blocks take them,
// as K/V another command computed can differ in its last bits; whoever held the blocks' pages before keeps those
// until it lets them go. With no state's tail on them the blocks keep their base pages alone.
void testWritersKeepTheirPages() {
  Windowed windowed;
  engine::Cache &cache = windowed.cache;
  const std::vector<uint32_t> prompt = Windowed::prompt(9000, 12);
  cache.beginRequest(1);
  windowed.run(1, prompt, 8);
  const std::vector<uint32_t> first(cache.pageTable(1).pages.begin(), cache.pageTable(1).pages.end());
  cache.beginRequest(2);
  require(admitTokens(cache, 2, 8 * KvCache::pageTokens + 1).granted(), "the second request was refused");
  const std::vector<uint32_t> own(cache.pageTable(2).pages.begin(), cache.pageTable(2).pages.end());
  require(cache.publishCommittedBlocks(2, prompt, 8 * KvCache::pageTokens, {}) == 0 &&
              std::ranges::equal(cache.pageTable(2).pages, own) && std::ranges::equal(cache.pageTable(1).pages, first) &&
              cache.blockAt(2, 8 * KvCache::pageTokens) == cache.blockAt(1, 8 * KvCache::pageTokens) &&
              cache.snapshot().window->upgrades == 8,
          "a writer moved onto the pages of the blocks it computed again, or they kept theirs");
  cache.checkInvariants();
  cache.endRequest(1);
  cache.endRequest(2);
  const CacheSnapshot idle = cache.snapshot();
  require(idle.pool.pagesPrefix == 8 && idle.pool.pagesActive == 0 && idle.pool.pagesFree == idle.pool.pagesAllocated - 8,
          "the blocks did not keep the writer's base pages alone");
  cache.checkInvariants();
}

// Leave the start one page short for the restore and its first work.
// A retry must not read the same tail into fresh pages over and over.
void checkWindowReadAdmission(Windowed &windowed, const test::TestKvTier &tier,
                              uint64_t id, const CacheLookup &lookup, uint32_t restorePages) {
  auto &cache = windowed.cache;
  const uint32_t limit = 16;
  const auto budget = std::exchange(windowed.storage.budgetPages, limit);
  const uint32_t free = limit - cache.snapshot().pool.pagesPrefix;
  const uint32_t before = tier.restores;
  for (uint32_t rows : {1u, KvCache::pageTokens, KvCache::pageTokens + 1}) {
    const uint32_t workPages = (rows > KvCache::pageTokens ? 2u : 1u) * Windowed::kBlockPages;
    const uint32_t held = free - restorePages - workPages + 1;
    const auto denied = cache.restoreRequest(id, lookup, {held, 0}, lookup.resumeBoundary() + rows);
    require(!denied.granted() && denied.additionalPages == restorePages + workPages &&
                denied.keptPages[0] == held + restorePages + workPages && tier.restores == before &&
                cache.kvRestoreStatus(id) == KvRestoreStatus::None && cache.pageTable(id).pages.empty(),
            "a refused start launched a window read or lost its first work's page claim");
    cache.checkInvariants();
  }
  windowed.storage.budgetPages = budget;
}

// A windowed block's window unit lives while a state's tail holds it: a request's growth takes a base page and a
// window unit a block, its tables name them by logical page, a published block owns its base page, and its unit
// only within a state's tail; a request that resumes holds the units of the tail alone; a demotion writes the parts
// of its copy a block holds, a base part of 100 bytes and a window part of 200, which the disk counts, and a restore
// reads back what each block then holds, its window part for the tail alone.
void testWindowUnitsGoWithTheirBlocks() {
  test::TestKvTier tier(false, 200);
  tier.capacity = 16;
  tier.transferLimit = 8;
  Windowed windowed(&tier);
  engine::Cache &cache = windowed.cache;
  const std::vector<uint32_t> prompt = Windowed::prompt(4000, 3);
  cache.beginRequest(1);
  windowed.run(1, prompt, 3);
  const PageTableState table = cache.pageTable(1);
  std::vector<uint32_t> held(table.pages.begin(), table.pages.end());
  for (const std::vector<uint32_t> &window : table.windows)
    held.insert(held.end(), window.begin(), window.end());
  std::ranges::sort(held);
  require(table.windows.size() == Windowed::kUnitPages &&
              std::ranges::all_of(table.windows, [&](const auto &window) { return window.size() == 4; }) &&
              std::ranges::adjacent_find(held) == held.end() &&
              cache.snapshot().pool.pagesActive == 4 * Windowed::kBlockPages,
          "a request's growth did not take a base page and a window unit of its own a block");
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  cache.publishCompositeState(cache.blockAt(1, 3 * KvCache::pageTokens), std::make_shared<TieredState>(control),
                              false, 1);
  const std::vector<uint32_t> base(table.pages.begin(), table.pages.begin() + 3);
  const std::vector<std::vector<uint32_t>> windows{{table.windows[0].begin(), table.windows[0].begin() + 3},
                                                   {table.windows[1].begin(), table.windows[1].begin() + 3}};
  cache.endRequest(1);
  // Three base pages, and the units of the tail's two blocks.
  require(cache.snapshot().pool.pagesPrefix == 3 + 2 * Windowed::kUnitPages && cache.snapshot().window->windowUnits == 2,
          "the cache does not hold every block's base page and the units of the state's tail alone");
  cache.checkInvariants();
  // A request that resumes at the state holds each block's base page, the
  // writer's, and the units of the state's tail, none before it.
  {
    cache.beginRequest(3);
    CacheLookup resident = cache.lookup(prompt, {});
    require(resident.state && admitRestore(cache, 3, resident).granted(), "the resident chain did not restore");
    const PageTableState again = cache.pageTable(3);
    bool tail = true;
    for (uint32_t unit = 0; unit < Windowed::kUnitPages; ++unit)
      tail = tail && again.windows[unit][0] == kv::kAbsentPage && again.windows[unit][1] == windows[unit][1] &&
             again.windows[unit][2] == windows[unit][2];
    require(std::ranges::equal(again.pages, base) && tail && tier.restores == 0,
            "a resumed request does not hold the units of its state's tail alone, those its writer computed");
    resident = {};
    cache.endRequest(3);
  }
  // Everything leaves memory, each block written from the pages it holds.
  require(test::stateStep(cache).gave() && cache.pollTransfers(), "the state was not written to the SSD");
  for (bool landed = true; landed;) {
    const FreeResult step = test::releaseStep(cache);
    tier.complete();
    landed = cache.pollTransfers() || step.gave();
  }
  std::vector<size_t> written;
  for (const std::vector<uint32_t> &pages : tier.blocks)
    written.push_back(pages.size());
  std::ranges::sort(written);
  require(tier.demotions == 3 && written == std::vector<size_t>{1, Windowed::kBlockPages, Windowed::kBlockPages} &&
              cache.snapshot().pool.pagesPrefix == 0,
          "a demotion did not write the pages its block holds, or the pages stayed (" +
              std::to_string(tier.demotions) + " demotions, " + std::to_string(cache.snapshot().pool.pagesPrefix) +
              " cached pages)");
  require(std::ranges::count_if(tier.writes, [](const auto &write) { return write.parts == 3; }) == 2 &&
              std::ranges::count_if(tier.writes, [](const auto &write) { return write.parts == 1; }) == 1 &&
              cache.snapshot().kvTier.diskBlocks == 3 && cache.snapshot().kvTier.diskBytes == 100 + 2 * 300,
          "a demotion did not write the parts its block holds, or the disk does not count them");
  cache.checkInvariants();
  // A restore takes each block's base page, and its tail's units, and reads
  // them back.
  tier.blocks.clear();
  cache.beginRequest(2);
  CacheLookup lookup = cache.lookup(prompt, {});
  checkWindowReadAdmission(windowed, tier, 2, lookup, 3 + 2 * Windowed::kUnitPages);
  require(lookup.state && lookup.resumeBoundary() == 3 * KvCache::pageTokens && admitRestore(cache, 2, lookup).granted(),
          "the chain did not restore");
  const PageTableState restored = cache.pageTable(2);
  require(tier.blocks.size() == 3 && tier.blocks[0].size() == 1 && tier.blocks[1].size() == Windowed::kBlockPages &&
              restored.windows.size() == Windowed::kUnitPages && restored.windows[1].size() == 3 &&
              restored.windows[1][0] == kv::kAbsentPage &&
              tier.blocks[2] == std::vector<uint32_t>{restored.pages[2], restored.windows[0][2], restored.windows[1][2]} &&
              cache.snapshot().pool.pagesActive == 3 + 2 * Windowed::kUnitPages &&
              tier.restoredParts == std::vector<kv::Components>{1, 3, 3},
          "a restore did not take and read each block's base page and its tail's units (" +
              std::to_string(tier.blocks.size()) + " reads, " + std::to_string(cache.snapshot().pool.pagesActive) +
              " pages held)");
  tier.complete();
  static_cast<void>(cache.pollTransfers());
  static_cast<void>(cache.cutPageTable(2));
  cache.checkInvariants();
  lookup = {};
  cache.endRequest(2);
  cache.checkInvariants();
}

// A state's tail, the two blocks that end at its block, counts on each of them: adjacent states share theirs, a
// state that goes takes its count with it, and a resume at a state finds every block of its chain.
void testStateTailsCountOnTheirBlocks() {
  Windowed windowed;
  engine::Cache &cache = windowed.cache;
  const std::vector<uint32_t> prompt = Windowed::prompt(6000, 8);
  cache.beginRequest(1);
  windowed.run(1, prompt, 8);
  const uint64_t earlier = windowed.publish(1, 4);
  windowed.publish(1, 5);
  require(cache.snapshot().window->pinnedBlocks == 3, "adjacent states did not share their tails");
  cache.endRequest(1);
  cache.checkInvariants();
  cache.invalidateState(earlier);
  require(cache.snapshot().window->pinnedBlocks == 2, "a state that went kept its tail's count");
  cache.beginRequest(2);
  CacheLookup resume = cache.lookup(prompt, {});
  require(resume.state && resume.resumeBoundary() == 5 * KvCache::pageTokens &&
              admitRestore(cache, 2, resume).granted() && cache.pageTable(2).pages.size() == 5,
          "a resume at the later state did not find its chain");
  static_cast<void>(cache.cutPageTable(2));
  cache.checkInvariants();
  resume = {};
  cache.endRequest(2);
}

// A unit lives while a lane's window or a state's tail holds it. A lane lets go of a block's unit at the cut that
// passes it, its table entry absent; a block keeps only its base page until a state's tail holds it; a writer that
// computes blocks again gives them its base pages and keeps its units; and once no lane and no state holds a unit,
// it is free.
void testAUnitLeavesWhenNoLaneOrPointHoldsIt() {
  Windowed windowed;
  engine::Cache &cache = windowed.cache;
  constexpr uint32_t kUnit = Windowed::kUnitPages;
  const std::vector<uint32_t> prompt = Windowed::prompt(5000, 12);
  cache.beginRequest(1);
  windowed.run(1, prompt, 3);
  require(cache.snapshot().pool.pagesActive == 4 * Windowed::kBlockPages && cache.snapshot().pool.pagesPrefix == 3 &&
              cache.snapshot().window->windowUnits == 0,
          "a lane's growth did not hold its blocks' units, or a published block took one with no state's tail on it");
  static_cast<void>(cache.cutPageTable(1));
  require(cache.pageTable(1).windows[0][0] == kv::kAbsentPage && cache.pageTable(1).windows[0][1] != kv::kAbsentPage &&
              cache.snapshot().pool.pagesActive == 4 * Windowed::kBlockPages - kUnit,
          "the cut did not let go of the unit of the one block the window passed");
  windowed.run(1, prompt, 8);
  static_cast<void>(cache.cutPageTable(1));
  // Nine base pages, and the units of the window's two blocks and the open page's.
  require(cache.snapshot().pool.pagesActive == 9 + 3 * kUnit, "the lane holds the units of other blocks than its window's");
  const uint64_t state = windowed.publish(1, 8);
  require(cache.snapshot().window->windowUnits == 2 && cache.snapshot().pool.pagesPrefix == 8 + 2 * kUnit,
          "a state's tail did not give its two blocks their units");
  cache.beginRequest(2);
  windowed.run(2, prompt, 3);
  require(cache.snapshot().window->upgrades == 3 && cache.snapshot().window->windowUnits == 2,
          "a writer that computed blocks again gave them units no state's tail holds");
  cache.endRequest(2);
  cache.endRequest(1);
  CacheSnapshot idle = cache.snapshot();
  require(idle.pool.pagesActive == 0 && idle.pool.pagesPrefix == 8 + 2 * kUnit &&
              idle.pool.pagesFree == idle.pool.pagesAllocated - idle.pool.pagesPrefix,
          "the lanes' units did not leave with them, or the tail's stayed short");
  cache.checkInvariants();
  cache.invalidateState(state);
  idle = cache.snapshot();
  require(idle.window->windowUnits == 0 && idle.pool.pagesPrefix == 8 && idle.pool.pagesFree == idle.pool.pagesAllocated - 8,
          "the units of a state's tail did not go free with the state");
  cache.checkInvariants();
}

// A lane lets go of the units its window passed before its growth takes the next command's blocks, as a prefill
// grows for its next chunk before the cut that chunk reads: it holds at most the units of its window's blocks, its
// open page's and its new blocks', the floor the memory plan counts (kvWindowFloorBlocks), never the last
// command's beside the next's.
void testALaneLetsGoOfThePassedUnitsBeforeItGrows() {
  Windowed windowed;
  engine::Cache &cache = windowed.cache;
  constexpr uint32_t kCommand = 4, kFloorBlocks = Windowed::kWindowPages + kCommand + 1;
  const std::vector<uint32_t> prompt = Windowed::prompt(5600, 3 * kCommand);
  cache.beginRequest(1);
  for (uint32_t pages = kCommand; pages <= 3 * kCommand; pages += kCommand) {
    require(admitTokens(cache, 1, pages * KvCache::pageTokens + 1).granted(), "windowed KV was refused");
    const uint32_t held = cache.snapshot().pool.pagesActive;
    const uint32_t floor = pages + 1 + std::min(pages + 1, kFloorBlocks) * Windowed::kUnitPages;
    require(held == floor, "a lane grown to " + std::to_string(pages + 1) + " pages held " + std::to_string(held) +
                               " of them, past the floor's " + std::to_string(floor));
    static_cast<void>(cache.cutPageTable(1));
    cache.publishCommittedBlocks(1, prompt, pages * KvCache::pageTokens, {});
  }
  cache.checkInvariants();
  cache.endRequest(1);
  cache.checkInvariants();
}

// Two lanes that write the same blocks at once, as two requests of one prompt
// do, share them, the later writer's base pages taking the blocks over. The
// first lane then holds those blocks' units for its tail only through the
// pins of its states, so retiring its checkpoint, as publishing the next
// state does first (Engine::publishStateBoundary), leaves that state's tail
// without them. Held through the publication (Cache::TailHold), the tail
// keeps them and the state is published; a hold that ends unpublished gives
// them up.
void testATailHeldThroughItsPublicationKeepsTheUnitsOfBlocksAnotherWriterTookOver() {
  for (const int run : {0, 1, 2}) {
    const bool held = run > 0, published = run == 1;
    Windowed windowed;
    engine::Cache &cache = windowed.cache;
    const std::vector<uint32_t> prompt = Windowed::prompt(9000, 10);
    cache.beginRequest(1);
    windowed.step(1, prompt, 4);
    const StateCheckpoint point = cache.checkpointState(windowed.publish(1, 4, true));
    cache.beginRequest(2);
    windowed.step(2, prompt, 4);
    windowed.step(1, prompt, 5);
    const uint64_t five = cache.blockAt(1, 5 * KvCache::pageTokens);
    require(cache.snapshot().window->upgrades == 4 && cache.stateTailPresent(five, 1),
            "fixture: the second writer did not take the blocks over, or the first lane's tail was absent");
    {
      std::optional<engine::Cache::TailHold> hold;
      if (held)
        require(static_cast<bool>(hold.emplace(cache, five, 1)), "a present tail was not held");
      require(cache.retireCheckpointState(point) && cache.stateTailPresent(five, 1) == held,
              held ? "the retired checkpoint took units of a held tail"
                   : "the retired checkpoint's pins were not what held the first lane's tail");
      cache.checkInvariants();
      if (published)
        cache.publishCompositeState(five, std::make_shared<TestState>(100), true, 1);
    }
    const auto window = *cache.snapshot().window;
    require(published ? cache.stateTailPresent(five) && cache.snapshot().stateCache.entries == 1
                      : window.windowUnits == 0 && cache.snapshot().stateCache.entries == 0,
            published ? "the state published through a hold did not keep its tail"
                      : "a hold that ended unpublished kept units");
    require(window.refusedStates == (held ? 0u : 1u), "a held tail's state was refused");
    cache.checkInvariants();
    cache.endRequest(2);
    cache.endRequest(1);
    cache.checkInvariants();
  }
}

// A state is published only where each block of its tail holds its unit or takes it, in the same step, from a lane
// that holds the block's base page with the unit's pages in its tables. A tail the lane's window passed is refused,
// counted, and attaches nothing; a publication to the SSD that starts no write attaches nothing either. Two lanes
// that hold a block, its writer and a lane that resumed onto it, hold the same unit, which the block takes again
// once the state that held it went.
void testStatesNeedTheUnitsOfTheirTail() {
  test::TestKvTier tier(false, 200);
  tier.capacity = 16;
  Windowed windowed(&tier);
  engine::Cache &cache = windowed.cache;
  const std::vector<uint32_t> prompt = Windowed::prompt(7000, 8);
  cache.beginRequest(1);
  windowed.run(1, prompt, 6);
  static_cast<void>(cache.cutPageTable(1));
  const uint64_t passed = cache.blockAt(1, 3 * KvCache::pageTokens), newest = cache.blockAt(1, 6 * KvCache::pageTokens);
  require(!cache.stateTailPresent(passed, 1) && cache.stateTailPresent(newest, 1) && !cache.stateTailPresent(newest) &&
              cache.snapshot().window->refusedStates == 2,
          "a tail the window passed was taken for present, or the window's for absent, or one without its lane");
  rejects([&] { cache.publishCompositeState(passed, std::make_shared<TestState>(100), false, 1); },
          "tail holds a block without its window unit", "a state was published on a tail without its units");
  rejects([&] { cache.publishCompositeState(newest, std::make_shared<TestState>(100), false); },
          "tail holds a block without its window unit", "a windowed state was published without its lane");
  require(!cache.publishStateToDisk(newest, [](std::function<void()>) { return std::unique_ptr<StateOffload>{}; },
                                    false, 1) &&
              cache.snapshot().window->windowUnits == 0 && cache.snapshot().stateCache.entries == 0,
          "a publication that wrote nothing attached a unit, or published a state");
  cache.checkInvariants();
  cache.checkInvariants();
  windowed.publish(1, 6);
  require(cache.snapshot().window->windowUnits == 2, "the state's tail did not take the lane's units");
  cache.beginRequest(2);
  {
    CacheLookup resume = cache.lookup(std::span<const uint32_t>(prompt).first(6 * KvCache::pageTokens + 1), {});
    require(resume.state && resume.resumeBoundary() == 6 * KvCache::pageTokens && admitRestore(cache, 2, resume).granted(),
            "fixture: the second lane did not resume at the state");
  }
  cache.invalidateState(newest);
  const PageTableState writer = cache.pageTable(1), resumed = cache.pageTable(2);
  require(cache.snapshot().window->windowUnits == 0 && resumed.windows[0][4] == writer.windows[0][4] &&
              resumed.windows[1][5] == writer.windows[1][5],
          "the lane that resumed onto the blocks does not hold the units their writer does, or the blocks kept theirs");
  cache.checkInvariants();
  windowed.publish(1, 6);
  require(cache.snapshot().window->windowUnits == 2 && cache.pageTable(2).windows[0][5] == cache.pageTable(1).windows[0][5],
          "the blocks did not take back the unit both lanes hold");
  cache.checkInvariants();
  cache.endRequest(2);
  cache.endRequest(1);
  cache.checkInvariants();
}

// Two superseded states whose tails share a block, which neither frees alone, and below them a state a request went on
// from to the newest (a finished request's last point alone supersedes nothing). The history's states take no write,
// so both leave as history with no write: a need of pages is offered both, counts the shared unit once, at the
// second, takes each, the first giving its own unit, and frees exactly what it counted; the newer states and every
// block's base page stay.
void testHistoryThatSharesAUnitLeavesTogether() {
  test::TestKvTier tier(false, 200);
  tier.capacity = 16;
  Windowed windowed(&tier);
  engine::Cache &cache = windowed.cache;
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  const std::vector<uint32_t> prompt = Windowed::prompt(9000, 7);
  cache.beginRequest(1);
  windowed.run(1, prompt, 7);
  for (const uint32_t pages : {2u, 3u, 6u, 7u}) {
    const std::shared_ptr<const CompositeState> state =
        pages < 6 ? std::shared_ptr<const CompositeState>(std::make_shared<TestState>(100))
                  : std::make_shared<TieredState>(control);
    cache.publishCompositeState(cache.blockAt(1, pages * KvCache::pageTokens), state, false, 1);
  }
  cache.endRequest(1);
  require(cache.snapshot().window->windowUnits == 6 && cache.snapshot().stateCache.entries == 4,
          "fixture: the four tails do not hold six blocks' units");
  const uint32_t freeBefore = windowed.pool.freePageCount(kv::PageForm::Full);
  const VictimQuery query = test::query(test::kInServiceGrowth, {.pages = 8});
  const std::optional<engine::Victim> unit = cache.peek(query, nullptr);
  require(unit && unit->pages == 3 * Windowed::kUnitPages && !unit->write,
          "the shared unit was not counted once, beside each state's own (" +
              std::to_string(unit ? unit->pages : 0) + " pages counted)");
  uint32_t freed = 0;
  for (std::optional<engine::Victim> each = unit; each && !each->write; each = cache.peek(query, nullptr)) {
    const FreeResult taken = cache.take(query, *each);
    require(taken.gave(), "a unit offered gave nothing at its take");
    freed += taken.pages;
  }
  require(freed == 3 * Windowed::kUnitPages &&
              windowed.pool.freePageCount(kv::PageForm::Full) == freeBefore + 3 * Windowed::kUnitPages &&
              cache.snapshot().stateCache.entries == 2,
          "the walk did not free what it counted of the history's tails (" + std::to_string(freed) + " pages)");
  const CacheLookup newest = cache.lookup(prompt, {});
  require(newest.state && newest.resumeBoundary() == 7 * KvCache::pageTokens &&
              newest.kvBoundary == 7 * KvCache::pageTokens && cache.snapshot().pool.pagesPrefix == 7 + 3 * Windowed::kUnitPages,
          "the newest state, or a block's base page, left with the history");
  cache.checkInvariants();
}

// A shortfall in a windowed cache takes the units of the states' tails before any leaf goes: of a chain of eight
// blocks run a page a command, with a checkpoint at four and a state at eight, both tails' units held (16 pages)
// beside 8 free pages of a budget of 24, a request's five blocks (15 pages) take the checkpoint first, then the
// state, and every block's base page stays: the prefix stays cached for a recompute from its root.
void testFullShortfallsTakeTheTailsBeforeAnyLeafGoes() {
  Windowed windowed;
  windowed.storage.budgetPages = 24;
  engine::Cache &cache = windowed.cache;
  const std::vector<uint32_t> cached = Windowed::prompt(8000, 8);
  cache.beginRequest(1);
  windowed.step(1, cached, 4);
  windowed.publish(1, 4, true);
  windowed.step(1, cached, 8);
  windowed.publish(1, 8);
  cache.endRequest(1);
  require(cache.snapshot().pool.pagesPrefix == 8 + 4 * Windowed::kUnitPages && cache.snapshot().pool.pagesFree == 8,
          "fixture: the cache does not hold the base pages and the two tails' units beside 8 free pages (" +
              std::to_string(cache.snapshot().pool.pagesPrefix) + " cached, " +
              std::to_string(cache.snapshot().pool.pagesFree) + " free)");
  cache.beginRequest(2);
  const TokenAdmission refused = cache.ensureTokens(2, 5 * KvCache::pageTokens);
  require(!refused.granted(), "fixture: the shortfall was granted");
  while (cache.snapshot().stateCache.entries == 2)
    require(test::takeFirst(cache, test::kInServiceGrowth, {.pages = refused.additionalPages}).outcome ==
                FreeOutcome::Met,
            "the refusal took no state");
  require(cache.snapshot().stateCache.entries == 1 && cache.snapshot().stateCache.checkpointEntries == 0,
          "the checkpoint did not go first");
  require(admitTokens(cache, 2, 5 * KvCache::pageTokens).granted() && cache.snapshot().stateCache.entries == 0,
          "the shortfall was not met by the states' tails");
  const CacheLookup kept = cache.lookup(cached, {});
  require(kept.kvBoundary == 8 * KvCache::pageTokens && !kept.state, "a KV leaf went for a shortfall the tails met");
  cache.checkInvariants();
  cache.endRequest(2);
}

// A state the SSD keeps goes on holding its tail's units only while it is its conversation's newest: once a deeper
// state a request went on from superseded it, a shortfall lets it go before anything else, with its copy, and its
// tail's units free; the newer states and every block stay. (A finished request's last point alone supersedes
// nothing: the conversation goes on here from the state at eight to the one at nine.)
void testFullShortfallsTakeTheHistoryTheSsdKeeps() {
  test::TestKvTier tier(false, 200);
  tier.capacity = 16;
  Windowed windowed(&tier);
  windowed.storage.budgetPages = 28;
  engine::Cache &cache = windowed.cache;
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  const std::vector<uint32_t> cached = Windowed::prompt(8000, 9);
  cache.beginRequest(1);
  windowed.step(1, cached, 4);
  const uint64_t earlier = cache.blockAt(1, 4 * KvCache::pageTokens);
  cache.publishCompositeState(earlier, std::make_shared<TieredState>(control), false, 1);
  // A claim for a state's buffers writes it while it is the newest.
  require(test::freeFromCache(cache, test::kInServiceGrowth, {.stateBuffers = 1}).outcome == FreeOutcome::Met &&
              control->slots == 1 && cache.pollTransfers() && cache.snapshot().stateCache.diskBytes == 100,
          "fixture: the newest state was not written to the SSD");
  windowed.step(1, cached, 8);
  windowed.publish(1, 8);
  windowed.step(1, cached, 9);
  windowed.publish(1, 9);
  cache.endRequest(1);
  require(cache.snapshot().pool.pagesPrefix == 9 + 5 * Windowed::kUnitPages && cache.snapshot().pool.pagesFree == 5,
          "fixture: the history the SSD keeps did not hold its tail's units in memory (" +
              std::to_string(cache.snapshot().pool.pagesPrefix) + " cached pages, " +
              std::to_string(cache.snapshot().pool.pagesFree) + " free)");
  // Four blocks, twelve pages: the five free, the extent the budget still allows and the four the history's tail
  // holds.
  cache.beginRequest(2);
  require(admitTokens(cache, 2, 4 * KvCache::pageTokens).granted(), "the pages were refused");
  const auto states = cache.snapshot().stateCache;
  const CacheLookup newest = cache.lookup(cached, {});
  require(states.entries == 2 && states.diskBytes == 0 && control->slots == 0 && newest.state &&
              newest.resumeBoundary() == 9 * KvCache::pageTokens && newest.kvBoundary == 9 * KvCache::pageTokens,
          "history the SSD keeps kept its tail's units, or a newer state or a block went for them");
  cache.checkInvariants();
  cache.endRequest(2);
}

// A point sparse history keeps holds its tail's units only until its window parts land, written as transfers are
// polled (Cache::writeWindowsAhead): after that no claim takes an idle conversation's newest point for them. The
// fixture of testFullShortfallsTakeTheHistoryTheSsdKeeps, but its earlier point leaves memory as history, the
// chain's first point, which sparse history writes: a claim for a state's buffers takes it at no loss, before the
// newer states its leaving would lose, its write and its window parts' land, and the history stays on the SSD. Then
// the same four blocks, by a request's admission (a page need, which no walk writes for) or by a claim that cannot
// wait, find the units free: every newer state and block stays.
void testAKeptPointsLandedPartsCostNoNewerPoint() {
  for (const bool immediate : {false, true}) {
    test::TestKvTier tier(false, 200);
    tier.capacity = 16;
    Windowed windowed(&tier);
    windowed.storage.budgetPages = 28;
    engine::Cache &cache = windowed.cache;
    auto control = std::make_shared<TransferControl>();
    control->ready = true;
    const std::vector<uint32_t> cached = Windowed::prompt(8000, 9);
    cache.beginRequest(1);
    windowed.step(1, cached, 4);
    const uint64_t earlier = cache.blockAt(1, 4 * KvCache::pageTokens);
    cache.publishCompositeState(earlier, std::make_shared<TieredState>(control), false, 1);
    windowed.step(1, cached, 8);
    windowed.publish(1, 8);
    windowed.step(1, cached, 9);
    windowed.publish(1, 9);
    cache.endRequest(1);
    require(test::freeFromCache(cache, test::kInServiceGrowth, {.stateBuffers = 1}).outcome == FreeOutcome::Met &&
                control->slots == 1 && !cache.stateResident(earlier),
            "fixture: the history was not written as it left memory");
    for (int poll = 0; poll < 4; ++poll) {
      tier.complete();
      static_cast<void>(cache.pollTransfers());
    }
    require(cache.snapshot().stateCache.diskBytes == 100 && cache.snapshot().pool.pagesFree == 9,
            "fixture: the kept point's window parts did not land and free its tail's units (" +
                std::to_string(cache.snapshot().pool.pagesFree) + " free pages)");
    // The admission as the engine makes it, its claim for what it lacks one that waits, or one that cannot.
    cache.beginRequest(2);
    const ClaimSpec claim{.cls = ClaimClass::InService,
                          .reach = ReclaimClass::InUse,
                          .timing = immediate ? NeedTiming::Immediate : NeedTiming::CanWait};
    TokenAdmission admission = cache.ensureTokens(2, 4 * KvCache::pageTokens);
    for (int attempt = 0; attempt < 8 && !admission.granted(); ++attempt) {
      const uint32_t lacking = admission.additionalPages - std::min(admission.additionalPages, admission.availablePages);
      if (test::freeFromCache(cache, claim, {.pages = lacking, .form = admission.form}).outcome != FreeOutcome::Met)
        break;
      admission = cache.ensureTokens(2, 4 * KvCache::pageTokens);
    }
    require(admission.granted(), "the pages were refused");
    const auto states = cache.snapshot().stateCache;
    const CacheLookup newest = cache.lookup(cached, {});
    const CacheLookup back = cache.lookup(std::span<const uint32_t>(cached).first(4 * KvCache::pageTokens + 1), {});
    require(states.entries == 3 && states.diskBytes == 100 && newest.state &&
                newest.resumeBoundary() == 9 * KvCache::pageTokens && newest.kvBoundary == 9 * KvCache::pageTokens &&
                back.resumeBoundary() == 4 * KvCache::pageTokens,
            std::string(immediate ? "a claim that cannot wait" : "an admission") +
                " took a newer state or a block, or the kept history, for units the kept point's landing freed");
    cache.checkInvariants();
    cache.endRequest(2);
  }
}

// One state in sparse history leaves its window queued behind a single
// transfer. Polling a full tier must neither retry every block nor forget
// the remaining writes. The history must still resume once they land.
void testHistoryWaitsForWriteCapacity() {
  constexpr uint32_t window = 64;
  test::TestKvTier tier(false, 200);
  tier.capacity = 256;
  tier.transferLimit = 1;
  test::TestKvStorage storage{512, 100, 4};
  KvPool pool{storage, 4};
  engine::Cache cache(pool, &tier, nullptr, std::nullopt, CacheWindowPolicy{window, 2});
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  const auto prompt = Windowed::prompt(8000, 2 * window + 1);
  cache.beginRequest(1);
  require(admitTokens(cache, 1, prompt.size()).granted(), "history did not fit");
  for (const uint32_t n : {window, 2 * window, 2 * window + 1}) {
    const auto at = n * KvCache::pageTokens;
    cache.publishCommittedBlocks(1, prompt, at, {});
    const auto block = cache.blockAt(1, at);
    if (n == window)
      cache.publishCompositeState(block, std::make_shared<TieredState>(control), false, 1);
    else
      cache.publishCompositeState(block, std::make_shared<TestState>(100), false, 1);
  }
  cache.endRequest(1);
  require(test::freeFromCache(cache, test::kInServiceGrowth, {.stateBuffers = 1}).outcome == FreeOutcome::Met,
          "the oldest state did not leave RAM");
  static_cast<void>(cache.pollTransfers());
  require(tier.demotions == 1 && tier.inFlight() == 1, "the tier did not fill");
  const auto before = cache.reachVisits();
  const auto refused = cache.snapshot().kvTier.demotionsRefused;
  for (int i = 0; i < 256; ++i)
    static_cast<void>(cache.pollTransfers());
  const auto retries = cache.snapshot().kvTier.demotionsRefused - refused;
  require(!retries && cache.reachVisits() - before < window * 32,
          "full history queue retried " + std::to_string(retries) + " writes in " +
              std::to_string(cache.reachVisits() - before) + " visits");
  for (unsigned i = 0; i < window; ++i) {
    tier.complete();
    static_cast<void>(cache.pollTransfers());
  }
  const auto tokens = window * KvCache::pageTokens;
  require(tier.demotions == window && !tier.inFlight() &&
              cache.lookup(std::span<const uint32_t>(prompt).first(tokens + 1), {}).resumeBoundary() == tokens,
          "a write or a restore point was lost behind the busy writer");
  cache.checkInvariants();
}

// A conversation of one-page turns, each ending in a state, on the SSD or in RAM: the tails, closer than a window,
// hold every block's unit. Its lane runs on a page at a time at a memory limit, cut by cut as commands go: it takes
// the units of the states its later turns superseded, oldest first, and grows past what holding every unit allows,
// its newest state and every block kept, and no state behind it but its newest.
void testRefusedLanesTakeTheTailsBehindThem() {
  for (const bool ssd : {true, false}) {
    test::TestKvTier tier(false, 200);
    tier.capacity = 64;
    Windowed windowed(ssd ? &tier : nullptr);
    windowed.storage.budgetPages = 32;
    engine::Cache &cache = windowed.cache;
    auto control = std::make_shared<TransferControl>();
    control->ready = true;
    control->capacity = 64;
    const std::vector<uint32_t> prompt = Windowed::prompt(9000, 48);
    cache.beginRequest(1);
    const auto turn = [&](uint32_t pages) {
      static_cast<void>(cache.cutPageTable(1));
      if (!admitTokens(cache, 1, pages * KvCache::pageTokens + 1).granted())
        return false;
      cache.publishCommittedBlocks(1, prompt, pages * KvCache::pageTokens, {});
      const uint64_t block = cache.blockAt(1, pages * KvCache::pageTokens);
      if (!ssd)
        cache.publishCompositeState(block, std::make_shared<TestState>(100), false, 1);
      else {
        cache.publishCompositeState(block, std::make_shared<TieredState>(control), false, 1);
        require(test::freeFromCache(cache, test::kInServiceGrowth, {.stateBuffers = 1}).outcome == FreeOutcome::Met &&
                    cache.pollTransfers() && cache.snapshot().stateCache.bytes == 0,
                "a turn's state was not written to the SSD");
      }
      cache.checkInvariants();
      return true;
    };
    uint32_t pages = 0;
    while (pages < 4 && turn(pages + 1))
      ++pages;
    require(pages == 4 && cache.snapshot().stateCache.entries == 4, "a state left with memory to spare");
    while (pages < 47 && turn(pages + 1))
      ++pages;
    // Holding every block's unit, 32 pages hold 10 blocks; holding the
    // units of its window and of its two newest states' tails, 22 or more.
    const auto whole = std::span<const uint32_t>(prompt).first(pages * KvCache::pageTokens + 1);
    const CacheLookup newest = cache.lookup(whole, {});
    require(pages >= 22 && newest.state && newest.resumeBoundary() == pages * KvCache::pageTokens &&
                newest.kvBoundary == pages * KvCache::pageTokens && cache.snapshot().stateCache.entries <= 2,
            std::string(ssd ? "with" : "without") + " an SSD cache the lane reached " + std::to_string(pages) +
                " pages, " + std::to_string(cache.snapshot().stateCache.entries) +
                " states behind it: it did not take the tails behind it, or lost its newest state or a block");
    cache.checkInvariants();
    cache.endRequest(1);
  }
}

// A client whose prompt does not only grow at its end (retrieved text or a reminder in the last message alone, tools
// rendered before the last turn). Each turn leaves the conversation's chain at a new page: a state where it left
// (the junction the next turn publishes) and, on the page it left by, the turn's own replay point, which nothing
// ever goes on from. The replay points are never superseded: each is what a return to its turn resumes at. A
// junction is history once the conversation went on past it twice (a finished turn's replay point beside it
// supersedes nothing). Eleven such turns, then the conversation's lane runs on at the memory limit a command at a
// time: it reaches its 39 pages, which the memory holds only once it takes back units those states' tails hold on
// the blocks its window has passed (#842), the history first, as many as it lacks and never the head-most state's
// on its chain. Without an SSD cache it gives the replay points up; with one it demotes them, each still a point,
// its window K/V on the SSD.
void laneTakesBackTheTailsOfTurnsThatLeftItsChain(bool ssd) {
  constexpr uint32_t kTurns = 12;
  test::TestKvTier tier(false, 200);
  tier.capacity = 128;
  tier.transferLimit = 16;
  Windowed windowed(ssd ? &tier : nullptr);
  engine::Cache &cache = windowed.cache;
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  control->capacity = 64;
  const auto publish = [&](uint64_t id, uint32_t pages) {
    cache.publishCompositeState(cache.blockAt(id, pages * KvCache::pageTokens),
                                ssd ? std::shared_ptr<const CompositeState>(std::make_shared<TieredState>(control))
                                    : std::make_shared<TestState>(100),
                                false, id);
  };
  const std::vector<uint32_t> chain = Windowed::prompt(8000, 40);
  for (uint32_t turn = 1; turn <= kTurns; ++turn) {
    std::vector<uint32_t> prompt(chain.begin(), chain.begin() + turn * KvCache::pageTokens);
    for (uint32_t token = 0; token <= KvCache::pageTokens; ++token)
      prompt.push_back(70'000 + turn * 100 + token);
    cache.beginRequest(turn);
    if (turn > 1) {
      CacheLookup lookup = cache.lookup(prompt, {});
      require(lookup.state && lookup.resumeBoundary() == (turn - 1) * KvCache::pageTokens &&
                  admitRestore(cache, turn, lookup).granted(),
              "fixture: a turn did not resume where the turn before it left the chain");
    }
    windowed.run(turn, prompt, turn);
    publish(turn, turn);
    if (turn < kTurns) {
      windowed.run(turn, prompt, turn + 1);
      publish(turn, turn + 1);
    }
    cache.endRequest(turn);
  }
  cache.beginRequest(100);
  CacheLookup lookup = cache.lookup(chain, {});
  require(lookup.state && lookup.resumeBoundary() == kTurns * KvCache::pageTokens &&
              admitRestore(cache, 100, lookup).granted(),
          "fixture: the lane did not resume at the chain's newest state");
  lookup = {};
  windowed.storage.budgetPages = static_cast<uint32_t>(windowed.storage.allocatedBytes() / 100);
  const uint32_t before = cache.snapshot().stateCache.entries;
  uint32_t pages = kTurns;
  for (uint32_t attempt = 0; attempt < 512 && pages < 39; ++attempt) {
    static_cast<void>(cache.cutPageTable(100));
    const TokenAdmission admission = cache.ensureTokens(100, (pages + 1) * KvCache::pageTokens + 1);
    if (admission.granted()) {
      cache.publishCommittedBlocks(100, chain, (pages + 1) * KvCache::pageTokens, {});
      ++pages;
      continue;
    }
    const FreeResult freed = askLedger(cache, admission);
    tier.complete();
    if (!cache.pollTransfers() && !freed.gave())
      break;
  }
  // The turns' replay points behind its window that a return to their turns still resumes at.
  uint32_t kept = 0;
  for (uint32_t at = 2; at + Windowed::kWindowPages <= kTurns; ++at) {
    std::vector<uint32_t> prompt(chain.begin(), chain.begin() + at * KvCache::pageTokens);
    for (uint32_t token = 0; token <= KvCache::pageTokens; ++token)
      prompt.push_back(70'000 + at * 100 + token);
    kept += cache.lookup(prompt, {}).resumeBoundary() == (at + 1) * KvCache::pageTokens;
  }
  const bool head = cache.lookup(std::span<const uint32_t>(chain).first(KvCache::pageTokens + 1), {}).resumeBoundary() ==
                    KvCache::pageTokens;
  const uint32_t after = cache.snapshot().stateCache.entries;
  const bool lost = ssd ? after < before && kept == kTurns - Windowed::kWindowPages - 1
                        : after < before && kept < kTurns - Windowed::kWindowPages - 1;
  // Its head-most junction went on twice too: history, not kept for the lane.
  static_cast<void>(head);
  require(pages == 39 && lost,
          std::string(ssd ? "with" : "without") + " an SSD cache, at the memory limit the lane reached " +
              std::to_string(pages) + " pages, " + std::to_string(after) + " of " + std::to_string(before) +
              " states left, " + std::to_string(kept) +
              " replay points of turns that left its chain still points behind its window, its head-most " +
              (head ? "kept" : "gone"));
  cache.checkInvariants();
  cache.endRequest(100);
}

void testALaneTakesBackTheTailsOfTurnsThatLeftItsChain() {
  for (const bool ssd : {true, false})
    laneTakesBackTheTailsOfTurnsThatLeftItsChain(ssd);
}

// A lane's release against a persistent tier's durable point. A lane with a head at page 2, a durable point at page
// 4 and its newest state, in RAM alone, at page 8 runs on a command at a time at the memory limit, with no history
// and no other state behind it. The plan counts no tail for a lane beyond its window, so it does not end at the
// wall for one: it reaches 23 pages, taking the points behind it by recency, the head first, and never its newest
// state; the durable point, whose copies are whole on the SSD, keeps its copy whatever leaves memory, and the
// conversation resumes there. With memory to spare nothing leaves memory.
void testALaneAtTheWallTakesThePointsBehindItAndKeepsItsDurableCopy() {
  for (const uint32_t budget : {40u, 64u}) {
    test::TestKvTier tier(true, 200);
    tier.capacity = 16;
    Windowed windowed(&tier);
    windowed.storage.budgetPages = budget;
    engine::Cache &cache = windowed.cache;
    auto control = std::make_shared<TransferControl>();
    control->ready = true;
    const std::vector<uint32_t> prompt = Windowed::prompt(8000, 24);
    cache.beginRequest(1);
    windowed.step(1, prompt, 2);
    windowed.publish(1, 2);
    cache.noteHead(cache.blockAt(1, 2 * KvCache::pageTokens));
    windowed.step(1, prompt, 4);
    const uint64_t durable = cache.blockAt(1, 4 * KvCache::pageTokens);
    cache.publishCompositeState(durable, std::make_shared<TieredState>(control), false, 1);
    PersistStatus status = PersistStatus::Started;
    for (int step = 0; step < 16 && status != PersistStatus::Durable; ++step) {
      status = cache.persist(durable);
      tier.complete();
      static_cast<void>(cache.pollTransfers());
    }
    require(status == PersistStatus::Durable && cache.snapshot().stateCache.diskBytes == 100,
            "fixture: the point was not made durable");
    windowed.step(1, prompt, 8);
    windowed.publish(1, 8);
    uint32_t pages = 8;
    while (pages < 23) {
      static_cast<void>(cache.cutPageTable(1));
      if (!admitTokens(cache, 1, (pages + 1) * KvCache::pageTokens + 1).granted())
        break;
      cache.publishCommittedBlocks(1, prompt, (pages + 1) * KvCache::pageTokens, {});
      ++pages;
    }
    const auto states = cache.snapshot().stateCache;
    const auto resumes = [&](uint32_t at) {
      return cache.lookup(std::span<const uint32_t>(prompt).first(at * KvCache::pageTokens + 1), {})
                 .resumeBoundary() == at * KvCache::pageTokens;
    };
    const bool head = resumes(2), newest = resumes(8);
    const std::string held = std::to_string(pages) + " pages, " + std::to_string(states.entries) + " states, " +
                             std::to_string(states.diskBytes) + " B of them on the SSD, the head " +
                             (head ? "kept" : "gone") + ", the newest " + (newest ? "kept" : "gone");
    require(pages == 23 && newest, "a lane at the memory limit ended short of its target or lost its newest state: " +
                                       held);
    require(states.diskBytes == 100 && resumes(4) &&
                (budget == 40 ? states.entries == 2 && !head : states.entries == 3 && head && cache.stateResident(durable)),
            budget == 40 ? "the lane did not take the head behind it, or its durable point lost its copy: " + held
                         : "with memory to spare the lane gave up a state: " + held);
    cache.endRequest(1);
  }
}

// Two conversations of short turns, three pages a turn ending in a state, taking turns with no SSD cache (#824). The
// tails, closer than a window, would hold every block's unit, 24 pages a conversation beside its 24 base pages;
// memory holds 72 pages, the two conversations' base pages, their newest tails and a lane. Each conversation's
// history gives its tails up as the other runs, and after eight turns each both resume at their newest state with
// their whole K/V cached: nothing is lost but units.
void testIdleConversationsKeepTheirBasePagesBeforeTheyLoseAnything() {
  constexpr uint32_t kTurns = 8, kTurn = 3;
  Windowed windowed;
  windowed.storage.budgetPages = 72;
  engine::Cache &cache = windowed.cache;
  const std::array conversations{Windowed::prompt(10'000, kTurns * kTurn), Windowed::prompt(30'000, kTurns * kTurn)};
  uint64_t id = 0;
  const auto turn = [&](const std::vector<uint32_t> &chain, uint32_t pages) {
    const std::vector<uint32_t> prompt(chain.begin(), chain.begin() + pages * KvCache::pageTokens + 1);
    cache.beginRequest(++id);
    {
      CacheLookup lookup = cache.lookup(prompt, {});
      require(pages == kTurn || (lookup.state && lookup.resumeBoundary() == (pages - kTurn) * KvCache::pageTokens &&
                                 admitRestore(cache, id, lookup).granted()),
              "a turn did not resume at its conversation's newest state with its K/V");
    }
    windowed.step(id, chain, pages);
    windowed.publish(id, pages);
    cache.endRequest(id);
    cache.checkInvariants();
  };
  for (uint32_t pages = kTurn; pages <= kTurns * kTurn; pages += kTurn)
    for (const std::vector<uint32_t> &chain : conversations)
      turn(chain, pages);
  for (const std::vector<uint32_t> &chain : conversations) {
    const CacheLookup newest = cache.lookup(chain, {});
    require(newest.state && newest.resumeBoundary() == kTurns * kTurn * KvCache::pageTokens &&
                newest.kvBoundary == kTurns * kTurn * KvCache::pageTokens,
            "an idle conversation lost its newest state or K/V where giving up its history's units sufficed");
  }
  require(cache.snapshot().window->windowUnits <= 2 * 2 * Windowed::kWindowPages,
          "the idle conversations kept more units than their newest tails'");
}

// Lanes hold window units together and let go of them at different times. Two lanes resume at a state of a
// cached prefix and run past it at different speeds, cut by cut; one ends while the other still holds the tail's
// units; a third resumes onto units the second is about to pass, after the state that pinned them went, and
// publishes a point there again from the units it holds; two lanes on one chain publish points whose tails
// overlap. After each step the cache keeps its invariants (a block holds its unit exactly while a tail holds it
// or a transfer moves it; a lane holds the units its window reads and no other), and the next request finds the
// points as they stand.
void testLanesHoldAndLetGoOfUnitsTogether() {
  Windowed windowed;
  engine::Cache &cache = windowed.cache;
  const std::vector<uint32_t> chain = Windowed::prompt(12'000, 16);
  const auto resumesAt = [&](uint32_t pages) {
    return cache.lookup(std::span<const uint32_t>(chain).first(pages * KvCache::pageTokens + 1), {}).resumeBoundary() ==
           pages * KvCache::pageTokens;
  };
  const auto resume = [&](uint64_t id, uint32_t pages) {
    cache.beginRequest(id);
    CacheLookup lookup = cache.lookup(std::span<const uint32_t>(chain).first(pages * KvCache::pageTokens + 1), {});
    require(lookup.state && lookup.resumeBoundary() == pages * KvCache::pageTokens &&
                admitRestore(cache, id, lookup).granted(),
            "fixture: a lane did not resume at the state");
  };
  // The cached prefix: four blocks and a state at their end.
  cache.beginRequest(1);
  windowed.step(1, chain, 4);
  const uint64_t prefix = windowed.publish(1, 4);
  cache.endRequest(1);
  // Two lanes on it, one a page a command, the other two.
  resume(2, 4);
  resume(3, 4);
  for (uint32_t pages = 5; pages <= 10; ++pages) {
    windowed.step(2, chain, pages);
    if (pages % 2 == 0)
      windowed.step(3, chain, 4 + pages / 2);
    cache.checkInvariants();
  }
  require(cache.snapshot().window->windowUnits == 2 && resumesAt(4),
          "lanes running past a shared state took or dropped its tail's units");
  // One ends while the other holds its window's units, the shared tail's no
  // longer; the state's units stay with the state.
  cache.endRequest(2);
  cache.checkInvariants();
  require(resumesAt(4) && cache.snapshot().window->windowUnits == 2, "a lane's end took a unit a state holds");
  // The other publishes a point in its window; the state at the prefix
  // goes; a third lane resumes at the new point, whose tail the second is
  // about to pass, and then that point goes too.
  const uint64_t point = windowed.publish(3, 9);
  cache.checkInvariants();
  resume(4, 9);
  windowed.step(3, chain, 12);
  cache.invalidateState(prefix);
  cache.invalidateState(point);
  cache.checkInvariants();
  require(cache.snapshot().window->windowUnits == 0, "units outlived the states that held them");
  // The third lane publishes there again from the units it holds; then a
  // point a block on, whose tail overlaps it.
  windowed.publish(4, 9);
  windowed.step(4, chain, 10);
  windowed.publish(4, 10);
  cache.checkInvariants();
  require(cache.snapshot().window->windowUnits == 3 && resumesAt(9) && resumesAt(10),
          "points whose tails overlap did not share their units");
  // Two lanes on one chain publish points whose tails overlap: the second
  // lane at page 12, the third at 11 once it got there.
  windowed.publish(3, 12);
  windowed.step(4, chain, 11);
  windowed.publish(4, 11);
  cache.checkInvariants();
  cache.endRequest(3);
  cache.endRequest(4);
  cache.checkInvariants();
  require(resumesAt(10) && resumesAt(11) && resumesAt(12) && cache.snapshot().pool.pagesActive == 0 &&
              cache.snapshot().window->windowUnits == 5,
          "two lanes' points whose tails overlap did not hold their blocks' units between them");
}

// A head's state serves the next conversation that shares the head. Two conversations resume from it and part below
// it, at its own block's child (four shared pages) or a page further down (five, as when their first messages begin
// alike); each ends in a state of its own. Two conversations that parted below it supersede it no more than one
// does: it stays a point the next conversation resumes from.
void testAHeadConversationsPartBelowStaysAPoint() {
  for (const uint32_t shared : {4u, 5u}) {
    Windowed windowed;
    engine::Cache &cache = windowed.cache;
    const std::vector<uint32_t> a = Windowed::prompt(8000, 8);
    std::vector<uint32_t> b = Windowed::prompt(20000, 8), c = Windowed::prompt(40000, 8);
    std::copy_n(a.begin(), shared * KvCache::pageTokens, b.begin());
    std::copy_n(a.begin(), 4 * KvCache::pageTokens, c.begin());
    cache.beginRequest(1);
    windowed.run(1, a, 4);
    const uint64_t head = windowed.publish(1, 4);
    windowed.run(1, a, 8);
    windowed.publish(1, 8);
    cache.endRequest(1);
    cache.beginRequest(2);
    CacheLookup resumed = cache.lookup(b, {});
    require(resumed.state && resumed.resumeBoundary() == 4 * KvCache::pageTokens &&
                admitRestore(cache, 2, resumed).granted(),
            "fixture: the second conversation did not resume at the head");
    resumed = {};
    windowed.run(2, b, 8);
    windowed.publish(2, 8);
    cache.endRequest(2);
    const CacheLookup next = cache.lookup(c, {});
    require(cache.snapshot().stateCache.entries == 3 && cache.newestPoint(head) && next.state &&
                next.resumeBoundary() == 4 * KvCache::pageTokens,
            "conversations that part " + std::to_string(shared - 4) +
                " page(s) below their head superseded the head's state, and the next conversation with that head "
                "resumes at " + std::to_string(next.resumeBoundary()));
    cache.checkInvariants();
  }
}

// A conversation judged to render its replies back whose client renders six replies otherwise: each next prompt
// leaves the reply at its first page, by a block its prefill publishes. Each reply's end state is ordinary
// (Engine::finish), a leaf nothing renders through, and is history once that prompt's replay point lies beside it;
// each replay point is history once a request went on from the next below it. The conversation's newest replay
// point and reply end stay points, and the replay point before it, which the next request resumes at if the newest
// turn was a side question, a retry or an edit: three states a conversation path.
void testReplyStatesNoPromptRenderedThroughAreHistory() {
  constexpr uint32_t kTurns = 6;
  Windowed windowed;
  engine::Cache &cache = windowed.cache;
  const std::vector<uint32_t> prompts = Windowed::prompt(8000, kTurns + 1);
  std::vector<uint64_t> states;
  for (uint32_t turn = 1; turn <= kTurns; ++turn) {
    cache.beginRequest(turn);
    if (turn > 1) {
      CacheLookup lookup =
          cache.lookup(std::span<const uint32_t>(prompts).first(turn * KvCache::pageTokens + 1), {});
      require(lookup.state && lookup.resumeBoundary() == (turn - 1) * KvCache::pageTokens &&
                  admitRestore(cache, turn, lookup).granted(),
              "fixture: a turn did not resume at the replay point before it");
    }
    windowed.run(turn, prompts, turn);
    states.push_back(windowed.publish(turn, turn));
    // The reply: a page of its own after the prompt, whose last state ends ordinary.
    std::vector<uint32_t> reply(prompts.begin(), prompts.begin() + turn * KvCache::pageTokens);
    for (uint32_t token = 0; token <= KvCache::pageTokens; ++token)
      reply.push_back(50'000 + turn * 100 + token);
    require(admitTokens(cache, turn, (turn + 1) * KvCache::pageTokens + 1).granted(), "fixture: the reply was refused");
    cache.publishCommittedBlocks(turn, reply, (turn + 1) * KvCache::pageTokens, {});
    cache.noteReply(turn, turn);
    states.push_back(windowed.publish(turn, turn + 1));
    cache.endRequest(turn);
  }
  require(cache.snapshot().stateCache.entries == 2 * kTurns, "fixture: a state left with memory to spare");
  require(windowed.newestPoints(states) == 3 && cache.newestPoint(states.back()) &&
              cache.newestPoint(states[states.size() - 4]),
          std::to_string(windowed.newestPoints(states)) + " of " + std::to_string(states.size()) +
              " states stay points of a conversation of " + std::to_string(kTurns) +
              " turns: the reply states no prompt rendered through are nobody's history");
  cache.checkInvariants();
}

// A conversation whose client renders its replies back, a turn a request: each prompt resumes at the point before it,
// publishes its replay point at its last page and decodes a reply of a page whose end state is ordinary. Returns the
// replay point's block and the reply end's.
struct RenderedTurns final {
  Windowed windowed;
  engine::Cache &cache = windowed.cache;
  std::pair<uint64_t, uint64_t> turn(uint64_t request, std::vector<uint32_t> &tokens, uint32_t replyFirst) {
    const auto pages = static_cast<uint32_t>(tokens.size() / KvCache::pageTokens);
    cache.beginRequest(request);
    std::vector<uint32_t> asked = tokens;
    asked.push_back(1);
    CacheLookup lookup = cache.lookup(asked, {});
    if (lookup.state)
      require(admitRestore(cache, request, lookup).granted(), "fixture: a turn's restore was refused");
    lookup = {};
    asked.pop_back();
    windowed.run(request, asked = tokens, pages);
    const uint64_t replay = cache.blockAt(request, pages * KvCache::pageTokens);
    if (!cache.stateResident(replay))
      windowed.publish(request, pages);
    for (uint32_t token = 0; token < KvCache::pageTokens; ++token)
      tokens.push_back(replyFirst + token);
    asked = tokens;
    asked.push_back(1);
    require(admitTokens(cache, request, (pages + 1) * KvCache::pageTokens + 1).granted(), "fixture: a reply was refused");
    cache.publishCommittedBlocks(request, asked, (pages + 1) * KvCache::pageTokens, {});
    cache.noteReply(request, pages);
    const uint64_t end = windowed.publish(request, pages + 1);
    cache.endRequest(request);
    return {replay, end};
  }
  // `pages` pages of a user message from `first`.
  static void say(std::vector<uint32_t> &tokens, uint32_t first, uint32_t pages) {
    for (uint32_t token = 0; token < pages * KvCache::pageTokens; ++token)
      tokens.push_back(first + token);
  }
  // Where a prompt resumes: the boundary of the state it finds, 0 for none.
  uint32_t resumes(const std::vector<uint32_t> &tokens) {
    std::vector<uint32_t> asked = tokens;
    asked.push_back(1);
    const CacheLookup lookup = cache.lookup(asked, {});
    return lookup.state ? lookup.resumeBoundary() : 0;
  }
  // A claim of as many state buffers as there are states history, which the walk takes first.
  void releaseHistory(std::span<const uint64_t> states) {
    const auto history =
        static_cast<uint32_t>(std::ranges::count_if(states, [&](uint64_t block) { return !cache.newestPoint(block); }));
    if (history)
      static_cast<void>(test::freeFromCache(cache, test::kInServiceGrowth, {.stateBuffers = history}));
  }
};

// The measured loss (Inkling-2-Mini, a conversation of about 100K tokens, a side question from its tip: its next turn
// recomputed 42K tokens in 31.7 s where release 1.7.3 resumed it in 4.4 s): a side request from a conversation's tip
// (a recall question, a title, a summary) goes on from the tip's replay point and publishes its own below it. It is
// a prompt no later prompt went on from, so it supersedes nothing: the tip stays a point, and under a shortage that
// takes all history, the conversation's next turn, which renders its last reply back, resumes at the tip.
void testASideRequestFromTheTipLeavesTheTipAPoint() {
  RenderedTurns turns;
  std::vector<uint32_t> tokens;
  RenderedTurns::say(tokens, 10'000, 4);
  const auto [first, firstEnd] = turns.turn(1, tokens, 20'000);
  RenderedTurns::say(tokens, 11'000, 2);
  const auto [tip, tipEnd] = turns.turn(2, tokens, 21'000);
  // The recall: the conversation to the tip's prompt and a question of a page, beside its reply.
  std::vector<uint32_t> recall(tokens.begin(), tokens.begin() + 7 * KvCache::pageTokens);
  RenderedTurns::say(recall, 30'000, 1);
  const auto [side, sideEnd] = turns.turn(3, recall, 31'000);
  const std::vector<uint64_t> states{first, firstEnd, tip, tipEnd, side, sideEnd};
  require(turns.cache.newestPoint(tip), "the tip's replay point went history once a side request went on from it");
  turns.releaseHistory(states);
  std::vector<uint32_t> next = tokens;
  RenderedTurns::say(next, 12'000, 1);
  require(turns.resumes(next) >= 7 * KvCache::pageTokens,
          "the conversation's next turn resumed at " + std::to_string(turns.resumes(next)) +
              " tokens, not at the tip's replay point, after a side request and a shortage");
  turns.cache.checkInvariants();
}

// The measured shape at its own token offsets, a page standing for a block: the tip's prompt ends 20 tokens into
// its last page, its reply of 16 tokens fills that page's rest; a side question goes on from the tip's replay point
// 25 tokens past the tip's prompt and answers in 3 tokens, so no block of a reply lies below its point. A finished
// request's last point supersedes nothing whatever its reply's length: the tip stays a point, and the conversation's
// next turn resumes there after a shortage that takes all history.
void testAShortSideAnswerFromTheTipLeavesTheTipAPoint() {
  constexpr uint32_t kTail = 20, kReply = 16, kQuestion = 25, kAnswer = 3;
  RenderedTurns turns;
  engine::Cache &cache = turns.cache;
  std::vector<uint32_t> tip;
  RenderedTurns::say(tip, 10'000, 4);
  for (uint32_t token = 0; token < kTail; ++token)
    tip.push_back(11'000 + token);
  cache.beginRequest(1);
  turns.windowed.run(1, tip, 4);
  const uint64_t point = turns.windowed.publish(1, 4);
  std::vector<uint32_t> replied = tip;
  for (uint32_t token = 0; token < kReply; ++token)
    replied.push_back(21'000 + token);
  replied.push_back(1);
  require(admitTokens(cache, 1, 5 * KvCache::pageTokens + 1).granted(), "fixture: the tip's reply was refused");
  cache.publishCommittedBlocks(1, replied, 5 * KvCache::pageTokens, {});
  cache.noteReply(1, 4);
  cache.noteReplyStart(1, static_cast<uint32_t>(tip.size()));
  cache.endRequest(1);
  replied.pop_back();
  std::vector<uint32_t> side = tip;
  for (uint32_t token = 0; token < kQuestion; ++token)
    side.push_back(30'000 + token);
  cache.beginRequest(2);
  CacheLookup lookup = turns.cache.lookup(side, {});
  require(lookup.state && lookup.resumeBoundary() == 4 * KvCache::pageTokens && admitRestore(cache, 2, lookup).granted(),
          "fixture: the side question did not resume at the tip's replay point");
  lookup = {};
  turns.windowed.run(2, side, 5);
  const uint64_t sidePoint = turns.windowed.publish(2, 5);
  for (uint32_t token = 0; token < kAnswer; ++token)
    side.push_back(31'000 + token);
  cache.endRequest(2);
  require(cache.newestPoint(point), "the tip's replay point went history once a side question with a short answer "
                                    "went on from it");
  const std::vector<uint64_t> states{point, sidePoint};
  turns.releaseHistory(states);
  std::vector<uint32_t> next = replied;
  RenderedTurns::say(next, 12'000, 1);
  require(turns.resumes(next) >= 4 * KvCache::pageTokens,
          "the conversation's next turn resumed at " + std::to_string(turns.resumes(next)) +
              " tokens, not at the tip's replay point, after a side question with a short answer and a shortage");
  cache.checkInvariants();
}

// An edit of the conversation's last user message (or a retry, which decodes a sibling reply) goes on from the reply's
// end before that message: the replay point of the message it replaces has not gone on, so that reply's end stays a
// point until the next turn renders the last reply back. A retry's reply is no request going on either.
void testAnEditOfTheLastMessageResumesAtThePreviousReplysEnd() {
  RenderedTurns turns;
  std::vector<uint32_t> tokens;
  RenderedTurns::say(tokens, 10'000, 4);
  const auto [first, firstEnd] = turns.turn(1, tokens, 20'000);
  std::vector<uint32_t> before = tokens;
  RenderedTurns::say(tokens, 11'000, 2);
  std::vector<uint32_t> asked = tokens;
  const auto [last, lastEnd] = turns.turn(2, tokens, 21'000);
  // A retry of the last turn: its prompt again, a sibling reply.
  const auto [retried, retryEnd] = turns.turn(3, asked, 22'000);
  require(retried == last && turns.cache.newestPoint(firstEnd),
          "a retry's sibling reply made its prompt a point a request went on from");
  const std::vector<uint64_t> states{first, firstEnd, last, lastEnd, retryEnd};
  turns.releaseHistory(states);
  std::vector<uint32_t> edit = before;
  RenderedTurns::say(edit, 13'000, 2);
  require(turns.resumes(edit) == 5 * KvCache::pageTokens,
          "an edit of the last message resumed at " + std::to_string(turns.resumes(edit)) +
              " tokens, not at the reply's end before it");
  turns.cache.checkInvariants();
}

// A client whose prompt leaves the conversation before its end: a message after the last user message (retrieved
// text, a reminder, the date) that the next turn's history drops. Each turn's replay point lies on that message's
// page, which no later turn reaches, and the conversation resumes at the junction where a turn left the one before
// it, until a later junction lies far enough past it to be published (Engine::kMinimumJunctionGain). A turn's replay
// point, in use while the turn runs, is no request going on from that junction, as it is none once the turn has
// finished: the junction stays a point through the turn, and a capture of the reply at the memory wall, an optional
// claim that takes history first, leaves it for the next turn.
void testARunningTurnsReplayPointLeavesItsJunctionAPoint() {
  test::TestKvStorage storage{64, 100, 1};
  KvPool pool{storage, 0};
  engine::Cache cache(pool, nullptr, nullptr);
  std::vector<uint32_t> conversation(8 * KvCache::pageTokens);
  std::iota(conversation.begin(), conversation.end(), 1000u);
  // Turn `turn`: the conversation's first turn + 3 pages, a page of its own trailing message, and a token past it.
  const auto prompt = [&](uint32_t turn) {
    std::vector<uint32_t> tokens(conversation.begin(), conversation.begin() + (turn + 3) * KvCache::pageTokens);
    for (uint32_t token = 0; token <= KvCache::pageTokens; ++token)
      tokens.push_back(50'000 + turn * 100 + token);
    return tokens;
  };
  const auto publish = [&](uint64_t request, uint32_t pages) {
    const uint64_t block = cache.blockAt(request, pages * KvCache::pageTokens);
    cache.publishCompositeState(block, std::make_shared<TestState>(100), false, request);
    return block;
  };
  // A turn resumes at what its lookup finds, runs its prompt, publishes the junction at `junction` pages if any and
  // its replay point, which it uses until it ends, as the engine does (Engine::publishStateBoundary).
  std::optional<StateUse> use;
  const auto start = [&](uint32_t turn, uint32_t resumes, uint32_t junction) {
    const std::vector<uint32_t> tokens = prompt(turn);
    cache.beginRequest(turn);
    CacheLookup lookup = cache.lookup(tokens, {});
    require(lookup.resumeBoundary() == resumes && (!lookup.state || admitRestore(cache, turn, lookup).granted()),
            "turn " + std::to_string(turn) + " resumed at " + std::to_string(lookup.resumeBoundary()) +
                " tokens, not at " + std::to_string(resumes));
    lookup = {};
    require(admitTokens(cache, turn, (turn + 4) * KvCache::pageTokens + 1).granted(),
            "fixture: a turn's pages were refused");
    cache.publishCommittedBlocks(turn, tokens, (turn + 4) * KvCache::pageTokens, {});
    const uint64_t left = junction ? publish(turn, junction) : 0;
    use.emplace(cache.useState(cache.blockAt(turn, (turn + 4) * KvCache::pageTokens)));
    static_cast<void>(publish(turn, turn + 4));
    return left;
  };
  const auto end = [&](uint32_t turn) {
    cache.endRequest(turn);
    use.reset();
  };
  static_cast<void>(start(1, 0, 0));
  end(1);
  // The second turn leaves the first after its 4 pages, where it publishes the junction.
  const uint64_t junction = start(2, 0, 4);
  end(2);
  // The third leaves the second a page past it, too near for a junction.
  static_cast<void>(start(3, 4 * KvCache::pageTokens, 0));
  const bool point = cache.newestPoint(junction);
  require(test::freeFromCache(cache,
                              {.cls = ClaimClass::Optional,
                               .requestId = 3,
                               .reach = ReclaimClass::Ordinary,
                               .timing = NeedTiming::Immediate},
                              {.stateBuffers = 1})
              .gave(),
          "fixture: the capture's claim took no state");
  end(3);
  const CacheLookup next = cache.lookup(prompt(4), {});
  require(point && next.state && next.resumeBoundary() == 4 * KvCache::pageTokens && !next.lostState,
          std::string(point ? "" : "the running turn's replay point made the junction it resumed at history; ") +
              "after a capture of its reply at the memory wall, the next turn resumed at " +
              std::to_string(next.resumeBoundary()) + " tokens" + (next.lostState ? ", its junction lost" : "") +
              ", not at the junction");
  cache.checkInvariants();
}

// Review of #1073's fix: the same trailing-message conversation, but a side branch (an earlier message edited, or a
// sub-conversation) went on two requests deep from the junction the main line resumes at. Two conversations parted
// below the junction; the main line's running turn resumes there and its next turn resumes there again. A capture of
// its reply at the memory wall must leave the junction for the next turn, as it does for a conversation with no side
// branch.
void testAForkedJunctionStaysAPointWhileItsTurnRuns() {
  test::TestKvStorage storage{64, 100, 1};
  KvPool pool{storage, 0};
  engine::Cache cache(pool, nullptr, nullptr);
  std::vector<uint32_t> conversation(8 * KvCache::pageTokens);
  std::iota(conversation.begin(), conversation.end(), 1000u);
  const auto prompt = [&](uint32_t turn) {
    std::vector<uint32_t> tokens(conversation.begin(), conversation.begin() + (turn + 3) * KvCache::pageTokens);
    for (uint32_t token = 0; token <= KvCache::pageTokens; ++token)
      tokens.push_back(50'000 + turn * 100 + token);
    return tokens;
  };
  const auto publish = [&](uint64_t request, uint32_t pages) {
    const uint64_t block = cache.blockAt(request, pages * KvCache::pageTokens);
    cache.publishCompositeState(block, std::make_shared<TestState>(100), false, request);
    return block;
  };
  // A request of `tokens` resumes at `resumes`, runs to `pages`, publishes the junction at `junction` pages if any
  // and its replay point at `pages`, which it uses until it ends.
  std::optional<StateUse> use;
  const auto run = [&](uint64_t request, const std::vector<uint32_t> &tokens, uint32_t pages, uint32_t resumes,
                       uint32_t junction) {
    cache.beginRequest(request);
    CacheLookup lookup = cache.lookup(tokens, {});
    require(lookup.resumeBoundary() == resumes && (!lookup.state || admitRestore(cache, request, lookup).granted()),
            "fixture: request " + std::to_string(request) + " resumed at " + std::to_string(lookup.resumeBoundary()) +
                " tokens, not at " + std::to_string(resumes));
    lookup = {};
    require(admitTokens(cache, request, pages * KvCache::pageTokens + 1).granted(),
            "fixture: a request's pages were refused");
    cache.publishCommittedBlocks(request, tokens, pages * KvCache::pageTokens, {});
    const uint64_t left = junction ? publish(request, junction) : 0;
    use.emplace(cache.useState(cache.blockAt(request, pages * KvCache::pageTokens)));
    static_cast<void>(publish(request, pages));
    return left;
  };
  const auto end = [&](uint64_t request) {
    cache.endRequest(request);
    use.reset();
  };
  static_cast<void>(run(1, prompt(1), 5, 0, 0));
  end(1);
  const uint64_t junction = run(2, prompt(2), 6, 0, 4);
  end(2);
  // The side branch: the junction's 4 pages, then pages of its own, two requests deep.
  std::vector<uint32_t> side(conversation.begin(), conversation.begin() + 4 * KvCache::pageTokens);
  for (uint32_t token = 0; token < 4 * KvCache::pageTokens + 1; ++token)
    side.push_back(70'000 + token);
  const auto sidePrompt = [&](uint32_t pages) {
    return std::vector<uint32_t>(side.begin(), side.begin() + pages * KvCache::pageTokens + 1);
  };
  static_cast<void>(run(20, sidePrompt(6), 6, 4 * KvCache::pageTokens, 0));
  end(20);
  static_cast<void>(run(21, sidePrompt(8), 8, 6 * KvCache::pageTokens, 0));
  end(21);
  // The main line's third turn leaves the second a page past the junction, too near for a junction of its own.
  static_cast<void>(run(3, prompt(3), 7, 4 * KvCache::pageTokens, 0));
  const bool point = cache.newestPoint(junction);
  require(test::freeFromCache(cache,
                              {.cls = ClaimClass::Optional,
                               .requestId = 3,
                               .reach = ReclaimClass::Ordinary,
                               .timing = NeedTiming::Immediate},
                              {.stateBuffers = 1})
              .gave(),
          "fixture: the capture's claim took no state");
  end(3);
  const CacheLookup next = cache.lookup(prompt(4), {});
  require(point && next.state && next.resumeBoundary() == 4 * KvCache::pageTokens && !next.lostState,
          std::string(point ? "" : "with a side branch below it, the running turn's replay point left the junction "
                                   "it resumed at history; ") +
              "after a capture of its reply at the memory wall, the next turn resumed at " +
              std::to_string(next.resumeBoundary()) + " tokens" + (next.lostState ? ", its junction lost" : "") +
              ", not at the junction");
  cache.checkInvariants();
}

// The main line going on: the reply's end before a turn's prompt is history once the next turn renders that turn's
// reply back; a side branch that went on several requests deep (a sub-conversation) supersedes the main line's point
// it left, as two requests going on from it show a conversation that moved on there, and that point is kept again,
// as two conversations parted, once the main line goes on too. Neither is a defect: the main line's point is kept
// while only one request went on from it, and the cache holds, per conversation path, its newest replay point, its
// reply's end and the reply's end before that prompt.
void testAConversationGoingOnTwiceMakesItsPointsHistory() {
  RenderedTurns turns;
  std::vector<uint32_t> tokens;
  RenderedTurns::say(tokens, 10'000, 4);
  const auto [first, firstEnd] = turns.turn(1, tokens, 20'000);
  RenderedTurns::say(tokens, 11'000, 1);
  const auto [second, secondEnd] = turns.turn(2, tokens, 21'000);
  require(turns.cache.newestPoint(firstEnd) && !turns.cache.newestPoint(first),
          "fixture: one turn on, the reply's end before it went history or its prompt's point stayed");
  // A sub-conversation from the second turn's replay point, two requests deep.
  std::vector<uint32_t> side(tokens.begin(), tokens.begin() + 6 * KvCache::pageTokens);
  RenderedTurns::say(side, 30'000, 1);
  const auto [sideFirst, sideFirstEnd] = turns.turn(3, side, 31'000);
  RenderedTurns::say(side, 32'000, 1);
  static_cast<void>(turns.turn(4, side, 33'000));
  require(!turns.cache.newestPoint(second) && turns.cache.newestPoint(sideFirstEnd),
          "a sub-conversation that went on two requests deep did not supersede the main line's point it left");
  RenderedTurns::say(tokens, 12'000, 1);
  const auto [third, thirdEnd] = turns.turn(5, tokens, 22'000);
  require(turns.cache.newestPoint(secondEnd) && !turns.cache.newestPoint(firstEnd),
          "the main line's next turn did not make the reply's end before the last prompt history");
  RenderedTurns::say(tokens, 13'000, 1);
  static_cast<void>(turns.turn(6, tokens, 23'000));
  require(turns.cache.newestPoint(second) || turns.cache.newestPoint(secondEnd),
          "two conversations that both went on from one point left it history");
  require(!turns.cache.newestPoint(secondEnd) && turns.cache.newestPoint(thirdEnd) && !turns.cache.newestPoint(third),
          "the main line going on twice past a point kept it");
  turns.cache.checkInvariants();
}

// A head that moves with its conversation. A client whose system message grows each turn (a transcript, notes or
// tool results kept in it) has its head end a page further each turn, and the engine publishes a head's state at
// each (Engine::publishStateBoundary, Cache::noteHead). Each later head supersedes the one before it as any turn
// does: the conversation of 8 pages keeps one point.
void testAHeadThatMovesWithItsConversationIsHistoryBehindIt() {
  constexpr uint32_t kTurns = 8;
  Windowed windowed;
  engine::Cache &cache = windowed.cache;
  const std::vector<uint32_t> prompt = Windowed::prompt(8000, kTurns);
  std::vector<uint64_t> heads;
  cache.beginRequest(1);
  for (uint32_t turn = 1; turn <= kTurns; ++turn) {
    windowed.run(1, prompt, turn);
    heads.push_back(windowed.publish(1, turn));
    cache.noteHead(heads.back());
  }
  cache.endRequest(1);
  require(windowed.newestPoints(heads) == 1 && cache.newestPoint(heads.back()),
          std::to_string(windowed.newestPoints(heads)) + " of the conversation's " + std::to_string(kTurns) +
              " heads stay points: every head it passed is kept for good");
  cache.checkInvariants();
}

// Two conversations from one prompt (a fork, n samples of one request, a canned first message) part inside their
// replies, and each goes on from its own: a sibling reply shows nothing about the other's conversation. The
// second has gone on a turn; the first has not yet. Neither reply's end is an orphan: the first conversation's next
// turn, which renders its reply back, resumes at that reply's end, or at least at the prompt's replay point above it.
void testASiblingReplyIsNoOrphanWhileItsConversationMayGoOn() {
  Windowed windowed;
  engine::Cache &cache = windowed.cache;
  const std::vector<uint32_t> prompt = Windowed::prompt(8000, 4);
  // Conversation `id`: the prompt's four pages, then a reply of a page of its own, then `more` pages of a next turn.
  const auto tokens = [&](uint32_t id, uint32_t more) {
    std::vector<uint32_t> all(prompt.begin(), prompt.begin() + 4 * KvCache::pageTokens);
    for (uint32_t token = 0; token < (1 + more) * KvCache::pageTokens + 1; ++token)
      all.push_back(50'000 + id * 1000 + token);
    return all;
  };
  cache.beginRequest(1);
  windowed.run(1, prompt, 4);
  const uint64_t replay = windowed.publish(1, 4);
  const auto reply = [&](uint64_t request, uint32_t id) {
    const std::vector<uint32_t> all = tokens(id, 0);
    require(admitTokens(cache, request, 5 * KvCache::pageTokens + 1).granted(), "fixture: a reply was refused");
    cache.publishCommittedBlocks(request, all, 5 * KvCache::pageTokens, {});
    cache.noteReply(request, 4);
    const uint64_t end = windowed.publish(request, 5);
    cache.endRequest(request);
    return end;
  };
  const uint64_t firstReply = reply(1, 1);
  cache.beginRequest(2);
  CacheLookup again = cache.lookup(prompt, {});
  require(again.state && again.resumeBoundary() == 4 * KvCache::pageTokens && admitRestore(cache, 2, again).granted(),
          "fixture: the second conversation did not resume at the prompt's replay point");
  again = {};
  static_cast<void>(reply(2, 2));
  // The second conversation's next turn renders its reply back and goes on two pages.
  cache.beginRequest(3);
  const std::vector<uint32_t> second = tokens(2, 2);
  CacheLookup next = cache.lookup(second, {});
  require(next.state && next.resumeBoundary() == 5 * KvCache::pageTokens && admitRestore(cache, 3, next).granted(),
          "fixture: the second conversation's next turn did not resume at its reply's end");
  next = {};
  windowed.run(3, second, 7);
  windowed.publish(3, 7);
  cache.endRequest(3);
  const CacheLookup first = cache.lookup(tokens(1, 2), {});
  require((cache.newestPoint(firstReply) || cache.newestPoint(replay)) && first.state &&
              first.resumeBoundary() >= 4 * KvCache::pageTokens,
          "the first conversation's reply's end and its prompt's replay point both went history once its sibling had "
          "gone on");
  cache.checkInvariants();
}

// Two apps on one server: the second's system message is the first's and more (the same instructions plus tools,
// or plus a role), so its head lies below the first's on the same chain. Each has a conversation, so the first
// app's head is where two paths part, and still a point its next conversation resumes from.
void testAHeadWithAnotherAppsHeadBelowItStaysAHead() {
  Windowed windowed;
  engine::Cache &cache = windowed.cache;
  const std::vector<uint32_t> longer = Windowed::prompt(8000, 8);
  std::vector<uint32_t> shorter = Windowed::prompt(30'000, 8), another = Windowed::prompt(60'000, 8);
  std::copy_n(longer.begin(), 3 * KvCache::pageTokens, shorter.begin());
  std::copy_n(longer.begin(), 3 * KvCache::pageTokens, another.begin());
  // The first app: a head of three pages, a conversation to page 6.
  cache.beginRequest(1);
  windowed.run(1, shorter, 3);
  const uint64_t head = windowed.publish(1, 3);
  cache.noteHead(head);
  windowed.run(1, shorter, 6);
  windowed.publish(1, 6);
  cache.endRequest(1);
  // The second app: its head at page 5, on the first's chain as far as page 3, and a conversation to page 8.
  cache.beginRequest(2);
  CacheLookup resumed = cache.lookup(longer, {});
  require(resumed.state && resumed.resumeBoundary() == 3 * KvCache::pageTokens &&
              admitRestore(cache, 2, resumed).granted(),
          "fixture: the second app did not resume at the first's head");
  resumed = {};
  windowed.run(2, longer, 5);
  cache.noteHead(windowed.publish(2, 5));
  windowed.run(2, longer, 8);
  windowed.publish(2, 8);
  cache.endRequest(2);
  const CacheLookup next = cache.lookup(another, {});
  require(cache.newestPoint(head) && next.state && next.resumeBoundary() == 3 * KvCache::pageTokens,
          "the first app's head went history because another app's head lies below it");
  cache.checkInvariants();
}

// A head one conversation has used so far. Its later turns supersede each other, not the head: the head and the
// newest turn stay points.
void testAHeadOneConversationUsedOutlastsItsTurns() {
  Windowed windowed;
  engine::Cache &cache = windowed.cache;
  const std::vector<uint32_t> first = Windowed::prompt(8000, 8);
  std::vector<uint32_t> second = Windowed::prompt(40'000, 8);
  std::copy_n(first.begin(), 3 * KvCache::pageTokens, second.begin());
  std::vector<uint64_t> states;
  cache.beginRequest(1);
  windowed.run(1, first, 3);
  states.push_back(windowed.publish(1, 3));
  cache.noteHead(states.back());
  for (const uint32_t pages : {5u, 6u, 8u}) {
    windowed.run(1, first, pages);
    states.push_back(windowed.publish(1, pages));
  }
  cache.endRequest(1);
  const CacheLookup next = cache.lookup(second, {});
  const CacheLookup newest = cache.lookup(first, {});
  // The request has ended: its last point supersedes nothing (it may be a side question's), so the one before it
  // stays a point too.
  require(windowed.newestPoints(states) == 3 && cache.newestPoint(states.front()) && cache.newestPoint(states.back()) &&
              cache.newestPoint(states[2]) &&
              next.state && next.resumeBoundary() == 3 * KvCache::pageTokens && newest.state &&
              newest.resumeBoundary() == 8 * KvCache::pageTokens,
          "of a head one conversation used and its turns, " + std::to_string(windowed.newestPoints(states)) +
              " stay points (the head and the newest two turns should)");
  cache.checkInvariants();
}

// The same where a prompt ends inside a page: a reply's mark starts at the first block wholly past the prompt, so
// the block a reply shares with its prompt's tail is not a reply's (Cache::noteReplyStart). A prompt ends half a
// page past its replay point; its reply fills that page and one more, whose end state is ordinary; the next prompt
// renders the reply otherwise from its first token, so it leaves inside the shared page. Six such turns: each
// reply's end is history, and the conversation keeps its newest points alone.
void testAReplyLeftInsideTheBlockItSharesWithItsPromptIsHistory() {
  constexpr uint32_t kTurns = 6, kHalf = KvCache::pageTokens / 2;
  Windowed windowed;
  engine::Cache &cache = windowed.cache;
  const std::vector<uint32_t> chain = Windowed::prompt(8000, kTurns + 2);
  std::vector<uint64_t> states;
  for (uint32_t turn = 1; turn <= kTurns; ++turn) {
    const std::vector<uint32_t> prompt(chain.begin(), chain.begin() + turn * KvCache::pageTokens + kHalf);
    cache.beginRequest(turn);
    if (turn > 1) {
      CacheLookup lookup = cache.lookup(prompt, {});
      require(lookup.state && lookup.resumeBoundary() == (turn - 1) * KvCache::pageTokens &&
                  admitRestore(cache, turn, lookup).granted(),
              "fixture: a turn did not resume at the replay point before it");
    }
    require(admitTokens(cache, turn, prompt.size()).granted(), "fixture: the prompt was refused");
    cache.publishCommittedBlocks(turn, prompt, turn * KvCache::pageTokens, {});
    states.push_back(windowed.publish(turn, turn));
    // The reply: the other half of the prompt's last page, a page of its own, and a token.
    std::vector<uint32_t> reply = prompt;
    for (uint32_t token = 0; token <= kHalf + KvCache::pageTokens; ++token)
      reply.push_back(50'000 + turn * 100 + token);
    require(admitTokens(cache, turn, reply.size()).granted(), "fixture: the reply was refused");
    cache.publishCommittedBlocks(turn, reply, (turn + 2) * KvCache::pageTokens, {});
    cache.noteReply(turn, turn + 1);
    cache.noteReplyStart(turn, static_cast<uint32_t>(prompt.size()));
    states.push_back(windowed.publish(turn, turn + 2));
    cache.endRequest(turn);
  }
  require(cache.snapshot().stateCache.entries == 2 * kTurns, "fixture: a state left with memory to spare");
  // The newest replay point and reply end, and the replay point before it, which the next request resumes at if
  // the newest turn was a side question, a retry or an edit.
  require(windowed.newestPoints(states) == 3 && cache.newestPoint(states.back()),
          std::to_string(windowed.newestPoints(states)) + " of " + std::to_string(states.size()) +
              " states stay points of a conversation whose replies were left inside the page they share with their "
              "prompts");
  cache.checkInvariants();
}

// A point that leaves memory for the SSD, its state reclaimed through a write or published there straight from its
// lane, writes no window K/V then: its tail's units stay in memory, held for it alone, until a need of pages takes
// them by writing their window parts, and then it holds no unit and is still a point. Its blocks' base pages stay,
// and a resume reads back its tail's window parts alone, into the lane's own pages.
void testAPointOnTheSsdHoldsItsWindowAsPartsOrUnits() {
  constexpr kv::Components window = kv::componentBit(kv::Component::Window);
  constexpr kv::Components both = kv::componentBit(kv::Component::Base) | window;
  for (const bool straight : {false, true}) {
    const std::string how = straight ? "published straight to the SSD: " : "reclaimed to the SSD: ";
    test::TestKvTier tier(false, 200);
    tier.capacity = 16;
    tier.transferLimit = 8;
    Windowed windowed(&tier);
    engine::Cache &cache = windowed.cache;
    auto control = std::make_shared<TransferControl>();
    control->ready = true;
    const std::vector<uint32_t> prompt = Windowed::prompt(4100, 4);
    cache.beginRequest(1);
    windowed.run(1, prompt, 4);
    const uint64_t point = cache.blockAt(1, 4 * KvCache::pageTokens);
    if (straight)
      require(cache.publishStateToDisk(point, [&](std::function<void()>) { return writeState(control); }, false, 1),
              how + "the publication was refused");
    else
      cache.publishCompositeState(point, std::make_shared<TieredState>(control), false, 1);
    cache.endRequest(1);
    if (!straight)
      require(test::stateStep(cache).gave(), how + "the state did not leave memory");
    static_cast<void>(cache.pollTransfers());
    require(tier.demotions == 0 && cache.snapshot().stateCache.bytes == 0 &&
                cache.snapshot().stateCache.diskBytes == 100 && cache.snapshot().window->windowUnits == 2,
            how + "the point's state did not go to the SSD alone, its tail's units held in memory (" +
                std::to_string(tier.demotions) + " K/V writes, " +
                std::to_string(cache.snapshot().window->windowUnits) + " units)");
    cache.checkInvariants();
    // A need of the units' pages writes their window parts, and their base
    // parts with them, and once they land the units are free.
    for (int step = 0; step < 8 && cache.snapshot().window->windowUnits; ++step) {
      static_cast<void>(test::takeStep(cache, test::kInServiceGrowth, {.pages = 2 * Windowed::kUnitPages}));
      tier.complete();
      static_cast<void>(cache.pollTransfers());
    }
    const CacheSnapshot demoted = cache.snapshot();
    require(demoted.window->windowUnits == 0 && demoted.pool.pagesPrefix == 4 &&
                demoted.stateCache.entries == 1 && demoted.stateCache.diskBytes == 100 &&
                std::ranges::count_if(tier.writes, [&](const auto &write) { return write.parts == both; }) == 2 &&
                tier.writes.size() == 2,
            how + "the need did not take the units by writing their window parts, the point and the base pages kept (" +
                std::to_string(demoted.window->windowUnits) + " units, " + std::to_string(demoted.pool.pagesPrefix) +
                " cached pages, " + std::to_string(demoted.stateCache.entries) + " states, " +
                std::to_string(tier.writes.size()) + " writes)");
    cache.checkInvariants();
    // The resume reads the state and the tail's window parts alone.
    cache.beginRequest(2);
    CacheLookup resume = cache.lookup(prompt, {});
    checkWindowReadAdmission(windowed, tier, 2, resume, 2 * Windowed::kUnitPages);
    require(resume.state && resume.resumeBoundary() == 4 * KvCache::pageTokens &&
                admitRestore(cache, 2, resume).granted(),
            how + "the demoted point did not resume");
    const PageTableState table = cache.pageTable(2);
    require(tier.restoredParts == std::vector<kv::Components>{window, window} &&
                table.windows[0][1] == kv::kAbsentPage && table.windows[0][2] != kv::kAbsentPage &&
                table.windows[1][3] != kv::kAbsentPage && cache.kvRestoreStatus(2) == KvRestoreStatus::Pending,
            how + "the resume did not read its tail's window parts alone into the lane's pages (" +
                std::to_string(tier.restoredParts.size()) + " reads)");
    tier.complete();
    static_cast<void>(cache.pollTransfers());
    require(cache.kvRestoreStatus(2) == KvRestoreStatus::None && cache.snapshot().window->windowUnits == 0,
            how + "the window parts' reads did not land, or the blocks took the lane's units with no point in memory");
    static_cast<void>(cache.cutPageTable(2));
    cache.checkInvariants();
    resume = {};
    cache.endRequest(2);
    cache.checkInvariants();
  }
}

// A read of a tail block's window part into the lane's own pages holds every page it touches until it lands: the
// unit pages it fills, and the block's base page, whose extent the tier reads for the block's spans. A device need
// meanwhile compacts no extent that holds one, though the base page of the deepest block is alone in its extent; once
// the read lands the next need empties that extent, and the request's pages follow.
void testACompactionLeavesThePagesAWindowPartsReadTouches() {
  test::TestKvTier tier(false, 200);
  tier.capacity = 16;
  tier.transferLimit = 8;
  Windowed windowed(&tier);
  engine::Cache &cache = windowed.cache;
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  // A point on the SSD whose tail's window parts are there too, its blocks' base pages in memory.
  const std::vector<uint32_t> prompt = Windowed::prompt(4100, 4);
  cache.beginRequest(1);
  windowed.run(1, prompt, 4);
  cache.publishCompositeState(cache.blockAt(1, 4 * KvCache::pageTokens), std::make_shared<TieredState>(control), false,
                              1);
  cache.endRequest(1);
  require(test::stateStep(cache).gave(), "fixture: the state did not leave memory");
  static_cast<void>(cache.pollTransfers());
  for (int step = 0; step < 8 && cache.snapshot().window->windowUnits; ++step) {
    static_cast<void>(test::takeStep(cache, test::kInServiceGrowth, {.pages = 2 * Windowed::kUnitPages}));
    tier.complete();
    static_cast<void>(cache.pollTransfers());
  }
  require(!cache.snapshot().window->windowUnits && cache.snapshot().pool.pagesPrefix == 4,
          "fixture: the tail's units did not leave for their window parts");
  cache.beginRequest(2);
  CacheLookup resume = cache.lookup(prompt, {});
  require(resume.state && admitRestore(cache, 2, resume).granted() &&
              cache.kvRestoreStatus(2) == KvRestoreStatus::Pending,
          "fixture: the resume did not read its tail's window parts");
  const PageTableState table = cache.pageTable(2);
  std::set<uint32_t> touched;
  for (uint32_t index = 2; index < 4; ++index) {
    touched.insert(table.pages[index]);
    for (const std::vector<uint32_t> &window : table.windows)
      touched.insert(window[index]);
  }
  const uint32_t deepest = table.pages[3];
  for (bool gave = true; gave;)
    gave = test::releaseStep(cache).gave();
  require(std::ranges::none_of(windowed.storage.copies, [&](const kv::PageCopy &copy) { return touched.contains(copy.from); }),
          "a compaction moved a page a window part's read touches");
  tier.complete();
  require(cache.pollTransfers() && cache.kvRestoreStatus(2) == KvRestoreStatus::None, "the reads did not land");
  const size_t moved = windowed.storage.copies.size();
  require(test::releaseStep(cache).gave() && windowed.storage.copies.size() == moved + 1 &&
              windowed.storage.copies.back().from == deepest &&
              cache.pageTable(2).pages[3] == windowed.storage.copies.back().to,
          "once the reads landed, a need did not empty the extent of the deepest block's base page");
  cache.checkInvariants();
  resume = {};
  cache.endRequest(2);
  cache.checkInvariants();
}

// Two lanes that resume one point each read its tail's window parts into their own units. When one lane's read of a
// block fails while the other's waits for the tier, the waiting read fails with it, as a restore's waiters do: the
// poisoned block's copy went (KvCache::poison), and the tier is asked for nothing of it. Its unit pages come back, and
// the place the failed read held goes to the next waiting read, of the other block, which lands.
void testAWindowPartsReadThatWaitsFailsWithAnotherLanesReadOfItsBlock() {
  test::TestKvTier tier(false, 200);
  tier.capacity = 16;
  tier.transferLimit = 8;
  Windowed windowed(&tier);
  engine::Cache &cache = windowed.cache;
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  const std::vector<uint32_t> prompt = Windowed::prompt(4100, 4);
  cache.beginRequest(1);
  windowed.run(1, prompt, 4);
  cache.publishCompositeState(cache.blockAt(1, 4 * KvCache::pageTokens), std::make_shared<TieredState>(control), false,
                              1);
  cache.endRequest(1);
  require(test::stateStep(cache).gave(), "fixture: the state did not leave memory");
  static_cast<void>(cache.pollTransfers());
  for (int step = 0; step < 8 && cache.snapshot().window->windowUnits; ++step) {
    static_cast<void>(test::takeStep(cache, test::kInServiceGrowth, {.pages = 2 * Windowed::kUnitPages}));
    tier.complete();
    static_cast<void>(cache.pollTransfers());
  }
  require(!cache.snapshot().window->windowUnits && cache.snapshot().pool.pagesPrefix == 4,
          "fixture: the tail's units did not leave for their window parts");
  const uint32_t free = windowed.pool.freePageCount();
  cache.beginRequest(2);
  CacheLookup first = cache.lookup(prompt, {});
  require(first.state && admitRestore(cache, 2, first).granted() && tier.restores == 2,
          "fixture: the first lane did not read its tail's two window parts");
  const std::shared_ptr<test::TestKvTier::Transfer> failing = tier.transfers[tier.transfers.size() - 2];
  const uint32_t other = tier.restoredPages.back();
  // The tier is full: the second lane's reads of the same blocks wait.
  tier.transferLimit = tier.inFlight();
  cache.beginRequest(3);
  CacheLookup second = cache.lookup(prompt, {});
  require(second.state && admitRestore(cache, 3, second).granted() && tier.restores == 2 &&
              cache.kvRestoreStatus(3) == KvRestoreStatus::Pending,
          "fixture: the second lane's reads did not wait for the tier");
  // The first lane's read of the first block fails, which frees its place.
  failing->ready = true;
  failing->success = false;
  static_cast<void>(cache.pollTransfers());
  require(cache.kvRestoreStatus(2) == KvRestoreStatus::Failed && cache.kvRestoreStatus(3) == KvRestoreStatus::Failed &&
              tier.restores == 3 && tier.restoredPages.back() == other &&
              cache.snapshot().kvTier.restoreFailures == 1,
          "the waiting read of the block whose read failed did not fail with it, or the other block's did not start (" +
              std::to_string(tier.restores) + " reads started)");
  tier.complete();
  require(cache.pollTransfers() && cache.snapshot().kvTier.restores == 2, "the other block's reads did not land");
  first = {};
  second = {};
  cache.endRequest(2);
  cache.endRequest(3);
  require(windowed.pool.freePageCount() == free + 2 && cache.snapshot().pool.pagesPrefix == 2,
          "the read that failed waiting kept its unit pages, or the poisoned block and the one below it kept their "
          "base pages");
  cache.checkInvariants();
}

// A promotion's copy is a claim that may reclaim (Engine::promotedCopy): here it moves another state to the SSD,
// whose tail shared a block with the promoted state's, and that block gives its unit up, its window part on the
// SSD. The promoted state's tail takes the units it needs once its copy is made, the lane's for that block too:
// a tail taken before the copy offered none for a block that held its unit then.
void testAPromotionTakesItsTailAfterItsCopyReclaims() {
  test::TestKvTier tier(false, 200);
  tier.capacity = 32;
  tier.transferLimit = 16;
  Windowed windowed(&tier);
  engine::Cache &cache = windowed.cache;
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  const auto settle = [&] {
    tier.complete();
    static_cast<void>(cache.pollTransfers());
  };
  const std::vector<uint32_t> prompt = Windowed::prompt(4500, 5);
  std::vector<uint32_t> four(prompt.begin(), prompt.begin() + 4 * KvCache::pageTokens + 1);
  // A point at the fourth block goes to the SSD, and its tail's window parts after it.
  cache.beginRequest(1);
  windowed.run(1, prompt, 4);
  const uint64_t point = cache.blockAt(1, 4 * KvCache::pageTokens);
  cache.publishCompositeState(point, std::make_shared<TieredState>(control), false, 1);
  cache.endRequest(1);
  require(test::stateStep(cache).gave(), "fixture: the point did not leave memory");
  settle();
  for (int step = 0; step < 8 && cache.snapshot().window->windowUnits; ++step) {
    static_cast<void>(test::takeStep(cache, test::kInServiceGrowth, {.pages = 2 * Windowed::kUnitPages}));
    settle();
  }
  require(cache.snapshot().window->windowUnits == 0, "fixture: the point's units were not written");
  // A conversation resumes there, the point promoted, and goes on a block; its state at the fifth block holds the
  // fourth block's unit. The point leaves memory again: its copy stands, and the third block's unit goes.
  PromotionTicket ticket;
  cache.beginRequest(2);
  CacheLookup resume = cache.lookup(four, {});
  require(resume.state && admitRestore(cache, 2, resume).granted(), "fixture: the point did not resume");
  settle();
  cache.promoteState(resume, [&] { return ticket.snapshot(); }, 2);
  resume = {};
  windowed.run(2, prompt, 5);
  cache.publishCompositeState(cache.blockAt(2, 5 * KvCache::pageTokens), std::make_shared<TieredState>(control), false,
                              2);
  cache.endRequest(2);
  require(test::stateStep(cache).gave() && !cache.stateResident(point), "fixture: the point did not leave memory");
  settle();
  // A second conversation resumes at the point. Its promotion's copy moves the deeper state to the SSD.
  cache.beginRequest(3);
  resume = cache.lookup(four, {});
  require(resume.state && admitRestore(cache, 3, resume).granted(), "the point did not resume again");
  settle();
  cache.promoteState(resume, [&] {
    require(test::stateStep(cache).gave(), "the copy's claim took no state");
    settle();
    return ticket.snapshot();
  }, 3);
  require(cache.stateResident(point), "the point was not promoted");
  cache.checkInvariants();
  resume = {};
  cache.endRequest(3);
  cache.checkInvariants();
}

// A write into a block's copy makes room on a full quota from other copies, never from the copy it adds its part
// to, which the write holds: room from it would free nothing, and the write would count as a rewrite. A point
// copied ahead (its state and its chain's base parts) leaves memory with its tail's units held; a newer
// conversation is copied ahead too, and the quota holds just what both hold. A need of one unit's pages writes its
// window part into the oldest copy: the room comes from the next copies, and nothing is written again.
void testAWriteMakesNoRoomFromItsOwnCopy() {
  constexpr kv::Components window = kv::componentBit(kv::Component::Window);
  test::TestKvTier tier(false, 200);
  tier.capacity = 32;
  tier.transferLimit = 16;
  const auto budget = std::make_shared<model::DiskBudget>(1 << 20);
  tier.budget = budget;
  Windowed windowed(&tier);
  engine::Cache &cache = windowed.cache;
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  const auto copyAhead = [&](uint64_t id, const std::vector<uint32_t> &prompt, uint32_t pages) {
    cache.beginRequest(id);
    windowed.run(id, prompt, pages);
    const uint64_t point = cache.blockAt(id, pages * KvCache::pageTokens);
    cache.publishCompositeState(point, std::make_shared<TieredState>(control), false, id);
    PersistStatus status = PersistStatus::Started;
    for (int step = 0; step < 16 && status != PersistStatus::Durable; ++step) {
      status = cache.persist(point);
      tier.complete();
      static_cast<void>(cache.pollTransfers());
    }
    cache.endRequest(id);
    require(status == PersistStatus::Durable, "fixture: a point was not copied ahead");
    return point;
  };
  const uint64_t point = copyAhead(1, Windowed::prompt(4700, 2), 2);
  require(test::stateStep(cache).gave() && !cache.stateResident(point) && cache.snapshot().window->windowUnits == 2,
          "fixture: the point did not leave memory, its tail's units held");
  static_cast<void>(copyAhead(2, Windowed::prompt(4800, 4), 4));
  budget->setLimitBytes(budget->usedBytes());
  const size_t writes = tier.writes.size();
  static_cast<void>(test::takeStep(cache, test::kInServiceGrowth, {.pages = Windowed::kUnitPages}));
  tier.complete();
  static_cast<void>(cache.pollTransfers());
  require(tier.writes.size() == writes + 1 && tier.writes.back().parts == window &&
              cache.snapshot().kvTier.rewrites == 0 && cache.snapshot().stateCache.entries == 2,
          "the write of a window part into its block's copy took room from that copy (" +
              std::to_string(tier.writes.size() - writes) + " writes, " +
              std::to_string(cache.snapshot().kvTier.rewrites) + " rewrites)");
  cache.checkInvariants();
}

// A copy ahead copies a point: on a persistent tier its state, its chain's base parts and its own tail's window
// parts, which a restart needs, and no other block's window part although another point's tail holds that block's
// unit; on a temporary tier its state and its chain's base parts alone, the window K/V written only when its units
// must leave memory.
void testACopyAheadWritesItsOwnTailOnAPersistentTierAlone() {
  constexpr kv::Components base = kv::componentBit(kv::Component::Base);
  constexpr kv::Components both = base | kv::componentBit(kv::Component::Window);
  for (const bool persistent : {true, false}) {
    const std::string tierName = persistent ? "persistent: " : "temporary: ";
    test::TestKvTier tier(persistent, 200);
    tier.capacity = 32;
    tier.transferLimit = 16;
    Windowed windowed(&tier);
    engine::Cache &cache = windowed.cache;
    auto control = std::make_shared<TransferControl>();
    control->ready = true;
    const std::vector<uint32_t> prompt = Windowed::prompt(4300, 8);
    cache.beginRequest(1);
    windowed.run(1, prompt, 8);
    cache.publishCompositeState(cache.blockAt(1, 4 * KvCache::pageTokens), std::make_shared<TieredState>(control),
                                false, 1);
    const uint64_t point = cache.blockAt(1, 8 * KvCache::pageTokens);
    cache.publishCompositeState(point, std::make_shared<TieredState>(control), false, 1);
    PersistStatus status = PersistStatus::Started;
    for (int step = 0; step < 16 && status != PersistStatus::Durable; ++step) {
      status = cache.persist(point);
      tier.complete();
      static_cast<void>(cache.pollTransfers());
    }
    require(status == PersistStatus::Durable, tierName + "the point was not copied ahead");
    std::vector<kv::Components> parts(9, 0);
    for (size_t index = 0; index < tier.writes.size(); ++index)
      for (uint32_t pages = 1; pages <= 8; ++pages)
        if (tier.blocks[index].front() == cache.pageTable(1).pages[pages - 1])
          parts[pages] |= tier.writes[index].parts;
    const std::vector<kv::Components> expected =
        persistent ? std::vector<kv::Components>{0, base, base, base, base, base, base, both, both}
                   : std::vector<kv::Components>{0, base, base, base, base, base, base, base, base};
    require(parts == expected, tierName +
                                   "the copy ahead did not write the chain's base parts and, on a persistent tier "
                                   "alone, its own tail's window parts");
    cache.endRequest(1);
    cache.checkInvariants();
  }
}

// A lane at the memory wall takes the units of the points behind it on its chain that are not history, which it
// demotes to the SSD rather than delete: here its head-most point, where another branch of the conversation parted.
// The point's state is written, its window K/V once its units must leave memory, and a return to that turn resumes
// from the SSD. Nothing of the lane's own newest point, whose units its window shares, is written.
void testALaneAtTheWallDemotesThePointsBehindIt() {
  test::TestKvTier tier(false, 200);
  tier.capacity = 32;
  tier.transferLimit = 16;
  Windowed windowed(&tier);
  windowed.storage.budgetPages = 28;
  engine::Cache &cache = windowed.cache;
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  control->capacity = 8;
  const auto branch = [](uint32_t from, uint32_t pages) {
    std::vector<uint32_t> tokens = Windowed::prompt(4700, 4);
    tokens.pop_back();
    const std::vector<uint32_t> rest = Windowed::prompt(from, pages - 4);
    tokens.insert(tokens.end(), rest.begin(), rest.end());
    return tokens;
  };
  const std::vector<uint32_t> parted = branch(20000, 6), running = branch(30000, 12);
  cache.beginRequest(2);
  windowed.run(2, parted, 4);
  const uint64_t turn = cache.blockAt(2, 4 * KvCache::pageTokens);
  cache.publishCompositeState(turn, std::make_shared<TieredState>(control), false, 2);
  // The parted branch went on from a point of its own (a finished request's last point alone supersedes nothing):
  // two points, which the SSD takes too.
  for (const uint32_t pages : {5u, 6u}) {
    windowed.run(2, parted, pages);
    cache.publishCompositeState(cache.blockAt(2, pages * KvCache::pageTokens), std::make_shared<TieredState>(control),
                                false, 2);
  }
  cache.endRequest(2);
  cache.beginRequest(1);
  windowed.step(1, running, 8);
  static_cast<void>(cache.cutPageTable(1));
  require(cache.blockAt(1, 4 * KvCache::pageTokens) == turn, "fixture: the lane does not share the parting turn");
  const uint64_t newest = cache.blockAt(1, 8 * KvCache::pageTokens);
  cache.publishCompositeState(newest, std::make_shared<TieredState>(control), false, 1);
  require(!cache.newestPoint(newest) || cache.newestPoint(turn), "fixture: the parting turn is history");
  bool granted = false;
  for (int step = 0; step < 32 && !granted; ++step) {
    const TokenAdmission admission = cache.ensureTokens(1, 10 * KvCache::pageTokens + 1);
    granted = admission.granted();
    if (!granted)
      static_cast<void>(test::takeStep(cache, test::kInServiceGrowth, {.pages = admission.additionalPages}));
    tier.complete();
    static_cast<void>(cache.pollTransfers());
  }
  require(granted, "the lane's growth was not met");
  require(cache.stateResident(newest), "the lane's own newest point left memory");
  cache.checkInvariants();
  cache.endRequest(1);
  cache.beginRequest(3);
  std::vector<uint32_t> again(parted.begin(), parted.begin() + 4 * KvCache::pageTokens + 1);
  CacheLookup back = cache.lookup(again, {});
  require(back.state && back.resumeBoundary() == 4 * KvCache::pageTokens,
          "the turn behind the lane was deleted, not demoted to the SSD (" + std::to_string(back.resumeBoundary()) +
              " tokens resumed)");
  back = {};
  cache.endRequest(3);
  cache.checkInvariants();
}

// With the write budget spent, units held for a point on the SSD whose window parts are not written cannot leave
// through a write: a need of their pages gives that point up, and its units free with no write.
void testASpentWriteBudgetGivesUpAnSsdPointsUnwrittenUnits() {
  test::WriteBudget writes;
  test::TestKvTier tier(false, 200);
  tier.budget = writes.budget;
  tier.transferLimit = 8;
  test::TestKvStorage storage{192, 100, 4};
  KvPool pool{storage, 4};
  engine::Cache cache(pool, &tier, writes.budget, std::nullopt,
                      CacheWindowPolicy{Windowed::kWindowPages, Windowed::kUnitPages});
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  control->writeBudget = writes.budget;
  const std::vector<uint32_t> prompt = Windowed::prompt(4900, 4);
  cache.beginRequest(1);
  require(admitTokens(cache, 1, 4 * KvCache::pageTokens + 1).granted(), "fixture: the pages were refused");
  cache.publishCommittedBlocks(1, prompt, 4 * KvCache::pageTokens, {});
  const uint64_t point = cache.blockAt(1, 4 * KvCache::pageTokens);
  cache.publishCompositeState(point, std::make_shared<TieredState>(control), false, 1);
  cache.endRequest(1);
  require(test::stateStep(cache).gave() && cache.pollTransfers() && control->slots == 1 &&
              cache.snapshot().window->windowUnits == 2,
          "fixture: the point did not go to the SSD with its tail's units in memory");
  writes.spend();
  for (int step = 0; step < 8 && cache.snapshot().window->windowUnits; ++step) {
    static_cast<void>(test::takeStep(cache, test::kInServiceGrowth, {.pages = Windowed::kUnitPages}));
    tier.complete();
    static_cast<void>(cache.pollTransfers());
  }
  const CacheSnapshot after = cache.snapshot();
  require(after.window->windowUnits == 0 && tier.demotions == 0 && after.stateCache.entries == 0,
          "a spent budget wrote the units, or kept the point on units it cannot write (" +
              std::to_string(after.window->windowUnits) + " units, " + std::to_string(tier.demotions) + " writes, " +
              std::to_string(after.pool.pagesPrefix) + " cached pages)");
  cache.checkInvariants();
}

// The work of the walk on a full persistent tier of a windowed layout holding three conversations of 26K, 34K and
// 42K tokens (chains of 812 to 1,312 blocks), a restore point every 2,048 tokens copied ahead, the last
// conversation's lane running, and the same at twice and three times the size (up to 148 points): one peek and one
// take of a lane's need, and a whole claim as the ledger makes it (count, take, count again), visit in blocks and
// states (reachVisits: the counts' chains, the states, the searches of the tail releases and of history, the walks
// of a point's chain to see it landed) at most a constant times what the cache holds, its blocks and its states'
// tails. A count that judged every release of a stage afresh at each, each asking of history down a whole chain,
// grew as the square of the points (a claim of 4.5 s at three times this size), and an engine's tick with it; a
// search that walked each counted release's chain at each block of the history search visited 53 million here and
// stalled an engine for 30 s.
void testTheWalkOfAFullPersistentCacheCostsWhatItHolds() {
  constexpr uint32_t kWindow = 32, kUnit = 2;
  for (const uint32_t scale : {1u, 2u, 3u}) {
    test::TestKvTier tier(true, 200);
    auto budget = std::make_shared<model::DiskBudget>(uint64_t{1} << 20);
    tier.budget = budget;
    tier.transferLimit = 64;
    test::TestKvStorage storage{16384 * scale, 100, 64};
    KvPool pool{storage, 4};
    engine::Cache cache(pool, &tier, budget, std::nullopt, CacheWindowPolicy{kWindow, kUnit});
    auto control = std::make_shared<TransferControl>();
    control->ready = true;
    control->capacity = 1000;
    uint32_t blocks = 0, states = 0;
    for (uint64_t id = 1; id <= 3; ++id) {
      const uint32_t pages = scale * (26'000 + 8'000 * static_cast<uint32_t>(id - 1)) / KvCache::pageTokens;
      const std::vector<uint32_t> prompt = Windowed::prompt(static_cast<uint32_t>(id) * 100'000, pages);
      cache.beginRequest(id);
      require(admitTokens(cache, id, pages * KvCache::pageTokens + 1).granted(), "fixture: a conversation was refused");
      for (uint32_t at = 64; at <= pages; at += 64) {
        cache.publishCommittedBlocks(id, prompt, at * KvCache::pageTokens, {});
        const uint64_t point = cache.blockAt(id, at * KvCache::pageTokens);
        cache.publishCompositeState(point, std::make_shared<TieredState>(control), false, id);
        ++states;
        for (int step = 0; step < 64 && cache.persist(point) == PersistStatus::Started; ++step) {
          tier.complete();
          static_cast<void>(cache.pollTransfers());
        }
      }
      cache.publishCommittedBlocks(id, prompt, pages * KvCache::pageTokens, {});
      blocks += pages;
      if (id < 3)
        cache.endRequest(id);
    }
    const uint64_t holds = blocks + uint64_t{states} * kWindow;
    const VictimQuery query = test::query(test::kInServiceGrowth, {.pages = 64});
    const uint64_t before = cache.reachVisits();
    std::optional<engine::Victim> unit = cache.peek(query, nullptr);
    const uint64_t peeked = cache.reachVisits() - before;
    require(unit.has_value(), "fixture: the full cache offered nothing");
    static_cast<void>(cache.take(query, *unit));
    const uint64_t taken = cache.reachVisits() - before - peeked;
    const uint64_t claimFrom = cache.reachVisits();
    static_cast<void>(test::freeFromCache(cache, test::kInServiceGrowth, {.pages = 64}));
    const uint64_t claimed = cache.reachVisits() - claimFrom;
    // A claim of 64 pages takes up to that many units, each counted again.
    require(peeked <= 16 * holds && taken <= 16 * holds && claimed <= 16 * 64 * holds,
            "a peek visited " + std::to_string(peeked) + ", a take " + std::to_string(taken) + " and a claim " +
                std::to_string(claimed) + " blocks and states of a cache that holds " + std::to_string(blocks) +
                " blocks and " + std::to_string(states) + " tails of " + std::to_string(kWindow));
    std::cout << "walk of a full persistent cache holding " << holds << ": peek " << peeked << ", take " << taken
              << ", claim " << claimed << " visits\n";
    for (; tier.inFlight(); static_cast<void>(cache.pollTransfers()))
      tier.complete();
    cache.endRequest(3);
    cache.checkInvariants();
  }
}

// Conversations of `pages` pages apiece whose points went to the SSD alone: their tails' units stay in memory until
// their window parts are written, a block's unit each, and a need of pages writes them, oldest first.
struct SsdPoints final {
  test::TestKvTier tier;
  test::TestKvStorage storage;
  KvPool pool;
  engine::Cache cache;
  std::vector<uint64_t> points;

  SsdPoints(uint32_t count, uint32_t window, uint32_t unit, uint32_t pages)
      : tier(false, 100 * unit), storage{count * pages * (1 + unit) + 64, 100, 4}, pool{storage, 4},
        cache(pool, &tier, nullptr, std::nullopt, CacheWindowPolicy{window, unit}) {
    tier.capacity = 4096;
    tier.transferLimit = 64;
    auto control = std::make_shared<TransferControl>();
    control->ready = true;
    control->capacity = count;
    const uint32_t tokens = pages * KvCache::pageTokens;
    for (uint64_t id = 1; id <= count; ++id) {
      const std::vector<uint32_t> prompt = Windowed::prompt(static_cast<uint32_t>(id) * 10'000, pages);
      cache.beginRequest(id);
      require(admitTokens(cache, id, tokens + 1).granted(), "fixture: a conversation was refused");
      cache.publishCommittedBlocks(id, prompt, tokens, {});
      points.push_back(cache.blockAt(id, tokens));
      cache.publishCompositeState(points.back(), std::make_shared<TieredState>(control), false, id);
      cache.endRequest(id);
    }
    while (cache.snapshot().stateCache.bytes) {
      require(test::stateStep(cache).gave(), "fixture: a point did not leave memory");
      static_cast<void>(cache.pollTransfers());
    }
    require(units() == count * std::min(window, pages) && tier.demotions == 0 &&
                cache.snapshot().stateCache.entries == count,
            "fixture: the points did not go to the SSD alone with their tails' units in memory");
  }
  [[nodiscard]] uint32_t units() const { return cache.snapshot().window->windowUnits; }
  [[nodiscard]] uint64_t asked() const { return cache.snapshot().kvTier.demotionsRefused; }
};

std::string gaveText(const FreeResult &result) {
  return std::to_string(static_cast<int>(result.outcome)) + "/" + std::to_string(result.nowBytes) + "/" +
         std::to_string(result.laterBytes) + "/" + std::to_string(result.pages) + "/" +
         std::to_string(result.stateBuffers) + "/" + std::to_string(result.nettedBytes) + "/" +
         std::to_string(result.nettedCredited);
}

// A tier with no room for another write refuses each until a transfer lands, and none lands within a take. A walk
// that asked the tier of each unit held unwritten in turn, and a count that searched below each for a point that
// keeps it, worked by the units the cache holds at every peek, take and count, though the first unit's answer was
// every unit's: with a 64-page window and the tier's write slots full, refusals by the million and ticks of
// seconds. With the tier's one write in flight, a take and a claim over 32 points of 8 units ask the tier as often
// as over 8, twice (of the first unit, then of the first leaf), give the same, and like a peek visit what the
// points added hold, no unit once for each point below it; and a start's exchange that has the cache write what it
// lacks (Cache::writeAhead), which retries ten times a second, asks a tier it would wait for nothing.
void testAFullWriteShareAsksOnceForUnwrittenUnits() {
  constexpr uint32_t kUnit = 2;
  struct Work final {
    uint32_t units = 0;
    uint64_t peeked = 0, taken = 0, claimed = 0, takeAsked = 0, claimAsked = 0, aheadAsked = 0;
    FreeResult take, claim;
  };
  const auto run = [&](uint32_t points) {
    SsdPoints s(points, 8, kUnit, 8);
    engine::Cache &cache = s.cache;
    Work work;
    work.units = s.units();
    // One unit's write takes the tier's only share, and stays in flight.
    s.tier.writeLimits[static_cast<size_t>(WriteClass::Reclaim)] = 1;
    static_cast<void>(test::takeStep(cache, test::kInServiceGrowth, {.pages = kUnit}));
    require(s.tier.demotions == 1 && s.tier.inFlight() == 1 && !s.tier.canDemote(WriteClass::Reclaim),
            "fixture: no write filled the tier's share (" + std::to_string(s.tier.demotions) + " writes)");
    const VictimQuery query = test::query(test::kInServiceGrowth, {.pages = 4 * kUnit});
    uint64_t visits = cache.reachVisits(), refusals = s.asked();
    static_cast<void>(cache.peek(query, nullptr));
    work.peeked = cache.reachVisits() - visits;
    require(s.asked() == refusals, "a peek asked the tier for a write");
    visits = cache.reachVisits();
    work.take = test::takeStep(cache, test::kInServiceGrowth, {.pages = 4 * kUnit});
    work.taken = cache.reachVisits() - visits;
    work.takeAsked = s.asked() - refusals;
    visits = cache.reachVisits(), refusals = s.asked();
    work.claim = test::freeFromCache(cache, test::kInServiceGrowth, {.pages = 4 * kUnit});
    work.claimed = cache.reachVisits() - visits;
    work.claimAsked = s.asked() - refusals;
    // An exchange that lacks more than the write in flight returns.
    MemoryLedger ledger;
    ledger.addSource(cache);
    const Need start{.bytes = 1000, .unheldStateBuffer = true, .afterStart = true};
    refusals = s.asked();
    ledger.writeAhead({.cls = ClaimClass::Start, .requestId = points + 1, .timing = NeedTiming::Immediate}, start,
                      start.bytes, MemoryPressure::Warning);
    work.aheadAsked = s.asked() - refusals;
    require(s.tier.demotions == 1 && s.units() == work.units && cache.snapshot().stateCache.entries == points,
            "a full tier started a write, or a unit or a point went while it was full");
    cache.checkInvariants();
    for (; s.tier.inFlight(); static_cast<void>(cache.pollTransfers()))
      s.tier.complete();
    cache.checkInvariants();
    return work;
  };
  const Work fewer = run(8), more = run(32);
  const auto text = [&](const Work &work) {
    return std::to_string(work.units) + " units: peek " + std::to_string(work.peeked) + ", take " +
           std::to_string(work.taken) + ", claim " + std::to_string(work.claimed) + " visits; the tier asked " +
           std::to_string(work.takeAsked) + " and " + std::to_string(work.claimAsked) + " times, an exchange " +
           std::to_string(work.aheadAsked) + "; gave " + gaveText(work.take) + " and " + gaveText(work.claim);
  };
  std::cout << "walk of a full write share: " << text(fewer) << "; " << text(more) << "\n";
  require(gaveText(fewer.take) == gaveText(more.take) && gaveText(fewer.claim) == gaveText(more.claim) &&
              more.take.outcome == FreeOutcome::Pending && more.claim.outcome == FreeOutcome::Pending,
          "a take or a claim of a full tier gave something else over more points: " + text(fewer) + "; " +
              text(more));
  require(more.takeAsked <= 2 && fewer.takeAsked == more.takeAsked && fewer.claimAsked == more.claimAsked,
          "a full tier was asked once a unit: " + text(fewer) + "; " + text(more));
  require(!fewer.aheadAsked && !more.aheadAsked,
          "an exchange asked a full tier for the write it waits for: " + text(fewer) + "; " + text(more));
  // A count and a walk visit what the cache holds, so each grows with the points: by less than a visit for each
  // block and unit added, a count or a walk; a peek counts, a take counts and walks, a claim does both again.
  const uint64_t added = 2 * uint64_t{more.units - fewer.units};
  require(more.peeked <= fewer.peeked + added && more.taken <= fewer.taken + 2 * added &&
              more.claimed <= fewer.claimed + 4 * added,
          "a full tier's walk worked by the units it holds: " + text(fewer) + "; " + text(more));
}

// The units of a point a request waits to resume from are kept: no reclaim short of what is in use writes them,
// and a count leaves them out of what it reaches. With every point in use and room in the tier, a claim of that
// reach asks nothing of the tier and writes nothing. A count that searched below each unit for the point that
// keeps it visited a window's blocks for each unit of each point, 32 for each of 32 here; it climbs each point's
// tail once. A peek and a take over 32 such points visit, past those over 8, fewer than three blocks for each
// block and unit added.
void testACountFindsKeptUnitsFromThePointsInUse() {
  constexpr uint32_t kWindow = 32, kUnit = 2;
  constexpr ClaimSpec kOrdinary{.cls = ClaimClass::InService, .reach = ReclaimClass::Ordinary};
  struct Work final {
    uint32_t units = 0;
    uint64_t peeked = 0, taken = 0;
    FreeResult take;
  };
  const auto run = [&](uint32_t points) {
    SsdPoints s(points, kWindow, kUnit, kWindow);
    engine::Cache &cache = s.cache;
    std::vector<StateUse> uses;
    for (const uint64_t point : s.points)
      uses.push_back(cache.useState(point));
    Work work;
    work.units = s.units();
    uint64_t visits = cache.reachVisits();
    static_cast<void>(cache.peek(test::query(kOrdinary, {.pages = 4 * kUnit}), nullptr));
    work.peeked = cache.reachVisits() - visits;
    visits = cache.reachVisits();
    work.take = test::takeStep(cache, kOrdinary, {.pages = 4 * kUnit});
    work.taken = cache.reachVisits() - visits;
    require(!s.asked() && !s.tier.demotions && s.units() == work.units &&
                cache.snapshot().stateCache.entries == points,
            "a unit of a point in use was written or asked for, or a point went");
    cache.checkInvariants();
    return work;
  };
  const Work fewer = run(8), more = run(32);
  const auto text = [&](const Work &work) {
    return std::to_string(work.units) + " units: peek " + std::to_string(work.peeked) + ", take " +
           std::to_string(work.taken) + " visits; gave " + gaveText(work.take);
  };
  std::cout << "count of kept units: " << text(fewer) << "; " << text(more) << "\n";
  require(gaveText(fewer.take) == gaveText(more.take) && !more.take.gave(),
          "a take beside points in use gave something: " + text(fewer) + "; " + text(more));
  const uint64_t added = 2 * uint64_t{more.units - fewer.units};
  require(more.peeked <= fewer.peeked + 3 * added && more.taken <= fewer.taken + 3 * added,
          "a count searched below each unit for the point that keeps it: " + text(fewer) + "; " + text(more));
}

// The count of a windowed cache with no SSD, where every release evicts its state: three conversations of 3,000,
// 5,000 and 8,000 blocks (100K to 260K tokens), a state every 64 blocks (250 states), the last conversation's lane
// running, and claims of 64 pages as a tick makes them (count, take, count again). A count stops once it covers the
// need (Cache::reach), so a claim visits what it frees, not what the cache holds: the same claims with twice and four
// times the states (a state every 32 and 16 blocks) visit no more than a constant per page claimed, and no more than
// twice what they visit at the first size. Its time is held to a tenth of stage 3's (32887698: 91 ms a claim in this
// shape; 70 to 84 ms on the M6 beside this branch's 0.1 to 0.25 ms). A count whose state-below test walked up from
// every evicted state at each block its history search visited stalled an engine's loop for 30 s in this shape; one
// that simulated every release the cache could make at every peek cost 176 ms a claim.
void testTheCountOfADeepCacheWithNoSsdCostsWhatItHolds() {
  constexpr uint32_t kWindow = 32, kUnit = 2, kClaim = 64;
  uint64_t first = 0;
  for (const uint32_t stride : {64u, 32u, 16u}) {
    test::TestKvStorage storage{48'000, 100, 64};
    KvPool pool{storage, 4};
    engine::Cache cache(pool, nullptr, nullptr, std::nullopt, CacheWindowPolicy{kWindow, kUnit});
    uint32_t blocks = 0, states = 0;
    const uint32_t lengths[] = {3'000, 5'000, 8'000};
    for (uint64_t id = 1; id <= 3; ++id) {
      const uint32_t pages = lengths[id - 1];
      const std::vector<uint32_t> prompt = Windowed::prompt(static_cast<uint32_t>(id) * 1'000'000, pages);
      cache.beginRequest(id);
      require(admitTokens(cache, id, pages * KvCache::pageTokens + 1).granted(),
              "fixture: a conversation was refused");
      for (uint32_t at = stride; at <= pages; at += stride) {
        cache.publishCommittedBlocks(id, prompt, at * KvCache::pageTokens, {});
        cache.publishCompositeState(cache.blockAt(id, at * KvCache::pageTokens), std::make_shared<TestState>(100),
                                    false, id);
        ++states;
      }
      cache.publishCommittedBlocks(id, prompt, pages * KvCache::pageTokens, {});
      blocks += pages;
      if (id < 3)
        cache.endRequest(id);
    }
    double worst = 0;
    uint64_t most = 0;
    for (int claim = 0; claim < 4; ++claim) {
      const uint64_t from = cache.reachVisits();
      const auto start = std::chrono::steady_clock::now();
      const FreeResult freed = test::freeFromCache(cache, test::kInServiceGrowth, {.pages = kClaim});
      worst =
          std::max(worst, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
      most = std::max(most, cache.reachVisits() - from);
      require(freed.pages >= kClaim, "fixture: a claim was not met");
    }
    first = first ? first : most;
    require(most <= 64 * kClaim && most <= 2 * first + 1024 && worst <= test::timeBound(9.1),
            "a claim visited " + std::to_string(most) + " blocks and states (" + std::to_string(first) +
                " at a state every 64 blocks) and took " + std::to_string(worst) + " ms in a cache that holds " +
                std::to_string(blocks) + " blocks and " + std::to_string(states) + " tails of " +
                std::to_string(kWindow));
    std::cout << "claims of a deep cache with no SSD holding " << states << " states: at most " << most
              << " visits, " << worst << " ms\n";
    cache.endRequest(3);
    cache.checkInvariants();
  }
}

// Two conversations of short turns on a persistent tier, each turn's prompt
// ending in a state the tier can write and each page of its reply in a
// state of no bytes that stays (Engine::publishStateBoundary keeps one a
// page so a reply cut off resumes where it was left). A host claim of bytes
// counts the cache again after nearly every take, and each count releases
// every one of those states: they free nothing, so no count ends early. A
// count that searched the chain to its root again after each release cost
// the square of the states and more, and the claim that many counts of it;
// the engine's loop answered nothing meanwhile.
// Then the same turns as the engine keeps them (Engine::kReplyTailStates): a
// reply's last 4 states, and of a reply a turn went on from its last alone.
// The states are the turns' and 4 a conversation, and the claim over the
// turns that held 896 states costs what one over a fifth of them did.
void testAClaimOverReplyStatesOfNoBytesCostsWhatItHolds() {
  constexpr uint32_t kWindow = 32, kUnit = 2, kPrompt = 2, kReply = 6, kTail = 4;
  for (const auto [tailed, turns] :
       {std::pair{false, 16u}, std::pair{false, 32u}, std::pair{false, 64u}, std::pair{true, 64u}}) {
    test::TestKvTier tier(true, 200);
    auto budget = std::make_shared<model::DiskBudget>(uint64_t{1} << 20);
    tier.budget = budget;
    tier.transferLimit = 64;
    test::TestKvStorage storage{16384, 100, 64};
    KvPool pool{storage, 4};
    engine::Cache cache(pool, &tier, budget, std::nullopt, CacheWindowPolicy{kWindow, kUnit});
    uint32_t states = 0, blocks = 0;
    uint64_t request = 0;
    auto control = std::make_shared<TransferControl>();
    control->ready = true;
    control->capacity = 100000;
    for (uint32_t conversation = 1; conversation <= 2; ++conversation) {
      std::vector<uint32_t> tokens;
      std::vector<StateCheckpoint> tail;
      for (uint32_t turn = 0; turn < turns; ++turn) {
        for (uint32_t token = 0; token < kPrompt * KvCache::pageTokens; ++token)
          tokens.push_back(conversation * 10'000'000 + static_cast<uint32_t>(tokens.size()));
        const auto pages = static_cast<uint32_t>(tokens.size() / KvCache::pageTokens);
        cache.beginRequest(++request);
        std::vector<uint32_t> asked = tokens;
        asked.push_back(1);
        CacheLookup lookup = cache.lookup(asked, {});
        if (lookup.state)
          require(admitRestore(cache, request, lookup).granted(), "fixture: a turn's restore was refused");
        lookup = {};
        // The turn goes on from the reply before it (Engine::retireReplyTail).
        for (size_t index = 0; index + 1 < tail.size(); ++index)
          static_cast<void>(cache.retireCheckpointState(tail[index]));
        tail.clear();
        require(admitTokens(cache, request, pages * KvCache::pageTokens + 1).granted(), "fixture: a prompt was refused");
        cache.publishCommittedBlocks(request, asked, pages * KvCache::pageTokens, {});
        const uint64_t replay = cache.blockAt(request, pages * KvCache::pageTokens);
        if (!cache.stateResident(replay)) {
          cache.publishCompositeState(replay, std::make_shared<TieredState>(control), false, request);
          ++states;
        }
        for (uint32_t page = 1; page <= kReply; ++page) {
          for (uint32_t token = 0; token < KvCache::pageTokens; ++token)
            tokens.push_back(conversation * 10'000'000 + static_cast<uint32_t>(tokens.size()));
          asked = tokens;
          asked.push_back(1);
          require(admitTokens(cache, request, (pages + page) * KvCache::pageTokens + 1).granted(),
                  "fixture: a reply was refused");
          cache.publishCommittedBlocks(request, asked, (pages + page) * KvCache::pageTokens, {});
          cache.noteReply(request, pages);
          const uint64_t block = cache.blockAt(request, (pages + page) * KvCache::pageTokens);
          cache.publishCompositeState(block, std::make_shared<TestState>(0), true, request);
          cache.markReply(cache.checkpointState(block));
          ++states;
          if (!tailed)
            continue;
          tail.push_back(cache.checkpointState(block));
          if (tail.size() > kTail) {
            static_cast<void>(cache.retireCheckpointState(tail.front()));
            tail.erase(tail.begin());
          }
        }
        cache.endRequest(request);
      }
      blocks += static_cast<uint32_t>(tokens.size() / KvCache::pageTokens);
    }
    for (; tier.inFlight(); static_cast<void>(cache.pollTransfers()))
      tier.complete();
    const StateCacheSnapshot held = cache.snapshot().stateCache;
    const uint32_t published = states;
    // Tailed: a turn's point, the last state of each reply a turn went on
    // from, and the newest reply's tail.
    states = tailed ? 2 * (turns + turns - 1 + kTail) : states;
    require(held.entries == states && held.checkpointEntries == (tailed ? states - 2 * turns : 2 * turns * kReply),
            "fixture: of " + std::to_string(published) + " states published " + std::to_string(held.entries) +
                " stayed, " + std::to_string(held.checkpointEntries) + " of them a reply's");
    // One count: within 4/3 of the square of the states it holds (5/4 before
    // 1.9.0's cached previousState, whose full claims run 11 times faster).
    uint64_t from = cache.reachVisits();
    const std::optional<engine::Victim> unit =
        cache.peek(test::query({.cls = engine::ClaimClass::Host}, {.bytes = 20000}), nullptr);
    const uint64_t counted = cache.reachVisits() - from;
    require(unit && counted <= uint64_t{states} * (tailed ? blocks - blocks / 8 : states + states / 3),
            "one count over " + std::to_string(states) + " states, " + std::to_string(held.checkpointEntries) +
                " of them a reply's of no bytes, visited " + std::to_string(counted) + " blocks and states");
    std::cout << "one count over " << states << " states, " << held.checkpointEntries
              << " of them a reply's of no bytes: " << counted << " visits\n";
    if (!tailed && turns != 16) {
      cache.checkInvariants();
      continue;
    }
    // The claim whole, at the size that stays quick where it fails. What
    // it frees is what it freed before the count was bounded.
    from = cache.reachVisits();
    const auto start = std::chrono::steady_clock::now();
    const FreeResult freed = test::freeFromCache(cache, {.cls = engine::ClaimClass::Host}, {.bytes = 20000});
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    const uint64_t visits = cache.reachVisits() - from;
    require(freed.outcome == FreeOutcome::Met && freed.pages == 196 && freed.nowBytes == 25600,
            "a claim over a reply's states of no bytes freed " + std::to_string(freed.pages) + " pages and " +
                std::to_string(freed.nowBytes) + " bytes");
    require(visits <= uint64_t{states} * (tailed ? 64 * blocks : 120 * states),
            "a claim over " + std::to_string(states) + " states, " + std::to_string(held.checkpointEntries) +
                " of them a reply's of no bytes, visited " + std::to_string(visits) + " blocks and states in " +
                std::to_string(ms) + " ms");
    std::cout << "a claim over " << states << " states, " << held.checkpointEntries
              << " of them a reply's of no bytes, on " << blocks << " blocks: " << visits << " visits, " << ms
              << " ms\n";
    for (; tier.inFlight(); static_cast<void>(cache.pollTransfers()))
      tier.complete();
    cache.checkInvariants();
  }
}

// A source beside the cache that counts the ledger's peeks of the cache and its takes, and a second source that
// offers units of the ledger's first stage, a page each, logging each take with the cache's free pages then.
struct CountingSource final : engine::VictimSource {
  engine::Cache &cache;
  mutable uint64_t peeks = 0;
  uint64_t takes = 0;
  explicit CountingSource(engine::Cache &each) : cache(each) {}
  std::string_view name() const noexcept override { return "counted cache"; }
  std::optional<engine::Victim> peek(const VictimQuery &query, const engine::Victim *after) const override {
    ++peeks;
    return cache.peek(query, after);
  }
  FreeResult take(const VictimQuery &query, const engine::Victim &victim) override {
    ++takes;
    return cache.take(query, victim);
  }
  std::array<uint32_t, kv::kPageForms> movesInto(const VictimQuery &query) const override {
    return cache.movesInto(query);
  }
};
struct PageSource final : engine::VictimSource {
  const KvPool &pool;
  uint32_t left;
  std::vector<uint32_t> taken;
  PageSource(const KvPool &each, uint32_t pages) : pool(each), left(pages) {}
  std::string_view name() const noexcept override { return "pages"; }
  std::optional<engine::Victim> peek(const VictimQuery &, const engine::Victim *after) const override {
    if (after || !left)
      return std::nullopt;
    return engine::Victim{.key = left, .pages = 1};
  }
  FreeResult take(const VictimQuery &, const engine::Victim &) override {
    --left;
    taken.push_back(pool.freePageCount(kv::PageForm::Full));
    return {.outcome = FreeOutcome::Met, .pages = 1};
  }
};

// A byte claim over overlapping windows. Only the last state of each
// conversation has a copy. Keep two lanes active and let no transfers land
// within the claim. The ledger must not price every tail again for each
// state it takes. A plain VictimSource forces a full peek after each take.
void testHostReclaimOfOverlappingWindows() {
  constexpr uint32_t kBlocks = 64, kTokens = kBlocks * KvCache::pageTokens, kExtent = 512;
  const auto run = [](uint32_t count, uint32_t window, uint32_t unit, bool fullPeeks) {
    test::TestKvTier tier(false, unit * 100);
    tier.transferLimit = 64;
    auto budget = std::make_shared<model::DiskBudget>(1ULL << 30);
    tier.budget = budget;
    test::TestKvStorage storage{65'536, 100, kExtent};
    KvPool pool{storage, 4};
    engine::Cache cache(pool, &tier, budget, std::nullopt, CacheWindowPolicy{window, unit});
    auto control = std::make_shared<TransferControl>();
    control->ready = true;
    control->capacity = count * 4;
    const auto tokens = [](uint32_t id) { return Windowed::prompt(id * 10'000, kBlocks); };
    for (uint32_t id = 1; id <= count; ++id) {
      cache.beginRequest(id);
      require(admitTokens(cache, id, kTokens + 1).granted(), "a chain did not fit the fixture");
      const auto prompt = tokens(id);
      for (uint32_t at = kTokens / 4; at <= kTokens; at += kTokens / 4) {
        cache.publishCommittedBlocks(id, prompt, at, {});
        cache.publishCompositeState(cache.blockAt(id, at), std::make_shared<TieredState>(control), false, id);
      }
      const auto point = cache.blockAt(id, kTokens);
      while (cache.persist(point) == PersistStatus::Started) {
        tier.complete();
        static_cast<void>(cache.pollTransfers());
      }
      require(cache.copyLanded(point, true), "the last state's copy did not land");
      if (id <= count - 2)
        cache.endRequest(id);
    }
    // At and around extent boundaries the coverage probe may stop
    // earlier than a take, but must agree with the full sequence of offers.
    for (const uint64_t demand : {1u, kExtent * 100u, kExtent * 100u + 1, count * kBlocks * unit * 100u}) {
      const VictimQuery query{.need = {.bytes = demand}};
      uint64_t covered = cache.copyingAheadBytes();
      for (auto offer = cache.peek(query, nullptr); offer; offer = cache.peek(query, &*offer))
        if (!offer->later)
          covered += offer->bytes;
      require(cache.needsWriteAhead(demand) == (covered < demand), "write-ahead changed at an extent boundary");
    }
    CountingSource reference{cache};
    MemoryLedger ledger;
    if (fullPeeks)
      ledger.addSource(reference);
    else
      ledger.addSource(cache);
    ledger.setReturning([&] { return cache.returning(); },
                        [&](std::span<const uint64_t> ids) { return cache.returningFor(ids); });
    const ClaimSpec host{.cls = ClaimClass::Host};
    const Need need{.bytes = 5 * kExtent * 100};
    const auto before = cache.reachVisits();
    const auto found = ledger.available(host, need, 0, MemoryPressure::Normal);
    const auto claim = ledger.open(host);
    const auto freed = ledger.free(claim, {.bytes = std::min(need.bytes, found)}, 0, MemoryPressure::Normal);
    ledger.close(claim);
    const auto visits = cache.reachVisits() - before;
    const auto held = cache.snapshot();
    require(found && held.stateCache.bytes < count * 4 * 100, "host did not reclaim states");
    for (; tier.inFlight(); static_cast<void>(cache.pollTransfers()))
      tier.complete();
    cache.endRequest(count - 1);
    cache.endRequest(count);
    cache.checkInvariants();
    std::vector<uint32_t> boundaries;
    for (uint32_t id = 1; id <= count; ++id)
      boundaries.push_back(cache.lookup(tokens(id), {}).resumeBoundary());
    const auto result = std::tuple{found, gaveText(freed), held.stateCache.bytes, held.stateCache.diskBytes,
                                   held.window->windowUnits, held.kvTier.demotions, boundaries};
    return std::pair{result, visits};
  };
  for (const auto &[window, unit] : {std::pair{16u, 3u}, {32u, 5u}, {64u, 3u}, {64u, 10u}}) {
    const auto [actual, visits] = run(32, window, unit, false);
    const auto [reference, full] = run(32, window, unit, true);
    require(actual == reference, "a fast head changed a host claim or a later turn's prefix");
    require(visits * 2 < full, "a host claim priced each step from scratch");
  }
  const auto [result, visits] = run(128, 64, 3, false);
  require(visits < 1'500'000, "an overlapping window claim revisited the cache " + std::to_string(visits) + " times");
}

// A busy state writer ahead of the disk-only windows used to restart
// both tail stages for each of the 64 KV writes. Keep four lanes active
// and mix checkpoints, ordinary replies and replies already on disk.
void testHostReclaimWithBusyWriters() {
  constexpr uint32_t kChains = 64, kBlocks = 64, kShared = 32, kStride = 16;
  test::TestKvTier tier(false, 300);
  tier.transferLimit = 64;
  auto budget = std::make_shared<model::DiskBudget>(1ULL << 30);
  tier.budget = budget;
  test::TestKvStorage storage{32768, 100, 512};
  KvPool pool{storage, 4};
  engine::Cache cache(pool, &tier, budget, std::nullopt, CacheWindowPolicy{kBlocks, 3});
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  control->capacity = kChains * 2;
  for (uint32_t id = 1; id <= kChains; ++id) {
    auto prompt = Windowed::prompt(id * 10'000, kBlocks);
    std::iota(prompt.begin(), prompt.begin() + kShared * KvCache::pageTokens, 1);
    cache.beginRequest(id);
    require(admitTokens(cache, id, kBlocks * KvCache::pageTokens + 1).granted(), "shared prompt did not fit");
    for (uint32_t at = kShared + kStride; at <= kBlocks; at += kStride) {
      cache.publishCommittedBlocks(id, prompt, at * KvCache::pageTokens, {});
      const uint64_t point = cache.blockAt(id, at * KvCache::pageTokens);
      if (at == kBlocks && id % 3 == 0) {
        const auto write = [&](std::function<void()>) { return writeState(control); };
        require(cache.publishStateToDisk(point, write, false, id) && cache.pollTransfers(), "reply did not land");
      } else {
        cache.publishCompositeState(point, std::make_shared<TieredState>(control), id % 20 == 1, id);
      }
      if (at == kBlocks) {
        cache.noteReply(id, kBlocks - kStride);
        cache.markReply(cache.checkpointState(point));
        cache.keepReply(cache.checkpointState(point));
      }
    }
    if (id <= kChains - 4)
      cache.endRequest(id);
  }
  for (uint32_t pass = 1; pass <= 3; ++pass) {
    const auto before = cache.reachVisits();
    const auto result = test::freeFromCache(cache, {.cls = ClaimClass::Host}, {.bytes = 8 * 512 * 100});
    const auto visits = cache.reachVisits() - before;
    require(tier.demotions == pass * tier.transferLimit && !result.nowBytes, "a batch stalled or credited a write early");
    require(visits < 200'000, "a busy tier repeated the tail scan: " + std::to_string(visits));
    tier.complete();
    static_cast<void>(cache.pollTransfers());
    cache.checkInvariants();
  }
  for (uint32_t id = kChains - 3; id <= kChains; ++id)
    cache.endRequest(id);
  cache.checkInvariants();
}

// A claim of many pages on a full persistent cache (the walk's cost test's shape at three times its size) counts
// once for its unit, not once a page: the ledger peeks a few times however many pages it claims, as a take of the
// cache's first phase takes reclaims up to the claim's lack within its unit's count, and the claim visits what it
// frees. Taken a step at a time, a claim of 1,280 pages peeked 1,286 times and held an engine's tick 523 ms on the
// 48 GB Mac. The ledger's order across sources is the same as a step at a time: a source of units of the same first
// stage given after the cache is taken from only once the cache's first phase gives nothing, and given before it,
// first, whichever way the cache takes.
void testAClaimOfManyPagesCountsOnceForItsUnit() {
  constexpr uint32_t kWindow = 32, kUnit = 2, kScale = 3;
  struct Shape final {
    test::TestKvTier tier{true, 200};
    std::shared_ptr<model::DiskBudget> budget = std::make_shared<model::DiskBudget>(uint64_t{1} << 20);
    test::TestKvStorage storage{16384 * kScale, 100, 64};
    KvPool pool{storage, 4};
    engine::Cache cache{pool, &tier, budget, std::nullopt, CacheWindowPolicy{kWindow, kUnit}};
    explicit Shape(uint32_t stride = 64) {
      tier.budget = budget;
      tier.transferLimit = 64;
      auto control = std::make_shared<TransferControl>();
      control->ready = true;
      control->capacity = 1000;
      for (uint64_t id = 1; id <= 3; ++id) {
        const uint32_t pages = kScale * (26'000 + 8'000 * static_cast<uint32_t>(id - 1)) / KvCache::pageTokens;
        const std::vector<uint32_t> prompt = Windowed::prompt(static_cast<uint32_t>(id) * 100'000, pages);
        cache.beginRequest(id);
        require(admitTokens(cache, id, pages * KvCache::pageTokens + 1).granted(),
                "fixture: a conversation was refused");
        for (uint32_t at = stride; at <= pages; at += stride) {
          cache.publishCommittedBlocks(id, prompt, at * KvCache::pageTokens, {});
          const uint64_t point = cache.blockAt(id, at * KvCache::pageTokens);
          cache.publishCompositeState(point, std::make_shared<TieredState>(control), false, id);
          for (int step = 0; step < 64 && cache.persist(point) == PersistStatus::Started; ++step) {
            tier.complete();
            static_cast<void>(cache.pollTransfers());
          }
        }
        cache.publishCommittedBlocks(id, prompt, pages * KvCache::pageTokens, {});
        if (id < 3)
          cache.endRequest(id);
      }
    }
    ~Shape() {
      for (; tier.inFlight(); static_cast<void>(cache.pollTransfers()))
        tier.complete();
      cache.endRequest(3);
      cache.checkInvariants();
    }
  };
  constexpr uint32_t kClaim = 1280;
  // A claim as the engine makes it, through a ledger whose sources are the counted cache and, when given, a source
  // of pages before or after it.
  const auto claim = [](Shape &shape, CountingSource &counted, PageSource *pages, bool pagesFirst,
                         const engine::Need &need = {.pages = kClaim}) {
    engine::MemoryLedger ledger;
    if (pages && pagesFirst)
      ledger.addSource(*pages);
    ledger.addSource(counted);
    if (pages && !pagesFirst)
      ledger.addSource(*pages);
    ledger.setReturning([&shape] { return shape.cache.returning(); },
                        [&shape](std::span<const uint64_t> ids) { return shape.cache.returningFor(ids); });
    const engine::ClaimId id = ledger.open(test::kInServiceGrowth);
    const FreeResult freed = ledger.free(id, need, 0, engine::MemoryPressure::Normal);
    ledger.close(id);
    return freed;
  };
  {
    Shape shape;
    CountingSource counted{shape.cache};
    const uint64_t from = shape.cache.reachVisits();
    const FreeResult freed = claim(shape, counted, nullptr, false);
    const uint64_t visits = shape.cache.reachVisits() - from;
    require(freed.pages >= kClaim && counted.peeks <= 16 && visits <= uint64_t{512} * kClaim,
            "a claim of " + std::to_string(kClaim) + " pages freed " + std::to_string(freed.pages) + " in " +
                std::to_string(counted.takes) + " takes, peeking " + std::to_string(counted.peeks) +
                " times and visiting " + std::to_string(visits));
    std::cout << "a claim of " << kClaim << " pages: " << counted.peeks << " peeks, " << counted.takes << " takes, "
              << visits << " visits\n";
  }
  // A device need in place (memory the engine refused for pages of the need's form), the claim of the 48 GB Mac's
  // 1,004-round tick: on a windowed cache with no SSD, each step a leaf, its steps go on by pages. And the same with a
  // window of 1,024 pages on a cache whose spare is less than one step's most (2,051 pages, a window's units), as
  // Inkling's on the 48 GB Mac: with one step's most as the margin of every step, each take stopped after a step, as
  // the next one could free a window of units past the count, and the claim went round the ledger once a step (357
  // peeks); each step past the first now takes a unit only if what that unit frees fits what is left of the count.
  for (const bool wide : {false, true}) {
    test::TestKvStorage storage{48'000, 100, 64};
    KvPool pool{storage, 4};
    engine::Cache cache(pool, nullptr, nullptr, std::nullopt, CacheWindowPolicy{wide ? 1024u : kWindow, kUnit});
    for (uint64_t id = 1; id <= 3; ++id) {
      const uint32_t pages = wide ? (id < 3 ? 300 : 200) : 3'000 + 2'000 * static_cast<uint32_t>(id - 1);
      const std::vector<uint32_t> prompt = Windowed::prompt(static_cast<uint32_t>(id) * 1'000'000, pages);
      cache.beginRequest(id);
      require(admitTokens(cache, id, pages * KvCache::pageTokens + 1).granted(), "fixture: a conversation was refused");
      for (uint32_t at = 64; at <= pages; at += 64) {
        cache.publishCommittedBlocks(id, prompt, at * KvCache::pageTokens, {});
        cache.publishCompositeState(cache.blockAt(id, at * KvCache::pageTokens), std::make_shared<TestState>(100),
                                    false, id);
      }
      cache.publishCommittedBlocks(id, prompt, pages * KvCache::pageTokens, {});
      if (id < 3)
        cache.endRequest(id);
    }
    CountingSource counted{cache};
    engine::MemoryLedger ledger;
    ledger.addSource(counted);
    ledger.setReturning([&cache] { return cache.returning(); },
                        [&cache](std::span<const uint64_t> ids) { return cache.returningFor(ids); });
    const engine::ClaimId id = ledger.open(test::kInServiceGrowth);
    const uint64_t from = cache.reachVisits();
    const FreeResult freed =
        ledger.free(id, {.bytes = uint64_t{kClaim} * storage.bytesPerPage(kv::PageForm::Full), .pages = kClaim}, 0,
                    engine::MemoryPressure::Normal);
    ledger.close(id);
    const uint64_t visits = cache.reachVisits() - from;
    require(freed.outcome == FreeOutcome::Met && counted.peeks <= 16 && visits <= uint64_t{512} * kClaim,
            "in place, a claim of " + std::to_string(kClaim) + " pages freed " + std::to_string(freed.pages) +
                " pages and " + std::to_string(freed.nowBytes) + " bytes in " + std::to_string(counted.takes) +
                " takes, peeking " + std::to_string(counted.peeks) + " times and visiting " + std::to_string(visits));
    std::cout << "a claim of " << kClaim << " pages in place" << (wide ? ", a wide window" : "") << ": "
              << counted.peeks << " peeks, " << counted.takes << " takes, " << visits << " visits, " << freed.pages
              << " pages\n";
    cache.endRequest(3);
    cache.checkInvariants();
  }
  // In place on the full persistent shape, with a point every 64 blocks and every 16 (four times the points, each
  // copied to the SSD): a step's walk resumes past the phases a leaf's going leaves as they were (takeOldest), so a
  // claim visits a bounded number a page, whatever the points. Walking each step from the head, it visited every
  // point's tail release a step, 32K visits a step on the 48 GB Mac. The rc's 140 and 90 a page held the denser
  // points to twice the sparser's; sparse history, which keeps windowed history too (Cache::writeWindowsAhead), asks
  // at each step how the history it meets leaves, down its chain to the copy it spaces from: 184 and 1,028 a page,
  // bounded at 256 and 1,280; its 1,280-page claim takes 3.2 and 13.5 ms on the M6 (1.7.5: cache those answers).
  {
    std::array<uint64_t, 2> perPage{};
    for (const uint32_t stride : {64u, 16u}) {
      Shape shape{stride};
      // The points' RAM copies go first, their copies on the SSD staying: the claim's steps are leaves, as on the
      // 48 GB Mac.
      for (int step = 0; step < 4096 && test::takeStep(shape.cache, test::kInServiceGrowth, {.stateBuffers = 1}).gave();
           ++step) {
      }
      CountingSource counted{shape.cache};
      const uint64_t from = shape.cache.reachVisits();
      // Its bytes more than the cache holds: its pages meet it.
      const auto started = std::chrono::steady_clock::now();
      const FreeResult freed = claim(shape, counted, nullptr, false, {.bytes = uint64_t{1} << 40, .pages = kClaim});
      const double ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
      const uint64_t visits = shape.cache.reachVisits() - from;
      perPage[stride == 16] = visits / std::max<uint32_t>(freed.pages, 1);
      require(freed.outcome == FreeOutcome::Met && counted.peeks <= 16,
              "in place on the persistent shape, a claim peeked " + std::to_string(counted.peeks) + " times");
      std::cout << "a claim of " << kClaim << " pages in place, a point every " << stride << " blocks: "
                << counted.peeks << " peeks, " << counted.takes << " takes, " << visits << " visits, "
                << freed.pages << " pages, " << ms << " ms\n";
    }
    require(perPage[0] <= 256 && perPage[1] <= 1280,
            "in place, a claim visited " + std::to_string(perPage[0]) + " a page with a point every 64 blocks and " +
                std::to_string(perPage[1]) + " with one every 16");
  }
  for (const bool pagesFirst : {false, true}) {
    std::array<std::vector<uint32_t>, 2> logs;
    std::array<uint32_t, 2> freedPages{};
    for (const bool bounded : {true, false}) {
      Shape shape;
      shape.cache.boundCounts(bounded);
      CountingSource counted{shape.cache};
      PageSource pages{shape.pool, 8};
      freedPages[bounded] = claim(shape, counted, &pages, pagesFirst).pages;
      logs[bounded] = pages.taken;
    }
    require(logs[0] == logs[1] && freedPages[0] == freedPages[1],
            std::string("the source of pages given ") + (pagesFirst ? "before" : "after") +
                " the cache was taken from " + std::to_string(logs[1].size()) + " times as the cache took steps up "
                "to the lack, " + std::to_string(logs[0].size()) + " times a step at a time");
  }
}

// A tail release's search costs a window a candidate, not a window of windows: three conversations of 3,100 blocks
// with a state every 64 blocks, on a window of 32 pages (Inkling's 1,024 tokens) and of 128, with a temporary tier
// and the states in RAM, and with a persistent one, the states copied and their RAM copies gone. (Sparse history
// writes one history point in 256 pages, whose tail's units wait for their window parts: a window past 256 pages
// would hold every unit so.) A claim of 1,280 pages in place
// visits a bounded number a page it frees, and a device claim's count of what it reaches (its peeks) a window and
// sparse history's reach (Cache::kSparseHistoryTokens of its chain, 128 blocks) a state at most, whatever the
// window. Judging each block of a tail by the states within a window below it walked afresh
// (unitPoints) cost a window of windows a candidate: at 1,024 pages, 21,114 visits a page and 20.6 million a peek
// on the temporary shape, where this search visits 298 and 714K (the M6's Inkling ticks of 246 to 598 ms at the
// memory wall, 40 to 133 million visits each). The same holds at the least spacing --cache-history-spacing takes
// (Cache::kSparseHistoryFloorTokens, one history point in 128 pages here); at half of it the temporary tier with
// a window of 128 freed 184 pages of the claim at 40,569 visits a page, and with every point written 56 to 120.
void testATailSearchCostsItsWindow() {
  constexpr uint32_t kUnit = 2, kChain = 3'100, kStride = 64, kClaim = 1280;
  for (const uint32_t spacing : {engine::Cache::kSparseHistoryTokens, engine::Cache::kSparseHistoryFloorTokens})
  for (const uint32_t window : {32u, 128u})
    for (const bool persistent : {false, true}) {
      test::TestKvTier tier{persistent, 200};
      auto budget = std::make_shared<model::DiskBudget>(uint64_t{1} << 20);
      tier.budget = budget;
      tier.transferLimit = 64;
      test::TestKvStorage storage{49'152, 100, 64};
      KvPool pool{storage, 4};
      engine::Cache cache{pool, &tier, budget, std::nullopt, CacheWindowPolicy{window, kUnit}};
      cache.sparseHistory(spacing);
      auto control = std::make_shared<TransferControl>();
      control->ready = true;
      control->capacity = 1000;
      uint32_t states = 0;
      for (uint64_t id = 1; id <= 3; ++id) {
        const std::vector<uint32_t> prompt = Windowed::prompt(static_cast<uint32_t>(id) * 1'000'000, kChain);
        cache.beginRequest(id);
        require(admitTokens(cache, id, kChain * KvCache::pageTokens + 1).granted(), "fixture: a conversation was refused");
        for (uint32_t at = kStride; at <= kChain; at += kStride, ++states) {
          cache.publishCommittedBlocks(id, prompt, at * KvCache::pageTokens, {});
          const uint64_t point = cache.blockAt(id, at * KvCache::pageTokens);
          cache.publishCompositeState(point, std::make_shared<TieredState>(control), false, id);
          for (int step = 0; persistent && step < 64 && cache.persist(point) == PersistStatus::Started; ++step) {
            tier.complete();
            static_cast<void>(cache.pollTransfers());
          }
        }
        cache.publishCommittedBlocks(id, prompt, kChain * KvCache::pageTokens, {});
        if (id < 3)
          cache.endRequest(id);
      }
      for (int step = 0; persistent && step < 4096 &&
                         test::takeStep(cache, test::kInServiceGrowth, {.stateBuffers = 1}).gave();
           ++step) {
      }
      // The count of a device claim by bytes, as the ledger peeks it.
      const VictimQuery bytes = test::query(test::kInServiceGrowth, {.bytes = uint64_t{kClaim} * 6400});
      uint64_t from = cache.reachVisits();
      uint32_t peeks = 0;
      for (std::optional<engine::Victim> unit = cache.peek(bytes, nullptr); unit; unit = cache.peek(bytes, &*unit))
        ++peeks;
      const uint64_t counted = (cache.reachVisits() - from) / std::max<uint32_t>(peeks, 1);
      CountingSource source{cache};
      engine::MemoryLedger ledger;
      ledger.addSource(source);
      ledger.setReturning([&cache] { return cache.returning(); },
                          [&cache](std::span<const uint64_t> ids) { return cache.returningFor(ids); });
      const engine::ClaimId id = ledger.open(test::kInServiceGrowth);
      from = cache.reachVisits();
      const FreeResult freed =
          ledger.free(id, {.bytes = uint64_t{1} << 40, .pages = kClaim}, 0, engine::MemoryPressure::Normal);
      ledger.close(id);
      const uint64_t perPage = (cache.reachVisits() - from) / std::max<uint32_t>(freed.pages, 1);
      std::cout << "a tail search at a spacing of " << spacing << " on a window of " << window
                << (persistent ? ", persistent" : ", temporary") << ": " << counted << " visits a peek of " << states
                << " states, " << perPage << " a page of " << freed.pages << " in place\n";
      const uint64_t reach = window + spacing / KvCache::pageTokens;
      require(freed.pages >= kClaim && perPage <= 2048 && counted <= uint64_t{8} * states * reach + 65'536,
              "a tail search at a spacing of " + std::to_string(spacing) + " on a window of " +
                  std::to_string(window) + " freed " + std::to_string(freed.pages) + " pages, visited " +
                  std::to_string(counted) + " a peek and " + std::to_string(perPage) + " a page");
      for (; tier.inFlight(); static_cast<void>(cache.pollTransfers()))
        tier.complete();
      cache.endRequest(3);
      cache.checkInvariants();
    }
}

// A full quota gives up first the window parts no point on the SSD needs: of a durable point given up on the SSD,
// its tail's window parts go before any copy of a block, whose base parts stay.
void testAFullQuotaGivesUpUnneededWindowPartsFirst() {
  test::TestKvTier tier(true, 200);
  auto budget = std::make_shared<model::DiskBudget>(1000);
  tier.budget = budget;
  tier.transferLimit = 16;
  test::TestKvStorage storage{192, 100, 4};
  KvPool pool{storage, 4};
  engine::Cache cache(pool, &tier, budget, std::nullopt,
                      CacheWindowPolicy{Windowed::kWindowPages, Windowed::kUnitPages});
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  const auto pointAt = [&](uint64_t id, uint32_t first, uint32_t pages) {
    const std::vector<uint32_t> prompt = Windowed::prompt(first, pages);
    cache.beginRequest(id);
    require(admitTokens(cache, id, pages * KvCache::pageTokens + 1).granted(), "fixture: the pages were refused");
    cache.publishCommittedBlocks(id, prompt, pages * KvCache::pageTokens, {});
    const uint64_t point = cache.blockAt(id, pages * KvCache::pageTokens);
    cache.publishCompositeState(point, std::make_shared<TieredState>(control), false, id);
    PersistStatus status = PersistStatus::Started;
    for (int step = 0; step < 16 && status == PersistStatus::Started; ++step) {
      status = cache.persist(point);
      tier.complete();
      static_cast<void>(cache.pollTransfers());
    }
    cache.endRequest(id);
    return std::pair{point, status};
  };
  const auto [first, durable] = pointAt(1, 4500, 4);
  require(durable == PersistStatus::Durable && cache.snapshot().kvTier.diskBytes == 4 * 100 + 2 * 200,
          "fixture: the first point was not copied whole (" + std::to_string(cache.snapshot().kvTier.diskBytes) +
              " bytes)");
  cache.invalidateState(first);
  const auto [second, written] = pointAt(2, 9500, 2);
  const CacheSnapshot after = cache.snapshot();
  // The second point, two blocks in two parts each, takes the room of the
  // first point's two window parts.
  require(written == PersistStatus::Durable && after.kvTier.diskBlocks == 6 && after.kvTier.diskBytes == 1000 &&
              budget->usedBytes() == after.kvTier.diskBytes,
          "the quota did not give up an unneeded window part first, every block's copy kept (" +
              std::to_string(after.kvTier.diskBlocks) + " copies, " + std::to_string(after.kvTier.diskBytes) +
              " bytes)");
  cache.checkInvariants();
}

// A persistent tier's durable point is history only once the point below it has landed whole, at each point of that
// point's copy, so that a crash always leaves a point a restart takes back. A head at page 2, a Durable point at page
// 4, the next point at page 8: (0) in RAM alone; (1) its state's write in flight; (2) its state landed; (3) its four
// pages' copies in flight; (4) two of them landed; (5) all landed. The point at page 4 stays a point until the one
// at page 8 has landed whole.
void testADurablePointIsHistoryOnlyOnceTheNextHasLandedWhole() {
  std::string failures;
  for (uint32_t point = 0; point <= 5; ++point) {
    test::TestKvTier tier(true, 200);
    tier.capacity = 32;
    Windowed windowed(&tier);
    engine::Cache &cache = windowed.cache;
    auto control = std::make_shared<TransferControl>();
    control->ready = true;
    auto later = std::make_shared<TransferControl>();
    const std::vector<uint32_t> prompt = Windowed::prompt(8000, 24);
    cache.beginRequest(1);
    windowed.run(1, prompt, 2);
    cache.noteHead(windowed.publish(1, 2));
    windowed.run(1, prompt, 4);
    const uint64_t durable = cache.blockAt(1, 4 * KvCache::pageTokens);
    cache.publishCompositeState(durable, std::make_shared<TieredState>(control), false, 1);
    PersistStatus status = PersistStatus::Started;
    for (int step = 0; step < 16 && status != PersistStatus::Durable; ++step) {
      status = cache.persist(durable);
      tier.complete();
      static_cast<void>(cache.pollTransfers());
    }
    require(status == PersistStatus::Durable, "fixture: the first point was not made durable");
    windowed.run(1, prompt, 8);
    const uint64_t deeper = cache.blockAt(1, 8 * KvCache::pageTokens);
    cache.publishCompositeState(deeper, std::make_shared<TieredState>(later), false, 1);
    const size_t writes = tier.transfers.size();
    if (point >= 1) {
      status = cache.persist(deeper);
      static_cast<void>(cache.pollTransfers());
    }
    if (point >= 2) {
      later->ready = true;
      static_cast<void>(cache.pollTransfers());
    }
    if (point >= 3) {
      tier.transferLimit = 8;
      for (int step = 0; step < 3; ++step) {
        status = cache.persist(deeper);
        static_cast<void>(cache.pollTransfers());
      }
      require(tier.transfers.size() == writes + 4 && tier.inFlight() == 4,
              "fixture: the deeper point's four page copies are not in flight");
    }
    for (size_t landed = 0; point >= 4 && landed < (point == 4 ? 2u : 4u); ++landed)
      tier.transfers[writes + landed]->ready = true;
    if (point >= 4)
      static_cast<void>(cache.pollTransfers());
    if (point == 5)
      require(cache.persist(deeper) == PersistStatus::Durable, "fixture: the deeper point did not land whole");
    // The lane runs on: its chain reaches the deeper point, its own.
    if (cache.newestPoint(durable) != (point < 5))
      failures += "point " + std::to_string(point) + ": the durable point is " +
                  (point < 5 ? "history before the next has landed whole; " : "still a point once the next landed; ");
    cache.endRequest(1);
    for (; tier.inFlight(); static_cast<void>(cache.pollTransfers()))
      tier.complete();
  }
  require(failures.empty(), failures);
}

// With no SSD cache, two conversations that take turns in a full pool of 12 pages, each needing a page the other
// holds. A page need takes the other's leaf and the state on it, and no history state: on a layout without windows
// a history state holds no page, so taking it frees nothing the need lacks and costs its conversation the state it
// falls back to. Each turn then resumes at the state nearest below the tip it lost.
void testAPageNeedTakesNoHistoryThatHoldsNoPage() {
  test::TestKvStorage storage{16, 100, 1};
  KvPool pool{storage, 4};
  engine::Cache cache(pool, nullptr, nullptr);
  storage.budgetPages = 12;
  uint64_t id = 0;
  // One turn, admitted the way the engine admits it; returns the tokens it resumed from.
  const auto turn = [&](const std::vector<uint32_t> &prompt) {
    std::vector<uint32_t> asked = prompt;
    asked.push_back(7);
    cache.beginRequest(++id);
    uint32_t resumed = 0;
    {
      CacheLookup lookup = cache.lookup(asked, {});
      resumed = lookup.resumeBoundary();
      require(!lookup.state || admitLikeEngine(cache, [&] { return cache.restoreRequest(id, lookup); }).granted(),
              "fixture: a restore was refused");
    }
    const auto pages = static_cast<uint32_t>(prompt.size());
    require(admitLikeEngine(cache, [&] { return cache.ensureTokens(id, pages); }).granted(),
            "a turn's page was refused");
    cache.publishCommittedBlocks(id, prompt, pages, {});
    const uint64_t block = cache.blockAt(id, pages);
    cache.endRequest(id);
    if (!cache.reuseStoredState(block))
      cache.publishCompositeState(block, std::make_shared<TestState>(100), false);
    return resumed;
  };
  const auto pagesFrom = [](uint32_t first, uint32_t pages) {
    std::vector<uint32_t> tokens(pages * KvCache::pageTokens);
    std::iota(tokens.begin(), tokens.end(), first);
    return tokens;
  };
  std::vector<uint32_t> first = pagesFrom(1000, 4), second = pagesFrom(5000, 4);
  static_cast<void>(turn(first));
  static_cast<void>(turn(second));
  for (uint32_t step = 0; step < 6; ++step) {
    std::vector<uint32_t> &prompt = step % 2 ? second : first;
    const auto before = static_cast<uint32_t>(prompt.size());
    const std::vector<uint32_t> more = pagesFrom(9000 + 100 * step, 1);
    prompt.insert(prompt.end(), more.begin(), more.end());
    const uint32_t resumed = turn(prompt);
    require(step < 2 || resumed + KvCache::pageTokens >= before,
            "turn " + std::to_string(step) + " resumed at token " + std::to_string(resumed) +
                ", not at the state nearest below its lost tip (" + std::to_string(before - KvCache::pageTokens) +
                ")");
  }
  cache.checkInvariants();
}

// With no SSD cache, a conversation whose second turn renders the first reply otherwise, in a full pool of 5 pages.
// The second turn holds its prompt's state in use, as the engine does; the first reply's end state is then history,
// the newest state no request uses, and it sits on a leaf: the pool's one page no request holds. The second turn's
// next page takes that leaf with the state on it, as the ledger counts it, rather than be refused with the page in
// memory.
void testAPageNeedTakesTheLeafUnderHistoryThatHoldsNoPage() {
  test::TestKvStorage storage{16, 100, 1};
  KvPool pool{storage, 4};
  engine::Cache cache(pool, nullptr, nullptr);
  storage.budgetPages = 5;
  const auto pagesFrom = [](uint32_t first, uint32_t pages) {
    std::vector<uint32_t> tokens(pages * KvCache::pageTokens);
    std::iota(tokens.begin(), tokens.end(), first);
    return tokens;
  };
  const auto publish = [&](uint64_t id, const std::vector<uint32_t> &tokens) {
    require(admitTokens(cache, id, tokens.size()).granted(), "fixture: a turn's pages were refused");
    cache.publishCommittedBlocks(id, tokens, tokens.size(), {});
    cache.publishCompositeState(cache.blockAt(id, tokens.size()), std::make_shared<TestState>(100), false);
  };
  // The first turn: a prompt of 2 pages and a reply of one, with a state at the end of each.
  const std::vector<uint32_t> prompt = pagesFrom(1000, 2);
  std::vector<uint32_t> reply = prompt;
  const std::vector<uint32_t> replied = pagesFrom(50'000, 1);
  reply.insert(reply.end(), replied.begin(), replied.end());
  cache.beginRequest(1);
  publish(1, prompt);
  publish(1, reply);
  cache.noteReply(1, static_cast<uint32_t>(prompt.size() / KvCache::pageTokens));
  cache.endRequest(1);
  // The second turn renders the reply otherwise, resuming at the prompt's end.
  std::vector<uint32_t> next = prompt;
  const std::vector<uint32_t> rendered = pagesFrom(60'000, 2);
  next.insert(next.end(), rendered.begin(), rendered.end());
  std::vector<uint32_t> asked = next;
  asked.push_back(7);
  cache.beginRequest(2);
  CacheLookup lookup = cache.lookup(asked, {});
  require(lookup.state && lookup.resumeBoundary() == prompt.size() && admitRestore(cache, 2, lookup).granted(),
          "fixture: the second turn did not resume at the prompt's end");
  publish(2, next);
  const StateUse replayPoint = cache.useState(cache.blockAt(2, next.size()));
  require(cache.snapshot().stateCache.entries == 3 && storage.allocatedBytes() == 5 * 100,
          "fixture: the pool is not full of 5 pages under 3 states");
  const Admitted grown = admitTokens(cache, 2, next.size() + 1);
  require(grown.granted(), "a turn's next page was refused (ledger outcome " +
                               std::to_string(static_cast<int>(grown.ledger)) +
                               ") while the pool's one page no request holds is a leaf under a history state");
  cache.checkInvariants();
  cache.endRequest(2);
}

// A state whose disk copy draws on the quota the KV copies draw on, as the state file's slots do.
class QuotaState final : public CompositeState {
public:
  QuotaState(std::shared_ptr<model::DiskBudget> budget, bool disk) : budget_(std::move(budget)), disk_(disk) {}
  ~QuotaState() override {
    if (disk_)
      budget_->release(bytes());
  }
  uint64_t bytes() const noexcept override { return 18; }
  uint64_t residentBytes() const noexcept override { return disk_ ? 0 : bytes(); }
  bool writable() const noexcept override { return !disk_; }
  bool canOffload() const noexcept override { return !disk_; }
  std::unique_ptr<StateOffload> offload(std::function<void()>) const override { return shelve(); }
  std::unique_ptr<StateOffload> persist(std::function<void()>) const override { return shelve(); }

private:
  std::unique_ptr<StateOffload> shelve() const {
    if (!budget_->reserve(bytes()))
      return {};
    struct Written final : StateOffload {
      std::shared_ptr<const CompositeState> disk;
      bool ready() const noexcept override { return true; }
      bool finish() override { return true; }
      const std::shared_ptr<const CompositeState> &state() const noexcept override { return disk; }
    };
    auto written = std::make_unique<Written>();
    written->disk = std::make_shared<QuotaState>(budget_, true);
    return written;
  }
  std::shared_ptr<model::DiskBudget> budget_;
  bool disk_;
};

// A full quota of 168 B, shared by the KV copies (100 B a slot) and the states' (18 B each), holds the copy of a
// chain a queued request restores and a conversation's state, on the SSD alone, whose leaf waits for a copy. Another
// state's write is in flight. A request's page reaches that leaf: making room for its copy gives up the state the
// leaf was kept for and still finds no slot. Nothing needs the leaf any more, so it goes now and the request has its
// page, rather than wait for a write that frees nothing it lacks.
void testALeafWhoseStateLeftMakingRoomForItsCopyGoesNow() {
  test::TestKvTier tier;
  auto budget = std::make_shared<model::DiskBudget>(168);
  tier.budget = budget;
  test::TestKvStorage storage{4, 100, 1};
  storage.budgetPages = 3;
  KvPool pool{storage, 0};
  engine::Cache cache(pool, &tier, budget);
  const auto conversation = [&](uint64_t id, uint32_t first, uint32_t pages, std::shared_ptr<CompositeState> state) {
    std::vector<uint32_t> tokens(pages * KvCache::pageTokens + 1);
    std::iota(tokens.begin(), tokens.end(), first);
    cache.beginRequest(id);
    require(admitTokens(cache, id, pages * KvCache::pageTokens).granted(), "fixture: a conversation was refused");
    const uint64_t tail = test::publishBlocks(cache, id, tokens, pages * KvCache::pageTokens);
    cache.endRequest(id);
    cache.publishCompositeState(tail, std::move(state), false);
    return tokens;
  };
  // The queued request's chain: its state and its leaf's copy on the SSD.
  auto written = std::make_shared<TransferControl>();
  written->ready = true;
  const std::vector<uint32_t> queued = conversation(1, 1000, 1, std::make_shared<TieredState>(written));
  require(test::stateStep(cache).gave() && cache.pollTransfers(), "fixture: the queued chain's state was not written");
  demoteLeaves(cache, tier, 1);
  cache.setWantedChains({cache.probe(queued, {}).restoredChain()});
  // The conversation whose state the quota holds, and one whose state's write stays in flight.
  static_cast<void>(conversation(2, 5000, 2, std::make_shared<QuotaState>(budget, false)));
  require(test::stateStep(cache).gave() && cache.pollTransfers(), "fixture: the conversation's state was not written");
  auto pending = std::make_shared<TransferControl>();
  static_cast<void>(conversation(3, 9000, 1, std::make_shared<TieredState>(pending)));
  static_cast<void>(test::stateStep(cache));
  require(cache.writesInFlight() && budget->usedBytes() == 118 &&
              pool.freePageCount() == 0,
          "fixture: the quota, the pool or the write in flight is not as described (" +
              std::to_string(budget->usedBytes()) + " B used, " + std::to_string(pool.freePageCount()) +
              " pages free)");
  cache.beginRequest(4);
  const Admitted page = admitTokens(cache, 4, KvCache::pageTokens);
  require(page.granted(), "a request's page waited (ledger outcome " + std::to_string(static_cast<int>(page.ledger)) +
                              ") for a write in flight while the leaf it reached was needed by nothing");
  cache.endRequest(4);
  cache.setWantedChains({});
  cache.checkInvariants();
}

// A host claim for an extent's bytes, which waits for no landing, beside a demotion in flight whose page would
// complete an extent with 3 of the 7 free pages: its take frees a page of a conversation and releases an extent. The
// ledger never counted that landing for the host, so the release counts in full and the claim takes nothing more:
// one extent leaves, and the other conversations stay cached.
void testAReleaseCountsAgainstNoLandingTheClaimWasNotCredited() {
  test::TestKvTier tier;
  tier.capacity = 8;
  test::TestKvStorage storage{16, 100, 4};
  storage.budgetPages = 16;
  KvPool pool{storage, 0};
  engine::Cache cache(pool, &tier, nullptr);
  const auto conversation = [&](uint64_t id, uint32_t first, uint32_t pages, uint32_t extra,
                                std::shared_ptr<CompositeState> state) {
    std::vector<uint32_t> tokens(pages * KvCache::pageTokens + 1);
    std::iota(tokens.begin(), tokens.end(), first);
    cache.beginRequest(id);
    require(admitTokens(cache, id, (pages + extra) * KvCache::pageTokens).granted(),
            "fixture: a conversation was refused");
    const uint64_t tail = test::publishBlocks(cache, id, tokens, pages * KvCache::pageTokens);
    cache.endRequest(id);
    cache.publishCompositeState(tail, std::move(state), false);
    return tokens;
  };
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  const std::vector<uint32_t> written = conversation(1, 1000, 1, 0, std::make_shared<TieredState>(control));
  require(test::stateStep(cache).gave() && cache.pollTransfers(), "fixture: the first state was not written");
  const FreeResult demoting = test::evictStep(cache);
  require(demoting.outcome == FreeOutcome::Pending && tier.demotions == 1,
          "fixture: the first leaf's demotion did not start");
  const std::vector<uint32_t> later = conversation(2, 5000, 4, 11, std::make_shared<TestState>(100));
  const std::vector<uint32_t> newest = conversation(3, 9000, 4, 0, std::make_shared<TestState>(100));
  require(pool.freePageCount() == 7 && pool.allocatedExtents(kv::PageForm::Full) == 4,
          "fixture: the pool does not hold 7 free pages in 4 extents (" + std::to_string(pool.freePageCount()) + ")");
  const uint64_t before = storage.allocatedBytes();
  const FreeResult freed = test::freeFromCache(cache, {.cls = ClaimClass::Host}, {.bytes = 400});
  const uint64_t released = before - storage.allocatedBytes();
  require(freed.outcome == FreeOutcome::Met && freed.nowBytes == 400 && released == 400 && pool.freePageCount() == 4,
          "a host claim for one extent's bytes released " + std::to_string(released) + " B and was credited " +
              std::to_string(freed.nowBytes) + " B now (outcome " + std::to_string(static_cast<int>(freed.outcome)) +
              "), leaving " + std::to_string(pool.freePageCount()) + " free pages: it took more cache than it lacked");
  static_cast<void>(written);
  static_cast<void>(later);
  static_cast<void>(newest);
  tier.complete();
  static_cast<void>(cache.pollTransfers());
  cache.checkInvariants();
}

// A start's claim for bytes keeps its free Full pages to take them in place (Need::keptPages, Cache::growthNeed): the
// pages its take's demotions land complete an extent the claim gets only past those pages, as its count says. A
// conversation of 5 pages whose state is on the SSD, its leaves leaving through demotions, beside 7 free pages: the
// landing the claim is credited is an extent's worth of pages landing, not one page beside the 7 (take restore seed
// 3001019: a landing beside the 7 kept pages credited 400 B where the count gave 80).
void testALandingBesideTheKeptPagesCreditsNothing() {
  test::TestKvTier tier;
  tier.capacity = 8;
  test::TestKvStorage storage{16, 100, 4};
  storage.budgetPages = 16;
  KvPool pool{storage, 0};
  engine::Cache cache(pool, &tier, nullptr);
  std::vector<uint32_t> tokens(5 * KvCache::pageTokens + 1);
  std::iota(tokens.begin(), tokens.end(), 1000);
  cache.beginRequest(1);
  require(admitTokens(cache, 1, 12 * KvCache::pageTokens).granted(), "fixture: the conversation was refused");
  const uint64_t tail = test::publishBlocks(cache, 1, tokens, 5 * KvCache::pageTokens);
  cache.endRequest(1);
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  cache.publishCompositeState(tail, std::make_shared<TieredState>(control), false);
  require(test::stateStep(cache).gave() && cache.pollTransfers(), "fixture: the state was not written");
  const uint32_t free = pool.freePageCount();
  require(free == 7 && pool.allocatedExtents(kv::PageForm::Full) == 3,
          "fixture: the pool does not hold 7 free pages in 3 extents (" + std::to_string(free) + ")");
  // Eight blocks: an extent's bytes beside the 7 free pages it keeps.
  engine::Need need = cache.growthNeed(8);
  need.afterStart = true;
  require(need.keptPages[static_cast<size_t>(kv::PageForm::Full)] == free && need.bytes == 400,
          "fixture: the claim does not keep the free pages for an extent's bytes");
  const FreeResult freed = test::freeFromCache(cache, {.cls = ClaimClass::Start, .reach = ReclaimClass::InUse}, need);
  const uint32_t landing = cache.demotedPages()[static_cast<size_t>(kv::PageForm::Full)];
  require(freed.laterBytes <= uint64_t{landing / 4} * 400,
          "a start's claim keeping the 7 free pages was credited " + std::to_string(freed.laterBytes) +
              " B landing for " + std::to_string(landing) + " pages landing beside them");
  for (; tier.inFlight(); static_cast<void>(cache.pollTransfers()))
    tier.complete();
  cache.checkInvariants();
}

// What leaves at no loss goes before what is lost, in every mode: a state in RAM the SSD holds a copy of goes before an
// older one whose leaving loses it, here one the tier cannot write. Three conversations: the first's state written to
// the SSD and published again in RAM after the second's state, which has no copy and cannot have one; the third's
// newest, the resume point. Whether the file takes writes or not, a claim for a state's buffer takes the first's RAM
// copy, its SSD copy staying, and keeps the second's state.
void testWhatLeavesAtNoLossGoesFirstWhereNothingIsWritten() {
  for (const bool writable : {false, true}) {
    test::TestKvTier tier;
    tier.capacity = 8;
    test::TestKvStorage storage{16, 100, 4};
    KvPool pool{storage, 0};
    engine::Cache cache(pool, &tier, nullptr);
    const auto conversation = [&](uint64_t id, uint32_t first) {
      std::vector<uint32_t> tokens(KvCache::pageTokens + 1);
      std::iota(tokens.begin(), tokens.end(), first);
      cache.beginRequest(id);
      require(admitTokens(cache, id, KvCache::pageTokens).granted(), "fixture: a conversation was refused");
      const uint64_t tail = test::publishBlocks(cache, id, tokens, KvCache::pageTokens);
      cache.endRequest(id);
      return tail;
    };
    auto control = std::make_shared<TransferControl>();
    control->ready = true;
    const uint64_t copied = conversation(1, 1000);
    cache.publishCompositeState(copied, std::make_shared<TieredState>(control), false);
    require(test::stateStep(cache).gave() && cache.pollTransfers() && !cache.stateResident(copied),
            "fixture: the first state was not written");
    const uint64_t only = conversation(2, 5000);
    cache.publishCompositeState(only, std::make_shared<TestState>(100), false);
    cache.publishCompositeState(copied, std::make_shared<TieredState>(control), false);
    cache.publishCompositeState(conversation(3, 9000), std::make_shared<TestState>(100), false);
    require(cache.stateResident(copied) && cache.stateResident(only), "fixture: a state is not in RAM");
    tier.writableFile = writable;
    require(test::stateStep(cache).gave(), "a claim for a state's buffer took nothing");
    require(cache.stateResident(only) && !cache.stateResident(copied),
            std::string(writable ? "where the tier takes writes" : "where the tier takes no writes") +
                ", a state with no copy went before one the SSD holds");
    cache.checkInvariants();
  }
}

// At the memory wall a Full shortfall takes dead leaves first, keeping the states a resume needs.
void testFullShortfallsAtTheWallTakeDeadLeavesFirst() {
  {
    // Two states' chains of two blocks, each block in a tail, and a dead
    // chain of sixteen run two blocks a command, whose lane holds the units
    // of four blocks at most: 36 pages, and an extent's more, the budget;
    // twelve pages free once its units go.
    Windowed windowed;
    windowed.storage.budgetPages = 2 * 2 * Windowed::kBlockPages + 16 + 4 * Windowed::kUnitPages + 4;
    engine::Cache &cache = windowed.cache;
    const std::vector<uint32_t> first = Windowed::prompt(1000, 2), second = Windowed::prompt(2000, 2),
                                dead = Windowed::prompt(3000, 16);
    cache.beginRequest(1);
    windowed.run(1, first, 2);
    windowed.publish(1, 2);
    cache.endRequest(1);
    cache.beginRequest(2);
    windowed.run(2, second, 2);
    windowed.publish(2, 2);
    cache.endRequest(2);
    cache.beginRequest(3);
    for (uint32_t pages = 2; pages <= 16; pages += 2) {
      static_cast<void>(cache.cutPageTable(3));
      windowed.run(3, dead, pages);
    }
    cache.endRequest(3);
    require(cache.snapshot().stateCache.entries == 2 && cache.snapshot().pool.pagesFree == 12,
            "a state left, or the extents left other room in the budget");

    // Six blocks, eighteen pages, twelve of them free: six of the dead
    // chain's leaves go.
    cache.beginRequest(4);
    require(admitTokens(cache, 4, 6 * KvCache::pageTokens).granted() && cache.snapshot().stateCache.entries == 2 &&
                cache.lookup(first, {}).state && cache.lookup(second, {}).state &&
                cache.lookup(dead, {}).kvBoundary == 10 * KvCache::pageTokens,
            "a Full shortfall at the wall took a state before the dead leaves");
    cache.checkInvariants();
    cache.endRequest(4);
  }
}

// A demotion returns its page as it lands; a restore returns nothing.
void testRestoresReturnNothing() {
  test::TestKvTier tier;
  CacheFixture fixture(&tier);
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  fixture.cache.publishCompositeState(fixture.blocks[3], std::make_shared<TieredState>(control), false);
  require(reclaimStateBytes(fixture.cache) == 100 && fixture.cache.pollTransfers() &&
              test::evictStep(fixture.cache).gave(),
          "the leaf was not demoted");
  const Returning demoting = fixture.cache.returning();
  require(demoting.transfers == 1 && demoting.landingPages[static_cast<size_t>(kv::PageForm::Full)] == 1 &&
              !demoting.owedPages[static_cast<size_t>(kv::PageForm::Full)],
          "a demotion in flight did not return its page");
  tier.complete();
  require(fixture.cache.pollTransfers() && fixture.pool.freePageCount() == 1, "the leaf did not land");
  auto lookup = fixture.lookup(129);
  fixture.cache.beginRequest(2);
  require(admitRestore(fixture.cache, 2, lookup).granted() && fixture.cache.transfersInFlight(),
          "the restore did not start");
  const Returning restoring = fixture.cache.returning();
  require(!restoring.transfers && restoring.landingPages == std::array<uint32_t, kv::kPageForms>{} && !restoring.landingBytes &&
              fixture.cache.returningFor(std::vector<uint64_t>{2}).landingPages == std::array<uint32_t, kv::kPageForms>{},
          "a restore counted as memory on its way back");
  tier.complete();
  static_cast<void>(fixture.cache.pollTransfers());
  lookup = {};
  fixture.cache.endRequest(2);
}

// A demotion returns a page only from a leaf; once a block was written below it, a can-wait claim
// finds nothing to wait for.
void testHeldDemotionReturnsNoPage() {
  test::TestKvTier tier;
  CacheFixture fixture(&tier);
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  fixture.cache.publishCompositeState(fixture.blocks[3], std::make_shared<TieredState>(control), false);
  require(reclaimStateBytes(fixture.cache) == 100 && fixture.cache.pollTransfers() &&
              test::evictStep(fixture.cache).gave() &&
              tier.demotions == 1,
          "the leaf's demotion did not start");
  constexpr auto full = static_cast<size_t>(kv::PageForm::Full);
  constexpr uint32_t extended = 5 * KvCache::pageTokens;
  const Need page{.pages = 1};
  std::vector<uint32_t> longer = fixture.prompt;
  longer.pop_back();
  for (uint32_t row = 0; row <= KvCache::pageTokens; ++row)
    longer.push_back(5000 + row);
  fixture.storage.budgetPages = 5;
  auto lookup = fixture.lookup(129);
  fixture.cache.beginRequest(2);
  require(admitRestore(fixture.cache, 2, lookup).granted() && admitTokens(fixture.cache, 2, extended).granted(),
          "the request did not extend the chain being demoted");
  lookup = {};
  fixture.cache.publishCommittedBlocks(2, longer, extended, {});
  const Returning held = fixture.cache.returning();
  require(fixture.cache.blockAt(2, extended) && held.transfers == 1 && !held.landingPages[full] &&
              !held.landingBytes,
          "a demotion whose block keeps a resident child returned its page");
  require(test::freeFromCache(fixture.cache, {}, page).outcome == FreeOutcome::Short,
          "a claim that can wait waited for the page of a demotion a resident child holds");
  fixture.cache.endRequest(2);
  require(test::evictStep(fixture.cache).gave() &&
              fixture.pool.freePageCount() == 1,
          "the block below the leaf did not go");
  require(fixture.cache.returning().landingPages[full] == 1 &&
              test::freeFromCache(fixture.cache, {}, page).outcome == FreeOutcome::Pending,
          "a demotion whose block is a leaf again did not return its page");
  tier.complete();
  require(fixture.cache.pollTransfers() && fixture.pool.freePageCount() == 2, "the demotion did not free its page");
}

// A claim that cannot wait counts no landing page: the dead leaf it evicts under a block being
// demoted gives it a free page now, though the demotion then frees its page as it lands.
void testImmediateEvictionCountsNoLandingPage() {
  test::TestKvTier tier;
  CacheFixture fixture(&tier);
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  fixture.cache.publishCompositeState(fixture.blocks[3], std::make_shared<TieredState>(control), false);
  require(reclaimStateBytes(fixture.cache) == 100 && fixture.cache.pollTransfers() &&
              test::evictStep(fixture.cache).gave() && tier.demotions == 1,
          "the leaf's demotion did not start");
  constexpr auto full = static_cast<size_t>(kv::PageForm::Full);
  constexpr uint32_t extended = 5 * KvCache::pageTokens;
  std::vector<uint32_t> longer = fixture.prompt;
  longer.pop_back();
  for (uint32_t row = 0; row <= KvCache::pageTokens; ++row)
    longer.push_back(5000 + row);
  fixture.storage.budgetPages = 5;
  auto lookup = fixture.lookup(129);
  fixture.cache.beginRequest(2);
  require(admitRestore(fixture.cache, 2, lookup).granted() && admitTokens(fixture.cache, 2, extended).granted(),
          "the request did not extend the chain being demoted");
  lookup = {};
  fixture.cache.publishCommittedBlocks(2, longer, extended, {});
  fixture.cache.endRequest(2);
  require(!fixture.cache.returning().landingPages[full], "the demotion under the dead leaf returned its page");
  const ClaimSpec cannotWait{.cls = ClaimClass::InService, .timing = NeedTiming::Immediate};
  const FreeResult freed = test::freeFromCache(fixture.cache, cannotWait, {.pages = 1});
  require(freed.outcome == FreeOutcome::Met && freed.pages == 1 && fixture.pool.freePageCount() == 1 &&
              fixture.cache.returning().landingPages[full] == 1,
          "a claim that cannot wait was left waiting for the page of a demotion its eviction made a leaf");
  tier.complete();
  require(fixture.cache.pollTransfers() && fixture.pool.freePageCount() == 2, "the demotion did not free its page");
}

// What spilling returns splits into landing (in-flight writes that spill) and owed (copies not
// started); per request.
void testReturningSplitsLandingAndOwed() {
  Spilling spill(CacheSpillPolicy{1, 1, true});
  spill.tier.writeLimits[static_cast<size_t>(WriteClass::Spill)] = 2;
  spill.start(1, Spilling::prompt(1000, 8), 8);
  spill.start(2, Spilling::prompt(5000, 4), 4);
  require(spill.cache.writeThrough() == 2, "the first copies were not written");
  // Request 1's dense page and its second, past the dense history: the
  // second spills once it lands. Pages 2 to 6 spill once copied, the last
  // stays in its window; request 2's pages 1 and 2 spill once copied.
  constexpr auto full = static_cast<size_t>(kv::PageForm::Full);
  const Returning all = spill.cache.returning();
  const Returning first = spill.cache.returningFor(std::vector<uint64_t>{1});
  const Returning second = spill.cache.returningFor(std::vector<uint64_t>{2});
  require(all.transfers == 1 && all.landingPages[full] == 1 && all.owedPages[full] == 7,
          "the spilling writes and the owed copies were not split into landing and owed");
  require(first.transfers == 1 && first.landingPages[full] == 1 && first.owedPages[full] == 5 &&
              !second.transfers && !second.landingPages[full] && second.owedPages[full] == 2,
          "a request's own count took in another's pages");
  // Two requests' owed copies counted for one claim: the extents they complete
  // beside every landing, the free Full pages counted once.
  const Returning both = spill.cache.returningFor(std::vector<uint64_t>{1, 2});
  const uint32_t free = spill.pool.freePageCount(kv::PageForm::Full);
  const auto extents = [](uint64_t pages) { return pages / 4; };
  const uint64_t completed = (extents(free + all.landingPages[full] + 7) - extents(free)) * 4 * 100;
  require(both.owedPages[full] == 7 && all.landingBytes + both.owedBytes == completed,
          "the requests' owed copies counted the free Full pages once a request: " +
              std::to_string(all.landingBytes + both.owedBytes) + " bytes come back, not " +
              std::to_string(completed));
  // With no free Index page a landing spills nothing; the owed copies count
  // all the same.
  KvPageAcquisition index = spill.pool.acquirePages(spill.pool.freePageCount(kv::PageForm::Index), kv::PageForm::Index);
  const Returning capped = spill.cache.returning();
  require(index.granted() && !capped.landingPages[full] && capped.owedPages[full] == 7,
          "the landing pages were not capped by the free Index pages, or the owed copies were");
  for (const uint32_t page : index.pages)
    spill.pool.releasePage(page, false);
  spill.tier.complete();
  static_cast<void>(spill.cache.pollTransfers());
  require(!spill.cache.returning().owedPages[full], "copies were owed while none was written");
  spill.cache.endRequest(1);
  spill.cache.endRequest(2);
}

// Walking every unit of every query leaves the cache as it was.
void testPeekHasNoSideEffects() {
  test::TestKvTier tier;
  tier.transferLimit = 8;
  CacheFixture fixture(&tier, true);
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  fixture.cache.publishCompositeState(fixture.blocks[1], std::make_shared<TieredState>(control), true);
  fixture.cache.publishCompositeState(fixture.blocks[3], std::make_shared<TieredState>(control), false);
  fixture.cache.endRequest(1);
  const auto observe = [&] {
    const CacheSnapshot snapshot = fixture.cache.snapshot();
    return std::array<uint64_t, 9>{snapshot.pool.pagesPrefix, snapshot.pool.pagesFree, snapshot.pool.allocatedBytes,
                                   snapshot.stateCache.entries, snapshot.stateCache.bytes, snapshot.stateCache.diskBytes,
                                   snapshot.kvTier.demotions, snapshot.kvTier.demotionsRefused, tier.writes.size()};
  };
  const auto before = observe();
  uint32_t units = 0;
  for (const ClaimClass cls : {ClaimClass::InService, ClaimClass::Growth, ClaimClass::Host})
    for (const NeedTiming timing : {NeedTiming::CanWait, NeedTiming::Immediate})
      for (const ReclaimClass reach : {ReclaimClass::Ordinary, ReclaimClass::InUse})
        for (const Need need : {Need{.bytes = 1}, Need{.pages = 2}, Need{.hostRefused = true, .pages = 2},
                                Need{.stateBuffers = 1}}) {
          const ClaimSpec claim{.cls = cls, .reach = reach, .timing = timing};
          const VictimQuery query = test::query(claim, need);
          for (std::optional<engine::Victim> victim = fixture.cache.peek(query, nullptr); victim;
               victim = fixture.cache.peek(query, &*victim))
            ++units;
        }
  fixture.cache.checkInvariants();
  require(units && observe() == before, "the walk changed the cache");
}

// The resume point and wanted chains come in their place to in-service work, a start and the host's pass
// for a start it refused; Growth and the host's pass for its margin alone are never offered them.
void testResumePointAndWantedChainsAreCertainReuse() {
  test::TestKvStorage storage{16, 100, 1};
  KvPool pool{storage, 16};
  engine::Cache cache(pool, nullptr, nullptr);
  const auto cachePrompt = [&](uint64_t id, uint32_t first) {
    std::vector<uint32_t> prompt(2 * KvCache::pageTokens + 1);
    std::iota(prompt.begin(), prompt.end(), first);
    cache.beginRequest(id);
    require(admitTokens(cache, id, prompt.size()).granted(), "a prompt's pages were denied");
    cache.publishCommittedBlocks(id, prompt, 2 * KvCache::pageTokens, {});
    cache.publishCompositeState(cache.blockAt(id, 2 * KvCache::pageTokens), std::make_shared<TestState>(100), false);
    cache.endRequest(id);
    return prompt;
  };
  const std::vector<uint32_t> wanted = cachePrompt(1, 1000);
  const std::vector<uint32_t> other = cachePrompt(2, 5000);
  const std::vector<uint32_t> newest = cachePrompt(3, 9000);
  CacheProbe probe = cache.probe(wanted, {});
  cache.setWantedChains({probe.restoredChain()});
  // The units and pages a claim of the class is offered.
  const auto offered = [&](const ClaimSpec &spec, const Need &need) {
    const VictimQuery query = test::query(spec, need);
    std::pair<uint32_t, uint32_t> units;
    for (std::optional<engine::Victim> victim = cache.peek(query, nullptr); victim;
         victim = cache.peek(query, &*victim)) {
      ++units.first;
      units.second += victim->pages;
    }
    return units;
  };
  // Prompt 1's state (wanted), prompt 2's and prompt 3's (the resume point).
  for (const ClaimSpec spec : {ClaimSpec{.cls = ClaimClass::InService}, ClaimSpec{.cls = ClaimClass::Start},
                               ClaimSpec{.cls = ClaimClass::Host, .takesReuse = true}})
    require(offered(spec, {.stateBuffers = 1}).first == 3,
            "a claim of class " + std::to_string(static_cast<int>(spec.cls)) +
                " was not offered the resume point and the wanted chain's state");
  require(offered({.cls = ClaimClass::Host}, {.stateBuffers = 1}).first == 1,
          "the host's pass for its margin alone was offered certain reuse");
  // Growth leaves them: a page need's units free prompt 2's pages alone,
  // its state and then its leaves, and a device need's units every extent
  // but theirs.
  require(offered({.cls = ClaimClass::Growth}, {.stateBuffers = 1}).first == 1 &&
              offered({.cls = ClaimClass::Growth}, {.pages = 1}).second == 2,
          "growth was offered certain reuse, or not the rest");
  const ClaimSpec growth{.cls = ClaimClass::Growth, .timing = NeedTiming::Immediate};
  require(test::freeFromCache(cache, growth, {.pages = 2}).outcome == FreeOutcome::Met,
          "growth did not take what is not of certain reuse");
  cache.refresh(probe, wanted, {});
  require(probe.cachedTokens() == 2 * KvCache::pageTokens &&
              cache.stateResident(probe.restoredChain().back()) &&
              cache.probe(newest, {}).cachedTokens() == 2 * KvCache::pageTokens &&
              !cache.probe(other, {}).cachedTokens(),
          "growth's memory reclaims took the wanted chain or the resume point");
  cache.setWantedChains({});
  require(offered({.cls = ClaimClass::Growth}, {.stateBuffers = 1}).first == 1,
          "a chain no request waits for any more stayed of certain reuse");
}

// Units in use come only to a claim with reach InUse, after everything else.
void testInUseUnitsComeOnlyWithReachInUse() {
  CacheFixture fixture;
  fixture.publish(1);
  fixture.publish(3);
  StateUse use = fixture.cache.useState(fixture.blocks[3]);
  const auto units = [&](ReclaimClass reach) {
    const ClaimSpec claim{.reach = reach};
    const VictimQuery query = test::query(claim, {.stateBuffers = 1});
    std::vector<engine::Victim> result;
    for (std::optional<engine::Victim> victim = fixture.cache.peek(query, nullptr); victim;
         victim = fixture.cache.peek(query, &*victim))
      result.push_back(*victim);
    return result;
  };
  const std::vector<engine::Victim> ordinary = units(ReclaimClass::Ordinary);
  const std::vector<engine::Victim> inUse = units(ReclaimClass::InUse);
  require(ordinary.size() == 1 && ordinary[0].cls == ReclaimClass::Ordinary && inUse.size() == 2 &&
              inUse[1].cls == ReclaimClass::InUse,
          "what is in use came to a claim that does not reach it, or before the rest");
}

// Each take of a device need releases one whole extent, taking only the leaves that empty it.
void testBurstReclaimTakesWholeExtentsOncePerNeed() {
  test::TestKvStorage storage{64, 100, 4};
  KvPool pool{storage, 4};
  engine::Cache cache(pool, nullptr, nullptr);
  for (uint64_t id = 1; id <= 4; ++id) {
    std::vector<uint32_t> prompt(8 * KvCache::pageTokens + 1);
    std::iota(prompt.begin(), prompt.end(), 1000 * id);
    cache.beginRequest(id);
    require(admitTokens(cache, id, prompt.size()).granted(), "a conversation's pages were denied");
    cache.publishCommittedBlocks(id, prompt, 8 * KvCache::pageTokens, {});
    cache.endRequest(id);
  }
  // The empty extent the conversations' open pages left goes first.
  static_cast<void>(cache.releaseEmptyExtents(false));
  const uint64_t extent = 4 * 100;
  const ClaimSpec claim{.cls = ClaimClass::InService};
  const VictimQuery query = test::query(claim, {.bytes = 3 * extent});
  for (uint32_t take = 0; take < 3; ++take) {
    const std::optional<engine::Victim> unit = cache.peek(query, nullptr);
    const uint64_t allocated = pool.allocatedBytes(), prefix = cache.snapshot().pool.pagesPrefix;
    require(unit && cache.take(query, *unit).outcome == FreeOutcome::Met &&
                allocated - pool.allocatedBytes() == extent && prefix - cache.snapshot().pool.pagesPrefix == 4,
            "a memory reclaim did not take the leaves that empty one extent and release it");
  }
  cache.checkInvariants();
}

// A lane's growth (Cache::growthNeed), as placement weighs it, takes the
// free pages first and the rest in whole extents, and the walk for it keeps
// those pages, as the claims that grow the lane keep them: beside a
// conversation cached on one and a half extents, the walk finds only the
// extent the conversation's leaves empty. Counted as free and again as
// room, the free pages let the walk release the half-used extent too, and a
// lane placed on that failed at its last extent.
void testGrowthNeedKeepsTheFreePagesItTakes() {
  test::TestKvStorage storage{64, 100, 4};
  KvPool pool{storage, 0};
  engine::Cache cache(pool, nullptr, nullptr);
  std::vector<uint32_t> prompt(6 * KvCache::pageTokens + 1);
  std::iota(prompt.begin(), prompt.end(), 1000);
  cache.beginRequest(1);
  require(admitTokens(cache, 1, prompt.size()).granted(), "a conversation's pages were denied");
  cache.publishCommittedBlocks(1, prompt, 6 * KvCache::pageTokens, {});
  cache.endRequest(1);
  const uint64_t extent = 4 * 100;
  require(pool.freePageCount(kv::PageForm::Full) == 2 && pool.allocatedBytes() == 2 * extent,
          "the conversation did not leave two free pages in its second extent");
  const Need need = cache.growthNeed(10);
  const ClaimSpec start{.cls = ClaimClass::Start};
  const VictimQuery query = test::query(start, need);
  uint64_t found = 0;
  for (std::optional<engine::Victim> victim = cache.peek(query, nullptr); victim; victim = cache.peek(query, &*victim))
    found += victim->bytes;
  require(need.bytes == 2 * extent && found == extent,
          "a lane's growth counted the free pages it takes as room: needs " + std::to_string(need.bytes) +
              " B, found " + std::to_string(found) + " B");
}

// A device need's walk reaches the leaves past the states it gives up: every extent goes, the
// checkpoint written.
void testDeviceNeedReachesTheLeavesPastTheStates() {
  test::TestKvStorage storage{48, 100, 4};
  KvPool pool{storage, 4};
  engine::Cache cache(pool, nullptr, nullptr);
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  const auto cachePrompt = [&](uint64_t id, uint32_t pages) {
    std::vector<uint32_t> prompt(pages * KvCache::pageTokens + 1);
    std::iota(prompt.begin(), prompt.end(), 1000 * id);
    cache.beginRequest(id);
    require(admitTokens(cache, id, prompt.size()).granted(), "a conversation's pages were denied");
    cache.publishCommittedBlocks(id, prompt, pages * KvCache::pageTokens, {});
    const std::array blocks{cache.blockAt(id, pages / 2 * KvCache::pageTokens),
                            cache.blockAt(id, pages * KvCache::pageTokens)};
    cache.endRequest(id);
    return blocks;
  };
  const std::array<uint64_t, 2> oldest = cachePrompt(1, 8);
  cache.publishCompositeState(oldest[0], std::make_shared<TieredState>(control), true);
  cache.publishCompositeState(oldest[1], std::make_shared<TestState>(100), false);
  for (uint64_t id = 2; id <= 5; ++id)
    static_cast<void>(cachePrompt(id, 4));
  static_cast<void>(cache.releaseEmptyExtents(false));
  const ClaimSpec claim{.cls = ClaimClass::InService};
  require(test::freeFromCache(cache, claim, {.bytes = pool.allocatedBytes()}).outcome == FreeOutcome::Met,
          "the cache did not give its extents");
  require(!pool.allocatedBytes() && cache.snapshot().stateCache.offloads == 1,
          "the units left extents, or the checkpoint unwritten");
  cache.checkInvariants();
}

// A lone request's KV growth that needs the extents of every idle chain but the resume point's, while
// each chain's states need writes and one write holds the write slot: the claim's own first write,
// or with `inFlight` the write of a claim before it. The walk takes each
// state behind that write as a unit that lands later, the ordinary ones at the chains' leaves (with
// `inUse` held in use) and with `checkpoints` the checkpoints on the chains' second blocks, and the
// newer states of its phase follow it, so the walk reaches every chain's pages and the claim waits
// instead of being short. The writes land one at a time, each releasing its chain's extent to the
// claims that follow.
void growPastAStateWrite(bool checkpoints, bool inUse, bool inFlight) {
  const std::string label = std::string(checkpoints ? "checkpoints" : "leaf states") + (inUse ? " in use" : "") +
                            (inFlight ? ", write in flight: " : ": ");
  test::TestKvStorage storage{48, 100, 4};
  KvPool pool{storage, 4};
  engine::Cache cache(pool, nullptr, nullptr);
  auto control = std::make_shared<TransferControl>();
  std::vector<StateUse> uses;
  for (uint64_t id = 1; id <= 5; ++id) {
    std::vector<uint32_t> prompt(4 * KvCache::pageTokens + 1);
    std::iota(prompt.begin(), prompt.end(), 1000 * id);
    cache.beginRequest(id);
    require(admitTokens(cache, id, prompt.size()).granted(), label + "a conversation's pages were denied");
    cache.publishCommittedBlocks(id, prompt, 4 * KvCache::pageTokens, {});
    const uint64_t inner = cache.blockAt(id, 2 * KvCache::pageTokens);
    const uint64_t leaf = cache.blockAt(id, 4 * KvCache::pageTokens);
    cache.endRequest(id);
    if (checkpoints)
      cache.publishCompositeState(inner, std::make_shared<TieredState>(control), true);
    cache.publishCompositeState(leaf, std::make_shared<TieredState>(control), !checkpoints && id == 1);
    if (inUse)
      uses.push_back(cache.useState(leaf));
  }
  static_cast<void>(cache.releaseEmptyExtents(false));
  const uint64_t extent = storage.extentPages() * 100, need = 4 * extent;
  const uint64_t allocated = pool.allocatedBytes();
  const auto released = [&] { return allocated - pool.allocatedBytes(); };
  const auto claim = [&](const char *when) {
    const FreeResult freed = test::freeFromCache(cache, test::kInServiceGrowth, {.bytes = need - released()});
    require(freed.outcome != FreeOutcome::Short,
            label + "growth was short with idle chains behind the state write " + when);
  };
  if (inFlight)
    require(test::freeFromCache(cache, test::kInServiceGrowth, {.bytes = extent}).outcome != FreeOutcome::Short,
            label + "the first claim was short");
  if (released() < need)
    claim("before the writes landed");
  control->ready = true;
  for (int round = 0; round < 16 && released() < need; ++round) {
    static_cast<void>(cache.pollTransfers());
    if (released() < need)
      claim("as the writes landed");
  }
  require(released() >= need, label + "the idle chains did not free their extents once the writes landed: " +
                                  std::to_string(released()) + " bytes released");
  cache.checkInvariants();
}

void testGrowthPastAStateWriteReachesTheIdleChains() {
  for (const bool checkpoints : {false, true})
    for (const bool inUse : {false, true})
      for (const bool inFlight : {false, true})
        growPastAStateWrite(checkpoints, inUse, inFlight);
}

// A device need takes KV only while it can empty an extent past the kept runways; otherwise it
// takes a state.
void testDeviceNeedKeepsKvBesideTheIndexRunway() {
  Spilling spill;
  const uint64_t needed = cacheChain(spill.cache, 1, 1).second[0];
  spill.publishState(needed);
  require(test::stateStep(spill.cache).gave() && spill.cache.pollTransfers(),
          "the leaf's state was not written");
  static_cast<void>(cacheChain(spill.cache, 2, 3, true));
  static_cast<void>(cacheChain(spill.cache, 3, 1));
  const uint64_t held = cacheChain(spill.cache, 4, 3, true).second[2];
  spill.cache.publishCompositeState(held, std::make_shared<TestState>(100), false);
  require(spill.cache.reusablePages(ReclaimClass::Ordinary) == 2 &&
              spill.cache.reusablePages(ReclaimClass::Ordinary, kv::PageForm::Index) == 4 &&
              spill.pool.freePageCount(kv::PageForm::Index) == 4 && spill.tier.writes.empty(),
          "fixture geometry changed");
  const uint64_t cached = spill.cache.snapshot().pool.pagesPrefix;
  const ClaimSpec claim{.cls = ClaimClass::InService};
  const VictimQuery query = test::query(claim, {.bytes = 400});
  const std::optional<engine::Victim> unit = spill.cache.peek(query, nullptr);
  require(unit && unit->stateBuffers == 1 && !unit->bytes && !unit->later,
          "the walk offered KV that empties no extent but the Index runway it keeps");
  require(spill.cache.take(query, *unit).outcome == FreeOutcome::Met && !spill.cache.stateResident(held) &&
              spill.cache.snapshot().pool.pagesPrefix == cached && spill.tier.writes.empty(),
          "a device need took KV that empties no extent but the Index runway it keeps");
  spill.cache.checkInvariants();
  spill.cache.endRequest(2);
  spill.cache.endRequest(4);
}

// A device need's walk passes over leaves whose extents its KV cannot empty.
void testDeviceNeedPassesOverLeavesOfFormsOutOfReach() {
  Spilling spill;
  const std::vector<uint32_t> prompt = Spilling::prompt(1000, 6);
  spill.start(1, prompt, 6);
  static_cast<void>(test::spillRound(spill.cache, spill.tier));
  spill.cache.endRequest(1);
  // The chain's Full tail goes for its copy: its last spilled block is a
  // leaf, which the lookup leaves newer than the dead Full leaf.
  require(spill.cache.spillSnapshot().spilledPages == 4 &&
              test::evictStep(spill.cache).gave(),
          "the idle spilled chain was not set up");
  static_cast<void>(cacheChain(spill.cache, 2, 1));
  static_cast<void>(spill.cache.lookup(prompt, {}));
  static_cast<void>(cacheChain(spill.cache, 3, spill.pool.freePageCount(), true));
  require(spill.pool.freePageCount() == 0 && spill.cache.reusablePages(ReclaimClass::Ordinary) == 2 &&
              spill.cache.reusablePages(ReclaimClass::Ordinary, kv::PageForm::Index) == 8 &&
              spill.pool.freePageCount(kv::PageForm::Index) == 4,
          "fixture geometry changed");
  const uint64_t extent = 4 * spill.storage.bytesPerPage(kv::PageForm::Index);
  const ClaimSpec claim{.cls = ClaimClass::InService};
  const VictimQuery query = test::query(claim, {.bytes = extent});
  const std::optional<engine::Victim> unit = spill.cache.peek(query, nullptr);
  const uint64_t allocated = spill.pool.allocatedBytes();
  require(unit && unit->bytes == extent && spill.cache.take(query, *unit).outcome == FreeOutcome::Met &&
              allocated - spill.pool.allocatedBytes() == extent && spill.pool.freePageCount() == 0,
          "a device need took a leaf of a form no extent of which its KV could empty");
  spill.cache.checkInvariants();
  spill.cache.endRequest(3);
}

// A request short of a page waits for the one on its way back rather than demote more, and so does
// one ranked below a claim that takes that page first: it waits as that hold ends
// (MemoryLedger::free), taking nothing.
void testARefusedRequestWaitsForThePageOnItsWayBack() {
  test::TestKvStorage storage{24, 100, 1};
  KvPool pool{storage, 16};
  test::TestKvTier tier;
  engine::Cache cache(pool, &tier, nullptr);
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  std::vector<uint32_t> prompt(KvCache::pageTokens + 1);
  std::iota(prompt.begin(), prompt.end(), 1000);
  cache.beginRequest(1);
  require(admitTokens(cache, 1, prompt.size()).granted(), "the prompt's pages were denied");
  cache.publishCommittedBlocks(1, prompt, KvCache::pageTokens, {});
  cache.publishCompositeState(cache.blockAt(1, KvCache::pageTokens), std::make_shared<TieredState>(control), false);
  cache.endRequest(1);
  require(reclaimStateBytes(cache) == 100 && cache.pollTransfers() &&
              test::evictStep(cache).gave() &&
              cache.transfersInFlight() && tier.demotions == 1,
          "the leaf's demotion did not start");
  storage.growthBlocked = true;
  const uint32_t free = pool.freePageCount();
  cache.beginRequest(2);
  require(!cache.ensureTokens(2, (free + 1) * KvCache::pageTokens).granted(), "the fixture's growth was not refused");
  for (const bool heldAbove : {false, true}) {
    engine::MemoryLedger ledger;
    ledger.addSource(cache);
    ledger.setReturning([&cache] { return cache.returning(); },
                        [&cache](std::span<const uint64_t> requestIds) { return cache.returningFor(requestIds); });
    if (heldAbove) {
      const engine::ClaimId above = ledger.open({.cls = ClaimClass::InService, .requestId = 3, .rank = {.priority = 2}});
      require(ledger.free(above, {.pages = 1}, 0, MemoryPressure::Normal).outcome == FreeOutcome::Pending,
              "the claim above did not wait for the page on its way back");
    }
    const engine::ClaimId below = ledger.open({.cls = ClaimClass::InService, .requestId = 2, .rank = {.priority = 1}});
    const FreeOutcome outcome = ledger.free(below, {.pages = 1}, 0, MemoryPressure::Normal).outcome;
    require(outcome == FreeOutcome::Pending && tier.demotions == 1,
            heldAbove ? "a request below a claim that takes the page first did not wait as its hold ends"
                      : "a request did not wait for the page on its way back");
  }
  tier.complete();
  static_cast<void>(cache.pollTransfers());
  cache.endRequest(2);
}

// A state that needs a write frees now while no write holds the staging buffer, which its write
// copies it into: claims that cannot wait take it as claims that can do, starting the write. While
// that write is in flight the next such state is offered in its place marked later: a claim that
// cannot wait passes over it to the newer states, and one that can waits for it, holding them back.
// A leaf that needs a demotion is offered in its place marked later too.
// The staging buffer writes one state at a time, so a state need counts one state that needs a write as freeing
// now, not every one: a claim of two buffers that two such states would give is short before it starts a write
// it cannot use.
void testAStateNeedCountsTheStagingBufferOnce() {
  CacheFixture fixture;
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  control->capacity = 4;
  fixture.cache.publishCompositeState(fixture.blocks[0], std::make_shared<TieredState>(control), false);
  fixture.cache.publishCompositeState(fixture.blocks[1], std::make_shared<TieredState>(control), false);
  const ClaimSpec claim{.cls = ClaimClass::InService, .timing = NeedTiming::Immediate};
  const VictimQuery query = test::query(claim, {.stateBuffers = 2});
  uint32_t now = 0;
  for (std::optional<engine::Victim> victim = fixture.cache.peek(query, nullptr); victim;
       victim = fixture.cache.peek(query, &*victim))
    now += victim->later ? 0 : victim->stateBuffers;
  require(now == 1, "the peeks counted " + std::to_string(now) + " states freeing now through one staging buffer");
  require(test::freeFromCache(fixture.cache, claim, {.stateBuffers = 2}).outcome == FreeOutcome::Short &&
              control->slots == 0 && fixture.cache.stateResident(fixture.blocks[0]) &&
              fixture.cache.stateResident(fixture.blocks[1]),
          "a claim the staging buffer cannot meet started a write it could not use");
}

void testImmediateWalksOfferWhatLandsLaterInItsPlace() {
  // A lane publishing its states: its running request's chain reaches each.
  CacheFixture fixture(nullptr, true);
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  control->capacity = 4;
  fixture.cache.publishCompositeState(fixture.blocks[0], std::make_shared<TieredState>(control), false);
  fixture.cache.publishCompositeState(fixture.blocks[1], std::make_shared<TieredState>(control), false);
  // A state the tier takes no write of, history beside the resume point below it: it goes at once and before
  // any other state. Then the resume point.
  fixture.publish(2);
  fixture.publish(3);
  const auto unitsOf = [&](ClaimClass cls, NeedTiming timing) {
    const ClaimSpec claim{.cls = cls, .timing = timing};
    const VictimQuery query = test::query(claim, {.stateBuffers = 1});
    std::vector<engine::Victim> units;
    for (std::optional<engine::Victim> victim = fixture.cache.peek(query, nullptr); victim;
         victim = fixture.cache.peek(query, &*victim))
      units.push_back(*victim);
    return units;
  };
  const auto blockOf = [](const engine::Victim &victim) { return victim.key & ((uint64_t{1} << 56) - 1); };
  const auto same = [](const engine::Victim &left, const engine::Victim &right) {
    return left.key == right.key && left.write == right.write && left.later == right.later &&
           left.stateBuffers == right.stateBuffers && left.pages == right.pages;
  };
  // History that leaves with no write leads, oldest first: the point 64
  // tokens past the one sparse history writes, and the state the tier takes
  // no write of. Then that point, the first that needs a write, frees now
  // through the idle staging buffer; a claim that can wait is offered the
  // same.
  for (const ClaimClass cls : {ClaimClass::InService, ClaimClass::Growth}) {
    const std::vector<engine::Victim> atOnce = unitsOf(cls, NeedTiming::Immediate);
    require(atOnce.size() >= 3 && blockOf(atOnce[0]) == fixture.blocks[1] && !atOnce[0].write &&
                !atOnce[0].later && blockOf(atOnce[1]) == fixture.blocks[2] && !atOnce[1].write &&
                !atOnce[1].later && blockOf(atOnce[2]) == fixture.blocks[0] && atOnce[2].write &&
                !atOnce[2].later && atOnce[2].stateBuffers == 1,
            "history that needs no write did not lead, or the first state that needs a write was not offered as "
            "freeing now through the staging buffer");
    const std::vector<engine::Victim> canWait = unitsOf(cls, NeedTiming::CanWait);
    require(canWait.size() == atOnce.size() && same(canWait[0], atOnce[0]) && same(canWait[2], atOnce[2]),
            "a claim that can wait was offered other units than one that cannot");
  }
  const ClaimSpec cannotWait{.cls = ClaimClass::Growth, .timing = NeedTiming::Immediate};
  require(test::freeFromCache(fixture.cache, cannotWait, {.stateBuffers = 1}).outcome == FreeOutcome::Met &&
              test::freeFromCache(fixture.cache, cannotWait, {.stateBuffers = 1}).outcome == FreeOutcome::Met &&
              control->slots == 0 && !fixture.cache.stateResident(fixture.blocks[1]) &&
              !fixture.cache.stateResident(fixture.blocks[2]) && fixture.cache.stateResident(fixture.blocks[0]),
          "a claim did not take the history that needs no write first");
  require(test::freeFromCache(fixture.cache, cannotWait, {.stateBuffers = 1}).outcome == FreeOutcome::Met &&
              control->slots == 1 && !fixture.cache.stateResident(fixture.blocks[0]) &&
              fixture.cache.stateResident(fixture.blocks[3]),
          "a claim that cannot wait did not write the point through the idle staging buffer, or took the resume "
          "point");
  static_cast<void>(fixture.cache.pollTransfers());
  fixture.cache.checkInvariants();

  // The leaf a state on disk restores through, without a copy while the
  // tier takes writes: the unit of its demotion, which the tier and the
  // quota have room for, frees its page as the copy lands.
  test::TestKvTier tier;
  CacheFixture kv(&tier, false, std::make_shared<model::DiskBudget>(1000));
  auto written = std::make_shared<TransferControl>();
  written->ready = true;
  kv.cache.publishCompositeState(kv.blocks[3], std::make_shared<TieredState>(written), false);
  require(test::stateStep(kv.cache).gave() && !kv.cache.stateResident(kv.blocks[3]),
          "the state was not written");
  static_cast<void>(kv.cache.pollTransfers());
  const auto leavesOf = [&](NeedTiming timing) {
    const ClaimSpec claim{.cls = ClaimClass::InService, .timing = timing};
    const VictimQuery pages = test::query(claim, {.pages = 1});
    std::vector<engine::Victim> units;
    for (std::optional<engine::Victim> victim = kv.cache.peek(pages, nullptr); victim;
         victim = kv.cache.peek(pages, &*victim))
      units.push_back(*victim);
    return units;
  };
  const std::vector<engine::Victim> demoted = leavesOf(NeedTiming::Immediate);
  require(demoted.size() == 1 && demoted[0].later && demoted[0].pages,
          "a claim that cannot wait was not offered the leaf that needs a demotion in its place, marked later");
  require(test::freeFromCache(kv.cache, test::kInServiceGrowth, {.pages = 1}).outcome == FreeOutcome::Pending &&
              tier.demotions == 1,
          "a claim that can wait did not demote the leaf");
}

// An Immediate device need takes what frees with no write first: it passes over the checkpoint that
// needs a write and takes the leaves after it, writing nothing while they meet it.
void testImmediateDeviceWalkPassesOverWhatAWriteFrees() {
  test::TestKvStorage storage{48, 100, 4};
  KvPool pool{storage, 4};
  engine::Cache cache(pool, nullptr, nullptr);
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  const auto cachePrompt = [&](uint64_t id, uint32_t pages) {
    std::vector<uint32_t> prompt(pages * KvCache::pageTokens + 1);
    std::iota(prompt.begin(), prompt.end(), 1000 * id);
    cache.beginRequest(id);
    require(admitTokens(cache, id, prompt.size()).granted(), "a conversation's pages were denied");
    cache.publishCommittedBlocks(id, prompt, pages * KvCache::pageTokens, {});
    const std::array blocks{cache.blockAt(id, pages / 2 * KvCache::pageTokens),
                            cache.blockAt(id, pages * KvCache::pageTokens)};
    cache.endRequest(id);
    return blocks;
  };
  const std::array<uint64_t, 2> oldest = cachePrompt(1, 8);
  cache.publishCompositeState(oldest[0], std::make_shared<TieredState>(control), true);
  cache.publishCompositeState(oldest[1], std::make_shared<TestState>(100), false);
  for (uint64_t id = 2; id <= 5; ++id)
    static_cast<void>(cachePrompt(id, 4));
  static_cast<void>(cache.releaseEmptyExtents(false));
  const ClaimSpec claim{.cls = ClaimClass::Optional, .requestId = 1, .timing = NeedTiming::Immediate};
  const uint64_t allocated = pool.allocatedBytes();
  require(test::freeFromCache(cache, claim, {.bytes = 2 * 4 * 100}).outcome == FreeOutcome::Met,
          "an Immediate claim did not take the leaves after the checkpoint");
  const uint64_t released = allocated - pool.allocatedBytes();
  require(released && !control->slots && !cache.snapshot().stateCache.offloads && cache.stateResident(oldest[0]),
          "the units that go at once wrote the checkpoint");
  cache.checkInvariants();
}

// A device need's walk offers the state the idle staging buffer writes as a unit of its own, after
// what frees with no write: it frees now, and a claim that cannot wait takes it, starting the
// write. While that write is in flight the walk offers no such unit, and the next state that needs
// a write is among what frees as writes land.
void testDeviceWalkOffersTheStagedWriteAsAUnit() {
  CacheFixture fixture;
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  control->capacity = 4;
  fixture.cache.publishCompositeState(fixture.blocks[0], std::make_shared<TieredState>(control), false);
  fixture.cache.publishCompositeState(fixture.blocks[1], std::make_shared<TieredState>(control), false);
  // The resume point, which growth keeps, and with it the chain.
  fixture.publish(3);
  const ClaimSpec cannotWait{.cls = ClaimClass::Growth, .timing = NeedTiming::Immediate};
  const VictimQuery query = test::query(cannotWait, {.bytes = 1});
  const auto units = [&] {
    std::vector<engine::Victim> offered;
    for (std::optional<engine::Victim> unit = fixture.cache.peek(query, nullptr); unit;
         unit = fixture.cache.peek(query, &*unit))
      offered.push_back(*unit);
    return offered;
  };
  const std::vector<engine::Victim> idle = units();
  require(idle.size() == 2 && idle[0].write && !idle[0].later && idle[0].stateBuffers == 1 && !idle[0].bytes &&
              idle[1].write && idle[1].later && idle[1].stateBuffers == 1,
          "the walk did not offer one state the idle staging buffer writes, then the one that waits for it");
  const FreeResult taken = fixture.cache.take(query, idle[0]);
  require(taken.outcome == FreeOutcome::Met && taken.stateBuffers == 1 && control->slots == 1 &&
              !fixture.cache.stateResident(fixture.blocks[0]) && fixture.cache.stateResident(fixture.blocks[1]),
          "a claim that cannot wait did not write the oldest state through the idle staging buffer");
  const std::vector<engine::Victim> busy = units();
  require(busy.size() == 1 && busy[0].later && busy[0].stateBuffers == 1,
          "the walk offered a state the staging buffer writes while a write held it");
  require(fixture.cache.pollTransfers(), "the state write did not land");
  const std::vector<engine::Victim> landed = units();
  require(landed.size() == 1 && landed[0].write && !landed[0].later && landed[0].stateBuffers == 1,
          "the walk did not offer the next state once the write landed");
  fixture.cache.checkInvariants();
}

// Caches a conversation of `pages` pages through a finished request, with
// an ordinary state on its last block when one is given; returns that
// block.
uint64_t cacheConversation(engine::Cache &cache, uint64_t id, uint32_t pages,
                           std::shared_ptr<const CompositeState> state = nullptr) {
  std::vector<uint32_t> prompt(pages * KvCache::pageTokens + 1);
  std::iota(prompt.begin(), prompt.end(), 1000 * id);
  cache.beginRequest(id);
  require(admitTokens(cache, id, prompt.size()).granted(), "a conversation's pages were denied");
  cache.publishCommittedBlocks(id, prompt, pages * KvCache::pageTokens, {});
  const uint64_t last = cache.blockAt(id, pages * KvCache::pageTokens);
  if (state)
    cache.publishCompositeState(last, std::move(state), false);
  cache.endRequest(id);
  return last;
}

// Counting what a reclaim frees costs as much in a cache of many conversations as in one of few: every phase of a
// page need and a device need, of what is in use too, beside states that need a write, a state in use and a waiting
// request's chain, looks at the same blocks, states and request pages (Cache::reachVisits) and gives the same units.
// So does it in a windowed cache, beside a running request's window, and in a spilling one (the Extent unit), where a
// page need counts the other forms' empty extents first.
void testReclaimCountsDoNotGrowWithTheCache() {
  enum class Kind { Plain, Windowed, Spilling };
  const auto count = [](uint32_t conversations, Kind kind) {
    const uint32_t pages = conversations * 4 + 16;
    test::TestKvStorage storage{pages, 100, 4, kind == Kind::Spilling ? 30u : 0u};
    storage.budgetPages = pages;
    KvPool pool{storage, 4};
    test::TestKvTier tier;
    auto budget = std::make_shared<model::DiskBudget>(uint64_t{pages} * 100);
    tier.budget = budget;
    engine::Cache cache(pool, &tier, budget,
                        kind == Kind::Spilling ? std::optional(CacheSpillPolicy{1, 1}) : std::nullopt,
                        kind == Kind::Windowed ? std::optional(CacheWindowPolicy{1}) : std::nullopt);
    auto control = std::make_shared<TransferControl>();
    control->ready = true;
    control->capacity = conversations;
    std::vector<uint64_t> last;
    for (uint64_t id = 1; id <= conversations; ++id)
      last.push_back(cacheConversation(cache, id, 4, std::make_shared<TieredState>(control)));
    const StateUse use = cache.useState(last[1]);
    std::vector<uint32_t> prompt(4 * KvCache::pageTokens + 1);
    std::iota(prompt.begin(), prompt.end(), 1000 * conversations);
    const CacheProbe waiting = cache.probe(prompt, {});
    cache.setWantedChains({waiting.restoredChain()});
    // A running request.
    const uint64_t running = conversations + 1;
    cache.beginRequest(running);
    require(admitTokens(cache, running, 3 * KvCache::pageTokens).granted(), "the running request's pages were denied");
    const uint64_t before = cache.reachVisits();
    std::vector<engine::Victim> units;
    for (const VictimQuery &query : {test::query(test::kInServiceGrowth, {.pages = 1}),
                                     test::query(test::kInServiceGrowth, {.bytes = 1, .stateBuffers = 1})})
      for (std::optional<engine::Victim> unit = cache.peek(query, nullptr); unit; unit = cache.peek(query, &*unit))
        units.push_back(*unit);
    const uint64_t visits = cache.reachVisits() - before;
    cache.endRequest(running);
    cache.checkInvariants();
    return std::pair{visits, units};
  };
  for (const Kind kind : {Kind::Plain, Kind::Windowed, Kind::Spilling}) {
    const std::string name = kind == Kind::Plain ? "plain" : kind == Kind::Windowed ? "windowed" : "spilling";
    const auto [fewVisits, few] = count(8, kind);
    const auto [manyVisits, many] = count(32, kind);
    require(fewVisits == manyVisits && few.size() == many.size() && few.size() >= 4,
            "counting a " + name + " cache of 32 conversations looked at " + std::to_string(manyVisits) +
                " blocks, states and request pages, one of 8 " + std::to_string(fewVisits) + " (" +
                std::to_string(many.size()) + " and " + std::to_string(few.size()) + " units)");
    for (size_t index = 0; index < few.size(); ++index)
      require(few[index].key == many[index].key, "the larger " + name + " cache gave other units");
  }
}

// A take costs the leaves it tries, not the cache. In a cache of many conversations as in one of few, with a state
// in use and a waiting request's chain, claims through the ledger are each given as many leaves (Cache::leafVisits)
// and free the same: of a page and of an extent's bytes beside states that need a write, which go before their
// leaves; once the states are on the SSD, of a page, in a page scan and not, that cannot wait for a write, beside a
// newer copied chain and older chains without a copy; then beside a newer chain no state needs; and as the leaves
// are demoted and the transfers land.
void testTakesDoNotGrowWithTheCache() {
  struct Take final {
    uint64_t leaves = 0;
    FreeResult freed;
  };
  const auto run = [](uint32_t conversations) {
    test::TestKvStorage storage{conversations * 4 + 8, 100, 4};
    storage.budgetPages = conversations * 4 + 8;
    KvPool pool{storage, 4};
    test::TestKvTier tier;
    tier.capacity = conversations * 4;
    engine::Cache cache(pool, &tier, nullptr);
    auto control = std::make_shared<TransferControl>();
    control->ready = true;
    control->capacity = conversations;
    std::vector<uint64_t> last;
    for (uint64_t id = 1; id <= conversations; ++id)
      last.push_back(cacheConversation(cache, id, 4, std::make_shared<TieredState>(control)));
    const StateUse use = cache.useState(last[1]);
    std::vector<uint32_t> prompt(4 * KvCache::pageTokens + 1);
    std::iota(prompt.begin(), prompt.end(), 1000 * conversations);
    const CacheProbe waiting = cache.probe(prompt, {});
    cache.setWantedChains({waiting.restoredChain()});
    const ClaimSpec cannotWait{.cls = ClaimClass::InService, .reach = ReclaimClass::InUse,
                               .timing = NeedTiming::Immediate};
    std::vector<Take> takes;
    const auto claim = [&](const ClaimSpec &spec, const Need &need) {
      const uint64_t before = cache.leafVisits();
      const FreeResult freed = test::freeFromCache(cache, spec, need);
      takes.push_back({cache.leafVisits() - before, freed});
      tier.complete();
      static_cast<void>(cache.pollTransfers());
      cache.checkInvariants();
    };
    claim(test::kInServiceGrowth, {.pages = 1});
    claim(test::kInServiceGrowth, {.bytes = 1});
    while (test::stateStep(cache, ReclaimClass::InUse).gave())
      static_cast<void>(cache.pollTransfers());
    for (PersistStatus status; (status = cache.persist(last[conversations - 2])) != PersistStatus::Durable;) {
      require(status == PersistStatus::Started, "a newer chain was not copied ahead");
      tier.complete();
      static_cast<void>(cache.pollTransfers());
    }
    claim(cannotWait, {.pages = 1});
    claim(test::kInServiceGrowth, {.hostRefused = true, .pages = 1});
    cacheConversation(cache, conversations + 1, 4);
    claim(cannotWait, {.pages = 1});
    for (uint32_t round = 0; round < 4; ++round) {
      claim(test::kInServiceGrowth, {.pages = 1});
      claim(test::kInServiceGrowth, {.bytes = 1});
    }
    return takes;
  };
  const std::vector<Take> few = run(8);
  const std::vector<Take> many = run(32);
  uint64_t leaves = 0;
  for (size_t index = 0; index < few.size(); ++index) {
    require(few[index].leaves == many[index].leaves,
            "take " + std::to_string(index) + " in a cache of 32 conversations was given " +
                std::to_string(many[index].leaves) + " leaves, in one of 8 " + std::to_string(few[index].leaves));
    require(few[index].freed.outcome == many[index].freed.outcome && few[index].freed.pages == many[index].freed.pages &&
                few[index].freed.stateBuffers == many[index].freed.stateBuffers,
            "the larger cache's take " + std::to_string(index) + " freed something else");
    leaves += few[index].leaves;
  }
  require(leaves > 0, "no take was given a leaf");
}

// A resident leaf waits among the leaves of what is in use while a state below it, on the SSD at a block that left
// RAM, is in use, and among the others again once the use ends (checkInvariants checks its kind).
void testLeafFollowsTheUseOfAStateBelowIt() {
  test::TestKvStorage storage{8, 100, 1};
  KvPool pool{storage, 1};
  test::TestKvTier tier;
  engine::Cache cache(pool, &tier, nullptr);
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  const uint64_t last = cacheConversation(cache, 1, 2, std::make_shared<TieredState>(control));
  require(test::stateStep(cache).gave() && cache.pollTransfers(), "the state was not written to the SSD");
  require(test::evictStep(cache).gave(), "the leaf under the state was not demoted");
  tier.complete();
  static_cast<void>(cache.pollTransfers());
  require(!cache.residentChainPages({&last, 1}) && cache.snapshot().stateCache.entries == 1 &&
              cache.snapshot().stateCache.diskBytes,
          "the state's block did not leave RAM with its state on the SSD");
  cache.checkInvariants();
  {
    const StateUse use = cache.useState(last);
    cache.checkInvariants();
  }
  cache.checkInvariants();
}

// The pages a need's units count at most (peek), and those its takes free,
// of the need's form, now or as the demotions they start land, taken one at
// a time until one takes nothing.
std::pair<uint32_t, uint32_t> countAndTakePages(engine::Cache &cache, KvPool &pool, const VictimQuery &query) {
  uint32_t counted = 0;
  for (std::optional<engine::Victim> victim = cache.peek(query, nullptr); victim;
       victim = cache.peek(query, &*victim))
    counted += victim->form == query.need.form ? victim->pages : 0;
  const auto pages = [&] {
    return pool.freePageCount(query.need.form) +
           cache.returning().landingPages[static_cast<size_t>(query.need.form)];
  };
  const uint32_t before = pages();
  for (std::optional<engine::Victim> unit = cache.peek(query, nullptr);
       unit && cache.take(query, *unit).outcome != FreeOutcome::Short; unit = cache.peek(query, nullptr)) {
  }
  cache.checkInvariants();
  return {counted, pages() - before};
}

// A page need's walk offers each dead leaf once and never overstates what it frees.
void testPageWalkOffersEachDeadLeafOnce() {
  test::TestKvStorage storage{8, 100, 1};
  KvPool pool{storage, 1};
  engine::Cache cache(pool, nullptr, nullptr);
  std::vector<uint32_t> prompt(2 * KvCache::pageTokens + 1);
  std::iota(prompt.begin(), prompt.end(), 1000);
  cache.beginRequest(1);
  require(admitTokens(cache, 1, prompt.size()).granted(), "the prompt's pages were denied");
  cache.publishCommittedBlocks(1, prompt, 2 * KvCache::pageTokens, {});
  const uint64_t first = cache.blockAt(1, KvCache::pageTokens);
  cache.publishCompositeState(first, std::make_shared<TestState>(100), false);
  cache.endRequest(1);
  const ClaimSpec growth{.cls = ClaimClass::Growth};
  const auto [counted, freed] = countAndTakePages(cache, pool, test::query(growth, {.pages = 2}));
  require(counted == 1 && freed == 1 && cache.stateResident(first),
          "the walk counted " + std::to_string(counted) + " pages, taking its units freed " + std::to_string(freed));
}

// A need the engine's limit refused is a device need: each take releases whole extents, gives up a state or, for
// the pages it was refused in place, keeps a page of their form free for its attempt, which takes it there rather
// than allocate again an extent a take released (MemoryLedger's Need; since 1.6.1 the count promised that, while the
// take released those extents).
void testEngineRefusedPageNeedIsADeviceNeed() {
  test::TestKvStorage storage{16, 100, 1};
  KvPool pool{storage, 16};
  engine::Cache cache(pool, nullptr, nullptr);
  for (uint64_t id = 1; id <= 3; ++id)
    static_cast<void>(cacheConversation(cache, id, 2, std::make_shared<TestState>(100)));
  static_cast<void>(cache.releaseEmptyExtents(false));
  const ClaimSpec claim{.cls = ClaimClass::InService};
  uint32_t takes = 0;
  for (FreeResult step; (step = test::takeFirst(cache, claim, {.bytes = 100, .pages = 2})).outcome == FreeOutcome::Met;
       ++takes)
    require(step.nowBytes % 100 == 0 && (step.nowBytes || step.stateBuffers == 1 || step.pages),
            "a take released no whole extent, gave up no state and kept no page");
  require(takes == 9 && pool.freePageCount(kv::PageForm::Full) == 6 && !cache.snapshot().stateCache.entries,
          "the takes left pages cached or states");
}

// A page need's walk reaches parents that become leaves and leaves under states; its takes free
// what its units counted.
void testPageNeedReachesParentsAndLeavesUnderStates() {
  const ClaimSpec claim{.cls = ClaimClass::InService};
  for (const bool hostRefused : {false, true}) {
    test::TestKvStorage storage{16, 100, 1};
    KvPool pool{storage, 1};
    engine::Cache cache(pool, nullptr, nullptr);
    static_cast<void>(cacheConversation(cache, 1, 8));
    const auto [counted, freed] =
        countAndTakePages(cache, pool, test::query(claim, {.hostRefused = hostRefused, .pages = 4}));
    require(counted == 8 && freed == 8,
            std::string(hostRefused ? "a page scan" : "a page need") + " of an idle conversation counted " +
                std::to_string(counted) + " pages, freed " + std::to_string(freed));
  }
  for (const bool hostRefused : {false, true}) {
    test::TestKvStorage storage{16, 100, 1};
    KvPool pool{storage, 1};
    engine::Cache cache(pool, nullptr, nullptr);
    for (uint64_t id = 1; id <= 3; ++id)
      static_cast<void>(cacheConversation(cache, id, 2, std::make_shared<TestState>(100)));
    const VictimQuery query = test::query(claim, {.hostRefused = hostRefused, .pages = 6});
    const auto [counted, freed] = countAndTakePages(cache, pool, query);
    require(counted == 6 && freed == 6 && !cache.snapshot().stateCache.entries,
            std::string(hostRefused ? "a page scan" : "a page need") + " under states counted " +
                std::to_string(counted) + " pages, freed " + std::to_string(freed));
  }
}

// A device unit freed only by the demotions it starts is marked later, and take() reports the
// extent its page completes as it lands as later bytes.
void testDeviceUnitReportsWhatItsDemotionsReturn() {
  test::TestKvStorage storage{8, 100, 1};
  KvPool pool{storage, 1};
  test::TestKvTier tier;
  auto budget = std::make_shared<model::DiskBudget>(1000);
  tier.budget = budget;
  engine::Cache cache(pool, &tier, budget);
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  const uint64_t last = cacheConversation(cache, 1, 4, std::make_shared<TieredState>(control));
  require(test::stateStep(cache).gave() && !cache.stateResident(last),
          "the state was not written");
  static_cast<void>(cache.pollTransfers());
  require(pool.freePageCount() == 1, "the open page's extent is not the one empty extent");
  const ClaimSpec host{.cls = ClaimClass::Host};
  const VictimQuery query = test::query(host, {.bytes = 100});
  const std::optional<engine::Victim> unit = cache.peek(query, nullptr);
  require(unit && unit->later, "the unit that demotes the leaf was not marked later");
  const uint64_t allocated = pool.allocatedBytes();
  const FreeResult taken = cache.take(query, *unit);
  require(taken.outcome == FreeOutcome::Pending && !taken.nowBytes && taken.laterBytes == 100 &&
              pool.allocatedBytes() == allocated && tier.demotions == 1,
          "taking the unit did not start the demotion, or did not say what lands");
  tier.complete();
  static_cast<void>(cache.pollTransfers());
  require(cache.releaseEmptyExtents(true) == 100, "the extent the landed page completed was not released");
}

// One unit of `unitBytes` above an empty floor: a pool that costs only its rebuild (an idle vision
// arena) or one the lanes read through (the expert store).
class UnitPool final : public model::ElasticPool {
public:
  explicit UnitPool(bool rebuildOnly, uint64_t unitBytes = 100) : rebuildOnly_(rebuildOnly), unitBytes_(unitBytes) {}
  [[nodiscard]] model::PoolState state() const override {
    return {.name = "unit", .currentBytes = units * unitBytes_, .capBytes = unitBytes_,
            .releaseUnitBytes = units ? unitBytes_ : 0u, .rebuildOnly = rebuildOnly_};
  }
  [[nodiscard]] uint64_t release(uint64_t) override { return std::exchange(units, 0) * unitBytes_; }
  [[nodiscard]] metal::AllocationResult grow(const metal::AllocationAdmission &) override { return {}; }
  uint64_t units = 1;

private:
  bool rebuildOnly_;
  uint64_t unitBytes_;
};

// A claim of `bytes` that can wait, for in-service work that reaches what is in use.
FreeResult claimBytes(engine::MemoryLedger &ledger, uint64_t bytes) {
  const engine::ClaimId id = ledger.open(test::kInServiceGrowth);
  const FreeResult freed = ledger.free(id, {.bytes = bytes}, 0, MemoryPressure::Normal);
  ledger.close(id);
  return freed;
}

// A claim that can wait takes the units in the one order: the cache that frees now, a pool that
// costs only its rebuild, then the cache that needs a write, and the store after them. A newer
// copied leaf meets an extent's need while an older leaf a state on the SSD needs, without a copy,
// stays; the next need takes the arena, still without a write, and the one after demotes the older
// leaf and leaves the store.
void testClaimTakesCopiedCacheThenRebuiltPoolsThenWrites() {
  test::TestKvStorage storage{8, 100, 1};
  KvPool pool{storage, 1};
  test::TestKvTier tier;
  auto budget = std::make_shared<model::DiskBudget>(1000);
  tier.budget = budget;
  engine::Cache cache(pool, &tier, budget);
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  const uint64_t older = cacheConversation(cache, 1, 1, std::make_shared<TieredState>(control));
  const uint64_t newer = cacheConversation(cache, 2, 1, std::make_shared<TieredState>(control));
  for (int state = 0; state < 2; ++state)
    require(test::stateStep(cache).gave() && cache.pollTransfers(), "a state was not written to the SSD");
  require(cache.persist(newer) == PersistStatus::Started, "the newer leaf was not copied ahead");
  tier.complete();
  static_cast<void>(cache.pollTransfers());
  static_cast<void>(cache.releaseEmptyExtents(false));
  UnitPool arena(true), store(false);
  engine::MemoryLedger ledger;
  ledger.addSource(cache);
  static_cast<void>(ledger.addPool(arena));
  static_cast<void>(ledger.addPool(store));
  const auto inMemory = [&](uint64_t block) { return cache.residentChainPages({&block, 1}) != 0; };
  const uint64_t demotions = tier.demotions;
  require(claimBytes(ledger, 100).outcome == FreeOutcome::Met && tier.demotions == demotions && !inMemory(newer) &&
              inMemory(older) && arena.units && store.units,
          "a claim that can wait took more than the copied leaf that met its need");
  require(claimBytes(ledger, 100).outcome == FreeOutcome::Met && tier.demotions == demotions && inMemory(older) &&
              !arena.units && store.units,
          "a claim demoted a leaf before it took the pool that costs only its rebuild");
  const FreeResult freed = claimBytes(ledger, 100);
  require(freed.outcome == FreeOutcome::Pending && tier.demotions == demotions + 1 && store.units &&
              freed.laterBytes == 100,
          "a claim took the store before it demoted the older leaf");
  cache.checkInvariants();
}

// A claim that can wait stops at the cache's writes while one waits for the tier, though the
// writes in flight are its own: a leaf whose demotions fill the tier leaves the store in place,
// and the claim waits for them to land.
void testOwnDemotionsHoldBackTheStore() {
  test::TestKvStorage storage{24, 100, 8};
  KvPool pool{storage, 1};
  test::TestKvTier tier;
  auto budget = std::make_shared<model::DiskBudget>(10000);
  tier.budget = budget;
  engine::Cache cache(pool, &tier, budget);
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  const uint64_t leaf = cacheConversation(cache, 1, 16, std::make_shared<TieredState>(control));
  require(test::stateStep(cache).gave() && cache.pollTransfers(), "the state was not written to the SSD");
  static_cast<void>(cache.releaseEmptyExtents(false));
  UnitPool store(false, 800);
  engine::MemoryLedger ledger;
  ledger.addSource(cache);
  ledger.setReturning([&cache] { return cache.returning(); },
                      [&cache](std::span<const uint64_t> requestIds) { return cache.returningFor(requestIds); });
  static_cast<void>(ledger.addPool(store));
  const FreeResult freed = claimBytes(ledger, 800);
  require(freed.outcome == FreeOutcome::Pending && tier.demotions == tier.transferLimit && store.units &&
              cache.residentChainPages({&leaf, 1}),
          "a claim whose own demotions filled the tier took the store");
  cache.checkInvariants();
}

// A memory reclaim demotes only what completes an extent beside the free pages: with half an
// extent free, half an extent of demotions meets an extent's need.
void testDemotionsStopWhereTheyCompleteAnExtent() {
  test::TestKvStorage storage{24, 100, 8};
  KvPool pool{storage, 1};
  test::TestKvTier tier;
  tier.transferLimit = 64;
  auto budget = std::make_shared<model::DiskBudget>(10000);
  tier.budget = budget;
  engine::Cache cache(pool, &tier, budget);
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  static_cast<void>(cacheConversation(cache, 1, 8, std::make_shared<TieredState>(control)));
  require(test::stateStep(cache).gave() && cache.pollTransfers(), "the state was not written to the SSD");
  // A request holds half of the second extent.
  cache.beginRequest(2);
  require(admitTokens(cache, 2, 4 * KvCache::pageTokens).granted(), "the request's pages were denied");
  static_cast<void>(cache.releaseEmptyExtents(false));
  engine::MemoryLedger ledger;
  ledger.addSource(cache);
  const FreeResult freed = claimBytes(ledger, 800);
  require(freed.outcome == FreeOutcome::Pending && freed.laterBytes == 800 && tier.demotions == 4,
          "a claim demoted " + std::to_string(tier.demotions) + " pages for an extent half free");
  cache.endRequest(2);
  cache.checkInvariants();
}

// A claim that can wait counts the extent a landing page completes beside the free pages as landing;
// a release of those free pages now is not counted again, since the landing then completes none. A
// leaf's demotion lands beside three free pages; a request then holds them, and a dead page beside
// three new free pages completes an extent now: a claim of two extents takes that extent and the
// store, not that extent alone.
void testAReleaseOfWhatALandingCompletesCountsOnce() {
  test::TestKvStorage storage{16, 100, 4};
  KvPool pool{storage, 1};
  test::TestKvTier tier;
  auto budget = std::make_shared<model::DiskBudget>(10000);
  tier.budget = budget;
  engine::Cache cache(pool, &tier, budget);
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  static_cast<void>(cacheConversation(cache, 1, 1, std::make_shared<TieredState>(control)));
  require(test::stateStep(cache).gave() && cache.pollTransfers(), "the state was not written to the SSD");
  static_cast<void>(cache.releaseEmptyExtents(false));
  UnitPool store(false, 400);
  engine::MemoryLedger ledger;
  ledger.addSource(cache);
  ledger.setReturning([&cache] { return cache.returning(); },
                      [&cache](std::span<const uint64_t> requestIds) { return cache.returningFor(requestIds); });
  static_cast<void>(ledger.addPool(store));
  require(claimBytes(ledger, 100).laterBytes == 400 && store.units, "the leaf's demotion did not complete an extent");
  cache.beginRequest(2);
  require(admitTokens(cache, 2, 3 * KvCache::pageTokens).granted(), "the request's pages were denied");
  static_cast<void>(cacheConversation(cache, 3, 1));
  require(pool.freePageCount() == 3 && cache.returning().landingBytes == 400, "fixture geometry changed");
  static_cast<void>(claimBytes(ledger, 800));
  require(pool.freePageCount() == 0 && !store.units,
          "a claim counted the free pages a landing completes an extent with twice");
  cache.endRequest(2);
  cache.checkInvariants();
}

// A claim that can wait counts the landing a take of its first unit lets free. A leaf's demotion
// lands beside three free pages; a state then published in RAM on the leaf keeps its page as it
// lands, so the landing completes nothing. Taking that state, with no write, lets it complete the
// extent, which the take credits: the unit offered for the state counts that extent.
void testATakeCountsTheLandingItLetsFree() {
  test::TestKvStorage storage{16, 100, 4};
  KvPool pool{storage, 1};
  test::TestKvTier tier;
  auto budget = std::make_shared<model::DiskBudget>(10000);
  tier.budget = budget;
  engine::Cache cache(pool, &tier, budget);
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  const uint64_t leaf = cacheConversation(cache, 1, 1, std::make_shared<TieredState>(control));
  require(test::stateStep(cache).gave() && cache.pollTransfers(), "the state was not written to the SSD");
  static_cast<void>(cache.releaseEmptyExtents(false));
  require(test::freeFromCache(cache, test::kInServiceGrowth, {.bytes = 100}).laterBytes == 400,
          "the leaf's demotion did not complete an extent");
  cache.publishCompositeState(leaf, std::make_shared<TestState>(100), false);
  require(pool.freePageCount() == 3 && tier.demotions == 1 && cache.returning().landingBytes == 0,
          "fixture geometry changed");
  const VictimQuery query =
      test::query(test::kInServiceGrowth, {.bytes = 400, .stateBuffers = 1});
  const std::optional<engine::Victim> unit = cache.peek(query, nullptr);
  require(unit && !unit->write && !unit->later && unit->stateBuffers == 1, "the state was not offered first");
  const FreeResult taken = cache.take(query, *unit);
  require(!cache.stateResident(leaf) && taken.laterBytes == 400 && cache.returning().landingBytes == 400,
          "taking the state did not let the landing complete the extent");
  require(unit->bytes >= taken.nowBytes + taken.laterBytes,
          "the unit counted " + std::to_string(unit->bytes) + " bytes; its take freed " +
              std::to_string(taken.nowBytes + taken.laterBytes));
  tier.complete();
  static_cast<void>(cache.pollTransfers());
  cache.checkInvariants();
}

// A release nets the landing an earlier take of its claim was credited (take plain seed 1226654). A
// demotion lands beside two free pages, completing nothing, and a deep conversation's chain stays
// for its state on the SSD, which a reclaim that cannot wait does not let go. A claim of two extents
// that can wait takes the later unit first: making room for the leaf's copy gives the state up, and
// its chain goes, until the free pages and the landing complete an extent, credited later. Its
// first block left, the unit that frees now counts the extent its release empties, which takes the
// free pages the landing was to complete an extent with: that take nets the landing and reports
// nothing new, and the claim, credited all it freed, waits; no unit repeats.
void testAReleaseNetsTheLandingAnEarlierTakeCredited() {
  test::TestKvStorage storage{20, 100, 4};
  KvPool pool{storage, 1};
  test::TestKvTier tier;
  auto budget = std::make_shared<model::DiskBudget>(10000);
  tier.budget = budget;
  engine::Cache cache(pool, &tier, budget);
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  const uint64_t leaf = cacheConversation(cache, 1, 1, std::make_shared<TieredState>(control));
  const uint64_t deep = cacheConversation(cache, 2, 6, std::make_shared<QuotaState>(budget, false));
  for (int state = 0; state < 2; ++state)
    require(test::stateStep(cache).gave() && cache.pollTransfers(), "the states were not written to the SSD");
  require(!cache.stateResident(deep) && !cache.stateResident(leaf), "a state stayed in RAM");
  require(test::evictStep(cache).gave() && tier.demotions == 1, "the leaf was not demoted");
  cache.beginRequest(3);
  require(admitTokens(cache, 3, 11 * KvCache::pageTokens).granted(), "the request's pages were denied");
  budget->setLimitBytes(budget->usedBytes());
  require(pool.freePageCount() == 2 && pool.allocatedExtents(kv::PageForm::Full) == 5 && !cache.stateResident(deep) &&
              !cache.stateResident(leaf),
          "fixture geometry changed");
  // As the ledger takes (MemoryLedger::take): each take passes the landing the takes before it credited
  // and no release netted since.
  const VictimQuery query = test::query({.cls = ClaimClass::Growth, .requestId = 1}, {.bytes = 800});
  const std::optional<engine::Victim> later = cache.peek(query, nullptr);
  require(later && later->write && later->later && later->bytes == 400, "the unit that writes was not offered first");
  const FreeResult credited = cache.take(query, *later);
  require(credited.laterBytes == 400 && !credited.nowBytes && !credited.nettedBytes && pool.freePageCount() == 7 &&
              !cache.snapshot().stateCache.entries,
          "the later unit's take did not let the landing complete an extent");
  const std::optional<engine::Victim> now = cache.peek(query, nullptr);
  require(now && !now->write && !now->later && now->bytes == 400, "the unit that frees now did not count the extent");
  VictimQuery taking = query;
  taking.landingCredited = credited.laterBytes;
  const uint64_t before = pool.allocatedBytes();
  const FreeResult netted = cache.take(taking, *now);
  require(before - pool.allocatedBytes() == 400 && netted.outcome == FreeOutcome::Met && !netted.nowBytes &&
              !netted.laterBytes && netted.nettedBytes == 400 && netted.nettedCredited == 400 && pool.freePageCount() == 4,
          "the release did not net the landing it cancelled: " + std::to_string(netted.nowBytes) + " now, " +
              std::to_string(netted.laterBytes) + " later, " + std::to_string(netted.nettedBytes) + " netted");
  // Credited all it freed, the claim has no unit left: it waits, and no unit repeats.
  require(!cache.peek(query, nullptr), "a unit was offered after the release netted the landing");
  cache.endRequest(3);
  tier.complete();
  static_cast<void>(cache.pollTransfers());
  cache.checkInvariants();
}

// A device need in place takes past its first step no landing its count left to the ledger (take plain seed 644947).
// Two demotions land beside six free Full pages of four extents, completing an extent past the runway: the count
// leaves that extent to the ledger's count of what lands, and counts 400 bytes for the release of the free pages and
// five Full leaves. The claim lacks Index pages and 1,200 bytes. Its first step evicts two leaves and releases an
// extent, which takes the free pages the landing was to complete an extent with; its next steps evict Full leaves
// before the Index ones. A step past the first that credited the landing those leaves' pages complete again gave
// 400 more later: 800 against the unit's 400. Such steps keep every page they free.
void testAnInPlaceTakeCreditsNoLandingPastItsFirstStep() {
  Spilling spill;
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  auto second = std::make_shared<TransferControl>();
  second->ready = true;
  static_cast<void>(cacheConversation(spill.cache, 1, 1, std::make_shared<TieredState>(control)));
  static_cast<void>(cacheConversation(spill.cache, 11, 1, std::make_shared<TieredState>(second)));
  // A chain whose state on the SSD keeps its pages, which free only later, sharing its first block with the
  // conversation whose pages spill below.
  static_cast<void>(cacheConversation(spill.cache, 3, 3, std::make_shared<TieredState>(control)));
  std::vector<uint32_t> prompt = Spilling::prompt(3000, 6);
  for (size_t at = KvCache::pageTokens; at < prompt.size(); ++at)
    prompt[at] += 500'000;
  spill.start(2, prompt, 6);
  require(spill.cache.writeThrough() == 6, "fixture: the spill's pages were not written through");
  spill.tier.complete();
  require(spill.cache.pollTransfers() && spill.cache.spillWritten(SpilledExtents::KeepRunway).granted(),
          "fixture: the spill's pages did not move to the Index form");
  for (int state = 0; state < 3; ++state)
    require(test::stateStep(spill.cache).gave() && spill.cache.pollTransfers(), "fixture: a state was not written");
  // The two leaves' demotions, the spilling request's pages held.
  for (int leaf = 0; leaf < 2; ++leaf)
    require(test::evictStep(spill.cache, ReclaimClass::Ordinary).gave(), "fixture: a leaf was not demoted");
  for (const uint64_t id : {4, 6, 7, 8})
    static_cast<void>(cacheConversation(spill.cache, id, 1));
  spill.cache.endRequest(2);
  spill.cache.beginRequest(10);
  require(admitTokens(spill.cache, 10, 5 * KvCache::pageTokens).granted(), "fixture: the pages were refused");
  spill.cache.endRequest(10);
  require(spill.pool.freePageCount(kv::PageForm::Full) == 6 && spill.pool.allocatedExtents(kv::PageForm::Full) == 4 &&
              spill.tier.demotions == 8 && spill.cache.returning().landingBytes == 400,
          "fixture geometry changed");
  const VictimQuery query =
      test::query({.cls = ClaimClass::Host}, {.bytes = 1200, .pages = 5, .form = kv::PageForm::Index});
  const std::optional<engine::Victim> unit = spill.cache.peek(query, nullptr);
  require(unit && !unit->write && unit->bytes == 400 && unit->pages == 4, "the unit that frees now was not counted");
  VictimQuery taking = query;
  taking.lackingBytes = 1200;
  taking.lackingPages = 5;
  const uint64_t before = spill.pool.allocatedBytes();
  const FreeResult taken = spill.cache.take(taking, *unit);
  require(taken.nowBytes + taken.laterBytes <= unit->bytes && before - spill.pool.allocatedBytes() == 400 &&
              taken.pages == 4,
          "in place, a take freed " + std::to_string(taken.nowBytes) + " bytes now and " +
              std::to_string(taken.laterBytes) + " later, and " + std::to_string(taken.pages) +
              " pages, where its unit counted 400 bytes");
  spill.tier.complete();
  static_cast<void>(spill.cache.pollTransfers());
  spill.cache.checkInvariants();
}

// An immediate exchange for two pages beside one unrelated page that may go
// and a chain at each point; with `writesAhead`, beside the idle chain with
// no copy alone (Point::Cold), and on to what the cache then writes for it.
void exchangesBesideAPoint(bool writesAhead) {
  enum class Point { Cold, Read, Writing, Closed, Copied, Staged };
  for (const Point point : {Point::Cold, Point::Read, Point::Writing, Point::Closed, Point::Copied, Point::Staged}) {
    if (writesAhead && point != Point::Cold)
      continue;
    test::TestKvTier tier;
    test::TestKvStorage storage{6, 100, 1};
    KvPool pool(storage, 5);
    engine::Cache cache(pool, &tier, nullptr);
    uint64_t root = 0;
    const auto publish = [&](uint64_t id, const std::vector<uint32_t> &prompt) {
      const uint32_t tokens = static_cast<uint32_t>(prompt.size() - 1);
      cache.beginRequest(id);
      require(cache.ensureTokens(id, tokens).granted(), "prefix pages missing");
      const uint64_t block = test::publishBlocks(cache, id, prompt, tokens);
      if (id == 1)
        root = cache.blockAt(id, KvCache::pageTokens);
      cache.endRequest(id);
      return block;
    };
    const std::vector<uint32_t> prompt(129, 41);
    const uint64_t leaf = publish(1, prompt);
    auto control = std::make_shared<TransferControl>();
    const bool closed = point == Point::Closed || point == Point::Copied;
    control->ready = point != Point::Writing && !closed;
    cache.publishCompositeState(leaf, std::make_shared<TieredState>(control), false);
    if (point != Point::Staged) {
      require(reclaimStateBytes(cache) == 100, "state did not start writing");
      static_cast<void>(cache.pollTransfers());
      if (point == Point::Copied) {
        tier.transferLimit = 4;
        static_cast<void>(cache.persist(leaf));
        tier.complete();
        static_cast<void>(cache.pollTransfers());
        require(cache.snapshot().kvTier.diskBlocks == 4 && test::evictStep(cache).gave(),
                "the copied leaf did not leave its ancestors in memory");
      } else {
        demoteLeaves(cache, tier, 1);
      }
    }
    publish(2, std::vector<uint32_t>(33, 42));
    if (point == Point::Staged)
      cache.publishCompositeState(root, std::make_shared<TestState>(100), false);
    CacheLookup read;
    if (point == Point::Read)
      read = cache.lookup(prompt, {});

    // The KV file can stop taking writes while a separate state write is pending.
    if (closed)
      tier.writableFile = false;
    MemoryLedger ledger;
    ledger.addSource(cache);
    const ClaimSpec spec{.cls = ClaimClass::Start, .requestId = 3, .timing = NeedTiming::Immediate};
    const Need need{.bytes = 200, .unheldStateBuffer = true,
                    .keptPages = {pool.freePageCount(kv::PageForm::Full)}, .afterStart = true};
    const ClaimId id = ledger.open(spec);
    const auto before = cache.snapshot();
    const uint64_t offer = ledger.available(spec, need, 0, MemoryPressure::Warning);
    const FreeResult taken = ledger.free(id, need, 0, MemoryPressure::Warning, FreeMode::ImmediateExchange);
    ledger.close(id);
    cache.checkInvariants();
    if (point == Point::Copied) {
      require(offer == need.bytes && taken.nowBytes == need.bytes && taken.outcome == FreeOutcome::Met,
              "the exchange missed an idle chain");
    } else {
      require(offer == 100 && !taken.nowBytes && taken.outcome == FreeOutcome::Short &&
                  cache.snapshot().pool.pagesPrefix == before.pool.pagesPrefix && cache.probe(prompt, {}).cachedTokens() == 128,
              point == Point::Cold ? "an exchange gave up an idle chain with no copy"
                                   : "a busy chain paid for an exchange or cost an unrelated page");
    }
    if (!writesAhead)
      continue;
    // The idle chain's leaf is written for the exchange, which takes nothing
    // meanwhile; as the copy lands its page pays, and the next turn still
    // finds the whole prefix.
    const uint32_t demotions = tier.demotions;
    ledger.writeAhead(spec, need, need.bytes - offer, MemoryPressure::Warning);
    require(tier.demotions == demotions + 1 && cache.snapshot().pool.pagesPrefix == before.pool.pagesPrefix,
            "the chain an exchange lacked was not written, or went before its copy landed");
    ledger.writeAhead(spec, need, need.bytes - offer, MemoryPressure::Warning);
    require(tier.demotions == demotions + 1, "a second exchange wrote more than the first lacked");
    tier.complete();
    require(cache.pollTransfers(), "the chain's copy did not land");
    const ClaimId again = ledger.open(spec);
    const FreeResult met = ledger.free(again, need, 0, MemoryPressure::Warning, FreeMode::ImmediateExchange);
    ledger.close(again);
    cache.checkInvariants();
    require(met.outcome == FreeOutcome::Met && met.nowBytes == need.bytes && cache.probe(prompt, {}).cachedTokens() == 128,
            "the exchange was not paid once the chain was written, or the chain was lost");
  }
}

// One unrelated page may go. A claim for two must leave it alone when
// the other pages lead to a point somebody reads, writes or will write, and
// when they have no copy.
void testAnImmediateExchangeKeepsTheAncestorsOfABusyPoint() { exchangesBesideAPoint(false); }

// An idle chain with no copy pays once it is written, its leaf's copy
// starting for the exchange that lacked it (Cache::writeAhead).
void testAnExchangeHasTheIdleChainItLacksWritten() { exchangesBesideAPoint(true); }

// A leaf a disk subtree depends on, which a tier that takes no writes lets go with that subtree, goes
// while a state's write is in flight elsewhere, as the count reaches its page; it stays while the state
// being written lies in that subtree, until that write lands (take-used tight seed 60576: a claim waited
// for a write it did not need, and took a state in use for nothing).
void testADiskSubtreeGoesBesideAStateWriteElsewhere() {
  for (const bool inside : {false, true}) {
    test::TestKvTier tier;
    CacheFixture fixture(&tier);
    auto landed = std::make_shared<TransferControl>();
    landed->ready = true;
    auto held = std::make_shared<TransferControl>();
    fixture.cache.publishCompositeState(fixture.blocks[3], std::make_shared<TieredState>(inside ? held : landed),
                                        false);
    require(reclaimStateBytes(fixture.cache) == 100, "the deep state was not written");
    static_cast<void>(fixture.cache.pollTransfers());
    require(test::evictStep(fixture.cache).gave() && tier.demotions == 1, "the leaf under the state was not written");
    tier.complete();
    static_cast<void>(fixture.cache.pollTransfers());
    if (!inside) {
      fixture.cache.publishCompositeState(fixture.blocks[0], std::make_shared<TieredState>(held), false);
      require(reclaimStateBytes(fixture.cache) == 100, "the state above was not written");
    }
    tier.writableFile = false;
    require(fixture.cache.snapshot().pool.pagesPrefix == 3 && fixture.cache.snapshot().kvTier.diskBlocks == 1,
            "fixture geometry changed");
    const FreeResult freed = test::evictStep(fixture.cache);
    if (!inside) {
      require(freed.gave() && fixture.cache.snapshot().pool.pagesPrefix == 2 &&
                  fixture.cache.snapshot().kvTier.diskBlocks == 0,
              "a state's write elsewhere kept the leaf and its disk subtree");
    } else {
      require(!freed.gave() && fixture.cache.snapshot().pool.pagesPrefix == 3 &&
                  fixture.cache.snapshot().kvTier.diskBlocks == 1,
              "the disk subtree went under the state being written");
    }
    held->ready = true;
    static_cast<void>(fixture.cache.pollTransfers());
    if (inside)
      require(test::evictStep(fixture.cache).gave() && fixture.cache.snapshot().pool.pagesPrefix == 2 &&
                  fixture.cache.snapshot().kvTier.diskBlocks == 0,
              "the disk subtree stayed once the write had landed");
    fixture.cache.checkInvariants();
  }
}

// A demotion frees its page as it lands only once nothing in RAM holds its block: one started before
// its child's demotion lands with its child still resident, so no claim counts its page as landing
// (take-used forked seed 66773: a phase that frees with no write counted an extent that only a later
// reclaim frees). A leaf's demotion starts; a request then extends the chain past it, and the new
// leaf, below which a state was written, is demoted too.
void testADemotionStartedBeforeItsChildsCountsNoLanding() {
  test::TestKvTier tier;
  tier.transferLimit = 64;
  CacheFixture fixture(&tier);
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  fixture.cache.publishCompositeState(fixture.blocks[3], std::make_shared<TieredState>(control), false);
  require(reclaimStateBytes(fixture.cache) == 100 && fixture.cache.pollTransfers() &&
              test::evictStep(fixture.cache).gave() && tier.demotions == 1,
          "the leaf's demotion did not start");
  constexpr uint32_t extended = 5 * KvCache::pageTokens;
  std::vector<uint32_t> longer = fixture.prompt;
  longer.pop_back();
  for (uint32_t row = 0; row <= KvCache::pageTokens; ++row)
    longer.push_back(5000 + row);
  fixture.storage.budgetPages = 5;
  auto lookup = fixture.lookup(129);
  fixture.cache.beginRequest(2);
  require(admitRestore(fixture.cache, 2, lookup).granted() && admitTokens(fixture.cache, 2, extended).granted(),
          "the request did not extend the chain being demoted");
  lookup = {};
  fixture.cache.publishCommittedBlocks(2, longer, extended, {});
  const uint64_t child = fixture.cache.blockAt(2, extended);
  fixture.cache.endRequest(2);
  fixture.cache.publishCompositeState(child, std::make_shared<TieredState>(control), false);
  require(reclaimStateBytes(fixture.cache) == 100 && fixture.cache.pollTransfers(), "the child's state was not written");
  require(test::evictStep(fixture.cache).gave() && tier.demotions == 2, "the child's demotion did not start");
  // Every unit a claim that can wait is offered as freeing with no write frees what it counted.
  const VictimQuery query = test::query(test::kInServiceGrowth, {.bytes = 200});
  for (std::optional<engine::Victim> unit = fixture.cache.peek(query, nullptr); unit && !unit->write;
       unit = fixture.cache.peek(query, nullptr)) {
    const FreeResult taken = fixture.cache.take(query, *unit);
    require(taken.nowBytes + taken.laterBytes >= unit->bytes,
            "a unit counted " + std::to_string(unit->bytes) + " bytes with no write; its take freed " +
                std::to_string(taken.nowBytes + taken.laterBytes));
    if (!taken.gave())
      break;
  }
  tier.complete();
  static_cast<void>(fixture.cache.pollTransfers());
  fixture.cache.checkInvariants();
}

// A take whose write makes room at a full quota may give up a point on the SSD; a point that and another
// conversation's point superseded together is history then, and the same take releases it with no write. No count
// foresees what the quota gives up, so the units that release frees count with the quota's (Cache::
// unitsFreedElsewhere), as those of the state given up do (take-used forked seed 21777). Three conversations part
// at a point on the SSD whose units a running lane passed: one on the SSD wholly, the oldest point; one the lane
// runs on, its point on the SSD; and one apart whose leaves' demotions find the quota full.
void testAPointTheQuotaLeftHistoryCountsWithTheQuota() {
  test::TestKvTier tier(false, 200);
  tier.capacity = 64;
  tier.transferLimit = 16;
  auto budget = std::make_shared<model::DiskBudget>(100000);
  tier.budget = budget;
  test::TestKvStorage storage{192, 100, 4};
  KvPool pool{storage, 4};
  engine::Cache cache(pool, &tier, budget, std::nullopt, CacheWindowPolicy{Windowed::kWindowPages, Windowed::kUnitPages});
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  control->capacity = 8;
  const auto toDisk = [&](uint64_t block, uint64_t lane) {
    require(cache.publishStateToDisk(block, [&](std::function<void()>) { return writeState(control); }, false, lane),
            "fixture: a publication to the SSD was refused");
    static_cast<void>(cache.pollTransfers());
  };
  // Writes the units of the points on the SSD whose pages are idle, then drops `leaves` copied leaves.
  const auto writeAndDrop = [&](uint32_t leaves, uint32_t others) {
    for (int step = 0; step < 8 && cache.snapshot().window->windowUnits > others; ++step) {
      static_cast<void>(test::takeStep(cache, test::kInServiceGrowth, {.pages = 2 * Windowed::kUnitPages}));
      tier.complete();
      static_cast<void>(cache.pollTransfers());
    }
    for (uint32_t leaf = 0; leaf < leaves; ++leaf)
      require(test::evictStep(cache).gave(), "fixture: a copied leaf was not dropped");
  };
  const std::vector<uint32_t> shared = Windowed::prompt(1000, 2);
  const auto branch = [&](uint32_t first) {
    std::vector<uint32_t> tokens(shared.begin(), shared.end() - 1);
    for (uint32_t row = 0; row <= 2 * KvCache::pageTokens; ++row)
      tokens.push_back(first + row);
    return tokens;
  };
  // The oldest point, on the SSD wholly, one its conversation went on from to a point of its own (a finished
  // request's last point alone supersedes nothing).
  const std::vector<uint32_t> gone = branch(20'000);
  cache.beginRequest(1);
  require(admitTokens(cache, 1, gone.size()).granted(), "fixture: the first branch was refused");
  cache.publishCommittedBlocks(1, gone, 3 * KvCache::pageTokens, {});
  const uint64_t goneAt = cache.blockAt(1, 3 * KvCache::pageTokens);
  toDisk(goneAt, 1);
  cache.publishCommittedBlocks(1, gone, 4 * KvCache::pageTokens, {});
  toDisk(cache.blockAt(1, 4 * KvCache::pageTokens), 1);
  cache.endRequest(1);
  writeAndDrop(2, 0);
  // The lane's conversation: the point where they part and its own, both on the SSD.
  const std::vector<uint32_t> running = branch(30'000);
  cache.beginRequest(2);
  CacheLookup lookup = cache.lookup(running, {});
  require(admitRestore(cache, 2, lookup).granted(), "fixture: the lane did not take the shared pages");
  lookup = {};
  for (uint32_t pages = 1; pages <= 4; ++pages) {
    static_cast<void>(cache.cutPageTable(2));
    require(admitTokens(cache, 2, pages * KvCache::pageTokens + 1).granted(), "fixture: the lane was refused");
    cache.publishCommittedBlocks(2, running, pages * KvCache::pageTokens, {});
    if (pages == 2 || pages == 4)
      toDisk(cache.blockAt(2, pages * KvCache::pageTokens), 2);
  }
  const uint64_t point = cache.blockAt(2, 2 * KvCache::pageTokens);
  // A conversation apart, its point's tail written and dropped, its first blocks without copies.
  const uint32_t lanes = cache.snapshot().window->windowUnits;
  const std::vector<uint32_t> apart = Windowed::prompt(50'000, 4);
  cache.beginRequest(3);
  require(admitTokens(cache, 3, apart.size()).granted(), "fixture: the conversation apart was refused");
  cache.publishCommittedBlocks(3, apart, 4 * KvCache::pageTokens, {});
  toDisk(cache.blockAt(3, 4 * KvCache::pageTokens), 3);
  cache.endRequest(3);
  writeAndDrop(2, lanes);
  const std::vector<uint32_t> other = Windowed::prompt(70'000, 3);
  cache.beginRequest(5);
  require(admitTokens(cache, 5, other.size()).granted(), "fixture: the other conversation was refused");
  cache.publishCommittedBlocks(5, other, 3 * KvCache::pageTokens, {});
  toDisk(cache.blockAt(5, 3 * KvCache::pageTokens), 5);
  cache.endRequest(5);
  writeAndDrop(2, lanes);
  // A state in RAM on the lane's chain, newer than those leaves, that waits for a write.
  cache.publishCompositeState(cache.blockAt(2, 3 * KvCache::pageTokens), std::make_shared<TestState>(100), false, 2);
  static_cast<void>(cache.releaseEmptyExtents(false));
  budget->setLimitBytes(budget->usedBytes());
  // A request holds free pages, so that a demotion's landing beside the one left completes no extent.
  cache.beginRequest(4);
  require(admitTokens(cache, 4, 3 * KvCache::pageTokens).granted(), "fixture: the holder was refused");
  require(pool.freePageCount() == 1 && cache.snapshot().stateCache.entries == 7 && cache.newestPoint(point) &&
              cache.newestPoint(goneAt),
          "fixture geometry changed: " + std::to_string(pool.freePageCount()) + " free pages, " +
              std::to_string(cache.snapshot().stateCache.entries) + " states");
  const VictimQuery query = test::query(test::kInServiceGrowth, {.bytes = 400, .stateBuffers = 1});
  // Takes as the ledger takes them, of what lands later, until the quota gives the oldest point up.
  for (int step = 0; step < 6 && cache.newestPoint(goneAt); ++step) {
    const uint64_t elsewhere = cache.unitsFreedElsewhere();
    std::optional<engine::Victim> unit = cache.peek(query, nullptr);
    while (unit && !unit->later)
      unit = cache.peek(query, &*unit);
    require(unit.has_value(), "fixture: no unit was offered");
    static_cast<void>(cache.take(query, *unit));
    if (!cache.newestPoint(goneAt))
      require(!cache.newestPoint(point) && cache.unitsFreedElsewhere() > elsewhere,
              "a take whose write gave a point up released the point that left history with no write, and counted "
              "its units as the walk's releases");
    tier.complete();
    static_cast<void>(cache.pollTransfers());
  }
  require(!cache.newestPoint(goneAt), "fixture: the quota gave no point up");
  static_cast<void>(cache.cutPageTable(2));
  cache.endRequest(2);
  cache.endRequest(4);
  cache.checkInvariants();
}

// Growth counts no page a copy in flight holds: the copy frees nothing until it lands, so the dead
// leaf beside it, which alone cannot fund the unit, stays.
void testGrowthCountsNoPageInTransfer() {
  test::TestKvStorage storage{8, 100, 1};
  KvPool pool{storage, 1};
  test::TestKvTier tier;
  tier.transferLimit = 64;
  auto budget = std::make_shared<model::DiskBudget>(10000);
  tier.budget = budget;
  engine::Cache cache(pool, &tier, budget);
  tier.capacity = 16;
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  const uint64_t dead = cacheConversation(cache, 1, 1);
  const uint64_t copied = cacheConversation(cache, 2, 3, std::make_shared<TieredState>(control));
  require(test::stateStep(cache).gave() && cache.pollTransfers(), "the state was not written to the SSD");
  require(cache.persist(copied) == PersistStatus::Started, "the chain was not copied ahead");
  static_cast<void>(cache.releaseEmptyExtents(false));
  engine::MemoryLedger ledger;
  ledger.addSource(cache);
  const engine::ClaimId claim = ledger.open({.cls = ClaimClass::Growth, .timing = NeedTiming::Immediate});
  const FreeResult freed = ledger.free(claim, {.bytes = 300}, 0, MemoryPressure::Normal);
  ledger.close(claim);
  require(freed.outcome == FreeOutcome::Short && !freed.nowBytes && cache.residentChainPages({&dead, 1}),
          "growth took the dead leaf for a unit only copies in flight could fund");
}

// Growth takes nothing when what the cache frees now cannot fund its unit: a state whose write
// waits for the one in flight counts for nothing, so the dead chain beside it stays (one of its two
// extents would go, the other is the runway growth keeps).
void testGrowthCountsNoStateThatWaitsForAWrite() {
  test::TestKvStorage storage{8, 100, 1};
  KvPool pool{storage, 1};
  test::TestKvTier tier;
  engine::Cache cache(pool, &tier, nullptr);
  auto control = std::make_shared<TransferControl>();
  const uint64_t dead = cacheConversation(cache, 1, 2);
  static_cast<void>(cacheConversation(cache, 2, 1, std::make_shared<TieredState>(control)));
  // The resume point, which growth keeps, copied ahead: its write holds the
  // staging buffer.
  const uint64_t point = cacheConversation(cache, 3, 1, std::make_shared<TieredState>(control));
  require(cache.persist(point) == PersistStatus::Started && control->slots == 1, "the resume point was not copied");
  static_cast<void>(cache.releaseEmptyExtents(false));
  engine::MemoryLedger ledger;
  ledger.addSource(cache);
  ledger.setBufferBytes([&control](uint32_t states, bool, bool) { return control->poolBytes(states); });
  const engine::ClaimId claim = ledger.open({.cls = ClaimClass::Growth, .timing = NeedTiming::Immediate});
  const FreeResult freed = ledger.free(claim, {.bytes = 200}, 0, MemoryPressure::Normal);
  ledger.close(claim);
  require(freed.outcome == FreeOutcome::Short && !freed.nowBytes && cache.residentChainPages({&dead, 1}),
          "growth took the dead leaf for a unit only a state's write could fund");
}

// The state the idle staging buffer writes lets go of the copied blocks of its chain as it leaves
// RAM: the walk counts them with it, and growth that cannot wait takes the state, starting its
// write, then those blocks, with no demotion.
void testStagedStateFreesItsCopiedChain() {
  test::TestKvStorage storage{8, 100, 1};
  KvPool pool{storage, 1};
  test::TestKvTier tier;
  tier.transferLimit = 64;
  tier.capacity = 16;
  engine::Cache cache(pool, &tier, nullptr);
  auto control = std::make_shared<TransferControl>();
  control->ready = true;
  control->capacity = 4;
  // A conversation of three blocks, its point at the second and the one it
  // went on to at the third, which write-behind copied with its chain.
  std::vector<uint32_t> prompt(3 * KvCache::pageTokens + 1);
  std::iota(prompt.begin(), prompt.end(), 1000);
  cache.beginRequest(1);
  require(admitTokens(cache, 1, prompt.size()).granted(), "the conversation's pages were denied");
  cache.publishCommittedBlocks(1, prompt, 3 * KvCache::pageTokens, {});
  const uint64_t earlier = cache.blockAt(1, 2 * KvCache::pageTokens);
  const uint64_t newest = cache.blockAt(1, 3 * KvCache::pageTokens);
  cache.endRequest(1);
  cache.publishCompositeState(earlier, std::make_shared<TieredState>(control), false);
  cache.publishCompositeState(newest, std::make_shared<TieredState>(control), false);
  PersistStatus status = PersistStatus::Started;
  for (int step = 0; step < 16 && status != PersistStatus::Durable; ++step) {
    status = cache.persist(newest);
    tier.complete();
    static_cast<void>(cache.pollTransfers());
  }
  require(status == PersistStatus::Durable && tier.demotions == 3, "the newest point was not copied with its chain");
  // The resume point, which growth keeps, on a block of its own.
  static_cast<void>(cacheConversation(cache, 2, 1, std::make_shared<TestState>(100)));
  static_cast<void>(cache.releaseEmptyExtents(false));
  engine::MemoryLedger ledger;
  ledger.addSource(cache);
  ledger.setBufferBytes([&control](uint32_t states, bool, bool) { return control->poolBytes(states); });
  const engine::ClaimId claim = ledger.open({.cls = ClaimClass::Growth, .timing = NeedTiming::Immediate});
  // Both states' buffers and two of the chain's three extents, the third
  // the runway growth keeps.
  const FreeResult freed = ledger.free(claim, {.bytes = 400}, 0, MemoryPressure::Normal);
  ledger.close(claim);
  require(freed.outcome == FreeOutcome::Met && freed.nowBytes == 200 && !cache.stateResident(earlier) &&
              cache.snapshot().stateCache.offloads == 2 && tier.demotions == 3,
          "growth did not take the state the staging buffer writes and the copied chain it frees");
  cache.checkInvariants();
}

int main() {
  try {
    testStateInUseGoesLast();
    testKvAStateInUseNeedsGoesLast();
    testStateUsesAreCountedPerBlock();
    testKvInUseFollowsItsState();
    testEndRequestStampsOnlyTheReplayPoint();
    testKeepResumePointKeepsTheNewestOrdinaryPublication();
    testStatesInUseAreOrdinary();
    testInUseGoesWhenWhatLandsReturnsNoPage();
    testDiskReplacementTakesStatesInUseLast();
    testPageShortageTakesLeavesInUseLast();
    testKvAStateInUseNeedsNeverPinsMemory();
    testOrdinaryDemotionKeepsCopiesInUse();
    testPromotionSkipsForAStateInUse();
    testInUseEvictionsCountChoices();
    testDeadKvGoesBeforeOlderStates();
    testPendingDemotionLeavesOtherKvOpen();
    testLargeSharedDiskRestore();
    testRefusedRestoresStopAtTheFirstRefusal();
    testPageReuseTakesKvBeforeStates();
    testLookupKeepsADiskChainsResidentBoundaryWarm();
    testRestoreKeepsTheBlockItExtends();
    testDemotionKeepsThePageUnderANewState();
    testAStateInRamSitsOnAPage();
    testCancelledRestoreKeepsThePageUnderANewState();
    testBusyTierPreservesDiskVictim();
    testCancelledRestoreStopsQueuedReads();
    testDiskCheckpointRamAccounting();
    testOrdinaryPublicationUpgradesDiskCheckpoint();
    testKvDemotionAndRestoreLifecycle();
    testEvictedCheckpointsAndSupersededPointsStayOnTheSsd();
    testSparseHistoryWritesAPointEveryEightThousandTokens();
    testAHistoryWriteTakesNoPointsOnlyCopy();
    testTailsDropAndParentsFollowToDisk();
    testDiskCopiesNoStateNeedsGoWithTheLeaf();
    testRefusedDemotionKeepsTheLeafWhileTransfersLand();
    testUnusableTierDropsTheLeafInstead();
    testSpentWriteBudgetWritesNoState();
    testSpentWriteBudgetKeepsToMemory();
    testLimitBelowASlotMakesNoRoom();
    testSecondStateWaitsForTheWrite();
    testWaitingCheckpointHoldsBackNothingElse();
    testFullTierStopsTheScan();
    testRestoresInFlightReturnNothingToAShortfall();
    testParentGoesWithItsDiskChildrenWhenNoWriteCanStart();
    testPendingPagesGateAllocation();
    testTransferFailures();
    testFailedRestoreDropsTheBlocksBelow();
    testDemotionCostsNoSecondState();
    testPromotionIdentityAndDenial();
    testPromotionNeverDropsAUniqueState();
    testOpportunisticReplyGoesWithoutAWrite();
    testRepublicationKeepsTheDiskCopy();
    testLostStatesAreCounted();
    testDiskReplacementSpansStatesAndKv();
    testDiskPublicationLifecycle();
    testDiskPublicationFailure();
    testFailedWriteUnderALookup();
    testInvalidatedStateUnderALookup();
    testCheckpointReplacedUnderALookup();
    testAdoptedCheckpointReplacedUnderALookup();
    testFailedWriteIsCountedAfterItsEntryLeft();
    testDiskPublicationMakesRoom();
    testRollingCheckpointsUseTheTier();
    testDiskQuotaKeepsTheOnlyCopyAQueuedRequestRestores();
    testCertainReuseByClass();
    testAFullTemporaryQuotaStillDemotesByReplacingItsOldestCopy();
    testAFullTemporaryQuotaGivesWayByUseAndKeepsAQueuedRestore();
    testAFullTemporaryQuotaRefusesAWriteOfAConversationUsedLonger();
    testConversationsTakingTurnsAtAFullTemporaryQuotaResume();
    testASideBranchsStateOnTheSsdLeavesTheTipAPoint();
    testARefusedWriteSearchesTheOrdersOnce();
    testALeafWhoseWriteFindsNoSlotGoesWithItsSubtree();
    testAWaitingClaimDemotesAWholeChainRunAtOnce();
    testAMemoryClaimForAPageTakesACachedPageInPlace();
    testQuotaWithoutTheKvTier();
    testInvalidationDuringOffload();
    testDemotionFreesTheBufferAtOnce();
    testTierOnlyAddsToTierOff();
    testDiskPromotionAndInvalidation();
    testTieredStateLifecycle();
    testTieredWriteReuseAndFailure();
    testCheckpointLookupProbeDoesNotPromote();
    testCheckpointRetirementRespectsUseAndPublicationIdentity();
    testRestoredCheckpointsKeepTheirEvictionPriority();
    testCheckpointReclaimPrecedesOlderKv();
    testCheckpointPinsAndBoundaryUpgrade();
    testCheckpointPressurePreservesHotPrefix();
    testSchedulingProbeDoesNotChangeCachePolicy();
    testValidAdmissionProbePreservesLookupAndAccounting();
    testProbeRefreshFollowsTheGraph();
    testProbeRechecksStateChanges();
    testProbeFallsBackWhenKvChanges();
    testProbeBindsImageIdentity();
    testCacheSaltSeparatesPrompts();
    testProbeCannotCrossCaches();
    testPageTableReportsWhatChanged();
    testNewPagesTheWorkDoesNotFillComeCleared();
    testWindowedTailPagesComeCleared();
    testPrefillSplitClearsOnlyTheNewPartialBlock();
    testCacheLookupAndOneTokenReplay();
    testLazyJunctionMaterialization();
    testLazyJunctionOnlyAtABranchPoint();
    testByteLruAndPins();
    testCheckpointDoesNotOutrankTheResumePoint();
    testKvEvictionInvalidatesStateFirst();
    testStatePublicationValidation();
    testDuplicateProbePromotesStateWithoutLookupAccounting();
    testUnifiedRecencyAndReleasedByteAccounting();
    testFinishedRequestLeavesTailKvBeforeItsState();
    testReclaimCountsDoNotGrowWithTheCache();
    testTakesDoNotGrowWithTheCache();
    testLeafFollowsTheUseOfAStateBelowIt();
    testCompactionReturnsFreePagesBeforeEvicting();
    testCompactionFollowsOnlyTheMovedBlocks();
    testCompactionLeavesTheRunway();
    testCompactionLeavesAPageBeingRestored();
    testCompactionLeavesAPageBeingDemoted();
    testReplacementKeepsTheExtentItEmpties();
    testSpillMovesLandedPagesToTheIndexForm();
    testSpilledFullExtentsLeaveMemory();
    testSpillAtTheMemoryWall();
    testFullReclaimReachesAnIdleSpilledChain();
    testFullShortfallReleasesEmptyIndexExtents();
    testCriticalKeepsTheIndexRunway();
    testIndexShortfallCompactsOnlyFullExtents();
    testANeedInPlaceEmptiesNoExtentOfItsForm();
    testAPageNeedOfAFormTheCacheHoldsNoneOfCountsNothing();
    testReusablePagesCountTheirForm();
    testPendingPagesCountWritesThatSpill();
    testWritesThatFreeNothingHoldNothingBack();
    testWritesShortOfARefusalHoldNothingBack();
    testMemoryReclaimEmptiesAnExtentBesideWritesThatSpill();
    testConversionWaitsForItsPagesToSpill();
    testConversionAtTheWallFindsTheRunway();
    testUnspillOnlyAsTheOnlyHolder();
    testAnUnspillLeavesTheHeldFreePages();
    testWritersMoveOntoPagesBeingWritten();
    testAFailedRestoresPageIsNeverWritten();
    testQuotaGivesUpOnlyCopiesNothingReads();
    testQuotaKeepsTheSpilledLeafOfAStateInRam();
    testCommittedPagesTakeTheSpilledChainOfAStateInRam();
    testUnreadableCopyLeavesBeforeTheCommandThatReadIt();
    testCommitmentsLockQuotaUntilWritten();
    testACopyWrittenBeforeTheRestoreReturnsItsCommitment();
    testAWriterBesideARestoreHoldsNoCopyOfIt();
    testACommitmentLeavesRoomForTheCopiesItsRestoreHolds();
    testARestoreReadsAChainOnlyAsFarAsItMatches();
    testWriteThroughResumesBesideCopiesThatFillTheRoom();
    testFailedWritesKeepTheirCommitment();
    testPagesPastTheCommitmentCommitTheirSlots();
    testAConversionsHistoryWithCopiesIsReleasedAtOnce();
    testEveryHolderDecidesWhetherAPageSpills();
    testBlocksAreWrittenOnce();
    testOwedCopiesReturnWhileAnyIsWritten();
    testRecomputedBlocksSpillToCopiesOfTheirPages();
    testUnreadableCopyLeavesWithItsHolders();
    testPoisonedBlockLeavesOnceItsWriteLands();
    testWritersKeepTheirPages();
    testWindowUnitsGoWithTheirBlocks();
    testStateTailsCountOnTheirBlocks();
    testAUnitLeavesWhenNoLaneOrPointHoldsIt();
    testALaneLetsGoOfThePassedUnitsBeforeItGrows();
    testStatesNeedTheUnitsOfTheirTail();
    testATailHeldThroughItsPublicationKeepsTheUnitsOfBlocksAnotherWriterTookOver();
    testHistoryThatSharesAUnitLeavesTogether();
    testFullShortfallsTakeTheTailsBeforeAnyLeafGoes();
    testFullShortfallsTakeTheHistoryTheSsdKeeps();
    testAKeptPointsLandedPartsCostNoNewerPoint();
    testHistoryWaitsForWriteCapacity();
    testAnEvictedStopNoLongerEndsTheHistorySearch();
    testARoomMadeForAWriteKeepsTheUnitsTheNewTailPins();
    testRefusedLanesTakeTheTailsBehindThem();
    testALaneTakesBackTheTailsOfTurnsThatLeftItsChain();
    testALaneAtTheWallTakesThePointsBehindItAndKeepsItsDurableCopy();
    testIdleConversationsKeepTheirBasePagesBeforeTheyLoseAnything();
    testLanesHoldAndLetGoOfUnitsTogether();
    testFullShortfallsAtTheWallTakeDeadLeavesFirst();
    testRestoresReturnNothing();
    testHeldDemotionReturnsNoPage();
    testImmediateEvictionCountsNoLandingPage();
    testReturningSplitsLandingAndOwed();
    testPeekHasNoSideEffects();
    testResumePointAndWantedChainsAreCertainReuse();
    testInUseUnitsComeOnlyWithReachInUse();
    testBurstReclaimTakesWholeExtentsOncePerNeed();
    testGrowthNeedKeepsTheFreePagesItTakes();
    testDeviceNeedReachesTheLeavesPastTheStates();
    testGrowthPastAStateWriteReachesTheIdleChains();
    testDeviceNeedKeepsKvBesideTheIndexRunway();
    testDeviceNeedPassesOverLeavesOfFormsOutOfReach();
    testARefusedRequestWaitsForThePageOnItsWayBack();
    testAStateNeedCountsTheStagingBufferOnce();
    testImmediateWalksOfferWhatLandsLaterInItsPlace();
    testImmediateDeviceWalkPassesOverWhatAWriteFrees();
    testDeviceWalkOffersTheStagedWriteAsAUnit();
    testPageWalkOffersEachDeadLeafOnce();
    testEngineRefusedPageNeedIsADeviceNeed();
    testPageNeedReachesParentsAndLeavesUnderStates();
    testDeviceUnitReportsWhatItsDemotionsReturn();
    testClaimTakesCopiedCacheThenRebuiltPoolsThenWrites();
    testOwnDemotionsHoldBackTheStore();
    testDemotionsStopWhereTheyCompleteAnExtent();
    testAReleaseOfWhatALandingCompletesCountsOnce();
    testATakeCountsTheLandingItLetsFree();
    testAReleaseNetsTheLandingAnEarlierTakeCredited();
    testAnInPlaceTakeCreditsNoLandingPastItsFirstStep();
    testAnImmediateExchangeKeepsTheAncestorsOfABusyPoint();
    testAnExchangeHasTheIdleChainItLacksWritten();
    testADiskSubtreeGoesBesideAStateWriteElsewhere();
    testADemotionStartedBeforeItsChildsCountsNoLanding();
    testAPointTheQuotaLeftHistoryCountsWithTheQuota();
    testGrowthCountsNoPageInTransfer();
    testGrowthCountsNoStateThatWaitsForAWrite();
    testStagedStateFreesItsCopiedChain();
    testASpentWriteBudgetOrdersRecoveryPointsAsNoTierDoes();
    testAHeadConversationsPartBelowStaysAPoint();
    testReplyStatesNoPromptRenderedThroughAreHistory();
    testASideRequestFromTheTipLeavesTheTipAPoint();
    testAShortSideAnswerFromTheTipLeavesTheTipAPoint();
    testAnEditOfTheLastMessageResumesAtThePreviousReplysEnd();
    testAForkedJunctionStaysAPointWhileItsTurnRuns();
    testARunningTurnsReplayPointLeavesItsJunctionAPoint();
    testAConversationGoingOnTwiceMakesItsPointsHistory();
    testAHeadThatMovesWithItsConversationIsHistoryBehindIt();
    testASiblingReplyIsNoOrphanWhileItsConversationMayGoOn();
    testAHeadWithAnotherAppsHeadBelowItStaysAHead();
    testAHeadOneConversationUsedOutlastsItsTurns();
    testAReplyLeftInsideTheBlockItSharesWithItsPromptIsHistory();
    testADurablePointIsHistoryOnlyOnceTheNextHasLandedWhole();
    testAPointOnTheSsdHoldsItsWindowAsPartsOrUnits();
    testACompactionLeavesThePagesAWindowPartsReadTouches();
    testAWindowPartsReadThatWaitsFailsWithAnotherLanesReadOfItsBlock();
    testAPromotionTakesItsTailAfterItsCopyReclaims();
    testAWriteMakesNoRoomFromItsOwnCopy();
    testACopyAheadWritesItsOwnTailOnAPersistentTierAlone();
    testAFullQuotaGivesUpUnneededWindowPartsFirst();
    testALaneAtTheWallDemotesThePointsBehindIt();
    testTheWalkOfAFullPersistentCacheCostsWhatItHolds();
    testAFullWriteShareAsksOnceForUnwrittenUnits();
    testACountFindsKeptUnitsFromThePointsInUse();
    testTheCountOfADeepCacheWithNoSsdCostsWhatItHolds();
    testHostReclaimOfOverlappingWindows();
    testHostReclaimWithBusyWriters();
    testAClaimOfManyPagesCountsOnceForItsUnit();
    testATailSearchCostsItsWindow();
    testAClaimOverReplyStatesOfNoBytesCostsWhatItHolds();
    testASpentWriteBudgetGivesUpAnSsdPointsUnwrittenUnits();
    testAPageNeedTakesNoHistoryThatHoldsNoPage();
    testAPageNeedTakesTheLeafUnderHistoryThatHoldsNoPage();
    testALeafWhoseStateLeftMakingRoomForItsCopyGoesNow();
    testAReleaseCountsAgainstNoLandingTheClaimWasNotCredited();
    testALandingBesideTheKeptPagesCreditsNothing();
    testWhatLeavesAtNoLossGoesFirstWhereNothingIsWritten();
    std::cout << "engine cache tests passed\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "engine cache tests failed: " << error.what() << '\n';
    return 1;
  }
}
