#include "MemoryPasses.hpp"
#include "TestCache.hpp"
#include "TestChecks.hpp"
#include "TestKvPool.hpp"
#include "TestKvTier.hpp"
#include "TestRegistry.hpp"
#include "TestWriteBudget.hpp"
#include "engine/Cache.hpp"
#include "model/Model.hpp"
#include "model/SlotFile.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace splash;
using namespace splash::engine;
using namespace splash::test;

namespace {

constexpr std::string_view testArea = "cache";
constexpr uint32_t kPage = KvCache::pageTokens;
constexpr uint64_t kAmple = uint64_t{1} << 40;
constexpr auto kFull = static_cast<size_t>(kv::PageForm::Full);
constexpr kv::Components kBase = kv::componentBit(kv::Component::Base);
constexpr kv::Components kWindow = kv::componentBit(kv::Component::Window);
using Pages = std::vector<uint32_t>;
using Moves = std::vector<std::pair<uint32_t, uint32_t>>;

class TestState final : public CompositeState {
public:
  explicit TestState(uint64_t byteCount) : byteCount_(byteCount) {}
  [[nodiscard]] uint64_t bytes() const noexcept override { return byteCount_; }

private:
  uint64_t byteCount_;
};
// A state no tier takes.
std::shared_ptr<const CompositeState> ram(uint64_t bytes = 100) { return std::make_shared<TestState>(bytes); }

// The SSD of the states' copies.
struct TransferControl {
  bool ready = true;
  bool success = true;
  uint32_t slots = 0;
  uint32_t capacity = 2;
  // The write budget the states' file shares with the KV tier, if any.
  std::shared_ptr<const model::DiskBudget> writeBudget;
  bool staging = true;
  // The states whose RAM copy went: their buffers are back in the model's pool.
  uint32_t pooled = 0;
};

// A write the tier admits while the quota has a slot; its disk copy holds that slot until it is dropped.
std::unique_ptr<StateOffload> writeState(const std::shared_ptr<TransferControl> &control);

class TieredState final : public CompositeState {
public:
  TieredState(std::shared_ptr<TransferControl> control, bool disk = false) : control_(std::move(control)), disk_(disk) {
    if (disk_)
      ++control_->slots;
  }
  ~TieredState() override { disk_ ? --control_->slots : ++control_->pooled; }
  uint64_t bytes() const noexcept override { return 100; }
  uint64_t residentBytes() const noexcept override { return disk_ ? 0 : bytes(); }
  bool writable() const noexcept override { return !disk_; }
  bool canPersist() const noexcept override {
    return !disk_ && (!control_->writeBudget || control_->writeBudget->admits());
  }
  bool canOffload() const noexcept override { return canPersist() && control_->staging; }
  std::unique_ptr<StateOffload> offload(std::function<void()>) const override { return writeState(control_); }
  std::unique_ptr<StateOffload> persist(std::function<void()>) const override { return writeState(control_); }

private:
  std::shared_ptr<TransferControl> control_;
  bool disk_;
};

std::unique_ptr<StateOffload> writeState(const std::shared_ptr<TransferControl> &control) {
  if (control->slots >= control->capacity)
    return {};
  struct Ticket final : StateOffload {
    std::shared_ptr<TransferControl> control;
    std::shared_ptr<const CompositeState> disk;
    bool ready() const noexcept override { return control->ready; }
    bool finish() override { return control->success; }
    const std::shared_ptr<const CompositeState> &state() const noexcept override { return disk; }
  };
  auto ticket = std::make_unique<Ticket>();
  ticket->control = control;
  ticket->disk = std::make_shared<TieredState>(control, true);
  return ticket;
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

// Met once the pages fit, else the ledger's answer to the last refusal.
struct Admitted final {
  TokenAdmission admission;
  FreeOutcome ledger = FreeOutcome::Met;
  [[nodiscard]] bool granted() const noexcept { return admission.granted(); }
};

// The first `pages` pages of the chain, `own` pages of tokens from `first` on, and one token more.
std::vector<uint32_t> branchOf(std::span<const uint32_t> chain, uint32_t pages, uint32_t first, uint32_t own = 1) {
  std::vector<uint32_t> tokens(chain.begin(), chain.begin() + pages * kPage);
  const std::vector<uint32_t> rest = promptOf(first, own);
  tokens.insert(tokens.end(), rest.begin(), rest.end());
  return tokens;
}

// What a ledger frees for one claim.
FreeResult claimFrom(MemoryLedger &ledger, const ClaimSpec &spec, const Need &need) {
  const ClaimId claim = ledger.open(spec);
  const FreeResult freed = ledger.free(claim, need, 0, MemoryPressure::Normal);
  ledger.close(claim);
  return freed;
}

std::string gaveText(const FreeResult &result) {
  return std::to_string(static_cast<int>(result.outcome)) + "/" + std::to_string(result.nowBytes) + "/" +
         std::to_string(result.laterBytes) + "/" + std::to_string(result.pages) + "/" +
         std::to_string(result.stateBuffers) + "/" + std::to_string(result.nettedBytes) + "/" +
         std::to_string(result.nettedCredited);
}

struct RigOptions final {
  uint32_t pages = 16, extentPages = 1, runway = 0;
  uint32_t budgetPages = std::numeric_limits<uint32_t>::max();
  // The SSD holds `slots` copies of KV, or what the quota it shares with the cache does.
  bool ssd = false, persistent = false;
  uint32_t slots = 4, transfers = 2;
  uint64_t quota = 0;
  std::shared_ptr<model::DiskBudget> budget = quota ? std::make_shared<model::DiskBudget>(quota) : nullptr;
  std::optional<CacheSpillPolicy> spill{};
  std::optional<CacheWindowPolicy> window{};
  // The copies of states it holds.
  uint32_t states = 2;
};

// A cache over a pool of its own, 100 bytes a Full page and 10 an Index page. Its KV's transfers land when the test
// says, its states' at once unless control says otherwise.
struct Rig {
  test::TestKvStorage storage;
  KvPool pool;
  test::TestKvTier tier;
  std::shared_ptr<model::DiskBudget> budget;
  engine::Cache cache;
  std::shared_ptr<TransferControl> control = std::make_shared<TransferControl>();
  uint32_t windowUnitPages;

  explicit Rig(const RigOptions &options)
      : storage(options.pages, 100, options.extentPages, options.spill ? 10 : 0),
        pool((storage.budgetPages = options.budgetPages, storage), options.runway),
        tier(options.persistent, options.window ? 100 * options.window->unitPages : 0), budget(options.budget),
        cache(pool, options.ssd ? &tier : nullptr, budget, options.spill, options.window),
        windowUnitPages(options.window ? options.window->unitPages : 0) {
    tier.capacity = options.slots;
    tier.transferLimit = options.transfers;
    tier.budget = budget;
    control->capacity = options.states;
  }

  // What the tier has in flight lands, and the cache hears of it.
  bool land(bool success = true) {
    tier.complete(success);
    return cache.pollTransfers();
  }
  void landAll() {
    while (tier.inFlight())
      land();
  }
  void poll() { static_cast<void>(cache.pollTransfers()); }

  [[nodiscard]] std::shared_ptr<const CompositeState> tiered() const { return std::make_shared<TieredState>(control); }
  // Writes a state from its lane straight to the SSD.
  bool publishToDisk(uint64_t block, bool checkpoint = false, std::optional<uint64_t> lane = {}) {
    return cache.publishStateToDisk(
        block, [&](std::function<void()>) { return writeState(control); }, checkpoint, lane);
  }
  // An ordinary state, one the SSD can hold, or a checkpoint; `lane` holds its tail's window units.
  void publish(uint64_t block, std::shared_ptr<const CompositeState> state = ram(), std::optional<uint64_t> lane = {}) {
    cache.publishCompositeState(block, std::move(state), false, lane);
  }
  void publishTiered(uint64_t block, std::optional<uint64_t> lane = {}) { publish(block, tiered(), lane); }
  void checkpoint(uint64_t block, std::shared_ptr<const CompositeState> state = ram()) {
    cache.publishCompositeState(block, std::move(state), true);
  }

  [[nodiscard]] StateCacheSnapshot states() const { return cache.snapshot().stateCache; }
  [[nodiscard]] uint64_t cachedPages() const { return cache.snapshot().pool.pagesPrefix; }
  [[nodiscard]] uint64_t activePages() const { return cache.snapshot().pool.pagesActive; }
  [[nodiscard]] KvWindowSnapshot window() const { return *cache.snapshot().window; }
  [[nodiscard]] KvSpillSnapshot spills() const { return cache.spillSnapshot(); }
  [[nodiscard]] uint64_t diskBlocks() const { return cache.snapshot().kvTier.diskBlocks; }

  [[nodiscard]] bool resident(uint64_t block) const { return cache.stateResident(block); }

  // Steps of in-service work, and a claim through a ledger with the cache its only source.
  FreeResult evictStep(ReclaimClass reach = ReclaimClass::InUse) { return test::evictStep(cache, reach); }
  FreeResult releaseStep(ReclaimClass reach = ReclaimClass::InUse) { return test::releaseStep(cache, reach); }
  FreeResult stateStep(ReclaimClass reach = ReclaimClass::Ordinary) { return test::stateStep(cache, reach); }
  FreeResult takeStep(const ClaimSpec &spec, const Need &need) { return test::takeStep(cache, spec, need); }
  FreeResult takeFirst(const ClaimSpec &spec, const Need &need) { return test::takeFirst(cache, spec, need); }
  FreeResult freeFromCache(const ClaimSpec &spec, const Need &need) { return test::freeFromCache(cache, spec, need); }

  // A claim for one state's buffers that may take every class; returns the bytes of state RAM it let go of.
  uint64_t reclaimStateBytes() {
    const uint64_t before = states().bytes;
    require(stateStep(ReclaimClass::InUse).gave(), "the claim took no state");
    return before - states().bytes;
  }
  // The oldest state leaves RAM for its copy, landed at once.
  void stateToDisk() {
    require(stateStep(ReclaimClass::InUse).gave() && cache.pollTransfers(), "a state was not written to the SSD");
  }
  // The oldest leaves go to the SSD, each copy landing before the next starts.
  void demoteLeaves(uint32_t leaves = 1) {
    for (uint32_t leaf = 0; leaf < leaves; ++leaf)
      require(evictStep().gave() && land(), "a leaf was not written to the SSD");
  }
  // The units of the tails whose states are on the SSD go there.
  void tailsToDisk() {
    for (int step = 0; step < 8 && cache.snapshot().window->windowUnits; ++step) {
      static_cast<void>(takeStep(test::kInServiceGrowth, {.pages = 2 * windowUnitPages}));
      land();
    }
  }
  // Write-behind copies the point; whether all of it landed.
  bool copyAhead(uint64_t point) {
    PersistStatus status = PersistStatus::Started;
    for (int step = 0; step < 64 && (status = cache.persist(point)) == PersistStatus::Started; ++step)
      land();
    return status == PersistStatus::Durable;
  }

  // A queued request waits for the prompt's chain.
  void queue(std::span<const uint32_t> prompt) { cache.setWantedChains({cache.probe(prompt, {}).restoredChain()}); }

  // The ledger's answer for the pages an admission lacks beyond the free ones.
  FreeResult askLedger(const TokenAdmission &refused) {
    const uint32_t lacking = refused.additionalPages - std::min(refused.additionalPages, refused.availablePages);
    return freeFromCache(test::kInServiceGrowth, {.pages = lacking, .form = refused.form});
  }
  Admitted admitLikeEngine(const std::function<TokenAdmission()> &attempt) {
    Admitted admitted{attempt()};
    while (!admitted.granted()) {
      admitted.ledger = askLedger(admitted.admission).outcome;
      if (admitted.ledger != FreeOutcome::Met)
        break;
      admitted.admission = attempt();
    }
    return admitted;
  }
  Admitted admitTokens(uint64_t id, uint64_t tokens) {
    return admitLikeEngine([&] { return cache.ensureTokens(id, tokens); });
  }
  Admitted admitRestore(uint64_t id, const CacheLookup &lookup) {
    return admitLikeEngine([&] { return cache.restoreRequest(id, lookup); });
  }

  void grow(uint64_t id, uint64_t tokens) {
    require(admitTokens(id, tokens).granted(), "request " + std::to_string(id) + " was refused its pages");
  }
  void begin(uint64_t id, uint64_t tokens) {
    cache.beginRequest(id);
    grow(id, tokens);
  }
  void restore(uint64_t id, const CacheLookup &lookup) {
    cache.beginRequest(id);
    require(lookup.state && admitRestore(id, lookup).granted(), "request " + std::to_string(id) + " was not restored");
  }
  // The request begins at the state `pages` pages into its prompt, or with none.
  void resume(uint64_t id, std::span<const uint32_t> prompt, uint32_t pages) {
    const CacheLookup lookup = cache.lookup(prompt, {});
    require(lookup.resumeBoundary() == pages * kPage, "request " + std::to_string(id) + " resumed at token " +
                                                          std::to_string(lookup.resumeBoundary()) + ", not at page " +
                                                          std::to_string(pages));
    if (pages)
      restore(id, lookup);
    else
      cache.beginRequest(id);
  }
  // The request's command commits its prompt up to `pages` pages, and holds a token more.
  void run(uint64_t id, std::span<const uint32_t> prompt, uint32_t pages) {
    grow(id, pages * kPage + 1);
    cache.publishCommittedBlocks(id, prompt, pages * kPage, {});
  }
  void start(uint64_t id, std::span<const uint32_t> prompt, uint32_t pages) {
    cache.beginRequest(id);
    run(id, prompt, pages);
  }
  // A command reads the request's tables: its window lets go of the units it passed.
  void cut(uint64_t id) { static_cast<void>(cache.cutPageTable(id)); }
  // The request's block that ends `pages` pages in.
  [[nodiscard]] uint64_t blockAt(uint64_t id, uint32_t pages) { return cache.blockAt(id, pages * kPage); }
  [[nodiscard]] std::vector<uint32_t> pages(uint64_t id) const {
    const std::span<const uint32_t> held = cache.pageTable(id).pages;
    return {held.begin(), held.end()};
  }
  [[nodiscard]] KvRestoreStatus restoring(uint64_t id) const { return cache.kvRestoreStatus(id); }
  // The pages compaction copied, each from and to.
  [[nodiscard]] std::vector<std::pair<uint32_t, uint32_t>> moves() const {
    std::vector<std::pair<uint32_t, uint32_t>> result;
    for (const kv::PageCopy &copy : storage.copies)
      result.emplace_back(copy.from, copy.to);
    return result;
  }
  // Whether the prompt resumes at its first `pages` pages.
  [[nodiscard]] bool resumesAt(std::span<const uint32_t> prompt, uint32_t pages) {
    return cache.lookup(prompt.first(pages * kPage + 1), {}).resumeBoundary() == pages * kPage;
  }

  // Caches `pages` pages from token 1000 * id on, the request unfinished if `running`; its prompt and its blocks.
  std::pair<std::vector<uint32_t>, std::vector<uint64_t>> chain(uint64_t id, uint32_t pages, bool running = false) {
    std::vector<uint32_t> prompt = promptOf(1000 * static_cast<uint32_t>(id), pages);
    begin(id, pages * kPage);
    cache.publishCommittedBlocks(id, prompt, pages * kPage, {});
    std::vector<uint64_t> blocks;
    for (uint32_t page = 1; page <= pages; ++page)
      blocks.push_back(blockAt(id, page));
    if (!running)
      cache.endRequest(id);
    return {std::move(prompt), std::move(blocks)};
  }
  // The same in a request of a token more, a given state on the last block, which it returns.
  uint64_t conversation(uint64_t id, uint32_t pages, std::shared_ptr<const CompositeState> state = nullptr) {
    cache.beginRequest(id);
    run(id, promptOf(1000 * static_cast<uint32_t>(id), pages), pages);
    const uint64_t last = blockAt(id, pages);
    if (state)
      publish(last, std::move(state));
    cache.endRequest(id);
    return last;
  }
  // The same, its state on the SSD.
  uint64_t shelve(uint64_t id, uint32_t pages) {
    const uint64_t last = conversation(id, pages, tiered());
    stateToDisk();
    return last;
  }
  void trim() { static_cast<void>(cache.releaseEmptyExtents(false)); }
  // Caches the prompt's whole pages in a request of its own, a state on the last block, which it returns.
  uint64_t cachePrompt(uint64_t id, const std::vector<uint32_t> &prompt, PromptIdentity identity = {},
                       std::shared_ptr<const CompositeState> state = ram()) {
    const auto pages = static_cast<uint32_t>(prompt.size() / kPage);
    begin(id, pages * kPage);
    const uint64_t last = test::publishBlocks(cache, id, prompt, pages * kPage, identity);
    cache.endRequest(id);
    publish(last, std::move(state));
    return last;
  }
  // The model's pool gives back the buffers of the states whose RAM copy went (MemoryLedger::setBufferBytes).
  void tellBuffers(MemoryLedger &ledger) const {
    ledger.setBufferBytes(
        [control = control](uint32_t states, bool, bool) { return uint64_t{control->pooled + states} * 100; });
  }
};

// Four blocks of one prompt on four pages, the whole budget. With `running`, the request that cached them stays
// unfinished, so none of its KV is a victim, as for a request publishing its states.
struct CacheFixture : Rig {
  std::vector<uint32_t> prompt = promptOf(1000, 4);
  std::vector<uint64_t> blocks;

  explicit CacheFixture(RigOptions options = {}, bool running = false)
      : Rig((options.pages = 5, options.runway = options.budgetPages = 4, options)) {
    begin(1, 4 * kPage);
    cache.publishCommittedBlocks(1, prompt, 4 * kPage, {});
    for (uint32_t page = 1; page <= 4; ++page)
      blocks.push_back(blockAt(1, page));
    if (!running)
      cache.endRequest(1);
  }
  // States at the prompt's blocks, by index.
  void publish(uint32_t block, std::shared_ptr<const CompositeState> state = ram()) {
    Rig::publish(blocks.at(block), std::move(state));
  }
  void publishTiered(uint32_t block) { publish(block, tiered()); }
  void checkpoint(uint32_t block, std::shared_ptr<const CompositeState> state = ram()) {
    Rig::checkpoint(blocks.at(block), std::move(state));
  }
  // One a request then used.
  void publishUsed(uint32_t block) {
    publishTiered(block);
    recordUse((block + 1) * kPage + 1);
  }
  void recordUse(uint32_t tokens) { cache.recordLookup(lookup(tokens)); }
  CacheLookup lookup(uint32_t tokens) { return cache.lookup(std::span<const uint32_t>(prompt).first(tokens), {}); }
  [[nodiscard]] bool resident(uint32_t block) const { return cache.stateResident(blocks.at(block)); }
};

// Four one-page prefixes on four pages, the whole budget. With `continued`, each prompt runs one token past its page.
struct Prefixes : Rig {
  std::array<std::vector<uint32_t>, 4> prompts;
  std::array<uint64_t, 4> blocks{};

  explicit Prefixes(RigOptions options = {}, bool continued = true)
      : Rig((options.pages = 5, options.runway = options.budgetPages = 4, options)) {
    for (uint32_t i = 0; i < prompts.size(); ++i) {
      prompts[i].assign(kPage, 1000 + i);
      begin(i + 1, kPage);
      blocks[i] = test::publishBlocks(cache, i + 1, prompts[i], kPage);
      cache.endRequest(i + 1);
      if (continued)
        prompts[i].push_back(9999);
    }
  }
  CacheLookup lookup(uint32_t index) { return cache.lookup(prompts[index], {}); }
};

TEST(SchedulingProbeDoesNotChangeCachePolicy) {
  CacheFixture f;
  const auto cachedTokens = [&](std::span<const uint32_t> prompt) { return f.cache.probe(prompt, {}).cachedTokens(); };
  require(cachedTokens(f.prompt) == 0, "KV without recurrent state was counted as reusable work");
  f.publish(0);
  f.publish(3);
  const auto prefix = std::span<const uint32_t>(f.prompt).first(33);
  require(cachedTokens(prefix) == 32 && cachedTokens(f.prompt) == 128 && f.states().pinned == 0 &&
              f.cache.snapshot().lookup.kvHitTokens == 0,
          "scheduling probe pinned a lease or counted a cache hit");
  require(f.stateStep().gave() && cachedTokens(prefix) == 0 && cachedTokens(f.prompt) == 128,
          "scheduling probe refreshed the oldest state's eviction order");
}

TEST(ValidAdmissionProbePreservesLookupAndAccounting) {
  CacheFixture f;
  f.publish(0);
  f.publish(2);
  const CacheProbe probe = f.cache.probe(f.prompt, {});
  const auto before = f.cache.snapshot();
  require(probe.cachedTokens() == 96 && before.stateCache.pinned == 0 && before.lookup.kvHitTokens == 0,
          "admission probe changed cache ownership or accounting");
  auto lookup = f.cache.lookup(f.prompt, {}, &probe);
  require(lookup.kvBoundary == 128 && lookup.resumeBoundary() == 96 && lookup.junctionBoundary == 0,
          "valid admission probe lost the deepest state or KV tail");
  f.cache.recordLookup(lookup);
  const auto after = f.cache.snapshot();
  require(after.lookup.kvHitTokens == 128 && after.lookup.lazyJunctions == 0 && after.stateCache.pinned == 1,
          "admission probe changed lookup accounting or lease ownership");
}

// A kept probe hashes nothing while the KV graph is unchanged, else only from the first block that differs.
TEST(ProbeRefreshFollowsTheGraph) {
  {
    CacheFixture f;
    const auto hashed = [&] { return f.cache.snapshot().lookup.probeHashedBlocks; };
    f.publish(1);
    CacheProbe probe = f.cache.probe(f.prompt, {});
    require(probe.cachedTokens() == 64 && hashed() == 4, "the probe missed its state");
    f.publish(3);
    f.cache.refresh(probe, f.prompt, {});
    require(probe.cachedTokens() == 128 && hashed() == 4, "a refresh missed a new state or hashed an unchanged graph");
  }
  {
    CacheFixture f;
    const auto hashed = [&] { return f.cache.snapshot().lookup.probeHashedBlocks; };
    f.publish(2);
    CacheProbe probe = f.cache.probe(f.prompt, {});
    require(probe.cachedTokens() == 96 && f.evictStep().gave() && f.cachedPages() == 3,
            "KV eviction fixture did not evict the cached tail");
    f.cache.refresh(probe, f.prompt, {});
    auto probed = f.cache.lookup(f.prompt, {}, &probe);
    auto fresh = f.cache.lookup(f.prompt, {});
    require(probe.cachedTokens() == 96 && hashed() == 5 && probed.kvBoundary == 96 &&
                probed.kvBoundary == fresh.kvBoundary && probed.resumeBoundary() == fresh.resumeBoundary(),
            "a refresh kept an evicted block or re-hashed the blocks that stayed");
    fresh = {};
    // The tail comes back, written by a request that continues the chain.
    f.cache.beginRequest(2);
    require(f.admitRestore(2, probed).granted() && f.admitTokens(2, 128).granted(), "the tail's page was not acquired");
    probed = {};
    f.cache.publishCommittedBlocks(2, f.prompt, 128, {});
    f.cache.endRequest(2);
    f.cache.refresh(probe, f.prompt, {});
    require(hashed() == 6 && f.cache.lookup(f.prompt, {}, &probe).kvBoundary == 128,
            "a refresh hashed more than the page that came back");
  }
  {
    // The chain's middle block fails its restore while the one below it comes back: the chain ends above it.
    CacheFixture f({.ssd = true});
    f.publishTiered(3);
    f.stateToDisk();
    f.demoteLeaves(2);
    CacheProbe probe = f.cache.probe(f.prompt, {});
    require(probe.cachedTokens() == 128, "the probe missed the state on disk");
    f.tier.transferLimit = 1;
    auto lookup = f.cache.lookup(f.prompt, {});
    f.cache.beginRequest(2);
    require(f.admitRestore(2, lookup).granted() && f.tier.restores == 1, "restore was denied");
    f.land(false);
    require(f.land() && f.tier.restores == 2 && f.restoring(2) == KvRestoreStatus::Failed,
            "the failed read was not reported");
    require(probe.restoredChain().size() == 2, "a live tip hid its poisoned ancestor from the waiting start");
    const uint64_t before = f.cache.snapshot().lookup.probeHashedBlocks;
    f.cache.refresh(probe, f.prompt, {});
    require(probe.cachedTokens() == 0 && f.cache.snapshot().lookup.probeHashedBlocks == before + 1 &&
                f.cache.lookup(f.prompt, {}, &probe).kvBoundary == 64,
            "a refresh matched through a poisoned block");
    lookup = {};
    f.cache.endRequest(2);
  }
}

// A stale probe binds nothing: a lookup through it finds what stands now.
TEST(ProbeRechecksStateChanges) {
  CacheFixture f;
  f.publish(3);
  f.publish(2);
  f.publish(0);
  const CacheProbe probe = f.cache.probe(f.prompt, {});
  // The state at the first block is history behind the one at the third and goes first.
  require(probe.cachedTokens() == 128 && f.stateStep().gave() &&
              f.cache.lookup(f.prompt, {}, &probe).resumeBoundary() == 128,
          "state eviction fixture did not remove the superseded state first");
  require(f.stateStep().gave() && f.stateStep().gave(), "state eviction fixture did not remove the other states");
  const auto lookup = f.cache.lookup(f.prompt, {}, &probe);
  require(lookup.kvBoundary == 128 && lookup.resumeBoundary() == 0, "admission probe reused an evicted state");
}

TEST(ProbeFallsBackWhenKvChanges) {
  CacheFixture f;
  f.publish(0);
  const CacheProbe probe = f.cache.probe(f.prompt, {});
  require(f.evictStep().gave(), "KV eviction fixture did not evict the cached tail");
  const auto lookup = f.cache.lookup(f.prompt, {}, &probe);
  require(lookup.kvBoundary == 96 && lookup.resumeBoundary() == 32, "admission probe reused an evicted KV block");

  Rig r({.pages = 1});
  const std::vector<uint32_t> prompt(33, 77);
  const CacheProbe cold = r.cache.probe(prompt, {});
  r.cachePrompt(1, prompt);
  const auto newlyCached = r.cache.lookup(prompt, {}, &cold);
  require(!cold.cachedTokens() && newlyCached.kvBoundary == 32 && newlyCached.resumeBoundary() == 32,
          "cold probe hid a prefix published after preview");
}

TEST(ProbeBindsImageIdentity) {
  Rig r({.pages = 1});
  const std::vector<uint32_t> prompt(33, 77);
  const ImageSpan image{0, 32, 1, 1, 101, 202};
  const PromptIdentity identity{std::span(&image, 1), {}};
  r.cachePrompt(1, prompt, identity);
  const CacheProbe probe = r.cache.probe(prompt, identity);
  require(r.cache.lookup(prompt, identity, &probe).resumeBoundary() == 32,
          "matching image probe lost its cached prefix");
}

// A cache salt keys the first block: salted and unsalted prompts never match each other.
TEST(CacheSaltSeparatesPrompts) {
  const CacheSalt red{0x1111, 0x2222}, blue{0x3333, 0x4444};
  require(blockIdentity(0, 32, {}, {}) == BlockIdentity{} && blockIdentity(0, 32, {}, red) != BlockIdentity{} &&
              blockIdentity(0, 32, {}, red) != blockIdentity(0, 32, {}, blue) &&
              blockIdentity(32, 32, {}, red) == BlockIdentity{},
          "a salt did not key the first block alone");
  Rig r({.pages = 8});
  const std::vector<uint32_t> prompt(65, 77);
  const auto cached = [&](CacheSalt salt) { return r.cache.lookup(prompt, {{}, salt}).resumeBoundary(); };
  // Probes taken before the prompt is cached match it, once refreshed, only under its salt.
  CacheProbe probe = r.cache.probe(prompt, {{}, red}), other = r.cache.probe(prompt, {{}, blue});
  r.cachePrompt(1, prompt, {{}, red});
  require(cached(red) == 64 && cached(blue) == 0 && cached({}) == 0,
          "a prompt cached under a salt matched another salt or none");
  r.cache.refresh(probe, prompt, {{}, red});
  r.cache.refresh(other, prompt, {{}, blue});
  require(probe.cachedTokens() == 64 && other.cachedTokens() == 0 &&
              r.cache.lookup(prompt, {{}, red}, &probe).resumeBoundary() == 64,
          "a refreshed probe matched across salts or lost its own");
  r.cachePrompt(3, prompt, {{}, blue});
  r.cachePrompt(2, prompt);
  require(cached({}) == 64 && cached(red) == 64 && cached(blue) == 64,
          "an unsalted prompt did not part from the salted ones");
}

TEST(ProbeCannotCrossCaches) {
  Rig first({.pages = 1}), second({.pages = 1});
  const std::vector<uint32_t> prompt(33, 11);
  first.cachePrompt(1, prompt);
  second.cachePrompt(1, std::vector<uint32_t>(33, 22));
  CacheProbe probe = first.cache.probe(prompt, {});
  const auto lookup = second.cache.lookup(prompt, {}, &probe);
  require(lookup.kvBoundary == 0 && lookup.resumeBoundary() == 0,
          "a probe from another cache reused a colliding block id");
  rejects([&] { second.cache.refresh(probe, prompt, {}); }, "a scheduling probe belongs to another cache",
          "a probe from another cache was refreshed");
}

// A cut page table says from which page on it changed since the last cut; an unchanged list keeps its revision.
TEST(PageTableReportsWhatChanged) {
  Rig r({.pages = 8, .runway = 8});
  constexpr uint32_t page = kPage;
  std::vector<uint32_t> prompt;
  for (uint32_t token = 0; token <= 2 * page; ++token)
    prompt.push_back(1000 + token);
  const auto cut = [&](uint64_t request) { return r.cache.cutPageTable(request); };

  r.cache.beginRequest(1);
  require(r.admitTokens(1, page).granted() && r.cache.pageTable(1).revision == 1 && cut(1).revision == 1 &&
              r.cache.pageTable(1).firstChanged == 0,
          "a request's first page did not start its revision");
  require(r.admitTokens(1, 2 * page).granted() && cut(1).revision == 2 && r.cache.pageTable(1).firstChanged == 1 &&
              r.cache.pageTable(1).pages.size() == 2,
          "an append did not report the length it grew from");
  r.grow(1, page + 1);
  require(r.cache.publishCommittedBlocks(1, prompt, 2 * page, {}) == 0 && cut(1).revision == 2,
          "tokens on held pages or a request's own blocks moved its revision");
  r.publish(r.cache.blockAt(1, 2 * page));

  // A second request's own copies of the blocks are swapped for the cached pages as it publishes, and counted.
  r.cache.beginRequest(2);
  require(r.admitTokens(2, 2 * page).granted() && cut(2).revision == 1, "a second request's pages were denied");
  require(r.cache.publishCommittedBlocks(2, prompt, page, {}) == page && cut(2).revision == 2 &&
              r.cache.pageTable(2).firstChanged == 0 && r.cache.pageTable(2).pages[0] == r.cache.pageTable(1).pages[0],
          "the first swapped block did not report its index or tokens");
  require(r.cache.publishCommittedBlocks(2, prompt, 2 * page, {}) == page && cut(2).revision == 3 &&
              r.cache.pageTable(2).firstChanged == 1 &&
              r.cache.pageTable(2).pages[1] == r.cache.pageTable(1).pages[1] && cut(1).revision == 2,
          "a swapped block did not report its index or tokens, or moved the writer's revision");
  r.cache.endRequest(2);
  r.cache.endRequest(1);

  r.cache.beginRequest(3);
  require(r.admitRestore(3, r.cache.lookup(prompt, {})).granted() && cut(3).revision == 1 &&
              r.cache.pageTable(3).firstChanged == 0 && r.cache.pageTable(3).pages.size() == 2,
          "a restore did not report its whole list");
  require(r.admitTokens(3, prompt.size()).granted() && cut(3).revision == 2 && r.cache.pageTable(3).firstChanged == 2,
          "an append after a restore did not report the restored length");
  r.cache.endRequest(3);

  // Two changes before a cut make one revision, from the first page either changed.
  r.cache.beginRequest(4);
  require(r.admitTokens(4, page).granted() && cut(4).revision == 1, "a fourth request's page was denied");
  require(r.admitTokens(4, 2 * page + 1).granted() && r.cache.publishCommittedBlocks(4, prompt, page, {}) == page &&
              r.cache.pageTable(4).revision == 2 && r.cache.pageTable(4).firstChanged == 0,
          "two changes did not show as the next revision from the first change");
  const PageTableView coalesced = cut(4);
  require(coalesced.revision == 2 && coalesced.firstChanged == 0 && coalesced.pages.size() == 3 &&
              cut(4).revision == 2 && cut(4).firstChanged == 0,
          "two changes before a cut made more than one revision, or a cut without changes made one");
}

// A new page with rows the work does not write comes cleared; pages the work writes in full are not cleared.
TEST(NewPagesTheWorkDoesNotFillComeCleared) {
  test::TestKvStorage storage{16, 4096, 4};
  KvPool pool(storage, 0);
  engine::Cache cache(pool, nullptr, nullptr);
  std::fill(storage.content.begin(), storage.content.end(), 7);
  cache.beginRequest(1);
  require(cache.ensureTokens(1, 64).granted() && storage.cleared.empty(), "a target at a page boundary cleared a page");
  require(cache.ensureTokens(1, 70).granted(), "the tail page was not admitted");
  const PageTableState table = cache.pageTable(1);
  require(table.pages.size() == 3 && storage.cleared == std::vector<uint32_t>{table.pages[2]} &&
              storage.content[table.pages[2]] == 0 && storage.content[table.pages[0]] == 7 &&
              storage.content[table.pages[1]] == 7,
          "the new tail page was not cleared, or a page written in full was");
  require(cache.ensureTokens(1, 90).granted() && storage.cleared.size() == 1,
          "a target inside the tail page cleared it again");
  // A resumed lane takes back pages past where its replay ends.
  cache.beginRequest(2);
  require(cache.ensureTokens(2, 160, 70).granted(), "the resumed pages were not admitted");
  const PageTableState resumed = cache.pageTable(2);
  require(resumed.pages.size() == 5 &&
              storage.cleared ==
                  std::vector<uint32_t>{table.pages[2], resumed.pages[2], resumed.pages[3], resumed.pages[4]} &&
              storage.content[resumed.pages[1]] == 7,
          "a page the replay does not write in full was not cleared, or one it does was");
  cache.endRequest(2);
  cache.endRequest(1);
}

// A new tail block needs every page cleared, even where the replay stops short of the reservation's end.
TEST(WindowedTailPagesComeCleared) {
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
      for (const auto &window : table.windows)
        check(window);
      cache.endRequest(id);
    }
    // A reservation for two blocks can run as several short commands: each newly short block is cleared once.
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

// An attention tile is smaller than a page and would read stale rows past the first chunk.
TEST(PrefillSplitClearsOnlyTheNewPartialBlock) {
  for (const uint32_t unit : {0u, 1u, 10u}) {
    test::TestKvStorage storage{64, 4096, 4};
    KvPool pool(storage, 0);
    std::optional<CacheWindowPolicy> window;
    if (unit)
      window = CacheWindowPolicy{64, unit};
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
      for (const auto &pages : table.windows)
        check(pages);
      part.logicalPosition = split;
      part.tokenCount = 8;
      part.clearSplitTail(storage, 96); // continues a block already written
      part.logicalPosition = 0;
      part.tokenCount = 64;
      part.clearSplitTail(storage, 96); // ends on a page boundary
      part.tokenCount = split;
      part.clearSplitTail(storage, 48); // the command's own partial block
      require(storage.cleared.size() == 1 + unit, "a split prefill cleared a block again");
    }
    cache.endRequest(1);
  }
}

TEST(CacheLookupAndOneTokenReplay) {
  CacheFixture f;
  f.publish(0);
  f.publish(2);

  auto full = f.cache.lookup(f.prompt, {});
  require(full.kvBoundary == 128 && full.resumeBoundary() == 96 && full.junctionBoundary == 0 && full.state &&
              full.state->kvBlock() == f.blocks[2],
          "a lookup did not pair the cached KV prefix with the latest state within it");

  full.state.reset();
  auto exactEdge = f.lookup(128);
  require(exactEdge.kvBoundary == 96 && exactEdge.resumeBoundary() == 96 && !exactEdge.junctionBoundary,
          "exact block-edge prompt did not replay one input token");

  auto shortPrompt = f.lookup(32);
  require(shortPrompt.kvBoundary == 0 && shortPrompt.resumeBoundary() == 0,
          "single-block prompt illegally became an exact hit");
}

// A prompt that branches off a cached chain asks for a junction at the branch point, not where the chain ends or inside
// a stateless tail, and the next lookup resumes from it.
TEST(LazyJunctionOnlyAtABranchPoint) {
  CacheFixture f;
  f.publish(0);
  std::vector<uint32_t> branch(f.prompt.begin(), f.prompt.begin() + 64);
  branch.resize(97, 7);
  const auto junction = [&](std::span<const uint32_t> prompt) {
    auto lookup = f.cache.lookup(prompt, {});
    require(lookup.resumeBoundary() == 32, "the lookup did not resume from the state");
    f.cache.recordLookup(lookup);
    return lookup.junctionBoundary;
  };
  const auto lazyJunctions = [&] { return f.cache.snapshot().lookup.lazyJunctions; };
  require(junction(f.prompt) == 0 && lazyJunctions() == 0, "a chain end requested a lazy junction");
  require(junction(branch) == 0 && lazyJunctions() == 0, "a dead tail past the state requested a lazy junction");
  f.publish(3);
  require(junction(branch) == 64 && lazyJunctions() == 1,
          "a branch point with a state below did not request a lazy junction");
  f.publish(1);
  const auto second = f.cache.lookup(branch, {});
  require(second.resumeBoundary() == 64 && !second.junctionBoundary,
          "second request did not resume from the lazy junction");
}

TEST(ByteLruAndPins) {
  CacheFixture f;
  f.publish(0, ram(150));
  f.publish(1, ram(150));
  auto pinned = f.lookup(33);
  require(pinned.state.has_value(), "state pin failed");
  f.publish(2, ram(150));
  // Keep the only KV leaf state-backed so this assertion isolates state LRU; a state-free KV leaf would go first.
  f.publish(3, ram(150));
  require(f.reclaimStateBytes() == 150, "state LRU did not evict one unpinned entry");
  auto missingMiddle = f.lookup(65);
  auto newest = f.lookup(97);
  require(missingMiddle.resumeBoundary() == 32 && newest.resumeBoundary() == 96 && f.states().pinned == 2,
          "state LRU evicted a pinned state or lost pin accounting");
  missingMiddle.state.reset();
  pinned.state.reset();
  newest.state.reset();
  require(f.reclaimStateBytes() == 150, "released state pins did not restore LRU eligibility");
}

// A newer disposable checkpoint must not displace a warmed ordinary state during speculative reclaim.
TEST(CheckpointDoesNotOutrankTheResumePoint) {
  CacheFixture f;
  f.publish(0, ram(100));
  auto warm = f.lookup(33);
  require(warm.resumeBoundary() == 32, "the warm prefix did not resume");
  warm.state.reset();
  f.checkpoint(2);
  // Growth, which keeps the resume point.
  const FreeResult step = f.freeFromCache({.cls = ClaimClass::Growth, .timing = NeedTiming::Immediate}, {.bytes = 1});
  const auto kept = f.states();
  require(step.gave() && kept.entries == 1 && kept.checkpointEntries == 0,
          "a disposable checkpoint outranked the resume point");
  require(f.lookup(33).resumeBoundary() == 32, "the warm conversation lost its resumable prefix");
}

TEST(KvEvictionInvalidatesStateFirst) {
  CacheFixture f;
  f.publish(3);
  require(f.reclaimStateBytes() == 100, "state was not reclaimed before its KV block");
  require(f.releaseStep().nowBytes == 100 && f.cache.lookup(f.prompt, {}).kvBoundary == 96,
          "KV leaf eviction did not remove the dependent prefix");

  CacheFixture pinned;
  pinned.publish(2);
  const auto lease = pinned.lookup(97);
  while (pinned.releaseStep().gave()) {
  }
  require(lease.state && pinned.cachedPages() == 3 && pinned.states().entries == 1,
          "pinned composite state did not protect its KV dependency");
}

TEST(StatePublicationValidation) {
  CacheFixture f;
  f.publish(0);
  rejects([&] { f.publish(0); }, "duplicate composite state key", "a state was published twice at one block");
  rejects([&] { f.Rig::publish(999); }, "composite state KV block is unknown",
          "a state was published without its KV block");
  require(f.states().entries == 1, "invalid state publication changed the cache");
}

TEST(DuplicateProbePromotesStateWithoutLookupAccounting) {
  CacheFixture f;
  f.publish(0, ram(100));
  f.publish(1, ram(200));
  f.publish(3, ram(300));
  const auto before = f.cache.snapshot();
  require(f.cache.reuseCompositeState(f.blocks[0], false), "resident publication probe missed an existing state");
  require(!f.cache.reuseCompositeState(f.blocks[2], false), "publication probe found a state that was never published");
  const auto probed = f.cache.snapshot();
  require(probed.lookup.kvHitTokens == before.lookup.kvHitTokens &&
              probed.lookup.stateDiskHits == before.lookup.stateDiskHits,
          "publication probe polluted restore hit/miss accounting");
  // A request went on from the state at the second block: the first two are history, the older by use first.
  f.publish(2, ram(250));
  require(f.reclaimStateBytes() == 200, "publication probe did not promote the existing state in LRU");
}

TEST(UnifiedRecencyAndReleasedByteAccounting) {
  {
    CacheFixture f;
    f.publish(0, ram(150));
    const FreeResult reclaimed = f.releaseStep();
    require(reclaimed.gave() && reclaimed.nowBytes == 100 && f.cachedPages() == 3 && f.states().entries == 1,
            "global cache order did not select the older state-free KV leaf");
  }

  {
    // With the only leaf state-backed the state is selected; its buffers return to the model's pool.
    CacheFixture f;
    f.publish(3, ram(150));
    const FreeResult reclaimed = f.releaseStep();
    require(reclaimed.gave() && reclaimed.stateBuffers && reclaimed.nowBytes == 0 && f.states().entries == 0 &&
                f.states().bytes == 0 && f.cachedPages() == 4,
            "the state was not evicted, or its eviction counted as released");
  }
}

// A finished request's decode tail past its state is dead KV and goes before the state.
TEST(FinishedRequestLeavesTailKvBeforeItsState) {
  Rig r({.pages = 4, .runway = 4});
  const std::vector<uint32_t> prompt = promptOf(5000, 4);
  r.begin(1, 4 * kPage);
  r.cache.publishCommittedBlocks(1, prompt, 4 * kPage, {});
  r.publish(r.blockAt(1, 2));
  r.cache.endRequest(1);
  for (uint32_t remaining : {3U, 2U}) {
    const FreeResult reclaimed = r.evictStep();
    require(reclaimed.gave() && reclaimed.nowBytes == 0 && r.cachedPages() == remaining && r.states().entries == 1,
            "finished request's state was evicted before its KV tail");
  }
  require(r.resumesAt(prompt, 2), "state did not survive the eviction of the decode tail");
  const FreeResult state = r.evictStep();
  require(state.gave() && state.stateBuffers && r.states().entries == 0 && r.cachedPages() == 2,
          "state was not evicted once its block became the oldest leaf");
  require(r.evictStep().gave() && r.cachedPages() == 1, "state block was not evictable after its state left");
}

TEST(CheckpointRetirementRespectsUseAndPublicationIdentity) {
  CacheFixture f;
  const uint64_t block = f.blocks[1];
  const auto publish = [&] {
    f.checkpoint(1);
    return f.cache.checkpointState(block);
  };
  const StateCheckpoint first = publish();
  require(f.cache.reuseCompositeState(block, true), "concurrent progress publication did not deduplicate");
  require(f.cache.retireCheckpointState(first) && f.states().entries == 0,
          "duplicate progress alone made a checkpoint permanent");

  const StateCheckpoint replacement = publish();
  require(f.cache.retireCheckpointState(first) && f.states().entries == 1 &&
              replacement.publication != first.publication,
          "stale checkpoint retirement removed a later publication");
  {
    const auto lookup = f.lookup(65);
    f.restore(2, lookup);
    f.cache.endRequest(2);
    require(!f.cache.retireCheckpointState(replacement) && f.states().entries == 1,
            "retirement removed a pinned restore checkpoint");
  }
  require(f.cache.retireCheckpointState(replacement) && f.states().entries == 0,
          "restoration made a checkpoint ineligible for rolling retirement");

  const StateCheckpoint shared = publish();
  require(f.cache.reuseCompositeState(block, false) && f.cache.retireCheckpointState(shared) &&
              f.cache.retireCheckpointState({}),
          "junction could not reuse a checkpoint");
  const auto snapshot = f.states();
  require(snapshot.entries == 1 && snapshot.checkpointEntries == 0 && snapshot.checkpointBytes == 0 &&
              snapshot.evictions == 0 && snapshot.checkpointEvictions == 0 && snapshot.checkpointRetirements == 2,
          "junction publication did not preserve its checkpoint, or corrupted checkpoint accounting");
}

TEST(RestoredCheckpointsKeepTheirEvictionPriority) {
  CacheFixture f;
  f.publish(0, ram(150));
  f.publish(3, ram(400));
  f.checkpoint(1, ram(200));
  f.checkpoint(2, ram(300));
  {
    auto lookup = f.lookup(65);
    f.restore(2, lookup);
    f.cache.endRequest(2);
  }

  require(f.stateStep().gave() && !f.cache.checkpointState(f.blocks[2]) && f.cache.checkpointState(f.blocks[1]),
          "restore did not refresh recency within checkpoint LRU");
  require(f.stateStep().gave() && !f.cache.checkpointState(f.blocks[1]) && f.lookup(33).resumeBoundary() == 32 &&
              f.states().entries == 2,
          "recently restored checkpoint displaced an ordinary state");
  const auto snapshot = f.states();
  require(snapshot.checkpointEntries == 0 && snapshot.checkpointBytes == 0 && snapshot.checkpointEvictions == 2 &&
              snapshot.checkpointRetirements == 0,
          "pressure eviction was counted as rolling retirement");
}

TEST(CheckpointReclaimPrecedesOlderKv) {
  CacheFixture f;
  f.publish(0, ram(150));
  f.checkpoint(2, ram(200));
  require(f.reclaimStateBytes() == 200 && f.cachedPages() == 4 && f.lookup(33).resumeBoundary() == 32,
          "checkpoint reclaim displaced older ordinary state or KV");
  require(f.releaseStep().nowBytes == 100 && f.cachedPages() == 3, "ordinary state and KV lost their shared LRU order");
}

TEST(CheckpointPinsAndBoundaryUpgrade) {
  CacheFixture f;
  f.publish(0, ram(100));
  f.publish(3, ram(400));
  f.checkpoint(1, ram(200));
  f.checkpoint(2, ram(300));
  const auto checkpoint = f.cache.checkpointState(f.blocks[1]);
  auto first = f.lookup(65);
  auto second = f.lookup(97);
  require(f.stateStep().gave() && f.lookup(33).resumeBoundary() == 0 && f.states().checkpointEntries == 2 &&
              f.states().checkpointBytes == 500,
          "global reclaim evicted pinned checkpoint state");

  require(f.cache.reuseCompositeState(f.blocks[1], false) && f.cache.retireCheckpointState(checkpoint),
          "pinned ordinary boundary could not upgrade its checkpoint");
  first.state.reset();
  second.state.reset();
  require(f.stateStep().gave() && f.lookup(97).resumeBoundary() == 64 && f.states().checkpointEntries == 0,
          "pinned boundary upgrade corrupted the eviction queues");
  require(f.cache.reuseCompositeState(f.blocks[1], true) && !f.cache.checkpointState(f.blocks[1]),
          "optional publication downgraded an ordinary boundary");
  // Ordinary now, it goes by use among the ordinary states: the one used first leaves first.
  require(f.stateStep().gave() && f.cache.lookup(f.prompt, {}).resumeBoundary() == 64 &&
              f.lookup(65).resumeBoundary() == 64,
          "upgraded checkpoint did not join the ordinary states in their order of use");
}

// Under a budget that KV and states share.
TEST(CheckpointPressurePreservesHotPrefix) {
  constexpr uint64_t capacity = 600;
  uint64_t used = 0;
  const auto acquire = [&](uint64_t bytes) { return used + bytes <= capacity && (used += bytes); };
  struct BudgetState final : CompositeState {
    uint64_t &used;
    explicit BudgetState(uint64_t &shared) : used(shared) { used += bytes(); }
    ~BudgetState() override { used -= bytes(); }
    uint64_t bytes() const noexcept override { return 200; }
  };
  Rig r({.pages = 4});
  r.storage.growthAllowed = [&](uint32_t) { return acquire(100); };
  r.storage.released = [&] { used -= 100; };
  const std::vector<uint32_t> hot(33, 11), cold(65, 22);
  r.cachePrompt(1, hot, {}, std::make_shared<BudgetState>(used));
  r.resume(2, hot, 1);
  r.cache.endRequest(2);

  r.begin(3, 32);
  r.checkpoint(test::publishBlocks(r.cache, 3, cold, 32), std::make_shared<BudgetState>(used));
  require(used == capacity, "checkpoint did not fill the shared allocation budget");
  require(r.cache.ensureTokens(3, 64).failure == TokenAdmissionFailure::Denied,
          "necessary KV growth was not denied by the shared budget");
  const FreeResult reclaimed = r.evictStep();
  require(reclaimed.gave() && reclaimed.stateBuffers && r.cache.ensureTokens(3, 64).granted() &&
              r.cache.lookup(hot, {}).resumeBoundary() == 32 && r.cache.lookup(cold, {}).resumeBoundary() == 0 &&
              used == 500,
          "successful checkpoint allocation later displaced the hot prefix");
}

TEST(TieredStateLifecycle) {
  CacheFixture f;
  f.control->ready = false;
  f.publishUsed(3);
  require(f.reclaimStateBytes() == 100, "demotion did not free the state's RAM at once");
  auto snapshot = f.states();
  require(snapshot.bytes == 0 && snapshot.diskBytes == 100 && snapshot.entries == 1 && snapshot.offloads == 1 &&
              f.control->slots == 1,
          "demoted entry did not become its disk copy");
  require(!f.cache.pollTransfers(), "unfinished write was consumed early");
  f.checkpoint(1);
  require(f.reclaimStateBytes() == 100, "pending write prevented disposable checkpoint reclamation");
  f.control->ready = true;
  require(f.cache.pollTransfers() && !f.cache.pollTransfers(), "completed write was not consumed exactly once");
  snapshot = f.states();
  require(snapshot.bytes == 0 && snapshot.diskBytes == 100 && snapshot.entries == 1,
          "completion changed tier occupancy");
  {
    auto lookup = f.lookup(129);
    require(lookup.resumeBoundary() == 128 && !lookup.state->state()->residentBytes(),
            "disk state did not retain matching KV identity");
    require(!f.releaseStep().gave(), "pinned restore lost its KV");
  }
  require(f.releaseStep().gave(), "disk state permanently protected KV");
  require(f.states().entries == 0 && f.control->slots == 0, "KV eviction leaked disk state");
}

// A full quota never gives up the only disk copy of a chain a queued request will restore.
TEST(DiskQuotaKeepsTheOnlyCopyAQueuedRequestRestores) {
  CacheFixture f({.states = 1});
  f.publishUsed(0);
  f.publishUsed(3);
  require(f.releaseStep().gave() && f.cache.pollTransfers() && f.control->slots == 1, "first write failed");
  f.queue(std::span<const uint32_t>(f.prompt).first(33));
  static_cast<void>(f.releaseStep());
  f.poll();
  require(f.lookup(33).resumeBoundary() == 32,
          "the quota gave up the only copy of the chain a queued request restores");
  f.cache.setWantedChains({});
}

// The conversation used longest ago gives up its state, then its K/V, for the slot.
TEST(AFullTemporaryQuotaStillDemotesByReplacingItsOldestCopy) {
  Prefixes p({.ssd = true, .quota = 200, .states = 8});
  for (const uint64_t block : p.blocks)
    p.publishTiered(block);
  for (uint32_t index = 0; index < p.blocks.size(); ++index)
    static_cast<void>(p.lookup(index));
  // Two prefixes go to disk, state then leaf; the third's state follows.
  for (int index = 0; index < 5; ++index) {
    require(p.evictStep().gave(), "the cache did not leave RAM");
    p.land();
  }
  const uint32_t demotions = p.tier.demotions, freePages = p.pool.freePageCount();
  require(p.budget->usedBytes() + p.tier.slotBytes() > p.budget->limitBytes() && p.diskBlocks() == 2 &&
              !p.resident(p.blocks[2]),
          "the quota was not full of two disk-only leaves beside a state on disk");
  const FreeResult freed = p.freeFromCache(test::kInServiceGrowth, {.pages = 1});
  require(freed.outcome == FreeOutcome::Pending && p.tier.demotions == demotions + 1 && p.diskBlocks() == 2,
          "a full quota did not demote the needed leaf by replacing the oldest copy");
  p.land();
  require(p.pool.freePageCount() == freePages + 1, "the leaf's page did not free once its copy landed");
}

// Conversations of four blocks and a state beside a temporary tier whose quota holds `held` whole and `more` copies.
struct Conversations : Rig {
  static constexpr uint32_t blocks = 4, whole = blocks * kPage;
  std::vector<std::vector<uint32_t>> chains;

  // `held` are on the SSD.
  explicit Conversations(uint32_t held, uint32_t more = 0)
      : Rig({.pages = 128, .ssd = true, .quota = (held * blocks + more) * 100, .states = 64}) {
    for (uint32_t each = 0; each < held; ++each) {
      add();
      release();
    }
  }
  // A new conversation in memory, the newest; returns its index.
  size_t add(uint32_t length = blocks) {
    const size_t index = chains.size();
    chains.push_back(promptOf(1000 + 1000 * static_cast<uint32_t>(index), length));
    cachePrompt(index + 1, chains.back(), {}, tiered());
    return index;
  }
  // Memory lets go of what it holds, a step at a time, each write landing before the next step.
  void release() {
    for (bool gave = true; gave; land())
      gave = evictStep().gave();
  }
  // The tokens a request for the conversation's next turn finds cached.
  uint64_t resumes(size_t index) { return cache.probe(chains[index], {}).cachedTokens(); }
  // The conversation is used: a lookup reads its chain and lets it go.
  void use(size_t index) { static_cast<void>(cache.lookup(chains[index], {})); }
};

// Two conversations write as they leave memory. Room comes from the one used longest ago that no request waits for.
TEST(AFullTemporaryQuotaGivesWayByUseAndKeepsAQueuedRestore) {
  Conversations c(3);
  require(c.budget->usedBytes() == c.budget->limitBytes() && c.resumes(0) == c.whole && c.resumes(1) == c.whole &&
              c.resumes(2) == c.whole,
          "the quota was not full of three whole conversations");
  c.queue(c.chains[0]);
  const size_t first = c.add(), second = c.add();
  c.use(2);
  c.release();
  require(c.resumes(0) == c.whole, "the quota gave up the state or chain of the conversation a request waits for");
  require(c.resumes(1) == 0, "the conversation used longest ago that no request waits for did not give way");
  require(c.resumes(2) == c.whole, "a write took room from a conversation used later than its own");
  require(c.resumes(first) == 0, "the next conversation by use did not give way to a newer one's writes");
  require(c.resumes(second) == c.whole, "the newer conversation's writes found no room");
}

// Once only newer conversations' points are left, a write is refused and its item leaves without a copy.
TEST(AFullTemporaryQuotaRefusesAWriteOfAConversationUsedLonger) {
  Conversations c(2);
  const size_t older = c.add();
  c.use(0);
  c.use(1);
  c.release();
  require(c.resumes(0) == c.whole && c.resumes(1) == c.whole,
          "a write of a conversation used longer ago took the room of newer ones");
  require(c.resumes(older) == 0, "the conversation used longest ago kept a point the quota could not hold");
}

// At a full quota the conversation used longest ago gives way first, and the next turn still resumes from the tip.
TEST(ASideBranchsStateOnTheSsdLeavesTheTipAPoint) {
  Conversations c(1, 5);
  const size_t main = c.add();
  std::vector<uint32_t> side(c.chains[main].begin(), c.chains[main].begin() + c.whole);
  side.insert(side.end(), kPage + 1, 7777);
  c.resume(50, side, 4);
  c.grow(50, c.whole + kPage);
  c.publishTiered(test::publishBlocks(c.cache, 50, side, c.whole + kPage));
  c.cache.endRequest(50);
  c.release();
  require(c.budget->usedBytes() == c.budget->limitBytes() && c.resumes(main) == c.whole &&
              c.cache.probe(side, {}).cachedTokens() == c.whole + kPage,
          "the quota did not hold the conversation, its side branch and the one before");
  const size_t newer = c.add();
  c.release();
  require(c.resumes(0) == 0, "the conversation used longest ago did not give way first");
  require(c.resumes(main) == c.whole, "the side branch's state on the SSD made the tip history");
  require(c.resumes(newer) == c.whole, "the newer conversation's writes found no room");
}

// Each further refused write costs the walk's steps and one search.
TEST(ARefusedWriteSearchesTheOrdersOnce) {
  constexpr uint32_t held = 24;
  const auto run = [](uint32_t older) {
    Conversations c(held);
    for (uint32_t each = 0; each < older; ++each)
      c.add(1);
    while (c.states().bytes)
      c.stateToDisk();
    for (uint32_t each = 0; each < held; ++each)
      c.use(each);
    const uint64_t refused = c.cache.snapshot().kvTier.demotionsRefused, before = c.cache.reachVisits();
    c.release();
    const uint64_t visits = c.cache.reachVisits() - before;
    require(c.resumes(held) == 0 && c.resumes(0) == c.whole &&
                c.cache.snapshot().kvTier.demotionsRefused - refused == older,
            "the writes of the conversations used longest ago were not refused");
    return visits;
  };
  // One search over the SSD's only copies, each with its history search.
  constexpr uint64_t search = 3 * (2 * held + 16);
  const uint64_t fewer = run(2), more = run(16);
  require(more - fewer <= 14 * search, "a refused write searched the orders more than once: " + std::to_string(fewer) +
                                           " visits for 2 refusals, " + std::to_string(more) + " for 16");
}

// Conversations taking turns at a quota that just holds them: each turn comes back to its previous turn's point.
TEST(ConversationsTakingTurnsAtAFullTemporaryQuotaResume) {
  Conversations c(3);
  for (int turn = 0; turn < 9; ++turn) {
    const size_t index = turn % 3;
    require(c.resumes(index) == c.whole, "turn " + std::to_string(turn) + " found no point of its conversation");
    c.use(index);
    c.release();
  }
}

// For a claim that can wait; an Immediate one passes over the leaf.
TEST(ALeafWhoseWriteFindsNoSlotGoesWithItsSubtree) {
  for (const NeedTiming timing : {NeedTiming::CanWait, NeedTiming::Immediate}) {
    Rig r({.pages = 4, .ssd = true, .slots = 1});
    const std::vector<uint32_t> chain = promptOf(1000, 2);
    r.cachePrompt(1, chain, {}, r.tiered());
    r.stateToDisk();
    r.demoteLeaves();
    // The tail's copies are the only ones of the chain a queued request restores: the full quota may give up neither.
    r.queue(chain);
    r.chain(2, 1);
    r.begin(3, uint64_t{r.pool.freePageCount()} * kPage);
    require(r.pool.freePageCount() == 0 && r.tier.slots == 1, "the fixture did not fill the pool and the quota");
    const uint64_t cached = r.cachedPages();
    const FreeResult freed = r.freeFromCache({.cls = ClaimClass::InService, .timing = timing}, {.pages = 2});
    const uint32_t chainTokens = r.cache.probe(chain, {}).cachedTokens();
    if (timing == NeedTiming::CanWait)
      require(freed.outcome == FreeOutcome::Met && freed.pages == 2 && !chainTokens && r.cachedPages() + 2 == cached,
              "a take stopped at a leaf no slot can take");
    else
      require(freed.outcome == FreeOutcome::Short && !freed.pages && chainTokens && r.cachedPages() == cached,
              "a claim that cannot wait took a leaf no slot can take");
    require(r.tier.demotions == 1, "a take wrote a leaf no slot can take");
    r.cache.endRequest(3);
    r.cache.checkInvariants();
  }
}

// A run of writes frees an extent once they land, not a page a landing. A parent's page frees after its child's.
TEST(AWaitingClaimDemotesAWholeChainRunAtOnce) {
  Rig r({.pages = 12, .extentPages = 4, .ssd = true, .transfers = 64, .quota = 1600});
  r.cachePrompt(1, promptOf(1000, 12), {}, r.tiered());
  r.stateToDisk();
  constexpr uint64_t extent = 400;
  require(r.pool.freePageCount() == 0 && r.pool.allocatedBytes() == 3 * extent, "fixture geometry changed");
  const ClaimSpec start{.cls = ClaimClass::Start};
  const FreeResult waits = r.freeFromCache(start, {.bytes = extent});
  // The parents' writes finish before the tail's, which started first.
  for (size_t index = 1; index < r.tier.transfers.size(); ++index)
    r.tier.transfers[index]->ready = true;
  r.poll();
  const Returning ahead = r.cache.returning();
  r.land();
  const FreeResult freed = r.freeFromCache(start, {.bytes = extent});
  require(waits.outcome == FreeOutcome::Pending && r.tier.demotions >= 4 && waits.laterBytes >= extent &&
              ahead.landingBytes >= extent && freed.outcome == FreeOutcome::Met &&
              r.pool.allocatedBytes() <= 2 * extent,
          "a waiting claim did not free an extent once its writes landed: " + std::to_string(r.tier.demotions) +
              " demotions started for " + std::to_string(waits.laterBytes) + " bytes, " +
              std::to_string(ahead.landingBytes) + " landing past the tail");
  r.cache.checkInvariants();
}

// Certain reuse per claim class: Optional takes the resume point but never a queued chain; Growth takes neither; Start
// and InService take them oldest first.
TEST(CertainReuseByClass) {
  struct Case final {
    ClaimSpec spec;
    bool met, keepsQueued, keepsResumePoint;
  };
  for (const Case &each :
       {Case{{.cls = ClaimClass::Start}, true, false, true},
        Case{{.cls = ClaimClass::Optional, .requestId = 1, .timing = NeedTiming::Immediate}, true, true, false},
        Case{{.cls = ClaimClass::Growth, .timing = NeedTiming::Immediate}, false, true, true},
        Case{{.cls = ClaimClass::InService}, true, false, true}, Case{{.cls = ClaimClass::Host}, false, true, true},
        Case{{.cls = ClaimClass::Host, .takesReuse = true}, true, false, true}}) {
    Prefixes p;
    for (const uint64_t block : p.blocks)
      p.publish(block);
    p.queue(p.prompts[0]);
    const bool met = p.freeFromCache(each.spec, {.pages = 3}).outcome == FreeOutcome::Met;
    const bool keptQueued = p.resident(p.blocks[0]), keptPoint = p.resident(p.blocks[3]);
    require(met == each.met && keptQueued == each.keepsQueued && keptPoint == each.keepsResumePoint,
            "a " + std::to_string(static_cast<int>(each.spec.cls)) + " claim took the wrong certain reuse: met " +
                std::to_string(met) + ", queued chain kept " + std::to_string(keptQueued) + ", resume point kept " +
                std::to_string(keptPoint));
  }
}

// A claim for a tail checkpoint takes only what something else brings back: a state the SSD holds a copy of, wherever it
// stands in the order, or a checkpoint before a deeper state. That holds without an SSD and with one that takes no more
// writes, and a write to a full one displaces no copy.
TEST(ATailsClaimTakesOnlyExpendableStates) {
  enum class Ssd { None, Stopped, Full };
  constexpr ClaimSpec tail{.cls = ClaimClass::Optional, .expendableOnly = true, .requestId = 9,
                           .timing = NeedTiming::Immediate};
  test::WriteBudget spent;
  spent.spend();
  // For a state's buffers in place, for the bytes they give under the engine's limit, and refused by the host.
  for (const Need &need : {Need{.stateBuffers = 1}, Need{.bytes = 100}, Need{.hostRefused = true, .stateBuffers = 1}})
    for (const Ssd ssd : {Ssd::None, Ssd::Stopped, Ssd::Full}) {
      Rig r({.pages = 32, .ssd = ssd != Ssd::None, .states = 1});
      MemoryLedger ledger;
      ledger.addSource(r.cache);
      r.tellBuffers(ledger);
      if (ssd == Ssd::None)
        r.control->writeBudget = spent.budget;
      const uint64_t oldest = r.conversation(1, 1, r.tiered());
      const uint64_t copied = r.conversation(2, 1, r.tiered());
      require(r.copyAhead(copied) == (ssd != Ssd::None) && r.resident(copied),
              "fixture: a state has no copy beside its RAM");
      if (ssd == Ssd::Stopped)
        r.control->writeBudget = spent.budget;
      const uint64_t newer = r.conversation(3, 1, r.tiered());
      // A conversation's checkpoint before its last state, and one of a prompt that never reached its end.
      const auto [prompt, blocks] = r.chain(4, 3);
      r.checkpoint(blocks[0], r.tiered());
      r.publish(blocks[2], r.tiered());
      const uint64_t lone = r.chain(5, 1).second[0];
      r.checkpoint(lone, r.tiered());
      const auto kept = [&] {
        return r.resident(oldest) && r.resident(newer) && r.resident(blocks[2]) && r.resident(lone) &&
               r.states().diskBytes == (ssd == Ssd::None ? 0 : 100);
      };
      require(claimFrom(ledger, tail, need).outcome == FreeOutcome::Met && !r.resident(blocks[0]) &&
                  r.resident(copied) && kept(),
              "a tail's claim did not take the checkpoint before a deeper state first, or displaced a copy");
      if (ssd != Ssd::None)
        require(claimFrom(ledger, tail, need).outcome == FreeOutcome::Met && !r.resident(copied) && kept(),
                "a tail's claim did not take the state the SSD holds a copy of");
      require(claimFrom(ledger, tail, need).outcome == FreeOutcome::Short && kept() &&
                  r.resident(copied) == (ssd == Ssd::None),
              "a tail's claim took a state that nothing else brings back");
      r.cache.checkInvariants();
    }
}

// A rolling checkpoint uses the SSD tier like any state, and its leaf is demoted, not dropped.
TEST(RollingCheckpointsUseTheTier) {
  CacheFixture f({.ssd = true});
  require(f.publishToDisk(f.blocks[1], true) && f.cache.pollTransfers(), "checkpoint was refused the tier");
  auto stats = f.states();
  require(stats.checkpointEntries == 1 && stats.checkpointBytes == 0 && stats.diskBytes == 100 && f.control->slots == 1,
          "disk checkpoint was not accounted as a checkpoint");
  const StateCheckpoint point = f.cache.checkpointState(f.blocks[1]);
  require(point && f.cache.retireCheckpointState(point) && f.control->slots == 0 && f.states().entries == 0,
          "retirement left the disk copy behind");
  f.checkpoint(2, f.tiered());
  f.stateToDisk();
  stats = f.states();
  require(stats.offloads == 2 && stats.bytes == 0 && stats.checkpointEntries == 1 && stats.checkpointBytes == 0 &&
              f.control->slots == 1,
          "RAM checkpoint was dropped although the quota had room");
  f.control->capacity = 1;
  f.checkpoint(3, f.tiered());
  require(f.stateStep().gave() && f.cache.pollTransfers() && f.control->slots == 1 && f.states().offloads == 3 &&
              f.states().checkpointEntries == 1 && f.cache.checkpointState(f.blocks[3]) &&
              !f.cache.checkpointState(f.blocks[2]),
          "a full quota kept the older checkpoint");
  require(f.evictStep().gave() && f.tier.demotions == 1 && f.cachedPages() == 4,
          "the checkpoint's leaf was dropped instead of demoted");
}

TEST(DiskPromotionAndInvalidation) {
  CacheFixture f;
  const auto block = f.blocks[3];
  f.publishUsed(3);
  f.stateToDisk();
  auto first = f.lookup(129);
  auto peer = f.lookup(129);
  auto invalid = first.state->state();
  f.cache.discardState(block, invalid.get());
  require(!f.lookup(129).state, "invalid disk entry admitted another reader");
  require(f.cache.probe(f.prompt, {}).cachedTokens() == 0,
          "scheduling probe counted an invalid disk state as reusable work");
  first = {};
  f.publish(3);
  f.cache.discardState(block, invalid.get());
  peer = {};
  invalid.reset();
  auto replacement = f.lookup(129);
  require(replacement.state && replacement.state->state()->residentBytes() == 100 && f.states().diskBytes == 0 &&
              f.control->slots == 0,
          "late failed read invalidated a fresh publication or leaked a slot");
}

TEST(InvalidationDuringOffload) {
  CacheFixture f;
  f.control->ready = false;
  const auto source = f.tiered();
  f.publish(3, source);
  f.recordUse(129);
  require(f.releaseStep().gave(), "write not started");
  f.cache.discardState(f.blocks[3], source.get());
  require(f.states().entries == 1, "a stale handle to the RAM copy discarded the disk copy");
  f.cache.discardState(f.blocks[3], f.lookup(129).state->state().get());
  f.control->ready = true;
  require(f.cache.pollTransfers() && f.states().entries == 0 && f.control->slots == 0,
          "completed write revived an invalidated disk copy");
}

// Copies a restored state to RAM, or is refused the buffer.
struct Promotion {
  uint32_t copies = 0;
  bool available = true;
  [[nodiscard]] std::function<std::shared_ptr<const CompositeState>()> copy() {
    return [this] { return ++copies, available ? ram() : nullptr; };
  }
};

TEST(PromotionIdentityAndDenial) {
  for (bool available : {false, true}) {
    CacheFixture f;
    f.publishUsed(3);
    f.stateToDisk();
    const auto first = f.lookup(129), peer = f.lookup(129);
    Promotion ticket{.available = available};
    f.cache.promoteState(first, ticket.copy());
    if (available)
      f.cache.promoteState(peer, ticket.copy());
    const auto current = f.lookup(129);
    require(current.state && bool(current.state->state()->residentBytes()) == available,
            "denied promotion lost disk fallback or successful promotion remained on disk");
    require(ticket.copies == 1, "concurrent restore copied an already-promoted payload");
    if (available) {
      f.cache.discardState(f.blocks[3], first.state->state().get());
      require(f.lookup(129).state.has_value(), "late read invalidated a promoted payload");
    }
    const auto stats = f.states();
    require(stats.promotions == available && stats.promotionsSkipped == !available, "promotion accounting failed");
  }
}

// Promotion takes no cache room: a refused copy leaves the restored state on disk and every RAM state where it was, its
// only copy, one beside a disk copy, or in use.
TEST(PromotionNeverDropsAUniqueState) {
  enum class Other { Only, Copied, InUse };
  for (const Other other : {Other::Only, Other::Copied, Other::InUse}) {
    CacheFixture f;
    f.publishUsed(3);
    f.stateToDisk();
    std::optional<StateUse> use;
    if (other == Other::Copied) {
      f.publishTiered(1);
      f.stateToDisk();
      f.publishTiered(1);
    } else {
      if (other == Other::InUse)
        use.emplace(f.cache.useState(f.blocks[1]));
      f.publish(1);
    }
    const uint64_t evictions = f.states().evictions;
    Promotion ticket{.available = false};
    f.cache.promoteState(f.lookup(129), ticket.copy());
    const auto stats = f.states();
    require(ticket.copies == 1 && stats.promotions == 0 && stats.promotionsSkipped == 1 &&
                stats.evictions == evictions && stats.inUseEvictions == 0 && f.resident(1),
            "a refused promotion took the RAM of state " + std::to_string(static_cast<int>(other)));
  }
}

// Its RAM copy goes first, unwritten. Kept, it is written as any point, and history past it goes unwritten first.
TEST(OpportunisticReplyGoesWithoutAWrite) {
  for (const bool kept : {false, true}) {
    CacheFixture f;
    f.publishTiered(2);
    f.stateToDisk();
    f.publishTiered(2);
    f.publishUsed(3);
    f.checkpoint(0, f.tiered());
    f.cache.markReply(f.cache.checkpointState(f.blocks[0]), StateCache::Reply::Opportunistic);
    if (kept)
      f.cache.markReply(f.cache.checkpointState(f.blocks[0]), StateCache::Reply::Kept);
    f.checkpoint(1, f.tiered());
    const uint64_t offloads = f.states().offloads;
    // A pool's growth by one state's buffers, which keeps the resume point.
    MemoryLedger ledger;
    ledger.addSource(f.cache);
    f.tellBuffers(ledger);
    const ClaimSpec growth{.cls = ClaimClass::Growth, .timing = NeedTiming::Immediate};
    const auto grow = [&] { return claimFrom(ledger, growth, {.bytes = 100}).outcome == FreeOutcome::Met; };
    if (kept) {
      require(grow() && f.resident(0) && !f.resident(1) && f.resident(2),
              "the newer checkpoint, history past a kept reply's state, did not leave unwritten first");
      require(grow() && f.resident(0) && !f.resident(2) && f.resident(3),
              "a kept reply's state went before a state that frees for nothing");
    } else {
      require(grow() && !f.resident(0) && f.resident(2), "an opportunistic reply's state did not go first");
      require(grow() && !f.resident(2) && f.resident(1) && f.resident(3),
              "the second claim did not take the other of the two alone");
    }
    require(f.states().offloads == offloads, "a claim that frees for nothing wrote a state");
  }
}

// A republication over a disk-only copy keeps that copy: its next eviction from RAM costs no write.
TEST(RepublicationKeepsTheDiskCopy) {
  CacheFixture f;
  f.publishUsed(0);
  f.publishUsed(3);
  f.stateToDisk();
  require(!f.cache.reuseCompositeState(f.blocks[0], false), "a disk-only copy stood in for a RAM publication");
  f.publishTiered(0);
  auto stats = f.states();
  require(stats.diskBytes == 100 && stats.bytes == 200 && f.control->slots == 1 &&
              f.lookup(33).state->state()->residentBytes() == 100,
          "republication dropped the disk copy or did not add the RAM copy");
  require(f.cache.reuseCompositeState(f.blocks[0], false), "RAM copy was not reusable");
  // The other state is used; the republished one is the oldest RAM copy and leaves RAM without a second write.
  f.recordUse(129);
  require(f.stateStep().gave() && !f.cache.pollTransfers(), "re-eviction of a state with a disk copy wrote it again");
  stats = f.states();
  require(stats.bytes == 100 && stats.diskBytes == 100 && stats.offloads == 1 && f.lookup(33).state &&
              !f.lookup(33).state->state()->residentBytes(),
          "the disk copy did not serve after the RAM copy left");
}

// KV with no state in either tier is a lost state; disk copies and dropped checkpoints are not lost.
TEST(LostStatesAreCounted) {
  CacheFixture f;
  f.publish(3);
  require(f.stateStep().gave(), "state was not dropped");
  const auto lost = f.lookup(129);
  require(lost.kvBoundary == 128 && !lost.state && lost.lostState, "dropped state was not recognised");
  f.cache.recordLookup(lost);
  f.publishUsed(3);
  f.stateToDisk();
  require(f.lookup(129).state && !f.lookup(129).lostState, "a disk hit was counted as a lost state");
  f.checkpoint(1);
  require(f.stateStep().gave(), "checkpoint was not dropped");
  require(!f.lookup(65).state && !f.lookup(65).lostState, "a dropped checkpoint counted as a lost state");
  require(f.cache.snapshot().lookup.lostStateMisses == 1, "lost states were not counted");
}

TEST(DiskCheckpointRamAccounting) {
  for (bool republish : {false, true}) {
    CacheFixture f;
    f.checkpoint(3, f.tiered());
    const auto point = f.cache.checkpointState(f.blocks[3]);
    f.stateToDisk();
    if (republish)
      f.checkpoint(3);
    else
      f.cache.promoteState(f.lookup(129), [] { return ram(); });
    auto stats = f.states();
    require(stats.checkpointEntries == 1 && stats.checkpointBytes == 100 && stats.bytes == 100 &&
                stats.diskBytes == 100,
            "restored checkpoint RAM was not accounted");
    require(f.cache.retireCheckpointState(point), "checkpoint retirement failed");
    stats = f.states();
    require(stats.checkpointBytes == 0 && stats.bytes == 0 && stats.diskBytes == 0,
            "checkpoint retirement underflowed memory accounting");
  }
}

TEST(OrdinaryPublicationUpgradesDiskCheckpoint) {
  for (bool onDisk : {false, true}) {
    CacheFixture f;
    require(f.publishToDisk(f.blocks[3], true) && f.cache.pollTransfers(), "disk checkpoint publication failed");
    const auto point = f.cache.checkpointState(f.blocks[3]);
    if (onDisk)
      require(f.cache.reuseStoredState(f.blocks[3]), "the disk checkpoint was not reused as an ordinary state");
    else
      f.publish(3);
    require(!f.cache.checkpointState(f.blocks[3]) && f.states().checkpointEntries == 0 &&
                f.states().checkpointBytes == 0 && f.cache.retireCheckpointState(point) && f.lookup(129).state,
            "ordinary publication retained a disposable disk checkpoint lifetime");
    require(f.control->slots == 1 && f.states().offloads == 1, "upgrading a disk checkpoint rewrote its payload");
  }
}

// A state written straight to disk from its lane: hits during the write are disk hits, one write holds the staging
// buffer, and its leaf is demoted, not dropped.
TEST(DiskPublicationLifecycle) {
  CacheFixture f({.ssd = true});
  f.control->ready = false;
  require(f.publishToDisk(f.blocks[3]), "disk publication was refused");
  auto stats = f.states();
  require(stats.entries == 1 && stats.bytes == 0 && stats.diskBytes == 100 && stats.offloads == 1 &&
              stats.publications == 1 && f.control->slots == 1,
          "disk publication did not become a disk copy with its write in flight");
  {
    const auto lookup = f.lookup(129);
    require(lookup.resumeBoundary() == 128 && lookup.state && !lookup.state->state()->residentBytes() &&
                !lookup.lostState,
            "the state in flight was not served from disk");
  }
  require(!f.publishToDisk(f.blocks[1]) && f.states().entries == 1 && f.control->slots == 1,
          "a second write started beside the one in flight");
  require(f.cache.reuseStoredState(f.blocks[3]) && f.states().offloads == 1,
          "a block already on disk was written again");
  rejects([&] { f.publishToDisk(f.blocks[3]); }, "a block's state is published once; reuse it through reuseStoredState",
          "a second disk publication of one block was accepted");
  f.control->ready = true;
  require(f.cache.pollTransfers() && !f.cache.pollTransfers(), "the write was not consumed exactly once");
  stats = f.states();
  require(stats.entries == 1 && stats.diskBytes == 100 && stats.offloadFailures == 0,
          "completion changed tier occupancy");
  require(f.publishToDisk(f.blocks[1]) && f.control->slots == 2,
          "the next publication did not follow the finished write");
  require(f.evictStep().gave() && f.tier.demotions == 1 && f.cachedPages() == 4,
          "the stated leaf was dropped instead of demoted");
}

// A failed write leaves nothing of a state published to disk; the block remembers that it had one.
TEST(DiskPublicationFailure) {
  CacheFixture f;
  f.control->success = false;
  require(f.publishToDisk(f.blocks[3]) && f.cache.pollTransfers(), "the failing write did not run");
  const auto stats = f.states();
  require(stats.entries == 0 && stats.offloadFailures == 1 && stats.diskBytes == 0 && f.control->slots == 0,
          "a failed write left a disk copy behind");
  auto lookup = f.lookup(129);
  require(lookup.kvBoundary == 128 && !lookup.state && lookup.lostState, "the lost state was not recognised");
}

// A state whose write fails, or that is invalidated, stays with its reader and matches nothing; a publication meanwhile
// takes the entry over and outlives the reader.
TEST(FailedStateUnderALookup) {
  for (const bool failed : {false, true}) {
    for (const bool onDisk : {false, true}) {
      CacheFixture f;
      f.control->ready = !failed;
      const uint64_t block = f.blocks[3];
      f.publishUsed(3);
      require(f.stateStep().gave(), "state was not demoted");
      if (!failed)
        f.poll();
      auto reader = f.lookup(129);
      require(reader.state && !reader.state->state()->residentBytes(), "the state was not served from disk");
      if (failed) {
        f.control->ready = true;
        f.control->success = false;
        require(f.cache.pollTransfers(), "the failing write did not run");
        f.control->success = true;
      } else {
        f.cache.promoteState(f.lookup(129), [] { return ram(); });
        f.cache.invalidateState(block);
      }
      const uint64_t copy = failed ? 0 : 100;
      auto stats = f.states();
      require(stats.entries == 1 && stats.pinned == 1 && stats.bytes == copy && stats.diskBytes == copy &&
                  stats.offloadFailures == failed && !f.lookup(129).state,
              "the state did not stay under its reader, or matched a lookup");
      if (onDisk)
        require(f.publishToDisk(block) && f.cache.pollTransfers(), "the disk publication at the emptied block failed");
      else
        f.publish(3);
      // The reader's read fails as well; it leaves with its lease.
      if (failed)
        f.cache.discardState(block, reader.state->state().get());
      reader = {};
      stats = f.states();
      require(stats.entries == 1 && stats.pinned == 0 && stats.bytes == (onDisk ? 0 : 100) &&
                  stats.diskBytes == (onDisk ? 100 : 0) && f.control->slots == onDisk && f.lookup(129).state,
              "the publication did not take over the emptied entry");
    }
  }
}

// A lookup can keep an invalid entry alive past a new publication, which only the new handle can retire.
TEST(CheckpointReplacedUnderALookup) {
  for (bool failedWrite : {false, true}) {
    CacheFixture f;
    const auto block = f.blocks[1];
    f.control->ready = false;
    if (failedWrite)
      require(f.publishToDisk(block, true), "disk checkpoint was refused");
    else
      f.checkpoint(1);
    const StateCheckpoint previous = f.cache.checkpointState(block);
    f.cache.markReply(previous, StateCache::Reply::Opportunistic);
    auto reader = f.lookup(65);
    require(reader.resumeBoundary() == 64 && !f.cache.retireCheckpointState(previous), "lookup did not pin its source");
    f.control->ready = true;
    f.control->success = false;
    if (failedWrite)
      require(f.cache.pollTransfers(), "the failing write did not run");
    else
      f.cache.invalidateState(block);
    require(!f.cache.checkpointState(block) && !f.lookup(65).state, "invalid checkpoint was still visible");
    f.checkpoint(1, f.tiered());
    reader = {};
    const StateCheckpoint next = f.cache.checkpointState(block);
    require(next && next.publication != previous.publication && f.cache.retireCheckpointState(previous) &&
                f.lookup(65).resumeBoundary() == 64,
            "retiring an invalidated checkpoint removed its replacement");
    f.control->success = true;
    f.stateToDisk();
    require(f.lookup(65).resumeBoundary() == 64, "a replacement inherited the invalidated reply's no-write policy");
    require(f.cache.retireCheckpointState(next) && !f.lookup(65).state, "replacement did not retire");
  }
}

// An adopted disk checkpoint does not count as published, but its next publication needs a new identity.
TEST(AdoptedCheckpointReplacedUnderALookup) {
  test::TestKvStorage storage(4, 100, 1);
  KvPool pool(storage, 4);
  CacheRecency recency;
  KvCache kv(pool, recency);
  StateCache states(kv, recency, {}, false);
  const auto pages = pool.acquirePages(1);
  require(pages.granted(), "fixture KV was refused");
  const uint64_t block = kv.insert(0, std::array<uint32_t, kPage>{}, pages.pages.front(), {}).id;
  pool.releasePage(pages.pages.front(), false);
  const auto control = std::make_shared<TransferControl>();
  states.adoptDisk(block, std::make_shared<TieredState>(control, true), recency.next(), true);
  const StateCheckpoint before = states.checkpointState(block);
  auto reader = states.acquireDeepest(std::span(&block, 1));
  require(before && reader && !states.snapshot().publications, "adoption counted as a publication");
  states.invalidate(block);
  states.publishCompositeState(block, ram(), true);
  reader.reset();
  const StateCheckpoint after = states.checkpointState(block);
  require(states.retireCheckpointState(before) && states.contains(block) && after.publication != before.publication &&
              states.snapshot().publications == 1 && states.retireCheckpointState(after),
          "the adopted checkpoint retired its replacement");
}

// A failed write is counted even when its entry, retired or replaced, left before it landed.
TEST(FailedWriteIsCountedAfterItsEntryLeft) {
  for (bool replaced : {false, true}) {
    CacheFixture f;
    f.control->ready = false;
    const auto block = f.blocks[3];
    if (replaced) {
      f.publishUsed(3);
      require(f.stateStep().gave(), "state was not demoted");
      f.cache.discardState(block, f.lookup(129).state->state().get());
      f.publish(3);
    } else {
      require(f.publishToDisk(block, true) && f.cache.retireCheckpointState(f.cache.checkpointState(block)),
              "the checkpoint in flight was not retired");
    }
    f.control->ready = true;
    f.control->success = false;
    require(f.cache.pollTransfers(), "the failing write did not run");
    const auto stats = f.states();
    require(stats.offloads == 1 && stats.offloadFailures == 1 && stats.entries == replaced && f.control->slots == 0,
            "a failed write went uncounted");
  }
}

// A full quota gives up its oldest copy for a state written from a lane, or refuses it.
TEST(DiskPublicationMakesRoom) {
  CacheFixture f({.states = 1});
  f.publishUsed(1);
  f.stateToDisk();
  require(f.publishToDisk(f.blocks[3]) && f.cache.pollTransfers(), "the full quota refused the lane's state");
  const auto stats = f.states();
  require(stats.entries == 1 && stats.offloads == 2 && f.control->slots == 1 && !f.lookup(65).state &&
              f.lookup(129).state,
          "the older copy did not make room for the new one");
  CacheFixture empty({.states = 0});
  require(!empty.publishToDisk(empty.blocks[3]) && empty.states().entries == 0 && !empty.lookup(129).lostState,
          "a state was published without a disk copy");
}

// Quota replacement is one order over KV and state copies: redundant copies first, then the oldest unique one.
TEST(DiskReplacementSpansStatesAndKv) {
  CacheFixture f({.ssd = true, .slots = 1, .states = 1});
  f.publishUsed(3);
  f.stateToDisk();
  f.demoteLeaves();
  // Both come back: the block and its state hold RAM and disk copies.
  {
    const auto lookup = f.lookup(129);
    f.restore(2, lookup);
    f.land();
    f.cache.promoteState(lookup, [] { return ram(); });
  }
  f.cache.endRequest(2);
  require(f.diskBlocks() == 1 && f.cachedPages() == 4 && f.states().bytes == 100 && f.states().diskBytes == 100,
          "restore did not leave both copies of both");
  // The oldest RAM copy leaves for nothing first; then the write gives up the redundant KV copy, then an only state.
  f.publishTiered(2);
  require(f.stateStep().gave() && f.states().offloads == 1, "the restored state was written again");
  f.stateToDisk();
  require(f.states().offloads == 2 && f.states().entries == 1 && f.control->slots == 1 && f.diskBlocks() == 0 &&
              f.cachedPages() == 4 && f.lookup(97).state && !f.lookup(97).state->state()->residentBytes(),
          "disk replacement did not give up redundant copies before the only ones");
}

// When only the KV tier failed to start, the states' file still draws on the quota, which is reported.
TEST(QuotaWithoutTheKvTier) {
  constexpr uint64_t size = kHostPageBytes;
  Rig r({.pages = 4, .quota = 4 * size});
  model::SlotFile states(size, r.budget);
  const auto slot = states.acquire();
  std::vector<std::byte> source(size, std::byte{1}), restored(size);
  require(slot && states.write(slot, {source}, {})->wait() && states.read(slot, {restored}, {})->wait(),
          "state file IO failed");
  const auto tier = r.cache.snapshot().kvTier;
  require(tier.capacityBytes == 4 * size && tier.usedBytes == size && tier.readBytes == size &&
              tier.writtenBytes == size && tier.fileBytes == size && tier.diskBlocks == 0 && tier.diskBytes == 0,
          "the disk quota went unreported without the KV tier");
}

// Under random traffic the SSD tier only adds hits: RAM contents match a cache without the tier step for step.
TEST(TierOnlyAddsToTierOff) {
  for (uint32_t seed = 1; seed <= 64; ++seed) {
    Prefixes off, on;
    uint32_t random = seed;
    const auto next = [&] { return (random = random * 1664525u + 1013904223u) >> 8; };
    for (int step = 0; step < 48; ++step) {
      const uint32_t index = next() % 4, kind = next() % 4;
      if (kind < 2) { // a request reaching this boundary publishes unless RAM has it, or uses this prefix
        const bool publishes = kind == 0;
        const auto a = off.lookup(index), b = on.lookup(index);
        require(!a.state || (b.state && (!publishes || b.state->state()->residentBytes())),
                "a hit without the tier missed with it, or a RAM state is not resident with it");
        if (!publishes) {
          off.cache.recordLookup(a);
          on.cache.recordLookup(b);
        }
      }
      if (kind == 0 && !off.cache.stateResident(off.blocks[index])) {
        off.publish(off.blocks[index]);
        on.publishTiered(on.blocks[index]);
      }
      if (kind > 1) { // memory pressure recycles one buffer on each side
        static_cast<void>(off.stateStep());
        static_cast<void>(on.stateStep());
        on.poll();
      }
      require(on.states().bytes == off.states().bytes, "RAM occupancy diverged from the cache without the tier");
    }
  }
}

// No extent can empty, as a lane holds the rest of the pool. One page is written, not the chain.
TEST(AMemoryClaimForAPageTakesACachedPageInPlace) {
  Rig r({.pages = 12, .extentPages = 4, .ssd = true, .transfers = 64, .quota = 1600});
  r.begin(1, 10 * kPage);
  r.cachePrompt(2, promptOf(1000, 2), {}, r.tiered());
  r.stateToDisk();
  require(r.pool.freePageCount() == 0 && r.pool.reusablePages() == 2, "fixture geometry changed");
  const FreeResult freed = r.freeFromCache(test::kInServiceGrowth, {.bytes = 100, .pages = 1});
  require(freed.outcome != FreeOutcome::Short && freed.pages == 1 && r.tier.demotions == 1,
          "a memory claim for a page took " + std::to_string(freed.pages) + " pages with " +
              std::to_string(r.tier.demotions) + " writes");
  r.cache.checkInvariants();
}

TEST(CancelledRestoreStopsQueuedReads) {
  for (unsigned completed = 0; completed < 4; ++completed) {
    for (unsigned peerBlocks : {0u, 2u, 4u}) {
      CacheFixture f({.ssd = true, .transfers = 1});
      if (peerBlocks == 2) {
        f.publishTiered(1);
        f.stateToDisk();
      }
      f.publishTiered(3);
      f.stateToDisk();
      f.demoteLeaves(4);
      f.restore(2, f.lookup(129));
      if (peerBlocks)
        f.restore(3, f.lookup(peerBlocks * kPage + 1));
      for (unsigned i = 0; i < completed; ++i)
        f.land();
      require(f.tier.restores == completed + 1, "restore window did not advance");
      f.cache.endRequest(2);
      f.landAll();
      require(f.tier.restores == std::max(peerBlocks, completed + 1),
              "cancelled restore read unused pages or interrupted a shared restore");
      require(f.diskBlocks() == 4 && f.lookup(129).resumeBoundary() == 128,
              "cancellation stranded transfers or discarded the disk prefix");
      if (peerBlocks) {
        require(f.restoring(3) == KvRestoreStatus::None, "shared restore did not finish");
        f.cache.endRequest(3);
      }
      f.restore(4, f.lookup(129));
      f.landAll();
      require(f.restoring(4) == KvRestoreStatus::None && f.tier.restores == 4,
              "retry failed or reread already restored pages");
      f.cache.endRequest(4);
    }
  }
}

// A leaf whose state went to disk is written; its prefix then matches through disk, and requests wait for it.
TEST(KvDemotionAndRestoreLifecycle) {
  CacheFixture f({.ssd = true});
  f.publishTiered(3);
  // The state goes first and frees its RAM at once; the leaf under it is then worth keeping.
  require(f.reclaimStateBytes() == 100 && f.tier.demotions == 0 && f.cache.pollTransfers(),
          "state was not demoted ahead of its leaf");
  const FreeResult step = f.evictStep();
  require(step.gave() && step.nowBytes == 0 && f.tier.demotions == 1 && f.tier.slots == 1 &&
              f.pool.freePageCount() == 0,
          "leaf under a disk state was dropped or freed before its copy landed");
  require(f.cache.snapshot().kvTier.pendingPages == 1 && f.cachedPages() == 4 && f.diskBlocks() == 1,
          "pending demotion was not accounted");
  require(!f.cache.pollTransfers() && !f.evictStep().gave(), "the chain was reclaimed past its demoting leaf");
  require(f.land() && f.pool.freePageCount() == 1, "landed copy did not free the page");
  const auto landed = f.cache.snapshot().kvTier;
  require(landed.demotions == 1 && landed.pendingPages == 0 && landed.diskBlocks == 1 && landed.diskBytes == 100 &&
              f.cachedPages() == 3 && f.states().diskBytes == 100,
          "tier accounting after the demotion is off");
  const auto pending = [&](uint64_t id) { return f.restoring(id) == KvRestoreStatus::Pending; };
  {
    const auto lookup = f.lookup(129);
    require(lookup.kvBoundary == 128 && lookup.state && lookup.state->kvBlock() == f.blocks[3] &&
                !lookup.state->state()->residentBytes(),
            "prefix on disk did not match");
    f.restore(2, lookup);
    require(pending(2) && f.tier.restores == 1 && f.pool.freePageCount() == 0 && f.cache.pageTable(2).pages.size() == 4,
            "restore did not take a page for the disk-only block");
    // A second request on the same prefix waits for the same restore.
    f.restore(3, f.lookup(129));
    require(pending(3) && f.tier.restores == 1, "a second request started its own restore");
    require(!f.cache.pollTransfers(), "restore finished before the tier did");
    require(f.land() && !pending(2) && !pending(3), "restore did not complete for both requests");
    f.cache.recordLookup(lookup);
    require(f.cache.snapshot().kvTier.restores == 1, "disk KV hit was not counted");
  }
  f.cache.endRequest(2);
  f.cache.endRequest(3);
  // Both tiers hold the block now: its next reclaim costs no write, and the state on disk stays.
  require(f.evictStep().gave() && f.tier.demotions == 1 && f.pool.freePageCount() == 1 && f.cachedPages() == 3 &&
              f.states().diskBytes == 100,
          "a block with a disk copy was written again or lost its state");
}

// History within the spacing of a copy leaves unwritten, and its turn resumes from the checkpoint's copy.
TEST(EvictedCheckpointsAndSupersededPointsStayOnTheSsd) {
  CacheFixture f({.ssd = true, .states = 4});
  // The system prompt ends at the first block; a later request went on from the second block's point to the third's.
  f.checkpoint(0, f.tiered());
  for (const uint32_t point : {1, 2, 3})
    f.publishTiered(point);
  require(!f.cache.newestPoint(f.blocks[1]) && f.cache.newestPoint(f.blocks[3]),
          "the conversation's points are not as the test needs");
  // In-service work takes everything, each write landing before its next step.
  while (f.releaseStep().gave())
    f.land();
  require(f.states().offloads == 3 && !f.resident(0) && !f.resident(1) && !f.resident(3) && f.tier.demotions == 4 &&
              !f.pool.allocatedBytes(),
          "pressure did not write every state it evicted but the sparse history, and the KV they restore through");

  // Another conversation with the same system prompt resumes from the checkpoint's disk copy, and so does the
  // conversation's earlier turn, at most 8,192 tokens back.
  std::vector<uint32_t> other(f.prompt.begin(), f.prompt.begin() + kPage);
  other.push_back(4242);
  for (const std::span<const uint32_t> prompt :
       {std::span<const uint32_t>(other), std::span<const uint32_t>(f.prompt).first(2 * kPage + 1)}) {
    const CacheLookup lookup = f.cache.lookup(prompt, {});
    require(lookup.state && lookup.state->kvBlock() == f.blocks[0] && !lookup.state->state()->residentBytes(),
            "a prompt did not find the checkpoint on the SSD");
  }
  f.resume(2, other, 1);
  require(f.restoring(2) == KvRestoreStatus::Pending && f.land() && f.restoring(2) == KvRestoreStatus::None,
          "the system prompt's KV was not restored");
  f.cache.endRequest(2);
  f.cache.checkInvariants();
}

// Twelve turns of 2,048 tokens leave memory one claim at a time: every go-back resumes at most 8,192 tokens below.
TEST(SparseHistoryWritesAPointEveryEightThousandTokens) {
  constexpr uint32_t kTurn = 2048 / kPage, kTurns = 12;
  constexpr uint32_t kSpacing = engine::Cache::kSparseHistoryTokens;
  for (const bool windowed : {false, true}) {
    const std::string layout = windowed ? "windowed: " : "dense: ";
    Rig r({.pages = 4096,
           .extentPages = 64,
           .ssd = true,
           .slots = 4096,
           .window = windowed ? std::optional(CacheWindowPolicy{32, 2}) : std::nullopt,
           .states = 64});
    const std::vector<uint32_t> prompt = promptOf(7000, kTurn * kTurns);
    std::vector<uint64_t> points;
    r.cache.beginRequest(1);
    for (uint32_t turn = 1; turn <= kTurns; ++turn) {
      r.run(1, prompt, turn * kTurn);
      points.push_back(r.blockAt(1, turn * kTurn));
      r.publishTiered(points.back(), 1);
    }
    r.cache.endRequest(1);
    const auto resident = [&](uint64_t point) { return r.resident(point); };
    for (int step = 0; step < 64 && std::any_of(points.begin(), points.end() - 1, resident); ++step) {
      static_cast<void>(r.freeFromCache({.cls = ClaimClass::Growth}, {.stateBuffers = 1}));
      r.land();
    }
    require(std::ranges::count_if(points, resident) == 1 && resident(points.back()),
            layout + "the history did not leave memory, or the newest point did");
    uint32_t written = 0, last = 0;
    for (uint32_t turn = 1; turn < kTurns; ++turn) {
      const uint32_t at = turn * kTurn * kPage;
      const uint32_t resumed = r.cache.lookup(std::span<const uint32_t>(prompt).first(at + 1), {}).resumeBoundary();
      require(resumed <= at && at - resumed <= kSpacing,
              layout + "turn " + std::to_string(turn) + "'s go-back resumed at token " + std::to_string(resumed));
      if (resumed != at)
        continue;
      require(!last || at - last > kSpacing, layout + "two written points lie within sparse history's spacing");
      last = at;
      ++written;
    }
    require(written == 3 && r.control->slots == 3 && r.states().offloads == 3,
            layout + std::to_string(written) + " history points are on the SSD, " +
                std::to_string(r.states().offloads) + " writes made");
    r.cache.checkInvariants();
  }
}

// At a full quota the history point leaves unwritten, and the idle conversation's only copy stays.
TEST(AHistoryWriteTakesNoPointsOnlyCopy) {
  CacheFixture f({.ssd = true, .states = 1});
  const auto conversation = [&](uint64_t id, uint32_t pages) {
    const auto chain = f.chain(id, pages);
    for (const uint64_t block : chain.second)
      f.Rig::publishTiered(block);
    return chain;
  };
  const auto [idle, idlePoints] = conversation(50, 1);
  f.stateToDisk();
  require(!f.cache.stateResident(idlePoints[0]), "fixture: the idle conversation's point was not written");
  const auto [busy, busyPoints] = conversation(90, 3);
  require(f.freeFromCache({.cls = ClaimClass::Growth}, {.stateBuffers = 1}).gave() &&
              !f.cache.stateResident(busyPoints[0]) && f.cache.stateResident(busyPoints[2]),
          "the claim did not take the history point");
  f.poll();
  require(f.control->slots == 1 && f.resumesAt(idle, 1) && !f.resumesAt(busy, 1),
          "a history write displaced an idle conversation's newest point's only copy");
  f.cache.checkInvariants();
}

// Leaves nothing depends on are dropped; a parent whose child went to disk is written when its turn comes.
TEST(TailsDropAndParentsFollowToDisk) {
  CacheFixture f({.ssd = true});
  require(f.evictStep().gave() && f.tier.demotions == 0 && f.pool.freePageCount() == 1, "a tail was written");
  f.publishTiered(2);
  f.stateToDisk();
  for (uint32_t written = 1; written <= 3; ++written) {
    require(f.evictStep().gave() && f.tier.demotions == written, "a block the disk chain depends on was dropped");
    require(f.land() && f.pool.freePageCount() == 1 + written, "written block did not free its page");
  }
  require(f.cachedPages() == 0 && f.diskBlocks() == 3 && f.tier.slots == 3 && f.states().diskBytes == 100,
          "chain did not move to disk whole");
  const auto lookup = f.lookup(129);
  require(lookup.kvBoundary == 96 && lookup.state, "disk chain did not match up to its state");
}

// Once the state a disk child was written for is gone, both it and its parent go unwritten.
TEST(DiskCopiesNoStateNeedsGoWithTheLeaf) {
  {
    CacheFixture f({.ssd = true});
    f.control->ready = false;
    f.publishTiered(3);
    require(f.stateStep().gave() && f.evictStep().gave() && f.tier.demotions == 1,
            "the leaf under a state being written was not written");
    f.control->success = false;
    f.control->ready = true;
    require(f.land() && f.states().entries == 0 && f.diskBlocks() == 1,
            "the failed state write left its state, or the leaf did not land");
    f.begin(2, 2 * kPage);
    require(f.tier.demotions == 1 && f.tier.slots == 0 && f.diskBlocks() == 0,
            "a leaf was written for a disk child no state needs");
    f.cache.endRequest(2);
  }
  // The quota holds one page, so the parent's demotion replaces the oldest sole copy: the child, and the state on it.
  CacheFixture f({.ssd = true, .slots = 1});
  f.publishTiered(3);
  f.stateToDisk();
  f.demoteLeaves();
  require(f.evictStep().gave() && f.tier.demotions == 1 && f.tier.slots == 0 && f.pool.freePageCount() == 2 &&
              f.states().entries == 0,
          "a leaf was written after making room took the state it was written for");
}

// A demotion the busy tier refuses keeps its leaf while transfers will free room, else the leaf goes.
TEST(RefusedDemotionKeepsTheLeafWhileTransfersLand) {
  CacheFixture f({.ssd = true, .transfers = 1});
  f.publishTiered(3);
  f.stateToDisk();
  // One demotion is all the tier takes at a time. The written leaf's parent is no leaf while its page is resident, so
  // the pass has nothing to give and says so: wait for the transfer.
  require(f.evictStep().gave() && f.tier.demotions == 1 && f.tier.inFlight() == 1, "the first leaf was not written");
  const FreeResult busy = f.evictStep();
  require(!busy.gave() && busy.outcome == FreeOutcome::Pending && f.tier.demotions == 1 && f.cachedPages() == 4,
          "a leaf was dropped or the wait was not reported while the tier was busy");
  f.cache.beginRequest(2);
  require(f.admitTokens(2, 32).ledger == FreeOutcome::Pending, "a request was failed while a transfer was landing");
  f.cache.endRequest(2);
  f.land();
  require(f.evictStep().gave() && f.tier.demotions == 2, "the leaf was not written once the tier had room");
}

TEST(UnusableTierDropsTheLeafInstead) {
  CacheFixture f({.ssd = true, .transfers = 0});
  f.publishTiered(3);
  f.stateToDisk();
  // Nothing is in flight and nothing ever makes room, so the leaf and its disk copy go.
  require(f.evictStep().gave() && f.tier.demotions == 0 && f.cachedPages() == 3 &&
              f.cache.snapshot().kvTier.demotionsRefused == 1,
          "an unusable tier parked the leaf instead of dropping it");
  f.begin(2, 32);

  // It stays while a lookup uses the subtree, then goes with it once the tier takes no writes.
  CacheFixture deep({.ssd = true});
  deep.publishTiered(3);
  deep.stateToDisk();
  deep.demoteLeaves();
  deep.tier.writableFile = false;
  {
    const auto held = deep.lookup(129);
    require(held.state && !deep.evictStep().gave() && deep.cachedPages() == 3 && deep.diskBlocks() == 1,
            "a leaf was dropped under a disk subtree a lookup holds");
  }
  require(deep.evictStep().gave() && deep.cachedPages() == 2 && deep.diskBlocks() == 0 && deep.states().entries == 0,
          "an unwritable tier kept the leaf and its disk subtree");
  deep.begin(2, 64);
}

// While the write budget is spent states go unwritten, as without a tier; once it refilled they are written.
TEST(SpentWriteBudgetWritesNoState) {
  test::WriteBudget writes;
  writes.spend();
  for (const bool used : {false, true}) {
    CacheFixture f({.ssd = true, .budget = writes.budget});
    f.control->writeBudget = writes.budget;
    std::optional<StateUse> use;
    if (used)
      use.emplace(f.cache.useState(f.blocks[3]));
    f.publishTiered(3);
    require(f.reclaimStateBytes() == 100 && !f.cache.pollTransfers() && f.control->slots == 0 && !f.states().entries,
            "a state was written, or kept, while the write budget was spent");
    if (used)
      continue;
    writes.refill();
    f.publishTiered(3);
    f.stateToDisk();
    require(f.control->slots == 1, "a state was not written once the write budget had refilled");
    writes.spend();
  }
}

// A leaf that a state on the SSD needs then goes with that state, unwritten.
TEST(SpentWriteBudgetKeepsToMemory) {
  test::WriteBudget writes;
  CacheFixture f({.ssd = true, .budget = writes.budget});
  f.control->writeBudget = writes.budget;
  f.publishTiered(3);
  f.stateToDisk();
  writes.spend();
  const int64_t spent = writes.budget->writeBudgetBytes();
  while (f.evictStep().gave())
    f.poll();
  require(!f.tier.demotions && !f.diskBlocks() && !f.states().entries && f.control->slots == 0 &&
              !f.lookup(129).state && f.cache.snapshot().kvTier.writesGated == DiskWritesGate::Budget,
          "a page was written while the write budget was spent, or the state outlived its chain");
  require(spent < 0 && writes.budget->writeBudgetBytes() == spent, "the cache drew on a spent write budget");
}

// A recovery point goes before an idle conversation's newest state, which would be lost.
TEST(ASpentWriteBudgetOrdersRecoveryPointsAsNoTierDoes) {
  for (const bool ssd : {false, true}) {
    test::WriteBudget writes;
    writes.spend();
    Rig r({.pages = 8, .ssd = ssd, .budget = ssd ? writes.budget : nullptr});
    r.control->writeBudget = writes.budget;
    const uint64_t idle = r.conversation(1, 2, r.tiered());
    r.start(2, promptOf(5000, 2), 2);
    r.checkpoint(r.blockAt(2, 2), r.tiered());
    require(r.freeFromCache(test::kInServiceGrowth, {.stateBuffers = 1}).gave() && r.states().entries == 1 &&
                r.control->slots == 0,
            "fixture: the claim did not take one state, unwritten");
    require(r.resident(idle),
            std::string(ssd ? "with the write budget spent" : "with no tier") +
                ", a claim took an idle conversation's newest state before the running lane's recovery point");
    r.cache.checkInvariants();
    r.cache.endRequest(2);
  }
}

// Nothing the tier holds is given up for it.
TEST(LimitBelowASlotMakesNoRoom) {
  CacheFixture f({.ssd = true, .quota = uint64_t{1} << 30});
  f.publishTiered(3);
  f.stateToDisk();
  f.demoteLeaves();
  f.budget->setLimitBytes(f.tier.slotBytes() - 1);
  static_cast<void>(f.evictStep());
  require(f.tier.demotions == 1 && !f.diskBlocks() && !f.lookup(129).state,
          "a limit below a slot wrote a page, or kept a leaf no write can take");
  f.cache.checkInvariants();
}

TEST(ParentGoesWithItsDiskChildrenWhenNoWriteCanStart) {
  CacheFixture f({.ssd = true, .quota = kAmple});
  f.publishTiered(3);
  f.stateToDisk();
  f.demoteLeaves();
  f.tier.transferLimit = 0;
  f.begin(2, 64);
  require(f.tier.demotions == 1 && !f.diskBlocks() && !f.lookup(129).state,
          "the parent of a disk block stayed with no write to wait for, or went without its subtree");
  f.cache.checkInvariants();
}

// While one state write is in flight no claim takes the next state from RAM, whatever it reaches.
TEST(SecondStateWaitsForTheWrite) {
  CacheFixture f;
  f.control->ready = false;
  f.publishUsed(0);
  f.publishUsed(3);
  require(f.reclaimStateBytes() == 100, "first state was not written");
  auto stats = f.states();
  require(stats.entries == 2 && stats.bytes == 100 && stats.diskBytes == 100 && stats.offloads == 1 && f.resident(3),
          "first write did not free its RAM alone");
  require(!f.evictStep().gave() && !f.stateStep(ReclaimClass::InUse).gave(),
          "a state was dropped or a leaf under one was taken while a write was in flight");
  stats = f.states();
  require(stats.entries == 2 && stats.bytes == 100 && stats.evictions == 0, "the waiting state did not stay");
  f.control->ready = true;
  require(f.cache.pollTransfers() && f.lookup(33).resumeBoundary() == 32 && f.reclaimStateBytes() == 100,
          "the waiting state was not written after the first landed");
  stats = f.states();
  require(stats.entries == 2 && stats.bytes == 0 && stats.diskBytes == 200 && stats.offloads == 2 &&
              f.control->slots == 2,
          "second write did not land beside the first");
}

// A checkpoint whose write waits for the slot holds nothing else back: KV and ordinary states behind it go meanwhile.
TEST(WaitingCheckpointHoldsBackNothingElse) {
  CacheFixture f;
  f.control->ready = false;
  f.publishTiered(0);
  require(f.stateStep().gave(), "first state was not written");
  f.publish(2);
  f.checkpoint(1, f.tiered());
  // The idle tail goes first, then the ordinary state, which cannot be written, then its leaf.
  require(f.evictStep().gave() && f.cachedPages() == 3, "the waiting checkpoint held back an idle KV tail");
  require(f.reclaimStateBytes() == 100 && f.states().entries == 2,
          "the waiting checkpoint held back an ordinary state");
  require(f.evictStep().gave() && f.cachedPages() == 2, "the waiting checkpoint held back the leaf a state left");
  const FreeResult waiting = f.evictStep();
  auto stats = f.states();
  require(!waiting.gave() && (waiting.outcome == FreeOutcome::Pending) && stats.bytes == 100 &&
              stats.checkpointEntries == 1 && stats.checkpointEvictions == 0,
          "the checkpoint did not wait for the write in flight");
  f.control->ready = true;
  require(f.cache.pollTransfers() && f.reclaimStateBytes() == 100,
          "the checkpoint was not written after the first landed");
  stats = f.states();
  require(stats.offloads == 2 && stats.bytes == 0 && stats.checkpointEntries == 1 && f.control->slots == 2,
          "the checkpoint did not land beside the first write");
}

// A refusal ends the scan, as a full tier refuses every leaf alike: one attempt costs one refusal.
TEST(FullTierStopsTheScan) {
  Prefixes p({.ssd = true, .quota = kAmple, .states = 4}, false);
  for (uint64_t block : p.blocks) {
    p.publishTiered(block);
    p.stateToDisk();
  }
  // One transfer at a time: the first leaf takes it and the request waits for that page rather than evicting more.
  p.tier.transferLimit = 1;
  p.cache.beginRequest(9);
  require(p.admitTokens(9, 32).ledger == FreeOutcome::Pending && p.tier.demotions == 1 && p.cachedPages() == 4,
          "the first leaf was not written, or a leaf was dropped");
  // A larger shortfall meets a tier that the transfer in flight fills: the scan asks once and waits.
  require(p.admitTokens(9, 64).ledger == FreeOutcome::Pending && p.cache.snapshot().kvTier.demotionsRefused == 1 &&
              p.cachedPages() == 4,
          "a full tier was asked once per leaf, or a leaf was dropped");
  require(p.land() && p.admitTokens(9, 32).granted(), "the page did not return");
}

// Restores in flight return no page: a shortfall they hold every page of is denied.
TEST(RestoresInFlightReturnNothingToAShortfall) {
  CacheFixture f({.ssd = true});
  f.publishTiered(3);
  f.stateToDisk();
  f.demoteLeaves();
  f.restore(2, f.lookup(129));
  require(f.pool.freePageCount() == 0, "restore did not take the free page");
  f.cache.beginRequest(3);
  require(f.admitTokens(3, 32).ledger == FreeOutcome::Short,
          "a shortfall during a restore waited for what the restore returns");
  require(f.land() && f.admitTokens(3, 32).ledger == FreeOutcome::Short,
          "pages held by an active request were not exhausted");
  f.cache.endRequest(2);
  require(f.admitTokens(3, 32).granted() && f.tier.demotions == 1,
          "the restored leaf did not give up its page for nothing");
}

// Pages already on their way back make a request wait instead of the cache demoting more than it needs.
TEST(PendingPagesGateAllocation) {
  CacheFixture f({.ssd = true, .quota = kAmple});
  f.publishTiered(3);
  f.cache.beginRequest(2);
  require(f.admitTokens(2, 32).ledger == FreeOutcome::Pending && f.tier.demotions == 1 && f.cachedPages() == 4 &&
              f.cache.snapshot().kvTier.pendingPages == 1,
          "allocation evicted past the page on its way back");
  require(f.admitTokens(2, 32).ledger == FreeOutcome::Pending && f.tier.demotions == 1,
          "a retry before the copy landed demoted more");
  require(f.land() && f.admitTokens(2, 32).granted() && f.cache.pageTable(2).pages.size() == 1 && f.cachedPages() == 3,
          "pages did not return to the waiting request");
}

// A failed demotion leaves the block in RAM without a copy; a failed restore removes it and its state.
TEST(TransferFailures) {
  CacheFixture f({.ssd = true});
  f.publishTiered(3);
  f.stateToDisk();
  require(f.evictStep().gave() && f.tier.demotions == 1 && f.land(false), "failed write was not consumed");
  const auto failed = f.cache.snapshot().kvTier;
  require(failed.demotionFailures == 1 && failed.pendingPages == 0 && failed.diskBlocks == 0 && f.cachedPages() == 4 &&
              f.tier.slots == 0 && f.states().diskBytes == 100,
          "failed write lost the page, kept the slot, or touched the state");
  f.demoteLeaves();
  {
    const auto lookup = f.lookup(129);
    f.restore(2, lookup);
    require(f.land(false) && f.restoring(2) == KvRestoreStatus::Failed &&
                f.cache.snapshot().kvTier.restoreFailures == 1,
            "failed read was not reported to the request");
  }
  f.cache.endRequest(2);
  require(f.lookup(129).kvBoundary == 96 && f.pool.freePageCount() == 1 && f.cachedPages() == 3 &&
              f.diskBlocks() == 0 && f.states().entries == 0 && f.tier.slots == 0,
          "poisoned block or its state survived its last user");
}

// Nothing below a block whose read failed matches any more; it leaves once the request lets go.
TEST(FailedRestoreDropsTheBlocksBelow) {
  Rig r({.pages = 9, .runway = 8, .budgetPages = 8, .ssd = true});
  // Two prompts share three blocks and part at the fourth, which holds a state in each.
  const std::vector<uint32_t> prompt = promptOf(1000, 4);
  std::vector<uint32_t> sibling = prompt;
  std::iota(sibling.begin() + 3 * kPage, sibling.end(), 2000);
  r.cachePrompt(1, prompt, {}, r.tiered());
  r.stateToDisk();
  r.cachePrompt(2, sibling, {}, r.tiered());
  r.stateToDisk();
  // Both fourth blocks go to disk, then the third block they share.
  r.demoteLeaves(3);
  // The shared block's read fails and the fault closes the tier; the read queued behind it still lands.
  r.tier.transferLimit = 1;
  r.resume(3, prompt, 4);
  require(r.tier.restores == 1, "restore was denied");
  r.land(false);
  r.tier.writableFile = false;
  require(r.land() && r.tier.restores == 2 && r.restoring(3) == KvRestoreStatus::Failed,
          "the failed read was not reported");
  r.cache.endRequest(3);
  require(r.cachedPages() == 2 && r.diskBlocks() == 0 && r.states().entries == 0 && r.tier.slots == 0 &&
              r.control->slots == 0,
          "the blocks below a failed read or their states outlived the request");
  require(r.cache.lookup(prompt, {}).kvBoundary == 64, "the surviving prefix did not match");
  r.begin(4, 8 * kPage);
}

// A busy tier gives up no disk copy for a demotion that cannot start yet.
TEST(BusyTierPreservesDiskVictim) {
  for (const bool restored : {false, true}) {
    Rig r({.pages = 4, .ssd = true, .slots = 2, .transfers = 1, .states = 4});
    const std::vector<uint32_t> oldest = promptOf(1000, 1);
    r.cachePrompt(1, oldest, {}, r.tiered());
    r.stateToDisk();
    for (uint64_t id = 2; id <= 4; ++id) {
      r.cachePrompt(id, promptOf(1000 * static_cast<uint32_t>(id), 1), {}, r.tiered());
      r.stateToDisk();
    }
    r.demoteLeaves();
    if (restored) {
      r.resume(9, oldest, 1);
      r.land();
      r.cache.endRequest(9);
      // The restored prefix keeps its disk copy: its page goes first, at once, writing nothing.
      require(r.evictStep().gave() && r.tier.demotions == 1,
              "the restored prefix did not give its page before a write");
    }
    require(r.evictStep().gave() && r.tier.slots == 2, "second demotion did not fill quota");
    require(!r.evictStep().gave() && r.tier.slots == 2 && r.diskBlocks() == 2 &&
                r.cache.lookup(oldest, {}).kvBoundary == kPage,
            "busy tier did not wait, or discarded a disk prefix without starting a write");
    require(r.land() && r.evictStep().gave() && r.tier.demotions == 3,
            "disk replacement did not resume once the tier had room");
  }
}

// A lookup touches the resident boundary of a chain on disk, so its restore's reclaim takes an older leaf.
TEST(LookupKeepsADiskChainsResidentBoundaryWarm) {
  Rig r({.pages = 4, .runway = 4, .ssd = true});
  const std::vector<uint32_t> chain = promptOf(1000, 2);
  r.cachePrompt(1, chain, {}, r.tiered());
  r.stateToDisk();
  r.demoteLeaves();
  // The chain is its resident root and its leaf on disk. A newer chain follows.
  const std::vector<uint32_t> newer = r.chain(2, 1).first;
  require(r.pool.freePageCount() == 2 && r.resumesAt(chain, 2), "fixture geometry changed");
  require(r.evictStep().gave() && r.pool.freePageCount() == 3 && r.tier.demotions == 1 &&
              r.cache.lookup(newer, {}).kvBoundary == 0 && r.resumesAt(chain, 2) && r.diskBlocks() == 1,
          "the reclaim took the chain's resident boundary, not the older leaf alone");
}

// The reclaim that makes room for a restore never takes the resident block the restore extends.
TEST(RestoreKeepsTheBlockItExtends) {
  CacheFixture f({.ssd = true, .quota = kAmple});
  f.publishTiered(3);
  f.stateToDisk();
  f.demoteLeaves(2);
  f.restore(2, f.lookup(129));
  require(f.land() && f.restoring(2) == KvRestoreStatus::None, "first restore did not land");
  f.cache.endRequest(2);
  // The last block gives up its page again; the one before it keeps a disk copy and has only a disk child.
  require(f.evictStep().gave() && f.pool.freePageCount() == 1, "the restored leaf did not drop its page");
  f.begin(3, 32);
  const auto lookup = f.lookup(129);
  f.cache.beginRequest(4);
  // Making room demotes a leaf: the restore waits for its copy and holds no page meanwhile.
  require(f.admitRestore(4, lookup).ledger == FreeOutcome::Pending && f.pages(4).empty(),
          "a restore without a page did not wait for the room being made");
  f.land();
  f.cache.endRequest(3);
  require(f.admitRestore(4, lookup).granted(), "the retried restore was denied");
  require(f.pages(4).size() == 4 && std::ranges::count(f.pages(4), KvCache::noPage) == 0,
          "the restored chain lost a page");
  // Its copies land with the demotion queued before them.
  f.landAll();
  require(f.restoring(4) == KvRestoreStatus::None, "the retried restore did not land");
}

// A state published in RAM while its block's demotion is in flight keeps the block's page.
TEST(DemotionKeepsThePageUnderANewState) {
  CacheFixture f({.ssd = true});
  f.publishTiered(3);
  f.stateToDisk();
  require(f.evictStep().gave() && f.tier.demotions == 1, "the leaf's demotion did not start");
  f.publish(3);
  require(f.land() && f.pool.freePageCount() == 0 && f.states().bytes == 100,
          "the landed demotion dropped the page under a state in RAM");
  const auto lookup = f.lookup(129);
  require(lookup.kvBoundary == 128 && lookup.state && lookup.state->state()->residentBytes() == 100,
          "the prefix under the new state is not resident");
}

TEST(AStateInRamSitsOnAPage) {
  CacheFixture f({.ssd = true});
  f.publishTiered(3);
  f.stateToDisk();
  f.demoteLeaves();
  f.cache.checkInvariants();
  f.publish(3);
  rejects([&] { f.cache.checkInvariants(); }, "a state in RAM sits on a block with a page",
          "a state in RAM on a block without a page passed the cache's invariants");
}

// A state published in RAM on a block another request was restoring keeps its page when that restorer is cancelled.
TEST(CancelledRestoreKeepsThePageUnderANewState) {
  Rig r({.pages = 8, .ssd = true});
  const std::vector<uint32_t> prompt = promptOf(1000, 4);
  r.cachePrompt(1, prompt, {}, r.tiered());
  r.stateToDisk();
  r.demoteLeaves(3);
  // The restore reads the second block; the last two wait for their turn.
  r.tier.transferLimit = 1;
  r.resume(2, prompt, 4);
  require(r.tier.restores == 1, "restore was denied");
  const uint64_t third = r.blockAt(2, 3);
  r.begin(3, 3 * kPage + 1);
  require(test::publishBlocks(r.cache, 3, prompt, 3 * kPage) == third,
          "the prefill did not reach the block being restored");
  r.publishTiered(third);
  r.cache.endRequest(3);
  r.cache.endRequest(2);
  r.landAll();
  require(r.tier.restores == 2 && r.cachedPages() == 3, "the cancelled restore dropped the page under a state in RAM");
  // The state at the tip, used later and deeper on its chain, does not give way to this one's write.
  r.control->capacity = r.control->slots + 1;
  r.stateToDisk();
  const auto lookup = r.cache.lookup(std::span<const uint32_t>(prompt).first(3 * kPage + 1), {});
  require(lookup.kvBoundary == 96 && lookup.state && lookup.state->kvBlock() == third &&
              !lookup.state->state()->residentBytes(),
          "the written state lost its block");
}

TEST(LargeSharedDiskRestore) {
  constexpr uint32_t pages = 4096;
  Rig r({.pages = pages, .runway = pages, .ssd = true, .slots = pages, .transfers = 96});
  const std::vector<uint32_t> prompt(pages * kPage + 1, 17);
  r.cachePrompt(1, prompt, {}, r.tiered());
  r.stateToDisk();
  r.demoteLeaves(pages);
  require(r.pool.freePageCount() == pages && r.tier.demotions == pages, "large prefix was not fully on disk");
  for (uint64_t id = 2; id <= 5; ++id)
    r.resume(id, prompt, pages);
  require(r.tier.restores == r.tier.transferLimit, "shared restore exceeded the transfer window");
  for (uint64_t id = 2; id < 5; ++id)
    r.cache.endRequest(id);
  r.landAll();
  require(r.restoring(5) == KvRestoreStatus::None && r.tier.restores == pages,
          "large shared restore stalled or reread pages after peer cancellation");
  r.cache.endRequest(5);
  const auto stats = r.cache.snapshot();
  require(stats.activeRequests == 0 && stats.stateCache.pinned == 0 && stats.kvTier.pendingPages == 0,
          "large shared restore retained a request, state pin, or transfer");
}

// Restores start root first and stop at the first refusal; each landed transfer starts the next block.
TEST(RefusedRestoresStopAtTheFirstRefusal) {
  Rig r({.pages = 10, .runway = 10, .ssd = true, .slots = 10});
  const std::vector<uint32_t> prompt(10 * kPage + 1, 19);
  r.cachePrompt(1, prompt, {}, r.tiered());
  r.stateToDisk();
  r.demoteLeaves(10);
  r.resume(2, prompt, 10);
  for (int poll = 0; poll < 3; ++poll)
    r.poll();
  require(r.tier.restoreCalls == 2, "the restore, or a poll, asked the tier for more than it takes");
  r.tier.transfers[r.tier.transfers.size() - 2]->ready = true;
  r.poll();
  const Pages chain = r.pages(2);
  require(r.tier.restoreCalls == 3 && std::ranges::equal(r.tier.restoredPages, std::span(chain).first(3)),
          "a landed restore did not start exactly the next block");
  r.landAll();
  require(r.restoring(2) == KvRestoreStatus::None && r.tier.restoredPages == chain,
          "the chain was not restored root first");
}

// Three prompts of three blocks on extents of four pages; the second and third lie across two and end in a state.
struct ExtentFixture : Rig {
  std::array<std::vector<uint32_t>, 3> prompts;
  // Each prompt's last block.
  std::array<uint64_t, 3> lastBlocks{};

  explicit ExtentFixture(uint32_t pages = 16, bool ssd = false)
      : Rig({.pages = pages, .extentPages = 4, .runway = pages, .ssd = ssd}) {
    for (uint32_t prompt = 0; prompt < 3; ++prompt) {
      auto [tokens, blocks] = chain(prompt + 1, 3, true);
      prompts[prompt] = std::move(tokens);
      lastBlocks[prompt] = blocks.back();
      require(this->pages(prompt + 1) == Pages{3 * prompt, 3 * prompt + 1, 3 * prompt + 2},
              "extent fixture pages are not laid out in order");
      if (prompt)
        publish(lastBlocks[prompt]);
      cache.endRequest(prompt + 1);
    }
    std::iota(storage.content.begin(), storage.content.end(), 0);
  }
  // Evicts the first prompt's three leaves, the oldest in the cache.
  void evictFirstPrompt() {
    for (uint32_t leaf = 0; leaf < 3; ++leaf)
      require(evictStep().gave(), "the first prompt's leaf was not evicted");
    require(cachedPages() == 6, "eviction did not take exactly the first prompt");
  }
};

// A reclaim releases an empty extent, then compacts scattered free pages, before it evicts anything.
TEST(CompactionReturnsFreePagesBeforeEvicting) {
  ExtentFixture r;
  r.resume(4, r.prompts[1], 3);
  // A command read the list as it was restored.
  const uint64_t revision = r.cache.cutPageTable(4).revision;
  // Extent 0 keeps the second prompt's first page, 2 the third's last; extent 1 is full, extent 3 empty.
  r.evictFirstPrompt();
  require(r.releaseStep().nowBytes == 400 && r.moves().empty(), "the empty extent was not released as it is");
  require(r.releaseStep().nowBytes == 400 && r.moves() == Moves{{3, 9}} && r.cachedPages() == 6 &&
              r.states().entries == 2 && r.cache.snapshot().pool.pagesAllocated == 8 &&
              r.cache.snapshot().pool.extentCompactions == 1,
          "scattered free pages were not returned before an eviction");
  const PageTableState table = r.cache.pageTable(4);
  require(table.revision == revision + 1 && table.firstChanged == 0 && r.pages(4) == Pages{9, 4, 5} &&
              r.storage.content[9] == 3,
          "the request did not follow its moved page at a new table revision");
  r.cache.endRequest(4);
  r.resume(5, r.prompts[1], 3);
  require(r.pages(5) == Pages{9, 4, 5}, "the cached block did not follow its moved page");
  // The free pages left cover no extent: the next step evicts.
  const FreeResult step = r.releaseStep();
  require(step.stateBuffers && step.nowBytes == 0 && r.states().entries == 1 && r.moves().size() == 1,
          "a step with nothing to gather did not evict");
}

// The extent a step empties stays as the runway when it is the only empty one: progress that returned nothing.
TEST(CompactionLeavesTheRunway) {
  const ClaimSpec host{.cls = ClaimClass::Host};
  ExtentFixture r(12);
  r.evictFirstPrompt();
  // A step of the host's pass, which keeps the runway.
  const FreeResult step = r.takeStep(host, {.bytes = 1});
  const auto kept = [](const Rig &each) {
    const KvPoolSnapshot pool = each.cache.snapshot().pool;
    return each.moves().size() == 1 && pool.pagesAllocated == 12 && pool.reclaimableBytes == 400 &&
           pool.pagesPrefix == 6;
  };
  require(step.gave() && step.nowBytes == 0 && kept(r), "the emptied extent did not stay as the runway");
  // A pass with a target keeps one empty extent and returns the others.
  ExtentFixture spare;
  spare.evictFirstPrompt();
  uint64_t released = spare.cache.releaseEmptyExtents(true);
  while (released < 400) {
    const FreeResult next = spare.takeStep(host, {.bytes = 1});
    require(next.gave(), "the pass made no progress");
    released += next.nowBytes;
  }
  require(released == 400 && kept(spare), "a pass did not keep one runway and return the extent it emptied");
}

// Compaction re-points only the blocks on moved pages, and a block moved twice is found where it went last.
TEST(CompactionFollowsOnlyTheMovedBlocks) {
  ExtentFixture r(16, true);
  require(r.publishToDisk(r.lastBlocks[0]) && r.cache.pollTransfers(), "the first prompt's state was not written");
  {
    // Unfinished requests use the other prompts' states, which go only after the first prompt's leaves.
    const StateUse second = r.cache.useState(r.lastBlocks[1]), third = r.cache.useState(r.lastBlocks[2]);
    // Extent 0 keeps the first two prompts' first blocks, extent 2 the third prompt's last block alone.
    r.demoteLeaves(2);
    require(r.releaseStep().nowBytes == 400 && r.releaseStep().gave() && r.moves() == Moves{{8, 1}},
            "the third prompt's leaf did not move into extent 0");
    // The first prompt's first block goes to disk and the second's upper part goes: extents 0 and 1 hold two pages.
    r.demoteLeaves();
    for (uint32_t victim = 0; victim < 3; ++victim)
      require(r.evictStep().gave(), "the second prompt was not evicted");
    require(r.releaseStep().gave() && r.moves() == Moves{{8, 1}, {1, 4}, {3, 5}} &&
                r.cache.snapshot().pool.extentCompactions == 2,
            "extent 0 was not emptied into extent 1");
  }
  r.resume(4, r.prompts[2], 3);
  require(r.pages(4) == Pages{6, 7, 4} && r.storage.content[4] == 8,
          "the third prompt's leaf is not where it moved last");
  r.cache.endRequest(4);
  // The demoted blocks still have no page: a lookup reads all three from disk.
  r.resume(5, r.prompts[0], 3);
  r.landAll();
  require(r.restoring(5) == KvRestoreStatus::None && r.tier.restores == 3, "a demoted block was given a page");
  r.cache.endRequest(5);
  // Each leaf frees the page it moved to last.
  for (uint64_t cached = r.cachedPages(); cached; cached = r.cachedPages()) {
    const uint32_t free = r.pool.freePageCount();
    require(r.evictStep().gave() && r.pool.freePageCount() - free == cached - r.cachedPages(),
            "a moved block did not free the page it moved to last");
  }
}

// A page a restore reads into stays: its extent is passed over though it has the fewest pages.
TEST(CompactionLeavesAPageBeingRestored) {
  Rig r({.pages = 16, .extentPages = 4, .runway = 16, .ssd = true});
  std::iota(r.storage.content.begin(), r.storage.content.end(), 0);
  // One block whose state and page both go to disk.
  const std::vector<uint32_t> onDisk = promptOf(1000, 1);
  r.cachePrompt(1, onDisk, {}, r.tiered());
  r.stateToDisk();
  r.demoteLeaves();
  // Three plain blocks on pages 0 to 2, and the restore takes extent 0's last page and stays in flight.
  r.chain(2, 3);
  r.resume(3, onDisk, 1);
  require(r.pages(3) == Pages{3} && r.tier.restores == 1 && r.restoring(3) == KvRestoreStatus::Pending,
          "the restore did not start on extent 0's last page");
  // Three blocks on pages 4 to 6 under a state in RAM.
  const std::vector<uint32_t> kept = promptOf(5000, 3);
  r.cachePrompt(4, kept);
  // The plain leaves go: extent 0 keeps only the page being read into.
  for (uint32_t leaf = 0; leaf < 3; ++leaf)
    require(r.evictStep().gave(), "plain leaf was not evicted");
  require(r.releaseStep().nowBytes == 400 && r.releaseStep().nowBytes == 400 && r.moves().empty(),
          "the empty extents were not released first");
  require(r.releaseStep().nowBytes == 400 && r.moves() == Moves{{4, 0}, {5, 1}, {6, 2}} && r.pages(3) == Pages{3},
          "compaction moved a page a restore reads into");
  require(r.land() && r.restoring(3) == KvRestoreStatus::None, "the restore did not land on its page");
  r.cache.endRequest(3);
  r.resume(5, kept, 3);
  require(r.pages(5) == Pages{0, 1, 2} && r.storage.content[0] == 4 && r.storage.content[1] == 5 &&
              r.storage.content[2] == 6,
          "the kept prompt's blocks did not follow their pages");
}

// So does a page being written to disk: its extent is passed over, and the pages of the chain above it move next to it.
TEST(CompactionLeavesAPageBeingDemoted) {
  Rig r({.pages = 16, .extentPages = 4, .runway = 16, .ssd = true});
  std::iota(r.storage.content.begin(), r.storage.content.end(), 0);
  // One plain block on page 0, then four blocks on pages 1 to 4 whose state is on disk.
  r.chain(1, 1);
  const std::vector<uint32_t> chained = promptOf(5000, 4);
  r.cachePrompt(2, chained, {}, r.tiered());
  r.stateToDisk();
  // The plain block goes, then the chain's leaf starts to be written.
  require(r.evictStep().gave() && r.evictStep().gave() && r.tier.demotions == 1 && r.cachedPages() == 4,
          "the chain's leaf did not start its demotion");
  require(r.releaseStep().nowBytes == 400 && r.releaseStep().nowBytes == 400 && r.moves().empty(),
          "the empty extents were not released first");
  require(r.releaseStep().nowBytes == 400 && r.moves() == Moves{{1, 5}, {2, 6}, {3, 7}},
          "compaction moved a page being written to disk");
  require(r.land() && r.cache.snapshot().pool.pagesFree == 1, "the demotion did not land and free its page");
  r.resume(3, chained, 4);
  require(r.pages(3) == Pages{5, 6, 7, 4} && r.storage.content[5] == 1 && r.storage.content[6] == 2 &&
              r.storage.content[7] == 3,
          "the chain's blocks did not follow their pages");
}

// A state an unfinished request uses goes after every other state and leaf, and still goes once none is left.
TEST(StateInUseGoesLast) {
  CacheFixture f;
  f.publish(0);
  StateUse use = f.cache.useState(f.blocks[0]);
  f.publish(1);
  // The lookup makes the chain's leaf and the other state newer.
  require(f.lookup(129).resumeBoundary() == 64 && f.states().inUse == 1, "the state was not marked in use");
  while (f.cachedPages() > 1) {
    require(f.evictStep().gave() && f.resident(0), "the state in use left before the other state and KV");
  }
  require(f.states().entries == 1, "the other state survived");
  const FreeResult last = f.evictStep();
  const auto snapshot = f.states();
  require(last.gave() && snapshot.entries == 0 && snapshot.inUse == 1 && snapshot.inUseEvictions == 1,
          "the last state in use could not be reclaimed");
  use.reset();
  require(f.states().inUse == 0, "the mark outlived its handle");
}

// The KV a state in use restores through goes with that state, after ordinary states and KV.
TEST(KvAStateInUseNeedsGoesLast) {
  Rig r({.pages = 7, .runway = 6, .budgetPages = 6, .ssd = true});
  const std::vector<uint64_t> used = r.chain(1, 2).second;
  StateUse use = r.cache.useState(used[1]);
  r.publishTiered(used[1]);
  require(r.stateStep(ReclaimClass::InUse).gave() && r.cache.pollTransfers() && !r.resident(used[1]),
          "the state in use was not written");
  const std::vector<uint64_t> ordinary = r.chain(2, 2).second;
  r.publish(ordinary[1]);
  require(r.evictStep().gave() && !r.resident(ordinary[1]) && r.tier.demotions == 0,
          "the KV a state in use needs went before an ordinary state");
}

// State-use marks count per block: a mark taken before the publication applies to it, shared marks each hold one, and a
// state published again at a used block is in use again.
TEST(StateUsesAreCountedPerBlock) {
  CacheFixture f({}, true);
  const auto inUse = [&] { return f.states().inUse; };
  // Whether a state claim of the given reach takes the cache's one state.
  const auto takes = [&](ReclaimClass reach) {
    const ClaimSpec claim{.cls = ClaimClass::InService, .reach = reach};
    return f.takeFirst(claim, {.stateBuffers = 1}).outcome == FreeOutcome::Met;
  };
  StateUse early = f.cache.useState(f.blocks[0]);
  f.publish(0);
  StateUse shared = f.cache.useState(f.blocks[0]);
  early.reset();
  require(inUse() == 1 && !takes(ReclaimClass::Ordinary) && f.resident(0),
          "a mark taken before the publication, or a shared one, was lost");
  require(takes(ReclaimClass::InUse) && !f.resident(0),
          "a claim that reaches what is in use did not take the state in use");
  f.publish(0);
  require(inUse() == 1 && !takes(ReclaimClass::Ordinary), "a state published again at a used block was not in use");
  shared.reset();
  require(inUse() == 0 && takes(ReclaimClass::Ordinary), "a released block stayed in use");
}

// KV above a state is in use only while that state is; afterwards its chain goes by recency again.
TEST(KvInUseFollowsItsState) {
  Rig r({.pages = 7, .runway = 6, .budgetPages = 6});
  const std::vector<uint64_t> used = r.chain(1, 2).second;
  r.publish(used[1]);
  StateUse use = r.cache.useState(used[1]);
  require(r.stateStep(ReclaimClass::InUse).gave() && r.states().entries == 0 && r.states().inUseEvictions == 1,
          "the state in use did not go once nothing else was left");
  use.reset();
  const std::vector<uint64_t> ordinary = r.chain(2, 2).second;
  r.publish(ordinary[1]);
  for (uint32_t leaf = 0; leaf < 2; ++leaf)
    require(r.evictStep().gave(), "the cache could not be reclaimed");
  require(r.resident(ordinary[1]) && r.cachedPages() == 2, "the KV of a state that left stayed in use");
}

// A finished request refreshes only its replay point; older points on its chain keep their age.
TEST(EndRequestStampsOnlyTheReplayPoint) {
  CacheFixture f({}, true);
  f.storage.budgetPages = 5;
  f.publish(0);
  const uint64_t other = f.chain(2, 1).second[0];
  f.Rig::publish(other);
  StateUse use = f.cache.useState(f.blocks[2]);
  f.publish(2);
  f.cache.endRequest(1);
  use.reset();
  const auto resident = [&](uint64_t block) { return f.cache.stateResident(block); };
  // Each claim for a state's buffers takes the oldest state.
  require(f.stateStep().gave() && !f.resident(0) && resident(other) && f.resident(2),
          "the finished request's older point did not go first");
  require(f.stateStep().gave() && !resident(other) && f.resident(2),
          "the replay point went before another conversation's older state");
  require(f.stateStep().gave() && f.states().entries == 0, "the replay point did not go last");
}

// The resume point is the newest ordinary publication, never a state in use: growth, which keeps it, takes the older
// ordinary state and its KV and stops there.
TEST(KeepResumePointKeepsTheNewestOrdinaryPublication) {
  const auto shrink = [](CacheFixture &f) {
    const ClaimSpec growth{.cls = ClaimClass::Growth, .timing = NeedTiming::Immediate};
    for (const Need need : {Need{.pages = 1}, Need{.stateBuffers = 1}})
      while (f.freeFromCache(growth, need).gave()) {
      }
  };
  CacheFixture f;
  f.publish(0);
  const StateUse running = f.cache.useState(f.blocks[1]);
  f.publish(1);
  f.publish(2);
  shrink(f);
  require(!f.resident(0) && f.resident(1) && f.resident(2),
          "growth took the resume point or the state in use, or left the older ordinary state");
  // A state in use newer than every ordinary one is not the resume point.
  CacheFixture newer;
  newer.publish(0);
  const StateUse newest = newer.cache.useState(newer.blocks[2]);
  newer.publish(2);
  shrink(newer);
  require(newer.resident(0) && newer.resident(2), "the resume point was the state in use, not the newest ordinary one");
}

// A state in use is reusable: a checkpoint there becomes ordinary, and one published there is ordinary.
TEST(StatesInUseAreOrdinary) {
  CacheFixture f;
  f.checkpoint(1);
  const StateCheckpoint checkpoint = f.cache.checkpointState(f.blocks[1]);
  StateUse use = f.cache.useState(f.blocks[1]);
  require(f.cache.retireCheckpointState(checkpoint) && f.states().entries == 1 && f.states().checkpointEntries == 0,
          "rolling retirement erased a state in use");
  StateUse later = f.cache.useState(f.blocks[2]);
  f.checkpoint(2);
  require(!f.cache.checkpointState(f.blocks[2]) && f.states().checkpointEntries == 0,
          "a checkpoint published at a used block stayed disposable");
}

// A can-wait page claim waits only for landings that cover it; a state write returns no page.
TEST(InUseGoesWhenWhatLandsReturnsNoPage) {
  CacheFixture f;
  f.control->ready = false;
  f.publishTiered(0);
  require(f.stateStep().gave(), "the first state was not written");
  // Only the transfer holds this state back: nothing needs to write it.
  StateUse use = f.cache.useState(f.blocks[1]);
  f.publish(1);
  while (f.evictStep(ReclaimClass::Ordinary).gave()) {
  }
  require(f.resident(1) && f.pool.freePageCount() == 2, "the ordinary class did not stop short of the state in use");
  // Two pages are free; the third has to come from the leaf in use.
  f.cache.beginRequest(2);
  require(f.admitTokens(2, 96).granted() && !f.resident(1) && f.states().inUseEvictions == 1,
          "a request short of pages waited for a transfer that returns no page");
  f.control->ready = true;
  require(f.cache.pollTransfers(), "the state write did not land");
}

// An in-use write gives up in-use copies last; an ordinary write never does.
TEST(DiskReplacementTakesStatesInUseLast) {
  CacheFixture f({}, true);
  // Probes find the copies without refreshing them.
  const auto cached = [&](uint32_t tokens) {
    return f.cache.probe(std::span<const uint32_t>(f.prompt).first(tokens), {}).cachedTokens();
  };
  const auto inUseEvictions = [&] { return f.states().inUseEvictions; };
  StateUse oldest = f.cache.useState(f.blocks[0]);
  f.publishTiered(0);
  require(f.stateStep(ReclaimClass::InUse).gave() && f.cache.pollTransfers(),
          "the oldest state in use was not written");
  f.publishTiered(1);
  require(f.stateStep().gave() && f.cache.pollTransfers() && f.control->slots == 2,
          "the ordinary state was not written");
  // The quota is full: a write in use gives up the ordinary copy.
  StateUse older = f.cache.useState(f.blocks[2]);
  f.publishTiered(2);
  require(f.stateStep(ReclaimClass::InUse).gave() && f.cache.pollTransfers() && cached(65) == 32 && cached(97) == 96 &&
              inUseEvictions() == 0,
          "a write in use replaced a copy in use before an ordinary one");
  f.publishTiered(3);
  require(f.stateStep().gave() && cached(129) == 96 && inUseEvictions() == 0,
          "an ordinary write replaced the only copy of a state in use");
  StateUse newer = f.cache.useState(f.blocks[3]);
  f.publishTiered(3);
  require(f.stateStep(ReclaimClass::InUse).gave() && f.cache.pollTransfers() && cached(33) == 0 && cached(97) == 96 &&
              cached(129) == 128 && inUseEvictions() == 1,
          "the write of a state in use did not replace the oldest copy in use");
}

// A request short of pages takes the KV leaf a state in use needs after a newer leaf nothing in use needs.
TEST(PageShortageTakesLeavesInUseLast) {
  Rig r({.pages = 7, .runway = 6, .budgetPages = 6});
  const auto [usedPrompt, used] = r.chain(1, 2);
  // The older chain's leaf holds the state in use.
  StateUse use = r.cache.useState(used[1]);
  r.publish(used[1]);
  r.chain(2, 2);
  r.cache.beginRequest(3);
  require(r.admitTokens(3, 96).granted() && r.cache.lookup(usedPrompt, {}).resumeBoundary() == 64,
          "a request short of pages took the leaf a state in use needs before a newer one");
}

// A quota holding only in-use copies never keeps in RAM the parent a disk-only state in use restores through.
TEST(KvAStateInUseNeedsNeverPinsMemory) {
  CacheFixture f({.ssd = true, .slots = 1});
  StateUse use = f.cache.useState(f.blocks[3]);
  f.publishTiered(3);
  f.stateToDisk();
  f.demoteLeaves();
  // Block 2 is a leaf the state in use needs; the quota holds only that state's KV copy.
  require(f.evictStep().gave() && f.cachedPages() == 2 && f.states().inUseEvictions == 1,
          "the parent a state in use needs stayed in RAM");
}

// An ordinary leaf's write never displaces the copies a state in use needs, even older ones.
TEST(OrdinaryDemotionKeepsCopiesInUse) {
  Rig r({.pages = 7, .runway = 6, .budgetPages = 6, .ssd = true, .slots = 3});
  const auto settle = [&](const char *message) {
    require(r.evictStep().gave(), message);
    r.land();
  };
  // The older chain goes to disk whole: its state in use, then its KV.
  const auto [usedPrompt, used] = r.chain(1, 2);
  StateUse use = r.cache.useState(used[1]);
  r.publishTiered(used[1]);
  for (uint32_t step = 0; step < 3; ++step)
    settle("the chain in use did not go to disk");
  // The newer chain's tail and its ordinary state follow; the quota is full.
  const auto [ordinaryPrompt, ordinary] = r.chain(2, 3);
  r.publishTiered(ordinary[2]);
  for (uint32_t step = 0; step < 2; ++step)
    settle("the ordinary tail did not go to disk");
  require(r.tier.slots == 3 && r.cachedPages() == 2, "fixture did not fill the quota");
  // The tail's parent cannot be written without displacing a copy, and only copies in use could go.
  {
    const CacheLookup held = r.cache.lookup(ordinaryPrompt, {});
    require(held.state && !r.evictStep().gave() && r.states().inUseEvictions == 0,
            "an ordinary leaf's write displaced a copy in use");
  }
  require(r.evictStep().gave() && r.cachedPages() == 1 && r.tier.slots == 2 && r.states().entries == 1 &&
              r.states().inUseEvictions == 0,
          "an ordinary leaf's write displaced the copies a state in use needs");
  require(r.cache.probe(usedPrompt, {}).cachedTokens() == 64, "the state in use lost the KV it restores through");
}

// KV no state restores through saves no prefill: a dead tail goes before an older conversation's state.
TEST(DeadKvGoesBeforeOlderStates) {
  Rig r({.pages = 6, .runway = 6});
  const std::vector<uint64_t> older = r.chain(1, 2).second;
  r.publish(older[1]);
  const std::vector<uint64_t> newer = r.chain(2, 3).second;
  r.publish(newer[1]);
  require(r.evictStep().gave() && r.cachedPages() == 4 && r.resident(older[1]) && r.resident(newer[1]),
          "an older state went before a newer conversation's dead KV");
}

// A leaf with a disk copy still gives its page, before a newer state.
TEST(PendingDemotionLeavesOtherKvOpen) {
  Rig r({.pages = 8, .ssd = true, .transfers = 1, .states = 3});
  // Three one-page chains whose states only the disk holds: each leaf needs a demotion to go.
  std::vector<uint32_t> oldest;
  for (uint64_t id = 1; id <= 3; ++id) {
    const auto [prompt, blocks] = r.chain(id, 1);
    r.publishTiered(blocks[0]);
    r.stateToDisk();
    if (id == 1)
      oldest = prompt;
  }
  // The oldest leaf, held by a lookup, keeps its page beside its copy; the next one's demotion stays in flight.
  require(r.evictStep().gave(), "a demotion did not start");
  {
    const CacheLookup held = r.cache.lookup(oldest, {});
    r.land();
    require(r.evictStep().gave() && !r.tier.canDemote(WriteClass::Reclaim),
            "the second demotion did not fill the tier");
  }
  const uint64_t state = r.conversation(4, 1, ram());
  const CacheSnapshot before = r.cache.snapshot();
  require(r.evictStep().gave(), "nothing was reclaimed while a demotion had to wait");
  require(r.cachedPages() == before.pool.pagesPrefix - 1 && r.diskBlocks() == before.kvTier.diskBlocks &&
              r.cache.lookup(oldest, {}).kvBoundary == kPage && r.resident(state) &&
              r.cache.snapshot().kvTier.demotionsRefused == before.kvTier.demotionsRefused,
          "a demotion that had to wait closed the KV whose page frees at once");
}

// A failed copy of a state in use is not counted as an eviction of a state in use.
TEST(InUseEvictionsCountChoices) {
  CacheFixture f;
  StateUse use = f.cache.useState(f.blocks[1]);
  f.publish(1);
  const auto state = f.lookup(65).state->state();
  f.cache.discardState(f.blocks[1], state.get());
  require(!f.lookup(65).state && f.states().inUseEvictions == 0,
          "a failed copy counted as an eviction of a state in use");
}

// While the host refuses growth only what frees pages goes: leaves oldest first, a state only with its leaf.
TEST(PageReuseTakesKvBeforeStates) {
  Rig r({.pages = 8});
  // Two chains whose leaves hold states only the disk holds, so neither is dead KV.
  std::array<std::vector<uint64_t>, 2> chains;
  std::array<std::vector<uint32_t>, 2> prompts;
  for (uint64_t id = 1; id <= 2; ++id) {
    std::tie(prompts[id - 1], chains[id - 1]) = r.chain(id, 2);
    r.publishTiered(chains[id - 1][1]);
    r.stateToDisk();
  }
  // An ordinary state and a checkpoint on the interior blocks, older than both leaves, which the lookups refresh.
  const uint64_t ordinary = chains[0][0], checkpoint = chains[1][0];
  r.publish(ordinary);
  r.checkpoint(checkpoint);
  for (const auto &prompt : prompts)
    static_cast<void>(r.cache.lookup(prompt, {}));
  // Steps of page scans, a refusal the host refused (pages in place).
  const auto scan = [&](const ClaimSpec &claim, uint64_t pages, bool ordinaryStays) {
    return r.takeStep(claim, {.hostRefused = true, .pages = 1}).gave() && r.cachedPages() == pages &&
           r.resident(ordinary) == ordinaryStays && r.resident(checkpoint);
  };
  require(scan(test::kInServiceGrowth, 3, true) && r.states().checkpointEvictions == 0,
          "page reuse took a state before a KV leaf");
  // The first chain's interior block is now its oldest leaf, under the ordinary state, the resume point.
  require(scan({.cls = ClaimClass::Growth, .timing = NeedTiming::Immediate}, 2, true),
          "page reuse that keeps the resume point did not take the next leaf");
  require(scan(test::kInServiceGrowth, 2, false), "page reuse did not take the state on the leaf that goes next");
  require(scan(test::kInServiceGrowth, 1, false), "page reuse did not take the leaf its state left");
}

// A page need's eviction leaves the extent it empties allocated for the next request.
TEST(ReplacementKeepsTheExtentItEmpties) {
  Rig r({.pages = 8, .extentPages = 4, .budgetPages = 4});
  r.chain(1, 1);
  const FreeResult reclaimed = r.evictStep();
  require(reclaimed.gave() && reclaimed.nowBytes == 0 && r.cachedPages() == 0 && r.storage.allocatedPages() == 4 &&
              r.storage.releasedExtents == 0,
          "replacement released the newly reusable extent");
  r.begin(2, 4 * kPage);
  require(r.pool.snapshot().extentAllocations == 1 && r.storage.releasedExtents == 0,
          "replacement allocated the reusable extent again");
  r.cache.endRequest(2);
  require(r.cache.releaseEmptyExtents(false) == 400 && r.storage.allocatedPages() == 0 &&
              r.storage.releasedExtents == 1,
          "releasing the empty extents did not release the reused one");
}

// Requests that spill as their copies land (--kv-spill always), with a page of dense history and one of window.
struct Spilling : Rig {
  explicit Spilling(CacheSpillPolicy policy = {1, 1, true}, uint32_t slots = 64)
      : Rig({.pages = 1024,
             .extentPages = 4,
             .runway = 4,
             .ssd = true,
             .transfers = 1024,
             .quota = uint64_t{slots} * 100,
             .spill = policy}) {
    require(cache.spillWritten(SpilledExtents::KeepRunway).granted() && pool.freePageCount(kv::PageForm::Index) == 4,
            "the cache did not allocate the Index runway");
  }

  // Publishes `pages` pages of the prompt; the request holds one token more.
  void start(uint64_t id, std::span<const uint32_t> tokens, uint32_t pages, KvMode mode = KvMode::Spill) {
    cache.beginRequest(id, mode);
    if (mode == KvMode::Spill)
      require(cache.commitSpill(id, pages), "a Spill request's commitment was refused");
    run(id, tokens, pages);
  }
  // Everything cached leaves RAM: states for their disk copies, written as they go, and KV for its copies.
  void toDisk() {
    while (cache.snapshot().pool.pagesPrefix) {
      const bool took = evictStep().gave();
      const bool landed = cache.pollTransfers();
      require(took || landed, "the cache did not leave RAM");
    }
  }
  uint32_t spillRound() { return test::spillRound(cache, tier); }
  // By page, 1 for one that reads its copy (an Index page), 0 for a Full one.
  [[nodiscard]] std::string spilled(uint64_t id) {
    std::string result;
    for (uint64_t block : test::indexBlocks(cache, id))
      result += block ? '1' : '0';
    return result;
  }
};

// Two writes pin two of five extents; the cache can empty one of the other three, so a lane counts two.
TEST(ReclaimAndReleaseShareMovableExtents) {
  Spilling s({1, 1, false});
  s.start(1, promptOf(1000, 15), 15);
  require(s.cache.writeThrough() == 15, "the lane did not write its pages");
  s.tier.complete();
  s.tier.transfers.front()->ready = s.tier.transfers.back()->ready = false;
  require(s.cache.pollTransfers() && s.tier.inFlight() == 2, "the two writes did not stay in flight");
  s.start(2, promptOf(3000, 4), 4, KvMode::Resident);
  s.cache.endRequest(2);
  const auto extents = [&] {
    const uint32_t clean = s.cache.releasablePages(1, {.takesFrom = [](uint64_t) { return true; }}).clean;
    return s.cache.releaseMoves(clean, false, s.cache.releaseCount({})).extents;
  };
  require(extents() == 2, "the lane counted an extent the cache empties");
  require(s.land() && extents() == 3, "the lane did not count every extent once the writes landed");
  s.cache.endRequest(1);
  s.cache.checkInvariants();
}

// Spill pages past the dense history and window move to the Index form once their copies land.
TEST(SpillMovesLandedPagesToTheIndexForm) {
  Spilling s;
  const std::vector<uint32_t> prompt = promptOf(1000, 6);
  s.start(1, prompt, 6);
  require(s.budget->committedBytes() == 600 && s.cache.spillRoom() == 5800,
          "the commitment did not lock the request's quota");
  require(
      s.cache.writeThrough() == 6 && s.tier.writes.size() == 6 &&
          std::ranges::all_of(s.tier.writes, [](const auto &write) { return write.write == WriteClass::Spill; }) &&
          std::ranges::all_of(s.tier.draws, [](auto draw) { return draw == model::DiskBudget::Draw::Commitment; }) &&
          s.budget->committedBytes() == 0 && s.budget->usedBytes() == 600,
      "the published pages were not written through on the request's commitment");
  require(s.cache.spillWritten(SpilledExtents::KeepRunway).granted() && s.spilled(1) == "0000000",
          "a page spilled before its copy landed");
  require(s.land(), "the writes did not land");
  const uint32_t free = s.pool.freePageCount();
  const uint32_t allocations = s.storage.allocationAttempts;
  require(
      s.cache.spillWritten(SpilledExtents::KeepRunway).granted() && s.spilled(1) == "0111100" &&
          s.pool.freePageCount() == free + 4 && s.pool.freePageCount(kv::PageForm::Index) == 4 &&
          s.storage.allocationAttempts == allocations + 1,
      "the landed pages past the dense history and the window did not spill into the runway, or it was not refilled");
  const KvSpillSnapshot spilled = s.spills();
  require(spilled.spilledPages == 4 && spilled.spilledBytes == 400 && spilled.spillMoves == 4 &&
              spilled.writeThroughPages == 6 && spilled.heldBytes == 600 && spilled.committedBytes == 0 &&
              s.cache.holdsIndexPages(1),
          "spilling did not count what it holds and did");
  std::shared_ptr<const model::KvPageSources> sources = s.cache.cutPageTable(1).sources;
  require(sources && sources->indexPages() == 4 && (*sources)[1].block == s.blockAt(1, 2) && (*sources)[1].copy &&
              !(*sources)[5].indexed() && !(*sources)[0].indexed(),
          "the cut did not name the spilled blocks and their copies");
  s.cache.checkInvariants();
  // The command that read them completed.
  sources.reset();
  s.cache.endRequest(1);
  require(s.spills().heldBytes == 0 && s.spills().spilledPages == 4,
          "the finished request's spilled chain did not stay cached");
  s.cache.checkInvariants();
}

// A Resident writer keeps its own pages of a spilled prefix while another request's restore of it is not done.
TEST(AWriterSharesNoPagesBeingRestored) {
  Spilling s;
  const auto prompt = promptOf(1000, 6);
  s.start(1, prompt, 6);
  s.spillRound();
  s.cache.beginRequest(2, KvMode::Resident);
  s.grow(2, prompt.size());
  s.cache.publishCommittedBlocks(2, prompt, 5 * kPage, {}, 401);
  require(s.cache.holdsIndexPages(1) && !s.cache.holdsIndexPages(2), "the writer took on history reads");
  // What sharing saves adds up over the commands that publish the prefix.
  s.cache.beginRequest(4, KvMode::Resident);
  s.grow(4, prompt.size());
  for (const uint32_t pages : {3, 6})
    s.cache.publishCommittedBlocks(4, prompt, pages * kPage, {}, 400);
  require(s.cache.holdsIndexPages(4), "a prefix published in two commands was not shared");
  s.cache.endRequest(4);
  s.publishTiered(s.blockAt(1, 6));
  s.cache.endRequest(1);
  s.restore(3, s.cache.lookup(prompt, {}));
  require(s.restoring(3) == KvRestoreStatus::Pending &&
              s.cache.publishCommittedBlocks(2, prompt, 6 * kPage, {}, 0) == kPage,
          "a writer took pages another request was restoring");
  s.land();
  s.cache.endRequest(3);
  s.cache.endRequest(2);
  s.cache.checkInvariants();
}

// Nor does it give up a page of its own for one whose only copy cannot be read.
TEST(AWriterSharesNoUnreadablePage) {
  Spilling s;
  const auto prompt = promptOf(1000, 6);
  s.start(1, prompt, 6);
  s.spillRound();
  s.cache.beginRequest(2, KvMode::Resident);
  s.grow(2, prompt.size());
  s.cache.publishCommittedBlocks(2, prompt, 5 * kPage, {}, 401);
  s.cache.poisonCopy(s.blockAt(1, 3));
  s.cache.endRequest(1);
  s.cache.publishCommittedBlocks(2, prompt, 6 * kPage, {}, 0);
  auto sources = s.cache.cutPageTable(2).sources;
  require(sources && (*sources)[1].indexed() && !(*sources)[2].indexed(),
          "a writer took a page whose copy cannot be read, or shared none beside it");
  sources.reset();
  s.cache.endRequest(2);
  s.cache.checkInvariants();
}

// The Full extents a spill empties are released, but for the runway; one that moves nothing releases none.
TEST(SpilledFullExtentsLeaveMemory) {
  for (const SpilledExtents extents : {SpilledExtents::KeepRunway, SpilledExtents::Released}) {
    Spilling s;
    const auto emptyFullExtents = [&] {
      const KvPoolSnapshot pool = s.pool.snapshot();
      return static_cast<uint32_t>((pool.reclaimableBytes - pool.index.reclaimableBytes) /
                                   (s.pool.extentPages() * s.pool.bytesPerPage()));
    };
    const auto fullExtents = [&] {
      const KvPoolSnapshot pool = s.pool.snapshot();
      return (pool.pagesAllocated - pool.index.pagesAllocated) / s.pool.extentPages();
    };
    // Pages 1-12 spill and empty two extents; released, the dense history's page moves beside the window's.
    const std::vector<uint32_t> prompt = promptOf(1000, 14);
    s.start(1, prompt, 14);
    static_cast<void>(s.cache.writeThrough());
    require(s.land() && !emptyFullExtents(), "the writes did not land, or an extent was empty");
    const bool runway = extents == SpilledExtents::KeepRunway;
    require(s.cache.spillWritten(extents).granted() && test::indexBlocks(s.cache, 1)[12] &&
                emptyFullExtents() == runway && fullExtents() == (runway ? 3u : 1u),
            "the Full extents the moves emptied did not go as the caller said");
    // A Resident request's pages, dropped once it ended, empty extents that a spill moving nothing leaves.
    s.start(2, promptOf(5000, 20), 20, KvMode::Resident);
    s.cache.endRequest(2);
    while (s.evictStep(ReclaimClass::Ordinary).gave()) {
    }
    const uint32_t before = emptyFullExtents();
    require(before > 1 && s.cache.spillWritten(extents).granted() && emptyFullExtents() == before,
            "a spill that moved nothing released an extent");
    s.cache.checkInvariants();
    s.cache.endRequest(1);
  }
}

// At the wall spills draw on the Index runway alone; once growth returns held pages spill and it refills.
TEST(SpillAtTheMemoryWall) {
  for (const auto failure : {metal::AllocationFailure::EngineBudget, metal::AllocationFailure::HostPressure}) {
    Spilling s;
    s.storage.growthBlocked = true;
    s.storage.allocationFailure = failure;
    const std::vector<uint32_t> prompt = promptOf(1000, 12);
    const uint32_t allocated = s.storage.allocatedPages();
    // The Full runway holds three pages and the open one. Each page that spills frees the one the next grows into.
    s.start(1, prompt, 3);
    require(s.spillRound() == 3, "the pages were not written through");
    for (uint32_t pages = 4; pages <= 6; ++pages) {
      s.run(1, prompt, pages);
      require(s.spillRound() == 1, "a page was not written through");
    }
    require(s.spilled(1) == "0111100" && s.storage.allocatedPages() == allocated,
            "spilling at the wall allocated, or did not free the pages the request grew into");
    s.run(1, prompt, 7);
    static_cast<void>(s.cache.writeThrough());
    s.land();
    const TokenAdmission refused = s.cache.spillWritten(SpilledExtents::KeepRunway);
    require(refused.failure == TokenAdmissionFailure::Denied && refused.form == kv::PageForm::Index &&
                refused.additionalPages == 1 && refused.allocationFailure == failure && s.spilled(1) == "01111000",
            "a spill past the runway did not ask for an Index extent, or moved its page anyway");
    s.storage.growthBlocked = false;
    require(s.cache.spillWritten(SpilledExtents::KeepRunway).granted() && s.spilled(1) == "01111100" &&
                s.pool.freePageCount(kv::PageForm::Index) >= 4,
            "once growth was admitted the page did not spill, or the runway was not refilled");
    s.storage.growthBlocked = true;
    const uint32_t refilled = s.storage.allocatedPages();
    for (uint32_t pages = 8; pages <= 11; ++pages) {
      s.run(1, prompt, pages);
      s.spillRound();
    }
    require(s.spilled(1) == "011111111100" && s.storage.allocatedPages() == refilled,
            "at the wall once more the request did not spill through the refilled runway");
    s.cache.checkInvariants();
    s.cache.endRequest(1);
  }
}

// A Full shortfall reaches an idle spilled chain's Full pages; its Index leaves go first, oldest first.
TEST(FullReclaimReachesAnIdleSpilledChain) {
  Spilling s;
  const std::vector<uint32_t> prompt = promptOf(1000, 6);
  s.start(1, prompt, 6);
  s.spillRound();
  s.cache.endRequest(1);
  require(s.spills().spilledPages == 4 && s.pool.freePageCount() == 6, "the idle spilled chain was not set up");
  // Nothing grows: the eight Full pages are all there is.
  s.storage.growthBlocked = true;
  s.begin(2, 8 * kPage);
  const CacheSnapshot after = s.cache.snapshot();
  require(after.kvTier.diskBlocks == 6 && s.spills().spilledPages == 0 &&
              s.pool.freePageCount(kv::PageForm::Index) == 8 && s.storage.releasedExtents == 0,
          "the idle chain did not leave RAM for its copies, or a page need released an extent");
  const FreeResult released =
      s.freeFromCache({.cls = ClaimClass::InService}, {.bytes = 4 * s.storage.bytesPerPage(kv::PageForm::Index)});
  require(released.outcome == FreeOutcome::Met && s.storage.releasedExtents == 1 &&
              s.pool.freePageCount(kv::PageForm::Index) == 4,
          "a need of bytes did not take the emptied Index extent first, or its runway went");
  s.cache.checkInvariants();
  s.cache.endRequest(2);
}

// A Full shortfall first releases empty Index extents past the runway.
TEST(FullShortfallReleasesEmptyIndexExtents) {
  Spilling s;
  const std::vector<uint32_t> prompt = promptOf(1000, 10);
  s.start(1, prompt, 10);
  s.spillRound();
  require(s.spills().spilledPages == 8, "two Index extents were not filled");
  s.cache.endRequest(1);
  // Steps for Index pages, which evict the spilled leaves.
  while (s.spills().spilledPages)
    require(s.takeStep(test::kInServiceGrowth, {.pages = 1, .form = kv::PageForm::Index}).gave(),
            "an idle spilled leaf did not go");
  const uint32_t releasedBefore = s.storage.releasedExtents;
  const FreeResult released = s.takeFirst(test::kInServiceGrowth, {.pages = 1});
  require(released.outcome == FreeOutcome::Met && released.nowBytes == 80 &&
              s.storage.releasedExtents - releasedBefore == 2 && s.pool.freePageCount(kv::PageForm::Index) == 4,
          "a Full shortfall did not release the empty Index extents past the runway first");
}

// Under critical pressure the host's pass takes the empty Full extent the next request would start from, never the
// Index runway: a spill's moves land there without an allocation.
TEST(CriticalKeepsTheIndexRunway) {
  Spilling s;
  engine::MemoryLedger ledger;
  ledger.addSource(s.cache);
  // As the host's pass asks: what it finds of all the cache holds, a Full and an Index extent, both empty.
  const ClaimSpec host{.cls = ClaimClass::Host};
  const uint64_t found = ledger.available(host, {.bytes = s.storage.allocatedBytes()}, 0, MemoryPressure::Critical);
  const engine::ClaimId claim = ledger.open(host);
  const FreeResult freed = ledger.free(claim, {.bytes = found}, 0, MemoryPressure::Critical);
  ledger.close(claim);
  require(freed.nowBytes == 4 * s.storage.bytesPerPage(kv::PageForm::Full) &&
              !s.pool.allocatedExtents(kv::PageForm::Full) && s.pool.freePageCount(kv::PageForm::Index) == 4,
          "under critical pressure the host's pass took the Index runway, or kept the empty Full extent");
}

// An Index shortfall empties only Full extents; moving Index pages frees nothing it can grow by.
TEST(IndexShortfallCompactsOnlyFullExtents) {
  Spilling s;
  KvPageAcquisition index = s.pool.acquirePages(5, kv::PageForm::Index);
  require(index.granted() && s.pool.freePageCount(kv::PageForm::Index) == 3,
          "the Index pages did not take a second extent");
  for (uint32_t page : std::span(index.pages).first(3))
    s.pool.releasePage(page, false);
  s.storage.growthBlocked = true;
  const FreeResult reclaimed = s.takeFirst(test::kInServiceGrowth, {.pages = 8, .form = kv::PageForm::Index});
  require(reclaimed.outcome != FreeOutcome::Met && s.storage.copies.empty() && s.pool.snapshot().extentCompactions == 0,
          "an Index shortfall compacted an Index extent");
  for (uint32_t page : std::span(index.pages).last(2))
    s.pool.releasePage(page, false);
}

// Its count must not promise the extents that those pages would fill.
TEST(ANeedInPlaceEmptiesNoExtentOfItsForm) {
  Rig r({.pages = 8, .extentPages = 4});
  r.cache.beginRequest(1);
  require(r.cache.ensureTokens(1, 8 * kPage).granted(), "the prefix's pages were denied");
  r.cache.publishCommittedBlocks(1, promptOf(1000, 8), 8 * kPage, {});
  r.cache.endRequest(1);
  require(r.pool.allocatedExtents(kv::PageForm::Full) == 2 && !r.pool.freePageCount(kv::PageForm::Full),
          "the prefix did not fill two extents");
  MemoryLedger ledger;
  ledger.addSource(r.cache);
  const ClaimId claim = ledger.open(test::kInServiceGrowth);
  const FreeResult freed = ledger.free(claim, {.bytes = 400, .pages = 12, .kv = true}, 0, MemoryPressure::Normal);
  ledger.close(claim);
  MemoryGovernorSnapshot snapshot;
  ledger.fill(snapshot, 0);
  require(freed.outcome == FreeOutcome::Short && !freed.pages && !r.pool.freePageCount(kv::PageForm::Full) &&
              !snapshot.countChecks.overcountedRuns,
          "a need of an extent's bytes and twelve pages, of eight pages in place, freed " +
              std::to_string(freed.pages) + " pages, left " + std::to_string(r.pool.freePageCount(kv::PageForm::Full)) +
              " free, and was overcounted " + std::to_string(snapshot.countChecks.overcountedRuns) + " times");
}

// A page need of a form the cache holds none of gets no eviction offered.
TEST(APageNeedOfAFormTheCacheHoldsNoneOfCountsNothing) {
  Spilling s;
  for (uint64_t id = 1; id <= 3; ++id) {
    s.start(id, promptOf(1000 * static_cast<uint32_t>(id), 4), 4, KvMode::Resident);
    s.cache.endRequest(id);
  }
  require(s.pool.reclaimEmptyExtents(false, 1, kv::PageForm::Index) && !s.pool.allocatedExtents(kv::PageForm::Index),
          "the Index runway stayed");
  const ClaimSpec refill{.cls = ClaimClass::Optional, .timing = NeedTiming::Immediate};
  const VictimQuery query =
      test::query(refill, {.bytes = 40, .hostRefused = true, .pages = 4, .form = kv::PageForm::Index});
  uint32_t evictions = 0;
  for (std::optional<engine::Victim> victim = s.cache.peek(query, nullptr); victim;
       victim = s.cache.peek(query, &*victim))
    evictions += !victim->pages && !victim->bytes;
  require(!evictions, "a page need of a form the cache holds no page of was offered " + std::to_string(evictions) +
                          " units that free none");
  // A Spill request's pages spill into Index extents, and stay cached.
  s.start(4, promptOf(5000, 10), 10);
  s.spillRound();
  s.cache.endRequest(4);
  bool freesIndexPages = false;
  for (std::optional<engine::Victim> victim = s.cache.peek(query, nullptr); victim && !freesIndexPages;
       victim = s.cache.peek(query, &*victim))
    freesIndexPages = victim->pages != 0 && victim->form == kv::PageForm::Index;
  require(freesIndexPages, "cached Index pages were not offered to a page need of their form");
}

// Idle pages a state in use restores through count against the reusable pages of their own form only.
TEST(ReusablePagesCountTheirForm) {
  Spilling s;
  const std::vector<uint32_t> prompt = promptOf(1000, 12);
  s.start(1, prompt, 12);
  while (s.spillRound()) {
  }
  // Memory reclaims until none takes anything: the empty extents go, those compaction empties too.
  while (s.releaseStep().gave()) {
  }
  const uint64_t tip = s.blockAt(1, 12);
  s.publish(tip);
  StateUse use = s.cache.useState(tip);
  s.cache.endRequest(1);
  const uint32_t full = s.pool.reusablePages(kv::PageForm::Full);
  const uint32_t index = s.pool.reusablePages(kv::PageForm::Index);
  require(s.spills().spilledPages == 10 && full < 10 && s.cache.reusablePages(ReclaimClass::Ordinary) == full - 2 &&
              s.cache.reusablePages(ReclaimClass::Ordinary, kv::PageForm::Index) == index - 10 &&
              s.cache.reusablePages(ReclaimClass::InUse, kv::PageForm::Index) == index,
          "the pages a state in use restores through were counted against another form");
}

// Written pages that will spill count as pending for a Full shortfall, so a covered admission waits.
TEST(PendingPagesCountWritesThatSpill) {
  Spilling s;
  const std::vector<uint32_t> prompt = promptOf(1000, 6);
  s.start(1, prompt, 6);
  require(s.cache.writeThrough() == 6 && s.cache.pendingPages(kv::PageForm::Full) == 4 && s.cache.transfersInFlight(),
          "the writes of pages that will spill were not pending");
  // A Resident request on the first three pages keeps two of them Full.
  s.start(2, prompt, 3, KvMode::Resident);
  require(s.cache.pendingPages(kv::PageForm::Full) == 2, "writes of pages a Resident request holds were pending");
  KvPageAcquisition index = s.pool.acquirePages(3, kv::PageForm::Index);
  require(index.granted() && s.cache.pendingPages(kv::PageForm::Full) == 1,
          "more writes were pending than Index pages could take");
  // The pool cannot grow: a page more than the free ones waits for the write that frees one.
  s.storage.growthBlocked = true;
  s.cache.beginRequest(3);
  const uint32_t free = s.pool.freePageCount();
  const TokenAdmission refused = s.cache.ensureTokens(3, (free + 1) * kPage);
  require(!refused.granted() && s.askLedger(refused).outcome == FreeOutcome::Pending,
          "an admission the spilling writes cover did not wait for them");
  for (uint32_t page : index.pages)
    s.pool.releasePage(page, false);
}

// Writes of pages that will not spill free nothing, so a reclaim does not wait for them.
TEST(WritesThatFreeNothingHoldNothingBack) {
  Spilling s;
  s.start(1, promptOf(1000, 2), 2);
  require(s.cache.writeThrough() == 2 && s.cache.pendingPages(kv::PageForm::Full) == 0 && !s.cache.transfersInFlight(),
          "writes that free nothing counted as transfers a reclaim waits for");
  s.start(2, promptOf(5000, 1), 1, KvMode::Resident);
  const uint64_t block = s.blockAt(2, 1);
  StateUse use = s.cache.useState(block);
  s.publish(block);
  s.cache.endRequest(2);
  while (s.cache.stateResident(block) && s.evictStep().gave()) {
  }
  require(!s.cache.stateResident(block), "a state in use waited for writes that free nothing");
}

// A refused allocation waits for spilling writes only for what they and free pages cover; for the rest it reclaims.
TEST(WritesShortOfARefusalHoldNothingBack) {
  Spilling s;
  s.start(1, promptOf(1000, 6), 6);
  s.start(2, promptOf(5000, 2), 2, KvMode::Resident);
  const uint64_t block = s.blockAt(2, 2);
  StateUse use = s.cache.useState(block);
  s.publish(block);
  s.cache.endRequest(2);
  require(s.cache.writeThrough() == 6 && s.cache.pendingPages(kv::PageForm::Full) == 4,
          "the writes of pages that will spill were not pending");
  // The pool cannot grow: a page more than the free ones and those the writes free.
  s.storage.growthBlocked = true;
  s.cache.beginRequest(3);
  const uint64_t tokens = uint64_t{s.pool.freePageCount() + s.cache.pendingPages(kv::PageForm::Full) + 1} * kPage;
  // The ledger takes what is in use for the page the writes do not cover, and waits for them for the rest.
  require(s.admitTokens(3, tokens).ledger == FreeOutcome::Pending && !s.cache.stateResident(block),
          "the claim did not take what is in use for the page the writes through do not cover, or did not wait for "
          "them for the rest");
}

// A memory reclaim still empties and releases an idle chain's extent while a Spill request's writes are in flight.
TEST(MemoryReclaimEmptiesAnExtentBesideWritesThatSpill) {
  Spilling s;
  // Other blocks hold two pages of the Index extent, so only two of the four writes can spill as they land.
  KvPageAcquisition index = s.pool.acquirePages(2, kv::PageForm::Index);
  s.start(1, promptOf(1000, 6), 6);
  // An idle chain on the second extent's last page and the third's first three, whose fourth is free.
  s.start(2, promptOf(5000, 4), 4, KvMode::Resident);
  s.cache.endRequest(2);
  require(index.granted() && s.cache.writeThrough() == 6 && s.cache.pendingPages(kv::PageForm::Full) == 2 &&
              s.pool.freePageCount() == 1 && s.cache.reusablePages(ReclaimClass::Ordinary) == 5,
          "fixture geometry changed");
  // A device need of in-service work within Ordinary, its state buffers counted too (Cache::walkFor).
  const FreeResult reclaimed =
      s.takeFirst({.cls = ClaimClass::InService, .reach = ReclaimClass::Ordinary}, {.bytes = 400, .stateBuffers = 1});
  require(reclaimed.nowBytes == 400 && s.storage.releasedExtents == 1 && s.cache.pendingPages(kv::PageForm::Full) == 2,
          "the reclaim for memory stopped short of the extent an idle chain empties beside writes that spill");
  s.cache.checkInvariants();
  for (uint32_t page : index.pages)
    s.pool.releasePage(page, false);
}

// A Resident request denied growth converts to Spill and waits for its pages, unless the tier or quota refuses.
TEST(ConversionWaitsForItsPagesToSpill) {
  Spilling s;
  const std::vector<uint32_t> prompt = promptOf(1000, 9);
  s.start(1, prompt, 6, KvMode::Resident);
  s.storage.growthBlocked = true;
  const uint64_t tokens = 9 * kPage + 1;
  require(s.cache.ensureTokens(1, tokens).failure == TokenAdmissionFailure::Denied,
          "the fixture's growth was not denied");
  s.tier.writableFile = false;
  require(!s.cache.convertToSpill(1, 4) && s.budget->committedBytes() == 0, "a request converted with a closed tier");
  s.tier.writableFile = true;
  require(!s.cache.convertToSpill(1, 65) && s.budget->committedBytes() == 0, "a request converted past its quota");
  const uint32_t allocations = s.storage.allocationAttempts;
  require(s.cache.convertToSpill(1, 4) && s.budget->committedBytes() == 0 && s.tier.writes.size() == 6 &&
              s.storage.allocationAttempts == allocations,
          "the conversion did not commit and start its writes, or allocated");
  const TokenAdmission converted = s.cache.ensureTokens(1, tokens);
  require(!converted.granted() && s.askLedger(converted).outcome == FreeOutcome::Pending,
          "the converted request did not wait for its pages to spill");
  s.land();
  const TokenAdmission runway = s.cache.spillWritten(SpilledExtents::KeepRunway);
  require(runway.failure == TokenAdmissionFailure::Denied && runway.form == kv::PageForm::Index &&
              s.spills().spilledPages == 4 && s.cache.ensureTokens(1, tokens).granted(),
          "the converted request did not grow into the pages its spill freed");
  s.cache.checkInvariants();
  s.cache.endRequest(1);
  require(s.budget->committedBytes() == 0, "the converted request kept its commitment");
}

// The cache refills the runway, so a conversion at the memory wall waits for its writes instead of being refused.
TEST(ConversionAtTheWallFindsTheRunway) {
  Spilling s;
  s.start(1, promptOf(1000, 6), 6);
  s.spillRound();
  require(s.spills().spilledPages == 4 && s.pool.freePageCount(kv::PageForm::Index) == 4,
          "the runway the first spill took was not refilled");
  s.start(2, promptOf(5000, 5), 4, KvMode::Resident);
  s.storage.growthBlocked = true;
  const uint64_t tokens = 5 * kPage + 1;
  require(s.cache.ensureTokens(2, tokens).failure == TokenAdmissionFailure::Denied,
          "the fixture's growth was not denied");
  require(s.cache.convertToSpill(2, 5) && s.cache.pendingPages(kv::PageForm::Full) == 2,
          "the request that converted at the wall did not start the writes of its pages");
  const TokenAdmission converted = s.cache.ensureTokens(2, tokens);
  require(!converted.granted() && s.askLedger(converted).outcome == FreeOutcome::Pending,
          "the request that converted at the wall did not wait for its pages to spill");
  s.land();
  static_cast<void>(s.cache.spillWritten(SpilledExtents::KeepRunway));
  require(s.spills().spilledPages == 6 && s.cache.ensureTokens(2, tokens).granted(),
          "the converted request's pages did not spill through the runway");
  s.cache.checkInvariants();
  s.cache.endRequest(2);
}

// A Resident request unspills a block only as its only holder with no transfer moving it.
TEST(UnspillOnlyAsTheOnlyHolder) {
  Spilling s;
  const std::vector<uint32_t> prompt = promptOf(1000, 6);
  s.start(1, prompt, 6);
  s.spillRound();
  s.publishTiered(s.blockAt(1, 6));
  s.restore(2, s.cache.lookup(prompt, {}));
  require(s.tier.restores == 0 && s.spilled(2) == "011110" && s.cache.holdsIndexPages(2),
          "a Resident request moved blocks another request holds spilled");
  s.cache.endRequest(2);
  s.cache.endRequest(1);

  s.restore(3, s.cache.lookup(prompt, {}));
  require(s.tier.restores == 4 && s.restoring(3) == KvRestoreStatus::Pending && s.spilled(3) == "000000" &&
              s.spills().unspills == 4,
          "the only holder did not move the spilled blocks back to Full pages and restore them");
  s.land();
  require(s.restoring(3) == KvRestoreStatus::None && s.spills().wholeRestores == 4, "the whole restores did not land");
  s.cache.endRequest(3);

  s.toDisk();
  const uint32_t restores = s.tier.restores;
  auto lookup = s.cache.lookup(prompt, {});
  s.cache.beginRequest(4, KvMode::Spill);
  require(s.cache.commitSpill(4, 0) && s.admitRestore(4, lookup).granted() && s.tier.restores == restores + 6 &&
              s.spilled(4) == "011111",
          "a Spill request did not restore the chain's index past its dense history");
  s.restore(5, s.cache.lookup(prompt, {}));
  require(s.tier.restores == restores + 6 && s.restoring(5) == KvRestoreStatus::Pending && s.spilled(5) == s.spilled(4),
          "a Resident request moved blocks a restore was filling, or did not wait for it");
  s.land();
  require(s.restoring(5) == KvRestoreStatus::None && s.spills().indexRestores == 5, "the index restores did not land");
  s.cache.checkInvariants();
  lookup = {};
}

// An unspill takes free pages only beyond those higher-ranked waiting claims hold.
TEST(AnUnspillLeavesTheHeldFreePages) {
  Spilling s;
  const std::vector<uint32_t> prompt = promptOf(1000, 6);
  s.start(1, prompt, 6);
  s.spillRound();
  s.publishTiered(s.blockAt(1, 6));
  s.cache.endRequest(1);
  CacheLookup lookup = s.cache.lookup(prompt, {});
  s.cache.beginRequest(2);
  const uint32_t free = s.pool.freePageCount(kv::PageForm::Full);
  s.storage.growthBlocked = true;
  require(free >= 4 && s.cache.restoreRequest(2, lookup, {free, 0}).failure == TokenAdmissionFailure::Denied &&
              s.pool.freePageCount(kv::PageForm::Full) == free && s.spills().unspills == 0,
          "a Resident restore moved spilled blocks onto free pages waiting claims hold");
  s.storage.growthBlocked = false;
  require(s.cache.restoreRequest(2, lookup, {}).granted() && s.spills().unspills == 4,
          "the Resident restore did not move the spilled blocks with no page held");
  s.land();
  s.cache.checkInvariants();
  lookup = {};
}

// A writer moves onto a block's page while a write reads it, but keeps its own page while a restore fills it.
TEST(WritersMoveOntoPagesBeingWritten) {
  Spilling s;
  const std::vector<uint32_t> prompt = promptOf(1000, 3);
  s.start(1, prompt, 3);
  require(s.cache.writeThrough() == 3, "the pages were not written through");
  s.begin(2, 3 * kPage + 1);
  require(s.cache.publishCommittedBlocks(2, prompt, 3 * kPage, {}) == 3 * kPage &&
              std::ranges::equal(s.cache.pageTable(2).pages.first(3), s.cache.pageTable(1).pages.first(3)),
          "a writer kept its own pages beside blocks being written");
  s.publishTiered(s.blockAt(2, 3));
  s.cache.endRequest(2);
  s.land();
  s.cache.endRequest(1);
  s.toDisk();
  s.restore(3, s.cache.lookup(prompt, {}));
  require(s.restoring(3) == KvRestoreStatus::Pending, "the chain's restore did not start");
  s.cache.beginRequest(4);
  require(s.admitTokens(4, 3 * kPage + 1).granted() && s.cache.publishCommittedBlocks(4, prompt, 3 * kPage, {}) == 0,
          "a writer moved onto pages a restore was filling");
  s.land();
  s.cache.checkInvariants();
  s.cache.endRequest(4);
}

// Else a persistent tier's next process would take that page for the K/V.
TEST(AFailedRestoresPageIsNeverWritten) {
  for (const bool spills : {false, true}) {
    Spilling s;
    const std::vector<uint32_t> prompt = promptOf(1000, 4);
    s.start(1, prompt, 3);
    require(s.cache.writeThrough() == 3, "the pages were not written through");
    s.publishTiered(s.blockAt(1, 3));
    s.land();
    s.cache.endRequest(1);
    s.toDisk();
    s.restore(2, s.cache.lookup(std::span<const uint32_t>(prompt).first(3 * kPage + 1), {}));
    require(s.restoring(2) == KvRestoreStatus::Pending, "the chain's restore did not start");
    s.start(3, prompt, 3, KvMode::Resident);
    s.cache.endRequest(2);
    s.land(false);
    require(s.cache.snapshot().kvTier.restoreFailures == 3, "the reads did not fail");
    s.run(3, prompt, 4);
    const uint64_t point = s.blockAt(3, 4);
    s.publishTiered(point);
    const size_t before = s.tier.writes.size();
    if (spills) {
      require(s.cache.convertToSpill(3, 4), "the writer did not convert to Spill");
      static_cast<void>(s.cache.writeThrough());
      require(s.tier.writes.size() == before + 1, "a Spill request wrote a page whose restore failed");
    } else {
      require(s.cache.persist(point) == PersistStatus::Unneeded && s.tier.writes.size() == before,
              "a point's copies wrote a page whose restore failed");
    }
    s.cache.checkInvariants();
    s.land();
    s.cache.endRequest(3);
  }
}

// Quota never gives up a copy a running request reads; its slots return once the command's cut goes.
TEST(QuotaGivesUpOnlyCopiesNothingReads) {
  Spilling s({1, 1, true}, 64);
  const std::vector<uint32_t> prompt = promptOf(1000, 5);
  s.start(1, prompt, 5);
  s.spillRound();
  std::optional<PageTableView> command = s.cache.cutPageTable(1);
  s.budget->setLimitBytes(0);
  s.cache.keepDiskLimit();
  require(s.tier.slots == 5 && s.spills().heldBytes == 500, "quota gave up the copies a running request reads");
  s.cache.checkInvariants();
  s.cache.endRequest(1);
  do {
    s.cache.keepDiskLimit();
  } while (s.evictStep(ReclaimClass::Ordinary).gave());
  require(s.diskBlocks() == 0 && s.cachedPages() == 0 && s.tier.slots == 3,
          "quota and reclaim did not give the ended request's blocks up, or the cut lost its copies");
  command.reset();
  require(s.tier.slots == 0 && s.budget->usedBytes() == 0,
          "the slots of the copies the cut named did not return once it went");
  s.cache.checkInvariants();
}

// Quota never gives up the spilled leaf a state in RAM sits on; reclaim drops the state first.
TEST(QuotaKeepsTheSpilledLeafOfAStateInRam) {
  Spilling s;
  s.control->capacity = 0;
  const std::vector<uint32_t> prompt = promptOf(1000, 6);
  s.start(1, prompt, 6);
  s.spillRound();
  const uint64_t leaf = s.blockAt(1, 5);
  s.publishTiered(leaf);
  s.cache.endRequest(1);
  require(s.evictStep(ReclaimClass::Ordinary).gave() && s.cachedPages() == 5,
          "the tail below the state did not leave RAM");
  s.budget->setLimitBytes(0);
  s.cache.keepDiskLimit();
  require(s.tier.slots == 4 && s.resident(leaf) && s.resumesAt(prompt, 5),
          "quota gave up the spilled leaf of a state in RAM");
  require(s.stateStep().gave() && !s.resident(leaf) && s.tier.slots == 4 &&
              s.cache.lookup(prompt, {}).kvBoundary == 5 * kPage,
          "making room for the state's write gave up its own leaf");
  s.cache.keepDiskLimit();
  require(s.tier.slots == 0 && s.cachedPages() == 1, "quota kept the spilled chain once its state was gone");
  s.cache.checkInvariants();
}

// A committed page's slot comes before any cached copy, the spilled chain of a state in RAM included.
TEST(CommittedPagesTakeTheSpilledChainOfAStateInRam) {
  Spilling s({1, 1, true}, 6);
  const std::vector<uint32_t> prompt = promptOf(1000, 6);
  s.start(1, prompt, 6);
  s.spillRound();
  const uint64_t leaf = s.blockAt(1, 5);
  s.publishTiered(leaf);
  s.cache.endRequest(1);
  require(s.evictStep(ReclaimClass::Ordinary).gave() && s.cachedPages() == 5 && s.tier.slots == 6,
          "the tail below the state did not leave RAM");
  const auto resume = std::span<const uint32_t>(prompt).first(5 * kPage + 1);
  s.start(2, promptOf(5000, 2), 2);
  require(s.cache.writeThrough() == 2 && s.cache.stateResident(leaf) &&
              s.cache.lookup(resume, {}).resumeBoundary() == 5 * kPage,
          "the first pages did not take the copies no state in RAM holds first");
  s.run(2, promptOf(5000, 6), 6);
  require(s.cache.writeThrough() == 4 && !s.cache.stateResident(leaf) && s.tier.slots == 6 &&
              s.spills().heldBytes == 600 && s.cache.lookup(resume, {}).kvBoundary == kPage,
          "a committed page did not take the spilled chain of a state in RAM");
  s.land();
  s.cache.checkInvariants();
}

// An unreadable copy poisons its block, which leaves at once with those below; the slots return with the cut.
TEST(UnreadableCopyLeavesBeforeTheCommandThatReadIt) {
  for (const bool poisonFirst : {false, true}) {
    for (const uint32_t page : {1u, 4u}) {
      Spilling s;
      s.start(1, promptOf(1000, 6), 6);
      s.spillRound();
      std::optional<PageTableView> command = s.cache.cutPageTable(1);
      const uint64_t unreadable = s.blockAt(1, page + 1);
      if (poisonFirst)
        s.cache.poisonCopy(unreadable);
      s.cache.endRequest(1);
      if (!poisonFirst)
        s.cache.poisonCopy(unreadable);
      // The spilled pages past it keep their slots until the cut goes.
      require(s.diskBlocks() == page && s.tier.slots == 5,
              "the unreadable block and those below it did not leave, or the cut lost its copies");
      command.reset();
      require(s.tier.slots == page, "the cut's slots did not return once it went");
      s.cache.checkInvariants();
    }
  }
}

// A commitment locks quota until its pages are written; a lower active limit drops the newest commitment first.
TEST(CommitmentsLockQuotaUntilWritten) {
  Spilling s({1, 1, true}, 10);
  const std::vector<uint32_t> cached = promptOf(1000, 4);
  s.start(1, cached, 4);
  s.spillRound();
  s.cache.endRequest(1);
  require(s.tier.slots == 4 && s.budget->committedBytes() == 0, "the cached copies were not set up");

  // A commitment within the room takes no copy; one past it is refused.
  s.cache.beginRequest(2, KvMode::Spill);
  require(s.cache.commitSpill(2, 5) && s.tier.slots == 4 && s.cache.spillRoom() == 500,
          "a commitment within the room gave a copy up");
  s.cache.beginRequest(3, KvMode::Spill);
  require(!s.cache.commitSpill(3, 6) && s.budget->committedBytes() == 500, "a commitment past the room was granted");
  s.cache.endRequest(3);

  // Pages with a copy return their slots; new ones draw them.
  std::vector<uint32_t> longer = promptOf(1000, 6);
  s.run(2, longer, 6);
  require(s.budget->committedBytes() == 100 && s.cache.writeThrough() == 2 && s.budget->committedBytes() == 0 &&
              s.budget->usedBytes() == 600,
          "published pages did not return or draw the commitment");
  s.land();
  s.cache.endRequest(2);

  // Two requests on one new prefix: the second's pages have copies on their way, and its commitment goes back.
  const std::vector<uint32_t> shared = promptOf(5000, 2);
  s.start(4, shared, 2);
  require(s.cache.writeThrough() == 2, "the first request's pages were not written");
  s.start(5, shared, 2);
  require(s.budget->committedBytes() == 0, "two requests on one prefix committed it twice");
  s.land();

  // A falling active limit revokes the newest commitment first.
  s.cache.endRequest(5);
  s.cache.endRequest(4);
  s.cache.beginRequest(6, KvMode::Spill);
  s.cache.beginRequest(7, KvMode::Spill);
  require(s.cache.commitSpill(6, 1) && s.cache.commitSpill(7, 1), "the commitments were refused");
  s.budget->setActiveLimitBytes(100);
  s.cache.keepDiskLimit();
  require(s.budget->committedBytes() == 100 && s.spills().revokedCommitments == 1,
          "the newest commitment was not revoked first");
  s.cache.endRequest(6);
  require(s.budget->committedBytes() == 0, "an ending request kept its commitment");

  // A write that found the volume full pauses write-through.
  s.budget->setActiveLimitBytes(1000);
  s.run(7, promptOf(9000, 1), 1);
  require(s.cache.writeThrough() == 1, "the page was not written");
  s.land(false);
  s.budget->setActiveLimitBytes(s.spills().heldBytes);
  require(s.spills().writeThroughPaused && s.cache.writeThrough() == 0,
          "write-through went on after the volume filled");
  s.budget->setActiveLimitBytes(1000);
  require(s.cache.writeThrough() == 1 && !s.spills().writeThroughPaused && s.spills().writeThroughFailures == 1,
          "write-through did not resume once the limit had room");
  s.land();
  s.cache.checkInvariants();
  s.cache.endRequest(7);
}

// Write-through resumes after a full volume where the blocks requests hold leave a slot, giving a cached copy up.
TEST(WriteThroughResumesBesideCopiesThatFillTheRoom) {
  // Every page stays Full, so that each cached copy is a redundant one.
  Spilling s({8, 1, true}, 10);
  s.start(1, promptOf(5000, 4), 4);
  require(s.cache.writeThrough() == 4, "the cached copies were not written");
  s.land();
  s.cache.endRequest(1);

  // A request whose three pages have copies commits two more, and the first page past them finds the volume full.
  s.start(2, promptOf(1000, 3), 3);
  require(s.cache.writeThrough() == 3, "the request's pages were not written");
  s.land();
  require(s.cache.commitSpill(2, 2), "the request's commitment was refused");
  s.run(2, promptOf(1000, 4), 4);
  require(s.cache.writeThrough() == 1, "the page was not written");
  s.land(false);
  require(s.spills().writeThroughPaused, "a full volume did not pause write-through");

  // Measured again the volume leaves 450 bytes: the commitment goes, and the copies keep within a slot of that.
  s.budget->setLimitBytes(450);
  s.budget->setActiveLimitBytes(450);
  s.cache.keepDiskLimit();
  const KvSpillSnapshot measured = s.spills();
  require(measured.committedBytes == 0 && measured.heldBytes == 300 && s.budget->usedBytes() == 400,
          "the measure did not take the commitment back and cut the copies to the limit");
  require(s.cache.writeThrough() == 1 && !s.spills().writeThroughPaused && s.budget->usedBytes() == 400,
          "write-through stayed paused while the blocks requests hold left a slot of room");
  s.land();
  s.cache.checkInvariants();
  s.cache.endRequest(2);
}

// Else its copies and its commitment pass active KV's limit.
TEST(ACopyWrittenBeforeTheRestoreReturnsItsCommitment) {
  Spilling s;
  const std::vector<uint32_t> prompt = promptOf(1000, 4);
  s.start(1, prompt, 4, KvMode::Resident);
  s.publishTiered(s.blockAt(1, 4));
  s.cache.endRequest(1);
  // The chain's last two blocks leave RAM for copies; the first two stay, without copies.
  for (int step = 0; step < 50 && s.cachedPages() > 2; ++step) {
    static_cast<void>(s.evictStep());
    s.land();
  }
  CacheLookup lookup = s.cache.lookup(prompt, {});
  require(static_cast<bool>(lookup.state), "the chain's state was not found");
  const uint64_t chainEnd = lookup.state->kvBlock();
  const Cache::ChainCopies copies = s.cache.chainCopies(chainEnd);
  require(copies.copied == 2 && copies.unheld == 2, "the chain did not keep two blocks without copies");
  // The limit holds exactly the start's commitment beside the copies it restores.
  const uint32_t pages = 5 - copies.copied;
  s.budget->setActiveLimitBytes(uint64_t{pages + copies.unheld} * 100);
  s.cache.beginRequest(5, KvMode::Spill);
  require(s.cache.commitSpill(5, pages, copies), "the commitment was refused");
  static_cast<void>(s.evictStep());
  require(s.cache.chainCopies(chainEnd).copied == 3, "the reclaim did not write a block of the chain");
  require(s.admitRestore(5, lookup).granted(), "the restore was refused");
  const auto withinLimit = [&] {
    const KvSpillSnapshot snapshot = s.spills();
    return snapshot.heldBytes == 300 && snapshot.committedBytes == 200 &&
           snapshot.heldBytes + snapshot.committedBytes <= snapshot.activeLimitBytes;
  };
  require(withinLimit(), "the commitment still counted a page whose copy the restore holds");
  s.land();
  require(withinLimit(), "active KV passed its limit once the restore landed");
  s.cache.checkInvariants();
  lookup = {};
  s.cache.endRequest(5);
  require(s.budget->committedBytes() == 0, "the commitment was not returned");
}

// Not before the restore lands, nor after it, nor once the restorer ended.
TEST(AWriterBesideARestoreHoldsNoCopyOfIt) {
  Spilling s;
  const std::vector<uint32_t> prompt = promptOf(1000, 4);
  s.start(1, prompt, 4);
  require(s.cache.writeThrough() == 4, "the pages were not written through");
  require(s.land(), "the writes did not land");
  s.publishTiered(s.blockAt(1, 4));
  s.cache.endRequest(1);
  s.toDisk();
  // The restorer's restore stays in flight.
  s.cache.beginRequest(2, KvMode::Resident);
  CacheLookup lookup = s.cache.lookup(prompt, {});
  require(static_cast<bool>(lookup.state) && s.admitRestore(2, lookup).granted() && s.cache.holdsActiveKvQuota(2),
          "the restorer did not hold the chain's copies");
  // The writer computes the chain again beside it.
  s.cache.beginRequest(3, KvMode::Resident);
  s.run(3, prompt, 4);
  require(s.blockAt(3, 4) == s.blockAt(2, 4) && !s.cache.holdsActiveKvQuota(3),
          "a writer beside a restore held the copies it is restored from");
  s.cache.checkInvariants();
  require(s.land() && !s.cache.holdsActiveKvQuota(3), "a writer beside a restore held its copies once it landed");
  s.cache.checkInvariants();
  lookup = {};
  s.cache.endRequest(2);
  require(!s.cache.holdsActiveKvQuota(3), "a writer held the copies once their restorer ended");
  s.cache.checkInvariants();
  s.cache.endRequest(3);
}

// Also a commitment of no page, when the limit cannot hold those copies.
TEST(ACommitmentLeavesRoomForTheCopiesItsRestoreHolds) {
  Spilling s;
  const std::vector<uint32_t> prompt = promptOf(1000, 4);
  s.start(1, prompt, 4);
  require(s.cache.writeThrough() == 4, "the pages were not written through");
  require(s.land(), "the writes did not land");
  s.publishTiered(s.blockAt(1, 4));
  s.cache.endRequest(1);
  const CacheLookup lookup = s.cache.lookup(prompt, {});
  require(static_cast<bool>(lookup.state), "the chain's state was not found");
  const Cache::ChainCopies copies = s.cache.chainCopies(lookup.state->kvBlock());
  require(copies.unheld >= 2 && s.spills().heldBytes == 0, "the chain kept no copies unheld");
  s.budget->setActiveLimitBytes(uint64_t{copies.unheld + 2} * 100);
  s.cache.beginRequest(5, KvMode::Spill);
  require(!s.cache.commitSpill(5, 3, copies) && s.budget->committedBytes() == 0,
          "a commitment took the room of the copies its restore holds");
  require(s.cache.commitSpill(5, 2, copies) && s.budget->committedBytes() == 200,
          "a commitment that fits beside the copies was refused");
  s.cache.endRequest(5);
  s.budget->setActiveLimitBytes(uint64_t{copies.unheld - 1} * 100);
  s.cache.beginRequest(6, KvMode::Spill);
  require(!s.cache.commitSpill(6, 0, copies) && s.cache.commitSpill(6, 0),
          "a commitment of no page held copies the limit cannot hold");
}

// A start's probe may hold a chain whose first block's read failed since: nothing past that block matches any more, and
// the copies past it take no quota for the start, as a refreshed probe finds.
TEST(ARestoreReadsAChainOnlyAsFarAsItMatches) {
  Spilling s;
  const std::vector<uint32_t> prompt = promptOf(1000, 4);
  s.start(1, prompt, 4);
  require(s.cache.writeThrough() == 4, "the pages were not written through");
  require(s.land(), "the writes did not land");
  s.publishTiered(s.blockAt(1, 4));
  s.cache.endRequest(1);
  const CacheProbe probe = s.cache.probe(prompt, {});
  const std::vector<uint64_t> chain(probe.restoredChain().begin(), probe.restoredChain().end());
  require(chain.size() == 4 && s.cache.restoreTakesQuota(chain), "the chain's copies took no quota");
  // A lookup keeps the chain in the graph while its first block's read fails.
  CacheLookup lookup = s.cache.lookup(prompt, {});
  s.cache.poisonCopy(chain.front());
  require(s.cache.chainCopies(chain.back()).unheld == 3 && !s.cache.restoreTakesQuota(probe.restoredChain()),
          "a start's chain took quota for copies past a block that no longer matches");
  lookup = {};
}

// A failed write-through recommits its slot and owes the copy again; pages past it spill once it lands.
TEST(FailedWritesKeepTheirCommitment) {
  for (const bool everyWrite : {true, false}) {
    Spilling s;
    // One write through at a time, for one of them to fail.
    if (!everyWrite)
      s.tier.writeLimits = {~0u, 16, 1};
    s.start(1, promptOf(1000, 6), 6);
    s.budget->setLimitBytes(0);
    for (int round = 0; s.cache.writeThrough(); ++round) {
      s.tier.complete(!(everyWrite ? round == 0 : round == 1));
      s.poll();
      if (everyWrite && !round)
        require(s.budget->committedBytes() == 600 && s.budget->usedBytes() == 0,
                "the failed writes did not give their slots back to the commitment");
    }
    static_cast<void>(s.cache.spillWritten(SpilledExtents::KeepRunway));
    const KvSpillSnapshot spilled = s.spills();
    require(
        spilled.writeThroughPages == 6 && spilled.writeThroughFailures == (everyWrite ? 6u : 1u) &&
            s.budget->committedBytes() == 0 && spilled.spilledPages == 4 &&
            std::ranges::all_of(s.tier.draws, [](auto draw) { return draw == model::DiskBudget::Draw::Commitment; }),
        "a failed write's copy was not written again on its commitment, or held the pages past it back");
    s.cache.checkInvariants();
    s.cache.endRequest(1);
  }
}

// Spill pages past the commitment commit slots as they are written, within the active limit.
TEST(PagesPastTheCommitmentCommitTheirSlots) {
  Spilling s;
  s.budget->setLimitBytes(0);
  // The first request committed two of the four pages it published, the second all four of its own.
  const std::vector<uint32_t> first = promptOf(1000, 4);
  s.cache.beginRequest(1, KvMode::Spill);
  require(s.cache.commitSpill(1, 2), "the first request's commitment was refused");
  s.run(1, first, 4);
  s.start(2, promptOf(5000, 4), 4);
  // Active KV may hold the six committed slots and no more.
  s.budget->setActiveLimitBytes(600);
  require(s.cache.writeThrough() == 6 && s.tier.writes.size() == 6 && s.budget->committedBytes() == 0 &&
              s.budget->usedBytes() == 600,
          "the first request's pages past its commitment held the second's committed pages back");
  s.land();
  static_cast<void>(s.cache.spillWritten(SpilledExtents::KeepRunway));
  require(s.spilled(1) == "01000" && s.spilled(2) == "01100",
          "a page without a copy spilled, or one with a copy did not");
  s.budget->setActiveLimitBytes(6400);
  require(s.spillRound() == 2 && s.spilled(1) == "01100" && s.budget->committedBytes() == 0 &&
              std::ranges::all_of(s.tier.draws, [](auto draw) { return draw == model::DiskBudget::Draw::Commitment; }),
          "the pages past the commitment were not written on slots committed for them once the active limit had room");
  s.cache.checkInvariants();
  s.cache.endRequest(2);
}

// A conversion whose history already has copies writes none of them again and moves nothing: its claim releases those
// pages at once, into free Index pages without an allocation (Cache::releasePages).
TEST(AConversionsHistoryWithCopiesIsReleasedAtOnce) {
  Spilling s;
  const std::vector<uint32_t> prompt = promptOf(1000, 6);
  s.start(1, prompt, 6);
  s.spillRound();
  s.publishTiered(s.blockAt(1, 6));
  s.cache.endRequest(1);
  // The only holder of the spilled chain moves it back to Full pages and restores them whole, their copies kept.
  s.restore(2, s.cache.lookup(prompt, {}));
  require(s.spills().unspills == 4, "the Resident request did not restore the spilled chain whole");
  s.land();
  s.storage.growthBlocked = true;
  const uint32_t held = static_cast<uint32_t>(s.cache.pageTable(2).pages.size());
  const uint64_t tokens = uint64_t{held + s.pool.freePageCount() + 1} * kPage;
  require(s.cache.ensureTokens(2, tokens).failure == TokenAdmissionFailure::Denied,
          "the fixture's growth was not denied");
  const uint32_t writes = static_cast<uint32_t>(s.tier.writes.size());
  const uint32_t allocations = s.storage.allocationAttempts;
  const ReleaseRule every{.takesFrom = [](uint64_t) { return true; }};
  require(s.cache.convertToSpill(2, 0) && s.tier.writes.size() == writes && s.spilled(2) == "000000" &&
              s.cache.releasablePages(2, every).clean == 4,
          "the conversion wrote its history's pages again, moved them, or left them no release's");
  require(s.cache.releasePages(2, 4, true, every) == 4 && s.spilled(2) == "011110" &&
              s.storage.allocationAttempts == allocations && s.spills().releasedPages == 4,
          "a release of the pages whose copies had landed did not move them at once, or allocated");
  require(s.cache.ensureTokens(2, tokens).granted(),
          "the converted request did not grow into the pages its release freed");
  s.cache.checkInvariants();
  s.cache.endRequest(2);
}

// A page spills only once every holder spills and holds it past its dense history and window.
TEST(EveryHolderDecidesWhetherAPageSpills) {
  Spilling s({2, 2, true});
  const std::vector<uint32_t> prompt = promptOf(1000, 8);
  s.start(1, prompt, 8);
  s.start(2, prompt, 5);
  s.start(3, prompt, 3, KvMode::Resident);
  s.spillRound();
  require(s.spilled(1) == "000001000",
          "a page spilled inside the dense history, a window, or beside a Resident holder");
  s.cache.endRequest(3);
  s.run(2, promptOf(1000, 7), 7);
  s.spillRound();
  require(s.spilled(1) == "001111000",
          "the pages did not spill once their Resident holder ended and the other's window moved on");
  s.cache.checkInvariants();
  s.cache.endRequest(2);
}

// A block is written once; one whose copy quota gave up is written again, and counted, for a Spill request.
TEST(BlocksAreWrittenOnce) {
  Spilling s;
  const std::vector<uint32_t> prompt = promptOf(1000, 6);
  s.start(1, prompt, 6);
  for (int round = 0; round < 3; ++round)
    s.spillRound();
  require(s.tier.writes.size() == 6 && s.spills().rewrites == 0, "a block was written more than once");
  s.cache.endRequest(1);
  s.budget->setLimitBytes(400);
  s.cache.keepDiskLimit();
  s.budget->setLimitBytes(6400);
  s.start(2, prompt, 6);
  s.spillRound();
  require(s.tier.writes.size() == 8 && s.spills().rewrites == 2,
          "the blocks whose copies went were not written again, or not counted");
}

// A Spill request's owed copies count as returning Full pages while any of its copies is written.
TEST(OwedCopiesReturnWhileAnyIsWritten) {
  // A dense history of four pages; one write at a time.
  Spilling s(CacheSpillPolicy{4, 1, true});
  s.tier.writeLimits[static_cast<size_t>(WriteClass::Spill)] = 1;
  const std::vector<uint32_t> tokens = promptOf(1, 12);
  s.start(1, tokens, 12);
  // Whether an in-service claim that lacks `pages` beyond the free ones waits for what lands and is owed.
  const auto waits = [&](uint32_t pages, kv::PageForm form = kv::PageForm::Full) {
    return s.freeFromCache(test::kInServiceGrowth, {.pages = pages, .form = form}).outcome == FreeOutcome::Pending;
  };
  require(!waits(1), "a claim waited for copies no write had started");
  require(s.cache.writeThrough() == 1, "the first copy was not written");
  // Seven of its pages spill once their copies land; three Full and four Index pages are free.
  require(s.pool.freePageCount(kv::PageForm::Full) == 3 && s.pool.freePageCount(kv::PageForm::Index) == 4,
          "the pool did not hold the expected free pages");
  require(waits(7) && !waits(8),
          "a claim waited other than for the pages the copies owed behind the dense history's give back");
  require(!waits(1, kv::PageForm::Index), "a claim of Index pages waited for owed copies");
  s.land();
  s.cache.endRequest(1);
  s.cache.checkInvariants();
}

// A recomputed chain keeps its old copies; a Spill holder later owes new copies and spills only once they land.
TEST(RecomputedBlocksSpillToCopiesOfTheirPages) {
  Spilling s;
  const std::vector<uint32_t> prompt = promptOf(1000, 6);
  s.start(1, prompt, 6);
  s.spillRound();
  s.publishTiered(s.blockAt(1, 6));
  s.cache.endRequest(1);
  s.toDisk();
  const size_t written = s.tier.writes.size();
  s.start(2, prompt, 6, KvMode::Resident);
  const uint64_t chainEnd = s.blockAt(2, 6);
  require(s.tier.writes.size() == written && s.diskBlocks() == 6 && !s.cache.chainCopies(chainEnd).copied,
          "a Resident request that computed a chain again wrote it, gave its copies up, or took them for copies of its "
          "pages");
  s.cache.endRequest(2);
  s.start(3, prompt, 6);
  require(s.cache.writeThrough() == 6 && s.cache.spillWritten(SpilledExtents::KeepRunway).granted() &&
              s.spilled(3) == "0000000",
          "a Spill request did not write copies of its pages, or a page spilled to another's copy");
  s.land();
  require(s.cache.spillWritten(SpilledExtents::KeepRunway).granted() && s.spilled(3) == "0111100" &&
              s.cache.chainCopies(chainEnd).copied == 6 && s.spills().rewrites == 6 && s.diskBlocks() == 6,
          "the pages did not spill to the copies that replaced the old ones");
  s.cache.checkInvariants();
  s.cache.endRequest(3);
}

// An unreadable copy matches nothing, and leaves with its block once the requests holding it end.
TEST(UnreadableCopyLeavesWithItsHolders) {
  Spilling s;
  const std::vector<uint32_t> prompt = promptOf(1000, 6);
  s.start(1, prompt, 6);
  s.spillRound();
  const uint64_t unreadable = s.blockAt(1, 3);
  s.cache.poisonCopy(unreadable);
  s.cache.poisonCopy(unreadable);
  require(s.cache.lookup(prompt, {}).kvBoundary == 2 * kPage && s.tier.slots == 6 &&
              (*s.cache.cutPageTable(1).sources)[2].block == unreadable,
          "an unreadable copy still matched, or left while its holder reads it");
  s.cache.checkInvariants();
  s.cache.endRequest(1);
  require(s.tier.slots == 2 && s.diskBlocks() == 2,
          "the unreadable block and those below it did not leave with their copies");
}

// A poisoned block leaves once nothing refers to it, its own write in flight included.
TEST(PoisonedBlockLeavesOnceItsWriteLands) {
  CacheFixture f({.ssd = true, .transfers = 8}, true);
  f.publishTiered(3);
  require(f.cache.persist(f.blocks[3]) == PersistStatus::Started && f.tier.writes.size() == 4,
          "the point's copies did not start");
  f.cache.poisonCopy(f.blocks[1]);
  f.cache.endRequest(1);
  f.tier.transfers[2]->ready = f.tier.transfers[3]->ready = true;
  f.poll();
  require(f.cachedPages() == 2 && !f.states().entries,
          "the subtree below the poisoned block did not leave once its writes landed");
  f.land();
  const CacheSnapshot landed = f.cache.snapshot();
  require(landed.pool.pagesPrefix == 1 && landed.kvTier.diskBlocks == 1,
          "the poisoned block did not leave with its page once its write landed");
  f.cache.checkInvariants();
}

// A window of two pages and units of two pages beside each base page, in extents of four.
struct Windowed : Rig {
  static constexpr uint32_t kWindowPages = 2, kUnitPages = 2, kBlockPages = 1 + kUnitPages;

  explicit Windowed(RigOptions options = {})
      : Rig((options.pages = 192, options.extentPages = 4, options.runway = 4,
             options.window = CacheWindowPolicy{kWindowPages, kUnitPages}, options)) {}

  // Runs a page a command, cutting the tables first as a lane does: its window lets passed units go.
  void step(uint64_t id, std::span<const uint32_t> tokens, uint32_t pages) {
    for (auto page = std::max<uint32_t>(cache.pageTable(id).pages.size(), 1); page <= pages; ++page) {
      static_cast<void>(cache.cutPageTable(id));
      run(id, tokens, page);
    }
  }
  // A state at the request's block `pages`, which it returns.
  uint64_t publishAt(uint64_t id, uint32_t pages, std::shared_ptr<const CompositeState> state = ram(),
                     bool checkpoint = false) {
    const uint64_t block = blockAt(id, pages);
    cache.publishCompositeState(block, std::move(state), checkpoint, id);
    return block;
  }
  // A point `pages` pages into the prompt, on the SSD with its tail's window parts, its blocks' base pages in memory.
  uint64_t pointOnDisk(std::span<const uint32_t> prompt, uint32_t pages) {
    start(1, prompt, pages);
    const uint64_t point = publishAt(1, pages, tiered());
    cache.endRequest(1);
    stateToDisk();
    tailsToDisk();
    require(!units() && cachedPages() == pages, "fixture: a point's units did not leave for their window parts");
    return point;
  }
  // Of these states' blocks, those that hold a point a conversation still resumes from (Cache::newestPoint).
  [[nodiscard]] uint32_t newestPoints(std::span<const uint64_t> blocks) const {
    return std::ranges::count_if(blocks, [&](uint64_t block) { return cache.newestPoint(block); });
  }
  [[nodiscard]] uint32_t units() const { return cache.snapshot().window->windowUnits; }
};

TEST(AnEvictedStopNoLongerEndsTheHistorySearch) {
  Windowed w;
  w.cache.checkAnswers();
  const std::vector<uint32_t> prompt = promptOf(2000, 14);
  w.cache.beginRequest(1);
  for (uint32_t page = 2; page <= 14; page += 2) {
    w.step(1, prompt, page);
    w.publishAt(1, page, ram(), page == 8);
  }
  w.cache.endRequest(1);
  const auto upTo = [&](uint32_t pages) { return std::span<const uint32_t>(prompt).first(pages * kPage + 1); };
  w.resume(2, upTo(4), 4);
  const StateUse use = w.cache.useState(w.blockAt(2, 4));
  // Refresh the first point and queue a request that needs it.
  static_cast<void>(w.cache.lookup(upTo(2), {}));
  w.queue(upTo(2));
  // Once six is gone, a walk through eight must revisit the answer at two, below its stops at six and four.
  MemoryLedger ledger;
  ledger.addSource(w.cache);
  constexpr uint64_t need = 2400;
  require(ledger.available({.cls = ClaimClass::Start, .requestId = 3, .timing = NeedTiming::Immediate},
                           {.bytes = need, .afterStart = true}, 0, MemoryPressure::Warning) == need,
          "the windowed history could not supply the start");
  w.cache.checkInvariants();
}

// The state given up holds a block that the new state pins a moment later (KvCache::DeferredReleases).
TEST(ARoomMadeForAWriteKeepsTheUnitsTheNewTailPins) {
  Windowed w({.ssd = true, .slots = 16, .states = 1});
  const std::vector<uint32_t> prompt = promptOf(8100, 6);
  w.cache.beginRequest(1);
  w.step(1, prompt, 3);
  w.publishAt(1, 3, w.tiered());
  require(w.freeFromCache(test::kInServiceGrowth, {.stateBuffers = 1}).outcome == FreeOutcome::Met &&
              w.control->slots == 1 && w.cache.pollTransfers() && w.states().bytes == 0 &&
              w.states().diskBytes == 100 && w.units() == 2,
          "fixture: the state did not go to the SSD alone, its tail's units held");
  w.step(1, prompt, 4);
  require(w.publishToDisk(w.blockAt(1, 4), false, 1), "the publication was refused");
  require(w.states().entries == 1 && w.units() == 2,
          "the room made for the write took a unit the new tail pins, or kept one nothing holds");
  w.cache.checkInvariants();
  w.cache.endRequest(1);
}

// Beside the next point's copies the quota holds one of this point's two window parts. The room for the other takes the
// point's own state, as it is history, and with it the unit the write would read.
TEST(APointGivenUpForItsOwnCopyIsNotWritten) {
  Windowed w({.ssd = true, .persistent = true, .slots = 16, .transfers = 1, .quota = 1500, .states = 3});
  const std::vector<uint32_t> prompt = promptOf(8300, 12);
  std::vector<uint64_t> points;
  w.cache.beginRequest(1);
  for (const uint32_t pages : {4u, 8u, 12u}) {
    w.run(1, prompt, pages);
    points.push_back(w.publishAt(1, pages, w.tiered()));
    w.stateToDisk();
  }
  w.cache.endRequest(1);
  require(w.copyAhead(points[1]) && w.budget->usedBytes() == 1200 && !w.cache.newestPoint(points[0]),
          "fixture: the point is not history before one that was copied whole");
  require(w.cache.persist(points[0]) == PersistStatus::Started && w.land(), "fixture: the first part was not written");
  require(w.cache.persist(points[0]) == PersistStatus::Unneeded && !w.tier.inFlight(),
          "a block was written for a point given up to make room for it");
  w.cache.checkInvariants();
}

// The blocks take the writer's pages, as K/V another command computed can differ in its last bits.
TEST(WritersKeepTheirPages) {
  Windowed w;
  const std::vector<uint32_t> prompt = promptOf(9000, 12);
  w.start(1, prompt, 8);
  w.begin(2, 8 * kPage + 1);
  const Pages first = w.pages(1), own = w.pages(2);
  require(w.cache.publishCommittedBlocks(2, prompt, 8 * kPage, {}) == 0 && w.pages(2) == own && w.pages(1) == first &&
              w.blockAt(2, 8) == w.blockAt(1, 8) && w.window().upgrades == 8,
          "a writer moved onto the pages of the blocks it computed again, or they kept theirs");
  w.cache.checkInvariants();
  w.cache.endRequest(1);
  w.cache.endRequest(2);
  const KvPoolSnapshot idle = w.cache.snapshot().pool;
  require(idle.pagesPrefix == 8 && idle.pagesActive == 0 && idle.pagesFree == idle.pagesAllocated - 8,
          "the blocks did not keep the writer's base pages alone");
  w.cache.checkInvariants();
}

// A start one page short launches no read: a retry must not read the same tail over and over.
void checkWindowReadAdmission(Windowed &w, uint64_t id, const CacheLookup &lookup, uint32_t restorePages) {
  const uint32_t limit = 16, budget = std::exchange(w.storage.budgetPages, limit);
  const uint32_t free = limit - w.cachedPages(), before = w.tier.restores;
  for (uint32_t rows : {1u, kPage, kPage + 1}) {
    const uint32_t needed = restorePages + (rows > kPage ? 2u : 1u) * Windowed::kBlockPages;
    const uint32_t held = free - needed + 1;
    const auto denied = w.cache.restoreRequest(id, lookup, {held, 0}, lookup.resumeBoundary() + rows);
    require(!denied.granted() && denied.additionalPages == needed && denied.keptPages[0] == held + needed &&
                w.tier.restores == before && w.restoring(id) == KvRestoreStatus::None &&
                w.cache.pageTable(id).pages.empty(),
            "a refused start launched a window read or lost its first work's page claim");
    w.cache.checkInvariants();
  }
  w.storage.budgetPages = budget;
}

// A copy has a base part, and a window part where the block held its unit; a restore reads the tail's alone.
TEST(WindowUnitsGoWithTheirBlocks) {
  Windowed w({.ssd = true, .slots = 16, .transfers = 8});
  const std::vector<uint32_t> prompt = promptOf(4000, 3);
  w.start(1, prompt, 3);
  const PageTableState table = w.cache.pageTable(1);
  std::vector<uint32_t> held(table.pages.begin(), table.pages.end());
  for (const std::vector<uint32_t> &window : table.windows)
    held.insert(held.end(), window.begin(), window.end());
  std::ranges::sort(held);
  require(table.windows.size() == Windowed::kUnitPages &&
              std::ranges::all_of(table.windows, [&](const auto &window) { return window.size() == 4; }) &&
              std::ranges::adjacent_find(held) == held.end() && w.activePages() == 4 * Windowed::kBlockPages,
          "a request's growth did not take a base page and a window unit of its own a block");
  w.publishAt(1, 3, w.tiered());
  const std::vector<uint32_t> base(table.pages.begin(), table.pages.begin() + 3);
  const std::vector<std::vector<uint32_t>> windows{{table.windows[0].begin(), table.windows[0].begin() + 3},
                                                   {table.windows[1].begin(), table.windows[1].begin() + 3}};
  w.cache.endRequest(1);
  // Three base pages, and the units of the tail's two blocks.
  require(w.cachedPages() == 3 + 2 * Windowed::kUnitPages && w.units() == 2,
          "the cache does not hold every block's base page and the units of the state's tail alone");
  w.cache.checkInvariants();
  // A request that resumes at the state holds each block's base page, the writer's, and its tail's units.
  {
    w.restore(3, w.cache.lookup(prompt, {}));
    const PageTableState again = w.cache.pageTable(3);
    bool tail = true;
    for (uint32_t unit = 0; unit < Windowed::kUnitPages; ++unit)
      tail = tail && again.windows[unit][0] == kv::kAbsentPage && again.windows[unit][1] == windows[unit][1] &&
             again.windows[unit][2] == windows[unit][2];
    require(std::ranges::equal(again.pages, base) && tail && w.tier.restores == 0,
            "a resumed request does not hold the units of its state's tail alone, those its writer computed");
    w.cache.endRequest(3);
  }
  // Everything leaves memory, each block written from the pages it holds.
  w.stateToDisk();
  for (bool landed = true; landed;) {
    const FreeResult step = w.releaseStep();
    w.tier.complete();
    landed = w.cache.pollTransfers() || step.gave();
  }
  std::vector<size_t> written;
  for (const std::vector<uint32_t> &pages : w.tier.blocks)
    written.push_back(pages.size());
  std::ranges::sort(written);
  require(w.tier.demotions == 3 && written == std::vector<size_t>{1, Windowed::kBlockPages, Windowed::kBlockPages} &&
              w.cachedPages() == 0,
          "a demotion did not write the pages its block holds, or the pages stayed (" +
              std::to_string(w.tier.demotions) + " demotions, " + std::to_string(w.cachedPages()) + " cached pages)");
  require(std::ranges::count_if(w.tier.writes, [](const auto &write) { return write.parts == 3; }) == 2 &&
              std::ranges::count_if(w.tier.writes, [](const auto &write) { return write.parts == 1; }) == 1 &&
              w.diskBlocks() == 3 && w.cache.snapshot().kvTier.diskBytes == 100 + 2 * 300,
          "a demotion did not write the parts its block holds, or the disk does not count them");
  w.cache.checkInvariants();
  // A restore takes each block's base page, and its tail's units, and reads them back.
  w.tier.blocks.clear();
  w.cache.beginRequest(2);
  CacheLookup lookup = w.cache.lookup(prompt, {});
  checkWindowReadAdmission(w, 2, lookup, 3 + 2 * Windowed::kUnitPages);
  require(lookup.state && lookup.resumeBoundary() == 3 * kPage && w.admitRestore(2, lookup).granted(),
          "the chain did not restore");
  const PageTableState restored = w.cache.pageTable(2);
  require(w.tier.blocks.size() == 3 && w.tier.blocks[0].size() == 1 &&
              w.tier.blocks[1].size() == Windowed::kBlockPages && restored.windows.size() == Windowed::kUnitPages &&
              restored.windows[1].size() == 3 && restored.windows[1][0] == kv::kAbsentPage &&
              w.tier.blocks[2] ==
                  std::vector<uint32_t>{restored.pages[2], restored.windows[0][2], restored.windows[1][2]} &&
              w.activePages() == 3 + 2 * Windowed::kUnitPages &&
              w.tier.restoredParts == std::vector<kv::Components>{1, 3, 3},
          "a restore did not take and read each block's base page and its tail's units (" +
              std::to_string(w.tier.blocks.size()) + " reads, " + std::to_string(w.activePages()) + " pages held)");
  w.land();
  w.cut(2);
  w.cache.checkInvariants();
  lookup = {};
  w.cache.endRequest(2);
  w.cache.checkInvariants();
}

// A state's tail, the two blocks that end at its block, counts on each of them: adjacent states share theirs, a state
// that goes takes its count with it, and a resume at a state finds every block of its chain.
TEST(StateTailsCountOnTheirBlocks) {
  Windowed w;
  const std::vector<uint32_t> prompt = promptOf(6000, 8);
  w.start(1, prompt, 8);
  const uint64_t earlier = w.publishAt(1, 4);
  w.publishAt(1, 5);
  require(w.window().pinnedBlocks == 3, "adjacent states did not share their tails");
  w.cache.endRequest(1);
  w.cache.checkInvariants();
  w.cache.invalidateState(earlier);
  require(w.window().pinnedBlocks == 2, "a state that went kept its tail's count");
  w.resume(2, prompt, 5);
  require(w.cache.pageTable(2).pages.size() == 5, "a resume at the later state did not find its chain");
  w.cut(2);
  w.cache.checkInvariants();
  w.cache.endRequest(2);
}

TEST(AUnitLeavesWhenNoLaneOrPointHoldsIt) {
  Windowed w;
  constexpr uint32_t kUnit = Windowed::kUnitPages;
  const std::vector<uint32_t> prompt = promptOf(5000, 12);
  w.start(1, prompt, 3);
  require(w.activePages() == 4 * Windowed::kBlockPages && w.cachedPages() == 3 && w.units() == 0,
          "a lane's growth did not hold its blocks' units, or a published block took one with no state's tail on it");
  w.cut(1);
  require(w.cache.pageTable(1).windows[0][0] == kv::kAbsentPage &&
              w.cache.pageTable(1).windows[0][1] != kv::kAbsentPage &&
              w.activePages() == 4 * Windowed::kBlockPages - kUnit,
          "the cut did not let go of the unit of the one block the window passed");
  w.run(1, prompt, 8);
  w.cut(1);
  // Nine base pages, and the units of the window's two blocks and the open page's.
  require(w.activePages() == 9 + 3 * kUnit, "the lane holds the units of other blocks than its window's");
  const uint64_t state = w.publishAt(1, 8);
  require(w.units() == 2 && w.cachedPages() == 8 + 2 * kUnit, "a state's tail did not give its two blocks their units");
  w.start(2, prompt, 3);
  require(w.window().upgrades == 3 && w.units() == 2,
          "a writer that computed blocks again gave them units no state's tail holds");
  w.cache.endRequest(2);
  w.cache.endRequest(1);
  CacheSnapshot idle = w.cache.snapshot();
  require(idle.pool.pagesActive == 0 && idle.pool.pagesPrefix == 8 + 2 * kUnit &&
              idle.pool.pagesFree == idle.pool.pagesAllocated - idle.pool.pagesPrefix,
          "the lanes' units did not leave with them, or the tail's stayed short");
  w.cache.checkInvariants();
  w.cache.invalidateState(state);
  idle = w.cache.snapshot();
  require(idle.window->windowUnits == 0 && idle.pool.pagesPrefix == 8 &&
              idle.pool.pagesFree == idle.pool.pagesAllocated - 8,
          "the units of a state's tail did not go free with the state");
  w.cache.checkInvariants();
}

// So that it never holds the last command's units beside the next's (kvWindowFloorBlocks).
TEST(ALaneLetsGoOfThePassedUnitsBeforeItGrows) {
  Windowed w;
  constexpr uint32_t kCommand = 4, kFloorBlocks = Windowed::kWindowPages + kCommand + 1;
  const std::vector<uint32_t> prompt = promptOf(5600, 3 * kCommand);
  w.cache.beginRequest(1);
  for (uint32_t pages = kCommand; pages <= 3 * kCommand; pages += kCommand) {
    w.grow(1, pages * kPage + 1);
    const uint32_t held = w.activePages();
    const uint32_t floor = pages + 1 + std::min(pages + 1, kFloorBlocks) * Windowed::kUnitPages;
    require(held == floor, "a lane grown to " + std::to_string(pages + 1) + " pages held " + std::to_string(held) +
                               " of them, past the floor's " + std::to_string(floor));
    w.cut(1);
    w.cache.publishCommittedBlocks(1, prompt, pages * kPage, {});
  }
  w.cache.checkInvariants();
  w.cache.endRequest(1);
  w.cache.checkInvariants();
}

bool tailPresent(engine::Cache &cache, uint64_t block, std::optional<uint64_t> lane = std::nullopt) {
  return static_cast<bool>(engine::Cache::TailHold(cache, block, lane));
}

// The later writer's base pages took the blocks over, so only the hold (Cache::TailHold) keeps the first lane's units.
TEST(ATailHeldThroughItsPublicationKeepsTheUnitsOfBlocksAnotherWriterTookOver) {
  for (const int run : {0, 1, 2}) {
    const bool held = run > 0, published = run == 1;
    Windowed w;
    const std::vector<uint32_t> prompt = promptOf(9000, 10);
    w.cache.beginRequest(1);
    w.step(1, prompt, 4);
    const StateCheckpoint point = w.cache.checkpointState(w.publishAt(1, 4, ram(), true));
    w.cache.beginRequest(2);
    w.step(2, prompt, 4);
    w.step(1, prompt, 5);
    const uint64_t five = w.blockAt(1, 5);
    require(w.window().upgrades == 4 && tailPresent(w.cache, five, 1),
            "fixture: the second writer did not take the blocks over, or the first lane's tail was absent");
    {
      std::optional<engine::Cache::TailHold> hold;
      if (held)
        require(static_cast<bool>(hold.emplace(w.cache, five, 1)), "a present tail was not held");
      require(w.cache.retireCheckpointState(point) && tailPresent(w.cache, five, 1) == held,
              held ? "the retired checkpoint took units of a held tail"
                   : "the retired checkpoint's pins were not what held the first lane's tail");
      w.cache.checkInvariants();
      if (published)
        w.publishAt(1, 5, ram(), true);
    }
    const auto window = *w.cache.snapshot().window;
    require(published ? tailPresent(w.cache, five) && w.states().entries == 1
                      : window.windowUnits == 0 && w.states().entries == 0,
            published ? "the state published through a hold did not keep its tail"
                      : "a hold that ended unpublished kept units");
    require(window.refusedStates == (held ? 0u : 1u), "a held tail's state was refused");
    w.cache.checkInvariants();
    w.cache.endRequest(2);
    w.cache.endRequest(1);
    w.cache.checkInvariants();
  }
}

// Refused where the lane's window passed the tail; a refused publication attaches nothing.
TEST(StatesNeedTheUnitsOfTheirTail) {
  Windowed w({.ssd = true, .slots = 16});
  const std::vector<uint32_t> prompt = promptOf(7000, 8);
  w.start(1, prompt, 6);
  w.cut(1);
  const uint64_t passed = w.blockAt(1, 3), newest = w.blockAt(1, 6);
  require(!tailPresent(w.cache, passed, 1) && tailPresent(w.cache, newest, 1) && !tailPresent(w.cache, newest) &&
              w.window().refusedStates == 2,
          "a tail the window passed was taken for present, or the window's for absent, or one without its lane");
  rejects([&] { w.publish(passed, ram(), 1); }, "tail holds a block without its window unit",
          "a state was published on a tail without its units");
  rejects([&] { w.publish(newest); }, "tail holds a block without its window unit",
          "a windowed state was published without its lane");
  require(!w.cache.publishStateToDisk(
              newest, [](std::function<void()>) { return std::unique_ptr<StateOffload>{}; }, false, 1) &&
              w.units() == 0 && w.states().entries == 0,
          "a publication that wrote nothing attached a unit, or published a state");
  w.cache.checkInvariants();
  w.cache.checkInvariants();
  w.publishAt(1, 6);
  require(w.units() == 2, "the state's tail did not take the lane's units");
  w.resume(2, std::span<const uint32_t>(prompt).first(6 * kPage + 1), 6);
  w.cache.invalidateState(newest);
  const PageTableState writer = w.cache.pageTable(1), resumed = w.cache.pageTable(2);
  require(w.units() == 0 && resumed.windows[0][4] == writer.windows[0][4] &&
              resumed.windows[1][5] == writer.windows[1][5],
          "the lane that resumed onto the blocks does not hold the units their writer does, or the blocks kept theirs");
  w.cache.checkInvariants();
  w.publishAt(1, 6);
  require(w.units() == 2 && w.cache.pageTable(2).windows[0][5] == w.cache.pageTable(1).windows[0][5],
          "the blocks did not take back the unit both lanes hold");
  w.cache.checkInvariants();
  w.cache.endRequest(2);
  w.cache.endRequest(1);
  w.cache.checkInvariants();
}

// Two history states share a unit: the count gives it once, at the second.
TEST(HistoryThatSharesAUnitLeavesTogether) {
  Windowed w({.ssd = true, .slots = 16});
  const std::vector<uint32_t> prompt = promptOf(9000, 7);
  w.start(1, prompt, 7);
  for (const uint32_t pages : {2u, 3u, 6u, 7u}) {
    const std::shared_ptr<const CompositeState> state =
        pages < 6 ? std::shared_ptr<const CompositeState>(ram()) : w.tiered();
    w.publish(w.blockAt(1, pages), state, 1);
  }
  w.cache.endRequest(1);
  require(w.units() == 6 && w.states().entries == 4, "fixture: the four tails do not hold six blocks' units");
  const uint32_t freeBefore = w.pool.freePageCount(kv::PageForm::Full);
  const VictimQuery query = test::query(test::kInServiceGrowth, {.pages = 8});
  const std::optional<engine::Victim> unit = w.cache.peek(query, nullptr);
  require(unit && unit->pages == 3 * Windowed::kUnitPages && !unit->write,
          "the shared unit was not counted once, beside each state's own (" + std::to_string(unit ? unit->pages : 0) +
              " pages counted)");
  uint32_t freed = 0;
  for (std::optional<engine::Victim> each = unit; each && !each->write; each = w.cache.peek(query, nullptr)) {
    const FreeResult taken = w.cache.take(query, *each);
    require(taken.gave(), "a unit offered gave nothing at its take");
    freed += taken.pages;
  }
  require(freed == 3 * Windowed::kUnitPages &&
              w.pool.freePageCount(kv::PageForm::Full) == freeBefore + 3 * Windowed::kUnitPages &&
              w.states().entries == 2,
          "the walk did not free what it counted of the history's tails (" + std::to_string(freed) + " pages)");
  const CacheLookup newest = w.cache.lookup(prompt, {});
  require(newest.state && newest.resumeBoundary() == 7 * kPage && newest.kvBoundary == 7 * kPage &&
              w.cachedPages() == 7 + 3 * Windowed::kUnitPages,
          "the newest state, or a block's base page, left with the history");
  w.cache.checkInvariants();
}

// Every base page stays, so the prefix can be recomputed from its root.
TEST(FullShortfallsTakeTheTailsBeforeAnyLeafGoes) {
  Windowed w({.budgetPages = 24});
  const std::vector<uint32_t> cached = promptOf(8000, 8);
  w.cache.beginRequest(1);
  w.step(1, cached, 4);
  w.publishAt(1, 4, ram(), true);
  w.step(1, cached, 8);
  w.publishAt(1, 8);
  w.cache.endRequest(1);
  require(w.cachedPages() == 8 + 4 * Windowed::kUnitPages && w.cache.snapshot().pool.pagesFree == 8,
          "fixture: the cache does not hold the base pages and the two tails' units beside 8 free pages");
  w.cache.beginRequest(2);
  const TokenAdmission refused = w.cache.ensureTokens(2, 5 * kPage);
  require(!refused.granted(), "fixture: the shortfall was granted");
  while (w.states().entries == 2)
    require(w.takeFirst(test::kInServiceGrowth, {.pages = refused.additionalPages}).outcome == FreeOutcome::Met,
            "the refusal took no state");
  require(w.states().entries == 1 && w.states().checkpointEntries == 0, "the checkpoint did not go first");
  require(w.admitTokens(2, 5 * kPage).granted() && w.states().entries == 0,
          "the shortfall was not met by the states' tails");
  const CacheLookup kept = w.cache.lookup(cached, {});
  require(kept.kvBoundary == 8 * kPage && !kept.state, "a KV leaf went for a shortfall the tails met");
  w.cache.checkInvariants();
  w.cache.endRequest(2);
}

// Once superseded, its copy and its tail's units go before anything else.
TEST(FullShortfallsTakeTheHistoryTheSsdKeeps) {
  Windowed w({.budgetPages = 28, .ssd = true, .slots = 16});
  const std::vector<uint32_t> cached = promptOf(8000, 9);
  w.cache.beginRequest(1);
  w.step(1, cached, 4);
  const uint64_t earlier = w.blockAt(1, 4);
  w.publishTiered(earlier, 1);
  // A claim for a state's buffers writes it while it is the newest.
  require(w.freeFromCache(test::kInServiceGrowth, {.stateBuffers = 1}).outcome == FreeOutcome::Met &&
              w.control->slots == 1 && w.cache.pollTransfers() && w.states().diskBytes == 100,
          "fixture: the newest state was not written to the SSD");
  w.step(1, cached, 8);
  w.publishAt(1, 8);
  w.step(1, cached, 9);
  w.publishAt(1, 9);
  w.cache.endRequest(1);
  require(w.cachedPages() == 9 + 5 * Windowed::kUnitPages && w.cache.snapshot().pool.pagesFree == 5,
          "fixture: the history the SSD keeps did not hold its tail's units in memory");
  // Four blocks, twelve pages: the five free, the extent the budget still allows and the four the history's tail holds.
  w.begin(2, 4 * kPage);
  const auto states = w.states();
  const CacheLookup newest = w.cache.lookup(cached, {});
  require(states.entries == 2 && states.diskBytes == 0 && w.control->slots == 0 && newest.state &&
              newest.resumeBoundary() == 9 * kPage && newest.kvBoundary == 9 * kPage,
          "history the SSD keeps kept its tail's units, or a newer state or a block went for them");
  w.cache.checkInvariants();
  w.cache.endRequest(2);
}

// Once its window parts landed, no claim takes a newer point for its units.
TEST(AKeptPointsLandedPartsCostNoNewerPoint) {
  for (const bool immediate : {false, true}) {
    Windowed w({.budgetPages = 28, .ssd = true, .slots = 16});
    const std::vector<uint32_t> cached = promptOf(8000, 9);
    w.cache.beginRequest(1);
    w.step(1, cached, 4);
    const uint64_t earlier = w.blockAt(1, 4);
    w.publishTiered(earlier, 1);
    w.step(1, cached, 8);
    w.publishAt(1, 8);
    w.step(1, cached, 9);
    w.publishAt(1, 9);
    w.cache.endRequest(1);
    require(w.freeFromCache(test::kInServiceGrowth, {.stateBuffers = 1}).outcome == FreeOutcome::Met &&
                w.control->slots == 1 && !w.resident(earlier),
            "fixture: the history was not written as it left memory");
    for (int poll = 0; poll < 4; ++poll) {
      w.land();
    }
    require(w.states().diskBytes == 100 && w.cache.snapshot().pool.pagesFree == 9,
            "fixture: the kept point's window parts did not land and free its tail's units");
    // The admission as the engine makes it, its claim for what it lacks one that waits, or one that cannot.
    w.cache.beginRequest(2);
    const ClaimSpec claim{.cls = ClaimClass::InService,
                          .reach = ReclaimClass::InUse,
                          .timing = immediate ? NeedTiming::Immediate : NeedTiming::CanWait};
    TokenAdmission admission = w.cache.ensureTokens(2, 4 * kPage);
    for (int attempt = 0; attempt < 8 && !admission.granted(); ++attempt) {
      const uint32_t lacking =
          admission.additionalPages - std::min(admission.additionalPages, admission.availablePages);
      if (w.freeFromCache(claim, {.pages = lacking, .form = admission.form}).outcome != FreeOutcome::Met)
        break;
      admission = w.cache.ensureTokens(2, 4 * kPage);
    }
    require(admission.granted(), "the pages were refused");
    const auto states = w.states();
    const CacheLookup newest = w.cache.lookup(cached, {});
    const CacheLookup back = w.cache.lookup(std::span<const uint32_t>(cached).first(4 * kPage + 1), {});
    require(states.entries == 3 && states.diskBytes == 100 && newest.state && newest.resumeBoundary() == 9 * kPage &&
                newest.kvBoundary == 9 * kPage && back.resumeBoundary() == 4 * kPage,
            std::string(immediate ? "a claim that cannot wait" : "an admission") +
                " took a newer state or a block, or the kept history, for units the kept point's landing freed");
    w.cache.checkInvariants();
    w.cache.endRequest(2);
  }
}

// A full tier must neither retry every block at a poll nor forget the remaining writes.
TEST(HistoryWaitsForWriteCapacity) {
  constexpr uint32_t window = 64;
  Rig r({.pages = 512,
         .extentPages = 4,
         .runway = 4,
         .ssd = true,
         .slots = 256,
         .transfers = 1,
         .window = CacheWindowPolicy{window, 2}});
  const auto prompt = promptOf(8000, 2 * window + 1);
  r.begin(1, prompt.size());
  for (const uint32_t n : {window, 2 * window, 2 * window + 1}) {
    const auto at = n * kPage;
    r.cache.publishCommittedBlocks(1, prompt, at, {});
    const auto block = r.cache.blockAt(1, at);
    if (n == window)
      r.publishTiered(block, 1);
    else
      r.publish(block, ram(), 1);
  }
  r.cache.endRequest(1);
  require(r.freeFromCache(test::kInServiceGrowth, {.stateBuffers = 1}).outcome == FreeOutcome::Met,
          "the oldest state did not leave RAM");
  r.poll();
  require(r.tier.demotions == 1 && r.tier.inFlight() == 1, "the tier did not fill");
  const auto before = r.cache.reachVisits();
  const auto refused = r.cache.snapshot().kvTier.demotionsRefused;
  for (int i = 0; i < 256; ++i)
    r.poll();
  const auto retries = r.cache.snapshot().kvTier.demotionsRefused - refused;
  require(!retries && r.cache.reachVisits() - before < window * 32,
          "full history queue retried " + std::to_string(retries) + " writes in " +
              std::to_string(r.cache.reachVisits() - before) + " visits");
  for (unsigned i = 0; i < window; ++i) {
    r.land();
  }
  const auto tokens = window * kPage;
  require(r.tier.demotions == window && !r.tier.inFlight() &&
              r.cache.lookup(std::span<const uint32_t>(prompt).first(tokens + 1), {}).resumeBoundary() == tokens,
          "a write or a restore point was lost behind the busy writer");
  r.cache.checkInvariants();
}

// Its tails, closer than a window, hold every block's unit: it takes those of superseded states, oldest first.
TEST(RefusedLanesTakeTheTailsBehindThem) {
  for (const bool ssd : {true, false}) {
    Windowed w({.budgetPages = 32, .ssd = true, .slots = 64, .states = 64});
    const std::vector<uint32_t> prompt = promptOf(9000, 48);
    w.cache.beginRequest(1);
    const auto turn = [&](uint32_t pages) {
      w.cut(1);
      if (!w.admitTokens(1, pages * kPage + 1).granted())
        return false;
      w.cache.publishCommittedBlocks(1, prompt, pages * kPage, {});
      const uint64_t block = w.blockAt(1, pages);
      if (!ssd)
        w.publish(block, ram(), 1);
      else {
        w.publishTiered(block, 1);
        require(w.freeFromCache(test::kInServiceGrowth, {.stateBuffers = 1}).outcome == FreeOutcome::Met &&
                    w.cache.pollTransfers() && w.states().bytes == 0,
                "a turn's state was not written to the SSD");
      }
      w.cache.checkInvariants();
      return true;
    };
    uint32_t pages = 0;
    while (pages < 4 && turn(pages + 1))
      ++pages;
    require(pages == 4 && w.states().entries == 4, "a state left with memory to spare");
    while (pages < 47 && turn(pages + 1))
      ++pages;
    // With every block's unit 32 pages hold 10 blocks, with the window's and two newest tails' 22 or more.
    const auto whole = std::span<const uint32_t>(prompt).first(pages * kPage + 1);
    const CacheLookup newest = w.cache.lookup(whole, {});
    require(pages >= 22 && newest.state && newest.resumeBoundary() == pages * kPage &&
                newest.kvBoundary == pages * kPage && w.states().entries <= 2,
            std::string(ssd ? "with" : "without") + " an SSD cache the lane reached " + std::to_string(pages) +
                " pages, " + std::to_string(w.states().entries) +
                " states behind it: it did not take the tails behind it, or lost its newest state or a block");
    w.cache.checkInvariants();
    w.cache.endRequest(1);
  }
}

// A prompt that changes near its end leaves the chain at a new page each turn. The turns' replay points are never
// superseded, a junction is once the conversation went on past it twice, and the lane needs their units.
TEST(ALaneTakesBackTheTailsOfTurnsThatLeftItsChain) {
  constexpr uint32_t kTurns = 12;
  for (const bool ssd : {true, false}) {
    Windowed w({.ssd = ssd, .slots = 128, .transfers = 16, .states = 64});
    const std::vector<uint32_t> chain = promptOf(8000, 40);
    const auto prompt = [&](uint32_t turn) { return branchOf(chain, turn, 70'000 + turn * 100); };
    for (uint32_t turn = 1; turn <= kTurns; ++turn) {
      w.resume(turn, prompt(turn), turn - 1);
      for (uint32_t pages = turn; pages <= std::min(turn + 1, kTurns); ++pages) {
        w.run(turn, prompt(turn), pages);
        w.publishAt(turn, pages, ssd ? w.tiered() : ram());
      }
      w.cache.endRequest(turn);
    }
    w.resume(100, chain, kTurns);
    w.storage.budgetPages = static_cast<uint32_t>(w.storage.allocatedBytes() / 100);
    const uint32_t before = w.states().entries;
    uint32_t pages = kTurns;
    for (uint32_t attempt = 0; attempt < 512 && pages < 39; ++attempt) {
      w.cut(100);
      const TokenAdmission admission = w.cache.ensureTokens(100, (pages + 1) * kPage + 1);
      if (admission.granted()) {
        w.cache.publishCommittedBlocks(100, chain, ++pages * kPage, {});
        continue;
      }
      const bool gave = w.askLedger(admission).gave();
      if (!w.land() && !gave)
        break;
    }
    // The turns' replay points behind its window that a return to their turns still resumes at.
    uint32_t kept = 0;
    for (uint32_t at = 2; at + Windowed::kWindowPages <= kTurns; ++at)
      kept += w.resumesAt(prompt(at), at + 1);
    const uint32_t all = kTurns - Windowed::kWindowPages - 1, after = w.states().entries;
    require(pages == 39 && after < before && (ssd ? kept == all : kept < all),
            std::string(ssd ? "with" : "without") + " an SSD cache, at the memory limit the lane reached " +
                std::to_string(pages) + " pages, " + std::to_string(after) + " of " + std::to_string(before) +
                " states left, " + std::to_string(kept) +
                " replay points of turns that left its chain still points behind its window");
    w.cache.checkInvariants();
  }
}

// By recency, the head first and never its newest state; the durable point resumes from the SSD.
TEST(ALaneAtTheWallTakesThePointsBehindItAndKeepsItsDurableCopy) {
  for (const uint32_t budget : {40u, 64u}) {
    Windowed w({.budgetPages = budget, .ssd = true, .persistent = true, .slots = 16});
    const std::vector<uint32_t> prompt = promptOf(8000, 24);
    w.cache.beginRequest(1);
    w.step(1, prompt, 2);
    w.cache.noteHead(w.publishAt(1, 2));
    w.step(1, prompt, 4);
    const uint64_t durable = w.publishAt(1, 4, w.tiered());
    require(w.copyAhead(durable) && w.states().diskBytes == 100, "fixture: the point was not made durable");
    w.step(1, prompt, 8);
    w.publishAt(1, 8);
    w.step(1, prompt, 23);
    const auto states = w.states();
    const bool head = w.resumesAt(prompt, 2);
    require(w.resumesAt(prompt, 8), "a lane at the memory limit lost its newest state");
    require(states.diskBytes == 100 && w.resumesAt(prompt, 4) &&
                (budget == 40 ? states.entries == 2 && !head : states.entries == 3 && head && w.resident(durable)),
            budget == 40 ? "the lane did not take the head behind it, or its durable point lost its copy"
                         : "with memory to spare the lane gave up a state");
  }
}

// Two conversations take turns with no SSD cache; memory holds their base pages, newest tails and one lane.
TEST(IdleConversationsKeepTheirBasePagesBeforeTheyLoseAnything) {
  constexpr uint32_t kTurns = 8, kTurn = 3;
  Windowed w({.budgetPages = 72});
  const std::array conversations{promptOf(10'000, kTurns * kTurn), promptOf(30'000, kTurns * kTurn)};
  uint64_t id = 0;
  for (uint32_t pages = kTurn; pages <= kTurns * kTurn; pages += kTurn) {
    for (const std::vector<uint32_t> &chain : conversations) {
      w.resume(++id, std::span<const uint32_t>(chain).first(pages * kPage + 1), pages - kTurn);
      w.step(id, chain, pages);
      w.publishAt(id, pages);
      w.cache.endRequest(id);
      w.cache.checkInvariants();
    }
  }
  for (const std::vector<uint32_t> &chain : conversations) {
    const CacheLookup newest = w.cache.lookup(chain, {});
    require(newest.resumeBoundary() == kTurns * kTurn * kPage && newest.kvBoundary == kTurns * kTurn * kPage,
            "an idle conversation lost its newest state or K/V where giving up its history's units sufficed");
  }
  require(w.units() <= 2 * 2 * Windowed::kWindowPages,
          "the idle conversations kept more units than their newest tails'");
}

// Two lanes at different speeds, a third that resumes onto units about to be passed, and tails that overlap.
TEST(LanesHoldAndLetGoOfUnitsTogether) {
  Windowed w;
  const std::vector<uint32_t> chain = promptOf(12'000, 16);
  const auto holds = [&](uint32_t units, std::initializer_list<uint32_t> points) {
    w.cache.checkInvariants();
    return w.units() == units && std::ranges::all_of(points, [&](uint32_t at) { return w.resumesAt(chain, at); });
  };
  const auto resume = [&](uint64_t id, uint32_t pages) {
    w.resume(id, std::span<const uint32_t>(chain).first(pages * kPage + 1), pages);
  };
  // The cached prefix: four blocks and a state at their end.
  w.cache.beginRequest(1);
  w.step(1, chain, 4);
  const uint64_t prefix = w.publishAt(1, 4);
  w.cache.endRequest(1);
  // Two lanes on it, one a page a command, the other two.
  resume(2, 4);
  resume(3, 4);
  for (uint32_t pages = 5; pages <= 10; ++pages) {
    w.step(2, chain, pages);
    if (pages % 2 == 0)
      w.step(3, chain, 4 + pages / 2);
    w.cache.checkInvariants();
  }
  require(holds(2, {4}), "lanes running past a shared state took or dropped its tail's units");
  // One ends while the other holds its window's units; the state's units stay with the state.
  w.cache.endRequest(2);
  require(holds(2, {4}), "a lane's end took a unit a state holds");
  // A new point is published and resumed, and both states that pinned its units go.
  const uint64_t point = w.publishAt(3, 9);
  w.cache.checkInvariants();
  resume(4, 9);
  w.step(3, chain, 12);
  w.cache.invalidateState(prefix);
  w.cache.invalidateState(point);
  require(holds(0, {}), "units outlived the states that held them");
  // The third lane publishes there again from the units it holds; then a point a block on, whose tail overlaps it.
  w.publishAt(4, 9);
  w.step(4, chain, 10);
  w.publishAt(4, 10);
  require(holds(3, {9, 10}), "points whose tails overlap did not share their units");
  // Two lanes on one chain publish points whose tails overlap, the second at page 12, the third at 11.
  w.publishAt(3, 12);
  w.step(4, chain, 11);
  w.publishAt(4, 11);
  w.cache.checkInvariants();
  w.cache.endRequest(3);
  w.cache.endRequest(4);
  require(holds(5, {10, 11, 12}) && w.activePages() == 0,
          "two lanes' points whose tails overlap did not hold their blocks' units between them");
}

// They part at the head's child or a page further down.
TEST(AHeadConversationsPartBelowStaysAPoint) {
  for (const uint32_t shared : {4u, 5u}) {
    Windowed w;
    const std::vector<uint32_t> a = promptOf(8000, 8);
    const std::vector<uint32_t> b = branchOf(a, shared, 20'000, 8 - shared), c = branchOf(a, 4, 40'000, 4);
    w.start(1, a, 4);
    const uint64_t head = w.publishAt(1, 4);
    w.run(1, a, 8);
    w.publishAt(1, 8);
    w.cache.endRequest(1);
    w.resume(2, b, 4);
    w.run(2, b, 8);
    w.publishAt(2, 8);
    w.cache.endRequest(2);
    require(w.states().entries == 3 && w.cache.newestPoint(head) && w.resumesAt(c, 4),
            "conversations that part " + std::to_string(shared - 4) +
                " page(s) below their head superseded the head's state");
    w.cache.checkInvariants();
  }
}

// A reply's end that the next prompt left is history; the two newest replay points and the newest reply's end stay.
TEST(ReplyStatesNoPromptRenderedThroughAreHistory) {
  constexpr uint32_t kTurns = 6;
  Windowed w;
  const std::vector<uint32_t> prompts = promptOf(8000, kTurns + 1);
  std::vector<uint64_t> states;
  for (uint32_t turn = 1; turn <= kTurns; ++turn) {
    w.resume(turn, std::span<const uint32_t>(prompts).first(turn * kPage + 1), turn - 1);
    w.run(turn, prompts, turn);
    states.push_back(w.publishAt(turn, turn));
    // The reply: a page of its own after the prompt, whose last state ends ordinary.
    w.run(turn, branchOf(prompts, turn, 50'000 + turn * 100), turn + 1);
    w.cache.noteReply(turn, turn);
    states.push_back(w.publishAt(turn, turn + 1));
    w.cache.endRequest(turn);
  }
  require(w.states().entries == 2 * kTurns, "fixture: a state left with memory to spare");
  require(w.newestPoints(states) == 3 && w.cache.newestPoint(states.back()) &&
              w.cache.newestPoint(states[states.size() - 4]),
          std::to_string(w.newestPoints(states)) + " of " + std::to_string(states.size()) +
              " states stay points: the reply states no prompt rendered through are nobody's history");
  w.cache.checkInvariants();
}

// Pages of a reply below its last state, whose own states were refused memory, do not show that a prompt rendered it.
TEST(AReplysPagesBelowItsStateRenderNothing) {
  Windowed w;
  const std::vector<uint32_t> tokens = promptOf(8000, 7);
  std::vector<uint64_t> states;
  w.cache.beginRequest(1);
  for (const uint32_t pages : {2, 4, 6}) {
    w.run(1, tokens, pages);
    states.push_back(w.publishAt(1, pages));
  }
  w.run(1, tokens, 7);
  w.cache.noteReply(1, 4);
  w.cache.endRequest(1);
  require(w.cache.newestPoint(states.front()), "a reply's page without a state made an older point history");
  w.cache.checkInvariants();
}

// Each turn resumes at the last, publishes its replay point and decodes a reply of a page.
struct RenderedTurns : Windowed {
  using Tokens = std::vector<uint32_t>;
  // Returns the replay point and the reply's end, and appends the reply's page, tokens from `replyFirst`.
  std::pair<uint64_t, uint64_t> turn(uint64_t request, Tokens &tokens, uint32_t replyFirst) {
    const auto pages = static_cast<uint32_t>(tokens.size() / kPage);
    const CacheLookup lookup = cache.lookup(asked(tokens), {});
    if (lookup.state)
      restore(request, lookup);
    else
      cache.beginRequest(request);
    run(request, tokens, pages);
    const uint64_t replay = blockAt(request, pages);
    if (!resident(replay))
      publishAt(request, pages);
    say(tokens, replyFirst, 1);
    run(request, asked(tokens), pages + 1);
    cache.noteReply(request, pages);
    const uint64_t end = publishAt(request, pages + 1);
    cache.endRequest(request);
    return {replay, end};
  }
  // `pages` pages of a user message from `first`.
  static void say(Tokens &tokens, uint32_t first, uint32_t pages) {
    const Tokens message = tokensFrom(first, pages * kPage);
    tokens.insert(tokens.end(), message.begin(), message.end());
  }
  static Tokens asked(Tokens tokens) {
    tokens.push_back(1);
    return tokens;
  }
  // Where a prompt resumes: the boundary of the state it finds, 0 for none.
  uint32_t resumes(const Tokens &tokens) { return cache.lookup(asked(tokens), {}).resumeBoundary(); }
  // A claim of as many state buffers as there are states history, which the walk takes first.
  void releaseHistory(std::span<const uint64_t> states) {
    if (const auto history = static_cast<uint32_t>(states.size()) - newestPoints(states))
      static_cast<void>(freeFromCache(test::kInServiceGrowth, {.stateBuffers = history}));
  }
};

// No later prompt went on from the side request, so after a shortage the next turn still resumes at the tip.
TEST(ASideRequestFromTheTipLeavesTheTipAPoint) {
  RenderedTurns w;
  RenderedTurns::Tokens tokens = tokensFrom(10'000, 4 * kPage);
  const auto [first, firstEnd] = w.turn(1, tokens, 20'000);
  w.say(tokens, 11'000, 2);
  const auto [tip, tipEnd] = w.turn(2, tokens, 21'000);
  // The recall: the conversation to the tip's prompt and a question of a page, beside its reply.
  RenderedTurns::Tokens recall(tokens.begin(), tokens.begin() + 7 * kPage);
  w.say(recall, 30'000, 1);
  const auto [side, sideEnd] = w.turn(3, recall, 31'000);
  require(w.cache.newestPoint(tip), "the tip's replay point went history once a side request went on from it");
  w.releaseHistory(std::array{first, firstEnd, tip, tipEnd, side, sideEnd});
  w.say(tokens, 12'000, 1);
  require(w.resumes(tokens) >= 7 * kPage, "the conversation's next turn resumed at " +
                                              std::to_string(w.resumes(tokens)) +
                                              " tokens, not at the tip's replay point, after a side request");
  w.cache.checkInvariants();
}

// The side answer is too short to fill a block of its own.
TEST(AShortSideAnswerFromTheTipLeavesTheTipAPoint) {
  RenderedTurns w;
  const auto extended = [](RenderedTurns::Tokens tokens, uint32_t first, uint32_t count) {
    const RenderedTurns::Tokens more = tokensFrom(first, count);
    tokens.insert(tokens.end(), more.begin(), more.end());
    return tokens;
  };
  const RenderedTurns::Tokens tip = tokensFrom(10'000, 4 * kPage + 20);
  w.start(1, tip, 4);
  const uint64_t point = w.publishAt(1, 4);
  RenderedTurns::Tokens replied = extended(tip, 21'000, 16);
  w.run(1, w.asked(replied), 5);
  w.cache.noteReply(1, 4);
  w.cache.noteReplyStart(1, static_cast<uint32_t>(tip.size()));
  w.cache.endRequest(1);
  const RenderedTurns::Tokens side = extended(tip, 30'000, 25);
  w.resume(2, side, 4);
  w.run(2, side, 5);
  const uint64_t sidePoint = w.publishAt(2, 5);
  w.cache.endRequest(2);
  require(w.cache.newestPoint(point),
          "the tip's replay point went history once a side question with a short answer went on from it");
  w.releaseHistory(std::array{point, sidePoint});
  w.say(replied, 12'000, 1);
  require(w.resumes(replied) >= 4 * kPage, "the conversation's next turn resumed at " +
                                               std::to_string(w.resumes(replied)) +
                                               " tokens, not at the tip's replay point, after a side question");
  w.cache.checkInvariants();
}

// The replaced message's replay point has not gone on.
TEST(AnEditOfTheLastMessageResumesAtThePreviousReplysEnd) {
  RenderedTurns w;
  RenderedTurns::Tokens tokens = tokensFrom(10'000, 4 * kPage);
  const auto [first, firstEnd] = w.turn(1, tokens, 20'000);
  RenderedTurns::Tokens edit = tokens;
  w.say(tokens, 11'000, 2);
  RenderedTurns::Tokens again = tokens;
  const auto [last, lastEnd] = w.turn(2, tokens, 21'000);
  // A retry of the last turn: its prompt again, a sibling reply.
  const auto [retried, retryEnd] = w.turn(3, again, 22'000);
  require(retried == last && w.cache.newestPoint(firstEnd),
          "a retry's sibling reply made its prompt a point a request went on from");
  w.releaseHistory(std::array{first, firstEnd, last, lastEnd, retryEnd});
  w.say(edit, 13'000, 2);
  require(w.resumes(edit) == 5 * kPage, "an edit of the last message resumed at " + std::to_string(w.resumes(edit)) +
                                            " tokens, not at the reply's end before it");
  w.cache.checkInvariants();
}

// Each turn drops the message at the prompt's end of the turn before it, so it resumes at the junction, not at the
// replay point: also with a side branch two requests deep from the same junction.
TEST(ARunningTurnsReplayPointLeavesItsJunctionAPoint) {
  for (const bool forked : {false, true}) {
    Rig r({.pages = 64});
    const std::vector<uint32_t> conversation = promptOf(1000, 8);
    // Turn `turn`: the conversation's first turn + 3 pages and a page of its own trailing message.
    const auto prompt = [&](uint32_t turn) { return branchOf(conversation, turn + 3, 50'000 + turn * 100); };
    // A request of `tokens` resumes at `from` pages, runs its prompt of `pages`, publishes the junction at `junction`
    // pages if any and its replay point, which it uses until it ends, as the engine does
    // (Engine::publishStateBoundary).
    std::optional<StateUse> use;
    const auto run = [&](uint64_t id, const std::vector<uint32_t> &tokens, uint32_t from, uint32_t junction = 0) {
      const auto pages = static_cast<uint32_t>(tokens.size() / kPage);
      r.resume(id, tokens, from);
      r.run(id, tokens, pages);
      if (junction)
        r.publish(r.blockAt(id, junction), ram(), id);
      use.emplace(r.cache.useState(r.blockAt(id, pages)));
      r.publish(r.blockAt(id, pages), ram(), id);
    };
    const auto end = [&](uint64_t id) {
      r.cache.endRequest(id);
      use.reset();
    };
    run(1, prompt(1), 0);
    end(1);
    // The second turn leaves the first after its 4 pages, where it publishes the junction.
    run(2, prompt(2), 0, 4);
    const uint64_t junction = r.blockAt(2, 4);
    end(2);
    if (forked) {
      const std::vector<uint32_t> side = branchOf(conversation, 4, 70'000, 4);
      run(20, branchOf(side, 6, 70'000 + 2 * kPage, 0), 4);
      end(20);
      run(21, side, 6);
      end(21);
    }
    // The third leaves the second a page past it, too near for a junction.
    run(3, prompt(3), 4);
    const bool point = r.cache.newestPoint(junction);
    const ClaimSpec capture{
        .cls = ClaimClass::Optional, .requestId = 3, .reach = ReclaimClass::Ordinary, .timing = NeedTiming::Immediate};
    require(r.freeFromCache(capture, {.stateBuffers = 1}).gave(), "fixture: the capture's claim took no state");
    end(3);
    const CacheLookup next = r.cache.lookup(prompt(4), {});
    require(point && next.resumeBoundary() == 4 * kPage && !next.lostState,
            std::string(forked ? "with a side branch below it, " : "") +
                (point ? "" : "the running turn's replay point left the junction it resumed at history; ") +
                "after a capture of its reply at the memory wall, the next turn resumed at " +
                std::to_string(next.resumeBoundary()) + " tokens, not at the junction");
    r.cache.checkInvariants();
  }
}

// Two requests going on from a point move the conversation on; where two conversations part, the point is kept again.
TEST(AConversationGoingOnTwiceMakesItsPointsHistory) {
  RenderedTurns w;
  const auto point = [&](uint64_t block) { return w.cache.newestPoint(block); };
  RenderedTurns::Tokens tokens = tokensFrom(10'000, 4 * kPage);
  const auto [first, firstEnd] = w.turn(1, tokens, 20'000);
  w.say(tokens, 11'000, 1);
  const auto [second, secondEnd] = w.turn(2, tokens, 21'000);
  require(point(firstEnd) && !point(first),
          "fixture: one turn on, the reply's end before it went history or its prompt's point stayed");
  // A sub-conversation from the second turn's replay point, two requests deep.
  RenderedTurns::Tokens side(tokens.begin(), tokens.begin() + 6 * kPage);
  w.say(side, 30'000, 1);
  const auto [sideFirst, sideFirstEnd] = w.turn(3, side, 31'000);
  w.say(side, 32'000, 1);
  w.turn(4, side, 33'000);
  require(!point(second) && point(sideFirstEnd),
          "a sub-conversation that went on two requests deep did not supersede the main line's point it left");
  w.say(tokens, 12'000, 1);
  const auto [third, thirdEnd] = w.turn(5, tokens, 22'000);
  require(point(secondEnd) && !point(firstEnd),
          "the main line's next turn did not make the reply's end before the last prompt history");
  w.say(tokens, 13'000, 1);
  w.turn(6, tokens, 23'000);
  require(point(second) || point(secondEnd), "two conversations that both went on from one point left it history");
  require(!point(secondEnd) && point(thirdEnd) && !point(third), "the main line going on twice past a point kept it");
  w.cache.checkInvariants();
}

// A growing system message ends its head a page further each turn; one point is kept.
TEST(AHeadThatMovesWithItsConversationIsHistoryBehindIt) {
  Windowed w;
  const std::vector<uint32_t> prompt = promptOf(8000, 8);
  std::vector<uint64_t> heads;
  w.cache.beginRequest(1);
  for (uint32_t turn = 1; turn <= 8; ++turn) {
    w.run(1, prompt, turn);
    heads.push_back(w.publishAt(1, turn));
    w.cache.noteHead(heads.back());
  }
  w.cache.endRequest(1);
  require(w.newestPoints(heads) == 1 && w.cache.newestPoint(heads.back()),
          std::to_string(w.newestPoints(heads)) + " of the conversation's 8 heads stay points");
  w.cache.checkInvariants();
}

// Two conversations fork from one prompt, and only one has gone on.
TEST(ASiblingReplyIsNoOrphanWhileItsConversationMayGoOn) {
  Windowed w;
  const std::vector<uint32_t> prompt = promptOf(8000, 4);
  // Conversation `id`: the prompt's four pages, then a reply of a page of its own, then `more` pages of a next turn.
  const auto tokens = [&](uint32_t id, uint32_t more) { return branchOf(prompt, 4, 50'000 + id * 1000, 1 + more); };
  const auto reply = [&](uint64_t request) {
    w.run(request, tokens(request, 0), 5);
    w.cache.noteReply(request, 4);
    const uint64_t end = w.publishAt(request, 5);
    w.cache.endRequest(request);
    return end;
  };
  w.start(1, prompt, 4);
  const uint64_t replay = w.publishAt(1, 4), firstReply = reply(1);
  w.resume(2, prompt, 4);
  reply(2);
  // The second conversation's next turn renders its reply back and goes on two pages.
  w.resume(3, tokens(2, 2), 5);
  w.run(3, tokens(2, 2), 7);
  w.publishAt(3, 7);
  w.cache.endRequest(3);
  require((w.cache.newestPoint(firstReply) || w.cache.newestPoint(replay)) &&
              w.cache.lookup(tokens(1, 2), {}).resumeBoundary() >= 4 * kPage,
          "the first conversation's reply's end and its prompt's replay point both went history once its sibling had "
          "gone on");
  w.cache.checkInvariants();
}

// The second app's system message extends the first's.
TEST(AHeadWithAnotherAppsHeadBelowItStaysAHead) {
  Windowed w;
  const std::vector<uint32_t> longer = promptOf(8000, 8), shorter = branchOf(longer, 3, 30'000, 3);
  // The first app: a head of three pages, a conversation to page 6.
  w.start(1, shorter, 3);
  const uint64_t head = w.publishAt(1, 3);
  w.cache.noteHead(head);
  w.run(1, shorter, 6);
  w.publishAt(1, 6);
  w.cache.endRequest(1);
  // The second app: its head at page 5, on the first's chain as far as page 3, and a conversation to page 8.
  w.resume(2, longer, 3);
  w.run(2, longer, 5);
  w.cache.noteHead(w.publishAt(2, 5));
  w.run(2, longer, 8);
  w.publishAt(2, 8);
  w.cache.endRequest(2);
  require(w.cache.newestPoint(head) && w.cache.lookup(branchOf(longer, 3, 60'000), {}).resumeBoundary() == 3 * kPage,
          "the first app's head went history because another app's head lies below it");
  w.cache.checkInvariants();
}

// A head one conversation has used: its later turns supersede each other, not the head.
TEST(AHeadOneConversationUsedOutlastsItsTurns) {
  Windowed w;
  const std::vector<uint32_t> first = promptOf(8000, 8);
  std::vector<uint64_t> states;
  w.cache.beginRequest(1);
  for (const uint32_t pages : {3u, 5u, 6u, 8u}) {
    w.run(1, first, pages);
    states.push_back(w.publishAt(1, pages));
    if (pages == 3)
      w.cache.noteHead(states.back());
  }
  w.cache.endRequest(1);
  // The request has ended: its last point supersedes nothing, so the one before it stays a point too.
  require(w.newestPoints(states) == 3 && w.cache.newestPoint(states[0]) && w.cache.newestPoint(states[2]) &&
              w.cache.newestPoint(states[3]) && w.resumesAt(first, 8) &&
              w.cache.lookup(branchOf(first, 3, 40'000), {}).resumeBoundary() == 3 * kPage,
          "of a head one conversation used and its turns, " + std::to_string(w.newestPoints(states)) +
              " stay points (the head and the newest two turns should)");
  w.cache.checkInvariants();
}

// The second conversation that went on from a head settles that it stays, however many more did.
TEST(AHeadIsJudgedByTwoOfItsConversations) {
  constexpr uint32_t kShared = 4, kPages = 20;
  const auto visits = [](uint32_t conversations) {
    Rig r({.pages = conversations * (kPages + 4), .extentPages = 4});
    const std::vector<uint32_t> shared = promptOf(1, kShared);
    uint64_t head = 0;
    for (uint64_t id = 1; id <= conversations; ++id) {
      r.start(id, branchOf(shared, kShared, static_cast<uint32_t>(id) * 10'000, kPages - kShared), kPages);
      head = r.blockAt(id, kShared);
      if (id == 1)
        r.publish(head, ram(), id);
      r.publish(r.blockAt(id, kPages), ram(), id);
      r.cache.endRequest(id);
    }
    r.cache.noteHead(head);
    const uint64_t from = r.cache.reachVisits();
    require(r.cache.newestPoint(head), "the head of " + std::to_string(conversations) + " conversations went history");
    return r.cache.reachVisits() - from;
  };
  require(visits(4) == visits(32), "the head of 4 conversations was judged in " + std::to_string(visits(4)) +
                                       " visits, that of 32 in " + std::to_string(visits(32)));
}

// A running request that has reached no point yet still resumes at the one it came from, wherever its chain ends.
TEST(APointStaysWhileARequestThatReachedNoneRunsBelowIt) {
  Windowed w;
  const std::vector<uint32_t> first = promptOf(8000, 8), second = branchOf(first, 4, 30'000, 4);
  w.start(1, first, 3);
  const uint64_t point = w.publishAt(1, 3);
  for (const uint32_t pages : {6u, 8u}) {
    w.run(1, first, pages);
    w.publishAt(1, pages);
  }
  w.cache.endRequest(1);
  require(!w.cache.newestPoint(point), "fixture: the conversation did not leave its first point behind");
  w.resume(2, second, 3);
  // At the point, on the first conversation's page 4, and on one and two pages of its own.
  for (const uint32_t pages : {3u, 4u, 5u, 6u}) {
    w.run(2, second, pages);
    require(w.cache.newestPoint(point),
            "a point went history under a running request at page " + std::to_string(pages));
  }
  w.cache.endRequest(2);
  require(!w.cache.newestPoint(point), "a request that ended without a point keeps the one it came from");
  w.cache.checkInvariants();
}

// The shared block is not the reply's, so prompts that render the reply otherwise leave only the newest points.
TEST(AReplyLeftInsideTheBlockItSharesWithItsPromptIsHistory) {
  constexpr uint32_t kTurns = 6, kHalf = kPage / 2;
  Windowed w;
  const std::vector<uint32_t> chain = promptOf(8000, kTurns + 2);
  std::vector<uint64_t> states;
  for (uint32_t turn = 1; turn <= kTurns; ++turn) {
    std::vector<uint32_t> tokens(chain.begin(), chain.begin() + turn * kPage + kHalf);
    const auto prompt = static_cast<uint32_t>(tokens.size());
    w.resume(turn, tokens, turn - 1);
    w.run(turn, tokens, turn);
    states.push_back(w.publishAt(turn, turn));
    // The reply: the other half of the prompt's last page, a page of its own, and a token.
    const std::vector<uint32_t> reply = tokensFrom(50'000 + turn * 100, kHalf + kPage + 1);
    tokens.insert(tokens.end(), reply.begin(), reply.end());
    w.run(turn, tokens, turn + 2);
    w.cache.noteReply(turn, turn + 1);
    w.cache.noteReplyStart(turn, prompt);
    states.push_back(w.publishAt(turn, turn + 2));
    w.cache.endRequest(turn);
  }
  require(w.states().entries == 2 * kTurns, "fixture: a state left with memory to spare");
  // The newest replay point and reply end, and the replay point before it, which the next request resumes at if the
  // newest turn was a side question, a retry or an edit.
  require(w.newestPoints(states) == 3 && w.cache.newestPoint(states.back()),
          std::to_string(w.newestPoints(states)) + " of " + std::to_string(states.size()) +
              " states stay points of a conversation whose replies were left inside the page they share");
  w.cache.checkInvariants();
}

// A need of pages writes the window parts of its tail; a resume reads them into the lane's own pages.
TEST(APointOnTheSsdHoldsItsWindowAsPartsOrUnits) {
  for (const bool straight : {false, true}) {
    const std::string how = straight ? "published straight to the SSD: " : "reclaimed to the SSD: ";
    Windowed w({.ssd = true, .slots = 16, .transfers = 8});
    const std::vector<uint32_t> prompt = promptOf(4100, 4);
    w.start(1, prompt, 4);
    if (straight)
      require(w.publishToDisk(w.blockAt(1, 4), false, 1) && w.cache.pollTransfers(), how + "publication refused");
    else
      w.publishAt(1, 4, w.tiered());
    w.cache.endRequest(1);
    if (!straight)
      w.stateToDisk();
    require(w.tier.demotions == 0 && w.states().bytes == 0 && w.states().diskBytes == 100 && w.units() == 2,
            how + "the point's state did not go to the SSD alone, its tail's units held in memory");
    w.cache.checkInvariants();
    // A need of the units' pages writes their window and base parts, which frees the units.
    w.tailsToDisk();
    require(w.units() == 0 && w.cachedPages() == 4 && w.states().entries == 1 && w.states().diskBytes == 100 &&
                w.tier.writes.size() == 2 && w.tier.writes[0].parts == (kBase | kWindow) &&
                w.tier.writes[1].parts == (kBase | kWindow),
            how + "the need did not take the units by writing their window parts, the point and the base pages kept");
    w.cache.checkInvariants();
    // The resume reads the state and the tail's window parts alone.
    w.cache.beginRequest(2);
    {
      const CacheLookup resume = w.cache.lookup(prompt, {});
      checkWindowReadAdmission(w, 2, resume, 2 * Windowed::kUnitPages);
      require(resume.resumeBoundary() == 4 * kPage && w.admitRestore(2, resume).granted(),
              how + "the demoted point did not resume");
    }
    const PageTableState table = w.cache.pageTable(2);
    require(w.tier.restoredParts == std::vector<kv::Components>{kWindow, kWindow} &&
                table.windows[0][1] == kv::kAbsentPage && table.windows[0][2] != kv::kAbsentPage &&
                table.windows[1][3] != kv::kAbsentPage && w.restoring(2) == KvRestoreStatus::Pending,
            how + "the resume did not read its tail's window parts alone into the lane's pages");
    w.land();
    require(w.restoring(2) == KvRestoreStatus::None && w.units() == 0,
            how + "the window parts' reads did not land, or the blocks took the lane's units with no point in memory");
    w.cut(2);
    w.cache.checkInvariants();
    w.cache.endRequest(2);
    w.cache.checkInvariants();
  }
}

// While a request waits its pages stay in place; once the read lands compaction moves them with it.
TEST(ACompactionLeavesThePagesAWindowPartsReadTouches) {
  Windowed w({.ssd = true, .slots = 16, .transfers = 8});
  const std::vector<uint32_t> prompt = promptOf(4100, 4);
  w.pointOnDisk(prompt, 4);
  w.resume(2, prompt, 4);
  const CacheLookup pinned = w.cache.lookup(prompt, {});
  require(w.restoring(2) == KvRestoreStatus::Pending, "fixture: the resume did not read its tail's window parts");
  const PageTableState table = w.cache.pageTable(2);
  std::set<uint32_t> touched;
  for (uint32_t index = 2; index < 4; ++index)
    touched.insert({table.pages[index], table.windows[0][index], table.windows[1][index]});
  const uint32_t deepest = table.pages[3];
  while (w.releaseStep().gave()) {
  }
  require(std::ranges::none_of(w.moves(), [&](const auto &move) { return touched.contains(move.first); }),
          "a compaction moved a page a window part's read touches");
  require(w.land() && w.restoring(2) == KvRestoreStatus::None, "the reads did not land");
  const size_t moved = w.moves().size();
  require(w.releaseStep().gave() && w.moves().size() == moved + 1 &&
              w.moves().back() == std::pair{deepest, w.pages(2)[3]},
          "once the reads landed, a need did not empty the extent of the deepest block's base page");
  w.cache.checkInvariants();
  w.cache.endRequest(2);
  w.cache.checkInvariants();
}

// The tier is not asked for the poisoned block, and the next waiting read takes the failed one's place. With
// `cancelled` the failed read's lane is gone, and the waiting lane reads the whole blocks. With `ends` the waiting lane
// ends then, with both before it hears of the failure.
TEST(AReadThatWaitsFailsWithAnotherLanesReadOfItsBlock) {
  for (const auto [cancelled, ends] : {std::pair{false, false}, {false, true}, {true, false}, {true, true}}) {
    Windowed w({.ssd = true, .slots = 16, .transfers = 8});
    const std::vector<uint32_t> prompt = promptOf(4100, 4);
    w.pointOnDisk(prompt, 4);
    const uint32_t free = w.pool.freePageCount();
    w.resume(2, prompt, 4);
    require(w.tier.restores == 2, "fixture: the first lane did not read its tail's two window parts");
    const auto failing = w.tier.transfers[w.tier.transfers.size() - 2];
    const uint32_t other = w.tier.restoredPages.back();
    if (cancelled) {
      w.cache.endRequest(2);
      for (int step = 0; step < 16 && w.cachedPages(); ++step)
        static_cast<void>(w.takeStep(test::kInServiceGrowth, {.pages = 40}));
      require(w.cachedPages() <= 2, "fixture: the cancelled lane's tail did not leave memory");
    }
    // The tier is full: the second lane's reads of the same blocks wait.
    w.tier.transferLimit = w.tier.inFlight();
    w.resume(3, prompt, 4);
    require(w.tier.restores == 2 && w.restoring(3) == KvRestoreStatus::Pending,
            "fixture: the second lane's reads did not wait for the tier");
    // The first lane's read of the first block fails, which frees its place. Whole blocks are read before window parts,
    // so their waiting reads see the failure in the next poll.
    failing->ready = true;
    failing->success = false;
    w.poll();
    if (ends)
      w.cache.endRequest(3);
    w.poll();
    if (!ends)
      require(
          (cancelled || (w.restoring(2) == KvRestoreStatus::Failed && w.tier.restoredPages.back() == other)) &&
              w.restoring(3) == KvRestoreStatus::Failed && w.tier.restores == 3 &&
              w.cache.snapshot().kvTier.restoreFailures == 1 && !w.cache.snapshot().kvTier.restores,
          "the waiting read of the block whose read failed did not fail with it, or the other block's did not start (" +
              std::to_string(w.tier.restores) + " reads started)");
    w.land();
    if (!cancelled)
      w.cache.endRequest(2);
    if (!ends) {
      w.cache.endRequest(3);
      require(w.cache.snapshot().kvTier.restores == 2 && w.pool.freePageCount() == free + 2 && w.cachedPages() == 2,
              "the read that failed waiting kept its unit pages, or the poisoned block and the one below it kept their "
              "base pages");
    }
    w.cache.checkInvariants();
  }
}

// A writer moved the blocks onto its own pages, so their copies count as redundant although a lane waits to read them.
TEST(TheQuotaSparesTheCopiesAWaitingReadNeeds) {
  Windowed w({.ssd = true, .transfers = 16, .quota = 10000});
  const std::vector<uint32_t> prompt = promptOf(4100, 8);
  // Two points on the SSD, their tails' window parts too; the deeper one still needs the first four blocks.
  w.start(1, prompt, 8);
  for (const uint32_t pages : {4u, 8u})
    w.publishAt(1, pages, w.tiered());
  w.cache.endRequest(1);
  while (w.states().bytes)
    w.stateToDisk();
  w.tailsToDisk();
  w.tier.transferLimit = 0;
  w.resume(2, std::span<const uint32_t>(prompt).first(4 * kPage + 1), 4);
  require(!w.tier.restores && w.restoring(2) == KvRestoreStatus::Pending,
          "fixture: the lane's reads of its tail's window parts do not wait for the tier");
  w.start(3, prompt, 4);
  w.budget->setLimitBytes(0);
  w.cache.keepDiskLimit();
  require(!w.states().entries && w.diskBlocks() == 2,
          "the quota did not give up all but the two copies that the lane waits to read");
  w.tier.transferLimit = 16;
  w.poll();
  w.land();
  w.cache.keepDiskLimit();
  require(w.tier.restores == 2 && w.restoring(2) == KvRestoreStatus::None && !w.tier.slots,
          "the waiting reads did not land, or their copies stayed after");
  w.cache.endRequest(2);
  w.cache.endRequest(3);
  w.cache.checkInvariants();
}

// The copy moves another state out, whose tail shared a block; the lane then gives that unit.
TEST(APromotionTakesItsTailAfterItsCopyReclaims) {
  Windowed w({.ssd = true, .slots = 32, .transfers = 16});
  const std::vector<uint32_t> prompt = promptOf(4500, 5);
  const uint64_t point = w.pointOnDisk(prompt, 4);
  const auto promote = [&](uint64_t id, const std::function<void()> &reclaim) {
    const CacheLookup resume = w.cache.lookup(std::span<const uint32_t>(prompt).first(4 * kPage + 1), {});
    w.restore(id, resume);
    w.land();
    w.cache.promoteState(resume, [&] { return reclaim(), ram(); }, id);
    require(w.resident(point), "the point was not promoted");
    w.cache.checkInvariants();
  };
  // A conversation resumes there, the point promoted, and goes on a block; its state at the fifth block holds the
  // fourth block's unit. The point leaves memory again: its copy stands, and the third block's unit goes.
  promote(2, [] {});
  w.run(2, prompt, 5);
  w.publishAt(2, 5, w.tiered());
  w.cache.endRequest(2);
  require(w.stateStep().gave() && !w.resident(point), "fixture: the point did not leave memory");
  w.land();
  // A second conversation resumes at the point. Its promotion's copy moves the deeper state to the SSD.
  promote(3, [&] {
    require(w.stateStep().gave(), "the copy's claim took no state");
    w.land();
  });
  w.cache.endRequest(3);
  w.cache.checkInvariants();
}

// Else it would free nothing and count as a rewrite.
TEST(AWriteMakesNoRoomFromItsOwnCopy) {
  Windowed w({.ssd = true, .transfers = 16, .quota = 1 << 20});
  const auto copyAhead = [&](uint64_t id, uint32_t pages) {
    w.start(id, promptOf(4000 + 700 * static_cast<uint32_t>(id), pages), pages);
    const uint64_t point = w.publishAt(id, pages, w.tiered());
    require(w.copyAhead(point), "fixture: a point was not copied ahead");
    w.cache.endRequest(id);
    return point;
  };
  const uint64_t point = copyAhead(1, 2);
  require(w.stateStep().gave() && !w.resident(point) && w.units() == 2,
          "fixture: the point did not leave memory, its tail's units held");
  copyAhead(2, 4);
  w.budget->setLimitBytes(w.budget->usedBytes());
  const size_t writes = w.tier.writes.size();
  static_cast<void>(w.takeStep(test::kInServiceGrowth, {.pages = Windowed::kUnitPages}));
  w.land();
  require(w.tier.writes.size() == writes + 1 && w.tier.writes.back().parts == kWindow &&
              w.cache.snapshot().kvTier.rewrites == 0 && w.states().entries == 2,
          "the write of a window part into its block's copy took room from that copy");
  w.cache.checkInvariants();
}

// A temporary tier writes window parts only when the units must leave memory.
TEST(ACopyAheadWritesItsOwnTailOnAPersistentTierAlone) {
  for (const bool persistent : {true, false}) {
    Windowed w({.ssd = true, .persistent = persistent, .slots = 32, .transfers = 16});
    w.start(1, promptOf(4300, 8), 8);
    w.publishAt(1, 4, w.tiered());
    require(w.copyAhead(w.publishAt(1, 8, w.tiered())), "the point was not copied ahead");
    std::vector<kv::Components> parts(8, 0);
    const Pages pages = w.pages(1);
    for (size_t write = 0; write < w.tier.writes.size(); ++write)
      parts.at(std::ranges::find(pages, w.tier.blocks[write].front()) - pages.begin()) |= w.tier.writes[write].parts;
    std::vector<kv::Components> expected(8, kBase);
    if (persistent)
      expected[6] = expected[7] = kBase | kWindow;
    require(parts == expected, std::string(persistent ? "persistent" : "temporary") +
                                   ": the copy ahead did not write the chain's base parts and, on a persistent tier "
                                   "alone, its own tail's window parts");
    w.cache.endRequest(1);
    w.cache.checkInvariants();
  }
}

// The branch point behind it goes to the SSD, and a return to it resumes there.
TEST(ALaneAtTheWallDemotesThePointsBehindIt) {
  Windowed w({.budgetPages = 28, .ssd = true, .slots = 32, .transfers = 16, .states = 8});
  const std::vector<uint32_t> shared = promptOf(4700, 4);
  const std::vector<uint32_t> parted = branchOf(shared, 4, 20'000, 2), running = branchOf(shared, 4, 30'000, 8);
  // The parted branch went on from the turn to a point of its own (a finished request's last point alone supersedes
  // nothing): two points, which the SSD takes too.
  w.cache.beginRequest(2);
  for (const uint32_t pages : {4u, 5u, 6u}) {
    w.run(2, parted, pages);
    w.publishAt(2, pages, w.tiered());
  }
  w.cache.endRequest(2);
  w.cache.beginRequest(1);
  w.step(1, running, 8);
  w.cut(1);
  const uint64_t newest = w.publishAt(1, 8, w.tiered());
  bool granted = false;
  for (int step = 0; step < 32 && !granted; ++step) {
    const TokenAdmission admission = w.cache.ensureTokens(1, 10 * kPage + 1);
    granted = admission.granted();
    if (!granted)
      static_cast<void>(w.takeStep(test::kInServiceGrowth, {.pages = admission.additionalPages}));
    w.land();
  }
  require(granted && w.resident(newest), "the lane's growth was not met, or its own newest point left memory");
  w.cache.checkInvariants();
  w.cache.endRequest(1);
  require(w.resumesAt(parted, 4), "the turn behind the lane was deleted, not demoted to the SSD");
  w.cache.checkInvariants();
}

// With the write budget spent, units held for a point on the SSD whose window parts are not written cannot leave
// through a write: a need of their pages gives that point up, and its units free with no write.
TEST(ASpentWriteBudgetGivesUpAnSsdPointsUnwrittenUnits) {
  test::WriteBudget writes;
  Windowed w({.ssd = true, .transfers = 8, .budget = writes.budget});
  w.control->writeBudget = writes.budget;
  w.start(1, promptOf(4900, 4), 4);
  w.publishAt(1, 4, w.tiered());
  w.cache.endRequest(1);
  w.stateToDisk();
  require(w.units() == 2, "fixture: the point did not go to the SSD with its tail's units in memory");
  writes.spend();
  w.tailsToDisk();
  require(w.units() == 0 && w.tier.demotions == 0 && w.states().entries == 0,
          "a spent budget wrote the units, or kept the point on units it cannot write");
  w.cache.checkInvariants();
}

// Conversations of `lengths` pages, a point every `stride`, the last still running; a persistent SSD copies each.
struct DeepCache : Rig {
  uint64_t request = 0;
  uint32_t blocks = 0, points = 0;

  DeepCache(const RigOptions &options, std::initializer_list<uint32_t> lengths, uint32_t stride = 64) : Rig(options) {
    for (const uint32_t pages : lengths) {
      if (request)
        cache.endRequest(request);
      const std::vector<uint32_t> prompt = promptOf(static_cast<uint32_t>(++request) * 1'000'000, pages);
      begin(request, pages * kPage + 1);
      for (uint32_t at = stride; at <= pages; at += stride, ++points) {
        cache.publishCommittedBlocks(request, prompt, at * kPage, {});
        publish(blockAt(request, at), options.ssd ? tiered() : ram(), request);
        if (options.persistent)
          copyAhead(blockAt(request, at));
      }
      cache.publishCommittedBlocks(request, prompt, pages * kPage, {});
      blocks += pages;
    }
  }
  void finish() {
    landAll();
    cache.endRequest(request);
    cache.checkInvariants();
  }
};
RigOptions deepOptions(uint32_t pages, bool ssd, CacheWindowPolicy window = {32, 2}) {
  return {.pages = pages,
          .extentPages = 64,
          .runway = 4,
          .ssd = ssd,
          .persistent = ssd,
          .transfers = 64,
          .quota = ssd ? uint64_t{1} << 20 : 0,
          .window = window,
          .states = 1000};
}

// A peek, a take and a claim visit at most a constant times the blocks and tails held, whatever the size.
TEST(TheWalkOfAFullPersistentCacheCostsWhatItHolds) {
  for (const uint32_t scale : {1u, 2u, 3u}) {
    DeepCache c(deepOptions(16384 * scale, true), {812 * scale, 1062 * scale, 1312 * scale});
    const uint64_t holds = c.blocks + uint64_t{c.points} * 32;
    const VictimQuery query = test::query(test::kInServiceGrowth, {.pages = 64});
    uint64_t from = c.cache.reachVisits();
    const auto visits = [&] { return c.cache.reachVisits() - std::exchange(from, c.cache.reachVisits()); };
    const std::optional<engine::Victim> unit = c.cache.peek(query, nullptr);
    require(unit.has_value(), "fixture: the full cache offered nothing");
    const uint64_t peeked = visits();
    static_cast<void>(c.cache.take(query, *unit));
    const uint64_t taken = visits();
    static_cast<void>(c.freeFromCache(test::kInServiceGrowth, {.pages = 64}));
    const uint64_t claimed = visits();
    // A claim of 64 pages takes up to that many units, each counted again.
    require(peeked <= 16 * holds && taken <= 16 * holds && claimed <= 16 * 64 * holds,
            "a peek visited " + std::to_string(peeked) + ", a take " + std::to_string(taken) + " and a claim " +
                std::to_string(claimed) + " blocks and states of a cache that holds " + std::to_string(holds));
    c.finish();
  }
}

// Conversations of `pages` pages apiece whose points went to the SSD alone: their tails' units stay in memory until
// their window parts are written, a block's unit each, and a need of pages writes them, oldest first.
struct SsdPoints : Rig {
  std::vector<uint64_t> points;

  SsdPoints(uint32_t count, uint32_t window, uint32_t unit, uint32_t pages)
      : Rig({.pages = count * pages * (1 + unit) + 64,
             .extentPages = 4,
             .runway = 4,
             .ssd = true,
             .slots = 4096,
             .transfers = 64,
             .window = CacheWindowPolicy{window, unit},
             .states = count}) {
    for (uint64_t id = 1; id <= count; ++id) {
      cache.beginRequest(id);
      run(id, promptOf(static_cast<uint32_t>(id) * 10'000, pages), pages);
      points.push_back(blockAt(id, pages));
      publishTiered(points.back(), id);
      cache.endRequest(id);
    }
    while (cache.snapshot().stateCache.bytes)
      stateToDisk();
    require(units() == count * std::min(window, pages) && tier.demotions == 0 &&
                cache.snapshot().stateCache.entries == count,
            "fixture: the points did not go to the SSD alone with their tails' units in memory");
  }
  [[nodiscard]] uint32_t units() const { return cache.snapshot().window->windowUnits; }
  [[nodiscard]] uint64_t asked() const { return cache.snapshot().kvTier.demotionsRefused; }
};

// With the only write in flight, a take asks the tier twice, whatever the number of points.
TEST(AFullWriteShareAsksOnceForUnwrittenUnits) {
  constexpr uint32_t kUnit = 2;
  struct Work final {
    uint32_t units = 0;
    uint64_t peeked = 0, taken = 0, claimed = 0, takeAsked = 0, claimAsked = 0;
    FreeResult take, claim;
  };
  const auto run = [&](uint32_t points) {
    SsdPoints s(points, 8, kUnit, 8);
    Work work{.units = s.units()};
    // One unit's write takes the tier's only share, and stays in flight.
    s.tier.writeLimits[static_cast<size_t>(WriteClass::Reclaim)] = 1;
    static_cast<void>(s.takeStep(test::kInServiceGrowth, {.pages = kUnit}));
    require(s.tier.demotions == 1 && s.tier.inFlight() == 1 && !s.tier.canDemote(WriteClass::Reclaim),
            "fixture: no write filled the tier's share");
    const Need need{.pages = 4 * kUnit};
    uint64_t from = s.cache.reachVisits(), refusals = s.asked();
    const auto since = [](uint64_t &mark, uint64_t now) { return now - std::exchange(mark, now); };
    static_cast<void>(s.cache.peek(test::query(test::kInServiceGrowth, need), nullptr));
    work.peeked = since(from, s.cache.reachVisits());
    require(s.asked() == refusals, "a peek asked the tier for a write");
    work.take = s.takeStep(test::kInServiceGrowth, need);
    work.taken = since(from, s.cache.reachVisits());
    work.takeAsked = since(refusals, s.asked());
    work.claim = s.freeFromCache(test::kInServiceGrowth, need);
    work.claimed = since(from, s.cache.reachVisits());
    work.claimAsked = since(refusals, s.asked());
    // An exchange that lacks more than the write in flight returns.
    MemoryLedger ledger;
    ledger.addSource(s.cache);
    ledger.writeAhead({.cls = ClaimClass::Start, .requestId = points + 1, .timing = NeedTiming::Immediate},
                      {.bytes = 1000, .unheldStateBuffer = true, .afterStart = true}, 1000, MemoryPressure::Warning);
    require(s.asked() == refusals, "an exchange asked a full tier for the write it waits for");
    require(s.tier.demotions == 1 && s.units() == work.units && s.states().entries == points,
            "a full tier started a write, or a unit or a point went while it was full");
    s.cache.checkInvariants();
    s.landAll();
    s.cache.checkInvariants();
    return work;
  };
  const Work fewer = run(8), more = run(32);
  require(gaveText(fewer.take) == gaveText(more.take) && gaveText(fewer.claim) == gaveText(more.claim) &&
              more.take.outcome == FreeOutcome::Pending && more.claim.outcome == FreeOutcome::Pending,
          "a take or a claim of a full tier gave something else over more points");
  require(more.takeAsked <= 2 && fewer.takeAsked == more.takeAsked && fewer.claimAsked == more.claimAsked,
          "a full tier was asked once a unit: a take asked " + std::to_string(more.takeAsked) + " times");
  // A count and a walk visit what the cache holds, so each grows with the points: by less than a visit for each block
  // and unit added, a count or a walk; a peek counts, a take counts and walks, a claim does both again.
  const uint64_t added = 2 * uint64_t{more.units - fewer.units};
  require(more.peeked <= fewer.peeked + added && more.taken <= fewer.taken + 2 * added &&
              more.claimed <= fewer.claimed + 4 * added,
          "a full tier's walk worked by the units it holds: a peek visited " + std::to_string(fewer.peeked) + " and " +
              std::to_string(more.peeked) + ", a take " + std::to_string(fewer.taken) + " and " +
              std::to_string(more.taken) + ", a claim " + std::to_string(fewer.claimed) + " and " +
              std::to_string(more.claimed));
}

// The count climbs each point's tail once instead of searching below each unit.
TEST(ACountFindsKeptUnitsFromThePointsInUse) {
  constexpr uint32_t kWindowPages = 32, kUnit = 2;
  constexpr ClaimSpec kOrdinary{.cls = ClaimClass::InService, .reach = ReclaimClass::Ordinary};
  // The visits of a peek and of a take.
  const auto run = [&](uint32_t points) {
    SsdPoints s(points, kWindowPages, kUnit, kWindowPages);
    std::vector<StateUse> uses;
    for (const uint64_t point : s.points)
      uses.push_back(s.cache.useState(point));
    const uint64_t from = s.cache.reachVisits();
    static_cast<void>(s.cache.peek(test::query(kOrdinary, {.pages = 4 * kUnit}), nullptr));
    const uint64_t peeked = s.cache.reachVisits() - from;
    require(!s.takeStep(kOrdinary, {.pages = 4 * kUnit}).gave() && !s.asked() && !s.tier.demotions &&
                s.units() == points * kWindowPages && s.states().entries == points,
            "a unit of a point in use was given, written or asked for, or a point went");
    s.cache.checkInvariants();
    return std::pair{peeked, s.cache.reachVisits() - from - peeked};
  };
  const auto fewer = run(8), more = run(32);
  constexpr uint64_t added = 3 * 2 * 24 * kWindowPages;
  require(more.first <= fewer.first + added && more.second <= fewer.second + added,
          "a count searched below each unit for the point that keeps it: a peek visited " +
              std::to_string(fewer.first) + " and " + std::to_string(more.first) + ", a take " +
              std::to_string(fewer.second) + " and " + std::to_string(more.second));
}

// A count stops once it covers the need, so four times the states cost no more than a constant a page claimed.
TEST(TheCountOfADeepCacheWithNoSsdCostsWhatItHolds) {
  constexpr uint32_t kClaim = 64;
  uint64_t first = 0;
  for (const uint32_t stride : {64u, 32u, 16u}) {
    DeepCache c(deepOptions(48'000, false), {3'000, 5'000, 8'000}, stride);
    double worst = 0;
    uint64_t most = 0;
    for (int claim = 0; claim < 4; ++claim) {
      const uint64_t from = c.cache.reachVisits();
      FreeResult freed;
      worst = std::max(worst, test::threadMilliseconds([&] {
                         freed = c.freeFromCache(test::kInServiceGrowth, {.pages = kClaim});
                       }));
      most = std::max(most, c.cache.reachVisits() - from);
      require(freed.pages >= kClaim, "fixture: a claim was not met");
    }
    first = first ? first : most;
    require(most <= 64 * kClaim && most <= 2 * first + 1024 && worst <= test::timeBound(9.1),
            "a claim visited " + std::to_string(most) + " blocks and states (" + std::to_string(first) +
                " at a state every 64 blocks) and took " + std::to_string(worst) + " ms in a cache that holds " +
                std::to_string(c.blocks) + " blocks and " + std::to_string(c.points) + " tails");
    c.finish();
  }
}

// The cache as a plain source, which counts the ledger's peeks and forces a full peek a take.
struct CountingSource final : engine::VictimSource {
  engine::Cache &cache;
  mutable uint64_t peeks = 0;
  explicit CountingSource(engine::Cache &each) : cache(each) {}
  std::string_view name() const noexcept override { return "counted cache"; }
  std::optional<engine::Victim> peek(const VictimQuery &query, const engine::Victim *after) const override {
    ++peeks;
    return cache.peek(query, after);
  }
  FreeResult take(const VictimQuery &query, const engine::Victim &victim) override { return cache.take(query, victim); }
  std::array<uint32_t, kv::kPageForms> movesInto(const VictimQuery &query) const override {
    return cache.movesInto(query);
  }
};

// Units of the ledger's first stage, a page each; logs each take with the cache's free pages then.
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

// The ledger must not price every tail again for each state it takes. A plain source forces a full peek a take.
TEST(HostReclaimOfOverlappingWindows) {
  constexpr uint32_t kBlocks = 64, kExtent = 512;
  const auto run = [](uint32_t count, uint32_t window, uint32_t unit, bool fullPeeks) {
    Rig r({.pages = 65'536,
           .extentPages = kExtent,
           .ssd = true,
           .transfers = 64,
           .quota = 1ULL << 30,
           .window = CacheWindowPolicy{window, unit},
           .states = count * 4});
    const auto tokens = [](uint32_t id) { return promptOf(id * 10'000, kBlocks); };
    for (uint32_t id = 1; id <= count; ++id) {
      r.cache.beginRequest(id);
      for (uint32_t at = kBlocks / 4; at <= kBlocks; at += kBlocks / 4) {
        r.run(id, tokens(id), at);
        r.publishTiered(r.blockAt(id, at), id);
      }
      require(r.copyAhead(r.blockAt(id, kBlocks)), "the last state's copy did not land");
      if (id <= count - 2)
        r.cache.endRequest(id);
    }
    // Around extent boundaries the coverage probe may stop before a take but agrees with the offers.
    for (const uint64_t demand : {1u, kExtent * 100u, kExtent * 100u + 1, count * kBlocks * unit * 100u}) {
      uint64_t covered = r.cache.copyingAheadBytes();
      for (const engine::Victim &offer : test::offered(r.cache, {.need = {.bytes = demand}}))
        covered += offer.later ? 0 : offer.bytes;
      require(r.cache.needsWriteAhead(demand) == (covered < demand), "write-ahead changed at an extent boundary");
    }
    CountingSource reference{r.cache};
    MemoryLedger ledger;
    ledger.addSource(fullPeeks ? static_cast<engine::VictimSource &>(reference) : r.cache);
    test::tellReturning(ledger, r.cache);
    const ClaimSpec host{.cls = ClaimClass::Host};
    const uint64_t need = 5 * kExtent * 100, before = r.cache.reachVisits();
    const uint64_t found = ledger.available(host, {.bytes = need}, 0, MemoryPressure::Normal);
    const FreeResult freed = claimFrom(ledger, host, {.bytes = std::min(need, found)});
    const uint64_t visits = r.cache.reachVisits() - before;
    const auto held = r.cache.snapshot();
    require(found && held.stateCache.bytes < count * 4 * 100, "host did not reclaim states");
    r.landAll();
    r.cache.endRequest(count - 1);
    r.cache.endRequest(count);
    r.cache.checkInvariants();
    std::vector<uint32_t> boundaries;
    for (uint32_t id = 1; id <= count; ++id)
      boundaries.push_back(r.cache.lookup(tokens(id), {}).resumeBoundary());
    return std::pair{std::tuple{found, gaveText(freed), held.stateCache.bytes, held.stateCache.diskBytes,
                                held.window->windowUnits, held.kvTier.demotions, boundaries},
                     visits};
  };
  for (const auto &[window, unit] : {std::pair{16u, 3u}, {32u, 5u}, {64u, 3u}, {64u, 10u}}) {
    const auto [actual, visits] = run(32, window, unit, false);
    const auto [reference, full] = run(32, window, unit, true);
    require(actual == reference, "a fast head changed a host claim or a later turn's prefix");
    require(visits * 2 < full, "a host claim priced each step from scratch");
  }
  const uint64_t visits = run(128, 64, 3, false).second;
  require(visits < 1'500'000, "an overlapping window claim revisited the cache " + std::to_string(visits) + " times");
}

// The tail stages must not restart for each of the 64 KV writes.
TEST(HostReclaimWithBusyWriters) {
  constexpr uint32_t kChains = 64, kBlocks = 64, kShared = 32, kStride = 16;
  Rig r({.pages = 32768,
         .extentPages = 512,
         .ssd = true,
         .transfers = 64,
         .quota = 1ULL << 30,
         .window = CacheWindowPolicy{kBlocks, 3},
         .states = kChains * 2});
  const std::vector<uint32_t> shared = promptOf(1, kShared);
  for (uint32_t id = 1; id <= kChains; ++id) {
    const std::vector<uint32_t> prompt = branchOf(shared, kShared, id * 10'000, kBlocks - kShared);
    r.begin(id, kBlocks * kPage + 1);
    for (uint32_t at = kShared + kStride; at <= kBlocks; at += kStride) {
      r.cache.publishCommittedBlocks(id, prompt, at * kPage, {});
      const uint64_t point = r.blockAt(id, at);
      if (at == kBlocks && id % 3 == 0)
        require(r.publishToDisk(point, false, id) && r.cache.pollTransfers(), "reply did not land");
      else
        r.cache.publishCompositeState(point, r.tiered(), id % 20 == 1, id);
      if (at == kBlocks) {
        r.cache.noteReply(id, kBlocks - kStride);
        r.cache.markReply(r.cache.checkpointState(point), StateCache::Reply::Opportunistic);
        r.cache.markReply(r.cache.checkpointState(point), StateCache::Reply::Kept);
      }
    }
    if (id <= kChains - 4)
      r.cache.endRequest(id);
  }
  for (uint32_t pass = 1; pass <= 3; ++pass) {
    const uint64_t before = r.cache.reachVisits();
    const FreeResult result = r.freeFromCache({.cls = ClaimClass::Host}, {.bytes = 8 * 512 * 100});
    const uint64_t visits = r.cache.reachVisits() - before;
    require(r.tier.demotions == pass * r.tier.transferLimit && !result.nowBytes,
            "a batch stalled or credited a write early");
    require(visits < 200'000, "a busy tier repeated the tail scan: " + std::to_string(visits));
    r.land();
    r.cache.checkInvariants();
  }
  for (uint32_t id = kChains - 3; id <= kChains; ++id)
    r.cache.endRequest(id);
  r.cache.checkInvariants();
}

// Not once a page: a take of the first phase goes on up to the claim's lack. The order across sources stays.
TEST(AClaimOfManyPagesCountsOnceForItsUnit) {
  constexpr uint32_t kClaim = 1280;
  const auto persistent = [](uint32_t stride = 64) {
    return DeepCache(deepOptions(49'152, true), {2437, 3187, 3937}, stride);
  };
  // A claim as the engine makes it, over the counted cache and, when given, a source of pages beside it.
  struct Claimed final {
    FreeResult freed;
    uint64_t peeks, visits;
  };
  const auto claim = [](DeepCache &c, const Need &need, PageSource *pages = nullptr, bool pagesFirst = false) {
    CountingSource counted{c.cache};
    MemoryLedger ledger;
    if (pages && pagesFirst)
      ledger.addSource(*pages);
    ledger.addSource(counted);
    if (pages && !pagesFirst)
      ledger.addSource(*pages);
    test::tellReturning(ledger, c.cache);
    const uint64_t from = c.cache.reachVisits();
    const FreeResult freed = claimFrom(ledger, test::kInServiceGrowth, need);
    return Claimed{freed, counted.peeks, c.cache.reachVisits() - from};
  };
  const auto bounded = [](const Claimed &claimed, uint64_t visitsAPage, const std::string &where) {
    require(claimed.freed.pages >= kClaim && claimed.peeks <= 16 && claimed.visits <= visitsAPage * kClaim,
            where + "a claim freed " + std::to_string(claimed.freed.pages) + " pages, peeking " +
                std::to_string(claimed.peeks) + " times and visiting " + std::to_string(claimed.visits));
  };
  {
    DeepCache c = persistent();
    bounded(claim(c, {.pages = kClaim}), 512, "");
    c.finish();
  }
  // In place its steps go on by pages; with a window wider than the spare, each by what is left of the count.
  for (const bool wide : {false, true}) {
    DeepCache c = wide ? DeepCache(deepOptions(48'000, false, {1024, 2}), {300, 300, 200})
                       : DeepCache(deepOptions(48'000, false), {3'000, 5'000, 7'000});
    const Claimed claimed = claim(c, {.bytes = uint64_t{kClaim} * 100, .pages = kClaim});
    require(claimed.freed.outcome == FreeOutcome::Met && claimed.peeks <= 16 &&
                claimed.visits <= uint64_t{512} * kClaim,
            "in place, a claim peeked " + std::to_string(claimed.peeks) + " times and visited " +
                std::to_string(claimed.visits));
    c.finish();
  }
  // A step resumes past the phases that a leaf's going leaves as they were, whatever the number of points: the points'
  // RAM copies go first, their copies on the SSD staying, so that the claim's steps are leaves, as on the 48 GB Mac.
  // Its bytes are more than the cache holds: its pages meet it.
  for (const auto [stride, visitsAPage] : {std::pair{64u, 256u}, {16u, 1280u}}) {
    DeepCache c = persistent(stride);
    while (c.takeStep(test::kInServiceGrowth, {.stateBuffers = 1}).gave()) {
    }
    bounded(claim(c, {.bytes = uint64_t{1} << 40, .pages = kClaim}), visitsAPage,
            "in place, with a point every " + std::to_string(stride) + " blocks, ");
    c.finish();
  }
  for (const bool pagesFirst : {false, true}) {
    std::array<std::pair<uint32_t, std::vector<uint32_t>>, 2> logs;
    for (const bool bound : {true, false}) {
      DeepCache c = persistent();
      c.cache.boundCounts(bound);
      PageSource pages{c.pool, 8};
      const uint32_t freed = claim(c, {.pages = kClaim}, &pages, pagesFirst).freed.pages;
      logs[bound] = {freed, pages.taken};
      c.finish();
    }
    require(logs[0] == logs[1], std::string("the source of pages given ") + (pagesFirst ? "before" : "after") +
                                    " the cache was taken from otherwise as the cache took steps up to the lack");
  }
}

// Visits a page are bounded whatever the window, on a temporary tier and on a persistent one.
TEST(ATailSearchCostsItsWindow) {
  constexpr uint32_t kChain = 3'100, kClaim = 1280;
  for (const uint32_t spacing : {engine::Cache::kSparseHistoryTokens, engine::Cache::kSparseHistoryFloorTokens})
    for (const uint32_t window : {32u, 128u})
      for (const bool persistent : {false, true}) {
        RigOptions options = deepOptions(49'152, true, {window, 2});
        options.persistent = persistent;
        DeepCache c(options, {kChain, kChain, kChain});
        c.cache.sparseHistory(spacing);
        while (persistent && c.takeStep(test::kInServiceGrowth, {.stateBuffers = 1}).gave()) {
        }
        // The count of a device claim by bytes, as the ledger peeks it.
        const VictimQuery bytes = test::query(test::kInServiceGrowth, {.bytes = uint64_t{kClaim} * 6400});
        uint64_t from = c.cache.reachVisits();
        const uint64_t units = std::max<uint64_t>(test::offered(c.cache, bytes).size(), 1);
        const uint64_t counted = (c.cache.reachVisits() - from) / units;
        CountingSource source{c.cache};
        MemoryLedger ledger;
        ledger.addSource(source);
        test::tellReturning(ledger, c.cache);
        from = c.cache.reachVisits();
        const FreeResult freed =
            claimFrom(ledger, test::kInServiceGrowth, {.bytes = uint64_t{1} << 40, .pages = kClaim});
        const uint64_t perPage = (c.cache.reachVisits() - from) / std::max<uint32_t>(freed.pages, 1);
        const uint64_t reach = window + spacing / kPage;
        require(freed.pages >= kClaim && perPage <= 2048 && counted <= uint64_t{8} * c.points * reach + 65'536,
                "a tail search at a spacing of " + std::to_string(spacing) + " on a window of " +
                    std::to_string(window) + " freed " + std::to_string(freed.pages) + " pages, visited " +
                    std::to_string(counted) + " a peek and " + std::to_string(perPage) + " a page");
        c.finish();
      }
}

// A full quota gives up first the window parts no point on the SSD needs: of a durable point given up on the SSD, its
// tail's window parts go before any copy of a block, whose base parts stay.
TEST(AFullQuotaGivesUpUnneededWindowPartsFirst) {
  Windowed w({.ssd = true, .persistent = true, .transfers = 16, .quota = 1000});
  const auto pointAt = [&](uint64_t id, uint32_t pages) {
    w.start(id, promptOf(4500 * static_cast<uint32_t>(id), pages), pages);
    const uint64_t point = w.publishAt(id, pages, w.tiered());
    require(w.copyAhead(point), "a point was not copied whole");
    w.cache.endRequest(id);
    return point;
  };
  const uint64_t first = pointAt(1, 4);
  require(w.cache.snapshot().kvTier.diskBytes == 4 * 100 + 2 * 200, "fixture: the first point was not copied whole");
  w.cache.invalidateState(first);
  // The second point, two blocks in two parts each, takes the room of the first point's two window parts.
  pointAt(2, 2);
  require(w.diskBlocks() == 6 && w.cache.snapshot().kvTier.diskBytes == 1000 && w.budget->usedBytes() == 1000,
          "the quota did not give up an unneeded window part first, every block's copy kept");
  w.cache.checkInvariants();
}

// At each step of the next point's copy, so that a crash always leaves a point a restart takes back.
TEST(ADurablePointIsHistoryOnlyOnceTheNextHasLandedWhole) {
  for (uint32_t point = 0; point <= 5; ++point) {
    Windowed w({.ssd = true, .persistent = true, .slots = 32});
    const auto later = std::make_shared<TransferControl>();
    later->ready = false;
    const std::vector<uint32_t> prompt = promptOf(8000, 24);
    w.start(1, prompt, 2);
    w.cache.noteHead(w.publishAt(1, 2));
    w.run(1, prompt, 4);
    const uint64_t durable = w.publishAt(1, 4, w.tiered());
    require(w.copyAhead(durable), "fixture: the first point was not made durable");
    w.run(1, prompt, 8);
    const uint64_t deeper = w.publishAt(1, 8, std::make_shared<TieredState>(later));
    const size_t writes = w.tier.transfers.size();
    const auto persist = [&] {
      const PersistStatus status = w.cache.persist(deeper);
      w.poll();
      return status;
    };
    if (point >= 1)
      persist();
    if (point >= 2) {
      later->ready = true;
      w.poll();
    }
    if (point >= 3) {
      w.tier.transferLimit = 8;
      for (int step = 0; step < 3; ++step)
        persist();
      require(w.tier.transfers.size() == writes + 4 && w.tier.inFlight() == 4,
              "fixture: the deeper point's four page copies are not in flight");
    }
    for (size_t landed = 0; point >= 4 && landed < (point == 4 ? 2u : 4u); ++landed)
      w.tier.transfers[writes + landed]->ready = true;
    w.poll();
    if (point == 5)
      require(persist() == PersistStatus::Durable, "fixture: the deeper point did not land whole");
    // The lane runs on: its chain reaches the deeper point, its own.
    require(w.cache.newestPoint(durable) == (point < 5),
            "point " + std::to_string(point) + ": the durable point is " +
                (point < 5 ? "history before the next has landed whole" : "still a point once the next landed"));
  }
}

// On a layout without windows it would cost the conversation the state it falls back to for nothing.
TEST(APageNeedTakesNoHistoryThatHoldsNoPage) {
  Rig r({.pages = 16, .budgetPages = 12});
  // One turn, admitted the way the engine admits it; returns the tokens it resumed from.
  const auto turn = [&](uint64_t id, const std::vector<uint32_t> &prompt) {
    std::vector<uint32_t> asked = prompt;
    asked.push_back(7);
    const uint32_t resumed = r.cache.lookup(asked, {}).resumeBoundary();
    r.resume(id, asked, resumed / kPage);
    const auto tokens = static_cast<uint32_t>(prompt.size());
    r.grow(id, tokens);
    r.cache.publishCommittedBlocks(id, prompt, tokens, {});
    const uint64_t block = r.cache.blockAt(id, tokens);
    r.cache.endRequest(id);
    if (!r.cache.reuseStoredState(block))
      r.publish(block);
    return resumed;
  };
  std::array prompts{tokensFrom(1000, 4 * kPage), tokensFrom(5000, 4 * kPage)};
  turn(1, prompts[0]);
  turn(2, prompts[1]);
  for (uint32_t step = 0; step < 6; ++step) {
    std::vector<uint32_t> &prompt = prompts[step % 2];
    const auto before = static_cast<uint32_t>(prompt.size());
    const std::vector<uint32_t> more = tokensFrom(9000 + 100 * step, kPage);
    prompt.insert(prompt.end(), more.begin(), more.end());
    const uint32_t resumed = turn(3 + step, prompt);
    require(step < 2 || resumed + kPage >= before,
            "turn " + std::to_string(step) + " resumed at token " + std::to_string(resumed) +
                ", not at the state nearest below its lost tip (" + std::to_string(before - kPage) + ")");
  }
  r.cache.checkInvariants();
}

// That leaf holds the only page no request holds.
TEST(APageNeedTakesTheLeafUnderHistoryThatHoldsNoPage) {
  Rig r({.pages = 16, .budgetPages = 5});
  const auto publish = [&](uint64_t id, const std::vector<uint32_t> &tokens) {
    r.grow(id, tokens.size());
    r.cache.publishCommittedBlocks(id, tokens, tokens.size(), {});
    r.publish(r.cache.blockAt(id, tokens.size()));
  };
  const auto whole = [](std::vector<uint32_t> tokens) {
    tokens.pop_back();
    return tokens;
  };
  // The first turn: a prompt of 2 pages and a reply of one, with a state at the end of each.
  const std::vector<uint32_t> prompt = tokensFrom(1000, 2 * kPage);
  r.cache.beginRequest(1);
  publish(1, prompt);
  publish(1, whole(branchOf(prompt, 2, 50'000)));
  r.cache.noteReply(1, 2);
  r.cache.endRequest(1);
  // The second turn renders the reply otherwise, resuming at the prompt's end.
  const std::vector<uint32_t> next = branchOf(prompt, 2, 60'000, 2);
  r.resume(2, next, 2);
  publish(2, whole(next));
  const StateUse replayPoint = r.cache.useState(r.blockAt(2, 4));
  require(r.states().entries == 3 && r.storage.allocatedBytes() == 5 * 100,
          "fixture: the pool is not full of 5 pages under 3 states");
  require(r.admitTokens(2, next.size()).granted(),
          "a turn's next page was refused while the pool's one page no request holds is a leaf under a history state");
  r.cache.checkInvariants();
}

// Making room for its copy gives up the state the leaf was kept for and still finds no slot.
TEST(ALeafWhoseStateLeftMakingRoomForItsCopyGoesNow) {
  Rig r({.pages = 4, .budgetPages = 3, .ssd = true, .quota = 168});
  // The queued request's chain: its state and its leaf's copy on the SSD.
  const std::vector<uint32_t> queued = promptOf(1000, 1);
  r.cachePrompt(1, queued, {}, r.tiered());
  r.stateToDisk();
  r.demoteLeaves();
  r.queue(queued);
  // The conversation whose state the quota holds, and one whose state's write stays in flight.
  r.cachePrompt(2, promptOf(5000, 2), {}, std::make_shared<QuotaState>(r.budget, false));
  r.stateToDisk();
  r.control->ready = false;
  r.cachePrompt(3, promptOf(9000, 1), {}, r.tiered());
  static_cast<void>(r.stateStep());
  require(r.cache.writesInFlight() && r.budget->usedBytes() == 118 && r.pool.freePageCount() == 0,
          "fixture: the quota, the pool or the write in flight is not as described");
  r.cache.beginRequest(4);
  require(r.admitTokens(4, kPage).granted(),
          "a request's page waited for a write in flight while the leaf it reached was needed by nothing");
  r.cache.endRequest(4);
  r.cache.checkInvariants();
}

// A write ahead whose room takes the older point and the window unit held for it writes the block next, its base part
// alone, and the block above it not before it.
TEST(ALeafWhoseUnitLeftMakingRoomForItsCopyIsWrittenWithoutIt) {
  Windowed w({.ssd = true, .transfers = 16, .quota = 1 << 20});
  const auto writeAhead = [&](uint64_t bytes) {
    VictimQuery query = test::query({.cls = ClaimClass::Start, .timing = NeedTiming::Immediate}, {.bytes = bytes});
    query.lackingBytes = bytes;
    w.cache.writeAhead(query);
    w.land();
    return w.tier.writes.size();
  };
  const std::vector<uint32_t> prompt = promptOf(4400, 5);
  w.start(1, prompt, 5);
  for (const uint32_t pages : {2, 5})
    w.publishAt(1, pages, std::make_shared<QuotaState>(w.budget, false));
  w.cache.endRequest(1);
  for (int point = 0; point < 2; ++point)
    w.stateToDisk();
  // The newer point's tail leaves with its units; then the quota takes one more base part.
  const size_t writes = writeAhead(2 * 300);
  w.budget->setLimitBytes(w.budget->usedBytes() + 100 + 299);
  // Computed again, the second block is younger than the point on it.
  w.start(2, prompt, 2);
  w.cache.endRequest(2);
  require(writeAhead(200) == writes + 1 && !w.units(),
          "a block whose unit left making room for its copy was written with it, or let one above it go");
  require(writeAhead(100) == writes + 2 && w.tier.writes.back().parts == kBase,
          "the block was not written without its unit");
  w.cache.checkInvariants();
}

// The host was never credited that landing, so one extent meets its claim.
TEST(AReleaseCountsAgainstNoLandingTheClaimWasNotCredited) {
  Rig r({.pages = 16, .extentPages = 4, .ssd = true});
  r.cachePrompt(1, promptOf(1000, 1), {}, r.tiered());
  r.stateToDisk();
  require(r.evictStep().outcome == FreeOutcome::Pending && r.tier.demotions == 1,
          "fixture: the first leaf's demotion did not start");
  // The second conversation held eleven pages more than it cached.
  r.begin(2, 15 * kPage);
  r.publish(test::publishBlocks(r.cache, 2, promptOf(5000, 4), 4 * kPage));
  r.cache.endRequest(2);
  r.cachePrompt(3, promptOf(9000, 4));
  require(r.pool.freePageCount() == 7 && r.pool.allocatedExtents(kv::PageForm::Full) == 4,
          "fixture: the pool does not hold 7 free pages in 4 extents");
  const FreeResult freed = r.freeFromCache({.cls = ClaimClass::Host}, {.bytes = 400});
  require(freed.outcome == FreeOutcome::Met && freed.nowBytes == 400 && r.storage.allocatedBytes() == 1200 &&
              r.pool.freePageCount() == 4,
          "a host claim for one extent's bytes was credited " + std::to_string(freed.nowBytes) + " B now, leaving " +
              std::to_string(r.storage.allocatedBytes()) + " B of 1600: it took more cache than it lacked");
  r.land();
  r.cache.checkInvariants();
}

// The claim gets a landing extent only past the free pages it keeps (Need::keptPages).
TEST(ALandingBesideTheKeptPagesCreditsNothing) {
  constexpr auto full = static_cast<size_t>(kv::PageForm::Full);
  Rig r({.pages = 16, .extentPages = 4, .ssd = true, .slots = 8});
  r.begin(1, 12 * kPage);
  r.publishTiered(test::publishBlocks(r.cache, 1, promptOf(1000, 5), 5 * kPage));
  r.cache.endRequest(1);
  r.stateToDisk();
  // Eight blocks: an extent's bytes beside the 7 free pages it keeps.
  Need need = r.cache.growthNeed(8);
  need.afterStart = true;
  require(r.pool.freePageCount() == 7 && need.keptPages[full] == 7 && need.bytes == 400,
          "fixture: the claim does not keep the free pages for an extent's bytes");
  const FreeResult freed = r.freeFromCache({.cls = ClaimClass::Start, .reach = ReclaimClass::InUse}, need);
  const uint32_t landing = r.cache.demotedPages()[full];
  require(freed.laterBytes <= uint64_t{landing / 4} * 400, "a start's claim keeping the 7 free pages was credited " +
                                                               std::to_string(freed.laterBytes) + " B landing for " +
                                                               std::to_string(landing) + " pages landing beside them");
  r.landAll();
  r.cache.checkInvariants();
}

// Of two states, the one the SSD holds goes before the older one that cannot be written.
TEST(WhatLeavesAtNoLossGoesFirstWhereNothingIsWritten) {
  for (const bool writable : {false, true}) {
    Rig r({.pages = 16, .extentPages = 4, .ssd = true});
    const uint64_t copied = r.conversation(1, 1, r.tiered());
    r.stateToDisk();
    const uint64_t only = r.conversation(2, 1, ram());
    r.publishTiered(copied);
    r.conversation(3, 1, ram());
    r.tier.writableFile = writable;
    require(r.stateStep().gave() && r.resident(only) && !r.resident(copied),
            std::string(writable ? "where the tier takes writes" : "where the tier takes no writes") +
                ", a state with no copy went before one the SSD holds");
    r.cache.checkInvariants();
  }
}

// At the memory wall a Full shortfall takes dead leaves first, keeping the states a resume needs.
TEST(FullShortfallsAtTheWallTakeDeadLeavesFirst) {
  // 36 pages in use, an extent more the budget, and twelve free once the dead chain's units go.
  Windowed w({.budgetPages = 40});
  const std::vector<uint32_t> first = promptOf(1000, 2), second = promptOf(2000, 2), dead = promptOf(3000, 16);
  for (const uint64_t id : {1, 2}) {
    w.start(id, id == 1 ? first : second, 2);
    w.publishAt(id, 2);
    w.cache.endRequest(id);
  }
  w.cache.beginRequest(3);
  for (uint32_t pages = 2; pages <= 16; pages += 2) {
    w.cut(3);
    w.run(3, dead, pages);
  }
  w.cache.endRequest(3);
  require(w.states().entries == 2 && w.cache.snapshot().pool.pagesFree == 12,
          "a state left, or the extents left other room in the budget");
  // Six blocks, eighteen pages, twelve of them free: six of the dead chain's leaves go.
  w.begin(4, 6 * kPage);
  require(w.states().entries == 2 && w.resumesAt(first, 2) && w.resumesAt(second, 2) &&
              w.cache.lookup(dead, {}).kvBoundary == 10 * kPage,
          "a Full shortfall at the wall took a state before the dead leaves");
  w.cache.checkInvariants();
}

// A demotion returns its page as it lands; a restore returns nothing.
TEST(RestoresReturnNothing) {
  CacheFixture f({.ssd = true});
  f.publishTiered(3);
  require(f.stateStep().gave() && f.cache.returning().transfers == 1 && f.cache.pollTransfers() && f.evictStep().gave(),
          "a state's write in flight was no transfer, or the leaf was not demoted");
  const Returning demoting = f.cache.returning();
  require(demoting.transfers == 1 && demoting.landingPages[kFull] == 1 && !demoting.owedPages[kFull],
          "a demotion in flight did not return its page");
  require(f.land() && f.pool.freePageCount() == 1, "the leaf did not land");
  f.restore(2, f.lookup(129));
  const Returning restoring = f.cache.returning();
  const std::array<uint32_t, kv::kPageForms> none{};
  require(f.cache.transfersInFlight() && !restoring.transfers && restoring.landingPages == none &&
              !restoring.landingBytes && f.cache.returningFor(std::vector<uint64_t>{2}).landingPages == none,
          "a restore counted as memory on its way back");
}

// A chain whose leaf is being written while request 2 has extended it by a block, which it returns.
uint64_t extendBesideDemotion(CacheFixture &f) {
  f.publishTiered(3);
  f.stateToDisk();
  require(f.evictStep().gave() && f.tier.demotions == 1, "the leaf's demotion did not start");
  f.storage.budgetPages = 5;
  f.restore(2, f.lookup(129));
  f.grow(2, 5 * kPage);
  f.cache.publishCommittedBlocks(2, branchOf(f.prompt, 4, 5000), 5 * kPage, {});
  return f.blockAt(2, 5);
}

// A demotion returns a page only from a leaf: once a block was written below it a claim finds nothing to wait for.
TEST(HeldDemotionReturnsNoPage) {
  CacheFixture f({.ssd = true});
  const Need page{.pages = 1};
  require(extendBesideDemotion(f), "the chain was not extended");
  const Returning held = f.cache.returning();
  require(held.transfers == 1 && !held.landingPages[kFull] && !held.landingBytes,
          "a demotion whose block keeps a resident child returned its page");
  require(f.freeFromCache({}, page).outcome == FreeOutcome::Short,
          "a claim that can wait waited for the page of a demotion a resident child holds");
  f.cache.endRequest(2);
  require(f.evictStep().gave() && f.pool.freePageCount() == 1, "the block below the leaf did not go");
  require(f.cache.returning().landingPages[kFull] == 1 && f.freeFromCache({}, page).outcome == FreeOutcome::Pending,
          "a demotion whose block is a leaf again did not return its page");
  require(f.land() && f.pool.freePageCount() == 2, "the demotion did not free its page");
}

// A claim that cannot wait counts no landing page: the dead leaf it evicts under a block being demoted gives it a free
// page now, though the demotion then frees its page as it lands.
TEST(ImmediateEvictionCountsNoLandingPage) {
  CacheFixture f({.ssd = true});
  extendBesideDemotion(f);
  f.cache.endRequest(2);
  require(!f.cache.returning().landingPages[kFull], "the demotion under the dead leaf returned its page");
  const FreeResult freed =
      f.freeFromCache({.cls = ClaimClass::InService, .timing = NeedTiming::Immediate}, {.pages = 1});
  require(freed.outcome == FreeOutcome::Met && freed.pages == 1 && f.pool.freePageCount() == 1 &&
              f.cache.returning().landingPages[kFull] == 1,
          "a claim that cannot wait was left waiting for the page of a demotion its eviction made a leaf");
  require(f.land() && f.pool.freePageCount() == 2, "the demotion did not free its page");
}

// What spilling returns splits into landing (in-flight writes that spill) and owed (copies not started); per request.
TEST(ReturningSplitsLandingAndOwed) {
  Spilling s;
  s.tier.writeLimits[static_cast<size_t>(WriteClass::Spill)] = 2;
  s.start(1, promptOf(1000, 8), 8);
  s.start(2, promptOf(5000, 4), 4);
  require(s.cache.writeThrough() == 2, "the first copies were not written");
  const auto of = [&](std::vector<uint64_t> requests) { return s.cache.returningFor(requests); };
  const Returning all = s.cache.returning(), first = of({1}), second = of({2}), both = of({1, 2});
  require(all.transfers == 1 && all.landingPages[kFull] == 1 && all.owedPages[kFull] == 7,
          "the spilling writes and the owed copies were not split into landing and owed");
  require(first.transfers == 1 && first.landingPages[kFull] == 1 && first.owedPages[kFull] == 5 && !second.transfers &&
              !second.landingPages[kFull] && second.owedPages[kFull] == 2,
          "a request's own count took in another's pages");
  // Two requests' owed copies for one claim: the extents they complete, the free Full pages counted once.
  const uint32_t free = s.pool.freePageCount(kv::PageForm::Full);
  const uint64_t completed = ((free + 1 + 7) / 4 - free / 4) * 4 * 100;
  require(both.owedPages[kFull] == 7 && all.landingBytes + both.owedBytes == completed,
          "the requests' owed copies counted the free Full pages once a request");
  // With no free Index page a landing spills nothing; the owed copies count all the same.
  const KvPageAcquisition index = s.pool.acquirePages(s.pool.freePageCount(kv::PageForm::Index), kv::PageForm::Index);
  const Returning capped = s.cache.returning();
  require(index.granted() && !capped.landingPages[kFull] && capped.owedPages[kFull] == 7,
          "the landing pages were not capped by the free Index pages, or the owed copies were");
  for (const uint32_t page : index.pages)
    s.pool.releasePage(page, false);
  s.land();
  require(!s.cache.returning().owedPages[kFull], "copies were owed while none was written");
}

// Walking every unit of every query leaves the cache as it was.
TEST(PeekHasNoSideEffects) {
  CacheFixture f({.ssd = true, .transfers = 8}, true);
  f.checkpoint(1, f.tiered());
  f.publishTiered(3);
  f.cache.endRequest(1);
  const auto observe = [&] {
    const CacheSnapshot seen = f.cache.snapshot();
    return std::array<uint64_t, 9>{seen.pool.pagesPrefix,   seen.pool.pagesFree,          seen.pool.allocatedBytes,
                                   seen.stateCache.entries, seen.stateCache.bytes,        seen.stateCache.diskBytes,
                                   seen.kvTier.demotions,   seen.kvTier.demotionsRefused, f.tier.writes.size()};
  };
  const auto before = observe();
  size_t units = 0;
  for (const ClaimClass cls : {ClaimClass::InService, ClaimClass::Growth, ClaimClass::Host})
    for (const NeedTiming timing : {NeedTiming::CanWait, NeedTiming::Immediate})
      for (const ReclaimClass reach : {ReclaimClass::Ordinary, ReclaimClass::InUse})
        for (const Need need :
             {Need{.bytes = 1}, Need{.pages = 2}, Need{.hostRefused = true, .pages = 2}, Need{.stateBuffers = 1}})
          units += test::offered(f.cache, test::query({.cls = cls, .reach = reach, .timing = timing}, need)).size();
  f.cache.checkInvariants();
  require(units && observe() == before, "the walk changed the cache");
}

// The resume point and wanted chains come in their place to in-service work, a start and the host's pass for a start it
// refused; Growth and the host's pass for its margin alone are never offered them.
TEST(ResumePointAndWantedChainsAreCertainReuse) {
  Rig r({.pages = 16, .runway = 16});
  // Prompt 1's state (wanted), prompt 2's and prompt 3's (the resume point).
  std::array<uint64_t, 3> tips;
  for (uint64_t id = 1; id <= 3; ++id)
    tips[id - 1] = r.conversation(id, 2, ram());
  r.queue(promptOf(1000, 2));
  // The units a claim of the class is offered for a state's buffers.
  const auto states = [&](const ClaimSpec &spec) {
    return test::offered(r.cache, test::query(spec, {.stateBuffers = 1})).size();
  };
  for (const ClaimSpec spec : {ClaimSpec{.cls = ClaimClass::InService}, ClaimSpec{.cls = ClaimClass::Start},
                               ClaimSpec{.cls = ClaimClass::Host, .takesReuse = true}})
    require(states(spec) == 3, "a claim of class " + std::to_string(static_cast<int>(spec.cls)) +
                                   " was not offered the resume point and the wanted chain's state");
  require(states({.cls = ClaimClass::Host}) == 1, "the host's pass for its margin alone was offered certain reuse");
  // They free prompt 2's pages alone, and every extent but theirs.
  uint32_t pages = 0;
  for (const engine::Victim &unit : test::offered(r.cache, test::query({.cls = ClaimClass::Growth}, {.pages = 1})))
    pages += unit.pages;
  require(states({.cls = ClaimClass::Growth}) == 1 && pages == 2, "growth was offered certain reuse, or not the rest");
  const ClaimSpec growth{.cls = ClaimClass::Growth, .timing = NeedTiming::Immediate};
  require(r.freeFromCache(growth, {.pages = 2}).outcome == FreeOutcome::Met && r.resident(tips[0]) &&
              !r.resident(tips[1]) && r.resident(tips[2]) && !r.cache.probe(promptOf(2000, 2), {}).cachedTokens(),
          "growth's memory reclaims took the wanted chain or the resume point, or not the rest");
  r.cache.setWantedChains({});
  require(states({.cls = ClaimClass::Growth}) == 1, "a chain no request waits for any more stayed of certain reuse");
}

// A wanted chain that lost its last block is wanted no more: its rest is counted as it is taken.
TEST(AWantedChainEndsWithItsLastBlock) {
  Rig r({.pages = 16, .runway = 16});
  const std::vector<uint32_t> prompt = promptOf(1000, 4);
  r.start(1, prompt, 2);
  r.publish(r.blockAt(1, 2));
  r.run(1, prompt, 4);
  r.publish(r.blockAt(1, 4));
  r.cache.endRequest(1);
  r.queue(prompt);
  const ClaimSpec optional{
      .cls = ClaimClass::Optional, .requestId = 2, .timing = NeedTiming::Immediate, .laneNeeds = true};
  const Need need{.hostRefused = true, .pages = 3};
  require(!r.cache.peek(test::query(optional, need), nullptr), "optional work was offered a wanted chain");
  const uint32_t free = r.pool.freePageCount();
  while (r.pool.freePageCount() == free)
    require(r.evictStep().gave(), "in-service work did not take the chain's last block");
  const std::optional<engine::Victim> rest = r.cache.peek(test::query(optional, need), nullptr);
  require(rest && rest->pages == 3 && r.freeFromCache(optional, need).pages == 3,
          "the rest of the chain was not counted as it was taken");
  r.cache.setWantedChains({});
  r.cache.checkInvariants();
}

// Units in use come only to a claim with reach InUse, after everything else.
TEST(InUseUnitsComeOnlyWithReachInUse) {
  CacheFixture f;
  f.publish(1);
  f.publish(3);
  const StateUse use = f.cache.useState(f.blocks[3]);
  const auto units = [&](ReclaimClass reach) {
    return test::offered(f.cache, test::query({.reach = reach}, {.stateBuffers = 1}));
  };
  const auto ordinary = units(ReclaimClass::Ordinary), inUse = units(ReclaimClass::InUse);
  require(ordinary.size() == 1 && ordinary[0].cls == ReclaimClass::Ordinary && inUse.size() == 2 &&
              inUse[1].cls == ReclaimClass::InUse,
          "what is in use came to a claim that does not reach it, or before the rest");
}

// Each take of a device need releases one whole extent, taking only the leaves that empty it.
TEST(BurstReclaimTakesWholeExtentsOncePerNeed) {
  Rig r({.pages = 64, .extentPages = 4});
  for (uint64_t id = 1; id <= 4; ++id)
    r.chain(id, 8);
  const VictimQuery query = test::query({.cls = ClaimClass::InService}, {.bytes = 3 * 400});
  for (uint32_t take = 1; take <= 3; ++take) {
    const std::optional<engine::Victim> unit = r.cache.peek(query, nullptr);
    require(unit && r.cache.take(query, *unit).outcome == FreeOutcome::Met &&
                r.pool.allocatedBytes() == (8 - take) * 400 && r.cachedPages() == 32 - 4 * take,
            "a memory reclaim did not take the leaves that empty one extent and release it");
  }
  r.cache.checkInvariants();
}

// Counted as free and again as room, they would place a lane that fails at its last extent.
TEST(GrowthNeedKeepsTheFreePagesItTakes) {
  Rig r({.pages = 64, .extentPages = 4});
  r.chain(1, 6);
  require(r.pool.freePageCount() == 2 && r.pool.allocatedBytes() == 800,
          "the conversation did not leave two free pages in its second extent");
  const Need need = r.cache.growthNeed(10);
  uint64_t found = 0;
  for (const engine::Victim &unit : test::offered(r.cache, test::query({.cls = ClaimClass::Start}, need)))
    found += unit.bytes;
  require(need.bytes == 800 && found == 400, "a lane's growth counted the free pages it takes as room: needs " +
                                                 std::to_string(need.bytes) + " B, found " + std::to_string(found) +
                                                 " B");
}

// Five idle conversations, the oldest of eight blocks with a checkpoint inside, whose block it returns.
uint64_t cacheIdleConversations(Rig &r) {
  const std::vector<uint64_t> oldest = r.chain(1, 8).second;
  r.checkpoint(oldest[3], r.tiered());
  r.publish(oldest[7]);
  for (uint64_t id = 2; id <= 5; ++id)
    r.chain(id, 4);
  r.trim();
  return oldest[3];
}

// A device need's walk reaches the leaves past the states it gives up: every extent goes, the checkpoint written.
TEST(DeviceNeedReachesTheLeavesPastTheStates) {
  Rig r({.pages = 48, .extentPages = 4});
  cacheIdleConversations(r);
  require(r.freeFromCache({.cls = ClaimClass::InService}, {.bytes = r.pool.allocatedBytes()}).outcome ==
                  FreeOutcome::Met &&
              !r.pool.allocatedBytes() && r.states().offloads == 1,
          "the units left extents, or the checkpoint unwritten");
  r.cache.checkInvariants();
}

// Every idle chain's state needs the one write slot, taken by the claim's first write or with `inFlight` by an earlier
// one. Each counts as landing later, so the claim waits instead of being short.
TEST(GrowthPastAStateWriteReachesTheIdleChains) {
  for (uint32_t run = 0; run < 8; ++run) {
    const bool checkpoints = run & 1, inUse = run & 2, inFlight = run & 4;
    const std::string label = std::string(checkpoints ? "checkpoints" : "leaf states") + (inUse ? " in use" : "") +
                              (inFlight ? ", write in flight: " : ": ");
    Rig r({.pages = 48, .extentPages = 4});
    r.control->ready = false;
    std::vector<StateUse> uses;
    for (uint64_t id = 1; id <= 5; ++id) {
      const std::vector<uint64_t> blocks = r.chain(id, 4).second;
      if (checkpoints)
        r.checkpoint(blocks[1], r.tiered());
      r.cache.publishCompositeState(blocks[3], r.tiered(), !checkpoints && id == 1);
      if (inUse)
        uses.push_back(r.cache.useState(blocks[3]));
    }
    constexpr uint64_t extent = 400, need = 4 * extent;
    const uint64_t allocated = r.pool.allocatedBytes();
    const auto released = [&] { return allocated - r.pool.allocatedBytes(); };
    const auto claim = [&](uint64_t bytes) {
      require(r.freeFromCache(test::kInServiceGrowth, {.bytes = bytes}).outcome != FreeOutcome::Short,
              label + "growth was short with idle chains behind the state write");
    };
    if (inFlight)
      claim(extent);
    if (released() < need)
      claim(need - released());
    r.control->ready = true;
    for (int round = 0; round < 16 && released() < need; ++round) {
      r.poll();
      if (released() < need)
        claim(need - released());
    }
    require(released() >= need, label + "the idle chains did not free their extents once the writes landed: " +
                                    std::to_string(released()) + " bytes released");
    r.cache.checkInvariants();
  }
}

// A device need takes KV only while it can empty an extent past the kept runways; otherwise it takes a state.
TEST(DeviceNeedKeepsKvBesideTheIndexRunway) {
  Spilling s;
  s.publishTiered(s.chain(1, 1).second[0]);
  s.stateToDisk();
  s.chain(2, 3, true);
  s.chain(3, 1);
  const uint64_t held = s.chain(4, 3, true).second[2];
  s.publish(held);
  require(s.cache.reusablePages(ReclaimClass::Ordinary) == 2 &&
              s.cache.reusablePages(ReclaimClass::Ordinary, kv::PageForm::Index) == 4 &&
              s.pool.freePageCount(kv::PageForm::Index) == 4 && s.tier.writes.empty(),
          "fixture geometry changed");
  const uint64_t cached = s.cachedPages();
  const VictimQuery query = test::query({.cls = ClaimClass::InService}, {.bytes = 400});
  const std::optional<engine::Victim> unit = s.cache.peek(query, nullptr);
  require(unit && unit->stateBuffers == 1 && !unit->bytes && !unit->later &&
              s.cache.take(query, *unit).outcome == FreeOutcome::Met && !s.resident(held) &&
              s.cachedPages() == cached && s.tier.writes.empty(),
          "a device need took KV that empties no extent but the Index runway it keeps");
  s.cache.checkInvariants();
}

// A device need's walk passes over leaves whose extents its KV cannot empty.
TEST(DeviceNeedPassesOverLeavesOfFormsOutOfReach) {
  Spilling s;
  const std::vector<uint32_t> prompt = promptOf(1000, 6);
  s.start(1, prompt, 6);
  s.spillRound();
  s.cache.endRequest(1);
  // The chain's Full tail goes for its copy, leaving a spilled leaf newer than the dead Full one.
  require(s.spills().spilledPages == 4 && s.evictStep().gave(), "the idle spilled chain was not set up");
  s.chain(2, 1);
  static_cast<void>(s.cache.lookup(prompt, {}));
  s.chain(3, s.pool.freePageCount(), true);
  require(s.pool.freePageCount() == 0 && s.cache.reusablePages(ReclaimClass::Ordinary) == 2 &&
              s.cache.reusablePages(ReclaimClass::Ordinary, kv::PageForm::Index) == 8 &&
              s.pool.freePageCount(kv::PageForm::Index) == 4,
          "fixture geometry changed");
  const uint64_t extent = 4 * s.storage.bytesPerPage(kv::PageForm::Index), allocated = s.pool.allocatedBytes();
  const VictimQuery query = test::query({.cls = ClaimClass::InService}, {.bytes = extent});
  const std::optional<engine::Victim> unit = s.cache.peek(query, nullptr);
  require(unit && unit->bytes == extent && s.cache.take(query, *unit).outcome == FreeOutcome::Met &&
              allocated - s.pool.allocatedBytes() == extent && s.pool.freePageCount() == 0,
          "a device need took a leaf of a form no extent of which its KV could empty");
  s.cache.checkInvariants();
}

TEST(ARefusedRequestWaitsForThePageOnItsWayBack) {
  Rig r({.pages = 24, .runway = 16, .ssd = true});
  r.conversation(1, 1, r.tiered());
  r.stateToDisk();
  require(r.evictStep().gave() && r.cache.transfersInFlight() && r.tier.demotions == 1,
          "the leaf's demotion did not start");
  r.storage.growthBlocked = true;
  r.cache.beginRequest(2);
  require(!r.cache.ensureTokens(2, (r.pool.freePageCount() + 1) * kPage).granted(),
          "the fixture's growth was not refused");
  for (const bool heldAbove : {false, true}) {
    MemoryLedger ledger;
    ledger.addSource(r.cache);
    test::tellReturning(ledger, r.cache);
    const auto waits = [&](uint64_t request, uint8_t priority) {
      const ClaimId claim =
          ledger.open({.cls = ClaimClass::InService, .requestId = request, .rank = {.priority = priority}});
      return ledger.free(claim, {.pages = 1}, 0, MemoryPressure::Normal).outcome == FreeOutcome::Pending;
    };
    require((!heldAbove || waits(3, 2)) && waits(2, 1) && r.tier.demotions == 1,
            heldAbove ? "a request below a claim that takes the page first did not wait as its hold ends"
                      : "a request did not wait for the page on its way back");
  }
}

// It writes one state at a time: the first counts as freeing now, the next as landing later.
TEST(AStateNeedCountsTheStagingBufferOnce) {
  CacheFixture f({.states = 4});
  f.publishTiered(0);
  f.publishTiered(1);
  const ClaimSpec claim{.cls = ClaimClass::InService, .timing = NeedTiming::Immediate};
  uint32_t now = 0;
  for (const engine::Victim &unit : test::offered(f.cache, test::query(claim, {.stateBuffers = 2})))
    now += unit.later ? 0 : unit.stateBuffers;
  require(now == 1, "the peeks counted " + std::to_string(now) + " states freeing now through one staging buffer");
  require(f.freeFromCache(claim, {.stateBuffers = 2}).outcome == FreeOutcome::Short && f.control->slots == 0 &&
              f.resident(0) && f.resident(1),
          "a claim the staging buffer cannot meet started a write it could not use");
}

TEST(ImmediateWalksOfferWhatLandsLaterInItsPlace) {
  // A lane publishing its states: its running request's chain reaches each.
  CacheFixture f({.states = 4}, true);
  f.publishTiered(0);
  f.publishTiered(1);
  // A state the tier takes no write of, history beside the resume point below it, goes at once and first.
  f.publish(2);
  f.publish(3);
  const auto is = [&](const engine::Victim &unit, uint32_t block, bool write) {
    return (unit.key & ((uint64_t{1} << 56) - 1)) == f.blocks[block] && unit.write == write && !unit.later;
  };
  // First history that leaves unwritten, oldest first, then the point the staging buffer writes.
  for (const ClaimClass cls : {ClaimClass::InService, ClaimClass::Growth}) {
    const auto units = [&](NeedTiming timing) {
      return test::offered(f.cache, test::query({.cls = cls, .timing = timing}, {.stateBuffers = 1}));
    };
    const auto atOnce = units(NeedTiming::Immediate), canWait = units(NeedTiming::CanWait);
    require(atOnce.size() >= 3 && is(atOnce[0], 1, false) && is(atOnce[1], 2, false) && is(atOnce[2], 0, true) &&
                atOnce[2].stateBuffers == 1,
            "history that needs no write did not lead, or the first state that needs a write was not offered as "
            "freeing now through the staging buffer");
    require(canWait.size() == atOnce.size() && is(canWait[0], 1, false) && is(canWait[2], 0, true),
            "a claim that can wait was offered other units than one that cannot");
  }
  const auto takesOne = [&] {
    return f.freeFromCache({.cls = ClaimClass::Growth, .timing = NeedTiming::Immediate}, {.stateBuffers = 1}).outcome ==
           FreeOutcome::Met;
  };
  require(takesOne() && takesOne() && f.control->slots == 0 && !f.resident(1) && !f.resident(2) && f.resident(0),
          "a claim did not take the history that needs no write first");
  require(takesOne() && f.control->slots == 1 && !f.resident(0) && f.resident(3),
          "a claim that cannot wait did not write the point through the idle staging buffer, or took the resume point");
  f.poll();
  f.cache.checkInvariants();

  // A state on disk needs the leaf, which has no copy: its demotion frees the page as it lands.
  CacheFixture kv({.ssd = true, .quota = 1000});
  kv.publishTiered(3);
  kv.stateToDisk();
  const auto demoted = test::offered(
      kv.cache, test::query({.cls = ClaimClass::InService, .timing = NeedTiming::Immediate}, {.pages = 1}));
  require(demoted.size() == 1 && demoted[0].later && demoted[0].pages,
          "a claim that cannot wait was not offered the leaf that needs a demotion in its place, marked later");
  require(kv.freeFromCache(test::kInServiceGrowth, {.pages = 1}).outcome == FreeOutcome::Pending &&
              kv.tier.demotions == 1,
          "a claim that can wait did not demote the leaf");
}

// An Immediate device need takes what frees with no write first: it passes over the checkpoint that needs a write and
// takes the leaves after it, writing nothing while they meet it.
TEST(ImmediateDeviceWalkPassesOverWhatAWriteFrees) {
  Rig r({.pages = 48, .extentPages = 4});
  const uint64_t checkpoint = cacheIdleConversations(r);
  const ClaimSpec claim{.cls = ClaimClass::Optional, .requestId = 1, .timing = NeedTiming::Immediate};
  const uint64_t allocated = r.pool.allocatedBytes();
  require(r.freeFromCache(claim, {.bytes = 800}).outcome == FreeOutcome::Met && r.pool.allocatedBytes() < allocated,
          "an Immediate claim did not take the leaves after the checkpoint");
  require(!r.control->slots && !r.states().offloads && r.resident(checkpoint),
          "the units that go at once wrote the checkpoint");
  r.cache.checkInvariants();
}

// It frees now, so a claim that cannot wait takes it too; while that write is in flight there is none.
TEST(DeviceWalkOffersTheStagedWriteAsAUnit) {
  CacheFixture f({.states = 4});
  f.publishTiered(0);
  f.publishTiered(1);
  // The resume point, which growth keeps, and with it the chain.
  f.publish(3);
  const VictimQuery query = test::query({.cls = ClaimClass::Growth, .timing = NeedTiming::Immediate}, {.bytes = 1});
  const auto idle = test::offered(f.cache, query);
  require(idle.size() == 2 && idle[0].write && !idle[0].later && idle[0].stateBuffers == 1 && !idle[0].bytes &&
              idle[1].write && idle[1].later && idle[1].stateBuffers == 1,
          "the walk did not offer one state the idle staging buffer writes, then the one that waits for it");
  const FreeResult taken = f.cache.take(query, idle[0]);
  require(taken.outcome == FreeOutcome::Met && taken.stateBuffers == 1 && f.control->slots == 1 && !f.resident(0) &&
              f.resident(1),
          "a claim that cannot wait did not write the oldest state through the idle staging buffer");
  const auto busy = test::offered(f.cache, query);
  require(busy.size() == 1 && busy[0].later && busy[0].stateBuffers == 1,
          "the walk offered a state the staging buffer writes while a write held it");
  require(f.cache.pollTransfers(), "the state write did not land");
  const auto landed = test::offered(f.cache, query);
  require(landed.size() == 1 && landed[0].write && !landed[0].later && landed[0].stateBuffers == 1,
          "the walk did not offer the next state once the write landed");
  f.cache.checkInvariants();
}

// Conversations of four blocks, their states tiered, the second's in use and the last's waited for by a request.
struct IdleConversations : Rig {
  std::vector<uint64_t> last;
  std::optional<StateUse> use;
  IdleConversations(uint32_t conversations, RigOptions options)
      : Rig((options.pages = options.budgetPages = conversations * 4 + 16, options.extentPages = 4, options.ssd = true,
             options.quota = 0, options.states = conversations, options)) {
    for (uint64_t id = 1; id <= conversations; ++id)
      last.push_back(conversation(id, 4, tiered()));
    use.emplace(cache.useState(last[1]));
    queue(promptOf(1000 * conversations, 4));
  }
};

// In a plain, a windowed and a spilling cache, beside states in use, unwritten states and a wanted chain.
TEST(ReclaimCountsDoNotGrowWithTheCache) {
  for (const std::string name : {"plain", "windowed", "spilling"}) {
    const auto count = [&](uint32_t conversations) {
      RigOptions options{.budget = std::make_shared<model::DiskBudget>(uint64_t{conversations * 4 + 16} * 100)};
      if (name == "windowed")
        options.window = CacheWindowPolicy{1};
      if (name == "spilling")
        options.spill = CacheSpillPolicy{1, 1};
      IdleConversations r(conversations, options);
      // A running request.
      r.begin(conversations + 1, 3 * kPage);
      const uint64_t before = r.cache.reachVisits();
      std::vector<uint64_t> units;
      for (const Need need : {Need{.pages = 1}, Need{.bytes = 1, .stateBuffers = 1}})
        for (const engine::Victim &unit : test::offered(r.cache, test::query(test::kInServiceGrowth, need)))
          units.push_back(unit.key);
      const uint64_t visits = r.cache.reachVisits() - before;
      r.cache.checkInvariants();
      return std::pair{visits, units};
    };
    const auto few = count(8), many = count(32);
    require(few == many && few.second.size() >= 4, "counting a " + name + " cache of 32 conversations looked at " +
                                                       std::to_string(many.first) +
                                                       " blocks, states and request pages, one of 8 " +
                                                       std::to_string(few.first) + ", or it gave other units");
  }
}

// The same claims try as many leaves in a cache of many conversations as in one of few.
TEST(TakesDoNotGrowWithTheCache) {
  using Take = std::tuple<uint64_t, FreeOutcome, uint32_t, uint32_t>;
  const auto run = [](uint32_t conversations) {
    IdleConversations r(conversations, {.slots = conversations * 4});
    const ClaimSpec cannotWait{
        .cls = ClaimClass::InService, .reach = ReclaimClass::InUse, .timing = NeedTiming::Immediate};
    std::vector<Take> takes;
    const auto claim = [&](const ClaimSpec &spec, const Need &need) {
      const uint64_t before = r.cache.leafVisits();
      const FreeResult freed = r.freeFromCache(spec, need);
      takes.emplace_back(r.cache.leafVisits() - before, freed.outcome, freed.pages, freed.stateBuffers);
      r.land();
      r.cache.checkInvariants();
    };
    claim(test::kInServiceGrowth, {.pages = 1});
    claim(test::kInServiceGrowth, {.bytes = 1});
    while (r.stateStep(ReclaimClass::InUse).gave())
      r.poll();
    require(r.copyAhead(r.last[conversations - 2]), "a newer chain was not copied ahead");
    claim(cannotWait, {.pages = 1});
    claim(test::kInServiceGrowth, {.hostRefused = true, .pages = 1});
    r.conversation(conversations + 1, 4);
    claim(cannotWait, {.pages = 1});
    for (uint32_t round = 0; round < 4; ++round) {
      claim(test::kInServiceGrowth, {.pages = 1});
      claim(test::kInServiceGrowth, {.bytes = 1});
    }
    return takes;
  };
  const std::vector<Take> few = run(8), many = run(32);
  uint64_t leaves = 0;
  for (size_t index = 0; index < few.size(); ++index) {
    require(few[index] == many[index], "take " + std::to_string(index) + " in a cache of 32 conversations was given " +
                                           std::to_string(std::get<0>(many[index])) + " leaves, in one of 8 " +
                                           std::to_string(std::get<0>(few[index])) + ", or freed something else");
    leaves += std::get<0>(few[index]);
  }
  require(leaves > 0, "no take was given a leaf");
}

// A resident leaf waits among the leaves of what is in use while a state below it, on the SSD at a block that left RAM,
// is in use, and among the others again once the use ends (checkInvariants checks its kind).
TEST(LeafFollowsTheUseOfAStateBelowIt) {
  Rig r({.pages = 8, .ssd = true});
  const uint64_t last = r.shelve(1, 2);
  r.demoteLeaves();
  require(!r.cache.residentChainPages({&last, 1}) && r.states().entries == 1 && r.states().diskBytes,
          "the state's block did not leave RAM with its state on the SSD");
  r.cache.checkInvariants();
  {
    const StateUse use = r.cache.useState(last);
    r.cache.checkInvariants();
  }
  r.cache.checkInvariants();
}

// Counted by peek, and freed by takes until one takes nothing.
std::pair<uint32_t, uint32_t> countAndTakePages(Rig &r, const VictimQuery &query) {
  uint32_t counted = 0;
  for (const engine::Victim &unit : test::offered(r.cache, query))
    counted += unit.pages;
  const uint32_t before = r.pool.freePageCount();
  for (std::optional<engine::Victim> unit = r.cache.peek(query, nullptr);
       unit && r.cache.take(query, *unit).outcome != FreeOutcome::Short; unit = r.cache.peek(query, nullptr)) {
  }
  r.cache.checkInvariants();
  return {counted, r.pool.freePageCount() - before};
}

// A page need's walk offers each dead leaf once and never overstates what it frees.
TEST(PageWalkOffersEachDeadLeafOnce) {
  Rig r({.pages = 8});
  const uint64_t first = r.chain(1, 2).second[0];
  r.publish(first);
  const auto [counted, freed] = countAndTakePages(r, test::query({.cls = ClaimClass::Growth}, {.pages = 2}));
  require(counted == 1 && freed == 1 && r.resident(first),
          "the walk counted " + std::to_string(counted) + " pages, taking its units freed " + std::to_string(freed));
}

// In place, a take keeps the page it frees for the attempt instead of releasing its extent.
TEST(EngineRefusedPageNeedIsADeviceNeed) {
  Rig r({.pages = 16});
  for (uint64_t id = 1; id <= 3; ++id)
    r.conversation(id, 2, ram());
  r.trim();
  uint32_t takes = 0;
  for (FreeResult step;
       (step = r.takeFirst({.cls = ClaimClass::InService}, {.bytes = 100, .pages = 2})).outcome == FreeOutcome::Met;
       ++takes)
    require(step.nowBytes % 100 == 0 && (step.nowBytes || step.stateBuffers == 1 || step.pages),
            "a take released no whole extent, gave up no state and kept no page");
  require(takes == 9 && r.pool.freePageCount() == 6 && !r.states().entries, "the takes left pages cached or states");
}

// A page need's walk reaches parents that become leaves and leaves under states; its takes free what its units counted.
TEST(PageNeedReachesParentsAndLeavesUnderStates) {
  for (const bool hostRefused : {false, true}) {
    for (const bool states : {false, true}) {
      Rig r({.pages = 16});
      for (uint64_t id = 1; id <= (states ? 3 : 1); ++id)
        r.conversation(id, states ? 2 : 6, states ? ram() : nullptr);
      const auto [counted, freed] = countAndTakePages(
          r, test::query({.cls = ClaimClass::InService}, {.hostRefused = hostRefused, .pages = states ? 6u : 4u}));
      require(counted == 6 && freed == 6 && !r.states().entries,
              std::string(hostRefused ? "a page scan" : "a page need") + (states ? " under states" : "") + " counted " +
                  std::to_string(counted) + " pages, freed " + std::to_string(freed));
    }
  }
}

// A device unit freed only by demotions is marked later, and take() reports the extent they complete.
TEST(DeviceUnitReportsWhatItsDemotionsReturn) {
  Rig r({.pages = 8, .ssd = true, .quota = 1000});
  r.shelve(1, 4);
  const VictimQuery query = test::query({.cls = ClaimClass::Host}, {.bytes = 100});
  const std::optional<engine::Victim> unit = r.cache.peek(query, nullptr);
  require(unit && unit->later, "the unit that demotes the leaf was not marked later");
  const uint64_t allocated = r.pool.allocatedBytes();
  const FreeResult taken = r.cache.take(query, *unit);
  require(taken.outcome == FreeOutcome::Pending && !taken.nowBytes && taken.laterBytes == 100 &&
              r.pool.allocatedBytes() == allocated && r.tier.demotions == 1,
          "taking the unit did not start the demotion, or did not say what lands");
  r.land();
  require(r.cache.releaseEmptyExtents(true) == 100, "the extent the landed page completed was not released");
}

// One unit of `unitBytes` above an empty floor: a pool that costs only its rebuild (an idle vision arena) or one the
// lanes read through (the expert store).
class UnitPool final : public model::ElasticPool {
public:
  explicit UnitPool(bool rebuildOnly, uint64_t unitBytes = 100) : rebuildOnly_(rebuildOnly), unitBytes_(unitBytes) {}
  [[nodiscard]] model::PoolState state() const override {
    return {.name = "unit",
            .currentBytes = units * unitBytes_,
            .capBytes = unitBytes_,
            .releaseUnitBytes = units ? unitBytes_ : 0u,
            .rebuildOnly = rebuildOnly_};
  }
  [[nodiscard]] uint64_t release(uint64_t) override { return std::exchange(units, 0) * unitBytes_; }
  [[nodiscard]] metal::AllocationResult grow(const metal::AllocationAdmission &) override { return {}; }
  uint64_t units = 1;

private:
  bool rebuildOnly_;
  uint64_t unitBytes_;
};

// A claim of `bytes` that can wait, for in-service work that reaches what is in use, over the cache and the pools.
FreeResult claimBytes(Rig &r, uint64_t bytes, std::initializer_list<UnitPool *> pools = {}) {
  MemoryLedger ledger;
  ledger.addSource(r.cache);
  test::tellReturning(ledger, r.cache);
  for (UnitPool *pool : pools)
    static_cast<void>(ledger.addPool(*pool));
  return claimFrom(ledger, test::kInServiceGrowth, {.bytes = bytes});
}

// What frees now, then a pool that costs its rebuild, then what needs a write, then the store.
TEST(ClaimTakesCopiedCacheThenRebuiltPoolsThenWrites) {
  Rig r({.pages = 8, .ssd = true, .quota = 1000});
  const uint64_t older = r.shelve(1, 1), newer = r.shelve(2, 1);
  require(r.copyAhead(newer), "the newer leaf was not copied ahead");
  r.trim();
  UnitPool arena(true), store(false);
  const auto inMemory = [&](uint64_t block) { return r.cache.residentChainPages({&block, 1}) != 0; };
  const uint32_t demotions = r.tier.demotions;
  const auto claim = [&] { return claimBytes(r, 100, {&arena, &store}); };
  require(claim().outcome == FreeOutcome::Met && r.tier.demotions == demotions && !inMemory(newer) && inMemory(older) &&
              arena.units && store.units,
          "a claim that can wait took more than the copied leaf that met its need");
  require(claim().outcome == FreeOutcome::Met && r.tier.demotions == demotions && inMemory(older) && !arena.units &&
              store.units,
          "a claim demoted a leaf before it took the pool that costs only its rebuild");
  const FreeResult freed = claim();
  require(freed.outcome == FreeOutcome::Pending && r.tier.demotions == demotions + 1 && store.units &&
              freed.laterBytes == 100,
          "a claim took the store before it demoted the older leaf");
  r.cache.checkInvariants();
}

// The claim waits for its own writes to land.
TEST(OwnDemotionsHoldBackTheStore) {
  Rig r({.pages = 24, .extentPages = 8, .ssd = true, .quota = 10000});
  const uint64_t leaf = r.shelve(1, 16);
  r.trim();
  UnitPool store(false, 800);
  require(claimBytes(r, 800, {&store}).outcome == FreeOutcome::Pending && r.tier.demotions == r.tier.transferLimit &&
              store.units && r.cache.residentChainPages({&leaf, 1}),
          "a claim whose own demotions filled the tier took the store");
  r.cache.checkInvariants();
}

// A memory reclaim demotes only what completes an extent beside the free pages: with half an extent free, half an
// extent of demotions meets an extent's need.
TEST(DemotionsStopWhereTheyCompleteAnExtent) {
  Rig r({.pages = 24, .extentPages = 8, .ssd = true, .transfers = 64, .quota = 10000});
  r.shelve(1, 8);
  // A request holds half of the second extent.
  r.begin(2, 4 * kPage);
  r.trim();
  const FreeResult freed = claimBytes(r, 800);
  require(freed.outcome == FreeOutcome::Pending && freed.laterBytes == 800 && r.tier.demotions == 4,
          "a claim demoted " + std::to_string(r.tier.demotions) + " pages for an extent half free");
  r.cache.checkInvariants();
}

// A release now of the free pages beside a landing cancels it: the claim takes the extent and the store.
TEST(AReleaseOfWhatALandingCompletesCountsOnce) {
  Rig r({.pages = 16, .extentPages = 4, .ssd = true, .quota = 10000});
  r.shelve(1, 1);
  UnitPool store(false, 400);
  require(claimBytes(r, 100, {&store}).laterBytes == 400 && store.units,
          "the leaf's demotion did not complete an extent");
  r.begin(2, 3 * kPage);
  r.conversation(3, 1);
  require(r.pool.freePageCount() == 3 && r.cache.returning().landingBytes == 400, "fixture geometry changed");
  claimBytes(r, 800, {&store});
  require(r.pool.freePageCount() == 0 && !store.units,
          "a claim counted the free pages a landing completes an extent with twice");
  r.cache.checkInvariants();
}

// A state on the leaf keeps its page as the demotion lands; the unit that takes the state counts the extent.
TEST(ATakeCountsTheLandingItLetsFree) {
  Rig r({.pages = 16, .extentPages = 4, .ssd = true, .quota = 10000});
  const uint64_t leaf = r.shelve(1, 1);
  require(claimBytes(r, 100).laterBytes == 400, "the leaf's demotion did not complete an extent");
  r.publish(leaf);
  require(r.pool.freePageCount() == 3 && r.tier.demotions == 1 && r.cache.returning().landingBytes == 0,
          "fixture geometry changed");
  const VictimQuery query = test::query(test::kInServiceGrowth, {.bytes = 400, .stateBuffers = 1});
  const std::optional<engine::Victim> unit = r.cache.peek(query, nullptr);
  require(unit && !unit->write && !unit->later && unit->stateBuffers == 1, "the state was not offered first");
  const FreeResult taken = r.cache.take(query, *unit);
  require(!r.resident(leaf) && taken.laterBytes == 400 && r.cache.returning().landingBytes == 400,
          "taking the state did not let the landing complete the extent");
  require(unit->bytes >= taken.nowBytes + taken.laterBytes, "the unit counted less than its take freed");
  r.land();
  r.cache.checkInvariants();
}

// The release takes free pages that the credited landing needed: it reports nothing new and the claim waits.
TEST(AReleaseNetsTheLandingAnEarlierTakeCredited) {
  Rig r({.pages = 20, .extentPages = 4, .ssd = true, .quota = 10000});
  r.shelve(1, 1);
  r.conversation(2, 6, std::make_shared<QuotaState>(r.budget, false));
  r.stateToDisk();
  require(r.evictStep().gave() && r.tier.demotions == 1, "the leaf was not demoted");
  r.begin(3, 11 * kPage);
  r.budget->setLimitBytes(r.budget->usedBytes());
  require(r.pool.freePageCount() == 2 && r.pool.allocatedExtents(kv::PageForm::Full) == 5, "fixture geometry changed");
  // As the ledger takes (MemoryLedger::take): each take passes the landing credited before it and not netted.
  VictimQuery query = test::query({.cls = ClaimClass::Growth, .requestId = 1}, {.bytes = 800});
  const std::optional<engine::Victim> later = r.cache.peek(query, nullptr);
  require(later && later->write && later->later && later->bytes == 400, "the unit that writes was not offered first");
  const FreeResult credited = r.cache.take(query, *later);
  require(credited.laterBytes == 400 && !credited.nowBytes && !credited.nettedBytes && r.pool.freePageCount() == 7 &&
              !r.states().entries,
          "the later unit's take did not let the landing complete an extent");
  const std::optional<engine::Victim> now = r.cache.peek(query, nullptr);
  require(now && !now->write && !now->later && now->bytes == 400, "the unit that frees now did not count the extent");
  VictimQuery taking = query;
  taking.landingCredited = credited.laterBytes;
  const uint64_t before = r.pool.allocatedBytes();
  const FreeResult netted = r.cache.take(taking, *now);
  require(before - r.pool.allocatedBytes() == 400 && netted.outcome == FreeOutcome::Met && !netted.nowBytes &&
              !netted.laterBytes && netted.nettedBytes == 400 && netted.nettedCredited == 400 &&
              r.pool.freePageCount() == 4,
          "the release did not net the landing it cancelled: " + gaveText(netted));
  // Credited all it freed, the claim has no unit left: it waits, and no unit repeats.
  require(!r.cache.peek(query, nullptr), "a unit was offered after the release netted the landing");
  r.cache.endRequest(3);
  r.land();
  r.cache.checkInvariants();
}

// Past its first step it keeps every page it frees, or it would credit a landing twice.
TEST(AnInPlaceTakeCreditsNoLandingPastItsFirstStep) {
  Spilling s;
  s.control->capacity = 3;
  s.conversation(1, 1, s.tiered());
  s.conversation(11, 1, s.tiered());
  // A chain whose state on the SSD keeps its pages, which free only later, sharing its first block with the
  // conversation whose pages spill below.
  s.conversation(3, 3, s.tiered());
  s.start(2, branchOf(promptOf(3000, 1), 1, 503'000, 5), 6);
  require(s.cache.writeThrough() == 6 && s.land() && s.cache.spillWritten(SpilledExtents::KeepRunway).granted(),
          "fixture: the spill's pages did not move to the Index form");
  for (int state = 0; state < 3; ++state)
    s.stateToDisk();
  // The two leaves' demotions, the spilling request's pages held.
  for (int leaf = 0; leaf < 2; ++leaf)
    require(s.evictStep(ReclaimClass::Ordinary).gave(), "fixture: a leaf was not demoted");
  for (const uint64_t id : {4, 6, 7, 8})
    s.conversation(id, 1);
  s.cache.endRequest(2);
  s.begin(10, 5 * kPage);
  s.cache.endRequest(10);
  require(s.pool.freePageCount(kv::PageForm::Full) == 6 && s.pool.allocatedExtents(kv::PageForm::Full) == 4 &&
              s.tier.demotions == 8 && s.cache.returning().landingBytes == 400,
          "fixture geometry changed");
  VictimQuery query = test::query({.cls = ClaimClass::Host}, {.bytes = 1200, .pages = 5, .form = kv::PageForm::Index});
  const std::optional<engine::Victim> unit = s.cache.peek(query, nullptr);
  require(unit && !unit->write && unit->bytes == 400 && unit->pages == 4, "the unit that frees now was not counted");
  query.lackingBytes = 1200;
  query.lackingPages = 5;
  const uint64_t before = s.pool.allocatedBytes();
  const FreeResult taken = s.cache.take(query, *unit);
  require(taken.nowBytes + taken.laterBytes <= unit->bytes && before - s.pool.allocatedBytes() == 400 &&
              taken.pages == 4,
          "in place, a take freed other than the 400 bytes its unit counted: " + gaveText(taken));
  s.land();
  s.cache.checkInvariants();
}

// Two pages lacking, beside one unrelated page and a chain at each point.
void exchangesBesideAPoint(bool writesAhead) {
  enum class Point { Cold, Read, Writing, Closed, Copied, Staged };
  for (const Point point : {Point::Cold, Point::Read, Point::Writing, Point::Closed, Point::Copied, Point::Staged}) {
    if (writesAhead && point != Point::Cold)
      continue;
    Rig r({.pages = 6, .runway = 5, .ssd = true});
    const std::vector<uint32_t> prompt(4 * kPage + 1, 41);
    const bool closed = point == Point::Closed || point == Point::Copied;
    r.control->ready = point != Point::Writing && !closed;
    const uint64_t leaf = r.cachePrompt(1, prompt, {}, r.tiered());
    if (point != Point::Staged) {
      require(r.stateStep().gave(), "state did not start writing");
      r.poll();
      if (point == Point::Copied) {
        r.tier.transferLimit = 4;
        static_cast<void>(r.cache.persist(leaf));
        r.land();
        require(r.diskBlocks() == 4 && r.evictStep().gave(), "the copied leaf did not leave its ancestors in memory");
      } else {
        r.demoteLeaves();
      }
    }
    r.chain(2, 1);
    if (point == Point::Staged)
      r.publish(r.cache.probe(prompt, {}).restoredChain().front());
    CacheLookup read;
    if (point == Point::Read)
      read = r.cache.lookup(prompt, {});

    // The KV file can stop taking writes while a separate state write is pending.
    r.tier.writableFile = !closed;
    MemoryLedger ledger;
    ledger.addSource(r.cache);
    const ClaimSpec spec{.cls = ClaimClass::Start, .requestId = 3, .timing = NeedTiming::Immediate};
    const Need need{.bytes = 200, .unheldStateBuffer = true, .keptPages = {r.pool.freePageCount()}, .afterStart = true};
    const auto exchange = [&] {
      const ClaimId id = ledger.open(spec);
      const FreeResult freed = ledger.free(id, need, 0, MemoryPressure::Warning, FreeMode::ImmediateExchange);
      ledger.close(id);
      r.cache.checkInvariants();
      return freed;
    };
    const auto whole = [&] { return r.cache.probe(prompt, {}).cachedTokens() == 4 * kPage; };
    const uint64_t cached = r.cachedPages(), offer = ledger.available(spec, need, 0, MemoryPressure::Warning);
    const FreeResult taken = exchange();
    if (point == Point::Copied)
      require(offer == 200 && taken.nowBytes == 200 && taken.outcome == FreeOutcome::Met,
              "the exchange missed an idle chain");
    else
      require(offer == 100 && !taken.nowBytes && taken.outcome == FreeOutcome::Short && r.cachedPages() == cached &&
                  whole(),
              point == Point::Cold ? "an exchange gave up an idle chain with no copy"
                                   : "a busy chain paid for an exchange or cost an unrelated page");
    if (!writesAhead)
      continue;
    // The exchange takes nothing meanwhile; the next turn finds its whole prefix.
    const uint32_t demotions = r.tier.demotions;
    for (int each = 0; each < 2; ++each) {
      ledger.writeAhead(spec, need, 200 - offer, MemoryPressure::Warning);
      require(r.tier.demotions == demotions + 1 && r.cachedPages() == cached,
              "the chain an exchange lacked was not written once, or went before its copy landed");
    }
    r.land();
    const FreeResult met = exchange();
    require(met.outcome == FreeOutcome::Met && met.nowBytes == 200 && whole(),
            "the exchange was not paid once the chain was written, or the chain was lost");
  }
}

// The other pages lead to a point that somebody reads, writes or will write, or have no copy.
TEST(AnImmediateExchangeKeepsTheAncestorsOfABusyPoint) { exchangesBesideAPoint(false); }

// An idle chain with no copy pays once written, starting for the exchange that lacked it (Cache::writeAhead).
TEST(AnExchangeHasTheIdleChainItLacksWritten) { exchangesBesideAPoint(true); }

// It stays only while the state being written lies in its own subtree.
TEST(ADiskSubtreeGoesBesideAStateWriteElsewhere) {
  for (const bool inside : {false, true}) {
    CacheFixture f({.ssd = true});
    const auto held = std::make_shared<TransferControl>();
    held->ready = false;
    const auto writeHeld = [&](uint32_t block) {
      f.publish(block, std::make_shared<TieredState>(held));
      require(f.stateStep().gave(), "a state was not written");
    };
    if (inside) {
      writeHeld(3);
    } else {
      f.publishTiered(3);
      f.stateToDisk();
    }
    f.demoteLeaves();
    if (!inside)
      writeHeld(0);
    f.tier.writableFile = false;
    const auto subtree = [&](bool stays) { return f.cachedPages() == 2 + stays && f.diskBlocks() == stays; };
    require(subtree(true), "fixture geometry changed");
    require(f.evictStep().gave() != inside && subtree(inside),
            inside ? "the disk subtree went under the state being written"
                   : "a state's write elsewhere kept the leaf and its disk subtree");
    held->ready = true;
    f.poll();
    if (inside)
      require(f.evictStep().gave() && subtree(false), "the disk subtree stayed once the write had landed");
    f.cache.checkInvariants();
  }
}

// Its child is still resident when it lands.
TEST(ADemotionStartedBeforeItsChildsCountsNoLanding) {
  CacheFixture f({.ssd = true, .transfers = 64});
  const uint64_t child = extendBesideDemotion(f);
  f.cache.endRequest(2);
  f.Rig::publishTiered(child);
  f.stateToDisk();
  require(f.evictStep().gave() && f.tier.demotions == 2, "the child's demotion did not start");
  // Every unit a claim that can wait is offered as freeing with no write frees what it counted.
  const VictimQuery query = test::query(test::kInServiceGrowth, {.bytes = 200});
  for (std::optional<engine::Victim> unit = f.cache.peek(query, nullptr); unit && !unit->write;
       unit = f.cache.peek(query, nullptr)) {
    const FreeResult taken = f.cache.take(query, *unit);
    require(taken.nowBytes + taken.laterBytes >= unit->bytes,
            "a unit counted " + std::to_string(unit->bytes) + " bytes with no write; its take gave " + gaveText(taken));
    if (!taken.gave())
      break;
  }
  f.land();
  f.cache.checkInvariants();
}

// The take that writes makes the quota give up a point, which turns another into history that it then releases.
TEST(APointTheQuotaLeftHistoryCountsWithTheQuota) {
  Windowed w({.ssd = true, .transfers = 16, .quota = 100000, .states = 8});
  // The request runs its prompt to each of these pages and leaves a point there, on the SSD.
  const auto points = [&](uint64_t id, const std::vector<uint32_t> &prompt, std::initializer_list<uint32_t> at) {
    w.grow(id, prompt.size());
    for (const uint32_t pages : at) {
      w.cache.publishCommittedBlocks(id, prompt, pages * kPage, {});
      require(w.publishToDisk(w.blockAt(id, pages), false, id), "fixture: a publication to the SSD was refused");
      w.poll();
    }
  };
  // Writes the units of the points on the SSD whose pages are idle, then drops two copied leaves.
  const auto writeAndDrop = [&](uint32_t others) {
    for (int step = 0; step < 8 && w.units() > others; ++step) {
      static_cast<void>(w.takeStep(test::kInServiceGrowth, {.pages = 2 * Windowed::kUnitPages}));
      w.land();
    }
    for (uint32_t leaf = 0; leaf < 2; ++leaf)
      require(w.evictStep().gave(), "fixture: a copied leaf was not dropped");
  };
  // The oldest point, on the SSD wholly, one its conversation went on from to a point of its own (a finished request's
  // last point alone supersedes nothing).
  const std::vector<uint32_t> shared = promptOf(1000, 2), running = branchOf(shared, 2, 30'000, 2);
  w.cache.beginRequest(1);
  points(1, branchOf(shared, 2, 20'000, 2), {3, 4});
  const uint64_t gone = w.blockAt(1, 3);
  w.cache.endRequest(1);
  writeAndDrop(0);
  // The lane's conversation: the point where they part and its own, both on the SSD.
  {
    const CacheLookup lookup = w.cache.lookup(running, {});
    w.cache.beginRequest(2);
    require(w.admitRestore(2, lookup).granted(), "fixture: the lane did not take the shared pages");
  }
  points(2, running, {2, 4});
  const uint64_t point = w.blockAt(2, 2);
  // Two conversations apart, their points' tails written and dropped, their first blocks without copies.
  const uint32_t lanes = w.units();
  for (const auto [id, pages] : {std::pair{uint64_t{3}, 4u}, {uint64_t{5}, 3u}}) {
    w.cache.beginRequest(id);
    points(id, promptOf(static_cast<uint32_t>(id) * 14'000, pages), {pages});
    w.cache.endRequest(id);
    writeAndDrop(lanes);
  }
  // A state in RAM on the lane's chain, newer than those leaves, that waits for a write.
  w.publishAt(2, 3);
  // Only now does the lane let the units its window passed go.
  w.cut(2);
  w.trim();
  w.budget->setLimitBytes(w.budget->usedBytes());
  // A request holds free pages, so that a demotion's landing beside the one left completes no extent.
  w.begin(4, 3 * kPage);
  require(w.pool.freePageCount() == 1 && w.states().entries == 7 && w.cache.newestPoint(point) &&
              w.cache.newestPoint(gone),
          "fixture geometry changed");
  const VictimQuery query = test::query(test::kInServiceGrowth, {.bytes = 400, .stateBuffers = 1});
  // Takes as the ledger takes them, of what lands later, until the quota gives the oldest point up.
  for (int step = 0; step < 6 && w.cache.newestPoint(gone); ++step) {
    const uint64_t elsewhere = w.cache.unitsFreedElsewhere();
    std::optional<engine::Victim> unit = w.cache.peek(query, nullptr);
    while (unit && !unit->later)
      unit = w.cache.peek(query, &*unit);
    require(unit.has_value(), "fixture: no unit was offered");
    static_cast<void>(w.cache.take(query, *unit));
    if (!w.cache.newestPoint(gone))
      require(!w.cache.newestPoint(point) && w.cache.unitsFreedElsewhere() > elsewhere,
              "a take whose write gave a point up released the point that left history with no write, and counted its "
              "units as the walk's releases");
    w.land();
  }
  require(!w.cache.newestPoint(gone), "fixture: the quota gave no point up");
  w.cut(2);
  w.cache.endRequest(2);
  w.cache.endRequest(4);
  w.cache.checkInvariants();
}

// Growth counts no page a copy in flight holds: the copy frees nothing until it lands, so the dead leaf beside it,
// which alone cannot fund the unit, stays.
TEST(GrowthCountsNoPageInTransfer) {
  Rig r({.pages = 8, .ssd = true, .transfers = 64, .quota = 10000});
  const uint64_t dead = r.conversation(1, 1), copied = r.shelve(2, 3);
  require(r.cache.persist(copied) == PersistStatus::Started, "the chain was not copied ahead");
  r.trim();
  MemoryLedger ledger;
  ledger.addSource(r.cache);
  const FreeResult freed =
      claimFrom(ledger, {.cls = ClaimClass::Growth, .timing = NeedTiming::Immediate}, {.bytes = 300});
  require(freed.outcome == FreeOutcome::Short && !freed.nowBytes && r.cache.residentChainPages({&dead, 1}),
          "growth took the dead leaf for a unit only copies in flight could fund");
}

TEST(GrowthCountsNoStateThatWaitsForAWrite) {
  Rig r({.pages = 8, .ssd = true});
  r.control->ready = false;
  const uint64_t dead = r.conversation(1, 2);
  r.conversation(2, 1, r.tiered());
  // The resume point, which growth keeps, copied ahead: its write holds the staging buffer.
  const uint64_t point = r.conversation(3, 1, r.tiered());
  require(r.cache.persist(point) == PersistStatus::Started && r.control->slots == 1, "the resume point was not copied");
  r.trim();
  MemoryLedger ledger;
  ledger.addSource(r.cache);
  r.tellBuffers(ledger);
  const FreeResult freed =
      claimFrom(ledger, {.cls = ClaimClass::Growth, .timing = NeedTiming::Immediate}, {.bytes = 200});
  require(freed.outcome == FreeOutcome::Short && !freed.nowBytes && r.cache.residentChainPages({&dead, 1}),
          "growth took the dead leaf for a unit only a state's write could fund");
}

// Without the staging buffer a state is written from its own buffers: they and its chain free once the write lands, and
// no claim that cannot wait is promised them before.
TEST(AStateWrittenInPlaceFreesOnceItsWriteLands) {
  CacheFixture f;
  f.control->ready = false;
  f.control->staging = false;
  f.publishTiered(3);
  MemoryLedger ledger;
  ledger.addSource(f.cache);
  test::tellReturning(ledger, f.cache);
  f.tellBuffers(ledger);
  const auto free = [&](NeedTiming timing, uint64_t bytes) {
    const FreeOutcome outcome =
        claimFrom(ledger, {.cls = ClaimClass::Start, .timing = timing}, {.bytes = bytes}).outcome;
    f.cache.checkInvariants();
    return outcome;
  };
  require(free(NeedTiming::Immediate, 100) == FreeOutcome::Short && !f.control->slots && f.resident(3),
          "a claim that cannot wait took a state only a write in place frees");
  require(free(NeedTiming::CanWait, 100) == FreeOutcome::Pending && f.control->slots == 1 && f.resident(3),
          "a claim that can wait did not start the state's write");
  require(!ledger.available({.cls = ClaimClass::Start, .timing = NeedTiming::Immediate}, {.bytes = 1000}, 0,
                            MemoryPressure::Normal) &&
              free(NeedTiming::Immediate, 100) == FreeOutcome::Short && f.resident(3),
          "a claim that cannot wait was promised what a write in flight holds");
  // The state's buffers and the four extents of its chain.
  f.control->ready = true;
  require(f.cache.pollTransfers() && free(NeedTiming::Immediate, 500) == FreeOutcome::Met && !f.resident(3),
          "the state and its KV did not free once the write landed");
}

// Write-behind counts the KV a state's copy frees beside the extent kept for the next request.
TEST(ACopyAheadCountsTheKvUnderItsState) {
  CacheFixture f({.ssd = true, .slots = 16, .transfers = 64});
  f.control->ready = false;
  f.publishTiered(3);
  while (!f.control->slots) {
    require(f.cache.persist(f.blocks[3]) == PersistStatus::Started, "the point was not copied ahead");
    f.land();
  }
  require(!f.cache.needsWriteAhead(400) && f.cache.needsWriteAhead(401),
          "the KV under a state being written did not count as what its landing frees");
}

// History that leaves unwritten frees its state and the copied KV it alone keeps at once: a claim that cannot wait
// counts and takes both, and the staging buffer writes the oldest state that is written, the chain's first.
TEST(HistoryThatLeavesUnwrittenFreesNow) {
  for (const bool staging : {false, true}) {
    CacheFixture f({.ssd = true, .slots = 16, .transfers = 16, .states = 4});
    f.control->staging = staging;
    for (uint32_t point = 0; point < 4; ++point) {
      f.publishTiered(point);
      if (point >= 2)
        f.copyAhead(f.blocks[point]);
    }
    MemoryLedger ledger;
    ledger.addSource(f.cache);
    f.tellBuffers(ledger);
    const ClaimSpec spec{.cls = ClaimClass::Start, .timing = NeedTiming::Immediate};
    const uint64_t bytes = staging ? 800 : 600;
    require(ledger.available(spec, {.bytes = 1000}, 0, MemoryPressure::Normal) == bytes &&
                claimFrom(ledger, spec, {.bytes = bytes}).outcome == FreeOutcome::Met &&
                f.control->slots == (staging ? 3 : 2),
            "a claim that cannot wait missed history that leaves unwritten, or wrote it");
    f.cache.checkInvariants();
  }
}

// Growth that cannot wait takes the state, starting its write, then those blocks.
TEST(StagedStateFreesItsCopiedChain) {
  Rig r({.pages = 8, .ssd = true, .slots = 16, .transfers = 64, .states = 4});
  // A conversation of three blocks with points at the second and third, copied with their chain.
  const std::vector<uint64_t> blocks = r.chain(1, 3).second;
  r.publishTiered(blocks[1]);
  r.publishTiered(blocks[2]);
  require(r.copyAhead(blocks[2]) && r.tier.demotions == 3, "the newest point was not copied with its chain");
  // The resume point, which growth keeps, on a block of its own.
  r.conversation(2, 1, ram());
  r.trim();
  MemoryLedger ledger;
  ledger.addSource(r.cache);
  r.tellBuffers(ledger);
  // Both states' buffers and two of the chain's three extents, the third the runway growth keeps.
  const FreeResult freed =
      claimFrom(ledger, {.cls = ClaimClass::Growth, .timing = NeedTiming::Immediate}, {.bytes = 400});
  require(freed.outcome == FreeOutcome::Met && freed.nowBytes == 200 && !r.resident(blocks[1]) &&
              r.states().offloads == 2 && r.tier.demotions == 3,
          "growth did not take the state the staging buffer writes and the copied chain it frees");
  r.cache.checkInvariants();
}

} // namespace

int main(int argc, char **argv) { return test::runTests("engine-cache", argc, argv); }
