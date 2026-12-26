#include "engine/MemoryLedger.hpp"

#include "Checked.hpp"
#include "engine/MemoryGovernor.hpp"

#include <algorithm>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace splash::engine {

namespace {

constexpr double kMiB = double(1ULL << 20);

// Decode's KV growth comes first within a priority. A pending read keeps its own rank.
bool holdsAhead(const ClaimState &other, const ClaimSpec &spec) noexcept {
  const auto order = [](const ClaimRank &r, bool kv) { return std::tuple(r.priority, kv && r.decoding, r); };
  return other.waiting && order(other.spec.rank, other.waitingForKvGrowth) > order(spec.rank, spec.kvGrowth);
}

const char *className(ClaimClass cls) noexcept {
  switch (cls) {
  case ClaimClass::Floor: return "floor";
  case ClaimClass::InService: return "in-service";
  case ClaimClass::Start: return "start";
  case ClaimClass::Optional: return "optional";
  case ClaimClass::Growth: return "growth";
  case ClaimClass::Host: return "host";
  }
  return "host";
}

const char *outcomeName(FreeOutcome outcome) noexcept {
  switch (outcome) {
  case FreeOutcome::Met: return "met";
  case FreeOutcome::Pending: return "pending";
  case FreeOutcome::Short: return "short";
  }
  return "short";
}

// One bit per decision a request's claim logged since its last grant.
constexpr uint8_t decisionBit(FreeOutcome outcome) noexcept { return uint8_t(1U << static_cast<unsigned>(outcome)); }
constexpr uint8_t kMetPastTheHost = 1U << 3U, kRefusedAfterMet = 1U << 4U;
constexpr uint8_t kWaits = decisionBit(FreeOutcome::Pending) | decisionBit(FreeOutcome::Short);
// Longer than a copy takes to land, which every next page off the cache waits for.
constexpr double kQuietWaitSeconds = 1.0;

// Marks the decision. A kind of need is what it lacks, not how much.
bool newDecision(ClaimState &claim, const Need &need, uint8_t decision) {
  const ClaimState::Logged::Lack lack{.bytes = need.bytes != 0,
                                      .hostRefused = need.hostRefused,
                                      .pages = need.pages != 0,
                                      .stateBuffers = need.lacksStateBuffers(),
                                      .kv = need.kv,
                                      .form = need.form};
  auto found = std::ranges::find(claim.logged, lack, &ClaimState::Logged::lack);
  if (found == claim.logged.end())
    found = claim.logged.insert(claim.logged.end(), {lack});
  const bool fresh = !(found->decisions & decision);
  found->decisions |= decision;
  return fresh;
}

void describe(std::ostringstream &line, const ClaimSpec &spec, const Need *need, bool noteHostRefusal) {
  line << std::fixed << std::setprecision(1) << "Memory: " << className(spec.cls) << " claim";
  if (spec.requestId)
    line << " of request " << spec.requestId;
  if (!need)
    return;
  line << " needs " << double(need->bytes) / kMiB << " MiB";
  if (need->pages)
    line << ", " << need->pages << " pages";
  if (need->stateBuffers)
    line << ", " << need->stateBuffers << " state buffers";
  if (need->unheldStateBuffer)
    line << ", a state buffer no cached state holds";
  if (noteHostRefusal && need->hostRefused)
    line << ", refused by the host";
}

} // namespace

TakeRights takeRights(const ClaimSpec &spec, const Need &need, MemoryPressure pressure,
                      std::optional<RequestPriority> highestLane) {
  using Reuse = TakeRights::CertainReuse;
  using Reserves = TakeRights::Reserves;
  using LaneStart = TakeRights::LaneStart;
  using Lanes = TakeRights::Lanes;
  if (spec.cls == ClaimClass::Floor)
    throw std::logic_error("a Floor claim takes nothing: the start and a weights restore pass only the host's rule");
  // The engine's own optional work takes no unit, so every right is the narrowest.
  if (spec.cls == ClaimClass::Optional && !spec.requestId)
    return {};
  const bool critical = pressure == MemoryPressure::Critical;
  const bool host = spec.cls == ClaimClass::Host;
  const bool inService = spec.cls == ClaimClass::InService;
  const bool hostCritical = host && critical;
  // An immediate exchange counts only what frees at once, so it may take store growth but no queued chain.
  const bool exchange = spec.cls == ClaimClass::Start && spec.timing == NeedTiming::Immediate;
  const bool waits = (host ? !critical : spec.timing == NeedTiming::CanWait) && !need.hostRefused;
  const bool belowALane = highestLane && *highestLane < spec.priority;
  return {.units = true,
          .waitsForWrites = waits,
          .unwritten = critical,
          .waitsForLandings = waits && !host,
          .inUse = (inService && waits && spec.reach == ReclaimClass::InUse) || hostCritical,
          .certainReuse = spec.cls == ClaimClass::Growth || (host && !critical && !spec.takesReuse) ? Reuse::None
                          : spec.cls == ClaimClass::Optional || exchange ? Reuse::ResumePoint
                                                                         : Reuse::All,
          .reserves = critical || inService || spec.cls == ClaimClass::Start ? Reserves::NextExtent : Reserves::None,
          .rebuiltPools = !belowALane && spec.cls != ClaimClass::Growth,
          .storeAboveFloor = !belowALane && ((inService && waits) || hostCritical || (exchange && need.afterStart)),
          .passCommand = inService && waits && spec.supersedes,
          .convertLane = inService && waits && spec.kvGrowth ? spec.requestId : 0,
          .lanes = need.hostRefused || spec.laneNeeds                      ? Lanes::Own
                   : host && pressure != MemoryPressure::Normal            ? Lanes::All
                   : waits && (inService || spec.cls == ClaimClass::Start) ? Lanes::AtOrBelow
                                                                           : Lanes::None,
          .laneStart = critical                         ? LaneStart::First
                       : inService && waits && need.kv ? LaneStart::Last
                                                       : LaneStart::Kept};
}

bool VictimQuery::reaches(uint64_t lane, RequestPriority lanePriority) const noexcept {
  switch (rights.lanes) {
  case TakeRights::Lanes::None: return false;
  case TakeRights::Lanes::Own: return lane == requestId;
  case TakeRights::Lanes::AtOrBelow: return lane == requestId || lanePriority >= priority;
  case TakeRights::Lanes::All: return true;
  }
  return false;
}

// `bytes` are those beyond the room the claim has, `pages` the free ones of `form` in extents that stay.
struct MemoryLedger::Lacking final {
  uint64_t bytes = 0;
  uint32_t pages = 0;
  kv::PageForm form = kv::PageForm::Full;
  uint32_t buffers = 0;

  [[nodiscard]] bool none() const noexcept { return !bytes && !pages && !buffers; }
  // A need of bytes counts state buffers too, as they give bytes once they leave the model's pool.
  [[nodiscard]] bool meets(const Victim &victim) const noexcept {
    return (bytes && (victim.bytes || victim.stateBuffers || victim.kind == VictimKind::LaneStart)) ||
           (pages && victim.form == form && victim.pages) || (buffers && victim.stateBuffers);
  }
  // Any one measure met is enough.
  [[nodiscard]] bool covered(uint64_t freedBytes, uint32_t freedPages, uint32_t freedBuffers) const noexcept {
    return (bytes && freedBytes >= bytes) || (pages && freedPages >= pages) || (buffers && freedBuffers >= buffers);
  }
};

struct MemoryLedger::Account final {
  std::string name;
  std::function<uint64_t()> current;
  model::ElasticPool *pool = nullptr;
  uint64_t grows = 0;
  uint64_t shrinks = 0;
};

MemoryLedger::MemoryLedger() {
  accounts_.push_back(Account{.name = "fixed"});
}

MemoryLedger::~MemoryLedger() = default;

AccountId MemoryLedger::addAccount(std::string name, std::function<uint64_t()> currentBytes) {
  if (accounts_.size() > std::numeric_limits<uint8_t>::max())
    throw std::logic_error("the memory ledger has no account id left");
  if (!currentBytes)
    throw std::invalid_argument("an account the ledger pulls needs its current bytes");
  accounts_.push_back(Account{.name = std::move(name), .current = std::move(currentBytes)});
  return {static_cast<uint8_t>(accounts_.size() - 1)};
}

AccountId MemoryLedger::addPool(model::ElasticPool &pool) {
  if (accounts_.size() > std::numeric_limits<uint8_t>::max())
    throw std::logic_error("the memory ledger has no account id left");
  accounts_.push_back(Account{.name = std::string(pool.state().name), .pool = &pool});
  return {static_cast<uint8_t>(accounts_.size() - 1)};
}

void MemoryLedger::addSource(VictimSource &source) {
  if (std::ranges::find(sources_, &source) == sources_.end())
    sources_.push_back(&source);
}

void MemoryLedger::removeSource(VictimSource &source) noexcept { std::erase(sources_, &source); }

void MemoryLedger::setReturning(std::function<Returning()> all,
                                std::function<Returning(std::span<const uint64_t>)> ofRequests) {
  returning_ = std::move(all);
  returningFor_ = std::move(ofRequests);
}

void MemoryLedger::setBufferBytes(std::function<uint64_t(uint32_t, bool, bool)> bytes) {
  bufferBytes_ = std::move(bytes);
}

void MemoryLedger::setPageBytes(const std::array<uint64_t, kv::kPageForms> &bytes) noexcept { pageBytes_ = bytes; }

void MemoryLedger::setNow(double nowSeconds) noexcept { nowSeconds_ = nowSeconds; }

void MemoryLedger::setLanes(uint64_t demandBytes, std::optional<RequestPriority> highest) noexcept {
  laneDemandBytes_ = demandBytes;
  lanePriority_ = highest;
}

void MemoryLedger::setDecisionLog(std::function<void(std::string_view)> log) { log_ = std::move(log); }

ClaimId MemoryLedger::open(const ClaimSpec &spec) {
  const ClaimId id{nextClaim_++};
  claims_.emplace(id.value, ClaimState{.spec = spec});
  return id;
}

void MemoryLedger::update(ClaimId claim, const ClaimSpec &spec) { claims_.at(claim.value).spec = spec; }

void MemoryLedger::refused(ClaimId claim, const Need &need) {
  claims_.at(claim.value).refusal = {.bytes = need.bytes, .hostRefused = need.hostRefused};
}

void MemoryLedger::allocationRefused() noexcept { refusals_ = saturatingAdd(refusals_, uint64_t{1}); }

void MemoryLedger::setWaiting(ClaimId claim, bool waiting) {
  ClaimState &state = claims_.at(claim.value);
  if (waiting && !state.waiting)
    state.waitingSinceSeconds = nowSeconds_;
  state.waiting = waiting;
}

void MemoryLedger::setWaitsForMemory(ClaimId claim, bool waits) {
  std::optional<double> &since = claims_.at(claim.value).memoryWaitSinceSeconds;
  since = waits ? std::optional(since.value_or(nowSeconds_)) : std::nullopt;
}

void MemoryLedger::setHostRefusedWaiting(ClaimId claim, bool waiting) {
  claims_.at(claim.value).hostRefusedWaiting = waiting;
}

void MemoryLedger::setHostExempt(ClaimId claim, bool exempt) { claims_.at(claim.value).hostExempt = exempt; }

void MemoryLedger::granted(ClaimId claim, bool kv) {
  ClaimState &state = claims_.at(claim.value);
  const auto ended = [&](const ClaimState::Logged &logged) { return logged.lack.kv == kv; };
  if (std::ranges::any_of(state.logged, [&](const auto &logged) { return ended(logged) && (logged.decisions & kWaits); }))
    note(state.spec, nullptr, "granted");
  std::erase_if(state.logged, ended);
}

void MemoryLedger::refusedAfterMet(ClaimId claimId, const Need &need) {
  ClaimState &claim = claims_.at(claimId.value);
  if (!claim.spec.requestId || newDecision(claim, need, kRefusedAfterMet))
    note(claim.spec, &need, "met, yet refused again");
}

void MemoryLedger::close(ClaimId claim) noexcept { claims_.erase(claim.value); }

const ClaimState &MemoryLedger::claim(ClaimId claim) const { return claims_.at(claim.value); }

uint64_t MemoryLedger::heldByClaims(const ClaimSpec &spec, std::optional<uint64_t> self,
                                    std::span<uint32_t> pages) const noexcept {
  uint64_t held = 0;
  for (const auto &[id, state] : claims_)
    if (self != id && holdsAhead(state, spec)) {
      held = saturatingAdd(held, state.need.bytes);
      if (!pages.empty()) pages[static_cast<size_t>(state.need.form)] += state.need.pages;
    }
  return held;
}

uint64_t MemoryLedger::heldFor(const ClaimSpec &spec, std::optional<uint64_t> self) const noexcept {
  // The host's claim is for memory the host lacks, which no room under the engine's limit returns.
  if (spec.cls == ClaimClass::Host)
    return 0;
  const uint64_t lanes = spec.cls == ClaimClass::Growth ? laneDemandBytes_ : 0;
  return saturatingAdd(lanes, heldByClaims(spec, self));
}

uint64_t MemoryLedger::heldBytes(ClaimId claim) const { return heldFor(claims_.at(claim.value).spec, claim.value); }

std::array<uint32_t, kv::kPageForms> MemoryLedger::heldPages(ClaimId claim, uint64_t roomBytes) const {
  const ClaimState &self = claims_.at(claim.value);
  std::array<uint32_t, kv::kPageForms> held{};
  // Free pages could otherwise spend the bytes that earlier claims still miss, so those are held in pages too.
  const uint64_t bytes = saturatingSubtract(heldByClaims(self.spec, claim.value, held), roomBytes);
  for (size_t form = 0; form < held.size(); ++form)
    if (pageBytes_[form]) {
      const uint64_t pages = bytes / pageBytes_[form] + (bytes % pageBytes_[form] != 0);
      held[form] = static_cast<uint32_t>(
          std::min<uint64_t>(held[form] + pages, std::numeric_limits<uint32_t>::max()));
    }
  return held;
}

bool MemoryLedger::claimWaiting() const noexcept {
  return std::ranges::any_of(claims_, [](const auto &entry) { return entry.second.waiting; });
}

bool MemoryLedger::holdsGrowth() const noexcept {
  return std::ranges::any_of(claims_, [](const auto &entry) {
    return entry.second.spec.requestId && (entry.second.waiting || entry.second.hostRefusedWaiting);
  });
}

uint64_t MemoryLedger::hostRefusedWaitingBytes(ClaimId except) const noexcept {
  uint64_t bytes = 0;
  for (const auto &[id, state] : claims_)
    if (id != except.value && (state.waiting || state.hostRefusedWaiting) && state.refusal.hostRefused)
      bytes = saturatingAdd(bytes, state.refusal.bytes);
  return bytes;
}

uint64_t MemoryLedger::poolReleases() const noexcept {
  uint64_t units = 0;
  for (const Account &account : accounts_)
    units = saturatingAdd(units, account.shrinks);
  return units;
}

uint64_t MemoryLedger::largestGrowthUnit() const {
  uint64_t unit = 0;
  for (const Account &account : accounts_)
    if (account.pool && !account.pool->state().lent)
      unit = std::max(unit, account.pool->state().growUnitBytes);
  return unit;
}

Returning MemoryLedger::returning() const { return returning_ ? returning_() : Returning{}; }

bool MemoryLedger::copyDemand() const noexcept {
  return uncopiedReachedSeconds_ && nowSeconds_ - *uncopiedReachedSeconds_ <= kCopyDemandSeconds;
}

struct MemoryLedger::Run final {
  struct Took final {
    size_t source = 0;
    std::optional<AccountId> pool;
    Victim unit;
    uint64_t bytes = 0;
  };
  std::vector<Took> took;
  // Freed now and later, with those of its state buffers once they leave the model's pool.
  uint64_t bytes = 0;
  // What the model's pool can release beyond what it could before the run.
  uint64_t pooled = 0;
  uint32_t pages = 0;
  uint32_t buffers = 0;
  bool covered = false;
  FreeResult freed;
  // A unit it reached waits for a transfer in flight. Set only for a claim that can wait.
  bool pending = false;
  // It reached a cached unit that frees memory only once its copy lands.
  bool uncopied = false;
  // It took a unit whose loss costs work later.
  bool costly = false;
};

// Cheapest to lose first. Within a stage sources go before pools, each as registered, and a source in its own order.
class MemoryLedger::Order final {
public:
  struct Head final {
    std::optional<Victim> victim;
    std::optional<Victim> before;
    size_t source = 0;
    std::optional<AccountId> pool;
    // For a pool: its reading, and the bytes and units above its floor counted so far.
    model::PoolState state;
    uint64_t counted = 0;
    uint32_t units = 0;
  };

  Order(const MemoryLedger &ledger, const VictimQuery &query) : ledger_(ledger), query_(query) {
    const TakeRights &rights = query.rights;
    heads.reserve(ledger.sources_.size() + ledger.accounts_.size());
    for (size_t index = 0; index < ledger.sources_.size(); ++index)
      heads.push_back(Head{.victim = ledger.sources_[index]->peek(query, nullptr), .source = index});
    for (size_t index = 1; index < ledger.accounts_.size(); ++index) {
      const Account &account = ledger.accounts_[index];
      if (!account.pool)
        continue;
      Head head{.pool = AccountId{static_cast<uint8_t>(index)}, .state = account.pool->state()};
      if (!head.state.lent && !(head.state.rebuildOnly ? rights.rebuiltPools : rights.storeAboveFloor))
        continue;
      head.victim = poolUnit(head);
      heads.push_back(std::move(head));
    }
  }

  // From PassOrRelease on a loss costs work: a store's chunk reads until it regrows, memory in use a whole prefill.
  enum class Stage : uint8_t { Lent, FreeNow, Rebuild, NeedsWrite, PassOrRelease, StoreAboveFloor, InUse, LaneStart };
  [[nodiscard]] static Stage stage(const Head &head) {
    if (head.pool)
      return head.state.lent ? Stage::Lent : head.state.rebuildOnly ? Stage::Rebuild : Stage::StoreAboveFloor;
    if (head.victim->kind == VictimKind::LaneStart)
      return Stage::LaneStart;
    if (head.victim->kind != VictimKind::Memory)
      return Stage::PassOrRelease;
    if (head.victim->cls == ReclaimClass::InUse)
      return Stage::InUse;
    return head.victim->write ? Stage::NeedsWrite : Stage::FreeNow;
  }

  void pass(Head &head) {
    if (head.pool) {
      head.counted += head.victim->bytes;
      ++head.units;
      head.victim = poolUnit(head);
      return;
    }
    head.before = head.victim;
    head.victim = ledger_.sources_[head.source]->peek(query_, &*head.before);
  }

  // Peeks from the source's start: what a take freed can bring back units passed over.
  void again(Head &head) {
    if (head.pool) {
      head.state = ledger_.accounts_[head.pool->value].pool->state();
      head.counted = 0;
      head.units = 0;
      head.victim = poolUnit(head);
      return;
    }
    head.before.reset();
    head.victim = ledger_.sources_[head.source]->nextForTake(query_);
  }

  std::vector<Head> heads;

private:
  [[nodiscard]] std::optional<Victim> poolUnit(const Head &head) const {
    const uint64_t above = saturatingSubtract(head.state.currentBytes, head.state.floorBytes);
    if (!head.state.releaseUnitBytes || head.counted >= above)
      return std::nullopt;
    // The pool may list its units; without a list each is as large as the next one.
    const std::vector<uint64_t> &units = head.state.releaseUnits;
    const uint64_t bytes =
        std::min(head.units < units.size() ? units[head.units] : head.state.releaseUnitBytes, above - head.counted);
    return Victim{.key = head.units, .bytes = bytes};
  }

  const MemoryLedger &ledger_;
  const VictimQuery &query_;
};

uint64_t MemoryLedger::pooledBytes(const VictimQuery &query, const Lacking &lack, uint32_t states,
                                   bool keepLane) const {
  if (!lack.bytes || !bufferBytes_)
    return 0;
  return bufferBytes_(states, query.need.afterStart, keepLane);
}

uint64_t MemoryLedger::startPooledBytes(const VictimQuery &query) const {
  if (!query.need.afterStart || !bufferBytes_)
    return 0;
  return saturatingSubtract(bufferBytes_(0, false, false), bufferBytes_(0, true, false));
}

// The most take() could free, counted in its order without taking.
MemoryLedger::Run MemoryLedger::bound(const VictimQuery &query, const Lacking &lack) const {
  Run run;
  if (!query.rights.units)
    return run;
  Order order(*this, query);
  const uint64_t pooledBefore = pooledBytes(query, lack, 0);
  uint64_t unitBytes = 0;
  bool keepLane = true;
  for (;;) {
    Order::Head *best = nullptr;
    for (Order::Head &head : order.heads) {
      while (head.victim && !lack.meets(*head.victim))
        order.pass(head);
      if (head.victim && (!best || Order::stage(head) < Order::stage(*best)))
        best = &head;
    }
    if (!best)
      break;
    const Victim victim = *best->victim;
    if (victim.later && victim.kind == VictimKind::Memory)
      run.uncopied = true;
    // Skipped only here, after noting that the run reached it.
    if (victim.later && !query.rights.waitsForWrites) {
      order.pass(*best);
      continue;
    }
    unitBytes = saturatingAdd(unitBytes, victim.bytes);
    if (victim.form == lack.form)
      run.pages += victim.pages;
    run.buffers += victim.stateBuffers;
    keepLane = keepLane && victim.kind != VictimKind::LaneStart;
    run.bytes = saturatingSubtract(saturatingAdd(unitBytes, pooledBytes(query, lack, run.buffers, keepLane)),
                                   pooledBefore);
    if (lack.covered(run.bytes, run.pages, run.buffers)) {
      run.covered = true;
      break;
    }
    order.pass(*best);
  }
  return run;
}

// Ends, as every take frees some of a finite cache. State buffers count through the model's pool, so each counts once.
MemoryLedger::Run MemoryLedger::take(const VictimQuery &query, const Lacking &lack) {
  Order order(*this, query);
  Run run{.freed = {.outcome = FreeOutcome::Met}};
  // Landing bytes that earlier takes credited and no release has netted since.
  uint64_t credited = 0;
  const uint64_t pooledBefore = pooledBytes(query, lack, 0);
  const uint64_t before = saturatingAdd(pooledBefore, startPooledBytes(query));
  // A pending unit holds back the stages past NeedsWrite: waiting is better than losing what costs work later.
  Order::Stage ceiling = Order::Stage::LaneStart;
  while (!lack.none() && !lack.covered(run.bytes, run.pages, run.buffers)) {
    Order::Head *best = nullptr;
    for (Order::Head &head : order.heads) {
      while (head.victim && (!lack.meets(*head.victim) ||
                             (!query.rights.waitsForWrites && head.victim->later))) {
        if (head.victim->later && head.victim->kind == VictimKind::Memory)
          run.uncopied = true;
        order.pass(head);
      }
      if (head.victim && Order::stage(head) <= ceiling && (!best || Order::stage(head) < Order::stage(*best)))
        best = &head;
    }
    if (!best)
      break;
    const Victim unit = *best->victim;
    FreeResult taken;
    if (best->pool) {
      Account &account = accounts_[best->pool->value];
      taken.nowBytes = account.pool->release(unit.bytes);
      if (taken.nowBytes) {
        taken.outcome = FreeOutcome::Met;
        ++account.shrinks;
      }
    } else {
      VictimQuery lacking = query;
      lacking.lackingBytes = saturatingSubtract(lack.bytes, run.bytes);
      lacking.lackingPages = static_cast<uint32_t>(saturatingSubtract(lack.pages, run.pages));
      lacking.landingCredited = credited;
      const uint64_t refusals = refusals_;
      taken = sources_[best->source]->take(lacking, unit);
      if (unit.later && unit.kind == VictimKind::Memory)
        run.uncopied = true;
      // A release taken first must free what it counted, up to what the claim lacks.
      if (unit.kind == VictimKind::Release && !unit.later && run.took.empty()) {
        const uint64_t counted = unit.pages ? std::min<uint64_t>(unit.pages, lacking.lackingPages)
                                            : std::min(unit.bytes, lacking.lackingBytes);
        const uint64_t freed = unit.pages ? taken.pages : saturatingAdd(taken.nowBytes, taken.laterBytes);
        checks_.shortReleases += freed < counted && refusals_ == refusals;
      }
    }
    credited = saturatingAdd(saturatingSubtract(credited, taken.nettedCredited), taken.laterBytes);
    if (!taken.gave()) {
      if (taken.outcome == FreeOutcome::Pending && query.rights.waitsForWrites) {
        run.pending = true;
        ceiling = std::min(ceiling, std::max(Order::stage(*best), Order::Stage::NeedsWrite));
      }
      order.pass(*best);
      continue;
    }
    if (taken.outcome == FreeOutcome::Pending)
      run.freed.outcome = FreeOutcome::Pending;
    run.freed.nowBytes = saturatingAdd(run.freed.nowBytes, taken.nowBytes);
    run.freed.laterBytes = saturatingAdd(run.freed.laterBytes, taken.laterBytes);
    const uint64_t pooledNow = pooledBytes(query, lack, 0);
    run.pooled = saturatingSubtract(pooledNow, pooledBefore);
    const uint64_t after = saturatingAdd(pooledNow, startPooledBytes(query));
    run.bytes = saturatingSubtract(saturatingAdd(saturatingAdd(run.freed.nowBytes, run.freed.laterBytes), after), before);
    run.pages += taken.pages;
    run.buffers += taken.stateBuffers;
    run.costly = run.costly || Order::stage(*best) > Order::Stage::NeedsWrite;
    if (!run.took.empty() && run.took.back().source == best->source && run.took.back().pool == best->pool &&
        run.took.back().unit.key == unit.key)
      run.took.back().bytes = saturatingAdd(run.took.back().bytes, saturatingAdd(taken.nowBytes, taken.laterBytes));
    else
      run.took.push_back({best->source, best->pool, unit, saturatingAdd(taken.nowBytes, taken.laterBytes)});
    if (!lack.covered(run.bytes, run.pages, run.buffers))
      order.again(*best);
  }
  run.covered = lack.covered(run.bytes, run.pages, run.buffers);
  if (run.freed.laterBytes)
    run.freed.outcome = FreeOutcome::Pending;
  return run;
}

VictimQuery MemoryLedger::claimQuery(const ClaimSpec &spec, const Need &need, MemoryPressure pressure,
                                     const RestoredChains *kept) const {
  VictimQuery query{.rights = takeRights(spec, need, pressure, lanePriority_),
                    .need = need,
                    .kept = kept,
                    .requestId = spec.requestId,
                    .priority = spec.priority,
                    .contended = spec.contended};
  for (const VictimSource *source : sources_) {
    const std::array<uint32_t, kv::kPageForms> into = source->movesInto(query);
    for (size_t form = 0; form < into.size(); ++form)
      query.movedInto[form] += into[form];
  }
  return query;
}

uint64_t MemoryLedger::takeUnsized(const VictimQuery &query) {
  const uint64_t startPooled = startPooledBytes(query);
  uint64_t bytes = 0;
  for (VictimSource *source : sources_) {
    for (std::optional<Victim> unit = source->peek(query, nullptr);
         unit && !unit->sized; unit = source->peek(query, nullptr)) {
      const FreeResult taken = source->take(query, *unit);
      bytes = saturatingAdd(bytes, taken.nowBytes);
      if (!taken.nowBytes && !taken.laterBytes)
        break;
    }
  }
  return saturatingSubtract(bytes, saturatingSubtract(startPooled, startPooledBytes(query)));
}

// Waits if what lands meets the need; else takes units if the most they give meets the rest, or if lone.
FreeResult MemoryLedger::free(ClaimId claimId, const Need &need, uint64_t freeBytes, MemoryPressure pressure,
                              FreeMode mode) {
  const uint64_t id = claimId.value;
  ClaimState &claim = claims_.at(id);
  ClaimSpec spec = claim.spec;
  if (mode == FreeMode::ImmediateExchange)
    spec.timing = NeedTiming::Immediate;
  const VictimQuery query = claimQuery(spec, need, pressure, nullptr);
  // A retry in place has no use for bytes, so the model's idle buffers stay for the next reply capture.
  const uint64_t held = heldFor(spec, id);
  const bool inPlace = spec.lone && pressure == MemoryPressure::Warning && need.hostRefused && need.kv &&
                       freeBytes >= saturatingAdd(need.bytes, held);
  FreeResult result{.nowBytes = inPlace ? 0 : takeUnsized(query)};
  const uint64_t room = saturatingAdd(freeBytes, result.nowBytes);
  const uint64_t forClaim = saturatingSubtract(room, held);
  const uint64_t lackingBytes =
      need.hostRefused || !need.bytes ? 0 : saturatingSubtract(saturatingAdd(need.bytes, held), room);
  const uint32_t lackingPages = need.pages;
  const bool canWait = query.rights.waitsForLandings;

  // Waiting claims ahead of this one get their held pages from what lands first.
  Returning all, own;
  const size_t form = static_cast<size_t>(need.form);
  if (canWait && (lackingBytes || lackingPages)) {
    all = returning();
    if (returningFor_ && spec.requestId)
      own = returningFor_(std::span<const uint64_t>(&spec.requestId, 1));
  }
  const auto waits = [&](bool owedToo) {
    if (!canWait || (!lackingBytes && !lackingPages))
      return false;
    const uint64_t landing = saturatingAdd(all.landingBytes, owedToo ? all.owedBytes : own.owedBytes);
    const uint64_t landingPages =
        uint64_t{all.landingPages[form]} + (owedToo ? all.owedPages[form] : own.owedPages[form]);
    if (lackingBytes && (saturatingAdd(forClaim, landing) >= need.bytes ||
                         (!owedToo && saturatingAdd(room, all.landingBytes) >= need.bytes)))
      return true;
    return lackingPages && (saturatingSubtract(landingPages, need.heldPages) >= lackingPages ||
                            (!owedToo && all.landingPages[form] >= lackingPages));
  };
  // What lands counts before victims also in part: units cover only the rest.
  const uint64_t creditBytes = saturatingAdd(all.landingBytes, own.owedBytes);
  const uint64_t creditPages =
      saturatingSubtract(uint64_t{all.landingPages[form]} + own.owedPages[form], need.heldPages);

  std::optional<Run> run;
  // The room covers a refusal of bytes once the units that cost nothing went, so the fit is tried again.
  if (!need.hostRefused && !lackingBytes && (need.bytes || (!lackingPages && !need.lacksStateBuffers()))) {
    result.outcome = FreeOutcome::Met;
  } else if (waits(false)) {
    result.outcome = FreeOutcome::Pending;
  } else {
    const Lacking lack{.bytes = saturatingSubtract(lackingBytes, creditBytes),
                       .pages = static_cast<uint32_t>(saturatingSubtract(lackingPages, creditPages)),
                       .form = need.form,
                       .buffers = need.stateBuffers};
    const Run most = bound(query, lack);
    if (most.uncopied)
      uncopiedReachedSeconds_ = nowSeconds_;
    // Short would end a lone lane as if at its capacity, though claims ahead of it hold what it lacks.
    const bool heldAbove =
        canWait &&
        ((lackingBytes && held && saturatingAdd(saturatingAdd(most.bytes, creditBytes), held) >= lackingBytes) ||
         (lackingPages && need.heldPages &&
          uint64_t{most.pages} + all.landingPages[form] + own.owedPages[form] + need.heldPages >= lackingPages));
    // Units taken together can free more extents than their counts add up to, and no lane yields for a lone claim.
    const bool lone = spec.lone && canWait && lack.bytes && most.bytes;
    if (most.covered || lone) {
      const uint64_t refusals = refusals_;
      run = take(query, lack);
      checks_.coveredRuns += most.covered;
      checks_.overcountedRuns += most.covered && !run->covered && !run->pending && refusals_ == refusals;
      if (run->uncopied)
        uncopiedReachedSeconds_ = nowSeconds_;
      FreeResult taken = run->freed;
      // Buffers that did not meet the need in place leave the model's pool and count as bytes.
      const bool metInPlace = need.stateBuffers && run->buffers >= need.stateBuffers;
      if (run->pooled && !metInPlace)
        taken.nowBytes = saturatingAdd(taken.nowBytes, takeUnsized(query));
      const bool alone = (lackingBytes && run->bytes >= lackingBytes) ||
                         (lackingPages && run->pages >= lackingPages) ||
                         (need.stateBuffers && run->buffers >= need.stateBuffers);
      const bool landing = run->pending || taken.laterBytes || waits(true) ||
                           (lone && (!run->took.empty() || heldAbove));
      const FreeOutcome outcome = !run->covered ? (landing ? FreeOutcome::Pending : FreeOutcome::Short)
                                  : alone        ? taken.outcome
                                                 : FreeOutcome::Pending;
      result = {outcome, saturatingAdd(result.nowBytes, taken.nowBytes), taken.laterBytes, run->pages, run->buffers};
    } else {
      result.outcome = waits(true) || heldAbove ? FreeOutcome::Pending : FreeOutcome::Short;
    }
  }
  // Met leaves the wait as it was: another allocation of the same request may still wait.
  if (result.outcome == FreeOutcome::Pending) {
    if (!claim.waiting)
      claim.waitingSinceSeconds = nowSeconds_;
    claim.waiting = true;
    claim.need = need;
    claim.waitingForKvGrowth = spec.kvGrowth;
  } else if (result.outcome == FreeOutcome::Short) {
    claim.waiting = false;
  }
  // The outcome before the host exemption below, which is never free of cost.
  const bool metAtNoCost = result.outcome == FreeOutcome::Met && !(run && run->costly);
  // A unit regrown now would go to this request's next claim; one met at no cost does not restart the wait.
  if (spec.requestId && !metAtNoCost)
    quietSinceSeconds_ = nowSeconds_;
  // Logged as met past the host: such a prefill runs at its full rate and must not read as short.
  const bool exempted =
      mode == FreeMode::AllowHostExemption && need.hostRefused && result.outcome == FreeOutcome::Short;
  if (exempted) {
    if (inPlace)
      result.nowBytes = saturatingAdd(result.nowBytes, takeUnsized(query));
    claim.hostExempt = true;
    result.outcome = FreeOutcome::Met;
  }
  // A claim that flips as copies land, or takes a page at a time, would flood the log.
  const bool briefWait =
      result.outcome == FreeOutcome::Pending && nowSeconds_ - claim.waitingSinceSeconds < kQuietWaitSeconds;
  const bool logs = spec.requestId ? !metAtNoCost && !briefWait &&
                                         newDecision(claim, need, exempted ? kMetPastTheHost : decisionBit(result.outcome))
                                   : run && (result.outcome != FreeOutcome::Pending || result.nowBytes ||
                                             result.laterBytes);
  if (logs)
    log(spec, need, run ? &*run : nullptr, result, exempted);
  return result;
}

// Counts as free() does, taking nothing. Units sized only when taken count at what peek gives them.
uint64_t MemoryLedger::available(const ClaimSpec &spec, const Need &need, uint64_t freeBytes,
                                 MemoryPressure pressure, const RestoredChains *kept) const {
  const VictimQuery query = claimQuery(spec, need, pressure, kept);
  const uint64_t enough = need.bytes;
  const uint64_t held = heldFor(spec, std::nullopt);
  uint64_t landing = 0;
  if (query.rights.waitsForLandings) {
    landing = returning().landingBytes;
    if (returningFor_ && spec.requestId)
      landing = saturatingAdd(landing, returningFor_(std::span<const uint64_t>(&spec.requestId, 1)).owedBytes);
  }
  const uint64_t room = saturatingAdd(freeBytes, landing);
  if (saturatingSubtract(room, held) >= enough)
    return enough;
  const Lacking lack{.bytes = saturatingSubtract(saturatingAdd(enough, held), room)};
  const uint64_t taken = bound(query, lack).bytes;
  return std::min(enough, saturatingSubtract(saturatingAdd(room, taken), held));
}

void MemoryLedger::writeAhead(const ClaimSpec &spec, const Need &need, uint64_t lackingBytes,
                              MemoryPressure pressure) {
  VictimQuery query = claimQuery(spec, need, pressure, nullptr);
  query.lackingBytes = lackingBytes;
  for (VictimSource *source : sources_)
    source->writeAhead(query);
}

// Growth takes the room claims and lanes leave, and cache that frees now; a paced host one unit a quiet period.
bool MemoryLedger::grow(uint64_t freeBytes, const GrowthHost &host) {
  // A cap can fall below what its pool holds; the excess goes back at every pass, whatever claims wait.
  for (Account &account : accounts_) {
    const model::PoolState state = account.pool ? account.pool->state() : model::PoolState{};
    if (state.currentBytes <= state.capBytes)
      continue;
    if (const uint64_t released = account.pool->release(state.currentBytes - state.capBytes)) {
      ++account.shrinks;
      if (log_) {
        std::ostringstream line;
        line << std::fixed << std::setprecision(1) << "Memory: " << account.name << " gave back "
             << double(released) / kMiB << " MiB above its cap";
        log_(line.str());
      }
    }
  }
  if (holdsGrowth()) {
    quietSinceSeconds_ = nowSeconds_;
    growthLackBytes_ = 0;
    return false;
  }
  if (host.paced && nowSeconds_ - quietSinceSeconds_ < kRegrowQuietSeconds)
    return false;
  growthLackBytes_ = 0;
  const ClaimSpec spec{.cls = ClaimClass::Growth, .timing = NeedTiming::Immediate};
  uint64_t grownBytes = 0;
  bool grew = false;
  for (size_t index = 1; index < accounts_.size(); ++index) {
    Account &account = accounts_[index];
    if (!account.pool)
      continue;
    // The cache is not walked for a unit the host refuses even when the cache funds all of it.
    for (uint64_t unit = account.pool->state().growUnitBytes; unit && host.admits(unit, unit);
         unit = account.pool->state().growUnitBytes) {
      // A lent unit takes free room alone and leaves as much again, for what takes no unit (a finished lane's reply).
      const bool lent = account.pool->state().lent;
      const uint64_t needed = lent ? 2 * unit : unit;
      const uint64_t room = saturatingSubtract(freeBytes, grownBytes);
      const uint64_t lacking = saturatingSubtract(saturatingAdd(needed, heldFor(spec, std::nullopt)), room);
      if (lent && (lacking || !host.growsLent))
        break;
      uint64_t funded = 0;
      bool grown = true;
      if (lacking) {
        const VictimQuery query{.rights = takeRights(spec, {.bytes = unit}, MemoryPressure::Normal, lanePriority_),
                                .need = {.bytes = unit}};
        const Run run = bound(query, {.bytes = lacking});
        if (run.uncopied)
          uncopiedReachedSeconds_ = nowSeconds_;
        grown = run.covered;
        funded = run.bytes;
      }
      grown = grown && host.admits(needed, funded);
      // The cache was not walked, so this is no try.
      if (!grown && !lacking)
        break;
      if (grown) {
        const ClaimId claim = open(spec);
        if (lacking) {
          const FreeResult taken = free(claim, {.bytes = unit}, room, MemoryPressure::Normal);
          freeBytes = saturatingAdd(freeBytes, taken.nowBytes);
          grown = taken.outcome == FreeOutcome::Met;
        }
        grown = grown && host.grow(claim, *account.pool);
        close(claim);
      }
      if (grown) {
        grownBytes = saturatingAdd(grownBytes, unit);
        ++account.grows;
        grew = true;
        if (log_) {
          std::ostringstream line;
          line << std::fixed << std::setprecision(1) << "Memory: " << account.name << " grew "
               << double(unit) / kMiB << " MiB";
          log_(line.str());
        }
      } else if (lacking && funded < lacking) {
        // Only what the cache could not give: copies written ahead cannot change a refusal of the host's.
        growthLackBytes_ = lacking;
      }
      if (host.paced) {
        quietSinceSeconds_ = nowSeconds_;
        return grew;
      }
      if (!grown)
        break;
    }
  }
  return grew;
}

void MemoryLedger::fill(MemoryGovernorSnapshot &snapshot, uint64_t chargedBytes) const {
  snapshot.accounts.clear();
  uint64_t others = 0;
  std::vector<MemoryAccountSnapshot> accounts;
  for (size_t index = 1; index < accounts_.size(); ++index) {
    const Account &account = accounts_[index];
    MemoryAccountSnapshot row{.name = account.name, .grows = account.grows, .shrinks = account.shrinks};
    if (account.pool) {
      const model::PoolState state = account.pool->state();
      row.floorBytes = state.floorBytes;
      row.currentBytes = state.currentBytes;
      row.capBytes = state.capBytes;
      row.unitBytes = state.releaseUnitBytes ? state.releaseUnitBytes : state.growUnitBytes;
    } else {
      row.currentBytes = account.current();
      row.capBytes = row.currentBytes;
    }
    others = saturatingAdd(others, row.currentBytes);
    accounts.push_back(std::move(row));
  }
  const uint64_t fixed = saturatingSubtract(chargedBytes, others);
  snapshot.accounts.push_back({.name = accounts_.front().name, .currentBytes = fixed, .capBytes = fixed});
  for (MemoryAccountSnapshot &row : accounts)
    snapshot.accounts.push_back(std::move(row));

  const Returning back = returning();
  snapshot.owed = {.transfers = back.transfers,
                   .bytes = saturatingAdd(back.landingBytes, back.owedBytes),
                   .oldestMilliseconds = back.oldestMilliseconds};
  snapshot.claims = {};
  std::optional<double> oldest;
  // A request also waits when a refused start holds no room; it counts the bytes its last refusal lacked.
  for (const auto &[id, state] : claims_) {
    if (!state.waiting && !state.memoryWaitSinceSeconds)
      continue;
    ++snapshot.claims.waiting;
    snapshot.claims.bytes =
        saturatingAdd(snapshot.claims.bytes, state.waiting ? state.need.bytes : state.refusal.bytes);
    const double since = std::min(state.waiting ? state.waitingSinceSeconds : nowSeconds_,
                                  state.memoryWaitSinceSeconds.value_or(nowSeconds_));
    oldest = std::min(oldest.value_or(since), since);
  }
  if (oldest)
    snapshot.claims.oldestMilliseconds = std::max(0.0, nowSeconds_ - *oldest) * 1000.0;
  snapshot.owed.toClaimsBytes = std::min(snapshot.owed.bytes, snapshot.claims.bytes);
  snapshot.countChecks = checks_;
}

void MemoryLedger::log(const ClaimSpec &spec, const Need &need, const Run *run, const FreeResult &result,
                       bool exempted) const {
  if (!log_)
    return;
  std::ostringstream line;
  // Exempted decisions already log "met past the host".
  describe(line, spec, &need, !exempted);
  line << ": " << outcomeName(result.outcome);
  if (exempted)
    line << " past the host";
  if (run) {
    line << ", took";
    for (const Run::Took &took : run->took) {
      line << ' ';
      if (took.pool)
        line << accounts_[took.pool->value].name << " unit";
      else
        line << sources_[took.source]->name()
             << (took.unit.kind == VictimKind::Conversion    ? " conversion"
                 : took.unit.kind == VictimKind::Release     ? " release"
                 : took.unit.kind == VictimKind::PassCommand ? " pass command"
                 : took.unit.kind == VictimKind::LaneStart   ? " lane start"
                 : took.unit.cls == ReclaimClass::InUse      ? " in use"
                                                             : "");
      line << ' ' << double(took.bytes) / kMiB;
    }
  }
  line << " (" << double(result.nowBytes) / kMiB << " MiB now, "
       << double(result.laterBytes) / kMiB << " later)";
  log_(line.str());
}

void MemoryLedger::note(const ClaimSpec &spec, const Need *need, std::string_view what) const {
  if (!log_)
    return;
  std::ostringstream line;
  describe(line, spec, need, true);
  line << ": " << what;
  log_(line.str());
}

} // namespace splash::engine
