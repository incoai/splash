#include "engine/Engine.hpp"
#include "Checked.hpp"
#include "engine/EngineAllocate.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace splash::engine {
namespace {

uint32_t kvBlocksFor(uint64_t tokens) noexcept {
  return static_cast<uint32_t>(kv::pagesOf(tokens));
}

} // namespace

bool Engine::holdsBack(std::optional<uint64_t> refused) const {
  if (!refused)
    return false;
  const auto found = requests_.find(*refused);
  return found != requests_.end() && !found->second.finalized && found->second.refusedResources;
}

ResourceWaitSnapshot Engine::resourceWaitSnapshot(double now) const {
  ResourceWaitSnapshot result;
  result.draining = drainingForRecovery();
  for (const auto &[id, active] : requests_) {
    if (active.finalized)
      continue;
    // Admitted, it waits for disk reads, not for memory.
    if (active.restore) {
      ++result.restoring;
      continue;
    }
    if (!active.resourceWait.diskQuota)
      result.stalledWaitMilliseconds =
          std::max(result.stalledWaitMilliseconds,
                   now + config_.resourceWaitTimeoutMilliseconds - resourceDeadline(active));
    const bool waiting = scheduler_.phase(id) == Phase::WaitingResources;
    // Held back by the latest admission pass, while the request it waits behind is still refused.
    if (holdsBack(active.heldBehind))
      ++result.heldBehindRefusal;
    if (!waiting)
      continue;
    if (active.resourceWait.reason == StateFailure::ConcurrencyLimit)
      ++result.concurrency;
    else if (active.resourceWait.diskQuota)
      ++result.diskQuota;
    else
      ++result.memory;
    if (scheduler_.suspended(id))
      ++result.suspended;
    if (active.resourceWait.startedMilliseconds)
      result.oldestWaitMilliseconds = std::max(
          result.oldestWaitMilliseconds, now - *active.resourceWait.startedMilliseconds);
  }
  return result;
}

uint64_t Engine::projectedTokens(const Request &active, uint32_t outputLimit) noexcept {
  const uint64_t generated = active.exactTokens.size() - active.promptTokens;
  const uint64_t remaining = outputLimit - std::min<uint64_t>(generated, outputLimit);
  return active.exactTokens.size() + std::min<uint64_t>(remaining, kProjectedOutputTokens);
}

KvMode Engine::placement(const Request &active) const {
  const EngineSpillConfig &spill = config_.spill;
  if (!spill.capable)
    return KvMode::Resident;
  if (spill.always)
    return KvMode::Spill;
  const uint64_t tokens = projectedTokens(active, active.request.maxNewTokens);
  if (tokens <= spill.denseTokens)
    return KvMode::Resident;
  // Spill's peak: its floor and its history's staging in prefill or its hot block cache floor in decode.
  const SpillGeometry &geometry = spill.geometry;
  const uint64_t id = active.request.id;
  const uint32_t pages = kvBlocksFor(tokens);
  const uint64_t resident = geometry.residentBytes(tokens);
  const uint64_t peak = geometry.spillFloorBytes(tokens) +
                        std::max(model_.stagingShortfall(id, pages), model_.hotFloorShortfall(std::span(&id, 1)));
  if (resident <= peak)
    return KvMode::Resident;
  // A start whose images do not fit in memory spills.
  if (imagesRefusal(active, probedTokens(active)))
    return KvMode::Spill;
  // Otherwise it stays Resident if memory holds its KV beside what the lanes still grow into.
  return residentRoom(active, claimFor(active, ClaimClass::Start), tokens).holds() ? KvMode::Resident
                                                                                   : KvMode::Spill;
}

Engine::ResidentRoom Engine::residentRoom(const Request &active, const ClaimSpec &spec, uint64_t tokens) const {
  // The restored chain stays; growth takes free Full pages, then whole extents. Captures are optional, so not counted.
  RestoredChains own;
  const auto chain = active.admissionProbe ? active.admissionProbe->restoredChain() : std::span<const uint64_t>{};
  own.add(chain);
  const uint32_t held = cache_.residentChainPages(chain);
  const LaneDemand lanes = laneDemand();
  const uint32_t pages = kvBlocksFor(tokens + model::ExecutionLimits::speculativeScratchTokens);
  const uint32_t blocks = pages - std::min(pages, held) + lanes.fullPages;
  Need need = cache_.growthNeed(blocks);
  const uint64_t beside = model_.startStateBytes() + lanes.bytes;
  need.bytes += beside;
  need.afterStart = true;
  const uint64_t available = governor().available(spec, need, &own);
  // The pages left in a last extent stay free only beside another lane, for both lanes' next commands.
  if (available < need.bytes && spec.cls == ClaimClass::InService) {
    const uint64_t bought = (need.bytes - beside) / cache_.bytesPerBlock();
    need.keptPages[static_cast<size_t>(kv::PageForm::Full)] = static_cast<uint32_t>(saturatingSubtract(blocks, bought));
    if (governor().available(spec, need, &own) >= need.bytes)
      return {.needed = need.bytes, .available = need.bytes, .heldTokens = uint64_t{pages} * KvCache::pageTokens};
  }
  // A shorter output can rely on the pages the first count kept.
  const uint64_t allocated = cache_.growthPages(saturatingSubtract(available, beside));
  const uint64_t kept = held + saturatingSubtract(allocated, lanes.fullPages);
  return {.needed = need.bytes, .available = available, .heldTokens = available < beside ? 0 : kept * KvCache::pageTokens};
}

uint64_t Engine::laneDemandBytes() const {
  const LaneDemand lanes = laneDemand();
  return uint64_t{lanes.fullPages} * cache_.bytesPerBlock() + lanes.bytes;
}

StartExchange Engine::startExchange(const Request &start) {
  // A queued start may have arrived or been suspended since the last host pass.
  if (std::exchange(refreshBeforeExchange_, false))
    refreshWantedChains();
  const LaneDemand lanes = laneDemand(true);
  const uint64_t tokens = projectedTokens(start) + model::ExecutionLimits::speculativeScratchTokens;
  const uint32_t blocks = kvBlocksFor(tokens);
  const auto &probe = start.admissionProbe;
  const uint32_t held = probe ? cache_.residentChainPages(probe->restoredChain()) : 0;
  // Count all lanes together, so that a partial extent can serve more than one.
  const uint64_t peerKv = cache_.growthNeed(lanes.fullPages).bytes;
  Need projected = cache_.growthNeed(lanes.fullPages + (blocks - std::min(blocks, held)));
  const uint32_t restored = probedTokens(start);
  const bool capture = promptReplayBoundary(start) > restored;
  const uint64_t replay = capture
                              ? model_.idleBufferBytes(1, true, false) - model_.idleBufferBytes(0, true, false)
                              : 0;
  // Without a writable tier a cold lane recycles window units as it advances, so it prepays only their floor.
  const bool fullyPooled = projected.bytes == peerKv && !replay;
  uint64_t startKv = projected.bytes;
  if (const auto &window = cache_.windowPolicy(); window && !restored && !cache_.kvTierWritable()) {
    const uint32_t floor = kvWindowFloorBlocks(window->windowPages, kvBlocksFor(model_.commandLimits().commandRows));
    if (blocks > floor)
      startKv = cache_.growthNeed(lanes.fullPages + blocks, lanes.fullPages + floor).bytes;
  }
  const uint64_t prepay = startKv - peerKv + replay;
  projected.bytes = saturatingAdd(projected.bytes, saturatingAdd(lanes.bytes, replay));
  projected.afterStart = true;
  // A peer's projected extent does not yet exist. Only pages already here count toward in-place reuse.
  const uint64_t available = (held + cache_.growthPages(0)) * KvCache::pageTokens;
  const uint64_t first = start.exactTokens.size() + model::ExecutionLimits::targetVerifyRows;
  using Reuse = StartExchange::Reuse;
  const Reuse pooled = fullyPooled && tokens <= available            ? Reuse::FullProjection
                       : restored && !capture && first <= available ? Reuse::RestoredPrompt
                                                                     : Reuse::None;
  return {.projected = projected, .prepayBytes = prepay, .pooled = pooled};
}

bool Engine::pooledStartFitsElseWritesAhead(const Request *start, const ClaimSpec &spec, ClaimId claim) {
  if (!start || governor().admits(spec.cls) || model_.startStateBytes() ||
      model_.idleBufferBytes(0, false, false) == model_.idleBufferBytes(0, true, false))
    return true;
  return governor().exchangeFitsElseWritesAhead(spec, startExchange(*start), 0, claim);
}

Engine::LaneDemand Engine::laneDemand(bool withScratch) const {
  const SpillGeometry &geometry = config_.spill.geometry;
  LaneDemand demand;
  // Lanes that hold Index pages read spilled KV. Their hot block cache floors are priced together, in whole extents.
  std::vector<uint64_t> readers;
  for (const auto &[id, peer] : requests_) {
    if (!peer.lane || peer.pendingEnd)
      continue;
    const bool prefill = scheduler_.phase(id) == Phase::Prefill;
    if (cache_.holdsIndexPages(id)) {
      readers.push_back(id);
      if (prefill)
        demand.bytes += model_.stagingShortfall(id, nextCommandPages(peer));
    }
    const uint64_t projection =
        projectedTokens(peer) + (withScratch ? model::ExecutionLimits::speculativeScratchTokens : 0);
    const uint64_t held = kvCapacity(id);
    const uint32_t heldBlocks = kvBlocksFor(held);
    if (peer.kvMode == KvMode::Spill) {
      // Prefill writes Full pages until their copies land; decode replaces one tail page at a time, within the floor.
      const uint64_t command =
          prefill ? std::max(nextCommandPages(peer), heldBlocks) - heldBlocks : 0;
      const uint64_t floor = geometry.spillFloorBytes(held + command * KvCache::pageTokens);
      const uint64_t projected = geometry.spillFloorBytes(projection);
      demand.fullPages += static_cast<uint32_t>(command);
      demand.bytes += projected > floor ? projected - floor : 0;
    } else if (const uint32_t blocks = kvBlocksFor(projection); blocks > heldBlocks) {
      demand.fullPages += blocks - heldBlocks;
    }
  }
  demand.bytes += model_.hotFloorShortfall(readers);
  return demand;
}

std::optional<RequestPriority> Engine::highestLanePriority() const {
  std::optional<RequestPriority> highest;
  for (const auto &[_, active] : requests_)
    if (active.lane && !active.finalized && (!highest || active.request.priority < *highest))
      highest = active.request.priority;
  return highest;
}

MemoryGovernor &Engine::governor() const { return *config_.governor; }

std::array<uint32_t, kv::kPageForms> Engine::heldPages(const Request &active) const {
  return active.claim.id ? governor().heldPages(active.claim.id) : std::array<uint32_t, kv::kPageForms>{};
}

void Engine::syncClaims(double now) {
  MemoryLedger &ledger = governor().ledger();
  const std::optional<RequestPriority> tier = suspendedTier();
  const bool draining = drainingForRecovery();
  for (auto &[_, active] : requests_) {
    if (!active.claim.id)
      continue;
    ResourceWait &wait = active.resourceWait;
    const bool retried = active.lane ? !belowRunnable(active) && !wait.passedOver
                                     : admissionTries(active, tier, draining) && !holdsBack(active.heldBehind);
    const bool limitPassed = now >= resourceDeadline(active);
    wait.holdEnded = limitPassed || (wait.pendingSinceMilliseconds &&
                                     now >= *wait.pendingSinceMilliseconds + config_.resourceWaitTimeoutMilliseconds);
    const bool waiting = !active.finalized && wait.pending && !wait.diskQuota && wait.pendingSinceMilliseconds &&
                         retried && !wait.holdEnded;
    if (ledger.claim(active.claim.id).waiting != waiting)
      ledger.setWaiting(active.claim.id, waiting);
    const bool hostRefused = !active.finalized && !wait.pending &&
                             wait.allocationFailure == metal::AllocationFailure::HostPressure && retried &&
                             !limitPassed;
    ledger.setHostRefusedWaiting(active.claim.id, hostRefused);
    // Whether or not it retries now or holds room.
    ledger.setWaitsForMemory(active.claim.id, !active.finalized && wait.startedMilliseconds && !wait.passedOver &&
                                                  wait.reason != StateFailure::ConcurrencyLimit && !wait.diskQuota);
    // A lane that sent tokens waits in its next decode gap.
    active.gapSince.claimWaited =
        active.gapSince.claimWaited || ((waiting || hostRefused) && active.lastTokenMilliseconds);
  }
}

void Engine::passOver(const BatchPlan &plan, std::span<const uint64_t> excluded) {
  // A ready lane that the plan leaves out waits for its command, not for memory, so its claim may hold no room.
  const Phase kind = plan.kind == WorkKind::Prefill ? Phase::Prefill : Phase::Decode;
  for (auto &[id, active] : requests_) {
    ResourceWait &wait = active.resourceWait;
    if (!active.lane || !wait.pending || scheduler_.phase(id) != kind ||
        std::ranges::find(excluded, id) != excluded.end())
      continue;
    wait.passedOver = !itemOf(plan.items, id);
    if (wait.passedOver)
      governor().ledger().setWaiting(active.claim.id, false);
  }
}

uint64_t Engine::copyDemandBytes() const {
  const MemoryGovernor &memory = governor();
  if (!memory.copyDemand())
    return 0;
  uint64_t pages = 0;
  for (const auto &[id, active] : requests_) {
    if (!active.lane || active.pendingEnd)
      continue;
    if (const Phase phase = scheduler_.phase(id); phase != Phase::Prefill && phase != Phase::Decode)
      continue;
    const uint64_t needed = nextCommandPages(active);
    const uint64_t held = kvCapacity(id) / KvCache::pageTokens;
    pages += needed > held ? needed - held : 0;
  }
  // Copy a command ahead, or while idle one growth unit, so that a burst does not strand the store at its floor.
  const MemoryLedger &ledger = memory.ledger();
  return std::max(2 * pages * cache_.bytesPerBlock(),
                  std::min(ledger.growthLackBytes(), ledger.largestGrowthUnit()));
}

uint32_t Engine::nextCommandPages(const Request &active) const {
  const uint64_t id = active.request.id;
  const uint64_t end =
      scheduler_.phase(id) == Phase::Prefill
          ? std::min<uint64_t>(scheduler_.promptProcessed(id) + model_.commandLimits().commandRows, active.promptTokens)
          : active.exactTokens.size() + model::ExecutionLimits::targetVerifyRows;
  return kvBlocksFor(end);
}

uint64_t Engine::readsShortfall(std::span<const uint64_t> lanes) const {
  uint64_t bytes = 0;
  std::vector<uint64_t> decoding;
  for (const uint64_t id : lanes) {
    if (cache_.holdsIndexPages(id))
      continue;
    if (scheduler_.phase(id) == Phase::Prefill)
      bytes += model_.stagingShortfall(id, nextCommandPages(requests_.at(id)));
    else
      decoding.push_back(id);
  }
  return bytes + model_.hotFloorShortfall(decoding);
}

uint64_t Engine::chainEnd(const CacheLookup &lookup) noexcept {
  return lookup.state ? lookup.state->kvBlock() : 0;
}

uint64_t Engine::chainEnd(const Request &active) const {
  const uint64_t id = active.request.id;
  const uint32_t held = scheduler_.phase(id) == Phase::Prefill ? scheduler_.promptProcessed(id)
                                                                : active.publishedTokens;
  const uint32_t boundary = held - held % KvCache::pageTokens;
  return boundary ? cache_.blockAt(id, boundary) : 0;
}

uint32_t Engine::spillPages(const Request &active, uint32_t copied) const {
  return static_cast<uint32_t>(saturatingSubtract(projectedTokens(active) / KvCache::pageTokens, copied));
}

Engine::InMemory Engine::inMemory(const Request &active, const ClaimSpec &spec) const {
  const uint64_t tokens = projectedTokens(active);
  if (tokens > config_.spill.geometry.residentTokens)
    return {};
  ResidentRoom room = residentRoom(active, spec, tokens);
  if (room.holds())
    return {.admission = SpillAdmission::Resident};
  if (spec.cls == ClaimClass::Start)
    return {.admission = SpillAdmission::Waiting};
  // The KV must hold a token past the prompt and the rows past it that the decode step verifies.
  constexpr uint64_t rows = model::ExecutionLimits::speculativeScratchTokens;
  const uint64_t minimum = active.exactTokens.size() + rows + 1;
  if (room.heldTokens < minimum)
    room = residentRoom(active, spec, active.exactTokens.size() + 1);
  if (room.heldTokens < minimum)
    return {.room = room};
  return {.admission = SpillAdmission::Resident, .tokens = room.heldTokens - rows};
}

Engine::SpillAdmission Engine::admitSpill(Request &active, bool resuming, uint64_t chainEnd, const ClaimSpec &spec,
                                          double now) {
  const SpillGeometry &geometry = config_.spill.geometry;
  // A resume always spills on: its writes are in use, and pages that a closed tier refuses stay Full.
  const SpillGate gate = resuming ? SpillGate::Open : cache_.spillGate();
  // Copies on the restored chain that no request holds count in the quota once it holds them.
  const Cache::ChainCopies copies = cache_.chainCopies(chainEnd);
  const uint64_t room = cache_.spillRoom() / geometry.slotBytes;
  if (gate == SpillGate::Open && room >= uint64_t{spillPages(active, copies.copied)} + copies.unheld)
    return SpillAdmission::Commit;
  // A start that the SSD cache does not take whole goes on in memory, within its bound, or waits for the lanes there.
  InMemory memory;
  if (gate != SpillGate::Open || (!resuming && !config_.spill.always && !imagesRefusal(active, probedTokens(active))))
    memory = inMemory(active, spec);
  if (memory.admission) {
    if (*memory.admission == SpillAdmission::Waiting) {
      waitForResources(active, now, {.projection = true});
    } else {
      active.kvMode = KvMode::Resident;
      if (memory.tokens)
        active.outputLimit =
            static_cast<uint32_t>(std::min<uint64_t>(active.outputLimit, *memory.tokens - active.promptTokens));
    }
    return *memory.admission;
  }
  // What memory does not hold of a refused start, where memory was asked.
  const std::string shortfall = memory.room ? "; " + memoryShortfall(active, memory.room) : std::string();
  if (gate != SpillGate::Open) {
    const std::string reason = "requests past " + std::to_string(geometry.residentTokens) +
                               " tokens keep their KV on the SSD cache, ";
    if (gate == SpillGate::WriteBudget) {
      ++counters_.spill.refusedWriteBudget;
      // The budget refills over hours; a retry may succeed sooner, as Spill requests end.
      const double admitted = cache_.spillWritesAdmittedAt().value_or(now);
      settle(active, {LaneOutcome::KvWriteBudget,
                      reason + "whose daily write budget (--max-cache-disk-writes) is spent" + shortfall,
                      static_cast<uint32_t>(std::lround(std::max(0.0, admitted - now) / 1000.0))});
    } else {
      ++counters_.spill.refusedClosed;
      settle(active, {.outcome = LaneOutcome::CapacityExhausted,
                      .message = reason + "which takes no writes" + shortfall,
                      .capacity = {CapacityLimit::ClosedDisk,
                                   memory.room ? promptTokensHeld(memory.room->heldTokens) : 0}});
    }
    return SpillAdmission::Settled;
  }
  // The quota bounds its output if it holds a token past the request's, a resume's anchor included.
  const uint64_t held = active.exactTokens.size() + (active.suspendedWithAnchor ? 1 : 0);
  const uint64_t counted = copies.copied - copies.unheld;
  const uint64_t needed = held / KvCache::pageTokens + 1 - counted;
  if (room >= needed) {
    active.outputLimit = static_cast<uint32_t>(std::min<uint64_t>(
        active.outputLimit, (counted + room) * KvCache::pageTokens - active.promptTokens));
    return SpillAdmission::Commit;
  }
  // It waits if the quota could hold it alone. Otherwise a resume with output ends at its length; the rest is refused.
  const uint64_t activeLimitBytes = cache_.spillLimit();
  if (activeLimitBytes / geometry.slotBytes >= needed) {
    waitForResources(active, now, {.diskQuota = true});
    return SpillAdmission::Waiting;
  }
  if (resuming && generatedTokens(active)) {
    endAtLength(active);
  } else {
    ++counters_.spill.refusedQuota;
    // Alone, the quota holds a request of fewer tokens than these pages hold: a token past them takes a page.
    const uint64_t quotaTokens = (activeLimitBytes / geometry.slotBytes + counted) * KvCache::pageTokens;
    // Then the volume is short: free space helps, a larger --max-cache-disk does not.
    const bool volumeShort = cache_.spillQuota() / geometry.slotBytes >= needed;
    settle(active, {.outcome = LaneOutcome::KvDiskQuota,
                    .message = "this request's KV needs needed_bytes=" + std::to_string(needed * geometry.slotBytes) +
                               " of the SSD cache, which may hold active_limit_bytes=" +
                               std::to_string(activeLimitBytes) + " of active KV now, " +
                               (volumeShort ? "as its volume has too little free space" : "its quota (--max-cache-disk)") +
                               shortfall,
                    .capacity = {volumeShort ? CapacityLimit::DiskSpace : CapacityLimit::DiskQuota,
                                 static_cast<uint32_t>(std::min<uint64_t>(quotaTokens ? quotaTokens - 1 : 0,
                                                                          std::numeric_limits<uint32_t>::max()))}});
  }
  return SpillAdmission::Settled;
}

void Engine::waitForResources(Request &active, double now, const Denial &denial) {
  active.refusedResources = true;
  if (!denial.diskQuota)
    noteMemoryWait(active);
  scheduler_.waitForResources(active.request.id);
  deferResourceRetry(active, now, denial);
  const std::optional<RequestPriority> highest = highestLanePriority();
  if (!scheduler_.suspended(active.request.id) && !denial.pending && !denial.diskQuota &&
      (!denial.projection || (highest && *highest > active.request.priority)))
    static_cast<void>(preemptBelow(active.request.priority, now));
}

bool Engine::competesForQuota(const Request &active) const {
  if (active.lane)
    return cache_.holdsActiveKvQuota(active.request.id);
  return (active.placement && *active.placement == KvMode::Spill) ||
         (active.admissionProbe && cache_.restoreTakesQuota(active.admissionProbe->restoredChain()));
}

bool Engine::convertToSpill(Request &active) {
  if (!config_.spill.capable || active.kvMode != KvMode::Resident || passCommand_.holds(active.request.id))
    return false;
  if (!cache_.convertToSpill(active.request.id, spillPages(active, cache_.chainCopies(chainEnd(active)).copied)))
    return false;
  active.kvMode = KvMode::Spill;
  active.converted = true;
  ++counters_.spill.converted;
  return true;
}

bool Engine::spillingPrompt() const {
  return std::any_of(requests_.begin(), requests_.end(), [&](const auto &entry) {
    const auto &[id, active] = entry;
    return active.lane && active.kvMode == KvMode::Spill && scheduler_.phase(id) == Phase::Prefill;
  });
}

SpilledExtents Engine::landedExtents() const {
  // A converted lane and critical pressure need the Full extents that the moves empty to be released.
  const bool converting = std::ranges::any_of(
      requests_, [](const auto &entry) { return entry.second.lane && entry.second.converted; });
  const bool critical = !governor().admits(ClaimClass::Floor);
  return !converting && !critical && (spillingPrompt() || !governor().admits(ClaimClass::Start))
             ? SpilledExtents::KeepRunway
             : SpilledExtents::Released;
}

void Engine::spillLanded(bool controlPass) {
  if (!config_.spill.capable)
    return;
  // They take the rank of the highest Spill lane, whose waiting claim holds the room they move into, or no cost at all.
  const Request *needed = nullptr;
  for (const auto &[_, active] : requests_)
    if (active.lane && active.kvMode == KvMode::Spill && (!needed || rankOf(active) > rankOf(*needed)))
      needed = &active;
  if (!needed && !controlPass)
    return;
  const SpilledExtents extents = landedExtents();
  static_cast<void>(allocate([&] { return cache_.spillWritten(extents); },
                             {.cls = needed ? ClaimClass::InService : ClaimClass::Optional,
                              .rank = needed ? rankOf(*needed) : ClaimRank{},
                              .timing = NeedTiming::Immediate,
                              .priority = needed ? needed->request.priority : RequestPriority::Foreground},
                             Refusal::Settled));
}

void Engine::endAtLength(Request &active) {
  ++counters_.spill.lengthEnds;
  counters_.spill.convertedLengthEnds += active.converted;
  finish(active, EngineFinishReason::Length, {});
}

bool Engine::resourceRetryReady(const Request &active,
                                double now) const noexcept {
  return active.resourceWait.epoch != resourceEpoch_ || now >= active.resourceWait.retryMilliseconds;
}

void Engine::deferResourceRetry(Request &active, double now,
                                const Denial &denial, StateFailure reason) noexcept {
  auto &wait = active.resourceWait;
  if (!wait.startedMilliseconds)
    wait.startedMilliseconds = now;
  // The end of a lane admitted before this point may return what it waits for.
  if (reason != StateFailure::ConcurrencyLimit && (!active.lane || !wait.admittedBefore))
    wait.admittedBefore = admissions_;
  noteRefusal(active, now, denial);
  wait.reason = reason;
  if (reason == StateFailure::ConcurrencyLimit)
    wait.limitedFrom.reset();
  else if (!wait.limitedFrom)
    wait.limitedFrom = now;
  wait.retryMilliseconds = now + kResourceRetryBackoffMilliseconds;
}

void Engine::noteRefusal(Request &active, double now, const Denial &denial) noexcept {
  auto &wait = active.resourceWait;
  if (wait.pending && wait.epoch != resourceEpoch_ && wait.limitedFrom)
    wait.limitedFrom = now;
  if (denial.pending && !wait.startedMilliseconds)
    wait.startedMilliseconds = now;
  if (denial.pending && !wait.pendingSinceMilliseconds)
    wait.pendingSinceMilliseconds = now;
  wait.allocationFailure = denial.allocationFailure;
  wait.pending = denial.pending;
  wait.diskQuota = denial.diskQuota;
  wait.epoch = resourceEpoch_;
}

void Engine::deferWait(Request &active) {
  ResourceWait kept;
  // Keep when the wait began, what refused it, and when its claim first waited, which bounds what that claim holds.
  if (active.refusedResources) {
    kept.startedMilliseconds = active.resourceWait.startedMilliseconds;
    kept.diskQuota = active.resourceWait.diskQuota;
    kept.pendingSinceMilliseconds = active.resourceWait.pendingSinceMilliseconds;
    kept.holdEnded = active.resourceWait.holdEnded;
  }
  active.resourceWait = kept;
  // Its claim holds no room from here on, so that the starts tried after it in this pass may take that room.
  if (active.claim.id)
    governor().ledger().setWaiting(active.claim.id, false);
}

double Engine::resourceDeadline(const Request &active) const noexcept {
  const ResourceWait &wait = active.resourceWait;
  if (!wait.limitedFrom || (wait.pending && wait.epoch != resourceEpoch_))
    return std::numeric_limits<double>::infinity();
  return *wait.limitedFrom + config_.resourceWaitTimeoutMilliseconds;
}

void Engine::signalResourceProgress() noexcept {
  if (resourceEpoch_ != std::numeric_limits<uint64_t>::max())
    ++resourceEpoch_;
}

std::optional<Engine::Denied> Engine::growLane(Request &active, uint64_t workEnd, const PlanContext &plan) {
  const uint64_t id = active.request.id;
  ClaimSpec spec = claimFor(active, ClaimClass::InService);
  spec.supersedes = plan.supersedes;
  spec.kvGrowth = true;
  const auto kv = allocate(
      [&] { return cache_.ensureTokens(id, workEnd, std::numeric_limits<uint64_t>::max(), heldPages(active)); }, spec,
      Refusal::Waits);
  if (kv.admission.granted())
    return std::nullopt;
  return Denied{id, workEnd, kv.denial, kv.admission, {}};
}

std::optional<Engine::Denied> Engine::reserveReads(Request &active, const BatchItem &scheduled,
                                                   const PlanContext &plan) {
  const uint64_t id = active.request.id;
  const uint32_t pages = kvBlocksFor(uint64_t{scheduled.promptOffset} + scheduled.tokenCount);
  const model::SpilledReadNeed need{plan.prefill ? WorkKind::Prefill : WorkKind::Decode, pages};
  ClaimSpec spec = claimFor(active, ClaimClass::InService);
  spec.supersedes = plan.supersedes;
  const auto memory = allocate([&] { return model_.reserveSpilledReads(id, need); }, spec, Refusal::Waits);
  if (memory.admission.granted())
    return std::nullopt;
  return Denied{id, workEndOf(active, scheduled, plan.prefill), memory.denial, std::nullopt,
                plan.prefill ? "prefill history staging" : "hot KV cache"};
}

Engine::Prepared Engine::refuse(std::span<const Denied> denied, const PlanContext &plan) {
  if (denied.empty())
    throw std::logic_error("empty resource admission result");
  // Start any owed copies first. Retry deadlines cover a missed completion wakeup.
  const auto wait = [&] {
    for (const Denied &entry : denied)
      deferResourceRetry(request(entry.requestId), plan.now, entry.denial);
    return Prepared::Waiting;
  };
  if ((config_.spill.capable && cache_.writeThrough()) ||
      std::ranges::any_of(denied, [](const Denied &entry) { return entry.denial.pending; }))
    return wait();
  const Denied &victim = *std::ranges::min_element(denied, [&](const Denied &a, const Denied &b) {
    return yieldsBefore(request(a.requestId), request(b.requestId));
  });
  // An unstarted peer can yield before completed prefill is discarded.
  Request *const yielding = laneToYield();
  if (!yielding)
    throw std::logic_error("no resident lane can yield");
  Request &active = *yielding;
  const auto own = std::ranges::find(denied, active.request.id, &Denied::requestId);
  switch (judge(victim.denial, active)) {
  case Verdict::Wait:
    return wait();
  case Verdict::Yield:
    return yieldLane(active, own != denied.end() ? own->workEnd : kvCapacity(active.request.id),
                     victim.denial.allocationFailure, plan.now);
  case Verdict::Fail:
    break;
  }
  // A shorter command helps only where what it writes gives memory back: last image rows, or KV the SSD takes.
  Request &lone = request(victim.requestId);
  const uint64_t start = scheduler_.promptProcessed(victim.requestId);
  const bool spill = lone.kvMode == KvMode::Spill, copies = spill && cache_.takesCopies(victim.requestId);
  const auto held = [&](const ImageSpan &image) { return image.end() > start; };
  if (plan.prefill && (copies || std::ranges::any_of(lone.request.images, held)) &&
      victim.denial.allocationFailure == metal::AllocationFailure::EngineBudget) {
    const uint64_t rows = saturatingSubtract(victim.workEnd, start);
    const uint32_t cap = kvBlocksFor(rows) / 2 * KvCache::pageTokens;
    if (cap && cap < lone.fittingRows) {
      if (spill)
        cache_.trimSpillReservation(victim.requestId, kvBlocksFor(start + cap));
      lone.fittingRows = cap;
      return Prepared::Replan;
    }
  }
  const std::string spilled = !spill    ? ""
                              : copies ? "even with its KV released down to its floor"
                                       : "the SSD cache took no more of its KV";
  if (!victim.kv)
    settle(lone, capacityExhausted(lone, victim.memory, victim.denial.allocationFailure, spilled));
  else if (spill && !plan.prefill)
    endAtLength(lone);
  else
    settle(lone, capacityExhausted(lone, "KV target", victim.denial.allocationFailure,
                                   pageShortfall(*victim.kv) + (spilled.empty() ? "" : "; " + spilled)));
  return Prepared::Yielded;
}

ReclaimClass Engine::growthClass(const Request &active) const {
  return &active == laneToYield() && anotherResident(active.request.id) ? ReclaimClass::Ordinary
                                                                        : ReclaimClass::InUse;
}

uint32_t Engine::reserveCaptures(Request &active, const BatchItem &item,
                                 std::vector<StateCapture> &states,
                                 std::vector<LaneCapture> &captures, bool supersedes) {
  const uint32_t start = item.promptOffset;
  const uint32_t end = start + item.tokenCount;
  const std::vector<Request::StateBoundary> &boundaries = active.stateBoundaries;
  // The state captured last; a refused tail checkpoint is dropped instead.
  Request::StateBoundary last;
  // The tail and a replay point that would else take its buffers let the ledger make room for a tail's claim
  // (ClaimSpec::expendableOnly). A cancelled command needs the recovery points, so they stay. Each claim asks
  // ledgerServesTails() anew: the write that made room for the one before may have spent the budget.
  const auto reserveBesideTail = [&](uint32_t tokens) {
    Reservation taken = reserveState(active, {tokens, true, true}, supersedes, Refusal::SettledOnce);
    if (!taken.buffers) {
      const std::vector<CompositeStateLease> pins = pinRecoveryPoints();
      taken = reserveState(active, {tokens, true, true}, supersedes, Refusal::Settled);
    }
    return taken;
  };
  // False when refused. Only the first state follows the lane's checkpoint: one passed is no recovery point.
  const auto reserve = [&](size_t index) {
    const Request::StateBoundary boundary = boundaries[index];
    const uint32_t tokens = boundary.tokens;
    if (keepsCheckpoint(active, boundary) && !states.empty() && last.disposable) {
      // These two keep the checkpoint before them; refused, they take its buffers after the command.
      if (Reservation taken = last.tail && ledgerServesTails()
                                  ? reserveBesideTail(tokens)
                                  : reserveState(active, boundary, supersedes, Refusal::SettledOnce);
          taken.buffers) {
        states.push_back({tokens, std::move(taken.buffers)});
        captures.push_back({tokens});
      } else {
        states.back().tokens = tokens;
        captures.back().tokens = tokens;
      }
      last = boundary;
      return true;
    }
    // The recovery point until a completed command retires it: a refused state ends its command, then takes them.
    const bool predecessorPinned = boundary.disposable && states.empty() && checkpointPinned(active);
    const bool fromLane = predecessorPinned || checkpointReclaimable(active);
    const bool besideTail =
        !predecessorPinned &&
        (boundary.tail ||
         (fromLane && states.empty() && active.latestCheckpointTail && isReplayPoint(active, boundary))) &&
        ledgerServesTails();
    // A tail without that pass only tries.
    Reservation taken =
        besideTail ? reserveBesideTail(tokens)
                   : reserveState(active, boundary, supersedes,
                                  fromLane || boundary.tail ? Refusal::SettledOnce : Refusal::Settled);
    if (!taken.buffers) {
      // A tail ends its command only where the SSD can take it from the lane now. Lost, it costs only a turn that trims
      // it; a cut costs every refused prompt a command boundary.
      if (boundary.tail && (cache_.stateWriting() || !ledgerServesTails()) &&
          (tokens != end || !fromLane))
        return true;
      if (fromLane)
        captures.push_back({tokens, false, true});
      return false;
    }
    states.push_back({tokens, std::move(taken.buffers)});
    captures.push_back({tokens, taken.recycled});
    last = boundary;
    return true;
  };
  for (size_t index = active.stateBoundaryCursor;
       index < boundaries.size() && boundaries[index].tokens <= end; ++index) {
    const uint32_t tokens = boundaries[index].tokens;
    // A checkpoint on the way to a state that retires it is not captured.
    const bool passed = boundaries[index].disposable && index + 1 < boundaries.size() &&
                        boundaries[index + 1].tokens <= end &&
                        !keepsCheckpoint(active, boundaries[index + 1]) && !boundaries[index + 1].tail;
    if (!passed && !reserve(index))
      return tokens - start;
    if (tokens == end)
      break;
    // A refusal only ends the command here. The lane takes this KV anyway, so the host judges it as growth.
    const uint32_t next = index + 1 < boundaries.size() && boundaries[index + 1].tokens < end
                              ? boundaries[index + 1].tokens
                              : end;
    // Pin the recovery point during reclaim: a cancelled command needs it, and this extension is optional.
    std::optional<CompositeStateLease> pin;
    const auto kv = allocate(
        [&] {
          auto admission = cache_.ensureTokens(active.request.id, next, std::numeric_limits<uint64_t>::max(),
                                                heldPages(active));
          if (!admission.granted() && !pin && checkpointReclaimable(active))
            pin = cache_.pinState(active.latestCheckpoint.kvBlock);
          return admission;
        },
        {.cls = ClaimClass::Optional,
         .requestId = active.request.id,
         .rank = rankOf(active),
         .timing = NeedTiming::Immediate,
         .supersedes = supersedes,
         .priority = active.request.priority,
         .laneNeeds = true},
        Refusal::Settled);
    if (!kv.admission.granted()) {
      if (passed)
        static_cast<void>(reserve(index));
      return tokens - start;
    }
  }
  return end - start;
}

std::vector<CompositeStateLease> Engine::pinRecoveryPoints() {
  std::vector<CompositeStateLease> pins;
  for (const auto &[_, lane] : requests_)
    if (lane.lane && !lane.finalized && lane.latestCheckpoint)
      if (std::optional<CompositeStateLease> pin = cache_.pinState(lane.latestCheckpoint.kvBlock))
        pins.push_back(std::move(*pin));
  return pins;
}

void Engine::reserveReplyCapture(Request &active, std::vector<StateCapture> &states,
                                 std::vector<LaneCapture> &captures, bool supersedes) {
  if (!model_.capturesInDecode())
    return;
  // Reserve only for a page the cycle can reach: at most a verify block's rows, and none past the output limit.
  const auto held = static_cast<uint32_t>(active.exactTokens.size());
  const uint32_t page = (held / KvCache::pageTokens + 1) * KvCache::pageTokens;
  const uint32_t output = active.outputLimit - (held - active.promptTokens);
  if (page - held > std::min(model::ExecutionLimits::targetVerifyRows, output))
    return;
  // Claim once a page. A reply one page past a resident prompt state does not trade the prompt's point for its own.
  const uint32_t prompt = promptReplayBoundary(active);
  const bool preserve = page == uint64_t{prompt} + KvCache::pageTokens &&
                        cache_.stateResident(active.replayPoint.block()) &&
                        cache_.checkpointBeforePrompt(active.request.id, prompt);
  const bool claims = !preserve && active.captureRefusedAt != page;
  const std::vector<CompositeStateLease> recoveryPoints =
      claims ? pinRecoveryPoints() : std::vector<CompositeStateLease>{};
  auto [buffers, recycled, failure] = reserveState(active, {.tokens = page, .disposable = true}, supersedes,
                                                   claims ? Refusal::Settled : Refusal::SettledOnce);
  active.captureRefusedAt = claims && !buffers ? page : active.captureRefusedAt;
  if (!buffers && failure == metal::AllocationFailure::HostPressure && governor().admits(ClaimClass::Floor) &&
      uncontended(active.request.id) && active.kvMode == KvMode::Resident)
    buffers = model_.borrowReply(active.request.id);
  if (buffers) {
    states.push_back({page, std::move(buffers)});
    captures.push_back({page});
  }
}

ClaimSpec Engine::stateClaim(const Request &active, Request::StateBoundary boundary, bool supersedes) const {
  const bool replay = isReplayPoint(active, boundary);
  ClaimSpec spec = claimFor(active, replay ? ClaimClass::InService : ClaimClass::Optional);
  spec.supersedes = supersedes;
  // The next turn resumes from the replay point, so it may wait for memory, and takes what is in use last. The work
  // goes on without any other state, which takes only what frees memory at once.
  if (replay)
    spec.reach = ReclaimClass::InUse;
  else
    spec.timing = NeedTiming::Immediate;
  spec.expendableOnly = boundary.tail;
  return spec;
}

Engine::Reservation Engine::reserveState(const Request &active, Request::StateBoundary boundary, bool supersedes,
                                         Refusal refusal) {
  Reservation result;
  const auto attempt = [&] {
    result.failure = metal::AllocationFailure::None;
    result.buffers = model_.reserveState(active.request.id, boundary.tokens, result.failure);
    return StateBuffers{.ok = result.buffers != nullptr, .allocationFailure = result.failure};
  };
  result.recycled = allocate(attempt, stateClaim(active, boundary, supersedes), refusal).freed && result.buffers;
  return result;
}

Engine::ClaimHandle::ClaimHandle(ClaimHandle &&other) noexcept
    : governor(other.governor), id(std::exchange(other.id, {})) {}

Engine::ClaimHandle::~ClaimHandle() { reset(); }

void Engine::ClaimHandle::reset() noexcept {
  if (id)
    governor->ledger().close(id);
  id = {};
}

ClaimRank Engine::rankOf(const Request &active) const {
  const Phase phase = scheduler_.phase(active.request.id);
  const uint64_t order = scheduler_.submissionOrder(active.request.id);
  const uint64_t earliness = std::numeric_limits<uint64_t>::max() - order;
  return {.priority = static_cast<uint8_t>(static_cast<uint8_t>(RequestPriority::Background) -
                                           static_cast<uint8_t>(active.request.priority)),
          // Once a request waited for memory, it and those before it are served in arrival order, so that none starves.
          .queued = queuedThrough_ && order <= *queuedThrough_ ? earliness : 0,
          .decoding = phase == Phase::Decode || phase == Phase::WaitingMask,
          .completedTokens = completedTokens(active),
          .earliness = earliness};
}

void Engine::noteMemoryWait(Request &active) {
  active.waitedForMemory = true;
  queuedThrough_ = std::max(queuedThrough_.value_or(0), scheduler_.submissionOrder(active.request.id));
}

ClaimSpec Engine::claimFor(const Request &active, ClaimClass cls) const {
  return {.cls = cls,
          .requestId = active.request.id,
          .rank = rankOf(active),
          .reach = cls == ClaimClass::InService ? growthClass(active) : ReclaimClass::Ordinary,
          .priority = active.request.priority};
}

bool Engine::yieldsBefore(const Request &a, const Request &b) const {
  const ClaimRank left = rankOf(a);
  const ClaimRank right = rankOf(b);
  return std::tie(left.priority, left.queued, left.decoding, left.completedTokens) <
         std::tie(right.priority, right.queued, right.decoding, right.completedTokens);
}

const Engine::Request *Engine::laneToYield() const {
  const Request *yielding = nullptr;
  for (const auto &[id, candidate] : requests_) {
    if (!candidate.lane)
      continue;
    // Requests enter the scheduler before they can acquire a lane.
    const Phase phase = scheduler_.phase(id);
    if (phase != Phase::Prefill && phase != Phase::Decode)
      continue;
    if (!yielding || rankOf(candidate) < rankOf(*yielding))
      yielding = &candidate;
  }
  return yielding;
}

uint64_t Engine::kvCapacity(uint64_t requestId) const {
  return uint64_t{cache_.pageTable(requestId).pages.size()} * KvCache::pageTokens;
}

bool Engine::preemptBelow(RequestPriority priority, double now) {
  // The lane that yields first has the lowest priority of all residents.
  Request *const victim = laneToYield();
  if (!victim || victim->request.priority <= priority)
    return false;
  if (yieldsEndedLanes(*victim))
    return true;
  // Suspending a lane of the command between its passes gives that command up.
  suspendLane(*victim, kvCapacity(victim->request.id), metal::AllocationFailure::None,
              StateFailure::ConcurrencyLimit, now);
  // What the lane held is free: an earlier failure may fit now.
  allocationFailed_ = false;
  ++counters_.prioritySuspensions;
  signalResourceProgress();
  return true;
}

bool Engine::anotherResident(uint64_t requestId) const {
  return std::any_of(requests_.begin(), requests_.end(), [&](const auto &entry) {
    return entry.first != requestId && entry.second.lane;
  });
}

// A command between passes, a queued request and a suspended one all have a claim on the running lane's room.
bool Engine::uncontended(uint64_t requestId) const {
  if (passCommand_.active())
    return false;
  return std::none_of(requests_.begin(), requests_.end(), [&](const auto &entry) {
    return entry.first != requestId && !entry.second.finalized;
  });
}

Engine::Verdict Engine::judge(const Denial &denial, const Request &active) const {
  if (denial.pending)
    return Verdict::Wait;
  if (anotherResident(active.request.id))
    return Verdict::Yield;
  // Alone, it gives its memory back to a host that refuses it, but not in its replay, or it might replay without end.
  if (denial.allocationFailure == metal::AllocationFailure::HostPressure)
    return completedTokens(active) <= active.suspendedAt ? Verdict::Wait : Verdict::Yield;
  // It fails only once no write and no restore is in flight, as each holds memory it could still get. A claim refused
  // although its count met its need retries with a fresh count; the resource wait bounds the retries.
  return denial.metRefused || cache_.writesInFlight() || cache_.transfersInFlight() ? Verdict::Wait
                                                                                    : Verdict::Fail;
}

ReleaseRule Engine::EngineVictims::releaseRule(const VictimQuery &query) const {
  const Engine &engine = engine_;
  // A command between its passes still reads its lanes' history: only work that supersedes it may release those pages.
  const auto releasable = [&engine, &query](uint64_t id) {
    const auto found = engine.requests_.find(id);
    if (found == engine.requests_.end())
      return false;
    const Request &active = found->second;
    return active.lane && !active.restore && !active.finalized && !active.pendingEnd &&
           active.kvMode == KvMode::Spill && (query.rights.passCommand || !engine.passCommand_.holds(id)) &&
           query.reaches(id, active.request.priority);
  };
  // A Resident start reads its history Full, so its claims keep the chain its admission probe restores in place.
  ReleaseRule rule{.takesFrom = releasable};
  const auto claimant = engine.requests_.find(query.requestId);
  if (claimant != engine.requests_.end() && claimant->second.admissionProbe &&
      (query.kept || claimant->second.kvMode == KvMode::Resident))
    rule.kept = claimant->second.admissionProbe->restoredChain();
  return rule;
}

std::vector<Victim> Engine::EngineVictims::releases(const VictimQuery &query) const {
  const Engine &engine = engine_;
  std::vector<Victim> units;
  if (query.rights.lanes == TakeRights::Lanes::None || !engine.config_.spill.capable || engine.pending_)
    return units;
  // The lanes the claim releases, the lowest-ranked first.
  const ReleaseRule rule = releaseRule(query);
  std::vector<const Request *> lanes;
  for (const auto &[id, active] : engine.requests_)
    if (rule.takesFrom(id))
      lanes.push_back(&active);
  std::ranges::sort(lanes, [&](const Request *left, const Request *right) {
    return engine.rankOf(*left) < engine.rankOf(*right);
  });
  const uint64_t pageBytes = engine.config_.spill.geometry.releasedPageBytes();
  // The pages that empty whole extents, less the first reads of the lanes they give Index pages.
  const bool forBytes = query.need.bytes && !query.need.hostRefused;
  ReleaseCount count = forBytes ? engine.cache_.releaseCount(query) : ReleaseCount{};
  // What the units so far free, all the claim lacks once one is in place.
  uint64_t given = 0;
  const uint64_t extentPages = engine.cache_.extentPages();
  const auto offer = [&](uint64_t id, uint32_t pages, uint64_t reads, bool landing) {
    const Cache::ReleaseMoves moves =
        forBytes ? engine.cache_.releaseMoves(pages, landing, count) : Cache::ReleaseMoves{};
    const Victim unit{.key = id,
                      .bytes = saturatingSubtract(moves.extents * extentPages * pageBytes, reads),
                      .form = kv::PageForm::Full,
                      .write = landing,
                      .later = landing,
                      .kind = VictimKind::Release};
    if (!unit.bytes)
      return;
    units.push_back(unit);
    given = saturatingAdd(given, unit.bytes);
    engine.cache_.countRelease(id, moves, landing, rule, count);
  };
  // Moving the claim's pages in place moves the fewest; units of bytes that fall short would use up its Index pages.
  for (const Request *lane : lanes) {
    const uint64_t id = lane->request.id;
    const Cache::ReleasablePages pages = engine.cache_.releasablePages(id, rule, count);
    const uint64_t reads = engine.readsShortfall(pages.holders);
    // Ahead of the units before it, it finds the pages as they stand now.
    const bool ahead = given && given < query.need.bytes;
    const Cache::ReleasablePages now = ahead ? engine.cache_.releasablePages(id, rule) : pages;
    const uint32_t moves = engine.cache_.inPlaceMoves(query.need.pages, now.clean);
    if (query.need.form == kv::PageForm::Full && moves && !engine.readsShortfall(now.holders)) {
      units.insert(ahead ? units.begin() : units.end(),
                   {.key = id,
                    .bytes = uint64_t{moves - query.need.pages} * pageBytes,
                    .pages = query.need.pages,
                    .form = kv::PageForm::Full,
                    .kind = VictimKind::Release});
      given = std::numeric_limits<uint64_t>::max();
    }
    offer(id, pages.clean, reads, false);
  }
  // Last, the pages whose copies still land, which the claim waits for. Under --kv-spill always they count already.
  if (forBytes && !engine.config_.spill.always)
    for (const Request *lane : lanes) {
      const Cache::ReleasablePages pages = engine.cache_.releasablePages(lane->request.id, rule, count);
      offer(lane->request.id, pages.clean + pages.landing, engine.readsShortfall(pages.holders), true);
    }
  return units;
}

std::vector<Victim> Engine::EngineVictims::conversions(const VictimQuery &query) const {
  const Engine &engine = engine_;
  std::vector<Victim> units;
  // Only the claimant's own lane converts. Its pages release into the Index runway, so with none free nothing converts.
  const uint64_t id = query.rights.convertLane;
  if (!id || !engine.config_.spill.capable || engine.cache_.spillGate() != SpillGate::Open ||
      !engine.cache_.freePages(kv::PageForm::Index))
    return units;
  // Only a Resident lane between commands, and not between a command's passes: its history is whole.
  const auto found = engine.requests_.find(id);
  if (found == engine.requests_.end())
    return units;
  const Request &active = found->second;
  if (!active.lane || active.restore || active.finalized || active.pendingEnd ||
      active.kvMode != KvMode::Resident || engine.passCommand_.holds(id))
    return units;
  const SpillGeometry &geometry = engine.config_.spill.geometry;
  if (!geometry.slotBytes ||
      engine.cache_.spillRoom() / geometry.slotBytes <
          engine.spillPages(active, engine.cache_.chainCopies(engine.chainEnd(active)).copied))
    return units;
  // What its pages free, less the hot block floor its decode then reads through, must cover what the claim lacks.
  const uint64_t pages = engine.cache_.convertiblePages(id);
  const uint64_t freed = pages * geometry.releasedPageBytes();
  const uint64_t reads = engine.model_.hotFloorBytes(1);
  const uint64_t missing = std::max(query.need.bytes, uint64_t{query.need.pages} * geometry.fullPageBytes);
  if (freed <= reads || freed - reads < missing)
    return units;
  units.push_back(Victim{.key = id,
                         .bytes = freed - reads,
                         .pages = static_cast<uint32_t>(pages),
                         .form = kv::PageForm::Full,
                         .write = true,
                         .later = true,
                         .kind = VictimKind::Conversion});
  return units;
}

std::optional<Victim> Engine::EngineVictims::peek(const VictimQuery &query, const Victim *after) const {
  // First the idle state buffers: at least the bytes the pool releases short of critical pressure.
  const Engine &engine = engine_;
  if (!after)
    return Victim{.bytes = engine.model_.idleBufferBytes(0, query.need.afterStart, true), .sized = false};
  if (after->kind == VictimKind::LaneStart)
    return std::nullopt;
  // Then the captures of the command between its passes, for work that supersedes it, as they cost that work nothing.
  if (after->kind == VictimKind::Memory && engine.passCommand_.active() && !engine.pending_ &&
      query.rights.passCommand)
    return Victim{.stateBuffers = engine.passCommand_.captureBuffers(), .kind = VictimKind::PassCommand};
  // Then the releases, and the conversions after them, as those cost writes. A pass over the order counts them once.
  auto next = reached_.begin();
  if (after->kind == VictimKind::Release || after->kind == VictimKind::Conversion) {
    next = std::ranges::find_if(reached_, [&](const Victim &unit) {
      return unit.kind == after->kind && unit.key == after->key && unit.later == after->later &&
             (unit.pages != 0) == (after->pages != 0);
    });
    if (next != reached_.end())
      ++next;
  } else {
    reached_ = releases(query);
    const std::vector<Victim> converting = conversions(query);
    reached_.insert(reached_.end(), converting.begin(), converting.end());
    next = reached_.begin();
  }
  if (next != reached_.end())
    return *next;
  // Last, the pooled buffers the next lane starts from.
  if (query.rights.laneStart == TakeRights::LaneStart::Last)
    return Victim{.kind = VictimKind::LaneStart};
  return std::nullopt;
}

FreeResult Engine::EngineVictims::take(const VictimQuery &query, const Victim &victim) {
  Engine &engine = engine_;
  if (engine.pending_)
    throw std::logic_error("the engine's victims taken while a command is in flight");
  // The buffers one lane starts from stay unless the claim takes them first.
  const bool keepLaneStart = query.rights.laneStart != TakeRights::LaneStart::First;
  const auto freed = [](uint64_t bytes) { return bytes ? FreeResult{FreeOutcome::Met, bytes} : FreeResult{}; };
  switch (victim.kind) {
  case VictimKind::Memory:
    return freed(engine.model_.releaseIdleBuffer(keepLaneStart));
  case VictimKind::Conversion: {
    // The pages whose copies already landed go at once; without any, the claim waits for the copies this starts.
    if (!engine.convertToSpill(engine.request(victim.key)))
      return {};
    for (const Victim &unit : releases(query))
      if (unit.key == victim.key && !unit.later)
        if (const FreeResult released = take(query, unit); released.gave())
          return released;
    return {.outcome = FreeOutcome::Pending,
            .laterBytes = victim.bytes,
            .pages = query.need.form == victim.form ? victim.pages : 0};
  }
  case VictimKind::Release: {
    // Pages whose copies land free nothing yet: the claim waits for them.
    if (victim.later)
      return {.outcome = FreeOutcome::Pending};
    const ReleaseRule rule = releaseRule(query);
    const Cache::ReleasablePages releasable = engine.cache_.releasablePages(victim.key, rule);
    const uint64_t reads = engine.readsShortfall(releasable.holders);
    // In place, the pages lacking; else the bytes lacking and the lanes' first reads, in whole extents.
    const bool inPlace = victim.pages != 0;
    uint32_t pages = std::min(query.lackingPages, victim.pages);
    if (!inPlace) {
      const uint64_t pageBytes = engine.config_.spill.geometry.releasedPageBytes();
      const uint64_t extent = engine.cache_.extentPages();
      const uint64_t lacking = saturatingAdd(query.lackingBytes, reads);
      const uint64_t whole = ((lacking + pageBytes - 1) / pageBytes + extent - 1) / extent * extent;
      pages = static_cast<uint32_t>(std::min<uint64_t>(whole, releasable.clean));
    }
    const uint64_t before = engine.cache_.allocatedBytes();
    std::vector<uint64_t> readsFirst;
    for (const uint64_t id : releasable.holders) {
      // Even without captures, a superseded command still holds its history.
      if (query.rights.passCommand && engine.passCommand_.holds(id))
        static_cast<void>(engine.passCommand_.yield(true));
      if (query.rights.laneStart == TakeRights::LaneStart::First && !engine.cache_.holdsIndexPages(id))
        readsFirst.push_back(id);
    }
    const uint32_t moved = engine.cache_.releasePages(victim.key, pages, inPlace, rule,
                                                      engine.cache_.releaseCount(query).beside);
    if (!moved)
      return {};
    // Critical pressure would refuse the lanes' first reads at the next prepare, so pay them with what this freed.
    for (const uint64_t id : readsFirst)
      if (engine.cache_.holdsIndexPages(id))
        static_cast<void>(engine.model_.reserveSpilledReads(
            id, {engine.scheduler_.phase(id) == Phase::Prefill ? WorkKind::Prefill : WorkKind::Decode,
                 engine.nextCommandPages(engine.requests_.at(id))}));
    // Net of the first reads it gave the lanes, as the count that chose it is.
    const uint64_t created = saturatingSubtract(reads, engine.readsShortfall(releasable.holders));
    const uint64_t bytes = saturatingSubtract(saturatingSubtract(before, engine.cache_.allocatedBytes()), created);
    if (inPlace)
      return {.outcome = FreeOutcome::Met, .nowBytes = bytes, .pages = std::min(moved, pages)};
    return freed(bytes);
  }
  case VictimKind::PassCommand:
    // Do not settle the command here: that would change the ledger inside its own free().
    static_cast<void>(engine.passCommand_.yield(true));
    return {.outcome = FreeOutcome::Met,
            .nowBytes = engine.model_.releaseIdleBuffers(keepLaneStart),
            .stateBuffers = victim.stateBuffers};
  case VictimKind::LaneStart:
    return freed(engine.model_.releaseIdleBuffers(false));
  }
  return {};
}

std::array<uint32_t, kv::kPageForms> Engine::EngineVictims::movesInto(const VictimQuery &query) const {
  // Index pages that releases move into: taken for bytes, they would leave a lone lane at its limit none to go on.
  std::array<uint32_t, kv::kPageForms> pages{};
  const auto claimant = engine_.requests_.find(query.requestId);
  const bool spills = claimant != engine_.requests_.end() && claimant->second.lane &&
                      claimant->second.kvMode == KvMode::Spill;
  if (spills || (query.need.pages && query.need.form == kv::PageForm::Full &&
                 std::ranges::any_of(releases(query), [](const Victim &unit) { return unit.pages != 0; })))
    pages[static_cast<size_t>(kv::PageForm::Index)] = engine_.cache_.inPlaceIndexPages(std::max(query.need.pages, 1U));
  return pages;
}

void Engine::suspendLane(Request &active, uint64_t workEnd, metal::AllocationFailure failure,
                         StateFailure reason, double now) {
  if (!active.lane || scheduler_.suspended(active.request.id)) {
    throw std::logic_error("request cannot be suspended");
  }
  // A decoding lane holds an anchor unless its first mask has yet to select one.
  if (scheduler_.phase(active.request.id) == Phase::Decode)
    active.suspendedWithAnchor =
        scheduler_.decodeStage(active.request.id) == DecodeStage::Regular;
  active.suspendedAt = std::max(active.suspendedAt.value_or(0), static_cast<uint32_t>(completedTokens(active)));
  vacateLane(active, true);
  active.resumeKvTargetTokens = workEnd;
  active.replayTokens = static_cast<uint32_t>(active.exactTokens.size());
  scheduler_.suspendForResources(active.request.id);
  deferResourceRetry(active, now, {.allocationFailure = failure}, reason);
}

void Engine::suspendForGrowth(Request &active, uint64_t workEnd,
                              metal::AllocationFailure failure, double now) {
  suspendLane(active, workEnd, failure, StateFailure::MemoryPressure, now);
  noteMemoryWait(active);
  // Growth the host refused resumes when its pressure lifts; any other refusal is a failure the drain waits out.
  drainEndMilliseconds_ = now + config_.resourceWaitTimeoutMilliseconds;
  allocationFailed_ = failure != metal::AllocationFailure::HostPressure;
  ++counters_.resourceSuspensions;
}

void Engine::collectLandings(double now) {
  if (pending_)
    throw std::logic_error("memory landings collected while a command is in flight");
  if (cache_.pollTransfers()) {
    signalResourceProgress();
    if (config_.spill.capable)
      static_cast<void>(cache_.writeThrough());
  }
  spillLanded(true);
  if (idle() && now - idleSinceMilliseconds_ >= kIdleTrimMilliseconds)
    static_cast<void>(model_.releaseIdleBuffers(true));
  governor().ledger().setLanes(laneDemandBytes(), highestLanePriority());
  governor().setReleased(weights_ && idle() && !weights_->held() && !weights_->restoring());
  // A host pass may spare the last paid reply until a request arrives.
  if (idleReply_) {
    if (idle() && (!weights_ || weights_->held()) && governor().canKeepIdleReply(idleReply_->bytes) &&
        cache_.wantIdleReply(*idleReply_))
      return;
    idleReply_.reset();
  }
  refreshWantedChains();
}

void Engine::refreshWantedChains() {
  // The chains that requests without a lane restore once they start; those not probed yet get a probe for this pass.
  std::vector<CacheProbe> probes;
  std::vector<std::span<const uint64_t>> chains;
  for (auto &[_, active] : requests_) {
    if (active.lane || active.finalized)
      continue;
    if (active.admissionProbe) {
      cache_.refresh(*active.admissionProbe, active.exactTokens, promptIdentity(active.request));
      chains.push_back(active.admissionProbe->restoredChain());
    } else {
      probes.push_back(cache_.probe(active.exactTokens, promptIdentity(active.request)));
    }
  }
  for (const CacheProbe &probe : probes)
    chains.push_back(probe.restoredChain());
  cache_.setWantedChains(std::move(chains));
}

} // namespace splash::engine
