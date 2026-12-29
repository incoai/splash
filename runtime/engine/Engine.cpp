#include "engine/Engine.hpp"
#include "AwakeClock.hpp"
#include "Supervision.hpp"
#include "engine/EngineAllocate.hpp"

#include <algorithm>
#include <chrono>
#include <limits>
#include <stdexcept>
#include <utility>

namespace splash::engine {
namespace {

constexpr double kHealthCheckIntervalMilliseconds = 1000.0;
constexpr double kMaskWaitMilliseconds = double(supervision::kMaskWait.count());
// The prefill a junction must save to be worth its state and draft-context rows.
constexpr uint32_t kMinimumJunctionGain = model::ExecutionLimits::draftContextTokens;
// The GPU idles in pauses of at least this length: after an idle, however short, a command starts slower.
constexpr double kGpuSharePauseMilliseconds = 50.0;

constexpr std::string_view kKvUnreadableMessage =
    "KV of an earlier part of the conversation could not be read from the SSD cache";
constexpr std::string_view kVisionUnreadableMessage =
    "the model's vision weights can no longer be read: restore or reinstall the model, then restart the server";
constexpr std::string_view kDiskQuotaTimeoutMessage =
    "the SSD cache's room for active KV did not become available within the resource wait "
    "limit: other long requests hold it";

void setPageTable(ModelBatchItem &item, PageTableView pageTable) {
  item.pageTable = pageTable.pages;
  item.windowTables = pageTable.windows;
  item.pageTableRevision = pageTable.revision;
  item.pageTableFirstChanged = pageTable.firstChanged;
  item.pageSources = std::move(pageTable.sources);
}

// A failed read outranks what the lookup shows, because the cache has already dropped the unread prefix.
std::pair<ReuseEnd, uint32_t> endOfReuse(const CacheLookup &lookup, uint32_t failedRestoreTokens) {
  const uint32_t resumed = lookup.resumeBoundary();
  if (failedRestoreTokens > resumed)
    return {ReuseEnd::DiskReadFailed, failedRestoreTokens};
  if (!lookup.kvBoundary)
    return {ReuseEnd::NothingMatched, 0};
  if (lookup.kvBoundary > resumed)
    return {ReuseEnd::KvWithoutState, lookup.kvBoundary - resumed};
  return {ReuseEnd::PrefixEnd, lookup.kvBoundary};
}

} // namespace

std::string resourceTimeoutMessage(metal::AllocationFailure failure) {
  std::string message = "memory did not become available within the resource wait limit";
  if (failure == metal::AllocationFailure::HostPressure)
    message += ": macOS is short of memory; close memory-heavy applications";
  return message;
}

Engine::Engine(EngineConfig config, Cache &cache, model::Model &model,
               EngineEventSink &events)
    : config_(config), cache_(cache), writeBehind_(cache), model_(model), events_(events),
      scheduler_(config_.scheduling, model.commandLimits(), model) {
  if (!config_.maxContext || !config_.vocabularySize) {
    throw std::invalid_argument("context and vocabulary sizes must be positive");
  }
  if (!config_.governor)
    throw std::invalid_argument("the engine needs its memory governor");
  if (config_.spill.capable &&
      (!config_.spill.geometry.fullPageBytes || !config_.spill.geometry.slotBytes))
    throw std::invalid_argument("a target that can spill needs its page and slot sizes");
  if (config_.weights)
    weights_.emplace(*config_.weights);
  // In this order on a tie. The callbacks must not capture the engine, which the cache and the model outlive.
  MemoryLedger &ledger = config_.governor->ledger();
  ledger.addSource(cache_);
  ledger.addSource(victims_);
  ledger.setReturning([&cache = cache_] { return cache.returning(); },
                      [&cache = cache_](std::span<const uint64_t> requestIds) { return cache.returningFor(requestIds); });
  ledger.setBufferBytes([&model = model_](uint32_t states, bool afterStart, bool keepLane) {
    return model.idleBufferBytes(states, afterStart, keepLane);
  });
  ledger.setPageBytes({cache_.bytesPerPage(kv::PageForm::Full), cache_.bytesPerPage(kv::PageForm::Index)});
}

Engine::~Engine() { config_.governor->ledger().removeSource(victims_); }

void Engine::submit(EngineRequest value) {
  const auto outOfVocabulary = [&](std::span<const uint32_t> tokens) {
    return std::ranges::any_of(tokens, [&](uint32_t token) { return token >= config_.vocabularySize; });
  };
  if (value.prompt.size() + value.maxNewTokens > config_.maxContext) {
    throw std::invalid_argument("request exceeds the context window");
  }
  if (outOfVocabulary(value.prompt)) {
    throw std::invalid_argument("prompt token is out of vocabulary");
  }
  if (outOfVocabulary(value.scoreTokens)) {
    throw std::invalid_argument("score token is out of vocabulary");
  }
  if (value.thinkingBudget) {
    if (const char *reason = value.thinkingBudget->unusable())
      throw std::invalid_argument(reason);
    if (outOfVocabulary(value.thinkingBudget->end) || outOfVocabulary({&value.thinkingBudget->alsoEnds, 1}) ||
        outOfVocabulary(value.thinkingBudget->start))
      throw std::invalid_argument("thinking token is out of vocabulary");
  }
  if (!value.images.empty() && !config_.maxImagePatches) {
    throw std::invalid_argument("this model is serving without vision");
  }
  if (std::any_of(value.images.begin(), value.images.end(),
                  [&](const ImageSpan &image) {
                    return image.grid().patches() > config_.maxImagePatches;
                  })) {
    throw std::invalid_argument(
        "image has more patches than the server's pixel cap allows");
  }
  const uint64_t id = value.id;
  // A finalized request stays until the next sweepTerminal, but its id is free again.
  if (const auto found = requests_.find(id); found != requests_.end()) {
    if (!found->second.finalized)
      throw std::logic_error("request id is live in the engine");
    scheduler_.remove(id);
    requests_.erase(found);
  }
  Request requestState;
  requestState.exactTokens = std::move(value.prompt);
  requestState.promptTokens = static_cast<uint32_t>(requestState.exactTokens.size());
  requestState.replayTokens = requestState.promptTokens;
  requestState.outputLimit = value.maxNewTokens;
  requestState.request = std::move(value);
  Request &stored =
      requests_.emplace(id, std::move(requestState)).first->second;
  scheduler_.submit({.id = id, .priority = stored.request.priority, .prefillTokens = stored.promptTokens});
  ++counters_.submitted;
  // Only an in-process caller can submit a request carrying pixels.
  if (stored.request.imagePixels.capacity())
    static_cast<void>(reservePixels(stored, stored.request.imagePixels.capacity()));
  if (idleReply_) {
    idleReply_.reset();
    cache_.setWantedChains({});
  }
}

void Engine::cancel(uint64_t id, double now) {
  if (const auto found = requests_.find(id); found != requests_.end())
    settle(found->second, {LaneOutcome::Cancelled, {}, 0, now >= found->second.request.deadlineMilliseconds});
}

void Engine::stop(uint64_t id) {
  if (const auto found = requests_.find(id); found != requests_.end())
    settle(found->second,
           {generatedTokens(found->second) ? LaneOutcome::Stopped : LaneOutcome::Cancelled, {}});
}

void Engine::failRequest(uint64_t id, LaneOutcome outcome, std::string message) {
  settle(request(id), {outcome, std::move(message)});
}

void Engine::provideMask(uint64_t id, std::span<const uint32_t> words, std::span<const uint32_t> forced) {
  Request &active = request(id);
  const bool ownedByActiveBatch =
      pending_ && pending_->ticket->ownsMaskWait(id);
  // The request may have left its mask wait before the answer came.
  if (active.finalized || active.pendingEnd ||
      (!ownedByActiveBatch && scheduler_.phase(id) != Phase::WaitingMask)) {
    return;
  }
  if (std::optional<std::string> rejected = model_.provideMask(id, words, forced)) {
    settle(active, {LaneOutcome::InvalidMask, std::move(*rejected)});
    return;
  }
  active.maskRequestedMilliseconds.reset();
  if (!ownedByActiveBatch)
    scheduler_.maskReady(id);
}

void Engine::setCompletionNotifier(std::function<void()> notifier) {
  completionNotifier_ = std::move(notifier);
  cache_.setCompletionNotifier(completionNotifier_);
  if (weights_)
    weights_->setCompletionNotifier(completionNotifier_);
}

bool Engine::flushRestorePoints() {
  if (weightsWriting())
    return false;
  static_cast<void>(cache_.pollTransfers());
  return writeBehind_.flush();
}

bool Engine::tick(double now) {
  holds(now);
  scheduler_.promoteStarved(now, passCommand_.progress());
  // Unless this tick plans the wait again, its time works off the prefill's debt, as a decode would have.
  struct WaitEnd final {
    Engine &engine;
    std::optional<UnitWait> wait;
    double now;
    ~WaitEnd() {
      if (wait && !engine.unitWait_)
        engine.scheduler_.waited(std::min(now, wait->until) - wait->since);
    }
  } const waitEnd{*this, std::exchange(unitWait_, std::nullopt), now};
  struct Holders final {
    Engine &engine;
    ~Holders() {
      for (auto &[_, active] : engine.requests_)
        if (!active.finalized && !active.firstTokenSent)
          active.heldBy = engine.holderOf(active);
    }
  } const holders{*this};
  model_.checkHealth();
  nextHealthCheckMilliseconds_ = now + kHealthCheckIntervalMilliseconds;
  // Deadlines come before pollRestores, which could otherwise admit an expired request.
  bool progressed = false;
  for (auto &[_, active] : requests_) {
    if (!active.finalized && !active.pendingEnd && active.request.deadlineMilliseconds <= now) {
      settle(active, deadlineEnd());
      progressed = true;
    }
  }
  if (now >= drainEndMilliseconds_)
    drainEndMilliseconds_ = 0.0;
  // The backend takes commands from one thread at a time; the write's end wakes the loop.
  if (weightsWriting()) {
    sweepTerminal(now);
    return progressed;
  }
  if (cache_.pollTransfers()) {
    signalResourceProgress();
    progressed = true;
    if (config_.spill.capable)
      static_cast<void>(cache_.writeThrough());
  }
  progressed = pollRestores() || progressed;
  // Copies ahead wait for claims.
  syncClaims(now);
  progressed = writeBehind_.run(now, copyDemandBytes(), governor().claimWaiting()) || progressed;
  // A pause's lanes count as working.
  const bool quotaWaits = std::ranges::any_of(
      requests_, [](const auto &entry) { return entry.second.resourceWait.diskQuota; });
  uint64_t earliestWorking = std::numeric_limits<uint64_t>::max();
  uint64_t earliestWorkingAdmission = std::numeric_limits<uint64_t>::max();
  uint64_t earliestQuotaAdmission = std::numeric_limits<uint64_t>::max();
  const auto works = [&](uint64_t id) {
    const Request &lane = request(id);
    earliestWorking = std::min(earliestWorking, scheduler_.submissionOrder(id));
    earliestWorkingAdmission = std::min(earliestWorkingAdmission, lane.admission);
    if (quotaWaits && competesForQuota(lane))
      earliestQuotaAdmission = std::min(earliestQuotaAdmission, lane.admission);
  };
  if (pending_)
    for (const BatchItem &item : pending_->plan.items)
      works(item.requestId);
  else if (pause_)
    for (const uint64_t id : pause_->lanes)
      if (requests_.contains(id))
        works(id);
  const bool draining = drainingForRecovery();
  for (auto &[id, active] : requests_) {
    if (!active.pendingEnd && active.maskRequestedMilliseconds &&
        now >= *active.maskRequestedMilliseconds + kMaskWaitMilliseconds) {
      settle(active, {LaneOutcome::MaskTimeout,
                      "the server did not answer a token-mask request within " +
                          std::to_string(supervision::kMaskWait.count()) + " ms"});
      progressed = true;
    }
    // The limit restarts while any lane ahead of the request works: it may still return what the request needs. A drain
    // pauses admission, so without a lane the limit starts afresh after it.
    ResourceWait &wait = active.resourceWait;
    const uint64_t earliestAhead = wait.diskQuota ? earliestQuotaAdmission : earliestWorkingAdmission;
    if (draining && !active.lane)
      wait.limitedFrom.reset();
    else if (wait.limitedFrom && (scheduler_.submissionOrder(id) > earliestWorking ||
                                  (wait.admittedBefore && earliestAhead <= *wait.admittedBefore)))
      wait.limitedFrom = now;
    // A request waiting for the weights fails at its limit only once the restore's attempt is refused too.
    if (!active.finalized && weightsHeld() && now >= resourceDeadline(active)) {
      settle(active, {LaneOutcome::ResourceTimeout,
                      wait.diskQuota ? std::string(kDiskQuotaTimeoutMessage)
                                     : resourceTimeoutMessage(wait.allocationFailure)});
      progressed = true;
    }
  }
  if (progressed)
    sweepTerminal(now);
  if (pending_) {
    // An answered mask, a cancel or a deadline can let the commit go on.
    pending_->ticket->advance();
    for (ModelMaskRequest &asked : pending_->ticket->takeMaskRequests()) {
      events_.maskRequested(asked);
      request(asked.requestId).maskRequestedMilliseconds = now;
      progressed = true;
    }
    if (!pending_->ticket->ready())
      return readAheadOfStarts() || progressed;
    Pending command = std::move(*pending_);
    pending_.reset();
    std::vector<ModelStepResult> results = command.ticket->wait();
    apply(command, results, now - command.startedMilliseconds, now);
    // The time counts from the end of the pause before, so that pauses do not compound.
    if (gpuShare_ < 100) {
      gpuShareOwedMilliseconds_ += (now - command.startedMilliseconds) * (100.0 / gpuShare_ - 1.0);
      if (gpuShareOwedMilliseconds_ >= kGpuSharePauseMilliseconds) {
        pause_ = Pause{now, now + gpuShareOwedMilliseconds_, true, {}};
        for (const BatchItem &item : command.plan.items)
          pause_->lanes.push_back(item.requestId);
      }
    }
    busySinceMilliseconds_ = now;
    sweepTerminal(now);
    return true;
  }

  // A pause ends even while the weights are released, or its timer would wake the loop forever.
  if (pause_ && now >= pause_->until) {
    counters_.pausedMilliseconds += now - pause_->since;
    gpuShareOwedMilliseconds_ =
        pause_->credits ? std::max(pause_->until - now, -kGpuSharePauseMilliseconds) : 0.0;
    busySinceMilliseconds_ = now;
    pause_.reset();
  }
  if (!weightsHeld()) {
    busySinceMilliseconds_.reset();
    progressed = advanceWeights(now) || progressed;
  }
  if (!weightsHeld() || pause_) {
    sweepTerminal(now);
    return progressed;
  }
  // Before admission judges memory.
  spillLanded(false);
  const AwakeClock::time_point planning = AwakeClock::now();
  std::vector<PrefillAdmission> waitingStarts;
  // A command between its passes keeps the limits it was planned with.
  if (!passCommand_.progress())
    scheduler_.setLimits(model_.commandLimits());
  progressed = admitQueued(now, waitingStarts) || progressed;
  sweepTerminal(now);
  // Ends, as each plan sent back excludes a lane, caps its rows or converts it. A runnable lane keeps no retry time.
  // `awaiting` lanes are excluded for one more plan, of the prompts that await no image (Scheduler::passesImage).
  std::vector<uint64_t> excluded, refused, awaiting;
  for (auto &[id, active] : requests_)
    if (active.lane && active.resourceWait.pending && !resourceRetryReady(active, now))
      excluded.push_back(id);
    else if (active.lane)
      active.resourceWait.retryMilliseconds = 0.0;
  struct TickEnd final {
    Engine &engine;
    ~TickEnd() {
      for (auto &[_, active] : engine.requests_) {
        active.keptCaptures.reset();
        active.rowCap.reset();
      }
    }
  } const tickEnd{*this};
  for (;;) {
    settleEndedBetweenPasses();
    const std::vector<LaneShape> shapes = laneShapes();
    const PlanInputs in{.excluded = excluded,
                        .shapes = shapes,
                        .passes = passCommand_.progress(),
                        .waiting = waitingStarts,
                        .readMilliseconds = readTime(),
                        .now = now};
    const std::optional<BatchPlan> plan = scheduler_.next(in);
    if (!awaiting.empty() &&
        (!plan || plan->kind != WorkKind::Prefill || !scheduler_.passesImage(*plan, awaiting.front(), in))) {
      std::erase_if(excluded, [&](uint64_t id) { return std::ranges::find(awaiting, id) != awaiting.end(); });
      awaiting.clear();
      imagesAheadMilliseconds_ = 0.0;
      continue;
    }
    if (!plan) {
      if (const std::optional<double> until = scheduler_.waitsUntil(in))
        unitWait_ = UnitWait{waitEnd.wait ? waitEnd.wait->since : now, *until};
      break;
    }
    if (passCommand_.anyEnded() && !plan->pass && scheduler_.yieldsTo(plan->items.front().requestId, in)) {
      settleEnded(passCommand_.yield());
      sweepTerminal(now);
      return true;
    }
    if (imagesAheadMilliseconds_ > 0.0 && plan->kind == WorkKind::Prefill && !plan->pass) {
      const auto known = static_cast<std::ptrdiff_t>(awaiting.size());
      for (const BatchItem &item : plan->items)
        if (model_.awaitsImages(item))
          awaiting.push_back(item.requestId);
      excluded.insert(excluded.end(), awaiting.begin() + known, awaiting.end());
      if (awaiting.begin() + known != awaiting.end())
        continue;
    }
    if (plan->kind == WorkKind::Prefill && !plan->pass)
      if (std::unique_ptr<ModelBatchTicket> images =
              model_.encodeImages(plan->items, config_.scheduling.decodeGapMilliseconds, completionNotifier_)) {
        const BatchPlan unit{.kind = WorkKind::Prefill, .items = plan->items, .images = true};
        scheduler_.commit(unit, {.excluded = excluded, .passes = passCommand_.progress()});
        pending_ = Pending{unit, {}, std::move(images), busySinceMilliseconds_.value_or(now)};
        return true;
      }
    // The command is abandoned only once the plan runs, and goes on while the plan waits for memory.
    const bool supersedes = scheduler_.abandonsPasses(*plan, in);
    passOver(*plan, excluded);
    std::vector<ModelBatchItem> items;
    std::vector<std::vector<LaneCapture>> captures;
    const size_t planned = excluded.size();
    const Prepared prepared = prepare(*plan, items, captures, excluded, supersedes, now);
    switch (prepared) {
    case Prepared::Runnable: {
      if (supersedes)
        settleEnded(passCommand_.yield(true));
      tickHosts_.add(static_cast<uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(AwakeClock::now() - planning).count()));
      std::unique_ptr<ModelBatchTicket> ticket =
          model_.submit(*plan, items, completionNotifier_);
      if (!ticket) {
        throw std::logic_error("model returned an empty command ticket");
      }
      // Lanes waiting for memory on its way back may join the command later; refused ones wait for its end.
      std::vector<uint64_t> waiting;
      for (const uint64_t id : excluded)
        if (std::ranges::find(refused, id) == refused.end())
          waiting.push_back(id);
      scheduler_.commit(*plan, {.excluded = waiting, .passes = passCommand_.progress()});
      if (plan->passes > 1 && !plan->pass)
        passCommand_.start(*plan, std::move(items), captures);
      // Initial selection reads only the last prompt row.
      if (plan->decodeStage != DecodeStage::ApplyInitialMask) {
        for (const BatchItem &item : plan->items) {
          Request &lane = request(item.requestId);
          lane.deduplicatedKvTokens += lane.unreadDeduplicatedKvTokens;
          counters_.deduplicatedKvTokens += std::exchange(lane.unreadDeduplicatedKvTokens, 0);
        }
      }
      pending_ = Pending{*plan, std::move(captures), std::move(ticket), busySinceMilliseconds_.value_or(now)};
      return true;
    }
    case Prepared::Yielded:
      sweepTerminal(now);
      return true;
    case Prepared::Waiting:
      for (const BatchItem &item : plan->items)
        excluded.push_back(item.requestId);
      continue;
    case Prepared::Replan:
      refused.insert(refused.end(), excluded.begin() + static_cast<std::ptrdiff_t>(planned), excluded.end());
      ++counters_.replans;
      continue;
    }
  }
  if (!progressed) {
    busySinceMilliseconds_.reset();
    if (gpuShareOwedMilliseconds_ > 0.0)
      pause_ = Pause{now, now + gpuShareOwedMilliseconds_, false, {}};
    gpuShareOwedMilliseconds_ = 0.0;
  }
  return progressed || (idle() && !pause_ && model_.readIdle());
}

bool Engine::drainingForRecovery() const {
  return drainEndMilliseconds_ > 0.0 &&
         std::any_of(requests_.begin(), requests_.end(),
                     [](const auto &entry) {
                       return entry.second.lane.has_value();
                     }) &&
         (allocationFailed_ || !governor().admits(ClaimClass::Growth));
}

std::optional<RequestPriority> Engine::suspendedTier() const {
  std::optional<RequestPriority> tier;
  for (const auto &[id, active] : requests_) {
    if (!active.finalized && scheduler_.suspended(id) && (!tier || active.request.priority < *tier))
      tier = active.request.priority;
  }
  return tier;
}

bool Engine::admissionTries(const Request &active, std::optional<RequestPriority> tier,
                            bool draining) const {
  if (!tier)
    return !draining;
  return active.request.priority < *tier || (scheduler_.suspended(active.request.id) && !draining);
}

bool Engine::belowRunnable(const Request &active) const {
  const std::optional<RequestPriority> runnable = scheduler_.highestRunnablePriority();
  return runnable && scheduler_.priority(active.request.id) > *runnable;
}

void Engine::holds(double now) noexcept {
  for (auto &[_, active] : requests_) {
    if (active.finalized || active.firstTokenSent)
      continue;
    if (active.heldSince && active.heldBy != TtftPart::Rest)
      active.held[static_cast<size_t>(active.heldBy)] += now - *active.heldSince;
    active.heldSince = now;
  }
}

TtftPart Engine::holderOf(const Request &active) const {
  if (inFlight(active.request.id) && pending_->plan.kind == WorkKind::Prefill)
    return TtftPart::OwnPrefill;
  if (active.claim.id) {
    const ClaimState &claim = governor().ledger().claim(active.claim.id);
    if (claim.waiting || claim.hostRefusedWaiting)
      return TtftPart::ClaimWait;
  }
  if (pending_)
    return pending_->plan.kind == WorkKind::Decode ? TtftPart::Decode : TtftPart::OtherPrefill;
  return unitWait_ ? TtftPart::UnitWait : TtftPart::Rest;
}

void Engine::firstTokens(Request &active) {
  if (std::exchange(active.firstTokenSent, true))
    return;
  events_.firstTokenParts(active.request.id, active.held);
}

void Engine::decodeGap(Request &active, const model::CommandSample &sample, double now) {
  Request::GapSince &since = active.gapSince;
  if (sample.work.weightReadBytes || sample.work.spilledKvReadBytes)
    since.ssdRead = true;
  const uint64_t releases = governor().ledger().poolReleases();
  if (active.lastTokenMilliseconds && now - *active.lastTokenMilliseconds > config_.scheduling.decodeGapMilliseconds) {
    const GapCause cause = since.prefillMilliseconds > 0.0   ? GapCause::PrefillUnit
                           : since.claimWaited               ? GapCause::ClaimWait
                           : since.ssdRead                   ? GapCause::SsdRead
                           : releases != since.poolReleases  ? GapCause::PoolRelease
                           : counters_.replans != since.replans ? GapCause::Replan
                                                                : GapCause::Other;
    DecodeGapCausesSnapshot &causes = counters_.decodeGapCauses;
    ++causes.gaps[static_cast<size_t>(cause)];
    causes.milliseconds[static_cast<size_t>(cause)] += now - *active.lastTokenMilliseconds;
    if (cause == GapCause::PrefillUnit) {
      causes.prefillMilliseconds += since.prefillMilliseconds;
    }
  }
  active.lastTokenMilliseconds = now;
  since = {.poolReleases = releases, .replans = counters_.replans};
}

std::optional<double> Engine::nextWakeupMilliseconds() const {
  std::optional<double> result;
  const auto by = [&](double time) { result = std::min(result.value_or(time), time); };
  // While weights are written a tick only ends expired requests.
  const bool writing = weightsWriting();
  const bool draining = drainingForRecovery();
  if (!writing) {
    if (pending_)
      by(nextHealthCheckMilliseconds_);
    if (draining)
      by(drainEndMilliseconds_);
    if (unitWait_)
      by(unitWait_->until);
    if (pause_)
      by(pause_->until);
  }
  // A retry time that neither a lane nor admission would act on must not wake the loop: a completion will.
  const std::optional<RequestPriority> tier = suspendedTier();
  for (const auto &[_, active] : requests_) {
    if (active.finalized || active.pendingEnd)
      continue;
    by(active.request.deadlineMilliseconds);
    if (writing)
      continue;
    if (active.maskRequestedMilliseconds)
      by(*active.maskRequestedMilliseconds + kMaskWaitMilliseconds);
    by(resourceDeadline(active));
    if (pending_ || !(active.lane || admissionTries(active, tier, draining)) ||
        active.resourceWait.retryMilliseconds <= 0.0)
      continue;
    const double wakeup = active.resourceWait.epoch == resourceEpoch_ ? active.resourceWait.retryMilliseconds : 0.0;
    by(pause_ ? std::max(wakeup, pause_->until) : wakeup);
  }
  return result;
}

EngineSnapshot Engine::snapshot() const {
  EngineSnapshot result = counters_;
  result.maximumContextTokens = config_.maxContext;
  result.scheduler = scheduler_.snapshot();
  result.resources = cache_.snapshot();
  result.writeBehind = writeBehind_.snapshot();
  result.tickHostMilliseconds = tickHosts_.snapshot();
  result.gpuSharePercent = gpuShare_;
  for (const auto &[id, active] : requests_) {
    if (active.finalized)
      continue;
    const Phase phase = scheduler_.phase(id);
    result.activeRequests.push_back(
        {.id = id,
         .phase = phase,
         .priority = active.request.priority,
         .scheduledPriority = scheduler_.priority(id),
         .promptTokens = active.promptTokens,
         .promptProcessed =
             std::min(scheduler_.promptProcessed(id), active.promptTokens),
         .generatedTokens = generatedTokens(active),
         .maxNewTokens = active.request.maxNewTokens,
         .kvMode = active.kvMode});
  }
  std::ranges::sort(result.activeRequests, {}, &ActiveRequestSnapshot::id);
  return result;
}

uint32_t Engine::cachedTokens(Request &active, bool refresh) {
  if (!active.admissionProbe)
    active.admissionProbe = cache_.probe(active.exactTokens, promptIdentity(active.request));
  else if (refresh)
    cache_.refresh(*active.admissionProbe, active.exactTokens, promptIdentity(active.request));
  return active.admissionProbe->cachedTokens();
}

bool Engine::readAheadOfStarts() {
  model::PromptReads *const reads = model_.promptReads();
  if (!reads)
    return false;
  std::vector<uint64_t> order = scheduler_.admissionOrder();
  order.resize(std::min<size_t>(order.size(), model_.commandLimits().lanes));
  uint64_t room = reads->tokensAhead();
  for (const uint64_t id : order) {
    Request &active = request(id);
    if (scheduler_.suspended(id))
      continue;
    const uint32_t from = cachedTokens(active, false);
    const uint64_t tokens =
        std::min<uint64_t>(active.exactTokens.size() - from, model::ExecutionLimits::prefillTokenBudget);
    if (tokens > room)
      return false;
    room -= tokens;
    if (std::exchange(active.readAhead, true))
      continue;
    reads->start(active.exactTokens, from);
    return true;
  }
  return false;
}

std::function<double(uint64_t, uint32_t)> Engine::readTime() {
  model::PromptReads *const reads = model_.promptReads();
  if (!reads)
    return {};
  return [this, reads](uint64_t id, uint32_t from) { return reads->milliseconds(request(id).exactTokens, from); };
}

bool Engine::admitQueued(double now, std::vector<PrefillAdmission> &waiting) {
  refreshBeforeExchange_ = true;
  const std::optional<RequestPriority> tier = suspendedTier();
  if (!tier)
    drainEndMilliseconds_ = 0.0;
  const bool draining = drainingForRecovery();
  const std::vector<uint64_t> order = scheduler_.admissionOrder();
  for (auto &[_, active] : requests_)
    active.heldBehind.reset();
  const auto queue = [&](uint64_t id) {
    deferWait(request(id));
    scheduler_.deferAdmission(id);
  };
  const auto resident = static_cast<size_t>(std::count_if(
      requests_.begin(), requests_.end(), [](const auto &entry) { return entry.second.lane.has_value(); }));
  const bool lanesFull = resident >= model_.commandLimits().lanes;
  const auto waitForLane = [&](uint64_t id, Request &active) {
    scheduler_.waitForResources(id);
    deferResourceRetry(active, now, {}, StateFailure::ConcurrencyLimit);
  };
  const auto encoding = std::ranges::find_if(
      requests_, [&](const auto &entry) { return entry.second.lane && model_.encodesImage(entry.first); });
  if (encoding == requests_.end())
    imagesAheadMilliseconds_ = std::max(0.0, imagesAheadMilliseconds_);
  std::vector<PrefillAdmission> candidates;
  for (const uint64_t id : order) {
    Request &active = request(id);
    if (active.restore || !active.pixelsAwaited.empty() || scheduler_.suspended(id) ||
        !admissionTries(active, tier, draining))
      continue;
    const bool ready = resourceRetryReady(active, now);
    if (!ready && !active.refusedResources)
      continue;
    // A larger image of its own would make one encoded in part begin anew.
    const bool waitsForImage = encoding != requests_.end() && !active.request.images.empty() &&
                               active.request.images.back().end() > cachedTokens(active, false) &&
                               scheduler_.priority(id) >= scheduler_.priority(encoding->first);
    if (waitsForImage || belowRunnable(active)) {
      queue(id);
      continue;
    }
    if (!ready) {
      candidates.push_back({id, cachedTokens(active, false)});
      continue;
    }
    const uint32_t cached = cachedTokens(active, true);
    if (pendingSharedPrefill(active, cached)) {
      // Waiting for the prefix takes no lane: a lane suspended for it would resume and replay for nothing.
      if (lanesFull) {
        waitForLane(id, active);
      } else {
        deferWait(active);
        scheduler_.waitForPrefix(id);
      }
      continue;
    }
    candidates.push_back({id, cached});
  }
  // Starts that can take no lane must not lead those that can.
  const Request *const yielding = lanesFull ? laneToYield() : nullptr;
  // A lane is judged at the priority its turn was scheduled at, but at its original one after a memory refusal.
  const auto takesLane = [&](const Request &start) {
    if (!yielding || yielding->request.priority <= start.request.priority)
      return false;
    const uint64_t id = yielding->request.id;
    const RequestPriority turn = passCommand_.holds(id) ? passCommand_.progress()->priority : scheduler_.priority(id);
    return turn > start.request.priority || (passCommand_.holds(id) && passCommand_.anyEnded());
  };
  const auto takesNone = [&](const PrefillAdmission &candidate) {
    return !takesLane(request(candidate.requestId));
  };
  if (yielding && !std::ranges::all_of(candidates, takesNone))
    std::erase_if(candidates, takesNone);
  std::vector<uint64_t> wanted;
  if (!candidates.empty()) {
    const std::vector<LaneShape> shapes = laneShapes(candidates);
    std::vector<PrefillAdmission> restoring;
    for (const auto &[id, active] : requests_)
      if (active.restore && !scheduler_.suspended(id))
        restoring.push_back({id, active.restore->lookup.resumeBoundary()});
    wanted = scheduler_.prefillAdmissionOrder(
        candidates, {.shapes = shapes, .passes = passCommand_.progress(), .restoring = restoring});
  }
  bool startWaits = false;
  waiting.clear();
  for (const PrefillAdmission &candidate : candidates)
    if (std::ranges::find(wanted, candidate.requestId) == wanted.end()) {
      queue(candidate.requestId);
      startWaits = true;
      if (resident + wanted.size() < model_.commandLimits().lanes || takesLane(request(candidate.requestId)))
        waiting.push_back(candidate);
    }
  // A refused start holds back later ones of no higher own priority, so that freed memory reaches it first.
  std::optional<uint64_t> refused;
  std::optional<uint64_t> refusedQuota;
  // Of two refused starts, keep the one of higher priority: it holds back more.
  const auto holder = [&](std::optional<uint64_t> by, const Request &active) {
    return by && request(*by).request.priority <= active.request.priority ? by : std::nullopt;
  };
  bool progressed = false;
  for (const uint64_t id : wanted) {
    Request &active = request(id);
    // Starts before it in this pass may have taken room.
    active.placement = placement(active);
    std::optional<uint64_t> behind = holder(refused, active);
    if (!behind && holder(refusedQuota, active) && competesForQuota(active))
      behind = refusedQuota;
    if (behind) {
      queue(id);
      active.heldBehind = behind;
      continue;
    }
    // It still holds others back when its retry succeeds, as its first work takes what was freed.
    const bool stoodRefused = active.refusedResources;
    bool quota = active.resourceWait.diskQuota;
    if (resourceRetryReady(active, now)) {
      if (lanesFull) {
        // A start waiting for its pixels cannot use a lane it preempts.
        if (takesLane(active) && !active.request.images.empty() &&
            awaitsPixels(active, cachedTokens(active, true))) {
          progressed |= active.finalized;
          continue;
        }
        if (takesLane(active) && preemptBelow(active.request.priority, now)) {
          static_cast<void>(admitQueued(now, waiting));
          return true;
        }
        waitForLane(id, active);
      } else if (admit(active, now)) {
        if (tier)
          return true;
        progressed = true;
      } else if (scheduler_.phase(id) == Phase::WaitingPrefix) {
        continue;
      } else if (active.refusedResources) {
        quota = active.resourceWait.diskQuota;
      }
    }
    if (std::optional<uint64_t> &kept = quota ? refusedQuota : refused;
        (stoodRefused || active.refusedResources) && !holder(kept, active))
      kept = id;
  }
  if (!tier)
    return progressed;
  // Suspended requests resume one at a time. A start that waits holds them back too, as it would take the lane again.
  std::optional<uint64_t> holding = refused ? refused : refusedQuota;
  for (const uint64_t id : order) {
    Request &active = request(id);
    if (!scheduler_.suspended(id) || active.restore || !active.pixelsAwaited.empty() ||
        !admissionTries(active, tier, draining))
      continue;
    if (holding || startWaits) {
      active.resourceWait.retryMilliseconds = 0.0;
      active.resourceWait.limitedFrom.reset();
      active.heldBehind = holding;
      continue;
    }
    if (resourceRetryReady(active, now) && admit(active, now))
      return true;
    if (active.refusedResources)
      holding = id;
  }
  return false;
}

uint32_t Engine::replayStateBoundary(const Request &active) noexcept {
  // A later request may not share the generation prompt.
  if (active.replayTokens == active.promptTokens)
    return promptReplayBoundary(active);
  return (active.replayTokens - 1) / KvCache::pageTokens * KvCache::pageTokens;
}

uint32_t Engine::promptReplayBoundary(const Request &active) noexcept {
  const uint32_t tail = std::max(active.request.generationPromptTokens, uint32_t{1});
  return (active.promptTokens - tail) / KvCache::pageTokens * KvCache::pageTokens;
}

uint32_t Engine::headBoundary(const Request &active) noexcept {
  return active.request.headTokens / KvCache::pageTokens * KvCache::pageTokens;
}

bool Engine::isReplayPoint(const Request &active, Request::StateBoundary boundary) noexcept {
  return !boundary.disposable && boundary.tokens == promptReplayBoundary(active);
}

bool Engine::keepsCheckpoint(const Request &active, Request::StateBoundary boundary) noexcept {
  return isReplayPoint(active, boundary) || (!boundary.disposable && boundary.tokens == headBoundary(active));
}

uint32_t Engine::sharedPrefillBoundary(const Request &left,
                                       const Request &right) {
  if (left.request.cacheSalt != right.request.cacheSalt)
    return 0;
  const auto a = std::span<const uint32_t>(left.exactTokens).first(left.promptTokens);
  const auto b = std::span<const uint32_t>(right.exactTokens).first(right.promptTokens);
  const auto end = std::mismatch(a.begin(), a.end(), b.begin(), b.end()).first;
  uint32_t boundary = std::min<uint32_t>(
      static_cast<uint32_t>(end - a.begin()),
      std::min(replayStateBoundary(left), replayStateBoundary(right)));
  boundary -= boundary % KvCache::pageTokens;
  // Blocks match only where the images starting below the boundary are the same.
  const auto startingBelow = [&](const Request &value) {
    const std::span<const ImageSpan> images = value.request.images;
    const auto end = std::partition_point(
        images.begin(), images.end(),
        [&](const ImageSpan &span) { return span.offset < boundary; });
    return std::span<const ImageSpan>(images.begin(), end);
  };
  const auto leftImages = startingBelow(left);
  const auto rightImages = startingBelow(right);
  const auto [leftUnequal, rightUnequal] =
      std::mismatch(leftImages.begin(), leftImages.end(), rightImages.begin(), rightImages.end(),
                    [](const ImageSpan &a, const ImageSpan &b) { return a.sameImage(b); });
  const uint32_t start =
      std::min(leftUnequal == leftImages.end() ? boundary : leftUnequal->offset,
               rightUnequal == rightImages.end() ? boundary : rightUnequal->offset);
  return start - start % KvCache::pageTokens;
}

bool Engine::pendingSharedPrefill(Request &active,
                                  uint32_t resumeBoundary) const {
  for (const auto &[id, peer] : requests_) {
    if (!peer.lane || peer.request.priority > active.request.priority)
      continue;
    // Siblings of a peer that restores wait for it rather than read the same state.
    if ((scheduler_.phase(id) != Phase::Prefill && !peer.restore) || peer.pendingEnd)
      continue;
    if (awaitedSharedBoundary(active, resumeBoundary, peer))
      return true;
  }
  return false;
}

uint32_t Engine::awaitedSharedBoundary(Request &waiter, uint32_t resumeBoundary,
                                       const Request &producer) {
  const auto remaining =
      std::span(producer.stateBoundaries).subspan(producer.stateBoundaryCursor);
  if (remaining.empty() || remaining.back().tokens <= resumeBoundary)
    return 0;
  const auto &[admission, shared] = waiter.sharedPrefix;
  if (admission != producer.admission)
    waiter.sharedPrefix = {producer.admission, sharedPrefillBoundary(waiter, producer)};
  const auto past =
      std::ranges::upper_bound(remaining, shared, {}, &Request::StateBoundary::tokens);
  if (past == remaining.begin() || std::prev(past)->tokens <= resumeBoundary)
    return 0;
  return std::prev(past)->tokens;
}

uint32_t Engine::awaitedBoundary(const Request &producer, uint32_t end) {
  if (producer.stateBoundaryCursor == producer.stateBoundaries.size() ||
      producer.stateBoundaries[producer.stateBoundaryCursor].tokens > end)
    return end;
  uint32_t awaited = end;
  for (auto &[id, waiter] : requests_) {
    // A request of lower priority waits for the producer's priority to be done, not for its states.
    if (waiter.lane || waiter.finalized || scheduler_.suspended(id) ||
        waiter.request.priority != producer.request.priority)
      continue;
    if (const uint32_t boundary = awaitedSharedBoundary(waiter, probedTokens(waiter), producer))
      awaited = std::min(awaited, boundary);
  }
  return awaited;
}

bool Engine::admit(Request &active, double now) {
  const bool resuming = scheduler_.suspended(active.request.id);
  ModelRequest modelRequest = active.request.modelView();
  modelRequest.prompt = active.exactTokens;
  CacheLookup lookup = cache_.lookup(modelRequest.prompt, promptIdentity(active.request),
                                     active.admissionProbe ? &*active.admissionProbe : nullptr);
  // A start earlier in this pass may have reclaimed a probed state.
  if (active.admissionProbe && active.admissionProbe->cachedTokens() != lookup.resumeBoundary())
    cache_.refresh(*active.admissionProbe, modelRequest.prompt, promptIdentity(active.request));
  if (!resuming && pendingSharedPrefill(active, lookup.resumeBoundary())) {
    deferWait(active);
    scheduler_.waitForPrefix(active.request.id);
    return false;
  }
  if (awaitsPixels(active, lookup.resumeBoundary()))
    return active.finalized;
  // A prefix or pixel wait is not an attempt, so a refusal stands until here.
  active.refusedResources = false;
  // A Resident resume keeps the output bound set at its start.
  if (!resuming || active.kvMode == KvMode::Spill)
    active.outputLimit = active.request.maxNewTokens;
  if (!resuming)
    active.kvMode = *active.placement;
  ClaimSpec spec = claimFor(active, anotherResident(active.request.id) ? ClaimClass::Start : ClaimClass::InService);
  bool commits = false;
  if (active.kvMode == KvMode::Spill) {
    switch (admitSpill(active, resuming, chainEnd(lookup), spec, now)) {
    case SpillAdmission::Commit:
      commits = true;
      break;
    case SpillAdmission::Resident:
      break;
    case SpillAdmission::Settled:
      return true;
    case SpillAdmission::Waiting:
      return false;
    }
  }
  if (!resuming && active.kvMode == KvMode::Resident)
    if (std::optional<LaneEnd> refusal = imagesRefusal(active, lookup.resumeBoundary())) {
      settle(active, std::move(*refusal));
      return true;
    }
  modelRequest.maxNewTokens = active.outputLimit;
  const auto begin = [&] {
    modelRequest.restoredTokens = lookup.resumeBoundary();
    return resuming ? model_.resume(modelRequest) : model_.begin(modelRequest);
  };
  auto state = allocate(begin, spec, Refusal::Waits);
  // The request's own lease goes last; it looks up again once it has its lane, as the state may be on disk by then.
  bool droppedLease = false;
  if (!state.admission.granted() && lookup.state && memoryDenied(state.admission) &&
      judge(state.denial, active) == Verdict::Fail) {
    if (active.kvMode == KvMode::Resident)
      if (std::optional<LaneEnd> refusal = imagesRefusal(active, 0)) {
        settle(active, std::move(*refusal));
        return true;
      }
    if (awaitsPixels(active, 0))
      return active.finalized;
    lookup = {};
    droppedLease = true;
    state = allocate(begin, spec, Refusal::Waits);
  }
  if (!state.admission.granted()) {
    if (state.admission.failure == StateFailure::MemoryPressure) {
      if (judge(state.denial, active) == Verdict::Fail) {
        settle(active, capacityExhausted(active, "request state",
                                         state.admission.allocationFailure));
        return true;
      }
      waitForResources(active, now, state.denial);
      return false;
    }
    if (state.admission.failure == StateFailure::VisionUnreadable) {
      settle(active, {LaneOutcome::VisionUnreadable, std::string(kVisionUnreadableMessage)});
      return true;
    }
    scheduler_.waitForResources(active.request.id);
    deferResourceRetry(active, now, state.denial, state.admission.failure);
    return false;
  }
  const uint64_t requestId = active.request.id;
  cache_.beginRequest(requestId, active.kvMode);
  active.lane = *state.admission.lane;
  active.admission = ++admissions_;
  if (droppedLease)
    lookup = cache_.lookup(modelRequest.prompt, promptIdentity(active.request));
  // A reclaim since admitSpill may have taken the quota or copies of the chain.
  const Cache::ChainCopies copies = commits ? cache_.chainCopies(chainEnd(lookup)) : Cache::ChainCopies{};
  if (commits && !cache_.commitSpill(requestId, spillPages(active, copies.copied), copies)) {
    vacateLane(active, resuming);
    waitForResources(active, now, {.diskQuota = true});
    return false;
  }
  const uint32_t resumeBoundary = lookup.resumeBoundary();
  active.diskRestoredTokens = cache_.diskOnlyTokens(chainEnd(lookup));
  Allocation<TokenAdmission> kv;
  uint64_t workEnd = uint64_t{resumeBoundary} + 1;
  if (resuming && active.kvMode == KvMode::Resident) {
    workEnd = active.resumeKvTargetTokens;
    // A window's units leave as the replay passes them, so whole blocks for all of it may not fit where the lane does.
    if (cache_.windowPolicy())
      workEnd = std::min<uint64_t>(workEnd, uint64_t{resumeBoundary} + model_.commandLimits().commandRows);
  }
  if (lookup.state)
    kv = allocate([&] { return cache_.restoreRequest(requestId, lookup, heldPages(active), workEnd); },
                  spec, Refusal::Waits);
  const bool restoring =
      lookup.state && (!lookup.state->state()->residentBytes() ||
                       cache_.kvRestoreStatus(requestId) == KvRestoreStatus::Pending);
  if (kv.admission.granted() && (resuming || restoring)) {
    // Pages past the restored chain must come cleared: the replay's chunks may end inside any of them.
    kv = allocate([&] { return cache_.ensureTokens(requestId, workEnd, resumeBoundary, heldPages(active)); },
                  spec, Refusal::Waits);
  }
  if (!kv.admission.granted()) {
    vacateLane(active, resuming);
    const Verdict verdict = judge(kv.denial, active);
    if (verdict == Verdict::Fail && !restoring) {
      settle(active, capacityExhausted(active, "KV target", kv.admission.allocationFailure,
                                       pageShortfall(kv.admission)));
      return true;
    }
    waitForResources(active, now, kv.denial);
    return false;
  }
  active.resourceWait = {};
  governor().ledger().setWaiting(active.claim.id, false);
  for (ImageSpan &span : active.request.images)
    span.pixelsOmitted = true;
  std::vector<uint8_t>().swap(active.request.imagePixels);
  DraftContextPlan draft = configureDraftStatePlan(active, lookup);
  std::unique_ptr<StateRestore> transfer;
  if (lookup.state) {
    transfer = model_.beginRestore(requestId, resumeBoundary, lookup.state->state(),
                                   draft.restoresDraftState,
                                   completionNotifier_);
  }
  if (transfer || cache_.kvRestoreStatus(requestId) == KvRestoreStatus::Pending) {
    active.restore.emplace(Request::Restore{
        std::move(lookup), std::move(draft), std::move(transfer)});
    return true;
  }
  completeAdmission(active, lookup, std::move(draft));
  return true;
}

void Engine::completeAdmission(Request &active, CacheLookup &lookup,
                                DraftContextPlan draft) {
  const bool resuming = scheduler_.suspended(active.request.id);
  active.admissionProbe.reset();
  active.sharedPrefix = {};
  const uint32_t resumeBoundary = lookup.resumeBoundary();
  // A resume that restores more than it published reads blocks another request computed.
  if (resuming && resumeBoundary > active.publishedTokens)
    active.unreadDeduplicatedKvTokens += resumeBoundary - active.publishedTokens;
  active.publishedTokens = std::max(active.publishedTokens, resumeBoundary);
  if (resuming)
    scheduler_.resumeFromResources(active.request.id, resumeBoundary, active.replayTokens);
  active.latestCheckpoint = {};
  active.branchPoint = 0;
  active.unprovenState.reset();
  // A resume passes through its own reply, so only a start shows this.
  if (!resuming) {
    active.rendersReplies = lookup.rendersReply;
    cache_.retireSpares(active.request.id);
  }
  if (lookup.state) {
    const uint64_t restored = lookup.state->kvBlock();
    active.unprovenState = restored;
    active.latestCheckpoint = cache_.checkpointState(restored);
    active.latestCheckpointTail = false;
    active.branchPoint = cache_.branchPointOf(restored);
    // A restored checkpoint where the prompt leaves cached history too near for a junction of its own stays as that
    // junction, and retires the one the conversation kept before. A reply's state serves only until a prompt passes it.
    if (!resuming && active.latestCheckpoint && lookup.junctionBoundary &&
        lookup.junctionBoundary < uint64_t{resumeBoundary} + kMinimumJunctionGain &&
        resumeBoundary != promptReplayBoundary(active) && !cache_.heldReply(restored)) {
      if (active.branchPoint && active.branchPoint != restored)
        cache_.retireBranchPoint(active.branchPoint);
      static_cast<void>(cache_.reuseStoredState(restored));
      cache_.markBranchPoint(restored);
      active.branchPoint = restored;
      active.latestCheckpoint = {};
    }
    // A restored replay point already is the ordinary state the lane needs.
    if (resumeBoundary == promptReplayBoundary(active)) {
      if (active.latestCheckpoint) {
        if (cache_.reuseStoredState(active.latestCheckpoint.kvBlock))
          ++counters_.deduplicatedStatePublications;
        active.latestCheckpoint = {};
      }
      active.replayPoint = cache_.useState(lookup.state->kvBlock());
    }
  }
  model_.setDraftContextPlan(active.request.id, std::move(draft));
  if (!active.boundCounted && active.outputLimit < active.request.maxNewTokens) {
    active.boundCounted = true;
    ++counters_.spill.bounded;
    counters_.spill.convertedBounded += active.converted;
  }
  if (resuming) {
    active.resumeKvTargetTokens = 0;
    ++counters_.resourceResumptions;
    return;
  }
  scheduler_.resourcesReady(active.request.id, resumeBoundary);
  cache_.recordLookup(lookup);
  const StateSource source = !lookup.state ? StateSource::None
                             : lookup.state->state()->residentBytes() ? StateSource::Memory
                                                                       : StateSource::Disk;
  const auto [reuseEnd, reuseEndTokens] = endOfReuse(lookup, std::exchange(active.failedRestoreTokens, 0));
  events_.started(active.request.id,
                  {resumeBoundary, lookup.kvBoundary, source, lookup.lostState, reuseEnd, reuseEndTokens},
                  *active.lane);
  if (active.request.returnProgress) {
    active.reportedPromptTokens = resumeBoundary;
    events_.promptProgress(active.request.id, resumeBoundary);
  }
  if (resumeBoundary) {
    ++counters_.cacheHits;
    counters_.reusedTokens += resumeBoundary;
    counters_.reusedDiskTokens += std::min(active.diskRestoredTokens, resumeBoundary);
  } else {
    ++counters_.coldMisses;
  }
  counters_.promptTokens += active.exactTokens.size();
  ++counters_.reuseEnds[static_cast<size_t>(reuseEnd)];
  if (config_.spill.capable)
    ++(active.kvMode == KvMode::Spill ? counters_.spill.spill : counters_.spill.resident);
}

bool Engine::pollRestores() {
  bool progressed = false;
  for (auto &[id, active] : requests_) {
    if (!active.restore) continue;
    StateRestore *ticket = active.restore->ticket.get();
    // The state's read must drain before its lane is reused.
    if (ticket && !ticket->ready()) continue;
    const KvRestoreStatus kv = cache_.kvRestoreStatus(id);
    if (!active.pendingEnd && kv == KvRestoreStatus::Pending) continue;
    // The claim of the state's RAM copy may take units, so it waits for the command in flight to end.
    if (ticket && pending_ && !active.pendingEnd) continue;
    auto restore = std::move(*active.restore);
    active.restore.reset();
    progressed = true;
    if (active.pendingEnd) {
      restore.ticket.reset();
      restore.lookup = {};
      settle(active, *std::exchange(active.pendingEnd, std::nullopt));
      continue;
    }
    const bool stateRestored = !restore.ticket || restore.ticket->finish();
    if (stateRestored && kv == KvRestoreStatus::None) {
      if (restore.ticket)
        cache_.promoteState(restore.lookup, [&] { return promotedCopy(active, *restore.ticket); }, id);
      completeAdmission(active, restore.lookup, std::move(restore.draft));
      continue;
    }
    if (!stateRestored) {
      cache_.discardState(restore.lookup.state->kvBlock(),
                          restore.lookup.state->state().get());
    }
    active.failedRestoreTokens = std::max(active.failedRestoreTokens, restore.lookup.resumeBoundary());
    restore.ticket.reset();
    restore.lookup = {};
    vacateLane(active, scheduler_.suspended(id));
    signalResourceProgress();
    scheduler_.waitForResources(id);
  }
  return progressed;
}

std::shared_ptr<const CompositeState> Engine::promotedCopy(Request &active, StateRestore &restore) {
  ClaimSpec spec = claimFor(active, ClaimClass::Optional);
  spec.timing = NeedTiming::Immediate;
  std::shared_ptr<const CompositeState> state;
  static_cast<void>(allocate(
      [&] {
        state = restore.snapshot();
        return StateBuffers{.ok = state != nullptr};
      },
      spec, Refusal::Settled));
  return state;
}

DraftContextPlan Engine::configureDraftStatePlan(Request &active, const CacheLookup &lookup) {
  if (!active.stateBoundaries.empty() || active.stateBoundaryCursor != 0) {
    throw std::logic_error("request already has a composite-state plan");
  }
  const uint32_t stateBoundary = lookup.resumeBoundary(), junctionBoundary = lookup.junctionBoundary;
  const uint32_t latestReplayBoundary = replayStateBoundary(active);
  // Planned before prefill, as arbitrary chunk ends do not carry a complete draft state.
  for (const uint32_t checkpoint : plannedCheckpoints(
           stateBoundary, latestReplayBoundary, config_.prefillCheckpointTokens)) {
    addStateBoundary(active, stateBoundary, checkpoint, true, true);
  }
  if (junctionBoundary >= stateBoundary + kMinimumJunctionGain)
    addStateBoundary(active, stateBoundary, junctionBoundary, false, true);
  if (const uint32_t head = headBoundary(active); head > stateBoundary)
    addStateBoundary(active, stateBoundary, head, false, true);
  addStateBoundary(active, stateBoundary, latestReplayBoundary,
                   latestReplayBoundary != promptReplayBoundary(active), true);
  // A resumed lane that lost its prompt's replay point rebuilds it for the conversation's next turn.
  addStateBoundary(active, stateBoundary, promptReplayBoundary(active), false, true);

  static_cast<void>(addSharedPrefillBoundaries(active, stateBoundary, true));
  addTailCheckpoint(active, lookup);
  return pendingDraftStatePlan(active, stateBoundary);
}

void Engine::addTailCheckpoint(Request &active, const CacheLookup &lookup) {
  // None for a lane that resumes past its prompt: under that memory pressure it would take one more state's buffers.
  const uint32_t replay = promptReplayBoundary(active);
  if (!config_.prefillCheckpointTokens || replay <= kTrimmedTailTokens || replayStateBoundary(active) != replay)
    return;
  const uint32_t tail = replay - kTrimmedTailTokens;
  auto &plan = active.stateBoundaries;
  const auto next = std::ranges::lower_bound(plan, tail, {}, &Request::StateBoundary::tokens);
  // A junction nearer the replay point would retire it at once.
  if (next != plan.end() && next->tokens < replay)
    return;
  constexpr uint32_t chunk = model::ExecutionLimits::prefillTokenBudget;
  const uint32_t resumed = lookup.resumeBoundary();
  const uint32_t before = next != plan.begin() ? std::prev(next)->tokens : resumed;
  if (tail < uint64_t{before} + chunk)
    return;
  plan.insert(next, {.tokens = tail, .disposable = true, .tail = true});
  if (before != resumed || !lookup.state)
    return;
  // A turn that rewrote the one before resumes off the checkpoint grid, from a branch point or a tail, which no reply
  // published. Without another checkpoint, it keeps the grid point within a chunk of there for a next turn that trims
  // below its tail.
  const uint64_t restored = lookup.state->kvBlock();
  const uint64_t grid = (uint64_t{resumed} / config_.prefillCheckpointTokens + 1) * config_.prefillCheckpointTokens;
  if (grid + chunk <= tail && (cache_.branchPointOf(restored) == restored ||
                               (cache_.checkpointState(restored) && !cache_.heldReply(restored))))
    addStateBoundary(active, resumed, static_cast<uint32_t>(grid), true, true);
}

bool Engine::addStateBoundary(Request &active, uint32_t after, uint32_t tokens,
                              bool disposable, bool completeAfter) {
  if (tokens <= after || tokens > replayStateBoundary(active))
    return false;
  const auto remaining = active.stateBoundaries.begin() + active.stateBoundaryCursor;
  const auto found = std::lower_bound(
      remaining, active.stateBoundaries.end(), tokens,
      [](const Request::StateBoundary &point, uint32_t value) {
        return point.tokens < value;
      });
  if (found != active.stateBoundaries.end() && found->tokens == tokens) {
    found->disposable = found->disposable && disposable;
    found->tail = found->tail && found->disposable;
    return false;
  }
  // Too close to `after` for a whole draft window, with no complete draft state there to extend.
  if (!completeAfter && found == remaining &&
      tokens - after < model::ExecutionLimits::draftContextTokens)
    return false;
  active.stateBoundaries.insert(found, {tokens, disposable});
  return true;
}

bool Engine::addSharedPrefillBoundaries(Request &active, uint32_t after, bool completeAfter) {
  active.peersThrough = counters_.submitted;
  bool changed = false;
  for (const auto &[id, peer] : requests_) {
    if (id == active.request.id || peer.lane || scheduler_.suspended(id) || peer.finalized ||
        peer.request.priority < active.request.priority)
      continue;
    changed = addStateBoundary(active, after, sharedPrefillBoundary(active, peer), false,
                               completeAfter) ||
              changed;
  }
  return changed;
}

DraftContextPlan Engine::pendingDraftStatePlan(const Request &active,
                                               uint32_t stateBoundary) const {
  std::vector<uint32_t> boundaries;
  boundaries.reserve(active.stateBoundaries.size() - active.stateBoundaryCursor);
  for (size_t i = active.stateBoundaryCursor; i < active.stateBoundaries.size(); ++i)
    boundaries.push_back(active.stateBoundaries[i].tokens);
  return planDraftContext(stateBoundary, active.replayTokens, boundaries);
}

void Engine::discardPendingStateBoundaries(Request &active) noexcept {
  active.stateBoundaries.clear();
  active.stateBoundaryCursor = 0;
}

bool Engine::checkpointShared(const Request &active) const {
  const StateCheckpoint point = active.latestCheckpoint;
  return point && std::any_of(requests_.begin(), requests_.end(), [&](const auto &entry) {
           const auto &peer = entry.second;
           return &peer != &active && !peer.finalized && peer.latestCheckpoint == point;
         });
}

bool Engine::checkpointReclaimable(const Request &active) const {
  const StateCheckpoint point = active.latestCheckpoint;
  return point && cache_.checkpointState(point.kvBlock) == point && !cache_.checkpointPinned(point);
}

bool Engine::checkpointPinned(const Request &active) const {
  return !checkpointShared(active) && cache_.checkpointPinned(active.latestCheckpoint);
}

bool Engine::retireCheckpoint(Request &active) {
  // A lane's own replacement must not retire the recovery point of a peer.
  if (!checkpointShared(active) && !cache_.retireCheckpointState(active.latestCheckpoint))
    return false;
  active.latestCheckpoint = {};
  return true;
}

void Engine::publishCommittedBlocks(Request &active, uint32_t committedTokens) {
  const uint32_t replyBlock = kv::pagesOf(active.promptTokens);
  // Sharing an Index page also makes a Resident lane need the readers of spilled KV.
  const uint64_t id = active.request.id;
  uint64_t reads = 0;
  if (config_.spill.capable && active.kvMode == KvMode::Resident && !cache_.holdsIndexPages(id)) {
    if (committedTokens < active.promptTokens)
      reads = model_.stagingShortfall(id, replyBlock);
    if (active.outputLimit > 1)
      reads = std::max(reads, model_.hotFloorShortfall(std::span(&id, 1)));
  }
  // A replay owns only the complete pages published before suspension.
  const uint32_t replayed = std::min(committedTokens, active.publishedTokens);
  cache_.publishCommittedBlocks(id, active.exactTokens, replayed, promptIdentity(active.request), reads);
  active.unreadDeduplicatedKvTokens += cache_.publishCommittedBlocks(
      id, active.exactTokens, committedTokens, promptIdentity(active.request), reads);
  // A block shared with the prompt does not show that a reply was rendered back.
  cache_.noteReply(active.request.id, std::max(active.publishedTokens / KvCache::pageTokens, replyBlock));
  cache_.noteReplyStart(active.request.id, active.promptTokens);
  const uint32_t published = committedTokens / KvCache::pageTokens * KvCache::pageTokens;
  active.publishedTokens = std::max(active.publishedTokens, published);
}

void Engine::publishReachedStateBoundaries(
    Request &active, uint32_t promptProcessed, std::span<const LaneCapture> captures,
    std::span<const std::shared_ptr<const CompositeState>> states, double now) {
  bool checkPeers = active.peersThrough != counters_.submitted;
  // The lane's draft state is complete at its progress only when the command ended at a boundary.
  bool endedAtBoundary = false;
  size_t captured = 0;
  while (active.stateBoundaryCursor < active.stateBoundaries.size() &&
         active.stateBoundaries[active.stateBoundaryCursor].tokens <=
             promptProcessed) {
    const Request::StateBoundary objective =
        active.stateBoundaries[active.stateBoundaryCursor++];
    std::shared_ptr<const CompositeState> state;
    bool recycled = false;
    bool fromLane = false;
    if (captured < captures.size() && captures[captured].tokens == objective.tokens) {
      recycled = captures[captured].recycled;
      fromLane = captures[captured].fromLane;
      if (!fromLane)
        state = states[captured];
      ++captured;
      if (objective.tokens != promptProcessed)
        ++counters_.stateCaptures;
    } else if (objective.tokens != promptProcessed) {
      // Only a disposable checkpoint may be passed without a capture.
      if (!objective.disposable)
        throw std::logic_error("prefill passed a state boundary it did not capture");
      continue;
    }
    checkPeers = true;
    endedAtBoundary = objective.tokens == promptProcessed;
    publishStateBoundary(active, objective, std::move(state), recycled, fromLane, now);
  }
  if (captured != captures.size())
    throw std::logic_error("prefill captured a state boundary it did not reach");
  if (checkPeers && addSharedPrefillBoundaries(active, promptProcessed, endedAtBoundary))
    model_.setDraftContextPlan(
        active.request.id, pendingDraftStatePlan(active, promptProcessed));
  if (active.stateBoundaryCursor == active.stateBoundaries.size())
    discardPendingStateBoundaries(active);
}

bool Engine::publishStateBoundary(Request &active, Request::StateBoundary objective,
                                  std::shared_ptr<const CompositeState> state, bool recycled,
                                  bool fromLane, double now) {
  const bool checkpoint = objective.disposable;
  const bool replay = isReplayPoint(active, objective);
  const bool takesCheckpoint = keepsCheckpoint(active, objective);
  const bool keeps = takesCheckpoint || objective.tail;
  uint64_t &failures = checkpoint ? counters_.checkpointPublicationFailures
                       : replay   ? counters_.replayStatePublicationFailures
                                  : counters_.junctionMaterializationFailures;
  uint64_t &publications = checkpoint ? counters_.checkpointPublications
                           : replay   ? counters_.replayStatePublications
                                      : counters_.junctionMaterializations;
  const uint64_t block = cache_.blockAt(active.request.id, objective.tokens);
  // A windowed layout's state restores only through its tail's window units.
  const Cache::TailHold tail(cache_, block, active.request.id);
  if (!tail) {
    ++failures;
    return false;
  }
  // So that the ways below make room as work in use.
  if (replay)
    active.replayPoint = cache_.useState(block);
  if (cache_.reuseCompositeState(block, checkpoint)) {
    ++counters_.deduplicatedStatePublications;
  } else {
    // A restore lease on the checkpoint before it stops a rolling one, not the tail, which keeps that one.
    if (checkpoint && !keeps && checkpointPinned(active)) {
      ++failures;
      return false;
    }
    // The replay point and the head's state take the checkpoint's buffers only when refused their own.
    if (fromLane) {
      // A write in flight keeps its source's buffers.
      const uint64_t held = active.latestCheckpoint.kvBlock;
      const bool gives = cache_.stateResident(held) && !cache_.stateWriting(held);
      if (!keeps && gives)
        static_cast<void>(retireCheckpoint(active));
      // While the ledger serves tails, the tail gives its buffers only once the ledger has freed nothing for a tail's
      // claim, as in reserveCaptures: the next turn may resume there. That claim takes no lane's recovery point, nor
      // what a waiting prompt restores or nothing else brings back.
      const bool tailLast = takesCheckpoint && gives && active.latestCheckpointTail && !checkpointShared(active) &&
                            ledgerServesTails();
      // A replay point first lets the ledger take a cheaper idle state.
      bool spared = false;
      const auto attempt = [&] {
        state = model_.snapshot(active.request.id);
        // Refused beside a spare, the claim drops that and tries again.
        if (!state && takesCheckpoint && gives && !tailLast && active.latestCheckpoint && !checkpointShared(active) &&
            !cache_.holdsSpare()) {
          const Need refusal = governor().need(active.claim.id);
          spared = !spared && replay && refusal.bytes && !refusal.hostRefused && uncontended(active.request.id) &&
                   cache_.cheaperIdlePoint(active.request.id, active.latestCheckpoint.kvBlock);
          if (!spared && retireCheckpoint(active))
            state = model_.snapshot(active.request.id);
        }
        return StateBuffers{.ok = state != nullptr};
      };
      const ClaimSpec claim = stateClaim(active, objective, false);
      if (tailLast) {
        const ClaimSpec beside = stateClaim(active, {.disposable = true, .tail = true}, false);
        recycled = allocate(attempt, beside, Refusal::SettledOnce).freed && state;
        if (!state) {
          const std::vector<CompositeStateLease> pins = pinRecoveryPoints();
          recycled = allocate(attempt, beside, Refusal::Settled).freed && state;
        }
      } else {
        // A tail refused in reserveCaptures only tries again.
        recycled = allocate(attempt, claim, objective.tail ? Refusal::SettledOnce : Refusal::Settled).freed && state;
      }
      if (!state && (spared || (tailLast && retireCheckpoint(active))))
        static_cast<void>(allocate(attempt, claim, Refusal::SettledOnce));
    }
    if (state) {
      cache_.publishCompositeState(block, std::move(state), checkpoint, active.request.id);
      ++publications;
      if (recycled)
        ++counters_.recycledStatePublications;
    } else if (cache_.reuseStoredState(block, checkpoint)) {
      ++counters_.deduplicatedStatePublications;
    } else if (model_.canSnapshotToDisk() &&
               cache_.publishStateToDisk(
                   block,
                   [&](std::function<void()> completion) {
                     return model_.snapshotToDisk(active.request.id, std::move(completion));
                   },
                   checkpoint, active.request.id)) {
      ++counters_.diskStatePublications;
      ++publications;
    } else {
      ++failures;
      return false;
    }
  }
  // The last state before the reply's first call stays: a next prompt may write the call otherwise.
  const StateCheckpoint passed = active.latestCheckpoint;
  if (passed && active.callAt && active.callAt < objective.tokens && !checkpointShared(active) &&
      cache_.checkpointState(passed.kvBlock) == passed && cache_.stateDepth(passed.kvBlock) <= active.callAt)
    cache_.markReply(passed, StateCache::Reply::Opportunistic, true);
  else if (!keeps)
    static_cast<void>(retireCheckpoint(active));
  active.latestCheckpoint = checkpoint ? cache_.checkpointState(block)
                                       : StateCheckpoint{};
  active.latestCheckpointTail = objective.tail;
  if (objective.tail)
    cache_.markTail(block);
  if (active.branchPoint)
    cache_.recordBranchPoint(block, active.branchPoint);
  if (objective.tokens == headBoundary(active))
    cache_.noteHead(block);
  if (!checkpoint)
    writeBehind_.published(block, objective.tokens, now, objective.tokens == headBoundary(active));
  return true;
}

bool Engine::publishReply(Request &active, uint32_t tokens, std::shared_ptr<const CompositeState> state,
                          bool recycled, double now) {
  // A peer or an identical earlier turn may hold a checkpoint here, which keeps its owner's priority.
  const bool fresh = !cache_.checkpointState(cache_.blockAt(active.request.id, tokens));
  if (!publishStateBoundary(active, {.tokens = tokens, .disposable = true}, std::move(state), recycled, false, now) ||
      !fresh)
    return false;
  cache_.markReply(active.latestCheckpoint, StateCache::Reply::Opportunistic);
  return true;
}

Engine::Prepared Engine::prepare(const BatchPlan &plan, std::vector<ModelBatchItem> &items,
                                 std::vector<std::vector<LaneCapture>> &captures, std::vector<uint64_t> &excluded,
                                 bool supersedes, double now) {
  const bool prefill = plan.kind == WorkKind::Prefill;
  const bool spill = config_.spill.capable;
  const PlanContext context{.prefill = prefill, .supersedes = supersedes, .now = now};
  // What preparing the plan may change under it.
  std::vector<std::pair<KvMode, bool>> shapes;
  for (const BatchItem &item : plan.items)
    shapes.emplace_back(request(item.requestId).kvMode, cache_.holdsIndexPages(item.requestId));
  const bool commandBetweenPasses = !plan.pass && passCommand_.active();
  const auto reshaped = [&] {
    for (size_t index = 0; index < plan.items.size(); ++index) {
      const uint64_t id = plan.items[index].requestId;
      if (request(id).kvMode != shapes[index].first || (cache_.holdsIndexPages(id) && !shapes[index].second))
        return true;
    }
    return false;
  };
  spillLanded(false);
  if (plan.pass) {
    passCommand_.nextPass(items, captures);
    for (ModelBatchItem &item : items)
      setPageTable(item, cache_.cutPageTable(item.requestId));
    return Prepared::Runnable;
  }
  std::vector<BatchItem> admitted;
  admitted.reserve(plan.items.size());
  std::vector<Denied> denied;
  denied.reserve(plan.items.size());
  // Planning starts again where a claim took the command between its passes, and keeps the memory granted.
  const auto commandTaken = [&] { return commandBetweenPasses && !passCommand_.active(); };
  for (const BatchItem &scheduled : plan.items) {
    Request &active = request(scheduled.requestId);
    if (!active.lane)
      throw std::logic_error("scheduled request is not resident");
    const std::optional<Denied> kv = growLane(active, workEndOf(active, scheduled, prefill), context);
    if (commandTaken())
      return Prepared::Replan;
    if (kv)
      denied.push_back(*kv);
    else
      admitted.push_back(scheduled);
  }
  // Once every lane has its KV, as a lane's growth may release pages of lanes admitted before it.
  if (spill) {
    std::vector<BatchItem> kept;
    kept.reserve(admitted.size());
    for (const BatchItem &scheduled : admitted) {
      Request &active = request(scheduled.requestId);
      const uint64_t id = active.request.id;
      if (cache_.holdsIndexPages(id) ||
          (prefill && plan.passes > 1 && gainsIndexPages(active.kvMode, scheduled.promptOffset))) {
        const std::optional<Denied> memory = reserveReads(active, scheduled, context);
        if (commandTaken())
          return Prepared::Replan;
        if (memory) {
          denied.push_back(*memory);
          continue;
        }
      }
      kept.push_back(scheduled);
    }
    admitted = std::move(kept);
  }
  for (const BatchItem &scheduled : admitted) {
    Request &runs = request(scheduled.requestId);
    runs.resourceWait = {};
    governor().ledger().setWaiting(runs.claim.id, false);
  }
  for (const Denied &entry : denied)
    noteRefusal(request(entry.requestId), now, entry.denial);
  // The others do not share a refusal of read memory: the lane that yields first gives way at once.
  if (Request *const yielding = laneToYield(); yielding && !itemOf(plan.items, yielding->request.id)) {
    const auto refused = std::ranges::find_if(denied, [&](const Denied &entry) {
      return !entry.kv && !entry.denial.pending &&
             yieldsBefore(*yielding, request(entry.requestId));
    });
    if (refused != denied.end())
      return yieldLane(*yielding, kvCapacity(yielding->request.id),
                       refused->denial.allocationFailure, now);
  }
  if (admitted.empty())
    return refuse(denied, context);
  if (!denied.empty()) {
    for (const Denied &entry : denied)
      excluded.push_back(entry.requestId);
    return Prepared::Replan;
  }
  if (reshaped())
    return Prepared::Replan;
  // A lane's rows stop at the state a waiting request starts from.
  bool cut = false;
  for (size_t index = 0; prefill && index < plan.items.size(); ++index) {
    const BatchItem &item = plan.items[index];
    Request &active = request(item.requestId);
    const uint32_t end = awaitedBoundary(active, item.promptOffset + item.tokenCount);
    if (end != item.promptOffset + item.tokenCount) {
      active.rowCap = end - item.promptOffset;
      ++counters_.captureCuts;
      cut = true;
    }
  }
  if (cut)
    return Prepared::Replan;
  std::vector<std::vector<StateCapture>> states(plan.items.size());
  captures.assign(plan.items.size(), {});
  std::vector<uint32_t> ends(plan.items.size());
  for (size_t index = 0; prefill && index < plan.items.size(); ++index) {
    const BatchItem &item = plan.items[index];
    Request &active = request(item.requestId);
    ends[index] = item.promptOffset + item.tokenCount;
    if (std::optional<Request::KeptCaptures> kept = std::exchange(active.keptCaptures, std::nullopt);
        kept && kept->start == item.promptOffset && kept->end == ends[index]) {
      states[index] = std::move(kept->states);
      captures[index] = std::move(kept->captures);
      continue;
    }
    const uint32_t rows = reserveCaptures(active, item, states[index], captures[index], supersedes);
    if (rows != item.tokenCount) {
      active.rowCap = rows;
      ends[index] = item.promptOffset + rows;
      ++counters_.captureCuts;
      cut = true;
    }
  }
  // Each lane keeps the captures it took, for the next plan with the same rows.
  if (cut || reshaped() || commandTaken()) {
    for (size_t index = 0; prefill && index < plan.items.size(); ++index)
      request(plan.items[index].requestId).keptCaptures = Request::KeptCaptures{
          plan.items[index].promptOffset, ends[index], std::move(states[index]), std::move(captures[index])};
    return Prepared::Replan;
  }
  for (size_t index = 0; !prefill && plan.decodeStage == DecodeStage::Regular && index < plan.items.size();
       ++index)
    reserveReplyCapture(request(plan.items[index].requestId), states[index], captures[index], supersedes);
  // The items come last, as making room for a state may move KV pages.
  items.reserve(plan.items.size());
  for (size_t index = 0; index < plan.items.size(); ++index) {
    const BatchItem &scheduled = plan.items[index];
    Request &active = request(scheduled.requestId);
    ModelBatchItem item;
    item.requestId = active.request.id;
    item.logicalPosition = prefill ? scheduled.promptOffset : active.exactTokens.size();
    item.tokenCount = scheduled.tokenCount;
    setPageTable(item, cache_.cutPageTable(active.request.id, item.logicalPosition, item.tokenCount));
    if (prefill)
      item.inputTokens =
          std::span<const uint32_t>(active.exactTokens)
              .subspan(scheduled.promptOffset, scheduled.tokenCount);
    active.fittingRows += std::min(active.fittingRows, std::numeric_limits<uint32_t>::max() - active.fittingRows);
    item.stateCaptures = std::move(states[index]);
    items.push_back(std::move(item));
  }
  return Prepared::Runnable;
}

bool Engine::gainsIndexPages(std::optional<KvMode> mode, uint64_t processed) const {
  const SpillGeometry &geometry = config_.spill.geometry;
  return config_.spill.always && mode == KvMode::Spill &&
         processed > uint64_t{geometry.densePages + geometry.windowPages} * KvCache::pageTokens;
}

std::vector<LaneShape> Engine::laneShapes(std::span<const PrefillAdmission> candidates) const {
  std::vector<LaneShape> shapes;
  const auto spills = [&](KvMode mode) { return config_.spill.always && mode == KvMode::Spill; };
  for (const auto &[id, active] : requests_)
    if (active.lane && scheduler_.phase(id) == Phase::Prefill)
      shapes.push_back({.requestId = id,
                        .indexPages = cache_.indexPages(id),
                        .gainsIndexPages = gainsIndexPages(active.kvMode, scheduler_.promptProcessed(id)),
                        .rowCap = std::min(active.rowCap.value_or(active.fittingRows), active.fittingRows),
                        .spill = spills(active.kvMode) || cache_.holdsIndexPages(id),
                        .encodesImage = model_.encodesImage(id),
                        .ended = active.pendingEnd.has_value()});
  for (const PrefillAdmission &candidate : candidates) {
    const Request &active = requests_.at(candidate.requestId);
    const KvMode mode = placement(active);
    const bool restored = mode == KvMode::Spill && active.admissionProbe &&
                          cache_.restoresIndexPages(active.admissionProbe->restoredChain());
    shapes.push_back({.requestId = candidate.requestId,
                      .gainsIndexPages = gainsIndexPages(mode, candidate.cachedTokens),
                      .spill = spills(mode) || restored});
  }
  return shapes;
}

uint64_t Engine::workEndOf(const Request &active, const BatchItem &scheduled,
                           bool prefill) noexcept {
  uint64_t workEnd = active.exactTokens.size() + model::ExecutionLimits::targetVerifyRows;
  if (prefill) {
    workEnd = scheduled.promptOffset + scheduled.tokenCount;
    if (active.stateBoundaryCursor < active.stateBoundaries.size())
      workEnd = std::min<uint64_t>(
          workEnd, active.stateBoundaries[active.stateBoundaryCursor].tokens);
  }
  return workEnd;
}

Engine::Prepared Engine::yieldLane(Request &lane, uint64_t workEnd,
                                   metal::AllocationFailure failure, double now) {
  if (!yieldsEndedLanes(lane))
    suspendForGrowth(lane, workEnd, failure, now);
  return Prepared::Yielded;
}

uint64_t Engine::completedTokens(const Request &active) const {
  const uint64_t id = active.request.id;
  switch (scheduler_.phase(id)) {
  case Phase::Prefill:
    return scheduler_.promptProcessed(id);
  case Phase::Decode:
  case Phase::WaitingMask:
    return active.exactTokens.size();
  default:
    return probedTokens(active);
  }
}

uint32_t Engine::generatedTokens(const Request &active) noexcept {
  return static_cast<uint32_t>(active.exactTokens.size() - active.promptTokens) +
         (active.sentFirstToken ? 1 : 0);
}

void Engine::followCall(Request &active) {
  if (active.callOpened)
    return;
  const std::vector<uint32_t> &tokens = active.exactTokens;
  const auto &[tag, mark] = active.request.callOpening;
  if (tokens.back() == tag) {
    // The message before opened no call.
    cache_.retireSpares(active.request.id);
    active.callAt = static_cast<uint32_t>(tokens.size() - 1);
  }
  const auto fits = [](uint32_t wanted, uint32_t token) { return wanted == kAnyToken || token == wanted; };
  active.callOpened = tokens.back() == mark.back() && tokens.size() >= mark.size() &&
                      std::equal(mark.begin(), mark.end(), tokens.end() - mark.size(), fits);
}

void Engine::apply(const Pending &command, std::span<const ModelStepResult> results,
                   double cycleMilliseconds, double now) {
  const BatchPlan &plan = command.plan;
  const std::span<const std::vector<LaneCapture>> captures = command.captures;
  const ModelBatchTicket &ticket = *command.ticket;
  if (results.size() != plan.items.size()) {
    throw std::logic_error("model result count changed");
  }
  const model::CommandSample sample = ticket.sample();
  const bool rowsLeft = plan.kind == WorkKind::Prefill && !plan.commitsRows();
  const double wallMilliseconds = sample.wallMilliseconds;
  // The last pass ends the command, so that what it publishes takes memory as after a command of one pass.
  if (plan.passes > 1 && !rowsLeft)
    static_cast<void>(passCommand_.passCompleted(plan));
  std::vector<StepResult> schedulerResults;
  schedulerResults.reserve(results.size());
  CompletedBatch batch{.kind = plan.kind,
                       .width = plan.width(),
                       .wallMilliseconds = wallMilliseconds,
                       .cycleMilliseconds = cycleMilliseconds};
  for (size_t index = 0; index < results.size(); ++index) {
    const ModelStepResult &result = results[index];
    const BatchItem &item = plan.items[index];
    if (result.requestId != item.requestId) {
      throw std::logic_error("model result order changed");
    }
    Request &active = request(result.requestId);
    std::string invalid = result.failure;
    if (invalid.empty() && result.acceptedDraftTokens > result.draftedTokens)
      invalid = "model accepted more tokens than it drafted";
    if (invalid.empty()) {
      const auto outOfVocabulary = std::find_if(
          result.outputTokens.begin(), result.outputTokens.end(),
          [&](uint32_t token) { return token >= config_.vocabularySize; });
      if (outOfVocabulary != result.outputTokens.end())
        invalid = "model emitted out-of-vocabulary token " + std::to_string(*outOfVocabulary);
    }
    // Unreadable KV says nothing of the restored state; any other invalid result may come from a damaged one.
    if (!result.unreadableKvBlocks.empty()) {
      deferEnd(active, {LaneOutcome::KvUnreadable, std::string(kKvUnreadableMessage)});
    } else if (!invalid.empty()) {
      if (active.unprovenState)
        cache_.invalidateState(*active.unprovenState);
      deferEnd(active, {LaneOutcome::ModelResultInvalid, std::move(invalid)});
    }
    if (rowsLeft) {
      schedulerResults.push_back({active.request.id, 0, false, result.nextDecodeStage});
      continue;
    }
    active.unprovenState.reset();
    if (active.pendingEnd) {
      // An ended request must not publish state or emit its output.
      schedulerResults.push_back({active.request.id,
                                  result.consumedPromptTokens, true,
                                  result.nextDecodeStage});
      continue;
    }
    if (result.outputTokensWithoutKv > result.outputTokens.size()) {
      throw std::logic_error("model reported more uncommitted tokens than output");
    }
    if (plan.kind == WorkKind::Prefill) {
      const uint32_t promptProcessed =
          item.promptOffset + result.consumedPromptTokens;
      batch.inputTokens += result.consumedPromptTokens;
      if (item.promptOffset < active.suspendedAt)
        counters_.resourceReplayTokens += std::min(promptProcessed, *active.suspendedAt) - item.promptOffset;
      // The model captured every state but one taken from the lane, the last.
      const std::vector<LaneCapture> &reached = captures[index];
      const bool fromLane = !reached.empty() && reached.back().fromLane;
      if (result.capturedStates.size() + fromLane != reached.size())
        throw std::logic_error("model returned mismatched captured states");
      publishCommittedBlocks(active, promptProcessed);
      publishReachedStateBoundaries(active, promptProcessed, captures[index],
                                    result.capturedStates, now);
      // A replay may repeat a prefix already reported.
      const uint32_t processed = std::min(promptProcessed, active.promptTokens);
      if (active.request.returnProgress &&
          processed > active.reportedPromptTokens) {
        active.reportedPromptTokens = processed;
        events_.promptProgress(active.request.id, processed);
      }
    }
    if (!result.outputTokens.empty()) {
      for (const uint32_t token : result.outputTokens) {
        active.exactTokens.push_back(token);
        followCall(active);
      }
      batch.outputTokens += static_cast<uint32_t>(result.outputTokens.size());
      std::span<const uint32_t> unsent = result.outputTokens;
      if (active.sentFirstToken) {
        if (unsent.front() != *active.sentFirstToken)
          throw std::logic_error(
              "model committed another first token than the one sent");
        unsent = unsent.subspan(1);
        active.sentFirstToken.reset();
      }
      if (!unsent.empty()) {
        firstTokens(active);
        events_.tokens(active.request.id, unsent);
        decodeGap(active, sample, now);
      }
    }
    if (result.firstToken) {
      if (active.sentFirstToken || !result.outputTokens.empty())
        throw std::logic_error(
            "model reported a first token twice or beside output");
      active.sentFirstToken = result.firstToken;
      firstTokens(active);
      events_.tokens(active.request.id, {&*result.firstToken, 1});
      decodeGap(active, sample, now);
    }
    if (plan.kind == WorkKind::Decode) {
      batch.draftedTokens += result.draftedTokens;
      batch.acceptedDraftTokens += result.acceptedDraftTokens;
      active.speculation.draftedTokens += result.draftedTokens;
      active.speculation.acceptedDraftTokens += result.acceptedDraftTokens;
      active.speculation.cycles += result.draftedTokens != 0;
      // The last token is emitted without a KV row, so it never enters a cached block.
      const uint32_t storedTokens =
          static_cast<uint32_t>(active.exactTokens.size()) -
          result.outputTokensWithoutKv;
      publishCommittedBlocks(active, storedTokens);
      // A rolling checkpoint of the reply, which retires the one before it.
      const std::vector<LaneCapture> &reached = captures[index];
      if (result.capturedStates.size() > reached.size())
        throw std::logic_error("model returned mismatched captured states");
      if (!result.capturedStates.empty())
        publishReply(active, reached.front().tokens, result.capturedStates.front(), false, now);
    }
    const uint64_t completionTokens =
        active.exactTokens.size() - active.promptTokens;
    const bool scoring = !active.request.scoreTokens.empty();
    if (scoring && !result.outputTokens.empty()) {
      throw std::logic_error("score request produced output tokens");
    }
    if (!result.scoreLogits.empty()) {
      if (!scoring ||
          result.scoreLogits.size() != active.request.scoreTokens.size()) {
        throw std::logic_error("model returned mismatched score logits");
      }
      active.scoreLogits = result.scoreLogits;
    }
    // Score requests have maxNewTokens == 0, so only the model's finished flag completes them.
    const bool complete =
        result.finished || (!scoring && completionTokens >= active.outputLimit);
    const bool boundEnd = complete && !result.finished && active.outputLimit < active.request.maxNewTokens;
    counters_.spill.lengthEnds += boundEnd;
    counters_.spill.convertedLengthEnds += boundEnd && active.converted;
    if (scoring && complete &&
        item.promptOffset + result.consumedPromptTokens !=
            active.promptTokens) {
      throw std::logic_error("score request finished before the prompt ended");
    }
    if (result.outputTokensWithoutKv && !complete) {
      throw std::logic_error("model emitted an uncommitted token and continued");
    }
    schedulerResults.push_back({active.request.id, result.consumedPromptTokens,
                                complete, result.nextDecodeStage,
                                plan.kind == WorkKind::Prefill &&
                                    item.promptOffset + result.consumedPromptTokens <= active.suspendedAt});
    if (waitsForMask(result.nextDecodeStage)) {
      events_.maskRequested({active.request.id, {}, {}});
      active.maskRequestedMilliseconds = now;
    }
  }
  // No later lookup matches such a block; a lane holding it keeps the copy until it ends.
  for (const ModelStepResult &result : results)
    for (const uint64_t block : result.unreadableKvBlocks)
      cache_.poisonCopy(block);
  if (config_.spill.capable)
    static_cast<void>(cache_.writeThrough());
  // A prefill unit ran in the gaps of the lanes that have sent tokens.
  if (plan.kind == WorkKind::Prefill)
    for (auto &[id, active] : requests_)
      if (!active.finalized && active.lastTokenMilliseconds && !itemOf(plan.items, id))
        active.gapSince.prefillMilliseconds += wallMilliseconds;
  if (plan.kind == WorkKind::Prefill)
    imagesAheadMilliseconds_ = plan.images ? imagesAheadMilliseconds_ + wallMilliseconds
                                           : std::min(0.0, imagesAheadMilliseconds_ - wallMilliseconds);
  scheduler_.complete(plan, schedulerResults, sample, now);
  // Lanes that ended meanwhile leave here, as the next tick admits starts before it plans.
  if (rowsLeft && plan.images)
    settleEndedBetweenPasses();
  else if (rowsLeft)
    settleEnded(passCommand_.passCompleted(plan));
  events_.batchCompleted(batch);

  for (size_t index = 0; !rowsLeft && index < results.size(); ++index) {
    const ModelStepResult &result = results[index];
    Request &active = request(result.requestId);
    if (active.pendingEnd) {
      settle(active, *std::exchange(active.pendingEnd, std::nullopt));
    } else if (schedulerResults[index].finished) {
      finish(active, result.finished ? EngineFinishReason::Stop
                                     : EngineFinishReason::Length,
             active.scoreLogits);
    }
  }
}

bool Engine::inFlight(uint64_t id) const {
  return pending_ && itemOf(pending_->plan.items, id);
}

bool Engine::yieldsEndedLanes(const Request &lane) {
  if (!passCommand_.holds(lane.request.id) || !passCommand_.anyEnded())
    return false;
  settleEnded(passCommand_.yield());
  return true;
}

void Engine::settleEndedBetweenPasses() {
  for (auto &[id, active] : requests_)
    if (active.pendingEnd && !active.finalized && !active.restore && !inFlight(id) && !passCommand_.holds(id))
      settle(active, *std::exchange(active.pendingEnd, std::nullopt));
}

void Engine::settleEnded(std::span<const uint64_t> lanes) {
  for (const uint64_t id : lanes) {
    Request &lane = request(id);
    settle(lane, std::exchange(lane.pendingEnd, std::nullopt).value());
  }
}

void Engine::deferEnd(Request &active, LaneEnd end) {
  if (!active.pendingEnd)
    active.pendingEnd = std::move(end);
}

void Engine::settle(Request &active, LaneEnd end) {
  if (active.finalized)
    return;
  const uint64_t id = active.request.id;
  const bool running = inFlight(id);
  if (active.restore || running || passCommand_.holds(id)) {
    deferEnd(active, std::move(end));
    if (active.restore) {
      if (active.restore->ticket)
        active.restore->ticket->cancel();
    } else {
      if (running)
        pending_->ticket->abandonMask(id);
      settleEnded(passCommand_.laneEnded(id, running));
    }
    return;
  }
  // A request that its deadline ended counts as timed out, whatever end it reports.
  if (end.outcome != LaneOutcome::Stopped)
    ++(end.timedOut                                ? counters_.timedOut
       : end.outcome == LaneOutcome::Cancelled ? counters_.cancelled
                                               : counters_.failed);
  if (end.outcome == LaneOutcome::Cancelled)
    finish(active, EngineFinishReason::Cancelled, {});
  else if (end.outcome == LaneOutcome::Stopped)
    finish(active, EngineFinishReason::Stop, {});
  else
    finishFailure(active, std::move(end));
}

Engine::LaneEnd Engine::deadlineEnd() {
  return {LaneOutcome::DeadlineExceeded, std::string(kDeadlineExceededMessage), 0, true};
}

std::string Engine::memoryShortfall(const Request &active, const std::optional<ResidentRoom> &room) const {
  const uint64_t id = active.request.id;
  const Phase phase = scheduler_.phase(id);
  const char *const when = phase == Phase::Prefill                                   ? "in prefill"
                           : phase == Phase::Decode || phase == Phase::WaitingMask ? "in decode"
                           : scheduler_.suspended(id)                              ? "at its resume"
                                                                                    : "at its start";
  const bool spill = !room && active.kvMode == KvMode::Spill;
  std::string message = "the request, a " + std::string(spill ? "Spill" : "Resident") + " lane of " +
                        std::to_string(active.exactTokens.size()) + " tokens " + when +
                        ", does not fit in the memory this server may use beside device_untracked_bytes=" +
                        std::to_string(governor().untrackedBytes()) + " of Metal memory outside the server's buffers";
  if (room)
    message += ": it needs memory_needed_bytes=" + std::to_string(room->needed) +
               ", where memory_available_bytes=" + std::to_string(room->available) + " are there for it now";
  return message;
}

// Refused at once, as a waiter could outrank the start that would free pixels. Background leaves room for Foreground.
bool Engine::reservePixels(Request &active, uint64_t bytes) {
  const uint64_t limit = config_.pixelStagingBytes;
  if (bytes > limit) {
    settle(active, {LaneOutcome::PixelLimit,
                    "uncached images and videos need " + std::to_string(bytes) + " RGB bytes, over the limit of " +
                        std::to_string(limit) + "; send fewer or smaller images or videos"});
    return false;
  }
  const auto foreground = [](const Request &r) { return r.request.priority == RequestPriority::Foreground; };
  uint64_t group = bytes, total = bytes;
  for (const auto &[_, peer] : requests_) {
    const uint64_t held = peer.request.imagePixels.capacity();
    // If a prefix was lost, reserve may briefly hold both allocations.
    if (&peer != &active || bytes > held)
      total += held;
    if (&peer != &active && foreground(peer) == foreground(active))
      group += held;
  }
  if (group <= limit && total <= 2 * limit) {
    active.request.imagePixels.reserve(bytes);
    return true;
  }
  settle(active, {LaneOutcome::PixelStagingBusy, "image staging memory is busy, retry the request"});
  return false;
}

bool Engine::awaitsPixels(Request &active, uint32_t restoredTokens) {
  std::vector<uint32_t> spans;
  for (uint32_t index = 0; index < active.request.images.size(); ++index) {
    const ImageSpan &span = active.request.images[index];
    if (span.pixelsOmitted && span.end() > restoredTokens)
      spans.push_back(index);
  }
  if (spans.empty())
    return false;
  deferWait(active);
  uint64_t bytes = active.request.imagePixels.size();
  for (const auto index : spans)
    bytes += active.request.images[index].pixelBytes(config_.imagePatchPixels);
  if (!reservePixels(active, bytes))
    return true;
  counters_.pixelsRequested += spans.size();
  events_.pixelsRequested(active.request.id, spans);
  active.pixelsAwaited = std::move(spans);
  return true;
}

void Engine::providePixels(uint64_t id, uint32_t index, std::vector<uint8_t> pixels) {
  const auto found = requests_.find(id);
  if (found == requests_.end() || found->second.finalized || found->second.pendingEnd)
    return;
  Request &active = found->second;
  std::vector<ImageSpan> &images = active.request.images;
  const uint32_t patchPixels = config_.imagePatchPixels;
  if (index >= images.size() || !images[index].pixelsOmitted ||
      pixels.size() != images[index].pixelBytes(patchPixels)) {
    settle(active, {LaneOutcome::InvalidPixels,
                    "the pixels sent for image span " + std::to_string(index) +
                        " are not those of an image the request lacks"});
    return;
  }
  // An early frame needs room beside all the frames still due.
  if (std::ranges::find(active.pixelsAwaited, index) == active.pixelsAwaited.end()) {
    uint64_t bytes = active.request.imagePixels.size() + pixels.size();
    for (const auto pending : active.pixelsAwaited)
      bytes += images[pending].pixelBytes(patchPixels);
    if (!reservePixels(active, bytes))
      return;
  }
  // The pixels are held in span order.
  uint64_t offset = 0;
  for (uint32_t before = 0; before < index; ++before)
    offset += images[before].carriedPixelBytes(patchPixels);
  std::vector<uint8_t> &held = active.request.imagePixels;
  held.insert(held.begin() + static_cast<ptrdiff_t>(offset), pixels.begin(), pixels.end());
  images[index].pixelsOmitted = false;
  std::erase(active.pixelsAwaited, index);
}

std::optional<Engine::LaneEnd> Engine::imagesRefusal(const Request &active, uint32_t restoredTokens) const {
  if (active.request.images.empty() || !config_.residentTokensBeside)
    return std::nullopt;
  ModelRequest images = active.request.modelView();
  images.restoredTokens = restoredTokens;
  const uint64_t vision = model_.imageStartBytes(images);
  const uint64_t fits = config_.residentTokensBeside(vision);
  // No more than a chunk, as the images' memory frees after their last rows; streamed weights would be read again.
  const model::CommandLimits limits = model_.commandLimits();
  const uint32_t rows = limits.streamsWeights ? limits.commandRows : model::ExecutionLimits::prefillTokenBudget;
  const uint64_t end = std::ranges::max(active.request.images, {}, &ImageSpan::end).end();
  const uint64_t beside = std::min<uint64_t>(active.exactTokens.size(), end + rows);
  if (beside < fits)
    return std::nullopt;
  // A prompt fits with its first output token, hence one less.
  const auto prompt = static_cast<uint32_t>(fits ? fits - 1 : 0);
  return LaneEnd{.outcome = LaneOutcome::CapacityExhausted,
                 .message = "the request's images need " + std::to_string(vision / kMiB) +
                            " MiB of vision scratch and image buffers, beside which the memory a lone request may "
                            "take holds the KV of " + std::to_string(fits) + " tokens, fewer than the " +
                            std::to_string(beside) + " of its tokens that take KV beside them; refused before it "
                            "took any memory",
                 .capacity = {CapacityLimit::ImageMemory, prompt}};
}

Engine::LaneEnd Engine::capacityExhausted(const Request &active,
                                          std::string_view what,
                                          metal::AllocationFailure failure,
                                          std::string_view detail) const {
  std::string message = "could not allocate " + std::string(what) + ": " + metal::allocationFailureName(failure);
  if (!detail.empty())
    message += " (" + std::string(detail) + ")";
  const KvPoolSnapshot pool = cache_.snapshot().pool;
  const uint32_t cached = pool.pagesAllocated - pool.pagesFree - pool.pagesActive;
  message += "; " + memoryShortfall(active) +
             (cached ? ", even after every cached prefix its claim may take was evicted and any store of streamed "
                       "experts shrank to its floor (cached_prefix_pages=" +
                           std::to_string(cached) +
                           " stay in memory, which it could not take: its own restored prefix, or prefixes held for "
                           "a lookup or not offered to it)"
                     : std::string(", even after every cached prefix was evicted and any store of streamed experts "
                                   "shrank to its floor"));
  // Its KV and the free blocks it could grow into.
  const uint32_t fits = active.lane && active.kvMode == KvMode::Resident
                            ? promptTokensHeld(kvCapacity(active.request.id) +
                                               cache_.growthPages(0) * KvCache::pageTokens)
                            : 0;
  return {.outcome = LaneOutcome::CapacityExhausted,
          .message = std::move(message),
          .capacity = {active.request.images.empty() ? CapacityLimit::Memory : CapacityLimit::ImageMemory, fits}};
}

uint32_t Engine::promptTokensHeld(uint64_t kvTokens) noexcept {
  constexpr uint64_t rows = model::ExecutionLimits::targetVerifyRows;
  return static_cast<uint32_t>(
      std::min<uint64_t>(kvTokens > rows ? kvTokens - rows : 0, std::numeric_limits<uint32_t>::max()));
}

bool Engine::saveStagedReply(Request &active) {
  const uint64_t id = active.request.id;
  const uint32_t at = model_.stagedReply(id);
  if (!at || !active.lane || at > active.publishedTokens ||
      at < uint64_t{active.promptTokens} + KvCache::pageTokens || !uncontended(id) || checkpointPinned(active) ||
      cache_.stateResident(cache_.blockAt(id, at)) || !governor().admits(ClaimClass::Floor))
    return false;

  // Tried once, while the lane's KV is held, as the model returns the lane before it copies the last complete page.
  std::shared_ptr<const CompositeState> saved;
  static_cast<void>(allocate(
      [&] {
        saved = model_.finishReply(id);
        return StateBuffers{.ok = saved != nullptr};
      },
      {.cls = ClaimClass::Optional, .timing = NeedTiming::Immediate}, Refusal::SettledOnce));
  return saved && publishReply(active, at, std::move(saved), true, active.lastTokenMilliseconds.value_or(0));
}

void Engine::finish(Request &active, EngineFinishReason reason,
                    std::span<const float> optionLogits) {
  if (reason == EngineFinishReason::Cancelled)
    scheduler_.cancel(active.request.id);
  else
    scheduler_.finish(active.request.id);
  active.finalized = true;
  const uint32_t completionTokens = generatedTokens(active);
  const bool bounded =
      reason == EngineFinishReason::Length && completionTokens < active.request.maxNewTokens;
  events_.completed(active.request.id, reason, bounded, active.promptTokens,
                    completionTokens, active.deduplicatedKvTokens, optionLogits,
                    active.speculation);
  if (reason != EngineFinishReason::Cancelled)
    ++counters_.completed;
  const bool staged = reason != EngineFinishReason::Cancelled && saveStagedReply(active);
  const StateCheckpoint reply = active.latestCheckpoint;
  const uint64_t prompt = active.replayPoint.block();
  release(active);
  // A state in the page shared with the prompt would save too little for a write a turn.
  if (!reply || !active.lastTokenMilliseconds || cache_.checkpointState(reply.kvBlock) != reply)
    return;
  const uint32_t at = cache_.stateDepth(reply.kvBlock);
  if (at < uint64_t{active.promptTokens} + KvCache::pageTokens) return;
  // A staged copy without a disk tier stays opportunistic, to leave the prompt available for edits.
  if (active.rendersReplies && (!staged || cache_.persistent() || cache_.kvTierWritable()) &&
      cache_.reuseStoredState(reply.kvBlock))
    writeBehind_.published(reply.kvBlock, at, *active.lastTokenMilliseconds);

  if (reason != EngineFinishReason::Cancelled && active.kvMode == KvMode::Resident && uncontended(active.request.id))
    idleReply_ = cache_.idleAlternative(prompt, reply.kvBlock);
}

void Engine::finishFailure(Request &active, LaneEnd end) {
  scheduler_.fail(active.request.id);
  active.finalized = true;
  events_.failed(active.request.id, end.outcome, std::move(end.message), end.retryAfterSeconds, end.capacity);
  release(active);
}

void Engine::vacateLane(Request &active, bool keepContinuation) {
  const uint64_t id = active.request.id;
  // A suspended lane resumes from its reply's newest state, which a reclaim then writes rather than drops.
  if (keepContinuation &&
      active.exactTokens.size() >= promptReplayBoundary(active) + WriteBehind::kMinimumTokens)
    cache_.markReply(active.latestCheckpoint, StateCache::Reply::Kept);
  if (!keepContinuation && active.callAt && !active.callOpened)
    cache_.retireSpares(id);
  if (passCommand_.holds(id))
    settleEnded(passCommand_.yield());
  discardPendingStateBoundaries(active);
  if (keepContinuation)
    model_.suspend(id);
  else
    model_.end(id);
  cache_.endRequest(id);
  active.lane.reset();
}

void Engine::release(Request &active) {
  std::vector<uint8_t>().swap(active.request.imagePixels);
  active.resourceWait = {};
  active.claim.reset();
  active.maskRequestedMilliseconds.reset();
  if (active.lane || scheduler_.suspended(active.request.id)) {
    // What failed for want of this lane's memory may fit now, so the recovery drain ends.
    if (active.lane)
      allocationFailed_ = false;
    vacateLane(active, false);
    signalResourceProgress();
  }
  // After endRequest, so that the replay point is stamped newer than its KV tail.
  active.replayPoint.reset();
}

void Engine::sweepTerminal(double now) {
  bool swept = false, waited = false;
  for (auto iterator = requests_.begin(); iterator != requests_.end();) {
    const uint64_t id = iterator->first;
    Request &active = iterator->second;
    if (!active.finalized) {
      ++iterator;
      continue;
    }
    waited = waited || active.waitedForMemory;
    scheduler_.remove(id);
    iterator = requests_.erase(iterator);
    swept = true;
  }
  if (waited) {
    queuedThrough_.reset();
    for (auto &[_, active] : requests_)
      if (active.waitedForMemory)
        noteMemoryWait(active);
  }
  if (swept && requests_.empty())
    idleSinceMilliseconds_ = now;
}

bool Engine::releaseIdleWeights(double now) {
  return weights_.value().release(idle(), now - idleSinceMilliseconds_);
}

bool Engine::releaseWeights() { return weights_.value().release(idle(), std::nullopt); }

void Engine::setGpuShare(uint32_t percent, double now) {
  if (percent < kLeastGpuSharePercent || percent > 100)
    throw std::invalid_argument("the GPU share must be from " + std::to_string(kLeastGpuSharePercent) +
                                " to 100 percent");
  if (percent == gpuShare_)
    return;
  gpuShare_ = percent;
  gpuShareOwedMilliseconds_ = 0.0;
  if (pause_) {
    counters_.pausedMilliseconds += std::max(now - pause_->since, 0.0);
    busySinceMilliseconds_ = now;
    pause_.reset();
  }
}

WeightsSnapshot Engine::weightsSnapshot() const {
  WeightsSnapshot snapshot = weights_.value().snapshot();
  snapshot.restoring = snapshot.restoring ||
                       (snapshot.released && std::ranges::any_of(requests_, [](const auto &entry) {
                          return !entry.second.finalized;
                        }));
  return snapshot;
}

bool Engine::advanceWeights(double now) {
  std::vector<Request *> waiting;
  for (auto &[_, active] : requests_)
    if (!active.finalized)
      waiting.push_back(&active);
  if (waiting.empty() && !weights_->restoring())
    return false;
  const metal::AllocationFailure failure = [&] {
    // With requests waiting, a Floor claim: the host's margins do not hold it back.
    ClaimHandle claim;
    claim.governor = &governor();
    claim.id = governor().ledger().open(
        {.cls = waiting.empty() ? ClaimClass::Start : ClaimClass::Floor, .timing = NeedTiming::Immediate});
    const MemoryGovernor::Scope scope(governor(), claim.id);
    return weights_->restore(now);
  }();
  if (failure == metal::AllocationFailure::None) {
    if (weights_->held())
      idleSinceMilliseconds_ = now;
    for (Request *waiter : waiting) {
      waiter->resourceWait = {};
      scheduler_.deferAdmission(waiter->request.id);
    }
    signalResourceProgress();
    return true;
  }
  // Each request keeps its own limit, and fails only after an attempt at or past it was refused.
  bool failed = false;
  for (Request *waiter : waiting) {
    deferResourceRetry(*waiter, now, {.allocationFailure = failure});
    scheduler_.waitForResources(waiter->request.id);
    if (now >= resourceDeadline(*waiter)) {
      settle(*waiter, {LaneOutcome::ResourceTimeout, resourceTimeoutMessage(failure)});
      weights_->waiterFailed();
      failed = true;
    }
  }
  if (std::ranges::any_of(waiting, [](const Request *waiter) { return !waiter->finalized; }))
    return failed;
  weights_->abandon();
  return true;
}

Engine::Request &Engine::request(uint64_t id) {
  auto found = requests_.find(id);
  if (found == requests_.end())
    throw std::out_of_range("unknown request");
  return found->second;
}

} // namespace splash::engine
