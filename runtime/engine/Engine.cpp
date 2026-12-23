#include "engine/Engine.hpp"
#include "AwakeClock.hpp"
#include "StderrLine.hpp"
#include "Supervision.hpp"
#include "engine/EngineAllocate.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace splash::engine {
namespace {

// While a command is in flight the loop wakes at least this often to run the
// command watchdog (Model::checkHealth), so a command the backend gives up on
// fails the engine within a second of its timeout, as a ticket's own wait
// finds it (MetalBackend.mm kTicketWaitSlice).
constexpr double kHealthCheckIntervalMilliseconds = 1000.0;
// A mask request the server leaves unanswered for supervision::kMaskWait
// fails its request; the batch's command slot is not held longer.
constexpr double kMaskWaitMilliseconds = double(supervision::kMaskWait.count());
// A junction costs a cached state, its capture and up to a draft window of
// draft-context rows; a later request must save at least that much prefill.
constexpr uint32_t kMinimumJunctionGain = model::ExecutionLimits::draftContextTokens;
// Below a whole GPU share the commands run back to back until the pause they
// owe reaches this much, and then the GPU idles for all of it (setGpuShare):
// a GPU that idles after every command starts each of them slower.
constexpr double kGpuSharePauseMilliseconds = 50.0;

constexpr std::string_view kKvUnreadableMessage =
    "KV of an earlier part of the conversation could not be read from the SSD cache";
constexpr std::string_view kDiskQuotaTimeoutMessage =
    "the SSD cache's room for active KV did not become available within the resource wait "
    "limit: other long requests hold it";

// `item` reads the page table its lane's cut gave it (Cache::cutPageTable).
void setPageTable(ModelBatchItem &item, PageTableView pageTable) {
  item.pageTable = pageTable.pages;
  item.windowTables = pageTable.windows;
  item.pageTableRevision = pageTable.revision;
  item.pageTableFirstChanged = pageTable.firstChanged;
  item.pageSources = std::move(pageTable.sources);
}

// Why a start's reuse stopped (ReuseEnd), and that end's tokens: a read that
// failed past where the start resumes outranks what its lookup shows, which
// the cache's loss of the unread prefix made shorter.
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
  // What the engine holds is the ledger's to take, cache before the
  // engine's own victims (the tie order of the sources), the cache tells it
  // what transfers return and what its pages hold, and the model what the
  // state buffers its units free release once they leave the pool: the
  // cache's and the model's, which outlive the engine, as another engine
  // over them (backend_benchmark's) finds them.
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
  const auto outOfVocabulary = [&](uint32_t token) {
    return token >= config_.vocabularySize;
  };
  if (value.prompt.size() + value.maxNewTokens > config_.maxContext) {
    throw std::invalid_argument("request exceeds the context window");
  }
  if (std::any_of(value.prompt.begin(), value.prompt.end(), outOfVocabulary)) {
    throw std::invalid_argument("prompt token is out of vocabulary");
  }
  if (std::any_of(value.scoreTokens.begin(), value.scoreTokens.end(),
                  outOfVocabulary)) {
    throw std::invalid_argument("score token is out of vocabulary");
  }
  if (value.thinkingBudget) {
    if (const char *reason = value.thinkingBudget->unusable())
      throw std::invalid_argument(reason);
    if (std::any_of(value.thinkingBudget->end.begin(),
                    value.thinkingBudget->end.end(), outOfVocabulary) ||
        outOfVocabulary(value.thinkingBudget->alsoEnds) ||
        std::any_of(value.thinkingBudget->start.begin(),
                    value.thinkingBudget->start.end(), outOfVocabulary))
      throw std::invalid_argument("thinking token is out of vocabulary");
  }
  if (!value.images.empty() && !config_.maxImagePatches) {
    throw std::invalid_argument("this model is serving without vision");
  }
  // The protocol bounds an image by the most patches the vision encoder
  // takes; the server's pixel cap may allow fewer.
  if (std::any_of(value.images.begin(), value.images.end(),
                  [&](const ImageSpan &image) {
                    return image.grid().patches() > config_.maxImagePatches;
                  })) {
    throw std::invalid_argument(
        "image has more patches than the server's pixel cap allows");
  }
  const uint64_t id = value.id;
  // A request the protocol saw end may still be here, finalized, until the
  // next sweepTerminal; its id is free again.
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
  // A request that has generated nothing has nothing to stop on: it is cancelled.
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
  // A request that already left its mask wait (cancellation, deadline, or a
  // failure raced the frontend) treats the response as stale.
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

uint32_t Engine::restorePointsHeldByBudget() const noexcept {
  const bool held = cache_.persistent() && cache_.kvTierWritable() && !cache_.takesCacheWrites();
  return held ? writeBehind_.snapshot().waiting : 0;
}

bool Engine::flushRestorePoints() {
  // The restore points wait for a part of the weights being written, which
  // may run commands beside them, as a tick does.
  if (weightsWriting())
    return false;
  static_cast<void>(cache_.pollTransfers());
  return writeBehind_.flush();
}

bool Engine::tick(double now) {
  // The time since the last tick goes to what held each request then;
  // however the tick ends, what holds each from now on is as it leaves the
  // engine.
  holds(now);
  scheduler_.promoteStarved(now, passCommand_.progress());
  // The wait the last tick left the next prefill unit in, for a decoder whose
  // memory lands, is this tick's to decide again: one that plans it again
  // goes on with it, and any other ends it, however it ends, the time it
  // lasted working the prefill's debt off once the tick has planned, as the
  // decoder's decode would have (Scheduler::waited).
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
  // A request's deadline ends it in whatever phase it is: at once, or once
  // its command in flight or the read of the state it restores has drained
  // (settle), before a read that landed can admit it (pollRestores).
  bool progressed = false;
  for (auto &[_, active] : requests_) {
    if (!active.finalized && !active.pendingEnd && active.request.deadlineMilliseconds <= now) {
      settle(active, deadlineEnd());
      progressed = true;
    }
  }
  if (now >= drainEndMilliseconds_)
    drainEndMilliseconds_ = 0.0;
  // A part of the weights being written may allocate and run commands on the
  // backend, which takes them from one thread at a time, and a KV extent's
  // release or copy refuses any command in flight (kv::PageStorage): the rest
  // of the tick waits for the write's end, which wakes the loop, and so does
  // the control pass (commandInFlight). Frames are answered meanwhile.
  if (weightsWriting()) {
    sweepTerminal(now);
    return progressed;
  }
  if (cache_.pollTransfers()) {
    // Demoted pages and written states are back; waiting lanes retry now.
    // The tier's share for Spill requests' writes has room again.
    signalResourceProgress();
    progressed = true;
    if (config_.spill.capable)
      static_cast<void>(cache_.writeThrough());
  }
  progressed = pollRestores() || progressed;
  // The claims that wait for memory on its way back hold room for it; copies
  // ahead wait for them (WriteBehind::run).
  syncClaims(now);
  progressed = writeBehind_.run(now, copyDemandBytes(), governor().claimWaiting()) || progressed;
  // The earliest submitted of the lanes with work in flight, and the
  // earliest admitted of them and, while a request waits for the SSD cache's
  // quota, of those that compete for it (competesForQuota). A pause
  // (setGpuShare) holds the lanes of the command before it, which work again
  // at its end: the waits behind them do not count it.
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
    // A mask request left unanswered past the limit ends its request: a lane
    // in flight commits without the mask, any other fails now.
    if (!active.pendingEnd && active.maskRequestedMilliseconds &&
        now >= *active.maskRequestedMilliseconds + kMaskWaitMilliseconds) {
      settle(active, {LaneOutcome::MaskTimeout,
                      "the server did not answer a token-mask request within " +
                          std::to_string(supervision::kMaskWait.count()) + " ms"});
      progressed = true;
    }
    // Admission is deliberately paused while resident peers finish. Start a
    // fresh resource wait only if admission still fails after that drain.
    if (draining) {
      active.resourceWait.deadlineMilliseconds = 0.0;
      continue;
    }
    // While a lane with work in flight was submitted before the request,
    // whatever it holds, or was admitted before the refusal
    // ResourceWait::admittedBefore records (the latest refusal, or the
    // suspension, of a request without a lane; a lane in service's first)
    // and competes for what it was refused, the wait's limit restarts. For the quota a lane
    // competes by its own count (competesForQuota), copies another lane
    // holds too included. The rule is wide on purpose: such a lane may still
    // return what the request needs, and a refused Spill start needs memory
    // too, as a later attempt may place it Resident; narrower rules
    // failed requests at the limit that this one completes. The wait fails
    // once no such lane has worked for a whole limit; the request's own
    // deadline applies throughout (above).
    const ResourceWait &wait = active.resourceWait;
    const uint64_t earliestAhead = wait.diskQuota ? earliestQuotaAdmission : earliestWorkingAdmission;
    if (scheduler_.submissionOrder(id) > earliestWorking ||
        (wait.admittedBefore && earliestAhead <= *wait.admittedBefore))
      active.resourceWait.earlierLaneWorkMilliseconds = now;
    // A request waiting for the weights fails at its limit only once the
    // restore's attempt there is refused too (advanceWeights).
    const double deadline = resourceDeadline(active);
    if (!active.finalized && weightsHeld() && deadline > 0.0 && now >= deadline) {
      settle(active, {LaneOutcome::ResourceTimeout,
                      active.resourceWait.diskQuota
                          ? std::string(kDiskQuotaTimeoutMessage)
                          : resourceTimeoutMessage(active.resourceWait.allocationFailure)});
      progressed = true;
    }
  }
  // The requests the checks above ended leave the engine and the scheduler
  // now, even while a command is in flight.
  if (progressed)
    sweepTerminal(now);
  if (pending_) {
    // A mask response, cancellation, or deadline can make the commit tail
    // runnable without another Metal completion wake.
    pending_->ticket->advance();
    for (ModelMaskRequest &asked : pending_->ticket->takeMaskRequests()) {
      events_.maskRequested(asked);
      request(asked.requestId).maskRequestedMilliseconds = now;
      progressed = true;
    }
    if (!pending_->ticket->ready())
      return progressed;
    Pending command = std::move(*pending_);
    pending_.reset();
    std::vector<ModelStepResult> results = command.ticket->wait();
    apply(command, results, now - command.startedMilliseconds, now);
    // Below a whole share each command owes a pause of its time times
    // 100 / share - 1 (setGpuShare), its time from the end of the pause
    // before it, so that pauses do not compound; the next plan waits once
    // the commands owe a whole pause.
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

  // A pause holds admission and planning, not a weights restore. Pay it
  // when due even if idle weights are still released, or its timer wakes
  // the loop forever. A late wake credits at most one pause to later work.
  if (pause_ && now >= pause_->until) {
    counters_.pausedMilliseconds += now - pause_->since;
    gpuShareOwedMilliseconds_ =
        pause_->credits ? std::max(pause_->until - now, -kGpuSharePauseMilliseconds) : 0.0;
    busySinceMilliseconds_ = now;
    pause_.reset();
  }
  // A tick takes back one part so frames are answered between them.
  if (!weightsHeld()) {
    // No command was running while the weights were gone.
    busySinceMilliseconds_.reset();
    progressed = advanceWeights(now) || progressed;
  }
  if (!weightsHeld() || pause_) {
    sweepTerminal(now);
    return progressed;
  }
  // The Index runway refills before admission judges memory, and under
  // --kv-spill always the pages whose copies landed leave first.
  spillLanded(false);
  // The tick's host time runs from here, its first planning call, to the
  // submission of the command it plans (tickHostMilliseconds).
  const AwakeClock::time_point planning = AwakeClock::now();
  std::vector<PrefillAdmission> waitingStarts;
  // A Neural Engine split pauses, resumes or stops when a command finishes,
  // and the model's limits change with it (model::Runtime::commandLimits):
  // the scheduler takes them again before the tick admits and plans, but not
  // while a command is between its passes, whose remaining passes run under
  // the limits it was planned with.
  if (!passCommand_.progress())
    refreshCommandLimits();
  progressed = admitQueued(now, waitingStarts) || progressed;
  sweepTerminal(now);
  // Lanes that wait for memory on its way back cannot run before it lands;
  // the command runs the other lanes meanwhile, but for a prefill unit that
  // waits for its decoders among them (Scheduler::waitsUntil). A plan
  // whose lanes all wait adds them, and each plan prepare sends back adds
  // those it refused or held back, so each attempt plans without at least
  // one more lane, or with a lane's rows cut at a state boundary, or after a
  // lane's one conversion. A lane free to run keeps no retry time, which once
  // past would wake the loop at once though no plan takes the lane: what lets
  // one take it wakes the loop through a completion or nextWakeupMilliseconds.
  std::vector<uint64_t> excluded, refused;
  for (auto &[id, active] : requests_)
    if (active.lane && active.resourceWait.pending && !resourceRetryReady(active, now))
      excluded.push_back(id);
    else if (active.lane)
      active.resourceWait.retryMilliseconds = 0.0;
  // However the tick ends, the states plans sent back kept for their lanes
  // go back, and the lanes' row caps clear: the next tick's admission plans
  // each lane's command uncut, as its planning does.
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
    // Planning reads the lanes' shapes as they are now, before every plan.
    const std::vector<LaneShape> shapes = laneShapes();
    std::vector<uint64_t> landing;
    for (const uint64_t id : excluded)
      if (const auto found = requests_.find(id); found != requests_.end() && found->second.resourceWait.pending)
        landing.push_back(id);
    const PlanInputs in{.excluded = excluded,
                        .shapes = shapes,
                        .passes = passCommand_.progress(),
                        .waiting = waitingStarts,
                        .landing = landing,
                        .now = now};
    const std::optional<BatchPlan> plan = scheduler_.next(in);
    if (!plan) {
      if (const std::optional<double> until = scheduler_.waitsUntil(in))
        unitWait_ = UnitWait{waitEnd.wait ? waitEnd.wait->since : now, *until};
      break;
    }
    // A command between its passes beside a lane of it that ended (a cancel,
    // a deadline) gives way, whole, to a plan of a higher priority than its
    // own, as at every point a lane yields (yieldsEndedLanes), and the tick
    // ends there: the lane's end and its memory wait for no pass a higher
    // priority's work may hold off. Beside a plan of its priority, such as
    // the decode that follows each of its passes, or a lower one, its next
    // pass comes after that plan: the command goes on, its other lanes
    // keeping the passes they ran, and the lane ends at its last pass.
    if (passCommand_.anyEnded() && !plan->pass && scheduler_.yieldsTo(plan->items.front().requestId, in)) {
      settleEnded(passCommand_.yield());
      sweepTerminal(now);
      return true;
    }
    // A command between its passes yields, whole, to a prefill plan of a
    // higher priority (Scheduler::abandonsPasses), which holds none of its
    // lanes. It is abandoned once that plan runs, so that the command goes
    // on while that one waits for memory.
    const bool supersedes = scheduler_.abandonsPasses(*plan, in);
    passOver(*plan, excluded);
    std::vector<ModelBatchItem> items;
    std::vector<std::vector<LaneCapture>> captures;
    const size_t planned = excluded.size();
    const Prepared prepared = prepare(*plan, items, captures, excluded, supersedes, now);
    switch (prepared) {
    case Prepared::Runnable: {
      // Unless prepare gave the command up already: a claim for it took the
      // command (EngineVictims), or a lane yielded beside one of it that
      // ended (yieldsEndedLanes).
      if (supersedes)
        settleEnded(passCommand_.yield(true));
      tickHosts_.add(static_cast<uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(AwakeClock::now() - planning).count()));
      std::unique_ptr<ModelBatchTicket> ticket =
          model_.submit(*plan, items, completionNotifier_);
      if (!ticket) {
        throw std::logic_error("model returned an empty command ticket");
      }
      // The lanes prepare refused or held back were planned without while
      // ready: a command in passes leaves them out, as it does a lane it had
      // no room for, and they wait for its end.
      // Those that wait for memory on its way back join it once that lands.
      std::vector<uint64_t> waiting;
      for (const uint64_t id : excluded)
        if (std::ranges::find(refused, id) == refused.end())
          waiting.push_back(id);
      const std::vector<LaneShape> committed = laneShapes();
      scheduler_.commit(*plan, {.excluded = waiting, .shapes = committed, .passes = passCommand_.progress()});
      // A command in passes keeps its items and their captures for its
      // later passes (prepare), and its progress for planning.
      if (plan->passes > 1 && !plan->pass)
        passCommand_.start(*plan, std::move(items), captures);
      // Initial selection only reads the last prompt row and its mask.
      // Count the swapped or restored pages if a later command reads them.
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
  // An engine with nothing to do pays what its commands owed as it idles: a
  // plan before then waits for the rest.
  if (!progressed) {
    busySinceMilliseconds_.reset();
    if (gpuShareOwedMilliseconds_ > 0.0)
      pause_ = Pause{now, now + gpuShareOwedMilliseconds_, false, {}};
    gpuShareOwedMilliseconds_ = 0.0;
  }
  return progressed;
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
    // A finalized request keeps the scheduler's flag until it is swept.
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
  const bool own = pending_ && std::ranges::any_of(pending_->plan.items, [&](const BatchItem &item) {
                     return item.requestId == active.request.id;
                   });
  if (own && pending_->plan.kind == WorkKind::Prefill)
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
  // The command read from the SSD, for every lane of it alike: the experts
  // the store missed, or spilled K/V (the hot blocks a decode missed). A
  // command whose lanes found every hot block in memory read nothing.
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
  // While a part of the weights is written, a tick only ends requests at
  // their deadlines (tick): the write's end wakes the loop for the rest.
  const bool writing = weightsWriting();
  const bool draining = drainingForRecovery();
  if (!writing) {
    if (pending_)
      result = nextHealthCheckMilliseconds_;
    if (draining && (!result || drainEndMilliseconds_ < *result))
      result = drainEndMilliseconds_;
    // Copies ahead wait while a claim waits, which a step of the engine shows.
    if (const std::optional<double> persist = writeBehind_.nextWakeup(); persist && (!result || *persist < *result))
      result = persist;
    // A prefill unit that waits for a decoder whose memory lands runs once
    // that wait's time has passed, if the memory has not landed.
    if (unitWait_ && (!result || unitWait_->until < *result))
      result = unitWait_->until;
    if (pause_ && (!result || pause_->until < *result))
      result = pause_->until;
  }
  // Admission retries run only between commands, and only for the requests
  // admission tries; those held behind one refused memory have no retry time
  // (admitQueued), nor have lanes free to run (tick). Other retry times would
  // wake the loop with nothing to do; the command completion or resumption
  // wakes it instead.
  const std::optional<RequestPriority> tier = suspendedTier();
  for (const auto &[_, active] : requests_) {
    if (active.finalized || active.pendingEnd)
      continue;
    if (!result || active.request.deadlineMilliseconds < *result)
      result = active.request.deadlineMilliseconds;
    if (writing)
      continue;
    if (active.maskRequestedMilliseconds) {
      const double limit =
          *active.maskRequestedMilliseconds + kMaskWaitMilliseconds;
      if (!result || limit < *result)
        result = limit;
    }
    const double deadline = resourceDeadline(active);
    if (!draining && deadline > 0.0 && (!result || deadline < *result))
      result = deadline;
    if (pending_ || !admissionTries(active, tier, draining) ||
        active.resourceWait.retryMilliseconds <= 0.0)
      continue;
    double wakeup = active.resourceWait.epoch == resourceEpoch_
                        ? active.resourceWait.retryMilliseconds
                        : 0.0;
    // A retry admits, which waits for the pause's end (tick).
    if (pause_)
      wakeup = std::max(wakeup, pause_->until);
    if (!result || wakeup < *result)
      result = wakeup;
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

bool Engine::admitQueued(double now, std::vector<PrefillAdmission> &waiting) {
  refreshBeforeExchange_ = true;
  const std::optional<RequestPriority> tier = suspendedTier();
  // Once pressure has preempted work, let resident lanes finish while memory
  // is still short before spending their released headroom on a retry or a
  // new request; this prevents repeated B4 admission/preemption churn. The
  // drain ends when growth is no longer paused and nothing has failed since
  // the suspension or since a resident lane last released its memory, and at
  // the latest after the resource wait limit; suspended requests are then
  // admitted before new work of their priority or below, one at a time. A
  // request of a strictly higher priority than every suspended one waits for
  // neither.
  if (!tier)
    drainEndMilliseconds_ = 0.0;
  const bool draining = drainingForRecovery();
  const std::vector<uint64_t> order = scheduler_.admissionOrder();
  // A request held behind a refusal is marked with the refused request until
  // the next pass (Request::heldBehind).
  for (auto &[_, active] : requests_)
    active.heldBehind.reset();
  const auto queue = [&](uint64_t id) {
    deferWait(request(id));
    scheduler_.deferAdmission(id);
  };
  // The tokens a request's start would reuse, from its probe brought up to
  // date, or as its last probe found for a start this pass does not try.
  const auto cachedTokens = [&](Request &active, bool refresh) -> uint32_t {
    if (uncached(active))
      return 0;
    if (!active.admissionProbe)
      active.admissionProbe = cache_.probe(active.exactTokens, promptIdentity(active.request));
    else if (refresh)
      cache_.refresh(*active.admissionProbe, active.exactTokens, promptIdentity(active.request));
    return active.admissionProbe->cachedTokens();
  };
  // A request starts only in a free lane. While every lane is resident,
  // record each wait of a request the scheduler would start as a failed
  // admission would. The first wanted start that waits for a lane takes the
  // lowest-priority resident if that is below its own priority; while any
  // candidate can, only those are planned (below). The pass then runs again
  // at once, in the engine as the suspension left it, and admits the start
  // above the lane it suspended, so the tick's command is the start's: left
  // to the next tick's pass, a Foreground prompt under four Background
  // decodes waited out one more command of the three that remained, 63 ms at
  // a 27B's command times on a 32-core M5 Max. A request waiting for a prefix
  // takes none: it would leave the freed lane to the suspended one, which
  // would resume into it and replay for nothing.
  const auto resident = static_cast<size_t>(std::count_if(
      requests_.begin(), requests_.end(), [](const auto &entry) { return entry.second.lane.has_value(); }));
  const bool lanesFull = resident >= model_.commandLimits().lanes;
  const auto waitForLane = [&](uint64_t id, Request &active) {
    scheduler_.waitForResources(id);
    deferResourceRetry(active, now, {}, StateFailure::ConcurrencyLimit);
  };
  // The unstarted requests admission tries: during recovery those of a
  // strictly higher priority than every suspended one (admissionTries). A
  // request below the highest priority that prefills or decodes cannot run
  // before that priority is done (belowRunnable): it waits for scheduling,
  // unprobed, and takes no lane, neither a free one nor a lower resident's.
  // A start backing off from a refusal stays a candidate, ranked by its last
  // probe; one backing off from a lane wait, restoring its prefix or waiting
  // for its images' pixels, is left as it is.
  std::vector<PrefillAdmission> candidates;
  for (const uint64_t id : order) {
    Request &active = request(id);
    if (active.restore || !active.pixelsAwaited.empty() || scheduler_.suspended(id) ||
        !admissionTries(active, tier, draining))
      continue;
    const bool ready = resourceRetryReady(active, now);
    if (!ready && !active.refusedResources)
      continue;
    if (belowRunnable(active)) {
      queue(id);
      continue;
    }
    if (!ready) {
      candidates.push_back({id, cachedTokens(active, false)});
      continue;
    }
    const uint32_t cached = cachedTokens(active, true);
    if (pendingSharedPrefill(active, cached)) {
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
  // While every lane is resident, admission plans only the candidates with a
  // resident below their own priority to take, if any has one. Planned
  // beside them, a start a promotion orders first led though it had none, and
  // a start too long to join its command waited for scheduling without
  // reaching preemptBelow: a Normal prompt behind a Background start promoted
  // to Normal waited for a lane to end while Background lanes decoded.
  const Request *const yielding = lanesFull ? laneToYield() : nullptr;
  // Lane contention respects the promotion that scheduled this turn: a lane
  // of the command between its passes, the priority it was planned at
  // (Scheduler::yieldsTo). A memory refusal still takes the lane at its
  // original priority.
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
  // The starts the scheduler wants in this pass
  // (Scheduler::prefillAdmissionOrder), in its lead order, each candidate
  // shaped by its placement in the memory as it is now (laneShapes). The
  // others wait for scheduling, and hold back nothing; those a lane is left
  // free for once the wanted starts take theirs, or that would take a lower
  // priority's, are the tick's waiting starts.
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
  // The wanted starts are tried in lead order, each once its backoff is over.
  // One that stands refused or is refused holds back the wanted starts after
  // it whose own priority is not above its own and that compete for what it
  // was refused: they are held, not tried, in this pass, so what reclaim,
  // finishing lanes and returned commitments free goes to it before the
  // starts it leads; one above it, after it only as a promotion orders them,
  // takes that memory first anyway (rankOf). Every start competes for memory;
  // for the SSD cache's quota only those that will hold some of it
  // (competesForQuota). A start waiting for a prefix holds back nothing.
  std::optional<uint64_t> refused;
  std::optional<uint64_t> refusedQuota;
  // The refused start `by` where it holds `active` back. Of two refused, the
  // one of the higher own priority is kept: it holds back the more.
  const auto holder = [&](std::optional<uint64_t> by, const Request &active) {
    return by && request(*by).request.priority <= active.request.priority ? by : std::nullopt;
  };
  bool progressed = false;
  for (const uint64_t id : wanted) {
    Request &active = request(id);
    // One placement for its attempt, in the memory as it is now: since
    // planning placed it, a start before it in this pass may have taken
    // room and a candidate the pass left waiting freed some (deferWait).
    // Whether it competes for the quota and where its start puts its KV
    // both read it (competesForQuota, admit).
    active.placement = placement(active);
    std::optional<uint64_t> behind = holder(refused, active);
    if (!behind && holder(refusedQuota, active) && competesForQuota(active))
      behind = refusedQuota;
    if (behind) {
      queue(id);
      active.heldBehind = behind;
      continue;
    }
    // A start that stood refused holds starts back even when its retry
    // succeeds: its restore or first work takes what freed it in the
    // commands that follow.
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
          // The suspension is this pass's progress, whatever the next admits.
          static_cast<void>(admitQueued(now, waiting));
          return true;
        }
        waitForLane(id, active);
      } else if (admit(active, now)) {
        // Recovery admits one request at a time.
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
  // Recovery then resumes the suspended requests one at a time, in admission
  // order, below a running priority too, into the lane a higher priority
  // took from them, whatever lane leads. A refused resume holds back the
  // ones after it, as a refused start above them does. A start above them
  // that waits for scheduling holds them back too: resumed into the lane it
  // takes once it leads, they would replay for nothing below it and yield
  // that lane again. A held resume is not tried: it keeps no retry time,
  // and its wait limit starts again at its next attempt. One waiting for its
  // images' pixels is left as it is.
  std::optional<uint64_t> holding = refused ? refused : refusedQuota;
  for (const uint64_t id : order) {
    Request &active = request(id);
    if (!scheduler_.suspended(id) || active.restore || !active.pixelsAwaited.empty() ||
        !admissionTries(active, tier, draining))
      continue;
    if (holding || startWaits) {
      active.resourceWait.retryMilliseconds = 0.0;
      active.resourceWait.deadlineMilliseconds = 0.0;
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
  if (uncached(active))
    return 0;
  // A later request may not share the generation prompt; generated history
  // that a resumed lane replays is its own: the state there is a checkpoint.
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

bool Engine::keepsCheckpoint(const Request &active, Request::StateBoundary boundary) noexcept {
  return !boundary.disposable &&
         (boundary.tokens == promptReplayBoundary(active) || boundary.tokens == headBoundary(active));
}

uint32_t Engine::sharedPrefillBoundary(const Request &left,
                                       const Request &right) {
  // Requests of different cache salts share no block, nor does one the cache
  // keeps out.
  if (left.request.cacheSalt != right.request.cacheSalt || uncached(left) || uncached(right))
    return 0;
  const auto a = std::span<const uint32_t>(left.exactTokens).first(left.promptTokens);
  const auto b = std::span<const uint32_t>(right.exactTokens).first(right.promptTokens);
  const auto end = std::mismatch(a.begin(), a.end(), b.begin(), b.end()).first;
  uint32_t boundary = std::min<uint32_t>(
      static_cast<uint32_t>(end - a.begin()),
      std::min(replayStateBoundary(left), replayStateBoundary(right)));
  boundary -= boundary % KvCache::pageTokens;
  // Blocks below the boundary have equal image identities exactly when the
  // spans that start below it are equal; otherwise the first differing
  // block holds the earliest start of the first unequal span.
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
    // A peer still restoring its prefix from disk has planned its boundaries
    // at admission; siblings wait for it rather than each reading the same
    // state. A failed restore discards those boundaries (pollRestores), which
    // releases them. A restoring producer that was cancelled or expired
    // publishes nothing; it only waits for its read to drain.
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
  // Most commands reach no boundary, and compare no prompts.
  if (producer.stateBoundaryCursor == producer.stateBoundaries.size() ||
      producer.stateBoundaries[producer.stateBoundaryCursor].tokens > end)
    return end;
  uint32_t awaited = end;
  for (auto &[id, waiter] : requests_) {
    // An unstarted request of the producer's priority starts once the states
    // it waits for are published, resuming where its probe last found; one
    // of a lower priority waits for the producer's priority to be done.
    if (waiter.lane || waiter.finalized || scheduler_.suspended(id) ||
        waiter.request.priority != producer.request.priority)
      continue;
    const uint32_t resumeBoundary =
        waiter.admissionProbe ? waiter.admissionProbe->cachedTokens() : 0;
    if (const uint32_t boundary = awaitedSharedBoundary(waiter, resumeBoundary, producer))
      awaited = std::min(awaited, boundary);
  }
  return awaited;
}

bool Engine::admit(Request &active, double now) {
  const bool resuming = scheduler_.suspended(active.request.id);
  ModelRequest modelRequest = active.request.modelView();
  modelRequest.prompt = active.exactTokens;
  CacheLookup lookup = uncached(active) ? CacheLookup{}
                                        : cache_.lookup(modelRequest.prompt, promptIdentity(active.request),
                                                        active.admissionProbe ? &*active.admissionProbe : nullptr);
  // A start earlier in this pass may have reclaimed a probed state.
  // Count only the chain this lookup still restores when pricing the lane.
  if (active.admissionProbe && active.admissionProbe->cachedTokens() != lookup.resumeBoundary())
    cache_.refresh(*active.admissionProbe, modelRequest.prompt, promptIdentity(active.request));
  // Only unstarted requests wait for a resident producer. Recheck planned
  // boundaries each step so producer loss leaves no stale dependency or lease.
  if (!resuming && pendingSharedPrefill(active, lookup.resumeBoundary())) {
    deferWait(active);
    scheduler_.waitForPrefix(active.request.id);
    return false;
  }
  if (awaitsPixels(active, lookup.resumeBoundary()))
    return active.finalized;
  // A prefix or pixel wait is not an attempt: a refusal stands until the next
  // one.
  active.refusedResources = false;
  // Each attempt to start a request decides where its KV lives, the
  // placement admission made for it (admitQueued), and a resume keeps it;
  // each bounds its output afresh, so a bound an attempt that did not start
  // set does not outlive it. A Resident resume meets no bound again, and
  // keeps the one memory set at its start. A Spill request commits the SSD
  // cache's quota for the pages it publishes once it holds its lane.
  if (!resuming || active.kvMode == KvMode::Spill)
    active.outputLimit = active.request.maxNewTokens;
  if (!resuming)
    active.kvMode = *active.placement;
  // A request is in service when no other lane is resident
  // (anotherResident): the host exempts it once nothing in place meets it,
  // and it takes up to what is in use. Beside a resident lane it is a start,
  // which takes only the cache nothing in use holds, the model's caches it
  // rebuilds on use among them, and waits for that lane: never a command
  // between its passes, whose lanes are resident, which only the prefill that
  // supersedes it takes as it runs (ClaimSpec::supersedes).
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
  // A start in memory, placed so or turned so where the SSD cache cannot
  // take it, is refused at once where its images cannot fit beside it.
  if (!resuming && active.kvMode == KvMode::Resident)
    if (std::optional<LaneEnd> refusal = imagesFit(active, lookup.resumeBoundary())) {
      settle(active, std::move(*refusal));
      return true;
    }
  modelRequest.maxNewTokens = active.outputLimit;
  const auto begin = [&] {
    modelRequest.restoredTokens = lookup.resumeBoundary();
    return resuming ? model_.resume(modelRequest) : model_.begin(modelRequest);
  };
  auto state = allocate(begin, spec, Refusal::Waits);
  // The request's own lease goes only when nothing else can free memory
  // (judge() says Fail: no other lane is resident, nothing is pending or in
  // flight, the host is not refusing). It then starts without the pin rather
  // than wait for ever, and looks up again once it holds its lane, so a state
  // the ledger wrote to disk is restored, not recomputed, and one the claim
  // took is reported lost where the KV it matched is left (Cache::lookup).
  // Without the pin a lane in memory, a resume's too, encodes again the
  // images its prefix held: where they cannot fit beside its KV, it fails
  // as a start whose images do not fit, and the prefix stays cached.
  bool droppedLease = false;
  if (!state.admission.granted() && lookup.state && memoryDenied(state.admission) &&
      judge(state.denial, active.request.id) == Verdict::Fail) {
    if (active.kvMode == KvMode::Resident)
      if (std::optional<LaneEnd> refusal = imagesFit(active, 0)) {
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
    // Without a free lane the request waits for one; only memory it could
    // not get may fail it.
    if (state.admission.failure == StateFailure::MemoryPressure) {
      if (judge(state.denial, active.request.id) == Verdict::Fail) {
        settle(active, capacityExhausted(active, "request state",
                                         state.admission.allocationFailure));
        return true;
      }
      waitForResources(active, now, state.denial);
      return false;
    }
    scheduler_.waitForResources(active.request.id);
    deferResourceRetry(active, now, state.denial, state.admission.failure);
    return false;
  }
  const uint64_t requestId = active.request.id;
  cache_.beginRequest(requestId, active.kvMode);
  active.lane = *state.admission.lane;
  active.admission = ++admissions_;
  if (droppedLease && !uncached(active))
    lookup = cache_.lookup(modelRequest.prompt, promptIdentity(active.request));
  // The commitment covers the chain it restores too, once the lookup is
  // final, beside the copies on it the quota counts once the start holds
  // them. Writes a reclaim started may have taken the quota admitSpill
  // found, or the chain found again may have fewer copies: the start waits.
  const Cache::ChainCopies copies = commits ? cache_.chainCopies(chainEnd(lookup)) : Cache::ChainCopies{};
  if (commits && !cache_.commitSpill(requestId, spillPages(active, copies.copied), copies)) {
    vacateLane(active, resuming);
    waitForResources(active, now, {.diskQuota = true});
    return false;
  }
  const uint32_t resumeBoundary = lookup.resumeBoundary();
  active.diskRestoredTokens = cache_.diskOnlyTokens(chainEnd(lookup));
  // The matched chain first, then the first work's pages for a lane that
  // will not go through ordinary prefill admission before it runs: one
  // that resumes, or one that waits for a restore. As for its lane, beside
  // a resident request its pages wait for the host.
  Allocation<TokenAdmission> kv;
  const uint64_t workEnd = resuming && active.kvMode == KvMode::Resident
                               ? active.resumeKvTargetTokens
                               : uint64_t{resumeBoundary} + 1;
  if (lookup.state)
    kv = allocate([&] { return cache_.restoreRequest(requestId, lookup, heldPages(active), workEnd); },
                  spec, Refusal::Waits);
  const bool restoring =
      lookup.state && (!lookup.state->state()->resident() ||
                       cache_.kvRestoreStatus(requestId) == KvRestoreStatus::Pending);
  if (kv.admission.granted() && (resuming || restoring)) {
    // Its new pages past the chain it restored come cleared: a resume's
    // replay writes them in chunks that may end inside any of them. A
    // Resident lane that resumes takes the KV target it was suspended with
    // at once. A Spill lane takes the first work's page, as a start that
    // waits for its restore does: its replay takes Full pages a command at a
    // time (prepare), written through as its output's were.
    kv = allocate([&] { return cache_.ensureTokens(requestId, workEnd, resumeBoundary, heldPages(active)); },
                  spec, Refusal::Waits);
  }
  if (!kv.admission.granted()) {
    // The host continuation survives this failed admission. No recurrent
    // state restore or replay has run, and all temporary leases are freed.
    vacateLane(active, resuming);
    const Verdict verdict = judge(kv.denial, requestId);
    if (verdict == Verdict::Fail && !restoring) {
      settle(active, capacityExhausted(active, "KV target", kv.admission.allocationFailure,
                                       pageShortfall(kv.admission)));
      return true;
    }
    // A refused restore waits and retries, its prefix kept, as any queued
    // start does.
    waitForResources(active, now, kv.denial);
    return false;
  }
  // Admitted, it waits for nothing. Its lane's image rows hold the pixels it
  // staged, which it lets go of: a later start or resume asks for those it
  // needs again (awaitsPixels).
  active.resourceWait = {};
  governor().ledger().setWaiting(active.claim.id, false);
  for (ImageSpan &span : active.request.images)
    span.pixelsOmitted = true;
  std::vector<uint8_t>().swap(active.request.imagePixels);
  DraftContextPlan draft = configureDraftStatePlan(
      active, resumeBoundary, lookup.junctionBoundary);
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
  // The blocks a resume restores past those the request published are blocks
  // another request computed, which its replay reads; the chain a start
  // restores is its cached prefix instead. Either way the restored chain is
  // the request's from the start of this residency.
  if (resuming && resumeBoundary > active.publishedTokens)
    active.unreadDeduplicatedKvTokens += resumeBoundary - active.publishedTokens;
  active.publishedTokens = std::max(active.publishedTokens, resumeBoundary);
  if (resuming)
    scheduler_.resumeFromResources(active.request.id, resumeBoundary, active.replayTokens);
  active.latestCheckpoint = {};
  active.unprovenState.reset();
  // A start shows whether its conversation renders replies back; a
  // suspended lane's resume, through its own reply, shows nothing.
  if (!resuming)
    active.rendersReplies = lookup.rendersReply;
  if (lookup.state) {
    active.unprovenState = lookup.state->kvBlock();
    active.latestCheckpoint = cache_.checkpointState(lookup.state->kvBlock());
    // A start from a reply's tail goes on from that reply: its tail retires.
    const auto tail = std::ranges::find(replyTails_, active.latestCheckpoint.kvBlock,
                                        [](const ReplyTail &each) { return each.point.kvBlock; });
    if (!resuming && tail != replyTails_.end())
      retireReplyTail(tail->request);
    // A restored replay point of the prompt already has the ordinary state
    // the lane needs, in whichever tier holds it: a promotion that found no
    // cache slot leaves it on disk. Other restored progress points, the end of
    // a resumed lane's generated history among them, retain their rolling
    // lifetime.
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
  // A request whose output a start or a resume bounds counts once. A lane
  // bounded before it converts started Spill and never converts, so its
  // first bound tells whether it counts as a converted lane's too.
  if (!active.boundCounted && active.outputLimit < active.request.maxNewTokens) {
    active.boundCounted = true;
    ++counters_.spill.bounded;
    counters_.spill.convertedBounded += active.converted;
  }
  if (resuming) {
    active.resumeKvTargetTokens = 0;
    active.replaying = true;
    ++counters_.resourceResumptions;
    return;
  }
  scheduler_.resourcesReady(active.request.id, resumeBoundary);
  if (!uncached(active))
    cache_.recordLookup(lookup);
  // A state no RAM holds is the SSD cache's copy (Cache::recordLookup).
  const StateSource source = !lookup.state ? StateSource::None
                             : lookup.state->state()->resident() ? StateSource::Memory
                                                                       : StateSource::Disk;
  const auto [reuseEnd, reuseEndTokens] = endOfReuse(lookup, std::exchange(active.failedRestoreTokens, 0));
  events_.started(active.request.id,
                  {resumeBoundary, lookup.kvBoundary, source, lookup.lostState, reuseEnd, reuseEndTokens},
                  *active.lane);
  if (config_.logReuseDivergence && !uncached(active))
    if (const auto parted = cache_.divergence(active.exactTokens, promptIdentity(active.request))) {
      const auto ids = [](std::span<const uint32_t> tokens) {
        std::string text;
        for (const uint32_t token : tokens.first(std::min<size_t>(tokens.size(), 8)))
          text += ' ' + std::to_string(token);
        return text.empty() ? std::string(" none") : text;
      };
      logLine("Reuse divergence · request ", active.request.id, " · cached ", resumeBoundary, " · KV ",
              lookup.kvBoundary, " · page ", parted->page, " · token ", parted->position, " · cached ids",
              ids(parted->cached), " · prompt ids", ids(std::span(active.exactTokens).subspan(parted->position)));
    }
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
    // The state's read must drain before its lane is reused; KV restores
    // belong to their blocks and outlive a request that gives up.
    if (ticket && !ticket->ready()) continue;
    const KvRestoreStatus kv = cache_.kvRestoreStatus(id);
    if (!active.pendingEnd && kv == KvRestoreStatus::Pending) continue;
    // A state read that landed beside a command in flight waits for the
    // command to end, where the claim of its RAM copy may take units:
    // its lane joins no command before that.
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
    // The prefix could not be brought back. What failed is gone from the
    // cache, so the next attempt matches the prefix that remains.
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
  // Optional, with no command in flight (pollRestores): without the copy
  // the restore reads the state from disk.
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

DraftContextPlan Engine::configureDraftStatePlan(Request &active,
                                                 uint32_t stateBoundary,
                                                 uint32_t junctionBoundary) {
  if (!active.stateBoundaries.empty() || active.stateBoundaryCursor != 0) {
    throw std::logic_error("request already has a composite-state plan");
  }
  const uint32_t latestReplayBoundary = replayStateBoundary(active);
  // Plan draft windows before prefill; arbitrary chunk ends do not carry a
  // complete draft state, the point the lane resumes from does. Progress
  // points remain disposable after restoration.
  for (const uint32_t checkpoint : plannedCheckpoints(
           stateBoundary, latestReplayBoundary, config_.prefillCheckpointTokens)) {
    addStateBoundary(active, stateBoundary, checkpoint, true, true);
  }
  if (junctionBoundary >= stateBoundary + kMinimumJunctionGain)
    addStateBoundary(active, stateBoundary, junctionBoundary, false, true);
  // The head's end, so that the next conversation sharing the head resumes there on first use. An ordinary state,
  // which a reclaim writes to the SSD as any other; it keeps the lane's last checkpoint cached (keepsCheckpoint) for
  // a head differing inside its last page. Its gain is the whole head, so a head under the 2048-token window keeps one.
  if (const uint32_t head = headBoundary(active); head > stateBoundary)
    addStateBoundary(active, stateBoundary, head, false, true);
  addStateBoundary(active, stateBoundary, latestReplayBoundary,
                   latestReplayBoundary != promptReplayBoundary(active), true);
  // A resumed lane below its prompt's replay point lost that state; it
  // rebuilds the one its conversation's next turn resumes from on the way.
  addStateBoundary(active, stateBoundary, promptReplayBoundary(active), false, true);

  static_cast<void>(addSharedPrefillBoundaries(active, stateBoundary, true));
  return pendingDraftStatePlan(active, stateBoundary);
}

bool Engine::addStateBoundary(Request &active, uint32_t after, uint32_t tokens,
                              bool disposable, bool completeAfter) {
  // A state past the replay boundary would lie inside the generation prompt,
  // which a later request may not share.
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
    return false;
  }
  // The draft plan captures a new boundary's window from the planned
  // boundary before it, from `after` when the lane's draft state is
  // complete there, or whole past `after` (planDraftContext).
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
    // A request finalized earlier in this admission pass is still listed
    // until the pass ends.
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
  const auto point = active.latestCheckpoint;
  return point && std::any_of(requests_.begin(), requests_.end(), [&](const auto &entry) {
           const auto &peer = entry.second;
           return &peer != &active && !peer.finalized &&
                  peer.latestCheckpoint.kvBlock == point.kvBlock &&
                  peer.latestCheckpoint.publication == point.publication;
         });
}

bool Engine::checkpointReclaimable(const Request &active) const {
  // A pin keeps a state out of every victim choice, in either tier.
  const StateCheckpoint point = active.latestCheckpoint;
  return point && cache_.checkpointState(point.kvBlock).publication == point.publication &&
         !cache_.checkpointPinned(point);
}

bool Engine::checkpointPinned(const Request &active) const {
  return !checkpointShared(active) && cache_.checkpointPinned(active.latestCheckpoint);
}

bool Engine::retireCheckpoint(Request &active) {
  // Shared progress points remain disposable under memory pressure, but a
  // lane's normal rolling replacement must not retire its peer's recovery point.
  if (!checkpointShared(active) && !cache_.retireCheckpointState(active.latestCheckpoint))
    return false;
  active.latestCheckpoint = {};
  return true;
}

void Engine::retireReplyTail(uint64_t request, size_t beyond) {
  const auto own = [&](const ReplyTail &tail) { return tail.request == request; };
  while (static_cast<size_t>(std::ranges::count_if(replyTails_, own)) >= beyond)
    retireTailState(static_cast<size_t>(std::ranges::find_if(replyTails_, own) - replyTails_.begin()));
}

void Engine::retireTailState(size_t index) {
  const StateCheckpoint point = replyTails_[index].point;
  replyTails_.erase(replyTails_.begin() + static_cast<std::ptrdiff_t>(index));
  // A lane that holds it as its recovery point retires it as it rolls.
  if (std::none_of(requests_.begin(), requests_.end(), [&](const auto &entry) {
        return !entry.second.finalized && entry.second.latestCheckpoint.kvBlock == point.kvBlock &&
               entry.second.latestCheckpoint.publication == point.publication;
      }))
    static_cast<void>(cache_.retireCheckpointState(point));
}

void Engine::publishCommittedBlocks(Request &active, uint32_t committedTokens) {
  if (uncached(active))
    return;
  // A replay owns only the complete pages published before suspension.
  const uint32_t replayed = std::min(committedTokens, active.publishedTokens);
  cache_.publishCommittedBlocks(active.request.id, active.exactTokens, replayed,
                                promptIdentity(active.request));
  active.unreadDeduplicatedKvTokens += cache_.publishCommittedBlocks(
      active.request.id, active.exactTokens, committedTokens, promptIdentity(active.request));
  // Each block its decode published wholly past the prompt is its reply's,
  // captured at or not: a prompt that matches one renders 32 reply tokens
  // back token for token. One shared with the prompt shows nothing, as a
  // client that drops reasoning renders a think opener the same: a reply
  // that fills no whole block (under 32 to 63 tokens) stays opportunistic,
  // its follow-up prefilling at most that many tokens again.
  const uint32_t replyBlock = (active.promptTokens + KvCache::pageTokens - 1) / KvCache::pageTokens;
  cache_.noteReply(active.request.id, std::max(active.publishedTokens / KvCache::pageTokens, replyBlock));
  cache_.noteReplyStart(active.request.id, active.promptTokens);
  const uint32_t published = committedTokens / KvCache::pageTokens * KvCache::pageTokens;
  active.publishedTokens = std::max(active.publishedTokens, published);
}

void Engine::publishReachedStateBoundaries(
    Request &active, uint32_t promptProcessed, std::span<const LaneCapture> captures,
    std::span<const std::shared_ptr<const CompositeState>> states, double now) {
  bool checkPeers = active.peersThrough != counters_.submitted;
  // The lane's draft state is complete at its progress when the command
  // ended at a boundary.
  bool endedAtBoundary = false;
  size_t captured = 0;
  while (active.stateBoundaryCursor < active.stateBoundaries.size() &&
         active.stateBoundaries[active.stateBoundaryCursor].tokens <=
             promptProcessed) {
    const Request::StateBoundary objective =
        active.stateBoundaries[active.stateBoundaryCursor++];
    // The command captured the state of every boundary it reached, but some
    // checkpoints inside it (below) and one at its end whose buffers were
    // refused (reserveCaptures): refused while the lane held a checkpoint,
    // that state is taken from the lane now (fromLane).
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
      // A checkpoint the command did not capture: a later state of it
      // retires the checkpoint once published, or a state that keeps it
      // (keepsCheckpoint) took its buffers.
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
  // Late siblings extend the remaining plan after a command that reached a
  // boundary, and after any other once a request was submitted since the
  // lane last looked among its peers (peersThrough), so a sibling that
  // arrives before the lane's first boundary gets its junction too; both
  // bound how often the peers are compared. They extend it only with a
  // boundary whose whole draft window can still be captured
  // (addStateBoundary).
  if (checkPeers && addSharedPrefillBoundaries(active, promptProcessed, endedAtBoundary))
    model_.setDraftContextPlan(
        active.request.id, pendingDraftStatePlan(active, promptProcessed));
  if (active.stateBoundaryCursor == active.stateBoundaries.size()) {
    active.stateBoundaries.clear();
    active.stateBoundaryCursor = 0;
  }
}

bool Engine::publishStateBoundary(Request &active, Request::StateBoundary objective,
                                  std::shared_ptr<const CompositeState> state, bool recycled,
                                  bool fromLane, double now) {
  const bool checkpoint = objective.disposable;
  // The conversation's next turn resumes from the prompt's replay point. A
  // rebuilt replay point counts as a replay-state publication, not a
  // junction.
  const bool replay = !checkpoint && objective.tokens == promptReplayBoundary(active);
  // It, the head's state and a reply's state of no bytes, whose tail the
  // reply's later states share, keep the lane's checkpoint cached.
  const bool tailed = checkpoint && objective.tokens > active.promptTokens && state && !state->bytes();
  const bool keeps = keepsCheckpoint(active, objective) || tailed;
  uint64_t &failures = checkpoint ? counters_.checkpointPublicationFailures
                       : replay   ? counters_.replayStatePublicationFailures
                                  : counters_.junctionMaterializationFailures;
  uint64_t &publications = checkpoint ? counters_.checkpointPublications
                           : replay   ? counters_.replayStatePublications
                                      : counters_.junctionMaterializations;
  const uint64_t block = cache_.blockAt(active.request.id, objective.tokens);
  // A windowed layout's state restores only through its tail's window
  // units, which the lane that computed them, or holds them in its window,
  // gives the blocks that hold none. The tail is held until the state holds
  // it, through the checkpoint that retires below and the room made for it.
  const Cache::TailHold tail(cache_, block, active.request.id);
  if (!tail) {
    ++failures;
    return false;
  }
  // The state is in use before any of the ways below keeps it, so each of
  // them makes room as work in use.
  if (replay)
    active.replayPoint = cache_.useState(block);
  if (cache_.reuseCompositeState(block, checkpoint)) {
    // The captured state goes back to the model's pool.
    ++counters_.deduplicatedStatePublications;
  } else {
    // A capture already has its own buffers. Retire its predecessor only
    // after publication, even when both copies are in RAM. Only a snapshot
    // from the lane can need those buffers to publish at all. A restore
    // lease on the previous checkpoint still prevents rolling it forward.
    if (checkpoint && checkpointPinned(active)) {
      ++failures;
      return false;
    }
    // The command has completed, so the state it ended at for its lane's
    // checkpoint is taken from the lane now. The replay point and the
    // head's state keep that checkpoint only beside buffers of their own;
    // refused them, each takes the checkpoint's unless a peer still holds
    // it. Then what the ledger frees for the state's claim (stateClaim).
    if (fromLane) {
      const bool resident = cache_.stateResident(active.latestCheckpoint.kvBlock);
      if (!keeps && resident)
        static_cast<void>(retireCheckpoint(active));
      // An uncontended replay claim at the device limit first lets the
      // ledger take a cheaper idle state (Cache::cheaperIdlePoint); the
      // checkpoint retires once that falls short, refused again or with
      // nothing freed now.
      bool spared = false;
      const auto attempt = [&] {
        state = model_.snapshot(active.request.id);
        if (!state && keeps && resident && active.latestCheckpoint && !checkpointShared(active)) {
          const Need refusal = governor().need(active.claim.id);
          spared = !spared && replay && refusal.bytes && !refusal.hostRefused && uncontended(active.request.id) &&
                   cache_.cheaperIdlePoint(active.request.id, active.latestCheckpoint.kvBlock);
          if (!spared && retireCheckpoint(active))
            state = model_.snapshot(active.request.id);
        }
        return StateBuffers{.ok = state != nullptr};
      };
      const ClaimSpec claim = stateClaim(
          active, checkpoint ? StateClass::Checkpoint : replay ? StateClass::InUse : StateClass::Ordinary, false);
      recycled = allocate(attempt, claim, Refusal::Settled).freed && state;
      if (spared && !state)
        static_cast<void>(allocate(attempt, claim, Refusal::SettledOnce));
    }
    if (state) {
      cache_.publishCompositeState(block, std::move(state), checkpoint, active.request.id);
      ++publications;
      if (recycled)
        ++counters_.recycledStatePublications;
    } else if (cache_.reuseStoredState(block, checkpoint)) {
      // No cache slot takes a RAM copy of a state already on disk.
      ++counters_.deduplicatedStatePublications;
    } else if (model_.canSnapshotToDisk() &&
               cache_.publishStateToDisk(
                   block,
                   [&](std::function<void()> completion) {
                     return model_.snapshotToDisk(active.request.id, std::move(completion));
                   },
                   checkpoint, active.request.id)) {
      // No cache slot holds the state; the tier takes it from the lane.
      ++counters_.diskStatePublications;
      ++publications;
    } else {
      ++failures;
      return false;
    }
  }
  // The previous recovery point, if the lane still holds one, retires now,
  // except at the prompt's replay point and the head's state: there it
  // stays cached, as disposable as any checkpoint, for a later request that
  // shares the prompt up to it but not up to that state, as a conversation
  // whose head ends in text of its own does not share the head's last
  // page. The lane holds it until this state is published; a refused
  // publication leaves it the lane's recovery point, unless it retired
  // above to give this state its buffers.
  if (!keeps)
    static_cast<void>(retireCheckpoint(active));
  // A reply's state of no bytes keeps the states before it only as far as
  // its tail: the one that leaves the tail retires, and the oldest of all
  // the tails beyond kReplyTails of them.
  if (tailed && active.latestCheckpoint && active.latestCheckpoint.kvBlock != block) {
    replyTails_.push_back({active.latestCheckpoint, active.request.id});
    retireReplyTail(active.request.id, kReplyTailStates);
    if (replyTails_.size() > kReplyTails * (kReplyTailStates - 1))
      retireTailState(0);
  }
  active.latestCheckpoint = checkpoint ? cache_.checkpointState(block)
                                       : StateCheckpoint{};
  // The head's state goes to write-behind as a head, which new conversations
  // start from whether or not this one goes on from it.
  if (objective.tokens == headBoundary(active))
    cache_.noteHead(block);
  if (!checkpoint)
    writeBehind_.published(block, objective.tokens, now, objective.tokens == headBoundary(active));
  return true;
}

bool Engine::publishReply(Request &active, uint32_t tokens, std::shared_ptr<const CompositeState> state,
                          bool recycled, double now) {
  if (uncached(active))
    return false;
  // A peer or an identical earlier turn can already hold a checkpoint here.
  const bool fresh = !cache_.checkpointState(cache_.blockAt(active.request.id, tokens));
  if (!publishStateBoundary(active, {.tokens = tokens, .disposable = true}, std::move(state), recycled, false, now) ||
      !fresh)
    return false;
  cache_.markReply(active.latestCheckpoint);
  return true;
}

Engine::Prepared Engine::prepare(const BatchPlan &plan, std::vector<ModelBatchItem> &items,
                                 std::vector<std::vector<LaneCapture>> &captures, std::vector<uint64_t> &excluded,
                                 bool supersedes, double now) {
  const bool prefill = plan.kind == WorkKind::Prefill;
  const bool spill = config_.spill.capable;
  const PlanContext context{.prefill = prefill, .supersedes = supersedes, .now = now};
  // What the plan was made from that preparing it may change: each lane's
  // KV mode and whether its history held Index pages, and the command
  // between its passes.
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
  // The Index runway refills, as at the tick's start, before any lane grows.
  spillLanded(false);
  // A command's later passes run its items again: their lanes hold what
  // they need, and only their page tables may have changed, as moves
  // between commands rewrite them.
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
  // A claim that took the command between its passes (EngineVictims) leaves
  // a plan made beside it: planning starts again at once, the memory the
  // lanes were granted kept.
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
  // The model's memory for reads of the KV only the SSD cache holds: a
  // decoding lane's floor of the hot block cache, or the staging of a
  // prefill's history up to the command's end, for a lane whose history
  // holds Index pages, or may gain them before a later pass of the command
  // (gainsIndexPages), as a pass streams what it holds then. It is reserved
  // once every lane has its KV, since a lane's growth may release the pages
  // of lanes admitted before it (EngineVictims::releases).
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
  // A lane that runs is waiting for nothing, its claim either, once every
  // lane's memory for the command is decided; one refused waits for what
  // refused it, beside the lanes that run or alone: memory on its way back,
  // which its claim holds against the claims ranked below it (syncClaims),
  // or memory nothing returns, for which it holds nothing.
  for (const BatchItem &scheduled : admitted) {
    Request &runs = request(scheduled.requestId);
    runs.resourceWait = {};
    governor().ledger().setWaiting(runs.claim.id, false);
  }
  for (const Denied &entry : denied)
    noteRefusal(request(entry.requestId), now, entry.denial);
  // A lane refused the model's memory for its reads of spilled KV, which no
  // transfer in flight returns, takes it from the lane that yields first, as
  // when no lane fits, if that lane holds its memory outside this command
  // and yields before the refused one. The other lanes do not share that
  // refusal: run without the lane while they fit, they would leave it
  // refused for as long as they run. A lane refused its KV waits while they
  // fit, since they grow too and are refused in turn.
  if (Request *const yielding = laneToYield();
      yielding && std::ranges::none_of(plan.items, [&](const BatchItem &item) {
        return item.requestId == yielding->request.id;
      })) {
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
  // A lane refused leaves the plan: the others are planned again without
  // it, keeping what they were granted. So does a lane that converted to
  // Spill, or took Index pages by a release, while the command took shape.
  if (!denied.empty()) {
    for (const Denied &entry : denied)
      excluded.push_back(entry.requestId);
    return Prepared::Replan;
  }
  if (reshaped())
    return Prepared::Replan;
  // A lane whose command reaches the state a waiting request starts from, or
  // a state boundary whose capture is refused, ends there: it is planned
  // again with its rows up to it, which the others may fill. The first is
  // known before any state's buffers are taken.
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
    // What a plan sent back took for the same rows, it takes again.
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
  // Sent back, each lane keeps what it took for its rows, which a plan made
  // again that runs it so takes without asking for it again. A claim of a
  // capture that took the command between its passes sends it back too.
  if (cut || reshaped() || commandTaken()) {
    for (size_t index = 0; prefill && index < plan.items.size(); ++index)
      request(plan.items[index].requestId).keptCaptures = Request::KeptCaptures{
          plan.items[index].promptOffset, ends[index], std::move(states[index]), std::move(captures[index])};
    return Prepared::Replan;
  }
  // A decoding lane reserves the state its cycle captures
  // (reserveReplyCapture), which takes what frees at once once a page.
  for (size_t index = 0; !prefill && plan.decodeStage == DecodeStage::Regular && index < plan.items.size();
       ++index)
    reserveReplyCapture(request(plan.items[index].requestId), states[index], captures[index], supersedes);
  // The items come last: making room for a state's buffers may move KV
  // pages out of an extent, which rewrites the page lists of the lanes
  // on them.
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
  // A lane reads spilled history where it holds Index pages, a candidate
  // where its restore comes back with them (Cache::restoresIndexPages), and
  // under --kv-spill always every Spill lane, whose pages move as their
  // copies land.
  const auto spills = [&](KvMode mode) { return config_.spill.always && mode == KvMode::Spill; };
  for (const auto &[id, active] : requests_)
    if (active.lane && scheduler_.phase(id) == Phase::Prefill)
      shapes.push_back({.requestId = id,
                        .indexPages = cache_.indexPages(id),
                        .gainsIndexPages = gainsIndexPages(active.kvMode, scheduler_.promptProcessed(id)),
                        .rowCap = active.rowCap.value_or(std::numeric_limits<uint32_t>::max()),
                        .spill = spills(active.kvMode) || cache_.holdsIndexPages(id),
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
    return active.admissionProbe ? active.admissionProbe->cachedTokens() : 0;
  }
}

uint32_t Engine::generatedTokens(const Request &active) noexcept {
  return static_cast<uint32_t>(active.exactTokens.size() - active.promptTokens) +
         (active.sentFirstToken ? 1 : 0);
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
  // A pass before the command's last commits nothing, proves nothing and
  // ends no lane.
  const bool beforeLastPass = plan.kind == WorkKind::Prefill && plan.pass + 1 < plan.passes;
  std::vector<StepResult> schedulerResults;
  schedulerResults.reserve(results.size());
  uint32_t inputTokens = 0;
  uint32_t outputTokens = 0;
  uint32_t draftedTokens = 0;
  uint32_t acceptedDraftTokens = 0;
  // Blocks whose tier copies a lane could not read.
  std::vector<uint64_t> unreadable;
  for (size_t index = 0; index < results.size(); ++index) {
    const ModelStepResult &result = results[index];
    const BatchItem &item = plan.items[index];
    if (result.requestId != item.requestId) {
      throw std::logic_error("model result order changed");
    }
    Request &active = request(result.requestId);
    // The model rejected this lane's own numerical result. A model that
    // accepts more draft tokens than it drafted, or emits a token outside the
    // vocabulary, without reporting it fails the lane the same way (a model
    // reports its non-finite rows itself).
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
    // KV the lane read could not be read back from the SSD cache: it ends,
    // as a retry recomputes that KV, and its copies are given up below. Its
    // result says nothing of the state it restored. Otherwise a damaged
    // state is one way to an invalid result: the state the request restored
    // goes, unless an earlier step computed from it was finite. An earlier
    // cancellation or deadline of the same lane still stands.
    if (!result.unreadableKvBlocks.empty()) {
      unreadable.insert(unreadable.end(), result.unreadableKvBlocks.begin(),
                        result.unreadableKvBlocks.end());
      deferEnd(active, {LaneOutcome::KvUnreadable, std::string(kKvUnreadableMessage)});
    } else if (!invalid.empty()) {
      if (active.unprovenState)
        cache_.invalidateState(*active.unprovenState);
      deferEnd(active, {LaneOutcome::ModelResultInvalid, std::move(invalid)});
    }
    // A lane that ended meanwhile stays in the command to its last pass.
    if (beforeLastPass) {
      schedulerResults.push_back({active.request.id, 0, false, result.nextDecodeStage});
      continue;
    }
    active.unprovenState.reset();
    if (active.pendingEnd) {
      // An in-flight Metal command cannot be revoked safely. Its provisional
      // writes remain invisible, but a cancelled, deadline-expired or
      // model-rejected request must not publish cache state or emit output
      // when that command drains; the states it captured go back to the
      // model's pool.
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
      inputTokens += result.consumedPromptTokens;
      if (active.replaying && item.promptOffset < active.replayCountEnd)
        counters_.resourceReplayTokens += std::min(promptProcessed, active.replayCountEnd) - item.promptOffset;
      if (promptProcessed == active.replayTokens)
        active.replaying = false;
      // The model captured every state but one taken from the lane, last.
      const std::vector<LaneCapture> &reached = captures[index];
      const bool fromLane = !reached.empty() && reached.back().fromLane;
      if (result.capturedStates.size() + fromLane != reached.size())
        throw std::logic_error("model returned mismatched captured states");
      publishCommittedBlocks(active, promptProcessed);
      publishReachedStateBoundaries(active, promptProcessed, captures[index],
                                    result.capturedStates, now);
      // Recovery may replay an already reported prefix, including generated
      // history.
      const uint32_t processed = std::min(promptProcessed, active.promptTokens);
      if (active.request.returnProgress &&
          processed > active.reportedPromptTokens) {
        active.reportedPromptTokens = processed;
        events_.promptProgress(active.request.id, processed);
      }
    }
    if (!result.outputTokens.empty()) {
      active.exactTokens.insert(active.exactTokens.end(),
                                result.outputTokens.begin(),
                                result.outputTokens.end());
      outputTokens += static_cast<uint32_t>(result.outputTokens.size());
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
      draftedTokens += result.draftedTokens;
      acceptedDraftTokens += result.acceptedDraftTokens;
      active.speculation.draftedTokens += result.draftedTokens;
      active.speculation.acceptedDraftTokens += result.acceptedDraftTokens;
      active.speculation.cycles += result.draftedTokens != 0;
      // A terminal anchor is emitted without a target KV row; it never enters
      // a cached block.
      const uint32_t storedTokens =
          static_cast<uint32_t>(active.exactTokens.size()) -
          result.outputTokensWithoutKv;
      publishCommittedBlocks(active, storedTokens);
      // The state of the page the cycle's retained rows reached, if it
      // captured one: a rolling checkpoint of the reply, which retires the
      // one before it, and an opportunistic one (Cache::markReply), which
      // frees first and is never written. The lane's next one replaces it a
      // page on, and the last one serves only a next prompt that renders the
      // reply back token for token (Engine::finish).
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
    // Score requests carry maxNewTokens == 0; only the model's finished flag
    // on the final prompt chunk completes them. A request whose output the
    // SSD cache's quota or memory bounded ends at that bound.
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
                                static_cast<uint32_t>(result.outputTokens.size()),
                                plan.kind == WorkKind::Prefill &&
                                    item.promptOffset + result.consumedPromptTokens <= active.replayCountEnd});
    if (waitsForMask(result.nextDecodeStage)) {
      events_.maskRequested({active.request.id, {}, {}});
      active.maskRequestedMilliseconds = now;
    }
  }
  // No later lookup matches a block whose copy could not be read; a lane
  // holding it keeps the copy until it ends.
  std::ranges::sort(unreadable);
  const auto repeated = std::ranges::unique(unreadable);
  unreadable.erase(repeated.begin(), repeated.end());
  for (const uint64_t block : unreadable)
    cache_.poisonCopy(block);
  // Spill requests' new pages are written as they publish them.
  if (config_.spill.capable)
    static_cast<void>(cache_.writeThrough());
  const double wallMilliseconds = sample.wallMilliseconds;
  // A prefill unit ran in the gaps of the lanes that have sent tokens.
  if (plan.kind == WorkKind::Prefill)
    for (auto &[id, active] : requests_)
      if (!active.finalized && active.lastTokenMilliseconds &&
          std::ranges::none_of(plan.items, [&](const BatchItem &item) { return item.requestId == id; })) {
        active.gapSince.prefillMilliseconds += wallMilliseconds;
      }
  scheduler_.complete(plan, schedulerResults, sample, now);
  if (plan.kind == WorkKind::Prefill && plan.passes > 1)
    settleEnded(passCommand_.passCompleted(plan));
  events_.batchCompleted(plan.kind, plan.width(), inputTokens, outputTokens,
                         draftedTokens, acceptedDraftTokens, wallMilliseconds,
                         cycleMilliseconds);

  for (size_t index = 0; !beforeLastPass && index < results.size(); ++index) {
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
  return pending_ &&
         std::any_of(pending_->plan.items.begin(), pending_->plan.items.end(),
                     [id](const BatchItem &item) { return item.requestId == id; });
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
  // A request its deadline ended counts timed out, whatever end it reports.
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
  // Less Metal memory outside the server's buffers, which the limit charges
  // past the runtime reserves, fits it too: 17 MB of it on a 64 GB M5 Pro
  // serving Flash-Next.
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

// Reserve the whole missing suffix before requesting a frame. Counting
// vector capacities charges partial transfers and avoids geometric growth.
// A slow background sender must leave room for a foreground start. Within
// either budget refuse overload promptly: a waiter could outrank the very
// start whose admission would free its pixels.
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
  // Wait for input with the request's own deadline. Its previous
  // resource retry cannot start it while the pixels are missing.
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
  // An early frame needs room in addition to all the frames still due.
  if (std::ranges::find(active.pixelsAwaited, index) == active.pixelsAwaited.end()) {
    uint64_t bytes = active.request.imagePixels.size() + pixels.size();
    for (const auto pending : active.pixelsAwaited)
      bytes += images[pending].pixelBytes(patchPixels);
    if (!reservePixels(active, bytes))
      return;
  }
  // The request holds its images' pixels in span order.
  uint64_t offset = 0;
  for (uint32_t before = 0; before < index; ++before)
    offset += images[before].carriedPixelBytes(patchPixels);
  std::vector<uint8_t> &held = active.request.imagePixels;
  held.insert(held.begin() + static_cast<ptrdiff_t>(offset), pixels.begin(), pixels.end());
  images[index].pixelsOmitted = false;
  std::erase(active.pixelsAwaited, index);
}

std::optional<Engine::LaneEnd> Engine::imagesFit(const Request &active, uint32_t restoredTokens) const {
  if (active.request.images.empty() || !config_.residentTokensBeside)
    return std::nullopt;
  ModelRequest images = active.request.modelView();
  images.restoredTokens = restoredTokens;
  const uint64_t vision = model_.imageStartBytes(images);
  const uint64_t fits = config_.residentTokensBeside(vision);
  // The images' memory is reclaimable once the command that writes their
  // last rows completes (the encode drops the pixels, the rows go to the
  // cache, the encoder idles): only the tokens through it take KV beside it.
  const uint64_t end = std::ranges::max(active.request.images, {}, &ImageSpan::end).end();
  const uint64_t beside = std::min<uint64_t>(active.exactTokens.size(), end + model_.commandLimits().commandRows);
  if (beside < fits)
    return std::nullopt;
  // A prompt fits with its first output token: fewer tokens than this one's.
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
  // A lone lane judge failed: only other limits fit it. Its claim took every
  // cached unit it may take: the pages the cache holds still for no request
  // it names, since then not every cached prefix went, and why the claim
  // may not have them, as far as the engine knows it.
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
  // What memory holds it is known for a Resident lane alone: its KV and the
  // free blocks it could grow into, all its claim could take.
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
      cache_.stateResident(cache_.blockAt(id, at)) || governor().evaluate().pressure == MemoryPressure::Critical)
    return false;

  // The model returns the lane before copying its last complete page. Try once, while its KV is still held.
  std::shared_ptr<const CompositeState> saved;
  static_cast<void>(allocate(
      [&] {
        saved = model_.finishReply(id, governor().returningLane());
        return StateBuffers{.ok = saved != nullptr};
      },
      {.cls = ClaimClass::Optional, .finishingLane = true, .timing = NeedTiming::Immediate}, Refusal::SettledOnce));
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
  // Only a bound of the engine's own ends a request with Length short of
  // its output: the quota's or memory's (outputLimit), or a lone Spill
  // lane's at the wall.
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
  // A state in the shared page would save under 32 tokens at the cost of a write per turn.
  if (!reply || !active.lastTokenMilliseconds || cache_.checkpointState(reply.kvBlock).publication != reply.publication)
    return;
  const uint32_t at = cache_.stateDepth(reply.kvBlock);
  if (at < uint64_t{active.promptTokens} + KvCache::pageTokens) return;
  // A staged copy without a disk tier stays opportunistic to leave the prompt available for edits.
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
  // A suspended lane keeps its reply's newest state (Cache::keepReply), the
  // point it resumes from, which a reclaim then writes once rather than
  // drop, where it saves a point worth a write (WriteBehind::kMinimumTokens).
  if (keepContinuation &&
      active.exactTokens.size() >= promptReplayBoundary(active) + WriteBehind::kMinimumTokens)
    cache_.keepReply(active.latestCheckpoint);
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
  // An ended request holds no claim.
  active.claim.reset();
  active.maskRequestedMilliseconds.reset();
  if (active.lane || scheduler_.suspended(active.request.id)) {
    // A resident lane gives its memory back: what failed for want of it may
    // fit now, so the recovery drain ends and the next attempt finds out.
    if (active.lane)
      allocationFailed_ = false;
    vacateLane(active, false);
    signalResourceProgress();
  }
  // Every end comes here; this request's use of its replay point ends,
  // after endRequest, so that the point is stamped newer than its KV tail.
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
  // The queue for memory ends at the latest request left that waited.
  if (waited) {
    queuedThrough_.reset();
    for (auto &[_, active] : requests_)
      if (active.waitedForMemory)
        noteMemoryWait(active);
  }
  if (swept && requests_.empty()) {
    idleSinceMilliseconds_ = now;
    if (weights_)
      weights_->idleFrom(now);
  }
}

bool Engine::releaseIdleWeights(double now) {
  return weights_.value().release(now, idle(), true);
}

bool Engine::releaseWeights(double now) {
  return weights_.value().release(now, idle(), false);
}

void Engine::startIdleClock(double now) { weights_.value().idleFrom(now); }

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
  // A request that finds them released restores them: from its arrival.
  snapshot.restoring = snapshot.restoring ||
                       (snapshot.released && std::ranges::any_of(requests_, [](const auto &entry) {
                          return !entry.second.finalized;
                        }));
  return snapshot;
}

bool Engine::advanceWeights(double now) {
  // Every request not finalized waits for the weights: none starts before
  // they are back.
  std::vector<Request *> waiting;
  for (auto &[_, active] : requests_)
    if (!active.finalized)
      waiting.push_back(&active);
  if (waiting.empty() && !weights_->restoring())
    return false;
  // Every tick tries: memory the host frees comes back without a signal, and
  // the loop wakes for the requests' retries and limits.
  const WeightResidency::Step step = [&] {
    // Memory the requests waiting need, a Floor claim's: the host's margins
    // do not hold it back, critical pressure and the engine's limit refuse
    // it. Without a request it is a Start claim's, which comes back only as
    // far as the margins admit it.
    ClaimHandle claim;
    claim.governor = &governor();
    claim.id = governor().ledger().open(
        {.cls = waiting.empty() ? ClaimClass::Start : ClaimClass::Floor, .timing = NeedTiming::Immediate});
    const MemoryGovernor::Scope scope(governor(), claim.id);
    return weights_->restore(now);
  }();
  if (step.kind != WeightResidency::Step::Kind::Refused) {
    // A part that came back ends each waiting request's wait for memory: its
    // limit counts from its next refusal, by the restore or, once the weights
    // are back, by its start.
    for (Request *waiter : waiting) {
      waiter->resourceWait = {};
      scheduler_.deferAdmission(waiter->request.id);
    }
    signalResourceProgress();
    return true;
  }
  // Each waiting request waits for memory on its own clock, and fails once
  // this attempt at or past its limit was refused.
  bool failed = false;
  for (Request *waiter : waiting) {
    deferResourceRetry(*waiter, now, {.allocationFailure = step.failure});
    scheduler_.waitForResources(waiter->request.id);
    const double deadline = resourceDeadline(*waiter);
    if (deadline > 0.0 && now >= deadline) {
      settle(*waiter, {LaneOutcome::ResourceTimeout, resourceTimeoutMessage(step.failure)});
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
