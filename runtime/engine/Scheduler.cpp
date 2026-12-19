#include "engine/Scheduler.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <tuple>

namespace splash::engine {
namespace {

constexpr uint32_t kChunk = model::ExecutionLimits::prefillTokenBudget;
// The fewest rows the pair bound halves a lane's command to, and a contended
// unit's floor (Scheduler::cutRows).
constexpr uint32_t kMinimumPrefillRows = 64;
// The rows G holds before any command was measured (Scheduler::lineOf).
constexpr uint32_t kUnmeasuredRows = 512;
// A contended rest the line puts within a tenth past a unit's time runs
// whole: in two halves its prompt's first token would wait out a decode
// command and the first half's debt more, and the second half another fixed
// part.
constexpr double kWholeRest = 1.1;
// A command cuts a prompt only after whole attention tiles of its rows, or at
// the prompt's end, as a group's chunk cuts a lane (model::chunkPartRows).
// Attention tiles each sequence's rows from its first, and a sparse tile walks
// its rows' blocks together, so a row's sums, and a score's bits, follow where
// its prompt is cut (Qwen4-35B-A3B's moved up to 1.21 logprob beside a
// 54-token request). A prompt starts, and the engine cuts it at its states
// (LaneShape::rowCap), at cached pages, which hold whole tiles.
constexpr uint32_t kTileRows = SPLASH_ATTENTION_TILE_ROWS;
static_assert(kv::kPageTokens % kTileRows == 0, "a cached page holds whole attention tiles");
// `rows` up to whole tiles; down to them where they stop short of
// `remaining`, the rest of the lane's prompt.
uint32_t tilesUp(uint32_t rows) noexcept { return (rows + kTileRows - 1) / kTileRows * kTileRows; }
uint32_t tilesDown(uint32_t rows, uint32_t remaining) noexcept {
  return rows < remaining ? rows / kTileRows * kTileRows : rows;
}
// How long a request waits unserved behind a higher priority before it is
// scheduled one priority up (promoteStarved). Each promotion buys one command
// of the work above, the time it takes: a Normal and a Background request
// starved beside steady Foreground traffic cost its decode 17% on the M6's
// Flash-Next, whose commands in passes take seconds (engine-sim).
constexpr double kStarvationMilliseconds = 10'000.0;

// A command excludes at most the lanes of a full batch: a linear search.
bool listed(std::span<const uint64_t> ids, uint64_t id) noexcept {
  return std::find(ids.begin(), ids.end(), id) != ids.end();
}

bool holds(std::span<const BatchItem> items, uint64_t id) noexcept {
  return std::ranges::any_of(items, [id](const BatchItem &item) { return item.requestId == id; });
}

// The rows of an uncontended command of a lane with `remaining` rows to
// prefill: up to a chunk, or for a lane whose commands are groups of up to
// `groupRows` rows, its remaining chunks split evenly over the fewest groups
// that hold them (a short last group would pay a whole fixed part for a few
// rows).
uint32_t uncontendedRows(uint32_t remaining, uint32_t groupRows) noexcept {
  if (remaining <= kChunk || groupRows <= kChunk)
    return std::min(remaining, kChunk);
  const uint32_t chunks = (remaining + kChunk - 1) / kChunk;
  const uint32_t groups = (chunks + groupRows / kChunk - 1) / (groupRows / kChunk);
  return std::min(remaining, (chunks + groups - 1) / groups * kChunk);
}

// How `lanes` fill a command's chunks (model::commandViolation's count).
model::ChunkFill chunkFill(std::span<const model::PrefillLane> lanes) noexcept {
  model::ChunkFill fill;
  for (const model::PrefillLane &lane : lanes)
    fill.add(lane.rows);
  return fill;
}

uint64_t rowsOf(std::span<const model::PrefillLane> lanes) noexcept {
  uint64_t rows = 0;
  for (const model::PrefillLane &lane : lanes)
    rows += lane.rows;
  return rows;
}

} // namespace

Scheduler::Scheduler(SchedulerConfig config, const model::PrefillWorkSource &work)
    : config_(config), work_(work), decodeShare_(config.decodeShare) {
  if (!std::isfinite(config_.decodeGapMilliseconds) || config_.decodeGapMilliseconds <= 0.0)
    throw std::invalid_argument("the decode gap target must be positive and finite");
  if (!(config_.prefillFixedShare > 0.0 && config_.prefillFixedShare <= 1.0))
    throw std::invalid_argument("the prefill fixed share must be above none and at most all");
  if (!(config_.longPromptShare > 0.0 && config_.longPromptShare <= 1.0))
    throw std::invalid_argument("the long-prompt share must be above none and at most all");
  if (!(config_.decodeCycleBoundMilliseconds > 0.0))
    throw std::invalid_argument("the decode cycle bound must be positive");
  if (!config_.limits.commandRows || !config_.limits.maximumPasses)
    throw std::invalid_argument("a prefill command must hold a row in at least one pass");
  counters_.decodeGapTargetMilliseconds = config_.decodeGapMilliseconds;
  counters_.decodeCycleBoundMilliseconds = config_.decodeCycleBoundMilliseconds;
  counters_.longPromptShare = config_.longPromptShare;
}

void Scheduler::submit(RequestSpec request) {
  Request state;
  state.spec = std::move(request);
  state.own = state.spec.priority;
  state.order = ++order_;
  requests_.emplace(state.spec.id, std::move(state));
}

void Scheduler::promoteStarved(double now, const PassProgress *passes) {
  // A request starved for one span behind Foreground work is still below it
  // at Normal: a Background one reaches Foreground after a second span. Work
  // above that waits for its mask, as each constrained prompt's first token
  // does, is in service; a tick that finds none adds nothing, erases nothing.
  const double elapsed = now - starvationTick_.value_or(now);
  starvationTick_ = now;
  std::optional<RequestPriority> served;
  for (const auto &[_, request] : requests_)
    if ((request.phase == Phase::Prefill || request.phase == Phase::Decode || request.phase == Phase::WaitingMask) &&
        (!served || request.spec.priority < *served))
      served = request.spec.priority;
  const auto promote = [](Request &request) {
    request.spec.priority = static_cast<RequestPriority>(static_cast<uint8_t>(request.spec.priority) - 1);
    request.overtaken = request.waitedDecode = 0.0;
    request.starved = 0.0;
  };
  bool promoteCommand = false;
  for (auto &[id, request] : requests_) {
    if (terminal(request.phase) || (active_ && holds(active_->items, id)))
      continue;
    const bool below = served && *served < request.spec.priority;
    request.starved = request.starved ? *request.starved + (below ? elapsed : 0.0) : 0.0;
    if (*request.starved < kStarvationMilliseconds)
      continue;
    if (passes && holds(passes->plan.items, id))
      promoteCommand = true;
    else
      promote(request);
  }
  // A command between its passes runs at one priority: its lanes rise together, to go on
  // beside the work they waited behind; a lane's prompt above its planned priority still abandons it.
  if (promoteCommand)
    for (const auto &item : passes->plan.items)
      promote(get(item.requestId));
}

void Scheduler::resourcesReady(uint64_t id, uint32_t processed) {
  Request &request = get(id);
  if (request.phase != Phase::Queued &&
      request.phase != Phase::WaitingResources &&
      request.phase != Phase::WaitingPrefix) {
    throw std::logic_error("only queued work can be admitted");
  }
  if (processed > request.spec.prefillTokens) {
    throw std::invalid_argument("processed prompt exceeds request");
  }
  if (request.suspended) {
    throw std::logic_error("suspended request requires resumeFromResources");
  }
  request.promptProcessed = processed;
  request.rowsCounted = processed;
  request.decodeStage = DecodeStage::Regular;
  request.phase =
      processed == request.spec.prefillTokens ? Phase::Decode : Phase::Prefill;
  if (request.phase == Phase::Decode)
    promptCompleted(request);
}

void Scheduler::suspendForResources(uint64_t id) {
  Request &request = get(id);
  if (request.phase != Phase::Prefill && request.phase != Phase::Decode) {
    throw std::logic_error("only runnable resident work can be suspended");
  }
  request.suspended = true;
  request.phase = Phase::WaitingResources;
  dropStaleDecodeDebt();
}

void Scheduler::resumeFromResources(uint64_t id, uint32_t processed,
                                    uint32_t replayTokens) {
  Request &request = get(id);
  if (request.phase != Phase::WaitingResources || !request.suspended) {
    throw std::logic_error("request is not suspended for resources");
  }
  if (processed >= replayTokens)
    throw std::invalid_argument("resource replay must leave an input token");
  // The replay counts again the rows it runs that ran before it, but not
  // those it runs that were counted and never ran: an abandoned command's, or
  // the rest of a command between its passes, [promptProcessed, rowsCounted)
  // from where it starts.
  request.rowsCounted = std::max(request.rowsCounted, processed) -
                        (request.promptProcessed - std::min(request.promptProcessed, processed));
  request.promptProcessed = processed;
  request.spec.prefillTokens = replayTokens;
  request.phase = Phase::Prefill;
  request.suspended = false;
}

void Scheduler::deferAdmission(uint64_t id) {
  Request &request = get(id);
  if (request.suspended ||
      (request.phase != Phase::Queued &&
       request.phase != Phase::WaitingResources &&
       request.phase != Phase::WaitingPrefix))
    throw std::logic_error("only unstarted work can wait for scheduling");
  request.phase = Phase::Queued;
}

void Scheduler::waitForResources(uint64_t id) {
  Request &request = get(id);
  if (request.phase != Phase::Queued &&
      request.phase != Phase::WaitingResources &&
      request.phase != Phase::WaitingPrefix) {
    throw std::logic_error("resident request cannot wait before admission");
  }
  request.phase = Phase::WaitingResources;
}

void Scheduler::waitForPrefix(uint64_t id) {
  Request &request = get(id);
  if (request.suspended ||
      (request.phase != Phase::Queued &&
       request.phase != Phase::WaitingResources &&
       request.phase != Phase::WaitingPrefix)) {
    throw std::logic_error("only unstarted requests can wait for a prefix");
  }
  request.phase = Phase::WaitingPrefix;
}

void Scheduler::maskReady(uint64_t id) {
  Request &request = get(id);
  if (request.phase != Phase::WaitingMask ||
      !waitsForMask(request.decodeStage)) {
    throw std::logic_error("request is not waiting for a mask");
  }
  request.phase = Phase::Decode;
}

void Scheduler::cancel(uint64_t id) {
  Request &request = get(id);
  if (!terminal(request.phase))
    request.phase = Phase::Cancelled;
  dropStaleDecodeDebt();
}

void Scheduler::finish(uint64_t id) {
  Request &request = get(id);
  if (!terminal(request.phase))
    request.phase = Phase::Completed;
  dropStaleDecodeDebt();
}

void Scheduler::fail(uint64_t id) {
  Request &request = get(id);
  if (terminal(request.phase))
    return;
  request.phase = Phase::Failed;
  dropStaleDecodeDebt();
}

void Scheduler::remove(uint64_t id) {
  if (active_ && holds(active_->items, id))
    throw std::logic_error("cannot remove an active batch member");
  auto found = requests_.find(id);
  if (found == requests_.end() || !terminal(found->second.phase)) {
    throw std::logic_error("only terminal requests can be removed");
  }
  requests_.erase(found);
}

std::vector<uint64_t> Scheduler::admissionOrder() const {
  std::vector<const Request *> ready;
  ready.reserve(requests_.size());
  for (const auto &[_, request] : requests_) {
    if (request.phase == Phase::Queued ||
        request.phase == Phase::WaitingResources ||
        request.phase == Phase::WaitingPrefix) {
      ready.push_back(&request);
    }
  }
  std::sort(ready.begin(), ready.end(), byPriorityThenOrder);
  std::vector<uint64_t> result;
  result.reserve(ready.size());
  for (const Request *request : ready)
    result.push_back(request->spec.id);
  return result;
}

std::vector<uint64_t> Scheduler::prefillAdmissionOrder(std::span<const PrefillAdmission> candidates,
                                                       const PlanInputs &in) const {
  // A request admission has not started, from the tokens it starts at.
  const auto unstarted = [&](const PrefillAdmission &entry) {
    const Request &value = get(entry.requestId);
    if (value.suspended ||
        (value.phase != Phase::Queued && value.phase != Phase::WaitingResources &&
         value.phase != Phase::WaitingPrefix) ||
        entry.cachedTokens >= value.spec.prefillTokens)
      throw std::logic_error("invalid pending prefill admission");
    return lane(value, entry.cachedTokens, in);
  };
  std::vector<Lane> pending;
  pending.reserve(candidates.size());
  for (const auto &candidate : candidates)
    pending.push_back(unstarted(candidate));
  // The lanes of the candidates' first command: the resident prefill lanes,
  // those of the command between its passes past its rows, which commit at
  // its last pass before any other prefill runs (nextPrefill). One whose
  // prompt those rows end is a lane ahead of every candidate of its priority
  // or a lower one, its prompt ending there, which matters only for a Spill
  // lane (below): the most urgent such lane's priority.
  std::vector<Lane> lanes;
  lanes.reserve(requests_.size());
  std::vector<uint64_t> result;
  std::optional<RequestPriority> spillEnds;
  for (const auto &[id, request] : requests_) {
    if (request.phase != Phase::Prefill || shapeOf(id, in).ended)
      continue;
    uint32_t processed = request.promptProcessed;
    if (in.passes)
      if (const auto item = std::ranges::find(in.passes->plan.items, id, &BatchItem::requestId);
          item != in.passes->plan.items.end())
        processed += item->tokenCount;
    if (processed != request.spec.prefillTokens)
      lanes.push_back(lane(request, processed, in));
    else if (shapeOf(id, in).spill && (!spillEnds || request.spec.priority < *spillEnds))
      spillEnds = request.spec.priority;
  }
  // The requests restoring their prefix, which prefill once it lands, in no
  // command planned before then.
  std::vector<Lane> restoring;
  restoring.reserve(in.restoring.size());
  for (const auto &entry : in.restoring)
    restoring.push_back(unstarted(entry));
  // Admission starts only lanes their first command serves, overdue or left
  // waiting for no other prompt: one whose prompt the command ends, or one it
  // leads or that leads next, every lane ordered before it ending its prompt
  // there, and that no restoring start leads once it lands. A start holds
  // its memory from its first command to its last, so a prompt that would
  // join with the rows that spare it a command and then wait out another's
  // prompt stays queued until it leads. One that leads next starts beside
  // no Spill lane, as two Spill lanes prefill together only as the later one
  // leads or one is overdue: beside the last command of a Spill lane, one
  // between its passes too, it stays queued. A restoring start holds back a
  // candidate it leads once it lands: past the candidate's first command,
  // which this tick plans without it, or as the candidate stands while a
  // command is between its passes, as it may land before the first command
  // after them. Admission plans again without the candidates a plan does
  // not serve until it serves all it plans, as without them the plan can
  // take another leader.
  std::optional<Planned> planned;
  size_t count = 0;
  do {
    count = pending.size();
    std::vector<Lane> ready = lanes;
    ready.insert(ready.end(), pending.begin(), pending.end());
    planned = planPrefill(ready, {});
    if (!planned)
      return result;
    const std::vector<BatchItem> &items = planned->plan.items;
    const auto ends = [&](const Lane &view) {
      const auto item = std::ranges::find(items, view.request->spec.id, &BatchItem::requestId);
      return item != items.end() && item->tokenCount == view.remaining();
    };
    std::erase_if(pending, [&](const Lane &view) {
      const auto item = std::ranges::find(items, view.request->spec.id, &BatchItem::requestId);
      if (item == items.end())
        return true;
      if (view.overdue || item->tokenCount == view.remaining())
        return false;
      const Lane landed = in.passes ? view : lane(*view.request, view.processed + item->tokenCount, in);
      return (spillEnds && *spillEnds <= view.request->spec.priority) ||
             std::ranges::any_of(ready,
                                 [&](const Lane &other) {
                                   return other.request != view.request && leadsBefore(other, view) &&
                                          (!ends(other) || other.shape.spill);
                                 }) ||
             std::ranges::any_of(restoring, [&](const Lane &other) { return leadsBefore(other, landed); });
    });
  } while (pending.size() != count);
  // Admission ranks candidates against every decoder, left out of a plan or
  // not.
  const auto decode = nextDecode({});
  if (decode && get(decode->items.front().requestId).spec.priority <
                    get(planned->plan.items.front().requestId).spec.priority)
    return result;
  for (const auto &item : planned->plan.items)
    if (std::ranges::any_of(pending, [&](const Lane &view) { return view.request->spec.id == item.requestId; }))
      result.push_back(item.requestId);
  return result;
}

std::optional<RequestPriority> Scheduler::highestRunnablePriority() const noexcept {
  std::optional<RequestPriority> result;
  for (const auto &[_, request] : requests_) {
    if ((request.phase == Phase::Prefill || request.phase == Phase::Decode) &&
        (!result || request.spec.priority < *result))
      result = request.spec.priority;
  }
  return result;
}

bool Scheduler::yieldsTo(uint64_t id, const PlanInputs &in) const {
  return in.passes && !holds(in.passes->plan.items, id) && get(id).spec.priority < in.passes->priority;
}

bool Scheduler::abandonsPasses(const BatchPlan &plan, const PlanInputs &in) const {
  return in.passes && plan.kind == WorkKind::Prefill && !samePlan(plan, in.passes->plan);
}

std::optional<BatchPlan> Scheduler::next(const PlanInputs &in) const {
  if (active_)
    return std::nullopt;
  auto decode = nextDecode(in.excluded);
  auto prefill = nextPrefill(in);
  if (!decode)
    return prefill && waitsForDecoders(*prefill, in) ? std::nullopt : prefill;
  if (!prefill)
    return decode;

  const RequestPriority decodePriority =
      get(decode->items.front().requestId).spec.priority;
  const RequestPriority prefillPriority =
      get(prefill->items.front().requestId).spec.priority;
  if (decodePriority != prefillPriority) {
    return decodePriority < prefillPriority ? std::move(decode)
                                             : std::move(prefill);
  }

  // Prefill and decode use different Metal graphs and cannot share one
  // command. Honor request priority first. Then decode runs while
  // prefill owes it time, and otherwise the kinds alternate at command
  // boundaries so equal-priority work cannot starve; either way the cycle
  // takes no step predicted past its bound.
  decode->cycleBoundMilliseconds = config_.decodeCycleBoundMilliseconds;
  if (decodeDebtMilliseconds_ > 0.0)
    return decode;
  return lastCommittedKind_ == WorkKind::Decode ? std::move(prefill)
                                                 : std::move(decode);
}

std::optional<double> Scheduler::waitsUntil(const PlanInputs &in) const {
  if (active_ || nextDecode(in.excluded))
    return std::nullopt;
  const std::optional<BatchPlan> prefill = nextPrefill(in);
  return prefill ? waitsForDecoders(*prefill, in) : std::nullopt;
}

std::optional<double> Scheduler::waitsForDecoders(const BatchPlan &prefill, const PlanInputs &in) const {
  // A decoder whose memory is on its way back, its own copies after its
  // conversion to Spill, is a decoder still: the decode share protects its
  // gap as it does a ready one's. Run instead, the next unit put a second
  // pass into its gap where the copies its release needed landed in 94 ms,
  // 1,063 ms against the 838 ms of a pass and a decode command (engine-sim's
  // Studio churn); waiting, 686 ms. Memory that lands during a unit waits
  // for its end, so a wait as long as the last unit moves the decoder's next
  // decode by a unit it would have waited out anyway, where a shorter wait
  // the memory outlasts adds itself to the gap: with copies ten times slower,
  // waits of the 235 ms the pass owed made the longest gap 1,780 ms, 1,543
  // without them or with waits of the pass's 471. The wait ends at a time the
  // last unit set as it ended (complete): it lasts once for that unit,
  // whatever commits meanwhile, and nothing has to end it.
  if (!(decodeDebtMilliseconds_ > 0.0) || !(in.now < waitEndMilliseconds_))
    return std::nullopt;
  const RequestPriority priority = get(prefill.items.front().requestId).spec.priority;
  const bool owed = std::ranges::any_of(in.landing, [&](uint64_t id) {
    const auto found = requests_.find(id);
    return found != requests_.end() && found->second.phase == Phase::Decode &&
           found->second.spec.priority <= priority && found->second.lastDecodeDispatch <= prefillDispatchOrder_;
  });
  return owed ? std::optional(waitEndMilliseconds_) : std::nullopt;
}

void Scheduler::waited(double milliseconds) noexcept {
  decodeDebtMilliseconds_ = std::max(0.0, decodeDebtMilliseconds_ - std::max(0.0, milliseconds));
}

std::optional<BatchPlan> Scheduler::nextPrefill(const PlanInputs &in) const {
  std::vector<Lane> waiting;
  for (const PrefillAdmission &entry : in.waiting)
    waiting.push_back(lane(get(entry.requestId), entry.cachedTokens, in));
  std::optional<Planned> planned = planPrefill(readyLanes(in), waiting);
  // Its commit counts what planning it counted.
  lastPlanned_ = planned;
  // A command between its passes goes on before any other prefill, whose
  // rows would take the model's prefill memory its rows' work is in, but one
  // of a higher priority than it was planned at. One of that priority waits
  // for its end: abandoning it would run its passes again for the rows it
  // started.
  if (!in.passes || (planned && yieldsTo(planned->plan.items.front().requestId, in)))
    return planned ? std::optional(std::move(planned->plan)) : std::nullopt;
  for (const BatchItem &item : in.passes->plan.items)
    if (listed(in.excluded, item.requestId))
      return std::nullopt;
  return in.passes->plan;
}

LaneShape Scheduler::shapeOf(uint64_t id, const PlanInputs &in) const {
  const auto found =
      std::ranges::find_if(in.shapes, [id](const LaneShape &shape) { return shape.requestId == id; });
  return found == in.shapes.end() ? LaneShape{.requestId = id} : *found;
}

Scheduler::Lane Scheduler::lane(const Request &request, uint32_t processed, const PlanInputs &in) const {
  Lane result{.request = &request, .processed = processed, .shape = shapeOf(request.spec.id, in)};
  result.overdue =
      request.overtaken >= overdueAfter(result) && (longPromptCredit_ >= 0.0 || !longPrompt(result));
  return result;
}

double Scheduler::overdueAfter(const Lane &lane) const {
  const uint32_t others = std::min(config_.limits.lanes, kOvertakeLanes) - 1;
  const double units = others * config_.decodeGapMilliseconds * (1.0 + decodeShare_);
  return lane.request->promoted()
             ? units
             : std::max(units, std::min(others * restMilliseconds(lane), kMostOvertakenMilliseconds));
}

double Scheduler::restMilliseconds(const Lane &lane) const {
  const model::PrefillLane rest{lane.processed, lane.remaining(), lane.shape.indexPages};
  const PrefillCost::Line line = (groups(lane) ? groupCost_.line() : std::nullopt).value_or(lineOf(rest.rows));
  // Each of its commands past the first pays the fixed part again.
  const uint32_t further = (rest.rows - 1) / groupRows(lane);
  return line.at(rest.rows, work_.prefillWork({&rest, 1}, 0, 1).attentionPairs) + further * line.fixed;
}

std::vector<model::PrefillLane> Scheduler::prefillLanes(std::span<const BatchItem> items,
                                                        const PlanInputs &in) const {
  std::vector<model::PrefillLane> result;
  result.reserve(items.size());
  for (const BatchItem &item : items)
    result.push_back({item.promptOffset, item.tokenCount, shapeOf(item.requestId, in).indexPages});
  return result;
}

bool Scheduler::groups(const Lane &lane) const {
  return config_.limits.streamsWeights || lane.shape.indexPages || lane.shape.gainsIndexPages;
}

uint32_t Scheduler::groupRows(const Lane &lane) const {
  return groups(lane) ? config_.limits.commandRows : kChunk;
}

uint32_t Scheduler::ownRows(const Lane &lane) const {
  return tilesDown(std::min({uncontendedRows(lane.remaining(), groupRows(lane)), config_.limits.commandRows,
                             lane.shape.rowCap}),
                   lane.remaining());
}

bool Scheduler::contended(RequestPriority priority) const {
  // Decoders this command is planned without count: they resume once their
  // memory lands.
  return std::ranges::any_of(requests_, [&](const auto &entry) {
    const Request &peer = entry.second;
    return (peer.phase == Phase::Decode || peer.phase == Phase::WaitingMask) && peer.spec.priority <= priority;
  });
}

bool Scheduler::bounded(const Request &request) const {
  return request.promoted() && std::ranges::any_of(requests_, [&](const auto &entry) {
           const Request &peer = entry.second;
           return peer.own < request.own && waitsToPrefill(peer);
         });
}

uint64_t Scheduler::layerPairs(std::span<const model::PrefillLane> lanes) const {
  return work_.prefillWork(lanes, 0, 1).layerAttentionPairs;
}

uint32_t Scheduler::passesFor(std::span<const model::PrefillLane> lanes, bool group) const {
  if (!group)
    return 1;
  const uint32_t layers = config_.limits.maximumPasses;
  if (!measured_)
    return layers;
  const double scale = std::max({1.0, double(rowsOf(lanes)) / measured_->rows,
                                 measured_->pairs ? double(layerPairs(lanes)) / double(measured_->pairs) : 1.0});
  return passesOver(layers, measured_->layerMilliseconds * scale);
}

uint32_t Scheduler::passesOver(uint32_t layers, double layerMilliseconds) const {
  // Passes split the layers evenly (model::passLayers): the largest holds
  // ceil(layers / passes) of them.
  const double fits = std::floor(config_.decodeGapMilliseconds / layerMilliseconds);
  const auto fit = static_cast<uint32_t>(std::clamp(fits, 1.0, double(layers)));
  return (layers + fit - 1) / fit;
}

BatchPlan Scheduler::nextPass(const BatchPlan &plan) const {
  if (plan.kind != WorkKind::Prefill || plan.pass + 1 >= plan.passes)
    throw std::logic_error("no pass follows the last");
  const uint32_t layers = config_.limits.maximumPasses;
  BatchPlan next = followingPass(plan, layers);
  if (command_.timed && command_.attended)
    next.passes = next.pass + passesOver(layers - next.layer, command_.layerMilliseconds);
  return next;
}

bool Scheduler::withinPairs(std::span<const model::PrefillLane> lanes) const {
  return layerPairs(lanes) <= config_.limits.attentionPairs;
}

std::optional<PrefillCost::Line> PrefillCost::line() const noexcept {
  const auto [weight, rowSum, pairSum, timeSum, rowsRows, rowsPairs, pairsPairs, rowsTime, pairsTime] = sums_;
  if (weight <= 0.0)
    return std::nullopt;
  const double rows = rowSum / weight, pairs = pairSum / weight, time = timeSum / weight;
  // The prior, kPriorCommands commands whose rows spread by a tile and whose
  // pairs by a tile's at their mean pairs a row, pulls the fixed part toward
  // none, as `prior` commands of no rows at no time would, which centres the
  // sums on less than their weight, and the pair's part toward none as much;
  // then the pair's part, no less than none, and the row's given it.
  const double prior = kPriorCommands * kTileRows * kTileRows / (rows * rows), centred = weight - prior;
  const double rowSpread = rowsRows - centred * rows * rows, both = rowsPairs - centred * rows * pairs;
  const double pairSpread = pairsPairs - (centred - prior) * pairs * pairs;
  const double rowTime = rowsTime - centred * rows * time, pairTime = pairsTime - centred * pairs * time;
  const double determinant = rowSpread * pairSpread - both * both;
  Line line;
  line.pair = determinant > 0.0 ? std::max((pairTime * rowSpread - rowTime * both) / determinant, 0.0) : 0.0;
  line.row = std::max((rowTime - both * line.pair) / rowSpread, 0.0);
  line.fixed = time - line.row * rows - line.pair * pairs;
  return line;
}

void PrefillCost::observe(uint64_t rows, uint64_t pairs, double milliseconds) noexcept {
  double t = milliseconds;
  if (const std::optional<Line> fit = line())
    t = std::min(t, 2.0 * std::max(fit->at(rows, pairs), sums_[3] / sums_[0]));
  const double r = double(rows), p = double(pairs);
  const std::array terms{1.0, r, p, t, r * r, r * p, p * p, r * t, p * t};
  for (size_t term = 0; term < sums_.size(); ++term)
    sums_[term] = kDecay * sums_[term] + terms[term];
}

PrefillCost::Line Scheduler::lineOf(uint64_t rows) const {
  const bool faster = rows >= config_.limits.minimumUnitRows;
  const std::optional<PrefillCost::Line> own = costs_[faster].line(), other = costs_[!faster].line();
  return own ? *own : other ? *other : PrefillCost::Line{.row = config_.decodeGapMilliseconds / kUnmeasuredRows};
}

double Scheduler::predicted(std::span<const model::PrefillLane> lanes) const {
  const uint64_t rows = rowsOf(lanes);
  return lineOf(rows).at(rows, work_.prefillWork(lanes, 0, 1).attentionPairs);
}

uint32_t Scheduler::rowsWithin(model::PrefillLane lane, double milliseconds, uint32_t most) const {
  // Within each line's rows the time rises with them: the most tiles of
  // each line's within the time, the larger.
  const auto within = [&](uint32_t first, uint32_t last) {
    uint32_t found = 0;
    while (first <= last) {
      const uint32_t middle = first + (last - first) / 2;
      lane.rows = middle * kTileRows;
      if (predicted({&lane, 1}) <= milliseconds) {
        found = middle;
        first = middle + 1;
      } else {
        last = middle - 1;
      }
    }
    return found * kTileRows;
  };
  const uint32_t tiles = most / kTileRows, faster = (config_.limits.minimumUnitRows + kTileRows - 1) / kTileRows;
  return std::max(within(1, std::min(tiles, faster - 1)), within(faster, tiles));
}

double Scheduler::unitMilliseconds() const {
  return std::max(config_.decodeGapMilliseconds,
                  lineOf(config_.limits.minimumUnitRows).fixed / config_.prefillFixedShare);
}

bool Scheduler::othersWait(const Request &leader) const {
  return std::ranges::any_of(requests_, [&](const auto &entry) {
    const Request &other = entry.second;
    return &other != &leader && !other.suspended && waitsToPrefill(other);
  });
}

std::pair<uint32_t, UnitCause> Scheduler::cutRows(const Lane &leader, uint32_t most, double time) const {
  // The floor: kMinimumPrefillRows, and with the Neural Engine FFN split its
  // least rows, so that the split takes a contended prompt's commands as it
  // takes its chunks.
  const uint32_t least = config_.limits.minimumUnitRows, floor = std::max(kMinimumPrefillRows, tilesUp(least));
  const uint32_t fits = rowsWithin({leader.processed, 0, leader.shape.indexPages}, time, most);
  const uint32_t unit = std::min(std::max(fits, floor), most);
  // A rest the line puts within a tenth past the unit's time runs whole, one
  // past that which two units hold in two even halves of the split's least
  // rows or more; a rest the unit would leave below those runs with it.
  const uint32_t remaining = leader.remaining();
  const model::PrefillLane rest{leader.processed, remaining, leader.shape.indexPages};
  const bool whole = predicted({&rest, 1}) <= kWholeRest * time;
  const uint32_t half = tilesUp((remaining + 1) / 2);
  if (whole && remaining <= most)
    return {remaining, UnitCause::Rest};
  if (!whole && remaining <= 2 * fits && half + least <= remaining)
    return {half, UnitCause::Rest};
  if (unit < remaining && remaining - unit < least && remaining <= most)
    return {remaining, UnitCause::Rest};
  return {unit, unit > fits ? UnitCause::Floor : UnitCause::Cut};
}

std::vector<Scheduler::Lane> Scheduler::readyLanes(const PlanInputs &in) const {
  std::vector<Lane> ready;
  for (const auto &[id, request] : requests_)
    if (request.phase == Phase::Prefill && !listed(in.excluded, id) && !shapeOf(id, in).ended &&
        !(in.passes && holds(in.passes->plan.items, id)))
      ready.push_back(lane(request, request.promptProcessed, in));
  return ready;
}

std::optional<Scheduler::Planned> Scheduler::planPrefill(std::vector<Lane> ready,
                                                        std::span<const Lane> waiting) const {
  if (ready.empty())
    return std::nullopt;
  std::sort(ready.begin(), ready.end(), leadsBefore);
  const Lane &leader = ready.front();
  const RequestPriority tier = leader.request->spec.priority;
  // A group command runs in passes, contended or not; any other runs whole,
  // cut while a lane of its priority or a higher one decodes.
  const bool group = groups(leader);
  const bool cut = !group && contended(tier);
  // An overdue long prompt takes the unit from the long-prompt share where it
  // leads another lane only as it is overdue: a ready lane, or a start left
  // waiting with a lane free for it or a lower priority's to take. Alone, or
  // beside starts that wait for a lane to end, as at one lane, it takes none.
  Lane plain = leader;
  plain.overdue = false;
  const auto passed = [&](const Lane &other) { return leadsBefore(other, plain) && !leadsBefore(other, leader); };
  Planned result;
  result.unit = {.cause = group ? UnitCause::GroupPass : UnitCause::Uncontended,
                 .overdue = leader.overdue,
                 .longPrompt = leader.overdue && longPrompt(leader) &&
                               (std::ranges::any_of(std::span(ready).subspan(1), passed) ||
                                std::ranges::any_of(waiting, passed))};
  std::vector<model::PrefillLane> lanes{{leader.processed, ownRows(leader), leader.shape.indexPages}};
  // A layer's attention pairs bound the rows, which passes never lower.
  while (lanes.front().rows > kMinimumPrefillRows && !withinPairs(lanes))
    lanes.front().rows = tilesDown(lanes.front().rows / 2, leader.remaining());
  // Joiners never take a unit past its rows, those its chunks end with empty
  // included: a group's or a chunk, a promotion's while a request of a higher
  // own priority waits behind it; nor a cut one past its time or its
  // leader's.
  const uint32_t unitRows = bounded(*leader.request) ? kChunk : groupRows(leader);
  uint32_t rows = std::min(unitRows, lanes.front().rows);
  double time = 0.0;
  if (cut) {
    // A long prompt that none waits behind keeps to G: a longer unit would
    // spare it alone part of its prefill, and the next prompt to come, as every
    // decoding lane, would wait it out. A promoted one takes the longer unit,
    // the one command its promotion buys.
    const Request &request = *leader.request;
    time = longPrompt(leader) && !request.promoted() && !othersWait(request) ? config_.decodeGapMilliseconds
                                                                             : unitMilliseconds();
    std::tie(rows, result.unit.cause) = cutRows(leader, rows, time);
  }
  result.boundCuts += rows < lanes.front().rows;
  lanes.front().rows = rows;
  const double budget = cut ? std::max(time, predicted(lanes)) : 0.0;
  uint32_t passes = passesFor(lanes, group);
  const auto indexPageLanes = [&](const std::vector<model::PrefillLane> &with, std::span<const Lane> of,
                                  uint32_t passes) {
    uint32_t count = 0;
    for (size_t index = 0; index < with.size(); ++index)
      count += with[index].indexPages || (passes > 1 && of[index].shape.gainsIndexPages);
    return count;
  };
  std::vector<Lane> members{leader};
  for (auto view = ready.begin() + 1; view != ready.end(); ++view) {
    if (view->request->spec.priority != tier || lanes.size() == config_.limits.lanes)
      break;
    // A lane that runs in passes joins only a command that does.
    if (groups(*view) && !group)
      continue;
    // The fewest rows that spare it one of its own commands, each of up to
    // groupRows rows or its row cap this tick: those past its whole commands,
    // not past ownRows' even split of them (8492 rows alone run as 6144 and
    // 2348; 300 of them spare one), up to whole tiles (851 join as 856).
    const uint32_t rows = std::min(
        view->remaining(), tilesUp((view->remaining() - 1) % std::min(groupRows(*view), view->shape.rowCap) + 1));
    // A first token waits for every lane in the command. If the leader
    // finishes its prompt here, take multiple chunks from a joiner only
    // when they finish its prompt too. A bounded promotion never brings
    // multiple chunks into another lane's command.
    if (rows > kChunk &&
        (bounded(*view->request) || (lanes.front().rows == leader.remaining() && rows < view->remaining())))
      continue;
    std::vector<model::PrefillLane> with = lanes;
    with.push_back({view->processed, rows, view->shape.indexPages});
    const model::ChunkFill fill = chunkFill(with);
    if (fill.rows > unitRows || fill.lanesPastChunk > config_.limits.lanesPastChunk || !withinPairs(with) ||
        (cut && predicted(with) > budget))
      continue;
    const uint32_t joined = passesFor(with, group);
    members.push_back(*view);
    if (indexPageLanes(with, members, joined) > config_.limits.indexPageLanes) {
      members.pop_back();
      ++result.indexPageConflicts;
      continue;
    }
    lanes = std::move(with);
    passes = joined;
  }
  result.plan.kind = WorkKind::Prefill;
  for (size_t index = 0; index < lanes.size(); ++index)
    result.plan.items.push_back({members[index].request->spec.id, lanes[index].rows, lanes[index].position});
  result.plan.passes = passes;
  return result;
}

std::optional<BatchPlan> Scheduler::nextDecode(std::span<const uint64_t> excluded) const {
  std::vector<const Request *> ready;
  for (const auto &[id, request] : requests_) {
    if (request.phase == Phase::Decode && !listed(excluded, id))
      ready.push_back(&request);
  }
  if (ready.empty())
    return std::nullopt;
  std::sort(ready.begin(), ready.end(), [](const Request *a, const Request *b) {
    if (a->spec.priority != b->spec.priority)
      return a->spec.priority < b->spec.priority;
    if (a->lastDecodeDispatch != b->lastDecodeDispatch)
      return a->lastDecodeDispatch < b->lastDecodeDispatch;
    return a->order < b->order;
  });
  const DecodeStage decodeStage = ready.front()->decodeStage;
  const RequestPriority selectedPriority = ready.front()->spec.priority;
  BatchPlan plan;
  plan.kind = WorkKind::Decode;
  plan.decodeStage = decodeStage;
  for (const Request *request : ready) {
    if (request->spec.priority != selectedPriority ||
        request->decodeStage != decodeStage)
      continue;
    plan.items.push_back({request->spec.id, 0, 0});
    if (plan.width() == config_.limits.lanes)
      break;
  }
  return plan;
}

void Scheduler::commit(const BatchPlan &plan, const PlanInputs &in) {
  if (active_ || plan.empty() ||
      plan.width() > config_.limits.lanes) {
    throw std::logic_error("invalid scheduler commit");
  }
  const bool prefill = plan.kind == WorkKind::Prefill;
  for (const BatchItem &item : plan.items) {
    const Request &request = get(item.requestId);
    const Phase expected = prefill ? Phase::Prefill : Phase::Decode;
    if (request.phase != expected ||
        (prefill && (!item.tokenCount || item.promptOffset != request.promptProcessed)) ||
        (!prefill && (item.tokenCount || item.promptOffset || request.decodeStage != plan.decodeStage))) {
      throw std::logic_error("batch no longer matches scheduler state");
    }
  }
  // A later pass is the command's next; no other prefill commits while a
  // command is between its passes.
  if (in.passes ? prefill && !samePlan(plan, in.passes->plan)
                : plan.pass || (plan.passes > 1 && !prefill))
    throw std::logic_error("batch no longer matches scheduler state");
  const RequestPriority priority = get(plan.items.front().requestId).spec.priority;
  if (prefill)
    prefillDispatchOrder_ = decodeDispatchOrder_;
  if (prefill && !plan.pass) {
    counters_.passCommands += plan.passes > 1;
    ++counters_.prefillBatches;
    for (const BatchItem &item : plan.items) {
      Request &request = get(item.requestId);
      const uint32_t end = item.promptOffset + item.tokenCount;
      counters_.prefillRows += end - std::clamp(request.rowsCounted, item.promptOffset, end);
      request.rowsCounted = std::max(request.rowsCounted, end);
    }
    // What planning counted for this plan, as next() made it, and its unit.
    const bool planned = lastPlanned_ && samePlan(lastPlanned_->plan, plan);
    if (planned) {
      counters_.boundCuts += lastPlanned_->boundCuts;
      counters_.indexPageConflicts += lastPlanned_->indexPageConflicts;
    }
    unit_ = planned ? lastPlanned_->unit : Unit{};
  } else if (!prefill) {
    const uint64_t dispatchOrder = ++decodeDispatchOrder_;
    for (const BatchItem &item : plan.items)
      get(item.requestId).lastDecodeDispatch = dispatchOrder;
    ++counters_.decodeBatches;
    ++counters_.decodeBatchesByWidth[plan.width() - 1];
  }
  lastPlanned_.reset();
  if (prefill && !plan.pass) {
    const std::vector<model::PrefillLane> lanes = prefillLanes(plan.items, in);
    const model::CommandWork work = work_.prefillWork(lanes, 0, 1);
    command_ = {.rows = static_cast<uint32_t>(rowsOf(lanes)),
                .pairs = work.layerAttentionPairs,
                .attentionPairs = work.attentionPairs};
  }
  activeContended_ = prefill && contended(priority);
  excluded_.assign(in.excluded.begin(), in.excluded.end());
  active_ = plan;
  lastCommittedKind_ = plan.kind;
}

void Scheduler::complete(const BatchPlan &plan, std::span<const StepResult> results,
                         const model::CommandSample &sample, double now) {
  if (!active_ || active_->kind != plan.kind ||
      active_->items.size() != plan.items.size() ||
      results.size() != plan.items.size()) {
    throw std::logic_error("completion does not match active batch");
  }
  const double wallMilliseconds = sample.wallMilliseconds;
  const bool timed = std::isfinite(wallMilliseconds) && wallMilliseconds > 0.0;
  const bool prefill = plan.kind == WorkKind::Prefill;
  for (size_t index = 0; index < results.size(); ++index) {
    const BatchItem &item = plan.items[index];
    const StepResult &result = results[index];
    if (result.requestId != item.requestId) {
      throw std::logic_error("completion request order changed");
    }
    Request &request = get(item.requestId);
    if (prefill && plan.pass + 1 < plan.passes) {
      // A pass before the last consumes nothing and ends no lane: one that
      // ends meanwhile stays in the command to its last pass.
      if (result.consumedPromptTokens || result.finished)
        throw std::logic_error("prefill completion row count changed");
    } else if (prefill) {
      if (result.consumedPromptTokens != item.tokenCount ||
          item.promptOffset != request.promptProcessed) {
        throw std::logic_error("prefill completion row count changed");
      }
      request.promptProcessed += result.consumedPromptTokens;
      // A stop token or a one-token budget is selected by prefill itself; a
      // constrained prompt waits for the mask its first token needs.
      if (result.finished) {
        request.phase = Phase::Completed;
      } else if (request.promptProcessed != request.spec.prefillTokens) {
        request.phase = Phase::Prefill;
      } else if (waitsForMask(result.nextDecodeStage)) {
        request.decodeStage = result.nextDecodeStage;
        request.phase = Phase::WaitingMask;
      } else {
        request.phase = Phase::Decode;
      }
      if (request.phase != Phase::Prefill)
        promptCompleted(request);
    } else {
      request.decodeStage = result.nextDecodeStage;
      request.phase = result.finished ? Phase::Completed : Phase::Decode;
    }
  }
  const RequestPriority priority = get(plan.items.front().requestId).spec.priority;
  // Whether lanes of its priority or a higher one decode beside it now, those
  // it finished included, not counting decoders it was planned without, which
  // could not run either.
  const bool owesDecode = prefill && std::ranges::any_of(requests_, [&](const auto &entry) {
                            const auto &[id, peer] = entry;
                            return peer.phase == Phase::Decode && peer.spec.priority <= priority &&
                                   !listed(excluded_, id);
                          });
  if (prefill) {
    ++counters_.prefillUnits;
    const double rowsMilliseconds =
        wallMilliseconds - std::clamp(sample.imageEncodeMilliseconds, 0.0, std::max(wallMilliseconds, 0.0));
    // A command's rows' time over its passes sizes its later passes and,
    // once its last pass ran, the next commands. An abandoned one, one with
    // a pass whose rows took no time, or one whose completion added work,
    // sizes nothing.
    const model::LayerRange ran =
        model::passLayers(plan.layer, plan.passes - plan.pass, config_.limits.maximumPasses);
    command_.milliseconds += rowsMilliseconds;
    if (rowsMilliseconds > command_.heaviestMilliseconds) {
      command_.heaviestMilliseconds = rowsMilliseconds;
      command_.layerMilliseconds = rowsMilliseconds / (ran.end - ran.first);
    }
    command_.timed = command_.timed && timed && rowsMilliseconds > 0.0 && sample.representative;
    command_.attended = command_.attended || sample.work.attentionPairs >= sample.work.layerAttentionPairs;
    if (plan.pass + 1 == plan.passes && command_.timed) {
      measured_ = command_;
      PrefillCost &cost = unit_.cause == UnitCause::GroupPass
                              ? groupCost_
                              : costs_[command_.rows >= config_.limits.minimumUnitRows];
      cost.observe(command_.rows, command_.attentionPairs, command_.milliseconds);
    }
    // Whether or not it sizes anything, a command whose rows took a finite
    // time above none took it from the requests it passed over (overtake).
    if (plan.pass + 1 == plan.passes && std::isfinite(command_.milliseconds) && command_.milliseconds > 0.0)
      overtake(plan, priority);
    if (timed && activeContended_)
      contendedPrefill_.add(static_cast<uint64_t>(wallMilliseconds * 1e6));
    if (timed) {
      const auto cause = static_cast<size_t>(unit_.cause);
      unitTimes_[cause].add(static_cast<uint64_t>(wallMilliseconds * 1e6));
      counters_.units[cause].rows += command_.rows;
      counters_.units[cause].lanes += plan.width();
      counters_.units[cause].overdueLeaders += unit_.overdue;
    }
  }
  // While requests of the same or a higher priority decode, lanes this
  // prefill finished included, it owes decode a share of its time; decode
  // commands work the debt off with their own. A lane waiting for its mask
  // is owed nothing: it could not have decoded meanwhile, and the bound
  // already bounds the prefill it waits behind. Nor is a decoder this
  // command was planned without: it could not run either.
  if (timed) {
    if (!prefill) {
      decodeDebtMilliseconds_ = std::max(0.0, decodeDebtMilliseconds_ - wallMilliseconds);
      for (auto &[_, request] : requests_)
        if (request.spec.priority == priority && !request.suspended && waitsToPrefill(request))
          request.waitedDecode += wallMilliseconds;
    } else if (owesDecode && decodeShare_ > 0.0) {
      decodeDebtMilliseconds_ += decodeShare_ * wallMilliseconds;
    }
  }
  // The next unit waits for decoders whose memory lands (waitsForDecoders)
  // until this one has ended for as long as it took, at most the decode gap
  // target: a unit beside a decoder is sized to that, where the command that
  // ended a decoder's own prompt ran whole (in ragged-scheduler's case 5,000
  // ms for 2,048 rows, where the unit after it, the 200 rows G holds at that
  // time a row, takes 488). A unit that ran while the decoder was left out
  // sets it too, though it owes nothing more: it is the unit in that
  // decoder's gap. An untimed one leaves no wait.
  if (prefill)
    waitEndMilliseconds_ = now + (timed ? std::min(wallMilliseconds, config_.decodeGapMilliseconds) : 0.0);
  // An intermediate pass can still be discarded. Reset the wait and
  // restore the original priority only when the command commits work.
  if (!prefill || plan.pass + 1 == plan.passes) {
    for (const StepResult &result : results) {
      Request &request = get(result.requestId);
      // A restore handing back to decode has no new output yet. Keep
      // its turn through one decode, never across another prefill unit.
      if (result.replayOnly && request.phase == Phase::Decode)
        continue;
      request.starved = 0.0;
      if (request.promoted()) {
        request.spec.priority = request.own;
        request.overtaken = 0.0;
      }
    }
  }
  dropStaleDecodeDebt();
  excluded_.clear();
  active_.reset();
}

void Scheduler::overtake(const BatchPlan &plan, RequestPriority priority) {
  // The command, its passes one, took its turn from the other requests of its
  // priority submitted before a lane it served, with a lane or waiting for
  // one; each lane it served, a joiner too, gets back its rows' share of it.
  // The turn is what each waited out: the command and the decode cycles of
  // their priority since the turn before, which with many lanes take most of
  // the time, so that a wait counted in commands alone lasted several times
  // overdueAfter(). Lanes it was planned without were blocked, not passed
  // over. The credit, a share of prefill time, counts the command alone: it
  // gains the long-prompt share of its time and, where an overdue long prompt
  // took the unit from that share, loses all of it, never rising above none;
  // /status counts what it lost.
  const double milliseconds = command_.milliseconds;
  uint64_t youngestServed = 0;
  for (const BatchItem &item : plan.items)
    youngestServed = std::max(youngestServed, get(item.requestId).order);
  for (auto &[id, request] : requests_) {
    if (request.spec.priority != priority)
      continue;
    const double turn = milliseconds + std::exchange(request.waitedDecode, 0.0);
    if (request.suspended || !waitsToPrefill(request) || listed(excluded_, id))
      continue;
    if (const auto item = std::ranges::find(plan.items, id, &BatchItem::requestId); item != plan.items.end())
      request.overtaken = std::max(0.0, request.overtaken - turn * item->tokenCount / command_.rows);
    else if (request.order < youngestServed)
      request.overtaken += turn;
  }
  const double taken = unit_.longPrompt ? milliseconds : 0.0;
  longPromptCredit_ = std::min(0.0, longPromptCredit_ + config_.longPromptShare * milliseconds - taken);
  counters_.units[static_cast<size_t>(unit_.cause)].longPromptMilliseconds += taken;
}

void Scheduler::abandoned(const PassProgress &command, bool superseded) {
  // A command of other lanes may be in flight, never a pass of this one.
  if (active_ && active_->passes > 1)
    throw std::logic_error("a command in flight cannot be abandoned");
  ++counters_.abandonedPassCommands;
  // Its passes run again: their time was spent behind the higher priority.
  if (!superseded || !std::isfinite(command_.milliseconds) || command_.milliseconds <= 0.0)
    return;
  for (const auto &item : command.plan.items) {
    Request &request = get(item.requestId);
    if (request.spec.priority != RequestPriority::Foreground)
      request.starved = request.starved.value_or(0.0) + command_.milliseconds;
  }
}

void Scheduler::promptCompleted(Request &request) noexcept {
  request.overtaken = 0.0;
}

void Scheduler::dropStaleDecodeDebt() noexcept {
  const bool decoding = std::any_of(
      requests_.begin(), requests_.end(), [](const auto &entry) {
        return entry.second.phase == Phase::Decode ||
               entry.second.phase == Phase::WaitingMask;
      });
  if (!decoding)
    decodeDebtMilliseconds_ = 0.0;
}

Phase Scheduler::phase(uint64_t id) const { return get(id).phase; }

RequestPriority Scheduler::priority(uint64_t id) const { return get(id).spec.priority; }

DecodeStage Scheduler::decodeStage(uint64_t id) const { return get(id).decodeStage; }

bool Scheduler::suspended(uint64_t id) const { return get(id).suspended; }

uint64_t Scheduler::submissionOrder(uint64_t id) const { return get(id).order; }

uint32_t Scheduler::promptProcessed(uint64_t id) const {
  return get(id).promptProcessed;
}

SchedulerSnapshot Scheduler::snapshot() const noexcept {
  SchedulerSnapshot result = counters_;
  result.unitTargetMilliseconds = unitMilliseconds();
  result.contendedPrefill = contendedPrefill_.snapshot();
  for (size_t cause = 0; cause < kUnitCauses; ++cause)
    result.units[cause].milliseconds = unitTimes_[cause].snapshot();
  for (const auto &[_, request] : requests_) {
    switch (request.phase) {
    case Phase::Queued:
      ++result.queued;
      break;
    case Phase::WaitingResources:
      ++result.waitingResources;
      break;
    case Phase::WaitingPrefix:
      ++result.waitingPrefix;
      break;
    case Phase::Prefill:
      ++result.prefilling;
      break;
    case Phase::Decode:
      ++result.decoding;
      break;
    case Phase::WaitingMask:
      ++result.waitingMask;
      break;
    case Phase::Completed:
    case Phase::Cancelled:
    case Phase::Failed:
      ++result.terminal;
      break;
    }
  }
  return result;
}

Scheduler::Request &Scheduler::get(uint64_t id) {
  auto found = requests_.find(id);
  if (found == requests_.end())
    throw std::out_of_range("unknown request");
  return found->second;
}

const Scheduler::Request &Scheduler::get(uint64_t id) const {
  auto found = requests_.find(id);
  if (found == requests_.end())
    throw std::out_of_range("unknown request");
  return found->second;
}

bool Scheduler::terminal(Phase phase) noexcept {
  return phase == Phase::Completed || phase == Phase::Cancelled ||
         phase == Phase::Failed;
}

bool Scheduler::waitsToPrefill(const Request &request) noexcept {
  return request.phase == Phase::Queued || request.phase == Phase::WaitingResources ||
         request.phase == Phase::WaitingPrefix || request.phase == Phase::Prefill;
}

bool Scheduler::byPriorityThenOrder(const Request *a,
                                    const Request *b) noexcept {
  if (a->spec.priority != b->spec.priority)
    return a->spec.priority < b->spec.priority;
  return a->order < b->order;
}

bool Scheduler::leadsBefore(const Lane &a, const Lane &b) noexcept {
  // Priority first; then overdue lanes, oldest first; then the fewest
  // remaining rows, then submission order.
  if (a.request->spec.priority != b.request->spec.priority)
    return a.request->spec.priority < b.request->spec.priority;
  if (a.overdue != b.overdue)
    return a.overdue;
  if (!a.overdue && a.remaining() != b.remaining())
    return a.remaining() < b.remaining();
  return a.request->order < b.request->order;
}

bool Scheduler::samePlan(const BatchPlan &a, const BatchPlan &b) noexcept {
  return a.kind == b.kind && a.pass == b.pass && a.passes == b.passes && a.layer == b.layer && a.items == b.items;
}

} // namespace splash::engine
