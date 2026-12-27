#include "engine/Scheduler.hpp"

#include <algorithm>
#include <cmath>
#include <ranges>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace splash::engine {
namespace {

bool awaitingAdmission(Phase phase) noexcept {
  return phase == Phase::Queued || phase == Phase::WaitingResources || phase == Phase::WaitingPrefix;
}

constexpr uint32_t kChunk = model::ExecutionLimits::prefillTokenBudget;
// A prompt is cut only after whole attention tiles or at its end: any other cut would change the bits of its sums.
constexpr uint32_t kTileRows = SPLASH_ATTENTION_TILE_ROWS;
static_assert(kv::kPageTokens % kTileRows == 0, "a cached page holds whole attention tiles");
uint32_t tilesUp(uint32_t rows) noexcept { return (rows + kTileRows - 1) / kTileRows * kTileRows; }
uint32_t tilesDown(uint32_t rows, uint32_t remaining) noexcept {
  return rows < remaining ? rows / kTileRows * kTileRows : rows;
}
// First command rows under the isolated bound before any timing (512 aborted at 220K where 128 fit).
constexpr uint32_t kIsolatedPrefillFirstRows = 128;
// How long a request waits behind a higher priority before it moves up one; each move costs that work a command.
constexpr double kStarvationMilliseconds = 10'000.0;

bool listed(std::span<const uint64_t> ids, uint64_t id) noexcept {
  return std::find(ids.begin(), ids.end(), id) != ids.end();
}

// Splits the chunks evenly over the fewest groups, as a short last group would pay a whole fixed cost for few rows.
uint32_t uncontendedRows(uint32_t remaining, uint32_t groupRows) noexcept {
  if (remaining <= kChunk || groupRows <= kChunk)
    return std::min(remaining, kChunk);
  const uint32_t chunks = (remaining + kChunk - 1) / kChunk;
  const uint32_t groups = (chunks + groupRows / kChunk - 1) / (groupRows / kChunk);
  return std::min(remaining, (chunks + groups - 1) / groups * kChunk);
}

uint64_t rowsOf(std::span<const model::PrefillLane> lanes) noexcept {
  uint64_t rows = 0;
  for (const model::PrefillLane &lane : lanes)
    rows += lane.rows;
  return rows;
}

} // namespace

Scheduler::Scheduler(SchedulerConfig config, const model::CommandLimits &limits, const model::PrefillWorkSource &work)
    : config_(config), limits_(limits), work_(work) {
  if (!std::isfinite(config_.decodeShare) || config_.decodeShare < 0.0)
    throw std::invalid_argument("decode share must be nonnegative and finite");
  if (!std::isfinite(config_.decodeGapMilliseconds) || config_.decodeGapMilliseconds <= 0.0)
    throw std::invalid_argument("the decode gap target must be positive and finite");
  if (!(config_.longPromptShare > 0.0 && config_.longPromptShare <= 1.0))
    throw std::invalid_argument("the long-prompt share must be above none and at most all");
  if (!(config_.isolatedPrefillMilliseconds > 0.0))
    throw std::invalid_argument("the isolated prefill bound must be positive");
  if (!limits_.commandRows || !limits_.layers)
    throw std::invalid_argument("a prefill command must hold a row in at least one pass");
  if (!limits_.minimumUnitRows)
    throw std::invalid_argument("a prefill command's faster path must take at least a row");
  counters_.decodeGapTargetMilliseconds = config_.decodeGapMilliseconds;
}

void Scheduler::submit(RequestSpec request) {
  Request state;
  state.spec = std::move(request);
  state.own = state.spec.priority;
  state.order = ++order_;
  requests_.emplace(state.spec.id, std::move(state));
}

void Scheduler::promoteStarved(double now, const PassProgress *passes) {
  const double elapsed = now - starvationTick_.value_or(now);
  starvationTick_ = now;
  std::optional<RequestPriority> served;
  for (const auto &[_, request] : requests_)
    if ((request.phase == Phase::Prefill || request.phase == Phase::Decode || request.phase == Phase::WaitingMask) &&
        (!served || request.spec.priority < *served))
      served = request.spec.priority;
  const auto promote = [](Request &request) {
    request.spec.priority = static_cast<RequestPriority>(static_cast<uint8_t>(request.spec.priority) - 1);
    request.overtaken = request.sinceTurn = 0.0;
    request.starved = 0.0;
  };
  bool promoteCommand = false;
  for (auto &[id, request] : requests_) {
    if (terminal(request.phase) || (active_ && itemOf(active_->items, id)))
      continue;
    const bool below = served && *served < request.spec.priority;
    request.starved = request.starved ? *request.starved + (below ? elapsed : 0.0) : 0.0;
    if (*request.starved < kStarvationMilliseconds)
      continue;
    if (passes && itemOf(passes->plan.items, id))
      promoteCommand = true;
    else
      promote(request);
  }
  // A command between its passes runs at one priority, so its lanes rise together.
  if (promoteCommand)
    for (const auto &item : passes->plan.items)
      promote(get(item.requestId));
}

void Scheduler::resourcesReady(uint64_t id, uint32_t processed) {
  Request &request = get(id);
  if (!awaitingAdmission(request.phase)) {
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
    request.overtaken = 0.0;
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
  // Rows that ran before count again when the replay runs them; rows that were counted and never ran do not.
  request.rowsCounted = std::max(request.rowsCounted, processed) -
                        (request.promptProcessed - std::min(request.promptProcessed, processed));
  request.promptProcessed = processed;
  request.spec.prefillTokens = replayTokens;
  request.phase = Phase::Prefill;
  request.suspended = false;
}

void Scheduler::deferAdmission(uint64_t id) {
  Request &request = get(id);
  if (request.suspended || !awaitingAdmission(request.phase))
    throw std::logic_error("only unstarted work can wait for scheduling");
  request.phase = Phase::Queued;
}

void Scheduler::waitForResources(uint64_t id) {
  Request &request = get(id);
  if (!awaitingAdmission(request.phase)) {
    throw std::logic_error("resident request cannot wait before admission");
  }
  request.phase = Phase::WaitingResources;
}

void Scheduler::waitForPrefix(uint64_t id) {
  Request &request = get(id);
  if (request.suspended || !awaitingAdmission(request.phase)) {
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

void Scheduler::end(uint64_t id, Phase phase) {
  Request &request = get(id);
  if (!terminal(request.phase))
    request.phase = phase;
  dropStaleDecodeDebt();
}

void Scheduler::remove(uint64_t id) {
  if (active_ && itemOf(active_->items, id))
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
    if (awaitingAdmission(request.phase)) {
      ready.push_back(&request);
    }
  }
  std::ranges::sort(ready, {}, [](const Request *request) {
    return std::tie(request->spec.priority, request->order);
  });
  std::vector<uint64_t> result;
  result.reserve(ready.size());
  for (const Request *request : ready)
    result.push_back(request->spec.id);
  return result;
}

std::vector<uint64_t> Scheduler::prefillAdmissionOrder(std::span<const PrefillAdmission> candidates,
                                                       const PlanInputs &in) const {
  const auto unstarted = [&](const PrefillAdmission &entry) {
    const Request &value = get(entry.requestId);
    if (value.suspended || !awaitingAdmission(value.phase) || entry.cachedTokens >= value.spec.prefillTokens)
      throw std::logic_error("invalid pending prefill admission");
    return lane(value, entry.cachedTokens, in);
  };
  std::vector<Lane> pending;
  pending.reserve(candidates.size());
  for (const auto &candidate : candidates)
    pending.push_back(unstarted(candidate));
  // A lane whose image is encoded in part takes no part in the plan, as prompts run between its units (passesImage).
  std::vector<Lane> lanes, encoding;
  lanes.reserve(requests_.size());
  std::vector<uint64_t> result;
  std::optional<RequestPriority> spillEnds;
  for (const auto &[id, request] : requests_) {
    if (request.phase != Phase::Prefill || shapeOf(id, in).ended)
      continue;
    const BatchItem *const item = in.passes ? itemOf(in.passes->plan.items, id) : nullptr;
    const uint32_t processed = request.promptProcessed + (item ? item->tokenCount : 0);
    if (processed != request.spec.prefillTokens) {
      Lane view = lane(request, processed, in);
      (std::exchange(view.shape.encodesImage, false) ? encoding : lanes).push_back(view);
    } else if (shapeOf(id, in).spill && (!spillEnds || request.spec.priority < *spillEnds)) {
      spillEnds = request.spec.priority;
    }
  }
  std::vector<Lane> restoring;
  restoring.reserve(in.restoring.size());
  for (const auto &entry : in.restoring)
    restoring.push_back(unstarted(entry));
  // Only those start that end in this command, are overdue or lead next. Without the others another may lead.
  std::optional<Planned> planned;
  size_t count = 0;
  do {
    count = pending.size();
    std::vector<Lane> ready = lanes;
    ready.insert(ready.end(), pending.begin(), pending.end());
    planned = planPrefill(ready, {}, in);
    if (!planned)
      return result;
    const std::vector<BatchItem> &items = planned->plan.items;
    const auto ends = [&](const Lane &view) {
      const BatchItem *const item = itemOf(items, view.request->spec.id);
      return item && item->tokenCount == view.remaining();
    };
    std::erase_if(pending, [&](const Lane &view) {
      const BatchItem *const item = itemOf(items, view.request->spec.id);
      if (!item)
        return true;
      if (view.overdue || item->tokenCount == view.remaining())
        return false;
      // One that would lead next waits beside a Spill lane that ends here and behind a restoring one that will lead it.
      const Lane landed = in.passes ? view : lane(*view.request, view.processed + item->tokenCount, in);
      return (spillEnds && *spillEnds <= view.request->spec.priority) ||
             std::ranges::any_of(ready,
                                 [&](const Lane &other) {
                                   return other.request != view.request && leadsBefore(other, view) &&
                                          (!ends(other) || other.shape.spill);
                                 }) ||
             std::ranges::any_of(encoding, [&](const Lane &other) { return leadsBefore(other, view); }) ||
             std::ranges::any_of(restoring, [&](const Lane &other) { return leadsBefore(other, landed); });
    });
  } while (pending.size() != count);
  // Ranked against every decoder, left out of a plan or not.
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
  return in.passes && !itemOf(in.passes->plan.items, id) && get(id).spec.priority < in.passes->priority;
}

bool Scheduler::passesImage(const BatchPlan &plan, uint64_t id, const PlanInputs &in) const {
  const BatchItem &item = plan.items.front();
  const Request &first = get(item.requestId), &awaiting = get(id);
  const Lane leader = lane(first, first.promptProcessed, in);
  Lane image = lane(awaiting, awaiting.promptProcessed, in);
  image.shape.encodesImage = false;
  return leadsBefore(leader, image) ||
         (item.tokenCount == leader.remaining() && first.spec.priority == awaiting.spec.priority);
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

  // At equal priority decode runs while prefill owes it time, and otherwise they alternate.
  decode->cycleBoundMilliseconds = config_.decodeGapMilliseconds;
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
  // A decoder left out for its memory is owed its share like a ready one, for at most the last unit's time.
  if (!(decodeDebtMilliseconds_ > 0.0) || !(in.now < waitEndMilliseconds_))
    return std::nullopt;
  const RequestPriority priority = get(prefill.items.front().requestId).spec.priority;
  const bool owed = std::ranges::any_of(in.excluded, [&](uint64_t id) {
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
  std::optional<Planned> planned = planPrefill(readyLanes(in), waiting, in);
  lastPlanned_ = planned;
  // Another prefill would overwrite the memory of the command between its passes, so only one that abandons it runs.
  if (!in.passes || (planned && yieldsTo(planned->plan.items.front().requestId, in)))
    return planned ? std::optional(std::move(planned->plan)) : std::nullopt;
  return in.passes->plan;
}

LaneShape Scheduler::shapeOf(uint64_t id, const PlanInputs &in) const {
  const auto found = std::ranges::find(in.shapes, id, &LaneShape::requestId);
  return found == in.shapes.end() ? LaneShape{.requestId = id} : *found;
}

Scheduler::Lane Scheduler::lane(const Request &request, uint32_t processed, const PlanInputs &in) const {
  Lane result{.request = &request, .processed = processed, .shape = shapeOf(request.spec.id, in)};
  result.overdue =
      request.overtaken >= overdueAfter(result) && (longPromptCredit_ >= 0.0 || !longPrompt(result));
  return result;
}

double Scheduler::overdueAfter(const Lane &lane) const {
  const uint32_t others = std::min(limits_.lanes, kOvertakeLanes) - 1;
  const double units = others * config_.decodeGapMilliseconds * (1.0 + config_.decodeShare);
  return lane.request->promoted()
             ? units
             : std::max(units, std::min(others * restMilliseconds(lane), kMostOvertakenMilliseconds));
}

double Scheduler::restMilliseconds(const Lane &lane) const {
  const model::PrefillLane rest{lane.processed, lane.remaining()};
  const PrefillCost::Line line = lineOf(lane, rest.rows);
  // Each command past the first pays the fixed part again.
  const uint32_t further = (rest.rows - 1) / groupRows(lane);
  return line.at(rest.rows, work_.prefillWork({&rest, 1}).attentionPairs) + further * line.fixed;
}

bool Scheduler::groups(const Lane &lane) const {
  return limits_.streamsWeights || lane.shape.indexPages || lane.shape.gainsIndexPages;
}

uint32_t Scheduler::groupRows(const Lane &lane) const {
  return groups(lane) ? limits_.commandRows : kChunk;
}

uint32_t Scheduler::ownRows(const Lane &lane) const {
  return tilesDown(std::min({uncontendedRows(lane.remaining(), groupRows(lane)), limits_.commandRows,
                             lane.shape.rowCap}),
                   lane.remaining());
}

bool Scheduler::contended(RequestPriority priority) const {
  // Counts decoders without memory too: they resume once it lands.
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
  return work_.prefillWork(lanes).layerAttentionPairs;
}

std::vector<double> Scheduler::readTimes(const Lane &lane, uint32_t rows, const PlanInputs &in) const {
  std::vector<double> times;
  double until = 0.0;
  for (uint32_t begin = 0; in.readMilliseconds && begin < rows; begin += kChunk) {
    const double chunk = in.readMilliseconds(lane.request->spec.id, lane.processed + begin);
    until += chunk * std::min(rows - begin, kChunk) / std::min(lane.remaining() - begin, kChunk);
    times.push_back(until);
  }
  return times;
}

uint32_t Scheduler::passesFor(std::span<const model::PrefillLane> lanes, bool group, double reads) const {
  if (!group)
    return 1;
  const uint32_t layers = limits_.layers;
  if (!measured_)
    return layers;
  const double pairs = measured_->layerPairs ? double(layerPairs(lanes)) / double(measured_->layerPairs) : 1.0;
  const double scale = std::max({1.0, double(rowsOf(lanes)) / measured_->rows, pairs});
  return passesOver(layers, measured_->layerMilliseconds * scale, reads);
}

uint32_t Scheduler::passesOver(uint32_t layers, double layerMilliseconds, double reads) const {
  // The largest pass holds ceil(layers / passes) layers. A group's layer takes the command buffers of up to two loads.
  const uint32_t most = limits_.expertLoads ? std::clamp(limits_.expertLoads / 2, 1U, layers) : layers;
  const double fits = std::floor((config_.decodeGapMilliseconds - reads) / layerMilliseconds);
  const auto fit = static_cast<uint32_t>(std::clamp(fits, 1.0, double(most)));
  return (layers + fit - 1) / fit;
}

BatchPlan Scheduler::nextPass(const BatchPlan &plan) const {
  if (plan.kind != WorkKind::Prefill || plan.pass + 1 >= plan.passes)
    throw std::logic_error("no pass follows the last");
  BatchPlan next = followingPass(plan, limits_.layers);
  // Until a pass measured a layer the command keeps its passes, which G sized.
  if (command_.timed && command_.attended)
    next.passes = next.pass + passesOver(limits_.layers - next.layer, command_.layerMilliseconds);
  return next;
}

bool Scheduler::withinPairs(std::span<const model::PrefillLane> lanes) const {
  return layerPairs(lanes) <= limits_.attentionPairs;
}

std::optional<PrefillCost::Line> PrefillCost::line() const noexcept {
  const auto [weight, rowSum, pairSum, timeSum, rowsRows, rowsPairs, pairsPairs, rowsTime, pairsTime] = sums_.sums();
  if (weight <= 0.0)
    return std::nullopt;
  const double rows = rowSum / weight, pairs = pairSum / weight, time = timeSum / weight;
  // The prior acts as `prior` commands of no rows and no time, which pull the fixed part and the pair's part to zero.
  const double prior = Sums::kPriorSamples * kTileRows * kTileRows / (rows * rows), centred = weight - prior;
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
    t = Sums::counted(t, fit->at(rows, pairs), sums_.sums()[3] / sums_.sums()[0]);
  const double r = double(rows), p = double(pairs);
  sums_.add({1.0, r, p, t, r * r, r * p, p * p, r * t, p * t});
}

PrefillCost::Line Scheduler::lineOf(uint64_t rows) const {
  const bool faster = split(rows);
  const std::optional<PrefillCost::Line> own = costs_[faster].line(), other = costs_[!faster].line();
  return own ? *own : other ? *other : PrefillCost::Line{.row = config_.decodeGapMilliseconds / kFloorRows};
}

PrefillCost::Line Scheduler::lineOf(const Lane &lane, uint64_t rows) const {
  return (groups(lane) ? groupCost_.line() : std::nullopt).value_or(lineOf(rows));
}

double Scheduler::predicted(std::span<const model::PrefillLane> lanes) const {
  const uint64_t rows = rowsOf(lanes);
  return lineOf(rows).at(rows, work_.prefillWork(lanes).attentionPairs);
}

std::pair<uint32_t, UnitCause> Scheduler::cutRows(const Lane &leader, uint32_t most) const {
  const uint32_t least = tilesUp(limits_.minimumUnitRows), floor = std::max(kFloorRows, least);
  // One cost line prices every unit from the floor on, so its time rises with its rows.
  const auto larger = std::views::iota(floor / kTileRows + 1, kChunk / kTileRows + 1);
  const auto past = std::ranges::partition_point(larger, [&](uint32_t tiles) {
    const model::PrefillLane unit{leader.processed, tiles * kTileRows};
    return predicted({&unit, 1}) <= config_.decodeGapMilliseconds;
  });
  const uint32_t unit = floor + static_cast<uint32_t>(past - larger.begin()) * kTileRows;
  const uint32_t remaining = leader.remaining();
  const uint32_t filled = remaining / unit + (remaining % unit > (kWholeRest - 1.0) * unit);
  const uint32_t units = std::max(1u, std::min(filled, remaining / least));
  const uint32_t share = tilesDown(remaining / units, remaining);
  // Whole units, as shorter ones would reach a state that others wait for later, then the rest whole or in even halves.
  if (units > 2)
    return {std::min(most, std::max(unit, share)), unit > floor ? UnitCause::Cut : UnitCause::Floor};
  return {std::min(most, share), UnitCause::Rest};
}

uint32_t Scheduler::isolatedRows(const Lane &leader, uint32_t most) const {
  if (!measured_) return std::min(most, kIsolatedPrefillFirstRows);
  const uint32_t floor = std::min(tilesUp(kMinimumPrefillRows), most);
  const uint32_t ceil = std::max(floor, std::min(most, kChunk));
  const auto tiles = std::views::iota(floor / kTileRows + 1, ceil / kTileRows + 1);
  const auto past = std::ranges::partition_point(tiles, [&](uint32_t t) {
    const model::PrefillLane unit{leader.processed, t * kTileRows};
    return predicted({&unit, 1}) <= config_.isolatedPrefillMilliseconds;
  });
  const uint32_t rows = std::clamp(floor + static_cast<uint32_t>(past - tiles.begin()) * kTileRows, floor, ceil);
  const uint32_t remaining = leader.remaining();
  return remaining > rows && remaining - rows < floor ? std::max(rows, std::min(remaining, kChunk)) : rows;
}

std::vector<Scheduler::Lane> Scheduler::readyLanes(const PlanInputs &in) const {
  std::vector<Lane> ready;
  for (const auto &[id, request] : requests_)
    if (request.phase == Phase::Prefill && !listed(in.excluded, id) && !shapeOf(id, in).ended &&
        !(in.passes && itemOf(in.passes->plan.items, id)))
      ready.push_back(lane(request, request.promptProcessed, in));
  return ready;
}

model::PrefillLead Scheduler::leadBesideReads(const Lane &lane, uint32_t rows, uint32_t passes,
                                              std::span<const double> read) const {
  constexpr uint32_t few = model::PrefillLead::kFewRows;
  const uint32_t table = limits_.tableLayer, chunk = std::min(rows, kChunk);
  if (read.empty() || !table)
    return {};
  const uint32_t most = model::leadLayers(passes, limits_, rows);
  const PrefillCost::Line line = lineOf(lane, rows);
  const auto layer = [&](uint32_t of) { return (line.fixed + line.row * of) / limits_.layers; };
  const double before = table * layer(rows);
  // How much later the command goes on after `turns` layers of each chunk, if the reads take `share` of their time.
  const auto late = [&](uint32_t own, double turns, double share) {
    double now = std::max(before, share * read.front() * own / chunk) + turns * layer(own);
    for (uint32_t index = 0; index < read.size(); ++index)
      now = std::max(now, share * read[index]) +
            turns * layer(index ? std::min(rows - index * kChunk, kChunk) : chunk - own);
    return now - before - turns * layer(rows);
  };
  constexpr double kSoon = 0.75;
  double least = (1.0 + kSoon) * read.back() - 2.0 * before;
  model::PrefillLead best;
  // Without a short command yet the line may say that a command has no fixed part.
  const bool weighs = read.back() > before && line.fixed >= kTileRows * line.row && most > table;
  for (uint32_t own = few + kv::kPageTokens; weighs && own + few < chunk; own += kv::kPageTokens) {
    // As many layers as hide each chunk's reads behind the turns before its own.
    const double start = std::max(before, read.front() * own / chunk);
    double turn = layer(own), hides = 1.0;
    for (uint32_t index = 0; index < read.size(); ++index) {
      hides = std::max(hides, std::ceil((read[index] - start) / turn));
      turn += layer(index ? kChunk : chunk - own);
    }
    const double turns = std::min(hides, double(most - table));
    if (const double cost = late(own, turns, 1.0) + late(own, turns, kSoon); cost < least) {
      least = cost;
      best = {own, table + static_cast<uint32_t>(turns)};
    }
  }
  return best;
}

std::optional<Scheduler::Planned> Scheduler::planPrefill(std::vector<Lane> ready, std::span<const Lane> waiting,
                                                        const PlanInputs &in) const {
  if (ready.empty())
    return std::nullopt;
  std::sort(ready.begin(), ready.end(), leadsBefore);
  const Lane &leader = ready.front();
  const RequestPriority tier = leader.request->spec.priority;
  const bool group = groups(leader);
  const bool cut = !group && contended(tier);
  // An overdue long prompt is charged to the long-prompt share only where being overdue puts it ahead of another.
  Lane plain = leader;
  plain.overdue = false;
  const auto passed = [&](const Lane &other) { return leadsBefore(other, plain) && !leadsBefore(other, leader); };
  Planned result;
  result.unit = {.cause = group ? UnitCause::GroupPass : UnitCause::Uncontended,
                 .overdue = leader.overdue,
                 .longPrompt = leader.overdue && longPrompt(leader) &&
                               (std::ranges::any_of(std::span(ready).subspan(1), passed) ||
                                std::ranges::any_of(waiting, passed))};
  std::vector<model::PrefillLane> lanes{{leader.processed, ownRows(leader)}};
  while (lanes.front().rows > kMinimumPrefillRows && !withinPairs(lanes))
    lanes.front().rows = tilesDown(lanes.front().rows / 2, leader.remaining());
  // Joiners never take a unit past its rows, nor a cut one past the decode gap or its leader's own time,
  // nor a lone lane's past isolatedPrefillMilliseconds.
  const uint32_t unitRows =
      bounded(*leader.request)
          ? kChunk
          : group || cut || !std::isfinite(config_.isolatedPrefillMilliseconds)
                ? groupRows(leader)
                : std::min(groupRows(leader), isolatedRows(leader, groupRows(leader)));
  uint32_t rows = std::min(unitRows, lanes.front().rows);
  if (cut)
    std::tie(rows, result.unit.cause) = cutRows(leader, rows);
  result.boundCuts += rows < lanes.front().rows;
  lanes.front().rows = rows;
  const double budget = cut ? std::max(config_.decodeGapMilliseconds, predicted(lanes)) : 0.0;
  const std::vector<double> reads = readTimes(leader, rows, in);
  if (!reads.empty())
    result.readsLeft = reads.back();
  uint32_t passes = passesFor(lanes, group, result.readsLeft);
  std::vector<Lane> members{leader};
  for (auto view = ready.begin() + 1; view != ready.end(); ++view) {
    if (view->request->spec.priority != tier || lanes.size() == limits_.lanes)
      break;
    if (groups(*view) && !group)
      continue;
    // The fewest rows that spare the lane one of its own commands.
    const uint32_t joins = std::min(
        view->remaining(), tilesUp((view->remaining() - 1) % std::min(groupRows(*view), view->shape.rowCap) + 1));
    // A first token waits for the whole command, so here a joiner takes several chunks only to end its own prompt.
    if (joins > kChunk &&
        (bounded(*view->request) || (lanes.front().rows == leader.remaining() && joins < view->remaining())))
      continue;
    std::vector<model::PrefillLane> with = lanes;
    with.push_back({view->processed, joins});
    model::ChunkFill fill;
    for (const model::PrefillLane &lane : with)
      fill.add(lane.rows);
    if (fill.rows > unitRows || fill.lanesPastChunk > 1 || !withinPairs(with) ||
        (cut && predicted(with) > budget))
      continue;
    const std::vector<double> own = group ? readTimes(*view, joins, in) : std::vector<double>{};
    const double readsLeft = result.readsLeft + (own.empty() ? 0.0 : own.back());
    const uint32_t joined = passesFor(with, group, readsLeft);
    const auto mayHoldIndexPages = [&](const Lane &member) {
      return member.shape.indexPages || (joined > 1 && member.shape.gainsIndexPages);
    };
    const auto holding = std::ranges::count_if(members, mayHoldIndexPages) + mayHoldIndexPages(*view);
    if (static_cast<uint32_t>(holding) > limits_.indexPageLanes) {
      ++result.indexPageConflicts;
      continue;
    }
    members.push_back(*view);
    lanes = std::move(with);
    passes = joined;
    result.readsLeft = readsLeft;
  }
  result.plan.kind = WorkKind::Prefill;
  // A lead reads no spilled history.
  if (lanes.size() == 1 && !leader.shape.indexPages && !leader.shape.gainsIndexPages)
    result.plan.lead = leadBesideReads(leader, rows, passes, reads);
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
  std::ranges::sort(ready, {}, [](const Request *request) {
    return std::tie(request->spec.priority, request->lastDecodeDispatch, request->order);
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
    if (plan.width() == limits_.lanes)
      break;
  }
  return plan;
}

void Scheduler::commit(const BatchPlan &plan, const PlanInputs &in) {
  if (active_ || plan.empty() ||
      plan.width() > limits_.lanes) {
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
  // An image unit leaves alone what a command between its passes holds.
  if (in.passes ? prefill && !plan.images && !samePlan(plan, in.passes->plan)
                : plan.pass || (plan.passes > 1 && !prefill))
    throw std::logic_error("batch no longer matches scheduler state");
  const RequestPriority priority = get(plan.items.front().requestId).spec.priority;
  if (prefill)
    prefillDispatchOrder_ = decodeDispatchOrder_;
  if (prefill && !plan.pass && !plan.images) {
    counters_.passCommands += plan.passes > 1;
    ++counters_.prefillBatches;
    std::vector<model::PrefillLane> lanes;
    for (const BatchItem &item : plan.items) {
      lanes.push_back({item.promptOffset, item.tokenCount});
      Request &request = get(item.requestId);
      const uint32_t end = item.promptOffset + item.tokenCount;
      counters_.prefillRows += end - std::clamp(request.rowsCounted, item.promptOffset, end);
      request.rowsCounted = std::max(request.rowsCounted, end);
    }
    const bool planned = lastPlanned_ && samePlan(lastPlanned_->plan, plan);
    if (planned) {
      counters_.boundCuts += lastPlanned_->boundCuts;
      counters_.indexPageConflicts += lastPlanned_->indexPageConflicts;
    }
    unit_ = planned ? lastPlanned_->unit : Unit{};
    const model::CommandWork work = work_.prefillWork(lanes);
    command_ = {.rows = static_cast<uint32_t>(rowsOf(lanes)),
                .layerPairs = work.layerAttentionPairs,
                .attentionPairs = work.attentionPairs,
                .led = bool(plan.lead),
                .reads = planned && lastPlanned_->readsLeft > 0.0};
  } else if (!prefill) {
    const uint64_t dispatchOrder = ++decodeDispatchOrder_;
    for (const BatchItem &item : plan.items)
      get(item.requestId).lastDecodeDispatch = dispatchOrder;
    ++counters_.decodeBatches;
    ++counters_.decodeBatchesByWidth[plan.width() - 1];
  }
  lastPlanned_.reset();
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
    if (prefill && !plan.commitsRows()) {
      // Only the last pass consumes rows: a lane that ends meanwhile stays in the command until then.
      if (result.consumedPromptTokens || result.finished)
        throw std::logic_error("prefill completion row count changed");
    } else if (prefill) {
      if (result.consumedPromptTokens != item.tokenCount ||
          item.promptOffset != request.promptProcessed) {
        throw std::logic_error("prefill completion row count changed");
      }
      request.promptProcessed += result.consumedPromptTokens;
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
        request.overtaken = 0.0;
    } else {
      request.decodeStage = result.nextDecodeStage;
      request.phase = result.finished ? Phase::Completed : Phase::Decode;
    }
  }
  const RequestPriority priority = get(plan.items.front().requestId).spec.priority;
  // Decoders it was planned without could not have run.
  const bool owesDecode = prefill && std::ranges::any_of(requests_, [&](const auto &entry) {
                            const auto &[id, peer] = entry;
                            return peer.phase == Phase::Decode && peer.spec.priority <= priority &&
                                   !listed(excluded_, id);
                          });
  if (prefill && timed && activeContended_)
    contendedPrefill_.add(static_cast<uint64_t>(wallMilliseconds * 1e6));
  if (prefill && !plan.images) {
    ++counters_.prefillUnits;
    const model::LayerRange ran = model::passLayers(plan.layer, plan.passes - plan.pass, limits_.layers);
    command_.milliseconds += wallMilliseconds;
    // A pass before the first attended one may hold a wait that no other has.
    if (!command_.attended || wallMilliseconds > command_.heaviestMilliseconds) {
      command_.heaviestMilliseconds = wallMilliseconds;
      command_.layerMilliseconds = wallMilliseconds / (ran.end - ran.first);
    }
    command_.timed = command_.timed && timed && sample.representative;
    command_.attended = command_.attended || ((plan.pass || !command_.reads) &&
                                              sample.work.attentionPairs >= sample.work.layerAttentionPairs);
    if (plan.commitsRows() && command_.timed && !command_.led) {
      measured_ = command_;
      PrefillCost &cost = unit_.cause == UnitCause::GroupPass
                              ? groupCost_
                              : costs_[split(command_.rows)];
      cost.observe(command_.rows, command_.attentionPairs, command_.milliseconds);
    }
    if (plan.commitsRows() && std::isfinite(command_.milliseconds) && command_.milliseconds > 0.0)
      overtake(plan, priority);
    if (timed) {
      const auto cause = static_cast<size_t>(unit_.cause);
      unitTimes_[cause].add(static_cast<uint64_t>(wallMilliseconds * 1e6));
      counters_.units[cause].rows += command_.rows;
      counters_.units[cause].lanes += plan.width();
      counters_.units[cause].overdueLeaders += unit_.overdue;
    }
  }
  // A lane that waits for its mask is owed nothing, as it could not have decoded.
  if (timed) {
    // Decode cycles and image units count with the turn of the rows after them (overtake).
    if (!prefill || plan.images)
      for (auto &[_, request] : requests_)
        if (request.spec.priority == priority && !request.suspended && waitsToPrefill(request))
          request.sinceTurn += wallMilliseconds;
    if (plan.images)
      longPromptCredit_ = std::min(0.0, longPromptCredit_ + config_.longPromptShare * wallMilliseconds);
    if (!prefill)
      decodeDebtMilliseconds_ = std::max(0.0, decodeDebtMilliseconds_ - wallMilliseconds);
    else if (owesDecode)
      decodeDebtMilliseconds_ += config_.decodeShare * wallMilliseconds;
  }
  // A unit that owes nothing sets it too, as it still lies in the gap of a decoder left out of it.
  if (prefill)
    waitEndMilliseconds_ = now + (timed ? std::min(wallMilliseconds, config_.decodeGapMilliseconds) : 0.0);
  // An earlier pass can still be discarded.
  if (!prefill || plan.commitsRows()) {
    for (const StepResult &result : results) {
      Request &request = get(result.requestId);
      // A restore handing back to decode has no new output yet: it keeps its turn through one decode.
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
  // Lanes the plan excluded were not overtaken (commit).
  const double milliseconds = command_.milliseconds;
  uint64_t youngestServed = 0;
  for (const BatchItem &item : plan.items)
    youngestServed = std::max(youngestServed, get(item.requestId).order);
  for (auto &[id, request] : requests_) {
    if (request.spec.priority != priority)
      continue;
    const double turn = milliseconds + std::exchange(request.sinceTurn, 0.0);
    if (request.suspended || !waitsToPrefill(request) || listed(excluded_, id))
      continue;
    if (const BatchItem *const item = itemOf(plan.items, id))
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
  // Its passes run again, so their time counts as spent behind the higher priority.
  if (!superseded || !std::isfinite(command_.milliseconds) || command_.milliseconds <= 0.0)
    return;
  for (const auto &item : command.plan.items) {
    Request &request = get(item.requestId);
    if (request.spec.priority != RequestPriority::Foreground)
      request.starved = request.starved.value_or(0.0) + command_.milliseconds;
  }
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
  return const_cast<Request &>(std::as_const(*this).get(id));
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
  return awaitingAdmission(request.phase) || request.phase == Phase::Prefill;
}

bool Scheduler::leadsBefore(const Lane &a, const Lane &b) noexcept {
  if (a.request->spec.priority != b.request->spec.priority)
    return a.request->spec.priority < b.request->spec.priority;
  if (a.shape.encodesImage != b.shape.encodesImage)
    return a.shape.encodesImage;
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
