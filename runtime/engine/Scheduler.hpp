#pragma once

#include "DecayedSums.hpp"
#include "engine/Types.hpp"
#include "model/CommandCost.hpp"
#include "model/LatencyHistogram.hpp"
#include "model/Model.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

namespace splash::engine {

enum class Phase : uint8_t {
  Queued,
  WaitingResources,
  WaitingPrefix,
  Prefill,
  Decode,
  WaitingMask,
  Completed,
  Cancelled,
  Failed,
};

// The default of --decode-gap, which the server's must match.
inline constexpr double kDefaultDecodeGapMilliseconds = 500.0;

// The starvation interval's default, --starvation-ms's: the server's too,
// which a server test holds to this (dev/tests/server/test_serve_options.py).
inline constexpr double kDefaultStarvationMilliseconds = 10000.0;

// What the scheduler plans with, which a start sets (EngineConfig::scheduling)
// and the scheduler's constructor checks.
struct SchedulerConfig final {
  // --decode-share: decode time owed for each unit of prefill time; zero alternates one command of each kind.
  double decodeShare = 0.5;
  // --decode-gap: the longest prefill unit beside decode, and the longest decode cycle while a prefill waits.
  double decodeGapMilliseconds = kDefaultDecodeGapMilliseconds;
  // --starvation-ms: how long a request waits behind work of a higher
  // priority before it is scheduled one priority up (Scheduler::promoteStarved).
  // Each promotion buys one command of the work above, the time it takes.
  // Positive and finite; whole milliseconds are the command line's to give.
  double starvationMilliseconds = kDefaultStarvationMilliseconds;
  // The share of prefill time that overdue long prompts may take from lanes that would lead them otherwise.
  double longPromptShare = 0.35;
};

struct RequestSpec final {
  uint64_t id = 0;
  RequestPriority priority = RequestPriority::Normal;
  // The prompt, and after resumeFromResources the replayed history.
  uint32_t prefillTokens = 0;
};

struct PrefillAdmission final {
  uint64_t requestId = 0;
  uint32_t cachedTokens = 0;
};

struct LaneShape final {
  uint64_t requestId = 0;
  // The pages of its history that only the SSD cache holds now.
  uint32_t indexPages = 0;
  // It may gain such pages between a command's passes.
  bool gainsIndexPages = false;
  // The most rows its next command may hold: up to a state boundary, or what a refused read of its history left it.
  uint32_t rowCap = std::numeric_limits<uint32_t>::max();
  // It reads spilled history.
  bool spill = false;
  // An image of its prompt is encoded in part, which another lane's image would undo.
  bool encodesImage = false;
  // Its request ended between its command's passes, so it runs to the last pass for no one.
  bool ended = false;
};

// The command between its passes, at its next one.
struct PassProgress final {
  BatchPlan plan;
  RequestPriority priority = RequestPriority::Normal;  // that it was planned at, before any promotion
};

// The request's part of a command; null when it has none.
[[nodiscard]] inline const BatchItem *itemOf(std::span<const BatchItem> items, uint64_t requestId) noexcept {
  const auto found = std::ranges::find(items, requestId, &BatchItem::requestId);
  return found == items.end() ? nullptr : &*found;
}

// What a plan is made from, rebuilt before each.
struct PlanInputs final {
  // The lanes that do not run in it: for want of memory, where a decoder holds back the next prefill unit, or as
  // prompts may pass their image.
  std::span<const uint64_t> excluded;
  // Of the resident prefill lanes and, for admission, of the candidates.
  std::span<const LaneShape> shapes;
  // The command between its passes, if any.
  const PassProgress *passes = nullptr;
  // For admission: admitted requests that restore their prefix from the SSD cache before they run.
  std::span<const PrefillAdmission> restoring;
  // For the next command: starts left waiting with a lane free for them or a lower priority's to take.
  std::span<const PrefillAdmission> waiting;
  // For the next command: the SSD's time for the table rows, not in memory, of the request's chunk from `from`; empty
  // where no table streams.
  std::function<double(uint64_t requestId, uint32_t from)> readMilliseconds;
  double now = 0.0;
};

// What sized a unit: no decoder beside it, the decode gap, the floor, the prompt's rest or a group's pass.
enum class UnitCause : uint8_t { Uncontended, Cut, Floor, Rest, GroupPass };
inline constexpr size_t kUnitCauses = 5;

struct SchedulerSnapshot final {
  uint32_t queued = 0;
  uint32_t waitingResources = 0;
  uint32_t waitingPrefix = 0;
  uint32_t prefilling = 0;
  uint32_t decoding = 0;
  uint32_t waitingMask = 0;
  uint32_t terminal = 0;
  uint64_t prefillBatches = 0;
  // Rows planned again count once.
  uint64_t prefillRows = 0;
  uint64_t decodeBatches = 0;
  std::array<uint64_t, model::ExecutionLimits::maximumBatchWidth>
      decodeBatchesByWidth{};
  double decodeGapTargetMilliseconds = 0.0;
  // The units that ran while a lane of their priority or a higher one decoded.
  model::LatencyStats contendedPrefill;
  // A unit is a command or one pass of it.
  uint64_t prefillUnits = 0;
  uint64_t passCommands = 0;
  uint64_t abandonedPassCommands = 0;
  // Plans whose leader a contended cut or a promotion's bound gave fewer rows than it would run alone.
  uint64_t boundCuts = 0;
  // Plans that left out a lane because a command takes only so many lanes that may hold Index pages.
  uint64_t indexPageConflicts = 0;
  // The timed units by what sized them. longPromptMilliseconds: what overdue long prompts took from their share.
  struct Units final {
    model::LatencyStats milliseconds;
    uint64_t rows = 0, lanes = 0, overdueLeaders = 0;
    double longPromptMilliseconds = 0.0;
  };
  std::array<Units, kUnitCauses> units{};
};

// The cost of a prefill command fitted over the latest ones: a fixed part, a part a row and a part a query-key pair.
class PrefillCost final {
public:
  struct Line final {
    double fixed = 0.0, row = 0.0, pair = 0.0;
    [[nodiscard]] double at(uint64_t rows, uint64_t pairs) const noexcept {
      return fixed + row * double(rows) + pair * double(pairs);
    }
  };
  // None before the first command.
  [[nodiscard]] std::optional<Line> line() const noexcept;
  void observe(uint64_t rows, uint64_t pairs, double milliseconds) noexcept;

private:
  // The sums of 1, R, P, t, RR, RP, PP, Rt and Pt for rows R, pairs P and time t.
  using Sums = DecayedSums<9>;
  Sums sums_;
};

// Within the most urgent priority the fewest remaining rows lead, unless a request is overdue or an image is encoded in
// part.
class Scheduler final {
public:
  // The most lanes whose turns a request waits out before it is overdue, and the most time those take from it.
  static constexpr uint32_t kOvertakeLanes = 8;
  static constexpr double kMostOvertakenMilliseconds = 120'000.0;
  // The fewest rows the pair bound halves a lane's command to.
  static constexpr uint32_t kMinimumPrefillRows = 64;
  // The least rows of a contended unit, as each pays its command's fixed part; a prompt's last two may hold fewer.
  static constexpr uint32_t kFloorRows = 512;
  // How far past a unit's rows a contended rest still runs whole, as another unit would pay a second fixed part.
  static constexpr double kWholeRest = 1.1;

  Scheduler(SchedulerConfig config, const model::CommandLimits &limits, const model::PrefillWorkSource &work);
  // Takes effect from the next plan on. Call between commands, once the one that ended is priced.
  void setLimits(const model::CommandLimits &limits) noexcept { limits_ = limits; }

  void submit(RequestSpec request);
  // At each tick: one level up after SchedulerConfig::starvationMilliseconds of waiting, until it runs. Claims keep their priority.
  void promoteStarved(double nowMilliseconds, const PassProgress *passes);
  void deferAdmission(uint64_t requestId);
  void waitForResources(uint64_t requestId);
  void waitForPrefix(uint64_t requestId);
  void resourcesReady(uint64_t requestId, uint32_t alreadyProcessed);
  void suspendForResources(uint64_t requestId);
  void resumeFromResources(uint64_t requestId, uint32_t alreadyProcessed,
                           uint32_t replayTokens);
  void maskReady(uint64_t requestId);
  void cancel(uint64_t requestId) { end(requestId, Phase::Cancelled); }
  void finish(uint64_t requestId) { end(requestId, Phase::Completed); }
  void fail(uint64_t requestId) { end(requestId, Phase::Failed); }
  void remove(uint64_t requestId);

  [[nodiscard]] std::vector<uint64_t> admissionOrder() const;
  // The candidates that admission starts: those the next command would serve.
  [[nodiscard]] std::vector<uint64_t>
  prefillAdmissionOrder(std::span<const PrefillAdmission> candidates, const PlanInputs &in) const;
  // The highest priority among requests that prefill or decode; prefillAdmissionOrder returns none of a lower one.
  [[nodiscard]] std::optional<RequestPriority> highestRunnablePriority() const noexcept;
  // The next command, or the next pass of the one between its passes. None while a prefill unit waits for a decoder.
  [[nodiscard]] std::optional<BatchPlan> next(const PlanInputs &in) const;
  // While prefill owes decode time: until when next() waits for a decoder whose memory lands.
  [[nodiscard]] std::optional<double> waitsUntil(const PlanInputs &in) const;
  // Call once such a wait is over: it works off prefill's debt as that decoder's decode would have.
  void waited(double milliseconds) noexcept;
  // Whether `plan` is a prefill that abandons the command between its passes.
  [[nodiscard]] bool abandonsPasses(const BatchPlan &plan, const PlanInputs &in) const;
  // Whether the command between its passes yields to the request, of a higher priority than it was planned at.
  [[nodiscard]] bool yieldsTo(uint64_t requestId, const PlanInputs &in) const;
  // Whether the prefill may run between two image units of `requestId`: it ends its leader's prompt, or the leader has
  // fewer rows left. A longer prompt would delay the image without being answered itself.
  [[nodiscard]] bool passesImage(const BatchPlan &plan, uint64_t requestId, const PlanInputs &in) const;
  // The excluded lanes do not count as overtaken: they were blocked, or prompts passed their image, whose time the
  // engine bounds.
  void commit(const BatchPlan &plan, const PlanInputs &in);
  // `now` is when the unit ended. A pass before the command's last and an image unit consume no rows and end no lane.
  void complete(const BatchPlan &plan, std::span<const StepResult> results,
                const model::CommandSample &sample, double now);
  // The pass after `plan`, which may split the layers left anew by their time.
  [[nodiscard]] BatchPlan nextPass(const BatchPlan &plan) const;
  // Where a prefill of a higher priority superseded the command, its lanes count the time its passes took as waited.
  void abandoned(const PassProgress &command, bool superseded);

  [[nodiscard]] Phase phase(uint64_t requestId) const;
  // Above its own while it starves.
  [[nodiscard]] RequestPriority priority(uint64_t requestId) const;
  [[nodiscard]] DecodeStage decodeStage(uint64_t requestId) const;
  // Kept in a terminal phase until remove(), for the engine to end the continuation.
  [[nodiscard]] bool suspended(uint64_t requestId) const;
  [[nodiscard]] uint64_t submissionOrder(uint64_t requestId) const;
  [[nodiscard]] uint32_t promptProcessed(uint64_t requestId) const;
  [[nodiscard]] SchedulerSnapshot snapshot() const noexcept;

private:
  struct Request final {
    // spec.priority is what it is scheduled at, `own` what it was submitted with, `starved` its time to a promotion.
    RequestSpec spec;
    RequestPriority own = RequestPriority::Normal;
    std::optional<double> starved;
    Phase phase = Phase::Queued;
    uint32_t promptProcessed = 0;
    // It comes back through resumeFromResources, never through resourcesReady.
    bool suspended = false;
    DecodeStage decodeStage = DecodeStage::Regular;
    uint64_t order = 0;
    uint64_t lastDecodeDispatch = 0;
    // What later arrivals' turns took, less its rows' share. A turn: a prefill command, and the decode cycles and image
    // units before it.
    double overtaken = 0.0;
    // Those since the last turn of its priority, which the next turn adds.
    double sinceTurn = 0.0;
    // The prompt position up to which prefillRows counts its rows.
    uint32_t rowsCounted = 0;
    [[nodiscard]] bool promoted() const noexcept { return spec.priority != own; }
  };

  struct Lane final {
    const Request *request = nullptr;
    uint32_t processed = 0;
    LaneShape shape;
    bool overdue = false;
    [[nodiscard]] uint32_t remaining() const noexcept { return request->spec.prefillTokens - processed; }
  };
  // longPrompt: an overdue long prompt led ahead of another lane, so its time comes from the long-prompt share.
  struct Unit final {
    UnitCause cause = UnitCause::Uncontended;
    bool overdue = false, longPrompt = false;
  };
  struct Planned final {
    BatchPlan plan;
    uint32_t boundCuts = 0;
    uint32_t indexPageConflicts = 0;
    Unit unit;
    double readsLeft = 0.0;
  };
  [[nodiscard]] Request &get(uint64_t requestId);
  [[nodiscard]] const Request &get(uint64_t requestId) const;
  [[nodiscard]] static bool terminal(Phase phase) noexcept;
  void end(uint64_t requestId, Phase phase);
  [[nodiscard]] static bool waitsToPrefill(const Request &request) noexcept;
  [[nodiscard]] static bool samePlan(const BatchPlan &a, const BatchPlan &b) noexcept;
  [[nodiscard]] static bool leadsBefore(const Lane &a, const Lane &b) noexcept;

  [[nodiscard]] LaneShape shapeOf(uint64_t requestId, const PlanInputs &in) const;
  [[nodiscard]] Lane lane(const Request &request, uint32_t processed, const PlanInputs &in) const;
  // Whether the lane's commands run in layer passes: its target streams experts, or it may read Index pages.
  [[nodiscard]] bool groups(const Lane &lane) const;
  [[nodiscard]] uint32_t groupRows(const Lane &lane) const;
  // What later arrivals may take before the request is overdue; it grows with the rest of its prompt.
  [[nodiscard]] double overdueAfter(const Lane &lane) const;
  // The predicted time of the rest of the lane's prompt in commands of its own.
  [[nodiscard]] double restMilliseconds(const Lane &lane) const;
  // The rows of an uncontended command of the lane.
  [[nodiscard]] uint32_t ownRows(const Lane &lane) const;
  // Whether a command of its own leaves the lane short of its prompt's end.
  [[nodiscard]] bool longPrompt(const Lane &lane) const { return ownRows(lane) < lane.remaining(); }
  [[nodiscard]] bool contended(RequestPriority priority) const;
  // Whether the request, promoted while one of a higher own priority waits to prefill, gets at most a chunk.
  [[nodiscard]] bool bounded(const Request &request) const;
  // The pairs of the heaviest attention layer when `lanes` run as one command.
  [[nodiscard]] uint64_t layerPairs(std::span<const model::PrefillLane> lanes) const;
  [[nodiscard]] bool withinPairs(std::span<const model::PrefillLane> lanes) const;
  // One, or for a group the fewest that each fit in the decode gap; unmeasured, a pass a layer.
  [[nodiscard]] uint32_t passesFor(std::span<const model::PrefillLane> lanes, bool group, double reads) const;
  // The fewest passes of `layers` layers that each fit in the decode gap beside `reads` milliseconds and hold their
  // experts' loads, at least one.
  [[nodiscard]] uint32_t passesOver(uint32_t layers, double layerMilliseconds, double reads = 0.0) const;
  // When the SSD will have read the table rows of each chunk of the lane's next `rows`; empty where no table streams.
  [[nodiscard]] std::vector<double> readTimes(const Lane &lane, uint32_t rows, const PlanInputs &in) const;
  // Commands on the model's faster path have a line of their own, and so have groups.
  [[nodiscard]] PrefillCost::Line lineOf(uint64_t rows) const;
  [[nodiscard]] PrefillCost::Line lineOf(const Lane &lane, uint64_t rows) const;
  [[nodiscard]] bool split(uint64_t rows) const noexcept {
    return limits_.minimumUnitRows > 1 && rows >= limits_.minimumUnitRows;
  }
  [[nodiscard]] double predicted(std::span<const model::PrefillLane> lanes) const;
  // The rows that the decode gap holds, never fewer than the floor's, or the prompt's rest whole or in two even halves.
  [[nodiscard]] std::pair<uint32_t, UnitCause> cutRows(const Lane &leader, uint32_t most) const;
  // The first rows that run ahead of the others' table reads.
  [[nodiscard]] model::PrefillLead leadBesideReads(const Lane &lane, uint32_t rows, uint32_t passes,
                                                   std::span<const double> read) const;
  // Without the lanes that the command between its passes holds.
  [[nodiscard]] std::vector<Lane> readyLanes(const PlanInputs &in) const;
  [[nodiscard]] std::optional<Planned> planPrefill(std::vector<Lane> ready, std::span<const Lane> waiting,
                                                   const PlanInputs &in) const;
  [[nodiscard]] std::optional<BatchPlan> nextPrefill(const PlanInputs &in) const;
  [[nodiscard]] std::optional<BatchPlan> nextDecode(std::span<const uint64_t> excluded) const;
  [[nodiscard]] std::optional<double> waitsForDecoders(const BatchPlan &prefill, const PlanInputs &in) const;
  // Charges a prefill command's time to the requests it passed over and, where it applies, to the long-prompt share.
  void overtake(const BatchPlan &plan, RequestPriority priority);
  // A later decoder starts without the debt owed to earlier ones.
  void dropStaleDecodeDebt() noexcept;

  SchedulerConfig config_;
  model::CommandLimits limits_;
  const model::PrefillWorkSource &work_;
  std::unordered_map<uint64_t, Request> requests_;
  std::optional<BatchPlan> active_;
  // The last prefill plan next() made, whose counts its commit adds to the counters.
  mutable std::optional<Planned> lastPlanned_;
  bool activeContended_ = false;
  // The prefill time overdue long prompts may still take, never above none: unused time is not kept.
  double longPromptCredit_ = 0.0;
  // The lanes the active command was planned without.
  std::vector<uint64_t> excluded_;
  uint64_t order_ = 0;
  uint64_t decodeDispatchOrder_ = 0;
  std::optional<double> starvationTick_;
  // Decode time that prefill owes the lanes that decoded beside it.
  double decodeDebtMilliseconds_ = 0.0;
  // When the next prefill unit's wait for decoders ends at the latest.
  double waitEndMilliseconds_ = 0.0;
  // The decode dispatch order at the last prefill unit's commit.
  uint64_t prefillDispatchOrder_ = 0;
  std::optional<WorkKind> lastCommittedKind_;
  // A prefill command as it ran.
  struct Measured final {
    uint32_t rows = 0;
    // Of its heaviest layer, and of all its layers.
    uint64_t layerPairs = 0, attentionPairs = 0;
    double milliseconds = 0.0;
    // Of its heaviest pass from the first attended one on, until then of its last, and of a layer in that pass.
    double heaviestMilliseconds = 0.0;
    double layerMilliseconds = 0.0;
    // A lead reads layers' weights twice, so its command prices no other.
    bool timed = true, led = false;
    // Table rows were left to read as it began; a pass past the wait for them ran the heaviest attention layer.
    bool reads = false, attended = false;
  };
  // The command in flight or between its passes, and the last one that completed timed.
  Measured command_;
  std::optional<Measured> measured_;
  // The cost lines of whole commands, below the faster path's least rows and from them, and of groups.
  std::array<PrefillCost, 2> costs_;
  PrefillCost groupCost_;
  Unit unit_;
  SchedulerSnapshot counters_;
  model::FineLatencyHistogram contendedPrefill_;
  std::array<model::FineLatencyHistogram, kUnitCauses> unitTimes_;
};

} // namespace splash::engine
