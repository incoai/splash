#pragma once

#include "DecayedSums.hpp"
#include "engine/Types.hpp"
#include "model/CommandCost.hpp"
#include "model/LatencyHistogram.hpp"
#include "model/Model.hpp"

#include <array>
#include <cstdint>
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

// G's default, --decode-gap's: the server's too, which a server test holds to
// this (dev/tests/server/test_serve_options.py).
inline constexpr double kDefaultDecodeGapMilliseconds = 500.0;

// What the scheduler plans with, which a start sets (EngineConfig::scheduling)
// and the scheduler's constructor checks.
struct SchedulerConfig final {
  // --decode-share: decode time owed for each unit of time a prefill runs
  // while requests of equal or higher priority decode, nonnegative and
  // finite. At 0.5 a stream keeps about a third of its solo rate through a
  // long prefill, which meanwhile takes 1.5x as long; zero alternates one
  // command of each kind.
  double decodeShare = 0.5;
  // --decode-gap, G: the longest a prefill unit (a command, or one pass of
  // it) may take while requests of equal or higher priority decode, as its
  // commands' measured cost puts it; a unit takes longer only where one layer
  // of a group does, or where a cut holds its floor's rows or runs a rest
  // whole (Scheduler::cutRows). While a prefill of the decoding lanes' own
  // priority waits, G bounds their decode cycle too, by its step's predicted
  // cost (BatchPlan::cycleBoundMilliseconds), where the runtime's step tables
  // price its rows (StepCosts::choose): not the cycles of a target whose
  // experts stream, which its cost line sizes, of --verify-rows all, of a lane
  // count no table prices, or a forced step's (warmup's, a measurement's or a
  // test's). Finite and positive.
  double decodeGapMilliseconds = kDefaultDecodeGapMilliseconds;
  // The longest a lone lane's prefill command may take, in milliseconds: macOS
  // aborts one that holds the display and the engine restarts. Infinite leaves
  // whole chunks. Finite and positive.
  double isolatedPrefillMilliseconds = std::numeric_limits<double>::infinity();
  // The most of prefill time, above none and at most all of it, that overdue
  // long prompts may take leading lanes that would lead them otherwise,
  // however many wait. No option sets it: every start keeps it, and only
  // tests vary it.
  double longPromptShare = 0.35;
};

struct RequestSpec final {
  uint64_t id = 0;
  RequestPriority priority = RequestPriority::Normal;
  // Tokens to prefill: the prompt, and after resumeFromResources the
  // replayed history.
  uint32_t prefillTokens = 0;
};

struct PrefillAdmission final {
  uint64_t requestId = 0;
  uint32_t cachedTokens = 0;
};

// A prefill lane as the engine knows it when the scheduler plans: the pages
// of its history only the SSD cache holds now, whether it may gain such
// pages between a command's passes (a Spill lane past its dense history and
// window under --kv-spill always), the most rows a state capture prepare cut
// this tick leaves it, whether it reads spilled history (it holds such
// pages, a candidate's restore brings them, or it spills under --kv-spill
// always), and whether its request ended between its command's passes (a
// cancel, its deadline), so that it runs to the command's last pass for no
// one.
struct LaneShape final {
  uint64_t requestId = 0;
  uint32_t indexPages = 0;
  bool gainsIndexPages = false;
  uint32_t rowCap = std::numeric_limits<uint32_t>::max();
  bool spill = false;
  bool ended = false;
};

// The command between its passes as planning reads it: its plan at its next
// pass, and the priority it was planned at, which a promotion of its lanes
// between its passes leaves (Scheduler::yieldsTo).
struct PassProgress final {
  BatchPlan plan;
  RequestPriority priority = RequestPriority::Normal;
};

// What a plan is made from, rebuilt before each: the lanes that cannot run
// in it (they wait for memory on its way back, or prepare refused or held
// them back this tick), the shapes of the resident prefill lanes and, for
// admission, of the candidates, the command between its passes, if any,
// and, for admission, the admitted requests that restore their prefix from
// the SSD cache before they run, each from the boundary it restores to, or,
// for the next command, the starts admission left waiting with a lane free
// for them or a lower priority's to take, each from the tokens it starts at,
// which an overdue long prompt may lead only within the long-prompt share;
// then which of the lanes left out wait for memory on its way back, and the
// time now, by which a prefill unit waits for decoders among them (waitsUntil).
struct PlanInputs final {
  std::span<const uint64_t> excluded;
  std::span<const LaneShape> shapes;
  const PassProgress *passes = nullptr;
  std::span<const PrefillAdmission> restoring;
  std::span<const PrefillAdmission> waiting;
  std::span<const uint64_t> landing;
  double now = 0.0;
};

// What sized a prefill unit, a command or one pass of it: no lane of its
// priority or a higher one decoded; the leader's rows its cost line puts
// within G (SchedulerConfig::decodeGapMilliseconds), or the floor where
// fewer fit; the rest of the leader's prompt, whole or one of two halves; or
// a pass of a group (Scheduler::cutRows).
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
  // The prefill commands' rows, a command's with its first pass (the
  // matrix's work); rows its lanes plan again after it was abandoned between
  // its passes count once.
  uint64_t prefillRows = 0;
  uint64_t decodeBatches = 0;
  std::array<uint64_t, model::ExecutionLimits::maximumBatchWidth>
      decodeBatchesByWidth{};
  // The decode gap target contended prefill work is sized by (G).
  double decodeGapTargetMilliseconds = 0.0;
  // The wall time of each prefill unit, a command or one pass of it, that ran
  // while a lane of its priority or a higher one decoded: what the target
  // bounds, its quantiles within a millisecond (model::FineLatencyHistogram).
  model::LatencyStats contendedPrefill;
  // Prefill units run; commands that ran in passes, and those abandoned
  // between passes for any reason; plans whose leader a contended cut, or a
  // promotion's bound to one chunk, gave fewer rows than it would run alone;
  // and plans that left a lane out that could have joined them because a
  // command holds at most model::CommandLimits::indexPageLanes lanes whose
  // history may hold Index pages.
  uint64_t prefillUnits = 0;
  uint64_t passCommands = 0;
  uint64_t abandonedPassCommands = 0;
  uint64_t boundCuts = 0;
  uint64_t indexPageConflicts = 0;
  // The timed units by what sized them (UnitCause): their wall times, as
  // contendedPrefill counts them, rows, lanes, how many an overdue request
  // led, and the time of those overdue long prompts took from the long-prompt
  // share, as the share counts it (Scheduler::overtake).
  struct Units final {
    model::LatencyStats milliseconds;
    uint64_t rows = 0, lanes = 0, overdueLeaders = 0;
    double longPromptMilliseconds = 0.0;
  };
  std::array<Units, kUnitCauses> units{};
};

// What a prefill command costs: a fixed part, a part a row and a part a
// query-key pair over its attention layers (CommandWork::attentionPairs),
// fitted over the latest such commands as DecayedSums fits a cost, the
// fixed part and the pair's part shrunk toward none as much as kPriorSamples
// commands spread by a tile's rows and pairs would pull them. Where their
// rows barely vary, which leaves the fixed part to the prior, the line runs
// through their mean at about none of it.
class PrefillCost final {
public:
  struct Line final {
    double fixed = 0.0, row = 0.0, pair = 0.0;
    [[nodiscard]] double at(uint64_t rows, uint64_t pairs) const noexcept {
      return fixed + row * double(rows) + pair * double(pairs);
    }
  };
  // None before a command.
  [[nodiscard]] std::optional<Line> line() const noexcept;
  void observe(uint64_t rows, uint64_t pairs, double milliseconds) noexcept;

private:
  // The decayed sums of 1, the rows R, the pairs P, the time t, and RR,
  // RP, PP, Rt and Pt.
  using Sums = DecayedSums<9>;
  Sums sums_;
};

// One single-owner scheduling policy.
//
// Prefill takes the ready lanes of the most urgent priority. Within it the
// lane of the fewest remaining rows leads, ties in submission order, but for
// an overdue request, which leads, the oldest first: one that turns of its
// priority serving later arrivals and not it, each a prefill command and the
// decode cycles before it, took overdueAfter() from while it waited, with a
// lane or for one, less its rows' share of the time of the turns that served
// it. That is for each other lane, of eight at most, what the rest of its own
// prompt takes to prefill, two minutes in all at most, or where longer, and for
// a promoted request (promoteStarved) always, a unit of G and the decode it
// owes; at one lane every request is overdue. A long prompt, one a command of
// its own leaves short of its end, is overdue only while the units overdue long
// prompts lead ahead of lanes that would lead them otherwise, ready lanes or
// starts left waiting with a lane free or a lower priority's to take, stay
// within the long-prompt share (SchedulerConfig::longPromptShare), however many
// wait; none at one lane, where a prompt holds the only lane, and there prompts
// start in arrival order.
// A group command, whose target streams experts or whose leader has or may gain
// Index pages, holds up to the model's command rows, contended or not, and runs
// in layer passes: as many as the last command's measured time at these rows
// and attention pairs takes of G, every pass before any command was measured.
// Any other command runs whole: a chunk, or while a lane of its priority or a
// higher one decodes (contended), the unit cutRows cuts of the leader's rows
// for G, or the rest of its prompt. A promoted lane leads or joins with at
// most a chunk while a request of a higher own priority waits to prefill
// (bounded).
// A lane joins with the rows that spare it a command of its own where the
// command's rows, those its chunks end with empty included, its time where it
// is contended, lanes past a chunk, Index-page lanes and attention pairs
// allow. If the leader finishes its prompt, a joiner needs to finish too to
// take more than a chunk. A command cuts a prompt only after whole attention
// tiles of its rows or at the prompt's end, as a group's chunk ends after the
// whole tiles of a lane's rows in it (model::chunkPartRows): a row's tile
// holds the rows it holds alone, whatever shares its command. The command
// between its passes runs before any other prefill but one of a higher
// priority than it was planned at (yieldsTo). Decode takes the ready lanes of
// one priority and stage, constrained or not, without waiting for more, so it
// runs only the real shapes of its lanes, M8 to M64, between a command's
// passes too.
class Scheduler final {
public:
  // The most lanes whose other lanes' turns a request waits out before it is
  // overdue (overdueAfter): 63 at 64 lanes would hold a prompt back 47 s at
  // the default G and decode share.
  static constexpr uint32_t kOvertakeLanes = 8;
  // The most time later arrivals' turns take from a request before it is
  // overdue, however long its prompt (overdueAfter): some five times a 16K
  // prompt's prefill on the 48 GB M5 Pro's 27B. Without it a prompt of 128K
  // there would wait out half an hour of them, and any long prompt as long
  // where only commands of a few rows have run, whose time a row says nothing
  // of a chunk's.
  static constexpr double kMostOvertakenMilliseconds = 120'000.0;
  // The fewest rows the pair bound halves a lane's command to.
  static constexpr uint32_t kMinimumPrefillRows = 64;
  // The rows of a contended unit's floor where the Neural Engine split's
  // least rows are not more (cutRows): 1.8.2's. A unit pays its command's
  // fixed part whatever its rows: cut to the 120 rows G holds on the M6's
  // dense 27B with its split off (132 ms a command, 2.97 ms a row), a 64K
  // prompt beside two decoders prefilled 35% slower than alone, and at the
  // floor 4.8% (engine-sim). Before any command was measured G is taken to
  // hold as many rows (lineOf): the first unit is one at the floor.
  static constexpr uint32_t kFloorRows = 512;
  // How far past the unit's time a contended rest still runs whole (cutRows):
  // in two halves its prompt's first token would wait out a decode command
  // and the first half's debt more, and the second half another fixed part.
  static constexpr double kWholeRest = 1.1;

  // `limits`: what one prefill command of the model may hold.
  Scheduler(SchedulerConfig config, const model::CommandLimits &limits, const model::PrefillWorkSource &work);
  // What one prefill command may hold from the next plan on: a Neural Engine
  // split joined the model's commands before any request
  // (model::RuntimeModel::setAneFfn), or pauses, resumes or stops between
  // commands. Its one caller passes the model's limits
  // (Engine::refreshCommandLimits), whose faster path takes a row at least as
  // the constructor requires: model::commandLimits and the CommandLimits
  // default give it one where no split joined, and so do a paused or stopped
  // split's limits (model::Runtime::commandLimits), whose rows the GPU's line
  // prices. The command that ended is priced before its limits change.
  void setLimits(const model::CommandLimits &limits) noexcept { limits_ = limits; }

  void submit(RequestSpec request);
  // At each tick: a request in no command in flight gains the time since the
  // last tick if this one finds work of a higher priority than the one it is
  // scheduled at in service (prefilling, decoding or waiting for its mask).
  // After kStarvationMilliseconds of waiting or lost work (abandoned),
  // promote one level. Lanes between passes rise together (yieldsTo).
  // A committed prefill or decode step restores each lane's priority.
  // Its memory claims still use its original priority (Engine::rankOf).
  void promoteStarved(double nowMilliseconds, const PassProgress *passes);
  void deferAdmission(uint64_t requestId);
  void waitForResources(uint64_t requestId);
  void waitForPrefix(uint64_t requestId);
  void resourcesReady(uint64_t requestId, uint32_t alreadyProcessed);
  void suspendForResources(uint64_t requestId);
  void resumeFromResources(uint64_t requestId, uint32_t alreadyProcessed,
                           uint32_t replayTokens);
  void maskReady(uint64_t requestId);
  void cancel(uint64_t requestId);
  // Ends a request outside a command's completion, as at its length.
  void finish(uint64_t requestId);
  void fail(uint64_t requestId);
  void remove(uint64_t requestId);

  [[nodiscard]] std::vector<uint64_t> admissionOrder() const;
  // The candidates their first command would serve, overdue or left waiting
  // for no other prompt: running them to their prompt's end, leading them now
  // or, beside no Spill lane, next, beside the resident prefill lanes (those
  // of the command between its passes past its rows), and led by none of the
  // requests restoring in `in` once they land.
  // Admission starts only those, planning again without the others until it
  // serves all it plans, with the candidates' shapes in `in`.
  [[nodiscard]] std::vector<uint64_t>
  prefillAdmissionOrder(std::span<const PrefillAdmission> candidates, const PlanInputs &in) const;
  // The highest priority among requests that prefill or decode. A waiting
  // request of a lower priority cannot be in prefillAdmissionOrder's result
  // while it lasts: the plan takes one tier, the highest among resident
  // prefill lanes and candidates, and is dropped when a higher tier decodes.
  [[nodiscard]] std::optional<RequestPriority> highestRunnablePriority() const noexcept;
  // The next command, planned without the excluded lanes. While a command is
  // between its passes (in.passes), that is its next pass or decode, as its
  // lanes' priority and the decode share order them, or a prefill plan that
  // supersedes it (yieldsTo). None while the next prefill unit waits for a
  // decoder whose memory lands (waitsUntil).
  [[nodiscard]] std::optional<BatchPlan> next(const PlanInputs &in) const;
  // When the wait ends for which next() plans nothing: the next prefill
  // unit's for a decoder of its priority or a higher one, among in.landing,
  // that has not decoded since the last prefill unit began, whose gap the
  // unit would hold a second unit of. It waits only while the prefill owes
  // decode time, and at most until the last unit has ended for as long as it
  // took, or for the decode gap target where it took longer (complete). None
  // where no unit waits: no lane left to wait or to wait for, a decoder that
  // can run, or that time past.
  [[nodiscard]] std::optional<double> waitsUntil(const PlanInputs &in) const;
  // The next prefill unit waited `milliseconds` for such a decoder
  // (waitsUntil), a wait now over: it works the prefill's debt off, as that
  // decoder's decode would have. Told once the wait has ended, the debt
  // stands through it: the unit waits its time out, past the debt too, and
  // the decoder whose memory lands in it runs first.
  void waited(double milliseconds) noexcept;
  // Whether `plan` is a prefill plan other than the next pass of the command
  // between its passes, which is abandoned before it commits.
  [[nodiscard]] bool abandonsPasses(const BatchPlan &plan, const PlanInputs &in) const;
  // Whether the request's work abandons the command between its passes: it
  // holds no lane of it and is scheduled above the priority the command was
  // planned at, which a promotion of its lanes leaves. The engine asks it for
  // a plan's leader beside a lane of the command that ended (Engine::tick).
  [[nodiscard]] bool yieldsTo(uint64_t requestId, const PlanInputs &in) const;
  // The excluded lanes are those the plan was made without: blocked, not
  // passed over, so they lose nothing to it. A later pass must be the
  // command's next.
  void commit(const BatchPlan &plan, const PlanInputs &in);
  // A pass before the command's last consumes no rows and ends no lane. A
  // timed command's last pass leaves its rows' time over its passes, image
  // encodes left out, for the next commands to be sized from. A prefill
  // unit, ended at `now`, bounds the next unit's wait for decoders whose
  // memory lands (waitsUntil).
  void complete(const BatchPlan &plan, std::span<const StepResult> results,
                const model::CommandSample &sample, double now);
  // The pass after `plan`, a completed pass before its command's last: it
  // runs from the layer `plan` ended at. Once a pass of the command ran its
  // heaviest attention layer, the layers left are split again into the
  // fewest passes that fit in G at the time a layer of its heaviest pass so
  // far took; until then, or where a pass was untimed, the planned passes
  // stay.
  [[nodiscard]] BatchPlan nextPass(const BatchPlan &plan) const;
  // The command between its passes was abandoned. Where a prefill of a
  // higher priority superseded it (yieldsTo), its lanes below Foreground
  // count the time its passes took as waited (promoteStarved).
  void abandoned(const PassProgress &command, bool superseded);

  [[nodiscard]] Phase phase(uint64_t requestId) const;
  // The priority it is scheduled at: its own, or higher while it starves
  // (promoteStarved).
  [[nodiscard]] RequestPriority priority(uint64_t requestId) const;
  // The stage of its decode commands, which a suspension keeps.
  [[nodiscard]] DecodeStage decodeStage(uint64_t requestId) const;
  // Suspended by suspendForResources and not resumed since; a terminal
  // phase keeps it until remove(), so the engine can end the request's
  // continuation.
  [[nodiscard]] bool suspended(uint64_t requestId) const;
  // The request's place in submission order.
  [[nodiscard]] uint64_t submissionOrder(uint64_t requestId) const;
  [[nodiscard]] uint32_t promptProcessed(uint64_t requestId) const;
  [[nodiscard]] SchedulerSnapshot snapshot() const noexcept;

private:
  struct Request final {
    // spec.priority is the priority it is scheduled at, `own` the one it was
    // submitted with; `starved` is the time it has gained toward a promotion
    // (promoteStarved), none before the first tick that finds it.
    RequestSpec spec;
    RequestPriority own = RequestPriority::Normal;
    std::optional<double> starved;
    Phase phase = Phase::Queued;
    uint32_t promptProcessed = 0;
    // Set by suspendForResources: the request comes back through
    // resumeFromResources, never through resourcesReady.
    bool suspended = false;
    DecodeStage decodeStage = DecodeStage::Regular;
    uint64_t order = 0;
    uint64_t lastDecodeDispatch = 0;
    // The time later arrivals' turns took from it, less its rows' share of
    // its own turns, never below none; none again at its prompt's end or a
    // change of its priority. A turn is a prefill command of its priority and
    // the decode cycles it waited out before it (overtake). At overdueAfter()
    // it is overdue, a long prompt only within the long-prompt share (lane).
    double overtaken = 0.0;
    // The time of its priority's decode cycles that ended while it waited to
    // prefill, since the last turn of its priority: the next one's.
    double waitedDecode = 0.0;
    // The prompt position its committed rows reach in prefillRows, never
    // short of promptProcessed, which rows planned again after their command
    // was abandoned between its passes do not pass; a resume's replay counts
    // again the rows it runs that ran before it, and none it runs that were
    // counted and never ran.
    uint32_t rowsCounted = 0;
    [[nodiscard]] bool promoted() const noexcept { return spec.priority != own; }
  };

  // A prefill lane as planning weighs it.
  struct Lane final {
    const Request *request = nullptr;
    uint32_t processed = 0;
    LaneShape shape;
    bool overdue = false;
    [[nodiscard]] uint32_t remaining() const noexcept { return request->spec.prefillTokens - processed; }
  };
  // What sized a unit, whether an overdue request led it, and whether that
  // was a long prompt ahead of a lane only as it was overdue, taking from the
  // long-prompt share (planPrefill).
  struct Unit final {
    UnitCause cause = UnitCause::Uncontended;
    bool overdue = false, longPrompt = false;
  };
  // A plan and what planning it counted: a leader a cut or a promotion's
  // bound gave fewer rows, joinable lanes left out for the Index-page lanes,
  // and its unit.
  struct Planned final {
    BatchPlan plan;
    uint32_t boundCuts = 0;
    uint32_t indexPageConflicts = 0;
    Unit unit;
  };
  [[nodiscard]] Request &get(uint64_t requestId);
  [[nodiscard]] const Request &get(uint64_t requestId) const;
  [[nodiscard]] static bool terminal(Phase phase) noexcept;
  // Whether it has prompt rows to run, with a lane or waiting for one.
  [[nodiscard]] static bool waitsToPrefill(const Request &request) noexcept;
  [[nodiscard]] static bool samePlan(const BatchPlan &a, const BatchPlan &b) noexcept;
  // Whether prefill takes lane `a` before lane `b`: the order planning leads
  // by and joins in.
  [[nodiscard]] static bool leadsBefore(const Lane &a, const Lane &b) noexcept;

  [[nodiscard]] LaneShape shapeOf(uint64_t requestId, const PlanInputs &in) const;
  [[nodiscard]] Lane lane(const Request &request, uint32_t processed, const PlanInputs &in) const;
  [[nodiscard]] std::vector<model::PrefillLane> prefillLanes(std::span<const BatchItem> items,
                                                             const PlanInputs &in) const;
  // Whether the lane's commands are groups, of up to the model's command
  // rows in layer passes: the target streams experts, or the lane has or may
  // gain Index pages, whose reads a pass bounds as rows cannot.
  [[nodiscard]] bool groups(const Lane &lane) const;
  // The most rows a command of the lane alone holds: the model's command
  // rows where it groups, else a chunk.
  [[nodiscard]] uint32_t groupRows(const Lane &lane) const;
  // The time later arrivals' turns take from the lane's request before it is
  // overdue: for each other lane of a full batch, of at most kOvertakeLanes
  // lanes, what the rest of its own prompt takes to prefill, in all at most
  // kMostOvertakenMilliseconds, or where longer a unit of G and the decode it
  // owes. So a prompt waits for later ones by its own length. Counted in
  // units of G alone, an agent's turn led after some two commands of the 48
  // GB M5 Pro's 27B, then 1.7 s each at the median, and a 16K prompt took its
  // share of prefill from its first seconds on, though its first token waits
  // for its last command and an early one brings it no sooner. A promoted
  // request waits out the units alone: its promotion buys one command and
  // starts the wait over, so that by its own length a long prompt would wait
  // two minutes for each.
  [[nodiscard]] double overdueAfter(const Lane &lane) const;
  // The time the line puts on the rest of the lane's prompt in commands of its
  // own: the groups' line where it runs in them, once a group ran.
  [[nodiscard]] double restMilliseconds(const Lane &lane) const;
  // The rows of an uncontended command of the lane: a chunk, or a group's.
  [[nodiscard]] uint32_t ownRows(const Lane &lane) const;
  // Whether the lane's prompt is long: a command of its own leaves it short
  // of its end.
  [[nodiscard]] bool longPrompt(const Lane &lane) const { return ownRows(lane) < lane.remaining(); }
  [[nodiscard]] bool contended(RequestPriority priority) const;
  // Whether the request leads or joins with at most a chunk: it is promoted
  // while a request of a higher own priority, which would wait for the whole
  // command, waits to prefill.
  [[nodiscard]] bool bounded(const Request &request) const;
  // The heaviest attention layer's pairs of `lanes` as one command.
  [[nodiscard]] uint64_t layerPairs(std::span<const model::PrefillLane> lanes) const;
  [[nodiscard]] bool withinPairs(std::span<const model::PrefillLane> lanes) const;
  // The passes of a command of `lanes` as its first pass runs: one but for a
  // group; for a group the fewest whose every pass holds no more layers than
  // fit in G at the time a layer of the last command's heaviest pass took,
  // scaled up by these rows and pairs where more, never down (a command's
  // fixed part does not shrink with its rows); every layer its own pass
  // before any command was measured. Its later passes may be sized from its
  // own passes (nextPass). A pass holds whole layers, so passes are sized by
  // the time a layer took; a cost line (groupCost_) prices a whole command,
  // its layers together, and sizes no pass.
  [[nodiscard]] uint32_t passesFor(std::span<const model::PrefillLane> lanes, bool group) const;
  // The fewest passes of `layers` layers whose every pass holds no more
  // layers than fit in G at `layerMilliseconds` a layer, at least one.
  [[nodiscard]] uint32_t passesOver(uint32_t layers, double layerMilliseconds) const;
  // The line that prices a command of `rows` rows: its commands' below the
  // least rows of the model's faster path (CommandLimits::minimumUnitRows),
  // whose FFN runs on the GPU alone, or from them; the other's while it has
  // none; before any command, G over kFloorRows a row.
  [[nodiscard]] PrefillCost::Line lineOf(uint64_t rows) const;
  [[nodiscard]] bool split(uint64_t rows) const noexcept {
    return limits_.minimumUnitRows > 1 && rows >= limits_.minimumUnitRows;
  }
  // The time the line puts on a command of `lanes`.
  [[nodiscard]] double predicted(std::span<const model::PrefillLane> lanes) const;
  // The most whole tiles of rows, up to `most`, the line puts within
  // `milliseconds` for a lane at `lane`'s position, its rows aside; none
  // where no tile fits.
  [[nodiscard]] uint32_t rowsWithin(model::PrefillLane lane, double milliseconds, uint32_t most) const;
  // The cut: a contended unit's rows for `leader`, of at most `most` (its
  // own rows, which the pair bound may halve), and what sized them. A unit
  // holds the most whole tiles the line puts within G at its depth, never
  // fewer than the floor: kFloorRows, or the Neural Engine FFN split's least
  // rows where more, so that the split takes a contended prompt's commands as
  // it takes its chunks. The rest of its prompt runs whole where the line
  // puts it within kWholeRest of the unit's time, G or what the floor's rows
  // take there where that is more; in two even halves in turn where two
  // units within G hold it, the first of the floor's rows or more and the
  // second of no fewer than the split takes; and with the unit where that
  // would leave fewer than the split's least rows of it.
  [[nodiscard]] std::pair<uint32_t, UnitCause> cutRows(const Lane &leader, uint32_t most) const;
  // The rows of a lone lane's command that keep its time within
  // isolatedPrefillMilliseconds: at most `most`, at most a chunk, and never
  // fewer than kMinimumPrefillRows once a command was measured
  // (kIsolatedPrefillFirstRows before one was); a rest below that floor runs
  // with the unit. Infinite leaves the lane's whole command.
  [[nodiscard]] uint32_t isolatedRows(const Lane &leader, uint32_t most) const;
  // The resident prefill lanes a plan may serve: those it is not made
  // without, that did not end and that no command between its passes holds,
  // whose next pass is their next work.
  [[nodiscard]] std::vector<Lane> readyLanes(const PlanInputs &in) const;
  [[nodiscard]] std::optional<Planned> planPrefill(std::vector<Lane> ready, std::span<const Lane> waiting) const;
  [[nodiscard]] std::optional<BatchPlan> nextPrefill(const PlanInputs &in) const;
  [[nodiscard]] std::optional<BatchPlan> nextDecode(std::span<const uint64_t> excluded) const;
  // When `prefill`, which runs as no decode can, stops waiting for decoders
  // whose memory lands; none where it does not wait (waitsUntil).
  [[nodiscard]] std::optional<double> waitsForDecoders(const BatchPlan &prefill, const PlanInputs &in) const;
  // A prefill command's time, at its last pass where it is finite and above
  // none, whether or not it sizes later commands: with the decode cycles
  // before it, taken from the requests it passed over, its rows' share given
  // back to each of its lanes (Request::overtaken); and alone, its long-prompt
  // share added to the credit, all of it taken, and counted, where an overdue
  // long prompt took the unit from that share (longPromptCredit_).
  void overtake(const BatchPlan &plan, RequestPriority priority);
  // Debt is owed only to requests that decode or wait for a mask: once the
  // last one leaves, a later decoder starts without it.
  void dropStaleDecodeDebt() noexcept;
  // A prompt that completed leaves its aging behind.
  static void promptCompleted(Request &request) noexcept;

  SchedulerConfig config_;
  model::CommandLimits limits_;
  const model::PrefillWorkSource &work_;
  std::unordered_map<uint64_t, Request> requests_;
  std::optional<BatchPlan> active_;
  // The prefill plan next() made last and what planning it counted, which
  // its commit adds to the counters; the commit of any plan clears it.
  mutable std::optional<Planned> lastPlanned_;
  // Whether the prefill unit in flight was contended when it committed, as
  // planning bounds units: what contendedPrefill_ counts.
  bool activeContended_ = false;
  // The prefill time overdue long prompts may still take: each prefill
  // command adds the long-prompt share of the time it took, whether or not
  // that time sizes later commands, and one an overdue long prompt took from
  // that share takes all of it (overtake). A long prompt is overdue only
  // while it is not below none, and it never rises above none: time no long
  // prompt took is not kept for later.
  double longPromptCredit_ = 0.0;
  // The lanes the active command was planned without.
  std::vector<uint64_t> excluded_;
  uint64_t order_ = 0;
  uint64_t decodeDispatchOrder_ = 0;
  // When promoteStarved last ran: what the next one counts from.
  std::optional<double> starvationTick_;
  double decodeShare_;
  // Decode time that prefill still owes the lanes that decoded beside it
  // (not those waiting for a mask): equal-priority decode runs until its
  // commands' wall time, and the time the next prefill unit waited for
  // decoders whose memory lands (waited), have worked it off.
  double decodeDebtMilliseconds_ = 0.0;
  // When the next prefill unit's wait for decoders whose memory lands ends at
  // the latest: the end of the last prefill unit and the time it took, at
  // most the decode gap target (complete). A time, set as that unit ends, so
  // the wait ends by itself, and once for a unit.
  double waitEndMilliseconds_ = 0.0;
  // The decode dispatch order when the last prefill unit committed: a lane
  // whose last decode dispatch is no later has not decoded since.
  uint64_t prefillDispatchOrder_ = 0;
  std::optional<WorkKind> lastCommittedKind_;
  // A prefill command as it ran: its rows, the attention pairs of its
  // heaviest layer and of all its layers, its rows' time over its passes and
  // in its heaviest, and the time a layer of that pass took (each pass's own
  // cost included), image encodes left out; whether every pass of it was
  // timed and representative, and whether a pass of it computed its heaviest
  // attention layer's pairs (before one did, its time a layer holds none of
  // its attention).
  struct Measured final {
    uint32_t rows = 0;
    uint64_t layerPairs = 0, attentionPairs = 0;
    double milliseconds = 0.0;
    double heaviestMilliseconds = 0.0;
    double layerMilliseconds = 0.0;
    bool timed = true;
    bool attended = false;
  };
  // The command in flight, and the last one that completed timed: what a
  // group's passes are sized from.
  Measured command_;
  std::optional<Measured> measured_;
  // The cost lines of commands that run whole, below the faster path's least
  // rows and from them (lineOf), and of groups, which price a waiting group's
  // rest (restMilliseconds) and size no pass; and the unit in flight.
  std::array<PrefillCost, 2> costs_;
  PrefillCost groupCost_;
  Unit unit_;
  SchedulerSnapshot counters_;
  model::FineLatencyHistogram contendedPrefill_;
  std::array<model::FineLatencyHistogram, kUnitCauses> unitTimes_;
};

} // namespace splash::engine
