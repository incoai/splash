#pragma once

#include "ops/Vision.hpp"
#include "engine/Cache.hpp"
#include "engine/MemoryGovernor.hpp"
#include "engine/MemoryPlan.hpp"
#include "engine/PassCommand.hpp"
#include "engine/Scheduler.hpp"
#include "engine/Types.hpp"
#include "engine/WeightResidency.hpp"
#include "engine/WriteBehind.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace splash::engine {

inline constexpr uint32_t kPrefillCheckpointTokens =
    2 * model::ExecutionLimits::draftContextTokens;
static_assert(kPrefillCheckpointTokens >= model::ExecutionLimits::draftContextTokens &&
                  kPrefillCheckpointTokens % KvCache::pageTokens == 0,
              "a prefill checkpoint interval spans a draft window and whole KV pages");
// How far before a prompt's replay boundary its tail checkpoint sits (addTailCheckpoint): an agent's next turn often
// rewrites the last few dozen tokens of this prompt's last message.
inline constexpr uint32_t kTrimmedTailTokens = 256;
static_assert(kTrimmedTailTokens % KvCache::pageTokens == 0,
              "a tail checkpoint sits on a KV page boundary");
// On a request's wait for memory, and on a recovery drain.
inline constexpr double kResourceWaitTimeoutMilliseconds = 30000.0;
// Memory the engine frees wakes a refused request at once; this retry finds what the host gives back.
inline constexpr double kResourceRetryBackoffMilliseconds = 100.0;
// An idle engine trims its pooled state buffers once the cache would take the conversation as paused.
inline constexpr double kIdleTrimMilliseconds = WriteBehind::kDelayMilliseconds;
// The most output tokens that a request's KV projection counts at admission.
inline constexpr uint32_t kProjectedOutputTokens = 4096;

// Host RGB staged for each priority class, with room for one whole video, whose groups a start stages at once.
inline constexpr uint64_t kImageStagingBytes = 256ULL << 20;
[[nodiscard]] constexpr uint64_t pixelStagingFor(uint32_t videoPool, uint64_t maximumVideoBytes) noexcept {
  return kImageStagingBytes + (videoPool ? maximumVideoBytes : 0);
}

struct EngineConfig final {
  uint32_t maxContext = 0;
  uint32_t vocabularySize = 0;
  // Zero without vision.
  uint32_t maxImagePatches = ops::kMaximumImagePatches;
  uint32_t imagePatchPixels = ops::kImagePatchPixels;
  // Host RGB for pending starts: one limit for Foreground, another for all other requests.
  uint64_t pixelStagingBytes = kImageStagingBytes;
  SchedulerConfig scheduling;
  uint32_t prefillCheckpointTokens = kPrefillCheckpointTokens;
  double resourceWaitTimeoutMilliseconds = kResourceWaitTimeoutMilliseconds;
  MemoryGovernor *governor = nullptr;
  EngineSpillConfig spill;
  // Empty where no weights are released while idle.
  std::optional<WeightResidencyConfig> weights;
  // Tokens of KV that a lone request may hold beside its lane's state and this many more bytes.
  std::function<uint64_t(uint64_t)> residentTokensBeside;
};

[[nodiscard]] std::string resourceTimeoutMessage(metal::AllocationFailure failure);

// Multiples of `interval`, none within a prefill chunk of either end, where a state saves too little.
[[nodiscard]] inline std::vector<uint32_t>
plannedCheckpoints(uint32_t resumeBoundary, uint32_t replayBoundary, uint32_t interval) {
  std::vector<uint32_t> checkpoints;
  if (!interval)
    return checkpoints;
  constexpr uint32_t chunk = model::ExecutionLimits::prefillTokenBudget;
  for (uint64_t boundary =
           (uint64_t{resumeBoundary} + chunk + interval - 1) / interval * interval;
       boundary + chunk <= replayBoundary; boundary += interval)
    checkpoints.push_back(static_cast<uint32_t>(boundary));
  return checkpoints;
}

struct ResourceWaitSnapshot final {
  uint32_t memory = 0;
  uint32_t concurrency = 0;
  uint32_t diskQuota = 0;
  // Starts and resumes left untried because one ahead of them was refused.
  uint32_t heldBehindRefusal = 0;
  // Requests that wait for disk reads of their prefix, not for memory.
  uint32_t restoring = 0;
  uint32_t suspended = 0;
  double oldestWaitMilliseconds = 0.0;
  // Of the wait closest to its limit.
  double stalledWaitMilliseconds = 0.0;
  bool draining = false;
};

struct ActiveRequestSnapshot final {
  uint64_t id = 0;
  Phase phase = Phase::Queued;
  RequestPriority priority = RequestPriority::Normal;
  RequestPriority scheduledPriority = RequestPriority::Normal;
  uint32_t promptTokens = 0;
  uint32_t promptProcessed = 0; // includes cached tokens
  uint32_t generatedTokens = 0;
  uint32_t maxNewTokens = 0;
  KvMode kvMode = KvMode::Resident;
  double ageMilliseconds = 0.0; // filled in by the native runtime, which received the request
};

struct SpillRequestsSnapshot final {
  uint64_t spill = 0;      // starts, as resident
  uint64_t resident = 0;
  uint64_t converted = 0;  // turned to Spill when memory refused their growth
  uint64_t bounded = 0;    // output bounded by the quota or by memory, once a request
  uint64_t lengthEnds = 0; // ended at that bound, or when the SSD cache could hold no more of their KV
  // The converted requests' share of the two counts above.
  uint64_t convertedBounded = 0;
  uint64_t convertedLengthEnds = 0;
  uint64_t refusedQuota = 0;       // the quota cannot hold the prompt
  uint64_t refusedWriteBudget = 0; // the daily write budget is spent
  uint64_t refusedClosed = 0;      // the tier takes no writes
};

// Gaps between a lane's token events over the decode gap, each counted under the first cause that held.
enum class GapCause : uint8_t { PrefillUnit, ClaimWait, SsdRead, PoolRelease, Replan, Other };
inline constexpr size_t kGapCauses = 6;
struct DecodeGapCausesSnapshot final {
  std::array<uint64_t, kGapCauses> gaps{};
  std::array<double, kGapCauses> milliseconds{};
  double prefillMilliseconds = 0.0; // run time of the prefill units that caused gaps
};

struct EngineSnapshot final {
  SchedulerSnapshot scheduler;
  // Not yet finalized, in submission order.
  std::vector<ActiveRequestSnapshot> activeRequests;
  CacheSnapshot resources;
  uint32_t maximumContextTokens = 0;
  uint64_t submitted = 0;
  uint64_t completed = 0;
  uint64_t cancelled = 0;
  // Ended by their deadlines; counted neither as cancelled nor as failed.
  uint64_t timedOut = 0;
  uint64_t failed = 0;
  uint64_t pixelsRequested = 0;
  uint64_t cacheHits = 0;
  uint64_t coldMisses = 0;
  uint64_t reusedTokens = 0;
  uint64_t promptTokens = 0;
  uint64_t reusedDiskTokens = 0;
  std::array<uint64_t, kReuseEnds> reuseEnds{}; // starts, by why their reuse stopped
  // Read from blocks that other requests computed, past the prefix the request started from.
  uint64_t deduplicatedKvTokens = 0;
  uint64_t replayStatePublications = 0;
  uint64_t deduplicatedStatePublications = 0;
  // Published after reclaiming a cached state.
  uint64_t recycledStatePublications = 0;
  // Written straight to disk because no cache slot was free.
  uint64_t diskStatePublications = 0;
  // Taken inside a prefill command, before its end.
  uint64_t stateCaptures = 0;
  // Prefill chunks that ended early at a state boundary, for refused memory or for a waiting request.
  uint64_t captureCuts = 0;
  // Plans sent back to the scheduler because preparing them changed what they were made from.
  uint64_t replans = 0;
  DecodeGapCausesSnapshot decodeGapCauses;
  uint64_t replayStatePublicationFailures = 0;
  uint64_t junctionMaterializations = 0;
  uint64_t junctionMaterializationFailures = 0;
  uint64_t checkpointPublications = 0;
  uint64_t checkpointPublicationFailures = 0;
  uint64_t resourceSuspensions = 0;
  // Resident lanes suspended for a request of a strictly higher priority.
  uint64_t prioritySuspensions = 0;
  uint64_t resourceResumptions = 0;
  // Prefill rows that recompute tokens processed before a preemption.
  uint64_t resourceReplayTokens = 0;
  WriteBehindSnapshot writeBehind;
  SpillRequestsSnapshot spill;
  // From a tick's first planning call to its command's submission.
  model::LatencyStats tickHostMilliseconds;
  uint32_t gpuSharePercent = 100;
  double pausedMilliseconds = 0.0;
};

// submit() throws std::invalid_argument for an invalid request; any other exception is fatal, so nothing rolls back.
class Engine final {
public:
  Engine(EngineConfig config, Cache &cache, model::Model &model,
         EngineEventSink &events);
  // The cache outlives the engine, and another engine may share it.
  ~Engine();

  // The request must have passed protocol::decodeFrame.
  void submit(EngineRequest request);
  // At or after the request's deadline, the request counts as timed out.
  void cancel(uint64_t requestId, double nowMilliseconds);
  // Completes the request, or cancels it if it has generated nothing yet.
  void stop(uint64_t requestId);
  void failRequest(uint64_t requestId, LaneOutcome outcome, std::string message);
  void provideMask(uint64_t requestId, std::span<const uint32_t> words, std::span<const uint32_t> forced);
  // `span` is an index into the request's images.
  void providePixels(uint64_t requestId, uint32_t span, std::vector<uint8_t> pixels);
  void setCompletionNotifier(std::function<void()> notifier);

  // True on progress. Released weights come back one part a tick, and no request runs until all are.
  [[nodiscard]] bool tick(double nowMilliseconds);
  // Also true while weights are written, since their writer may run commands of its own.
  [[nodiscard]] bool commandInFlight() const noexcept {
    return pending_.has_value() || weightsWriting();
  }
  [[nodiscard]] bool idle() const noexcept {
    return requests_.empty() && !pending_;
  }
  [[nodiscard]] std::optional<double> nextWakeupMilliseconds() const;
  [[nodiscard]] EngineSnapshot snapshot() const;
  [[nodiscard]] ResourceWaitSnapshot resourceWaitSnapshot(double nowMilliseconds) const;

  // The control pass, between commands. Also trims the state pool once the engine has been idle.
  void collectLandings(double nowMilliseconds);
  // Both release only while the engine is idle, the first only after the idle delay.
  [[nodiscard]] bool releaseIdleWeights(double nowMilliseconds);
  [[nodiscard]] bool releaseWeights();
  // Called at Ready, so that warmup does not count as idle time.
  void startIdleClock(double nowMilliseconds) noexcept { idleSinceMilliseconds_ = nowMilliseconds; }
  // The percentage of time the GPU may work; pauses between commands keep to it.
  void setGpuShare(uint32_t percent, double nowMilliseconds);
  [[nodiscard]] WeightsSnapshot weightsSnapshot() const;
  [[nodiscard]] bool weightsHeld() const noexcept { return !weights_ || weights_->held(); }
  // The writer thread may allocate and run commands meanwhile, so leave memory and the backend alone.
  [[nodiscard]] bool weightsWriting() const noexcept { return weights_ && weights_->writing(); }
  // For a clean stop, after the last tick(). True once no restore point waits for its write.
  [[nodiscard]] bool flushRestorePoints();

private:
  // An end other than the output's own. A retryAfterSeconds of 0 means at once.
  struct LaneEnd final {
    LaneOutcome outcome;
    std::string message;
    uint32_t retryAfterSeconds = 0;
    bool timedOut = false;
    CapacityShortfall capacity{};
  };

  struct ResourceWait final {
    StateFailure reason = StateFailure::None;
    metal::AllocationFailure allocationFailure = metal::AllocationFailure::None;
    std::optional<double> startedMilliseconds;
    // admissions_ at the refusal: work by lanes admitted before that compete for it restarts the limit.
    std::optional<uint64_t> admittedBefore;
    // The limit counts from here: the refusal, or what restarted it since.
    std::optional<double> limitedFrom;
    double retryMilliseconds = 0.0;
    uint64_t epoch = 0;
    // The refused memory is on its way back; the limit then fires only without progress.
    bool pending = false;
    // Its claim holds room for at most the wait limit from here.
    std::optional<double> pendingSinceMilliseconds;
    bool holdEnded = false;
    // A plan left the lane out though it was ready to retry, so it waits for that plan's command, not for memory.
    bool passedOver = false;
    // Refused the SSD cache's quota of active KV, not memory.
    bool diskQuota = false;
  };

  struct ClaimHandle final {
    MemoryGovernor *governor = nullptr;
    ClaimId id;
    ClaimHandle() = default;
    ClaimHandle(ClaimHandle &&other) noexcept;
    ~ClaimHandle();
    void reset() noexcept;
  };

  struct Request final {
    struct StateBoundary final {
      uint32_t tokens = 0;
      // A rolling checkpoint, retired once a later state is published; otherwise a state later requests resume from.
      bool disposable = false;
      // Planned by addTailCheckpoint; it retires no checkpoint before it.
      bool tail = false;
    };

    EngineRequest request;
    // admissions_ when the request last got a lane; compared with ResourceWait::admittedBefore.
    uint64_t admission = 0;
    std::optional<uint32_t> lane;
    uint32_t promptTokens = 0;
    uint32_t reportedPromptTokens = 0;
    uint32_t replayTokens = 0;
    std::optional<uint32_t> suspendedAt;  // the deepest completedTokens at any suspension; it replays up to there
    // The end of the blocks it restored or published; a resume's past it are another request's.
    uint32_t publishedTokens = 0;
    // In blocks that other requests computed: those its next command will read, then those already read.
    uint32_t unreadDeduplicatedKvTokens = 0;
    uint32_t deduplicatedKvTokens = 0;
    SpeculativeCounts speculation;
    // Chosen at each start attempt, then kept across suspensions; a conversion turns it to Spill once.
    KvMode kvMode = KvMode::Resident;
    bool converted = false;
    // Where its latest start attempt would put its KV.
    std::optional<KvMode> placement;
    // maxNewTokens, or fewer where the quota or memory bounds the output.
    uint32_t outputLimit = 0;
    bool boundCounted = false;
    // The KV a Resident lane must get before it resumes, but no more than a command's rows with a windowed target; a
    // Spill lane takes its replay's pages command by command.
    uint64_t resumeKvTargetTokens = 0;
    ResourceWait resourceWait;
    ClaimHandle claim;
    // Image spans whose pixels it asked for and still lacks.
    std::vector<uint32_t> pixelsAwaited;
    // Its latest start or resume was refused; it holds back the later ones that compete for the same resource.
    bool refusedResources = false;
    // It has waited for memory, which ranks it by arrival ahead of later requests.
    bool waitedForMemory = false;
    // The refused request that held it back in the latest admission pass.
    std::optional<uint64_t> heldBehind;
    // The most rows this tick: up to a state boundary whose capture was refused or that a waiting request needs.
    std::optional<uint32_t> rowCap;
    // The most rows of a lone lane's next prefill command: halved on a refusal, doubled after a run.
    uint32_t fittingRows = std::numeric_limits<uint32_t>::max();
    // States reserved for a plan that was sent back; the new plan takes them if it runs the same rows this tick.
    struct KeptCaptures final {
      uint32_t start = 0, end = 0;
      std::vector<StateCapture> states;
      std::vector<LaneCapture> captures;
    };
    std::optional<KeptCaptures> keptCaptures;
    // The prompt, then the committed output; request.prompt is empty.
    std::vector<uint32_t> exactTokens;
    // Where its reply opens its first tool call: the newest tag that may open one, until callOpened.
    uint32_t callAt = 0;
    bool callOpened = false;
    // Sent once prefill selected it; the first decode cycle commits it and must not send it again.
    std::optional<uint32_t> sentFirstToken;
    // What has held back its first tokens, by cause, until they are sent.
    TtftParts held{};
    std::optional<double> heldSince;
    TtftPart heldBy = TtftPart::Rest;
    bool firstTokenSent = false;
    // The last token event, and what has happened since that may explain a long gap; the counters are as of then.
    std::optional<double> lastTokenMilliseconds;
    struct GapSince final {
      double prefillMilliseconds = 0.0;
      bool claimWaited = false;
      bool ssdRead = false;
      uint64_t poolReleases = 0;
      uint64_t replans = 0;
    } gapSince;
    // The model held an anchor, the token it selected last, when the lane was suspended.
    bool suspendedWithAnchor = false;
    bool readAhead = false;
    std::optional<CacheProbe> admissionProbe;
    std::pair<uint64_t, uint32_t> sharedPrefix{};  // producer admission, shared tokens
    std::vector<StateBoundary> stateBoundaries;
    size_t stateBoundaryCursor = 0;
    uint64_t peersThrough = 0;  // submissions considered for shared boundaries
    StateCheckpoint latestCheckpoint;
    // latestCheckpoint is this prompt's tail checkpoint.
    bool latestCheckpointTail = false;
    // The block of the conversation's branch point on this chain, which its states record; 0 for none.
    uint64_t branchPoint = 0;
    uint32_t captureRefusedAt = 0;
    // Its prompt renders an earlier reply back; its own last state then stays ordinary.
    bool rendersReplies = false;
    // The state at the prompt's replay boundary, in use until the request ends, suspended or not.
    StateUse replayPoint;
    // The restored state's block, until a step computed from it reports a finite result.
    std::optional<uint64_t> unprovenState;
    bool finalized = false;
    // Applied once the work that holds the lane is over; the first end stands.
    std::optional<LaneEnd> pendingEnd;
    std::optional<double> maskRequestedMilliseconds;
    std::vector<float> scoreLogits;
    uint32_t failedRestoreTokens = 0; // where a failed restore would have resumed, until the next start reports it
    uint32_t diskRestoredTokens = 0;  // KV that only the SSD cache held
    struct Restore {
      CacheLookup lookup;
      DraftContextPlan draft;
      // Null when the state was in RAM.
      std::unique_ptr<StateRestore> ticket;
    };
    std::optional<Restore> restore;
  };

  struct Reservation final {
    std::shared_ptr<StateReservation> buffers;
    bool recycled = false; // reclaimed from cached memory
    metal::AllocationFailure failure = metal::AllocationFailure::None;
  };
  struct Pending final {
    BatchPlan plan;
    // Of each plan item: its stateCaptures in order, then the one taken from the lane, if any.
    std::vector<std::vector<LaneCapture>> captures;
    std::unique_ptr<ModelBatchTicket> ticket;
    // The end of the previous command or its pause while the engine stayed busy.
    double startedMilliseconds = 0.0;
  };
  enum class Prepared : uint8_t {
    Runnable,
    // Every lane was refused, and one yielded its memory or failed.
    Yielded,
    // Every lane was refused, but memory is on its way back; other lanes may run.
    Waiting,
    // Preparing changed what the plan was made from; the scheduler must plan again.
    Replan,
  };
  double nextHealthCheckMilliseconds_ = 0.0;

  [[nodiscard]] Request &request(uint64_t requestId);
  // True on progress. `waiting` receives the starts that could take a lane but still wait.
  [[nodiscard]] bool admitQueued(double nowMilliseconds, std::vector<PrefillAdmission> &waiting);
  [[nodiscard]] uint32_t cachedTokens(Request &active, bool refresh);
  // As of its latest probe; none before the first.
  [[nodiscard]] static uint32_t probedTokens(const Request &active) noexcept {
    return active.admissionProbe ? active.admissionProbe->cachedTokens() : 0;
  }
  bool readAheadOfStarts();
  [[nodiscard]] std::function<double(uint64_t, uint32_t)> readTime();
  [[nodiscard]] bool admit(Request &request, double nowMilliseconds);
  // Whether it holds, or its start would take, some of the SSD cache's quota of active KV.
  [[nodiscard]] bool competesForQuota(const Request &request) const;
  [[nodiscard]] static uint64_t projectedTokens(const Request &request, uint32_t outputLimit) noexcept;
  [[nodiscard]] static uint64_t projectedTokens(const Request &request) noexcept {
    return projectedTokens(request, request.outputLimit);
  }
  // Spill only where Resident KV would not fit and Spill takes less. Ask at each attempt, as the room moves.
  [[nodiscard]] KvMode placement(const Request &request) const;
  // In bytes: what a start's Resident KV needs beside the lanes' projected growth, and what it may take.
  struct ResidentRoom final {
    uint64_t needed = 0;
    uint64_t available = 0;
    uint64_t heldTokens = 0; // the tokens of KV that fit
    [[nodiscard]] bool holds() const noexcept { return available >= needed; }
  };
  [[nodiscard]] ResidentRoom residentRoom(const Request &request, const ClaimSpec &spec, uint64_t tokens) const;
  // The lanes' projected growth that has not happened yet.
  struct LaneDemand final {
    uint32_t fullPages = 0;  // the Resident lanes' pages and the Spill lanes' next prefill commands'
    uint64_t bytes = 0;      // the Spill lanes' floors and the readers' hot block floors
  };
  [[nodiscard]] LaneDemand laneDemand(bool withScratch = false) const;
  [[nodiscard]] StartExchange startExchange(const Request &start);
  void refreshWantedChains();
  [[nodiscard]] bool pooledStartFitsElseWritesAhead(const Request *start, const ClaimSpec &spec, ClaimId claim);
  [[nodiscard]] uint64_t laneDemandBytes() const;
  [[nodiscard]] std::optional<RequestPriority> highestLanePriority() const;
  [[nodiscard]] static uint64_t chainEnd(const CacheLookup &lookup) noexcept;
  [[nodiscard]] uint64_t chainEnd(const Request &request) const;
  // Full pages still to be written to the SSD cache: `copied` blocks of the request's chain already have a copy.
  [[nodiscard]] uint32_t spillPages(const Request &request, uint32_t copied) const;
  // Whether a Spill start or resume gets the SSD cache's quota.
  enum class SpillAdmission : uint8_t {
    // Commit the quota once the lane is taken.
    Commit,
    // It starts Resident instead, its output bounded where memory is short.
    Resident,
    // It ended, refused or a resume at its length.
    Settled,
    // It waits for quota or memory that other requests hold.
    Waiting,
  };
  [[nodiscard]] SpillAdmission admitSpill(Request &request, bool resuming, uint64_t chainEnd, const ClaimSpec &spec,
                                          double nowMilliseconds);
  // Whether memory can take a start that the SSD cache cannot.
  struct InMemory final {
    std::optional<SpillAdmission> admission;
    std::optional<uint64_t> tokens;   // the bound on prompt and output, where memory sets one
    std::optional<ResidentRoom> room; // set when not even the least start fits
  };
  [[nodiscard]] InMemory inMemory(const Request &request, const ClaimSpec &spec) const;
  // Whether the lane may gain Index pages between a command's passes, as only --kv-spill always allows.
  [[nodiscard]] bool gainsIndexPages(std::optional<KvMode> mode, uint64_t processed) const;
  // Every resident prefill lane's and each candidate's, in the memory as it is now.
  [[nodiscard]] std::vector<LaneShape> laneShapes(std::span<const PrefillAdmission> candidates = {}) const;
  // Whether a resident Spill lane is still in prefill and will take more Full pages.
  [[nodiscard]] bool spillingPrompt() const;
  // Which emptied Full extents leave memory: all but a runway while a prompt grows into it or the host might refuse it.
  [[nodiscard]] SpilledExtents landedExtents() const;
  // Refills the Index runway. With no Spill lane only the control pass does, as a refusal would recur every command.
  void spillLanded(bool controlPass);
  // Ends a request at its length outside a command.
  void endAtLength(Request &request);
  // The last whole page that a later replay can resume from.
  [[nodiscard]] static uint32_t
  replayStateBoundary(const Request &request) noexcept;
  // Leaves out the generation prompt, which a later request may not share.
  [[nodiscard]] static uint32_t
  promptReplayBoundary(const Request &request) noexcept;
  [[nodiscard]] static uint32_t headBoundary(const Request &request) noexcept;
  // The state at the prompt's replay boundary, from which the next turn resumes.
  [[nodiscard]] static bool isReplayPoint(const Request &request, Request::StateBoundary boundary) noexcept;
  // Keeps the checkpoint before this boundary cached: a later request may share the prompt only up to there.
  [[nodiscard]] static bool keepsCheckpoint(const Request &request,
                                            Request::StateBoundary boundary) noexcept;
  [[nodiscard]] static uint32_t sharedPrefillBoundary(const Request &left,
                                                      const Request &right);
  // Whether a resident lane has yet to publish a state that this request would start from.
  [[nodiscard]] bool pendingSharedPrefill(Request &request,
                                          uint32_t resumeBoundary) const;
  // The producer's last unpublished boundary within the prefix that both share.
  [[nodiscard]] static uint32_t awaitedSharedBoundary(Request &waiter, uint32_t resumeBoundary,
                                                      const Request &producer);
  // The first boundary up to `end` that a waiting request needs, else `end`.
  [[nodiscard]] uint32_t awaitedBoundary(const Request &producer, uint32_t end);
  void completeAdmission(Request &request, CacheLookup &lookup, DraftContextPlan draft);
  [[nodiscard]] bool pollRestores();
  // A RAM copy of the state the restore read, which only saves its next read.
  [[nodiscard]] std::shared_ptr<const CompositeState> promotedCopy(Request &request, StateRestore &restore);
  [[nodiscard]] DraftContextPlan
  configureDraftStatePlan(Request &request, const CacheLookup &lookup);
  // Plans a checkpoint kTrimmedTailTokens before the prompt's replay boundary, for a next turn that rewrites the
  // prompt's tail, a prefill chunk or more past the state before it. It retires no checkpoint. A turn that rewrote the
  // one before may plan a rolling checkpoint too.
  void addTailCheckpoint(Request &request, const CacheLookup &lookup);
  // Planned both ways it is reusable. Without `completeAfter` a new one needs a whole draft window before it.
  bool addStateBoundary(Request &request, uint32_t after, uint32_t tokens,
                        bool disposable, bool completeAfter);
  // Adds a junction for each queued peer of the same or lower priority that shares the prompt.
  [[nodiscard]] bool addSharedPrefillBoundaries(Request &request, uint32_t after,
                                                bool completeAfter);
  [[nodiscard]] DraftContextPlan
  pendingDraftStatePlan(const Request &request, uint32_t stateBoundary) const;
  void discardPendingStateBoundaries(Request &request) noexcept;
  // Another unfinished lane also recovers from this lane's checkpoint.
  [[nodiscard]] bool checkpointShared(const Request &request) const;
  // The lane's recovery point is cached and unpinned, so a reclaim could take it.
  [[nodiscard]] bool checkpointReclaimable(const Request &request) const;
  // A reader pins the lane's recovery point, so no later checkpoint is published meanwhile.
  [[nodiscard]] bool checkpointPinned(const Request &request) const;
  [[nodiscard]] bool retireCheckpoint(Request &request);
  // Whether the SSD takes K/V and states now: the ledger may then make room for a tail checkpoint. What it frees would
  // else be lost, which costs other conversations more than the tail saves.
  [[nodiscard]] bool ledgerServesTails() const noexcept {
    return cache_.takesCacheWrites() && model_.canSnapshotToDisk();
  }
  // While the leases live, no reclaim takes a resident lane's recovery point.
  [[nodiscard]] std::vector<CompositeStateLease> pinRecoveryPoints();
  // Also counts the tokens of blocks found cached, which the next command reads.
  void publishCommittedBlocks(Request &request, uint32_t committedTokens);
  // Publishes the states the command captured, and at its end one without buffers, taken from the lane.
  void publishReachedStateBoundaries(
      Request &request, uint32_t promptProcessed, std::span<const LaneCapture> captures,
      std::span<const std::shared_ptr<const CompositeState>> states, double nowMilliseconds);
  // A null `state` is taken from the lane or written from it to disk. False when the state was refused.
  bool publishStateBoundary(Request &request, Request::StateBoundary objective,
                            std::shared_ptr<const CompositeState> state, bool recycled,
                            bool fromLane, double nowMilliseconds);
  // Only a new checkpoint belongs to the reply; a reused one keeps its owner's priority.
  bool publishReply(Request &request, uint32_t tokens, std::shared_ptr<const CompositeState> state,
                    bool recycled, double nowMilliseconds);
  // Refused lanes go to `excluded`. `supersedes` lets its claims take the command between its passes.
  [[nodiscard]] Prepared prepare(const BatchPlan &plan, std::vector<ModelBatchItem> &items,
                                 std::vector<std::vector<LaneCapture>> &captures, std::vector<uint64_t> &excluded,
                                 bool supersedes, double nowMilliseconds);
  // Boundary by boundary; returns the rows the command keeps, which end where buffers or KV are refused.
  [[nodiscard]] uint32_t reserveCaptures(Request &request, const BatchItem &item,
                                         std::vector<StateCapture> &states,
                                         std::vector<LaneCapture> &captures, bool supersedes);
  // For the state that a decoding lane captures if its next cycle reaches a page boundary.
  void reserveReplyCapture(Request &request, std::vector<StateCapture> &states,
                           std::vector<LaneCapture> &captures, bool supersedes);
  // The prompt's replay point counts as work in service; any other state is Optional.
  [[nodiscard]] ClaimSpec stateClaim(const Request &request, Request::StateBoundary boundary, bool supersedes) const;
  // In this order: idle state buffers, the command between passes, Spill pages, conversions, a lane's first buffers.
  class EngineVictims final : public VictimSource {
  public:
    explicit EngineVictims(Engine &engine) noexcept : engine_(engine) {}
    [[nodiscard]] std::string_view name() const noexcept override { return "engine"; }
    [[nodiscard]] std::optional<Victim> peek(const VictimQuery &query, const Victim *after) const override;
    FreeResult take(const VictimQuery &query, const Victim &victim) override;
    // The Index pages that a release of the claim's Full pages moves into, which the cache's reclaims must keep.
    [[nodiscard]] std::array<uint32_t, kv::kPageForms> movesInto(const VictimQuery &query) const override;

  private:
    // Leaves out lanes that are restoring, ended or between passes, and the chain that a Resident start restores.
    [[nodiscard]] ReleaseRule releaseRule(const VictimQuery &query) const;
    // Keyed by request. Each counts what it frees after the ones before it, so that a shared page counts once.
    [[nodiscard]] std::vector<Victim> releases(const VictimQuery &query) const;
    [[nodiscard]] std::vector<Victim> conversions(const VictimQuery &query) const;
    Engine &engine_;
    // The units counted so far in this pass over the order.
    mutable std::vector<Victim> reached_;
  };
  [[nodiscard]] MemoryGovernor &governor() const;
  // Pages to leave free for waiting claims ranked ahead of this request's.
  [[nodiscard]] std::array<uint32_t, kv::kPageForms> heldPages(const Request &request) const;
  // Before every plan: a take inside the ledger may not settle a lane that ended.
  void settleEndedBetweenPasses();
  // After their command was given up.
  void settleEnded(std::span<const uint64_t> lanes);
  // The parts of the time to first token: holds() charges the time since the last tick to what held each request.
  void holds(double nowMilliseconds) noexcept;
  [[nodiscard]] TtftPart holderOf(const Request &request) const;
  void firstTokens(Request &request);
  void decodeGap(Request &request, const model::CommandSample &sample, double nowMilliseconds);
  struct Denial {
    metal::AllocationFailure allocationFailure = metal::AllocationFailure::None;
    // On its way back: the lane waits, and nobody yields.
    bool pending = false;
    bool diskQuota = false;
    // Its projection beside the other lanes' was refused, not an allocation.
    bool projection = false;
    // The ledger counted room that the attempt did not find.
    bool metRefused = false;
  };
  template <class Admission> struct Allocation final {
    Admission admission;
    Denial denial;
    // The ledger took memory for it before an attempt.
    bool freed = false;
  };
  // Settled: the caller goes on without the memory. SettledOnce: the same after one attempt that frees only spares.
  enum class Refusal : uint8_t { Waits, Settled, SettledOnce };
  // False where the SSD cache cannot take it, or for a lane of the command between its passes.
  [[nodiscard]] bool convertToSpill(Request &request);
  // A lane fails only when it is alone, nothing is on its way back and its need cannot be met.
  enum class Verdict : uint8_t { Wait, Yield, Fail };
  [[nodiscard]] Verdict judge(const Denial &denial, const Request &request) const;
  [[nodiscard]] bool anotherResident(uint64_t requestId) const;
  [[nodiscard]] bool uncontended(uint64_t requestId) const;
  [[nodiscard]] uint64_t completedTokens(const Request &request) const;
  // Includes a first token that no cycle has committed yet.
  [[nodiscard]] static uint32_t generatedTokens(const Request &request) noexcept;
  // By priority, arrival up to the latest that waited for memory, decode before prefill, completed tokens, arrival.
  [[nodiscard]] ClaimRank rankOf(const Request &active) const;
  // From now on, it and all earlier requests rank by arrival ahead of later ones.
  void noteMemoryWait(Request &active);
  [[nodiscard]] ClaimSpec claimFor(const Request &active, ClaimClass cls) const;
  // Without the final tie-break by arrival.
  [[nodiscard]] bool yieldsBefore(const Request &a, const Request &b) const;
  // The lowest-ranked resident lane, which yields first when no lane can grow.
  [[nodiscard]] const Request *laneToYield() const;
  [[nodiscard]] Request *laneToYield() {
    return const_cast<Request *>(std::as_const(*this).laneToYield());
  }
  // Runs `attempt` in the claim's scope, and again after the ledger freed what it lacked.
  template <class Attempt>
  [[nodiscard]] auto allocate(Attempt &&attempt, const ClaimSpec &spec, Refusal refusal)
      -> Allocation<std::invoke_result_t<Attempt &>>;
  [[nodiscard]] Reservation reserveState(const Request &request, Request::StateBoundary boundary, bool supersedes,
                                         Refusal refusal);
  struct Denied final {
    uint64_t requestId = 0;
    uint64_t workEnd;
    Denial denial;
    // Either the KV refused, or the name of the model memory refused for reads of spilled KV.
    std::optional<TokenAdmission> kv;
    std::string_view memory;
  };
  struct PlanContext final {
    bool prefill = false;
    bool supersedes = false; // may take the command between its passes
    double now = 0.0;
  };
  [[nodiscard]] std::optional<Denied> growLane(Request &active, uint64_t workEnd, const PlanContext &plan);
  // Memory for reading KV that only the SSD cache holds.
  [[nodiscard]] std::optional<Denied> reserveReads(Request &active, const BatchItem &scheduled,
                                                   const PlanContext &plan);
  // Decides what a command none of whose lanes got memory does.
  [[nodiscard]] Prepared refuse(std::span<const Denied> denied, const PlanContext &plan);
  // How far a running lane's growth may reclaim. The lane that yields first takes nothing in use.
  [[nodiscard]] ReclaimClass growthClass(const Request &active) const;
  // A prefill command's KV first reaches only its first state boundary; the rest follows once that state has buffers.
  [[nodiscard]] static uint64_t workEndOf(const Request &active, const BatchItem &scheduled,
                                          bool prefill) noexcept;
  // Beside a lane of the same command that ended, gives that command up instead of suspending.
  [[nodiscard]] Prepared yieldLane(Request &lane, uint64_t workEnd,
                                   metal::AllocationFailure failure, double nowMilliseconds);
  // Takes the lane and its memory back; on resume the request replays its history from the cache.
  void suspendLane(Request &request, uint64_t workEnd, metal::AllocationFailure failure,
                   StateFailure reason, double nowMilliseconds);
  // Resident lanes drain before admission resumes, or admission and suspension would alternate without end.
  void suspendForGrowth(Request &request, uint64_t workEnd,
                        metal::AllocationFailure failure,
                        double nowMilliseconds);
  // In tokens.
  [[nodiscard]] uint64_t kvCapacity(uint64_t requestId) const;
  // Suspends a lane of a strictly lower priority, but not while the refused memory is on its way back.
  [[nodiscard]] bool preemptBelow(RequestPriority priority, double nowMilliseconds);
  [[nodiscard]] bool resourceRetryReady(const Request &request,
                                        double nowMilliseconds) const noexcept;
  // For memory on its way back the limit measures time without progress.
  void deferResourceRetry(Request &request, double nowMilliseconds,
                          const Denial &denial,
                          StateFailure reason = StateFailure::MemoryPressure) noexcept;
  // A start refused memory that is not on its way back may take it from a lane of a lower priority.
  void waitForResources(Request &request, double nowMilliseconds, const Denial &denial);
  void noteRefusal(Request &request, double nowMilliseconds, const Denial &denial) noexcept;
  // Waiting for scheduling or for a prefix does not use up the memory wait limit.
  void deferWait(Request &request);
  // Keeps claims waiting only for requests that the engine retries next, and none past the wait limit or its deadline.
  void syncClaims(double nowMilliseconds);
  // The claim of a lane that was ready to retry but is not in the plan stops waiting until a plan takes it.
  void passOver(const BatchPlan &plan, std::span<const uint64_t> excluded);
  // Bytes worth copying to disk ahead of need.
  [[nodiscard]] uint64_t copyDemandBytes() const;
  [[nodiscard]] uint32_t nextCommandPages(const Request &request) const;
  // Bytes of model memory still needed to read spilled KV once these lanes hold Index pages.
  [[nodiscard]] uint64_t readsShortfall(std::span<const uint64_t> lanes) const;
  // Infinite while no limit applies.
  [[nodiscard]] double resourceDeadline(const Request &request) const noexcept;
  void signalResourceProgress() noexcept;
  // Judges the newest token of the reply.
  void followCall(Request &request);
  void apply(const Pending &command, std::span<const ModelStepResult> results,
             double cycleMilliseconds, double nowMilliseconds);
  [[nodiscard]] bool inFlight(uint64_t requestId) const;
  // Ask before a lane yields: beside an ended lane of the same command, giving that command up frees memory instead.
  [[nodiscard]] bool yieldsEndedLanes(const Request &lane);
  static void deferEnd(Request &request, LaneEnd end);
  // Ends a request early: now, or once the command or restore that holds it is over.
  void settle(Request &request, LaneEnd end);
  [[nodiscard]] static LaneEnd deadlineEnd();
  [[nodiscard]] std::string memoryShortfall(const Request &request,
                                            const std::optional<ResidentRoom> &room = {}) const;
  // The longest prompt that this much KV holds for a lone lane with its first output token.
  [[nodiscard]] static uint32_t promptTokensHeld(uint64_t kvTokens) noexcept;
  // Refuses a Resident start whose images and prompt cannot fit even alone, before it reclaims every cached prefix.
  [[nodiscard]] std::optional<LaneEnd> imagesRefusal(const Request &request, uint32_t restoredTokens) const;
  // Reserves room for the pixels received and those still due; false when that ended the request.
  [[nodiscard]] bool reservePixels(Request &request, uint64_t bytes);
  // Whether missing pixels held up or ended this start or resume.
  [[nodiscard]] bool awaitsPixels(Request &request, uint32_t restoredTokens);
  [[nodiscard]] LaneEnd capacityExhausted(const Request &request,
                                          std::string_view what,
                                          metal::AllocationFailure failure,
                                          std::string_view detail = {}) const;
  // True when the lane published a private capture as it returned its buffers.
  [[nodiscard]] bool saveStagedReply(Request &request);
  void finish(Request &request, EngineFinishReason reason,
              std::span<const float> optionLogits);
  void finishFailure(Request &request, LaneEnd end);
  // The caller signals progress, but not for memory its own pass took, or a retry would extend its own limit.
  void vacateLane(Request &request, bool keepContinuation);
  void release(Request &request);
  // The idle period begins once no request is left.
  void sweepTerminal(double nowMilliseconds);
  // Takes back the next part of the weights, or ends a restore that no request waits for.
  [[nodiscard]] bool advanceWeights(double nowMilliseconds);

  EngineConfig config_;
  std::optional<WeightResidency> weights_;
  Cache &cache_;
  WriteBehind writeBehind_;
  model::Model &model_;
  EngineEventSink &events_;
  Scheduler scheduler_;
  std::unordered_map<uint64_t, Request> requests_;
  // After a suspension: a lane is still resident and memory is still short.
  [[nodiscard]] bool drainingForRecovery() const;
  [[nodiscard]] std::optional<RequestPriority> suspendedTier() const;
  // During recovery only requests of a higher priority than every suspended one and, once the drain is over, those.
  [[nodiscard]] bool admissionTries(const Request &request,
                                    std::optional<RequestPriority> tier,
                                    bool draining) const;
  [[nodiscard]] bool holdsBack(std::optional<uint64_t> refused) const;
  // The scheduler plans no work below the highest priority that prefills or decodes.
  [[nodiscard]] bool belowRunnable(const Request &request) const;
  std::function<void()> completionNotifier_;
  std::optional<Pending> pending_;
  // How much longer image units took than the prompts between them. Above zero, one command of prompts that await no
  // image may run, which spends such a lead whole. Prompts owe nothing while no image is encoded in part.
  double imagesAheadMilliseconds_ = 0.0;
  std::optional<Cache::IdleReply> idleReply_;
  // Since the last request ended, or Ready or the weights' last restore if later.
  double idleSinceMilliseconds_ = 0.0;
  PassCommand passCommand_{scheduler_, [this](uint64_t id) { return requests_.at(id).pendingEnd.has_value(); }};
  // The end of the latest command or its pause; unset once a tick finds nothing to do.
  std::optional<double> busySinceMilliseconds_;
  // In percent. Below 100 the commands owe pauses; one that ends late after a command leaves credit.
  uint32_t gpuShare_ = 100;
  double gpuShareOwedMilliseconds_ = 0.0;
  struct Pause final {
    double since = 0.0, until = 0.0;
    bool credits = true;
    std::vector<uint64_t> lanes;
  };
  std::optional<Pause> pause_;
  // The next prefill unit's wait for a decoder whose memory is about to land; every tick decides it anew.
  struct UnitWait final {
    double since = 0.0, until = 0.0;
  };
  std::optional<UnitWait> unitWait_;
  // Including lanes given back when their pages were refused.
  uint64_t admissions_ = 0;
  // The submission order of the latest live request that has waited for memory.
  std::optional<uint64_t> queuedThrough_;
  uint64_t resourceEpoch_ = 1;
  double drainEndMilliseconds_ = 0.0;
  // Since the last suspension or release an allocation failed, or the suspension met a limit only freed memory lifts.
  bool allocationFailed_ = false;
  bool refreshBeforeExchange_ = true;  // once per admission pass, only if a start needs an exchange
  EngineSnapshot counters_;
  model::LatencyHistogram tickHosts_;
  EngineVictims victims_{*this};
};

} // namespace splash::engine
