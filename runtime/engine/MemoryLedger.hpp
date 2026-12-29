#pragma once

#include "engine/ReclaimClass.hpp"
#include "engine/Types.hpp"
#include "model/ElasticPool.hpp"
#include "ops/PagedKv.hpp"

#include <array>
#include <compare>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace splash::engine {

enum class MemoryPressure : uint8_t {
  Normal,
  Warning,
  Critical,
};

struct MemoryGovernorSnapshot;
class RestoredChains;

// What elective allocation leaves free above the host's spare reserve.
inline constexpr uint64_t kHostMarginBytes = 1ULL << 30;
// How long the host's counters take to show what a pass returned.
inline constexpr double kHostSettleMilliseconds = 1000.0;
// How long a pool waits to regrow after it grew, or a claim went unmet or cost work later: the next would take it back.
inline constexpr double kRegrowQuietSeconds = 30.0;
// How long after the host was short no lent unit regrows: where memory comes and goes, the host would take it back.
inline constexpr double kLendQuietSeconds = 300.0;
// How long a temporary tier copies ahead once a claim reached a unit that frees only after its copy lands.
inline constexpr double kCopyDemandSeconds = 60.0;

struct AccountId final {
  uint8_t value = 0;
  friend bool operator==(AccountId, AccountId) = default;
};

// Why an allocation is made, which decides the host's rule and what free() may take. free() refuses Floor.
enum class ClaimClass : uint8_t { Floor, InService, Start, Optional, Growth, Host };
// Whether the claimant can wait for memory a transfer returns.
enum class NeedTiming : uint8_t { CanWait, Immediate };

// Who memory goes to first, the larger first. Within one priority a decoding lane's KV growth still comes first.
struct ClaimRank final {
  uint8_t priority = 0;          // 2 - RequestPriority: Foreground 2, Background 0
  uint64_t queued = 0;           // then a request queued for memory, by its earliness; 0 for none
  bool decoding = false;         // then a decoding lane outranks a prefill
  uint64_t completedTokens = 0;  // then more completed work
  uint64_t earliness = 0;        // then earlier submission: UINT64_MAX - its submission order
  auto operator<=>(const ClaimRank &) const = default;
};

struct ClaimSpec final {
  ClaimClass cls = ClaimClass::InService;
  // Other work is there that may restore from idle state, so none of that goes for the lane's checkpoint.
  bool contended = false;
  uint64_t requestId = 0;                       // 0: the engine's own, a pool's growth, the host
  ClaimRank rank;
  // For a Host claim, macOS's pressure decides reach and timing instead of these.
  ReclaimClass reach = ReclaimClass::Ordinary;  // InUse: may take what unfinished requests use
  NeedTiming timing = NeedTiming::CanWait;
  // May take the command between its passes, as the claimant's work supersedes it.
  bool supersedes = false;
  // Its own lane's KV growth: the one claim that may convert its lane to Spill.
  bool kvGrowth = false;
  // Decides what it may take from lanes: no pool unit while one of a higher priority is in service.
  RequestPriority priority = RequestPriority::Foreground;
  // Optional, for memory the lane takes anyway: judged as its growth, it may release the lane's landed pages.
  bool laneNeeds = false;
  // An InService claim whose refusal ends its lane, with no other lane in service: no lane yields for it.
  bool lone = false;
  // A Host claim that takes certain reuse even short of critical pressure.
  bool takesReuse = false;
};

// Ids start at 1 and are never reused.
struct ClaimId final {
  uint64_t value = 0;
  explicit operator bool() const noexcept { return value != 0; }
  friend bool operator==(ClaimId, ClaimId) = default;
};

// What a refused claim lacks: bytes, or pages and state buffers that can be met in place.
struct Need final {
  uint64_t bytes = 0;
  bool hostRefused = false;
  // Pages of `form` its attempt takes free, those that waiting claims ahead of it hold (heldPages) included.
  uint32_t pages = 0;
  uint32_t heldPages = 0;
  kv::PageForm form = kv::PageForm::Full;
  // Buffers that cached states return to the model's pool, or one that no cached state holds.
  uint32_t stateBuffers = 0;
  bool unheldStateBuffer = false;
  // The free pages of each other form that its attempt takes, which units taken for it must keep.
  std::array<uint32_t, kv::kPageForms> keptPages{};
  // It counts a lane's start, which takes buffers from the model's pool before any unit returns one.
  bool afterStart = false;
  // A need of KV pages, whatever measure lacks them.
  bool kv = false;
  [[nodiscard]] bool lacksStateBuffers() const noexcept { return stateBuffers || unheldStateBuffer; }
  friend bool operator==(const Need &, const Need &) = default;
};

// A start's projection, which the cache must cover whole, and its own share, to be freed before its first prefill.
struct StartExchange final {
  Need projected;
  uint64_t prepayBytes = 0;  // already included in projected.bytes
  uint64_t growthBytes = 0;  // the KV in prepayBytes
  uint64_t peerBytes = 0;    // the other lanes' KV in projected.bytes
  bool restores = false;
  enum class Reuse : uint8_t { None, RestoredPrompt, FullProjection };
  Reuse pooled = Reuse::None;
};

// Only the KV is part of the next start's projection. Replay still needs its own room.
struct ExchangeReserve final {
  uint64_t kvBytes = 0;
  uint64_t replayBytes = 0;
};

// AllowHostExemption is for work in service that the host refused, ImmediateExchange for a start that it refused.
enum class FreeMode : uint8_t { Normal, AllowHostExemption, ImmediateExchange };
enum class FreeOutcome : uint8_t { Met, Pending, Short };
struct FreeResult final {
  FreeOutcome outcome = FreeOutcome::Short;
  uint64_t nowBytes = 0;     // left memory now (extents, chunks, buffers)
  uint64_t laterBytes = 0;   // leave memory when transfers it started land
  // The free KV pages of the need's form it gave, now or as its transfers land, and the pooled state buffers it freed.
  uint32_t pages = 0;
  uint32_t stateBuffers = 0;
  // Landing memory it cancelled that the claim was already credited; in neither nowBytes nor laterBytes. For tests.
  uint64_t nettedBytes = 0;
  // The part of nettedBytes that the claim's own takes had credited.
  uint64_t nettedCredited = 0;
  // For a start whose exchange paid: what MemoryGovernor::setAside() keeps once it has its lane.
  std::optional<ExchangeReserve> setAside{};

  [[nodiscard]] bool gave() const noexcept {
    return outcome == FreeOutcome::Met || nowBytes || laterBytes || pages || stateBuffers;
  }
};

// What a unit gives up: unneeded memory, a lane's KV in RAM, its copied pages, a command, pooled buffers.
enum class VictimKind : uint8_t { Memory, Conversion, Release, PassCommand, LaneStart };

// One unit a source would give up, in the source's own order.
struct Victim final {
  uint64_t key = 0;             // the source's handle (block, state block, request id, pool unit)
  uint64_t bytes = 0;           // device bytes it frees (an extent it empties, a chunk, buffers)
  uint32_t pages = 0;           // free KV pages of `form` it leaves in kept extents (in-place needs)
  kv::PageForm form = kv::PageForm::Full;
  uint32_t stateBuffers = 0;    // pooled state buffers it frees (in-place needs)
  // It frees through a write, either one its take starts or one in flight.
  bool write = false;
  // It frees only once that write lands: a claim that does not wait for writes passes over it.
  bool later = false;
  // False for a unit that costs nothing, which is taken before any count and frees at least `bytes`.
  bool sized = true;
  ReclaimClass cls = ReclaimClass::Ordinary;
  VictimKind kind = VictimKind::Memory;
};

// What a claim may take, derived once from its class and need. By default only what costs nothing and what lands.
struct TakeRights final {
  // Units of certain reuse: none, the newest resume point, or also the chains queued requests restore.
  enum class CertainReuse : uint8_t { None, ResumePoint, All };
  // The empty extent the next request takes. No claim takes the Index runway, which spills move into.
  enum class Reserves : uint8_t { None, NextExtent };
  // The pooled buffers the next lane starts from: kept, taken last of all, or taken first with the idle buffers.
  enum class LaneStart : uint8_t { Kept, Last, First };
  // The Spill lanes whose pages it releases: none, its own, also those of its priority or a lower one, or every lane.
  enum class Lanes : uint8_t { None, Own, AtOrBelow, All };
  bool units = false;             // the sources' and pools' units at all: those that free now, and more below
  bool waitsForWrites = false;    // takes cache that frees only once its write lands
  bool unwritten = false;         // drops a state only a write in place would keep, whose RAM stays until it lands
  bool waitsForLandings = false;  // waits for memory transfers return: the engine's limit refused it
  bool inUse = false;             // units other requests use
  CertainReuse certainReuse = CertainReuse::None;
  Reserves reserves = Reserves::None;
  bool rebuiltPools = false;      // pool units that cost only their rebuild
  bool storeAboveFloor = false;   // the other pools' units above their floors
  bool passCommand = false;       // the command between passes its work supersedes
  uint64_t convertLane = 0;       // the request whose own lane may convert to Spill; 0: none
  Lanes lanes = Lanes::None;
  LaneStart laneStart = LaneStart::Kept;

  friend bool operator==(const TakeRights &, const TakeRights &) = default;
};

// What each claim may take: an Immediate or host-refused one only what frees now. std::logic_error for a Floor claim.
[[nodiscard]] TakeRights takeRights(const ClaimSpec &spec, const Need &need, MemoryPressure pressure,
                                    std::optional<RequestPriority> highestLane);

struct VictimQuery final {
  TakeRights rights;
  Need need;
  // Chains every walk keeps: those a start restores in place.
  const RestoredChains *kept = nullptr;
  // The free pages of each form that the sources' units move pages into, which every other unit keeps.
  std::array<uint32_t, kv::kPageForms> movedInto{};
  // The claimant's request, 0 for none, and its priority decide which lanes it releases.
  uint64_t requestId = 0;
  RequestPriority priority = RequestPriority::Foreground;
  bool contended = false;
  // What the claim still lacks as take() reaches a unit; a unit that can be freed in part frees that much.
  uint64_t lackingBytes = 0;
  uint32_t lackingPages = 0;
  // Landing memory that earlier takes credited the claim and no release has cancelled since.
  uint64_t landingCredited = 0;

  // Whether the claim may release pages of request `lane`.
  [[nodiscard]] bool reaches(uint64_t lane, RequestPriority lanePriority) const noexcept;
};

// Engine thread, between commands. No two units may count the same memory; it leaves out what the rights do not take.
class VictimSource {
public:
  virtual ~VictimSource() = default;
  [[nodiscard]] virtual std::string_view name() const noexcept = 0;
  // The unit after `after`, changing nothing. The counts bound what takes free, but for SSD evictions and nettedBytes.
  [[nodiscard]] virtual std::optional<Victim> peek(const VictimQuery &query, const Victim *after) const = 0;
  // The next unit for a take, or one step of it, which need not be priced whole: only peek's amounts bound a claim.
  [[nodiscard]] virtual std::optional<Victim> nextForTake(const VictimQuery &query) const {
    return peek(query, nullptr);
  }
  // As much as the claim lacks. Pending while a transfer holds the unit, Short when nothing of it is left.
  virtual FreeResult take(const VictimQuery &query, const Victim &victim) = 0;
  // The free pages of each form that the source's units for `query` move pages into.
  [[nodiscard]] virtual std::array<uint32_t, kv::kPageForms> movesInto(const VictimQuery &) const { return {}; }
  // Starts the writes of units the claim could take only once written, the oldest first. Takes nothing.
  virtual void writeAhead(const VictimQuery &) {}
};

// What transfers free when they land: in flight now (landing), or copies not yet started whose pages spill (owed).
struct Returning final {
  // By kv::PageForm. Spill landings count only as far as free Index pages take them.
  std::array<uint32_t, kv::kPageForms> landingPages{};
  // Full pages that spill once copied; the Full extents they empty fund their Index pages.
  std::array<uint32_t, kv::kPageForms> owedPages{};
  // The extents the landing pages complete, and the state write's buffers.
  uint64_t landingBytes = 0;
  uint64_t owedBytes = 0;  // the extents the owed pages complete
  uint32_t transfers = 0;
  double oldestMilliseconds = 0.0;
};

struct ClaimState final {
  ClaimSpec spec;
  // The need of the allocation it attempts now, from the latest refusal in its scope.
  Need refusal;
  // What its latest free() left it waiting for, until it is admitted, runs, is found short or its wait ends.
  Need need;
  bool waitingForKvGrowth = false;
  bool waiting = false;
  double waitingSinceSeconds = 0.0;
  // Its request waits to retry what the host refused. That counts in the host's deficit but holds no room.
  bool hostRefusedWaiting = false;
  // Since when its request waits for memory, by any refusal, whether or not it holds room.
  std::optional<double> memoryWaitSinceSeconds;
  // Its allocation passes the host until it ends: nothing left in place would meet it, and waiting would stall work.
  bool hostExempt = false;
  // The decisions logged since its last grant, by what the need lacks and not how much: a retry logs nothing new.
  struct Logged final {
    struct Lack final {
      bool bytes = false, hostRefused = false, pages = false, stateBuffers = false, kv = false;
      kv::PageForm form = kv::PageForm::Full;
      friend bool operator==(const Lack &, const Lack &) = default;
    };
    Lack lack;
    uint8_t decisions = 0;
  };
  std::vector<Logged> logged;
};

struct GrowthHost final {
  // Whether the host admits `bytes`, `funded` of them by cache units the same try takes.
  std::function<bool(uint64_t bytes, uint64_t funded)> admits;
  // A serving pass, which grows one unit after a quiet time; the start's pass grows every unit that fits.
  bool paced = false;
  bool growsLent = true;
  // Grows the pool by one unit, in the claim's scope.
  std::function<metal::AllocationResult(ClaimId claim, model::ElasticPool &pool)> grow;
};

// The one rule for who gets memory. The governor supplies the charged bytes and the host's decisions.
class MemoryLedger final {
public:
  MemoryLedger();
  ~MemoryLedger();
  MemoryLedger(const MemoryLedger &) = delete;
  MemoryLedger &operator=(const MemoryLedger &) = delete;

  // At startup only. Units tie by stage, then by the order their sources, then the pools registered.
  AccountId addAccount(std::string name, std::function<uint64_t()> currentBytes);
  AccountId addPool(model::ElasticPool &pool);   // also a victim source; takes the pool's name
  // A source registered again, as by two engines over one cache, still counts once.
  void addSource(VictimSource &source);
  void removeSource(VictimSource &source) noexcept;
  // What transfers return when they land: all of them, or those of some requests' own pages beside every landing.
  void setReturning(std::function<Returning()> all,
                    std::function<Returning(std::span<const uint64_t> requestIds)> ofRequests);
  // What the pool releases once `states` more buffers return: after a lane's start, or beyond what one starts from.
  void setBufferBytes(std::function<uint64_t(uint32_t states, bool afterStart, bool keepLane)> bytes);
  // The bytes of a KV page of each form, by which bytes that waiting claims hold are held as pages.
  void setPageBytes(const std::array<uint64_t, kv::kPageForms> &bytes) noexcept;
  // The control clock that dates waits, copy demand and regrowth.
  void setNow(double nowSeconds) noexcept;
  // The lanes in service: their projected growth, which the pools' growth leaves free, and their highest priority.
  void setLanes(uint64_t demandBytes, std::optional<RequestPriority> highest) noexcept;
  [[nodiscard]] uint64_t laneDemandBytes() const noexcept { return laneDemandBytes_; }
  void setDecisionLog(std::function<void(std::string_view)> log);

  [[nodiscard]] ClaimId open(const ClaimSpec &spec);
  void update(ClaimId claim, const ClaimSpec &spec);
  void refused(ClaimId claim, const Need &need);
  // Call when an allocation in a claim's scope was refused: a take that this cuts short is no overcount.
  void allocationRefused() noexcept;
  void setWaiting(ClaimId claim, bool waiting);
  void setHostRefusedWaiting(ClaimId claim, bool waiting);
  void setWaitsForMemory(ClaimId claim, bool waits);
  void setHostExempt(ClaimId claim, bool exempt);
  void close(ClaimId claim) noexcept;
  [[nodiscard]] const ClaimState &claim(ClaimId claim) const;
  [[nodiscard]] const std::map<uint64_t, ClaimState> &claims() const noexcept { return claims_; }
  // The needs of the waiting claims ahead of it and, for a Growth claim, the lanes' projected growth.
  [[nodiscard]] uint64_t heldBytes(ClaimId claim) const;
  // The free KV pages held against `claim`; bytes that waiting claims lack beyond `roomBytes` count as pages.
  [[nodiscard]] std::array<uint32_t, kv::kPageForms> heldPages(ClaimId claim, uint64_t roomBytes) const;
  [[nodiscard]] bool claimWaiting() const noexcept;
  // The bytes the host refused the claims that wait or whose requests wait to retry.
  [[nodiscard]] uint64_t hostRefusedWaitingBytes(ClaimId except = {}) const noexcept;
  [[nodiscard]] uint64_t poolReleases() const noexcept;
  // How free()'s takes kept to its counts. A run that a refused allocation cut short is not held against them.
  struct CountChecks final {
    // Runs whose count covered what the claim lacked.
    uint64_t coveredRuns = 0;
    // Of those, runs whose takes freed less: a source counted memory it did not free.
    uint64_t overcountedRuns = 0;
    // Releases of a lane's pages, first in their run, that freed less than their count and what the claim lacked.
    uint64_t shortReleases = 0;
  };
  // The largest unit a pool grows by next, but a lent one.
  [[nodiscard]] uint64_t largestGrowthUnit() const;
  [[nodiscard]] Returning returning() const;
  // Whether a free() recently reached a cached unit that frees memory only once its copy lands: copies ahead then pay.
  [[nodiscard]] bool copyDemand() const noexcept;
  // The bytes the last paced growth lacked beyond its room; 0 once a pool grew, or while a request's claim waits.
  [[nodiscard]] uint64_t growthLackBytes() const noexcept { return growthLackBytes_; }

  // Takes what the claim may until `need` is met; `freeBytes` are free already.
  [[nodiscard]] FreeResult free(ClaimId claim, const Need &need, uint64_t freeBytes, MemoryPressure pressure,
                                FreeMode mode = FreeMode::Normal);
  // What is there for such a claim, taking nothing and counting nothing of the chains in `kept`.
  [[nodiscard]] uint64_t available(const ClaimSpec &spec, const Need &need, uint64_t freeBytes,
                                   MemoryPressure pressure, const RestoredChains *kept = nullptr) const;
  // Starts writes for cache that the claim could take only once written, up to `lackingBytes`. Takes nothing.
  void writeAhead(const ClaimSpec &spec, const Need &need, uint64_t lackingBytes, MemoryPressure pressure);
  // Call when an allocation of the claim is granted: it ends the logged wait for KV pages, or for its other memory.
  void granted(ClaimId claim, bool kv = false);
  // Call when an allocation is refused again after free() met its need: the ledger counted room that was not there.
  void refusedAfterMet(ClaimId claim, const Need &need);
  // One growth pass, which first takes from each pool what it holds above its cap. True when a pool grew.
  bool grow(uint64_t freeBytes, const GrowthHost &host);

  void fill(MemoryGovernorSnapshot &snapshot, uint64_t chargedBytes) const;

private:
  struct Account;
  struct Lacking;
  struct Run;
  class Order;

  // The needs of the waiting claims that hold room ahead of `spec`'s.
  [[nodiscard]] uint64_t heldByClaims(const ClaimSpec &spec, std::optional<uint64_t> self,
                                      std::span<uint32_t> pages = {}) const noexcept;
  [[nodiscard]] uint64_t heldFor(const ClaimSpec &spec, std::optional<uint64_t> self) const noexcept;
  // Whether a waiting claim keeps the pools from growing; a claim of no request never does.
  [[nodiscard]] bool holdsGrowth() const noexcept;
  // For a need of bytes, as setBufferBytes gives it.
  [[nodiscard]] uint64_t pooledBytes(const VictimQuery &query, const Lacking &lack, uint32_t states,
                                     bool keepLane = true) const;
  // What a lane's start takes from the model's pool for a need with afterStart; it allocates the rest.
  [[nodiscard]] uint64_t startPooledBytes(const VictimQuery &query) const;
  // The query with which a claim's count and its takes walk the sources.
  [[nodiscard]] VictimQuery claimQuery(const ClaimSpec &spec, const Need &need, MemoryPressure pressure,
                                       const RestoredChains *kept) const;
  // The most that the units the claim may take give it, up to the lack; takes none.
  [[nodiscard]] Run bound(const VictimQuery &query, const Lacking &lack) const;
  // Takes those units one at a time until what they free, now and later, covers the lack.
  [[nodiscard]] Run take(const VictimQuery &query, const Lacking &lack);
  // Takes the units that cost nothing. Returns the bytes they freed, less the pooled buffers a start would have taken.
  uint64_t takeUnsized(const VictimQuery &query);

  void log(const ClaimSpec &spec, const Need &need, const Run *run, const FreeResult &result,
           bool exempted) const;
  // Logs a line that is no decision of free().
  void note(const ClaimSpec &spec, const Need *need, std::string_view what) const;

  std::vector<Account> accounts_;
  std::vector<VictimSource *> sources_;
  std::map<uint64_t, ClaimState> claims_;
  uint64_t nextClaim_ = 1;
  std::function<Returning()> returning_;
  std::function<Returning(std::span<const uint64_t>)> returningFor_;
  std::function<uint64_t(uint32_t, bool, bool)> bufferBytes_;
  std::array<uint64_t, kv::kPageForms> pageBytes_{};
  uint64_t laneDemandBytes_ = 0;
  std::optional<RequestPriority> lanePriority_;
  std::function<void(std::string_view)> log_;
  double nowSeconds_ = 0.0;
  std::optional<double> uncopiedReachedSeconds_;
  // Since when no request's claim went unmet or took costly memory, and no pool grew or tried to.
  double quietSinceSeconds_ = 0.0;
  uint64_t growthLackBytes_ = 0;
  CountChecks checks_;
  uint64_t refusals_ = 0;
};

} // namespace splash::engine
