#pragma once

#include "engine/MemoryLedger.hpp"
#include "engine/ReclaimClass.hpp"
#include "metal/MetalBackend.hpp"

#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <vector>

struct task_vm_info;
struct vm_statistics64;

namespace splash::engine {

struct EngineConfig;
struct EngineMemoryBreakdown;

struct HostMemoryPages {
  // Includes the speculative pages.
  uint64_t free = 0;
  uint64_t speculative = 0;
  uint64_t fileBacked = 0;
  uint64_t purgeable = 0;
  // `compressor` counts the pages the compressor uses, `compressed` the pages stored in them.
  uint64_t anonymous = 0;
  uint64_t compressor = 0;
  uint64_t compressed = 0;
};

// Without swapping: `available` for requests, `spare` for the cache. Swapping frees `swappable` more.
struct HostMemory final {
  uint64_t available = 0;
  uint64_t spare = 0;
  uint64_t swappable = 0;
};
[[nodiscard]] HostMemory estimateHostMemory(HostMemoryPages pages,
                                            uint64_t pageSize,
                                            bool compression) noexcept;
// Counts compression except under critical or unknown pressure. None if macOS does not answer.
[[nodiscard]] std::optional<HostMemory> queryHostMemory() noexcept;

// For /status only; no rule may act on it. compressedBytes is the compressed part of physFootprintBytes.
struct HostTelemetry final {
  uint64_t physFootprintBytes = 0;
  uint64_t compressedBytes = 0;
  uint64_t fileBackedBytes = 0;
  uint64_t inactiveBytes = 0;
  uint64_t fileCacheMinimumBytes = 0;
};
[[nodiscard]] HostTelemetry hostTelemetryOf(const task_vm_info &task, const vm_statistics64 &pages,
                                            uint64_t fileCacheMinimumPages, uint64_t pageSize) noexcept;
// None when macOS does not report every part of it.
[[nodiscard]] std::optional<HostTelemetry> queryHostTelemetry() noexcept;

[[nodiscard]] inline const char *
memoryPressureName(MemoryPressure pressure) noexcept {
  switch (pressure) {
  case MemoryPressure::Normal:
    return "normal";
  case MemoryPressure::Warning:
    return "warning";
  case MemoryPressure::Critical:
    return "critical";
  }
  return "critical";
}

[[nodiscard]] std::optional<MemoryPressure> querySystemMemoryPressure() noexcept;

// Why the host cannot take a start, or the next allocation of `bytes`; none if it can.
[[nodiscard]] std::optional<std::string> hostShortfall(const std::optional<HostMemory> &host, uint64_t reserveBytes,
                                                       MemoryPressure pressure, uint64_t bytes = 0);

// One consumer the ledger moves between its floor and its cap. The name is for status only; nothing may branch on it.
struct MemoryAccountSnapshot final {
  std::string name;
  uint64_t floorBytes = 0;
  uint64_t currentBytes = 0;
  uint64_t capBytes = 0;
  uint64_t unitBytes = 0;
  // Units taken and given back since the engine started.
  uint64_t grows = 0;
  uint64_t shrinks = 0;
};

// What transfers will free when they land, and the part of it that waiting claims need.
struct OwedBytesSnapshot final {
  uint32_t transfers = 0;
  uint64_t bytes = 0;
  uint64_t toClaimsBytes = 0;
  double oldestMilliseconds = 0.0;
};

// Requests that wait for memory, and the bytes they lack; waiting for disk quota does not count.
struct MemoryClaimsSnapshot final {
  uint32_t waiting = 0;
  uint64_t bytes = 0;
  double oldestMilliseconds = 0.0;
};

struct MemoryGovernorSnapshot {
  uint64_t limitBytes = 0;
  // The larger of the backend's buffers plus the untracked reserve, and the device's own count.
  uint64_t chargedBytes = 0;
  uint64_t headroomBytes = 0;
  // At least Warning while the host is short of its margin or unmeasured, whatever macOS reports.
  MemoryPressure pressure = MemoryPressure::Normal;
  // Counts retries of the same request too.
  uint64_t deniedReservations = 0;
  bool hostMeasurementValid = false;
  uint64_t hostAvailableBytes = 0;
  uint64_t hostReserveBytes = 0;
  uint64_t hostSpareBytes = 0;
  uint64_t hostSpareReserveBytes = 0;
  // The spare memory above the spare reserve, beside what is reserved.
  uint64_t hostHeadroomBytes = 0;
  MemoryPressure systemPressure = MemoryPressure::Normal;
  // A summary; a claim that is refused is told its own cause.
  bool hostGrowthAllowed = true;
  std::optional<HostTelemetry> hostTelemetry{};
  std::vector<MemoryAccountSnapshot> accounts{};
  OwedBytesSnapshot owed{};
  MemoryClaimsSnapshot claims{};
  MemoryLedger::CountChecks countChecks{};
};

// The only admission of memory; it never allocates, evicts or schedules. Native loop thread only.
class MemoryGovernor final {
public:
  using HostMemoryProvider = std::function<std::optional<HostMemory>()>;

  // Memory outside the backend's buffers is charged beyond untrackedReserveBytes; hostHeldBytes is held outside Metal.
  MemoryGovernor(metal::MetalBackend &backend, uint64_t limitBytes,
                 uint64_t hostReserveBytes, uint64_t hostSpareReserveBytes,
                 HostMemoryProvider hostMemory, uint64_t untrackedReserveBytes, uint64_t hostHeldBytes = 0);
  // For an engine that runs by the plan `budget`.
  MemoryGovernor(metal::MetalBackend &backend, const EngineMemoryBreakdown &budget, HostMemoryProvider hostMemory);

  // std::logic_error outside a Scope. A refusal by host and limit both is HostPressure; need() reads it.
  [[nodiscard]] metal::AllocationAdmission allocationAdmission() noexcept;
  void setPressure(MemoryPressure pressure) noexcept;
  // Set at each pass while the weights are released and no request runs: the cache then goes back to the host.
  void setReleased(bool released) noexcept { released_ = released; }
  // Counts in the charge what `bytes` returns: planned memory that waits for its use with nothing in it.
  void setUnheld(std::function<uint64_t()> bytes) { unheld_ = std::move(bytes); }
  // For that memory: it is paid for already, and pays for nothing else.
  [[nodiscard]] metal::AllocationAdmission unheldAdmission() noexcept;
  [[nodiscard]] MemoryGovernorSnapshot snapshot() const noexcept;
  // Metal memory in this process outside the backend's buffers, as the device last counted it.
  [[nodiscard]] uint64_t untrackedBytes() const noexcept;

  [[nodiscard]] MemoryLedger &ledger() noexcept { return ledger_; }
  [[nodiscard]] const MemoryLedger &ledger() const noexcept { return ledger_; }
  // While it lives, admissions are for `claim`, and what its work gives back pays for as much: such an allocation
  // passes every rule, as the charge does not rise. Scopes nest, and a nested one's releases and takes are its own.
  class Scope final {
  public:
    Scope(MemoryGovernor &governor, ClaimId claim) noexcept;
    ~Scope();
    Scope(const Scope &) = delete;
    Scope &operator=(const Scope &) = delete;

  private:
    MemoryGovernor &governor_;
    ClaimId previousClaim_;
    int64_t previousCredit_ = 0;
  };
  // What the claim's refusals lacked; `inPlace` is the part the caller can meet with what is allocated already.
  [[nodiscard]] Need need(ClaimId claim, const std::optional<Need> &inPlace = {}) const;
  // The pages of each form that claims ahead of this one hold.
  [[nodiscard]] std::array<uint32_t, kv::kPageForms> heldPages(ClaimId claim) const;
  // Refused by the host, it frees in place first; then only a claim in service may still grow, or one that `exchange`
  // paid for.
  [[nodiscard]] FreeResult free(ClaimId claim, const Need &need, const StartExchange *exchange = nullptr);
  // False unless immediate releases cover the start's whole projection; it may then start writes that will help later.
  [[nodiscard]] bool exchangeFitsElseWritesAhead(const ClaimSpec &spec, const StartExchange &exchange,
                                                 uint64_t bytes = 0, ClaimId claim = {}) {
    return exchangePrepayment(spec, exchange, bytes, claim).has_value();
  }
  // Commit a paid start's reserve only when it gets a lane. A new pass or a departing lane clears it.
  void setAside(ExchangeReserve reserve) noexcept { setAside_ = reserve; }
  // What free() would find, up to `enough`; takes nothing. `kept` chains are left out.
  [[nodiscard]] uint64_t available(const ClaimSpec &spec, const Need &need, const RestoredChains *kept = nullptr) const;
  // For a claim of no bytes; only tryReserve() weighs a Floor claim against wired memory.
  [[nodiscard]] bool admits(ClaimClass cls) const noexcept;
  // Whether copies written ahead of need pay off.
  [[nodiscard]] bool copyDemand() const noexcept;
  // Whether a claim waits for memory on its way back; do not start copies ahead then.
  [[nodiscard]] bool claimWaiting() const noexcept;
  // False also when the host cannot be measured.
  [[nodiscard]] bool canKeepIdleReply(uint64_t bytes) const noexcept;
  // Between commands: reclaims for a short host, else grows the pools. True while that reclaim waits for memory.
  [[nodiscard]] bool controlPass(double nowMilliseconds);
  void growToTargets(double nowMilliseconds, MemoryPressure pressure);

private:
  struct Prepayment final {
    uint64_t bytes = 0;   // what must stay free after this allocation, including the host deficit
    uint64_t peerKv = 0;  // the part of earlier exchanges still available for the other lanes' KV
  };
  [[nodiscard]] std::optional<Prepayment> exchangePrepayment(const ClaimSpec &spec, const StartExchange &exchange,
                                                            uint64_t bytes, ClaimId claim);

  // The host at one sample, and what it admits.
  struct HostRule final {
    // 0 where nothing is measured.
    uint64_t headroom = 0;
    // The margin less the headroom; may be negative.
    std::optional<int64_t> lacking{};
    MemoryPressure level = MemoryPressure::Normal;

    [[nodiscard]] bool keepsMargin(uint64_t bytes = 0) const noexcept;
    [[nodiscard]] bool admits(ClaimClass cls, uint64_t bytes, bool hostExempt) const noexcept;
    // What the host lacks of its margin and for the claims it refused, beyond what lands; 0 where nothing is measured.
    [[nodiscard]] uint64_t deficitBytes(uint64_t refusedWaitingBytes, uint64_t returningBytes) const noexcept;
  };
  // Reclaims up to `target` for the host; with `takesReuse` also what is certain to be used again.
  [[nodiscard]] FreeResult hostPass(uint64_t target, bool takesReuse);
  // Under the limit, beside what is charged and reserved.
  [[nodiscard]] uint64_t roomBytes() const noexcept;
  void beginPass(double nowMilliseconds);
  [[nodiscard]] HostRule hostRule(const std::optional<HostMemory> &host) const noexcept;
  // The bytes the host's rule weighs: a pool's growth must also leave room for what the running lanes will grow into.
  [[nodiscard]] uint64_t hostBytes(ClaimClass cls, uint64_t bytes) const noexcept;
  [[nodiscard]] GrowthHost growthHost(bool paced);
  [[nodiscard]] bool tryReserve(uint64_t bytes, metal::AllocationFailure &failure);
  // As the device was last counted.
  [[nodiscard]] uint64_t chargedBytes() const noexcept;
  // The part of the charge that claims move: the backend's buffers and the planned memory that waits for its use.
  [[nodiscard]] int64_t ownBytes() const noexcept;
  [[nodiscard]] std::optional<HostMemory> sampleHost() const noexcept;
  [[nodiscard]] uint64_t hostHeadroomBytes(const std::optional<HostMemory> &host) const noexcept;
  // Remembered until the host's counters show it, so that a retry does not free the same bytes again.
  FreeResult payHost(ClaimId claim, const Need &need, FreeMode mode);
  // A change of `bytes`, negative given back, that the host's counters may not show yet: the backend's buffers and the
  // spare memory before it, and when they will.
  struct Settling {
    int64_t bytes = 0;
    uint64_t allocated = 0, spare = 0;
    double until = 0.0;
  };
  [[nodiscard]] Settling settling(int64_t bytes, const std::optional<HostMemory> &host) const noexcept;
  // How much of those changes the reading does not show yet: positive grown, negative given back.
  [[nodiscard]] int64_t unseenBytes(const std::optional<HostMemory> &host) const noexcept;

  metal::MetalBackend &backend_;
  uint64_t limitBytes_ = 0;
  uint64_t hostReserveBytes_ = 0;
  uint64_t hostSpareReserveBytes_ = 0;
  HostMemoryProvider hostMemory_;
  uint64_t untrackedReserveBytes_ = 0;
  uint64_t hostHeldBytes_ = 0;
  std::function<uint64_t()> unheld_ = [] { return uint64_t{0}; };
  uint64_t reservedBytes_ = 0;
  uint64_t deniedReservations_ = 0;
  MemoryPressure systemPressure_ = MemoryPressure::Normal;
  MemoryLedger ledger_;
  // The innermost Scope's claim, and the level of ownBytes() up to which its allocations pass unasked: as the scope
  // opened, or as a start's exchange began, less what that set aside.
  ClaimId scope_;
  int64_t paidUpTo_ = 0;
  ExchangeReserve setAside_;
  double nextHostPassMilliseconds_ = 0.0;
  bool released_ = false;
  // The transfers in flight after the released engine's last pass.
  uint32_t releasedTransfers_ = 0;
  // The time of the latest pass, and of the last that found the host short.
  double clockMilliseconds_ = 0.0;
  double shortMilliseconds_ = -std::numeric_limits<double>::infinity();
  // Oldest first.
  std::vector<Settling> settling_;
};

// Every engine that runs against a governor must be connected with this.
void connectToGovernor(EngineConfig &config, MemoryGovernor &governor);

} // namespace splash::engine
