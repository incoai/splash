#pragma once

// The engine's allocation template and its helpers; only Engine.cpp and EngineMemory.cpp include this.

#include "engine/Engine.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace splash::engine {

// A state's buffers, taken from the model's pool or one admission, or the refusal's cause.
struct StateBuffers final {
  bool ok = false;
  metal::AllocationFailure allocationFailure = metal::AllocationFailure::None;
  [[nodiscard]] bool granted() const noexcept { return ok; }
};

inline PromptIdentity promptIdentity(const EngineRequest &request) noexcept {
  return {request.images, request.cacheSalt};
}

// KV pages on their way back count as a refusal for memory too: the ledger decides whether the claim waits.
inline bool memoryDenied(const StateAdmission &admission) noexcept {
  return admission.failure == StateFailure::MemoryPressure;
}

inline bool memoryDenied(const TokenAdmission &admission) noexcept {
  return admission.failure != TokenAdmissionFailure::None;
}

inline bool memoryDenied(const model::ModelMemoryAdmission &admission) noexcept {
  return !admission.granted();
}

inline bool memoryDenied(const StateBuffers &buffers) noexcept { return !buffers.granted(); }

// What allocated memory can meet in place of a refused need. The pages in `held` stay free for claims ranked above it.
inline std::optional<Need> inPlace(const TokenAdmission &admission, const std::array<uint32_t, kv::kPageForms> &held) {
  const uint64_t wanted = uint64_t{admission.additionalPages} + held[static_cast<size_t>(admission.form)];
  return Need{.pages = static_cast<uint32_t>(
                  std::min<uint64_t>(wanted > admission.availablePages ? wanted - admission.availablePages : 0,
                                     std::numeric_limits<uint32_t>::max())),
              .heldPages = held[static_cast<size_t>(admission.form)],
              .form = admission.form,
              .keptPages = admission.keptPages,
              .kv = true};
}

inline std::optional<Need> inPlace(const model::ModelMemoryAdmission &, const std::array<uint32_t, kv::kPageForms> &) {
  return Need{};
}

inline std::optional<Need> inPlace(const StateBuffers &, const std::array<uint32_t, kv::kPageForms> &) {
  return Need{.stateBuffers = 1};
}

inline std::string pageShortfall(const TokenAdmission &admission) {
  return "additional_pages=" + std::to_string(admission.additionalPages) +
         ", free_pages=" + std::to_string(admission.availablePages);
}

template <class Attempt>
auto Engine::allocate(Attempt &&attempt, const ClaimSpec &spec, Refusal refusal)
    -> Allocation<std::invoke_result_t<Attempt &>> {
  using Admission = std::invoke_result_t<Attempt &>;
  MemoryGovernor &governor = this->governor();
  MemoryLedger &ledger = governor.ledger();
  // The engine's own allocation opens a claim for itself. Lone: its refusal would end the only lane in service.
  ClaimSpec claimed = spec;
  claimed.lone = spec.cls == ClaimClass::InService && refusal == Refusal::Waits && !anotherResident(spec.requestId);
  claimed.contended = spec.requestId && !uncontended(spec.requestId);
  ClaimHandle transient;
  ClaimHandle &claim = spec.requestId ? request(spec.requestId).claim : transient;
  if (claim.id) {
    ledger.update(claim.id, claimed);
  } else {
    claim.governor = &governor;
    claim.id = ledger.open(claimed);
  }
  ledger.setLanes(laneDemandBytes(), highestLanePriority());
  // One scope, so that what one attempt released pays for the later ones too.
  const MemoryGovernor::Scope scope(governor, claim.id);
  const Request *start = nullptr;
  if constexpr (std::is_same_v<Admission, StateAdmission>)
    if (spec.cls == ClaimClass::Start && request(spec.requestId).kvMode == KvMode::Resident)
      start = &request(spec.requestId);
  Allocation<Admission> result{};
  Denial &denial = result.denial;
  const auto tryOnce = [&] {
    ledger.refused(claim.id, {});
    // Even a retry can start wholly from the pool after the previous attempt freed a state.
    if constexpr (std::is_same_v<Admission, StateAdmission>) {
      denial.projection = !pooledStartFitsElseWritesAhead(start, spec, claim.id);
      if (denial.projection)
        return StateAdmission{.failure = StateFailure::MemoryPressure};
    }
    return attempt();
  };
  Admission &admission = result.admission;
  admission = tryOnce();
  // As if no spare were kept, before anything else is freed.
  while (memoryDenied(admission) && cache_.retireSpare())
    admission = tryOnce();
  // Stops at a repeated need, as a retry can buy back the extent a spill freed. Only spill moves reset it.
  std::vector<std::pair<Need, bool>> freedFor;
  std::optional<ExchangeReserve> setAside;
  while (!denial.projection && refusal != Refusal::SettledOnce && memoryDenied(admission)) {
    std::optional<Need> part;
    if constexpr (std::is_same_v<Admission, StateAdmission>) {
      const std::optional<uint32_t> states = model_.statesToActivate();
      part = Need{.stateBuffers = states.value_or(0), .unheldStateBuffer = !states};
    } else {
      part = inPlace(admission, governor.heldPages(claim.id));
    }
    const Need need = governor.need(claim.id, part);
    if ((!need.bytes && !need.hostRefused && !need.pages && !need.lacksStateBuffers()) ||
        (need.hostRefused && ledger.claim(claim.id).hostExempt))
      break;
    // Refused again after free() met it, the ledger counted room that was not there.
    if (const auto before = std::ranges::find(freedFor, need, &std::pair<Need, bool>::first);
        before != freedFor.end()) {
      if (before->second)
        ledger.refusedAfterMet(claim.id, need);
      denial.metRefused = before->second;
      break;
    }
    const bool exempt = ledger.claim(claim.id).hostExempt;
    std::optional<StartExchange> exchange;
    if (start && need.hostRefused && need.bytes && need.unheldStateBuffer)
      exchange = startExchange(*start);
    const uint64_t moves = cache_.spillMoves();
    const FreeResult freed = governor.free(claim.id, need, exchange ? &*exchange : nullptr);
    setAside = freed.setAside;
    denial.pending = freed.outcome == FreeOutcome::Pending;
    if (denial.pending && spec.requestId && request(spec.requestId).resourceWait.holdEnded)
      ledger.setWaiting(claim.id, false);
    // What it freed now may be enough for the attempt, although the need is not met.
    if (freed.outcome != FreeOutcome::Met && !freed.nowBytes)
      break;
    result.freed = result.freed || exempt || !ledger.claim(claim.id).hostExempt;
    if (need.kv && cache_.spillMoves() != moves)
      freedFor.clear();
    else
      freedFor.emplace_back(need, freed.outcome == FreeOutcome::Met);
    if (freed.nowBytes || freed.pages || freed.stateBuffers)
      signalResourceProgress();
    admission = tryOnce();
  }
  // A host exemption covers this allocation's retries alone.
  if (ledger.claim(claim.id).hostExempt)
    ledger.setHostExempt(claim.id, false);
  if (admission.granted()) {
    if (setAside)
      governor.setAside(*setAside);
    ledger.granted(claim.id, std::is_same_v<Admission, TokenAdmission>);
  } else {
    denial.allocationFailure = admission.allocationFailure;
    if (memoryDenied(admission) && !denial.pending && !denial.projection && refusal == Refusal::Waits)
      allocationFailed_ = true;
  }
  return result;
}

} // namespace splash::engine
