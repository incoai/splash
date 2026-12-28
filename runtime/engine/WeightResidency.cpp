#include "engine/WeightResidency.hpp"

#include "StderrLine.hpp"

#include <iomanip>
#include <stdexcept>
#include <utility>

namespace splash::engine {

WeightResidency::WeightResidency(WeightResidencyConfig config) : config_(std::move(config)) {
  if (!config_.weights || !config_.admit)
    throw std::invalid_argument("the weights' residency lacks the weights or their admission");
  if (!(config_.idleReleaseMilliseconds > 0.0))
    throw std::invalid_argument("the idle release must be positive");
}

bool WeightResidency::held() const noexcept {
  return !config_.weights->released() && !restoringSince_;
}

metal::AllocationFailure WeightResidency::restore(double now) {
  if (!restoringSince_)
    restoringSince_ = now;
  bool restored = false;
  try {
    restored = config_.weights->restore(config_.admit);
  } catch (const metal::MetalAllocationError &refusal) {
    if (!std::exchange(refused_, true))
      logLine("Weights wait for memory to be restored: ",
              metal::allocationFailureName(refusal.failure()));
    return refusal.failure();
  }
  refused_ = false;
  if (restored) {
    ++restores_;
    logLine("Weights restored in ", std::fixed, std::setprecision(2),
            (now - *restoringSince_) / 1000.0, " s");
    restoringSince_.reset();
    waiterFailed_ = false;
  }
  return metal::AllocationFailure::None;
}

void WeightResidency::waiterFailed() noexcept { waiterFailed_ = true; }

void WeightResidency::abandon() {
  config_.weights->release();
  restoringSince_.reset();
  refused_ = false;
  if (!std::exchange(waiterFailed_, false)) {
    logLine("Weights not restored: no request waits for them");
    return;
  }
  ++failures_;
  logLine("Weights not restored: the requests waiting for them failed for want of memory; "
          "the next request restores them");
}

bool WeightResidency::releaseDue(bool engineIdle, std::optional<double> idleMilliseconds) const noexcept {
  return held() && engineIdle && (!idleMilliseconds || *idleMilliseconds >= config_.idleReleaseMilliseconds);
}

bool WeightResidency::release(bool engineIdle, std::optional<double> idleMilliseconds) {
  if (!releaseDue(engineIdle, idleMilliseconds))
    return false;
  config_.weights->release();
  if (idleMilliseconds)
    logLine("Weights released after ", config_.idleReleaseMilliseconds / 1000.0,
            " s without a request; the next request restores them");
  else
    logLine("Weights released on request; the next request restores them");
  return true;
}

WeightsSnapshot WeightResidency::snapshot() const noexcept {
  return {config_.idleReleaseMilliseconds / 1000.0, config_.weights->released(),
          restoringSince_.has_value(), restores_, failures_};
}

} // namespace splash::engine
