#pragma once

#include "metal/Allocation.hpp"
#include "model/WeightMemory.hpp"

#include <cstdint>
#include <functional>
#include <limits>
#include <optional>

namespace splash::engine {

struct WeightsSnapshot {
  // Infinite when only a release request frees the weights.
  double idleReleaseSeconds = 0.0;
  // Until the restore has written the last image back.
  bool released = false;
  bool restoring = false;
  uint64_t restores = 0;
  // Restores given up for want of memory, whose requests failed retryably.
  uint64_t restoreFailures = 0;
};

struct WeightResidencyConfig final {
  model::WeightMemory *weights = nullptr;
  metal::AllocationAdmission admit;
  double idleReleaseMilliseconds = std::numeric_limits<double>::infinity();
};

// A restore takes back a part per call, so the engine answers frames in between.
class WeightResidency final {
public:
  // Throws std::invalid_argument for an incomplete config.
  explicit WeightResidency(WeightResidencyConfig config);
  [[nodiscard]] bool held() const noexcept;
  [[nodiscard]] bool restoring() const noexcept { return restoringSince_.has_value(); }
  [[nodiscard]] bool writing() const noexcept { return config_.weights->writing(); }
  // The notifier runs on a part's thread as its write ends.
  void setCompletionNotifier(const std::function<void()> &notifier) {
    config_.weights->setCompletionNotifier(notifier);
  }
  // Requires !writing(). Goes on by a part until held(); any failure but None leaves the part released.
  [[nodiscard]] metal::AllocationFailure restore(double nowMilliseconds);
  void waiterFailed() noexcept;
  // Gives back the parts restored so far; the next restore starts over.
  void abandon();
  // Whether a release would take the weights now: held, the engine idle, and, with an idle time given, once it reaches idleReleaseMilliseconds. The engine asks before an idle release whose cache write-back has not landed yet, so that the release waits for it without releasing.
  [[nodiscard]] bool releaseDue(bool engineIdle, std::optional<double> idleMilliseconds) const noexcept;
  // With the engine's idle time only once it reaches idleReleaseMilliseconds; without it, on request, at once.
  [[nodiscard]] bool release(bool engineIdle, std::optional<double> idleMilliseconds);
  [[nodiscard]] WeightsSnapshot snapshot() const noexcept;

private:
  WeightResidencyConfig config_;
  std::optional<double> restoringSince_;
  // A refusal was logged since the last part that came back.
  bool refused_ = false;
  bool waiterFailed_ = false;
  uint64_t restores_ = 0, failures_ = 0;
};

} // namespace splash::engine
