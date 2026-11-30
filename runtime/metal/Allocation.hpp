#pragma once

// Allocation vocabulary and backend errors, without Metal types.

#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>

namespace splash::metal {

enum class AllocationFailure : uint8_t {
  None,
  EngineBudget,
  HostPressure,
  DriverRejected,
};

struct AllocationResult final {
  AllocationFailure failure = AllocationFailure::None;
  // Granted.
  AllocationResult() noexcept = default;
  AllocationResult(AllocationFailure reason) noexcept : failure(reason) {}
  [[nodiscard]] explicit operator bool() const noexcept {
    return failure == AllocationFailure::None;
  }
};

[[nodiscard]] constexpr const char *allocationFailureName(
    AllocationFailure failure) noexcept {
  switch (failure) {
  case AllocationFailure::None: return "none";
  case AllocationFailure::EngineBudget: return "engine memory budget exceeded";
  case AllocationFailure::HostPressure: return "host memory reserve protected";
  case AllocationFailure::DriverRejected:
    return "Metal driver rejected allocation";
  }
  return "unknown allocation failure";
}

// Runs the operation while a reservation of the bytes is held, or returns the refusal's cause without running it.
using AllocationAdmission =
    std::function<AllocationResult(uint64_t, const std::function<void()> &)>;

// An admission within one already granted, whose reservation holds the bytes.
inline AllocationResult admittedWithin(uint64_t, const std::function<void()> &allocate) {
  allocate();
  return {};
}

// Memory's bytes and the part of them in physical memory (sampleResidency).
struct PageResidency final {
  uint64_t bytes = 0;
  uint64_t residentBytes = 0;
};

class MetalBackendError : public std::runtime_error {
public:
  explicit MetalBackendError(const std::string &message, bool outOfMemory = false)
      : std::runtime_error(message), outOfMemory_(outOfMemory) {}
  // A command failed for want of GPU memory (commandOutOfMemory).
  [[nodiscard]] bool outOfMemory() const noexcept { return outOfMemory_; }

private:
  bool outOfMemory_ = false;
};

// A normal capacity failure: callers may evict cache or retry; the backend remains healthy.
class MetalAllocationError final : public MetalBackendError {
public:
  explicit MetalAllocationError(
      std::string message,
      AllocationFailure failure = AllocationFailure::DriverRejected)
      : MetalBackendError(std::move(message)), failure_(failure) {}
  [[nodiscard]] AllocationFailure failure() const noexcept { return failure_; }
private:
  AllocationFailure failure_;
};

} // namespace splash::metal
