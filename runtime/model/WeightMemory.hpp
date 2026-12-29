#pragma once

#include "metal/Allocation.hpp"

#include <functional>

namespace splash::model {

// Memory the engine gives back while idle and takes again before its next request.
class WeightMemory {
public:
  virtual ~WeightMemory() = default;
  // From release() until restore() has written the last part back.
  [[nodiscard]] virtual bool released() const noexcept = 0;
  // Only while no command is in flight. During a restore it gives back the parts already restored.
  virtual void release() = 0;
  // Takes back one part under `admit`; true once none is left. A refusal throws
  // metal::MetalAllocationError and can be retried; after any other failure the weights are unusable.
  [[nodiscard]] virtual bool restore(const metal::AllocationAdmission &admit) = 0;
  // A part is still written on its own thread; the next restore() must wait for it and throws its failure.
  [[nodiscard]] virtual bool writing() const noexcept { return false; }
  // Called as a part's write on its own thread ends.
  virtual void setCompletionNotifier(std::function<void()>) {}
};

} // namespace splash::model
