#pragma once

#include "metal/MetalBackend.hpp"
#include "model/WeightMemory.hpp"

#include <functional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace splash::model {

// A runtime's step scratch: the buffers its commands compute in (the prefill
// and decode arenas, and a target's own), which hold nothing between
// requests but what their owners wrote before any step ran. The engine gives
// it back with the weights while it holds no request (WeightMemory) and
// takes it again before the next one runs, in one admission, where its owners
// write again what they wrote at construction: a restored buffer holds what a
// constructed one does, and the views of it stay the same handles
// (MetalBackend::releaseMemory).
class StepScratch final : public WeightMemory {
public:
  // `buffers` whole, and `write`, which their owners ran on them at
  // construction and which runs again once they come back.
  StepScratch(metal::MetalBackend &backend, std::vector<metal::MetalBuffer> buffers, std::function<void()> write)
      : backend_(backend), buffers_(std::move(buffers)), write_(std::move(write)) {}

  [[nodiscard]] bool released() const noexcept override { return released_; }

  void release() override {
    if (released_) return;
    for (const metal::MetalBuffer &buffer : buffers_) backend_.releaseMemory(buffer);
    released_ = true;
  }

  // All of it or none (MetalBackend::restoreMemory).
  [[nodiscard]] bool restore(const metal::AllocationAdmission &admit) override {
    if (!released_) throw std::logic_error("step scratch is not released");
    backend_.restoreMemory(buffers_, admit, "the step scratch");
    write_();
    released_ = false;
    return true;
  }

private:
  metal::MetalBackend &backend_;
  std::vector<metal::MetalBuffer> buffers_;
  std::function<void()> write_;
  bool released_ = false;
};

} // namespace splash::model
