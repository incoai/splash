#pragma once

#include "metal/MetalBackend.hpp"
#include "model/WeightMemory.hpp"

#include <functional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace splash::model {

// A runtime's step scratch, given back with the weights while the engine holds no request; its
// views stay valid across a release.
class StepScratch final : public WeightMemory {
public:
  // `write` writes what the buffers held at construction, and runs again after each restore.
  StepScratch(metal::MetalBackend &backend, std::vector<metal::MetalBuffer> buffers, std::function<void()> write)
      : backend_(backend), buffers_(std::move(buffers)), write_(std::move(write)) {}

  [[nodiscard]] bool released() const noexcept override { return released_; }

  void release() override {
    if (released_) return;
    for (const metal::MetalBuffer &buffer : buffers_) backend_.releaseMemory(buffer);
    released_ = true;
  }

  // All of it or none.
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
