#pragma once

#include "metal/MetalBackend.hpp"
#include "model/WeightMemory.hpp"

#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace splash::model {

// A runtime's step scratch: the buffers its commands compute in (the prefill
// and decode arenas, and a target's own), which hold nothing between
// requests but what their owners wrote before any step ran. The engine gives
// it back with the weights while it holds no request (WeightMemory) and
// takes it again before the next one runs, in one admission: Metal allocates
// each buffer zeroed and its owner writes it again, so a restored buffer
// holds what a constructed one does, and the views of it stay the same
// handles (MetalBackend::releaseMemory). Kept, it was 1,571 of the 1,818 MiB
// an idle Qwen4-35B-A3B held at four lanes and a 256K context.
class StepScratch final : public WeightMemory {
public:
  explicit StepScratch(metal::MetalBackend &backend) : backend_(backend) {}

  // An owner's whole buffers, an empty one left out, and what it writes in
  // them before any step: `write` has run on them, and runs again once they
  // come back.
  void add(std::vector<metal::MetalBuffer> buffers, std::function<void()> write) {
    if (released_) throw std::logic_error("step scratch joined while released");
    std::erase_if(buffers, [](const metal::MetalBuffer &buffer) { return !buffer; });
    for (metal::MetalBuffer &buffer : buffers) {
      bytes_ += buffer.sizeBytes();
      buffers_.push_back(std::move(buffer));
    }
    if (write) writes_.push_back(std::move(write));
  }

  [[nodiscard]] uint64_t bytes() const noexcept { return bytes_; }
  [[nodiscard]] bool released() const noexcept override { return released_; }

  void release() override {
    if (released_) return;
    for (const metal::MetalBuffer &buffer : buffers_) backend_.releaseMemory(buffer);
    released_ = true;
  }

  // All of it or none: a buffer the driver refuses leaves every one released.
  [[nodiscard]] bool restore(const metal::AllocationAdmission &admit) override {
    if (!released_) throw std::logic_error("step scratch is not released");
    size_t restored = 0;
    const metal::AllocationResult admitted = admit(bytes_, [&] {
      try {
        for (; restored < buffers_.size(); ++restored) backend_.restoreMemory(buffers_[restored]);
      } catch (const metal::MetalAllocationError &) {
        while (restored) backend_.releaseMemory(buffers_[--restored]);
        throw;
      }
    });
    if (!admitted)
      throw metal::MetalAllocationError(std::string("unable to restore the step scratch: ") +
                                            metal::allocationFailureName(admitted.failure),
                                        admitted.failure);
    for (const std::function<void()> &write : writes_) write();
    released_ = false;
    return true;
  }

private:
  metal::MetalBackend &backend_;
  std::vector<metal::MetalBuffer> buffers_;
  std::vector<std::function<void()>> writes_;
  uint64_t bytes_ = 0;
  bool released_ = false;
};

} // namespace splash::model
