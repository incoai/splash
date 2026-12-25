#pragma once

#include "model/WeightMemory.hpp"

#include <algorithm>
#include <functional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace splash::engine {

// Restored in this order: images; the step scratch, whose constants read them; the expert store; the ANE program.
class ReleasableMemory final : public model::WeightMemory {
public:
  // `release` returns whether it unloaded the program; `restore` never throws, but stops a split that fails to load.
  struct Split final {
    std::function<bool()> release;
    std::function<void()> restore;
  };

  // `store` is null without streamed weights.
  ReleasableMemory(model::WeightMemory *images, model::WeightMemory *store, Split split)
      : parts_{images}, split_(std::move(split)) {
    if (!images) throw std::invalid_argument("releasable memory without the weights' images");
    if (store) parts_.push_back(store);
  }

  // Called once, by the runtime, which is built after the images; null where it has none.
  void addStepScratch(model::WeightMemory *scratch) {
    if (scratch) parts_.insert(parts_.begin() + 1, scratch);
  }

  [[nodiscard]] bool released() const noexcept override {
    return std::ranges::any_of(parts_, &model::WeightMemory::released);
  }
  void release() override {
    for (model::WeightMemory *part : parts_) part->release();
    splitReleased_ = splitReleased_ || split_.release();
  }
  [[nodiscard]] bool restore(const metal::AllocationAdmission &admit) override {
    // With nothing released the first part refuses; a part stays released until its last image is written.
    auto part = std::ranges::find_if(parts_, &model::WeightMemory::released);
    if (part == parts_.end() && !splitReleased_) part = parts_.begin();
    if (part != parts_.end())
      return (*part)->restore(admit) && !released() && !splitReleased_;
    splitReleased_ = false;
    split_.restore();
    return true;
  }
  [[nodiscard]] bool writing() const noexcept override {
    return std::ranges::any_of(parts_, &model::WeightMemory::writing);
  }
  void setCompletionNotifier(std::function<void()> notifier) override {
    for (model::WeightMemory *part : parts_) part->setCompletionNotifier(notifier);
  }

private:
  std::vector<model::WeightMemory *> parts_;
  Split split_;
  bool splitReleased_ = false;
};

} // namespace splash::engine
