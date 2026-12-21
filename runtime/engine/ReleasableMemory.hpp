#pragma once

#include "model/WeightMemory.hpp"

#include <algorithm>
#include <functional>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace splash::engine {

// What the engine gives back while idle (EngineConfig::weights): the weight
// memory's parts, which come back in this order,
// - the weights' images,
// - the runtime's step scratch (model::StepScratch), whose restore writes its
//   constants again, some from the weights (Inkling2LoopSteps' relative
//   bias tables), so after the images,
// - any store of streamed weights (model::ExpertStore), whose elastic chunks
//   the control pass grows once the store is back, into memory every step's
//   scratch needs, so after the scratch,
// and, when the prefill FFN splits with the Neural Engine, the split's
// program in the ANE service (ops::AneFfn::release). release() releases
// every part, then the program. restore() takes back the first part
// released, a call at a time as the part does (an image per call, which its
// thread writes until the next; a store or the scratch in one), then loads
// the program in one more call, so a release during a restore gives back
// what came back. A split that stopped gives its program back once more,
// then nothing.
class ReleasableMemory final : public model::WeightMemory {
public:
  // The split's part: `release` unloads its program between commands, true
  // when it did, and `restore` loads it again. `restore` never throws: a
  // program that does not load stops the split, and the GPU runs the prefill
  // FFN alone (ops::AneFfn::restore).
  struct Split final {
    std::function<bool()> release;
    std::function<void()> restore;
  };

  // The weights' images, and the model's store of streamed weights, null
  // where it has none.
  ReleasableMemory(model::WeightMemory *images, model::WeightMemory *store, std::optional<Split> split)
      : images_(images), store_(store), split_(std::move(split)) {
    if (!images_) throw std::invalid_argument("releasable memory without the weights' images");
    order();
  }

  // The runtime's step scratch, which the runtime, built after the images,
  // gives once; null where it has none.
  void addStepScratch(model::WeightMemory *scratch) {
    if (std::exchange(scratchGiven_, true)) throw std::logic_error("the runtime's step scratch was given twice");
    scratch_ = scratch;
    order();
  }

  // The parts': the program comes back after them.
  [[nodiscard]] bool released() const noexcept override {
    return std::ranges::any_of(parts_, &model::WeightMemory::released);
  }
  void release() override {
    for (model::WeightMemory *part : parts_) part->release();
    if (!splitReleased_)
      splitReleased_ = split_ && split_->release();
  }
  [[nodiscard]] bool restore(const metal::AllocationAdmission &admit) override {
    // Every part, then the program. With nothing released, the first part
    // refuses the restore. A part stays released while its last image is
    // written, so the next part waits for that write.
    auto part = std::ranges::find_if(parts_, &model::WeightMemory::released);
    if (part == parts_.end() && !splitReleased_) part = parts_.begin();
    if (part != parts_.end())
      return (*part)->restore(admit) && !released() && !splitReleased_;
    splitReleased_ = false;
    split_->restore();
    return true;
  }
  [[nodiscard]] bool writing() const noexcept override {
    return std::ranges::any_of(parts_, &model::WeightMemory::writing);
  }
  void setCompletionNotifier(std::function<void()> notifier) override {
    for (model::WeightMemory *part : parts_) part->setCompletionNotifier(notifier);
  }

private:
  // The parts the model has, in the order they come back.
  void order() {
    parts_.clear();
    for (model::WeightMemory *part : {images_, scratch_, store_})
      if (part) parts_.push_back(part);
  }

  model::WeightMemory *images_ = nullptr, *scratch_ = nullptr, *store_ = nullptr;
  bool scratchGiven_ = false;
  std::vector<model::WeightMemory *> parts_;
  std::optional<Split> split_;
  // From a release() that unloaded the split's program until restore() loads
  // it again.
  bool splitReleased_ = false;
};

} // namespace splash::engine
