#pragma once

#include "engine/Capture.hpp"
#include "engine/Scheduler.hpp"
#include "model/Model.hpp"

#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

namespace splash::engine {

// A prefill command between its passes. Ended lanes stay until the last; giving it up returns them to settle.
class PassCommand final {
public:
  PassCommand(Scheduler &scheduler, std::function<bool(uint64_t)> ended);

  [[nodiscard]] bool active() const noexcept { return command_.has_value(); }
  [[nodiscard]] const PassProgress *progress() const noexcept;
  [[nodiscard]] bool holds(uint64_t requestId) const noexcept;
  [[nodiscard]] bool anyEnded() const;
  // The state buffers that giving it up returns to the model's pool.
  [[nodiscard]] uint32_t captureBuffers() const noexcept;

  // Drops the items' page tables, which moves between passes rewrite.
  void start(const BatchPlan &plan, std::vector<ModelBatchItem> items,
             std::vector<std::vector<LaneCapture>> captures);
  // The items come without page tables, which the caller cuts again.
  void nextPass(std::vector<ModelBatchItem> &items, std::vector<std::vector<LaneCapture>> &captures) const;
  // Advances to the next pass or ends the command; returns the ended lanes where it gives it up.
  [[nodiscard]] std::vector<uint64_t> passCompleted(const BatchPlan &plan);
  // Gives the command up once every lane has ended and no pass is in flight.
  [[nodiscard]] std::vector<uint64_t> laneEnded(uint64_t requestId, bool passInFlight);
  // Gives the command up uncommitted, for its lanes to run the rows again.
  [[nodiscard]] std::vector<uint64_t> yield(bool superseded = false);

private:
  struct Command final {
    PassProgress progress;
    std::vector<ModelBatchItem> items;
    std::vector<std::vector<LaneCapture>> captures;
  };
  [[nodiscard]] bool allEnded() const;

  Scheduler &scheduler_;
  std::function<bool(uint64_t)> ended_;
  std::optional<Command> command_;
};

} // namespace splash::engine
