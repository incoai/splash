#pragma once

#include <memory>

namespace splash {

class CompositeState;

// Consumed on the engine thread. Its backing is reusable only once ready(), even when cancelled;
// destruction drains the outstanding accesses.
class StateRestore {
public:
  virtual ~StateRestore() = default;
  [[nodiscard]] virtual bool ready() const noexcept = 0;
  [[nodiscard]] virtual bool finish() = 0;
  virtual void cancel() noexcept = 0;
  // After finish(), before executing against the restored buffers: a copy of the whole payload, null
  // when cache storage could not be admitted.
  [[nodiscard]] virtual std::shared_ptr<const CompositeState> snapshot() = 0;
};

// A demotion in flight: its disk copy can be read and its source released from the start;
// destruction drains the write.
class StateOffload {
public:
  virtual ~StateOffload() = default;
  [[nodiscard]] virtual bool ready() const noexcept = 0;
  [[nodiscard]] virtual bool finish() = 0;
  [[nodiscard]] virtual const std::shared_ptr<const CompositeState> &
  state() const noexcept = 0;
};

} // namespace splash
