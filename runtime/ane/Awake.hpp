#pragma once

#include "AwakeClock.hpp"
#include "metal/MetalBackend.hpp"

#include <memory>
#include <optional>

namespace splash::ane {

// macOS turns the Neural Engine off after about 5 s without work, a model's reply included, and the next job waits for
// its power-on and for its programs' functions: 250 ms on an M3 Ultra, more than the split saves of 3,300 tokens. A tiny
// job for each engine a Mac may have, once a second between commands, keeps that from a prompt.
// Only the thread that queues the commands' jobs calls this: calls that overlap make macOS cancel a job.
class Awake final {
public:
  // Compiles two programs, as ane::Program does.
  explicit Awake(metal::MetalBackend &backend);
  ~Awake();
  Awake(const Awake &) = delete;
  Awake &operator=(const Awake &) = delete;

  // A command's jobs were queued.
  void worked() noexcept;
  // Queues the tiny jobs where the last work is a second old, and returns the time until the next are due. None for an
  // engine that is off already, as the call that wakes it would hold up its caller; the next command's jobs do.
  [[nodiscard]] std::optional<AwakeClock::duration> keep() noexcept;

private:
  struct State;
  std::shared_ptr<State> state_;
};

} // namespace splash::ane
