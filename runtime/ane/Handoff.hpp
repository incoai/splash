#pragma once

#include "AwakeClock.hpp"
#include "metal/MetalBackend.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>

namespace splash::ane {

// Hands a Metal command's jobs to the Neural Engine over a shared event a lane, whose jobs overlap the other lane's.
// A failure or a job past `bound` retires the handoff for good and raises both events past their waits. Engine thread.
class Handoff final {
public:
  static constexpr uint32_t kLanes = 2;
  // True once the job ran; only the first call counts.
  using Report = std::function<void(bool success)>;
  // Starts work that waits for `event` to reach `wait` and raises it to `signal`; throws if it cannot start.
  using Start = std::function<void(const metal::SharedEvent &event, uint64_t wait, uint64_t signal,
                                   Report report)>;

  Handoff(metal::MetalBackend &backend, AwakeClock::duration bound);
  // Retires, and waits at most one bound for the jobs it started.
  ~Handoff();
  Handoff(const Handoff &) = delete;
  Handoff &operator=(const Handoff &) = delete;

  [[nodiscard]] const metal::SharedEvent &event(uint32_t lane = 0) const;

  // A value of the lane's event no step has taken; once retired, one the event has reached.
  [[nodiscard]] uint64_t next(uint32_t lane = 0);

  // The command may already be committed. Never throws for the agent's faults: the job then counts as failed.
  void queue(uint64_t ready, uint64_t done, const Start &start, uint32_t lane = 0);
  // The agent's time over a command's jobs, in all and the longest job's; none for a job's wait behind another.
  struct Ran final {
    AwakeClock::duration total{}, longest{};
  };
  // Call after the command completed: waits at most one bound, and returns none if any job failed.
  [[nodiscard]] std::optional<Ran> finish();
  // For a command not committed, or one that failed: retires, and waits at most one bound for the jobs it started.
  void cancel(std::string reason);
  void retire(std::string reason);

  [[nodiscard]] bool retired() const;
  // Whether the agent has reported every job it started.
  [[nodiscard]] bool idle() const;
  // The first failure's; empty until retired.
  [[nodiscard]] std::string reason() const;

private:
  friend struct HandoffTestAccess;
  Handoff(std::array<metal::SharedEvent, kLanes> events, AwakeClock::duration bound);

  struct State;
  std::shared_ptr<State> state_;
};

} // namespace splash::ane
