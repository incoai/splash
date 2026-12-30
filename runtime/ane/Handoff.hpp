#pragma once

#include "AwakeClock.hpp"
#include "metal/MetalBackend.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>

namespace splash::ane {

// Hands Metal jobs to the Neural Engine with shared events. The GPU raises `ready` to each job's `ready` and waits for
// `done`; jobs may overlap. A failure or job beyond `bound` retires the handoff and advances both events past pending
// waits. Called on the engine thread.
class Handoff final {
public:
  // True once the job ran; only the first call counts.
  using Report = std::function<void(bool success)>;
  // Starts work after `ready` reaches `wait`; work raises `done` to `signal` and reports through `report`. Throws if
  // the job cannot start; that report does not count.
  using Start = std::function<void(const metal::SharedEvent &ready, uint64_t wait, const metal::SharedEvent &done,
                                   uint64_t signal, Report report)>;

  Handoff(metal::MetalBackend &backend, AwakeClock::duration bound);
  // Retires, and waits at most one bound for the jobs it started.
  ~Handoff();
  Handoff(const Handoff &) = delete;
  Handoff &operator=(const Handoff &) = delete;

  [[nodiscard]] const metal::SharedEvent &ready() const noexcept;
  [[nodiscard]] const metal::SharedEvent &done() const noexcept;

  // An event value not yet allocated; after retirement, returns a value the events have reached.
  [[nodiscard]] uint64_t next();

  // The command may already be committed. Never throws for the agent's faults: the job then counts as failed.
  void queue(uint64_t ready, uint64_t done, const Start &start);
  // The agent's time over a command's jobs, in all and the longest job's; none for a job's wait behind another.
  struct Ran final {
    AwakeClock::duration total{}, longest{};
  };
  // Call after the command completed: waits at most one bound, and returns none if any job failed.
  [[nodiscard]] std::optional<Ran> finish();
  // For a command not committed, or one that failed: retires, and waits at most one bound for the jobs it started.
  void cancel(std::string reason);
  // The GPU skips remaining command work except the wait for its last job, then raises `ready` to the highest allocated
  // value. Held jobs run on their input buffers; waits at most one bound for reports, then raises `done` without
  // retiring. Call between GPU work that raises `ready` and command completion.
  void giveUp();
  void retire(std::string reason);

  [[nodiscard]] bool retired() const;
  // Whether the agent has reported every job it started.
  [[nodiscard]] bool idle() const;
  // The first failure's; empty until retired.
  [[nodiscard]] std::string reason() const;

private:
  struct State;
  std::shared_ptr<State> state_;
};

} // namespace splash::ane
