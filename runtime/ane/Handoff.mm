#import "ane/Handoff.hpp"

#include <dispatch/dispatch.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace splash::ane {
namespace {

constexpr auto kRaiseInterval = std::chrono::milliseconds(10);

enum class Phase : uint8_t { Queued, Started, Succeeded, Failed };
// `started`: when the event was seen to reach `ready`; `ran`: from then, or the last job's report if later, to its own.
struct Job final {
  Phase phase = Phase::Queued;
  AwakeClock::time_point started{};
  AwakeClock::duration ran{};
};

} // namespace

struct Handoff::State final : std::enable_shared_from_this<State> {
  State(std::array<metal::SharedEvent, kLanes> events, AwakeClock::duration bound)
      : events(std::move(events)), bound(bound) {}

  // Raises the events to the highest values allocated. Under `mutex`.
  void raise() const {
    for (uint32_t lane = 0; lane < kLanes; ++lane) events[lane].signal(values[lane]);
  }
  // Again every kRaiseInterval while a command holds jobs: a signal under way undoes a raise for good, and the GPU would
  // wait for a job that never runs. Under `mutex`.
  void keepRaised() {
    raise();
    if (raising || jobs.empty()) return;
    raising = true;
    const std::weak_ptr<State> state = weak_from_this();
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, std::chrono::nanoseconds(kRaiseInterval).count()),
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
                     const std::shared_ptr<State> held = state.lock();
                     if (!held) return;
                     std::lock_guard lock(held->mutex);
                     held->raising = false;
                     held->keepRaised();
                   });
  }
  // Keeps the first reason. Under `mutex`.
  void retire(std::string why) {
    if (!retired) {
      retired = true;
      reason = std::move(why);
    }
    keepRaised();
    changed.notify_all();
  }
  // Under `mutex`.
  void fail(Phase &phase, std::string why) {
    phase = Phase::Failed;
    retire(std::move(why));
  }

  static void reached(std::shared_ptr<State> state, uint64_t id) noexcept {
    {
      std::lock_guard lock(state->mutex);
      const auto job = state->jobs.find(id);
      if (job == state->jobs.end() || job->second.phase != Phase::Queued) return;
      job->second.phase = Phase::Started;
      job->second.started = AwakeClock::now();
    }
    // dispatch_time counts mach absolute time, which stops while the Mac sleeps, as AwakeClock does.
    const auto bound = std::chrono::duration_cast<std::chrono::nanoseconds>(state->bound).count();
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, bound), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^{
                     expired(state, id);
                   });
  }
  static void expired(const std::shared_ptr<State> &state, uint64_t id) noexcept {
    try {
      std::lock_guard lock(state->mutex);
      const auto job = state->jobs.find(id);
      if (job != state->jobs.end() && job->second.phase == Phase::Started)
        state->fail(job->second.phase, "an evaluation did not complete within " + secondsText(state->bound) + " s");
    } catch (...) {
    }
  }
  // Only a job's first report counts.
  static void reported(const std::shared_ptr<State> &state, uint64_t id, bool success) noexcept {
    try {
      std::lock_guard lock(state->mutex);
      if (!state->outstanding.erase(id)) return;
      state->changed.notify_all();
      const auto found = state->jobs.find(id);
      if (found == state->jobs.end()) return;
      Job &job = found->second;
      if (job.phase == Phase::Failed) return;
      if (!success) {
        state->fail(job.phase, "an evaluation failed");
        return;
      }
      const AwakeClock::time_point now = AwakeClock::now();
      if (job.phase == Phase::Started) job.ran = now - std::max(job.started, state->lastReport);
      state->lastReport = now;
      job.phase = Phase::Succeeded;
    } catch (...) {
    }
  }

  std::mutex mutex;
  std::condition_variable changed;
  const std::array<metal::SharedEvent, kLanes> events;
  const AwakeClock::duration bound;
  // The highest value of each event allocated.
  std::array<uint64_t, kLanes> values{};
  AwakeClock::time_point lastReport{};
  // The jobs of the command queued last, until finish() or cancel().
  std::unordered_map<uint64_t, Job> jobs;
  // Started and not reported, of any command.
  std::unordered_set<uint64_t> outstanding;
  uint64_t lastJob = 0;
  bool retired = false, raising = false;
  std::string reason;
  // Pre-built fallback reasons so retiring after a fault never heap-allocates.
  std::string startFailureReason = "an evaluation could not start";
  std::string notifyFailureReason = "an evaluation could not watch its ready event";
};

Handoff::Handoff(metal::MetalBackend &backend, AwakeClock::duration bound)
    : Handoff(
          [&] {
            std::array<metal::SharedEvent, kLanes> events;
            for (metal::SharedEvent &event : events) event = backend.newSharedEvent();
            return events;
          }(),
          bound) {}

Handoff::Handoff(std::array<metal::SharedEvent, kLanes> events, AwakeClock::duration bound)
    : state_(std::make_shared<State>(std::move(events), bound)) {}

Handoff::~Handoff() {
  try {
    cancel("the handoff ended");
  } catch (...) {
  }
}

const metal::SharedEvent &Handoff::event(uint32_t lane) const { return state_->events.at(lane); }

uint64_t Handoff::next(uint32_t lane) {
  std::lock_guard lock(state_->mutex);
  const uint64_t value = ++state_->values.at(lane);
  if (state_->retired) state_->events[lane].signal(value);
  return value;
}

void Handoff::queue(uint64_t ready, uint64_t done, const Start &start, uint32_t lane) {
  const metal::SharedEvent &event = state_->events.at(lane);
  uint64_t id = 0;
  {
    std::lock_guard lock(state_->mutex);
    id = ++state_->lastJob;
    if (state_->retired) {
      state_->jobs.emplace(id, Job{Phase::Failed});
      state_->keepRaised();
      return;
    }
    state_->jobs.emplace(id, Job{});
    state_->outstanding.insert(id);
  }
  bool started = false;
  std::string failure;
  try {
    start(event, ready, done, [state = state_, id](bool success) { State::reported(state, id, success); });
    started = true;
    event.notify(ready, [state = state_, id] { State::reached(state, id); });
    return;
  } catch (const std::exception &error) {
    try {
      failure = std::string(started ? "an evaluation could not watch its ready event: "
                                    : "an evaluation could not start: ") +
                error.what();
    } catch (...) {
    }
  } catch (...) {
  }
  std::lock_guard lock(state_->mutex);
  if (!started) state_->outstanding.erase(id);
  std::string why = failure.empty()
                        ? std::move(started ? state_->notifyFailureReason : state_->startFailureReason)
                        : std::move(failure);
  if (const auto found = state_->jobs.find(id); found != state_->jobs.end())
    state_->fail(found->second.phase, std::move(why));
  else
    state_->retire(std::move(why));
}

std::optional<Handoff::Ran> Handoff::finish() {
  State &state = *state_;
  std::unique_lock lock(state.mutex);
  const auto settled = [&] {
    bool succeeded = true;
    for (const auto &[id, job] : state.jobs) {
      if (job.phase == Phase::Failed) return true;
      succeeded &= job.phase == Phase::Succeeded;
    }
    return succeeded;
  };
  if (!state.changed.wait_until(lock, AwakeClock::now() + state.bound, settled))
    for (auto &[id, job] : state.jobs)
      if (job.phase != Phase::Succeeded)
        state.fail(job.phase, "an evaluation did not report within " + secondsText(state.bound) + " s of its command");
  std::optional<Ran> ran = Ran{};
  for (const auto &[id, job] : state.jobs) {
    if (job.phase != Phase::Succeeded) {
      ran.reset();
      break;
    }
    ran->total += job.ran;
    ran->longest = std::max(ran->longest, job.ran);
  }
  state.jobs.clear();
  return ran;
}

void Handoff::cancel(std::string reason) {
  State &state = *state_;
  std::unique_lock lock(state.mutex);
  state.retire(std::move(reason));
  state.jobs.clear();
  // Jobs may wait for a raise that was undone, as the GPU may.
  for (const auto end = AwakeClock::now() + state.bound; !state.outstanding.empty() && AwakeClock::now() < end;
       state.raise())
    state.changed.wait_until(lock, std::min(end, AwakeClock::now() + kRaiseInterval),
                             [&] { return state.outstanding.empty(); });
}

void Handoff::retire(std::string reason) {
  std::lock_guard lock(state_->mutex);
  state_->retire(std::move(reason));
}

bool Handoff::retired() const {
  std::lock_guard lock(state_->mutex);
  return state_->retired;
}

bool Handoff::idle() const {
  std::lock_guard lock(state_->mutex);
  return state_->outstanding.empty();
}

std::string Handoff::reason() const {
  std::lock_guard lock(state_->mutex);
  return state_->reason;
}

} // namespace splash::ane
