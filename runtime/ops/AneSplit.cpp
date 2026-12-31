#include "ops/AneSplit.hpp"

#include "StderrLine.hpp"
#include "Supervision.hpp"

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <stdexcept>
#include <utility>

namespace splash::ops {
namespace {

// How long an ANE evaluation may run once released. Metal fails a command buffer whose event wait stays unmet for
// supervision::kGpuWaitLimit and, once two failed so, ignores the queue's later commands.
constexpr auto kHandoffBound = std::chrono::seconds(2);
static_assert(kHandoffBound < supervision::kGpuWaitLimit);
// For unloading a program on the idle release or loading it again, while the engine's loop waits.
constexpr auto kReloadLimit = std::chrono::seconds(10);

} // namespace

AneSplit::AneSplit(metal::MetalBackend &backend, std::string_view work, std::string_view alone)
    : backend_(backend), handoff_(std::in_place, backend, kHandoffBound), work_(work), alone_(alone) {}

AneSplit::~AneSplit() = default;

bool AneSplit::splits(uint32_t rows) const {
  return rows >= minimumRows() && rows <= mostRows() && !gaveBack_ && !handoff_->retired() && !pause_.paused();
}

void AneSplit::startKeepingAwake() noexcept {
  try {
    awake_.emplace(backend_);
  } catch (const std::exception &error) {
    logWarning("The Neural Engine may sleep between prompts, which costs the next one its wake-up: ", error.what());
  }
}

std::optional<AwakeClock::duration> AneSplit::keepAwake() noexcept {
  if (!awake_ || released_ || gaveBack_ || handoff_->retired()) return std::nullopt;
  return awake_->keep();
}

void AneSplit::setBreaker(ane_ffn::Breaker breaker, AwakeClock::duration pause) noexcept {
  breaker_ = std::move(breaker);
  pause_ = ane_ffn::Pause(pause);
}

bool AneSplit::restart() {
  // A command committed but never finished failed on the GPU, and its evaluations with it.
  if (std::exchange(unfinished_, false)) {
    handoff_->cancel("a command it split did not finish");
    warnStopped();
  }
  jobs_.clear();
  layersAdded_ = 0;
  return !handoff_->retired();
}

metal::CommandTicket AneSplit::commit(const metal::CommandGraph &graph, metal::CommandCompletion completion) {
  requireJoined();
  for (const std::unique_ptr<ane::Program> &program : programs_)
    if (const auto queued = std::ranges::count(jobs_, program.get(), &Job::program); queued > kMostInFlight)
      throw std::logic_error("ANE " + work_ + " command queues " + std::to_string(queued) +
                             " evaluations, more than the Neural Engine holds in flight");
  const std::vector<Job> jobs = std::exchange(jobs_, {});
  unfinished_ = !jobs.empty();
  committedLayers_ = jobs.empty() ? 0 : layersAdded_;
  committedEvaluations_ = static_cast<uint32_t>(jobs.size());
  committedRows_ = 0;
  for (const Job &job : jobs) committedRows_ += job.rows;
  if (committedLayers_) committedRows_ /= committedLayers_;
  const auto cancel = [&](const std::string &reason) {
    if (!std::exchange(unfinished_, false)) return;
    handoff_->cancel(reason);
    warnStopped();
  };
  metal::CommandTicket ticket;
  try {
    ticket = backend_.submitCommandAsync(graph.command(), std::move(completion));
  } catch (const std::exception &error) {
    cancel(std::string("its Metal command was not submitted: ") + error.what());
    throw;
  } catch (...) {
    cancel("its Metal command was not submitted");
    throw;
  }
  // After the submission, so that the GPU's first work overlaps the Neural Engine's power-on after an idle.
  for (const Job &job : jobs)
    handoff_->queue(
        job.ready, job.done,
        [&](const metal::SharedEvent &event, uint64_t wait, uint64_t signal, ane::Handoff::Report report) {
          job.program->enqueue(job.binding, event, wait, signal, std::move(report));
        },
        job.lane);
  if (awake_ && !jobs.empty()) awake_->worked();
  return ticket;
}

bool AneSplit::finish(const metal::CommandTiming &timing) {
  const std::optional<ane::Handoff::Ran> ran = completed();
  if (!ran) {
    warnStopped();
    return false;
  }
  std::string losing;
  ane_ffn::Seconds command;
  if (committedLayers_) {
    const double milliseconds = std::chrono::duration<double, std::milli>(ran->total).count();
    ++served_.commands;
    served_.evaluations += committedEvaluations_;
    served_.milliseconds += milliseconds;
    const bool pipelined = committedEvaluations_ > committedLayers_;
    losing = breaker_.judge(committedRows_, committedLayers_, pipelined, milliseconds);
    command = {timing.bufferSeconds, std::chrono::duration<double>(ran->longest).count(),
               breaker_.alone(committedRows_, committedLayers_, true).value_or(0.0) / 1000.0 /
                   std::max<size_t>(timing.bufferSeconds.size(), 1)};
    std::ranges::sort(command.buffers);
  }
  const double median = 1000.0 * ane_ffn::median(command);
  if (const std::optional<ane_ffn::Late> late = ane_ffn::late(command))
    logWarning("Neural Engine ", work_, " split: a buffer of a command took ", std::fixed, std::setprecision(2),
               command.buffers.back(), " s against a median of ", std::setprecision(1), median, " ms; the ",
               *late == ane_ffn::Late::NeuralEngine ? "Neural Engine was late" : "GPU was late",
               " (the longest evaluation took ", 1000.0 * command.evaluation, " ms).");
  if (losing.empty() && ane_ffn::shared(command))
    logWarning("Neural Engine ", work_, " split: a command's median buffer took ", std::fixed, std::setprecision(1),
               median, " ms against ", 1000.0 * command.alone,
               " ms on the GPU alone; the GPU was busy with another process's work.");
  const AwakeClock::time_point now = AwakeClock::now();
  const ane_ffn::Pause::Verdict verdict = pause_.finished(now, committedLayers_ != 0, !losing.empty());
  if (verdict == ane_ffn::Pause::Verdict::Paused)
    logWarning("Neural Engine ", work_, " split paused (", losing, "); the GPU runs ", alone_, " alone for ",
               std::chrono::duration_cast<std::chrono::minutes>(pause_.until() - now).count(),
               " min, then the split tries again.");
  if (verdict == ane_ffn::Pause::Verdict::Stopped) {
    handoff_->retire(std::move(losing));
    warnStopped();
  }
  return true;
}

std::optional<ane::Handoff::Ran> AneSplit::completed() {
  unfinished_ = false;
  std::optional<ane::Handoff::Ran> ran = handoff_->finish();
  if (std::exchange(*static_cast<uint32_t *>(status_.contents()), 0u) && ran) {
    handoff_->retire("the Neural Engine's output or its scales were not finite");
    ran.reset();
  }
  return ran;
}

void AneSplit::requireBetweenCommands(std::string_view what) const {
  if (unfinished_ || !jobs_.empty())
    throw std::logic_error("ANE " + work_ + " split " + std::string(what) + " while a command it encoded is unfinished");
}

bool AneSplit::unloadPrograms() noexcept {
  std::string failure = "an unknown exception";
  try {
    for (const std::unique_ptr<ane::Program> &program : programs_) program->unload({kReloadLimit, {}});
    return true;
  } catch (const std::exception &error) {
    failure = error.what();
  } catch (...) {
  }
  handoff_->retire("its program did not unload: " + failure);
  warnStopped();
  return false;
}

bool AneSplit::loadPrograms() noexcept {
  std::string failure = "an unknown exception";
  try {
    for (const std::unique_ptr<ane::Program> &program : programs_) program->load({kReloadLimit, {}});
    return true;
  } catch (const std::exception &error) {
    failure = error.what();
  } catch (...) {
  }
  handoff_->retire("its program did not load again: " + failure);
  warnStopped();
  return false;
}

bool AneSplit::release() {
  requireBetweenCommands("released");
  if (released_ || gaveBack_ || (handoff_->retired() && !handoff_->idle())) return false;
  if (!unloadPrograms()) return false;
  released_ = true;
  logLine("Neural Engine ", work_, " program unloaded while idle");
  return true;
}

void AneSplit::restore() noexcept {
  if (!released_ || handoff_->retired()) return;
  released_ = false;
  const auto start = AwakeClock::now();
  if (loadPrograms())
    logLine("Neural Engine ", work_, " program reloaded in ", std::fixed, std::setprecision(2),
            millisecondsSince(start) / 1000.0, " s");
}

uint64_t AneSplit::giveBack() {
  requireBetweenCommands("gives its memory back");
  if (!canGiveBack()) return 0;
  // A program that does not unload stops the split, whose memory is then as free as another's.
  if (!released_) static_cast<void>(unloadPrograms());
  released_ = false;
  freeElastic();
  allocatedBytes_ -= elasticBytes_;
  gaveBack_ = true;
  return elasticBytes_;
}

metal::AllocationResult AneSplit::takeBack(const metal::AllocationAdmission &admit) {
  if (!gaveBack_ || handoff_->retired()) return {};
  const auto start = AwakeClock::now();
  try {
    const metal::AllocationResult result = admit(elasticBytes_, [this] {
      try {
        allocateElastic();
      } catch (...) {
        freeElastic();
        throw;
      }
    });
    if (!result) return result;
  } catch (const std::exception &error) {
    handoff_->retire(std::string("its memory was not allocated again: ") + error.what());
    warnStopped();
    return {};
  }
  allocatedBytes_ += elasticBytes_;
  gaveBack_ = false;
  if (loadPrograms())
    logLine("Neural Engine ", work_, " split takes prompts again, set up in ", std::fixed, std::setprecision(2),
            millisecondsSince(start) / 1000.0, " s");
  return {};
}

void AneSplit::warnStopped() {
  if (std::exchange(warned_, true)) return;
  logWarning("Neural Engine ", work_, " split stopped (", handoff_->reason(), "); the GPU runs ", alone_,
             " alone until the engine restarts.");
}

} // namespace splash::ops
