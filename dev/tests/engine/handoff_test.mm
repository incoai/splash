// ane::Handoff between Metal commands and an agent the CPU plays: whatever the agent does, a command completes within
// the bound and the backend stays healthy.
#include "AwakeClock.hpp"
#include "TestBuffers.hpp"
#include "TestChecks.hpp"
#include "ane/Handoff.hpp"
#include "metal/MetalBackend.hpp"

#import <Metal/Metal.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <future>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace splash;
using metal::Command;
using metal::ComputeDispatch;
using metal::EventStep;
using metal::MetalBackend;
using metal::MetalBuffer;
using metal::SharedEvent;
using test::require;

constexpr auto kBound = std::chrono::milliseconds(100);
// GPU work, notifications and validation's overhead past the bound.
constexpr auto kSlack = std::chrono::milliseconds(250);
// A command that still waits fails the test well before Metal fails its buffer (5 s).
constexpr double kCommandTimeoutSeconds = 1.0;
constexpr uint32_t kLayers = 8;

double milliseconds(AwakeClock::duration duration) {
  return std::chrono::duration<double, std::milli>(duration).count();
}

uint64_t reached(const SharedEvent &event) {
  return [(__bridge id<MTLSharedEvent>)event.nativeHandle() signaledValue];
}

bool awaitValue(const SharedEvent &event, uint64_t value, std::chrono::milliseconds limit) {
  auto reachedValue = std::make_shared<std::promise<void>>();
  std::future<void> future = reachedValue->get_future();
  event.notify(value, [reachedValue] { reachedValue->set_value(); });
  return future.wait_for(limit) == std::future_status::ready;
}

// Of the faulty job: Late runs three bounds late, and Twice reports success, then failure.
enum class Behaviour { Succeed, FailBeforeReady, FailAfterReady, ThrowAtStart, Never, Late, Twice };

const char *name(Behaviour behaviour) {
  switch (behaviour) {
  case Behaviour::Succeed: return "an agent that succeeds";
  case Behaviour::FailBeforeReady: return "a failure before the ready";
  case Behaviour::FailAfterReady: return "a failure after the ready";
  case Behaviour::ThrowAtStart: return "a start that throws";
  case Behaviour::Never: return "a job never run";
  case Behaviour::Late: return "a job run late";
  case Behaviour::Twice: return "a report twice";
  }
  return "";
}

// Runs its jobs in order as the Neural Engine does, each for `pace` once its ready is reached; job `faulty` takes
// `behaviour`. Layer k adds one to word 0 of `markers` before its ready and sets word 1 + k after its wait.
class Agent final {
public:
  Agent(Behaviour behaviour, uint32_t faulty, const MetalBuffer &markers,
        std::chrono::milliseconds pace = std::chrono::milliseconds(0))
      : behaviour_(behaviour), faulty_(faulty), pace_(pace),
        markers_(static_cast<volatile uint32_t *>(markers.contents())), thread_([this] { run(); }) {}
  ~Agent() {
    {
      std::lock_guard lock(mutex_);
      stopping_ = true;
    }
    changed_.notify_all();
    thread_.join();
  }

  [[nodiscard]] ane::Handoff::Start start() {
    return [this](const SharedEvent &ready, uint64_t wait, const SharedEvent &done, uint64_t signal,
                  ane::Handoff::Report report) {
      std::unique_lock lock(mutex_);
      const uint32_t index = started_++;
      if (index == faulty_ && behaviour_ == Behaviour::ThrowAtStart)
        throw std::runtime_error("the agent takes no job " + std::to_string(index));
      if (index == faulty_ && behaviour_ == Behaviour::FailBeforeReady) {
        lock.unlock();
        report(false);
        return;
      }
      jobs_.push_back({index, ready, done, wait, signal, std::move(report)});
      changed_.notify_all();
    };
  }
  [[nodiscard]] uint32_t started() const {
    std::lock_guard lock(mutex_);
    return started_;
  }
  [[nodiscard]] uint32_t reported() const { return reported_; }
  // Whether the GPU had done each job's work before its ready, and not passed its wait, when the agent saw the ready.
  [[nodiscard]] bool ordered(uint32_t count) const {
    std::lock_guard lock(mutex_);
    for (const Seen &seen : seen_)
      if (seen.index < count && (seen.before != seen.index % kLayers + 1 || seen.passed)) return false;
    return true;
  }
  // Whether the GPU had passed none of the waits of the jobs it ran when the agent saw their readies.
  [[nodiscard]] bool waited() const {
    std::lock_guard lock(mutex_);
    return std::ranges::none_of(seen_, &Seen::passed);
  }

private:
  struct Job {
    uint32_t index;
    SharedEvent ready, done;
    uint64_t wait, signal;
    ane::Handoff::Report report;
  };
  struct Seen {
    uint32_t index, before;
    bool passed;
  };

  void run() {
    for (;;) {
      Job job;
      {
        std::unique_lock lock(mutex_);
        changed_.wait(lock, [&] { return stopping_ || !jobs_.empty(); });
        if (jobs_.empty()) return;
        job = std::move(jobs_.front());
        jobs_.pop_front();
      }
      if (!awaitValue(job.ready, job.wait, std::chrono::seconds(5))) continue;
      const uint32_t layer = job.index % kLayers;
      {
        std::lock_guard lock(mutex_);
        seen_.push_back({job.index, markers_[0], markers_[1 + layer] != 0});
      }
      if (job.index == faulty_) {
        switch (behaviour_) {
        case Behaviour::FailAfterReady:
          report(job, false);
          continue;
        case Behaviour::Never: continue;
        case Behaviour::Late: std::this_thread::sleep_for(3 * kBound); break;
        case Behaviour::Twice:
          job.done.signal(job.signal);
          report(job, true);
          report(job, false);
          continue;
        default: break;
        }
      }
      std::this_thread::sleep_for(pace_);
      job.done.signal(job.signal);
      report(job, true);
    }
  }
  // Counts the report first: the handoff may return from a wait for it at once.
  void report(Job &job, bool success) {
    ++reported_;
    job.report(success);
  }

  const Behaviour behaviour_;
  const uint32_t faulty_;
  const std::chrono::milliseconds pace_;
  volatile uint32_t *const markers_;
  mutable std::mutex mutex_;
  std::condition_variable changed_;
  std::deque<Job> jobs_;
  std::vector<Seen> seen_;
  uint32_t started_ = 0;
  std::atomic<uint32_t> reported_{0};
  bool stopping_ = false;
  std::thread thread_;
};

ComputeDispatch addition(const MetalBuffer &buffer, const uint32_t &count, const uint32_t &increment) {
  return {"test_add_u32", {{0, buffer}}, {{1, &count, sizeof(count)}, {2, &increment, sizeof(increment)}},
          {1, 1, 1}, {1, 1, 1}};
}

// A command of kLayers layers: each works, signals its ready, works, waits for its done and sets its marker.
struct Layers {
  Layers(MetalBackend &backend, const MetalBuffer &markers) {
    for (uint32_t layer = 0; layer < kLayers; ++layer) {
      words.push_back(backend.view(markers, 4 * (1 + layer), 4));
    }
    counter = backend.view(markers, 0, 4);
    scratch = backend.view(markers, 4 * (1 + kLayers), 4);
  }
  // Runs one command; the milliseconds it took to complete once committed. With `ahead` each layer signals its ready
  // before the wait for the layer before it, as the FFN split's two steps do (AneFfn::add).
  double run(MetalBackend &backend, ane::Handoff &handoff, const ane::Handoff::Start &start, bool ahead = false) {
    std::vector<ComputeDispatch> dispatches;
    std::vector<EventStep> events;
    const auto finish = [&](uint32_t layer, uint64_t done) {
      events.push_back({dispatches.size(), handoff.done(), done, EventStep::Kind::Wait});
      dispatches.push_back(addition(words[layer], kOne, kOne));
    };
    uint64_t before = 0;
    for (uint32_t layer = 0; layer < kLayers; ++layer) {
      const uint64_t ready = handoff.next(), done = handoff.next();
      dispatches.push_back(addition(counter, kOne, kOne));
      events.push_back({dispatches.size(), handoff.ready(), ready, EventStep::Kind::Signal});
      if (ahead && layer) finish(layer - 1, before);
      dispatches.push_back(addition(scratch, kOne, kOne));
      if (!ahead || layer + 1 == kLayers) finish(layer, done);
      before = done;
      handoff.queue(ready, done, start);
    }
    const auto committed = AwakeClock::now();
    static_cast<void>(backend.submitCommandAsync(Command{dispatches, events}).wait());
    return milliseconds(AwakeClock::now() - committed);
  }

  static constexpr uint32_t kOne = 1;
  MetalBuffer counter, scratch;
  std::vector<MetalBuffer> words;
};

MetalBuffer zeroed(MetalBackend &backend) {
  MetalBuffer buffer = test::sharedBuffer(backend, 4 * (2 + kLayers));
  std::memset(buffer.contents(), 0, buffer.sizeBytes());
  return buffer;
}

// Two commands on one handoff, the agent's `behaviour` at job `faulty` of the first.
void behaves(MetalBackend &backend, Behaviour behaviour, uint32_t faulty) {
  const std::string label = std::string(name(behaviour)) + " at job " + std::to_string(faulty);
  const bool fails = behaviour != Behaviour::Succeed && behaviour != Behaviour::Twice;
  ane::Handoff handoff(backend, kBound);
  const MetalBuffer markers = zeroed(backend);
  Agent agent(behaviour, faulty, markers);
  Layers layers(backend, markers);
  const double first = layers.run(backend, handoff, agent.start());
  require(first < milliseconds(kBound + kSlack),
          label + ": the command took " + std::to_string(first) + " ms, past the bound");
  require(backend.healthy(), label + ": the backend is unhealthy: " + backend.unhealthyReason());
  require(handoff.finish().has_value() == !fails, label + ": finish() reported " + (fails ? "success" : "failure"));
  require(handoff.retired() == fails && handoff.reason().empty() == !fails,
          label + ": retired " + std::to_string(handoff.retired()) + " for " + handoff.reason());
  // A failure as the jobs start releases every wait before the GPU runs.
  const bool atStart = behaviour == Behaviour::FailBeforeReady || behaviour == Behaviour::ThrowAtStart;
  require(agent.ordered(!fails ? kLayers : atStart ? 0 : faulty),
          label + ": the GPU passed a wait before the agent saw its ready");

  // The agent's jobs as before, or none once the handoff stopped.
  const std::string reason = handoff.reason();
  std::memset(markers.contents(), 0, markers.sizeBytes());
  const uint32_t started = agent.started();
  const double second = layers.run(backend, handoff, agent.start());
  require(second < milliseconds(kBound + kSlack), label + ": the next command took " + std::to_string(second) + " ms");
  require(handoff.finish().has_value() == !fails, label + ": the next command's finish() changed");
  require(handoff.retired() == fails && handoff.reason() == reason, label + ": the handoff's state changed");
  require(agent.started() == started + (fails ? 0 : kLayers),
          label + ": the agent started " + std::to_string(agent.started() - started) + " jobs of the next command");
  require(fails || agent.ordered(2 * kLayers), label + ": the next command passed a wait before its ready");
  require(backend.healthy(), label + ": the next command left the backend unhealthy");
}

// finish() times a job from the notice of its ready to its report, the notice's delay not counted.
void times(MetalBackend &backend) {
  constexpr auto kPace = std::chrono::milliseconds(20), kNotice = std::chrono::milliseconds(5);
  ane::Handoff handoff(backend, kBound);
  const MetalBuffer markers = zeroed(backend);
  Agent agent(Behaviour::Succeed, kLayers, markers, kPace);
  Layers layers(backend, markers);
  const double command = layers.run(backend, handoff, agent.start());
  const std::optional<ane::Handoff::Ran> ran = handoff.finish();
  require(ran && milliseconds(ran->total) >= kLayers * milliseconds(kPace - kNotice) &&
              milliseconds(ran->total) <= command + milliseconds(kNotice) &&
              milliseconds(ran->longest) >= milliseconds(kPace - kNotice) && ran->longest <= ran->total,
          "finish() reported " +
              (ran ? std::to_string(milliseconds(ran->total)) + " ms, " + std::to_string(milliseconds(ran->longest)) +
                         " ms the longest job"
                   : std::string("a failure")) +
              " for 8 jobs of " + std::to_string(kPace.count()) + " ms in a command of " + std::to_string(command) +
              " ms");
  // Of two jobs ready at once, one a lane, the second's wait behind the first is in no time.
  ane::Handoff concurrent(backend, kBound);
  Agent one(Behaviour::Succeed, kLayers, markers, kPace);
  const auto start = AwakeClock::now();
  const uint64_t ready = concurrent.next(), done = concurrent.next();
  concurrent.ready().signal(ready);
  concurrent.queue(ready, done, one.start());
  const std::optional<ane::Handoff::Ran> both = concurrent.finish();
  require(both && both->total <= AwakeClock::now() - start, "finish() counted a job's wait behind the other lane's");
  std::cout << "PASS finish() reports the agent's time over a command's jobs\n";
}

// Jobs handed over while the agent runs the one before: the GPU passes no job's wait before it is done, which on one
// event for both it would at the next job's ready, and a job's time leaves out its wait for the one before.
void ahead(MetalBackend &backend) {
  constexpr auto kPace = std::chrono::milliseconds(40), kNotice = std::chrono::milliseconds(20);
  ane::Handoff handoff(backend, kBound);
  const MetalBuffer markers = zeroed(backend);
  Agent agent(Behaviour::Succeed, kLayers, markers, kPace);
  Layers layers(backend, markers);
  const double command = layers.run(backend, handoff, agent.start(), true);
  const std::optional<ane::Handoff::Ran> ran = handoff.finish();
  require(ran && agent.waited() && agent.reported() == kLayers,
          "the GPU passed the wait for a job before it was done, as the next was handed over");
  require(milliseconds(ran->total) >= kLayers * milliseconds(kPace - kNotice) &&
              milliseconds(ran->total) <= command + milliseconds(kNotice) &&
              milliseconds(ran->longest) <= milliseconds(kPace + kNotice),
          "finish() reported " + std::to_string(milliseconds(ran->total)) + " ms, " +
              std::to_string(milliseconds(ran->longest)) + " ms the longest, for 8 jobs of 40 ms handed over ahead");
  std::cout << "PASS jobs handed over ahead run in turn, their waits kept, their times their own\n";
}

// cancel() and the destructor wait at most a bound, and a report after the handoff is gone does nothing.
void cancels(MetalBackend &backend) {
  const MetalBuffer markers = zeroed(backend);
  const auto queued = [&](ane::Handoff &handoff, Agent &agent) {
    for (uint32_t job = 0; job < kLayers; ++job) {
      const uint64_t ready = handoff.next(), done = handoff.next();
      handoff.queue(ready, done, agent.start());
    }
  };
  {
    ane::Handoff handoff(backend, kBound);
    Agent agent(Behaviour::Succeed, kLayers, markers);
    queued(handoff, agent);
    const auto start = AwakeClock::now();
    handoff.cancel("the command was not committed");
    const double elapsed = milliseconds(AwakeClock::now() - start);
    require(agent.reported() == kLayers && elapsed < milliseconds(kBound),
            "cancel() returned in " + std::to_string(elapsed) + " ms with " + std::to_string(agent.reported()) +
                " of 8 reports");
    require(handoff.retired() && handoff.reason() == "the command was not committed",
            "cancel() did not stop the handoff");
    const uint64_t ready = handoff.next(), done = handoff.next();
    handoff.queue(ready, done, agent.start());
    require(!handoff.finish() && agent.started() == kLayers && reached(handoff.ready()) >= done && reached(handoff.done()) >= done,
            "a job queued after cancel() started or was not released");
  }
  {
    ane::Handoff handoff(backend, kBound);
    Agent agent(Behaviour::Never, 3, markers);
    queued(handoff, agent);
    const auto start = AwakeClock::now();
    handoff.cancel("the command was not committed");
    const double elapsed = milliseconds(AwakeClock::now() - start);
    require(elapsed >= 0.9 * milliseconds(kBound) && elapsed < milliseconds(kBound + kSlack),
            "cancel() of a job never reported returned in " + std::to_string(elapsed) + " ms");
  }
  for (const Behaviour behaviour : {Behaviour::Never, Behaviour::Late}) {
    Agent agent(behaviour, 0, markers);
    double elapsed = 0.0;
    {
      auto handoff = std::make_unique<ane::Handoff>(backend, kBound);
      queued(*handoff, agent);
      const auto start = AwakeClock::now();
      handoff.reset();
      elapsed = milliseconds(AwakeClock::now() - start);
    }
    require(elapsed < milliseconds(kBound + kSlack),
            std::string("the destructor waiting on ") + name(behaviour) + " returned in " + std::to_string(elapsed) +
                " ms");
    // The late job reports after the handoff is gone.
    std::this_thread::sleep_for(4 * kBound);
  }
  std::cout << "PASS cancel() and the destructor return within the bound\n";
}

// giveUp() of a command whose jobs the GPU got through three of: the agent runs the five it holds at once, their done()
// passes only then, finish() finds them all run, and the handoff goes on. A job never reported costs one bound and
// stops it.
void givesUp(MetalBackend &backend) {
  constexpr uint32_t kReached = 3;
  constexpr auto kPace = std::chrono::milliseconds(5);
  const MetalBuffer markers = zeroed(backend);
  for (const Behaviour behaviour : {Behaviour::Succeed, Behaviour::Never}) {
    ane::Handoff handoff(backend, kBound);
    Agent agent(behaviour, 5, markers, kPace);
    for (uint32_t command = 0; command < 2; ++command) {
      std::vector<std::pair<uint64_t, uint64_t>> jobs;
      for (uint32_t job = 0; job < kLayers; ++job) {
        const uint64_t ready = handoff.next();
        jobs.emplace_back(ready, handoff.next());
        handoff.queue(jobs.back().first, jobs.back().second, agent.start());
      }
      handoff.ready().signal(jobs[kReached - 1].first);
      require(awaitValue(handoff.done(), jobs[kReached - 1].second, std::chrono::seconds(2)), "a job did not run");
      std::this_thread::sleep_for(2 * kPace);
      require(reached(handoff.done()) == jobs[kReached - 1].second, "a job ran before its ready");
      const auto start = AwakeClock::now();
      handoff.giveUp();
      const double elapsed = milliseconds(AwakeClock::now() - start);
      require(reached(handoff.done()) >= jobs.back().second, "giveUp() left a wait of the GPU unmet");
      const bool ran = handoff.finish().has_value();
      if (behaviour == Behaviour::Succeed) {
        require(agent.reported() == (command + 1) * kLayers && elapsed >= (kLayers - kReached) * milliseconds(kPace) &&
                    elapsed < milliseconds(kBound),
                "giveUp() returned in " + std::to_string(elapsed) + " ms with " + std::to_string(agent.reported()) + " reports");
        require(ran && !handoff.retired(), "giveUp() stopped the handoff");
      } else {
        require(elapsed < milliseconds(kBound + kSlack), "giveUp() waited " + std::to_string(elapsed) + " ms for a job never run");
        require(!ran && handoff.retired(), "a job never run after giveUp() did not stop the handoff");
        break;
      }
    }
  }
  std::cout << "PASS giveUp() runs what the agent holds and lets the GPU's waits pass\n";
}

// The handoff relies on it: a signal below the event's value leaves it, and a wait on a passed value completes.
void eventsNeverDecrease(MetalBackend &backend) {
  const SharedEvent event = backend.newSharedEvent();
  event.signal(10);
  event.signal(5);
  require(reached(event) == 10, "a CPU signal below the event's value moved it to " + std::to_string(reached(event)));
  const MetalBuffer word = zeroed(backend);
  const uint32_t one = 1;
  const ComputeDispatch add = addition(word, one, one);
  const std::vector<EventStep> below{{1, event, 7, EventStep::Kind::Signal}};
  static_cast<void>(backend.submitCommandAsync(Command{{&add, 1}, below}).wait());
  require(reached(event) == 10, "a GPU signal below the event's value moved it to " + std::to_string(reached(event)));
  const std::vector<EventStep> passed{{0, event, 3, EventStep::Kind::Wait}};
  const auto start = AwakeClock::now();
  static_cast<void>(backend.submitCommandAsync(Command{{&add, 1}, passed}).wait());
  require(milliseconds(AwakeClock::now() - start) < 1000.0 && *static_cast<uint32_t *>(word.contents()) == 2,
          "a GPU wait on a value the event passed did not complete at once");
  require(backend.healthy(), "the event checks left the backend unhealthy");
  std::cout << "PASS a shared event never decreases\n";
}

} // namespace

int main(int argc, const char *argv[]) {
  @autoreleasepool {
    if (argc != 2) {
      std::cerr << "usage: handoff METALLIB\n";
      return 2;
    }
    try {
      MetalBackend backend(argv[1], metal::kResidencyKeepAliveSeconds, kCommandTimeoutSeconds);
      eventsNeverDecrease(backend);
      for (const Behaviour behaviour :
           {Behaviour::Succeed, Behaviour::FailBeforeReady, Behaviour::FailAfterReady, Behaviour::ThrowAtStart,
            Behaviour::Never, Behaviour::Late, Behaviour::Twice}) {
        for (const uint32_t faulty : {0u, 3u, kLayers - 1})
          behaves(backend, behaviour, faulty);
        std::cout << "PASS " << name(behaviour) << " at jobs 0, 3 and 7 of 8\n";
      }
      times(backend);
      ahead(backend);
      cancels(backend);
      givesUp(backend);
    } catch (const std::exception &error) {
      std::cout << "FAIL " << error.what() << '\n';
      return 1;
    }
    std::cout << "handoff: all checks passed\n";
  }
  return 0;
}
