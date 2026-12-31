#pragma once

// The engine's one pool of SSD readers. A batch that runs now goes ahead of every background batch, which starts tasks
// only while none runs now. A task that throws is tried once more. A task must own nothing that owns the readers.

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace splash::model {

// An SSD reads small pieces at full speed only with many reads in flight.
inline constexpr unsigned kSsdReaders = 32;

class SsdReaders final {
public:
  using Task = std::function<void(size_t index)>;
  struct Tally final {
    uint64_t retries = 0, failures = 0;
  };

  class Batch final {
  public:
    // Tasks [0, taken()) ran once each, every task after finish().
    [[nodiscard]] size_t taken() const noexcept { return limit_.load(std::memory_order_acquire); }
    // After its last try.
    [[nodiscard]] bool ended(size_t index) const noexcept { return ends_[index].load(std::memory_order_acquire); }
    // Until it ended, for a task that a reader took.
    void wait(size_t index) const noexcept { ends_[index].wait(false, std::memory_order_acquire); }
    // Failed twice; call once it ended.
    [[nodiscard]] bool failed(size_t index) const;
    [[nodiscard]] std::exception_ptr failure() const;
    [[nodiscard]] Tally tally() const;

  private:
    friend class SsdReaders;
    Batch(size_t count, Task task, unsigned readers, std::function<void(const Batch &)> ended, bool idle = false)
        : count_(count), task_(std::move(task)), readers_(readers), idle_(idle), ended_(std::move(ended)),
          ends_(std::make_unique<std::atomic<bool>[]>(count)), limit_(count) {}
    bool claim(size_t &index) noexcept;
    void end(size_t index, std::exception_ptr failure);
    [[nodiscard]] size_t left() const noexcept {
      const size_t next = next_.load(std::memory_order_acquire), limit = limit_.load(std::memory_order_acquire);
      return next < limit ? limit - next : 0;
    }
    [[nodiscard]] bool exhausted() const noexcept { return !left(); }
    void wait();

    const size_t count_;
    const Task task_;
    // The most background readers at once, and those on it now (under SsdReaders::mutex_).
    const unsigned readers_;
    const bool idle_;
    unsigned working_ = 0;
    // Runs on the thread that ended the last task, when every task ran; endedReturned_ is under mutex_.
    const std::function<void(const Batch &)> ended_;
    bool endedReturned_ = false;
    const std::unique_ptr<std::atomic<bool>[]> ends_;
    std::atomic<size_t> next_{0}, done_{0};
    // count_, or the tasks taken before stop().
    std::atomic<size_t> limit_;
    std::atomic<uint64_t> retries_{0};
    std::atomic<bool> hasFailures_{false};
    mutable std::mutex mutex_;
    std::condition_variable changed_;
    std::vector<std::pair<size_t, std::exception_ptr>> failures_;
  };

  explicit SsdReaders(unsigned readers);
  // Every background batch must be stopped or finished before.
  ~SsdReaders();
  SsdReaders(const SsdReaders &) = delete;
  SsdReaders &operator=(const SsdReaders &) = delete;

  // Runs task(i) for every i below count now; throws the first failure once every task ended.
  void run(size_t count, const Task &task, Tally *tally = nullptr);
  // As run(), but the failures stay the batch's (Batch::failed).
  [[nodiscard]] std::shared_ptr<Batch> runBatch(size_t count, Task task);
  // In the background, in order, on at most `readers` readers, `idle` ones last; `ended` runs on the thread that ends
  // the last task, and never when the batch was stopped before every task was taken.
  [[nodiscard]] std::shared_ptr<Batch> start(size_t count, Task task, unsigned readers,
                                             std::function<void(const Batch &)> ended = {}, bool idle = false);
  // Leaves the rest unread; returns once the taken tasks ended.
  void stop(Batch &batch);
  // As stop(), but returns at once, while taken tasks may still run (Batch::ended).
  void halt(Batch &batch);
  // Runs the remaining tasks now; returns once all ended and `ended` returned.
  void finish(Batch &batch);

  [[nodiscard]] unsigned readers() const noexcept { return static_cast<unsigned>(threads_.size()); }
  // Whether a batch runs now, for writes to the same drive to yield to. It shares only the count, so it may outlive the
  // readers.
  [[nodiscard]] std::function<bool()> criticalBusyProbe() const {
    return [running = running_] { return running->load(std::memory_order_acquire) != 0; };
  }

private:
  void readerLoop();
  // Until no task is left or, in the background, until a batch runs now.
  void work(const std::shared_ptr<Batch> &batch, bool background);
  void runNow(const std::shared_ptr<Batch> &batch);
  void attempt(Batch &batch, size_t index);
  void wakeReaders(size_t count);

  std::mutex mutex_;
  std::condition_variable wake_;
  std::deque<std::shared_ptr<Batch>> now_, background_;
  // Batches running now, shared with criticalBusyProbe().
  const std::shared_ptr<std::atomic<unsigned>> running_ = std::make_shared<std::atomic<unsigned>>(0);
  bool stopping_ = false;
  std::vector<std::thread> threads_;
};

} // namespace splash::model
