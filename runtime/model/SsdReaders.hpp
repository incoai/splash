#pragma once

// The engine's one pool of SSD readers, which RuntimeResources owns: the
// stores of the weights that stay in their source files and are read as
// steps need them (model::ExpertStore, model::SparseRowStore) read on them,
// and so does whatever else reads the SSD for a step. Batches of tasks, each
// reading into memory of its own.
//
// A batch either runs now (run, runBatch, finish), on the calling thread and every
// reader, ahead of every background batch, because a step waits for it; or
// in the background (start), on at most the readers it was given, and only
// while no batch runs now, so a read ahead never delays a step's reads.
// A reader takes the oldest background batch with room for it. While a
// batch runs now, writes to the drive hold back (criticalBusyProbe). The store
// that started a background batch ends it: finish() runs the rest of it
// now, and stop() leaves the rest unread and returns once the tasks readers
// took ended, the batch's first taken() tasks; halt() leaves the rest unread
// at once, and its taken tasks end on their own (Batch::ended).
//
// A task that throws is tried once more, for a transient I/O error; a second
// failure is the task's. A batch run() runs throws its first failure once
// every task ended; one runBatch() runs, and a background batch, keep their
// failures for their store (failed), which decides what a failure fails: a
// read ahead of what no step routed is no failure.
//
// Threads: any thread runs, starts, stops and finishes batches; a batch's
// tasks run on the readers and on the threads that run it now, each once.
// A store stops or finishes its background batches before the memory they
// read into goes, and the readers before they go. A batch, and what its
// tasks hold, may go on a reader that holds the readers' lock, so a task
// owns nothing that owns the readers.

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

// The engine's readers: an SSD reads small pieces at full speed only with
// many in flight (random 4 KiB pieces: 230K a second from thirty-two
// threads on an M5 Pro, 168K from sixteen).
inline constexpr unsigned kSsdReaders = 32;

class SsdReaders final {
public:
  using Task = std::function<void(size_t index)>;
  // A batch's tasks tried again after a failure, and those that failed again.
  struct Tally final {
    uint64_t retries = 0, failures = 0;
  };

  class Batch final {
  public:
    // The tasks readers took before stop(): [0, taken()) ran, each once;
    // after finish(), every task.
    [[nodiscard]] size_t taken() const noexcept { return limit_.load(std::memory_order_acquire); }
    // Whether task `index` ended, its last try.
    [[nodiscard]] bool ended(size_t index) const noexcept { return ends_[index].load(std::memory_order_acquire); }
    // Whether task `index` failed twice; call once it ended.
    [[nodiscard]] bool failed(size_t index) const;
    // Its first failure, or null.
    [[nodiscard]] std::exception_ptr failure() const;
    [[nodiscard]] Tally tally() const;

  private:
    friend class SsdReaders;
    Batch(size_t count, Task task, unsigned readers, std::function<void(const Batch &)> ended, size_t chunk)
        : count_(count), task_(std::move(task)), readers_(readers), chunk_(chunk),
          ended_(std::move(ended)), ends_(std::make_unique<std::atomic<bool>[]>(count)), limit_(count) {}
    // Takes the next `chunk_` tasks as [begin, end), false once none is
    // left: one atomic claim per chunk instead of per task, for batches of
    // many small tasks (index restores). A chunk a reader holds runs whole,
    // so taken() after stop() includes it. Each background reader finishes
    // at most one chunk before yielding to a critical batch.
    bool claimRange(size_t &begin, size_t &end) noexcept;
    // Task `index` ended, `failure` if it failed.
    void end(size_t index, std::exception_ptr failure);
    // The tasks no thread took yet.
    [[nodiscard]] size_t left() const noexcept {
      const size_t next = next_.load(std::memory_order_acquire), limit = limit_.load(std::memory_order_acquire);
      return next < limit ? limit - next : 0;
    }
    [[nodiscard]] bool exhausted() const noexcept { return !left(); }
    void wait();

    const size_t count_;
    const Task task_;
    // The most readers on it at once while it runs in the background, and
    // those on it (under SsdReaders::mutex_).
    const unsigned readers_;
    // Tasks claimed per claim (claimRange): 1 unless the batch's tasks are
    // small enough that claiming costs more than running them one by one.
    const size_t chunk_;
    unsigned working_ = 0;
    // Runs on the thread that ended its last task, when every task ran;
    // wait() returns once it has (endedReturned_, under mutex_).
    const std::function<void(const Batch &)> ended_;
    bool endedReturned_ = false;
    // Each task's end (ended).
    const std::unique_ptr<std::atomic<bool>[]> ends_;
    std::atomic<size_t> next_{0}, done_{0};
    // count_, or the tasks taken before stop().
    std::atomic<size_t> limit_;
    std::atomic<uint64_t> retries_{0};
    mutable std::mutex mutex_;
    std::condition_variable changed_;
    std::vector<std::pair<size_t, std::exception_ptr>> failures_;
  };

  // Starts `readers` threads.
  explicit SsdReaders(unsigned readers);
  // Ends the readers once the tasks they took ended; every background batch
  // was stopped or finished.
  ~SsdReaders();
  SsdReaders(const SsdReaders &) = delete;
  SsdReaders &operator=(const SsdReaders &) = delete;

  // Runs task(i) for every i below count now (see above); throws the first
  // failure once every task ended, and counts its retries and failures in
  // `tally`, if any.
  void run(size_t count, const Task &task, Tally *tally = nullptr);
  // Runs task(i) for every i below count now, as run() does, and returns the
  // batch once every task ended, its failures its own (Batch::failed).
  [[nodiscard]] std::shared_ptr<Batch> runBatch(size_t count, Task task);
  // Starts task(i) for every i below count in the background, in order, on
  // at most `readers` readers at once; `ended`, if any, runs with the batch
  // on the thread that ends its last task once every task ran (never when
  // readers were stopped before taking them all), and stop() and finish()
  // return once it has. Up to `chunk` tasks are claimed per atomic claim
  // (clamped to count); it must be positive. Use above 1 for small tasks:
  // each reader finishes its claimed chunk before yielding to a run-now batch.
  [[nodiscard]] std::shared_ptr<Batch> start(size_t count, Task task, unsigned readers,
                                          std::function<void(const Batch &)> ended = {}, size_t chunk = 1);
  // Readers take no more of the batch's tasks; returns once those they took
  // ended (Batch::taken).
  void stop(Batch &batch);
  // Readers take no more of the batch's tasks; returns at once, while those
  // they took may still run (Batch::ended). stop() then waits for them.
  void halt(Batch &batch);
  // Runs the batch's remaining tasks now, and returns once all of them
  // ended (none, once stopped) and its `ended` returned; its failures stay
  // its own (Batch::failed).
  void finish(Batch &batch);

  [[nodiscard]] unsigned readers() const noexcept { return static_cast<unsigned>(threads_.size()); }
  // Whether a batch runs now, from its start until its last task ended: a
  // step waits for reads, which writes to the same drive yield to. For what
  // may outlive the readers, a slot file's writes
  // (model::SlotFile::Options::deferWrites): it shares their count of
  // batches running now and nothing else, so it keeps no reader alive, and
  // once they are gone it is false.
  [[nodiscard]] std::function<bool()> criticalBusyProbe() const {
    return [running = running_] { return running->load(std::memory_order_acquire) != 0; };
  }

private:
  void readerLoop();
  // Runs the batch's tasks on this thread until none is left, or, from the
  // background, until a batch runs now.
  void work(const std::shared_ptr<Batch> &batch, bool background);
  // Runs `batch` now: queued ahead of the background, here and on the
  // readers.
  void runNow(const std::shared_ptr<Batch> &batch);
  void attempt(Batch &batch, size_t index);
  // Wakes up to `count` readers for a batch queued under mutex_.
  void wakeReaders(size_t count);

  std::mutex mutex_;
  std::condition_variable wake_;
  std::deque<std::shared_ptr<Batch>> now_, background_;
  // Batches running now, from their start until their last task ended,
  // shared with criticalBusyProbe().
  const std::shared_ptr<std::atomic<unsigned>> running_ = std::make_shared<std::atomic<unsigned>>(0);
  bool stopping_ = false;
  std::vector<std::thread> threads_;
};

} // namespace splash::model
