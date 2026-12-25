#include "model/SsdReaders.hpp"

#include <pthread/qos.h>

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace splash::model {
namespace {

constexpr size_t kIdleTasksBeforeOtherWork = 16;

} // namespace

bool SsdReaders::Batch::claim(size_t &index) noexcept {
  index = next_.fetch_add(1, std::memory_order_acq_rel);
  return index < count_;
}

void SsdReaders::Batch::end(size_t index, std::exception_ptr failure) {
  if (failure) {
    const std::lock_guard lock(mutex_);
    failures_.emplace_back(index, std::move(failure));
  }
  ends_[index].store(true, std::memory_order_release);
  ends_[index].notify_all();
  const size_t done = done_.fetch_add(1, std::memory_order_acq_rel) + 1;
  // halt() may lower the limit after this check; it then wakes the waiters itself.
  if (done != limit_.load(std::memory_order_acquire)) return;
  if (done == count_ && ended_) ended_(*this);
  {
    const std::lock_guard lock(mutex_);
    endedReturned_ = done == count_;
  }
  changed_.notify_all();
}

void SsdReaders::Batch::wait() {
  std::unique_lock lock(mutex_);
  // `ended` must have returned too: a waiter reads what it wrote.
  changed_.wait(lock, [this] {
    const size_t limit = limit_.load(std::memory_order_acquire);
    return done_.load(std::memory_order_acquire) == limit && (limit < count_ || !ended_ || endedReturned_);
  });
}

bool SsdReaders::Batch::failed(size_t index) const {
  const std::lock_guard lock(mutex_);
  return std::ranges::any_of(failures_, [index](const auto &failure) { return failure.first == index; });
}

SsdReaders::Tally SsdReaders::Batch::tally() const {
  const std::lock_guard lock(mutex_);
  return {retries_.load(std::memory_order_relaxed), failures_.size()};
}

std::exception_ptr SsdReaders::Batch::failure() const {
  const std::lock_guard lock(mutex_);
  if (failures_.empty()) return nullptr;
  return std::ranges::min(failures_, {}, [](const auto &failure) { return failure.first; }).second;
}

SsdReaders::SsdReaders(unsigned readers) {
  threads_.reserve(readers);
  try {
    for (unsigned reader = 0; reader < readers; ++reader) threads_.emplace_back([this] { readerLoop(); });
  } catch (...) {
    {
      const std::lock_guard lock(mutex_);
      stopping_ = true;
    }
    wake_.notify_all();
    for (std::thread &thread : threads_) thread.join();
    throw;
  }
}

SsdReaders::~SsdReaders() {
  {
    const std::lock_guard lock(mutex_);
    stopping_ = true;
  }
  wake_.notify_all();
  for (std::thread &thread : threads_) thread.join();
}

void SsdReaders::run(size_t count, const Task &task, Tally *tally) {
  if (count == 0) {
    if (tally) *tally = {};
    return;
  }
  if (count == 1) {
    struct InlineGuard final {
      SsdReaders &self;
      explicit InlineGuard(SsdReaders &self) : self(self) {
        self.running_->fetch_add(1, std::memory_order_acq_rel);
      }
      ~InlineGuard() {
        bool background = false;
        {
          const std::lock_guard lock(self.mutex_);
          self.running_->fetch_sub(1, std::memory_order_acq_rel);
          background = !self.background_.empty();
        }
        if (background) self.wake_.notify_all();
      }
    } guard(*this);
    Tally local{};
    std::exception_ptr failure;
    try {
      task(0);
    } catch (...) {
      ++local.retries;
      try {
        task(0);
      } catch (...) {
        ++local.failures;
        failure = std::current_exception();
      }
    }
    if (tally) *tally = local;
    if (failure) std::rethrow_exception(failure);
    return;
  }
  const std::shared_ptr<Batch> batch = runBatch(count, task);
  if (tally) *tally = batch->tally();
  if (const std::exception_ptr failure = batch->failure()) std::rethrow_exception(failure);
}

std::shared_ptr<SsdReaders::Batch> SsdReaders::runBatch(size_t count, Task task) {
  const std::shared_ptr<Batch> batch(new Batch(count, std::move(task), readers(), {}));
  if (count) runNow(batch);
  return batch;
}

std::shared_ptr<SsdReaders::Batch> SsdReaders::start(size_t count, Task task, unsigned readers,
                                                           std::function<void(const Batch &)> ended, bool idle) {
  if (!readers) throw std::invalid_argument("a background read without readers");
  const std::shared_ptr<Batch> batch(new Batch(count, std::move(task), readers, std::move(ended), idle));
  if (!count) {
    if (batch->ended_) batch->ended_(*batch);
    batch->endedReturned_ = true;
    return batch;
  }
  {
    const std::lock_guard lock(mutex_);
    const auto firstIdle = std::ranges::find_if(background_, [](const auto &each) { return each->idle_; });
    background_.insert(idle ? background_.end() : firstIdle, batch);
  }
  wakeReaders(std::min<size_t>(count, readers));
  return batch;
}

void SsdReaders::halt(Batch &batch) {
  const size_t taken = batch.next_.exchange(batch.count_, std::memory_order_acq_rel);
  {
    // The last taken task may have ended against the old limit and woken no one. done_'s add orders the lower limit
    // with each task's count.
    const std::lock_guard lock(batch.mutex_);
    batch.limit_.store(std::min({taken, batch.count_, batch.limit_.load(std::memory_order_acquire)}),
                       std::memory_order_release);
    batch.done_.fetch_add(0, std::memory_order_acq_rel);
  }
  batch.changed_.notify_all();
}

void SsdReaders::stop(Batch &batch) {
  halt(batch);
  batch.wait();
  const std::lock_guard lock(mutex_);
  std::erase_if(background_, [&](const std::shared_ptr<Batch> &queued) { return queued.get() == &batch; });
}

void SsdReaders::finish(Batch &batch) {
  std::shared_ptr<Batch> owned;
  {
    const std::lock_guard lock(mutex_);
    const auto queued =
        std::ranges::find_if(background_, [&](const std::shared_ptr<Batch> &each) { return each.get() == &batch; });
    if (queued != background_.end()) {
      owned = *queued;
      background_.erase(queued);
    }
  }
  if (owned) runNow(owned);
  else batch.wait();
}

void SsdReaders::runNow(const std::shared_ptr<Batch> &batch) {
  {
    const std::lock_guard lock(mutex_);
    now_.push_back(batch);
    running_->fetch_add(1, std::memory_order_acq_rel);
  }
  // This thread takes a task too.
  const size_t left = batch->left();
  wakeReaders(left ? left - 1 : 0);
  work(batch, false);
  batch->wait();
  bool background;
  {
    // Under the lock, so that a reader that passed the background over is woken for it.
    const std::lock_guard lock(mutex_);
    std::erase(now_, batch);
    running_->fetch_sub(1, std::memory_order_acq_rel);
    background = !background_.empty();
  }
  if (background) wake_.notify_all();
}

void SsdReaders::wakeReaders(size_t count) {
  if (count >= threads_.size()) wake_.notify_all();
  else
    for (size_t reader = 0; reader < count; ++reader) wake_.notify_one();
}

void SsdReaders::attempt(Batch &batch, size_t index) {
  std::exception_ptr failure;
  try {
    batch.task_(index);
  } catch (...) {
    batch.retries_.fetch_add(1, std::memory_order_relaxed);
    try {
      batch.task_(index);
    } catch (...) {
      failure = std::current_exception();
    }
  }
  batch.end(index, std::move(failure));
}

void SsdReaders::work(const std::shared_ptr<Batch> &batch, bool background) {
  size_t left = background && batch->idle_ ? kIdleTasksBeforeOtherWork : std::numeric_limits<size_t>::max();
  for (size_t index; left-- && !(background && running_->load(std::memory_order_acquire)) && batch->claim(index);)
    attempt(*batch, index);
}

void SsdReaders::readerLoop() {
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
  std::unique_lock lock(mutex_);
  for (;;) {
    std::shared_ptr<Batch> batch;
    bool background = false;
    wake_.wait(lock, [&] {
      if (stopping_) return true;
      std::erase_if(now_, [](const std::shared_ptr<Batch> &queued) { return queued->exhausted(); });
      if (!now_.empty()) {
        batch = now_.front();
        return true;
      }
      if (running_->load(std::memory_order_acquire)) return false;
      std::erase_if(background_, [](const std::shared_ptr<Batch> &queued) { return queued->exhausted(); });
      const auto open = std::ranges::find_if(
          background_, [](const std::shared_ptr<Batch> &queued) { return queued->working_ < queued->readers_; });
      if (open == background_.end()) return false;
      batch = *open;
      background = true;
      return true;
    });
    if (stopping_) return;
    ++batch->working_;
    lock.unlock();
    work(batch, background);
    lock.lock();
    --batch->working_;
  }
}

} // namespace splash::model
