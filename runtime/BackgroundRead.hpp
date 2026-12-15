#pragma once

#include "AwakeClock.hpp"

#include <chrono>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>

namespace splash {

// A read that may take as long as a volume does, for a thread that must not
// wait for it: the engine's loop answers the server's status requests within
// supervision::kLoopStall, and a file-system call it makes itself holds it
// for as long as the volume holds the call (a network share whose readers
// were busy held open, fstatfs and fstat for over 2 s each). ask() hands a
// read to a thread of this object's own, one at a time; take() returns what
// the read returned once it has, waiting for it at most as long as the
// caller says. One thread calls idle(), ask() and take().
template <class Value> class BackgroundRead final {
public:
  BackgroundRead() : reader_([this] { run(); }) {}
  // Waits for a read under way.
  ~BackgroundRead() {
    {
      const std::lock_guard lock(mutex_);
      stopping_ = true;
    }
    changed_.notify_all();
    reader_.join();
  }
  BackgroundRead(const BackgroundRead &) = delete;
  BackgroundRead &operator=(const BackgroundRead &) = delete;

  // No read is asked for, under way or landed and not taken.
  [[nodiscard]] bool idle() const {
    const std::lock_guard lock(mutex_);
    return !asked_ && !landed_ && !failed_;
  }
  // Starts `read` on the reader thread. Only while idle().
  void ask(std::function<Value()> read) {
    {
      const std::lock_guard lock(mutex_);
      asked_ = std::move(read);
    }
    changed_.notify_all();
  }
  // What the read asked for returned, once, waiting for it at most `wait`;
  // empty when it has not returned by then, or none was asked for. Rethrows
  // what the read threw.
  [[nodiscard]] std::optional<Value> take(std::chrono::milliseconds wait) {
    std::unique_lock lock(mutex_);
    changed_.wait_until(lock, AwakeClock::now() + wait, [&] { return landed_ || failed_; });
    if (std::exception_ptr failed = std::exchange(failed_, nullptr))
      std::rethrow_exception(failed);
    return std::exchange(landed_, std::nullopt);
  }

private:
  void run() {
    std::unique_lock lock(mutex_);
    for (;;) {
      changed_.wait(lock, [&] { return stopping_ || (asked_ && !landed_ && !failed_); });
      if (stopping_)
        return;
      // It stays asked for until it has landed, so that idle() is false
      // meanwhile.
      const std::function<Value()> read = asked_;
      lock.unlock();
      std::optional<Value> value;
      std::exception_ptr failed;
      try {
        value = read();
      } catch (...) {
        failed = std::current_exception();
      }
      lock.lock();
      landed_ = std::move(value);
      failed_ = std::move(failed);
      asked_ = nullptr;
      changed_.notify_all();
    }
  }

  mutable std::mutex mutex_;
  std::condition_variable changed_;
  std::function<Value()> asked_;
  std::optional<Value> landed_;
  std::exception_ptr failed_;
  bool stopping_ = false;
  // Last, so that the thread starts with every field above made.
  std::thread reader_;
};

} // namespace splash
