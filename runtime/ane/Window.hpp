#pragma once

#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace splash::ane {

// A pass visits programs in index order, starting at 0. The window holds at most `ahead` loaded programs, including the
// active one. Its thread unloads each after its evaluations end, then loads the next; after the last program it starts
// the next pass if one follows.
class Window final {
public:
  // Loads and unloads one program at a time on the window thread. An exception ends the window and fails the pass.
  struct Service final {
    std::function<void(uint32_t)> load, unload;
  };
  // `loaded` queues evaluations while program `index` is loaded, until `ended(index)`. `failed` runs once instead, with
  // the reason; `loaded` never follows it. Both run on the window thread and must not wait for the window.
  struct Pass final {
    std::function<void(uint32_t)> loaded;
    std::function<void(const std::string &)> failed;
    // Whether another pass follows immediately. Without one, the window loads no later programs until `wake()` or the
    // next pass.
    bool followed = true;
    // Whether a program has evaluations in this pass. Empty programs are skipped for loading but still reported in
    // turn. Called under the window lock.
    std::function<bool(uint32_t)> runs{};
  };

  Window(uint32_t programs, uint32_t ahead, Service service)
      : programs_(programs), ahead_(std::min(ahead, programs)), service_(std::move(service)), ended_(programs), held_(programs) {
    if (!programs || !ahead) throw std::invalid_argument("a window of no programs");
    thread_ = std::thread([this] { run(); });
  }
  // Unloads every loaded program. No evaluation may be in flight.
  ~Window() {
    {
      std::lock_guard lock(mutex_);
      stopped_ = true;
    }
    changed_.notify_all();
    thread_.join();
  }
  Window(const Window &) = delete;
  Window &operator=(const Window &) = delete;

  // Starts a pass after every program in the previous pass has ended.
  void start(Pass pass) {
    {
      std::lock_guard lock(mutex_);
      if (first_ != limit_) throw std::logic_error("a pass over programs begins before the last one ended");
      pass_ = std::move(pass);
      limit_ += programs_;
      awake_ = true;
      told_failure_ = false;
    }
    changed_.notify_all();
  }
  // Reports that all evaluations for `index` in this pass have ended. May run on any thread, including inside `loaded`.
  void ended(uint32_t index) noexcept {
    {
      std::lock_guard lock(mutex_);
      if (index >= programs_) return;
      ended_[index] = true;
      while (first_ < told_ && ended_[first_ % programs_]) {
        ended_[first_ % programs_] = false;
        ++first_;
      }
    }
    changed_.notify_all();
  }
  // Loads the next pass's first programs after a pass with `followed` false.
  void wake() {
    {
      std::lock_guard lock(mutex_);
      awake_ = pass_.followed = true;
    }
    changed_.notify_all();
  }
  // After return, no `loaded` callback runs until the next pass.
  void halt() {
    std::unique_lock lock(mutex_);
    halted_ = true;
    changed_.notify_all();
    idle_.wait(lock, [&] { return !telling_; });
  }
  // Unloads every program and ends the current pass once its evaluations have ended or never started. Call `halt()`
  // first. Returns when done; the next pass or `wake()` loads programs again.
  void rest() {
    std::unique_lock lock(mutex_);
    halted_ = true;
    resting_ = true;
    changed_.notify_all();
    idle_.wait(lock, [&] { return !resting_; });
  }
  [[nodiscard]] uint32_t loadedPrograms() const {
    std::lock_guard lock(mutex_);
    return static_cast<uint32_t>(std::ranges::count(held_, true));
  }
  // Returns why loading stopped, or an empty string while the window is running.
  [[nodiscard]] std::string failure() const {
    std::lock_guard lock(mutex_);
    return failure_;
  }

private:
  // Runs `body` without the lock and records the first failure.
  template <class Body> bool attempt(std::unique_lock<std::mutex> &lock, Body &&body) {
    std::string reason;
    lock.unlock();
    try {
      body();
    } catch (const std::exception &error) {
      reason = error.what();
      if (reason.empty()) reason = "unknown";
    } catch (...) {
      reason = "unknown";
    }
    lock.lock();
    if (reason.empty()) return true;
    if (failure_.empty()) failure_ = std::move(reason);
    return false;
  }
  void letGo(std::unique_lock<std::mutex> &lock, uint32_t index) {
    if (!held_[index]) return;
    static_cast<void>(attempt(lock, [&] { service_.unload(index); }));
    held_[index] = false;
  }
  void run() {
    std::unique_lock lock(mutex_);
    for (;;) {
      if (stopped_ || resting_) {
        for (uint32_t index = 0; index < programs_; ++index) letGo(lock, index);
        std::fill(ended_.begin(), ended_.end(), false);
        first_ = gone_ = told_ = next_ = limit_;
        awake_ = halted_ = resting_ = false;
        idle_.notify_all();
        if (stopped_) return;
        continue;
      }
      if (!failure_.empty()) {
        // Tells a waiting pass about failure once.
        if (told_ < limit_ && !told_failure_ && !halted_) {
          told_failure_ = true;
          tell(lock, [failed = pass_.failed, reason = failure_] { failed(reason); });
          continue;
        }
      } else if (told_ < std::min(next_, limit_) && !halted_) {
        const auto index = static_cast<uint32_t>(told_++ % programs_);
        if (!tell(lock, [loaded = pass_.loaded, index] { loaded(index); })) continue;
        continue;
      } else if (gone_ < first_) {
        // A program that the window visits again remains held.
        if (gone_ + programs_ >= first_ + ahead_) letGo(lock, static_cast<uint32_t>(gone_ % programs_));
        ++gone_;
        continue;
      } else if (awake_ && next_ < gone_ + ahead_ && (next_ < limit_ || pass_.followed)) {
        const auto index = static_cast<uint32_t>(next_ % programs_);
        if (!held_[index] && (next_ >= limit_ || !pass_.runs || pass_.runs(index))) {
          if (!attempt(lock, [&] { service_.load(index); })) continue;
          held_[index] = true;
        }
        ++next_;
        continue;
      }
      changed_.wait(lock);
    }
  }
  template <class Body> bool tell(std::unique_lock<std::mutex> &lock, Body &&body) {
    telling_ = true;
    const bool told = attempt(lock, body);
    telling_ = false;
    idle_.notify_all();
    return told;
  }

  const uint32_t programs_, ahead_;
  const Service service_;
  mutable std::mutex mutex_;
  std::condition_variable changed_, idle_;
  Pass pass_;
  // Pass counts: `next_` loaded, `told_` reported, `first_` ended, `gone_` unloaded, and `limit_` begun. Invariant:
  // `gone_ <= first_ <= told_ <= next_`.
  uint64_t next_ = 0, told_ = 0, first_ = 0, gone_ = 0, limit_ = 0;
  std::vector<bool> ended_, held_;
  std::string failure_;
  bool awake_ = false, halted_ = false, resting_ = false, stopped_ = false, telling_ = false, told_failure_ = false;
  std::thread thread_;
};

} // namespace splash::ane
