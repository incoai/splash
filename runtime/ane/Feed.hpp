#pragma once

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace splash::ane {

// Evaluations wait in order when no place is free. Reports start the oldest eligible evaluation. One thread starts;
// another frees places. Keep one Feed per client so starts never hold its lock. Separate lines allow independent
// progress. `start()` may report immediately on any thread; reports end in `ended()`.
template <typename Evaluation> class Feed final {
public:
  // `start` starts one evaluation or throws, which reports failure. `places` are initially free. The oldest waiting
  // evaluation starts when `may` permits it. `may` is called under the feed lock at each `look()`, `add()` and
  // `ended()`; it must not call this feed.
  explicit Feed(std::function<void(const Evaluation &)> start, uint32_t places = 0,
                std::function<bool(const Evaluation &)> may = {})
      : start_(std::move(start)) {
    lines_.push_back({places, std::move(may), {}});
  }
  struct Line final {
    uint32_t places = 0;
    std::function<bool(const Evaluation &)> may;
  };
  // The first line with an eligible waiting evaluation starts first.
  Feed(std::function<void(const Evaluation &)> start, std::vector<Line> lines) : start_(std::move(start)) {
    for (Line &line : lines) lines_.push_back({line.places, std::move(line.may), {}});
  }
  Feed(const Feed &) = delete;
  Feed &operator=(const Feed &) = delete;

  void add(Evaluation evaluation, uint32_t line = 0) {
    std::unique_lock lock(mutex_);
    if (stopped_) {
      const bool unread = unread_;
      lock.unlock();
      return evaluation.report(unread);
    }
    lines_.at(line).waiting.push_back(std::move(evaluation));
    startWaiting(lock);
  }
  // Frees one place and starts the line's oldest waiting evaluation. A failure stops all lines; no later evaluation
  // starts.
  void ended(bool success, uint32_t line = 0) noexcept {
    if (!success) return stop(false);
    std::unique_lock lock(mutex_);
    if (stopped_) return;
    ++lines_[line].free;
    startWaiting(lock);
  }
  // Rechecks waiting evaluations after `may`'s conditions change.
  void look() noexcept {
    std::unique_lock lock(mutex_);
    if (!stopped_) startWaiting(lock);
  }
  // Stops new starts and reports waiting evaluations as failed, or succeeded when `unread` is true. Waits for starts in
  // progress. Do not call from `start`.
  void drop(bool unread = false) noexcept {
    stop(unread);
    std::unique_lock lock(mutex_);
    idle_.wait(lock, [&] { return !starting_; });
  }

private:
  struct Waiting final {
    uint32_t free = 0; // places nobody took, or that ended evaluations left
    std::function<bool(const Evaluation &)> may;
    std::deque<Evaluation> waiting;
  };
  [[nodiscard]] Waiting *startable() {
    for (Waiting &line : lines_)
      if (line.free && !line.waiting.empty() && (!line.may || line.may(line.waiting.front()))) return &line;
    return nullptr;
  }
  void startWaiting(std::unique_lock<std::mutex> &lock) noexcept {
    if (starting_) return;
    starting_ = true;
    while (Waiting *const line = startable()) {
      const Evaluation next = std::move(line->waiting.front());
      line->waiting.pop_front();
      --line->free;
      lock.unlock();
      try {
        start_(next);
      } catch (...) {
        next.report(false); // which drops the rest: ended()
      }
      lock.lock();
    }
    starting_ = false;
    idle_.notify_all();
  }
  // The first stop fixes how waiting and later evaluations are reported.
  void stop(bool unread) noexcept {
    std::vector<std::deque<Evaluation>> dropped(lines_.size());
    {
      std::lock_guard lock(mutex_);
      if (!std::exchange(stopped_, true)) unread_ = unread;
      unread = unread_;
      for (size_t line = 0; line < lines_.size(); ++line) dropped[line].swap(lines_[line].waiting);
    }
    for (const std::deque<Evaluation> &line : dropped)
      for (const Evaluation &evaluation : line) evaluation.report(unread);
  }

  std::function<void(const Evaluation &)> start_;
  std::vector<Waiting> lines_; // as many for good
  std::mutex mutex_;
  std::condition_variable idle_;
  bool starting_ = false;
  bool stopped_ = false, unread_ = false; // stop()
};

} // namespace splash::ane
