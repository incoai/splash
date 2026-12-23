#pragma once

#include <dispatch/dispatch.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>

namespace splash {

// The workers of parallelFor(): one per core.
[[nodiscard]] inline unsigned parallelWorkers() noexcept { return std::max(1u, std::thread::hardware_concurrency()); }

// Runs task(index, worker) for every index below count on all cores, by up to
// parallelWorkers() workers, numbered below that so that each task can stage
// through its worker's buffers. Rethrows the first exception once every
// worker has stopped.
inline void parallelFor(size_t count, const std::function<void(size_t index, unsigned worker)> &task) {
  struct Work {
    Work(const std::function<void(size_t, unsigned)> &task, size_t count) : task(task), count(count) {}
    const std::function<void(size_t, unsigned)> &task;
    const size_t count;
    std::atomic<size_t> next{0};
    std::atomic<bool> failed{false};
    std::mutex failureMutex;
    std::exception_ptr failure;
  } work(task, count);
  // Each worker takes indices until none is left; libdispatch runs the
  // workers on its own threads.
  dispatch_apply_f(std::min<size_t>(count, parallelWorkers()), DISPATCH_APPLY_AUTO, &work,
                   [](void *context, size_t worker) {
                     auto &work = *static_cast<Work *>(context);
                     for (size_t index;
                          !work.failed.load(std::memory_order_relaxed) && (index = work.next++) < work.count;) {
                       try {
                         work.task(index, static_cast<unsigned>(worker));
                       } catch (...) {
                         std::lock_guard lock(work.failureMutex);
                         if (!work.failure) work.failure = std::current_exception();
                         work.failed = true;
                       }
                     }
                   });
  if (work.failure) std::rethrow_exception(work.failure);
}

} // namespace splash
