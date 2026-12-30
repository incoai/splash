#pragma once

#include "ane/Handoff.hpp"
#include "cpu/HistoryAttention.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "ops/PagedAttention.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace splash::ops {

// For prompt attention, CPU jobs handle whole history pages committed before the command; GPU splits handle later
// pages. The reduce joins both results. Jobs run with the split prompt command and a failure or late job fails that
// command.
class HistoryShare final {
public:
  // Jobs process at least 64 and at most 640 pages. The cap bounds page packing work and memory for longer histories.
  static constexpr uint32_t kLeastPages = 64, kMostPages = 640;

  // `part` must be in (0, 1), and the layout must be CPU-attendable. Otherwise throws std::invalid_argument.
  HistoryShare(metal::MetalBackend &backend, double part, uint32_t queryHeads, kv::Layout layout,
               std::chrono::nanoseconds bound);

  [[nodiscard]] static bool attends(uint32_t queryHeads, kv::Layout layout) noexcept;
  // Bytes needed for the CPU copy of one layer's pages.
  [[nodiscard]] static uint64_t plannedBytes(uint32_t queryHeads, kv::Layout layout) noexcept;

  // Return the whole history pages committed before this command that the CPU attends, or zero if none.
  [[nodiscard]] uint32_t pages(uint32_t committed, uint32_t end) const noexcept;

  // Begin encoding a command.
  void begin();
  // After query writes and before splits, queue CPU attention for the shared history pages once the GPU signals.
  // `history` is requested once per layer for the command; `stride` is rows per KV head.
  void add(metal::CommandGraph &graph, uint32_t layer, const AttentionPlan &plan, const metal::MetalBuffer &queries,
           uint32_t stride, const metal::MetalBuffer &partials, const metal::MetalBuffer &statistics,
           const std::function<cpu::HistoryAttention::History()> &history);
  // Wait for CPU attention after the step's splits and before its reduce.
  void wait(metal::CommandGraph &graph);

  // True when every added step has been awaited; `commit()` requires this.
  [[nodiscard]] bool joined() const noexcept { return !pending_; }
  [[nodiscard]] bool empty() const noexcept { return jobs_.empty() && !pending_; }
  // Queue this command's jobs after command submission.
  void queue();
  // After completion, return CPU job timing, or none if a job failed or arrived late; see `reason()`.
  [[nodiscard]] std::optional<ane::Handoff::Ran> finish() { return handoff_.finish(); }
  void cancel(const std::string &reason);
  // Give up while the command is in flight; outstanding jobs then do no work.
  void giveUp();
  // True when no job reads or writes command buffers.
  [[nodiscard]] bool idle() const { return handoff_.idle(); }
  [[nodiscard]] std::string reason() const { return handoff_.reason(); }

private:
  struct Job final {
    uint64_t ready = 0, done = 0;
    metal::MetalBuffer queries, partials, statistics;
    cpu::HistoryAttention::Job work;
  };
  double part_ = 0;
  std::optional<Job> pending_;
  std::vector<Job> jobs_;
  // True when the in-flight command has been given up.
  std::shared_ptr<std::atomic<bool>> unread_ = std::make_shared<std::atomic<bool>>(false);
  // Keep the last added step's shared history and layer for its job.
  std::shared_ptr<const cpu::HistoryAttention::History> history_;
  std::optional<uint32_t> layer_;
  // Destroy the handoff first so it releases jobs before the worker threads end.
  cpu::HistoryAttention threads_;
  ane::Handoff handoff_;
};

} // namespace splash::ops
