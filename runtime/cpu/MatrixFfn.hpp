#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>

namespace splash::cpu {

// CPU SME2 SwiGLU share: int8 rows and weights produce exact int32 sums, then SiLU(gate) * up is rotated and quantized
// to int8 using each token's peak across this share's channels before down projection. Rows and weights use outer
// product order, in kPanel-row or output panels of [inputs / 4][kPanel][4].
class MatrixFfn final {
public:
  static constexpr uint32_t kPanel = 32, kRotation = 512;
  // Two threads on one P cluster measured 3.0 T multiply-adds/s and used 3.6% of prompt time on a 20-core M4 Pro. Four
  // used 13%; per-job threads shared a cluster and ran half as fast.
  static constexpr uint32_t kThreads = 2;

  // Number of outputs for queued `product` jobs; zero means none.
  struct Shape final {
    uint32_t hidden = 0, channels = 0, product = 0;
  };
  // Gate and up layout [channels / 32][hidden / 4][32][4]; down layout [hidden / 32][channels / 4][32][4]. Each row
  // scale is multiplied by ANE_FFN_INT8_UNIT.
  struct Weights final {
    const int8_t *gate = nullptr, *up = nullptr, *down = nullptr;
    const _Float16 *gateScale = nullptr, *upScale = nullptr, *downScale = nullptr;
  };
  // `rows` contains whole panels in [panels][hidden / 4][32][4], with one scale each. Output uses Neural Engine layout
  // [hidden + 1][stride]; the last row stores each token's intermediate scale for ane_ffn_join. Rows must fill whole
  // panels.
  struct Rows final {
    const int8_t *input = nullptr;
    const _Float16 *tokenScale = nullptr;
    _Float16 *partial = nullptr;
    uint32_t stride = 0, rows = 0;
  };
  // A thread calls `ready` until true, then runs the share unless `unread` is true; one thread calls `done` once.
  struct Job final {
    std::function<bool()> ready;
    Weights weights;
    Rows rows;
    std::function<void()> done;
    std::shared_ptr<const std::atomic<bool>> unread{};
  };

  // A standalone int8 matrix product for a waiting consumer. Threads take it between job pieces once `ready` is true,
  // then resume the job. Weights are [product / 32][hidden / 4][32][4]; rows match a job. Output holds int32 sums
  // [product / kProductPiece][rows][kProductPiece] for the consumer to scale. On M4 Pro, scaling and fp16 rounding took
  // 8.7 ms vs 7.3 ms for 4,096 outputs and 1,024 rows.
  struct Product final {
    std::function<bool()> ready;
    const int8_t *weights = nullptr, *input = nullptr;
    int32_t *output = nullptr;
    uint32_t rows = 0;
    std::function<void()> done;
    std::shared_ptr<const std::atomic<bool>> unread{}; // as a job's
  };
  // Number of outputs taken per product piece: two panels.
  static constexpr uint32_t kProductPiece = 64;

  // Supported when this Mac has SME2 int8 outer products and 64-byte vectors.
  [[nodiscard]] static bool supported() noexcept;
  // The allocator receives bytes rounded to whole 16 KiB pages and keeps them past the share's end.
  using Memory = std::function<void *(uint64_t bytes)>;
  // Bytes allocated for `shape` and up to `mostRows` rows.
  [[nodiscard]] static uint64_t plannedBytes(Shape shape, uint32_t mostRows) noexcept;

  // Worker threads sleep until a job is queued. `signs` has one rotation sign per channel, scaled by a unit. Throws
  // std::invalid_argument for shapes outside whole panels or rotations, and std::runtime_error when unsupported. Jobs
  // use `memory` if provided, otherwise their own allocation.
  MatrixFfn(Shape shape, uint32_t mostRows, std::span<const float, kRotation> signs, uint32_t threads = kThreads,
            const Memory &memory = {});
  // Finish queued jobs before destruction.
  ~MatrixFfn();
  MatrixFfn(const MatrixFfn &) = delete;
  MatrixFfn &operator=(const MatrixFfn &) = delete;

  // Queue `job` after all previously queued jobs.
  void queue(Job job);
  // Queue `product` after queued products; once ready, it runs before remaining pieces of any job.
  void queue(Product product);
  // Counts jobs both threads started on one cluster; those threads share a matrix unit and run at half speed.
  struct Placement final {
    uint64_t jobs = 0, shared = 0;
  };
  [[nodiscard]] Placement placement() const noexcept;

private:
  friend struct MatrixFfnInstrumentation;
  struct State;
  std::unique_ptr<State> state_;
};

} // namespace splash::cpu
