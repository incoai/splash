#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace splash::cpu {

// CPU SME2 attention for oldest history pages; GPU reduction combines each split's max score, exp sum, and weighted
// value sum. INT8 pages and queries use exact int32 scores held in 16 bits, fp16 weights, and fp32 sums. BF16 pages use
// fp32 scores, fp16 weights, and fp32 sums. On a 20-core M4 Pro, BF16 and INT8 jobs took 47 and 50 ms for 350 pages and
// 1,024 rows.
class HistoryAttention final {
public:
  // Head dimensions, page tokens, and fused query rows per piece.
  static constexpr uint32_t kDimensions = 128, kPageTokens = 32, kRows = 32;
  // Eight threads measured 1.8 to 1.9 T multiply-adds/s on a 20-core M4 Pro.
  static constexpr uint32_t kThreads = 8;

  // Key and value storage: INT8 codes with one scale per token, or BF16.
  enum class Elements : uint8_t { Int8, Bf16 };
  // One layer's page K/V for each KV head: keys [head][token][dimension], values [head][dimension][token], and INT8
  // scales [head][token].
  struct Page final {
    const void *keys = nullptr, *values = nullptr;
    const float *keyScales = nullptr, *valueScales = nullptr;
  };
  // Layer jobs share immutable pages until the last job finishes; queued jobs pack shared pages once.
  using History = std::vector<Page>;
  // Queries are BF16 [KV head][stride][query head][dimension]. Stride rows form whole parts; attend the final part
  // through the end of the stride. Part p of KV head h writes partials [slot][partRows][dimension] and {largest, sum}
  // statistics [slot][partRows] at slots[h * parts + p].
  struct Job final {
    std::function<bool()> ready; // called over and over from one thread until true
    std::shared_ptr<const History> history;
    const uint16_t *queries = nullptr;
    uint32_t stride = 0, rows = 0, partRows = 0;
    std::vector<uint64_t> slots;
    float *partials = nullptr, *statistics = nullptr;
    std::function<void()> done; // once, from one of the threads
    // Check before each of two parts; true means no reader remains and the job can stop. Empty means never stop.
    std::function<bool()> unread{};
  };
  struct Shape final {
    uint32_t kvHeads = 0, headsPerKvHead = 0, mostPages = 0;
    Elements elements = Elements::Int8;
  };

  [[nodiscard]] static bool supported() noexcept;
  // Bytes allocated for `shape`'s pages as the matrix units consume them.
  [[nodiscard]] static uint64_t plannedBytes(Shape shape) noexcept;

  // Worker threads sleep until queued work. Throws std::invalid_argument for an empty shape and std::runtime_error when
  // unsupported.
  explicit HistoryAttention(Shape shape, uint32_t threads = kThreads);
  // Finish queued jobs before destruction.
  ~HistoryAttention();
  HistoryAttention(const HistoryAttention &) = delete;
  HistoryAttention &operator=(const HistoryAttention &) = delete;

  // Queue `job` after all previously queued jobs.
  void queue(Job job);

private:
  struct State;
  std::unique_ptr<State> state_;
};

} // namespace splash::cpu
