#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdint>

namespace splash::model {

struct LatencyStats final {
  uint64_t count = 0;
  double totalMilliseconds = 0;
  double maximumMilliseconds = 0;
  double p50Milliseconds = 0, p95Milliseconds = 0, p99Milliseconds = 0;
};

// Durations counted by `Buckets`' buckets; add() from any thread.
template <class Buckets> class DurationHistogram final {
public:
  void add(uint64_t nanoseconds) noexcept {
    buckets_[std::min<uint64_t>(Buckets::of(nanoseconds), kBuckets - 1)].fetch_add(1, std::memory_order_relaxed);
    total_.fetch_add(nanoseconds, std::memory_order_relaxed);
    uint64_t seen = maximum_.load(std::memory_order_relaxed);
    while (nanoseconds > seen && !maximum_.compare_exchange_weak(seen, nanoseconds, std::memory_order_relaxed)) {
    }
  }
  [[nodiscard]] LatencyStats snapshot() const noexcept {
    LatencyStats result;
    std::array<uint64_t, kBuckets> counts{};
    for (uint32_t b = 0; b < kBuckets; ++b) {
      counts[b] = buckets_[b].load(std::memory_order_relaxed);
      result.count += counts[b];
    }
    result.totalMilliseconds = double(total_.load(std::memory_order_relaxed)) / 1e6;
    result.maximumMilliseconds = double(maximum_.load(std::memory_order_relaxed)) / 1e6;
    // A bucket reads as its upper edge, never above the maximum, and the last one as the maximum.
    const auto quantile = [&](double q) {
      if (!result.count) return 0.0;
      const uint64_t rank = uint64_t(q * double(result.count - 1)) + 1;
      uint64_t seen = 0;
      for (uint32_t b = 0; b + 1 < kBuckets; ++b)
        if ((seen += counts[b]) >= rank) return std::min(Buckets::milliseconds(b), result.maximumMilliseconds);
      return result.maximumMilliseconds;
    };
    result.p50Milliseconds = quantile(0.50);
    result.p95Milliseconds = quantile(0.95);
    result.p99Milliseconds = quantile(0.99);
    return result;
  }

private:
  static constexpr uint32_t kBuckets = Buckets::kCount;
  std::array<std::atomic<uint64_t>, kBuckets> buckets_{};
  std::atomic<uint64_t> total_{0}, maximum_{0};
};

// Bucket b holds microseconds of bit width b, below 2^b: a quantile is within a factor of two.
struct Log2Microseconds final {
  static constexpr uint32_t kCount = 40;
  static uint64_t of(uint64_t nanoseconds) noexcept { return uint64_t(std::bit_width(nanoseconds / 1000)); }
  static double milliseconds(uint32_t bucket) noexcept { return double(uint64_t{1} << bucket) / 1000.0; }
};
using LatencyHistogram = DurationHistogram<Log2Microseconds>;

// Bucket b holds (b - 1, b] ms.
struct WholeMilliseconds final {
  static constexpr uint32_t kCount = 4096;
  static uint64_t of(uint64_t nanoseconds) noexcept { return nanoseconds / 1'000'000 + (nanoseconds % 1'000'000 != 0); }
  static double milliseconds(uint32_t bucket) noexcept { return double(bucket); }
};
using FineLatencyHistogram = DurationHistogram<WholeMilliseconds>;

} // namespace splash::model
