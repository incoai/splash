#pragma once

#include "engine/Types.hpp"
#include "model/LatencyHistogram.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <deque>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace splash::engine {

// In TtftPart order.
inline constexpr std::string_view kTtftPartNames[] = {"own_prefill", "claim_wait", "decode", "other_prefill",
                                                      "unit_wait", "rest"};
static_assert(std::size(kTtftPartNames) == kTtftParts);

struct RuntimeMetricsSnapshot {
  double ttftP50Milliseconds = 0.0;
  double ttftP95Milliseconds = 0.0;
  uint32_t ttftSamples = 0;
  double itlP50Milliseconds = 0.0;
  double itlP95Milliseconds = 0.0;
  uint32_t itlSamples = 0;
  // Between a request's token events, undivided by their tokens. Quantiles within a factor of two, maximum exact.
  model::LatencyStats decodeGap;
  // In TtftPart order; a request's parts sum to its TTFT. Lifetime, as decodeGap.
  std::array<model::LatencyStats, engine::kTtftParts> ttftParts{};
  double prefillTokensPerSecond = 0.0;
  double decodeTokensPerSecond = 0.0;
  // Lifetime counters: the difference of two snapshots measures one workload.
  uint64_t prefillInputTokens = 0;
  double prefillWallMilliseconds = 0.0;
  uint64_t decodeOutputTokens = 0;
  double decodeWallMilliseconds = 0.0;
  // Each command from the previous one's retirement, or its own plan after idleness, to its retirement.
  double decodeCycleMilliseconds = 0.0;
  uint64_t draftedTokens = 0;
  uint64_t acceptedDraftTokens = 0;
  double draftAcceptanceRate = 0.0;
  uint64_t capacityFailures = 0;
  uint64_t metalFailures = 0;
};

// The native event loop's metrics, owned by it alone: a bounded latency window and lifetime counters.
class RuntimeMetrics final {
public:
  // TTFT and ITL samples the percentiles cover.
  static constexpr uint32_t kLatencyWindow = 4096;

  RuntimeMetrics() { percentileScratch_.reserve(kLatencyWindow); }

  void tokens(double submittedMilliseconds,
              std::optional<double> previousTokenMilliseconds,
              uint32_t count, double nowMilliseconds);
  void ttftParts(const engine::TtftParts &parts);
  void batchCompleted(const CompletedBatch &batch);
  void capacityFailed() { ++counted_.capacityFailures; }
  void metalFailed() { ++counted_.metalFailures; }

  [[nodiscard]] RuntimeMetricsSnapshot snapshot() const;

  // Tests: a poll never reallocates.
  [[nodiscard]] size_t percentileScratchCapacity() const {
    return percentileScratch_.capacity();
  }

private:
  struct LatencyPercentiles {
    double p50 = 0.0;
    double p95 = 0.0;
  };

  static void append(std::deque<double> &samples, double value);
  [[nodiscard]] LatencyPercentiles
  percentiles(const std::deque<double> &samples) const;

  std::deque<double> ttftMilliseconds_;
  std::deque<double> itlMilliseconds_;
  // Reserved to the window, so that a poll never allocates. Mutable for snapshot(), which the owning loop alone calls.
  mutable std::vector<double> percentileScratch_;
  model::LatencyHistogram decodeGaps_;
  std::array<model::LatencyHistogram, engine::kTtftParts> ttftParts_;
  // The lifetime counters alone; snapshot() adds the quantiles and rates.
  RuntimeMetricsSnapshot counted_;
};

inline void RuntimeMetrics::tokens(
    double submittedMilliseconds,
    std::optional<double> previousTokenMilliseconds, uint32_t count,
    double nowMilliseconds) {
  if (!count || !std::isfinite(submittedMilliseconds) ||
      !std::isfinite(nowMilliseconds) ||
      nowMilliseconds < submittedMilliseconds) {
    throw std::invalid_argument("invalid metrics token event");
  }
  if (!previousTokenMilliseconds) {
    append(ttftMilliseconds_, nowMilliseconds - submittedMilliseconds);
  } else if (std::isfinite(*previousTokenMilliseconds) &&
             nowMilliseconds >= *previousTokenMilliseconds) {
    append(itlMilliseconds_,
           (nowMilliseconds - *previousTokenMilliseconds) / count);
    decodeGaps_.add(
        uint64_t((nowMilliseconds - *previousTokenMilliseconds) * 1e6));
  } else {
    throw std::invalid_argument("metrics token clock moved backwards");
  }
}

inline void RuntimeMetrics::ttftParts(const engine::TtftParts &parts) {
  for (size_t part = 0; part < engine::kTtftParts; ++part) {
    if (!std::isfinite(parts[part]) || parts[part] < 0.0)
      throw std::invalid_argument("invalid TTFT part");
    ttftParts_[part].add(uint64_t(parts[part] * 1e6));
  }
}

inline void RuntimeMetrics::batchCompleted(const CompletedBatch &batch) {
  if (!batch.width || !std::isfinite(batch.wallMilliseconds) || batch.wallMilliseconds < 0.0 ||
      !std::isfinite(batch.cycleMilliseconds) || batch.cycleMilliseconds < 0.0 ||
      batch.acceptedDraftTokens > batch.draftedTokens) {
    throw std::invalid_argument("invalid completed batch metrics");
  }
  if (batch.kind == WorkKind::Prefill) {
    counted_.prefillInputTokens += batch.inputTokens;
    counted_.prefillWallMilliseconds += batch.wallMilliseconds;
  } else {
    counted_.decodeOutputTokens += batch.outputTokens;
    counted_.decodeWallMilliseconds += batch.wallMilliseconds;
    counted_.decodeCycleMilliseconds += batch.cycleMilliseconds;
    counted_.draftedTokens += batch.draftedTokens;
    counted_.acceptedDraftTokens += batch.acceptedDraftTokens;
  }
}

inline RuntimeMetricsSnapshot RuntimeMetrics::snapshot() const {
  RuntimeMetricsSnapshot result = counted_;
  const LatencyPercentiles ttft = percentiles(ttftMilliseconds_);
  result.ttftP50Milliseconds = ttft.p50;
  result.ttftP95Milliseconds = ttft.p95;
  result.ttftSamples = static_cast<uint32_t>(ttftMilliseconds_.size());
  const LatencyPercentiles itl = percentiles(itlMilliseconds_);
  result.itlP50Milliseconds = itl.p50;
  result.itlP95Milliseconds = itl.p95;
  result.itlSamples = static_cast<uint32_t>(itlMilliseconds_.size());
  result.decodeGap = decodeGaps_.snapshot();
  for (size_t part = 0; part < engine::kTtftParts; ++part)
    result.ttftParts[part] = ttftParts_[part].snapshot();
  if (result.prefillWallMilliseconds > 0.0)
    result.prefillTokensPerSecond = double(result.prefillInputTokens) * 1000.0 / result.prefillWallMilliseconds;
  if (result.decodeWallMilliseconds > 0.0)
    result.decodeTokensPerSecond = double(result.decodeOutputTokens) * 1000.0 / result.decodeWallMilliseconds;
  if (result.draftedTokens)
    result.draftAcceptanceRate = double(result.acceptedDraftTokens) / double(result.draftedTokens);
  return result;
}

inline void RuntimeMetrics::append(std::deque<double> &samples, double value) {
  if (samples.size() == kLatencyWindow)
    samples.pop_front();
  samples.push_back(value);
}

// O(n): p95 first, so that p50 only needs selecting within the part below it.
inline RuntimeMetrics::LatencyPercentiles
RuntimeMetrics::percentiles(const std::deque<double> &samples) const {
  if (samples.empty())
    return {};
  percentileScratch_.assign(samples.begin(), samples.end());
  // The nearest-rank index of a fraction in the sorted window.
  const auto indexOf = [&](double fraction) {
    return static_cast<ptrdiff_t>(std::ceil(fraction * double(samples.size()))) - 1;
  };
  const ptrdiff_t p50 = indexOf(0.50), p95 = indexOf(0.95);
  const auto first = percentileScratch_.begin();
  std::nth_element(first, first + p95, percentileScratch_.end());
  if (p50 < p95)
    std::nth_element(first, first + p50, first + p95);
  return {first[p50], first[p95]};
}

} // namespace splash::engine
