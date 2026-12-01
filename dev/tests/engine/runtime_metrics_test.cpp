#include "EngineTestSupport.hpp"
#include "TestChecks.hpp"
#include "TestEngine.hpp"
#include "TestExecutor.hpp"
#include "TestKvPool.hpp"
#include "TestMetalMemory.hpp"
#include "engine/Engine.hpp"
#include "engine/RuntimeMetrics.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

using namespace splash;
using namespace splash::engine;

using splash::test::rejects;
using splash::test::require;

bool close(double left, double right) { return std::abs(left - right) < 1e-9; }

void testLatencyWindowAndThroughput() {
  RuntimeMetrics metrics(3);
  for (uint64_t id = 1; id <= 4; ++id) {
    double submitted = double(id) * 100.0;
    const double first = submitted + double(id) * 10.0;
    metrics.tokens(submitted, std::nullopt, 1, first);
    metrics.tokens(submitted, first, 2, first + 8.0);
  }

  metrics.batchCompleted(WorkKind::Prefill, 1, 1000, 0, 0, 0, 100.0, 110.0);
  metrics.batchCompleted(WorkKind::Decode, 4, 0, 8, 28, 4, 40.0, 45.0);
  metrics.capacityFailed();
  metrics.metalFailed();

  RuntimeMetricsSnapshot snapshot = metrics.snapshot();
  require(close(snapshot.ttftP50Milliseconds, 30.0) &&
              close(snapshot.ttftP95Milliseconds, 40.0) &&
              snapshot.ttftSamples == 3,
          "bounded TTFT percentile window is incorrect");
  require(close(snapshot.itlP50Milliseconds, 4.0) &&
              close(snapshot.itlP95Milliseconds, 4.0) &&
              snapshot.itlSamples == 3,
          "per-token ITL samples are incorrect");
  require(close(snapshot.prefillTokensPerSecond, 10000.0) &&
              close(snapshot.decodeTokensPerSecond, 200.0) &&
              snapshot.prefillInputTokens == 1000 &&
              close(snapshot.prefillWallMilliseconds, 100.0) &&
              snapshot.decodeOutputTokens == 8 &&
              close(snapshot.decodeWallMilliseconds, 40.0),
          "batch throughput metrics are incorrect");
  require(close(snapshot.decodeCycleMilliseconds, 45.0),
          "the decode cycle did not count decode commands alone");
  require(snapshot.draftedTokens == 28 && snapshot.acceptedDraftTokens == 4 &&
              close(snapshot.draftAcceptanceRate, 1.0 / 7.0) &&
              snapshot.capacityFailures == 1 && snapshot.metalFailures == 1,
          "lifetime runtime counters are incorrect");
  require(snapshot.currentPrefillBatch.valid &&
              snapshot.currentPrefillBatch.width == 1 &&
              snapshot.currentPrefillBatch.inputTokens == 1000 &&
              close(snapshot.currentPrefillBatch.tokensPerSecond, 10000.0) &&
              snapshot.currentDecodeBatch.valid &&
              snapshot.currentDecodeBatch.width == 4 &&
              snapshot.currentDecodeBatch.outputTokens == 8 &&
              snapshot.currentDecodeBatch.draftedTokens == 28 &&
              snapshot.currentDecodeBatch.acceptedDraftTokens == 4 &&
              close(snapshot.currentDecodeBatch.tokensPerSecond, 200.0),
          "current prefill/decode batch samples are incomplete");
}

constexpr uint32_t kSelectionWindow = 4096;

// The sort-based nearest-rank formula the selection must reproduce exactly.
double sortedPercentile(std::vector<double> samples, double fraction) {
  if (samples.empty())
    return 0.0;
  std::sort(samples.begin(), samples.end());
  const size_t index =
      static_cast<size_t>(std::ceil(fraction * samples.size())) - 1;
  return samples[std::min(index, samples.size() - 1)];
}

// Records one TTFT and one ITL sample with the given latencies.
void recordLatencies(RuntimeMetrics &metrics, double ttft, double itl) {
  metrics.tokens(0.0, std::nullopt, 1, ttft);
  metrics.tokens(0.0, 0.0, 1, itl);
}

// Quarter-millisecond steps over a narrow range, so windows carry ties.
double randomLatency(std::mt19937 &generator) {
  std::uniform_int_distribution<int> quarters(0, 400);
  return double(quarters(generator)) / 4.0;
}

// Whether a snapshot's percentiles equal the sorted reference over the
// samples its window holds.
bool matchesSortedPercentiles(const RuntimeMetricsSnapshot &snapshot,
                              const std::vector<double> &ttft,
                              const std::vector<double> &itl) {
  return snapshot.ttftP50Milliseconds == sortedPercentile(ttft, 0.50) &&
         snapshot.ttftP95Milliseconds == sortedPercentile(ttft, 0.95) &&
         snapshot.itlP50Milliseconds == sortedPercentile(itl, 0.50) &&
         snapshot.itlP95Milliseconds == sortedPercentile(itl, 0.95);
}

void testSelectionMatchesSortedPercentiles() {
  for (const uint32_t seed : {20261019u, 1u, 77u}) {
    std::mt19937 generator(seed);
    for (const size_t size : {size_t(1), size_t(2), size_t(3), size_t(19),
                              size_t(20), size_t(kSelectionWindow)}) {
      RuntimeMetrics metrics(kSelectionWindow);
      std::vector<double> ttft;
      std::vector<double> itl;
      for (size_t sample = 0; sample < size; ++sample) {
        ttft.push_back(randomLatency(generator));
        itl.push_back(randomLatency(generator));
        recordLatencies(metrics, ttft.back(), itl.back());
      }

      require(matchesSortedPercentiles(metrics.snapshot(), ttft, itl),
              "selected percentiles differ from the sorted reference");
    }
  }
}

// Once the window is full each sample drops the oldest; the selection must
// follow the samples the window still holds.
void testSelectionFollowsTheWrappedWindow() {
  constexpr uint32_t kWindow = 20;
  std::mt19937 generator(5);
  RuntimeMetrics metrics(kWindow);
  std::vector<double> ttft;
  std::vector<double> itl;
  for (size_t sample = 0; sample < 3 * kWindow + 7; ++sample) {
    ttft.push_back(randomLatency(generator));
    itl.push_back(randomLatency(generator));
    recordLatencies(metrics, ttft.back(), itl.back());
    if (ttft.size() > kWindow) {
      ttft.erase(ttft.begin());
      itl.erase(itl.begin());
    }

    require(matchesSortedPercentiles(metrics.snapshot(), ttft, itl),
            "selected percentiles differ after the window wrapped");
  }
}

void testPollsNeverGrowScratch() {
  std::mt19937 generator(7);
  RuntimeMetrics metrics(kSelectionWindow);
  const size_t reserved = metrics.percentileScratchCapacity();
  require(reserved >= kSelectionWindow,
          "percentile scratch is not reserved to the window");

  for (size_t sample = 0; sample < kSelectionWindow + 64; ++sample) {
    recordLatencies(metrics, randomLatency(generator),
                    randomLatency(generator));
    if (sample % 512 == 0 || sample >= kSelectionWindow - 1)
      static_cast<void>(metrics.snapshot());
    require(metrics.percentileScratchCapacity() == reserved,
            "a percentile poll reallocated the scratch");
  }
}

// A request's gap between two token events is the whole interval, however
// many tokens the later event carries; its ITL divides the interval by them.
// The first event is its TTFT, not a gap.
void testDecodeGapIsTheWholeInterval() {
  RuntimeMetrics metrics;
  metrics.tokens(0.0, std::nullopt, 1, 500.0);
  metrics.tokens(0.0, 500.0, 4, 1500.0);
  const RuntimeMetricsSnapshot snapshot = metrics.snapshot();
  require(snapshot.decodeGap.count == 1 && close(snapshot.decodeGap.maximumMilliseconds, 1000.0) &&
              close(snapshot.decodeGap.totalMilliseconds, 1000.0),
          "the decode gap is not the whole interval between token events");
  require(snapshot.itlSamples == 1 && close(snapshot.itlP50Milliseconds, 250.0),
          "the ITL does not divide the interval by the event's tokens");
}

// Each tick that submits a command records its host time, from its first
// planning call to the submission; a tick that only takes a command's
// completion plans nothing and records none.
void testTickHostTimeIsRecorded() {
  test::TestKvStorage storage(64, 4096, 4);
  KvPool pool(storage, 0);
  Cache cache(pool, nullptr, nullptr);
  test::Executor model;
  test::Events events;
  Engine engine(test::engineConfig(), cache, model, events);
  test::guardReleases(storage, engine);
  engine.submit(test::request(1, std::vector<uint32_t>(64, 7)));
  static_cast<void>(engine.tick(1));
  require(engine.commandInFlight() && engine.snapshot().tickHostMilliseconds.count == 1,
          "the tick that submitted a command did not record its host time");
  test::runUntilIdle(engine);
  require(engine.snapshot().tickHostMilliseconds.count == events.cycles.size(),
          "the ticks' host times are not one per command submitted");
}

// Percentiles over a window that holds no sample are refused at construction.
void testEmptyLatencyWindowIsRefused() {
  rejects([] { RuntimeMetrics metrics(0); }, "the latency window must hold a sample",
          "metrics with an empty latency window were built");
}

void testValidation() {
  RuntimeMetrics metrics;
  rejects([&] { metrics.tokens(10.0, 20.0, 1, 19.0); }, "metrics token clock moved backwards",
          "backwards token metrics were accepted");
}

} // namespace

int main() {
  try {
    testLatencyWindowAndThroughput();
    testSelectionMatchesSortedPercentiles();
    testSelectionFollowsTheWrappedWindow();
    testPollsNeverGrowScratch();
    testDecodeGapIsTheWholeInterval();
    testTickHostTimeIsRecorded();
    testEmptyLatencyWindowIsRefused();
    testValidation();
    std::cout << "runtime metrics tests passed\n";
    return EXIT_SUCCESS;
  } catch (const std::exception &error) {
    std::cerr << "runtime metrics test failed: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
}
