#include "TestChecks.hpp"
#include "TestRegistry.hpp"
#include "model/Model.hpp"
#include "benchmarks/DraftRestore.hpp"
#include "benchmarks/PrefillWork.hpp"
#include "engine/Engine.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <initializer_list>
#include <stdexcept>
#include <vector>

using namespace splash;
using benchmark::draftContextRows;

namespace {

constexpr std::string_view testArea = "draft-context-plan";

using splash::test::rejects;
using splash::test::require;

DraftContextPlan activePlan(uint32_t replayBegin, uint32_t replayEnd) {
  return planDraftContext(replayBegin, replayEnd, {});
}

DraftContextPlan
cachedPlan(uint32_t replayBegin, uint32_t replayEnd,
           std::initializer_list<uint32_t> materializationBoundaries) {
  return planDraftContext(
      replayBegin, replayEnd,
      {materializationBoundaries.begin(), materializationBoundaries.size()});
}

// The rows of the prompt's end, the last boundary, and those of the cached states before it.
uint64_t activeRows(const DraftContextPlan &plan) {
  return plan.boundaries.back().boundary - plan.boundaries.back().captureBegin;
}
uint64_t cachedRows(const DraftContextPlan &plan) {
  uint64_t rows = 0;
  for (const DraftBoundaryPlan &boundary : plan.boundaries)
    rows += boundary.boundary - boundary.captureBegin;
  return rows - activeRows(plan);
}

uint32_t resets(const DraftContextPlan &plan) {
  return static_cast<uint32_t>(std::count_if(
      plan.captureSpans.begin(), plan.captureSpans.end(),
      [](const DraftCaptureSpan &span) { return span.resetDraftState; }));
}

TEST(ColdLengths) {
  constexpr std::array<uint32_t, 12> lengths{0,  1,    7,    8,    31,   32,
                                             33, 2047, 2048, 2049, 4096, 10000};
  for (uint32_t length : lengths) {
    const auto plan = activePlan(0, length);
    require(draftContextRows(plan) == std::min<uint32_t>(length, 2048),
            "cold draft window was not clipped to 2048 rows");
    require(resets(plan) == (length ? 1U : 0U),
            "cold draft state reset count is wrong");
  }
}

TEST(PartialHit) {
  {
    const auto plan = activePlan(4096, 5000);
    require(plan.captureSpans.size() == 1, "short suffix lost capture span");
    require(plan.captureSpans[0].begin == 4096 &&
                plan.captureSpans[0].end == 5000 &&
                !plan.captureSpans[0].resetDraftState,
            "short suffix did not continue restored draft state");
    require(draftContextRows(plan) == 904,
            "short suffix processed more than actual suffix rows");
    require(plan.restoresDraftState,
            "short suffix incorrectly skipped restored state");
  }
  {
    const auto plan = activePlan(4096, 8192);
    require(plan.captureSpans.size() == 1, "long suffix lost capture span");
    require(plan.captureSpans[0].begin == 6144 &&
                plan.captureSpans[0].end == 8192 &&
                plan.captureSpans[0].resetDraftState,
            "long suffix did not rebuild only its final window");
    require(draftContextRows(plan) == 2048,
            "long suffix did not clip draft work");
    require(!plan.restoresDraftState,
            "long suffix copied a state it necessarily overwrites");
  }
}

TEST(FinalFullBlockBound) {
  const auto plan = cachedPlan(0, 10000, {9984});
  require(plan.captureSpans.size() == 1,
          "nearby final boundaries should share one capture span");
  require(plan.captureSpans[0].begin == 7936 &&
              plan.captureSpans[0].end == 10000,
          "10K final/full-block window is wrong");
  require(draftContextRows(plan) == 2064,
          "10K final/full-block work exceeded the planned window");
  require(draftContextRows(plan) <= 2079,
          "ordinary 10K draft work exceeded W+31 rows");

  // Exact lookup backs off one input block from an aligned prompt end, and both states then need W + 32 rows.
  const auto aligned = cachedPlan(0, 4096, {4064});
  require(draftContextRows(aligned) == 2080,
          "Page32-aligned prompt lost a required draft-context row");
}

TEST(BenchmarkWorkIncludesRecoveryPoints) {
  const uint32_t interval = engine::kPrefillCheckpointTokens;
  using benchmark::expectedDraftContextRows;
  // No checkpoint within one prefill chunk of an end: not 8192 before 9984, nor 12288 before 14080.
  require(expectedDraftContextRows(10000, interval) == 4112,
          "10K cold benchmark omitted rolling recovery windows");
  require(expectedDraftContextRows(14096, interval, 9984) == 2064,
          "4K suffix benchmark planned a checkpoint within a chunk of an end");
  require(expectedDraftContextRows(14096, interval) == 6160,
          "partial-hit benchmark confused cold work with restored work");
  require(expectedDraftContextRows(10000, 0) == 2064 &&
              expectedDraftContextRows(2048, interval) == 2048 &&
              expectedDraftContextRows(10000, interval, 9984) == 16,
          "benchmark changed disabled, short, or exact-hit draft work");
}

TEST(JunctionDistancesAndReservation) {
  {
    const auto plan = cachedPlan(4096, 7000, {5000});
    require(
        plan.restoresDraftState,
        "near first junction discarded draft state needed for continuation");
  }
  {
    const auto plan = cachedPlan(0, 6000, {4096});
    require(plan.captureSpans.size() == 1 && plan.captureSpans[0].begin == 2048 &&
                plan.captureSpans[0].end == 6000,
            "near junction did not continue its materialized state");
    require(cachedRows(plan) == 2048 && activeRows(plan) == 1904,
            "near junction attribution is wrong");
  }
  {
    const auto plan = cachedPlan(0, 7000, {4096});
    require(plan.captureSpans.size() == 2,
            "far junction did not create a fresh final window");
    require(plan.captureSpans[0].begin == 2048 &&
                plan.captureSpans[0].end == 4096 &&
                plan.captureSpans[1].begin == 4952 &&
                plan.captureSpans[1].end == 7000,
            "far junction capture ranges are wrong");
  }
  {
    const auto plan = activePlan(0, 7000);
    require(plan.captureSpans.size() == 1 && plan.captureSpans[0].begin == 4952,
            "denied junction performed hidden draft work");
    require(cachedRows(plan) == 0,
            "denied junction was counted as materialization work");
  }
}

TEST(JunctionAndLatestReplayAreBothMaterialized) {
  const auto plan = cachedPlan(0, 10000, {4096, 9984});
  require(plan.boundaries.size() == 3,
          "two cache states and active end were not retained");
  require(plan.boundaries[0].boundary == 4096 && plan.boundaries[1].boundary == 9984 &&
              plan.boundaries[2].boundary == 10000,
          "cache-state boundaries are not ordered before active prompt end");
  require(plan.captureSpans.size() == 2 && plan.captureSpans[0].begin == 2048 &&
              plan.captureSpans[0].end == 4096 &&
              plan.captureSpans[1].begin == 7936 &&
              plan.captureSpans[1].end == 10000,
          "junction/latest draft windows were not planned minimally");
  require(cachedRows(plan) == 4096 && activeRows(plan) == 16 && draftContextRows(plan) == 4112,
          "two-boundary draft work attribution is wrong");
}

TEST(CompactDispatchCaptures) {
  const auto plan = cachedPlan(0, 7000, {4096});
  const auto first = draftCaptureSpansForDispatch(plan, 2000, 4000);
  require(first.size() == 1 && first[0].absoluteBegin == 2048 &&
              first[0].absoluteEnd == 4000 &&
              first[0].compactDestinationRow == 0 && first[0].resetDraftState &&
              first[0].activeRows == 0 && first[0].materializationRows == 1952,
          "first compact capture span is wrong");
  const auto middle = draftCaptureSpansForDispatch(plan, 4000, 6048);
  require(
      middle.size() == 2 && middle[0].absoluteBegin == 4000 &&
          middle[0].absoluteEnd == 4096 && !middle[0].resetDraftState &&
          middle[0].activeRows == 0 && middle[0].materializationRows == 96 &&
          middle[1].absoluteBegin == 4952 && middle[1].absoluteEnd == 6048 &&
          middle[1].compactDestinationRow == 96 && middle[1].resetDraftState &&
          middle[1].activeRows == 1096 && middle[1].materializationRows == 0,
      "two-span compact capture layout is wrong");
}

TEST(FourRaggedLanes) {
  constexpr std::array<uint32_t, 4> lengths{33, 2047, 2049, 10000};
  uint64_t capturedRows = 0;
  for (uint32_t length : lengths)
    capturedRows += draftContextRows(activePlan(0, length));
  require(capturedRows == 33 + 2047 + 2048 + 2048,
          "ragged lanes shared or padded draft capture rows");
}

TEST(SparseCheckpointWindowsAndShortResume) {
  const auto plan =
      cachedPlan(0, 33001, {8192, 16384, 24576, 32768, 32992});
  require(plan.captureSpans.size() == 4 && plan.boundaries.size() == 6,
          "sparse checkpoints were truncated to the old fixed plan size");
  require(draftContextRows(plan) == 4 * 2048 + 233 && cachedRows(plan) == 4 * 2048 + 224 && activeRows(plan) == 9,
          "sparse checkpoints rebuilt draft across uncaptured prompt gaps");
  uint64_t dispatchedRows = 0;
  for (uint32_t begin = 0; begin < 33001; begin += 1376) {
    const auto captures = draftCaptureSpansForDispatch(
        plan, begin, std::min<uint32_t>(begin + 1376, 33001));
    for (const auto &capture : captures)
      dispatchedRows += capture.absoluteEnd - capture.absoluteBegin;
  }
  require(dispatchedRows == draftContextRows(plan),
          "ragged dispatch lost or repeated a sparse draft capture");

  for (uint32_t suffix : {1U, 31U, 32U, 2047U, 2048U, 2049U}) {
    const auto resumed = activePlan(16384, 16384 + suffix);
    require(draftContextRows(resumed) == std::min(suffix, 2048U) &&
                resumed.restoresDraftState == (suffix < 2048),
            "checkpoint resume did not preserve the short-suffix draft window");
  }
}

TEST(CheckpointWindowsAcrossSmallDispatches) {
  const std::array plans{
      cachedPlan(0, 12321, {4096, 8192, 12288, 12320}),
      cachedPlan(8192, 14337, {8224, 10272, 14336}),
      cachedPlan(0, 65, {32, 64}),
  };
  constexpr uint32_t window = model::ExecutionLimits::draftContextTokens;
  for (const auto &plan : plans) {
    for (uint32_t budget : {64U, 256U, 1376U, 2048U}) {
      std::vector<uint32_t> state;
      for (uint32_t row = plan.replayBegin - std::min(plan.replayBegin, window);
           row < plan.replayBegin; ++row)
        state.push_back(row);

      uint32_t begin = plan.replayBegin;
      for (const auto &boundary : plan.boundaries) {
        while (begin < boundary.boundary) {
          const uint32_t end = std::min(begin + budget, boundary.boundary);
          for (const auto &capture : draftCaptureSpansForDispatch(plan, begin,
                                                                end)) {
            if (capture.resetDraftState)
              state.clear();
            for (uint32_t row = capture.absoluteBegin;
                 row < capture.absoluteEnd; ++row)
              state.push_back(row);
          }
          begin = end;
        }
        const uint32_t rows = std::min(boundary.boundary, window);
        require(state.size() >= rows,
                "small dispatches dropped a checkpoint's draft context");
        for (uint32_t row = 0; row < rows; ++row)
          require(state[state.size() - rows + row] ==
                      boundary.boundary - rows + row,
                  "checkpoint draft window contains stale or reordered rows");
      }
    }
  }
}

// A restored ring is continued exactly when the first boundary is within one window of the restore.
TEST(RestoresDraftStateFlag) {
  constexpr uint32_t window = model::ExecutionLimits::draftContextTokens;
  for (const auto &[plan, restores] :
       {std::pair{activePlan(4096, 4096 + window - 1), true},
        std::pair{activePlan(4096, 4096 + window), false},
        std::pair{cachedPlan(4096, 9000, {4096 + window - 1}), true},
        std::pair{cachedPlan(4096, 9000, {4096 + window}), false}}) {
    require(plan.restoresDraftState == restores &&
                plan.captureSpans.front().resetDraftState == !restores,
            "restored plan misjudged whether its draft ring continues");
  }
  for (const auto &plan : {activePlan(0, 1), activePlan(0, window - 1),
                           cachedPlan(0, 3 * window, {window})})
    require(!plan.restoresDraftState, "cold plan claimed a restored draft ring");
}

TEST(MatchedRestoreContexts) {
  const benchmark::DraftStep one{1, 1, {2}, {0.1F}}, two{0b101, 1, {2}, {0.1F}};
  // At offset 2 both have reached the same prefix in different numbers of
  // cycles. Offset 3 was a lookup on only one side. The equal anchor at 5
  // follows a mismatch and must never pair again.
  const benchmark::DraftTrace fresh{{1, 2, 3, 4, 5, 6}, {{0, two}, {2, one}, {3, {}}, {4, one}, {5, one}}};
  const benchmark::DraftTrace restored{{1, 2, 3, 4, 9, 6},
                                       {{0, one}, {1, one}, {2, one}, {3, one}, {4, one}, {5, one}}};
  const auto result = benchmark::compareDrafts(fresh, restored);
  require(result.diverged && result.common == 4 && result.paired == 2 && result.lookups == 1,
          "paired by cycle, lookup or anchor alone");
  const auto &first = result.depths.at(0);
  require(first.scored == 2 && first.freshRetained == 1 && !first.restoredRetained && first.changedRetention == 1,
          "miscounted the retained path");
}

TEST(RestoredRetentionChangesCanCancel) {
  const benchmark::DraftStep one{1, 1, {2}, {0.1F}}, two{0b101, 1, {2}, {0.1F}};
  const benchmark::DraftTrace fresh{{1, 2, 1, 2}, {{0, two}, {2, one}}};
  const benchmark::DraftTrace restored{{1, 2, 1, 2}, {{0, one}, {1, one}, {2, two}}};
  const auto first = benchmark::compareDrafts(fresh, restored).depths.at(0);
  require(first.freshRetained == 1 && first.restoredRetained == 1 && first.changedRetention == 2,
          "equal aggregate retention hid opposite changes");
}

TEST(RestoredSupportAndCensoring) {
  const benchmark::DraftStep left{0b1001, 2, {2, 4, 3, 5}, {1, 2, 3, 4}};
  const benchmark::DraftStep right{0b101, 2, {4, 2, 6, 5}, {2, 1.5F, 11, 4}};
  const benchmark::DraftTrace fresh{{1, 2, 3}, {{0, left}}};
  benchmark::DraftTrace restored{{1, 2}, {{0, right}}};
  const auto result = benchmark::compareDrafts(fresh, restored);
  require(!result.diverged && result.sharedScores == 3 && result.maxUnaryDelta == 0.5F,
          "compared scores of different tokens or counted a shorter trace as a fork");
  const auto &first = result.depths.at(0), &second = result.depths.at(1);
  require(!first.changedSupport && first.scored == 1 && first.freshSupport == 1 && first.restoredSupport == 1 &&
              second.changedSupport == 1 && !second.scored,
          "a permutation changed support or an unknown suffix counted as a miss");
  restored.answer.push_back(3);
  const auto scored = benchmark::compareDrafts(fresh, restored).depths.at(1);
  require(scored.scored == 1 && scored.freshSupport == 1 && !scored.restoredSupport &&
              !scored.freshRetained && !scored.restoredRetained,
          "treated a row mask as a path length or confused support with retention");
  restored.stopped = true;
  require(!benchmark::compareDrafts(fresh, restored).depths.at(1).scored,
          "a stop token counted as a failed proposal");
  restored.stopped = false;
  restored.steps.at(0).retainedRows = 1;
  require(!benchmark::compareDrafts(fresh, restored).depths.at(1).scored,
          "scored a depth only one path reached");
}

TEST(InvalidInputs) {
  const auto plan = activePlan(0, 4096);
  rejects([&] { (void)draftCaptureSpansForDispatch(plan, 0, 2049); },
          "invalid target-prefill dispatch range", "oversized dispatch was accepted");
  rejects([] { (void)cachedPlan(0, 4096, {2048, 1024}); },
          "draft materialization boundaries are not sorted and unique",
          "unsorted cache-state boundaries were accepted");
}

} // namespace

int main(int argc, char **argv) { return splash::test::runTests("draft-context-plan", argc, argv); }
