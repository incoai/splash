#include "model/Model.hpp"

#include <algorithm>
#include <stdexcept>

namespace splash {
DraftContextPlan
planDraftContext(uint32_t replayBegin, uint32_t replayEnd,
                 std::span<const uint32_t> materializationBoundaries) {
  if (replayEnd < replayBegin) {
    throw std::invalid_argument("draft replay range is reversed");
  }

  uint32_t previousMaterialization = 0;
  for (uint32_t boundary : materializationBoundaries) {
    if (boundary <= replayBegin || boundary > replayEnd) {
      throw std::invalid_argument(
          "draft materialization boundary is outside replay range");
    }
    if (boundary <= previousMaterialization) {
      throw std::invalid_argument(
          "draft materialization boundaries are not sorted and unique");
    }
    previousMaterialization = boundary;
  }

  DraftContextPlan result;
  result.replayBegin = replayBegin;
  result.replayEnd = replayEnd;

  constexpr uint32_t window = model::ExecutionLimits::draftContextTokens;
  const auto addBoundary = [&](uint32_t boundary) {
    // The state before this one, 0 for none. Within a window of it the draft goes on; past one it starts anew.
    const uint32_t state = result.boundaries.empty() ? replayBegin : result.boundaries.back().boundary;
    const bool continues = state && boundary - state < window;
    const uint32_t captureBegin = continues ? state : boundary - std::min(boundary, window);
    if (captureBegin < boundary) {
      if (continues && !result.captureSpans.empty())
        result.captureSpans.back().end = boundary;
      else
        result.captureSpans.push_back({captureBegin, boundary, !continues});
    }
    result.boundaries.push_back({boundary, captureBegin});
  };

  // A cache state at prompt end is the active state itself: do not build it twice.
  for (uint32_t boundary : materializationBoundaries) {
    if (boundary < replayEnd)
      addBoundary(boundary);
  }
  addBoundary(replayEnd);

  result.restoresDraftState =
      replayBegin != 0 &&
      result.boundaries.front().boundary - replayBegin < window;
  return result;
}

std::vector<DispatchDraftCaptureSpan>
draftCaptureSpansForDispatch(const DraftContextPlan &plan,
                             uint32_t dispatchBegin, uint32_t dispatchEnd) {
  if (dispatchEnd < dispatchBegin || dispatchBegin < plan.replayBegin ||
      dispatchEnd > plan.replayEnd ||
      dispatchEnd - dispatchBegin >
          model::ExecutionLimits::prefillTokenBudget) {
    throw std::invalid_argument("invalid target-prefill dispatch range");
  }

  std::vector<DispatchDraftCaptureSpan> result;
  uint32_t compactRow = 0;
  for (const DraftCaptureSpan &span : plan.captureSpans) {
    const uint32_t begin = std::max(span.begin, dispatchBegin);
    const uint32_t end = std::min(span.end, dispatchEnd);
    if (begin >= end)
      continue;
    // The rows before the prompt's end's captures are those of cached states.
    const uint32_t activeRows = end - std::clamp(plan.boundaries.back().captureBegin, begin, end);
    result.push_back({begin, end, compactRow, span.resetDraftState && begin == span.begin, activeRows,
                      end - begin - activeRows});
    compactRow += end - begin;
  }
  return result;
}

uint32_t draftCaptureReach(const DraftContextPlan &plan, uint32_t begin, uint32_t rows) noexcept {
  uint32_t room = model::ExecutionLimits::commandCaptureRows;
  const uint64_t end = uint64_t{begin} + rows;
  for (const DraftCaptureSpan &span : plan.captureSpans) {
    const uint64_t from = std::max(span.begin, begin), to = std::min<uint64_t>(span.end, end);
    if (from >= to)
      continue;
    if (to - from > room)
      return static_cast<uint32_t>(from - begin) + room;
    room -= static_cast<uint32_t>(to - from);
  }
  return rows;
}

} // namespace splash
