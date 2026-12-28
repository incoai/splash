#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <span>
#include <stdexcept>
#include <vector>

namespace splash::benchmark {

// A cycle starts at an anchor in the answer, not at its first proposal. Keep
// the lookup cycles too: their tokens belong to every subsequent prefix.
struct DraftStep final {
  uint32_t retainedRows = 0;
  size_t width = 0; // candidates per depth, zero for a lookup
  std::vector<uint32_t> candidates;
  std::vector<float> unary;
};

struct DraftTrace final {
  std::vector<uint32_t> answer;
  std::map<size_t, DraftStep> steps;
  bool stopped = false;

  // A stop token ends the path before its own KV row even if the tree contains it.
  size_t scorable() const { return answer.size() - (stopped && !answer.empty()); }
};

struct DraftDepth final {
  size_t changedSupport = 0, scored = 0;
  size_t freshSupport = 0, restoredSupport = 0;
  size_t freshRetained = 0, restoredRetained = 0, changedRetention = 0;
};

struct DraftComparison final {
  size_t common = 0, lookups = 0, paired = 0, sharedScores = 0;
  bool diverged = false;
  float maxUnaryDelta = 0;
  std::vector<DraftDepth> depths;
};

// Both runs start from the same prompt. Match the entire answer through the
// anchor, even when different trees got there in different numbers of steps.
inline DraftComparison compareDrafts(const DraftTrace &fresh, const DraftTrace &restored) {
  DraftComparison result;
  const auto [a, b] = std::ranges::mismatch(fresh.answer, restored.answer);
  result.common = a - fresh.answer.begin();
  result.diverged = a != fresh.answer.end() && b != restored.answer.end();
  const size_t scorable = std::min({result.common, fresh.scorable(), restored.scorable()});
  for (const auto &[offset, left] : fresh.steps) {
    if (offset >= result.common) break;
    const auto found = restored.steps.find(offset);
    if (found == restored.steps.end()) continue;
    const DraftStep &right = found->second;
    if (!left.width || !right.width) {
      ++result.lookups;
      continue;
    }
    const size_t width = left.width;
    const size_t depths = left.candidates.size() / width;
    if (!depths || left.candidates.size() != depths * width || right.width != width ||
        right.candidates.size() != left.candidates.size() || left.unary.size() != left.candidates.size() ||
        right.unary.size() != right.candidates.size() || (result.paired && result.depths.size() != depths))
      throw std::logic_error("inconsistent draft lattices");
    ++result.paired;
    result.depths.resize(depths);
    const size_t l = std::popcount(left.retainedRows), r = std::popcount(right.retainedRows);
    for (size_t d = 0; d < depths; ++d) {
      auto &counts = result.depths[d];
      const auto ids = [&](const DraftStep &step) {
        return std::span(step.candidates).subspan(d * width, width);
      };
      const auto x = ids(left), y = ids(right);
      // Compare scores by token, not rank. A permutation alone changes no support.
      bool changed = false;
      for (size_t i = 0; i < width; ++i) {
        const auto j = std::ranges::find(y, x[i]);
        if (j == y.end()) {
          changed = true;
          continue;
        }
        const float delta = std::abs(left.unary[d * width + i] - right.unary[d * width + (j - y.begin())]);
        if (!std::isfinite(delta)) throw std::runtime_error("non-finite draft score difference");
        result.maxUnaryDelta = std::max(result.maxUnaryDelta, delta);
        ++result.sharedScores;
      }
      counts.changedSupport += changed;
      // The target token must be known on both paths. Condition on both
      // having retained the anchor and all preceding proposals this cycle.
      const size_t depth = d + 1;
      if (offset + depth >= scorable || std::min(l, r) < depth) continue;
      ++counts.scored;
      const uint32_t target = fresh.answer[offset + depth];
      counts.freshSupport += std::ranges::find(x, target) != x.end();
      counts.restoredSupport += std::ranges::find(y, target) != y.end();
      counts.freshRetained += l > depth;
      counts.restoredRetained += r > depth;
      counts.changedRetention += (l > depth) != (r > depth);
    }
  }
  return result;
}

} // namespace splash::benchmark
