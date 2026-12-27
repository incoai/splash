#pragma once

#include "model/StepCosts.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace splash::model {

// A depth is tested only when its prefix survived. A rejection at the
// first token says nothing about the second and third tokens.
template <uint32_t Depths> class DraftAcceptance final {
  static_assert(Depths > 0, "a lane drafts at least one row");

public:
  DraftAcceptance() {
    // Two prior trials at 75% decay along with later observations.
    trials_.fill(2.0);
    kept_.fill(1.5);
  }

  void observe(uint32_t drafted, uint32_t accepted) {
    for (uint32_t j = 0; j < std::min<uint32_t>(drafted, Depths) && j <= accepted; ++j) {
      trials_[j] = 0.85 * trials_[j] + 1.0;
      kept_[j] = 0.85 * kept_[j] + (j < accepted ? 1.0 : 0.0);
    }
  }

  [[nodiscard]] double conditional(uint32_t j) const {
    const uint32_t idx = std::min<uint32_t>(j, Depths - 1);
    return kept_[idx] / trials_[idx];
  }

private:
  std::array<double, Depths> trials_, kept_;
};

// A cycle pays for one anchor per lane and a prefix of at most one chain
// per lane. The longest MTP prefix sets the number of sequential passes.
class RowCosts final {
public:
  static constexpr uint32_t kBlockRows = StepCosts::kNarrowCap;
  static constexpr uint32_t kDepths = 4; // Direct or copy-only, then one to three predictor passes.
  static constexpr uint32_t kExploreCycles = 16;

  struct Chain {
    uint32_t count = 0;
    double survival = 1.0;
    std::array<double, kBlockRows> expected{};

    void append(double conditional) {
      if (count + 1 >= kBlockRows) return;
      survival *= conditional;
      expected[count + 1] = expected[count] + survival;
      ++count;
    }
  };
  struct Options {
    Chain draft, lookup;
  };
  struct Pick {
    uint32_t depth = 0;
    bool lookup = false;
  };
  struct Plan {
    std::vector<Pick> picks;
    uint32_t rows = 0;
    uint32_t maxDepth = 0;
    double milliseconds = 0.0;
  };

  explicit RowCosts(uint32_t lanes, bool externalDraft = false)
      : lines_(kDepths, CostLine(lanes, kClasses)), externalDraft_(externalDraft) {
    widths_.reserve(lanes);
    for (uint32_t w = 1; w <= lanes; ++w) widths_.emplace_back(w);
  }

  // A lane can offer both a copied chain and a draft. Sorting individual
  // tokens could splice them together. For each row count and predictor
  // depth keep the best whole prefixes. Descending row order means each
  // lane contributes once; depth zero keeps its anchor.
  [[nodiscard]] Plan choose(std::span<const Options> lanes, uint32_t capacity, bool constrained,
                            double boundMilliseconds = std::numeric_limits<double>::infinity()) {
    if (lanes.empty()) return {};
    const auto n = static_cast<uint32_t>(lanes.size());
    if (n > widths_.size()) return {std::vector<Pick>(n), n, 0, 0.0};
    auto &width = widths_[n - 1];
    const bool bounded = std::isfinite(boundMilliseconds);
    const bool explore = !bounded && ++width.cycles % kExploreCycles == 0;
    // One MTP lane has just one row count per depth. Price each prefix
    // promptly, then revisit the full chain to keep testing deeper drafts.
    if (n == 1 && !bounded && !externalDraft_ && !lanes[0].lookup.count) {
      for (uint32_t k = std::min<uint32_t>(lanes[0].draft.count, kDepths - 1); k > 0; --k) {
        const auto &entry = width.at(constrained, k, k + 1);
        if (k + 1 > capacity || (!explore && entry.samples)) continue;
        Plan probe{std::vector<Pick>(1), k + 1, k, entry.ms};
        probe.picks[0].depth = k;
        return probe;
      }
    }
    // Measure the anchors themselves before extrapolating back from drafts.
    // A waiting prompt or an available copy chain takes precedence.
    if (!bounded && n >= 4 && !width.at(constrained, 0, n).samples &&
        std::ranges::none_of(lanes, [](const Options &lane) { return lane.lookup.count > 0; }))
      return {std::vector<Pick>(n), n, 0, 0.0};

    const uint32_t limit = std::max(n, std::min(capacity, n * kBlockRows));
    const size_t rowSpan = size_t{limit} + 1;
    const size_t layerStates = rowSpan * kDepths;
    dp_.assign(layerStates, 0.0);
    back_.resize(size_t{n} * layerStates);
    auto stateIdx = [](uint32_t rows, uint32_t depth) noexcept -> size_t { return size_t{rows} * kDepths + depth; };
    dp_[stateIdx(n, 0)] = double(n);
    uint32_t most = n;
    for (uint32_t i = 0; i < n; ++i) {
      Backptr *layerBack = back_.data() + size_t{i} * layerStates;
      for (uint32_t rows = n; rows <= most; ++rows) {
        for (uint32_t depth = 0; depth < kDepths; ++depth) {
          layerBack[stateIdx(rows, depth)] = {static_cast<uint16_t>(rows), static_cast<uint8_t>(depth), 0u, 0u};
        }
      }
      for (uint32_t rows = most; rows >= n; --rows) {
        for (uint32_t depth = 0; depth < kDepths; ++depth) {
          const double fromTokens = dp_[stateIdx(rows, depth)];
          if (!fromTokens) continue;
          auto extend = [&](const Chain &chain, bool lookup) {
            for (uint32_t k = 1; k <= chain.count && rows + k <= limit; ++k) {
              // DFlash proposes the whole chain in a single pass.
              const uint32_t passes = lookup ? 0u : externalDraft_ ? 1u : k;
              if (passes >= kDepths) break;
              const uint32_t nextDepth = std::max(depth, passes);
              const size_t toIdx = stateIdx(rows + k, nextDepth);
              const double tokens = fromTokens + chain.expected[k];
              if (tokens <= dp_[toIdx]) continue;
              dp_[toIdx] = tokens;
              layerBack[toIdx] = {static_cast<uint16_t>(rows), static_cast<uint8_t>(depth), static_cast<uint8_t>(k),
                                  static_cast<uint8_t>(lookup ? 1u : 0u)};
            }
          };
          extend(lanes[i].lookup, true);
          extend(lanes[i].draft, false);
        }
      }
      most = std::min(limit, most + std::max(lanes[i].draft.count, lanes[i].lookup.count));
    }

    // Until a depth has its own fit, borrow the next deeper one if priced,
    // otherwise the deepest measured one. Never mix their observations.
    std::array<std::optional<std::pair<double, double>>, kDepths> fits;
    for (uint32_t d = 0; d < kDepths; ++d) fits[d] = lines_[d].line(n, constrained);
    for (uint32_t d = kDepths - 1; d > 0; --d)
      if (!fits[d - 1]) fits[d - 1] = fits[d];
    for (uint32_t d = 1; d < kDepths; ++d)
      if (!fits[d]) fits[d] = fits[d - 1];
    uint32_t bestRows = n;
    uint32_t bestDepth = 0;
    double bestMs = 0.0;
    double bestRate = -1.0;
    uint32_t fewest = UINT32_MAX;
    for (uint32_t rows = n; rows <= most; ++rows) {
      for (uint32_t depth = 0; depth < kDepths; ++depth) {
        const double tokens = dp_[stateIdx(rows, depth)];
        if (!tokens) continue;
        const auto &entry = width.at(constrained, depth, rows);
        const auto &fit = fits[depth];
        const double ms = entry.samples ? entry.ms : fit ? fit->first + fit->second * rows : 0.0;
        // A kernel change can make a later row count cheaper. Skip, don't
        // stop. Anchors always run, even before the first bounded sample.
        if (bounded && rows > n && (ms <= 0.0 || ms > boundMilliseconds)) continue;
        const double rate = tokens / (ms > 0.0 ? ms : CostLine::seed(n, rows));
        if (explore ? entry.samples >= fewest : rate <= bestRate) continue;
        bestRate = rate;
        fewest = entry.samples;
        bestRows = rows;
        bestDepth = depth;
        bestMs = ms;
      }
    }

    Plan plan{std::vector<Pick>(n), bestRows, bestDepth, bestMs};
    uint32_t curRows = bestRows;
    uint32_t curDepth = bestDepth;
    for (uint32_t i = n; i-- > 0;) {
      const Backptr bp = back_[size_t{i} * layerStates + stateIdx(curRows, curDepth)];
      plan.picks[i] = {bp.pickDepth, bp.lookup != 0};
      curRows = bp.prevRows;
      curDepth = bp.prevDepth;
    }
    return plan;
  }

  void observe(uint32_t lanes, bool constrained, const Plan &plan, uint32_t tokens, double milliseconds) {
    if (!lanes || lanes > widths_.size() || plan.maxDepth >= kDepths || plan.rows < lanes ||
        plan.rows > lanes * kBlockRows || tokens < lanes || tokens > plan.rows || !(milliseconds > 0.0) ||
        !std::isfinite(milliseconds))
      return;
    lines_[plan.maxDepth].observe(lanes, constrained, plan.rows, tokens, milliseconds);
    auto &entry = widths_[lanes - 1].at(constrained, plan.maxDepth, plan.rows);
    entry.ms = entry.samples ? entry.ms + 0.25 * (milliseconds - entry.ms) : milliseconds;
    ++entry.samples;
  }

  [[nodiscard]] uint64_t samples() const noexcept {
    uint64_t total = 0;
    for (const auto &width : widths_)
      for (const auto &entry : width.costs) total += entry.samples;
    return total;
  }

private:
  static constexpr std::array<uint32_t, 5> kClasses{1, 2, 5, 9, 128};
  struct Entry {
    double ms = 0.0;
    uint32_t samples = 0;
  };
  struct Width {
    uint32_t rowSpan = 0;
    std::vector<Entry> costs;
    uint32_t cycles = 0;

    explicit Width(uint32_t widthLanes)
        : rowSpan(widthLanes * kBlockRows + 1), costs(size_t{2} * kDepths * rowSpan) {}

    Entry &at(bool constrained, uint32_t depth, uint32_t rows) noexcept {
      return costs[(size_t{constrained ? 1u : 0u} * kDepths + depth) * rowSpan + rows];
    }
    const Entry &at(bool constrained, uint32_t depth, uint32_t rows) const noexcept {
      return costs[(size_t{constrained ? 1u : 0u} * kDepths + depth) * rowSpan + rows];
    }
  };
  struct Backptr {
    uint16_t prevRows = 0;
    uint8_t prevDepth = 0;
    uint8_t pickDepth = 0;
    uint8_t lookup = 0;
  };
  std::vector<Width> widths_;
  std::vector<CostLine> lines_;
  bool externalDraft_;
  std::vector<double> dp_;
  std::vector<Backptr> back_;
};

} // namespace splash::model
