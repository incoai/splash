#pragma once

#include "model/StepCosts.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace splash::model {

// The measured cost of a decode cycle by its lanes and rows. A decode step's
// cost climbs in steps where its kernels change, and not with every row (on
// an M3 Ultra 4 and 5 rows both take about 60 ms, and 9 rows 110 against 115
// for 8), which a line through every row count (CostLine) prices as a steady
// slope. Depths is the most draft rows a lane takes, its predictor's depth.
template <uint32_t Depths> class RowCosts final {
  static_assert(Depths > 0, "a lane drafts at least one row");

public:
  static constexpr uint32_t kExploreCycles = 16;
  static constexpr double kWeight = 0.25;

  explicit RowCosts(uint32_t lanes)
      : lanes_(lanes), width_(lanes * StepCosts::kNarrowCap), costs_(size_t{lanes} * width_), cycles_(lanes) {}

  // A committed cycle of `lanes` lanes that verified `rows` rows in `milliseconds`.
  void observe(uint32_t lanes, uint32_t rows, double milliseconds) {
    if (!lanes || lanes > lanes_ || rows < lanes || rows > lanes * StepCosts::kNarrowCap || !(milliseconds > 0.0))
      return;
    Entry &e = entry(lanes, rows);
    e.milliseconds = e.samples ? e.milliseconds + kWeight * (milliseconds - e.milliseconds) : milliseconds;
    ++e.samples;
  }

  // The cycles the table holds as samples, over every lane count and row count.
  [[nodiscard]] uint64_t samples() const {
    uint64_t total = 0;
    for (const Entry &e : costs_) total += e.samples;
    return total;
  }

  // Each lane's draft rows for a cycle, its chances best first: of the cycles
  // that verify every anchor and the draft rows with the best chances, the one
  // with the most expected tokens per millisecond, a row count priced by its
  // own samples or else by the line, and among equals the fewest rows; with no
  // price, every row (StepCosts::kNarrowCap). While a prompt waits (a finite
  // bound), a row count with no price or priced past the bound is passed over
  // rather than ending the search, since samples need not climb with rows: a
  // larger count priced within the bound, by its samples or the line, still
  // runs and then has samples of its own. The anchors run whatever their
  // price. Every kExploreCycles-th cycle of a lane
  // count, unless bounded, takes the row count it has sampled least, so a
  // cheap row count the line prices high is found.
  std::vector<uint32_t> depths(std::span<const std::span<const float>> chances,
                               const std::optional<std::pair<double, double>> &line,
                               double boundMilliseconds = std::numeric_limits<double>::infinity()) {
    const auto lanes = static_cast<uint32_t>(chances.size());
    struct Draft {
      float chance;
      uint32_t lane;
    };
    std::vector<Draft> drafts;
    for (uint32_t lane = 0; lane < lanes; ++lane)
      for (const float chance : chances[lane]) drafts.push_back({chance, lane});
    std::ranges::stable_sort(drafts, std::ranges::greater{}, &Draft::chance);
    const auto most = static_cast<uint32_t>(drafts.size());
    uint32_t take = most;
    if (lanes && lanes <= lanes_ && lanes + most <= width_) {
      const bool bounded = std::isfinite(boundMilliseconds);
      if (++cycles_[lanes - 1] % kExploreCycles == 0 && !bounded) {
        uint32_t fewest = UINT32_MAX;
        for (uint32_t k = 0; k <= most; ++k)
          if (const uint32_t n = entry(lanes, lanes + k).samples; n < fewest) {
            fewest = n;
            take = k;
          }
      } else {
        double best = -1.0, expected = lanes;
        take = 0;
        for (uint32_t k = 0; k <= most; ++k) {
          if (k) expected += drafts[k - 1].chance;
          const Entry &e = entry(lanes, lanes + k);
          const double price = e.samples ? e.milliseconds : (line ? line->first + line->second * (lanes + k) : 0.0);
          if (!(price > 0.0)) {
            if (bounded) continue;
            take = most;
            break;
          }
          if (k && price > boundMilliseconds) continue;
          if (const double rate = expected / price; rate > best) {
            best = rate;
            take = k;
          }
        }
      }
    }
    std::vector<uint32_t> depth(lanes, 0);
    for (uint32_t k = 0; k < take; ++k) ++depth[drafts[k].lane];
    return depth;
  }

  // A lane's cycle that drafted `drafted` rows and kept `accepted` of them:
  // each row it tested, the first and each one whose rows before it were
  // accepted, counts toward its position's acceptance, over every lane.
  void noteAcceptance(uint32_t drafted, uint32_t accepted) {
    for (uint32_t d = 0; d < std::min<uint32_t>(drafted, kDepths) && d <= accepted; ++d) {
      tested_[d] = kPositionDecay * tested_[d] + 1.0;
      kept_[d] = kPositionDecay * kept_[d] + (d < accepted ? 1.0 : 0.0);
    }
  }
  // The chance a draft row at `depth` (from 1) is accepted where the rows
  // before it were, over every lane. A lane that drafts one row a cycle tests
  // only its first, so its own rate cannot price its deeper rows.
  [[nodiscard]] double conditional(uint32_t depth) const {
    const uint32_t d = std::min(depth, kDepths) - 1;
    return (kept_[d] + kPriorTrials * kPriorRate) / (tested_[d] + kPriorTrials);
  }

private:
  static constexpr uint32_t kDepths = Depths;
  static constexpr double kPositionDecay = 0.99;
  static constexpr double kPriorTrials = 2.0;
  static constexpr double kPriorRate = 0.75;
  struct Entry {
    double milliseconds = 0.0;
    uint32_t samples = 0;
  };
  Entry &entry(uint32_t lanes, uint32_t rows) { return costs_[size_t{lanes - 1} * width_ + (rows - 1)]; }
  uint32_t lanes_;
  uint32_t width_;
  std::vector<Entry> costs_;
  std::vector<uint32_t> cycles_;
  std::array<double, kDepths> tested_{};
  std::array<double, kDepths> kept_{};
};

} // namespace splash::model
