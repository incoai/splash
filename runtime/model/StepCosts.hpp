#pragma once

// The measured costs of a decode cycle's steps, and the step of the most expected accepted tokens per cost.

#include "DecayedSums.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "ops/LaneRows.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace splash::model {

class StepCosts final {
public:
  // The narrow lane cap, eight rows, and the wide one, a verify block.
  static constexpr uint32_t kNarrowCap = ops::kNarrowLaneRows;
  static constexpr uint32_t kWideCap = SPLASH_TARGET_VERIFY_ROWS;
  static constexpr uint32_t kReplays = 3;
  // How far a recalled table may lie above a step timed now before the start measures anew.
  static constexpr double kStale = 0.2;
  static constexpr double kContextDecay = 1.0 - 1.0 / 64.0;

  // `classes`: the fewest rows of each kernel class. `rising`: a class's cost rises with its rows, as a MoE target's.
  // `between`: the classes whose points are derived, not measured.
  StepCosts(uint32_t lanes, std::span<const uint32_t> classes, uint32_t mostRows, bool rising,
            std::span<const uint32_t> between = {});

  // The cost of a step of `last` rows. A step inside a point that `rises` costs the line from the point before it, and
  // a `derived` point the line between the measured points like it; `opens` marks a class's first rows.
  struct Point final {
    uint32_t first = 0;
    uint32_t last = 0;
    uint32_t cap = 0;
    double milliseconds = 0.0;
    bool rises = false;
    bool opens = false;
    bool derived = false;
    [[nodiscard]] bool alike(const Point &other) const noexcept { return cap == other.cap && opens == other.opens; }
  };
  // In rising rows and, at equal rows, rising caps.
  [[nodiscard]] std::span<const Point> points(uint32_t lanes) const;
  // The steps that measure the points, in their order, the derived ones left out.
  [[nodiscard]] std::vector<ops::StepRows> steps(uint32_t lanes) const;
  // The steps of the level check: the largest one, kReplays times.
  [[nodiscard]] std::vector<ops::StepRows> levelSteps(uint32_t lanes) const;
  static uint32_t laneBlocks(std::span<const ops::StepRows> steps);
  // Throws where a measured width's lanes, laid from block `firstBlock`, run past `runwayBlocks` blocks.
  void requireRunway(uint32_t firstBlock, uint32_t runwayBlocks) const;
  // `replays[r][s]`: the wall milliseconds of replay r of step s (steps).
  void measure(uint32_t lanes, std::span<const std::vector<double>> replays);
  // The table's cost of the largest step over the median of `replays`, that step's wall milliseconds now.
  [[nodiscard]] double level(uint32_t lanes, std::span<const double> replays) const;
  [[nodiscard]] static bool stale(double level) noexcept { return level > 1.0 + kStale; }
  void forget();
  [[nodiscard]] bool measured(uint32_t lanes) const;
  [[nodiscard]] std::string text(uint32_t lanes) const;
  // The measured tables in one line, "LANES=" before each one's text().
  [[nodiscard]] std::string text() const;
  // Takes back a line of text(); a table that names other points leaves its lane count unmeasured.
  void recall(std::string_view line);

  // `expected` and `milliseconds` are 0 where no price sized the step; `floor` is a CostLine's alone.
  struct Choice final {
    ops::StepRows step;
    double expected = 0.0;
    double milliseconds = 0.0;
    float floor = 0.0F;
  };
  // Each lane's `chances` come best first; `contexts` are the lanes' histories in tokens. A lane count without a price
  // takes eight rows a lane.
  [[nodiscard]] Choice choose(std::span<const std::vector<float>> chances,
                              std::span<const uint64_t> contexts = {},
                              double cycleBoundMilliseconds = std::numeric_limits<double>::infinity()) const;
  // choose's step, which a rising class fills to its last row as far as `holds` and the bound go, with the floor below
  // which the device leaves out a lane's rows past its anchor (VerifyRowsParams): a row's cost in such steps (rowCost)
  // times the lane count's latest tokens per ms. The draw of a row never decides on itself, so a sampled lane stays
  // exact. No floor every CostLine::kExploreCycles-th cycle, which keeps the fit's rows spread.
  // Qwen3.8-Flash-Next Q8_0, one sampled lane on an 80-core M3 Ultra: 3.0% less time a token (95%: 1.6% to 4.4%).
  [[nodiscard]] Choice floored(std::span<const std::vector<float>> chances, std::span<const uint32_t> holds,
                               std::span<const uint64_t> contexts = {},
                               double cycleBoundMilliseconds = std::numeric_limits<double>::infinity()) const;
  // A cycle of `step` whose lanes verified `rows` rows and retained `tokens` tokens, from its plan to its results.
  void observeRows(const ops::StepRows &step, uint32_t rows, uint32_t tokens, double milliseconds);
  // Teaches k and the lane count's residual from a cycle's wall `milliseconds`, plan to results.
  void observeContext(const ops::StepRows &step, std::span<const uint32_t> laneRows,
                      std::span<const uint64_t> contexts, double milliseconds);
  // k: milliseconds a pass over a thousand tokens of history.
  [[nodiscard]] double contextCost() const noexcept { return perPass_; }
  // The decayed mean of a measured lane count's walls less their predicted costs.
  [[nodiscard]] std::optional<double> residual(uint32_t lanes) const noexcept;
  // `cap` rows a lane, at most those it `holds`; eight are the step of --verify-rows all.
  [[nodiscard]] static ops::StepRows block(std::span<const uint32_t> holds, uint32_t cap = kNarrowCap);
  [[nodiscard]] static ops::StepRows forced(uint32_t lanes, uint32_t rows, std::optional<uint32_t> laneCap);

private:
  // `residual` and `cycles` are decayed sums (observeContext).
  struct Table final {
    uint32_t lanes = 0;
    std::vector<Point> points;
    double residual = 0.0;
    double cycles = 0.0;
  };
  [[nodiscard]] Table &table(uint32_t lanes) { return const_cast<Table &>(std::as_const(*this).table(lanes)); }
  [[nodiscard]] const Table &table(uint32_t lanes) const;
  [[nodiscard]] static bool measured(const Table &table);
  // The measured tables a lane count is priced from, and what each lane past the lower one's adds.
  struct Basis final {
    uint32_t lanes = 0;
    const Table *below = nullptr;
    const Table *above = nullptr;
    double perLane = 0.0;
  };
  [[nodiscard]] std::optional<Basis> priced(uint32_t lanes) const;
  [[nodiscard]] uint32_t stepRows(uint32_t lanes) const { return std::min(lanes * kWideCap, mostRows_); }

  std::vector<Table> tables_;
  uint32_t mostRows_ = 0;
  [[nodiscard]] static double price(const Table &table, uint32_t rows, uint32_t cap);
  [[nodiscard]] static double price(const Basis &basis, uint32_t rows, uint32_t cap);
  // Decayed sums whose quotient is k, perPass_.
  double passesTimesExcess_ = 0.0;
  double passesSquared_ = 0.0;
  double perPass_ = 0.0;

  // A lane count's latest cycles: for each eight rows of a step, the decayed sums of 1, R, RR, t and Rt over the rows R
  // its lanes verified; and the tokens and times of all.
  struct Rows final {
    std::vector<DecayedSums<5>> steps;
    DecayedSums<2> rate;
    uint64_t cycles = 0;
  };
  // The slope of `cycles`, which shrinks toward `table`, the table's slope inside the class.
  [[nodiscard]] static double rowCost(const DecayedSums<5> &cycles, double table);
  std::vector<uint32_t> classes_;
  bool rising_ = false;
  std::vector<Rows> rows_;
};

// The cycles of a target whose experts stream: a + b R ms for R rows, fitted a lane count, cycles under a token mask
// apart. A row is verified where its chance is at least b times the latest tokens per ms.
class CostLine final {
public:
  // Every kExploreCycles-th cycle of a lane count verifies eight rows a lane, which keeps the fit's rows spread.
  static constexpr uint32_t kExploreCycles = 32;

  // `classes` as StepCosts takes them, up to the store's rows a cycle (ExpertStore::cycleRows).
  CostLine(uint32_t lanes, std::span<const uint32_t> classes);

  // A cycle's cost at `rows` rows as a share of one of eight rows a lane; the fit is pulled toward its slope.
  [[nodiscard]] static double seed(uint32_t lanes, uint32_t rows);
  // Intercept and slope.
  [[nodiscard]] std::optional<std::pair<double, double>> line(uint32_t lanes, bool constrained) const;
  // The least chance a row is verified at in the next cycle; 0 where the cycle explores.
  [[nodiscard]] double floor(uint32_t lanes, bool constrained) const;
  // The rows the floor passes, filled to their class's last row; without a floor, eight rows a lane.
  [[nodiscard]] StepCosts::Choice choose(std::span<const std::vector<float>> chances,
                                         std::span<const uint32_t> holds, bool constrained) const;
  // `milliseconds` runs from the cycle's plan to its results, less its learning.
  void observe(uint32_t lanes, bool constrained, uint32_t rows, uint32_t tokens, double milliseconds);

private:
  // The decayed sums of 1, R, RR, t, Rt and tokens.
  using Cost = DecayedSums<6>;

  [[nodiscard]] static double seedSlope(uint32_t lanes);
  [[nodiscard]] const Cost &table(uint32_t lanes, bool constrained) const;

  // By lane count, unconstrained and constrained.
  std::vector<uint32_t> classes_;
  std::array<std::vector<Cost>, 2> tables_;
  std::array<std::vector<uint64_t>, 2> cycles_;
};

} // namespace splash::model
