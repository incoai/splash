// The verify budget's online estimates (model::VerifyBudget) and the step costs a cycle's rows follow
// (model::StepCosts, model::CostLine, model::RowCosts), each against an independent computation of the same rule.
#include "TestChecks.hpp"
#include "TestLanes.hpp"
#include "model/Model.hpp"
#include "model/NemoChonk.hpp"
#include "model/RowCosts.hpp"
#include "model/StepCosts.hpp"
#include "model/VerifyBudget.hpp"
#include "ops/Linear.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

using splash::model::CostLine;
using splash::model::ExecutionLimits;
using splash::model::RowCosts;
using splash::model::StepCosts;
using splash::model::VerifyBudget;
using splash::test::rejects;
using splash::test::require;

namespace {

constexpr uint32_t kPositions = VerifyBudget::kPositions;
constexpr uint32_t kParameters = 1 + kPositions;
// The lanes of the tables and cost lines below, a runtime of eight lanes; measuredWidths and
// pricesBetweenMeasuredWidths take the widths past them.
constexpr uint32_t kLanes = 8;
using Parameters = std::array<double, kParameters>;

double logitOf(double p) {
  p = std::clamp(p, 1.0e-6, 1.0 - 1.0e-6);
  return std::log(p / (1.0 - p));
}

Parameters parametersOf(const VerifyBudget::Acceptance &a) {
  Parameters p{a.slope};
  for (uint32_t j = 0; j < kPositions; ++j)
    p[1 + j] = a.intercepts[j];
  return p;
}

// The posterior's mode by plain Newton steps to convergence: a dense Hessian, solved by Gauss-Jordan elimination.
Parameters referenceFit(const std::vector<VerifyBudget::Label> &labels) {
  const Parameters prior = parametersOf(VerifyBudget::kPrior);
  Parameters theta = prior;
  for (int iteration = 0; iteration < 100; ++iteration) {
    std::array<std::array<double, kParameters + 1>, kParameters> system{};
    for (const auto &label : labels) {
      Parameters x{};
      x[0] = label.feature;
      x[1 + label.position] = 1.0;
      double z = 0.0;
      for (uint32_t i = 0; i < kParameters; ++i)
        z += theta[i] * x[i];
      const double p = 1.0 / (1.0 + std::exp(-z));
      for (uint32_t i = 0; i < kParameters; ++i) {
        system[i][kParameters] += (p - (label.accepted ? 1.0 : 0.0)) * x[i];
        for (uint32_t k = 0; k < kParameters; ++k)
          system[i][k] += p * (1.0 - p) * x[i] * x[k];
      }
    }
    for (uint32_t i = 0; i < kParameters; ++i) {
      system[i][kParameters] += VerifyBudget::priorPrecision(i) * (theta[i] - prior[i]);
      system[i][i] += VerifyBudget::priorPrecision(i);
    }
    for (uint32_t column = 0; column < kParameters; ++column) {
      const double pivot = system[column][column];
      for (uint32_t k = 0; k <= kParameters; ++k)
        system[column][k] /= pivot;
      for (uint32_t row = 0; row < kParameters; ++row)
        if (row != column) {
          const double factor = system[row][column];
          for (uint32_t k = 0; k <= kParameters; ++k)
            system[row][k] -= factor * system[column][k];
        }
    }
    double largest = 0.0;
    for (uint32_t i = 0; i < kParameters; ++i) {
      theta[i] -= system[i][kParameters];
      largest = std::max(largest, std::fabs(system[i][kParameters]));
    }
    if (largest < 1.0e-12)
      break;
  }
  return theta;
}

double distance(const VerifyBudget::Acceptance &a, const Parameters &b) {
  const Parameters p = parametersOf(a);
  double largest = 0.0;
  for (uint32_t i = 0; i < kParameters; ++i)
    largest = std::max(largest, std::fabs(p[i] - b[i]));
  return largest;
}

// A refit of `labels` from the model a fit of them reached keeps it, to its parameters' float rounding.
void refitKeeps(const std::vector<VerifyBudget::Label> &labels, const VerifyBudget::Acceptance &fitted) {
  const double moved = distance(VerifyBudget::fit(labels, fitted), parametersOf(fitted));
  require(moved < 1e-6, "a refit from the model a fit reached moved it by " + std::to_string(moved));
}

// Greedy lanes drawn from a known model, each with six labels at positions drawn alike.
struct Generator final {
  std::mt19937_64 random{0x7e51f1};
  Parameters truth;
  VerifyBudget::Lane lane() {
    std::normal_distribution<double> feature(1.5, 2.0);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    VerifyBudget::Lane lane;
    for (uint32_t label = 0; label < 6; ++label) {
      const uint32_t position = static_cast<uint32_t>(random() % kPositions);
      const float logit = static_cast<float>(logitOf(1.0 / (1.0 + std::exp(-feature(random)))));
      const double z = truth[0] * logit + truth[1 + position];
      lane.labels.push_back({position, logit, unit(random) < 1.0 / (1.0 + std::exp(-z))});
    }
    return lane;
  }
};

void startsAtThePrior() {
  const VerifyBudget budget;
  require(budget.acceptance(false) == VerifyBudget::kPrior && budget.acceptance(true) == VerifyBudget::kPrior,
          "a new budget is not the prior");
}

// A walk that selected 11 at the anchor's row, 14 at row 1 and 16 at row 4: a row without a valid probability or cap,
// off the path or under a row past the selections gets no label.
void treeLabelsOfAWalk() {
  constexpr uint16_t kRoot = SPLASH_TREE_ROOT;
  const std::vector<uint32_t> tokens{10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20};
  const std::vector<splash::ops::TreeRow> rows{{1, kRoot, 0}, {3, 0, 1},   {5, 0, 1},   {11, 1, 2},
                                               {19, 1, 2},    {37, 2, 2},  {83, 4, 3},  {211, 6, 4},
                                               {275, 4, 3},   {531, 4, 3}, {1043, 4, 3}};
  const std::vector<float> probabilities{1.0F, 0.6F, 0.3F, 0.5F, -1.0F, 0.4F, 0.7F, 0.2F, NAN, INFINITY, 0.25F};
  const std::vector<float> caps{1.0F, 1.0F, 0.45F, 0.7F, 1.0F, 1.0F, 1.0F, 1.0F, 1.0F, 1.0F, NAN};
  std::vector<float> scores;
  for (const float probability : probabilities)
    scores.insert(scores.end(), {probability, 0.5F});
  const std::vector<uint32_t> selections{11, 14, 16};
  const auto labels = VerifyBudget::treeLabels(tokens, rows, scores, caps, selections);
  const std::vector<VerifyBudget::Label> expected{{0, float(logitOf(0.6F)), true},
                                                  {0, float(logitOf(0.3F)), false, 0.45F},
                                                  {1, float(logitOf(0.5F)), false, 0.7F},
                                                  {2, float(logitOf(0.7F)), true}};
  require(labels == expected, "a walk's tree labeled " + std::to_string(labels.size()) + " rows, not its own four");
  // The walk's first selection alone labels the anchor's children only.
  require(VerifyBudget::treeLabels(tokens, rows, scores, caps, std::span(selections).first(1)) ==
              std::vector<VerifyBudget::Label>(expected.begin(), expected.begin() + 2),
          "a walk of one selection labeled rows below its anchor's children");
  require(VerifyBudget::treeLabels(tokens, rows, scores, caps, {}).empty(), "a walk of no selection labeled rows");

  // A cycle keeps a greedy lane's labels and a sampled lane's apart.
  VerifyBudget budget;
  const VerifyBudget::Lane greedy{false, labels}, sampled{true, {expected[1], expected[3]}};
  budget.observe(std::array{greedy, sampled, greedy});
  std::vector<VerifyBudget::Label> both = labels;
  both.insert(both.end(), labels.begin(), labels.end());
  require(budget.labels(false) == both && budget.labels(true) == sampled.labels,
          "a cycle did not keep its greedy and sampled lanes' labels apart");
}

// Each policy's refit follows its own lanes' labels alone, and one whose lanes labeled nothing keeps its model.
void policiesFitApart() {
  VerifyBudget budget;
  VerifyBudget::Lane greedy{false, {}}, sampled{true, {}};
  for (uint32_t position = 0; position < kPositions; ++position) {
    greedy.labels.push_back({position, 0.5F, true});
    sampled.labels.push_back({position, 0.5F, false});
  }
  for (uint32_t cycle = 0; cycle < VerifyBudget::kRefitCycles; ++cycle)
    budget.observe(std::array{greedy, sampled});
  const VerifyBudget::Acceptance up = budget.acceptance(false), down = budget.acceptance(true);
  require(up == VerifyBudget::fit(budget.labels(false), VerifyBudget::kPrior) &&
              down == VerifyBudget::fit(budget.labels(true), VerifyBudget::kPrior),
          "a refit did not fit each policy's labels");
  for (uint32_t position = 0; position < kPositions; ++position)
    require(up.intercepts[position] > VerifyBudget::kPrior.intercepts[position] &&
                down.intercepts[position] < VerifyBudget::kPrior.intercepts[position],
            "a policy's refit did not follow its own lanes at position " + std::to_string(position));
  // Greedy lanes alone: the sampled model stays.
  for (uint32_t cycle = 0; cycle < VerifyBudget::kRefitCycles; ++cycle)
    budget.observe(std::array{greedy});
  require(budget.acceptance(true) == down && budget.acceptance(false) != up,
          "a refit of the greedy lanes' labels moved the sampled lanes' model");
}

void fitsTheLabels() {
  Generator generator;
  generator.truth = {0.85, 0.8, 0.6, 0.4, 0.4, 0.3, 0.3, 0.2};
  VerifyBudget budget;
  const std::vector<uint32_t> counts = splash::test::checkedLanes(VerifyBudget::kLanes);
  // Enough cycles that the window drops the oldest labels; the last refits.
  for (uint32_t cycle = 0; cycle < 40 * VerifyBudget::kRefitCycles; ++cycle) {
    std::vector<VerifyBudget::Lane> lanes(counts[cycle % counts.size()]);
    for (auto &lane : lanes)
      lane = generator.lane();
    budget.observe(lanes);
  }
  const auto labels = budget.labels(false);
  require(labels.size() == VerifyBudget::kLabels && budget.labels(true).empty(),
          "the windows hold " + std::to_string(labels.size()) + " greedy labels and " +
              std::to_string(budget.labels(true).size()) + " sampled ones");
  const VerifyBudget::Acceptance &online = budget.acceptance(false);
  require(budget.acceptance(true) == VerifyBudget::kPrior, "greedy lanes moved the sampled lanes' model");
  const Parameters reference = referenceFit(labels);
  require(distance(online, reference) < 2e-4,
          "the online fit differs from the reference by " + std::to_string(distance(online, reference)));
  const VerifyBudget::Acceptance cold = VerifyBudget::fit(labels, VerifyBudget::kPrior);
  require(distance(cold, reference) < 2e-4,
          "the fit from the prior differs from the reference by " + std::to_string(distance(cold, reference)));
  refitKeeps(labels, cold);
  require(std::fabs(online.slope - generator.truth[0]) < 0.1, "the fit missed the slope");
  // Each intercept within three standard errors of its labels (whose p(1 - p)
  // is at least about 0.2), from at least 100 of them.
  for (uint32_t j = 0; j < kPositions; ++j) {
    const auto count = std::count_if(labels.begin(), labels.end(), [&](const auto &label) { return label.position == j; });
    const double error = std::fabs(online.intercepts[j] - generator.truth[1 + j]);
    require(count >= 100 && error < 3.0 / std::sqrt(0.2 * double(count)),
            "the fit missed the intercept at position " + std::to_string(j) + " by " + std::to_string(error) +
                " over " + std::to_string(count) + " labels");
  }
  // A handful of labels stays near the prior.
  const std::vector<VerifyBudget::Label> few{{0, 2.0F, false}, {1, -1.0F, true}, {0, 0.5F, true}};
  const VerifyBudget::Acceptance shrunk = VerifyBudget::fit(few, VerifyBudget::kPrior);
  require(distance(shrunk, referenceFit(few)) < 2e-4, "the fit of a few labels differs from the reference");
  require(std::fabs(shrunk.slope - VerifyBudget::kPrior.slope) < 0.3, "a few labels moved the slope far");
  refitKeeps(few, shrunk);
  // Labels whose caps bound their chances tell the fit nothing, accepted or not; those under their caps move it like
  // any.
  std::vector<VerifyBudget::Label> capped = labels;
  for (uint32_t position = 0; position < kPositions; ++position)
    for (const bool accepted : {false, true})
      capped.push_back({position, 1.0F, accepted, 1.0e-3F});
  require(distance(VerifyBudget::fit(capped, VerifyBudget::kPrior), parametersOf(cold)) < 1e-9,
          "labels their caps bound moved the fit");
  std::vector<VerifyBudget::Label> under = labels;
  for (int repeat = 0; repeat < 50; ++repeat)
    under.push_back({0, 0.0F, false, 0.9F});
  const VerifyBudget::Acceptance lowered = VerifyBudget::fit(under, VerifyBudget::kPrior);
  require(lowered.intercepts[0] < cold.intercepts[0] - 0.05F,
          "labels under their caps did not move the fit (intercept " + std::to_string(lowered.intercepts[0]) +
              " against " + std::to_string(cold.intercepts[0]) + ")");
}

void invalidInputs() {
  VerifyBudget budget;
  const VerifyBudget::Lane lane;
  rejects([&] { budget.observe({}); }, "invalid verify budget cycle", "an empty cycle was observed");
  const std::vector<VerifyBudget::Lane> tooMany(VerifyBudget::kLanes + 1, lane);
  rejects([&] { budget.observe(tooMany); }, "invalid verify budget cycle", "more lanes than a step holds were observed");
  for (const VerifyBudget::Label &label : {VerifyBudget::Label{kPositions, 0.0F, true}, {0, NAN, true}}) {
    VerifyBudget::Lane bad = lane;
    bad.labels = {label};
    rejects([&] { budget.observe(std::array{bad}); }, "invalid verify budget label",
            "an impossible label was observed");
  }
  require(budget.labels(false).empty(), "a refused cycle kept labels");
  // Trees of no row, of rows short of their tokens or scores, and of a row before its parent.
  const std::vector<splash::ops::TreeRow> two{{1, SPLASH_TREE_ROOT, 0}, {3, 0, 1}}, backwards{{1, SPLASH_TREE_ROOT, 0},
                                                                                          {3, 1, 1}};
  const std::vector<uint32_t> tokens{1, 2}, one{1};
  const std::vector<float> scores{1.0F, 1.0F, 0.5F, 0.5F}, caps{1.0F, 1.0F};
  using Tree = std::tuple<std::span<const splash::ops::TreeRow>, std::span<const uint32_t>, std::span<const float>,
                          std::span<const float>>;
  for (const auto &[rows, ids, pairs, rowCaps] :
       {Tree{}, Tree{two, one, scores, caps}, Tree{two, tokens, std::span(scores).first(3), caps},
        Tree{two, tokens, scores, std::span(caps).first(1)}, Tree{backwards, tokens, scores, caps}})
    rejects([&] { static_cast<void>(VerifyBudget::treeLabels(ids, rows, pairs, rowCaps, tokens)); },
            "invalid verify budget tree", "an impossible tree was labeled");
  const std::vector<VerifyBudget::Label> past{{kPositions, 0.0F, true}};
  rejects([&] { static_cast<void>(VerifyBudget::fit(past, VerifyBudget::kPrior)); }, "invalid verify budget label",
          "a label past the proposals was fit");
  const std::vector<VerifyBudget::Label> infinite{{0, INFINITY, true}};
  rejects([&] { static_cast<void>(VerifyBudget::fit(infinite, VerifyBudget::kPrior)); }, "invalid verify budget label",
          "a label without a finite feature was fit");
  for (const float cap : {-0.5F, 1.5F, NAN}) {
    const std::vector<VerifyBudget::Label> uncapped{{0, 0.0F, true, cap}};
    rejects([&] { static_cast<void>(VerifyBudget::fit(uncapped, VerifyBudget::kPrior)); },
            "invalid verify budget label", "a label of a cap past [0, 1] was fit");
  }
}

// The most expected tokens past the anchors of any assignment of at most e rows to the lanes, for every e, a lane added
// at a time: each lane's a prefix of its curve.
std::vector<double> bestAssignments(const std::vector<std::vector<float>> &curves) {
  std::vector<double> best(curves.size() * StepCosts::kWideCap + 1, 0.0);
  for (const std::vector<float> &curve : curves)
    // From the most rows down: the best of fewer rows is still the one without this lane.
    for (size_t extra = best.size() - 1; extra; --extra) {
      double expected = 0.0;
      for (size_t rows = 1; rows <= std::min(extra, curve.size()); ++rows) {
        expected += curve[rows - 1];
        best[extra] = std::max(best[extra], best[extra - rows] + expected);
      }
    }
  return best;
}

// A table measured at each width, each point at `cost(lanes, point)` milliseconds in each of its replays.
template <class Cost>
StepCosts measuredTable(std::span<const uint32_t> classes, uint32_t mostRows, bool rising, const Cost &cost) {
  StepCosts costs(kLanes, classes, mostRows, rising);
  for (const uint32_t lanes : ExecutionLimits::measuredLanes(kLanes)) {
    std::vector<double> replay;
    for (const StepCosts::Point &point : costs.points(lanes))
      replay.push_back(cost(lanes, point));
    const std::vector<std::vector<double>> replays(StepCosts::kReplays, replay);
    costs.measure(lanes, replays);
  }
  return costs;
}

// The classes of the projection tiles and heights of Qwen3.8-27B's plans
// (ExecutionPlans::decodeRowClasses on an Apple9 GPU).
constexpr uint32_t kClasses[] = {1, 3, 9, 17, 25, 33, 49};

// A rising table measures each class of more than one row at its first rows and its last; a dense table at its last
// rows alone.
void risingPoints() {
  struct Expected final {
    uint32_t first, last, cap;
    bool rises;
  };
  const std::vector<Expected> rising{{3, 3, 8, false},   {4, 8, 8, true},   {9, 9, 8, false},  {10, 16, 8, true},
                                     {16, 16, 16, false}, {17, 17, 16, false}, {18, 24, 16, true}, {25, 25, 16, false},
                                     {26, 32, 16, true}},
      dense{{3, 8, 8, false}, {9, 16, 8, false}, {16, 16, 16, false}, {17, 24, 16, false}, {25, 32, 16, false}};
  for (const auto &[rises, expected] : {std::pair{true, rising}, std::pair{false, dense}}) {
    const StepCosts costs(kLanes, kClasses, 64, rises);
    const std::span<const StepCosts::Point> points = costs.points(2);
    bool same = points.size() == expected.size();
    for (size_t i = 0; same && i < points.size(); ++i)
      same = points[i].first == expected[i].first && points[i].last == expected[i].last &&
             points[i].cap == expected[i].cap && points[i].rises == expected[i].rises;
    require(same, std::string(rises ? "a rising" : "a dense") + " table of two lanes holds other points");
  }
}

// The classes of Apple9's staged tile past the register tile's rows, whole 8 of them, the ones between two of one tile
// at other heights, and the coarser classes of 16 rows.
constexpr uint32_t kFineClasses[] = {1,  3,  9,  17, 25,  33,  41,  49,  57,  65, 73,
                                     81, 97, 113, 121, 129, 145, 161, 169, 193, 257, 385},
                   kBetween[] = {41, 65, 73, 81, 97, 113, 121, 129, 145, 161},
                   kCoarseClasses[] = {1, 3, 9, 17, 25, 33, 49, 65, 97, 129, 145, 161, 193, 257, 385};

// A class between two of one tile takes no step of the start's: its points cost the line between the measured ones
// about them, of the same cap and kind. The first and last of those are measured whatever their class.
void betweenPoints() {
  struct Expected final {
    uint32_t lanes;
    bool rising;
    std::vector<uint32_t> rows;   // of the steps measured, the wide cap's at eight a lane among them
  };
  for (const Expected &e : std::initializer_list<Expected>{
           {3, false, {8, 16, 24, 24, 32, 40, 48}},
           {6, false, {8, 16, 24, 32, 40, 48, 48, 56, 64, 96}},
           {8, false, {16, 24, 32, 40, 56, 64, 64, 128}},
           {8, true, {9, 16, 17, 24, 25, 32, 33, 40, 49, 56, 57, 64, 64, 65, 121, 128}},
           {16, false, {24, 32, 40, 56, 64, 128, 128, 192, 256}}}) {
    StepCosts costs(e.lanes, kFineClasses, ExecutionLimits::stepRows(e.lanes), e.rising, kBetween);
    std::vector<uint32_t> rows;
    for (const splash::ops::StepRows &step : costs.steps(e.lanes)) rows.push_back(step.rows);
    const std::string label = std::to_string(e.lanes) + (e.rising ? " lanes, rising: " : " lanes: ");
    require(rows == e.rows, label + "a start measures other steps");
    // A cost that bends in the rows, so that only the nearest measured points of a kind give a derived point's cost.
    const auto cost = [](const StepCosts::Point &p) {
      return 7.0 + 1.5 * p.last + 0.01 * p.last * p.last + (p.cap == StepCosts::kWideCap ? 2.0 : 0.0) +
             (p.opens ? 5.0 : 0.0);
    };
    std::vector<double> replay;
    for (const StepCosts::Point &point : costs.points(e.lanes))
      if (!point.derived) replay.push_back(cost(point));
    costs.measure(e.lanes, std::vector<std::vector<double>>(StepCosts::kReplays, replay));
    require(costs.measured(e.lanes) && replay.size() == rows.size(), label + "a derived point has no cost");
    const std::span<const StepCosts::Point> points = costs.points(e.lanes);
    for (const StepCosts::Point &point : points) {
      double expected = cost(point);
      if (point.derived) {
        const StepCosts::Point *below = nullptr, *above = nullptr;
        for (const StepCosts::Point &other : points)
          if (!other.derived && other.alike(point)) {
            if (other.last < point.last && (!below || other.last > below->last)) below = &other;
            if (other.last > point.last && (!above || other.last < above->last)) above = &other;
          }
        require(below && above, label + std::to_string(point.last) + " rows derived without points about them");
        expected = cost(*below) + (cost(*above) - cost(*below)) * (double(point.last) - below->last) /
                                      (above->last - below->last);
      }
      require(std::abs(point.milliseconds - expected) < 1e-9,
              label + std::to_string(point.last) + " rows cost other than the line between the points about them");
    }
    // A start that recalls the table takes every point's cost back, the derived ones' too.
    StepCosts recalled(e.lanes, kFineClasses, ExecutionLimits::stepRows(e.lanes), e.rising, kBetween);
    recalled.recall(costs.text());
    require(recalled.measured(e.lanes) && recalled.text(e.lanes) == costs.text(e.lanes),
            label + "a recalled table lost its derived points");
  }
  for (const uint32_t lanes : {8U, ExecutionLimits::maximumBatchWidth})
    for (const bool rising : {false, true}) {
      const uint32_t most = ExecutionLimits::stepRows(lanes);
      const StepCosts coarse(lanes, kCoarseClasses, most, rising);
      const StepCosts fine(lanes, kFineClasses, most, rising, kBetween);
      // The rows its steps' projections compute, where the two tiles' heights differ (stagedTileRows).
      const auto rows = [&](const StepCosts &costs, bool whole8) {
        uint64_t sum = 0;
        for (const uint32_t width : ExecutionLimits::measuredLanes(lanes))
          for (const splash::ops::StepRows &step : costs.steps(width))
            sum += step.rows <= splash::ops::kMaximumRegisterRows || step.rows > 2 * splash::ops::kMaximumDecodeTileRows
                       ? step.rows
                   : whole8 ? splash::ops::stagedTileRows(step.rows)
                            : splash::ops::int8StorageRows(step.rows);
        return sum;
      };
      require(20 * rows(fine, true) <= 21 * rows(coarse, false),
              "a start of " + std::to_string(lanes) + " lanes measures " + std::to_string(rows(fine, true)) +
                  " rows, against " + std::to_string(rows(coarse, false)) + " over the coarser classes");
    }
}

// A point's cost is the median of its replays, and a lane count is measured once every point has one. A table is stale
// where its largest step costs more than StepCosts::kStale past that step's replays now.
void replaysMedian() {
  StepCosts costs(kLanes, kClasses, 64, false);
  for (const uint32_t lanes : ExecutionLimits::measuredLanes(kLanes)) {
    require(!costs.measured(lanes), "a table measured nothing and was measured");
    const size_t points = costs.points(lanes).size();
    std::vector<std::vector<double>> replays(StepCosts::kReplays, std::vector<double>(points));
    for (size_t point = 0; point < points; ++point)
      for (uint32_t replay = 0; replay < StepCosts::kReplays; ++replay)
        replays[replay][point] = (10.0 + double(point)) * (replay == point % StepCosts::kReplays ? 5.0 : 1.0);
    costs.measure(lanes, replays);
    require(costs.measured(lanes), "a measured lane count was not measured");
    for (size_t point = 0; point < points; ++point)
      require(costs.points(lanes)[point].milliseconds == 10.0 + double(point),
              "a slow replay moved the cost of a point of " + std::to_string(lanes) + " lanes");
    const double largest = 10.0 + double(points - 1);
    for (const auto &[now, stale] : std::initializer_list<std::pair<double, bool>>{
             {largest, false}, {largest / 1.19, false}, {largest / 1.21, true}, {largest * 3.0, false}}) {
      // One fast replay and one five times as slow leave the median at `now`.
      const std::array<double, StepCosts::kReplays> check{now * 5.0, now, now / 2.0};
      require(StepCosts::stale(costs.level(lanes, check)) == stale, "a table " + std::to_string(largest / now) +
                                                                       " times its largest step now was judged " +
                                                                       (stale ? "current" : "stale"));
    }
    costs.measure(lanes,
                  std::vector<std::vector<double>>{std::vector<double>(points, 4.0), std::vector<double>(points, 6.0)});
    require(costs.points(lanes).front().milliseconds == 5.0, "two replays' median is not their mean");
  }
  costs.forget();
  for (const uint32_t lanes : ExecutionLimits::measuredLanes(kLanes))
    require(!costs.measured(lanes), "a forgotten table stayed measured");
  rejects([&] { static_cast<void>(costs.level(1, std::array<double, 1>{1.0})); }, "invalid level check",
          "an unmeasured table's level was checked");
}

// The step of a measured table by brute force over every T the lanes' chances fill: the best assignment's expected
// tokens per cost, the fewest rows among equals.
void choiceOverTheTable() {
  constexpr uint32_t kBlock = StepCosts::kWideCap, kNarrow = StepCosts::kNarrowCap;
  std::mt19937_64 random(0x57e9a1);
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  for (uint32_t trial = 0; trial < 400; ++trial) {
    const uint32_t lanes = 1 + trial % kLanes, mostRows = trial % 5 == 4 ? 32 : 64;
    // Every third trial's classes rise with their rows, as a MoE target's.
    const bool rising = trial % 3 == 1;
    std::vector<std::vector<float>> curves(lanes);
    for (std::vector<float> &curve : curves) {
      const bool copying = random() % 3 == 0;
      curve.resize(random() % kBlock);
      for (float &chance : curve)
        chance = static_cast<float>(copying ? 0.9 + 0.1 * unit(random) : unit(random));
      std::ranges::sort(curve, std::greater<>());
    }
    std::map<std::pair<uint32_t, uint32_t>, std::pair<double, double>> table;
    const auto cost = [&](uint32_t laneCount, uint32_t last, uint32_t cap) {
      auto [at, fresh] = table.try_emplace({laneCount, last});
      if (fresh)
        at->second = {10.0 + 0.2 * last + (trial % 2 ? 6.0 * unit(random) : 0.0), 0.4 * unit(random) - 0.2};
      return at->second.first + (cap == kBlock ? at->second.second : 0.0);
    };
    const StepCosts costs = measuredTable(kClasses, mostRows, rising, [&](uint32_t laneCount, const StepCosts::Point &p) {
      return cost(laneCount, p.last, p.cap);
    });
    const StepCosts::Choice got = costs.choose(curves);
    const uint32_t most = std::min(lanes * kBlock, mostRows), narrow = std::min(lanes * kNarrow, most);
    std::vector<uint32_t> starts(std::begin(kClasses), std::end(kClasses));
    starts.push_back(narrow + 1);
    std::ranges::sort(starts);
    // The last rows of the class of a step of `rows` rows, and its first.
    const auto lastOf = [&](uint32_t rows) {
      uint32_t last = most;
      for (const uint32_t start : starts)
        if (start > rows) {
          last = std::min(last, start - 1);
          break;
        }
      return last;
    };
    const auto firstOf = [&](uint32_t rows) {
      uint32_t first = lanes;
      for (const uint32_t start : starts)
        if (start <= rows)
          first = std::max(first, start);
      return first;
    };
    // A step's cost in its class at `cap`: its last rows' point, or in a
    // rising class the line from its first rows' point to its last's.
    const auto classCost = [&](uint32_t rows, uint32_t cap) {
      const uint32_t first = firstOf(rows), last = lastOf(rows);
      if (!rising || first == last)
        return cost(lanes, last, cap);
      return cost(lanes, first, cap) +
             (cost(lanes, last, cap) - cost(lanes, first, cap)) * (rows - first) / double(last - first);
    };
    // The pooled chances, largest first, and the lanes' rows of each T.
    std::vector<std::pair<float, uint32_t>> pooled;
    for (uint32_t lane = 0; lane < lanes; ++lane)
      for (const float chance : curves[lane]) pooled.push_back({chance, lane});
    std::ranges::sort(pooled, std::greater<>());
    const std::vector<double> assigned = bestAssignments(curves);
    const double wider = std::max(cost(lanes, narrow, kBlock) - cost(lanes, narrow, kNarrow), 0.0);
    double best = 0.0;
    std::vector<uint32_t> held(lanes, 1);
    std::map<uint32_t, std::pair<uint32_t, double>> steps;
    for (uint32_t rows = lanes; rows <= std::min<size_t>(most, lanes + pooled.size()); ++rows) {
      if (rows > lanes)
        ++held[pooled[rows - lanes - 1].second];
      const uint32_t last = lastOf(rows);
      if (last == lanes)
        continue;
      const uint32_t cap = *std::ranges::max_element(held) > kNarrow ? kBlock : kNarrow;
      const double milliseconds =
          classCost(rows, last > narrow ? kBlock : kNarrow) + (last <= narrow && cap == kBlock ? wider : 0.0);
      steps[rows] = {cap, milliseconds};
      best = std::max(best, (lanes + assigned[rows - lanes]) / milliseconds);
    }
    const std::string label = "step choice trial " + std::to_string(trial);
    if (steps.empty()) {
      require(got.step.rows == lanes, label + ": lanes of no chance took more than their anchors");
      continue;
    }
    const auto at = steps.find(got.step.rows);
    const double value = got.expected / got.milliseconds;
    require(got.step.lanes == lanes && at != steps.end() && got.step.laneCap == at->second.first &&
                std::fabs(got.milliseconds - at->second.second) < 1e-9 * at->second.second &&
                std::fabs(got.expected - (lanes + assigned[got.step.rows - lanes])) < 1e-6,
            label + ": chose " + std::to_string(got.step.rows) + " rows at cap " + std::to_string(got.step.laneCap) +
                " weighing another cap, cost or expected tokens than the step's");
    require(std::fabs(value - best) <= 1e-9 * best,
            label + ": chose " + std::to_string(got.step.rows) + " rows for " + std::to_string(value) +
                " tokens per millisecond where the best gives " + std::to_string(best));
    for (const auto &[rows, step] : steps)
      require(rows >= got.step.rows || (lanes + assigned[rows - lanes]) / step.second < best * (1.0 - 1e-9),
              label + ": chose " + std::to_string(got.step.rows) + " rows where " + std::to_string(rows) +
                  " give as many tokens per millisecond");
  }
  // Two lanes, one of 15 certain chances beside one of none: the wide cap's 16 rows take them, which eight rows a lane
  // would stop at 9.
  const std::vector<std::vector<float>> copying{std::vector<float>(kBlock - 1, 1.0F), {}};
  const StepCosts flat = measuredTable(kClasses, 64, false, [](uint32_t, const StepCosts::Point &p) {
    return (p.last <= 16 ? 10.0 : 20.0) * (p.cap == kBlock && p.last == 16 ? 1.01 : 1.0);
  });
  const StepCosts::Choice wide = flat.choose(copying);
  require(wide.step.rows == 16 && wide.step.laneCap == kBlock && wide.expected == 16.0 &&
              std::fabs(wide.milliseconds - 10.1) < 1e-9,
          "a copying lane beside an empty one did not take 16 rows at the wide cap and its cost");
  // Two lanes of seven certain chances each: 16 rows at the narrow cap, at its class's cost alone.
  const std::vector<std::vector<float>> even(2, std::vector<float>(kNarrow - 1, 1.0F));
  const StepCosts::Choice block = flat.choose(even);
  require(block.step.rows == 16 && block.step.laneCap == kNarrow && block.milliseconds == 10.0,
          "two lanes of eight rows each did not take them at the narrow cap");
  // A lane whose chances past two are none: its class's cost alike, the fewest rows of the most tokens, three.
  const std::vector<std::vector<float>> two{{1.0F, 1.0F, 0.0F, 0.0F, 0.0F}};
  require(flat.choose(two).step.rows == 3, "rows of no chance were taken at no gain");
  // One lane with four certain rows past its anchor: where the classes rise, five rows cost the line from 3 rows to 8,
  // 19.2 ms, and are taken; a dense table prices them at the class's end, 30 ms, and takes two.
  const auto end = [](uint32_t lanes, const StepCosts::Point &p) {
    return lanes > 1 ? 10.0 + p.last
                     : std::map<uint32_t, double>{{1, 9.0}, {2, 10.0}, {3, 12.0}, {8, 30.0}, {9, 33.0}, {16, 45.0}}.at(
                           p.last);
  };
  const std::vector<std::vector<float>> forcedEnd{std::vector<float>(4, 1.0F)};
  const StepCosts::Choice rose = measuredTable(kClasses, 64, true, end).choose(forcedEnd);
  require(rose.step.rows == 5 && std::fabs(rose.milliseconds - 19.2) < 1e-9,
          "a thinking end's four certain rows over rising classes took " + std::to_string(rose.step.rows) +
              " rows at " + std::to_string(rose.milliseconds) + " ms");
  const StepCosts::Choice flatEnd = measuredTable(kClasses, 64, false, [](uint32_t lanes, const StepCosts::Point &p) {
    return lanes > 1 ? 10.0 + p.last : std::map<uint32_t, double>{{2, 10.0}, {8, 30.0}, {16, 45.0}}.at(p.last);
  }).choose(forcedEnd);
  require(flatEnd.step.rows == 2 && flatEnd.milliseconds == 10.0,
          "a dense class did not price a step inside it at its end");
  // A chain's 15 certain rows beside another lane's 7, in either order: equal chances split eight rows a lane, so 16
  // rows keep the narrow cap.
  const StepCosts stepped = measuredTable(kClasses, 64, false, [](uint32_t, const StepCosts::Point &p) {
    return p.last <= 8 ? 40.0 : p.last <= 16 ? (p.cap == kBlock ? 55.0 : 50.0) : p.last <= 24 ? 80.0 : 85.0;
  });
  const std::vector<float> forced(kBlock - 1, 1.0F), first(kNarrow - 1, 1.0F);
  for (const std::vector<std::vector<float>> &order : {std::vector{forced, first}, std::vector{first, forced}}) {
    const StepCosts::Choice even = stepped.choose(order);
    require(even.step.rows == 16 && even.step.laneCap == kNarrow && even.milliseconds == 50.0,
            "equal chances piled on one lane took " + std::to_string(even.step.rows) + " rows at cap " +
                std::to_string(even.step.laneCap));
  }
}

// The line gives its costs back to other tables of the same classes; a table of other rows or caps, of a cost not
// above none, or of a point short or one more changes nothing, and the others in its line count. An unmeasured lane
// count has no text.
void recallsTheTable() {
  const StepCosts measured = measuredTable(kClasses, 64, false, [](uint32_t lanes, const StepCosts::Point &p) {
    return 10.0 + lanes + 0.25 * p.last + (p.cap == StepCosts::kWideCap ? 0.125 : 0.0);
  });
  StepCosts recalled(kLanes, kClasses, 64, false);
  recalled.recall(measured.text());
  for (const uint32_t lanes : ExecutionLimits::measuredLanes(kLanes)) {
    require(recalled.measured(lanes), "a measured line did not recall its costs");
    for (size_t point = 0; point < measured.points(lanes).size(); ++point)
      require(recalled.points(lanes)[point].milliseconds == measured.points(lanes)[point].milliseconds,
              "a recalled line gave other costs than its measurement's");
  }
  const std::string line = measured.text(2);
  const std::string shifted = "2:8:5" + line.substr(line.find(' '));
  for (const std::string &bad : {std::string(), std::string("8:8:x"), shifted, line + " 64:16:9",
                                 line.substr(0, line.rfind(' ')), line.substr(0, line.rfind(':')) + ":-1",
                                 line.substr(0, line.rfind(':')) + ":nan"}) {
    StepCosts other(kLanes, kClasses, 64, false);
    other.recall("999=" + line + ", 2=" + bad + ", 1=" + measured.text(1));
    require(!other.measured(2) && other.measured(1), "a line of no table's costs was recalled: " + bad);
    require(other.text() == "1=" + measured.text(1), "an unmeasured lane count is in the line to keep");
    rejects([&] { static_cast<void>(other.text(2)); }, "an unmeasured lane count has no costs to keep",
            "an unmeasured lane count gave a text");
  }
}

// The cost of passes over history, k: the decayed least-squares slope of the walls less their price on each lane's own
// passes, never below none, a stall counted at twice its predicted cost.
void contextPerPass() {
  const auto table = [] {
    return measuredTable(kClasses, 64, false, [](uint32_t, const StepCosts::Point &p) {
      return p.last <= 8 ? 10.0 : 12.0;
    });
  };
  StepCosts costs = table();
  // One lane whose rows past 8 expect 2.2 tokens more: 10.2 tokens in 12 ms beat 8 in 10 at no history.
  std::vector<float> curve(StepCosts::kWideCap - 1, 0.0F);
  for (size_t row = 0; row < curve.size(); ++row)
    curve[row] = row < 7 ? 1.0F : 0.275F;
  const std::vector<std::vector<float>> lane{curve};
  const std::vector<uint64_t> history{30000};
  require(costs.contextCost() == 0.0 && costs.choose(lane, history).step.rows == 16,
          "with no cost of passes over history the table's choice moved");
  const std::vector<uint32_t> sixteen{16}, eight{8};
  // 16 rows, two passes over 30K: 60; 8 rows, one: 30.
  costs.observeContext({1, 16, StepCosts::kWideCap}, sixteen, history, 12.0 + 6.0);
  costs.observeContext({1, 8, StepCosts::kNarrowCap}, eight, history, 10.0 + 3.0);
  require(std::fabs(costs.contextCost() - 0.1) < 1e-9, "k is not the slope of wall less price on passes over history: " +
                                                           std::to_string(costs.contextCost()));
  // At 30K, 8 rows cost 10 + 3 and 16 cost 12 + 6: 8 in 13 beat 10.2 in 18
  // (one level of 3 for both would have kept 16: 10.2 in 15).
  const StepCosts::Choice choice = costs.choose(lane, history);
  require(choice.step.rows == 8 && std::fabs(choice.milliseconds - 13.0) < 1e-9,
          "a lane's second pass over 30K did not move the choice to 8 rows");
  require(costs.choose(lane, std::vector<uint64_t>{0}).step.rows == 16,
          "a lane of no history paid for passes over history");
  // The anchors alone pay their pass too: a row of a chance of 0.2 is taken, 1.2 tokens in 13 ms against 1 in 13.
  const StepCosts::Choice faint = costs.choose(std::vector<std::vector<float>>{{0.2F}}, history);
  require(faint.step.rows == 2 && std::fabs(faint.milliseconds - 13.0) < 1e-9,
          "the anchors alone did not pay their pass over history");
  // Each lane's passes are over its own history, in either order: past its block a lane takes a second pass at 2K, 18.2
  // tokens in 15.4 ms against 16 in 15.2, but not at 30K, 18.2 in 18.2.
  const std::vector<float> block(StepCosts::kNarrowCap - 1, 1.0F);
  for (const bool pastFirst : {true, false})
    for (const bool pastLong : {false, true}) {
      const uint64_t past = pastLong ? 30000 : 2000, beside = pastLong ? 2000 : 30000;
      const std::vector<std::vector<float>> lanes = pastFirst ? std::vector{curve, block} : std::vector{block, curve};
      const std::vector<uint64_t> histories = pastFirst ? std::vector{past, beside} : std::vector{beside, past};
      const StepCosts::Choice both = costs.choose(lanes, histories);
      require(pastLong ? both.step.rows == 16 && both.step.laneCap == StepCosts::kNarrowCap &&
                             std::fabs(both.milliseconds - 15.2) < 1e-9
                       : both.step.rows == 24 && both.step.laneCap == StepCosts::kWideCap &&
                             std::fabs(both.milliseconds - 15.4) < 1e-9,
              std::string("a lane's second pass was not priced over its own history: beside a lane at ") +
                  (pastLong ? "2K, a lane at 30K" : "30K, a lane at 2K") + " took " + std::to_string(both.step.rows) +
                  " rows at " + std::to_string(both.milliseconds) + " ms");
    }
  // Two lanes of 4 and 16 rows at 30K and 2K pass over 30 + 2 * 2 = 34.
  StepCosts uneven = table();
  uneven.observeContext({2, 20, StepCosts::kWideCap}, std::vector<uint32_t>{4, 16}, std::vector<uint64_t>{30000, 2000},
                        12.0 + 0.1 * 34.0);
  require(std::fabs(uneven.contextCost() - 0.1) < 1e-9,
          "a cycle's passes over history are not its lanes' own rows' over their own histories: " +
              std::to_string(uneven.contextCost()));
  // At a slope of 0.2 for 64 cycles, then of 0.05 (two lanes) for 300: the decayed fit follows the latest.
  for (uint32_t cycle = 0; cycle < 64; ++cycle)
    costs.observeContext({1, 8, StepCosts::kNarrowCap}, eight, history, 10.0 + 6.0);
  require(std::fabs(costs.contextCost() - 0.2) < 0.02, "k did not follow a slope of 0.2");
  for (uint32_t cycle = 0; cycle < 300; ++cycle)
    costs.observeContext({2, 16, StepCosts::kNarrowCap}, std::vector<uint32_t>{8, 8},
                         std::vector<uint64_t>{20000, 40000}, 12.0 + 0.05 * 60.0);
  require(std::fabs(costs.contextCost() - 0.05) < 0.003,
          "k is not one decayed fit for the model across lane counts: " + std::to_string(costs.contextCost()));
  // After 2048 cycles at a slope of 0.2, one at 0.05 moves k a 64th of the way.
  StepCosts steady = table();
  for (uint32_t cycle = 0; cycle < 2048; ++cycle)
    steady.observeContext({1, 8, StepCosts::kNarrowCap}, eight, history, 10.0 + 0.2 * 30.0);
  steady.observeContext({1, 8, StepCosts::kNarrowCap}, eight, history, 10.0 + 0.05 * 30.0);
  require(std::fabs(steady.contextCost() - (0.2 - 0.15 / VerifyBudget::kRefitCycles)) < 1e-9,
          "a cycle is not a 64th of a long run's fit: " + std::to_string(steady.contextCost()));
  // A stall counts at twice its predicted cost: 100 ms at a price of 10 and 30 passes counts at 20, so k is a third,
  // and the next at 40, until k reaches the cost the table lacks.
  StepCosts stalls = table();
  stalls.observeContext({1, 8, StepCosts::kNarrowCap}, eight, history, 100.0);
  require(std::fabs(stalls.contextCost() - 10.0 / 30.0) < 1e-9,
          "a stall did not count at twice its predicted cost: " + std::to_string(stalls.contextCost()));
  for (uint32_t cycle = 0; cycle < 200; ++cycle)
    stalls.observeContext({1, 8, StepCosts::kNarrowCap}, eight, history, 10.0 + 2.0 * 30.0);
  require(std::fabs(stalls.contextCost() - 2.0) < 0.05,
          "k did not grow to a cost of passes far from none: " + std::to_string(stalls.contextCost()));
  for (uint32_t cycle = 0; cycle < 300; ++cycle)
    costs.observeContext({1, 8, StepCosts::kNarrowCap}, eight, history, 9.0);
  require(costs.contextCost() == 0.0, "a slope below none was taken");
  StepCosts unmeasured(kLanes, kClasses, 64, false);
  unmeasured.observeContext({1, 8, StepCosts::kNarrowCap}, eight, history, 40.0);
  require(unmeasured.contextCost() == 0.0, "an unmeasured lane count's cycle taught k");
  rejects([&] { costs.observeContext({1, 8, StepCosts::kNarrowCap}, eight, history, -1.0); }, "invalid step sample",
          "an impossible sample was taken");
  rejects([&] { costs.observeContext({2, 8, StepCosts::kNarrowCap}, eight, history, 10.0); }, "invalid step sample",
          "a sample of other lanes than its step's was taken");
}

// A cycle takes the step of the most expected tokens per cost among those priced within its time, passes over history
// included, and its anchors where none is, whatever they cost. A lane count no table prices takes eight rows a lane.
void cycleWithinItsTime() {
  StepCosts costs =
      measuredTable(kClasses, 64, false, [](uint32_t, const StepCosts::Point &p) { return 10.0 + p.last; });
  const std::vector<std::vector<float>> sure(4, std::vector<float>(StepCosts::kWideCap - 1, 1.0F));
  for (const auto &[time, rows, milliseconds] : std::initializer_list<std::tuple<double, uint32_t, double>>{
           {std::numeric_limits<double>::infinity(), 64, 74.0},
           {74.0, 64, 74.0},
           {73.9, 48, 58.0},
           {57.0, 32, 42.0},
           {18.0, 8, 18.0},
           {17.0, 4, 18.0}}) {
    const StepCosts::Choice choice = costs.choose(sure, {}, time);
    require(choice.step.rows == rows && choice.milliseconds == milliseconds,
            "a cycle of " + std::to_string(time) + " ms took " + std::to_string(choice.step.rows) + " rows at " +
                std::to_string(choice.milliseconds) + " ms");
  }
  costs.observeContext({1, 8, StepCosts::kNarrowCap}, std::vector<uint32_t>{8}, std::vector<uint64_t>{30000},
                       18.0 + 3.0);
  const StepCosts::Choice deep = costs.choose(sure, std::vector<uint64_t>(4, 10000), 74.0);
  require(std::fabs(costs.contextCost() - 0.1) < 1e-12 && deep.step.rows == 48 &&
              std::fabs(deep.milliseconds - 66.0) < 1e-9,
          "a cycle's passes over history did not count toward its time: " + std::to_string(deep.step.rows) +
              " rows at " + std::to_string(deep.milliseconds) + " ms");
  const StepCosts unmeasured(kLanes, kClasses, 64, false);
  const StepCosts::Choice block = unmeasured.choose(sure, {}, 1.0);
  require(block.step.rows == 32 && block.step.laneCap == StepCosts::kNarrowCap,
          "a lane count no table prices did not take eight rows a lane");
  std::mt19937_64 random(0xc7c1e);
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  for (uint32_t trial = 0; trial < 400; ++trial) {
    const uint32_t lanes = 1 + trial % kLanes;
    const StepCosts table = measuredTable(kClasses, 64, trial % 3 == 1, [&](uint32_t, const StepCosts::Point &p) {
      return 5.0 + p.last * (0.25 + unit(random));
    });
    std::vector<std::vector<float>> curves(lanes);
    for (std::vector<float> &curve : curves) {
      curve.resize(random() % StepCosts::kWideCap);
      for (float &chance : curve)
        chance = static_cast<float>(unit(random));
      std::ranges::sort(curve, std::greater<>());
    }
    const StepCosts::Choice free = table.choose(curves);
    const double time = free.milliseconds * 1.25 * unit(random);
    const StepCosts::Choice bounded = table.choose(curves, {}, time);
    require(free.milliseconds <= time
                ? bounded.step.rows == free.step.rows && bounded.step.laneCap == free.step.laneCap &&
                      bounded.milliseconds == free.milliseconds && bounded.expected == free.expected
                : (bounded.milliseconds <= time || bounded.step.rows == lanes) &&
                      bounded.expected / bounded.milliseconds <= free.expected / free.milliseconds,
            "trial " + std::to_string(trial) + ": a cycle of " + std::to_string(time) + " ms took " +
                std::to_string(bounded.step.rows) + " rows at " + std::to_string(bounded.milliseconds) +
                " ms, unbounded " + std::to_string(free.step.rows) + " at " + std::to_string(free.milliseconds));
  }
}

// Before its lane count is measured, a cycle takes eight rows a lane at the narrow cap, no more than the chances fill
// nor the table's rows; lanes without a chance past their anchors take those alone.
void unmeasuredAndBounds() {
  const StepCosts unmeasured(kLanes, kClasses, 32, false);
  for (const uint32_t lanes : ExecutionLimits::measuredLanes(kLanes)) {
    const std::vector<std::vector<float>> sure(lanes, std::vector<float>(StepCosts::kWideCap - 1, 1.0F)),
        three(lanes, std::vector<float>(3, 0.5F)), none(lanes);
    const StepCosts::Choice block = unmeasured.choose(sure);
    require(block.step.rows == std::min(8 * lanes, 32U) && block.step.laneCap == StepCosts::kNarrowCap &&
                block.milliseconds == 0.0,
            "an unmeasured table did not take eight rows a lane at " + std::to_string(lanes) + " lanes");
    require(unmeasured.choose(three).step.rows == 4 * lanes,
            "an unmeasured table took rows the lanes' chances do not fill");
    require(unmeasured.choose(none).step.rows == lanes, "lanes of no chance took more than their anchors");
    for (const StepCosts::Point &point : unmeasured.points(lanes))
      require(point.last <= 32 && point.first >= lanes, "a point lies outside its lanes' rows in one pass");
  }
  const StepCosts measured = measuredTable(kClasses, 64, false, [](uint32_t, const StepCosts::Point &p) {
    return 10.0 + p.last;
  });
  for (const uint32_t lanes : ExecutionLimits::measuredLanes(kLanes))
    require(measured.choose(std::vector<std::vector<float>>(lanes)).step.rows == lanes,
            "measured lanes of no chance took more than their anchors");
}

// A lane's chances: its tree's and its lookup chain's, largest first, at most a block's rows past its anchor and its
// tree's depth.
void laneChancesBound() {
  constexpr uint32_t kBlock = SPLASH_TARGET_VERIFY_ROWS;
  require(VerifyBudget::laneChances(std::vector<float>{0.9F, 0.5F, 0.2F}, std::vector<float>{0.8F, 0.6F},
                                    kBlock - 1) == std::vector<float>{0.9F, 0.8F, 0.6F, 0.5F, 0.2F},
          "a lane's chances did not merge its tree's and its lookup's");
  require(VerifyBudget::laneChances(std::vector<float>(kBlock, 0.5F), std::vector<float>(kBlock, 0.7F), kBlock)
                  .size() == kBlock - 1,
          "a lane's chances ran past a block's rows");
  const std::vector<std::vector<float>> last{
      VerifyBudget::laneChances(std::vector<float>(kBlock - 1, 0.9F), std::vector<float>{}, 1)};
  const StepCosts flat = measuredTable(kClasses, 64, false, [](uint32_t, const StepCosts::Point &) { return 1.0; });
  require(last[0] == std::vector<float>{0.9F} && flat.choose(last).expected <= 2.0,
          "a lane's chances ran past its tree's depth");
}

// A lane count's fit from its samples alone: the decayed least-squares line, its slope shrunk toward the seed's as five
// cycles a row a lane apart would pull it, and the floor.
struct LineSamples final {
  double w = 0.0, r = 0.0, rr = 0.0, t = 0.0, rt = 0.0, k = 0.0;

  void add(uint32_t rows, uint32_t tokens, double milliseconds) {
    w = 0.97 * w + 1.0;
    r = 0.97 * r + rows;
    rr = 0.97 * rr + double(rows) * rows;
    t = 0.97 * t + milliseconds;
    rt = 0.97 * rt + rows * milliseconds;
    k = 0.97 * k + tokens;
  }
  [[nodiscard]] double mean() const { return t / w; }
  // The line's intercept and slope.
  [[nodiscard]] std::pair<double, double> line(uint32_t lanes) const {
    const double meanRows = r / w, meanTime = t / w;
    const double spread = std::max(rr / w - meanRows * meanRows, 0.0);
    const double covariance = rt / w - meanRows * meanTime;
    const uint32_t last = lanes * StepCosts::kNarrowCap;
    const double seedSlope = (CostLine::seed(lanes, last) - CostLine::seed(lanes, lanes)) / double(last - lanes);
    const double prior = seedSlope * meanTime / CostLine::seed(lanes, static_cast<uint32_t>(std::lround(meanRows)));
    const double slope =
        std::max((w * covariance + 5.0 * lanes * lanes * prior) / (w * spread + 5.0 * lanes * lanes), 0.0);
    return {meanTime - slope * meanRows, slope};
  }
  [[nodiscard]] double floor(uint32_t lanes) const { return std::min(line(lanes).second, t / r) * k / t; }
  // Whether a cost line's fit is this one.
  [[nodiscard]] bool fits(uint32_t lanes, const std::optional<std::pair<double, double>> &fit) const {
    const auto [intercept, slope] = line(lanes);
    return fit && std::fabs(fit->second - slope) <= 1e-9 * std::max(1.0, slope) &&
           std::fabs(fit->first - intercept) <= 1e-9 * mean();
  }
};

// The classes of Qwen3.8-Flash-Next's steps of up to its store's round of 32 rows on an Apple10 GPU.
constexpr uint32_t kStreamedClasses[] = {1, 2, 3, 4, 9, 16, 17, 25};

// The cost line of a streamed-expert target's cycles, recomputed from the samples, and its floor: the line's slope, at
// most the cycles' time a row, times their tokens per ms. Constrained cycles keep their own.
void costLineFitsTheSamples() {
  require(CostLine::seed(1, 8) == 1.0 && CostLine::seed(2, 2) == 0.5 &&
              std::fabs(CostLine::seed(2, 6) - 0.66) < 1e-12 &&
              std::fabs(CostLine::seed(4, 12) - 0.57) < 1e-12,
          "the cost line's seed is not 1.6.2's");
  for (uint32_t lanes = 1; lanes <= kLanes; ++lanes) {
    CostLine costs(kLanes, kStreamedClasses);
    // The seed's floor: 0.4 / 4.2, 0.5 / 3.5, 0.55 / 3.15 and 0.6 / 2.8 at
    // one to four lanes, and four lanes' 0.6 / 2.8 past them (their seed).
    const double seedSlope = (1.0 - CostLine::seed(lanes, lanes)) / (7.0 * lanes);
    const double seedFloor = seedSlope * lanes / CostLine::seed(lanes, lanes);
    require(!costs.line(lanes, false) && std::fabs(costs.floor(lanes, false) - seedFloor) <= 1e-12 &&
                std::fabs(seedFloor - std::array{0.4 / 4.2, 0.5 / 3.5, 0.55 / 3.15, 0.6 / 2.8}[std::min(lanes, 4U) - 1]) <=
                    1e-12,
            std::to_string(lanes) + " lanes: before a sample the cost line had a fit, or its floor is not the seed's");
    std::mt19937_64 random(0xc057 + lanes);
    std::uniform_int_distribution<uint32_t> rowsOf(lanes, lanes * StepCosts::kNarrowCap);
    std::uniform_real_distribution<double> noise(-1.0, 1.0);
    LineSamples samples;
    for (uint32_t cycle = 0; cycle < 90; ++cycle) {
      const uint32_t rows = rowsOf(random), tokens = cycle < 45 ? rows : lanes;
      const double milliseconds = 12.0 + 0.6 * rows + 0.5 * noise(random);
      costs.observe(lanes, false, rows, tokens, milliseconds);
      samples.add(rows, tokens, milliseconds);
      require(samples.fits(lanes, costs.line(lanes, false)),
              std::to_string(lanes) + " lanes: the cost line is not 1.6.2's fit of its samples after cycle " +
                  std::to_string(cycle));
      const double floor = costs.floor(lanes, false);
      if ((cycle + 1) % CostLine::kExploreCycles == CostLine::kExploreCycles - 1)
        require(floor == 0.0, std::to_string(lanes) + " lanes: the 32nd cycle of a lane count had a floor");
      else
        require(floor > 0.0 && std::fabs(floor - samples.floor(lanes)) <= 1e-9 * samples.floor(lanes),
                std::to_string(lanes) + " lanes: the floor after cycle " + std::to_string(cycle) +
                    " is not the line's slope times its latest cycles' tokens per ms");
    }
    require(!costs.line(lanes, true) && std::fabs(costs.floor(lanes, true) - seedFloor) <= 1e-12,
            "an unconstrained cycle taught the constrained line");
    // A cold start: a cycle of every row at twenty times the time of the anchors' cycles after it puts the line's
    // intercept below nothing, and the floor is the cycles' tokens a row, 1, which a certain row passes.
    CostLine cold(kLanes, kStreamedClasses);
    LineSamples start;
    for (uint32_t cycle = 0; cycle < 6; ++cycle) {
      const uint32_t rows = cycle ? lanes : lanes * StepCosts::kNarrowCap;
      const double milliseconds = cycle ? 20.0 : 400.0;
      cold.observe(lanes, false, rows, rows, milliseconds);
      start.add(rows, rows, milliseconds);
    }
    require(start.line(lanes).first < 0.0 && start.line(lanes).second * start.k / start.t > 1.0,
            std::to_string(lanes) + " lanes: the cold start's line does not price a row over the cycles' time a row");
    require(std::fabs(cold.floor(lanes, false) - 1.0) <= 1e-12,
            std::to_string(lanes) + " lanes: a slope over the cycles' time a row put the floor at " +
                std::to_string(cold.floor(lanes, false)) + ", not at their tokens a row");
  }
}

// A streamed-expert target's step: every 32nd cycle eight rows a lane at no floor, else the last rows of the class that
// holds the anchors and the chances at least the floor. A stall counts at twice its price or the mean.
void costLineChoosesItsSteps() {
  constexpr uint32_t kNarrow = StepCosts::kNarrowCap;
  // The last rows of the class of a step of `rows` rows.
  const auto classEnd = [](uint32_t rows) {
    const auto next = std::upper_bound(std::begin(kStreamedClasses), std::end(kStreamedClasses), rows);
    return next == std::end(kStreamedClasses) ? UINT32_MAX : *next - 1;
  };
  // The step of `chances` at `floor`, for lanes holding `holds`: the wide cap where the floor passes more than eight
  // rows of a lane.
  const auto stepOf = [&](const std::vector<std::vector<float>> &chances, const std::vector<uint32_t> &holds,
                          float floor) {
    uint32_t passed = 0, cap = kNarrow, most = 0;
    for (size_t lane = 0; lane < chances.size(); ++lane) {
      uint32_t rows = 1;
      for (const float chance : chances[lane])
        rows += chance >= floor;
      rows = std::min(rows, holds[lane]);
      passed += rows;
      if (rows > kNarrow) cap = StepCosts::kWideCap;
    }
    for (const uint32_t held : holds) most += std::min(held, cap);
    return splash::ops::StepRows{uint32_t(holds.size()), std::min(classEnd(std::max(passed, kNarrow)), most), cap};
  };
  for (uint32_t lanes = 1; lanes <= kLanes; ++lanes) {
    const std::string label = std::to_string(lanes) + " lanes: ";
    std::vector<uint32_t> holds(lanes, StepCosts::kWideCap);
    holds.back() = lanes > 1 ? 3 : StepCosts::kWideCap;
    // Each lane's chances no more than it holds past its anchor.
    const auto curves = [&](float chance) {
      std::vector<std::vector<float>> made;
      for (const uint32_t held : holds)
        made.emplace_back(held - 1, chance);
      return made;
    };
    const splash::ops::StepRows block = StepCosts::block(holds);
    const std::vector<std::vector<float>> none(lanes);
    CostLine costs(kLanes, kStreamedClasses);
    // Before a sample, at the seed's floor: certain chances take every row held, and chances of 0.05 or none eight.
    const auto seedFloor = static_cast<float>(costs.floor(lanes, false));
    const splash::ops::StepRows every = StepCosts::block(holds, StepCosts::kWideCap);
    for (const auto &[chances, rows, cap] :
         {std::tuple{curves(1.0F), every.rows, every.laneCap}, std::tuple{curves(0.05F), kNarrow, kNarrow},
          std::tuple{none, kNarrow, kNarrow}}) {
      const StepCosts::Choice first = costs.choose(chances, holds, false);
      require(first.step.lanes == lanes && first.step.rows == rows && first.step.laneCap == cap &&
                  first.floor == seedFloor && seedFloor > 0.05F && first.expected == 0.0 && first.milliseconds == 0.0,
              label + "before a sample the step is " + std::to_string(first.step.rows) + " rows at a floor of " +
                  std::to_string(first.floor) + ", not the " + std::to_string(rows) + " its seed's floor passes");
    }
    // A line whose rows cost next to nothing, over cycles that retain their
    // anchors alone. `samples` keeps what the line saw.
    LineSamples samples;
    const auto cycleOf = [&](uint32_t rows) {
      costs.observe(lanes, false, rows, lanes, 20.0);
      samples.add(rows, lanes, 20.0);
    };
    for (uint32_t cycle = 0; cycle < 30; ++cycle)
      cycleOf(lanes + cycle % (lanes * (kNarrow - 1) + 1));
    const float floor = costs.choose(none, holds, false).floor;
    require(floor > 0.0F && floor < 0.05F && std::fabs(floor - samples.floor(lanes)) <= 1e-6 * samples.floor(lanes),
            label + "the step's floor is not its line's");
    // Eight rows where no chance reaches the floor. Past it, a chance at the floor passes into the next class and one
    // just under it does not.
    const float under = std::nextafter(floor, 0.0F);
    require(costs.choose(none, holds, false).step.rows == kNarrow &&
                costs.choose(curves(under), holds, false).step.rows == kNarrow,
            label + "chances under the floor did not leave the step eight rows in all");
    if (lanes > 1) {
      const std::vector<uint32_t> full(lanes, StepCosts::kWideCap);
      std::vector<std::vector<float>> edge(lanes);
      edge.front().assign(kNarrow - lanes, 1.0F);
      edge.back() = {under};
      const StepCosts::Choice below = costs.choose(edge, full, false);
      edge.back() = {floor, under};
      const StepCosts::Choice atFloor = costs.choose(edge, full, false);
      require(below.step.rows == kNarrow && atFloor.step.rows == classEnd(kNarrow + 1) &&
                  atFloor.step.laneCap == kNarrow && atFloor.floor == floor && atFloor.expected == 0.0 &&
                  atFloor.milliseconds == 0.0,
              label + "a chance under the floor and one at it gave " + std::to_string(below.step.rows) + " and " +
                  std::to_string(atFloor.step.rows) + " rows, not eight and the last of the class past it");
    }
    // Certain chances past the rows a lane holds take those it holds.
    const std::vector<std::vector<float>> wide(lanes, std::vector<float>(StepCosts::kWideCap - 1, 1.0F));
    require(costs.choose(wide, holds, false).step.rows == every.rows,
            label + "certain chances did not take the rows each lane holds");
    // Every step the chances fill, drawn at random among lanes that hold 1 to a verify block's rows.
    std::mt19937_64 random(0xf100 + lanes);
    for (uint32_t trial = 0; trial < 300; ++trial) {
      std::vector<uint32_t> held(lanes);
      std::vector<std::vector<float>> chances(lanes);
      for (uint32_t lane = 0; lane < lanes; ++lane) {
        held[lane] = 1 + random() % StepCosts::kWideCap;
        chances[lane].resize(random() % held[lane]);
        for (float &chance : chances[lane]) {
          const uint64_t kind = random() % 4;
          chance = kind == 0 ? floor : kind == 1 ? under : kind == 2 ? 1.0F : 0.0F;
        }
        std::ranges::sort(chances[lane], std::greater<>());
      }
      const StepCosts::Choice got = costs.choose(chances, held, false);
      const splash::ops::StepRows step = stepOf(chances, held, floor);
      require(got.step.lanes == lanes && got.step.rows == step.rows && got.step.laneCap == step.laneCap &&
                  got.floor == floor,
              label + "trial " + std::to_string(trial) + ": the step is " + std::to_string(got.step.rows) +
                  " rows at a cap of " + std::to_string(got.step.laneCap) + ", not the " + std::to_string(step.rows) +
                  " that end the class of the rows its floor passes, at " + std::to_string(step.laneCap));
    }
    // Every 32nd cycle explores, whatever the chances; the constrained cycles count their own.
    cycleOf(lanes);
    const StepCosts::Choice explored = costs.choose(none, holds, false);
    require(explored.step.rows == block.rows && explored.floor == 0.0F,
            label + "the 32nd cycle did not explore eight rows a lane at no floor");
    for (uint32_t cycle = 0; cycle < 5; ++cycle)
      costs.observe(lanes, true, lanes + cycle, lanes, 30.0);
    require(costs.choose(none, holds, true).floor > 0.0F &&
                costs.choose(none, holds, false).floor == 0.0F,
            label + "the constrained cycles explored at the unconstrained cycles' count, or moved it");
    cycleOf(block.rows);
    require(costs.choose(none, holds, false).floor > 0.0F,
            label + "the cycle after an exploration explored again");
    // A stall counts as a cycle of twice the larger of its line's price and the mean: at the fewest rows the mean
    // bounds it, at the most the price.
    const auto [intercept, slope] = samples.line(lanes);
    for (const uint32_t rows : {lanes, lanes * kNarrow}) {
      const double price = intercept + slope * rows;
      require(rows == lanes ? price < samples.mean() : price > samples.mean(),
              label + "the line's price at " + std::to_string(rows) + " rows is not on its side of the mean");
      CostLine stalled = costs;
      stalled.observe(lanes, false, rows, lanes, 5.0 * samples.mean());
      LineSamples bounded = samples;
      bounded.add(rows, lanes, 2.0 * std::max(price, samples.mean()));
      require(stalled.line(lanes, false) != costs.line(lanes, false), "a stall of five times the mean did not count");
      require(bounded.fits(lanes, stalled.line(lanes, false)),
              "a stall of five times the mean did not count at twice the larger of its line's price and the mean");
    }
  }
}

// The steps no costs choose: under --verify-rows all eight rows a lane, no more than each lane holds; and a forced
// step, at the cap it names, else at the one its rows need.
void stepsOfNoCost() {
  const std::vector<uint32_t> holds{3, 16, 1, 9};
  const splash::ops::StepRows all = StepCosts::block(holds);
  require(all.lanes == 4 && all.rows == 3 + 8 + 1 + 8 && all.laneCap == StepCosts::kNarrowCap,
          "a step of --verify-rows all took " + std::to_string(all.rows) + " rows, not eight a lane that holds them");
  for (const auto &[lanes, rows, cap, expected] :
       {std::tuple{2U, 16U, std::optional<uint32_t>(StepCosts::kWideCap), splash::ops::StepRows{2, 16, 16}},
        std::tuple{2U, 16U, std::optional<uint32_t>(), splash::ops::StepRows{2, 16, 8}},
        std::tuple{2U, 40U, std::optional<uint32_t>(), splash::ops::StepRows{2, 32, 16}},
        std::tuple{3U, 1U, std::optional<uint32_t>(), splash::ops::StepRows{3, 3, 8}},
        std::tuple{4U, 40U, std::optional<uint32_t>(StepCosts::kNarrowCap), splash::ops::StepRows{4, 32, 8}}}) {
    const splash::ops::StepRows got = StepCosts::forced(lanes, rows, cap);
    require(got.lanes == expected.lanes && got.rows == expected.rows && got.laneCap == expected.laneCap,
            "a forced step of " + std::to_string(rows) + " rows over " + std::to_string(lanes) + " lanes took " +
                std::to_string(got.rows) + " at cap " + std::to_string(got.laneCap));
  }
}

// Tables of no, unsorted or later-starting classes or of no rows, a table past the startup runway, replays of no point,
// a point short or no time, and lane counts outside a batch are refused.
void invalidSteps() {
  for (const std::vector<uint32_t> &classes :
       {std::vector<uint32_t>{}, std::vector<uint32_t>{3, 9}, std::vector<uint32_t>{1, 9, 3}})
    rejects([&] { StepCosts costs(kLanes, classes, 64, false); }, "invalid step classes",
            "impossible classes made a table");
  rejects([&] { StepCosts costs(kLanes, kClasses, 0, false); }, "invalid step classes", "a table of no rows was made");
  rejects([&] { StepCosts costs(0, kClasses, 64, false); }, "invalid step classes", "a table of no lanes was made");
  // Eight lanes of eight rows hold their anchors alone.
  rejects([&] { StepCosts costs(kLanes, kClasses, kLanes, false); }, "hold nothing past its lanes' anchors",
          "a table of the anchors alone was made");
  // The startup runway holds each lane count's measurement from block 5: four lanes' 64 blocks hold 14 points, a MoE
  // target's most, and eight lanes' 128 as many at 128 rows; a class every row makes runs past them.
  static_assert(ExecutionLimits::runwayPages(32, 1, 1) == 64 && ExecutionLimits::runwayPages(32, 4, 1) == 64 &&
                ExecutionLimits::runwayPages(32, 8, 1) == 128 && ExecutionLimits::runwayPages(128, 5, 1) == 128);
  std::vector<uint32_t> everyRow;
  for (uint32_t row = 1; row <= 128; ++row) everyRow.push_back(row);
  const StepCosts every(8, everyRow, 128, false), moe(8, kClasses, 128, true), four(4, kClasses, 64, true);
  rejects([&] { every.requireRunway(5, ExecutionLimits::runwayPages(128, 8, 1)); }, "startup runway",
          "a table whose measurement runs past the startup runway was taken");
  moe.requireRunway(5, ExecutionLimits::runwayPages(32, 8, 1));
  four.requireRunway(5, ExecutionLimits::runwayPages(32, 4, 1));
  StepCosts costs(kLanes, kClasses, 64, false);
  const size_t points = costs.points(2).size();
  for (const std::vector<std::vector<double>> &replays :
       {std::vector<std::vector<double>>{}, {std::vector<double>(points - 1, 1.0)},
        {std::vector<double>(points, 1.0), std::vector<double>(points, 0.0)},
        {std::vector<double>(points, NAN)}})
    rejects([&] { costs.measure(2, replays); }, "invalid step replays", "impossible replays were measured");
  require(!costs.measured(2), "refused replays measured a lane count");
  for (const uint32_t lanes : {0U, kLanes + 1}) {
    rejects([&] { static_cast<void>(costs.points(lanes)); }, "invalid step lane count",
            "points of an impossible lane count were given");
    rejects([&] { costs.measure(lanes, std::vector<std::vector<double>>{std::vector<double>(points, 1.0)}); },
            "invalid step lane count", "an impossible lane count was measured");
    rejects([&] { static_cast<void>(costs.choose(std::vector<std::vector<float>>(lanes))); },
            "invalid step lane count", "a step of an impossible lane count was chosen");
  }
  // A cycle of rows or tokens out of its bounds or of no time, lanes that hold no rows of their own, and lane counts
  // outside a batch are refused.
  for (const std::vector<uint32_t> &classes :
       {std::vector<uint32_t>{}, std::vector<uint32_t>{3, 9}, std::vector<uint32_t>{1, 9, 3}})
    rejects([&] { CostLine line(kLanes, classes); }, "invalid step classes", "impossible classes made a cost line");
  rejects([&] { CostLine line(0, kStreamedClasses); }, "invalid step classes", "a cost line of no lanes was made");
  CostLine line(kLanes, kStreamedClasses);
  for (const auto &[rows, tokens, milliseconds] :
       {std::tuple{1U, 2U, 10.0}, std::tuple{33U, 2U, 10.0}, std::tuple{4U, 1U, 10.0}, std::tuple{4U, 5U, 10.0},
        std::tuple{4U, 2U, 0.0}, std::tuple{4U, 2U, double(NAN)}})
    rejects([&] { line.observe(2, false, rows, tokens, milliseconds); }, "invalid cost line cycle",
            "an impossible cycle was a sample");
  require(!line.line(2, false), "a refused cycle was a sample");
  const std::vector<std::vector<float>> two(2);
  rejects([&] { static_cast<void>(line.choose(two, std::vector<uint32_t>{8}, false)); },
          "a step's lanes hold no rows of their own", "lanes that hold no rows of their own took a step");
  for (const uint32_t lanes : {0U, kLanes + 1}) {
    rejects([&] { static_cast<void>(line.floor(lanes, false)); }, "invalid cost line lane count",
            "an impossible lane count had a floor");
    rejects([&] { line.observe(lanes, false, 4, 4, 10.0); }, "invalid cost line lane count",
            "an impossible lane count's cycle was a sample");
  }
}

// A start measures each width up to eight, then 16 and 32 below its lanes, and its lanes; each table is that of a
// runtime of so many lanes, and a MoE target's fit the startup runway at 32 and 64 lanes.
void measuredWidths() {
  const auto widths = [](std::initializer_list<uint32_t> each) { return std::vector<uint32_t>(each); };
  require(ExecutionLimits::measuredLanes(1) == widths({1}) && ExecutionLimits::measuredLanes(5) == widths({1, 2, 3, 4, 5}) &&
              ExecutionLimits::measuredLanes(8) == widths({1, 2, 3, 4, 5, 6, 7, 8}) &&
              ExecutionLimits::measuredLanes(9) == widths({1, 2, 3, 4, 5, 6, 7, 8, 9}) &&
              ExecutionLimits::measuredLanes(16) == widths({1, 2, 3, 4, 5, 6, 7, 8, 16}) &&
              ExecutionLimits::measuredLanes(17) == widths({1, 2, 3, 4, 5, 6, 7, 8, 16, 17}) &&
              ExecutionLimits::measuredLanes(33) == widths({1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 33}) &&
              ExecutionLimits::measuredLanes(64) == widths({1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 64}),
          "a start measures other widths than each up to eight, 16 and 32 below its lanes, and its lanes");
  constexpr uint32_t kWide[] = {1, 3, 9, 17, 25, 33, 49, 65, 129, 193, 257, 321, 385, 449};
  constexpr uint32_t kMost = ExecutionLimits::maximumBatchWidth;
  const StepCosts most(kMost, kWide, ExecutionLimits::stepRows(kMost), true);
  for (const uint32_t lanes : {1U, 4U, 5U, 8U, 32U, 64U}) {
    const std::vector<uint32_t> measured = ExecutionLimits::measuredLanes(lanes);
    const StepCosts costs(lanes, kWide, ExecutionLimits::stepRows(lanes), true);
    costs.requireRunway(5, ExecutionLimits::runwayPages(128, lanes, 1));
    for (uint32_t width = 1; width <= lanes; ++width) {
      const std::string label = std::to_string(width) + " of " + std::to_string(lanes) + " lanes: ";
      if (!std::ranges::binary_search(measured, width)) {
        rejects([&] { static_cast<void>(costs.points(width)); }, "invalid step lane count",
                label + "a width the start does not measure has a table");
        continue;
      }
      const std::span<const StepCosts::Point> points = costs.points(width);
      require(points.back().last == ExecutionLimits::stepRows(width), label + "a table ends short of its rows");
      if (width > kMost)
        continue;
      const std::span<const StepCosts::Point> those = most.points(width);
      bool same = points.size() == those.size();
      for (size_t i = 0; same && i < points.size(); ++i)
        same = points[i].first == those[i].first && points[i].last == those[i].last &&
               points[i].cap == those[i].cap && points[i].rises == those[i].rises;
      require(same, label + "a table differs from the most lanes' of its width");
    }
  }
}

// A width between two measured ones or past the widest takes the step its own table would, its lanes priced at the
// slope between the nearest two. One those cannot price takes eight rows a lane.
void pricesBetweenMeasuredWidths() {
  constexpr uint32_t kWide[] = {1, 3, 9, 17, 25, 33, 49, 65, 129, 257, 385};
  // `past` more at the wide cap past eight rows a lane.
  const auto cost = [&](uint32_t lanes, const StepCosts::Point &p, double past) {
    return 8.0 + 2.0 * double(std::ranges::upper_bound(kWide, p.last) - std::begin(kWide)) + 0.5 * lanes +
           (p.cap == StepCosts::kWideCap ? 0.125 + (p.last > lanes * StepCosts::kNarrowCap ? past : 0.0) : 0.0);
  };
  const auto measuredAt = [&](uint32_t lanes, bool rising, const std::vector<uint32_t> &widths, double past = 0.0) {
    StepCosts costs(lanes, kWide, ExecutionLimits::stepRows(lanes), rising);
    for (const uint32_t width : widths) {
      std::vector<double> replay;
      for (const StepCosts::Point &point : costs.points(width))
        replay.push_back(cost(width, point, past));
      costs.measure(width, std::vector<std::vector<double>>(StepCosts::kReplays, replay));
    }
    return costs;
  };
  std::mt19937_64 random(0x1a9e5);
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  const auto curvesOf = [&](uint32_t lanes, uint32_t trial) {
    // The last trial's lanes are each certain of eight rows.
    if (trial == 20)
      return std::vector<std::vector<float>>(lanes, std::vector<float>(StepCosts::kNarrowCap - 1, 1.0F));
    std::vector<std::vector<float>> curves(lanes);
    for (std::vector<float> &curve : curves) {
      curve.resize(random() % StepCosts::kWideCap);
      for (float &chance : curve)
        chance = static_cast<float>(unit(random));
      std::ranges::sort(curve, std::greater<>());
    }
    return curves;
  };
  for (const bool rising : {false, true}) {
    const StepCosts every = measuredAt(64, rising, ExecutionLimits::measuredLanes(64)),
                    partly = measuredAt(64, rising, {1, 2, 3, 4, 5, 6, 7, 8, 32}),
                    steep = measuredAt(64, rising, ExecutionLimits::measuredLanes(64), 1.0);
    // Widths at no class's last rows, whose anchors alone no table prices.
    for (const uint32_t lanes : {9U, 12U, 15U, 17U, 20U, 31U, 33U, 40U, 47U, 63U}) {
      const StepCosts own = measuredAt(lanes, rising, ExecutionLimits::measuredLanes(lanes));
      for (uint32_t trial = 0; trial <= 20; ++trial) {
        const std::vector<std::vector<float>> curves = curvesOf(lanes, trial);
        const StepCosts::Choice measured = own.choose(curves);
        for (const StepCosts *costs : {&every, &partly}) {
          const StepCosts::Choice priced = costs->choose(curves);
          require(priced.step.rows == measured.step.rows && priced.step.laneCap == measured.step.laneCap &&
                      priced.milliseconds == measured.milliseconds && priced.expected == measured.expected &&
                      measured.milliseconds > 0.0,
                  std::to_string(lanes) + " lanes priced from other widths chose " +
                      std::to_string(priced.step.rows) + " rows at " + std::to_string(priced.milliseconds) +
                      " ms where their own table chose " + std::to_string(measured.step.rows) + " at " +
                      std::to_string(measured.milliseconds));
        }
      }
      const std::vector<std::vector<float>> sure = curvesOf(lanes, 20);
      const StepCosts::Choice steeper = steep.choose(sure), measured = own.choose(sure);
      require(steeper.step.rows == measured.step.rows && steeper.milliseconds == measured.milliseconds,
              std::to_string(lanes) + " lanes of eight rows each were priced at a wide cap's point");
    }
  }
  const StepCosts lone = measuredAt(64, false, {8});
  for (const uint32_t lanes : {4U, 8U, 12U}) {
    const std::vector<std::vector<float>> sure(lanes, std::vector<float>(StepCosts::kWideCap - 1, 1.0F));
    const StepCosts::Choice choice = lone.choose(sure);
    require(lanes == 8 ? choice.milliseconds > 0.0
                       : choice.milliseconds == 0.0 && choice.step.rows == 8 * lanes &&
                             choice.step.laneCap == StepCosts::kNarrowCap,
            std::to_string(lanes) + " lanes beside a lone measured width were priced, or its own not");
  }
  // Eight lanes 10 ms cheaper than seven, as noise can make them.
  StepCosts cheaper(64, kWide, ExecutionLimits::stepRows(64), true);
  for (uint32_t width = 1; width <= 8; ++width) {
    std::vector<double> replay;
    for (const StepCosts::Point &point : cheaper.points(width))
      replay.push_back(cost(width, point, 0.0) - (width == 8 ? 10.0 : 0.0));
    cheaper.measure(width, std::vector<std::vector<double>>(StepCosts::kReplays, replay));
  }
  const auto pastTheWidest = [](const StepCosts &costs, uint32_t widest, uint32_t lanes) {
    const std::vector<std::vector<float>> sure(lanes, std::vector<float>(StepCosts::kWideCap - 1, 1.0F)),
        none(lanes);
    const StepCosts::Choice taken = costs.choose(sure), anchors = costs.choose(none);
    const uint32_t last = costs.points(widest).back().last;
    const std::string label = std::to_string(lanes) + " lanes past " + std::to_string(widest) + ": ";
    require(lanes >= last ? taken.milliseconds == 0.0 && taken.step.rows == StepCosts::kNarrowCap * lanes &&
                                taken.step.laneCap == StepCosts::kNarrowCap
                          : taken.step.rows == last && anchors.milliseconds > 0.0,
            label + "were priced past the widest's steps, took other rows than its most, or their anchors at no "
                    "cost");
  };
  for (const uint32_t lanes : {3U, 4U, 5U, 31U, 32U, 33U, 40U, 64U})
    pastTheWidest(measuredAt(64, true, {1, 2}), 2, lanes);
  for (const uint32_t lanes : {9U, 12U, 16U, 17U, 40U, 64U})
    pastTheWidest(cheaper, 8, lanes);
}

// A measured lane count's residual: the decayed mean of its cycles' walls, at most twice their predicted costs, less
// those costs. Other lane counts have none, and k learns from measured widths alone.
void stepResiduals() {
  using splash::model::ExecutionLimits;
  constexpr uint32_t kWide[] = {1, 3, 9, 17, 25, 33, 49, 65, 129, 257, 385};
  // Up to 16 of 64 lanes measured, each step of a width at 10 ms and 1 more
  // a lane: 8 lanes' steps up to 64 rows cost 18, 16 lanes' 26.
  StepCosts costs(64, kWide, ExecutionLimits::stepRows(64), false);
  for (const uint32_t width : {1U, 2U, 3U, 4U, 5U, 6U, 7U, 8U, 16U})
    costs.measure(width, std::vector<std::vector<double>>(
                             StepCosts::kReplays, std::vector<double>(costs.points(width).size(), 10.0 + width)));
  const auto cycle = [&](uint32_t lanes, double milliseconds) {
    costs.observeContext({lanes, 2 * lanes, StepCosts::kNarrowCap}, std::vector<uint32_t>(lanes, 2),
                         std::vector<uint64_t>(lanes, 0), milliseconds);
  };
  require(!costs.residual(8) && !costs.residual(64), "a lane count had a residual before its cycles");
  cycle(8, 20.0);
  require(costs.residual(8) == 2.0, "a cycle 2 ms over its price is not its lane count's residual");
  // 12 lanes, priced at 8 lanes' 18 and 4 more: a count the start does not measure.
  cycle(12, 40.0);
  require(!costs.residual(12) && costs.residual(8) == 2.0, "a count the start does not measure kept a residual");
  // A stall of 100 ms counts at twice its predicted 18.
  cycle(8, 100.0);
  const double decay = StepCosts::kContextDecay;
  require(std::fabs(*costs.residual(8) - (2.0 * decay + 18.0) / (decay + 1.0)) < 1e-12,
          "a lane count's residual is not its cycles' decayed mean, a stall at twice its price");
  // 64 lanes' 128 rows, priced at 16 lanes' 26 and 48 more.
  cycle(64, 80.0);
  require(costs.residual(64) == 6.0, "a count memory kept from its measurement had no residual of its cycles");
  // At 30K tokens of history a lane: cycles of 12 and 64 lanes leave k none,
  // and one of 16 lanes, 24 ms past its price over 480 passes, makes it 0.05.
  const auto historied = [&](uint32_t lanes, double milliseconds) {
    costs.observeContext({lanes, 2 * lanes, StepCosts::kNarrowCap}, std::vector<uint32_t>(lanes, 2),
                         std::vector<uint64_t>(lanes, 30000), milliseconds);
  };
  historied(12, 60.0);
  historied(64, 120.0);
  require(costs.contextCost() == 0.0, "a cycle of a count priced from other counts' tables taught k");
  historied(16, 50.0);
  require(std::fabs(costs.contextCost() - 0.05) < 1e-12, "a measured count's cycle did not teach k");
}

// Past four lanes a cost line's seed is four lanes' shape at as many rows a lane, at 64 lanes too.
void costLinePastEightLanes() {
  for (const uint32_t lanes : {9U, 33U, 64U})
    for (const uint32_t perLane : {1U, 2U, 3U, 8U})
      require(CostLine::seed(lanes, perLane * lanes) == CostLine::seed(4, perLane * 4),
              "the seed of " + std::to_string(lanes) + " lanes is not four lanes' shape");
  CostLine line(64, kStreamedClasses);
  require(std::fabs(line.floor(64, false) - 0.6 / 2.8) <= 1e-12, "64 lanes' seed floor is not four lanes'");
  line.observe(64, false, 128, 100, 40.0);
  require(line.line(64, false).has_value(), "a cycle of 64 lanes was no sample");
}

void residentRows() {
  splash::model::DraftAcceptance<3> acceptance;
  const double prior = acceptance.conditional(0);
  require(prior == 0.75, "a new request did not start with two 75% trials");
  acceptance.observe(3, 1);
  require(std::fabs(acceptance.conditional(0) - (0.85 * 1.5 + 1) / (0.85 * 2 + 1)) < 1e-12 &&
              std::fabs(acceptance.conditional(1) - (0.85 * 1.5) / (0.85 * 2 + 1)) < 1e-12 &&
              acceptance.conditional(2) == prior,
          "the first observation did not decay the prior at exactly the tested depths");
  const double second = acceptance.conditional(1);
  acceptance.observe(3, 0);
  require(acceptance.conditional(1) == second && acceptance.conditional(2) == prior,
          "a first-token rejection trained later depths");
  for (uint32_t i = 0; i < 100; ++i) acceptance.observe(3, 2);
  require(acceptance.conditional(0) > 0.999 && acceptance.conditional(1) > 0.999 &&
              acceptance.conditional(2) < 0.001,
          "the prior kept pulling measured acceptance toward 75%");

  RowCosts costs(kLanes);
  std::array<RowCosts::Options, kLanes> lanes{};
  require(costs.choose({}, 64, false).rows == 0, "a terminal batch requested verification");
  for (uint32_t n = 1; n <= kLanes; ++n) {
    auto &lane = lanes[n - 1];
    for (uint32_t j = 0; j < 3; ++j) lane.draft.append(0.9);
    const auto batch = std::span(lanes).first(n);
    require(costs.choose(batch, 64, false, 100.0).rows == n, "unpriced rows delayed a waiting prompt");
    if (n >= 4) {
      const auto direct = costs.choose(batch, 64, false);
      require(direct.rows == n && direct.maxDepth == 0 && direct.milliseconds == 0.0,
              "an unmeasured wide width did not start with its anchors alone");
      costs.observe(n, false, direct, n, 20.0);
    } else {
      costs.observe(n, false, {.rows = n}, n, 20.0);
    }
    require(costs.choose(batch, 64, false).rows > n, "a measured width could not draft");
    for (uint32_t depth = 1; depth <= 3; ++depth)
      for (uint32_t rows = n + depth; rows <= n * (1 + depth); ++rows)
        costs.observe(n, false, {.rows = rows, .maxDepth = depth}, n, rows == 4 * n ? 25.0 : 40.0);
    const auto choice = costs.choose(batch, 64, false, 26.0);
    require(choice.rows == 4 * n && choice.maxDepth == 3 && choice.milliseconds == 25.0,
            "a cheaper later row count was not priced");
    for (uint32_t i = 0; i < n; ++i)
      require(choice.picks[i].depth == 3 && !choice.picks[i].lookup, "a wide lane could not draft three rows");
    require(costs.choose(batch, 64, false, 19.0).rows == n, "an over-budget step lost its anchors or drafted");
    require(costs.choose(batch, 64, true, 26.0).rows == n, "constrained steps borrowed another policy's prices");
  }
  for (uint32_t n = 1; n <= kLanes; ++n) {
    for (uint32_t j = 0; j < 7; ++j) lanes[n - 1].lookup.append(0.99);
    costs.observe(n, false, {.rows = 8 * n}, n, 20.0);
    const auto copy = costs.choose(std::span(lanes).first(n), 64, false, 20.0);
    require(copy.maxDepth == 0 && copy.rows == 8 * n, "copy lanes could not fill their verification blocks");
  }

  // A copy lane can offer a worse predictor too. The planner must take one
  // whole chain there and still give the non-copying lane its best prefix.
  lanes = {};
  for (uint32_t j = 0; j < 7; ++j) lanes[7].lookup.append(0.99);
  lanes[7].draft.append(1.0);
  lanes[2].draft.append(0.95);
  lanes[2].draft.append(0.85);
  lanes[2].draft.append(0.05);
  RowCosts mixed(kLanes);
  const auto cold = mixed.choose(lanes, 64, false);
  require(cold.picks[7].lookup && cold.maxDepth == 2, "a cold width blocked lookup or counted its copies as passes");
  mixed.observe(8, false, cold, 8, 21.0);
  auto noCopy = lanes;
  noCopy[7].lookup = {};
  require(mixed.choose(noCopy, 64, false, 21.0).maxDepth > 0, "a direct probe displaced a priced bounded draft");
  const auto direct = mixed.choose(noCopy, 64, false);
  require(direct.rows == 8 && direct.milliseconds == 0.0, "a predictor fit replaced the first direct measurement");
  mixed.observe(8, false, direct, 8, 20.0);
  for (uint32_t depth = 0; depth <= 3; ++depth)
    for (uint32_t rows = 8 + depth; rows <= 15 + depth; ++rows)
      mixed.observe(8, false, {.rows = rows, .maxDepth = depth}, 8, !depth ? 20.0 : rows == 18 ? 30.0 : 21.0);
  const auto choice = mixed.choose(lanes, 64, false);
  require(choice.rows == 17 && choice.maxDepth == 2 && choice.picks[7].lookup && choice.picks[7].depth == 7 &&
              !choice.picks[2].lookup && choice.picks[2].depth == 2,
          "the measured mixed cycle did not choose seven copied and two predicted rows");
  const auto copyOnly = mixed.choose(lanes, 64, false, 20.0);
  require(copyOnly.maxDepth == 0 && copyOnly.rows == 15 && copyOnly.picks[7].depth == 7,
          "a copy-only cycle paid the predictor cost");
  require(mixed.choose(lanes, 12, false).rows == 12, "a mixed cycle exceeded its workspace");
}

void residentPredictorDepths() {
  // With a weak second prediction the generic row slope favors one pass,
  // but the measured single-lane costs make three passes the best rate.
  RowCosts resident(1);
  std::array<RowCosts::Options, 1> lane{};
  for (double p : {0.75, 0.18, 0.80}) lane[0].draft.append(p);
  auto copy = lane;
  for (uint32_t j = 0; j < 7; ++j) copy[0].lookup.append(0.99);
  require(resident.choose(copy, 8, false).picks[0].lookup, "a depth probe displaced a cold copy chain");
  require(resident.choose(lane, 8, false, 21.0).rows == 1, "a cold depth probe delayed a waiting prompt");
  constexpr std::array<double, 4> ms{0.0, 18.5, 19.3, 20.2};
  std::array<bool, 4> measured{};
  for (uint32_t i = 0; i < 3; ++i) {
    const auto probe = resident.choose(lane, 8, false);
    const auto k = probe.picks[0].depth;
    require(k && k == probe.maxDepth && probe.rows == k + 1 && !measured[k],
            "single-lane MTP repeated a depth before pricing every prefix");
    measured[k] = true;
    resident.observe(1, false, probe, 2, ms[k]);
  }
  require(resident.choose(lane, 8, false).maxDepth == 3, "a seeded slope displaced the fastest measured draft");
  require(resident.choose(lane, 3, false).maxDepth == 2, "a single-lane draft ignored the available rows");

  // A short draft cannot update the acceptance of its untested suffix.
  // Give it a chance to recover even if the anchors have fewer samples.
  lane = {};
  for (double p : {0.7, 0.05, 0.5}) lane[0].draft.append(p);
  bool retried = false;
  for (uint32_t i = 0; i < RowCosts::kExploreCycles; ++i) {
    const auto pick = resident.choose(lane, 8, false);
    retried |= pick.maxDepth == 3;
    resident.observe(1, false, pick, 1, pick.maxDepth ? ms[pick.maxDepth] : 17.0);
  }
  require(retried, "a stale rejection kept deeper single-lane drafts out of exploration");

  // Three extra rows can take one pass (1+1+1), two (2+1) or three (3).
  // The most tokens always come from the deepest, but not the best rate.
  std::array<RowCosts::Options, 3> lanes{};
  for (uint32_t j = 0; j < 3; ++j) lanes[0].draft.append(1.0);
  lanes[1].draft.append(0.8);
  lanes[2].draft.append(0.7);
  for (uint32_t cheap = 1; cheap <= 3; ++cheap) {
    RowCosts costs(3);
    costs.observe(3, false, {.rows = 3}, 3, 20.0);
    for (uint32_t depth = 1; depth <= 3; ++depth)
      costs.observe(3, false, {.rows = 6, .maxDepth = depth}, 3, depth == cheap ? 20.0 : 40.0);
    const auto choice = costs.choose(lanes, 6, false);
    require(choice.rows == 6 && choice.maxDepth == cheap && choice.milliseconds == 20.0 &&
                choice.picks[0].depth == cheap && choice.picks[1].depth == (cheap < 3) &&
                choice.picks[2].depth == (cheap == 1),
            "equal-row plans with different predictor passes did not keep separate prices and prefixes");
    const auto fewer = costs.choose(lanes, 5, false, 20.0);
    require(fewer.rows == (cheap == 3 ? 3u : 5u) && fewer.maxDepth == (cheap == 3 ? 0u : cheap),
            "an unmeasured row count borrowed a different predictor depth's fit");
  }

  RowCosts external(1, true);
  std::array<RowCosts::Options, 1> single{};
  for (uint32_t j = 0; j < 7; ++j) single[0].draft.append(1.0);
  external.observe(1, false, {.rows = 1}, 1, 20.0);
  const auto full = external.choose(single, 8, false);
  require(full.maxDepth == 1 && full.picks[0].depth == 7, "a parallel external draft paid for sequential passes");
}

void residentRowCostsBoundsAndWideLanes() {
  // Invalid observations must be ignored without throwing or recording samples.
  RowCosts guard(2);
  guard.observe(0, false, {.rows = 0}, 0, 10.0);
  guard.observe(3, false, {.rows = 3}, 3, 10.0);
  guard.observe(1, false, {.rows = 2, .maxDepth = RowCosts::kDepths}, 1, 10.0);
  guard.observe(2, false, {.rows = 1}, 2, 10.0);
  guard.observe(1, false, {.rows = RowCosts::kBlockRows + 1}, 1, 10.0);
  guard.observe(2, false, {.rows = 4}, 1, 10.0);
  guard.observe(2, false, {.rows = 4}, 5, 10.0);
  for (const double ms : {0.0, -1.0, double(NAN), double(INFINITY)})
    guard.observe(1, false, {.rows = 2, .maxDepth = 1}, 1, ms);
  require(guard.samples() == 0, "an impossible resident cycle was recorded as a sample");

  // Choosing with more lanes than configured or capacity below lane count stays safe.
  std::array<RowCosts::Options, 3> three{};
  for (auto &lane : three) lane.draft.append(0.9);
  const auto overLanes = guard.choose(three, 24, false);
  require(overLanes.rows == 3 && overLanes.maxDepth == 0 && overLanes.picks.size() == 3,
          "more lanes than configured did not fall back to anchors");
  const auto tightCap = guard.choose(std::span(three).first(2), 1, false);
  require(tightCap.rows == 2 && tightCap.maxDepth == 0, "capacity below lane count did not keep anchors");
  guard.observe(2, false, {.rows = 2 * RowCosts::kBlockRows}, 2, 15.0);
  require(guard.samples() == 1, "a valid full-block resident cycle was ignored");

  // Wide 64-lane batch mixing lookup copies and MTP drafts under unbounded and bounded plans.
  constexpr uint32_t kWide = ExecutionLimits::maximumBatchWidth;
  RowCosts wide(kWide);
  std::vector<RowCosts::Options> lanes(kWide);
  for (uint32_t i = 0; i < kWide; ++i) {
    if (i % 4 == 0) {
      for (uint32_t j = 0; j < 7; ++j) lanes[i].lookup.append(0.95);
      lanes[i].draft.append(0.5);
    } else {
      lanes[i].draft.append(0.90);
      lanes[i].draft.append(0.80);
      lanes[i].draft.append(0.10);
    }
  }
  const auto coldWide = wide.choose(lanes, kWide * RowCosts::kBlockRows, false);
  require(coldWide.picks.size() == kWide && coldWide.rows > kWide && coldWide.rows <= kWide * RowCosts::kBlockRows,
          "64-lane mixed plan produced an invalid row count");
  wide.observe(kWide, false, {.rows = kWide}, kWide, 40.0);
  // Price copy-only (176 rows) at 45 ms and depth-2 mixed (272 rows) at 60 ms.
  wide.observe(kWide, false, {.rows = 176, .maxDepth = 0}, 150, 45.0);
  wide.observe(kWide, false, {.rows = 272, .maxDepth = 2}, 220, 60.0);
  const auto unbounded = wide.choose(lanes, kWide * RowCosts::kBlockRows, false);
  require(unbounded.rows == 272 && unbounded.maxDepth == 2,
          "64-lane unbounded plan did not select the highest measured token rate");
  for (uint32_t i = 0; i < kWide; ++i) {
    if (i % 4 == 0)
      require(unbounded.picks[i].lookup && unbounded.picks[i].depth == 7, "64-lane copy lane lost its lookup chain");
    else
      require(!unbounded.picks[i].lookup && unbounded.picks[i].depth == 2, "64-lane draft lane picked wrong depth");
  }
  const auto bounded = wide.choose(lanes, kWide * RowCosts::kBlockRows, false, 50.0);
  require(bounded.rows == 176 && bounded.maxDepth == 0 && bounded.milliseconds == 45.0,
          "64-lane bounded plan did not stay within the cycle bound");
  const auto anchorsOnly = wide.choose(lanes, kWide * RowCosts::kBlockRows, false, 30.0);
  require(anchorsOnly.rows == kWide && anchorsOnly.maxDepth == 0,
          "64-lane tightly bounded plan did not keep anchors only");
}

void proxyRings() {
  using splash::model::NemoProxyRing;
  constexpr uint32_t base = TEXT_PROXY_BASE_ROWS, slots = TEXT_PROXY_CTX_ROWS;
  NemoProxyRing first, last;
  std::array<uint32_t, 2 * slots> pairs{};
  first.append(std::array{1u, base, base, base + 1u});
  last.append(std::array{base + 3u, base});
  require(last.pack(7, pairs.data()) == 2 && pairs[0] == base + 7 * slots && pairs[1] == base + 3u &&
              pairs[2] == base + 7 * slots + 1 && pairs[3] == base,
          "a reordered lane packed the wrong physical context");
  require(first.pack(0, pairs.data()) == 2 && pairs[0] == base && pairs[1] == base &&
              first.pack(0, pairs.data()) == 0,
          "a shared, duplicate or already packed token entered the ring");
  for (uint32_t i = 2; i < slots + 5; ++i) first.append(std::array{base + i});
  require(first.size() == slots && first.pack(0, pairs.data()) == slots, "a wrapped ring packed a slot twice");
  for (uint32_t i = 0; i < slots; ++i)
    require(pairs[2 * i] == base + (i + 5) % slots && pairs[2 * i + 1] == base + i + 5,
            "a wrapped ring packed a stale token");
  first.append(std::array{base});
  require(first.pack(0, pairs.data()) == 1 && pairs[0] == base + 5, "an evicted token could not return");
  last.append(std::array{base + 4u});
  last = {};
  last.append(std::array{base});
  require(last.size() == 1 && last.pack(7, pairs.data()) == 1 && pairs[0] == base + 7 * slots && pairs[1] == base,
          "lane reuse kept a previous request's context");

  // Restoring a cached prompt in one span must fill the same ring as
  // prefill in chunks. Common tokens take no space in the context ring.
  std::vector<uint32_t> prompt(slots + 1, 1);
  prompt.front() = base;
  prompt.back() = base + 1;
  NemoProxyRing restored;
  restored.append(prompt);
  require(restored.pack(0, pairs.data()) == 2 && pairs[1] == base && pairs[3] == base + 1,
          "a cached prefix lost a rare token behind a run of shared tokens");
}

} // namespace

int main() {
  try {
    startsAtThePrior();
    treeLabelsOfAWalk();
    policiesFitApart();
    fitsTheLabels();
    invalidInputs();
    replaysMedian();
    risingPoints();
  betweenPoints();
    choiceOverTheTable();
    unmeasuredAndBounds();
    laneChancesBound();
    recallsTheTable();
    contextPerPass();
    cycleWithinItsTime();
    costLineFitsTheSamples();
    costLineChoosesItsSteps();
    stepsOfNoCost();
    invalidSteps();
    measuredWidths();
    pricesBetweenMeasuredWidths();
    stepResiduals();
    costLinePastEightLanes();
    residentRows();
    residentPredictorDepths();
    residentRowCostsBoundsAndWideLanes();
    proxyRings();
  } catch (const std::exception &error) {
    std::cerr << "verify_budget_test: FAIL: " << error.what() << '\n';
    return 1;
  }
  std::cout << "verify_budget_test: PASS\n";
  return 0;
}
