#include "model/StepCosts.hpp"

#include "model/Model.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <iomanip>
#include <iterator>
#include <optional>
#include <sstream>
#include <stdexcept>

namespace splash::model {
namespace {

// By a step's rows T, at index T - lanes: the expected accepted tokens of the anchors and the T - lanes largest
// chances, and the most rows a lane of it holds.
struct Pool final {
  std::vector<double> expected;
  std::vector<uint32_t> widest;
  // The sum over lanes of the history, in thousands of tokens, times the passes a lane's rows take.
  std::vector<double> passes;
};

// A pass over the history covers the narrow cap's rows.
uint32_t passesOf(uint32_t rows) { return (rows + StepCosts::kNarrowCap - 1) / StepCosts::kNarrowCap; }

Pool poolOf(std::span<const std::vector<float>> chances, uint32_t cap, std::span<const uint64_t> contexts = {}) {
  const auto history = [&](size_t lane) { return lane < contexts.size() ? double(contexts[lane]) / 1000.0 : 0.0; };
  double anchors = 0.0;
  for (size_t lane = 0; lane < chances.size(); ++lane)
    anchors += history(lane);
  Pool pool{{double(chances.size())}, {1}, {anchors}};
  std::vector<uint32_t> held(chances.size(), 1);
  const auto next = [&](size_t lane) { return chances[lane][held[lane] - 1]; };
  for (;;) {
    std::optional<size_t> taker;
    for (size_t lane = 0; lane < chances.size(); ++lane)
      if (held[lane] < std::min<size_t>(chances[lane].size() + 1, cap) &&
          (!taker || next(lane) > next(*taker) || (next(lane) == next(*taker) && held[lane] < held[*taker])))
        taker = lane;
    if (!taker)
      return pool;
    pool.expected.push_back(pool.expected.back() + std::clamp(double(next(*taker)), 0.0, 1.0));
    ++held[*taker];
    pool.widest.push_back(std::max(pool.widest.back(), held[*taker]));
    pool.passes.push_back(pool.passes.back() +
                          (passesOf(held[*taker]) - passesOf(held[*taker] - 1)) * history(*taker));
  }
}

void requireClasses(uint32_t lanes, std::span<const uint32_t> classes) {
  if (!lanes || classes.empty() || classes.front() != 1 || !std::ranges::is_sorted(classes))
    throw std::invalid_argument("invalid step classes");
}

} // namespace

StepCosts::StepCosts(uint32_t runtimeLanes, std::span<const uint32_t> classes, uint32_t mostRows, bool rising,
                     std::span<const uint32_t> between)
    : mostRows_(mostRows), classes_(classes.begin(), classes.end()), rising_(rising), rows_(runtimeLanes) {
  requireClasses(runtimeLanes, classes);
  for (Rows &each : rows_)
    each.steps.resize((mostRows + kNarrowCap - 1) / kNarrowCap);
  if (!mostRows || !std::ranges::is_sorted(between))
    throw std::invalid_argument("invalid step classes");
  for (const uint32_t lanes : ExecutionLimits::measuredLanes(runtimeLanes)) {
    std::vector<Point> &points = tables_.emplace_back(Table{.lanes = lanes}).points;
    const uint32_t most = stepRows(lanes), narrow = std::min(lanes * kNarrowCap, most);
    if (most <= lanes)
      throw std::invalid_argument("a step's most rows hold nothing past its lanes' anchors");
    // A class starts where the kernels change and where the cap does.
    std::vector<uint32_t> starts(classes.begin(), classes.end());
    starts.push_back(narrow + 1);
    std::ranges::sort(starts);
    const auto [end, last] = std::ranges::unique(starts);
    starts.erase(end, last);
    for (size_t i = 0; i < starts.size(); ++i) {
      const uint32_t first = std::max(starts[i], lanes);
      const uint32_t lastRow = std::min(i + 1 < starts.size() ? starts[i + 1] - 1 : most, most);
      if (first > lastRow || lastRow == lanes)
        continue;
      const uint32_t cap = lastRow <= narrow ? kNarrowCap : kWideCap;
      if (rising && first < lastRow) {
        points.push_back({.first = first, .last = first, .cap = cap, .opens = true});
        points.push_back({.first = first + 1, .last = lastRow, .cap = cap, .rises = true});
      } else {
        points.push_back({.first = first, .last = lastRow, .cap = cap});
      }
    }
    // What the wide cap adds at the narrow cap's last step; one lane's narrow steps never take it.
    const auto atNarrow = std::ranges::find(points, narrow, &Point::last);
    if (lanes > 1 && atNarrow != points.end())
      points.insert(atNarrow + 1, {.first = narrow, .last = narrow, .cap = kWideCap});
    for (auto point = points.begin(); point != points.end(); ++point) {
      const auto alike = [&](const Point &other) { return point->alike(other); };
      point->derived = std::ranges::binary_search(between, *std::prev(std::ranges::upper_bound(classes, point->last))) &&
                       std::any_of(points.begin(), point, alike) && std::any_of(point + 1, points.end(), alike);
    }
  }
}

const StepCosts::Table &StepCosts::table(uint32_t lanes) const {
  const auto found = std::ranges::find(tables_, lanes, &Table::lanes);
  if (found == tables_.end())
    throw std::invalid_argument("invalid step lane count");
  return *found;
}

std::span<const StepCosts::Point> StepCosts::points(uint32_t lanes) const { return table(lanes).points; }

std::vector<ops::StepRows> StepCosts::steps(uint32_t lanes) const {
  std::vector<ops::StepRows> steps;
  for (const Point &point : table(lanes).points)
    if (!point.derived)
      steps.push_back({lanes, point.last, point.cap});
  return steps;
}

std::vector<ops::StepRows> StepCosts::levelSteps(uint32_t lanes) const {
  return std::vector(kReplays, steps(lanes).back());
}

uint32_t StepCosts::laneBlocks(std::span<const ops::StepRows> steps) {
  uint32_t rows = 1 + kWideCap;
  for (const ops::StepRows &step : steps) rows += step.laneCap;
  return (rows + SPLASH_TARGET_KV_BLOCK_TOKENS - 1) / SPLASH_TARGET_KV_BLOCK_TOKENS;
}

void StepCosts::requireRunway(uint32_t firstBlock, uint32_t runwayBlocks) const {
  for (const Table &each : tables_) {
    const uint32_t blocks = std::max(laneBlocks(steps(each.lanes)), laneBlocks(levelSteps(each.lanes)));
    if (firstBlock + each.lanes * blocks > runwayBlocks)
      throw std::logic_error("a lane count's step costs take more blocks than the startup runway");
  }
}

namespace {

double median(std::vector<double> times) {
  std::ranges::sort(times);
  const size_t half = times.size() / 2;
  return times.size() % 2 ? times[half] : 0.5 * (times[half - 1] + times[half]);
}

bool timed(double ms) { return std::isfinite(ms) && ms > 0.0; }

} // namespace

void StepCosts::measure(uint32_t lanes, std::span<const std::vector<double>> replays) {
  std::vector<Point> &points = table(lanes).points;
  const auto steps = static_cast<size_t>(std::ranges::count(points, false, &Point::derived));
  if (replays.empty() || std::ranges::any_of(replays, [&](const std::vector<double> &replay) {
        return replay.size() != steps || !std::ranges::all_of(replay, timed);
      }))
    throw std::invalid_argument("invalid step replays");
  size_t step = 0;
  for (Point &point : points) {
    if (point.derived)
      continue;
    std::vector<double> times;
    for (const std::vector<double> &replay : replays)
      times.push_back(replay[step]);
    point.milliseconds = median(std::move(times));
    ++step;
  }
  for (auto point = points.begin(); point != points.end(); ++point) {
    if (!point->derived)
      continue;
    const auto measured = [&](const Point &other) { return !other.derived && point->alike(other); };
    const Point &before = *std::find_if(std::make_reverse_iterator(point), points.rend(), measured),
                &after = *std::find_if(point + 1, points.end(), measured);
    point->milliseconds = before.milliseconds + (after.milliseconds - before.milliseconds) *
                                                    (double(point->last) - before.last) / (after.last - before.last);
  }
}

double StepCosts::level(uint32_t lanes, std::span<const double> replays) const {
  if (!measured(lanes) || replays.empty() || !std::ranges::all_of(replays, timed))
    throw std::invalid_argument("invalid level check");
  return table(lanes).points.back().milliseconds / median({replays.begin(), replays.end()});
}

void StepCosts::forget() {
  for (Table &each : tables_)
    for (Point &point : each.points) point.milliseconds = 0.0;
}

std::string StepCosts::text(uint32_t lanes) const {
  if (!measured(lanes))
    throw std::logic_error("an unmeasured lane count has no costs to keep");
  std::ostringstream line;
  line << std::setprecision(9);
  const char *separator = "";
  for (const Point &point : table(lanes).points) {
    line << separator << point.last << ':' << point.cap << ':' << point.milliseconds;
    separator = " ";
  }
  return line.str();
}

std::string StepCosts::text() const {
  std::string line;
  for (const Table &each : tables_)
    if (measured(each))
      line += (line.empty() ? "" : ", ") + std::to_string(each.lanes) + '=' + text(each.lanes);
  return line;
}

void StepCosts::recall(std::string_view line) {
  std::istringstream tables{std::string(line)};
  for (std::string part; std::getline(tables, part, ',');) {
    std::istringstream text(part);
    uint32_t lanes = 0;
    char equals = 0;
    text >> lanes >> equals;
    const auto found = std::ranges::find(tables_, lanes, &Table::lanes);
    if (found == tables_.end() || equals != '=')
      continue;
    std::vector<Point> points = found->points;
    const bool taken = std::ranges::all_of(points, [&](Point &point) {
      uint32_t last = 0, cap = 0;
      char colon = 0, second = 0;
      text >> last >> colon >> cap >> second >> point.milliseconds;
      return text && colon == ':' && second == ':' && last == point.last && cap == point.cap &&
             timed(point.milliseconds);
    });
    if (taken && (text >> std::ws).eof())
      found->points = std::move(points);
  }
}

ops::StepRows StepCosts::block(std::span<const uint32_t> holds, uint32_t cap) {
  ops::StepRows step{.lanes = uint32_t(holds.size()), .rows = 0, .laneCap = cap};
  for (const uint32_t held : holds)
    step.rows += std::min(held, cap);
  ops::requireStepRows(step);
  return step;
}

ops::StepRows StepCosts::forced(uint32_t lanes, uint32_t rows, std::optional<uint32_t> laneCap) {
  const uint32_t clamped = std::clamp(rows, lanes, lanes * laneCap.value_or(kWideCap));
  return {lanes, clamped, laneCap.value_or(ops::verifyLaneCap(clamped, lanes))};
}

bool StepCosts::measured(uint32_t lanes) const { return measured(table(lanes)); }

bool StepCosts::measured(const Table &table) {
  return !table.points.empty() &&
         std::ranges::all_of(table.points, [](const Point &point) { return point.milliseconds > 0.0; });
}

namespace {

// The rows of the narrow cap's last step.
uint32_t narrowRows(uint32_t lanes, std::span<const StepCosts::Point> points) {
  return std::min(lanes * StepCosts::kNarrowCap, points.back().last);
}

} // namespace

std::optional<StepCosts::Basis> StepCosts::priced(uint32_t lanes) const {
  if (!lanes || lanes > tables_.back().lanes)
    throw std::invalid_argument("invalid step lane count");
  const Table *below = nullptr, *before = nullptr, *above = nullptr;
  for (const Table &each : tables_) {
    if (!measured(each))
      continue;
    if (each.lanes <= lanes)
      before = std::exchange(below, &each);
    else if (!above)
      above = &each;
  }
  if (below && below->lanes == lanes)
    return Basis{.lanes = lanes, .below = below, .above = below};
  // The upper table's last rows bound the steps, so they must exceed the anchors.
  const Table *lower = above ? below : before, *upper = above ? above : below;
  if (!lower || lanes >= upper->points.back().last)
    return std::nullopt;
  // At the smaller width's narrow cap's last step; noise can take the slope below zero.
  const uint32_t block = narrowRows(lower->lanes, lower->points);
  return Basis{.lanes = lanes,
               .below = below,
               .above = upper,
               .perLane = std::max((price(*upper, block, kNarrowCap) - price(*lower, block, kNarrowCap)) /
                                       double(upper->lanes - lower->lanes),
                                   0.0)};
}

double StepCosts::price(const Table &table, uint32_t rows, uint32_t cap) {
  const std::vector<Point> &points = table.points;
  const uint32_t lanes = table.lanes, narrow = narrowRows(lanes, points);
  // What the wide cap adds, no less than zero: it runs the narrow cap's kernels over more rows a lane.
  const auto atNarrow = [&](uint32_t c) {
    return std::ranges::find_if(points, [&](const Point &p) { return p.last == narrow && p.cap == c; });
  };
  const double wider = atNarrow(kWideCap) == points.end()
                           ? 0.0
                           : std::max(atNarrow(kWideCap)->milliseconds - atNarrow(kNarrowCap)->milliseconds, 0.0);
  // No table measures the anchors alone, which cost at most the lowest point.
  if (rows <= lanes)
    return points.front().milliseconds;
  auto point = points.begin();
  while (point != points.end() && point->last < rows)
    ++point;
  if (point == points.end())
    throw std::invalid_argument("a step of more rows than its lane count's table");
  // A rising class is a line from its first rows' point.
  const double atRows = point->rises && point != points.begin()
                            ? std::prev(point)->milliseconds +
                                  (point->milliseconds - std::prev(point)->milliseconds) *
                                      (double(rows) - std::prev(point)->last) / (point->last - std::prev(point)->last)
                            : point->milliseconds;
  return atRows + (cap > point->cap ? wider : cap < point->cap ? -wider : 0.0);
}

double StepCosts::price(const Basis &basis, uint32_t rows, uint32_t cap) {
  const Table &below = *basis.below;
  const uint32_t held = cap == kNarrowCap ? narrowRows(below.lanes, below.points) : below.points.back().last;
  const Table &nearer = rows <= held ? below : *basis.above;
  return price(nearer, rows, cap) + (double(basis.lanes) - nearer.lanes) * basis.perLane;
}

void StepCosts::observeContext(const ops::StepRows &step, std::span<const uint32_t> laneRows,
                               std::span<const uint64_t> contexts, double milliseconds) {
  if (!std::isfinite(milliseconds) || milliseconds <= 0.0 || laneRows.size() != step.lanes ||
      contexts.size() != step.lanes)
    throw std::invalid_argument("invalid step sample");
  const std::optional<Basis> basis = priced(step.lanes);
  if (!basis)
    return;
  double passes = 0.0;
  for (size_t lane = 0; lane < step.lanes; ++lane)
    passes += passesOf(std::max(laneRows[lane], 1U)) * double(contexts[lane]) / 1000.0;
  // A stall is capped, not dropped: with no history cost learned yet, every cycle of a long history would read as a
  // stall and perPass_ would never learn.
  const double table = price(*basis, step.rows, step.laneCap), predicted = table + perPass_ * passes;
  const double wall = std::min(milliseconds, kMostOverPrice * predicted);
  if (const auto own = std::ranges::find(tables_, step.lanes, &Table::lanes); own != tables_.end()) {
    own->residual = kContextDecay * own->residual + (wall - predicted);
    own->cycles = kContextDecay * own->cycles + 1.0;
  }
  // perPass_ learns from measured tables alone: it would take the error of an interpolated price for history.
  if (basis->below->lanes != step.lanes)
    return;
  passesTimesExcess_ = kContextDecay * passesTimesExcess_ + passes * (wall - table);
  passesSquared_ = kContextDecay * passesSquared_ + passes * passes;
  perPass_ = passesSquared_ > 0.0 ? std::max(passesTimesExcess_ / passesSquared_, 0.0) : 0.0;
}

std::optional<double> StepCosts::residual(uint32_t lanes) const noexcept {
  const auto own = std::ranges::find(tables_, lanes, &Table::lanes);
  if (own == tables_.end() || !(own->cycles > 0.0))
    return std::nullopt;
  return own->residual / own->cycles;
}

StepCosts::Choice StepCosts::choose(std::span<const std::vector<float>> chances,
                                    std::span<const uint64_t> contexts, double cycleBoundMilliseconds) const {
  const auto lanes = static_cast<uint32_t>(chances.size());
  const std::optional<Basis> basis = priced(lanes);
  if (!basis) {
    const Pool block = poolOf(chances, kNarrowCap);
    const uint32_t rows = std::min(lanes - 1 + uint32_t(block.expected.size()), stepRows(lanes));
    return {.step = {lanes, rows, kNarrowCap}, .expected = block.expected[rows - lanes]};
  }
  const Pool pool = poolOf(chances, kWideCap, contexts);
  const auto bound = std::min({static_cast<uint32_t>(lanes - 1 + pool.expected.size()), stepRows(lanes),
                               basis->above->points.back().last});
  const auto capOf = [&](uint32_t rows) { return pool.widest[rows - lanes] > kNarrowCap ? kWideCap : kNarrowCap; };
  Choice best{.step = {lanes, lanes, kNarrowCap},
              .expected = double(lanes),
              .milliseconds = price(*basis, lanes, kNarrowCap) + perPass_ * pool.passes[0]};
  for (uint32_t rows = lanes + 1; rows <= bound; ++rows) {
    const uint32_t cap = capOf(rows);
    const double milliseconds = price(*basis, rows, cap) + perPass_ * pool.passes[rows - lanes];
    if (milliseconds <= cycleBoundMilliseconds &&
        pool.expected[rows - lanes] / milliseconds > best.expected / best.milliseconds)
      best = {.step = {lanes, rows, cap}, .expected = pool.expected[rows - lanes], .milliseconds = milliseconds};
  }
  return best;
}

double StepCosts::rowCost(const DecayedSums<5> &cycles, double table) {
  const auto &[weight, rows, rowsSquared, time, rowsTime] = cycles.sums();
  if (weight <= 0.0)
    return table;
  constexpr double kPrior = DecayedSums<5>::kPriorSamples;
  const double spread = std::max(rowsSquared - rows * rows / weight, 0.0);
  const double slope = (rowsTime - rows * time / weight + kPrior * table) / (spread + kPrior);
  // A cycle of no rows costs no less than nothing (CostLine::floor).
  return std::clamp(slope, 0.0, time / rows);
}

StepCosts::Choice StepCosts::floored(std::span<const std::vector<float>> chances, std::span<const uint32_t> holds,
                                     std::span<const uint64_t> contexts, double cycleBoundMilliseconds) const {
  Choice choice = choose(chances, contexts, cycleBoundMilliseconds);
  if (holds.size() != chances.size())
    throw std::invalid_argument("a step's lanes hold no rows of their own");
  const std::optional<Basis> basis = priced(choice.step.lanes);
  if (!rising_ || !basis)
    return choice;
  const auto next = std::ranges::upper_bound(classes_, std::max(choice.step.rows, kNarrowCap));
  uint32_t held = 0;
  for (const uint32_t rows : holds)
    held += std::min(rows, choice.step.laneCap);
  const uint32_t filled = std::min({next == classes_.end() ? mostRows_ : *next - 1, held,
                                    stepRows(choice.step.lanes), basis->above->points.back().last});
  const uint32_t first = std::max(*std::prev(std::ranges::upper_bound(classes_, filled)), choice.step.lanes);
  if (filled < choice.step.rows || filled <= first)
    return choice;
  const double before = price(*basis, choice.step.rows, choice.step.laneCap);
  const double after = price(*basis, filled, choice.step.laneCap);
  if (choice.milliseconds + after - before > cycleBoundMilliseconds)
    return choice;
  const Rows &latest = rows_[choice.step.lanes - 1];
  const auto &[tokens, time] = latest.rate.sums();
  const double rate = time > 0.0 ? tokens / time : choice.expected / choice.milliseconds;
  const double table = std::max((after - price(*basis, first, choice.step.laneCap)) / (filled - first), 0.0);
  choice.step.rows = filled;
  choice.milliseconds += after - before;
  if (latest.cycles % CostLine::kExploreCycles != CostLine::kExploreCycles - 1)
    choice.floor = static_cast<float>(rowCost(latest.steps[(filled - 1) / kNarrowCap], table) * rate);
  return choice;
}

void StepCosts::observeRows(const ops::StepRows &step, uint32_t rows, uint32_t tokens, double milliseconds) {
  if (!step.lanes || step.lanes > rows_.size() || rows < step.lanes || rows > step.rows || step.rows > mostRows_ ||
      tokens < step.lanes || tokens > rows || !std::isfinite(milliseconds) || milliseconds <= 0.0)
    throw std::invalid_argument("invalid step rows sample");
  Rows &latest = rows_[step.lanes - 1];
  DecayedSums<5> &cycles = latest.steps[(step.rows - 1) / kNarrowCap];
  // A stall counts at most kMostOverPrice times its block's mean.
  const auto &[weight, rowSum, rowsSquared, time, rowsTime] = cycles.sums();
  const double wall = weight > 0.0 ? std::min(milliseconds, kMostOverPrice * time / weight) : milliseconds;
  const double r = rows;
  cycles.add({1.0, r, r * r, wall, r * wall});
  latest.rate.add({double(tokens), wall});
  ++latest.cycles;
}

namespace {

// A cycle's relative cost at 1, 2, 4 and 8 rows a lane, for one to four lanes; more lanes take the shape of four.
constexpr std::array<std::array<double, 4>, 4> kSeed{{
    {0.60, 0.69, 0.85, 1.0},
    {0.50, 0.58, 0.74, 1.0},
    {0.45, 0.52, 0.70, 1.0},
    {0.40, 0.47, 0.67, 1.0},
}};

} // namespace

CostLine::CostLine(uint32_t lanes, std::span<const uint32_t> classes)
    : classes_(classes.begin(), classes.end()), tables_{std::vector<Cost>(lanes), std::vector<Cost>(lanes)},
      cycles_{std::vector<uint64_t>(lanes), std::vector<uint64_t>(lanes)} {
  requireClasses(lanes, classes);
}

double CostLine::seed(uint32_t lanes, uint32_t rows) {
  if (!lanes || rows < lanes || rows > lanes * StepCosts::kWideCap)
    throw std::invalid_argument("invalid cost line rows");
  const double perLane = double(rows) / lanes;
  const std::array<double, 4> knots{1.0, 2.0, 4.0, 8.0};
  const std::array<double, 4> &shape = kSeed[std::min<size_t>(lanes, kSeed.size()) - 1];
  uint32_t upper = 1;
  while (upper < 3 && perLane > knots[upper])
    ++upper;
  const double t = (perLane - knots[upper - 1]) / (knots[upper] - knots[upper - 1]);
  return shape[upper - 1] + t * (shape[upper] - shape[upper - 1]);
}

double CostLine::seedSlope(uint32_t lanes) {
  const uint32_t first = lanes, last = lanes * StepCosts::kNarrowCap;
  return (seed(lanes, last) - seed(lanes, first)) / double(last - first);
}

const CostLine::Cost &CostLine::table(uint32_t lanes, bool constrained) const {
  if (!lanes || lanes > tables_[0].size())
    throw std::invalid_argument("invalid cost line lane count");
  return tables_[constrained ? 1 : 0][lanes - 1];
}

std::optional<std::pair<double, double>> CostLine::line(uint32_t lanes, bool constrained) const {
  const auto &[weight, rows, rowsSquared, time, rowsTime, tokens] = table(lanes, constrained).sums();
  if (weight <= 0.0)
    return std::nullopt;
  const double meanRows = rows / weight, meanTime = time / weight;
  const double spread = std::max(rowsSquared / weight - meanRows * meanRows, 0.0);
  const double covariance = rowsTime / weight - meanRows * meanTime;
  // The seed's slope at the cycles' level, worth kPriorSamples cycles whose rows spread by a row a lane.
  const double priorSlope =
      seedSlope(lanes) * meanTime / seed(lanes, static_cast<uint32_t>(std::lround(meanRows)));
  const double priorSpread = double(lanes) * lanes;
  const double slope = std::max(
      (weight * covariance + Cost::kPriorSamples * priorSpread * priorSlope) /
          (weight * spread + Cost::kPriorSamples * priorSpread),
      0.0);
  return std::pair{meanTime - slope * meanRows, slope};
}

double CostLine::floor(uint32_t lanes, bool constrained) const {
  const auto &[weight, rows, rowsSquared, time, rowsTime, tokens] = table(lanes, constrained).sums();
  if (cycles_[constrained ? 1 : 0][lanes - 1] % kExploreCycles == kExploreCycles - 1)
    return 0.0;
  // Before a sample, the seed's slope at the rate of a cycle of the anchors alone.
  const auto fit = line(lanes, constrained);
  if (!fit)
    return seedSlope(lanes) * lanes / seed(lanes, lanes);
  // A row costs at most the cycles' time a row: a steeper slope, as after a stall, could put the floor over 1 and
  // leave out a forced chain's certain rows.
  return std::min(fit->second, time / rows) * tokens / time;
}

StepCosts::Choice CostLine::choose(std::span<const std::vector<float>> chances, std::span<const uint32_t> holds,
                                   bool constrained) const {
  const auto lanes = static_cast<uint32_t>(chances.size());
  const auto floor = static_cast<float>(this->floor(lanes, constrained));
  if (holds.size() != chances.size())
    throw std::invalid_argument("a step's lanes hold no rows of their own");
  if (!(floor > 0.0F))
    return {.step = StepCosts::block(holds), .floor = floor};
  // The anchors and the chances the floor passes, at least the narrow cap's rows in all, up to their class's last rows.
  uint32_t passed = 0, widest = 0;
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    const auto above = std::ranges::count_if(chances[lane], [&](float chance) { return chance >= floor; });
    const uint32_t rows = std::min(1 + static_cast<uint32_t>(above), holds[lane]);
    passed += rows;
    widest = std::max(widest, rows);
  }
  StepCosts::Choice choice{.step = StepCosts::block(holds, ops::verifyLaneCap(widest, 1)), .floor = floor};
  const auto next = std::ranges::upper_bound(classes_, std::max(passed, StepCosts::kNarrowCap));
  if (next != classes_.end())
    choice.step.rows = std::min(choice.step.rows, *next - 1);
  return choice;
}

void CostLine::observe(uint32_t lanes, bool constrained, uint32_t rows, uint32_t tokens, double milliseconds) {
  static_cast<void>(table(lanes, constrained));
  if (rows < lanes || rows > lanes * StepCosts::kWideCap || tokens < lanes || tokens > rows ||
      !std::isfinite(milliseconds) || milliseconds <= 0.0)
    throw std::invalid_argument("invalid cost line cycle");
  const size_t policy = constrained ? 1 : 0;
  ++cycles_[policy][lanes - 1];
  Cost &cost = tables_[policy][lanes - 1];
  double counted = milliseconds;
  if (const auto fit = line(lanes, constrained)) {
    const auto &[weight, rowSum, rowsSquared, time, rowsTime, tokenSum] = cost.sums();
    counted = Cost::counted(counted, fit->first + fit->second * rows, time / weight);
  }
  const double r = rows;
  cost.add({1.0, r, r * r, counted, r * counted, double(tokens)});
}

} // namespace splash::model
