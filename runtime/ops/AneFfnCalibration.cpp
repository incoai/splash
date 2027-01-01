#include "ops/AneFfnCalibration.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace splash::ops::ane_ffn {
namespace {

// The predicted gain below which the GPU runs the FFN alone.
constexpr double kMinimumGain = 0.05;
// How much longer than the GPU's alone a chunk's split layer may take: about the spread of its timings.
constexpr double kChunkNoise = 0.02;
// Renumbered when a Calibration's fields change.
constexpr std::string_view kCalibrationTag = "ane-ffn-calibration-6";

// Infinite where no function holds `rows` rows.
double functionLayer(const ChunkTimings &timings, uint32_t rows) {
  const auto function = std::ranges::find_if(timings.functions, [&](const ChunkTimings::Function &timed) {
    return timed.least <= rows && rows <= timed.rows;
  });
  return function == timings.functions.end() ? std::numeric_limits<double>::infinity() : function->split;
}

constexpr std::array<double, 2> kTimedShares{0.4, 0.8};

// The high share's program also holds a function of half the rows.
Timing share(uint32_t aneUnits, uint32_t units, uint32_t rows, bool half, const Readers &read) {
  read.load(aneUnits, half);
  const double gpu = read.gpuPart(), alone = read.alone(rows);
  return {static_cast<double>(aneUnits) / units, gpu, read.split(rows, alone), alone};
}

} // namespace

// The units nearest the timed shares, the low at most half the high one's.
Timings time(uint32_t units, uint32_t rows, const Readers &read, uint32_t limited) {
  const uint32_t high = std::min(nearestUnits(kTimedShares[1], units), limited);
  Timings timings;
  timings.low = share(std::min(nearestUnits(kTimedShares[0], units), (high + 1) / 2), units, rows, false, read);
  timings.high = share(high, units, rows, true, read);
  timings.gpuAlone = timings.high.alone;
  timings.highHalf = read.evaluation(rows / 2);
  return timings;
}

Timing time(uint32_t aneUnits, uint32_t units, uint32_t rows, const Readers &read) {
  return share(aneUnits, units, rows, false, read);
}

double usable(double milliseconds) {
  if (!(milliseconds > 0.0 && std::isfinite(milliseconds)))
    throw std::runtime_error("calibration timings are not usable");
  return milliseconds;
}

uint32_t nearestUnits(double share, uint32_t units) {
  if (!(share > 0.0 && share < 1.0) || units < 2)
    throw std::invalid_argument("ANE FFN share must lie in (0, 1) of two units or more");
  return static_cast<uint32_t>(std::clamp<long>(std::lround(share * units), 1, units - 1));
}

// Not a number where either part is not. Two steps follow the halves' line, whatever the mixer.
double Model::operator()(double share) const noexcept {
  const double a = halves.slope ? halves(share) : ane(share), g = mixer + gpu(share) + u * a;
  return a > g ? a : g;
}

// G from the GPU's part at both shares, A from the high share's split layer, u from the low share's (refit).
Model fit(const Timing &low, const Timing &high) {
  if (!(low.share < high.share)) throw std::invalid_argument("ANE FFN calibration needs a low and a high share");
  const double slope = (high.gpu - low.gpu) / (high.share - low.share);
  return refit({{low.gpu - slope * low.share, slope}, {0.0, high.split / high.share}, {}}, low.share, low.split);
}

// The high share's evaluation of half the rows gives H: the other step's work hides the rest of a hand-off.
Model twoSteps(Model oneStep, const Timings &timings) {
  if (!(timings.mixer >= 0.0 && std::isfinite(timings.mixer)))
    throw std::invalid_argument("ANE FFN calibration's mixer is not usable");
  oneStep.halves = {0.0, 2.0 * usable(timings.highHalf) / timings.high.share};
  oneStep.mixer = timings.mixer;
  return oneStep;
}

// Where the GPU's part takes the longer, the split layer exceeds it by the bandwidth that gives u; elsewhere not.
Model refit(Model model, double share, double split) {
  const double gpu = model.gpu(share), ane = model.ane(share);
  if (gpu > ane) model.u = std::clamp((split - gpu) / ane, 0.0, 1.0);
  return model;
}

// The units whose T, or T a unit either way within `maxAneUnits`, is least at its longest, as the timings can put T's
// least a unit off; none unless T there gains kMinimumGain on the GPU alone.
std::optional<uint32_t> choose(const Model &model, double gpuAlone, uint32_t units, uint32_t maxAneUnits) {
  if (!maxAneUnits || maxAneUnits >= units) throw std::invalid_argument("ANE FFN choice of no feasible units");
  std::vector<double> at(units);
  for (uint32_t aneUnits = 1; aneUnits < units; ++aneUnits) {
    at[aneUnits] = model(static_cast<double>(aneUnits) / units);
    if (!(at[aneUnits] > 0.0 && std::isfinite(at[aneUnits]))) return std::nullopt;
  }
  const auto longest = [&](uint32_t aneUnits) {
    return std::max({at[aneUnits], at[std::max(aneUnits - 1, 1u)], at[std::min(aneUnits + 1, maxAneUnits)]});
  };
  uint32_t chosen = 1;
  for (uint32_t aneUnits = 2; aneUnits <= maxAneUnits; ++aneUnits)
    if (longest(aneUnits) < longest(chosen)) chosen = aneUnits;
  if (!(at[chosen] <= (1.0 - kMinimumGain) * gpuAlone)) return std::nullopt;
  return chosen;
}

Line gpuAlone(const std::array<ChunkTimings::Gpu, 2> &gpu) {
  const auto &[low, high] = gpu;
  const double slope = (high.milliseconds - low.milliseconds) / (high.rows - low.rows);
  return {low.milliseconds - slope * low.rows, slope};
}

// A chunk splits while its function's split layer takes at most kChunkNoise longer than the GPU's alone. Each
// function is timed, as they do not cost the ANE in proportion to their rows.
std::optional<uint32_t> minimumRows(const ChunkTimings &timings) {
  const auto &[low, high] = timings.gpu;
  const std::vector<ChunkTimings::Function> &functions = timings.functions;
  bool ordered = !functions.empty() && low.rows < high.rows;
  for (size_t index = 0; ordered && index < functions.size(); ++index)
    ordered = functions[index].least && functions[index].least <= functions[index].rows &&
              (!index || functions[index].rows + 1 == functions[index - 1].least);
  if (!ordered) throw std::invalid_argument("ANE FFN chunks are not those of its functions");
  const Line gpu = gpuAlone(timings.gpu);
  std::optional<uint32_t> minimum;
  for (const ChunkTimings::Function &function : functions)
    for (uint32_t rows = function.rows; rows >= function.least; --rows) {
      if (!(function.split <= (1.0 + kChunkNoise) * gpu(rows))) return minimum;
      minimum = rows;
    }
  return minimum;
}

// The candidate must split every chunk the incumbent does: more units can cost smaller chunks what a full one hides.
bool slowerNowhere(const ChunkTimings &candidate, const ChunkTimings &incumbent) {
  const std::optional<uint32_t> candidateLeast = minimumRows(candidate), incumbentLeast = minimumRows(incumbent);
  if (!incumbentLeast) return true;
  if (!candidateLeast || *candidateLeast > *incumbentLeast) return false;
  for (uint32_t rows = *incumbentLeast; rows <= incumbent.functions.front().rows; ++rows)
    if (!(functionLayer(candidate, rows) <= (1.0 + kChunkNoise) * functionLayer(incumbent, rows))) return false;
  return true;
}

Calibration refused(const std::optional<Calibration> &recalled, Calibration kept) {
  kept.refusals = (recalled ? recalled->refusals : 0) + 1;
  return kept.refusals < Calibration::kRefusals ? kept : Calibration{.refusals = Calibration::kRefusals};
}

std::string Calibration::nextStart(const std::optional<Calibration> &record) {
  if (record && record->aneUnits) return "the next start sets it up as calibrated";
  if (record && record->refusals == kRefusals)
    return "starts leave the GPU alone until Splash, macOS or the model changes, or until a start with splash serve "
           "--recalibrate-ane, or the app's Recalibrate Neural Engine setting, calibrates the split again";
  return "the next start calibrates again";
}

std::string Calibration::withoutSplit() const {
  return "the Neural Engine refused its split twice in a row; " + nextStart(*this);
}

std::string Calibration::text() const {
  std::ostringstream text;
  text << std::setprecision(9) << kCalibrationTag << ' ' << aneUnits << ' ' << minimumRows;
  for (const ChunkTimings::Gpu &point : gpu) text << ' ' << point.rows << ' ' << point.milliseconds;
  text << ' ' << refusals << ' ' << twoStepUnits << ' ' << mixer << ' ' << alone << ' ' << verified << ' '
       << outputRows << ' ' << share;
  return text.str();
}

// A record of units holds least rows or units of two steps and fewer than kRefusals refusals; one of none holds
// neither, and one refusal or kRefusals.
std::optional<Calibration> Calibration::parse(std::string_view text) {
  std::istringstream in{std::string(text)};
  std::string tag;
  Calibration calibration;
  in >> tag >> calibration.aneUnits >> calibration.minimumRows;
  for (ChunkTimings::Gpu &point : calibration.gpu) in >> point.rows >> point.milliseconds;
  in >> calibration.refusals >> calibration.twoStepUnits >> calibration.mixer >> calibration.alone >>
      calibration.verified >> calibration.outputRows >> calibration.share;
  std::string rest;
  if (!in || tag != kCalibrationTag || (in >> rest) || calibration.refusals > kRefusals) return std::nullopt;
  const auto &[low, high] = calibration.gpu;
  const auto usableMilliseconds = [](double value) { return value > 0.0 && std::isfinite(value); };
  if (!calibration.aneUnits)
    return calibration.minimumRows || calibration.twoStepUnits || calibration.outputRows || !calibration.refusals
               ? std::nullopt
               : std::optional(Calibration{.refusals = calibration.refusals});
  if (calibration.refusals == kRefusals || !(calibration.share > 0.0 && calibration.share <= 1.0)) return std::nullopt;
  if ((!calibration.minimumRows && !calibration.twoStepUnits) || !(low.rows < high.rows) ||
      !usableMilliseconds(low.milliseconds) || !usableMilliseconds(high.milliseconds) ||
      !usableMilliseconds(calibration.alone) || !usableMilliseconds(calibration.verified) ||
      !(calibration.mixer >= 0.0 && std::isfinite(calibration.mixer)))
    return std::nullopt;
  return calibration;
}

// Evaluations as long as the GPU alone's FFN layers (one step) or whole layers (two steps) make the split slower
// whatever the rest takes. Each counts against the GPU alone at its function's rows, which the chunk pads up to.
Breaker::Breaker(const std::array<ChunkTimings::Gpu, 2> &gpu, double mixer) {
  const auto &[low, high] = gpu;
  if (!(low.rows < high.rows)) throw std::invalid_argument("ANE FFN breaker needs the GPU alone at two row counts");
  if (!(mixer >= 0.0 && std::isfinite(mixer))) throw std::invalid_argument("ANE FFN breaker's mixer is not usable");
  static_cast<void>(usable(low.milliseconds));
  static_cast<void>(usable(high.milliseconds));
  gpu_ = gpuAlone(gpu);
  mixer_ = mixer;
  mostRows_ = high.rows;
}

std::optional<double> Breaker::alone(uint32_t rows, uint32_t layers, bool whole) const {
  if (!gpu_) return std::nullopt;
  return layers * ((*gpu_)(rows) + (whole ? mixer_ * rows / mostRows_ : 0.0));
}

std::string Breaker::judge(uint32_t rows, uint32_t layers, bool pipelined, double milliseconds) const {
  if (!gpu_) return {};
  const double ratio = milliseconds / *alone(rows, layers, pipelined), most = (*gpu_)(mostRows_);
  if (!(ratio >= 1.0)) return {};
  std::ostringstream reason;
  reason << std::fixed << std::setprecision(1) << "losing to the GPU alone (" << ratio * most
         << " ms on the Neural Engine per " << mostRows_ << "-row layer against " << most << " ms on the GPU alone)";
  return reason.str();
}

Pause::Verdict Pause::finished(AwakeClock::time_point now, bool split, bool losing) {
  if (until_ && now >= *until_) {
    until_.reset();
    probing_ = true;
  }
  if (!split) return Verdict::Kept;
  if (!losing) {
    probing_ = false;
    return Verdict::Kept;
  }
  if (std::exchange(probing_, false)) return Verdict::Stopped;
  until_ = now + length_;
  return Verdict::Paused;
}

double median(const Seconds &command) noexcept {
  return command.buffers.empty() ? 0.0 : command.buffers[command.buffers.size() / 2];
}

std::optional<Late> late(const Seconds &command) noexcept {
  const std::vector<double> &buffers = command.buffers;
  if (buffers.empty()) return std::nullopt;
  const double longest = buffers.back(), usual = buffers[(buffers.size() - 1) * 9 / 10];
  if (!(longest > 1.0 && longest > 10.0 * usual)) return std::nullopt;
  return command.evaluation >= (longest - usual) / 2 ? Late::NeuralEngine : Late::Gpu;
}

// Twice the GPU alone is well past what a split command takes by itself, and well below what it takes beside
// another process that keeps the GPU busy.
bool shared(const Seconds &command) noexcept {
  return command.alone > 0.0 && median(command) >= 2.0 * command.alone;
}

} // namespace splash::ops::ane_ffn
