#include "diffusion/MiniMaxSequence.hpp"

#include "Bfloat16.hpp"
#include "diffusion/Noise.hpp"
#include "diffusion/Sampling.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace splash::diffusion {
namespace {

// A frame of a video in latent frames of sound.
constexpr double kFrameTime = double(kSoundLatentRate) / kVideoRate;

// The places of a side's patches on its rotary axis, centered on 16; `side`
// is that of the square of the frame's area.
std::vector<double> places(uint32_t patches, double side) {
  const double ratio = patches / side;
  std::vector<double> result(patches);
  for (uint32_t i = 0; i < patches; ++i) result[i] = (i * (ratio / patches) + (1.0 - ratio) / 2.0) * 32.0;
  return result;
}

// Calls copy(at, from) for each pair of neighbours in a patch's line: value
// `at` of the rows is value `from` of the latent.
template <class Copy> void forEachPair(const LatentSize &size, Copy copy) {
  const size_t width = size.width, frame = size.height * width, channel = size.frames * frame;
  size_t at = 0;
  for (size_t t = 0; t < size.frames; ++t)
    for (size_t y = 0; y < size.height; y += 2)
      for (size_t x = 0; x < width; x += 2)
        for (size_t c = 0; c < kLatentChannels; ++c)
          for (size_t line = 0; line < 2; ++line, at += 2) copy(at, c * channel + t * frame + (y + line) * width + x);
}

void add(std::span<float> values, std::span<const float> others, float weight) {
  for (size_t i = 0; i < values.size(); ++i) values[i] += weight * others[i];
}

using TimeCoordinates = std::array<float, kMiniMaxTimeCoordinates>;

// Those of a time beyond the curve are its end's.
TimeCoordinates coordinates(std::span<const float> curve, float time) {
  const size_t intervals = curve.size() / kMiniMaxTimeCoordinates - 1;
  const float place = std::min(std::max(0.0f, time), 1.0f) * static_cast<float>(intervals);
  const size_t point = std::min(static_cast<size_t>(place), intervals - 1);
  const float share = place - static_cast<float>(point);
  const std::span<const float> from = curve.subspan(point * kMiniMaxTimeCoordinates),
                               to = from.subspan(kMiniMaxTimeCoordinates);
  TimeCoordinates result;
  for (size_t i = 0; i < kMiniMaxTimeCoordinates; ++i) result[i] = from[i] + share * (to[i] - from[i]);
  return result;
}

// Outputs [first, first + values.size()) of a map of a time's coordinates.
void project(const AffineMap &map, size_t first, const TimeCoordinates &time, std::span<float> values) {
  for (size_t i = 0; i < values.size(); ++i)
    values[i] = std::inner_product(time.begin(), time.end(), &map.weights[(first + i) * kMiniMaxTimeCoordinates],
                                   map.bias[first + i]);
}

} // namespace

MiniMaxSequence::MiniMaxSequence(std::span<const uint32_t> tokens, std::span<const Given> given,
                                 const LatentSize &output) {
  using Of = Stretch::Of;
  using Kind = Stretch::Kind;
  // Adds the rows of a latent that starts at `start`, and returns how long it
  // is: the longer of its sound and its video, or one unit for a picture.
  const auto addLatent = [&](Of of, const LatentSize &size, double start) {
    // A sound's channels are at the left and right edges of its frames, or of
    // the output's where it is alone.
    const LatentSize &frame = size.frames ? size : output;
    const uint32_t down = frame.height / 2, across = frame.width / 2;
    const double side = std::sqrt(static_cast<double>(down) * across);
    const std::vector<double> heights = places(down, side), widths = places(across, side);
    if (const uint32_t rows = audioRows(size))
      stretches.push_back({.of = of, .rows = rows, .kind = Kind::Audio, .most = of == Of::Given ? 0.0f : 1.0f});
    for (const double width : {widths.front(), widths.back()})
      for (uint32_t time = 0; time < size.audio; ++time) positions.push_back({start + time, 0.0, width});
    if (const uint32_t rows = videoRows(size))
      stretches.push_back({.of = of, .rows = rows, .most = of == Of::Given ? kMiniMaxGivenSigma : 1.0f});
    double elapsed = 0.0;
    for (uint32_t index = 0; index < size.frames; ++index) {
      for (const double height : heights)
        for (const double width : widths) positions.push_back({start + elapsed, height, width});
      elapsed += kFrameTime * framesHeld(index);
    }
    return std::max(size.frames == 1 ? 1.0 : elapsed, static_cast<double>(size.audio));
  };

  // The vision start and end around a picture's tokens count as the picture's.
  // (Before the first token is none: its place wraps around, past them all.)
  const auto isPicture = [&](size_t token) { return token < tokens.size() && tokens[token] == kPictureToken; };
  for (size_t token = 0; token < tokens.size(); ++token) {
    const Kind kind = isPicture(token - 1) || isPicture(token) || isPicture(token + 1) ? Kind::Visual : Kind::Text;
    if (stretches.empty() || stretches.back().kind != kind) stretches.push_back({.of = Of::Text, .kind = kind});
    ++stretches.back().rows;
    positions.push_back({.time = static_cast<double>(token)});
  }
  auto start = static_cast<double>(tokens.size());
  for (const Given &each : given) {
    const LatentSize &size = each.latent.size;
    if (each.keyframe) addLatent(Of::Given, size, start + kFrameTime * *each.keyframe);
    else start += addLatent(Of::Given, size, start);
  }
  addLatent(Of::Output, output, start);
}

MiniMaxRows miniMaxRows(const Latent &latent) {
  MiniMaxRows rows{std::vector<float>(latent.video.size()), placesOf(latent.audio, kSoundValues)};
  forEachPair(latent.size, [&](size_t at, size_t from) { std::copy_n(&latent.video[from], 2, &rows.video[at]); });
  return rows;
}

Latent miniMaxLatent(const MiniMaxRows &rows, const LatentSize &size) {
  Latent latent{size, std::vector<float>(rows.video.size()), channelsOf(rows.audio, kSoundValues)};
  forEachPair(size, [&](size_t at, size_t from) { std::copy_n(&rows.video[at], 2, &latent.video[from]); });
  return latent;
}

MiniMaxRows miniMaxGivenRows(const Given &given, uint64_t seed) {
  MiniMaxRows rows = miniMaxRows(given.latent);
  std::vector<float> noise(rows.video.size());
  Noise(seed).draw(noise);
  addNoise(rows.video, noise, kMiniMaxGivenSigma);
  return rows;
}

std::vector<MiniMaxClass> miniMaxClasses(std::span<const Stretch> stretches, const Step &step,
                                         std::span<uint16_t> rows) {
  std::vector<MiniMaxClass> classes;
  auto row = rows.begin();
  const auto add = [&](uint32_t count, const MiniMaxClass &rowClass) {
    const auto known = std::ranges::find(classes, rowClass);
    if (known == classes.end() && classes.size() > std::numeric_limits<uint16_t>::max())
      throw std::invalid_argument("a step's rows have too many noise levels");
    row = std::fill_n(row, count, static_cast<uint16_t>(known - classes.begin()));
    if (known == classes.end()) classes.push_back(rowClass);
  };
  std::span<const float> levels = step.levels;
  for (const Stretch &stretch : stretches) {
    if (stretch.of == Stretch::Of::Output && !step.levels.empty()) {
      for (const float level : levels.first(stretch.rows)) add(1, {stretch.kind, level});
      levels = levels.subspan(stretch.rows);
    } else {
      const bool sound = stretch.kind == Stretch::Kind::Audio && stretch.of != Stretch::Of::Text;
      add(stretch.rows, {stretch.kind, std::min(stretch.most, sound ? step.audioSigma : step.sigma)});
    }
  }
  return classes;
}

void writeMiniMaxModulation(const AffineMap &map, std::span<const float> curve, const MiniMaxClass &rowClass,
                            std::span<uint16_t> table) {
  std::vector<float> values(table.size());
  project(map, static_cast<size_t>(rowClass.kind) * values.size(), coordinates(curve, 1.0f - rowClass.sigma), values);
  std::ranges::transform(values, table.begin(), roundBfloat16);
}

AffineMap miniMaxOutputMap(const MiniMaxOutputLayer &layer, std::span<const float> curve, float sigma,
                           std::span<const float> headWeights) {
  const size_t hidden = layer.norm.size(), outputs = layer.heads.outputs() / headWeights.size();
  std::vector<float> modulation(2 * hidden);
  project(layer.modulation, 0, coordinates(curve, 1.0f - sigma), modulation);
  const float *shift = modulation.data(), *scale = shift + hidden;

  AffineMap result{std::vector<float>(outputs * hidden), std::vector<float>(outputs)};
  for (size_t head = 0; head < headWeights.size(); ++head) {
    add(result.weights, std::span(layer.heads.weights).subspan(head * outputs * hidden), headWeights[head]);
    add(result.bias, std::span(layer.heads.bias).subspan(head * outputs), headWeights[head]);
  }
  for (size_t output = 0; output < outputs; ++output) {
    float *weight = &result.weights[output * hidden];
    result.bias[output] += static_cast<float>(std::inner_product(weight, weight + hidden, shift, 0.0));
    for (size_t i = 0; i < hidden; ++i) weight[i] *= layer.norm[i] * (1.0f + scale[i]);
  }
  return result;
}

} // namespace splash::diffusion
