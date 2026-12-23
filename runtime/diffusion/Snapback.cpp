#include "diffusion/Snapback.hpp"

#include "ParallelFor.hpp"

#include <Accelerate/Accelerate.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace splash::diffusion {
namespace {

// The mean difference, of 255, from which a pixel counts as changed, the
// deviation of the blur ahead of that, and the width of the fade, both in pixels.
constexpr float kChanged = 15.0f, kBlur = 8.0f, kFade = 60.0f;
// The least pixels of the fade whose colors say how far the edit's are off.
constexpr uint64_t kLeastShade = 50;

struct Size final {
  uint32_t width = 0, height = 0;
  [[nodiscard]] uint64_t pixels() const noexcept { return uint64_t{width} * height; }
};

uint8_t toByte(float value) { return static_cast<uint8_t>(std::lround(255.0f * value)); }

// The place on the other side of an edge that a line of `count` is mirrored at.
uint32_t mirrored(int64_t at, uint32_t count) {
  if (count == 1) return 0;
  const int64_t period = 2 * (int64_t{count} - 1);
  at = ((at % period) + period) % period;
  return static_cast<uint32_t>(std::min(at, period - at));
}

// The four places of a line that make place `at` of one resized to `to` places,
// and their weights: a cubic convolution with a slope of -0.75.
struct Taps final {
  std::array<uint32_t, 4> places;
  std::array<float, 4> weights;
};
std::vector<Taps> cubicTaps(uint32_t from, uint32_t to) {
  constexpr double slope = -0.75;
  std::vector<Taps> taps(to);
  for (uint32_t i = 0; i < to; ++i) {
    const double at = (i + 0.5) * from / to - 0.5, first = std::floor(at);
    for (int tap = 0; tap < 4; ++tap) {
      const double x = std::fabs(at - (first + tap - 1));
      const double weight = x <= 1 ? ((slope + 2) * x - (slope + 3)) * x * x + 1
                                   : ((slope * x - 5 * slope) * x + 8 * slope) * x - 4 * slope;
      taps[i].places[tap] = static_cast<uint32_t>(std::clamp<double>(first + tap - 1, 0, from - 1));
      taps[i].weights[tap] = static_cast<float>(weight);
    }
  }
  return taps;
}

// RGB of 0 to 1, of another size.
std::vector<float> resized(std::span<const uint8_t> pixels, Size from, Size to) {
  const std::vector<Taps> columns = cubicTaps(from.width, to.width), lines = cubicTaps(from.height, to.height);
  std::vector<float> result(3 * to.pixels());
  parallelFor(to.height, [&](size_t y, unsigned) {
    std::vector<float> line(3 * size_t{from.width});
    for (int tap = 0; tap < 4; ++tap) {
      const uint8_t *const stored = &pixels[size_t{lines[y].places[tap]} * line.size()];
      const float weight = lines[y].weights[tap] / 255.0f;
      for (size_t i = 0; i < line.size(); ++i) line[i] += weight * float(stored[i]);
    }
    float *const row = &result[y * 3 * to.width];
    for (uint32_t x = 0; x < to.width; ++x)
      for (uint32_t color = 0; color < 3; ++color) {
        float sum = 0.0f;
        for (int tap = 0; tap < 4; ++tap) sum += columns[x].weights[tap] * line[3 * columns[x].places[tap] + color];
        row[3 * x + color] = std::clamp(sum, 0.0f, 1.0f);
      }
  });
  return result;
}

// Blurs an image of one value a pixel by a Gaussian, its edges mirrored.
void blur(std::vector<float> &image, Size size) {
  constexpr int kReach = 4 * int(kBlur);
  std::array<float, 2 * kReach + 1> weights;
  for (int i = -kReach; i <= kReach; ++i) weights[i + kReach] = std::exp(-0.5f * float(i * i) / (kBlur * kBlur));
  float total = 0.0f;
  for (const float weight : weights) total += weight;
  for (float &weight : weights) weight /= total;
  std::vector<float> across(image.size());
  parallelFor(size.height, [&](size_t y, unsigned) {
    std::vector<float> line(size.width + 2 * size_t{kReach});
    for (size_t i = 0; i < line.size(); ++i)
      line[i] = image[y * size.width + mirrored(int64_t(i) - kReach, size.width)];
    vDSP_conv(line.data(), 1, weights.data(), 1, &across[y * size.width], 1, size.width, weights.size());
  });
  parallelFor(size.height, [&](size_t y, unsigned) {
    float *const to = &image[y * size.width];
    std::fill_n(to, size.width, 0.0f);
    for (int i = -kReach; i <= kReach; ++i)
      vDSP_vsma(&across[size_t{mirrored(int64_t(y) + i, size.height)} * size.width], 1, &weights[i + kReach], to, 1, to,
                1, size.width);
  });
}

// The distance of each pixel to the nearest one that is changed, of which there
// is one at least.
std::vector<float> distances(const std::vector<float> &differences, Size size) {
  constexpr float kFar = std::numeric_limits<float>::infinity();
  // Down each column first.
  std::vector<float> down(size.pixels());
  const auto sweep = [&](size_t y, const float *before) {
    float *const line = &down[y * size.width];
    for (uint32_t x = 0; x < size.width; ++x) line[x] = std::min(line[x], before[x] + 1.0f);
  };
  for (size_t i = 0; i < down.size(); ++i) down[i] = differences[i] >= kChanged ? 0.0f : kFar;
  for (size_t y = 1; y < size.height; ++y) sweep(y, &down[(y - 1) * size.width]);
  for (size_t y = size.height - 1; y-- > 0;) sweep(y, &down[(y + 1) * size.width]);
  // Then of each line the lowest of the parabolas over its places.
  std::vector<float> result(size.pixels());
  parallelFor(size.height, [&](size_t y, unsigned) {
    const float *const line = &down[y * size.width];
    std::vector<uint32_t> places;
    std::vector<double> starts;  // where each is the lowest from
    const auto squared = [&](uint32_t x) { return double(line[x]) * line[x] + double(x) * x; };
    for (uint32_t x = 0; x < size.width; ++x) {
      if (line[x] == kFar) continue;
      double start = -std::numeric_limits<double>::infinity();
      while (!places.empty()) {
        start = (squared(x) - squared(places.back())) / (2.0 * (double(x) - places.back()));
        if (start > starts.back()) break;
        places.pop_back();
        starts.pop_back();
        start = -std::numeric_limits<double>::infinity();
      }
      places.push_back(x);
      starts.push_back(start);
    }
    for (uint32_t x = 0, at = 0; x < size.width; ++x) {
      if (places.empty()) {
        result[y * size.width + x] = kFar;
        continue;
      }
      while (at + 1 < places.size() && starts[at + 1] <= x) ++at;
      const double across = double(x) - places[at], along = line[places[at]];
      result[y * size.width + x] = static_cast<float>(std::sqrt(across * across + along * along));
    }
  });
  return result;
}

using Color = std::array<float, 3>;

// sRGB of 0 to 1 to CIELAB under D65, and back, in the numbers of kornia, by which
// ComfyUI does it.
constexpr Color kWhite{0.95047f, 1.0f, 1.08883f};
Color toLab(const float *rgb) {
  Color linear;
  for (size_t i = 0; i < 3; ++i)
    linear[i] = rgb[i] > 0.04045f ? std::pow((rgb[i] + 0.055f) / 1.055f, 2.4f) : rgb[i] / 12.92f;
  const auto [r, g, b] = linear;
  const Color xyz{0.412453f * r + 0.357580f * g + 0.180423f * b, 0.212671f * r + 0.715160f * g + 0.072169f * b,
                  0.019334f * r + 0.119193f * g + 0.950227f * b};
  Color f;
  for (size_t i = 0; i < 3; ++i) {
    const float value = xyz[i] / kWhite[i];
    f[i] = value > 0.008856f ? std::cbrt(value) : 7.787f * value + 4.0f / 29.0f;
  }
  return {116.0f * f[1] - 16.0f, 500.0f * (f[0] - f[1]), 200.0f * (f[1] - f[2])};
}
Color fromLab(const Color &lab) {
  const float y = (lab[0] + 16.0f) / 116.0f;
  const Color f{lab[1] / 500.0f + y, y, std::max(y - lab[2] / 200.0f, 0.0f)};
  Color xyz;
  for (size_t i = 0; i < 3; ++i)
    xyz[i] = kWhite[i] * (f[i] > 0.2068966f ? f[i] * f[i] * f[i] : (f[i] - 4.0f / 29.0f) / 7.787f);
  const auto [x, green, z] = xyz;
  Color rgb{3.2404813432005266f * x - 1.5371515162713185f * green - 0.4985363261688878f * z,
            -0.9692549499965682f * x + 1.8759900014898907f * green + 0.0415559265582928f * z,
            0.0556466391351772f * x - 0.2040413383665112f * green + 1.0573110696453443f * z};
  for (float &value : rgb) {
    value = value > 0.0031308f ? 1.055f * std::pow(value, 1.0f / 2.4f) - 0.055f : 12.92f * value;
    value = std::clamp(value, 0.0f, 1.0f);
  }
  return rgb;
}

} // namespace

std::vector<uint8_t> snapBack(std::span<const uint8_t> edit, uint32_t width, uint32_t height,
                              const Picture &original) {
  const Size from{width, height}, size{original.width, original.height};
  if (edit.size() != 3 * from.pixels() || !from.pixels() || original.channels != 3 ||
      original.pixels.size() != 3 * size.pixels() * original.frames || !size.pixels())
    throw std::invalid_argument("an edit and the picture it restores are RGB");
  const std::vector<float> edited = resized(edit, from, size);
  if (!original.frames) {
    std::vector<uint8_t> result(edited.size());
    std::ranges::transform(edited, result.begin(), toByte);
    return result;
  }
  const auto given = [&](size_t value) { return float(original.pixels[value]) / 255.0f; };

  std::vector<float> differences(size.pixels());
  parallelFor(size.height, [&](size_t y, unsigned) {
    for (size_t pixel = y * size.width; pixel < (y + 1) * size.width; ++pixel) {
      float sum = 0.0f;
      for (size_t value = 3 * pixel; value < 3 * pixel + 3; ++value) sum += std::fabs(edited[value] - given(value));
      differences[pixel] = sum * (255.0f / 3.0f);
    }
  });
  blur(differences, size);
  if (std::ranges::none_of(differences, [](float each) { return each >= kChanged; })) return original.pixels;
  const std::vector<float> away = distances(differences, size);

  // What the edit's colors lack of the original's along the fade, a line's sums.
  struct Sum final {
    uint64_t count = 0;
    std::array<double, 3> lacking{};
  };
  std::vector<Sum> lines(size.height);
  parallelFor(size.height, [&](size_t y, unsigned) {
    for (size_t pixel = y * size.width; pixel < (y + 1) * size.width; ++pixel) {
      if (away[pixel] == 0.0f || away[pixel] > kFade) continue;
      const Color wanted{given(3 * pixel), given(3 * pixel + 1), given(3 * pixel + 2)};
      const Color to = toLab(wanted.data()), has = toLab(&edited[3 * pixel]);
      ++lines[y].count;
      for (size_t i = 0; i < 3; ++i) lines[y].lacking[i] += to[i] - has[i];
    }
  });
  Sum fade;
  for (const Sum &line : lines) {
    fade.count += line.count;
    for (size_t i = 0; i < 3; ++i) fade.lacking[i] += line.lacking[i];
  }
  Color shift{};
  if (fade.count > kLeastShade)
    for (size_t i = 0; i < 3; ++i) shift[i] = static_cast<float>(fade.lacking[i] / double(fade.count));

  std::vector<uint8_t> result = original.pixels;
  parallelFor(size.height, [&](size_t y, unsigned) {
    for (size_t pixel = y * size.width; pixel < (y + 1) * size.width; ++pixel) {
      const float near = std::clamp(1.0f - away[pixel] / kFade, 0.0f, 1.0f), share = near * near * (3.0f - 2.0f * near);
      if (share == 0.0f) continue;
      Color color{edited[3 * pixel], edited[3 * pixel + 1], edited[3 * pixel + 2]};
      if (fade.count > kLeastShade) {
        color = toLab(color.data());
        for (size_t i = 0; i < 3; ++i) color[i] += shift[i];
        color = fromLab(color);
      }
      for (size_t i = 3 * pixel; i < 3 * pixel + 3; ++i)
        result[i] = toByte(std::lerp(given(i), color[i - 3 * pixel], share));
    }
  });
  return result;
}

} // namespace splash::diffusion
