#include "diffusion/Rotary.hpp"

#include <Accelerate/Accelerate.h>

#include <cmath>

namespace splash::diffusion {

std::vector<float> axisFrequencies(uint32_t dimensions, double base) {
  std::vector<float> frequencies(dimensions / 2);
  for (size_t i = 0; i < frequencies.size(); ++i)
    frequencies[i] = static_cast<float>(std::pow(base, -double(2 * i) / dimensions));
  return frequencies;
}

void writeRotary(std::span<const Position> positions, const std::array<std::span<const float>, 3> &frequencies,
                 std::span<float> angles) {
  std::vector<float> row(frequencies[0].size() + frequencies[1].size() + frequencies[2].size());
  const int count = static_cast<int>(row.size());
  float *cosines = angles.data();
  for (const Position &position : positions) {
    const std::array places{position.time, position.height, position.width};
    float *angle = row.data();
    for (size_t axis = 0; axis < places.size(); ++axis)
      for (const float frequency : frequencies[axis]) *angle++ = static_cast<float>(places[axis]) * frequency;
    vvsincosf(cosines + count, cosines, row.data(), &count);
    cosines += 2 * count;
  }
}

void writeInterleavedRotary(std::span<const Position> positions, std::span<const float> frequencies,
                            std::span<float> angles) {
  std::vector<float> row(frequencies.size());
  const int count = static_cast<int>(row.size());
  float *cosines = angles.data();
  for (const Position &position : positions) {
    const std::array places{position.time, position.height, position.width};
    for (uint32_t i = 0; i < row.size(); ++i) row[i] = static_cast<float>(places[interleavedAxis(i)]) * frequencies[i];
    vvsincosf(cosines + count, cosines, row.data(), &count);
    cosines += 2 * count;
  }
}

} // namespace splash::diffusion
