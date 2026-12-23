#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace splash::diffusion {

// A row's place on the three rotary axes, frames, rows and columns.
struct Position final {
  double time = 0.0, height = 0.0, width = 0.0;
};

// The frequencies of an axis over so many of a head's dimensions, from 1 down
// towards 1 / `base`.
[[nodiscard]] std::vector<float> axisFrequencies(uint32_t dimensions, double base);

// Writes rows' angles (BlockRows::angles): the cosines of time, height and
// width times each frequency of their axis, then their sines.
void writeRotary(std::span<const Position> positions, const std::array<std::span<const float>, 3> &frequencies,
                 std::span<float> angles);

// The axis that turns a head's dimensions by its frequency `i` where the axes
// share one row of frequencies, as Qwen3-VL's do: time, height and width take
// turns over the first 60, and time has the others.
[[nodiscard]] constexpr uint32_t interleavedAxis(uint32_t i) noexcept { return i < 60 ? i % 3 : 0; }
// Writes the angles of rows whose axes share `frequencies` so.
void writeInterleavedRotary(std::span<const Position> positions, std::span<const float> frequencies,
                            std::span<float> angles);

} // namespace splash::diffusion
