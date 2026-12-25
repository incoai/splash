// What the benchmarks share: their options' counts and lists, and the sweeps' bf16 inputs and interleaved timing.
#pragma once

#include "metal/MetalBackend.hpp"

#include <algorithm>
#include <bit>
#include <charconv>
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace splash::benchmark {

inline uint32_t parseCount(std::string_view text, uint32_t minimum, uint32_t maximum, std::string_view option) {
  uint32_t value = 0;
  const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
  if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() ||
      value < minimum || value > maximum)
    throw std::invalid_argument(std::string(option) + " requires integers from " +
                                std::to_string(minimum) + " to " + std::to_string(maximum));
  return value;
}

// The items between the commas, empty ones too.
inline std::vector<std::string> itemsOf(const std::string &text) {
  std::vector<std::string> items;
  std::istringstream list(text + ',');
  for (std::string item; std::getline(list, item, ',');) items.push_back(item);
  return items;
}

inline std::vector<uint32_t> parseList(const std::string &text, uint32_t minimum, uint32_t maximum,
                                       std::string_view option) {
  std::vector<uint32_t> values;
  for (const std::string &item : itemsOf(text)) values.push_back(parseCount(item, minimum, maximum, option));
  return values;
}

// Fixed bf16 values from -0.125 to 0.121.
inline metal::MetalBuffer bfloatRows(metal::MetalBackend &backend, uint64_t count, uint32_t seed, const char *label) {
  metal::MetalBuffer buffer = backend.allocateBuffer(count * sizeof(uint16_t), metal::BufferStorage::Shared, label);
  auto *values = static_cast<uint16_t *>(buffer.contents());
  uint32_t state = seed * 2654435761u + 1;
  for (uint64_t index = 0; index < count; ++index) {
    state = state * 1664525u + 1013904223u;
    const float value = (static_cast<float>(state >> 26) / 64.0f - 0.5f) * 0.25f;
    values[index] = static_cast<uint16_t>(std::bit_cast<uint32_t>(value) >> 16);
  }
  return buffer;
}

// Each command's GPU microseconds over `divisor`, ascending: `rounds` rounds of all in order, after half a second of
// GPU time on them, so that the clocks have risen and drift reaches every command alike.
inline std::vector<std::vector<double>> timeInterleaved(
    metal::MetalBackend &backend, const std::vector<std::vector<metal::ComputeDispatch>> &commands, uint32_t rounds,
    uint32_t divisor) {
  double warm = 0;
  for (uint32_t pass = 0; pass < 2 || warm < 0.5; ++pass)
    for (const auto &command : commands) warm += backend.submitCommandAsync(command).wait().gpuSeconds;
  std::vector<std::vector<double>> microseconds(commands.size());
  for (uint32_t round = 0; round < rounds; ++round)
    for (size_t index = 0; index < commands.size(); ++index)
      microseconds[index].push_back(backend.submitCommandAsync(commands[index]).wait().gpuSeconds * 1e6 / divisor);
  for (std::vector<double> &times : microseconds) std::sort(times.begin(), times.end());
  return microseconds;
}

} // namespace splash::benchmark
