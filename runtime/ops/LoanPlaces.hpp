#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace splash::ops {

// Take each allocation from the first buffer with enough space.
class LoanPlaces final {
public:
  explicit LoanPlaces(std::vector<uint64_t> sizes) : left_(std::move(sizes)), taken_(left_.size()) {}
  // Check scratch sizing before opening streamed weights, then validate the opened weights.
  [[nodiscard]] std::optional<std::pair<size_t, uint64_t>> take(uint64_t bytes) {
    for (size_t index = 0; index < left_.size(); ++index) {
      if (bytes > left_[index]) continue;
      left_[index] -= bytes;
      return std::pair{index, std::exchange(taken_[index], taken_[index] + bytes)};
    }
    return std::nullopt;
  }

private:
  std::vector<uint64_t> left_, taken_;
};

} // namespace splash::ops
