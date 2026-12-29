#pragma once

#include "metal/abi/Sampling.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <stdexcept>

namespace splash::ops {

// A target's stop tokens, padded with SPLASH_NO_TOKEN as the sampling kernels compare them (metal/abi/Sampling.h).
struct StopTokens final {
  std::array<uint32_t, SPLASH_STOP_TOKENS> ids{};

  constexpr StopTokens() noexcept { ids.fill(SPLASH_NO_TOKEN); }
  constexpr StopTokens(std::initializer_list<uint32_t> tokens) : StopTokens() {
    if (tokens.size() > ids.size() || std::ranges::find(tokens, SPLASH_NO_TOKEN) != tokens.end())
      throw std::invalid_argument("more stop tokens than the sampling kernels compare, or SPLASH_NO_TOKEN");
    std::ranges::copy(tokens, ids.begin());
  }

  [[nodiscard]] constexpr std::span<const uint32_t> tokens() const noexcept {
    return std::span(ids).first(static_cast<size_t>(std::ranges::find(ids, SPLASH_NO_TOKEN) - ids.begin()));
  }
  [[nodiscard]] constexpr bool contains(uint32_t token) const noexcept {
    return token != SPLASH_NO_TOKEN && std::ranges::find(ids, token) != ids.end();
  }
  bool operator==(const StopTokens &) const = default;
};

} // namespace splash::ops
