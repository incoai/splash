#pragma once

// The query-key pairs an attention layer's rows compute, behind a model's CommandWork (model/CommandCost.hpp).

#include <algorithm>
#include <cstdint>

namespace splash::model {

// How far a layer's rows reach back: every key; the last windowTokens, the row's own included; or, past
// denseHistoryTokens, selectedTokens plus the row's incomplete block.
struct AttentionReach final {
  uint32_t windowTokens = 0, denseHistoryTokens = 0, selectedTokens = 0, blockTokens = 0;
};
// The pairs of `rows` rows from `position`; the row at position p has p + 1 keys.
[[nodiscard]] constexpr uint64_t attentionPairs(const AttentionReach &reach, uint64_t position,
                                                uint32_t rows) noexcept {
  // The pairs of `count` rows from `first` that attend to every key, and how many of the rows have at most `keys` keys.
  const auto causal = [](uint64_t first, uint64_t count) { return count * first + count * (count + 1) / 2; };
  const auto within = [&](uint64_t keys) { return position < keys ? std::min<uint64_t>(rows, keys - position) : 0; };
  if (reach.windowTokens) {
    const uint64_t whole = within(reach.windowTokens);
    return causal(position, whole) + (rows - whole) * reach.windowTokens;
  }
  if (reach.denseHistoryTokens) {
    const uint64_t block = reach.blockTokens;
    // The keys after their last complete block, summed over rows of 1 to `keys` keys.
    const auto tails = [block](uint64_t keys) {
      const uint64_t tail = keys % block;
      return keys / block * (block * (block - 1) / 2) + tail * (tail + 1) / 2;
    };
    const uint64_t whole = within(uint64_t{reach.denseHistoryTokens} + block - 1);
    return causal(position, whole) + (rows - whole) * reach.selectedTokens + tails(position + rows) -
           tails(position + whole);
  }
  return causal(position, rows);
}
[[nodiscard]] constexpr uint64_t denseAttentionPairs(uint64_t position, uint32_t rows) noexcept {
  return attentionPairs({}, position, rows);
}

} // namespace splash::model
