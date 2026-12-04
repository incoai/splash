#pragma once

// DeepSeek-V4.1's Engram hash (engram.py's NgramHashState; in
// dev/tools/deepseek41_reference.py engram_hashes): the table rows a token
// reads in each Engram layer. The token's compressed id and those of the
// ngram - 1 tokens before it (the pad token's before the sequence's start),
// each times its layer's multiplier for its place, are XORed in from the
// token back; each n-gram's running XOR takes each of `heads` heads' prime
// modulo (as Python's, never negative) plus the head's offset. The products
// and the XOR wrap as int64 two's complement does. The host computes them: it reads the
// rows from the table's file.

#include <cstdint>
#include <span>

namespace splash::model {

struct EngramHashTables final {
  // The compressed id of each token of the vocabulary.
  std::span<const int32_t> tokenMap;
  // [layers][ngram]
  std::span<const int64_t> multipliers;
  // [layers][(ngram - 1) * heads]
  std::span<const int64_t> primes;
  std::span<const int64_t> offsets;
  uint32_t layers = 0;
  uint32_t ngram = 0;
  uint32_t heads = 0;
  uint32_t padToken = 0;
  // 图像占位 token（如 DeepSeek-V4.1 的 129264）：充当 DEAD 屏障，不参与 n-gram 且阻断回看。
  uint32_t imageToken = UINT32_MAX;
  [[nodiscard]] constexpr uint32_t rowsPerLayer() const noexcept { return (ngram - 1) * heads; }
};

// 功能：计算序列 tokens 在 position 处各 Engram 层与各头对应的查表行号（兼容 DEAD 图像 token 屏蔽）。
// 参数：t Engram 哈希表参数；tokens 序列 token 视图；position 目标位置；out 输出行号数组。
// 返回值：无（结果写入 out）。
inline void engramRows(const EngramHashTables &t, std::span<const uint32_t> tokens, uint64_t position,
                       uint32_t *out) {
  const uint32_t rows = t.rowsPerLayer();
  for (uint32_t layer = 0; layer < t.layers; ++layer) {
    uint64_t rolling = 0;
    bool blocked = false;
    for (uint32_t n = 0; n < t.ngram; ++n) {
      uint32_t token = t.padToken;
      if (!blocked && position >= n) {
        const uint32_t raw = tokens[position - n];
        if (raw == t.imageToken) blocked = true;
        else token = raw;
      } else {
        blocked = true;
      }
      const int64_t id = t.tokenMap[token];
      const uint64_t product = uint64_t(id) * uint64_t(t.multipliers[layer * t.ngram + n]);
      rolling = n == 0 ? product : rolling ^ product;
      if (n == 0) continue;
      for (uint32_t h = 0; h < t.heads; ++h) {
        const uint32_t at = layer * rows + (n - 1) * t.heads + h;
        const int64_t prime = t.primes[at];
        int64_t row = int64_t(rolling) % prime;
        if (row < 0) row += prime;
        out[at] = uint32_t(row + t.offsets[at]);
      }
    }
  }
}

} // namespace splash::model
