#pragma once

// The Engram hash (DeepSeek's engram.py NgramHashState, which Hy4's Engram
// follows; dev/tools/hy4_reference.py): the table rows a token
// reads in each Engram layer. The token's compressed id and those of the
// ngram - 1 tokens before it (the pad token's before the sequence's start),
// each times its layer's multiplier for its place, are XORed in from the
// token back; each n-gram's running XOR takes each of `heads` heads' prime
// modulo (as Python's, never negative) plus the head's offset. The products
// and the XOR wrap as int64 two's complement does. The host computes them: it reads the
// rows from the table's file.

#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>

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
  bool hy4 = false;
  [[nodiscard]] constexpr uint32_t rowsPerLayer() const noexcept { return (ngram - 1) * heads; }
};

// out[layer * rowsPerLayer() + (n - 2) * heads + h]: the row head h of the
// n-gram ending at tokens[position] reads in Engram layer `layer`, for n = 2
// to ngram. tokens holds the sequence from its start to position at least.
inline void engramRows(const EngramHashTables &t, std::span<const uint32_t> tokens, uint64_t position,
                       uint32_t *out, std::optional<uint32_t> anchor = {}) {
  const uint32_t rows = t.rowsPerLayer();
  for (uint32_t layer = 0; layer < t.layers; ++layer) {
    uint64_t rolling = 0;
    for (uint32_t n = 0; n < t.ngram; ++n) {
      const uint32_t token = n == 0 && anchor ? *anchor : position >= n ? tokens[position - n] : t.padToken;
      const int64_t id = t.tokenMap[t.hy4 && token >= t.tokenMap.size() ? t.padToken : token];
      const uint64_t product = uint64_t(id) * uint64_t(t.multipliers[layer * t.ngram + n]);
      rolling = n == 0 ? product : rolling ^ product;
      if (n == 0) continue;
      for (uint32_t h = 0; h < t.heads; ++h) {
        const uint32_t at = layer * rows + (n - 1) * t.heads + h;
        const int64_t prime = t.primes[at];
        int64_t row = t.hy4 ? int64_t(rolling % uint64_t(prime)) : int64_t(rolling) % prime;
        if (row < 0) row += prime;
        out[at] = uint32_t(row + t.offsets[at]);
      }
    }
  }
}

// Hy4's rows where some positions are images' rows (embedded(p)), which
// have no token: in the n-gram ending at an image row and in any later one
// whose history reaches it, it reads as the pad token, as llama.cpp's
// embedding cells (LLAMA_TOKEN_NULL) do. The image row's own contribution is
// masked (Hy4Target::addEngram); these are the rows it still stages.
template <class Embedded>
void engramRows(const EngramHashTables &t, std::span<const uint32_t> tokens, uint64_t position, uint32_t *out,
                std::optional<uint32_t> anchor, Embedded embedded) {
  // Outside the token map, which Hy4's hash reads as the pad token.
  constexpr uint32_t kNoToken = std::numeric_limits<uint32_t>::max();
  std::array<uint32_t, 8> window{};
  if (!t.hy4 || t.ngram > window.size()) throw std::logic_error("Engram rows of embedded positions are Hy4's");
  const uint64_t first = position >= t.ngram - 1 ? position - (t.ngram - 1) : 0;
  for (uint64_t at = first; at <= position; ++at)
    window[at - first] = at == position && anchor ? *anchor : embedded(at) ? kNoToken : tokens[at];
  // Before the window's start the hash reads the pad token, as before the
  // sequence's: a window that starts later holds every token it reads.
  engramRows(t, std::span(window).first(position - first + 1), position - first, out, anchor);
}

} // namespace splash::model
