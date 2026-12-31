#pragma once

// Shared ABI for EXL3 trellis quantization (MUL1 / MCG 16x16 tiles, two-sided block-128 Hadamard, and 256-wide
// ngram_codec token embeddings).
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

enum Exl3Codebook : uint32_t {
  Exl3Mul1 = 0,
  Exl3Mcg = 1,
};

#define EXL3_TILE 16u
#define EXL3_TILE_VALUES 256u
#define EXL3_HAD_DIM 128u
#define EXL3_EMBED_GROUP 256u
#define EXL3_RATE_MIN 16u
#define EXL3_RATE_MAX 128u

// Rate `n` is the number of uint16 halfwords per 16x16 tile (K = n / 16 bits/weight, even in [16, 128]).
inline constexpr bool exl3_valid_rate(uint32_t halfwords) {
  return halfwords >= EXL3_RATE_MIN && halfwords <= EXL3_RATE_MAX && (halfwords & 1u) == 0u;
}

inline constexpr uint32_t exl3_tile_words(uint32_t halfwords) {
  return exl3_valid_rate(halfwords) ? halfwords / 2u : 0u;
}

inline constexpr uint32_t exl3_embed_group_halfwords(uint32_t k_bits) {
  return (k_bits >= 1u && k_bits <= 8u) ? (1u + 16u * k_bits) : 0u;
}

struct Exl3RotateParams {
  uint32_t width; // multiple of 128
  uint32_t rows;
};
static_assert(sizeof(Exl3RotateParams) == 8, "EXL3 rotation parameters are 8 bytes on both sides");

struct Exl3EmbedParams {
  uint32_t rows;       // number of token rows to decode
  uint32_t hidden;     // logical hidden dimension (<= groups * 256)
  uint32_t groups;     // ceil(hidden / 256)
  uint32_t k_bits;     // bits per embedding weight (1..8)
  uint32_t row_words;  // uint16 words per stored row = groups * (1 + 16 * k_bits)
};
static_assert(sizeof(Exl3EmbedParams) == 20, "EXL3 embedding parameters are 20 bytes on both sides");
