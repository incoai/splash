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

// Epilogue modes for exl3_linear_* kernels.
enum Exl3Epilogue : uint32_t {
  Exl3EpilogueNone = 0,          // bfloat output
  Exl3EpilogueResidual = 1,      // bfloat output + residual
  Exl3EpilogueFloat32 = 2,       // float output (e.g. lm_head / fp32 residual stream)
  Exl3EpilogueClampedSquare = 3, // bfloat relu(16 tanh(v / 16))^2 (NemoChonk dense FFN / shared expert up)
  Exl3EpilogueUpWithGate = 4,    // bfloat silu(gate) * v (SwiGLU up pass; residual slot binds gate)
};

// Tag stored in MoeExpertLoadProjection::format for zero-repack EXL3 SSD expert streaming.
#define EXL3_MOE_LOAD_FORMAT 0x45584C33u
#define EXL3_MOE_LOAD_BYTES_PER_THREAD 16u

#define EXL3_TILE 16u
#define EXL3_TILE_VALUES 256u
#define EXL3_HAD_DIM 128u
#define EXL3_EMBED_GROUP 256u
#define EXL3_RATE_MIN 16u
#define EXL3_RATE_MAX 128u
#define EXL3_OUTPUT_BLOCK 128u
#define EXL3_LINEAR_THREADS 256u
#define EXL3_HAD_THREADS 32u
#define EXL3_PREFILL_ROWS 32u
#define EXL3_CONSTANT_RATE 0u

// Rate `n` is the number of uint16 halfwords per 16x16 tile (K = n / 16 bits/weight, even in [16, 128]).
inline constexpr bool exl3_valid_rate(uint32_t halfwords) {
  return halfwords >= EXL3_RATE_MIN && halfwords <= EXL3_RATE_MAX && (halfwords & 1u) == 0u;
}

inline constexpr uint32_t exl3_fixed_rate(uint32_t halfwords) {
  return (halfwords == 32u || halfwords == 40u || halfwords == 64u || halfwords == 96u) ? halfwords : 0u;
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
  uint32_t rows;      // number of token rows to decode
  uint32_t hidden;    // logical hidden dimension (<= groups * 256)
  uint32_t groups;    // ceil(hidden / 256)
  uint32_t k_bits;    // bits per embedding weight (1..8)
  uint32_t row_words; // uint16 words per stored row = groups * (1 + 16 * k_bits)
};
static_assert(sizeof(Exl3EmbedParams) == 20, "EXL3 embedding parameters are 20 bytes on both sides");

struct Exl3LinearParams {
  uint32_t rows;          // live rows
  uint32_t input_size;    // K (multiple of 128)
  uint32_t output_size;   // segment N (multiple of 128)
  uint32_t out_stride;    // destination row stride (>= col_offset + output_size)
  uint32_t col_offset;    // first destination column
  uint32_t n_halfwords;   // EXL3 rate n (even in [16, 128])
  uint32_t splits;        // K partitions (>= 1)
  uint32_t epilogue;      // Exl3Epilogue
};
static_assert(sizeof(Exl3LinearParams) == 32, "EXL3 linear parameters are 32 bytes on both sides");

struct Exl3MoeRotateParams {
  uint32_t width;          // hidden K (multiple of 128)
  uint32_t routes_per_row;
  uint32_t floor_slots;
  uint32_t chunk_slots;
  uint32_t tiles;          // MOE_TILES_*
  uint32_t down_splits;    // > 1: zero split-K down counters past MoeTileCount
};
static_assert(sizeof(Exl3MoeRotateParams) == 24, "EXL3 MoE rotation parameters are 24 bytes on both sides");

struct Exl3MoePassParams {
  uint32_t input_size;   // K (multiple of 128)
  uint32_t output_size;  // N per expert (multiple of 128)
  uint32_t n_halfwords;  // EXL3 rate n (even in [16, 128])
  uint32_t floor_slots;
  uint32_t chunk_slots;
  uint32_t tiles;        // MOE_TILES_*
  uint32_t splits;       // K partitions (>= 1; > 1 only on down split pass)
  uint32_t routes;       // total route rows (stride between split planes in partials)
};
static_assert(sizeof(Exl3MoePassParams) == 32, "EXL3 MoE pass parameters are 32 bytes on both sides");
