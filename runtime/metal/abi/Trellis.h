#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

// Splash's code numbers are the word counts of the 16 x 16 tiles.
// FITQ 1.0 section 6.1 names the codes by string on disk.
enum TrellisCode : uint32_t {
  TrellisT2 = 16,
  TrellisT2p5 = 20,
  TrellisT3 = 24,
  TrellisT3p5 = 28,
  TrellisT4 = 32,
  TrellisT5 = 40,
  TrellisT6 = 48,
};

inline constexpr uint32_t trellis_words(uint32_t code) {
  switch (code) {
  case TrellisT2:
  case TrellisT2p5:
  case TrellisT3:
  case TrellisT3p5:
  case TrellisT4:
  case TrellisT5:
  case TrellisT6:
    return code;
  default:
    return 0;
  }
}

// A resident mixed-code expert stack begins with one entry per slot in its tile plane.
// Offsets are in words from the start of that plane and align the tile data to 16 bytes.
struct TrellisExpertSlot {
  uint32_t wordOffset;
  uint32_t code;
};
static_assert(sizeof(TrellisExpertSlot) == 8, "Trellis expert slots are 8 bytes on both sides");

inline constexpr uint64_t trellis_expert_table_bytes(uint32_t experts) {
  return (uint64_t{experts} * sizeof(TrellisExpertSlot) + 15) & ~uint64_t{15};
}

// A 64-input matrix step reads the same word of four adjacent 16x16
// tiles. Store those words together: K is a multiple of 64.
#define TRELLIS_TILE_STRIDE 4u

// oQh through the GGUF tiles (ops::Linear): the input rotation is an
// InputRotation whose signs are the segment's first input_size / 32 sign
// words, over blocks of the largest power of two dividing K (at most
// TRELLIS_ROTATION_MAX); the output transform, H128 and the output signs,
// runs over each TRELLIS_OUTPUT_BLOCK columns once all K partitions are in.
#define TRELLIS_ROTATION_MAX 4096u
#define TRELLIS_ROTATION_MIN 64u
// The threads of a rotation threadgroup of a block of `block` inputs
// (trellis_rotate_block, kernels/common/trellis_tile.h): two values a thread,
// from one simdgroup to 256 threads.
inline constexpr uint32_t trellis_rotation_threads(uint32_t block) {
  return block / 2 > 256u ? 256u : block / 2;
}
// Whether the rotation kernels take blocks of `block` inputs: a power of two
// from TRELLIS_ROTATION_MIN to TRELLIS_ROTATION_MAX.
inline constexpr bool trellis_rotation_block(uint32_t block) {
  return block >= TRELLIS_ROTATION_MIN && block <= TRELLIS_ROTATION_MAX && (block & (block - 1)) == 0;
}
#define TRELLIS_OUTPUT_BLOCK 128u
// The matrix tile's oQh threadgroup (gguf_matrix_trellis_*): one output block,
// a 16-column strip per simdgroup and trellis_tile_parts simdgroups along K of
// each strip: two, or one where the strips stage their weights in threadgroup
// memory (the `s` instances, gguf_matrix::TrellisShared).
#define TRELLIS_TILE_STRIPS (TRELLIS_OUTPUT_BLOCK / 16u)
inline constexpr uint32_t trellis_tile_parts(bool staged) { return staged ? 1u : 2u; }
// The rows of the last of a tile's fragments, of 16 rows each, where its strips
// stage their weights and no more are left: on Apple9's shader cores, which
// alone run such tiles, a matmul of 8 rows takes half the time of one of 16. No
// other fragment holds 8: a projection of 16 rows took 7% longer in two of them
// (10-core M4).
#define TRELLIS_LAST_ROWS 8u
inline constexpr uint32_t trellis_tile_threads(bool staged) { return TRELLIS_TILE_STRIPS * trellis_tile_parts(staged) * 32u; }
// The prefill tile's (gguf_prefill_trellis_*): one output block of a
// TRELLIS_PREFILL_ROWS-row tile, two strips per simdgroup, each staging its
// strips' weights for every row of the tile.
#define TRELLIS_PREFILL_ROWS 64u
#define TRELLIS_PREFILL_SIMDGROUPS 4u
#define TRELLIS_PREFILL_THREADS (TRELLIS_PREFILL_SIMDGROUPS * 32u)

// gguf_rotate_bits_b<block>: H (D x) / sqrt(block) of each block of a row,
// rounded once to bf16, and the sum of each (row, block)'s bf16 values,
// float sums[row][width / block] at sums_offset bytes from the rotated rows.
struct TrellisRotationParams {
  uint32_t width;
  uint32_t sums_offset;
  // An fp32 destination's (gguf_rotate_bits_f32_*): bytes from the rows to
  // their low parts, the rotated values less their bf16 rows; 0 otherwise.
  uint32_t low_offset;
};
static_assert(sizeof(TrellisRotationParams) == 12, "trellis rotation parameters are 12 bytes on both sides");

// The matrix and prefill tiles' oQh projection (gguf_matrix_trellis_*,
// gguf_prefill_trellis_*): its segments in one dispatch as
// GgufColumnFusedParams' (kernels/common/gguf_segments.h), a TrellisCode in
// place of each GGUF format, and the input rotation's block and block sums
// (TrellisRotationParams).
struct GgufTrellisParams {
  uint32_t rows;        // live rows
  uint32_t input_size;  // K
  uint32_t out_stride;  // columns of a destination row
  uint32_t cols[3];     // columns per segment, whole output blocks; 0 past the last
  uint32_t code[3];     // TrellisCode per segment
  uint32_t offset[3];   // first destination column per segment
  uint32_t splits;      // K partitions (the matrix tile's grid.y; 1 on the prefill tile)
  uint32_t block;       // the input rotation's block
  uint32_t sums_offset; // bytes from the rotated rows to their block sums
  uint32_t low_offset;  // an fp32 destination's: bytes from the rotated rows to their low parts
};
static_assert(sizeof(GgufTrellisParams) == 64, "GGUF trellis parameters are 64 bytes on both sides");
