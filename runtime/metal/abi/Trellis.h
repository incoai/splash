#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

// The word counts of the 16 x 16 tiles; FITQ 1.0 section 6.1 names the codes on disk.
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

// The input rotation runs over blocks of the largest power of two dividing K, the output transform once all K
// partitions are in.
#define TRELLIS_ROTATION_MAX 4096u
#define TRELLIS_ROTATION_MIN 64u
// Two values a thread, from one simdgroup to 256 threads.
inline constexpr uint32_t trellis_rotation_threads(uint32_t block) {
  return block / 2 > 256u ? 256u : block / 2;
}
inline constexpr bool trellis_rotation_block(uint32_t block) {
  return block >= TRELLIS_ROTATION_MIN && block <= TRELLIS_ROTATION_MAX && (block & (block - 1)) == 0;
}
#define TRELLIS_OUTPUT_BLOCK 128u
// One output block per threadgroup, a 16-column strip per simdgroup.
#define TRELLIS_TILE_STRIPS (TRELLIS_OUTPUT_BLOCK / 16u)
inline constexpr uint32_t trellis_tile_parts(bool staged) { return staged ? 1u : 2u; }
// The rows of a tile's last fragment where no more are left; Apple9 alone runs such tiles.
#define TRELLIS_LAST_ROWS 8u
inline constexpr uint32_t trellis_tile_threads(bool staged) { return TRELLIS_TILE_STRIPS * trellis_tile_parts(staged) * 32u; }
// One output block of a tile, two strips per simdgroup.
#define TRELLIS_PREFILL_ROWS 64u
#define TRELLIS_PREFILL_SIMDGROUPS 4u
#define TRELLIS_PREFILL_THREADS (TRELLIS_PREFILL_SIMDGROUPS * 32u)

// H (D x) / sqrt(block) per block as bf16, and float sums[row][width / block] of those bf16 values
// at sums_offset bytes from the rotated rows.
struct TrellisRotationParams {
  uint32_t width;
  uint32_t sums_offset;
  // Bytes from the rows to their low parts, the fp32 values less their bf16; 0 without them.
  uint32_t low_offset;
};
static_assert(sizeof(TrellisRotationParams) == 12, "trellis rotation parameters are 12 bytes on both sides");

// As GgufColumnFusedParams (kernels/common/gguf_segments.h), with a TrellisCode for each format.
struct GgufTrellisParams {
  uint32_t rows;        // live rows
  uint32_t input_size;  // K
  uint32_t out_stride;  // columns of a destination row
  uint32_t cols[3];     // whole output blocks; 0 past the last
  uint32_t code[3];     // TrellisCode per segment
  uint32_t offset[3];   // first destination column per segment
  uint32_t splits;      // K partitions
  uint32_t block;       // the input rotation's block
  uint32_t sums_offset; // bytes from the rotated rows to their block sums
  uint32_t low_offset;  // bytes from the rotated rows to their low parts
};
static_assert(sizeof(GgufTrellisParams) == 64, "GGUF trellis parameters are 64 bytes on both sides");
