#pragma once

// Decode of the lossless 12-bit storage of bf16 weights (1.5 bytes per weight). Per tensor:
//   table  : its 15 most frequent exponents (code 0..14); code 15 is "not in the table"
//   plane L: 1 byte per weight, sign (bit 7) | mantissa (bits 6..0)
//   plane C: 4 bits per weight, the exponent code; two weights per byte, weight 2 k in the low nibble
//   patches: for each weight of code 15, its index (uint32, ascending) and its exponent (uint8)
// bf16 = (L & 0x80) << 8 | table[C] << 7 | (L & 0x7F), a code-15 weight's exponent from its patch. The decoded
// uint16 equal the original bf16 bit for bit.
#include <cstddef>
#include <cstdint>

namespace splash::video::model::bf16planes {

// The table as the decode reads it: per code, the bf16's high byte's exponent bits (7..1) and its low byte's
// (exponent bit 0, at bit 7); code 15 gives zeros, which its patch fills.
struct Table {
  uint8_t high[16], low[16];
};
[[nodiscard]] Table tableOf(const uint8_t exponents[15]);

// Weights [first, first + count) of a tensor into out[0, count): planeL and planeC are the tensor's planes from
// their start; first is even. Reads and writes nothing outside the range's own bytes, so a tensor decodes in pieces
// (the weight stream's) in any order. Code-15 weights are left without their exponent: patch() after it.
void decode(const uint8_t *planeL, const uint8_t *planeC, const Table &table, size_t first, size_t count,
            uint16_t *out);

// The patches that fall in [first, first + count), into the same out. index is ascending, so a piece finds its
// patches by bisection.
void patch(const uint32_t *index, const uint8_t *exponent, size_t patches, size_t first, size_t count, uint16_t *out);

} // namespace splash::video::model::bf16planes
