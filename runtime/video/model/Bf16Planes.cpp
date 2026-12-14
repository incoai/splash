#include "video/model/Bf16Planes.hpp"

#include <algorithm>
#include <arm_neon.h>

namespace splash::video::model::bf16planes {

Table tableOf(const uint8_t exponents[15]) {
  Table t{};
  for (int code = 0; code < 15; ++code) {
    t.high[code] = static_cast<uint8_t>(exponents[code] >> 1);
    t.low[code] = static_cast<uint8_t>((exponents[code] & 1) << 7);
  }
  return t;
}

namespace {

// 16 weights: 16 bytes of L, 8 of C, 32 out.
inline void decode16(const uint8_t *l8, const uint8_t *c8, uint8x16_t high, uint8x16_t low, uint16_t *out) {
  const uint8x16_t l = vld1q_u8(l8);
  const uint8x8_t c = vld1_u8(c8);
  const uint8x8_t even = vand_u8(c, vdup_n_u8(15)), odd = vshr_n_u8(c, 4);
  const uint8x16_t code = vcombine_u8(vzip1_u8(even, odd), vzip2_u8(even, odd));
  uint8x16x2_t bytes;
  bytes.val[0] = vorrq_u8(vandq_u8(l, vdupq_n_u8(0x7F)), vqtbl1q_u8(low, code));   // exponent bit 0 | mantissa
  bytes.val[1] = vorrq_u8(vandq_u8(l, vdupq_n_u8(0x80)), vqtbl1q_u8(high, code));  // sign | exponent bits 7..1
  vst2q_u8(reinterpret_cast<uint8_t *>(out), bytes);
}

} // namespace

void decode(const uint8_t *planeL, const uint8_t *planeC, const Table &table, size_t first, size_t count,
            uint16_t *out) {
  const uint8x16_t high = vld1q_u8(table.high), low = vld1q_u8(table.low);
  const uint8_t *l = planeL + first, *c = planeC + first / 2;
  size_t i = 0;
  for (; i + 64 <= count; i += 64) {
    decode16(l + i, c + i / 2, high, low, out + i);
    decode16(l + i + 16, c + i / 2 + 8, high, low, out + i + 16);
    decode16(l + i + 32, c + i / 2 + 16, high, low, out + i + 32);
    decode16(l + i + 48, c + i / 2 + 24, high, low, out + i + 48);
  }
  for (; i + 16 <= count; i += 16) decode16(l + i, c + i / 2, high, low, out + i);
  for (; i < count; ++i) {
    const uint8_t code = (c[i / 2] >> (4 * (i & 1))) & 15;
    out[i] = static_cast<uint16_t>((l[i] & 0x80) << 8 | table.high[code] << 8 | table.low[code] | (l[i] & 0x7F));
  }
}

void patch(const uint32_t *index, const uint8_t *exponent, size_t patches, size_t first, size_t count, uint16_t *out) {
  const uint32_t *end = index + patches;
  for (const uint32_t *p = std::lower_bound(index, end, first); p != end && *p < first + count; ++p)
    out[*p - first] |= static_cast<uint16_t>(exponent[p - index] << 7);
}

} // namespace splash::video::model::bf16planes
