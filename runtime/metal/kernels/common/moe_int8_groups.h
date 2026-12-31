#pragma once
// Expert tiles of rows in a byte each, over weights with a scale for each 32 inputs: their grids' signed magnitudes are
// whole bytes, and a group's int32 sums are scaled and added in fp32 before the next group's product.
#include "metal/kernels/common/moe_int8_blocks.h"

// A grid's magnitudes, the second and third of each four changed over as in the rows (moe_int8_position).
template <uint Words> struct MoeGridWords { uint words[Words]; };
template <class Entry, uint Entries>
constexpr MoeGridWords<Entries * sizeof(Entry) / 4> moe_grid_words(constant const Entry (&grid)[Entries]) {
  MoeGridWords<Entries * sizeof(Entry) / 4> w{};
  for (uint i = 0; i < Entries * sizeof(Entry); ++i)
    w.words[i / 4] |= (quant_grid_word(grid, i / 4) >> (8 * (i % 4)) & 0xFF) << (8 * moe_int8_position(i % 4));
  return w;
}
constant constexpr auto kMoeIQ3SWords = moe_grid_words(kIQ3SGrid);
constant constexpr auto kMoeIQ3XXSWords = moe_grid_words(kIQ3XXSGrid);
constant constexpr auto kMoeIQ2XXSWords = moe_grid_words(kIQ2XXSGrid);
// The words at `at`, their bytes negated where `negative`'s are 1. No magnitude is 0, so none carries.
template <class Words> inline uint2 moe_signed_words(constant const Words &grid, uint2 at, uint2 negative) {
  return (uint2(grid.words[at.x], grid.words[at.y]) ^ ((negative << 8) - negative)) + negative;
}
// Of chunk c, by its group's sign word.
inline uint2 moe_xxs_chunk_negative(uint word, ushort c) {
  const uint signs = quant_xxs_signs(word) >> (4 * (c % 2) + c / 2);
  return uint2(signs, signs >> 2) & 0x01010101u;
}

// Chunk c of a column's group, elements 4 c to 4 c + 3 and 16 + 4 c to 16 + 4 c + 3: load() takes the fewest bytes that
// hold it, codes() are its weights over the group's scale, a word each four, and scale() that scale over the block's d.
template <class F> struct MoeGroupWeights;
template <> struct MoeGroupWeights<FmtIQ3S> {
  struct Load { ushort grid, signs, high; };   // as uint3 they held twice the registers
  static Load load(device uchar *p0, device uchar *p1, ushort c) {
    return {((device ushort *)p0)[c], p0[8 + c], ushort(*p1)};
  }
  static uint2 codes(Load q, ushort c) {
    const uint ninth = q.high >> (2 * c);
    return moe_signed_words(kMoeIQ3SWords, uint2((q.grid & 0xFF) | (ninth & 1) << 8, q.grid >> 8 | (ninth & 2) << 7),
                            (uint2(q.signs, q.signs >> 4) & 0xF) * 0x00208041u & 0x01010101u);
  }
};
template <> struct MoeGroupWeights<FmtIQ3XXS> {
  typedef uint2 Load;
  static Load load(device uchar *p0, device uchar *, ushort c) {
    return uint2(((device ushort *)p0)[c], ((device uint *)p0)[2]);
  }
  static uint2 codes(Load q, ushort c) {
    return moe_signed_words(kMoeIQ3XXSWords, uint2(q.x & 0xFF, q.x >> 8), moe_xxs_chunk_negative(q.y, c));
  }
  static float scale(Load q) { return 0.25f * float(1 + 2 * (q.y & 0xF)); }
};
template <> struct MoeGroupWeights<FmtIQ2XXS> {
  typedef uint2 Load;
  static Load load(device uchar *p0, device uchar *, ushort c) {
    return uint2(((device ushort *)p0)[c / 2], ((device uint *)p0)[1]);
  }
  static uint2 codes(Load q, ushort c) {
    return moe_signed_words(kMoeIQ2XXSWords, 2 * uint2(q.x & 0xFF, q.x >> 8) + c % 2, moe_xxs_chunk_negative(q.y, c));
  }
  static float scale(Load q) { return 0.125f * float(1 + 2 * (q.y & 0xF)); }
};

// Sums 32 columns over all of K for 16 Runs rows: sums[c][j] of column y + 8 c and rows x + 16 j to x + 16 j + 3.
// `table` holds K / MOE_INT8_BLOCK + 2 rows of 32 words, `stride` apart: floats by which each row's sums change into a
// block's unit, its scale, and out of the last one's; then, as a uint, the row's place among the codes, in uint2.
// The left operand holds the weights, so that a lane has its four columns' scales beside their codes: with the rows
// there it needed other lanes', and a shuffle takes as long as ten other instructions.
template <class F, class Rows, ushort Runs>
inline void moe_int8_group_sums(device const char *codes, uint input_size, MoeGgufSegment s, uint column0, ushort lane,
                                threadgroup const float *table, uint stride, thread float4 (&sums)[4][Runs]) {
  using namespace mpp::tensor_ops;
  using W = MoeGroupWeights<F>;
  constexpr uint BlockGroups = MOE_INT8_BLOCK / 32;
  constexpr auto descriptor = matmul2d_descriptor(kMoeBlockColumns, 16 * Runs, 32, false, true);
  matmul2d<descriptor, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto right = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto total = op.template get_destination_cooperative_tensor<decltype(left), decltype(right), int32_t>();
  const uint groups = input_size / 32, blocks = groups / BlockGroups;
  const ushort2 coord = MatmulLaneQuads::at(lane);
  const ushort chunk = coord.x / 4;
  device uchar *w0 = s.w0 + quant_tile_index(column0 + coord.y, 0, groups) * F::P0,
               *w1 = s.w1 + quant_tile_index(column0 + coord.y, 0, groups) * F::P1,
               *metas = s.meta + quant_tile_index(column0 + coord.y, 0, groups / F::MetaGroups) * F::MetaBytes;
  // As operands a lane has rows y + 8 j.
  device const uint2 *words = reinterpret_cast<device const uint2 *>(codes) + chunk;
  threadgroup const uint *places = reinterpret_cast<threadgroup const uint *>(table + (blocks + 1) * stride) + coord.y;
  const uint4 at(places[0], places[8], places[16], places[24]);
  struct Weights { typename W::Load c0, c1, c2, c3; };
  struct Codes { uint2 r0, r1, r2, r3; };
  const auto load_weights = [&](uint group) __attribute__((always_inline)) {
    device uchar *p0 = w0 + ulong(group) * QUANT_TILE_ROWS * F::P0, *p1 = w1 + ulong(group) * QUANT_TILE_ROWS * F::P1;
    return Weights{W::load(p0, p1, chunk), W::load(p0 + 8 * F::P0, p1 + 8 * F::P1, chunk),
                   W::load(p0 + 16 * F::P0, p1 + 16 * F::P1, chunk), W::load(p0 + 24 * F::P0, p1 + 24 * F::P1, chunk)};
  };
  const auto load_codes = [&](uint group) __attribute__((always_inline)) {
    Codes r{words[at.x + 4 * group], words[at.y + 4 * group], 0, 0};
    if constexpr (Runs == 2) r.r2 = words[at.z + 4 * group], r.r3 = words[at.w + 4 * group];
    return r;
  };
  const auto change_unit = [&](uint block) __attribute__((always_inline)) {
#pragma unroll
    for (ushort j = 0; j < Runs; ++j) {
      const float4 by = *reinterpret_cast<threadgroup const float4 *>(table + block * stride + coord.x + 16 * j);
#pragma unroll
      for (ushort c = 0; c < 4; ++c) sums[c][j] *= by;
    }
  };
#pragma unroll
  for (ushort c = 0; c < 4; ++c)
#pragma unroll
    for (ushort j = 0; j < Runs; ++j) sums[c][j] = 0.0f;
  Weights next_weights = load_weights(0);
  Codes next_codes = load_codes(0);
#pragma clang loop unroll(disable)
  for (uint block = 0; block < blocks; ++block) {
    change_unit(block);
    float4 d;
#pragma unroll
    for (ushort c = 0; c < 4; ++c)
      d[c] = float(*((device half *)(metas + (block * QUANT_TILE_ROWS + 8 * c) * F::MetaBytes)));
    float4 lack = 0;   // the lane's part of what 128 on every input adds to a column, over 2^31
#pragma clang loop unroll(disable)
    for (uint i = 0; i < BlockGroups; ++i) {
      const Weights w = next_weights;
      const Codes a = next_codes;
      const uint2 q[4] = {W::codes(w.c0, chunk), W::codes(w.c1, chunk), W::codes(w.c2, chunk), W::codes(w.c3, chunk)};
      float4 scale;
      if constexpr (is_same_v<F, FmtIQ3S>) {
#pragma unroll
        for (ushort c = 0; c < 4; ++c) {
          device uchar *m = metas + (block * QUANT_TILE_ROWS + 8 * c) * F::MetaBytes;
          const uint nibble = (uint(m[2 + i / 2]) >> (4 * (i & 1))) & 15;
          scale[c] = d[c] * float(1 + 2 * nibble);
        }
      } else {
        scale = d * float4(W::scale(w.c0), W::scale(w.c1), W::scale(w.c2), W::scale(w.c3));
      }
      const uint next = min(block * BlockGroups + i + 1, groups - 1);
      next_weights = load_weights(next);
      next_codes = load_codes(next);
      // A product takes both operands signed or neither, so unsigned rows enter less 128.
      if constexpr (Rows::Top != 0)
#pragma unroll
        for (ushort c = 0; c < 4; ++c) {
          const uint2 more = q[c] ^ 0x80808080u;
          const uint two = more.x + more.y - 0x80808080u;   // two codes and 128 a byte
          const float2 part = quant_low_bits((two & 0x00FF00FFu) + (two >> 8 & 0x00FF00FFu));
          lack[c] = fma(part.x + part.y - 0x1p-15f, scale[c], lack[c]);
        }
#pragma unroll
      for (ushort t = 0; t < 2; ++t) {
#pragma unroll
        for (ushort c = 0; c < 4; ++c) int8_put(left, 4 * (4 * (c / 2) + 2 * t + c % 2), q[c][t]);
        int8_put(right, 8 * Runs * t, a.r0[t] ^ Rows::Top), int8_put(right, 8 * Runs * t + 4, a.r1[t] ^ Rows::Top);
        if constexpr (Runs == 2)
          int8_put(right, 16 * t + 8, a.r2[t] ^ Rows::Top), int8_put(right, 16 * t + 12, a.r3[t] ^ Rows::Top);
      }
      op.run(left, right, total);
#pragma unroll
      for (ushort c = 0; c < 4; ++c)
#pragma unroll
        for (ushort j = 0; j < Runs; ++j) {
          const ushort e = 8 * Runs * (c / 2) + 8 * j + 4 * (c % 2);
          sums[c][j] = fma(float4(int4(total[e], total[e + 1], total[e + 2], total[e + 3])), scale[c], sums[c][j]);
        }
    }
    if constexpr (Rows::Top != 0) {
      lack += simd_shuffle_xor(lack, 1);   // over the lanes of the same columns
      lack += simd_shuffle_xor(lack, 8);
#pragma unroll
      for (ushort c = 0; c < 4; ++c)
#pragma unroll
        for (ushort j = 0; j < Runs; ++j) sums[c][j] += lack[c] * 0x1p31f;
    }
  }
  change_unit(blocks);
}

// Calls fn(row, column, sum) for the tile's live rows and 32 columns; row_at(row) is a tile row's place among the
// coded ones, `table` the simdgroup's own (moe_int8_group_sums).
template <class F, class Rows, class RowAt, class Fn>
inline void moe_int8_group_tile(device const char *codes, device const MoeInt8Block *scales, uint input_size, uint rows,
                                MoeGgufSegment s, uint column0, ushort lane, threadgroup float *table, uint stride,
                                RowAt row_at, Fn fn) {
  const uint own = row_at(min(uint(lane), rows - 1)), blocks = input_size / MOE_INT8_BLOCK;
  float before = 1.0f;
  for (uint block = 0; block <= blocks; ++block) {
    // Any scale but 0 serves a block of zeros; a NaN's block is not finite and stays so.
    const float scale = block < blocks ? scales[own * blocks + block].scale : 1.0f, unit = scale == 0.0f ? 1.0f : scale;
    table[block * stride + lane] = before / unit;
    before = unit;
  }
  reinterpret_cast<threadgroup uint *>(table + (blocks + 1) * stride)[lane] = own * (input_size / 8);
  simdgroup_barrier(mem_flags::mem_threadgroup);
  const auto run = [&](auto runs) __attribute__((always_inline)) {
    constexpr ushort Runs = decltype(runs)::value;
    float4 sums[4][Runs];
    moe_int8_group_sums<F, Rows, Runs>(codes, input_size, s, column0, lane, table, stride, sums);
    const ushort2 coord = MatmulLaneQuads::at(lane);
    simdgroup_barrier(mem_flags::mem_threadgroup);   // fn may write where the table lies
    // A loop an index: with one over all elements the sums stay in memory, a sixth more time.
#pragma unroll
    for (ushort j = 0; j < Runs; ++j)
#pragma unroll
      for (ushort i = 0; i < 4; ++i)
        if (const uint row = coord.x + 16 * j + i; row < rows)
#pragma unroll
          for (ushort c = 0; c < 4; ++c) fn(row, uint(coord.y + 8 * c), sums[c][j][i]);
  };
  if (rows <= 16) run(integral_constant<ushort, 1>());
  else run(integral_constant<ushort, 2>());
}
