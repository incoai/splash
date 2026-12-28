#pragma once
// Expert tiles of rows and weights in a byte each, with one scale for MOE_INT8_BLOCK inputs: a weight and its group's
// scale make a whole byte (QUANT_MOE_INT8_BLOCK_FORMATS), so the int32 sums become floats once a block.
#include "metal/abi/MoE.h"
#include "metal/kernels/common/int8_activations.h"
#include "metal/kernels/common/matmul_lanes.h"
#include "metal/kernels/common/moe_expert_slab.h"
#include "metal/kernels/common/quant_formats.h"

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

constant constexpr ushort kMoeBlockColumns = 32, kMoeBlockElements = 16, kMoeBlockRuns = MOE_INT8_BLOCK / MOE_INT8_RUN;

// The rows' codes, and the weights' beside them, as a product takes the two alike: of either sign, or from 0 on where no
// input is negative, which halves their step. A weight's code c stands for c + 1/2, so that the opposite weight's is ~c;
// the unsigned ones are 128 more.
struct MoeSignedRows {
  typedef int8_t Code;
  static constexpr constant uint Top = 0;
  static constexpr constant float Most = 127.0f, WeightAtZero = 0.5f;
};
struct MoeUnsignedRows {
  typedef uint8_t Code;
  static constexpr constant uint Top = 0x80808080u;
  static constexpr constant float Most = 255.0f, WeightAtZero = -127.5f;
};
// A simdgroup codes a row's block at `codes`, each input at its place (moe_int8_position): values[i] is a lane's four
// from 4 * (lane + 32 * i) on.
constant constexpr ushort kMoeBlockWords = MOE_INT8_BLOCK / 128;
template <class Rows>
inline MoeInt8Block moe_int8_code_block(thread const float4 (&values)[kMoeBlockWords], device char *codes,
                                        ushort lane) {
  float4 most = 0.0f;
#pragma unroll
  for (ushort i = 0; i < kMoeBlockWords; ++i) most = max(most, fabs(values[i]));
  const Int8Block block =
      int8_activation_block(simd_max(max(max(most.x, most.y), max(most.z, most.w))), Rows::Most);
  float sum = 0.0f;
#pragma unroll
  for (ushort i = 0; i < kMoeBlockWords; ++i) {
    const uint k = 4 * (lane + 32 * i);
    const float4 q = rint(values[i] * block.inverse);
    *reinterpret_cast<device uint *>(codes + k / MOE_INT8_RUN * MOE_INT8_RUN + moe_int8_position(k % MOE_INT8_RUN)) =
        as_type<uint>(vec<typename Rows::Code, 4>(q.xzyw));
    sum += q.x + q.y + q.z + q.w;
  }
  return {block.scale, block.scale * Rows::WeightAtZero * simd_sum(sum)};
}

// Stores a block of a row's activations, the four from 4 * q on being four_at(q), at row `row` of the intermediate:
// coded for an int8 down pass, or as bf16.
template <class FourAt>
inline void moe_store_block(FourAt four_at, constant MoeInt8UpParams &p, device char *output, uint row, uint block,
                            ushort lane) {
  float4 v[kMoeBlockWords];
#pragma unroll
  for (ushort i = 0; i < kMoeBlockWords; ++i) v[i] = four_at(ushort(lane + 32 * i));
  const uint width = p.up.up.output_size, first = block * MOE_INT8_BLOCK;
  if (p.coded) {
    const MoeInt8Block own = moe_int8_code_block<MoeUnsignedRows>(v, output + ulong(row) * width + first, lane);
    if (lane == 0)
      reinterpret_cast<device MoeInt8Block *>(output + ulong(p.routes) * width)
          [ulong(row) * (width / MOE_INT8_BLOCK) + block] = own;
    return;
  }
  device bfloat4 *out = reinterpret_cast<device bfloat4 *>(output) + (ulong(row) * width + first) / 4 + lane;
#pragma unroll
  for (ushort i = 0; i < kMoeBlockWords; ++i) out[32 * i] = bfloat4(v[i]);
}

// An entry of kIQ1SGrid, whose values 0 to 2 stand for 8 (value - 1) -+ 1, times m = 2 s + 1 with s up to 7. Both
// factors are odd and their product at most 135, so half of it is c + 1/2 for a whole code c, step * value + base less
// 128: these weights are exact. steps[negative][s]: the step, and the base in every byte.
struct MoeIQ1Steps { uint2 steps[2][8]; };
constexpr MoeIQ1Steps moe_iq1_steps() {
  MoeIQ1Steps steps{};
  for (int s = 0; s < 8; ++s)
    for (int sign = 1; sign >= -1; sign -= 2) {
      const int m = 2 * s + 1, step = 4 * m;
      steps.steps[sign < 0][s] = uint2(step, uint(128 - step + (sign * m - 1) / 2) * 0x01010101u);
    }
  return steps;
}
constant constexpr auto kMoeIQ1Steps = moe_iq1_steps();
// An entry's values a byte each, of inputs 0 to 3 and of 4 to 7, at their places among the rows' (moe_int8_position).
struct MoeIQ1Values { uint2 words[2048]; };
constexpr MoeIQ1Values moe_iq1_values() {
  MoeIQ1Values values{};
  for (uint entry = 0; entry < 2048; ++entry) {
    uint four[2] = {};
    for (uint k = 0; k < 8; ++k)
      four[k / 4] |= (kIQ1SGrid[entry] >> (8 * (k % 4) + 4 * (k / 4)) & 0xF) << (8 * moe_int8_position(k % 4));
    values.words[entry] = uint2(four[0], four[1]);
  }
  return values;
}
constant constexpr auto kMoeIQ1Values = moe_iq1_values();
template <class Rows> inline uint2 moe_iq1_codes(uint entry, bool negative, uint scale) {
  const uint2 s = kMoeIQ1Steps.steps[negative][scale];
  return (kMoeIQ1Values.words[entry] * s.x + s.y) ^ (Rows::Top ^ 0x80808080u);
}

// The 16 inputs of a column's group that a lane multiplies, half h: word a of codes(q, h, b) holds those from element
// 8 h + 4 a + 16 b on, a code c standing for c + Rows::WeightAtZero quarters of the column's d. load() takes the
// group's planes, each read at once, and its meta with its place there.
template <class F> struct MoeInt8Weights;
template <> struct MoeInt8Weights<FmtIQ1S> {
  typedef uint2 Load;
  static Load load(device uchar *p0, device uchar *p1, device uchar *, ushort, ushort h) {
    return uint2(*((device uint *)p0) >> (8 * h), *((device ushort *)p1));
  }
  template <class Rows> static uint2 codes(Load q, ushort h, ushort b) {
    const uint entry = (q.x >> (16 * b) & 0xFF) | (q.y >> (3 * h + 6 * b) & 7) << 8;
    return moe_iq1_codes<Rows>(entry, q.y >> 15, q.y >> 12 & 7);
  }
};
template <> struct MoeInt8Weights<FmtIQ1M> {
  typedef uint3 Load;
  static Load load(device uchar *p0, device uchar *p1, device uchar *m, ushort group, ushort h) {
    return uint3(*((device uint *)p0) >> (8 * h), *((device ushort *)p1) >> (4 * h),
                 ((device ushort *)m)[group / 2] >> (6 * (group % 2)));
  }
  template <class Rows> static uint2 codes(Load q, ushort, ushort b) {
    const uint high = q.y >> (8 * b), entry = (q.x >> (16 * b) & 0xFF) | (high & 7) << 8;
    return moe_iq1_codes<Rows>(entry, high & 8, q.z >> (3 * b) & 7);
  }
};
// What a code stands for in four columns side by side, whose metas start at m.
template <class F> inline float4 moe_int8_units(device uchar *m) {
  float4 d;
#pragma unroll
  for (ushort i = 0; i < 4; ++i) {
    if constexpr (F::Id == GGUF_FMT_IQ1M) {
      // From the first scale, 2 s + 1 eighths of d.
      const typename F::Meta scales = F::loadMeta(m + i * F::MetaBytes);
      d[i] = F::coef(scales, 0).s.x * 8.0f / float(2 * (scales.x & 7) + 1);
    } else {
      d[i] = float(((device half *)m)[i]);
    }
  }
  return d * 0.25f;
}

// What a lane reads of rows y and y + 8 of each fragment: their codes from places[f][i] on, their blocks from a
// sixteenth of it on. Pointers, or 64-bit places, would take registers that the tile lacks.
template <ushort Fragments> struct MoeInt8Tile {
  device const uint4 *codes;
  device const float2 *blocks;
  uint places[Fragments][2];
};
// Sums 32 columns, all of K, for the tile's fragments in one product.
template <class F, class Rows, ushort Fragments>
inline void moe_int8_block_sums(thread const MoeInt8Tile<Fragments> &x, uint input_size, MoeGgufSegment s,
                                uint column0, ushort lane, thread float (&sums)[Fragments][kMoeBlockElements]) {
  using namespace mpp::tensor_ops;
  using W = MoeInt8Weights<F>;
  using Code = typename Rows::Code;
  static_assert(F::MetaGroups * 32 % MOE_INT8_BLOCK == 0, "a block takes one unit");
  constexpr ushort TileRows = Fragments * GGUF_FRAGMENT_ROWS, Depth = MOE_INT8_RUN / 2;
  constexpr auto add = matmul2d_descriptor(TileRows, kMoeBlockColumns, Depth, false, true, false,
                                           matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto set = matmul2d_descriptor(TileRows, kMoeBlockColumns, Depth, false, true, false,
                                           matmul2d_descriptor::mode::multiply);
  matmul2d<add, execution_simdgroup> op_add;
  matmul2d<set, execution_simdgroup> op_set;
  auto left = op_add.template get_left_input_cooperative_tensor<Code, Code, int32_t>();
  auto right = op_add.template get_right_input_cooperative_tensor<Code, Code, int32_t>();
  auto total = op_add.template get_destination_cooperative_tensor<decltype(left), decltype(right), int32_t>();
  const ushort2 coord = MatmulLaneQuads::at(lane);
  const ushort h = coord.x / 4 % 2;
  const uint groups = input_size / 32;
  const ulong record = quant_tile_index(column0 + coord.y, coord.x / 8, groups);
  device uchar *w0 = s.w0 + record * F::P0, *w1 = s.w1 + record * F::P1;
  device uchar *metas = s.meta + quant_tile_index(column0, 0, groups / F::MetaGroups) * F::MetaBytes;
  // Column `column`'s for the 32-group `group`.
  const auto meta = [&](uint group, uint column) __attribute__((always_inline)) {
    return metas + (group / F::MetaGroups * QUANT_TILE_ROWS + column) * F::MetaBytes;
  };
  // Named, as an array of columns would stay in memory.
  struct Weights { typename W::Load c0, c1, c2, c3; };
  struct Codes { uint4 rows[Fragments][2]; };
  const auto load_weights = [&](uint run) __attribute__((always_inline)) {
    const auto column = [&](uint j) __attribute__((always_inline)) {
      const uint group = 2 * run + coord.x / 8, at = run * 2 * QUANT_TILE_ROWS + 8 * j;
      return W::load(w0 + at * F::P0, w1 + at * F::P1, meta(group, coord.y + 8 * j), group % F::MetaGroups, h);
    };
    return Weights{column(0), column(1), column(2), column(3)};
  };
  const auto load_codes = [&](uint run) __attribute__((always_inline)) {
    Codes r;
#pragma unroll
    for (ushort i = 0; i < 2 * Fragments; ++i) r.rows[i / 2][i % 2] = x.codes[x.places[i / 2][i % 2] + run * 4];
    return r;
  };
#pragma unroll
  for (ushort e = 0; e < Fragments * kMoeBlockElements; ++e) sums[e / kMoeBlockElements][e % kMoeBlockElements] = 0;
  // A run's operands load beside the products of the one before, the rows' beside the first and the weights' beside the
  // second, and the second half's codes are looked up beside the first's: free registers are what the tile's speed hangs
  // on.
  const uint runs = input_size / MOE_INT8_RUN;
  Weights next_weights = load_weights(0);
  Codes next_codes = load_codes(0);
#pragma clang loop unroll(disable)
  for (uint block = 0; block < runs / kMoeBlockRuns; ++block) {
#pragma clang loop unroll(disable)
    for (uint i = 0; i < kMoeBlockRuns; ++i) {
      const Weights w = next_weights;
      const Codes a = next_codes;
      const uint next = min(block * kMoeBlockRuns + i + 1, runs - 1);
#pragma unroll
      for (ushort b = 0; b < 2; ++b) {
        const uint2 q[4] = {W::template codes<Rows>(w.c0, h, b), W::template codes<Rows>(w.c1, h, b),
                            W::template codes<Rows>(w.c2, h, b), W::template codes<Rows>(w.c3, h, b)};
        if (b == 0) next_codes = load_codes(next); else next_weights = load_weights(next);
#pragma unroll
        for (ushort k = 0; k < 8; ++k) int8_put(right, 4 * k, q[k % 4][k / 4]);
#pragma unroll
        for (ushort k = 0; k < 4 * Fragments; ++k) int8_put(left, 4 * k, a.rows[k / 4][k % 2][b + k / 2 % 2 * 2]);
        if (b == 0 && i == 0) op_set.run(left, right, total); else op_add.run(left, right, total);
      }
    }
    const uint group = block * (MOE_INT8_BLOCK / 32);
    const float4 u0 = moe_int8_units<F>(meta(group, coord.x)), u1 = moe_int8_units<F>(meta(group, coord.x + 16));
#pragma unroll
    for (ushort f = 0; f < Fragments; ++f) {
      const float4 rows(x.blocks[x.places[f][0] / 16 + block], x.blocks[x.places[f][1] / 16 + block]);
#pragma unroll
      for (ushort e = 0; e < kMoeBlockElements; ++e) {
        const float2 row = e / 4 % 2 ? rows.zw : rows.xy;
        const float products = fma(row.x, float(total[f * kMoeBlockElements + e]), row.y);
        sums[f][e] = fma((e / 8 ? u1 : u0)[e % 4], products, sums[f][e]);
      }
    }
  }
}
