#pragma once
#include "metal/kernels/common/gguf_prefill_int8_tile.h"
#include "metal/kernels/common/moe_expert_slab.h"
#include "metal/kernels/common/quant_formats.h"

// An expert's tile of int8 rows, of `stored`: rows[i] is the one of tile row y + 8 i. The scales' steps are those of
// LinearInput::Int8ByRow for scattered rows and of Int8 for an intermediate's, which lie in tile order.
struct MoeInt8Rows {
  device const char *codes;
  device const float2 *scales;
  uint4 rows;
  uint input_size, stored, y, row_step, group_step;
  uint quad(uint m, uint at) const {
    return *reinterpret_cast<device const uint *>(codes + (rows[(m - y) / 8] * input_size + at));
  }
  float2 scale(uint m, uint g) const { return scales[rows[(m - y) / 8] * row_step + g * group_step]; }
};

// Int8 values in the rows' order (gguf_int8_rows_position), in the even bytes; a second lookup fills the odd ones.
struct MoeInt8Pairs { uint words[kQuantPairTableEntries]; };
template <class F> constexpr MoeInt8Pairs moe_int8_pairs() {
  MoeInt8Pairs pairs{};
  for (uint i = 0; i < kQuantPairTableEntries; ++i)
    pairs.words[i] = (uint(int(F::value(i & 15))) & 0xFF) | (uint(int(F::value(i >> 4))) & 0xFF) << 16;
  return pairs;
}
template <class F> constant constexpr MoeInt8Pairs kMoeInt8Pairs = moe_int8_pairs<F>();
template <uint Words> struct MoeInt8Grid { uint2 words[Words]; };
template <class Entry, uint Entries>
constexpr MoeInt8Grid<Entries * sizeof(Entry) / 4> moe_int8_grid(constant const Entry (&grid)[Entries]) {
  MoeInt8Grid<Entries * sizeof(Entry) / 4> spread{};
  for (uint i = 0; i < Entries * sizeof(Entry) / 4; ++i) {
    const uint word = quant_grid_word(grid, i);
    spread.words[i] = uint2((word & 0xFF) | (word & 0xFF00) << 8, (word >> 16 & 0xFF) | (word >> 24) << 16);
  }
  return spread;
}
constant constexpr auto kMoeInt8IQ3XXS = moe_int8_grid(kIQ3XXSGrid);
constant constexpr auto kMoeInt8IQ2XXS = moe_int8_grid(kIQ2XXSGrid);

// A chunk's codes, word t for the rows' word t: elements 2 t, 16 + 2 t, 2 t + 1, 17 + 2 t.
template <class F> inline uint2 moe_int8_codes(device uchar *p0, device uchar *p1, ushort chunk) {
  const typename F::Chunk q = F::loadChunk(p0, p1, chunk);
  if constexpr (F::Id == GGUF_FMT_Q80) {
    const uchar4 x = as_type<uchar4>(q.x), y = as_type<uchar4>(q.y);
    return uint2(as_type<uint>(uchar4(x.x, y.x, x.y, y.y)), as_type<uint>(uchar4(x.z, y.z, x.w, y.w)));
  } else if constexpr (F::Id == GGUF_FMT_Q4K) {
    return uint2(q, q >> 4) & 0x0F0F0F0Fu;
  } else if constexpr (F::Id == GGUF_FMT_Q5K) {
    const uint fifths = p1[chunk];
    return (uint2(q.x, q.x >> 4) & 0x0F0F0F0Fu) |
           (uint2((fifths & 0x33u) * 0x00880110u, (fifths & 0xCCu) * 0x00220044u) & 0x10101010u);
  } else if constexpr (F::Kind == QuantCodebook || F::Kind == QuantFP4) {
    const uchar4 p = as_type<uchar4>(F::indices(q));
    constant const uint *pairs = kMoeInt8Pairs<F>.words;
    return uint2(pairs[p.x] | pairs[p.z] << 8, pairs[p.y] | pairs[p.w] << 8);
  } else {
    static_assert(F::Id == GGUF_FMT_IQ3XXS || F::Id == GGUF_FMT_IQ2XXS, "a format of quant_moe_int8_format");
    constant const uint2 *grid = F::Id == GGUF_FMT_IQ3XXS ? kMoeInt8IQ3XXS.words : kMoeInt8IQ2XXS.words;
    const uint2 w = F::words(q), x = grid[w.x] | grid[w.y] << 8, s = uint2(q.signs, q.signs >> 8) & 0x00050005u,
                negative = (s | s << 6) & 0x01010101u;
    return (x ^ (negative << 8) - negative) + negative;   // no byte of x is 0, so none carries
  }
}

// Subtracts the mins' part: 512 inputs a bf16 product, added up in the products so that the sums are read back once.
template <ushort Fragments>
inline void moe_int8_mins(MoeInt8Rows x, device const uint4 *headers, device const bfloat4 *terms, ushort chunk,
                          thread float (&sums)[Fragments][kInt8Elements]) {
  using namespace mpp::tensor_ops;
  constexpr auto descriptor = matmul2d_descriptor(GGUF_FRAGMENT_ROWS, kInt8FragN, kInt8FragK, false, true, false,
                                                  matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<bfloat, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto s0 = op.template get_destination_cooperative_tensor<decltype(left), decltype(right), float>();
  auto s1 = op.template get_destination_cooperative_tensor<decltype(left), decltype(right), float>();
#pragma unroll
  for (int e = 0; e < kInt8Elements; ++e) {
    s0[e] = sums[0][e];
    if constexpr (Fragments > 1) s1[e] = sums[1][e];
  }
  const uint superblocks = x.input_size / 256;
#pragma clang loop unroll(disable)
  for (uint pair = 0; pair < superblocks; pair += 2) {
    // A last 256 inputs count twice at half their terms.
    const uint at = min(pair + chunk / 2, superblocks - 1);
    const bfloat share = pair + 1 == superblocks ? 0.5bf : 1.0bf;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const half4 mins = -quant_k4_mins(headers[at * QUANT_TILE_ROWS + 8 * j], chunk % 2);
#pragma unroll
      for (int i = 0; i < 4; ++i) right[4 * j + i] = mins[i];
    }
    const auto run = [&](int f, thread auto &total) __attribute__((always_inline)) {
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const bfloat4 term = terms[x.rows[2 * f + r] * (x.input_size / 128) + 2 * at + chunk % 2] * share;
#pragma unroll
        for (int i = 0; i < 4; ++i) left[4 * r + i] = term[i];
      }
      op.run(left, right, total);
    };
    run(0, s0);
    if constexpr (Fragments > 1) run(1, s1);
  }
#pragma unroll
  for (int e = 0; e < kInt8Elements; ++e) {
    sums[0][e] = s0[e];
    if constexpr (Fragments > 1) sums[1][e] = s1[e];
  }
}

// int8_group_sums with a scale for each 32 inputs, 256 of them in `stage`: held in registers they would spill.
template <class F, ushort Fragments>
inline void moe_int8_walk(MoeInt8Rows x, MoeGgufSegment s, uint column0, threadgroup float *stage, ushort lane,
                          thread float (&sums)[Fragments][kInt8Elements]) {
  using namespace mpp::tensor_ops;
  static_assert(F::Group == 32, "a product of 32 inputs takes one scale");
  constexpr auto add = matmul2d_descriptor(GGUF_FRAGMENT_ROWS, kInt8FragN, kInt8FragK, false, true, false,
                                           matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto set = matmul2d_descriptor(GGUF_FRAGMENT_ROWS, kInt8FragN, kInt8FragK, false, true, false,
                                           matmul2d_descriptor::mode::multiply);
  matmul2d<add, execution_simdgroup> op_add;
  matmul2d<set, execution_simdgroup> op_set;
  auto left = op_add.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto right = op_add.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto s0 = op_add.template get_destination_cooperative_tensor<decltype(left), decltype(right), int32_t>();
  auto s1 = op_add.template get_destination_cooperative_tensor<decltype(left), decltype(right), int32_t>();
#pragma unroll
  for (int f = 0; f < Fragments; ++f)
#pragma unroll
    for (int e = 0; e < kInt8Elements; ++e) sums[f][e] = 0.0f;
  const ushort2 coord = MatmulLaneQuads::at(lane);
  const ushort chunk = coord.x / 4;
  const uint groups = x.input_size / 32;
  const ulong record = quant_tile_index(column0 + coord.y, 0, groups),
              own = quant_tile_index(column0 + lane, 0, groups);
  device uchar *c0 = s.w0 + record * F::P0, *c1 = s.w1 + record * F::P1, *own0 = s.w0 + own * F::P0,
               *own1 = s.w1 + own * F::P1,
               *metas = s.meta + quant_tile_index(column0, 0, groups / F::MetaGroups) * F::MetaBytes;
  device const uint2 *codes = reinterpret_cast<device const uint2 *>(x.codes);
  const uint4 at = x.rows * (x.input_size / 8) + chunk;
#pragma clang loop unroll(disable)
  for (uint pair = 0; pair < groups; pair += 2) {
    if (pair % 8 == 0) {
      simdgroup_barrier(mem_flags::mem_threadgroup);   // the last groups read what this overwrites
      typename F::Meta m;
      if constexpr (F::MetaGroups == 8) m = F::loadMeta(metas + (pair / 8 * QUANT_TILE_ROWS + lane) * F::MetaBytes);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const uint at = min(pair + i, groups - 1) * QUANT_TILE_ROWS;
        if constexpr (F::MetaGroups == 1) m = F::loadMeta(metas + (at + lane) * F::MetaBytes);
        if constexpr (F::ScaleInChunk)
          stage[i * kInt8FragN + lane] = F::coef(m, F::loadChunk(own0 + at * F::P0, own1 + at * F::P1, 0)).s.x;
        else stage[i * kInt8FragN + lane] = F::coef(m, ushort(i)).s.x * (F::Kind == QuantFP4 ? (1.0f / 32768.0f) : 1.0f);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    float4 sa;
#pragma unroll
    for (int i = 0; i < 2 * Fragments; ++i) sa[i] = x.scales[x.rows[i] * (x.input_size / 64) + pair / 2].x;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      threadgroup const float4 *k =
          reinterpret_cast<threadgroup const float4 *>(stage + (pair % 8 + h) * kInt8FragN + coord.x);
      const float4 k0 = k[0], k1 = k[4];
      uint2 a[2 * Fragments], q[4];
#pragma unroll
      for (int i = 0; i < 2 * Fragments; ++i) a[i] = codes[at[i] + (pair + h) * 4];
#pragma unroll
      for (int j = 0; j < 4; ++j) q[j] = moe_int8_codes<F>(c0 + 8 * j * F::P0, c1 + 8 * j * F::P1, chunk);
      c0 += QUANT_TILE_ROWS * F::P0;
      c1 += QUANT_TILE_ROWS * F::P1;
#pragma unroll
      for (int t = 0; t < 2; ++t) {
#pragma unroll
        for (int j = 0; j < 4; ++j) int8_put(right, 4 * j, q[j][t]);
        const auto run = [&](int f, thread auto &total) __attribute__((always_inline)) {
          int8_put(left, 0, a[2 * f][t]);
          int8_put(left, 4, a[2 * f + 1][t]);
          if (t == 0) op_set.run(left, right, total); else op_add.run(left, right, total);
        };
        run(0, s0);
        if constexpr (Fragments > 1) run(1, s1);
      }
      const auto fold = [&](int f, thread auto &total) __attribute__((always_inline)) {
#pragma unroll
        for (int e = 0; e < kInt8Elements; ++e)
          sums[f][e] = fma(sa[2 * f + e / 4 % 2] * (e / 8 ? k1 : k0)[e % 4], float(total[e]), sums[f][e]);
      };
      fold(0, s0);
      if constexpr (Fragments > 1) fold(1, s1);
    }
  }
  if constexpr (F::Id == GGUF_FMT_Q4K || F::Id == GGUF_FMT_Q5K)
    moe_int8_mins<Fragments>(x, reinterpret_cast<device const uint4 *>(metas) + coord.y,
                             reinterpret_cast<device const bfloat4 *>(x.scales + ulong(x.input_size / 64) * x.stored),
                             chunk, sums);
}
