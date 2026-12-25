#pragma once
// The int8-activation prefill tile, for the dense GEMMs and the MoE experts.
#include "metal/abi/Gguf.h"
#include "metal/kernels/common/gguf_tile.h"
#include "metal/kernels/common/matmul_lanes.h"

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
using namespace metal;

// `storage_rows` are the rows the codes and scales hold; `plane_input_size` the inputs a row of the planes holds.
struct PrefillInt8Shape {
  uint input_size, rows, storage_rows, out_stride, out_offset, plane_input_size;
};

constant uint kInt8Parts [[function_constant(GGUF_CONSTANT_PREFILL_INT8_PARTS)]];
constant uint kInt8Pair [[function_constant(GGUF_CONSTANT_PREFILL_INT8_PAIR)]];
constant uint kInt8Halves [[function_constant(GGUF_CONSTANT_PREFILL_INT8_HALVES)]];
constant uint kInt8Team = kInt8Pair ? 2 : kInt8Parts;
constant uint kInt8Ahead [[function_constant(GGUF_CONSTANT_PREFILL_INT8_AHEAD)]];
constant constexpr int kInt8FragN = 32, kInt8FragK = 16, kInt8RowFrags = 2, kInt8Elements = 16;
// Runs of four columns that a row of a fragment's sums holds in a lane.
constant constexpr ushort kInt8Runs = kInt8FragN / MatmulLaneQuads::Stride;

// An array in its place would stay in memory, several times slower.
template <class T> struct Int8Pair {
  T first, second;
  T operator[](int i) const { return i ? second : first; }
};

// Both nibbles' fifth bits, placed for prefill_int8_fifth.
inline uint prefill_int8_fifths(uint b) { return b | (b << 4); }
// The fifth bits of slots {0, 4, 1, 5}, or {2, 6, 3, 7} where `odd`, at bit 4 of each byte.
inline uint prefill_int8_fifth(uint fifths, int odd) {
  return ((fifths << (4 - 2 * odd)) | (fifths << (19 - 2 * odd))) & 0x10101010u;
}

// Four int8 codes as elements base to base + 3 of a cooperative tensor.
template <class T> __attribute__((always_inline)) inline void int8_put(thread T &tensor, int base, uint word) {
  const char4 quad = as_type<char4>(word);
  tensor[base] = quad.x; tensor[base + 1] = quad.y; tensor[base + 2] = quad.z; tensor[base + 3] = quad.w;
}

// Int8 rows in device memory. A row past `last` reads row `last`, which the tile never writes.
struct Int8DeviceRows {
  device const char *codes;
  device const float2 *scales;
  uint input_size, storage_rows, last;
  template <class T = uint> T quad(uint m, uint at) const {
    return *((device const T *)(codes + ulong(min(m, last)) * input_size + at));
  }
  float2 scale(uint m, uint g) const { return scales[ulong(g) * storage_rows + min(m, last)]; }
};

// The fragment schedule and the activations' slot order are adapted from oMLX's oQ A8 kernel (Apache-2.0 notice in
// THIRD_PARTY_NOTICES). In fragment step t (0-3) of a group, lane column x supplies inputs 16x + 4t to 16x + 4t + 3.

// Sums a simdgroup's 32 columns over groups g_begin, g_begin + stride, ... in the destination's layout. Early loads a
// group's coefficients before the matmuls; a uniform format's stand for four groups, its stride's unit, unless Parts.
template <uint F, bool Early, ushort Fragments, bool Parts = false, class Rows>
__attribute__((always_inline)) inline void int8_group_sums(device const uchar *w0, device const uchar *w1,
                                                           device const uchar *meta, uint plane_input_size,
                                                           uint column0, Rows rows, uint row0, uint g_begin,
                                                           uint g_end, uint stride, ushort lane,
                                                           thread float (&sums)[Fragments][kInt8Elements]) {
  using namespace mpp::tensor_ops;
  static_assert(Fragments <= 2, "a fragment's int32 sums are acc0 or acc1");
  constexpr bool kAffine = quant_affine_format(F), kMins = F == GGUF_FMT_Q4K_UNIFORM_F32,
                 kUniform = F == GGUF_FMT_Q4K_UNIFORM || kMins;
  constexpr int BITS = kUniform ? 4 : int(quant_affine_bits(F));
  static_assert(BITS == 4 || (kAffine && BITS == 5), "codes of 4 bits, or an affine format's of 5");
  constexpr uint T = QUANT_TILE_ROWS;
  const uint plane_groups32 = plane_input_size / 32, plane_units = plane_input_size / GGUF_PREFILL_INT8_GROUP;
  // Taken here rather than from get_multidimensional_index, which would load each element's scales alone.
  const ushort2 coord = MatmulLaneQuads::at(lane);
  const int cx = coord.x >> 2;

  constexpr auto desc = matmul2d_descriptor(GGUF_FRAGMENT_ROWS, kInt8FragN, kInt8FragK, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto desc_set = matmul2d_descriptor(GGUF_FRAGMENT_ROWS, kInt8FragN, kInt8FragK, false, true, false,
                                                matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  matmul2d<desc_set, execution_simdgroup> op_set;
  auto ct_a = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto ct_b = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto acc0 = op.template get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), int32_t>();
  auto acc1 = op.template get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), int32_t>();

#pragma unroll
  for (int f = 0; f < Fragments; ++f)
#pragma unroll
    for (int e = 0; e < kInt8Elements; ++e) sums[f][e] = 0.0f;

  // A column tile never straddles two plane tiles, so all of the lane's weight columns lie in one.
  const uint n_lane = column0 + coord.y;
  const ulong record = ulong(n_lane / T) * plane_groups32 * T + n_lane % T + ulong(cx >> 1) * T;
  device const uchar *wl0 = w0 + record * 16 + 8 * (cx & 1);
  device const uchar *wl1 = w1 + record * 4 + 2 * (cx & 1);
  // s and z as two bf16 in one uint.
  const uint n_run = column0 + coord.x;
  device const uint *ml = (device const uint *)(meta) + ulong(n_run / T) * plane_units * T + n_run % T;
  const uint m_base = row0 + coord.y;
  // `first` sets the fragment's sums instead of adding to them.
  const auto multiply = [&](int f, bool first) __attribute__((always_inline)) {
    if (first) {
      if (f == 0) op_set.run(ct_a, ct_b, acc0); else op_set.run(ct_a, ct_b, acc1);
    } else {
      if (f == 0) op.run(ct_a, ct_b, acc0); else op.run(ct_a, ct_b, acc1);
    }
  };
  const auto step = [&](int f, uint at, bool first) __attribute__((always_inline)) {
#pragma unroll
    for (int r = 0; r < 2; ++r) int8_put(ct_a, r * 4, rows.quad(m_base + f * GGUF_FRAGMENT_ROWS + r * 8, at));
    multiply(f, first);
  };
  // sz0 and sz1 must not be an array: the GPU compiler would keep it in memory, several times slower.
  struct Coefficients {
    uint4 sz0, sz1;
    float4 s0, s1, z0, z1;
    float2 sa[Fragments][2];
  };
  // A uniform format's (s, o) in fp16, or (s, min) in fp32: of two columns.
  typedef conditional_t<kMins, float4, half4> Pairs;
  device const uchar *pairs = meta + quant_tile_index(n_run, 0, plane_input_size / 256) * (sizeof(Pairs) / 2);
  const auto pairs_at = [&](uint g) __attribute__((always_inline)) {
    return reinterpret_cast<device const Pairs *>(pairs + ulong(g / 4) * T * (sizeof(Pairs) / 2));
  };
  const auto uniform_pairs = [&](uint g, thread Coefficients &c) __attribute__((always_inline)) {
    device const Pairs *at = pairs_at(g);
    const float4 a0 = float4(at[0]), b0 = float4(at[1]), a1 = float4(at[8]), b1 = float4(at[9]);
    c.s0 = float4(a0.xz, b0.xz), c.s1 = float4(a1.xz, b1.xz);
    c.z0 = float4(a0.yw, b0.yw), c.z1 = float4(a1.yw, b1.yw);
    if (!kMins) c.z0 *= c.s0, c.z1 *= c.s1;
  };
  const auto coefficients = [&](uint g, thread Coefficients &c) __attribute__((always_inline)) {
    if constexpr (kAffine) {
      c.sz0 = *((device const uint4 *)(ml + ulong(g) * T));
      c.sz1 = *((device const uint4 *)(ml + ulong(g) * T + 16));
    } else if constexpr (Parts) {
      uniform_pairs(g, c);
    }
#pragma unroll
    for (int f = 0; f < Fragments; ++f)
#pragma unroll
      for (int r = 0; r < 2; ++r) c.sa[f][r] = rows.scale(m_base + f * GGUF_FRAGMENT_ROWS + r * 8, g);
  };
  const auto scale = [&](thread const Coefficients &c, int e) __attribute__((always_inline)) {
    if constexpr (kUniform)
      return (e >> 3) ? float2(c.s1[e & 3], c.z1[e & 3]) : float2(c.s0[e & 3], c.z0[e & 3]);
    else return float2(as_type<bfloat2>((e >> 3) ? c.sz1[e & 3] : c.sz0[e & 3]));
  };
  const auto group_fold = [&](thread const Coefficients &c) __attribute__((always_inline)) {
#pragma unroll
    for (int e = 0; e < kInt8Elements; ++e) {
      const float2 sz = scale(c, e);
#pragma unroll
      for (int f = 0; f < Fragments; ++f) {
        const float2 sa = c.sa[f][(e & 7) >> 2];
        sums[f][e] = fma(sa.x * sz.x, float(f ? acc1[e] : acc0[e]), fma(sz.y, sa.y, sums[f][e]));
      }
    }
  };

  float products[Fragments][kInt8Elements] = {};
  float2 offsets[Fragments] = {};
  const auto uniform_fold = [&](uint g, thread Coefficients &c) __attribute__((always_inline)) {
#pragma unroll
    for (int f = 0; f < Fragments; ++f) {
      offsets[f] += float2(c.sa[f][0].y, c.sa[f][1].y);
#pragma unroll
      for (int e = 0; e < kInt8Elements; ++e)
        products[f][e] = fma(c.sa[f][(e & 7) >> 2].x, float(f ? acc1[e] : acc0[e]), products[f][e]);
    }
    if (g % 4 != 3) return;
    uniform_pairs(g, c);
#pragma unroll
    for (int f = 0; f < Fragments; ++f) {
#pragma unroll
      for (int e = 0; e < kInt8Elements; ++e) {
        const float2 sz = scale(c, e);
        sums[f][e] = fma(sz.x, products[f][e], fma(sz.y, offsets[f][(e & 7) >> 2], sums[f][e]));
        products[f][e] = 0.0f;
      }
      offsets[f] = 0.0f;
    }
  };

  constexpr uint kRun = kUniform && !Parts ? 4 : 1;
  for (uint g = g_begin * kRun; g < g_end; g += (g + 1) % kRun ? 1 : (stride - 1) * kRun + 1) {
    const ulong g32 = ulong(2 * g) * T;
    uint2 wv[4];
    uint2 hb[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int off = (q & 1) * 8 + (q >> 1) * 16;
      wv[q] = *((device const uint2 *)(wl0 + (g32 + off) * 16));
      if (BITS == 5) {
        const ushort b = *((device const ushort *)(wl1 + (g32 + off) * 4));
        hb[q] = uint2(prefill_int8_fifths(b & 0xFF), prefill_int8_fifths(b >> 8));
      }
    }
    // Loads a superblock's pairs beside each of its groups' last products and folds every group at once: a second set of
    // sums over the superblock, as uniform_fold holds, took 13% longer a layer of 2,048 rows on an M5 Ultra.
    if constexpr (kUniform && !Parts)
      if (kInt8Ahead) {
        uint4 quads[Fragments][2];
        float2 sa[Fragments][2];
#pragma unroll
        for (int f = 0; f < Fragments; ++f)
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            const uint m = m_base + f * GGUF_FRAGMENT_ROWS + r * 8;
            quads[f][r] = rows.template quad<uint4>(m, g * GGUF_PREFILL_INT8_GROUP + cx * 16);
            sa[f][r] = rows.scale(m, g);
          }
        Pairs a0, b0, a1, b1;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
#pragma unroll
          for (int q = 0; q < 4; ++q) int8_put(ct_b, q * 4, (wv[q][t >> 1] >> (4 * (t & 1))) & 0x0f0f0f0fu);
          if (t == 3) {
            device const Pairs *of = pairs_at(g);
            a0 = of[0], b0 = of[1], a1 = of[8], b1 = of[9];
          }
#pragma unroll
          for (int f = 0; f < Fragments; ++f) {
#pragma unroll
            for (int r = 0; r < 2; ++r) int8_put(ct_a, r * 4, quads[f][r][t]);
            multiply(f, t == 0);
          }
        }
#pragma unroll
        for (int e = 0; e < kInt8Elements; ++e) {
          const Pairs of = e >> 3 ? (e & 2 ? b1 : a1) : (e & 2 ? b0 : a0);
          const float s = float(e & 1 ? of.z : of.x), o = float(e & 1 ? of.w : of.y), z = kMins ? o : s * o;
#pragma unroll
          for (int f = 0; f < Fragments; ++f) {
            const float2 own = sa[f][(e & 7) >> 2];
            sums[f][e] = fma(own.x * s, float(f ? acc1[e] : acc0[e]), fma(z, own.y, sums[f][e]));
          }
        }
        continue;
      }
    Coefficients c;
    if constexpr (Early) coefficients(g, c);
#pragma unroll
    for (int t = 0; t < 4; ++t) {
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        uint bits = (wv[q][t >> 1] >> (4 * (t & 1))) & 0x0f0f0f0fu;
        if (BITS == 5) bits |= prefill_int8_fifth(hb[q][t >> 1], t & 1);
        int8_put(ct_b, (q >> 1) * 8 + (q & 1) * 4, bits);
      }
#pragma unroll
      for (int f = 0; f < Fragments; ++f) step(f, g * GGUF_PREFILL_INT8_GROUP + cx * 16 + t * 4, t == 0);
    }
    if constexpr (!Early) coefficients(g, c);
    if constexpr (kUniform && !Parts) uniform_fold(g, c); else group_fold(c);
  }
}

// The simdgroups that share a tile: the first stores its sums plus the other parts', or times its gate's.
struct Int8Team {
  uint member;
  threadgroup float *sums;  // the others', each [32 rows][32 columns] in the lanes' order

  template <int Fragments> void join(thread float (&own)[Fragments][kInt8Elements], ushort lane) const {
    const auto at = [&](uint other, int f, int e) { return ((other * 32 + f * kInt8Elements) + e) * 32 + lane; };
    if (member)
#pragma unroll
      for (int f = 0; f < Fragments; ++f)
#pragma unroll
        for (int e = 0; e < kInt8Elements; ++e) sums[at(member - 1, f, e)] = own[f][e];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (member) return;
    for (uint other = 0; other + 1 < kInt8Team; ++other)
#pragma unroll
      for (int f = 0; f < Fragments; ++f)
#pragma unroll
        for (int e = 0; e < kInt8Elements; ++e) {
          const float theirs = sums[at(other, f, e)];
          own[f][e] = kInt8Pair ? float(bfloat(own[f][e])) * splash_silu(float(bfloat(theirs))) : own[f][e] + theirs;
        }
  }
};

// A simdgroup's `Fragments` 16-row fragments at (column tile, row tile) `tile`.
template <uint F, GgufEpilogue Ep, int Fragments, class Out>
inline void prefill_int8_fragments(device const char *codes, device const float2 *scales, device const uchar *w0,
                                   device const uchar *w1, device const uchar *meta, device Out *output,
                                   device const bfloat *aux, PrefillInt8Shape p, uint2 tile, Int8Team team,
                                   ushort lane) {
  // Only for 4 bits: wider codes leave too few registers to hold the coefficients over the matmuls.
  constexpr bool Early = quant_affine_format(F) && quant_affine_bits(F) == 4;
  static_assert(GGUF_TILE_COLUMNS == kInt8FragN * GGUF_PREFILL_INT8_SIMDGROUPS, "the simdgroups cover a column tile");
  const uint row_base = tile.y * GGUF_PREFILL_INT8_ROWS, col_base = tile.x * kInt8FragN;
  float cf[Fragments][kInt8Elements];
  int8_group_sums<F, Early>(w0, w1, meta, p.plane_input_size, col_base,
                            Int8DeviceRows{codes, scales, p.input_size, p.storage_rows, p.rows - 1}, row_base,
                            kInt8Pair ? 0 : team.member, p.input_size / GGUF_PREFILL_INT8_GROUP, kInt8Parts, lane, cf);
  if (kInt8Team > 1) {
    team.join(cf, lane);
    if (team.member) return;
  }
  const ushort2 coord = MatmulLaneQuads::at(lane);
  const uint m_base = row_base + coord.y, n_run = col_base + coord.x;
#pragma unroll
  for (int i = 0; i < Fragments; ++i)
#pragma unroll
    for (ushort e = 0; e < kInt8Elements; ++e) {
      const uint2 offset = MatmulLaneQuads::offset(e, kInt8Runs);
      const uint m = m_base + i * GGUF_FRAGMENT_ROWS + offset.y;
      if (m >= p.rows) continue;
      const ulong o = ulong(m) * p.out_stride + p.out_offset + n_run + offset.x;
      output[o] = gguf_epilogue<Ep, Out>(cf[i][e], aux, o);
    }
}

template <uint F, GgufEpilogue Ep, class Out>
inline void prefill_int8_tile(device const char *codes, device const float2 *scales, device const uchar *w0,
                              device const uchar *w1, device const uchar *meta, device Out *output,
                              device const bfloat *aux, PrefillInt8Shape p, uint2 tile, Int8Team team, ushort lane) {
  static_assert(kInt8RowFrags * GGUF_FRAGMENT_ROWS == GGUF_PREFILL_INT8_ROWS, "a simdgroup holds the tile's rows");
  if (kInt8Halves && tile.y * GGUF_PREFILL_INT8_ROWS + GGUF_FRAGMENT_ROWS >= p.rows)
    prefill_int8_fragments<F, Ep, 1>(codes, scales, w0, w1, meta, output, aux, p, tile, team, lane);
  else
    prefill_int8_fragments<F, Ep, kInt8RowFrags>(codes, scales, w0, w1, meta, output, aux, p, tile, team, lane);
}
