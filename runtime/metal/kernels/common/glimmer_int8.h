#pragma once
#include "metal/kernels/common/gguf_prefill_int8_tile.h"
#include "metal/kernels/common/int8_activations.h"

// Muse Glimmer 1.5's Q8_0 walk takes eight consecutive weight bytes a lane,
// as a Q8_0 plane holds them. Transpose the codes once, at quantize, so the
// four rows of one lane (y + 8r) come from one uint4 of consecutive input
// quads. Each 32-row tile holds [K/64][16 words][8 y][4 r] codes and
// [K/64][8 y][4 r] scales, in the stock scratch sizes (the second half of a
// tile's scale words stays unused). Same quantization rule as Int8Rows,
// including the non-finite row marker.
kernel void gguf_prefill_int8_quantize_packed(
    device const bfloat4 *input [[buffer(0)]], device uint *codes [[buffer(1)]],
    device uint *scales [[buffer(2)]], constant GgufPrefillInt8QuantizeParams &p [[buffer(3)]],
    uint2 tid [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint Rows = GGUF_PREFILL_INT8_QUANTIZE_ROWS;
  const uint groups = p.input_size / 64, first = 2 * (tid.x * GGUF_PREFILL_INT8_QUANTIZE_SIMDGROUPS + sg);
  if (first >= groups) return;
  const uint second = lane / 16, g = first + second, word = lane % 16;
  for (uint row = tid.y * Rows; row < (tid.y + 1) * Rows; ++row) {
    const bool live = row < p.rows && g < groups;
    const bfloat4 x = live ? input[(ulong(row) * groups + g) * 16 + word] : bfloat4(0.0bf);
    const float4 v = float4(x), a = fabs(v);
    const float peak = max(max(a.x, a.y), max(a.z, a.w));
    const float2 largest = simd_max(second ? float2(0, peak) : float2(peak, 0));
    const uint fault = int8_activation_not_finite(x);
    const uint faults = simd_or(fault << second);
    const Int8Block block = int8_activation_block(largest[second]);
    const int4 q = int8_activation_code(v, block.inverse);
    if (g < groups && row < p.storage_rows) {
      const ulong tile = ulong(row / 32) * groups + g;
      const uint r = (row % 8) * 4 + (row % 32) / 8;
      codes[tile * 512 + word * 32 + r] = as_type<uint>(char4(q));
      if (!word) scales[tile * 64 + r] = int8_activation_bits(block.scale, !(faults & (1u << second)));
    }
  }
}

// A simdgroup's 32 rows by 32 Q8_0 columns on the packed codes: one K32
// product a row fragment and 32-input block, on each lane's eight weight
// bytes as the plane holds them. A block's scales of the tile's 32 columns
// lie consecutive in the meta plane (32 | QUANT_TILE_ROWS), so each lane
// reads its two runs of four (columns 4x and 16 + 4x on) of both blocks
// straight from memory as half4, with no stage and no barrier, in the
// group's first step beside its first product: 3.5% less time at 2048 rows
// and 4.3% at 512 than staging them (64-core M5 Ultra); each block's in its
// own step, or at its fold, lost. The two FP32 folds a group keep the stock
// tile's order, so the sums are its bits.
template <GgufEpilogue Ep, class Out>
inline void glimmer_q80_tile(device const char *codes, device const float2 *scales, device const uchar *w0,
                             device const uchar *meta, device Out *output, device const bfloat *aux,
                             PrefillInt8Shape p, uint2 tile, ushort lane) {
  using namespace mpp::tensor_ops;
  constexpr uint T = QUANT_TILE_ROWS;
  constexpr auto set = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<set, execution_simdgroup> mul;
  auto a = mul.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto b = mul.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto acc0 = mul.template get_destination_cooperative_tensor<decltype(a), decltype(b), int32_t>();
  auto acc1 = mul.template get_destination_cooperative_tensor<decltype(a), decltype(b), int32_t>();
  const ushort2 xy = MatmulLaneQuads::at(lane);
  const uint x = xy.x / 4, col = tile.x * 32, groups = p.input_size / 64;
  const ulong base = ulong(col / T) * (p.plane_input_size / 32) * T + col % T;
  const ulong first = ulong(tile.y) * groups;
  device const uint4 *left = (device const uint4 *)codes + first * 128 + xy.y + 8 * x;
  device const uint4 *scale = (device const uint4 *)scales + first * 16 + xy.y;
  // Column col + 4x's scale of group 0's first block, 8-byte aligned: a meta plane starts on a weight section (16 KB),
  // a segment of it at a multiple of 64 columns, and col % 32 + 4x is a multiple of 4.
  device const half *run = (device const half *)meta + base + 4 * x;
  float sums[2][16] = {};
  for (uint g = 0; g < groups; ++g) {
    const float4 sa = as_type<float4>(scale[ulong(g) * 16]);
    const ulong record = base + ulong(2 * g) * T;
    device const half *runs = run + ulong(2 * g) * T;
    half4 lo[2], hi[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const ulong rec = record + h * T + xy.y;
      uint2 bytes[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) bytes[j] = ((device const uint2 *)w0)[4 * (rec + 8 * j) + x];
      uint4 words[2];
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        words[u] = left[ulong(g) * 128 + 32 * (2 * h + u)];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const char4 v = as_type<char4>(bytes[j][u]);
#pragma unroll
          for (int i = 0; i < 4; ++i) b[16 * u + 4 * j + i] = v[i];
        }
      }
#pragma unroll
      for (int f = 0; f < 2; ++f) {
#pragma unroll
        for (int u = 0; u < 2; ++u)
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            const char4 v = as_type<char4>(words[u][2 * f + r]);
#pragma unroll
            for (int i = 0; i < 4; ++i) a[8 * u + 4 * r + i] = v[i];
          }
        if (!h && !f) {
#pragma unroll
          for (int k = 0; k < 2; ++k) {
            lo[k] = *((device const half4 *)(runs + k * T));
            hi[k] = *((device const half4 *)(runs + k * T + 16));
          }
        }
        if (f) mul.run(a, b, acc1); else mul.run(a, b, acc0);
      }
#pragma unroll
      for (int e = 0; e < 16; ++e) {
        const float s = float(e < 8 ? lo[h][e & 3] : hi[h][e & 3]);
#pragma unroll
        for (int f = 0; f < 2; ++f)
          sums[f][e] = fma(sa[2 * f + (e / 4 % 2)] * s, float(f ? acc1[e] : acc0[e]), sums[f][e]);
      }
    }
  }
#pragma unroll
  for (int f = 0; f < 2; ++f)
#pragma unroll
    for (int e = 0; e < 16; ++e) {
      const uint2 offset = MatmulLaneQuads::offset(e, kInt8Runs);
      const uint row = tile.y * 32 + xy.y + f * 16 + offset.y;
      if (row >= p.rows) continue;
      const ulong out = ulong(row) * p.out_stride + p.out_offset + col + xy.x + offset.x;
      output[out] = gguf_epilogue<Ep, Out>(sums[f][e], aux, out);
    }
}

// Muse Glimmer 1.5's K-quant walk (Projection::glimmerKQuant) takes the
// packed codes as the Q8_0 walk does, one K32 product a row fragment and
// 32-input block, each lane decoding chunk x of its four columns' plane
// records into eight int8 weight codes in registers: exact, from the image
// the loader writes, with no second copy. Each 32-input block's int32 sums
// fold into fp32 with the rows' scales times the column's exact block
// coefficient s, which each lane reads for its columns from meta (Q4_0,
// Q5_0, Q4_1: GlimmerDirect) or the column's lane computes and publishes in
// the simdgroup's stage, Q4_K's once a superblock (glimmer_kq_tile; Q3_K
// and Q2_K chain a 64-input group and fold once, glimmer_q3k_tile and
// glimmer_q2k_tile). IQ3_S, IQ3_XXS, IQ2_XXS, Q3_K and Q2_K take the packed
// codes (gguf_prefill_int8_quantize_packed): word u of chunk x is slots
// 4u .. 4u + 3, their grid entries' order; the IQ formats' grids and 7-bit
// signs come from tables in threadgroup memory (glimmer_kq_table). Q4_K,
// Q4_0, Q4_1 and Q5_0 take the nibble order of their planes, word u of chunk
// x slots {2u, 2u + 4, 2u + 1, 2u + 5} (gguf_prefill_int8_quantize_nibble),
// so a word's eight nibbles are two words of codes. Q4_K's and Q4_1's
// minimums, value = s q + m a 32-input block, take one half x half -> float
// product of 16 x 32 x 16 a superblock and row fragment, the blocks' m (Q4_K's
// mn and Q4_1's m, exact halves) against the rows' scales times their blocks'
// code sums, sa S, carried to 22 bits as a high and a low half, scaled by
// -dmin (Q4_K) or 1 once a superblock: two fp32 operations an output a
// 64-input group would cost its int8 tile as much again.

// The nibble-order codes of the packed tiles, and in the second half of the
// scale words (unused by the packed codes) each row's two 32-input blocks'
// code sums, S, as int16: the same rule and the same scales as
// gguf_prefill_int8_quantize_packed.
kernel void gguf_prefill_int8_quantize_nibble(
    device const bfloat *input [[buffer(0)]], device uint *codes [[buffer(1)]], device uint *scales [[buffer(2)]],
    constant GgufPrefillInt8QuantizeParams &p [[buffer(3)]], uint2 tid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint Rows = GGUF_PREFILL_INT8_QUANTIZE_ROWS;
  const uint groups = p.input_size / 64, first = 2 * (tid.x * GGUF_PREFILL_INT8_QUANTIZE_SIMDGROUPS + sg);
  if (first >= groups) return;
  const uint second = lane / 16, g = first + second, word = lane % 16;
  // Word 8h + 4u + x: inputs 32h + 4x + 2u, +16, +1, +17.
  const uint at = 32 * (word / 8) + 4 * (word % 4) + 2 * (word / 4 % 2);
  for (uint row = tid.y * Rows; row < (tid.y + 1) * Rows; ++row) {
    const bool live = row < p.rows && g < groups;
    device const bfloat *in = input + ulong(row) * p.input_size + g * 64 + at;
    const bfloat4 x = live ? bfloat4(in[0], in[16], in[1], in[17]) : bfloat4(0.0bf);
    const float4 v = float4(x), a = fabs(v);
    const float peak = max(max(a.x, a.y), max(a.z, a.w));
    const float2 largest = simd_max(second ? float2(0, peak) : float2(peak, 0));
    const uint faults = simd_or(uint(int8_activation_not_finite(x)) << second);
    const Int8Block block = int8_activation_block(largest[second]);
    const int4 q = int8_activation_code(v, block.inverse);
    int s = q.x + q.y + q.z + q.w;
    s += simd_shuffle_xor(s, ushort(1));
    s += simd_shuffle_xor(s, ushort(2));
    s += simd_shuffle_xor(s, ushort(4));
    const int s1 = simd_shuffle_down(s, ushort(8));
    if (g < groups && row < p.storage_rows) {
      const ulong tile = ulong(row / 32) * groups + g;
      const uint r = (row % 8) * 4 + (row % 32) / 8;
      codes[tile * 512 + word * 32 + r] = as_type<uint>(char4(q));
      if (!word) {
        scales[tile * 64 + r] = int8_activation_bits(block.scale, !(faults & (1u << second)));
        scales[tile * 64 + 32 + r] = (uint(s) & 0xFFFFu) | (uint(s1) << 16);
      }
    }
  }
}

// The packed codes and scales (gguf_prefill_int8_quantize_packed), and after the scales, in a second span of their
// size (LinearConfig::int8Sixteens), each row's four 16-input code sums a group as int16:
// [row tile][group][2 words][32 rows], word 0 sums 0 and 1, word 1 sums 2 and 3.
kernel void gguf_prefill_int8_quantize_sixteens(
    device const bfloat4 *input [[buffer(0)]], device uint *codes [[buffer(1)]], device uint *scales [[buffer(2)]],
    constant GgufPrefillInt8QuantizeParams &p [[buffer(3)]], uint2 tid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint Rows = GGUF_PREFILL_INT8_QUANTIZE_ROWS;
  const uint groups = p.input_size / 64, first = 2 * (tid.x * GGUF_PREFILL_INT8_QUANTIZE_SIMDGROUPS + sg);
  if (first >= groups) return;
  const uint second = lane / 16, g = first + second, word = lane % 16;
  device uint *sixteens = scales + ulong(p.storage_rows / 32) * groups * 64;
  for (uint row = tid.y * Rows; row < (tid.y + 1) * Rows; ++row) {
    const bool live = row < p.rows && g < groups;
    const bfloat4 x = live ? input[(ulong(row) * groups + g) * 16 + word] : bfloat4(0.0bf);
    const float4 v = float4(x), a = fabs(v);
    const float peak = max(max(a.x, a.y), max(a.z, a.w));
    const float2 largest = simd_max(second ? float2(0, peak) : float2(peak, 0));
    const uint faults = simd_or(uint(int8_activation_not_finite(x)) << second);
    const Int8Block block = int8_activation_block(largest[second]);
    const int4 q = int8_activation_code(v, block.inverse);
    // Words 4k .. 4k + 3 hold 16-input block k.
    int s = q.x + q.y + q.z + q.w;
    s += simd_shuffle_xor(s, ushort(1));
    s += simd_shuffle_xor(s, ushort(2));
    const int next = simd_shuffle_down(s, ushort(4));
    if (g < groups && row < p.storage_rows) {
      const ulong tile = ulong(row / 32) * groups + g;
      const uint r = (row % 8) * 4 + (row % 32) / 8;
      codes[tile * 512 + word * 32 + r] = as_type<uint>(char4(q));
      if (!word) scales[tile * 64 + r] = int8_activation_bits(block.scale, !(faults & (1u << second)));
      if (word % 8 == 0) sixteens[tile * 64 + (word / 8) * 32 + r] = (uint(s) & 0xFFFFu) | (uint(next) << 16);
    }
  }
}

// The plane record of column n's unit `unit` of `units` a row (QuantFormat.h).
inline ulong glimmer_record(uint n, uint unit, uint units) {
  return (ulong(n / QUANT_TILE_ROWS) * units + unit) * QUANT_TILE_ROWS + n % QUANT_TILE_ROWS;
}
// Bytes 0..3 of `t` set where bits 0..3 of `b` are: an element's sign.
inline uint glimmer_signs4(uint b) { return ((b & 0xFu) * 0x00204081u) & 0x01010101u; }
// The bytes of `v` (each 1..127) negated where the bytes of `t` are 1: no carry crosses a byte.
inline uint glimmer_negate(uint v, uint t) { return (v ^ (t * 0xFFu)) + t; }
// The exact coefficients of a column's two 32-input blocks of a group, and for Q4_K its superblock's eight mn as
// halves and -dmin.
struct GlimmerBlocks {
  float s0, s1;
};
struct GlimmerMins {
  uint4 halves;
  float factor;
};

// The power of two that keeps a row's input sums of a superblock in half's range, and its inverse: a 32-input block's
// sum is at most 4064 s, over half's 65504 from s = 16.1 (a mean input of 2047). `largest` is the row's largest s in
// the superblock. Below 16 both are 1 and the products keep their bits; from there largest falls to [8, 16).
struct GlimmerSumRange {
  float down, up;
};
inline GlimmerSumRange glimmer_sum_range(float largest) {
  const uint e = max((as_type<uint>(largest) >> 23) & 0xFFu, 130u);
  return {as_type<float>((257u - e) << 23), as_type<float>((e - 3u) << 23)};
}

struct GlimmerQ4K {
  static constant constexpr bool Mins = true;
  static constant constexpr uint Table = 0;
  static uint entry(uint) { return 0; }
  static uint2 codes(device const uchar *w0, device const uchar *, ulong record, uint x, threadgroup const uint *) {
    const uint w = ((device const uint *)w0)[record * 4 + x];
    return uint2(w & 0x0F0F0F0Fu, (w >> 4) & 0x0F0F0F0Fu);
  }
  static GlimmerBlocks blocks(device const uchar *, device const uchar *, device const uchar *meta, uint n, uint g,
                              uint k) {
    const uint4 header = ((device const uint4 *)meta)[glimmer_record(n, g / 4, k / 256)];
    return {quant_k4_coef(header, ushort(2 * (g % 4))).s.x, quant_k4_coef(header, ushort(2 * (g % 4) + 1)).s.x};
  }
  static GlimmerMins mins(device const uchar *meta, uint n, uint superblock, uint k) {
    return mins(((device const uint4 *)meta)[glimmer_record(n, superblock, k / 256)]);
  }
  static GlimmerMins mins(uint4 h) {
    uint4 halves;
#pragma unroll
    for (uint w = 0; w < 4; ++w) {
      // mn of blocks 2w and 2w + 1 (quant_k4_coef's fields).
      const uint j = 2 * w, sh = 8 * (j % 4);
      const uint lo = j < 4 ? (h.z >> sh) & 63u : ((h.w >> sh) >> 4 & 0xFu) | (((h.z >> sh) >> 6) & 3u) << 4;
      const uint hi = j < 4 ? (h.z >> (sh + 8)) & 63u
                            : ((h.w >> (sh + 8)) >> 4 & 0xFu) | (((h.z >> (sh + 8)) >> 6) & 3u) << 4;
      halves[w] = as_type<uint>(half2(half(lo), half(hi)));
    }
    return {halves, -float(as_type<half>(ushort(h.x >> 16)))};
  }
};

// The 4-bit linear formats' nibbles as their plane holds them (slots {0, 4, 1, 5} and {2, 6, 3, 7}, the nibble
// order); Q4_0 and Q5_0 recentred by their zero (8, 16) with each byte's sign extended.
inline uint2 glimmer_nibbles(device const uchar *w0, ulong record, uint x) {
  const uint w = ((device const uint *)w0)[record * 4 + x];
  return uint2(w & 0x0F0F0F0Fu, (w >> 4) & 0x0F0F0F0Fu);
}
// Bit 4 of each byte of the nibble order's two words from a chunk's eight fifth bits (slot order).
inline uint2 glimmer_fifths(uint b) {
  const uint f = b | (b << 4);
  return uint2(((f << 4) | (f << 19)) & 0x10101010u, ((f << 2) | (f << 17)) & 0x10101010u);
}
// Block coefficients a lane reads straight from meta (GlimmerDirect): those of 32-input block `block` of its columns
// n0 .. n0 + 3 (lo) and n0 + 16 .. n0 + 19 (hi). n0 is a multiple of 4 in a 32-column tile, and a meta unit's records
// of consecutive columns lie next to each other, so each run is one vector load.
struct GlimmerRuns {
  float4 lo, hi;
};
// A column's fp16 d of 32-input blocks 2g and 2g + 1 of a format of one meta half a block (Q4_0, Q5_0).
inline GlimmerBlocks glimmer_block_d(device const uchar *meta, uint n, uint g, uint k) {
  device const ushort *m = (device const ushort *)meta;
  return {float(as_type<half>(m[glimmer_record(n, 2 * g, k / 32)])),
          float(as_type<half>(m[glimmer_record(n, 2 * g + 1, k / 32)]))};
}
inline GlimmerRuns glimmer_runs_d(device const uchar *meta, uint n0, uint block, uint k) {
  device const ushort4 *m = (device const ushort4 *)((device const ushort *)meta + glimmer_record(n0, block, k / 32));
  return {float4(as_type<half4>(m[0])), float4(as_type<half4>(m[4]))};
}

// Q4_0: d (q - 8).
struct GlimmerQ40 {
  static constant constexpr bool Mins = false;
  static constant constexpr uint Table = 0;
  static uint entry(uint) { return 0; }
  // q + 0x78 stays below 0x88 in its byte (no carry), and flipping bit 7 gives the int8 q - 8: two operations a word
  // fewer than recentring and extending the sign, the same codes. With GlimmerDirect's runs Q4_0's walk took 6.4% and
  // 7.0% less at 2,048 and 512 rows, Q5_0's 5.4% and 6.4% (Q5_0's recentring alone 2.3% and 3.0%; 64-core M5 Ultra).
  static uint2 codes(device const uchar *w0, device const uchar *, ulong record, uint x, threadgroup const uint *) {
    return (glimmer_nibbles(w0, record, x) + 0x78787878u) ^ 0x80808080u;
  }
  static GlimmerBlocks blocks(device const uchar *, device const uchar *, device const uchar *meta, uint n, uint g,
                              uint k) {
    return glimmer_block_d(meta, n, g, k);
  }
  static GlimmerRuns runs(device const uchar *meta, uint n0, uint block, uint k) {
    return glimmer_runs_d(meta, n0, block, k);
  }
};
// Q5_0: d (q - 16), the fifth bits a byte a chunk in plane1.
struct GlimmerQ50 {
  static constant constexpr bool Mins = false;
  static constant constexpr uint Table = 0;
  static uint entry(uint) { return 0; }
  // q + 0x70 stays below 0x90 (no carry), and flipping bit 7 gives the int8 q - 16.
  static uint2 codes(device const uchar *w0, device const uchar *w1, ulong record, uint x, threadgroup const uint *) {
    return ((glimmer_nibbles(w0, record, x) | glimmer_fifths(w1[record * 4 + x])) + 0x70707070u) ^ 0x80808080u;
  }
  static GlimmerBlocks blocks(device const uchar *, device const uchar *, device const uchar *meta, uint n, uint g,
                              uint k) {
    return glimmer_block_d(meta, n, g, k);
  }
  static GlimmerRuns runs(device const uchar *meta, uint n0, uint block, uint k) {
    return glimmer_runs_d(meta, n0, block, k);
  }
};
// Q4_1: d q + m, a block's meta word {d, m} as halves; its mins enter the half product as they are (factor 1).
struct GlimmerQ41 {
  static constant constexpr bool Mins = true;
  static constant constexpr uint Table = 0;
  static uint entry(uint) { return 0; }
  static uint2 codes(device const uchar *w0, device const uchar *, ulong record, uint x, threadgroup const uint *) {
    return glimmer_nibbles(w0, record, x);
  }
  static GlimmerBlocks blocks(device const uchar *, device const uchar *, device const uchar *meta, uint n, uint g,
                              uint k) {
    device const uint *m = (device const uint *)meta;
    return {float(as_type<half>(ushort(m[glimmer_record(n, 2 * g, k / 32)]))),
            float(as_type<half>(ushort(m[glimmer_record(n, 2 * g + 1, k / 32)])))};
  }
  static GlimmerRuns runs(device const uchar *meta, uint n0, uint block, uint k) {
    device const uint4 *m = (device const uint4 *)((device const uint *)meta + glimmer_record(n0, block, k / 32));
    const uint4 a = m[0], b = m[4];
    return {float4(as_type<half>(ushort(a.x)), as_type<half>(ushort(a.y)), as_type<half>(ushort(a.z)),
                   as_type<half>(ushort(a.w))),
            float4(as_type<half>(ushort(b.x)), as_type<half>(ushort(b.y)), as_type<half>(ushort(b.z)),
                   as_type<half>(ushort(b.w)))};
  }
  static GlimmerMins mins(device const uchar *meta, uint n, uint superblock, uint k) {
    device const uint *m = (device const uint *)meta;
    uint4 halves;
#pragma unroll
    for (uint w = 0; w < 4; ++w)
      halves[w] = (m[glimmer_record(n, 8 * superblock + 2 * w, k / 32)] >> 16) |
                  (m[glimmer_record(n, 8 * superblock + 2 * w + 1, k / 32)] & 0xFFFF0000u);
    return {halves, 1.0f};
  }
};
// IQ2_XXS: plane0 a block's {four grid indices, four 7-bit sign indices and scale}; value = d (1 + 2 scale) / 8 *
// signed grid value. Chunk x takes half x & 1 of entries x >> 1 and 2 + (x >> 1). The table holds the 256
// eight-byte grid entries as 512 words (word 2i + half), then the sign table as IQ3_XXS's.
struct GlimmerIQ2XXS {
  static constant constexpr bool Mins = false;
  static constant constexpr uint Table = 768;
  static uint entry(uint i) {
    if (i >= 512) return glimmer_signs4(quant_signs7((i - 512) >> 1) >> (4 * (i & 1)));
    const uint64_t e = kIQ2XXSGrid[i / 2];
    return (i & 1) ? uint(e >> 32) : uint(e);
  }
  static uint2 codes(device const uchar *w0, device const uchar *, ulong record, uint x, threadgroup const uint *t) {
    const uint2 a = ((device const uint2 *)w0)[record];
    const uint l = 8 * (x >> 1), h = x & 1, ls = 7 * (x >> 1);
    const uint i0 = (a.x >> l) & 0xFF, i1 = (a.x >> (l + 16)) & 0xFF;
    const uint s0 = t[512 + 2 * ((a.y >> ls) & 127) + h], s1 = t[512 + 2 * ((a.y >> (ls + 14)) & 127) + h];
    return uint2(glimmer_negate(t[2 * i0 + h], s0), glimmer_negate(t[2 * i1 + h], s1));
  }
  static GlimmerBlocks blocks(device const uchar *w0, device const uchar *, device const uchar *meta, uint n, uint g,
                              uint k) {
    const float d = float(as_type<half>(((device const ushort *)meta)[glimmer_record(n, g / 4, k / 256)]));
    device const uint2 *words = (device const uint2 *)w0;
    const uint a = words[glimmer_record(n, 2 * g, k / 32)].y, b = words[glimmer_record(n, 2 * g + 1, k / 32)].y;
    return {d * float(1 + 2 * (a >> 28)) * 0.125f, d * float(1 + 2 * (b >> 28)) * 0.125f};
  }
};

// IQ3_S: chunk word c holds the grid indices of its two entries, their ninth bits, the chunk's eight signs and the
// block's scale (QuantFormat.h); value = d (1 + 2 scale) * signed grid value, d a superblock's.
struct GlimmerIQ3S {
  static constant constexpr bool Mins = false;
  static constant constexpr uint Table = 512;
  static uint entry(uint i) { return kIQ3SGrid[i]; }
  static uint2 codes(device const uchar *w0, device const uchar *, ulong record, uint x, threadgroup const uint *grid) {
    const uint q = ((device const uint *)w0)[record * 4 + x];
    const uint i0 = (q & 0xFF) | ((q >> 16) & 0x100), i1 = ((q >> 8) & 0xFF) | ((q >> 17) & 0x100);
    return uint2(glimmer_negate(grid[i0], glimmer_signs4(q >> 16)), glimmer_negate(grid[i1], glimmer_signs4(q >> 20)));
  }
  static GlimmerBlocks blocks(device const uchar *w0, device const uchar *, device const uchar *meta, uint n, uint g,
                              uint k) {
    const float d = float(as_type<half>(((device const ushort *)meta)[glimmer_record(n, g / 4, k / 256)]));
    device const uint *words = (device const uint *)w0;
    const uint a = words[glimmer_record(n, 2 * g, k / 32) * 4], b = words[glimmer_record(n, 2 * g + 1, k / 32) * 4];
    return {d * float(1 + 2 * ((a >> 26) & 0xF)), d * float(1 + 2 * ((b >> 26) & 0xF))};
  }
};

// IQ3_XXS: plane0 a block's eight grid indices, plane1 its four 7-bit sign indices and scale; value = d (1 + 2
// scale) / 4 * signed grid value. The table holds the 256 grid entries, then for each sign index i and half h the
// sign bytes of its elements 4h .. 4h + 3, parity bit included (quant_signs7).
struct GlimmerIQ3XXS {
  static constant constexpr bool Mins = false;
  static constant constexpr uint Table = 512;
  static uint entry(uint i) {
    return i < 256 ? kIQ3XXSGrid[i] : glimmer_signs4(quant_signs7((i - 256) >> 1) >> (4 * (i & 1)));
  }
  static uint2 codes(device const uchar *w0, device const uchar *w1, ulong record, uint x, threadgroup const uint *t) {
    const uint2 a = ((device const uint2 *)w0)[record];
    const uint b = ((device const uint *)w1)[record], l = 7 * (x >> 1), h = x & 1;
    const uint s0 = t[256 + 2 * ((b >> l) & 127) + h], s1 = t[256 + 2 * ((b >> (l + 14)) & 127) + h];
    return uint2(glimmer_negate(t[(a.x >> (8 * x)) & 0xFF], s0), glimmer_negate(t[(a.y >> (8 * x)) & 0xFF], s1));
  }
  static GlimmerBlocks blocks(device const uchar *, device const uchar *w1, device const uchar *meta, uint n, uint g,
                              uint k) {
    const float d = float(as_type<half>(((device const ushort *)meta)[glimmer_record(n, g / 4, k / 256)]));
    device const uint *words = (device const uint *)w1;
    const uint a = words[glimmer_record(n, 2 * g, k / 32)], b = words[glimmer_record(n, 2 * g + 1, k / 32)];
    return {d * float(1 + 2 * (a >> 28)) * 0.25f, d * float(1 + 2 * (b >> 28)) * 0.25f};
  }
};

// Q3_K: value = d (sc - 32)(q - 4) of a 16-input sub-block's 6-bit sc. -(sc - 32)(q - 4) lies in [-128, 124], an
// int8, so the walk takes it as the code: a 64-input group's two K32 products chain in int32 and fold once with -d
// (glimmer_q3k_tile). Of q = u - 4, u the 3-bit unsigned code, a word of four codes of one sub-block is
// (u a + C) ^ X with a = |sc - 32| (u a <= 224 stays in its byte): sc > 32: C = 127 - 4a, X = 0x7f, else
// C = 128 - 4a, X = 0x80. Plane0 a record's 2-bit codes, slot s of chunk x at bit 16x + 2s; plane1 its high bits,
// chunk x's eight at byte x (FmtQ3K); meta {d, 0, 12 scale bytes} a superblock.
struct GlimmerQ3K {
  static constant constexpr bool Mins = false;
  static constant constexpr uint Table = 0;
  static uint entry(uint) { return 0; }
};
// The unsigned 3-bit codes of four slots: their 2-bit codes (8 bits) and high bits (4).
inline uint glimmer_q3_bytes(uint low, uint high) {
  uint v = (low | (low << 12)) & 0x000F000Fu;
  v = (v | (v << 6)) & 0x03030303u;
  return v | ((high & 0xFu) * 0x00204081u & 0x01010101u) << 2;
}
// The 6-bit sc of a superblock's 16-input sub-blocks 4c .. 4c + 3, a byte each (FmtQ3K::coef's).
inline uint glimmer_q3_scales(uint4 header, uint c) {
  const uint t = (c & 1) ? header.z : header.y;
  return ((t >> (4 * (c >> 1))) & 0x0F0F0F0Fu) | (((header.w >> (2 * c)) & 0x03030303u) << 4);
}
// The int8 codes of four unsigned 3-bit codes of a sub-block of 6-bit `sc`.
inline uint glimmer_q3_codes(uint u, uint sc) {
  const int s = int(sc & 63u) - 32;
  const uint a = uint(abs(s)), positive = uint(s > 0);
  return (u * a + ((128u - positive) - 4u * a) * 0x01010101u) ^ (0x80808080u ^ (positive * 0xFFFFFFFFu));
}
// Q2_K: value = d sc q - dmin mn of a 16-input sub-block's 4-bit sc and mn. sc q <= 45 is the code: a group's two
// K32 products chain in int32 and fold once with d (glimmer_q2k_tile). The mins take per superblock two
// half x half -> float products of K16 (eight sub-blocks each), the sub-blocks' mn against the rows' sa times their
// 16-input code sums (gguf_prefill_int8_quantize_sixteens) as a high and a low half, scaled by -dmin. Plane0 as
// Q3_K's; meta {d, dmin, 16 scale bytes: sc low nibble, mn high} a superblock (FmtQ2K).
struct GlimmerQ2K {
  static constant constexpr bool Mins = false;
  static constant constexpr uint Table = 0;
  static uint entry(uint) { return 0; }
};
template <class D> struct GlimmerChain {
  static constant constexpr bool value = false;
};
template <> struct GlimmerChain<GlimmerQ3K> {
  static constant constexpr bool value = true;
};
template <> struct GlimmerChain<GlimmerQ2K> {
  static constant constexpr bool value = true;
};

// Fills a format's table, threads `threads` of the threadgroup, each from `index`.
template <class D> inline void glimmer_kq_table(threadgroup uint *table, uint index, uint threads) {
  for (uint i = index; i < D::Table; i += threads) table[i] = D::entry(i);
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
// Whether glimmer_kq_tile publishes a group's coefficients in the half of the stage of its parity (IQ3_XXS, IQ2_XXS).
template <class D> struct GlimmerParity {
  static constant constexpr bool value = false;
};
template <> struct GlimmerParity<GlimmerIQ3XXS> {
  static constant constexpr bool value = true;
};
template <> struct GlimmerParity<GlimmerIQ2XXS> {
  static constant constexpr bool value = true;
};
// Whether glimmer_kq_tile's lanes read their runs' block coefficients straight from meta (Q4_0, Q5_0, Q4_1: an fp16
// d a block, column-contiguous), with no stage and no barrier, and whether at the start of each 32-input half (Q4_0)
// or once its codes are in b, beside its matmuls (Q5_0, Q4_1). On Glimmer's shapes at 2,048 and 512 rows (64-core
// M5 Ultra) Q4_0 took 4.0% and 4.2% less this way, 3.5% and 3.9% beside the matmuls; Q5_0 3.3% and 4.3% less, 2.6%
// and 3.1% at the half's start. The header-decoded formats lose: each lane decoding its eight columns' Q4_K headers
// took 53% more, the IQ formats' scales 9-28% more. Q4_1 took 2.2% and 2.5% less (its minimums stay staged).
template <class D> struct GlimmerDirect {
  static constant constexpr bool value = false, early = false;
};
template <> struct GlimmerDirect<GlimmerQ40> {
  static constant constexpr bool value = true, early = true;
};
template <> struct GlimmerDirect<GlimmerQ50> {
  static constant constexpr bool value = true, early = false;
};
template <> struct GlimmerDirect<GlimmerQ41> {
  static constant constexpr bool value = true, early = false;
};
// Stage words a simdgroup: the 32 columns' two block coefficients, and the mins' halves (4 words a column) and
// factors; GlimmerParity's coefficients twice; Q4_K a superblock's eight block coefficients (256 words), then its
// mins' halves and factors; GlimmerDirect's walks stage nothing but Q4_1's mins (Q4_0 and Q5_0 one unused word);
// Q3_K's -d and 16 sc (4 words) a column; Q2_K's d, four raw scale words (sc low nibbles, mn high) and -dmin a column.
template <class D> struct GlimmerStage {
  static constant constexpr uint words = is_same_v<D, GlimmerQ4K> ? 416
                                         : D::Mins                ? 224
                                         : GlimmerDirect<D>::value ? 1
                                         : GlimmerParity<D>::value ? 128
                                                                   : 64;
};
template <> struct GlimmerStage<GlimmerQ3K> {
  static constant constexpr uint words = 160;
};
template <> struct GlimmerStage<GlimmerQ2K> {
  static constant constexpr uint words = 192;
};
#define GLIMMER_KQ_STAGE_WORDS(D) GlimmerStage<D>::words

// A superblock's minimums of the simdgroup's 32 columns (stage: their halves, 4 words a column, then the factors)
// added to its sums: lane x supplies k = 4x .. 4x + 3 of the K16 product, block j = 4 (x & 1) + i, the high half of
// sa S where x < 2 and the low half where x >= 2.
inline void glimmer_kq_mins(device const uint4 *scale, ushort2 xy, uint superblock, threadgroup const uint *stage,
                            thread float (&sums)[2][16]) {
  using namespace mpp::tensor_ops;
  constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  auto a = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto b = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto h0 = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
  auto h1 = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
  const uint x = xy.x / 4;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const half4 v = as_type<half4>(((threadgroup const uint2 *)stage)[(xy.y + 8 * j) * 2 + (x & 1)]);
#pragma unroll
    for (int i = 0; i < 4; ++i) b[4 * j + i] = v[i];
  }
  const uint g0 = 4 * superblock + 2 * (x & 1);
  const float4 sa0 = as_type<float4>(scale[ulong(g0) * 16]), sa1 = as_type<float4>(scale[ulong(g0 + 1) * 16]);
  const uint4 sums0 = scale[ulong(g0) * 16 + 8], sums1 = scale[ulong(g0 + 1) * 16 + 8];
  // A lane's rows here are its rows of the product too, so each lane scales its sums back itself.
  const uint other = 4 * superblock + 2 * (1 - (x & 1));
  const float4 largest = max(max(sa0, sa1), max(as_type<float4>(scale[ulong(other) * 16]),
                                                as_type<float4>(scale[ulong(other + 1) * 16])));
  const GlimmerSumRange range[4] = {glimmer_sum_range(largest.x), glimmer_sum_range(largest.y),
                                    glimmer_sum_range(largest.z), glimmer_sum_range(largest.w)};
#pragma unroll
  for (int f = 0; f < 2; ++f) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int q = 2 * f + r;
      const float4 t = float4(sa0[q] * float(as_type<short2>(sums0[q]).x), sa0[q] * float(as_type<short2>(sums0[q]).y),
                              sa1[q] * float(as_type<short2>(sums1[q]).x), sa1[q] * float(as_type<short2>(sums1[q]).y));
      const float4 scaled = range[q].down * t;
      const half4 high = half4(scaled), v = x < 2 ? high : half4(scaled - float4(high));
#pragma unroll
      for (int i = 0; i < 4; ++i) a[4 * r + i] = v[i];
    }
    if (f) op.run(a, b, h1); else op.run(a, b, h0);
  }
  threadgroup const float4 *factors = (threadgroup const float4 *)(stage + 128);
  const float4 lo = factors[x], hi = factors[x + 4];
#pragma unroll
  for (int e = 0; e < 16; ++e) {
    const float c = e < 8 ? lo[e & 3] : hi[e & 3];
    sums[0][e] = fma(c * range[e / 4 % 2].up, h0[e], sums[0][e]);
    sums[1][e] = fma(c * range[2 + e / 4 % 2].up, h1[e], sums[1][e]);
  }
}

// A simdgroup's 32 rows by 32 columns of format D (GlimmerQ4K, GlimmerIQ3S, GlimmerIQ3XXS) on packed or nibble
// codes; `stage` is GLIMMER_KQ_STAGE_WORDS(D) words of its own, `table` D's filled table.
template <class D, GgufEpilogue Ep, class Out>
inline void glimmer_kq_tile(device const char *codes, device const float2 *scales, device const uchar *w0,
                            device const uchar *w1, device const uchar *meta, device Out *output,
                            device const bfloat *aux, PrefillInt8Shape p, uint2 tile, ushort lane,
                            threadgroup uint *stage, threadgroup const uint *table) {
  using namespace mpp::tensor_ops;
  constexpr uint T = QUANT_TILE_ROWS;
  constexpr auto set = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<set, execution_simdgroup> mul;
  auto a = mul.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto b = mul.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto acc0 = mul.template get_destination_cooperative_tensor<decltype(a), decltype(b), int32_t>();
  auto acc1 = mul.template get_destination_cooperative_tensor<decltype(a), decltype(b), int32_t>();
  const ushort2 xy = MatmulLaneQuads::at(lane);
  const uint x = xy.x / 4, col = tile.x * 32, groups = p.input_size / 64, k = p.plane_input_size;
  const ulong base = ulong(col / T) * (k / 32) * T + col % T;
  const ulong first = ulong(tile.y) * groups;
  device const uint4 *left = (device const uint4 *)codes + first * 128 + xy.y + 8 * x;
  device const uint4 *scale = (device const uint4 *)scales + first * 16 + xy.y;
  constexpr bool Direct = GlimmerDirect<D>::value, Superblock = is_same_v<D, GlimmerQ4K>;
  float sums[2][16] = {};
  for (uint g = 0; g < groups; ++g) {
    const float4 sa = as_type<float4>(scale[ulong(g) * 16]);
    const ulong record = base + ulong(2 * g) * T;
    // IQ3_XXS and IQ2_XXS publish a group's coefficients in the half of the stage of its parity (GlimmerParity). In
    // one place for every group, shader validation (64-core M5 Ultra, macOS 27) gave their bf16 kernels' 2,048-row
    // grids single 32-input blocks of a column with another coefficient, also with threadgroup barriers in place of
    // the simdgroup ones, in every run; without validation every run was right.
    threadgroup uint *coefficients = stage + (GlimmerParity<D>::value ? 64 * (g & 1) : 0);
    threadgroup const float4 *runs = (threadgroup const float4 *)coefficients;
    GlimmerBlocks own{};
    if constexpr (!Direct && !Superblock) own = D::blocks(w0, w1, meta, col + lane, g, k);
    float4 s0a, s0b, s1a, s1b;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      if constexpr (Direct && GlimmerDirect<D>::early) {
        const GlimmerRuns r = D::runs(meta, col + xy.x, 2 * g + h, k);
        if (h) { s1a = r.lo; s1b = r.hi; } else { s0a = r.lo; s0b = r.hi; }
      }
      const ulong rec = record + h * T + xy.y;
      uint2 weights[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) weights[j] = D::codes(w0, w1, rec + 8 * j, x, table);
      uint4 words[2];
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        words[u] = left[ulong(g) * 128 + 32 * (2 * h + u)];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const char4 v = as_type<char4>(weights[j][u]);
#pragma unroll
          for (int i = 0; i < 4; ++i) b[16 * u + 4 * j + i] = v[i];
        }
      }
      if constexpr (Direct && !GlimmerDirect<D>::early) {
        const GlimmerRuns r = D::runs(meta, col + xy.x, 2 * g + h, k);
        if (h) { s1a = r.lo; s1b = r.hi; } else { s0a = r.lo; s0b = r.hi; }
      }
#pragma unroll
      for (int f = 0; f < 2; ++f) {
#pragma unroll
        for (int u = 0; u < 2; ++u)
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            const char4 v = as_type<char4>(words[u][2 * f + r]);
#pragma unroll
            for (int i = 0; i < 4; ++i) a[8 * u + 4 * r + i] = v[i];
          }
        if (f) mul.run(a, b, acc1); else mul.run(a, b, acc0);
      }
      if constexpr (Superblock) {
        // Q4_K: once a superblock, after its first group's first products, each lane loads its column's header and
        // stages the eight block coefficients (words 32j + lane) and the minimums' halves and factor, which the four
        // groups and their fold read with no barrier of their own: one header load and two barriers a superblock in
        // place of five and ten, 2.6% and 2.5% less time on Glimmer's shapes at 2,048 and 512 rows (64-core M5
        // Ultra). Double-buffered with one barrier a superblock it saved 2.2% and 1.1%, also loaded at the
        // superblock's start 1.9% and 0.3%; a stage half a group by parity with one barrier saved nothing.
        if (!h) {
          if (g % 4 == 0) {
            const uint4 header = ((device const uint4 *)meta)[glimmer_record(col + lane, g / 4, k / 256)];
            simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
            for (ushort j = 0; j < 8; ++j) stage[32 * j + lane] = as_type<uint>(quant_k4_coef(header, j).s.x);
            const GlimmerMins m = GlimmerQ4K::mins(header);
            ((threadgroup uint4 *)(stage + 256))[lane] = m.halves;
            stage[256 + 128 + lane] = as_type<uint>(m.factor);
            simdgroup_barrier(mem_flags::mem_threadgroup);
          }
          threadgroup const float4 *blocks = (threadgroup const float4 *)(stage + 64 * (g % 4));
          s0a = blocks[x]; s0b = blocks[x + 4]; s1a = blocks[8 + x]; s1b = blocks[12 + x];
        }
      } else if constexpr (!Direct) {
        if (!h) {
          simdgroup_barrier(mem_flags::mem_threadgroup);
          coefficients[lane] = as_type<uint>(own.s0);
          coefficients[32 + lane] = as_type<uint>(own.s1);
          simdgroup_barrier(mem_flags::mem_threadgroup);
          s0a = runs[x]; s0b = runs[x + 4]; s1a = runs[8 + x]; s1b = runs[12 + x];
        }
      }
#pragma unroll
      for (int e = 0; e < 16; ++e) {
        const float s = h ? (e < 8 ? s1a[e & 3] : s1b[e & 3]) : (e < 8 ? s0a[e & 3] : s0b[e & 3]);
#pragma unroll
        for (int f = 0; f < 2; ++f)
          sums[f][e] = fma(sa[2 * f + (e / 4 % 2)] * s, float(f ? acc1[e] : acc0[e]), sums[f][e]);
      }
    }
    if constexpr (D::Mins) {
      if (g % 4 == 3) {
        if constexpr (Superblock) {
          glimmer_kq_mins(scale, xy, g / 4, stage + 256, sums);
        } else {
          // Q4_1's lanes each stage their column's halves: read straight into the K16 operand, shader validation
          // (macOS 27) lost them and the sums came out wrong, though every run without it kept the same bits.
          const GlimmerMins m = D::mins(meta, col + lane, g / 4, k);
          simdgroup_barrier(mem_flags::mem_threadgroup);
          ((threadgroup uint4 *)(stage + 64))[lane] = m.halves;
          stage[64 + 128 + lane] = as_type<uint>(m.factor);
          simdgroup_barrier(mem_flags::mem_threadgroup);
          glimmer_kq_mins(scale, xy, g / 4, stage + 64, sums);
        }
      }
    }
  }
#pragma unroll
  for (int f = 0; f < 2; ++f)
#pragma unroll
    for (int e = 0; e < 16; ++e) {
      const uint2 offset = MatmulLaneQuads::offset(e, kInt8Runs);
      const uint row = tile.y * 32 + xy.y + f * 16 + offset.y;
      if (row >= p.rows) continue;
      const ulong out = ulong(row) * p.out_stride + p.out_offset + col + xy.x + offset.x;
      output[out] = gguf_epilogue<Ep, Out>(sums[f][e], aux, out);
    }
}

// Q3_K's walk (GlimmerQ3K): each lane stages its column's -d and the 16 sc of its superblock in `stage` (160 words)
// once a superblock, from the header it loaded in the last step of the superblock before, beside its matmuls; the
// 64-input group's two K32 products chain and fold once, with the rows' scales loaded in the group's last step too.
// Against staging the group's -d and four sc each group from a header loaded there, 3.1% less time at 2048 rows and
// 2.9% at 512 (64-core M5 Ultra); staged once a superblock from a header loaded where it is staged, 13% more, and the
// header loaded a step or a group earlier gained less. The same products in the same order, so the same bits.
template <GgufEpilogue Ep, class Out>
inline void glimmer_q3k_tile(device const char *codes, device const float2 *scales, device const uchar *w0,
                             device const uchar *w1, device const uchar *meta, device Out *output,
                             device const bfloat *aux, PrefillInt8Shape p, uint2 tile, ushort lane,
                             threadgroup uint *stage) {
  using namespace mpp::tensor_ops;
  constexpr auto set = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto add =
      matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<set, execution_simdgroup> first;
  matmul2d<add, execution_simdgroup> then;
  auto a = then.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto b = then.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto acc0 = then.template get_destination_cooperative_tensor<decltype(a), decltype(b), int32_t>();
  auto acc1 = then.template get_destination_cooperative_tensor<decltype(a), decltype(b), int32_t>();
  constexpr uint T = QUANT_TILE_ROWS;
  const ushort2 xy = MatmulLaneQuads::at(lane);
  const uint x = xy.x / 4, col = tile.x * 32, groups = p.input_size / 64, k = p.plane_input_size;
  const ulong base = ulong(col / T) * (k / 32) * T + col % T;
  const ulong rows = ulong(tile.y) * groups;
  device const uint4 *left = (device const uint4 *)codes + rows * 128 + xy.y + 8 * x;
  device const uint4 *scale = (device const uint4 *)scales + rows * 16 + xy.y;
  device const ushort *low = (device const ushort *)w0;
  device const uint4 *headers = (device const uint4 *)meta;
  threadgroup const float4 *fold = (threadgroup const float4 *)stage;
  uint4 header = groups ? headers[glimmer_record(col + lane, 0, k / 256)] : uint4(0);
  float sums[2][16] = {};
  for (uint g = 0; g < groups; ++g) {
    const ulong record = base + ulong(2 * g) * T;
    if (g % 4 == 0) {
      simdgroup_barrier(mem_flags::mem_threadgroup);
      stage[lane] = as_type<uint>(-float(as_type<half>(ushort(header.x))));
#pragma unroll
      for (uint c = 0; c < 4; ++c) stage[32 + 32 * c + lane] = glimmer_q3_scales(header, c);
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup const uint *subscales = stage + 32 + 32 * (g % 4);
    float4 sa;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const ulong rec = record + h * T + xy.y;
      uint2 weights[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint bits = low[(rec + 8 * j) * 4 + x], high = w1[(rec + 8 * j) * 4 + x],
                   sc = subscales[xy.y + 8 * j] >> (16 * h);
        weights[j] = uint2(glimmer_q3_codes(glimmer_q3_bytes(bits & 0xFF, high), sc),
                           glimmer_q3_codes(glimmer_q3_bytes(bits >> 8, high >> 4), sc >> 8));
      }
      uint4 words[2];
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        words[u] = left[ulong(g) * 128 + 32 * (2 * h + u)];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const char4 v = as_type<char4>(weights[j][u]);
#pragma unroll
          for (int i = 0; i < 4; ++i) b[16 * u + 4 * j + i] = v[i];
        }
      }
      if (h) {
        sa = as_type<float4>(scale[ulong(g) * 16]);
        if (g % 4 == 3 && g + 1 < groups) header = headers[glimmer_record(col + lane, (g + 1) / 4, k / 256)];
      }
#pragma unroll
      for (int f = 0; f < 2; ++f) {
#pragma unroll
        for (int u = 0; u < 2; ++u)
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            const char4 v = as_type<char4>(words[u][2 * f + r]);
#pragma unroll
            for (int i = 0; i < 4; ++i) a[8 * u + 4 * r + i] = v[i];
          }
        if (h) {
          if (f) then.run(a, b, acc1); else then.run(a, b, acc0);
        } else {
          if (f) first.run(a, b, acc1); else first.run(a, b, acc0);
        }
      }
    }
    const float4 s0 = fold[x], s1 = fold[x + 4];
#pragma unroll
    for (int e = 0; e < 16; ++e) {
      const float s = e < 8 ? s0[e & 3] : s1[e & 3];
#pragma unroll
      for (int f = 0; f < 2; ++f)
        sums[f][e] = fma(sa[2 * f + (e / 4 % 2)] * s, float(f ? acc1[e] : acc0[e]), sums[f][e]);
    }
  }
#pragma unroll
  for (int f = 0; f < 2; ++f)
#pragma unroll
    for (int e = 0; e < 16; ++e) {
      const uint2 offset = MatmulLaneQuads::offset(e, kInt8Runs);
      const uint row = tile.y * 32 + xy.y + f * 16 + offset.y;
      if (row >= p.rows) continue;
      const ulong out = ulong(row) * p.out_stride + p.out_offset + col + xy.x + offset.x;
      output[out] = gguf_epilogue<Ep, Out>(sums[f][e], aux, out);
    }
}

// Q2_K's walk (GlimmerQ2K): each lane stages its column's d, its superblock's four scale words as they are (sc the low
// nibbles, mn the high) and -dmin in `stage` (192 words) once a superblock, and the lanes take the sc and mn they need
// from those words; `sixteens` the rows' 16-input code sums. Against staging d and the group's sc each group and the
// mn as halves at a superblock's last group, 1.0% less time at 2048 rows and 0.9% at 512 (64-core M5 Ultra); loaded
// a superblock ahead the same, the rows' scales or the mins' sums loaded in the last step 2-10% more. The same
// products in the same order, so the same bits.
template <GgufEpilogue Ep, class Out>
inline void glimmer_q2k_tile(device const char *codes, device const float2 *scales, device const uint *sixteens,
                             device const uchar *w0, device const uchar *meta, device Out *output,
                             device const bfloat *aux, PrefillInt8Shape p, uint2 tile, ushort lane,
                             threadgroup uint *stage) {
  using namespace mpp::tensor_ops;
  constexpr auto set = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto add =
      matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<set, execution_simdgroup> first;
  matmul2d<add, execution_simdgroup> then;
  auto a = then.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto b = then.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto acc0 = then.template get_destination_cooperative_tensor<decltype(a), decltype(b), int32_t>();
  auto acc1 = then.template get_destination_cooperative_tensor<decltype(a), decltype(b), int32_t>();
  constexpr auto hset = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto hadd =
      matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<hset, execution_simdgroup> hfirst;
  matmul2d<hadd, execution_simdgroup> hthen;
  auto ha = hthen.template get_left_input_cooperative_tensor<half, half, float>();
  auto hb = hthen.template get_right_input_cooperative_tensor<half, half, float>();
  auto h0 = hthen.template get_destination_cooperative_tensor<decltype(ha), decltype(hb), float>();
  auto h1 = hthen.template get_destination_cooperative_tensor<decltype(ha), decltype(hb), float>();
  constexpr uint T = QUANT_TILE_ROWS;
  const ushort2 xy = MatmulLaneQuads::at(lane);
  const uint x = xy.x / 4, col = tile.x * 32, groups = p.input_size / 64, k = p.plane_input_size;
  const ulong base = ulong(col / T) * (k / 32) * T + col % T;
  const ulong rows = ulong(tile.y) * groups;
  device const uint4 *left = (device const uint4 *)codes + rows * 128 + xy.y + 8 * x;
  device const uint4 *scale = (device const uint4 *)scales + rows * 16 + xy.y;
  device const uint4 *sums16 = (device const uint4 *)sixteens + rows * 16 + xy.y;
  device const ushort *low = (device const ushort *)w0;
  device const uint *m = (device const uint *)meta;
  threadgroup const float4 *fold = (threadgroup const float4 *)stage;
  threadgroup const uint *raw = stage + 32;
  threadgroup const float4 *factors = (threadgroup const float4 *)(stage + 160);
  float sums[2][16] = {};
  for (uint g = 0; g < groups; ++g) {
    const float4 sa = as_type<float4>(scale[ulong(g) * 16]);
    const ulong record = base + ulong(2 * g) * T;
    if (g % 4 == 0) {
      const ulong unit = glimmer_record(col + lane, g / 4, k / 256) * 5;
      const uint dm = m[unit];
      uint own[4];
#pragma unroll
      for (uint w = 0; w < 4; ++w) own[w] = m[unit + 1 + w];
      simdgroup_barrier(mem_flags::mem_threadgroup);
      stage[lane] = as_type<uint>(float(as_type<half>(ushort(dm))));
#pragma unroll
      for (uint w = 0; w < 4; ++w) stage[32 + 32 * w + lane] = own[w];
      stage[160 + lane] = as_type<uint>(-float(as_type<half>(ushort(dm >> 16))));
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup const uint *subscales = raw + 32 * (g % 4);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const ulong rec = record + h * T + xy.y;
      uint2 weights[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint bits = low[(rec + 8 * j) * 4 + x], sc = (subscales[xy.y + 8 * j] & 0x0F0F0F0Fu) >> (16 * h);
        weights[j] = uint2(glimmer_q3_bytes(bits & 0xFF, 0) * (sc & 0xFF), glimmer_q3_bytes(bits >> 8, 0) * ((sc >> 8) & 0xFF));
      }
      uint4 words[2];
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        words[u] = left[ulong(g) * 128 + 32 * (2 * h + u)];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const char4 v = as_type<char4>(weights[j][u]);
#pragma unroll
          for (int i = 0; i < 4; ++i) b[16 * u + 4 * j + i] = v[i];
        }
      }
#pragma unroll
      for (int f = 0; f < 2; ++f) {
#pragma unroll
        for (int u = 0; u < 2; ++u)
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            const char4 v = as_type<char4>(words[u][2 * f + r]);
#pragma unroll
            for (int i = 0; i < 4; ++i) a[8 * u + 4 * r + i] = v[i];
          }
        if (h) {
          if (f) then.run(a, b, acc1); else then.run(a, b, acc0);
        } else {
          if (f) first.run(a, b, acc1); else first.run(a, b, acc0);
        }
      }
    }
    const float4 s0 = fold[x], s1 = fold[x + 4];
#pragma unroll
    for (int e = 0; e < 16; ++e) {
      const float s = e < 8 ? s0[e & 3] : s1[e & 3];
#pragma unroll
      for (int f = 0; f < 2; ++f)
        sums[f][e] = fma(sa[2 * f + (e / 4 % 2)] * s, float(f ? acc1[e] : acc0[e]), sums[f][e]);
    }
    if (g % 4 == 3) {
      float4 largest = sa;
#pragma unroll
      for (uint i = 1; i < 4; ++i) largest = max(largest, as_type<float4>(scale[ulong(g - i) * 16]));
      const GlimmerSumRange range[4] = {glimmer_sum_range(largest.x), glimmer_sum_range(largest.y),
                                        glimmer_sum_range(largest.z), glimmer_sum_range(largest.w)};
      // Lane x supplies k = 4x .. 4x + 3 of each K16 product: sub-blocks 8 pass + 4 (x & 1) + i, those of group
      // 4 superblock + 2 pass + (x & 1), the high half of sa S where x < 2 and the low half where x >= 2.
#pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint mn = (raw[32 * (2 * pass + (x & 1)) + xy.y + 8 * j] >> 4) & 0x0F0F0F0Fu;
          const half4 v = half4(half(mn & 0xFF), half((mn >> 8) & 0xFF), half((mn >> 16) & 0xFF), half(mn >> 24));
#pragma unroll
          for (int i = 0; i < 4; ++i) hb[4 * j + i] = v[i];
        }
        const uint gg = g - 3 + 2 * pass + (x & 1);
        const float4 sg = as_type<float4>(scale[ulong(gg) * 16]);
        const uint4 low16 = sums16[ulong(gg) * 16], high16 = sums16[ulong(gg) * 16 + 8];
#pragma unroll
        for (int f = 0; f < 2; ++f) {
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            const int q = 2 * f + r;
            const short2 s01 = as_type<short2>(low16[q]), s23 = as_type<short2>(high16[q]);
            const float4 t = range[q].down * sg[q] * float4(float(s01.x), float(s01.y), float(s23.x), float(s23.y));
            const half4 high = half4(t), v = x < 2 ? high : half4(t - float4(high));
#pragma unroll
            for (int i = 0; i < 4; ++i) ha[4 * r + i] = v[i];
          }
          if (pass) {
            if (f) hthen.run(ha, hb, h1); else hthen.run(ha, hb, h0);
          } else {
            if (f) hfirst.run(ha, hb, h1); else hfirst.run(ha, hb, h0);
          }
        }
      }
      const float4 lo = factors[x], hi = factors[x + 4];
#pragma unroll
      for (int e = 0; e < 16; ++e) {
        const float c = e < 8 ? lo[e & 3] : hi[e & 3];
        sums[0][e] = fma(c * range[e / 4 % 2].up, h0[e], sums[0][e]);
        sums[1][e] = fma(c * range[2 + e / 4 % 2].up, h1[e], sums[1][e]);
      }
    }
  }
#pragma unroll
  for (int f = 0; f < 2; ++f)
#pragma unroll
    for (int e = 0; e < 16; ++e) {
      const uint2 offset = MatmulLaneQuads::offset(e, kInt8Runs);
      const uint row = tile.y * 32 + xy.y + f * 16 + offset.y;
      if (row >= p.rows) continue;
      const ulong out = ulong(row) * p.out_stride + p.out_offset + col + xy.x + offset.x;
      output[out] = gguf_epilogue<Ep, Out>(sums[f][e], aux, out);
    }
}
