#pragma once
// The int8 tile of QUANT_PREFILL_INT8_BYTE_FORMATS, whose codes a product takes as they lie in the planes. The simdgroups
// of a threadgroup share rows and columns, so that all but the first to read a code find it in the core's cache.
#include "metal/abi/Gguf.h"
#include "metal/kernels/common/gguf_prefill_int8_tile.h"

// Groups of 32 inputs between two barriers, which keep a threadgroup's simdgroups within reach of the same cache lines.
constant constexpr int kInt8ByteSpan = 64;

// The codes of a lane's rows y, y + 8, y + 16 and y + 24 at its inputs x to x + 3, and 16 on.
struct Int8ByteRows { uint4 t0, t1; };

// Sums 32 rows by 32 columns over `groups` groups of 32 inputs. load_scales(g) gives what gguf_int8_tiles_scale has for
// load_rows(g)'s rows; `weights` and `meta` point at the lane's first.
template <uint F, class LoadRows, class LoadScales, class Store>
__attribute__((always_inline)) inline void prefill_int8_byte_sums(LoadRows load_rows, LoadScales load_scales,
                                                                  device const uint2 *weights, device const uchar *meta,
                                                                  int groups, ushort2 coord, Store store) {
  using namespace mpp::tensor_ops;
  constexpr bool Affine = quant_affine_format(F);
  constexpr int Fold = quant_prefill_int8_inputs(F) / 32;  // products of 32 inputs under one scale
  constexpr auto desc = matmul2d_descriptor(GGUF_FRAGMENT_ROWS, kInt8FragN, 32, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto desc_set = matmul2d_descriptor(GGUF_FRAGMENT_ROWS, kInt8FragN, 32, false, true, false,
                                                matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  matmul2d<desc_set, execution_simdgroup> op_set;
  auto ct_a = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto ct_b = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto acc0 = op.template get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), int32_t>();
  auto acc1 = op.template get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), int32_t>();
  float sums[kInt8RowFrags][kInt8Elements];
#pragma unroll
  for (int f = 0; f < kInt8RowFrags; ++f)
#pragma unroll
    for (int e = 0; e < kInt8Elements; ++e) sums[f][e] = 0.0f;

  // Named, as arrays would stay in memory, several times slower.
  struct Weights { uint2 q0, q1, q2, q3; };
  const auto load_weights = [&](int g) __attribute__((always_inline)) {
    device const uint2 *w = weights + g * int(QUANT_TILE_ROWS) * 4;
    return Weights{w[0], w[32], w[64], w[96]};
  };
  // One product a scale leaves the registers to load the next one's operands beside it, and its scales before it.
  constexpr bool Ahead = Fold == 1;
  Weights weights_ahead = {};
  Int8ByteRows rows_ahead = {};
  if (Ahead) weights_ahead = load_weights(0), rows_ahead = load_rows(0);
  const auto multiply = [&](int g, bool first) __attribute__((always_inline)) {
    const Int8ByteRows a = Ahead ? rows_ahead : load_rows(g);
    const Weights w = Ahead ? weights_ahead : load_weights(g);
    const int next = min(g + 1, groups - 1);
    if (Ahead) weights_ahead = load_weights(next), rows_ahead = load_rows(next);
    const auto place = [&](int column, uint2 chunk) __attribute__((always_inline)) {
      const uint2 q = Affine ? chunk ^ 0x80808080u : chunk;  // an unsigned code q enters as q - 128
      int8_put(ct_b, 4 * column, q.x);
      int8_put(ct_b, 16 + 4 * column, q.y);
    };
    place(0, w.q0); place(1, w.q1); place(2, w.q2); place(3, w.q3);
    int8_put(ct_a, 0, a.t0.x); int8_put(ct_a, 4, a.t0.y); int8_put(ct_a, 8, a.t1.x); int8_put(ct_a, 12, a.t1.y);
    if (first) op_set.run(ct_a, ct_b, acc0); else op.run(ct_a, ct_b, acc0);
    int8_put(ct_a, 0, a.t0.z); int8_put(ct_a, 4, a.t0.w); int8_put(ct_a, 8, a.t1.z); int8_put(ct_a, 12, a.t1.w);
    if (first) op_set.run(ct_a, ct_b, acc1); else op.run(ct_a, ct_b, acc1);
  };
  // The compiler spills the operands where a loop of one level tests for the barrier.
#pragma clang loop unroll(disable)
  for (int from = 0; from < groups; from += kInt8ByteSpan) {
    if (from) threadgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(disable)
    for (int g = from, end = min(from + kInt8ByteSpan, groups); g < end; g += Fold) {
      Int8Pair<float4> s, z = {float4(0.0f), float4(0.0f)};  // of the lane's columns
      float4 own, total = float4(0.0f);                      // its rows' scale, and that times their codes' sum
      // The rows' first: after the columns' they take af8g64's tile longer.
      const auto coefficients = [&]() __attribute__((always_inline)) {
        own = load_scales(g);
        if (Fold > 1) total = load_scales(g + 1);
        device const uchar *at = meta + g / Fold * int(QUANT_TILE_ROWS) * 2 * Fold;
        if constexpr (Affine) {
          device const uint4 *pairs = reinterpret_cast<device const uint4 *>(at);
          const uint4 a = pairs[0], b = pairs[4];
          s = {float4(as_type<bfloat4>(ushort4(a & 0xFFFFu))), float4(as_type<bfloat4>(ushort4(b & 0xFFFFu)))};
          z = {fma(128.0f, s.first, float4(as_type<bfloat4>(ushort4(a >> 16)))),
               fma(128.0f, s.second, float4(as_type<bfloat4>(ushort4(b >> 16))))};
        } else {
          device const half4 *run = reinterpret_cast<device const half4 *>(at);
          s = {float4(run[0]), float4(run[4])};
        }
      };
      if (Ahead) coefficients();
      multiply(g, true);
      if (Fold > 1) multiply(g + 1, false);
      if (!Ahead) coefficients();
      const auto fold = [&](int f, thread const auto &acc) __attribute__((always_inline)) {
#pragma unroll
        for (int e = 0; e < kInt8Elements; ++e) {
          const int r = 2 * f + e / 4 % 2;
          const float column = s[e / 8][e % 4],
                      sum = Fold > 1 ? fma(z[e / 8][e % 4], total[r], sums[f][e]) : sums[f][e];
          sums[f][e] = fma(own[r] * column, float(acc[e]), sum);
        }
      };
      fold(0, acc0);
      fold(1, acc1);
    }
  }
#pragma unroll
  for (int f = 0; f < kInt8RowFrags; ++f)
#pragma unroll
    for (ushort e = 0; e < kInt8Elements; ++e) {
      const uint2 offset = MatmulLaneQuads::offset(e, kInt8Runs);
      store(coord.y + f * GGUF_FRAGMENT_ROWS + offset.y, coord.x + offset.x, sums[f][e]);
    }
}
inline device const uint2 *prefill_int8_byte_weights(device const uchar *w0, uint column0, uint first, uint inputs,
                                                     ushort2 coord) {
  return reinterpret_cast<device const uint2 *>(w0) + quant_tile_index(column0 + coord.y, first, inputs / 32) * 4 +
         coord.x / 4;
}
template <uint F>
inline device const uchar *prefill_int8_byte_meta(device const uchar *meta, uint column0, uint first, uint inputs,
                                                  ushort2 coord) {
  constexpr uint Fold = quant_prefill_int8_inputs(F) / 32;
  return meta + quant_tile_index(column0 + coord.x, first / Fold, inputs / (32 * Fold)) * 2 * Fold;
}

// A simdgroup's tile at (column tile, row tile) `tile`; one past the chunk's rows waits with the others.
template <uint F, GgufEpilogue Ep, class Out>
inline void prefill_int8_byte_tile(device const char *row_codes, device const float2 *row_scales,
                                   device const uchar *w0, device const uchar *, device const uchar *meta,
                                   device Out *output, device const bfloat *aux, PrefillInt8Shape p, uint2 tile,
                                   Int8Team, ushort lane) {
  const uint column0 = tile.x * kInt8FragN, row0 = tile.y * GGUF_PREFILL_INT8_ROWS;
  const int groups = p.input_size / 32;
  if (row0 >= p.rows) {
    for (int from = kInt8ByteSpan; from < groups; from += kInt8ByteSpan) threadgroup_barrier(mem_flags::mem_none);
    return;
  }
  const ushort2 coord = MatmulLaneQuads::at(lane);
  device const uint4 *codes =
      reinterpret_cast<device const uint4 *>(row_codes) + gguf_int8_tiles_codes(groups, row0 + coord.y, coord.x) / 16;
  device const float4 *scales =
      reinterpret_cast<device const float4 *>(row_scales) + gguf_int8_tiles_scale(groups, row0 + coord.y, 0) / 4;
  prefill_int8_byte_sums<F>(
      [&](int g) __attribute__((always_inline)) { return Int8ByteRows{codes[g * 64], codes[g * 64 + 1]}; },
      [&](int g) __attribute__((always_inline)) { return scales[g * 8]; },
      prefill_int8_byte_weights(w0, column0, 0, p.plane_input_size, coord),
      prefill_int8_byte_meta<F>(meta, column0, 0, p.plane_input_size, coord), groups, coord,
      [&](uint row, uint column, float sum) __attribute__((always_inline)) {
        if (row0 + row >= p.rows) return;
        const ulong o = ulong(row0 + row) * p.out_stride + p.out_offset + column0 + column;
        output[o] = gguf_epilogue<Ep, Out>(sum, aux, o);
      });
}
