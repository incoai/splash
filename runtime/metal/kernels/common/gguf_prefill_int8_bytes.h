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
// load_rows(g)'s rows; `weights` and `meta` point at the lane's first. An `idle` simdgroup only waits with the others.
template <uint F, class LoadRows, class LoadScales, class Store>
__attribute__((always_inline)) inline void prefill_int8_byte_sums(LoadRows load_rows, LoadScales load_scales,
                                                                  device const uint2 *weights, device const uchar *meta,
                                                                  int groups, bool idle, ushort2 coord, Store store) {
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
  if (Ahead && !idle) weights_ahead = load_weights(0), rows_ahead = load_rows(0);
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
    for (int g = from, end = idle ? from : min(from + kInt8ByteSpan, groups); g < end; g += Fold) {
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

template <GgufEpilogue Ep, class Out, bool Pair>
__attribute__((always_inline)) inline void prefill_int8_store(const thread float (&sums)[kInt8RowFrags][kInt8Elements],
                                                              device Out *output, device const bfloat *aux,
                                                              PrefillInt8Shape p, uint row0, uint column0,
                                                              ushort2 coord, Int8Team team, ushort lane, bool idle) {
  if constexpr (Pair) {
    threadgroup bfloat *pair_buf =
        reinterpret_cast<threadgroup bfloat *>(team.sums) + team.row_slot * (GGUF_FRAGMENT_ROWS * kInt8FragN);
    for (int f = 0; f < kInt8RowFrags; ++f) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (!idle && team.member == 1) {
#pragma unroll
        for (ushort e = 0; e < kInt8Elements; ++e) pair_buf[e * 32 + lane] = bfloat(sums[f][e]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (!idle && team.member == 0) {
#pragma unroll
        for (ushort e = 0; e < kInt8Elements; ++e) {
          const uint2 offset = MatmulLaneQuads::offset(e, kInt8Runs);
          const uint m = row0 + coord.y + f * GGUF_FRAGMENT_ROWS + offset.y;
          if (m >= p.rows) continue;
          const ulong o = ulong(m) * p.out_stride + p.out_offset + column0 + coord.x + offset.x;
          const float v = float(bfloat(sums[f][e])) * splash_silu(float(pair_buf[e * 32 + lane]));
          output[o] = gguf_epilogue<Ep, Out>(v, aux, o);
        }
      }
    }
    return;
  }
  if (idle) return;
#pragma unroll
  for (int f = 0; f < kInt8RowFrags; ++f)
#pragma unroll
    for (ushort e = 0; e < kInt8Elements; ++e) {
      const uint2 offset = MatmulLaneQuads::offset(e, kInt8Runs);
      const uint m = row0 + coord.y + f * GGUF_FRAGMENT_ROWS + offset.y;
      if (m >= p.rows) continue;
      const ulong o = ulong(m) * p.out_stride + p.out_offset + column0 + coord.x + offset.x;
      output[o] = gguf_epilogue<Ep, Out>(sums[f][e], aux, o);
    }
}

// Direct-in-register Q4_K / Q5_K int8 prefill over Int8TileRows with 4 KB/strip FP32 cooperative scale staging.
template <uint F, GgufEpilogue Ep, class Out, bool Pair = false>
inline void prefill_int8_k4_tile(device const char *row_codes, device const float2 *row_scales,
                                 device const uchar *w0, device const uchar *w1, device const uchar *meta,
                                 device Out *output, device const bfloat *aux, PrefillInt8Shape p, uint2 tile,
                                 Int8Team team, ushort lane, bool read_ahead = true) {
  using namespace mpp::tensor_ops;
  constexpr bool kFive = F == GGUF_FMT_Q5K;
  const uint column0 = tile.x * kInt8FragN, row0 = tile.y * GGUF_PREFILL_INT8_ROWS;
  const int groups = p.input_size / 32, superblocks = groups / 8;
  const bool idle = row0 >= p.rows;
  const ushort2 coord = MatmulLaneQuads::at(lane);
  const ushort x = coord.x / 4;
  constexpr int kSbStage = 4;

  constexpr auto desc_set = matmul2d_descriptor(GGUF_FRAGMENT_ROWS, kInt8FragN, 32, false, true, false,
                                                matmul2d_descriptor::mode::multiply);
  matmul2d<desc_set, execution_simdgroup> op_set;
  auto ct_a = op_set.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto ct_b = op_set.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto acc = op_set.template get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), int32_t>();
  float sums[kInt8RowFrags][kInt8Elements];
#pragma unroll
  for (int f = 0; f < kInt8RowFrags; ++f)
#pragma unroll
    for (int e = 0; e < kInt8Elements; ++e) sums[f][e] = 0.0f;

  device const uint4 *codes =
      reinterpret_cast<device const uint4 *>(row_codes) + gguf_int8_tiles_codes(groups, row0 + coord.y, coord.x) / 16;
  device const float4 *scales =
      reinterpret_cast<device const float4 *>(row_scales) + gguf_int8_tiles_scale(groups, row0 + coord.y, 0) / 4;
  device const half4 *terms =
      reinterpret_cast<device const half4 *>(reinterpret_cast<device const uchar *>(row_scales) +
                                             gguf_prefill_int8_scale_bytes(p.input_size, p.storage_rows)) +
      gguf_int8_tiles_scale(groups, row0 + coord.y, 0) / 4;
  device const float4 *units =
      reinterpret_cast<device const float4 *>(reinterpret_cast<device const uchar *>(row_scales) +
                                              gguf_int8_tiles_units_offset(p.input_size, p.storage_rows)) +
      gguf_int8_tiles_scale(gguf_int8_tiles_units(p.input_size), row0 + coord.y, 0) / 4;
  device const uint *w0p =
      reinterpret_cast<device const uint *>(w0) + quant_tile_index(column0 + coord.y, 0, p.plane_input_size / 32) * 4 +
      x;
  device const uchar *w1p =
      kFive ? w1 + quant_tile_index(column0 + coord.y, 0, p.plane_input_size / 32) * 4 + x : nullptr;
  device const uint4 *headers =
      reinterpret_cast<device const uint4 *>(meta) + quant_tile_index(column0 + coord.y, 0, p.plane_input_size / 256);
  device const uint4 *lane_meta =
      reinterpret_cast<device const uint4 *>(meta) + quant_tile_index(column0 + lane, 0, p.plane_input_size / 256);

  threadgroup float4 *tg_s4 = team.k4_scales;
  threadgroup float *tg_s1 = reinterpret_cast<threadgroup float *>(tg_s4);

  struct GroupData {
    uint4 t0, t1, w;
    uchar4 h;
  };
  const auto load_group = [&](int g) __attribute__((always_inline)) {
    device const uint *w = w0p + g * int(QUANT_TILE_ROWS) * 4;
    uchar4 h = 0;
    if constexpr (kFive) {
      device const uchar *p1 = w1p + g * int(QUANT_TILE_ROWS) * 4;
      h = uchar4(p1[0], p1[32], p1[64], p1[96]);
    }
    return GroupData{codes[g * 64], codes[g * 64 + 1], uint4(w[0], w[32], w[64], w[96]), h};
  };

  GroupData ahead = {};
  if (read_ahead && !idle) ahead = load_group(0);

#pragma clang loop unroll(disable)
  for (int sb_from = 0; sb_from < superblocks; sb_from += kSbStage) {
    if (sb_from) threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = team.row_slot; s < kSbStage; s += team.stack) {
      const int sb = sb_from + int(s);
      if (sb < superblocks) {
        const uint4 h = lane_meta[sb * int(QUANT_TILE_ROWS)];
        const float d = float(as_type<half>(ushort(h.x)));
        const uint lo = h.y, hi = h.w;
#pragma unroll
        for (int j = 0; j < 4; ++j)
          tg_s1[(s * 8 + j) * kInt8FragN + lane] = d * float((lo >> (8 * j)) & 63u);
#pragma unroll
        for (int j = 0; j < 4; ++j)
          tg_s1[(s * 8 + 4 + j) * kInt8FragN + lane] =
              d * float(((hi >> (8 * j)) & 15u) | (((lo >> (8 * j + 6)) & 3u) << 4));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!idle) {
      const int g_from = sb_from * 8, g_end = min(g_from + kSbStage * 8, groups);
#pragma clang loop unroll(disable)
      for (int g = g_from; g < g_end; ++g) {
        const int gl = g - g_from;
        const GroupData cur = read_ahead ? ahead : load_group(g);
        const float4 sa = scales[g * 8];
        const float4 s0 = tg_s4[gl * 8 + x];
        const float4 s1 = tg_s4[gl * 8 + x + 4];
        if (read_ahead) ahead = load_group(min(g + 1, groups - 1));
#pragma unroll
        for (int col = 0; col < 4; ++col) {
          uint wlo = cur.w[col] & 0x0f0f0f0fu;
          uint whi = (cur.w[col] >> 4) & 0x0f0f0f0fu;
          if constexpr (kFive) {
            const uint fifths = prefill_int8_fifths(cur.h[col]);
            wlo |= prefill_int8_fifth(fifths, 0);
            whi |= prefill_int8_fifth(fifths, 1);
          }
          int8_put(ct_b, 4 * col, wlo);
          int8_put(ct_b, 16 + 4 * col, whi);
        }
        int8_put(ct_a, 0, cur.t0.x); int8_put(ct_a, 4, cur.t0.y); int8_put(ct_a, 8, cur.t1.x); int8_put(ct_a, 12, cur.t1.y);
        op_set.run(ct_a, ct_b, acc);
#pragma unroll
        for (int e = 0; e < kInt8Elements; ++e) {
          const float col_s = (e / 8 ? s1 : s0)[e % 4];
          sums[0][e] = fma(sa[e / 4 % 2] * col_s, float(acc[e]), sums[0][e]);
        }
        int8_put(ct_a, 0, cur.t0.z); int8_put(ct_a, 4, cur.t0.w); int8_put(ct_a, 8, cur.t1.z); int8_put(ct_a, 12, cur.t1.w);
        op_set.run(ct_a, ct_b, acc);
#pragma unroll
        for (int e = 0; e < kInt8Elements; ++e) {
          const float col_s = (e / 8 ? s1 : s0)[e % 4];
          sums[1][e] = fma(sa[2 + e / 4 % 2] * col_s, float(acc[e]), sums[1][e]);
        }
      }
      for (uint u = 0; u < kSbStage / 2; ++u)
        if (sb_from + int(2 * u) < superblocks)
          int8_stage_mins(headers, terms, units, uint(superblocks), x, uint(sb_from / 2) + u, sums);
    }
  }
  prefill_int8_store<Ep, Out, Pair>(sums, output, aux, p, row0, column0, coord, team, lane, idle);
}

// Zero-TG 4-bit int8 prefill (Q4K_UNIFORM, AF4G64) over coalesced Int8TilePairs64 with lockstep L1 cache sharing.
template <uint F, GgufEpilogue Ep, class Out, bool Pair = false>
inline void prefill_int8_4bit_tile(device const char *row_codes, device const float2 *row_scales,
                                   device const uchar *w0, device const uchar *w1, device const uchar *meta,
                                   device Out *output, device const bfloat *aux, PrefillInt8Shape p, uint2 tile,
                                   Int8Team team, ushort lane) {
  (void)w1;
  using namespace mpp::tensor_ops;
  constexpr bool kUniform = F == GGUF_FMT_Q4K_UNIFORM;
  const uint column0 = tile.x * kInt8FragN, row0 = tile.y * GGUF_PREFILL_INT8_ROWS;
  const int groups = p.input_size / 32;
  const bool idle = row0 >= p.rows;
  const ushort2 coord = MatmulLaneQuads::at(lane);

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

  device const uint4 *codes =
      reinterpret_cast<device const uint4 *>(row_codes) + gguf_int8_tiles_codes(groups, row0 + coord.y, coord.x) / 16;
  device const float4 *scales =
      reinterpret_cast<device const float4 *>(row_scales) + gguf_int8_tiles_scale(groups, row0 + coord.y, 0) / 4;
  device const uint *w0p =
      reinterpret_cast<device const uint *>(w0) + quant_tile_index(column0 + coord.y, 0, p.plane_input_size / 32) * 4 +
      coord.x / 4;
  device const uchar *af_meta =
      kUniform ? nullptr : meta + quant_tile_index(column0 + coord.x, 0, p.plane_input_size / 64) * 4;
  device const half2 *ku_meta =
      kUniform ? reinterpret_cast<device const half2 *>(meta) +
                     quant_tile_index(column0 + coord.x, 0, p.plane_input_size / 256)
               : nullptr;

  const auto load_w = [&](int g) __attribute__((always_inline)) {
    device const uint *w = w0p + g * int(QUANT_TILE_ROWS) * 4;
    return uint4(w[0], w[32], w[64], w[96]);
  };
  const auto run_group = [&](Int8ByteRows a, uint4 qw, bool first) __attribute__((always_inline)) {
#pragma unroll
    for (int col = 0; col < 4; ++col) {
      const uint word = qw[col];
      int8_put(ct_b, 4 * col, word & 0x0f0f0f0fu);
      int8_put(ct_b, 16 + 4 * col, (word >> 4) & 0x0f0f0f0fu);
    }
    int8_put(ct_a, 0, a.t0.x); int8_put(ct_a, 4, a.t0.y); int8_put(ct_a, 8, a.t1.x); int8_put(ct_a, 12, a.t1.y);
    if (first) op_set.run(ct_a, ct_b, acc0); else op.run(ct_a, ct_b, acc0);
    int8_put(ct_a, 0, a.t0.z); int8_put(ct_a, 4, a.t0.w); int8_put(ct_a, 8, a.t1.z); int8_put(ct_a, 12, a.t1.w);
    if (first) op_set.run(ct_a, ct_b, acc1); else op.run(ct_a, ct_b, acc1);
  };

#pragma clang loop unroll(disable)
  for (int from = 0; from < groups; from += kInt8ByteSpan) {
    if (from) threadgroup_barrier(mem_flags::mem_none);
    const int end = idle ? from : min(from + kInt8ByteSpan, groups);
#pragma clang loop unroll(disable)
    for (int g = from; g < end; g += 2) {
      run_group(Int8ByteRows{codes[g * 64], codes[g * 64 + 1]}, load_w(g), true);
      const float4 own = scales[g * 8];
      const float4 total = scales[(g + 1) * 8];
      device const uint4 *pairs =
          kUniform ? reinterpret_cast<device const uint4 *>(ku_meta + (g / 8) * int(QUANT_TILE_ROWS))
                   : reinterpret_cast<device const uint4 *>(af_meta + (g / 2) * int(QUANT_TILE_ROWS) * 4);
      const uint4 ma = pairs[0], mb = pairs[4];
      run_group(Int8ByteRows{codes[(g + 1) * 64], codes[(g + 1) * 64 + 1]}, load_w(g + 1), false);
      float4 sx0, sx1, sy0, sy1;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        if constexpr (kUniform) {
          const half2 ha = as_type<half2>(ma[c]), hb = as_type<half2>(mb[c]);
          sx0[c] = float(ha.x); sy0[c] = sx0[c] * float(ha.y);
          sx1[c] = float(hb.x); sy1[c] = sx1[c] * float(hb.y);
        } else {
          const bfloat2 ba = as_type<bfloat2>(ma[c]), bb = as_type<bfloat2>(mb[c]);
          sx0[c] = float(ba.x); sy0[c] = float(ba.y);
          sx1[c] = float(bb.x); sy1[c] = float(bb.y);
        }
      }
      const auto fold = [&](int f, thread const auto &acc) __attribute__((always_inline)) {
#pragma unroll
        for (int e = 0; e < kInt8Elements; ++e) {
          const float sx = (e / 8 ? sx1 : sx0)[e % 4];
          const float sy = (e / 8 ? sy1 : sy0)[e % 4];
          const int r = 2 * f + e / 4 % 2;
          sums[f][e] = fma(own[r] * sx, float(acc[e]), fma(sy, total[r], sums[f][e]));
        }
      };
      fold(0, acc0);
      fold(1, acc1);
    }
  }
  prefill_int8_store<Ep, Out, Pair>(sums, output, aux, p, row0, column0, coord, team, lane, idle);
}

// Compact cooperative stage for 4 Q6_K 32-groups (half a superblock, 128 inputs): 5,120 B per buffer (10,240 B double-buffered = 3 TGs/core).
struct Int8Q6KStage {
  uint4 codes[4 * 32 * 2];
  float4 scales[8 * 8];
};

// Double-buffered cooperative Q6_K int8 prefill: all 8 simdgroups populate half-groups; single acc, split lo/hi halves.
template <GgufEpilogue Ep, class Out>
inline void prefill_int8_q6k_tile(device const char *row_codes, device const float2 *row_scales,
                                  device const uchar *w0, device const uchar *w1, device const uchar *meta,
                                  device Out *output, device const bfloat *aux, PrefillInt8Shape p, uint2 tile,
                                  Int8Team team, ushort lane) {
  using namespace mpp::tensor_ops;
  const uint column0 = tile.x * kInt8FragN, row0 = tile.y * GGUF_PREFILL_INT8_ROWS;
  const uint groups = p.input_size / 32, steps = groups / 4;
  const bool idle = row0 >= p.rows;
  const ushort2 coord = MatmulLaneQuads::at(lane);
  const ushort x = coord.x / 4, y = coord.y;

  constexpr auto desc_set = matmul2d_descriptor(GGUF_FRAGMENT_ROWS, kInt8FragN, kInt8FragK, false, true, false,
                                                matmul2d_descriptor::mode::multiply);
  matmul2d<desc_set, execution_simdgroup> op_set;
  auto ct_a = op_set.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto ct_b = op_set.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto acc = op_set.template get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), int32_t>();
  float sums[kInt8RowFrags][kInt8Elements];
#pragma unroll
  for (int f = 0; f < kInt8RowFrags; ++f)
#pragma unroll
    for (int e = 0; e < kInt8Elements; ++e) sums[f][e] = 0.0f;

  device const uint4 *codes =
      reinterpret_cast<device const uint4 *>(row_codes) + gguf_int8_tiles_codes(groups, row0 + y, coord.x) / 16;
  device const float4 *scales =
      reinterpret_cast<device const float4 *>(row_scales) + gguf_int8_tiles_scale(groups, row0 + y, 0) / 4;
  const ulong lane_g = quant_tile_index(column0 + lane, 0, p.plane_input_size / 32);
  device uchar *lane_w0 = const_cast<device uchar *>(w0) + lane_g * FmtQ6K::P0;
  device uchar *lane_w1 = const_cast<device uchar *>(w1) + lane_g * FmtQ6K::P1;
  device const uchar *lane_meta =
      meta + quant_tile_index(column0 + lane, 0, p.plane_input_size / 256) * FmtQ6K::MetaBytes;

  threadgroup Int8Q6KStage *stages = reinterpret_cast<threadgroup Int8Q6KStage *>(team.k4_scales);
  const auto fill_stage = [&](uint step) __attribute__((always_inline)) {
    threadgroup Int8Q6KStage &st = stages[step & 1];
    threadgroup uint2 *st_codes = reinterpret_cast<threadgroup uint2 *>(st.codes);
    threadgroup float *st_sc = reinterpret_cast<threadgroup float *>(st.scales);
    const uint g_base = step * 4, sb = step >> 1, half_sb = step & 1;
    device const uchar *m = lane_meta + ulong(sb) * QUANT_TILE_ROWS * FmtQ6K::MetaBytes;
    const float d = float(*reinterpret_cast<device const half *>(m + 16));
    for (uint slot = team.row_slot; slot < 8; slot += team.stack) {
      const uint h = slot >> 1, half_c = slot & 1;
      const uint g = g_base + h;
      device uchar *p0 = lane_w0 + ulong(g) * QUANT_TILE_ROWS * FmtQ6K::P0;
      device uchar *p1 = lane_w1 + ulong(g) * QUANT_TILE_ROWS * FmtQ6K::P1;
#pragma unroll
      for (ushort dc = 0; dc < 2; ++dc) {
        const ushort c = ushort(half_c * 2 + dc);
        st_codes[h * 128 + (lane % 8) * 16 + c * 4 + lane / 8] =
            quant_int8_codes<FmtQ6K>(FmtQ6K::loadChunk(p0, p1, c));
      }
      const uint j = half_sb * 4 + h;
      st_sc[(2 * h + half_c) * kInt8FragN + lane] =
          d * float(reinterpret_cast<device const char *>(m)[2 * j + half_c]);
    }
  };

  fill_stage(0);

#pragma clang loop unroll(disable)
  for (uint step = 0; step < steps; ++step) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (step + 1 < steps) fill_stage(step + 1);
    if (idle) continue;
    threadgroup const Int8Q6KStage &stage = stages[step & 1];
    threadgroup const uint4 *weights = stage.codes + (y * 4 + x) * 2;
    const uint g_base = step * 4;
#pragma clang loop unroll(disable)
    for (uint h = 0; h < 4; ++h) {
      const uint at = g_base + h;
      const float4 sa = scales[at * 8];
      const uint4 b0 = weights[h * 64], b1 = weights[h * 64 + 1];
      {
        const uint4 t0 = codes[at * 64];
        const float4 s0 = stage.scales[(2 * h) * 8 + x], s1 = stage.scales[(2 * h) * 8 + x + 4];
        int8_put(ct_b, 0, b0.x); int8_put(ct_b, 4, b0.z); int8_put(ct_b, 8, b1.x); int8_put(ct_b, 12, b1.z);
        int8_put(ct_a, 0, t0.x); int8_put(ct_a, 4, t0.y);
        op_set.run(ct_a, ct_b, acc);
#pragma unroll
        for (int e = 0; e < kInt8Elements; ++e)
          sums[0][e] = fma(sa[e / 4 % 2] * (e / 8 ? s1 : s0)[e % 4], float(acc[e]), sums[0][e]);
        int8_put(ct_a, 0, t0.z); int8_put(ct_a, 4, t0.w);
        op_set.run(ct_a, ct_b, acc);
#pragma unroll
        for (int e = 0; e < kInt8Elements; ++e)
          sums[1][e] = fma(sa[2 + e / 4 % 2] * (e / 8 ? s1 : s0)[e % 4], float(acc[e]), sums[1][e]);
      }
      {
        const uint4 t1 = codes[at * 64 + 1];
        const float4 u0 = stage.scales[(2 * h + 1) * 8 + x], u1 = stage.scales[(2 * h + 1) * 8 + x + 4];
        int8_put(ct_b, 0, b0.y); int8_put(ct_b, 4, b0.w); int8_put(ct_b, 8, b1.y); int8_put(ct_b, 12, b1.w);
        int8_put(ct_a, 0, t1.x); int8_put(ct_a, 4, t1.y);
        op_set.run(ct_a, ct_b, acc);
#pragma unroll
        for (int e = 0; e < kInt8Elements; ++e)
          sums[0][e] = fma(sa[e / 4 % 2] * (e / 8 ? u1 : u0)[e % 4], float(acc[e]), sums[0][e]);
        int8_put(ct_a, 0, t1.z); int8_put(ct_a, 4, t1.w);
        op_set.run(ct_a, ct_b, acc);
#pragma unroll
        for (int e = 0; e < kInt8Elements; ++e)
          sums[1][e] = fma(sa[2 + e / 4 % 2] * (e / 8 ? u1 : u0)[e % 4], float(acc[e]), sums[1][e]);
      }
    }
  }
  if (idle) return;
#pragma unroll
  for (int f = 0; f < kInt8RowFrags; ++f)
#pragma unroll
    for (ushort e = 0; e < kInt8Elements; ++e) {
      const uint2 offset = MatmulLaneQuads::offset(e, kInt8Runs);
      const uint m = row0 + y + f * GGUF_FRAGMENT_ROWS + offset.y;
      if (m >= p.rows) continue;
      const ulong o = ulong(m) * p.out_stride + p.out_offset + column0 + coord.x + offset.x;
      output[o] = gguf_epilogue<Ep, Out>(sums[f][e], aux, o);
    }
}

// A simdgroup's tile at (column tile, row tile) `tile`; one past the chunk's rows waits with the others.
template <uint F, GgufEpilogue Ep, class Out>
inline void prefill_int8_byte_tile(device const char *row_codes, device const float2 *row_scales,
                                   device const uchar *w0, device const uchar *w1, device const uchar *meta,
                                   device Out *output, device const bfloat *aux, PrefillInt8Shape p, uint2 tile,
                                   Int8Team team, ushort lane, bool read_ahead = true) {
  if constexpr (F == GGUF_FMT_Q4K) {
    prefill_int8_k4_tile<F, Ep>(row_codes, row_scales, w0, w1, meta, output, aux, p, tile, team, lane, read_ahead);
  } else if constexpr (F == GGUF_FMT_Q6K) {
    prefill_int8_q6k_tile<Ep>(row_codes, row_scales, w0, w1, meta, output, aux, p, tile, team, lane);
  } else {
    const uint column0 = tile.x * kInt8FragN, row0 = tile.y * GGUF_PREFILL_INT8_ROWS;
    const int groups = p.input_size / 32;
    const ushort2 coord = MatmulLaneQuads::at(lane);
    device const uint4 *codes =
        reinterpret_cast<device const uint4 *>(row_codes) + gguf_int8_tiles_codes(groups, row0 + coord.y, coord.x) / 16;
    device const float4 *scales =
        reinterpret_cast<device const float4 *>(row_scales) + gguf_int8_tiles_scale(groups, row0 + coord.y, 0) / 4;
    prefill_int8_byte_sums<F>(
        [&](int g) __attribute__((always_inline)) { return Int8ByteRows{codes[g * 64], codes[g * 64 + 1]}; },
        [&](int g) __attribute__((always_inline)) { return scales[g * 8]; },
        prefill_int8_byte_weights(w0, column0, 0, p.plane_input_size, coord),
        prefill_int8_byte_meta<F>(meta, column0, 0, p.plane_input_size, coord), groups, row0 >= p.rows, coord,
        [&](uint row, uint column, float sum) __attribute__((always_inline)) {
          if (row0 + row >= p.rows) return;
          const ulong o = ulong(row0 + row) * p.out_stride + p.out_offset + column0 + column;
          output[o] = gguf_epilogue<Ep, Out>(sum, aux, o);
        });
  }
}
