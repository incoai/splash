#pragma once
#include "metal/kernels/common/glimmer_int8.h"
#include "metal/kernels/common/quant_formats.h"

// Muse Glimmer 1.5's formats that have no exact int8 walk worth taking (Projection::glimmerLossy: Q6_K, NVFP4, IQ2_XS,
// IQ2_S, IQ1_M, and Q5_K, Q5_1, IQ4_NL, IQ4_XS, MXFP4, IQ1_S, whose exact walks gained less than 5%) run the int8
// prefill tile on weights ROUNDED to 8 bits: a decode pass per chunk and
// projection writes each 64-input group of a weight column as 64 int8 codes and one fp32 scale into a transient
// scratch (LinearScratch::partials, LinearConfig::int8Lossy), which every projection of a chunk reuses; the tile then
// folds once a 64-input group. No copy of the weights persists.
//
// The rounding rule of a (column, 64-input group): w the format's fp32 values, as its decoder computes them
// (ane_ffn_gguf_values' order), amax = max |w|; scale = amax / 127 and code = rint(w * (127 / amax)), round half to
// even, both divisions correctly rounded; amax 0: scale 0 and codes 0. |code| <= 127.
//
// Scratch layout of a dispatch of C columns (its segments' columns in order) and K inputs: the codes as a Q8_0 plane
// 0 image, C * K bytes (record glimmer_record(n, unit, K / 32) of 32 bytes, chunk c = bytes 8c .. 8c + 7 holding
// elements 4c .. 4c + 3 and 16 + 4c .. 16 + 4c + 3: the packed activations' order), then the scales,
// float [glimmer_record(n, g, K / 64)].

inline ulong glimmer_lossy_bytes(uint columns, uint k) { return ulong(columns) * k + ulong(columns) * (k / 64) * 4; }

// The fp32 values of chunk c of a 32-input group: lo elements 4c .. 4c + 3, hi 16 + 4c .. 16 + 4c + 3.
template <class F>
inline void glimmer_lossy_chunk(typename F::Chunk q, QuantCoef k, thread float4 &lo, thread float4 &hi) {
#pragma clang fp reassociate(off)
  if constexpr (F::Kind == QuantLinear) {
    const uint4 pairs = F::codes(q);
    const float4 a = float4(pairs.x & 0xFFFFu, pairs.x >> 16, pairs.y & 0xFFFFu, pairs.y >> 16) - float(F::Zero),
                 b = float4(pairs.z & 0xFFFFu, pairs.z >> 16, pairs.w & 0xFFFFu, pairs.w >> 16) - float(F::Zero);
    if (F::Zero) {
      lo = a * k.s.x;
      hi = b * k.s.y;
    } else {
      lo = fma(a, float4(k.s.x), float4(k.m.x));
      hi = fma(b, float4(k.s.y), float4(k.m.y));
    }
  } else if constexpr (F::Kind == QuantCodebook) {
    const uchar4 v = as_type<uchar4>(F::indices(q));
    lo = float4(F::value(v.x & 15), F::value(v.x >> 4), F::value(v.y & 15), F::value(v.y >> 4)) * k.s.x;
    hi = float4(F::value(v.z & 15), F::value(v.z >> 4), F::value(v.w & 15), F::value(v.w >> 4)) * k.s.y;
  } else if constexpr (F::Kind == QuantGrid) {
    const uint2 grid = F::grid(q);
    const uint signs = F::signs(q);
    lo = float4(as_type<uchar4>(grid.x)) * k.s.x;
    hi = float4(as_type<uchar4>(grid.y)) * k.s.y;
    lo = select(lo, -lo, bool4(signs & 1, signs & 2, signs & 4, signs & 8));
    hi = select(hi, -hi, bool4(signs & 16, signs & 32, signs & 64, signs & 128));
  } else {
    static_assert(F::Kind == QuantLinear, "the lossy decode pass takes linear, codebook and grid formats");
  }
}

// Column n's 64-input group g of a segment of format F (its planes w0, w1, meta, `planeK` inputs a plane row) into
// the scratch at dispatch column `at`: codes `out` (C * K bytes) and `scales`.
template <class F>
inline void glimmer_lossy_decode(device uchar *w0, device uchar *w1, device uchar *meta, device uchar *out,
                                 device float *scales, uint n, uint at, uint g, uint k, uint planeK) {
#pragma clang fp reassociate(off)
  const uint units = planeK / 32;
  float4 v[2][4][2];
#pragma unroll
  for (uint h = 0; h < 2; ++h) {
    const uint unit = 2 * g + h;
    const ulong rec = quant_tile_index(n, unit, units);
    device uchar *p0 = w0 + rec * F::P0, *p1 = w1 + rec * F::P1;
    const typename F::Meta header =
        F::loadMeta(meta + quant_tile_index(n, unit / F::MetaGroups, units / F::MetaGroups) * F::MetaBytes);
    const typename F::Payload payload = F::load(p0, p1);
    QuantCoef c;
    if constexpr (F::ScaleInChunk) c = F::coef(header, F::chunk(payload, 0));
    else c = F::coef(header, ushort(unit % F::MetaGroups));
#pragma unroll
    for (ushort i = 0; i < 4; ++i) glimmer_lossy_chunk<F>(F::chunk(payload, i), c, v[h][i][0], v[h][i][1]);
  }
  float amax = 0.0f;
#pragma unroll
  for (uint h = 0; h < 2; ++h)
#pragma unroll
    for (uint i = 0; i < 4; ++i)
#pragma unroll
      for (uint e = 0; e < 2; ++e) {
        const float4 a = fabs(v[h][i][e]);
        amax = max(amax, max(max(a.x, a.y), max(a.z, a.w)));
      }
  const float inverse = amax > 0.0f ? precise::divide(127.0f, amax) : 0.0f;
  scales[glimmer_record(at, g, k / 64)] = precise::divide(amax, 127.0f);
#pragma unroll
  for (uint h = 0; h < 2; ++h) {
    device uint4 *rec = (device uint4 *)(out + glimmer_record(at, 2 * g + h, k / 32) * 32);
    uint words[8];
#pragma unroll
    for (uint i = 0; i < 4; ++i)
#pragma unroll
      for (uint e = 0; e < 2; ++e)
        words[2 * i + e] = as_type<uint>(char4(clamp(rint(v[h][i][e] * inverse), -127.0f, 127.0f)));
    rec[0] = uint4(words[0], words[1], words[2], words[3]);
    rec[1] = uint4(words[4], words[5], words[6], words[7]);
  }
}

// The tile on the scratch (Projection::glimmerLossy): the packed codes as Glimmer's Q8_0 walk takes them, each lane
// chunk x of its four columns' records, but a 64-input group's two K32 products chain in int32 and fold once with the
// rows' scales times the column's fp32 scale. A group's scales of a tile's 32 columns lie consecutive in the scratch
// (glimmer_record, 32 | QUANT_TILE_ROWS), so each lane reads its two runs of four (columns 4x and 16 + 4x on) straight
// from memory (16-byte aligned: the scratch's scales start at C * K bytes, a segment's at a multiple of 64 columns),
// with no stage and no barrier, in the group's last step beside its products: the quantization and tile took 16% less
// than with the staged scales, the whole pass with its decode 15% less at 2048 rows and 14% at 512 (64-core M5
// Ultra); loaded before the steps, after the first step or at the fold, 3-8% less. The same products in the same
// order, so the same bits. `q` and `f` the segment's codes and scales in the scratch.
template <GgufEpilogue Ep, class Out>
inline void glimmer_lossy_tile(device const char *codes, device const float2 *scales, device const uchar *q,
                               device const float *f, device Out *output, device const bfloat *aux,
                               PrefillInt8Shape p, uint2 tile, ushort lane) {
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
  const uint x = xy.x / 4, col = tile.x * 32, groups = p.input_size / 64, k = p.input_size;
  const ulong base = ulong(col / T) * (k / 32) * T + col % T;
  const ulong rows = ulong(tile.y) * groups;
  device const uint4 *left = (device const uint4 *)codes + rows * 128 + xy.y + 8 * x;
  device const uint4 *scale = (device const uint4 *)scales + rows * 16 + xy.y;
  // Column col + 4x of group 0: glimmer_record(col + 4x, g, groups) is run + g T.
  device const float *run = f + ulong(col / T) * groups * T + col % T + 4 * x;
  float sums[2][16] = {};
  for (uint g = 0; g < groups; ++g) {
    const float4 sa = as_type<float4>(scale[ulong(g) * 16]);
    const ulong record = base + ulong(2 * g) * T;
    device const float *runs = run + ulong(g) * T;
    float4 s0, s1;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const ulong rec = record + h * T + xy.y;
      uint2 weights[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) weights[j] = ((device const uint2 *)q)[4 * (rec + 8 * j) + x];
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
      for (int fr = 0; fr < 2; ++fr) {
#pragma unroll
        for (int u = 0; u < 2; ++u)
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            const char4 v = as_type<char4>(words[u][2 * fr + r]);
#pragma unroll
            for (int i = 0; i < 4; ++i) a[8 * u + 4 * r + i] = v[i];
          }
        if (h && !fr) {
          s0 = *((device const float4 *)runs);
          s1 = *((device const float4 *)(runs + 16));
        }
        if (h) {
          if (fr) then.run(a, b, acc1); else then.run(a, b, acc0);
        } else {
          if (fr) first.run(a, b, acc1); else first.run(a, b, acc0);
        }
      }
    }
#pragma unroll
    for (int e = 0; e < 16; ++e) {
      const float s = e < 8 ? s0[e & 3] : s1[e & 3];
#pragma unroll
      for (int fr = 0; fr < 2; ++fr)
        sums[fr][e] = fma(sa[2 * fr + (e / 4 % 2)] * s, float(fr ? acc1[e] : acc0[e]), sums[fr][e]);
    }
  }
#pragma unroll
  for (int fr = 0; fr < 2; ++fr)
#pragma unroll
    for (int e = 0; e < 16; ++e) {
      const uint2 offset = MatmulLaneQuads::offset(e, kInt8Runs);
      const uint row = tile.y * 32 + xy.y + fr * 16 + offset.y;
      if (row >= p.rows) continue;
      const ulong out = ulong(row) * p.out_stride + p.out_offset + col + xy.x + offset.x;
      output[out] = gguf_epilogue<Ep, Out>(sums[fr][e], aux, out);
    }
}
