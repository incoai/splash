#pragma once
// The int8-activation tile for the formats it decodes (QUANT_PREFILL_INT8_FORMATS: MLX affine 4-, 5- and 8-bit weights
// in groups of 64 or 128 and Q8_0), which the dense prefill GEMMs (kernels/prefill/gguf_prefill_int8.metal) and the MoE
// experts' prefill passes (kernels/shared/moe_int8.metal) run: see gguf_prefill_int8.metal for its arithmetic and
// fragment schedules.
#include "metal/abi/Gguf.h"
#include "metal/kernels/common/gguf_tile.h"

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
using namespace metal;

// What a tile reads and writes: K inputs a row, `rows` rows of codes from the codes' start (the scales' row stride
// storage_rows), destination rows of out_stride columns from out_offset on, and planes of plane_input_size inputs a
// row.
struct PrefillInt8Shape {
  uint input_size, rows, storage_rows, out_stride, out_offset, plane_input_size;
};

constant constexpr int kInt8FragM = 16, kInt8FragN = 32, kInt8FragK = 16, kInt8RowFrags = 2, kInt8Elements = 16;

// This lane's (column, row) in matmul2d's int8 16x16 fragment layout, the operands' and the destination's, which
// gguf-projection checks on each family. Taking the destination's from get_multidimensional_index instead loads each
// element's scales alone: up to 25% more time (16-core M5 Pro, measured).
inline short2 prefill_int8_coord(ushort lane) {
  const short qid = lane >> 2;
  return short2(((qid & 2) | (lane & 1)) * 4, (qid & 4) | ((lane >> 1) & 3));
}

// Four 5-bit codes: the step's nibbles and the fifth bits of chunk byte `b` at slots {0, 4, 1, 5} (or, shifted by
// two, {2, 6, 3, 7}) moved to bit 4 of each byte.
inline uint prefill_int8_fifth(uint b) {
  return ((b & 1u) | ((b & 0x10u) << 4) | ((b & 2u) << 15) | ((b & 0x20u) << 19)) << 4;
}

// A tile of GGUF_PREFILL_INT8_SIMDGROUPS simdgroups, each 32 rows (two 16-row fragments) by 32 columns, at (column
// tile, row tile) `tile`, its sums times `scale` (an expert pass's expert scale, moe_int8.metal) before the epilogue,
// of weights in format F (GGUF_FMT_*, one of QUANT_PREFILL_INT8_FORMATS).
template <uint F, GgufEpilogue Ep>
inline void prefill_int8_tile(device const char *codes, device const float2 *scales, device const uchar *w0,
                              device const uchar *w1, device const uchar *meta, device bfloat *output,
                              device const bfloat *aux, PrefillInt8Shape p, uint2 tile, ushort lane,
                              ushort simd_group, float scale = 1.0f) {
  using namespace mpp::tensor_ops;
  // The codes' width; an affine format's group of 64 or 128 holds one s and z, Q8_0's 32-groups a d each.
  constexpr bool kAffine = quant_affine_format(F);
  constexpr int BITS = kAffine ? int(quant_affine_bits(F)) : 8;
  constexpr uint kMetaGroups = kQuantFormats[F].meta_groups;
  constexpr uint kMetaShift = kMetaGroups == 4 ? 1u : 0u;
  static_assert(!kAffine || kMetaGroups == 2 || kMetaGroups == 4,
                "int8 affine prefill expects 64- or 128-element weight groups");
  constexpr int BM = kInt8RowFrags * kInt8FragM, BN = GGUF_TILE_COLUMNS;
  static_assert(BN == kInt8FragN * GGUF_PREFILL_INT8_SIMDGROUPS, "the simdgroups cover the column tile");
  static_assert(BM == GGUF_PREFILL_INT8_ROWS, "a simdgroup holds the tile's rows");
  constexpr uint T = QUANT_TILE_ROWS;
  const int K = int(p.input_size), M = int(p.rows), groups = K / GGUF_PREFILL_INT8_GROUP;
  const uint plane_groups32 = p.plane_input_size / 32, plane_units = plane_groups32 / kMetaGroups;
  const int row_base = int(tile.y) * BM, col_base = int(tile.x) * BN + simd_group * kInt8FragN;
  const short2 coord = prefill_int8_coord(lane);
  const int cx = coord.x >> 2;

  constexpr auto desc = matmul2d_descriptor(kInt8FragM, kInt8FragN, kInt8FragK, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto desc_set = matmul2d_descriptor(kInt8FragM, kInt8FragN, kInt8FragK, false, true, false,
                                                matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  matmul2d<desc_set, execution_simdgroup> op_set;
  auto ct_a = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto ct_b = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto acc0 = op.template get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), int32_t>();
  auto acc1 = op.template get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), int32_t>();

  float cf[kInt8RowFrags][kInt8Elements];
#pragma unroll
  for (int i = 0; i < kInt8RowFrags; ++i)
#pragma unroll
    for (int e = 0; e < kInt8Elements; ++e) cf[i][e] = 0.0f;

  // The lane's weight column n_lane + 8 (q & 1) + 16 (q >> 1) for right-operand run q, all in one plane tile (a
  // 64-column tile never straddles one), its record record0 of 32-group 0, a 32-group T records further on.
  const uint n_lane = uint(col_base + coord.y);
  const ulong record0 = ulong(n_lane / T) * plane_groups32 * T + n_lane % T;
  // Meta (s, z as bf16 in one uint) of the lane's destination columns n_run + 16h + j: 4 consecutive records (an
  // affine format's; Q8_0's d are halves).
  const uint n_run = uint(col_base + coord.x);
  device const uint *ml = (device const uint *)(meta) + ulong(n_run / T) * plane_units * T + n_run % T;
  const int m_base = row_base + coord.y;
  // An affine format's fold of activation group g: its int32 sums times s and the scales of the lane's four rows,
  // plus z times their scales times their codes' sums, with the s, z of the lane's two runs of four columns (meta
  // unit g for 64-element weight groups, g >> 1 for 128-element groups). The tile multiplies 8-bit codes q as
  // q - 128, so theirs take z + 128 s: s q + z = s (q - 128) + (z + 128 s).
  const auto affine_fold = [&](int g) __attribute__((always_inline)) {
    const ulong u = ulong(g >> kMetaShift) * T;
    const uint4 mv0 = *((device const uint4 *)(ml + u));
    const uint4 mv1 = *((device const uint4 *)(ml + u + 16));
    float2 sa[kInt8RowFrags][2];
#pragma unroll
    for (int i = 0; i < kInt8RowFrags; ++i)
#pragma unroll
      for (int r = 0; r < 2; ++r)
        sa[i][r] = scales[ulong(g) * p.storage_rows + min(m_base + i * kInt8FragM + r * 8, M - 1)];
#pragma unroll
    for (int e = 0; e < kInt8Elements; ++e) {
      const int r = (e & 7) >> 2;
      const uint mt = (e >> 3) ? mv1[e & 3] : mv0[e & 3];
      const float s = float(as_type<bfloat>(ushort(mt & 0xFFFF))), bias = float(as_type<bfloat>(ushort(mt >> 16)));
      const float z = BITS == 8 ? fma(128.0f, s, bias) : bias;
      cf[0][e] = fma(sa[0][r].x * s, float(acc0[e]), fma(z, sa[0][r].y, cf[0][e]));
      cf[1][e] = fma(sa[1][r].x * s, float(acc1[e]), fma(z, sa[1][r].y, cf[1][e]));
    }
  };

  if constexpr (BITS == 8) {
    // Q8_0's planes, which af8g64 and af8g128 keep their codes in: records of 32 codes, chunk c at bytes 8c .. 8c + 7
    // (slots 8c .. 8c + 7). Steps 2h and 2h + 1 of a 64-input group take its 32-group h alone, lane column x its chunk
    // x, chunk slots {0, 4, 1, 5} in the even step and {2, 6, 3, 7} in the odd one, which the quantizer's order holds
    // at 32h + 8x + 4 (t & 1) (prefill_int8_position). Q8_0's codes are int8, and each 32-group's int32 sums fold into
    // fp32 with its half d; affine 8-bit codes are unsigned, run as q - 128 (their top bit flipped), and each 64-input
    // group's four steps sum before its affine fold (two consecutive 64-input groups share one meta unit in af8g128).
    device const uchar *wq = w0 + record0 * 32 + 8 * cx;
    device const half *mq = (device const half *)(meta) + ulong(n_run / T) * plane_groups32 * T + n_run % T;
    constexpr uint flip = kAffine ? 0x80808080u : 0u;
    for (int g = 0; g < groups; ++g) {
      float sa[kInt8RowFrags][2];
      if constexpr (!kAffine) {
#pragma unroll
        for (int i = 0; i < kInt8RowFrags; ++i)
#pragma unroll
          for (int r = 0; r < 2; ++r)
            sa[i][r] = scales[ulong(g) * p.storage_rows + min(m_base + i * kInt8FragM + r * 8, M - 1)].x;
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const ulong g32 = ulong(2 * g + h) * T;
        uint2 wv[4];
#pragma unroll
        for (int q = 0; q < 4; ++q)
          wv[q] = *((device const uint2 *)(wq + (g32 + (q & 1) * 8 + (q >> 1) * 16) * 32)) ^ flip;
#pragma unroll
        for (int t = 0; t < 2; ++t) {
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const char4 lo = as_type<char4>(wv[q].x), hi = as_type<char4>(wv[q].y);
            const int base = (q >> 1) * 8 + (q & 1) * 4;
            ct_b[base + 0] = t ? lo.z : lo.x; ct_b[base + 1] = t ? hi.z : hi.x;
            ct_b[base + 2] = t ? lo.w : lo.y; ct_b[base + 3] = t ? hi.w : hi.y;
          }
#pragma unroll
          for (int hf = 0; hf < kInt8RowFrags; ++hf) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
              const int m = min(m_base + hf * kInt8FragM + r * 8, M - 1);
              const ulong at = ulong(m) * K + g * GGUF_PREFILL_INT8_GROUP + 32 * h + cx * 8 + t * 4;
              const char4 quad = as_type<char4>(*((device const uint *)(codes + at)));
              ct_a[r * 4 + 0] = quad.x; ct_a[r * 4 + 1] = quad.y; ct_a[r * 4 + 2] = quad.z; ct_a[r * 4 + 3] = quad.w;
            }
            // A fold's first step sets its sums: each Q8_0 32-group's, an affine group's first.
            if (t == 0 && (!kAffine || h == 0)) {
              if (hf == 0) op_set.run(ct_a, ct_b, acc0); else op_set.run(ct_a, ct_b, acc1);
            } else {
              if (hf == 0) op.run(ct_a, ct_b, acc0); else op.run(ct_a, ct_b, acc1);
            }
          }
        }
        if constexpr (!kAffine) {
          // The 32-group's d of the lane's two runs of four columns.
          const half4 d0 = *((device const half4 *)(mq + g32)), d1 = *((device const half4 *)(mq + g32 + 16));
#pragma unroll
          for (int e = 0; e < kInt8Elements; ++e) {
            const int r = (e & 7) >> 2;
            const float d = float((e >> 3) ? d1[e & 3] : d0[e & 3]);
            cf[0][e] = fma(sa[0][r] * d, float(acc0[e]), cf[0][e]);
            cf[1][e] = fma(sa[1][r] * d, float(acc1[e]), cf[1][e]);
          }
        }
      }
      if constexpr (kAffine) affine_fold(g);
    }
  } else {
    // MLX affine 4/5-bit: plane0 records of 16 bytes, plane1 of 4; the lane reads bytes 8 (x & 1) .. +7 of 32-group
    // 2g + (x >> 1). Kept out of the 8-bit branch so formats without plane1 (which bind meta in w1) never form
    // out-of-bounds plane1 addresses under shader validation.
    device const uchar *wl0 = w0 + record0 * 16 + 8 * (cx & 1);
    device const uchar *wl1 = w1 + record0 * 4 + 2 * (cx & 1);
    const int h32 = cx >> 1;
    for (int g = 0; g < groups; ++g) {
      const ulong g32 = ulong(2 * g + h32) * T;
      uint2 wv[4];
      uint hb[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int off = (q & 1) * 8 + (q >> 1) * 16;
        wv[q] = *((device const uint2 *)(wl0 + (g32 + off) * 16));
        if (BITS == 5) hb[q] = *((device const ushort *)(wl1 + (g32 + off) * 4));
      }
#pragma unroll
      for (int t = 0; t < 4; ++t) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          uint bits = (wv[q][t >> 1] >> (4 * (t & 1))) & 0x0f0f0f0fu;
          if (BITS == 5) bits |= prefill_int8_fifth((hb[q] >> (8 * (t >> 1) + 2 * (t & 1))) & 0xFFu);
          const char4 quad = as_type<char4>(bits);
          const int base = (q >> 1) * 8 + (q & 1) * 4;
          ct_b[base + 0] = quad.x; ct_b[base + 1] = quad.y; ct_b[base + 2] = quad.z; ct_b[base + 3] = quad.w;
        }
#pragma unroll
        for (int hf = 0; hf < kInt8RowFrags; ++hf) {
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            const int m = min(m_base + hf * kInt8FragM + r * 8, M - 1);
            const ulong at = ulong(m) * K + g * GGUF_PREFILL_INT8_GROUP + cx * 16 + t * 4;
            const char4 quad = as_type<char4>(*((device const uint *)(codes + at)));
            ct_a[r * 4 + 0] = quad.x; ct_a[r * 4 + 1] = quad.y; ct_a[r * 4 + 2] = quad.z; ct_a[r * 4 + 3] = quad.w;
          }
          if (t == 0) { if (hf == 0) op_set.run(ct_a, ct_b, acc0); else op_set.run(ct_a, ct_b, acc1); }
          else { if (hf == 0) op.run(ct_a, ct_b, acc0); else op.run(ct_a, ct_b, acc1); }
        }
      }
      affine_fold(g);
    }
  }
#pragma unroll
  for (int i = 0; i < kInt8RowFrags; ++i)
#pragma unroll
    for (int e = 0; e < kInt8Elements; ++e) {
      const int m = m_base + i * kInt8FragM + ((e & 7) >> 2) * 8;
      if (m >= M) continue;
      const ulong o = ulong(m) * p.out_stride + p.out_offset + n_run + (e & 3) + 16 * (e >> 3);
      output[o] = gguf_epilogue<Ep>(cf[i][e] * scale, aux, o);
    }
}
