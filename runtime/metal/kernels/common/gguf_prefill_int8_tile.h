#pragma once
// The int8-activation tile for the formats it decodes (QUANT_PREFILL_INT8_FORMATS: MLX affine 4-, 5- and 8-bit weights
// in groups of 64 and Q8_0), which the dense prefill GEMMs (kernels/prefill/gguf_prefill_int8.metal) and the MoE
// experts' prefill passes (kernels/shared/moe_int8.metal) run, walking K in int8_group_sums: see
// gguf_prefill_int8.metal for its arithmetic and fragment schedules.
#include "metal/abi/Gguf.h"
#include "metal/kernels/common/gguf_tile.h"
#include "metal/kernels/common/matmul_lanes.h"
#include "metal/kernels/common/quant_formats.h"

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
using namespace metal;

// What a tile reads and writes: K inputs a row, `rows` rows of codes from the codes' start (the scales' row stride
// storage_rows), destination rows of out_stride columns from out_offset on, and planes of plane_input_size inputs a
// row.
struct PrefillInt8Shape {
  uint input_size, rows, storage_rows, out_stride, out_offset, plane_input_size;
};

constant constexpr int kInt8FragN = 32, kInt8FragK = 16, kInt8RowFrags = 2, kInt8Elements = 16;
// The runs of four columns a row of a fragment's sums holds in a lane (MatmulLaneQuads).
constant constexpr ushort kInt8Runs = kInt8FragN / MatmulLaneQuads::Stride;

// The fifth bits of eight 5-bit codes, chunk byte `b` twice, four places apart, as prefill_int8_fifth takes them.
inline uint prefill_int8_fifths(uint b) { return b | (b << 4); }
// Four 5-bit codes: the step's nibbles and the fifth bits of the chunk byte at slots {0, 4, 1, 5}, or where `odd`
// {2, 6, 3, 7}, moved to bit 4 of each byte.
inline uint prefill_int8_fifth(uint fifths, int odd) {
  return ((fifths << (4 - 2 * odd)) | (fifths << (19 - 2 * odd))) & 0x10101010u;
}

// Int8 rows in device memory (ops::LinearInput::Int8, laid out as metal/abi/Gguf.h states), as int8_group_sums reads
// its rows: quad(m, at), the four codes of row m from its input `at` on, and scale(m, g), the scales of its 64-input
// group g, at row stride storage_rows. A row past `last` reads row `last`: a tile's rows past the codes' repeat the
// last, and the tile writes none of them.
struct Int8DeviceRows {
  device const char *codes;
  device const float2 *scales;
  uint input_size, storage_rows, last;
  char4 quad(uint m, uint at) const {
    return as_type<char4>(*((device const uint *)(codes + ulong(min(m, last)) * input_size + at)));
  }
  float2 scale(uint m, uint g) const { return scales[ulong(g) * storage_rows + min(m, last)]; }
};

// An affine lane consumes 16 consecutive code bytes a row in its four K16
// steps: Muse Glimmer 1.5's af4g64 walk loads them as one vector a group
// instead of four scalar loads, from the stock activation table.
struct Int8VectorRows {
  Int8DeviceRows source;
  uint4 words[4];
  void load(uint row, uint at) {
#pragma unroll
    for (uint r = 0; r < 4; ++r) {
      const ulong i = ulong(min(row + 8 * r, source.last)) * source.input_size + at;
      words[r] = *((device const uint4 *)(source.codes + i));
    }
  }
  char4 quad(uint m, uint at) const { return as_type<char4>(words[(m / 8) % 4][(at / 4) % 4]); }
  float2 scale(uint m, uint g) const { return source.scale(m, g); }
};

// A simdgroup's sums over the 64-input groups g_begin, g_begin + stride, ... below g_end of its 32 weight columns from
// column0 (in format F, GGUF_FMT_*, one of QUANT_PREFILL_INT8_FORMATS, from planes of plane_input_size inputs a row)
// by Fragments fragments of 16 rows from row0, into `sums` in the destination's layout: with (x, y) =
// MatmulLaneQuads::at(lane), the int8 operands' and the destination's lane, sums[f][e] is row row0 + y + 16 f and
// column column0 + x from MatmulLaneQuads::offset(e, kInt8Runs) on. The lane's codes and scales come through `rows`
// (Int8DeviceRows' quad and scale). Each group's int32 sums
// (each Q8_0 32-group's) fold into fp32 once, with its coefficients: an affine group's s and z, a Q8_0 one's d, and the
// rows' scales, which load as `Load` says (Int8Load). The bits are the same whenever they load.
//
// Muse Glimmer 1.5's uniform Q4_K takes a `stage`, GGUF_PREFILL_INT8_STAGE_WORDS of threadgroup memory of the
// simdgroup's own, for its superblocks' s and m; every other format none (Int8Unstaged).
struct Int8Unstaged {};
// Muse Glimmer 1.5's uniform Q4_K, of 16-byte headers or compacted (GGUF_FMT_Q4K_UNIFORM).
inline constexpr bool prefill_int8_uniform_q4k(uint format) {
  return format == GGUF_FMT_Q4K || format == GGUF_FMT_Q4K_UNIFORM;
}
// When int8_group_sums loads a group's coefficients. An affine format's: with the group's codes (Int8Early), beside
// its last step's matmuls once that step's codes are in the right operand (Int8LastStep), or at the fold, after the
// matmuls (Int8AtFold): a second round trip to memory every group, but holding no registers over them. Q8_0's rows'
// scales load with the codes, and each 32-group's d at its fold (Int8Early) or beside its last step (Int8LastStep).
// Loaded with the codes, the d took the 35B's
// projections 2-11% less time at most row counts and 10% more at 384 (32-core M5 Max), but failed gguf-projection's
// int8 section on the M6 under Metal shader validation, which loses stores to a thread's own arrays on macOS 27.0, in 6
// of 6 runs, against none of 6 at the fold.
enum Int8Load { Int8AtFold, Int8Early, Int8LastStep };
template <uint F, Int8Load Load, ushort Fragments, class Rows, class Stage = Int8Unstaged>
__attribute__((always_inline)) inline void int8_group_sums(device const uchar *w0, device const uchar *w1,
                                                           device const uchar *meta, uint plane_input_size,
                                                           uint column0, Rows rows, uint row0, uint g_begin,
                                                           uint g_end, uint stride, ushort lane,
                                                           thread float (&sums)[Fragments][kInt8Elements],
                                                           Stage stage = {}) {
  using namespace mpp::tensor_ops;
  static_assert(Fragments <= 2, "a fragment's int32 sums are acc0 or acc1");
  // The codes' width; an affine format's group of 64 holds one s and z, Q8_0's 32-groups a d each.
  constexpr bool kAffine = quant_affine_format(F);
  constexpr int BITS = prefill_int8_uniform_q4k(F) ? 4 : kAffine ? int(quant_affine_bits(F)) : 8;
  constexpr uint T = QUANT_TILE_ROWS;
  const uint plane_groups32 = plane_input_size / 32, plane_units = plane_input_size / GGUF_PREFILL_INT8_GROUP;
  // The lane's place, which its folds read the scales of: taking the destination's from get_multidimensional_index
  // instead loads each element's scales alone, up to 25% more time (16-core M5 Pro, measured).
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

  // The lane's weight column n_lane + 8 (q & 1) + 16 (q >> 1) for right-operand run q, all in one plane tile (a
  // 64-column tile never straddles one), its record record0 of 32-group 0, a 32-group T records further on. MLX
  // affine: plane0 records of 16 bytes, plane1 of 4; the lane reads bytes 8 (x & 1) .. +7 of 32-group 2g + (x >> 1).
  const uint n_lane = column0 + coord.y;
  const ulong record0 = ulong(n_lane / T) * plane_groups32 * T + n_lane % T;
  const ulong record = record0 + ulong(cx >> 1) * T;
  device const uchar *wl0 = w0 + record * 16 + 8 * (cx & 1);
  device const uchar *wl1 = w1 + record * 4 + 2 * (cx & 1);
  // Meta (s, z as bf16 in one uint) of the lane's destination columns n_run + 16h + j: 4 consecutive records (an
  // affine format's; Q8_0's d are halves).
  const uint n_run = column0 + coord.x;
  device const uint *ml = (device const uint *)(meta) + ulong(n_run / T) * plane_units * T + n_run % T;
  const uint m_base = row0 + coord.y;
  // A step of fragment f on the right operand, the lane's codes from input `at` of their rows on: those of its two
  // rows into the left operand, then the matmul, which sets the fragment's sums where `first`.
  const auto step = [&](int f, uint at, bool first) __attribute__((always_inline)) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const char4 quad = rows.quad(m_base + f * GGUF_FRAGMENT_ROWS + r * 8, at);
      ct_a[r * 4 + 0] = quad.x; ct_a[r * 4 + 1] = quad.y; ct_a[r * 4 + 2] = quad.z; ct_a[r * 4 + 3] = quad.w;
    }
    if (first) {
      if (f == 0) op_set.run(ct_a, ct_b, acc0); else op_set.run(ct_a, ct_b, acc1);
    } else {
      if (f == 0) op.run(ct_a, ct_b, acc0); else op.run(ct_a, ct_b, acc1);
    }
  };
  // What the fold of a group takes beside its int32 sums: the s, z of the lane's two runs of four columns (an affine
  // format's), and the scales of its rows. The runs are two names, not an array the fold indexes: the GPU compiler kept
  // that array in memory, at 3-4 times the tile's time.
  struct Coefficients {
    uint4 sz0, sz1;
    float2 sa[Fragments][2];
  };
  const auto coefficients = [&](uint g, thread Coefficients &c) __attribute__((always_inline)) {
    if constexpr (kAffine) {
      c.sz0 = *((device const uint4 *)(ml + ulong(g) * T));
      c.sz1 = *((device const uint4 *)(ml + ulong(g) * T + 16));
    }
#pragma unroll
    for (int f = 0; f < Fragments; ++f)
#pragma unroll
      for (int r = 0; r < 2; ++r) c.sa[f][r] = rows.scale(m_base + f * GGUF_FRAGMENT_ROWS + r * 8, g);
  };
  // An affine format's fold of a group: its int32 sums times s and the scales of the lane's rows, plus z times their
  // scales times their codes' sums. The tile multiplies 8-bit codes q as q - 128, so theirs take z + 128 s:
  // s q + z = s (q - 128) + (z + 128 s).
  const auto affine_fold = [&](thread const Coefficients &c) __attribute__((always_inline)) {
#pragma unroll
    for (int e = 0; e < kInt8Elements; ++e) {
      const int r = (e & 7) >> 2;
      const uint mt = (e >> 3) ? c.sz1[e & 3] : c.sz0[e & 3];
      const float s = float(as_type<bfloat>(ushort(mt & 0xFFFF))), bias = float(as_type<bfloat>(ushort(mt >> 16)));
      const float z = BITS == 8 ? fma(128.0f, s, bias) : bias;
#pragma unroll
      for (int f = 0; f < Fragments; ++f)
        sums[f][e] = fma(c.sa[f][r].x * s, float(f ? acc1[e] : acc0[e]), fma(z, c.sa[f][r].y, sums[f][e]));
    }
  };

  if constexpr (F == GGUF_FMT_Q4K_UNIFORM) {
    // Compacted uniform Q4_K (GGUF_FMT_Q4K_UNIFORM, FmtQ4KUniform): meta holds each column's fp32 pair (s, -m) of a
    // 256-input block, so the lane reads its runs' straight from memory, with no stage and no barrier, on vector rows.
    // It loads them in the group's last step, once wv's codes are in ct_b, beside that step's matmuls: 8.7% less time
    // on q4ku than the staged walk (20-core M5 Pro), 6.4% at 2048 rows and 6.9% at 512 (64-core M5 Ultra); loaded a
    // step earlier, or before the steps, they spilled registers. The same products in the same order, so the same bits.
    device const float2 *mq =
        (device const float2 *)meta + ulong(n_run / T) * (plane_input_size / 256) * T + n_run % T;
    for (uint g = g_begin; g < g_end; g += stride) {
      const ulong g32 = ulong(2 * g) * T;
      uint2 wv[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) wv[q] = *((device const uint2 *)(wl0 + (g32 + 8 * q) * 16));
      if constexpr (is_same<Rows, Int8VectorRows>::value) rows.load(m_base, g * 64 + cx * 16);
      Coefficients c;
      coefficients(g, c);
      device const float2 *mb = mq + ulong(g >> 2) * T;
      float4 p01, p23, q01, q23;
#pragma unroll
      for (int t = 0; t < 4; ++t) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const char4 quad = as_type<char4>((wv[q][t >> 1] >> (4 * (t & 1))) & 0x0f0f0f0fu);
          ct_b[q * 4] = quad.x; ct_b[q * 4 + 1] = quad.y; ct_b[q * 4 + 2] = quad.z; ct_b[q * 4 + 3] = quad.w;
        }
        if (t == 3) {
          p01 = *((device const float4 *)(mb));
          p23 = *((device const float4 *)(mb + 2));
          q01 = *((device const float4 *)(mb + 16));
          q23 = *((device const float4 *)(mb + 18));
        }
#pragma unroll
        for (int f = 0; f < Fragments; ++f) step(f, g * GGUF_PREFILL_INT8_GROUP + cx * 16 + t * 4, t == 0);
      }
#pragma unroll
      for (int e = 0; e < kInt8Elements; ++e) {
        const int r = (e & 7) >> 2;
        const float4 pair4 = (e >> 3) ? ((e & 2) ? q23 : q01) : ((e & 2) ? p23 : p01);
        const float s = (e & 1) ? pair4.z : pair4.x, z = (e & 1) ? pair4.w : pair4.y;
#pragma unroll
        for (int f = 0; f < Fragments; ++f)
          sums[f][e] = fma(c.sa[f][r].x * s, float(f ? acc1[e] : acc0[e]), fma(z, c.sa[f][r].y, sums[f][e]));
      }
    }
  } else if constexpr (prefill_int8_uniform_q4k(F)) {
    // Dense, unsplit only. The loader verified that every superblock's
    // 16-byte header repeats one pair eight times (the pairs it compacted
    // take the walk above). Each lane reads one column and shares its exact
    // fp32 coefficients across the four af4g64 products of the block.
    using Q4K = QuantQ4K<uint4>;
    device const typename Q4K::Meta *headers = (device const typename Q4K::Meta *)meta +
        ulong(column0 / T) * (plane_input_size / 256) * T + column0 % T + lane;
    // The block's pairs of the simdgroup's 32 columns lie in its stage, s at words 0-31 and m at 32-63, which each fold
    // reads its runs' from, rather than 16 shuffled values held over the block's matmuls: Muse Glimmer 1.5's
    // projections took 9-22% less time so at 2048 rows and 16-23% at 512 (64-core M5 Ultra). Staged on every GPU: a
    // walk that held them gave other fp32 bits, and a row's results must not depend on the device.
    static_assert(!is_same<Stage, Int8Unstaged>::value, "Q4_K's walk stages its coefficients");
    for (uint block = 0; block < g_end / 4; ++block) {
      const QuantCoef pair = Q4K::coef(headers[ulong(block) * T], 0);
      float4 s0, s1, z0, z1;
      simdgroup_barrier(mem_flags::mem_threadgroup);
      stage[lane] = as_type<uint>(pair.s.x);
      stage[32 + lane] = as_type<uint>(pair.m.x);
      simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(disable)
      for (uint g = 4 * block; g < 4 * block + 4; ++g) {
        uint2 wv[4];
#pragma unroll
        for (int q = 0; q < 4; ++q)
          wv[q] = *((device const uint2 *)(wl0 + (ulong(2 * g) * T + 8 * q) * 16));
        Coefficients c;
        coefficients(g, c);
#pragma unroll
        for (int t = 0; t < 4; ++t) {
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const char4 quad = as_type<char4>((wv[q][t >> 1] >> (4 * (t & 1))) & 0x0f0f0f0fu);
            ct_b[q * 4] = quad.x; ct_b[q * 4 + 1] = quad.y; ct_b[q * 4 + 2] = quad.z; ct_b[q * 4 + 3] = quad.w;
          }
#pragma unroll
          for (int f = 0; f < Fragments; ++f) step(f, g * GGUF_PREFILL_INT8_GROUP + cx * 16 + t * 4, t == 0);
        }
        threadgroup const float4 *staged = (threadgroup const float4 *)stage;
        s0 = staged[coord.x / 4];
        s1 = staged[coord.x / 4 + 4];
        z0 = staged[8 + coord.x / 4];
        z1 = staged[12 + coord.x / 4];
#pragma unroll
        for (int e = 0; e < kInt8Elements; ++e) {
          const int r = (e & 7) >> 2;
          const float s = (e >> 3) ? s1[e & 3] : s0[e & 3], z = (e >> 3) ? z1[e & 3] : z0[e & 3];
#pragma unroll
          for (int f = 0; f < Fragments; ++f)
            sums[f][e] = fma(c.sa[f][r].x * s, float(f ? acc1[e] : acc0[e]), fma(z, c.sa[f][r].y, sums[f][e]));
        }
      }
    }
  } else if constexpr (BITS == 8) {
    static_assert(kAffine ? Load == Int8AtFold : Load != Int8AtFold,
                  "af8g64's coefficients load at its fold, Q8_0's scales before its fold");
    // Q8_0's planes, which af8g64 keeps its codes in: records of 32 codes, chunk c at bytes 8c .. 8c + 7 (slots
    // 8c .. 8c + 7). Steps 2h and 2h + 1 of a 64-input group take its 32-group h alone, lane column x its chunk x,
    // chunk slots {0, 4, 1, 5} in the even step and {2, 6, 3, 7} in the odd one, which the codes' order holds at
    // 32h + 8x + 4 (t & 1) (gguf_int8_rows_position). Q8_0's codes are int8, and each 32-group's int32 sums fold into
    // fp32 with its half d; af8g64's are unsigned, run as q - 128 (their top bit flipped), and the group's four steps
    // sum before its affine fold.
    device const uchar *wq = w0 + record0 * 32 + 8 * cx;
    device const half *mq = (device const half *)(meta) + ulong(n_run / T) * plane_groups32 * T + n_run % T;
    constexpr uint flip = kAffine ? 0x80808080u : 0u;
    for (uint g = g_begin; g < g_end; g += stride) {
      Coefficients c;
      if constexpr (!kAffine) coefficients(g, c);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const ulong g32 = ulong(2 * g + h) * T;
        half4 d0, d1;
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
          // Q8_0's Int8LastStep: each d beside its 32-group's last step.
          if constexpr (!kAffine && Load == Int8LastStep) {
            if (t == 1) d0 = *((device const half4 *)(mq + g32)), d1 = *((device const half4 *)(mq + g32 + 16));
          }
          // A fold's first step sets its sums: each Q8_0 32-group's, an affine group's first.
#pragma unroll
          for (int f = 0; f < Fragments; ++f)
            step(f, g * GGUF_PREFILL_INT8_GROUP + 32 * h + cx * 8 + t * 4, t == 0 && (!kAffine || h == 0));
        }
        if constexpr (!kAffine) {
          // The 32-group's d of the lane's two runs of four columns.
          if constexpr (Load == Int8Early)
            d0 = *((device const half4 *)(mq + g32)), d1 = *((device const half4 *)(mq + g32 + 16));
#pragma unroll
          for (int e = 0; e < kInt8Elements; ++e) {
            const int r = (e & 7) >> 2;
            const float d = float((e >> 3) ? d1[e & 3] : d0[e & 3]);
#pragma unroll
            for (int f = 0; f < Fragments; ++f)
              sums[f][e] = fma(c.sa[f][r].x * d, float(f ? acc1[e] : acc0[e]), sums[f][e]);
          }
        }
      }
      if constexpr (kAffine) {
        coefficients(g, c);
        affine_fold(c);
      }
    }
  } else {
    for (uint g = g_begin; g < g_end; g += stride) {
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
      Coefficients c;
      if constexpr (is_same<Rows, Int8VectorRows>::value) rows.load(m_base, g * 64 + cx * 16);
      if constexpr (Load == Int8Early) coefficients(g, c);
#pragma unroll
      for (int t = 0; t < 4; ++t) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          uint bits = (wv[q][t >> 1] >> (4 * (t & 1))) & 0x0f0f0f0fu;
          if (BITS == 5) bits |= prefill_int8_fifth(hb[q][t >> 1], t & 1);
          const char4 quad = as_type<char4>(bits);
          const int base = (q >> 1) * 8 + (q & 1) * 4;
          ct_b[base + 0] = quad.x; ct_b[base + 1] = quad.y; ct_b[base + 2] = quad.z; ct_b[base + 3] = quad.w;
        }
        if constexpr (Load == Int8LastStep) {
          if (t == 3) coefficients(g, c);
        }
#pragma unroll
        for (int f = 0; f < Fragments; ++f) step(f, g * GGUF_PREFILL_INT8_GROUP + cx * 16 + t * 4, t == 0);
      }
      if constexpr (Load == Int8AtFold) coefficients(g, c);
      affine_fold(c);
    }
  }
}

// When the dense prefill GEMMs load a group's coefficients (Int8Load). Early, af4g64's, whose
// projections of the 27B take 10-19% less time so at 512 and 2048 rows and 3-20% less at 96-256 (32-core M5 Max). On
// the 12-core M6 its gate/up takes 2-14% less, and its down projection (K 17408) up to 17% less from 192 rows, but
// 7-12% more at 80, 96 and 160, of 3 and 5 row tiles. Stacked whole (ops::int8PrefillStack), as they run there, and at
// the widths that stand for 14 to 20 cores, those take 22% less to 6% more than the late tile; at 24 cores' width the
// loss is gone unstacked; at their last step or at the fold they took 5-15% more time at 512 and 2048 rows (64-core M5
// Ultra). Held over the matmuls the coefficients take registers: af5g64, which holds four words of codes more, took up
// to 30% more time with them, but loaded at its last step 5% less at 2048 rows and 7% less at 512 than at the fold;
// af8g64's took 3-5% more early and 40-55% more at its last step. Q8_0's d beside its last step (Int8LastStep): 4-5%
// less time at 80-192 rows, 2-3% at 256-384, 0-2% at 512 and 2048, 1% more at 1024 (64-core M5 Ultra); its rows'
// scales loaded beside the group's first step too took 4-7% less at 512 and 2048 and up to 23% less at 128 and 256,
// but 17-23% more at 160 and 192 (K 19968).
inline constexpr Int8Load prefill_int8_load(uint format) {
  if (!quant_affine_format(format)) return Int8LastStep;
  return quant_affine_bits(format) == 4 ? Int8Early : quant_affine_bits(format) == 5 ? Int8LastStep : Int8AtFold;
}

// A simdgroup's tile of GGUF_PREFILL_INT8_ROWS rows (two 16-row fragments) by kInt8FragN columns at (column tile, row
// tile) `tile`, of weights in format F (GGUF_FMT_*, one of QUANT_PREFILL_INT8_FORMATS), into rows of the destination's
// type, with Q4_K's stage (int8_group_sums).
template <uint F, Int8Load Load, GgufEpilogue Ep, bool Vector = false, class Out, class Stage = Int8Unstaged>
inline void prefill_int8_tile(device const char *codes, device const float2 *scales, device const uchar *w0,
                              device const uchar *w1, device const uchar *meta, device Out *output,
                              device const bfloat *aux, PrefillInt8Shape p, uint2 tile, ushort lane,
                              Stage stage = {}) {
  constexpr int BM = kInt8RowFrags * GGUF_FRAGMENT_ROWS;
  static_assert(GGUF_TILE_COLUMNS == kInt8FragN * GGUF_PREFILL_INT8_SIMDGROUPS, "the simdgroups cover a column tile");
  static_assert(BM == GGUF_PREFILL_INT8_ROWS, "a simdgroup holds the tile's rows");
  const uint row_base = tile.y * BM, col_base = tile.x * kInt8FragN;
  float cf[kInt8RowFrags][kInt8Elements];
  const Int8DeviceRows input{codes, scales, p.input_size, p.storage_rows, p.rows - 1};
  if constexpr (Vector)
    int8_group_sums<F, Load>(w0, w1, meta, p.plane_input_size, col_base, Int8VectorRows{input, {}}, row_base, 0,
                              p.input_size / GGUF_PREFILL_INT8_GROUP, 1, lane, cf, stage);
  else
    int8_group_sums<F, Load>(w0, w1, meta, p.plane_input_size, col_base, input, row_base, 0,
                              p.input_size / GGUF_PREFILL_INT8_GROUP, 1, lane, cf, stage);
  const ushort2 coord = MatmulLaneQuads::at(lane);
  const uint m_base = row_base + coord.y, n_run = col_base + coord.x;
#pragma unroll
  for (int i = 0; i < kInt8RowFrags; ++i)
#pragma unroll
    for (ushort e = 0; e < kInt8Elements; ++e) {
      const uint2 offset = MatmulLaneQuads::offset(e, kInt8Runs);
      const uint m = m_base + i * GGUF_FRAGMENT_ROWS + offset.y;
      if (m >= p.rows) continue;
      const ulong o = ulong(m) * p.out_stride + p.out_offset + n_run + offset.x;
      output[o] = gguf_epilogue<Ep, Out>(cf[i][e], aux, o);
    }
}
