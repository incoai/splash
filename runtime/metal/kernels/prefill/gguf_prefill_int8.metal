// The int8 prefill tile's kernels (LinearTile::GgufPrefillInt8) and the quantizers of its rows.
#include "metal/abi/Gguf.h"
#include "metal/abi/HyperConnection.h"
#include "metal/kernels/common/gguf_prefill_int8_stage.h"
#include "metal/kernels/common/gguf_prefill_int8_bytes.h"
#include "metal/kernels/common/gguf_prefill_int8_tile.h"
#include "metal/kernels/common/gguf_segments.h"
#include "metal/kernels/common/gguf_tile.h"
#include "metal/kernels/common/int8_activations.h"
#include "metal/kernels/common/row_walk.h"

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
using namespace metal;

// Simdgroup s of threadgroup (b, r) writes pair b * GGUF_PREFILL_INT8_QUANTIZE_SIMDGROUPS + s of each of its rows.
template <bool ByRow>
kernel void gguf_prefill_int8_quantize(device const bfloat *input [[buffer(0)]], device char *codes [[buffer(1)]],
                                       device float2 *scales [[buffer(2)]],
                                       constant GgufPrefillInt8QuantizeParams &p [[buffer(3)]],
                                       uint2 tid [[threadgroup_position_in_grid]],
                                       ushort lane [[thread_index_in_simdgroup]],
                                       ushort simd_group [[simdgroup_index_in_threadgroup]]) {
  constexpr uint Rows = GGUF_PREFILL_INT8_QUANTIZE_ROWS;
  const uint span = tid.x * GGUF_PREFILL_INT8_QUANTIZE_SIMDGROUPS + simd_group, groups = p.input_size / GGUF_PREFILL_INT8_GROUP;
  if (2 * span >= groups) return;
  const uint g = 2 * span + lane / 16;
  for (uint row = tid.y * Rows, end = min(row + Rows, p.rows); row < end; ++row) {
    const ulong group = ulong(row) * p.input_size + g * GGUF_PREFILL_INT8_GROUP;
    device const bfloat *x = input + group;
    const ulong at = ByRow ? ulong(row) * groups + g : ulong(g) * p.storage_rows + row;
    const float term =
        Int8Rows::write<ByRow>([x](uint i) { return x[i]; }, g < groups, reinterpret_cast<device uint *>(codes + group),
                               reinterpret_cast<device uint2 *>(scales) + at, lane);
    if (ByRow && lane % 8 == 0 && g < groups)
      reinterpret_cast<device bfloat *>(scales + ulong(groups) * p.storage_rows)
          [4 * (ulong(row) * gguf_prefill_int8_row_terms(p.input_size) + span) + lane / 8] = bfloat(term);
  }
}
template [[host_name("gguf_prefill_int8_quantize")]] kernel decltype(gguf_prefill_int8_quantize<false>)
    gguf_prefill_int8_quantize<false>;
template [[host_name("gguf_prefill_int8_quantize_by_row")]] kernel decltype(gguf_prefill_int8_quantize<false>)
    gguf_prefill_int8_quantize<true>;

// Group-major [g][f][r][y][x] uint2 nibble-pair codes and [g][f][y] float4 scales+sums quantizer for Q4_K GgufMatrixInt8.
kernel void gguf_prefill_int8_quantize_g32_pairs(device const bfloat *input [[buffer(0)]],
                                                 device uint *codes [[buffer(1)]],
                                                 device uint2 *scales [[buffer(2)]],
                                                 constant GgufPrefillInt8QuantizeParams &p [[buffer(3)]],
                                                 uint2 tid [[threadgroup_position_in_grid]],
                                                 ushort lane [[thread_index_in_simdgroup]],
                                                 ushort simd_group [[simdgroup_index_in_threadgroup]]) {
  constexpr uint Rows = GGUF_PREFILL_INT8_QUANTIZE_ROWS;
  const uint span = tid.x * GGUF_PREFILL_INT8_QUANTIZE_SIMDGROUPS + simd_group;
  const uint groups = p.input_size / GGUF_PREFILL_INT8_TILES_GROUP;
  const uint grp = lane / 8, sub = lane % 8, g = 4 * span + grp;
  if (4 * span >= groups) return;
  const bool live = g < groups;
  const uint frags = p.storage_rows / GGUF_FRAGMENT_ROWS;
  const uint x_slot = sub >> 1, odd = sub & 1u;
  for (uint row = tid.y * Rows, end = min(row + Rows, p.storage_rows); row < end; ++row) {
    const uint f = row >> 4, r = (row >> 3) & 1u, y = row & 7u;
    const ulong c_idx = (((ulong(g) * frags + f) * 2u + r) * 32u + y * 4u + x_slot) * 2u + odd;
    if (row >= p.rows) {
      if (!live) continue;
      codes[c_idx] = 0u;
      if (sub == 0) scales[((ulong(g) * frags + f) * 8u + y) * 2u + r] = uint2(0u);
      continue;
    }
    const ulong base = ulong(row) * p.input_size + g * GGUF_PREFILL_INT8_TILES_GROUP;
    bfloat4 x = bfloat4(0.0bf);
    if (live) {
      device const bfloat *in = input + base;
      const uint i = sub * 2;
      x = bfloat4(in[i], in[i + 16], in[i + 1], in[i + 17]);
    }
    ushort largest = int8_activation_largest(int8_activation_magnitudes(x));
    largest = max(largest, simd_shuffle_xor(largest, 1));
    largest = max(largest, simd_shuffle_xor(largest, 2));
    largest = max(largest, simd_shuffle_xor(largest, 4));
    const bool finite = int8_activation_finite(largest);
    const Int8Block block = int8_activation_block(largest);
    const int4 q = int8_activation_code(float4(x), block.inverse);
    int sum = q.x + q.y + q.z + q.w;
    sum += simd_shuffle_xor(sum, 1);
    sum += simd_shuffle_xor(sum, 2);
    sum += simd_shuffle_xor(sum, 4);
    if (!live) continue;
    codes[c_idx] = as_type<uint>(char4(q));
    if (sub == 0)
      scales[((ulong(g) * frags + f) * 8u + y) * 2u + r] =
          uint2(int8_activation_bits(block.scale, finite), int8_activation_bits(block.scale * float(sum), finite));
  }
}

// The same rows by row tiles (Int8TileRows), with p.scale_inputs inputs a scale. A lane codes the 32-group `group` of
// rows y, y + 8, y + 16 and y + 24 of a tile, whose words lie side by side, so that only wider sums cross lanes.
// When `Pairs` is true, each 32-group is permuted into gguf_repack_k_words nibble-pair order for direct Q4_K unpacking.
template <bool Pairs>
kernel void gguf_prefill_int8_quantize_tiles_impl(device const bfloat4 *input [[buffer(0)]],
                                                  device uint4 *codes [[buffer(1)]],
                                                  device float4 *scales [[buffer(2)]],
                                                  constant GgufPrefillInt8QuantizeParams &p [[buffer(3)]],
                                                  uint2 tid [[threadgroup_position_in_grid]],
                                                  ushort lane [[thread_index_in_simdgroup]],
                                                  ushort y [[simdgroup_index_in_threadgroup]]) {
  const uint groups = p.input_size / GGUF_PREFILL_INT8_TILES_GROUP, group = tid.x * 32 + lane,
             row0 = tid.y * GGUF_PREFILL_INT8_ROWS + y;
  if (row0 >= p.rows) return;
  const bool live = group < groups, wide = p.scale_inputs > GGUF_PREFILL_INT8_TILES_GROUP;
  const bool4 rows = row0 + uint4(0, 8, 16, 24) < p.rows;
  device const uint4 *input16 = reinterpret_cast<device const uint4 *>(input);
  // Each step makes a word's vector whole anew: written a component at a time across the words, macOS 26 keeps only the
  // last one under shader validation.
  uint4 words[8] = {};
  float4 scale, sum;
  bool4 finite;
#pragma unroll
  for (uint r = 0; r < 4; ++r) {
    bfloat4 x[8];
    const ulong base = (ulong(row0 + 8 * r) * groups + group) * 4;
#pragma unroll
    for (uint w = 0; w < 4; ++w) {
      const uint4 v = live && rows[r] ? input16[base + w] : uint4(0u);
      x[2 * w] = as_type<bfloat4>(v.xy);
      x[2 * w + 1] = as_type<bfloat4>(v.zw);
    }
    ushort4 bits = 0;
#pragma unroll
    for (uint w = 0; w < 8; ++w) bits = max(bits, int8_activation_magnitudes(x[w]));
    ushort largest = int8_activation_largest(bits);
    if (wide) largest = max(largest, simd_shuffle_xor(largest, 1));
    const Int8Block block = int8_activation_block(largest);
    int4 total = 0;
    if constexpr (Pairs) {
#pragma unroll
      for (uint c = 0; c < 4; ++c) {
        const int4 q0 = int8_activation_code(float4(x[c]), block.inverse);
        const int4 q1 = int8_activation_code(float4(x[4 + c]), block.inverse);
        const char4 lo(q0.x, q1.x, q0.y, q1.y);
        const char4 hi(q0.z, q1.z, q0.w, q1.w);
        words[c] = select(words[c], uint4(as_type<uint>(lo)), uint4(0, 1, 2, 3) == r);
        words[4 + c] = select(words[4 + c], uint4(as_type<uint>(hi)), uint4(0, 1, 2, 3) == r);
        total += q0 + q1;
      }
    } else {
#pragma unroll
      for (uint w = 0; w < 8; ++w) {
        const int4 q = int8_activation_code(float4(x[w]), block.inverse);
        words[w] = select(words[w], uint4(as_type<uint>(char4(q))), uint4(0, 1, 2, 3) == r);
        total += q;
      }
    }
    int codes_sum = total.x + total.y + total.z + total.w;
    if (wide) codes_sum += simd_shuffle_xor(codes_sum, 1);
    scale[r] = block.scale;
    sum[r] = block.scale * float(codes_sum);
    finite[r] = int8_activation_finite(largest);
  }
  float4 unit = scale;
#pragma unroll
  for (ushort step = 1; step < GGUF_PREFILL_INT8_TERMS; step *= 2) unit = max(unit, simd_shuffle_xor(unit, step));
  if (!live) return;
  unit = max(unit, 0x1p-120f);
#pragma unroll
  for (uint w = 0; w < 8; ++w) codes[gguf_int8_tiles_codes(groups, row0, group * 32 + 4 * w) / 16] = words[w];
  const ulong at = gguf_int8_tiles_scale(groups, row0, group) / 4;
  scales[at] = int8_activation_values(wide && group % 2 ? sum : scale, finite);
  reinterpret_cast<device half4 *>(scales + gguf_prefill_int8_scale_bytes(p.input_size, p.storage_rows) / 16)[at] =
      half4(int8_activation_values(sum, finite) / unit);
  if (group % GGUF_PREFILL_INT8_TERMS == 0)  // zeros past the chunk's rows, as all else
    scales[gguf_int8_tiles_units_offset(p.input_size, p.storage_rows) / 16 +
           gguf_int8_tiles_scale(gguf_int8_tiles_units(p.input_size), row0, group / GGUF_PREFILL_INT8_TERMS) / 4] =
        select(float4(0.0f), unit, rows);
}
template [[host_name("gguf_prefill_int8_quantize_tiles")]] kernel decltype(gguf_prefill_int8_quantize_tiles_impl<false>)
    gguf_prefill_int8_quantize_tiles_impl<false>;
template [[host_name("gguf_prefill_int8_quantize_tiles_pairs")]] kernel
    decltype(gguf_prefill_int8_quantize_tiles_impl<false>) gguf_prefill_int8_quantize_tiles_impl<true>;

// The (column, row) of threadgroup `at`: blocks of `down` rows, each walked column by column, the last its remainder.
// row_group_walk gives the same places, but uniform Q4_K's tile takes longer with it.
inline uint2 prefill_int8_walk(uint at, uint2 grid, uint down) {
  const uint block = at / (down * grid.x), height = min(down, grid.y - block * down), i = at - block * down * grid.x;
  return uint2(i / height, block * down + i % height);
}

// Up to three segments of one format run as one dispatch, each on a walk of its own, as one walk over all columns would
// come back to a column's weights too late. The _f32 instance writes fp32 sums for a LoRA update after it.
#define GGUF_PREFILL_INT8_KERNEL(Tile, F, f, ep, Ep, Out)                                                              \
  kernel void gguf_prefill_int8_##f##_##ep(                                                                            \
      device const char *codes [[buffer(0)]], GGUF_SEGMENTS, device Out *output [[buffer(10)]],                        \
      device const bfloat *aux [[buffer(11)]], device const float2 *scales [[buffer(12)]],                             \
      constant GgufPrefillInt8Params &params [[buffer(13)]], uint2 tid [[threadgroup_position_in_grid]],               \
      ushort lane [[thread_index_in_simdgroup]], ushort simd_group [[simdgroup_index_in_threadgroup]],                 \
      ushort simdgroups [[simdgroups_per_threadgroup]]) {                                                              \
    constant GgufPrefillSegmentsParams &p = params.segments;                                                           \
    threadgroup float shared[(GGUF_PREFILL_INT8_PARTS - 1) * GGUF_PREFILL_INT8_ROWS * kInt8FragN];                     \
    const uint stack = params.stack, across = simdgroups / stack / kInt8Team, member = simd_group % kInt8Team,         \
               place = simd_group / kInt8Team,                                                                         \
               width = GGUF_TILE_COLUMNS / GGUF_PREFILL_INT8_SIMDGROUPS * across,                                      \
               rows = (p.rows + GGUF_PREFILL_INT8_ROWS * stack - 1) / (GGUF_PREFILL_INT8_ROWS * stack),                \
               groups[3] = {p.cols[0] / width * rows, p.cols[1] / width * rows, p.cols[2] / width * rows},             \
               at = tid.y * GGUF_PREFILL_INT8_GRID + tid.x;                                                            \
    if (at >= groups[0] + groups[1] + groups[2]) return;                                                               \
    GGUF_SEGMENT_OF(at, groups, 1u);                                                                                   \
    const uint2 group = prefill_int8_walk(local, uint2(p.cols[s] / width, rows), params.walk / stack);                 \
    if (kInt8Pair && member) w0 = w0b, w1 = w1b, meta = mb;                                                            \
    Tile<F, Ep>(codes, scales, w0, w1, meta, output, aux,                                                              \
        {p.input_size, p.rows, params.storage_rows, p.out_stride, p.offset[s], params.plane_input_size},               \
        uint2(group.x * across + place % across, group.y * stack + place / across),                                    \
        Int8Team{member,                                                                                               \
                 kInt8Team > 1 ? shared + place * (kInt8Team - 1) * GGUF_PREFILL_INT8_ROWS * kInt8FragN : nullptr,     \
                 nullptr, place % across, place / across, stack}, lane);                                               \
  }
#define GGUF_PREFILL_INT8_K4_KERNEL(Tile, F, f, ep, Ep, Out)                                                           \
  kernel void gguf_prefill_int8_##f##_##ep(                                                                            \
      device const char *codes [[buffer(0)]], GGUF_SEGMENTS, device Out *output [[buffer(10)]],                        \
      device const bfloat *aux [[buffer(11)]], device const float2 *scales [[buffer(12)]],                             \
      constant GgufPrefillInt8Params &params [[buffer(13)]], uint2 tid [[threadgroup_position_in_grid]],               \
      ushort lane [[thread_index_in_simdgroup]], ushort simd_group [[simdgroup_index_in_threadgroup]],                 \
      ushort simdgroups [[simdgroups_per_threadgroup]]) {                                                              \
    constant GgufPrefillSegmentsParams &p = params.segments;                                                           \
    threadgroup float4 k4_scales[2][32][kInt8FragN / 4];                                                               \
    const uint stack = params.stack, across = simdgroups / stack,                                                      \
               width = GGUF_TILE_COLUMNS / GGUF_PREFILL_INT8_SIMDGROUPS * across,                                      \
               rows = (p.rows + GGUF_PREFILL_INT8_ROWS * stack - 1) / (GGUF_PREFILL_INT8_ROWS * stack),                \
               groups[3] = {p.cols[0] / width * rows, p.cols[1] / width * rows, p.cols[2] / width * rows},             \
               at = tid.y * GGUF_PREFILL_INT8_GRID + tid.x;                                                            \
    if (at >= groups[0] + groups[1] + groups[2]) return;                                                               \
    GGUF_SEGMENT_OF(at, groups, 1u);                                                                                   \
    const uint2 group = prefill_int8_walk(local, uint2(p.cols[s] / width, rows), params.walk / stack);                 \
    Tile<F, Ep>(codes, scales, w0, w1, meta, output, aux,                                                              \
        {p.input_size, p.rows, params.storage_rows, p.out_stride, p.offset[s], params.plane_input_size},               \
        uint2(group.x * across + simd_group % across, group.y * stack + simd_group / across),                          \
        Int8Team{0, nullptr, &k4_scales[simd_group % across][0][0], simd_group % across,                               \
                 simd_group / across, stack}, lane, kInt8Ahead);                                                       \
  }
#define GGUF_PREFILL_INT8_Q6K_KERNEL(Tile, F, f, ep, Ep, Out)                                                          \
  kernel void gguf_prefill_int8_##f##_##ep(                                                                            \
      device const char *codes [[buffer(0)]], GGUF_SEGMENTS, device Out *output [[buffer(10)]],                        \
      device const bfloat *aux [[buffer(11)]], device const float2 *scales [[buffer(12)]],                             \
      constant GgufPrefillInt8Params &params [[buffer(13)]], uint2 tid [[threadgroup_position_in_grid]],               \
      ushort lane [[thread_index_in_simdgroup]], ushort simd_group [[simdgroup_index_in_threadgroup]],                 \
      ushort simdgroups [[simdgroups_per_threadgroup]]) {                                                              \
    constant GgufPrefillSegmentsParams &p = params.segments;                                                           \
    threadgroup Int8Q6KStage q6k_stages[2];                                                                            \
    const uint stack = params.stack, across = simdgroups / stack,                                                      \
               width = GGUF_TILE_COLUMNS / GGUF_PREFILL_INT8_SIMDGROUPS * across,                                      \
               rows = (p.rows + GGUF_PREFILL_INT8_ROWS * stack - 1) / (GGUF_PREFILL_INT8_ROWS * stack),                \
               groups[3] = {p.cols[0] / width * rows, p.cols[1] / width * rows, p.cols[2] / width * rows},             \
               at = tid.y * GGUF_PREFILL_INT8_GRID + tid.x;                                                            \
    if (at >= groups[0] + groups[1] + groups[2]) return;                                                               \
    GGUF_SEGMENT_OF(at, groups, 1u);                                                                                   \
    const uint2 group = prefill_int8_walk(local, uint2(p.cols[s] / width, rows), params.walk / stack);                 \
    Tile<F, Ep>(codes, scales, w0, w1, meta, output, aux,                                                              \
        {p.input_size, p.rows, params.storage_rows, p.out_stride, p.offset[s], params.plane_input_size},               \
        uint2(group.x * across + simd_group % across, group.y * stack + simd_group / across),                          \
        Int8Team{0, nullptr, reinterpret_cast<threadgroup float4 *>(q6k_stages),                                       \
                 simd_group % across, simd_group / across, stack}, lane);                                              \
  }
#define GGUF_PREFILL_INT8_PAIRS_KERNEL(Tile, F, f, ep, Ep, Out)                                                        \
  kernel void gguf_prefill_int8_pairs_##f##_##ep(                                                                      \
      device const char *codes [[buffer(0)]], GGUF_SEGMENTS, device Out *output [[buffer(10)]],                        \
      device const bfloat *aux [[buffer(11)]], device const float2 *scales [[buffer(12)]],                             \
      constant GgufPrefillInt8Params &params [[buffer(13)]], uint2 tid [[threadgroup_position_in_grid]],               \
      ushort lane [[thread_index_in_simdgroup]], ushort simd_group [[simdgroup_index_in_threadgroup]],                 \
      ushort simdgroups [[simdgroups_per_threadgroup]]) {                                                              \
    constant GgufPrefillSegmentsParams &p = params.segments;                                                           \
    const uint stack = params.stack, across = simdgroups / stack,                                                      \
               width = GGUF_TILE_COLUMNS / GGUF_PREFILL_INT8_SIMDGROUPS * across,                                      \
               rows = (p.rows + GGUF_PREFILL_INT8_ROWS * stack - 1) / (GGUF_PREFILL_INT8_ROWS * stack),                \
               groups[3] = {p.cols[0] / width * rows, p.cols[1] / width * rows, p.cols[2] / width * rows},             \
               at = tid.y * GGUF_PREFILL_INT8_GRID + tid.x;                                                            \
    if (at >= groups[0] + groups[1] + groups[2]) return;                                                               \
    GGUF_SEGMENT_OF(at, groups, 1u);                                                                                   \
    const uint2 group = prefill_int8_walk(local, uint2(p.cols[s] / width, rows), params.walk / stack);                 \
    Tile<F, Ep>(codes, scales, w0, w1, meta, output, aux,                                                              \
        {p.input_size, p.rows, params.storage_rows, p.out_stride, p.offset[s], params.plane_input_size},               \
        uint2(group.x * across + simd_group % across, group.y * stack + simd_group / across),                          \
        Int8Team{0, nullptr, nullptr, simd_group % across, simd_group / across, stack}, lane);                         \
  }
#define GGUF_PREFILL_INT8_PAIRS_PAIR_KERNEL(Tile, F, f)                                                                \
  kernel void gguf_prefill_int8_pairs_##f##_p(                                                                         \
      device const char *codes [[buffer(0)]], GGUF_SEGMENTS, device bfloat *output [[buffer(10)]],                     \
      device const bfloat *aux [[buffer(11)]], device const float2 *scales [[buffer(12)]],                             \
      constant GgufPrefillInt8Params &params [[buffer(13)]], uint2 tid [[threadgroup_position_in_grid]],               \
      ushort lane [[thread_index_in_simdgroup]], ushort simd_group [[simdgroup_index_in_threadgroup]],                 \
      ushort simdgroups [[simdgroups_per_threadgroup]]) {                                                              \
    (void)simdgroups;                                                                                                  \
    constant GgufPrefillSegmentsParams &p = params.segments;                                                           \
    threadgroup bfloat pair_shared[GGUF_PREFILL_INT8_BYTE_TILES * GGUF_FRAGMENT_ROWS * kInt8FragN];                    \
    const uint stack = params.stack, member = simd_group % 2, row_slot = simd_group / 2, width = kInt8FragN,           \
               rows = (p.rows + GGUF_PREFILL_INT8_ROWS * stack - 1) / (GGUF_PREFILL_INT8_ROWS * stack),                \
               groups[3] = {p.cols[0] / width * rows, p.cols[1] / width * rows, p.cols[2] / width * rows},             \
               at = tid.y * GGUF_PREFILL_INT8_GRID + tid.x;                                                            \
    if (at >= groups[0] + groups[1] + groups[2]) return;                                                               \
    GGUF_SEGMENT_OF(at, groups, 1u);                                                                                   \
    const uint2 group = prefill_int8_walk(local, uint2(p.cols[s] / width, rows), params.walk / stack);                 \
    if (member) w0 = w0b, w1 = w1b, meta = mb;                                                                         \
    Tile<F, EpNone, bfloat, true>(codes, scales, w0, w1, meta, output, aux,                                            \
        {p.input_size, p.rows, params.storage_rows, p.out_stride, p.offset[s], params.plane_input_size},               \
        uint2(group.x, group.y * stack + row_slot),                                                                    \
        Int8Team{member, reinterpret_cast<threadgroup float *>(pair_shared), nullptr, 0, row_slot, stack}, lane);      \
  }
#define GGUF_PREFILL_INT8_KERNELS(Macro, Tile, F, f)                                                                   \
  Macro(Tile, F, f, a, EpNone, bfloat) Macro(Tile, F, f, a_f32, EpNone, float)                                         \
  Macro(Tile, F, f, r, EpResidual, bfloat)                                                                             \
  Macro(Tile, F, f, c, EpClampedSquare, bfloat)                                                                        \
  Macro(Tile, F, f, g, EpUpWithGate, bfloat)
#define GGUF_PREFILL_INT8_PLANES(F, f, inputs)                                                                         \
  GGUF_PREFILL_INT8_KERNELS(GGUF_PREFILL_INT8_KERNEL, prefill_int8_tile, F, f)
#define GGUF_PREFILL_INT8_BYTES(F, f, inputs)                                                                          \
  GGUF_PREFILL_INT8_KERNELS(GGUF_PREFILL_INT8_KERNEL, prefill_int8_byte_tile, F, f)
QUANT_PREFILL_INT8_PLANE_FORMATS(GGUF_PREFILL_INT8_PLANES)
GGUF_PREFILL_INT8_KERNELS(GGUF_PREFILL_INT8_PAIRS_KERNEL, prefill_int8_4bit_tile, GGUF_FMT_Q4K_UNIFORM, q4ku)
GGUF_PREFILL_INT8_PAIRS_PAIR_KERNEL(prefill_int8_4bit_tile, GGUF_FMT_Q4K_UNIFORM, q4ku)
GGUF_PREFILL_INT8_KERNELS(GGUF_PREFILL_INT8_PAIRS_KERNEL, prefill_int8_4bit_tile, GGUF_FMT_AF4G64, af4g64)
GGUF_PREFILL_INT8_PAIRS_PAIR_KERNEL(prefill_int8_4bit_tile, GGUF_FMT_AF4G64, af4g64)
GGUF_PREFILL_INT8_KERNELS(GGUF_PREFILL_INT8_KERNEL, prefill_int8_byte_tile, GGUF_FMT_AF8G64, af8g64)
GGUF_PREFILL_INT8_KERNELS(GGUF_PREFILL_INT8_KERNEL, prefill_int8_byte_tile, GGUF_FMT_Q80, q80)
GGUF_PREFILL_INT8_KERNELS(GGUF_PREFILL_INT8_K4_KERNEL, prefill_int8_k4_tile, GGUF_FMT_Q4K, q4k)
GGUF_PREFILL_INT8_KERNELS(GGUF_PREFILL_INT8_Q6K_KERNEL, prefill_int8_byte_tile, GGUF_FMT_Q6K, q6k)
#undef GGUF_PREFILL_INT8_BYTES
#undef GGUF_PREFILL_INT8_PLANES
#undef GGUF_PREFILL_INT8_KERNELS
#undef GGUF_PREFILL_INT8_PAIRS_PAIR_KERNEL
#undef GGUF_PREFILL_INT8_PAIRS_KERNEL
#undef GGUF_PREFILL_INT8_Q6K_KERNEL
#undef GGUF_PREFILL_INT8_K4_KERNEL
#undef GGUF_PREFILL_INT8_KERNEL

// A mix's down projection and low step over its norm's codes: 32 rows by 32 columns, a simdgroup for each stream.
kernel void gguf_prefill_int8_q80_l(
    device const char *codes [[buffer(0)]], device const uchar *w0 [[buffer(1)]], device const uchar *meta [[buffer(2)]],
    device bfloat *low [[buffer(3)]], constant GgufMatrixParams &params [[buffer(4)]],
    uint x [[threadgroup_position_in_grid]], uint width [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]], uint stream [[simdgroup_index_in_threadgroup]]) {
  constexpr uint F = GGUF_FMT_Q80, Streams = HYPER_CONNECTION_MAXIMUM_STREAMS, Rows = GGUF_PREFILL_INT8_ROWS;
  threadgroup float parts[Streams][Rows][kInt8FragN];
  constant GgufColumnParams &p = params.column;
  const uint2 at = row_group_walk(x, width, (p.rows + Rows - 1) / Rows, params.walk);
  const uint column0 = at.x * kInt8FragN, row0 = at.y * Rows, inputs = p.input_size, groups = inputs / 32 / Streams;
  const ushort2 coord = MatmulLaneQuads::at(lane);
  device const uint2 *rows = reinterpret_cast<device const uint2 *>(
      codes + ulong(row0 + coord.y) * inputs + gguf_int8_row_words(stream * groups * 32 + coord.x));
  device const float *scales = reinterpret_cast<device const float *>(codes + hyper_code_scales(inputs, p.rows)) +
                               ulong(row0 + coord.y) * inputs / 32 + stream * groups;
  prefill_int8_byte_sums<F>(
      [&](int g) __attribute__((always_inline)) {
        device const uint2 *at = rows + g * 4;
        const uint2 a = at[0], b = at[inputs], c = at[2 * inputs], d = at[3 * inputs];
        return Int8ByteRows{{a.x, b.x, c.x, d.x}, {a.y, b.y, c.y, d.y}};
      },
      [&](int g) __attribute__((always_inline)) {
        device const float *at = scales + g;
        const uint next = inputs / 32 * 8;
        return float4(at[0], at[next], at[2 * next], at[3 * next]);
      },
      prefill_int8_byte_weights(w0, column0, stream * groups, inputs, coord),
      prefill_int8_byte_meta<F>(meta, column0, stream * groups, inputs, coord), groups, false, coord,
      [&](uint row, uint column, float sum) __attribute__((always_inline)) { parts[stream][row][column] = sum; });
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = stream * 32 + lane; i < Rows * kInt8FragN; i += Streams * 32) {
    const uint row = i / kInt8FragN, column = i % kInt8FragN;
    if (row0 + row >= p.rows) return;
    float total = 0.0f;
    for (uint s = 0; s < Streams; ++s) total += parts[s][row][column];
    low[ulong(row0 + row) * p.out_stride + column0 + column] = gguf_epilogue<EpHyperLow>(total, low, 0);
  }
}

// The segments' kernel for codes a threadgroup shares. One row of grid: threadgroups that start together share weights.
#define GGUF_PREFILL_INT8_STAGE_KERNEL(F, f, ep, Ep, Out)                                                              \
  kernel void gguf_prefill_int8_shared_##f##_##ep(                                                                     \
      device const uint4 *codes [[buffer(0)]], GGUF_SEGMENTS, device Out *output [[buffer(10)]],                       \
      device const bfloat *aux [[buffer(11)]], device const float4 *scales [[buffer(12)]],                             \
      constant GgufPrefillInt8Params &params [[buffer(13)]], uint at [[threadgroup_position_in_grid]],                 \
      ushort lane [[thread_index_in_simdgroup]], ushort simd_group [[simdgroup_index_in_threadgroup]]) {               \
    typedef typename QuantFormatOf<F>::type Format;                                                                    \
    threadgroup Int8WeightStage<kInt8StageScales<Format>> stages[2];                                                   \
    constant GgufPrefillSegmentsParams &p = params.segments;                                                           \
    const uint stack = params.stack,                                                                                   \
               rows = (p.rows + GGUF_PREFILL_INT8_ROWS * stack - 1) / (GGUF_PREFILL_INT8_ROWS * stack),                \
               groups[2] = {p.cols[0] / kInt8FragN * rows, p.cols[1] / kInt8FragN * rows};                             \
    GGUF_SEGMENT_OF(at, groups, 1u);                                                                                   \
    const uint2 group = prefill_int8_walk(local, uint2(p.cols[s] / kInt8FragN, rows), params.walk / stack);            \
    prefill_int8_stage_tile<Format, Ep>(codes, scales, w0, w1, meta, output, aux,                                      \
        {p.input_size, p.rows, params.storage_rows, p.out_stride, p.offset[s], params.plane_input_size},               \
        group.x * kInt8FragN, group.y * stack + simd_group, simd_group, stack, lane, stages);                          \
  }
#define GGUF_PREFILL_INT8_STAGE_FORMAT(F, f, inputs)                                                                   \
  GGUF_PREFILL_INT8_STAGE_KERNEL(F, f, a, EpNone, bfloat) GGUF_PREFILL_INT8_STAGE_KERNEL(F, f, a_f32, EpNone, float)   \
  GGUF_PREFILL_INT8_STAGE_KERNEL(F, f, r, EpResidual, bfloat)                                                          \
  GGUF_PREFILL_INT8_STAGE_KERNEL(F, f, c, EpClampedSquare, bfloat)                                                     \
  GGUF_PREFILL_INT8_STAGE_KERNEL(F, f, g, EpUpWithGate, bfloat)
QUANT_PREFILL_INT8_STAGE_FORMATS(GGUF_PREFILL_INT8_STAGE_FORMAT)
#undef GGUF_PREFILL_INT8_STAGE_FORMAT
#undef GGUF_PREFILL_INT8_STAGE_KERNEL
#undef GGUF_SEGMENT_OF
#undef GGUF_SEGMENT_PLANE
#undef GGUF_SEGMENT_INDEX
#undef GGUF_SEGMENTS
#undef GGUF_SEGMENT
