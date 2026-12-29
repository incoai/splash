#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/hadamard.h"
#include "metal/kernels/common/quant_formats.h"

// The GPU side of a dense FFN split with the ANE. Blocks of values are rotated by diag(sign) H v / sqrt(n) first:
// that keeps dot products and spreads outliers before the int8 scales are taken.

// One block of K * 128 values, four per lane in each 128: value k * 128 + lane * 4 + e.
template <uint K>
inline void ane_ffn_rotate_block(thread float (&value)[K][4], uint lane, device const float *sign) {
  const float norm = rsqrt(float(K * ANE_FFN_ROTATION_UNIT));
  for (uint k = 0; k < K; ++k) {
    thread float (&v)[4] = value[k];
    const float4 signs = *(device const float4 *)(sign + k * ANE_FFN_ROTATION_UNIT + lane * 4);
    const float4 block = hadamard32(hadamard4(float4(v[0], v[1], v[2], v[3]) * (signs * norm)), lane);
    for (uint e = 0; e < 4; ++e) v[e] = block[e];
  }
  for (uint half_span = 1; half_span < K; half_span <<= 1)
    for (uint k = 0; k < K; ++k)
      if (!(k & half_span))
        for (uint e = 0; e < 4; ++e) {
          const float a = value[k][e], b = value[k + half_span][e];
          value[k][e] = a + b;
          value[k + half_span][e] = a - b;
        }
}

// One threadgroup per token. The token scale includes ANE_FFN_INT8_UNIT, the ANE's own factor.
static_assert(ANE_FFN_INPUT_BLOCK == ANE_FFN_ROTATION_UNIT, "ane_ffn_rotate rotates an input block per unit");
kernel void ane_ffn_rotate(device const bfloat *input [[buffer(0)]],
                           device const float *sign [[buffer(1)]],
                           device char *codes [[buffer(2)]],
                           device half *token_scale [[buffer(3)]],
                           constant AneFfnRotateParams &params [[buffer(4)]],
                           uint row [[threadgroup_position_in_grid]],
                           uint simd_group [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint simd_groups [[simdgroups_per_threadgroup]]) {
  threadgroup float peaks[ANE_FFN_ROTATE_SIMDGROUPS];
  const uint blocks = params.hidden / ANE_FFN_INPUT_BLOCK / simd_groups;
  float value[ANE_FFN_ROTATE_BLOCKS][1][4];
  float peak = 0.0f;
  bool finite = true;
  for (uint block = 0; block < blocks; ++block) {
    const uint origin = row * params.hidden + (simd_group * blocks + block) * ANE_FFN_INPUT_BLOCK + lane * 4;
    for (uint e = 0; e < 4; ++e) {
      const bfloat given = input[origin + e];
      finite &= (as_type<ushort>(given) & 0x7f80) != 0x7f80;
      value[block][0][e] = float(given);
    }
    ane_ffn_rotate_block<1>(value[block], lane, sign);
    for (uint e = 0; e < 4; ++e) peak = max(peak, fabs(value[block][0][e]));
  }
  // A NaN is no maximum: a row of one gets the scale of an infinity, which the joins flag.
  peak = simd_max(finite ? peak : INFINITY);
  if (lane == 0) peaks[simd_group] = peak;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  peak = 0.0f;
  for (uint group = 0; group < simd_groups; ++group) peak = max(peak, peaks[group]);
  const float scale = max(peak, ANE_FFN_PEAK_FLOOR) / ANE_FFN_INT8_PEAK, inverse = 1.0f / scale;
  for (uint block = 0; block < blocks; ++block) {
    const uint origin = row * params.hidden + (simd_group * blocks + block) * ANE_FFN_INPUT_BLOCK + lane * 4;
    const half4 rounded = rint(half4(float4(value[block][0][0], value[block][0][1], value[block][0][2],
                                            value[block][0][3]) * inverse));
    *(device char4 *)(codes + origin) = char4(clamp(rounded, -half(ANE_FFN_INT8_PEAK), half(ANE_FFN_INT8_PEAK)));
  }
  if (simd_group == 0 && lane == 0) token_scale[row] = half(scale * ANE_FFN_INT8_UNIT);
}

// Rotates and quantizes wide blocks as ane_ffn_rotate does. Thirty-two simdgroups each rotate 128 values, then combine
// the 32 values at each position across the threadgroup.
static_assert(ANE_FFN_WIDE_BLOCK == 32 * ANE_FFN_ROTATION_UNIT && ANE_FFN_WIDE_THREADS == 32 * 32,
              "ane_ffn_rotate_wide turns a block on 32 simdgroups");
kernel void ane_ffn_rotate_wide(device const bfloat *input [[buffer(0)]],
                                device const float *sign [[buffer(1)]],
                                device char *codes [[buffer(2)]],
                                device half *token_scale [[buffer(3)]],
                                constant AneFfnRotateParams &params [[buffer(4)]],
                                uint row [[threadgroup_position_in_grid]],
                                uint simd_group [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float4 turned[ANE_FFN_WIDE_BLOCK / 4];
  threadgroup float peaks[32];
  const float norm = rsqrt(float(ANE_FFN_WIDE_BLOCK));
  const uint blocks = params.hidden / ANE_FFN_WIDE_BLOCK;
  const uint place = lane * 32 + simd_group; // of four values
  const float4 signs = *(device const float4 *)(sign + (simd_group * 32 + lane) * 4) * norm;
  float4 value[2];
  float peak = 0.0f;
  bool finite = true;
  for (uint block = 0; block < blocks; ++block) {
    const uint origin = row * params.hidden + block * ANE_FFN_WIDE_BLOCK;
    float4 v;
    for (uint e = 0; e < 4; ++e) {
      const bfloat given = input[origin + (simd_group * 32 + lane) * 4 + e];
      finite &= (as_type<ushort>(given) & 0x7f80) != 0x7f80;
      v[e] = float(given);
    }
    turned[simd_group * 32 + lane] = hadamard32(hadamard4(v * signs), lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    value[block] = hadamard32(turned[place], lane);
    peak = max(peak, max3(max(fabs(value[block].x), fabs(value[block].y)), fabs(value[block].z), fabs(value[block].w)));
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  peak = simd_max(finite ? peak : INFINITY);
  if (lane == 0) peaks[simd_group] = peak;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  peak = 0.0f;
  for (uint group = 0; group < 32; ++group) peak = max(peak, peaks[group]);
  const float scale = max(peak, ANE_FFN_PEAK_FLOOR) / ANE_FFN_INT8_PEAK, inverse = 1.0f / scale;
  for (uint block = 0; block < blocks; ++block)
    *(device char4 *)(codes + row * params.hidden + block * ANE_FFN_WIDE_BLOCK + place * 4) =
        char4(clamp(rint(half4(value[block] * inverse)), -half(ANE_FFN_INT8_PEAK), half(ANE_FFN_INT8_PEAK)));
  if (simd_group == 0 && lane == 0) token_scale[row] = half(scale * ANE_FFN_INT8_UNIT);
}

// Transposes ANE_FFN_TILE x ANE_FFN_TILE tiles, rows x channels, on ANE_FFN_TILE x ANE_FFN_TILE_ROWS threads.
kernel void ane_ffn_pack(device const char *codes [[buffer(0)]],
                         device char *packed [[buffer(1)]],
                         constant AneFfnPackParams &params [[buffer(2)]],
                         uint2 tile [[threadgroup_position_in_grid]],
                         uint2 position [[thread_position_in_threadgroup]]) {
  threadgroup char staged[ANE_FFN_TILE][ANE_FFN_TILE + 1];
  const uint row = tile.x * ANE_FFN_TILE, channel = tile.y * ANE_FFN_TILE;
  for (uint j = position.y; j < ANE_FFN_TILE; j += ANE_FFN_TILE_ROWS)
    staged[j][position.x] = codes[(row + j) * params.hidden + params.channel + channel + position.x];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint j = position.y; j < ANE_FFN_TILE; j += ANE_FFN_TILE_ROWS)
    packed[(channel + j) * params.stride + row + position.x] = staged[position.x][j];
}

// Offset of four values for `row` at `input` in panels of `width` rows.
inline ulong ane_ffn_panel_offset(uint row, uint input, uint width) {
  return ulong(row / ANE_FFN_PANEL) * ANE_FFN_PANEL * width + ulong(input / 4) * ANE_FFN_PANEL * 4 +
         row % ANE_FFN_PANEL * 4;
}

// Packs the CPU share: one row per simdgroup and 128 channels per threadgroup.
kernel void ane_ffn_pack_panels(device const char *codes [[buffer(0)]],
                                device char *packed [[buffer(1)]],
                                constant AneFfnPanelParams &params [[buffer(2)]],
                                uint2 tile [[threadgroup_position_in_grid]],
                                uint simd_group [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tile.x * ANE_FFN_PANEL_GROUP_ROWS + simd_group, channel = tile.y * 128 + lane * 4;
  if (row >= params.rows) return;
  *(device char4 *)(packed + ane_ffn_panel_offset(row, channel, params.hidden)) =
      *(device const char4 *)(codes + ulong(row) * params.hidden + channel);
}

// Four values in chunk c under the group's scale and offset. `h` selects pair 2h or 2h + 1; inputs start at h * 16 + c
// * 4.
template <class F>
inline float4 ane_ffn_chunk_values(typename F::Chunk q, QuantCoef k, bool h) {
  const float s = h ? k.s.y : k.s.x, m = h ? k.m.y : k.m.x;
  if constexpr (F::Kind == QuantLinear) {
    const uint4 pairs = F::codes(q);
    const uint a = h ? pairs.z : pairs.x, b = h ? pairs.w : pairs.y;
    const float4 code = float4(a & 0xFFFFu, a >> 16, b & 0xFFFFu, b >> 16) - float(F::Zero);
    return F::Zero ? code * s : fma(code, float4(s), float4(m));
  } else if constexpr (F::Kind == QuantCodebook) {
    const uchar4 bytes = as_type<uchar4>(F::indices(q));
    const uint a = h ? bytes.z : bytes.x, b = h ? bytes.w : bytes.y;
    return float4(F::value(a & 15), F::value(a >> 4), F::value(b & 15), F::value(b >> 4)) * s;
  } else if constexpr (F::Kind == QuantInt8) {
    const uint2 codes = F::values(q);
    return float4(as_type<char4>(h ? codes.y : codes.x)) * s;
  } else if constexpr (F::Kind == QuantFloat8) {
    const uint2 codes = F::values(q);
    return float4(quant_e4m3_word(h ? codes.y : codes.x)) * s;
  } else if constexpr (F::Kind == QuantFloat16) {
    typedef vec<typename F::Value, 2> V2;
    const uint4 values = F::values(q);
    return float4(float2(as_type<V2>(h ? values.z : values.x)), float2(as_type<V2>(h ? values.w : values.y))) * s;
  } else {
    const uint2 w = F::words(q);
    const float4 v = float4(as_type<half4>(F::halves(h ? w.y : w.x))) * s;
    return select(v, -v, bool4(F::negated(q, 2 * uint(h)), F::negated(q, 2 * uint(h) + 1)));
  }
}

// The four values of `row` at inputs [input, input + 4): pairs 2h and 2h + 1 of chunk c of their group.
// Reads only that chunk, and chunk 0 for formats that keep their scale in the chunks.
template <class F>
inline void ane_ffn_gguf_values(thread float (&value)[4], device uchar *plane0, device uchar *plane1,
                                device uchar *meta, uint groups, uint row, uint input) {
  const uint group = input >> 5;
  const ushort c = (input >> 2) & 3;
  const ulong unit = quant_tile_index(row, group, groups);
  device uchar *p0 = plane0 + unit * F::P0, *p1 = plane1 + unit * F::P1;
  const typename F::Meta header =
      F::loadMeta(meta + quant_tile_index(row, group / F::MetaGroups, groups / F::MetaGroups) * F::MetaBytes);
  QuantCoef k;
  if constexpr (F::ScaleInChunk) k = F::coef(header, F::loadChunk(p0, p1, 0));
  else k = F::coef(header, ushort(group % F::MetaGroups));
  const float4 v = ane_ffn_chunk_values<F>(F::loadChunk(p0, p1, c), k, (input >> 4) & 1);
  for (uint e = 0; e < 4; ++e) value[e] = v[e];
}

// Reads whole groups in [input, input + 4 * N), loading each group's header and chunks once.
template <class F, uint N>
inline void ane_ffn_gguf_run(thread float4 (&value)[N], device uchar *plane0, device uchar *plane1,
                             device uchar *meta, uint groups, uint row, uint input) {
#pragma clang loop unroll(full)
  for (uint g = 0; g < N / 8; ++g) {
    const uint group = (input >> 5) + g;
    const ulong unit = quant_tile_index(row, group, groups);
    device uchar *p0 = plane0 + unit * F::P0, *p1 = plane1 + unit * F::P1;
    const typename F::Meta header =
        F::loadMeta(meta + quant_tile_index(row, group / F::MetaGroups, groups / F::MetaGroups) * F::MetaBytes);
    QuantCoef k;
#pragma clang loop unroll(full)
    for (ushort c = 0; c < 4; ++c) {
      const typename F::Chunk q = F::loadChunk(p0, p1, c);
      if (c == 0) {
        if constexpr (F::ScaleInChunk) k = F::coef(header, q);
        else k = F::coef(header, ushort(group % F::MetaGroups));
      }
      value[g * 8 + c] = ane_ffn_chunk_values<F>(q, k, false);
      value[g * 8 + 4 + c] = ane_ffn_chunk_values<F>(q, k, true);
    }
  }
}

// The ANE's channels lie in its surfaces in descending units of ANE_FFN_INTERMEDIATE_BLOCK, so that any share of them
// is the surface's leading rows. `index` is the place in the surface; returns the channel's offset within `span`.
inline uint ane_ffn_descending(uint index, uint span) {
  return span - (index / ANE_FFN_INTERMEDIATE_BLOCK + 1) * ANE_FFN_INTERMEDIATE_BLOCK +
         index % ANE_FFN_INTERMEDIATE_BLOCK;
}
template <uint K>
constexpr bool ane_ffn_rows_descend() {
  return K * ANE_FFN_ROTATION_UNIT == ANE_FFN_INPUT_BLOCK;
}

template <uint K, class F>
inline void ane_ffn_weight_rows(device uchar *a, device uchar *b, device uchar *c, device const half *row_scale,
                                device char *output, device half *scale, device const float *sign,
                                constant AneFfnWeightParams &params, uint2 tile, uint thread_index) {
  constexpr uint kParts = K * ANE_FFN_ROTATION_UNIT / ANE_FFN_WEIGHT_RUN, N = ANE_FFN_WEIGHT_RUN / 4;
  const uint row = tile.x * ANE_FFN_WEIGHT_ROWS + thread_index / kParts, block = tile.y * K * ANE_FFN_ROTATION_UNIT;
  const uint part = thread_index % kParts, offset = part * ANE_FFN_WEIGHT_RUN;
  const uint source = params.row + (ane_ffn_rows_descend<K>() ? ane_ffn_descending(row, params.rows) : row),
             inputs = params.input + (ane_ffn_rows_descend<K>() ? block : ane_ffn_descending(block, params.width));
  float4 value[N];
  ane_ffn_gguf_run<F>(value, a, b, c, params.groups, source, inputs + offset);
  const float norm = rsqrt(float(K * ANE_FFN_ROTATION_UNIT)), inverse = ANE_FFN_INT8_UNIT / float(row_scale[row]);
#pragma clang loop unroll(full)
  for (uint i = 0; i < N; ++i)
    value[i] = hadamard4(value[i] * (*(device const float4 *)(sign + offset + i * 4) * norm));
#pragma clang loop unroll(full)
  for (uint span = 1; span < N; span <<= 1)
#pragma clang loop unroll(full)
    for (uint i = 0; i < N; ++i)
      if (!(i & span)) {
        const float4 low = value[i], high = value[i + span];
        value[i] = low + high;
        value[i + span] = low - high;
      }
#pragma clang loop unroll(full)
  for (ushort span = 1; span < kParts; span <<= 1)
#pragma clang loop unroll(full)
    for (uint i = 0; i < N; ++i) {
      const float4 peer = simd_shuffle_xor(value[i], span);
      value[i] = (part & span) ? peer - value[i] : value[i] + peer;
    }
  uint4 packed[N / 4];
#pragma clang loop unroll(full)
  for (uint i = 0; i < N; ++i)
    packed[i / 4][i % 4] =
        as_type<uint>(char4(clamp(rint(value[i] * inverse), -ANE_FFN_INT8_PEAK, ANE_FFN_INT8_PEAK)));
  if (params.stride) {
    device uint4 *const to = (device uint4 *)(output + ulong(row) * params.stride + block + offset);
#pragma clang loop unroll(full)
    for (uint i = 0; i < N / 4; ++i) to[i] = packed[i];
  } else {
#pragma clang loop unroll(full)
    for (uint i = 0; i < N; ++i)
      *(device uint *)(output + ane_ffn_panel_offset(row, block + offset + i * 4, params.width)) = packed[i / 4][i % 4];
  }
  if (tile.y == 0 && part == 0) scale[row * params.scale_stride] = row_scale[row];
}

// Each row's shared int8 scale, times the ANE's ANE_FFN_INT8_UNIT.
template <uint K, class F>
inline void ane_ffn_row_scales(device uchar *a, device uchar *b, device uchar *c, device half *row_scale,
                               device const float *sign, constant AneFfnWeightParams &params, uint tile,
                               uint simd_group, uint lane) {
  const uint row = tile * ANE_FFN_SCALE_ROWS + simd_group;
  const uint source = params.row + (ane_ffn_rows_descend<K>() ? ane_ffn_descending(row, params.rows) : row);
  float peak = 0.0f;
  for (uint block = 0; block < params.width; block += K * ANE_FFN_ROTATION_UNIT) {
    float value[K][4];
    for (uint k = 0; k < K; ++k)
      ane_ffn_gguf_values<F>(value[k], a, b, c, params.groups, source,
                             params.input + block + k * ANE_FFN_ROTATION_UNIT + lane * 4);
    ane_ffn_rotate_block<K>(value, lane, sign);
    for (uint k = 0; k < K; ++k)
      for (uint e = 0; e < 4; ++e) peak = max(peak, fabs(value[k][e]));
  }
  peak = simd_max(peak);
  if (lane == 0) row_scale[row] = half(max(peak, ANE_FFN_PEAK_FLOOR) / ANE_FFN_INT8_PEAK * ANE_FFN_INT8_UNIT);
}

constant uint kFormat [[function_constant(ANE_FFN_CONSTANT_FORMAT)]];
// a, b, c: a projection's plane0, plane1 and meta.
template <uint K>
kernel void ane_ffn_weights_gguf(device uchar *a [[buffer(0)]], device uchar *b [[buffer(1)]],
    device uchar *c [[buffer(2)]], device const half *row_scale [[buffer(3)]], device char *output [[buffer(4)]],
    device half *scale [[buffer(5)]], device const float *sign [[buffer(6)]],
    constant AneFfnWeightParams &params [[buffer(7)]],
    uint2 tile [[threadgroup_position_in_grid]], uint simd_group [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  quant_format_switch(kFormat, [&](auto format) {
    ane_ffn_weight_rows<K, decltype(format)>(a, b, c, row_scale, output, scale, sign, params, tile,
                                             simd_group * 32 + lane);
  });
}
template <uint K>
kernel void ane_ffn_row_scale_gguf(device uchar *a [[buffer(0)]], device uchar *b [[buffer(1)]],
    device uchar *c [[buffer(2)]], device half *row_scale [[buffer(3)]], device const float *sign [[buffer(4)]],
    constant AneFfnWeightParams &params [[buffer(5)]], uint tile [[threadgroup_position_in_grid]],
    uint simd_group [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  quant_format_switch(kFormat, [&](auto format) {
    ane_ffn_row_scales<K, decltype(format)>(a, b, c, row_scale, sign, params, tile, simd_group, lane);
  });
}

// Builds one constant row once while creating model programs. Each thread handles one value at a stage; this work may
// take longer.
template <class F>
inline void ane_ffn_constant_row(device uchar *a, device uchar *b, device uchar *c, device const float *sign,
                                 device char *output, device half *row_scale, constant AneFfnConstantParams &params,
                                 uint row, uint own, threadgroup float *v, threadgroup atomic_uint &most) {
  const uint block = params.block;
  const float norm = rsqrt(float(block));
  if (own == 0) atomic_store_explicit(&most, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  half scale = 0.0h;
  // First find each block's maximum; then write its codes using that peak.
  for (uint pass = 0; pass < 2; ++pass) {
    if (pass) {
      const float peak = max(as_type<float>(atomic_load_explicit(&most, memory_order_relaxed)), ANE_FFN_PEAK_FLOOR);
      scale = half(peak / ANE_FFN_INT8_PEAK * ANE_FFN_INT8_UNIT);
      if (own == 0) row_scale[row] = scale;
    }
    for (uint origin = 0; origin < params.width; origin += block) {
      for (uint i = own; i < block / 4; i += ANE_FFN_CONSTANT_THREADS) {
        float four[4];
        ane_ffn_gguf_values<F>(four, a, b, c, params.groups, params.row + row, params.input + origin + i * 4);
        for (uint e = 0; e < 4; ++e) v[i * 4 + e] = four[e] * (sign[i * 4 + e] * norm);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint span = 1; span < block; span <<= 1) {
        for (uint i = own; i < block / 2; i += ANE_FFN_CONSTANT_THREADS) {
          const uint low = i % span, at = (i - low) * 2 + low;
          const float x = v[at], y = v[at + span];
          v[at] = x + y;
          v[at + span] = x - y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      float peak = 0.0f;
      for (uint i = own; i < block; i += ANE_FFN_CONSTANT_THREADS) {
        const float value = v[i];
        peak = max(peak, fabs(value));
        const uint place = origin + i - params.begin;
        if (pass && origin + i >= params.begin && place < params.count)
          output[ulong(row) * params.stride + place] =
              char(clamp(rint(value * (ANE_FFN_INT8_UNIT / float(scale))), -ANE_FFN_INT8_PEAK, ANE_FFN_INT8_PEAK));
      }
      if (!pass) atomic_fetch_max_explicit(&most, as_type<uint>(peak), memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}
kernel void ane_ffn_constant_rows_gguf(device uchar *a [[buffer(0)]], device uchar *b [[buffer(1)]],
    device uchar *c [[buffer(2)]], device const float *sign [[buffer(3)]], device char *output [[buffer(4)]],
    device half *row_scale [[buffer(5)]], constant AneFfnConstantParams &params [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]], uint own [[thread_index_in_threadgroup]]) {
  threadgroup float v[ANE_FFN_WIDE_BLOCK];
  threadgroup atomic_uint most;
  quant_format_switch(kFormat, [&](auto format) {
    ane_ffn_constant_row<decltype(format)>(a, b, c, sign, output, row_scale, params, row, own, v, most);
  });
}

using AneFfnWeightsKernel = void(device uchar *, device uchar *, device uchar *, device const half *, device char *,
                                 device half *, device const float *, constant AneFfnWeightParams &, uint2, uint, uint);
using AneFfnRowScaleKernel = void(device uchar *, device uchar *, device uchar *, device half *, device const float *,
                                  constant AneFfnWeightParams &, uint, uint, uint);
// _inputs: gate's and up's rows over the hidden inputs; _intermediate: down's rows over the ANE's channels.
constant constexpr uint kInputUnits = ANE_FFN_INPUT_BLOCK / ANE_FFN_ROTATION_UNIT;
constant constexpr uint kIntermediateUnits = ANE_FFN_INTERMEDIATE_BLOCK / ANE_FFN_ROTATION_UNIT;
template [[host_name("ane_ffn_weights_gguf_inputs")]] kernel AneFfnWeightsKernel ane_ffn_weights_gguf<kInputUnits>;
template [[host_name("ane_ffn_weights_gguf_intermediate")]] kernel AneFfnWeightsKernel
    ane_ffn_weights_gguf<kIntermediateUnits>;
template [[host_name("ane_ffn_row_scale_gguf_inputs")]] kernel AneFfnRowScaleKernel ane_ffn_row_scale_gguf<kInputUnits>;
template [[host_name("ane_ffn_row_scale_gguf_intermediate")]] kernel AneFfnRowScaleKernel
    ane_ffn_row_scale_gguf<kIntermediateUnits>;

// Tests the exponent bits: fast math may fold isfinite() to true.
inline bool ane_ffn_not_finite(half value) { return (as_type<ushort>(value) & 0x7c00) == 0x7c00; }

// Uses ANE_FFN_TILE rows by ANE_FFN_TILE channels with ANE_FFN_TILE * ANE_FFN_TILE_ROWS threads. Partial values use the
// row's intermediate and input scales in fp32. Non-finite partials or token scales set `status`, read after command
// completion. Each output rounds to bf16 after the GPU residual epilogue; the split accepts this extra rounding instead
// of fusing the join. `base` is the GPU output or, when the ANE covers every channel, the residual. The partial
// contains the ANE result and, for Parts == 2, the CPU result; both join before output rounding.
template <uint Parts>
inline void ane_ffn_join_tile(device bfloat *output, thread device const half *(&partial)[Parts],
                              thread const uint (&stride)[Parts], device const half *token_scale,
                              device atomic_uint *status, device const bfloat *base,
                              constant AneFfnJoinParams &params, uint2 tile, uint2 position,
                              threadgroup float (&staged)[Parts][ANE_FFN_TILE][ANE_FFN_TILE + 1],
                              threadgroup float (&scale)[Parts][ANE_FFN_TILE]) {
  const uint row = tile.x * ANE_FFN_TILE, channel = tile.y * ANE_FFN_TILE, token = row + position.x;
  const bool chunk = token < params.rows;
  bool finite = true;
  for (uint part = 0; part < Parts; ++part) {
  for (uint j = position.y; j < ANE_FFN_TILE; j += ANE_FFN_TILE_ROWS) {
      const half value = partial[part][(channel + j) * stride[part] + token];
    finite &= !(chunk && ane_ffn_not_finite(value));
      staged[part][j][position.x] = float(value);
  }
  if (position.y == 0) {
      const half intermediate = partial[part][params.hidden * stride[part] + token], input = token_scale[token];
    finite &= !(chunk && (ane_ffn_not_finite(intermediate) || ane_ffn_not_finite(input)));
      scale[part][position.x] = float(intermediate) * float(input);
    }
  }
  if (!finite) atomic_store_explicit(status, 1u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint j = position.y; j < ANE_FFN_TILE; j += ANE_FFN_TILE_ROWS) {
    if (row + j >= params.rows) continue;
    const uint index = (row + j) * params.hidden + channel + position.x;
    float value = float(base[index]);
    for (uint part = 0; part < Parts; ++part) value += staged[part][position.x][j] * scale[part][j];
    output[index] = bfloat(value);
  }
}
// Scales the CPU matrix-unit attention-gate sums into their columns in the packed rows.
kernel void ane_ffn_join_gate(device bfloat *packed [[buffer(0)]],
                              device const int *sums [[buffer(1)]],
                              device const half *scale [[buffer(2)]],
                              device const half *token_scale [[buffer(3)]],
                              device atomic_uint *status [[buffer(4)]],
                              constant AneFfnGateParams &params [[buffer(5)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              uint2 position [[thread_position_in_threadgroup]]) {
  const uint row = group.y * ANE_FFN_GATE_ROWS + position.y, output = group.x * 128 + position.x * 4;
  if (row >= params.rows) return;
  const ulong piece = output / ANE_FFN_GATE_PIECE;
  const int4 sum = *(device const int4 *)(sums + (piece * params.rows + row) * ANE_FFN_GATE_PIECE + output % ANE_FFN_GATE_PIECE);
  // Sums are finite; a row with non-finite activations has a non-finite scale.
  const half4 scales = *(device const half4 *)(scale + output);
  const half token = token_scale[row];
  bool finite = !ane_ffn_not_finite(token);
  for (uint e = 0; e < 4; ++e) finite &= !ane_ffn_not_finite(scales[e]);
  if (!finite) atomic_store_explicit(status, 1u, memory_order_relaxed);
  *(device bfloat4 *)(packed + ulong(row) * params.stride + params.column + ane_ffn_descending(output, params.outputs)) =
      bfloat4(float4(sum) * (float4(scales) * (1.0f / (ANE_FFN_INT8_UNIT * ANE_FFN_INT8_UNIT))) * float(token));
}

kernel void ane_ffn_join(device bfloat *output [[buffer(0)]],
                         device const half *partial [[buffer(1)]],
                         device const half *token_scale [[buffer(2)]],
                         device atomic_uint *status [[buffer(3)]],
                         device const bfloat *base [[buffer(4)]],
                         constant AneFfnJoinParams &params [[buffer(5)]],
                         uint2 tile [[threadgroup_position_in_grid]],
                         uint2 position [[thread_position_in_threadgroup]]) {
  threadgroup float staged[1][ANE_FFN_TILE][ANE_FFN_TILE + 1];
  threadgroup float scale[1][ANE_FFN_TILE];
  device const half *parts[1] = {partial};
  const uint strides[1] = {params.stride};
  ane_ffn_join_tile<1>(output, parts, strides, token_scale, status, base, params, tile, position, staged, scale);
}
kernel void ane_ffn_join_cpu(device bfloat *output [[buffer(0)]],
                             device const half *partial [[buffer(1)]],
                             device const half *token_scale [[buffer(2)]],
                             device atomic_uint *status [[buffer(3)]],
                             device const bfloat *base [[buffer(4)]],
                             device const half *cpu_partial [[buffer(5)]],
                             constant AneFfnJoinParams &params [[buffer(6)]],
                             uint2 tile [[threadgroup_position_in_grid]],
                             uint2 position [[thread_position_in_threadgroup]]) {
  threadgroup float staged[2][ANE_FFN_TILE][ANE_FFN_TILE + 1];
  threadgroup float scale[2][ANE_FFN_TILE];
  device const half *parts[2] = {partial, cpu_partial};
  const uint strides[2] = {params.stride, params.cpu_stride};
  ane_ffn_join_tile<2>(output, parts, strides, token_scale, status, base, params, tile, position, staged, scale);
}

// Joins rows multiplied by constant program weights. As in ane_ffn_join_tile, a non-finite row value or scale sets
// `status`.
template <bool Sums, bool Cpu>
inline void ane_ffn_join_product_tile(device bfloat *output, device const half *partial, device const half *row_scale,
                                      device const half *token_scale, device const half *middle,
                                      device atomic_uint *status, device const bfloat *base,
                                      device const half *cpu_partial, constant AneFfnProductParams &params,
                                      uint2 tile, uint2 position,
                                      threadgroup float (&staged)[1 + uint(Cpu)][ANE_FFN_TILE][ANE_FFN_TILE + 1],
                                      threadgroup float (&scale)[1 + uint(Cpu)][ANE_FFN_TILE]) {
  const uint row = tile.x * ANE_FFN_TILE, channel = tile.y * ANE_FFN_TILE, token = row + position.x;
  const bool chunk = token < params.rows;
  bool finite = true;
  for (uint j = position.y; j < ANE_FFN_TILE; j += ANE_FFN_TILE_ROWS) {
    const half value = partial[(channel + j) * params.stride + token], weight = row_scale[channel + j];
    finite &= !(chunk && (ane_ffn_not_finite(value) || ane_ffn_not_finite(weight)));
    staged[0][j][position.x] = float(value) * float(weight);
    if (Cpu) {
      const half own = cpu_partial[(channel + j) * params.cpu_stride + token];
      finite &= !(chunk && ane_ffn_not_finite(own));
      staged[uint(Cpu)][j][position.x] = float(own);
    }
  }
  if (position.y == 0) {
    const half input = token_scale[token];
    finite &= !(chunk && ane_ffn_not_finite(input));
    float whole = float(input);
    if (Sums) {
      const half inner = middle[token];
      finite &= !(chunk && ane_ffn_not_finite(inner));
      whole *= float(inner);
    }
    scale[0][position.x] = whole;
    if (Cpu) {
      const half own = cpu_partial[params.outputs * params.cpu_stride + token];
      finite &= !(chunk && ane_ffn_not_finite(own));
      scale[uint(Cpu)][position.x] = float(own) * float(input);
    }
  }
  if (!finite) atomic_store_explicit(status, 1u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint j = position.y; j < ANE_FFN_TILE; j += ANE_FFN_TILE_ROWS) {
    if (row + j >= params.rows) continue;
    const uint index = (row + j) * params.outputs + channel + position.x;
    float value = Sums ? float(base[index]) : 0.0f;
    for (uint part = 0; part < 1 + uint(Cpu); ++part) value += staged[part][position.x][j] * scale[part][j];
    output[index] = bfloat(value);
  }
}

kernel void ane_ffn_join_product(device bfloat *output [[buffer(0)]],
                                 device const half *partial [[buffer(1)]],
                                 device const half *row_scale [[buffer(2)]],
                                 device const half *token_scale [[buffer(3)]],
                                 device const half *middle [[buffer(4)]],
                                 device atomic_uint *status [[buffer(5)]],
                                 device const bfloat *base [[buffer(6)]],
                                 constant AneFfnProductParams &params [[buffer(7)]],
                                 uint2 tile [[threadgroup_position_in_grid]],
                                 uint2 position [[thread_position_in_threadgroup]]) {
  threadgroup float staged[1][ANE_FFN_TILE][ANE_FFN_TILE + 1];
  threadgroup float scale[1][ANE_FFN_TILE];
  ane_ffn_join_product_tile<true, false>(output, partial, row_scale, token_scale, middle, status, base, partial,
                                         params, tile, position, staged, scale);
}

kernel void ane_ffn_join_product_cpu(device bfloat *output [[buffer(0)]],
                                     device const half *partial [[buffer(1)]],
                                     device const half *row_scale [[buffer(2)]],
                                     device const half *token_scale [[buffer(3)]],
                                     device const half *middle [[buffer(4)]],
                                     device atomic_uint *status [[buffer(5)]],
                                     device const bfloat *base [[buffer(6)]],
                                     device const half *cpu_partial [[buffer(7)]],
                                     constant AneFfnProductParams &params [[buffer(8)]],
                                     uint2 tile [[threadgroup_position_in_grid]],
                                     uint2 position [[thread_position_in_threadgroup]]) {
  threadgroup float staged[2][ANE_FFN_TILE][ANE_FFN_TILE + 1];
  threadgroup float scale[2][ANE_FFN_TILE];
  ane_ffn_join_product_tile<true, true>(output, partial, row_scale, token_scale, middle, status, base, cpu_partial,
                                        params, tile, position, staged, scale);
}

kernel void ane_ffn_join_projection(device bfloat *output [[buffer(0)]],
                                    device const half *partial [[buffer(1)]],
                                    device const half *row_scale [[buffer(2)]],
                                    device const half *token_scale [[buffer(3)]],
                                    device atomic_uint *status [[buffer(4)]],
                                    constant AneFfnProductParams &params [[buffer(5)]],
                                    uint2 tile [[threadgroup_position_in_grid]],
                                    uint2 position [[thread_position_in_threadgroup]]) {
  threadgroup float staged[1][ANE_FFN_TILE][ANE_FFN_TILE + 1];
  threadgroup float scale[1][ANE_FFN_TILE];
  ane_ffn_join_product_tile<false, false>(output, partial, row_scale, token_scale, token_scale, status, output, partial,
                                          params, tile, position, staged, scale);
}

// Turns gate and up products between the ANE's constant-weight products. Multiply half values [channel][row] by channel
// scales and gate activation at full scale by up; rotate in ANE_FFN_INTERMEDIATE_BLOCK channel blocks in fp32. Each
// row's peak covers the block. The join applies input scales. A non-finite value, or one outside half range, makes the
// row peak infinite so the join flags it.
static_assert(ANE_FFN_INTERMEDIATE_BLOCK == 512, "ane_ffn_turn turns 512 channels a threadgroup");
kernel void ane_ffn_turn(device half4 *gate [[buffer(0)]],
                         device const half4 *up [[buffer(1)]],
                         device const half *gate_scale [[buffer(2)]],
                         device const half *up_scale [[buffer(3)]],
                         device const half4 *token_scale [[buffer(4)]],
                         device const float *sign [[buffer(5)]],
                         device float4 *peaks [[buffer(6)]],
                         constant AneFfnTurnParams &params [[buffer(7)]],
                         uint2 group [[threadgroup_position_in_grid]],
                         uint simd_group [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
  // Channel k * 128 + lane * 4 + e in the block; each value covers four rows.
  const uint rows = group.x * (ANE_FFN_TURN_ROWS / 4) + simd_group, stride = params.stride / 4;
  const uint first = group.y * ANE_FFN_INTERMEDIATE_BLOCK;
  const half4 input = token_scale[rows];
  const float norm = rsqrt(float(ANE_FFN_INTERMEDIATE_BLOCK));
  float4 value[4][4];
  bool4 finite = true;
  for (uint k = 0; k < 4; ++k)
    for (uint e = 0; e < 4; ++e) {
      const uint channel = first + k * 128 + lane * 4 + e;
      const half4 g = gate[channel * stride + rows], u = up[channel * stride + rows];
      const float4 x = float4(g) * (float4(input) * float(gate_scale[channel]));
      float4 activated;
      for (uint t = 0; t < 4; ++t) {
        finite[t] = finite[t] && !ane_ffn_not_finite(g[t]) && !ane_ffn_not_finite(u[t]);
        activated[t] = splash_silu(x[t]);
      }
      value[k][e] = activated * (float4(u) * float(up_scale[channel])) * (sign[channel - first] * norm);
    }
  for (uint k = 0; k < 4; ++k) {
    const float4 a = value[k][0] + value[k][1], b = value[k][0] - value[k][1];
    const float4 c = value[k][2] + value[k][3], d = value[k][2] - value[k][3];
    value[k][0] = a + c;
    value[k][1] = b + d;
    value[k][2] = a - c;
    value[k][3] = b - d;
    for (uint e = 0; e < 4; ++e) value[k][e] = hadamard32(value[k][e], lane);
  }
  float4 peak = 0.0f;
  for (uint e = 0; e < 4; ++e) {
    const float4 a = value[0][e] + value[1][e], b = value[0][e] - value[1][e];
    const float4 c = value[2][e] + value[3][e], d = value[2][e] - value[3][e];
    const float4 turned[4] = {a + c, b + d, a - c, b - d};
    for (uint k = 0; k < 4; ++k) {
      const uint channel = k * 128 + lane * 4 + e;
      const float4 rotated = turned[k];
      const half4 stored = half4(rotated);
      for (uint t = 0; t < 4; ++t) finite[t] = finite[t] && !ane_ffn_not_finite(stored[t]);
      peak = max(peak, fabs(rotated));
      gate[(first + channel) * stride + rows] = stored;
    }
  }
  peak = simd_max(select(float4(INFINITY), peak, finite));
  if (lane == 0) peaks[(group.y * params.rows) / 4 + rows] = peak;
}

// Packs turned rows for down's int8 input. Each row scales to +/-ANE_FFN_INT8_PEAK of its maximum across blocks; the
// first channel threadgroups write the scale times ANE_FFN_INT8_UNIT. Uses 32 x 16 threads, each covering four rows by
// eight channels.
kernel void ane_ffn_turned_int8(device const half4 *turned [[buffer(0)]],
                                device char4 *packed [[buffer(1)]],
                                device half4 *scale [[buffer(2)]],
                                device const float4 *peaks [[buffer(3)]],
                                constant AneFfnTurnedParams &params [[buffer(4)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint2 position [[thread_position_in_threadgroup]]) {
  threadgroup float4 scales[ANE_FFN_TURNED_ROWS / 4];
  const uint rows = group.x * (ANE_FFN_TURNED_ROWS / 4) + position.x;
  if (position.y == 0) {
    float4 peak = ANE_FFN_INTERMEDIATE_FLOOR;
    for (uint block = 0; block < params.blocks; ++block) peak = max(peak, peaks[(block * params.rows) / 4 + rows]);
    scales[position.x] = peak / ANE_FFN_INT8_PEAK;
    if (params.channel == 0 && group.y == 0) scale[rows] = half4(scales[position.x] * ANE_FFN_INT8_UNIT);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float4 inverse = 1.0f / scales[position.x];
  for (uint c = 0; c < ANE_FFN_TURNED_CHANNELS / 16; ++c) {
    const uint channel = group.y * ANE_FFN_TURNED_CHANNELS + position.y * (ANE_FFN_TURNED_CHANNELS / 16) + c;
    const float4 value = float4(turned[(params.channel + channel) * (params.stride / 4) + rows]);
    packed[channel * (params.out_stride / 4) + rows] =
        char4(clamp(rint(value * inverse), -ANE_FFN_INT8_PEAK, ANE_FFN_INT8_PEAK));
  }
}
