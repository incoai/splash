#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/hadamard.h"
#include "metal/kernels/common/quant_formats.h"

// The GPU side of a dense FFN split with the ANE. Blocks of values are rotated by diag(sign) H v / sqrt(n) first:
// that keeps dot products and spreads outliers before the int8 scales are taken.

// One block of K * 128 values, four per lane in each 128: value k * 128 + lane * 4 + e.
template <uint K>
inline void ane_ffn_rotate_block(thread float (&value)[K][4], uint lane, device const float *sign) {
  for (uint k = 0; k < K; ++k) {
    thread float (&v)[4] = value[k];
    const float4 block = hadamard32(hadamard4(float4(v[0], v[1], v[2], v[3])), lane);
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
  const float norm = rsqrt(float(K * ANE_FFN_ROTATION_UNIT));
  for (uint k = 0; k < K; ++k)
    for (uint e = 0; e < 4; ++e) value[k][e] *= sign[k * ANE_FFN_ROTATION_UNIT + lane * 4 + e] * norm;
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
  for (uint block = 0; block < blocks; ++block) {
    const uint origin = row * params.hidden + (simd_group * blocks + block) * ANE_FFN_INPUT_BLOCK + lane * 4;
    for (uint e = 0; e < 4; ++e) value[block][0][e] = float(input[origin + e]);
    ane_ffn_rotate_block<1>(value[block], lane, sign);
    for (uint e = 0; e < 4; ++e) peak = max(peak, fabs(value[block][0][e]));
  }
  peak = simd_max(peak);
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

// The four values of `row` at inputs [input, input + 4): pairs 2h and 2h + 1 of chunk c of their group.
// Reads only that chunk, and chunk 0 for formats that keep their scale in the chunks.
template <class F>
inline void ane_ffn_gguf_values(thread float (&value)[4], device uchar *plane0, device uchar *plane1,
                                device uchar *meta, uint groups, uint row, uint input) {
  const uint group = input >> 5, h = (input >> 4) & 1;
  const ushort c = (input >> 2) & 3;
  const ulong unit = quant_tile_index(row, group, groups);
  device uchar *p0 = plane0 + unit * F::P0, *p1 = plane1 + unit * F::P1;
  const typename F::Meta header =
      F::loadMeta(meta + quant_tile_index(row, group / F::MetaGroups, groups / F::MetaGroups) * F::MetaBytes);
  const typename F::Chunk q = F::loadChunk(p0, p1, c);
  QuantCoef k;
  if constexpr (F::ScaleInChunk) k = F::coef(header, F::loadChunk(p0, p1, 0));
  else k = F::coef(header, ushort(group % F::MetaGroups));
  const float s = h ? k.s.y : k.s.x, m = h ? k.m.y : k.m.x;
  float4 v;
  if constexpr (F::Kind == QuantLinear) {
    const uint4 pairs = F::codes(q);
    const uint a = h ? pairs.z : pairs.x, b = h ? pairs.w : pairs.y;
    const float4 code = float4(a & 0xFFFFu, a >> 16, b & 0xFFFFu, b >> 16) - float(F::Zero);
    v = F::Zero ? code * s : fma(code, float4(s), float4(m));
  } else if constexpr (F::Kind == QuantCodebook) {
    const uchar4 bytes = as_type<uchar4>(F::indices(q));
    const uint a = h ? bytes.z : bytes.x, b = h ? bytes.w : bytes.y;
    v = float4(F::value(a & 15), F::value(a >> 4), F::value(b & 15), F::value(b >> 4)) * s;
  } else if constexpr (F::Kind == QuantInt8) {
    const uint2 codes = F::values(q);
    v = float4(as_type<char4>(h ? codes.y : codes.x)) * s;
  } else if constexpr (F::Kind == QuantFloat8) {
    const uint2 codes = F::values(q);
    v = float4(quant_e4m3_word(h ? codes.y : codes.x)) * s;
  } else if constexpr (F::Kind == QuantFloat16) {
    typedef vec<typename F::Value, 2> V2;
    const uint4 values = F::values(q);
    v = float4(float2(as_type<V2>(h ? values.z : values.x)), float2(as_type<V2>(h ? values.w : values.y))) * s;
  } else {
    const uint2 w = F::words(q);
    v = float4(as_type<half4>(F::halves(h ? w.y : w.x))) * s;
    v = select(v, -v, bool4(F::negated(q, 2 * h), F::negated(q, 2 * h + 1)));
  }
  for (uint e = 0; e < 4; ++e) value[e] = v[e];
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
                                constant AneFfnWeightParams &params, uint2 tile, uint simd_group, uint lane) {
  constexpr uint kBlock = K * ANE_FFN_ROTATION_UNIT;
  const uint row = tile.x * ANE_FFN_WEIGHT_ROWS + simd_group, begin = tile.y * ANE_FFN_INTERMEDIATE_BLOCK;
  const uint source = params.row + (ane_ffn_rows_descend<K>() ? ane_ffn_descending(row, params.rows) : row);
  const float inverse = ANE_FFN_INT8_UNIT / float(row_scale[row]);
#pragma unroll
  for (uint block = begin; block < begin + ANE_FFN_INTERMEDIATE_BLOCK; block += kBlock) {
    if (block >= params.width) break;
    const uint inputs = params.input + (ane_ffn_rows_descend<K>() ? block : ane_ffn_descending(block, params.width));
    float value[K][4];
    for (uint k = 0; k < K; ++k)
      ane_ffn_gguf_values<F>(value[k], a, b, c, params.groups, source, inputs + k * ANE_FFN_ROTATION_UNIT + lane * 4);
    ane_ffn_rotate_block<K>(value, lane, sign);
    for (uint k = 0; k < K; ++k)
      *(device char4 *)(output + ulong(row) * params.stride + block + k * ANE_FFN_ROTATION_UNIT + lane * 4) =
          char4(clamp(rint(float4(value[k][0], value[k][1], value[k][2], value[k][3]) * inverse), -ANE_FFN_INT8_PEAK,
                      ANE_FFN_INT8_PEAK));
  }
  if (tile.y == 0 && lane == 0) scale[row * params.scale_stride] = row_scale[row];
}

// Each row's shared int8 scale, times the ANE's ANE_FFN_INT8_UNIT.
template <uint K, class F>
inline void ane_ffn_row_scales(device uchar *a, device uchar *b, device uchar *c, device half *row_scale,
                               device const float *sign, constant AneFfnWeightParams &params, uint tile,
                               uint simd_group, uint lane) {
  const uint row = tile * ANE_FFN_WEIGHT_ROWS + simd_group;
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
    ane_ffn_weight_rows<K, decltype(format)>(a, b, c, row_scale, output, scale, sign, params, tile, simd_group, lane);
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

// Adds the ANE's partial to the GPU's output, which rounds to bf16 once more than the GPU alone would.
// A value that is not finite sets `status`, which the host reads once the command completes.
kernel void ane_ffn_join(device bfloat *output [[buffer(0)]],
                         device const half *partial [[buffer(1)]],
                         device const half *token_scale [[buffer(2)]],
                         device atomic_uint *status [[buffer(3)]],
                         constant AneFfnJoinParams &params [[buffer(4)]],
                         uint2 tile [[threadgroup_position_in_grid]],
                         uint2 position [[thread_position_in_threadgroup]]) {
  threadgroup float staged[ANE_FFN_TILE][ANE_FFN_TILE + 1];
  threadgroup float scale[ANE_FFN_TILE];
  const uint row = tile.x * ANE_FFN_TILE, channel = tile.y * ANE_FFN_TILE, token = row + position.x;
  const bool chunk = token < params.rows;
  bool finite = true;
  for (uint j = position.y; j < ANE_FFN_TILE; j += ANE_FFN_TILE_ROWS) {
    const half value = partial[(channel + j) * params.stride + token];
    finite &= !(chunk && ane_ffn_not_finite(value));
    staged[j][position.x] = float(value);
  }
  if (position.y == 0) {
    const half intermediate = partial[params.hidden * params.stride + token], input = token_scale[token];
    finite &= !(chunk && (ane_ffn_not_finite(intermediate) || ane_ffn_not_finite(input)));
    scale[position.x] = float(intermediate) * float(input);
  }
  if (!finite) atomic_store_explicit(status, 1u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint j = position.y; j < ANE_FFN_TILE; j += ANE_FFN_TILE_ROWS) {
    if (row + j >= params.rows) continue;
    const uint index = (row + j) * params.hidden + channel + position.x;
    output[index] = bfloat(float(output[index]) + staged[position.x][j] * scale[j]);
  }
}

// The mixers' input projections on the ANE (ops/AneMixers.cpp), in fp16 and without a rotation: with each row scaled to
// its largest magnitude they come as near the exact projections as the GPU's do, within 0.2%.
kernel void ane_mixer_weights_gguf(device uchar *a [[buffer(0)]], device uchar *b [[buffer(1)]],
                                   device uchar *c [[buffer(2)]], device half *output [[buffer(3)]],
                                   constant AneMixerWeightParams &params [[buffer(4)]],
                                   uint2 tile [[threadgroup_position_in_grid]],
                                   uint simd_group [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tile.x * ANE_FFN_WEIGHT_ROWS + simd_group, column = tile.y * ANE_FFN_ROTATION_UNIT + lane * 4;
  if (row >= params.rows || column >= params.width) return;
  float v[4];
  quant_format_switch(kFormat, [&](auto format) {
    ane_ffn_gguf_values<decltype(format)>(v, a, b, c, params.groups, params.row + row, params.input + column);
  });
  *(device half4 *)(output + ulong(row) * params.stride + column) =
      half4(float4(v[0], v[1], v[2], v[3]) * params.factor);
}

// The same of a segment of plain rows; `groups` is the values from one row to the next.
template <class T>
kernel void ane_mixer_weights_rows(device const T *input [[buffer(0)]], device half *output [[buffer(1)]],
                                   constant AneMixerWeightParams &params [[buffer(2)]],
                                   uint2 at [[thread_position_in_grid]]) {
  output[ulong(at.y) * params.stride + at.x] =
      half(float(input[ulong(params.row + at.y) * params.groups + params.input + at.x]) * params.factor);
}
template [[host_name("ane_mixer_weights_f32")]] kernel void ane_mixer_weights_rows<float>(
    device const float *, device half *, constant AneMixerWeightParams &, uint2);
template [[host_name("ane_mixer_weights_bf16")]] kernel void ane_mixer_weights_rows<bfloat>(
    device const bfloat *, device half *, constant AneMixerWeightParams &, uint2);

// The largest magnitude of each row of `width` values, `stride` apart: of normalized rows, which it scales to at most
// one for fp16, and of a layer's weights.
template <class T>
kernel void ane_mixer_peaks(device const T *input [[buffer(0)]], device float *scale [[buffer(1)]],
                            constant AneMixerRowsParams &params [[buffer(2)]],
                            uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  device const vec<T, 4> *values = (device const vec<T, 4> *)(input + ulong(row) * params.stride);
  float4 peak = 0;
  for (uint i = lane; i < params.width / 4; i += 32) peak = max(peak, fabs(float4(values[i])));
  const float2 half_peak = max(peak.xy, peak.zw);
  const float most = simd_max(max(half_peak.x, half_peak.y));
  if (lane == 0) scale[row] = max(most, ANE_FFN_PEAK_FLOOR);
}
template [[host_name("ane_mixer_peaks_bf16")]] kernel void ane_mixer_peaks<bfloat>(
    device const bfloat *, device float *, constant AneMixerRowsParams &, uint, uint);
template [[host_name("ane_mixer_peaks_f16")]] kernel void ane_mixer_peaks<half>(
    device const half *, device float *, constant AneMixerRowsParams &, uint, uint);

// A simdgroup transposes 32 x 32 values through threadgroup memory, so that every lane loads and stores whole vectors:
// 2,048 x 16,384 values take an M3 Ultra 0.15 ms, as a plain copy does, and one value at a time 0.23.
kernel void ane_mixer_pack(device const bfloat *input [[buffer(0)]], device const float *scale [[buffer(1)]],
                           device half *output [[buffer(2)]], constant AneMixerRowsParams &params [[buffer(3)]],
                           uint2 tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half staged[ANE_FFN_TILE * ANE_FFN_TILE];
  const uint row = tile.y * ANE_FFN_TILE + lane, column = tile.x * ANE_FFN_TILE;
  if (row < params.rows) {
    const float inverse = 1.0f / scale[row];
    device const bfloat4 *values = (device const bfloat4 *)(input + ulong(row) * params.width + params.channel + column);
    for (uint i = 0; i < ANE_FFN_TILE / 4; ++i) {
      const half4 v = half4(float4(values[i]) * inverse);
      for (uint e = 0; e < 4; ++e) staged[(i * 4 + e) * ANE_FFN_TILE + lane] = v[e];
    }
  } else {
    for (uint i = 0; i < ANE_FFN_TILE; ++i) staged[i * ANE_FFN_TILE + lane] = 0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device half4 *channel = (device half4 *)(output + ulong(column + lane) * params.stride + tile.y * ANE_FFN_TILE);
  threadgroup const half4 *values = (threadgroup const half4 *)(staged + lane * ANE_FFN_TILE);
  for (uint i = 0; i < ANE_FFN_TILE / 4; ++i) channel[i] = values[i];
}

// The ANE's channels into the projection's columns from `channel` on. Sets `status` where a value is not finite.
// `residual` rows, of the output's width, are added where kAdds.
template <bool kAdds>
kernel void ane_mixer_join(device const half *input [[buffer(0)]], device const float *scale [[buffer(1)]],
                           device bfloat *output [[buffer(2)]], device atomic_uint *status [[buffer(3)]],
                           device const bfloat *residual [[buffer(4)]], constant AneMixerRowsParams &params [[buffer(5)]],
                           uint2 tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half staged[ANE_FFN_TILE * ANE_FFN_TILE];
  const uint column = tile.x * ANE_FFN_TILE, row = tile.y * ANE_FFN_TILE + lane;
  device const half4 *channel =
      (device const half4 *)(input + ulong(column + lane) * params.stride + tile.y * ANE_FFN_TILE);
  for (uint i = 0; i < ANE_FFN_TILE / 4; ++i) {
    const half4 v = channel[i];
    for (uint e = 0; e < 4; ++e) staged[(i * 4 + e) * ANE_FFN_TILE + lane] = v[e];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  bool finite = true;
  if (row < params.rows) {
    threadgroup const half4 *values = (threadgroup const half4 *)(staged + lane * ANE_FFN_TILE);
    const ulong at = ulong(row) * params.width + params.channel + column;
    device bfloat4 *to = (device bfloat4 *)(output + at);
    device const bfloat4 *added = (device const bfloat4 *)(residual + at);
    for (uint i = 0; i < ANE_FFN_TILE / 4; ++i) {
      const float4 v = float4(values[i]) * (scale[row] * params.factor);
      finite = finite && all(isfinite(v));
      to[i] = bfloat4(kAdds ? float4(added[i]) + v : v);
    }
  }
  if (!simd_all(finite) && simd_is_first()) atomic_store_explicit(status, 1u, memory_order_relaxed);
}
#define ANE_MIXER_JOIN(name, adds)                                                                                     \
  template [[host_name(name)]] kernel void ane_mixer_join<adds>(                                                       \
      device const half *, device const float *, device bfloat *, device atomic_uint *, device const bfloat *,         \
      constant AneMixerRowsParams &, uint2, uint);
ANE_MIXER_JOIN("ane_mixer_join", false)
ANE_MIXER_JOIN("ane_mixer_join_residual", true)
#undef ANE_MIXER_JOIN
