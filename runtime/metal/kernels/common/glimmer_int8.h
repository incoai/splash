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
// bytes as the plane holds them. One lane loads one column's two block
// scales and publishes them in the simdgroup's own `stage`; each lane reads
// its two runs of four columns back. The two FP32 folds a group keep the
// stock tile's order, so the sums are its bits.
template <GgufEpilogue Ep, class Out>
inline void glimmer_q80_tile(device const char *codes, device const float2 *scales, device const uchar *w0,
                             device const uchar *meta, device Out *output, device const bfloat *aux,
                             PrefillInt8Shape p, uint2 tile, ushort lane, threadgroup uint *stage) {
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
  threadgroup const uint4 *runs = (threadgroup const uint4 *)stage;
  float sums[2][16] = {};
  for (uint g = 0; g < groups; ++g) {
    const float4 sa = as_type<float4>(scale[ulong(g) * 16]);
    const ulong record = base + ulong(2 * g) * T;
    device const ushort *m = (device const ushort *)meta + record + lane;
    const uint halves = uint(m[0]) | (uint(m[T]) << 16);
    uint4 lo = 0, hi = 0;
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
        if (f) mul.run(a, b, acc1); else mul.run(a, b, acc0);
      }
      // Only this lane's two scale halves stay live over the first product.
      if (!h) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        stage[lane] = halves;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        lo = runs[x];
        hi = runs[x + 4];
      }
#pragma unroll
      for (int e = 0; e < 16; ++e) {
        const float s = float(as_type<half>(ushort((e < 8 ? lo[e & 3] : hi[e & 3]) >> (16 * h))));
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
