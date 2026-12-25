#pragma once
#include "metal/abi/Gguf.h"
#include "metal/kernels/common/gguf_staged.h"

#include <metal_stdlib>
using namespace metal;

// The column tile: a GEMV of few rows in registers, a lane an output column. Includers set
// `#pragma clang fp reassociate(off)` first.

// Each row's sum over groups [g_begin, g_end) of K, of the first `rows` rows; row r lies at row_at(r). Written as
// multiplies and adds since `reassociate(off)` does not bind Metal's fma(); a row's bits do not depend on the others.
template <class F, ushort Rows, class RowAt>
inline void column_dot_rows(RowAt row_at, uint rows, uint input_size, device uchar *w0, device uchar *w1,
                            device uchar *meta, uint column, uint g_begin, uint g_end, threadgroup half2 *tl,
                            thread float (&sums)[Rows]) {
  const uint groups = input_size / 32, units = groups / F::MetaGroups;
  const uint plane_tile = column / QUANT_TILE_ROWS, plane_row = column % QUANT_TILE_ROWS;
  device uchar *tw0 = w0 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P0;
  device uchar *tw1 = w1 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P1;
  device uchar *tmeta = meta + (ulong(plane_tile) * units * QUANT_TILE_ROWS + plane_row) * F::MetaBytes;
#pragma unroll
  for (ushort r = 0; r < Rows; ++r) sums[r] = 0.0f;
  typename F::Payload w =
      F::load(tw0 + ulong(g_begin) * QUANT_TILE_ROWS * F::P0, tw1 + ulong(g_begin) * QUANT_TILE_ROWS * F::P1);
  typename F::Meta m = F::loadMeta(tmeta + ulong(g_begin / F::MetaGroups) * QUANT_TILE_ROWS * F::MetaBytes);
  for (uint g = g_begin; g < g_end; ++g) {
    half4 v[8];   // v[i]: elements 4i..4i+3 of the group
    dequant32_chunks<F>(w, m, ushort(g % F::MetaGroups), tl,
                        [&](ushort c, half4 lo, half4 hi) __attribute__((always_inline)) {
                          v[c] = lo;
                          v[4 + c] = hi;
                        });
    if (g + 1 < g_end) {
      w = F::load(tw0 + ulong(g + 1) * QUANT_TILE_ROWS * F::P0, tw1 + ulong(g + 1) * QUANT_TILE_ROWS * F::P1);
      if ((g + 1) / F::MetaGroups != g / F::MetaGroups)
        m = F::loadMeta(tmeta + ulong((g + 1) / F::MetaGroups) * QUANT_TILE_ROWS * F::MetaBytes);
    }
#pragma unroll
    for (ushort r = 0; r < Rows; ++r) {
      if (r >= rows) break;
      const auto xr = input_cast<uint4>(row_at(r) + g * 32);
      float sum = 0.0f;
#pragma unroll
      for (ushort i = 0; i < 8; ++i) {
        const uint4 q = xr[i / 2];
        const float4 xv = float4(as_type<bfloat4>(i % 2 ? q.zw : q.xy)), wv = float4(v[i]);
        sum = sum + wv.x * xv.x;
        sum = sum + wv.y * xv.y;
        sum = sum + wv.z * xv.z;
        sum = sum + wv.w * xv.w;
      }
      sums[r] += sum;
    }
  }
}
template <class F, ushort Rows, class Input>
inline void column_dot(Input x, uint rows, uint input_size, device uchar *w0, device uchar *w1,
                       device uchar *meta, uint column, uint g_begin, uint g_end, threadgroup half2 *tl,
                       thread float (&sums)[Rows]) {
  column_dot_rows<F, Rows>([&](uint r) { return x + ulong(r) * input_size; }, rows, input_size, w0, w1, meta, column,
                           g_begin, g_end, tl, sums);
}
