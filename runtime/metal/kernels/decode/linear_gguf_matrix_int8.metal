// The matrix tile on int8 rows: GGUF_COLUMN_SPLITS simdgroups take a group in turn, and fold in order.
#pragma clang fp reassociate(off)
#include "metal/abi/Gguf.h"
#include "metal/kernels/common/gguf_prefill_int8_stage.h"
#include "metal/kernels/common/gguf_prefill_int8_bytes.h"
#include "metal/kernels/common/gguf_prefill_int8_tile.h"
#include "metal/kernels/common/gguf_segments.h"
#include "metal/kernels/common/gguf_tile.h"

namespace gguf_matrix_int8 {

struct Shared {
  union {
    float2 k4[GGUF_COLUMN_SPLITS][2][GGUF_COLUMN_COLUMNS];
    float parts[GGUF_COLUMN_SPLITS][GGUF_FRAGMENT_ROWS][GGUF_COLUMN_COLUMNS];
  };
};

// Q4_K int8 matrix decode over group-major [g][f][r][y][x] uint2 codes and [g][f][y] float4 scales.
template <uint F, ushort Fragments, ushort TileRows = GGUF_FRAGMENT_ROWS>
__attribute__((always_inline)) inline void int8_matrix_q4k_sums(device const uchar *w0, device const uchar *w1,
                                                                device const uchar *meta, uint plane_input_size,
                                                                uint column0, Int8DeviceRows rows, uint row0,
                                                                uint part, ushort lane, threadgroup Shared &shared,
                                                                thread float (&sums)[Fragments][kInt8Elements]) {
  using namespace mpp::tensor_ops;
  static_assert(F == GGUF_FMT_Q4K, "byte matrix int8 decode is specialized for Q4_K");
  static_assert(Fragments <= 2, "at most two 16-row fragments");
  static_assert(TileRows == GGUF_FRAGMENT_ROWS || (TileRows == 8 && Fragments == 1),
                "eight-row short tile is single-fragment");
  (void)w1;
  const uint groups = rows.input_size / 32;
  const uint frags = rows.storage_rows / GGUF_FRAGMENT_ROWS;
  const uint frag0 = row0 / GGUF_FRAGMENT_ROWS;
  const ushort2 coord = MatmulLaneQuads::at(lane);
  const ushort x = coord.x / 4, y = coord.y;
  device const uint2 *codes = reinterpret_cast<device const uint2 *>(rows.codes) + frag0 * 64u + y * 4u + x;
  device const float4 *scales = reinterpret_cast<device const float4 *>(rows.scales) + frag0 * 8u + y;

#pragma unroll
  for (int f = 0; f < Fragments; ++f)
#pragma unroll
    for (int e = 0; e < kInt8Elements; ++e) sums[f][e] = 0.0f;

  constexpr auto desc_set = matmul2d_descriptor(GGUF_FRAGMENT_ROWS, kInt8FragN, 32, false, true, false,
                                                matmul2d_descriptor::mode::multiply);
  matmul2d<desc_set, execution_simdgroup> op_set;
  auto ct_a = op_set.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto ct_b = op_set.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto acc = op_set.template get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), int32_t>();

  device const uint *w0p =
      reinterpret_cast<device const uint *>(w0) + quant_tile_index(column0 + y, 0, plane_input_size / 32) * 4 + x;
  device const uint4 *lane_meta =
      reinterpret_cast<device const uint4 *>(meta) + quant_tile_index(column0 + lane, 0, plane_input_size / 256);
  const uint total_pairs = groups / 2;

#pragma clang loop unroll(disable)
  for (uint pair = part; pair < total_pairs; pair += GGUF_COLUMN_SPLITS) {
    const uint sb = pair >> 2, j = pair & 3u, sh = 8u * j;
    const uint4 h = lane_meta[sb * QUANT_TILE_ROWS];
    const float d = float(as_type<half>(ushort(h.x)));
    const float ndmin = -float(as_type<half>(ushort(h.x >> 16)));
    const uint lo = h.y >> sh, md = h.z >> sh, hw = h.w >> sh;
    if (pair >= GGUF_COLUMN_SPLITS) simdgroup_barrier(mem_flags::mem_threadgroup);
    shared.k4[part][0][lane] = float2(d * float(lo & 63u), ndmin * float(md & 63u));
    const uint sc = (hw & 0xFu) | ((lo >> 6) & 3u) << 4;
    const uint mn = ((hw >> 4) & 0xFu) | ((md >> 6) & 3u) << 4;
    shared.k4[part][1][lane] = float2(d * float(sc), ndmin * float(mn));
    simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (uint half_sb = 0; half_sb < 2; ++half_sb) {
      const uint g = sb * 8 + half_sb * 4 + j;
      device const uint *w = w0p + ulong(g) * QUANT_TILE_ROWS * 4;
      const uint4 qw(w[0], w[32], w[64], w[96]);
#pragma unroll
      for (int col = 0; col < 4; ++col) {
        int8_put(ct_b, 4 * col, qw[col] & 0x0f0f0f0fu);
        int8_put(ct_b, 16 + 4 * col, (qw[col] >> 4) & 0x0f0f0f0fu);
      }
      threadgroup const float4 *sc4 = reinterpret_cast<threadgroup const float4 *>(shared.k4[part][half_sb] + coord.x);
      const float4 p0 = sc4[0], p1 = sc4[1], p2 = sc4[8], p3 = sc4[9];
      const ulong c_base = ulong(g) * frags * 64u;
      const ulong s_base = ulong(g) * frags * 8u;
#pragma unroll
      for (int f = 0; f < Fragments; ++f) {
        const uint2 a0 = codes[c_base + uint(f) * 64u];
        const uint2 a1 = TileRows == 8 ? uint2(0u) : codes[c_base + uint(f) * 64u + 32u];
        int8_put(ct_a, 0, a0.x);
        int8_put(ct_a, 8, a0.y);
        int8_put(ct_a, 4, a1.x);
        int8_put(ct_a, 12, a1.y);
        op_set.run(ct_a, ct_b, acc);
        const float4 sa = scales[s_base + uint(f) * 8u];
#pragma unroll
        for (int e = 0; e < kInt8Elements; ++e) {
          if constexpr (TileRows == 8)
            if ((e & 4) != 0) continue;
          const float4 pair4 = (e & 8) ? ((e & 2) ? p3 : p2) : ((e & 2) ? p1 : p0);
          const float2 sz = (e & 1) ? pair4.zw : pair4.xy;
          const float2 sr = (TileRows == 8 || (e & 4) == 0) ? sa.xy : sa.zw;
          sums[f][e] = fma(sr.x * sz.x, float(acc[e]), fma(sz.y, sr.y, sums[f][e]));
        }
      }
    }
  }
}

template <uint F, GgufEpilogue Ep, ushort Fragments, class Out>
inline void project(Int8DeviceRows rows, device const uchar *w0, device const uchar *w1, device const uchar *meta,
                    device Out *output, device const bfloat *aux, constant GgufPrefillInt8Params &params,
                    uint out_offset, uint column0, uint row0, uint part, ushort lane, threadgroup Shared &shared) {
  float sums[Fragments][kInt8Elements];
  const bool short_tile = Fragments == 1 && rows.last - row0 < 8;
  if constexpr (F == GGUF_FMT_Q4K) {
    if constexpr (Fragments == 1) {
      if (short_tile)
        int8_matrix_q4k_sums<F, 1, 8>(w0, w1, meta, params.plane_input_size, column0, rows, row0, part, lane, shared,
                                      sums);
      else
        int8_matrix_q4k_sums<F, 1, GGUF_FRAGMENT_ROWS>(w0, w1, meta, params.plane_input_size, column0, rows, row0,
                                                       part, lane, shared, sums);
    } else {
      int8_matrix_q4k_sums<F, Fragments>(w0, w1, meta, params.plane_input_size, column0, rows, row0, part, lane,
                                         shared, sums);
    }
  } else if constexpr (Fragments == 1) {
    if (short_tile)
      int8_group_sums<F, true, 1, 8>(w0, w1, meta, params.plane_input_size, column0, rows, row0, part,
                                     rows.input_size / GGUF_PREFILL_INT8_GROUP, GGUF_COLUMN_SPLITS, lane, sums);
    else
      int8_group_sums<F, true, 1, GGUF_FRAGMENT_ROWS>(w0, w1, meta, params.plane_input_size, column0, rows, row0, part,
                                                      rows.input_size / GGUF_PREFILL_INT8_GROUP, GGUF_COLUMN_SPLITS,
                                                      lane, sums);
  } else {
    int8_group_sums<F, true, Fragments>(w0, w1, meta, params.plane_input_size, column0, rows, row0, part,
                                        rows.input_size / GGUF_PREFILL_INT8_GROUP, GGUF_COLUMN_SPLITS, lane, sums);
  }
  const ushort2 coord = MatmulLaneQuads::at(lane);
#pragma unroll
  for (ushort f = 0; f < Fragments; ++f) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (ushort e = 0; e < kInt8Elements; ++e) {
      if (short_tile && (e & 4) != 0) continue;
      const uint2 offset = MatmulLaneQuads::offset(e, kInt8Runs);
      shared.parts[part][coord.y + offset.y][coord.x + offset.x] = sums[f][e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint limit = short_tile ? 8u : uint(GGUF_FRAGMENT_ROWS);
    for (uint row = part; row < limit; row += GGUF_COLUMN_SPLITS) {
      const uint m = row0 + f * GGUF_FRAGMENT_ROWS + row;
      if (m > rows.last) continue;
      float total = 0.0f;
      for (uint s = 0; s < GGUF_COLUMN_SPLITS; ++s) total += shared.parts[s][row][lane];
      const ulong at = ulong(m) * params.segments.out_stride + out_offset + column0 + lane;
      output[at] = gguf_epilogue<Ep, Out>(total, aux, at);
    }
  }
}

} // namespace gguf_matrix_int8

// Grid: the segments' columns / GGUF_COLUMN_COLUMNS, each beside itself for every group of _m16's or _m32's rows.
#define GGUF_MATRIX_INT8_KERNEL(F, f, ep, Ep, Out, Fragments, tile)                                              \
  kernel void gguf_matrix_int8_##f##_##ep##_##tile(                                                              \
      device const char *codes [[buffer(0)]], GGUF_SEGMENTS, device Out *output [[buffer(10)]],                  \
      device const bfloat *aux [[buffer(11)]], device const float2 *scales [[buffer(12)]],                       \
      constant GgufPrefillInt8Params &params [[buffer(13)]], uint at [[threadgroup_position_in_grid]],           \
      ushort part [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {               \
    threadgroup gguf_matrix_int8::Shared shared;                                                                 \
    constant GgufPrefillSegmentsParams &p = params.segments;                                                     \
    constexpr uint kGroupRows = Fragments * GGUF_FRAGMENT_ROWS;                                                  \
    const uint groups = (p.rows + kGroupRows - 1) / kGroupRows;                                                  \
    GGUF_SEGMENT_OF(at / groups, p.cols, GGUF_COLUMN_COLUMNS);                                                   \
    gguf_matrix_int8::project<F, Ep, Fragments>(                                                                 \
        Int8DeviceRows{codes, scales, p.input_size, params.storage_rows, p.rows - 1}, w0, w1, meta, output, aux, \
        params, p.offset[s], local * GGUF_COLUMN_COLUMNS, at % groups * kGroupRows, part, lane, shared);         \
  }
#define GGUF_MATRIX_INT8_ROWS(F, f, Fragments, tile)                            \
  GGUF_MATRIX_INT8_KERNEL(F, f, a, EpNone, bfloat, Fragments, tile)             \
  GGUF_MATRIX_INT8_KERNEL(F, f, a_f32, EpNone, float, Fragments, tile)          \
  GGUF_MATRIX_INT8_KERNEL(F, f, r, EpResidual, bfloat, Fragments, tile)         \
  GGUF_MATRIX_INT8_KERNEL(F, f, c, EpClampedSquare, bfloat, Fragments, tile)    \
  GGUF_MATRIX_INT8_KERNEL(F, f, g, EpUpWithGate, bfloat, Fragments, tile)
#define GGUF_MATRIX_INT8_FORMAT(F, f, inputs)          \
  GGUF_MATRIX_INT8_ROWS(F, f, 1, m16)                  \
  GGUF_MATRIX_INT8_ROWS(F, f, 2, m32)
QUANT_PREFILL_INT8_PLANE_FORMATS(GGUF_MATRIX_INT8_FORMAT)
GGUF_MATRIX_INT8_FORMAT(GGUF_FMT_Q4K, q4k, 32)
